// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! `mlxcel generate --generation-mode` for Nemotron-Labs-Diffusion.
//!
//! The family decodes autoregressively through the ordinary engine by
//! default. `--generation-mode diffusion` (or a checkpoint whose
//! `default_generation_mode` is not `ar`) routes the prompt to
//! [`NemotronLabsDiffusionModel::generate_diffusion_streaming`] instead.

use std::io::{self, Write};
use std::path::Path;

use anyhow::{Result, anyhow, bail};
use mlxcel::models::NemotronLabsDiffusionModel;
use mlxcel::models::nemotron_labs_diffusion::{
    NldGenerateOptions, NldGenerationMode, NldGenerationStats,
};
use mlxcel::server::model_provider::model_worker::StreamingDecodeState;
use mlxcel::tokenizer::MlxcelTokenizer;

use super::generate::{print_generation_preamble, print_token_ids_if_requested};
use crate::GenerateArgs;

/// Refuse `--generation-mode diffusion` before loading anything when the
/// checkpoint has no block-diffusion mode, or when the run asks for a
/// parallel or speculative path the block loop does not take.
pub(crate) fn validate_generation_mode(args: &GenerateArgs) -> Result<()> {
    if args.generation.diffusion.generation_mode.as_deref() != Some("diffusion") {
        return Ok(());
    }
    let model_type = mlxcel::models::get_model_type(Path::new(&args.model.model)).ok();
    if model_type != Some(mlxcel::models::ModelType::NemotronLabsDiffusion) {
        bail!(
            "--generation-mode diffusion is only supported for Nemotron-Labs-Diffusion \
             checkpoints; DiffusionGemma and LLaDA-2 MoE always decode by diffusion and other \
             models decode autoregressively"
        );
    }
    if args.tensor_parallel.tp_size > 1
        || args.pipeline_parallel.pp_size > 1
        || args.pipeline_parallel.pp_layers.is_some()
    {
        bail!("--generation-mode diffusion does not support tensor or pipeline parallelism");
    }
    if args.model.draft_model.is_some() {
        bail!(
            "--generation-mode diffusion does not support --draft-model; block diffusion already \
             denoises a whole block per step"
        );
    }
    Ok(())
}

/// The mode this run decodes in: `--generation-mode`, else the checkpoint's
/// `default_generation_mode`.
pub(crate) fn resolve_generation_mode(
    model: &NemotronLabsDiffusionModel,
    args: &GenerateArgs,
) -> Result<NldGenerationMode> {
    match args.generation.diffusion.generation_mode.as_deref() {
        Some(mode) => NldGenerationMode::parse(mode).map_err(|e| anyhow!("{e}")),
        None => Ok(model.default_generation_mode()),
    }
}

fn nld_options_from_args(args: &GenerateArgs) -> NldGenerateOptions {
    let diffusion = &args.generation.diffusion;
    NldGenerateOptions {
        max_new_tokens: args.generation.max_tokens,
        steps: diffusion.max_denoising_steps,
        threshold: Some(diffusion.diffusion_threshold),
        temperature: args.sampling.temp,
        top_k: args.sampling.top_k,
        top_p: args.sampling.top_p,
        extra_eos_token_ids: mlxcel::read_eos_token_ids(&args.model.model),
        ..NldGenerateOptions::default()
    }
}

fn print_stats(stats: &NldGenerationStats, profile: bool) {
    println!();
    println!();
    println!(
        "[Generated {} tokens in {:.2}s = {:.2} tok/s]",
        stats.generated_tokens, stats.generation_time_s, stats.generation_tps
    );
    if profile {
        println!("[Nemotron-Labs-Diffusion Profile]");
        println!(
            "  Prompt: {} tokens in {:.3}s = {:.2} tok/s",
            stats.prompt_tokens, stats.prompt_time_s, stats.prompt_tps
        );
        println!(
            "  Blocks: {}, denoising steps: {}",
            stats.blocks, stats.denoising_steps
        );
        println!("  Finish reason: {:?}", stats.finish_reason);
    }
}

/// Run one block-diffusion generation for `mlxcel generate`.
pub(crate) fn run_nld_diffusion_generation(
    model: &NemotronLabsDiffusionModel,
    args: &GenerateArgs,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &[i32],
    user_prompt: &str,
) -> Result<()> {
    if args.generation.audio.is_some()
        || !args.generation.video.is_empty()
        || !args.generation.image.is_empty()
    {
        bail!(
            "Nemotron-Labs-Diffusion is text-only; run with a text prompt (no --image/--audio/--video)"
        );
    }
    let options = nld_options_from_args(args);
    if let Some(seed) = args.sampling.seed {
        mlxcel_core::random_seed(seed);
    }

    print_generation_preamble(user_prompt, !args.generation.no_chat_template)?;

    let mut decode_state = StreamingDecodeState::new(tokenizer, prompt_tokens);
    let mut generated: Vec<i32> = Vec::with_capacity(options.max_new_tokens.min(4096));
    let mut streamed = String::new();
    let mut stdout = io::stdout();
    let stats = model
        .generate_diffusion_streaming(prompt_tokens, &options, |token_id| {
            generated.push(token_id);
            if let Some(text) = decode_state.on_token(token_id, tokenizer) {
                print!("{text}");
                let _ = stdout.flush();
                streamed.push_str(&text);
            }
            true
        })
        .map_err(|e| anyhow!("{e}"))?;

    let ids: Vec<u32> = generated.iter().map(|&t| t as u32).collect();
    let full_text = tokenizer.decode(&ids, true).unwrap_or_default();
    if let Some(tail) = full_text.strip_prefix(&streamed)
        && !tail.is_empty()
    {
        print!("{tail}");
        let _ = stdout.flush();
    }
    print_stats(&stats, args.generation.profile);
    print_token_ids_if_requested(prompt_tokens, &generated);
    mlxcel_core::clear_memory_cache();
    Ok(())
}
