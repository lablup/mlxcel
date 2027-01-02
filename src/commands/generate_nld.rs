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
//! default. `--generation-mode diffusion` or `linear_speculative` (or a
//! checkpoint whose `default_generation_mode` is not `ar`) routes the prompt
//! to [`NemotronLabsDiffusionModel::generate_diffusion_streaming`] or
//! [`NemotronLabsDiffusionModel::generate_linear_speculative_streaming`].

use std::io::{self, Write};
use std::path::Path;

use anyhow::{Result, anyhow, bail};
use mlxcel::models::NemotronLabsDiffusionModel;
use mlxcel::models::nemotron_labs_diffusion::{
    GenerationModeFamily, NldGenerateOptions, NldGenerationMode, NldGenerationStats,
    NldModeRequest, NldSampler, refuse_sampled_mir_mode, validate_mode_request,
};
use mlxcel::server::model_provider::model_worker::StreamingDecodeState;
use mlxcel::tokenizer::MlxcelTokenizer;

use super::generate::{print_generation_preamble, print_token_ids_if_requested};
use crate::{GenerateArgs, NldDiffusionCliOptions};

/// Refuse a non-`ar` decode mode, or one of its flags, before loading
/// anything when the checkpoint does not have it, when the run asks for a
/// parallel or speculative path the model-owned loops do not take, when a
/// flag meets a mode that does not read it ([`validate_mode_request`]), or
/// when a greedy-only mode is asked to sample.
pub(crate) fn validate_generation_mode(args: &GenerateArgs) -> Result<()> {
    // Runs for every checkpoint: one whose `default_generation_mode` is not
    // `ar` takes a model-owned loop without the flag.
    let diffusion = &args.generation.diffusion;
    let resolved = validate_mode_request(
        Path::new(&args.model.model),
        &NldModeRequest {
            generation_mode: diffusion.generation_mode.as_deref(),
            sampler_flag: diffusion.nld.first_set(),
            block_length: diffusion.nld.diffusion_block_length,
            edit_threshold: diffusion.nld.diffusion_edit_threshold.is_some(),
            parallel: args.tensor_parallel.tp_size > 1
                || args.pipeline_parallel.pp_size > 1
                || args.pipeline_parallel.pp_layers.is_some(),
            draft_model: args.model.draft_model.is_some(),
        },
    )
    .map_err(|e| anyhow!("{e}"))?;
    if let Some((GenerationModeFamily::Mir, mode)) = resolved
        && mode != NldGenerationMode::Ar
    {
        refuse_sampled_mir_mode(mode, Some(args.sampling.temp)).map_err(|e| anyhow!("{e}"))?;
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

/// Copy the block-diffusion sampler flags into engine options. Unset flags
/// stay `None` so the checkpoint defaults apply.
pub(crate) fn apply_nld_sampler_flags(
    flags: &NldDiffusionCliOptions,
    options: &mut NldGenerateOptions,
) -> Result<()> {
    if let Some(name) = flags.diffusion_transfer_sampler.as_deref() {
        options.sampler = NldSampler::parse(name).map_err(|e| anyhow!("{e}"))?;
    }
    options.min_threshold = flags.diffusion_min_threshold;
    options.sampling_scaling_factor = flags.diffusion_scaling_factor;
    if let Some(count) = flags.diffusion_num_to_transfer {
        options.num_to_transfer = count;
    }
    options.max_transfer_per_step = flags.diffusion_max_transfer_per_step;
    if let Some(weight) = flags.ar_weight {
        options.ar_weight = weight;
    }
    Ok(())
}

pub(crate) fn nld_options_from_args(args: &GenerateArgs) -> Result<NldGenerateOptions> {
    let diffusion = &args.generation.diffusion;
    let mut options = NldGenerateOptions {
        max_new_tokens: args.generation.max_tokens,
        steps: diffusion.max_denoising_steps,
        // Unset stays `None`: the engine then takes the checkpoint's
        // `default_diffusion_threshold`.
        threshold: diffusion.diffusion_threshold,
        temperature: args.sampling.temp,
        top_k: args.sampling.top_k,
        top_p: args.sampling.top_p,
        extra_eos_token_ids: mlxcel::read_eos_token_ids(&args.model.model),
        ..NldGenerateOptions::default()
    };
    apply_nld_sampler_flags(&diffusion.nld, &mut options)?;
    Ok(options)
}

fn print_stats(stats: &NldGenerationStats, mode: NldGenerationMode, profile: bool) {
    println!();
    println!();
    mlxcel::cli_status!(
        "[Generated {} tokens in {:.2}s = {:.2} tok/s]",
        stats.generated_tokens,
        stats.generation_time_s,
        stats.generation_tps
    );
    if profile {
        mlxcel::cli_status!("[Nemotron-Labs-Diffusion Profile]");
        mlxcel::cli_status!(
            "  Prompt: {} tokens in {:.3}s = {:.2} tok/s",
            stats.prompt_tokens,
            stats.prompt_time_s,
            stats.prompt_tps
        );
        if mode == NldGenerationMode::LinearSpeculative {
            mlxcel::cli_status!(
                "  Rounds: {}, draft forwards: {}, verify forwards: {}",
                stats.spec_rounds,
                stats.draft_forwards,
                stats.verify_forwards
            );
            mlxcel::cli_status!(
                "  Accepted tokens: {}, mean accepted per round: {:.2}",
                stats.accepted_tokens,
                stats.mean_accepted_per_round()
            );
        } else {
            mlxcel::cli_status!(
                "  Blocks: {}, denoising steps: {}, mixed AR forwards: {}",
                stats.blocks,
                stats.denoising_steps,
                stats.mixed_ar_forwards
            );
        }
        mlxcel::cli_status!("  Finish reason: {:?}", stats.finish_reason);
    }
}

/// Run one block-diffusion or self-speculative generation for
/// `mlxcel generate`.
pub(crate) fn run_nld_generation(
    model: &NemotronLabsDiffusionModel,
    mode: NldGenerationMode,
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
    let options = nld_options_from_args(args)?;
    if let Some(seed) = args.sampling.seed {
        mlxcel_core::random_seed(seed);
    }

    print_generation_preamble(user_prompt, !args.generation.no_chat_template)?;

    let mut decode_state = StreamingDecodeState::new(tokenizer, prompt_tokens);
    let mut generated: Vec<i32> = Vec::with_capacity(options.max_new_tokens.min(4096));
    let mut streamed = String::new();
    let mut stdout = io::stdout();
    let on_token = |token_id: i32| {
        generated.push(token_id);
        if let Some(text) = decode_state.on_token(token_id, tokenizer) {
            print!("{text}");
            let _ = stdout.flush();
            streamed.push_str(&text);
        }
        true
    };
    let stats = match mode {
        NldGenerationMode::LinearSpeculative => {
            model.generate_linear_speculative_streaming(prompt_tokens, &options, on_token)
        }
        _ => model.generate_diffusion_streaming(prompt_tokens, &options, on_token),
    }
    .map_err(|e| anyhow!("{e}"))?;

    let ids: Vec<u32> = generated.iter().map(|&t| t as u32).collect();
    let full_text = tokenizer.decode(&ids, true).unwrap_or_default();
    if let Some(tail) = full_text.strip_prefix(&streamed)
        && !tail.is_empty()
    {
        print!("{tail}");
        let _ = io::stdout().flush();
    }
    print_stats(&stats, mode, args.generation.profile);
    print_token_ids_if_requested(prompt_tokens, &generated);
    mlxcel_core::clear_memory_cache();
    Ok(())
}

#[cfg(test)]
#[path = "generate_nld_tests.rs"]
pub(crate) mod tests;
