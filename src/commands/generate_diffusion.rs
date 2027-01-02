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

//! CLI driver for block-diffusion text generation (issue #217, phases 1-2).
//!
//! Thin bridge between the parsed [`crate::GenerateArgs`] flag surface and
//! [`DiffusionGemmaModel::generate_diffusion_with_snapshots`]: resolves the
//! diffusion options, seeds the RNG, optionally preprocesses image input and
//! expands the prompt with image tokens, streams decoded text through the
//! shared incremental detokenizer, and prints the generation stats.

use anyhow::{Result, anyhow};
use std::path::Path;

use mlxcel::models::DiffusionGemmaModel;
use mlxcel::models::diffusion_gemma::{
    DiffusionGenerateOptions, DiffusionGenerationStats, DiffusionSamplerKind,
    DiffusionVisionPrefill, PreparedDiffusionImagePrompt, SnapshotCallback,
};
use mlxcel::tokenizer::MlxcelTokenizer;

use super::denoising_output::BlockOutput;
use super::generate::print_generation_preamble;
use crate::GenerateArgs;

/// Preprocess `--image` paths, expand the prompt, and build the vision
/// prefill (inputs_embeds + overlay block ids).
///
/// Loads the images from disk, then delegates the preprocessing / prompt
/// expansion / prefill construction to the shared
/// [`DiffusionGemmaModel::prepare_image_prompt`] helper so the CLI and the
/// server diffusion worker share one image path.
fn prepare_diffusion_vision(
    model: &DiffusionGemmaModel,
    model_dir: &Path,
    image_paths: &[std::path::PathBuf],
    prompt_tokens: &[i32],
) -> Result<PreparedDiffusionImagePrompt> {
    let images: Vec<image::DynamicImage> = image_paths
        .iter()
        .map(|path| super::generate_vlm::open_image(path))
        .collect::<Result<Vec<_>>>()?;
    mlxcel::cli_status!("Loaded {} image(s).", images.len());

    let prepared = model
        .prepare_image_prompt(model_dir, &images, prompt_tokens)
        .map_err(|e| anyhow!("{e}"))?;

    mlxcel::cli_status!(
        "DiffusionGemma: expanded {} image(s) into {} soft token(s) ({} total prompt tokens)",
        images.len(),
        prepared.num_soft_tokens.iter().sum::<usize>(),
        prepared.expanded_ids.len()
    );

    Ok(prepared)
}

fn parse_sampler_kind(name: &str) -> Result<DiffusionSamplerKind> {
    match name {
        "entropy-bound" => Ok(DiffusionSamplerKind::EntropyBound),
        "confidence-threshold" => Ok(DiffusionSamplerKind::ConfidenceThreshold),
        other => Err(anyhow!("Unsupported diffusion sampler: {other:?}")),
    }
}

pub(crate) fn diffusion_options_from_args(args: &GenerateArgs) -> Result<DiffusionGenerateOptions> {
    let diffusion = &args.generation.diffusion;
    Ok(DiffusionGenerateOptions {
        max_new_tokens: args.generation.max_tokens,
        temperature: args.sampling.temp,
        sampler: parse_sampler_kind(&diffusion.diffusion_sampler)?,
        confidence_threshold: diffusion.diffusion_threshold.unwrap_or(0.9),
        max_denoising_steps: diffusion.max_denoising_steps,
        min_canvas_length: diffusion.diffusion_min_canvas_length,
        max_canvas_length: diffusion.diffusion_max_canvas_length,
        full_canvas: diffusion.diffusion_full_canvas,
        // Stop ids from generation_config.json (when present) join the
        // checkpoint's embedded EOS set inside the engine.
        extra_eos_token_ids: mlxcel::read_eos_token_ids(&args.model.model),
        ..DiffusionGenerateOptions::default()
    })
}

fn print_diffusion_stats(stats: &DiffusionGenerationStats, profile: bool) {
    println!();
    println!();
    mlxcel::cli_status!(
        "[Generated {} tokens in {:.2}s = {:.2} tok/s]",
        stats.generated_tokens,
        stats.generation_time_s,
        stats.generation_tps
    );
    if profile {
        mlxcel::cli_status!("[Diffusion Profile]");
        mlxcel::cli_status!(
            "  Prompt: {} tokens in {:.3}s = {:.2} tok/s",
            stats.prompt_tokens,
            stats.prompt_time_s,
            stats.prompt_tps
        );
        mlxcel::cli_status!(
            "  Canvas: {} tokens across {} blocks = {:.2} tok/s",
            stats.canvas_tokens,
            stats.blocks,
            stats.canvas_tps
        );
        mlxcel::cli_status!(
            "  Denoising: {} steps, work {} tokens = {:.2} work tok/s",
            stats.denoising_steps,
            stats.work_tokens,
            stats.work_tps
        );
        mlxcel::cli_status!("  Finish reason: {:?}", stats.finish_reason);
    }
}

/// Run one block-diffusion generation for the CLI `generate` flow.
///
/// Text-only (phase 1) and single/multi image input (phase 2) are supported;
/// audio and video inputs are rejected with a clear error.
pub(crate) fn run_diffusion_generation(
    model: &DiffusionGemmaModel,
    args: &GenerateArgs,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &[i32],
    user_prompt: &str,
) -> Result<()> {
    if args.generation.audio.is_some() {
        return Err(anyhow!(
            "DiffusionGemma audio input is not supported; run with text or --image input"
        ));
    }
    if !args.generation.video.is_empty() {
        return Err(anyhow!(
            "DiffusionGemma video input is not supported; run with text or --image input"
        ));
    }
    if !args.generation.image.is_empty() && !model.supports_images() {
        return Err(anyhow!(
            "This DiffusionGemma checkpoint does not include a vision tower; \
             run with a text-only prompt"
        ));
    }
    if args.model.draft_model.is_some() {
        return Err(anyhow!(
            "DiffusionGemma does not support speculative decoding (--draft-model); block \
             diffusion already denoises whole canvases per step"
        ));
    }

    let options = diffusion_options_from_args(args)?;
    if let Some(seed) = args.sampling.seed {
        mlxcel_core::random_seed(seed);
    }

    // Image input: preprocess + expand the prompt before seeding the decode
    // state, so the generated-token detokenizer sees the expanded prefix.
    let prepared_vision = if args.generation.image.is_empty() {
        None
    } else {
        Some(prepare_diffusion_vision(
            model,
            Path::new(&args.model.model),
            &args.generation.image,
            prompt_tokens,
        )?)
    };
    let (engine_prompt_tokens, vision_prefill): (&[i32], Option<&DiffusionVisionPrefill>) =
        match &prepared_vision {
            Some(prepared) => (&prepared.expanded_ids, Some(&prepared.prefill)),
            None => (prompt_tokens, None),
        };

    let echoed = print_generation_preamble(user_prompt, !args.generation.no_chat_template)?;

    // Stream through the shared incremental detokenizer (byte-fallback
    // safe); raw ids are collected in parallel so any held-back tail bytes
    // can be flushed from a byte-exact full decode afterward.
    let diffusion = &args.generation.diffusion;
    let output = BlockOutput::stdout(diffusion, tokenizer, engine_prompt_tokens, &echoed);
    let mut generated_ids: Vec<u32> = Vec::with_capacity(options.max_new_tokens);
    let mut streamed = String::new();
    let on_token = |token_id: i32| {
        generated_ids.push(token_id as u32);
        if let Some(text) = output.on_token(token_id) {
            streamed.push_str(&text);
        }
        true
    };
    let mut on_snapshot = |snapshot: &[i32]| {
        output.on_snapshot(snapshot);
        true
    };
    let snapshots = output.wants_snapshots().then_some((
        diffusion.diffusing_interval,
        &mut on_snapshot as SnapshotCallback<'_>,
    ));
    let stats = model
        .generate_diffusion_with_snapshots(
            engine_prompt_tokens,
            &options,
            vision_prefill,
            on_token,
            snapshots,
        )
        .map_err(|e| anyhow!("{e}"))?;

    // Flush any tail the streaming view held back (e.g. a multi-byte char
    // split across the final tokens).
    let full_text = tokenizer.decode(&generated_ids, true).unwrap_or_default();
    if let Some(tail) = full_text.strip_prefix(&streamed)
        && !tail.is_empty()
    {
        output.write(tail);
    }
    output.finish();

    print_diffusion_stats(&stats, args.generation.profile);

    mlxcel_core::clear_memory_cache();
    Ok(())
}
