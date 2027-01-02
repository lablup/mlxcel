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

//! `mlxcel generate --generation-mode diffusion | linear_speculative` for MIR.
//!
//! MIR-11B-preview loads as DeepSeek-V4 and decodes autoregressively through the
//! ordinary engine by default. The two other modes route the prompt to
//! [`DeepSeekV4Model::generate_mir`].

use anyhow::{Result, anyhow, bail};
use mlxcel::models::DeepSeekV4Model;
use mlxcel::models::diffusion_gemma::SnapshotCallback;
use mlxcel::models::mir::{
    DEFAULT_THRESHOLD, MirGenerateOptions, MirGenerationStats, default_block_length,
};
use mlxcel::models::nemotron_labs_diffusion::{NldFinishReason, NldGenerationMode};
use mlxcel::server::resolve_loop_detection_env;
use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel_core::LoopDetectionConfig;

use super::denoising_output::BlockOutput;
use super::generate::{print_generation_preamble, print_token_ids_if_requested};
use crate::GenerateArgs;

/// The non-`ar` mode the run asks for. `validate_generation_mode` already
/// refused one the checkpoint does not have.
pub(crate) fn requested_mode(args: &GenerateArgs) -> Result<Option<NldGenerationMode>> {
    let mode = args
        .generation
        .diffusion
        .generation_mode
        .as_deref()
        .map(NldGenerationMode::parse)
        .transpose()
        .map_err(|e| anyhow!("{e}"))?;
    Ok(mode.filter(|&mode| mode != NldGenerationMode::Ar))
}

pub(crate) fn mir_options_from_args(
    args: &GenerateArgs,
    mode: NldGenerationMode,
    quantized: bool,
    loop_detection: LoopDetectionConfig,
) -> MirGenerateOptions {
    let diffusion = &args.generation.diffusion;
    MirGenerateOptions {
        max_new_tokens: args.generation.max_tokens,
        block_length: diffusion
            .nld
            .diffusion_block_length
            .unwrap_or_else(|| default_block_length(mode, quantized)),
        threshold: diffusion.diffusion_threshold.unwrap_or(DEFAULT_THRESHOLD),
        edit_threshold: diffusion.nld.diffusion_edit_threshold,
        max_steps: diffusion.max_denoising_steps,
        extra_eos_token_ids: mlxcel::read_eos_token_ids(&args.model.model),
        loop_detection,
        ..MirGenerateOptions::default()
    }
}

/// The run of one token from which a block-diffusion answer gets a note.
const NOTED_RUN: usize = 32;

/// What to tell the user about repetition in a finished answer. A long run may
/// be what the prompt asked for, so this only ever adds a note.
fn repetition_note(
    finish_reason: NldFinishReason,
    mode: NldGenerationMode,
    generated: &[i32],
) -> Option<String> {
    if finish_reason == NldFinishReason::RepetitionLoop {
        return Some(
            "Note: MLXCEL_LOOP_DETECTION ended this answer because its last tokens repeat a pattern."
                .to_string(),
        );
    }
    let longest = generated
        .chunk_by(|a, b| a == b)
        .map(<[i32]>::len)
        .max()
        .unwrap_or(0);
    (mode == NldGenerationMode::Diffusion && longest >= NOTED_RUN).then(|| {
        format!(
            "Note: this answer has the same token (possibly whitespace) {longest} times in a row. If the prompt did not ask for that, block diffusion fell into a repetition loop: try --generation-mode linear_speculative or another --diffusion-block-length."
        )
    })
}

fn print_stats(
    stats: &MirGenerationStats,
    mode: NldGenerationMode,
    block_length: usize,
    profile: bool,
) {
    println!();
    println!();
    mlxcel::cli_status!(
        "[Generated {} tokens in {:.2}s = {:.2} tok/s]",
        stats.generated_tokens,
        stats.generation_time_s,
        stats.generation_tps()
    );
    if profile {
        mlxcel::cli_status!("[MIR Profile]");
        mlxcel::cli_status!(
            "  Prompt: {} tokens in {:.3}s = {:.2} tok/s",
            stats.prompt_tokens,
            stats.prompt_time_s,
            stats.prompt_tps()
        );
        let names = if mode == NldGenerationMode::LinearSpeculative {
            ["Rounds", "draft passes", "verify passes"]
        } else {
            ["Blocks", "denoising passes", "commit passes"]
        };
        mlxcel::cli_status!(
            "  {}: {}, {}: {}, {}: {}",
            names[0],
            stats.blocks,
            names[1],
            stats.canvas_passes,
            names[2],
            stats.causal_passes
        );
        mlxcel::cli_status!("  Block length: {block_length}");
        mlxcel::cli_status!("  Tokens per pass: {:.2}", stats.tokens_per_pass());
        mlxcel::cli_status!("  Finish reason: {:?}", stats.finish_reason);
    }
}

/// Run one block-diffusion or self-speculative generation for
/// `mlxcel generate`.
pub(crate) fn run_mir_generation(
    model: &DeepSeekV4Model,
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
        bail!("MIR is text-only; run with a text prompt (no --image/--audio/--video)");
    }
    let options = mir_options_from_args(
        args,
        mode,
        model.is_quantized(),
        resolve_loop_detection_env().unwrap_or_default(),
    );
    let echoed = print_generation_preamble(user_prompt, !args.generation.no_chat_template)?;

    let diffusion = &args.generation.diffusion;
    let output = BlockOutput::stdout(diffusion, tokenizer, prompt_tokens, &echoed);
    let mut generated: Vec<i32> = Vec::new();
    let mut on_token = |token_id| {
        generated.push(token_id);
        output.on_token(token_id);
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
        .generate_mir(prompt_tokens, mode, &options, &mut on_token, snapshots)
        .map_err(|e| anyhow!("{e}"))?;
    output.flush();
    output.finish();
    print_stats(&stats, mode, options.block_length, args.generation.profile);
    if let Some(note) = repetition_note(stats.finish_reason, mode, &generated) {
        mlxcel::cli_notice!("{note}");
    }
    print_token_ids_if_requested(prompt_tokens, &generated);
    mlxcel_core::clear_memory_cache();
    Ok(())
}

#[cfg(test)]
#[path = "generate_mir_tests.rs"]
mod tests;
