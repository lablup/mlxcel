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

//! Offline `mlxcel generate --draft-model` for Muse Glimmer with a
//! `DFlash2DraftModel` drafter (issue #4133): z-lab/Muse-Glimmer-30B-DFlash2
//! on Glimmer 1.0, meta-models/Muse-Glimmer-1.5-30B-INT4-assistant (or an MLX
//! conversion) on Glimmer 1.5.
//!
//! The burst is the server's (`DFlashTargetModel` on the Muse wrappers): the
//! sliding caches armed with a speculative buffer, the prompt in the pieces
//! `mlxcel generate` prefills without a drafter, the drafter's taps captured
//! over its context window, and the shared round loop. The drafter's selector
//! chain is deterministic, so sampling, penalties and the model's
//! suppressed-token bias run through the sampled verify rows, and at
//! temperature 0 the output is the target's own greedy continuation when the
//! exactness gate passes.

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anyhow::{Result, anyhow};
use mlxcel::models::MuseGlimmerTextWrapper;
use mlxcel::models::muse_glimmer::speculative_buffer_size;
use mlxcel_core::generate::{GenerationStats, LanguageModel, SamplingConfig};
use mlxcel_core::prefill_plan::{PrefillChunk, PrefillSplits};
use mlxcel_core::sampling::TokenBiasMap;

use super::generate_dflash::{drive_round_loop, inexact_error, load_paired_drafter};

/// Muse Glimmer drafting with a DFlash2 drafter. `target` is the text
/// decoder of the loaded checkpoint (the VLM wrapper's `text` for an image
/// checkpoint; the prompt is text-only here).
pub(super) fn run_muse_glimmer(
    target: &MuseGlimmerTextWrapper,
    draft_model_path: &Path,
    prompt_tokens: &[i32],
    max_tokens: usize,
    sampling_config: &SamplingConfig,
    block_size: usize,
    token_bias: TokenBiasMap,
) -> Result<(Vec<i32>, GenerationStats)> {
    let target_lm: &dyn LanguageModel = target;
    let (drafter, capture_layer_ids) = load_paired_drafter(
        draft_model_path,
        target_lm,
        |d| d.is_mixed_hidden_dflash2(),
        || {
            format!(
                "the target is a Muse Glimmer checkpoint and the drafter at {draft_model_path:?} \
                 is not a Muse Glimmer DFlash2 drafter; `mlxcel generate` drafts Glimmer with \
                 z-lab/Muse-Glimmer-30B-DFlash2 (1.0) or \
                 meta-models/Muse-Glimmer-1.5-30B-INT4-assistant (1.5). The Muse Glimmer \
                 assistant runs through mlxcel-server; drop --draft-model to run classic decode."
            )
        },
    )?;
    let trained = drafter.configured_block_size().unwrap_or(block_size);
    if !(2..=trained).contains(&block_size) {
        return Err(anyhow!(
            "the Muse Glimmer DFlash2 drafter serves verify blocks of 2..={trained} rows (its \
             trained block); got --draft-block-size {block_size}"
        ));
    }
    if !mlxcel_core::drafter::dflash::sampled_verify::sampled_verify_serves(sampling_config) {
        return Err(anyhow!(
            "--draft-model on Muse Glimmer samples each verify row independently and cannot \
             carry a feedback sampler's state (Mirostat, adaptive-p); drop that sampler or \
             --draft-model."
        ));
    }
    // The server burst's gate at the one width a DFlash2 drafter verifies
    // (it never runs the assistant's 4-row warm-up). Fails closed;
    // `MLXCEL_MTP_ALLOW_INEXACT=1` engages anyway.
    if !target.dflash_exactness_allows(block_size) {
        return Err(inexact_error("Muse Glimmer", block_size));
    }
    // The gate's memoized probe chains serve only further probes (issue
    // #4185); drop them before generation.
    target.release_probe_chains();
    mlxcel::cli_status!(
        "Muse Glimmer DFlash2 drafter loaded and bound (block_size = {block_size})."
    );
    let prefill_start = Instant::now();
    let mut caches = target.make_speculative_caches();
    target.enable_speculative_buffers(&mut caches, speculative_buffer_size(block_size));
    let prompt_arr = mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let verify_out = target
        .prefill_speculative_planned(
            &prompt_arr,
            &mut caches,
            &capture_layer_ids,
            PrefillChunk::process_default(),
            PrefillSplits::NONE,
            drafter.context_window(),
            &AtomicBool::new(false),
        )
        .ok_or_else(|| anyhow!("the Muse Glimmer prefill was cancelled"))?;
    drive_round_loop(
        target,
        drafter,
        &mut caches,
        verify_out,
        prompt_tokens,
        max_tokens,
        sampling_config,
        block_size,
        token_bias,
        prefill_start,
    )
}
