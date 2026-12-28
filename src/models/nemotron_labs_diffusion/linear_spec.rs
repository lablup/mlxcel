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

//! Self-speculative decoding (`linear_speculative`) for
//! Nemotron-Labs-Diffusion.
//!
//! A port of mlx-vlm `LanguageModel.linear_spec_generate` as `generate_blocks`
//! calls it (`threshold=0.0`, block length 32), where the draft is a single
//! forward:
//!
//! 1. The prompt is prefilled causally and the head picks the first token.
//! 2. Each round takes a window of `L` positions: the last accepted token
//!    followed by mask tokens. One bidirectional forward with the draft LoRA
//!    ([`super::lora`]) fills every mask position.
//! 3. A causal forward without the LoRA reads the drafted window and writes
//!    it to the caches. Its head gives the token after each position.
//! 4. The round accepts that head's first token, plus one more for every
//!    leading draft token the head reproduced. The caches are trimmed back
//!    to the accepted positions and the last accepted token opens the next
//!    window.
//! 5. The window doubles (up to `min(block_length, 32)`) after a fully
//!    accepted round and halves (down to 8) after a round that accepted at
//!    most half.
//!
//! Every emitted token is the causal head's own choice given the tokens
//! before it, so greedy output equals greedy autoregressive decoding up to
//! floating-point rounding. With `temperature > 0` the round compares two
//! independent samples (the reference does no rejection sampling), so the
//! output distribution is not exactly the autoregressive one.
//!
//! Every forward uses MLX's fast attention, as the reference's does.
//! `ar_weight` and the diffusion samplers do not apply.

use std::sync::atomic::Ordering;
use std::time::Instant;

use super::NemotronLabsDiffusionModel;
use super::forward::NldAttention;
use super::options::{NldFinishReason, NldGenerateOptions, NldGenerationStats, NldSpecRound};

/// The widest draft window (mlx-vlm `min(block_length, 32)`).
pub const MAX_DRAFT_WINDOW: usize = 32;
/// The draft window a generation starts with and never shrinks below.
pub const BASE_DRAFT_WINDOW: usize = 8;

/// Tokens a round accepts: the causal head's first token, plus one for every
/// leading position where it reproduced the draft (`ar[i] == block[i + 1]`),
/// capped at `budget`.
///
/// Used by: Nemotron-Labs-Diffusion and MIR (`models::mir::generate`).
pub fn accept_length(ar: &[i32], block: &[i32], budget: usize) -> usize {
    let matched = ar
        .iter()
        .zip(block.iter().skip(1))
        .take_while(|(a, b)| a == b)
        .count();
    (1 + matched).min(budget)
}

/// The next round's draft window: doubled (up to `max`) after a round that
/// accepted all `len` positions, halved (down to `base`) after one that
/// accepted at most half, otherwise unchanged.
pub fn next_draft_window(
    window: usize,
    accepted: usize,
    len: usize,
    base: usize,
    max: usize,
) -> usize {
    if accepted == len && window < max {
        max.min(window * 2)
    } else if accepted <= (len / 2).max(1) && window > base {
        base.max(window / 2)
    } else {
        window
    }
}

impl NemotronLabsDiffusionModel {
    /// Stream one self-speculative generation. `on_token` gets each accepted
    /// token and returns `false` to stop; EOS ends generation without being
    /// emitted.
    pub fn generate_linear_speculative_streaming<F: FnMut(i32) -> bool>(
        &self,
        prompt_tokens: &[i32],
        options: &NldGenerateOptions,
        on_token: F,
    ) -> Result<NldGenerationStats, String> {
        self.generate_linear_speculative_traced(prompt_tokens, options, on_token, |_| {})
    }

    /// [`Self::generate_linear_speculative_streaming`] that also reports
    /// every round to `on_round`.
    pub fn generate_linear_speculative_traced<F, T>(
        &self,
        prompt_tokens: &[i32],
        options: &NldGenerateOptions,
        mut on_token: F,
        mut on_round: T,
    ) -> Result<NldGenerationStats, String>
    where
        F: FnMut(i32) -> bool,
        T: FnMut(&NldSpecRound),
    {
        self.validate_prompt(prompt_tokens)?;
        if options.block_length == 0 {
            return Err("Nemotron-Labs-Diffusion: block length must be a positive integer".into());
        }
        let lora = self.draft_lora()?;
        let eos = self.stop_ids(options);
        let cancelled = || {
            options
                .cancel
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Relaxed))
        };
        let attention = NldAttention::Fast;
        let budget = options.max_new_tokens;
        let mut stats = NldGenerationStats::new(prompt_tokens.len());
        if budget == 0 {
            return Ok(stats);
        }

        let prefill_start = Instant::now();
        let mut caches = self.make_diffusion_caches();
        let last_hidden = self.prefill(prompt_tokens, &mut caches, attention);
        let mut next = self.next_token(&last_hidden, options);
        drop(last_hidden);
        mlxcel_core::clear_memory_cache();
        stats.prompt_time_s = prefill_start.elapsed().as_secs_f64().max(1e-9);
        stats.prompt_tps = prompt_tokens.len() as f64 / stats.prompt_time_s;
        let generation_start = Instant::now();
        let finish = |mut stats: NldGenerationStats| {
            stats.generation_time_s = generation_start.elapsed().as_secs_f64().max(1e-9);
            stats.generation_tps = stats.generated_tokens as f64 / stats.generation_time_s;
            Ok(stats)
        };

        if eos.contains(&next) {
            stats.finish_reason = NldFinishReason::Stop;
            return finish(stats);
        }
        stats.generated_tokens = 1;
        if !on_token(next) {
            stats.finish_reason = NldFinishReason::Aborted;
            return finish(stats);
        }

        let max_window = options.block_length.min(MAX_DRAFT_WINDOW);
        let base_window = max_window.min(BASE_DRAFT_WINDOW);
        let mut window = base_window;
        let mut total = 1usize;
        let mask = self.mask_token_id;
        'rounds: while total < budget {
            if cancelled() {
                stats.finish_reason = NldFinishReason::Aborted;
                break;
            }
            let len = window.min(budget - total);
            let mut block = vec![mask; len];
            block[0] = next;

            // Draft: one LoRA forward fills every position after the opening
            // token. The reference fills "every mask position", which would
            // also overwrite an opening token that happens to be the mask id;
            // the opening token is the causal head's choice and stays.
            if len > 1 {
                let ids = mlxcel_core::from_slice_i32(&block, &[1, len as i32]);
                let hidden = self.hidden_draft(&ids, &caches, lora);
                let draft = self.sample_rows(&hidden, options);
                stats.draft_forwards += 1;
                block[1..].copy_from_slice(&draft[1..]);
            }

            // Verify: the causal head's token after each drafted position.
            let ids = mlxcel_core::from_slice_i32(&block, &[1, len as i32]);
            let hidden = self.hidden_append(&ids, &mut caches, attention);
            let ar = self.sample_rows(&hidden, options);
            stats.verify_forwards += 1;
            stats.spec_rounds += 1;
            let accepted = accept_length(&ar, &block, budget - total);
            on_round(&NldSpecRound {
                window: len,
                draft_canvas: block.clone(),
                verify_tokens: ar.clone(),
                accepted,
            });

            // Keep the cache entries of the accepted positions only.
            let excess = (len - accepted) as i32;
            for cache in caches.iter_mut() {
                if excess > 0 {
                    cache.trim(excess);
                }
                cache.eval_state();
            }
            drop(hidden);
            mlxcel_core::clear_memory_cache();

            stats.accepted_tokens += accepted;
            total += accepted;
            next = ar[accepted - 1];
            for &token in &ar[..accepted] {
                if eos.contains(&token) {
                    stats.finish_reason = NldFinishReason::Stop;
                    break 'rounds;
                }
                stats.generated_tokens += 1;
                if !on_token(token) {
                    stats.finish_reason = NldFinishReason::Aborted;
                    break 'rounds;
                }
            }
            window = next_draft_window(window, accepted, len, base_window, max_window);
        }
        finish(stats)
    }
}
