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

//! DFlash speculative-decoding round-loop driver (B > 1, continuous
//! batching).
//!
//! Rust port of upstream
//! https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/speculative/dflash.py (_dflash_rounds_batch)
//! (`mlx-vlm` HEAD, lines 944-1098). sub-13.
//!
//! ## Scope
//!
//! **B >= 1, with continuous batching and per-row accept commits.**
//! The B = 1 fast path lives in the sibling
//! [`crate::drafter::dflash::round_loop`] module (sub-12)
//! and must NOT regress as a result of this implementation. The two
//! drivers share the [`SpeculativeTarget`] trait and the
//! [`speculative_walk`] helper; everything else is duplicated to keep
//! both hot paths optimal and obvious.
//!
//! ## What batched DFlash adds vs. the B = 1 path
//!
//! 1. **Per-row accept counts.** [`speculative_walk_batched`] returns a
//!    `Vec<usize>` of accept counts (one per row) and a `Vec<Vec<i32>>`
//!    of per-row emitted tokens. Rows in different speculative-walk
//!    states share the same verify-forward pass but diverge on what
//!    they accept.
//! 2. **Per-row accept commits (issue #2442), with the uniform clamp of
//!    issue #2353 behind `MLXCEL_DFLASH_PER_ROW_ACCEPTS=0`.** A target
//!    that reports [`SpeculativeTarget::supports_per_row_accepts`] and
//!    allows it for the current caches commits each row's own count: the
//!    target compacts each row's accepted block back to that row's logical
//!    end, masks the resulting stale gap from attention, rotates the block
//!    at per-row positions, and replays each GDN layer's state over the
//!    row's own prefix. Zeroing a short row's rejected tail is not enough:
//!    a zero key still scores `q . 0 = 0`, takes `exp(0)` weight in the
//!    softmax and dilutes that row's attention on every later step. The
//!    clamp arm remains for A/B attribution and for quantized or paged
//!    caches that cannot be compacted row by row. The walk's own counts
//!    stay in [`DFlashBatchedRunOutput::accept_lens`]; the committed ones
//!    are in [`DFlashBatchedRunOutput::committed_accept_lens`].
//! 3. **Per-row early-EOS / max-tokens stop.** When a row hits EOS or
//!    saturates `max_new_tokens`, it is frozen in place: subsequent
//!    verify-forwards still include that row (the batch shape stays
//!    stable) but emitted tokens are dropped on the floor. Mirrors the
//!    upstream `_dflash_rounds_batch` "stay-in-batch" semantics with
//!    the simplification that we do not filter caches — see the module
//!    docstring on the [`crate::drafter::dflash::round_loop`] for why
//!    cache filtering is out of scope for this sub-issue.
//! 4. **Left-padding awareness.** Rows with different prefill lengths
//!    are left-padded so the verify pass receives a `[B, block_size]`
//!    tensor where each row's draft block sits at the rightmost
//!    positions. The caller is responsible for the initial bonus
//!    tokens and hidden tensor having the right left-padding; the
//!    round-loop only forwards what the target produces and propagates
//!    the captured-hidden shape it gets back.
//!
//! ## Greedy parity gate
//!
//! At `temperature = 0.0`, the round loop must be byte-identical to
//! running [`crate::drafter::dflash::round_loop::DFlashGenerator::run`]
//! `B` times sequentially on the same prompts. The
//! [`tests::greedy_parity_against_single_row_run`] test pins that
//! invariant for `B = 4`.

use crate::drafter::{Drafter, DrafterError};
use crate::ffi::{self, MlxArray};
use crate::generate::{GenerationStats, SamplingConfig};
use crate::sampling::SamplerState;
use crate::speculative::round_observer::{RoundObserver, run_to_end};
use cxx::UniquePtr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::round_loop::SpeculativeTarget;
use super::sampled_verify::{sample_verify_rows, sample_window_row, uses_sampled_verify};

/// Per-row speculative-decoding walk (B >= 1).
///
/// Rust port of upstream
/// https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/speculative/common.py (_speculative_walk_batch).
///
/// Given `draft_tokens` of shape `[B][K-1]` (per-row drafter proposals)
/// and `target_tokens` of shape `[B][K]` (per-row target argmax over
/// the full verify block), plus per-row `budgets[r]` (remaining
/// `max_tokens - emitted[r]`):
///
/// - Accept the longest prefix of `draft_tokens[r]` that matches the
///   target's argmax (position-by-position).
/// - Take the target's argmax at the divergence position as the bonus.
/// - Truncate the resulting row to `budgets[r]`.
///
/// Returns `(accepted_per_row, new_tokens_per_row)` with the same
/// outer length `B`.
///
/// **Greedy parity at `temp = 0.0`**: the target's argmax determines
/// every token the loop emits for every row, identically to the B = 1
/// path. So the per-row walk is the natural lifting of [`super::round_loop::speculative_walk`]
/// to a batch of independent rows.
pub(crate) fn speculative_walk_batched(
    draft_tokens: &[Vec<i32>],
    target_tokens: &[Vec<i32>],
    budgets: &[usize],
) -> (Vec<usize>, Vec<Vec<i32>>) {
    let b = draft_tokens.len();
    debug_assert_eq!(
        target_tokens.len(),
        b,
        "speculative_walk_batched: draft and target row counts must match"
    );
    debug_assert_eq!(
        budgets.len(),
        b,
        "speculative_walk_batched: budgets row count must match"
    );

    let mut accepted_per_row: Vec<usize> = Vec::with_capacity(b);
    let mut new_tokens_per_row: Vec<Vec<i32>> = Vec::with_capacity(b);

    for r in 0..b {
        let d = &draft_tokens[r];
        let t = &target_tokens[r];
        let n = d.len().min(t.len().saturating_sub(0));

        // Position-by-position match up to the first divergence or the
        // end of the drafter's proposal list.
        let mut accepted = 0;
        while accepted < n {
            if accepted >= t.len() {
                break;
            }
            if d[accepted] != t[accepted] {
                break;
            }
            accepted += 1;
        }

        // Bonus token: target's choice at the divergence position (or
        // at the end of the block if the drafter matched everything).
        let bonus_idx = accepted.min(t.len().saturating_sub(1));
        let mut new_tokens: Vec<i32> = d[..accepted].to_vec();
        if bonus_idx < t.len() {
            new_tokens.push(t[bonus_idx]);
        }

        // Per-row budget truncation.
        let budget = budgets[r];
        if new_tokens.len() > budget {
            new_tokens.truncate(budget);
        }

        accepted_per_row.push(accepted);
        new_tokens_per_row.push(new_tokens);
    }

    (accepted_per_row, new_tokens_per_row)
}

/// Clamp one round's per-row walk to a single accept count that every row
/// commits (issue #2353).
///
/// Rust port of the ragged-acceptance clamp in upstream
/// https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/speculative/dflash.py (_dflash_rounds_batch)
/// (Blaizzy/mlx-vlm#2113).
///
/// A batched target cache is rectangular, so a rollback can keep only one
/// number of verify positions for every row. When the live rows' walks
/// accepted different counts, `uniform` is the smallest
/// `new_tokens[r].len() - 1` over the live rows, every row keeps at most
/// its first `uniform + 1` tokens, and every row's accept (finished rows
/// included, so the rollback sees a uniform slice) becomes `uniform`. The
/// last token a longer row keeps is one of its accepted draft tokens,
/// which equals the target's argmax at that position, so greedy output
/// stays exact; the tokens it drops are verified again next round.
///
/// When the live rows already agree nothing is truncated, and the finished
/// rows, whose emissions the round discards anyway, are aligned to the
/// live rows' count.
///
/// `finished[r]` marks rows that stopped in an earlier round. They do not
/// lower `uniform`. Returns whether a live row lost tokens, i.e. whether
/// the round was clamped.
pub(crate) fn clamp_uniform_acceptance(
    accepted: &mut [usize],
    new_tokens: &mut [Vec<i32>],
    finished: &[bool],
) -> bool {
    debug_assert_eq!(accepted.len(), new_tokens.len());
    debug_assert_eq!(accepted.len(), finished.len());
    let mut live = (0..accepted.len()).filter(|&r| !finished[r]);
    let Some(first) = live.next() else {
        return false;
    };
    let ragged = live.clone().any(|r| accepted[r] != accepted[first]);
    let uniform = if ragged {
        std::iter::once(first)
            .chain(live)
            .map(|r| new_tokens[r].len().saturating_sub(1))
            .min()
            .unwrap_or(0)
    } else {
        accepted[first]
    };

    let mut clamped = false;
    for r in 0..accepted.len() {
        if new_tokens[r].len() > uniform + 1 {
            clamped |= !finished[r];
            new_tokens[r].truncate(uniform + 1);
        }
        accepted[r] = uniform;
    }
    clamped
}

/// Set the accept count of each row that ended in an earlier round so that the
/// row follows the live row that is furthest along (issue #4403).
///
/// An ended row stays in the batch, and what a round keeps of its block is
/// nobody's output. The shared cache is as long as its longest row, so a row
/// that went on with its own walk could pass the live rows, by up to a block a
/// round, and lengthen the cache every one of them attends over. Following them
/// also keeps the round uniform, and its rollback cheap, once the rows are
/// level.
///
/// `row_valid_ends[r]` is row `r`'s valid length before the round, which adds
/// `accepted[r] + 1`. The live rows' counts are left alone, and nothing changes
/// when no row is live.
///
/// Used by: the per-row arm of [`DFlashBatchedGenerator::run_batched_observed`].
fn follow_live_rows(
    accepted: &mut [usize],
    row_valid_ends: &[i32],
    finished: &[bool],
    block_size: usize,
) {
    debug_assert_eq!(accepted.len(), row_valid_ends.len());
    debug_assert_eq!(accepted.len(), finished.len());
    let Some(front) = (0..accepted.len())
        .filter(|&r| !finished[r])
        .map(|r| row_valid_ends[r] + accepted[r] as i32 + 1)
        .max()
    else {
        return;
    };
    for r in (0..accepted.len()).filter(|&r| finished[r]) {
        let gap = usize::try_from(front - row_valid_ends[r] - 1).unwrap_or(0);
        accepted[r] = gap.min(block_size.saturating_sub(1));
    }
}

/// Per-row argmax over a `[B, seq_len, vocab]` logits tensor.
///
/// Returns `out[b][s]` = argmax of `logits[b, s, :]` for each (batch,
/// position). Materializes to a nested `Vec<Vec<i32>>` so the per-row
/// walk can iterate without re-querying MLX for each cell.
///
/// Mirrors upstream `sampler(verify_out.logits)` with the greedy
/// `sampler = argmax(axis=-1)` on the raw-verify path.
fn argmax_logits_per_row(
    logits: &MlxArray,
    batch_size: i32,
    seq_len: i32,
    token_bias: &crate::sampling::TokenBiasMap,
) -> Vec<Vec<i32>> {
    let shape = ffi::array_shape(logits);
    debug_assert_eq!(shape.len(), 3, "expected [B, seq_len, vocab] logits");
    debug_assert_eq!(shape[0], batch_size, "logits batch dim must match B");
    debug_assert_eq!(shape[1], seq_len, "logits seq dim must match block_size");

    // The request's token bias first, as classic decode applies it: a model
    // that suppresses its multimodal placeholder ids (issue #350; Muse
    // Glimmer, batched since issue #4132) must not let one win a verify
    // position. An empty bias is a no-op.
    let biased;
    let logits = if token_bias.is_empty() {
        logits
    } else {
        biased = crate::sampling::apply_token_bias(logits, token_bias);
        &*biased
    };
    // argmax_last_axis reduces over the trailing axis, producing [B, seq_len];
    // one contiguous host copy reads every cell.
    let argmax = ffi::argmax_last_axis(logits);
    ffi::eval(&argmax);
    let flat = super::materialize_argmax_i32_vec(&argmax, (batch_size * seq_len) as usize);
    flat.chunks(seq_len as usize).map(<[i32]>::to_vec).collect()
}

/// Round-loop run output for the batched driver.
///
/// Mirrors [`super::round_loop::DFlashRunOutput`] but with per-row
/// emitted tokens.
pub struct DFlashBatchedRunOutput {
    /// Per-row emitted tokens (does NOT include the per-row `first_bonus`
    /// tokens the caller passed into [`DFlashBatchedGenerator::run_batched`]
    /// — the caller is expected to have already streamed those out).
    pub tokens: Vec<Vec<i32>>,
    /// Per-round, per-row accept counts as the speculative walk measured
    /// them, before any accept policy. `accept_lens[r][i]` is the accept
    /// count for row `r` on round `i`.
    pub accept_lens: Vec<Vec<u32>>,
    /// Per-round, per-row accept counts the round committed to the target's
    /// caches. Under the uniform clamp every row of a round carries the same
    /// value; under per-row accepts (issue #2442) each row carries its own
    /// walk count. A live row emitted `committed_accept_lens[r][i] + 1`
    /// tokens on round `i`.
    pub committed_accept_lens: Vec<Vec<u32>>,
    /// Rounds whose live rows accepted different counts and were clamped to
    /// the shortest one (see `clamp_uniform_acceptance`). Always 0 under
    /// per-row accepts.
    pub clamped_rounds: usize,
    /// Wall-clock decode statistics. Prefill is the caller's
    /// responsibility (the loop runs after prefill).
    pub stats: GenerationStats,
}

/// B > 1 DFlash speculative-decoding round-loop driver.
///
/// Construction owns the boxed drafter and the runtime parameters; the
/// target is borrowed at call time via [`Self::run_batched`]. Shares
/// the [`SpeculativeTarget`] trait surface with the B = 1
/// [`super::round_loop::DFlashGenerator`] — the two are sibling drivers,
/// not a hierarchy.
pub struct DFlashBatchedGenerator {
    drafter: Box<dyn Drafter>,
    sampler: SamplingConfig,
    block_size: u32,
    /// Mask-token id reserved for future CLI override plumbing (see
    /// [`super::round_loop::DEFAULT_MASK_TOKEN_ID`]).
    #[allow(dead_code)]
    mask_token_id: i32,
    /// Commit each row's own accept count instead of clamping the round to
    /// the shortest live row (issue #2442). Requires a target that reports
    /// [`SpeculativeTarget::supports_per_row_accepts`].
    per_row_accepts: bool,
    /// One cancellation flag per row, or empty when no row can be cancelled.
    row_cancel: Vec<Arc<AtomicBool>>,
    /// Rows that end with their first bonus, or empty when none does.
    ended_rows: Vec<bool>,
}

/// Environment switch for the per-row accept port of issue #2442.
///
/// Per-row accepts are the default: on this host they measured 1.397x the
/// uniform clamp's aggregate throughput at B = 4 (committed accepts 1.036
/// against the clamp's 0.323 per row-round). Set `0` to restore the clamp.
pub const PER_ROW_ACCEPTS_ENV: &str = "MLXCEL_DFLASH_PER_ROW_ACCEPTS";

/// Default for [`DFlashBatchedGenerator::per_row_accepts`]: on unless
/// [`PER_ROW_ACCEPTS_ENV`](constant@PER_ROW_ACCEPTS_ENV) turns it off.
fn per_row_accepts_default() -> bool {
    match std::env::var(PER_ROW_ACCEPTS_ENV) {
        Ok(raw) => {
            let value = raw.trim();
            !(value == "0"
                || value.eq_ignore_ascii_case("false")
                || value.eq_ignore_ascii_case("off")
                || value.eq_ignore_ascii_case("no"))
        }
        Err(_) => true,
    }
}

impl DFlashBatchedGenerator {
    /// Construct a new batched generator with the given drafter, sampler,
    /// and block size.
    pub fn new(
        drafter: Box<dyn Drafter>,
        sampler: SamplingConfig,
        block_size: u32,
        mask_token_id: i32,
    ) -> Self {
        Self {
            drafter,
            sampler,
            block_size,
            mask_token_id,
            per_row_accepts: per_row_accepts_default(),
            row_cancel: Vec::new(),
            ended_rows: Vec::new(),
        }
    }

    /// Override the per-row accept policy (issue #2442).
    ///
    /// Measurement and tests set this explicitly so both arms run in one
    /// process; the production default comes from
    /// [`PER_ROW_ACCEPTS_ENV`](constant@PER_ROW_ACCEPTS_ENV).
    #[must_use]
    pub fn with_per_row_accepts(mut self, enabled: bool) -> Self {
        self.per_row_accepts = enabled;
        self
    }

    /// Give each row a flag that ends it, one per row in batch order (issue
    /// #4307). Each round starts by reading them: a row whose flag is set is
    /// finished as one that hit a stop token is, and the other rows' tokens
    /// do not change.
    #[must_use]
    pub fn with_row_cancel(mut self, flags: Vec<Arc<AtomicBool>>) -> Self {
        self.row_cancel = flags;
        self
    }

    /// Mark the rows whose request ended on its first bonus, one flag per row
    /// in batch order. They emit nothing.
    #[must_use]
    pub fn with_ended_rows(mut self, ended: Vec<bool>) -> Self {
        self.ended_rows = ended;
        self
    }

    /// Convenience constructor that uses the default block size and
    /// mask-token id from [`super::round_loop`].
    pub fn with_drafter(drafter: Box<dyn Drafter>, sampler: SamplingConfig) -> Self {
        Self::new(
            drafter,
            sampler,
            super::round_loop::DEFAULT_BLOCK_SIZE,
            super::round_loop::DEFAULT_MASK_TOKEN_ID,
        )
    }

    /// Drafter handle for tests that need to inspect drafter state.
    pub fn drafter(&self) -> &dyn Drafter {
        self.drafter.as_ref()
    }

    /// Drafter mutable handle for tests / advanced callers.
    pub fn drafter_mut(&mut self) -> &mut dyn Drafter {
        self.drafter.as_mut()
    }

    /// Consume the generator and return the boxed drafter handle.
    ///
    /// Used by the server-side batched speculative burst path so a loaded drafter can be reused across multiple batched
    /// bursts on the same worker thread without re-loading from disk.
    /// Mirrors [`super::round_loop::DFlashGenerator::into_drafter`] for
    /// the B > 1 driver.
    pub fn into_drafter(self) -> Box<dyn Drafter> {
        self.drafter
    }

    /// Run the batched DFlash round loop.
    ///
    /// # Arguments
    ///
    /// - `target` — implements [`SpeculativeTarget`] over the target
    ///   model's cache type.
    /// - `target_lm` — `&dyn LanguageModel` for the
    ///   [`Drafter::bind`] capability smoke test (the drafter uses this
    ///   only at bind / reset time; the hot path goes through `target`).
    /// - `caches` — the target's per-layer cache slice, already filled
    ///   by the caller's batched prefill at shape `[B, ...]` per layer.
    ///   The round loop will advance and selectively rewind these
    ///   caches (per-row).
    /// - `first_bonus` — per-row first-bonus tokens sampled from the
    ///   target's last logits after prefill. Length `B`. The loop does
    ///   NOT emit these tokens (the caller already streamed them); they
    ///   are used only to seed the first per-row verify-input.
    /// - `first_hidden` — multi-layer hidden concatenation at the last
    ///   position of the prefill, shape `[B, 1, num_capture_layers *
    ///   hidden_size]`. Caller is responsible for building this; the
    ///   round-loop only consumes it.
    /// - `stop_tokens` — token ids that should stop a row. The loop
    ///   freezes-in-place any row that emits a matching id. Empty
    ///   slice = no EOS stop (the loop runs every row to
    ///   `max_new_tokens`).
    /// - `max_new_tokens` — per-row generation budget INCLUDING the
    ///   first-bonus token. Each row emits at most `max_new_tokens - 1`
    ///   further tokens.
    ///
    /// # Returns
    ///
    /// A [`DFlashBatchedRunOutput`] carrying per-row emitted tokens (excludes
    /// the per-row `first_bonus`) and per-round, per-row accept counts.
    ///
    /// # Errors
    ///
    /// Propagates [`DrafterError`] from the drafter's `draft_block_batched` /
    /// `reset` / `bind` calls.
    // Same shape as the B = 1 `run` plus per-row inputs; further
    // collapsing would obscure the per-row contract. The classic
    // sibling B = 1 path on `DFlashGenerator::run` carries 7 args; the
    // batched peer here adds `stop_tokens` as a slice to keep the EOS
    // contract identical between the two drivers.
    #[allow(clippy::too_many_arguments)]
    pub fn run_batched<T: SpeculativeTarget>(
        &mut self,
        target: &T,
        target_lm: &dyn crate::generate::LanguageModel,
        caches: &mut [T::Cache],
        first_bonus: &[i32],
        first_hidden: UniquePtr<MlxArray>,
        stop_tokens: &[i32],
        max_new_tokens: usize,
    ) -> Result<DFlashBatchedRunOutput, DrafterError> {
        self.run_batched_inner(
            target,
            target_lm,
            caches,
            first_bonus,
            first_hidden,
            stop_tokens,
            max_new_tokens,
            &[],
            &mut run_to_end,
        )
    }

    /// Run with unpadded prompt tokens for each row. History-dependent target
    /// sampling sees these tokens, the first bonus and only committed output.
    #[allow(clippy::too_many_arguments)]
    pub fn run_batched_with_prompt_tokens<T: SpeculativeTarget>(
        &mut self,
        target: &T,
        target_lm: &dyn crate::generate::LanguageModel,
        caches: &mut [T::Cache],
        first_bonus: &[i32],
        first_hidden: UniquePtr<MlxArray>,
        stop_tokens: &[i32],
        max_new_tokens: usize,
        prompt_tokens_per_row: &[Vec<i32>],
    ) -> Result<DFlashBatchedRunOutput, DrafterError> {
        self.run_batched_observed(
            target,
            target_lm,
            caches,
            first_bonus,
            first_hidden,
            stop_tokens,
            max_new_tokens,
            prompt_tokens_per_row,
            &mut run_to_end,
        )
    }

    /// [`Self::run_batched_with_prompt_tokens`] with `observer` called for each
    /// live row after every round. A `Break` ends the row as a stop token does:
    /// it keeps its place in the batch and emits nothing more. `first_bonus` is
    /// the caller's, so the observer never sees it; a row it already ended goes
    /// in through [`Self::with_ended_rows`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_batched_observed<T: SpeculativeTarget>(
        &mut self,
        target: &T,
        target_lm: &dyn crate::generate::LanguageModel,
        caches: &mut [T::Cache],
        first_bonus: &[i32],
        first_hidden: UniquePtr<MlxArray>,
        stop_tokens: &[i32],
        max_new_tokens: usize,
        prompt_tokens_per_row: &[Vec<i32>],
        observer: &mut RoundObserver<'_>,
    ) -> Result<DFlashBatchedRunOutput, DrafterError> {
        if prompt_tokens_per_row.len() != first_bonus.len() {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "expected {} prompt rows for batched verify; got {}",
                    first_bonus.len(),
                    prompt_tokens_per_row.len()
                ),
            });
        }
        self.run_batched_inner(
            target,
            target_lm,
            caches,
            first_bonus,
            first_hidden,
            stop_tokens,
            max_new_tokens,
            prompt_tokens_per_row,
            observer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batched_inner<T: SpeculativeTarget>(
        &mut self,
        target: &T,
        target_lm: &dyn crate::generate::LanguageModel,
        caches: &mut [T::Cache],
        first_bonus: &[i32],
        first_hidden: UniquePtr<MlxArray>,
        stop_tokens: &[i32],
        max_new_tokens: usize,
        prompt_tokens_per_row: &[Vec<i32>],
        observer: &mut RoundObserver<'_>,
    ) -> Result<DFlashBatchedRunOutput, DrafterError> {
        // Bind + reset the drafter against the target.
        self.drafter.bind(target_lm)?;
        self.drafter.reset(target_lm)?;

        let batch_size = first_bonus.len();
        if batch_size == 0 {
            return Err(DrafterError::DraftFailed {
                reason: "DFlash batched round loop requires B >= 1; got first_bonus = []"
                    .to_string(),
            });
        }
        if !self.row_cancel.is_empty() && self.row_cancel.len() != batch_size {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "expected {batch_size} row cancellation flags; got {}",
                    self.row_cancel.len()
                ),
            });
        }
        if !self.ended_rows.is_empty() && self.ended_rows.len() != batch_size {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "expected {batch_size} ended-row flags; got {}",
                    self.ended_rows.len()
                ),
            });
        }

        let mut tokens_out: Vec<Vec<i32>> = (0..batch_size).map(|_| Vec::new()).collect();
        let mut accept_lens_per_row: Vec<Vec<u32>> = (0..batch_size).map(|_| Vec::new()).collect();
        let mut committed_lens_per_row: Vec<Vec<u32>> =
            (0..batch_size).map(|_| Vec::new()).collect();
        let mut clamped_rounds: usize = 0;

        if max_new_tokens <= 1 {
            // First bonus is the caller's own; no further work.
            return Ok(DFlashBatchedRunOutput {
                tokens: tokens_out,
                accept_lens: accept_lens_per_row,
                committed_accept_lens: committed_lens_per_row,
                clamped_rounds,
                stats: build_zero_stats(),
            });
        }

        let decode_start = Instant::now();

        let sampled_verify = uses_sampled_verify(self.drafter.as_ref(), &self.sampler);
        let needs_history = sampled_verify && self.sampler.needs_token_history();
        if needs_history && prompt_tokens_per_row.is_empty() {
            return Err(DrafterError::DraftFailed {
                reason: "history-dependent verification requires run_batched_with_prompt_tokens"
                    .into(),
            });
        }
        let block_size_cfg = self.block_size as usize;
        let capture_layer_ids = self
            .drafter
            .dflash_target_layer_ids()
            .filter(|ids| !ids.is_empty())
            .map(<[usize]>::to_vec)
            .unwrap_or_else(|| target.capture_layer_ids().to_vec());

        // Per-row state. `b[r]` is the active bonus for row r. `emitted[r]`
        // counts every token the caller has seen for row r including the
        // first bonus. `finished[r]` flags rows that have hit EOS,
        // saturated max_new_tokens, been ended by the observer or been
        // cancelled.
        let mut b: Vec<i32> = first_bonus.to_vec();
        let mut emitted: Vec<usize> = vec![1; batch_size];
        let mut finished = self.ended_rows.clone();
        finished.resize(batch_size, false);
        // Row `r`'s penalty state for the whole run (issue #4356). It absorbs
        // each committed token once, and rebuilds itself when a clamp shortened
        // the history it had read.
        let mut penalty_states: Vec<Option<SamplerState>> = (0..batch_size).map(|_| None).collect();

        // Per-row accept layout (issue #2442). `row_valid_ends[r]` is row
        // `r`'s logical target position count: the length of the contiguous
        // valid prefix in its cache. All rows start at the prefill offset and
        // then diverge by their own accepts. The uniform-clamp arm leaves this
        // empty and never reads it.
        let per_row = self.per_row_accepts
            && target.supports_per_row_accepts()
            && target.row_layout_supported(caches);
        let mut row_valid_ends: Vec<i32> = if per_row {
            let offset = T::batch_cache_offset(caches);
            vec![offset; batch_size]
        } else {
            Vec::new()
        };

        // Hidden tensor of shape [B, T, dim]; T grows / shrinks each
        // round per the captured-hidden slice contract.
        let mut hidden: UniquePtr<MlxArray> = first_hidden;
        let mut total_emitted: usize = emitted.iter().sum();
        let mut drafting_stopped = false;

        loop {
            for (done, cancelled) in finished.iter_mut().zip(&self.row_cancel) {
                *done |= cancelled.load(Ordering::Relaxed);
            }
            // Stop when every row is finished. We do NOT short-circuit on
            // "all rows reached max" — the loop's exit gate below catches
            // that via `bs <= 1`.
            if finished.iter().all(|&f| f) {
                break;
            }

            // Per-round draft-block length: bs = min(block_total, min(remaining_active)).
            // Mirrors upstream
            //   remaining = [max(1, max_tokens - emitted[orig] + 1) for ... in active]
            //   bs = min(block_total, min(remaining))
            //
            // **Active-only**: finished rows are frozen in place and
            // must NOT participate in the bs computation — they would
            // collapse `bs` to 1 as soon as any row finishes and stall
            // the entire batch (load-bearing for the per-row early-EOS
            // contract). Upstream's `_dflash_rounds_batch` achieves the
            // same effect by filtering `active_idx` out of `remaining`;
            // we keep finished rows in the batch shape but skip them
            // here.
            let remaining_min: usize = (0..batch_size)
                .filter(|&r| !finished[r])
                .map(|r| {
                    // max(1, max_new_tokens - emitted[r] + 1)
                    max_new_tokens
                        .saturating_sub(emitted[r])
                        .saturating_add(1)
                        .max(1)
                })
                .min()
                .unwrap_or(1);
            let bs = block_size_cfg.min(remaining_min);
            if bs <= 1 {
                break;
            }

            // ---- Draft ----
            // Build the per-row bonus slice. For finished rows, we still
            // need a token to seed the verify-forward; reuse the last
            // bonus (it will be discarded on emit).
            // A non-finite draft (issue #4172) stops drafting for the rest of
            // this window: every later round verifies `[bonus, bonus, ...]`
            // at the same width, so each row still emits at least its verify
            // token per round and the output stays classic decode's.
            let draft_tokens_per_row = if drafting_stopped {
                b.iter().map(|&bonus| vec![bonus; bs - 1]).collect()
            } else {
                match self.drafter.draft_block_batched(
                    &b,
                    Some(hidden.as_ref().expect("hidden must be Some")),
                    bs,
                    &self.sampler,
                ) {
                    Ok(proposals) => proposals,
                    Err(DrafterError::NonFiniteDraft { rows }) => {
                        tracing::warn!(
                            ?rows,
                            batch_size,
                            "DFlash batched drafter produced non-finite draft scores; drafting \
                             stops for the rest of this window and every row keeps verifying, \
                             so output stays classic decode's"
                        );
                        drafting_stopped = true;
                        b.iter().map(|&bonus| vec![bonus; bs - 1]).collect()
                    }
                    Err(error) => return Err(error),
                }
            };
            debug_assert_eq!(
                draft_tokens_per_row.len(),
                batch_size,
                "DFlash batched drafter must return B per-row proposals"
            );
            debug_assert!(
                draft_tokens_per_row.iter().all(|p| p.len() == bs - 1),
                "DFlash batched drafter rows must each have bs - 1 proposals"
            );

            // ---- Verify ----
            // Build the verify input as [B, bs] where row r is
            // [b[r], d_r[0], ..., d_r[bs-2]]. We flatten into a single
            // Vec<i32> for the FFI factory.
            let mut verify_buf: Vec<i32> = Vec::with_capacity(batch_size * bs);
            for r in 0..batch_size {
                verify_buf.push(b[r]);
                verify_buf.extend_from_slice(&draft_tokens_per_row[r]);
            }
            let verify_input = ffi::from_slice_i32(&verify_buf, &[batch_size as i32, bs as i32]);
            let verify_out = if per_row {
                target.verify_forward_with_row_layout(
                    &verify_input,
                    caches,
                    &capture_layer_ids,
                    &row_valid_ends,
                )
            } else {
                target.verify_forward_with_capture_layers(&verify_input, caches, &capture_layer_ids)
            };

            let logits = target.verify_logits(&verify_out);
            let target_tokens_per_row = if sampled_verify {
                let vocab = ffi::array_shape(logits)[2];
                (0..batch_size)
                    .map(|r| {
                        if finished[r] {
                            return Vec::new();
                        }
                        // Reconstruct from emitted output, not the previous walk:
                        // a uniform clamp can discard correctly predicted tokens.
                        let history = if needs_history {
                            prompt_tokens_per_row[r]
                                .iter()
                                .chain(std::iter::once(&first_bonus[r]))
                                .chain(&tokens_out[r])
                                .copied()
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let row_logits = ffi::slice(
                            logits,
                            &[r as i32, 0, 0],
                            &[r as i32 + 1, bs as i32, vocab],
                        );
                        let draft = &draft_tokens_per_row[r];
                        let state = &mut penalty_states[r];
                        // Without prompts there is no position to key a draw by.
                        let Some(prompt) = prompt_tokens_per_row.get(r) else {
                            return sample_verify_rows(
                                &row_logits,
                                draft,
                                &self.sampler,
                                history,
                                state,
                                None,
                            )
                            .0;
                        };
                        // Position 0 follows the prompt, the first bonus and
                        // the row's emitted tokens (#4135).
                        let base_position = prompt.len() + 1 + tokens_out[r].len();
                        sample_window_row(
                            &row_logits,
                            draft,
                            &self.sampler,
                            history,
                            state,
                            base_position,
                        )
                    })
                    .collect()
            } else {
                argmax_logits_per_row(
                    logits,
                    batch_size as i32,
                    bs as i32,
                    &self.sampler.token_bias,
                )
            };

            // ---- Walk (per-row) ----
            let budgets: Vec<usize> = (0..batch_size)
                .map(|r| max_new_tokens.saturating_sub(emitted[r]))
                .collect();
            let (mut accepted_per_row, mut new_tokens_per_row) =
                speculative_walk_batched(&draft_tokens_per_row, &target_tokens_per_row, &budgets);

            // Record per-row accept lens. Finished rows still get an
            // entry (consistent shape across rounds) but the value is
            // the walk's count; the round simply discards their emissions.
            // Recorded before the clamp below, so the statistics report
            // what the drafter actually got right.
            for r in 0..batch_size {
                accept_lens_per_row[r].push(accepted_per_row[r] as u32);
            }

            // ---- Accept (uniform clamp or per-row, issue #2442) ----
            // The clamp arm commits the shortest live row's accept into the
            // rectangular caches before any token is emitted. The per-row arm
            // commits each live row's own walk count, and an ended row follows
            // the live ones; the target compacts its per-row cache prefixes and
            // replays GDN state in the rollback below. `clamped_rounds` stays 0
            // on the per-row arm.
            if per_row {
                follow_live_rows(&mut accepted_per_row, &row_valid_ends, &finished, bs);
            } else if clamp_uniform_acceptance(
                &mut accepted_per_row,
                &mut new_tokens_per_row,
                &finished,
            ) {
                clamped_rounds += 1;
            }
            for r in 0..batch_size {
                committed_lens_per_row[r].push(accepted_per_row[r] as u32);
            }

            // ---- Emit (per-row, frozen rows dropped) ----
            for r in 0..batch_size {
                if finished[r] {
                    continue;
                }
                let mut ended = false;
                let seen = tokens_out[r].len();
                for tok in &new_tokens_per_row[r] {
                    tokens_out[r].push(*tok);
                    emitted[r] += 1;
                    if stop_tokens.contains(tok) {
                        ended = true;
                        break;
                    }
                    if emitted[r] >= max_new_tokens {
                        break;
                    }
                }
                ended |= observer(r, &tokens_out[r][seen..], &[]).is_break();
                if ended || emitted[r] >= max_new_tokens {
                    finished[r] = true;
                }
            }

            // ---- Update bonus + next-round hidden ----
            //
            // Upstream:
            //   for j in range(n_active):
            //       orig = active_idx[j]
            //       if new_tokens_list[j]:
            //           b[orig] = new_tokens_list[j][-1]
            //
            // We update the bonus for every row (frozen or not). Frozen
            // rows keep using their last bonus on subsequent verify
            // forwards; this is harmless because their emissions are
            // dropped on the floor.
            for r in 0..batch_size {
                if let Some(last) = new_tokens_per_row[r].last() {
                    b[r] = *last;
                }
            }

            if finished.iter().all(|&f| f) {
                break;
            }

            // Compute the next-round hidden slice. Mirrors upstream:
            //   if min_accepted < bs - 1:
            //       max_a = max(accepted_per_row)
            //       hidden = hidden_full[:, : max_a + 1, :]
            //   else:
            //       hidden = hidden_full
            //
            // The clamp arm has `min_accepted == max_accepted`, so its drafter
            // context matches the committed accept. The per-row arm keeps the
            // drafter's context rectangular (and identical to what the clamp
            // arm would have fed it) at the shortest live row's committed
            // prefix; rows that committed more re-verify their extra tokens
            // through the target, which is what keeps the emitted stream exact.
            let min_accepted = accepted_per_row.iter().copied().min().unwrap_or(0);
            let max_accepted = accepted_per_row.iter().copied().max().unwrap_or(0);
            let drafter_ctx = if per_row {
                (0..batch_size)
                    .filter(|&r| !finished[r])
                    .map(|r| accepted_per_row[r] + 1)
                    .min()
                    .unwrap_or(1)
            } else {
                max_accepted + 1
            };

            let full_hidden = target.concat_hidden_for_drafter(&verify_out);
            hidden = if drafter_ctx < bs {
                let full_shape = ffi::array_shape(&full_hidden);
                debug_assert_eq!(
                    full_shape.len(),
                    3,
                    "concat_hidden_for_drafter must return a 3D [B, bs, dim] tensor"
                );
                ffi::slice(
                    &full_hidden,
                    &[0, 0, 0],
                    &[full_shape[0], drafter_ctx as i32, full_shape[2]],
                )
            } else {
                full_hidden
            };

            // ---- Rollback ----
            //
            // The verify forward advanced every row's caches by `bs` tokens.
            // The clamp arm committed the same `accepted` in every row, so it
            // trims `bs - (accepted + 1)` and replays one uniform prefix. The
            // per-row arm hands each row's own accepted prefix to the target,
            // which compacts the attention caches back to per-row contiguous
            // prefixes and replays each row's GDN state over its own prefix.
            let accepted_i32: Vec<i32> = accepted_per_row.iter().map(|&a| a as i32).collect();
            if per_row {
                target.rollback_partial_batched_rows(
                    caches,
                    &verify_out,
                    &accepted_i32,
                    &row_valid_ends,
                    bs as i32,
                );
                for r in 0..batch_size {
                    row_valid_ends[r] += accepted_i32[r] + 1;
                }
            } else {
                debug_assert_eq!(
                    min_accepted, max_accepted,
                    "the uniform-accept clamp must leave one accept count per round"
                );
                if min_accepted + 1 < bs {
                    target.rollback_partial_batched(caches, &verify_out, &accepted_i32, bs as i32);
                }
            }

            // Periodic memory cache clear, backend-aware cadence (#627): fires when
            // the cumulative emitted count crosses a cadence boundary. Disabled by
            // default on CUDA, 256 on Metal/CPU, MLXCEL_CACHE_CLEAR_INTERVAL overrides.
            let new_total: usize = emitted.iter().sum();
            if crate::memory::should_clear_cache_crossing(
                total_emitted,
                new_total,
                crate::memory::cache_clear_interval(),
            ) {
                ffi::clear_memory_cache();
            }
            total_emitted = new_total;
        }

        let stats = GenerationStats {
            prompt_tokens: 0,
            generated_tokens: tokens_out.iter().map(|v| v.len()).sum(),
            prefill_time_ms: 0.0,
            decode_time_ms: decode_start.elapsed().as_secs_f64() * 1000.0,
            prefill_tok_per_sec: 0.0,
            decode_tok_per_sec: tokens_per_second(
                tokens_out.iter().map(|v| v.len()).sum(),
                decode_start.elapsed(),
            ),
        };

        Ok(DFlashBatchedRunOutput {
            tokens: tokens_out,
            accept_lens: accept_lens_per_row,
            committed_accept_lens: committed_lens_per_row,
            clamped_rounds,
            stats,
        })
    }
}

/// Zero generation stats, used when [`DFlashBatchedGenerator::run_batched`]
/// short-circuits.
fn build_zero_stats() -> GenerationStats {
    GenerationStats {
        prompt_tokens: 0,
        generated_tokens: 0,
        prefill_time_ms: 0.0,
        decode_time_ms: 0.0,
        prefill_tok_per_sec: 0.0,
        decode_tok_per_sec: 0.0,
    }
}

/// Compute decode throughput in tokens/sec, guarding against
/// divide-by-zero.
fn tokens_per_second(tokens: usize, elapsed: Duration) -> f64 {
    let secs = elapsed.as_secs_f64();
    if secs > 0.0 {
        tokens as f64 / secs
    } else {
        0.0
    }
}

#[cfg(test)]
#[path = "round_loop_batched_sampled_tests.rs"]
mod sampled_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drafter::{DrafterKind, SharedKv};
    use crate::generate::LanguageModel;
    use crate::layers::KVCache;
    use crate::weights::WeightMap;
    use std::cell::Cell;
    use std::ops::ControlFlow;
    use std::rc::Rc;

    // ============================================================
    // Per-row speculative walk tests
    // ============================================================

    /// All rows accept the full prefix when the drafter matches the
    /// target position-by-position.
    /// The verify argmax applies the request's token bias before reducing
    /// (issues #350 and #4132): a suppressed id that holds the raw maximum
    /// never wins a position, and every cell is read back in row order.
    #[test]
    fn argmax_per_row_applies_the_token_bias() {
        // [2, 2, 3]: token 2 is the raw maximum everywhere except row 1 pos 1.
        let logits = ffi::from_slice_f32(
            &[0.0, 1.0, 5.0, 2.0, 0.0, 5.0, 1.0, 0.0, 5.0, 0.0, 3.0, 1.0],
            &[2, 2, 3],
        );
        let none = crate::sampling::TokenBiasMap::new();
        assert_eq!(
            argmax_logits_per_row(&logits, 2, 2, &none),
            vec![vec![2, 2], vec![2, 1]]
        );
        let mut suppress = crate::sampling::TokenBiasMap::new();
        suppress.suppress_tokens(&[2]);
        assert_eq!(
            argmax_logits_per_row(&logits, 2, 2, &suppress),
            vec![vec![1, 0], vec![0, 1]]
        );
    }

    #[test]
    fn speculative_walk_batched_full_prefix_each_row() {
        let draft = vec![vec![10, 20, 30], vec![40, 50, 60]];
        let target = vec![vec![10, 20, 30, 99], vec![40, 50, 60, 88]];
        let budgets = vec![100, 100];
        let (accepted, new_tokens) = speculative_walk_batched(&draft, &target, &budgets);
        assert_eq!(accepted, vec![3, 3]);
        assert_eq!(new_tokens, vec![vec![10, 20, 30, 99], vec![40, 50, 60, 88]]);
    }

    /// Different rows accept different lengths in the same batch (the
    /// load-bearing per-row divergence test).
    #[test]
    fn speculative_walk_batched_per_row_divergence() {
        // Row 0: full match (accept 3, bonus 99).
        // Row 1: mismatch at position 1 (accept 1, bonus 51 — target's
        //        choice at divergence position).
        // Row 2: mismatch at position 0 (accept 0, bonus 70).
        let draft = vec![vec![10, 20, 30], vec![40, 99, 99], vec![99, 99, 99]];
        let target = vec![
            vec![10, 20, 30, 99],
            vec![40, 51, 52, 53],
            vec![70, 71, 72, 73],
        ];
        let budgets = vec![100, 100, 100];
        let (accepted, new_tokens) = speculative_walk_batched(&draft, &target, &budgets);
        assert_eq!(accepted, vec![3, 1, 0]);
        assert_eq!(
            new_tokens,
            vec![vec![10, 20, 30, 99], vec![40, 51], vec![70]]
        );
    }

    /// Per-row budgets truncate each row independently.
    #[test]
    fn speculative_walk_batched_per_row_budget_truncation() {
        let draft = vec![vec![10, 20, 30], vec![40, 50, 60]];
        let target = vec![vec![10, 20, 30, 99], vec![40, 50, 60, 88]];
        // Row 0 has budget 2 (truncate to 2 tokens), row 1 has budget 4
        // (no truncation, all 4 emit).
        let budgets = vec![2, 4];
        let (_, new_tokens) = speculative_walk_batched(&draft, &target, &budgets);
        assert_eq!(new_tokens, vec![vec![10, 20], vec![40, 50, 60, 88]]);
    }

    /// Zero-budget row emits no tokens (defensive case for finished
    /// rows that still pass through the walk).
    #[test]
    fn speculative_walk_batched_zero_budget_emits_empty() {
        let draft = vec![vec![10, 20, 30]];
        let target = vec![vec![10, 20, 30, 99]];
        let budgets = vec![0];
        let (accepted, new_tokens) = speculative_walk_batched(&draft, &target, &budgets);
        assert_eq!(accepted, vec![3]);
        assert_eq!(new_tokens, vec![Vec::<i32>::new()]);
    }

    // ============================================================
    // Uniform-accept clamp tests (issue #2353)
    // ============================================================

    /// Ragged accepts `[3, 1, 2]` with full budgets clamp to `[1, 1, 1]`:
    /// every row keeps its first two tokens (one accepted draft plus the
    /// token at position 1, which for the longer rows is their accepted
    /// draft token there).
    #[test]
    fn clamp_uniform_acceptance_cuts_ragged_rows_to_the_shortest() {
        let draft = vec![vec![10, 20, 30], vec![40, 99, 99], vec![70, 80, 99]];
        let target = vec![
            vec![10, 20, 30, 31],
            vec![40, 51, 52, 53],
            vec![70, 80, 81, 82],
        ];
        let (mut accepted, mut new_tokens) =
            speculative_walk_batched(&draft, &target, &[100, 100, 100]);
        assert_eq!(accepted, vec![3, 1, 2]);

        let clamped =
            clamp_uniform_acceptance(&mut accepted, &mut new_tokens, &[false, false, false]);

        assert!(clamped);
        assert_eq!(accepted, vec![1, 1, 1]);
        assert_eq!(new_tokens, vec![vec![10, 20], vec![40, 51], vec![70, 80]]);
    }

    /// A row that finished in an earlier round does not lower `uniform`,
    /// but its accept is aligned so the rollback slice stays uniform.
    #[test]
    fn clamp_uniform_acceptance_ignores_finished_rows() {
        let mut accepted = vec![3, 0, 2];
        let mut new_tokens = vec![vec![1, 2, 3, 4], vec![], vec![5, 6, 7]];

        let clamped =
            clamp_uniform_acceptance(&mut accepted, &mut new_tokens, &[false, true, false]);

        assert!(clamped);
        assert_eq!(accepted, vec![2, 2, 2]);
        assert_eq!(new_tokens, vec![vec![1, 2, 3], vec![], vec![5, 6, 7]]);
    }

    /// Live rows that agree are left alone; only finished rows are
    /// aligned, and that is not a clamped round. B = 1 is the trivial case.
    #[test]
    fn clamp_uniform_acceptance_is_a_no_op_when_live_rows_agree() {
        let mut accepted = vec![2, 5, 2];
        let mut new_tokens = vec![vec![1, 2, 3], vec![9; 6], vec![4, 5, 6]];
        let clamped =
            clamp_uniform_acceptance(&mut accepted, &mut new_tokens, &[false, true, false]);
        assert!(!clamped);
        assert_eq!(accepted, vec![2, 2, 2]);
        assert_eq!(new_tokens[0], vec![1, 2, 3]);
        assert_eq!(new_tokens[2], vec![4, 5, 6]);

        let mut accepted = vec![4];
        let mut new_tokens = vec![vec![1, 2, 3, 4, 5]];
        assert!(!clamp_uniform_acceptance(
            &mut accepted,
            &mut new_tokens,
            &[false]
        ));
        assert_eq!(accepted, vec![4]);
        assert_eq!(new_tokens, vec![vec![1, 2, 3, 4, 5]]);
    }

    /// A live row cut short by its budget sets `uniform` from the tokens it
    /// can still emit: with one token of budget left every row emits one
    /// token and commits zero drafts.
    #[test]
    fn clamp_uniform_acceptance_respects_a_budget_truncated_row() {
        let draft = vec![vec![10, 20, 30], vec![40, 99, 99]];
        let target = vec![vec![10, 20, 30, 31], vec![40, 51, 52, 53]];
        let (mut accepted, mut new_tokens) = speculative_walk_batched(&draft, &target, &[1, 100]);
        assert_eq!(accepted, vec![3, 1]);
        assert_eq!(new_tokens, vec![vec![10], vec![40, 51]]);

        assert!(clamp_uniform_acceptance(
            &mut accepted,
            &mut new_tokens,
            &[false, false]
        ));
        assert_eq!(accepted, vec![0, 0]);
        assert_eq!(new_tokens, vec![vec![10], vec![40]]);
    }

    /// Two rows in blocks of 4: `(accepted, row_valid_ends, finished, expected)`.
    #[test]
    fn follow_live_rows_levels_an_ended_row_with_the_front() {
        for (name, accepted, ends, finished, expected) in [
            ("level", [3, 1], [10, 10], [true, false], [1, 1]),
            ("behind", [0, 1], [8, 10], [true, false], [3, 1]),
            ("far behind", [0, 3], [2, 10], [true, false], [3, 3]),
            ("ahead", [3, 1], [15, 10], [true, false], [0, 1]),
            ("both live", [3, 1], [15, 10], [false, false], [3, 1]),
            ("none live", [3, 1], [15, 10], [true, true], [3, 1]),
        ] {
            let mut got = accepted;
            follow_live_rows(&mut got, &ends, &finished, 4);
            assert_eq!(got, expected, "{name}");
        }
    }

    // ============================================================
    // Synthetic target + drafter test fixtures (batched)
    //
    // Mirror the B = 1 fixtures in `round_loop.rs::tests` but with
    // per-row state plumbed through. All fixtures are deliberately
    // small (no real attention or matmul) so the tests run on every
    // developer workstation regardless of MLX availability beyond the
    // basic FFI surface mlxcel-core already links against.
    // ============================================================

    /// Synthetic target cache: a single i32 offset that counts tokens
    /// advanced through the cache. Just enough state to verify the
    /// per-row rollback hook trims by the expected amount.
    #[derive(Debug, Default)]
    struct SyntheticCache {
        offset: i32,
    }

    struct SyntheticVerifyOut {
        logits: UniquePtr<MlxArray>,
        captured_hidden: UniquePtr<MlxArray>,
        batch_size: i32,
        verify_len: i32,
    }

    type SyntheticArgmaxFn = dyn Fn(i32, i32, i32) -> i32;

    /// Synthetic target implementing [`SpeculativeTarget`] for B >= 1.
    ///
    /// `argmax_fn(row, position, prev_token) -> next_token`. Tests seed
    /// this so the accept pattern is deterministic.
    #[allow(clippy::type_complexity)]
    struct SyntheticTarget {
        argmax_fn: Box<SyntheticArgmaxFn>,
        concat_hidden_dim: i32,
        /// Recorded rollback events as `(per_row_accepted, block_size)`.
        /// Tests inspect to confirm per-row rollback was called with
        /// the right shape.
        rollback_events: Rc<Cell<Vec<(Vec<i32>, i32)>>>,
        /// Take per-row accepts, recorded in `rollback_events` too.
        per_row_accepts: bool,
    }

    impl SyntheticTarget {
        fn new<F: Fn(i32, i32, i32) -> i32 + 'static>(
            concat_hidden_dim: i32,
            argmax_fn: F,
        ) -> Self {
            Self {
                argmax_fn: Box::new(argmax_fn),
                concat_hidden_dim,
                rollback_events: Rc::new(Cell::new(Vec::new())),
                per_row_accepts: false,
            }
        }

        fn rollback_events(&self) -> Vec<(Vec<i32>, i32)> {
            let v = self.rollback_events.take();
            self.rollback_events.set(v.clone());
            v
        }
    }

    impl SpeculativeTarget for SyntheticTarget {
        type Cache = SyntheticCache;
        type VerifyOut = SyntheticVerifyOut;

        fn capture_layer_ids(&self) -> &[usize] {
            &[]
        }

        fn verify_forward(
            &self,
            verify_input: &MlxArray,
            caches: &mut [Self::Cache],
        ) -> Self::VerifyOut {
            let shape = ffi::array_shape(verify_input);
            let b = shape[0];
            let k = shape[1];

            // Advance the synthetic caches by K positions (per-batch
            // tracking would require a wider cache struct; the SUT
            // tests pin advancement on the shared offset).
            for c in caches.iter_mut() {
                c.offset += k;
            }

            // Read back per-cell verify input tokens.
            let mut tokens: Vec<Vec<i32>> = Vec::with_capacity(b as usize);
            for bi in 0..b {
                let mut row: Vec<i32> = Vec::with_capacity(k as usize);
                for s in 0..k {
                    let cell = ffi::slice(verify_input, &[bi, s], &[bi + 1, s + 1]);
                    let scalar = ffi::reshape(&cell, &[]);
                    row.push(ffi::item_i32(&scalar));
                }
                tokens.push(row);
            }

            // Build per-row argmax (one-hot logits at the chosen channel).
            const VOCAB: usize = 1024;
            let mut buf = vec![-10.0f32; b as usize * k as usize * VOCAB];
            for bi in 0..b as usize {
                for s in 0..k as usize {
                    let id = (self.argmax_fn)(bi as i32, s as i32, tokens[bi][s]);
                    debug_assert!(
                        (0..VOCAB as i32).contains(&id),
                        "synthetic test token out of vocab: row={bi} pos={s} id={id} vocab={VOCAB}"
                    );
                    buf[(bi * k as usize + s) * VOCAB + id as usize] = 10.0;
                }
            }
            let logits = ffi::from_slice_f32(&buf, &[b, k, VOCAB as i32]);

            // Synthetic captured hidden: [B, K, concat_hidden_dim] zeros.
            let hidden = ffi::zeros(&[b, k, self.concat_hidden_dim], crate::dtype::FLOAT32);

            SyntheticVerifyOut {
                logits,
                captured_hidden: hidden,
                batch_size: b,
                verify_len: k,
            }
        }

        fn rollback_partial(
            &self,
            _caches: &mut [Self::Cache],
            _verify_out: &Self::VerifyOut,
            _accepted: i32,
            _block_size: i32,
        ) {
            panic!(
                "batched synthetic target should not call rollback_partial; \
                    use rollback_partial_batched"
            );
        }

        fn rollback_partial_batched(
            &self,
            caches: &mut [Self::Cache],
            verify_out: &Self::VerifyOut,
            accepted: &[i32],
            block_size: i32,
        ) {
            // The real batched targets keep one rectangular cache and
            // require a uniform accept (issue #2353); hold the round loop to
            // the same contract here.
            assert!(
                accepted.iter().all(|&a| a == accepted[0]),
                "batched rollback requires uniform per-row acceptance, got {accepted:?}"
            );
            // Synthetic trim: trim every cache by `block_size - (max(accepted) + 1)`.
            let max_a = *accepted.iter().max().unwrap_or(&0);
            let trim = block_size - (max_a + 1);
            for c in caches.iter_mut() {
                c.offset -= trim;
            }
            // Sanity probe on the verify_out shape.
            debug_assert_eq!(verify_out.verify_len, block_size);
            let mut ev = self.rollback_events.take();
            ev.push((accepted.to_vec(), block_size));
            self.rollback_events.set(ev);
        }

        fn supports_per_row_accepts(&self) -> bool {
            self.per_row_accepts
        }

        fn row_layout_supported(&self, _caches: &[Self::Cache]) -> bool {
            self.per_row_accepts
        }

        fn batch_cache_offset(caches: &[Self::Cache]) -> i32 {
            caches[0].offset
        }

        fn rollback_partial_batched_rows(
            &self,
            caches: &mut [Self::Cache],
            _verify_out: &Self::VerifyOut,
            accepted: &[i32],
            row_valid_ends_pre: &[i32],
            block_size: i32,
        ) {
            let end = row_valid_ends_pre
                .iter()
                .zip(accepted)
                .map(|(end, accepted)| end + accepted + 1)
                .max()
                .expect("a window has rows");
            for c in caches.iter_mut() {
                c.offset = end;
            }
            let mut ev = self.rollback_events.take();
            ev.push((accepted.to_vec(), block_size));
            self.rollback_events.set(ev);
        }

        fn concat_hidden_for_drafter(&self, verify_out: &Self::VerifyOut) -> UniquePtr<MlxArray> {
            ffi::slice(
                &verify_out.captured_hidden,
                &[0, 0, 0],
                &[
                    verify_out.batch_size,
                    verify_out.verify_len,
                    self.concat_hidden_dim,
                ],
            )
        }

        fn verify_logits<'a>(&self, verify_out: &'a Self::VerifyOut) -> &'a MlxArray {
            verify_out.logits.as_ref().expect("logits must be Some")
        }
    }

    /// EmbedOnly LM shim used only for the drafter's `bind` smoke test.
    struct EmbedOnlyLm;

    impl LanguageModel for EmbedOnlyLm {
        fn forward(
            &self,
            _input_ids: &MlxArray,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            ffi::zeros(&[1, 1, 1], crate::dtype::FLOAT32)
        }
        fn make_caches(&self) -> Vec<KVCache> {
            Vec::new()
        }
        fn num_layers(&self) -> usize {
            0
        }
        fn eos_token_ids(&self) -> Vec<i32> {
            Vec::new()
        }
        fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
            let shape = ffi::array_shape(input_ids);
            Some(ffi::zeros(&[shape[0], shape[1], 1], crate::dtype::FLOAT32))
        }
    }

    /// Synthetic batched drafter. Takes a propose-fn that returns the
    /// per-row proposal block given (bonus_per_row, block_size).
    type SyntheticProposeBatchedFn = dyn FnMut(&[i32], usize) -> Vec<Vec<i32>>;

    struct SyntheticBatchedDrafter {
        propose: Box<SyntheticProposeBatchedFn>,
        sampled_verify: bool,
        /// 1-based `draft_block_batched` call that reports non-finite
        /// scores in row 0 (issue #4172), and the calls made so far.
        nonfinite_on_call: Option<usize>,
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl SyntheticBatchedDrafter {
        fn new<F: FnMut(&[i32], usize) -> Vec<Vec<i32>> + 'static>(propose: F) -> Self {
            Self {
                propose: Box::new(propose),
                sampled_verify: false,
                nonfinite_on_call: None,
                calls: Default::default(),
            }
        }
    }

    impl Drafter for SyntheticBatchedDrafter {
        fn supports_sampled_verify(&self) -> bool {
            self.sampled_verify
        }

        fn bind(&mut self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
            let dummy = ffi::from_slice_i32(&[0_i32], &[1, 1]);
            if target.embed_tokens(&dummy).is_none() {
                return Err(DrafterError::BindFailed {
                    reason: "embed_tokens missing on test target".to_string(),
                });
            }
            Ok(())
        }

        fn reset(&mut self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
            self.bind(target)
        }

        fn set_shared_kv(
            &mut self,
            _shared_kv: SharedKv<'_>,
            _kv_offset: usize,
            _position: usize,
            _left_padding: usize,
        ) -> Result<(), DrafterError> {
            Ok(())
        }

        fn draft_block(
            &mut self,
            _last_bonus: i32,
            _hidden: Option<&MlxArray>,
            _block_size: usize,
            _sampler: &SamplingConfig,
        ) -> Result<Vec<i32>, DrafterError> {
            // Batched-only synthetic drafter; B = 1 path is not exercised.
            Err(DrafterError::DraftFailed {
                reason: "synthetic batched drafter does not implement draft_block (B=1)"
                    .to_string(),
            })
        }

        fn draft_block_batched(
            &mut self,
            last_bonus: &[i32],
            _hidden: Option<&MlxArray>,
            block_size: usize,
            _sampler: &SamplingConfig,
        ) -> Result<Vec<Vec<i32>>, DrafterError> {
            let call = self
                .calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                + 1;
            if self.nonfinite_on_call == Some(call) {
                return Err(DrafterError::NonFiniteDraft { rows: vec![0] });
            }
            let proposals = (self.propose)(last_bonus, block_size);
            debug_assert_eq!(proposals.len(), last_bonus.len());
            for row in &proposals {
                debug_assert_eq!(
                    row.len(),
                    block_size - 1,
                    "synthetic batched drafter row must produce block_size - 1 proposals"
                );
            }
            Ok(proposals)
        }

        fn sanitize(&mut self, _weights: &mut WeightMap) -> Result<(), DrafterError> {
            Ok(())
        }

        fn kind(&self) -> DrafterKind {
            DrafterKind::Dflash
        }
    }

    fn run_synthetic_batched_round_loop(
        batch_size: usize,
        block_size: u32,
        max_new_tokens: usize,
        first_bonus: Vec<i32>,
        argmax_fn: impl Fn(i32, i32, i32) -> i32 + 'static,
        propose_fn: impl FnMut(&[i32], usize) -> Vec<Vec<i32>> + 'static,
        stop_tokens: Vec<i32>,
    ) -> (DFlashBatchedRunOutput, Vec<(Vec<i32>, i32)>) {
        let target = SyntheticTarget::new(5 * 8, argmax_fn);
        // 3 caches, one per "layer" (count is incidental for synthetic test).
        let mut caches: Vec<SyntheticCache> = (0..3).map(|_| SyntheticCache::default()).collect();

        let drafter = SyntheticBatchedDrafter::new(propose_fn);
        let lm = EmbedOnlyLm;
        let mut r#gen =
            DFlashBatchedGenerator::with_drafter(Box::new(drafter), SamplingConfig::greedy());
        r#gen.block_size = block_size;

        let first_hidden = ffi::zeros(&[batch_size as i32, 1, 5 * 8], crate::dtype::FLOAT32);

        let out = r#gen
            .run_batched(
                &target,
                &lm,
                &mut caches,
                &first_bonus,
                first_hidden,
                &stop_tokens,
                max_new_tokens,
            )
            .expect("synthetic batched round loop must not fail");
        let rollback_events = target.rollback_events();
        (out, rollback_events)
    }

    // ============================================================
    // Round-loop control-flow tests (B > 1)
    // ============================================================

    #[test]
    fn sampled_verify_uses_only_each_rows_committed_history_after_clamp() {
        let mut sampler = SamplingConfig {
            presence_penalty: 50.0,
            ..SamplingConfig::greedy()
        };
        for token in 1..=8 {
            sampler.token_bias.insert(token, (10 - token) as f32);
        }

        // The raw argmax is always the first bonus (100). The penalty
        // eliminates it, so each row takes its highest-ranked unseen token.
        for sampled_verify in [true, false] {
            let target = SyntheticTarget::new(1, |_, _, _| 100);
            let mut drafter = SyntheticBatchedDrafter::new(|bonus, bs| {
                let next = if bonus[1] == 100 { 2 } else { bonus[1] + 1 };
                vec![vec![999; bs - 1], (next..).take(bs - 1).collect()]
            });
            drafter.sampled_verify = sampled_verify;
            let mut generator =
                DFlashBatchedGenerator::new(Box::new(drafter), sampler.clone(), 4, 0)
                    .with_per_row_accepts(false);
            let out = generator
                .run_batched_with_prompt_tokens(
                    &target,
                    &EmbedOnlyLm,
                    &mut [SyntheticCache::default()],
                    &[100, 100],
                    ffi::zeros(&[2, 1, 1], crate::dtype::FLOAT32),
                    &[],
                    5,
                    &[vec![3], vec![1]],
                )
                .unwrap();

            if sampled_verify {
                // Row 1 predicted 2,3,4 correctly in the first verify, but
                // row 0 mismatched. Only 2 enters row 1's next-round history.
                assert_eq!(out.accept_lens[1][0], 3);
                assert_eq!(out.committed_accept_lens[1][0], 0);
                assert!(out.clamped_rounds > 1);
                assert_eq!(out.tokens, [vec![1, 2, 4, 5], vec![2, 3, 4, 5]]);
            } else {
                // Drafters without deterministic sampled verify (Qwen MTP)
                // retain B=1's raw verify even with penalties and token bias.
                assert_eq!(out.tokens, [vec![100; 4], vec![100; 4]]);
            }
        }
    }

    #[test]
    fn batched_sampled_verify_rejects_missing_history() {
        let target = SyntheticTarget::new(1, |_, _, _| 0);
        let mut drafter = SyntheticBatchedDrafter::new(|_, _| unreachable!());
        drafter.sampled_verify = true;
        let sampler = SamplingConfig {
            presence_penalty: 1.5,
            ..SamplingConfig::greedy()
        };
        let mut generator = DFlashBatchedGenerator::with_drafter(Box::new(drafter), sampler);
        let result = generator.run_batched(
            &target,
            &EmbedOnlyLm,
            &mut [],
            &[1, 2],
            UniquePtr::null(),
            &[],
            2,
        );
        assert!(
            matches!(result, Err(DrafterError::DraftFailed { reason }) if reason.contains("run_batched_with_prompt_tokens"))
        );
    }

    #[test]
    fn batched_verify_rejects_mismatched_prompt_rows_before_bind() {
        let target = SyntheticTarget::new(1, |_, _, _| 0);
        let drafter = SyntheticBatchedDrafter::new(|_, _| unreachable!());
        let mut generator =
            DFlashBatchedGenerator::with_drafter(Box::new(drafter), SamplingConfig::greedy());
        let result = generator.run_batched_with_prompt_tokens(
            &target,
            &EmbedOnlyLm,
            &mut [],
            &[1, 2],
            UniquePtr::null(),
            &[],
            1,
            &[vec![3]],
        );
        assert!(
            matches!(result, Err(DrafterError::DraftFailed { reason }) if reason.contains("expected 2 prompt rows"))
        );
    }

    /// All rows fully accept every round: rollback NEVER fires.
    #[test]
    fn batched_full_accept_every_row_every_round_skips_rollback() {
        let argmax_fn = |_r: i32, _s: i32, prev: i32| prev + 1;
        let propose_fn = |bonus: &[i32], bs: usize| -> Vec<Vec<i32>> {
            bonus
                .iter()
                .map(|&b| (1..bs as i32).map(|s| b + s).collect())
                .collect()
        };

        let (out, rollback_events) = run_synthetic_batched_round_loop(
            4,
            /*block_size=*/ 8,
            /*max_new_tokens=*/ 24,
            /*first_bonus=*/ vec![100, 200, 300, 400],
            argmax_fn,
            propose_fn,
            /*stop_tokens=*/ vec![],
        );

        // Each row's per-round accept_len must be 7 (block_size - 1).
        for (r, lens) in out.accept_lens.iter().enumerate() {
            for (i, acc) in lens.iter().enumerate() {
                assert_eq!(*acc, 7, "row {r} round {i}: must accept all 7 proposals");
            }
        }
        assert!(
            rollback_events.is_empty(),
            "full-accept across all rows must never call rollback, got {rollback_events:?}"
        );
    }

    /// Per-row divergence within the same batch: one row's walk accepts 0,
    /// the other's K-1. The walk's counts are reported unchanged, every
    /// round is clamped to the shorter row, and rollback fires every round
    /// with the uniform slice (issue #2353).
    #[test]
    fn batched_per_row_partial_accept_rollback_carries_uniform_slice() {
        let argmax_fn = |_r: i32, _s: i32, prev: i32| prev + 1;
        // 2-row batch:
        //   row 0: drafter always mismatches (accept 0 every round).
        //   row 1: drafter always matches (accept K-1 every round).
        let propose_fn = |bonus: &[i32], bs: usize| -> Vec<Vec<i32>> {
            let mut out = Vec::with_capacity(bonus.len());
            for (r, &b) in bonus.iter().enumerate() {
                if r == 0 {
                    out.push((1..bs as i32).map(|_| 999).collect());
                } else {
                    out.push((1..bs as i32).map(|s| b + s).collect());
                }
            }
            out
        };

        // Use a `max_new_tokens` large enough that row 1 (perfect
        // oracle, 8 emits/round) does not saturate during the rounds
        // we assert over. With 64 budget and 8 emits/round, row 1
        // finishes after round 7 (emitted=1 + 8*7 = 57; round 7 fills
        // budget). We only assert over the first 4 rounds — that
        // window is unambiguously full-block (bs == 8) for both rows.
        let (out, rollback_events) = run_synthetic_batched_round_loop(
            2,
            /*block_size=*/ 8,
            /*max_new_tokens=*/ 64,
            /*first_bonus=*/ vec![100, 200],
            argmax_fn,
            propose_fn,
            /*stop_tokens=*/ vec![],
        );

        // Within the first 4 rounds, both rows are still active and
        // every round runs at the full bs = 8. Row 0 always accepts 0;
        // row 1 always accepts 7 (block_size - 1).
        for i in 0..4 {
            assert_eq!(
                out.accept_lens[0][i], 0,
                "row 0 round {i}: must accept 0 (always-wrong drafter)"
            );
            assert_eq!(
                out.accept_lens[1][i], 7,
                "row 1 round {i}: must accept 7 (perfect-oracle drafter)"
            );
        }

        // Every round commits row 0's accept for both rows, so each live
        // row emits exactly one token per round.
        for i in 0..4 {
            assert_eq!(out.committed_accept_lens[0][i], 0, "row 0 round {i}");
            assert_eq!(out.committed_accept_lens[1][i], 0, "row 1 round {i}");
        }
        assert!(
            out.clamped_rounds >= 4,
            "expected at least 4 clamped rounds, got {}",
            out.clamped_rounds
        );

        // Every observed rollback event in the first 4 rounds must
        // carry the uniform slice `[0, 0]`: the rectangular caches never
        // see a ragged accept.
        assert!(
            rollback_events.len() >= 4,
            "expected at least 4 rollback events, got {}",
            rollback_events.len()
        );
        for (i, (accepted, bs)) in rollback_events.iter().take(4).enumerate() {
            assert_eq!(*accepted, vec![0, 0], "round {i} rollback accept slice");
            assert_eq!(*bs, 8, "round {i} rollback block_size");
        }
    }

    /// Per-row early-EOS: one row hits EOS at round 1, another at round
    /// 3, others never. Rows that hit EOS freeze in place (no further
    /// emission); the round-loop keeps cranking for the rest until
    /// every row is finished.
    #[test]
    fn batched_per_row_early_eos_freezes_in_place() {
        let argmax_fn = |_r: i32, _s: i32, prev: i32| prev + 1;
        // 4-row batch: every drafter proposes the perfect chain.
        let propose_fn = |bonus: &[i32], bs: usize| -> Vec<Vec<i32>> {
            bonus
                .iter()
                .map(|&b| (1..bs as i32).map(|s| b + s).collect())
                .collect()
        };

        // first_bonus = [100, 200, 300, 400], block_size = 4.
        //   Round 0 emits per row: row 0 sees [101, 102, 103, 104];
        //                          row 1 sees [201, 202, 203, 204];
        //                          row 2 sees [301, 302, 303, 304];
        //                          row 3 sees [401, 402, 403, 404].
        // stop_tokens = [202]: row 1 stops after round 0.
        // stop_tokens = [304]: row 2 stops after round 0.
        // We need an EOS that hits row 0 LATER. Use first_bonus 100 + 6
        // rounds = 100 + 4*6 = 124. Pick stop = [109] (round 1).
        // Row 3 never matches a stop token.
        //
        // Compute expected emitted lengths:
        //   row 0 emits up to 109 (round 1, 9 tokens after first_bonus
        //                          → tokens 101..109 = 9 tokens).
        //   row 1 emits up to 202 (round 0, 2 tokens → 201, 202).
        //   row 2 emits up to 304 (round 0, 4 tokens → 301..304).
        //   row 3 emits to max_new_tokens - 1.
        let (out, _rollback_events) = run_synthetic_batched_round_loop(
            4,
            /*block_size=*/ 4,
            /*max_new_tokens=*/ 16,
            /*first_bonus=*/ vec![100, 200, 300, 400],
            argmax_fn,
            propose_fn,
            /*stop_tokens=*/ vec![109, 202, 304],
        );

        // Row 0 emits 101..109 = 9 tokens, last token = 109 (the EOS).
        assert_eq!(out.tokens[0].last(), Some(&109), "row 0 must stop on 109");
        // Row 1 emits 201, 202; stops on 202.
        assert_eq!(out.tokens[1], vec![201, 202]);
        // Row 2 emits 301..304; stops on 304.
        assert_eq!(out.tokens[2], vec![301, 302, 303, 304]);
        // Row 3 emits max_new_tokens - 1 = 15 tokens: 401..415.
        assert_eq!(out.tokens[3].len(), 15);
        assert_eq!(out.tokens[3][0], 401);
        assert_eq!(out.tokens[3][14], 415);
    }

    // ============================================================
    // Greedy-parity gate: batched output byte-identical to per-row B=1
    // ============================================================

    /// Greedy parity at temp=0: the batched run_batched output for B>1
    /// is byte-identical to running the B=1 round loop sequentially on
    /// each row's prompt, with the same target argmax law and the same
    /// drafter proposals. This is the load-bearing invariant for the
    /// batched DFlash path.
    ///
    /// We construct B=4 rows whose first_bonus tokens are distinct.
    /// The target argmax law is row-independent (`prev + 1`), so each
    /// row's reference sequence is deterministic.
    #[test]
    fn greedy_parity_against_single_row_run() {
        fn chain_next(prev: i32) -> i32 {
            (prev.rem_euclid(101) * 7 + 13).rem_euclid(200) + 30
        }
        let argmax_fn = |_r: i32, _s: i32, prev: i32| chain_next(prev);

        let first_bonus = vec![100, 150, 50, 200];
        let max_new_tokens = 33; // 1 first_bonus + 32 round-loop emissions

        // Build the per-row reference greedy sequence.
        let mut reference: Vec<Vec<i32>> = Vec::with_capacity(first_bonus.len());
        for &fb in &first_bonus {
            let mut seq = vec![fb];
            for _ in 1..max_new_tokens {
                let prev = *seq.last().unwrap();
                seq.push(chain_next(prev));
            }
            reference.push(seq);
        }

        // Drafter variant 1: always mismatches (accept 0 every round).
        let propose_always_wrong = |bonus: &[i32], bs: usize| -> Vec<Vec<i32>> {
            bonus
                .iter()
                .map(|_| (1..bs as i32).map(|_| 0).collect())
                .collect()
        };
        let (out, _) = run_synthetic_batched_round_loop(
            4,
            8,
            max_new_tokens,
            first_bonus.clone(),
            argmax_fn,
            propose_always_wrong,
            vec![],
        );

        // Compare each row's tokens (excluding the first_bonus that
        // is the caller's; the round loop emits the rest).
        for (r, row) in out.tokens.iter().enumerate() {
            let reference_tail = &reference[r][1..];
            assert_eq!(
                row.len(),
                reference_tail.len(),
                "row {r}: emitted {} tokens, reference has {}",
                row.len(),
                reference_tail.len()
            );
            for (i, (got, want)) in row.iter().zip(reference_tail.iter()).enumerate() {
                assert_eq!(
                    got, want,
                    "row {r} token {i}: got {got}, want {want} (greedy parity violation)"
                );
            }
        }

        // Drafter variant 2: oracle (always matches; full-accept every round).
        // At temp=0 every row's output MUST still be byte-identical to
        // the no-drafter baseline.
        let propose_oracle = |bonus: &[i32], bs: usize| -> Vec<Vec<i32>> {
            bonus
                .iter()
                .map(|&b| {
                    let mut row = Vec::with_capacity(bs - 1);
                    let mut prev = b;
                    for _ in 0..bs - 1 {
                        let next = chain_next(prev);
                        row.push(next);
                        prev = next;
                    }
                    row
                })
                .collect()
        };
        let (out2, _) = run_synthetic_batched_round_loop(
            4,
            8,
            max_new_tokens,
            first_bonus.clone(),
            argmax_fn,
            propose_oracle,
            vec![],
        );

        for (r, row) in out2.tokens.iter().enumerate() {
            let reference_tail = &reference[r][1..];
            for (i, (got, want)) in row.iter().zip(reference_tail.iter()).enumerate() {
                assert_eq!(
                    got, want,
                    "variant-2 row {r} token {i}: got {got}, want {want} (oracle drafter parity)"
                );
            }
        }

        // Cross-variant invariant: variant-1 and variant-2 must produce
        // identical token streams (greedy parity holds across drafters).
        assert_eq!(
            out.tokens, out2.tokens,
            "different drafters must produce byte-identical output at temp=0"
        );

        // Drafter variant 3: row r proposes the right chain for its first
        // `r + 1` positions only, so every round's walk is ragged and the
        // clamp engages every round (issue #2353). Output must not change.
        let propose_ragged = |bonus: &[i32], bs: usize| -> Vec<Vec<i32>> {
            bonus
                .iter()
                .enumerate()
                .map(|(r, &b)| {
                    let mut row = Vec::with_capacity(bs - 1);
                    let mut prev = b;
                    for s in 0..bs - 1 {
                        let next = chain_next(prev);
                        row.push(if s <= r { next } else { 0 });
                        prev = next;
                    }
                    row
                })
                .collect()
        };
        let (out3, rollbacks3) = run_synthetic_batched_round_loop(
            4,
            8,
            max_new_tokens,
            first_bonus.clone(),
            argmax_fn,
            propose_ragged,
            vec![],
        );
        assert_eq!(
            out.tokens, out3.tokens,
            "ragged accepts must not change greedy output at temp=0"
        );
        assert!(
            out3.clamped_rounds > 0,
            "the ragged drafter must engage the clamp"
        );
        assert_eq!(
            out3.accept_lens[3][0], 4,
            "row 3's walk count is reported unclamped"
        );
        assert_eq!(
            out3.committed_accept_lens[3][0], 1,
            "row 3 commits row 0's accept"
        );
        assert!(rollbacks3.iter().all(|(a, _)| a.iter().all(|&x| x == a[0])));
    }

    /// Stress: two rows where one always full-accepts and the other
    /// always 0-accepts, exercising the per-row rollback divergence on
    /// every single round.
    #[test]
    fn batched_b2_extreme_rollback_divergence_every_round() {
        let argmax_fn = |_r: i32, _s: i32, prev: i32| prev + 1;
        let propose_fn = |bonus: &[i32], bs: usize| -> Vec<Vec<i32>> {
            let mut out = Vec::with_capacity(bonus.len());
            // Row 0: accept K-1 (perfect oracle).
            out.push((1..bs as i32).map(|s| bonus[0] + s).collect());
            // Row 1: accept 0 (always wrong).
            out.push((1..bs as i32).map(|_| 999).collect());
            out
        };
        // Use max_new_tokens large enough that row 0 (perfect oracle,
        // 8 emits/round) does not saturate during the assertion window.
        // 64 budget → row 0 finishes after round 7. We assert only over
        // the first 4 rounds where both rows are still active and
        // bs == 8 unambiguously.
        let (out, rollback_events) = run_synthetic_batched_round_loop(
            2,
            /*block_size=*/ 8,
            /*max_new_tokens=*/ 64,
            /*first_bonus=*/ vec![100, 200],
            argmax_fn,
            propose_fn,
            vec![],
        );

        // Per-round accept pattern in the all-active window: row 0 = 7,
        // row 1 = 0. This is the load-bearing per-row divergence stress
        // (one row always full-accepts; the other always rejects).
        for i in 0..4 {
            assert_eq!(
                out.accept_lens[0][i], 7,
                "row 0 round {i} accept (oracle drafter)"
            );
            assert_eq!(
                out.accept_lens[1][i], 0,
                "row 1 round {i} accept (always-wrong drafter)"
            );
        }

        // Every observed rollback event in the first 4 rounds must carry
        // the uniform `[0, 0]`: the clamp follows the shorter row whichever
        // side of the batch it sits on.
        assert!(
            rollback_events.len() >= 4,
            "expected at least 4 rollback events, got {}",
            rollback_events.len()
        );
        for (i, (accepted, bs)) in rollback_events.iter().take(4).enumerate() {
            assert_eq!(*accepted, vec![0, 0], "round {i} rollback accept slice");
            assert_eq!(*bs, 8, "round {i} rollback block_size");
        }
        assert!(out.clamped_rounds >= 4, "{}", out.clamped_rounds);
        // Row 0 still emits the target's chain one token per round.
        assert_eq!(&out.tokens[0][..4], &[101, 102, 103, 104]);
    }

    /// Issue #4172 item 4: a drafter that reports non-finite scores on its
    /// second call no longer fails the window. Drafting stops, every later
    /// round verifies the bonus repeated, and each row emits exactly the
    /// tokens a run whose drafter never proposes anything right emits.
    #[test]
    fn a_non_finite_draft_stops_drafting_without_failing_the_window() {
        let argmax_fn = |_r: i32, _s: i32, prev: i32| prev + 1;
        let run = |nonfinite_on_call: Option<usize>| {
            let target = SyntheticTarget::new(5 * 8, argmax_fn);
            let mut caches: Vec<SyntheticCache> =
                (0..3).map(|_| SyntheticCache::default()).collect();
            // Proposals that are always wrong: one token per round.
            let mut drafter = SyntheticBatchedDrafter::new(|bonus: &[i32], bs: usize| {
                bonus.iter().map(|_| vec![900; bs - 1]).collect()
            });
            drafter.nonfinite_on_call = nonfinite_on_call;
            let calls = drafter.calls.clone();
            let mut r#gen =
                DFlashBatchedGenerator::with_drafter(Box::new(drafter), SamplingConfig::greedy());
            r#gen.block_size = 4;
            let first_hidden = ffi::zeros(&[2, 1, 5 * 8], crate::dtype::FLOAT32);
            let out = r#gen
                .run_batched(
                    &target,
                    &EmbedOnlyLm,
                    &mut caches,
                    &[100, 200],
                    first_hidden,
                    &[],
                    10,
                )
                .expect("a non-finite draft must not fail the window");
            (out.tokens, calls.load(std::sync::atomic::Ordering::Relaxed))
        };
        let (baseline, baseline_calls) = run(None);
        let (tokens, calls) = run(Some(2));
        assert_eq!(tokens, baseline);
        assert_eq!(tokens[0][..3], [101, 102, 103]);
        assert!(baseline_calls > 2, "{baseline_calls}");
        assert_eq!(
            calls, 2,
            "the drafter is not called after it went non-finite"
        );
    }

    /// Issue #4307: a row cancelled during a round leaves at the next one, and
    /// the other rows emit what they emit without the cancel. Once every row is
    /// cancelled the loop ends.
    #[test]
    fn a_cancelled_row_leaves_the_others_unchanged() {
        const ROUND: usize = 2;
        let run = |cancelled_rows: &[usize]| {
            let flags: Vec<Arc<AtomicBool>> = (0..3).map(|_| Arc::default()).collect();
            let clients: Vec<_> = cancelled_rows.iter().map(|&r| flags[r].clone()).collect();
            let mut round = 0;
            // Row `r` gets `r + 1` proposals right each round.
            let drafter = SyntheticBatchedDrafter::new(move |bonus: &[i32], bs: usize| {
                round += 1;
                if round == ROUND {
                    clients
                        .iter()
                        .for_each(|c| c.store(true, Ordering::Relaxed));
                }
                bonus
                    .iter()
                    .enumerate()
                    .map(|(r, &b)| {
                        (1..bs as i32)
                            .map(|s| if s <= r as i32 + 1 { b + s } else { 900 })
                            .collect()
                    })
                    .collect()
            });
            let calls = drafter.calls.clone();
            let target = SyntheticTarget::new(5 * 8, |_r, _s, prev| prev + 1);
            let mut caches: Vec<SyntheticCache> =
                (0..3).map(|_| SyntheticCache::default()).collect();
            let out = DFlashBatchedGenerator::new(
                Box::new(drafter),
                SamplingConfig::greedy(),
                4,
                super::super::round_loop::DEFAULT_MASK_TOKEN_ID,
            )
            .with_row_cancel(flags)
            .run_batched(
                &target,
                &EmbedOnlyLm,
                &mut caches,
                &[100, 200, 300],
                ffi::zeros(&[3, 1, 5 * 8], crate::dtype::FLOAT32),
                &[],
                20,
            )
            .expect("synthetic batched round loop must not fail");
            (out, calls.load(Ordering::Relaxed))
        };
        let (whole, whole_calls) = run(&[]);
        assert!(whole_calls > ROUND);
        assert!(whole.tokens.iter().all(|row| row.len() == 19));
        for row in 0..3 {
            let (out, _) = run(&[row]);
            for other in (0..3).filter(|&other| other != row) {
                assert_eq!(out.tokens[other], whole.tokens[other], "row {other}");
            }
            let emitted = &out.tokens[row];
            assert!(emitted.len() < 19, "row {row} emitted {}", emitted.len());
            assert_eq!(emitted[..], whole.tokens[row][..emitted.len()]);
        }
        let (out, calls) = run(&[0, 1, 2]);
        assert_eq!(calls, ROUND, "no round after the last row left");
        assert!(out.tokens.iter().all(|row| !row.is_empty()));
    }

    /// Issue #4403: the observer gets each row's tokens once, and its answer ends
    /// that row with the round. The others emit what they emit without it, and once
    /// every row ended the loop does.
    #[test]
    fn the_observer_ends_a_row_and_leaves_the_others_unchanged() {
        const ROUND: usize = 2;
        let run = |ending: &[usize], before: &[usize]| {
            // Row `r` gets `r + 1` proposals right each round, and the target
            // commits the fewest of any row: two tokens with the bonus.
            let drafter = SyntheticBatchedDrafter::new(|bonus: &[i32], bs: usize| {
                bonus
                    .iter()
                    .enumerate()
                    .map(|(r, &b)| {
                        (1..bs as i32)
                            .map(|s| if s <= r as i32 + 1 { b + s } else { 900 })
                            .collect()
                    })
                    .collect()
            });
            let calls = drafter.calls.clone();
            let target = SyntheticTarget::new(5 * 8, |_r, _s, prev| prev + 1);
            let mut caches: Vec<SyntheticCache> =
                (0..3).map(|_| SyntheticCache::default()).collect();
            let mut seen: Vec<Vec<Vec<i32>>> = vec![Vec::new(); 3];
            let out = DFlashBatchedGenerator::new(
                Box::new(drafter),
                SamplingConfig::greedy(),
                4,
                super::super::round_loop::DEFAULT_MASK_TOKEN_ID,
            )
            .with_ended_rows((0..3).map(|r| before.contains(&r)).collect())
            .run_batched_observed(
                &target,
                &EmbedOnlyLm,
                &mut caches,
                &[100, 200, 300],
                ffi::zeros(&[3, 1, 5 * 8], crate::dtype::FLOAT32),
                &[],
                20,
                &[vec![1], vec![2], vec![3]],
                &mut |row, tokens, _| {
                    seen[row].push(tokens.to_vec());
                    if ending.contains(&row) && seen[row].len() == ROUND {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                },
            )
            .expect("synthetic batched round loop must not fail");
            let seen: Vec<_> = seen.iter().map(|rounds| rounds.concat()).collect();
            assert_eq!(seen, out.tokens);
            (out.tokens, calls.load(Ordering::Relaxed))
        };
        let (whole, whole_calls) = run(&[], &[]);
        assert!(whole_calls > ROUND);
        assert!(whole.iter().all(|row| row.len() == 19));
        for row in 0..3 {
            for (ending, before, left) in [(vec![row], vec![], ROUND * 2), (vec![], vec![row], 0)] {
                let mut expected = whole.clone();
                expected[row].truncate(left);
                assert_eq!(
                    run(&ending, &before).0,
                    expected,
                    "row {row}, {left} tokens"
                );
            }
        }
        assert_eq!(run(&[0, 1, 2], &[]).1, ROUND, "no round after the last row");
    }

    /// Issue #4403: an ended row whose drafts keep matching must not lengthen
    /// the cache the live rows attend over. It follows the live row instead,
    /// and the statistics still report its walk.
    #[test]
    fn an_ended_row_does_not_outgrow_the_live_rows() {
        // Row 0 gets every proposal right, row 1 none.
        let drafter = SyntheticBatchedDrafter::new(|bonus: &[i32], bs: usize| {
            vec![
                (1..bs as i32).map(|s| bonus[0] + s).collect(),
                vec![900; bs - 1],
            ]
        });
        let mut target = SyntheticTarget::new(1, |_r, _s, prev| prev + 1);
        target.per_row_accepts = true;
        let mut caches = [SyntheticCache { offset: 10 }];
        let out = DFlashBatchedGenerator::new(Box::new(drafter), SamplingConfig::greedy(), 4, 0)
            .with_per_row_accepts(true)
            .run_batched_observed(
                &target,
                &EmbedOnlyLm,
                &mut caches,
                &[100, 300],
                ffi::zeros(&[2, 1, 1], crate::dtype::FLOAT32),
                &[],
                20,
                &[vec![1], vec![2]],
                &mut |row, _, _| {
                    if row == 0 {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                },
            )
            .expect("synthetic batched round loop must not fail");
        assert_eq!(out.tokens[0], [101, 102, 103, 104]);
        assert_eq!(out.tokens[1], (301..320).collect::<Vec<_>>());
        assert_eq!(out.accept_lens[0][..3], [3, 3, 3]);
        // Row 0 keeps 4 positions in the round that ends it, then one a round,
        // as row 1 does.
        let rollbacks: Vec<Vec<i32>> = target.rollback_events().into_iter().map(|e| e.0).collect();
        assert!(rollbacks.len() > 10, "{} rounds", rollbacks.len());
        assert_eq!(rollbacks[0], [3, 0]);
        assert!(
            rollbacks[1..].iter().all(|kept| kept == &[0, 0]),
            "{rollbacks:?}"
        );
    }

    #[test]
    fn a_cancel_flag_count_other_than_the_row_count_is_refused() {
        let drafter = SyntheticBatchedDrafter::new(|_, _| unreachable!());
        let result =
            DFlashBatchedGenerator::with_drafter(Box::new(drafter), SamplingConfig::greedy())
                .with_row_cancel(vec![Arc::default()])
                .run_batched(
                    &SyntheticTarget::new(1, |_, _, _| 0),
                    &EmbedOnlyLm,
                    &mut [],
                    &[1, 2],
                    UniquePtr::null(),
                    &[],
                    2,
                );
        assert!(
            matches!(result, Err(DrafterError::DraftFailed { reason }) if reason.contains("expected 2 row cancellation flags"))
        );
    }
}
