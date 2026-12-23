// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Sampled acceptance for a deterministic draft (issue #3436).
//!
//! With a draft `x_i` that is a function of the context alone, the
//! speculative rule "accept `x_i` with probability `p_i(x_i)`, and on
//! rejection sample from `p_i` with `x_i` removed" is the same as: sample
//! `y_i ~ p_i` with the sampler plain decode uses, accept while `y_i == x_i`,
//! and emit `y_i` at the first mismatch (or after the last draft). The
//! emitted sequence then has exactly the distribution of plain sampled
//! decode, because every `y_i` is drawn from the distribution plain decode
//! would use after the same prefix: `p_i` is the verify row's logits, equal
//! to the decode step's (the target's exactness gate), and the history the
//! sampler's penalties read is the plain-decode history with the accepted
//! drafts appended.
//!
//! The walk itself is unchanged ([`super::round_loop::speculative_walk`]):
//! only the per-position target tokens come from the sampler instead of the
//! argmax. Rows past the first mismatch are not sampled.

use crate::drafter::Drafter;
use crate::drafter::dflash::drafter::sampler_is_greedy;
use crate::ffi::{self, MlxArray};
use crate::generate::SamplingConfig;
use crate::sampling::{SamplerState, try_sample_token_optimized_with_state};
use crate::sampling_keyed::{KeyedDraw, draws_from_key_sequence};
use cxx::UniquePtr;

/// Whether the round loop samples the verify rows for `drafter` under
/// `sampler`: the drafter must declare a deterministic draft, and the
/// sampler must do more than take the argmax of the biased logits, which the
/// argmax walk already does on the whole block at once. A stateful sampler
/// (Mirostat, adaptive-p) never takes this path; the burst declines it before
/// the loop starts.
pub(crate) fn uses_sampled_verify(drafter: &dyn Drafter, sampler: &SamplingConfig) -> bool {
    drafter.supports_sampled_verify()
        && sampled_verify_serves(sampler)
        && !biased_argmax_serves(sampler)
}

/// Whether `sampler` picks the argmax of the logits plus its token bias, so
/// the block argmax of the round loops equals its draw. A bias alone keeps a
/// greedy request here: every Muse Glimmer request carries one (suppressed
/// placeholder ids, issue #350), and sampling its rows one by one would only
/// cost time (issue #4306). Penalties read the history, and XTC and dynamic
/// temperature draw even at temperature 0, so those leave the block argmax.
fn biased_argmax_serves(sampler: &SamplingConfig) -> bool {
    sampler_is_greedy(sampler)
        && !sampler.needs_token_history()
        && !sampler.needs_extended_chain()
        && sampler.xtc_probability <= 0.0
}

/// Whether a drafter that samples its verify rows can serve `sampler`:
/// everything but a feedback sampler (Mirostat's `mu`, adaptive-p's EMA),
/// whose state each row would have to carry from the previous accepted row.
/// The rows are sampled statelessly, so such a sampler would restart from
/// its initial state on every row and leave plain sampling's distribution.
pub fn sampled_verify_serves(sampler: &SamplingConfig) -> bool {
    !sampler.needs_sampler_feedback_state()
}

/// The target tokens of one verify block under sampling: row `i` of
/// `logits` (`[1, K, vocab]`) is sampled with `history` followed by
/// `draft[..i]`, and sampling stops at the first row whose token differs
/// from its draft (that token is the round's bonus). The tokens have
/// `accepted + 1` entries, which is what [`super::round_loop::speculative_walk`]
/// reads; the second value is the sampler-adjusted logits of those rows
/// (`[1, accepted + 1, vocab]`), the logits plain decode reports
/// log-probabilities from.
///
/// `base_position` is the absolute position row 0's token takes (prompt
/// length plus tokens emitted before the block). Row `i` then draws at
/// `base_position + i`, so a seeded, unfiltered sampler takes the keyed draw
/// plain decode takes at that position and acceptance is "the draft equals the
/// target's keyed draw" (#4135). `None` keeps the unkeyed draw.
///
/// `state` is the sequence's penalty state, kept from block to block. The
/// history only grows by committed tokens (a rejected draft never enters it),
/// so a full-history penalty absorbs the new tokens, as plain decode does,
/// instead of reading the whole prompt again for every draw.
pub(crate) fn sample_verify_rows(
    logits: &MlxArray,
    draft: &[i32],
    sampler: &SamplingConfig,
    history: Vec<i32>,
    state: &mut Option<SamplerState>,
    base_position: Option<usize>,
) -> (Vec<i32>, UniquePtr<MlxArray>) {
    sample_rows_with(logits, draft, sampler, history, |row, history, i| {
        sample_with_state(row, sampler, history, state, base_position.map(|b| b + i))
    })
}

/// One lazy draw after `history` with the sequence's penalty state, keyed when
/// `position` is given and the sampler is in the keyed scope.
///
/// Used by: [`sample_verify_rows`], [`sample_window_token`],
/// `ClassicRule::pick`.
pub(super) fn sample_with_state(
    logits: &MlxArray,
    sampler: &SamplingConfig,
    history: &[i32],
    state: &mut Option<SamplerState>,
    position: Option<usize>,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let keyed = position.and_then(|position| KeyedDraw::for_row(sampler, position));
    // Only a feedback sampler reads the host here, and none gets this far
    // ([`sampled_verify_serves`]).
    try_sample_token_optimized_with_state(logits, sampler, history, state, keyed)
        .unwrap_or_else(|e| panic!("sampler host read failed: {e}"))
}

/// [`sample_verify_rows`] for one row of a window, whose first token takes
/// absolute position `base_position`; returns the tokens only. Every draw is
/// [`sample_window_token`]'s.
///
/// Used by: `DFlashRowsGenerator::drafted_round`, the equal-length loop
/// (`DFlashBatchedGenerator::run_batched_with_prompt_tokens`).
pub(super) fn sample_window_row(
    logits: &MlxArray,
    draft: &[i32],
    sampler: &SamplingConfig,
    history: Vec<i32>,
    state: &mut Option<SamplerState>,
    base_position: usize,
) -> Vec<i32> {
    sample_rows_with(logits, draft, sampler, history, |row, history, i| {
        sample_window_token(row, sampler, history, state, base_position + i)
    })
    .0
}

/// The draw of one window row at absolute `position`, lazy.
///
/// A seeded sampler outside the keyed scope (a truncation filter, XTC) reads
/// the global key sequence. A window's rows would share that sequence, and how
/// many keys a row takes before its neighbour does depends on how many drafts
/// were accepted and on whether the round drafted, which the width policy
/// decides from measured times. So the sequence restarts from the seed and the
/// position before each such draw: the token depends on the row alone, and a
/// repeated request prints it again.
///
/// Used by: [`sample_window_row`], `DFlashRowsGenerator::classic_run`.
pub(super) fn sample_window_token(
    logits: &MlxArray,
    sampler: &SamplingConfig,
    history: &[i32],
    state: &mut Option<SamplerState>,
    position: usize,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    if let Some(seed) = sampler.seed
        && draws_from_key_sequence(sampler)
    {
        let draw = KeyedDraw {
            seed,
            position: position as u64,
        };
        let [high, low] = draw.key_words();
        ffi::random_seed(u64::from(high) << 32 | u64::from(low));
    }
    sample_with_state(logits, sampler, history, state, Some(position))
}

/// The walk both variants share; `draw(row, history, i)` samples row `i`.
fn sample_rows_with(
    logits: &MlxArray,
    draft: &[i32],
    sampler: &SamplingConfig,
    history: Vec<i32>,
    mut draw: impl FnMut(&MlxArray, &[i32], usize) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>),
) -> (Vec<i32>, UniquePtr<MlxArray>) {
    let shape = ffi::array_shape(logits);
    let rows = shape[1] as usize;
    let needs_history = sampler.needs_token_history();
    // Taken by value: the round loop builds it fresh each round, so the
    // accepted drafts extend it in place instead of a second prompt-sized
    // copy.
    let mut row_history: Vec<i32> = if needs_history { history } else { Vec::new() };
    let mut out = Vec::with_capacity(rows);
    let mut adjusted_rows = Vec::with_capacity(rows);
    for i in 0..rows {
        let row = ffi::slice(
            logits,
            &[0, i as i32, 0],
            &[shape[0], i as i32 + 1, shape[2]],
        );
        let (token, adjusted) = draw(&row, &row_history, i);
        adjusted_rows.push(ffi::reshape(&adjusted, &[1, 1, shape[2]]));
        ffi::eval(&token);
        let y = ffi::item_i32(&token);
        out.push(y);
        match draft.get(i) {
            Some(&x) if x == y => {
                if needs_history {
                    row_history.push(x);
                }
            }
            _ => break,
        }
    }
    let refs: Vec<&MlxArray> = adjusted_rows.iter().map(|r| &**r).collect();
    (out, crate::ops::concatenate_many(&refs, 1))
}

#[cfg(test)]
#[path = "sampled_verify_tests.rs"]
mod tests;
