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

//! MTP target hooks for Mellum (issue #3263).
//!
//! What the `mellum_mtp_target` adapter needs from the model that the classic
//! forward does not provide: a prefill that also hands out the post-final-norm
//! hidden of every prompt position, a verify forward over the
//! `[bonus] ++ draft` block, a rollback of the rejected tail, and the cache
//! offset the round loop rebinds the drafter to. Every hook runs on the
//! sequence's scheduler-owned layer state when the caller passes it (the
//! server borrows it from the pool) and on the wrapper's fallback slot
//! otherwise (the offline CLI).
//!
//! ## Why the verify replays decode steps
//!
//! The temperature-0 contract is that a verify block emits the tokens the
//! classic decode chain would. Mellum's sliding layers keep a
//! `RotatingKVCache` whose ring, once the window has filled, is read in
//! physical slot order by the single-token decode step. A multi-token append
//! rewrites that layout (`update_concat`), so a batched verify past the window
//! leaves the ring in a state classic decode never produces, and its rollback
//! cannot restore the rows the block overwrote. The verify therefore runs the
//! block one token at a time through the decode step's own graph
//! ([`MellumModel::forward_hidden_with_caches`] at `L = 1`), so every cache
//! write and every attention call is the one classic decode makes, and the
//! logits are byte-identical by construction rather than by measurement.
//!
//! The rollback uses the rotating cache's decode-write undo log (issue
//! #2159): each sliding layer logs at least `block_size` writes, and the
//! verify runs inside a [`DecodeLookaheadAppendScope`] so a write that
//! overwrites a still-visible slot keeps a copy of the row it destroyed.
//! [`LayerState::rewind_decode_appends`] then restores those rows and the
//! cursors exactly, after the ring has wrapped as well as before; a full
//! layer's `KVCache` is a cursor trim.

use std::ops::Range;

use mlxcel_core::cache::{
    DecodeLookaheadAppendScope, KVCacheMode, LayerState, flush_decode_undo_rows,
};
use mlxcel_core::{MlxArray, UniquePtr};

use super::MellumWrapper;

impl MellumWrapper {
    /// Run `f` over the sequence's layer state, or over the fallback slot when
    /// the caller has none (the offline CLI).
    fn with_mtp_state<R>(
        &self,
        state: Option<&mut [LayerState]>,
        f: impl FnOnce(&mut [LayerState]) -> R,
    ) -> R {
        match state {
            Some(state) => f(state),
            None => f(&mut self.fallback.borrow_mut()),
        }
    }

    /// Prefill `tokens[range]` for each of `ranges` in order, the partition
    /// classic serving prefills the same prompt in, on the sequence's state.
    ///
    /// Returns the last range's last-position logits (`[1, 1, vocab]`, the
    /// row classic prefill samples the first token from) and the
    /// post-final-norm hidden of every forwarded position, `[1, L, hidden]`,
    /// the drafter's prompt input.
    ///
    /// Used by: `MellumMtpTargetAdapter::prefill_and_seed`.
    pub(crate) fn mtp_prefill_for_sequence(
        &self,
        tokens: &[i32],
        ranges: &[Range<usize>],
        state: Option<&mut [LayerState]>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.with_mtp_state(state, |caches| {
            let mut logits = None;
            let mut hidden: Option<UniquePtr<MlxArray>> = None;
            for range in ranges {
                let chunk = &tokens[range.clone()];
                let ids = mlxcel_core::from_slice_i32(chunk, &[1, chunk.len() as i32]);
                let h = self.model.forward_hidden_with_caches(&ids, caches);
                let normed = self.model.norm.forward(&h);
                // The classic prefill's sampled row: select, norm, head.
                let last = self.model.project_rows(h, Some(chunk.len() - 1));
                mlxcel_core::eval(&last);
                mlxcel_core::eval(&normed);
                logits = Some(last);
                hidden = Some(match hidden {
                    None => normed,
                    Some(previous) => mlxcel_core::concatenate(&previous, &normed, 1),
                });
            }
            (
                logits.expect("an MTP prefill forwards at least one token"),
                hidden.expect("an MTP prefill forwards at least one token"),
            )
        })
    }

    /// Verify `input_ids` (`[1, block]`) on the sequence's state as `block`
    /// single-token decode steps: `(logits [1, block, vocab], post-norm hidden
    /// [1, block, hidden])`. See the module docs for why the block is not one
    /// batched forward.
    ///
    /// Used by: `MellumMtpTargetAdapter::verify_forward`.
    pub(crate) fn mtp_verify_for_sequence(
        &self,
        tokens: &[i32],
        state: Option<&mut [LayerState]>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let block = tokens.len().max(1);
        self.with_mtp_state(state, |caches| {
            for layer in caches.iter_mut() {
                if let LayerState::Rotating(cache) = layer
                    && cache.decode_undo_depth() < block
                {
                    cache.set_decode_undo_depth(block);
                }
            }
            let mut logits = Vec::with_capacity(tokens.len());
            let mut hidden = Vec::with_capacity(tokens.len());
            {
                let _scope = DecodeLookaheadAppendScope::enter();
                for &token in tokens {
                    let ids = mlxcel_core::from_slice_i32(&[token], &[1, 1]);
                    let h = self.model.forward_hidden_with_caches(&ids, caches);
                    // Each step's undo-row copies are scheduled right after
                    // its forward is built, before the next step's writes
                    // (the `flush_decode_undo_rows` contract).
                    flush_decode_undo_rows(caches.iter_mut().filter_map(|layer| match layer {
                        LayerState::Rotating(cache) => Some(cache),
                        _ => None,
                    }));
                    let normed = self.model.norm.forward(&h);
                    logits.push(self.model.project_normed(&normed));
                    hidden.push(normed);
                }
            }
            (concat_positions(&logits), concat_positions(&hidden))
        })
    }

    /// Unwind the last `rejected` verify positions from every layer of the
    /// sequence's state.
    ///
    /// # Errors
    ///
    /// A layer whose undo log cannot cover `rejected` writes (non-FP16
    /// sliding storage; [`Self::mtp_exactness_allows`] declines those).
    ///
    /// The layers are rewound in order and not checked up front: the rotating
    /// cache's validation is interleaved with its apply step in core, so an
    /// all-or-nothing pre-check would need a core refactor. The up-front
    /// decline keeps the failure unreachable for a supported configuration.
    ///
    /// Used by: `MellumMtpTargetAdapter::verify_finalize`.
    pub(crate) fn mtp_rollback_for_sequence(
        &self,
        state: Option<&mut [LayerState]>,
        rejected: i32,
    ) -> Result<(), String> {
        if rejected <= 0 {
            return Ok(());
        }
        self.with_mtp_state(state, |caches| {
            caches
                .iter_mut()
                .enumerate()
                .try_for_each(|(index, layer)| {
                    layer
                        .rewind_decode_appends(rejected)
                        .map_err(|err| format!("Mellum MTP rollback, layer {index}: {err}"))
                })
        })
    }

    /// Absolute offset of the sequence's state: the first full-attention
    /// layer's, or the largest layer offset when there is none.
    ///
    /// Used by: `MellumMtpTargetAdapter`.
    pub(crate) fn mtp_cache_offset_for_sequence(&self, state: Option<&mut [LayerState]>) -> i32 {
        self.with_mtp_state(state, |caches| {
            caches
                .iter()
                .find_map(|layer| layer.as_kv().map(|kv| kv.offset))
                .or_else(|| caches.iter().map(LayerState::offset).max())
                .unwrap_or(0)
        })
    }

    /// Whether MTP may engage on this model at `block_size`.
    ///
    /// The verify replays decode steps, so the block is byte-identical to
    /// the chain by construction and there is nothing to measure. What can
    /// still fail is the rollback: the rotating cache's undo log covers FP16
    /// storage only, so a sliding layer stored in any other mode declines.
    ///
    /// Used by: `speculative_burst::mtp_capable_target`, the offline
    /// `run_offline_mtp` gate.
    pub fn mtp_exactness_allows(&self, block_size: usize) -> bool {
        if block_size < 2 {
            return false;
        }
        if let Err(reason) =
            crate::models::mellum_mtp_config::check_block_size(block_size, "block size")
        {
            tracing::warn!("Mellum MTP declined: {reason}");
            return false;
        }
        match self.mtp_decline_reason() {
            Some(reason) => {
                tracing::warn!("Mellum MTP declined: {reason}");
                false
            }
            None => true,
        }
    }

    /// Why MTP cannot engage on this model's configured caches, if it cannot.
    pub(crate) fn mtp_decline_reason(&self) -> Option<String> {
        let window = self.model.sliding_window;
        self.model
            .layers
            .iter()
            .enumerate()
            .filter(|(_, layer)| layer.self_attn.is_sliding)
            .map(|(index, _)| {
                (
                    index,
                    self.kv_cache_layer_modes
                        .rotating_mode_for_layer(index, window),
                )
            })
            .find(|(_, mode)| *mode != KVCacheMode::Fp16)
            .map(|(index, mode)| {
                format!(
                    "sliding layer {index} stores its window as {mode:?}; the verify rollback \
                     restores FP16 rotating caches only (use the default --kv-cache-mode)"
                )
            })
    }
}

/// Concatenate per-position `[1, 1, D]` blocks along the sequence axis.
fn concat_positions(rows: &[UniquePtr<MlxArray>]) -> UniquePtr<MlxArray> {
    let refs: Vec<&MlxArray> = rows
        .iter()
        .map(|row| row.as_ref().expect("verify row"))
        .collect();
    match refs.as_slice() {
        [one] => mlxcel_core::copy(one),
        _ => mlxcel_core::concatenate_many(&refs, 1),
    }
}
