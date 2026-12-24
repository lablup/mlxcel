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

//! MTP target hooks for Nemotron-H (issue #3260).
//!
//! Everything the `nemotron_h_mtp_target` adapter needs from the model that
//! the classic forward does not provide: a prefill that keeps the post
//! `norm_f` hidden of every prompt position, a verify forward over the
//! `[bonus] ++ draft` block that records the Mamba-2 state after every
//! position, and the rollback to any accepted length. The exactness probe
//! and the gate behind
//! [`mtp_exactness_gate`](crate::models::speculative_exactness::mtp_exactness_gate)
//! live in `nemotron_h_mtp_probe`.
//!
//! ## How the verify forward runs
//!
//! The temperature-0 contract is that a verify block emits the logits the
//! same number of single-token decode steps would. A Nemotron-H Mamba mixer
//! does not use the same arithmetic at `T = 1` and at `T > 1`: one token takes
//! the single-step kernel ([`super::NemotronHMamba2Mixer`]'s `forward_fused` /
//! `ssm_step_kernel`), a longer input takes the chunked SSD scan, and the two
//! do not agree bit for bit. So a plain multi-token forward is not a verify
//! forward. Two forwards are:
//!
//! - the **chain** ([`MtpVerifyMode::Chain`]) issues exactly the calls
//!   classic decode issues, one `[1, 1]` input after another through
//!   [`NemotronHModel::hidden_layer_stack`], and is equal to the decode chain
//!   by construction;
//! - the **block** ([`MtpVerifyMode::Block`], issue #3878) keeps the Mamba
//!   convolution and SSM step, the KV appends and the attention call on that
//!   per-position path and runs over the whole block the stateless
//!   sub-operations its plan names (see `nemotron_h_mtp_block_verify`). A
//!   sub-operation may be batched only where MLX dispatches the same
//!   arithmetic at `M = K` as at `M = 1`, which the probe measures per width,
//!   most batched plan first. A width with no byte-identical plan, a
//!   one-token verify and `MLXCEL_MTP_VERIFY_BLOCK=0` take the chain.
//!
//! Either way the rollback capture is free: the conv window and the SSM state
//! after position `i` are the Mamba cache entries between step `i` and step
//! `i + 1` (upstream's `_mamba_update_timewise` state history), and handing
//! them back is a handle copy.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use mlxcel_core::cache::LayerState;
use mlxcel_core::prefill_plan::{PrefillCaps, PrefillChunk, PrefillPlan, PrefillSplits};
use mlxcel_core::{MlxArray, UniquePtr};

use super::{LentNemotronCaches, NemotronHModel, NemotronLayerCache, NemotronMambaCache};
use crate::models::mtp_block_verify::MtpVerifyMode;

/// The Mamba-2 state of one verify block, for
/// [`NemotronHModel::rollback_speculative_cache_for_sequence`].
///
/// `mamba[layer][keep]` is the conv window and SSM state of Mamba layer
/// `layer` (in cache order) after the first `keep` block positions, for
/// `keep` in `0..=block_len`; entry `0` is the state the block started from.
pub(crate) struct NemotronSpeculativeCapture {
    pub(crate) block_len: usize,
    pub(crate) mamba: Vec<Vec<NemotronMambaCache>>,
}

/// One verify forward: `[1, block, vocab]` logits, the `[1, block, hidden]`
/// post `norm_f` hidden the drafter consumes, and the rollback capture.
pub(crate) struct NemotronVerifyOutput {
    pub(crate) logits: UniquePtr<MlxArray>,
    pub(crate) hidden: UniquePtr<MlxArray>,
    pub(crate) capture: NemotronSpeculativeCapture,
}

pub(super) fn clone_mamba_state(cache: &NemotronMambaCache) -> NemotronMambaCache {
    NemotronMambaCache {
        conv_state: cache.conv_state.as_ref().map(|a| mlxcel_core::copy(a)),
        ssm_state: cache.ssm_state.as_ref().map(|a| mlxcel_core::copy(a)),
    }
}

fn concat_rows(rows: &[UniquePtr<MlxArray>]) -> UniquePtr<MlxArray> {
    let refs: Vec<&MlxArray> = rows
        .iter()
        .map(|row| row.as_ref().expect("a forward returns an array"))
        .collect();
    mlxcel_core::concatenate_many(&refs, 1)
}

impl NemotronHModel {
    /// Run `f` on the typed caches of a scheduler sequence's pool-owned layer
    /// state, or on the fallback slot the offline CLI decodes on (`None`).
    pub(super) fn with_speculative_caches<R>(
        &self,
        state: Option<&mut [LayerState]>,
        f: impl FnOnce(&mut [NemotronLayerCache]) -> R,
    ) -> Result<R, String> {
        match state {
            Some(state) => {
                let mut caches = LentNemotronCaches::take(state, &self.block_types)?;
                Ok(f(&mut caches))
            }
            None => Ok(f(&mut self.fallback.borrow_mut())),
        }
    }

    /// The pieces classic serving prefills `tokens[start..len]` in, split at
    /// the scheduler's snapshot boundaries `splits` (issue #3922): the plan
    /// classic prefill builds, with this model's capabilities.
    ///
    /// Used by: `NemotronHMtpTargetAdapter::prefill_and_seed`.
    pub(crate) fn mtp_prefill_ranges(
        &self,
        len: usize,
        start: usize,
        splits: impl Into<PrefillSplits>,
        chunk: impl Into<PrefillChunk>,
    ) -> Vec<Range<usize>> {
        let caps = PrefillCaps::for_model(self, false);
        PrefillPlan::with_prefix(len, start, splits, chunk, caps).ranges()
    }

    /// [`Self::forward_prefill_ranges_with_hidden_for_sequence`] over the
    /// whole of `tokens`, in `chunk` pieces.
    #[cfg(test)]
    pub(crate) fn forward_prefill_with_hidden_for_sequence(
        &self,
        tokens: &[i32],
        state: Option<&mut [LayerState]>,
        chunk: impl Into<PrefillChunk>,
    ) -> Result<(UniquePtr<MlxArray>, UniquePtr<MlxArray>), String> {
        let ranges = self.mtp_prefill_ranges(tokens.len(), 0, PrefillSplits::NONE, chunk);
        self.forward_prefill_ranges_with_hidden_for_sequence(
            tokens,
            &ranges,
            state,
            &AtomicBool::new(false),
        )
        .map(|out| out.expect("the prefill is not cancelled"))
    }

    /// Prompt prefill that keeps the drafter's input: the last range's last
    /// position `[1, 1, vocab]` logits and the post `norm_f` hidden of every
    /// forwarded position, `[1, L, hidden]`.
    ///
    /// `ranges` index `tokens` and come from [`Self::mtp_prefill_ranges`]:
    /// the pieces and every operation on the state are the ones classic
    /// prefill runs ([`Self::last_logits_with_caches`] over the same
    /// [`PrefillPlan`]), so the sequence state and the first sampled token
    /// are the classic ones.
    ///
    /// `Ok(None)` when `cancel` was set before one of the ranges: it is read
    /// before each (issue #4377).
    ///
    /// Used by: `NemotronHMtpTargetAdapter::prefill_and_seed`.
    pub(crate) fn forward_prefill_ranges_with_hidden_for_sequence(
        &self,
        tokens: &[i32],
        ranges: &[Range<usize>],
        state: Option<&mut [LayerState]>,
        cancel: &AtomicBool,
    ) -> Result<Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>, String> {
        if ranges.iter().all(|range| range.is_empty()) {
            return Err("Nemotron-H MTP prefill: no token to forward".to_string());
        }
        self.with_speculative_caches(state, |caches| {
            let mut logits = None;
            let mut hidden_rows: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(ranges.len());
            for (index, range) in ranges.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                let piece_tokens = &tokens[range.clone()];
                #[cfg(test)]
                crate::models::prefill_test_support::record_prefill_forward(piece_tokens.len());
                let ids =
                    mlxcel_core::from_slice_i32(piece_tokens, &[1, piece_tokens.len() as i32]);
                let h = self.embeddings.forward(&ids);
                let hidden = self.hidden_layer_stack(h, caches);
                if index + 1 == ranges.len() {
                    let row =
                        mlxcel_core::generate::logits_at_position(&hidden, piece_tokens.len() - 1);
                    logits = Some(self.lm_head.forward(&row));
                } else {
                    mlxcel_core::eval(&hidden);
                    mlxcel_core::clear_memory_cache();
                }
                hidden_rows.push(hidden);
            }
            Some((
                logits.expect("a prefill has at least one piece"),
                concat_rows(&hidden_rows),
            ))
        })
    }

    /// Verify forward over `tokens` (`[bonus] ++ draft`) in `mode` (see the
    /// module docs), recording the Mamba state after every position.
    ///
    /// Used by: [`Self::forward_speculative_with_mode`], the exactness probe
    /// (`nemotron_h_mtp_probe`), which runs on throwaway caches.
    pub(super) fn forward_speculative(
        &self,
        tokens: &[i32],
        caches: &mut [NemotronLayerCache],
        mode: MtpVerifyMode,
    ) -> NemotronVerifyOutput {
        match mode {
            MtpVerifyMode::Block(plan) if tokens.len() >= 2 => {
                self.forward_speculative_block(tokens, caches, plan)
            }
            _ => self.forward_speculative_chain(tokens, caches),
        }
    }

    /// The verify forward as one decode step per position.
    fn forward_speculative_chain(
        &self,
        tokens: &[i32],
        caches: &mut [NemotronLayerCache],
    ) -> NemotronVerifyOutput {
        let mamba_slots: Vec<usize> = caches
            .iter()
            .enumerate()
            .filter(|(_, cache)| matches!(cache, NemotronLayerCache::Mamba(_)))
            .map(|(index, _)| index)
            .collect();
        let snapshot = |caches: &[NemotronLayerCache], history: &mut [Vec<NemotronMambaCache>]| {
            for (slot, states) in mamba_slots.iter().zip(history.iter_mut()) {
                if let NemotronLayerCache::Mamba(cache) = &caches[*slot] {
                    states.push(clone_mamba_state(cache));
                }
            }
        };
        let mut mamba: Vec<Vec<NemotronMambaCache>> = mamba_slots
            .iter()
            .map(|_| Vec::with_capacity(tokens.len() + 1))
            .collect();
        snapshot(caches, &mut mamba);

        let mut logits_rows = Vec::with_capacity(tokens.len());
        let mut hidden_rows = Vec::with_capacity(tokens.len());
        for token in tokens {
            let ids = mlxcel_core::from_slice_i32(&[*token], &[1, 1]);
            let h = self.embeddings.forward(&ids);
            let hidden = self.hidden_layer_stack(h, caches);
            let logits = self.lm_head.forward(&hidden);
            // One step's graph at a time, as classic decode evaluates it.
            mlxcel_core::eval(&logits);
            snapshot(caches, &mut mamba);
            logits_rows.push(logits);
            hidden_rows.push(hidden);
        }
        NemotronVerifyOutput {
            logits: concat_rows(&logits_rows),
            hidden: concat_rows(&hidden_rows),
            capture: NemotronSpeculativeCapture {
                block_len: tokens.len(),
                mamba,
            },
        }
    }

    /// Sequence-routed verify forward, as one block where
    /// [`Self::mtp_verify_mode`] has proven the width and as single-token
    /// decode steps otherwise.
    ///
    /// Used by: `NemotronHMtpTargetAdapter::verify_forward`.
    pub(crate) fn forward_speculative_for_sequence(
        &self,
        tokens: &[i32],
        state: Option<&mut [LayerState]>,
    ) -> Result<NemotronVerifyOutput, String> {
        // Decided before the state is borrowed: a first use of a width runs
        // the exactness probe, on caches of its own.
        let mode = self.mtp_verify_mode(tokens.len());
        self.forward_speculative_with_mode(tokens, state, mode)
    }

    /// [`Self::forward_speculative_for_sequence`] in an explicit `mode`.
    ///
    /// Used by: [`Self::forward_speculative_for_sequence`], the block verify
    /// tests.
    pub(crate) fn forward_speculative_with_mode(
        &self,
        tokens: &[i32],
        state: Option<&mut [LayerState]>,
        mode: MtpVerifyMode,
    ) -> Result<NemotronVerifyOutput, String> {
        if tokens.is_empty() {
            return Err("Nemotron-H MTP verify: empty block".to_string());
        }
        self.with_speculative_caches(state, |caches| {
            self.forward_speculative(tokens, caches, mode)
        })
    }

    /// Rewind `caches` to the first `keep` positions of the block `capture`
    /// describes: every Mamba layer gets the conv window and SSM state it
    /// held after position `keep`, every attention cache drops the
    /// `block_len - keep` rows the rejected positions wrote.
    pub(super) fn rollback_speculative(
        caches: &mut [NemotronLayerCache],
        capture: &NemotronSpeculativeCapture,
        keep: usize,
    ) -> Result<(), String> {
        if keep > capture.block_len {
            return Err(format!(
                "Nemotron-H rollback: keep {keep} exceeds the block length {}",
                capture.block_len
            ));
        }
        let trim = (capture.block_len - keep) as i32;
        let mut history = capture.mamba.iter();
        for cache in caches.iter_mut() {
            match cache {
                NemotronLayerCache::Attention(kv) => {
                    let trimmed = kv.trim(trim);
                    if trimmed != trim {
                        return Err(format!(
                            "Nemotron-H rollback: an attention cache dropped {trimmed} of {trim} \
                             rejected positions"
                        ));
                    }
                }
                NemotronLayerCache::Mamba(mamba) => {
                    let states = history.next().ok_or_else(|| {
                        "Nemotron-H rollback: the capture holds fewer Mamba layers than the model"
                            .to_string()
                    })?;
                    let kept = states.get(keep).ok_or_else(|| {
                        format!("Nemotron-H rollback: no Mamba state captured at position {keep}")
                    })?;
                    *mamba = clone_mamba_state(kept);
                    // Materialized here so the restored state stands alone
                    // instead of pinning the rejected steps' graph.
                    for restored in [&mamba.conv_state, &mamba.ssm_state].into_iter().flatten() {
                        mlxcel_core::eval(restored);
                    }
                }
            }
        }
        if history.next().is_some() {
            return Err(
                "Nemotron-H rollback: the capture holds more Mamba layers than the model"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Sequence-routed rollback (`keep` in `0..=block_len`; the block length
    /// itself keeps everything and only drops nothing).
    ///
    /// Used by: `NemotronHMtpTargetAdapter::verify_finalize`.
    pub(crate) fn rollback_speculative_cache_for_sequence(
        &self,
        state: Option<&mut [LayerState]>,
        capture: &NemotronSpeculativeCapture,
        keep: usize,
    ) -> Result<(), String> {
        self.with_speculative_caches(state, |caches| {
            Self::rollback_speculative(caches, capture, keep)
        })?
    }

    /// Absolute offset of the sequence's first attention cache, the position
    /// the adapter rebinds the drafter with.
    ///
    /// Used by: `NemotronHMtpTargetAdapter`.
    pub(crate) fn speculative_cache_offset_for_sequence(
        &self,
        state: Option<&mut [LayerState]>,
    ) -> i32 {
        match state {
            Some(state) => state
                .iter()
                .find_map(|layer| layer.as_kv().map(|kv| kv.offset))
                .unwrap_or(0),
            None => self
                .fallback
                .borrow()
                .iter()
                .find_map(|cache| match cache {
                    NemotronLayerCache::Attention(kv) => Some(kv.offset),
                    NemotronLayerCache::Mamba(_) => None,
                })
                .unwrap_or(0),
        }
    }

    /// Vocabulary width the config declares.
    pub(crate) fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }
}
