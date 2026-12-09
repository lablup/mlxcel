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
//! position, the rollback to any accepted length, and the exactness probe
//! behind the shared
//! [`mtp_exactness_gate`](crate::models::speculative_exactness::mtp_exactness_gate).
//!
//! ## Why the verify forward runs one position at a time
//!
//! The temperature-0 contract is that a verify block emits the logits the
//! same number of single-token decode steps would. A Nemotron-H Mamba mixer
//! does not use the same arithmetic at `T = 1` and at `T > 1`: one token takes
//! the fused single-step kernel ([`super::NemotronHMamba2Mixer`]'s
//! `forward_fused` / `ssm_step_kernel`), a longer input takes the chunked SSD
//! scan, and the two do not agree bit for bit. Every quantized projection adds
//! its own `M = 1` versus `M = K` kernel split on top. So the verify forward
//! issues exactly the calls classic decode issues, one `[1, 1]` input after
//! another through [`NemotronHModel::hidden_layer_stack`], and is equal to the
//! chain by construction rather than by measurement.
//!
//! That choice is also what makes the rollback capture free: the conv window
//! and the SSM state after position `i` are the Mamba cache entries between
//! step `i` and step `i + 1` (upstream's `_mamba_update_timewise` state
//! history), and handing them back is a handle copy.
//!
//! The cost is that the target runs `block` decode steps per round whether or
//! not the drafts are accepted, so this pairing does not make decode faster
//! than classic decode; it makes the bundled head usable and exact. Batching
//! a sub-operation across the block is a follow-up, and each one has to keep
//! [`NemotronHModel::probe_block_chain_exactness`] equal on a real checkpoint.

use mlxcel_core::cache::LayerState;
use mlxcel_core::prefill_plan::{PrefillCaps, PrefillChunk, PrefillPlan};
use mlxcel_core::{MlxArray, UniquePtr};

use super::{LentNemotronCaches, NemotronHModel, NemotronLayerCache, NemotronMambaCache};
use crate::models::speculative_exactness::{
    BlockChainExactness, ProbeKey, compare_block_against_chain, mtp_exactness_gate,
};
use crate::models::speculative_exactness_draws as draws;

/// Prompt length of one exactness draw.
const PROBE_PROMPT_LEN: usize = 16;
/// Independent (prompt, block) draws one probe run compares.
const PROBE_DRAWS: usize = 2;
/// Verify blocks walked per draw, so a rollback-free block feeds the next.
const PROBE_BLOCKS_PER_DRAW: usize = 2;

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

fn clone_mamba_state(cache: &NemotronMambaCache) -> NemotronMambaCache {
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

    /// Prompt prefill that keeps the drafter's input: the last position's
    /// `[1, 1, vocab]` logits and the post `norm_f` hidden of every forwarded
    /// position, `[1, L, hidden]`.
    ///
    /// The pieces and every operation on the state are the ones classic
    /// prefill runs ([`Self::last_logits_with_caches`] over the same
    /// [`PrefillPlan`]), so the sequence state and the first sampled token
    /// are the classic ones.
    ///
    /// Used by: `NemotronHMtpTargetAdapter::prefill_and_seed`.
    pub(crate) fn forward_prefill_with_hidden_for_sequence(
        &self,
        tokens: &[i32],
        state: Option<&mut [LayerState]>,
        chunk: impl Into<PrefillChunk>,
    ) -> Result<(UniquePtr<MlxArray>, UniquePtr<MlxArray>), String> {
        if tokens.is_empty() {
            return Err("Nemotron-H MTP prefill: no token to forward".to_string());
        }
        let caps = PrefillCaps::for_model(self, false);
        let plan = PrefillPlan::new(tokens.len(), chunk, caps);
        let pieces = plan.pieces();
        self.with_speculative_caches(state, |caches| {
            let mut logits = None;
            let mut hidden_rows: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(pieces.len());
            for (index, piece) in pieces.iter().enumerate() {
                let piece_tokens = &tokens[piece.range.clone()];
                let ids =
                    mlxcel_core::from_slice_i32(piece_tokens, &[1, piece_tokens.len() as i32]);
                let h = self.embeddings.forward(&ids);
                let hidden = self.hidden_layer_stack(h, caches);
                if index + 1 == pieces.len() {
                    let row =
                        mlxcel_core::generate::logits_at_position(&hidden, piece_tokens.len() - 1);
                    logits = Some(self.lm_head.forward(&row));
                } else {
                    mlxcel_core::eval(&hidden);
                    mlxcel_core::clear_memory_cache();
                }
                hidden_rows.push(hidden);
            }
            (
                logits.expect("a prefill has at least one piece"),
                concat_rows(&hidden_rows),
            )
        })
    }

    /// Verify forward over `tokens` (`[bonus] ++ draft`), one decode step per
    /// position (see the module docs), recording the Mamba state after each.
    fn forward_speculative(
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

    /// Sequence-routed verify forward.
    ///
    /// Used by: `NemotronHMtpTargetAdapter::verify_forward`.
    pub(crate) fn forward_speculative_for_sequence(
        &self,
        tokens: &[i32],
        state: Option<&mut [LayerState]>,
    ) -> Result<NemotronVerifyOutput, String> {
        if tokens.is_empty() {
            return Err("Nemotron-H MTP verify: empty block".to_string());
        }
        self.with_speculative_caches(state, |caches| self.forward_speculative(tokens, caches))
    }

    /// Rewind `caches` to the first `keep` positions of the block `capture`
    /// describes: every Mamba layer gets the conv window and SSM state it
    /// held after position `keep`, every attention cache drops the
    /// `block_len - keep` rows the rejected positions wrote.
    fn rollback_speculative(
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

    /// Whether MTP may engage on this checkpoint at `block_size`.
    ///
    /// There is no static kernel prerequisite: the verify forward is the
    /// decode chain (see the module docs), so the answer is the measured
    /// [`Self::probe_block_chain_exactness`], memoized per (model, block
    /// width) through [`mtp_exactness_gate`], which also owns the decline
    /// log and the `MLXCEL_MTP_ALLOW_INEXACT` override.
    ///
    /// Used by: `speculative_burst::mtp_capable_target`, the offline
    /// `run_offline_mtp` gate, `speculative_bench`.
    pub fn mtp_exactness_allows(&self, block_size: usize) -> bool {
        let key = ProbeKey {
            block_size: block_size as u32,
            hidden_size: self.config.hidden_size as u32,
            num_hidden_layers: self.layers.len() as u32,
        };
        mtp_exactness_gate(key, || self.probe_block_chain_exactness(block_size))
    }

    /// Measure, on this loaded checkpoint, whether verify blocks of
    /// `block_size` produce byte-identical logits to the single-token decode
    /// chain, with every other block rejected and rolled back first. Both
    /// arms run on throwaway caches, so no sequence state is touched.
    ///
    /// Used by: [`Self::mtp_exactness_allows`].
    pub fn probe_block_chain_exactness(&self, block_size: usize) -> BlockChainExactness {
        if block_size < 2 {
            return BlockChainExactness::NotRun("block width below 2 drafts nothing");
        }
        let vocab = self.vocab_size();
        if vocab < 2 {
            return BlockChainExactness::NotRun("degenerate vocabulary");
        }
        let lengths = draws::prompt_lengths(PROBE_PROMPT_LEN, PROBE_DRAWS, None);
        draws::run_draws(&lengths, |draw, prompt_len| {
            let prompt = draws::prompt_tokens(draw, prompt_len, vocab);
            let walk = draws::block_tokens(draw, block_size * PROBE_BLOCKS_PER_DRAW, vocab);

            let mut chain_caches = NemotronHModel::make_caches(self);
            let _ = self.last_logits_with_caches(
                &draws::as_input(&prompt),
                &mut chain_caches,
                prompt.len() - 1,
            );
            let mut chain_positions = Vec::with_capacity(walk.len());
            for token in &walk {
                let logits =
                    self.forward_with_caches(&draws::as_input(&[*token]), &mut chain_caches);
                chain_positions.push(draws::position_bytes(&logits, 0));
            }

            let mut block_caches = NemotronHModel::make_caches(self);
            let _ = self.last_logits_with_caches(
                &draws::as_input(&prompt),
                &mut block_caches,
                prompt.len() - 1,
            );
            let mut block_positions = Vec::with_capacity(walk.len());
            for (round, block) in walk.chunks(block_size).enumerate() {
                // Odd rounds reject every draft first: the block is verified
                // with a wrong tail, rolled back to the bonus, and the real
                // tail is verified from there, so the rollback is part of
                // what the comparison clears.
                if round % 2 == 1 && block.len() > 1 {
                    let mut wrong = block.to_vec();
                    for token in &mut wrong[1..] {
                        *token = (*token + 1) % vocab as i32;
                    }
                    let rejected = self.forward_speculative(&wrong, &mut block_caches);
                    block_positions.push(draws::position_bytes(&rejected.logits, 0));
                    if Self::rollback_speculative(&mut block_caches, &rejected.capture, 1).is_err()
                    {
                        return BlockChainExactness::NotRun("the probe's rollback failed");
                    }
                    let out = self.forward_speculative(&block[1..], &mut block_caches);
                    for index in 0..block.len() - 1 {
                        block_positions.push(draws::position_bytes(&out.logits, index as i32));
                    }
                    continue;
                }
                let out = self.forward_speculative(block, &mut block_caches);
                for index in 0..block.len() {
                    block_positions.push(draws::position_bytes(&out.logits, index as i32));
                }
            }
            compare_block_against_chain(&block_positions, &chain_positions)
        })
    }
}
