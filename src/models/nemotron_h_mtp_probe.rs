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

//! Block-versus-chain exactness probe for the Nemotron-H MTP verify (issues
//! #3260, #3878), and the gate that picks the verify mode per block width.
//!
//! Each draw prefills one state and walks it block by block. A block is
//! first run through the verify forward in the mode under test (a kept block
//! whole; a rejected one with a wrong tail, rolled back to its bonus token,
//! then its real tail), unwound completely, and then replayed on the same
//! state as the classic path: one single-token
//! [`NemotronHModel::forward_with_caches`] per position. The two sets of
//! logits are compared byte for byte, so a pass also clears the rollback that
//! put the state back.

use super::{NemotronHModel, NemotronLayerCache};
use crate::models::mtp_block_verify::{
    MtpVerifyMode, gate_block_width, probe_segments, probe_walk_len, verify_mode,
};
use crate::models::speculative_exactness::{
    BlockChainExactness, ProbeKey, compare_block_against_chain,
};
use crate::models::speculative_exactness_draws as draws;

/// Prompt length of one exactness draw.
const PROBE_PROMPT_LEN: usize = 16;
/// Independent draws one probe run compares.
const PROBE_DRAWS: usize = 2;

impl NemotronHModel {
    /// Whether MTP may engage on this checkpoint at `block_size`.
    ///
    /// There is no static kernel prerequisite: the answer is the measured
    /// [`Self::probe_block_chain_exactness`], memoized per (model, block
    /// width) through
    /// [`mtp_exactness_gate`](crate::models::speculative_exactness::mtp_exactness_gate),
    /// which also owns the decline log and the `MLXCEL_MTP_ALLOW_INEXACT`
    /// override. The same run decides whether verify blocks up to this width
    /// run batched or as a decode-step chain (see
    /// [`gate_block_width`]).
    ///
    /// Used by: `speculative_burst::mtp_capable_target`, the offline
    /// `run_offline_mtp` gate, [`Self::mtp_verify_mode`].
    pub fn mtp_exactness_allows(&self, block_size: usize) -> bool {
        let key = ProbeKey {
            family: crate::models::speculative_exactness::ProbeFamily::NemotronH,
            block_size: block_size as u32,
            hidden_size: self.config.hidden_size as u32,
            num_hidden_layers: self.layers.len() as u32,
        };
        gate_block_width("Nemotron-H", &self.mtp_block_widths, key, |mode| {
            self.probe_block_chain_exactness(block_size, mode)
        })
    }

    /// Whether a verify block of `block_size` rows is proven to run the fully
    /// batched plan, the configuration that made the B = 1 burst beat
    /// classic decode on GB10 (issue #3929). The lower rungs that also batch
    /// the dense projections and LM head (`ROW_ROUTER`, `ROW_ROPE`) were not
    /// measured and answer `false` (issue #3960). `false` before the gate has
    /// run at that width.
    ///
    /// Used by: `speculative_burst::mtp_verify_batches_weight_reads`.
    pub(crate) fn mtp_verify_batches_weight_reads(&self, block_size: usize) -> bool {
        self.mtp_block_widths.runs_measured_batched_plan(block_size)
    }

    /// The mode a verify forward of `width` rows runs in.
    ///
    /// Used by: [`Self::forward_speculative_for_sequence`].
    pub(crate) fn mtp_verify_mode(&self, width: usize) -> MtpVerifyMode {
        verify_mode(&self.mtp_block_widths, width, || {
            self.mtp_exactness_allows(width);
        })
    }

    /// Measure, on this loaded checkpoint, whether the verify forward in
    /// `mode` gives the single-token decode chain's logits byte for byte, for
    /// every block width in `2..=block_size`, with every other block rejected
    /// and rolled back first.
    ///
    /// Used by: [`Self::mtp_exactness_allows`], the block verify tests.
    pub(crate) fn probe_block_chain_exactness(
        &self,
        block_size: usize,
        mode: MtpVerifyMode,
    ) -> BlockChainExactness {
        if block_size < 2 {
            return BlockChainExactness::NotRun("block width below 2 drafts nothing");
        }
        let vocab = self.vocab_size();
        if vocab < 2 {
            return BlockChainExactness::NotRun("degenerate vocabulary");
        }
        let lengths = draws::prompt_lengths(PROBE_PROMPT_LEN, PROBE_DRAWS, None);
        draws::run_draws(&lengths, |draw, prompt_len| {
            let prompt = draws::as_input(&draws::prompt_tokens(draw, prompt_len, vocab));
            let walk = draws::block_tokens(draw, probe_walk_len(block_size), vocab);

            let mut state: Vec<NemotronLayerCache> = NemotronHModel::make_caches(self);
            let _ = self.last_logits_with_caches(&prompt, &mut state, prompt_len - 1);
            let rows = |logits: &mlxcel_core::MlxArray, count: usize| {
                (0..count)
                    .map(|row| draws::position_bytes(logits, row as i32))
                    .collect::<Vec<_>>()
            };
            let mut block_positions = Vec::with_capacity(walk.len());
            let mut chain_positions = Vec::with_capacity(walk.len());
            let mut cursor = 0;
            for (width, reject) in probe_segments(block_size) {
                let block = &walk[cursor..cursor + width];
                cursor += width;
                // The capture that takes the state back to where the block
                // started: the whole block's, or the bonus row's.
                let unwind = if reject {
                    // The block is verified with a wrong tail, rolled back to
                    // the bonus, and the real tail is verified from there, so
                    // the partial rollback is part of what the comparison
                    // clears.
                    let mut wrong = block.to_vec();
                    for token in &mut wrong[1..] {
                        *token = (*token + 1) % vocab as i32;
                    }
                    let mut rejected = self.forward_speculative(&wrong, &mut state, mode);
                    block_positions.extend(rows(&rejected.logits, 1));
                    if Self::rollback_speculative(&mut state, &rejected.capture, 1).is_err() {
                        return BlockChainExactness::NotRun("the probe's rollback failed");
                    }
                    let tail = self.forward_speculative(&block[1..], &mut state, mode);
                    block_positions.extend(rows(&tail.logits, width - 1));
                    if Self::rollback_speculative(&mut state, &tail.capture, 0).is_err() {
                        return BlockChainExactness::NotRun("the probe's rollback failed");
                    }
                    // Only the bonus row of the rejected block is left.
                    rejected.capture.block_len = 1;
                    rejected.capture
                } else {
                    let out = self.forward_speculative(block, &mut state, mode);
                    block_positions.extend(rows(&out.logits, width));
                    out.capture
                };
                // Unwind the whole block and replay it as classic decode
                // steps on the same state.
                if Self::rollback_speculative(&mut state, &unwind, 0).is_err() {
                    return BlockChainExactness::NotRun("the probe's rollback failed");
                }
                for token in block {
                    let logits = self.forward_with_caches(&draws::as_input(&[*token]), &mut state);
                    chain_positions.push(draws::position_bytes(&logits, 0));
                }
            }
            compare_block_against_chain(&block_positions, &chain_positions)
        })
    }
}
