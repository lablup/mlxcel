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

//! Block-versus-chain exactness probe for the Mellum MTP verify (issue
//! #3878), and the gate that picks the verify mode per block width.
//!
//! Each draw prefills one state and walks it block by block. A block is
//! first run through the verify hook in the mode under test (a kept block
//! whole; a rejected one with a wrong tail, rolled back to its bonus token,
//! then its real tail), unwound completely, and then replayed on the same
//! state as the classic path: one single-token
//! [`MellumModel::forward_with_caches`] per position, with no lookahead
//! scope. The two sets of logits are compared byte for byte, so a pass also
//! clears the rollback that put the state back.
//!
//! Both arms share the prefill: a long draw then pays for one prefill instead
//! of two, and the reference chain starts from the state the rollback left,
//! not from a second state that merely should be equal.
//!
//! ## Why the draws are short
//!
//! A draw past the 1024-token sliding window would put the rotating cache's
//! wrap point inside a verify block, but it cannot serve as a reference on
//! every backend: on CUDA the default cuDNN one-row decode attention is not
//! bit-reproducible once the context reaches 256 tokens (#2128, #3898;
//! repeat runs of the same prefill and four classic decode steps differ from
//! each other, see `mellum_decode_reproducibility` and
//! `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`), so a long
//! draw declines at random whatever the verify does. The wrap is covered
//! where it can be decided: the tiny-model tests hold the block forward to
//! the classic chain's bytes with the wrap point inside the block and past
//! it, and with `MLXCEL_SDPA_DETERMINISTIC=1` the real checkpoint passes
//! [`MellumWrapper::probe_block_chain_exactness_at`] at prompt lengths
//! around and past the window.

use mlxcel_core::cache::LayerState;

#[cfg(doc)]
use super::MellumModel;
use super::MellumWrapper;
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
const PROBE_DRAWS: usize = 3;

impl MellumWrapper {
    fn mtp_probe_key(&self, block_size: usize) -> ProbeKey {
        ProbeKey {
            family: crate::models::speculative_exactness::ProbeFamily::Mellum,
            block_size: block_size as u32,
            hidden_size: mlxcel_core::array_shape(&self.model.norm.weight)[0] as u32,
            num_hidden_layers: self.model.layers.len() as u32,
        }
    }

    /// Run the exactness gate at `block_size` (once per process and width)
    /// and record whether verify blocks up to it run batched.
    ///
    /// Used by: [`Self::mtp_exactness_allows`], [`Self::mtp_verify_mode`].
    pub(super) fn mtp_gate_block_width(&self, block_size: usize) -> bool {
        gate_block_width(
            "Mellum",
            &self.mtp_block_widths,
            self.mtp_probe_key(block_size),
            |mode| self.probe_block_chain_exactness(block_size, mode),
        )
    }

    /// The mode a verify forward of `width` rows runs in.
    ///
    /// Used by: [`Self::mtp_verify_for_sequence`].
    pub(crate) fn mtp_verify_mode(&self, width: usize) -> MtpVerifyMode {
        verify_mode(&self.mtp_block_widths, width, || {
            self.mtp_gate_block_width(width);
        })
    }

    /// Measure, on this loaded checkpoint, whether the verify forward in
    /// `mode` gives the single-token decode chain's logits byte for byte, for
    /// every block width in `2..=block_size`, with every other block rejected
    /// and rolled back first.
    ///
    /// Used by: [`Self::mtp_gate_block_width`], the block verify tests.
    pub(crate) fn probe_block_chain_exactness(
        &self,
        block_size: usize,
        mode: MtpVerifyMode,
    ) -> BlockChainExactness {
        self.probe_block_chain_exactness_at(block_size, mode, &[PROBE_PROMPT_LEN; PROBE_DRAWS])
    }

    /// [`Self::probe_block_chain_exactness`] over explicit prompt lengths,
    /// one draw each.
    ///
    /// Used by: [`Self::probe_block_chain_exactness`], the block verify tests
    /// (prompts around the tiny model's window) and the real-checkpoint
    /// survey.
    pub(crate) fn probe_block_chain_exactness_at(
        &self,
        block_size: usize,
        mode: MtpVerifyMode,
        lengths: &[usize],
    ) -> BlockChainExactness {
        if block_size < 2 {
            return BlockChainExactness::NotRun("block width below 2 drafts nothing");
        }
        let vocab = mlxcel_core::array_shape(self.model.embed_tokens.weight())[0] as usize;
        if vocab < 2 {
            return BlockChainExactness::NotRun("degenerate vocabulary");
        }
        draws::run_draws(lengths, |draw, prompt_len| {
            self.probe_draw(draw, prompt_len, block_size, mode, vocab)
        })
    }

    fn probe_draw(
        &self,
        draw: usize,
        prompt_len: usize,
        block_size: usize,
        mode: MtpVerifyMode,
        vocab: usize,
    ) -> BlockChainExactness {
        let prompt = draws::as_input(&draws::prompt_tokens(draw, prompt_len, vocab));
        let walk = draws::block_tokens(draw, probe_walk_len(block_size), vocab);

        let mut state: Vec<LayerState> = self.fresh_state();
        mlxcel_core::eval(&self.model.forward_with_caches(&prompt, &mut state));
        let verify = |tokens: &[i32], state: &mut [LayerState], rows: std::ops::Range<usize>| {
            let (logits, _) = self.mtp_verify_on_state(tokens, state, mode);
            rows.map(|row| draws::position_bytes(&logits, row as i32))
                .collect::<Vec<_>>()
        };
        let mut block_positions = Vec::with_capacity(walk.len());
        let mut chain_positions = Vec::with_capacity(walk.len());
        let mut cursor = 0;
        for (width, reject) in probe_segments(block_size) {
            let block = &walk[cursor..cursor + width];
            cursor += width;
            if reject {
                // The block is verified with a wrong tail, rolled back to the
                // bonus, and the real tail is verified from there, so the
                // partial rollback is part of what the comparison clears.
                let mut wrong = block.to_vec();
                for token in &mut wrong[1..] {
                    *token = (*token + 1) % vocab as i32;
                }
                block_positions.extend(verify(&wrong, &mut state, 0..1));
                if Self::mtp_rollback_on_state(&mut state, width as i32 - 1).is_err() {
                    return BlockChainExactness::NotRun("the probe's rollback failed");
                }
                block_positions.extend(verify(&block[1..], &mut state, 0..width - 1));
            } else {
                block_positions.extend(verify(block, &mut state, 0..width));
            }
            // Unwind the whole block and replay it as classic decode steps on
            // the same state.
            if Self::mtp_rollback_on_state(&mut state, width as i32).is_err() {
                return BlockChainExactness::NotRun("the probe's rollback failed");
            }
            for token in block {
                let logits = self
                    .model
                    .forward_with_caches(&draws::as_input(&[*token]), &mut state);
                chain_positions.push(draws::position_bytes(&logits, 0));
            }
        }
        compare_block_against_chain(&block_positions, &chain_positions)
    }
}
