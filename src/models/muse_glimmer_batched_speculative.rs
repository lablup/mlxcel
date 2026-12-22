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

//! Muse Glimmer as a DFlash target for a window of concurrent requests
//! (issues #4132 and #4260).
//!
//! The B = 1 target hooks live in `muse_glimmer_speculative.rs`; this module
//! adds what `mlxcel_core::drafter::dflash::round_loop_rows` needs on top:
//!
//! - **Rows keep their own caches.** Each row is prefilled alone on the caches
//!   its own B = 1 burst would have, and nothing is stacked afterwards. The
//!   window's forward ([`MuseGlimmerTextModel::forward_speculative_rows`])
//!   runs the quantized products once over all rows and updates and attends
//!   each row's cache on its own, so rows may differ in prompt length and in
//!   how many tokens they accept.
//! - **Per-row exactness.** A `rows * width` block is a product over that many
//!   rows, and MLX picks the quantized-matmul kernel from that count, so the
//!   B = 1 probe says nothing about it. The window gate
//!   ([`MuseGlimmerTextModel::dflash_batched_exactness_allows`]) requires the
//!   B = 1 gate at the width and then compares every row of a block over rows
//!   of different lengths against that row's own single-token decode chain,
//!   byte for byte. Width 1, the shared classic step, is measured too.
//! - **Widths.** The window's policy picks among the widths from the
//!   assistant's declared depth (four rows) down to 2 whose gates pass
//!   ([`batched_verify_widths`]), and classic steps.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;

use mlxcel_core::drafter::dflash::RowSpeculativeTarget;
use mlxcel_core::drafter::dflash::muse::MUSE_ASSISTANT_INITIAL_BLOCK_SIZE;
use mlxcel_core::{MlxArray, UniquePtr};

use super::speculative::{
    PROBE_CHAIN_HORIZON, ProbeChainKey, VerifyOutput, speculative_buffer_size,
};
use super::{MuseCache, MuseGlimmerTextModel, MuseGlimmerTextWrapper};
use crate::models::speculative_exactness::{
    BlockChainExactness, ProbeKey, cached_exactness_verdict, compare_block_against_chain,
    mtp_exactness_gate,
};
use crate::models::speculative_exactness_draws as draws;

/// Independent synthetic windows the batched probe compares.
const BATCHED_PROBE_DRAWS: usize = 3;

/// Prompt length of each batched probe row.
const BATCHED_PROBE_PROMPT_LEN: usize = 8;

/// `MLXCEL_DFLASH_GLIMMER_BATCH`: whether concurrent Muse Glimmer requests
/// with the assistant drafter share a batched DFlash window. On by default
/// (measured faster than both classic decode and serialized B = 1 bursts on
/// an M3 Ultra, `docs/benchmark_results/muse-glimmer-batched-dflash-m3ultra-2026-12-21.md`);
/// `0` restores the B = 1 burst per request.
pub fn batched_dflash_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| parse_switch(std::env::var("MLXCEL_DFLASH_GLIMMER_BATCH").ok(), true))
}

fn parse_switch(raw: Option<String>, default: bool) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "0" | "false" | "no" | "off") => false,
        Some(v) if matches!(v.as_str(), "1" | "true" | "yes" | "on") => true,
        _ => default,
    }
}

/// The verify widths a Muse Glimmer window may draft at for a requested
/// ceiling, widest first: `MLXCEL_DFLASH_GLIMMER_BATCH_WIDTH` alone when set
/// to a width of at least 2, otherwise every width from the assistant's
/// declared depth down to 2, never above the ceiling. The round loop's policy
/// picks among the ones whose exactness gates pass, and a classic step.
pub fn batched_verify_widths(requested: usize) -> Vec<usize> {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    let override_width = *OVERRIDE.get_or_init(|| {
        std::env::var("MLXCEL_DFLASH_GLIMMER_BATCH_WIDTH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&w| w >= 2)
    });
    widths_for(requested, override_width)
}

fn widths_for(requested: usize, override_width: Option<usize>) -> Vec<usize> {
    match override_width {
        Some(width) => vec![width.min(requested)],
        None => (2..=MUSE_ASSISTANT_INITIAL_BLOCK_SIZE.min(requested))
            .rev()
            .collect(),
    }
}

/// A bit-identical copy of `array` in a buffer of its own. A slice (and an
/// MLX `copy` or `contiguous` of a row-contiguous slice) shares its parent's
/// buffer, so keeping one row of a large slab keeps the whole slab; reading
/// the row back and rebuilding it does not. `array` must be evaluated.
///
/// Used by: the server's row-window prefill
/// (`dflash_rows::run_dflash_rows_on_target`).
pub(crate) fn owned_copy(array: &MlxArray) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(array);
    let dtype = mlxcel_core::array_dtype(array);
    mlxcel_core::from_bytes(&mlxcel_core::array_to_raw_bytes(array), &shape, dtype)
}

/// The caches of the window probe's rows, prefilled once each. A row's draw
/// asks for the same prompt at every width and row count, and a verify block
/// is rewound after it is read, as a served round rewinds a rejected one, so
/// the past-window prefills are not repeated per shape (issue #4260). The key
/// adds the speculative buffer the caches were armed with.
///
/// Used by: [`MuseGlimmerTextModel::probe_batched_block_chain_exactness_at`];
/// dropped by `MuseGlimmerTextModel::release_probe_chains`.
#[derive(Default)]
pub(crate) struct ProbeRowCaches(RefCell<HashMap<(ProbeChainKey, i32), Vec<MuseCache>>>);

impl ProbeRowCaches {
    pub(super) fn clear(&self) {
        self.0.borrow_mut().clear();
    }
}

impl MuseGlimmerTextModel {
    /// Whether a window of `batch` rows may verify `block_size`-row blocks:
    /// the B = 1 gate at that width (block versus chain, long draw included)
    /// and the batched probe, both memoized per process. `batch < 2` is the
    /// B = 1 gate alone, and width 1 (a classic step shared by the rows) the
    /// batched probe alone: one row at width 1 is the chain itself.
    ///
    /// Used by: `dflash_batched_width::warm_batched_dflash_gates`.
    pub fn dflash_batched_exactness_allows(&self, batch: usize, block_size: usize) -> bool {
        if block_size > 1 && !self.dflash_exactness_allows(block_size) {
            return false;
        }
        if batch < 2 {
            return true;
        }
        mtp_exactness_gate(self.batched_probe_key(batch, block_size), || {
            // The same draw plan as the B = 1 probe, the past-window draw
            // included: a verify block reads a wrapped rotating cache
            // differently.
            let lengths = draws::prompt_lengths(
                BATCHED_PROBE_PROMPT_LEN,
                BATCHED_PROBE_DRAWS,
                self.probe_long_context(),
            );
            self.probe_batched_block_chain_exactness_at(batch, block_size, &lengths)
        })
    }

    /// [`Self::dflash_batched_exactness_allows`] from the verdict cache alone:
    /// `Some(decision)` once both gates have a memoized verdict (or one of
    /// them has declined), `None` while either is still unmeasured. Never
    /// runs a probe, so the request path can ask it on the model worker
    /// (issue #4172).
    ///
    /// Used by: `dflash_batched_width::row_window_widths` at request time, and
    /// the shared classic step.
    pub fn dflash_batched_exactness_cached(&self, batch: usize, block_size: usize) -> Option<bool> {
        let single = if block_size < 2 {
            Some(true)
        } else {
            cached_exactness_verdict(self.single_probe_key(block_size))
        };
        if single == Some(false) {
            return Some(false);
        }
        let batched = if batch < 2 {
            Some(true)
        } else {
            cached_exactness_verdict(self.batched_probe_key(batch, block_size))
        };
        match (single, batched) {
            (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        }
    }

    /// The verdict-cache key of the batched probe: the B = 1 key with the
    /// window's row count in the layer count's upper half, so a B-row verdict
    /// never answers for another row count or for B = 1.
    pub(super) fn batched_probe_key(&self, batch: usize, block_size: usize) -> ProbeKey {
        ProbeKey {
            block_size: block_size as u32,
            hidden_size: self.hidden_size as u32,
            num_hidden_layers: (self.layers.len() as u32) | ((batch as u32) << 16),
        }
    }

    /// Record a passing verdict for every shape a window of up to `max_rows`
    /// rows at `ceiling` asks for, so a server test on a synthetic decoder
    /// does not depend on its kernels.
    #[cfg(test)]
    pub(crate) fn seed_window_verdicts(&self, max_rows: usize, ceiling: usize) {
        use crate::models::speculative_exactness::seed_decision_for_test;
        let mut widths = super::probed_verify_widths(ceiling);
        widths.extend(batched_verify_widths(ceiling));
        widths.push(1);
        for width in widths {
            seed_decision_for_test(self.single_probe_key(width), true);
            for rows in 2..=max_rows {
                seed_decision_for_test(self.batched_probe_key(rows, width), true);
            }
        }
    }

    /// Compare every row of a `batch`-row verify block, run on per-row caches
    /// as the window runs it, against that row's own single-token decode chain
    /// on plain caches. One draw per entry of `prompt_lengths`; each draw
    /// gives every row its own prompt and block, and row `r` a prompt `r`
    /// tokens longer than the entry, so the rows sit at different offsets.
    ///
    /// Used by: [`Self::dflash_batched_exactness_allows`] and the tests.
    pub fn probe_batched_block_chain_exactness_at(
        &self,
        batch: usize,
        block_size: usize,
        prompt_lengths: &[usize],
    ) -> BlockChainExactness {
        if block_size == 0 {
            return BlockChainExactness::NotRun("an empty block verifies nothing");
        }
        if batch < 2 {
            return BlockChainExactness::NotRun("a batched probe needs two rows");
        }
        self.arm_row_invariant_products();
        let vocab = self.vocab_size;
        if vocab < 2 {
            return BlockChainExactness::NotRun("degenerate vocabulary");
        }
        draws::run_draws(prompt_lengths, |draw, prompt_len| {
            self.probe_batched_draw(batch, block_size, vocab, draw, prompt_len)
        })
    }

    fn probe_batched_draw(
        &self,
        batch: usize,
        block_size: usize,
        vocab: usize,
        draw: usize,
        prompt_len: usize,
    ) -> BlockChainExactness {
        let tokens = |row: usize, n: usize, stride: usize, offset: usize| -> Vec<i32> {
            let salt = draw * 977 + row * 131 + 1;
            (0..n)
                .map(|i| ((i * stride + offset + salt) % vocab) as i32)
                .collect()
        };
        let prompts: Vec<Vec<i32>> = (0..batch)
            .map(|r| tokens(r, prompt_len + r, 7, 1))
            .collect();
        let chain_blocks: Vec<Vec<i32>> = (0..batch)
            .map(|r| tokens(r, block_size.max(PROBE_CHAIN_HORIZON), 13, 3))
            .collect();
        let blocks: Vec<Vec<i32>> = chain_blocks
            .iter()
            .map(|block| block[..block_size].to_vec())
            .collect();
        let position_bytes = |logits: &MlxArray, row: i32, index: i32| -> Vec<u8> {
            let shape = mlxcel_core::array_shape(logits);
            let cell =
                mlxcel_core::slice(logits, &[row, index, 0], &[row + 1, index + 1, shape[2]]);
            mlxcel_core::array_to_raw_bytes(&cell)
        };

        let chain_positions: Vec<Vec<u8>> = prompts
            .iter()
            .zip(blocks.iter().zip(&chain_blocks))
            .flat_map(|(prompt, (block, chain_block))| {
                self.probe_chain_positions(prompt, block, chain_block)
            })
            .collect();

        let mut held = self.take_probe_rows(&prompts, block_size);
        let flat: Vec<i32> = blocks.iter().flatten().copied().collect();
        let input = mlxcel_core::from_slice_i32(&flat, &[batch as i32, block_size as i32]);
        let out = {
            let mut rows: Vec<&mut [MuseCache]> =
                held.iter_mut().map(|(_, row)| row.as_mut_slice()).collect();
            self.forward_speculative_rows(&input, &mut rows, &[])
        };
        let logits = out.logits.as_ref().expect("probe logits");
        let block_positions: Vec<Vec<u8>> = (0..batch)
            .flat_map(|r| (0..block_size).map(move |i| (r, i)))
            .map(|(r, i)| position_bytes(logits, r as i32, i as i32))
            .collect();
        for (key, mut row) in held {
            self.rollback_speculative_cache(&mut row, -1, block_size as i32);
            self.probe_row_caches.0.borrow_mut().insert(key, row);
        }

        compare_block_against_chain(&block_positions, &chain_positions)
    }

    /// The probe caches holding each of `prompts`, prefilled now where no
    /// earlier shape left them, armed as a burst at the default ceiling arms
    /// its own.
    fn take_probe_rows(
        &self,
        prompts: &[Vec<i32>],
        block_size: usize,
    ) -> Vec<((ProbeChainKey, i32), Vec<MuseCache>)> {
        let buffer = speculative_buffer_size(block_size.max(PROBE_BUFFER_BLOCK));
        prompts
            .iter()
            .map(|prompt| {
                let key = ProbeChainKey::new(
                    prompt.clone(),
                    mlxcel_core::qmv_wide_enabled(),
                    self.row_invariant_products.get(),
                );
                let key = (key, buffer);
                let held = self.probe_row_caches.0.borrow_mut().remove(&key);
                let caches = held.unwrap_or_else(|| {
                    let mut caches = self.make_speculative_caches();
                    self.enable_speculative_buffers(&mut caches, buffer);
                    let input = mlxcel_core::from_slice_i32(prompt, &[1, prompt.len() as i32]);
                    let out = self.forward_speculative(&input, &mut caches, &[], false);
                    mlxcel_core::eval(&out.logits);
                    caches
                });
                (key, caches)
            })
            .collect()
    }

    /// One classic decode step of a window, `[rows, 1]` (issue #4260).
    ///
    /// The rows share the products of one forward, which is what makes a step
    /// of four rows cheaper than four steps. A `reproducible` step does so
    /// only where the gate measured the shared step at this row count (it is
    /// cached by the startup warm); otherwise it runs each row's own one-row
    /// step, exact by construction. A step that need not reproduce always
    /// shares.
    ///
    /// Used by: `RowSpeculativeTarget::classic_step_rows`.
    pub fn forward_classic_step_rows(
        &self,
        input_ids: &MlxArray,
        rows: &mut [&mut [MuseCache]],
        capture_layer_ids: &[usize],
        reproducible: bool,
    ) -> VerifyOutput {
        if let [row] = rows {
            return self.forward_classic_step(input_ids, row, capture_layer_ids, reproducible);
        }
        if !reproducible || self.dflash_batched_exactness_cached(rows.len(), 1) == Some(true) {
            return self.forward_speculative_rows(input_ids, rows, capture_layer_ids);
        }
        let steps: Vec<VerifyOutput> = rows
            .iter_mut()
            .enumerate()
            .map(|(r, row)| {
                let r = r as i32;
                let token = mlxcel_core::utils::slice_axis(input_ids, 0, r, r + 1);
                self.forward_classic_step(&token, row, capture_layer_ids, true)
            })
            .collect();
        let stack = |pick: &dyn Fn(&VerifyOutput) -> &MlxArray| {
            let parts: Vec<&MlxArray> = steps.iter().map(pick).collect();
            mlxcel_core::concatenate_many(&parts, 0)
        };
        VerifyOutput {
            logits: stack(&|step| &step.logits),
            hidden_states: (0..capture_layer_ids.len())
                .map(|slot| stack(&move |step| &step.hidden_states[slot]))
                .collect(),
        }
    }
}

/// Block width the probe's speculative buffers are sized for when the probed
/// one is narrower: the burst's default ceiling
/// (`--draft-block-size` unset), so one set of caches serves every width.
const PROBE_BUFFER_BLOCK: usize = 16;

impl RowSpeculativeTarget for MuseGlimmerTextWrapper {
    fn verify_forward_rows(
        &self,
        input: &MlxArray,
        rows: &mut [&mut [MuseCache]],
        capture_layer_ids: &[usize],
    ) -> VerifyOutput {
        self.model
            .forward_speculative_rows(input, rows, capture_layer_ids)
    }

    fn classic_step_rows(
        &self,
        input: &MlxArray,
        rows: &mut [&mut [MuseCache]],
        capture_layer_ids: &[usize],
        reproducible: bool,
    ) -> VerifyOutput {
        self.model
            .forward_classic_step_rows(input, rows, capture_layer_ids, reproducible)
    }
}

/// The server reaches the decoder's window gate through the wrapper.
///
/// Used by: `dflash_batched_width` on both Muse targets.
impl MuseGlimmerTextWrapper {
    #[cfg(test)]
    pub(crate) fn seed_window_verdicts(&self, max_rows: usize, ceiling: usize) {
        self.model.seed_window_verdicts(max_rows, ceiling);
    }

    pub fn dflash_batched_exactness_allows(&self, batch: usize, block_size: usize) -> bool {
        self.model
            .dflash_batched_exactness_allows(batch, block_size)
    }

    pub fn dflash_batched_exactness_cached(&self, batch: usize, block_size: usize) -> Option<bool> {
        self.model
            .dflash_batched_exactness_cached(batch, block_size)
    }
}

#[cfg(test)]
#[path = "muse_glimmer_batched_speculative_tests.rs"]
pub(super) mod tests;
