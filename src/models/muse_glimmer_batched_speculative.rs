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

//! Muse Glimmer as a batched (B > 1) DFlash target (issue #4132).
//!
//! The B = 1 target hooks live in `muse_glimmer_speculative.rs`; this module
//! adds what a window of B equal-length text-only requests needs on top:
//!
//! - **Per-row prefill, stacked caches.** Each row is prefilled alone through
//!   the same `[1, L]` speculative forward the B = 1 burst runs, on caches
//!   armed the same way, and the B per-row cache vectors are then stacked
//!   along the batch axis ([`stack_row_caches`]). Every row therefore starts
//!   its round loop from exactly the state its own B = 1 burst would, and the
//!   batched prefill's kernel choice never enters the exactness argument.
//!   Only the last logits row and the tapped hidden rows are kept per row.
//! - **Uniform rollback.** The batched round loop commits one accept count
//!   per round for every row (the uniform clamp, issue #2353), so the rewind
//!   is the B = 1 trim applied to the stacked caches
//!   ([`MuseGlimmerTextModel::rollback_speculative_cache_uniform`]). The
//!   sliding caches' rotating buffers keep one write index for the whole
//!   batch, which is why a ragged (per-row) accept is not offered here.
//! - **Per-row exactness.** A B-row verify block is a `B * width`-row product,
//!   and MLX picks the quantized-matmul kernel from that row count, so the
//!   B = 1 probe says nothing about it. The batched gate
//!   ([`MuseGlimmerTextModel::dflash_batched_exactness_allows`]) requires the
//!   B = 1 gate at the width and then compares every row of a B-row block
//!   against that row's own single-token decode chain, byte for byte.
//! - **Width.** The window verifies at the widest width from the
//!   assistant's declared depth (four rows) down to 2 whose gates pass,
//!   rather than at the B = 1 ceiling ([`batched_verify_widths`]): the
//!   batched loop has no adaptive width, and a `B * 16`-row block crosses the
//!   quantized kernels' batch limit.

use std::sync::OnceLock;

use mlxcel_core::cache::KVCacheMode;
use mlxcel_core::drafter::dflash::muse::MUSE_ASSISTANT_INITIAL_BLOCK_SIZE;
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

use super::speculative::{VerifyOutput, speculative_buffer_size};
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

/// The verify widths a batched Muse Glimmer window may run at for a
/// requested ceiling, widest first: `MLXCEL_DFLASH_GLIMMER_BATCH_WIDTH` alone
/// when set to a width of at least 2, otherwise every width from the
/// assistant's declared depth down to 2, never above the ceiling. The burst
/// runs at the widest one whose exactness gates pass: on an M3 Ultra the
/// four-row block already differs from the decode chain at one row (the
/// attention step, not the projections), while the two-row block is exact
/// at two and four rows once `qmv_wide` is off, which the gate's retry
/// arranges.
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
/// Used by: [`MuseGlimmerTextModel::prefill_rows_for_batched_burst`].
pub(crate) fn owned_copy(array: &MlxArray) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(array);
    let dtype = mlxcel_core::array_dtype(array);
    mlxcel_core::from_bytes(&mlxcel_core::array_to_raw_bytes(array), &shape, dtype)
}

/// Stack B per-row cache vectors (equal length, equal history) into one
/// batched vector along the batch axis.
///
/// Every row must hold the same variant, offset and rotating write state
/// layer by layer, which equal-length rows prefilled the same way do. A
/// full layer may store FP16 or Q4 (`KVCache::stack_batch_rows`); a sliding
/// ring must be FP16. The stacked arrays are new, so no row cache's
/// in-place write marker can match them.
///
/// Used by: [`MuseGlimmerTextModel::prefill_rows_for_batched_burst`].
pub(crate) fn stack_row_caches(rows: Vec<Vec<MuseCache>>) -> Result<Vec<MuseCache>, String> {
    let Some(layers) = rows.first().map(Vec::len) else {
        return Err("no rows to stack".to_string());
    };
    if rows.iter().any(|row| row.len() != layers) {
        return Err("rows hold different layer counts".to_string());
    }
    let mut per_layer: Vec<Vec<MuseCache>> = (0..layers).map(|_| Vec::new()).collect();
    for row in rows {
        for (layer, cache) in row.into_iter().enumerate() {
            per_layer[layer].push(cache);
        }
    }
    per_layer
        .into_iter()
        .enumerate()
        .map(|(layer, caches)| stack_layer(caches).map_err(|e| format!("layer {layer}: {e}")))
        .collect()
}

fn concat_rows(arrays: &[Option<&MlxArray>]) -> Result<UniquePtr<MlxArray>, String> {
    let refs: Option<Vec<&MlxArray>> = arrays.iter().copied().collect();
    let refs = refs.ok_or("a row cache holds no keys or values")?;
    let shape = mlxcel_core::array_shape(refs[0]);
    if refs.iter().any(|a| mlxcel_core::array_shape(a) != shape) {
        return Err("row caches differ in shape".to_string());
    }
    Ok(mlxcel_core::concatenate_many(&refs, 0))
}

fn stack_layer(mut caches: Vec<MuseCache>) -> Result<MuseCache, String> {
    let offsets: Vec<i32> = caches.iter().map(MuseCache::offset).collect();
    if offsets.windows(2).any(|w| w[0] != w[1]) {
        return Err(format!("rows sit at different offsets {offsets:?}"));
    }
    match caches.first() {
        Some(MuseCache::Standard(_)) => {
            let rows = caches
                .into_iter()
                .map(|cache| match cache {
                    MuseCache::Standard(c) => Ok(c),
                    MuseCache::Rotating(_) => Err("rows mix full and sliding caches".to_string()),
                })
                .collect::<Result<Vec<_>, _>>()?;
            // FP16 or the Q4 global layers (issue #4134), sidecars included.
            KVCache::stack_batch_rows(rows).map(MuseCache::Standard)
        }
        Some(MuseCache::Rotating(head)) => {
            let state = head.snapshot_state();
            let mut keys = Vec::with_capacity(caches.len());
            let mut values = Vec::with_capacity(caches.len());
            for cache in &caches {
                let MuseCache::Rotating(c) = cache else {
                    return Err("rows mix full and sliding caches".to_string());
                };
                if c.mode != KVCacheMode::Fp16 {
                    return Err(format!("{:?} storage cannot be stacked", c.mode));
                }
                if c.snapshot_state() != state {
                    return Err("rows differ in rotating write state".to_string());
                }
                keys.push(c.keys.as_deref());
                values.push(c.values.as_deref());
            }
            let (k, v) = (concat_rows(&keys)?, concat_rows(&values)?);
            let MuseCache::Rotating(mut first) = caches.swap_remove(0) else {
                unreachable!("checked above");
            };
            first.keys = Some(k);
            first.values = Some(v);
            Ok(MuseCache::Rotating(first))
        }
        None => Err("no caches".to_string()),
    }
}

impl MuseGlimmerTextModel {
    /// Prefill each prompt alone on armed speculative caches, exactly as the
    /// B = 1 burst does, and return the stacked caches plus a verify output
    /// holding each row's LAST logits row (`[B, 1, vocab]`) and its tapped
    /// hidden rows (`[B, L, hidden]` per captured layer).
    ///
    /// Used by: `DFlashTargetModel::prefill_rows_batched` on the Muse targets.
    pub fn prefill_rows_for_batched_burst(
        &self,
        prompts: &[Vec<i32>],
        capture_layer_ids: &[usize],
        block_size: usize,
    ) -> Result<(Vec<MuseCache>, VerifyOutput), String> {
        let len = prompts.first().map_or(0, Vec::len);
        if len == 0 || prompts.iter().any(|p| p.len() != len) {
            return Err("batched prefill needs non-empty prompts of one length".to_string());
        }
        let buffer = speculative_buffer_size(block_size);
        let mut row_caches = Vec::with_capacity(prompts.len());
        let mut last_logits = Vec::with_capacity(prompts.len());
        let mut hidden: Vec<Vec<UniquePtr<MlxArray>>> =
            (0..capture_layer_ids.len()).map(|_| Vec::new()).collect();
        for prompt in prompts {
            let mut caches = self.make_speculative_caches();
            self.enable_speculative_buffers(&mut caches, buffer);
            let input = mlxcel_core::from_slice_i32(prompt, &[1, len as i32]);
            let out = self.forward_speculative(&input, &mut caches, capture_layer_ids, false);
            let logits = out.logits.as_ref().ok_or("prefill returned no logits")?;
            let shape = mlxcel_core::array_shape(logits);
            let last = mlxcel_core::slice(
                logits,
                &[0, shape[1] - 1, 0],
                &[shape[0], shape[1], shape[2]],
            );
            // Materialize the row before the next one so only its last logits
            // row, its hidden taps and its caches outlive this iteration.
            let mut pending: Vec<*const MlxArray> = vec![&*last as *const MlxArray];
            pending.extend(
                out.hidden_states
                    .iter()
                    .filter_map(|h| h.as_ref())
                    .map(|h| h as *const MlxArray),
            );
            // SAFETY: every pointer refers to an array owned by `last` or
            // `out`, both alive and unmutated for the duration of the call.
            unsafe { mlxcel_core::eval_all(&pending) };
            // `last` is a view: it pins the whole `[1, L, vocab]` buffer it
            // was cut from, so B rows would hold B full logits slabs at once.
            // An owned copy lets each slab go with `out` below.
            last_logits.push(owned_copy(&last));
            for (slot, slab) in out.hidden_states.into_iter().enumerate() {
                hidden[slot].push(slab);
            }
            row_caches.push(caches);
        }
        let stack = |rows: &[UniquePtr<MlxArray>]| {
            let refs: Vec<&MlxArray> = rows.iter().filter_map(|r| r.as_ref()).collect();
            mlxcel_core::concatenate_many(&refs, 0)
        };
        let caches = stack_row_caches(row_caches)?;
        Ok((
            caches,
            VerifyOutput {
                logits: stack(&last_logits),
                hidden_states: hidden.iter().map(|rows| stack(rows)).collect(),
            },
        ))
    }

    /// Rewind the stacked caches after a batched round whose accept count is
    /// the same in every row (the uniform clamp guarantees it). A ragged
    /// slice cannot be represented by one rotating write index per layer, so
    /// it fails loudly rather than leave some row's window holding rejected
    /// rows.
    ///
    /// Used by: `SpeculativeTarget::rollback_partial_batched` on the Muse
    /// targets.
    pub fn rollback_speculative_cache_uniform(
        &self,
        caches: &mut [MuseCache],
        accepted: &[i32],
        block_size: i32,
    ) {
        let Some(&first) = accepted.first() else {
            return;
        };
        assert!(
            accepted.iter().all(|&a| a == first),
            "Muse Glimmer batched rollback needs one accept count for every row, got \
             {accepted:?}; the batched round loop's uniform clamp must run first"
        );
        self.rollback_speculative_cache(caches, first, block_size);
    }

    /// Whether a window of `batch` rows may verify `block_size`-row blocks:
    /// the B = 1 gate at that width (block versus chain, long draw included)
    /// and the batched probe, both memoized per process. `batch < 2` is the
    /// B = 1 gate alone.
    ///
    /// Used by: `DFlashTargetModel::batched_exactness_allows` on the Muse
    /// targets.
    pub fn dflash_batched_exactness_allows(&self, batch: usize, block_size: usize) -> bool {
        if !self.dflash_exactness_allows(block_size) {
            return false;
        }
        if batch < 2 {
            return true;
        }
        mtp_exactness_gate(self.batched_probe_key(batch, block_size), || {
            // The same draw plan as the B = 1 probe, the past-window draw
            // included: the attention step, where the widths differ, reads
            // the stacked rotating caches differently once they wrap.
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
    /// Used by: `batched_exact_width_for` at request time.
    pub fn dflash_batched_exactness_cached(&self, batch: usize, block_size: usize) -> Option<bool> {
        let single = cached_exactness_verdict(self.single_probe_key(block_size));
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

    /// Compare every row of a `batch`-row verify block, run on per-row
    /// prefilled and stacked caches as the batched burst runs it, against
    /// that row's own single-token decode chain on plain caches. One draw per
    /// entry of `prompt_lengths`; each draw gives every row its own prompt
    /// and block.
    ///
    /// Used by: [`Self::dflash_batched_exactness_allows`] and the tests.
    pub fn probe_batched_block_chain_exactness_at(
        &self,
        batch: usize,
        block_size: usize,
        prompt_lengths: &[usize],
    ) -> BlockChainExactness {
        if block_size < 2 {
            return BlockChainExactness::NotRun("block width below 2 drafts nothing");
        }
        if batch < 2 {
            return BlockChainExactness::NotRun("a batched probe needs two rows");
        }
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
        let prompts: Vec<Vec<i32>> = (0..batch).map(|r| tokens(r, prompt_len, 7, 1)).collect();
        let blocks: Vec<Vec<i32>> = (0..batch).map(|r| tokens(r, block_size, 13, 3)).collect();
        let position_bytes = |logits: &MlxArray, row: i32, index: i32| -> Vec<u8> {
            let shape = mlxcel_core::array_shape(logits);
            let cell =
                mlxcel_core::slice(logits, &[row, index, 0], &[row + 1, index + 1, shape[2]]);
            mlxcel_core::array_to_raw_bytes(&cell)
        };

        let mut chain_positions = Vec::with_capacity(batch * block_size);
        for (prompt, block) in prompts.iter().zip(&blocks) {
            let mut caches = self.make_muse_caches();
            let input = mlxcel_core::from_slice_i32(prompt, &[1, prompt.len() as i32]);
            let _ = self.forward_speculative(&input, &mut caches, &[], false);
            for token in block {
                let step = mlxcel_core::from_slice_i32(&[*token], &[1, 1]);
                let out = self.forward_speculative(&step, &mut caches, &[], false);
                let logits = out.logits.as_ref().expect("probe logits");
                chain_positions.push(position_bytes(logits, 0, 0));
            }
        }

        let (mut caches, _) = match self.prefill_rows_for_batched_burst(&prompts, &[], block_size) {
            Ok(prefilled) => prefilled,
            Err(_) => return BlockChainExactness::NotRun("row caches could not be stacked"),
        };
        let flat: Vec<i32> = blocks.iter().flatten().copied().collect();
        let input = mlxcel_core::from_slice_i32(&flat, &[batch as i32, block_size as i32]);
        let out = self.forward_speculative(&input, &mut caches, &[], true);
        let logits = out.logits.as_ref().expect("probe logits");
        let block_positions: Vec<Vec<u8>> = (0..batch)
            .flat_map(|r| (0..block_size).map(move |i| (r, i)))
            .map(|(r, i)| position_bytes(logits, r as i32, i as i32))
            .collect();

        compare_block_against_chain(&block_positions, &chain_positions)
    }
}

/// The server-side burst reaches the decoder through the wrapper.
///
/// Used by: `DFlashTargetModel` and `SpeculativeTarget` on
/// `MuseGlimmerTextWrapper` and `MuseGlimmerVlmModel`.
impl MuseGlimmerTextWrapper {
    pub fn prefill_rows_for_batched_burst(
        &self,
        prompts: &[Vec<i32>],
        capture_layer_ids: &[usize],
        block_size: usize,
    ) -> Result<(Vec<MuseCache>, VerifyOutput), String> {
        self.model
            .prefill_rows_for_batched_burst(prompts, capture_layer_ids, block_size)
    }

    pub fn rollback_speculative_cache_uniform(
        &self,
        caches: &mut [MuseCache],
        accepted: &[i32],
        block_size: i32,
    ) {
        self.model
            .rollback_speculative_cache_uniform(caches, accepted, block_size);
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
mod tests;
