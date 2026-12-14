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

//! Batched prefill KV write into the block pool for a cohort of rows.
//!
//! A cohort prefill (`[B, Hkv, L, D]` K and V, one row per sequence) used to
//! write each row through [`PagedBlockPool::write_prefill`]: per row, layer
//! and side a slice, a transpose, an FP8 encode, two reshapes and a
//! `slice_update`. On Gemma 4 31B with eight 525-token rows that is about
//! 8000 lazy ops per wave, evaluated after the logits, and their host cost
//! held every row's first token back by about 50 ms on a B200 (Gemma 4
//! sm_100 report, Step 82). Here the host bookkeeping stays per row, exactly
//! as `write_prefill` does it, and the data moves in one functional
//! scatter per side and slab. CUDA can encode FP8 at unit scale. HIP uses
//! MLX's functional Scatter primitive and only accepts native 16-bit KV.

use std::collections::BTreeMap;

use crate::ffi;
use crate::ffi::MlxArray;

use super::{PagedBlockPool, PagedKvDtype, PagedSequenceState};

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrefillScatter {
    Cuda,
    Hip,
}

// Functional scatter has a wider safety envelope than decode's in-place
// writes. Never gate this on inplace_scatter_rows_available on ROCm.
fn prefill_scatter() -> Option<PrefillScatter> {
    static SETTING: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let setting = SETTING.get_or_init(|| std::env::var("MLXCEL_PAGED_PREFILL_ROWS").ok());
    if cfg!(feature = "rocm") {
        return (setting.as_deref() == Some("1") && ffi::default_device_is_gpu())
            .then_some(PrefillScatter::Hip);
    }
    (setting.as_deref() != Some("0") && ffi::inplace_scatter_rows_available())
        .then_some(PrefillScatter::Cuda)
}

// Inputs are staged once per slab for both sides. When a slab receives a
// contiguous interval of source tokens (including every single-slab cohort),
// narrowing the source is a view. Only interleaved slabs need a gather.
pub(super) struct HipRows {
    destinations: cxx::UniquePtr<MlxArray>,
    sources: Option<cxx::UniquePtr<MlxArray>>,
    first: i32,
    count: i32,
}

impl HipRows {
    pub(super) fn new(pairs: &MlxArray, first: i32, count: i32, consecutive: bool) -> Self {
        let column = |i| ffi::reshape(&ffi::slice(pairs, &[0, i], &[count, i + 1]), &[count]);
        Self {
            destinations: column(1),
            sources: (!consecutive).then(|| column(0)),
            first,
            count,
        }
    }

    pub(super) fn write(&self, slab: &MlxArray, rows: &MlxArray) -> cxx::UniquePtr<MlxArray> {
        let shape = ffi::array_shape(slab);
        let (h, d) = (shape[2], shape[3]);
        let src = match &self.sources {
            Some(indices) => ffi::take(rows, indices, 0),
            None => ffi::slice(rows, &[self.first, 0, 0], &[self.first + self.count, h, d]),
        };
        // Scatter::eval_gpu in the ROCm overlay's indexing.hip preserves
        // untouched rows and tracks input lifetimes in the stream encoder.
        let flat = ffi::reshape(slab, &[shape[0] * shape[1], h, d]);
        let updates = ffi::reshape(&src, &[self.count, 1, h, d]);
        ffi::reshape(
            &ffi::scatter(&flat, &self.destinations, &updates, 0),
            &shape,
        )
    }
}

impl PagedBlockPool {
    /// Append row `b` of `k` / `v` (`[B, Hkv, L, D]`, `B == states.len()`)
    /// to `states[b]` on `layer_idx`, leaving the pool and the states as `B`
    /// calls of [`Self::write_prefill`] would.
    ///
    /// Returns `Ok(false)`, having changed nothing, when the batched write
    /// does not apply: no scatter port in this build, a Turbo pool, a
    /// decode-graph step, or a layer whose pool geometry differs from `k`.
    /// The caller then writes row by row.
    ///
    /// Used by: `KVCache::update_and_fetch_paged_rows` (cohort prefill through
    /// `LayerState::update_and_fetch_rows`).
    pub fn write_prefill_rows(
        &mut self,
        states: &mut [&mut PagedSequenceState],
        layer_idx: usize,
        k: &MlxArray,
        v: &MlxArray,
    ) -> Result<bool, String> {
        let Some(port) = prefill_scatter() else {
            return Ok(false);
        };
        if self.is_turbo_mode() || crate::step_graph::structure_active() {
            return Ok(false);
        }
        self.validate_layer(layer_idx)?;
        let k_shape = ffi::array_shape(k);
        let (batch, n_kv_heads, n_new, head_dim) = match k_shape.as_slice() {
            [b, h, l, d] if *b as usize == states.len() => (*b, *h, *l, *d),
            _ => return Ok(false),
        };
        if ffi::array_shape(v) != k_shape || ffi::array_dtype(v) != ffi::array_dtype(k) {
            return Ok(false);
        }
        if n_new <= 0 {
            return Ok(true);
        }
        if port == PrefillScatter::Hip
            && (self.kv_dtype() != PagedKvDtype::Native
                || !matches!(
                    ffi::array_dtype(k),
                    crate::dtype::FLOAT16 | crate::dtype::BFLOAT16
                )
                || batch <= 0
                || n_kv_heads <= 0
                || head_dim <= 0
                || batch.checked_mul(n_new).is_none()
                || !self.hip_prefill_span_valid(states, layer_idx, n_new as usize))
        {
            return Ok(false);
        }
        let (k_float, v_float) = (k, v);
        let (k_enc, v_enc) = self.encode_kv_pair(layer_idx, k, v)?;
        let encode_in_scatter = k_enc.is_some() && v_enc.is_some() && {
            let scale = self.kv_scale(layer_idx);
            scale.k == 1.0 && scale.v == 1.0
        };
        let k: &MlxArray = k_enc.as_deref().unwrap_or(k);
        let v: &MlxArray = v_enc.as_deref().unwrap_or(v);
        let dtype = ffi::array_dtype(k);
        if self.pool_meta[layer_idx].is_some_and(|meta| {
            meta.n_kv_heads != n_kv_heads || meta.head_dim != head_dim || meta.dtype != dtype
        }) {
            return Ok(false);
        }

        let block_size = self.layout.block_size as i32;
        // slab -> (source token row, destination token row) pairs
        let mut by_slab: BTreeMap<usize, Vec<i32>> = BTreeMap::new();
        for (b, state) in states.iter_mut().enumerate() {
            if let Some(layer) = state.layers.get_mut(layer_idx)
                && layer.window.is_some()
            {
                self.settle_window_before_append(layer)?;
            }
            let first_abs = state
                .layer(layer_idx)
                .ok_or_else(|| {
                    format!("PagedBlockPool::write_prefill_rows: layer {layer_idx} out of range")
                })?
                .len as i32;
            let last_abs = first_abs + n_new;
            self.append_tokens(state, layer_idx, n_new as usize)?;
            let first_block = (first_abs / block_size) as usize;
            let last_block = ((last_abs - 1) / block_size) as usize;
            self.presize_for_span(
                state,
                layer_idx,
                first_block,
                last_block,
                n_kv_heads,
                head_dim,
                dtype,
            )?;
            // Smallest free row first, so recycled rows stay ascending
            // (`write_prefill_runs`).
            let free = &mut self.free_rows[layer_idx];
            if !free.is_sorted_by(|a, b| a >= b) {
                free.sort_unstable_by(|a, b| b.cmp(a));
            }
            let src_base = b as i32 * n_new;
            for block_index in first_block..=last_block {
                let block_start_abs = block_index as i32 * block_size;
                let abs_begin = first_abs.max(block_start_abs);
                let abs_end = last_abs.min(block_start_abs + block_size);
                if abs_end <= abs_begin {
                    continue;
                }
                let layer = &mut state.layers[layer_idx];
                let slot = block_index.checked_sub(layer.block_base).ok_or_else(|| {
                    format!(
                        "PagedBlockPool::write_prefill_rows: block {block_index} on layer {layer_idx} is before the live table"
                    )
                })?;
                let block_id = layer.block_ids[slot];
                let target_id = if self.refcount(block_id) > 1 {
                    let fresh = self.copy_on_write_block(layer_idx, block_id)?;
                    state.layers[layer_idx].block_ids[slot] = fresh;
                    fresh
                } else {
                    block_id
                };
                let row = self.assign_row(target_id, layer_idx)?;
                let (slab, row_in_slab) = self.slab_coords(layer_idx, row);
                let dst = row_in_slab * block_size + (abs_begin - block_start_abs);
                let src = src_base + (abs_begin - first_abs);
                let pairs = by_slab.entry(slab).or_default();
                for t in 0..abs_end - abs_begin {
                    pairs.extend([src + t, dst + t]);
                }
            }
        }

        // `[B * L, Hkv, D]`: one token row per prefill token, the slab's own
        // row layout.
        let rows_of = |a: &MlxArray| {
            ffi::reshape(
                &ffi::transpose_axes(a, &[0, 2, 1, 3]),
                &[batch * n_new, n_kv_heads, head_dim],
            )
        };
        let (k_src, v_src) = if encode_in_scatter {
            (k_float, v_float)
        } else {
            (k, v)
        };
        let (k_rows, v_rows) = (rows_of(k_src), rows_of(v_src));
        for (slab, pairs) in by_slab {
            let n = (pairs.len() / 2) as i32;
            let first = pairs[0];
            let consecutive = port == PrefillScatter::Hip
                && pairs
                    .chunks_exact(2)
                    .enumerate()
                    .all(|(i, pair)| pair[0] == first + i as i32);
            let pairs = ffi::array_handle_clone(self.staged_prefill_pairs(pairs, n));
            let hip =
                (port == PrefillScatter::Hip).then(|| HipRows::new(&pairs, first, n, consecutive));
            if hip.is_some() {
                // MLX evaluates lazily. Compare these logical byte counts
                // with profiler copy events to account for slab donation.
                tracing::trace!(
                    layer_idx,
                    slab,
                    rows = n,
                    gather = !consecutive,
                    kv_update_bytes = 4_u64 * n as u64 * n_kv_heads as u64 * head_dim as u64,
                    kv_slab_bytes = 2 * ffi::array_nbytes(&self.pool_k[layer_idx][slab]),
                    "staged HIP cohort scatter"
                );
            }
            for (pool, rows) in [(&mut self.pool_k, &k_rows), (&mut self.pool_v, &v_rows)] {
                let old = std::mem::replace(&mut pool[layer_idx][slab], cxx::UniquePtr::null());
                pool[layer_idx][slab] = match &hip {
                    Some(plan) => plan.write(&old, rows),
                    None => ffi::scatter_rows(&old, rows, &pairs),
                };
            }
        }
        Ok(true)
    }

    // The allocator assigns distinct rows to fresh blocks. The only
    // pre-existing destination is a partial tail. Multiple owners of a tail
    // require enough live references for copy_on_write_block to split them.
    // Check all rows before settling any windows or acquiring any blocks.
    pub(super) fn hip_prefill_span_valid(
        &self,
        states: &[&mut PagedSequenceState],
        layer_idx: usize,
        n: usize,
    ) -> bool {
        let block = self.layout.block_size;
        let max = i32::MAX as usize;
        if self.layer_slab_blocks(layer_idx) > max / block {
            return false;
        }
        let mut tails = std::collections::HashMap::new();
        for state in states {
            let Some(layer) = state.layer(layer_idx) else {
                return false;
            };
            if state.block_size != block
                || layer
                    .len
                    .checked_add(n)
                    .is_none_or(|end| end > max - (block - 1))
                || layer.block_base.checked_add(layer.block_ids.len())
                    != Some(layer.len.div_ceil(block))
            {
                return false;
            }
            if !layer.len.is_multiple_of(block) {
                let Some(&tail) = layer.block_ids.last() else {
                    return false;
                };
                let Some(record) = self.blocks.get(&tail) else {
                    return false;
                };
                let owners = tails.entry(tail).or_insert(0_u32);
                *owners += 1;
                if record.layer_idx != layer_idx || *owners > record.refcount {
                    return false;
                }
            }
        }
        true
    }

    /// The device array for `pairs` (`[n, 2]` int32), reused when an earlier
    /// layer of this cohort wrote the same rows. Every layer of a kind assigns
    /// its rows the same way, so a cohort uploads a handful of arrays instead
    /// of one per layer and slab. Each upload is a fresh unified allocation
    /// that the host faults in page by page, and one per layer and slab cost
    /// 30 to 120 ms of host time per eight-row cohort on Gemma 4 31B (Gemma 4
    /// sm_100 report, Step 83).
    fn staged_prefill_pairs(&mut self, pairs: Vec<i32>, n: i32) -> &MlxArray {
        const KEEP: usize = 4;
        let idx = match self
            .prefill_pairs_cache
            .iter()
            .position(|(p, _)| *p == pairs)
        {
            Some(i) => i,
            None => {
                if self.prefill_pairs_cache.len() == KEEP {
                    self.prefill_pairs_cache.remove(0);
                }
                let arr = ffi::from_slice_i32(&pairs, &[n, 2]);
                self.prefill_pairs_cache.push((pairs, arr));
                self.prefill_pairs_cache.len() - 1
            }
        };
        &self.prefill_pairs_cache[idx].1
    }
}

#[cfg(test)]
#[path = "paged_prefill_rows_tests.rs"]
mod tests;
