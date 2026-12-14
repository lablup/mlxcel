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

//! Batched decode KV write into the block pool (issue #3665).
//!
//! A decode step appends one token per sequence. The per-row path
//! ([`PagedBlockPool::write_prefill`] per sequence) slices each row out of the
//! batched `[B, Hkv, 1, D]` K and V and writes it with one in-place copy per
//! side, so a pooled layer costs `2 * B` launches. Here the host bookkeeping
//! (lengths, block acquisition, copy-on-write, window settling) stays per row,
//! exactly as `write_prefill` does it, and every row whose destination can be
//! written in place goes into one indexed write per side and slab.

use std::collections::BTreeMap;

use crate::ffi;
use crate::ffi::MlxArray;

use super::{PagedBlockPool, PagedSequenceState};

/// Independent of the CUDA launch bundle and the prefill opt-in.
pub(in crate::cache) fn hip_decode_scatter_enabled() -> bool {
    static ENABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(feature = "rocm")
        && *ENABLE.get_or_init(|| std::env::var("MLXCEL_ROCM_KV_SCATTER").as_deref() == Ok("1"))
        && super::super::kv_inplace_write_enabled()
        && ffi::default_device_is_gpu()
        && !crate::step_graph::structure_active()
}

/// What [`PagedBlockPool::write_decode_rows`] did with a step's rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeRowsWrite {
    /// Rows written through the batched in-place write.
    pub batched_rows: usize,
    /// Indexed write launches issued (one per side and slab touched).
    pub batched_launches: usize,
    /// Rows written one by one: a fresh or copied-on-write block, whose row a
    /// finished request may still be reading, or no in-place port.
    pub per_row: usize,
}

impl PagedBlockPool {
    /// Append one decode token per sequence on `layer_idx`.
    ///
    /// `k` and `v` are `[B, Hkv, 1, D]` with `B == states.len()`; row `b`
    /// belongs to `states[b]`. The result is what `B` calls of
    /// [`Self::write_prefill`] would leave in the pool and the states. A row
    /// takes the batched write only under the test the per-row in-place write
    /// applies ([`Self::write_block`]): its block is held by this sequence
    /// alone and already owned a pool row before the step, the in-place write
    /// is enabled, and a scatter port is enabled. The others are written
    /// first, one by one, and the batched write then lands on their result.
    ///
    /// Used by: `paged_batch_decode::paged_decode_rows` when
    /// [`crate::memory::batched_decode_launches`] holds.
    pub fn write_decode_rows(
        &mut self,
        states: &mut [&mut PagedSequenceState],
        layer_idx: usize,
        k: &MlxArray,
        v: &MlxArray,
    ) -> Result<DecodeRowsWrite, String> {
        self.validate_layer(layer_idx)?;
        let k_shape = ffi::array_shape(k);
        let v_shape = ffi::array_shape(v);
        let batch = states.len();
        let (n_kv_heads, head_dim) = match k_shape.as_slice() {
            [b, h, 1, d] if *b as usize == batch => (*h, *d),
            _ => {
                return Err(format!(
                    "PagedBlockPool::write_decode_rows: K must be [{batch}, n_kv_heads, 1, head_dim], got {k_shape:?}"
                ));
            }
        };
        if v_shape != k_shape {
            return Err(format!(
                "PagedBlockPool::write_decode_rows: K shape {k_shape:?} does not match V shape {v_shape:?}"
            ));
        }
        if ffi::array_dtype(v) != ffi::array_dtype(k) {
            return Err("PagedBlockPool::write_decode_rows: K and V dtypes differ".to_string());
        }
        // An FP8 pool encodes the step's rows once, so the batched in-place
        // write below moves E4M3 bytes into the byte slabs (issue #3666).
        let (k_float, v_float) = (k, v);
        let (k_enc, v_enc) = self.encode_kv_pair(layer_idx, k, v)?;
        // At unit scale the batched write encodes the float rows itself, so
        // the conversion above only runs (lazily) for rows the per-row write
        // takes. A scaled pool keeps the separate encode.
        let encode_in_scatter = k_enc.is_some() && v_enc.is_some() && kv_scatter_encodes_fp8() && {
            let scale = self.kv_scale(layer_idx);
            scale.k == 1.0 && scale.v == 1.0
        };
        let k: &MlxArray = k_enc.as_deref().unwrap_or(k);
        let v: &MlxArray = v_enc.as_deref().unwrap_or(v);
        let dtype = ffi::array_dtype(k);

        let block_size = self.layout.block_size;
        let inplace = !self.is_turbo_mode()
            && super::super::kv_inplace_write_enabled()
            && ffi::inplace_scatter_rows_available();

        let hip = hip_decode_scatter_enabled()
            && self.kv_dtype() == super::PagedKvDtype::Native
            && !self.is_turbo_mode()
            && matches!(dtype, crate::dtype::FLOAT16 | crate::dtype::BFLOAT16)
            && n_kv_heads > 0
            && head_dim > 0;
        // Reject an unretained fork or a stale tail before even the first
        // window moves. A properly retained fork follows normal COW below.
        if hip && !self.hip_prefill_span_valid(states, layer_idx, 1) {
            return Err("write_decode_rows: invalid HIP decode block table or span".into());
        }
        let mut summary = DecodeRowsWrite::default();
        // slab -> (source row, destination token row within the slab)
        let mut batched: BTreeMap<usize, Vec<i32>> = BTreeMap::new();
        for (b, state) in states.iter_mut().enumerate() {
            if let Some(layer) = state.layers.get_mut(layer_idx)
                && layer.window.is_some()
            {
                self.settle_window_before_append(layer)?;
            }
            let first_abs = state
                .layer(layer_idx)
                .ok_or_else(|| {
                    format!("PagedBlockPool::write_decode_rows: layer {layer_idx} out of range")
                })?
                .len;
            self.append_tokens(state, layer_idx, 1)?;
            let block_index = first_abs / block_size;
            self.presize_for_span(
                state,
                layer_idx,
                block_index,
                block_index,
                n_kv_heads,
                head_dim,
                dtype,
            )?;
            let slot_start = first_abs - block_index * block_size;

            let layer = &mut state.layers[layer_idx];
            let slot = block_index.checked_sub(layer.block_base).ok_or_else(|| {
                format!(
                    "PagedBlockPool::write_decode_rows: block {block_index} on layer {layer_idx} is before the live table"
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

            let geometry_matches = self.pool_meta[layer_idx].is_some_and(|meta| {
                meta.n_kv_heads == n_kv_heads && meta.head_dim == head_dim && meta.dtype == dtype
            });
            let exclusive = self
                .blocks
                .get(&target_id)
                .is_some_and(|block| block.refcount == 1);
            // A decode-graph step (issue #3668) runs synchronously, so no
            // earlier step still reads a fresh or recycled row: the block
            // gets its row now and takes the batched write, which keeps the
            // step's structure the same when a row crosses a page boundary.
            if crate::step_graph::structure_active()
                && inplace
                && exclusive
                && geometry_matches
                && !self.block_rows[layer_idx].contains_key(&target_id)
            {
                self.assign_row(target_id, layer_idx)?;
            }
            let owned_row = self.block_rows[layer_idx].get(&target_id).copied();
            match owned_row {
                Some(row)
                    if (inplace || (hip && target_id == block_id))
                        && exclusive
                        && geometry_matches =>
                {
                    let (slab, row_in_slab) = self.slab_coords(layer_idx, row);
                    let token_row = row_in_slab * block_size as i32 + slot_start as i32;
                    batched
                        .entry(slab)
                        .or_default()
                        .extend([b as i32, token_row]);
                    summary.batched_rows += 1;
                }
                _ => {
                    let starts = [b as i32, 0, 0, 0];
                    let stops = [b as i32 + 1, n_kv_heads, 1, head_dim];
                    let k_row = ffi::slice(k, &starts, &stops);
                    let v_row = ffi::slice(v, &starts, &stops);
                    self.write_block(target_id, layer_idx, slot_start, &k_row, &v_row)?;
                    summary.per_row += 1;
                }
            }
        }

        if !batched.is_empty() {
            // `[B, 1, Hkv, D]`: one token row of `Hkv * D` elements per
            // sequence, the slab's own row layout. Swapping a size-1 axis
            // leaves the memory order of the `[B, 1, Hkv, D]` projection.
            let (k_src, v_src) = if encode_in_scatter {
                (k_float, v_float)
            } else {
                (k, v)
            };
            let k_rows = ffi::transpose_axes(k_src, &[0, 2, 1, 3]);
            let v_rows = ffi::transpose_axes(v_src, &[0, 2, 1, 3]);
            for (slab, pairs) in batched {
                let n = (pairs.len() / 2) as i32;
                if hip {
                    let first = pairs[0];
                    let consecutive = pairs
                        .chunks_exact(2)
                        .enumerate()
                        .all(|(i, pair)| pair[0] == first + i as i32);
                    let indices = ffi::from_slice_i32(&pairs, &[n, 2]);
                    let plan = super::prefill_rows::HipRows::new(&indices, first, n, consecutive);
                    // Keep the old slabs as graph inputs, including across
                    // cancellation and row reuse. ROCm Scatter calls copy_gpu
                    // on its stream. Only MLX can donate at eval time, when
                    // both descriptor and owned storage are unique. An old
                    // attention read or view therefore orders before mutation
                    // on that stream or forces a copy. No host fence needed.
                    let write = |dst: &MlxArray, src: &MlxArray| {
                        plan.write(
                            dst,
                            &ffi::reshape(src, &[batch as i32, n_kv_heads, head_dim]),
                        )
                    };
                    let k_out = write(&self.pool_k[layer_idx][slab], &k_rows);
                    let v_out = write(&self.pool_v[layer_idx][slab], &v_rows);
                    self.pool_k[layer_idx][slab] = k_out;
                    self.pool_v[layer_idx][slab] = v_out;
                    summary.batched_launches += 2;
                    continue;
                }
                // A view of the persistent step-input buffer inside a CUDA
                // decode step (issue #3667), a host-built array otherwise.
                let pairs = crate::step_inputs::stage_i32(&pairs, &[n, 2]);
                let old_k =
                    std::mem::replace(&mut self.pool_k[layer_idx][slab], cxx::UniquePtr::null());
                let old_v =
                    std::mem::replace(&mut self.pool_v[layer_idx][slab], cxx::UniquePtr::null());
                // A float source from the head norm and RoPE launch is
                // normalized, rotated and encoded by the write itself.
                let mut new_k = cxx::UniquePtr::null();
                let mut new_v = cxx::UniquePtr::null();
                ffi::inplace_scatter_rows_pair(
                    &old_k, &old_v, &k_rows, &v_rows, &pairs, &mut new_k, &mut new_v,
                );
                self.pool_k[layer_idx][slab] = new_k;
                self.pool_v[layer_idx][slab] = new_v;
                summary.batched_launches += 2;
            }
        }
        Ok(summary)
    }
}

#[cfg(test)]
#[path = "paged_batch_write_tests.rs"]
mod tests;

/// Whether `MLXCEL_KV_SCATTER_FP8_ENCODE` leaves the in-scatter FP8 encode on
/// (read once): anything but `0`, `false`, `off` or `no` keeps it on.
fn kv_scatter_encodes_fp8() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("MLXCEL_KV_SCATTER_FP8_ENCODE")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}
