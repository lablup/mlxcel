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

//! Writing many whole blocks of one layer at once (#4374).
//!
//! MLX ends a Metal command buffer once its inputs exceed a byte budget, and it
//! counts the whole slab as an input of each write. In a large slab every
//! [`PagedBlockPool::write_block`] therefore costs a command buffer of its own.
//! Here blocks whose rows follow each other share one write.

use cxx::UniquePtr;

use crate::ffi;
use crate::ffi::MlxArray;

use super::{PagedBlockId, PagedBlockPool};

/// Blocks that follow each other both in the source and in one slab.
struct Run {
    slab: usize,
    /// First row in the slab.
    row: i32,
    /// First block of the source.
    source: i32,
    len: i32,
}

impl PagedBlockPool {
    /// Write the whole blocks `k` and `v`, each
    /// `[blocks.len(), block_size, n_kv_heads, head_dim]`, to `blocks` of
    /// `layer_idx`, and return the number of writes per side. The pool holds the
    /// same bytes afterwards as after one [`Self::write_block`] per block, and
    /// the writes copy or donate a slab as that function does for a fresh block.
    ///
    /// The caller must be the only owner of every block. Like the prefill's
    /// runs, this leaves no structure notes, so it must stay out of a captured
    /// decode graph.
    ///
    /// Used by: `CachePool::restore_next_blocks`
    pub(in crate::cache) fn write_blocks(
        &mut self,
        blocks: &[PagedBlockId],
        layer_idx: usize,
        k: &MlxArray,
        v: &MlxArray,
    ) -> Result<usize, String> {
        self.validate_layer(layer_idx)?;
        if let Some(unknown) = blocks.iter().find(|id| !self.blocks.contains_key(id)) {
            return Err(format!("PagedBlockPool: unknown block {unknown}"));
        }
        let (k_enc, v_enc) = self.encode_kv_pair(layer_idx, k, v)?;
        let k: &MlxArray = k_enc.as_deref().unwrap_or(k);
        let v: &MlxArray = v_enc.as_deref().unwrap_or(v);

        let shape = ffi::array_shape(k);
        let (count, block_size) = (blocks.len() as i32, self.layout.block_size as i32);
        let &[n, slots, n_kv_heads, head_dim] = shape.as_slice() else {
            return Err(format!(
                "PagedBlockPool::write_blocks: expected 4 dimensions, got shape {shape:?}"
            ));
        };
        if n != count || n == 0 || slots != block_size || ffi::array_shape(v) != shape {
            return Err(format!(
                "PagedBlockPool::write_blocks: {count} blocks of {block_size} tokens do not match K shape {shape:?} and V shape {:?}",
                ffi::array_shape(v)
            ));
        }
        let dtype = ffi::array_dtype(k);
        if ffi::array_dtype(v) != dtype {
            return Err(format!(
                "PagedBlockPool::write_blocks: K dtype {dtype} does not match V dtype {}",
                ffi::array_dtype(v)
            ));
        }
        match self.pool_meta[layer_idx] {
            Some(meta) => {
                let stored = (meta.n_kv_heads, meta.head_dim, meta.dtype);
                if stored != (n_kv_heads, head_dim, dtype) {
                    return Err(format!(
                        "PagedBlockPool::write_blocks: layer {layer_idx} expects (n_kv_heads, head_dim, dtype) {stored:?}, got {:?}",
                        (n_kv_heads, head_dim, dtype)
                    ));
                }
            }
            None => {
                let initial = self.layer_slab_blocks(layer_idx);
                self.create_layer_pool(layer_idx, initial, n_kv_heads, head_dim, dtype)?;
            }
        }

        self.sort_free_rows(layer_idx);
        let mut runs: Vec<Run> = Vec::new();
        for (&block, source) in blocks.iter().zip(0..) {
            let row = self.assign_row(block, layer_idx)?;
            let (slab, row) = self.slab_coords(layer_idx, row);
            match runs.last_mut() {
                Some(run) if run.slab == slab && run.row + run.len == row => run.len += 1,
                _ => runs.push(Run {
                    slab,
                    row,
                    source,
                    len: 1,
                }),
            }
        }
        for run in &runs {
            for (pool, source) in [(&mut self.pool_k, k), (&mut self.pool_v, v)] {
                let part = (run.len != n).then(|| {
                    ffi::slice(
                        source,
                        &[run.source, 0, 0, 0],
                        &[run.source + run.len, block_size, n_kv_heads, head_dim],
                    )
                });
                let part: &MlxArray = part.as_deref().unwrap_or(source);
                let slab = &mut pool[layer_idx][run.slab];
                // The slab moves out so that MLX can donate its buffer.
                let old = std::mem::replace(slab, UniquePtr::null());
                let written = ffi::slice_update(
                    &old,
                    part,
                    &[run.row, 0, 0, 0],
                    &[run.row + run.len, block_size, n_kv_heads, head_dim],
                );
                // A write of the whole slab returns the source itself, and the
                // slab must own row-contiguous storage (`write_prefill_runs`).
                *slab = if run.len == ffi::array_shape(&old)[0] {
                    ffi::contiguous(&written, false)
                } else {
                    written
                };
            }
        }
        Ok(runs.len())
    }
}

#[cfg(test)]
#[path = "paged_block_runs_tests.rs"]
mod tests;
