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

//! The device half of an external prefix restore (issue #3699): write the
//! verified host bytes into the sequence's pool blocks and evaluate the
//! writes. `external_prefix_restore` decides whether and when; this only
//! copies, and reports failure without panicking.

use super::external_prefix::ExternalPrefixRuntime;
use super::*;
use crate::distributed::external_prefix::worker::StagedChunk;

impl BatchScheduler {
    /// Write the verified K/V of tokens `[from, to)` into `seq_id`'s pool
    /// blocks and evaluate the writes.
    ///
    /// Every size is checked against the layout before the first write, the
    /// append returns an error instead of panicking, and the caller only
    /// moves the sequence's offsets after this returns `Ok`.
    pub(super) fn attach_external_prefix(
        &mut self,
        runtime: &ExternalPrefixRuntime,
        seq_id: SequenceId,
        from: usize,
        to: usize,
        chunks: &[StagedChunk],
    ) -> Result<(), String> {
        let layout = runtime.layout;
        let (chunk, heads, dim) = (
            layout.chunk_tokens as usize,
            layout.kv_heads as usize,
            layout.head_dim as usize,
        );
        let layers = layout.layers as usize;
        let row = heads * dim * 2;
        let half = chunk * row;
        let first = chunks.first().ok_or("no staged chunk")?.index;
        for (offset, staged) in chunks.iter().enumerate() {
            if staged.index != first + offset
                || staged.shards.len() != layers
                || staged.shards.iter().any(|shard| shard.len() != 2 * half)
            {
                return Err("staged chunk does not match the layout".to_string());
            }
        }
        if from < first * chunk || to > (first + chunks.len()) * chunk || from >= to {
            return Err(format!("staged chunks do not cover [{from}, {to})"));
        }
        if !self.sequence_is_pool_backed(seq_id) {
            return Err("the sequence is not pool backed".to_string());
        }
        let live = self
            .engine
            .pool()
            .get_paged_state(seq_id)
            .map(|state| state.layers.iter().map(|l| l.len).collect::<Vec<_>>())
            .unwrap_or_default();
        if live.len() != layers || live.iter().any(|len| *len != from) {
            return Err(format!(
                "the sequence does not end at the local boundary {from}"
            ));
        }
        let tokens = to - from;
        let shape = [tokens as i32, heads as i32, dim as i32];
        let sdpa = [1, heads as i32, tokens as i32, dim as i32];
        let mut bytes = Vec::with_capacity(tokens * row);
        for layer in 0..layers {
            // Payload layout is [K/V, token, head, head_dim]: K rows first,
            // then V rows, one `row` per token.
            let mut tensor = |side: usize| {
                bytes.clear();
                for (offset, staged) in chunks.iter().enumerate() {
                    let start = (first + offset) * chunk;
                    let (lo, hi) = (from.max(start), to.min(start + chunk));
                    if lo < hi {
                        let base = side * half;
                        bytes.extend_from_slice(
                            &staged.shards[layer]
                                [base + (lo - start) * row..base + (hi - start) * row],
                        );
                    }
                }
                let flat = mlxcel_core::from_bytes(&bytes, &shape, runtime.dtype);
                let swapped = mlxcel_core::transpose_axes(&flat, &[1, 0, 2]);
                mlxcel_core::reshape(&swapped, &sdpa)
            };
            let keys = tensor(0);
            let values = tensor(1);
            let caches = self
                .engine
                .pool_mut()
                .get_caches_mut(seq_id)
                .ok_or("the sequence vanished")?;
            caches
                .get_mut(layer)
                .ok_or("layer out of range")?
                .try_append_paged(&keys, &values)?;
        }
        self.fence_external_attach(seq_id, from, to)
    }

    /// Evaluate the pool writes of `[from, to)` so no lazy graph still reads
    /// the staged bytes when staging is returned.
    fn fence_external_attach(
        &self,
        seq_id: SequenceId,
        from: usize,
        to: usize,
    ) -> Result<(), String> {
        let pool = self.engine.pool();
        let state = pool
            .get_paged_state(seq_id)
            .ok_or("the sequence vanished")?;
        let blocks = pool.paged_pool_ref().ok_or("no paged pool")?;
        let block = state.block_size.max(1);
        for (layer_idx, layer) in state.layers.iter().enumerate() {
            if layer.len != to {
                return Err(format!(
                    "layer {layer_idx} holds {} tokens after the attach, expected {to}",
                    layer.len
                ));
            }
            for abs_block in [from / block, (to - 1) / block] {
                let id = layer.block_at(abs_block).ok_or("attached block missing")?;
                let (keys, values) = blocks.read_block_contents(id, layer_idx)?;
                mlxcel_core::try_eval(&keys).map_err(|err| err.to_string())?;
                mlxcel_core::try_eval(&values).map_err(|err| err.to_string())?;
            }
        }
        Ok(())
    }
}
