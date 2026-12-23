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

//! Restoring a transferred paged sequence block by block (#4353), so that a
//! decode node can run steps for its active streams in between.
//!
//! Every block goes into the sequence's own block table as soon as it is
//! acquired. The sequence is therefore the only owner at any point of the
//! restore, and [`CachePool::release`] frees whatever is there. The table's
//! lengths and the caches' offsets stay at zero until
//! [`CachePool::finish_paged_restore`], so an unfinished sequence shows no
//! tokens.

use super::{
    CachePool, MlxArray, PagedBlockId, PagedKvLayout, PagedSequenceState, SequenceId,
    SequenceStateBackend,
};

/// The block table a restore rebuilds, over the origin node's block ids, and
/// how far it has come.
pub struct PagedRestore {
    table: PagedSequenceState,
    layer: usize,
    block: usize,
}

impl PagedRestore {
    /// The layer and the origin id of the block that comes next, or `None` once
    /// every block is in place.
    pub fn next_block(&self) -> Option<(usize, PagedBlockId)> {
        let id = self.table.layers.get(self.layer)?.block_ids.get(self.block);
        id.map(|&id| (self.layer, id))
    }

    /// Move to the next layer that has a block left.
    fn settle(&mut self) {
        while let Some(layer) = self.table.layers.get(self.layer)
            && self.block >= layer.block_ids.len()
        {
            self.layer += 1;
            self.block = 0;
        }
    }
}

impl CachePool {
    /// The layout of a sequence that can take transferred block contents: one
    /// whose caches store their K/V in the pool.
    fn restorable_layout(&self, id: SequenceId) -> Result<PagedKvLayout, String> {
        let sequence = self
            .active
            .get(&id)
            .ok_or_else(|| format!("CachePool: sequence {id} not found"))?;
        if sequence.backend != SequenceStateBackend::PagedKvCache {
            return Err(format!(
                "CachePool: sequence {id} is not using the paged backend"
            ));
        }
        if !sequence.caches.iter().all(|c| c.is_paged_backed()) {
            return Err(format!(
                "CachePool: restoring block contents requires a pool-backed sequence (sequence {id} has non-pool-backed caches)"
            ));
        }
        sequence
            .paged_layout
            .clone()
            .ok_or_else(|| format!("CachePool: sequence {id} is missing paged layout"))
    }

    /// Start rebuilding `table` on fresh blocks of sequence `id`, whose own
    /// blocks are released first.
    ///
    /// Used by: `Self::restore_paged_state_with_contents`, the decode role's
    /// handoff import (`BatchScheduler::begin_handoff_import`)
    pub fn begin_paged_restore(
        &mut self,
        id: SequenceId,
        table: PagedSequenceState,
    ) -> Result<PagedRestore, String> {
        let layout = self.restorable_layout(id)?;
        if table.block_size != layout.block_size {
            return Err(format!(
                "CachePool: restored block size {} does not match layout block size {}",
                table.block_size, layout.block_size
            ));
        }
        if table.layers.len() != layout.num_layers {
            return Err(format!(
                "CachePool: restored layer count {} does not match layout layer count {}",
                table.layers.len(),
                layout.num_layers
            ));
        }
        self.ensure_paged_pool(&layout)?;
        self.with_pool_and_state(id, |pool, state| pool.release_sequence(state))?;
        let mut restore = PagedRestore {
            table,
            layer: 0,
            block: 0,
        };
        restore.settle();
        Ok(restore)
    }

    /// Write the contents of [`PagedRestore::next_block`] to a fresh block of
    /// sequence `id`. The write stays lazy until
    /// [`super::PagedBlockPool::try_eval_layers`]. After an error the sequence
    /// keeps the blocks before this one: release it, or start over.
    ///
    /// Used by: `Self::restore_paged_state_with_contents`, the decode role's
    /// handoff import (`BatchScheduler::step_handoff_import`)
    pub fn restore_next_block(
        &mut self,
        id: SequenceId,
        restore: &mut PagedRestore,
        keys: &MlxArray,
        values: &MlxArray,
    ) -> Result<(), String> {
        let (layer, _) = restore
            .next_block()
            .ok_or_else(|| format!("CachePool: sequence {id} has every block already"))?;
        self.with_pool_and_state(id, |pool, state| {
            let fresh = pool.acquire_and_write_block(layer, keys, values)?;
            state.layers[layer].block_ids.push(fresh);
            Ok(())
        })?;
        restore.block += 1;
        restore.settle();
        Ok(())
    }

    /// Make a completely restored sequence usable: install the lengths, and
    /// advance each cache's RoPE offset to the restored prefix (this assumes the
    /// post-prefill `logical_start == 0`, so `len` is the prefix length).
    ///
    /// Used by: `Self::restore_paged_state_with_contents`, the decode role's
    /// handoff import (`BatchScheduler::finish_handoff_import`)
    pub fn finish_paged_restore(
        &mut self,
        id: SequenceId,
        restore: PagedRestore,
    ) -> Result<(), String> {
        if let Some((layer, block)) = restore.next_block() {
            return Err(format!(
                "CachePool: block {block} of layer {layer} was not restored"
            ));
        }
        let sequence = self
            .active
            .get_mut(&id)
            .ok_or_else(|| format!("CachePool: sequence {id} not found"))?;
        let state = sequence
            .paged
            .as_ref()
            .ok_or_else(|| format!("CachePool: sequence {id} has no paged state cell"))?;
        // In place: the pool-backed caches share this cell.
        let mut state = state.borrow_mut();
        for (layer, origin) in state.layers.iter_mut().zip(restore.table.layers) {
            let fresh = std::mem::take(&mut layer.block_ids);
            *layer = origin;
            layer.block_ids = fresh;
            layer.retired = Vec::new();
        }
        for (cache, layer) in sequence.caches.iter_mut().zip(&state.layers) {
            cache.offset = layer.len as i32;
        }
        Ok(())
    }
}
