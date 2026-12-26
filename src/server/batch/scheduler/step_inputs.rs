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

//! The scheduler's persistent step-input buffers (issue #3667).
//!
//! On CUDA a decode step reads its per-step inputs (token ids, RoPE offsets,
//! page tables, KV write slots, token-bias rows) from one device buffer the
//! scheduler owns for its whole life, instead of building a host array for
//! each. Every other backend resolves to [`StepInputsSlot::Off`] and its
//! decode step is the code it was before.

use std::sync::atomic::{AtomicBool, Ordering};

use mlxcel_core::cache::{PagedBlockNeed, SequenceId};
use mlxcel_core::step_inputs::{StepInputBuffers, StepInputScope};

use super::block_reclaim::{PagedBlockReclaimer, decode_block_need};
use super::{BatchScheduler, step_rows};

static PAD_ROW_UNAVAILABLE_LOGGED: AtomicBool = AtomicBool::new(false);

/// Layers assumed when no memory plan sized the paged pool per layer.
const UNPLANNED_LAYERS: usize = 64;
/// Blocks per layer slab assumed when nothing configured one.
const UNPLANNED_SLAB_BLOCKS: usize = 1024;

/// The scheduler's step-input buffers, resolved at its first decode step.
#[derive(Debug, Default)]
pub(super) enum StepInputsSlot {
    /// Not decided yet: the pool's slab sizes, which size the buffers, are
    /// installed after the scheduler is constructed.
    #[default]
    Unresolved,
    /// Not on CUDA, switched off with `MLXCEL_STEP_INPUTS=0`, or the
    /// allocation failed: decode builds host arrays.
    Off,
    On(StepInputBuffers),
}

impl BatchScheduler {
    /// Start a decode step in the persistent step-input buffers. The step's
    /// host-built inputs become views of them until the returned scope is
    /// dropped; `Ok(None)` (every backend but CUDA) leaves the step building
    /// host arrays. `Err` carries the CUDA error string of a failed staging
    /// slot wait, and the caller fails the step's requests with it.
    ///
    /// Prefill and the speculative / MTP verify steps do not call this: their
    /// inputs keep today's path.
    pub(super) fn begin_step_inputs(&mut self) -> Result<Option<StepInputScope>, String> {
        if matches!(self.step_inputs, StepInputsSlot::Unresolved) {
            self.step_inputs = self.create_step_inputs();
            if matches!(self.step_inputs, StepInputsSlot::On(_)) {
                // A captured graph reads its inputs from these buffers.
                self.enable_decode_graphs();
            }
        }
        match &self.step_inputs {
            StepInputsSlot::On(buffers) => buffers.begin_step().map(Some),
            _ => Ok(None),
        }
    }

    /// The buffers, when this scheduler decodes through them.
    #[cfg(test)]
    pub(super) fn step_input_buffers(&self) -> Option<&StepInputBuffers> {
        match &self.step_inputs {
            StepInputsSlot::On(buffers) => Some(buffers),
            _ => None,
        }
    }

    fn create_step_inputs(&self) -> StepInputsSlot {
        if !mlxcel_core::step_inputs::enabled() {
            return StepInputsSlot::Off;
        }
        let pool = self.engine.pool();
        let uniform;
        let slabs: &[usize] = match pool.paged_layer_slab_blocks() {
            Some(per_layer) => per_layer,
            None => {
                uniform = vec![
                    pool.paged_slab_blocks().unwrap_or(UNPLANNED_SLAB_BLOCKS);
                    UNPLANNED_LAYERS
                ];
                &uniform
            }
        };
        let capacity = mlxcel_core::step_inputs::capacity_for(self.active_batch.max_size(), slabs);
        match StepInputBuffers::new(capacity) {
            Ok(buffers) => {
                tracing::info!(
                    capacity_bytes = buffers.capacity_bytes(),
                    "decode step inputs: persistent device buffer with pinned staging (#3667)"
                );
                StepInputsSlot::On(buffers)
            }
            Err(err) => {
                tracing::warn!(
                    "persistent step-input buffers unavailable, decode builds host arrays: {err}"
                );
                StepInputsSlot::Off
            }
        }
    }
}

impl BatchScheduler {
    /// The pad rows that bring a decode step over `seq_ids` to its bucket
    /// size ([`step_rows::decode_bucket_for`]), or none.
    ///
    /// Padding applies on the pooled CUDA path only: the persistent
    /// step-input buffers are on, `MLXCEL_DECODE_PADDING` is not `0`, the
    /// step has at least two rows, and every row keeps its KV in the paged
    /// block pool. A dense or model-owned row (Gemma 4, paged or dense),
    /// a single row, a step already at a bucket size, and a pool with no
    /// slot or block to spare for a pad row all run unpadded, as before.
    pub(super) fn decode_pad_rows_for(&mut self, seq_ids: &[SequenceId]) -> Vec<SequenceId> {
        if !self.decode_padding
            || seq_ids.len() < 2
            || !matches!(self.step_inputs, StepInputsSlot::On(_))
        {
            return Vec::new();
        }
        let bucket = step_rows::decode_bucket_for(seq_ids.len(), self.active_batch.max_size());
        let pad = bucket - seq_ids.len();
        if pad == 0 || !seq_ids.iter().all(|&id| self.row_is_pooled(id)) {
            return Vec::new();
        }
        while self.decode_pad_rows.len() < pad
            && let Some(id) = self.open_decode_pad_row(seq_ids)
        {
            self.decode_pad_rows.push(id);
        }
        let pads: Vec<SequenceId> = self.decode_pad_rows.iter().copied().take(pad).collect();
        if pads.len() < pad || !self.pad_rows_have_room(seq_ids, &pads) {
            if !PAD_ROW_UNAVAILABLE_LOGGED.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    rows = seq_ids.len(),
                    bucket,
                    "no pool slot or KV block to spare for a decode pad row; the step runs \
                     unpadded (logged once)"
                );
            }
            return Vec::new();
        }
        #[cfg(test)]
        {
            self.decode_padded_forwards += 1;
        }
        self.batch_observability.record_padded_step();
        pads
    }

    /// Close every pad row. Called when the batch empties, so an idle
    /// scheduler holds no sequence and no block of its own; when a request
    /// needs a pool slot (`allocate_sequence_state`); and as the first step
    /// of every block reclaim (`release_spare_blocks`), so a pad row never
    /// costs a cached prefix or a running request its blocks.
    pub(super) fn release_decode_pad_rows(&mut self) {
        // A pipelined decode-graph step kept across an admission (#3669) may
        // still be running over the pad rows: let it finish before their
        // blocks go back to the pool.
        if !self.decode_pad_rows.is_empty() {
            self.settle_lookahead();
        }
        for id in std::mem::take(&mut self.decode_pad_rows) {
            self.engine.close(id);
        }
    }

    /// Whether every layer of `id` keeps its KV in the paged block pool as
    /// plain per-layer caches, the layout the padded forward handles.
    fn row_is_pooled(&mut self, id: SequenceId) -> bool {
        let pool = self.engine.pool_mut();
        if pool.layer_state(id).is_some() {
            return false;
        }
        pool.get_caches_mut(id).is_some_and(|caches| {
            !caches.is_empty() && caches.iter().all(|cache| cache.is_paged_backed())
        })
    }

    /// What a pad row for a step over `seq_ids` must leave in the pool: what
    /// the step's real rows (and the lookahead prime behind them) may need,
    /// one position of every active row outside the step (a prompt-lookup row
    /// verifies after the plain rows' step, #4456), and the headroom the
    /// admission watermark keeps for new prefills. A pad row inside that
    /// headroom would be released by the next admission's reclaim and reopened
    /// the tick after, churning every tick.
    fn blocks_kept_from_pad_rows(&self, seq_ids: &[SequenceId]) -> PagedBlockNeed {
        let mut others = self.active_batch.sequence_ids();
        others.retain(|id| !seq_ids.contains(id));
        decode_block_need(self, seq_ids, 2)
            + decode_block_need(self, &others, 1)
            + self.paged_admission_reserve()
    }

    /// Whether the pool can give the open pad rows `pads` the blocks they do
    /// not hold yet. A pad row takes its one block per layer at its first step
    /// and keeps it, so one opened for a step that then ran unpadded still
    /// needs it here.
    pub(super) fn pad_rows_have_room(&self, seq_ids: &[SequenceId], pads: &[SequenceId]) -> bool {
        let need = decode_block_need(self, pads, 2);
        need.is_zero() || self.has_room(&(need + self.blocks_kept_from_pad_rows(seq_ids)))
    }

    /// Open one pad row, or `None` when the pool has no free slot for it, it
    /// does not come out pooled, or its one block per layer would take budget
    /// that [`Self::blocks_kept_from_pad_rows`] or a pad row opened before it
    /// needs.
    /// A pad row holds its slot only until a request wants it
    /// (`allocate_sequence_state` closes the pad rows and retries).
    pub(super) fn open_decode_pad_row(&mut self, seq_ids: &[SequenceId]) -> Option<SequenceId> {
        // None of this depends on the new pad row: with no block left beyond
        // it, skip the open and close a pad row would cost on every tick a
        // busy pool runs (a pad row needs at least one block).
        let reserved = self.blocks_kept_from_pad_rows(seq_ids)
            + decode_block_need(self, &self.decode_pad_rows, 2);
        if self
            .available_paged_blocks()
            .is_some_and(|free| free <= reserved.blocks)
        {
            return None;
        }
        let id = self.open_sequence_state().ok()?;
        let fits = self.row_is_pooled(id)
            && self.has_room(&(decode_block_need(self, &[id], 2) + reserved));
        if !fits {
            self.engine.close(id);
            return None;
        }
        Some(id)
    }
}
