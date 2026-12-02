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

use mlxcel_core::step_inputs::{StepInputBuffers, StepInputScope};

use super::BatchScheduler;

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
