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

//! Decode steps padded to a fixed batch size (issue #3667).
//!
//! A decode step whose row count is one of a few bucket sizes gives every
//! intermediate of the forward one of a few shapes, and it is what lets issue
//! #3668 capture the step as a replayable graph. The scheduler picks the
//! bucket (`decode_bucket_for`) and passes the pad rows; this module runs the
//! forward over the real rows followed by the pad rows and hands back the
//! real rows' logits, so sampling, finishing and every offset below see the
//! batch they always saw.
//!
//! A pad row is an ordinary open sequence that never holds more than two
//! tokens: before each padded forward it is rewound to one, so its KV write
//! lands in the second slot of its one block every step, a harmless place
//! that no request reads. Its input token is id 0, its position is that slot,
//! and its logits are dropped before anything samples.

use crate::cache::SequenceId;
use crate::ffi;
use crate::generate::LanguageModel;
use crate::{MlxArray, UniquePtr};

use super::{Engine, EngineError, StepBatch};

/// Tokens a pad row keeps between steps. One, not zero: the row then owns
/// its block before every step, which is what the batched in-place KV write
/// requires of a destination.
const PAD_ROW_KEPT_TOKENS: i32 = 1;

impl<M: LanguageModel> Engine<M> {
    /// [`Engine::forward`] for `batch` followed by `pad_ids`, returning the
    /// real rows' `[B, 1, vocab]` logits. An empty `pad_ids` is exactly
    /// [`Engine::forward`].
    ///
    /// Used by: [`Engine::step_padded`], [`Engine::submit_padded`]
    pub(super) fn forward_padded(
        &mut self,
        batch: &StepBatch<'_>,
        pad_ids: &[SequenceId],
    ) -> Result<UniquePtr<MlxArray>, EngineError> {
        let logits = self.forward_padded_all(batch, pad_ids)?;
        if pad_ids.is_empty() {
            return Ok(logits);
        }
        Ok(real_rows(&logits, batch.seq_ids.len()))
    }

    /// [`Self::forward_padded`] without dropping the pad rows: the
    /// `[B + pads, 1, vocab]` logits of every row that ran.
    ///
    /// Used by: [`Self::forward_padded`], `Engine::graph_step`
    pub(super) fn forward_padded_all(
        &mut self,
        batch: &StepBatch<'_>,
        pad_ids: &[SequenceId],
    ) -> Result<UniquePtr<MlxArray>, EngineError> {
        if pad_ids.is_empty() {
            return self.forward(batch);
        }
        for &id in pad_ids {
            self.rewind_pad_row(id)?;
        }
        let mut ids = Vec::with_capacity(batch.seq_ids.len() + pad_ids.len());
        ids.extend_from_slice(batch.seq_ids);
        ids.extend_from_slice(pad_ids);
        let pad_tokens =
            crate::step_inputs::stage_i32(&vec![0; pad_ids.len()], &[pad_ids.len() as i32, 1]);
        let input = crate::concatenate(batch.input, &pad_tokens, 0);
        self.forward(&StepBatch {
            seq_ids: &ids,
            input: &input,
        })
    }

    /// Rewind a pad row to [`PAD_ROW_KEPT_TOKENS`], undoing the appends of
    /// the padded steps since the last one. The previous step may still be
    /// running: it reads the row's own slots, which stay allocated, and this
    /// step's write to them is queued behind it.
    fn rewind_pad_row(&mut self, id: SequenceId) -> Result<(), EngineError> {
        let held = self
            .pool
            .get_caches_mut(id)
            .ok_or(EngineError::MissingSequence(id))?
            .first()
            .map_or(0, |cache| cache.offset);
        self.unwind_appends(id, held - PAD_ROW_KEPT_TOKENS)
    }
}

/// The first `rows` rows of a padded forward's logits (`[B', 1, vocab]` or
/// `[B', vocab]`): a view, no copy.
fn real_rows(logits: &MlxArray, rows: usize) -> UniquePtr<MlxArray> {
    let rank = ffi::array_shape(logits).len();
    let starts = vec![0; rank];
    let mut stops = vec![i32::MAX; rank];
    if let Some(first) = stops.first_mut() {
        *first = rows as i32;
    }
    ffi::slice(logits, &starts, &stops)
}
