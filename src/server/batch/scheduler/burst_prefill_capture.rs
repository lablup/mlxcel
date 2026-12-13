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

//! The history-boundary snapshot of a speculative burst, captured inside the
//! drafter target's prefill (issue #3922).
//!
//! Classic prefill splits a chat prompt at its history boundary and stores the
//! state there (#1143); the next chat turn resumes from it. A B=1 MTP slice
//! runs its prefill inside the drafter target, over the sequence's layer state
//! borrowed from the pool for the whole of slice 0, so the scheduler cannot
//! read the state between pieces. Slice 0 therefore builds a
//! [`BurstPrefillCapture`] before it borrows the pool, the target adapter hands
//! it the borrowed state right after the prefill piece that ends at the
//! boundary, and once the adapter is gone the scheduler stores the copy through
//! the insert path classic serving uses, keyed by `prompt[..boundary]` with
//! [`SnapshotOrigin::Boundary`].
//!
//! Covered: the Mellum, Nemotron-H and Qwen 3.5 targets
//! ([`mtp_prefill_captures_snapshots`]). The B>1 batched burst and the legacy
//! run-to-completion burst (`MLXCEL_MTP_TICK_SLICE=0`) still store no boundary
//! snapshot. No burst chat turn with a boundary stores an end-of-generation
//! entry (issue #3934); see `BatchScheduler::donate_finished_burst_cache`.

use std::cell::RefCell;

use mlxcel_core::cache::LayerState;
use mlxcel_core::generate::ModelStateSnapshot;

use super::*;
use crate::models::mtp_prefill_capture::{PrefillCapture, PrefillCaptureSink};
use crate::server::prompt_cache::state_snapshot::LayerStateCapture;

/// Where [`BatchScheduler::insert_captured_state_snapshot`]'s state comes
/// from.
pub(super) enum SnapshotSource {
    /// Read from the sequence's pool entry now.
    Pool,
    /// Captured earlier from the sequence's layer state; `None` when the
    /// capture produced nothing.
    Captured(Option<ModelStateSnapshot>),
}

/// Whether `model`'s MTP target adapter takes a [`PrefillCapture`], so a burst
/// on it stores the history-boundary snapshot classic serving stores.
///
/// Used by: [`BatchScheduler::burst_prefill_capture`].
pub(super) fn mtp_prefill_captures_snapshots(model: &LoadedModel) -> bool {
    matches!(
        model,
        LoadedModel::Mellum(_)
            | LoadedModel::NemotronH(_)
            | LoadedModel::NemotronHNanoOmniVLM(_)
            | LoadedModel::Qwen35(_)
            | LoadedModel::Qwen35Moe(_)
            | LoadedModel::Qwen35VLM(_)
            | LoadedModel::Qwen35MoeVLM(_)
    )
}

/// The history-boundary capture of one burst's slice-0 prefill.
pub(super) struct BurstPrefillCapture {
    seq_id: SequenceId,
    /// The capture positions handed to the adapter: the history boundary.
    points: [usize; 1],
    /// `prompt[..boundary]`, the key the snapshot is stored under.
    boundary_tokens: Vec<i32>,
    /// The whole prompt length, which selects the RoPE regime of the key.
    encoded_span: usize,
    capture: LayerStateCapture,
    taken: RefCell<Option<ModelStateSnapshot>>,
}

impl BurstPrefillCapture {
    /// The view the target adapter calls back through.
    pub(super) fn as_prefill_capture(&self) -> PrefillCapture<'_> {
        PrefillCapture::new(&self.points, self)
    }
}

impl PrefillCaptureSink for BurstPrefillCapture {
    fn capture(&self, end: usize, state: &[LayerState]) {
        if end == self.points[0] {
            *self.taken.borrow_mut() = self.capture.snapshot(state, end);
        }
    }
}

impl BatchScheduler {
    /// The capture slice 0 hands `seq`'s MTP target adapter, or `None` when
    /// classic serving would store no history-boundary snapshot for `seq`
    /// either ([`Self::history_boundary_split`]), the family's adapter takes
    /// no capture, or no snapshot of this state could be stored.
    ///
    /// Built before slice 0 borrows the pool: the capture holds everything it
    /// needs from the model and the scheduler.
    ///
    /// Used by: `start_mtp_slice_b1`.
    pub(super) fn burst_prefill_capture(&self, seq: &SequenceInfo) -> Option<BurstPrefillCapture> {
        if !mtp_prefill_captures_snapshots(self.engine.model())
            || self.snapshot_unsupported_kv_mode().is_some()
        {
            return None;
        }
        let boundary = self.history_boundary_split(seq)?;
        let capture = LayerStateCapture::new(self.engine.model(), seq.seq_id)?;
        Some(BurstPrefillCapture {
            seq_id: seq.seq_id,
            points: [boundary],
            boundary_tokens: seq.prompt_tokens[..boundary].to_vec(),
            encoded_span: seq.prompt_tokens.len(),
            capture,
            taken: RefCell::new(None),
        })
    }

    /// Store what slice 0's prefill captured, through the same insert path
    /// and gates as [`Self::insert_history_boundary_snapshot`]. Runs after the
    /// adapter released the pool and before the slice can finish, while the
    /// request's prompt-cache context is still held.
    ///
    /// A prefill that never reached the boundary (the adapter declined the
    /// capture, or the boundary ended no prefill piece) stores nothing.
    ///
    /// Used by: `start_mtp_slice_b1`.
    pub(super) fn store_burst_prefill_capture(&mut self, capture: BurstPrefillCapture) {
        let BurstPrefillCapture {
            seq_id,
            boundary_tokens,
            encoded_span,
            taken,
            ..
        } = capture;
        let Some(snapshot) = taken.into_inner() else {
            tracing::debug!(
                seq_id = %seq_id,
                boundary = boundary_tokens.len(),
                "prompt-cache burst boundary snapshot not captured"
            );
            return;
        };
        let Some(ctx) = self.prompt_cache_seq_ctx.get(&seq_id).cloned() else {
            return;
        };
        let inserts_before = self
            .prompt_cache
            .as_ref()
            .map(|store| store.stats().inserts);
        let _span = tracing::info_span!(
            "burst_history_boundary_snapshot",
            seq_id = %seq_id,
            boundary = boundary_tokens.len(),
            prompt_len = encoded_span,
        )
        .entered();
        self.insert_captured_state_snapshot(
            seq_id,
            &ctx,
            boundary_tokens,
            SnapshotOrigin::Boundary,
            encoded_span,
            Some(snapshot),
        );
        // Only a stored entry closes the gap; a declined one (prefix too
        // short, memory reserve) leaves it for the finish to log.
        let inserts_after = self
            .prompt_cache
            .as_ref()
            .map(|store| store.stats().inserts);
        if inserts_after > inserts_before {
            self.burst_boundary_captured.insert(seq_id);
        }
    }
}
