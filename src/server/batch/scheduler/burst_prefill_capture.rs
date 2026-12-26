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
//! Covered: the Mellum, Nemotron-H, Qwen 3.5 and Qwen3.8-Flash-Next targets
//! ([`mtp_prefill_captures_snapshots`]). The B>1 batched burst still stores no
//! boundary snapshot; the legacy run-to-completion burst
//! (`MLXCEL_MTP_TICK_SLICE=0`) takes the same capture on every MTP arm
//! ([`legacy_burst_takes_prefill_capture`], #4337), and so does the
//! Qwen4-35B-A3B DFlash burst off Metal, which prefills the sequence's
//! pool-owned state (issue #4421). No burst chat turn with a
//! boundary stores an end-of-generation entry (issue #3934); see
//! `BatchScheduler::donate_finished_burst_cache`.
//!
//! A request without a history boundary (a first chat turn, a raw
//! completion) stores the state at the prompt end on a classic finish
//! ([`BatchScheduler::insert_prompt_end_snapshot`], #3040). Every capture
//! family captures that state too ([`mtp_prefill_captures_prompt_end`]) and
//! donates no end-of-generation entry (#4228, #4337): the end-of-generation
//! rows were written by verify and rollback, and the #1144 warm-up that
//! extends the longest stored entry to the next turn's history would otherwise
//! restore them instead of the prompt end classic restores.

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
/// Used by: [`BatchScheduler::burst_prefill_capture`],
/// [`legacy_burst_takes_prefill_capture`], [`mtp_prefill_captures_prompt_end`].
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
            | LoadedModel::Qwen4ExpVLM(_)
    )
}

/// Whether the legacy run-to-completion B=1 burst hands the target adapter of
/// `model` under `dispatch` a [`PrefillCapture`]. Every MTP arm of
/// `run_mtp_burst` threads the capture into its adapter (#4337). The DFlash
/// burst takes one only where it runs over the sequence's pool-owned state
/// (Qwen4-35B-A3B off Metal, issue #4421); a burst over caches of its own
/// takes none.
///
/// The legacy arm builds the capture before `run_mtp_burst` checks the
/// exactness gate ([`mtp_capable_target`]), so the gate is checked here too,
/// as the tick slice checks it before slice 0. A pairing it declines (Qwen 3.5
/// off Metal, a block width the probe declines) serves every request
/// classically, and a capture built for it would copy the prompt prefix on
/// every request and be dropped unfilled. The verdict is memoized per model
/// and width, so the check is a lookup.
///
/// [`mtp_capable_target`]: crate::server::batch::speculative_burst::mtp_capable_target
///
/// Used by: the legacy B=1 burst arm.
pub(super) fn legacy_burst_takes_prefill_capture(
    model: &LoadedModel,
    dispatch: &crate::server::SpeculativeDispatch,
) -> bool {
    match dispatch {
        crate::server::SpeculativeDispatch::Mtp { block_size, .. } => {
            let block_size = *block_size as usize;
            block_size >= 2
                && mtp_prefill_captures_snapshots(model)
                && crate::server::batch::speculative_burst::mtp_capable_target(model, block_size)
        }
        // A DFlash burst over the sequence's pool-owned state prefills that
        // state itself, so it copies the snapshot too (issue #4421). The
        // family's gate reads no drafter kind.
        crate::server::SpeculativeDispatch::DFlash { block_size, .. } => {
            mtp_prefill_captures_snapshots(model)
                && crate::server::batch::dflash_pooled::pooled_dflash_target(model).is_some()
                && crate::server::batch::speculative_burst::dflash_target_exactness_allows(
                    model,
                    *block_size as usize,
                    true,
                ) == Some(true)
        }
        _ => false,
    }
}

/// Whether a burst on `model` also captures the prompt-end state of a request
/// without a history boundary, which classic serving stores in place of an
/// end-of-generation entry (#3040), and so donates no end-of-generation
/// entry (#4228).
///
/// Every snapshot capture family opts in (#4337): leaving it out stored the
/// verify-written end-of-generation entry of a first turn (#4295).
///
/// Used by: [`BatchScheduler::burst_prefill_capture`].
pub(super) fn mtp_prefill_captures_prompt_end(model: &LoadedModel) -> bool {
    mtp_prefill_captures_snapshots(model)
}

/// Which classic snapshot a [`BurstPrefillCapture`] stands in for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BurstCaptureKind {
    /// The history boundary (#1143), stored as [`SnapshotOrigin::Boundary`].
    HistoryBoundary,
    /// The prompt end of a request without a boundary (#3040), stored as
    /// [`SnapshotOrigin::Completion`]; the finish then donates nothing.
    PromptEnd,
}

/// The history-boundary or prompt-end capture of one burst's prefill.
pub(super) struct BurstPrefillCapture {
    seq_id: SequenceId,
    kind: BurstCaptureKind,
    /// The capture positions handed to the adapter: the history boundary, or
    /// the prompt end.
    points: [usize; 1],
    /// `prompt[..point]`, the key the snapshot is stored under.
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
    /// The capture a burst hands `seq`'s MTP target adapter, or `None` when
    /// classic serving would store no history-boundary snapshot for `seq`
    /// either ([`Self::history_boundary_split`]) and no prompt-end one the
    /// family captures ([`Self::burst_prompt_end_capture_applies`]), the
    /// family's adapter takes no capture, or no snapshot of this state could
    /// be stored.
    ///
    /// Built before the burst borrows the pool: the capture holds everything
    /// it needs from the model and the scheduler.
    ///
    /// Used by: `start_mtp_slice_b1` and the legacy B=1 burst arm.
    pub(super) fn burst_prefill_capture(&self, seq: &SequenceInfo) -> Option<BurstPrefillCapture> {
        if !mtp_prefill_captures_snapshots(self.engine.model())
            || self.snapshot_unsupported_kv_mode().is_some()
        {
            return None;
        }
        let (kind, point) = match self.history_boundary_split(seq) {
            Some(boundary) => (BurstCaptureKind::HistoryBoundary, boundary),
            None if self.burst_prompt_end_capture_applies(seq) => {
                (BurstCaptureKind::PromptEnd, seq.prompt_tokens.len())
            }
            None => return None,
        };
        let capture = LayerStateCapture::new(self.engine.model(), seq.seq_id)?;
        Some(BurstPrefillCapture {
            seq_id: seq.seq_id,
            kind,
            points: [point],
            boundary_tokens: seq.prompt_tokens[..point].to_vec(),
            encoded_span: seq.prompt_tokens.len(),
            capture,
            taken: RefCell::new(None),
        })
    }

    /// Whether a burst on `seq` captures the prompt-end state classic
    /// serving stores for it ([`Self::insert_prompt_end_snapshot`]): a family
    /// that opts in ([`mtp_prefill_captures_prompt_end`]), a snapshot family
    /// with the prompt cache on, `MLXCEL_PROMPT_CACHE_DECODED_TAIL` off, and a
    /// request whose prompt-cache context names no history boundary.
    fn burst_prompt_end_capture_applies(&self, seq: &SequenceInfo) -> bool {
        mtp_prefill_captures_prompt_end(self.engine.model())
            && self.engine.model().supports_snapshot_reuse()
            && self.prompt_cache_active()
            && !crate::server::prompt_cache::decoded_tail_snapshot_enabled()
            && seq.vlm_embeddings.is_none()
            && self
                .prompt_cache_seq_ctx
                .get(&seq.seq_id)
                .is_some_and(|ctx| ctx.history_prefix_tokens.is_none())
    }

    /// Store what the burst's prefill captured, through the same insert path
    /// and gates as [`Self::insert_history_boundary_snapshot`] (a history
    /// boundary) or [`Self::insert_prompt_end_snapshot`] (a prompt end). Runs
    /// after the adapter released the pool and before the burst's finish
    /// donates, while the request's prompt-cache context is still held.
    ///
    /// A prefill that never reached the boundary (the adapter declined the
    /// capture, or the boundary ended no prefill piece) stores nothing. A
    /// prompt-end capture records the sequence in
    /// `prompt_cache_prompt_end_stored` whether or not it stored an entry, as
    /// the classic finish does, so the finish donates no end-of-generation
    /// entry.
    ///
    /// Used by: `start_mtp_slice_b1` and the legacy B=1 burst arm.
    pub(super) fn store_burst_prefill_capture(&mut self, capture: BurstPrefillCapture) {
        let BurstPrefillCapture {
            seq_id,
            kind,
            boundary_tokens,
            encoded_span,
            taken,
            ..
        } = capture;
        if kind == BurstCaptureKind::PromptEnd {
            self.prompt_cache_prompt_end_stored.insert(seq_id);
        }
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
        if kind == BurstCaptureKind::PromptEnd {
            let _span = tracing::info_span!(
                "burst_prompt_end_snapshot",
                seq_id = %seq_id,
                prompt_len = encoded_span,
            )
            .entered();
            self.insert_captured_state_snapshot(
                seq_id,
                &ctx,
                boundary_tokens,
                SnapshotOrigin::Completion,
                encoded_span,
                Some(snapshot),
            );
            return;
        }
        let inserts_before = self
            .prompt_cache
            .as_ref()
            .map(|store| store.stats().snapshot_inserts);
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
        // short, memory reserve) leaves it for the finish to log. The store
        // counts snapshots apart from its KV entries (`inserts`).
        let inserts_after = self
            .prompt_cache
            .as_ref()
            .map(|store| store.stats().snapshot_inserts);
        if inserts_after > inserts_before {
            self.burst_boundary_captured.insert(seq_id);
        }
    }
}
