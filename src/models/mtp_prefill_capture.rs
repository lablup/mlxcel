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

//! Snapshot capture points inside an MTP drafter prefill (issue #3922).
//!
//! Classic serving copies the sequence state at its chat history boundary
//! while it prefills (#1143), and the next chat turn resumes from that copy.
//! A speculative burst prefills inside the drafter target instead, so the
//! target adapter offers the same capture: the scheduler hands it a
//! [`PrefillCapture`] naming the prompt positions to capture at, and the
//! adapter calls it on the sequence's layer state as soon as the prefill has
//! forwarded exactly `tokens[..end]`.
//!
//! The capture only reads the state. Each point ends one of the prefill's
//! ranges, so the adapter runs the same ranges in the same order with or
//! without it, and the forwarded arithmetic is unchanged.

use std::ops::Range;

use mlxcel_core::cache::LayerState;
use mlxcel_core::{MlxArray, UniquePtr};

/// What receives each capture: the position and the sequence's layer state
/// right after the prefill forwarded the prompt up to that position.
pub trait PrefillCaptureSink {
    fn capture(&self, end: usize, state: &[LayerState]);
}

impl<F: Fn(usize, &[LayerState])> PrefillCaptureSink for F {
    fn capture(&self, end: usize, state: &[LayerState]) {
        self(end, state);
    }
}

/// The prompt positions an MTP prefill captures the state at, and the sink
/// that takes each capture.
#[derive(Clone, Copy)]
pub struct PrefillCapture<'a> {
    /// Capture positions. A position that does not end one of the prefill's
    /// ranges is not captured.
    points: &'a [usize],
    sink: &'a dyn PrefillCaptureSink,
}

impl<'a> PrefillCapture<'a> {
    pub fn new(points: &'a [usize], sink: &'a dyn PrefillCaptureSink) -> Self {
        Self { points, sink }
    }

    /// Hand the state at `end` to the sink.
    pub fn take(&self, end: usize, state: &[LayerState]) {
        self.sink.capture(end, state);
    }

    /// Whether `end` is one of the capture positions.
    ///
    /// Used by: `Qwen4ExpModel::forward_prefill_split_with_streams_for_sequence`,
    /// which cuts its prefill pieces itself.
    pub fn captures_at(&self, end: usize) -> bool {
        self.points.contains(&end)
    }

    /// Group `ranges` into consecutive runs that each end at a capture point,
    /// the last run ending at the last range. Each run is paired with the
    /// point it ends at, or `None` for a trailing run that ends at none.
    ///
    /// Used by: [`run_prefill_segments`].
    pub(crate) fn segments<'r>(
        &self,
        ranges: &'r [Range<usize>],
    ) -> Vec<(&'r [Range<usize>], Option<usize>)> {
        let mut segments = Vec::new();
        let mut start = 0;
        for (index, range) in ranges.iter().enumerate() {
            if self.points.contains(&range.end) {
                segments.push((&ranges[start..=index], Some(range.end)));
                start = index + 1;
            }
        }
        if start < ranges.len() {
            segments.push((&ranges[start..], None));
        }
        segments
    }
}

/// Run a prefill of `ranges` through `forward`, one call per capture segment,
/// calling `at_point` between segments (see [`PrefillCapture::segments`]).
/// Without a capture, `forward` runs every range in one call, as before.
///
/// `forward` returns the last range's logits and the hidden of every position
/// it forwarded, or `None` when the client's cancel stopped it before one of
/// its ranges (issue #4377). The prefill ends there with `None`: no later
/// segment runs and `at_point` is not called for the partial one. The flag is
/// `forward`'s to read, because without a capture it gets every range at once.
///
/// Otherwise the result is the last call's logits and every call's hidden
/// joined along the sequence axis, so the caller sees the shapes one call
/// would have returned.
///
/// Used by: the Mellum, Nemotron-H and Qwen 3.5 MTP target adapters.
pub(crate) fn run_prefill_segments(
    ranges: &[Range<usize>],
    capture: Option<&PrefillCapture<'_>>,
    mut forward: impl FnMut(&[Range<usize>]) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
    mut at_point: impl FnMut(usize),
) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
    let Some(capture) = capture else {
        return forward(ranges);
    };
    let mut logits = None;
    let mut hidden = Vec::new();
    for (segment, point) in capture.segments(ranges) {
        let (segment_logits, segment_hidden) = forward(segment)?;
        if let Some(end) = point {
            // Materialize the segment before the copy, as classic prefill
            // evaluates the piece that ends on a snapshot boundary.
            mlxcel_core::eval(&segment_hidden);
            at_point(end);
        }
        logits = Some(segment_logits);
        hidden.push(segment_hidden);
    }
    let logits = logits.expect("an MTP prefill forwards at least one range");
    let hidden = match hidden.len() {
        1 => hidden.pop().expect("one segment"),
        _ => {
            let refs: Vec<&MlxArray> = hidden
                .iter()
                .map(|h| h.as_ref().expect("a prefill returns its hidden"))
                .collect();
            mlxcel_core::concatenate_many(&refs, 1)
        }
    };
    Some((logits, hidden))
}

#[cfg(test)]
#[path = "mtp_prefill_capture_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "mtp_prefill_capture_adapter_tests.rs"]
mod adapter_tests;

#[cfg(test)]
#[path = "mtp_prefill_cancel_tests.rs"]
mod cancel_tests;
