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

//! Test hooks shared by the speculative targets (DFlash and MTP):
//! what each prefill forward was given, and a client that leaves while one
//! runs (issues #4308, #4354 and #4377).
//!
//! Muse Glimmer, Qwen3, Llama, Raon-1 mini and Inkling 2 call
//! [`record_prefill_forward`] in every speculative forward that is not a
//! verify block, Qwen4 for every piece of its prefill, Qwen 3.5 for its DFlash
//! prefill, and every MTP target for every prefill forward. The other DFlash targets record nothing, so an
//! empty record says nothing about them.
//!
//! The record is per thread and grows until it is taken: call
//! [`take_prefill_forwards`] before [`cancel_during_prefill_forward`], which
//! counts from its start.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

thread_local! {
    /// Input length of every recorded forward on this thread.
    static PREFILL_FORWARDS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    /// A flag to set during the forward that brings the record to a length.
    static CANCEL_AT: RefCell<Option<(usize, Arc<AtomicBool>)>> = const { RefCell::new(None) };
    /// Positions of every recorded head projection on this thread.
    static PROJECTED_ROWS: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

/// Record a projection of `rows` positions per batch row through the LM head.
/// Every family with a batched prefill calls it: Qwen 3.5 and Gemma 4 for each
/// head product, Llama 3 (Helium), Qwen 3, Arcee and Inkling 2 for the batched
/// forward's.
pub(crate) fn record_projected_rows(rows: i32) {
    PROJECTED_ROWS.with_borrow_mut(|seen| seen.push(rows));
}

/// The recorded projections since the last call.
pub(crate) fn take_projected_rows() -> Vec<i32> {
    PROJECTED_ROWS.take()
}

/// Record a forward of `rows` input rows.
pub(crate) fn record_prefill_forward(rows: usize) {
    let seen = PREFILL_FORWARDS.with_borrow_mut(|seen| {
        seen.push(rows);
        seen.len()
    });
    let due = CANCEL_AT.with_borrow_mut(|cancel| cancel.take_if(|(at, _)| *at == seen));
    if let Some((_, flag)) = due {
        flag.store(true, Ordering::Relaxed);
    }
}

/// Set `flag` during the `forward`-th forward of the record, as a client that
/// leaves while that piece runs.
pub(crate) fn cancel_during_prefill_forward(forward: usize, flag: Arc<AtomicBool>) {
    CANCEL_AT.set(Some((forward, flag)));
}

/// The recorded lengths since the last call.
pub(crate) fn take_prefill_forwards() -> Vec<usize> {
    PREFILL_FORWARDS.take()
}

/// Check the cancellation of a planned prefill: `prefill` runs one on fresh
/// caches with the given flag and says whether it finished, and `planned` is
/// the partition it forwards, of at least three pieces.
///
/// A flag set before the first piece runs nothing, one set during the second
/// stops before the third, and one set during the last leaves the prefill
/// whole.
pub(crate) fn assert_prefill_stops_between_pieces(
    planned: &[usize],
    mut prefill: impl FnMut(&AtomicBool) -> bool,
) {
    assert!(planned.len() >= 3, "{planned:?}");
    take_prefill_forwards();
    assert!(prefill(&AtomicBool::new(false)), "not cancelled");
    assert_eq!(take_prefill_forwards(), planned, "not cancelled");

    assert!(!prefill(&AtomicBool::new(true)), "cancelled before");
    assert!(take_prefill_forwards().is_empty(), "cancelled before");

    for (during, finishes) in [(2, false), (planned.len(), true)] {
        let cancel = Arc::new(AtomicBool::new(false));
        cancel_during_prefill_forward(during, cancel.clone());
        assert_eq!(
            prefill(&cancel),
            finishes,
            "cancelled during piece {during}"
        );
        assert_eq!(take_prefill_forwards(), planned[..during]);
    }
}
