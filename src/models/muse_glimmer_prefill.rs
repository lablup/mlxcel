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

//! The prompt prefill of a Muse Glimmer DFlash burst (issue #4308).
//!
//! A burst forwards the pieces classic decode forwards for the same prompt:
//! the ranges of its [`PrefillPlan`], each evaluated before the next builds
//! on it. Peak memory is then bounded by the piece, and past one chunk the
//! caches are the ones classic decode has.
//!
//! The pieces run on unbuffered sliding caches, which are armed with the
//! speculative buffer after the last one. On a ring armed before the prefill,
//! a one-row piece past the window attends in chronological order where
//! classic decode attends in ring order, which changes the last bits of its
//! logits. Arming a filled ring converts it and takes the ring cursor from its
//! real write position ([`MuseCache::enable_speculative_buffer`]).

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use mlxcel_core::prefill_plan::{PrefillCaps, PrefillChunk, PrefillPlan, PrefillSplits};
use mlxcel_core::{MlxArray, UniquePtr};

use super::speculative::VerifyOutput;
use super::{MuseCache, MuseGlimmerTextModel, MuseGlimmerTextWrapper};

impl MuseGlimmerTextWrapper {
    /// Prefill `prompt` (`[1, L]`) on fresh burst `caches`, one forward per
    /// piece of the classic plan for `chunk` and the snapshot splits in
    /// `boundary`. Returns the last row's logits (`[1, 1, vocab]`) and the
    /// residual streams at `capture_layer_ids` for the newest `context_rows`
    /// prompt rows, or for every row with `None`. A caller that bounds the
    /// rows tells the drafter how many were left out
    /// ([`mlxcel_core::drafter::Drafter::skip_context`]).
    ///
    /// `cancel` is read before each piece, as classic decode reads it between
    /// its chunks: once it is set no further piece runs, and the result is
    /// `None`, with `caches` holding only part of the prompt.
    ///
    /// No tile padding: the speculative forward pads nothing.
    ///
    /// Used by: the server DFlash burst and window
    /// (`DFlashTargetModel::prefill_burst`) and the offline DFlash2 driver
    /// (`commands::generate_dflash_glimmer`).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_speculative_planned(
        &self,
        prompt: &MlxArray,
        caches: &mut [MuseCache],
        capture_layer_ids: &[usize],
        chunk: impl Into<PrefillChunk>,
        boundary: PrefillSplits,
        context_rows: Option<usize>,
        cancel: &AtomicBool,
    ) -> Option<VerifyOutput> {
        let length = mlxcel_core::array_shape(prompt)[1].max(0) as usize;
        let caps = PrefillCaps::for_model(self, false);
        let ranges = PrefillPlan::with_prefix(length, 0, boundary, chunk, caps).ranges();
        self.model.prefill_speculative_ranges(
            prompt,
            caches,
            capture_layer_ids,
            &ranges,
            context_rows,
            cancel,
        )
    }
}

impl MuseGlimmerTextModel {
    /// [`MuseGlimmerTextWrapper::prefill_speculative_planned`] over given
    /// `ranges`, which cover the prompt in order. Everything the result and
    /// the caches hold is evaluated on return.
    ///
    /// Used by: the wrapper above and the block arms of the exactness probes,
    /// so a probe measures caches prepared as a burst prepares them.
    pub(super) fn prefill_speculative_ranges(
        &self,
        prompt: &MlxArray,
        caches: &mut [MuseCache],
        capture_layer_ids: &[usize],
        ranges: &[Range<usize>],
        context_rows: Option<usize>,
        cancel: &AtomicBool,
    ) -> Option<VerifyOutput> {
        let length = ranges.last().map_or(0, |range| range.end);
        let first_captured = context_rows.map_or(0, |rows| length.saturating_sub(rows.max(1)));
        // Every sliding cache of a burst is armed alike.
        let buffer = caches
            .iter_mut()
            .map(MuseCache::take_speculative_buffer)
            .fold(0, i32::max);

        let mut parts: Vec<Vec<UniquePtr<MlxArray>>> =
            capture_layer_ids.iter().map(|_| Vec::new()).collect();
        let mut logits = None;
        for range in ranges {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let (start, end) = (range.start as i32, range.end as i32);
            let piece = mlxcel_core::utils::slice_axis(prompt, 1, start, end);
            // Rows of this piece the drafter reads.
            let from = first_captured.max(range.start);
            let capture: &[usize] = if from < range.end {
                capture_layer_ids
            } else {
                &[]
            };
            let out = self.forward_speculative(&piece, caches, capture, false);
            for (slot, hidden) in parts.iter_mut().zip(out.hidden_states) {
                slot.push(if from > range.start {
                    mlxcel_core::utils::slice_axis(&hidden, 1, from as i32 - start, end - start)
                } else {
                    hidden
                });
            }
            let newest = parts.iter().filter_map(|slot| slot.last());
            eval_with_caches(newest.chain([&out.logits]), caches);
            logits = Some(out.logits);
        }

        if buffer > 0 {
            self.enable_speculative_buffers(caches, buffer);
        }
        let hidden_states: Vec<UniquePtr<MlxArray>> = parts
            .into_iter()
            .map(|mut pieces| {
                if pieces.len() == 1 {
                    return pieces.remove(0);
                }
                let refs: Vec<&MlxArray> = pieces.iter().map(|piece| &**piece).collect();
                mlxcel_core::concatenate_many(&refs, 1)
            })
            .collect();
        eval_with_caches(hidden_states.iter(), caches);
        Some(VerifyOutput {
            logits: logits.expect("a prefill plan of a non-empty prompt has a piece"),
            hidden_states,
        })
    }
}

/// Evaluate `arrays` and the K/V of `caches`.
fn eval_with_caches<'a>(
    arrays: impl Iterator<Item = &'a UniquePtr<MlxArray>>,
    caches: &'a [MuseCache],
) {
    let rings = caches.iter().flat_map(|cache| match cache {
        MuseCache::Rotating(ring) => [ring.keys.as_ref(), ring.values.as_ref()],
        MuseCache::Standard(_) => [None, None],
    });
    let live: Vec<*const MlxArray> = arrays
        .chain(rings.flatten())
        .map(|array| &**array as *const MlxArray)
        .collect();
    // SAFETY: every pointer refers to an array the caller or `caches` keeps
    // borrowed for the duration of this call.
    unsafe { mlxcel_core::eval_all(&live) };
    for cache in caches {
        if let MuseCache::Standard(kv) = cache {
            kv.eval_state();
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Input length of every speculative forward on this thread that was not
    /// a verify block, for tests that pin the prefill's partition.
    static PREFILL_FORWARDS: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// A flag to set during the forward that brings the record to a length.
    static CANCEL_AT: std::cell::RefCell<Option<(usize, std::sync::Arc<AtomicBool>)>> =
        const { std::cell::RefCell::new(None) };
}

/// Record a forward of `rows` input rows.
#[cfg(test)]
pub(super) fn record_prefill_forward(rows: usize) {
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
#[cfg(test)]
pub(crate) fn cancel_during_prefill_forward(forward: usize, flag: std::sync::Arc<AtomicBool>) {
    CANCEL_AT.set(Some((forward, flag)));
}

/// The recorded lengths since the last call.
#[cfg(test)]
pub(crate) fn take_prefill_forwards() -> Vec<usize> {
    PREFILL_FORWARDS.take()
}

#[cfg(test)]
#[path = "muse_glimmer_prefill_tests.rs"]
mod tests;
