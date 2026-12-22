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

//! The verify width of a batched DFlash window, and the startup warm of the
//! exactness gates behind it (issue #4172).
//!
//! A batched window settles on one ceiling width, but its round loop narrows
//! the block near the end of the emission budget, so every width from 2 up
//! to the ceiling has to pass the gates, not only the ceiling. The probes
//! behind those gates run a past-window draw that takes seconds on a 30B
//! target, so they run once at worker startup ([`warm_batched_dflash_gates`])
//! and the request path only reads their memoized verdicts
//! ([`GateMode::CachedOnly`]): a window size the warm did not cover declines
//! to classic decode instead of stalling every queued request behind a probe.

use super::dflash_target::DFlashTargetModel;
use crate::LoadedModel;
use crate::models::MuseGlimmerTextWrapper;

/// Whether a width lookup may run a probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GateMode {
    /// Run (and memoize) any probe that has no verdict yet: worker startup.
    Probe,
    /// Read memoized verdicts only; an unmeasured width counts as declined.
    CachedOnly,
}

/// The widest of `widths` such that every width from 2 up to it passes
/// `allows`, or `None` when even the narrowest candidate fails. `allows`
/// answers `None` for an unmeasured width, which declines like a failure.
///
/// A width the round loop can narrow to that failed its probe would run
/// unprobed under a wider ceiling, so a failure at `w` caps the window
/// below `w` even when wider widths pass.
pub(crate) fn widest_exact_width(
    widths: &[usize],
    mut allows: impl FnMut(usize) -> Option<bool>,
) -> Option<usize> {
    let ceiling = widths.iter().copied().max()?;
    let mut exact_through = 1;
    for width in 2..=ceiling {
        if allows(width) != Some(true) {
            break;
        }
        exact_through = width;
    }
    widths
        .iter()
        .copied()
        .filter(|&width| width >= 2 && width <= exact_through)
        .max()
}

/// The verify width a window of `batch` rows on `model` runs at, from
/// [`DFlashTargetModel::batched_verify_widths`] under [`widest_exact_width`],
/// or `None` when no width qualifies (or no DFlash-family drafter can drive
/// `model`). Only Muse Glimmer offers more than one width; every other family
/// answers with its B = 1 gate at the requested ceiling.
///
/// Used by: `speculative_burst::run_dflash_burst_batched` and the scheduler's
/// window routing (both [`GateMode::CachedOnly`]), and
/// [`warm_batched_dflash_gates`] ([`GateMode::Probe`]).
pub(crate) fn batched_exact_width_for(
    model: &LoadedModel,
    batch: usize,
    requested: u32,
    mode: GateMode,
) -> Option<u32> {
    let widths =
        <MuseGlimmerTextWrapper as DFlashTargetModel>::batched_verify_widths(requested as usize);
    let width = match model {
        LoadedModel::MuseGlimmerVLM(m) => widest_exact_width(&widths, |w| match mode {
            GateMode::Probe => Some(m.batched_exactness_allows(batch, w)),
            GateMode::CachedOnly => m.text.dflash_batched_exactness_cached(batch, w),
        }),
        LoadedModel::MuseGlimmer(m) => widest_exact_width(&widths, |w| match mode {
            GateMode::Probe => Some(m.batched_exactness_allows(batch, w)),
            GateMode::CachedOnly => m.dflash_batched_exactness_cached(batch, w),
        }),
        _ => {
            return (super::speculative_burst::dflash_target_exactness_allows(
                model,
                requested as usize,
                false,
            ) == Some(true))
            .then_some(requested);
        }
    };
    width.map(|w| w as u32)
}

/// Run the batched exactness gates of every window size the worker can form
/// (`2..=max_batch_size` rows) at `block_size`, so the request path finds a
/// memoized verdict for each, and log one verdict line per window size. A
/// no-op unless `model` is Muse Glimmer with batched windows enabled.
///
/// Used by: `BatchScheduler::with_speculative_dispatch` for a DFlash
/// dispatch whose drafter drafts batched.
pub(crate) fn warm_batched_dflash_gates(
    model: &LoadedModel,
    max_batch_size: usize,
    block_size: u32,
) {
    if !matches!(
        model,
        LoadedModel::MuseGlimmer(_) | LoadedModel::MuseGlimmerVLM(_)
    ) || !crate::models::muse_glimmer::batched_dflash_enabled()
    {
        return;
    }
    for batch in 2..=max_batch_size {
        let started = std::time::Instant::now();
        match batched_exact_width_for(model, batch, block_size, GateMode::Probe) {
            Some(width) => tracing::info!(
                batch,
                requested_block_size = block_size,
                width,
                elapsed_ms = started.elapsed().as_millis() as u64,
                "DFlash batched window gate warmed: {batch}-row windows verify at width {width}"
            ),
            None => tracing::warn!(
                batch,
                requested_block_size = block_size,
                elapsed_ms = started.elapsed().as_millis() as u64,
                "DFlash batched window gate warmed: no width is exact at {batch} rows on this \
                 host; {batch}-row windows decline to classic decode"
            ),
        }
    }
}

/// Drop the probe chains the startup warm memoized on a Muse Glimmer target
/// (issue #4185) once every verdict it serves from is cached. A no-op on any
/// other model.
///
/// Used by: `BatchScheduler::with_speculative_dispatch`.
pub(crate) fn release_probe_chains(model: &LoadedModel) {
    match model {
        LoadedModel::MuseGlimmer(m) => m.release_probe_chains(),
        LoadedModel::MuseGlimmerVLM(m) => m.text.release_probe_chains(),
        _ => {}
    }
}

#[cfg(test)]
#[path = "dflash_batched_width_tests.rs"]
mod tests;
