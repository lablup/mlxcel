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

//! The verify widths of a multi-request DFlash window, and the startup warm of
//! the exactness gates behind them (issues #4172 and #4260).
//!
//! A Muse Glimmer window loses rows as its requests finish, and its round
//! loop picks a width for whatever row count is left, so the gate answers per
//! row count: [`row_window_widths`] lists the widths that passed at each one.
//! The loop drafts at those widths and no other. The probes behind the gates
//! run a past-window draw that takes seconds on a 30B target, so they run once
//! at worker startup ([`warm_batched_dflash_gates`]) and the request path only
//! reads their memoized verdicts ([`row_window_widths`]): a window size the
//! warm did not cover declines to classic decode instead of stalling every
//! queued request behind a probe.

use crate::LoadedModel;
use crate::models::MuseGlimmerTextWrapper;
use crate::models::muse_glimmer::{batched_verify_widths, probed_verify_widths};

/// The Muse Glimmer decoder behind `model`, the one target that serves windows
/// of rows with separate caches.
pub(crate) fn row_window_target(model: &LoadedModel) -> Option<&MuseGlimmerTextWrapper> {
    match model {
        LoadedModel::MuseGlimmer(m) => Some(m),
        LoadedModel::MuseGlimmerVLM(m) => Some(&m.text),
        _ => None,
    }
}

/// The drafted widths `allows(rows, width)` passes for every row count up to
/// `max_rows` (index 0 is empty), `requested` being the burst's ceiling. One
/// row keeps the widths its own B = 1 burst picks from; more rows take
/// [`batched_verify_widths`]. `allows` answers `None` for an unmeasured width,
/// which declines like a failure.
fn exact_widths(
    max_rows: usize,
    requested: usize,
    mut allows: impl FnMut(usize, usize) -> Option<bool>,
) -> Vec<Vec<usize>> {
    (0..=max_rows)
        .map(|rows| {
            let candidates = match rows {
                0 => Vec::new(),
                1 => probed_verify_widths(requested),
                _ => batched_verify_widths(requested),
            };
            candidates
                .into_iter()
                .filter(|&width| width >= 2 && allows(rows, width) == Some(true))
                .collect()
        })
        .collect()
}

/// The widths a window of up to `max_rows` rows on `target` may draft at, per
/// live row count, from the memoized verdicts alone: this never runs a probe,
/// so the request path may ask it.
///
/// Used by: `dflash_rows::run_row_window` and [`batched_window_is_exact`].
pub(crate) fn row_window_widths(
    target: &MuseGlimmerTextWrapper,
    max_rows: usize,
    requested: u32,
) -> Vec<Vec<usize>> {
    exact_widths(max_rows, requested as usize, |rows, width| {
        target.dflash_batched_exactness_cached(rows, width)
    })
}

/// Whether a window of `rows` rows on `model` may draft at all under the
/// temperature-0 contract: some width passed at that row count on Muse
/// Glimmer (memoized verdicts only), the B = 1 gate at the requested ceiling
/// on every other family.
///
/// Used by: `speculative_burst::run_dflash_burst_batched` and the scheduler's
/// window routing.
pub(crate) fn batched_window_is_exact(model: &LoadedModel, rows: usize, requested: u32) -> bool {
    match row_window_target(model) {
        Some(target) => !row_window_widths(target, rows, requested)[rows].is_empty(),
        None => {
            super::speculative_burst::dflash_target_exactness_allows(
                model,
                requested as usize,
                false,
            ) == Some(true)
        }
    }
}

/// Run the exactness gates of every window size the worker can form
/// (`2..=max_batch_size` rows), drafted widths and the classic step the rows
/// share, so the request path finds a memoized verdict for each; log one line
/// per window size. A no-op unless `model` is Muse Glimmer with windows
/// enabled.
///
/// Used by: `BatchScheduler::with_speculative_dispatch` for a DFlash
/// dispatch whose drafter drafts batched.
pub(crate) fn warm_batched_dflash_gates(
    model: &LoadedModel,
    max_batch_size: usize,
    block_size: u32,
) {
    let Some(target) = row_window_target(model) else {
        return;
    };
    if !crate::models::muse_glimmer::batched_dflash_enabled() {
        return;
    }
    for rows in 2..=max_batch_size {
        let started = std::time::Instant::now();
        let widths: Vec<usize> = batched_verify_widths(block_size as usize)
            .into_iter()
            .filter(|&width| width >= 2 && target.dflash_batched_exactness_allows(rows, width))
            .collect();
        if widths.is_empty() {
            tracing::warn!(
                rows,
                requested_block_size = block_size,
                elapsed_ms = started.elapsed().as_millis() as u64,
                "DFlash window gate warmed: no width is exact at {rows} rows on this host; \
                 {rows}-row windows decline to classic decode"
            );
            continue;
        }
        let shared_step = target.dflash_batched_exactness_allows(rows, 1);
        tracing::info!(
            rows,
            requested_block_size = block_size,
            ?widths,
            shared_step,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "DFlash window gate warmed: {rows}-row windows draft at widths {widths:?}"
        );
    }
}

/// Drop the probe chains and prefilled caches the startup warm memoized on a Muse Glimmer target
/// (issue #4185) once every verdict it serves from is cached. A no-op on any
/// other model.
///
/// Used by: `BatchScheduler::with_speculative_dispatch` (after the Muse Glimmer
/// warm) and `BatchScheduler::release_startup_probe_buffers` (issue #4420).
pub(crate) fn release_probe_chains(model: &LoadedModel) {
    if let Some(target) = row_window_target(model) {
        target.release_probe_chains();
    }
}

#[cfg(test)]
#[path = "dflash_batched_width_tests.rs"]
mod tests;
