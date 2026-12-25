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

//! Acceptance-aware verify width for the B = 1 DFlash round loop (issue
//! #3410).
//!
//! A fixed verify width pays for rows the drafter rarely gets right. On
//! Inkling 2 Small an 8-row verify round costs about 120 ms against a 51 ms
//! decode step, because every extra row routes to its own experts; prose
//! emits 2.3 tokens per round there, so the drafter ran at 0.90x classic
//! decode while code (4.1 tokens per round) ran at 1.54x.
//!
//! [`ExpectedThroughputWidth`] picks each round's width `w` in `1..=ceiling`
//! that maximizes `E(w) / C(w)`:
//!
//! - `E(w)` is the expected number of tokens a `w`-row round emits:
//!   `1 + sum_{j < w} prod_{i <= j} p_i`, where `p_i` is the decayed
//!   estimate that draft `i` is accepted given drafts `1..i` were. A
//!   position with little evidence leans on the estimate of the position
//!   before it, so a width not tried lately is neither ruled out nor
//!   oversold.
//! - `C(w)` is the measured round time at `w` (an exponential average), or
//!   a linear interpolation between the nearest measured widths.
//!
//! Width 1 is a classic decode step: no draft, a one-row verify. The policy
//! falls back to it when no draft width pays for itself; the round loop then
//! runs [`ExpectedThroughputWidth::classic_run_len`] steps back to back,
//! pipelined like classic decode (`super::classic_steps`), and the policy
//! re-tries drafting after [`PROBE_AFTER_CLASSIC`] classic steps so a run
//! that turns repetitive (code after prose) gets the drafter back.
//!
//! The MTP round loop reuses the policy for first-generation Inkling
//! (issue #3425, `crate::speculative::mtp::classic_fallback`). There a
//! drafted round costs about 1.6 decode steps and a re-try is a full drafted
//! round, so it asks for [`ExpectedThroughputWidth::with_probe_backoff`]: each
//! re-try that loses doubles the classic run before the next one, up to a
//! cap, and a re-try that wins resets it. Without the call the period stays
//! [`PROBE_AFTER_CLASSIC`], which is what the DFlash round loop runs.
//!
//! It runs only for a target that declares
//! [`super::round_loop::SpeculativeTarget::exact_at_every_verify_width`]: a
//! block of any width up to the requested one, a single row included,
//! must reproduce that many decode steps bit for bit, because the
//! exactness probe ran at the requested width only.
//!
//! A target whose gate measured a list of widths instead (Muse Glimmer,
//! issue #4260, [`super::round_loop::SpeculativeTarget::adapts_over_probed_widths`])
//! gets [`ExpectedThroughputWidth::over_widths`]: the same comparison with
//! the drafted candidates restricted to that list, starting at the drafter's
//! own depth instead of the ceiling. The batched round loop over per-row
//! caches (`super::round_loop_rows`) runs that same policy on the counts and
//! round times of the whole window.
//!
//! That policy can also repeat a drafted round that paid
//! ([`ExpectedThroughputWidth::repeating_paying_rounds`], issue #4400, which
//! the B = 1 round loop asks for off Metal, where it was measured). A
//! drafter's accepts come in runs: on Qwen4-35B-A3B at width 3, 13 of 24
//! drafted rounds of one answer accepted every draft and 8 accepted none, so
//! the last round says more about the next one than a decayed average does.
//! A round whose own tokens beat classic decode by [`REPEAT_MARGIN`] over
//! the running cost of its width is therefore followed by another drafted
//! round, whatever the average says. Without the rule the average needed
//! several paying re-tries in a row to recover while each one counted as
//! lost: that answer ran 202 of its 255 tokens as classic steps although its
//! drafted rounds emitted a token every 23.6 ms against a 27.5 ms step. A
//! re-try still counts as won, and resets the classic run before the next
//! one, only when the averages ask for the following drafted round: a run
//! that merely repeats paying rounds leaves the backoff where it was, and it
//! doubles when the run ends in classic steps, so prose is not re-tried more
//! often for an occasional round that lands.

/// Kill switch: `0` (or `false`/`off`/`no`) keeps the requested width every
/// round, as before issue #3410. Read once per run.
pub const ADAPTIVE_WIDTH_ENV: &str = "MLXCEL_DFLASH_ADAPTIVE_WIDTH";

/// Pure decision behind [`adaptive_width_enabled`]: unset or any other value
/// is on.
pub(crate) fn adaptive_width_enabled_from(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Whether [`ADAPTIVE_WIDTH_ENV`] leaves the policy on.
pub(crate) fn adaptive_width_enabled() -> bool {
    adaptive_width_enabled_from(std::env::var(ADAPTIVE_WIDTH_ENV).ok().as_deref())
}

/// Per drafted round, every acceptance count is multiplied by this, so the
/// estimate follows the last ten or so rounds (prose and code differ by 2x
/// in acceptance inside one answer).
const DECAY: f64 = 0.9;
/// Prior acceptance of the first draft position.
const PRIOR_FIRST: f64 = 0.5;
/// Pseudo-count of the prior; deeper positions shrink toward the estimate of
/// the position before them.
const PRIOR_WEIGHT: f64 = 2.0;
/// Weight of a new round-time sample in a width's running cost.
const COST_ALPHA: f64 = 0.3;
/// Classic steps after which the policy drafts once more to refresh its
/// acceptance estimate.
pub(crate) const PROBE_AFTER_CLASSIC: usize = 8;
/// Classic steps [`ExpectedThroughputWidth::over_widths`] runs to measure the
/// decode step the first time.
const CLASSIC_MEASURE_STEPS: usize = 3;
/// How far a drafted round's own tokens must beat classic decode over the
/// cost of its width to be repeated. On Qwen4-35B-A3B (GB10) a width-3 round
/// costs 1.9 to 2.1 steps, so only a round that lands both drafts qualifies,
/// and a width-2 round (about 1.5 steps) qualifies when its draft lands.
const REPEAT_MARGIN: f64 = 1.1;
/// Cap on the classic run between two re-tries for
/// [`ExpectedThroughputWidth::over_widths`].
const OVER_WIDTHS_PROBE_CAP: usize = 64;

/// The width chooser. Owned by one `DFlashGenerator::run`.
#[derive(Debug, Clone)]
pub(crate) struct ExpectedThroughputWidth {
    ceiling: usize,
    /// Decayed rounds in which draft position `j + 1` was compared.
    tried: Vec<f64>,
    /// Decayed rounds in which draft position `j + 1` was accepted.
    hit: Vec<f64>,
    /// Running round time per width (`cost[w - 1]`), ms.
    cost: Vec<Option<f64>>,
    /// Rounds run at each width (`rounds_at[w - 1]`), for the run summary.
    rounds_at: Vec<usize>,
    classic_streak: usize,
    /// Classic steps before the next re-try of the drafter.
    probe_after: usize,
    /// Largest `probe_after` the backoff may reach; equal to
    /// [`PROBE_AFTER_CLASSIC`] (no backoff) unless
    /// [`Self::with_probe_backoff`] raised it.
    probe_after_cap: usize,
    /// The last drafted round was a re-try after a classic run, so the next
    /// decision tells whether it won.
    probing: bool,
    /// The drafted widths [`Self::decide`] may pick, ascending; `None` is
    /// every width up to the ceiling.
    drafted: Option<Vec<usize>>,
    /// The width measured first: the ceiling, or the drafter's own depth
    /// under [`Self::over_widths`].
    start: usize,
    /// Draft again after a drafted round that paid
    /// ([`Self::repeating_paying_rounds`]).
    repeat_paid: bool,
    /// The last round was drafted and its own tokens beat classic decode over
    /// the running cost of its width.
    last_paid: bool,
}

impl ExpectedThroughputWidth {
    pub(crate) fn new(ceiling: usize) -> Self {
        let ceiling = ceiling.max(1);
        Self {
            ceiling,
            tried: vec![0.0; ceiling - 1],
            hit: vec![0.0; ceiling - 1],
            cost: vec![None; ceiling],
            rounds_at: vec![0; ceiling],
            classic_streak: 0,
            probe_after: PROBE_AFTER_CLASSIC,
            probe_after_cap: PROBE_AFTER_CLASSIC,
            probing: false,
            drafted: None,
            start: ceiling,
            repeat_paid: false,
            last_paid: false,
        }
    }

    /// The policy over an explicit list of drafted widths (issue #4260):
    /// `widths` are the ones the target's exactness gate measured, and width
    /// 1 (a classic step) is always a candidate. `start` is the width to
    /// measure first, lowered to the widest candidate at or below it.
    ///
    /// Three things follow from not starting at the ceiling. A width wider
    /// than every measured one is costed by extending the line through the
    /// two widest measured widths, not by assuming it is free. The first
    /// classic run is only long enough to time a step. And re-tries back off
    /// ([`Self::with_probe_backoff`]), because a drafted round here costs
    /// more than a step.
    pub(crate) fn over_widths(widths: &[usize], start: usize) -> Self {
        let mut drafted: Vec<usize> = widths.iter().copied().filter(|&w| w > 1).collect();
        drafted.sort_unstable();
        drafted.dedup();
        let ceiling = drafted.last().copied().unwrap_or(1);
        let start = drafted
            .iter()
            .rev()
            .find(|&&w| w <= start)
            .or(drafted.first())
            .copied()
            .unwrap_or(1);
        Self {
            drafted: Some(drafted),
            start,
            ..Self::new(ceiling).with_probe_backoff(OVER_WIDTHS_PROBE_CAP)
        }
    }

    /// Follow a drafted round that paid with another one (issue #4400, see
    /// the module documentation), and count a re-try as won only when the
    /// averages ask for the round after it.
    #[must_use]
    pub(crate) fn repeating_paying_rounds(mut self) -> Self {
        self.repeat_paid = true;
        self
    }

    /// Start from the acceptance another policy measured: a row window whose
    /// row count changed measures its round costs again, but its drafter is
    /// the same one on the same texts.
    #[must_use]
    pub(crate) fn with_acceptance_of(mut self, other: &Self) -> Self {
        for (mine, theirs) in [(&mut self.tried, &other.tried), (&mut self.hit, &other.hit)] {
            let shared = mine.len().min(theirs.len());
            mine[..shared].copy_from_slice(&theirs[..shared]);
        }
        self
    }

    /// The width measured first, which a loop that does not adapt holds.
    pub(crate) fn start_width(&self) -> usize {
        self.start
    }

    /// Whether [`Self::decide`] may draft at `width`.
    fn may_draft_at(&self, width: usize) -> bool {
        width > 1
            && self
                .drafted
                .as_ref()
                .is_none_or(|widths| widths.contains(&width))
    }

    /// Let a re-try that loses double the classic run before the next one,
    /// up to `cap` classic steps (a re-try that wins resets the run to
    /// [`PROBE_AFTER_CLASSIC`]). A `cap` at or below that period keeps the
    /// fixed period.
    #[must_use]
    pub(crate) fn with_probe_backoff(mut self, cap: usize) -> Self {
        self.probe_after_cap = cap.max(PROBE_AFTER_CLASSIC);
        self
    }

    /// Classic steps the policy now runs before it re-tries the drafter.
    pub(crate) fn probe_period(&self) -> usize {
        self.probe_after
    }

    /// `p_j` for draft positions `1..ceiling`.
    pub(crate) fn acceptance(&self) -> Vec<f64> {
        let mut previous = PRIOR_FIRST;
        self.tried
            .iter()
            .zip(&self.hit)
            .map(|(&tried, &hit)| {
                let p = (hit + PRIOR_WEIGHT * previous) / (tried + PRIOR_WEIGHT);
                previous = p;
                p
            })
            .collect()
    }

    /// Expected tokens a `width`-row round emits.
    pub(crate) fn expected_emitted(&self, width: usize) -> f64 {
        let mut chain = 1.0;
        let mut total = 1.0;
        for p in self.acceptance().into_iter().take(width.saturating_sub(1)) {
            chain *= p;
            total += chain;
        }
        total
    }

    /// Measured or interpolated round time at `width`, ms.
    pub(crate) fn cost_estimate(&self, width: usize) -> Option<f64> {
        if width == 0 || width > self.ceiling {
            return None;
        }
        if let Some(cost) = self.cost[width - 1] {
            return Some(cost);
        }
        let measured = |w: usize| self.cost[w - 1].map(|c| (w, c));
        let below = (1..width).rev().find_map(measured);
        let above = (width + 1..=self.ceiling).find_map(measured);
        match (below, above) {
            (Some((lo, c_lo)), Some((hi, c_hi))) => {
                Some(c_lo + (c_hi - c_lo) * (width - lo) as f64 / (hi - lo) as f64)
            }
            (Some((lo, c_lo)), None) if self.drafted.is_some() => {
                // Nothing wider was measured: extend the line through the two
                // widest measured widths, never downwards.
                let slope = (1..lo)
                    .rev()
                    .find_map(measured)
                    .map_or(0.0, |(w, c)| (c_lo - c) / (lo - w) as f64);
                Some(c_lo + slope.max(0.0) * (width - lo) as f64)
            }
            (Some((_, c)), None) | (None, Some((_, c))) => Some(c),
            (None, None) => None,
        }
    }

    fn best_in(&self, widths: impl Iterator<Item = usize>) -> Option<usize> {
        widths
            .filter_map(|w| Some((w, self.expected_emitted(w) / self.cost_estimate(w)?)))
            .fold(None, |best: Option<(usize, f64)>, (w, rate)| match best {
                Some((_, best_rate)) if best_rate >= rate => best,
                _ => Some((w, rate)),
            })
            .map(|(w, _)| w)
    }

    /// The width of the next round, at most `remaining_budget` (which
    /// counts the bonus position, as the round loop passes it).
    pub(crate) fn decide(&self, remaining_budget: usize) -> usize {
        let cap = self.ceiling.min(remaining_budget);
        if cap <= 1 {
            return cap;
        }
        // The widest candidate the budget leaves room for; none is a budget
        // below every measured width, which classic steps finish.
        let Some(widest) = (2..=cap).rev().find(|&w| self.may_draft_at(w)) else {
            return 1;
        };
        // Measure the starting width (past its warm-up round), then one
        // classic step, before comparing.
        if self.cost[self.start - 1].is_none() {
            return widest.min(self.start);
        }
        if self.cost[0].is_none() {
            return 1;
        }
        let drafted = (2..=cap).filter(|&w| self.may_draft_at(w));
        if self.classic_streak >= self.probe_after || (self.repeat_paid && self.last_paid) {
            return self.best_in(drafted).unwrap_or(widest);
        }
        self.best_in(std::iter::once(1).chain(drafted))
            .unwrap_or(widest)
    }

    /// `width:rounds@cost_ms` for every width run, then the acceptance
    /// estimates: the debug line the round loop logs at the end of a run.
    pub(crate) fn summary(&self) -> String {
        let widths: Vec<String> = (1..=self.ceiling)
            .filter(|&w| self.rounds_at[w - 1] > 0)
            .map(|w| {
                let cost = self.cost[w - 1].map_or("-".to_string(), |c| format!("{c:.1}"));
                format!("{w}:{}@{cost}", self.rounds_at[w - 1])
            })
            .collect();
        let accept: Vec<String> = self
            .acceptance()
            .iter()
            .map(|p| format!("{p:.2}"))
            .collect();
        format!(
            "widths [{}] acceptance [{}]",
            widths.join(" "),
            accept.join(" ")
        )
    }

    /// Whether a classic step has been timed, so [`Self::decide`] compares
    /// drafted rounds against a measured step and not an interpolated one.
    ///
    /// Used by: the round loop's classic handoff (issue #4421), which keeps
    /// the first classic run of a policy in the loop for that measurement.
    pub(crate) fn classic_step_measured(&self) -> bool {
        self.cost[0].is_some()
    }

    /// How many classic steps the round loop should run back to back once
    /// [`Self::decide`] picked width 1: up to the next re-try of the drafter.
    pub(crate) fn classic_run_len(&self) -> usize {
        if self.drafted.is_some() && self.cost[0].is_none() {
            return CLASSIC_MEASURE_STEPS;
        }
        self.probe_after.saturating_sub(self.classic_streak).max(1)
    }

    /// The cost sample of a classic run: the time of one step, from the run's
    /// `elapsed_ms` and its steady time per step (`None` for one step).
    ///
    /// The steady time starts at the first read-back, when the pipelined
    /// second step is already under way, so a run of a few steps reads low: 17
    /// ms for a 29 ms Glimmer step over three steps, enough to drop a drafter
    /// that pays. [`Self::over_widths`] measures its first classic run over
    /// that few, so it takes the elapsed time per step: the device is idle
    /// before and after a run, as it is around a drafted round. The policy
    /// over every width runs eight or more and keeps the steady time.
    pub(crate) fn classic_cost_sample(
        &self,
        steps: usize,
        elapsed_ms: f64,
        steady_ms: Option<f64>,
    ) -> Option<f64> {
        if self.drafted.is_some() {
            (steps > 0).then(|| elapsed_ms / steps as f64)
        } else {
            steady_ms
        }
    }

    /// Feed `steps` classic steps run back to back, at `step_ms` each when
    /// measured ([`Self::classic_cost_sample`]).
    pub(crate) fn record_classic_steps(&mut self, steps: usize, step_ms: Option<f64>) {
        if steps == 0 {
            return;
        }
        if std::mem::take(&mut self.probing) {
            // The re-try lost: classic decode came straight back.
            self.probe_after = (self.probe_after * 2).min(self.probe_after_cap);
        }
        self.last_paid = false;
        self.rounds_at[0] += steps;
        self.classic_streak += steps;
        if let Some(ms) = step_ms.filter(|&ms| ms > 0.0) {
            self.add_cost_sample(1, ms);
        }
    }

    fn add_cost_sample(&mut self, width: usize, round_ms: f64) {
        let slot = &mut self.cost[width - 1];
        *slot = Some(match *slot {
            Some(old) => old + COST_ALPHA * (round_ms - old),
            None => round_ms,
        });
    }

    /// Feed one completed round: its width, the drafts it accepted and its
    /// wall time. The first round at each drafted width is not a cost
    /// sample: it compiles that width's kernels (the row-invariant matvec
    /// is specialized by row count), which measured 230 to 260 ms against
    /// 80 ms steady on Inkling 2 Small. A width-1 round is one classic step.
    pub(crate) fn record_round(&mut self, width: usize, accepted: usize, round_ms: f64) {
        self.record_rows(width, &[accepted], round_ms);
    }

    /// [`Self::record_round`] for one round over several rows: every row's
    /// accept count is evidence about the drafter, and `round_ms` is the time
    /// of the whole round. `E(w) / C(w)` then ranks widths by tokens per row
    /// per millisecond, which ranks them by the window's throughput too, as
    /// long as every sample comes from one row count.
    pub(crate) fn record_rows(&mut self, width: usize, accepted: &[usize], round_ms: f64) {
        if width == 0 || width > self.ceiling {
            return;
        }
        if width == 1 {
            self.record_classic_steps(1, Some(round_ms));
            return;
        }
        self.rounds_at[width - 1] += 1;
        if self.probing && (!self.repeat_paid || self.average_drafts()) {
            // A second drafted round the average asked for: the re-try won.
            // One that only repeats a paying round leaves the question open
            // until the run ends.
            self.probing = false;
            self.probe_after = PROBE_AFTER_CLASSIC;
        }
        self.probing |= self.classic_streak >= self.probe_after;
        self.classic_streak = 0;
        for value in self.tried.iter_mut().chain(self.hit.iter_mut()) {
            *value *= DECAY;
        }
        for &accepted in accepted {
            let compared = (accepted + 1).min(width - 1);
            for tried in &mut self.tried[..compared] {
                *tried += 1.0;
            }
            for hit in &mut self.hit[..accepted.min(width - 1)] {
                *hit += 1.0;
            }
        }
        if self.rounds_at[width - 1] > 1 && round_ms > 0.0 {
            self.add_cost_sample(width, round_ms);
        }
        self.last_paid = self.round_paid(width, accepted);
    }

    /// Whether a `width`-row round that accepted `accepted` drafts per row
    /// emitted more tokens per row than classic decode does over the running
    /// cost of that width. The running cost, not the round's own time: one
    /// slow round on a busy host must not end a run of accepts. `false` until
    /// both costs are measured.
    fn round_paid(&self, width: usize, accepted: &[usize]) -> bool {
        let (Some(step_ms), Some(round_ms)) = (self.cost[0], self.cost[width - 1]) else {
            return false;
        };
        if accepted.is_empty() {
            return false;
        }
        let emitted: usize = accepted.iter().map(|&a| a.min(width - 1) + 1).sum();
        emitted as f64 / accepted.len() as f64 * step_ms > REPEAT_MARGIN * round_ms
    }

    /// Whether the averages alone, without the repeat of a paying round,
    /// pick a drafted width over a classic step.
    fn average_drafts(&self) -> bool {
        let drafted = (2..=self.ceiling).filter(|&w| self.may_draft_at(w));
        self.best_in(std::iter::once(1).chain(drafted))
            .is_none_or(|w| w > 1)
    }
}

#[cfg(test)]
#[path = "width_policy_tests.rs"]
mod tests;
