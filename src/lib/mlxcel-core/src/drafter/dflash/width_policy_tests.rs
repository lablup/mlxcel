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

use super::*;

/// Inkling 2 Small's measured shape (issue #3410): a 51 ms decode step and
/// about 9 ms per extra verify row plus 13 ms of drafting.
fn small_cost(width: usize) -> f64 {
    if width == 1 {
        51.0
    } else {
        64.0 + 8.0 * (width - 1) as f64
    }
}

/// Drive the policy against a drafter whose draft `j` is accepted, given the
/// ones before it, exactly when `accepts(round, j)` holds.
fn drive(
    policy: &mut ExpectedThroughputWidth,
    rounds: usize,
    accepts: impl Fn(usize, usize) -> bool,
) -> Vec<usize> {
    (0..rounds)
        .map(|round| {
            let width = policy.decide(1000);
            let accepted = (1..width).take_while(|&j| accepts(round, j)).count();
            policy.record_round(width, accepted, small_cost(width));
            width
        })
        .collect()
}

#[test]
fn the_kill_switch_parses_like_the_other_inkling_switches() {
    assert!(adaptive_width_enabled_from(None));
    assert!(adaptive_width_enabled_from(Some("1")));
    for off in ["0", "false", "OFF", " no "] {
        assert!(!adaptive_width_enabled_from(Some(off)), "{off}");
    }
}

#[test]
fn it_measures_the_requested_width_then_a_classic_step() {
    let mut policy = ExpectedThroughputWidth::new(8);
    let widths = drive(&mut policy, 3, |_, _| false);
    assert_eq!(
        widths,
        [8, 8, 1],
        "warm-up round, cost sample, classic sample"
    );
}

#[test]
fn a_losing_drafter_falls_back_to_classic_decode_and_is_retried() {
    let mut policy = ExpectedThroughputWidth::new(8);
    // Nothing is ever accepted: every draft round costs more than a decode
    // step and emits the same one token.
    let widths = drive(&mut policy, 60, |_, _| false);
    let tail = &widths[10..];
    let classic = tail.iter().filter(|&&w| w == 1).count();
    assert!(
        classic * 10 >= tail.len() * 8,
        "mostly classic steps: {widths:?}"
    );
    // Every streak of classic steps ends in a draft round within the probe
    // period, so a drafter that starts winning is noticed.
    let mut streak = 0;
    for &width in tail {
        streak = if width == 1 { streak + 1 } else { 0 };
        assert!(streak <= PROBE_AFTER_CLASSIC, "{widths:?}");
    }
    assert!(tail.iter().any(|&w| w > 1), "the drafter is re-tried");
}

#[test]
fn a_strong_drafter_keeps_a_wide_block() {
    let mut policy = ExpectedThroughputWidth::new(8);
    let widths = drive(&mut policy, 40, |_, _| true);
    assert!(
        widths[10..].iter().all(|&w| w == 8),
        "full accepts keep the ceiling: {widths:?}"
    );
}

#[test]
fn a_middling_drafter_settles_between_classic_and_the_ceiling() {
    let mut policy = ExpectedThroughputWidth::new(8);
    // Prose-like: the first two drafts usually land, the rest rarely.
    let widths = drive(&mut policy, 80, |round, j| match j {
        1 => round % 5 != 0,
        2 => round % 3 != 0,
        _ => false,
    });
    let settled = &widths[40..];
    assert!(
        settled.iter().all(|&w| (2..8).contains(&w)),
        "a narrow block beats both classic and the full block: {widths:?}"
    );
    let mean = |w: usize| policy.expected_emitted(w) / small_cost(w);
    let chosen = policy.decide(1000);
    assert!(mean(chosen) > mean(1) && mean(chosen) > mean(8));
}

#[test]
fn the_budget_caps_the_width() {
    let mut policy = ExpectedThroughputWidth::new(8);
    drive(&mut policy, 20, |_, _| true);
    assert_eq!(policy.decide(3), 3);
    assert_eq!(policy.decide(1), 1);
}

#[test]
fn unmeasured_widths_interpolate_between_measured_neighbours() {
    let mut policy = ExpectedThroughputWidth::new(8);
    policy.record_round(8, 7, 999.0); // warm-up round: not a cost sample
    assert_eq!(policy.cost_estimate(8), None);
    policy.record_round(8, 7, 120.0);
    policy.record_round(1, 0, 50.0);
    assert_eq!(policy.cost_estimate(1), Some(50.0));
    assert_eq!(policy.cost_estimate(8), Some(120.0));
    assert!((policy.cost_estimate(4).unwrap() - 80.0).abs() < 1e-9);
    assert_eq!(policy.cost_estimate(0), None);
    assert_eq!(policy.cost_estimate(9), None);
}

#[test]
fn acceptance_estimates_follow_the_evidence() {
    let mut policy = ExpectedThroughputWidth::new(4);
    let prior = policy.acceptance();
    assert!(prior.iter().all(|&p| (p - PRIOR_FIRST).abs() < 1e-12));
    assert!((policy.expected_emitted(1) - 1.0).abs() < 1e-12);
    for _ in 0..30 {
        policy.record_round(4, 1, 10.0);
    }
    let p = policy.acceptance();
    assert!(p[0] > 0.9, "draft 1 always lands: {p:?}");
    // The prior keeps a little weight against about ten decayed rounds.
    assert!(p[1] < 0.2, "draft 2 never does: {p:?}");
    // Draft 3 was never compared, so it inherits draft 2's estimate.
    assert!((p[2] - p[1]).abs() < 1e-9, "{p:?}");
}

/// Issue #3410 on Small: the first round at a new width compiles its kernels
/// (250 ms against 80 steady). That sample must not stand for the width, or
/// the policy never comes back to it.
#[test]
fn the_first_round_at_each_width_is_not_a_cost_sample() {
    let mut policy = ExpectedThroughputWidth::new(8);
    policy.record_round(8, 7, 260.0);
    policy.record_round(8, 7, 120.0);
    policy.record_round(3, 2, 250.0);
    assert!(policy.summary().contains("3:1@-"), "{}", policy.summary());
    policy.record_round(3, 2, 80.0);
    assert!(
        policy.summary().contains("3:2@80.0"),
        "{}",
        policy.summary()
    );
    assert!(
        policy.summary().contains("8:2@120.0"),
        "{}",
        policy.summary()
    );
}

/// A run of pipelined classic steps counts every step toward the re-try
/// period and takes one steady per-step sample for width 1.
#[test]
fn a_classic_run_ends_at_the_next_draft_retry() {
    let mut policy = ExpectedThroughputWidth::new(8);
    assert_eq!(policy.classic_run_len(), PROBE_AFTER_CLASSIC);
    policy.record_classic_steps(3, Some(48.0));
    assert_eq!(policy.classic_run_len(), PROBE_AFTER_CLASSIC - 3);
    assert!(
        policy.summary().contains("1:3@48.0"),
        "{}",
        policy.summary()
    );
    policy.record_classic_steps(1, None);
    assert!(
        policy.summary().contains("1:4@48.0"),
        "{}",
        policy.summary()
    );
    policy.record_classic_steps(PROBE_AFTER_CLASSIC, None);
    assert_eq!(policy.classic_run_len(), 1, "never zero");
    policy.record_round(4, 0, 90.0);
    assert_eq!(policy.classic_run_len(), PROBE_AFTER_CLASSIC);
}

/// Lengths of the runs of classic steps in `widths`.
fn classic_streaks(widths: &[usize]) -> Vec<usize> {
    widths
        .split(|&w| w > 1)
        .map(<[usize]>::len)
        .filter(|&n| n > 0)
        .collect()
}

/// Issue #3425: with a backoff cap, each re-try that loses doubles the next
/// classic run up to the cap; without one the period stays fixed, as the
/// DFlash round loop runs it.
#[test]
fn a_probe_backoff_doubles_the_classic_run_after_each_lost_retry() {
    let mut fixed = ExpectedThroughputWidth::new(4);
    let streaks = classic_streaks(&drive(&mut fixed, 200, |_, _| false));
    assert!(
        streaks[1..streaks.len() - 1]
            .iter()
            .all(|&n| n == PROBE_AFTER_CLASSIC),
        "{streaks:?}"
    );

    let mut backoff = ExpectedThroughputWidth::new(4).with_probe_backoff(64);
    let streaks = classic_streaks(&drive(&mut backoff, 400, |_, _| false));
    // Every complete run is at least as long as the one before it (the
    // last run is cut off by the end of the drive).
    assert!(
        streaks[..streaks.len() - 1]
            .windows(2)
            .all(|pair| pair[1] >= pair[0]),
        "{streaks:?}"
    );
    assert!(streaks.contains(&64), "reaches the cap: {streaks:?}");
    assert!(streaks.iter().all(|&n| n <= 64), "{streaks:?}");
    assert_eq!(backoff.probe_period(), 64);
}

/// A re-try that wins resets the period, so a drafter that starts landing
/// (code after prose) is re-tried at the base period again.
#[test]
fn a_winning_retry_resets_the_probe_period() {
    let mut policy = ExpectedThroughputWidth::new(4).with_probe_backoff(64);
    drive(&mut policy, 300, |_, _| false);
    assert!(policy.probe_period() > PROBE_AFTER_CLASSIC);
    // Full accepts at 3 ms a round beat a 51 ms step only once the estimate
    // catches up, so drive with a cheap round instead of `small_cost`.
    for _ in 0..400 {
        let width = policy.decide(1000);
        let accepted = width - 1;
        let cost = if width == 1 { 51.0 } else { 20.0 };
        policy.record_round(width, accepted, cost);
    }
    assert_eq!(policy.probe_period(), PROBE_AFTER_CLASSIC);
    assert!(policy.decide(1000) > 1);
}

/// Muse Glimmer 1.0 on an M3 Ultra (issue #4260): a one-row step on the
/// verify kernel, then the drafted rounds at the two probed widths.
fn glimmer_cost(width: usize) -> f64 {
    match width {
        1 => 33.2,
        4 => 40.0,
        16 => 62.0,
        other => panic!("width {other} was never probed"),
    }
}

fn drive_over_widths(
    policy: &mut ExpectedThroughputWidth,
    rounds: usize,
    cost: impl Fn(usize) -> f64,
    accepts: impl Fn(usize) -> bool,
) -> Vec<usize> {
    (0..rounds)
        .map(|_| {
            let width = policy.decide(1000);
            if width == 1 {
                let steps = policy.classic_run_len();
                policy.record_classic_steps(steps, Some(cost(1)));
            } else {
                let accepted = (1..width).take_while(|&j| accepts(j)).count();
                policy.record_round(width, accepted, cost(width));
            }
            width
        })
        .collect()
}

#[test]
fn over_widths_starts_at_the_depth_and_never_leaves_the_list() {
    let mut policy = ExpectedThroughputWidth::over_widths(&[4, 16], 4);
    assert_eq!(policy.classic_run_len(), CLASSIC_MEASURE_STEPS);
    let widths = drive_over_widths(&mut policy, 60, glimmer_cost, |_| true);
    assert_eq!(widths[..3], [4, 4, 1], "warm-up, cost sample, classic run");
    assert!(widths.iter().all(|w| [1, 4, 16].contains(w)), "{widths:?}");
    assert!(
        widths[10..].iter().all(|&w| w == 16),
        "a drafter that is always right widens to the ceiling: {widths:?}"
    );
}

#[test]
fn over_widths_backs_off_a_drafter_that_never_pays() {
    let mut policy = ExpectedThroughputWidth::over_widths(&[4, 16], 4);
    let widths = drive_over_widths(&mut policy, 40, glimmer_cost, |_| false);
    assert!(widths.iter().all(|&w| w != 16), "{widths:?}");
    assert_eq!(policy.probe_period(), OVER_WIDTHS_PROBE_CAP);
    let classic_steps = policy.rounds_at[0];
    let drafted = policy.rounds_at[3];
    assert!(
        classic_steps > 40 * drafted,
        "{classic_steps} classic steps against {drafted} drafted rounds"
    );
}

#[test]
fn over_widths_finishes_a_budget_below_every_candidate_classically() {
    let policy = ExpectedThroughputWidth::over_widths(&[4, 16], 4);
    assert_eq!(policy.decide(16), 4);
    assert_eq!(policy.decide(3), 1);
    assert_eq!(policy.decide(1), 1);
    // A drafter that insists on its width starts there; an unusable list
    // leaves classic steps only.
    assert_eq!(ExpectedThroughputWidth::over_widths(&[8], 8).decide(100), 8);
    assert_eq!(ExpectedThroughputWidth::over_widths(&[8], 4).decide(100), 8);
    assert_eq!(ExpectedThroughputWidth::over_widths(&[], 4).decide(100), 1);
}

#[test]
fn over_widths_extends_the_cost_line_past_the_widest_measured_width() {
    let mut policy = ExpectedThroughputWidth::over_widths(&[4, 16], 4);
    policy.record_round(4, 3, 40.0);
    policy.record_round(4, 3, 40.0);
    policy.record_classic_steps(3, Some(34.0));
    assert_eq!(policy.cost_estimate(16), Some(64.0));
    // The full-range policy keeps the flat estimate.
    let mut flat = ExpectedThroughputWidth::new(8);
    flat.record_classic_steps(1, Some(34.0));
    assert_eq!(flat.cost_estimate(8), Some(34.0));
}

#[test]
fn a_short_classic_run_over_widths_is_costed_by_its_whole_time() {
    // Issue #4260: three pipelined 29 ms steps read as 17 ms each from the
    // first read-back on, which made a drafter worth 1.2x look like a loss.
    let measured = (3, 90.0, Some(17.3));
    let mut policy = ExpectedThroughputWidth::over_widths(&[4, 16], 4);
    policy.record_round(4, 1, 230.0);
    policy.record_round(4, 1, 43.5);
    let (steps, elapsed, steady) = measured;
    let sample = policy.classic_cost_sample(steps, elapsed, steady);
    assert_eq!(sample, Some(30.0));
    policy.record_classic_steps(steps, sample);
    assert_eq!(policy.decide(100), 4, "drafting pays: {}", policy.summary());

    // The policy over every width keeps the steady time of its longer runs.
    let every = ExpectedThroughputWidth::new(8);
    assert_eq!(every.classic_cost_sample(steps, elapsed, steady), steady);
}

/// Qwen4-35B-A3B on GB10 (issue #4400): a 27.5 ms classic step inside the
/// round loop, a 52 ms round at width 3, and width 2 on the line between.
fn qwen4_gb10_cost(width: usize) -> f64 {
    match width {
        1 => 27.5,
        2 => 40.0,
        3 => 52.0,
        other => panic!("width {other} was never probed"),
    }
}

/// A policy whose average says drafting loses, which has lost a re-try and
/// is due the next one: measured at width 3 and one row, then rounds without
/// an accept and the classic runs between them.
fn over_widths_due_a_retry(widths: &[usize]) -> ExpectedThroughputWidth {
    let mut policy = ExpectedThroughputWidth::over_widths(widths, 3).repeating_paying_rounds();
    for _ in 0..200 {
        let width = policy.decide(1000);
        if width == 1 {
            let run = policy.classic_run_len();
            policy.record_classic_steps(run, Some(qwen4_gb10_cost(1)));
        } else if policy.probe_period() > PROBE_AFTER_CLASSIC {
            return policy;
        } else {
            policy.record_round(width, 0, qwen4_gb10_cost(width));
        }
    }
    panic!("no re-try was lost: {}", policy.summary());
}

#[test]
fn over_widths_repeats_a_drafted_round_that_paid() {
    // Issue #4400: accepts come in runs, so a re-try that lands every draft
    // is followed by another drafted round although the decayed average
    // still says a round emits fewer tokens than it costs.
    let mut policy = over_widths_due_a_retry(&[3]);
    let period = policy.probe_period();
    assert!(period > PROBE_AFTER_CLASSIC, "the lost re-tries backed off");
    policy.record_round(3, 2, qwen4_gb10_cost(3));
    assert!(
        policy.expected_emitted(3) * qwen4_gb10_cost(1) < qwen4_gb10_cost(3),
        "the average alone would return to classic steps: {}",
        policy.summary()
    );
    assert_eq!(policy.decide(1000), 3, "{}", policy.summary());
    // A round that only repeats a paying one does not mark the re-try as
    // won: the classic run before the next re-try keeps its length.
    policy.record_round(3, 2, qwen4_gb10_cost(3));
    assert_eq!(policy.probe_period(), period);
    // One slow round does not end the run: the running cost decides.
    policy.record_round(3, 2, 1.5 * qwen4_gb10_cost(3));
    assert_eq!(policy.decide(1000), 3, "{}", policy.summary());
    // Once the average itself asks for the next round, the re-try has won.
    for _ in 0..12 {
        policy.record_round(3, 2, qwen4_gb10_cost(3));
    }
    assert!(
        policy.expected_emitted(3) * qwen4_gb10_cost(1) > qwen4_gb10_cost(3),
        "{}",
        policy.summary()
    );
    assert_eq!(policy.probe_period(), PROBE_AFTER_CLASSIC);
}

#[test]
fn over_widths_returns_to_classic_after_a_round_that_did_not_pay() {
    let mut policy = over_widths_due_a_retry(&[3]);
    let period = policy.probe_period();
    policy.record_round(3, 0, qwen4_gb10_cost(3));
    assert_eq!(policy.decide(1000), 1, "{}", policy.summary());
    let run = policy.classic_run_len();
    policy.record_classic_steps(run, Some(qwen4_gb10_cost(1)));
    assert_eq!(
        policy.probe_period(),
        (period * 2).min(OVER_WIDTHS_PROBE_CAP),
        "a re-try that did not pay still backs off"
    );
    // A run of accepts that ends is left after the first round that loses,
    // once the average agrees.
    let mut policy = over_widths_due_a_retry(&[3]);
    let period = policy.probe_period();
    policy.record_round(3, 2, qwen4_gb10_cost(3));
    assert_eq!(policy.decide(1000), 3);
    policy.record_round(3, 0, qwen4_gb10_cost(3));
    assert_eq!(policy.decide(1000), 1, "{}", policy.summary());
    let run = policy.classic_run_len();
    policy.record_classic_steps(run, Some(qwen4_gb10_cost(1)));
    assert_eq!(
        policy.probe_period(),
        (period * 2).min(OVER_WIDTHS_PROBE_CAP),
        "a run of repeats that ends in classic steps is a lost re-try"
    );
}

#[test]
fn a_policy_that_was_not_asked_to_does_not_repeat_a_paying_round() {
    // The probed-list policy as Metal runs it (Muse Glimmer): same history,
    // one re-try that lands every draft, and the average sends the next
    // round back to classic steps, as before issue #4400.
    let asked = over_widths_due_a_retry(&[3]);
    let mut plain = ExpectedThroughputWidth::over_widths(&[3], 3).with_acceptance_of(&asked);
    plain.cost.clone_from(&asked.cost);
    plain.record_classic_steps(PROBE_AFTER_CLASSIC, Some(qwen4_gb10_cost(1)));
    assert_eq!(plain.decide(1000), 3, "the re-try is due");
    plain.record_round(3, 2, qwen4_gb10_cost(3));
    assert_eq!(plain.decide(1000), 1, "{}", plain.summary());

    // Inkling 2 and the MTP loop, over every width, keep the average alone
    // too (not measured for issue #4400).
    let mut policy = ExpectedThroughputWidth::new(3);
    for _ in 0..2 {
        policy.record_round(3, 0, qwen4_gb10_cost(3));
    }
    policy.record_classic_steps(1, Some(qwen4_gb10_cost(1)));
    for _ in 0..4 {
        policy.record_round(3, 0, qwen4_gb10_cost(3));
    }
    policy.record_classic_steps(PROBE_AFTER_CLASSIC, Some(qwen4_gb10_cost(1)));
    policy.record_round(3, 2, qwen4_gb10_cost(3));
    assert_eq!(policy.decide(1000), 1, "{}", policy.summary());
}

#[test]
fn over_widths_steps_down_to_a_narrower_probed_width() {
    // Issue #4400: with width 2 probed beside the requested 3, a drafter
    // whose first draft lands and whose second does not runs width 2, which
    // pays (1.9 tokens per 40 ms against one per 27.5 ms) where width 3
    // does not add a token for its extra 12 ms.
    let mut policy = ExpectedThroughputWidth::over_widths(&[2, 3], 3).repeating_paying_rounds();
    let widths = drive_over_widths(&mut policy, 80, qwen4_gb10_cost, |j| j == 1);
    assert_eq!(widths[..3], [3, 3, 1], "warm-up, cost sample, classic run");
    // Width 3 is tried again now and then, as the evidence about its second
    // draft ages; no round goes back to a classic step.
    let tail = &widths[20..];
    assert!(tail.iter().all(|&w| w > 1), "{widths:?}");
    assert!(
        tail.iter().filter(|&&w| w == 2).count() * 5 >= tail.len() * 4,
        "{widths:?} {}",
        policy.summary()
    );
    // The requested width alone can only alternate with classic steps.
    let mut policy = ExpectedThroughputWidth::over_widths(&[3], 3);
    let widths = drive_over_widths(&mut policy, 80, qwen4_gb10_cost, |j| j == 1);
    assert!(widths.iter().all(|&w| w != 2), "{widths:?}");
}

#[test]
fn a_repeated_paying_round_never_leaves_the_probed_list() {
    // Issue #4400: repeating a paying round is a second way through
    // `decide`, and the round loop verifies whatever width it returns. At
    // every budget it must still return a classic step or a listed width
    // that fits, never an unprobed width between, below or above them.
    let listed = [3, 5];
    let mut policy = ExpectedThroughputWidth::over_widths(&listed, 5).repeating_paying_rounds();
    let cost = |width: usize| 27.5 + 8.0 * (width - 1) as f64;
    let (mut repeats, mut drafted) = (0, 0);
    for round in 0..600 {
        let budget = 2 + round % 6;
        let repeat_only = policy.last_paid && !policy.average_drafts();
        let width = policy.decide(budget);
        assert!(
            width == 1 || (listed.contains(&width) && width <= budget),
            "round {round}, budget {budget}: width {width}; {}",
            policy.summary()
        );
        if width == 1 {
            let steps = policy.classic_run_len();
            policy.record_classic_steps(steps, Some(cost(1)));
            continue;
        }
        if repeat_only {
            repeats += 1;
        }
        // Long runs of rounds that accept nothing, long enough for re-tries
        // to back off, then a short run that accepts every draft, as the
        // Qwen4 answers of issue #4400 do: the first round of that run pays
        // while the average still says drafting loses.
        let accepted = if drafted % 40 >= 36 { width - 1 } else { 0 };
        drafted += 1;
        policy.record_round(width, accepted, cost(width));
    }
    assert!(
        repeats > 0,
        "no round was drafted only because the last one paid: {}",
        policy.summary()
    );
}
