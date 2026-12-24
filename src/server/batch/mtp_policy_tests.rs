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

//! Unit tests for the adaptive MTP policy (issue #333).
//!
//! These cover the pure decision logic, the profile accumulator, the verdict
//! state machine (including manual env overrides in both directions), and the
//! coarse-hint persistence (asserting no prompt / token data is ever
//! serialized). The temperature-0 MTP-vs-classic byte-identity gate is a
//! real-model check the orchestrator runs; the in-repo greedy-parity unit gate
//! lives in `mlxcel_core::speculative::mtp::tests`. The structural test
//! [`profile_sample_carries_no_token_level_data`] pins the contract that this
//! policy is decision-only and can never see or mutate emitted tokens.

use super::*;
use mlxcel_core::speculative::mtp::MtpAcceptanceSummary;

// ── helpers ─────────────────────────────────────────────────────────────────

fn key() -> PolicyKey {
    PolicyKey::new(
        "target-model".to_string(),
        "drafter-model".to_string(),
        "M5-16c".to_string(),
        4,
    )
}

/// Build a profile sample with explicit per-round means so the verdict is
/// deterministic. `rounds` rounds, each with `accepted_per_round` accepted
/// drafts out of `proposed_per_round` proposals, `draft_ms_per_round` drafter
/// time and `verify_ms_per_round` verify time.
fn sample(
    rounds: usize,
    proposed_per_round: usize,
    accepted_per_round: usize,
    draft_ms_per_round: f64,
    verify_ms_per_round: f64,
) -> MtpBurstProfile {
    MtpBurstProfile::from_summary(
        MtpAcceptanceSummary {
            effective_block_min: 0,
            effective_block_max: 0,
            rounds,
            proposed_tokens: proposed_per_round * rounds,
            accepted_draft_tokens: accepted_per_round * rounds,
            draft_ms: draft_ms_per_round * rounds as f64,
            verify_forward_ms: verify_ms_per_round * rounds as f64,
            ..Default::default()
        },
        1,
        128,
    )
}

/// A clearly favorable sample: high acceptance, cheap drafter (optimistic
/// speedup ≈ 2.8, well above [`ENABLE_SPEEDUP_FLOOR`]).
fn favorable_sample() -> MtpBurstProfile {
    sample(10, 3, 2, 1.0, 4.0)
}

/// A clearly unfavorable sample: low acceptance, drafter as costly as verify
/// (optimistic speedup ≈ 0.75, below [`DECLINE_SPEEDUP_CEIL`]).
fn unfavorable_sample() -> MtpBurstProfile {
    // accepted_len = 5/10 = 0.5, drafter_ms == verify_ms → 1.5 / 2.0 = 0.75.
    let mut s = sample(10, 3, 0, 4.0, 4.0);
    s.accepted_draft_tokens = 5;
    s
}

/// An ambiguous sample: optimistic speedup ≈ 1.15, inside the dead-band.
fn ambiguous_sample() -> MtpBurstProfile {
    // accepted_len = 1.3, drafter_ms == verify_ms → 2.3 / 2.0 = 1.15.
    let mut s = sample(10, 3, 0, 4.0, 4.0);
    s.accepted_draft_tokens = 13;
    s
}

fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "mlxcel-mtp-policy-test-{}-{}-{n}",
        std::process::id(),
        tag
    ))
}

// ── pure decision core ────────────────────────────────────────────────────────

#[test]
fn estimate_speedup_matches_closed_form() {
    // (accepted_len + 1) / (1 + drafter_ms / verify_ms).
    let s = estimate_speedup(2.5, 4.0, 1.0).expect("finite");
    assert!((s - 2.8).abs() < 1e-9, "got {s}");
    let s = estimate_speedup(0.5, 4.0, 4.0).expect("finite");
    assert!((s - 0.75).abs() < 1e-9, "got {s}");
}

#[test]
fn estimate_speedup_scaled_de_rates_compute_bound() {
    // multiple == 1.0 reproduces the bandwidth-bound (Apple) estimate exactly.
    let apple = estimate_speedup_scaled(2.5, 4.0, 1.0, 1.0).expect("finite");
    assert!((apple - 2.8).abs() < 1e-9, "got {apple}");
    assert_eq!(estimate_speedup(2.5, 4.0, 1.0), Some(apple));
    // multiple == 2.0 (compute-bound, K=4 → sqrt(4)) halves the estimate.
    let cuda = estimate_speedup_scaled(2.5, 4.0, 1.0, 2.0).expect("finite");
    assert!((cuda - 1.4).abs() < 1e-9, "got {cuda}");
    // Degenerate multiple is rejected.
    assert_eq!(estimate_speedup_scaled(2.5, 4.0, 1.0, 0.0), None);
    assert_eq!(estimate_speedup_scaled(2.5, 4.0, 1.0, -1.0), None);
}

#[test]
fn verify_cost_multiple_is_backend_conditional() {
    // key() carries block_size K=4. Apple Silicon amortizes the K-wide verify
    // (multiple 1.0); compute-bound hardware de-rates by sqrt(K) = 2.0.
    let apple = adaptive_policy_hw(false, false, false);
    assert!((apple.verify_cost_multiple() - 1.0).abs() < 1e-9);
    let cuda = adaptive_policy_hw(false, false, true);
    assert!((cuda.verify_cost_multiple() - 2.0).abs() < 1e-9);
}

#[test]
fn compute_bound_derating_declines_a_borderline_pairing() {
    // A sample whose optimistic (Apple) estimate lands in the ENABLE zone
    // (accepted_len = 0.8, zero drafter cost → speedup 1.8) but whose
    // compute-bound scaled estimate (÷2.0) lands in the DECLINE zone (0.9).
    let mut borderline = sample(10, 3, 0, 0.0, 4.0);
    borderline.accepted_draft_tokens = 8; // accepted_len = 0.8
    let mut acc = ProfileAccumulator::default();
    acc.add(&borderline);
    let apple = acc.estimated_speedup_scaled(1.0).expect("finite");
    assert_eq!(
        classify_speedup(apple),
        SpeedupZone::Enable,
        "apple={apple}"
    );
    let cuda = acc.estimated_speedup_scaled(2.0).expect("finite");
    assert_eq!(
        classify_speedup(cuda),
        SpeedupZone::Decline,
        "compute-bound de-rating must decline the borderline pairing, cuda={cuda}"
    );
}

#[test]
fn compute_bound_derating_keeps_a_favorable_pairing_enabled() {
    // A high-acceptance pairing must still clear the ENABLE floor after the
    // compute-bound de-rate: accepted_len = 2.4, zero drafter cost gives an
    // optimistic speedup of 3.4, and the / 2.0 de-rate lands at 1.7, above
    // ENABLE_SPEEDUP_FLOOR (1.5). Pins the PR #733 claim that the de-rate
    // only declines marginal pairings, not genuinely favorable ones.
    let mut favorable = sample(10, 3, 0, 0.0, 4.0);
    favorable.accepted_draft_tokens = 24; // accepted_len = 2.4
    let mut acc = ProfileAccumulator::default();
    acc.add(&favorable);
    let cuda = acc.estimated_speedup_scaled(2.0).expect("finite");
    assert_eq!(
        classify_speedup(cuda),
        SpeedupZone::Enable,
        "favorable compute-bound pairing must stay enabled, cuda={cuda}"
    );
}

#[test]
fn estimate_speedup_zero_acceptance_is_below_one() {
    // No drafts accepted: speedup = 1 / (1 + drafter/verify) < 1 always.
    let s = estimate_speedup(0.0, 4.0, 1.0).expect("finite");
    assert!(s < 1.0, "zero-acceptance must never beat classic, got {s}");
}

#[test]
fn estimate_speedup_rejects_degenerate_inputs() {
    assert_eq!(estimate_speedup(2.0, 0.0, 1.0), None, "verify_ms == 0");
    assert_eq!(estimate_speedup(2.0, -1.0, 1.0), None, "verify_ms < 0");
    assert_eq!(estimate_speedup(2.0, f64::NAN, 1.0), None, "verify_ms NaN");
    assert_eq!(
        estimate_speedup(2.0, f64::INFINITY, 1.0),
        None,
        "verify_ms inf"
    );
    assert_eq!(estimate_speedup(-1.0, 4.0, 1.0), None, "accepted_len < 0");
    assert_eq!(estimate_speedup(2.0, 4.0, -1.0), None, "drafter_ms < 0");
}

#[test]
fn classify_speedup_zones() {
    assert_eq!(classify_speedup(0.75), SpeedupZone::Decline);
    assert_eq!(
        classify_speedup(DECLINE_SPEEDUP_CEIL),
        SpeedupZone::Decline,
        "boundary is inclusive on the decline side"
    );
    assert_eq!(classify_speedup(1.15), SpeedupZone::Ambiguous);
    assert_eq!(
        classify_speedup(ENABLE_SPEEDUP_FLOOR),
        SpeedupZone::Enable,
        "boundary is inclusive on the enable side"
    );
    assert_eq!(classify_speedup(2.8), SpeedupZone::Enable);
}

#[test]
fn resolve_verdict_overrides_and_defers() {
    // Confident zones override the static default in both directions.
    assert!(resolve_verdict(Some(SpeedupZone::Enable), false));
    assert!(!resolve_verdict(Some(SpeedupZone::Decline), true));
    // Ambiguous / missing estimate defers to the static default.
    assert!(resolve_verdict(Some(SpeedupZone::Ambiguous), true));
    assert!(!resolve_verdict(Some(SpeedupZone::Ambiguous), false));
    assert!(resolve_verdict(None, true));
    assert!(!resolve_verdict(None, false));
}

// ── accumulator ───────────────────────────────────────────────────────────────

#[test]
fn accumulator_aggregates_round_weighted() {
    let mut acc = ProfileAccumulator::default();
    acc.add(&sample(4, 3, 2, 1.0, 4.0));
    acc.add(&sample(6, 3, 2, 1.0, 4.0));
    assert_eq!(acc.samples(), 2);
    // Means are taken over total rounds (10), so equal per-round inputs give
    // back the same per-round means.
    assert!((acc.accepted_len() - 2.0).abs() < 1e-9);
    assert!((acc.drafter_ms() - 1.0).abs() < 1e-9);
    assert!((acc.verify_ms() - 4.0).abs() < 1e-9);
    assert!((acc.acceptance_rate() - (2.0 / 3.0)).abs() < 1e-9);
}

#[test]
fn accumulator_records_batch_and_prompt_shape() {
    // The profiler must record acceptance, latency, batch size, AND prompt
    // shape over the first few requests (acceptance criterion). Verify the
    // batch-size / prompt-shape dimensions are captured alongside the timing.
    let mut acc = ProfileAccumulator::default();
    acc.add(&MtpBurstProfile::from_summary(
        MtpAcceptanceSummary {
            effective_block_min: 0,
            effective_block_max: 0,
            rounds: 4,
            proposed_tokens: 12,
            accepted_draft_tokens: 8,
            draft_ms: 4.0,
            verify_forward_ms: 16.0,
            ..Default::default()
        },
        1,
        64,
    ));
    acc.add(&MtpBurstProfile::from_summary(
        MtpAcceptanceSummary {
            effective_block_min: 0,
            effective_block_max: 0,
            rounds: 4,
            proposed_tokens: 12,
            accepted_draft_tokens: 8,
            draft_ms: 4.0,
            verify_forward_ms: 16.0,
            ..Default::default()
        },
        1,
        192,
    ));
    assert_eq!(acc.max_batch_size(), 1, "B=1 singleton path");
    assert_eq!(acc.max_prompt_len(), 192);
    assert_eq!(acc.mean_prompt_len(), 128, "(64 + 192) / 2");
}

#[test]
fn accumulator_ignores_zero_round_samples() {
    let mut acc = ProfileAccumulator::default();
    acc.add(&sample(0, 0, 0, 0.0, 0.0));
    assert_eq!(acc.samples(), 0, "zero-round samples carry no signal");
    assert_eq!(acc.estimated_speedup(), None);
}

// ── policy state machine ──────────────────────────────────────────────────────

/// Drive a policy with `n` copies of `s`, returning it after.
fn drive(mut policy: MtpPolicy, s: MtpBurstProfile, n: usize) -> MtpPolicy {
    for _ in 0..n {
        policy.record_b1_sample(s);
    }
    policy
}

fn adaptive_policy(static_default_batching: bool, wide_projections: bool) -> MtpPolicy {
    // force = None → adaptive; no-dir store keeps these state-machine tests
    // off the filesystem (persistence is exercised separately). Bandwidth-bound
    // (Apple) hardware unless the test opts into the compute-bound path.
    // `wide_projections` is the generation-15 split the static default reads
    // (issue #1217): false models an M1/M2-class host, true an M3/M4/M5 one.
    adaptive_policy_hw(static_default_batching, wide_projections, false)
}

fn adaptive_policy_hw(
    static_default_batching: bool,
    wide_projections: bool,
    compute_bound: bool,
) -> MtpPolicy {
    adaptive_policy_plan(
        static_default_batching,
        wide_projections,
        false,
        compute_bound,
    )
}

fn adaptive_policy_plan(
    static_default_batching: bool,
    wide_projections: bool,
    verify_batches_weight_reads: bool,
    compute_bound: bool,
) -> MtpPolicy {
    MtpPolicy::from_parts(
        key(),
        static_default_batching,
        wide_projections,
        verify_batches_weight_reads,
        compute_bound,
        None,
        PolicyStore::with_dir(None),
    )
}

#[test]
fn favorable_profile_enables_overriding_static_decline() {
    // Batch-capable target on Apple GPU generation 13 (no wide quantized
    // projection path) → static default DECLINE.
    let policy = adaptive_policy(true, false);
    assert!(
        !policy.static_default(),
        "precondition: static default must decline here"
    );
    // While profiling, MTP is forced on to gather samples.
    assert!(policy.should_attempt_b1());
    assert!(!policy.is_settled());

    let policy = drive(policy, favorable_sample(), PROFILE_SAMPLE_TARGET);
    assert!(policy.is_settled());
    assert!(
        policy.should_attempt_b1(),
        "favorable profile must enable MTP, overriding the static decline"
    );
}

#[test]
fn unfavorable_profile_declines_overriding_static_enable() {
    // Non-batchable target → static default ENABLE.
    let policy = adaptive_policy(false, false);
    assert!(
        policy.static_default(),
        "precondition: static default must enable here"
    );
    let policy = drive(policy, unfavorable_sample(), PROFILE_SAMPLE_TARGET);
    assert!(policy.is_settled());
    assert!(
        !policy.should_attempt_b1(),
        "unfavorable profile must decline MTP, overriding the static enable"
    );
}

#[test]
fn ambiguous_profile_follows_static_default() {
    // Same ambiguous profile settles to whatever the static default says.
    let enabled = drive(
        adaptive_policy(false, false),
        ambiguous_sample(),
        PROFILE_SAMPLE_TARGET,
    );
    assert!(
        enabled.should_attempt_b1(),
        "ambiguous + static enable → enable"
    );
    let declined = drive(
        adaptive_policy(true, false),
        ambiguous_sample(),
        PROFILE_SAMPLE_TARGET,
    );
    assert!(
        !declined.should_attempt_b1(),
        "ambiguous + static decline → decline"
    );
}

/// Issue #3929: on a compute-bound host a batch-capable target whose verify
/// block batches its weight reads (Nemotron-H after #3912) resolves an
/// ambiguous profile to ENABLE; the same profile without that plan still
/// declines.
#[test]
fn ambiguous_profile_enables_with_batched_verify_off_apple() {
    // A measured (probe-backed) ambiguous profile, the estimator CUDA
    // settles through: 1.3 accepted drafts per round, a 36 ms round against
    // a 20 ms classic step → 2.3 * 20 / 36 ≈ 1.28.
    let measured_ambiguous = || {
        let mut s = sample(10, 3, 0, 0.0, 36.0);
        s.accepted_draft_tokens = 13;
        s.probe_rounds = 2;
        s.probe_ms = 40.0;
        s
    };
    let batched = adaptive_policy_plan(true, false, true, true);
    assert!(
        batched.static_default(),
        "batched verify enables statically"
    );
    let batched = drive(batched, measured_ambiguous(), PROFILE_SAMPLE_TARGET);
    assert!(batched.is_settled());
    assert!(
        batched.should_attempt_b1(),
        "ambiguous + batched verify → enable"
    );

    let rows = drive(
        adaptive_policy_plan(true, false, false, true),
        measured_ambiguous(),
        PROFILE_SAMPLE_TARGET,
    );
    assert!(rows.is_settled());
    assert!(
        !rows.should_attempt_b1(),
        "ambiguous + per-row verify → decline"
    );
}

#[test]
fn settles_only_after_enough_samples() {
    let mut policy = adaptive_policy(true, false);
    for i in 1..PROFILE_SAMPLE_TARGET {
        policy.record_b1_sample(favorable_sample());
        assert!(!policy.is_settled(), "must still profile after {i} samples");
        assert!(policy.should_attempt_b1(), "forced on while profiling");
    }
    policy.record_b1_sample(favorable_sample());
    assert!(policy.is_settled(), "settles on the target-th sample");
}

#[test]
fn zero_round_samples_do_not_advance_profiling() {
    let mut policy = adaptive_policy(true, false);
    for _ in 0..(PROFILE_SAMPLE_TARGET * 2) {
        policy.record_b1_sample(sample(0, 0, 0, 0.0, 0.0));
    }
    assert!(
        !policy.is_settled(),
        "zero-round samples must not count toward the profiling window"
    );
}

#[test]
fn env_force_on_pins_enable_and_never_profiles() {
    // force = Some(true): even with a target whose static default declines.
    let mut policy = MtpPolicy::from_parts(
        key(),
        true,
        false,
        false,
        false,
        Some(true),
        PolicyStore::with_dir(Some(unique_temp_dir("force-on"))),
    );
    assert!(policy.is_settled(), "a forced policy never profiles");
    assert!(policy.should_attempt_b1());
    // Recording an unfavorable sample must not flip the manual force.
    policy.record_b1_sample(unfavorable_sample());
    assert!(policy.should_attempt_b1(), "manual force-on is sticky");
}

#[test]
fn env_force_off_pins_decline_and_never_profiles() {
    let mut policy = MtpPolicy::from_parts(
        key(),
        false, // static default would enable
        true,
        false,
        false,
        Some(false),
        PolicyStore::with_dir(Some(unique_temp_dir("force-off"))),
    );
    assert!(policy.is_settled());
    assert!(!policy.should_attempt_b1());
    policy.record_b1_sample(favorable_sample());
    assert!(!policy.should_attempt_b1(), "manual force-off is sticky");
}

#[test]
fn parse_force_override_directions() {
    assert_eq!(parse_force_override(None), None);
    assert_eq!(parse_force_override(Some("1")), Some(true));
    assert_eq!(parse_force_override(Some("on")), Some(true));
    assert_eq!(parse_force_override(Some("0")), Some(false));
    assert_eq!(parse_force_override(Some("false")), Some(false));
    assert_eq!(parse_force_override(Some("off")), Some(false));
    assert_eq!(parse_force_override(Some("no")), Some(false));
}

#[test]
fn adaptive_enabled_defaults_on() {
    assert!(adaptive_enabled(None), "default is adaptive-on");
    assert!(adaptive_enabled(Some("1")));
    assert!(!adaptive_enabled(Some("0")));
    assert!(!adaptive_enabled(Some("off")));
}

// ── persistence ───────────────────────────────────────────────────────────────

#[test]
fn settling_persists_a_loadable_verdict() {
    let dir = unique_temp_dir("persist");
    let store = PolicyStore::with_dir(Some(dir.clone()));
    let policy = MtpPolicy::from_parts(key(), true, false, false, false, None, store.clone());
    let _ = drive(policy, favorable_sample(), PROFILE_SAMPLE_TARGET);

    // A fresh policy for the same pairing must load the persisted verdict and
    // skip profiling entirely (no force-on cost on restart).
    let reloaded = MtpPolicy::from_parts(key(), true, false, false, false, None, store);
    assert!(
        reloaded.is_settled(),
        "persisted verdict must be loaded at construction"
    );
    assert!(reloaded.should_attempt_b1(), "persisted ENABLE verdict");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn enable_earned_with_batched_verify_is_not_reused_without_it() {
    // Issue #3960: a v4 `enable` settled with the batched plan outlived
    // `MLXCEL_GEMV_ROWS=0` / `MLXCEL_MTP_VERIFY_BLOCK=0`, keeping the burst
    // on the slower per-row plan. The hint now records the plan, and a
    // different current value re-profiles instead of restoring the verdict.
    let dir = unique_temp_dir("plan-mismatch");
    let store = PolicyStore::with_dir(Some(dir.clone()));
    let earned = MtpPolicy::from_parts(key(), true, false, true, false, None, store.clone());
    let earned = drive(earned, favorable_sample(), PROFILE_SAMPLE_TARGET);
    assert!(earned.should_attempt_b1(), "settled enable with the plan");
    let hint = store.load(&key()).expect("persisted hint");
    assert!(hint.verify_batches_weight_reads, "the plan is recorded");

    let same_plan = MtpPolicy::from_parts(key(), true, false, true, false, None, store.clone());
    assert!(same_plan.is_settled(), "same plan restores the verdict");
    assert!(same_plan.should_attempt_b1());

    let killed = MtpPolicy::from_parts(key(), true, false, false, false, None, store.clone());
    assert!(
        killed.is_profiling(),
        "a verdict earned under another plan must re-profile, not be restored"
    );

    // The re-profile settles and persists under the current plan.
    let killed = drive(killed, unfavorable_sample(), PROFILE_SAMPLE_TARGET);
    assert!(!killed.should_attempt_b1());
    let hint = store.load(&key()).expect("re-persisted hint");
    assert!(!hint.verify_batches_weight_reads);
    assert_eq!(hint.verdict, Verdict::Decline);

    // An env force still wins over the plan check either way.
    let forced = MtpPolicy::from_parts(key(), true, false, true, false, Some(false), store);
    assert!(forced.is_settled());
    assert!(!forced.should_attempt_b1());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v4_hint_without_a_plan_is_ignored() {
    // A v4 file has no `verify_batches_weight_reads`; it must re-profile.
    let dir = unique_temp_dir("v4-hint");
    let store = PolicyStore::with_dir(Some(dir.clone()));
    store
        .save(&PolicyHint::new(&key(), Verdict::Enable, 0.75, 4, true))
        .expect("save hint");
    let file = std::fs::read_dir(&dir)
        .expect("hint dir exists")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "json"))
        .expect("a persisted .json hint");
    let mut value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&file).expect("read")).expect("json");
    let obj = value.as_object_mut().expect("object");
    obj.remove("verify_batches_weight_reads");
    obj.insert("version".into(), serde_json::json!(4));
    std::fs::write(&file, serde_json::to_string(&value).expect("ser")).expect("write");
    assert!(store.load(&key()).is_none(), "v4 hint must not load");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn persisted_hint_holds_only_coarse_fields() {
    let dir = unique_temp_dir("coarse");
    let store = PolicyStore::with_dir(Some(dir.clone()));
    let policy = MtpPolicy::from_parts(key(), false, false, false, false, None, store.clone());
    // Settle on a favorable verdict and persist it.
    let _ = drive(policy, favorable_sample(), PROFILE_SAMPLE_TARGET);

    // Read the raw file back and assert its shape is exactly the coarse hint:
    // no prompt text, no token ids, nothing request-identifying.
    let file = std::fs::read_dir(&dir)
        .expect("hint dir exists")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "json"))
        .expect("a persisted .json hint");
    let raw = std::fs::read_to_string(&file).expect("read hint");
    let value: serde_json::Value = serde_json::from_str(&raw).expect("valid json");
    let obj = value.as_object().expect("hint is a json object");

    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "acceptance_rate",
            "block_size",
            "drafter",
            "hardware",
            "samples",
            "target",
            "verdict",
            "verify_batches_weight_reads",
            "version",
        ],
        "persisted hint must carry only coarse, non-request-identifying fields"
    );
    // Defensive: no field name or value smells like request/prompt data.
    for forbidden in ["prompt", "token", "text", "input", "request", "content"] {
        assert!(
            !raw.to_lowercase().contains(forbidden),
            "hint leaked a '{forbidden}'-shaped field: {raw}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn persisted_acceptance_rate_is_coarse_rounded() {
    let hint = PolicyHint::new(&key(), Verdict::Enable, 0.666_666_7, 4, false);
    assert_eq!(hint.acceptance_rate, 0.67, "rounded to two decimals");
    assert_eq!(hint.samples, 4);
    assert_eq!(hint.verdict, Verdict::Enable);
}

#[test]
fn hint_roundtrips_through_serde() {
    let hint = PolicyHint::new(&key(), Verdict::Decline, 0.42, 4, false);
    let json = serde_json::to_string(&hint).expect("serialize");
    let back: PolicyHint = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back.verdict, Verdict::Decline);
    assert_eq!(back.acceptance_rate, 0.42);
    assert_eq!(back.target, "target-model");
}

#[test]
fn store_with_no_dir_is_a_silent_noop() {
    // No resolvable cache root → persistence is skipped, but the policy still
    // works in-memory for the session.
    let store = PolicyStore::with_dir(None);
    assert!(store.load(&key()).is_none());
    let hint = PolicyHint::new(&key(), Verdict::Enable, 0.5, 4, false);
    assert!(store.save(&hint).is_ok(), "no-dir save must be a no-op Ok");
}

#[test]
fn loaded_hint_is_rejected_on_key_mismatch() {
    // Guards against a hash collision handing back another pairing's verdict.
    let dir = unique_temp_dir("mismatch");
    let store = PolicyStore::with_dir(Some(dir.clone()));
    let other = PolicyKey::new("a".into(), "b".into(), "c".into(), 4);
    store
        .save(&PolicyHint::new(&other, Verdict::Enable, 0.5, 4, false))
        .expect("save");
    // Loading a *different* key must not return the stored hint (different
    // hash → different file → None anyway; this pins the contract).
    assert!(store.load(&key()).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn policy_key_hash_is_stable_and_distinct() {
    let a = PolicyKey::new("t".into(), "d".into(), "hw".into(), 4);
    let b = PolicyKey::new("t".into(), "d".into(), "hw".into(), 4);
    let c = PolicyKey::new("t".into(), "d".into(), "other-hw".into(), 4);
    assert_eq!(a.hash(), b.hash(), "same key → same hash");
    assert_ne!(a.hash(), c.hash(), "different hardware → different hash");
    assert_eq!(a.display(), "t|d|hw|K4");
    assert_eq!(a.hash().len(), 16, "16 hex chars");
}

fn hardware_caps(
    vendor: mlxcel_core::hardware::GpuVendor,
    silicon_gen: mlxcel_core::hardware::AppleSiliconGen,
    gpu_core_count: u32,
    device_architecture: Option<&str>,
) -> mlxcel_core::hardware::HardwareCapabilities {
    mlxcel_core::hardware::HardwareCapabilities {
        vendor,
        silicon_gen,
        gpu_core_count,
        device_architecture: device_architecture.map(str::to_string),
        ..Default::default()
    }
}

fn key_for_hardware(hw: &mlxcel_core::hardware::HardwareCapabilities) -> PolicyKey {
    PolicyKey::new("t".into(), "d".into(), hardware_label_for(hw), 4)
}

/// Apple-host labels stay on the pre-#1887 spelling so existing Apple profiles
/// keep loading. The generation-plus-core form is the #165 discriminator;
/// changing it here would silently orphan every Apple hint file.
#[test]
fn apple_hardware_label_keeps_generation_core_spelling() {
    use mlxcel_core::hardware::{AppleSiliconGen, GpuVendor};
    let m5 = hardware_caps(GpuVendor::Apple, AppleSiliconGen::M5, 16, None);
    // Architecture on Apple must not leak into the label: detection on macOS
    // does not publish one, and a future probe must not invalidate the cache.
    let m1 = hardware_caps(GpuVendor::Apple, AppleSiliconGen::M1, 20, Some("ignored"));
    assert_eq!(hardware_label_for(&m5), "M5-16c");
    assert_eq!(hardware_label_for(&m1), "M1-20c");
}

#[test]
fn apple_unknown_generation_keeps_existing_hint() {
    use mlxcel_core::hardware::{AppleSiliconGen, GpuVendor};
    let dir = unique_temp_dir("apple-unknown-generation");
    let store = PolicyStore::with_dir(Some(dir.clone()));
    let old = PolicyKey::new("t".into(), "d".into(), "Unknown-0c".into(), 4);
    store
        .save(&PolicyHint::new(&old, Verdict::Enable, 0.75, 4, false))
        .unwrap();
    let apple = key_for_hardware(&hardware_caps(
        GpuVendor::Apple,
        AppleSiliconGen::Unknown,
        0,
        Some("future"),
    ));
    assert_eq!(apple, old);
    assert!(store.load(&apple).is_some());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn non_apple_architecture_separates_hints_and_empty_matches_absent() {
    use mlxcel_core::hardware::{AppleSiliconGen, GpuVendor};
    for vendor in [GpuVendor::Nvidia, GpuVendor::Amd, GpuVendor::Unknown] {
        let key =
            |arch| key_for_hardware(&hardware_caps(vendor, AppleSiliconGen::Unknown, 0, arch));
        assert_eq!(key(None), key(Some("")));
        assert_ne!(key(Some("arch-a")).hash(), key(Some("arch-b")).hash());
        assert_ne!(key(None).hash(), key(Some("arch-a")).hash());
    }
}

#[test]
fn vendor_qualified_hints_round_trip_without_cross_vendor_reuse() {
    use mlxcel_core::hardware::{AppleSiliconGen, GpuVendor};
    let dir = unique_temp_dir("vendor-qualified");
    let store = PolicyStore::with_dir(Some(dir.clone()));
    let cuda = key_for_hardware(&hardware_caps(
        GpuVendor::Nvidia,
        AppleSiliconGen::Unknown,
        0,
        Some("sm_121"),
    ));
    let rocm = key_for_hardware(&hardware_caps(
        GpuVendor::Amd,
        AppleSiliconGen::Unknown,
        0,
        Some("gfx1151"),
    ));
    store
        .save(&PolicyHint::new(&cuda, Verdict::Enable, 0.75, 4, false))
        .unwrap();
    assert!(store.load(&cuda).is_some());
    assert!(store.load(&rocm).is_none());
    store
        .save(&PolicyHint::new(&rocm, Verdict::Decline, 0.25, 4, false))
        .unwrap();
    assert_eq!(store.load(&cuda).unwrap().verdict, Verdict::Enable);
    assert_eq!(store.load(&rocm).unwrap().verdict, Verdict::Decline);
    std::fs::remove_dir_all(dir).unwrap();
}

/// A CUDA host and a ROCm host must not share a `PolicyKey` (issue #1887).
/// Driven by injected `GpuVendor` so this runs on every backend, not only ROCm.
/// Asserts on the key (and its hash), not on the label string: the property
/// that matters is distinct hint files, not a particular spelling.
#[test]
fn cuda_and_rocm_hosts_produce_distinct_policy_keys() {
    use mlxcel_core::hardware::{AppleSiliconGen, GpuVendor};
    // Same silicon_gen / core count as the old `"Unknown-0c"` collapse: if
    // vendor is omitted from the label, these two keys are identical.
    let cuda = key_for_hardware(&hardware_caps(
        GpuVendor::Nvidia,
        AppleSiliconGen::Unknown,
        0,
        None,
    ));
    let rocm = key_for_hardware(&hardware_caps(
        GpuVendor::Amd,
        AppleSiliconGen::Unknown,
        0,
        None,
    ));
    assert_ne!(
        cuda, rocm,
        "Nvidia and Amd must yield different PolicyKeys for the same pairing"
    );
    assert_ne!(
        cuda.hash(),
        rocm.hash(),
        "CUDA and ROCm must persist to different hint files"
    );
}

/// Hint files written under the old `"Unknown-0c"` spelling are never loaded
/// on a vendor-qualified host. The new label hashes to a different path, and
/// even a copied file fails the hardware-field guard. No migration: the old
/// field records no vendor, so mapping it would be a guess.
#[test]
fn old_unknown_hardware_hint_is_not_reused_across_vendors() {
    use mlxcel_core::hardware::{AppleSiliconGen, GpuVendor};
    let dir = unique_temp_dir("old-unknown-hw");
    let store = PolicyStore::with_dir(Some(dir.clone()));
    let old = PolicyKey::new("t".into(), "d".into(), "Unknown-0c".into(), 4);
    store
        .save(&PolicyHint::new(&old, Verdict::Enable, 0.75, 4, false))
        .expect("save old Unknown-0c hint");
    assert!(
        store.load(&old).is_some(),
        "the old key still loads its own file"
    );

    let cuda = key_for_hardware(&hardware_caps(
        GpuVendor::Nvidia,
        AppleSiliconGen::Unknown,
        0,
        None,
    ));
    let rocm = key_for_hardware(&hardware_caps(
        GpuVendor::Amd,
        AppleSiliconGen::Unknown,
        0,
        Some("gfx1151"),
    ));
    assert!(
        store.load(&cuda).is_none(),
        "CUDA must not adopt an Unknown-0c verdict"
    );
    assert!(
        store.load(&rocm).is_none(),
        "ROCm must not adopt an Unknown-0c verdict"
    );

    // Even if the old hint is copied onto the new hash path, the hardware
    // field guard refuses it.
    let copied = dir.join(format!("{}.json", cuda.hash()));
    std::fs::copy(dir.join(format!("{}.json", old.hash())), &copied).expect("copy");
    assert!(
        store.load(&cuda).is_none(),
        "hardware-field mismatch must reject a transplanted Unknown-0c hint"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ── block_size key separation ─────────────────────────────────────────────────

/// A verdict profiled at block_size=K must not be reused when K changes.
/// Different block sizes produce different hashes (and therefore different hint
/// files), so a change in `--draft-block-size` / `MLXCEL_DRAFT_BLOCK_SIZE`
/// triggers a fresh profiling window rather than inheriting the old verdict.
#[test]
fn block_size_change_produces_different_key_and_re_profiles() {
    let k4 = PolicyKey::new("t".into(), "d".into(), "hw".into(), 4);
    let k8 = PolicyKey::new("t".into(), "d".into(), "hw".into(), 8);
    assert_ne!(
        k4.hash(),
        k8.hash(),
        "keys differing only in block_size must hash differently"
    );
    assert_ne!(k4.display(), k8.display());

    // A hint saved at K=4 must not load for K=8 (different file, different
    // key check), and vice versa.
    let dir = unique_temp_dir("block-size-sep");
    let store = PolicyStore::with_dir(Some(dir.clone()));

    let hint4 = PolicyHint::new(&k4, Verdict::Enable, 0.75, 4, false);
    store.save(&hint4).expect("save K=4 hint");

    // Loading with the same key (K=4) succeeds.
    assert!(
        store.load(&k4).is_some(),
        "same block_size must load the hint"
    );
    // Loading with a different block_size (K=8) returns None; re-profile.
    assert!(
        store.load(&k8).is_none(),
        "different block_size must not load the hint (triggers re-profile)"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ── load degradation (LOW-3) ──────────────────────────────────────────────────

/// `PolicyStore::load` must return `None` (degrade to re-profile, no panic) on
/// truncated or garbage JSON. The `.ok()?` on `serde_json::from_str` covers
/// this; the test pins the contract so a future refactor cannot break it.
#[test]
fn load_returns_none_on_garbage_json() {
    let dir = unique_temp_dir("garbage-json");
    std::fs::create_dir_all(&dir).expect("create dir");
    let store = PolicyStore::with_dir(Some(dir.clone()));
    // Write garbage directly to the path where load would look.
    let k = key();
    let path = dir.join(format!("{}.json", k.hash()));
    std::fs::write(&path, b"this is not json {{{{").expect("write garbage");
    assert!(
        store.load(&k).is_none(),
        "garbage JSON must degrade to None, not panic"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `PolicyStore::load` must return `None` on a hint whose version field does
/// not match `HINT_VERSION`. The version check covers schema changes (e.g.
/// the v1 -> v2 addition of `block_size`); old hints are silently discarded
/// and the pairing re-profiles rather than crashing or handing back a stale
/// verdict.
#[test]
fn load_returns_none_on_version_mismatch() {
    let dir = unique_temp_dir("version-mismatch");
    std::fs::create_dir_all(&dir).expect("create dir");
    let store = PolicyStore::with_dir(Some(dir.clone()));
    let k = key();

    // Write a hint with a deliberately wrong version (0 instead of HINT_VERSION).
    let stale_json = serde_json::json!({
        "version": 0u32,
        "target": "target-model",
        "drafter": "drafter-model",
        "hardware": "M5-16c",
        "block_size": 4u32,
        "verdict": "enable",
        "acceptance_rate": 0.75,
        "samples": 4,
    });
    let path = dir.join(format!("{}.json", k.hash()));
    std::fs::write(
        &path,
        serde_json::to_string(&stale_json).unwrap().as_bytes(),
    )
    .expect("write stale hint");
    assert!(
        store.load(&k).is_none(),
        "version mismatch must degrade to None and trigger re-profile"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ── exactness contract ────────────────────────────────────────────────────────

#[test]
fn profile_sample_carries_no_token_level_data() {
    // The policy is decision-only: it consumes coarse round counts and
    // latencies, never tokens. This compile-time/structural pin guarantees the
    // policy cannot observe or mutate emitted tokens, so MTP's temperature-0
    // byte-identity with classic decode is unaffected by any verdict. The
    // realized byte-identity is validated on real models by the orchestrator
    // and by the greedy-parity gate in mlxcel_core::speculative::mtp::tests.
    let summary = MtpAcceptanceSummary {
        effective_block_min: 0,
        effective_block_max: 0,
        rounds: 8,
        proposed_tokens: 24,
        accepted_draft_tokens: 18,
        draft_ms: 8.0,
        verify_forward_ms: 32.0,
        ..Default::default()
    };
    let profile = MtpBurstProfile::from_summary(summary, 1, 256);
    // Only aggregate counts, latencies, batch size, and prompt length: the
    // exact fields the issue lists. No token ids, no prompt bytes.
    assert_eq!(profile.batch_size, 1);
    assert_eq!(profile.prompt_len, 256);
    assert_eq!(profile.rounds, 8);
    assert_eq!(profile.accepted_draft_tokens, 18);
    assert_eq!(profile.proposed_tokens, 24);
}

// ── measured-cost estimator (issue #736) ─────────────────────────────────────

/// Build a probe-bearing profile sample with explicit per-round means:
/// `rounds` speculative rounds plus `probe_rounds` classic-step probes at
/// `classic_ms_per_probe` each.
#[allow(clippy::too_many_arguments)]
fn measured_sample(
    rounds: usize,
    proposed_per_round: usize,
    accepted_total: usize,
    draft_ms_per_round: f64,
    verify_ms_per_round: f64,
    overhead_ms_per_round: f64,
    probe_rounds: usize,
    classic_ms_per_probe: f64,
) -> MtpBurstProfile {
    MtpBurstProfile::from_summary(
        MtpAcceptanceSummary {
            effective_block_min: 0,
            effective_block_max: 0,
            rounds,
            proposed_tokens: proposed_per_round * rounds,
            accepted_draft_tokens: accepted_total,
            draft_ms: draft_ms_per_round * rounds as f64,
            verify_forward_ms: verify_ms_per_round * rounds as f64,
            overhead_ms: overhead_ms_per_round * rounds as f64,
            probe_rounds,
            probe_ms: classic_ms_per_probe * probe_rounds as f64,
        },
        1,
        128,
    )
}

#[test]
fn estimate_speedup_measured_matches_closed_form() {
    // (accepted_len + 1) * classic_step_ms / round_ms.
    let s = estimate_speedup_measured(1.0, 98.0, 70.0).expect("finite");
    assert!((s - 2.0 * 70.0 / 98.0).abs() < 1e-9, "got {s}");
    // Guards: non-positive or non-finite inputs yield no estimate.
    assert_eq!(estimate_speedup_measured(1.0, 0.0, 70.0), None);
    assert_eq!(estimate_speedup_measured(1.0, 98.0, 0.0), None);
    assert_eq!(estimate_speedup_measured(-0.1, 98.0, 70.0), None);
    assert_eq!(estimate_speedup_measured(1.0, f64::NAN, 70.0), None);
    assert_eq!(estimate_speedup_measured(1.0, 98.0, f64::INFINITY), None);
}

#[test]
fn measured_estimator_enables_post_725_gb10_pairing() {
    // GB10 post-#725 multirow-qmv shape (qmv-multirow-gb10-2026-07-11.md):
    // classic step ~72 ms, K=4 round ~98 ms (verify 80 + drafter 12 +
    // overhead 6), accepted_len ~1.07. Measured speedup =
    // 2.07 * 72 / 98 = 1.52 >= ENABLE_SPEEDUP_FLOOR. The pre-#736 sqrt(K)
    // heuristic landed this same profile at ~1.0 (the decline boundary),
    // which is exactly the wrong-direction error this estimator removes.
    let policy = adaptive_policy_hw(true, false, /* compute_bound */ true);
    assert!(!policy.static_default(), "static default declines here");
    let s = measured_sample(10, 3, 11, 12.0, 80.0, 6.0, 2, 72.0);
    let policy = drive(policy, s, PROFILE_SAMPLE_TARGET);
    assert!(policy.is_settled());
    assert!(
        policy.should_attempt_b1(),
        "measured estimator must enable the favorable post-#725 GB10 pairing \
         even against a static decline"
    );
}

#[test]
fn measured_estimator_declines_pre_725_shape_with_margin() {
    // Pre-#725 per-row-qmv shape: classic step ~69 ms but the K=4 verify ran
    // as ~4 narrow forwards (round ~269 ms), accepted_len ~1.05. Measured
    // speedup = 2.05 * 69 / 269 = 0.53, well under DECLINE_SPEEDUP_CEIL: the
    // decline is settled with margin rather than at the boundary.
    let est = estimate_speedup_measured(1.05, 269.0, 69.0).expect("finite");
    assert!(
        est < 0.6,
        "pre-#725 shape must decline with clear margin, got {est}"
    );
    let policy = adaptive_policy_hw(false, false, /* compute_bound */ true);
    assert!(policy.static_default(), "static default enables here");
    let s = measured_sample(10, 3, 10, 6.0, 260.0, 3.0, 2, 69.0);
    let policy = drive(policy, s, PROFILE_SAMPLE_TARGET);
    assert!(policy.is_settled());
    assert!(
        !policy.should_attempt_b1(),
        "measured estimator must decline the pre-#725 shape, overriding the \
         static enable"
    );
}

#[test]
fn measured_estimator_apple_verdicts_stay_correct() {
    // M5 Max 12B Unified shape (gemma4-mtp-speculative-decoding.md, measured
    // 1.87x): classic ~25.6 ms, round ~31 ms, accepted_len ~1.4. Measured
    // speedup = 2.4 * 25.6 / 31 = 1.98 -> Enable, matching the shipped
    // default and the real measurement.
    let m5 = adaptive_policy_hw(false, true, /* compute_bound */ false);
    let s = measured_sample(10, 3, 14, 3.0, 26.0, 2.0, 2, 25.6);
    let m5 = drive(m5, s, PROFILE_SAMPLE_TARGET);
    assert!(m5.is_settled());
    assert!(m5.should_attempt_b1(), "M5-like pairing must stay enabled");

    // M1 Ultra 31B shape (#165, measured 0.75-0.96x regression): the older
    // GPU's verify does not amortize, which the probe measurement exposes
    // directly (classic ~22 ms vs verify ~55 ms). Measured speedup =
    // 2.0 * 22 / 70 = 0.63 -> Decline, matching the shipped per-hardware
    // default without any hardware heuristic.
    let m1u = adaptive_policy_hw(true, false, /* compute_bound */ false);
    let s = measured_sample(10, 3, 10, 12.0, 55.0, 3.0, 2, 22.0);
    let m1u = drive(m1u, s, PROFILE_SAMPLE_TARGET);
    assert!(m1u.is_settled());
    assert!(
        !m1u.should_attempt_b1(),
        "M1-Ultra-like pairing must stay declined"
    );
}

#[test]
fn heuristic_fallback_engages_without_probe_data() {
    // No probe rounds in the window -> classic_step_ms is None -> the
    // pre-#736 shape heuristic decides, preserving the existing behavior
    // for bursts that never ran a probe.
    let mut acc = ProfileAccumulator::default();
    acc.add(&sample(10, 3, 2, 1.0, 4.0));
    assert_eq!(acc.classic_step_ms(), None);
    assert_eq!(acc.estimated_speedup_measured(), None);
    assert!(acc.estimated_speedup_scaled(1.0).is_some());
}

#[test]
fn accumulator_folds_probe_only_samples_without_counting_them() {
    // A burst whose whole budget went to probes (rounds == 0) carries no
    // speculative signal and must not count toward PROFILE_SAMPLE_TARGET,
    // but its classic-step measurement is still real and is folded in.
    let mut acc = ProfileAccumulator::default();
    acc.add(&measured_sample(0, 0, 0, 0.0, 0.0, 0.0, 2, 70.0));
    assert_eq!(acc.samples(), 0, "probe-only samples do not count");
    assert_eq!(acc.classic_step_ms(), Some(70.0));
    acc.add(&measured_sample(10, 3, 11, 12.0, 80.0, 6.0, 2, 74.0));
    assert_eq!(acc.samples(), 1);
    let classic = acc.classic_step_ms().expect("probe signal");
    assert!(
        (classic - 72.0).abs() < 1e-9,
        "median of per-burst means {{70, 74}}, got {classic}"
    );
}

#[test]
fn classic_step_median_discards_first_burst_jit_pollution() {
    // Measured on GB10: the first profiled burst's probes absorb the one-time
    // CUDA kernel/graph compilation for the [1, 1] verify shape (~1.6 s per
    // probe vs the ~74 ms steady state). A plain mean would report ~450 ms and
    // inflate the speedup estimate by ~6x; the median of per-burst means must
    // land on the steady state instead.
    let mut acc = ProfileAccumulator::default();
    acc.add(&measured_sample(10, 3, 11, 12.0, 80.0, 6.0, 2, 1575.8));
    acc.add(&measured_sample(10, 3, 11, 12.0, 80.0, 6.0, 2, 73.8));
    acc.add(&measured_sample(10, 3, 11, 12.0, 80.0, 6.0, 2, 74.6));
    acc.add(&measured_sample(10, 3, 11, 12.0, 80.0, 6.0, 2, 75.0));
    let classic = acc.classic_step_ms().expect("probe signal");
    assert!(
        (73.0..76.0).contains(&classic),
        "median must sit in the steady-state band, got {classic}"
    );
    // And the resulting estimate stays in a sane range (the polluted mean
    // would have produced ~11x here).
    let est = acc.estimated_speedup_measured().expect("estimate");
    assert!(
        (1.0..3.0).contains(&est),
        "estimate must be physically plausible, got {est}"
    );
}

#[test]
fn probe_rounds_requested_only_while_profiling() {
    let mut policy = adaptive_policy(false, true);
    assert_eq!(
        policy.profile_probe_rounds(),
        PROFILE_PROBE_ROUNDS_PER_BURST,
        "profiling bursts must run classic-step probes"
    );
    for _ in 0..PROFILE_SAMPLE_TARGET {
        policy.record_b1_sample(favorable_sample());
    }
    assert!(policy.is_settled());
    assert_eq!(
        policy.profile_probe_rounds(),
        0,
        "settled policies must not pay any probe cost"
    );

    let forced = MtpPolicy::from_parts(
        key(),
        false,
        true,
        false,
        false,
        Some(true),
        PolicyStore::with_dir(None),
    );
    assert_eq!(
        forced.profile_probe_rounds(),
        0,
        "forced policies never probe"
    );
}

// ── published snapshot (issue #1257) ─────────────────────────────────────────

#[test]
fn snapshot_while_profiling_reports_no_verdict_and_the_running_sample_count() {
    let mut policy = adaptive_policy(true, false);

    let fresh = policy.snapshot();
    assert_eq!(fresh.status, MtpPolicyStatus::Profiling);
    assert_eq!(fresh.reason, None);
    assert_eq!(fresh.verdict, None);
    assert_eq!(
        fresh.mtp_enabled,
        Some(true),
        "profiling forces the burst on to collect a sample"
    );
    assert_eq!(fresh.samples, 0);
    assert_eq!(fresh.samples_required, PROFILE_SAMPLE_TARGET);
    assert_eq!(fresh.samples_remaining(), Some(PROFILE_SAMPLE_TARGET));
    assert_eq!(
        fresh.acceptance_rate, None,
        "nothing measured yet, so no rate is claimed"
    );
    // The key fields are what let a consumer confirm the state describes the
    // pairing it is showing.
    assert_eq!(fresh.target.as_deref(), Some("target-model"));
    assert_eq!(fresh.drafter.as_deref(), Some("drafter-model"));
    assert_eq!(fresh.hardware.as_deref(), Some("M5-16c"));
    assert_eq!(fresh.block_size, Some(4));

    policy.record_b1_sample(favorable_sample());
    let partial = policy.snapshot();
    assert_eq!(partial.status, MtpPolicyStatus::Profiling);
    assert_eq!(partial.samples, 1);
    assert_eq!(partial.samples_remaining(), Some(PROFILE_SAMPLE_TARGET - 1));
    assert!(
        partial.acceptance_rate.is_some_and(|r| r > 0.0),
        "a landed sample yields a running acceptance rate"
    );
}

#[test]
fn snapshot_after_settling_reports_the_verdict_and_the_measurement() {
    // Batch-capable target on generation 13: static default declines, so a
    // favorable profile settling to ENABLE proves the verdict is the measured
    // one and not the static fallback.
    let policy = drive(
        adaptive_policy(true, false),
        favorable_sample(),
        PROFILE_SAMPLE_TARGET,
    );

    let snap = policy.snapshot();
    assert_eq!(snap.status, MtpPolicyStatus::Settled);
    assert_eq!(snap.verdict, Some(Verdict::Enable));
    assert_eq!(snap.mtp_enabled, Some(true));
    assert_eq!(snap.samples, PROFILE_SAMPLE_TARGET);
    assert_eq!(
        snap.samples_remaining(),
        None,
        "a settled window has nothing pending"
    );
    assert!(snap.acceptance_rate.is_some_and(|r| r > 0.0));
}

#[test]
fn snapshot_after_declining_reports_decline_and_a_closed_gate() {
    let policy = drive(
        adaptive_policy(false, false),
        unfavorable_sample(),
        PROFILE_SAMPLE_TARGET,
    );

    let snap = policy.snapshot();
    assert_eq!(snap.status, MtpPolicyStatus::Settled);
    assert_eq!(snap.verdict, Some(Verdict::Decline));
    assert_eq!(snap.mtp_enabled, Some(false));
}

#[test]
fn snapshot_of_a_forced_policy_is_not_reported_as_settled() {
    let policy = MtpPolicy::from_parts(
        key(),
        true,
        false,
        false,
        false,
        Some(true),
        PolicyStore::with_dir(None),
    );

    let snap = policy.snapshot();
    // An env pin measured nothing. Reporting it as `Settled` would tell a
    // consumer this machine measured MTP as worthwhile here.
    assert_eq!(snap.status, MtpPolicyStatus::Forced);
    assert_eq!(snap.verdict, None);
    assert_eq!(snap.acceptance_rate, None);
    assert_eq!(snap.samples, 0);
    assert_eq!(snap.samples_remaining(), None);
    // The live gate is still knowable and still reported.
    assert_eq!(snap.mtp_enabled, Some(true));
}

#[test]
fn snapshot_of_a_verdict_restored_from_disk_carries_the_hints_measurement() {
    let dir = unique_temp_dir("snapshot-reload");
    let store = PolicyStore::with_dir(Some(dir.clone()));
    let settled = drive(
        MtpPolicy::from_parts(key(), true, false, false, false, None, store.clone()),
        favorable_sample(),
        PROFILE_SAMPLE_TARGET,
    );
    let settled_snap = settled.snapshot();

    // A restart on the same pairing loads the hint instead of re-profiling.
    // Its published view must be indistinguishable from the one the profiling
    // process published, or a consumer would see the verdict change shape
    // across a restart that changed nothing.
    let reloaded = MtpPolicy::from_parts(key(), true, false, false, false, None, store);
    let reloaded_snap = reloaded.snapshot();

    assert_eq!(reloaded_snap.status, MtpPolicyStatus::Settled);
    assert_eq!(reloaded_snap, settled_snap);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn snapshot_acceptance_rate_matches_the_persisted_hint_exactly() {
    let dir = unique_temp_dir("snapshot-rate");
    let store = PolicyStore::with_dir(Some(dir.clone()));
    let policy = drive(
        MtpPolicy::from_parts(key(), true, false, false, false, None, store),
        favorable_sample(),
        PROFILE_SAMPLE_TARGET,
    );

    // A consumer may compare the endpoint against the hint file during the
    // migration off the file read, so the two must not differ by a rounding
    // step.
    let hint_path = dir.join(format!("{}.json", key().hash()));
    let raw = std::fs::read_to_string(&hint_path).expect("hint written");
    let hint: PolicyHint = serde_json::from_str(&raw).expect("hint parses");
    let snap = policy.snapshot();
    assert_eq!(snap.acceptance_rate, Some(hint.acceptance_rate));
    assert_eq!(snap.samples, hint.samples);
    assert_eq!(snap.verdict, Some(hint.verdict));
    assert_eq!(snap.block_size, Some(hint.block_size));
    assert_eq!(snap.target.as_deref(), Some(hint.target.as_str()));
    assert_eq!(snap.drafter.as_deref(), Some(hint.drafter.as_str()));
    assert_eq!(snap.hardware.as_deref(), Some(hint.hardware.as_str()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unavailable_snapshot_reports_its_reason_and_no_pairing() {
    let snap =
        MtpPolicySnapshot::unavailable(MtpPolicyUnavailableReason::AdaptiveDisabled, Some(true));

    assert_eq!(snap.status, MtpPolicyStatus::Unavailable);
    assert_eq!(
        snap.reason,
        Some(MtpPolicyUnavailableReason::AdaptiveDisabled)
    );
    assert_eq!(snap.target, None);
    assert_eq!(snap.drafter, None);
    assert_eq!(snap.hardware, None);
    assert_eq!(snap.block_size, None);
    assert_eq!(snap.verdict, None);
    assert_eq!(snap.samples, 0);
    assert_eq!(snap.samples_remaining(), None);
    assert_eq!(
        snap.samples_required, PROFILE_SAMPLE_TARGET,
        "the window size is a constant worth reporting even with no policy"
    );
    // With the adaptive path off the static gate still decides, so the live
    // answer is reported rather than left null.
    assert_eq!(snap.mtp_enabled, Some(true));
}

#[test]
fn wire_labels_are_stable() {
    // These strings are the endpoint contract (issue #1257): a consumer
    // matches on them, so changing one is a schema-version bump.
    assert_eq!(MtpPolicyStatus::Unavailable.as_str(), "unavailable");
    assert_eq!(MtpPolicyStatus::Forced.as_str(), "forced");
    assert_eq!(MtpPolicyStatus::Profiling.as_str(), "profiling");
    assert_eq!(MtpPolicyStatus::Settled.as_str(), "settled");
    assert_eq!(
        MtpPolicyUnavailableReason::NoMtpDispatch.as_str(),
        "no_mtp_dispatch"
    );
    assert_eq!(
        MtpPolicyUnavailableReason::DflashDispatch.as_str(),
        "dflash_dispatch"
    );
    assert_eq!(
        MtpPolicyUnavailableReason::AdaptiveDisabled.as_str(),
        "adaptive_disabled"
    );
    assert_eq!(
        MtpPolicyUnavailableReason::WorkerNotReady.as_str(),
        "worker_not_ready"
    );
}

#[test]
fn a_dflash_pairing_is_named_without_a_policy() {
    // Issue #3374: a DFlash dispatch has no adaptive policy, but the endpoint
    // still names the pairing so a consumer can show what is served.
    let snapshot = MtpPolicySnapshot::dflash_dispatch(
        "inkling-2-mini".to_string(),
        "inkling-2-mini".to_string(),
        8,
    );
    assert_eq!(snapshot.status, MtpPolicyStatus::Unavailable);
    assert_eq!(
        snapshot.reason,
        Some(MtpPolicyUnavailableReason::DflashDispatch)
    );
    assert_eq!(snapshot.target.as_deref(), Some("inkling-2-mini"));
    assert_eq!(snapshot.drafter.as_deref(), Some("inkling-2-mini"));
    assert_eq!(snapshot.block_size, Some(8));
    assert!(snapshot.hardware.is_some());
    assert_eq!(snapshot.mtp_enabled, Some(false));
    assert_eq!(snapshot.verdict, None);
    assert_eq!(snapshot.samples, 0);
}

const KNOWN_SLOWER: &str = "a test verify block known to cost more than classic decode";

/// Issue #4336: a target whose verify block is known to cost more than
/// classic decode is declined without a profiling window. The verdict is a
/// decline that measured nothing, publishes its reason, and leaves the hint
/// store alone: a verdict restored from it does not survive, and none is
/// written (`initialize` does not read one at all, see
/// `known_slower_pairing_reads_no_persisted_hint`).
#[test]
fn known_slower_verify_declines_without_profiling_or_persisting() {
    let dir = unique_temp_dir("known-slower");
    // A persisted enable must not override the known-slower decline.
    let store = PolicyStore::with_dir(Some(dir.clone()));
    store
        .save(&PolicyHint::new(&key(), Verdict::Enable, 0.9, 4, false))
        .expect("seed a hint");
    let mut policy = MtpPolicy::from_parts(key(), true, true, false, true, None, store)
        .with_verify_slower_than_decode(Some(KNOWN_SLOWER));
    assert!(!policy.should_attempt_b1());
    assert!(!policy.is_profiling());
    assert!(policy.is_settled());
    assert_eq!(policy.profile_probe_rounds(), 0);

    policy.record_b1_sample(favorable_sample());
    assert!(!policy.should_attempt_b1(), "samples do not reopen it");

    let snapshot = policy.snapshot();
    assert_eq!(snapshot.status, MtpPolicyStatus::Settled);
    assert_eq!(snapshot.verdict, Some(Verdict::Decline));
    assert_eq!(snapshot.mtp_enabled, Some(false));
    assert_eq!(snapshot.acceptance_rate, None);
    assert_eq!(snapshot.samples, 0);
    assert_eq!(snapshot.decline_detail.as_deref(), Some(KNOWN_SLOWER));
    assert_eq!(snapshot.samples_remaining(), None);

    let hint = PolicyStore::with_dir(Some(dir.clone()))
        .load(&key())
        .expect("the seeded hint is still there");
    assert_eq!(
        hint.verdict,
        Verdict::Enable,
        "the stored hint is untouched"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `MLXCEL_ENABLE_MTP_B1` still pins the burst over a known-slower verify,
/// and a target that is not known to be slower profiles as before.
#[test]
fn known_slower_verify_leaves_a_forced_or_unknown_policy_alone() {
    for forced in [true, false] {
        let policy = MtpPolicy::from_parts(
            key(),
            true,
            false,
            false,
            true,
            Some(forced),
            PolicyStore::with_dir(None),
        )
        .with_verify_slower_than_decode(Some(KNOWN_SLOWER));
        assert_eq!(policy.should_attempt_b1(), forced);
        assert_eq!(policy.snapshot().status, MtpPolicyStatus::Forced);
        assert_eq!(policy.snapshot().decline_detail, None);
    }
    let policy = adaptive_policy(true, false).with_verify_slower_than_decode(None);
    assert!(policy.is_profiling());
    assert!(policy.should_attempt_b1());
    assert_eq!(policy.snapshot().decline_detail, None);
}

/// The static B = 1 gate (`MLXCEL_MTP_ADAPTIVE=0`) declines a known-slower
/// verify unless `MLXCEL_ENABLE_MTP_B1` pins it, in either direction.
#[test]
fn static_gate_declines_a_known_slower_verify_unless_pinned() {
    assert!(static_b1_gate(None, true, None));
    assert!(!static_b1_gate(None, false, None));
    assert!(!static_b1_gate(None, true, Some(KNOWN_SLOWER)));
    assert!(static_b1_gate(Some("1"), false, Some(KNOWN_SLOWER)));
    assert!(!static_b1_gate(Some("0"), true, None));
}

/// Issue #4336: `initialize` gives a known-slower pairing no hint store
/// unless `MLXCEL_ENABLE_MTP_B1` pins it, so a verdict an earlier profiling
/// run left on disk is neither read nor overwritten; every other pairing
/// keeps the cache root.
#[test]
fn known_slower_pairing_reads_no_persisted_hint() {
    let cache_root = PolicyStore::from_cache_root().dir;
    assert_eq!(PolicyStore::for_pairing(Some(KNOWN_SLOWER), None).dir, None);
    for force in [Some(true), Some(false)] {
        assert_eq!(
            PolicyStore::for_pairing(Some(KNOWN_SLOWER), force).dir,
            cache_root
        );
    }
    assert_eq!(PolicyStore::for_pairing(None, None).dir, cache_root);
}
