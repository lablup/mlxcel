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

//! Unit coverage for the block-vs-chain exactness gate's decision logic.
//!
//! The probe itself needs a Metal device and a checkpoint; the comparison
//! and the memo do not, and they are where a wrong answer would silently
//! re-open the contract. Everything here runs on any host.

use super::{
    BlockChainExactness, ProbeFamily, ProbeKey, cached_exactness_verdict,
    compare_block_against_chain, mtp_exactness_gate, seed_decision_for_test,
};
use std::sync::atomic::{AtomicUsize, Ordering};

fn key(block_size: u32) -> ProbeKey {
    ProbeKey {
        family: ProbeFamily::Qwen35,
        block_size,
        hidden_size: 5120,
        num_hidden_layers: 64,
    }
}

#[test]
fn identical_arms_compare_equal() {
    let block = vec![vec![1u8, 2, 3], vec![4, 5, 6]];
    let chain = block.clone();
    assert_eq!(
        compare_block_against_chain(&block, &chain),
        BlockChainExactness::Equal
    );
}

#[test]
fn a_single_differing_byte_is_a_divergence_with_the_first_position() {
    let block = vec![vec![1u8, 2, 3], vec![4, 5, 6], vec![7, 8, 9]];
    let mut chain = block.clone();
    chain[1][2] = 0xff;
    chain[2][0] = 0xff;
    match compare_block_against_chain(&block, &chain) {
        BlockChainExactness::Diverges {
            position,
            differing_bytes,
            total_bytes,
        } => {
            assert_eq!(position, 1, "must report the FIRST diverging position");
            assert_eq!(differing_bytes, 1);
            assert_eq!(total_bytes, 3);
        }
        other => panic!("expected a divergence, got {other:?}"),
    }
}

#[test]
fn an_empty_or_ragged_comparison_is_not_a_pass() {
    // The failure this guards: a probe that produced nothing must never be
    // indistinguishable from a probe that produced agreement.
    assert!(!compare_block_against_chain(&[], &[]).is_equal());
    let block = vec![vec![1u8, 2, 3]];
    let short = vec![vec![1u8, 2]];
    assert!(!compare_block_against_chain(&block, &short).is_equal());
    let two = vec![vec![1u8], vec![2u8]];
    assert!(!compare_block_against_chain(&block, &two).is_equal());
}

#[test]
fn not_run_is_a_decline() {
    assert!(!BlockChainExactness::NotRun("no metal").is_equal());
}

#[test]
fn the_gate_runs_the_probe_once_per_key_and_caches_the_decision() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    // A block width no other test in this process uses, so the shared memo
    // cannot cross-contaminate.
    let k = key(9001);
    let probe = || {
        CALLS.fetch_add(1, Ordering::SeqCst);
        BlockChainExactness::Equal
    };
    assert!(mtp_exactness_gate(k, probe));
    assert!(mtp_exactness_gate(k, || {
        CALLS.fetch_add(1, Ordering::SeqCst);
        BlockChainExactness::Equal
    }));
    assert_eq!(
        CALLS.load(Ordering::SeqCst),
        1,
        "the second call must be served from the memo, not re-measured"
    );
}

#[test]
fn a_diverging_probe_declines_unless_the_override_is_set() {
    // `allow_inexact()` caches the env read for the process lifetime, so
    // this test asserts against whatever the ambient value is rather than
    // mutating the environment under other tests. Either way the gate's
    // decision must equal the override, never "equal by accident".
    let k = key(9002);
    let decision = mtp_exactness_gate(k, || BlockChainExactness::Diverges {
        position: 0,
        differing_bytes: 4,
        total_bytes: 1024,
    });
    assert_eq!(
        decision,
        super::allow_inexact(),
        "a diverging probe may only engage MTP when MLXCEL_MTP_ALLOW_INEXACT is set"
    );
}

/// A probe that diverges under `qmv_wide` and agrees without it must engage
/// MTP rather than decline, because that is the whole point of the retry
/// (#1187): on Apple GPU generation 15 and later the `M >= 2` kernel split is
/// the only thing breaking the contract, and turning it off restores it.
///
/// The control flow is what this pins, not the kernel selection. On a build
/// without the Metal backend the switch is inert, so the second call sees the
/// same hardware as the first; the stateful closure stands in for the change
/// the switch makes on hardware that has it. An unpinned process must reach
/// the probe exactly twice and engage; an ambient operator pin skips retry.
#[test]
fn a_probe_that_only_diverges_under_qmv_wide_engages_after_the_retry() {
    let k = key(9005);
    let initial_switch = super::qmv_wide_switch_get();
    let mut calls = 0;
    let decision = mtp_exactness_gate(k, || {
        calls += 1;
        if calls == 1 {
            BlockChainExactness::Diverges {
                position: 0,
                differing_bytes: 165_506,
                total_bytes: 496_640,
            }
        } else {
            BlockChainExactness::Equal
        }
    });
    if super::qmv_wide_pinned_by_operator() {
        assert_eq!(calls, 1, "an operator pin must skip the retry");
        assert_eq!(decision, super::allow_inexact());
        assert_eq!(super::qmv_wide_switch_get(), initial_switch);
    } else {
        assert!(
            decision,
            "an exact retry without qmv_wide must engage MTP, not decline"
        );
        assert_eq!(calls, 2, "the gate must re-probe exactly once");
        assert!(
            !super::qmv_wide_switch_get(),
            "an exact retry keeps narrow selected"
        );
    }
}

/// The retry must not fire when the operator pinned the kernel themselves.
///
/// Only assertable when `MLXCEL_QMV_WIDE` is actually set in the ambient
/// environment, because the pin is read once per process like the other
/// switches; otherwise this asserts the ordinary diverging-probe contract,
/// which is the same thing the retry-less build does.
#[test]
fn a_pinned_qmv_wide_skips_the_retry() {
    let pinned = std::env::var("MLXCEL_QMV_WIDE").is_ok();
    let k = key(9006);
    let mut calls = 0;
    let decision = mtp_exactness_gate(k, || {
        calls += 1;
        if calls == 1 {
            BlockChainExactness::Diverges {
                position: 0,
                differing_bytes: 4,
                total_bytes: 1024,
            }
        } else {
            BlockChainExactness::Equal
        }
    });
    if pinned {
        assert_eq!(calls, 1, "a pinned MLXCEL_QMV_WIDE must skip the re-probe");
        assert_eq!(decision, super::allow_inexact());
    } else {
        assert_eq!(calls, 2, "an unpinned build must re-probe");
        assert!(decision);
    }
}

/// Without the Metal backend `qmv_wide` does not exist, so there is nothing
/// to retry: the gate must decline on the first verdict instead of paying a
/// second probe and logging a lever it never had (GB10 / CUDA, Gemma 4 31B).
#[test]
fn a_backend_without_qmv_wide_skips_the_retry() {
    // Restore on drop so a failing assertion cannot leak the toggle into a
    // later test on this thread (`--test-threads=1` shares one).
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            super::TEST_QMV_WIDE_APPLICABLE.with(|c| c.set(true));
        }
    }
    let _restore = Restore;
    super::TEST_QMV_WIDE_APPLICABLE.with(|c| c.set(false));
    let k = key(9007);
    let mut calls = 0;
    let decision = mtp_exactness_gate(k, || {
        calls += 1;
        if calls == 1 {
            BlockChainExactness::Diverges {
                position: 0,
                differing_bytes: 226_171,
                total_bytes: 524_288,
            }
        } else {
            BlockChainExactness::Equal
        }
    });
    assert_eq!(calls, 1, "no qmv_wide lever means no re-probe");
    assert_eq!(decision, super::allow_inexact());
    let reason = super::decline_reason(9007);
    if !super::allow_inexact() {
        let reason = reason.expect("a decline records its reason");
        assert!(
            !reason.contains("Retry with qmv_wide disabled:"),
            "the reason must not report a narrow measurement that never ran: {reason}"
        );
        if super::qmv_wide_pinned_by_operator() {
            assert!(reason.contains("retry was skipped"), "{reason}");
        } else {
            assert!(!reason.contains("qmv_wide"), "{reason}");
        }
    }
}

#[test]
fn targets_of_different_families_with_equal_dimensions_do_not_share_a_verdict() {
    // #4401: the memo is process-wide, so two architectures that happen to
    // share a hidden size, layer count and width must still be measured
    // separately. Widths no other test in this process uses.
    let qwen35 = key(9101);
    let gemma4 = ProbeKey {
        family: ProbeFamily::Gemma4,
        ..qwen35
    };
    seed_decision_for_test(qwen35, false);
    assert_eq!(cached_exactness_verdict(qwen35), Some(false));
    assert_eq!(
        cached_exactness_verdict(gemma4),
        None,
        "a Gemma 4 target must not inherit the Qwen 3.5 verdict"
    );

    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let probe = || {
        CALLS.fetch_add(1, Ordering::SeqCst);
        BlockChainExactness::Equal
    };
    let first = key(9102);
    let second = ProbeKey {
        family: ProbeFamily::Inkling2,
        ..first
    };
    assert!(mtp_exactness_gate(first, probe));
    assert!(mtp_exactness_gate(second, probe));
    assert_eq!(
        CALLS.load(Ordering::SeqCst),
        2,
        "each family must run its own probe"
    );
}

#[test]
fn different_block_widths_are_measured_separately() {
    // The whole point of probing: byte-identity holds at one block width
    // and not at another on the same host (M1 Ultra passes at 3, fails at
    // 12), so the memo key must carry the width.
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let bump = || {
        CALLS.fetch_add(1, Ordering::SeqCst);
        BlockChainExactness::Equal
    };
    assert!(mtp_exactness_gate(key(9003), bump));
    assert!(mtp_exactness_gate(key(9004), bump));
    assert_eq!(CALLS.load(Ordering::SeqCst), 2);
}

#[test]
fn reason_strings_name_the_position_and_the_byte_counts() {
    let reason = BlockChainExactness::Diverges {
        position: 2,
        differing_bytes: 17,
        total_bytes: 496640,
    }
    .reason();
    assert!(reason.contains('2'), "{reason}");
    assert!(reason.contains("17"), "{reason}");
    assert!(reason.contains("496640"), "{reason}");
}

/// A decline records its reason beside the memoized decision, so the
/// server's policy endpoint can say why MTP is not running without
/// re-probing (issue #1298). A pass records nothing.
#[test]
fn a_decline_records_its_reason_and_a_pass_does_not() {
    let declined = key(9105);
    let decision = mtp_exactness_gate(declined, || BlockChainExactness::Diverges {
        position: 0,
        differing_bytes: 7,
        total_bytes: 100,
    });
    assert!(!decision);
    let reason = super::decline_reason(9105).expect("a decline records its reason");
    assert!(
        reason.contains("differs from the single-token chain"),
        "{reason}"
    );
    if super::qmv_wide_pinned_by_operator() {
        assert!(reason.contains("retry was skipped"), "{reason}");
    } else {
        assert!(
            reason.contains("Retry with qmv_wide disabled:"),
            "the retry outcome is part of the story: {reason}"
        );
    }

    assert!(mtp_exactness_gate(key(9106), || BlockChainExactness::Equal));
    assert_eq!(super::decline_reason(9106), None);
}

#[test]
fn localized_divergence_is_preserved_in_decline_reason() {
    let k = key(9199);
    let decision = mtp_exactness_gate(k, || BlockChainExactness::Localized {
        verdict: Box::new(BlockChainExactness::Diverges {
            position: 0,
            differing_bytes: 4,
            total_bytes: 16,
        }),
        location: "first divergence: layer 5 (full_attention) attention output at position 0"
            .to_owned(),
    });
    if !decision {
        assert!(
            super::decline_reason(9199)
                .unwrap()
                .contains("layer 5 (full_attention) attention output")
        );
    }
}

#[test]
fn failed_retry_preserves_both_locations_and_restores_the_switch() {
    let initial = BlockChainExactness::Localized {
        verdict: Box::new(BlockChainExactness::Diverges {
            position: 0,
            differing_bytes: 240460,
            total_bytes: 524288,
        }),
        location: "first divergence: layer 0 sliding_attention".to_owned(),
    };
    let narrow = BlockChainExactness::Localized {
        verdict: Box::new(BlockChainExactness::Diverges {
            position: 2,
            differing_bytes: 17,
            total_bytes: 524288,
        }),
        location: "first divergence: layer 5 full_attention".to_owned(),
    };
    let k = key(9201);
    super::TEST_QMV_WIDE.with(|flag| flag.set(true));
    let mut calls = 0;
    let decision = mtp_exactness_gate(k, || {
        calls += 1;
        if calls == 1 {
            assert!(super::qmv_wide_switch_get());
            initial.clone()
        } else {
            assert!(!super::qmv_wide_switch_get());
            narrow.clone()
        }
    });
    assert_eq!(decision, super::allow_inexact());
    assert!(super::qmv_wide_switch_get(), "failed retry restores wide");
    if super::qmv_wide_pinned_by_operator() {
        assert_eq!(calls, 1);
        return;
    }
    assert_eq!(calls, 2);
    let expected = super::failed_probe_reason(&initial, Some(&narrow), false);
    for part in [
        "Initial probe:",
        "240460",
        "layer 0",
        "Retry with qmv_wide disabled:",
        "17 of 524288",
        "layer 5",
    ] {
        assert!(expected.contains(part), "{expected}");
    }
    if !decision {
        assert_eq!(
            super::decline_reason(k.block_size).as_deref(),
            Some(expected.as_str())
        );
    }
    assert_eq!(
        mtp_exactness_gate(k, || panic!("memo must avoid another probe")),
        decision
    );
}

#[test]
fn an_unrunnable_retry_keeps_its_reason_and_restores_wide() {
    let initial = BlockChainExactness::Diverges {
        position: 0,
        differing_bytes: 3,
        total_bytes: 64,
    };
    super::TEST_QMV_WIDE.with(|flag| flag.set(true));
    let retry = super::retry_without_qmv_wide(
        key(9202),
        &mut || BlockChainExactness::NotRun("rotating verify buffer unavailable"),
        &initial,
    );
    assert!(super::qmv_wide_switch_get());
    if !super::qmv_wide_pinned_by_operator() {
        assert_eq!(
            retry,
            Some(BlockChainExactness::NotRun(
                "rotating verify buffer unavailable"
            ))
        );
        let reason = super::failed_probe_reason(&initial, retry.as_ref(), false);
        assert!(reason.contains("Retry with qmv_wide disabled: exactness probe did not run: rotating verify buffer unavailable"));
    }
}

#[test]
fn skipped_retry_diagnostics_do_not_invent_a_narrow_measurement() {
    let first = BlockChainExactness::NotRun("unavailable backend");
    assert_eq!(
        super::failed_probe_reason(&first, None, false),
        format!("{}.", first.reason())
    );
    let reason = super::failed_probe_reason(&first, None, true);
    assert!(reason.contains("retry was skipped"));
    assert!(!reason.contains("Retry with qmv_wide disabled:"));
}
