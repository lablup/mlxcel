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

const RULE: NearTieRule = NearTieRule {
    margin: DEFAULT_NEAR_TIE_MARGIN,
    softcap: None,
};
const CAPPED: NearTieRule = NearTieRule {
    margin: DEFAULT_NEAR_TIE_MARGIN,
    softcap: Some(30.0),
};

/// Tokens 3 and 1 lead almost level; 4 follows a whole logit behind.
fn logits() -> Vec<f32> {
    vec![-2.0, 18.98, 3.0, 19.0, 17.9, 0.5]
}

/// The reference's view of the same tie, the other way around.
const TIE: [(i32, f32); 3] = [(1, 19.0), (3, 18.99), (4, 17.9)];

fn verdict(logits: &[f32], got: i32, expected: i32, reference: &[(i32, f32)]) -> Verdict {
    judge_divergence(logits, got, expected, Some(reference), &RULE)
        .expect("tokens are in the vocabulary")
        .verdict
}

#[test]
fn a_tie_on_both_sides_is_a_near_tie() {
    let judged = judge_divergence(&logits(), 3, 1, Some(&TIE), &RULE).unwrap();
    assert_eq!(judged.verdict, Verdict::NearTie, "{}", judged.reason);
    assert!((judged.margin - 0.02).abs() < 1e-5, "{}", judged.margin);
    assert!((judged.reference_margin.unwrap() - 0.01).abs() < 1e-5);
    let ids: Vec<i32> = judged.candidates.iter().map(|&(id, _)| id).collect();
    assert_eq!(ids, [3, 1, 4, 2, 5]);
    // The replay can break the tie the other way than the engine did.
    let mut swapped = logits();
    swapped[1] = 19.01;
    assert_eq!(verdict(&swapped, 3, 1, &TIE), Verdict::NearTie);
}

/// A defect that pulls the runner-up level is a tie on this side only.
#[test]
fn a_tie_on_our_side_only_needs_analysis() {
    let sure = [(1, 24.0), (3, 18.0), (4, 17.9)];
    assert_eq!(verdict(&logits(), 3, 1, &sure), Verdict::NeedsAnalysis);
}

#[test]
fn a_tie_on_the_reference_side_only_needs_analysis() {
    let mut wide = logits();
    wide[1] = 15.0;
    wide[4] = 14.0;
    assert_eq!(verdict(&wide, 3, 1, &TIE), Verdict::NeedsAnalysis);
}

#[test]
fn different_top_two_sets_need_analysis_even_when_close() {
    let other = [(1, 19.0), (4, 18.99), (3, 18.98)];
    let judged = judge_divergence(&logits(), 3, 1, Some(&other), &RULE).unwrap();
    assert_eq!(judged.verdict, Verdict::NeedsAnalysis);
    assert!(judged.reason.contains("different top-2"));
}

#[test]
fn a_picked_token_outside_the_top_two_needs_analysis() {
    assert_eq!(verdict(&logits(), 3, 0, &TIE), Verdict::NeedsAnalysis);
    // The engine chose 2, although its logits put 3 and 1 first.
    assert_eq!(verdict(&logits(), 2, 1, &TIE), Verdict::NeedsAnalysis);
}

#[test]
fn a_reference_without_logits_is_not_judged() {
    for reference in [None, Some(&TIE[..1]), Some(&[(1, f32::NAN), (3, 1.0)][..])] {
        let judged = judge_divergence(&logits(), 3, 1, reference, &RULE).unwrap();
        assert_eq!(judged.verdict, Verdict::NotJudged);
        assert_eq!(judged.reference_margin, None);
    }
}

#[test]
fn malformed_candidates_are_not_judged() {
    for reference in [
        [(1, 18.99), (3, 19.0), (4, 17.9)],
        [(1, 19.0), (3, 18.99), (4, 20.0)],
        [(1, 19.0), (3, 18.99), (4, f32::NEG_INFINITY)],
    ] {
        assert_eq!(verdict(&logits(), 3, 1, &reference), Verdict::NotJudged);
    }
    let equal = [(1, 19.0), (3, 19.0)];
    assert_eq!(verdict(&logits(), 3, 1, &equal), Verdict::NearTie);
}

#[test]
fn any_nan_logit_needs_analysis() {
    let mut broken = logits();
    broken[0] = f32::NAN;
    let judged = judge_divergence(&broken, 3, 1, Some(&TIE), &RULE).unwrap();
    assert_eq!(judged.verdict, Verdict::NeedsAnalysis);
    assert!(judged.margin.is_nan());
    assert_eq!(judged.candidates[0].0, 3, "NaN ranks last");
}

#[test]
fn a_token_outside_the_vocabulary_is_refused() {
    for token in [-1, 6] {
        let error = judge_divergence(&logits(), 3, token, Some(&TIE), &RULE).unwrap_err();
        assert!(error.contains(&format!("token {token}")), "{error}");
    }
}

/// `30 * tanh(x / 30)` turns a margin of 0.08 at x = 24 into 0.045.
#[test]
fn the_logit_cap_is_undone_before_the_margins_are_compared() {
    let cap = |x: f32| 30.0 * (x / 30.0).tanh();
    let capped = [0.0, cap(24.0), cap(24.08)];
    assert!(capped[2] - capped[1] < DEFAULT_NEAR_TIE_MARGIN);
    let reference = [(1, cap(24.08)), (2, cap(24.0))];
    let judge = |rule| judge_divergence(&capped, 2, 1, Some(&reference), rule).unwrap();
    assert_eq!(judge(&RULE).verdict, Verdict::NearTie, "blind to the cap");
    let judged = judge(&CAPPED);
    assert_eq!(judged.verdict, Verdict::NeedsAnalysis);
    assert!((judged.margin - 0.08).abs() < 1e-3, "{}", judged.margin);
}

#[test]
fn saturated_logits_are_not_a_tie() {
    for top in [30.0, 29.98, 27.0] {
        let reference = [(1, top), (2, top)];
        let judged = judge_divergence(&[0.0, top, top], 1, 2, Some(&reference), &CAPPED).unwrap();
        assert_eq!(judged.verdict, Verdict::NeedsAnalysis, "{top}");
    }
}

/// The gemma-4-e2b-it-4bit divergence of the acceptance run (cap 30).
#[test]
fn the_e2b_near_tie_survives_undoing_the_cap() {
    let mut e2b = [0.0; 6];
    e2b[1] = 15.9811;
    e2b[2] = 15.9642;
    e2b[3] = 14.4988;
    let reference = [(1, 15.9740), (2, 15.9687), (3, 14.4946)];
    let judged = judge_divergence(&e2b, 2, 1, Some(&reference), &CAPPED).unwrap();
    assert_eq!(judged.verdict, Verdict::NearTie, "{}", judged.reason);
}

/// An oracle file with three steps. The reference's step 1 is a tie between 1
/// and 3; `second` is the token it recorded there.
fn fixture(second: i32) -> ReferenceStream {
    ReferenceStream::from_json(&format!(
        r#"{{"oracle_kind": "hf", "prompt_ids": [2, 5], "ref_token_ids": [3, {second}, 4],
            "ref_top5_ids": [[3, 1], [1, 3, 4], [4, 0]],
            "ref_top5_logits": [[9.0, 1.0], [19.0, 18.99, 17.9], [7.0, 1.0]]}}"#
    ))
    .expect("fixture oracle")
}

/// Judge the fixture against an engine that picks 3 at step 1 and `last` at
/// step 2, with [`logits`] behind every step.
fn run_gate(reference: &ReferenceStream, last: i32) -> (Vec<(usize, i32)>, Vec<Divergence>) {
    let engine = [3, 3, last];
    let divergences = follow_reference(reference, |input, count| {
        let from = input.len() - reference.prompt.len();
        Ok(engine[from..from + count].to_vec())
    })
    .unwrap();
    let judged = judge_stream(reference, &divergences, &RULE, |visit| {
        (0..3).for_each(|step| visit(step, &logits()));
        Ok(())
    })
    .unwrap();
    (divergences, judged)
}

#[test]
fn a_fixture_oracle_with_a_swapped_near_tie_token_is_a_near_tie() {
    let (divergences, judged) = run_gate(&fixture(1), 4);
    assert_eq!(divergences, [(1, 3)]);
    assert_eq!(judged[0].verdict, Verdict::NearTie);
    assert_eq!(gate_exit_code(&judged, false), EXIT_NEAR_TIE);
}

#[test]
fn a_fixture_oracle_with_a_random_token_needs_analysis() {
    let (divergences, judged) = run_gate(&fixture(0), 4);
    assert_eq!(divergences, [(1, 3)]);
    assert_eq!(judged[0].verdict, Verdict::NeedsAnalysis);
    assert_eq!(gate_exit_code(&judged, false), EXIT_NEEDS_ANALYSIS);
}

/// The engine is wrong at step 2, behind a near-tie at step 1.
#[test]
fn a_defect_behind_a_near_tie_is_found() {
    let (divergences, judged) = run_gate(&fixture(1), 0);
    assert_eq!(divergences, [(1, 3), (2, 0)]);
    assert_eq!(judged[0].verdict, Verdict::NearTie);
    assert_eq!(judged[1].verdict, Verdict::NeedsAnalysis);
    assert_eq!(gate_exit_code(&judged, false), EXIT_NEEDS_ANALYSIS);
}

#[test]
fn the_engine_restarts_behind_the_reference_token() {
    let mut inputs = Vec::new();
    follow_reference(&fixture(1), |input, count| {
        inputs.push((input.to_vec(), count));
        Ok(vec![3; count])
    })
    .unwrap();
    assert_eq!(inputs, [(vec![2, 5], 3), (vec![2, 5, 3, 1], 1)]);
}

#[test]
fn an_engine_that_stops_early_is_an_error() {
    let error = follow_reference(&fixture(1), |_, _| Ok(vec![3])).unwrap_err();
    assert!(error.contains("1 of 3 tokens"), "{error}");
    assert!(error.contains("0 of 3 steps compared"), "{error}");
}

#[test]
fn an_oracle_without_logits_still_loads() {
    let text = r#"{"prompt_ids": [2], "ref_token_ids": [3]}"#;
    let reference = ReferenceStream::from_json(text).unwrap();
    assert_eq!(reference.source, "unrecorded");
    assert_eq!(reference.candidates, [None]);
    let error = ReferenceStream::from_json(r#"{"prompt_ids": [], "ref_token_ids": [3]}"#);
    assert!(error.unwrap_err().contains("prompt_ids"));
}

#[test]
fn malformed_candidates_in_json_only_invalidate_their_step() {
    let text = r#"{
        "prompt_ids": [2], "ref_token_ids": [1, 1, 1, 1, 1, 1],
        "ref_top5_ids": [[1, 3], [1, 3, 4], [1, 3, 4], [1, 3], [1, 3, 4], [1, 3]],
        "ref_top5_logits": [
            [18.99, 19.0], [19.0, 18.99, 20.0], [19.0, 18.99],
            [19.0, 18.99, 17.9], [19.0, 18.99, -1e100], [19.0, 19.0]
        ]
    }"#;
    let reference = ReferenceStream::from_json(text).unwrap();
    assert!(reference.candidates[..5].iter().all(Option::is_none));
    assert_eq!(reference.candidates[5], Some(vec![(1, 19.0), (3, 19.0)]));
    let reversed = text.replace("[19.0, 19.0]", "[19.0, 19.0000001]");
    let reference = ReferenceStream::from_json(&reversed).unwrap();
    assert!(reference.candidates[5].is_none());
}

#[test]
fn a_token_count_that_is_not_the_stream_length_is_refused() {
    let load = |count: &str| {
        ReferenceStream::from_json(&format!(
            r#"{{"prompt_ids": [2, 5], "ref_token_ids": [3], "token_count": {count}}}"#
        ))
    };
    assert!(load("1").is_ok());
    let error = load("40").unwrap_err();
    assert!(error.contains("token_count is 40"), "{error}");
    assert!(error.contains("holds 1 tokens"), "{error}");
    assert!(load("null").is_err());
}

#[test]
fn a_restart_shortens_the_decode_run() {
    assert_eq!(longest_decode_run(40, &[]), 39);
    assert_eq!(longest_decode_run(40, &[(10, 7)]), 28);
    assert_eq!(longest_decode_run(40, &[(30, 7)]), 30);
    assert_eq!(longest_decode_run(40, &[(39, 7)]), 39);
    assert_eq!(longest_decode_run(3, &[(0, 7), (1, 7), (2, 7)]), 0);
}

#[test]
fn a_weak_reference_never_exits_as_a_pass() {
    assert_eq!(gate_exit_code(&[], false), EXIT_EXACT);
    assert_eq!(gate_exit_code(&[], true), EXIT_WEAK_REFERENCE);
    let (_, near_tie) = run_gate(&fixture(1), 4);
    assert_eq!(gate_exit_code(&near_tie, true), EXIT_WEAK_REFERENCE);
    let (_, gap) = run_gate(&fixture(0), 4);
    assert_eq!(gate_exit_code(&gap, true), EXIT_NEEDS_ANALYSIS);
}

#[test]
fn a_repeating_reference_is_reported_as_uninformative() {
    let reason = uninformative_reference(&[7; 40]).expect("one distinct token");
    assert!(reason.contains("1 distinct tokens in 40"), "{reason}");
    let text: Vec<i32> = (0..40).map(|i| i % 25).collect();
    assert_eq!(uninformative_reference(&text), None);
    assert_eq!(uninformative_reference(&[7; 4]), None, "too short to judge");
}
