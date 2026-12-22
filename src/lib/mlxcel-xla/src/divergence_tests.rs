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

const MARGIN: f32 = DEFAULT_NEAR_TIE_MARGIN;

/// Tokens 3 and 1 lead almost level; 4 follows a whole logit behind.
fn logits() -> Vec<f32> {
    vec![-2.0, 18.98, 3.0, 19.0, 17.9, 0.5]
}

fn kind(logits: &[f32], got: i32, reference: i32) -> DivergenceKind {
    judge_divergence(logits, got, reference, MARGIN)
        .expect("tokens are in the vocabulary")
        .kind
}

#[test]
fn a_swapped_top_pair_is_a_near_tie_in_either_order() {
    let judged = judge_divergence(&logits(), 3, 1, MARGIN).unwrap();
    assert_eq!(judged.kind, DivergenceKind::NearTie);
    assert!((judged.margin - 0.02).abs() < 1e-5, "{}", judged.margin);
    let ids: Vec<i32> = judged.candidates.iter().map(|&(id, _)| id).collect();
    assert_eq!(ids, [3, 1, 4, 2, 5]);
    // The replay can break the tie the other way than the engine did.
    assert_eq!(kind(&logits(), 1, 3), DivergenceKind::NearTie);
}

#[test]
fn an_arbitrary_reference_token_is_a_gap() {
    let judged = judge_divergence(&logits(), 3, 0, MARGIN).unwrap();
    assert_eq!(judged.kind, DivergenceKind::Gap);
    assert!((judged.margin - 21.0).abs() < 1e-5);
}

#[test]
fn the_runner_up_past_the_margin_is_a_gap() {
    let mut wide = logits();
    wide[1] = 18.9;
    assert_eq!(kind(&wide, 3, 1), DivergenceKind::Gap);
    let judged = judge_divergence(&wide, 3, 1, 0.2).unwrap();
    assert_eq!(
        judged.kind,
        DivergenceKind::NearTie,
        "the margin is an input"
    );
}

#[test]
fn a_close_third_candidate_is_a_gap() {
    // The candidate sets differ even though the logits are close.
    let mut three = logits();
    three[4] = 18.97;
    assert_eq!(kind(&three, 3, 4), DivergenceKind::Gap);
}

#[test]
fn a_token_the_replay_does_not_rank_is_a_gap_even_when_the_reference_leads() {
    // The engine chose 2 although its logits put the reference first: a decode
    // defect, not a tie.
    assert_eq!(kind(&logits(), 2, 3), DivergenceKind::Gap);
}

#[test]
fn nan_logits_are_a_gap_and_rank_last() {
    let mut broken = logits();
    broken[1] = f32::NAN;
    let judged = judge_divergence(&broken, 3, 1, MARGIN).unwrap();
    assert_eq!(judged.kind, DivergenceKind::Gap);
    assert!(judged.margin.is_nan());
    assert_eq!(judged.candidates[0].0, 3);
    let all_nan = [f32::NAN; 3];
    assert_eq!(kind(&all_nan, 0, 1), DivergenceKind::Gap);
}

#[test]
fn a_token_outside_the_vocabulary_is_refused() {
    for token in [-1, 6] {
        let error = judge_divergence(&logits(), 3, token, MARGIN).unwrap_err();
        assert!(error.contains(&format!("token {token}")), "{error}");
    }
}

#[test]
fn a_repeating_reference_is_reported_as_uninformative() {
    let reason = uninformative_reference(&[7; 40]).expect("one distinct token");
    assert!(reason.contains("1 distinct tokens in 40"), "{reason}");
    let text: Vec<i32> = (0..40).map(|i| i % 25).collect();
    assert_eq!(uninformative_reference(&text), None);
    assert_eq!(uninformative_reference(&[7; 4]), None, "too short to judge");
}
