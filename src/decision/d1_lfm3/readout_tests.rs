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

//! Gates for the option probabilities and the shared answer shapes.

use serde_json::{Value, json};

use super::super::calibration::Calibration;
use super::{answer_for, probabilities};
use crate::decision::{Answer, MediaPresence, Question, QuestionKind, validate_questions};

fn question(value: Value) -> Question {
    let questions = json!({ "q": value });
    validate_questions(
        &[
            QuestionKind::Choice,
            QuestionKind::Score,
            QuestionKind::Bool,
        ],
        &[],
        Some(&json!("state")),
        &questions,
        MediaPresence::default(),
    )
    .expect("question passes the shared gate")
    .remove(0)
    .1
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
}

#[test]
fn equal_scores_are_uniform_and_sum_to_one() {
    let boolean = question(json!({"type": "bool"}));
    let p = probabilities(&[0.0, 0.0], &boolean, &Calibration::unit());
    close(p[0], 0.5);
    close(p[1], 0.5);
    let high = probabilities(&[3.0, 1.0], &boolean, &Calibration::unit());
    close(high[0] + high[1], 1.0);
    assert!(high[0] > high[1]);
}

#[test]
fn the_temperature_flattens_or_sharpens_the_softmax() {
    let boolean = question(json!({"type": "bool"}));
    let hot = probabilities(
        &[2.0, 0.0],
        &boolean,
        &Calibration::new(&[("noul", 2.0)], 1.0),
    );
    let cold = probabilities(
        &[2.0, 0.0],
        &boolean,
        &Calibration::new(&[("noul", 0.5)], 1.0),
    );
    let unit = probabilities(&[2.0, 0.0], &boolean, &Calibration::unit());
    assert!(hot[0] < unit[0], "a larger temperature flattens");
    assert!(cold[0] > unit[0], "a smaller temperature sharpens");
    close(hot[0], 1.0 / (1.0 + (-1.0f64).exp()));
}

#[test]
fn a_bool_answer_rounds_the_probability_of_true() {
    let boolean = question(json!({"type": "bool"}));
    let answer = answer_for(&boolean, &[0.123_456, 0.876_544]).expect("bool");
    match answer {
        Answer::Bool { probability, .. } => close(probability, 0.1235),
        other => panic!("expected Bool, got {other:?}"),
    }
}

#[test]
fn a_choice_answer_is_the_argmax_label_with_confidence() {
    let choice = question(json!({
        "type": "choice", "criteria": {"billing": "Charges", "shipping": "Parcels"}
    }));
    let answer = answer_for(&choice, &[0.25, 0.75]).expect("choice");
    match answer {
        Answer::Choice {
            value,
            probabilities,
            metadata,
        } => {
            assert_eq!(value, "shipping");
            assert_eq!(
                probabilities,
                vec![("billing".into(), 0.25), ("shipping".into(), 0.75)]
            );
            assert_eq!(metadata["confidence"], json!(0.75));
        }
        other => panic!("expected Choice, got {other:?}"),
    }
}

#[test]
fn a_score_answer_is_the_expected_level_with_a_legend() {
    let score = question(json!({
        "type": "score", "criteria": ["low", "medium", "high"]
    }));
    let answer = answer_for(&score, &[0.2, 0.3, 0.5]).expect("score");
    match answer {
        Answer::Score {
            value,
            probabilities,
            metadata,
        } => {
            close(value, 1.3);
            assert_eq!(probabilities, vec![0.2, 0.3, 0.5]);
            assert_eq!(metadata["confidence"], json!(0.5));
            assert_eq!(metadata["legend"]["2"], json!("high"));
        }
        other => panic!("expected Score, got {other:?}"),
    }
}
