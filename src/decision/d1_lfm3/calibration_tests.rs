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

//! Gates for the calibration buckets and temperature scaling.

use serde_json::{Value, json};

use super::Calibration;
use crate::decision::{MediaPresence, Question, QuestionKind, validate_questions};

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

#[test]
fn option_counts_pick_the_reference_bucket() {
    use super::bucket;
    assert_eq!(bucket(QuestionKind::Choice, 2), "choice:small");
    assert_eq!(bucket(QuestionKind::Choice, 3), "choice:small");
    assert_eq!(bucket(QuestionKind::Choice, 5), "choice:mid");
    assert_eq!(bucket(QuestionKind::Choice, 8), "choice:mid");
    assert_eq!(bucket(QuestionKind::Choice, 12), "choice:large");
    assert_eq!(bucket(QuestionKind::Choice, 26), "choice:large");
    assert_eq!(bucket(QuestionKind::Choice, 30), "choice:inventory");
    assert_eq!(bucket(QuestionKind::Score, 4), "score:4");
    assert_eq!(bucket(QuestionKind::Bool, 2), "noul");
}

#[test]
fn the_default_applies_when_its_bucket_is_absent() {
    let calibration = Calibration::new(&[("choice:mid", 2.0)], 1.337_398_453_966_105);
    let small = question(json!({
        "type": "choice", "criteria": ["a", "b"]
    }));
    let mid = question(json!({
        "type": "choice", "criteria": ["a", "b", "c", "d", "e"]
    }));
    assert_eq!(calibration.temperature(&small), 1.337_398_453_966_105);
    assert_eq!(calibration.temperature(&mid), 2.0);
}

#[test]
fn score_and_bool_use_their_own_buckets() {
    let calibration = Calibration::new(&[("score:4", 0.5), ("noul", 3.0)], 1.0);
    let score = question(json!({
        "type": "score", "criteria": ["a", "b", "c", "d"]
    }));
    let boolean = question(json!({"type": "bool"}));
    assert_eq!(calibration.temperature(&score), 0.5);
    assert_eq!(calibration.temperature(&boolean), 3.0);
}

#[test]
fn apply_divides_by_the_bucket_temperature() {
    let calibration = Calibration::new(&[("noul", 2.0)], 1.0);
    let boolean = question(json!({"type": "bool"}));
    assert_eq!(calibration.apply(&boolean, &[4.0, -2.0]), vec![2.0, -1.0]);
    let unit = Calibration::unit();
    assert_eq!(unit.apply(&boolean, &[4.0, -2.0]), vec![4.0, -2.0]);
}

#[test]
fn a_missing_file_is_unit_temperature() {
    let dir = std::env::temp_dir().join(format!("d1-lfm3-cal-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let calibration = Calibration::load(&dir).expect("missing file");
    std::fs::remove_dir_all(&dir).expect("cleanup");
    assert_eq!(calibration, Calibration::unit());
}
