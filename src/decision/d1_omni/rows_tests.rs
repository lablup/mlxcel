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

//! d1-omni batch plan, calibration and answers.

use serde_json::{Map, Value, json};

use super::super::mod_tests::{published_config, question};
use super::{answer, batches, probabilities, temperature};
use crate::decision::Answer;

#[test]
fn batches_run_longest_first_under_the_budget() {
    // Longest first, ties in request order.
    assert_eq!(
        batches(&[10, 40, 40, 25], &[10, 40, 40, 25], 1000),
        vec![vec![1, 2, 3]]
            .into_iter()
            .chain([vec![0]])
            .collect::<Vec<_>>()
    );
    // `(size + 1) * longest <= budget`.
    assert_eq!(
        batches(&[40, 40, 40], &[40, 40, 40], 80),
        vec![vec![0, 1], vec![2]]
    );
    // A row over the budget still runs, alone.
    assert_eq!(batches(&[500, 10], &[500, 10], 100), vec![vec![0], vec![1]]);
    // No row padded past twice its length.
    assert_eq!(
        batches(&[100, 50, 49], &[100, 50, 49], 1000),
        vec![vec![0, 1], vec![2]]
    );
    assert!(batches(&[], &[], 10).is_empty());
}

/// Rows that continue a shared media prefix apply the twice-the-length rule
/// to their text, as upstream's `shared` batches do, while the order and
/// the budget still count the prefix.
#[test]
fn shared_prefix_batches_compare_text_widths() {
    // 1000 prefix positions: the full lengths are within 2x, the texts not.
    assert_eq!(
        batches(&[1100, 1040], &[100, 40], 10_000),
        vec![vec![0], vec![1]]
    );
    assert_eq!(batches(&[1100, 1060], &[100, 60], 10_000), vec![vec![0, 1]]);
    // The budget counts the prefix: 2 * 1100 > 2000.
    assert_eq!(
        batches(&[1100, 1060], &[100, 60], 2_000),
        vec![vec![0], vec![1]]
    );
}

#[test]
fn temperatures_fall_back_from_bucket_to_type_to_one_unclamped() {
    let config = published_config();
    let temperatures = config["temperatures"].as_object().expect("temperatures");
    let bool_q = question(json!({"type": "bool", "instructions": "?"}));
    assert_eq!(temperature(temperatures, &bool_q), 1.666_322_4);
    let score = question(json!({"type": "score", "instructions": "?", "criteria": ["a", "b"]}));
    // No `score:2` entry: the `score` fallback.
    assert_eq!(temperature(temperatures, &score), 1.0);
    let mut custom = Map::new();
    custom.insert("noul:2".to_string(), json!(0.1));
    // Laya clamps to [0.5, 5.0]; d1-omni does not.
    assert_eq!(temperature(&custom, &bool_q), 0.1);
    assert_eq!(temperature(&Map::new(), &bool_q), 1.0);
}

#[test]
fn only_calibrated_rows_divide_by_the_temperature() {
    let mut temperatures = Map::new();
    temperatures.insert("noul:2".to_string(), json!(2.0));
    let bool_q = question(json!({"type": "bool", "instructions": "?"}));
    let logits = [0.0f32, 2.0, -1e4];
    let raw = probabilities(&logits, &bool_q, false, &temperatures).expect("p");
    let calibrated = probabilities(&logits, &bool_q, true, &temperatures).expect("p");
    assert_eq!(raw.len(), 2);
    assert!((raw[1] - 0.880_797).abs() < 1e-5, "{raw:?}");
    assert!((calibrated[1] - 0.731_058).abs() < 1e-5, "{calibrated:?}");
}

#[test]
fn answers_follow_upstream_shapes() {
    let bool_q = question(json!({"type": "bool", "instructions": "?"}));
    match answer(&bool_q, &[0.4, 0.600_04]).expect("answer") {
        Answer::Bool {
            probability,
            metadata,
        } => {
            assert_eq!(probability, 0.6);
            assert!(metadata.is_empty());
        }
        other => panic!("{other:?}"),
    }
    let choice = question(json!({
        "type": "choice",
        "instructions": "?",
        "criteria": {"a": null, "b": null, "c": null},
    }));
    let json = answer(&choice, &[0.2, 0.4, 0.4]).expect("answer").to_json();
    // The first maximum wins.
    assert_eq!(json["value"], "b");
    assert_eq!(json["metadata"], json!({"confidence": 0.4}));
    let score = question(json!({
        "type": "score",
        "instructions": "?",
        "criteria": ["low", {"level": "high"}, "max"],
    }));
    let json = answer(&score, &[0.1, 0.2, 0.7]).expect("answer").to_json();
    assert_eq!(json["value"], json!(1.6));
    assert_eq!(
        json["metadata"],
        json!({"confidence": 0.7, "legend": {"0": "low", "1": "{\"level\": \"high\"}", "2": "max"}})
    );
    let _: Value = json;
}
