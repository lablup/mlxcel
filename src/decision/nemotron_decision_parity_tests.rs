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

//! Nemotron 3.5 Decision parity on the published checkpoints.
//!
//! BF16: `decision::predict` answers every request of
//! `tests/fixtures/decision/nemotron_decision_parity.json` (transformers
//! 5.23.0, `trust_remote_code`, bf16, SDPA, on the GB10 GPU). Usage is exact,
//! every argmax (the `choice` label, the most likely `score` level, the
//! `noul` side of 0.5) matches, and every probability and score value is
//! within [`TOLERANCE`] of the reference (measured on GB10: 8.4e-4).
//!
//! NVFP4: no transformers reference exists (the export ships no modeling
//! code, and mlxcel's weight-only repack drops its static activation scales),
//! so the card request is compared with mlxcel's own BF16 answers: same
//! argmax, every probability within [`NVFP4_TOLERANCE`] (measured on GB10:
//! 8.2e-3).
//!
//! Both skip when a checkpoint is absent and fail under
//! `MLXCEL_REQUIRE_MODELS=1`. Run them alone under the GPU lock:
//!
//! ```sh
//! MLXCEL_REQUIRE_MODELS=1 MLX_ENABLE_TF32=0 gpu-lock run --tag nemotron-decision -- \
//!     cargo test --release --features cuda --lib nemotron_decision_parity -- \
//!     --test-threads=1 --nocapture
//! ```

use serde_json::Value;

use super::nemotron_decision_tests::{BF16, NVFP4, checkpoint, fixture};
use super::{DecisionMedia, DecisionModel, DecisionResult, load_decision_model, predict};
use crate::test_support::checkpoint_serial::decision_checkpoint_serial;

/// BF16 against the reference (the acceptance bound).
const TOLERANCE: f64 = 1e-2;
/// NVFP4 against mlxcel BF16 (the acceptance bound).
const NVFP4_TOLERANCE: f64 = 5e-2;

fn run(model: &mut dyn DecisionModel, request: &Value) -> DecisionResult {
    let name = request["name"].as_str().unwrap_or("request");
    predict(
        model,
        Some(&request["state"]),
        &request["questions"],
        DecisionMedia::default(),
    )
    .unwrap_or_else(|error| panic!("{name}: {error}"))
}

fn assert_close(actual: f64, expected: f64, path: &str, tolerance: f64) -> f64 {
    let gap = (actual - expected).abs();
    assert!(
        gap <= tolerance,
        "{path}: {actual} vs {expected} (gap {gap})"
    );
    gap
}

fn argmax(values: &[f64]) -> usize {
    values.iter().enumerate().fold(
        0,
        |best, (index, &p)| if p > values[best] { index } else { best },
    )
}

/// Compare one mlxcel `/v1/decisions` answer with a System One answer;
/// returns the largest number gap.
fn compare(actual: &Value, expected: &Value, path: &str, tolerance: f64) -> f64 {
    match expected["type"].as_str() {
        Some("noul") => {
            let (a, e) = (
                actual["probability"].as_f64().unwrap(),
                expected["noul"].as_f64().unwrap(),
            );
            assert_eq!(a >= 0.5, e >= 0.5, "{path}: bool side");
            assert_eq!(actual["value"], Value::Bool(a >= 0.5), "{path}: value");
            assert_close(a, e, &format!("{path}.noul"), tolerance)
        }
        Some(kind @ ("choice" | "score")) => {
            let want = expected["probabilities"].as_object().unwrap();
            let got = actual["probabilities"].as_object().unwrap();
            assert_eq!(
                got.keys().collect::<Vec<_>>(),
                want.keys().collect::<Vec<_>>(),
                "{path}: options"
            );
            let mut gap = 0.0f64;
            for (option, p) in want {
                gap = gap.max(assert_close(
                    got[option].as_f64().unwrap(),
                    p.as_f64().unwrap(),
                    &format!("{path}.{option}"),
                    tolerance,
                ));
            }
            let got_p: Vec<f64> = got.values().map(|p| p.as_f64().unwrap()).collect();
            let want_p: Vec<f64> = want.values().map(|p| p.as_f64().unwrap()).collect();
            assert_eq!(argmax(&got_p), argmax(&want_p), "{path}: argmax");
            if kind == "choice" {
                assert_eq!(actual["value"], expected["choice"], "{path}: choice");
            } else {
                gap = gap.max(assert_close(
                    actual["value"].as_f64().unwrap(),
                    expected["score"].as_f64().unwrap(),
                    &format!("{path}.score"),
                    tolerance,
                ));
                assert_eq!(
                    actual["metadata"]["legend"], expected["legend"],
                    "{path}: legend"
                );
            }
            gap
        }
        other => panic!("{path}: unexpected reference type {other:?}"),
    }
}

#[test]
fn bf16_matches_transformers_on_the_published_checkpoint() {
    let Some(dir) = checkpoint(BF16, true) else {
        return;
    };
    let _serial = decision_checkpoint_serial();
    let mut loaded = load_decision_model(&dir).expect("BF16 checkpoint loads");
    assert_eq!(loaded.kind.as_str(), "nemotron_decision");
    let mut largest = 0.0f64;
    for request in fixture()["requests"].as_array().unwrap() {
        let name = request["name"].as_str().unwrap();
        let response = run(loaded.model.as_mut(), request).to_response_json(BF16);
        assert_eq!(
            response["usage"], request["expected"]["usage"],
            "{name}: usage"
        );
        eprintln!("{name}: {}", response["answers"]);
        for (question, expected) in request["expected"]["answers"].as_object().unwrap() {
            let gap = compare(
                &response["answers"][question],
                expected,
                &format!("{name}.{question}"),
                TOLERANCE,
            );
            largest = largest.max(gap);
        }
    }
    eprintln!("BF16: largest gap to transformers {largest:.6} (tolerance {TOLERANCE})");
}

#[test]
fn nvfp4_matches_mlxcel_bf16_on_the_card_request() {
    let (Some(bf16_dir), Some(nvfp4_dir)) = (checkpoint(BF16, true), checkpoint(NVFP4, true))
    else {
        return;
    };
    let _serial = decision_checkpoint_serial();
    let card = fixture()["requests"]
        .as_array()
        .unwrap()
        .iter()
        .find(|request| request["name"] == "card")
        .expect("card request");
    // One model resident at a time: BF16 answers first, then NVFP4.
    let reference = {
        let mut bf16 = load_decision_model(&bf16_dir).expect("BF16 checkpoint loads");
        run(bf16.model.as_mut(), card).to_response_json(BF16)
    };
    mlxcel_core::memory::clear_cache();
    let mut nvfp4 = load_decision_model(&nvfp4_dir).expect("NVFP4 checkpoint loads");
    assert_eq!(nvfp4.kind.as_str(), "nemotron_decision");
    let response = run(nvfp4.model.as_mut(), card).to_response_json(NVFP4);
    eprintln!("NVFP4 card: {}", response["answers"]);
    eprintln!("BF16 card:  {}", reference["answers"]);
    assert_eq!(response["usage"], reference["usage"]);
    let mut largest = 0.0f64;
    for (question, answer) in reference["answers"].as_object().unwrap() {
        let path = format!("card.{question}");
        let got = &response["answers"][question];
        assert_eq!(
            got["value"].is_boolean(),
            answer["value"].is_boolean(),
            "{path}"
        );
        if let Some(p) = answer["probability"].as_f64() {
            let q = got["probability"].as_f64().unwrap();
            assert_eq!(q >= 0.5, p >= 0.5, "{path}: bool side");
            largest = largest.max(assert_close(q, p, &path, NVFP4_TOLERANCE));
            continue;
        }
        let want = answer["probabilities"].as_object().unwrap();
        let have = got["probabilities"].as_object().unwrap();
        let want_p: Vec<f64> = want.values().map(|p| p.as_f64().unwrap()).collect();
        let have_p: Vec<f64> = have.values().map(|p| p.as_f64().unwrap()).collect();
        assert_eq!(argmax(&have_p), argmax(&want_p), "{path}: argmax");
        for (option, p) in want {
            largest = largest.max(assert_close(
                have[option].as_f64().unwrap(),
                p.as_f64().unwrap(),
                &format!("{path}.{option}"),
                NVFP4_TOLERANCE,
            ));
        }
    }
    eprintln!("NVFP4: largest gap to mlxcel BF16 {largest:.6} (tolerance {NVFP4_TOLERANCE})");
}
