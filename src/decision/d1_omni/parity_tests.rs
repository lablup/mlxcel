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

//! d1-omni parity against mlx-vlm on the published f32 checkpoint
//! (`LiquidAI/d1-omni-600M` at `models/d1-omni-600m`), and the 8-bit
//! conversion's argmax (`models/d1-omni-600m-mlx-8bit`).
//!
//! The requests of `tests/fixtures/decision/d1_omni_parity.json`: the README
//! text request (a bool, a described choice, a score) and a mixed text
//! request (JSON state with a forged delimiter, `yes` / `no` and non-string
//! bool criteria, a twelve-option choice in the `11+` bucket, a four-level
//! score with a non-string level); the README cats image (a choice and a
//! bool without criteria); the README speech clip (a choice and a bool, and
//! a choice over a null state). The usage must be exact, every choice label
//! identical, and every unrounded probability and every answer number within
//! [`TOLERANCE`] of upstream's.
//!
//! The fixture came from mlx-vlm 0.8.1 on CUDA with `MLX_ENABLE_TF32=0`
//! (the test binaries pin TF32 off too), so both sides round their f32
//! GEMMs the same way. Skips when a checkpoint is absent (fails under
//! `MLXCEL_REQUIRE_MODELS=1`). Run under the GPU lock:
//!
//! ```sh
//! cargo test --profile test-fast --features cuda --lib decision::d1_omni::parity_tests
//! ```

use serde_json::Value;

use super::D1OmniModel;
use super::mod_tests::{checkpoint, fixture, request_media, validated};
use crate::decision::{DecisionKind, detect_decision_kind, load_decision_model, predict};
use crate::embeddings::loader::read_embedding_config;
use crate::test_support::checkpoint_serial::decision_checkpoint_serial as serial;

/// The acceptance bound on every probability and answer number.
const TOLERANCE: f64 = 1e-4;

/// A rounded answer may land one unit of the fourth place away from
/// upstream's when the unrounded values straddle a rounding boundary.
const ROUNDED_TOLERANCE: f64 = TOLERANCE + 1e-9;

/// Assert `actual` matches `expected` within `tolerance`; returns the
/// largest number gap.
pub(crate) fn close(actual: &Value, expected: &Value, path: &str, tolerance: f64) -> f64 {
    match (actual, expected) {
        (Value::Number(a), Value::Number(e)) => {
            let (a, e) = (
                a.as_f64().unwrap_or(f64::NAN),
                e.as_f64().unwrap_or(f64::NAN),
            );
            assert!((a - e).abs() <= tolerance, "{path}: {a} vs upstream {e}");
            (a - e).abs()
        }
        (Value::Object(a), Value::Object(e)) => {
            let keys = |map: &serde_json::Map<String, Value>| {
                let mut keys: Vec<String> = map.keys().cloned().collect();
                keys.sort();
                keys
            };
            assert_eq!(keys(a), keys(e), "{path}: keys");
            e.iter()
                .map(|(key, value)| close(&a[key], value, &format!("{path}.{key}"), tolerance))
                .fold(0.0, f64::max)
        }
        _ => {
            assert_eq!(actual, expected, "{path}");
            0.0
        }
    }
}

/// Run the fixture requests whose name starts with `group` on `model`,
/// asserting parity; returns the largest unrounded probability gap.
fn check_requests(model: &mut D1OmniModel, group: &str) -> f64 {
    let mut largest = 0.0f64;
    let fixture = fixture();
    let requests: Vec<&Value> = fixture["requests"]
        .as_array()
        .expect("requests")
        .iter()
        .filter(|request| request["name"].as_str().unwrap_or("").starts_with(group))
        .collect();
    assert!(
        !requests.is_empty(),
        "no fixture request starts with {group}"
    );
    for request in requests {
        let name = request["name"].as_str().unwrap_or("request");
        let state = Some(&request["state"]).filter(|value| !value.is_null());
        let media = request_media(request);
        let questions = validated(&request["questions"], media.presence());
        let (distributions, _) = model
            .distributions(state, &questions, &media)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut gap = 0.0f64;
        for ((question, _), p) in questions.iter().zip(&distributions) {
            let upstream = request["raw_probabilities"][question]
                .as_array()
                .expect("raw probabilities");
            assert_eq!(p.len(), upstream.len(), "{name}.{question}: options");
            for (index, (ours, theirs)) in p.iter().zip(upstream).enumerate() {
                let theirs = theirs.as_f64().expect("number");
                let diff = (ours - theirs).abs();
                assert!(
                    diff <= TOLERANCE,
                    "{name}.{question}[{index}]: {ours} vs upstream {theirs}"
                );
                gap = gap.max(diff);
            }
        }
        let result = predict(model, state, &request["questions"], request_media(request))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let response = result.to_response_json("d1-omni");
        let expected = &request["expected"];
        assert_eq!(response["usage"], expected["usage"], "{name}: usage");
        let answer_gap = close(
            &response["answers"],
            &expected["answers"],
            name,
            ROUNDED_TOLERANCE,
        );
        eprintln!(
            "{name}: largest probability gap to mlx-vlm {gap:.3e}, answers {answer_gap:.3e} \
             (tolerance {TOLERANCE})"
        );
        largest = largest.max(gap);
    }
    largest
}

/// The f32 checkpoint, after checking the decision loader routes it here
/// (without the `d1_omni` arm every parity test fails at this point).
fn f32_model() -> Option<D1OmniModel> {
    let dir = checkpoint("d1-omni-600m")?;
    let config = read_embedding_config(&dir).expect("config reads");
    assert_eq!(
        detect_decision_kind(&config).expect("a decision checkpoint"),
        DecisionKind::D1Omni
    );
    Some(D1OmniModel::load(&dir).expect("d1-omni f32 loads"))
}

#[test]
fn d1_omni_text_matches_mlx_vlm_in_f32() {
    let _serial = serial();
    let Some(mut model) = f32_model() else {
        return;
    };
    check_requests(&mut model, "readme_text");
    check_requests(&mut model, "mixed_text");
}

#[test]
fn d1_omni_cats_image_matches_mlx_vlm_in_f32() {
    let _serial = serial();
    let Some(mut model) = f32_model() else {
        return;
    };
    check_requests(&mut model, "cats_image");
}

#[test]
fn d1_omni_speech_matches_mlx_vlm_in_f32() {
    let _serial = serial();
    let Some(mut model) = f32_model() else {
        return;
    };
    check_requests(&mut model, "speech_audio");
}

/// A request split into one forward per row keeps every distribution of the
/// batched forward: padding is masked out of the trunk, the head and the
/// scorer.
#[test]
fn d1_omni_split_batches_answer_like_one_batch() {
    let _serial = serial();
    let Some(dir) = checkpoint("d1-omni-600m") else {
        return;
    };
    let whole = D1OmniModel::load(&dir).expect("loads");
    let split = D1OmniModel::load(&dir).expect("loads").with_token_budget(1);
    let fixture = fixture();
    let request = &fixture["requests"][1];
    let questions = validated(&request["questions"], Default::default());
    let run = |model: &D1OmniModel| {
        model
            .distributions(Some(&request["state"]), &questions, &Default::default())
            .expect("scores")
    };
    let ((one, one_usage), (rows, rows_usage)) = (run(&whole), run(&split));
    assert_eq!(one_usage, rows_usage);
    let gap = one
        .iter()
        .flatten()
        .zip(rows.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    eprintln!("split vs one batch {gap:.3e}");
    assert!(gap <= TOLERANCE, "split vs one batch {gap}");
}

/// The MLX 8-bit conversion loads through the decision loader and answers
/// the README text request with upstream's f32 argmax on every question.
#[test]
fn d1_omni_8bit_keeps_the_f32_argmax() {
    let _serial = serial();
    let Some(dir) = checkpoint("d1-omni-600m-mlx-8bit") else {
        return;
    };
    let mut loaded = load_decision_model(&dir).expect("d1-omni 8-bit loads");
    assert_eq!(loaded.model_type, "d1_omni");
    let fixture = fixture();
    for request in fixture["requests"].as_array().expect("requests") {
        let name = request["name"].as_str().unwrap_or("request");
        if name != "readme_text" {
            continue;
        }
        let state = Some(&request["state"]);
        let result = predict(
            loaded.model.as_mut(),
            state,
            &request["questions"],
            request_media(request),
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let response = result.to_response_json("d1-omni-8bit");
        let mut gap = 0.0f64;
        for (question, expected) in request["expected"]["answers"].as_object().expect("answers") {
            let ours = &response["answers"][question];
            let theirs_value = &expected["value"];
            if expected["type"] == "bool" {
                assert_eq!(ours["value"], *theirs_value, "{question}: value");
                let theirs = expected["probability"].as_f64().unwrap_or(0.0);
                let ours = ours["probability"].as_f64().unwrap_or(f64::NAN);
                gap = gap.max((ours - theirs).abs());
                continue;
            }
            let argmax = |answer: &Value| {
                answer["probabilities"]
                    .as_object()
                    .expect("probabilities")
                    .iter()
                    .fold((String::new(), f64::NEG_INFINITY), |best, (label, p)| {
                        let p = p.as_f64().unwrap_or(f64::NAN);
                        if p > best.1 { (label.clone(), p) } else { best }
                    })
                    .0
            };
            assert_eq!(argmax(ours), argmax(expected), "{question}: argmax");
            for (label, theirs) in expected["probabilities"].as_object().expect("p") {
                let ours = ours["probabilities"][label].as_f64().unwrap_or(f64::NAN);
                gap = gap.max((ours - theirs.as_f64().unwrap_or(0.0)).abs());
            }
        }
        eprintln!("8-bit {name}: same argmax, largest gap to the f32 upstream answers {gap:.3e}");
        assert_eq!(loaded.model.decision_types().len(), 3);
    }
}
