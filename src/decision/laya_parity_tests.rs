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

//! Laya parity against mlx-vlm on the published `nativ-community/laya`
//! checkpoint (f16).
//!
//! Loads `models/laya` through the decision loader and answers the two
//! requests of `tests/fixtures/decision/laya_parity.json`: the README
//! request (the department choice and the refund bool) and a mixed request
//! over a JSON state (a described choice, a score with a non-string level, a
//! two-option choice with the mask token in its text, a twelve-option
//! choice in the `11+` bucket and a described bool), five rows of different
//! lengths and option counts in one padded batch. The usage must be exact and
//! every choice label identical. Every probability, value and metadata number
//! (`act_probability` included) must be within 1e-3 of upstream's on the
//! README request (measured: 1e-4) and within 1.5e-2 on the mixed one
//! (measured: 1.21e-2, on `line`).
//!
//! The mixed bound is wider because the published f16 weights leave the
//! result sensitive to rounding order on long rows, and the `11+` bucket's
//! temperature (0.1, clamped to 0.5) doubles every logit gap: mlx-vlm's own
//! f16 and f32 runs differ by 3.1e-3 on `line` and 2.6e-3 on the score value.
//! On an f32 copy of the checkpoint both implementations agree exactly on the
//! README request and within 8e-4 on the mixed one (measured through
//! `POST /v1/decisions`; the f32 copy is not committed). Skips when the
//! checkpoint is absent (fails under `MLXCEL_REQUIRE_MODELS=1`).
//! Run it alone under the GPU lock:
//!
//! ```sh
//! cargo test --profile test-fast --features cuda --lib decision::laya_parity_tests
//! ```

use serde_json::Value;

use super::laya_tests::{checkpoint, fixture};
use super::{DecisionMedia, load_decision_model, predict};

/// The acceptance bound on every number of the README request.
const TOLERANCE: f64 = 1e-3;
/// The bound on the mixed request (see the module docs).
const MIXED_TOLERANCE: f64 = 1.5e-2;

/// Assert `actual` matches `expected`; returns the largest number gap.
fn close(actual: &Value, expected: &Value, path: &str, tolerance: f64) -> f64 {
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
            let keys =
                |map: &serde_json::Map<String, Value>| map.keys().cloned().collect::<Vec<_>>();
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

#[test]
fn laya_matches_mlx_vlm_on_the_published_checkpoint() {
    let Some(dir) = checkpoint(true) else {
        return;
    };
    let mut loaded = load_decision_model(&dir).expect("laya loads");
    assert_eq!(loaded.model_type, "laya");
    for request in fixture()["requests"].as_array().expect("requests") {
        let name = request["name"].as_str().unwrap_or("request");
        let result = predict(
            loaded.model.as_mut(),
            Some(&request["state"]),
            &request["questions"],
            DecisionMedia::default(),
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let response = result.to_response_json("models/laya");
        let expected = &request["expected"];
        assert_eq!(response["usage"], expected["usage"], "{name}: usage");
        eprintln!("{name}: {}", response["answers"]);
        let tolerance = if name == "readme" {
            TOLERANCE
        } else {
            MIXED_TOLERANCE
        };
        let gap = close(&response["answers"], &expected["answers"], name, tolerance);
        eprintln!("{name}: largest gap to mlx-vlm {gap:.6} (tolerance {tolerance})");
    }
}
