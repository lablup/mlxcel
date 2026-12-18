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
//! every choice label identical. Every probability, choice value and metadata
//! number (`act_probability` included) must be within 1e-3 of upstream's on
//! both (measured on CUDA: 4e-4 on the README request, 5e-4 on the mixed one);
//! a score's value has the bound its probabilities imply
//! ([`score_value_tolerance`]).
//!
//! Upstream's answers depend on the MLX backend, so the fixture holds one set
//! per backend: `expected` from mlx-vlm on CUDA and `expected_metal` from
//! mlx-vlm on Metal (#4122). mlx-vlm itself moves by up to 5.8e-3 between the
//! two on the mixed request (`line`), so the CUDA answers cannot bound a
//! Metal run at 1e-3. Against its own backend's answers mlxcel stays within
//! 3e-4 on Metal. Other backends (ROCm, CPU-only builds) have no answers of
//! their own and compare against the CUDA answers. To refresh both sets, run
//! `tests/fixtures/decision/generate_laya_fixture.py` on CUDA and then on
//! Apple Silicon: each run rewrites its own backend's answers and keeps the
//! other's.
//!
//! The mixed request is the sensitive one: long rows, and the `11+` bucket's
//! temperature (0.1, clamped to 0.5) doubles every logit gap. With the erf
//! GELU in the encoder MLP (mlxcel's ModernBERT default) instead of mlx-vlm's
//! tanh `nn.gelu_approx` it drifted by 1.2e-2 on `line`, and with the tanh
//! cube rounded twice in f16 (`x * x * x` instead of `x**3`) by 3.3e-3. On an
//! f32 copy of the checkpoint the two implementations agree to four places on
//! both requests when mlx-vlm runs with `MLX_ENABLE_TF32=0` (the test
//! binaries pin it; the f32 copy is not committed). Skips when the
//! checkpoint is absent (fails under `MLXCEL_REQUIRE_MODELS=1`).
//! Run it alone under the GPU lock:
//!
//! ```sh
//! cargo test --profile test-fast --features cuda --lib decision::laya_parity_tests
//! cargo test --profile test-fast --features metal,accelerate --lib decision::laya_parity_tests
//! ```

use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
use serde_json::Value;

use super::laya::LayaModel;
use super::laya_tests::{checkpoint, fixture};
use super::{DecisionMedia, load_decision_model, predict};
use crate::test_support::checkpoint_serial::decision_checkpoint_serial;

/// The acceptance bound on every number of both requests.
const TOLERANCE: f64 = 1e-3;

/// The bound between a request run in one batch and run row by row.
const SPLIT_TOLERANCE: f64 = 5e-3;

/// The largest rounding error of a number reported to four places.
const HALF_ULP4: f64 = 5e-5;

/// The bound on a score's `value` when each of its `levels` probabilities is
/// held to `tolerance`.
///
/// The value is `sum(i * p_i)` over the level indices `0..n` (the levels'
/// `weight` metadata does not enter it, see `Answer::score`). Write the
/// difference as `sum(i * d_i) = sum(T_k)` over `k = 1..n - 1`, where
/// `T_k = sum(d_i for i >= k)` is a tail sum. Both sides sum their
/// probabilities to one, so the `d_i` sum to zero and `T_k` is also minus the
/// head sum `sum(d_i for i < k)`; hence `|T_k| <= min(k, n - k) * |d|max`, and
/// the value moves by at most `sum(min(k, n - k)) * |d|max =
/// floor(n * n / 4) * |d|max`. The bound is attained (`+|d|` on the top half
/// of the levels, `-|d|` on the bottom half), so it is the tightest the
/// probability bound allows. The test sees probabilities rounded to four
/// places, so each unrounded `|d_i|` is at most `tolerance + 2 * HALF_ULP4`,
/// and both values are rounded too. For the three-level fixture score at
/// 1e-3 the bound is 2.3e-3. A probability-consistent value cannot exceed it,
/// while a wrong formula (weights applied, levels misindexed) moves the value
/// by tenths, so the check still catches the computation.
fn score_value_tolerance(levels: usize, tolerance: f64) -> f64 {
    let span = (levels * levels / 4) as f64;
    span * (tolerance + 2.0 * HALF_ULP4) + 2.0 * HALF_ULP4
}

/// The fixture's answers for the backend this binary runs on: mlx-vlm's
/// Metal answers on Metal, its CUDA answers everywhere else.
fn expected_key() -> &'static str {
    match gpu_backend_kind() {
        GpuBackendKind::Metal => "expected_metal",
        _ => "expected",
    }
}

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
            let score_levels = (e.get("type").and_then(Value::as_str) == Some("score"))
                .then(|| e.get("probabilities").and_then(Value::as_object))
                .flatten()
                .map(serde_json::Map::len);
            e.iter()
                .map(|(key, value)| {
                    let bound = match score_levels {
                        Some(levels) if key == "value" => score_value_tolerance(levels, tolerance),
                        _ => tolerance,
                    };
                    close(&a[key], value, &format!("{path}.{key}"), bound)
                })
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
    let _serial = decision_checkpoint_serial();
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
        let expected = &request[expected_key()];
        assert!(
            expected.is_object(),
            "{name}: no {} answers",
            expected_key()
        );
        assert_eq!(response["usage"], expected["usage"], "{name}: usage");
        eprintln!("{name}: {}", response["answers"]);
        let gap = close(&response["answers"], &expected["answers"], name, TOLERANCE);
        eprintln!("{name}: largest gap to mlx-vlm {gap:.6} (tolerance {TOLERANCE})");
    }
}

/// The score bound is `floor(n * n / 4)` times the per-level probability
/// bound, plus rounding: 2.3e-3 for three levels at 1e-3 (`+d` on the top
/// level and `-d` on the bottom one move the value by `2d`), 1.2e-3 for a
/// two-level score (one step), and 4.5e-3 for four levels.
#[test]
fn score_value_tolerance_follows_the_level_span() {
    assert!((score_value_tolerance(3, TOLERANCE) - 2.3e-3).abs() < 1e-12);
    assert!((score_value_tolerance(4, TOLERANCE) - 4.5e-3).abs() < 1e-12);
    assert!((score_value_tolerance(2, TOLERANCE) - 1.2e-3).abs() < 1e-12);
    assert!((score_value_tolerance(1, TOLERANCE) - 1e-4).abs() < 1e-12);
}

/// A request split into one forward per row (the path a request over
/// `MAX_BATCH_TOKENS` takes) keeps the usage and every label of the single
/// padded batch, and every number within [`SPLIT_TOLERANCE`] of it. Padding
/// is masked out of every layer, so the rows are the same computation; only
/// f16 kernel rounding at the other batch shapes moves the numbers (measured
/// 1e-3 on the README request, 2.7e-3 on the mixed score's expected value,
/// which sums level index times probability).
#[test]
fn laya_split_batches_answer_like_one_batch() {
    let _serial = decision_checkpoint_serial();
    let Some(dir) = checkpoint(true) else {
        return;
    };
    let mut whole = LayaModel::load(&dir).expect("laya loads");
    let mut split = LayaModel::load(&dir)
        .expect("laya loads")
        .with_max_batch_tokens(1);
    for request in fixture()["requests"].as_array().expect("requests") {
        let name = request["name"].as_str().unwrap_or("request");
        let run = |model: &mut LayaModel| {
            predict(
                model,
                Some(&request["state"]),
                &request["questions"],
                DecisionMedia::default(),
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .to_response_json("models/laya")
        };
        let (one, rows) = (run(&mut whole), run(&mut split));
        assert_eq!(rows["usage"], one["usage"], "{name}: usage");
        let gap = close(&rows["answers"], &one["answers"], name, SPLIT_TOLERANCE);
        eprintln!("{name}: split vs one batch {gap:.6} (tolerance {SPLIT_TOLERANCE})");
    }
}
