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
use crate::imagegen::testing::{det, values};
use crate::models::embedding_test_support::mlx_test_guard;
use serde_json::Value;

const PARAMS: ApgParams = ApgParams {
    momentum: -0.75,
    eta: 0.5,
    norm_threshold: 2.5,
    scale: 3.0,
};

fn native(name: &str) -> UniquePtr<MlxArray> {
    mlxcel_core::astype(&det(name, &[6, 4], 2.0, 0.0), dtype::BFLOAT16)
}

/// Five valid rows of six.
fn valid() -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_f32(&[1.0, 1.0, 1.0, 1.0, 1.0, 0.0], &[6, 1])
}

fn zeros() -> UniquePtr<MlxArray> {
    mlxcel_core::zeros(&[6, 4], dtype::BFLOAT16)
}

#[test]
fn two_steps_with_momentum_match_the_reference() {
    let _guard = mlx_test_guard();
    let refs: Value =
        serde_json::from_str(include_str!("../../tests/fixtures/diffusion/ab3_apg.json")).unwrap();
    let (cond, mut uncond) = (native("apg.cond"), native("apg.uncond"));
    let mut previous = zeros();
    for step in refs["apg"].as_array().unwrap() {
        let out = adaptive_projected_guidance(&cond, &uncond, &previous, &valid(), PARAMS, 0);
        assert_eq!(mlxcel_core::array_dtype(&out.guided), dtype::FLOAT32);
        assert_eq!(mlxcel_core::array_dtype(&out.delta), dtype::BFLOAT16);
        for (name, got) in [("guided", &out.guided), ("delta", &out.delta)] {
            let want = step[name].as_array().unwrap();
            for (got, want) in values(got).iter().zip(want) {
                let want = want.as_f64().unwrap();
                // One BF16 step at the largest magnitudes here.
                assert!(
                    (f64::from(*got) - want).abs() <= 0.032,
                    "{name}: {got} {want}"
                );
            }
        }
        previous = out.delta;
        uncond = mlxcel_core::multiply_scalar(&uncond, 0.5);
    }
}

#[test]
fn scale_one_returns_the_masked_conditional_prediction() {
    let _guard = mlx_test_guard();
    let cond = native("apg.cond");
    let params = ApgParams {
        scale: 1.0,
        ..PARAMS
    };
    let out =
        adaptive_projected_guidance(&cond, &native("apg.uncond"), &zeros(), &valid(), params, 0);
    let mut want = values(&cond);
    want[20..].fill(0.0);
    assert_eq!(values(&out.guided), want);
}

/// A zero prediction has no direction; the norm floor keeps the result finite.
#[test]
fn zero_predictions_stay_finite() {
    let _guard = mlx_test_guard();
    let out = adaptive_projected_guidance(&zeros(), &zeros(), &zeros(), &valid(), PARAMS, 0);
    assert!(values(&out.guided).iter().all(|v| *v == 0.0));
}

/// The returned momentum is the difference before clipping.
#[test]
fn clipping_bounds_the_update_but_not_the_momentum() {
    let _guard = mlx_test_guard();
    let cond = mlxcel_core::full_f32(&[6, 4], 40.0, dtype::BFLOAT16);
    let out = adaptive_projected_guidance(&cond, &zeros(), &zeros(), &valid(), PARAMS, 0);
    assert_eq!(values(&out.delta)[0], 40.0);
    // Parallel to the prediction: 2.5 / sqrt(5) per row, times eta and scale - 1.
    let want = 40.0 + 2.0 * 0.5 * 2.5 / 5f32.sqrt();
    assert!((values(&out.guided)[0] - want).abs() < 0.25);
}
