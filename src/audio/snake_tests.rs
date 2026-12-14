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

use mlxcel_core::{MlxArray, UniquePtr};

use super::{SnakeGain, snake, snake_fused};

fn array(data: &[f32], shape: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_f32(data, shape)
}

#[test]
fn matches_the_formula_with_either_gain_and_any_broadcast_axis() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let x: Vec<f32> = (0..24).map(|i| i as f32 * 0.37 - 4.0).collect();
    let alpha = [0.5f32, 1.0, 2.5];
    let gain = [2.0f32, 0.3, 1.7];
    // Factors per last-axis element, then per element of the axis before it.
    for (x_shape, factor_shape) in [([2, 4, 3], vec![3]), ([2, 3, 4], vec![3, 1])] {
        let input = array(&x, &x_shape);
        let (a, g) = (array(&alpha, &factor_shape), array(&gain, &factor_shape));
        let multiplied = snake(&input, &a, SnakeGain::Multiply(&g));
        let divided = snake(&input, &a, SnakeGain::Divide(&g));
        assert_eq!(mlxcel_core::array_shape(&multiplied), x_shape);
        let multiplied = mlxcel_core::utils::array_to_vec_f32(&multiplied);
        let divided = mlxcel_core::utils::array_to_vec_f32(&divided);
        for (i, &v) in x.iter().enumerate() {
            let k = if factor_shape.len() == 1 {
                i % 3
            } else {
                (i / 4) % 3
            };
            let power = (alpha[k] * v).sin().powi(2);
            assert!((multiplied[i] - (v + gain[k] * power)).abs() < 1e-5, "{i}");
            assert!((divided[i] - (v + power / gain[k])).abs() < 1e-5, "{i}");
        }
    }
}

#[test]
fn half_precision_input_keeps_its_dtype() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for dtype in [mlxcel_core::dtype::FLOAT16, mlxcel_core::dtype::BFLOAT16] {
        let cast = |v: &[f32]| mlxcel_core::astype(&array(v, &[v.len() as i32]), dtype);
        let y = snake(
            &cast(&[0.5, -1.0]),
            &cast(&[1.0, 2.0]),
            SnakeGain::Multiply(&cast(&[1.0, 0.5])),
        );
        assert_eq!(mlxcel_core::array_dtype(&y), dtype);
    }
}

#[test]
fn the_fused_form_rounds_a_half_precision_result_once() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let alpha = [0.5f32, 1.25, 2.5];
    let gain = [2.0f32, 0.3125, 1.75];
    // Two shapes in a row reuse the shapeless kernel; bins are the third axis.
    for [batch, time, channels] in [[1, 2, 8], [2, 5, 16]] {
        let shape = [batch, time, 3, channels];
        let count: i32 = shape.iter().product();
        let x: Vec<f32> = (0..count).map(|i| (i % 97) as f32 * 0.125 - 6.0).collect();
        let input = array(&x, &shape);
        for dtype in [mlxcel_core::dtype::FLOAT16, mlxcel_core::dtype::FLOAT32] {
            let cast = |a: &MlxArray| mlxcel_core::astype(a, dtype);
            let y = snake_fused(
                &cast(&input),
                &cast(&array(&alpha, &[3, 1])),
                &cast(&array(&gain, &[3, 1])),
            );
            assert_eq!(mlxcel_core::array_dtype(&y), dtype);
            assert_eq!(mlxcel_core::array_shape(&y), shape);
            // Half a unit in the last place of the FP16 result, plus the f32 error.
            let epsilon = if dtype == mlxcel_core::dtype::FLOAT16 {
                2f32.powi(-11)
            } else {
                0.0
            };
            for (i, (&got, &v)) in mlxcel_core::utils::array_to_vec_f32(&y)
                .iter()
                .zip(&x)
                .enumerate()
            {
                let k = i / channels as usize % 3;
                let want = v + gain[k] * (alpha[k] * v).sin().powi(2);
                let bound = epsilon * want.abs().max(2f32.powi(-14)) + 2e-6;
                assert!((got - want).abs() <= bound, "{i}: {got} vs {want}");
            }
        }
    }
}
