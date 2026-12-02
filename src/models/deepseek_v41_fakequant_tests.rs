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
use mlxcel_core::utils::array_to_vec_f32;

fn f32_array(values: &[f32], shape: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_f32(values, shape)
}

fn values(a: &MlxArray) -> Vec<f32> {
    array_to_vec_f32(&mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32))
}

#[test]
fn fp8_roundtrip_rounds_to_the_hand_computed_e4m3_grid() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Block [1.1, 0, 0, 0]: amax 1.1 -> ue8m0 scale 2**ceil(log2(1.1/448))
    // = 2**-8. 1.1 / 2**-8 = 281.6, e4m3 step at 281.6 is 2**5 = 32,
    // 281.6/32 = 8.8 rounds half-even to 9, 9 * 32 * 2**-8 = 1.125.
    let x = f32_array(&[1.1, 0.0, 0.0, 0.0], &[1, 4]);
    let y = fake_quant_fp8_ue8m0(&x, 4).expect("divisible");
    let got = values(&y);
    assert!((got[0] - 1.125).abs() < 1e-6, "got {got:?}");
    assert_eq!(got[1..], [0.0, 0.0, 0.0]);
}

#[test]
fn fp8_roundtrip_keeps_exactly_representable_values() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let x = f32_array(&[1.0, -2.0, 0.5, 0.0], &[1, 4]);
    let y = fake_quant_fp8_ue8m0(&x, 4).expect("divisible");
    let got = values(&y);
    for (input, output) in [1.0_f32, -2.0, 0.5, 0.0].iter().zip(got.iter()) {
        assert!(
            (input - output).abs() < 1e-6,
            "expected {input}, got {output}"
        );
    }
}

#[test]
fn fp8_roundtrip_saturates_at_the_e4m3_maximum() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // The scale keeps 448 itself representable, so an out-of-range entry
    // clips to 448 rather than overflowing.
    let mut block = vec![0.0_f32; 32];
    block[0] = 1000.0;
    let x = f32_array(&block, &[1, 32]);
    let y = fake_quant_fp8_ue8m0(&x, 32).expect("divisible");
    let got = values(&y);
    // amax 1000 -> power-of-two scale 4; 1000/4 = 250 rounds up to the e4m3
    // grid point 256, so the block reconstructs 1024 (inside 448 * scale).
    assert!((got[0] - 1024.0).abs() < 1e-3, "got {got:?}");
}

#[test]
fn fp4_e4m3_scale_ties_round_to_the_even_grid_point() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // amax 6 -> e4m3 scale 1.0. 5.0 sits exactly between 4.0 and 6.0 on the
    // e2m1 grid; the reference's threshold table picks 4.0.
    let mut block = vec![0.0_f32; 16];
    block[0] = 5.0;
    block[1] = 6.0;
    let x = f32_array(&block, &[1, 16]);
    let y = fake_quant_fp4_e4m3(&x, 16).expect("divisible");
    let got = values(&y);
    assert!((got[0] - 4.0).abs() < 1e-6, "got {got:?}");
    assert!((got[1] - 6.0).abs() < 1e-6, "got {got:?}");
}

#[test]
fn fp4_e4m3_scale_keeps_grid_values() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut block = vec![0.0_f32; 16];
    for (slot, value) in block.iter_mut().take(5).zip([6.0_f32, 3.0, 1.5, 0.5, -6.0]) {
        *slot = value;
    }
    let x = f32_array(&block, &[1, 16]);
    let y = fake_quant_fp4_e4m3(&x, 16).expect("divisible");
    let got = values(&y);
    for (input, output) in [6.0_f32, 3.0, 1.5, 0.5, -6.0].iter().zip(got.iter()) {
        assert!(
            (input - output).abs() < 1e-6,
            "expected {input}, got {output}"
        );
    }
}

#[test]
fn fp4_ue8m0_rounds_like_the_threshold_table() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // amax 5 -> ue8m0 scale 2**ceil(log2(5/6)) = 1.0; 5.0 rounds to 4.0.
    let mut block = vec![0.0_f32; 32];
    block[0] = 5.0;
    let x = f32_array(&block, &[1, 32]);
    let y = fake_quant_fp4_ue8m0(&x, 32).expect("divisible");
    let got = values(&y);
    assert!((got[0] - 4.0).abs() < 1e-6, "got {got:?}");
}

#[test]
fn e4m3_roundtrip_uses_the_subnormal_step_below_min_normal() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // 0.0006 is below the minimum normal (2**-6), so the step is 2**-9 and
    // 0.0006 / 2**-9 = 0.3072 rounds to 0.
    let x = f32_array(&[0.0006, 0.0, 0.0, 0.0], &[1, 4]);
    let y = round_to_e4m3(&x);
    let got = values(&y);
    assert_eq!(got[0], 0.0);
    // 0.003 (just above 2**-9 = 0.001953125) rounds to 2**-9 * 2 = 0.00390625.
    let x = f32_array(&[0.003_f32], &[1, 1]);
    let got = values(&round_to_e4m3(&x));
    assert!((got[0] - 0.00390625).abs() < 1e-9, "got {got:?}");
}

#[test]
fn fake_quant_refuses_a_width_the_block_does_not_divide() {
    let x = f32_array(&[1.0, 2.0, 3.0], &[1, 3]);
    assert!(fake_quant_fp8_ue8m0(&x, 32).is_err());
    assert!(fake_quant_fp4_e4m3(&x, 16).is_err());
}

#[test]
fn fake_quant_preserves_the_activation_dtype() {
    let x = f32_array(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let y = fake_quant_fp8_ue8m0(&x, 4).expect("divisible");
    assert_eq!(mlxcel_core::array_dtype(&y), mlxcel_core::dtype::FLOAT32);
}
