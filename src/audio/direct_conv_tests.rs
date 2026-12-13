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

use super::DirectConv2d;

/// Values without any symmetry, so a kernel that is not reversed shows up.
fn pattern(shape: &[i32], scale: f32) -> UniquePtr<MlxArray> {
    let count: i32 = shape.iter().product();
    let data: Vec<f32> = (0..count)
        .map(|i| ((i * 7919 % 4001) as f32 / 2000.0 - 1.0) * scale)
        .collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

#[test]
fn equals_conv2d_for_square_and_oblong_kernels() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for ([kernel_h, kernel_w], padding) in [
        ([3, 3], [1, 1]),
        ([3, 3], [0, 2]),
        ([2, 5], [1, 3]),
        ([1, 1], [0, 0]),
    ] {
        // Below the size and channel count where `conv2d` takes Winograd.
        let x = pattern(&[2, 7, 9, 3], 1.0);
        let weight = pattern(&[4, kernel_h, kernel_w, 3], 0.5);
        let bias = [0.25, -1.0, 3.0, 0.5];
        let conv = DirectConv2d::new(&weight, mlxcel_core::from_slice_f32(&bias, &[4]), padding);
        let got = conv.unwrap().forward(&x);
        let want = mlxcel_core::conv2d(&x, &weight, 1, 1, padding[0], padding[1], 1, 1, 1);
        let want = mlxcel_core::add(&want, &mlxcel_core::from_slice_f32(&bias, &[4]));
        assert_eq!(
            mlxcel_core::array_shape(&got),
            mlxcel_core::array_shape(&want)
        );
        let got = mlxcel_core::utils::array_to_vec_f32(&got);
        let want = mlxcel_core::utils::array_to_vec_f32(&want);
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "{kernel_h}x{kernel_w} {padding:?} {i}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn bad_shapes_and_padding_are_errors() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let new = |weight: &[i32], bias: &[i32], padding| {
        DirectConv2d::new(&pattern(weight, 1.0), pattern(bias, 1.0), padding).is_ok()
    };
    assert!(new(&[4, 3, 3, 2], &[4], [1, 1]));
    assert!(!new(&[4, 3, 3], &[4], [1, 1]));
    assert!(!new(&[4, 3, 3, 2], &[2], [1, 1]));
    assert!(!new(&[4, 3, 3, 2], &[4], [3, 1]));
    assert!(!new(&[4, 3, 3, 2], &[4], [1, -1]));
}
