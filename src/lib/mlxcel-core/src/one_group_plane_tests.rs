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

//! A quantized plane with one group per row evaluates (issue #4173).
//!
//! Such a plane's scales and biases end in an axis of length 1, whose stride
//! MLX leaves arbitrary (`broadcast` gives it 0). The CUDA kernel checks
//! compare the last two strides literally, so every kernel refused the plane
//! and `quantized_matmul` threw "No implementation for problem shape", which
//! aborts the process at eval. The CUDA `quantized.cpp` overlay now hands the
//! checks dense strides.
//!
//!   cargo test -p mlxcel-core --lib one_group_plane_tests

use super::*;
use crate::streams::lock_default_device;

fn wave(shape: &[i32], scale: f32) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let values: Vec<f32> = (0..n).map(|i| ((i as f32) * scale).sin()).collect();
    from_slice_f32(&values, shape)
}

struct Plane {
    weight: UniquePtr<MlxArray>,
    scales: UniquePtr<MlxArray>,
    biases: UniquePtr<MlxArray>,
    group_size: i32,
    bits: i32,
}

impl Plane {
    /// Quantize a `[batch, out, group_size]` plane: one group per row.
    fn new(batch: i32, out: i32, group_size: i32, bits: i32) -> Self {
        let q = quantize_weights(&wave(&[batch, out, group_size], 0.13), group_size, bits);
        let plane = Self {
            weight: quantized_weights_w(&q),
            scales: quantized_weights_scales(&q),
            biases: quantized_weights_biases(&q),
            group_size,
            bits,
        };
        assert_eq!(array_shape(&plane.scales), vec![batch, out, 1]);
        plane
    }

    fn dequantized(&self) -> UniquePtr<MlxArray> {
        unsafe {
            dequantize(
                &self.weight,
                &self.scales,
                &*self.biases,
                self.group_size,
                self.bits,
                "affine",
            )
        }
    }
}

/// The values of a `[batch, out, 1]` array as a view of `[batch, 1, out]`
/// data: still row-contiguous, with stride `out` on the last axis.
fn transposed_view(a: &MlxArray) -> UniquePtr<MlxArray> {
    let shape = array_shape(a);
    let values = crate::utils::array_to_vec_f32(a);
    swap_axes(&from_slice_f32(&values, &[shape[0], 1, shape[1]]), -1, -2)
}

fn assert_close(got: &MlxArray, want: &MlxArray, case: &str) {
    assert_eq!(array_shape(got), array_shape(want), "{case}: shape");
    let (got, want) = (contiguous(got, false), contiguous(want, false));
    let (got, want) = (
        crate::utils::array_to_vec_f32(&got),
        crate::utils::array_to_vec_f32(&want),
    );
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst <= 1e-3,
        "{case}: differs from the dequantized product by {worst}"
    );
}

#[test]
fn quantized_matmul_runs_one_group_per_row() {
    let _device_lock = lock_default_device();
    for (group_size, bits) in [(32, 4), (32, 8), (64, 4), (64, 8)] {
        let plane = Plane::new(2, 16, group_size, bits);
        let dense = plane.dequantized();
        // `x` has one batch axis more than the plane, so MLX broadcasts the
        // plane and its length-1 axis gets stride 0. Few and many rows select
        // different kernels.
        for rows in [3, 20] {
            for transpose in [true, false] {
                let (cols, w) = if transpose {
                    (group_size, swap_axes(&dense, -1, -2))
                } else {
                    (16, copy(&dense))
                };
                let x = wave(&[1, 2, rows, cols], 0.29);
                let out = unsafe {
                    quantized_matmul(
                        &x,
                        &plane.weight,
                        &plane.scales,
                        &*plane.biases,
                        transpose,
                        group_size,
                        bits,
                        "affine",
                    )
                };
                assert_close(
                    &out,
                    &matmul(&x, &w),
                    &format!("group {group_size}, {bits}-bit, {rows} rows, transpose {transpose}"),
                );
            }
        }
    }
}

#[test]
fn gather_qmm_runs_one_group_per_row() {
    let _device_lock = lock_default_device();
    for (group_size, bits) in [(32, 4), (64, 4), (64, 8)] {
        let mut plane = Plane::new(4, 16, group_size, bits);
        // `gather_qmm` does not broadcast the plane. A transposed view gives
        // the length-1 axis a stride other than 1 here.
        plane.scales = transposed_view(&plane.scales);
        plane.biases = transposed_view(&plane.biases);
        let experts = from_slice_i32(&[2, 0, 3], &[3]);
        let x = wave(&[3, 1, group_size], 0.29);
        let out = unsafe {
            gather_qmm(
                &x,
                &plane.weight,
                &plane.scales,
                &*plane.biases,
                std::ptr::null(),
                &*experts,
                true,
                group_size,
                bits,
                false,
                "affine",
                std::ptr::null(),
            )
        };
        let picked = take(&plane.dequantized(), &experts, 0);
        assert_close(
            &out,
            &matmul(&x, &swap_axes(&picked, -1, -2)),
            &format!("gather, group {group_size}, {bits}-bit"),
        );
    }
}
