// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! `fast::rms_norm` over a broadcast input (issue #4118).
//!
//! A broadcast input whose row stride is 0 takes the packed path, and the
//! packed output adopts the input layout, so it holds one stored row per
//! stored input row. The ROCm launcher counted `out.size() / axis_size` rows
//! instead of `x.data_size() / axis_size`, so every row past the first read
//! and wrote another row's worth of memory past both buffers. The values a
//! caller reads back stay right, because the broadcast output only shows its
//! stored rows; what changes is whether the kernel touches memory it does not
//! own. The broadcast here is wide enough (256 MiB past a 1 KiB buffer) that
//! the overrun leaves the mapped allocations and faults.
//!
//! GPU-only: on CPU-only builds `fast::rms_norm` takes the op-by-op fallback,
//! which would materialize the whole broadcast, so the test returns early.

use crate::ffi;
use crate::utils::array_to_vec_f32;

/// Host reference: `x / sqrt(mean(x^2) + eps)` with a unit weight.
fn reference(row: &[f32], eps: f32) -> Vec<f32> {
    let ms: f64 = row
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / row.len() as f64;
    let inv = 1.0 / (ms + f64::from(eps)).sqrt();
    row.iter().map(|&v| (f64::from(v) * inv) as f32).collect()
}

fn assert_row(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-4 * w.abs().max(1.0),
            "{label}[{i}]: got {g}, want {w}"
        );
    }
}

/// One stored row broadcast to `2^18` rows: the norm runs one row.
#[test]
fn a_row_broadcast_input_normalizes_only_its_stored_row() {
    if !ffi::gpu_backend_available() {
        return;
    }
    let (rows, k, eps) = (1i32 << 18, 256i32, 1e-5f32);
    let row: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.5).collect();
    let x = ffi::broadcast_to(&ffi::from_slice_f32(&row, &[1, k]), &[rows, k]);
    let w = ffi::ones(&[k], crate::dtype::FLOAT32);
    let out = ffi::fast_rms_norm(&x, &w, eps);
    ffi::eval(&out);
    let want = reference(&row, eps);
    assert_row(
        &array_to_vec_f32(&ffi::slice(&out, &[0, 0], &[1, k])),
        &want,
        "first row",
    );
    assert_row(
        &array_to_vec_f32(&ffi::slice(&out, &[rows - 1, 0], &[rows, k])),
        &want,
        "last row",
    );
}

/// A broadcast middle dimension (`[2, 1, k]` to `[2, 3, k]`, strides
/// `[k, 0, 1]`): two stored rows, each shown three times.
#[test]
fn a_middle_broadcast_input_keeps_each_stored_row() {
    if !ffi::gpu_backend_available() {
        return;
    }
    let (k, eps) = (8i32, 1e-5f32);
    let data: Vec<f32> = (0..2 * k).map(|i| (i as f32) - 5.0).collect();
    let x = ffi::broadcast_to(&ffi::from_slice_f32(&data, &[2, 1, k]), &[2, 3, k]);
    let w = ffi::ones(&[k], crate::dtype::FLOAT32);
    let out = ffi::fast_rms_norm(&x, &w, eps);
    let got = array_to_vec_f32(&out);
    for outer in 0..2usize {
        let want = reference(&data[outer * k as usize..(outer + 1) * k as usize], eps);
        for mid in 0..3usize {
            let base = (outer * 3 + mid) * k as usize;
            assert_row(
                &got[base..base + k as usize],
                &want,
                &format!("[{outer}, {mid}]"),
            );
        }
    }
}
