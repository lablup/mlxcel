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

//! Dense products on both sides of the row limits the Metal `matmul.cpp`
//! overlay raises: `gemv_wide` at 12 and 64 float32 rows, the thin NAX GEMM
//! at 64 and 96.

use crate::dtype::{BFLOAT16, FLOAT16, FLOAT32};
use crate::utils::array_to_vec_f32;

fn values(count: i32, seed: i32) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 37 + seed) % 101) as f32 / 64.0 - 0.75)
        .collect()
}

fn check(rows: i32, n: i32, k: i32, dt: i32, tolerance: f64) {
    let (xh, wh) = (values(rows * k, 5), values(n * k, 11));
    let x = crate::astype(&crate::from_slice_f32(&xh, &[1, rows, k]), dt);
    let w = crate::astype(&crate::from_slice_f32(&wh, &[n, k]), dt);
    let got = crate::matmul(&x, &crate::transpose(&w));
    let got = array_to_vec_f32(&crate::astype(&got, FLOAT32));
    let (n, k) = (n as usize, k as usize);
    for (i, got) in got.iter().enumerate() {
        let (r, c) = (i / n, i % n);
        let terms = || (0..k).map(|j| f64::from(xh[r * k + j]) * f64::from(wh[c * k + j]));
        let (want, scale) = (terms().sum::<f64>(), terms().map(f64::abs).sum::<f64>());
        assert!(
            (f64::from(*got) - want).abs() <= tolerance * scale,
            "dtype {dt} rows {rows} n {n} k {k} row {r} col {c}: {got} vs {want}"
        );
    }
}

#[test]
fn narrow_f32_products_match_across_the_wide_gemv_limit() {
    for rows in [12, 13, 16, 17, 31, 63, 64, 65] {
        for n in [3, 24, 64, 65] {
            check(rows, n, 128, FLOAT32, 1e-6);
        }
    }
}

#[test]
fn half_products_match_across_the_thin_gemm_limit() {
    for dt in [FLOAT16, BFLOAT16] {
        let tolerance = if dt == FLOAT16 { 2e-3 } else { 1e-2 };
        for rows in [63, 64, 65, 80, 95, 96, 97] {
            for (n, k) in [(96, 256), (130, 100)] {
                check(rows, n, k, dt, tolerance);
            }
        }
    }
}
