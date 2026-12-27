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
//! Numeric probe for the NVFP4 QuantizedMatmul prefill paths on CUDA:
//! relative error of `quantized_matmul` against `x @ dequantize(w).T` in f32,
//! for row counts that reach the matrix-vector, dequantize + cuBLASLt and
//! (with MLXCEL_NVFP4_W4A4_PREFILL=1) the block-scaled FP4 paths.
use mlxcel_core::{self, dtype};

fn main() {
    let shapes: Vec<(i32, i32)> = match std::env::var("PROBE_SHAPES").ok() {
        Some(v) => v
            .split(',')
            .map(|p| {
                let mut it = p.split('x');
                (
                    it.next().unwrap().parse().unwrap(),
                    it.next().unwrap().parse().unwrap(),
                )
            })
            .collect(),
        None => vec![(21504, 5376), (5376, 21504)],
    };
    for (n, k) in shapes {
        let dense =
            unsafe { mlxcel_core::random_normal(&[n, k], dtype::BFLOAT16, std::ptr::null()) };
        let q = mlxcel_core::quantize_weights_with_mode(&dense, 16, 4, "nvfp4");
        let w = mlxcel_core::quantized_weights_w(&q);
        let s = mlxcel_core::quantized_weights_scales(&q);
        mlxcel_core::eval(&w);
        mlxcel_core::eval(&s);
        let deq = unsafe { mlxcel_core::dequantize(&w, &s, std::ptr::null(), 16, 4, "nvfp4") };
        let deq = mlxcel_core::astype(&deq, dtype::FLOAT32);
        // PROBE_OUTLIER=f multiplies a few fixed channels by f, the shape of
        // the outlier channels transformer activations carry.
        let outlier: f32 = std::env::var("PROBE_OUTLIER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0);
        let mut gain = vec![1.0f32; k as usize];
        for c in [7usize, 1031, 2711, 4099] {
            gain[c % k as usize] = outlier;
        }
        let gain = mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(&gain, &[1, 1, k]),
            dtype::BFLOAT16,
        );
        let rows_list: Vec<i32> = std::env::var("PROBE_ROWS")
            .ok()
            .map(|v| v.split(',').map(|r| r.parse().unwrap()).collect())
            .unwrap_or(vec![1, 2, 8, 16, 32, 33, 512, 513]);
        for &rows in &rows_list {
            let x = unsafe {
                mlxcel_core::random_normal(&[1, rows, k], dtype::BFLOAT16, std::ptr::null())
            };
            let x = mlxcel_core::multiply(&x, &gain);
            let y = unsafe {
                mlxcel_core::quantized_matmul(&x, &w, &s, std::ptr::null(), true, 16, 4, "nvfp4")
            };
            let r = mlxcel_core::matmul(
                &mlxcel_core::astype(&x, dtype::FLOAT32),
                &mlxcel_core::transpose_axes(&deq, &[1, 0]),
            );
            let d = mlxcel_core::subtract(&mlxcel_core::astype(&y, dtype::FLOAT32), &r);
            let num = mlxcel_core::sum_all(&mlxcel_core::square(&d));
            let den = mlxcel_core::sum_all(&mlxcel_core::square(&r));
            mlxcel_core::eval(&num);
            mlxcel_core::eval(&den);
            let rel = (mlxcel_core::item_f32(&num) / mlxcel_core::item_f32(&den)).sqrt();
            // Row-invariance: the last row computed alone against its row in the batch.
            let last = mlxcel_core::slice(&x, &[0, rows - 1, 0], &[1, rows, k]);
            let alone = unsafe {
                mlxcel_core::quantized_matmul(&last, &w, &s, std::ptr::null(), true, 16, 4, "nvfp4")
            };
            let in_batch = mlxcel_core::slice(&y, &[0, rows - 1, 0], &[1, rows, n]);
            let same = mlxcel_core::array_equal(&alone, &in_batch, false);
            mlxcel_core::eval(&same);
            let same = mlxcel_core::item_bool(&same);
            println!(
                "N={n} K={k} rows={rows}: relative error {rel:.3e}, last row bit-identical alone: {same}"
            );
        }
    }
}
