// Copyright 2026 Lablup Inc.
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
//! Clean-process timing probe for dense MXFP4. Run once with
//! `MLXCEL_FP4_MODE=w4a16` and once with `MLXCEL_FP4_MODE=w4a4`; the execution
//! trace proves which kernel each arm reached.

use std::time::Instant;

use mlxcel_core::{self, dtype};

fn env_i32(name: &str, default: i32) -> i32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let n = env_i32("PROBE_N", 1024);
    let k = env_i32("PROBE_K", 1024);
    let iterations = env_i32("PROBE_ITERS", 20);
    let rows: Vec<i32> = std::env::var("PROBE_ROWS")
        .ok()
        .map(|value| {
            value
                .split(',')
                .map(|row| row.parse().expect("invalid PROBE_ROWS"))
                .collect()
        })
        .unwrap_or_else(|| vec![1, 8, 32, 33, 512]);
    println!(
        "mode={} {}",
        std::env::var("MLXCEL_FP4_MODE").unwrap_or_else(|_| "auto".into()),
        mlxcel_core::fp4_capability::current_summary()
    );
    let dense = unsafe { mlxcel_core::random_normal(&[n, k], dtype::BFLOAT16, std::ptr::null()) };
    let quantized = mlxcel_core::quantize_weights_with_mode(&dense, 32, 4, "mxfp4");
    let w = mlxcel_core::quantized_weights_w(&quantized);
    let scales = mlxcel_core::quantized_weights_scales(&quantized);
    mlxcel_core::eval(&w);
    mlxcel_core::eval(&scales);
    for rows in rows {
        let x =
            unsafe { mlxcel_core::random_normal(&[rows, k], dtype::BFLOAT16, std::ptr::null()) };
        for _ in 0..2 {
            let y = unsafe {
                mlxcel_core::quantized_matmul(
                    &x,
                    &w,
                    &scales,
                    std::ptr::null(),
                    true,
                    32,
                    4,
                    "mxfp4",
                )
            };
            mlxcel_core::eval(&y);
        }
        let start = Instant::now();
        for _ in 0..iterations {
            let y = unsafe {
                mlxcel_core::quantized_matmul(
                    &x,
                    &w,
                    &scales,
                    std::ptr::null(),
                    true,
                    32,
                    4,
                    "mxfp4",
                )
            };
            mlxcel_core::eval(&y);
        }
        let micros = start.elapsed().as_secs_f64() * 1.0e6 / f64::from(iterations);
        println!("rows={rows} n={n} k={k} average_us={micros:.3}");
    }
}
