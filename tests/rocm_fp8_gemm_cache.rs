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

//! FP8 algorithm selection must distinguish both weight layouts (#4554).
#![cfg(feature = "rocm")]

use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
use mlxcel_core::streams::DefaultDeviceGuard;
use mlxcel_core::{MlxArray, astype, dtype, from_slice_f32};
use std::process::Command;

fn check_product(m: usize, transpose: bool) {
    const K: usize = 128;
    const N: usize = 192;
    let (rows, cols) = if transpose { (N, K) } else { (K, N) };
    // One-hot rows select a known row of the logical weight. Zero and one
    // become exactly 0 and 448 under the E4M3 absmax scaling on each side.
    let weight = |r: usize, c: usize| u32::from((r * 17 + c * 5) % 23 < 10);
    let mut packed = vec![0u32; rows * cols / 8];
    for r in 0..rows {
        for c in 0..cols {
            packed[(r * cols + c) / 8] |= weight(r, c) << (4 * (c % 8));
        }
    }
    let mut x = vec![0.; m * K];
    let mut reference = Vec::with_capacity(m * N);
    for i in 0..m {
        let k = (i * 7) % K;
        x[i * K + k] = 1.;
        for j in 0..N {
            let value = if transpose {
                weight(j, k)
            } else {
                weight(k, j)
            };
            reference.push(value as f32);
        }
    }
    let x = astype(&from_slice_f32(&x, &[m as i32, K as i32]), dtype::BFLOAT16);
    let w = mlxcel_core::from_slice_u32(&packed, &[rows as i32, (cols / 8) as i32]);
    let groups = |v| {
        astype(
            &from_slice_f32(
                &vec![v; rows * cols / 64],
                &[rows as i32, (cols / 64) as i32],
            ),
            dtype::BFLOAT16,
        )
    };
    let scales = groups(1.);
    let biases = groups(0.);
    // SAFETY: All operands stay live until the result is evaluated.
    let out = unsafe {
        mlxcel_core::quantized_matmul(
            &x,
            &w,
            &scales,
            &*biases as *const MlxArray,
            transpose,
            64,
            4,
            "affine",
        )
    };
    let expected = from_slice_f32(&reference, &[m as i32, N as i32]);
    let delta = mlxcel_core::subtract(&astype(&out, dtype::FLOAT32), &expected);
    let error = mlxcel_core::max_all(&mlxcel_core::abs(&delta));
    mlxcel_core::eval(&error);
    assert_eq!(
        mlxcel_core::item_f32(&error),
        0.,
        "M={m} transpose={transpose}"
    );
}

#[test]
fn fp8_cache_distinguishes_transpose() {
    // Child process isolates the route knobs, process-wide cache and trace.
    if std::env::var_os("FP8_CACHE_TEST_CHILD").is_some() {
        let _gpu = DefaultDeviceGuard::gpu();
        // A fresh size starts the reverse order with a cold cache.
        for (m, first) in [(64, false), (96, true)] {
            for transpose in [first, !first, first, !first] {
                check_product(m, transpose);
            }
        }
        return;
    }
    if gpu_backend_kind() != GpuBackendKind::Rocm {
        eprintln!("skipping FP8 cache test on a non-ROCm device");
        return;
    }
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "fp8_cache_distinguishes_transpose",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("FP8_CACHE_TEST_CHILD", "1")
        .env("MLX_ROCM_WMMA_QMM", "0")
        .env("MLX_ROCM_QMM_DEQUANT_GEMM", "1")
        .env("MLX_ROCM_QMM_DEQUANT_M_THRESHOLD", "1")
        .env("MLXCEL_ROCM_QMM_TRACE", "1")
        .output()
        .unwrap();
    let trace = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "{trace}");
    let lookups: Vec<_> = trace
        .lines()
        .filter(|line| line.contains("[mlx-rocm] FP8 GEMM"))
        .filter_map(|line| line.split_once("cache=").map(|(_, result)| result))
        .collect();
    if trace.contains("fp8_e4m3=0") && lookups.is_empty() {
        eprintln!("skipping FP8 cache test because hipBLASLt lacks E4M3 support");
        return;
    }
    // Both layouts may choose the same winner. Observe the independent
    // selections directly, even when using a stale winner would compute correctly.
    assert_eq!(lookups, ["miss", "miss", "hit", "hit"].repeat(2), "{trace}");
}
