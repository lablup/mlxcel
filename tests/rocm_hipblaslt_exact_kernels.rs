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

//! The ROCm overlay runs a hipBLASLt algorithm only for the size it was chosen
//! for, and its two GEMM caches stay within their limits (issue #4481).
//!
//! The algorithm cache used to round the sizes of untransposed products up, so
//! the kernel chosen for 16x16x16 also ran 5x8x8. It then read memory in front
//! of its first operand although `hipblasLtMatmul` returned success. The products
//! here run through the same cached route on buffers that start, and then on
//! buffers that end, where mapped memory does, so an access outside them faults.
//! After a fault (`HSA_STATUS_ERROR_MEMORY_FAULT`) the GPU queue is unusable and
//! the process may abort, which is why these cases have a test binary of their
//! own.
//!
//! Skips on any other backend, and is not built on Windows, where HIP does not
//! offer the memory mapping calls yet. Run on a ROCm host with:
//!
//! ```sh
//! cargo test --features rocm --test rocm_hipblaslt_exact_kernels -- --test-threads=1
//! ```

#![cfg(all(feature = "rocm", not(windows)))]

use std::sync::{Mutex, MutexGuard, PoisonError};

use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
use mlxcel_core::rocm_hipblaslt_handles::{
    GEMM_OUTPUT_GUARD, cache_stats, guarded_gemm_for_test, handle_stats,
};

/// The cases read process-wide counters; run them one at a time.
static SERIAL: Mutex<()> = Mutex::new(());
/// Fill values on the side of each buffer that has mapped memory.
const GUARD: usize = 4096;

type Size = (i32, i32, i32);

fn rocm_lock() -> Option<MutexGuard<'static, ()>> {
    if gpu_backend_kind() != GpuBackendKind::Rocm {
        eprintln!("skipping: not running on a ROCm device");
        return None;
    }
    Some(SERIAL.lock().unwrap_or_else(PoisonError::into_inner))
}

/// `v` in `-2..=2` as bf16 or f16 bits.
fn encode(v: i32, bf16: bool) -> u16 {
    let magnitude = match (v.abs(), bf16) {
        (0, _) => 0,
        (1, true) => 0x3f80,
        (1, false) => 0x3c00,
        (2, _) => 0x4000,
        _ => panic!("{v} is outside -2..=2"),
    };
    if v < 0 { magnitude | 0x8000 } else { magnitude }
}

fn decode(bits: u16, bf16: bool) -> f32 {
    if bf16 {
        return f32::from_bits(u32::from(bits) << 16);
    }
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from(bits >> 10 & 0x1f);
    let fraction = f32::from(bits & 0x3ff) / 1024.0;
    sign * match exponent {
        0 => fraction * 2f32.powi(-14),
        0x1f if fraction == 0.0 => f32::INFINITY,
        0x1f => f32::NAN,
        _ => (1.0 + fraction) * 2f32.powi(exponent - 15),
    }
}

/// Runs one product with its buffers at the start or the end of mapped memory
/// and checks its values against the host.
fn check_product((m, n, k): Size, bf16: bool, at_start: bool) {
    let what = format!("{m}x{n}x{k} {}", if bf16 { "bf16" } else { "f16" });
    let (rows, cols, inner) = (m as usize, n as usize, k as usize);
    let a: Vec<i32> = (0..rows * inner).map(|i| (i * 7 % 5) as i32 - 2).collect();
    let b: Vec<i32> = (0..inner * cols).map(|i| (i * 3 % 5) as i32 - 2).collect();
    let bits = |v: &[i32]| v.iter().map(|&x| encode(x, bf16)).collect::<Vec<_>>();
    let out = guarded_gemm_for_test((m, n, k), bf16, &bits(&a), &bits(&b), GUARD, at_start)
        .unwrap_or_else(|e| panic!("{what}: {e}"));
    assert_eq!(out.len(), rows * cols + GUARD, "{what}");
    let (c, fill) = if at_start {
        out.split_at(rows * cols)
    } else {
        let (fill, c) = out.split_at(GUARD);
        (c, fill)
    };
    let written = fill.iter().filter(|&&v| v != GEMM_OUTPUT_GUARD).count();
    assert_eq!(written, 0, "{what}: values written outside the output");
    for (i, &got) in c.iter().enumerate() {
        let (row, col) = (i % rows, i / rows);
        let terms = (0..inner).map(|q| a[row + q * rows] * b[q + col * inner]);
        let (want, abs_sum) = terms.fold((0, 0), |(s, t), p| (s + p, t + p.abs()));
        // The gfx11 kernels leave a small residue where terms cancel (#2206).
        let allowed = inner as f32 * f32::EPSILON * abs_sum as f32;
        let got = decode(got, bf16);
        let error = (got - want as f32).abs();
        assert!(
            error <= allowed,
            "{what}: ({row}, {col}) is {got}, expected {want}"
        );
    }
}

/// How many algorithms hipBLASLt had to choose while `run` ran.
fn selections(run: impl FnOnce()) -> u64 {
    let before = cache_stats().algo_selections;
    run();
    cache_stats().algo_selections - before
}

#[test]
fn a_smaller_product_does_not_reuse_the_kernel_of_a_larger_one() {
    let Some(_serial) = rocm_lock() else { return };
    let shapes = [(16, 16), (3, 1), (8, 8), (2, 2), (17, 8), (12, 65)];
    let small: Vec<Size> = [1, 2, 3, 5, 7, 8, 15, 17]
        .into_iter()
        .flat_map(|m| shapes.map(|(n, k)| (m, n, k)))
        .collect();
    for bf16 in [true, false] {
        check_product((16, 16, 16), bf16, true);
        let run_all = |at_start| {
            for &size in &small {
                check_product(size, bf16, at_start);
            }
        };
        // The memory checks run first: they show what a borrowed kernel does.
        // The count then catches one that happened to do no harm.
        let first = selections(|| run_all(true));
        assert_eq!(
            first,
            small.len() as u64,
            "a size ran a kernel chosen for another"
        );
        assert_eq!(
            selections(|| run_all(false)),
            0,
            "a size was chosen for twice"
        );
    }
    assert_eq!(handle_stats().matmul_failures, 0);
}

#[test]
fn both_caches_evict_the_oldest_size_at_their_limit() {
    let Some(_serial) = rocm_lock() else { return };
    let limits = cache_stats();
    assert!(limits.pipe_limit > 0 && limits.algo_limit >= limits.pipe_limit);
    // Sizes no other case uses, a few more than either cache holds.
    let count = limits.algo_limit as i32 + 64;
    let size = |i: i32| (1 + i % 128, 64 + i / 128, 2);
    for i in 0..count {
        check_product(size(i), true, false);
    }
    let full = cache_stats();
    assert_eq!(full.algo_entries, limits.algo_limit);
    assert_eq!(full.pipe_entries, limits.pipe_limit);
    assert!(full.algo_evictions - limits.algo_evictions >= 64);
    assert!(full.pipe_evictions - limits.pipe_evictions >= count as u64 - limits.pipe_limit);

    let newest = selections(|| check_product(size(count - 1), true, false));
    assert_eq!(newest, 0, "the newest size was evicted");
    let oldest = selections(|| check_product(size(0), true, false));
    assert_eq!(oldest, 1, "the oldest size was kept");
    // Out of the pipeline cache but still in the algorithm cache.
    let middle =
        selections(|| check_product(size(count - limits.pipe_limit as i32 - 8), true, false));
    assert_eq!(middle, 0, "a size within the algorithm limit was evicted");
    assert_eq!(cache_stats().algo_entries, limits.algo_limit);
    assert_eq!(cache_stats().pipe_entries, limits.pipe_limit);
    assert_eq!(handle_stats().matmul_failures, 0);
}
