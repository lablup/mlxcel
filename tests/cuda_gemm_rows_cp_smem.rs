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

//! 2 to 8 row bf16/f16 `matmul` against an `[N, K]` weight on CUDA (issue
//! #4036).
//!
//! The CUDA overlay runs these products on its tensor-core skinny GEMMs
//! (`gemms/gemv.cu`): `gemm_rows_cp`, a cp.async ring in dynamic shared
//! memory, when `K % 256 == 0` and `N % 32 == 0`, and `gemv_mma_rows` for
//! the other `N % 16 == 0`, `K % 32 == 0` shapes. The ring was sized at five
//! stages, 102400 bytes of dynamic shared memory plus 4096 static, which is
//! above the 101376-byte per-block opt-in limit of GB10 (sm_121) and the
//! other sm_86/sm_89/sm_120-class parts. Every such launch failed with
//! `invalid argument` and aborted the server (the Nemotron-H MTP drafter's
//! accept step forwards 2 to 4 tokens through dense bf16 projections).
//!
//! Each product here must evaluate and agree with the same product computed
//! one row at a time in float32. The shapes are chosen to reach both
//! kernels; on a device whose opt-in limit fits five stages the test still
//! checks the values.

#![cfg(feature = "cuda")]

use mlxcel_core::{
    MlxArray, UniquePtr, astype, contiguous, dtype, eval, matmul, random_seed, slice, transpose,
    try_eval, utils::array_to_vec_f32,
};

fn random(shape: &[i32], dt: i32) -> UniquePtr<MlxArray> {
    // SAFETY: a null key pointer selects MLX's global PRNG state.
    let normal = unsafe { mlxcel_core::random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    let x = astype(&normal, dt);
    eval(&x);
    x
}

/// `x [M, K] @ w [N, K]^T` through the overlay's multi-row path, checked
/// against a float32 product of the same (rounded) operands, row by row.
fn check(m: i32, k: i32, n: i32, dt: i32) {
    let x = random(&[m, k], dt);
    let w = random(&[n, k], dt);
    let y = matmul(&x, &transpose(&w));
    if let Err(e) = try_eval(&y) {
        panic!("dtype {dt}, M={m} K={k} N={n}: the multi-row product failed to run: {e}");
    }
    let got = array_to_vec_f32(&astype(&y, dtype::FLOAT32));
    assert_eq!(got.len(), (m * n) as usize);

    let w32 = transpose(&astype(&w, dtype::FLOAT32));
    for r in 0..m {
        let row = contiguous(&slice(&x, &[r, 0], &[r + 1, k]), false);
        let want = matmul(&astype(&row, dtype::FLOAT32), &w32);
        eval(&want);
        let want = array_to_vec_f32(&want);
        for (j, (&g, &e)) in got[(r * n) as usize..((r + 1) * n) as usize]
            .iter()
            .zip(&want)
            .enumerate()
        {
            // Inputs are N(0, 1) over K terms, so outputs are about sqrt(K);
            // a 16-bit output rounds at 2^-8 relative.
            let tol = 0.02 * (k as f32).sqrt() + e.abs() * 1e-2;
            assert!(
                (g - e).abs() <= tol,
                "dtype {dt}, M={m} K={k} N={n}: row {r} col {j} is {g}, float32 reference {e}"
            );
        }
    }
}

#[test]
fn multi_row_16bit_products_run_within_the_shared_memory_limit() {
    random_seed(4036);
    for dt in [dtype::BFLOAT16, dtype::FLOAT16] {
        for m in 2..=8 {
            // gemm_rows_cp: K % 256 == 0 and N % 32 == 0.
            check(m, 256, 32, dt);
            check(m, 4096, 1024, dt);
            // gemv_mma_rows: N % 32 != 0 or K % 256 != 0.
            check(m, 4096 + 32, 48, dt);
        }
    }
}
