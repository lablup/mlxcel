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

//! cuBLASLt row bucketing (`MLXCEL_CUBLAS_M_BUCKET`, Gemma 4 sm_100
//! optimization report Step 59): a bf16 GEMM with more rows than the bucket
//! runs with the algorithm cuBLASLt picked for its row count rounded up to
//! the bucket. Nothing is padded in memory, so a wrong layout in the bucketed
//! query or a stale algorithm would show up as wrong rows, most likely the
//! trailing ones past the last full tile. Each row count below is checked
//! against an f64 host reference built from the same bf16-rounded inputs,
//! both for a linear layer's `x @ w.T` and a plain `x @ w`.

use super::*;
use crate::mla::testkit::{Rng, to_vec_f32};

const K: usize = 384;
const N: usize = 320;

fn bf16_rounded(values: &[f32], shape: &[i32]) -> (UniquePtr<MlxArray>, Vec<f32>) {
    let arr = astype(&from_slice_f32(values, shape), crate::dtype::BFLOAT16);
    let rounded = to_vec_f32(&astype(&arr, crate::dtype::FLOAT32));
    (arr, rounded)
}

#[test]
fn bucketed_bf16_gemm_rows_match_the_f64_reference() {
    let mut rng = Rng::new(0x59);
    for m in [129usize, 200, 300, 513] {
        let (x, xr) = bf16_rounded(&rng.vec(m * K, 1.0), &[m as i32, K as i32]);
        // w is [N, K] like a linear weight; w_t is the same values as [K, N].
        let (w, wr) = bf16_rounded(&rng.vec(N * K, 1.0), &[N as i32, K as i32]);
        let w_t = ffi::contiguous(&transpose_axes(&w, &[1, 0]), false);
        for (label, out) in [
            ("x @ w.T", matmul(&x, &transpose_axes(&w, &[1, 0]))),
            ("x @ w", matmul(&x, &w_t)),
        ] {
            let got = to_vec_f32(&astype(&out, crate::dtype::FLOAT32));
            assert_eq!(got.len(), m * N, "{label}, M={m}: shape");
            let mut worst = 0.0f64;
            for i in 0..m {
                for j in 0..N {
                    let want: f64 = (0..K)
                        .map(|k| xr[i * K + k] as f64 * wr[j * K + k] as f64)
                        .sum();
                    let err = (got[i * N + j] as f64 - want).abs() / want.abs().max(1.0);
                    worst = worst.max(err);
                }
            }
            // bf16 output rounding is 2^-8 relative; accumulation is f32.
            assert!(worst < 8e-3, "{label}, M={m}: worst relative error {worst}");
        }
    }
}
