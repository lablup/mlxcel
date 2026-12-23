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

//! A CUDA causal prefill must give each row exactly what it gets alone,
//! whether it folds heads into one row, folds power-of-two pieces, or
//! keeps the wide single-KV fallback's matrix products separate. Where
//! nothing folds, the batch must still match its rows within bf16 rounding.

use crate::{causal_attention, concatenate_many, dtype, ffi};

fn rows_alone(
    q: &ffi::MlxArray,
    k: &ffi::MlxArray,
    v: &ffi::MlxArray,
    b: i32,
) -> cxx::UniquePtr<ffi::MlxArray> {
    let row = |a: &ffi::MlxArray, r: i32| {
        ffi::slice(a, &[r, 0, 0, 0], &[r + 1, i32::MAX, i32::MAX, i32::MAX])
    };
    let outs: Vec<_> = (0..b)
        .map(|r| causal_attention(&row(q, r), &row(k, r), &row(v, r), 0.0625, 0.0, 0))
        .collect();
    let refs: Vec<&ffi::MlxArray> = outs.iter().map(|o| o.as_ref().unwrap()).collect();
    concatenate_many(&refs, 0)
}

fn bits(a: &ffi::MlxArray) -> Vec<u8> {
    let f = ffi::astype(a, dtype::FLOAT32);
    ffi::eval(&f);
    ffi::array_to_raw_bytes(&f)
}

fn values(a: &ffi::MlxArray) -> Vec<f32> {
    bits(a)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn a_batched_causal_prefill_matches_each_row_alone() {
    let _device = crate::streams::lock_default_device();
    // The fold (and with it the bitwise guarantee) is CUDA only.
    let folds = crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::Cuda;
    for &(b, hq, hk, l, offset, d) in &[
        (3, 8, 2, 200, 0, 256),
        (4, 8, 1, 96, 32, 512),
        (2, 4, 4, 130, 0, 128),
        // Not powers of two: run as pieces of 4 + 2 + 1 and 4 + 1 rows.
        (7, 8, 2, 77, 0, 256),
        (5, 4, 1, 64, 16, 512),
    ] {
        let n = |h: i32, len: i32| {
            let a =
                unsafe { ffi::random_normal(&[b, h, len, d], dtype::FLOAT32, std::ptr::null()) };
            ffi::astype(&a, dtype::BFLOAT16)
        };
        let (q, k, v) = (n(hq, l), n(hk, l + offset), n(hk, l + offset));
        ffi::eval(&q);
        ffi::eval(&k);
        ffi::eval(&v);
        let batched = causal_attention(&q, &k, &v, 0.0625, 0.0, 0);
        assert_eq!(ffi::array_shape(&batched), vec![b, hq, l, d]);
        let alone = rows_alone(&q, &k, &v, b);
        let what = format!("B={b} Hq={hq} Hkv={hk} L={l} offset={offset} D={d}");
        if folds {
            assert!(
                bits(&batched) == bits(&alone),
                "{what}: the batched causal attention differs from its rows alone"
            );
        } else {
            // Without the fold the batch is one attention call over B rows.
            // ROCm's D=512 route is MLX's matmul fallback, where hipBLASLt
            // may pick a different algorithm for B rows than for one, so
            // only the values (not the bits) are row-invariant there.
            let (got, want) = (values(&batched), values(&alone));
            let worst = got
                .iter()
                .zip(&want)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst <= 1.0 / 64.0,
                "{what}: the batched causal attention is {worst} off its rows alone"
            );
        }
    }
}

fn check_wide_single_kv_prefill(ty: i32, rows: i32, keys: i32) {
    let _device = crate::streams::lock_default_device();
    if !crate::cuda_is_available() {
        return;
    }
    // A later prefill chunk on GB10 takes the wide FP32 fallback. A single
    // KV head lets the row-alone QK product flatten the query heads, whereas
    // a folded batch can select a different split-K reduction.
    let tensor = |shape: &[i32], seed| {
        let key = ffi::random_key(seed);
        // SAFETY: the explicit key outlives the call.
        let x = unsafe { ffi::random_normal(shape, dtype::FLOAT32, &*key) };
        ffi::astype(&x, ty)
    };
    let q = tensor(&[rows, 8, 96, 512], 13);
    let k = tensor(&[rows, 1, keys, 512], 77);
    let v = tensor(&[rows, 1, keys, 512], 491);
    let out = causal_attention(&q, &k, &v, 0.0625, 0.0, 0);
    assert_eq!(ffi::array_dtype(&out), ty);
    assert_eq!(ffi::array_shape(&out), vec![rows, 8, 96, 512]);
    assert!(
        bits(&out) == bits(&rows_alone(&q, &k, &v, rows)),
        "wide single-KV prefill differs from its rows alone (dtype {ty}, B={rows}, K={keys})"
    );
}

#[test]
fn wide_bf16_single_kv_prefill_matches_each_row_alone() {
    check_wide_single_kv_prefill(dtype::BFLOAT16, 4, 128);
}

#[test]
fn wide_f16_single_kv_prefill_matches_each_row_alone() {
    check_wide_single_kv_prefill(dtype::FLOAT16, 4, 128);
}

#[test]
fn wide_prefill_with_a_long_prefix_matches_each_row_alone() {
    // K exceeds the head dimension. Check nonzero scores and an uneven
    // batch so the four-row piece and the remaining row must agree on
    // the causal offset and output layout.
    check_wide_single_kv_prefill(dtype::BFLOAT16, 5, 513);
    check_wide_single_kv_prefill(dtype::FLOAT16, 5, 513);
}

#[test]
fn zero_query_wide_prefill_matches_each_row_alone() {
    let _device = crate::streams::lock_default_device();
    if !crate::cuda_is_available() {
        return;
    }
    // Zero scores remove any dependence on QK reduction order. The
    // probability/value product must also match the single-row GEMM.
    let q = ffi::zeros(&[4, 8, 96, 512], dtype::BFLOAT16);
    let k = ffi::zeros(&[4, 1, 512, 512], dtype::BFLOAT16);
    let key = ffi::random_key(491);
    // SAFETY: the key outlives the call.
    let values = unsafe { ffi::random_normal(&[4, 1, 512, 512], dtype::FLOAT32, &*key) };
    let v = ffi::astype(&values, dtype::BFLOAT16);
    let out = causal_attention(&q, &k, &v, 0.0625, 0.0, 0);
    assert_eq!(ffi::array_dtype(&out), dtype::BFLOAT16);
    assert_eq!(ffi::array_shape(&out), vec![4, 8, 96, 512]);
    assert!(
        bits(&out) == bits(&rows_alone(&q, &k, &v, 4)),
        "zero-query wide single-KV prefill differs from its rows alone"
    );
}
