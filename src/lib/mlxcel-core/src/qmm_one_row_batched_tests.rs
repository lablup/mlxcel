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

//! One-row affine `quantized_matmul` products over a batched weight on CUDA
//! (issue #4394).
//!
//! The in-place Q4 KV attention issues every query row as a one-row product
//! against its KV head's rows: `x = [B, 1, K]` against a 3D (or higher) weight.
//! Below eight batch entries `QuantizedMatmul::eval_gpu` (the overlay in
//! `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/quantized/quantized.cpp`)
//! ran `qmv`; from eight on, where `qmm_sm80` does not apply (f32 activations,
//! or N not a multiple of 128), it ran `qmm_naive`, which rounds differently.
//! Such products now stay on `qmv` at every batch size, so every entry must
//! equal the same entry computed alone, bit for bit. The first test fails on
//! the old dispatch (`MLXCEL_QMM_ONE_ROW_QMV=0`). A non-transposed product
//! (the attention's value product) is refused by `qmv` and runs `qmm_naive` at
//! every batch size, which the second test pins. Products over a 2D weight
//! keep the batch fold and its routing (`qmm_fold_batch_tests`). A dequantized
//! reference bounds every layout against a wrong answer that matches itself.
//!
//!   cargo test -p mlxcel-core --features cuda --lib qmm_one_row_batched_tests

use super::*;

const GROUP: i32 = 64;
const BITS: i32 = 4;
const K: i32 = 512;
const BATCHES: [i32; 8] = [1, 2, 4, 7, 8, 16, 32, 64];

fn randn_as(shape: &[i32], seed: u64, dt: i32) -> UniquePtr<MlxArray> {
    let key = random_key(seed);
    // SAFETY: `key` lives across the call.
    let x = unsafe { random_normal(shape, dtype::FLOAT32, key.as_ref().unwrap() as *const _) };
    astype(&x, dt)
}

/// A quantized weight stack `[E, rows, cols / 8]` over a float `[E, rows, cols]`.
struct Stack {
    w: UniquePtr<MlxArray>,
    scales: UniquePtr<MlxArray>,
    biases: UniquePtr<MlxArray>,
    dense: UniquePtr<MlxArray>,
}

fn stack(e: i32, rows: i32, cols: i32, dt: i32) -> Stack {
    let dense = multiply_scalar(&randn_as(&[e * rows, cols], 3, dt), 0.05);
    let q = quantize_weights(&dense, GROUP, BITS);
    let packed = cols * BITS / 32;
    let groups = cols / GROUP;
    Stack {
        w: reshape(&quantized_weights_w(&q), &[e, rows, packed]),
        scales: reshape(&quantized_weights_scales(&q), &[e, rows, groups]),
        biases: reshape(&quantized_weights_biases(&q), &[e, rows, groups]),
        dense: reshape(&dense, &[e, rows, cols]),
    }
}

/// Entries `b0..b1` of the stack.
fn entries(s: &Stack, b0: i32, b1: i32) -> Stack {
    let cut = |a: &MlxArray| {
        let sh = array_shape(a);
        slice(a, &[b0, 0, 0], &[b1, sh[1], sh[2]])
    };
    Stack {
        w: cut(&s.w),
        scales: cut(&s.scales),
        biases: cut(&s.biases),
        dense: cut(&s.dense),
    }
}

fn qmm(x: &MlxArray, s: &Stack, transpose: bool) -> UniquePtr<MlxArray> {
    // SAFETY: every pointer is owned by `s` for the whole call.
    unsafe {
        quantized_matmul(
            x,
            &s.w,
            &s.scales,
            s.biases.as_ref().unwrap() as *const _,
            transpose,
            GROUP,
            BITS,
            "affine",
        )
    }
}

fn reference(x: &MlxArray, s: &Stack, transpose: bool) -> UniquePtr<MlxArray> {
    // SAFETY: every pointer is owned by `s` for the whole call.
    let w = unsafe {
        dequantize(
            &s.w,
            &s.scales,
            s.biases.as_ref().unwrap() as *const _,
            GROUP,
            BITS,
            "affine",
        )
    };
    let w = astype(&w, dtype::FLOAT32);
    let w = if transpose {
        transpose_axes(&w, &[0, 2, 1])
    } else {
        w
    };
    matmul(&astype(x, dtype::FLOAT32), &w)
}

fn raw(a: &MlxArray) -> Vec<u8> {
    let a = contiguous(a, false);
    eval(&a);
    array_to_raw_bytes(&a)
}

/// `x = [b, 1, K]` against a `b`-entry stack: every entry equals itself
/// computed alone, and the whole product stays near the dequantized reference.
fn check(b: i32, n: i32, dt: i32, transpose: bool) {
    // Transposed: weight [b, n, K], out n. Not transposed: weight [b, K, n].
    let (rows, cols) = if transpose { (n, K) } else { (K, n) };
    let s = stack(b, rows, cols, dt);
    let x = randn_as(&[b, 1, K], 5, dt);
    let y = qmm(&x, &s, transpose);
    eval(&y);
    for i in 0..b {
        let xi = slice(&x, &[i, 0, 0], &[i + 1, 1, K]);
        let alone = qmm(&xi, &entries(&s, i, i + 1), transpose);
        let yi = slice(&y, &[i, 0, 0], &[i + 1, 1, n]);
        assert_eq!(
            raw(&yi),
            raw(&alone),
            "entry {i} of {b} differs from itself alone (dtype {dt}, N {n}, transpose {transpose})"
        );
    }
    let close = allclose(
        &astype(&y, dtype::FLOAT32),
        &reference(&x, &s, transpose),
        2e-2,
        2e-2,
    );
    eval(&close);
    assert!(
        item_bool(&close),
        "batch {b} strays from the dequantized reference (dtype {dt}, N {n}, transpose {transpose})"
    );
}

/// The score product's layout: f32 at any N, and bf16 at an N `qmm_sm80` does
/// not take, both left `qmv` for `qmm_naive` at eight entries before #4394.
#[test]
fn transposed_one_row_entries_match_themselves_alone_at_every_batch() {
    if !default_device_is_gpu() {
        eprintln!("skipping: no GPU default device");
        return;
    }
    for (dt, n) in [(dtype::FLOAT32, 256), (dtype::BFLOAT16, 320)] {
        for b in BATCHES {
            check(b, n, dt, true);
        }
    }
}

/// The value product's layout: `qmv` refuses a non-transposed product, so it
/// runs `qmm_naive` at every batch size and each entry keeps its bits.
#[test]
fn non_transposed_one_row_entries_match_themselves_alone_at_every_batch() {
    if !default_device_is_gpu() {
        eprintln!("skipping: no GPU default device");
        return;
    }
    for b in BATCHES {
        check(b, 256, dtype::FLOAT32, false);
    }
}

/// One weight broadcast over the batch (`[1, N, K]` against `[B, 1, K]`), as
/// the attention broadcasts a KV head's rows over its query rows.
#[test]
fn broadcast_weight_rows_match_the_single_row_product() {
    if !default_device_is_gpu() {
        eprintln!("skipping: no GPU default device");
        return;
    }
    let n = 256;
    let s = stack(1, n, K, dtype::FLOAT32);
    for b in BATCHES {
        let x = randn_as(&[b, 1, K], 7, dtype::FLOAT32);
        let y = qmm(&x, &s, true);
        eval(&y);
        for i in 0..b {
            let xi = slice(&x, &[i, 0, 0], &[i + 1, 1, K]);
            let yi = slice(&y, &[i, 0, 0], &[i + 1, 1, n]);
            assert_eq!(
                raw(&yi),
                raw(&qmm(&xi, &s, true)),
                "row {i} of {b} differs from the single-row product"
            );
        }
    }
}
