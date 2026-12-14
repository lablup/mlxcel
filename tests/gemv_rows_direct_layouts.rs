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

//! `gemv_rows` against the one-row product with sm_100's one-row-per-CTA
//! layout switched off (`MLXCEL_GEMV_ROW_CTA=0`). The one-row bf16/f16
//! product then takes `gemv_direct` at the thread counts `pick_threads`
//! chooses, or `gemv_direct32` (32-byte slices) when the weight is large and
//! `K` tiles into 128 threads of 4 to 8 slices. The default-environment
//! comparisons in `mlxcel-core`'s `gemv_rows_tests.rs` reach the row layout;
//! these reach the other two. The switch is read once per process, so this
//! is a binary of its own.

#![cfg(feature = "cuda")]

use mlxcel_core::{
    MlxArray, UniquePtr, array_shape, array_to_raw_bytes, astype, contiguous, dtype, eval,
    gemv_rows, random_seed, slice,
};

fn layouts_without_row_cta() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: set before any MLX work in this binary; the overlay reads
        // it once, at its first one-row product.
        unsafe { std::env::set_var("MLXCEL_GEMV_ROW_CTA", "0") };
    });
}

fn random(shape: &[i32], dt: i32) -> UniquePtr<MlxArray> {
    // SAFETY: a null key pointer selects MLX's global PRNG state.
    let normal = unsafe { mlxcel_core::random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    let x = astype(&normal, dt);
    eval(&x);
    x
}

fn one_row(row: &MlxArray, w: &MlxArray) -> Vec<u8> {
    // SAFETY: a null bias pointer is the documented "no bias" value.
    let y = unsafe { mlxcel_core::linear_forward(row, w, std::ptr::null()) };
    eval(&y);
    array_to_raw_bytes(&y)
}

fn differing_bytes(k: i32, n: i32, dt: i32, widths: &[i32]) -> usize {
    let w = random(&[n, k], dt);
    let mut differing = 0;
    for &rows in widths {
        let x = random(&[1, rows, k], dt);
        let block = gemv_rows::product(&x, &w).expect("the kernel takes this product");
        eval(&block);
        assert_eq!(array_shape(&block), vec![1, rows, n]);
        let block = array_to_raw_bytes(&block);
        let row_nbytes = block.len() / rows as usize;
        for j in 0..rows {
            let row = contiguous(&slice(&x, &[0, j, 0], &[1, j + 1, k]), false);
            eval(&row);
            let j = j as usize;
            differing += one_row(&row, &w)
                .iter()
                .zip(&block[j * row_nbytes..(j + 1) * row_nbytes])
                .filter(|(a, b)| a != b)
                .count();
        }
    }
    differing
}

#[test]
fn gemv_rows_matches_the_two_row_and_32_byte_direct_layouts() {
    layouts_without_row_cta();
    if !gemv_rows::available() {
        eprintln!("skipping: the gemv_rows kernel is not available on this device");
        return;
    }
    random_seed(3928);
    for dt in [dtype::BFLOAT16, dtype::FLOAT16] {
        for (k, n) in [
            // gemv_direct32: K = 128 * 16 * 4 and * 8, two rows per CTA.
            (8192, 4096),
            (16384, 2048),
            // gemv_direct at 256, 128 and 96 threads (two rows per CTA, then one).
            (4096, 4096),
            (2048, 300),
            (2304, 2304),
            (1536, 64),
        ] {
            assert_eq!(
                differing_bytes(k, n, dt, &[2, 3, 8, 16]),
                0,
                "dtype {dt}, {k} -> {n}: a block row differs from the one-row matmul"
            );
        }
    }
}
