// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Axis-0 row gathers (`take(table, idx, 0)`, the embedding lookup) whose
//! index is not stored in logical row-major order (issue #4118).
//!
//! The ROCm row-gather fast path read `idx[row]` for every output row once
//! the index had MLX's `contiguous` flag. That flag also holds for a
//! broadcast view, which stores fewer elements than it has, and for a
//! column-major view, which stores them in another order. The Raon DFlash2
//! selector gathers its predecessor codebook with the bonus token broadcast
//! across the candidates, so the kernel read past the four-byte bonus buffer
//! into whatever the allocator kept next to it, and faulted when that was a
//! float. Each index below sits inside a larger buffer whose other elements
//! are valid but wrong rows, so a kernel that walks the storage instead of
//! the strides returns the wrong rows on every run instead of faulting
//! sometimes. The property is backend independent; the CPU and other GPU
//! backends run it too.

use crate::ffi;
use crate::utils::array_to_vec_f32;

/// `[rows, 4]` float32 table whose row `r` holds `r * 10 + column`.
fn table(rows: i32) -> cxx::UniquePtr<ffi::MlxArray> {
    let data: Vec<f32> = (0..rows)
        .flat_map(|r| (0..4).map(move |c| (r * 10 + c) as f32))
        .collect();
    ffi::from_slice_f32(&data, &[rows, 4])
}

/// The rows `take(table, idx, 0)` must produce for the logical index values.
fn expected(ids: &[i32]) -> Vec<f32> {
    ids.iter()
        .flat_map(|&r| (0..4).map(move |c| (r * 10 + c) as f32))
        .collect()
}

fn gathered(src: &ffi::MlxArray, idx: &ffi::MlxArray) -> Vec<f32> {
    let out = ffi::take(src, idx, 0);
    ffi::eval(&out);
    array_to_vec_f32(&out)
}

/// One stored element broadcast to three rows: only row 0 may come back,
/// never the rows 1 and 2 that follow it in the buffer.
#[test]
fn a_broadcast_index_gathers_its_one_row_for_every_output_row() {
    let src = table(8);
    let storage = ffi::from_slice_i32(&[0, 1, 2], &[3]);
    let one = ffi::slice(&storage, &[0], &[1]);
    let idx = ffi::broadcast_to(&one, &[3]);
    assert_eq!(gathered(&src, &idx), expected(&[0, 0, 0]));
}

/// The selector's predecessor gather: the `[1]` bonus token reshaped to
/// `[1, 1]`, broadcast across `k` candidates and copied (a copy of a
/// broadcast keeps the broadcast storage). Output `[1, k, 4]`.
#[test]
fn the_selector_bonus_broadcast_gathers_the_bonus_row() {
    let src = table(8);
    let storage = ffi::from_slice_i32(&[5, 6, 7, 1], &[4]);
    let bonus = ffi::slice(&storage, &[0], &[1]);
    let k = 3;
    let first = ffi::broadcast_to(&ffi::reshape(&bonus, &[1, 1]), &[1, k]);
    let pred_ids = ffi::copy(&first);
    assert_eq!(gathered(&src, &pred_ids), expected(&[5, 5, 5]));
}

/// A transposed index is contiguous in column-major order: the rows come
/// back in logical order, not storage order.
#[test]
fn a_column_major_index_gathers_in_logical_order() {
    let src = table(8);
    // Storage [[0, 1], [2, 3], [4, 5]] transposed is [[0, 2, 4], [1, 3, 5]].
    let storage = ffi::from_slice_i32(&[0, 1, 2, 3, 4, 5], &[3, 2]);
    let idx = ffi::transpose_axes(&storage, &[1, 0]);
    assert_eq!(gathered(&src, &idx), expected(&[0, 2, 4, 1, 3, 5]));
}

/// A dense index keeps the fast path's answer.
#[test]
fn a_row_contiguous_index_gathers_its_rows() {
    let src = table(8);
    let idx = ffi::from_slice_i32(&[7, 0, 3, -1], &[2, 2]);
    assert_eq!(gathered(&src, &idx), expected(&[7, 0, 3, 7]));
}

/// The sorted-rhs `gather_mm` segments (`M == 1`, `sorted_indices`) read one
/// expert id per batch row from the id buffer. A `[1]` id broadcast across
/// the batch stores one id, so reading `batch` of them took the wrong
/// experts from the rest of the buffer. Expert `e` is the constant `e + 1`,
/// so every output is `3 * rowsum(a)` only if each row used expert 2.
#[test]
fn a_broadcast_expert_id_selects_its_expert_for_every_sorted_row() {
    let (experts, batch, k, n) = (3usize, 4usize, 64usize, 16usize);
    let a_host: Vec<f32> = (0..batch * k).map(|i| ((i % 7) as f32) * 0.25).collect();
    let a = ffi::from_slice_f32(&a_host, &[batch as i32, 1, k as i32]);
    let b_host: Vec<f32> = (0..experts)
        .flat_map(|e| std::iter::repeat_n((e + 1) as f32, k * n))
        .collect();
    let b = ffi::from_slice_f32(&b_host, &[experts as i32, k as i32, n as i32]);
    // Other stored ids are valid experts, so the defect shows as wrong
    // values instead of an out-of-range fallback.
    let storage = ffi::from_slice_u32(&[2, 0, 1, 1], &[4]);
    let one = ffi::slice(&storage, &[0], &[1]);
    let ids = ffi::broadcast_to(&one, &[batch as i32]);
    // SAFETY: both pointers are null or borrow arrays that outlive the call.
    let out = unsafe {
        ffi::gather_mm(
            &a,
            &b,
            std::ptr::null(),
            ids.as_ref().unwrap() as *const ffi::MlxArray,
            true,
        )
    };
    ffi::eval(&out);
    let got = array_to_vec_f32(&out);
    assert_eq!(got.len(), batch * n);
    for row in 0..batch {
        let row_sum: f32 = a_host[row * k..(row + 1) * k].iter().sum();
        for (col, &v) in got[row * n..(row + 1) * n].iter().enumerate() {
            let want = 3.0 * row_sum;
            assert!(
                (v - want).abs() <= 1e-3 * want.abs().max(1.0),
                "row {row} col {col}: got {v}, want {want}"
            );
        }
    }
}

/// This fork sets `right_sorted_` whenever `sorted_indices` is passed, even
/// with an explicit `lhs_indices`, and the sorted-rhs segments took token `i`
/// from `a` row `i`. A permuted lhs must still pick `a[lhs[i]]`: row `i` is
/// `(rhs[i] + 1) * rowsum(a[lhs[i]])`.
#[test]
fn a_permuted_lhs_selects_its_rows_for_a_sorted_rhs() {
    let (experts, batch, k, n) = (3usize, 4usize, 64usize, 16usize);
    let a_host: Vec<f32> = (0..batch * k)
        .map(|i| ((i / k) as f32 + 1.0) * (((i % 7) as f32) * 0.25 + 0.5))
        .collect();
    let a = ffi::from_slice_f32(&a_host, &[batch as i32, 1, k as i32]);
    let b_host: Vec<f32> = (0..experts)
        .flat_map(|e| std::iter::repeat_n((e + 1) as f32, k * n))
        .collect();
    let b = ffi::from_slice_f32(&b_host, &[experts as i32, k as i32, n as i32]);
    let lhs_ids = [3u32, 1, 0, 2];
    let rhs_ids = [0u32, 0, 1, 2];
    let lhs = ffi::from_slice_u32(&lhs_ids, &[batch as i32]);
    let rhs = ffi::from_slice_u32(&rhs_ids, &[batch as i32]);
    // SAFETY: both pointers borrow arrays that outlive the call.
    let out = unsafe {
        ffi::gather_mm(
            &a,
            &b,
            lhs.as_ref().unwrap() as *const ffi::MlxArray,
            rhs.as_ref().unwrap() as *const ffi::MlxArray,
            true,
        )
    };
    ffi::eval(&out);
    let got = array_to_vec_f32(&out);
    assert_eq!(got.len(), batch * n);
    for row in 0..batch {
        let src = lhs_ids[row] as usize;
        let row_sum: f32 = a_host[src * k..(src + 1) * k].iter().sum();
        let want = (rhs_ids[row] + 1) as f32 * row_sum;
        for (col, &v) in got[row * n..(row + 1) * n].iter().enumerate() {
            assert!(
                (v - want).abs() <= 1e-3 * want.abs().max(1.0),
                "row {row} col {col}: got {v}, want {want}"
            );
        }
    }
}
