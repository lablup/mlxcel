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

//! Dynamic slices (`DynamicSlice`, `DynamicSliceUpdate`) whose start offsets
//! are not stored in logical order (issue #4157).
//!
//! The ROCm `compute_dynamic_offset` kernel read `start[i]` as flat storage.
//! A start index broadcast from one element stores fewer elements than it
//! has, and a row of a transposed matrix stores them two apart, so the kernel
//! read the element stored next to the first offset instead of the second
//! offset. Each start below sits in a buffer whose other elements are valid
//! but wrong offsets, so the defect shows as a wrong block on every run. The
//! property is backend independent; the CPU and other GPU backends run it too.

use crate::ffi;
use crate::utils::array_to_vec_f32;

const ROWS: i32 = 8;
const COLS: i32 = 4;

/// `[8, 4]` float32 table whose element `(r, c)` holds `r * 10 + c`.
fn table() -> cxx::UniquePtr<ffi::MlxArray> {
    let data: Vec<f32> = (0..ROWS)
        .flat_map(|r| (0..COLS).map(move |c| (r * 10 + c) as f32))
        .collect();
    ffi::from_slice_f32(&data, &[ROWS, COLS])
}

/// `(row, col)` start offsets stored as one element broadcast to `[2]`; the
/// element stored after it is the valid but wrong column 0.
fn broadcast_start(offset: i32) -> cxx::UniquePtr<ffi::MlxArray> {
    let storage = ffi::from_slice_i32(&[offset, 0, 1], &[3]);
    let one = ffi::slice(&storage, &[0], &[1]);
    ffi::broadcast_to(&one, &[2])
}

/// `(row, col)` start offsets stored two apart: row 0 of the transpose of
/// `[[row, 0], [col, 1]]`, a `[2]` view with stride 2. The element stored
/// between them is the valid but wrong column 0.
fn strided_start(row: i32, col: i32) -> cxx::UniquePtr<ffi::MlxArray> {
    let storage = ffi::from_slice_i32(&[row, 0, col, 1], &[2, 2]);
    let t = ffi::transpose_axes(&storage, &[1, 0]);
    ffi::squeeze_axis(&ffi::slice(&t, &[0, 0], &[1, 2]), 0)
}

/// The `[2, 2]` block of [`table`] at `(row, col)`.
fn block(row: i32, col: i32) -> Vec<f32> {
    (row..row + 2)
        .flat_map(|r| (col..col + 2).map(move |c| (r * 10 + c) as f32))
        .collect()
}

fn sliced(start: &ffi::MlxArray) -> Vec<f32> {
    let src = table();
    let out = ffi::slice_dynamic(&src, start, &[0, 1], &[2, 2]).expect("valid dynamic slice");
    ffi::eval(&out);
    array_to_vec_f32(&out)
}

/// A zero `[8, 4]` array with the `[2, 2]` block at `(row, col)` set to -1.
fn updated(start: &ffi::MlxArray) -> Vec<f32> {
    let src = ffi::from_slice_f32(&[0.0; (ROWS * COLS) as usize], &[ROWS, COLS]);
    let upd = ffi::from_slice_f32(&[-1.0; 4], &[2, 2]);
    let out = ffi::slice_update_dynamic(&src, &upd, start, &[0, 1]).expect("valid dynamic update");
    ffi::eval(&out);
    array_to_vec_f32(&out)
}

fn with_block(row: i32, col: i32) -> Vec<f32> {
    let mut want = vec![0.0; (ROWS * COLS) as usize];
    for r in row..row + 2 {
        for c in col..col + 2 {
            want[(r * COLS + c) as usize] = -1.0;
        }
    }
    want
}

/// One stored offset broadcast to both axes: the block at `(2, 2)`, never
/// the `(2, 0)` block the stored neighbour names.
#[test]
fn a_broadcast_start_slices_at_its_one_offset_on_every_axis() {
    assert_eq!(sliced(&broadcast_start(2)), block(2, 2));
}

/// A strided start: the block at `(1, 2)`, not at the stored `(1, 0)`.
#[test]
fn a_strided_start_slices_at_its_logical_offsets() {
    assert_eq!(sliced(&strided_start(1, 2)), block(1, 2));
}

#[test]
fn a_broadcast_start_updates_at_its_one_offset_on_every_axis() {
    assert_eq!(updated(&broadcast_start(2)), with_block(2, 2));
}

#[test]
fn a_strided_start_updates_at_its_logical_offsets() {
    assert_eq!(updated(&strided_start(1, 2)), with_block(1, 2));
}

/// A dense start keeps its answer, and an out-of-range one is still clamped
/// by the binding to where the block fits.
#[test]
fn a_dense_start_slices_and_an_out_of_range_one_is_clamped() {
    assert_eq!(sliced(&ffi::from_slice_i32(&[3, 1], &[2])), block(3, 1));
    assert_eq!(sliced(&ffi::from_slice_i32(&[9, -4], &[2])), block(6, 0));
}

/// A 64-bit offset that only looks in range after an int32 cast (`2^32 + 1`
/// reads as 1) is still clamped by the binding, not passed to the kernel.
#[test]
fn a_wide_offset_is_clamped_in_64_bits() {
    let start = ffi::from_slice_i64(&[(1_i64 << 32) + 1, 1], &[2]);
    assert_eq!(sliced(&start), block(6, 1));
    assert_eq!(updated(&start), with_block(6, 1));
}

/// MLX's dynamic `slice` checks only the upper bound of each extent, and a
/// negative one would let the binding's clamp admit offsets past the axis,
/// so the binding rejects it.
#[test]
fn a_negative_slice_extent_is_an_error() {
    let start = ffi::from_slice_i32(&[0, 0], &[2]);
    assert!(ffi::slice_dynamic(&table(), &start, &[0, 1], &[-2, -2]).is_err());
}
