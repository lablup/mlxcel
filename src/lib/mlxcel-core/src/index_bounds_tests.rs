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

//! Out-of-range gather and scatter indices on ROCm (issue #4157).
//!
//! The ROCm gather kernels wrapped a negative index once and then read at it
//! unchecked, so an id outside the axis read arbitrary device memory (the
//! #4118 memory fault). They now clamp the index into the source axis (XLA
//! gather "clip"), and the scatter kernels drop a write whose index leaves
//! the output (XLA scatter "drop"). MLX leaves out-of-range indices
//! undefined and the CPU backend still reads past the array, so these tests
//! are ROCm only.
//!
//! The gather source is a view into the middle of a larger table, and the
//! scatter indices land inside the output buffer when unbounded, so an
//! unbounded kernel returns valid but wrong values on every run instead of
//! faulting sometimes.

use crate::ffi;
use crate::utils::array_to_vec_f32;

const COLS: i32 = 4;
/// The source is rows `FIRST..FIRST + ROWS` of a `[STORED, COLS]` table.
const STORED: i32 = 16;
const FIRST: i32 = 4;
const ROWS: i32 = 8;

/// `[8, 4]` view whose element `(r, c)` holds `(r + FIRST) * 10 + c`, with
/// four stored rows on each side of it.
fn source() -> cxx::UniquePtr<ffi::MlxArray> {
    let data: Vec<f32> = (0..STORED)
        .flat_map(|r| (0..COLS).map(move |c| (r * 10 + c) as f32))
        .collect();
    let table = ffi::from_slice_f32(&data, &[STORED, COLS]);
    ffi::slice(&table, &[FIRST, 0], &[FIRST + ROWS, COLS])
}

fn value(row: i32, col: i32) -> f32 {
    ((row + FIRST) * 10 + col) as f32
}

fn evaluated(out: &ffi::MlxArray) -> Vec<f32> {
    ffi::eval(out);
    array_to_vec_f32(out)
}

/// Axis-0 full-row take with a dense index: the row-gather fast path
/// (`gather_rows_kernel`). 9 clamps to row 7, and -10 wraps to -2 and clamps
/// to row 0.
#[test]
fn an_out_of_range_row_take_returns_the_clamped_rows() {
    let idx = ffi::from_slice_i32(&[9, -10, 3], &[3]);
    let got = evaluated(&ffi::take(&source(), &idx, 0));
    let want: Vec<f32> = [7, 0, 3]
        .iter()
        .flat_map(|&r| (0..COLS).map(move |c| value(r, c)))
        .collect();
    assert_eq!(got, want);
}

/// Axis-1 take: the general gather kernel (`gather_general_kernel`). 5
/// clamps to column 3, and -6 wraps to -2 and clamps to column 0.
#[test]
fn an_out_of_range_column_take_returns_the_clamped_columns() {
    let idx = ffi::from_slice_i32(&[5, -6, 1], &[3]);
    let got = evaluated(&ffi::take(&source(), &idx, 1));
    let want: Vec<f32> = (0..ROWS)
        .flat_map(|r| [3, 0, 1].into_iter().map(move |c| value(r, c)))
        .collect();
    assert_eq!(got, want);
}

/// `take_along_axis`: the axis gather kernel (`gather_axis_kernel`). Rows
/// alternate the ids 5 and -6, which clamp to columns 3 and 0.
#[test]
fn an_out_of_range_take_along_axis_returns_the_clamped_columns() {
    let ids: Vec<i32> = (0..ROWS).map(|r| if r % 2 == 0 { 5 } else { -6 }).collect();
    let idx = ffi::from_slice_i32(&ids, &[ROWS, 1]);
    let got = evaluated(&ffi::take_along_axis(&source(), &idx, 1));
    let want: Vec<f32> = (0..ROWS)
        .map(|r| value(r, if r % 2 == 0 { 3 } else { 0 }))
        .collect();
    assert_eq!(got, want);
}

/// A non-empty `take_along_axis` from a zero-length axis has no element to
/// clamp to, so it comes back zero-filled instead of read from nowhere.
#[test]
fn a_take_along_an_empty_axis_is_zero_filled() {
    let src = ffi::from_slice_f32(&[], &[2, 0]);
    let idx = ffi::from_slice_i32(&[0, 3], &[2, 1]);
    assert_eq!(
        evaluated(&ffi::take_along_axis(&src, &idx, 1)),
        vec![0.0, 0.0]
    );
}

fn zeros() -> cxx::UniquePtr<ffi::MlxArray> {
    ffi::from_slice_f32(&[0.0; (ROWS * COLS) as usize], &[ROWS, COLS])
}

fn at(row: i32, col: i32) -> usize {
    (row * COLS + col) as usize
}

/// `put_along_axis`: the axis scatter kernel (`scatter_axis_kernel`). Row 1
/// writes column 5 and row 2 column -6 (-2 after the wrap); unbounded, they
/// land on `(2, 1)` and `(1, 2)`. Both are dropped, and the in-range writes
/// (including -1, column 3) still land.
#[test]
fn an_out_of_range_put_along_axis_drops_the_write() {
    let ids = [1, 5, -6, -1, 0, 0, 0, 0];
    let idx = ffi::from_slice_i32(&ids, &[ROWS, 1]);
    let vals: Vec<f32> = (0..ROWS).map(|r| (100 + r) as f32).collect();
    let vals = ffi::from_slice_f32(&vals, &[ROWS, 1]);
    let got = evaluated(&ffi::put_along_axis(&zeros(), &idx, &vals, 1));
    let mut want = vec![0.0; (ROWS * COLS) as usize];
    want[at(0, 1)] = 100.0;
    want[at(3, 3)] = 103.0;
    for r in 4..ROWS {
        want[at(r, 0)] = (100 + r) as f32;
    }
    assert_eq!(got, want);
}

/// Axis-1 scatter: the general scatter kernel (`scatter_general_kernel`).
/// The column-5 slice over rows 0..3 would land on column 1 of rows 1..4;
/// it is dropped, and the column -1 (3) slice lands.
#[test]
fn an_out_of_range_scatter_drops_the_slice() {
    let idx = ffi::from_slice_i32(&[5, -1], &[2]);
    let upd = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3, 1]);
    let got = evaluated(&ffi::scatter(&zeros(), &idx, &upd, 1));
    let mut want = vec![0.0; (ROWS * COLS) as usize];
    for (r, v) in [4.0, 5.0, 6.0].into_iter().enumerate() {
        want[at(r as i32, 3)] = v;
    }
    assert_eq!(got, want);
}

/// A two-column slice starting at column 3 runs past the axis: the whole
/// slice is dropped, while the one starting at column 2 fits and lands.
#[test]
fn a_scatter_slice_that_runs_past_the_axis_is_dropped_whole() {
    let upd = ffi::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2]);
    let past = ffi::from_slice_i32(&[3], &[1]);
    let got = evaluated(&ffi::scatter(&zeros(), &past, &upd, 1));
    assert_eq!(got, vec![0.0; (ROWS * COLS) as usize]);

    let fits = ffi::from_slice_i32(&[2], &[1]);
    let got = evaluated(&ffi::scatter(&zeros(), &fits, &upd, 1));
    let mut want = vec![0.0; (ROWS * COLS) as usize];
    want[at(0, 2)] = 1.0;
    want[at(0, 3)] = 2.0;
    want[at(1, 2)] = 3.0;
    want[at(1, 3)] = 4.0;
    assert_eq!(got, want);
}
