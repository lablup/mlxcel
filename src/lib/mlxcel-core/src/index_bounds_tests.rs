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

/// MLX rejects a non-empty `take_along_axis` from a zero-length axis when the
/// op is built (ml-explore/mlx#5088), and the bridge function is infallible, so
/// that case cannot be asserted here. A take with no indices stays valid and
/// returns an empty array.
#[test]
fn an_empty_take_along_an_empty_axis_is_empty() {
    let src = ffi::from_slice_f32(&[], &[2, 0]);
    let idx = ffi::from_slice_i32(&[], &[2, 0]);
    let got = ffi::take_along_axis(&src, &idx, 1);
    assert_eq!(ffi::array_shape(&got), vec![2, 0]);
    assert_eq!(evaluated(&got), Vec::<f32>::new());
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

/// Row-major value of each coordinate in a `[2; ndim]` source.
fn linear(coords: &[i32]) -> f32 {
    coords.iter().fold(0, |acc, &c| acc * 2 + c) as f32
}

/// Three coordinates in a `[2; ndim]` array, as one `[3]` index array per
/// axis: all ones, alternating `1, 0, 1, ...`, and only the last axis set.
/// Each has a one on an axis past the fourth, so a kernel that drops those
/// axes addresses a different element.
fn points(ndim: usize) -> Vec<Vec<i32>> {
    let all: Vec<i32> = vec![1; ndim];
    let alt: Vec<i32> = (0..ndim).map(|d| i32::from(d % 2 == 0)).collect();
    let last: Vec<i32> = (0..ndim).map(|d| i32::from(d + 1 == ndim)).collect();
    vec![all, alt, last]
}

fn index_arrays(points: &[Vec<i32>], ndim: usize) -> Vec<cxx::UniquePtr<ffi::MlxArray>> {
    (0..ndim)
        .map(|d| {
            let ids: Vec<i32> = points.iter().map(|p| p[d]).collect();
            ffi::from_slice_i32(&ids, &[ids.len() as i32])
        })
        .collect()
}

fn pointers(arrays: &[cxx::UniquePtr<ffi::MlxArray>]) -> Vec<*const ffi::MlxArray> {
    arrays
        .iter()
        .map(|a| &**a as *const ffi::MlxArray)
        .collect()
}

/// A gather with five to eight index arrays (one per axis of a `[2; n]`
/// source) returns the addressed elements. The dispatch sent five to seven
/// index arrays to the eight-index kernel and filled the missing index
/// pointers from past the end of the host vector.
#[test]
fn a_gather_with_five_to_eight_index_arrays_reads_every_axis() {
    for ndim in 5..=8usize {
        let n = 1usize << ndim;
        let data: Vec<f32> = (0..n).map(|v| v as f32).collect();
        let src = ffi::from_slice_f32(&data, &vec![2; ndim]);
        let pts = points(ndim);
        let idx = index_arrays(&pts, ndim);
        let axes: Vec<i32> = (0..ndim as i32).collect();
        let sizes = vec![1; ndim];
        // SAFETY: every pointer comes from `idx`, which outlives the call.
        let out = unsafe { ffi::gather(&src, &pointers(&idx), &axes, &sizes) }.expect("gather");
        let want: Vec<f32> = pts.iter().map(|p| linear(p)).collect();
        assert_eq!(evaluated(&out), want, "{ndim} index arrays");
    }
}

/// A scatter with five to eight index arrays writes each update at the
/// element all of its indices address. The dispatch sent five or more index
/// arrays to the four-index kernel, which dropped every axis past the fourth.
#[test]
fn a_scatter_with_five_to_eight_index_arrays_writes_every_axis() {
    for ndim in 5..=8usize {
        let n = 1usize << ndim;
        let dst = ffi::from_slice_f32(&vec![0.0; n], &vec![2; ndim]);
        let pts = points(ndim);
        let idx = index_arrays(&pts, ndim);
        let axes: Vec<i32> = (0..ndim as i32).collect();
        let mut upd_shape = vec![pts.len() as i32];
        upd_shape.extend(vec![1; ndim]);
        let upd = ffi::from_slice_f32(&[1.0, 2.0, 3.0], &upd_shape);
        // SAFETY: every pointer comes from `idx`, which outlives the call.
        let out = unsafe { ffi::scatter_indices(&dst, &pointers(&idx), &upd, &axes) }
            .expect("scatter_indices");
        let mut want = vec![0.0; n];
        for (p, v) in pts.iter().zip([1.0, 2.0, 3.0]) {
            want[linear(p) as usize] = v;
        }
        assert_eq!(evaluated(&out), want, "{ndim} index arrays");
    }
}

/// The kernels take at most eight index arrays; a nine-index gather or
/// scatter is an error at evaluation instead of a launch.
#[test]
fn a_gather_or_scatter_with_nine_index_arrays_is_an_error() {
    let ndim = 9usize;
    let n = 1usize << ndim;
    let data: Vec<f32> = (0..n).map(|v| v as f32).collect();
    let src = ffi::from_slice_f32(&data, &vec![2; ndim]);
    let pts = points(ndim);
    let idx = index_arrays(&pts, ndim);
    let axes: Vec<i32> = (0..ndim as i32).collect();
    // SAFETY: every pointer comes from `idx`, which outlives the call.
    let out = unsafe { ffi::gather(&src, &pointers(&idx), &axes, &vec![1; ndim]) }.expect("gather");
    assert!(ffi::try_eval(&out).is_err(), "nine-index gather");

    let mut upd_shape = vec![pts.len() as i32];
    upd_shape.extend(vec![1; ndim]);
    let upd = ffi::from_slice_f32(&[1.0, 2.0, 3.0], &upd_shape);
    // SAFETY: every pointer comes from `idx`, which outlives the call.
    let out = unsafe { ffi::scatter_indices(&src, &pointers(&idx), &upd, &axes) }
        .expect("scatter_indices");
    assert!(ffi::try_eval(&out).is_err(), "nine-index scatter");
}

/// Unsigned index dtypes. The kernels read uint32 ids through the int32
/// instantiation and uint64 ids through the int64 one, so without the
/// unsigned flag the top bit made a huge id negative (issue #4184).
#[derive(Clone, Copy, Debug)]
enum Unsigned {
    U32,
    U64,
}

const UNSIGNED: [Unsigned; 2] = [Unsigned::U32, Unsigned::U64];

/// Runs `case` for each unsigned dtype and fails after all of them, naming
/// every dtype whose result differs from the expected one.
fn for_each_unsigned(case: impl Fn(Unsigned) -> (Vec<f32>, Vec<f32>)) {
    let wrong: Vec<String> = UNSIGNED
        .into_iter()
        .filter_map(|dt| {
            let (got, want) = case(dt);
            (got != want).then(|| format!("{dt:?}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The largest id of the dtype (`-1` once read as signed, so it wrapped to
/// the last row and a scatter wrote there).
const MAX: u64 = u64::MAX;
/// The top bit alone (the most negative signed value, so it stayed negative
/// after the wrap and a gather clamped it to row 0).
const TOP: u64 = 1 << 63;

impl Unsigned {
    /// `ids` as an index array of this dtype; `MAX` and `TOP` map to the
    /// dtype's own largest id and top bit.
    fn array(self, ids: &[u64], shape: &[i32]) -> cxx::UniquePtr<ffi::MlxArray> {
        match self {
            Unsigned::U32 => {
                let ids: Vec<u32> = ids
                    .iter()
                    .map(|&v| match v {
                        MAX => u32::MAX,
                        TOP => 1 << 31,
                        v => u32::try_from(v).expect("small id"),
                    })
                    .collect();
                ffi::from_slice_u32(&ids, shape)
            }
            Unsigned::U64 => {
                let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_ne_bytes()).collect();
                let arr = ffi::from_bytes(&bytes, shape, crate::dtype::UINT64);
                // `from_bytes` borrows `bytes` until evaluation.
                ffi::eval(&arr);
                arr
            }
        }
    }
}

/// Row-gather fast path: both huge ids clamp to the last row, not row 0.
#[test]
fn a_huge_unsigned_row_take_returns_the_last_row() {
    for_each_unsigned(|dt| {
        let idx = dt.array(&[MAX, TOP, 3], &[3]);
        let got = evaluated(&ffi::take(&source(), &idx, 0));
        let want: Vec<f32> = [7, 7, 3]
            .iter()
            .flat_map(|&r| (0..COLS).map(move |c| value(r, c)))
            .collect();
        (got, want)
    });
}

/// General gather kernel: both huge ids clamp to the last column.
#[test]
fn a_huge_unsigned_column_take_returns_the_last_column() {
    for_each_unsigned(|dt| {
        let idx = dt.array(&[MAX, TOP, 1], &[3]);
        let got = evaluated(&ffi::take(&source(), &idx, 1));
        let want: Vec<f32> = (0..ROWS)
            .flat_map(|r| [3, 3, 1].into_iter().map(move |c| value(r, c)))
            .collect();
        (got, want)
    });
}

/// Axis gather kernel: both huge ids clamp to the last column.
#[test]
fn a_huge_unsigned_take_along_axis_returns_the_last_column() {
    for_each_unsigned(|dt| {
        let ids: Vec<u64> = (0..ROWS)
            .map(|r| if r % 2 == 0 { MAX } else { TOP })
            .collect();
        let idx = dt.array(&ids, &[ROWS, 1]);
        let got = evaluated(&ffi::take_along_axis(&source(), &idx, 1));
        let want: Vec<f32> = (0..ROWS).map(|r| value(r, COLS - 1)).collect();
        (got, want)
    });
}

/// Axis scatter kernel: rows 1 and 2 carry huge ids and are dropped (the
/// largest id used to land on the last column).
#[test]
fn a_huge_unsigned_put_along_axis_drops_the_write() {
    for_each_unsigned(|dt| {
        let idx = dt.array(&[1, MAX, TOP, 3, 0, 0, 0, 0], &[ROWS, 1]);
        let vals: Vec<f32> = (0..ROWS).map(|r| (100 + r) as f32).collect();
        let vals = ffi::from_slice_f32(&vals, &[ROWS, 1]);
        let got = evaluated(&ffi::put_along_axis(&zeros(), &idx, &vals, 1));
        let mut want = vec![0.0; (ROWS * COLS) as usize];
        want[at(0, 1)] = 100.0;
        want[at(3, 3)] = 103.0;
        for r in 4..ROWS {
            want[at(r, 0)] = (100 + r) as f32;
        }
        (got, want)
    });
}

/// General scatter kernel: the slices at the two huge ids are dropped (the
/// largest id used to land on the last column), and the one at column 2
/// lands.
#[test]
fn a_huge_unsigned_scatter_drops_the_slice() {
    for_each_unsigned(|dt| {
        let idx = dt.array(&[MAX, TOP, 2], &[3]);
        let upd: Vec<f32> = (1..=9).map(|v| v as f32).collect();
        let upd = ffi::from_slice_f32(&upd, &[3, 3, 1]);
        let got = evaluated(&ffi::scatter(&zeros(), &idx, &upd, 1));
        let mut want = vec![0.0; (ROWS * COLS) as usize];
        for (r, v) in [7.0, 8.0, 9.0].into_iter().enumerate() {
            want[at(r as i32, 2)] = v;
        }
        (got, want)
    });
}
