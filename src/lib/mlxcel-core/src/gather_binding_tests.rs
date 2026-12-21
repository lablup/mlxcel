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

//! `ffi::gather` reports MLX's op-layer validation as an `Err` (issue
//! #4184). The binding returned a bare `UniquePtr`, so cxx ran it as
//! `noexcept` and an invalid call terminated the process.

use crate::ffi;

fn call(axes: &[i32], slice_sizes: &[i32]) -> Result<(), cxx::Exception> {
    let src = ffi::from_slice_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]);
    let idx = ffi::from_slice_i32(&[1, 0], &[2]);
    let indices = [&*idx as *const ffi::MlxArray];
    // SAFETY: the one pointer comes from `idx`, which outlives the call.
    unsafe { ffi::gather(&src, &indices, axes, slice_sizes) }.map(|_| ())
}

#[test]
fn a_valid_gather_returns_ok() {
    assert!(call(&[0], &[1, 3]).is_ok());
}

#[test]
fn a_gather_with_more_axes_than_index_arrays_is_an_error() {
    assert!(call(&[0, 1], &[1, 3]).is_err());
}

#[test]
fn a_gather_with_an_axis_past_the_source_is_an_error() {
    assert!(call(&[2], &[1, 3]).is_err());
}

#[test]
fn a_gather_with_the_wrong_slice_rank_or_size_is_an_error() {
    assert!(call(&[0], &[1]).is_err());
    assert!(call(&[0], &[1, 4]).is_err());
}
