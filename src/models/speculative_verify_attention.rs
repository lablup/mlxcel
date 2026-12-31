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

//! Row-wise speculative verify attention, shared by the Gemma 4 MTP verify
//! and the Muse Glimmer DFlash verify (issue #4172).
//!
//! A verify block of `L` query rows and the `L` single-token decode steps it
//! stands for must produce byte-identical attention outputs, or the burst's
//! greedy text leaves classic decode's. MLX's fused attention picks its
//! kernel from the query block's shape: on Metal, `sdpa_vector` serves a
//! block only while query rows times the GQA factor stay at or below 32, and
//! the split kernel that takes over reduces in a different order. Running
//! each verify row as its own one-row attention over the exact keys its
//! decode step saw reproduces decode's kernel and reduction. Projections stay
//! batched; only the attention step goes row by row.

use mlxcel_core::{MlxArray, UniquePtr, utils::slice_axis};

/// Row-wise verify attention for the geometries where a batched M=K block
/// and classic M=1 decode select different kernels or reductions: Gemma 4
/// 31B and 12B (see `TextConfig::mtp_requires_linear_singleton`) and Muse
/// Glimmer, whose 16-way GQA leaves Metal's `sdpa_vector` from three query
/// rows on (issue #4172).
///
/// `window == 0` is a full-attention layer. A sliding layer whose cache holds
/// the MTP rotating buffer reports a `ring_cursor` and gets the physical ring
/// order classic decode reduces over. Without a cursor (no buffer) the keys
/// match classic order only until the ring wraps, so that case is taken only
/// while every key fits in the window; serving and the startup probe always
/// enable the buffer for these models, so it is a fallback, not the
/// serving path. `None` means the caller keeps its ordinary dispatch (a
/// single full-attention query is already the decode shape).
pub(crate) fn attend_verify_rows(
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    scale: f32,
    window: i32,
    ring_cursor: Option<i32>,
) -> Option<UniquePtr<MlxArray>> {
    let query_len = mlxcel_core::array_shape(queries)[2];
    if window > 0
        && let Some(cursor) = ring_cursor
    {
        return Some(attend_ring_rows(
            queries, keys, values, scale, window, cursor,
        ));
    }
    let key_len = mlxcel_core::array_shape(keys)[2];
    (query_len > 1 && (window == 0 || key_len <= window))
        .then(|| attend_query_rows(queries, keys, values, None, scale, window))
}

/// Preserve every structural mask constraint while matching the decode
/// matmul geometry. Future draft keys are physically excluded: masked zeros
/// alone still change a reduction's width and can change its last bit.
///
/// Used by: `attend_verify_rows`, Gemma 4 and Muse Glimmer CUDA decode layouts.
pub(crate) fn attend_query_rows(
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    mask: Option<&MlxArray>,
    scale: f32,
    window: i32,
) -> UniquePtr<MlxArray> {
    let query_len = mlxcel_core::array_shape(queries)[2];
    let key_len = mlxcel_core::array_shape(keys)[2];
    let mut output = Vec::with_capacity(query_len as usize);
    for position in 0..query_len {
        let end = key_len - query_len + position + 1;
        let query = slice_axis(queries, 2, position, position + 1);
        let key = slice_axis(keys, 2, 0, end);
        let value = slice_axis(values, 2, 0, end);
        let row_mask = mask.map(|mask| {
            let shape = mlxcel_core::array_shape(mask);
            let row = if shape[shape.len() - 2] == 1 {
                0
            } else {
                position
            };
            let mask = slice_axis(mask, -2, row, row + 1);
            slice_axis(&mask, -1, 0, end)
        });
        let row = if let Some(mask) = row_mask.as_ref() {
            mlxcel_core::layers::attention(&query, &key, &value, scale, mask.as_ref(), 0.0, window)
        } else {
            mlxcel_core::causal_attention(&query, &key, &value, scale, 0.0, window)
        };
        output.push(row);
    }
    let rows: Vec<&MlxArray> = output
        .iter()
        .map(|row| row.as_ref().expect("attention result is non-null"))
        .collect();
    mlxcel_core::concatenate_many(&rows, 2)
}

/// Buffered keys are chronological; classic decode reduces over the physical
/// ring. Recreate that exact order separately for each query, after physically
/// dropping keys outside its window (including later draft positions).
///
/// Used by: `attend_verify_rows`, Gemma 4 and Muse Glimmer CUDA decode layouts.
pub(crate) fn attend_ring_rows(
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    scale: f32,
    window: i32,
    cursor: i32,
) -> UniquePtr<MlxArray> {
    let query_len = mlxcel_core::array_shape(queries)[2];
    let key_len = mlxcel_core::array_shape(keys)[2];
    let mut output = Vec::with_capacity(query_len as usize);
    for position in 0..query_len {
        let end = key_len - query_len + position + 1;
        let start = (end - window).max(0);
        let query = slice_axis(queries, 2, position, position + 1);
        let reorder = |array: &MlxArray| {
            let visible = slice_axis(array, 2, start, end);
            let next = (cursor + position + 1).rem_euclid(window);
            if end - start == window && next > 0 {
                let tail = slice_axis(&visible, 2, window - next, window);
                let head = slice_axis(&visible, 2, 0, window - next);
                mlxcel_core::concatenate(&tail, &head, 2)
            } else {
                visible
            }
        };
        let key = reorder(keys);
        let value = reorder(values);
        // Every physical slot is visible to this M=1 query; a causal/window
        // mask here would interpret ring order as chronology.
        output.push(mlxcel_core::layers::attention(
            &query, &key, &value, scale, None, 0.0, 0,
        ));
    }
    let rows: Vec<&MlxArray> = output.iter().map(|row| row.as_ref().unwrap()).collect();
    mlxcel_core::concatenate_many(&rows, 2)
}
