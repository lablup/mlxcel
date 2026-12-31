// Copyright 2025-2026 Lablup Inc. and Contributors
// SPDX-License-Identifier: Apache-2.0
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

//! The chunk-sized Gemma 4 vision sliding mask must equal the dense mask it
//! replaces (issue #4472). The dense reference is the exact chain the forward
//! takes today: build `create_causal_mask_with_window_full`, overlay the block
//! ids with `where(same_block, 0, base)`, then slice the chunk rows out.

use super::{create_causal_mask_with_window_full, sliding_window_vision_mask_chunk};
use crate::from_slice_i32;
use crate::utils::array_to_vec_f32;

/// Dense mask: `overlay_block_bidirectional_windowed(base, block_ids, window)`.
fn dense_overlaid(total_q: i32, key_len: i32, window: i32, block_ids: &[i32]) -> Vec<f32> {
    let kept_prior = key_len - total_q;
    let base =
        create_causal_mask_with_window_full(total_q, kept_prior, (window > 0).then_some(window));
    let ids = from_slice_i32(block_ids, &[block_ids.len() as i32]);

    let q_ids = crate::reshape(&ids, &[total_q, 1]);
    let id_len = block_ids.len() as i32;
    let k_ids = if key_len == id_len {
        crate::reshape(&ids, &[1, key_len])
    } else if key_len < id_len {
        let tail = crate::slice(&ids, &[id_len - key_len], &[id_len]);
        crate::reshape(&tail, &[1, key_len])
    } else {
        let padded = crate::pad(&ids, &[key_len - id_len, 0], -1.0);
        crate::reshape(&padded, &[1, key_len])
    };
    let zero = from_slice_i32(&[0], &[1]);
    let q_non_neg = crate::greater_equal(&q_ids, &zero);
    let mut same_block = crate::logical_and(&q_non_neg, &crate::equal(&q_ids, &k_ids));
    if window > 0 {
        let q_floor = crate::reshape(
            &crate::arange_i32(kept_prior - window, kept_prior + total_q - window, 1),
            &[total_q, 1],
        );
        let k_pos = crate::reshape(&crate::arange_i32(0, key_len, 1), &[1, key_len]);
        same_block = crate::logical_and(&same_block, &crate::greater(&k_pos, &q_floor));
    }
    let zero_f32 = crate::from_slice_f32(&[0.0], &[1]);
    let dense = crate::where_cond(&same_block, &zero_f32, base.as_ref().unwrap());
    crate::eval(&dense);
    array_to_vec_f32(&dense)
}

/// Slice rows `[start, stop)` out of a dense `[total_q, key_len]` row-major mask.
fn slice_dense_rows(dense: &[f32], key_len: i32, start: i32, stop: i32) -> Vec<f32> {
    let k = key_len as usize;
    dense[start as usize * k..stop as usize * k].to_vec()
}

fn chunk_mask(
    size: i32,
    key_len: i32,
    query_start: i32,
    total_q: i32,
    window: i32,
    block_ids: &[i32],
) -> Vec<f32> {
    let ids = from_slice_i32(block_ids, &[block_ids.len() as i32]);
    let mask = sliding_window_vision_mask_chunk(
        size,
        key_len,
        query_start,
        total_q,
        window,
        ids.as_ref().unwrap(),
    );
    array_to_vec_f32(&mask)
}

#[test]
fn chunk_matches_dense_at_chunk_boundary() {
    // 12 positions split into 4-row chunks: every boundary is inside the
    // windowed band, and block 1 spans positions 5..8.
    let block_ids = [-1i32, 0, 0, 0, -1, 1, 1, 1, -1, -1, 2, 2];
    let total_q = block_ids.len() as i32;
    let window = 6;
    let dense = dense_overlaid(total_q, total_q, window, &block_ids);
    for (start, size) in [(0, 4), (4, 4), (8, 4)] {
        assert_eq!(
            chunk_mask(size, total_q, start, total_q, window, &block_ids),
            slice_dense_rows(&dense, total_q, start, start + size),
            "chunk [{start}, {}) drifted from the dense mask",
            start + size
        );
    }
}

#[test]
fn chunk_matches_dense_at_image_block_boundary() {
    // Block 0 straddles the 4-row chunk boundary at positions 3..5: the first
    // chunk must open the same-block key ahead of the query (position 4).
    let block_ids = [-1i32, -1, -1, 0, 0, -1, -1, -1];
    let total_q = block_ids.len() as i32;
    let window = 8;
    let dense = dense_overlaid(total_q, total_q, window, &block_ids);
    for (start, size) in [(0, 4), (4, 4)] {
        assert_eq!(
            chunk_mask(size, total_q, start, total_q, window, &block_ids),
            slice_dense_rows(&dense, total_q, start, start + size),
            "image-block boundary chunk [{start}, {}) drifted",
            start + size
        );
    }
    // And the pair really is open in the chunk that owns the lead-in row.
    let first = chunk_mask(4, total_q, 0, total_q, window, &block_ids);
    let row = (3 * total_q) as usize;
    assert_eq!(first[row + 4], 0.0, "block lead-in opens the next position");
}

#[test]
fn chunk_matches_dense_with_cached_prefix() {
    // `key_len > total_q`: the leading `key_len - total_q` columns are a cached
    // prefix whose block ids are -1, so they never open through the overlay.
    let block_ids = [0i32, 0, -1, -1];
    let total_q = block_ids.len() as i32;
    let key_len = 7;
    let window = 5;
    let dense = dense_overlaid(total_q, key_len, window, &block_ids);
    for (start, size) in [(0, 2), (2, 2)] {
        assert_eq!(
            chunk_mask(size, key_len, start, total_q, window, &block_ids),
            slice_dense_rows(&dense, key_len, start, start + size),
            "cached-prefix chunk [{start}, {}) drifted",
            start + size
        );
    }
}

#[test]
fn chunk_matches_dense_without_window() {
    // `window = 0` leaves the band off and the overlay unbounded, matching
    // `overlay_block_bidirectional`'s non-windowed path.
    let block_ids = [-1i32, 0, 0, -1, 0, 0];
    let total_q = block_ids.len() as i32;
    let dense = dense_overlaid(total_q, total_q, 0, &block_ids);
    for (start, size) in [(0, 3), (3, 3)] {
        assert_eq!(
            chunk_mask(size, total_q, start, total_q, 0, &block_ids),
            slice_dense_rows(&dense, total_q, start, start + size),
            "unwindowed chunk [{start}, {}) drifted",
            start + size
        );
    }
}
