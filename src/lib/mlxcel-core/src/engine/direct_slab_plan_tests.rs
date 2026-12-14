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

//! `direct_slab_plan`: the direct engine's slab sizes keep every layer of one
//! sequence in a single pool slab, which the fused paged decode kernels need.

use super::direct_slab_plan;
use crate::cache::{POOL_SLAB_BLOCKS, REWIND_RESERVE_BLOCKS};

const BLOCK: usize = 32;
const WINDOW: usize = 1024;

/// Gemma 4's pattern: five sliding layers, then a full-attention one.
fn gemma4_windows() -> Vec<Option<usize>> {
    (0..12)
        .map(|i| if i % 6 == 5 { None } else { Some(WINDOW) })
        .collect()
}

#[test]
fn a_run_that_fits_the_default_slab_keeps_it() {
    assert_eq!(
        direct_slab_plan(&gemma4_windows(), BLOCK, 512 + 128, 512),
        None
    );
}

/// Measured on a B200 with Gemma 4 31B: past 1024 tokens a full-attention
/// layer spanned two default slabs and decode fell from 138 to 50-60 tok/s.
#[test]
fn a_full_attention_layer_holds_the_whole_run() {
    let rows = 2048 + 128;
    let plan = direct_slab_plan(&gemma4_windows(), BLOCK, rows, 2048).expect("a plan");
    assert_eq!(plan[5], rows.div_ceil(BLOCK));
    assert!(plan[5] * BLOCK >= rows);
}

/// The sliding layer is written a whole prefill piece before its window is
/// trimmed: a 2048-token piece over a 1024 window took 64 blocks, two slabs
/// of the 35 a window-only plan gave, and decode stayed at 50 tok/s.
#[test]
fn a_sliding_layer_holds_its_window_plus_a_prefill_piece() {
    let rows = 2048 + 128;
    let plan = direct_slab_plan(&gemma4_windows(), BLOCK, rows, 2048).expect("a plan");
    assert!(plan[0] * BLOCK >= 2048, "the piece alone needs 64 blocks");
    assert_eq!(plan[0], rows.div_ceil(BLOCK) + 2 + REWIND_RESERVE_BLOCKS);
}

/// A long run with short pieces bounds the sliding slab by window + piece,
/// not by the run.
#[test]
fn a_sliding_slab_is_bounded_by_window_and_piece() {
    let rows = 32768 + 128;
    let piece = 2048;
    let plan = direct_slab_plan(&gemma4_windows(), BLOCK, rows, piece).expect("a plan");
    assert_eq!(
        plan[0],
        (WINDOW + piece).div_ceil(BLOCK) + 2 + REWIND_RESERVE_BLOCKS
    );
    assert_eq!(plan[5], rows.div_ceil(BLOCK));
}

#[test]
fn no_layer_drops_below_the_pool_default() {
    let plan = direct_slab_plan(&[Some(64), None], BLOCK, 4096, 64).expect("a plan");
    assert_eq!(plan[0], POOL_SLAB_BLOCKS);
}
