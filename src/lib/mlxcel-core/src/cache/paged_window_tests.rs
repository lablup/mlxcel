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

//! Block accounting of window-bounded sliding layers (issue #3256). These
//! drive the block table through `append_tokens`, the settle and the trim
//! without pool tensors, so they pin the bookkeeping alone.

use super::super::{PagedBlockPool, PagedKvLayout, PagedLayerState, PagedSequenceState};
use super::REWIND_RESERVE_BLOCKS;

const BLOCK: usize = 16;
const WINDOW: usize = 32;

fn pool() -> PagedBlockPool {
    PagedBlockPool::new(PagedKvLayout::uniform(1, BLOCK, BLOCK).unwrap())
}

fn sliding_state() -> PagedSequenceState {
    PagedSequenceState {
        block_size: BLOCK,
        layers: vec![PagedLayerState::sliding(WINDOW)],
    }
}

/// One append the way `write_prefill` performs it: settle, then grow.
fn append(pool: &mut PagedBlockPool, state: &mut PagedSequenceState, n: usize) {
    pool.settle_window_before_append(&mut state.layers[0])
        .unwrap();
    pool.append_tokens(state, 0, n).unwrap();
}

#[test]
fn decode_keeps_the_live_table_within_the_window_bound() {
    let mut pool = pool();
    let mut state = sliding_state();
    append(&mut pool, &mut state, 100);
    let bound = WINDOW.div_ceil(BLOCK) + 1;
    for _ in 0..200 {
        append(&mut pool, &mut state, 1);
        let layer = &state.layers[0];
        assert_eq!(layer.visible_len(), WINDOW, "a decode step sees the window");
        assert!(
            layer.block_ids.len() <= bound,
            "{} live blocks exceed {bound}",
            layer.block_ids.len()
        );
        assert!(layer.retired.len() <= REWIND_RESERVE_BLOCKS);
        assert_eq!(layer.end_block(), layer.len.div_ceil(BLOCK));
    }
    // Only the live table and the reserve hold blocks.
    let held = state.layers[0].block_ids.len() + state.layers[0].retired.len();
    assert_eq!(pool.live_block_count(), held);
}

#[test]
fn prefill_chunk_sees_window_minus_one_earlier_keys() {
    let mut pool = pool();
    let mut state = sliding_state();
    append(&mut pool, &mut state, 70);
    append(&mut pool, &mut state, 20);
    let layer = &state.layers[0];
    assert_eq!(layer.logical_start, 70 - (WINDOW - 1));
    assert_eq!(layer.visible_len(), WINDOW - 1 + 20);
}

#[test]
fn retention_keeps_every_retired_block_pinned() {
    let mut pool = pool();
    pool.set_retain_retired(true);
    let mut state = sliding_state();
    for _ in 0..10 {
        append(&mut pool, &mut state, 16);
    }
    append(&mut pool, &mut state, 1);
    let layer = &state.layers[0];
    let abs: Vec<usize> = layer.retired.iter().map(|(abs, _)| *abs).collect();
    assert_eq!(abs, (0..layer.block_base).collect::<Vec<_>>());
    for &(_, id) in &layer.retired {
        assert_eq!(pool.refcount(id), 1);
    }
    pool.release_sequence(&mut state).unwrap();
    assert_eq!(pool.live_block_count(), 0);
}

#[test]
fn decode_rewind_brings_the_head_back_from_the_reserve() {
    let mut pool = pool();
    let mut state = sliding_state();
    append(&mut pool, &mut state, 63);
    // Step to 64 and 65; the settle before the second step retires block 1.
    append(&mut pool, &mut state, 1);
    append(&mut pool, &mut state, 1);
    assert_eq!(state.layers[0].block_base, 2);
    // Rewind both steps: the next step at length 63 needs position 32.
    assert_eq!(pool.trim_tokens(&mut state, 0, 2).unwrap(), 2);
    let layer = &state.layers[0];
    assert_eq!(layer.len, 63);
    assert!(layer.logical_start <= 63 - (WINDOW - 1));
    assert!(layer.block_base * BLOCK <= layer.logical_start);
    append(&mut pool, &mut state, 1);
    assert_eq!(state.layers[0].visible_len(), WINDOW);
}

#[test]
fn rewind_past_the_reserve_is_an_error() {
    let mut pool = pool();
    let mut state = sliding_state();
    append(&mut pool, &mut state, 160);
    append(&mut pool, &mut state, 1);
    assert!(pool.trim_tokens(&mut state, 0, 100).is_err());
}

#[test]
fn pad_trim_after_a_prefill_needs_no_retired_block() {
    let mut pool = pool();
    let mut state = sliding_state();
    append(&mut pool, &mut state, 50);
    append(&mut pool, &mut state, 64);
    let before = state.layers[0].clone();
    assert_eq!(pool.trim_tokens(&mut state, 0, 14).unwrap(), 14);
    let layer = &state.layers[0];
    assert_eq!(layer.len, 100);
    assert_eq!(layer.block_base, before.block_base);
    assert_eq!(layer.logical_start, before.logical_start);
}

#[test]
fn live_sliding_blocks_stay_bounded_across_32k_tokens() {
    // Mirrors Gemma 4 12B geometry: window 1024, block 32, 32,768-token prompt
    // across 2 sliding layers + 1 full layer (retention off -> live + reserve).
    let window = 1024usize;
    let block = 32usize;
    let total_tokens = 32_768usize;
    let bound = window.div_ceil(block) + 1;
    let layout = PagedKvLayout::uniform(3, block, 4096).unwrap();
    let mut pool = PagedBlockPool::new(layout.clone());
    let mut state = PagedSequenceState::new(&layout);
    state.layers[0].window = Some(window);
    state.layers[1].window = Some(window);
    // Layer 2 is full attention (`window == None`).

    let chunk = 512usize;
    let prefill_bound = (window + chunk).div_ceil(block) + 1;
    let mut consumed = 0usize;
    while consumed < total_tokens {
        let step = chunk.min(total_tokens - consumed);
        for layer_idx in 0..3 {
            pool.settle_window_before_append(&mut state.layers[layer_idx])
                .unwrap();
            pool.append_tokens(&mut state, layer_idx, step).unwrap();
        }
        consumed += step;

        for layer_idx in 0..2 {
            let live = state.layers[layer_idx].block_ids.len();
            assert!(
                live <= prefill_bound,
                "at {consumed} tokens, sliding layer {layer_idx} held {live} live blocks > {prefill_bound}"
            );
            assert!(
                state.layers[layer_idx].retired.len() <= REWIND_RESERVE_BLOCKS,
                "retention off: retired blocks must stay within rewind reserve"
            );
        }
        let full_blocks = consumed.div_ceil(block);
        assert_eq!(state.layers[2].block_ids.len(), full_blocks);

        // Verify from pool-wide `paged_stats` (`live_blocks`) that sliding
        // blocks stay bounded by a constant across the entire 32k prefill.
        let stats = pool.stats();
        let max_total = 2 * (prefill_bound + REWIND_RESERVE_BLOCKS) + full_blocks;
        assert!(
            stats.live_blocks <= max_total,
            "at {consumed} tokens, paged_stats.live_blocks={} exceeded {max_total}",
            stats.live_blocks
        );
    }

    // Decode steps past 32k: live sliding blocks settle to <= ceil(window / block) + 1.
    for _ in 0..64 {
        for layer_idx in 0..3 {
            pool.settle_window_before_append(&mut state.layers[layer_idx])
                .unwrap();
            pool.append_tokens(&mut state, layer_idx, 1).unwrap();
        }
        consumed += 1;
        for layer_idx in 0..2 {
            let live = state.layers[layer_idx].block_ids.len();
            assert!(
                live <= bound,
                "decode at {consumed} tokens: sliding layer {layer_idx} held {live} live blocks > {bound}"
            );
        }
        let full_blocks = consumed.div_ceil(block);
        let stats = pool.stats();
        let max_total = 2 * (bound + REWIND_RESERVE_BLOCKS) + full_blocks;
        assert!(
            stats.live_blocks <= max_total,
            "decode at {consumed} tokens: paged_stats.live_blocks={} exceeded {max_total}",
            stats.live_blocks
        );
    }
    pool.release_sequence(&mut state).unwrap();
    assert_eq!(pool.stats().live_blocks, 0);
}

#[test]
fn retired_cap_evicts_unanchored_blocks_before_anchored_ones() {
    let mut pool = pool();
    pool.set_retain_retired(true);
    pool.set_retired_cap_blocks(4);
    let mut state = sliding_state();
    // Anchor at token 32 (needs blocks 0..2 covering [0, 32)).
    state.layers[0].anchors = vec![32];

    for _ in 0..10 {
        append(&mut pool, &mut state, 16);
    }
    append(&mut pool, &mut state, 1);

    let retired_abs: Vec<usize> = state.layers[0].retired.iter().map(|(a, _)| *a).collect();
    assert!(
        retired_abs.len() <= 4,
        "retired list exceeded cap: {retired_abs:?}"
    );
    // Anchored blocks 0 and 1 must survive while unanchored middle blocks were evicted.
    assert!(
        retired_abs.contains(&0) && retired_abs.contains(&1),
        "anchored blocks 0 and 1 must be preserved over unanchored blocks: {retired_abs:?}"
    );
    pool.release_sequence(&mut state).unwrap();
    assert_eq!(pool.live_block_count(), 0);
}

#[test]
fn tail_window_boundary_block_is_protected_from_prune_and_eviction() {
    // Reproduce the exact geometry of Bug A: window=32, block=16, len=79
    // (79 % 16 = 15), floor_to_block(79) = 64 -> needs blocks [32, 64) = {2, 3}.
    // With logical_start = 48 (block_base = 3), block 2 ([32, 48)) is retired.
    let mut layer = PagedLayerState::sliding(32);
    layer.len = 79;
    layer.logical_start = 48;
    layer.block_base = 3;
    assert!(super::is_tail_window_block(&layer, 2, 16));
    assert!(super::is_tail_window_block(&layer, 3, 16));
    assert!(!super::is_tail_window_block(&layer, 1, 16));
    assert!(!super::is_tail_window_block(&layer, 0, 16));

    // Also verify the exact gemma-4-12b-it-4bit numbers:
    // len = 9471 (9471 % 32 = 31), window = 1024, block = 32,
    // floor_to_block(9471) = 9440, needs [8416, 9440) = blocks 263..295.
    let mut gemma4_layer = PagedLayerState::sliding(1024);
    gemma4_layer.len = 9471;
    gemma4_layer.logical_start = 8448;
    gemma4_layer.block_base = 264;
    assert!(super::is_tail_window_block(&gemma4_layer, 263, 32));
    assert!(!super::is_tail_window_block(&gemma4_layer, 262, 32));

    // Verify `prune_retired(..., 0)` keeps block 2 even with keep_unanchored=0.
    let mut pool = pool();
    pool.set_retain_retired(true);
    let mut state = sliding_state();
    // Prefill to 80 tokens (retires blocks 0, 1, 2; block_base = 3), then
    // simulate a 1-token rewind/state at len=79 with block 2 still retired.
    append(&mut pool, &mut state, 79);
    append(&mut pool, &mut state, 1);
    assert_eq!(state.layers[0].block_base, 3);
    // Simulate len=79 while block_base=3 (block 2 in retired).
    state.layers[0].len = 79;
    let released = pool.prune_retired(&mut state.layers[0], 0).unwrap();
    assert_eq!(released, 2, "only blocks 0 and 1 should be pruned");
    let remaining: Vec<usize> = state.layers[0].retired.iter().map(|(a, _)| *a).collect();
    assert_eq!(
        remaining,
        vec![2],
        "tail-window boundary block 2 must survive prune_retired(..., 0)"
    );
    pool.release_sequence(&mut state).unwrap();
    assert_eq!(pool.live_block_count(), 0);
}

#[test]
fn swa_full_advances_logical_start_without_retiring_blocks() {
    let mut pool = pool();
    pool.set_swa_full(true);
    let mut state = sliding_state();

    append(&mut pool, &mut state, 70);
    append(&mut pool, &mut state, 1);

    let layer = &state.layers[0];
    assert_eq!(layer.len, 71);
    assert_eq!(
        layer.logical_start,
        70 - (WINDOW - 1),
        "logical_start must still advance so attention stays windowed"
    );
    assert_eq!(
        layer.block_base, 0,
        "--swa-full must never retire head blocks"
    );
    assert!(
        layer.retired.is_empty(),
        "--swa-full must leave the retired list empty"
    );
    let expected_blocks = 71usize.div_ceil(BLOCK);
    assert_eq!(layer.block_ids.len(), expected_blocks);
    assert_eq!(pool.live_block_count(), expected_blocks);

    // Every block from 0..expected_blocks is still reachable in the live table.
    for abs in 0..expected_blocks {
        assert!(
            layer.block_at(abs).is_some(),
            "block {abs} must remain in the live block table"
        );
    }

    // Releasing the sequence frees every pinned block cleanly.
    pool.release_sequence(&mut state).unwrap();
    assert_eq!(pool.live_block_count(), 0);
}
