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

//! Byte budget of planned slabs (issue #4314). Layer 0 is a wide full layer,
//! layer 1 a narrow sliding one, as in Gemma 4.

use cxx::UniquePtr;

use super::super::{PagedBlockPool, PagedKvLayout, PagedLayerState, PagedSequenceState};
use super::{PagedBlockNeed, PagedSlabBudget};
use crate::ffi::{self, MlxArray};

const BLOCK: usize = 4;
const WINDOW: usize = 8;
const FULL: usize = 0;
const SLIDING: usize = 1;
/// Head dims of the two layers; one head, FP32.
const DIMS: [i32; 2] = [8, 2];
const ROW_BYTES: [u64; 2] = [
    (BLOCK * DIMS[0] as usize * 4 * 2) as u64,
    (BLOCK * DIMS[1] as usize * 4 * 2) as u64,
];

fn pool(slabs: [usize; 2], max_bytes: u64) -> PagedBlockPool {
    let mut pool = PagedBlockPool::new(PagedKvLayout::uniform(2, BLOCK, BLOCK).unwrap());
    pool.set_layer_slab_blocks(&slabs).unwrap();
    pool.set_block_budget(Some(10_000));
    pool.set_slab_budget(Some(PagedSlabBudget {
        layer_block_bytes: ROW_BYTES.to_vec(),
        max_bytes,
    }))
    .unwrap();
    pool
}

fn planned_bytes(slabs: [usize; 2]) -> u64 {
    slabs[0] as u64 * ROW_BYTES[0] + slabs[1] as u64 * ROW_BYTES[1]
}

fn state() -> PagedSequenceState {
    PagedSequenceState {
        block_size: BLOCK,
        layers: vec![PagedLayerState::default(), PagedLayerState::sliding(WINDOW)],
    }
}

fn tokens(layer: usize, n: usize) -> UniquePtr<MlxArray> {
    let dim = DIMS[layer];
    ffi::zeros(&[1, 1, n as i32, dim], crate::dtype::FLOAT32)
}

fn write_layer(
    pool: &mut PagedBlockPool,
    state: &mut PagedSequenceState,
    layer: usize,
    n: usize,
) -> Result<(), String> {
    pool.write_prefill(state, layer, &tokens(layer, n), &tokens(layer, n))
}

fn write(
    pool: &mut PagedBlockPool,
    state: &mut PagedSequenceState,
    n: usize,
) -> Result<(), String> {
    write_layer(pool, state, FULL, n)?;
    write_layer(pool, state, SLIDING, n)
}

/// A wide layer's extra slab passes a budget its row count would not.
#[test]
fn a_wide_slab_is_charged_its_bytes_not_its_rows() {
    let slabs = [4, 16];
    // Room for one more narrow slab. In rows that is more than a wide one.
    let budget = planned_bytes(slabs) + 16 * ROW_BYTES[SLIDING] - 1;
    let mut pool = pool(slabs, budget);
    let mut seq = state();
    let need = pool.need_to_append(&seq, 5 * BLOCK);
    assert!(pool.slab_rows_fit(&pool.need_to_append(&seq, 4 * BLOCK)));
    assert!(!pool.slab_rows_fit(&need));
    let err = write(&mut pool, &mut seq, 5 * BLOCK).unwrap_err();
    assert!(err.contains("block budget exhausted"), "{err}");
    assert!(pool.pool_tensor_bytes() as u64 <= budget);
}

/// The planned slab of a layer no write has reached yet is part of the total.
#[test]
fn an_unwritten_layer_still_holds_its_planned_slab() {
    let slabs = [2, 64];
    let budget = planned_bytes(slabs);
    let mut pool = pool(slabs, budget);
    let mut seq = state();
    write_layer(&mut pool, &mut seq, FULL, 2 * BLOCK).unwrap();
    let err = write_layer(&mut pool, &mut seq, FULL, BLOCK).unwrap_err();
    assert!(err.contains("block budget exhausted"), "{err}");
    write_layer(&mut pool, &mut seq, SLIDING, BLOCK).unwrap();
    assert_eq!(pool.pool_tensor_bytes() as u64, budget);
}

/// A first write larger than the planned slab is held to the budget too, and
/// allocates nothing when refused.
#[test]
fn a_first_write_larger_than_its_slab_is_checked() {
    let slabs = [2, 4];
    let mut tight = pool(slabs, planned_bytes(slabs));
    let mut seq = state();
    let err = write_layer(&mut tight, &mut seq, FULL, 3 * BLOCK).unwrap_err();
    assert!(err.contains("block budget exhausted"), "{err}");
    assert_eq!(tight.pool_tensor_bytes(), 0);
    // Releasing the refused sequence recovers its blocks.
    tight.release_sequence(&mut seq).unwrap();
    assert_eq!(tight.live_block_count(), 0);
    write(&mut tight, &mut seq, 2 * BLOCK).unwrap();

    let mut roomy = pool(slabs, planned_bytes(slabs) + 2 * ROW_BYTES[FULL]);
    let mut seq = state();
    write_layer(&mut roomy, &mut seq, FULL, 3 * BLOCK).unwrap();
    let stats = roomy.stats();
    assert_eq!(stats.appended_slabs, 1);
    assert_eq!(stats.appended_slab_bytes as u64, 2 * ROW_BYTES[FULL]);
    assert_eq!(stats.bytes_reserved as u64, 4 * ROW_BYTES[FULL]);
}

/// A plan the slab floor pushed past the budget still serves from its slabs.
#[test]
fn planned_slabs_are_allowed_above_the_budget() {
    let mut pool = pool([4, 4], 1);
    let mut seq = state();
    assert!(pool.slab_rows_fit(&pool.need_to_append(&seq, 4 * BLOCK)));
    write(&mut pool, &mut seq, 4 * BLOCK).unwrap();
    assert!(!pool.slab_rows_fit(&pool.need_to_append(&seq, 1)));
}

/// Unplanned and unbudgeted pools report no per-layer rows, so the block
/// count stays their only limit.
#[test]
fn pools_without_a_slab_budget_have_no_row_limit() {
    let mut unplanned = PagedBlockPool::new(PagedKvLayout::uniform(2, BLOCK, BLOCK).unwrap());
    unplanned.set_slab_blocks(2).unwrap();
    unplanned.set_block_budget(Some(64));
    let mut unbudgeted = PagedBlockPool::new(PagedKvLayout::uniform(2, BLOCK, BLOCK).unwrap());
    unbudgeted.set_layer_slab_blocks(&[2, 4]).unwrap();
    for mut pool in [unplanned, unbudgeted] {
        let mut seq = state();
        let need = pool.need_to_append(&seq, 10 * BLOCK);
        assert_eq!(need, PagedBlockNeed::from(20));
        assert!(pool.slab_rows_fit(&need) && pool.slab_rows_can_ever_fit(&need));
        write(&mut pool, &mut seq, 10 * BLOCK).unwrap();
        assert!(pool.slab_count(FULL) > 1);
    }
}

/// The demand of a sliding layer over a whole prompt is its window and one
/// piece, and a pool that can never hold a prompt says so.
#[test]
fn a_long_prompt_charges_a_sliding_layer_its_window() {
    let slabs = [32, 8];
    let pool = pool(slabs, planned_bytes(slabs));
    let seq = state();
    let need = pool.need_to_reach(&seq, 32 * BLOCK, 2 * BLOCK);
    assert_eq!(need.blocks, 64);
    assert_eq!(need.rows(FULL), 32);
    assert_eq!(need.rows(SLIDING), WINDOW / BLOCK + 2 + 3);
    assert!(pool.slab_rows_can_ever_fit(&need));
    // In one forward the sliding layer holds the whole prompt.
    let whole = pool.need_to_reach(&seq, 32 * BLOCK, usize::MAX);
    assert_eq!(whole.rows(SLIDING), 32);
    assert!(!pool.slab_rows_can_ever_fit(&whole));
    let long = pool.need_to_reach(&seq, 33 * BLOCK, 2 * BLOCK);
    assert!(!pool.slab_rows_can_ever_fit(&long));
}

/// Dropping the window history frees rows and leaves the next append where a
/// pool without retention would be.
#[test]
fn releasing_the_window_history_frees_its_rows() {
    let slabs = [64, 64];
    let mut kept = pool(slabs, planned_bytes(slabs));
    kept.set_retain_retired(true);
    let mut seq = state();
    for _ in 0..10 {
        write(&mut kept, &mut seq, BLOCK).unwrap();
    }
    assert_eq!(seq.layers[SLIDING].retired.len() + 3, 10);
    assert!(kept.release_window_history(&mut seq).unwrap() > 0);
    let layer = &seq.layers[SLIDING];
    assert_eq!(layer.retired.len(), 1);
    assert_eq!(layer.logical_start, layer.len - (WINDOW - 1));
    assert_eq!(kept.release_window_history(&mut seq).unwrap(), 0);
    write(&mut kept, &mut seq, 1).unwrap();
    assert_eq!(seq.layers[SLIDING].visible_len(), WINDOW);
}

/// The contract the scheduler relies on: a write whose need fits is never
/// refused, whatever the pool went through before, and the slabs stay within
/// their budget. Pieces of random size on four sequences, with prefixes
/// shared mid-block so that writes fork a tail.
#[test]
fn a_write_whose_need_fits_is_never_refused() {
    for (seed, retain, slack) in [
        (1u64, false, 0u64),
        (2, true, 0),
        (3, false, 9),
        (4, true, 9),
    ] {
        let slabs = [12, 10];
        let budget = planned_bytes(slabs) + slack * 12 * ROW_BYTES[SLIDING];
        let mut pool = pool(slabs, budget);
        pool.set_retain_retired(retain);
        let mut rng = seed;
        let mut next = |n: usize| {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (rng >> 33) as usize % n
        };
        let mut seqs: Vec<_> = (0..4).map(|_| state()).collect();
        let (mut fitted, mut refused) = (0, 0);
        for _ in 0..600 {
            let i = next(seqs.len());
            if next(12) == 0 {
                // Fork: sequence `i` restarts as a second owner of `j`.
                let j = next(seqs.len());
                if i != j {
                    pool.release_sequence(&mut seqs[i]).unwrap();
                    let copy = seqs[j].clone();
                    for layer in &copy.layers {
                        let retired = layer.retired.iter().map(|(_, block)| block);
                        for block in layer.block_ids.iter().chain(retired) {
                            pool.retain_block(*block).unwrap();
                        }
                    }
                    seqs[i] = copy;
                }
            }
            let n = 1 + next(4 * BLOCK);
            let need = pool.need_to_append(&seqs[i], n);
            if !pool.slab_rows_fit(&need) {
                refused += 1;
                if next(2) == 0 {
                    pool.release_window_history(&mut seqs[i]).unwrap();
                } else {
                    pool.release_sequence(&mut seqs[i]).unwrap();
                }
                continue;
            }
            write(&mut pool, &mut seqs[i], n).unwrap();
            fitted += 1;
            assert!(pool.pool_tensor_bytes() as u64 <= budget);
        }
        assert!(
            fitted > 100 && refused > 20,
            "{fitted} fitted, {refused} refused"
        );
    }
}

/// A handoff import owns its blocks before it writes any of them. An append on
/// another layer must not take the budget its rows will need.
#[test]
fn an_append_leaves_the_budget_that_unwritten_blocks_will_need() {
    let slabs = [2, 4];
    let mut pool = pool(slabs, planned_bytes(slabs) + 2 * ROW_BYTES[FULL]);
    let mut import = state();
    pool.append_tokens(&mut import, FULL, 3 * BLOCK).unwrap();
    let mut seq = state();
    let inside = PagedBlockNeed::from_layers(vec![0, 4]);
    let append = PagedBlockNeed::from_layers(vec![0, 5]);
    assert!(pool.slab_rows_fit(&inside));
    assert!(!pool.slab_rows_fit(&append), "the import needs that slab");
    pool.release_sequence(&mut import).unwrap();
    assert!(pool.slab_rows_fit(&append));
    write_layer(&mut pool, &mut seq, SLIDING, 5 * BLOCK).unwrap();
}

/// Whether evicting cache entries can make room, asked before any is evicted:
/// a block only an entry holds counts as free, one a sequence shares does not,
/// and neither does the window history a reclaim releases.
#[test]
fn a_need_is_measured_beside_the_sequences_that_stay() {
    let slabs = [8, 8];
    let mut pool = pool(slabs, planned_bytes(slabs));
    pool.set_retain_retired(true);
    let (mut entry, mut seq) = (state(), state());
    write(&mut pool, &mut entry, 2 * BLOCK).unwrap();
    for _ in 0..6 {
        write(&mut pool, &mut seq, BLOCK).unwrap();
    }
    let need = |rows: [usize; 2]| PagedBlockNeed::from_layers(rows.to_vec());
    assert!(!pool.slab_rows_fit(&need([1, 0])));
    assert!(!pool.slab_rows_fit(&need([0, 1])));
    // The full layer keeps 6 blocks; the sliding one its window and reserve.
    assert!(pool.need_fits_beside([&seq], &need([2, 0])));
    assert!(!pool.need_fits_beside([&seq], &need([3, 0])));
    assert!(pool.need_fits_beside([&seq], &need([0, 8 - 3])));
    assert!(!pool.need_fits_beside([&seq], &need([0, 8 - 2])));
    assert!(!pool.need_fits_beside([&seq, &entry], &need([1, 0])));
    // The block budget is asked too, and still counts the history.
    pool.set_block_budget(Some(16));
    assert!(pool.need_fits_beside([&seq], &need([2, 2])));
    assert!(!pool.need_fits_beside([&seq], &need([2, 3])));

    pool.release_sequence(&mut entry).unwrap();
    assert!(pool.slab_rows_fit(&need([2, 0])));
    pool.release_window_history(&mut seq).unwrap();
    assert!(pool.slab_rows_fit(&need([0, 5])));
}
