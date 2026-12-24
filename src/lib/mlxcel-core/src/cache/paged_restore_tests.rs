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

//! The block-by-block restore of a transferred sequence (#4353).

use super::*;

const LAYERS: usize = 2;
const BLOCK: usize = 4;

struct Model;

impl crate::generate::LanguageModel for Model {
    fn forward(
        &self,
        _input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        ffi::zeros(&[1], 0)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        (0..LAYERS).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        LAYERS
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        vec![0]
    }
}

/// A pool with one empty paged sequence.
fn sequence() -> (CachePool, SequenceId) {
    let layout = PagedKvLayout::uniform(LAYERS, BLOCK, BLOCK * 2 * 3 * 2).unwrap();
    let mut pool = CachePool::new(4);
    let id = pool
        .allocate_with_layout(&Model, Some(SequenceStateLayout::paged_kv_cache(layout)))
        .unwrap();
    (pool, id)
}

/// The table and the contents of a six-token sequence: two blocks per layer.
fn transferred() -> (CachePool, SequenceId, Vec<PagedBlockContents>) {
    let (mut pool, id) = sequence();
    for (layer, cache) in pool.get_caches_mut(id).unwrap().iter_mut().enumerate() {
        let kv = |salt: usize| {
            let values: Vec<f32> = (0..36).map(|i| (salt + 100 * layer + i) as f32).collect();
            ffi::from_slice_f32(&values, &[1, 2, 6, 3])
        };
        let _ = cache.update_and_fetch(kv(1000), kv(2000));
    }
    let contents = pool.extract_paged_blocks(id).unwrap();
    assert_eq!(contents.len(), 2 * LAYERS);
    (pool, id, contents)
}

fn table(pool: &CachePool, id: SequenceId) -> PagedSequenceState {
    (*pool.get_paged_state(id).unwrap()).clone()
}

fn live(pool: &CachePool) -> usize {
    pool.paged_pool_ref().unwrap().live_block_count()
}

fn visible(pool: &CachePool, id: SequenceId) -> Vec<Vec<u8>> {
    let blocks = pool.paged_pool_ref().unwrap();
    let state = pool.get_paged_state(id).unwrap();
    (0..LAYERS)
        .flat_map(|layer| {
            let (k, v) = blocks.gather_visible(&state, layer).unwrap().unwrap();
            [ffi::array_to_raw_bytes(&k), ffi::array_to_raw_bytes(&v)]
        })
        .collect()
}

#[test]
fn a_stepped_restore_rebuilds_the_sequence_and_shows_it_only_at_the_end() {
    let (origin, origin_id, contents) = transferred();
    let (mut pool, id) = sequence();
    let mut restore = pool
        .begin_paged_restore(id, table(&origin, origin_id))
        .unwrap();
    for content in &contents {
        assert_eq!(live(&pool), contents.len());
        assert!(table(&pool, id).layers.iter().all(|l| l.len == 0));
        assert_eq!(
            restore.next_block(),
            Some((content.layer_idx, content.block_id))
        );
        pool.restore_next_block(id, &mut restore, &content.keys, &content.values)
            .unwrap();
        let layer = content.layer_idx;
        let blocks = pool.paged_pool_ref().unwrap();
        blocks.try_eval_layers(layer..=layer).unwrap();
    }
    assert_eq!(restore.next_block(), None);
    let first = &contents[0];
    assert!(
        pool.restore_next_block(id, &mut restore, &first.keys, &first.values)
            .is_err()
    );
    pool.finish_paged_restore(id, restore).unwrap();
    assert_eq!(visible(&pool, id), visible(&origin, origin_id));
    assert!(
        pool.get_caches_mut(id)
            .unwrap()
            .iter()
            .all(|c| c.offset == 6)
    );
    pool.release(id);
    assert_eq!(live(&pool), 0);
}

/// The sequence owns every block from the start, so releasing it halfway frees
/// them all, and an incomplete restore cannot be finished.
#[test]
fn releasing_a_half_restored_sequence_frees_its_blocks() {
    let (origin, origin_id, contents) = transferred();
    let (mut pool, id) = sequence();
    let mut restore = pool
        .begin_paged_restore(id, table(&origin, origin_id))
        .unwrap();
    for content in &contents[..3] {
        pool.restore_next_block(id, &mut restore, &content.keys, &content.values)
            .unwrap();
    }
    // A slab of the wrong shape leaves the block unwritten.
    let bad = ffi::from_slice_f32(&[0.0; 3], &[1, 1, 3]);
    assert!(
        pool.restore_next_block(id, &mut restore, &bad, &bad)
            .is_err()
    );
    assert_eq!(live(&pool), contents.len());
    assert!(pool.finish_paged_restore(id, restore).is_err());
    pool.release(id);
    assert_eq!(live(&pool), 0);
}

/// A restore that does not fit the budget takes nothing, even though its first
/// layer would have fitted.
#[test]
fn a_restore_over_the_block_budget_takes_no_block() {
    let (origin, origin_id, contents) = transferred();
    let (mut pool, id) = sequence();
    pool.set_paged_block_budget(Some(contents.len() - 1));
    let refused = pool.begin_paged_restore(id, table(&origin, origin_id));
    assert!(refused.is_err_and(|error| error.contains("block budget exhausted")));
    assert_eq!(live(&pool), 0);
    pool.set_paged_block_budget(Some(contents.len()));
    pool.begin_paged_restore(id, table(&origin, origin_id))
        .unwrap();
    assert_eq!(live(&pool), contents.len());
}
