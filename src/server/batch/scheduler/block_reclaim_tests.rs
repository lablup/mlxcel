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

//! Decode-time paged block reclaim (issue #1982).
//!
//! `BatchScheduler` needs a loaded model, so these cases drive the shared
//! reclaim loop and the decode reservation through [`PagedBlockReclaimer`]
//! over a real `CachePool` (with a block budget) and a real
//! `PromptCacheStore` holding paged prefixes. The harness mirrors the
//! scheduler's trait impl: eviction is `evict_one_lru` + releasing the queued
//! pins, preemption releases a running sequence's blocks.

use std::sync::Arc;
use std::time::Duration;

use mlxcel_core::cache::{
    CachePool, KVCache, PagedBlockNeed, PagedKvLayout, PagedSlabBudget, SequenceId,
    SequenceStateLayout,
};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::{MlxArray, UniquePtr};

use super::super::admission_watermark::{self, admission_watermark_blocks};
use super::{
    PagedBlockReclaimer, ReclaimOutcome, RequestPriority, reserve_chunk_blocks,
    reserve_decode_blocks, take_paged_room,
};
use crate::server::config::clamp_kv_admission_watermark;
use crate::server::prompt_cache::{
    CacheEntry, DetachedKvSet, PromptCacheConfig, PromptCacheStore,
    key::{MultimodalDigest, PromptCacheKey},
};

const LAYERS: usize = 2;
const BLOCK: usize = 4;

struct PagedStub {
    layout: PagedKvLayout,
}

impl LanguageModel for PagedStub {
    fn forward(
        &self,
        _input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        mlxcel_core::zeros(&[1], 0)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layout.num_layers)
            .map(|_| KVCache::new())
            .collect()
    }

    fn num_layers(&self) -> usize {
        self.layout.num_layers
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        vec![0]
    }

    fn sequence_state_layout(&self) -> SequenceStateLayout {
        SequenceStateLayout::paged_kv_cache(self.layout.clone())
    }
}

/// [`super::reclaim_blocks`] for a need that reclaim does not change.
fn reclaim_blocks<R: PagedBlockReclaimer>(
    r: &mut R,
    need: usize,
    preempt_floor: usize,
    preempt_below: Option<RequestPriority>,
    drop_queued: bool,
) -> ReclaimOutcome {
    super::reclaim_blocks(
        r,
        |_| need.into(),
        preempt_floor,
        preempt_below,
        drop_queued,
    )
}

/// The admission of a prefill of `need` blocks beside a `watermark`.
fn admit_with_watermark<R: PagedBlockReclaimer>(
    r: &mut R,
    need: usize,
    watermark: usize,
    priority: RequestPriority,
) -> bool {
    admission_watermark::admit_with_watermark(r, |_| (need + watermark).into(), priority)
}

/// A scheduler stand-in: pool + prompt-cache store + the active decode batch.
struct Harness {
    model: PagedStub,
    pool: CachePool,
    store: Arc<PromptCacheStore>,
    active: Vec<SequenceId>,
    preempted: Vec<SequenceId>,
    /// Queued requests holding an adopted prefix's blocks, oldest first.
    queued: Vec<SequenceId>,
    /// Queued requests whose adopted prefix was dropped.
    dropped: Vec<SequenceId>,
    /// Blocks set aside for a parked chunked prefill, like
    /// `BatchScheduler::chunked_prefill_reserved_blocks`.
    reserved: usize,
    /// Blocks set aside per external prefix restore in flight (issue #3699),
    /// newest last, like `BatchScheduler::external_prefix_reserved_blocks`.
    restores: Vec<usize>,
    /// Open sequences no request needs, like the scheduler's decode pad rows
    /// (#3667): each holds one block per layer.
    spare: Vec<SequenceId>,
}

impl Harness {
    fn new(budget: usize) -> Self {
        let mut pool = CachePool::new(16);
        pool.set_paged_block_budget(Some(budget));
        Self {
            model: PagedStub {
                layout: PagedKvLayout::uniform(LAYERS, BLOCK, 128).unwrap(),
            },
            pool,
            store: Arc::new(PromptCacheStore::with_config(PromptCacheConfig::new(
                true,
                1 << 30,
                32,
                Duration::from_secs(3600),
                1,
            ))),
            active: Vec::new(),
            preempted: Vec::new(),
            queued: Vec::new(),
            dropped: Vec::new(),
            reserved: 0,
            restores: Vec::new(),
            spare: Vec::new(),
        }
    }

    /// Open a decode pad row: one position, so one block, on every layer.
    fn pad_row(&mut self) -> SequenceId {
        let id = self.pool.allocate(&self.model).unwrap();
        self.append_all_layers(id, 1).unwrap();
        self.spare.push(id);
        id
    }

    /// Start a decoding sequence holding `tokens` KV positions on every layer.
    fn decoding(&mut self, tokens: usize) -> SequenceId {
        let id = self.pool.allocate(&self.model).unwrap();
        self.append_all_layers(id, tokens).unwrap();
        self.active.push(id);
        id
    }

    /// Park a `tokens`-long paged prefix in the prompt cache under `salt`.
    fn cache_prefix(&mut self, tokens: usize, salt: i32) {
        let id = self.pool.allocate(&self.model).unwrap();
        self.append_all_layers(id, tokens).unwrap();
        let set = self.pool.detach_paged(id).expect("detach_paged");
        let key_tokens: Vec<i32> = (0..16).map(|t| salt * 1000 + t).collect();
        let key = PromptCacheKey::new_full(
            "m",
            None,
            "tpl",
            Some("s"),
            MultimodalDigest::empty(),
            &key_tokens,
        );
        self.store
            .insert(
                &key,
                CacheEntry::new(key_tokens.clone(), DetachedKvSet::Paged(set)),
            )
            .expect("insert paged prefix");
    }

    fn append_all_layers(&mut self, id: SequenceId, tokens: usize) -> Result<(), String> {
        for layer in 0..LAYERS {
            self.pool.append_paged_tokens(id, layer, tokens)?;
        }
        Ok(())
    }

    fn release_store(&mut self) {
        self.store.clear();
        for paged in self.store.drain_pending_paged_releases() {
            self.pool.release_detached_paged(paged);
        }
    }
}

impl PagedBlockReclaimer for Harness {
    fn pool_free_blocks(&self) -> Option<usize> {
        self.pool.free_paged_block_budget()
    }

    fn evict_cold_prefix(&mut self) -> bool {
        if self.store.evict_one_lru() == 0 {
            return false;
        }
        for paged in self.store.drain_pending_paged_releases() {
            self.pool.release_detached_paged(paged);
        }
        true
    }

    fn drop_queued_prefix(&mut self) -> bool {
        // Newest queued request first, like `PrefillQueue::find_lowest_first`.
        let Some(id) = self.queued.pop() else {
            return false;
        };
        self.pool.release(id);
        self.dropped.push(id);
        true
    }

    fn preempt_one(&mut self, below: Option<RequestPriority>) -> bool {
        // Every harness row is Normal priority, so a limit at or below Normal
        // leaves no eligible victim.
        if below.is_some_and(|limit| limit <= RequestPriority::Normal) {
            return false;
        }
        // Newest (least-progressed) row first, the order
        // `select_block_reclaim_victim_from` uses for equal priorities.
        let Some(victim) = self.active.pop() else {
            return false;
        };
        self.pool.release(victim);
        self.preempted.push(victim);
        true
    }

    fn active_len(&self) -> usize {
        self.active.len()
    }

    fn rows_fit(&self, need: &PagedBlockNeed) -> bool {
        self.pool.paged_slab_rows_fit(need)
    }

    fn blocks_to_append(&self, id: SequenceId, tokens: usize) -> PagedBlockNeed {
        self.pool.paged_need_to_append(id, tokens)
    }

    fn is_active(&self, id: SequenceId) -> bool {
        self.active.contains(&id)
    }

    fn reserved_blocks(&self) -> PagedBlockNeed {
        PagedBlockNeed::from(self.reserved + self.restores.iter().sum::<usize>())
    }

    fn cancel_pending_restore(&mut self) -> bool {
        self.restores.pop().is_some()
    }

    fn release_spare_blocks(&mut self) -> bool {
        let released = !self.spare.is_empty();
        for id in std::mem::take(&mut self.spare) {
            self.pool.release(id);
        }
        released
    }
}

/// Budget 8 blocks: a decoding row at a block boundary (1 block x 2 layers)
/// plus two cached prefixes (1 and 2 blocks per layer) fill it exactly.
fn full_pool_with_cached_prefixes() -> (Harness, SequenceId) {
    let mut h = Harness::new(8);
    let row = h.decoding(BLOCK);
    h.cache_prefix(BLOCK, 1); // oldest: 2 blocks
    h.cache_prefix(2 * BLOCK, 2); // newer: 4 blocks
    assert_eq!(h.free_blocks(), Some(0), "cached prefixes fill the budget");
    assert_eq!(h.store.len(), 2);
    (h, row)
}

#[test]
fn decode_past_block_boundary_without_reclaim_exhausts_the_budget() {
    // The pre-#1982 decode path: nothing reclaims, the append fails (inside a
    // real forward this is the `write_paged` panic).
    let (mut h, row) = full_pool_with_cached_prefixes();
    let err = h.append_all_layers(row, 1).unwrap_err();
    assert!(err.contains("block budget exhausted"), "{err}");
    h.release_store();
}

#[test]
fn decode_reclaim_evicts_lru_prefix_so_the_row_crosses_the_boundary() {
    let (mut h, row) = full_pool_with_cached_prefixes();

    let reservation = reserve_decode_blocks(&mut h, &[row], 1);
    assert_eq!(reservation.run, vec![row], "the row decodes");
    assert!(reservation.shed.is_empty());
    let outcome = reservation.reclaim.expect("the pool had no room");
    assert!(outcome.fits);
    assert_eq!(outcome.evicted, 1, "only the LRU prefix is evicted");
    assert_eq!(outcome.preempted, 0);
    assert_eq!(h.store.len(), 1, "the newer prefix stays cached");

    h.append_all_layers(row, 1)
        .expect("the reserved blocks let the row cross the boundary");
    h.release_store();
}

#[test]
fn decode_with_free_budget_evicts_and_preempts_nothing() {
    let mut h = Harness::new(32);
    let row = h.decoding(BLOCK);
    let other = h.decoding(BLOCK + 1);
    h.cache_prefix(BLOCK, 1);
    let free_before = h.free_blocks();

    let reservation = reserve_decode_blocks(&mut h, &[row, other], 1);
    assert_eq!(reservation.run, vec![row, other]);
    assert!(reservation.shed.is_empty());
    assert_eq!(reservation.reclaim, None, "no reclaim pass runs with room");
    assert_eq!(h.store.len(), 1, "cached prefix untouched");
    assert!(h.preempted.is_empty());
    assert_eq!(h.free_blocks(), free_before);
    h.release_store();
}

#[test]
fn decode_without_evictable_prefixes_falls_back_to_preemption() {
    // Budget 4: two rows at a block boundary hold 2 blocks each, and the store
    // is empty, so only preemption can make room.
    let mut h = Harness::new(4);
    let first = h.decoding(BLOCK);
    let second = h.decoding(BLOCK);
    assert_eq!(h.free_blocks(), Some(0));

    let reservation = reserve_decode_blocks(&mut h, &[first, second], 1);
    assert_eq!(h.preempted, vec![second], "one running row is preempted");
    assert_eq!(
        reservation.run,
        vec![first],
        "the preempted row leaves the tick"
    );
    assert!(
        reservation.shed.is_empty(),
        "the survivor fits after preemption"
    );
    let outcome = reservation.reclaim.expect("reclaim ran");
    assert_eq!((outcome.evicted, outcome.preempted), (0, 1));

    h.append_all_layers(first, 1)
        .expect("preemption freed the blocks the survivor needs");
}

#[test]
fn decode_that_cannot_reclaim_sheds_the_row_instead_of_failing_the_forward() {
    // One row owns the whole 2-block budget and nothing is cached. It is not
    // preempted (the floor keeps the last row: re-prefilling it would only
    // return here), so it is shed and the tick never runs its forward.
    let mut h = Harness::new(2);
    let row = h.decoding(BLOCK);

    let reservation = reserve_decode_blocks(&mut h, &[row], 1);
    assert!(
        h.preempted.is_empty(),
        "the last row is never self-preempted"
    );
    assert!(reservation.run.is_empty());
    assert_eq!(reservation.shed, vec![row]);
    assert_eq!(reservation.reclaim.map(|o| o.fits), Some(false));
}

#[test]
fn shedding_keeps_rows_that_need_no_new_block() {
    // Budget 4, nothing cached, and no preemption victim (e.g. every row
    // carries a structured-output constraint). Only the row that needs a
    // block is shed; the mid-block row still decodes.
    let mut h = Harness::new(4);
    let boundary = h.decoding(BLOCK);
    let mid_block = h.decoding(BLOCK - 1);
    assert_eq!(h.free_blocks(), Some(0));

    let reservation = reserve_decode_blocks(&mut NoPreempt(&mut h), &[boundary, mid_block], 1);
    assert_eq!(reservation.run, vec![mid_block]);
    assert_eq!(reservation.shed, vec![boundary]);
    h.append_all_layers(mid_block, 1)
        .expect("a mid-block write needs no new block");
}

#[test]
fn admission_floor_zero_may_preempt_every_lower_priority_row() {
    // Prefill admission's candidate is not in the batch, so a higher-priority
    // request's reclaim may preempt down to an empty batch.
    let mut h = Harness::new(4);
    h.decoding(BLOCK);
    h.decoding(BLOCK);
    let outcome = reclaim_blocks(&mut h, 4, 0, Some(RequestPriority::High), false);
    assert!(outcome.fits);
    assert_eq!(outcome.preempted, 2);
    assert!(h.active.is_empty());
}

/// Wraps a harness whose preemption policy finds no victim (e.g. every row
/// carries a structured-output constraint).
struct NoPreempt<'a>(&'a mut Harness);

impl PagedBlockReclaimer for NoPreempt<'_> {
    fn pool_free_blocks(&self) -> Option<usize> {
        self.0.pool_free_blocks()
    }
    fn evict_cold_prefix(&mut self) -> bool {
        self.0.evict_cold_prefix()
    }
    fn drop_queued_prefix(&mut self) -> bool {
        self.0.drop_queued_prefix()
    }
    fn preempt_one(&mut self, _below: Option<RequestPriority>) -> bool {
        false
    }
    fn active_len(&self) -> usize {
        self.0.active_len()
    }
    fn rows_fit(&self, need: &PagedBlockNeed) -> bool {
        self.0.rows_fit(need)
    }
    fn blocks_to_append(&self, id: SequenceId, tokens: usize) -> PagedBlockNeed {
        self.0.blocks_to_append(id, tokens)
    }
    fn is_active(&self, id: SequenceId) -> bool {
        self.0.is_active(id)
    }
    fn reserved_blocks(&self) -> PagedBlockNeed {
        self.0.reserved_blocks()
    }
    fn release_spare_blocks(&mut self) -> bool {
        self.0.release_spare_blocks()
    }
}

#[test]
fn batched_prefill_window_stops_at_the_first_row_over_the_paged_budget() {
    // Rows needing 40 + 50 fit a 100-block room; the next 20-block row does not
    // fit the remaining 10 and stays queued.
    let mut room = Some(100);
    assert!(take_paged_room(&mut room, 40));
    assert!(take_paged_room(&mut room, 50));
    assert!(!take_paged_room(&mut room, 20));
    assert_eq!(room, Some(10), "a refused row charges nothing");
    // No budget configured: every row is admitted.
    let mut unbounded = None;
    assert!(take_paged_room(&mut unbounded, usize::MAX));
}

#[test]
fn decode_does_not_take_blocks_a_parked_chunked_prefill_still_needs() {
    // Budget 8: the row (2 blocks) and a cached prefix (2 blocks) leave 4
    // free, all of which a parked chunked prefill still has to write. The
    // row's boundary crossing must reclaim the prefix instead of consuming
    // them, or the next prefill chunk would hit an exhausted pool.
    let mut h = Harness::new(8);
    let row = h.decoding(BLOCK);
    h.cache_prefix(BLOCK, 1);
    assert_eq!(h.pool.free_paged_block_budget(), Some(4));
    h.reserved = 4;

    let reservation = reserve_decode_blocks(&mut h, &[row], 1);
    assert_eq!(reservation.run, vec![row]);
    assert_eq!(reservation.reclaim.map(|o| o.evicted), Some(1));
    assert_eq!(h.store.len(), 0);
    assert_eq!(h.free_blocks(), Some(2), "the chunk's 4 blocks stay free");
}

#[test]
fn admission_never_preempts_rows_of_equal_priority() {
    // Two equal-priority requests that cannot both fit would otherwise preempt
    // each other after every prefill; the queued one waits instead.
    let mut h = Harness::new(4);
    h.decoding(BLOCK);
    h.decoding(BLOCK);
    let outcome = reclaim_blocks(&mut h, 4, 0, Some(RequestPriority::Normal), false);
    assert!(!outcome.fits);
    assert_eq!(outcome.preempted, 0);
    assert_eq!(h.active.len(), 2);
}

#[test]
fn a_row_short_only_by_the_chunked_prefill_reservation_waits_instead_of_failing() {
    // Budget 4: the last running row holds 2 blocks, the other 2 are set aside
    // for a parked chunked prefill, and nothing is cached. The row cannot be
    // preempted (floor) and cannot take the reserved blocks, but the prefill
    // becomes preemptible once it joins the batch, so the row is deferred for
    // this tick rather than failed.
    let mut h = Harness::new(4);
    let row = h.decoding(BLOCK);
    h.reserved = 2;

    let reservation = reserve_decode_blocks(&mut h, &[row], 1);
    assert!(reservation.run.is_empty());
    assert!(reservation.shed.is_empty());
    assert_eq!(reservation.deferred, vec![row]);
}

/// A parked chunked prefill `seq` that has written `written` tokens on every
/// layer and still has `remaining` to go, with its reservation set aside the
/// way `BatchScheduler::chunked_prefill_reserved_blocks` does.
fn park_chunked_prefill(h: &mut Harness, written: usize, remaining: usize) -> SequenceId {
    let id = h.pool.allocate(&h.model).unwrap();
    h.append_all_layers(id, written).unwrap();
    h.reserved = h.pool.paged_blocks_to_append(id, remaining);
    id
}

#[test]
fn mixed_step_decode_then_chunk_share_the_last_blocks() {
    // MixedStep tick order (issue #2088): decode first, then the chunk. Budget
    // 6: the decode row holds 2 blocks at a boundary, the parked prefill holds
    // 2 and needs 2 more, and nothing else is free. The decode row may not take
    // the chunk's 2 blocks (it waits a tick), and the chunk reservation then
    // finds them without reclaiming anything.
    let mut h = Harness::new(6);
    let row = h.decoding(BLOCK);
    let chunked = park_chunked_prefill(&mut h, BLOCK, BLOCK);
    assert_eq!(h.reserved, 2);

    let decode = reserve_decode_blocks(&mut h, &[row], 1);
    assert_eq!(
        decode.deferred,
        vec![row],
        "decode leaves the chunk's blocks"
    );
    assert!(decode.shed.is_empty());

    let chunk = reserve_chunk_blocks(&mut h, chunked, BLOCK);
    assert!(chunk.fits);
    assert_eq!((chunk.evicted, chunk.preempted), (0, 0));
    h.append_all_layers(chunked, BLOCK)
        .expect("the chunk writes all of its blocks");
}

#[test]
fn mixed_step_chunk_reclaims_when_decode_left_the_pool_below_its_reservation() {
    // Budget 8: the parked prefill holds 2 blocks and needs 2 more, but two
    // mid-block decode rows hold the other 6 (a row that needs no new block
    // always runs, so nothing stopped them). The set-aside figure saturates at
    // 0 and hides the shortfall; without the chunk reservation the chunk's
    // write would hit "block budget exhausted" inside the forward.
    let mut h = Harness::new(8);
    let chunked = park_chunked_prefill(&mut h, BLOCK, BLOCK);
    let first = h.decoding(BLOCK + 1);
    let second = h.decoding(BLOCK - 1);
    assert_eq!(h.pool.free_paged_block_budget(), Some(0));
    assert_eq!(h.free_blocks(), Some(0));

    let decode = reserve_decode_blocks(&mut h, &[first, second], 1);
    assert_eq!(
        decode.run,
        vec![first, second],
        "mid-block rows still decode"
    );

    let err = h.pool.append_paged_tokens(chunked, 0, BLOCK).unwrap_err();
    assert!(err.contains("block budget exhausted"), "{err}");

    let chunk = reserve_chunk_blocks(&mut h, chunked, BLOCK);
    assert!(
        chunk.fits,
        "preempting a decode row restores the reservation"
    );
    assert_eq!(chunk.preempted, 1);
    assert_eq!(h.preempted, vec![second]);
    h.append_all_layers(chunked, BLOCK)
        .expect("the chunk runs instead of being dropped");
}

#[test]
fn chunk_reservation_evicts_cold_prefixes_before_preempting() {
    // Budget 8: decode row (2) + parked prefill (2) + a cached prefix (4) fill
    // the pool while the prefill still needs 2 blocks. Evicting the prefix is
    // enough; the decode row keeps running.
    let mut h = Harness::new(8);
    let row = h.decoding(BLOCK);
    let chunked = park_chunked_prefill(&mut h, BLOCK, BLOCK);
    h.cache_prefix(2 * BLOCK, 1);
    assert_eq!(h.pool.free_paged_block_budget(), Some(0));

    let chunk = reserve_chunk_blocks(&mut h, chunked, BLOCK);
    assert!(chunk.fits);
    assert_eq!((chunk.evicted, chunk.preempted), (1, 0));
    assert!(h.is_active(row));
    h.append_all_layers(chunked, BLOCK).unwrap();
}

#[test]
fn admission_defers_when_free_blocks_minus_the_watermark_cannot_cover_it() {
    // Budget 12, one decoding row holding 2 blocks: 10 free. A 4-block
    // request fits the free blocks, but not with a 7-block watermark kept for
    // decode growth, and nothing is reclaimable, so admission defers.
    let mut h = Harness::new(12);
    h.decoding(BLOCK);
    assert_eq!(h.free_blocks(), Some(10));
    assert!(admit_with_watermark(&mut h, 4, 0, RequestPriority::Normal));
    assert!(!admit_with_watermark(&mut h, 4, 7, RequestPriority::Normal));
    assert!(
        h.preempted.is_empty(),
        "equal-priority rows are never preempted"
    );
    assert!(admit_with_watermark(&mut h, 4, 6, RequestPriority::Normal));
}

#[test]
fn admission_watermark_evicts_cold_prefixes_to_restore_headroom() {
    // Budget 12: a decoding row (2) and a cached prefix (4) leave 6 free. A
    // 4-block request with a 4-block watermark needs 8 free, so the cold
    // prefix is evicted and the request is admitted.
    let mut h = Harness::new(12);
    h.decoding(BLOCK);
    h.cache_prefix(2 * BLOCK, 1);
    assert!(admit_with_watermark(&mut h, 4, 4, RequestPriority::Normal));
    assert_eq!(h.store.len(), 0);
    assert!(h.preempted.is_empty());
}

#[test]
fn admission_watermark_applies_only_while_rows_decode() {
    assert_eq!(admission_watermark_blocks(4444, 0.1, true), 445);
    assert_eq!(
        admission_watermark_blocks(4444, 0.1, false),
        0,
        "an empty batch has no decode growth to protect"
    );
    assert_eq!(admission_watermark_blocks(4444, 0.0, true), 0);
    assert_eq!(clamp_kv_admission_watermark(-1.0), 0.0);
    assert_eq!(clamp_kv_admission_watermark(0.9), 0.5);
    assert_eq!(clamp_kv_admission_watermark(f64::NAN), 0.0);
}

/// A queued request that adopted a `tokens`-long prefix whose prompt-cache
/// entry has since been evicted: its pins are the blocks' only owner.
fn queued_adoption(h: &mut Harness, tokens: usize) -> SequenceId {
    let id = h.pool.allocate(&h.model).unwrap();
    h.append_all_layers(id, tokens).unwrap();
    h.queued.push(id);
    id
}

#[test]
fn decode_drops_a_queued_adoption_before_shedding_the_last_row() {
    // Budget 6: the only running row sits at a block boundary (2 blocks) and a
    // queued request's adopted prefix holds the other 4. Nothing is cached and
    // the floor keeps the row from preempting itself, so before #2088 the row
    // was shed (GB10 run at a 0.15 watermark). Dropping the queued adoption
    // frees the blocks; the queued request re-prefills cold when admitted.
    let mut h = Harness::new(6);
    let row = h.decoding(BLOCK);
    let queued = queued_adoption(&mut h, 2 * BLOCK);
    assert_eq!(h.free_blocks(), Some(0));

    let reservation = reserve_decode_blocks(&mut h, &[row], 1);
    assert_eq!(reservation.run, vec![row]);
    assert!(reservation.shed.is_empty());
    let outcome = reservation.reclaim.expect("reclaim ran");
    assert_eq!(
        (
            outcome.evicted,
            outcome.dropped_adoptions,
            outcome.preempted
        ),
        (0, 1, 0)
    );
    assert_eq!(h.dropped, vec![queued]);
    h.append_all_layers(row, 1).unwrap();
}

#[test]
fn queued_adoptions_go_after_cold_prefixes_and_before_running_rows() {
    // Budget 10: two rows at a boundary (4 blocks), a cached prefix (2) and a
    // queued adoption (4). One boundary crossing needs 4 blocks: evicting the
    // prefix gives 2, dropping the adoption gives the rest, and no row is
    // preempted.
    let mut h = Harness::new(10);
    let first = h.decoding(BLOCK);
    let second = h.decoding(BLOCK);
    h.cache_prefix(BLOCK, 1);
    queued_adoption(&mut h, 2 * BLOCK);

    let reservation = reserve_decode_blocks(&mut h, &[first, second], 1);
    assert_eq!(reservation.run, vec![first, second]);
    let outcome = reservation.reclaim.expect("reclaim ran");
    assert_eq!(
        (
            outcome.evicted,
            outcome.dropped_adoptions,
            outcome.preempted
        ),
        (1, 1, 0)
    );
    assert!(h.preempted.is_empty());
}

#[test]
fn a_pending_restore_reservation_goes_after_cold_prefixes_and_before_adoptions() {
    // Budget 12: two rows at a boundary (4 blocks), a cached prefix (2), a
    // queued adoption (4) and 2 free blocks an external prefix restore has
    // set aside (issue #3699). One boundary crossing needs 4: evicting the
    // prefix gives 2, giving up the restore's reservation gives the rest, so
    // the adoption is kept and no row is preempted.
    let mut h = Harness::new(12);
    let first = h.decoding(BLOCK);
    let second = h.decoding(BLOCK);
    h.cache_prefix(BLOCK, 1);
    let queued = queued_adoption(&mut h, 2 * BLOCK);
    h.restores.push(2);
    assert_eq!(h.free_blocks(), Some(0));

    let reservation = reserve_decode_blocks(&mut h, &[first, second], 1);
    assert_eq!(reservation.run, vec![first, second]);
    let outcome = reservation.reclaim.expect("reclaim ran");
    assert_eq!(
        (
            outcome.evicted,
            outcome.dropped_adoptions,
            outcome.preempted
        ),
        (1, 0, 0)
    );
    assert!(h.restores.is_empty(), "the reservation was given up");
    assert!(h.dropped.is_empty());
    assert_eq!(h.queued, vec![queued]);
}

#[test]
fn admission_never_gives_up_a_pending_restore_reservation() {
    // Admission waits for the restore instead of cancelling it.
    let mut h = Harness::new(6);
    h.decoding(BLOCK);
    h.restores.push(4);
    assert!(!admit_with_watermark(&mut h, 2, 0, RequestPriority::Normal));
    assert_eq!(h.restores, vec![4]);
}

#[test]
fn admission_never_drops_another_requests_adoption() {
    // A queued request waits rather than cost another one its cache hit.
    let mut h = Harness::new(6);
    h.decoding(BLOCK);
    queued_adoption(&mut h, 2 * BLOCK);
    assert!(!admit_with_watermark(&mut h, 2, 0, RequestPriority::Normal));
    assert!(h.dropped.is_empty());
}

/// Budget 8: a decoding row at a block boundary (2 blocks), a cached prefix
/// (2) and two decode pad rows (2 each) fill it exactly (#3667).
fn full_pool_with_pad_rows() -> (Harness, SequenceId) {
    let mut h = Harness::new(8);
    let row = h.decoding(BLOCK);
    h.cache_prefix(BLOCK, 1);
    h.pad_row();
    h.pad_row();
    assert_eq!(h.free_blocks(), Some(0), "pad rows fill the budget");
    (h, row)
}

#[test]
fn reclaim_releases_pad_rows_before_evicting_or_preempting() {
    let (mut h, row) = full_pool_with_pad_rows();
    let outcome = reclaim_blocks(&mut h, 2, 0, Some(RequestPriority::High), true);
    assert!(outcome.fits);
    assert!(outcome.released_spare);
    assert_eq!((outcome.evicted, outcome.preempted), (0, 0));
    assert!(h.spare.is_empty(), "every pad row is closed");
    assert_eq!(h.store.len(), 1, "the cached prefix stays");
    assert!(h.is_active(row));
    h.release_store();
}

#[test]
fn reclaim_with_room_keeps_the_pad_rows() {
    let mut h = Harness::new(16);
    h.decoding(BLOCK);
    h.pad_row();
    let outcome = reclaim_blocks(&mut h, 2, 0, None, true);
    assert!(outcome.fits);
    assert!(!outcome.released_spare, "nothing is reclaimed with room");
    assert_eq!(h.spare.len(), 1);
}

#[test]
fn decode_reservation_releases_pad_rows_before_evicting() {
    let (mut h, row) = full_pool_with_pad_rows();
    let reservation = reserve_decode_blocks(&mut h, &[row], 1);
    assert_eq!(reservation.run, vec![row]);
    let outcome = reservation.reclaim.expect("the pool had no room");
    assert!(outcome.released_spare);
    assert_eq!((outcome.evicted, outcome.preempted), (0, 0));
    assert_eq!(h.store.len(), 1);
    h.append_all_layers(row, 1).unwrap();
    h.release_store();
}

#[test]
fn admission_takes_pad_row_blocks_before_evicting_or_preempting() {
    // A high-priority request could preempt the Normal row and evict the
    // prefix, but the pad rows' 4 blocks cover it.
    let (mut h, row) = full_pool_with_pad_rows();
    assert!(admit_with_watermark(&mut h, 4, 0, RequestPriority::High));
    assert!(h.spare.is_empty());
    assert_eq!(h.store.len(), 1, "no prefix is evicted");
    assert!(h.preempted.is_empty(), "no row is preempted");
    assert!(h.is_active(row));
    h.release_store();
}

#[test]
fn chunk_reservation_takes_pad_row_blocks_before_evicting_or_preempting() {
    // Budget 8: decode row (2) + parked prefill (2) + cached prefix (2) + one
    // pad row (2). The chunk's 2 blocks come from the pad row alone.
    let mut h = Harness::new(8);
    let row = h.decoding(BLOCK);
    let chunked = park_chunked_prefill(&mut h, BLOCK, BLOCK);
    h.cache_prefix(BLOCK, 1);
    h.pad_row();
    assert_eq!(h.pool.free_paged_block_budget(), Some(0));

    let chunk = reserve_chunk_blocks(&mut h, chunked, BLOCK);
    assert!(chunk.fits);
    assert!(chunk.released_spare);
    assert_eq!((chunk.evicted, chunk.preempted), (0, 0));
    assert!(h.is_active(row));
    assert_eq!(h.store.len(), 1);
    h.append_all_layers(chunked, BLOCK).unwrap();
    h.release_store();
}

#[test]
fn admission_evicts_after_pad_rows_when_they_do_not_cover_the_need() {
    // Pad rows free 4 of the 6 blocks the request needs; the cold prefix
    // supplies the rest, and still no row is preempted.
    let (mut h, row) = full_pool_with_pad_rows();
    assert!(admit_with_watermark(&mut h, 6, 0, RequestPriority::High));
    assert!(h.spare.is_empty());
    assert_eq!(h.store.len(), 0, "the prefix is evicted after the pad rows");
    assert!(h.preempted.is_empty());
    assert!(h.is_active(row));
}

#[test]
fn reclaim_preempts_after_pad_rows_when_nothing_else_frees_enough() {
    // Budget 6: two boundary rows (2 each) and a pad row (2), nothing cached.
    // The pad row frees 2 of the 4 needed; one row is preempted for the rest.
    let mut h = Harness::new(6);
    let first = h.decoding(BLOCK);
    let second = h.decoding(BLOCK);
    h.pad_row();
    assert_eq!(h.free_blocks(), Some(0));

    let outcome = reclaim_blocks(&mut h, 4, 0, Some(RequestPriority::High), false);
    assert!(outcome.fits);
    assert!(outcome.released_spare);
    assert_eq!((outcome.evicted, outcome.preempted), (0, 1));
    assert_eq!(h.preempted, vec![second]);
    assert!(h.is_active(first));
    assert!(h.spare.is_empty());
}

/// Planned slabs of 3 rows on layer 0 and 32 on layer 1, which are the whole
/// slab budget (issue #4314). The block budget is never short.
fn harness_on_planned_slabs() -> Harness {
    let mut h = Harness::new(1000);
    h.pool
        .set_paged_layer_slab_blocks(Some(vec![3, 32]))
        .unwrap();
    h.pool
        .set_paged_slab_budget(Some(PagedSlabBudget {
            layer_block_bytes: vec![100, 1],
            max_bytes: 332,
        }))
        .unwrap();
    h
}

#[test]
fn decode_preempts_for_a_slab_row_the_block_budget_does_not_miss() {
    let mut h = harness_on_planned_slabs();
    let first = h.decoding(2 * BLOCK);
    let second = h.decoding(BLOCK);
    assert_eq!(h.free_blocks(), Some(994));
    let reservation = reserve_decode_blocks(&mut h, &[first, second], 1);
    assert_eq!(reservation.run, vec![first]);
    assert!(reservation.shed.is_empty() && reservation.deferred.is_empty());
    assert_eq!(h.preempted, vec![second]);
}

#[test]
fn a_row_without_a_slab_row_waits_only_while_something_else_holds_one() {
    for (parked, deferred) in [(false, false), (true, true)] {
        let mut h = harness_on_planned_slabs();
        let row = h.decoding(3 * BLOCK);
        if parked {
            h.reserved = 2;
        }
        let reservation = reserve_decode_blocks(&mut h, &[row], 1);
        assert!(reservation.run.is_empty());
        assert_eq!(reservation.deferred == vec![row], deferred);
        assert_eq!(reservation.shed == vec![row], !deferred);
        // The tick that only waits is not logged as a reclaim.
        assert!(!reservation.reclaim.unwrap().reclaimed());
    }
}

#[test]
fn admission_evicts_a_prefix_for_a_slab_row_and_then_waits() {
    let mut h = harness_on_planned_slabs();
    let queued = h.pool.allocate(&h.model).unwrap();
    h.cache_prefix(BLOCK, 1);
    h.decoding(BLOCK);
    let admit = |h: &mut Harness, blocks: usize| {
        admission_watermark::admit_with_watermark(
            h,
            |h| h.blocks_to_append(queued, blocks * BLOCK),
            RequestPriority::Normal,
        )
    };
    assert!(admit(&mut h, 2));
    assert_eq!(h.store.len(), 0);
    assert!(!admit(&mut h, 3));
    assert_eq!(h.active.len(), 1, "an equal-priority row is not preempted");
}
