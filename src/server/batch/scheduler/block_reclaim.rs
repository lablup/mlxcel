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

//! Paged KV block reclaim under a block budget (#122 b2, #1982).
//!
//! Prefill admission and the decode tick both need pool blocks that a
//! configured `--kv-cache-budget` may not have free. They share one reclaim
//! loop: evict cold prompt-cache prefixes (LRU) first, then preempt running
//! sequences. The loop and the decode-side reservation are written against the
//! small [`PagedBlockReclaimer`] trait so they can be exercised over a real
//! `CachePool` and `PromptCacheStore` without a loaded model.
//!
//! Decode needs this because a pool-backed paged write that cannot acquire a
//! block panics inside the model forward (`write_paged` expects the write to
//! succeed), so every block a tick will mint has to be reserved before the
//! forward runs.
//!
//! On planned slabs (Gemma 4) a block also needs a row in its layer's slab,
//! and a slab append past the byte budget is refused (#4314). A
//! [`PagedBlockNeed`] carries both demands and
//! [`PagedBlockReclaimer::has_room`] checks both, so a refused slab is reached
//! by neither. On every other pool the row part is empty.

use super::*;
use mlxcel_core::cache::PagedBlockNeed;
use mlxcel_core::prefill_plan::{PrefillCaps, PrefillChunk, PrefillInput, PrefillPlan};

/// The scheduler operations the block reclaim loop drives.
pub(super) trait PagedBlockReclaimer {
    /// Blocks the pool can still hand out before the budget is hit, before
    /// anything is set aside for a parked chunked prefill. `None` when
    /// unbounded.
    fn pool_free_blocks(&self) -> Option<usize>;
    /// Blocks still acquirable by anything other than the parked chunked
    /// prefill: [`Self::pool_free_blocks`] minus [`Self::reserved_blocks`],
    /// `None` when unbounded. Saturates at 0, so it cannot show how far the
    /// pool has fallen below the reservation; [`reserve_chunk_blocks`] reads
    /// the pool figure for that reason.
    fn free_blocks(&self) -> Option<usize> {
        self.pool_free_blocks()
            .map(|free| free.saturating_sub(self.reserved_blocks().blocks))
    }
    /// Whether the planned slabs can hold `need` next to every live block,
    /// before anything is set aside.
    fn rows_fit(&self, need: &PagedBlockNeed) -> bool;
    /// Whether `need` fits beyond everything set aside.
    fn has_room(&self, need: &PagedBlockNeed) -> bool {
        let free = self.pool_free_blocks();
        if free.is_none() && !need.needs_rows() {
            return true;
        }
        let reserved = self.reserved_blocks();
        free.is_none_or(|free| free.saturating_sub(reserved.blocks) >= need.blocks)
            && (!need.needs_rows() || self.rows_fit(&(reserved + need.clone())))
    }
    /// The slab-row half of [`Self::has_room`].
    fn has_row_room(&self, need: &PagedBlockNeed) -> bool {
        !need.needs_rows() || self.rows_fit(&(self.reserved_blocks() + need.clone()))
    }
    /// Release the blocks live sequences keep behind their sliding windows for
    /// a later prompt-cache hit (#3256). `false` when there were none.
    fn release_window_history(&mut self) -> bool {
        false
    }
    /// Whether work outside the active batch holds slab rows it will give up
    /// or that become preemptible, so a row short of one can wait.
    fn rows_held_elsewhere(&self) -> bool {
        !self.reserved_blocks().is_zero()
    }
    /// Evict the least recently used prompt-cache entry and return its pinned
    /// blocks to the pool. `false` when there was nothing to evict.
    fn evict_cold_prefix(&mut self) -> bool;
    /// Drop the cached prefix one queued (not yet admitted) request adopted at
    /// enqueue, so it re-prefills cold when admitted. Adoption pins the
    /// prefix's blocks, and once the prompt-cache entry is evicted those pins
    /// are the only owner, so neither eviction nor preemption can reach them.
    /// `false` when no queued request holds an adoption it can give up.
    fn drop_queued_prefix(&mut self) -> bool;
    /// Preempt one running sequence (it re-prefills on resume), restricted to
    /// rows of priority strictly below `below` when set. `false` when no
    /// eligible victim exists.
    fn preempt_one(&mut self, below: Option<RequestPriority>) -> bool;
    /// Number of sequences in the active decode batch.
    fn active_len(&self) -> usize;
    /// What appending `tokens` positions to every layer of `id` would take.
    fn blocks_to_append(&self, id: SequenceId, tokens: usize) -> PagedBlockNeed;
    /// Whether `id` is still in the active batch (a preemption removes it).
    fn is_active(&self, id: SequenceId) -> bool;
    /// Blocks [`Self::free_blocks`] sets aside for a parked chunked prefill.
    /// That prefill joins the batch (and becomes preemptible) once its last
    /// chunk runs, so a row short only by these blocks waits a tick instead of
    /// being shed.
    fn reserved_blocks(&self) -> PagedBlockNeed;
    /// Release blocks held by something no request needs, such as the decode
    /// pad rows a padded CUDA step keeps open (#3667). [`reclaim_blocks`]
    /// calls it before anything is evicted or preempted, so spare blocks are
    /// always the first to go. `true` when anything was released.
    fn release_spare_blocks(&mut self) -> bool {
        false
    }
    /// Give up the blocks set aside for one external prefix restore still in
    /// flight (issue #3699); its request then prefills from its local
    /// boundary. `true` when a reservation was released. Counted in
    /// [`Self::reserved_blocks`], so a view with nothing set aside keeps the
    /// default. On a decode node this also gives up the handoff import in
    /// progress, which holds its blocks already (issue #4353).
    fn cancel_pending_restore(&mut self) -> bool {
        false
    }
}

/// What one reclaim pass did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct ReclaimOutcome {
    /// `need` blocks are acquirable now.
    pub fits: bool,
    /// Spare blocks (decode pad rows) were released first.
    pub released_spare: bool,
    /// Blocks behind the sliding windows of live sequences were released.
    pub released_history: bool,
    /// Prompt-cache entries evicted.
    pub evicted: usize,
    /// Queued requests whose adopted prefix was dropped.
    pub dropped_adoptions: usize,
    /// Running sequences preempted.
    pub preempted: usize,
}

impl ReclaimOutcome {
    /// Whether anything was released, evicted, dropped or preempted.
    pub fn reclaimed(&self) -> bool {
        let taken = self.evicted + self.dropped_adoptions + self.preempted;
        self.released_spare || self.released_history || taken > 0
    }
}

/// Reclaim pool blocks until at least `need` are acquirable, or no further
/// reclamation is possible. `need` is read again before every check, because
/// reclaim can change it: releasing the window history takes blocks that the
/// next append would otherwise have released itself, and its need then grows
/// by as many.
///
/// Releases spare blocks first ([`PagedBlockReclaimer::release_spare_blocks`]), then evicts cold
/// prompt-cache prefixes, then
/// (when `drop_queued` is set) drops prefixes queued requests adopted, then
/// preempts running sequences while more than `preempt_floor` remain active.
/// The order is by what each step throws away: an unused cache entry, a
/// queued request's cache hit, a running request's work.
/// The scheduler picks preemption victims with
/// [`select_block_reclaim_victim_from`] (least progress first), so the row
/// closest to finishing is never the one discarded.
///
/// Prefill admission passes a floor of 0 (the admitted sequence is not in the
/// batch yet) and its own priority as `preempt_below`, so it only displaces
/// strictly lower-priority rows. Decode passes a floor of 1 and no priority
/// limit: the rows asking for blocks are themselves in the batch, and
/// preempting the last one to make room for itself would only re-prefill it
/// back to the same point. Decode and the chunk reservation set `drop_queued`
/// (the alternative is shedding or preempting); admission does not, since a
/// queued request can simply wait rather than cost another one its hit.
///
/// Used by: [`reserve_decode_blocks`], [`reserve_chunk_blocks`] and
/// `admission_watermark::admit_with_watermark`, the single choke point every
/// block reclaim goes through.
pub(super) fn reclaim_blocks<R: PagedBlockReclaimer + ?Sized>(
    r: &mut R,
    need: impl Fn(&R) -> PagedBlockNeed,
    preempt_floor: usize,
    preempt_below: Option<RequestPriority>,
    drop_queued: bool,
) -> ReclaimOutcome {
    let room = |r: &R| r.has_room(&need(r));
    let mut outcome = ReclaimOutcome::default();
    // 0. Release blocks nothing needs (decode pad rows, #3667). Every loop
    //    below rechecks the room, so this may leave nothing else to do.
    if !room(r) {
        outcome.released_spare = r.release_spare_blocks();
    }
    // 0b. Out of slab rows (#4314): drop what sliding layers keep behind their
    //     window. It only serves a possible later cache hit.
    if !r.has_row_room(&need(r)) {
        outcome.released_history = r.release_window_history();
    }
    // 1. Evict cold cross-request prefixes; releasing their pins frees blocks.
    while !room(r) && r.evict_cold_prefix() {
        outcome.evicted += 1;
    }
    // 1b. Give up blocks set aside for external prefix restores still in
    //     flight (issue #3699): a provisional reservation never outranks a
    //     decode row or a parked chunk. Admission (`drop_queued` unset) waits
    //     for the restore instead.
    while drop_queued && !room(r) && r.cancel_pending_restore() {}
    // 2. Drop queued requests' adopted prefixes (issue #2088).
    while drop_queued && !room(r) && r.drop_queued_prefix() {
        outcome.dropped_adoptions += 1;
        // The entry a dropped adoption came from may now be evictable.
        while !room(r) && r.evict_cold_prefix() {
            outcome.evicted += 1;
        }
    }
    // 3. Preempt running sequences (drop their KV; they re-prefill on resume).
    while !room(r) && r.active_len() > preempt_floor && r.preempt_one(preempt_below) {
        outcome.preempted += 1;
    }
    outcome.fits = room(r);
    outcome
}

/// Blocks a decode tick appending `tokens_per_row` positions to each of `ids`
/// will mint.
pub(super) fn decode_block_need<R: PagedBlockReclaimer + ?Sized>(
    r: &R,
    ids: &[SequenceId],
    tokens_per_row: usize,
) -> PagedBlockNeed {
    ids.iter()
        .map(|&id| r.blocks_to_append(id, tokens_per_row))
        .sum()
}

/// Outcome of reserving block budget for one decode tick.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct DecodeReservation {
    /// Rows that decode this tick, in the caller's order.
    pub run: Vec<SequenceId>,
    /// Rows that could not get their blocks even after reclaim; the caller
    /// finishes them with an error instead of running the forward.
    pub shed: Vec<SequenceId>,
    /// Rows that skip this tick: the pool could hold their blocks, but a
    /// parked chunked prefill has them set aside. They decode again once that
    /// prefill joins the batch and reclaim can preempt it.
    pub deferred: Vec<SequenceId>,
    /// The reclaim pass, when the pool did not already have room.
    pub reclaim: Option<ReclaimOutcome>,
}

/// Reserve the blocks a decode tick over `ids` will mint (#1982).
///
/// With room, returns `ids` unchanged and touches nothing. Otherwise runs the
/// shared [`reclaim_blocks`] loop with a preemption floor of 1, drops rows a
/// preemption removed, and, if the budget still cannot cover the remaining
/// rows, removes rows that need a new block (latest first) until it can. A
/// removed row is deferred to a later tick when the blocks it lacks are only
/// the ones set aside for a parked chunked prefill, and shed otherwise. Rows
/// that need no block always run.
pub(super) fn reserve_decode_blocks<R: PagedBlockReclaimer + ?Sized>(
    r: &mut R,
    ids: &[SequenceId],
    tokens_per_row: usize,
) -> DecodeReservation {
    let need = decode_block_need(r, ids, tokens_per_row);
    if r.has_room(&need) {
        return DecodeReservation {
            run: ids.to_vec(),
            ..DecodeReservation::default()
        };
    }
    let outcome = reclaim_blocks(
        r,
        |r| {
            need.clone()
                .at_least(decode_block_need(r, ids, tokens_per_row))
        },
        1,
        None,
        true,
    );
    let mut run: Vec<SequenceId> = ids.iter().copied().filter(|&id| r.is_active(id)).collect();
    let mut shed = Vec::new();
    let mut deferred = Vec::new();
    loop {
        let need = decode_block_need(r, &run, tokens_per_row);
        if r.has_room(&need) {
            break;
        }
        let free = r.free_blocks().unwrap_or(usize::MAX);
        let can_wait = need.blocks <= free.saturating_add(r.reserved_blocks().blocks)
            && (r.has_row_room(&need) || r.rows_held_elsewhere());
        match run
            .iter()
            .rposition(|&id| !r.blocks_to_append(id, tokens_per_row).is_zero())
        {
            Some(pos) if can_wait => deferred.push(run.remove(pos)),
            Some(pos) => shed.push(run.remove(pos)),
            None => break,
        }
    }
    DecodeReservation {
        run,
        shed,
        deferred,
        reclaim: Some(outcome),
    }
}

/// Views a reclaimer with nothing set aside, so [`reclaim_blocks`] measures
/// room against the pool figure. Used when the blocks being reserved are the
/// parked chunked prefill's own.
struct Unreserved<'a, R: ?Sized>(&'a mut R);

impl<R: PagedBlockReclaimer + ?Sized> PagedBlockReclaimer for Unreserved<'_, R> {
    fn pool_free_blocks(&self) -> Option<usize> {
        self.0.pool_free_blocks()
    }
    fn evict_cold_prefix(&mut self) -> bool {
        self.0.evict_cold_prefix()
    }
    fn drop_queued_prefix(&mut self) -> bool {
        self.0.drop_queued_prefix()
    }
    fn preempt_one(&mut self, below: Option<RequestPriority>) -> bool {
        self.0.preempt_one(below)
    }
    fn active_len(&self) -> usize {
        self.0.active_len()
    }
    fn rows_fit(&self, need: &PagedBlockNeed) -> bool {
        self.0.rows_fit(need)
    }
    fn release_window_history(&mut self) -> bool {
        self.0.release_window_history()
    }
    fn blocks_to_append(&self, id: SequenceId, tokens: usize) -> PagedBlockNeed {
        self.0.blocks_to_append(id, tokens)
    }
    fn is_active(&self, id: SequenceId) -> bool {
        self.0.is_active(id)
    }
    fn reserved_blocks(&self) -> PagedBlockNeed {
        PagedBlockNeed::default()
    }
    fn release_spare_blocks(&mut self) -> bool {
        self.0.release_spare_blocks()
    }
}

/// Reserve the blocks the parked chunked prefill `id` takes for its next
/// chunk of `write_len` positions, right before that chunk's forward (issue
/// #2088).
///
/// The chunk is otherwise protected only by the set-aside in
/// [`PagedBlockReclaimer::free_blocks`]. That figure saturates at 0, so once
/// the pool has fallen below the reservation (a decode row that needed no new
/// block still ran, a write the estimate undercounted, a padded chunk) every
/// other consumer sees "no room" and defers, but nothing restores the
/// reservation, and the chunk then hits an exhausted pool inside the forward.
/// This runs the shared reclaim loop against the pool figure: cold prefixes
/// first, then running rows with a preemption floor of 0 and no priority
/// limit. The chunk's admission already checked the whole prompt, so its
/// blocks are owed to it, and a lower floor is what keeps a single deferred
/// decode row and the chunk from waiting on each other forever.
pub(super) fn reserve_chunk_blocks<R: PagedBlockReclaimer + ?Sized>(
    r: &mut R,
    id: SequenceId,
    write_len: usize,
) -> ReclaimOutcome {
    let need = |r: &Unreserved<'_, R>| r.blocks_to_append(id, write_len);
    let mut view = Unreserved(r);
    if view.has_room(&need(&view)) {
        return ReclaimOutcome {
            fits: true,
            ..ReclaimOutcome::default()
        };
    }
    reclaim_blocks(&mut view, need, 0, None, true)
}

/// Charge `need` blocks against a batched-prefill window's remaining paged
/// budget. `room == None` means no budget is configured and always admits.
/// Returns `false`, leaving `room` untouched, when the row does not fit.
pub(super) fn take_paged_room(room: &mut Option<usize>, need: usize) -> bool {
    match room {
        None => true,
        Some(free) if need <= *free => {
            *free -= need;
            true
        }
        Some(_) => false,
    }
}

impl PagedBlockReclaimer for BatchScheduler {
    fn pool_free_blocks(&self) -> Option<usize> {
        self.engine.pool().free_paged_block_budget()
    }

    fn evict_cold_prefix(&mut self) -> bool {
        let Some(store) = self.prompt_cache.clone() else {
            return false;
        };
        if store.evict_one_lru() == 0 {
            return false;
        }
        self.drain_store_paged_releases();
        true
    }

    fn drop_queued_prefix(&mut self) -> bool {
        self.drop_queued_adoption()
    }

    fn preempt_one(&mut self, below: Option<RequestPriority>) -> bool {
        match select_block_reclaim_victim_from(self.active_batch.iter_sequences(), below) {
            Some(victim_id) => self.preempt_sequence(victim_id),
            None => false,
        }
    }

    fn active_len(&self) -> usize {
        self.active_batch.len()
    }

    fn rows_fit(&self, need: &PagedBlockNeed) -> bool {
        self.engine.pool().paged_slab_rows_fit(need)
    }

    fn release_window_history(&mut self) -> bool {
        // A prebuilt lookahead has appended a position it may take back.
        self.discard_lookahead();
        match self.engine.pool_mut().release_paged_window_history() {
            Ok(released) => released > 0,
            Err(err) => {
                tracing::warn!("could not release sliding-window history: {err}");
                false
            }
        }
    }

    fn rows_held_elsewhere(&self) -> bool {
        !self.reserved_blocks().is_zero()
            || self.chunked_prefill_seq.is_some()
            || self.speculative_slice.is_some()
            || !self.speculative_slice_backlog.is_empty()
    }

    fn blocks_to_append(&self, id: SequenceId, tokens: usize) -> PagedBlockNeed {
        self.engine.pool().paged_need_to_append(id, tokens)
    }

    fn is_active(&self, id: SequenceId) -> bool {
        self.active_batch.get(id).is_some()
    }

    fn reserved_blocks(&self) -> PagedBlockNeed {
        self.chunked_prefill_reserved_blocks()
            + self.external_prefix_reserved()
            + self.rope_reencode_reserved_blocks()
    }

    fn cancel_pending_restore(&mut self) -> bool {
        self.cancel_one_external_restore() || self.cancel_handoff_import()
    }

    fn release_spare_blocks(&mut self) -> bool {
        if self.decode_pad_rows.is_empty() {
            return false;
        }
        // A prebuilt lookahead ran its forward over the pad rows; every
        // reclaim caller tears it down already, so this is a no-op kept for
        // the invariant (#632).
        self.discard_lookahead();
        self.release_decode_pad_rows();
        true
    }
}

impl BatchScheduler {
    /// Blocks the parked chunked prefill still has to write. Its admission
    /// checked the whole prompt against the budget, but the blocks are only
    /// acquired chunk by chunk, so decode growth and later admissions between
    /// chunks must leave them free or the next chunk hits an exhausted pool.
    /// Counts the next chunk's tile padding too (issue #2088): a padded chunk
    /// writes its pad positions before trimming them, so a terminal chunk can
    /// mint a block the unpadded remainder would not.
    pub(super) fn chunked_prefill_reserved_blocks(&self) -> PagedBlockNeed {
        let Some(seq) = self.chunked_prefill_seq.as_ref() else {
            return PagedBlockNeed::default();
        };
        let (prompt_tokens, padded_tokens) =
            self.chunked_prefill_write_lengths(seq, self.chunked_prefill_reservation_chunk());
        let remaining = seq.prompt_tokens.len().saturating_sub(seq.prefill_offset);
        self.engine.pool().paged_need_to_append_in_pieces(
            seq.seq_id,
            remaining + (padded_tokens - prompt_tokens),
            padded_tokens,
        )
    }

    /// Prompt and padded write lengths of the pieces run together at the
    /// parked cursor. Both the KV fit check and the reservation use this
    /// geometry, including a second piece at a snapshot boundary (#3045).
    pub(super) fn chunked_prefill_write_lengths(
        &self,
        seq: &SequenceInfo,
        chunk: PrefillChunk,
    ) -> (usize, usize) {
        let input = if seq.vlm_embeddings.is_some() {
            PrefillInput::Embeddings {
                executor_pads: false,
            }
        } else {
            PrefillInput::Tokens
        };
        let caps =
            PrefillCaps::for_model(self.engine.model(), should_align_prefill()).with_input(input);
        let splits = self.snapshot_splits(seq);
        let next_piece = |cursor| {
            PrefillPlan::next_piece_at(
                seq.prompt_tokens.len(),
                seq.prefill_start_offset,
                splits,
                cursor,
                chunk,
                caps,
            )
        };
        let Some(piece) = next_piece(seq.prefill_offset) else {
            return (0, 0);
        };
        let mut prompt_tokens = piece.range.len();
        let mut padded_tokens = piece.padded_len;
        if splits.contains(piece.range.end)
            && let Some(follow) = next_piece(piece.range.end)
        {
            prompt_tokens += follow.range.len();
            padded_tokens += follow.padded_len;
        }
        (prompt_tokens, padded_tokens)
    }

    /// The chunk [`Self::chunked_prefill_reserved_blocks`] sizes the next
    /// piece with.
    ///
    /// Under a token budget a piece can be as long as the planner's ceiling,
    /// not the contended chunk (#3670), and is never grown by a folded tail.
    /// Otherwise this is the tick's chunk with its short-tail merge decision,
    /// so the padding counted is that of the piece the tick forwards: on
    /// Metal the merged piece, whose tile padding differs from the plain
    /// chunk's (#3052).
    pub(super) fn chunked_prefill_reservation_chunk(&self) -> PrefillChunk {
        if self.budget_engaged() {
            PrefillChunk::fixed(self.prefill_chunk_policy.alone)
        } else {
            self.prefill_chunk_for_tick()
        }
    }

    /// Whether the parked chunked prefill can take `need` from the pool now,
    /// its own set-aside included.
    pub(super) fn chunk_has_room(&self, need: &PagedBlockNeed) -> bool {
        self.pool_free_blocks()
            .is_none_or(|free| free >= need.blocks)
            && self.rows_fit(need)
    }

    /// Make room for the parked chunked prefill `seq_id` to write `write_len`
    /// positions without costing any request its work: release spare decode
    /// pad rows and evict cold prompt-cache prefixes, never preempt and never
    /// drop a queued request's adopted prefix. Reads the pool figure, since the parked
    /// prefill's own reservation is what it is reclaiming for. Used by the
    /// per-step token budget (#3670) before it shortens a continuation.
    pub(super) fn reclaim_chunk_blocks_without_preemption(
        &mut self,
        seq_id: SequenceId,
        write_len: usize,
    ) -> bool {
        if self.chunk_has_room(&self.blocks_to_append(seq_id, write_len)) {
            return true;
        }
        // Eviction changes nothing a prebuilt lookahead read, but releasing
        // pad rows does; the budgeted step has discarded it already, so this
        // keeps the #632 invariant explicit at no cost.
        self.discard_lookahead();
        let need = |s: &Unreserved<'_, Self>| s.blocks_to_append(seq_id, write_len);
        reclaim_blocks(&mut Unreserved(self), need, usize::MAX, None, false).fits
    }

    /// Make room for work that may also run later or another way, from what no
    /// request uses: spare pad rows, window history and cached prefixes.
    /// `false`, with nothing evicted, when all of that would not be enough.
    pub(super) fn reclaim_idle_blocks(&mut self, need: impl Fn(&Self) -> PagedBlockNeed) -> bool {
        let wanted = need(self);
        if self.has_room(&wanted) {
            return true;
        }
        let total = self.reserved_blocks() + wanted;
        if !self.engine.pool().paged_need_fits_beside_sequences(&total) {
            return false;
        }
        self.discard_lookahead();
        reclaim_blocks(self, need, usize::MAX, None, false).fits
    }

    /// Paged blocks acquirable without reclaim once the parked chunked
    /// prefill's remaining blocks are set aside, or `None` when no budget is
    /// configured or the pool does not exist yet. Every block-budget decision
    /// (prefill admission, decode reservation, lookahead prime) reads this
    /// rather than the raw pool figure (#1982).
    pub(super) fn available_paged_blocks(&self) -> Option<usize> {
        PagedBlockReclaimer::free_blocks(self)
    }

    /// Reserve the blocks the parked chunked prefill `seq_id` writes for a
    /// chunk of `write_len` positions, right before its forward (issue
    /// #2088). Returns whether the chunk may run.
    ///
    /// Every prefill piece passes here, so it also covers both ways a chunk
    /// runs beside a live decode batch: the `MLXCEL_MIXED_STEP` tick, where
    /// the decode step has just run and may have left the pool below the
    /// chunk's reservation, and the #1011 prefill grant. A no-op returning
    /// `true` when no budget is configured or the pool has room. Under
    /// pressure it tears down any prebuilt lookahead (preemption changes batch
    /// membership) and runs [`reserve_chunk_blocks`]. `false` means even
    /// preempting every running row and evicting every cold prefix left too
    /// few blocks; the caller fails the request instead of letting the forward
    /// hit an exhausted pool.
    pub(super) fn reserve_prefill_chunk_blocks(
        &mut self,
        seq_id: SequenceId,
        write_len: usize,
    ) -> bool {
        let need = self.blocks_to_append(seq_id, write_len);
        if self.chunk_has_room(&need) {
            return true;
        }
        let free_before = self.pool_free_blocks();
        self.discard_lookahead();
        let outcome = reserve_chunk_blocks(self, seq_id, write_len);
        tracing::info!(
            %seq_id,
            need = need.blocks,
            free_before = free_before.unwrap_or_default(),
            free_after = self.engine.pool().free_paged_block_budget().unwrap_or_default(),
            released_pad_rows = outcome.released_spare,
            released_window_history = outcome.released_history,
            evicted_prefixes = outcome.evicted,
            dropped_adoptions = outcome.dropped_adoptions,
            preempted = outcome.preempted,
            fits = outcome.fits,
            "Prefill reclaimed paged KV blocks"
        );
        outcome.fits
    }

    /// Whether the pool can take a speculative session on `seq` whose rounds
    /// write at most `round` positions. Its prompt and first round run with no
    /// scheduler tick in between, and with `whole` so does the rest of its
    /// generation. Evicts cold prefixes if that is what it takes and enough.
    /// `false` sends the request to classic decode, which reserves piece by
    /// piece.
    pub(super) fn speculative_start_fits(
        &mut self,
        seq: &SequenceInfo,
        round: usize,
        whole: bool,
    ) -> bool {
        let pool = self.engine.pool();
        let Some(total_blocks) = pool.paged_block_budget() else {
            return true;
        };
        let plan = self.prefill_plan_for_with_chunk(seq, self.speculative_prefill_chunk());
        let widest = plan.pieces().iter().map(|piece| piece.padded_len).max();
        let pads = plan
            .pieces()
            .iter()
            .map(|piece| piece.padded_len - piece.len())
            .max()
            .unwrap_or(0);
        // Generation ends at the context bound unless the context shifts. No
        // layer holds more than the whole budget, so counting further is idle.
        let bound = self.context_bound();
        let context = bound.max_kv_size.filter(|_| !bound.context_shift);
        let most = total_blocks.saturating_mul(pool.paged_block_size().unwrap_or(1));
        let end = |seq: &SequenceInfo| {
            let prompt = seq.prompt_tokens.len();
            let limit = context.unwrap_or(usize::MAX).min(most).max(prompt);
            prompt.saturating_add(seq.max_tokens).min(limit)
        };
        let prompt = seq.prompt_tokens.len();
        let extra = if whole {
            end(seq) - prompt + round
        } else {
            round
        };
        let piece = widest.unwrap_or(usize::MAX).max(extra);
        // A session cannot be preempted. Start one only if it and those in
        // flight can all finish; if no other is, also where classic decode,
        // whose steps are narrower than a round, could not finish either.
        let mut sessions = vec![(seq.seq_id, end(seq) + round, piece)];
        sessions.extend(self.speculative_slice_jobs().map(|job| {
            let round = job.max_round_positions();
            (job.seq.seq_id, end(&job.seq) + round, round)
        }));
        let classic = [(seq.seq_id, end(seq), self.largest_prefill_piece(seq))];
        let alone = sessions.len() == 1;
        if !pool.paged_slabs_could_hold(sessions)
            && (!alone || pool.paged_slabs_could_hold(classic))
        {
            return false;
        }
        // Retained window history can be released only between ticks.
        let max_piece = if pool.retains_sliding_history() {
            usize::MAX
        } else {
            piece
        };
        let total = prompt + pads + extra;
        self.reclaim_idle_blocks(|s| {
            let pool = s.engine.pool();
            let need = pool.paged_need_to_reach(seq.seq_id, total, max_piece);
            need.unwrap_or_default() + s.paged_admission_reserve().rows_only()
        })
    }

    /// Reserve the blocks one speculative round writes for `seq_id`, at most
    /// `tokens` positions, right before the round. `false` means the budget
    /// has no room even after reclaim, so the round must not run.
    pub(super) fn reserve_speculative_round_blocks(
        &mut self,
        seq_id: SequenceId,
        tokens: usize,
    ) -> bool {
        let need = |s: &Self| s.blocks_to_append(seq_id, tokens);
        if self.has_room(&need(self)) {
            return true;
        }
        self.discard_lookahead();
        reclaim_blocks(self, need, 0, None, true).fits
    }

    /// Whether a speculative round that found no KV room should be tried again
    /// later, `short_rounds` rounds in a row having found none before it. The
    /// parked chunked prefill advances every other tick and can be preempted
    /// once it decodes. Another slice job gives its rows up when it ends, and
    /// it can still end unless its own round was one of the short ones.
    pub(super) fn speculative_round_can_wait(&self, short_rounds: usize) -> bool {
        // The job asking has been taken out of the slot, so these are others.
        self.chunked_prefill_seq.is_some() || short_rounds < self.speculative_slice_jobs().count()
    }

    /// Reserve pool blocks for the decode tick over `seq_ids` (#1982). Returns
    /// `None` when every row may run, or `Some(rows)` with the rows that may.
    ///
    /// A no-op returning `None` when no budget is configured or the pool
    /// already has room. Under pressure it tears down any prebuilt lookahead
    /// (preemption changes batch membership, the #632 invalidation rule), runs
    /// the shared reclaim loop, and finishes any row that still cannot get a
    /// block with an error, so the forward never hits an exhausted pool.
    pub(super) fn reserve_decode_step_blocks(
        &mut self,
        seq_ids: &[SequenceId],
    ) -> Option<Vec<SequenceId>> {
        self.engine.pool().paged_block_budget()?;
        // A tick writes one position per row. The lookahead prime that may
        // follow a synchronous step writes one more; it is gated separately by
        // `prime_fits_block_budget`, so it never needs a reservation here.
        let tokens_per_row = 1;
        let need = decode_block_need(self, seq_ids, tokens_per_row);
        if self.has_room(&need) {
            return None;
        }
        let free_before = self.available_paged_blocks();
        // Under pressure the reclaim loop releases decode pad rows (#3667)
        // before it evicts any prefix or preempts any request.
        self.discard_lookahead();
        let reservation = reserve_decode_blocks(self, seq_ids, tokens_per_row);
        if let Some(outcome) = reservation.reclaim {
            // A deferred row comes back here every tick until it runs, so a
            // pass that changed nothing is not worth a line each time.
            if outcome.reclaimed() || !reservation.shed.is_empty() {
                tracing::info!(
                    need = need.blocks,
                    free_before = free_before.unwrap_or_default(),
                    free_after = self.available_paged_blocks().unwrap_or_default(),
                    released_pad_rows = outcome.released_spare,
                    released_window_history = outcome.released_history,
                    evicted_prefixes = outcome.evicted,
                    dropped_adoptions = outcome.dropped_adoptions,
                    preempted = outcome.preempted,
                    shed = reservation.shed.len(),
                    deferred = reservation.deferred.len(),
                    "Decode reclaimed paged KV blocks"
                );
            } else {
                tracing::debug!(
                    need = need.blocks,
                    deferred = reservation.deferred.len(),
                    "Decode rows wait for paged KV blocks"
                );
            }
        }
        for &id in &reservation.shed {
            let total = self.engine.pool().paged_block_budget().unwrap_or_default();
            Self::abort_sequence_with_error(
                self.active_batch.get_mut(id),
                "KV cache budget exhausted",
                &format!("no free block in the {total}-block KV cache budget to continue decoding"),
            );
        }
        Some(reservation.run)
    }

    /// Whether the pool can take the one speculative position a lookahead
    /// prime over `seq_ids` appends. A prime that would need a block the
    /// budget cannot give is skipped (the next tick runs synchronously and
    /// reserves through [`Self::reserve_decode_step_blocks`]), rather than
    /// reclaiming for speculative work.
    pub(super) fn prime_fits_block_budget(&self, seq_ids: &[SequenceId]) -> bool {
        self.has_room(&decode_block_need(self, seq_ids, 1))
    }
}

#[cfg(test)]
#[path = "block_reclaim_tests.rs"]
mod block_reclaim_tests;
