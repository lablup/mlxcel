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

//! Paged KV admission watermark (issue #2088).
//!
//! Under a tight `--kv-cache-budget`, admitting a prefill into exactly the
//! free blocks leaves the running rows no room to grow, so the next decode
//! ticks preempt them and they re-prefill. The watermark keeps a fraction of
//! the budget free at admission while a decode batch is live, trading a later
//! admission for fewer preemptions.

use super::block_reclaim::{PagedBlockReclaimer, reclaim_blocks};
use super::*;
use crate::server::batch::speculative_slice::{MtpSliceJob, SliceBacklogKind};
use mlxcel_core::cache::PagedBlockNeed;

/// Blocks the admission watermark keeps free: `fraction` of the `total`
/// budget, rounded up, but only while a decode batch is live. With no
/// running row there is no decode growth to protect, and holding headroom
/// back would wedge a request that fits the budget but not the budget minus
/// the watermark.
pub(super) fn admission_watermark_blocks(total: usize, fraction: f64, decode_live: bool) -> usize {
    if !decode_live || fraction <= 0.0 {
        return 0;
    }
    // `fraction` is clamped to `0.0..=MAX_KV_ADMISSION_WATERMARK`, so the
    // product fits `total`.
    ((total as f64) * fraction).ceil() as usize
}

/// Whether a prefill may be admitted now, `target` being the blocks it needs
/// plus those the watermark keeps free for decode growth (issue #2088). Admits
/// when the free blocks cover it; otherwise reclaims toward it (cold prefixes
/// first, then rows of strictly lower priority than `priority`) and admits only
/// if that much is free. `false` means the caller defers the request until
/// running rows finish.
pub(super) fn admit_with_watermark<R: PagedBlockReclaimer + ?Sized>(
    r: &mut R,
    target: impl Fn(&R) -> PagedBlockNeed,
    priority: RequestPriority,
) -> bool {
    if r.has_room(&target(r)) {
        return true;
    }
    reclaim_blocks(r, target, 0, Some(priority), false).fits
}

impl BatchScheduler {
    /// Blocks the admission watermark currently keeps free (issue #2088); 0
    /// without a budget or while no row is decoding.
    pub(super) fn paged_admission_headroom(&self) -> usize {
        self.engine.pool().paged_block_budget().map_or(0, |total| {
            admission_watermark_blocks(
                total,
                self.paged_admission_watermark,
                !self.active_batch.is_empty(),
            )
        })
    }

    /// [`Self::paged_admission_headroom`], plus on limited slabs one block of
    /// growth for each running row and one round for each speculative slice
    /// job (#4314). The watermark is a share of the whole budget and says
    /// nothing about the one slab that runs out first; admitting into its last
    /// rows would preempt a row on the next tick.
    pub(super) fn paged_admission_reserve(&self) -> PagedBlockNeed {
        let pool = self.engine.pool();
        let mut reserve = PagedBlockNeed::from(self.paged_admission_headroom());
        if pool.paged_slabs_limited() {
            let block = pool.paged_block_size().unwrap_or(1);
            for id in self.active_batch.sequence_ids() {
                reserve += &pool.paged_need_to_append(id, block).rows_only();
            }
            for job in self.speculative_slice_jobs() {
                let round = pool.paged_need_to_append(job.seq.seq_id, job.max_round_positions());
                reserve += &round.rows_only();
            }
        }
        reserve
    }

    /// Admit the prefill of `seq`, at most `max_piece` positions per forward,
    /// under the admission watermark, reclaiming if needed. Only strictly
    /// lower-priority rows may be preempted; an equal-priority request waits
    /// for running rows to finish instead. See [`admit_with_watermark`].
    pub(super) fn reclaim_paged_blocks(&mut self, seq: &SequenceInfo, max_piece: usize) -> bool {
        admit_with_watermark(
            self,
            |s| s.prefill_need(seq, max_piece) + s.paged_admission_reserve(),
            seq.priority,
        )
    }

    /// The speculative slice jobs in flight, active and parked. Requests still
    /// waiting for their first slice are not jobs.
    pub(super) fn speculative_slice_jobs(&self) -> impl Iterator<Item = &MtpSliceJob> {
        let parked = self.speculative_slice_backlog.iter();
        let parked = parked.filter_map(|entry| match &entry.kind {
            SliceBacklogKind::Parked(job) => Some(&**job),
            SliceBacklogKind::Waiter(_) => None,
        });
        self.speculative_slice.as_deref().into_iter().chain(parked)
    }
}
