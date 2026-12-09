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

//! Asynchronous restore of an external prefix (issue #3699, ADR 0011 "Read,
//! write and reclaim": Admission and Restore).
//!
//! Order of events for one request:
//!
//! 1. Admission probes the local prompt cache as it always did and builds the
//!    sequence on its local hit. That boundary is never given up.
//! 2. [`BatchScheduler::park_for_external_prefix`] asks whether the store
//!    could cover more block-aligned tokens than the local hit. If so it sets
//!    aside the destination pool blocks, submits a read tagged with a fresh
//!    request generation, and parks the sequence with a deadline. It never
//!    blocks.
//! 3. [`BatchScheduler::poll_external_prefix`], run once per scheduler loop
//!    turn, takes finished reads. A completion is matched by generation, so
//!    one whose request is gone attaches to nothing. The verified bytes are
//!    written into fresh pool blocks past the local hit, the writes are
//!    evaluated, and only then do the sequence's offsets move: the prefix is
//!    attached at this one boundary or not at all.
//! 4. On cancellation, deadline, corruption or lost capacity the reservation
//!    is dropped and the sequence is queued exactly as admission built it.
//!
//! An exact prompt hit keeps the scheduler's final-token rule: the attach
//! stops at `whole_prompt_reuse_cap`, floored to the pool block, so prefill
//! still forwards the last prompt token to produce a sampling logit.

use super::block_reclaim::reclaim_blocks;
use super::external_prefix::{ExternalPrefixRuntime, MAX_CHAIN_CHUNKS, ParkedRestore};
use super::prompt_cache::whole_prompt_reuse_cap;
use super::*;
use crate::distributed::external_prefix::metrics::{FallbackReason, RestoreFrontiers};
use crate::distributed::external_prefix::worker::{
    RestoreCompletion, RestoreRequest, RestoreStatus, StagedChunk,
};

/// Largest block-aligned prefix a request of `prompt_len` tokens may attach
/// from `covered` stored tokens.
pub(super) fn attachable_tokens(covered: usize, prompt_len: usize, block: usize) -> usize {
    let block = block.max(1);
    (whole_prompt_reuse_cap(covered.min(prompt_len), prompt_len) / block) * block
}

impl BatchScheduler {
    /// Park `seq` on an external restore when the store could extend its
    /// local hit. Returns the sequence back when it should be queued now.
    pub(super) fn park_for_external_prefix(&mut self, seq: SequenceInfo) -> Option<SequenceInfo> {
        let Some(state) = self.external_prefix.as_ref() else {
            return Some(seq);
        };
        let runtime = Arc::clone(&state.runtime);
        let parked = state.parked.len();
        let Some(plan) = self.external_restore_plan(&runtime, &seq) else {
            return Some(seq);
        };
        let fallback = |reason| runtime.metrics.record_fallback(reason);
        if parked >= runtime.config.max_pending_reads || self.prefill_queue.is_full() {
            fallback(FallbackReason::ReadBackpressure);
            return Some(seq);
        }
        // Destination capacity is set aside before any byte is read. Cold
        // local prefixes may be evicted for it (the request needs these
        // blocks whether it restores or prefills); nothing running is
        // preempted for a restore.
        let need = self
            .engine
            .pool()
            .paged_blocks_to_append(seq.seq_id, plan.max_end - plan.local_len);
        if !self.external_restore_room(need) {
            fallback(FallbackReason::NoCapacity);
            return Some(seq);
        }
        let generation = runtime.next_generation();
        let cancel = Arc::new(AtomicBool::new(false));
        let deadline = Instant::now() + runtime.config.restore_timeout;
        let request = RestoreRequest {
            generation,
            chain: plan.chain,
            first_chunk: plan.first_chunk,
            deadline,
            cancel: Arc::clone(&cancel),
        };
        if runtime.worker.submit_restore(request).is_err() {
            fallback(FallbackReason::ReadBackpressure);
            return Some(seq);
        }
        if let Some(state) = self.external_prefix.as_mut() {
            state.parked.push_back(ParkedRestore {
                generation,
                seq: Box::new(seq),
                deadline,
                cancel,
                local_len: plan.local_len,
                first_chunk: plan.first_chunk,
                reserved_blocks: need,
            });
        }
        self.publish_external_prefix_gauges();
        None
    }

    /// What to ask the store for `seq`, or `None` when the request is out of
    /// the tier's scope or the store cannot add anything to its local hit.
    fn external_restore_plan(
        &self,
        runtime: &ExternalPrefixRuntime,
        seq: &SequenceInfo,
    ) -> Option<RestorePlan> {
        // Text-only requests on the base adapter with a fixed position table.
        if seq.is_vlm_request() || !seq.audio.is_empty() || seq.lora_scales.is_some() {
            return None;
        }
        let ctx = self.prompt_cache_seq_ctx.get(&seq.seq_id)?;
        let prompt_len = seq.prompt_tokens.len();
        if ctx.lora_id.is_some()
            || ctx.mm_digest != crate::server::prompt_cache::MultimodalDigest::empty()
            || self.rope_regime_for(prompt_len).is_some()
            || !self.sequence_is_pool_backed(seq.seq_id)
        {
            return None;
        }
        // The local hit is what admission attached; a disagreement between
        // its two records means the cap backstop fired, so leave it alone.
        let local_len = seq.already_cached_tokens;
        if seq.prefill_start_offset != local_len {
            return None;
        }
        let chunk = runtime.chunk_tokens();
        let chunks = (prompt_len / chunk).min(MAX_CHAIN_CHUNKS);
        let max_end = attachable_tokens(chunks * chunk, prompt_len, runtime.block_tokens());
        // Ask only for useful additional coverage.
        if max_end <= local_len {
            return None;
        }
        let chain = runtime.chain(ctx, &seq.prompt_tokens, chunks).ok()?;
        Some(RestorePlan {
            chain,
            first_chunk: local_len / chunk,
            local_len,
            max_end,
        })
    }

    /// Whether every layer of `seq_id` keeps its K/V in the shared pool.
    pub(super) fn sequence_is_pool_backed(&self, seq_id: SequenceId) -> bool {
        self.engine.pool().get(seq_id).is_some_and(|set| {
            set.backend == SequenceStateBackend::PagedKvCache
                && !set.caches.is_empty()
                && set.caches.iter().all(|cache| cache.is_paged_backed())
        })
    }

    /// Whether `need` blocks are acquirable beyond every reservation, after
    /// evicting cold local prefixes if that is what it takes.
    fn external_restore_room(&mut self, need: usize) -> bool {
        if self
            .available_paged_blocks()
            .is_none_or(|free| free >= need)
        {
            return true;
        }
        reclaim_blocks(self, need, usize::MAX, None, false).fits
    }

    /// Take finished restores and expire parked ones. Called once per loop
    /// turn; a no-op costing one branch when the tier is off.
    pub(super) fn poll_external_prefix(&mut self) {
        let Some(state) = self.external_prefix.as_ref() else {
            return;
        };
        let runtime = Arc::clone(&state.runtime);
        for completion in runtime.worker.take_completions() {
            let parked = self.external_prefix.as_mut().and_then(|state| {
                let at = state
                    .parked
                    .iter()
                    .position(|p| p.generation == completion.generation)?;
                state.parked.remove(at)
            });
            match parked {
                Some(parked) => self.finish_external_restore(&runtime, parked, completion),
                // The request was cancelled, timed out or gave its
                // reservation up: the late completion attaches to nothing and
                // dropping it returns its staging.
                None => {
                    runtime
                        .metrics
                        .late_completions_total
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        let now = Instant::now();
        while let Some(at) = self.external_prefix.as_ref().and_then(|state| {
            state
                .parked
                .iter()
                .position(|p| p.seq.cancelled.load(Ordering::Relaxed) || now >= p.deadline)
        }) {
            let Some(parked) = self
                .external_prefix
                .as_mut()
                .and_then(|state| state.parked.remove(at))
            else {
                break;
            };
            let reason = if parked.seq.cancelled.load(Ordering::Relaxed) {
                FallbackReason::Cancelled
            } else {
                FallbackReason::Timeout
            };
            self.abandon_external_restore(&runtime, parked, reason);
        }
        self.publish_external_prefix_gauges();
    }

    /// Give up the newest parked restore's reservation so a decode row or a
    /// parked chunked prefill gets its blocks. `false` when none is parked.
    pub(super) fn cancel_one_external_restore(&mut self) -> bool {
        let Some(state) = self.external_prefix.as_mut() else {
            return false;
        };
        let runtime = Arc::clone(&state.runtime);
        let Some(parked) = state.parked.pop_back() else {
            return false;
        };
        self.abandon_external_restore(&runtime, parked, FallbackReason::CapacityLost);
        self.publish_external_prefix_gauges();
        true
    }

    /// Abandon every parked restore (shutdown): cancel the reads and queue
    /// the requests on their local boundary.
    pub(super) fn abandon_external_restores(&mut self) {
        while let Some(parked) = self
            .external_prefix
            .as_mut()
            .and_then(|state| state.parked.pop_front())
        {
            parked.cancel.store(true, Ordering::Relaxed);
            self.enqueue_built_sequence(*parked.seq);
        }
        self.publish_external_prefix_gauges();
    }

    /// Unwind a parked restore: stop the read, drop the reservation (the
    /// parked entry is already removed) and queue the request untouched.
    fn abandon_external_restore(
        &mut self,
        runtime: &ExternalPrefixRuntime,
        parked: ParkedRestore,
        reason: FallbackReason,
    ) {
        parked.cancel.store(true, Ordering::Relaxed);
        runtime.metrics.record_fallback(reason);
        tracing::debug!(
            generation = parked.generation,
            reason = reason.as_str(),
            local_tokens = parked.local_len,
            "external prefix restore abandoned; prefilling from the local boundary"
        );
        self.enqueue_built_sequence(*parked.seq);
    }

    fn finish_external_restore(
        &mut self,
        runtime: &ExternalPrefixRuntime,
        parked: ParkedRestore,
        completion: RestoreCompletion,
    ) {
        let chunk = runtime.chunk_tokens();
        let prompt_len = parked.seq.prompt_tokens.len();
        let verified = match completion.chunks.last() {
            Some(last) => (last.index + 1) * chunk,
            None => 0,
        };
        let mut frontiers = RestoreFrontiers {
            manifest: completion.manifest_chunks * chunk,
            verified,
            attached: parked.local_len,
            local_hit: parked.local_len,
            suffix: prompt_len - parked.local_len,
        };
        let reason = match completion.status {
            RestoreStatus::Ready => None,
            RestoreStatus::Miss => Some(FallbackReason::Miss),
            RestoreStatus::Cancelled => Some(FallbackReason::Cancelled),
            RestoreStatus::Expired => Some(FallbackReason::Timeout),
            RestoreStatus::StagingFull => Some(FallbackReason::StagingFull),
            RestoreStatus::Corrupt => Some(FallbackReason::Corrupt),
            RestoreStatus::StoreError => Some(FallbackReason::StoreError),
        };
        let target = attachable_tokens(verified, prompt_len, runtime.block_tokens());
        let reason = reason.or_else(|| {
            // The fetched chunks must start at or before the local boundary,
            // and reach past it, to be of any use.
            if parked.first_chunk * chunk > parked.local_len
                || completion
                    .chunks
                    .first()
                    .is_none_or(|first| first.index != parked.first_chunk)
            {
                Some(FallbackReason::LocalBoundaryMoved)
            } else if target <= parked.local_len {
                Some(FallbackReason::Miss)
            } else {
                None
            }
        });
        if let Some(reason) = reason {
            runtime.metrics.record_frontiers(frontiers);
            return self.abandon_external_restore(runtime, parked, reason);
        }
        let seq_id = parked.seq.seq_id;
        // The reservation was dropped with the parked entry; claim the blocks
        // for real now. A decode row may have taken them in the meantime.
        let need = self
            .engine
            .pool()
            .paged_blocks_to_append(seq_id, target - parked.local_len);
        if !self.external_restore_room(need) {
            runtime.metrics.record_frontiers(frontiers);
            return self.abandon_external_restore(runtime, parked, FallbackReason::CapacityLost);
        }
        let mut seq = *parked.seq;
        // The attach writes pool blocks, as this request's prefill would:
        // settle any prebuilt decode lookahead first, the way a prefill
        // action does (#632, #3669).
        self.prepare_admission();
        match self.attach_external_prefix(
            runtime,
            seq_id,
            parked.local_len,
            target,
            &completion.chunks,
        ) {
            Ok(()) => {
                seq.prefill_start_offset = target;
                seq.already_cached_tokens = target;
                frontiers.attached = target;
                frontiers.suffix = prompt_len - target;
                runtime.metrics.record_restore(frontiers);
                tracing::debug!(
                    seq_id = %seq_id,
                    generation = parked.generation,
                    manifest_tokens = frontiers.manifest,
                    verified_tokens = frontiers.verified,
                    attached_tokens = frontiers.attached,
                    local_tokens = frontiers.local_hit,
                    suffix_tokens = frontiers.suffix,
                    "external prefix attached"
                );
            }
            Err(err) => {
                // A failed write may have left the layers at different
                // lengths, so not even the local boundary is trustworthy:
                // start the request cold on a fresh slot.
                tracing::warn!(
                    seq_id = %seq_id,
                    "external prefix attach failed ({err}); prefilling cold"
                );
                runtime.metrics.record_frontiers(frontiers);
                runtime
                    .metrics
                    .record_fallback(FallbackReason::AttachFailed);
                if !self.rebind_sequence_cold(&mut seq) {
                    return;
                }
            }
        }
        // The staged bytes were copied into the pool (or abandoned); staging
        // is returned here, when the completion drops.
        drop(completion);
        self.enqueue_built_sequence(seq);
    }

    /// Release `seq`'s cache slot and give it a fresh one with nothing
    /// attached. Returns `false` when the request had to be failed.
    fn rebind_sequence_cold(&mut self, seq: &mut SequenceInfo) -> bool {
        let old_id = seq.seq_id;
        let reasoning_effort = self.engine.model().sequence_reasoning_effort(old_id);
        let ctx = self.prompt_cache_seq_ctx.remove(&old_id);
        self.release_sequence_caches(old_id);
        let new_id = match self.allocate_sequence_state() {
            Ok(id) => id,
            Err(err) => {
                let _ = seq.response_tx.send(GenerateEvent::Error(format!(
                    "Server busy: re-allocation after a failed prefix restore failed: {err}"
                )));
                return false;
            }
        };
        if let Err(err) = self
            .engine
            .model()
            .set_sequence_reasoning_effort(Some(new_id), reasoning_effort.as_deref())
        {
            tracing::warn!("failed restore: reasoning effort not carried over: {err}");
        }
        if let Some(mut ctx) = ctx {
            ctx.snapshot_lineage = Default::default();
            self.prompt_cache_seq_ctx.insert(new_id, ctx);
            self.install_sliding_anchors(new_id, seq.prompt_tokens.len());
        }
        seq.seq_id = new_id;
        seq.prefill_offset = 0;
        seq.prefill_start_offset = 0;
        seq.already_cached_tokens = 0;
        true
    }

    /// Write the verified K/V of tokens `[from, to)` into `seq_id`'s pool
    /// blocks and evaluate the writes.
    ///
    /// Every size is checked against the layout before the first write, the
    /// append returns an error instead of panicking, and the caller only
    /// moves the sequence's offsets after this returns `Ok`.
    fn attach_external_prefix(
        &mut self,
        runtime: &ExternalPrefixRuntime,
        seq_id: SequenceId,
        from: usize,
        to: usize,
        chunks: &[StagedChunk],
    ) -> Result<(), String> {
        let layout = runtime.layout;
        let (chunk, heads, dim) = (
            layout.chunk_tokens as usize,
            layout.kv_heads as usize,
            layout.head_dim as usize,
        );
        let layers = layout.layers as usize;
        let row = heads * dim * 2;
        let half = chunk * row;
        let first = chunks.first().ok_or("no staged chunk")?.index;
        for (offset, staged) in chunks.iter().enumerate() {
            if staged.index != first + offset
                || staged.shards.len() != layers
                || staged.shards.iter().any(|shard| shard.len() != 2 * half)
            {
                return Err("staged chunk does not match the layout".to_string());
            }
        }
        if from < first * chunk || to > (first + chunks.len()) * chunk || from >= to {
            return Err(format!("staged chunks do not cover [{from}, {to})"));
        }
        if !self.sequence_is_pool_backed(seq_id) {
            return Err("the sequence is not pool backed".to_string());
        }
        let live = self
            .engine
            .pool()
            .get_paged_state(seq_id)
            .map(|state| state.layers.iter().map(|l| l.len).collect::<Vec<_>>())
            .unwrap_or_default();
        if live.len() != layers || live.iter().any(|len| *len != from) {
            return Err(format!(
                "the sequence does not end at the local boundary {from}"
            ));
        }
        let tokens = to - from;
        let shape = [tokens as i32, heads as i32, dim as i32];
        let sdpa = [1, heads as i32, tokens as i32, dim as i32];
        let mut bytes = Vec::with_capacity(tokens * row);
        for layer in 0..layers {
            // Payload layout is [K/V, token, head, head_dim]: K rows first,
            // then V rows, one `row` per token.
            let mut tensor = |side: usize| {
                bytes.clear();
                for (offset, staged) in chunks.iter().enumerate() {
                    let start = (first + offset) * chunk;
                    let (lo, hi) = (from.max(start), to.min(start + chunk));
                    if lo < hi {
                        let base = side * half;
                        bytes.extend_from_slice(
                            &staged.shards[layer]
                                [base + (lo - start) * row..base + (hi - start) * row],
                        );
                    }
                }
                let flat = mlxcel_core::from_bytes(&bytes, &shape, runtime.dtype);
                let swapped = mlxcel_core::transpose_axes(&flat, &[1, 0, 2]);
                mlxcel_core::reshape(&swapped, &sdpa)
            };
            let keys = tensor(0);
            let values = tensor(1);
            let caches = self
                .engine
                .pool_mut()
                .get_caches_mut(seq_id)
                .ok_or("the sequence vanished")?;
            caches
                .get_mut(layer)
                .ok_or("layer out of range")?
                .try_append_paged(&keys, &values)?;
        }
        self.fence_external_attach(seq_id, from, to)
    }

    /// Evaluate the pool writes of `[from, to)` so no lazy graph still reads
    /// the staged bytes when staging is returned.
    fn fence_external_attach(
        &self,
        seq_id: SequenceId,
        from: usize,
        to: usize,
    ) -> Result<(), String> {
        let pool = self.engine.pool();
        let state = pool
            .get_paged_state(seq_id)
            .ok_or("the sequence vanished")?;
        let blocks = pool.paged_pool_ref().ok_or("no paged pool")?;
        let block = state.block_size.max(1);
        for (layer_idx, layer) in state.layers.iter().enumerate() {
            if layer.len != to {
                return Err(format!(
                    "layer {layer_idx} holds {} tokens after the attach, expected {to}",
                    layer.len
                ));
            }
            for abs_block in [from / block, (to - 1) / block] {
                let id = layer.block_at(abs_block).ok_or("attached block missing")?;
                let (keys, values) = blocks.read_block_contents(id, layer_idx)?;
                mlxcel_core::try_eval(&keys).map_err(|err| err.to_string())?;
                mlxcel_core::try_eval(&values).map_err(|err| err.to_string())?;
            }
        }
        Ok(())
    }
}

struct RestorePlan {
    chain: Vec<crate::distributed::external_prefix::codec::ChunkSpec>,
    first_chunk: usize,
    local_len: usize,
    max_end: usize,
}
