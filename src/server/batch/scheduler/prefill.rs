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

use super::block_reclaim::take_paged_room;
use super::planned_prefill::{PieceFailure, prefill_piece_failure};
use super::*;
use mlxcel_core::prefill_plan::PrefillPlan;
use mlxcel_core::prefill_span::PrefillSpan;

/// What [`BatchScheduler::admit_queue_head`] did with the queue head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeadAdmission {
    /// The queue was empty.
    Empty,
    /// The head's prefill ran (fully, or its first chunk with the rest
    /// parked), or a speculative burst took it.
    Started,
    /// The head was dropped: cancelled, rejected by a memory gate, or failed
    /// to start.
    Dropped,
    /// The paged block-budget gate re-queued the head for a later tick, or
    /// rejected it because it can never fit.
    Deferred,
}

impl BatchScheduler {
    // ------------------------------------------------------------------
    // Prefill execution (chunked or full)
    // ------------------------------------------------------------------

    /// Write `snapshot` into the runtime-LoRA handles when it differs from
    /// what is applied (#1439). `None` (a sequence admitted without a
    /// snapshot, e.g. a disaggregated handoff) resolves to the server
    /// default at application time. A no-op without runtime-LoRA state.
    pub(crate) fn ensure_lora_applied(&mut self, snapshot: Option<&Arc<Vec<f32>>>) {
        let Some(set) = &self.lora_runtime else {
            return;
        };
        let desired: Arc<Vec<f32>> = match snapshot {
            Some(scales) => scales.clone(),
            None => Arc::new(set.server_scales()),
        };
        if self
            .lora_applied
            .as_ref()
            .is_some_and(|applied| **applied == *desired)
        {
            return;
        }
        tracing::debug!("runtime lora: applying snapshot {:?}", desired);
        set.apply_scales(&desired);
        self.lora_applied = Some(desired);
    }

    /// Whether `seq` may run concurrently with the active batch under the
    /// b10621 lora batching rule (`can_batch_with` requires equal adapter
    /// sets): true when the batch is empty, there is no runtime-LoRA state,
    /// or the snapshots match (#1439).
    pub(crate) fn lora_compatible_with_active(&self, seq_lora: Option<&Arc<Vec<f32>>>) -> bool {
        if self.lora_runtime.is_none() || self.active_batch.is_empty() {
            return true;
        }
        let active = self
            .active_batch
            .iter_sequences()
            .next()
            .and_then(|seq| seq.lora_scales.as_ref());
        batched_window_admits_lora(true, active, seq_lora)
    }

    /// Announce, for the duration of the returned guard, how many positions the
    /// sequence whose prefill is about to run will span.
    ///
    /// A model that picks its RoPE frequency table from the length of the whole
    /// prompt (Phi-3 / Phi-4 LongRoPE) cannot get that from one forward's own
    /// `(cache_offset, seq_len)`, because the scheduler reaches the model with
    /// only a piece of the prompt in three separate ways: a `--prefill-chunk-size`
    /// chunk, the history-boundary segment the plan splits off (issue #1143),
    /// and the suffix left after a prompt-cache hit. Each of those pieces
    /// would resolve the table on its own
    /// and a prompt that straddles the threshold would end up with keys built
    /// from two tables in one cache.
    ///
    /// Every scheduler entry point that runs prefill work for one sequence calls
    /// this first, so the announcement covers every forward that entry point can
    /// reach, and it is scoped to the call so it cannot outlive the tick and be
    /// read by another sequence's decode step. Decode paths deliberately do not
    /// announce: there the pass's own offset is the position. See
    /// [`mlxcel_core::prefill_span`].
    ///
    /// Used by: `run_prefill_piece`, `run_embedding_prefill`
    pub(super) fn announce_prefill_span(&self, seq: &SequenceInfo) -> PrefillSpan {
        mlxcel_core::prefill_span::announce(seq.prompt_tokens.len() as i32)
    }

    /// Prefill a sequence. If `prefill_chunk_size > 0` and the prompt
    /// exceeds one chunk, the prefill is split across multiple ticks with
    /// decode interleaving.
    pub(super) fn execute_prefill(&mut self, _action_id: SequenceId) {
        // Resume a chunked prefill already in progress?
        if self.chunked_prefill_seq.is_some() {
            self.continue_chunked_prefill();
            return;
        }

        // Request memory admission needs the preceding single-slot work to
        // finish, even if preemption was configured. Never sample a transient
        // active-request baseline or admit alongside a parked decode graph.
        if self.request_memory_policy_enabled() && !self.active_batch.is_empty() {
            let ids = self.active_batch.sequence_ids();
            self.execute_decode_step(&ids);
            return;
        }

        // Preemption: if batch is full and preemption is enabled, evict
        // a lower-priority sequence to make room.
        if self.active_batch.is_full() && self.enable_preemption && !self.try_evict_for_preemption()
        {
            // Cannot evict -- skip prefill this tick
            return;
        }

        // b10621's lora batching rule (#1439, upstream `can_batch_with`):
        // a request whose adapter-scale snapshot differs from the active
        // batch's must not join it. Run a decode step instead so the tick
        // makes progress and the batch drains toward admitting the head.
        if let Some(head_lora) = self.prefill_queue.peek_lora_scales()
            && !self.lora_compatible_with_active(head_lora.as_ref())
        {
            tracing::debug!(
                "runtime lora: deferring prefill of a mismatched-snapshot head ({:?})",
                head_lora
            );
            let ids = self.active_batch.sequence_ids();
            if !ids.is_empty() {
                self.execute_decode_step(&ids);
            }
            return;
        }

        if self.admit_queue_head() == HeadAdmission::Deferred {
            // A deferred head waits for running rows to free blocks, so
            // the tick must advance them: `decide_action` keeps choosing
            // Prefill while the queue is non-empty, and without this decode
            // step the deferral spins without ever freeing a block (#1982).
            let ids = self.active_batch.sequence_ids();
            if !ids.is_empty() {
                self.execute_decode_step(&ids);
            }
        }
    }

    /// Dequeue the queue head and run its admission and prefill: the shared
    /// budget and request-memory gates, the paged block-budget gate, the
    /// speculative burst, and the planned prefill (issue #3670 split this out
    /// of [`Self::execute_prefill`] so the budgeted step can admit without the
    /// decode fallbacks the classic tick runs on a deferral).
    ///
    /// Used by: `execute_prefill`, `execute_budgeted_step`
    pub(super) fn admit_queue_head(&mut self) -> HeadAdmission {
        let seq = match self.prefill_queue.dequeue() {
            Some(s) => s,
            None => return HeadAdmission::Empty,
        };
        if seq.images.is_empty()
            && seq.audio.is_empty()
            && !self.shared_budget_admits_prompt(seq.prompt_tokens.len())
        {
            Self::send_shared_budget_rejection(
                &seq.response_tx,
                seq.prompt_tokens.len(),
                self.shared_kv_budget(),
            );
            self.prompt_cache_seq_ctx.remove(&seq.seq_id);
            self.release_sequence_caches(seq.seq_id);
            return HeadAdmission::Dropped;
        }

        if seq.cancelled.load(Ordering::Acquire) {
            self.prompt_cache_seq_ctx.remove(&seq.seq_id);
            self.release_sequence_caches(seq.seq_id);
            return HeadAdmission::Dropped;
        }
        if let Err(rejection) = self.check_request_memory(&seq) {
            let _ = seq
                .response_tx
                .send(GenerateEvent::RequestMemoryRejected(rejection));
            self.prompt_cache_seq_ctx.remove(&seq.seq_id);
            self.release_sequence_caches(seq.seq_id);
            return HeadAdmission::Dropped;
        }
        // Provider-held HTTP admission waiters may now commit SSE headers.
        // Non-target requests ignore this event and retain their previous path.
        if matches!(self.engine.model(), LoadedModel::NemotronH(_))
            && seq.response_tx.send(GenerateEvent::Admitted).is_err()
        {
            self.prompt_cache_seq_ctx.remove(&seq.seq_id);
            self.release_sequence_caches(seq.seq_id);
            return HeadAdmission::Dropped;
        }

        // #122 b2: paged KV block-budget admission gate. Opt-in — a no-op
        // unless a budget is configured (`free_paged_block_budget()` is `None`
        // otherwise). When the sequence would not fit, this evicts cold
        // prompt-cache prefixes, then preempts running sequences, and as a last
        // resort re-queues the sequence for a later tick (or rejects it if it
        // can never fit the whole budget). Returning `None` means the sequence
        // was deferred or rejected and this tick is done.
        let seq = match self.admit_paged_prefill(seq) {
            Some(s) => s,
            // Deferred (re-queued) or rejected; the caller decides whether
            // the tick advances the decode batch instead.
            None => return HeadAdmission::Deferred,
        };

        // speculative-decoding burst path.
        //
        // Why: the existing speculative round loops
        // (`MtpGenerator::generate`, `DFlashGenerator::run`, plus their
        // batched B>1 peers) are self-contained drive loops that own
        // prefill + decode + finish in a single function call. Folding
        // them into the scheduler's tick-based decode_single_step would
        // require refactoring every generator into a per-tick step API —
        // a much larger and riskier change. Instead, we run the entire
        // speculative request lifecycle as one "burst" right at prefill
        // time, bypassing the standard prefill → finish_prefill →
        // active_batch → decode pipeline. The classic non-speculative
        // path is bit-exact preserved (the gate's per-sequence
        // preconditions also include: no multimodal payload / VLM
        // embeddings, no structured output, no adopted prompt-cache
        // prefix — see
        // `speculative_burst::should_burst_for_sequence`).
        //
        // adds the B>1 batched burst: when `max_batch_size >
        // 1` and the dequeued head sequence is speculative-eligible, the
        // scheduler collects an equal-prompt-length window of additional
        // eligible requests and drives them all through the batched
        // round-loop driver in one tick. A window of size 1 falls back
        // to the B=1 burst.
        // Apply this request's runtime-LoRA snapshot before any forward it
        // triggers, the speculative burst's self-contained lifecycle
        // included (#1439).
        self.ensure_lora_applied(seq.lora_scales.as_ref());
        let seq = match self.try_speculative_burst(seq) {
            // Burst (B=1 or batched) handled the request(s) end-to-end,
            // or the scheduler took ownership of the sequence as a
            // slice-slot grant waiter (issue #746).
            None => return HeadAdmission::Started,
            // Burst declined; route the returned head sequence through
            // the classic prefill path. Any sibling rows that were
            // collected into a declined window were re-routed by
            // `try_speculative_burst` already.
            Some(rejected_seq) => rejected_seq,
        };

        let mut seq = seq;
        if let Err(err) = Self::begin_prefill(&mut seq) {
            tracing::error!("State transition error: {err}");
            self.abort_sequence(seq, &err);
            return HeadAdmission::Dropped;
        }

        // The plan decides between one forward and a piece per tick. VLM image
        // requests carry pre-merged input embeddings spanning the full
        // (unpadded) prompt length and are consumed whole by
        // `forward_with_embeddings`, so their plan is always a single piece
        // and they always take the full-prefill path, mirroring the batched
        // dispatch which already forces VLM requests to `execute_full_prefill`.
        self.run_planned_prefill(seq);
        HeadAdmission::Started
    }

    /// Attempt to handle the dequeued head sequence through the
    /// speculative-decoding burst path (B=1 / batched B>1).
    ///
    /// Returns:
    /// - `None` — a burst (B=1 or batched) handled the request(s)
    ///   end-to-end. The caller must `return` immediately; the
    ///   sequence(s) are already finalized and their caches released.
    /// - `Some(seq)` — the burst declined (or the head was not
    ///   speculative-eligible). The caller routes `seq` through the
    ///   classic prefill path. If a batched window had been collected
    ///   and then declined, the sibling rows were re-enqueued onto the
    ///   prefill queue here so they retry on the next tick.
    ///
    /// ## Batched-window collection
    ///
    /// When `max_batch_size > 1` and the head is speculative-eligible,
    /// this method drains an *equal-prompt-length* window of additional
    /// eligible requests from the front of the head's priority lane (via
    /// [`super::queue::PrefillQueue::drain_matching_window`]). The
    /// batched MTP target adapter requires a rectangular `[B, L]`
    /// prefill, and equal-length prompts make the batched prefill
    /// byte-identical to B separate B=1 prefills (acceptance item 1). The window also requires matching `max_tokens` and
    /// sampling config so the single per-window sampler / budget the
    /// batched round loop takes is correct for every row. B > 1 also
    /// applies [`crate::server::batch::speculative_burst::can_join_batched_burst_window`]
    /// so requests that need payloads unsupported by the batched round
    /// loops (currently logprobs) stay on the B = 1 burst path. A window
    /// that collapses to size 1 falls back to the B=1 burst.
    /// Whether to run the B=1 MTP burst for the next singleton request.
    ///
    /// Routes through the adaptive policy (issue #333) when one is attached: it
    /// forces MTP on while profiling, then returns its settled verdict. Without
    /// a policy (adaptive disabled) this is the pre-#333 static per-hardware
    /// gate ([`crate::server::batch::speculative_burst::mtp_b1_burst_enabled`]), which reads
    /// `MLXCEL_ENABLE_MTP_B1`, the hardware default, and whether the target's
    /// verify block runs the measured fully batched plan (issues #3929 and
    /// #3960). A cheap read with
    /// no per-token cost.
    pub(super) fn mtp_b1_should_run(&self) -> bool {
        match &self.mtp_policy {
            Some(policy) => policy.should_attempt_b1(),
            None => {
                let verify_batches_weight_reads = match &self.speculative_dispatch {
                    crate::server::SpeculativeDispatch::Mtp { block_size, .. } => {
                        crate::server::batch::speculative_burst::mtp_verify_batches_weight_reads(
                            self.engine.model(),
                            *block_size as usize,
                        )
                    }
                    _ => false,
                };
                crate::server::batch::speculative_burst::mtp_b1_burst_enabled(
                    self.engine.model().supports_batching(),
                    verify_batches_weight_reads,
                )
            }
        }
    }

    /// Whether `seq`, arriving while the speculative slice slot is busy,
    /// can be parked as a slot-grant waiter (issue #746) instead of
    /// falling back to classic decode.
    ///
    /// Re-applies the request-independent gates
    /// [`Self::start_mtp_slice_b1`] applies, so a parked waiter's later
    /// promotion is expected to succeed: MTP dispatch with the tick slice
    /// enabled, a usable block size, a Gemma 4 family target, a
    /// non-degenerate adopted prefix, and a B=1 verdict from the adaptive
    /// policy (`seq` already passed `should_burst_for_sequence` at the
    /// caller). Anything else keeps the pre-#746 classic fallback. The one
    /// gate that can drift while the request waits, the adaptive policy's
    /// B=1 verdict, is re-checked explicitly at promotion time
    /// ([`Self::promote_next_speculative_grantee`]); a then-declined
    /// waiter routes to classic prefill
    /// ([`Self::route_declined_slice_waiter_to_classic`]).
    pub(super) fn can_wait_for_slice_grant(&self, seq: &SequenceInfo) -> bool {
        let block_size = match &self.speculative_dispatch {
            crate::server::SpeculativeDispatch::Mtp { block_size, .. } => *block_size as usize,
            _ => return false,
        };
        block_size >= 2
            && crate::server::batch::speculative_slice::mtp_tick_slice_enabled()
            && crate::server::batch::speculative_burst::mtp_capable_target(
                self.engine.model(),
                block_size,
            )
            && !seq.prompt_tokens.is_empty()
            && crate::server::batch::speculative_burst::mtp_prefill_suffix_start(
                seq.prefill_start_offset,
                seq.prompt_tokens.len(),
            )
            .is_some()
            && self.mtp_b1_should_run()
    }

    /// #715: whether the head-of-queue prompt is short enough to enter the
    /// batched-prefill path under the padded-token budget.
    ///
    /// A batched cohort pads every row to the window's longest prompt `L`, so
    /// the head can only ever join a `>= 2`-row batch when `2 * head_len` stays
    /// within the budget. When it cannot (or the queue is empty), batching
    /// would collapse to a single-row unchunked `[L, L]` forward, so the head
    /// is instead routed to the normal chunk-aware single-sequence path. `0`
    /// (uncapped) always admits.
    pub(super) fn batched_prefill_admits_head(&self) -> bool {
        // #1439: a head whose runtime-LoRA snapshot differs from the active
        // batch's cannot join it at all, batched or not. Refusing here routes
        // the tick to `execute_prefill`, which owns the defer-and-decode path
        // that drains the batch until the head can be admitted.
        if let Some(head_lora) = self.prefill_queue.peek_lora_scales()
            && !self.lora_compatible_with_active(head_lora.as_ref())
        {
            return false;
        }
        // The batched path runs no paged block-budget admission of its own, so
        // a head that does not fit the free budget takes `execute_prefill`,
        // whose `admit_paged_prefill` reclaims, defers, or rejects it (#1982).
        if let (Some(head_len), Some(room)) = (
            self.prefill_queue.peek_prompt_len(),
            self.paged_prefill_room(),
        ) && self.estimate_prefill_blocks(head_len) > room
        {
            return false;
        }
        let budget = self.max_batch_prefill_tokens;
        if budget == 0 {
            return true;
        }
        match self.prefill_queue.peek_prompt_len() {
            Some(head_len) => head_len.saturating_mul(2) <= budget,
            None => false,
        }
    }

    /// Batched prefill: drain up to `max_batch_prefill` requests from the
    /// prefill queue and process eligible cold text rows in a single forward
    /// pass.
    ///
    /// The drained window can mix requests the padded batched path supports
    /// (cold text: zero KV-history offset, no custom embeddings) with requests
    /// it does not (adopted prompt-cache prefixes, VLM / custom embeddings).
    /// #332: instead of falling the whole window back to sequential prefill
    /// when it contains one incompatible request, the window is split into
    /// cohorts ([`plan_prefill_cohorts`]). Cold cohorts run batched; everything
    /// else takes the offset-aware single-sequence path. Cohorts are dispatched
    /// in window order, and the queue dequeues in priority order, so request
    /// priority / FIFO fairness is preserved across cohort boundaries.
    pub(super) fn execute_batched_prefill(&mut self) {
        self.execute_batched_prefill_rows(self.max_batch_prefill);
    }

    /// [`Self::execute_batched_prefill`] draining at most `max_rows` requests
    /// (issue #3670: the budgeted step caps the window at the prompts its
    /// token budget planned to admit whole).
    pub(super) fn execute_batched_prefill_rows(&mut self, max_rows: usize) {
        let batch_size = self
            .max_batch_prefill
            .min(max_rows)
            .min(self.prefill_queue.len());

        // Collect up to `batch_size` requests from the queue. The queue
        // dequeues in priority order (high lane, then normal, then low; FIFO
        // within a lane), so `seqs` is already in priority order.
        //
        // #715: the drain is also bounded by the padded-token budget
        // (`max_batch_prefill_tokens`). Because the padded batched path pads
        // every row to the window's longest prompt `L`, the drained window
        // costs `rows * L` padded tokens and materializes an `O(rows * L^2)`
        // FP32 mask. Draining stops before a row that would push `rows * L`
        // past the budget; the remaining rows stay queued and are prefilled on
        // a later tick (short ones re-batch, long ones take the chunked
        // single-sequence path). The head row is always taken so the drain
        // makes forward progress; the dispatch-time guard
        // ([`Self::batched_prefill_admits_head`]) has already kept a head too
        // long to batch out of this path entirely.
        let budget = self.max_batch_prefill_tokens;
        // #1439: b10621's `can_batch_with` requires an equal adapter set, and
        // a padded batched forward runs every row under one set of shared
        // scale handles, so the window stops at the first row whose snapshot
        // differs from the head's. Those rows stay queued and prefill on a
        // later tick under their own snapshot; without this the second
        // request's adapters would silently serve the first one's output.
        let head_lora: Option<Arc<Vec<f32>>> = self.prefill_queue.peek_lora_scales().flatten();
        let lora_partitioned = self.lora_runtime.is_some();
        let mut seqs: Vec<SequenceInfo> = Vec::with_capacity(batch_size);
        let mut window_max_len = 0usize;
        // Paged block budget still free for this window (#1982). Each row pins
        // its prompt's blocks, so the drain stops before a row that would not
        // fit; it stays queued and is admitted (with reclaim) on a later tick.
        // `batched_prefill_admits_head` already routed a head that does not
        // fit to the single-sequence admission path.
        let mut paged_room = self.paged_prefill_room();
        while seqs.len() < batch_size {
            let Some(next_len) = self.prefill_queue.peek_prompt_len() else {
                break;
            };
            if !batched_window_admits(seqs.len(), window_max_len, next_len, budget) {
                break;
            }
            if !take_paged_room(&mut paged_room, self.estimate_prefill_blocks(next_len)) {
                break;
            }
            let next_lora = self.prefill_queue.peek_lora_scales().flatten();
            if !batched_window_admits_lora(lora_partitioned, head_lora.as_ref(), next_lora.as_ref())
            {
                break;
            }
            let Some(seq) = self.prefill_queue.dequeue() else {
                break;
            };
            window_max_len = window_max_len.max(seq.prompt_tokens.len());
            seqs.push(seq);
        }

        if seqs.is_empty() {
            return;
        }

        // Classify each row, then plan cohorts. A row is "cold" only when it
        // has no VLM / custom embeddings AND no adopted prompt-cache prefix.
        // That is exactly the precondition the padded batched path assumes (a
        // zero cache offset for every row), so the planner's guarantee that a
        // BatchedCold cohort holds only cold rows is what keeps cache offsets
        // correct: an adopted prefix can never be folded into a batch and have
        // its KV resumed at the wrong position.
        let can_batch = self.engine.model().supports_batched_prefill();
        let can_pad = self.engine.model().supports_padded_cohort_prefill();
        let rows: Vec<PrefillRow> = seqs
            .iter()
            .map(|s| PrefillRow {
                is_cold: s.vlm_embeddings.is_none() && s.prefill_start_offset == 0,
                prompt_len: s.prompt_tokens.len(),
            })
            .collect();
        let plan = plan_prefill_cohorts(&rows, can_batch, can_pad);

        // Move sequences into index-addressable slots so each cohort can take
        // ownership of exactly its members. Dispatching cohorts in plan order
        // reproduces window (priority) order across the cohort boundaries.
        let mut slots: Vec<Option<SequenceInfo>> = seqs.into_iter().map(Some).collect();
        // Every row in the window shares `head_lora` (the drain above kept it
        // that way), so one application covers every cohort's forwards,
        // batched and sequential alike (#1439).
        self.ensure_lora_applied(head_lora.as_ref());
        for cohort in plan {
            match cohort.kind {
                // Behavior note (#332): a cold row that previously fell back to
                // *sequential* prefill (because the collected window held an
                // incompatible sibling) now runs batched here. A padded batched
                // forward (B > 1) is not bitwise-identical to single-sequence
                // prefill on Metal, so such a row's greedy decode can differ
                // from its old sequential output by an early near-tie token flip
                // (the documented #203 / #325 / #326 jitter class). That is the
                // intended effect of cohort splitting, not a correctness
                // regression: the guarantee is that a cohort-split cold row
                // decodes identically to the same row in an all-cold batched
                // window of the same composition (pinned by
                // scheduler_cohort_parity_tests).
                PrefillCohortKind::BatchedCold => {
                    let remaining_capacity = self
                        .active_batch
                        .max_size()
                        .saturating_sub(self.active_batch.len());
                    if remaining_capacity == 0 {
                        self.requeue_prefill_window_front(&mut slots);
                        return;
                    }
                    let group: Vec<SequenceInfo> = cohort
                        .members
                        .iter()
                        .take(remaining_capacity)
                        .filter_map(|&i| slots[i].take())
                        .collect();
                    if cohort.members.len() > remaining_capacity {
                        self.requeue_prefill_window_front(&mut slots);
                    }
                    self.run_padded_batched_prefill(group);
                    if cohort.members.len() > remaining_capacity {
                        return;
                    }
                }
                PrefillCohortKind::Sequential => {
                    for &i in &cohort.members {
                        if self.active_batch.is_full() {
                            self.requeue_prefill_window_front(&mut slots);
                            return;
                        }
                        let Some(mut seq) = slots[i].take() else {
                            continue;
                        };
                        if let Err(err) = Self::begin_prefill(&mut seq) {
                            tracing::error!("Batched prefill state transition error: {err}");
                            self.abort_sequence(seq, &err);
                            continue;
                        }
                        self.execute_full_prefill(seq);
                    }
                }
            }
        }
    }

    /// Return an already-drained prefill window to the front of the queue.
    ///
    /// Batched prefill drains optimistically, then cohort planning can route
    /// VLM/adopted rows through the sequential prefill path. If earlier rows in
    /// the same window filled the decode batch (for example `--parallel 1` with
    /// two concurrent image requests), the untouched rows must wait for a later
    /// tick instead of being prefilled into a nonexistent reserved slot.
    pub(super) fn requeue_prefill_window_front(&mut self, slots: &mut [Option<SequenceInfo>]) {
        let mut remaining: Vec<SequenceInfo> = slots.iter_mut().filter_map(Option::take).collect();
        for seq in remaining.drain(..).rev() {
            if let Err(rejected) = self.prefill_queue.enqueue_front(seq) {
                self.prompt_cache_seq_ctx.remove(&rejected.seq_id);
                self.release_sequence_caches(rejected.seq_id);
                let _ = rejected.response_tx.send(GenerateEvent::Error(
                    "Server busy: prefill queue full".to_string(),
                ));
            }
        }
    }

    /// Run a single padded batched prefill over a cohort of cold text rows.
    ///
    /// Every sequence in `seqs` must be cold (zero KV-history offset, no custom
    /// embeddings); [`plan_prefill_cohorts`] guarantees this, so the pipeline
    /// below can assume a zero cache offset for every row. Sequences are padded
    /// to the longest prompt in the cohort (aligned to a 32-token tile on M5+),
    /// each with a per-sequence causal + padding mask, and run in one forward
    /// pass. On any error the affected sequences fall back to the
    /// single-sequence prefill path so no request is lost.
    pub(super) fn run_padded_batched_prefill(&mut self, mut seqs: Vec<SequenceInfo>) {
        // Defensive: the planner only emits BatchedCold cohorts of >= 2 rows,
        // but keep the empty / single cases correct if called directly.
        if seqs.is_empty() {
            return;
        }
        if seqs.len() == 1 {
            let mut seq = seqs.remove(0);
            if let Err(err) = Self::begin_prefill(&mut seq) {
                tracing::error!("Batched prefill state transition error: {err}");
                self.abort_sequence(seq, &err);
                return;
            }
            self.execute_full_prefill(seq);
            return;
        }

        // Transition all sequences to Prefilling up front so every fallback
        // below routes through `execute_full_prefill` from the correct state.
        for seq in &mut seqs {
            if let Err(err) = Self::begin_prefill(seq) {
                tracing::error!("Batched prefill state transition error: {err}");
            }
        }

        let b = seqs.len();
        let max_len = seqs.iter().map(|s| s.prompt_tokens.len()).max().unwrap();
        let can_pad_prefill = self.engine.model().supports_padded_cohort_prefill();
        if !can_pad_prefill && seqs.iter().any(|s| s.prompt_tokens.len() != max_len) {
            // Should not happen for a planner-approved cohort (it only batches
            // equal-length rows on equal-length-only models), but stay safe.
            tracing::debug!(
                "batched prefill: cohort fell back to sequential (model requires equal prompt lengths)"
            );
            for seq in seqs {
                self.execute_full_prefill(seq);
            }
            return;
        }

        let padded_len = self.batched_prefill_padded_len(max_len);

        tracing::debug!("batched prefill: {} requests, padded to {}", b, padded_len);

        // Build padded input: [B, padded_len]
        let mut flat_tokens: Vec<i32> = Vec::with_capacity(b * padded_len);
        for seq in &seqs {
            let tokens = &seq.prompt_tokens;
            flat_tokens.extend_from_slice(tokens);
            // Pad with 0 to padded_len
            flat_tokens.extend(std::iter::repeat_n(0, padded_len - tokens.len()));
        }
        let input = mlxcel_core::from_slice_i32(&flat_tokens, &[b as i32, padded_len as i32]);

        // Build per-sequence attention masks and collect cache pointers.
        // Each mask has shape [padded_len, padded_len]. Stacking on axis 0
        // produces [B, padded_len, padded_len], which model batched-prefill
        // paths slice per sequence into [padded_len, padded_len].
        // A family whose causal prefill is exact for right-padded rows
        // (`supports_maskless_padded_prefill`) takes no mask: the pads come
        // after every real token, so no real query attends one, and their K/V
        // are rewound below.
        let stacked_mask = if seqs.iter().any(|s| s.prompt_tokens.len() != padded_len)
            && !self.engine.model().supports_maskless_padded_prefill()
        {
            let mut batch_masks: Vec<UniquePtr<mlxcel_core::MlxArray>> = Vec::with_capacity(b);
            for seq in &seqs {
                let actual = seq.prompt_tokens.len() as i32;
                let padded = padded_len as i32;
                let mask = create_padded_prefill_mask(actual, padded, 0);
                batch_masks.push(mask);
            }
            Some(mlxcel_core::stack_owned(&batch_masks, 0))
        } else {
            None
        };

        let batch_ids: Vec<SequenceId> = seqs.iter().map(|seq| seq.seq_id).collect();

        // Prefill, and deliberately NOT covered by `announce_prefill_span`: this
        // pass starts at offset 0 and spans `padded_len`, the longest row, so a
        // whole-prompt RoPE table already resolves correctly from the pass
        // itself for that row. One announcement is a scalar and cannot say
        // anything different for the shorter rows, which share this cohort's
        // decision the same way they already share its padded mask geometry.
        // A cohort can only straddle a table threshold when chunking is off or
        // its chunk exceeds the threshold, since any longer prompt takes the
        // chunked path instead. See `mlxcel_core::prefill_span`.
        // A sliding-window cache keeps only the window plus
        // `FIRST_FILL_REWIND_SLACK` positions of a first fill (#3062). A row
        // shorter than the cohort is rewound by the whole length difference
        // below, so a cohort with such a row stores its first fills in full.
        let max_pad = seqs
            .iter()
            .map(|s| padded_len - s.prompt_tokens.len())
            .max()
            .unwrap_or(0);
        // Each row samples its last real token, so a family that can return
        // those rows alone skips the LM head over the rest of the prompt.
        let row_last_pos: Option<Vec<usize>> =
            self.engine.model().supports_cohort_last_row().then(|| {
                seqs.iter()
                    .map(|s| s.prompt_tokens.len().saturating_sub(1))
                    .collect()
            });
        // Single batched forward pass: [B, padded_len] → [B, padded_len, vocab],
        // or [B, 1, vocab] when `row_last_pos` is honoured.
        let cohort_logits = {
            let _full_first_fill = (max_pad > mlxcel_core::cache::FIRST_FILL_REWIND_SLACK as usize)
                .then(mlxcel_core::cache::FullFirstFillScope::enter);
            self.engine.prefill_cohort(
                &batch_ids,
                &input,
                stacked_mask.as_deref(),
                row_last_pos.as_deref(),
            )
        };
        let raw_logits = match cohort_logits {
            Ok(logits) => logits,
            Err(EngineError::Forward(msg)) => {
                // #2727: the model failed the cohort's forward before any
                // row advanced; the per-row fallback would only run the
                // same forward once more per row. Fail every row with the
                // model's message instead.
                tracing::warn!(
                    rows = seqs.len(),
                    error = %msg,
                    "batched prefill forward failed; failing its rows"
                );
                for seq in seqs {
                    self.abort_sequence(seq, &msg);
                }
                return;
            }
            Err(err) => {
                tracing::warn!("batched prefill: {err}, falling back");
                // Re-queue all sequences for sequential processing.
                for seq in seqs {
                    self.execute_full_prefill(seq);
                }
                return;
            }
        };

        // #822: force-evaluate the cohort's prefill graph through the fallible
        // boundary. This single eval covers the whole batch, so an MLX C++ throw
        // (graph-cache abort, allocation failure) fails every sequence in this
        // cohort with the error instead of aborting the process.
        // The cohort's pool writes are queued behind the logits first, so
        // their encoding overlaps the forward instead of following the draw.
        let evaluated = self
            .engine
            .queue_prefill_and_pool_writes(&raw_logits)
            .and_then(|()| mlxcel_core::try_eval(&raw_logits).map_err(|e| e.to_string()));
        if let Err(msg) = self.record_eval_outcome(evaluated) {
            for seq in seqs {
                self.abort_sequence(seq, &msg);
            }
            self.eval_failures_exhausted();
            return;
        }
        mlxcel_core::memory::clear_cache_between_steps();

        // Process per-sequence results; the first tokens are drawn together
        // afterwards (`finish_cohort_prefill`).
        let mut ready = Vec::with_capacity(seqs.len());
        for (i, mut seq) in seqs.into_iter().enumerate() {
            let actual_len = seq.prompt_tokens.len();
            let padded = padded_len;

            // Extract logits at the last real token position: index
            // [i, actual_len-1, :], or [i, 0, :] when the model returned only
            // that row.
            let shape = mlxcel_core::array_shape(&raw_logits);
            let vocab = shape[2];
            let last_pos = if shape[1] == 1 {
                0
            } else {
                actual_len as i32 - 1
            };
            let seq_logits = mlxcel_core::slice(
                &raw_logits,
                &[i as i32, last_pos, 0],
                &[i as i32 + 1, last_pos + 1, vocab],
            );

            // Trim padding positions from this sequence's KV cache (and, for a
            // model-owned family, from the model's own state) so that the
            // decode phase starts with the correct cache offset.
            let excess = (padded - actual_len) as i32;
            if excess > 0
                && self.engine.is_open(seq.seq_id)
                && let Err(err) = self.engine.trim_padding(seq.seq_id, excess)
            {
                self.abort_sequence(seq, &err.to_string());
                continue;
            }

            self.sync_sequence_storage(seq.seq_id);

            seq.prefill_offset = actual_len;
            self.batch_observability.record_prefill_start(actual_len);

            let eos_tokens = merged_eos_token_ids(
                self.engine.model().eos_token_ids(),
                &seq.sampling.stop_token_ids,
            );
            let needs_history = seq.sampling.needs_token_history();
            let token_history = initial_token_history(&seq.prompt_tokens, needs_history);

            Self::prepare_prefill_row(&mut seq, eos_tokens, token_history, needs_history);
            ready.push((seq, seq_logits));
        }
        self.finish_cohort_prefill(ready);
    }

    /// Draw and finish a prefill cohort's first tokens. When every row can
    /// share one fused draw, the cohort samples once over `[B, vocab]` and
    /// reads back once, as a decode step does, instead of building, running
    /// and reading one draw per row: about 0.7 ms of host time per row with
    /// the GPU idle, 105 ms of a 5.5 s window for Gemma 4 31B at c=64 on a
    /// B200. Rows then finish in order exactly as one at a time.
    ///
    /// The cohort stays on the per-row draw when a row carries a seed (#347:
    /// the fused draw spends one RNG key for all rows, so a seeded row's token
    /// would depend on its siblings), when a shared KV budget is configured
    /// (its check admits rows in order before each draw), or when the rows do
    /// not share fused parameters ([`step_rows::fused_gate`]).
    fn finish_cohort_prefill(
        &mut self,
        mut ready: Vec<(SequenceInfo, UniquePtr<mlxcel_core::MlxArray>)>,
    ) {
        let fused = ready.len() > 1
            && self.shared_kv_budget.is_none()
            && ready.iter().all(|(seq, _)| seq.sampling.seed.is_none())
            && mlxcel_core::engine::shared_fused_params(
                ready
                    .iter()
                    .map(|(seq, _)| Some(step_rows::fused_gate(seq))),
            )
            .is_some();
        if !fused {
            for (seq, logits) in ready {
                self.finish_prepared_prefill(seq, logits, None);
            }
            return;
        }
        let stacked = {
            let parts: Vec<&mlxcel_core::MlxArray> =
                ready.iter().map(|(_, logits)| &**logits).collect();
            mlxcel_core::concatenate_many(&parts, 0)
        };
        let context = self.context_bound();
        let outcomes = {
            let mut rows: Vec<_> = ready
                .iter_mut()
                .map(|(seq, _)| step_rows::step_row(seq, &self.tokenizer, context, true))
                .collect();
            self.engine.complete_prefill_rows(&stacked, &mut rows)
        };
        for ((seq, logits), outcome) in ready.into_iter().zip(outcomes) {
            self.finish_prepared_prefill(seq, logits, Some(outcome));
        }
    }

    /// Full-prompt prefill: every piece of the plan in this call, with each
    /// segment one forward (no chunking).
    ///
    /// When `seq.prefill_start_offset > 0`, a prompt-cache hit has installed
    /// the first `prefill_start_offset` tokens of KV state on this sequence
    /// and only the suffix is fed to the model. A snapshot family's chat
    /// prompt is split at its history boundary (issue #1143) and the model
    /// state snapshotted there before the suffix runs. The VLM-prefix path
    /// deliberately opts out of cache adoption at the enqueue site, so the
    /// embedding branch never has to mix the two.
    ///
    /// Also the fallback of every batched-window row that cannot run in a
    /// cohort, which is why it never parks a sequence: a window may hold
    /// several such rows and there is one continuation slot.
    pub(super) fn execute_full_prefill(&mut self, mut seq: SequenceInfo) {
        let plan = self.prefill_plan_for_with_chunk(&seq, 0);
        // `cached` reports the ADOPTED prefix only; `start` carries the real
        // cursor and `boundary` the split, if any.
        let _span = tracing::info_span!(
            "prefill",
            seq_id = %seq.seq_id,
            prompt_len = seq.prompt_tokens.len(),
            cached = seq.already_cached_tokens,
            start = seq.prefill_start_offset,
            boundary = plan.boundary(),
        )
        .entered();
        // Only the suffix enters the prefill counters: the first
        // `prefill_start_offset` tokens were resolved from the adopted
        // detached cache with zero model work.
        self.batch_observability
            .record_prefill_start(plan.forwarded_len());

        // Non-batching models use internal RefCell caches that are shared
        // across all sequences.  Reset them now (at prefill time) rather
        // than at enqueue time so that queued requests don't corrupt an
        // in-flight generation, and remember who holds them so the release
        // of this sequence frees them.
        self.reset_model_owned_slot_for(seq.seq_id);

        let eos_tokens = merged_eos_token_ids(
            self.engine.model().eos_token_ids(),
            &seq.sampling.stop_token_ids,
        );
        let needs_history = seq.sampling.needs_token_history();
        let token_history = initial_token_history(&seq.prompt_tokens, needs_history);
        seq.prefill_offset = plan.adopted();

        let logits = if seq.vlm_embeddings.is_some() {
            match self.run_embedding_prefill(&mut seq, &plan) {
                Ok(logits) => logits,
                Err(failure) => {
                    self.fail_prefill_piece(seq, failure);
                    return;
                }
            }
        } else {
            match self.run_prefill_pieces(&mut seq, &plan, true, false) {
                Ok(logits) => logits,
                Err(failure) => {
                    self.fail_prefill_piece(seq, failure);
                    return;
                }
            }
        };

        mlxcel_core::memory::clear_cache_between_steps();
        self.finish_prefill(seq, logits, eos_tokens, token_history, needs_history);
    }

    /// The one piece of an embedding-input plan: VLM image requests inject
    /// pre-merged input embeddings at the real (unpadded) sequence length and
    /// run through `forward_with_embeddings`. The plan never pads them
    /// (NA-tile alignment pads only the token-id vector and would hand the
    /// model a padded mask that cannot broadcast against the unpadded
    /// embeddings) and never chunks them, so the text backbone builds a causal
    /// mask sized to the embeddings, matching the CLI generate path.
    fn run_embedding_prefill(
        &mut self,
        seq: &mut SequenceInfo,
        plan: &PrefillPlan,
    ) -> Result<UniquePtr<mlxcel_core::MlxArray>, PieceFailure> {
        let _span = self.announce_prefill_span(seq);
        let piece = plan
            .pieces()
            .first()
            .ok_or_else(|| PieceFailure::Abort("Prefill had no suffix tokens to process".into()))?;
        debug_assert!(plan.is_single_pass() && !piece.is_padded());
        let embeddings = seq
            .vlm_embeddings
            .as_ref()
            .ok_or_else(|| PieceFailure::Abort("embedding prefill without embeddings".into()))?;
        let (input_embeds, caller_mask) = prepared_embedding_refs(embeddings)
            .map_err(|err| PieceFailure::Abort(err.to_string()))?;
        let tokens = &seq.prompt_tokens[piece.range.clone()];
        let input = mlxcel_core::from_slice_i32(tokens, &[1, piece.len() as i32]);
        // #822: the engine force-evaluates the logits and reports the
        // fallible outcome; it is recorded against the health counter here.
        let outcome = self
            .engine
            .prefill(&PrefillStep {
                seq_id: seq.seq_id,
                input: &input,
                embeddings: Some(input_embeds),
                mask: caller_mask,
                last_pos: piece.last_real_pos(),
                trim_excess: 0,
                eval: true,
            })
            .map_err(prefill_piece_failure)?;
        self.record_eval_outcome(outcome.eval)
            .map_err(PieceFailure::EvalFailed)?;
        self.sync_sequence_storage(seq.seq_id);
        // H2: enforce the `--max-kv-size` cap at the end of the prefill before
        // the sequence transitions to decode.
        self.enforce_max_kv_size_for(seq.seq_id, seq.retention);
        seq.prefill_offset = piece.range.end;
        Ok(outcome.logits)
    }

    /// Complete a prefill (full or chunked): sample the first token,
    /// handle EOS, and either finish immediately or move to the active
    /// decode batch.
    pub(super) fn finish_prefill(
        &mut self,
        mut seq: SequenceInfo,
        logits: UniquePtr<mlxcel_core::MlxArray>,
        eos_tokens: Vec<i32>,
        token_history: Vec<i32>,
        needs_history: bool,
    ) {
        Self::prepare_prefill_row(&mut seq, eos_tokens, token_history, needs_history);
        self.finish_prepared_prefill(seq, logits, None);
    }

    /// The first half of [`Self::finish_prefill`]: store the row's merged EOS
    /// and token history for its first draw.
    fn prepare_prefill_row(
        seq: &mut SequenceInfo,
        eos_tokens: Vec<i32>,
        token_history: Vec<i32>,
        needs_history: bool,
    ) {
        // Store merged EOS and token history on the sequence: the engine's row
        // reads them for the first draw and the finish step, and
        // `decode_single_step` reuses them without per-step reconstruction.
        seq.merged_eos = eos_tokens;
        seq.token_history = token_history;
        // The finish step records the first token in the history exactly when
        // the sampler reads one, the same rule the caller built it under.
        debug_assert_eq!(needs_history, seq.sampling.needs_token_history());
    }

    /// The rest of [`Self::finish_prefill`] for a prepared row. `drawn` is the
    /// row's first-token outcome when the caller already sampled it with the
    /// rest of its cohort ([`Self::finish_cohort_prefill`]); otherwise the row
    /// draws here.
    fn finish_prepared_prefill(
        &mut self,
        mut seq: SequenceInfo,
        logits: UniquePtr<mlxcel_core::MlxArray>,
        drawn: Option<mlxcel_core::engine::RowOutcome>,
    ) {
        // The first token takes the engine's per-row chain (#2169, #2168),
        // under the same state rule as every decode step: the sequence's
        // `RowSampler` already holds the state a penalty, mirostat or
        // adaptive-p config needs, so the first token updates it too. The
        // structured-output mask runs on the prefill logits before the chain,
        // so the very first emitted token already conforms to the schema; the
        // matcher then advances with the pre-override token. The
        // thinking-budget override applies to the first token too: Qwen3 chat
        // templates prime `<think>\n`, so it is already inside the reasoning
        // block when `enter_block_on_start == true`. The row stamps the
        // first-token time once the emitted token is known, and the finish
        // step then runs on it: EOS (not pushed), push and history, the stop
        // matcher (a short stop string can complete on this very token, and
        // then its text is never emitted), a generation bound
        // (`t_max_predict_ms: 0` with a newline in the first token, #1477),
        // the structured stop, `max_tokens`, the context bound (a prompt
        // admitted just under the KV bound can leave no room for a second
        // token, #1472) and loop detection.
        //
        // The shared logical KV budget is checked first: the sequence is not
        // yet in the active batch, so the prompt plus its first token count as
        // this tick's additional tokens, and a request that cannot fit them
        // finishes with `Length` before any token is drawn (the draw it used
        // to make here was discarded unseen).
        if !self.shared_budget_has_prefill_first_token_room(seq.prompt_tokens.len()) {
            seq.retention.context_exhausted = true;
            if let Err(err) = seq
                .state
                .transition_to(SequenceState::Finished(FinishReason::Length))
            {
                tracing::error!("State transition error: {err}");
            }
            let cached = seq.already_cached_tokens;
            let result = seq.take_generation_result(&self.tokenizer, cached, None);
            let _ = seq.response_tx.send(GenerateEvent::Done(result));
            self.prompt_cache_seq_ctx.remove(&seq.seq_id);
            self.release_sequence_caches(seq.seq_id);
            self.batch_observability.record_sequence_completed();
            return;
        }
        let context = self.context_bound();
        let outcome = match drawn {
            Some(outcome) => outcome,
            None => {
                // #347: reseed the global MLX RNG to THIS row's own seed at the exact
                // point it samples its first token. `begin_prefill` already seeded once,
                // but a batched cohort runs every row's `begin_prefill` up front before
                // any row reaches `finish_prefill`, so by the time row 0 samples here the
                // global RNG holds the LAST cohort row's seed ("last-seed-wins"). The
                // fused sampler draws from that process-global RNG with no per-call key
                // (`fused_sample` takes only the scalar params), so without this reseed a
                // seeded row's first token would depend on its siblings' seeds. Reseeding
                // here, rather than only in `begin_prefill`, guarantees the seed is live
                // at the exact sample point and makes each row's first token depend only
                // on its own seed. Greedy / `temperature == 0` / `top_k == 1` rows take
                // the argmax path and consume no RNG, so this is a no-op for them. The
                // batched fused DECODE path shares one global-RNG draw across the whole
                // `[B, vocab]` batch and is out of scope here (see issue #347).
                seed_rng_if_needed(&seq.sampling);
                let mut row = step_rows::step_row(&mut seq, &self.tokenizer, context, true);
                self.engine.complete_prefill(&logits, &mut row)
            }
        };
        match outcome.error {
            Some(RowError::Structured(msg)) => {
                let _ = seq
                    .response_tx
                    .send(GenerateEvent::Error(format!("structured output: {msg}")));
                if let Err(err) = seq
                    .state
                    .transition_to(SequenceState::Finished(FinishReason::Error(msg)))
                {
                    tracing::error!("State transition error: {err}");
                }
                self.prompt_cache_seq_ctx.remove(&seq.seq_id);
                self.release_sequence_caches(seq.seq_id);
                return;
            }
            // A B=1 prefill never takes the fused draw, so `BatchEval` cannot
            // occur here; it is one eval failure either way.
            Some(RowError::Eval(mlx_msg) | RowError::BatchEval(mlx_msg)) => {
                // #822: the first sampled token threw at the MLX boundary.
                // Fail just this request and bump the backend health counter.
                let msg = self.record_eval_failure(&mlx_msg);
                self.abort_sequence(seq, &msg);
                self.eval_failures_exhausted();
                return;
            }
            None => self.note_eval_success(),
        }
        // Under `--draft-kind prompt-lookup`, the first eligible prefill
        // warms every verify width up, before a finish at prefill can return,
        // so the server's one-token startup warmup covers it (#2255).
        self.warm_up_prompt_lookup_widths(&seq);
        let prefill_finish = outcome.finish;
        if let Some(cause) = prefill_finish {
            apply_finish_cause(&mut seq, cause);
        }
        // Immediate EOS: the finish step already recorded `Stop`; nothing was
        // generated, so the result is built without decoding any text.
        if prefill_finish == Some(FinishCause::Eos) {
            let result = build_generation_result_with_cache(
                String::new(),
                seq.prompt_tokens.len(),
                0,
                seq.created_at.elapsed().as_millis() as u64,
                seq.prefill_start
                    .map(|t| (Instant::now() - t).as_millis() as u64)
                    .unwrap_or(0),
                seq.max_tokens,
                seq.already_cached_tokens,
            );
            tracing::info!(
                prompt_tokens = seq.prompt_tokens.len(),
                cached_tokens = seq.already_cached_tokens,
                saved_ms = 0,
                "prompt-cache: request completed (eos-at-prefill): \
                     cached={}/{} prompt tokens, saved ~0ms",
                seq.already_cached_tokens,
                seq.prompt_tokens.len(),
            );
            let _ = seq.response_tx.send(GenerateEvent::Done(result));
            // Prefill produced a valid KV cache (EOS on turn 1 is a healthy
            // stop). Donate it back so the next turn can reuse the prompt
            // prefix. `generated_tokens` is empty here by construction.
            self.donate_finished_sequence_cache(seq.seq_id, &seq.prompt_tokens, &[], true);
            self.prompt_cache_seq_ctx.remove(&seq.seq_id);
            self.release_sequence_caches(seq.seq_id);
            return;
        }
        if prefill_finish.is_some() {
            // Forward any tail the incremental detokenizer held back (a final
            // token carrying complete text plus a trailing incomplete UTF-8
            // byte) as one last token event before Done, so streaming clients
            // receive it (issue #633). It goes through the stop matcher too, so
            // a stop string that only becomes visible in the tail still fires
            // and the tail is dropped rather than leaked.
            let tail = seq.decode_state.flush(&self.tokenizer);
            seq.close_text_stream(tail);
            let cached = seq.already_cached_tokens;
            // Finished inside prefill, so no verify round ran (#1314).
            let result = seq.take_generation_result(&self.tokenizer, cached, None);
            tracing::info!(
                prompt_tokens = seq.prompt_tokens.len(),
                cached_tokens = cached,
                generation_time_ms = result.generation_time_ms,
                "prompt-cache: request completed during prefill: \
                 cached={}/{} prompt tokens, total {}ms",
                cached,
                seq.prompt_tokens.len(),
                result.generation_time_ms,
            );
            let _ = seq.response_tx.send(GenerateEvent::Done(result));
            // The first token was sampled here and never forwarded, so the
            // state holds the prompt only (#1754).
            self.donate_finished_sequence_cache(
                seq.seq_id,
                &seq.prompt_tokens,
                seq.generated_in_state(),
                true,
            );
            self.prompt_cache_seq_ctx.remove(&seq.seq_id);
            self.release_sequence_caches(seq.seq_id);
            return;
        }

        // The sequence goes on to decode: store its prompt-boundary state now,
        // before a decode step writes the reply into it (#3040).
        self.insert_prompt_end_snapshot(&seq);

        self.prepare_turbo4_delegated_for_sequence_decode(seq.seq_id);

        if let Err(err) = seq.state.transition_to(SequenceState::Decoding) {
            tracing::error!("State transition error: {err}");
            self.abort_sequence(seq, &err);
            return;
        }

        let prompt_len = seq.prompt_tokens.len() as i32;
        if let Some(cache_set) = self.engine.pool_mut().get_mut(seq.seq_id) {
            cache_set.prompt_len = seq.prompt_tokens.len();
            cache_set.current_offset = prompt_len + 1;
        }
        // Under `--draft-kind prompt-lookup`, an eligible sequence gets its
        // drafter here, bound to the prompt and the first token (#2255).
        self.prime_prompt_lookup(&mut seq, &logits);

        // The slot this sequence was admitted into is reserved for it: admission
        // required `!active_batch.is_full()`, and while a chunked prefill is
        // parked the tick policy's chunked branch short-circuits above the
        // admission branch, so nothing else can take the slot in between. That
        // invariant used to be belt and braces because a chunked prefill could
        // only finish against an EMPTY batch; since #1011 it finishes against a
        // live one, so it is now the only thing standing between a completed
        // prefill and a full batch. `ActiveBatch::add` consumes the sequence and
        // cannot hand it back, so a failure there drops the request silently and
        // the client's stream just ends. Check first and fail it loudly instead.
        if self.active_batch.is_full() {
            self.abort_sequence(
                seq,
                "Internal scheduler error: the active batch filled while this prompt was \
                 being prefilled, so its reserved slot was lost",
            );
            return;
        }
        // Off-thread streaming (#3669): a request whose text cannot decide
        // its next step streams through the output thread from here on.
        self.route_output(&mut seq);
        if let Err(err) = self.active_batch.add(seq) {
            tracing::error!("Failed to add sequence to active batch: {err}");
        }
    }
}
