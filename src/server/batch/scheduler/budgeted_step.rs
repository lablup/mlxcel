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

//! Per-step token budget execution (issue #3670, ADR 0014).
//!
//! With `--max-num-batched-tokens N` set, every tick is planned by
//! [`plan_budgeted_step`](super::super::tick_policy::plan_budgeted_step): all
//! decoding rows advance one token, and the rest of the budget goes to the
//! parked chunked prefill and then to queued prompts, admitted in the same
//! tick. This module snapshots the scheduler state the planner reads and runs
//! the plan: the decode step first (the replayed CUDA graph for its bucket
//! where #3668 applies), then the prefill pieces back to back. The forwards
//! are not fused into one ragged forward; ADR 0014 records why and what
//! measurement would reopen that.
//!
//! The plan is advisory. Each admission re-checks that the queue head is the
//! planned sequence, that a batch slot and the parked slot are free, and that
//! the head's LoRA snapshot matches the batch, and the step stops at the first
//! mismatch or paged-KV deferral. The next tick re-plans from the real state.

use super::prefill::HeadAdmission;
use super::*;
use crate::server::batch::tick_policy::{
    BudgetState, BudgetedStep, PlannedChunk, PrefillCandidate,
};
use mlxcel_core::prefill_plan::{PrefillCaps, PrefillChunk};

impl BatchScheduler {
    /// Whether the budgeted planner owns the tick.
    ///
    /// A budget engages only on a batch wider than one (`--no-cont-batching`
    /// and `--parallel 1` have nothing to mix), and never alongside
    /// speculative dispatch or the request-memory admission policy: the
    /// speculative burst and slice own their own prefill and decode, and the
    /// request-memory policy admits one request at a time against a quiet
    /// batch. Both keep the classic tick, which is the existing rule that
    /// speculative rounds and mixed steps exclude each other.
    pub(super) fn budget_engaged(&self) -> bool {
        self.max_num_batched_tokens.is_some() && self.budget_inactive_reason().is_none()
    }

    /// Why a configured `--max-num-batched-tokens` cannot apply to this
    /// scheduler, or `None` when it applies (or is unset).
    pub(crate) fn budget_inactive_reason(&self) -> Option<&'static str> {
        self.max_num_batched_tokens?;
        if self.active_batch.max_size() <= 1 {
            Some("the decode batch is one sequence wide (--parallel 1 or --no-cont-batching)")
        } else if self.should_dispatch_speculative() {
            Some("speculative decoding is configured, and it runs its own prefill and decode")
        } else if self.request_memory_policy_enabled() {
            // Unreachable today (the policy requires a one-wide batch, caught
            // above); kept so a later change to that policy cannot silently
            // mix it with the budget.
            Some("the request-memory admission policy admits one request at a time")
        } else {
            None
        }
    }

    /// Log [`Self::budget_inactive_reason`] once per worker, including across
    /// scheduler rebuilds on idle-sleep wakes. Returns whether it logged.
    pub(crate) fn warn_budget_inactive_once(&self) -> bool {
        if let Some(reason) = self.budget_inactive_reason()
            && !self.budget_inactive_warned.swap(true, Ordering::Relaxed)
        {
            tracing::warn!(
                max_num_batched_tokens = self.max_num_batched_tokens,
                "--max-num-batched-tokens is not applied: {reason}; the scheduler keeps \
                 the classic decode/prefill tick alternation"
            );
            return true;
        }
        false
    }

    /// Snapshot the state [`plan_budgeted_step`](super::super::tick_policy::plan_budgeted_step)
    /// reads, or `None` when no budget is engaged (the classic tick runs).
    pub(super) fn budget_state(&self) -> Option<BudgetState> {
        let budget = self.max_num_batched_tokens?;
        if !self.budget_engaged() {
            return None;
        }
        let model_chunks =
            PrefillCaps::for_model(self.engine.model(), false).supports_chunked_prefill;
        let candidate = |seq: &SequenceInfo, start: usize| {
            let len = seq.prompt_tokens.len();
            PrefillCandidate {
                seq_id: seq.seq_id,
                start: start.min(len),
                // A prefill forwards at least one token, even after a
                // whole-prompt cache hit (#1760).
                remaining: len.saturating_sub(start).max(1),
                chunkable: model_chunks
                    && seq.vlm_embeddings.is_none()
                    && seq.images.is_empty()
                    && seq.audio.is_empty(),
            }
        };
        let parked = self
            .chunked_prefill_seq
            .as_ref()
            .map(|seq| candidate(seq, seq.prefill_offset));
        let queued = self
            .prefill_queue
            .iter()
            .take(
                self.max_batch_prefill.min(
                    self.active_batch
                        .max_size()
                        .saturating_sub(self.active_batch.len()),
                ),
            )
            .map(|seq| candidate(seq, seq.prefill_start_offset))
            .collect();
        let admission_open = self
            .prefill_queue
            .peek_lora_scales()
            .is_none_or(|lora| self.lora_compatible_with_active(lora.as_ref()));
        Some(BudgetState {
            budget,
            decode_rows: self.active_batch.len(),
            free_slots: self
                .active_batch
                .max_size()
                .saturating_sub(self.active_batch.len())
                .saturating_sub(usize::from(parked.is_some())),
            max_prefill_seqs: self.max_batch_prefill,
            chunk_ceiling: self.prefill_chunk_policy.alone,
            parked,
            queued,
            admission_open,
        })
    }

    /// Turn a planned step into this tick's action, holding the plan for the
    /// run loop. The #1011 grant ledger has no meaning under a budget, since
    /// every tick that can advance the parked prefill does, so it is reset.
    pub(super) fn budgeted_action(&mut self, step: BudgetedStep) -> BatchSchedulerAction {
        let ids = if step.decode_rows > 0 {
            self.active_batch.sequence_ids()
        } else {
            Vec::new()
        };
        self.decode_ticks_since_prefill_grant = 0;
        self.pending_budgeted_step = Some(step);
        BatchSchedulerAction::BudgetedStep(ids)
    }

    /// Run the budgeted step [`Self::decide_action`] planned: decode `ids`,
    /// then the planned prefill pieces, in one tick.
    pub(super) fn execute_budgeted_step(&mut self, ids: &[SequenceId]) {
        let step = self.pending_budgeted_step.take().unwrap_or(BudgetedStep {
            decode_rows: ids.len(),
            prefill: Vec::new(),
        });
        // With admissions joining the pipeline (#3669, CUDA) the decode below
        // keeps it, and its lookahead is prepared for the prefill pieces after
        // the decode, as the Prefill arm prepares it.
        let join = self.admission_joins_pipeline();
        if !step.prefill.is_empty() && !join {
            // Admission and chunk continuation change batch membership or the
            // KV caches outside the decode fast path, so a prebuilt lookahead
            // goes first (#632 invalidation), as in the Prefill and MixedStep
            // arms. A decode-only step keeps the lookahead pipeline.
            // (`prepare_admission` is that teardown while the join is off.)
            self.prepare_admission();
        }
        // Decode first, against the id set captured at planning time, so a
        // prompt this step admits joins the batch for the next tick.
        if !ids.is_empty() {
            self.execute_decode_step(ids);
            self.batch_observability.record_scheduler_step();
        }
        if !step.prefill.is_empty() && join {
            self.prepare_admission();
        }
        let ran = self.run_budgeted_prefill(&step.prefill);
        if ran != step.prefill_tokens() {
            tracing::trace!(
                planned = step.prefill_tokens(),
                ran,
                "budgeted step forwarded a different prefill count than planned"
            );
        }
        // Count what ran, not what was planned: a continuation shortened to
        // the free KV blocks or an admission the head check deferred forwards
        // fewer tokens than the plan, and a step whose prefill did not run is
        // not a mixed step.
        self.batch_observability
            .record_budgeted_step(ran, !ids.is_empty() && ran > 0);
        if !step.prefill.is_empty() {
            self.batch_observability.record_scheduler_step();
        }
    }

    /// Run the planned prefill pieces after the decode step and return the
    /// prompt tokens they forwarded.
    fn run_budgeted_prefill(&mut self, prefill: &[PlannedChunk]) -> usize {
        if prefill.is_empty() {
            return 0;
        }
        let mut pieces = prefill.iter().copied().peekable();
        let mut ran = 0;
        if let Some(chunk) = pieces.next_if(|chunk| !chunk.admit) {
            let (slot_free, forwarded) = self.run_budgeted_continuation(chunk);
            ran += forwarded;
            if !slot_free {
                return ran;
            }
        }
        let admits: Vec<PlannedChunk> = pieces.collect();
        ran + self.run_budgeted_admissions(&admits)
    }

    /// Advance the parked chunked prefill by the planned piece. Returns
    /// whether the parked slot is free afterwards, which is what lets the
    /// step go on to admit, and the prompt tokens the piece forwarded.
    fn run_budgeted_continuation(&mut self, chunk: PlannedChunk) -> (bool, usize) {
        // Only the prompt and cursor the plan saw: anything else means the
        // parked state moved since planning, and the next tick re-plans.
        let planned = self
            .chunked_prefill_seq
            .as_ref()
            .is_some_and(|seq| seq.seq_id == chunk.seq_id && seq.prefill_offset == chunk.start);
        if !planned {
            return (self.chunked_prefill_seq.is_none(), 0);
        }
        let len = self.fit_continuation_to_kv(chunk.seq_id, chunk.len);
        self.with_prefill_chunk_override(len, Self::continue_chunked_prefill);
        let forwarded = match self.chunked_prefill_seq.as_ref() {
            Some(seq) if seq.seq_id == chunk.seq_id => {
                seq.prefill_offset.saturating_sub(chunk.start)
            }
            // The prompt finished and joined the batch.
            _ if self.active_batch.get(chunk.seq_id).is_some() => len,
            // The request failed (reservation or forward) and was dropped.
            _ => 0,
        };
        (self.chunked_prefill_seq.is_none(), forwarded)
    }

    /// Shorten a continuation piece to the paged KV blocks free now.
    ///
    /// The plan was made before this tick's decode step took its blocks. A
    /// piece that does not fit first gets the reclaim that throws nothing
    /// running away (spare decode pad rows, cold prompt-cache prefixes), then
    /// is halved until it fits, so tight KV shortens the piece instead of
    /// preempting a row for it. When not even one halving fits, a piece no
    /// longer than the contended chunk runs and the continuation's own
    /// reservation (`reserve_prefill_chunk_blocks`) reclaims, preempts or
    /// fails as the classic tick's continuation does, so a parked prompt never
    /// waits on the whole batch draining. The fit includes tile padding and
    /// any snapshot-boundary follow-up that runs with the piece.
    pub(super) fn fit_continuation_to_kv(&mut self, seq_id: SequenceId, len: usize) -> usize {
        let blocks_needed = |s: &Self, n| {
            let seq = s.chunked_prefill_seq.as_ref().expect("parked continuation");
            debug_assert_eq!(seq.seq_id, seq_id);
            let (_, padded_tokens) = s.chunked_prefill_write_lengths(seq, PrefillChunk::fixed(n));
            s.engine
                .pool()
                .paged_blocks_to_append(seq_id, padded_tokens)
        };
        let Some(free) = self.engine.pool().free_paged_block_budget() else {
            return len;
        };
        let need = blocks_needed(self, len);
        if need <= free || self.reclaim_chunk_blocks_without_preemption(need) {
            return len;
        }
        let free = self
            .engine
            .pool()
            .free_paged_block_budget()
            .unwrap_or(usize::MAX);
        let mut fit = len;
        while fit > 0 && blocks_needed(self, fit) > free {
            fit /= 2;
        }
        if fit > 0 {
            return fit;
        }
        // Not one token fits even after the gentle reclaim: run the smallest
        // useful piece through the continuation's own reservation, so its
        // preempting reclaim frees as little as it can.
        len.min(self.prefill_chunk_policy.contended.max(1))
    }

    /// Admit the planned queued prompts in order. Consecutive prompts the plan
    /// finishes whole go through the cold-cohort batched prefill when two or
    /// more of them line up, as the classic Prefill tick does; a prompt the
    /// plan leaves partial starts its chunked prefill and parks.
    /// Returns the prompt tokens the admitted pieces forwarded.
    fn run_budgeted_admissions(&mut self, admits: &[PlannedChunk]) -> usize {
        let mut next = 0;
        let mut ran = 0;
        while let Some(planned) = admits.get(next) {
            if self.prefill_queue.peek().map(|seq| seq.seq_id) != Some(planned.seq_id)
                || self.active_batch.is_full()
                || self.chunked_prefill_seq.is_some()
            {
                break;
            }
            if let Some(lora) = self.prefill_queue.peek_lora_scales()
                && !self.lora_compatible_with_active(lora.as_ref())
            {
                break;
            }
            let whole = admits[next..]
                .iter()
                .take_while(|chunk| chunk.completes)
                .count();
            if whole >= 2 && self.max_batch_prefill > 1 && self.batched_prefill_admits_head() {
                let queued_before = self.prefill_queue.len();
                self.execute_batched_prefill_rows(whole);
                let taken = queued_before.saturating_sub(self.prefill_queue.len());
                if taken == 0 {
                    break;
                }
                // The batched window is the planned rows from the head on:
                // only the head id is re-checked because nothing else can
                // reorder the queue inside one tick.
                ran += admits[next..next + taken.min(admits.len() - next)]
                    .iter()
                    .map(|chunk| chunk.len)
                    .sum::<usize>();
                next += taken;
                continue;
            }
            match self.with_prefill_chunk_override(planned.len, Self::admit_queue_head) {
                HeadAdmission::Started => {
                    ran += planned.len;
                    next += 1;
                }
                HeadAdmission::Dropped => next += 1,
                HeadAdmission::Deferred | HeadAdmission::Empty => break,
            }
        }
        ran
    }

    /// Run `f` with the prefill piece size pinned to `chunk`, restoring the
    /// adaptive policy afterwards on every path.
    fn with_prefill_chunk_override<R>(
        &mut self,
        chunk: usize,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let previous = self.prefill_chunk_override.replace(chunk.max(1));
        let out = f(self);
        self.prefill_chunk_override = previous;
        out
    }
}
