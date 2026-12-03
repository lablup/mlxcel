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

//! Per-step token budget execution (issue #3670, ADR 0011).
//!
//! With `--max-num-batched-tokens N` set, every tick is planned by
//! [`plan_budgeted_step`](super::super::tick_policy::plan_budgeted_step): all
//! decoding rows advance one token, and the rest of the budget goes to the
//! parked chunked prefill and then to queued prompts, admitted in the same
//! tick. This module snapshots the scheduler state the planner reads and runs
//! the plan: the decode step first (the replayed CUDA graph for its bucket
//! where #3668 applies), then the prefill pieces back to back. The forwards
//! are not fused into one ragged forward; ADR 0011 records why and what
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
use mlxcel_core::prefill_plan::PrefillCaps;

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
            Some("the request-memory admission policy admits one request at a time")
        } else {
            None
        }
    }

    /// Log [`Self::budget_inactive_reason`] once per process. The worker
    /// rebuilds its scheduler on every wake from idle sleep, so a per-build
    /// warning would repeat.
    pub(crate) fn warn_budget_inactive_once(&self) {
        static WARNED: std::sync::Once = std::sync::Once::new();
        if let Some(reason) = self.budget_inactive_reason() {
            WARNED.call_once(|| {
                tracing::warn!(
                    max_num_batched_tokens = self.max_num_batched_tokens,
                    "--max-num-batched-tokens is not applied: {reason}; the scheduler keeps \
                     the classic decode/prefill tick alternation"
                );
            });
        }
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
            .take(self.max_batch_prefill)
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
        let mixed = !ids.is_empty() && !step.prefill.is_empty();
        self.batch_observability
            .record_budgeted_step(step.prefill_tokens(), mixed);
        if !step.prefill.is_empty() {
            // Admission and chunk continuation change batch membership or the
            // KV caches outside the decode fast path, so a prebuilt lookahead
            // goes first (#632 invalidation), as in the Prefill and MixedStep
            // arms. A decode-only step keeps the lookahead pipeline.
            self.discard_lookahead();
        }
        // Decode first, against the id set captured at planning time, so a
        // prompt this step admits joins the batch for the next tick.
        if !ids.is_empty() {
            self.execute_decode_step(ids);
            self.batch_observability.record_scheduler_step();
        }
        if step.prefill.is_empty() {
            return;
        }
        let mut pieces = step.prefill.iter().copied().peekable();
        if let Some(chunk) = pieces.next_if(|chunk| !chunk.admit)
            && !self.run_budgeted_continuation(chunk)
        {
            self.batch_observability.record_scheduler_step();
            return;
        }
        let admits: Vec<PlannedChunk> = pieces.collect();
        self.run_budgeted_admissions(&admits);
        self.batch_observability.record_scheduler_step();
    }

    /// Advance the parked chunked prefill by the planned piece. Returns
    /// whether the parked slot is free afterwards, which is what lets the
    /// step go on to admit.
    fn run_budgeted_continuation(&mut self, chunk: PlannedChunk) -> bool {
        // Only the prompt and cursor the plan saw: anything else means the
        // parked state moved since planning, and the next tick re-plans.
        let planned = self
            .chunked_prefill_seq
            .as_ref()
            .is_some_and(|seq| seq.seq_id == chunk.seq_id && seq.prefill_offset == chunk.start);
        if !planned {
            return self.chunked_prefill_seq.is_none();
        }
        let len = self.fit_continuation_to_kv(chunk.seq_id, chunk.len);
        if len > 0 {
            self.with_prefill_chunk_override(len, Self::continue_chunked_prefill);
        }
        self.chunked_prefill_seq.is_none()
    }

    /// Shorten a continuation piece to the paged KV blocks free now.
    ///
    /// The plan was made before this tick's decode step took its blocks, and
    /// a continuation whose block reservation fails aborts its request, so the
    /// piece is halved until it fits rather than failed. When nothing fits
    /// and no row is decoding, nothing will free a block by waiting, so the
    /// planned piece runs and the continuation's own reservation reclaims or
    /// fails exactly as the classic tick's does.
    fn fit_continuation_to_kv(&self, seq_id: SequenceId, len: usize) -> usize {
        let pool = self.engine.pool();
        let Some(free) = pool.free_paged_block_budget() else {
            return len;
        };
        let mut fit = len;
        while fit > 0 && pool.paged_blocks_to_append(seq_id, fit) > free {
            fit /= 2;
        }
        if fit == 0 && self.active_batch.is_empty() {
            return len;
        }
        fit
    }

    /// Admit the planned queued prompts in order. Consecutive prompts the plan
    /// finishes whole go through the cold-cohort batched prefill when two or
    /// more of them line up, as the classic Prefill tick does; a prompt the
    /// plan leaves partial starts its chunked prefill and parks.
    fn run_budgeted_admissions(&mut self, admits: &[PlannedChunk]) {
        let mut next = 0;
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
                next += taken;
                continue;
            }
            match self.with_prefill_chunk_override(planned.len, Self::admit_queue_head) {
                HeadAdmission::Started | HeadAdmission::Dropped => next += 1,
                HeadAdmission::Deferred | HeadAdmission::Empty => break,
            }
        }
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
