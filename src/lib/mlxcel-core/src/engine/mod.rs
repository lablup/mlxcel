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

//! The batch-native decode engine (ADR 0007, epic #2166 Phase 4b, #2172).
//!
//! [`Engine`] owns a model and the [`CachePool`] that holds every open
//! sequence's KV state, and it is the only path through which a model forward
//! runs: the server's `BatchScheduler` keeps admission, tick policy,
//! preemption, prompt-cache lookup and the speculative burst generators, and
//! drives the model through [`Engine::open`], [`Engine::prefill`],
//! [`Engine::step`] and [`Engine::close`]. A single sequence is a
//! [`StepBatch`] of one; there is no separate single-sequence decode loop.
//!
//! The engine composes the contracts the earlier phases of the epic fixed:
//! attention dispatch is a property of the cache ([`crate::cache::KVCache::attend`],
//! ADR 0008), prefill geometry comes from a [`crate::prefill_plan::PrefillPlan`]
//! piece, the per-row sampling step is [`crate::sampling_row_step::RowSampler`]
//! and the post-sample finish step is [`crate::decode_finish::finish_step`].
//!
//! Errors are per sequence: an [`EngineError`] names the row it concerns so a
//! caller can finish that row with `FinishReason::Error` and keep serving the
//! rest of the batch (#822). The engine never aborts a batch for one row.

use std::fmt;

use crate::cache::{
    CachePool, DecodeLookaheadAppendScope, DetachedCacheSet, DetachedPagedCacheSet,
    LayerStateForward, SequenceId, SequenceStateBackend, SequenceStateLayout,
};
use crate::decode_finish::FinishCause;
use crate::generate::LanguageModel;
use crate::sampling::{FusedSampleParams, TokenBiasMap, batched_fused_sample_tokens};
use crate::sampling_keyed::KeyedDraw;
use crate::{MlxArray, UniquePtr};

pub mod decode_graphs;
mod direct;
mod direct_decode;
mod direct_decode_graphs;
mod direct_decode_rows;
mod lookahead;
mod padding;
mod prefill;
pub mod rows;
mod speculative;
mod speculative_plain;
mod verify_round;

pub use decode_graphs::{DecodeGraphStats, DecodeGraphs, GraphSubmit, StepTokens};
pub use direct::{BareHooks, DirectEngine, DirectEngineError, DirectRequest, DirectRun};
pub use lookahead::{FORCE_SYNC_ENV, force_sync_requested, lookahead_feedback_input};
pub use prefill::{PrefillOutcome, PrefillStep, piece_input, trim_padded_prefill};
use rows::fail_batch;
pub use rows::{
    FusedRowGate, RowError, RowOutcome, StepRow, StepRowHooks, finish_row, fused_params,
    row_biases, row_keyed_draws, row_logits, sample_and_finish, sample_and_finish_row,
    shared_fused_params, tokens_to_host, try_tokens_to_host,
};
pub use speculative::{SpeculativeRounds, SpeculativeRun, SpeculativeRunError};
pub use verify_round::{VerifyRound, token_only_rounds_unsupported};

/// A per-sequence engine failure.
///
/// Every variant names the sequence it concerns (or the whole batch for
/// [`EngineError::Batch`]); callers map it to that row's finish reason.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum EngineError {
    /// The sequence has no cache entry in the pool (it was closed, evicted or
    /// never opened).
    #[error("sequence {0} is not open")]
    MissingSequence(SequenceId),
    /// The pool could not assemble the batch view for these rows.
    #[error("batch caches: {0}")]
    Batch(String),
    /// Allocating a sequence's state failed (pool capacity, paged budget);
    /// the pool entry is released before this is returned.
    #[error("open: {0}")]
    Open(String),
    /// The model refused to prepare the sequence
    /// ([`LanguageModel::try_prepare_sequence_state`]): a remote pipeline
    /// stage declined it (#2714, #2727). The text is the model's
    /// client-safe message and is shown to the request as is; the pool
    /// entry is released before this is returned.
    #[error("{0}")]
    Prepare(String),
    /// Padding trim after a prefill piece failed; the sequence's state may
    /// disagree with its token count and must be finished with an error.
    #[error("trim: {0}")]
    Trim(String),
    /// A speculative-append rewind failed; the row is desynchronized (#2182).
    #[error("rewind: {0}")]
    Rewind(String),
    /// Scheduling a pipelined step threw at the MLX boundary (#822). The
    /// speculative appends of that forward are still in place; the caller
    /// unwinds them with [`Engine::unwind_appends`].
    #[error("eval: {0}")]
    Eval(String),
    /// The model's forward failed before it produced logits
    /// ([`LanguageModel::try_forward_with_sequence_id`] and its batched and
    /// last-logits variants): a remote pipeline stage answered with an error
    /// or timed out (#2727). The text is the model's client-safe message;
    /// the caller finishes every row of the step with it. Nothing was
    /// appended to any row's state, so there is nothing to unwind.
    #[error("forward: {0}")]
    Forward(String),
}

/// What [`Engine::open`] needs to allocate a sequence.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SequenceSpec {
    /// Override the model's natural sequence-state layout (the server's
    /// `--decode-storage-backend` resolution, ADR 0008). `None` lets the model
    /// decide.
    pub layout_override: Option<SequenceStateLayout>,
}

/// The result of [`Engine::close`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClosedSequence {
    pub id: SequenceId,
    /// Whether the pool held an entry for the sequence when it was closed.
    pub was_open: bool,
}

/// One decode step over `B` rows: `input` is `[B, 1]`, one new token per row
/// of `seq_ids`, in that order.
#[derive(Clone, Copy)]
pub struct StepBatch<'a> {
    pub seq_ids: &'a [SequenceId],
    pub input: &'a MlxArray,
}

/// The result of [`Engine::step`]: one [`RowOutcome`] per row of the
/// [`StepBatch`], in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepOutput {
    pub rows: Vec<RowOutcome>,
}

/// The batch-native decode engine. See the module docs.
pub struct Engine<M: LanguageModel> {
    model: M,
    pool: CachePool,
    /// Captured decode graphs (issue #3668): `None` unless the scheduler
    /// enabled them, which it does on CUDA only.
    decode_graphs: Option<DecodeGraphs>,
}

impl<M: LanguageModel> fmt::Debug for Engine<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine")
            .field("open_sequences", &self.pool.active_count())
            .finish_non_exhaustive()
    }
}

impl<M: LanguageModel> Engine<M> {
    /// Build an engine over `model` and the pool that will hold its
    /// sequences.
    pub fn new(model: M, pool: CachePool) -> Self {
        Self {
            model,
            pool,
            decode_graphs: None,
        }
    }

    /// Build an engine with a fresh pool of `max_sequences` dense entries.
    pub fn with_capacity(model: M, max_sequences: usize) -> Self {
        Self::new(model, CachePool::new(max_sequences))
    }

    /// The model, for capability queries, snapshot and restore hooks, and the
    /// family-specific bindings a front end needs. Forwards go through
    /// [`Engine::step`] and [`Engine::prefill`], not through this.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// The pool, for admission accounting, detach and adopt, and handoff.
    pub fn pool(&self) -> &CachePool {
        &self.pool
    }

    pub fn pool_mut(&mut self) -> &mut CachePool {
        &mut self.pool
    }

    /// Model and pool together, for callers that hand a sequence's caches to
    /// a model hook (snapshot, restore, release) or restore a disaggregated
    /// handoff into the pool. The model is shared, as from [`Engine::model`]:
    /// forwards still belong to the engine entries, which the scheduler's
    /// source guard (`prefill_span_coverage_tests`) enforces.
    pub fn parts_mut(&mut self) -> (&M, &mut CachePool) {
        (&self.model, &mut self.pool)
    }

    pub fn into_parts(self) -> (M, CachePool) {
        (self.model, self.pool)
    }

    /// Allocate a sequence: its pool entry (dense caches from
    /// `make_caches`, a paged state, or a model-owned placeholder, per the
    /// layout) and the model's own per-sequence state.
    ///
    /// A model that refuses to prepare the sequence (a remote pipeline
    /// coordinator whose stages declined it, #2714) fails only this open:
    /// the entry just allocated is closed again and the model's message is
    /// returned as [`EngineError::Prepare`], so the caller fails one request
    /// with that text and keeps serving (#2727).
    pub fn open(&mut self, spec: SequenceSpec) -> Result<SequenceId, EngineError> {
        let id = self
            .pool
            .allocate_with_layout(&self.model, spec.layout_override)
            .map_err(EngineError::Open)?;
        if let Err(err) = self.model.try_prepare_sequence_state(id) {
            tracing::warn!(
                seq_id = %id,
                error = %err,
                "the model refused to prepare the sequence; failing its open"
            );
            self.close(id);
            return Err(EngineError::Prepare(err));
        }
        Ok(id)
    }

    /// Release a sequence's model state and pool entry. Closing a sequence
    /// that is not open is a no-op reported through
    /// [`ClosedSequence::was_open`].
    pub fn close(&mut self, id: SequenceId) -> ClosedSequence {
        self.model.release_sequence_state_by_id(id);
        let was_open = match self.pool.get_caches_mut(id) {
            Some(caches) => {
                self.model.release_sequence_state(caches);
                true
            }
            None => false,
        };
        self.pool.release(id);
        ClosedSequence { id, was_open }
    }

    /// Whether `id` has a pool entry.
    pub fn is_open(&self, id: SequenceId) -> bool {
        self.pool.get(id).is_some()
    }

    /// Open a sequence over a detached dense cache set (prompt-cache adopt):
    /// the pool re-attaches the set under a fresh id and the model is told
    /// about the adopted prefix.
    pub fn adopt(&mut self, detached: DetachedCacheSet) -> Result<SequenceId, EngineError> {
        self.pool
            .adopt(&self.model as &dyn LanguageModel, detached)
            .map_err(EngineError::Open)
    }

    /// [`Engine::adopt`] for a detached paged cache set.
    pub fn adopt_paged(
        &mut self,
        detached: DetachedPagedCacheSet,
    ) -> Result<SequenceId, EngineError> {
        self.pool
            .adopt_paged(&self.model as &dyn LanguageModel, detached)
            .map_err(EngineError::Open)
    }

    /// One decode step for every row of `batch`: the forward, then each
    /// row's sampling and finish step ([`sample_and_finish`]).
    ///
    /// A batch of one runs the model's single-row forward, which is what the
    /// provided batched entry does at `b == 1` and what the measured B=1
    /// throughput rests on, and samples through the per-row chain; a larger
    /// batch runs the batched entry and may take the fused draw. After the
    /// forward each row's model-owned storage is mirrored into the pool
    /// (`sync_sequence_storage`), and every row that continues advances its
    /// pool offset by one. `rows` must be the batch's rows in
    /// `batch.seq_ids` order.
    pub fn step<H: StepRowHooks>(
        &mut self,
        batch: &StepBatch<'_>,
        rows: &mut [StepRow<'_, H>],
    ) -> Result<StepOutput, EngineError> {
        self.step_padded(batch, rows, &[])
    }

    /// [`Engine::step`] with the forward padded by `pad_ids` (issue #3667):
    /// the pad rows run through the model after the batch's rows and their
    /// logits are dropped, so `rows`, the sampling and every offset are the
    /// unpadded step's. See [`padding`] for what a pad row is.
    ///
    /// Used by: `BatchScheduler::run_engine_step`
    pub fn step_padded<H: StepRowHooks>(
        &mut self,
        batch: &StepBatch<'_>,
        rows: &mut [StepRow<'_, H>],
        pad_ids: &[SequenceId],
    ) -> Result<StepOutput, EngineError> {
        // Checked before the forward: a mismatch would append KV to rows the
        // sampler never finishes or advances.
        if rows.len() != batch.seq_ids.len() {
            return Err(EngineError::Batch(format!(
                "{} step rows for {} batch rows",
                rows.len(),
                batch.seq_ids.len()
            )));
        }
        if let Some(params) = self.graph_step_params(batch.seq_ids, rows, pad_ids) {
            return self.graph_step(batch, rows, pad_ids, &params);
        }
        let logits = self.forward_padded(batch, pad_ids)?;
        let outcomes = sample_and_finish(&logits, rows);
        self.advance_continuing(&outcomes);
        Ok(StepOutput { rows: outcomes })
    }

    /// [`Engine::step_padded`] for a decode-graph step (issue #3668): the
    /// forward is built in its replayable structure, the fused draw runs
    /// over every row of the bucket, pad rows included, so one graph serves
    /// the bucket whatever the live row count, and
    /// [`DecodeGraphs::run`] evaluates the step, captures it, or launches a
    /// captured graph. The pad rows' tokens are dropped on the host.
    fn graph_step<H: StepRowHooks>(
        &mut self,
        batch: &StepBatch<'_>,
        rows: &mut [StepRow<'_, H>],
        pad_ids: &[SequenceId],
        params: &FusedSampleParams,
    ) -> Result<StepOutput, EngineError> {
        let scope = crate::step_graph::StructureScope::enter();
        // One upload extent at offsets that follow the call sequence alone.
        crate::step_inputs::pin_active_layout();
        let logits = self.forward_padded_all(batch, pad_ids)?;
        decode_graphs::note_params(params);
        // Token bias is staged data: one map per row of the bucket, empty
        // for the pad rows.
        let unbiased = TokenBiasMap::default();
        let mut biases = row_biases(rows);
        biases.resize(rows.len() + pad_ids.len(), &unbiased);
        // Pad rows carry no keyed draw: their tokens are dropped.
        let keyed = row_keyed_draws(rows);
        let tokens = {
            let _key = decode_graphs::SampleKeyScope::enter(params, &keyed);
            batched_fused_sample_tokens(&logits, params, &biases, &keyed)
        };
        drop(biases);
        let bucket = rows.len() + pad_ids.len();
        let notes = scope.notes();
        let host = match self.decode_graphs.as_mut() {
            Some(graphs) => graphs.run(&tokens, bucket, notes),
            None => Err("decode graphs are not enabled".to_string()),
        };
        drop(scope);
        let outcomes = match host {
            Ok(host) if host.len() >= rows.len() => rows
                .iter_mut()
                .zip(host)
                .map(|(row, token)| rows::finish_row(row, token, token, None, false))
                .collect(),
            Ok(host) => fail_batch(
                rows,
                &format!(
                    "fused draw returned {} tokens for {} rows",
                    host.len(),
                    rows.len()
                ),
            ),
            Err(err) => fail_batch(rows, &err),
        };
        self.advance_continuing(&outcomes);
        Ok(StepOutput { rows: outcomes })
    }

    /// The submit half of a pipelined step: a speculative forward for
    /// `batch`, the rows' token biases and the shared fused row filters
    /// folded in, one fused `[B, vocab] -> [B]` draw, scheduled with
    /// `async_eval` and returned as the lazy `[B]` device tokens so the GPU
    /// runs ahead while the caller finishes the previous step on the host.
    ///
    /// The forward runs inside a [`DecodeLookaheadAppendScope`], so a
    /// model-owned family that rewinds its own state (#2182) logs the rows
    /// these writes overwrite. The caller collects with
    /// [`Engine::finish_rows`] once the tokens are read back, or unwinds the
    /// appends with [`Engine::unwind_appends`] when it tears the step down,
    /// including after an `Err`: an [`EngineError::Eval`] leaves the
    /// speculative appends in place.
    ///
    /// `keyed` holds each row's seed-and-position keyed draw (#4135) at the
    /// position this step samples, which a caller with a step in flight
    /// counts past its uncommitted token; empty when no row is keyed.
    pub fn submit(
        &mut self,
        batch: &StepBatch<'_>,
        params: &FusedSampleParams,
        biases: &[&TokenBiasMap],
        keyed: &[Option<KeyedDraw>],
    ) -> Result<UniquePtr<MlxArray>, EngineError> {
        self.submit_padded(batch, params, biases, keyed, &[])
    }

    /// [`Engine::submit`] with the forward padded by `pad_ids` (issue
    /// #3667). The draw runs over the batch's rows only, so the returned
    /// tokens are `[B]` as without padding.
    ///
    /// Used by: `BatchScheduler::prime_lookahead_with_input`
    pub fn submit_padded(
        &mut self,
        batch: &StepBatch<'_>,
        params: &FusedSampleParams,
        biases: &[&TokenBiasMap],
        keyed: &[Option<KeyedDraw>],
        pad_ids: &[SequenceId],
    ) -> Result<UniquePtr<MlxArray>, EngineError> {
        let logits = {
            let _speculative = DecodeLookaheadAppendScope::enter();
            self.forward_padded(batch, pad_ids)?
        };
        // Graph construction spends a thread-local RNG key before scheduling.
        // Retain it for a failed fused submit without adding another async_eval.
        // The snapshot never leaves this synchronous call or its owning thread.
        let rng = if params.temperature > 0.0 {
            Some(crate::ffi::rng_snapshot().map_err(|e| EngineError::Eval(e.to_string()))?)
        } else {
            None
        };
        let tokens = batched_fused_sample_tokens(&logits, params, biases, keyed);
        let submitted = crate::eval_faults::check(crate::eval_faults::FaultPoint::Submit)
            .map_err(EngineError::Eval)
            .and_then(|()| schedule(&tokens));
        if let Err(err) = submitted {
            if let Some(rng) = rng {
                crate::ffi::restore_rng_snapshot(&rng);
            }
            return Err(err);
        }
        Ok(tokens)
    }

    /// The forward half of a pipelined step without a draw, for rows whose
    /// sampler needs the previous token on the host before it can build the
    /// next draw (history penalties, DRY, the feedback samplers; #2229): the
    /// speculative forward of [`Engine::submit`], scheduled with
    /// `async_eval`, returned as the lazy `[B, 1, vocab]` logits. The caller
    /// draws from them with [`Engine::draw_row`] once the previous token is
    /// committed, and tears the step down as after [`Engine::submit`],
    /// including after an [`EngineError::Eval`], which leaves the appends in
    /// place.
    pub fn submit_forward(
        &mut self,
        batch: &StepBatch<'_>,
    ) -> Result<UniquePtr<MlxArray>, EngineError> {
        let logits = self.speculative_forward(batch)?;
        crate::eval_faults::check(crate::eval_faults::FaultPoint::Submit)
            .map_err(EngineError::Eval)?;
        schedule(&logits)?;
        Ok(logits)
    }

    /// The per-row chain's draw for one row of [`Engine::submit_forward`]'s
    /// `[1, 1, vocab]` logits, scheduled with `async_eval` and returned as
    /// the lazy `[1]` token: [`RowSampler::draw_and_accept`] over the row's
    /// config and history, token bias in its chain position, so the draw is
    /// the synchronous [`Engine::step`]'s. The row's history must already end
    /// with the previous token; the caller reads the token back and commits
    /// it with [`Engine::finish_rows`].
    ///
    /// The draw is confirmed to the feedback state at once, so the row may
    /// carry no logit mask, token override or logprobs payload (those need
    /// the host token first): such a row is [`EngineError::Batch`].
    ///
    /// [`RowSampler::draw_and_accept`]: crate::sampling_row_step::RowSampler::draw_and_accept
    pub fn draw_row<H: StepRowHooks>(
        &mut self,
        logits: &MlxArray,
        row: &mut StepRow<'_, H>,
    ) -> Result<UniquePtr<MlxArray>, EngineError> {
        if row.needs_mask || row.needs_override || row.logprobs.enabled {
            return Err(EngineError::Batch(format!(
                "sequence {} needs its host token before the draw is confirmed",
                row.seq_id
            )));
        }
        let snapshot = row.sampler.feedback_snapshot();
        let position = row.next_position(0);
        let result = (|| {
            let draw = row
                .sampler
                .draw_and_accept(logits, row.sampling, row.token_history, position)
                .map_err(EngineError::Eval)?;
            crate::eval_faults::check(crate::eval_faults::FaultPoint::Draw)
                .map_err(EngineError::Eval)?;
            schedule(&draw.token)?;
            Ok(draw.token)
        })();
        if result.is_err() {
            row.sampler.restore_feedback(snapshot);
        }
        result
    }

    /// The collect half of a pipelined step: `tokens[i]` is the host token
    /// drawn for `rows[i]`; each row runs the finish step and every row that
    /// continues advances its pool offset. A token count that differs from
    /// the row count fails every row with [`RowError::BatchEval`] and advances
    /// none.
    pub fn finish_rows<H: StepRowHooks>(
        &mut self,
        tokens: &[i32],
        rows: &mut [StepRow<'_, H>],
    ) -> Vec<RowOutcome> {
        if tokens.len() != rows.len() {
            return fail_batch(
                rows,
                &format!(
                    "pipelined draw returned {} tokens for {} rows",
                    tokens.len(),
                    rows.len()
                ),
            );
        }
        let outcomes: Vec<RowOutcome> = rows
            .iter_mut()
            .zip(tokens)
            .map(|(row, &token)| finish_row(row, token, token, None, false))
            .collect();
        self.advance_continuing(&outcomes);
        outcomes
    }

    /// Sample and finish a prefill's first token from its last-position
    /// `logits` (`[1, 1, vocab]`) through the per-row chain. The pool offset
    /// is the caller's: a prefill sets it from the prompt length.
    pub fn complete_prefill<H: StepRowHooks>(
        &mut self,
        logits: &MlxArray,
        row: &mut StepRow<'_, H>,
    ) -> RowOutcome {
        // The server prefills lazily and evaluates here, at the first draw.
        // The pool writes are queued after it, so the first token does not
        // wait for them and the next decode step does not evaluate them.
        let outcome = sample_and_finish_row(logits, row);
        self.schedule_pool_writes();
        outcome
    }

    /// [`Engine::complete_prefill`] for a prefill cohort's rows at once:
    /// `logits` is `[B, 1, vocab]`, row `i` the last-position logits of
    /// `rows[i]`. Rows that share fused sampling parameters take one fused
    /// `[B, vocab] -> [B]` draw and one readback, as a decode step does
    /// ([`sample_and_finish`]); otherwise each row runs the per-row chain.
    /// The fused draw spends one RNG key for the whole cohort, so a caller
    /// keeps seeded rows (#347) on [`Engine::complete_prefill`].
    pub fn complete_prefill_rows<H: StepRowHooks>(
        &mut self,
        logits: &MlxArray,
        rows: &mut [StepRow<'_, H>],
    ) -> Vec<RowOutcome> {
        let outcomes = rows::sample_and_finish(logits, rows);
        self.schedule_pool_writes();
        outcomes
    }

    /// Queue a prefill forward's `logits` and then the paged pool's slab
    /// writes, without waiting. The host encodes the writes while the GPU
    /// still runs the forward, so the caller's wait on the logits ends with
    /// them already queued; scheduled after the first-token draw, their
    /// encoding (4 to 8 ms for a 31-row Gemma 4 31B cohort on a B200) ran
    /// with the GPU idle. The writes queue behind the logits, so the wait on
    /// the logits does not include them.
    pub fn queue_prefill_and_pool_writes(&self, logits: &MlxArray) -> Result<(), String> {
        crate::try_async_eval(logits).map_err(|e| e.to_string())?;
        self.schedule_pool_writes();
        Ok(())
    }

    /// Queue the paged pool's pending slab writes (a prefill's KV) for
    /// evaluation, so the next decode step does not evaluate them and can
    /// replay a decode graph (`PagedBlockPool::schedule_slab_writes`).
    pub(crate) fn schedule_pool_writes(&self) {
        if let Some(pool) = self.pool.paged_pool_ref() {
            pool.schedule_slab_writes();
        }
    }

    fn advance_continuing(&mut self, outcomes: &[RowOutcome]) {
        for outcome in outcomes {
            if outcome.error.is_some() || outcome.finish == Some(FinishCause::Eos) {
                continue;
            }
            if let Some(set) = self.pool.get_mut(outcome.seq_id) {
                set.current_offset += 1;
            }
        }
    }

    /// [`Engine::forward`] inside a [`DecodeLookaheadAppendScope`], the
    /// speculative forward of both pipelined submits.
    fn speculative_forward(
        &mut self,
        batch: &StepBatch<'_>,
    ) -> Result<UniquePtr<MlxArray>, EngineError> {
        let _speculative = DecodeLookaheadAppendScope::enter();
        self.forward(batch)
    }

    /// The forward for `batch`: `[B, 1, vocab]` lazy logits, with each row's
    /// model-owned storage mirrored into the pool afterwards.
    fn forward(&mut self, batch: &StepBatch<'_>) -> Result<UniquePtr<MlxArray>, EngineError> {
        let logits = self.forward_rows(batch)?;
        for &id in batch.seq_ids {
            self.sync_sequence_storage(id);
        }
        Ok(logits)
    }

    fn forward_rows(&mut self, batch: &StepBatch<'_>) -> Result<UniquePtr<MlxArray>, EngineError> {
        match batch.seq_ids {
            [] => Err(EngineError::Batch("empty step batch".to_string())),
            // A decode-graph step (issue #3668) runs a single row through
            // the batched entry: its RoPE offset and write slot are then
            // staged arrays, not host values a captured graph would freeze.
            [id] if !crate::step_graph::structure_active() => {
                if let Some(result) =
                    self.forward_layer_state_row(*id, LayerStateForward::tokens(batch.input))
                {
                    return result;
                }
                let caches = self
                    .pool
                    .get_caches_mut(*id)
                    .ok_or(EngineError::MissingSequence(*id))?;
                self.model
                    .try_forward_with_sequence_id(batch.input, Some(*id), caches, None)
                    .map_err(EngineError::Forward)
            }
            ids => {
                if let Some(result) =
                    self.forward_layer_state_rows(ids, LayerStateForward::tokens(batch.input))
                {
                    return result;
                }
                let mut batch_caches = self
                    .pool
                    .get_batch_caches_mut(ids)
                    .map_err(EngineError::Batch)?;
                self.model
                    .try_forward_batched_with_ids(batch.input, Some(ids), &mut batch_caches, None)
                    .map_err(EngineError::Forward)
            }
        }
    }

    /// Undo `n` speculative KV appends on `id`: trim the pool caches and, for
    /// a model-owned family or a dense family with state beside its KV
    /// caches ([`LanguageModel::kv_cache_captures_sequence_state`] is
    /// `false`), rewind the model's own state. A trim that
    /// removes fewer positions than asked is logged (the KV may be out of
    /// sync); a failed model rewind is [`EngineError::Rewind`], and the caller
    /// must finish that row with an error rather than donate its state.
    pub fn unwind_appends(&mut self, id: SequenceId, n: i32) -> Result<(), EngineError> {
        if n <= 0 {
            return Ok(());
        }
        let Some(caches) = self.pool.get_caches_mut(id) else {
            return Ok(());
        };
        for (layer, cache) in caches.iter_mut().enumerate() {
            let trimmed = cache.trim(n);
            if trimmed != n {
                tracing::warn!(
                    seq_id = %id,
                    layer,
                    requested = n,
                    trimmed,
                    "lookahead teardown: trim removed fewer positions than requested, KV may be out of sync"
                );
            }
        }
        if let Some(layers) = self.pool.layer_state_mut(id) {
            // Scheduler-owned state is rewound through `rewind_layer_state`
            // (overridden by families with per-sequence rollback state like
            // Qwen4-Exp, and otherwise delegating to
            // `rewind_layer_state_decode_appends` for Inkling verify-block
            // rewind or per-layer `LayerState::rewind_decode_appends`).
            self.model
                .rewind_layer_state(id, layers, n)
                .map_err(|err| {
                    EngineError::Rewind(format!("decode rewind, sequence {id}: {err}"))
                })?;
        } else if self.model.sequence_state_layout().backend == SequenceStateBackend::ModelOwned
            || !self.model.kv_cache_captures_sequence_state()
        {
            self.model
                .rewind_decode_appends(id, n)
                .map_err(EngineError::Rewind)?;
        }
        self.sync_sequence_storage(id);
        Ok(())
    }

    /// The single-row forward of a scheduler-owned sequence over the layer
    /// state its pool entry holds, or `None` when `id` holds none (every
    /// other family, and a sequence that is not open), in which case the
    /// caller runs the `KVCache`-slice forward.
    pub(crate) fn forward_layer_state_row(
        &mut self,
        id: SequenceId,
        request: LayerStateForward<'_>,
    ) -> Option<Result<UniquePtr<MlxArray>, EngineError>> {
        let layers = self.pool.layer_state_mut(id)?;
        let ids = [id];
        let request = request.with_seq_ids(Some(&ids));
        Some(
            self.model
                .forward_layer_state(&request, &mut [layers])
                .map_err(EngineError::Forward),
        )
    }

    /// The batched forward of scheduler-owned sequences, or `None` when the
    /// rows hold no layer state. One engine runs one model, so the rows are
    /// scheduler-owned together or not at all; the first row decides.
    pub(crate) fn forward_layer_state_rows(
        &mut self,
        ids: &[SequenceId],
        request: LayerStateForward<'_>,
    ) -> Option<Result<UniquePtr<MlxArray>, EngineError>> {
        self.pool.layer_state(*ids.first()?)?;
        let mut rows = match self.pool.batch_layer_state_mut(ids) {
            Ok(rows) => rows,
            Err(err) => return Some(Err(EngineError::Batch(err))),
        };
        let request = request.with_seq_ids(Some(ids));
        Some(
            self.model
                .forward_layer_state(&request, &mut rows)
                .map_err(EngineError::Forward),
        )
    }

    /// Mirror a model-owned family's sequence storage into the pool's paged
    /// bookkeeping (a no-op for a pure dense pool and for pool-backed rows).
    pub fn sync_sequence_storage(&mut self, id: SequenceId) {
        let synced = if let Some(layers) = self.pool.layer_state(id) {
            // Pool-backed layer state (e.g. paged sliding sequences, #3256)
            // already updates its real `PagedSequenceState` in-place during
            // `write_prefill` / `append_token`; mirroring `visible_len` back
            // would truncate sliding layers' logical length down to `window`.
            if layers.iter().any(crate::cache::LayerState::is_pool_backed) {
                return;
            }
            let lens = self.model.layer_state_paged_lengths(layers);
            self.pool.sync_paged_state_with_lengths(id, &lens)
        } else {
            self.model.sync_sequence_storage(id, &mut self.pool)
        };
        if let Err(err) = synced {
            tracing::warn!("Failed to sync paged state for {id}: {err}");
        }
    }
}

/// Schedule a pipelined step's lazy output through the fallible boundary
/// (#822).
fn schedule(array: &MlxArray) -> Result<(), EngineError> {
    crate::try_async_eval(array).map_err(|e| EngineError::Eval(e.to_string()))
}

#[cfg(test)]
mod after_prefill_tests;
#[cfg(test)]
mod direct_decode_rows_tests;
#[cfg(test)]
mod direct_decode_tests;
#[cfg(test)]
mod shared_cache_tests;
#[cfg(test)]
mod speculative_distribution_tests;
#[cfg(test)]
mod speculative_full_model_tests;
#[cfg(test)]
mod speculative_plain_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod verify_round_rollback_tests;
#[cfg(test)]
mod verify_round_tests;

#[cfg(test)]
mod eval_fault_tests;

// Batch, pipeline and draft-count invariance of a seeded row's keyed draw
// (#4135).
#[cfg(test)]
mod keyed_draw_tests;
