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

//! The scheduler's side of a DFlash burst that hands its classic runs back
//! (issue #4421).
//!
//! A B = 1 DFlash burst over scheduler-owned layer state
//! (`dflash_pooled`) stops when its width policy asks for a classic run and
//! returns the sequence. [`BatchScheduler::begin_dflash_handback`] puts it in
//! the decode batch, where it is a classic row like any other: the decode
//! tick feeds its last token, samples, streams and finishes it through the
//! shared finish step. The suspended round loop and its drafter wait in
//! [`DFlashHandback`]. While they wait, the row's decode steps also capture
//! the hidden rows the drafter reads (`Qwen4ExpModel::start_decode_taps`),
//! a side branch of the same forward, so the drafter's context has no hole
//! when the burst resumes.
//!
//! What the row gains is the decode step itself. A classic step inside the
//! round loop is a one-row verify forward: it keeps a rollback capture and
//! evaluates the drafter's rows every step, which the decode tick's forward
//! does not. It is not a decode-graph replay: `Engine::graph_rows` admits
//! only rows whose every layer lives in the paged pool, and Qwen4-35B-A3B
//! keeps recurrent and auxiliary state beside its KV, so neither this row
//! nor a classic server's replays a graph (measured on GB10: 0 captures and
//! 0 replays over 158 decode steps of a server with no drafter).
//!
//! After every tick (`finalize_completed`)
//! [`BatchScheduler::service_dflash_handback`] looks at the row. Once it has decoded the run the burst asked for, and no other request
//! shares the worker, the row leaves the batch and the burst continues from
//! its last token ([`resume_burst_b1`]). A request that finishes in the batch
//! is finished by `finalize_completed`, which closes the session
//! ([`BatchScheduler::close_dflash_handback`]) for the response's drafter
//! counters and the diagnostics line.
//!
//! One session at a time: its drafter is the worker's only one, so a request
//! that arrives while a session is parked decodes classically.

use std::time::Instant;

use mlxcel_core::drafter::dflash::drafter::sampler_is_greedy;
use mlxcel_core::generation_policy::merged_eos_token_ids;

use super::*;
use crate::server::batch::dflash_pooled::{
    PooledDFlashSession, classic_handoff_enabled, pooled_dflash_target,
};
use crate::server::batch::speculative_burst::{
    B1Burst, BurstContext, BurstHold, BurstStreamState, HandedBackBurst, resume_burst_b1,
};
use crate::server::model_provider::SpeculativeStats;

/// Whether the row of a parked DFlash burst shares the worker with other
/// work, which a resumed burst would hold up for as many rounds as it
/// drafts: another row of the batch (`rows` counts the parked one), a prompt
/// prefilling in chunks, or a queued request that can join the batch.
///
/// A queued request cannot join a batch the parked row fills when no
/// preemption frees a slot (`--parallel 1` without `--enable-preemption`):
/// it is served only after the row finishes, so a row kept classic for it
/// only makes that wait longer, and the burst resumes.
///
/// Used by: [`BatchScheduler::service_dflash_handback`].
pub(super) fn handback_shares_worker(
    rows: usize,
    batch_full: bool,
    preemption: bool,
    queued: bool,
    chunked_prefill: bool,
) -> bool {
    rows > 1 || chunked_prefill || (queued && (!batch_full || preemption))
}

/// A DFlash burst waiting for the classic run it handed to the decode batch.
pub(super) struct DFlashHandback {
    seq_id: SequenceId,
    stream: BurstStreamState,
    session: Box<PooledDFlashSession>,
    burst_start: Instant,
    /// The worker time of the burst's segments so far.
    hold: BurstHold,
    /// `generated_tokens.len()` when the sequence entered the decode batch.
    handed_at: usize,
    /// When it entered, for the policy's measured step time.
    started: Instant,
    /// The row finishes in the batch: another request came to share the
    /// worker while it decoded there.
    stays_classic: bool,
}

impl BatchScheduler {
    /// Whether the DFlash dispatch on this scheduler runs its B = 1 burst
    /// over scheduler-owned layer state, so its sequences can decode in the
    /// classic batch between drafted rounds.
    ///
    /// Used by: [`Self::dflash_classic_handoff_applies`], the B = 1 DFlash arm
    /// of `try_speculative_burst`.
    pub(super) fn dflash_runs_over_pool_state(&self) -> bool {
        matches!(
            self.speculative_dispatch,
            crate::server::SpeculativeDispatch::DFlash { .. }
        ) && pooled_dflash_target(self.engine.model()).is_some()
    }

    /// Whether a DFlash burst on `seq` may hand its classic runs to the
    /// decode batch: the kill switch is on, the target keeps its state in the
    /// pool, and the row is one the decode tick samples exactly as the burst
    /// would (a greedy fused draw: no history penalty, structured mask,
    /// thinking-budget override or logprobs payload).
    ///
    /// Used by: the B = 1 DFlash arm of `try_speculative_burst`,
    /// [`Self::resume_dflash_handback`].
    pub(super) fn dflash_classic_handoff_applies(&self, seq: &SequenceInfo) -> bool {
        classic_handoff_enabled()
            && self.dflash_runs_over_pool_state()
            && sampler_is_greedy(&seq.sampling)
            && !seq.sampling.needs_token_history()
            && mlxcel_core::engine::shared_fused_params(std::iter::once(Some(
                step_rows::fused_gate(seq),
            )))
            .is_some()
    }

    /// Whether a DFlash session is parked on a sequence of the decode batch.
    pub(super) fn dflash_handback_parked(&self) -> bool {
        self.dflash_handback.is_some()
    }

    /// Put the sequence a DFlash burst handed back into the decode batch and
    /// park the burst's session.
    ///
    /// The state holds every committed token but the last, which is what a
    /// decode step expects, so the sequence joins as a row that has just
    /// decoded its last token: the same fields `finish_prefill` sets when a
    /// classic prefill ends.
    pub(super) fn begin_dflash_handback(&mut self, handed: HandedBackBurst) {
        let HandedBackBurst {
            mut seq,
            stream,
            session,
            burst_start,
            hold,
        } = handed;
        let seq_id = seq.seq_id;
        // The burst defers the transitions until it knows it served the
        // request; a sequence that came back once is already decoding.
        for next in [SequenceState::Prefilling, SequenceState::Decoding] {
            let due = matches!(
                (&seq.state, &next),
                (SequenceState::Queued, SequenceState::Prefilling)
                    | (SequenceState::Prefilling, SequenceState::Decoding)
            );
            if due && let Err(err) = seq.state.transition_to(next) {
                self.fail_dflash_handback(seq, session, &format!("State transition error: {err}"));
                return;
            }
        }
        if self.active_batch.is_full() {
            self.fail_dflash_handback(
                seq,
                session,
                "Internal scheduler error: the active batch filled while a DFlash burst held \
                 this request, so its reserved slot was lost",
            );
            return;
        }
        // What the decode tick reads from a row (`finish_prefill`). The
        // handoff is only taken for a sampler that reads no token history.
        seq.merged_eos = merged_eos_token_ids(
            self.engine.model().eos_token_ids(),
            &seq.sampling.stop_token_ids,
        );
        let prompt_len = seq.prompt_tokens.len();
        let handed_at = seq.generated_tokens.len();
        seq.prefill_offset = prompt_len;
        self.sync_sequence_storage(seq_id);
        if let Some(cache_set) = self.engine.pool_mut().get_mut(seq_id) {
            cache_set.prompt_len = prompt_len;
            cache_set.current_offset = (prompt_len + handed_at) as i32;
        }
        self.prepare_turbo4_delegated_for_sequence_decode(seq_id);
        tracing::debug!(
            seq_id = %seq_id,
            steps = session.handoff().steps,
            resumes = session.handoff().resumes,
            generated = handed_at,
            "DFlash burst handed a classic run to the decode batch"
        );
        // A run the burst comes back from captures the drafter's rows.
        if session.handoff().resumes
            && let Some(target) = pooled_dflash_target(self.engine.model())
        {
            target.text_model.start_decode_taps(seq_id, session.taps());
        }
        if let Err(err) = self.active_batch.add(seq) {
            tracing::error!("Failed to add a handed-back sequence to the active batch: {err}");
            self.close_dflash_session(seq_id, session, 0, 0.0);
            return;
        }
        self.dflash_handback = Some(Box::new(DFlashHandback {
            seq_id,
            stream,
            session,
            burst_start,
            hold,
            handed_at,
            started: Instant::now(),
            stays_classic: false,
        }));
    }

    /// End a handed-back request that cannot enter the decode batch.
    fn fail_dflash_handback(
        &mut self,
        seq: SequenceInfo,
        session: Box<PooledDFlashSession>,
        error: &str,
    ) {
        self.close_dflash_session(seq.seq_id, session, 0, 0.0);
        self.prompt_cache_seq_ctx.remove(&seq.seq_id);
        self.abort_sequence(seq, error);
    }

    /// Return a session's drafter to the worker's slot, drop the rows its
    /// sequence's decode steps captured, and report the request's drafter
    /// counters.
    fn close_dflash_session(
        &mut self,
        seq_id: SequenceId,
        session: Box<PooledDFlashSession>,
        classic_steps: usize,
        classic_ms: f64,
    ) -> Option<SpeculativeStats> {
        let target = pooled_dflash_target(self.engine.model())?;
        drop(target.text_model.take_decode_taps(seq_id));
        session.close(
            target,
            &mut self.speculative_drafter_slot,
            classic_steps,
            classic_ms,
        )
    }

    /// Close the session parked on `seq`, a row the decode batch finished:
    /// the drafter counters for its response, or `None` when no session is
    /// parked on it.
    ///
    /// Used by: `finalize_completed`.
    pub(super) fn close_dflash_handback(
        &mut self,
        seq: &SequenceInfo,
    ) -> Option<Option<SpeculativeStats>> {
        if self.dflash_handback.as_ref()?.seq_id != seq.seq_id {
            return None;
        }
        let handback = self.dflash_handback.take()?;
        let classic_steps = seq
            .generated_tokens
            .len()
            .saturating_sub(handback.handed_at);
        let classic_ms = handback.started.elapsed().as_secs_f64() * 1000.0;
        Some(self.close_dflash_session(
            handback.seq_id,
            handback.session,
            classic_steps,
            classic_ms,
        ))
    }

    /// After a tick: resume the parked burst when its row has decoded the
    /// classic run it asked for, or close the session when the row left the
    /// batch or shares the worker with other requests.
    ///
    /// Used by: `finalize_completed`, once the tick's finished rows are gone.
    pub(super) fn service_dflash_handback(&mut self) {
        let Some(handback) = self.dflash_handback.as_ref() else {
            return;
        };
        let seq_id = handback.seq_id;
        let handoff = handback.session.handoff();
        let Some(seq) = self.active_batch.get(seq_id) else {
            // The row left the batch without finishing in it (an abort or a
            // preemption): the burst has no sequence to come back to.
            if let Some(handback) = self.dflash_handback.take() {
                let classic_ms = handback.started.elapsed().as_secs_f64() * 1000.0;
                self.close_dflash_session(seq_id, handback.session, 0, classic_ms);
            }
            return;
        };
        let decoded = seq
            .generated_tokens
            .len()
            .saturating_sub(handback.handed_at);
        if !handoff.resumes
            || handback.stays_classic
            || decoded < handoff.steps
            || seq.state.is_finished()
        {
            return;
        }
        // A resumed burst holds the worker for as many rounds as it drafts.
        // With another request decoding or waiting to join the batch, the row
        // stays classic, the batch keeps ticking for all of them, and the
        // session ends when the row finishes. So does a row whose decode
        // steps did not all capture the drafter's row (a step that took
        // another forward): the burst resumes only on a context without a
        // hole.
        let shares_worker = handback_shares_worker(
            self.active_batch.len(),
            self.active_batch.is_full(),
            self.enable_preemption,
            !self.prefill_queue.is_empty(),
            self.chunked_prefill_seq.is_some(),
        );
        let captured = pooled_dflash_target(self.engine.model())
            .map_or(0, |target| target.text_model.decode_tap_rows(seq_id));
        if shares_worker || captured != decoded {
            if let Some(target) = pooled_dflash_target(self.engine.model()) {
                drop(target.text_model.take_decode_taps(seq_id));
            }
            if let Some(handback) = self.dflash_handback.as_mut() {
                handback.stays_classic = true;
            }
            return;
        }
        self.resume_dflash_handback();
    }

    /// Take the parked burst and its row out of the scheduler, as
    /// [`Self::resume_dflash_handback`] does before it resumes them, for a
    /// test that drives `resume_burst_b1` itself.
    #[cfg(test)]
    pub(super) fn take_parked_burst(&mut self) -> Option<HandedBackBurst> {
        let handback = *self.dflash_handback.take()?;
        let seq = self.active_batch.remove(handback.seq_id)?;
        Some(HandedBackBurst {
            seq,
            stream: handback.stream,
            session: handback.session,
            burst_start: handback.burst_start,
            hold: handback.hold,
        })
    }

    /// Take the parked session's row out of the decode batch and continue its
    /// burst from the last token the batch decoded.
    fn resume_dflash_handback(&mut self) {
        let Some(handback) = self.dflash_handback.take() else {
            return;
        };
        let DFlashHandback {
            seq_id,
            stream,
            session,
            burst_start,
            hold,
            handed_at,
            started,
            stays_classic: _,
        } = *handback;
        // The row leaves the batch: settle any prebuilt lookahead over it
        // first, as every membership change does (#632 invalidation).
        self.discard_lookahead();
        let Some(seq) = self.active_batch.remove(seq_id) else {
            self.close_dflash_session(seq_id, session, 0, 0.0);
            return;
        };
        let classic_steps = seq.generated_tokens.len().saturating_sub(handed_at);
        let classic_ms = started.elapsed().as_secs_f64() * 1000.0;
        // One row per decoded token: `service_dflash_handback` checked it.
        let classic_rows = pooled_dflash_target(self.engine.model())
            .and_then(|target| target.text_model.take_decode_taps(seq_id))
            .unwrap_or_else(mlxcel_core::UniquePtr::null);
        let classic_handoff = self.dflash_classic_handoff_applies(&seq);
        let context_bound = self.context_bound();
        let prefill_chunk_size = self.speculative_prefill_chunk();
        let (model, pool) = self.engine.parts_mut();
        let ctx = BurstContext {
            model,
            layer_state: pool.layer_state_mut(seq_id),
            tokenizer: &self.tokenizer,
            drafter_slot: &mut self.speculative_drafter_slot,
            dispatch: &self.speculative_dispatch,
            prefill_chunk_size,
            profile_probe_rounds: 0,
            // The prompt was prefilled by the first segment.
            prefill_boundary: mlxcel_core::prefill_plan::PrefillSplits::NONE,
            context_bound,
            prefill_boundaries: Vec::new(),
            prefill_capture: None,
            classic_handoff,
        };
        let handed = HandedBackBurst {
            seq,
            stream,
            session,
            burst_start,
            hold,
        };
        match resume_burst_b1(ctx, handed, classic_steps, classic_rows, classic_ms) {
            B1Burst::Finalized(finalized) => self.finish_speculative_b1(finalized),
            B1Burst::HandedBack(handed) => self.begin_dflash_handback(*handed),
        }
    }
}
