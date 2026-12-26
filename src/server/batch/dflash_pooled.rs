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

//! The B = 1 DFlash burst over a sequence's scheduler-owned layer state
//! (issue #4421).
//!
//! Every other server DFlash target runs its burst over caches of its own
//! (`dflash_target::run_dflash_on_target`), which the scheduler cannot read.
//! Two things follow there: a request with an adopted prompt-cache prefix
//! declines to classic decode, because the fresh caches do not hold the
//! prefix, and the classic steps the width policy asks for run inside the
//! round loop as one-row verify forwards, because the scheduler's decode
//! step has no state to run on.
//!
//! Qwen4-35B-A3B keeps its state in the scheduler's pool
//! (`LanguageModel::forward_layer_state`), and its native MTP adapter already
//! verifies over it (`Qwen4ExpMtpTargetAdapter::for_sequence`). This driver
//! runs the DFlash round loop over the same rows
//! ([`Qwen4ExpSequenceDFlashTarget`]), so:
//!
//! - the prefill forwards only the suffix past an adopted prefix, and copies
//!   the prompt-cache snapshot classic serving stores;
//! - when the policy asks for a classic run, the run stops with a
//!   [`PooledDFlashSession`]: the scheduler puts the sequence in its decode
//!   batch, decodes the run with its own step, which also captures the
//!   drafter's rows (`Qwen4ExpModel::start_decode_taps`), and hands the
//!   sequence back with them ([`resume_pooled_dflash`]), or finishes the
//!   request there.
//!
//! Off Metal only ([`pooled_dflash_target`]): that is where it was measured.
//! A Metal worker keeps the burst-owned caches.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use mlxcel_core::cache::{LayerState, SequenceId};
use mlxcel_core::drafter::dflash::round_loop::{
    ClassicHandoff, DEFAULT_MASK_TOKEN_ID, DFlashDiagnostics, DFlashGenerator, DFlashRunOutput,
};
use mlxcel_core::drafter::{Drafter, DrafterError, DrafterKind};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::generation_policy::seed_key_sequence_if_read;
use mlxcel_core::prefill_plan::{PrefillChunk, PrefillSplits};
use mlxcel_core::speculative::round_observer::RoundObserver;

use super::dflash_target::{
    DFlashTargetModel, DFlashVerifyOutput, FirstHiddenRows, concat_captured_hidden,
    first_context_start, target_family_pairing_error,
};
use super::speculative_burst::{BurstOutcome, WorkerDrafterSlot};
use crate::LoadedModel;
use crate::models::mtp_prefill_capture::PrefillCapture;
use crate::models::qwen4_exp::dflash::Qwen4ExpSequenceDFlashTarget;
use crate::server::model_provider::SpeculativeStats;
use crate::vision::Qwen4ExpVLModel;

/// Kill switch for the classic handoff: `0` (or `false`/`off`/`no`) keeps
/// every classic step of a DFlash burst inside the round loop, as before
/// issue #4421. Read once per process.
pub(crate) const CLASSIC_HANDOFF_ENV: &str = "MLXCEL_DFLASH_CLASSIC_HANDOFF";

/// Pure decision behind [`classic_handoff_enabled`]: unset or any other value
/// is on.
pub(crate) fn classic_handoff_enabled_from(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Whether [`CLASSIC_HANDOFF_ENV`] leaves the handoff on.
///
/// Used by: `BatchScheduler::dflash_classic_handoff_applies`, which the
/// scheduler's B = 1 DFlash arm and the resume of a handed-back burst read.
pub(crate) fn classic_handoff_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        classic_handoff_enabled_from(std::env::var(CLASSIC_HANDOFF_ENV).ok().as_deref())
    })
}

/// The target whose B = 1 DFlash burst runs over scheduler-owned layer state,
/// or `None` for every other family and on Metal.
///
/// Used by: `speculative_burst::run_dflash_burst`,
/// `speculative_burst::dflash_adopted_prefix_reusable`,
/// `speculative_burst::resume_burst_b1`, the scheduler's prefill-capture gate
/// (`legacy_burst_takes_prefill_capture`) and its handback
/// (`BatchScheduler::dflash_runs_over_pool_state`, `begin_dflash_handback`,
/// `service_dflash_handback`, `resume_dflash_handback`, and the session's
/// close).
pub(crate) fn pooled_dflash_target(model: &LoadedModel) -> Option<&Qwen4ExpVLModel> {
    pooled_dflash_target_on(model, mlxcel_core::metal_is_available())
}

/// [`pooled_dflash_target`] for a given backend.
pub(crate) fn pooled_dflash_target_on(
    model: &LoadedModel,
    metal: bool,
) -> Option<&Qwen4ExpVLModel> {
    match model {
        LoadedModel::Qwen4ExpVLM(vl) if !metal => Some(vl),
        _ => None,
    }
}

/// A burst that handed a classic run to the scheduler: the round loop's
/// suspended state, the drafter it owns, and what the diagnostics line of the
/// finished request reports.
pub(crate) struct PooledDFlashSession {
    generator: DFlashGenerator,
    handoff: ClassicHandoff,
    /// The tap layers the drafter reads, which the scheduler's decode steps
    /// capture while the session waits.
    taps: Vec<usize>,
    prefill_verify_ms: f64,
    first_bonus_ms: f64,
    first_hidden_ms: f64,
}

impl PooledDFlashSession {
    /// The classic run the scheduler decodes before it hands the sequence
    /// back.
    pub(crate) fn handoff(&self) -> ClassicHandoff {
        self.handoff
    }

    /// The target layers whose rows the drafter reads.
    pub(crate) fn taps(&self) -> &[usize] {
        &self.taps
    }

    /// End the session of a request the scheduler finished, or keeps, in
    /// classic decode: `classic_steps` tokens came from its decode step
    /// since the handoff, in `classic_ms`. Returns the drafter to its slot
    /// and logs the request's diagnostics.
    ///
    /// Used by: `BatchScheduler::close_dflash_handback`.
    pub(crate) fn close(
        self,
        target: &Qwen4ExpVLModel,
        drafter_slot: &mut WorkerDrafterSlot,
        classic_steps: usize,
        classic_ms: f64,
    ) -> Option<SpeculativeStats> {
        let Self {
            mut generator,
            prefill_verify_ms,
            first_bonus_ms,
            first_hidden_ms,
            ..
        } = self;
        let diagnostics = generator.abandon_suspended(classic_steps, classic_ms);
        drafter_slot.return_drafter(generator.into_drafter(), target as &dyn LanguageModel);
        diagnostics.and_then(|diagnostics| {
            report(
                &diagnostics,
                prefill_verify_ms,
                first_bonus_ms,
                first_hidden_ms,
            )
        })
    }
}

/// How a segment of a pooled burst ended.
pub(crate) enum PooledRun {
    /// The request is over; the acceptance counters of its verify rounds.
    Finished(Option<SpeculativeStats>),
    /// The scheduler decodes a classic run and resumes or closes the session.
    HandedBack(Box<PooledDFlashSession>),
}

/// What [`start_pooled_dflash`] needs of the request.
pub(crate) struct PooledRequest<'a> {
    pub(crate) seq_id: SequenceId,
    pub(crate) prompt_tokens: &'a [i32],
    /// Prompt tokens the layer state already holds (an adopted prompt-cache
    /// prefix), below the prompt length.
    pub(crate) adopted: usize,
    pub(crate) sampling: &'a SamplingConfig,
    pub(crate) token_history: &'a [i32],
    pub(crate) eos_token_ids: &'a [i32],
    pub(crate) block_size: u32,
    pub(crate) max_tokens: usize,
    pub(crate) cancel: &'a AtomicBool,
    pub(crate) logprobs_config: &'a mlxcel_core::sampling::LogprobsConfig,
    pub(crate) prefill_partition: (PrefillChunk, PrefillSplits),
    pub(crate) prefill_capture: Option<PrefillCapture<'a>>,
    /// Hand classic runs to the scheduler's decode step.
    pub(crate) classic_handoff: bool,
}

/// DFlash B = 1 burst of `request` on `target` over `state`, the sequence's
/// pool-owned layer state: `dflash_target::run_dflash_on_target` with the
/// state borrowed instead of built, the prefill started past the adopted
/// prefix, and the classic handoff.
///
/// The gates, the first bonus and the observer contract are those of
/// `run_dflash_on_target`; see there.
///
/// Used by: `speculative_burst::run_dflash_burst`.
pub(crate) fn start_pooled_dflash(
    target: &Qwen4ExpVLModel,
    state: &mut [LayerState],
    request: PooledRequest<'_>,
    owned_drafter: Box<dyn Drafter>,
    drafter_slot: &mut WorkerDrafterSlot,
    observer: &mut RoundObserver<'_>,
) -> Result<PooledRun, BurstOutcome> {
    let PooledRequest {
        seq_id,
        prompt_tokens,
        adopted,
        sampling,
        token_history,
        eos_token_ids,
        block_size,
        max_tokens,
        cancel,
        logprobs_config,
        prefill_partition,
        prefill_capture,
        classic_handoff,
    } = request;
    if adopted >= prompt_tokens.len() {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(
            "DFlash speculative burst got no prompt token to forward; there is no last \
             position to sample the first bonus from"
                .to_string(),
        ));
    }
    let target_lm = target as &dyn LanguageModel;
    let pairing_error = owned_drafter
        .validate_target_compat(target_lm)
        .err()
        .map(|e| e.to_string())
        .or_else(|| target_family_pairing_error::<Qwen4ExpVLModel>(owned_drafter.as_ref()))
        .or_else(|| target.drafter_pairing_error(owned_drafter.as_ref()));
    if let Some(reason) = pairing_error {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(format!(
            "DFlash drafter incompatible with target: {reason}"
        )));
    }

    let sequence_target = Qwen4ExpSequenceDFlashTarget::new(target, seq_id);
    let capture_layer_ids = owned_drafter
        .dflash_target_layer_ids()
        .map(<[usize]>::to_vec)
        .unwrap_or_default();
    let suffix = &prompt_tokens[adopted..];
    let suffix_arr = mlxcel_core::from_slice_i32(suffix, &[1, suffix.len() as i32]);
    let prefill_verify_start = Instant::now();
    let (chunk, boundary) = prefill_partition;
    let Some(verify_out) = target.text_model.dflash_prefill_for_sequence(
        &suffix_arr,
        seq_id,
        state,
        &capture_layer_ids,
        adopted,
        chunk,
        boundary,
        owned_drafter.context_window(),
        prefill_capture.as_ref(),
        cancel,
    ) else {
        drafter_slot.restore_unused(owned_drafter);
        tracing::info!("DFlash prefill stopped: request cancelled (client disconnected)");
        return Err(BurstOutcome::Cancelled);
    };
    let prefill_verify_ms = prefill_verify_start.elapsed().as_secs_f64() * 1000.0;

    // First bonus from the last-position logits, under the request's sampler
    // and penalty history, as `run_dflash_on_target` draws it.
    seed_key_sequence_if_read(sampling);
    let first_bonus_start = Instant::now();
    let (first_bonus_arr, first_bonus_adjusted_logits) =
        mlxcel_core::sampling::sample_token_optimized_at(
            verify_out.logits(),
            sampling,
            token_history,
            prompt_tokens.len(),
        );
    mlxcel_core::eval(&first_bonus_arr);
    let first_bonus = mlxcel_core::item_i32(&first_bonus_arr);
    let first_bonus_lp = mlxcel_core::sampling::compute_logprobs(
        &first_bonus_adjusted_logits,
        first_bonus,
        logprobs_config,
    );
    let first_bonus_ms = first_bonus_start.elapsed().as_secs_f64() * 1000.0;

    let first_hidden_start = Instant::now();
    let hidden_states = verify_out.hidden_states();
    if hidden_states.is_empty() {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(
            "DFlash prefill returned no captured hidden layers".to_string(),
        ));
    }
    // Every captured row: the suffix past an adopted prefix, or the newest
    // window of a long prompt. The drafter is told how many rows precede it.
    let first_hidden = concat_captured_hidden(hidden_states);
    let first_context_start = first_context_start(
        FirstHiddenRows::EveryPromptRow,
        prompt_tokens.len(),
        &first_hidden,
    );
    let first_hidden_ms = first_hidden_start.elapsed().as_secs_f64() * 1000.0;
    drop(verify_out);

    let first_logprob: &[_] = if logprobs_config.enabled {
        &[first_bonus_lp]
    } else {
        &[]
    };
    if observer(0, &[first_bonus], first_logprob).is_break() {
        drafter_slot.restore_unused(owned_drafter);
        return Ok(PooledRun::Finished(None));
    }

    let mut generator = DFlashGenerator::new(
        owned_drafter,
        sampling.clone(),
        block_size,
        DEFAULT_MASK_TOKEN_ID,
    );
    generator.set_token_history(token_history.to_vec());
    generator.set_prompt_len(prompt_tokens.len());
    generator.set_first_context_start(first_context_start);
    generator.set_classic_handoff(classic_handoff);
    if let Some(widths) =
        target.b1_exact_widths(block_size as usize, drafter_slot.is_dflash2_drafter())
    {
        generator.set_probed_widths(widths);
    }
    let result = generator.run_observed(
        &sequence_target,
        target_lm,
        state,
        first_bonus,
        first_hidden,
        eos_token_ids,
        max_tokens,
        cancel,
        logprobs_config,
        observer,
    );
    conclude(
        target,
        drafter_slot,
        PooledDFlashSession {
            generator,
            handoff: ClassicHandoff {
                steps: 0,
                resumes: false,
            },
            taps: capture_layer_ids,
            prefill_verify_ms,
            first_bonus_ms,
            first_hidden_ms,
        },
        result,
    )
}

/// Continue `session` after the scheduler decoded `classic_tokens` (the
/// tokens after the last one the burst emitted, in order) in `classic_ms`,
/// capturing `classic_rows`, the drafter's row of each of those steps.
/// `state` holds every one of the tokens but the last.
///
/// Used by: `speculative_burst::resume_burst_b1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resume_pooled_dflash(
    target: &Qwen4ExpVLModel,
    state: &mut [LayerState],
    seq_id: SequenceId,
    mut session: Box<PooledDFlashSession>,
    classic_tokens: &[i32],
    classic_rows: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    classic_ms: f64,
    eos_token_ids: &[i32],
    max_tokens: usize,
    drafter_slot: &mut WorkerDrafterSlot,
    cancel: &AtomicBool,
    logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
    observer: &mut RoundObserver<'_>,
) -> Result<PooledRun, BurstOutcome> {
    let sequence_target = Qwen4ExpSequenceDFlashTarget::new(target, seq_id);
    let result = session.generator.resume_observed(
        &sequence_target,
        state,
        classic_tokens,
        classic_rows,
        classic_ms,
        eos_token_ids,
        max_tokens,
        cancel,
        logprobs_config,
        observer,
    );
    conclude(target, drafter_slot, *session, result)
}

/// Turn a round-loop segment's result into the burst's: a handoff keeps the
/// session, anything else returns the drafter to its slot and reports.
fn conclude(
    target: &Qwen4ExpVLModel,
    drafter_slot: &mut WorkerDrafterSlot,
    mut session: PooledDFlashSession,
    result: Result<DFlashRunOutput, DrafterError>,
) -> Result<PooledRun, BurstOutcome> {
    match result {
        Ok(DFlashRunOutput {
            handoff: Some(handoff),
            ..
        }) if session.generator.is_suspended() => {
            session.handoff = handoff;
            Ok(PooledRun::HandedBack(Box::new(session)))
        }
        Ok(output) => {
            let PooledDFlashSession {
                generator,
                prefill_verify_ms,
                first_bonus_ms,
                first_hidden_ms,
                ..
            } = session;
            drafter_slot.return_drafter(generator.into_drafter(), target as &dyn LanguageModel);
            tracing::debug!(accept_lens = ?output.accept_lens, "DFlash accept lengths");
            Ok(PooledRun::Finished(report(
                &output.diagnostics,
                prefill_verify_ms,
                first_bonus_ms,
                first_hidden_ms,
            )))
        }
        Err(e) => {
            drafter_slot.return_drafter(
                session.generator.into_drafter(),
                target as &dyn LanguageModel,
            );
            Err(BurstOutcome::Error(format!(
                "DFlash round loop failed: {e}"
            )))
        }
    }
}

/// The request's `DFlash diagnostics` line and Prometheus counters, as
/// `run_dflash_on_target` reports them, plus the handed classic steps.
fn report(
    diagnostics: &DFlashDiagnostics,
    prefill_verify_ms: f64,
    first_bonus_ms: f64,
    first_hidden_ms: f64,
) -> Option<SpeculativeStats> {
    super::observability::spec_counters::record(
        diagnostics.proposed_tokens,
        diagnostics.accepted_tokens,
        diagnostics.rounds,
    );
    tracing::info!(
        block_size = diagnostics.block_size,
        rounds = diagnostics.rounds,
        proposed_tokens = diagnostics.proposed_tokens,
        accepted_tokens = diagnostics.accepted_tokens,
        acceptance_rate = diagnostics.acceptance_rate(),
        emitted_per_verify = diagnostics.emitted_per_verify(),
        zero_accept_rounds = diagnostics.zero_accept_rounds,
        partial_accept_rounds = diagnostics.partial_accept_rounds,
        full_accept_rounds = diagnostics.full_accept_rounds,
        classic_steps = diagnostics.classic_steps,
        handed_classic_steps = diagnostics.handed_classic_steps,
        handed_classic_ms = diagnostics.handed_classic_time_ms,
        prefill_verify_ms,
        first_bonus_ms,
        first_hidden_ms,
        bind_reset_ms = diagnostics.bind_reset_time_ms,
        draft_ms = diagnostics.draft_time_ms,
        verify_ms = diagnostics.verify_time_ms,
        target_argmax_sync_ms = diagnostics.target_argmax_time_ms,
        logprobs_ms = diagnostics.logprobs_time_ms,
        walk_ms = diagnostics.walk_time_ms,
        hidden_concat_ms = diagnostics.hidden_concat_time_ms,
        rollback_ms = diagnostics.rollback_time_ms,
        decode_ms = diagnostics.total_decode_time_ms,
        "DFlash diagnostics"
    );
    SpeculativeStats::from_counts(
        DrafterKind::Dflash,
        diagnostics.rounds,
        diagnostics.proposed_tokens,
        diagnostics.accepted_tokens,
    )
}

#[cfg(test)]
#[path = "dflash_pooled_tests.rs"]
mod tests;
