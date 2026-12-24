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

//! A window of concurrent requests that each keep their own caches, prompt
//! length and budget (issue #4260): Muse Glimmer with its assistant drafter.
//!
//! The rows are prefilled one after another, each as its own B = 1 burst
//! prefills, and then share one draft and one verify forward per round
//! (`mlxcel_core::drafter::dflash::round_loop_rows`). A request's text is the
//! text of its B = 1 burst, sampled and penalized requests included, except a
//! seeded one with a truncation filter (issue #4306). Each row is finalized
//! the moment it ends, so a short request is answered while the longer ones
//! go on.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use mlxcel_core::drafter::dflash::{DFlashRow, DFlashRowsGenerator, RowSpeculativeTarget};
use mlxcel_core::drafter::{Drafter, DrafterKind};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::generation_policy::{
    initial_token_history, merged_eos_token_ids, seed_key_sequence_if_read,
};
use mlxcel_core::prefill_plan::{PrefillChunk, PrefillSplits};

use super::dflash_batched_width::{row_window_target, row_window_widths};
use super::dflash_target::{
    DFlashTargetModel, DFlashVerifyOutput, batched_max_tokens_within_context,
    concat_captured_hidden, first_context_start, target_family_pairing_error,
};
use super::sequence::{SequenceInfo, SequenceState};
use super::speculative_burst::{
    BatchedBurstFinalized, BatchedBurstRow, BurstContext, BurstOutcome, WorkerDrafterSlot,
    emit_error_and_finalize, finalize_burst_success,
};
use crate::LoadedModel;
use crate::server::model_provider::SpeculativeStats;

/// One request of a window as the burst sees it.
pub(crate) struct RowRequest {
    pub(crate) prompt: Vec<i32>,
    /// The snapshot boundaries classic decode splits this prompt at.
    pub(crate) prefill_splits: PrefillSplits,
    pub(crate) max_tokens: usize,
    pub(crate) cancel: Arc<AtomicBool>,
}

/// What one finished row hands back.
pub(crate) struct RowBurst {
    /// Every token of the row, the first bonus included.
    pub(crate) tokens: Vec<i32>,
    /// When the window's prefill ended and every row had its first token.
    pub(crate) prefill_end: Instant,
    pub(crate) speculative: Option<SpeculativeStats>,
}

/// Prefill `rows` one by one and run them as one window on `target`, calling
/// `on_row(index, burst)` as each ends (a row cancelled before its own prefill
/// ends is dropped and never reported). Each prompt is forwarded in the pieces
/// `prefill_chunk` and the row's own splits give it. `block_size` is the
/// B = 1 ceiling, which sizes each row's speculative buffers as its own burst
/// would, and `widths` the exact widths per live row count
/// ([`row_window_widths`]).
///
/// Used by: [`run_row_window`] on both Muse targets.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_dflash_rows_on_target<T>(
    target: &T,
    rows: &[RowRequest],
    sampling: &SamplingConfig,
    eos_token_ids: &[i32],
    drafter: Box<dyn Drafter>,
    prefill_chunk: PrefillChunk,
    block_size: u32,
    widths: Vec<Vec<usize>>,
    drafter_slot: &mut WorkerDrafterSlot,
    on_row: &mut dyn FnMut(usize, RowBurst),
) -> Result<(), BurstOutcome>
where
    T: DFlashTargetModel + RowSpeculativeTarget,
{
    // The gates of the B = 1 arm (`run_dflash_on_target`), before any forward:
    // a mismatched pairing would end the process inside MLX.
    let refusal = if rows.is_empty() || rows.iter().any(|row| row.prompt.is_empty()) {
        Some("the window holds no row or an empty prompt".to_string())
    } else {
        drafter
            .validate_target_compat(target as &dyn LanguageModel)
            .err()
            .map(|e| e.to_string())
            .or_else(|| target_family_pairing_error::<T>(drafter.as_ref()))
            .or_else(|| target.drafter_pairing_error(drafter.as_ref()))
            .map(|reason| format!("DFlash drafter incompatible with target: {reason}"))
    };
    if let Some(reason) = refusal {
        drafter_slot.restore_unused(drafter);
        return Err(BurstOutcome::Error(reason));
    }

    let capture_layer_ids = drafter
        .dflash_target_layer_ids()
        .filter(|ids| !ids.is_empty())
        .map(<[usize]>::to_vec)
        .unwrap_or_else(|| target.capture_layer_ids().to_vec());
    let context_rows = drafter.context_window();
    // A request cancelled while earlier rows were prefilled costs no prefill
    // of its own, and one cancelled during its own costs no further piece;
    // its row is not reported.
    let mut served: Vec<usize> = Vec::with_capacity(rows.len());
    let live: Vec<DFlashRow<'_, T::Cache>> = rows
        .iter()
        .enumerate()
        .filter(|(_, row)| !row.cancel.load(Ordering::Relaxed))
        .filter_map(|(index, row)| {
            let mut caches = target.make_dflash_caches();
            target.enable_speculative_buffers(&mut caches, block_size as usize);
            let input = mlxcel_core::from_slice_i32(&row.prompt, &[1, row.prompt.len() as i32]);
            // Every row's prompt context is held until the first shared
            // draft, and five streams of a 30B target are five times the size
            // of the KV of the same tokens: keep what the drafter reads.
            let out = target.prefill_burst(
                &input,
                &mut caches,
                &capture_layer_ids,
                prefill_chunk,
                row.prefill_splits,
                context_rows,
                &row.cancel,
            )?;
            served.push(index);
            let hidden = concat_captured_hidden(out.hidden_states());
            let first_hidden_start =
                first_context_start(T::first_hidden_rows(), row.prompt.len(), &hidden);
            let rows = mlxcel_core::array_shape(out.logits())[1];
            let last = mlxcel_core::utils::slice_axis(out.logits(), 1, rows - 1, rows);
            mlxcel_core::eval(&hidden);
            // The global key sequence starts from the row's seed at its first
            // draw, as in `finish_prefill` (#347), when the row reads it at all.
            seed_key_sequence_if_read(sampling);
            let first = mlxcel_core::sampling::sample_seed_rows_keyed(
                &last,
                sampling,
                std::slice::from_ref(&row.prompt),
            );
            Some(DFlashRow {
                caches,
                first_bonus: first[0],
                prompt_len: row.prompt.len(),
                history: initial_token_history(&row.prompt, sampling.needs_token_history()),
                first_hidden: hidden,
                first_hidden_start,
                max_tokens: row.max_tokens,
                cancel: &row.cancel,
            })
        })
        .collect();
    let first_bonus: Vec<i32> = live.iter().map(|row| row.first_bonus).collect();
    let prefill_end = Instant::now();

    let mut generator = DFlashRowsGenerator::new(drafter, sampling.clone(), widths);
    let run = generator.run(
        target,
        target as &dyn LanguageModel,
        live,
        eos_token_ids,
        &mut |index, out| {
            let rounds = out.drafted_rounds + out.classic_steps;
            super::observability::spec_counters::record(
                out.proposed_tokens,
                out.accepted_tokens,
                rounds,
            );
            let mut tokens = Vec::with_capacity(out.tokens.len() + 1);
            tokens.push(first_bonus[index]);
            tokens.extend(out.tokens);
            on_row(
                served[index],
                RowBurst {
                    tokens,
                    prefill_end,
                    speculative: SpeculativeStats::from_counts(
                        DrafterKind::Dflash,
                        rounds,
                        out.proposed_tokens,
                        out.accepted_tokens,
                    ),
                },
            );
        },
    );
    drafter_slot.return_drafter(generator.into_drafter(), target as &dyn LanguageModel);
    let summary = run.map_err(|e| BurstOutcome::Error(format!("DFlash row window failed: {e}")))?;
    tracing::info!(
        rows = rows.len(),
        block_size,
        drafted_rounds = summary.drafted_rounds,
        classic_steps = summary.classic_steps,
        emitted_tokens = summary.emitted_tokens,
        decode_ms = summary.decode_time_ms,
        "DFlash row window diagnostics"
    );
    tracing::debug!(shapes = ?summary.round_shapes, "DFlash row window (rows, width) per round");
    Ok(())
}

/// Serve `seqs` as one row window, or return them for classic decode when a
/// gate declines (windows switched off, a multimodal row, no exact width at
/// this row count, a drafter that drafts one sequence at a time).
///
/// Used by: `speculative_burst::try_run_burst_batched`.
#[allow(clippy::result_large_err)]
pub(super) fn run_row_window(
    mut ctx: BurstContext<'_>,
    mut seqs: Vec<SequenceInfo>,
    block_size: u32,
    burst_start: Instant,
) -> Result<BatchedBurstFinalized, Vec<SequenceInfo>> {
    let decline = |seqs: Vec<SequenceInfo>, reason: &str| {
        let ids: Vec<String> = seqs.iter().map(|seq| seq.seq_id.to_string()).collect();
        tracing::warn!(
            "DFlash window declined for seqs [{}]: {reason}; falling back to classic decode",
            ids.join(", ")
        );
        Err(seqs)
    };
    if !crate::models::muse_glimmer::batched_dflash_enabled() {
        return decline(
            seqs,
            "MLXCEL_DFLASH_GLIMMER_BATCH=0 keeps bursts at one request",
        );
    }
    if seqs
        .iter()
        .any(|seq| seq.vlm_embeddings.is_some() || !seq.images.is_empty() || !seq.audio.is_empty())
    {
        return decline(seqs, "a row carries multimodal input");
    }
    // Memoized verdicts only (issue #4172): the startup warm measured every
    // window size the worker can form.
    let widths = row_window_target(ctx.model)
        .map(|target| row_window_widths(target, seqs.len(), block_size))
        .unwrap_or_default();
    if widths.last().is_none_or(Vec::is_empty) {
        return decline(
            seqs,
            "no verify width reproduces the decode chain at this row count on this host, or the \
             startup warm did not cover it",
        );
    }

    let mut finished = Vec::with_capacity(seqs.len());
    let drafter = ctx.drafter_slot.ensure_loaded().and_then(|load| {
        if let Some(load) = load {
            for seq in &mut seqs {
                seq.created_at += load;
            }
        }
        ctx.drafter_slot
            .take()
            .ok_or_else(|| "drafter slot empty after ensure_loaded".to_string())
    });
    let drafter = match drafter {
        Ok(drafter) => drafter,
        Err(reason) => {
            for seq in seqs {
                finished.push(failed_row(&seq));
                emit_error_and_finalize(ctx.reborrow(), seq, &reason);
            }
            return Ok(BatchedBurstFinalized { rows: finished });
        }
    };
    if !drafter.drafts_rows() {
        ctx.drafter_slot.restore_unused(drafter);
        return decline(seqs, "the drafter drafts one sequence at a time");
    }

    let sampling = seqs[0].sampling.clone();
    let eos = merged_eos_token_ids(ctx.model.eos_token_ids(), &sampling.stop_token_ids);
    let requests: Vec<RowRequest> = seqs
        .iter_mut()
        .enumerate()
        .map(|(row, seq)| {
            seq.prefill_start = Some(burst_start);
            RowRequest {
                prompt: seq.prompt_tokens.clone(),
                prefill_splits: ctx.prefill_boundaries.get(row).copied().unwrap_or_default(),
                max_tokens: batched_max_tokens_within_context(
                    seq.max_tokens,
                    seq.prompt_tokens.len(),
                    ctx.context_bound,
                ),
                cancel: seq.cancelled.clone(),
            }
        })
        .collect();
    let mut waiting: Vec<Option<SequenceInfo>> = seqs.into_iter().map(Some).collect();
    let model = ctx.model;
    let run = {
        // Finalizing a row reads the context but never the drafter, which the
        // round loop holds: give it a slot of its own.
        let mut no_drafter =
            WorkerDrafterSlot::from_dispatch(&crate::server::SpeculativeDispatch::Disabled);
        let (tokenizer, dispatch, context_bound) = (ctx.tokenizer, ctx.dispatch, ctx.context_bound);
        let prefill_chunk_size = ctx.prefill_chunk_size;
        let mut on_row = |index: usize, burst: RowBurst| {
            let Some(mut seq) = waiting[index].take() else {
                return;
            };
            let row_ctx = BurstContext {
                model,
                layer_state: None,
                tokenizer,
                drafter_slot: &mut no_drafter,
                dispatch,
                profile_probe_rounds: 0,
                prefill_chunk_size,
                prefill_boundary: PrefillSplits::NONE,
                context_bound,
                prefill_boundaries: Vec::new(),
                prefill_capture: None,
            };
            if let Err(err) = seq.state.transition_to(SequenceState::Prefilling) {
                finished.push(failed_row(&seq));
                emit_error_and_finalize(row_ctx, seq, &format!("State transition error: {err}"));
                return;
            }
            let seq_id = seq.seq_id;
            let done = finalize_burst_success(
                row_ctx,
                seq,
                burst.tokens,
                Vec::new(),
                burst.prefill_end,
                burst.speculative,
            );
            finished.push(BatchedBurstRow {
                seq_id,
                tokens_generated: done.tokens_generated,
                prompt_tokens: done.prompt_tokens,
                generated_tokens: done.generated_tokens,
                healthy_finish: done.healthy_finish,
            });
        };
        macro_rules! drive {
            ($target:expr) => {
                run_dflash_rows_on_target(
                    $target,
                    &requests,
                    &sampling,
                    &eos,
                    drafter,
                    prefill_chunk_size,
                    block_size,
                    widths,
                    ctx.drafter_slot,
                    &mut on_row,
                )
            };
        }
        match model {
            LoadedModel::MuseGlimmerVLM(m) => drive!(m),
            LoadedModel::MuseGlimmer(m) => drive!(m),
            _ => {
                ctx.drafter_slot.restore_unused(drafter);
                Err(BurstOutcome::Error("not a row-window target".to_string()))
            }
        }
    };
    // Rows already answered keep their answer; a failure ends the others.
    let reason = match run {
        Ok(()) => "the window ended without this row".to_string(),
        Err(BurstOutcome::Error(reason)) => reason,
        Err(BurstOutcome::DeclineToClassic) => "the window was declined midway".to_string(),
        Err(BurstOutcome::Cancelled) => "the window was cancelled midway".to_string(),
    };
    for seq in waiting.into_iter().flatten() {
        finished.push(failed_row(&seq));
        // Cancelled before its prefill ended: dropped, as admission drops a
        // cancelled queue head.
        if !seq.cancelled.load(Ordering::Relaxed) {
            emit_error_and_finalize(ctx.reborrow(), seq, &reason);
        }
    }
    Ok(BatchedBurstFinalized { rows: finished })
}

/// The payload of a row that ended in an error: nothing to donate.
fn failed_row(seq: &SequenceInfo) -> BatchedBurstRow {
    BatchedBurstRow {
        seq_id: seq.seq_id,
        tokens_generated: 0,
        prompt_tokens: Vec::new(),
        generated_tokens: Vec::new(),
        healthy_finish: false,
    }
}

#[cfg(test)]
#[path = "dflash_rows_tests.rs"]
mod tests;
