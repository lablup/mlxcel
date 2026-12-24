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

//! DFlash round loop over a window of rows that each keep their own caches
//! (issue #4260).
//!
//! `super::round_loop_batched` holds one batched cache for the window, so its
//! rows need one prompt length, and a target whose caches cannot diverge row
//! by row also commits one accept count per round. Here every row owns the
//! cache vector its own B = 1 burst would have. A round still runs one draft
//! and one verify forward, `[rows, width]`: the target shares the weight
//! products across the rows, which is what batching amortizes, and updates
//! and attends each row's cache on its own
//! ([`RowSpeculativeTarget::verify_forward_rows`]). So the rows of a window
//! may differ in prompt length and in remaining budget, each commits its own
//! accept count, and a row that finishes leaves the batch, which gets
//! narrower for the rest.
//!
//! The width of a round comes from the policy the B = 1 loop runs
//! ([`super::width_policy::ExpectedThroughputWidth::over_widths`]), fed with
//! every live row's accept count and the time of the whole round. Its
//! candidates are the widths the target's exactness gate passed at the
//! window's current row count, plus a classic step: one token for every live
//! row, no draft. The costs are measured again when a row leaves, because the
//! time of a round depends on the row count.
//!
//! What a row emits is its own B = 1 text: at temperature 0 every token is
//! the argmax of a row whose logits equal that request's decode chain, at any
//! row count and width the gate passed. Under a sampler (temperature,
//! penalties) every row is sampled as its own request would be, from its own
//! history and positions, by the rule of [`super::sampled_verify`] (issue
//! #4306). The one difference is a seeded request with a truncation filter:
//! it draws from the seed and the token's position instead of the global key
//! sequence, so its text repeats but is not the B = 1 text.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cxx::UniquePtr;

use super::round_loop::{SpeculativeTarget, speculative_walk, stream_must_reproduce};
use super::sampled_verify::{
    sample_window_row, sample_window_token, sampled_verify_serves, uses_sampled_verify,
};
use super::width_policy::{ExpectedThroughputWidth, adaptive_width_enabled};
use crate::drafter::{Drafter, DrafterError, RowDraftInput};
use crate::ffi::{self, MlxArray};
use crate::generate::{LanguageModel, SamplingConfig};
use crate::sampling::SamplerState;
use crate::speculative::round_observer::{RoundObserver, run_to_end};

/// A [`SpeculativeTarget`] that verifies rows holding separate caches in one
/// forward.
///
/// Used by: [`DFlashRowsGenerator`]; implemented by the Muse Glimmer targets.
pub trait RowSpeculativeTarget: SpeculativeTarget {
    /// One verify forward over `[rows, width]` tokens, row `r` continuing
    /// `rows[r]` from that cache's own offset. Row `r` of the output must
    /// equal the `[1, width]` verify of that row alone, bit for bit, wherever
    /// the target's gate passed `(rows, width)`.
    fn verify_forward_rows(
        &self,
        input: &MlxArray,
        rows: &mut [&mut [Self::Cache]],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut;

    /// One classic decode step for every row (`[rows, 1]`), with
    /// `reproducible` as in [`SpeculativeTarget::classic_step_forward`].
    fn classic_step_rows(
        &self,
        input: &MlxArray,
        rows: &mut [&mut [Self::Cache]],
        capture_layer_ids: &[usize],
        reproducible: bool,
    ) -> Self::VerifyOut;
}

/// One request of a window, prefilled.
pub struct DFlashRow<'a, C> {
    /// The row's own per-layer caches, holding its prompt.
    pub caches: Vec<C>,
    /// The token sampled from the prompt's last logits; the caller emits it.
    pub first_bonus: i32,
    /// The prompt's token count, `first_bonus` excluded: a sampled draw is
    /// placed by its absolute position.
    pub prompt_len: usize,
    /// The history before `first_bonus`: the prompt when the sampler reads
    /// history (penalties, DRY), empty otherwise.
    pub history: Vec<i32>,
    /// `[1, S, dim]` captured prompt hidden rows for the drafter's context:
    /// every row, or at least the newest [`Drafter::context_window`].
    pub first_hidden: UniquePtr<MlxArray>,
    /// Prompt rows before the first row of `first_hidden`.
    pub first_hidden_start: usize,
    /// Emission budget, `first_bonus` included.
    pub max_tokens: usize,
    /// Set when the client is gone; checked once per round.
    pub cancel: &'a AtomicBool,
}

/// What one row emitted.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DFlashRowOutput {
    /// Emitted tokens, `first_bonus` excluded.
    pub tokens: Vec<i32>,
    /// Drafted rounds this row took part in.
    pub drafted_rounds: usize,
    /// Classic steps this row took.
    pub classic_steps: usize,
    pub proposed_tokens: usize,
    pub accepted_tokens: usize,
}

/// Window totals of one run.
#[derive(Debug, Clone, Default)]
pub struct DFlashRowsSummary {
    pub drafted_rounds: usize,
    /// Classic steps of the window (each emits one token per live row).
    pub classic_steps: usize,
    pub emitted_tokens: usize,
    pub decode_time_ms: f64,
    /// Verify widths of the drafted rounds with their row count, in order.
    pub round_shapes: Vec<(usize, usize)>,
}

struct LiveRow<'a, C> {
    /// Index in the caller's window.
    index: usize,
    caches: Vec<C>,
    bonus: i32,
    /// Absolute position of the next token.
    position: usize,
    /// Every token before the next one, kept only for a sampler that reads it.
    history: Option<Vec<i32>>,
    /// The row's own penalty state, following `history`.
    sampler_state: Option<SamplerState>,
    /// Committed hidden rows the drafter has not consumed, oldest first.
    pending_hidden: Vec<UniquePtr<MlxArray>>,
    /// Committed rows dropped before the oldest pending one.
    skipped: usize,
    /// Tokens this row may still emit.
    remaining: usize,
    cancel: &'a AtomicBool,
    out: DFlashRowOutput,
    done: bool,
}

impl<C> LiveRow<'_, C> {
    /// Emit `tokens` up to the budget or a stop token and show `observer` what
    /// was emitted. The row is done at any of the three.
    fn emit(&mut self, tokens: &[i32], stop_tokens: &[i32], observer: &mut RoundObserver<'_>) {
        let seen = self.out.tokens.len();
        for &token in tokens {
            if self.done {
                break;
            }
            self.out.tokens.push(token);
            self.bonus = token;
            self.position += 1;
            if let Some(history) = &mut self.history {
                history.push(token);
            }
            self.remaining -= 1;
            self.done = self.remaining == 0 || stop_tokens.contains(&token);
        }
        self.done |= observer(self.index, &self.out.tokens[seen..], &[]).is_break();
    }

    /// Drop the oldest pending rows a drafter with a `window`-row context
    /// would not see. Without this a window at a row count that has no exact
    /// width keeps one hidden row per token until its requests end.
    fn bound_pending(&mut self, window: usize) {
        let rows = |hidden: &UniquePtr<MlxArray>| ffi::array_shape(hidden)[1] as usize;
        let mut held: usize = self.pending_hidden.iter().map(rows).sum();
        let mut unseen = 0;
        for hidden in &self.pending_hidden {
            let oldest = rows(hidden);
            if held - oldest < window {
                break;
            }
            held -= oldest;
            self.skipped += oldest;
            unseen += 1;
        }
        self.pending_hidden.drain(..unseen);
    }
}

/// The round-loop driver. See the module docs.
pub struct DFlashRowsGenerator {
    drafter: Box<dyn Drafter>,
    sampler: SamplingConfig,
    /// `widths[n]` holds the drafted widths the exactness gate passed at `n`
    /// live rows. A count past the end, or an empty list, never drafts.
    widths: Vec<Vec<usize>>,
    adaptive: bool,
}

impl DFlashRowsGenerator {
    /// `widths[n]` are the verify widths the target's gate passed for `n`
    /// rows; index 0 is unused.
    pub fn new(
        drafter: Box<dyn Drafter>,
        sampler: SamplingConfig,
        widths: Vec<Vec<usize>>,
    ) -> Self {
        Self {
            drafter,
            sampler,
            widths,
            adaptive: adaptive_width_enabled(),
        }
    }

    /// Hold the drafter's starting width instead of adapting it, whatever
    /// `MLXCEL_DFLASH_ADAPTIVE_WIDTH` says. For measurement and tests.
    #[must_use]
    pub fn with_adaptive_width(mut self, adaptive: bool) -> Self {
        self.adaptive = adaptive;
        self
    }

    /// Return the drafter for the next burst.
    pub fn into_drafter(self) -> Box<dyn Drafter> {
        self.drafter
    }

    /// Run every row to its end. `on_finished(index, output)` is called as
    /// each row stops (budget, stop token or cancel), while the others go on,
    /// so a short request does not wait for a long one.
    ///
    /// # Errors
    ///
    /// Propagates [`DrafterError`]. Rows already reported through
    /// `on_finished` are complete; the others are lost.
    pub fn run<T: RowSpeculativeTarget>(
        &mut self,
        target: &T,
        target_lm: &dyn LanguageModel,
        rows: Vec<DFlashRow<'_, T::Cache>>,
        stop_tokens: &[i32],
        on_finished: &mut dyn FnMut(usize, DFlashRowOutput),
    ) -> Result<DFlashRowsSummary, DrafterError> {
        self.run_observed(
            target,
            target_lm,
            rows,
            stop_tokens,
            &mut run_to_end,
            on_finished,
        )
    }

    /// [`Self::run`] with `observer` called for each row after every round and
    /// every classic step, by the row's index in `rows`. A `Break` ends that
    /// row, which is then reported through `on_finished` before the next round.
    /// Each row's `first_bonus` is the caller's, so the observer never sees it.
    ///
    /// # Errors
    ///
    /// As [`Self::run`].
    pub fn run_observed<T: RowSpeculativeTarget>(
        &mut self,
        target: &T,
        target_lm: &dyn LanguageModel,
        rows: Vec<DFlashRow<'_, T::Cache>>,
        stop_tokens: &[i32],
        observer: &mut RoundObserver<'_>,
        on_finished: &mut dyn FnMut(usize, DFlashRowOutput),
    ) -> Result<DFlashRowsSummary, DrafterError> {
        if !self.drafter.drafts_rows() {
            return Err(DrafterError::DraftFailed {
                reason: "this drafter does not draft a window of separate rows".to_string(),
            });
        }
        // The server never forms such a window; the argmax walk would serve it
        // as a greedy request.
        if self.drafter.supports_sampled_verify() && !sampled_verify_serves(&self.sampler) {
            return Err(DrafterError::DraftFailed {
                reason: "a window cannot carry a feedback sampler's state (Mirostat, adaptive-p)"
                    .to_string(),
            });
        }
        let sampled = uses_sampled_verify(self.drafter.as_ref(), &self.sampler);
        let keeps_history = sampled && self.sampler.needs_token_history();
        self.drafter.bind(target_lm)?;
        self.drafter.reset(target_lm)?;
        self.drafter.begin_rows(rows.len());
        let capture_layer_ids = self
            .drafter
            .dflash_target_layer_ids()
            .filter(|ids| !ids.is_empty())
            .map(<[usize]>::to_vec)
            .unwrap_or_else(|| target.capture_layer_ids().to_vec());
        let context_window = self.drafter.context_window();
        let started = Instant::now();
        let mut summary = DFlashRowsSummary::default();
        let mut live: Vec<LiveRow<'_, T::Cache>> = rows
            .into_iter()
            .enumerate()
            .map(|(index, row)| LiveRow {
                index,
                caches: row.caches,
                bonus: row.first_bonus,
                position: row.prompt_len + 1,
                history: keeps_history.then(|| {
                    let mut history = row.history;
                    history.push(row.first_bonus);
                    history
                }),
                sampler_state: None,
                pending_hidden: vec![row.first_hidden],
                skipped: row.first_hidden_start,
                remaining: row.max_tokens.saturating_sub(1),
                cancel: row.cancel,
                out: DFlashRowOutput::default(),
                done: row.max_tokens <= 1 || stop_tokens.contains(&row.first_bonus),
            })
            .collect();
        let mut policy: Option<(usize, ExpectedThroughputWidth)> = None;
        // A non-finite draft ends drafting for the window (issue #4172); the
        // rows finish on classic steps.
        let mut drafting = true;
        let mut cleared_at = 0;

        loop {
            for row in &mut live {
                row.done |= row.cancel.load(Ordering::Relaxed);
            }
            let (finished, going): (Vec<_>, Vec<_>) = live.into_iter().partition(|row| row.done);
            live = going;
            for row in finished {
                summary.emitted_tokens += row.out.tokens.len();
                on_finished(row.index, row.out);
            }
            if live.is_empty() {
                break;
            }

            // The costs belong to one row count: start over with the
            // acceptance measured so far when a row left.
            if policy.as_ref().is_none_or(|(rows, _)| *rows != live.len()) {
                let next = self.policy_for(live.len(), policy.take().map(|(_, p)| p));
                policy = Some((live.len(), next));
            }
            let policy = &mut policy.as_mut().expect("set above").1;
            // A row whose budget is below the block truncates its emission;
            // the longest row decides how wide a block is still useful.
            let budget = live.iter().map(|row| row.remaining).max().unwrap_or(0) + 1;
            let width = match (drafting, self.adaptive) {
                (false, _) => 1,
                (true, true) => policy.decide(budget),
                (true, false) => policy.start_width(),
            };

            if width <= 1 {
                let shortest = live.iter().map(|row| row.remaining).min().unwrap_or(1);
                let steps = policy.classic_run_len().min(shortest);
                let run_started = Instant::now();
                let ran = self.classic_run(
                    target,
                    &mut live,
                    &capture_layer_ids,
                    steps,
                    stop_tokens,
                    drafting,
                    sampled,
                    observer,
                );
                let elapsed_ms = run_started.elapsed().as_secs_f64() * 1000.0;
                let step_ms = policy.classic_cost_sample(ran, elapsed_ms, None);
                policy.record_classic_steps(ran, step_ms);
                summary.classic_steps += ran;
                if let Some(window) = context_window {
                    for row in &mut live {
                        row.bound_pending(window);
                    }
                }
            } else {
                let round_started = Instant::now();
                let (accepted, finite) = self.drafted_round(
                    target,
                    &mut live,
                    &capture_layer_ids,
                    width,
                    stop_tokens,
                    sampled,
                    observer,
                )?;
                policy.record_rows(
                    width,
                    &accepted,
                    round_started.elapsed().as_secs_f64() * 1000.0,
                );
                summary.drafted_rounds += 1;
                summary.round_shapes.push((accepted.len(), width));
                if !finite {
                    tracing::warn!(
                        rows = accepted.len(),
                        "DFlash drafter produced non-finite draft scores; this window finishes \
                         without drafting, so output stays classic decode's"
                    );
                    drafting = false;
                    for row in &mut live {
                        row.pending_hidden.clear();
                    }
                }
            }

            let emitted =
                summary.emitted_tokens + live.iter().map(|row| row.out.tokens.len()).sum::<usize>();
            if crate::memory::should_clear_cache_crossing(
                cleared_at,
                emitted,
                crate::memory::cache_clear_interval(),
            ) {
                ffi::clear_memory_cache();
            }
            cleared_at = emitted;
        }

        if let Some((rows, policy)) = &policy {
            tracing::debug!(rows, policy = %policy.summary(), "DFlash row window verify width");
        }
        summary.decode_time_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(summary)
    }

    fn policy_for(
        &self,
        rows: usize,
        previous: Option<ExpectedThroughputWidth>,
    ) -> ExpectedThroughputWidth {
        let widths = self.widths.get(rows).map_or(&[][..], Vec::as_slice);
        let start = self
            .drafter
            .configured_block_size()
            .or_else(|| widths.iter().copied().max())
            .unwrap_or(1);
        let policy = ExpectedThroughputWidth::over_widths(widths, start);
        match previous {
            Some(previous) => policy.with_acceptance_of(&previous),
            None => policy,
        }
    }

    /// One draft and one verify over the live rows. Returns each row's accept
    /// count and whether every draft score was finite.
    #[allow(clippy::too_many_arguments)]
    fn drafted_round<T: RowSpeculativeTarget>(
        &mut self,
        target: &T,
        live: &mut [LiveRow<'_, T::Cache>],
        capture_layer_ids: &[usize],
        width: usize,
        stop_tokens: &[i32],
        sampled: bool,
        observer: &mut RoundObserver<'_>,
    ) -> Result<(Vec<usize>, bool), DrafterError> {
        let rows = live.len();
        let hidden: Vec<UniquePtr<MlxArray>> = live
            .iter_mut()
            .map(|row| {
                let refs: Vec<&MlxArray> = row.pending_hidden.iter().map(|h| &**h).collect();
                let joined = crate::concatenate_many(&refs, 1);
                row.pending_hidden.clear();
                joined
            })
            .collect();
        let inputs: Vec<RowDraftInput<'_>> = live
            .iter()
            .zip(&hidden)
            .map(|(row, hidden)| RowDraftInput {
                row: row.index,
                last_bonus: row.bonus,
                skipped: row.skipped,
                hidden,
            })
            .collect();
        let drafts = self.drafter.draft_rows(&inputs, width, &self.sampler)?;
        drop(inputs);
        for row in live.iter_mut() {
            row.skipped = 0;
        }

        let bonus: Vec<i32> = live.iter().map(|row| row.bonus).collect();
        let bonus = ffi::from_slice_i32(&bonus, &[rows as i32, 1]);
        let input = crate::concatenate(&bonus, &drafts.tokens, 1);
        let out = {
            let mut caches: Vec<&mut [T::Cache]> = live
                .iter_mut()
                .map(|row| row.caches.as_mut_slice())
                .collect();
            target.verify_forward_rows(&input, &mut caches, capture_layer_ids)
        };
        let logits = target.verify_logits(&out);
        let target_tokens = (!sampled).then(|| self.argmax(logits));
        let full_hidden = target.concat_hidden_for_drafter(&out);
        eval_together(&[
            &*drafts.tokens,
            &*drafts.finite,
            target_tokens.as_deref().unwrap_or(logits),
            &*full_hidden,
        ]);
        let read = |array: &MlxArray, len: usize| super::materialize_argmax_i32_vec(array, len);
        let finite = read(&drafts.finite, rows).iter().all(|&ok| ok != 0);
        let drafted = read(&drafts.tokens, rows * (width - 1));
        let verified = target_tokens.map(|tokens| read(&tokens, rows * width));

        let dim = ffi::array_shape(&full_hidden)[2];
        let mut accepted_rows = Vec::with_capacity(rows);
        for (r, row) in live.iter_mut().enumerate() {
            let draft = &drafted[r * (width - 1)..(r + 1) * (width - 1)];
            let drawn: Vec<i32>;
            let target_row = match &verified {
                Some(verified) => &verified[r * width..(r + 1) * width],
                None => {
                    drawn = sample_window_row(
                        &crate::utils::slice_axis(logits, 0, r as i32, r as i32 + 1),
                        draft,
                        &self.sampler,
                        row.history.clone().unwrap_or_default(),
                        &mut row.sampler_state,
                        row.position,
                    );
                    &drawn
                }
            };
            let (accepted, tokens) = speculative_walk(draft, target_row, row.remaining);
            row.emit(&tokens, stop_tokens, observer);
            row.out.drafted_rounds += 1;
            row.out.proposed_tokens += width - 1;
            row.out.accepted_tokens += accepted;
            accepted_rows.push(accepted);
            if row.done {
                continue;
            }
            if accepted + 1 < width {
                target.rollback_partial(&mut row.caches, &out, accepted as i32, width as i32);
            }
            row.pending_hidden.push(ffi::slice(
                &full_hidden,
                &[r as i32, 0, 0],
                &[r as i32 + 1, accepted as i32 + 1, dim],
            ));
        }
        tracing::debug!(rows, width, accepted = ?accepted_rows, "DFlash row window round");
        Ok((accepted_rows, finite))
    }

    /// Up to `steps` classic steps over the live rows, pipelined like
    /// [`super::classic_steps`]: step `i + 1` is queued on the lazy tokens of
    /// step `i` before step `i` is read. The run stops once a row does, after
    /// committing the step already queued for the rest. Returns the steps run.
    ///
    /// `sampled` draws every row from the request's sampler, as the drafted
    /// rounds do. A sampler that reads history needs each token on the host
    /// before the next draw, so such a run is not pipelined.
    #[allow(clippy::too_many_arguments)]
    fn classic_run<T: RowSpeculativeTarget>(
        &self,
        target: &T,
        live: &mut [LiveRow<'_, T::Cache>],
        capture_layer_ids: &[usize],
        steps: usize,
        stop_tokens: &[i32],
        keep_hidden: bool,
        sampled: bool,
        observer: &mut RoundObserver<'_>,
    ) -> usize {
        let rows = live.len() as i32;
        let reproducible = stream_must_reproduce(&self.sampler);
        let bonus: Vec<i32> = live.iter().map(|row| row.bonus).collect();
        let mut input = ffi::from_slice_i32(&bonus, &[rows, 1]);
        let serial = live.iter().any(|row| row.history.is_some());
        let mut queued: Option<QueuedStep> = None;
        let mut ran = 0;
        let mut launched = 0;
        let mut stop = false;
        loop {
            if serial && let Some(step) = queued.take() {
                step.commit(live, stop_tokens, keep_hidden, observer);
                ran += 1;
            }
            stop |= live
                .iter()
                .any(|row| row.done || row.cancel.load(Ordering::Relaxed));
            let next = (launched < steps && !stop).then(|| {
                let mut caches: Vec<&mut [T::Cache]> = live
                    .iter_mut()
                    .map(|row| row.caches.as_mut_slice())
                    .collect();
                let out =
                    target.classic_step_rows(&input, &mut caches, capture_layer_ids, reproducible);
                let logits = target.verify_logits(&out);
                let tokens = if sampled {
                    // A step still queued holds the token before this one.
                    self.draw(logits, live, usize::from(queued.is_some()))
                } else {
                    self.argmax(logits)
                };
                let hidden = target.concat_hidden_for_drafter(&out);
                eval_together(&[&*tokens, &*hidden]);
                input = ffi::reshape(&tokens, &[rows, 1]);
                launched += 1;
                QueuedStep { tokens, hidden }
            });
            if let Some(step) = queued.take() {
                step.commit(live, stop_tokens, keep_hidden, observer);
                ran += 1;
            }
            match next {
                Some(step) => queued = Some(step),
                None => break,
            }
        }
        ran
    }

    /// Lazy `int32` draws `[rows, 1]` from `[rows, 1, vocab]` logits: row `r`
    /// from its own history, `ahead` positions past its next one.
    fn draw<C>(
        &self,
        logits: &MlxArray,
        live: &mut [LiveRow<'_, C>],
        ahead: usize,
    ) -> UniquePtr<MlxArray> {
        let tokens: Vec<UniquePtr<MlxArray>> = live
            .iter_mut()
            .enumerate()
            .map(|(r, row)| {
                let r = r as i32;
                let (token, _) = sample_window_token(
                    &crate::utils::slice_axis(logits, 0, r, r + 1),
                    &self.sampler,
                    row.history.as_deref().unwrap_or_default(),
                    &mut row.sampler_state,
                    row.position + ahead,
                );
                ffi::reshape(&token, &[1, 1])
            })
            .collect();
        let refs: Vec<&MlxArray> = tokens.iter().map(|token| &**token).collect();
        ffi::astype(&crate::concatenate_many(&refs, 0), crate::dtype::INT32)
    }

    /// Lazy `int32` argmax of `[rows, width, vocab]` logits under the
    /// request's token bias, as classic decode applies it.
    fn argmax(&self, logits: &MlxArray) -> UniquePtr<MlxArray> {
        let argmax = if self.sampler.token_bias.is_empty() {
            ffi::argmax_last_axis(logits)
        } else {
            ffi::argmax_last_axis(&crate::sampling::apply_token_bias(
                logits,
                &self.sampler.token_bias,
            ))
        };
        ffi::astype(&argmax, crate::dtype::INT32)
    }
}

/// One classic step of the window, queued: its lazy tokens and hidden rows.
struct QueuedStep {
    tokens: UniquePtr<MlxArray>,
    hidden: UniquePtr<MlxArray>,
}

impl QueuedStep {
    /// Read the tokens back and emit each row's.
    fn commit<C>(
        self,
        live: &mut [LiveRow<'_, C>],
        stop_tokens: &[i32],
        keep_hidden: bool,
        observer: &mut RoundObserver<'_>,
    ) {
        let tokens = super::materialize_argmax_i32_vec(&self.tokens, live.len());
        let dim = ffi::array_shape(&self.hidden)[2];
        for (r, row) in live.iter_mut().enumerate().filter(|(_, row)| !row.done) {
            row.emit(&tokens[r..=r], stop_tokens, observer);
            row.out.classic_steps += 1;
            if keep_hidden {
                let r = r as i32;
                row.pending_hidden
                    .push(ffi::slice(&self.hidden, &[r, 0, 0], &[r + 1, 1, dim]));
            }
        }
    }
}

fn eval_together(arrays: &[&MlxArray]) {
    let pointers: Vec<*const MlxArray> = arrays.iter().map(|a| *a as *const MlxArray).collect();
    // SAFETY: every pointer comes from a live `&MlxArray` borrowed for the
    // duration of the call, and the bridge keeps none of them.
    unsafe { ffi::async_eval_all(&pointers) };
}

#[cfg(test)]
#[path = "round_loop_rows_tests.rs"]
mod tests;
