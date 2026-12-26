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

//! Classic decode steps inside the B = 1 round loop (issue #3410).
//!
//! When [`super::width_policy::ExpectedThroughputWidth`] finds that no draft
//! width pays for itself, the round loop runs one-row verify forwards with
//! no draft. Run one at a time, each would wait for its own result before
//! the next graph is built; on Inkling 2 Small that made a step 58 ms
//! against classic decode's 52. So a run is pipelined the way classic
//! decode is: step `i + 1` is built on the lazy argmax of step `i` and
//! queued before step `i` is read back. Each step's captured hidden row is
//! kept for the next draft.
//!
//! A step picks its token by the rule the drafted rounds of the same run use
//! (issue #4260): the argmax of the biased logits, or the request's sampler
//! where the round loop samples its verify rows
//! ([`super::sampled_verify::uses_sampled_verify`]). A sampler that reads the
//! token history needs each token on the host before the next draw, so such a
//! run is not pipelined.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cxx::UniquePtr;

use super::round_loop::{SpeculativeTarget, argmax_logits_to_array, per_position_logprobs};
use crate::ffi::{self, MlxArray};
use crate::generate::SamplingConfig;
use crate::sampling::{LogprobsConfig, SamplerState, TokenLogprobData};
use crate::speculative::round_observer::RoundObserver;

/// What a run of classic steps produced.
pub(super) struct ClassicRun {
    /// One token per completed step, in order.
    pub(super) tokens: Vec<i32>,
    /// Aligned with `tokens` when logprobs are enabled; empty otherwise.
    pub(super) logprobs: Vec<Option<TokenLogprobData>>,
    /// The captured hidden row `[1, 1, dim]` of each completed step.
    pub(super) hidden: Vec<UniquePtr<MlxArray>>,
    /// The last token is an EOS id, or the observer ended the run on it.
    pub(super) ended: bool,
    /// Wall time of the whole run.
    pub(super) elapsed_ms: f64,
    /// Steady per-step time, measured from the first read-back so the first
    /// step's warm-up and missing overlap are left out; `None` for a run of
    /// one step.
    pub(super) step_ms: Option<f64>,
}

/// How a classic step turns its logits row into a token, and which forward it
/// runs.
pub(super) struct ClassicRule<'a> {
    /// The request's sampler; its token bias applies under both rules.
    pub(super) sampler: &'a SamplingConfig,
    /// Draw from `sampler` (the drafted rounds sample their verify rows)
    /// instead of taking the argmax.
    pub(super) sampled: bool,
    /// The tokens before the first step's draw, `bonus` included. Read only by
    /// a sampled step whose sampler needs history.
    pub(super) history: Vec<i32>,
    /// The run's penalty state ([`super::sampled_verify::sample_verify_rows`]).
    pub(super) state: &'a mut Option<SamplerState>,
    /// Absolute position of the first step's token, for a keyed draw (#4135).
    pub(super) base_position: Option<usize>,
    /// Passed to [`SpeculativeTarget::classic_step_forward`].
    pub(super) reproducible: bool,
}

impl ClassicRule<'_> {
    fn serial(&self) -> bool {
        self.sampled && self.sampler.needs_token_history()
    }

    /// The step's lazy token (`int32`) and the logits its log-probability is
    /// reported from, both of step `step`.
    fn pick(
        &mut self,
        logits: &MlxArray,
        step: usize,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        if self.sampled {
            let (token, adjusted) = super::sampled_verify::sample_with_state(
                logits,
                self.sampler,
                &self.history,
                self.state,
                self.base_position.map(|base| base + step),
            );
            let vocab = ffi::array_shape(logits)[2];
            return (
                ffi::astype(&token, crate::dtype::INT32),
                ffi::reshape(&adjusted, &[1, 1, vocab]),
            );
        }
        let logits = if self.sampler.token_bias.is_empty() {
            crate::copy(logits)
        } else {
            crate::sampling::apply_token_bias(logits, &self.sampler.token_bias)
        };
        let token = ffi::astype(&argmax_logits_to_array(&logits, 1), crate::dtype::INT32);
        (token, logits)
    }
}

/// One launched step: its lazy token, the logits row it came from, the
/// drafter's hidden row, and the forward's output when the step may have to
/// be rolled back ([`SpeculativeTarget::rolls_back_final_round`]).
struct InFlight<O> {
    token: UniquePtr<MlxArray>,
    logits: UniquePtr<MlxArray>,
    hidden: UniquePtr<MlxArray>,
    out: Option<O>,
}

impl ClassicRun {
    /// Read `step` back, commit it and show it to `observer`. Returns whether
    /// the run ends there.
    fn commit<O>(
        &mut self,
        step: InFlight<O>,
        eos_token_ids: &[i32],
        logprobs_config: &LogprobsConfig,
        observer: &mut RoundObserver<'_>,
    ) -> bool {
        let seen_logprobs = self.logprobs.len();
        let value = super::materialize_argmax_i32_vec(&step.token, 1)[0];
        if logprobs_config.enabled {
            let lp = per_position_logprobs(&step.logits, &[value], logprobs_config);
            self.logprobs.push(lp.and_then(|v| v.into_iter().next()));
        }
        self.tokens.push(value);
        self.hidden.push(step.hidden);
        self.ended = eos_token_ids.contains(&value);
        self.ended |= observer(0, &[value], &self.logprobs[seen_logprobs..]).is_break();
        self.ended
    }
}

/// Run up to `steps` classic steps from `bonus`, stopping after an EOS
/// token, once `observer` answers a step's token with a `Break`, or once
/// `cancel` is set. The one step queued past the end is dropped unread. For
/// a burst that owns its caches the row it appended is never used; a target
/// whose state outlives the run
/// ([`SpeculativeTarget::rolls_back_final_round`], issue #4421) gets that
/// row rolled back, so the state holds what classic decode forwarded.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_classic_steps<T: SpeculativeTarget>(
    target: &T,
    caches: &mut [T::Cache],
    capture_layer_ids: &[usize],
    bonus: i32,
    steps: usize,
    eos_token_ids: &[i32],
    cancel: &AtomicBool,
    logprobs_config: &LogprobsConfig,
    mut rule: ClassicRule<'_>,
    observer: &mut RoundObserver<'_>,
) -> ClassicRun {
    let started = Instant::now();
    let mut run = ClassicRun {
        tokens: Vec::with_capacity(steps),
        logprobs: Vec::new(),
        hidden: Vec::with_capacity(steps),
        ended: false,
        elapsed_ms: 0.0,
        step_ms: None,
    };
    let mut first_read: Option<Instant> = None;
    let mut input = ffi::from_slice_i32(&[bonus], &[1, 1]);
    let serial = rule.serial();
    let mut in_flight: Option<InFlight<T::VerifyOut>> = None;
    let keeps_state = target.rolls_back_final_round();
    for step in 0..=steps {
        if serial && let Some(previous) = in_flight.take() {
            let ended = run.commit(previous, eos_token_ids, logprobs_config, observer);
            first_read.get_or_insert_with(Instant::now);
            rule.history.extend(run.tokens.last());
            if ended {
                break;
            }
        }
        let launched = (step < steps && !cancel.load(Ordering::Relaxed)).then(|| {
            let out =
                target.classic_step_forward(&input, caches, capture_layer_ids, rule.reproducible);
            let (token, logits) = rule.pick(target.verify_logits(&out), step);
            let hidden = target.concat_hidden_for_drafter(&out);
            // SAFETY: both arrays live until this closure returns, and the
            // bridge consumes the pointer slice synchronously.
            unsafe {
                let evals: [*const MlxArray; 2] = [&*token, &*hidden];
                ffi::async_eval_all(&evals);
            }
            input = ffi::reshape(&token, &[1, 1]);
            InFlight {
                token,
                logits,
                hidden,
                out: keeps_state.then_some(out),
            }
        });
        if let Some(previous) = in_flight.take() {
            let ended = run.commit(previous, eos_token_ids, logprobs_config, observer);
            first_read.get_or_insert_with(Instant::now);
            if ended {
                // The step queued past the end forwarded the token the run
                // ended on, which classic decode never forwards.
                if let Some(out) = launched.and_then(|next| next.out) {
                    target.rollback_partial(caches, &out, -1, 1);
                }
                break;
            }
        }
        match launched {
            Some(next) => in_flight = Some(next),
            None => break,
        }
    }
    run.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if let Some(first) = first_read
        && run.tokens.len() > 1
    {
        run.step_ms = Some(first.elapsed().as_secs_f64() * 1000.0 / (run.tokens.len() - 1) as f64);
    }
    run
}
