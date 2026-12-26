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

//! [`MtpGenerator`]: round-loop driver for MTP speculative decoding.
//! Generic over any [`MtpTarget`] implementation: originally the Gemma 4
//! assistant family, and since issue #1165 also the Qwen 3.5 MTP family.
//!
//! Top-level lifecycle (single-batch path):
//!
//! 1. **Prefill.** Call [`MtpTarget::forward_prefill`] over the whole prompt
//!    to populate the target's KV cache. Sample the first bonus token from
//!    the prefill's last-position logits (handled by the caller's
//!    sampler).
//! 2. **Seed.** Call [`MtpTarget::seed_verify`] with the bonus token to
//!    capture the initial hidden + shared K/V slabs. Bind the drafter and
//!    arm its `set_shared_kv` with the seed slabs.
//! 3. **Round loop.** While more tokens remain:
//!    a. Drafter produces `K-1` proposals via
//!    [`crate::drafter::Drafter::draft_block`] (autoregressive, with
//!    RoPE queries frozen at the bonus token's absolute position).
//!    b. Target verify on `[bonus, draft_0, …, draft_{K-2}]` via
//!    [`MtpTarget::verify`] — produces `target_tokens`, the next
//!    hidden, and the re-sliced shared K/V.
//!    c. Compare draft vs target via [`super::speculative_walk`].
//!    d. Emit `new_tokens`. Update `bonus` to the last emitted token.
//!    e. Rebind the drafter against the new shared K/V via
//!    [`crate::drafter::Drafter::set_shared_kv`].
//! 4. **Termination.** Loop exits when an emitted token is in the
//!    target's `eos_token_ids()` or `emitted >= max_tokens`.

use crate::drafter::{Drafter, SharedKv};
use crate::generate::{GenerationStats, SamplingConfig};
use crate::generation_policy::{merged_eos_token_ids, seed_key_sequence_if_read};
use crate::sampling::{LogprobsConfig, TokenLogprobData};
use crate::speculative::round_observer::{RoundObserver, run_to_end};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::adaptive::{BlockThroughputController, effective_mtp_block_size};
use super::classic_fallback::{ClassicFallback, MAX_CLASSIC_STEPS_PER_CALL, run_classic_steps};
use super::target::{MtpTarget, MtpVerifyOutput};
use super::tree::DraftTree;
use super::walk::{WalkResult, speculative_walk};

#[derive(Debug, Default)]
struct MtpRoundDiagnostics {
    rounds: usize,
    /// Narrowest and widest block the round loop actually drafted at.
    ///
    /// Not the same as the requested width, and reported separately because
    /// they can differ silently: the adaptive controller pins a drafter at
    /// its configured depth until acceptance justifies expanding, and the
    /// remaining-token budget clamps the last rounds of a generation. Before
    /// issue #1206 only the request was logged, so a run at width 4 and a run
    /// at width 6 were indistinguishable in the record even though the second
    /// had been overridden into the first.
    effective_block_min: usize,
    effective_block_max: usize,
    proposed_tokens: usize,
    accepted_draft_tokens: usize,
    emitted_from_verify_tokens: usize,
    zero_accept_rounds: usize,
    partial_accept_rounds: usize,
    full_accept_rounds: usize,
    prefill_seed_ms: f64,
    set_shared_kv_ms: f64,
    draft_ms: f64,
    verify_forward_ms: f64,
    speculative_walk_ms: f64,
    verify_finalize_ms: f64,
    /// Cumulative [`Drafter::accept_verified_tokens`] wall-clock (ms).
    ///
    /// Before issue #1185 this had no counter, so the accept hook was
    /// invisible and landed in the round residual alongside sampling and
    /// argmax. For the Qwen 3.5 MTP drafter the hook is a second drafter
    /// forward per round (it appends the accepted tokens against the
    /// target's true hidden and precomputes the next seed), which makes it
    /// one of the larger uninstrumented pieces rather than bookkeeping.
    accept_hook_ms: f64,
    /// Classic-step probe rounds executed (issue #736): drafterless rounds
    /// whose `[1, 1]` verify forward stands in for a classic decode step.
    /// Kept out of `rounds`/acceptance so probes never dilute the
    /// speculative signal.
    probe_rounds: usize,
    /// Cumulative probe verify-forward wall-clock (ms). `probe_ms /
    /// probe_rounds` is the measured classic single-token step time the
    /// adaptive policy's measured-cost estimator divides by.
    probe_ms: f64,
}

impl MtpRoundDiagnostics {
    fn new(prefill_seed_time: Duration) -> Self {
        Self {
            prefill_seed_ms: duration_ms(prefill_seed_time),
            ..Self::default()
        }
    }

    fn record_probe(&mut self, verify_ms: f64) {
        self.probe_rounds += 1;
        self.probe_ms += verify_ms;
    }

    /// Note the width one round actually drafted at.
    fn record_effective_block(&mut self, block: usize) {
        if self.effective_block_min == 0 || block < self.effective_block_min {
            self.effective_block_min = block;
        }
        if block > self.effective_block_max {
            self.effective_block_max = block;
        }
    }

    fn record_round(&mut self, proposed_tokens: usize, accepted: usize, emitted_tokens: usize) {
        self.rounds += 1;
        self.proposed_tokens += proposed_tokens;
        self.accepted_draft_tokens += accepted.min(proposed_tokens);
        self.emitted_from_verify_tokens += emitted_tokens;
        if accepted == 0 {
            self.zero_accept_rounds += 1;
        } else if accepted >= proposed_tokens {
            self.full_accept_rounds += 1;
        } else {
            self.partial_accept_rounds += 1;
        }
    }

    fn acceptance_rate(&self) -> f64 {
        if self.proposed_tokens == 0 {
            0.0
        } else {
            self.accepted_draft_tokens as f64 / self.proposed_tokens as f64
        }
    }

    fn emitted_per_verify(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.emitted_from_verify_tokens as f64 / self.rounds as f64
        }
    }

    /// Project the internal per-round diagnostics into the public
    /// [`MtpAcceptanceSummary`] the server-side adaptive MTP policy consumes.
    /// Carries aggregate round counts and the draft/verify wall-clock split
    /// only; no prompt data and nothing request-identifying.
    fn summary(&self) -> MtpAcceptanceSummary {
        MtpAcceptanceSummary {
            rounds: self.rounds,
            effective_block_min: self.effective_block_min,
            effective_block_max: self.effective_block_max,
            proposed_tokens: self.proposed_tokens,
            accepted_draft_tokens: self.accepted_draft_tokens,
            draft_ms: self.draft_ms,
            verify_forward_ms: self.verify_forward_ms,
            overhead_ms: self.speculative_walk_ms + self.verify_finalize_ms + self.set_shared_kv_ms,
            probe_rounds: self.probe_rounds,
            probe_ms: self.probe_ms,
        }
    }

    fn log(
        &self,
        block_size: usize,
        prompt_tokens: usize,
        generated_tokens: usize,
        decode_time: Duration,
        draft_profile: Option<crate::drafter::DraftStepProfile>,
    ) {
        tracing::info!(
            block_size,
            effective_block_min = self.effective_block_min,
            effective_block_max = self.effective_block_max,
            prompt_tokens,
            generated_tokens,
            rounds = self.rounds,
            proposed_tokens = self.proposed_tokens,
            accepted_draft_tokens = self.accepted_draft_tokens,
            acceptance_rate = self.acceptance_rate(),
            emitted_from_verify_tokens = self.emitted_from_verify_tokens,
            emitted_per_verify = self.emitted_per_verify(),
            zero_accept_rounds = self.zero_accept_rounds,
            partial_accept_rounds = self.partial_accept_rounds,
            full_accept_rounds = self.full_accept_rounds,
            prefill_seed_ms = self.prefill_seed_ms,
            set_shared_kv_ms = self.set_shared_kv_ms,
            draft_ms = self.draft_ms,
            verify_forward_ms = self.verify_forward_ms,
            speculative_walk_ms = self.speculative_walk_ms,
            verify_finalize_ms = self.verify_finalize_ms,
            accept_hook_ms = self.accept_hook_ms,
            probe_rounds = self.probe_rounds,
            probe_ms = self.probe_ms,
            decode_ms = duration_ms(decode_time),
            "MTP round-loop diagnostics",
        );

        // Second line rather than more fields on the first: the drafter
        // split only exists for drafters that instrument themselves, and
        // its interpretation depends on `synchronized`, which needs saying
        // next to the numbers rather than three fields away (issue #1185,
        // Phase 0).
        let Some(profile) = draft_profile.filter(|p| p.steps > 0) else {
            return;
        };
        tracing::info!(
            steps = profile.steps,
            ids_ms = profile.step.ids_ms,
            layers_ms = profile.step.layers_ms,
            lm_head_ms = profile.step.lm_head_ms,
            sample_ms = profile.step.sample_ms,
            readback_ms = profile.step.readback_ms,
            components_ms = profile.step.components_ms(),
            total_ms = profile.total_ms,
            per_step_ms = profile.per_step_ms(),
            other_forwards = profile.other_forwards,
            other_ids_ms = profile.other.ids_ms,
            other_layers_ms = profile.other.layers_ms,
            other_lm_head_ms = profile.other.lm_head_ms,
            other_sample_ms = profile.other.sample_ms,
            other_readback_ms = profile.other.readback_ms,
            other_components_ms = profile.other.components_ms(),
            other_dominant = profile.other.dominant(),
            synchronized = profile.synchronized,
            dominant = profile.dominant_component().unwrap_or("unattributed"),
            "MTP drafter step profile{}",
            if profile.synchronized {
                ""
            } else {
                " (MLXCEL_MTP_DRAFT_PROFILE unset: components are graph-build                  time, only total_ms and per_step_ms are load-bearing)"
            },
        );
    }
}

fn duration_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

/// Coarse per-run acceptance + latency summary surfaced from a single
/// [`MtpGenerator::generate`] call.
///
/// This is the public projection of the generator's internal
/// `MtpRoundDiagnostics`: only the fields the server-side adaptive MTP policy
/// (`crate::server::batch::mtp_policy`) needs to decide whether the
/// speculative path pays for itself on a given (target, drafter, hardware)
/// pairing. It carries no prompt data and nothing request-identifying, just
/// aggregate round counts and the draft/verify wall-clock split.
///
/// The time fields are cumulative milliseconds across the run's rounds; a
/// consumer divides by [`Self::rounds`] for a per-round mean.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MtpAcceptanceSummary {
    /// Speculative rounds executed (one drafter forward + one verify forward
    /// each). Zero when the request hit EOS on the seed bonus or
    /// `max_tokens == 1`, in which case the speculative path produced no
    /// timing signal.
    pub rounds: usize,
    /// Narrowest and widest block the round loop actually drafted at, which
    /// is not necessarily the width that was requested.
    ///
    /// The adaptive controller holds a drafter at its configured depth until
    /// acceptance justifies expanding, and the remaining-token budget narrows
    /// the closing rounds of a generation. Reporting only the request made a
    /// run at width 4 indistinguishable from a run at width 6 that had been
    /// overridden into it, which is what made `--draft-block-size` look
    /// tunable when it was not (issue #1206). Zero when no round ran.
    pub effective_block_min: usize,
    pub effective_block_max: usize,
    /// Total draft tokens proposed across all rounds.
    pub proposed_tokens: usize,
    /// Total draft tokens accepted by the target's argmax walk across all
    /// rounds. The realized acceptance length per round is
    /// `accepted_draft_tokens / rounds`.
    pub accepted_draft_tokens: usize,
    /// Cumulative drafter `draft_block` wall-clock time (ms) across all rounds.
    pub draft_ms: f64,
    /// Cumulative target verify-forward wall-clock time (ms) across all rounds.
    pub verify_forward_ms: f64,
    /// Cumulative non-forward round overhead (ms) across the run: the
    /// speculative walk, the verify finalize (cache rollback + shared-KV
    /// slicing), and the drafter shared-KV re-arm. Part of the real
    /// per-round cost the measured-cost policy estimator charges
    /// (issue #736).
    pub overhead_ms: f64,
    /// Classic-step probe rounds executed while the adaptive policy was
    /// profiling (issue #736). A probe skips the drafter and verifies only
    /// the bonus token, so its `[1, 1]` verify forward is shape-identical to
    /// a classic decode step. Probes emit exactly one greedy token each and
    /// are excluded from `rounds` / acceptance aggregates.
    pub probe_rounds: usize,
    /// Cumulative probe verify-forward wall-clock (ms); `probe_ms /
    /// probe_rounds` is the measured classic single-token step time.
    pub probe_ms: f64,
}

impl MtpAcceptanceSummary {
    /// Fraction of proposed draft tokens the target accepted, in `[0, 1]`.
    /// Returns `0.0` when no tokens were proposed.
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed_tokens == 0 {
            0.0
        } else {
            self.accepted_draft_tokens as f64 / self.proposed_tokens as f64
        }
    }
}

/// Owned cross-round state of a resumable MTP generation session
/// (issue #734).
///
/// Everything the round loop carries between two rounds lives here, and
/// nothing in here borrows the model: [`MtpVerifyOutput`] owns MLX
/// `UniquePtr` array handles plus plain integers, so the state can be
/// stashed across scheduler ticks while the borrowing target adapter (and
/// the [`MtpGenerator`] wrapping it) is dropped and reconstructed per tick.
/// The per-sequence KV cache itself lives in the model's sequence slot, not
/// here; this state only references it logically via `kv_offset` /
/// `bonus_position`.
///
/// Produced by [`MtpGenerator::begin_session`], advanced by
/// [`MtpGenerator::step_session`], and consumed by
/// [`MtpGenerator::finish_session`].
///
/// Not `Send`: the MLX handles are thread-affine to the worker thread that
/// created them, which is also the only thread that drives the scheduler
/// tick loop.
#[derive(Debug)]
pub struct MtpSessionState {
    /// Latest verify output: seed capture after `begin_session`, then the
    /// post-rollback slabs of the most recent round. The next round re-arms
    /// the drafter from this and reads `next_hidden` for the draft.
    verify_out: MtpVerifyOutput,
    /// Current bonus token (the last emitted token).
    bonus: i32,
    /// Prompt tokens pending a one-time stateful-drafter prompt prefill
    /// ([`crate::drafter::Drafter::prefill_from_target_hidden`]). `Some` only
    /// when the seed capture carried a full prompt hidden
    /// ([`MtpVerifyOutput::verify_hidden_full`]); consumed by the first
    /// round (probe or speculative). `None` for stateless-drafter targets
    /// (Gemma 4 family), keeping their sessions byte-identical.
    drafter_prefill_tokens: Option<Vec<i32>>,
    /// Tokens emitted so far, including the first bonus. The session does
    /// not keep the token stream itself: each step hands its new tokens to
    /// the caller, who owns accumulation/streaming.
    emitted_count: usize,
    /// Per-round accepted counts feeding the acceptance-proxy block
    /// controller ([`effective_mtp_block_size`]), which only decides when
    /// `MLXCEL_MTP_BLOCK_CONTROLLER=proxy` pins it (issue #1207). Probe
    /// rounds are excluded.
    accept_lens: Vec<f64>,
    /// Whether the narrower-than-requested block warning has already fired.
    /// Once per session: the condition holds every round it holds at all, and
    /// a per-round warning would bury the run's own diagnostics.
    warned_block_override: bool,
    /// Whether this session has already reported taking the tree path.
    ///
    /// Logged once, at a level an operator sees, because "the flag is set" and
    /// "the tree path ran" are different claims: the per-round capability
    /// question can answer no every round and leave the session silently on
    /// the chain path. A linear-tree equivalence check that cannot tell those
    /// apart proves nothing (issue #1204).
    announced_tree_round: bool,
    /// Classic-step probe rounds still to run (issue #736).
    probes_remaining: usize,
    /// Acceptance-aware fallback to classic decode (issue #3425), for a
    /// target exact at every verify width. `None` keeps every round at the
    /// width the block controller picks.
    fallback: Option<ClassicFallback>,
    /// Round diagnostics, accumulated across steps exactly as the
    /// run-to-completion loop accumulates them within one call.
    diagnostics: MtpRoundDiagnostics,
    /// Prefill + seed wall-clock, for the final [`GenerationStats`].
    prefill_time: Duration,
    /// Sum of per-step wall-clocks. Cross-tick gaps between steps are NOT
    /// included, so the reported decode time reflects worker occupancy, not
    /// scheduling delay.
    decode_elapsed: Duration,
    /// Total emission budget, including the first bonus.
    max_tokens: usize,
    /// Prompt length, for stats/diagnostics.
    prompt_len: usize,
    /// Merged EOS set (target EOS + per-request stop tokens).
    eos_tokens: Vec<i32>,
    /// Whether the session reached a terminal condition (EOS, budget,
    /// cancellation, drafter failure, or degenerate block size).
    finished: bool,
}

impl MtpSessionState {
    /// Whether the session reached a terminal condition. Once true,
    /// further [`MtpGenerator::step_session`] calls are no-ops.
    pub fn finished(&self) -> bool {
        self.finished
    }

    /// Tokens emitted so far, including the first bonus.
    pub fn emitted_count(&self) -> usize {
        self.emitted_count
    }

    /// The most positions one [`MtpGenerator::step_session`] call writes to
    /// the target's KV cache at a requested block of `block_size`: a verify
    /// block with its bonus, or a run of classic steps.
    ///
    /// Used by: the server scheduler, to reserve KV before a round.
    pub fn max_step_positions(&self, block_size: usize) -> usize {
        let classic = match self.fallback {
            Some(_) => MAX_CLASSIC_STEPS_PER_CALL,
            None => 0,
        };
        classic.max(block_size + 1)
    }

    /// Speculative rounds completed so far (probe rounds excluded).
    pub fn rounds(&self) -> usize {
        self.diagnostics.rounds
    }
}

/// Newly emitted tokens of one session slice ([`MtpGenerator::begin_session`]
/// or [`MtpGenerator::step_session`]), and the verify round behind them.
///
/// Summed over a session, the three round counts equal the fields of the same
/// names in its [`MtpAcceptanceSummary`]. A probe round, a run of classic steps
/// and a slice that ended without a verify round leave them at zero.
#[derive(Debug, Default)]
pub struct MtpStepOutput {
    /// Tokens emitted by this slice, in order. The first slice carries the
    /// first bonus; a round slice carries the walk's accepted tokens plus
    /// the target bonus. Empty when the slice terminated without emitting
    /// (budget/cancel checks, drafter failure).
    pub new_tokens: Vec<i32>,
    /// Per-token log-probability data, index-aligned 1:1 with
    /// [`Self::new_tokens`]. Empty when logprobs are disabled.
    pub new_logprobs: Vec<Option<TokenLogprobData>>,
    /// Whether the session finished during this slice. Mirrors
    /// [`MtpSessionState::finished`] so callers can stop without touching
    /// the state again.
    pub finished: bool,
    /// Draft tokens this slice proposed to the target.
    pub proposed_tokens: usize,
    /// Those of [`Self::proposed_tokens`] the target accepted.
    pub accepted_draft_tokens: usize,
    /// Verify rounds this slice ran: 0 or 1.
    pub rounds: usize,
}

impl MtpStepOutput {
    fn finished_empty() -> Self {
        Self {
            finished: true,
            ..Self::default()
        }
    }
}

/// Round-loop driver for MTP speculative decoding (B=1): Gemma 4 assistant
/// and, since issue #1165, Qwen 3.5 MTP.
///
/// Generic over `T: MtpTarget` so we get static dispatch into the target's
/// sink-aware forward / rollback hooks (one v-table hop per call would
/// otherwise show up as measurable noise at K=4 and decode-bound rounds).
/// The drafter is held as `Box<dyn Drafter>` so the call site can swap in
/// the Gemma 4 assistant drafter, the Qwen 3.5 MTP drafter, or a future MTP
/// shape without touching the generator type.
///
/// ## Construction
///
/// Holds the target and drafter by value, plus a sampler and block size.
/// The drafter MUST already have been loaded from disk (e.g. via
/// [`crate::drafter::load_drafter`]) AND bound to the target via
/// [`crate::drafter::Drafter::bind`]. The generator does not own the
/// load or bind path — both happen at the call site before
/// constructing the generator. This avoids cross-trait coupling
/// between [`MtpTarget`] (concrete model wrapper) and the
/// [`crate::generate::LanguageModel`] trait expected by
/// [`crate::drafter::Drafter::bind`].
///
/// ## Lifecycle
///
/// [`MtpGenerator::generate`] is the only public entrypoint. It takes a
/// prompt and `max_tokens`, returns the emitted tokens and stats.
///
/// ## Threading
///
/// Single-threaded by design. The MTP round-loop's drafter ↔ target
/// dependence is too tight for the
/// `install_thread_local_default_stream` pattern to help. Future
/// concurrency lands (batched MTP).
pub struct MtpGenerator<T: MtpTarget> {
    target: T,
    drafter: Box<dyn Drafter>,
    /// User-requested ceiling for the verify block length.
    block_size: usize,
    /// Drafter checkpoint's configured block length. User-requested values
    /// above this start here and expand adaptively after high acceptance.
    configured_block_size: usize,
    prefer_requested_block_size: bool,
    /// Coarse acceptance + latency summary of the most recent `generate`
    /// call, surfaced via [`Self::last_acceptance`] for the server's adaptive
    /// MTP policy. `None` until the first run, and reset at the start of every
    /// `generate`. Holds no prompt data.
    last_acceptance: Option<MtpAcceptanceSummary>,
    /// Number of classic-step probe rounds to run at the start of the round
    /// loop (issue #736). Zero (the default) disables probing; the server's
    /// adaptive policy requests a few probes per burst while profiling so the
    /// measured-cost estimator has a classic single-token step time to divide
    /// by. See [`Self::with_profile_probe_rounds`].
    profile_probe_rounds: usize,
    /// Whether this process may propose a draft tree instead of a chain.
    ///
    /// Read once at construction from `MLXCEL_MTP_TREE`, off unless set. Being
    /// off is not the same as the target refusing: this is the operator switch,
    /// and [`MtpTarget::tree_round_is_available`] is the per-round capability
    /// question asked on top of it (issue #1204).
    tree_drafting: bool,
    /// Measured-throughput block-width comparator (issue #1207). Owned by
    /// the generator rather than the session so a server process keeps its
    /// evidence across requests. Consulted only when
    /// `prefer_requested_block_size` is false and the proxy controller is
    /// not pinned via `MLXCEL_MTP_BLOCK_CONTROLLER=proxy`.
    block_controller: BlockThroughputController,
    /// Which block-width controller `MLXCEL_MTP_BLOCK_CONTROLLER` selected.
    block_controller_mode: BlockControllerMode,
}

/// `MLXCEL_MTP_BLOCK_CONTROLLER` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockControllerMode {
    /// Default: the measured-throughput comparator (issue #1207).
    Throughput,
    /// The upstream fully-accepted-prefix gate.
    Proxy,
    /// Honour the requested width immediately, controller-free. The
    /// measurement mode: #1207's own width sweep needed a temporary code
    /// patch to hold the widths it compared, and this value is that patch
    /// as a switch. Not a deployment setting.
    Requested,
}

/// Parse `MLXCEL_MTP_BLOCK_CONTROLLER`. Unknown values fall back to the
/// default rather than erroring, matching the other MLXCEL_* switches.
fn block_controller_mode() -> BlockControllerMode {
    match std::env::var("MLXCEL_MTP_BLOCK_CONTROLLER") {
        Ok(value) if value.trim().eq_ignore_ascii_case("proxy") => BlockControllerMode::Proxy,
        Ok(value) if value.trim().eq_ignore_ascii_case("requested") => {
            BlockControllerMode::Requested
        }
        _ => BlockControllerMode::Throughput,
    }
}

/// Whether tree drafting is switched on for this process.
///
/// Off by default, because the tree path is new and the chain path it subsumes
/// is what every measurement so far rests on. The default `Drafter::draft_tree`
/// builds a linear tree, so switching this on without a branching drafter must
/// produce byte-identical output to leaving it off; that equivalence is the
/// first thing to check, and a divergence is the wiring rather than the
/// topology (issue #1204).
fn tree_drafting_enabled() -> bool {
    std::env::var("MLXCEL_MTP_TREE")
        .map(|value| {
            let value = value.trim().to_ascii_lowercase();
            value == "1" || value == "true" || value == "on" || value == "yes"
        })
        .unwrap_or(false)
}

/// Whether `sampling` takes the seed-and-position keyed draw (#4154). A keyed
/// request is keyed on every token: the first bonus and every verify position
/// draw at their absolute position, and the round loop declines the paths
/// that produce greedy tokens (classic-step fallback, tree rounds).
fn draws_keyed(sampling: &SamplingConfig) -> bool {
    crate::sampling_keyed::KeyedDraw::for_row(sampling, 0).is_some()
}

impl<T: MtpTarget> MtpGenerator<T> {
    /// Construct a new generator.
    ///
    /// `block_size` is `K` — the draft block length. The drafter
    /// produces `K-1` proposals per round; the verify pass takes
    /// `K` tokens (`[bonus, draft_0, …, draft_{K-2}]`). `K=4` is the
    /// upstream Gemma 4 default.
    pub fn new(target: T, drafter: Box<dyn Drafter>, block_size: usize) -> Self {
        assert!(
            block_size >= 2,
            "MtpGenerator: block_size must be >= 2 (block_size=1 produces no draft proposals)",
        );
        let configured_block_size = drafter.configured_block_size().unwrap_or(block_size).max(2);
        let prefer_requested_block_size = drafter.prefer_requested_block_size();
        Self {
            target,
            drafter,
            block_size,
            configured_block_size,
            prefer_requested_block_size,
            last_acceptance: None,
            profile_probe_rounds: 0,
            tree_drafting: tree_drafting_enabled(),
            block_controller: BlockThroughputController::new(block_size, configured_block_size),
            block_controller_mode: block_controller_mode(),
        }
    }

    /// Request `rounds` classic-step probe rounds at the start of the next
    /// [`Self::generate`] call (issue #736). A probe round skips the drafter
    /// and verifies only the bonus token: its `[1, 1]` verify forward is
    /// shape-identical to a classic decode step, so its wall-clock is the
    /// measured classic single-token step time surfaced through
    /// [`MtpAcceptanceSummary::probe_ms`]. Each probe emits exactly one
    /// greedy token (the target argmax), so temperature-0 output stays
    /// byte-identical to classic decode; probes are excluded from the
    /// acceptance and round aggregates. Zero (the default) disables probing.
    #[must_use]
    pub fn with_profile_probe_rounds(mut self, rounds: usize) -> Self {
        self.profile_probe_rounds = rounds;
        self
    }

    /// Override the `MLXCEL_MTP_TREE` switch for this generator.
    ///
    /// The environment is read once at construction, which is right for a
    /// process-wide operator switch and useless for a test that has to run
    /// both arms in one process. Tests use this to pin the arm instead of
    /// mutating the environment, which is not safe to do from a parallel
    /// suite (issue #1204).
    pub fn with_tree_drafting(mut self, enabled: bool) -> Self {
        self.tree_drafting = enabled;
        self
    }

    /// Block size (K). Test/diagnostic accessor.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Coarse acceptance + latency summary of the most recent [`Self::generate`]
    /// call, or `None` if no speculative round ran (the request hit EOS on the
    /// seed bonus or `max_tokens == 1`).
    ///
    /// Surfaced for the server's adaptive MTP policy, which profiles the first
    /// few requests of a (target, drafter, hardware) pairing to decide whether
    /// the speculative path is worth running. Cleared at the start of every
    /// `generate`, so it always reflects the latest run, and carries no prompt
    /// data.
    pub fn last_acceptance(&self) -> Option<MtpAcceptanceSummary> {
        self.last_acceptance
    }

    /// Target accessor. Test/diagnostic.
    pub fn target(&self) -> &T {
        &self.target
    }

    /// Drafter accessor (read-only). Test/diagnostic.
    pub fn drafter(&self) -> &dyn Drafter {
        self.drafter.as_ref()
    }

    /// Consume the generator and return the boxed drafter handle.
    ///
    /// Used by the server-side speculative burst path so a
    /// loaded drafter can be reused across multiple requests on the same
    /// worker thread without re-loading from disk. The caller is
    /// expected to [`Drafter::reset`] the returned handle before the
    /// next burst so per-run drafter state (KV cache, accept counters)
    /// is cleared.
    pub fn into_drafter(self) -> Box<dyn Drafter> {
        self.drafter
    }

    /// Consume the generator and return both the target and the boxed
    /// drafter handle.
    ///
    /// Used by the tick-cooperative slice path (issue #734): the target
    /// adapter borrows the model, so the generator cannot live across
    /// scheduler ticks. The caller reconstructs the adapter + generator
    /// each tick, recovers the drafter here at the end of the tick
    /// WITHOUT resetting it (the [`MtpSessionState`] plus a re-arm at
    /// the next round's start carry the cross-round contract), and only
    /// resets it once the whole session finishes.
    pub fn into_parts(self) -> (T, Box<dyn Drafter>) {
        (self.target, self.drafter)
    }

    /// Run the full MTP generate cycle.
    ///
    /// # Arguments
    ///
    /// - `prompt_tokens`: prompt token ids (non-empty). The generator
    ///   runs prefill through the target's
    ///   [`MtpTarget::prefill_and_seed`] hook, samples the first bonus,
    ///   and immediately enters the round loop.
    /// - `max_tokens`: total cap on emitted tokens, including the first
    ///   bonus.
    /// - `sampling`: sampling config. **Greedy parity requires
    ///   `temperature == 0`** — this is the load-bearing correctness
    ///   gate of the MTP path.
    /// - `token_history`: history-dependent-penalty context forwarded to
    ///   [`MtpTarget::prefill_and_seed`] for the first-bonus sample
    ///   (repetition / frequency / presence / DRY). The server burst
    ///   path passes `initial_token_history(&prompt, ..)` so the first
    ///   bonus is byte-identical to the classic decode path; callers
    ///   with no penalty configured pass `&[]`.
    /// - `cancel`: cooperative-cancellation flag. The target reads it
    ///   during the prefill ([`MtpTarget::prefill_and_seed`]); after that it
    ///   is checked **once per round** (not per token) at the top of the
    ///   round loop, where the generator returns early with the tokens it
    ///   has already emitted. The server-side burst
    ///   path passes `&seq.cancelled` so a client disconnect mid-burst
    ///   stops occupying the worker thread. The offline CLI
    ///   path passes `&AtomicBool::new(false)`.
    /// - `logprobs_config`: per-token log-probability capture control.
    ///   When [`LogprobsConfig::enabled`] is false the returned logprobs
    ///   vec is empty (zero-overhead path); when true it carries one
    ///   `Option<TokenLogprobData>` per emitted token, index-aligned
    ///   with the returned `tokens` vec. The server reads the same entries
    ///   round by round from its observer ([`Self::generate_observed`]), so
    ///   speculative responses carry the same `TokenWithLogprobs` payload as
    ///   the classic decode path.
    ///
    /// # Returns
    ///
    /// `(tokens, logprobs, stats)` where `tokens` is the emitted
    /// sequence (including the first bonus at index 0), `logprobs` is
    /// the index-aligned per-token log-probability data (empty when
    /// `logprobs_config.enabled` is false), and `stats` contains the
    /// prefill + decode timing breakdown. `None` when `cancel` stopped the
    /// prefill: no token was drawn and [`Self::last_acceptance`] is `None`.
    pub fn generate(
        &mut self,
        prompt_tokens: &[i32],
        max_tokens: usize,
        sampling: &SamplingConfig,
        token_history: &[i32],
        cancel: &AtomicBool,
        logprobs_config: &LogprobsConfig,
    ) -> Option<(Vec<i32>, Vec<Option<TokenLogprobData>>, GenerationStats)> {
        self.generate_observed(
            prompt_tokens,
            max_tokens,
            sampling,
            token_history,
            cancel,
            logprobs_config,
            &mut run_to_end,
        )
    }

    /// [`Self::generate`] with `observer` called as row 0 with the first bonus
    /// and after every round, or after every step of a classic run. A `Break`
    /// ends the run there, as an EOS token would: the round's rollback has
    /// already run, so the target's caches hold exactly the tokens returned,
    /// less the last one unless a classic step was already queued on it.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_observed(
        &mut self,
        prompt_tokens: &[i32],
        max_tokens: usize,
        sampling: &SamplingConfig,
        token_history: &[i32],
        cancel: &AtomicBool,
        logprobs_config: &LogprobsConfig,
        observer: &mut RoundObserver<'_>,
    ) -> Option<(Vec<i32>, Vec<Option<TokenLogprobData>>, GenerationStats)> {
        assert!(
            !prompt_tokens.is_empty(),
            "MtpGenerator: prompt_tokens must be non-empty",
        );

        // Reset the per-run acceptance summary so `last_acceptance` always
        // reflects this call. The `max_tokens == 0` early return below leaves
        // it `None` (no decode ran); every later exit stamps the round
        // diagnostics' summary via `finish_session`.
        self.last_acceptance = None;

        let prompt_len = prompt_tokens.len();
        if max_tokens == 0 {
            return Some((
                Vec::new(),
                Vec::new(),
                Self::build_stats(
                    prompt_len,
                    0,
                    std::time::Duration::ZERO,
                    std::time::Duration::ZERO,
                ),
            ));
        }

        // Run-to-completion = the resumable session API driven in a tight
        // loop. `begin_session` is the prefill + seed slice; each
        // `step_session` is exactly one speculative round (or one probe
        // round). Because the tick-cooperative server path (issue #734)
        // drives the identical methods, the two paths compute the same
        // rounds, walks, and diagnostics by construction.
        let (mut state, first) = self.begin_session(
            prompt_tokens,
            max_tokens,
            sampling,
            token_history,
            cancel,
            logprobs_config,
        )?;
        let mut emitted: Vec<i32> = Vec::with_capacity(max_tokens);
        emitted.extend_from_slice(&first.new_tokens);
        // `logprobs` is kept index-aligned with `emitted`: a push to one
        // is always paired with a push to the other. Stays empty (no
        // allocation) when `logprobs_config.enabled` is false.
        let mut logprobs: Vec<Option<TokenLogprobData>> = first.new_logprobs;
        state.finished |= observer(0, &emitted, &logprobs).is_break();
        while !state.finished() {
            let out =
                self.step_session_observed(&mut state, sampling, cancel, logprobs_config, observer);
            emitted.extend_from_slice(&out.new_tokens);
            logprobs.extend(out.new_logprobs);
        }
        let (stats, _summary) = self.finish_session(state);
        Some((emitted, logprobs, stats))
    }

    /// Start a resumable MTP generation session (issue #734): run the
    /// prefill + seed capture and emit the first bonus token.
    ///
    /// This is "slice 0" of the tick-cooperative server path. The returned
    /// [`MtpSessionState`] owns every cross-round value (the seed
    /// [`MtpVerifyOutput`] holds MLX array handles, not model borrows), so
    /// the caller can drop this generator, stash the state across scheduler
    /// ticks, reconstruct a generator over a fresh target adapter, and
    /// continue with [`Self::step_session`]. The companion [`MtpStepOutput`]
    /// carries the first bonus token (and its logprob when enabled); when
    /// the first bonus is EOS or `max_tokens == 1`, the session is already
    /// finished.
    ///
    /// The drafter is NOT armed here: [`Self::step_session`] re-arms it from
    /// the stored verify output at the start of every round, which is what
    /// makes the session resumable with a drafter that was held (unreset)
    /// between ticks.
    ///
    /// Argument semantics match [`Self::generate`]. `max_tokens` must be
    /// `>= 1` (the `max_tokens == 0` no-op is `generate`'s early return).
    ///
    /// `None` when `cancel` stopped the prefill (issue #4377): there is no
    /// session, nothing was drawn, and the target's sequence holds part of
    /// the prompt, so the caller drops it. The drafter was not used and comes
    /// back through [`Self::into_parts`].
    pub fn begin_session(
        &mut self,
        prompt_tokens: &[i32],
        max_tokens: usize,
        sampling: &SamplingConfig,
        token_history: &[i32],
        cancel: &AtomicBool,
        logprobs_config: &LogprobsConfig,
    ) -> Option<(MtpSessionState, MtpStepOutput)> {
        assert!(
            !prompt_tokens.is_empty(),
            "MtpGenerator: prompt_tokens must be non-empty",
        );
        assert!(
            max_tokens >= 1,
            "MtpGenerator::begin_session: max_tokens must be >= 1",
        );
        self.last_acceptance = None;

        let prompt_len = prompt_tokens.len();
        let eos_tokens =
            merged_eos_token_ids(self.target.eos_token_ids(), &sampling.stop_token_ids);

        // PREFILL + SEED.
        //
        // Combined: prefill the prompt through the target with sinks
        // armed, sample the first bonus from the last-position logits,
        // and capture hidden + shared K/V for the drafter's first
        // round.
        //
        // A seeded sampler outside the keyed scope (a truncation filter)
        // draws the first bonus from the global key sequence, so the sequence
        // is restarted from the seed first, as plain decode restarts it before
        // its own first token (issue #4377). A prefill draws no random
        // numbers, so seeding before it is seeding right before that draw, for
        // every target. A greedy or keyed request leaves the sequence alone:
        // the classic rows decoding beside it share it.
        seed_key_sequence_if_read(sampling);
        let prefill_start = Instant::now();
        let (first_bonus, verify_out, first_bonus_lp) = self.target.prefill_and_seed(
            prompt_tokens,
            sampling,
            token_history,
            logprobs_config,
            cancel,
        )?;
        let prefill_time = prefill_start.elapsed();
        let diagnostics = MtpRoundDiagnostics::new(prefill_time);

        // Emit the first bonus and short-circuit if it's EOS or
        // max_tokens=1.
        let mut new_logprobs: Vec<Option<TokenLogprobData>> = Vec::new();
        if logprobs_config.enabled {
            new_logprobs.push(first_bonus_lp);
        }
        let finished = eos_tokens.contains(&first_bonus) || max_tokens == 1;
        // Stash the prompt for the one-time stateful-drafter prefill hook
        // only when the target advertised a full prompt hidden. Stateless
        // targets (Gemma 4) leave `verify_hidden_full` as `None`, so this is
        // `None` and the first round is unchanged for them.
        let drafter_prefill_tokens = verify_out
            .verify_hidden_full
            .is_some()
            .then(|| prompt_tokens.to_vec());
        let state = MtpSessionState {
            verify_out,
            bonus: first_bonus,
            drafter_prefill_tokens,
            emitted_count: 1,
            accept_lens: Vec::new(),
            warned_block_override: false,
            announced_tree_round: false,
            probes_remaining: self.profile_probe_rounds,
            // A keyed request (#4154) draws every token at its position, and
            // a classic step returns the greedy token, so it never takes
            // classic steps.
            fallback: ClassicFallback::for_session(
                &self.target,
                &*self.drafter,
                self.block_size,
                self.block_controller_mode == BlockControllerMode::Throughput
                    && !logprobs_config.enabled
                    && !draws_keyed(sampling),
            ),
            diagnostics,
            prefill_time,
            decode_elapsed: Duration::ZERO,
            max_tokens,
            prompt_len,
            eos_tokens,
            finished,
        };
        Some((
            state,
            MtpStepOutput {
                new_tokens: vec![first_bonus],
                new_logprobs,
                finished,
                ..MtpStepOutput::default()
            },
        ))
    }

    /// Run exactly ONE speculative round (or one classic-step probe round,
    /// issue #736) of a session started by [`Self::begin_session`].
    ///
    /// A round is: re-arm the drafter from the stored verify output, draft
    /// `K-1` proposals (skipped for probes), verify-forward
    /// `[bonus, draft_0, …]`, walk, verify-finalize (cache rollback +
    /// shared-KV re-slice), and emit the accepted tokens. The returned
    /// [`MtpStepOutput`] carries this round's newly emitted tokens (with
    /// logprobs when enabled) and whether the session finished (EOS,
    /// budget, cancellation, or drafter failure).
    ///
    /// Calling this after the session finished is a no-op that returns an
    /// empty, finished output.
    ///
    /// ## Resumability contract (issue #734)
    ///
    /// This method touches only `self` (target + drafter + config) and
    /// `state`. The generator may be a FRESH instance over a reconstructed
    /// target adapter, as long as (a) the underlying model's per-sequence KV
    /// slot is untouched since the previous round, (b) the drafter is a
    /// bound handle whose draft-relevant state was not destroyed since the
    /// previous round: held WITHOUT [`Drafter::reset`], or reset by an
    /// implementation whose reset provably preserves it (the MTP assistant
    /// drafter's reset is the trait default no-op, which is what lets the
    /// server rotate one drafter handle across sessions between rounds,
    /// issue #746), and (c) the generator config (`block_size`, probe
    /// count) is the same. The re-arm at the top of the round
    /// re-establishes the drafter's shared-KV binding from `state`'s stored
    /// [`MtpVerifyOutput`], so no drafter-side state needs to survive
    /// between rounds.
    ///
    /// The per-round wall-clock is accumulated into the session's decode
    /// time, so cross-tick gaps between rounds never inflate the reported
    /// decode stats.
    pub fn step_session(
        &mut self,
        state: &mut MtpSessionState,
        sampling: &SamplingConfig,
        cancel: &AtomicBool,
        logprobs_config: &LogprobsConfig,
    ) -> MtpStepOutput {
        self.step_session_observed(state, sampling, cancel, logprobs_config, &mut run_to_end)
    }

    /// [`Self::step_session`] with `observer` called as row 0 with the tokens
    /// it commits: one by one in a run of classic steps, which can be
    /// 16 long, together after any other round. A `Break` finishes the session.
    ///
    /// Used by: [`Self::generate_observed`], the server's tick slice
    pub fn step_session_observed(
        &mut self,
        state: &mut MtpSessionState,
        sampling: &SamplingConfig,
        cancel: &AtomicBool,
        logprobs_config: &LogprobsConfig,
        observer: &mut RoundObserver<'_>,
    ) -> MtpStepOutput {
        if state.finished {
            return MtpStepOutput::finished_empty();
        }
        let step_start = Instant::now();
        let before = state.diagnostics.summary();
        let mut stepped = false;
        let mut out = self.run_one_round(
            state,
            sampling,
            cancel,
            logprobs_config,
            &mut |row, token, logprobs| {
                stepped = true;
                observer(row, token, logprobs)
            },
        );
        state.decode_elapsed += step_start.elapsed();
        // What the round added to the session's own counters, so the two agree
        // whichever way the round ended.
        let after = state.diagnostics.summary();
        out.proposed_tokens = after.proposed_tokens - before.proposed_tokens;
        out.accepted_draft_tokens = after.accepted_draft_tokens - before.accepted_draft_tokens;
        out.rounds = after.rounds - before.rounds;
        // A cancelled round commits nothing.
        if !stepped
            && !out.new_tokens.is_empty()
            && observer(0, &out.new_tokens, &out.new_logprobs).is_break()
        {
            state.finished = true;
            out.finished = true;
        }
        out
    }

    /// Finish a session: log the round diagnostics and stamp
    /// [`Self::last_acceptance`], exactly as a completed
    /// [`Self::generate`] call does. Returns the run's
    /// [`GenerationStats`] plus the acceptance summary the server's
    /// adaptive MTP policy consumes.
    ///
    /// Must be called exactly once per session, after the session
    /// reports finished (or when the caller abandons it early, e.g. on
    /// cancellation).
    pub fn finish_session(
        &mut self,
        state: MtpSessionState,
    ) -> (GenerationStats, Option<MtpAcceptanceSummary>) {
        state.diagnostics.log(
            self.block_size,
            state.prompt_len,
            state.emitted_count,
            state.decode_elapsed,
            self.drafter.draft_profile(),
        );
        if let Some(fallback) = state.fallback.as_ref() {
            tracing::info!(
                classic_steps = fallback.classic_steps,
                catch_up_ms = fallback.catch_up_ms,
                classic_build_ms = fallback.classic_build_ms,
                classic_wait_ms = fallback.classic_wait_ms,
                policy = %fallback.summary(),
                "MTP classic-decode fallback (issue #3425)"
            );
        }
        let summary = state.diagnostics.summary();
        self.last_acceptance = Some(summary);
        (
            Self::build_stats(
                state.prompt_len,
                state.emitted_count,
                state.prefill_time,
                state.decode_elapsed,
            ),
            Some(summary),
        )
    }

    /// One round of the session round-loop. See [`Self::step_session`] for
    /// the contract; this private body is the former `generate` loop body,
    /// restructured so every cross-round value lives in `state`.
    /// `on_classic_step` sees each token of a run of classic steps and can end
    /// it; the tokens of any other round are the caller's to show.
    fn run_one_round(
        &mut self,
        state: &mut MtpSessionState,
        sampling: &SamplingConfig,
        cancel: &AtomicBool,
        logprobs_config: &LogprobsConfig,
        on_classic_step: &mut RoundObserver<'_>,
    ) -> MtpStepOutput {
        if state.emitted_count >= state.max_tokens {
            state.finished = true;
            return MtpStepOutput::finished_empty();
        }
        // Cooperative cancellation: checked once per round (cheap,
        // a single relaxed atomic load), not per token. On a client
        // disconnect the server flips `seq.cancelled` and the session
        // finishes with the tokens emitted so far rather than running
        // the full `max_tokens` budget.
        if cancel.load(Ordering::Relaxed) {
            state.finished = true;
            return MtpStepOutput::finished_empty();
        }
        // One-time stateful-drafter prompt prefill (Qwen 3.5 MTP). Runs on
        // the FIRST round of the session — before the probe branch, because
        // probe rounds also extend the drafter history through the accept
        // hook below and need the prompt prefix in place. Consuming the
        // stashed prompt makes this idempotent across resumed sessions. A
        // hook failure degrades draft quality only (the drafter continues
        // with an empty history), never correctness — greedy parity rests on
        // the target's verify pass alone — so it is logged, not fatal.
        //
        // `verify_hidden_full` is taken (not borrowed) here for the same
        // one-shot reason: this hook is its only consumer, and at
        // P = 32k prompt tokens / H = 5120 the `[1, P, H]` f16 seed hidden
        // is about 335 MB. Taking it clears `state.verify_out` immediately
        // instead of letting it ride, still allocated, through the rest of
        // this round until `verify_finalize` overwrites `state.verify_out`
        // wholesale at the end. This is unrelated to the PER-ROUND
        // `verify_hidden_full` that `verify_finalize` sets below (a much
        // smaller `[1, block, H]` slab consumed every round by
        // `accept_verified_tokens`); that one is untouched by this take,
        // because on any round after the first `drafter_prefill_tokens` is
        // already `None` and this whole block does not run.
        if let Some(prompt_tokens) = state.drafter_prefill_tokens.take()
            && let Some(hidden_full) = state.verify_out.verify_hidden_full.take()
            && let Err(e) = self.drafter.prefill_from_target_hidden(
                &prompt_tokens,
                &hidden_full,
                state.bonus,
                sampling,
            )
        {
            tracing::warn!(
                "MTP drafter prompt prefill failed: {e}; continuing with an empty \
                 drafter history"
            );
        }
        // [#736] Classic-step probe rounds. While the adaptive policy is
        // profiling, the first `profile_probe_rounds` rounds skip the
        // drafter and verify only the bonus token: the resulting `[1, 1]`
        // verify forward is shape-identical to a classic decode step, so
        // its wall-clock is the measured classic step time the policy's
        // measured-cost estimator divides by. A probe emits exactly one
        // target token (the walk over an empty draft returns the target's
        // argmax, or its keyed draw for a keyed request, #4154), the token
        // classic decode picks from the same logits. Probes are recorded
        // separately from the speculative aggregates below.
        let is_probe = state.probes_remaining > 0;
        // [#3425] The classic-decode fallback picks this round's width; at
        // width 1 it runs classic steps instead of a round. Before a drafted
        // round the drafter first takes the classic steps it has not seen,
        // outside the round's timing.
        let mut fallback_round: Option<(usize, Instant)> = None;
        if !is_probe && let Some(fallback) = state.fallback.as_ref() {
            let width = fallback.decide(state.max_tokens - state.emitted_count + 1);
            if width == 1
                && let Some(out) =
                    self.run_classic_fallback(state, sampling, cancel, on_classic_step)
            {
                return out;
            }
            if let Some(fallback) = state.fallback.as_mut() {
                fallback.catch_up(&mut *self.drafter, sampling);
                fallback_round = Some((width.max(2), Instant::now()));
            }
        }
        // A round proposes either a chain or a tree. The capability question
        // is asked here, before anything is drafted, because the target's
        // rollback moves with its cache state and the verify forward has
        // already appended the block by the time a refusal could surface
        // (issue #1204).
        // A keyed request (#4154) stays on the chain: the tree verify has no
        // keyed draw, so a tree round would emit argmax tokens between keyed
        // ones.
        let tree_available = !is_probe
            && self.tree_drafting
            && !draws_keyed(sampling)
            && self.target.tree_round_is_available();
        let use_tree = tree_available;
        // Report the outcome once per session, at a level an operator sees.
        // "The flag is set" and "the tree path ran" are different claims: the
        // per-round capability question can answer no every round and leave
        // the session silently on the chain path, which would make a
        // linear-tree equivalence check pass for the wrong reason.
        if self.tree_drafting && !is_probe && !state.announced_tree_round {
            state.announced_tree_round = true;
            if tree_available {
                tracing::info!(
                    block_size = self.block_size,
                    "MTP is drafting trees this session (MLXCEL_MTP_TREE)"
                );
            } else if draws_keyed(sampling) {
                tracing::info!(
                    "MLXCEL_MTP_TREE is set but this request takes the keyed draw (#4154), \
                     which the tree verify does not carry; staying on the chain path"
                );
            } else {
                tracing::warn!(
                    "MLXCEL_MTP_TREE is set but the target declined a tree round;                      staying on the chain path"
                );
            }
        }
        // (width, start) of a round the throughput comparator will be fed at
        // the end of this step. `None` for probe rounds, for the proxy /
        // prefer-requested paths, and for rounds that bail out early (a
        // drafter failure or rollback refusal spends time this round, but
        // charging a terminal round to either arm would bias the window it
        // lands in).
        let mut throughput_round: Option<(usize, Instant)> = None;
        let (draft_tokens, draft_tree): (Vec<i32>, Option<DraftTree>) = if is_probe {
            state.probes_remaining -= 1;
            (Vec::new(), None)
        } else {
            // Bound the block size by the remaining budget. When the
            // operator requested a block larger than the drafter's
            // configured depth, the throughput comparator alternates
            // measurement windows between the two widths and holds
            // whichever measures more emitted tokens per millisecond
            // (issue #1207); `MLXCEL_MTP_BLOCK_CONTROLLER=proxy` restores
            // upstream's fully-accepted-prefix gate. The `+1` is because
            // the verify input is `[bonus, draft_0, …, draft_{K-2}]`: one
            // prefix bonus position that the round-loop already counts as
            // emitted.
            let remaining = state.max_tokens - state.emitted_count + 1;
            let bs = if let Some((width, _)) = fallback_round {
                width.min(remaining)
            } else if self.prefer_requested_block_size {
                self.block_size.min(remaining)
            } else {
                match self.block_controller_mode {
                    BlockControllerMode::Requested => self.block_size.min(remaining),
                    BlockControllerMode::Proxy => effective_mtp_block_size(
                        self.block_size,
                        self.configured_block_size,
                        &state.accept_lens,
                        remaining,
                    ),
                    BlockControllerMode::Throughput => self.block_controller.decide(remaining),
                }
            };
            if bs <= 1 {
                state.finished = true;
                return MtpStepOutput::finished_empty();
            }
            state.diagnostics.record_effective_block(bs);
            // Warn once, at the level an operator sees by default, when the
            // controller overrides a request that the budget did not force.
            // A request silently reduced to the configured depth is the case
            // that makes `--draft-block-size` look tunable when it is not
            // (issue #1206); a reduction the remaining budget forced is
            // ordinary end-of-generation behavior and stays quiet. Under the
            // throughput comparator the narrower rounds are measurement, not
            // a verdict, so the message names the mechanism that would
            // expand it.
            if bs < self.block_size
                && self.block_size <= remaining
                && fallback_round.is_none()
                && !state.warned_block_override
            {
                state.warned_block_override = true;
                if self.block_controller_mode == BlockControllerMode::Proxy {
                    tracing::warn!(
                        requested = self.block_size,
                        effective = bs,
                        configured = self.configured_block_size,
                        "MTP drafted at a narrower block than requested: the proxy controller \
                         holds this drafter at its configured depth until recent acceptance shows \
                         that prefix is usually fully accepted (MLXCEL_MTP_BLOCK_CONTROLLER=proxy)"
                    );
                } else {
                    tracing::warn!(
                        requested = self.block_size,
                        effective = bs,
                        configured = self.configured_block_size,
                        "MTP drafted at a narrower block than requested: the throughput \
                         comparator holds the configured depth until the requested width \
                         measures more emitted tokens per millisecond over a recent window \
                         (issue #1207)"
                    );
                }
            }

            if !self.prefer_requested_block_size
                && self.block_controller_mode == BlockControllerMode::Throughput
            {
                throughput_round = Some((bs, Instant::now()));
            }

            // Arm the drafter's shared K/V from the stored verify output
            // (the seed capture on round 1, the previous round's
            // post-rollback slabs afterwards). Running the arm at the
            // START of the round, rather than at the end of the previous
            // one, is what makes the session resumable across scheduler
            // ticks: a drafter held (unreset) between ticks is re-armed
            // here from `state` alone, and the data is identical to the
            // legacy end-of-round arm because `set_shared_kv` is a
            // stateless overwrite consumed only by the `draft_block`
            // below. Probe rounds never consult the drafter, so they
            // skip the arm entirely.
            let set_shared_start = Instant::now();
            self.set_shared_kv_from_verify(&state.verify_out);
            state.diagnostics.set_shared_kv_ms += duration_ms(set_shared_start.elapsed());

            // Drafter produces K-1 proposals. Pass the bonus + last
            // hidden captured from the previous verify pass (or the
            // seed verify on the first round).
            let hidden = state.verify_out.next_hidden.as_ref();
            let draft_start = Instant::now();
            // Both arms charge `draft_ms` on success and on failure, because a
            // failing drafter still spent the time.
            let outcome = if use_tree {
                self.drafter
                    .draft_tree(state.bonus, hidden, bs, sampling)
                    .map(|tree| (Vec::new(), Some(tree)))
            } else {
                self.drafter
                    .draft_block(state.bonus, hidden, bs, sampling)
                    .map(|tokens| (tokens, None))
            };
            state.diagnostics.draft_ms += duration_ms(draft_start.elapsed());
            match outcome {
                Ok(proposal) => proposal,
                Err(e) => {
                    // Drafter failed; bail out cleanly. We've already
                    // emitted at least the seed bonus, so finish with what
                    // we have rather than panicking. Future hardening
                    // can surface this through GenerationStats.
                    let _ = e;
                    state.finished = true;
                    return MtpStepOutput::finished_empty();
                }
            }
        };

        // Verify input = [bonus, draft_0, ..., draft_{K-2}].
        // If the drafter returned fewer than bs-1 proposals (e.g.
        // it short-circuited on a non-greedy path), `bs` shrinks
        // accordingly so the verify shape stays consistent.
        let actual_bs = match draft_tree.as_ref() {
            // A tree's node count already includes the root, which is the
            // bonus the chain path prepends by hand, so the two agree on what
            // the verify block length means.
            Some(tree) => tree.len(),
            None => draft_tokens.len() + 1,
        };
        let verify_input: Vec<i32> = match draft_tree.as_ref() {
            Some(tree) => tree.tokens().to_vec(),
            None => {
                let mut input = Vec::with_capacity(actual_bs);
                input.push(state.bonus);
                input.extend_from_slice(&draft_tokens);
                input
            }
        };

        // Phase 1: sink-aware forward. The target's KV cache is now
        // `bs` longer than before the call. We have target_tokens
        // for the walk; the captured state holds hidden + shared
        // K/V slabs for the finalize step.
        let verify_forward_start = Instant::now();
        let forward_out = match draft_tree.as_ref() {
            Some(tree) => match self
                .target
                .verify_forward_tree(tree, sampling, logprobs_config)
            {
                Ok(out) => out,
                Err(refusal) => {
                    // `tree_round_is_available` said yes above, so this is a
                    // target bug rather than a configuration. Nothing has been
                    // appended yet, so finishing is clean.
                    tracing::warn!(
                        reason = refusal.reason,
                        "MTP tree verify refused after the target reported a tree round available"
                    );
                    state.finished = true;
                    return MtpStepOutput::finished_empty();
                }
            },
            // `verify_input[0]` is the bonus, the last emitted token, so the
            // first target token is drawn at the next position.
            None => self.target.verify_forward(
                &verify_input,
                sampling,
                logprobs_config,
                state.prompt_len + state.emitted_count,
            ),
        };
        let verify_elapsed_ms = duration_ms(verify_forward_start.elapsed());

        // Walk the draft against the target's argmax tokens.
        let budget = state.max_tokens - state.emitted_count;
        let walk_start = Instant::now();
        // The tree walk carries one extra thing the chain walk has no need
        // for: the accepted node path. For a linear tree that path is
        // `[0, 1, ..., accepted]` and the rollback it drives reduces to the
        // tail trim the chain path does, which is the equivalence to check
        // first when this is switched on.
        let (walk, accepted_path) = match draft_tree.as_ref() {
            Some(tree) => {
                let tree_walk = tree.walk(&forward_out.target_tokens, budget);
                (
                    WalkResult {
                        accepted: tree_walk.accepted,
                        new_tokens: tree_walk.new_tokens,
                    },
                    Some(tree_walk.path),
                )
            }
            None => (
                speculative_walk(&draft_tokens, &forward_out.target_tokens, budget),
                None,
            ),
        };
        if !is_probe {
            state.diagnostics.speculative_walk_ms += duration_ms(walk_start.elapsed());
        }
        if is_probe {
            // Probe rounds stand in for classic decode steps: their
            // verify time is the classic-step signal and they stay out
            // of the speculative round/acceptance aggregates (and out of
            // `accept_lens`, so the adaptive block controller's recent
            // window only sees real speculative rounds).
            state.diagnostics.record_probe(verify_elapsed_ms);
        } else {
            state.diagnostics.verify_forward_ms += verify_elapsed_ms;
            // `actual_bs - 1` rather than `draft_tokens.len()`: identical on
            // the chain path by construction, and the only form that is right
            // for a tree, whose proposals are not a flat vector.
            state
                .diagnostics
                .record_round(actual_bs - 1, walk.accepted, walk.new_tokens.len());
            state.accept_lens.push(walk.accepted as f64);
        }

        // Diagnostic: where in the block the drafter first missed, and what
        // the target chose instead. Paired with the adapter's `MTPGAP` lines
        // (same flag) it answers the question raising acceptance turns on:
        // is a miss a position the target itself was nearly indifferent
        // about, which no drafter can win, or one it was sure about, which is
        // drafter headroom.
        if !is_probe && std::env::var("MLXCEL_MTP_GAP_LOG").is_ok() {
            let drafts = draft_tokens
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let targets = forward_out
                .target_tokens
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(",");
            eprintln!(
                "MTPWALK\t{actual_bs}\t{}\t{drafts}\t{targets}",
                walk.accepted
            );
        }

        // Phase 2: rollback the cache + slice shared K/V based on
        // the walk's accepted count. This consumes the captured
        // state from phase 1. `target_logprobs` is pulled out
        // *before* `forward_out` is moved into `verify_finalize`.
        let target_logprobs = forward_out.target_logprobs;
        let verify_finalize_start = Instant::now();
        state.verify_out = match accepted_path.as_ref() {
            Some(path) => {
                match self
                    .target
                    .verify_finalize_tree(path, actual_bs, forward_out.captured)
                {
                    Ok(out) => out,
                    Err(refusal) => {
                        // No fallback exists here. The verify block is on the
                        // cache and only a tree-aware rollback takes it off, so
                        // continuing would decode against a tail that no longer
                        // means what the drafter thinks it means. End the session
                        // instead.
                        tracing::error!(
                            reason = refusal.reason,
                            "MTP tree rollback refused after its block was appended;                          ending the speculative session"
                        );
                        state.finished = true;
                        return MtpStepOutput::finished_empty();
                    }
                }
            }
            None => self
                .target
                .verify_finalize(walk.accepted, actual_bs, forward_out.captured),
        };
        if !is_probe {
            state.diagnostics.verify_finalize_ms += duration_ms(verify_finalize_start.elapsed());
        }

        // Emit accepted tokens. `walk.new_tokens[i] == target_tokens[i]`
        // for every `i` (accepted draft tokens matched the target by
        // construction; the final entry is the target's bonus), so
        // `target_logprobs[i]` is the correct log-probability for
        // `walk.new_tokens[i]`.
        //
        // That holds for a chain only. A tree's verify rows are its nodes, and
        // `walk.new_tokens[i]` is the target's choice at node
        // `accepted_path[i]`, which is `i` on a chain but not once a branch is
        // taken (a path `[0, 2]` takes the root's second child): the row to
        // read is the path's node.
        let mut new_tokens: Vec<i32> = Vec::with_capacity(walk.new_tokens.len());
        let mut new_logprobs: Vec<Option<TokenLogprobData>> = Vec::new();
        for (i, &tok) in walk.new_tokens.iter().enumerate() {
            new_tokens.push(tok);
            state.emitted_count += 1;
            if logprobs_config.enabled {
                let row = match accepted_path.as_ref() {
                    Some(path) => path.get(i).copied(),
                    None => Some(i),
                };
                // Defensive `.get(row)`: `target_logprobs` is aligned
                // 1:1 with `target_tokens` (length `actual_bs`) and
                // `walk.new_tokens.len() <= actual_bs`, so `i` is
                // always in range, but a missing entry degrades to
                // `None` rather than panicking. A tree path holds a node for
                // every emitted token (one more when the budget cuts the
                // round before its bonus), and every node is a verify row,
                // so `path[i]` is in range for the same reason.
                let lp = row.and_then(|row| target_logprobs.as_ref()?.get(row).cloned());
                new_logprobs.push(lp);
            }
            if state.eos_tokens.contains(&tok) || state.emitted_count >= state.max_tokens {
                state.finished = true;
                return MtpStepOutput {
                    new_tokens,
                    new_logprobs,
                    finished: true,
                    ..MtpStepOutput::default()
                };
            }
        }

        // Stateful-drafter history extension (Qwen 3.5 MTP): after the
        // rollback, hand the drafter the full verify hidden so it trims its
        // rejected in-round tail, appends the accepted tokens paired with the
        // target's true hidden, and precomputes the next round's seed.
        // `state.verify_out` was just replaced by `verify_finalize`, so its
        // `verify_hidden_full` is THIS round's block hidden. Probe rounds
        // take the same path (draft_tokens is empty, accepted == 0), which
        // keeps the drafter history position-synchronized with the target
        // cache across probes. Stateless targets carry `None` and skip.
        // Early-finish rounds returned above without this call — the drafter
        // is reset before its next session, so nothing is lost. Failures
        // degrade draft quality only and are logged, not fatal.
        if accepted_path.is_some() && state.verify_out.verify_hidden_full.is_some() {
            // A stateful drafter trims its in-round tail against the chain it
            // proposed, and a tree's accepted set is a path through a
            // branching proposal rather than a prefix of one chain, so the
            // hook has no tree form. Unreachable today rather than merely
            // unimplemented: the one tree-capable target leaves
            // `verify_hidden_full` as `None`. Warned rather than guessed
            // (issue #1204).
            tracing::warn!(
                "MTP tree round on a stateful drafter: skipping accept_verified_tokens, which                  has no tree form yet"
            );
        } else if let Some(hidden_full) = state.verify_out.verify_hidden_full.as_ref() {
            let accept_started = Instant::now();
            let outcome = self.drafter.accept_verified_tokens(
                hidden_full,
                &draft_tokens,
                walk.accepted,
                &new_tokens,
                sampling,
            );
            // Charged whether or not the hook succeeded: a failing hook
            // still spent the time, and hiding that would understate the
            // round exactly where issue #1185 needs it accounted for.
            state.diagnostics.accept_hook_ms += duration_ms(accept_started.elapsed());
            if let Err(e) = outcome {
                tracing::warn!(
                    "MTP drafter accept_verified_tokens failed: {e}; drafter history reset"
                );
            }
        }

        // Feed the throughput comparator with what this round actually
        // delivered: everything from the shared-K/V arm through the accept
        // hook, against everything it emitted. Per-round attribution of
        // lazily-evaluated GPU work is approximate (a round can execute a
        // predecessor's deferred tail), which is why the comparator only
        // ever reads window sums.
        if let Some((bs, started)) = throughput_round {
            self.block_controller.record_round(
                bs,
                new_tokens.len(),
                duration_ms(started.elapsed()),
            );
        }
        if let (Some((_, started)), Some(fallback)) = (fallback_round, state.fallback.as_mut()) {
            fallback.record_round(actual_bs, walk.accepted, duration_ms(started.elapsed()));
        }

        // Next round's bonus is the last emitted token. `walk.new_tokens`
        // always carries at least the target's own token at position 0
        // (the budget is >= 1 at the top of the round), so the fallback
        // to the previous bonus is defensive only.
        state.bonus = *new_tokens.last().unwrap_or(&state.bonus);

        MtpStepOutput {
            new_tokens,
            new_logprobs,
            finished: false,
            ..MtpStepOutput::default()
        }
    }

    /// One run of classic steps the fallback chose (issue #3425): emit them,
    /// keep their rows for the drafter, and leave `state` as a round that
    /// emitted the same tokens would. `None` when the target builds no
    /// classic step; the fallback is then dropped for the session and the
    /// caller drafts.
    fn run_classic_fallback(
        &mut self,
        state: &mut MtpSessionState,
        sampling: &SamplingConfig,
        cancel: &AtomicBool,
        observer: &mut RoundObserver<'_>,
    ) -> Option<MtpStepOutput> {
        let steps = state
            .fallback
            .as_ref()?
            .classic_run_len(state.max_tokens - state.emitted_count);
        let Some(run) = run_classic_steps(
            &self.target,
            state.bonus,
            steps,
            &state.eos_tokens,
            cancel,
            sampling,
            observer,
        ) else {
            tracing::warn!(
                "MTP target claims exactness at every verify width but builds no classic step; \
                 drafting every round"
            );
            state.fallback = None;
            return None;
        };
        let Some(last_hidden) = run.hidden.last().map(|row| crate::ffi::copy(row)) else {
            state.finished = true;
            return Some(MtpStepOutput::finished_empty());
        };
        let new_tokens = run.tokens.clone();
        let ended = run.ended;
        if let Some(fallback) = state.fallback.as_mut() {
            fallback.record_classic_run(run);
        }
        let steps = new_tokens.len();
        state.emitted_count += steps;
        state.bonus = new_tokens[steps - 1];
        let kv_offset = state.verify_out.kv_offset + steps;
        state.verify_out = MtpVerifyOutput {
            next_hidden: last_hidden,
            next_shared_kv: Vec::new(),
            kv_offset,
            bonus_position: kv_offset.saturating_sub(1),
            verify_hidden_full: None,
        };
        state.finished = ended || state.emitted_count >= state.max_tokens;
        Some(MtpStepOutput {
            new_tokens,
            finished: state.finished,
            ..MtpStepOutput::default()
        })
    }

    /// Wire the verify output's `next_shared_kv` into the drafter's
    /// `set_shared_kv`.
    ///
    /// Best-effort: the round-loop continues even if the drafter
    /// rejects the call (the next `draft_block` will fail closed and
    /// the outer loop bails out). Tests assert the slabs reach the
    /// drafter; real-model integration gates on a stricter
    /// error path via `GenerationStats.errors` or similar.
    fn set_shared_kv_from_verify(&mut self, verify_out: &MtpVerifyOutput) {
        let refs = verify_out.shared_kv_refs();
        let shared_kv = SharedKv::new(&refs);
        let _ = self.drafter.set_shared_kv(
            shared_kv,
            verify_out.kv_offset,
            verify_out.bonus_position,
            /* left_padding */ 0,
        );
    }

    pub(super) fn build_stats(
        prompt_count: usize,
        gen_count: usize,
        prefill_time: Duration,
        decode_time: Duration,
    ) -> GenerationStats {
        let prefill_ms = duration_ms(prefill_time);
        let decode_ms = duration_ms(decode_time);
        // `gen_count` includes the first bonus `prefill_and_seed` sampled
        // before the decode window opened.
        let decode_count = gen_count.saturating_sub(1);
        GenerationStats {
            prompt_tokens: prompt_count,
            generated_tokens: gen_count,
            prefill_time_ms: prefill_ms,
            decode_time_ms: decode_ms,
            prefill_tok_per_sec: if prefill_ms > 0.0 {
                prompt_count as f64 / (prefill_ms / 1000.0)
            } else {
                0.0
            },
            decode_tok_per_sec: crate::generate::decode_tok_per_sec(decode_count, decode_ms),
        }
    }
}
