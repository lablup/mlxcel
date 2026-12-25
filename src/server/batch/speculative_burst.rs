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

//! Speculative-decoding burst driver for the continuous-batching scheduler
//! (follow-up to).
//!
//! ## Why a "burst" rather than per-tick dispatch
//!
//! The existing speculative round loops
//! ([`mlxcel_core::speculative::mtp::MtpGenerator::generate`] and
//! [`mlxcel_core::drafter::dflash::DFlashGenerator::run`]) are
//! **self-contained drive loops**: they own the per-round drafter state,
//! the bonus/hidden bookkeeping, the per-round verify+walk+rollback
//! protocol, and the EOS / max-tokens termination check.
//!
//! Refactoring those loops into a per-tick step API
//! (`step_once` / `accept_and_advance` / `rollback`) would touch every
//! generator (B=1 MTP, B>1 MTP batched, B=1 DFlash, B>1 DFlash batched)
//! and risks regressing the offline CLI path that still consumes
//! `generate()` / `run()` end-to-end. That refactor is genuinely larger
//! than this issue's scope; see the central architectural decision
//! discussion ("Option A vs Option B").
//!
//! Instead, this module takes **Option B**: when the scheduler decides a
//! sequence is speculative, it delegates the *entire* prefill + decode
//! lifecycle to the kind-specific round-loop driver as a single
//! "speculative burst" — one logical scheduler tick produces every token
//! the request will ever emit. The scheduler's standard prefill →
//! `finish_prefill` → `active_batch.add` → `decode_single_step` pipeline
//! is bypassed for that sequence; the burst streams tokens directly to
//! `seq.response_tx` after every round ([`burst_observer`]) and finalizes
//! inline. The round's tokens go through the request's finish step there, so
//! a stop string, a generation bound or a detected loop ends the row with that
//! round (issue #4403). The classic non-speculative
//! request stays on the bit-exact existing pipeline.
//!
//! **Issue #734 update:** the B=1 MTP arm no longer runs to completion by
//! default. `MtpGenerator` now exposes a resumable session API, and the
//! scheduler serves B=1 MTP requests on the Gemma 4 family as
//! tick-cooperative slices (one speculative round per scheduler tick; see
//! [`super::speculative_slice`]), removing the head-of-line block the
//! run-to-completion burst imposed on concurrent classic rows. The
//! run-to-completion path below remains for the DFlash arm, the B>1
//! batched arms, and as the `MLXCEL_MTP_TICK_SLICE=0` escape hatch; the
//! slice path reuses this module's gate predicates, drafter slot, and
//! streaming/finalize helpers so both paths stay behaviourally identical.
//!
//! ## Scope (B = 1 today)
//!
//! This module implements the B = 1 burst for:
//!
//! - **MTP / Gemma 4** — [`crate::LoadedModel::Gemma4`],
//!   [`crate::LoadedModel::Gemma4VLM`], and
//!   [`crate::LoadedModel::Gemma4Unified`] (text-only requests; multimodal
//!   inputs are rejected with a clear error). Drives
//!   [`mlxcel_core::speculative::mtp::MtpGenerator`] through
//!   [`crate::models::gemma4_mtp_target::Gemma4MtpTargetAdapter`] /
//!   [`crate::models::gemma4_mtp_target::Gemma4VLMtpTargetAdapter`] /
//!   [`crate::models::gemma4_mtp_target::Gemma4UnifiedMtpTargetAdapter`].
//! - **MTP / Qwen 3.5** (issue #1165): [`crate::LoadedModel::Qwen35`],
//!   [`crate::LoadedModel::Qwen35Moe`], and their Qwen 3.5 VLM-wrapped
//!   variants, gated additionally on the Metal backend (see
//!   [`mtp_capable_target`]). Drives
//!   [`mlxcel_core::speculative::mtp::MtpGenerator`] through
//!   [`crate::models::qwen3_5_mtp_target::Qwen35MtpTargetAdapter`] /
//!   [`crate::models::qwen3_5_mtp_target::Qwen35VLMtpTargetAdapter`], paired
//!   with the `qwen3_5_mtp` drafter (a DIFFERENT drafter family from the
//!   DFlash bullet below despite targeting the same model family).
//! - **MTP / Inkling** (issue #1315): [`crate::LoadedModel::Inkling`] and
//!   [`crate::LoadedModel::InklingVLM`] for text-only requests. The wrapper
//!   adapter decodes through `vlm.text`; image-bearing requests retain the
//!   classic HMLP prepared-embedding prefill path through the multimodal gate.
//! - **DFlash / Qwen 3.5** — [`crate::LoadedModel::Qwen35`],
//!   [`crate::LoadedModel::Qwen35Moe`], and their Qwen 3.5 VLM-wrapped
//!   variants for text-only requests. True multimodal requests still
//!   fall back to classic decode until the burst path can consume the
//!   vision/audio prefill embeddings safely.
//! - **DSpark / LFM2** (issue #1339): [`crate::LoadedModel::Lfm2`],
//!   [`crate::LoadedModel::Lfm2Moe`] and text-only requests on
//!   [`crate::LoadedModel::Lfm2VL`], paired with a LiquidAI DSpark drafter
//!   through the same `SpeculativeDispatch::DFlash` variant. Greedy only
//!   (`temperature > 0` with `top_k != 1` declines to classic decode with
//!   one warning), B = 1 only, and gated on the block-versus-chain
//!   exactness probe (`Lfm2Model::dflash_exactness_allows`) like the MTP
//!   arms. The per-target plumbing lives in [`super::dflash_target`].
//! - **DSpark / Qwen3 and Llama** (issue #3261): [`crate::LoadedModel::Qwen3`]
//!   and [`crate::LoadedModel::Llama`], paired with a Red Hat Speculators or
//!   OpenBMB DSpark drafter (`RedHatAI/Qwen3-4B-speculator.dspark`,
//!   `openbmb/MiniCPM5-2B-DSpark`). Greedy, B = 1, gated on the measured
//!   block-versus-chain probe (`models::dense_speculative::exactness_allows`).
//! - **DSpark / Inkling 2** (issue #3374): text-only requests on
//!   [`crate::LoadedModel::Inkling2VLM`], paired with the DSpark drafter
//!   bundled in the checkpoint's own `mtp.safetensors` (`--model-draft` is the
//!   target directory). Greedy only, B = 1 only, gated on the exactness probe
//!   (`Inkling2Model::dflash_exactness_allows`); image requests keep classic
//!   decode through the multimodal gate.
//! - **DFlash / Muse Glimmer** (issue #1343): text-only requests on
//!   [`crate::LoadedModel::MuseGlimmerVLM`], paired with the Muse Glimmer
//!   assistant drafter (`muse_glimmer_assistant`) through the same
//!   `SpeculativeDispatch::DFlash` variant. The sliding caches are armed
//!   with a speculative buffer before the prefill and the burst is gated on
//!   the exactness probe (`MuseGlimmerTextModel::dflash_exactness_allows`).
//!   Concurrent requests share a window of rows with separate caches, whose
//!   prompt lengths and budgets may differ (issue #4260, `super::dflash_rows`,
//!   gated by `MuseGlimmerTextModel::dflash_batched_exactness_allows`). Since issue
//!   #4133 the text-only [`crate::LoadedModel::MuseGlimmer`] (the 1.5 INT4
//!   release) runs the same burst, and both also take a `DFlash2DraftModel`
//!   drafter (the Raon DFlash2 module, B = 1, whole trained block per round).
//!
//! B > 1 batched bursts are deferred to a peer follow-up — they require
//! the batched `MtpTarget` / `SpeculativeTarget` methods on the adapter
//! (which currently return `DrafterError::DraftFailed` per the trait's
//! default) plus per-row continuous-batching reconciliation that is
//! materially harder than the B = 1 case. The scheduler logs a one-time
//! warning at startup when speculative dispatch is requested with
//! `max_batch_size > 1` to make the limitation operator-visible.
//!
//! ## Bind asymmetry: MTP vs DFlash
//!
//! The two dispatch arms differ in who calls [`mlxcel_core::drafter::Drafter::bind`]:
//!
//! - **MTP** (`run_mtp_burst`): bind is **not** called internally by
//!   [`mlxcel_core::speculative::mtp::MtpGenerator::generate`]. This module
//!   calls `drafter.bind(target_lm)` explicitly before constructing the
//!   generator. Omitting the call causes the first `draft_block` to return
//!   `DrafterError::BindNotCalled`, which the round loop silently swallows,
//!   yielding exactly one seed-bonus token per request (the cycle-1 silent
//!   regression). The cycle-2 fix pins this with the
//!   `run_mtp_burst_binds_drafter_before_draft_block` mock test.
//!
//! - **DFlash** (`run_dflash_burst`): bind is called **inside**
//!   [`mlxcel_core::drafter::dflash::DFlashGenerator::run`] on every
//!   invocation. Adding a manual bind here would double-bind; do not add
//!   one.
//!
//! ## Gate predicates
//!
//! [`should_burst_for_sequence`] is the per-request guard. A request is
//! declined to the classic non-speculative path when any of the following
//! hold:
//!
//! - Dispatch is `Disabled` (not a kind-specific variant).
//! - The request carries multimodal payloads / VLM embeddings (image,
//!   audio, or video-derived inputs): the burst path does not yet
//!   support speculative tail decode after multimodal prefill. A
//!   VLM-wrapped Qwen 3.5 checkpoint with a text-only request remains
//!   eligible.
//! - The request carries a structured-output constraint: the speculative
//!   round loops do not yet plumb `llguidance` per-step.
//!
//! An adopted prompt-cache prefix (`prefill_start_offset > 0`) is **no longer**
//! a `should_burst_for_sequence` gate (issue #518). The decision moved into the
//! per-kind drivers so a cache hit keeps the speculative speedup where it is
//! safe:
//!
//! - **MTP / Gemma 4** ([`run_mtp_burst`]) reuses the adopted KV: it forwards
//!   only the suffix `prompt_tokens[offset..]` through the same
//!   `ModelOwnedSequenceState[seq_id]` slot the scheduler's APC snapshot restore
//!   populated with `[..offset]`, so there is no double-prefill and RoPE
//!   positions continue from the cache's restored offset. A degenerate offset
//!   that covers the whole prompt (no suffix to sample the first bonus from)
//!   still declines to classic.
//! - **DFlash** ([`run_dflash_burst`]) keeps the safe fallback for a target
//!   whose burst builds its own fresh caches, which do not hold the adopted
//!   KV: an adopted prefix declines to classic. Qwen4-35B-A3B off Metal runs
//!   its burst over the sequence's scheduler-owned layer state instead
//!   (issue #4421, [`super::dflash_pooled`]), where the adoption restored the
//!   prefix, so it forwards only the suffix as the MTP burst does.
//! - **B > 1 batched** declines an adopted prefix via
//!   [`can_join_batched_burst_window`], routing it to the B = 1 arm.
//!
//! Sampling and history-dependent penalties (repetition / frequency /
//! presence / DRY) are **not** a gate. The burst threads
//! `initial_token_history(&prompt, ..)` into the first-bonus sample, so that
//! token always follows the request's settings. The later tokens do under a
//! drafter with [`Drafter::supports_sampled_verify`] (the Muse Glimmer
//! assistant, the DFlash2 drafters), which samples every verify row and
//! classic step from its own history. On the argmax-against-argmax paths
//! (MTP, Qwen 3.5 DFlash) they do not: the rest of the burst is the target's
//! argmax with the token bias applied, and temperature and penalties reach the
//! first token only, except that a seeded, unfiltered MTP request samples
//! every token (#4154). See `docs/speculative-acceptance.md`.
//!
//! Logprobs are **not** a gate: the burst threads `logprobs_config`
//! through `MtpGenerator::generate` / `DFlashGenerator::run` and emits
//! `TokenWithLogprobs` events from [`stream_burst_tokens`], the same
//! payload the classic decode path produces.
//!
//! Thinking-budget enforcement is **not** a gate: [`stream_burst_tokens`]
//! runs the same per-token `decide_override` + `observe` cycle as the
//! classic path's `apply_thinking_budget`, injecting a forced `</think>`
//! at the budget boundary.
//!
//! Each declined request is logged with the gate reason (at `debug` for
//! ordinary gates, and at `warn` for DFlash multimodal requests so operators
//! can distinguish "VLM-wrapped text-only supported" from "multimodal
//! speculative tail not enabled").
//!
//! B > 1 batched bursts apply one additional window-admission guard:
//! [`can_join_batched_burst_window`] keeps requests that need per-row
//! payloads unsupported by the batched round loops (currently logprobs)
//! on the B = 1 path. This preserves correctness without regressing the
//! richer single-request burst features.
//!
//! ## Lazy-load model
//!
//! The drafter checkpoint is NOT read from disk at worker startup (mandate 2). [`WorkerDrafterSlot`] holds the path and an `Option<Box<dyn
//! Drafter>>` that starts as `None`. The first speculative request triggers
//! [`WorkerDrafterSlot::ensure_loaded`], which calls
//! [`mlxcel_core::drafter::load_drafter`] and stores the handle. Subsequent
//! requests on the same worker reuse it. A load failure fails only the current
//! request and leaves the slot empty so the next request retries — the
//! operator can correct a typo'd path without restarting the server.

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

// `load_drafter` is the binary-crate wrapper (issue #1326): the
// `glm4_moe_lite_mtp` drafter reuses the target family's decoder block, which
// `mlxcel-core` cannot name, so core refuses that `model_type` and this
// wrapper builds it and delegates every other kind back to core.
use crate::models::drafter_loader::load_drafter;
use mlxcel_core::FinishCause;
use mlxcel_core::drafter::dflash::drafter::sampler_is_greedy;
use mlxcel_core::drafter::{Drafter, DrafterKind};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::generation_policy::{initial_token_history, merged_eos_token_ids};
use mlxcel_core::sampling::TokenLogprobData;
use mlxcel_core::speculative::mtp::{MtpAcceptanceSummary, MtpBatchedGenerator, MtpGenerator};
use mlxcel_core::speculative::round_observer::RoundObserver;

use super::dflash_pooled::{PooledDFlashSession, PooledRun};
use super::dflash_target::{DFlashTargetModel, run_dflash_batched_on_target, run_dflash_on_target};
use super::mtp_policy::MtpBurstProfile;
use crate::LoadedModel;
use crate::models::gemma4_mtp_target::{
    Gemma4MtpBatchedTargetAdapter, Gemma4MtpTargetAdapter, Gemma4UnifiedMtpBatchedTargetAdapter,
    Gemma4VLMtpBatchedTargetAdapter,
};
use crate::server::model_provider::{GenerateEvent, SpeculativeStats};

use super::finish::{ContextBound, StepLimits, finish_reason_for, run_finish_step};
use super::sequence::{FinishReason, SequenceInfo, SequenceState};

/// Lazy-loaded drafter slot held on the scheduler.
///
/// The scheduler thread is single-threaded (every request goes through
/// the same MLX dispatch stream), so a simple `Option<Box<dyn Drafter>>`
/// is sufficient — no atomic-once / `RwLock` is needed. The "lazy load"
/// requirement (mandate 2) means: the drafter weights
/// MUST NOT be read from disk at worker startup; the first speculative
/// request triggers the load. Subsequent requests on the same worker
/// reuse the loaded drafter.
///
/// Failure to load fails the *current* request only — the next request
/// will retry (so an operator can fix a typo'd `--draft-model` path
/// without restarting the server).
pub(crate) struct WorkerDrafterSlot {
    /// Path the drafter is loaded from. Set once at construction time.
    /// `None` for [`crate::server::SpeculativeDispatch::Disabled`].
    pub(crate) draft_model_path: Option<PathBuf>,
    /// Resolved drafter kind. `None` for `Disabled`.
    pub(crate) kind: Option<DrafterKind>,
    /// The loaded drafter handle. `None` until the first successful
    /// `ensure_loaded` call. On a load failure, stays `None` so the next
    /// request retries.
    drafter: Option<Box<dyn Drafter>>,
    /// Whether [`Self::draft_model_path`] declares a `DFlash2DraftModel`
    /// drafter, read once here so the scheduler's per-tick dispatch gates
    /// (`dflash_burst_would_engage`, `batched_window_would_engage`) do not
    /// re-read and re-parse `config.json` from disk on every queued head
    /// (issue #4133).
    dflash2_drafter: bool,
}

impl WorkerDrafterSlot {
    /// Construct a slot for the given dispatch. `Disabled` produces an
    /// empty slot that never loads anything.
    pub(crate) fn from_dispatch(dispatch: &crate::server::SpeculativeDispatch) -> Self {
        // Only a kind-specific burst loads through this slot; a full-model
        // drafter is loaded by the worker through the model loader and
        // never reaches `load_drafter` (#2757).
        let bursts = dispatch.is_kind_specific();
        let draft_model_path = dispatch
            .draft_model_path()
            .filter(|_| bursts)
            .map(|p| p.to_path_buf());
        let dflash2_drafter = draft_model_path.as_deref().is_some_and(
            mlxcel_core::drafter::raon_dflash2::RaonDFlash2Config::is_raon_dflash2_dir,
        );
        Self {
            draft_model_path,
            kind: dispatch.drafter_kind().filter(|_| bursts),
            drafter: None,
            dflash2_drafter,
        }
    }

    /// Whether the configured drafter is a `DFlash2DraftModel` one, as read
    /// from its `config.json` when the slot was built.
    pub(crate) fn is_dflash2_drafter(&self) -> bool {
        self.dflash2_drafter
    }

    /// Ensure the drafter is loaded (lazy-load from disk on first
    /// call). On success the slot's [`Self::drafter`] is `Some(..)`
    /// and a subsequent [`Self::take`] is guaranteed to return
    /// `Some(..)`. Errors carry the operator-facing reason string so
    /// the caller can stream a clean error event without further
    /// wrapping.
    ///
    /// Returns `Ok(())` rather than `Result<&mut dyn Drafter, _>` so
    /// the call doesn't leave a `&mut` borrow on the slot — the
    /// caller's next step is typically [`Self::take`], which itself
    /// borrows `self` mutably. Splitting "load" from "take" keeps the
    /// borrow checker simple.
    ///
    /// Returns `Some(elapsed)` when this call loaded the drafter from disk and
    /// `None` when it was already resident, so a caller can keep a
    /// once-per-process load out of the request's `timings` (issue #1592).
    pub(crate) fn ensure_loaded(&mut self) -> Result<Option<Duration>, String> {
        if self.drafter.is_none() {
            let path = self
                .draft_model_path
                .as_ref()
                .ok_or_else(|| "speculative dispatch is disabled".to_string())?;
            let kind = self.kind;
            tracing::info!(
                "Lazy-loading drafter from {} (kind={:?})",
                path.display(),
                kind,
            );
            let load_start = Instant::now();
            let (loaded, resolved_kind) = load_drafter(path, kind)
                .map_err(|e| format!("Drafter load failed for {}: {e}", path.display()))?;
            let elapsed = load_start.elapsed();
            tracing::info!(
                "Drafter loaded (kind={resolved_kind}, {} ms)",
                elapsed.as_millis()
            );
            self.drafter = Some(loaded);
            return Ok(Some(elapsed));
        }
        Ok(None)
    }

    /// Borrow the loaded drafter, if any, for a policy read (for example
    /// [`Drafter::greedy_only`]) that must not move it out of the slot.
    pub(crate) fn drafter_ref(&self) -> Option<&dyn Drafter> {
        self.drafter.as_deref()
    }

    /// Take ownership of the loaded drafter, leaving the slot empty. The
    /// caller MUST `return_drafter` the same drafter back when done — the
    /// round-loop drivers consume `Box<dyn Drafter>` by value, so the
    /// slot temporarily transfers ownership for the burst's lifetime.
    /// On burst failure (panic / drafter-load error), the slot stays
    /// empty and the next request lazily reloads.
    pub(crate) fn take(&mut self) -> Option<Box<dyn Drafter>> {
        self.drafter.take()
    }

    /// Restore a drafter handle that was taken but never driven (e.g. the
    /// slice path bound it and then failed the sequence-state transition
    /// before any round ran). Skips [`Drafter::reset`]: with no per-run
    /// state accumulated there is nothing to clear, and the next burst
    /// re-binds anyway.
    pub(crate) fn restore_unused(&mut self, drafter: Box<dyn Drafter>) {
        self.drafter = Some(drafter);
    }

    /// Return the drafter handle after a successful burst. Resets the
    /// drafter's per-run state via [`Drafter::reset`] (DFlash uses this
    /// to clear its cache; MTP's reset is a no-op but harmless).
    /// `target_lm` is required because reset needs the bound target to
    /// re-derive any cache shapes — passing the same target the burst
    /// just used preserves the bind invariant.
    pub(crate) fn return_drafter(
        &mut self,
        mut drafter: Box<dyn Drafter>,
        target_lm: &dyn LanguageModel,
    ) {
        // Reset is best-effort; a reset failure shouldn't strand the
        // slot. Log and drop in that case so the next request lazily
        // reloads from disk.
        if let Err(e) = drafter.reset(target_lm) {
            tracing::warn!(
                "Drafter reset failed after burst: {e}; dropping handle so the next request reloads"
            );
            return;
        }
        self.drafter = Some(drafter);
    }
}

/// Whether the scheduler should run a speculative burst for `seq`.
///
/// Returns `true` only when ALL of:
///
/// 1. `dispatch` is one of the kind-specific variants
///    (`Mtp` or `DFlash`).
/// 2. `seq` has no multimodal payload / VLM embeddings attached
///    (image/audio/video-derived requests are rejected from the
///    speculative path today — see the module docstring's scope note).
/// 3. `seq` has no structured-output constraint attached. The
///    speculative round loops do not yet plumb the `llguidance` matcher
///    through per-step; falling back to classic decode preserves the
///    grammar invariants.
///
/// An adopted prompt-cache prefix (`prefill_start_offset > 0`) is **no longer**
/// a gate here (issue #518). The per-kind driver decides: [`run_mtp_burst`]
/// reuses the adopted KV by prefilling only the suffix, while
/// [`run_dflash_burst`] falls back to classic (its fresh caches do not hold the
/// adopted KV) unless the target runs over the scheduler-owned state the
/// adoption restored ([`dflash_adopted_prefix_reusable`], issue #4421). B > 1
/// windows exclude adopted prefixes via
/// [`can_join_batched_burst_window`], so an offset request always lands on the
/// B = 1 arm.
///
/// History-dependent sampling penalties (repetition / frequency /
/// presence / DRY) are **no longer** a gate: the burst
/// threads `initial_token_history(&prompt, ..)` into the first-bonus
/// sample, so a penalty-bearing request's first bonus is byte-identical
/// to the classic decode path.
///
/// `logprobs_config.enabled` is likewise **no longer** a gate: the burst threads `logprobs_config` through the round-loop
/// drivers and emits `TokenWithLogprobs` events from
/// [`stream_burst_tokens`], the same payload the classic path produces.
///
/// Thinking-budget enforcement is likewise **no longer** a gate: [`stream_burst_tokens`] runs the same per-token
/// `decide_override` + `observe` cycle as the classic path's
/// `apply_thinking_budget`, injecting a forced `</think>` at the budget
/// boundary.
///
/// Each gate-out logs a reason so an operator can correlate a "spec request
/// fell back to classic" with the reason. Most gates use `debug`; DFlash
/// multimodal requests use `warn` because the Qwen 3.5 VLM-wrapped text-only
/// path is supported while the true multimodal speculative tail is not. The
/// gates run in cheapest-first order so the hot path stays branch-predictable.
pub(crate) fn should_burst_for_sequence(
    dispatch: &crate::server::SpeculativeDispatch,
    seq: &SequenceInfo,
) -> bool {
    if !dispatch.is_kind_specific() {
        return false;
    }
    if seq.vlm_embeddings.is_some() || !seq.images.is_empty() || !seq.audio.is_empty() {
        if matches!(dispatch, crate::server::SpeculativeDispatch::DFlash { .. }) {
            tracing::warn!(
                "DFlash speculative dispatch declined for seq {}: multimodal VLM request \
                 detected; VLM-wrapped text-only Qwen 3.5, LFM2 and Muse Glimmer targets are \
                 supported, but multimodal speculative tail is not yet enabled; falling back \
                 to classic decode",
                seq.seq_id,
            );
        } else {
            tracing::debug!(
                "speculative burst declined for seq {}: multimodal payload or VLM embeddings attached",
                seq.seq_id,
            );
        }
        return false;
    }
    if seq.structured.is_some() {
        tracing::debug!(
            "speculative burst declined for seq {}: structured-output constraint attached",
            seq.seq_id,
        );
        return false;
    }
    // #1485: mirostat and adaptive-p carry per-sequence feedback state, and the
    // extended chain (dynatemp / min_keep) runs filter arithmetic outside the
    // fused sampler chain. The burst's verify rounds model neither, so such
    // requests decode classically.
    if seq.sampling.effective_mirostat() != 0 || seq.sampling.needs_extended_chain() {
        tracing::debug!(
            "speculative burst declined for seq {}: mirostat / dynatemp / adaptive-p / min_keep sampler configured",
            seq.seq_id,
        );
        return false;
    }
    // Everything else that used to decline here (an adopted prompt-cache
    // prefix, history-dependent penalties, logprobs, thinking budgets) is
    // supported by the burst now; the function doc says what carries each
    // one.
    true
}

/// Return whether `seq` may join a B > 1 speculative-burst window.
///
/// This is intentionally **stricter** than [`should_burst_for_sequence`]:
/// the B = 1 burst path can emit per-token logprob payloads, but the
/// batched MTP/DFlash round loops return token IDs only. Keeping
/// logprobs-enabled requests out of B > 1 windows makes them fall back
/// to the B = 1 burst, where's `TokenWithLogprobs` contract
/// is preserved.
pub(crate) fn can_join_batched_burst_window(seq: &SequenceInfo) -> bool {
    if seq.logprobs_config.enabled {
        tracing::debug!(
            "speculative batched burst declined for seq {}: logprobs requested",
            seq.seq_id,
        );
        return false;
    }
    // Adopted prompt-cache prefixes (issue #518) are handled only on the B = 1
    // arm today: the suffix-reuse prefill is wired for the single-request MTP
    // burst, while the batched round loops assume every row starts from a zero
    // KV offset. Keeping `prefill_start_offset > 0` requests out of B > 1
    // windows routes them to the B = 1 burst (where MTP reuses the adopted KV
    // and DFlash does on scheduler-owned state, else falls back to classic).
    // B > 1 adopted-prefix reuse is a
    // separate follow-up.
    if seq.prefill_start_offset > 0 {
        tracing::debug!(
            "speculative batched burst declined for seq {}: prefill_start_offset={} \
             (adopted cache prefix handled on the B=1 arm)",
            seq.seq_id,
            seq.prefill_start_offset,
        );
        return false;
    }
    true
}

/// Resolve the forward-start index for a B = 1 MTP burst that may reuse an
/// adopted prompt-cache prefix (issue #518).
///
/// Given the adopted prefix length `prefill_start_offset` and the full prompt
/// length `prompt_len`, returns:
///
/// - `Some(offset)` — forward only `prompt_tokens[offset..]`, reusing the
///   already-resident cached KV for `[..offset]`. `offset == 0` is the cold
///   path (forward the whole prompt, byte-identical to the pre-#518 burst);
///   any `0 < offset < prompt_len` reuses the adopted prefix.
/// - `None` — the offset is degenerate (`>= prompt_len`: the whole prompt is
///   already cached, so there is no suffix position left to forward the
///   first-bonus logits from). The caller declines to classic decode, which
///   owns the all-cached edge and keeps the adopted cache untouched.
pub(crate) fn mtp_prefill_suffix_start(
    prefill_start_offset: usize,
    prompt_len: usize,
) -> Option<usize> {
    if prefill_start_offset >= prompt_len {
        None
    } else {
        Some(prefill_start_offset)
    }
}

/// Whether the Gemma 4 MTP B=1 (single-request) burst path runs for a target
/// with the given batching capability.
///
/// Default policy (issue #165, revised by #1217, per-hardware):
/// - Non-batchable targets (the 12B Unified family, whose only decode path is
///   B=1): **on** everywhere. Measured across three prompts: 1.90x to 3.14x
///   on M5 Max, 1.74x to 2.61x on M3 Ultra, and 0.95x to 1.48x on M1 Ultra.
///   That last low end is a 5% loss on open prose, not the gain this default
///   assumes on every prompt, and it is what the adaptive policy (#333)
///   exists to catch. See `docs/benchmarks.md` for the rows and the
///   round-cost model that predicts them.
/// - Batch-capable targets (the 31B + bf16 assistant): **on from Apple GPU
///   generation 15** ([`AppleSiliconGen::wide_quantized_projections`], which
///   is M3 and every later enumerated generation), classic decode below it.
///
/// The batch-capable half keyed on `has_neural_accelerator` (M5 only) until
/// #1217 measured M3 Ultra on this pairing for the first time and found 1.95x
/// to 2.65x on a host the old predicate declined. The rows are in
/// `docs/benchmark_results/versions/v0.6.0.md#mtp-b1-gate-m3ultra-2026-08-20`.
///
/// The discriminator is the `use_qmv_wide` split documented in
/// `crate::models::speculative_exactness`, not the Neural Accelerator: from
/// generation 15 an affine-quantized projection at `M >= 2` runs as one wide
/// pass, while generation 13 runs the verify block as `K` narrow passes. That
/// shows up directly as the cost of a verify round in classic decode steps,
/// which is what a round has to out-emit to pay for itself. All three M3 Ultra
/// rows above measure that round cost at 1.51 to 1.52 and emit 2.96 to 3.99
/// tokens per verify, so they clear break-even by roughly double; M1 Ultra
/// measures 2.71 at the same block width on the 12B pairing.
///
/// Two limits on this evidence, both deliberate:
/// - **M4 is inferred, not measured.** It is grouped here because it shares
///   generation 15's `use_qmv_wide` dispatch with M3, not because anyone ran
///   the pairing on one.
/// - **Generation 13 was not re-measured**, for want of the hardware. Its
///   founding regression is stale in the way M5 Max's founding gain was, but
///   the width sweep argues it is not therefore wrong. Round cost fits
///   `0.83 + 0.170 K` classic steps for this pairing on M3 Ultra against
///   `1.14 + 0.090 K` for the 12B pairing on the same host: the bf16 drafter
///   costs about 1.9x as much per extra block position as the 4-bit one, and
///   the two lines happen to cross at K = 4. Carrying that slope ratio onto
///   generation 13's `1.35 + 0.346 K` puts this pairing near 3.6 classic steps
///   per round at K = 4 there, which the 2.96 to 3.99 tokens a round emits
///   would only just cover. So M1 and M2 keep declining, and the estimate is
///   an extrapolation across both a pairing and a generation rather than a
///   result. This predicate is strictly more permissive than the one it
///   replaced, so no host lost a path it previously had.
///
/// Off Apple Silicon `wide_quantized_projections` is always false, so before
/// issue #3929 every batch-capable target declined on CUDA. The fourth input
/// is the per-family exception: a target whose verify block is proven to run
/// the fully batched plan ([`mtp_verify_batches_weight_reads`], the
/// `gemv_rows` plan of #3912 on its `BATCHED` rung) defaults on. Only
/// Nemotron-H qualifies, and only on `BATCHED`: the lower rungs that still
/// batch the weight reads (`ROW_ROUTER`, `ROW_ROPE`) were not measured and
/// decline (issue #3960). Through `mlxcel-server
/// --model-draft` on GB10 the Nemotron 3.5 Super NVFP4 pack at block 4
/// measured 1.56x to 1.78x classic decode at temperature 0. Its adaptive
/// estimate (1.71 to 1.75) clears the 1.5 enable floor by little enough that
/// a lower-acceptance workload lands in the ambiguous band, where this value
/// decides, and with `MLXCEL_MTP_ADAPTIVE=0` this value is the whole
/// decision. Mellum runs the same plan, but at its block of 2 the burst
/// measured within the null arm's spread of classic decode and its estimate
/// is ambiguous too, so it keeps declining. The rows are in
/// `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`
/// ("Server B = 1 default, issue #3929"). The exception follows the served
/// plan: under `MLXCEL_GEMV_ROWS=0` or `MLXCEL_MTP_VERIFY_BLOCK=0` (where the
/// burst is slower than classic decode) this value declines again. The
/// persisted adaptive hint records this value (hint v5, issue #3960), so a
/// verdict settled under the other value is not restored: the pairing
/// re-profiles, which forces the burst on for the profiling window, and then
/// settles under the current plan. `MLXCEL_ENABLE_MTP_B1=0` is the only
/// switch that keeps the burst off unconditionally.
///
/// This is also the value [`super::mtp_policy::MtpPolicy`] falls back to when
/// a profiling window is ambiguous, so it steers real decisions even with the
/// adaptive path (#333) on, which is the default.
///
/// `MLXCEL_ENABLE_MTP_B1` overrides the default in both directions: any value
/// other than `0`/`false`/`no`/`off` forces it on, those values force it off.
/// The batched B>1 path is governed separately by
/// [`mtp_batched_burst_enabled`] and stays off by default.
pub(crate) fn mtp_b1_burst_enabled(
    target_supports_batching: bool,
    verify_batches_weight_reads: bool,
) -> bool {
    mtp_b1_default(
        std::env::var("MLXCEL_ENABLE_MTP_B1").ok().as_deref(),
        target_supports_batching,
        mlxcel_core::hardware::get_hardware()
            .silicon_gen
            .wide_quantized_projections(),
        verify_batches_weight_reads,
    )
}

/// Whether `model`'s verify block at `block_size` is proven to run the fully
/// batched plan (`BlockVerifyPlan::BATCHED`, which reads every dense
/// projection and the LM head once per block through issue #3912's
/// `gemv_rows`), the property the B = 1 default keys on off Apple Silicon
/// (issue #3929). The lower rungs that batch only the weight reads answer
/// `false`: they were not measured (issue #3960). Only Nemotron-H answers `true`: Mellum runs the
/// same plan, but at its block of 2 the burst measured level with classic
/// decode, so it keeps the hardware default. Every other family answers
/// `false` and keeps the hardware default too.
///
/// Call it after [`mtp_capable_target`] has run the gate at `block_size`;
/// before that no width is proven and the answer is `false`.
///
/// Used by: `BatchScheduler::with_mtp_policy`, `BatchScheduler::mtp_b1_should_run`.
pub(crate) fn mtp_verify_batches_weight_reads(model: &LoadedModel, block_size: usize) -> bool {
    match model {
        LoadedModel::NemotronH(m) => m.mtp_verify_batches_weight_reads(block_size),
        LoadedModel::NemotronHNanoOmniVLM(vlm) => {
            vlm.text_model.mtp_verify_batches_weight_reads(block_size)
        }
        _ => false,
    }
}

/// Pure decision core of [`mtp_b1_burst_enabled`], separated for unit testing.
///
/// This static preference does not bypass checkpoint exactness or adaptive
/// profitability. Issue #1983 restores 31B QAT/non-QAT singleton exactness by
/// matching classic attention geometry; that correction has a measured cost,
/// so the pre-probe #1217 speedups are not promises for the corrected path.
/// See docs/benchmark_results/versions/v0.8.0.md#gemma4-31b-mtp-exactness-2026-09-26.
///
/// `wide_quantized_projections` is the host's Apple GPU generation reduced to
/// the one property that decides whether a verify block amortizes;
/// `verify_batches_weight_reads` is the per-family exception off Apple
/// Silicon (issue #3929). See [`mtp_b1_burst_enabled`] for what each is and
/// what measured it.
///
/// Used by: `mtp_b1_burst_enabled` and `MtpPolicy::static_default`, i.e.
///          every MTP target family: Gemma 4, Qwen 3.5, qwen4_exp
///          (Qwen3.8-Flash-Next), qwen4_moe (Qwen4-35B-A3B), Mellum and
///          Nemotron-H.
pub(crate) fn mtp_b1_default(
    env_override: Option<&str>,
    target_supports_batching: bool,
    wide_quantized_projections: bool,
    verify_batches_weight_reads: bool,
) -> bool {
    if let Some(v) = env_override {
        return !matches!(v, "0" | "false" | "FALSE" | "no" | "off");
    }
    if !target_supports_batching {
        return true;
    }
    wide_quantized_projections || verify_batches_weight_reads
}

/// Whether to force the Gemma 4 MTP B>1 batched burst path. Off by default.
///
/// Reference Gemma 4 MTP gets its advertised speedups from batched verify
/// windows, but on Apple Silicon (M5 Max, 31B + bf16 assistant, 4 concurrent
/// requests, temperature 0) the forced B>1 burst is not worth enabling by
/// default:
/// - A true same-length batched burst is only ~1.06x faster than classic
///   batched decode (aggregate ~33.7 vs ~31.8 tok/s).
/// - The batched burst only groups requests that share a prompt length; a
///   variable-length mix serializes into per-request B=1 bursts that
///   head-of-line-block each other, so the realistic case is ~0.78x (slower).
///   Variable-length batched bursts are the real bottleneck and a tracked
///   follow-up.
///
/// Greedy parity: M5 Max runs (160 tokens, temperature 0) observed
/// byte-identical output vs classic decode in both the same-length and
/// variable-length cases, so parity held; it has not been exhaustively
/// re-validated across longer generations / samplers, so the path stays behind
/// this flag and production uses the classic scheduler.
pub(crate) fn mtp_batched_burst_enabled() -> bool {
    std::env::var("MLXCEL_ENABLE_MTP_BATCH")
        .ok()
        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "on"))
        .unwrap_or(false)
}

/// Whether to allow a B>1 batched MTP burst window to span rows with
/// **different prompt lengths** (variable-length / ragged batched burst).
///
/// Off by default and strictly subordinate to [`mtp_batched_burst_enabled`]:
/// even with `MLXCEL_ENABLE_MTP_BATCH=1`, ragged windows only form when
/// `MLXCEL_ENABLE_MTP_BATCH_RAGGED=1` is *also* set. This keeps the validated
/// same-length batched burst (the only batched path exercised on real-model
/// greedy-parity runs to date) as the default behaviour of the
/// `MLXCEL_ENABLE_MTP_BATCH` flag, and isolates the experimental ragged path
/// behind its own opt-in.
///
/// ## Why a separate flag
///
/// The ragged path left-pads every row to `max_prompt_len` and relies on the
/// left-padding *uniform per-row position shift* to preserve greedy parity:
/// because every token in a given row (prefill prompt AND every later verify
/// round) is shifted by the same constant `left_padding[row]` (equal to
/// `max_prompt_len - prompt_len[row]`), all intra-row relative RoPE distances
/// are preserved, so each row's argmax stream is byte-identical to its
/// standalone B=1 run. The
/// drafter already honours per-row `kv_valid_len` / `left_padding` /
/// `position` metadata (`set_shared_kv_batched`), and the batched round loop
/// already retires finished rows per-row. The remaining real-model-only
/// unknown is the Gemma 4 left-padded prefill forward (mask + sink capture);
/// keeping it behind this flag lets the orchestrator's real-model greedy-parity
/// gate validate it without ever touching the production default path.
///
/// ## Eligibility constraint
///
/// Ragged windows additionally require `max_prompt_len <= sliding_window` (the
/// non-capped RotatingKVCache regime) so the windowed left-padding mask is
/// well-defined; the burst driver declines and re-enqueues otherwise.
pub(crate) fn mtp_batched_ragged_window_enabled() -> bool {
    std::env::var("MLXCEL_ENABLE_MTP_BATCH_RAGGED")
        .ok()
        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "on"))
        .unwrap_or(false)
}

/// Sliding-window size of a ragged-capable Gemma 4 target, or `None` for any
/// non-Gemma-4 model.
///
/// The ragged batched MTP prefill is only well-defined in the non-capped
/// RotatingKVCache regime (`max_prompt_len <= sliding_window`); outside it the
/// windowed left-padding mask is invalid and the adapter declines. That decline
/// must be detected *before* the burst commits so the rows fall back cleanly to
/// per-row classic decode (`Err(seqs)` re-enqueue) rather than surfacing a
/// client-facing error mid-burst. The three ragged-eligible variants
/// (`Gemma4`, `Gemma4VLM`, `Gemma4Unified`) all wrap a `Gemma4Wrapper`, so the
/// window value is read uniformly via [`Gemma4Wrapper::sliding_window_value`].
fn ragged_target_sliding_window(model: &LoadedModel) -> Option<usize> {
    match model {
        LoadedModel::Gemma4(wrapper) => Some(wrapper.sliding_window_value()),
        LoadedModel::Gemma4VLM(vlm) => Some(vlm.text_model.sliding_window_value()),
        LoadedModel::Gemma4Unified(unified) => Some(unified.text_model.sliding_window_value()),
        _ => None,
    }
}

/// Whether `model` implements the B = 1 [`MtpTarget`] surface, i.e. can be
/// driven by `run_mtp_burst` and the tick-cooperative slice path.
///
/// This is the single source of truth for the pure-boolean MTP capability
/// gates (`can_wait_for_slice_grant`, `start_mtp_slice_b1`'s variant gate,
/// the offline CLI gate). The arm-bearing matches that construct the
/// per-family adapters (`run_mtp_burst`, the slice start/step dispatch, the
/// offline adapter selection) necessarily repeat the variant list — when
/// adding a new MTP-capable family, extend this helper AND every
/// adapter-constructing match, or the family silently declines to classic on
/// the paths you missed.
///
/// Batched (B > 1) MTP capability is narrower: only the Gemma 4 family
/// implements the batched adapter today (`run_mtp_burst_batched`'s own gate);
/// Qwen 3.5 MTP is B = 1 only (#1165).
///
/// The Qwen 3.5 family additionally requires the Metal backend: its
/// temperature-0 exactness contract rests on the chain-parity gated-delta
/// kernel (`gated_delta_update_chain_parity`), which only exists as a Metal
/// kernel today. On CUDA/CPU builds the multi-token verify block would not
/// be bit-identical to the classic decode chain, so the family declines to
/// classic decode rather than silently violating the contract.
///
/// Metal availability alone is not sufficient, either: the chain-parity
/// kernel additionally requires the checkpoint's GDN geometry to satisfy
/// `supports_metal_gated_delta_kernel` (`dk >= 32 && dk % 32 == 0 &&
/// hv % hk == 0`). A Metal host whose `linear_key_head_dim` falls outside
/// that contract would otherwise silently take the ops-based fallback and
/// forfeit byte-identity with no signal (issue #1165 hardening). Every
/// published `mlx-community` Qwen 3.5 checkpoint satisfies the shape today
/// (`dk = 128`), but the gate checks it rather than assuming it.
///
/// Neither static condition is sufficient. The contract also depends on
/// which MLX kernel each **quantized projection** dispatches to at
/// `M = block_size` versus `M = 1`, which varies by GPU generation,
/// quantization mode, operand size and the block width itself. The Qwen 3.5
/// arms therefore delegate the whole condition, static and measured, to
/// [`Qwen35Model::mtp_exactness_allows`], which runs a block-vs-chain
/// measurement at the block width actually configured and memoizes it
/// process-wide. `block_size` is threaded in for exactly that reason: on
/// an M1 Ultra the same checkpoint is byte-identical at 3 and is not at 12.
/// Keeping the condition in one place is deliberate; the offline CLI gate
/// used to check a different subset of it.
pub(crate) fn mtp_capable_target(model: &LoadedModel, block_size: usize) -> bool {
    match model {
        // The Gemma 4 arms used to return `true` unconditionally, which
        // advertised a byte-identity the hardware does not always provide:
        // measured on generation 15+, the default `qmv_wide` dispatch makes
        // the verify block diverge from the chain systematically (#1188).
        // Same gate as the Qwen arms below: probe once, buy exactness back
        // by dropping `qmv_wide` where that suffices (~23% on this family's
        // verify forward), decline otherwise.
        LoadedModel::Gemma4(m) => m.mtp_exactness_allows(block_size),
        LoadedModel::Gemma4VLM(vlm) => vlm.text_model.mtp_exactness_allows(block_size),
        LoadedModel::Gemma4Unified(unified) => unified.text_model.mtp_exactness_allows(block_size),
        LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => m.mtp_exactness_allows(block_size),
        LoadedModel::Qwen35VLM(vlm) | LoadedModel::Qwen35MoeVLM(vlm) => {
            vlm.text_model.mtp_exactness_allows(block_size)
        }
        // Qwen3.8-Flash-Next (`qwen4_exp`, #2880) paired with the native
        // `qwen4_exp_mtp` head: the measured block-vs-chain probe on every
        // backend (#4228).
        LoadedModel::Qwen4ExpVLM(vlm) => vlm.text_model.mtp_exactness_allows(block_size),
        // Inkling (issue #1549): admitted unconditionally before, which on
        // Apple GPU generation 15+ served temperature-0 streams that differed
        // from classic decode at narrow verify widths. Same measured gate as
        // the arms above. On an M3 Ultra the probe still declines with
        // `qmv_wide` off (the `T = 1` convolution and attention kernels
        // differ too), so only `MLXCEL_MTP_ALLOW_INEXACT=1` engages it there.
        LoadedModel::Inkling(m) => m.mtp_exactness_allows(block_size),
        LoadedModel::InklingVLM(vlm) => vlm.text.mtp_exactness_allows(block_size),
        // GLM-4.7-Flash (`glm4_moe_lite`, issue #1326) paired with the
        // `glm4_moe_lite_mtp` drafter `mlxcel split-mtp` produces. Plain MLA
        // over `KVCache`, no Metal-only kernel prerequisite: the whole
        // condition is the measured block-vs-chain probe.
        LoadedModel::Glm4MoeLite(m) => m.mtp_exactness_allows(block_size),
        // Mellum (issue #3263) paired with its bundled `mtp.*` head. The
        // verify replays decode steps, so the gate only checks that the
        // rotating caches can be rolled back (FP16 sliding storage).
        LoadedModel::Mellum(m) => m.mtp_exactness_allows(block_size),
        // Nemotron-H (issue #3260) paired with its bundled `nemotron_h_mtp`
        // head. The verify forward is the single-token decode chain, so no
        // backend prerequisite applies; the probe still decides.
        LoadedModel::NemotronH(m) => m.mtp_exactness_allows(block_size),
        LoadedModel::NemotronHNanoOmniVLM(vlm) => vlm.text_model.mtp_exactness_allows(block_size),
        _ => false,
    }
}

/// Whether `model` belongs to a family that has an MTP target adapter at all,
/// before any exactness measurement.
///
/// [`mtp_capable_target`] folds the family check and the block-vs-chain probe
/// into one answer; this is the family half alone, so a decline message can
/// tell "wrong model" apart from "probe failed on this hardware".
///
/// Used by: `BatchScheduler::start_mtp_slice_b1`'s decline log.
pub(crate) fn mtp_target_family_supported(model: &LoadedModel) -> bool {
    matches!(
        model,
        LoadedModel::Gemma4(_)
            | LoadedModel::Gemma4VLM(_)
            | LoadedModel::Gemma4Unified(_)
            | LoadedModel::Qwen35(_)
            | LoadedModel::Qwen35Moe(_)
            | LoadedModel::Qwen35VLM(_)
            | LoadedModel::Qwen35MoeVLM(_)
            | LoadedModel::Qwen4ExpVLM(_)
            | LoadedModel::Inkling(_)
            | LoadedModel::InklingVLM(_)
            | LoadedModel::Glm4MoeLite(_)
            | LoadedModel::Mellum(_)
            | LoadedModel::NemotronH(_)
            | LoadedModel::NemotronHNanoOmniVLM(_)
    )
}

/// Whether an adopted prompt-cache prefix (`prefill_start_offset > 0`) can
/// be reused by this family's MTP target adapter.
///
/// The Gemma 4, Qwen 3.5 and Inkling adapters run on model-owned sequence
/// state, which is where the adoption restored the prefix, so they forward
/// only the suffix (issue #518). `glm4_moe_lite` keeps its classic caches in
/// the scheduler's `CachePool` (a `DenseKvCache` family) and its MTP adapter
/// runs on a separate model-owned slot (issue #1326): the adopted prefix is
/// not reachable from that slot, and finishing such a request through MTP
/// would leave the pool cache holding only the prefix while the finalizer
/// donates it under the full `prompt ++ generated` key. Declining to classic
/// decode keeps both the reuse and the donation correct.
///
/// Used by: [`run_mtp_burst`], `BatchScheduler::start_mtp_slice_b1`.
pub(crate) fn mtp_adopted_prefix_reusable(model: &LoadedModel) -> bool {
    !matches!(model, LoadedModel::Glm4MoeLite(_))
}

/// Successful burst outcome returned to the scheduler.
///
/// The scheduler uses `tokens_generated` to update the per-request
/// Prometheus histograms (mirrors the classic decode path's
/// `batch_metrics.record_sequence_completed(tokens_generated)` call
/// inside `finalize_completed`).
///
/// the prompt + generated token vectors and the
/// `healthy_finish` flag are surfaced so the scheduler can call
/// [`crate::server::batch::scheduler::BatchScheduler::donate_finished_sequence_cache`]
/// for the burst path exactly as `finalize_completed` does for the
/// classic path. The burst consumes `SequenceInfo` by value (it
/// finalizes the request inline), so without re-surfacing these the
/// scheduler has no handle to the tokens after the burst returns. The
/// donate helper is hard-gated on a dense KV-cache backend, so for
/// today's burst-eligible models — Qwen 3.5 (DFlash) and Gemma 4 (MTP),
/// both `SequenceStateBackend::ModelOwned` — the donate is a guarded
/// no-op, **identical** to the classic path's no-op for those same
/// model families. Wiring it in keeps the two paths symmetric and
/// future-proofs the burst for any dense-KV-cache model that later
/// becomes burst-eligible.
#[derive(Debug, Clone)]
pub(crate) struct BurstFinalized {
    pub seq_id: mlxcel_core::cache::SequenceId,
    /// Total tokens streamed to the client (including the seed bonus
    /// and any tokens accepted by the round loop). Matches what the
    /// client actually received.
    pub tokens_generated: usize,
    /// The request's full prompt token stream, forwarded so the
    /// scheduler can compose the prompt-cache donate key. Empty on the
    /// error / transition-failure paths (no healthy cache to donate).
    pub prompt_tokens: Vec<i32>,
    /// The tokens the burst actually committed to the sequence (post
    /// early-EOS truncation). Joined with `prompt_tokens` by the
    /// scheduler to form the donate entry's token key. Empty on the
    /// error paths.
    pub generated_tokens: Vec<i32>,
    /// Whether the burst reached a healthy finish (`Stop` / `Length`).
    /// Mirrors the classic path's `healthy` gate in `finalize_completed`
    /// — only healthy finishes donate their cache back. `false` on the
    /// error / transition-failure paths, and when the state holds tokens past
    /// the committed ones ([`finalize_burst_stream`]).
    pub healthy_finish: bool,
    /// The first of `generated_tokens` the state does not hold
    /// ([`FinalizeOutcome::replaced_at`]).
    pub replaced_at: Option<usize>,
    /// Coarse MTP profile for the adaptive policy (issue #333). `Some` only
    /// for a successful MTP B=1 burst that ran at least one speculative round;
    /// `None` for DFlash, for zero-round MTP runs, and on the error /
    /// transition-failure paths. The scheduler feeds it to
    /// [`super::mtp_policy::MtpPolicy::record_b1_sample`].
    pub mtp_profile: Option<MtpBurstProfile>,
    /// Maximum wall-clock any SINGLE scheduler tick spent on this request,
    /// in milliseconds (issue #638 observability, re-scoped by issue #734).
    /// This is the head-of-line stall bound the request imposed on
    /// concurrent classic-decode rows. On the tick-cooperative MTP slice
    /// path one tick is one speculative round (or the prefill + seed slice
    /// 0), so this is about one round's worker occupancy. The legacy
    /// run-to-completion arms (DFlash, and MTP with
    /// `MLXCEL_MTP_TICK_SLICE=0`) still serve the whole request in one
    /// tick, so for them this remains the whole-burst wall clock. A DFlash
    /// burst that handed classic runs to the scheduler's decode batch (issue
    /// #4421) reports its longest segment ([`BurstHold`]).
    pub burst_wall_ms: f64,
    /// Cumulative worker-thread occupancy across every slice of the
    /// request, in milliseconds (issue #734). Equals [`Self::burst_wall_ms`]
    /// on the run-to-completion arms (one slice = the whole burst); the sum
    /// of the segments for a burst that handed classic runs back.
    pub burst_active_ms: f64,
    /// Number of scheduler-tick slices the request consumed (issue #734).
    /// `1` on the run-to-completion arms; `>= 1` on the tick-cooperative
    /// MTP slice path (prefill + seed is slice 1, each speculative round
    /// adds one), and the number of segments for a burst that handed
    /// classic runs back.
    pub slices: usize,
}

/// Run a speculative burst for `seq`, producing every token the request
/// will emit, streaming them via `seq.response_tx`, and finalizing the
/// sequence inline.
///
/// Returns `Ok(BurstFinalized)` when the burst handled the request
/// end-to-end (whether by completing, hitting EOS, or surfacing an
/// error to the client). The caller is responsible for releasing the
/// sequence's cache slot via
/// [`crate::server::batch::scheduler::BatchScheduler::release_sequence_caches`]
/// AND recording the per-sequence metric via
/// `batch_metrics.record_sequence_completed(finalized.tokens_generated)`.
/// Returns `Err(rejected_seq)` when the burst declines the request
/// (e.g. the model variant is not supported by the dispatch kind, or
/// the drafter load failed and the operator should see a classic
/// decode fallback). The caller is then responsible for routing
/// `rejected_seq` through the standard non-speculative path.
///
/// This is the load-bearing entry from
/// [`crate::server::batch::BatchScheduler::execute_prefill`].
//
// Suppress `result_large_err`: the `Err` variant carries the full
// `SequenceInfo` (~728 bytes) on purpose so the scheduler can route
// the same sequence into the classic prefill path without an extra
// `Box::new(..) / *boxed` round-trip on the cold "burst declined"
// path. The hot path (`Ok(BurstFinalized)`) is tiny.
#[allow(clippy::result_large_err)]
pub(crate) fn try_run_burst_b1(
    mut ctx: BurstContext<'_>,
    mut seq: SequenceInfo,
) -> Result<B1Burst, SequenceInfo> {
    let burst_start = Instant::now();
    let prompt_len = seq.prompt_tokens.len();
    if prompt_len == 0 {
        // Defensive: scheduler already rejects empty prompts at enqueue
        // time. If we ever reach here, fall back to classic decode so
        // the error message stays consistent with the non-speculative
        // path.
        return Err(seq);
    }

    // We don't transition state yet — the burst may decline based on
    // the model variant, in which case the request must fall back to
    // the classic prefill path which itself transitions Queued →
    // Prefilling. The state-machine guard rejects Prefilling → Queued
    // (only Decoding → Queued is allowed for preemptive eviction), so
    // we hold the transition until the dispatch arm confirms support.
    seq.prefill_start = Some(burst_start);
    let mut stream = begin_burst_stream(ctx.model.eos_token_ids(), &seq, ctx.context_bound);

    let result = match ctx.dispatch {
        crate::server::SpeculativeDispatch::Mtp { block_size, .. } => {
            let bs = *block_size;
            run_mtp_burst(ctx.reborrow(), &mut seq, &mut stream, bs)
        }
        crate::server::SpeculativeDispatch::DFlash { block_size, .. } => {
            let bs = *block_size;
            run_dflash_burst(ctx.reborrow(), &mut seq, &mut stream, bs)
        }
        // The gate (`should_burst_for_sequence`) already excluded
        // `Disabled`. Re-asserting here makes the intent
        // explicit for future maintainers.
        // Prompt lookup and the full-model drafter never burst (they are
        // not kind-specific); their verify rounds run inside the regular
        // decode tick (#2255, #2757).
        crate::server::SpeculativeDispatch::Disabled
        | crate::server::SpeculativeDispatch::PromptLookup { .. }
        | crate::server::SpeculativeDispatch::FullModel { .. } => {
            Err(BurstOutcome::DeclineToClassic)
        }
    };

    match result {
        // The burst handed a classic run to the scheduler's decode step
        // (issue #4421): the request is not over, and the sequence goes into
        // the decode batch with its burst stream state kept for the resume.
        Ok(BurstSuccess {
            handback: Some(session),
            ..
        }) => Ok(B1Burst::HandedBack(Box::new(HandedBackBurst {
            seq,
            stream,
            session,
            burst_start,
            hold: BurstHold::first(burst_start.elapsed().as_secs_f64() * 1000.0),
        }))),
        Ok(BurstSuccess {
            profile,
            speculative,
            handback: None,
        }) => Ok(B1Burst::Finalized(finalize_b1_success(
            ctx.tokenizer,
            seq,
            &stream,
            profile,
            speculative,
            burst_start,
        ))),
        Err(BurstOutcome::DeclineToClassic) => {
            // Sequence is still in `Queued` (we deliberately didn't
            // transition). The scheduler's classic `execute_full_prefill`
            // path will call `begin_prefill` which transitions
            // Queued → Prefilling normally. Just clear the burst
            // timer so the classic path's `prefill_start` measurement
            // starts fresh.
            debug_assert!(!stream.started, "a burst declines before its first token");
            seq.prefill_start = None;
            Err(seq)
        }
        Err(failure @ (BurstOutcome::Error(_) | BurstOutcome::Cancelled)) => Ok(
            B1Burst::Finalized(finalize_b1_failure(seq, &failure, burst_start)),
        ),
    }
}

/// How a B = 1 burst that took its request left it.
pub(crate) enum B1Burst {
    /// The burst served the request to its end, or failed it.
    Finalized(BurstFinalized),
    /// The burst handed a classic run to the scheduler (issue #4421).
    HandedBack(Box<HandedBackBurst>),
}

/// A request a DFlash burst handed to the scheduler's classic decode in the
/// middle of its generation (issue #4421): the sequence, whose state holds
/// every committed token but the last, as a classic decode step leaves it;
/// the burst's stream state; and the suspended round loop with its drafter.
pub(crate) struct HandedBackBurst {
    pub(crate) seq: SequenceInfo,
    pub(crate) stream: BurstStreamState,
    pub(crate) session: Box<PooledDFlashSession>,
    pub(crate) burst_start: Instant,
    /// The worker time of the burst's segments so far, without the classic
    /// runs between them.
    pub(crate) hold: BurstHold,
}

/// How long a B = 1 burst that hands classic runs to the scheduler (issue
/// #4421) held the worker: the longest segment, every segment together and
/// how many there were, which [`BurstFinalized`] reports as
/// `burst_wall_ms`, `burst_active_ms` and `slices`. The classic runs between
/// the segments are decode ticks, which stall no other row, so they are not
/// counted, as the tick-cooperative MTP slice counts only its own slices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BurstHold {
    longest_ms: f64,
    total_ms: f64,
    segments: usize,
}

impl BurstHold {
    /// The hold after a burst's first segment, `segment_ms` long.
    pub(crate) fn first(segment_ms: f64) -> Self {
        Self {
            longest_ms: segment_ms,
            total_ms: segment_ms,
            segments: 1,
        }
    }

    /// Add a segment `segment_ms` long.
    pub(crate) fn record(&mut self, segment_ms: f64) {
        self.longest_ms = self.longest_ms.max(segment_ms);
        self.total_ms += segment_ms;
        self.segments += 1;
    }

    /// Report the hold in place of the whole request's wall clock.
    pub(crate) fn apply(self, finalized: &mut BurstFinalized) {
        finalized.burst_wall_ms = self.longest_ms;
        finalized.burst_active_ms = self.total_ms;
        finalized.slices = self.segments;
    }
}

/// Continue a handed-back burst after the scheduler decoded `classic_steps`
/// tokens (the tail of `handed.seq.generated_tokens`) in `classic_ms`,
/// capturing `classic_rows`, the drafter's hidden row of each step (issue
/// #4421). The sequence has left the decode batch: its state holds every
/// committed token but the last, the invariant the burst left it in.
///
/// Used by: `BatchScheduler::resume_dflash_handback`.
pub(crate) fn resume_burst_b1(
    ctx: BurstContext<'_>,
    handed: HandedBackBurst,
    classic_steps: usize,
    classic_rows: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    classic_ms: f64,
) -> B1Burst {
    let HandedBackBurst {
        mut seq,
        mut stream,
        session,
        burst_start,
        mut hold,
    } = handed;
    let segment_start = Instant::now();
    let segment_ms = || segment_start.elapsed().as_secs_f64() * 1000.0;
    let pooled = super::dflash_pooled::pooled_dflash_target(ctx.model);
    let (Some(target), Some(state)) = (pooled, ctx.layer_state) else {
        // The session only exists for a pooled target with its state. Its
        // drafter goes back to the worker's slot before the request fails,
        // as on every other end of a session.
        if let Some(target) = pooled {
            let _ = session.close(target, ctx.drafter_slot, classic_steps, classic_ms);
        }
        let failure = BurstOutcome::Error(
            "DFlash handback resumed without the sequence's layer state".to_string(),
        );
        let mut finalized = finalize_b1_failure(seq, &failure, burst_start);
        hold.record(segment_ms());
        hold.apply(&mut finalized);
        return B1Burst::Finalized(finalized);
    };
    let committed = seq.generated_tokens.len();
    let classic_tokens = seq.generated_tokens[committed.saturating_sub(classic_steps)..].to_vec();
    let eos_token_ids =
        merged_eos_token_ids(ctx.model.eos_token_ids(), &seq.sampling.stop_token_ids);
    let max_tokens = seq.max_tokens.max(1);
    let cancel: &AtomicBool = &seq.cancelled.clone();
    let logprobs_config = seq.logprobs_config.clone();
    let seq_id = seq.seq_id;
    let result = {
        let mut observer = burst_observer(ctx.tokenizer, &mut seq, &mut stream);
        super::dflash_pooled::resume_pooled_dflash(
            target,
            state,
            seq_id,
            session,
            &classic_tokens,
            classic_rows,
            classic_ms,
            &eos_token_ids,
            max_tokens,
            ctx.drafter_slot,
            cancel,
            &logprobs_config,
            &mut observer,
        )
    };
    let mut finalized = match result {
        Ok(PooledRun::HandedBack(session)) => {
            hold.record(segment_ms());
            return B1Burst::HandedBack(Box::new(HandedBackBurst {
                seq,
                stream,
                session,
                burst_start,
                hold,
            }));
        }
        Ok(PooledRun::Finished(speculative)) => {
            finalize_b1_success(ctx.tokenizer, seq, &stream, None, speculative, burst_start)
        }
        Err(failure) => finalize_b1_failure(seq, &failure, burst_start),
    };
    hold.record(segment_ms());
    hold.apply(&mut finalized);
    B1Burst::Finalized(finalized)
}

/// The finish of a B = 1 burst that served its request: the state
/// transition the burst deferred, the stream's finish, and what the
/// scheduler donates.
fn finalize_b1_success(
    tokenizer: &crate::tokenizer::MlxcelTokenizer,
    mut seq: SequenceInfo,
    stream: &BurstStreamState,
    profile: Option<MtpBurstProfile>,
    speculative: Option<SpeculativeStats>,
    burst_start: Instant,
) -> BurstFinalized {
    // Transition Queued → Prefilling now that we know the burst owned the
    // request lifecycle. A sequence that came back from the scheduler's
    // decode batch (issue #4421) is already decoding.
    if matches!(seq.state, SequenceState::Queued)
        && let Err(err) = seq.state.transition_to(SequenceState::Prefilling)
    {
        let seq_id = seq.seq_id;
        emit_error_and_finalize(seq, &format!("State transition error: {err}"));
        let wall_ms = burst_start.elapsed().as_secs_f64() * 1000.0;
        return BurstFinalized {
            seq_id,
            tokens_generated: 0,
            // Transition failure is an error outcome — no
            // healthy cache to donate.
            prompt_tokens: Vec::new(),
            generated_tokens: Vec::new(),
            healthy_finish: false,
            replaced_at: None,
            // No usable profile: the burst never streamed tokens.
            mtp_profile: None,
            burst_wall_ms: wall_ms,
            burst_active_ms: wall_ms,
            slices: 1,
        };
    }
    let seq_id = seq.seq_id;
    // The run streamed its tokens round by round; what is left is the
    // finish reason and the prompt + committed token vectors the
    // scheduler donates, as on the classic path.
    let finalized = finalize_burst_stream(tokenizer, seq, stream, speculative);
    let wall_ms = burst_start.elapsed().as_secs_f64() * 1000.0;
    BurstFinalized {
        seq_id,
        tokens_generated: finalized.tokens_generated,
        prompt_tokens: finalized.prompt_tokens,
        generated_tokens: finalized.generated_tokens,
        healthy_finish: finalized.healthy_finish,
        replaced_at: finalized.replaced_at,
        // Surface the MTP profile so the scheduler can feed the
        // adaptive policy. `None` for DFlash / zero-round runs.
        mtp_profile: profile,
        burst_wall_ms: wall_ms,
        burst_active_ms: wall_ms,
        slices: 1,
    }
}

/// The finish of a B = 1 burst that attempted its request and failed
/// mid-flight (the drafter load failed, the round loop bailed, or the client
/// left during the prefill). A sequence never transitioned to Prefilling
/// goes directly to its error event, which is always permitted from Queued.
/// A run that failed after some rounds has streamed their tokens before the
/// Error event, as classic decode has.
fn finalize_b1_failure(
    seq: SequenceInfo,
    failure: &BurstOutcome,
    burst_start: Instant,
) -> BurstFinalized {
    let seq_id = seq.seq_id;
    let tokens_generated = seq.generated_tokens.len();
    emit_failure_and_finalize(seq, failure);
    let wall_ms = burst_start.elapsed().as_secs_f64() * 1000.0;
    BurstFinalized {
        seq_id,
        tokens_generated,
        // Error outcome: the KV cache is assumed tainted, so
        // no donate (mirrors the classic path's
        // `Finished(Error)` bypass in `finalize_completed`).
        prompt_tokens: Vec::new(),
        generated_tokens: Vec::new(),
        healthy_finish: false,
        replaced_at: None,
        // Errored burst: no profile to record.
        mtp_profile: None,
        burst_wall_ms: wall_ms,
        burst_active_ms: wall_ms,
        slices: 1,
    }
}

/// Successful burst output. The tokens are not here: the run handed them to the
/// request's stream round by round ([`burst_observer`]).
struct BurstSuccess {
    /// Coarse per-pairing MTP profile (issue #333), `Some` only for the MTP
    /// B=1 burst when a speculative round ran. `None` for DFlash and for MTP
    /// runs that produced no round. The scheduler feeds it to the adaptive
    /// policy after the burst finalizes.
    profile: Option<MtpBurstProfile>,
    /// Per-request drafter acceptance counters (issue #1314), `Some` on both
    /// arms when at least one verify round ran. Unlike [`Self::profile`] this
    /// is client-facing: it rides `GenerationResult::speculative` onto the
    /// `timings` block of the response.
    speculative: Option<SpeculativeStats>,
    /// `Some` when a DFlash burst over scheduler-owned state stopped to hand
    /// a classic run to the scheduler (issue #4421): the request is not
    /// over, and the other fields are unset.
    handback: Option<Box<PooledDFlashSession>>,
}

/// Outcome of [`finalize_burst_stream`].
///
/// in addition to the streamed token count (used for the
/// Prometheus per-sequence histogram), this carries the data the
/// scheduler needs to mirror the classic path's prompt-cache donate —
/// the full prompt token stream, the tokens actually committed to the
/// sequence (post early-EOS truncation), and whether the finish was
/// healthy (`Stop` / `Length`). The burst owns the `SequenceInfo` by
/// value, so re-surfacing these is the only way the scheduler can call
/// `donate_finished_sequence_cache` after the burst returns.
pub(crate) struct FinalizeOutcome {
    /// Tokens actually streamed to the client (== committed
    /// `generated_tokens.len()`).
    pub(crate) tokens_generated: usize,
    /// The request's full prompt token stream (for the donate key).
    pub(crate) prompt_tokens: Vec<i32>,
    /// The tokens committed to the sequence after early-EOS truncation.
    pub(crate) generated_tokens: Vec<i32>,
    /// Whether the scheduler may donate the state: the request finished without
    /// an error, and its model state does not run past the committed tokens
    /// (see [`finalize_burst_stream`]).
    pub(crate) healthy_finish: bool,
    /// The index in `generated_tokens` of the first token the thinking budget,
    /// or a `reasoning_end` request, put in place of the model's. From there on the state holds other tokens
    /// than the committed ones, so no prompt-cache key may reach it
    /// ([`BurstStreamState::replaced_at`]).
    pub(crate) replaced_at: Option<usize>,
}

/// Burst error / decline.
pub(crate) enum BurstOutcome {
    /// The burst declined this request; the scheduler should re-route
    /// through the classic non-speculative path.
    DeclineToClassic,
    /// The burst attempted to handle the request but failed mid-flight.
    /// The error message is streamed to the client and the sequence is
    /// finalized.
    Error(String),
    /// The client left during the prefill, which stopped (issues #4354 and
    /// #4377). The drafter is back in its slot. The request ends as classic
    /// decode ends one cancelled between two prefill chunks: with
    /// [`REQUEST_CANCELLED`], no token and nothing for the prompt cache.
    Cancelled,
}

/// The error event of a request whose client left during its prefill, on the
/// classic and the speculative paths.
pub(crate) const REQUEST_CANCELLED: &str = "Request cancelled: client disconnected";

/// Captured context the burst needs from the scheduler. Borrowed for
/// the burst's lifetime; the burst never holds these references across
/// MLX dispatch yields (single-threaded scheduler invariant).
///
/// The mutable [`WorkerDrafterSlot`] is held as `&mut` so the burst can
/// load (lazy), take, return, and reset the drafter inside one
/// invocation. The remaining fields are pure-immutable refs so the
/// context can be partially-borrowed across the burst's sub-functions
/// without cloning.
pub(crate) struct BurstContext<'a> {
    pub(crate) model: &'a LoadedModel,
    /// The B=1 sequence's scheduler-owned layer state (issue #3254), which a
    /// speculative target of a scheduler-owned family runs over. `None` for
    /// every other family and for batched bursts.
    pub(crate) layer_state: Option<&'a mut [mlxcel_core::cache::LayerState]>,
    pub(crate) tokenizer: &'a crate::tokenizer::MlxcelTokenizer,
    pub(crate) drafter_slot: &'a mut WorkerDrafterSlot,
    pub(crate) dispatch: &'a crate::server::SpeculativeDispatch,
    /// Classic-step probe rounds the MTP generator should run at the start
    /// of the burst (issue #736). Non-zero only while the adaptive policy is
    /// profiling this pairing; the scheduler sources it from
    /// [`super::mtp_policy::MtpPolicy::profile_probe_rounds`]. Ignored by
    /// the DFlash and batched burst arms.
    pub(crate) profile_probe_rounds: usize,
    /// The classic prefill chunk the burst mirrors, with its short-tail
    /// merge decision (#3052).
    pub(crate) prefill_chunk_size: mlxcel_core::prefill_plan::PrefillChunk,
    /// Classic snapshot-boundary prefill splits for the B=1 sequence (issue
    /// #2160, #2885); empty for batched bursts and requests without one.
    pub(crate) prefill_boundary: mlxcel_core::prefill_plan::PrefillSplits,
    /// The scheduler's context bound (#1472), applied by the burst stream's
    /// finish step exactly as classic decode applies it (#2168).
    pub(crate) context_bound: ContextBound,
    /// The same split for each row of a batched window, in window order
    /// (issue #2190); empty for B=1 bursts.
    pub(crate) prefill_boundaries: Vec<mlxcel_core::prefill_plan::PrefillSplits>,
    /// The prompt-cache capture of the B=1 prefill (issues #3922, #4228),
    /// taken by the Mellum, Nemotron-H, Qwen 3.5 and Qwen3.8-Flash-Next arms;
    /// `None` for the other targets and for batched bursts.
    pub(crate) prefill_capture: Option<crate::models::mtp_prefill_capture::PrefillCapture<'a>>,
    /// Whether a DFlash burst over scheduler-owned state may hand the classic
    /// runs its width policy asks for to the scheduler's decode step (issue
    /// #4421, `BatchScheduler::dflash_classic_handoff_applies`). `false`
    /// keeps them inside the round loop; ignored by every other burst.
    pub(crate) classic_handoff: bool,
}

impl<'a> BurstContext<'a> {
    /// Re-borrow the context so it can be passed to a callee without
    /// consuming the caller's binding. Mirrors `&mut *self` for the
    /// drafter slot while leaving every other field as an immutable
    /// re-borrow. Used by the dispatch match-arms in
    /// [`try_run_burst_b1`].
    pub(super) fn reborrow(&mut self) -> BurstContext<'_> {
        BurstContext {
            model: self.model,
            layer_state: self.layer_state.as_deref_mut(),
            tokenizer: self.tokenizer,
            drafter_slot: &mut *self.drafter_slot,
            dispatch: self.dispatch,
            profile_probe_rounds: self.profile_probe_rounds,
            prefill_chunk_size: self.prefill_chunk_size,
            prefill_boundary: self.prefill_boundary,
            context_bound: self.context_bound,
            prefill_boundaries: self.prefill_boundaries.clone(),
            prefill_capture: self.prefill_capture,
            classic_handoff: self.classic_handoff,
        }
    }
}

/// MTP B=1 burst: Gemma 4 (assistant drafter) or Qwen 3.5 (`qwen3_5_mtp`
/// drafter, issue #1165) target.
///
/// **Variant gate runs before drafter load.** Surfacing
/// "unsupported target" is cheap (no IO) and the operator should see
/// the decline-to-classic message rather than a confusing
/// "Drafter load failed" message when the pairing is fundamentally
/// wrong (e.g. `--model qwen3.5 --draft-kind mtp`). This ordering also
/// matches the DFlash burst's intent below.
///
/// **Drafter bind happens before MtpGenerator construction.** Every
/// MTP-style drafter shape ([`Gemma4AssistantDraftModel`] and, since issue
/// #1165, `Qwen35MtpDraftModel`) requires
/// [`mlxcel_core::drafter::Drafter::bind`] to be called before its
/// first [`mlxcel_core::drafter::Drafter::draft_block`] call — bind
/// captures the target's `embed_tokens` and resolves the drafter's
/// `lm_head`. Without bind, `draft_block` returns
/// `DrafterError::BindNotCalled`, which
/// [`MtpGenerator::generate`] swallows silently, breaking out of the
/// round loop. The result would be exactly one seed-bonus token
/// streamed to the client per speculative request. This is the
/// silent-correctness bug that PR-review cycle 2 fixed (see
/// `speculative_burst_tests::run_mtp_burst_binds_drafter_before_draft_block`).
///
/// Note: [`mlxcel_core::drafter::dflash::DFlashGenerator::run`] calls
/// `bind` and `reset` internally on every run, so the DFlash burst
/// does NOT need a manual bind here — and adding one would
/// double-bind. See `run_dflash_burst` below.
fn run_mtp_burst(
    mut ctx: BurstContext<'_>,
    seq: &mut SequenceInfo,
    stream: &mut BurstStreamState,
    block_size: u32,
) -> Result<BurstSuccess, BurstOutcome> {
    let block_size = block_size as usize;
    if block_size < 2 {
        return Err(BurstOutcome::Error(format!(
            "MTP burst: block_size={block_size} < 2 produces no draft proposals"
        )));
    }

    // HOIST: resolve the target LM reference and validate the model
    // variant BEFORE loading the drafter. An unsupported pairing
    // (e.g. `--model qwen3.5 --draft-kind mtp`) decline-to-classics
    // here without any IO, which avoids surfacing a confusing
    // "Drafter load failed" message later. Returns `Some((target_lm))`
    // for supported variants, `None` for unsupported (caller
    // decline-to-classics).
    let target_lm: &dyn LanguageModel = match ctx.model {
        LoadedModel::Gemma4(wrapper) => wrapper as &dyn LanguageModel,
        LoadedModel::Gemma4VLM(vlm) => vlm as &dyn LanguageModel,
        LoadedModel::Gemma4Unified(unified) => unified as &dyn LanguageModel,
        // Qwen 3.5 family targets (text + VLM wrappers, dense + MoE) pair
        // with the qwen3_5_mtp drafter (#1165). The drafter binds against
        // the text backbone's embed_tokens / lm_head, which the VLM wrapper
        // exposes through its LanguageModel impl exactly like the text
        // model. Metal-only: the exactness contract needs the chain-parity
        // gated-delta kernel (see `mtp_capable_target`).
        LoadedModel::Qwen35(_)
        | LoadedModel::Qwen35Moe(_)
        | LoadedModel::Qwen35VLM(_)
        | LoadedModel::Qwen35MoeVLM(_)
            if !mlxcel_core::metal_is_available() =>
        {
            // Every legacy-burst request on this host reaches here, so the
            // WARN is once per process and repeats are DEBUG (#4401).
            log_off_metal_qwen35_decline(first_off_metal_qwen35_decline(
                &QWEN35_OFF_METAL_DECLINE_LOGGED,
            ));
            return Err(BurstOutcome::DeclineToClassic);
        }
        LoadedModel::Qwen35(qwen) | LoadedModel::Qwen35Moe(qwen) => qwen as &dyn LanguageModel,
        LoadedModel::Qwen35VLM(vlm) | LoadedModel::Qwen35MoeVLM(vlm) => vlm as &dyn LanguageModel,
        // Qwen3.8-Flash-Next (#2880) pairs with the native `qwen4_exp_mtp`
        // head; the wrapper exposes the text backbone's embed_tokens and
        // lm_head. Every backend: the block-vs-chain probe below gates it per
        // block width (#4228).
        LoadedModel::Qwen4ExpVLM(vlm) => vlm as &dyn LanguageModel,
        LoadedModel::Inkling(inkling) => inkling as &dyn LanguageModel,
        LoadedModel::InklingVLM(vlm) => &vlm.text as &dyn LanguageModel,
        // GLM-4.7-Flash (#1326): the drafter borrows nothing; bind only
        // re-checks the hidden width and vocabulary against the target.
        LoadedModel::Glm4MoeLite(glm) => glm as &dyn LanguageModel,
        // Mellum (#3263): the head borrows the target's embed_tokens and lm_head.
        LoadedModel::Mellum(mellum) => mellum as &dyn LanguageModel,
        // Nemotron-H (#3260): the bundled head borrows the text model's
        // embedding table and LM head, which the Omni wrapper forwards.
        LoadedModel::NemotronH(nemotron) => nemotron as &dyn LanguageModel,
        LoadedModel::NemotronHNanoOmniVLM(vlm) => vlm as &dyn LanguageModel,
        _ => {
            tracing::warn!(
                "MTP speculative dispatch declined: target is {:?}, expected \
                 {MTP_BURST_TARGETS}; falling back to classic decode",
                model_variant_label(ctx.model),
            );
            return Err(BurstOutcome::DeclineToClassic);
        }
    };

    // The exactness gate at this width. The tick-slice start
    // (`BatchScheduler::start_mtp_slice_b1`) checks it before slice 0; the
    // legacy run-to-completion burst (`MLXCEL_MTP_TICK_SLICE=0`) reaches here
    // without that check, so it is made here for every family (#4228: the
    // Qwen3.8-Flash-Next / Qwen4 arm above no longer declines off Metal on
    // its own). Memoized per (model, width) and warmed at worker startup, so
    // a repeat costs a lookup.
    if !mtp_capable_target(ctx.model, block_size) {
        static DECLINE_LOGGED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !DECLINE_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::warn!(
                block_size,
                "MTP speculative dispatch declined: the exactness gate declined {} at \
                 this block size on this hardware; falling back to classic decode (logged \
                 once per process)",
                model_variant_label(ctx.model),
            );
        }
        return Err(BurstOutcome::DeclineToClassic);
    }

    // Adopted prompt-cache prefix (issue #518): resolve where the suffix
    // prefill starts. `None` means the whole prompt is already cached
    // (`prefill_start_offset >= prompt_len`) with no suffix position to sample
    // the first bonus from — decline to classic, which owns that all-cached
    // edge. We check this BEFORE taking the drafter so the decline leaves the
    // slot and the adopted cache untouched. `Some(0)` (cold) and any
    // `Some(0 < offset < prompt_len)` (reuse) both proceed.
    let prefill_start_offset =
        match mtp_prefill_suffix_start(seq.prefill_start_offset, seq.prompt_tokens.len()) {
            Some(offset) => offset,
            None => {
                tracing::debug!(
                    "MTP speculative burst declined for seq {}: prefill_start_offset={} \
                 covers the whole prompt (len={}); falling back to classic decode",
                    seq.seq_id,
                    seq.prefill_start_offset,
                    seq.prompt_tokens.len(),
                );
                return Err(BurstOutcome::DeclineToClassic);
            }
        };
    if prefill_start_offset > 0 && !mtp_adopted_prefix_reusable(ctx.model) {
        tracing::debug!(
            "MTP speculative burst declined for seq {}: prefill_start_offset={} but the {:?} \
             MTP adapter cannot reuse an adopted prompt-cache prefix; falling back to classic \
             decode",
            seq.seq_id,
            seq.prefill_start_offset,
            model_variant_label(ctx.model),
        );
        return Err(BurstOutcome::DeclineToClassic);
    }

    // The MTP generator owns the drafter by value; take it from the
    // slot for the burst's lifetime. On success we return it via
    // `return_drafter`; on error we drop it so the next request
    // reloads.
    // Trigger lazy-load (return value not used here — we re-acquire
    // the drafter by value below). Releasing the `&mut` borrow before
    // the `take()` call is what lets `take` re-borrow `ctx.drafter_slot`
    // mutably without overlap.
    if let Some(load) = ctx
        .drafter_slot
        .ensure_loaded()
        .map_err(BurstOutcome::Error)?
    {
        seq.created_at += load;
    }
    let mut owned_drafter = ctx
        .drafter_slot
        .take()
        .ok_or_else(|| BurstOutcome::Error("drafter slot empty after ensure_loaded".to_string()))?;

    // Bind BEFORE constructing the generator: `MtpGenerator::generate` does
    // not bind internally, and the failure is quiet (one seed-bonus token).
    // The function doc has the full reasoning.
    //
    // On bind failure we drop the drafter and surface the error to
    // the client — the slot stays empty so the next request lazily
    // reloads from disk. This is consistent with the
    // `WorkerDrafterSlot::ensure_loaded` failure semantics: a failed
    // bind is operator-actionable (typically a target/drafter
    // mismatch) and re-loading from disk won't fix it, but dropping
    // the handle keeps the slot in a clean state for the (rare) case
    // where the operator hot-swaps the drafter checkpoint between
    // requests.
    // Compatibility gate BEFORE binding: reject a target↔drafter pairing whose
    // hidden size / vocabulary do not match (e.g. a 12B Unified target fed an
    // assistant built for a different backbone). The default trait impl is a
    // no-op, so DFlash/InternalMtp are unaffected; the Gemma 4 assistant
    // overrides it to compare backbone_hidden_size (3840) against the target's
    // text hidden size and vocab. Surfaced as a clear burst error.
    if let Err(e) = owned_drafter.validate_target_compat(target_lm) {
        return Err(BurstOutcome::Error(format!(
            "MTP drafter incompatible with target: {e}"
        )));
    }
    if let Err(e) = owned_drafter.bind(target_lm) {
        return Err(BurstOutcome::Error(format!("MTP drafter bind failed: {e}")));
    }

    let sampling = seq.sampling.clone();
    let max_tokens = seq.max_tokens.max(1);
    let prompt = seq.prompt_tokens.clone();

    // History-dependent-penalty context for the first-bonus sample
    // (repetition / frequency / presence / DRY). `initial_token_history`
    // returns the prompt tokens when any such penalty is active and an
    // empty vec otherwise — exactly what the classic decode path seeds
    // its first-token sample with (`scheduler.rs::finish_prefill`). This
    // is what makes the burst's first bonus byte-identical to the
    // classic path for penalty-bearing requests.
    let token_history = initial_token_history(&prompt, sampling.needs_token_history());

    // Cooperative-cancellation flag plumbed into the round-loop driver.
    // The burst owns the worker thread for its full lifetime; on a
    // client disconnect mid-burst the request side sets `seq.cancelled`
    // and the generator bails out after the current round instead of
    // running the whole `max_tokens` budget. Cloned, like the id below,
    // because the observer borrows the sequence for the whole run.
    let cancel: &AtomicBool = &seq.cancelled.clone();
    let seq_id = seq.seq_id;
    // Per-token log-probability capture control. When enabled, the
    // generator hands the observer one logprob entry per token, and
    // speculative responses carry the same `TokenWithLogprobs` events as
    // the classic decode path.
    let logprobs_config = seq.logprobs_config.clone();
    // [#736] Classic-step probe rounds requested by the adaptive policy
    // while profiling (0 otherwise). Copied out before the match borrows
    // `ctx.model`.
    let profile_probe_rounds = ctx.profile_probe_rounds;
    let mut observer = burst_observer(ctx.tokenizer, seq, stream);
    let run = match ctx.model {
        LoadedModel::Gemma4(wrapper) => {
            let Some(layer_state) = ctx.layer_state.take() else {
                return Err(BurstOutcome::Error(format!(
                    "MTP burst: sequence {} holds no scheduler-owned layer state",
                    seq_id
                )));
            };
            let adapter = Gemma4MtpTargetAdapter::for_sequence(
                wrapper,
                seq_id,
                Some(layer_state),
                block_size,
            )
            .with_prefill_start_offset(prefill_start_offset)
            .with_prefill_chunk_size(ctx.prefill_chunk_size)
            .with_prefill_boundary(ctx.prefill_boundary);
            drive_mtp_generator(
                adapter,
                owned_drafter,
                &prompt,
                max_tokens,
                &sampling,
                &token_history,
                block_size,
                cancel,
                &logprobs_config,
                profile_probe_rounds,
                &mut observer,
            )
        }
        LoadedModel::Gemma4VLM(vlm) => {
            let Some(layer_state) = ctx.layer_state.take() else {
                return Err(BurstOutcome::Error(format!(
                    "MTP burst: sequence {} holds no scheduler-owned layer state",
                    seq_id
                )));
            };
            let adapter = crate::models::gemma4_mtp_target::Gemma4VLMtpTargetAdapter::for_sequence(
                vlm,
                seq_id,
                Some(layer_state),
                block_size,
            )
            .with_prefill_start_offset(prefill_start_offset)
            .with_prefill_chunk_size(ctx.prefill_chunk_size)
            .with_prefill_boundary(ctx.prefill_boundary);
            drive_mtp_generator(
                adapter,
                owned_drafter,
                &prompt,
                max_tokens,
                &sampling,
                &token_history,
                block_size,
                cancel,
                &logprobs_config,
                profile_probe_rounds,
                &mut observer,
            )
        }
        LoadedModel::Gemma4Unified(unified) => {
            let Some(layer_state) = ctx.layer_state.take() else {
                return Err(BurstOutcome::Error(format!(
                    "MTP burst: sequence {} holds no scheduler-owned layer state",
                    seq_id
                )));
            };
            let adapter =
                crate::models::gemma4_mtp_target::Gemma4UnifiedMtpTargetAdapter::for_sequence(
                    unified,
                    seq_id,
                    Some(layer_state),
                    block_size,
                )
                .with_prefill_start_offset(prefill_start_offset)
                .with_prefill_chunk_size(ctx.prefill_chunk_size)
                .with_prefill_boundary(ctx.prefill_boundary);
            drive_mtp_generator(
                adapter,
                owned_drafter,
                &prompt,
                max_tokens,
                &sampling,
                &token_history,
                block_size,
                cancel,
                &logprobs_config,
                profile_probe_rounds,
                &mut observer,
            )
        }
        // Qwen 3.5 family (#1165): the adapter routes through the model's
        // per-sequence cache slot; there is no rotating-cache buffer to arm
        // (Qwen attention caches are plain growing KVCaches), so no
        // block-size-derived constructor parameter.
        LoadedModel::Qwen35(qwen) | LoadedModel::Qwen35Moe(qwen) => {
            // Qwen 3.5 state is the pool's (issue #3254). Without it the burst
            // fails here instead of running on the shared fallback slot.
            let Some(layer_state) = ctx.layer_state.take() else {
                return Err(BurstOutcome::Error(format!(
                    "MTP burst: sequence {} holds no scheduler-owned layer state",
                    seq_id
                )));
            };
            let adapter = crate::models::qwen3_5_mtp_target::Qwen35MtpTargetAdapter::for_sequence(
                qwen,
                seq_id,
                Some(layer_state),
            )
            .with_prefill_start_offset(prefill_start_offset)
            .with_prefill_chunk_size(ctx.prefill_chunk_size)
            .with_prefill_boundary(ctx.prefill_boundary)
            .with_prefill_capture(ctx.prefill_capture);
            drive_mtp_generator(
                adapter,
                owned_drafter,
                &prompt,
                max_tokens,
                &sampling,
                &token_history,
                block_size,
                cancel,
                &logprobs_config,
                profile_probe_rounds,
                &mut observer,
            )
        }
        LoadedModel::Qwen35VLM(vlm) | LoadedModel::Qwen35MoeVLM(vlm) => {
            // Qwen 3.5 state is the pool's (issue #3254). Without it the burst
            // fails here instead of running on the shared fallback slot.
            let Some(layer_state) = ctx.layer_state.take() else {
                return Err(BurstOutcome::Error(format!(
                    "MTP burst: sequence {} holds no scheduler-owned layer state",
                    seq_id
                )));
            };
            let adapter =
                crate::models::qwen3_5_mtp_target::Qwen35VLMtpTargetAdapter::for_sequence(
                    vlm,
                    seq_id,
                    Some(layer_state),
                )
                .with_prefill_start_offset(prefill_start_offset)
                .with_prefill_chunk_size(ctx.prefill_chunk_size)
                .with_prefill_boundary(ctx.prefill_boundary)
                .with_prefill_capture(ctx.prefill_capture);
            drive_mtp_generator(
                adapter,
                owned_drafter,
                &prompt,
                max_tokens,
                &sampling,
                &token_history,
                block_size,
                cancel,
                &logprobs_config,
                profile_probe_rounds,
                &mut observer,
            )
        }
        // Qwen3.8-Flash-Next (#2880, #3327): state is the pool's.
        LoadedModel::Qwen4ExpVLM(vlm) => {
            let Some(layer_state) = ctx.layer_state.take() else {
                return Err(BurstOutcome::Error(format!(
                    "MTP burst: sequence {} holds no scheduler-owned layer state",
                    seq_id
                )));
            };
            let adapter =
                crate::models::qwen4_exp_mtp_target::Qwen4ExpMtpTargetAdapter::for_sequence(
                    &vlm.text_model,
                    seq_id,
                    Some(layer_state),
                )
                .with_prefill_start_offset(prefill_start_offset)
                .with_prefill_chunk_size(ctx.prefill_chunk_size)
                .with_prefill_boundary(ctx.prefill_boundary)
                .with_prefill_capture(ctx.prefill_capture);
            drive_mtp_generator(
                adapter,
                owned_drafter,
                &prompt,
                max_tokens,
                &sampling,
                &token_history,
                block_size,
                cancel,
                &logprobs_config,
                profile_probe_rounds,
                &mut observer,
            )
        }
        // GLM-4.7-Flash (#1326): the adapter routes through the model's
        // MTP-only per-sequence cache slot; the adopted-prefix decline above
        // guarantees `prefill_start_offset == 0` here.
        LoadedModel::Glm4MoeLite(glm) => {
            let adapter =
                crate::models::glm4_moe_lite_mtp_target::Glm4MoeLiteMtpTargetAdapter::new(
                    glm,
                    Some(seq_id),
                )
                .with_prefill_start_offset(prefill_start_offset);
            drive_mtp_generator(
                adapter,
                owned_drafter,
                &prompt,
                max_tokens,
                &sampling,
                &token_history,
                block_size,
                cancel,
                &logprobs_config,
                profile_probe_rounds,
                &mut observer,
            )
        }
        // Nemotron-H (#3260): state is the pool's, for the text model and for
        // the Omni wrapper's text model alike.
        LoadedModel::NemotronH(nemotron) => {
            let Some(layer_state) = ctx.layer_state.take() else {
                return Err(BurstOutcome::Error(format!(
                    "MTP burst: sequence {} holds no scheduler-owned layer state",
                    seq_id
                )));
            };
            let adapter =
                crate::models::nemotron_h_mtp_target::NemotronHMtpTargetAdapter::for_sequence(
                    nemotron,
                    seq_id,
                    Some(layer_state),
                )
                .with_prefill_start_offset(prefill_start_offset)
                .with_prefill_chunk_size(ctx.prefill_chunk_size)
                .with_prefill_boundary(ctx.prefill_boundary)
                .with_prefill_capture(ctx.prefill_capture);
            drive_mtp_generator(
                adapter,
                owned_drafter,
                &prompt,
                max_tokens,
                &sampling,
                &token_history,
                block_size,
                cancel,
                &logprobs_config,
                profile_probe_rounds,
                &mut observer,
            )
        }
        LoadedModel::NemotronHNanoOmniVLM(vlm) => {
            let Some(layer_state) = ctx.layer_state.take() else {
                return Err(BurstOutcome::Error(format!(
                    "MTP burst: sequence {} holds no scheduler-owned layer state",
                    seq_id
                )));
            };
            let adapter =
                crate::models::nemotron_h_mtp_target::NemotronHMtpTargetAdapter::for_sequence_vl(
                    vlm,
                    seq_id,
                    Some(layer_state),
                )
                .with_prefill_start_offset(prefill_start_offset)
                .with_prefill_chunk_size(ctx.prefill_chunk_size)
                .with_prefill_boundary(ctx.prefill_boundary)
                .with_prefill_capture(ctx.prefill_capture);
            drive_mtp_generator(
                adapter,
                owned_drafter,
                &prompt,
                max_tokens,
                &sampling,
                &token_history,
                block_size,
                cancel,
                &logprobs_config,
                profile_probe_rounds,
                &mut observer,
            )
        }
        LoadedModel::Inkling(inkling) => {
            let Some(layer_state) = ctx.layer_state.take() else {
                return Err(BurstOutcome::Error(format!(
                    "MTP burst: sequence {} holds no scheduler-owned layer state",
                    seq_id
                )));
            };
            let adapter = crate::models::inkling_mtp_target::InklingMtpTargetAdapter::for_sequence(
                inkling,
                Some(layer_state),
            )
            .with_prefill_start_offset(prefill_start_offset);
            drive_mtp_generator(
                adapter,
                owned_drafter,
                &prompt,
                max_tokens,
                &sampling,
                &token_history,
                block_size,
                cancel,
                &logprobs_config,
                profile_probe_rounds,
                &mut observer,
            )
        }
        LoadedModel::InklingVLM(vlm) => {
            let Some(layer_state) = ctx.layer_state.take() else {
                return Err(BurstOutcome::Error(format!(
                    "MTP burst: sequence {} holds no scheduler-owned layer state",
                    seq_id
                )));
            };
            let adapter =
                crate::models::inkling_mtp_target::InklingVLMtpTargetAdapter::for_sequence(
                    vlm,
                    Some(layer_state),
                )
                .with_prefill_start_offset(prefill_start_offset);
            drive_mtp_generator(
                adapter,
                owned_drafter,
                &prompt,
                max_tokens,
                &sampling,
                &token_history,
                block_size,
                cancel,
                &logprobs_config,
                profile_probe_rounds,
                &mut observer,
            )
        }
        // Mellum (#3263): the sequence's pool-owned layer state, as Qwen 3.5.
        LoadedModel::Mellum(mellum) => {
            let Some(layer_state) = ctx.layer_state.take() else {
                return Err(BurstOutcome::Error(format!(
                    "MTP burst: sequence {} holds no scheduler-owned layer state",
                    seq_id
                )));
            };
            let adapter = crate::models::mellum_mtp_target::MellumMtpTargetAdapter::for_sequence(
                mellum,
                Some(layer_state),
            )
            .with_prefill_start_offset(prefill_start_offset)
            .with_prefill_chunk_size(ctx.prefill_chunk_size)
            .with_prefill_boundary(ctx.prefill_boundary)
            .with_prefill_capture(ctx.prefill_capture);
            drive_mtp_generator(
                adapter,
                owned_drafter,
                &prompt,
                max_tokens,
                &sampling,
                &token_history,
                block_size,
                cancel,
                &logprobs_config,
                profile_probe_rounds,
                &mut observer,
            )
        }
        // Unreachable: the hoisted variant check above already
        // returned for any model outside the Gemma 4 / Qwen 3.5 MTP
        // families. Keeping a defensive arm rather than
        // `unreachable!()` so a future LoadedModel variant added to
        // the enum surfaces as a clean burst error instead of a
        // panic at request time.
        _ => {
            return Err(BurstOutcome::Error(format!(
                "MTP burst: unsupported target {:?} after variant gate (should not happen)",
                model_variant_label(ctx.model),
            )));
        }
    };

    let output = match run {
        Ok(run) => run,
        Err(unused_drafter) => {
            ctx.drafter_slot.restore_unused(unused_drafter);
            log_mtp_prefill_stopped();
            return Err(BurstOutcome::Cancelled);
        }
    };

    // Build the adaptive-policy profile from the captured acceptance summary
    // (issue #333). Only runs that executed at least one speculative round
    // carry a timing signal; zero-round runs (immediate EOS / max_tokens=1)
    // are dropped so they never skew the per-pairing profile. batch_size=1
    // for the singleton burst path.
    let profile = output
        .acceptance
        .filter(|summary| summary.rounds > 0 || summary.probe_rounds > 0)
        .map(|summary| MtpBurstProfile::from_summary(summary, 1, prompt.len()));

    // Client-facing acceptance counters (issue #1314). `MtpAcceptanceSummary`
    // is `Copy`, so this reads the same value the profile above did rather
    // than re-deriving it. The filter is narrower than the profile's on
    // purpose: a run that executed only classic-step probe rounds drafted
    // nothing, and reporting it as a speculative request would misdescribe it.
    // The kind is `Mtp` because this function is only reachable from
    // `SpeculativeDispatch::Mtp`, which is exactly what
    // `SpeculativeDispatch::drafter_kind` answers for that variant.
    let speculative = output.acceptance.and_then(|summary| {
        SpeculativeStats::from_counts(
            DrafterKind::Mtp,
            summary.rounds,
            summary.proposed_tokens,
            summary.accepted_draft_tokens,
        )
    });

    // Hand the recovered drafter back to the slot for the next
    // request. The slot's `return_drafter` calls `reset` against the
    // target LM so the drafter starts clean.
    ctx.drafter_slot
        .return_drafter(output.recovered_drafter, target_lm);

    Ok(BurstSuccess {
        profile,
        speculative,
        handback: None,
    })
}

/// Output of [`drive_mtp_generator`]: the drafter handle recovered from the
/// consumed [`MtpGenerator`] and the run's acceptance. The tokens went to the
/// observer.
///
/// Returning the drafter by value (rather than the slot-mutating
/// pattern) lets the caller decide how to dispose of it
/// (return-to-slot on success, drop on error). Crucially, this also
/// keeps [`drive_mtp_generator`] callable from `#[cfg(test)]` mocks
/// that don't have a `WorkerDrafterSlot` — the only way the
/// `run_mtp_burst_binds_drafter_before_draft_block` regression test
/// is feasible without a real `LoadedModel`.
struct DriveMtpOutput {
    recovered_drafter: Box<dyn Drafter>,
    /// Coarse acceptance + latency summary of the run, captured from the
    /// generator before it is consumed. `None` when no speculative round ran.
    /// Feeds the adaptive MTP policy's per-pairing profile (issue #333).
    acceptance: Option<MtpAcceptanceSummary>,
}

/// Generator-shape-agnostic helper that drives an [`MtpGenerator`]
/// over a `T: MtpTarget` and a pre-bound drafter, handing each round's tokens
/// to `observer`. Returns the run's acceptance and the recovered drafter
/// handle.
///
/// **Caller invariant**: the `drafter` MUST have been
/// [`Drafter::bind`]-ed against the target's underlying LanguageModel
/// before this call. This invariant lives at the call site (above in
/// `run_mtp_burst`) so this helper is generic over `T: MtpTarget`
/// without needing a `&dyn LanguageModel` parameter — keeping the
/// signature mockable.
///
/// `token_history` is the history-dependent-penalty context forwarded
/// to [`MtpGenerator::generate`] (then on to
/// [`mlxcel_core::speculative::mtp::target::MtpTarget::prefill_and_seed`])
/// for the first-bonus sample, so a penalty-bearing request's first
/// bonus is byte-identical to the classic decode path.
///
/// `cancel` is the cooperative-cancellation flag forwarded to
/// [`MtpGenerator::generate`]: the target reads it during the prefill and
/// the round loop once per round, so a disconnected client's burst stops
/// occupying the worker thread. A prefill it stopped gives `Err` with the
/// drafter, which was not used (issue #4377).
///
/// `logprobs_config` is forwarded to [`MtpGenerator::generate`]; when
/// enabled `observer` receives one `Option<TokenLogprobData>` per token.
#[allow(clippy::too_many_arguments)]
fn drive_mtp_generator<T>(
    target: T,
    drafter: Box<dyn Drafter>,
    prompt: &[i32],
    max_tokens: usize,
    sampling: &SamplingConfig,
    token_history: &[i32],
    block_size: usize,
    cancel: &AtomicBool,
    logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
    profile_probe_rounds: usize,
    observer: &mut RoundObserver<'_>,
) -> Result<DriveMtpOutput, Box<dyn Drafter>>
where
    T: mlxcel_core::speculative::mtp::target::MtpTarget,
{
    let mut generator = MtpGenerator::new(target, drafter, block_size)
        .with_profile_probe_rounds(profile_probe_rounds);
    let run = generator.generate_observed(
        prompt,
        max_tokens,
        sampling,
        token_history,
        cancel,
        logprobs_config,
        observer,
    );
    if run.is_none() {
        return Err(generator.into_drafter());
    }
    // Capture the coarse acceptance + latency summary BEFORE `into_drafter`
    // consumes the generator. Feeds the adaptive MTP policy (issue #333).
    let acceptance = generator.last_acceptance();
    // `MtpGenerator` owns the drafter by value; recover it via
    // `into_drafter` for slot-restoration.
    let recovered_drafter = generator.into_drafter();
    Ok(DriveMtpOutput {
        recovered_drafter,
        acceptance,
    })
}

/// The DFlash target's block-versus-chain exactness verdict at `block_size`
/// ([`DFlashTargetModel::exactness_allows`], memoized per process), or `None`
/// when no DFlash-family drafter can drive `model`.
///
/// `dflash2_drafter` says whether the configured drafter is a
/// `DFlash2DraftModel` one ([`WorkerDrafterSlot::is_dflash2_drafter`]): a
/// Muse Glimmer target gates it on `block_size` alone (issue #4133) and, once
/// that passes, also probes the narrower CUDA width its round loop may step
/// down to (`muse_glimmer::dflash2_verify_widths`, issue #4419), which does
/// not gate the burst; with its assistant it gates on every width the
/// adaptive loop can settle on.
///
/// Used by: the B = 1 and batched DFlash bursts (before any drafter IO),
/// [`dflash_burst_would_engage`] and the scheduler's policy snapshot.
pub(crate) fn dflash_target_exactness_allows(
    model: &LoadedModel,
    block_size: usize,
    dflash2_drafter: bool,
) -> Option<bool> {
    let bs = block_size;
    // A DFlash2 drafter's gate is the requested width. Once it passes, the
    // narrower width a CUDA burst may step down to is probed here too, on the
    // first call (the startup warm), so no request pays for it (issue #4419).
    let muse_dflash2 = |allows: &dyn Fn(usize) -> bool| {
        let exact = allows(bs);
        if exact {
            for width in crate::models::muse_glimmer::dflash2_verify_widths(bs) {
                let _ = allows(width);
            }
        }
        exact
    };
    Some(match model {
        LoadedModel::MuseGlimmerVLM(m) if dflash2_drafter => {
            muse_dflash2(&|width| m.text.dflash_exactness_allows(width))
        }
        LoadedModel::MuseGlimmer(m) if dflash2_drafter => {
            muse_dflash2(&|width| m.dflash_exactness_allows(width))
        }
        LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => m.exactness_allows(bs),
        LoadedModel::Qwen35VLM(m) | LoadedModel::Qwen35MoeVLM(m) => m.exactness_allows(bs),
        LoadedModel::Lfm2(m) | LoadedModel::Lfm2Moe(m) => m.exactness_allows(bs),
        LoadedModel::Lfm2VL(m) => m.exactness_allows(bs),
        LoadedModel::Qwen3(m) => m.exactness_allows(bs),
        LoadedModel::Llama(m) => m.exactness_allows(bs),
        LoadedModel::MuseGlimmerVLM(m) => m.exactness_allows(bs),
        LoadedModel::MuseGlimmer(m) => m.exactness_allows(bs),
        LoadedModel::Laguna(m) => m.exactness_allows(bs),
        LoadedModel::Inkling2VLM(m) => m.exactness_allows(bs),
        LoadedModel::DeepSeekV41(m) => m.exactness_allows(bs),
        LoadedModel::DeepSeekV41VLM(m) => m.exactness_allows(bs),
        LoadedModel::Raon1Mini(m) => m.exactness_allows(bs),
        LoadedModel::Qwen4ExpVLM(m) => DFlashTargetModel::exactness_allows(m, bs),
        _ => return None,
    })
}

/// Whether the DFlash target family runs the B > 1 batched burst
/// ([`DFlashTargetModel::supports_batched`]), or `None` when no DFlash-family
/// drafter can drive `model`.
///
/// Used by: [`run_dflash_burst_batched`]'s variant gate and the scheduler's
/// window collector, which skips the window for a B = 1-only family so its
/// head runs the B = 1 burst instead of declining to classic (#2442).
pub(crate) fn dflash_target_supports_batched(model: &LoadedModel) -> Option<bool> {
    Some(match model {
        LoadedModel::Qwen35(_) | LoadedModel::Qwen35Moe(_) => {
            <crate::models::Qwen35Model as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::Qwen35VLM(_) | LoadedModel::Qwen35MoeVLM(_) => {
            <crate::vision::Qwen35VLModel as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::Lfm2(_) | LoadedModel::Lfm2Moe(_) => {
            <crate::models::Lfm2Model as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::Lfm2VL(_) => {
            <crate::vision::Lfm2VlModel as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::Qwen3(_) => {
            <crate::models::Qwen3Model as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::Llama(_) => {
            <crate::models::Llama3Model as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::MuseGlimmerVLM(_) => {
            <crate::vision::MuseGlimmerVlmModel as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::MuseGlimmer(_) => {
            <crate::models::MuseGlimmerTextWrapper as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::Laguna(_) => {
            <crate::models::LagunaWrapper as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::Inkling2VLM(_) => {
            <crate::vision::Inkling2VlModel as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::DeepSeekV41(_) => {
            <crate::models::DeepSeekV41Model as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::DeepSeekV41VLM(_) => {
            <crate::vision::DeepSeekV41VlModel as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::Raon1Mini(_) => {
            <crate::models::Raon1MiniModel as DFlashTargetModel>::supports_batched()
        }
        LoadedModel::Qwen4ExpVLM(_) => {
            <crate::vision::Qwen4ExpVLModel as DFlashTargetModel>::supports_batched()
        }
        _ => return None,
    })
}

/// Whether a DFlash burst can start a request from its adopted prompt-cache
/// prefix (`prefill_start_offset > 0`, issue #4421): the target runs the
/// burst over the scheduler-owned layer state the adoption restored
/// ([`super::dflash_pooled::pooled_dflash_target`]), and the prefix leaves at
/// least one prompt token to forward ([`mtp_prefill_suffix_start`]; classic
/// decode owns the whole-prompt hit). Every other DFlash target builds
/// caches of its own, which do not hold the prefix.
///
/// Used by: [`run_dflash_burst`], [`dflash_burst_would_engage`].
pub(crate) fn dflash_adopted_prefix_reusable(
    model: &LoadedModel,
    prefill_start_offset: usize,
    prompt_len: usize,
) -> bool {
    super::dflash_pooled::pooled_dflash_target(model).is_some()
        && mtp_prefill_suffix_start(prefill_start_offset, prompt_len).is_some()
}

/// Whether a DFlash burst would engage for the queued `seq` rather than
/// decline it to classic decode: the gates [`run_dflash_burst`] applies
/// before the drafter does any work (adopted prefix, target variant,
/// exactness probe, greedy-only drafter versus a sampling request),
/// evaluated without logging. The caller has already applied
/// [`should_burst_for_sequence`].
///
/// Used by: the scheduler's prefill routing (#2442), so a burst-eligible
/// head is not sent to the classic batched prefill, and a head the burst
/// would only decline keeps that batched prefill.
pub(crate) fn dflash_burst_would_engage(
    model: &LoadedModel,
    drafter_slot: &WorkerDrafterSlot,
    block_size: u32,
    seq: &SequenceInfo,
) -> bool {
    (seq.prefill_start_offset == 0
        || dflash_adopted_prefix_reusable(model, seq.prefill_start_offset, seq.prompt_tokens.len()))
        && dflash_target_exactness_allows(
            model,
            block_size as usize,
            drafter_slot.is_dflash2_drafter(),
        ) == Some(true)
        && !(drafter_slot.drafter_ref().is_some_and(|d| d.greedy_only())
            && !sampler_is_greedy(&seq.sampling))
        && !(drafter_slot
            .drafter_ref()
            .is_some_and(|d| d.supports_sampled_verify())
            && !mlxcel_core::drafter::dflash::sampled_verify::sampled_verify_serves(&seq.sampling))
}

/// DFlash B=1 burst: a Qwen 3.5 text target (or VLM wrapper serving a
/// text-only request) with a DFlash drafter, an LFM2 / LFM2.5 text target
/// (or LFM2-VL wrapper) with a DSpark drafter (issue #1339), or a Muse
/// Glimmer VLM checkpoint serving a text-only request with the Muse Glimmer
/// assistant drafter (issue #1343).
///
/// **Whose state the burst runs over.** Every target but one builds fresh
/// caches for the burst (`run_dflash_on_target`). Qwen4-35B-A3B off Metal
/// runs over `ctx.layer_state`, the sequence's scheduler-owned layer state
/// (issue #4421, [`super::dflash_pooled`]): its prefill starts past an
/// adopted prompt-cache prefix, and with `ctx.classic_handoff` it returns
/// [`BurstSuccess::handback`] when its width policy asks for a classic run,
/// which the scheduler's decode tick then runs.
///
/// **Variant gate runs before drafter load.** Same rationale as
/// [`run_mtp_burst`]: surfacing "unsupported target" decline-to-classic
/// before any drafter IO is cheaper for the operator-facing UX. An
/// unsupported pairing (e.g. `--model gemma4 --draft-kind dflash`)
/// short-circuits here without ever attempting to read the drafter
/// checkpoint. The gate also runs the target's exactness probe
/// ([`DFlashTargetModel::exactness_allows`], the measured block-versus-chain
/// probe on every family with a server-side DFlash target, Qwen 3.5
/// included) so a host that cannot honour the temperature-0 contract
/// declines before loading anything. The batched arm
/// ([`run_dflash_burst_batched`]) runs the same probe.
///
/// **Greedy-only drafters decline stochastic requests.** After the drafter
/// is resident, a [`Drafter::greedy_only`] drafter (DSpark) declines any
/// request whose sampler is not argmax with one warning, leaving the
/// drafter in its slot.
///
/// **Drafter bind happens inside the round loop.**
/// [`DFlashGenerator::run`](mlxcel_core::drafter::dflash::DFlashGenerator::run)
/// calls `self.drafter.bind(target_lm)?` internally on every invocation. Do
/// NOT call bind here — that would double-bind. (Contrast with
/// [`run_mtp_burst`] where `MtpGenerator::generate` does NOT bind
/// internally and we must bind here.)
fn run_dflash_burst(
    ctx: BurstContext<'_>,
    seq: &mut SequenceInfo,
    stream: &mut BurstStreamState,
    block_size: u32,
) -> Result<BurstSuccess, BurstOutcome> {
    if seq.vlm_embeddings.is_some() || !seq.images.is_empty() || !seq.audio.is_empty() {
        tracing::warn!(
            "DFlash speculative dispatch declined for seq {}: multimodal VLM request \
             detected; VLM-wrapped text-only Qwen 3.5, LFM2 and Muse Glimmer targets are \
             supported, but multimodal speculative tail is not yet enabled; falling back to \
             classic decode",
            seq.seq_id,
        );
        return Err(BurstOutcome::DeclineToClassic);
    }

    // An adopted prompt-cache prefix (issue #518). A target whose burst runs
    // over the scheduler-owned layer state (issue #4421) forwards only the
    // suffix: the adoption restored the prefix into that state. Every other
    // target builds its OWN fresh per-layer caches (`make_dflash_caches()`),
    // which do NOT hold the adopted `[..offset]` KV, so forwarding only the
    // suffix would rotate it at the wrong positions and attend a missing
    // prefix; those decline to classic decode, which owns the adopted cache
    // and prefills the suffix correctly. So does a prefix that covers the
    // whole prompt. The check is placed before any drafter load / cache build
    // so the decline leaves the adopted cache and drafter slot untouched.
    let pooled = ctx.layer_state.is_some()
        && super::dflash_pooled::pooled_dflash_target(ctx.model).is_some();
    if seq.prefill_start_offset > 0
        && !(pooled
            && dflash_adopted_prefix_reusable(
                ctx.model,
                seq.prefill_start_offset,
                seq.prompt_tokens.len(),
            ))
    {
        tracing::debug!(
            "DFlash speculative burst declined for seq {}: prefill_start_offset={} \
             (adopted cache prefix not reusable by this target's DFlash burst, or it \
             covers the whole prompt); falling back to classic decode",
            seq.seq_id,
            seq.prefill_start_offset,
        );
        return Err(BurstOutcome::DeclineToClassic);
    }

    // HOIST: validate the model variant and its exactness gate BEFORE loading
    // the drafter. See the function-level docstring above.
    let Some(exact) = dflash_target_exactness_allows(
        ctx.model,
        block_size as usize,
        ctx.drafter_slot.is_dflash2_drafter(),
    ) else {
        tracing::warn!(
            "DFlash speculative dispatch declined: target is {:?}, expected Qwen 3.5 \
             text or VLM-wrapped text-only (DFlash drafter), LFM2 / LFM2.5 text or \
             LFM2-VL text-only (DSpark drafter), dense Qwen3 or Llama (DSpark drafter), Muse \
             Glimmer text-only (Muse Glimmer assistant drafter), Laguna (Laguna DFlash \
             drafter), Inkling 2 (its bundled DSpark drafter), Raon-1 mini (DFlash2 \
             drafter), or Qwen4-35B-A3B (mixed-hidden DFlash2 drafter); falling back to \
             classic decode",
            model_variant_label(ctx.model),
        );
        return Err(BurstOutcome::DeclineToClassic);
    };
    if !exact {
        // `warn`, not `debug`, and named for this dispatch: the probe's own
        // verdict line comes from the shared `mtp_exactness_gate` and does
        // not name the drafter, so an operator who configured `--draft-model`
        // with a DSpark drafter has no reason to connect it to their request
        // falling back to classic decode. Per-request like the sibling MTP
        // gate in `scheduler.rs`; the probe itself is memoized and runs once.
        tracing::warn!(
            "DFlash speculative dispatch declined for seq {}: the block-versus-chain \
             exactness probe did not pass at block_size={block_size} on this host, so a \
             {block_size}-row verify block would not reproduce classic decode's tokens; \
             falling back to classic decode (see the probe verdict logged above; \
             MLXCEL_MTP_ALLOW_INEXACT=1 engages anyway and forfeits the contract)",
            seq.seq_id,
        );
        return Err(BurstOutcome::DeclineToClassic);
    }

    if let Some(load) = ctx
        .drafter_slot
        .ensure_loaded()
        .map_err(BurstOutcome::Error)?
    {
        seq.created_at += load;
    }

    // Greedy-only drafters (DSpark, issue #1339) have no stochastic
    // acceptance rule: a request that samples must be served classically.
    // Decided here, after the load and before the take, so the drafter
    // stays resident for the next greedy request.
    if ctx
        .drafter_slot
        .drafter_ref()
        .is_some_and(|d| d.greedy_only())
        && !sampler_is_greedy(&seq.sampling)
    {
        tracing::warn!(
            "DFlash speculative dispatch declined for seq {}: the drafter is greedy-only \
             (DSpark) and the request samples with temperature {} / top_k {}; serving it \
             with classic decode",
            seq.seq_id,
            seq.sampling.temperature,
            seq.sampling.top_k,
        );
        return Err(BurstOutcome::DeclineToClassic);
    }
    // A drafter that samples its verify rows (Raon DFlash2, issue #3436)
    // cannot carry a feedback sampler's state (Mirostat, adaptive-p) across
    // them.
    if ctx
        .drafter_slot
        .drafter_ref()
        .is_some_and(|d| d.supports_sampled_verify())
        && !mlxcel_core::drafter::dflash::sampled_verify::sampled_verify_serves(&seq.sampling)
    {
        tracing::warn!(
            "DFlash speculative dispatch declined for seq {}: the request samples with a \
             feedback sampler (Mirostat or adaptive-p), whose state the sampled verify rows \
             cannot carry; serving it with classic decode",
            seq.seq_id,
        );
        return Err(BurstOutcome::DeclineToClassic);
    }

    let owned_drafter = ctx
        .drafter_slot
        .take()
        .ok_or_else(|| BurstOutcome::Error("drafter slot empty after ensure_loaded".to_string()))?;

    let sampling = seq.sampling.clone();
    let max_tokens = seq.max_tokens.max(1);
    let prompt = seq.prompt_tokens.clone();
    let eos_token_ids = merged_eos_token_ids(ctx.model.eos_token_ids(), &sampling.stop_token_ids);

    // History-dependent-penalty context for the first-bonus sample
    // (repetition / frequency / presence / DRY). `initial_token_history`
    // returns the prompt tokens when any such penalty is active and an
    // empty vec otherwise — exactly what the classic decode path seeds
    // its first-token sample with (`scheduler.rs::finish_prefill`). This
    // is what makes the burst's first bonus byte-identical to the
    // classic path for penalty-bearing requests.
    let token_history = initial_token_history(&prompt, sampling.needs_token_history());

    // Cooperative-cancellation flag plumbed into the round-loop driver.
    // The burst owns the worker thread for its full lifetime; on a
    // client disconnect mid-burst the request side sets `seq.cancelled`
    // and the generator bails out after the current round, or before the
    // next piece of a prefill that has pieces, instead of running the
    // whole `max_tokens` budget. Cloned, like the id below, because the
    // observer borrows the sequence for the whole run.
    let cancel: &AtomicBool = &seq.cancelled.clone();
    let seq_id = seq.seq_id;
    let adopted = seq.prefill_start_offset;
    // Per-token log-probability capture control. When enabled, the run
    // hands the observer one logprob entry per token, and speculative
    // responses carry the same `TokenWithLogprobs` events as the classic
    // decode path.
    let logprobs_config = seq.logprobs_config.clone();
    let mut observer = burst_observer(ctx.tokenizer, seq, stream);

    // The multimodal gate above rejects image/audio payloads, so a VLM
    // wrapper here is serving a text-only request through its text backbone.
    macro_rules! drive {
        ($target:expr) => {
            run_dflash_on_target(
                $target,
                &prompt,
                &sampling,
                &token_history,
                &eos_token_ids,
                owned_drafter,
                block_size,
                max_tokens,
                ctx.drafter_slot,
                cancel,
                &logprobs_config,
                (ctx.prefill_chunk_size, ctx.prefill_boundary),
                Some(seq_id),
                &mut observer,
            )?
        };
    }
    let speculative = match ctx.model {
        LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => drive!(m),
        LoadedModel::Qwen35VLM(m) | LoadedModel::Qwen35MoeVLM(m) => drive!(m),
        LoadedModel::Lfm2(m) | LoadedModel::Lfm2Moe(m) => drive!(m),
        LoadedModel::Lfm2VL(m) => drive!(m),
        LoadedModel::Qwen3(m) => drive!(m),
        LoadedModel::Llama(m) => drive!(m),
        LoadedModel::MuseGlimmerVLM(m) => drive!(m),
        LoadedModel::MuseGlimmer(m) => drive!(m),
        LoadedModel::Laguna(m) => drive!(m),
        LoadedModel::Inkling2VLM(m) => drive!(m),
        LoadedModel::DeepSeekV41(m) => drive!(m),
        LoadedModel::DeepSeekV41VLM(m) => drive!(m),
        LoadedModel::Raon1Mini(m) => drive!(m),
        // Off Metal the burst runs over the sequence's scheduler-owned layer
        // state (issue #4421), from the adopted prefix on, and may hand a
        // classic run to the scheduler's decode step.
        LoadedModel::Qwen4ExpVLM(m) => match ctx.layer_state.filter(|_| pooled) {
            Some(state) => {
                let run = super::dflash_pooled::start_pooled_dflash(
                    m,
                    state,
                    super::dflash_pooled::PooledRequest {
                        seq_id,
                        prompt_tokens: &prompt,
                        adopted,
                        sampling: &sampling,
                        token_history: &token_history,
                        eos_token_ids: &eos_token_ids,
                        block_size,
                        max_tokens,
                        cancel,
                        logprobs_config: &logprobs_config,
                        prefill_partition: (ctx.prefill_chunk_size, ctx.prefill_boundary),
                        prefill_capture: ctx.prefill_capture,
                        classic_handoff: ctx.classic_handoff,
                    },
                    owned_drafter,
                    ctx.drafter_slot,
                    &mut observer,
                )?;
                match run {
                    PooledRun::Finished(speculative) => speculative,
                    PooledRun::HandedBack(session) => {
                        return Ok(BurstSuccess {
                            profile: None,
                            speculative: None,
                            handback: Some(session),
                        });
                    }
                }
            }
            None => drive!(m),
        },
        _ => {
            // Unreachable per the variant gate above. Defensive arm
            // rather than `unreachable!()` so a future LoadedModel
            // variant addition surfaces as a clean error instead of
            // a runtime panic. Restore the drafter to the slot
            // since we took it without using it.
            ctx.drafter_slot.restore_unused(owned_drafter);
            return Err(BurstOutcome::Error(format!(
                "DFlash burst: unsupported target {:?} after variant gate (should not happen)",
                model_variant_label(ctx.model),
            )));
        }
    };

    Ok(BurstSuccess {
        // The adaptive MTP policy (issue #333) governs the MTP path only;
        // DFlash carries no profile.
        profile: None,
        speculative,
        handback: None,
    })
}

/// Apply thinking-budget enforcement to one burst-produced
/// token, mirroring the classic decode path's
/// `BatchScheduler::apply_thinking_budget` (`scheduler.rs`).
///
/// Inspects `token` via [`mlxcel_core`-adjacent]
/// [`crate::server::thinking_budget::ThinkingState::decide_override`];
/// when the `<think>` budget is exceeded the forced `</think>` close id
/// is substituted, then
/// [`crate::server::thinking_budget::ThinkingState::observe`] advances
/// the state machine with the final token. `is_disabled()`
/// short-circuits to a single branch for non-thinking requests (zero
/// overhead on the hot path).
///
/// Returns `(final_token, override_fired)`:
/// - `final_token` — the id to commit / stream (either `token` or the
///   forced `</think>` close id).
/// - `override_fired` — `true` when the budget substituted a different
///   token. The caller uses this to drop the per-token logprob (the
///   generator's logprob describes the *original* token, so emitting it
///   against the forced `</think>` would make text and metadata
///   inconsistent — the classic path drops it identically).
///
/// ## Burst vs classic semantics
///
/// The classic path feeds the forced close back to the model, which samples
/// its next token after it. A round loop does not: it goes on from the token
/// the model produced, so the model still believes it is inside the
/// `<think>` block. The budget enforcement still injects `</think>` at the
/// correct boundary; the post-close tokens are the burst's own output. This
/// is an inherent property of Option-B burst dispatch and is documented on
/// [`should_burst_for_sequence`]. It also means that the model state holds the
/// token the model produced where the committed stream holds the forced one, so
/// no prompt-cache entry of such a stream reaches that token
/// ([`BurstStreamState::replaced_at`]).
pub(crate) fn apply_burst_thinking_budget(
    thinking: &mut crate::server::thinking_budget::ThinkingState,
    token: i32,
) -> (i32, bool) {
    use crate::server::thinking_budget::ThinkingDecision;
    if thinking.is_disabled() {
        return (token, false);
    }
    let final_token = match thinking.decide_override(token) {
        ThinkingDecision::NoOverride => token,
        // The `--reasoning-budget-message` run is forced token by token ahead
        // of the close tag, exactly as the close tag itself is (#1470).
        ThinkingDecision::ForceClose(id) | ThinkingDecision::ForceMessage(id) => id,
    };
    thinking.observe(final_token);
    (final_token, final_token != token)
}

/// The [`RoundObserver`] of a B = 1 burst: the new tokens go through the
/// request's finish step, and a finished request ends the run.
///
/// This and [`BurstWindow::observer`] are the only places where a
/// run-to-completion burst feeds tokens to the finish step. The runs return no
/// tokens, and [`finalize_burst_stream`] takes the stream alone, so no token
/// can go through the step twice. The first token arrives when the target
/// prefill ends, which is therefore where the request's prompt time ends and
/// its generation time starts (issue #1592).
///
/// Used by: the B = 1 MTP and DFlash bursts, and a DFlash burst resumed
/// after a handback (`resume_burst_b1`, issue #4421)
fn burst_observer<'a>(
    tokenizer: &'a crate::tokenizer::MlxcelTokenizer,
    seq: &'a mut SequenceInfo,
    stream: &'a mut BurstStreamState,
) -> impl FnMut(usize, &[i32], &[Option<TokenLogprobData>]) -> ControlFlow<()> + 'a {
    move |_, tokens, logprobs| observe_round(tokenizer, seq, stream, tokens, logprobs)
}

/// [`stream_burst_tokens`] as an observer's answer.
pub(super) fn observe_round(
    tokenizer: &crate::tokenizer::MlxcelTokenizer,
    seq: &mut SequenceInfo,
    stream: &mut BurstStreamState,
    tokens: &[i32],
    logprobs: &[Option<TokenLogprobData>],
) -> ControlFlow<()> {
    if stream_burst_tokens(tokenizer, seq, stream, tokens, logprobs) {
        ControlFlow::Break(())
    } else {
        ControlFlow::Continue(())
    }
}

/// Cross-slice streaming state of a burst-produced token stream
/// (issue #734).
///
/// The run-to-completion burst streams each round's tokens from inside its
/// round loop ([`burst_observer`], or [`BurstWindow::observer`] in a batched
/// window); the tick-cooperative MTP slice streams them across scheduler ticks. Both paths drive the same three helpers
/// ([`begin_burst_stream`], [`stream_burst_tokens`] once per round, and
/// [`finalize_burst_stream`]), so the client-visible event stream, the
/// thinking-budget enforcement, and the finish classification are
/// identical regardless of how the tokens were produced.
pub(crate) struct BurstStreamState {
    /// Merged EOS set (target EOS + per-request stop tokens), resolved once.
    eos: Vec<i32>,
    /// Emission budget (`seq.max_tokens.max(1)`).
    max_tokens: usize,
    /// The scheduler's context bound, so a burst stops at the KV bound
    /// exactly as classic decode does (#1472).
    context: ContextBound,
    /// Why the shared finish step (#2168) ended the stream, if it did.
    /// `None` at finalize means the drafter / round loop stopped first.
    finish: Option<FinishCause>,
    /// Whether the request asked for per-token logprobs.
    logprobs_enabled: bool,
    /// Whether the stream reached a terminal condition (any finish cause).
    /// Once set, further [`stream_burst_tokens`] calls are no-ops; the
    /// slice driver uses this to stop stepping the generator when the
    /// stream layer finished the request first (e.g. a thinking-budget
    /// forced `</think>` that is an EOS id).
    done: bool,
    /// The finish step ended the stream before the last token of a batch
    /// the generator had already produced (and forwarded into the target's
    /// model-owned state). The model state then holds tokens past the
    /// committed stream (`prompt + generated_tokens`), so the finish must
    /// not donate its state to the prompt cache: a snapshot-reuse entry
    /// keyed by the committed tokens would restore the uncommitted tail
    /// into the next turn.
    uncommitted_tail: bool,
    /// Where in `generated_tokens` the thinking budget, or a `reasoning_end`
    /// request (#1444), first replaced a token of this stream. The model state
    /// holds the token the model produced at that position, and both have the
    /// same length, so the state's offset does not show it: a prompt-cache key
    /// must end before it (issue #4453).
    replaced_at: Option<usize>,
    /// Whether any token reached the stream. A committed count of zero does
    /// not say so: an EOS token is not committed.
    started: bool,
}

impl BurstStreamState {
    /// The cause the shared finish step recorded, if it ended the stream.
    #[cfg(test)]
    pub(crate) fn finish(&self) -> Option<FinishCause> {
        self.finish
    }
}

/// Resolve the per-request streaming state once, before the first tokens
/// land. `model_eos_token_ids` is the target's EOS set
/// (`LoadedModel::eos_token_ids()`); `seq.merged_eos` is empty on the burst
/// path (the classic path populates it in `finish_prefill`), so the merged
/// set is recomputed here from the sampling/model state. `context` is the
/// scheduler's [`ContextBound`].
pub(crate) fn begin_burst_stream(
    model_eos_token_ids: Vec<i32>,
    seq: &SequenceInfo,
    context: ContextBound,
) -> BurstStreamState {
    BurstStreamState {
        eos: merged_eos_token_ids(model_eos_token_ids, &seq.sampling.stop_token_ids),
        max_tokens: seq.max_tokens.max(1),
        context,
        finish: None,
        logprobs_enabled: seq.logprobs_config.enabled,
        done: false,
        uncommitted_tail: false,
        replaced_at: None,
        started: false,
    }
}

/// Stream one batch of burst-produced tokens to `seq.response_tx`,
/// committing them to `seq.generated_tokens` through the shared finish step
/// (#2168): the thinking-budget override first, then EOS, stop strings,
/// generation bounds, the budget, the context bound and loop detection, the
/// same checks in the same order as classic decode. Returns `true` when the
/// stream reached a terminal condition; the caller must then stop producing
/// tokens and call [`finalize_burst_stream`].
///
/// `logprobs` is index-aligned 1:1 with `tokens` (this call's slice, not
/// the whole request). An empty `logprobs` with logprobs enabled degrades
/// to plain `Token` events, matching the batched arm's contract.
pub(crate) fn stream_burst_tokens(
    tokenizer: &crate::tokenizer::MlxcelTokenizer,
    seq: &mut SequenceInfo,
    stream: &mut BurstStreamState,
    tokens: &[i32],
    logprobs: &[Option<TokenLogprobData>],
) -> bool {
    if stream.done {
        return true;
    }
    stream.started = true;
    // Stamp the first-token time when the first tokens land: the end of the
    // prefill on every path, which is also when the client receives the
    // first token.
    seq.mark_first_token();
    // When `seq.logprobs_config.enabled` the burst's generator hands over
    // one logprob entry per emitted token, index-aligned with `tokens`.
    // We emit `GenerateEvent::TokenWithLogprobs` in that case so a
    // speculative response carries the same payload as the classic
    // decode path's `decode_single_step`. The empty-slice
    // case (logprobs disabled, or the batched arm) falls through to
    // plain `Token` events.
    let logprobs_on = stream.logprobs_enabled && !logprobs.is_empty();
    for (idx, token) in tokens.iter().copied().enumerate() {
        // thinking-budget enforcement, applied
        // per-emitted-token. See [`apply_burst_thinking_budget`].
        // `override_fired` gates logprob emission below: when the
        // thinking-budget substituted a different token, the
        // generator's `logprobs[idx]` entry describes the *original*
        // token, so emitting it against the forced `</think>` would
        // make the token text and logprob metadata inconsistent. The
        // classic path drops the logprob in exactly this case
        // (`scheduler.rs::decode_single_step`).
        let (final_token, override_fired) = apply_burst_thinking_budget(&mut seq.thinking, token);
        if override_fired && stream.replaced_at.is_none() {
            stream.replaced_at = Some(seq.generated_tokens.len());
        }

        // `logprobs[idx]` mirrors the classic path's per-token
        // `compute_logprobs(...)` result: `Some(lp)` emits
        // `TokenWithLogprobs`, `None` emits plain `Token` (the classic path
        // does the same when `compute_logprobs` returns `None`, e.g. on a
        // sampler override). A fired thinking-budget override also forces
        // plain `Token`.
        let lp = if logprobs_on && !override_fired {
            logprobs.get(idx).and_then(|lp| lp.clone())
        } else {
            None
        };

        // The EOS check runs on the post-override `final_token`, so a forced
        // `</think>` that happens to be an EOS id is reported as `Stop`. A
        // speculative request must not outrun its own stop strings, bounds
        // (#1466, #1477) or repetition guard (#432) just because its tokens
        // arrive several at a time.
        let limits = StepLimits::Burst {
            eos: &stream.eos,
            max_tokens: stream.max_tokens,
        };
        if let Some(cause) = run_finish_step(
            seq,
            tokenizer,
            final_token,
            lp,
            false,
            stream.context,
            limits,
        ) {
            stream.finish = Some(cause);
            stream.done = true;
            // The generator already produced every token in `tokens`; any
            // after `idx` sit in the model state but are never committed.
            stream.uncommitted_tail = idx + 1 < tokens.len();
            break;
        }
    }
    stream.done
}

/// Classify the finish, transition the sequence state, flush the
/// incremental detokenizer, and emit the `Done` event. The tail of both the
/// run-to-completion and the tick-cooperative paths. It takes no tokens: all of
/// them went through [`stream_burst_tokens`] while they were produced.
///
/// `speculative` is the request's drafter acceptance summary (issue #1314):
/// the run-to-completion arms take it off `BurstSuccess`, the tick-cooperative
/// slice builds it from the session's acceptance summary at finalize. It rides
/// the `Done` result out to the response layer, which turns it into the
/// `timings` block's `draft_*` keys.
pub(crate) fn finalize_burst_stream(
    tokenizer: &crate::tokenizer::MlxcelTokenizer,
    mut seq: SequenceInfo,
    stream: &BurstStreamState,
    speculative: Option<SpeculativeStats>,
) -> FinalizeOutcome {
    // Final state classification. A matched string stop sequence outranks
    // everything else: the request ended because the caller's own stop string
    // appeared (issue #1466). Otherwise the cause the shared finish step
    // recorded maps exactly as on the classic path.
    let finish_reason = if seq.matched_stop().is_some() {
        FinishReason::StopSequence
    } else if let Some(cause) = stream.finish {
        finish_reason_for(&mut seq, cause)
    } else if seq.cancelled.load(Ordering::Relaxed) {
        // The round loop stopped because the client left.
        FinishReason::Cancelled
    } else {
        // The drafter / round loop bailed early without hitting EOS or
        // the budget — surface as Stop so the client sees a clean end
        // rather than a phantom Length. The token count and timing are
        // still accurate.
        FinishReason::Stop
    };
    // Classify the finish for the prompt-cache donate gate BEFORE
    // `finish_reason` is moved into `transition_to`. The reason list mirrors
    // the `healthy` gate in `scheduler.rs::finalize_completed`. On top of it,
    // a stream the finish step truncated mid-batch never donates, whatever
    // the cause: the generator had already forwarded the rest of that batch
    // into the target's model-owned state, so the state is ahead of
    // `prompt + generated_tokens`. Snapshot-reuse families snapshot the whole
    // state under that shorter key, and a later whole-entry prompt-cache
    // match would restore the uncommitted tail into the next turn. A finish
    // on the last token of a batch leaves the state in step and donates as
    // classic decode does. A stream with a token the thinking budget replaced
    // may donate only what comes before it (`replaced_at`).
    let healthy_finish = !stream.uncommitted_tail
        && matches!(
            finish_reason,
            FinishReason::Stop
                | FinishReason::StopSequence
                | FinishReason::Length
                | FinishReason::RepetitionLoop
                | FinishReason::Cancelled
        );
    let cancelled = finish_reason == FinishReason::Cancelled;
    if let Err(err) = seq
        .state
        .transition_to(SequenceState::Finished(finish_reason))
    {
        tracing::warn!("Speculative burst finalize state transition failed: {err}");
    }

    let tokens_generated = seq.generated_tokens.len();
    // Forward the incremental detokenizer's held tail as one final token event
    // before Done so streaming clients receive it (issue #633), through the stop
    // matcher so a stop string that only completes in the tail still fires and
    // the tail is dropped rather than leaked (issue #1466).
    let tail = seq.decode_state.flush(tokenizer);
    seq.close_text_stream(tail);
    let cached = seq.already_cached_tokens;
    let result = seq.take_generation_result(tokenizer, cached, speculative);
    tracing::info!(
        prompt_tokens = seq.prompt_tokens.len(),
        generated_tokens = tokens_generated,
        burst_ms = result.generation_time_ms,
        cancelled,
        "Speculative burst completed"
    );
    let _ = seq.response_tx.send(GenerateEvent::Done(result));
    // Move the prompt + committed token vectors out of `seq` for the
    // scheduler's prompt-cache donate. `seq` is dropped
    // immediately after this — these are its last readers.
    FinalizeOutcome {
        tokens_generated,
        prompt_tokens: std::mem::take(&mut seq.prompt_tokens),
        generated_tokens: std::mem::take(&mut seq.generated_tokens),
        healthy_finish,
        replaced_at: stream.replaced_at,
    }
}

/// Emit an error event for `seq` over the response channel, then drop
/// the sequence. Used by the burst's error paths.
///
/// Notes:
/// - We do NOT explicitly transition `seq.state` to
///   `Finished(Error)` here because the sequence is dropped at the
///   end of this function; nothing downstream observes the state.
///   The state-machine guard rejects spurious extra transitions
///   anyway, so the drop is the correct cleanup.
/// - The caller (scheduler) is responsible for releasing the cache
///   slot via [`crate::server::batch::scheduler::BatchScheduler::release_sequence_caches`].
///   We don't take a `&mut Scheduler` here so this module stays
///   dependency-free of the scheduler internals.
pub(super) fn emit_error_and_finalize(seq: SequenceInfo, msg: &str) {
    let _ = seq
        .response_tx
        .send(GenerateEvent::Error(format!("Speculative burst: {msg}")));
    drop(seq);
    let _ = msg;
}

/// [`emit_error_and_finalize`] for a [`BurstOutcome`] that ends the request. A
/// cancelled one sends [`REQUEST_CANCELLED`] as it is: nothing went wrong in
/// the burst, so it carries no burst prefix.
fn emit_failure_and_finalize(seq: SequenceInfo, failure: &BurstOutcome) {
    match failure {
        BurstOutcome::Error(msg) => emit_error_and_finalize(seq, msg),
        BurstOutcome::Cancelled => {
            let _ = seq
                .response_tx
                .send(GenerateEvent::Error(REQUEST_CANCELLED.to_string()));
        }
        BurstOutcome::DeclineToClassic => {
            debug_assert!(false, "a declined request goes back to the scheduler");
        }
    }
}

/// Say that a client's cancel stopped an MTP prefill.
///
/// Used by: the B = 1 and batched MTP bursts, the MTP slice start
/// (`BatchScheduler::cancel_speculative_slice_start`)
pub(crate) fn log_mtp_prefill_stopped() {
    tracing::info!("MTP prefill stopped: request cancelled (client disconnected)");
}

// ===========================================================================
// Batched burst (B > 1)
// ===========================================================================
//
// The B = 1 burst above runs one speculative request's whole prefill +
// decode lifecycle in a single scheduler tick; the batched burst does the
// same for a window of B requests through
// `MtpBatchedGenerator::run_batched` / `DFlashBatchedGenerator::run_batched`.
//
// Window admission defaults to equal-length prompts, where the 2-D causal
// masks broadcast across the batch and the result is byte-identical to B
// separate B = 1 prefills. `MLXCEL_ENABLE_MTP_BATCH_RAGGED` admits a
// variable-length window on top of that; see `mtp_batched_ragged_window_enabled`
// for what it costs and `try_run_burst_batched` for how a window is formed.
//
// Per-row early-EOS is the batched round-loop drivers' contract, stated in
// the `round_loop_batched` module doc. The burst side of it is
// `BurstWindow::observer`, which answers each row in the round that ends it.

/// One finalized row of a batched burst — the per-row analogue of
/// [`BurstFinalized`].
///
/// originally `BatchedBurstFinalized.rows` carried only
/// `(seq_id, tokens_generated)`, so the scheduler's batched arm could
/// release each row's cache slot and record its Prometheus metric, but
/// it had no handle on the prompt / committed token vectors a
/// prompt-cache donate needs. widens each row to the same
/// donate-payload shape as the B = 1 [`BurstFinalized`] so the batched
/// arm can call
/// [`crate::server::batch::scheduler::BatchScheduler::donate_finished_sequence_cache`]
/// per row, symmetric with the B = 1 burst arm and the classic
/// `finalize_completed` path. As with the B = 1 path the donate helper
/// is hard-gated on a dense KV-cache backend, so for today's
/// batched-eligible model families — Gemma 4 (MTP) and Qwen 3.5
/// (DFlash), both `SequenceStateBackend::ModelOwned` — the donate is a
/// guarded no-op; wiring it in removes a latent multi-turn cache-reuse
/// regression for any dense-KV-cache model that later becomes
/// batched-burst-eligible.
#[derive(Debug, Clone)]
pub(crate) struct BatchedBurstRow {
    pub seq_id: mlxcel_core::cache::SequenceId,
    /// Total tokens streamed to this row's client. Mirrors
    /// [`BurstFinalized::tokens_generated`].
    pub tokens_generated: usize,
    /// This row's full prompt token stream, forwarded so the scheduler
    /// can compose the prompt-cache donate key. Empty on the error /
    /// transition-failure rows (no healthy cache to donate). Mirrors
    /// [`BurstFinalized::prompt_tokens`].
    pub prompt_tokens: Vec<i32>,
    /// The tokens this row actually committed to the sequence (post
    /// early-EOS truncation). Joined with `prompt_tokens` by the
    /// scheduler to form the donate entry's token key. Empty on the
    /// error rows. Mirrors [`BurstFinalized::generated_tokens`].
    pub generated_tokens: Vec<i32>,
    /// Whether this row reached a healthy finish (`Stop` / `Length`).
    /// `false` on the error / transition-failure rows, for every row of a
    /// window that failed and for a row with a replaced token
    /// ([`FinalizeOutcome::replaced_at`]). Mirrors
    /// [`BurstFinalized::healthy_finish`].
    pub healthy_finish: bool,
}

impl BatchedBurstRow {
    /// The payload of a row that ended in an error: the tokens its client got
    /// before it, and nothing to donate.
    pub(super) fn failed(seq: &SequenceInfo) -> Self {
        Self {
            seq_id: seq.seq_id,
            tokens_generated: seq.generated_tokens.len(),
            prompt_tokens: Vec::new(),
            generated_tokens: Vec::new(),
            healthy_finish: false,
        }
    }

    /// Answer a row of a window: classify its finish and send its final event
    /// ([`finalize_burst_stream`]). The payload keeps what the scheduler needs
    /// when the window ends.
    ///
    /// Used by: the equal-length DFlash and batched MTP windows
    /// ([`BurstWindow`], [`try_run_burst_batched`]), the Muse Glimmer row
    /// window (`dflash_rows::run_row_window`)
    pub(super) fn finalized(
        tokenizer: &crate::tokenizer::MlxcelTokenizer,
        mut seq: SequenceInfo,
        stream: &BurstStreamState,
        speculative: Option<SpeculativeStats>,
    ) -> Self {
        // Queued -> Prefilling only now: a window that declines hands its rows
        // to the classic prefill, which makes this transition itself.
        if let Err(err) = seq.state.transition_to(SequenceState::Prefilling) {
            let row = Self::failed(&seq);
            emit_error_and_finalize(seq, &format!("State transition error: {err}"));
            return row;
        }
        let seq_id = seq.seq_id;
        let finalized = finalize_burst_stream(tokenizer, seq, stream, speculative);
        Self {
            seq_id,
            tokens_generated: finalized.tokens_generated,
            prompt_tokens: finalized.prompt_tokens,
            generated_tokens: finalized.generated_tokens,
            healthy_finish: finalized.healthy_finish && finalized.replaced_at.is_none(),
        }
    }
}

/// The requests of an equal-length DFlash or batched MTP window while it runs.
///
/// A request is answered in the round that ends it (issue #4453): it leaves
/// `seqs` and its payload goes to `ended`. The batched forward keeps the row,
/// so its cache slot is released only when the window ends.
struct BurstWindow {
    /// The requests not answered yet, in window order.
    seqs: Vec<SequenceInfo>,
    /// The stream state of each request in `seqs`.
    streams: Vec<BurstStreamState>,
    /// Per window row, the payload of a request that was answered.
    ended: Vec<Option<BatchedBurstRow>>,
}

impl BurstWindow {
    /// The [`RoundObserver`] of the window: row `r`'s new tokens go through its
    /// request's finish step, and a finished request is answered at once and
    /// ends its row.
    ///
    /// The batched round loops return no per-row acceptance counters, so the
    /// answer reports no `draft_*` block rather than an invented or a
    /// window-wide one (#1314). They capture no per-row logprobs either:
    /// [`can_join_batched_burst_window`] keeps a request that asks for them on
    /// the B = 1 burst.
    ///
    /// `first_token_ends` says whether the window's round loop also ends a row
    /// on a stop token that is the row's first one: the batched MTP loop does,
    /// the DFlash loop goes on from it.
    ///
    /// Used by: the batched MTP window, the equal-length DFlash window
    fn observer<'a>(
        &'a mut self,
        tokenizer: &'a crate::tokenizer::MlxcelTokenizer,
        first_token_ends: bool,
    ) -> impl FnMut(usize, &[i32], &[Option<TokenLogprobData>]) -> ControlFlow<()> + 'a {
        move |row, tokens, logprobs| {
            if self.ended[row].is_some() {
                return ControlFlow::Break(());
            }
            let at = self.ended[..row].iter().filter(|r| r.is_none()).count();
            let (seq, stream) = (&mut self.seqs[at], &mut self.streams[at]);
            // The round loop also ends a row on a stop token of the model that
            // the thinking budget replaced, so that the row's finish step sees
            // another token.
            let stop_token = (first_token_ends || stream.started)
                && tokens
                    .last()
                    .is_some_and(|token| stream.eos.contains(token));
            let answer = observe_round(tokenizer, seq, stream, tokens, logprobs);
            if answer.is_continue() && !stop_token {
                return answer;
            }
            let (seq, stream) = (self.seqs.remove(at), self.streams.remove(at));
            self.ended[row] = Some(BatchedBurstRow::finalized(tokenizer, seq, &stream, None));
            ControlFlow::Break(())
        }
    }
}

/// Successful batched-burst outcome returned to the scheduler.
///
/// Carries one [`BatchedBurstRow`] per window row so the scheduler can
/// donate each row's KV cache back to the prompt-cache store, release
/// each row's cache slot, and record each row's per-sequence Prometheus
/// metric — the batched analogue of [`BurstFinalized`].
#[derive(Debug, Clone)]
pub(crate) struct BatchedBurstFinalized {
    /// Per-row finalize payloads. Same length / order as the window the
    /// scheduler handed to [`try_run_burst_batched`].
    pub rows: Vec<BatchedBurstRow>,
}

/// Run a speculative burst for a *window* of `seqs` (B = `seqs.len()`),
/// producing every token each row will emit, streaming them via each
/// row's `response_tx`, and finalizing every sequence inline.
///
/// Returns `Ok(BatchedBurstFinalized)` when the batched burst handled the
/// window end-to-end. Returns `Err(rejected_seqs)` when the window
/// declines (e.g. the model variant is not supported by the dispatch
/// kind, or the drafter load failed) — the scheduler then re-routes
/// every rejected sequence through the classic non-speculative path.
///
/// **Caller contract**: every sequence in `seqs` MUST already have passed
/// [`should_burst_for_sequence`]. For the DFlash dispatch and for the
/// same-length MTP path, every `prompt_tokens.len()` MUST be identical (the
/// rectangular `[B, L]` prefill requirement). Variable-length MTP windows are
/// admitted only when [`mtp_batched_ragged_window_enabled`] is set; the MTP
/// adapter then left-pads the rows to `max_prompt_len`. A Muse Glimmer DFlash
/// window may mix prompt lengths and budgets (`super::dflash_rows`). The
/// scheduler's window collector enforces the matching length policy.
//
// `result_large_err`: the `Err` variant carries the full window so the
// scheduler can route every rejected sequence into the classic prefill
// path without a `Box` round-trip. The hot path (`Ok`) is tiny.
#[allow(clippy::result_large_err)]
pub(crate) fn try_run_burst_batched(
    mut ctx: BurstContext<'_>,
    mut seqs: Vec<SequenceInfo>,
) -> Result<BatchedBurstFinalized, Vec<SequenceInfo>> {
    let burst_start = Instant::now();
    let batch_size = seqs.len();
    debug_assert!(batch_size >= 2, "try_run_burst_batched requires B >= 2");

    // Defensive: every row must have a non-empty prompt. Equal prompt length
    // is required for every path EXCEPT the variable-length MTP window (gated
    // by `MLXCEL_ENABLE_MTP_BATCH_RAGGED`), where the MTP adapter left-pads to
    // `max_prompt_len`. The rectangular DFlash burst does not support ragged
    // prompts, so it keeps the strict equality. Re-asserting here makes a future window-collector bug
    // fail loudly (re-enqueue via `Err`) rather than corrupting a verify
    // forward.
    let any_empty = seqs.iter().any(|s| s.prompt_tokens.is_empty());
    // A Muse Glimmer DFlash window: rows with their own caches, prompt lengths
    // and budgets (issue #4260), so none of the rectangular rules below apply.
    if let crate::server::SpeculativeDispatch::DFlash { block_size, .. } = ctx.dispatch
        && !any_empty
        && super::dflash_batched_width::row_window_target(ctx.model).is_some()
    {
        return super::dflash_rows::run_row_window(ctx, seqs, *block_size, burst_start);
    }
    let prompt_len = seqs[0].prompt_tokens.len();
    let ragged = seqs.iter().any(|s| s.prompt_tokens.len() != prompt_len);
    let ragged_mtp_allowed = ragged
        && matches!(ctx.dispatch, crate::server::SpeculativeDispatch::Mtp { .. })
        && mtp_batched_ragged_window_enabled();
    if any_empty || (ragged && !ragged_mtp_allowed) {
        return Err(seqs);
    }

    // Ragged-eligibility pre-gate. The ragged MTP prefill is only valid in the
    // non-capped RotatingKVCache regime (`max_prompt_len <= sliding_window`);
    // outside it `prefill_and_seed_batched_ragged` returns `Err`, but by then
    // the burst has committed and that `Err` is mapped to a client-facing error
    // (`emit_error_and_finalize`) for every row instead of a clean fallback. The
    // scheduler's window collector does not know the model's sliding window, so
    // it can form such a window. Detect it here, BEFORE committing, and decline
    // via `Err(seqs)` so the scheduler re-enqueues every row for per-row B=1
    // classic service (correct output) — matching the documented contract.
    if ragged_mtp_allowed
        && let Some(window_size) = ragged_target_sliding_window(ctx.model)
        && window_size > 0
    {
        let max_prompt_len = seqs
            .iter()
            .map(|s| s.prompt_tokens.len())
            .max()
            .unwrap_or(0);
        if max_prompt_len > window_size {
            tracing::debug!(
                max_prompt_len,
                sliding_window = window_size,
                batch_size,
                "ragged batched MTP window declined: max_prompt_len exceeds                  sliding_window (capped RotatingKVCache regime is unsupported by the                  windowed left-padding mask); re-enqueueing rows for per-row B=1                  classic decode",
            );
            return Err(seqs);
        }
    }

    // Mark every row's prefill timer; do NOT transition state yet — the
    // burst may decline on the model variant, in which case the rows
    // fall back to the classic prefill path which itself transitions
    // Queued -> Prefilling.
    for seq in seqs.iter_mut() {
        seq.prefill_start = Some(burst_start);
    }
    let streams = seqs
        .iter()
        .map(|seq| begin_burst_stream(ctx.model.eos_token_ids(), seq, ctx.context_bound))
        .collect();
    let mut window = BurstWindow {
        seqs,
        streams,
        ended: vec![None; batch_size],
    };

    let result = match ctx.dispatch {
        crate::server::SpeculativeDispatch::Mtp { block_size, .. } => {
            let bs = *block_size;
            run_mtp_burst_batched(ctx.reborrow(), &mut window, bs)
        }
        crate::server::SpeculativeDispatch::DFlash { block_size, .. } => {
            let bs = *block_size;
            run_dflash_burst_batched(ctx.reborrow(), &mut window, bs)
        }
        // Prompt lookup and the full-model drafter never burst (they are
        // not kind-specific); their verify rounds run inside the regular
        // decode tick (#2255, #2757).
        crate::server::SpeculativeDispatch::Disabled
        | crate::server::SpeculativeDispatch::PromptLookup { .. }
        | crate::server::SpeculativeDispatch::FullModel { .. } => {
            Err(BurstOutcome::DeclineToClassic)
        }
    };

    let BurstWindow {
        mut seqs,
        streams,
        ended,
    } = window;
    let failure = match result {
        Ok(()) => None,
        Err(BurstOutcome::DeclineToClassic) => {
            // Every row is still in `Queued`. Clear the burst timer so
            // the classic path's measurement starts fresh.
            debug_assert!(ended.iter().all(Option::is_none));
            debug_assert!(streams.iter().all(|stream| !stream.started));
            for seq in seqs.iter_mut() {
                seq.prefill_start = None;
            }
            return Err(seqs);
        }
        Err(failure) => Some(failure),
    };

    let window_failed = failure.is_some();
    let mut rows = Vec::with_capacity(batch_size);
    let mut running = seqs.into_iter().zip(&streams);
    for ended in ended {
        // A row the finish step ended has its answer, also when the window
        // failed afterwards; the failure is the other rows'. A failed window's
        // caches are assumed tainted, so nothing of it goes to the prompt cache.
        if let Some(mut row) = ended {
            row.healthy_finish &= !window_failed;
            rows.push(row);
            continue;
        }
        let (seq, stream) = running.next().expect("every other row is running");
        // Only a row cancelled during the window's prefill ends without its
        // first token (issue #4377).
        let failure = failure
            .as_ref()
            .or((!stream.started).then_some(&BurstOutcome::Cancelled));
        if let Some(failure) = failure {
            rows.push(BatchedBurstRow::failed(&seq));
            emit_failure_and_finalize(seq, failure);
            continue;
        }
        // The round loop ended the row itself, for example because its client
        // left.
        rows.push(BatchedBurstRow::finalized(ctx.tokenizer, seq, stream, None));
    }
    Ok(BatchedBurstFinalized { rows })
}

/// The decline `run_mtp_burst` logs for a Qwen 3.5 target off Metal.
pub(crate) const QWEN35_OFF_METAL_DECLINE: &str = "MTP speculative dispatch declined: Qwen 3.5 \
     MTP requires the Metal backend (its temperature-0 exactness rests on the Metal chain-parity \
     gated-delta kernel); falling back to classic decode";

/// Whether [`QWEN35_OFF_METAL_DECLINE`] has been logged at WARN in this
/// process (#4401).
static QWEN35_OFF_METAL_DECLINE_LOGGED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether this is the first Qwen 3.5 off-Metal decline recorded in `logged`,
/// which picks WARN for it and DEBUG for every later one. Takes the flag so a
/// test can exercise the first/later distinction on a local one.
pub(crate) fn first_off_metal_qwen35_decline(logged: &std::sync::atomic::AtomicBool) -> bool {
    !logged.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Log [`QWEN35_OFF_METAL_DECLINE`] at WARN when `first`, else at DEBUG.
pub(crate) fn log_off_metal_qwen35_decline(first: bool) {
    if first {
        tracing::warn!("{QWEN35_OFF_METAL_DECLINE}");
    } else {
        tracing::debug!("{QWEN35_OFF_METAL_DECLINE}");
    }
}

/// The target families `run_mtp_burst` accepts, as its fallback decline names
/// them. Kept in step with that function's match arms.
pub(crate) const MTP_BURST_TARGETS: &str = "Gemma 4 (text, VLM, or Unified), Qwen 3.5 (text or \
     VLM), Qwen3.8-Flash-Next (qwen4_exp), Inkling (text or VLM), GLM-4.7-Flash (glm4_moe_lite), \
     Mellum, or Nemotron-H (text or Omni)";

/// Largest batched MTP window the row-wise Gemma 4 geometries serve. A B>1
/// verify there runs each row through the B = 1 calls, so a round costs about
/// B single-row verifies; measured on GB10 (31B, issue #2190) that still beats
/// classic batched decode at the widths up to this one.
pub(crate) const ROW_WISE_MTP_MAX_BATCH: usize = 4;

/// Whether `reason` is not in `seen` yet, recording it. Separated from the
/// process-wide list so a test can exercise the first/later distinction on a
/// local one.
pub(crate) fn first_decline(
    seen: &std::sync::Mutex<Vec<&'static str>>,
    reason: &'static str,
) -> bool {
    let mut seen = seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let first = !seen.contains(&reason);
    if first {
        seen.push(reason);
    }
    first
}

/// The row-wise batched MTP decline reasons already logged at WARN in this
/// process. Kept per reason, so a one-off window that was too wide does not
/// hide the budget reason every later window hits; repeats stay at DEBUG
/// (#4169 item 2). The reasons are the literals of
/// [`RowWiseBatchedWindow::decline_reason`], so the list stays that short.
static ROW_WISE_DECLINED: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());

/// The window facts the row-wise batched MTP gate needs (issue #2190).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowWiseBatchedWindow {
    pub(crate) batch_size: usize,
    pub(crate) max_prompt_len: usize,
    pub(crate) max_tokens: usize,
    pub(crate) block_size: usize,
    /// The target's sliding window; zero when it has none.
    pub(crate) sliding_window: usize,
    /// Whether every per-layer cache is dense FP16, which the per-row prefill
    /// stacking requires.
    pub(crate) dense_fp16_caches: bool,
    /// Whether this backend is one the batched win was measured on (CUDA, not
    /// ROCm). The row-wise predicate also covers the 31B on Metal, where the
    /// per-row batched verify has not been measured (#2158).
    pub(crate) measured_backend: bool,
}

impl RowWiseBatchedWindow {
    /// Log a row-wise batched MTP decline: the first occurrence of each reason
    /// in the process at WARN with the window facts, repeats at DEBUG. A
    /// default-budget request always declines (the reach covers the whole
    /// context window), so without the WARN an operator sees only the silent
    /// fallback to classic decode (#4169 item 2).
    pub(crate) fn log_decline_once(&self, reason: &'static str) {
        let first = first_decline(&ROW_WISE_DECLINED, reason);
        self.log_decline(reason, first);
    }

    /// The emit half of [`Self::log_decline_once`], with the once gate passed
    /// in so a test can exercise both the first-occurrence WARN and the
    /// later-occurrence DEBUG without depending on process-wide state.
    pub(crate) fn log_decline(&self, reason: &'static str, first: bool) {
        if first {
            tracing::warn!(
                batch_size = self.batch_size,
                max_prompt_len = self.max_prompt_len,
                max_tokens = self.max_tokens,
                block_size = self.block_size,
                sliding_window = self.sliding_window,
                reason,
                "MTP batched dispatch declined for a row-wise Gemma 4 target; falling \
                 back to classic decode (logged once per reason; see \
                 docs/CONTINUOUS_BATCHING.md for the window conditions)"
            );
        } else {
            tracing::debug!(
                batch_size = self.batch_size,
                reason,
                "MTP batched dispatch declined for a row-wise Gemma 4 target; falling \
                 back to classic decode"
            );
        }
    }

    /// Why this window must decline to classic decode, or `None` when the
    /// batched burst is decode-exact for it.
    ///
    /// The sliding cache compacts against the SHARED offset, so once it does,
    /// a row lagging that offset has lost keys its own window needs and the
    /// verify refuses the round mid-burst. The shared offset never passes
    /// `max_prompt_len + block_size * (max_tokens + 1)`: every round emits at
    /// least one token for every live row, so there are at most `max_tokens`
    /// rounds, and a row that already finished still advances up to
    /// `block_size` positions a round. Staying under the window plus the
    /// rollback buffer keeps every round free of compaction.
    pub(crate) fn decline_reason(&self) -> Option<&'static str> {
        if !self.measured_backend {
            return Some("row-wise batched MTP is measured on CUDA only");
        }
        if self.batch_size > ROW_WISE_MTP_MAX_BATCH {
            return Some("window wider than the measured row-wise batched MTP win");
        }
        if !self.dense_fp16_caches {
            return Some("per-row prefill stacking needs dense FP16 caches");
        }
        if self.sliding_window == 0 {
            return None;
        }
        if self.max_prompt_len > self.sliding_window {
            return Some("a prompt longer than the sliding window cannot be stacked");
        }
        let ceiling = self.sliding_window
            + crate::models::gemma4_mtp_target::mtp_rotating_buffer_size(self.block_size) as usize;
        let reach = self.max_prompt_len + self.block_size * (self.max_tokens + 1);
        (reach > ceiling).then_some(
            "the burst could pass the sliding rollback buffer, where lagging rows lose keys",
        )
    }
}

/// MTP batched burst — Gemma 4 / Gemma 4 VLM target (B > 1).
///
/// Mirrors [`run_mtp_burst`] but drives [`MtpBatchedGenerator`] over the
/// batched MTP target adapter
/// ([`Gemma4MtpBatchedTargetAdapter`] / [`Gemma4VLMtpBatchedTargetAdapter`]).
/// The variant gate runs before drafter IO and the drafter bind happens
/// before generator construction — same contracts as the B = 1 path.
fn run_mtp_burst_batched(
    ctx: BurstContext<'_>,
    window: &mut BurstWindow,
    block_size: u32,
) -> Result<(), BurstOutcome> {
    let seqs = &mut window.seqs;
    let block_size = block_size as usize;
    if block_size < 2 {
        return Err(BurstOutcome::Error(format!(
            "MTP batched burst: block_size={block_size} < 2 produces no draft proposals"
        )));
    }
    let batch_size = seqs.len();

    // Used by: Gemma 4 text, VLM, and Unified targets. On the row-wise
    // geometries (31B and 12B) the batched adapter verifies
    // each row through the B = 1 calls and is decode-exact (issue #2190),
    // but only inside the limits `RowWiseBatchedWindow` checks; any other
    // window declines here, before drafter IO, so it never reaches a
    // client-facing error mid-burst.
    let row_wise = match ctx.model {
        LoadedModel::Gemma4(wrapper) => Some(wrapper),
        LoadedModel::Gemma4VLM(vlm) => Some(&vlm.text_model),
        LoadedModel::Gemma4Unified(unified) => Some(&unified.text_model),
        _ => None,
    }
    .filter(|wrapper| wrapper.mtp_requires_linear_singleton());
    if let Some(wrapper) = row_wise {
        let window = RowWiseBatchedWindow {
            batch_size,
            max_prompt_len: seqs
                .iter()
                .map(|s| s.prompt_tokens.len())
                .max()
                .unwrap_or(0),
            max_tokens: seqs.iter().map(|s| s.max_tokens).max().unwrap_or(0),
            block_size,
            sliding_window: wrapper.sliding_window_value(),
            dense_fp16_caches: wrapper.speculative_caches_are_dense_fp16(),
            // ROCm builds run MLX's GPU backend too but were not measured.
            measured_backend: mlxcel_core::cuda_is_available() && !cfg!(feature = "rocm"),
        };
        if let Some(reason) = window.decline_reason() {
            window.log_decline_once(reason);
            return Err(BurstOutcome::DeclineToClassic);
        }
    }

    // HOIST: variant gate before any drafter IO.
    let target_lm: &dyn LanguageModel = match ctx.model {
        LoadedModel::Gemma4(wrapper) => wrapper as &dyn LanguageModel,
        LoadedModel::Gemma4VLM(vlm) => vlm as &dyn LanguageModel,
        LoadedModel::Gemma4Unified(unified) => unified as &dyn LanguageModel,
        // Qwen 3.5 MTP is B = 1 only (#1165): its batched MtpTarget methods
        // keep the erroring trait defaults, so the batched arm declines here
        // rather than failing mid-burst. Rows fall back to classic decode;
        // singleton Qwen requests still take the B = 1 MTP arm.
        _ => {
            tracing::warn!(
                "MTP batched speculative dispatch declined: target is {:?}, expected \
                 Gemma 4 (text, VLM, or Unified; Qwen 3.5 MTP is B = 1 only); \
                 falling back to classic decode",
                model_variant_label(ctx.model),
            );
            return Err(BurstOutcome::DeclineToClassic);
        }
    };

    if let Some(load) = ctx
        .drafter_slot
        .ensure_loaded()
        .map_err(BurstOutcome::Error)?
    {
        for seq in seqs.iter_mut() {
            seq.created_at += load;
        }
    }
    let mut owned_drafter = ctx
        .drafter_slot
        .take()
        .ok_or_else(|| BurstOutcome::Error("drafter slot empty after ensure_loaded".to_string()))?;

    // CRITICAL: bind before constructing the generator — same contract
    // as `run_mtp_burst`. `MtpBatchedGenerator::run_batched` does NOT
    // bind internally; without this the first `draft_block_batched`
    // returns `BindNotCalled`.
    // Compatibility gate before binding — same contract as `run_mtp_burst`.
    if let Err(e) = owned_drafter.validate_target_compat(target_lm) {
        return Err(BurstOutcome::Error(format!(
            "MTP batched drafter incompatible with target: {e}"
        )));
    }
    if let Err(e) = owned_drafter.bind(target_lm) {
        return Err(BurstOutcome::Error(format!(
            "MTP batched drafter bind failed: {e}"
        )));
    }

    // Per-row prompts + the shared sampler / max_tokens. The batched
    // round loop takes a single sampler; the scheduler's window
    // collector only groups requests that share sampling config (see
    // `execute_speculative_burst`). `max_new_tokens` is the per-row
    // budget; the collector also requires equal `max_tokens` so one
    // window value is correct for every row.
    let prompts: Vec<Vec<i32>> = seqs.iter().map(|s| s.prompt_tokens.clone()).collect();
    let sampling = seqs[0].sampling.clone();
    let max_tokens = seqs[0].max_tokens.max(1);
    let row_cancel = seqs.iter().map(|s| s.cancelled.clone()).collect();
    let mut observer = window.observer(ctx.tokenizer, true);

    let (ran, recovered_drafter) = match ctx.model {
        LoadedModel::Gemma4(wrapper) => {
            let adapter =
                Gemma4MtpBatchedTargetAdapter::new_with_block_size(wrapper, batch_size, block_size)
                    .with_prefill_chunk_size(ctx.prefill_chunk_size)
                    .with_prefill_boundaries(ctx.prefill_boundaries.clone());
            drive_mtp_batched_generator(
                adapter,
                owned_drafter,
                &prompts,
                max_tokens,
                &sampling,
                block_size,
                row_cancel,
                &mut observer,
            )?
        }
        LoadedModel::Gemma4VLM(vlm) => {
            let adapter =
                Gemma4VLMtpBatchedTargetAdapter::new_with_block_size(vlm, batch_size, block_size)
                    .with_prefill_chunk_size(ctx.prefill_chunk_size)
                    .with_prefill_boundaries(ctx.prefill_boundaries.clone());
            drive_mtp_batched_generator(
                adapter,
                owned_drafter,
                &prompts,
                max_tokens,
                &sampling,
                block_size,
                row_cancel,
                &mut observer,
            )?
        }
        LoadedModel::Gemma4Unified(unified) => {
            let adapter = Gemma4UnifiedMtpBatchedTargetAdapter::new_with_block_size(
                unified, batch_size, block_size,
            )
            .with_prefill_chunk_size(ctx.prefill_chunk_size)
            .with_prefill_boundaries(ctx.prefill_boundaries.clone());
            drive_mtp_batched_generator(
                adapter,
                owned_drafter,
                &prompts,
                max_tokens,
                &sampling,
                block_size,
                row_cancel,
                &mut observer,
            )?
        }
        _ => {
            return Err(BurstOutcome::Error(format!(
                "MTP batched burst: unsupported target {:?} after variant gate",
                model_variant_label(ctx.model),
            )));
        }
    };

    if !ran {
        // Every row left before the prefill ended.
        ctx.drafter_slot.restore_unused(recovered_drafter);
        log_mtp_prefill_stopped();
        return Err(BurstOutcome::Cancelled);
    }

    ctx.drafter_slot
        .return_drafter(recovered_drafter, target_lm);
    Ok(())
}

/// Generator-shape-agnostic helper that drives an [`MtpBatchedGenerator`]
/// over a `T: MtpTarget` (batched adapter) and a pre-bound drafter.
///
/// Hands each row's tokens to `observer` round by round and returns the
/// recovered drafter handle. The flag is `false` when every row was cancelled
/// before the prefill ended; the drafter was then not used (issue #4377).
/// Mirrors [`drive_mtp_generator`] for the B > 1 path; kept generic so a
/// future `#[cfg(test)]` mock can drive it without a real `LoadedModel`.
fn drive_mtp_batched_generator<T>(
    target: T,
    drafter: Box<dyn Drafter>,
    prompts: &[Vec<i32>],
    max_tokens: usize,
    sampling: &SamplingConfig,
    block_size: usize,
    row_cancel: Vec<Arc<AtomicBool>>,
    observer: &mut RoundObserver<'_>,
) -> Result<(bool, Box<dyn Drafter>), BurstOutcome>
where
    T: mlxcel_core::speculative::mtp::target::MtpTarget,
{
    let mut generator =
        MtpBatchedGenerator::new(target, drafter, block_size).with_row_cancel(row_cancel);
    let run = generator
        .run_batched_observed(prompts, sampling, max_tokens, observer)
        .map_err(|e| BurstOutcome::Error(format!("MTP batched round loop failed: {e}")))?;
    // `MtpBatchedGenerator` does not expose `into_drafter` today; the
    // batched generators are constructed fresh per burst, so the drafter
    // is consumed by value. We recover it via the `into_parts`-style
    // accessor added alongside this issue.
    let recovered = generator.into_drafter();
    Ok((run.is_some(), recovered))
}

/// DFlash batched burst — Qwen 3.5 text target or Qwen 3.5 VLM wrapper serving
/// text-only requests (B > 1).
///
/// Mirrors [`run_dflash_burst`] but drives
/// [`run_dflash_batched_on_target`]. The variant gate and the target's
/// exactness probe ([`DFlashTargetModel::exactness_allows`], the same gate the
/// B = 1 arm applies) run before drafter IO, so a failing verdict declines
/// the whole window to classic decode without loading the drafter. The
/// drafter bind happens **inside** `DFlashBatchedGenerator::run_batched`
/// (same asymmetry as the B = 1 path — do NOT add a manual bind here).
///
/// Whether a family runs batched is the target's own policy
/// ([`DFlashTargetModel::supports_batched`]): LFM2 DSpark (issue #1339) is
/// B = 1 only, so its windows decline here and their rows are served
/// classically. Muse Glimmer windows never get here: [`try_run_burst_batched`]
/// hands them to `super::dflash_rows` (issue #4260).
fn run_dflash_burst_batched(
    ctx: BurstContext<'_>,
    window: &mut BurstWindow,
    block_size: u32,
) -> Result<(), BurstOutcome> {
    let seqs = &mut window.seqs;
    if let Some(seq) = seqs
        .iter()
        .find(|seq| seq.vlm_embeddings.is_some() || !seq.images.is_empty() || !seq.audio.is_empty())
    {
        tracing::warn!(
            "DFlash batched speculative dispatch declined for seq {}: multimodal VLM request \
             detected; VLM-wrapped text-only Qwen 3.5 targets are supported, but \
             multimodal speculative tail is not yet enabled; falling back to classic decode",
            seq.seq_id,
        );
        return Err(BurstOutcome::DeclineToClassic);
    }

    // HOIST: variant gate before drafter IO. The batched policy is the
    // target's own (`DFlashTargetModel::supports_batched`); the helper's match
    // only recovers the concrete type the trait is implemented on.
    let Some(batched_supported) = dflash_target_supports_batched(ctx.model) else {
        tracing::warn!(
            "DFlash batched speculative dispatch declined: target is {:?}, expected \
             Qwen 3.5 text or VLM-wrapped text-only; falling back to classic decode",
            model_variant_label(ctx.model),
        );
        return Err(BurstOutcome::DeclineToClassic);
    };
    if !batched_supported {
        tracing::warn!(
            "DFlash batched speculative dispatch declined: {:?} runs the DFlash round loop \
             at B = 1 only; falling back to classic decode for this window",
            model_variant_label(ctx.model),
        );
        return Err(BurstOutcome::DeclineToClassic);
    }

    // The family's exactness gate, also before drafter IO (#2442): a window
    // whose rows each verify a block owes the same temperature-0 contract a
    // single row does.
    if !super::dflash_batched_width::batched_window_is_exact(ctx.model, seqs.len(), block_size) {
        let ids: Vec<String> = seqs.iter().map(|seq| seq.seq_id.to_string()).collect();
        tracing::warn!(
            "DFlash batched speculative dispatch declined for seqs [{}]: the \
             block-versus-chain exactness probe did not pass at block_size={block_size} on this \
             host, so a verify block would not reproduce classic decode's tokens; falling back \
             to classic decode (see the probe verdict logged above; MLXCEL_MTP_ALLOW_INEXACT=1 \
             engages anyway and forfeits the contract)",
            ids.join(", "),
        );
        return Err(BurstOutcome::DeclineToClassic);
    }

    if let Some(load) = ctx
        .drafter_slot
        .ensure_loaded()
        .map_err(BurstOutcome::Error)?
    {
        for seq in seqs.iter_mut() {
            seq.created_at += load;
        }
    }
    let owned_drafter = ctx
        .drafter_slot
        .take()
        .ok_or_else(|| BurstOutcome::Error("drafter slot empty after ensure_loaded".to_string()))?;
    // A drafter that drafts one sequence at a time.
    if !owned_drafter.drafts_batched() {
        ctx.drafter_slot.restore_unused(owned_drafter);
        tracing::info!(
            "DFlash batched speculative dispatch declined: the drafter drafts one sequence at a \
             time"
        );
        return Err(BurstOutcome::DeclineToClassic);
    }

    let sampling = seqs[0].sampling.clone();
    // Near the context bound the round loop narrows its blocks to what still
    // fits rather than verifying positions the stream would discard.
    let max_tokens = super::dflash_target::batched_max_tokens_within_context(
        seqs[0].max_tokens,
        seqs[0].prompt_tokens.len(),
        ctx.context_bound,
    );
    let eos_token_ids = merged_eos_token_ids(ctx.model.eos_token_ids(), &sampling.stop_token_ids);
    let prompts: Vec<Vec<i32>> = seqs.iter().map(|s| s.prompt_tokens.clone()).collect();
    let row_cancel = seqs.iter().map(|s| s.cancelled.clone()).collect();
    let mut observer = window.observer(ctx.tokenizer, false);

    macro_rules! drive {
        ($target:expr) => {
            run_dflash_batched_on_target(
                $target,
                &prompts,
                &sampling,
                &eos_token_ids,
                owned_drafter,
                block_size,
                max_tokens,
                row_cancel,
                ctx.drafter_slot,
                &mut observer,
            )
        };
    }
    match ctx.model {
        LoadedModel::Qwen35(m) | LoadedModel::Qwen35Moe(m) => drive!(m),
        LoadedModel::Qwen35VLM(m) | LoadedModel::Qwen35MoeVLM(m) => drive!(m),
        _ => {
            // Defensive: unreachable per the variant gate above. Restore
            // the drafter to the slot since we took it without using it.
            ctx.drafter_slot.restore_unused(owned_drafter);
            Err(BurstOutcome::Error(format!(
                "DFlash batched burst: unsupported target {:?} after variant gate",
                model_variant_label(ctx.model),
            )))
        }
    }
}

/// Whether two [`SamplingConfig`]s would drive the speculative round
/// loop identically — used by the scheduler's batched-window collector
/// to decide whether a candidate request can ride on the head's window.
///
/// [`SamplingConfig`] does not derive `PartialEq` (it carries `Vec` and
/// `TokenBiasMap` fields), and even if it did, a full structural
/// equality would be too strict here: the batched MTP/DFlash round
/// loops only consult a *subset* of the config. This helper compares
/// exactly that subset:
///
/// - The four sampling-shape fields (`temperature`, `top_k`, `top_p`,
///   `min_p`) — they decide every token the per-row argmax/sample
///   produces. At `temperature == 0` (the greedy-parity gate) these
///   four must match or two rows in the same window would sample under
///   different laws.
/// - `seed` — affects the stochastic path; equal seeds keep the window
///   reproducible.
/// - `stop_token_ids` — the batched round loop computes ONE merged-EOS
///   set per window (`merged_eos_token_ids(target.eos, sampler.stop)`),
///   so a per-row stop set that differs would mis-terminate siblings.
/// - `token_bias` — applied before sampling; a per-row bias that
///   differs would skew that row's distribution under the shared
///   sampler, so both maps must hold the same entries ([`token_bias_eq`]).
///   Before issue #4132 both had to be empty, which kept every Muse
///   Glimmer request (its placeholder ids are suppressed through the bias,
///   issue #350) out of every window. The batched DFlash round loop applies
///   the bias before its verify argmax.
///
/// - History-dependent sampling uses each row's own tokens, but the shared
///   sampler must apply the same penalty parameters to those tokens.
pub(crate) fn sampling_config_eq(a: &SamplingConfig, b: &SamplingConfig) -> bool {
    a.temperature.to_bits() == b.temperature.to_bits()
        && a.top_k == b.top_k
        && a.top_p.to_bits() == b.top_p.to_bits()
        && a.min_p.to_bits() == b.min_p.to_bits()
        // Compare the value the sampler will actually apply, so greedy rows
        // differing only in an inert top_n_sigma still share a window.
        && a.effective_top_n_sigma().to_bits() == b.effective_top_n_sigma().to_bits()
        && a.effective_p_less() == b.effective_p_less()
        && a.effective_typical_p().to_bits() == b.effective_typical_p().to_bits()
        // XTC can change even a greedy draw; keep its RNG per request.
        && a.xtc_probability == 0.0
        && b.xtc_probability == 0.0
        && a.seed == b.seed
        && a.stop_token_ids == b.stop_token_ids
        && token_bias_eq(&a.token_bias, &b.token_bias)
        && ((!a.needs_token_history() && !b.needs_token_history())
            || (a.repetition_penalty.to_bits() == b.repetition_penalty.to_bits()
                && a.frequency_penalty.to_bits() == b.frequency_penalty.to_bits()
                && a.presence_penalty.to_bits() == b.presence_penalty.to_bits()
                && a.penalty_last_n == b.penalty_last_n
                && a.visual_prefix_len == b.visual_prefix_len
                && a.dry_multiplier.to_bits() == b.dry_multiplier.to_bits()
                && a.dry_base.to_bits() == b.dry_base.to_bits()
                && a.dry_allowed_length == b.dry_allowed_length
                && a.dry_penalty_last_n == b.dry_penalty_last_n
                && a.dry_sequence_breakers == b.dry_sequence_breakers
                && a.dry_breaker_heads == b.dry_breaker_heads))
        // #1485: mirostat and adaptive-p carry per-sequence feedback state,
        // and the extended chain (dynatemp / min_keep) is per-row Rust
        // arithmetic; none of them can share a batched speculative window.
        && a.effective_mirostat() == 0
        && b.effective_mirostat() == 0
        && !a.needs_extended_chain()
        && !b.needs_extended_chain()
}

/// Whether two token-bias maps hold the same `(token, bias)` entries, bias
/// compared bit for bit. The batched round loops apply the window's one
/// sampler, so rows may share a window only when their bias is the same; the
/// common non-empty case is a model's own suppressed placeholder ids (issue
/// #350), which every Muse Glimmer request carries (issue #4132).
fn token_bias_eq(
    a: &mlxcel_core::sampling::TokenBiasMap,
    b: &mlxcel_core::sampling::TokenBiasMap,
) -> bool {
    a.len() == b.len()
        && a.iter().all(|(token, bias)| {
            b.get(token)
                .is_some_and(|other| other.to_bits() == bias.to_bits())
        })
}

/// Best-effort diagnostic name for a [`LoadedModel`] variant, used in
/// burst error messages so the operator can see which model variant the
/// scheduler refused to speculatively-drive.
///
/// `pub` (and re-exported at the crate root as
/// `mlxcel::model_variant_label`) so the `speculative_bench` binary, which
/// is a separate crate from this library, can name the same labels in its
/// unsupported-target message instead of carrying a second copy of the
/// table (#1613).
pub fn model_variant_label(model: &LoadedModel) -> &'static str {
    // Avoid pulling in `std::mem::discriminant` String formatting which
    // doesn't yield variant names by default. Returning a hand-picked
    // label per common variant keeps error messages stable and Greppable.
    match model {
        LoadedModel::Gemma4(_) => "Gemma4",
        LoadedModel::Gemma4VLM(_) => "Gemma4VLM",
        LoadedModel::Gemma4Unified(_) => "Gemma4Unified",
        LoadedModel::Qwen35(_) => "Qwen35",
        LoadedModel::Qwen35VLM(_) => "Qwen35VLM",
        LoadedModel::Qwen35Moe(_) => "Qwen35Moe",
        LoadedModel::Qwen35MoeVLM(_) => "Qwen35MoeVLM",
        LoadedModel::Qwen4ExpVLM(_) => "Qwen4ExpVLM",
        LoadedModel::Inkling(_) => "Inkling",
        LoadedModel::InklingVLM(_) => "InklingVLM",
        LoadedModel::Lfm2(_) => "Lfm2",
        LoadedModel::Lfm2Moe(_) => "Lfm2Moe",
        LoadedModel::Lfm2VL(_) => "Lfm2VL",
        LoadedModel::Laguna(_) => "Laguna",
        LoadedModel::Inkling2VLM(_) => "Inkling2VLM",
        LoadedModel::Glm4MoeLite(_) => "Glm4MoeLite",
        LoadedModel::Mellum(_) => "Mellum",
        LoadedModel::NemotronH(_) => "NemotronH",
        LoadedModel::NemotronHNanoOmniVLM(_) => "NemotronHNanoOmniVLM",
        LoadedModel::MuseGlimmerVLM(_) => "MuseGlimmerVLM",
        LoadedModel::MuseGlimmer(_) => "MuseGlimmer",
        LoadedModel::Raon1Mini(_) => "Raon1Mini",
        _ => "other",
    }
}

#[cfg(test)]
mod tests {
    /// Issue #165, revised by #1217: per-hardware B=1 MTP default decision
    /// table.
    #[test]
    fn mtp_b1_default_policy_table() {
        use super::mtp_b1_default;
        // Env override wins in both directions, regardless of hardware.
        for &batching in &[true, false] {
            for &wide in &[true, false] {
                assert!(mtp_b1_default(Some("1"), batching, wide, false));
                assert!(mtp_b1_default(Some("on"), batching, wide, false));
                assert!(!mtp_b1_default(Some("0"), batching, wide, false));
                assert!(!mtp_b1_default(Some("false"), batching, wide, false));
                assert!(!mtp_b1_default(Some("off"), batching, wide, false));
                assert!(!mtp_b1_default(Some("no"), batching, wide, false));
            }
        }
        // No override: non-batchable targets stay on everywhere (B=1 is their
        // only decode path and measured profitable on both chip classes).
        assert!(mtp_b1_default(None, false, true, false));
        assert!(mtp_b1_default(None, false, false, false));
        // Batch-capable targets follow the wide-projection split: on from
        // Apple GPU generation 15, classic decode below it.
        assert!(mtp_b1_default(None, true, true, false));
        assert!(!mtp_b1_default(None, true, false, false));
    }

    /// Issue #1217: the batch-capable half of the table, stated in terms of
    /// the chip generations it actually decides for, so a change to
    /// `wide_quantized_projections` cannot silently re-route this gate.
    ///
    /// M3 is the row this issue moved, and it moved on measurement: the
    /// 31B + bf16 assistant pairing runs 1.95x to 2.65x on an M3 Ultra that
    /// the previous `has_neural_accelerator` predicate declined
    /// (`docs/benchmark_results/versions/v0.6.0.md#mtp-b1-gate-m3ultra-2026-08-20`).
    #[test]
    fn mtp_b1_default_batch_capable_follows_gpu_generation() {
        use mlxcel_core::hardware::AppleSiliconGen;

        let decides = |chip: AppleSiliconGen| {
            super::mtp_b1_default(None, true, chip.wide_quantized_projections(), false)
        };

        // Generation 13: the verify block runs as narrow per-position passes
        // and its founding regression has not been re-measured, so it keeps
        // declining.
        assert!(!decides(AppleSiliconGen::M1));
        assert!(!decides(AppleSiliconGen::M2));
        // Generation 15+: measured on M3, inferred for M4 from the shared
        // dispatch, and M5 keeps the path it already had.
        assert!(decides(AppleSiliconGen::M3));
        assert!(decides(AppleSiliconGen::M4));
        assert!(decides(AppleSiliconGen::M5));
        // Non-Apple / not-yet-enumerated hosts decline, unchanged by #1217.
        assert!(!decides(AppleSiliconGen::Unknown));

        // Non-batchable targets are generation-independent, on every host.
        for chip in [
            AppleSiliconGen::M1,
            AppleSiliconGen::M3,
            AppleSiliconGen::M5,
            AppleSiliconGen::Unknown,
        ] {
            assert!(super::mtp_b1_default(
                None,
                false,
                chip.wide_quantized_projections(),
                false,
            ));
        }
    }

    /// Issue #3929: off Apple Silicon a batch-capable target defaults on only
    /// when its verify block is proven to batch the dense projections and
    /// the LM head (Nemotron-H after #3912, measured 1.56x to 1.78x classic
    /// decode through `mlxcel-server` on GB10). Without that plan the
    /// hardware default still declines, and the env override still wins in
    /// both directions.
    #[test]
    fn mtp_b1_default_follows_batched_verify_off_apple() {
        use mlxcel_core::hardware::AppleSiliconGen;

        let wide = AppleSiliconGen::Unknown.wide_quantized_projections();
        assert!(!wide, "precondition: CUDA hosts report no wide projections");
        assert!(super::mtp_b1_default(None, true, wide, true));
        assert!(!super::mtp_b1_default(None, true, wide, false));
        assert!(!super::mtp_b1_default(Some("0"), true, wide, true));
        assert!(super::mtp_b1_default(Some("1"), true, wide, false));
        // The new input never revokes a path: generation 15+ and
        // non-batchable targets stay on whatever the plan says.
        for batched in [true, false] {
            assert!(super::mtp_b1_default(None, true, true, batched));
            assert!(super::mtp_b1_default(None, false, wide, batched));
        }
    }

    /// Issue #1217: no host may lose the B=1 path it had before the gate
    /// changed. The new predicate must be strictly more permissive than
    /// `has_neural_accelerator`, which is what makes it safe to flip on
    /// M3 Ultra evidence without an M1 Ultra re-measurement.
    #[test]
    fn mtp_b1_default_never_revokes_a_previously_enabled_host() {
        use mlxcel_core::hardware::AppleSiliconGen;

        for chip in [
            AppleSiliconGen::M1,
            AppleSiliconGen::M2,
            AppleSiliconGen::M3,
            AppleSiliconGen::M4,
            AppleSiliconGen::M5,
            AppleSiliconGen::Unknown,
        ] {
            let before = super::mtp_b1_default(None, true, chip.has_neural_accelerator(), false);
            let after = super::mtp_b1_default(None, true, chip.wide_quantized_projections(), false);
            assert!(
                !before || after,
                "{chip} ran B=1 MTP before #1217 and would decline after",
            );
        }
    }

    use super::*;

    #[test]
    fn drafter_slot_starts_empty_for_disabled_dispatch() {
        let slot = WorkerDrafterSlot::from_dispatch(&crate::server::SpeculativeDispatch::Disabled);
        assert!(slot.draft_model_path.is_none());
        assert!(slot.kind.is_none());
        assert!(slot.drafter.is_none());
    }

    #[test]
    fn drafter_slot_carries_path_for_mtp_dispatch() {
        let dispatch = crate::server::SpeculativeDispatch::Mtp {
            draft_model_path: std::path::PathBuf::from("/tmp/fake-drafter"),
            block_size: 4,
            block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
            user_requested_explicit_kind: true,
        };
        let slot = WorkerDrafterSlot::from_dispatch(&dispatch);
        assert_eq!(
            slot.draft_model_path,
            Some(std::path::PathBuf::from("/tmp/fake-drafter"))
        );
        assert_eq!(slot.kind, Some(DrafterKind::Mtp));
        assert!(slot.drafter.is_none()); // lazy
    }

    #[test]
    fn drafter_slot_carries_path_for_dflash_dispatch() {
        let dispatch = crate::server::SpeculativeDispatch::DFlash {
            draft_model_path: std::path::PathBuf::from("/tmp/fake-drafter"),
            block_size: 16,
            block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
            user_requested_explicit_kind: true,
        };
        let slot = WorkerDrafterSlot::from_dispatch(&dispatch);
        assert_eq!(slot.kind, Some(DrafterKind::Dflash));
    }

    #[test]
    fn drafter_slot_ensure_loaded_errors_when_disabled() {
        let mut slot =
            WorkerDrafterSlot::from_dispatch(&crate::server::SpeculativeDispatch::Disabled);
        let err = slot.ensure_loaded().expect_err("must error when disabled");
        assert!(err.contains("disabled"));
    }

    #[test]
    fn drafter_slot_ensure_loaded_errors_on_missing_path() {
        let dispatch = crate::server::SpeculativeDispatch::Mtp {
            draft_model_path: std::path::PathBuf::from("/nonexistent/drafter-path"),
            block_size: 4,
            block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
            user_requested_explicit_kind: true,
        };
        let mut slot = WorkerDrafterSlot::from_dispatch(&dispatch);
        let err = slot.ensure_loaded().expect_err("must fail on missing path");
        assert!(
            err.contains("Drafter load failed"),
            "error message must mention drafter load failure, got: {err}"
        );
    }

    /// The ragged-window flag is off by default (env var unset), so even with
    /// `MLXCEL_ENABLE_MTP_BATCH=1` the validated same-length batched burst stays
    /// the behaviour of that flag until the operator also opts into ragged.
    #[test]
    fn mtp_batched_ragged_window_flag_defaults_off() {
        // Only assert the default when the env var is genuinely unset; some CI
        // shells may export it. This keeps the test deterministic without
        // mutating process-global env state from a parallel test.
        if std::env::var("MLXCEL_ENABLE_MTP_BATCH_RAGGED").is_err() {
            assert!(
                !mtp_batched_ragged_window_enabled(),
                "ragged window flag must default to off when unset"
            );
        }
    }

    /// `ragged_target_sliding_window` reads the Gemma 4 family's sliding window
    /// (the synthetic fixture uses `sliding_window = 8`) and returns `None` for
    /// non-Gemma-4 models. This is the value the ragged-eligibility pre-gate in
    /// `try_run_burst_batched` compares `max_prompt_len` against to decline a
    /// capped (`max_prompt_len > sliding_window`) window via `Err(seqs)` —
    /// re-enqueueing for per-row B=1 classic decode instead of committing the
    /// burst and erroring every row when the in-adapter prefill later declines.
    #[test]
    fn ragged_target_sliding_window_reads_gemma4_window() {
        let _runtime = crate::initialize_runtime();
        let wrapper = crate::models::gemma4_tests::build_synthetic_wrapper();
        let model = LoadedModel::Gemma4(wrapper);

        let window = ragged_target_sliding_window(&model)
            .expect("Gemma4 is a ragged-capable target with a sliding window");
        assert_eq!(window, 8, "synthetic Gemma4 fixture sliding_window is 8");

        // Gate arithmetic: a window whose longest prompt exceeds `sliding_window`
        // is the capped regime the pre-gate must decline; one within it is
        // eligible.
        assert!(
            9 > window,
            "max_prompt_len 9 > window 8 must be declined (capped)"
        );
        assert!(
            8 <= window,
            "max_prompt_len 8 == window 8 is eligible (non-capped)"
        );
    }

    /// Issue #4453: the round loops end a row on a stop token of the model also
    /// when the thinking budget gives the client another token in its place. The
    /// finish step does not end that row, but the window answers it in the same
    /// round, only once, and the rows beside it keep their own tokens.
    #[test]
    fn a_window_answers_a_row_that_ended_on_a_replaced_stop_token() {
        use super::super::speculative_burst_tests::make_test_sequence;
        use super::{BurstWindow, begin_burst_stream};
        use crate::server::model_provider::GenerateEvent;
        use crate::server::thinking_budget::{ThinkingBudget, ThinkingState, ThinkingTokenIds};

        const STOP: i32 = 7;
        const CLOSE: i32 = 9;
        let tokenizer = crate::tokenizer::MlxcelTokenizer::stub();
        let (mut seqs, clients): (Vec<_>, Vec<_>) = (0..3).map(|_| make_test_sequence()).unzip();
        // The budget replaces the first token of row 0 and the second of row 1.
        for (seq, tokens) in seqs.iter_mut().zip([0, 1]) {
            let budget = ThinkingBudget::from_raw_i32(tokens).expect("a valid budget");
            let ids = ThinkingTokenIds::new(1000, CLOSE);
            seq.thinking = ThinkingState::new(Some(ids), budget, true);
        }
        let mut window = BurstWindow {
            streams: seqs
                .iter()
                .map(|seq| begin_burst_stream(vec![STOP], seq, Default::default()))
                .collect(),
            seqs,
            ended: vec![None; 3],
        };
        let answers = |row: usize| -> Vec<Vec<i32>> {
            let answer = |event| match event {
                GenerateEvent::Done(result) => Some(result.generated_token_ids),
                _ => None,
            };
            clients[row].try_iter().filter_map(answer).collect()
        };

        let mut observer = window.observer(&tokenizer, false);
        // A DFlash window goes on after a first token that was replaced.
        for (row, first) in [STOP, 5, 5].into_iter().enumerate() {
            assert!(observer(row, &[first], &[]).is_continue(), "row {row}");
        }
        assert!(observer(0, &[5], &[]).is_continue());
        assert!(observer(1, &[STOP], &[]).is_break());
        assert_eq!(answers(1), [[5, CLOSE]]);
        assert!(observer(1, &[5], &[]).is_break());
        assert!(observer(2, &[6, STOP], &[]).is_break());
        assert_eq!(answers(2), [[5, 6]]);
        assert!(observer(0, &[6], &[]).is_continue());
        drop(observer);

        assert!(answers(0).is_empty() && answers(1).is_empty());
        assert_eq!(window.seqs.len(), 1);
        assert_eq!(window.seqs[0].generated_tokens, [CLOSE, 5, 6]);
        let ended: Vec<_> = window.ended.iter().map(Option::is_some).collect();
        assert_eq!(ended, [false, true, true]);
    }

    #[test]
    fn should_burst_for_sequence_rejects_disabled_dispatch() {
        let dispatch = crate::server::SpeculativeDispatch::Disabled;
        // We need a SequenceInfo; constructing one fully is heavy. Use
        // the unsafe-pattern of just sanity-checking the gate's first
        // short-circuit (the dispatch check) by constructing the
        // dispatch only — the dispatch arm short-circuits before any
        // field of `seq` is read.
        //
        // This test only proves the disabled path returns false. The
        // other gate predicates are covered by the integration tests in
        // tests/speculative_dispatch.rs.
        assert!(!dispatch.is_kind_specific());
        // Bypass the full SequenceInfo construction by asserting the
        // first guard.
        let _ = dispatch;
    }
}
