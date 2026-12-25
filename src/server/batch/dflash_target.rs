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

//! Target contract of the server-side DFlash bursts, and the generic drivers
//! that run on it (issue #1339).
//!
//! `DFlashGenerator` already accepts any
//! [`mlxcel_core::drafter::dflash::SpeculativeTarget`], but the server side
//! of a burst also has to allocate the target's heterogeneous cache vector,
//! read logits and captured hidden states off the target's own verify-output
//! type, and decide how much of the prompt's captured hidden the first draft
//! sees. [`DFlashTargetModel`] holds those, so most of what a family needs
//! lives in one `impl` block here:
//!
//! - Qwen 3.5 (DFlash): fresh `Qwen3NextCache`s, the last prompt position's
//!   hidden as the first draft input.
//! - LFM2 / LFM2.5 (DSpark): fresh `Lfm2LayerCache`s, EVERY prompt row as the
//!   first draft input (the drafter's own context cache holds the whole
//!   prompt), the block-versus-chain exactness probe as a gate, a
//!   drafter-family requirement (DSpark only), and B = 1 only.
//! - Qwen3 and Llama (DSpark, issue #3261): fresh FP16 `KVCache`s, every
//!   prompt row as the first draft input, the classic prefill partition, the
//!   exactness probe as a gate, no required drafter family (as on Qwen 3.5)
//!   but a tap-depth and vocabulary check of their own, and B = 1 only.
//! - Muse Glimmer (assistant, issue #1343): fresh `MuseCache`s with the
//!   sliding ones armed with a speculative buffer, the classic prefill
//!   partition (issue #4308), the newest prompt rows the drafter's window
//!   holds as the first draft input, the exactness probe as a gate, a
//!   drafter-family
//!   requirement (the Muse assistant only), and windows of rows that keep
//!   their own caches (issue #4260, `super::dflash_rows`) behind a per-row
//!   exactness probe (`MLXCEL_DFLASH_GLIMMER_BATCH=0` keeps B = 1). Since
//!   issue #4133 it also admits the `DFlash2DraftModel` drafters
//!   ([`DFlashTargetModel::also_admits_drafter_family`]), which run B = 1
//!   only (`Drafter::drafts_batched`).
//!
//! The `impl` is not the whole cost, and the count is worth stating plainly
//! before a fifth family is added. Each family also touches three match
//! arms in [`super::speculative_burst`], because the burst reaches the
//! target as a `LoadedModel` enum and only a match recovers the concrete
//! type the trait is implemented on: the exactness gate, the `drive!`
//! dispatch, and the batched variant gate. All three are uniform
//! one-liners that read their policy off this trait; the batched gate reads
//! [`DFlashTargetModel::supports_batched`], so no per-family policy lives
//! outside the trait any more. A fourth arm, `model_variant_label`, is the
//! pre-existing project-wide label table (#1613) and is not specific to
//! DFlash.
//!
//! The VLM wrappers of both families implement the trait by delegating to
//! their text backbone, which is what lets a text-only request against a
//! VLM checkpoint run the burst.
//!
//! What the trait deliberately does NOT carry: a per-round block-size
//! policy. That lives on the drafter, not the target: `DFlashGenerator`
//! reads `Drafter::configured_block_size` and
//! `Drafter::prefer_requested_block_size` and, for a drafter that declares
//! a depth below the requested width without insisting on it (the Muse
//! Glimmer assistant, issue #1343), runs the MTP loop's throughput
//! comparator between the two. The burst still hands in one `block_size`,
//! which is the ceiling.

#[cfg(test)]
use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use mlxcel_core::drafter::Drafter;
use mlxcel_core::drafter::DrafterKind;
use mlxcel_core::drafter::dflash::{DFlashBatchedGenerator, DFlashGenerator, SpeculativeTarget};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::generation_policy::seed_key_sequence_if_read;
#[cfg(test)]
use mlxcel_core::sampling::TokenLogprobData;
use mlxcel_core::speculative::mtp::target::every_row_cancelled;
use mlxcel_core::speculative::round_observer::RoundObserver;
use mlxcel_core::{MlxArray, UniquePtr};

use super::dflash_batched_width::batched_window_is_exact;
use super::speculative_burst::{BurstOutcome, WorkerDrafterSlot};
use crate::models::MuseGlimmerTextWrapper;
use crate::models::dense_speculative::DenseSpeculativeTarget;
use crate::server::model_provider::SpeculativeStats;

/// Uniform access to what the burst reads off a target's verify output.
///
/// Each family's `VerifyOut` is its own struct (Qwen's carries GDN
/// snapshots, LFM2's carries short-conv snapshots); the burst only ever
/// needs the logits and the captured hidden slabs.
pub(crate) trait DFlashVerifyOutput {
    /// `[B, L, vocab]` logits for every verify row.
    fn logits(&self) -> &MlxArray;
    /// One `[B, L, hidden]` slab per captured layer, in capture order.
    fn hidden_states(&self) -> &[UniquePtr<MlxArray>];
}

impl DFlashVerifyOutput for crate::models::qwen3_5::VerifyOutput {
    fn logits(&self) -> &MlxArray {
        self.logits
            .as_ref()
            .expect("verify logits must be non-null")
    }
    fn hidden_states(&self) -> &[UniquePtr<MlxArray>] {
        &self.hidden_states
    }
}

impl DFlashVerifyOutput for crate::models::lfm2::VerifyOutput {
    fn logits(&self) -> &MlxArray {
        self.logits
            .as_ref()
            .expect("verify logits must be non-null")
    }
    fn hidden_states(&self) -> &[UniquePtr<MlxArray>] {
        &self.hidden_states
    }
}

impl DFlashVerifyOutput for crate::models::dense_speculative::DenseVerifyOutput {
    fn logits(&self) -> &MlxArray {
        self.logits
            .as_ref()
            .expect("verify logits must be non-null")
    }
    fn hidden_states(&self) -> &[UniquePtr<MlxArray>] {
        &self.hidden_states
    }
}

impl DFlashVerifyOutput for crate::models::laguna_speculative::LagunaVerifyOutput {
    fn logits(&self) -> &MlxArray {
        self.logits
            .as_ref()
            .expect("verify logits must be non-null")
    }
    fn hidden_states(&self) -> &[UniquePtr<MlxArray>] {
        &self.hidden_states
    }
}

impl DFlashVerifyOutput for crate::models::inkling2::speculative::Inkling2VerifyOutput {
    fn logits(&self) -> &MlxArray {
        self.logits
            .as_ref()
            .expect("Inkling 2 verify output must carry logits")
    }

    fn hidden_states(&self) -> &[UniquePtr<MlxArray>] {
        &self.hidden_states
    }
}

impl DFlashVerifyOutput for crate::models::raon1_mini::speculative::Raon1MiniVerifyOutput {
    fn logits(&self) -> &MlxArray {
        &self.logits
    }
    fn hidden_states(&self) -> &[UniquePtr<MlxArray>] {
        &self.hidden_states
    }
}

impl DFlashVerifyOutput for crate::models::qwen4_exp::dflash::Qwen4ExpDFlashOutput {
    fn logits(&self) -> &MlxArray {
        &self.logits
    }
    fn hidden_states(&self) -> &[UniquePtr<MlxArray>] {
        &self.hidden_states
    }
}

impl DFlashVerifyOutput for crate::models::deepseek_v41::DeepSeekV41VerifyOutput {
    fn logits(&self) -> &MlxArray {
        &self.logits
    }
    fn hidden_states(&self) -> &[UniquePtr<MlxArray>] {
        &self.hidden_states
    }
}

impl DFlashVerifyOutput for crate::models::muse_glimmer::VerifyOutput {
    fn logits(&self) -> &MlxArray {
        self.logits
            .as_ref()
            .expect("verify logits must be non-null")
    }
    fn hidden_states(&self) -> &[UniquePtr<MlxArray>] {
        &self.hidden_states
    }
}

/// The DFlash-family drafters the round loop can be handed, as the target
/// gate tells them apart.
///
/// All three share [`DrafterKind::Dflash`], one loader and one round loop,
/// and differ in the target whose residual streams their `fc` projection was
/// trained on. The drafter cannot tell targets apart on its own (it sees a
/// [`LanguageModel`] with no architecture string), so the target names the
/// family it admits through [`DFlashTargetModel::required_drafter_family`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DFlashDrafterFamily {
    /// The Qwen 3.5 DFlash drafter.
    Dflash,
    /// A DSpark drafter on the DFlash backbone: the LFM2 / LFM2.5 ones (issue
    /// #1339) and the Red Hat Speculators and OpenBMB ones for dense Qwen3
    /// and Llama targets (issue #3261).
    DSpark,
    /// The Muse Glimmer assistant (issue #1343).
    MuseAssistant,
    /// The Poolside Laguna DFlash drafter (issue #1351).
    Laguna,
    /// The DSpark drafter bundled with an Inkling 2 checkpoint (issue #3374).
    Inkling2DSpark,
    /// The DSpark drafter bundled with a DeepSeek-V4.1 checkpoint (issue
    /// #3262).
    DeepseekV41DSpark,
    /// The Raon-1 mini DFlash2 drafter (issue #3436).
    RaonDFlash2,
    /// A DFlash2 drafter reading each tap layer's mixed hidden, the SpecForge
    /// Qwen4-35B-A3B one (issue #3771).
    MixedHiddenDFlash2,
}

impl DFlashDrafterFamily {
    /// Which family a loaded drafter is, read off its two self-reports.
    fn of(drafter: &dyn Drafter) -> Self {
        if drafter.is_inkling2_dspark() {
            Self::Inkling2DSpark
        } else if drafter.is_deepseek_v41_dspark() {
            Self::DeepseekV41DSpark
        } else if drafter.is_raon_dflash2() {
            Self::RaonDFlash2
        } else if drafter.is_mixed_hidden_dflash2() {
            Self::MixedHiddenDFlash2
        } else if drafter.is_dspark() {
            Self::DSpark
        } else if drafter.is_muse_assistant() {
            Self::MuseAssistant
        } else if drafter.is_laguna_dflash() {
            Self::Laguna
        } else {
            Self::Dflash
        }
    }
}

/// How much of the prompt's captured hidden the first draft round consumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FirstHiddenRows {
    /// Only the last prompt position (`[B, 1, dim]`). The Qwen 3.5 DFlash
    /// drafter starts its context cache from the bonus token onwards.
    LastPromptPosition,
    /// Every prompt row (`[B, S, dim]`). The LFM2 DSpark drafter appends the
    /// whole prompt to its context cache before its first proposal.
    EveryPromptRow,
}

/// Server-side target contract of the DFlash bursts.
///
/// `SpeculativeTarget` is what the round loop drives; this trait adds what
/// the burst around it needs. The associated-type bound lets the generic
/// drivers below read logits and hidden states without naming any family's
/// `VerifyOut`.
pub(crate) trait DFlashTargetModel:
    LanguageModel + SpeculativeTarget<VerifyOut: DFlashVerifyOutput>
{
    /// A fresh per-layer cache vector for one burst. Independent of the
    /// scheduler-owned per-sequence slots, which is why an adopted
    /// prompt-cache prefix declines to classic decode on this path.
    fn make_dflash_caches(&self) -> Vec<Self::Cache>;

    /// [`Self::make_dflash_caches`] for the burst of `seq_id`, for a target
    /// whose forward depends on per-sequence state the scheduler set at
    /// admission (Raon-1 mini's reasoning-effort alpha, issue #3436). The
    /// default ignores the id.
    fn make_dflash_caches_for(
        &self,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
    ) -> Vec<Self::Cache> {
        let _ = seq_id;
        self.make_dflash_caches()
    }

    /// Which prompt rows the first draft sees. Qwen 3.5 keeps the last
    /// position; DSpark wants every row.
    ///
    /// An associated function rather than a method: the policy is a
    /// property of the drafter family the target is paired with, not of a
    /// loaded instance, and taking no `self` is what lets the unit test
    /// below pin each family's answer without a checkpoint on disk.
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::LastPromptPosition
    }

    /// The burst's prompt prefill. `chunk` and `boundary` are the scheduler's
    /// classic partition of this prompt (`--prefill-chunk-size` and the
    /// prompt-cache snapshot splits), which a target whose drafter-on text
    /// must equal classic decode past one chunk mirrors (Inkling 2, issue
    /// #3410; Muse Glimmer, issue #4308). `context_rows` is the drafter's
    /// `Drafter::context_window`: Muse Glimmer captures only that many of the
    /// newest prompt rows; a target whose caches take
    /// [`Self::limit_prefill_capture`] got the same number there. The default
    /// prefills in one forward through
    /// `SpeculativeTarget::prefill_forward_with_capture_layers`.
    ///
    /// `None` means `cancel` was set before the last piece ran: `caches` then
    /// hold part of the prompt and the caller drops them. A target that
    /// prefills in pieces reads the flag before each one; the default reads it
    /// once, before its only forward.
    ///
    /// Used by: [`run_dflash_on_target`] and, per row of a window,
    /// `dflash_rows::run_dflash_rows_on_target`.
    #[allow(clippy::too_many_arguments)]
    fn prefill_burst(
        &self,
        prompt: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
        chunk: mlxcel_core::prefill_plan::PrefillChunk,
        boundary: mlxcel_core::prefill_plan::PrefillSplits,
        context_rows: Option<usize>,
        cancel: &AtomicBool,
    ) -> Option<Self::VerifyOut> {
        let _ = (chunk, boundary, context_rows);
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        Some(self.prefill_forward_with_capture_layers(prompt, caches, capture_layer_ids))
    }

    /// Hook for a target whose caches need arming for a multi-row verify
    /// (for example a rotating buffer sized to the block). No-op by
    /// default; runs on the fresh caches before the prefill.
    fn enable_speculative_buffers(&self, _caches: &mut [Self::Cache], _block_size: usize) {}

    /// Hook for a target that can capture only the newest `rows` prompt rows
    /// at prefill, for a drafter that keeps a bounded context window
    /// (`Drafter::context_window`, issue #3436). Runs on the fresh caches
    /// before the prefill; the burst then tells the drafter how many rows
    /// were left out. No-op by default (every row is captured).
    fn limit_prefill_capture(&self, _caches: &mut [Self::Cache], _rows: usize) {}

    /// Whether a `block_size`-row verify block is byte-identical to the
    /// single-token decode chain on this host, and the burst may therefore
    /// promise the temperature-0 contract. Every family with a server-side
    /// DFlash target now overrides this with the measured block-versus-chain
    /// probe; the permissive default remains only for a target that has not
    /// been measured yet, and issue #1935 is what a permissive default costs.
    fn exactness_allows(&self, _block_size: usize) -> bool {
        true
    }

    /// The one DFlash-family drafter this target can be driven by, or `None`
    /// when the target does not restrict the pairing.
    ///
    /// `Some(DSpark)` for LFM2 / LFM2.5 and `Some(MuseAssistant)` for Muse
    /// Glimmer: the only drafter published for each is its own, and any
    /// other DFlash-family drafter was trained on other residual streams.
    /// `Drafter::validate_target_compat` cannot catch that pairing on its own,
    /// because a plain DFlash drafter sees the target as a `LanguageModel` with
    /// no architecture string and accepts one whose sizes happen to fit; the
    /// target is the side that knows. An associated function
    /// for the same reason as `first_hidden_rows`: it is a property of the
    /// family, not of a loaded instance, so the test below can pin it without
    /// a checkpoint.
    ///
    /// Qwen 3.5 keeps the permissive default: the sizes the drafter checks tell
    /// its drafters apart.
    fn required_drafter_family() -> Option<DFlashDrafterFamily> {
        None
    }

    /// A second family the target admits beside
    /// [`Self::required_drafter_family`]: Muse Glimmer takes its assistant
    /// and, since issue #4133, the `DFlash2DraftModel` drafters, which report
    /// themselves as [`DFlashDrafterFamily::MixedHiddenDFlash2`] (one hidden
    /// row per tap layer); their own width checks refuse the `qwen4_exp` one.
    fn also_admits_drafter_family(family: DFlashDrafterFamily) -> bool {
        let _ = family;
        false
    }

    /// Why `drafter` cannot drive this target, from what the target itself
    /// knows (its depth and vocabulary), or `None` when it has no objection.
    ///
    /// The family gate above is a yes/no per family, and the drafter's own
    /// `validate_target_compat` allows a plain DFlash drafter another
    /// vocabulary size, for padding. A target that admits every DFlash-family
    /// drafter (Qwen3 and Llama, issue #3261) also requires the drafter's
    /// declared vocabulary to be its own, and every tap to be below its depth.
    /// The default has no objection, which keeps Qwen 3.5 and every
    /// single-family target exactly as they were.
    fn drafter_pairing_error(&self, _drafter: &dyn Drafter) -> Option<String> {
        None
    }

    /// Whether this family can be driven by the B > 1 batched burst.
    ///
    /// `true` for Qwen 3.5, whose target implements the per-row batched
    /// rollback and whose drafter drafts batched. `false` for LFM2 (its
    /// drafter has no batched draft and its short-conv state no per-row
    /// rollback). Muse Glimmer runs windows of rows that each keep their own
    /// caches (`super::dflash_rows`, issue #4260) unless
    /// `MLXCEL_DFLASH_GLIMMER_BATCH=0`. A `false` here keeps the scheduler
    /// from collecting a window, so a queued head runs the B = 1 burst
    /// (#2442), and a window that reaches the batched variant gate anyway
    /// declines to classic decode. An associated function for the same
    /// reason as `first_hidden_rows`.
    fn supports_batched() -> bool {
        true
    }

    /// The verify widths the B = 1 exactness gate measures for a burst at
    /// `block_size` (`dflash2` for a DFlash2 drafter, which verifies at the
    /// requested width alone). [`Self::b1_exact_widths`] hands the passing
    /// ones to the round loop, so a budget-narrowed width outside them
    /// finishes with classic steps (issue #4172). `None`, the default, keeps
    /// every width the loop picks.
    fn b1_probed_widths(block_size: usize, dflash2: bool) -> Option<Vec<usize>> {
        let _ = (block_size, dflash2);
        None
    }

    /// [`Self::b1_probed_widths`] for this loaded target: the list the burst
    /// hands the round loop. A target whose list names a width the burst can
    /// run without (Qwen4-Exp's narrower width, issue #4400) drops it here
    /// when its probe did not pass, so no listed width is unmeasured or
    /// inexact. The default is the family's list.
    ///
    /// Used by: [`run_dflash_on_target`] and, to probe the narrower width at
    /// startup, the Qwen4-Exp [`Self::exactness_allows`].
    fn b1_exact_widths(&self, block_size: usize, dflash2: bool) -> Option<Vec<usize>> {
        Self::b1_probed_widths(block_size, dflash2)
    }
}

impl DFlashTargetModel for crate::models::Qwen35Model {
    fn make_dflash_caches(&self) -> Vec<crate::models::qwen3_next::Qwen3NextCache> {
        self.make_speculative_caches()
    }
    fn exactness_allows(&self, block_size: usize) -> bool {
        self.dflash_exactness_allows(block_size)
    }
}

impl DFlashTargetModel for crate::vision::Qwen35VLModel {
    fn make_dflash_caches(&self) -> Vec<crate::models::qwen3_next::Qwen3NextCache> {
        self.text_model.make_speculative_caches()
    }
    fn exactness_allows(&self, block_size: usize) -> bool {
        self.text_model.dflash_exactness_allows(block_size)
    }
}

impl DFlashTargetModel for crate::models::Lfm2Model {
    fn make_dflash_caches(&self) -> Vec<crate::models::lfm2::Lfm2LayerCache> {
        self.make_speculative_caches()
    }
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::EveryPromptRow
    }
    fn exactness_allows(&self, block_size: usize) -> bool {
        self.dflash_exactness_allows(block_size)
    }
    fn required_drafter_family() -> Option<DFlashDrafterFamily> {
        Some(DFlashDrafterFamily::DSpark)
    }
    fn supports_batched() -> bool {
        false
    }
}

impl DFlashTargetModel for crate::vision::Lfm2VlModel {
    fn make_dflash_caches(&self) -> Vec<crate::models::lfm2::Lfm2LayerCache> {
        self.text_model.make_speculative_caches()
    }
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::EveryPromptRow
    }
    fn exactness_allows(&self, block_size: usize) -> bool {
        self.text_model.dflash_exactness_allows(block_size)
    }
    fn required_drafter_family() -> Option<DFlashDrafterFamily> {
        Some(DFlashDrafterFamily::DSpark)
    }
    fn supports_batched() -> bool {
        false
    }
}

/// Dense Qwen3 (issue #3261), driven by a DSpark drafter such as
/// `RedHatAI/Qwen3-4B-speculator.dspark`: fresh FP16 `KVCache`s, every prompt
/// row as the first draft input (the drafter keeps its own window of them),
/// the classic prefill partition, the measured block-versus-chain probe as
/// the gate, and B = 1 only. No required drafter family, as on Qwen 3.5; the
/// tap and vocabulary bounds are checked by `drafter_pairing_error` instead.
impl DFlashTargetModel for crate::models::Qwen3Model {
    fn make_dflash_caches(&self) -> Vec<mlxcel_core::layers::KVCache> {
        self.make_caches()
    }
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::EveryPromptRow
    }
    fn prefill_burst(
        &self,
        prompt: &MlxArray,
        caches: &mut [mlxcel_core::layers::KVCache],
        capture_layer_ids: &[usize],
        chunk: mlxcel_core::prefill_plan::PrefillChunk,
        boundary: mlxcel_core::prefill_plan::PrefillSplits,
        _context_rows: Option<usize>,
        cancel: &AtomicBool,
    ) -> Option<Self::VerifyOut> {
        crate::models::dense_speculative::prefill_planned(
            self,
            prompt,
            caches,
            capture_layer_ids,
            chunk,
            boundary,
            cancel,
        )
    }
    fn exactness_allows(&self, block_size: usize) -> bool {
        DenseSpeculativeTarget::dflash_exactness_allows(self, block_size)
    }
    fn drafter_pairing_error(&self, drafter: &dyn Drafter) -> Option<String> {
        DenseSpeculativeTarget::dflash_drafter_pairing_error(self, drafter)
    }
    fn supports_batched() -> bool {
        false
    }
}

/// Dense Llama (issue #3261), driven by a DSpark drafter such as
/// `openbmb/MiniCPM5-2B-DSpark` (MiniCPM5-2B is a `llama` checkpoint). Same
/// policy as the Qwen3 target above.
impl DFlashTargetModel for crate::models::Llama3Model {
    fn make_dflash_caches(&self) -> Vec<mlxcel_core::layers::KVCache> {
        self.make_caches()
    }
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::EveryPromptRow
    }
    fn prefill_burst(
        &self,
        prompt: &MlxArray,
        caches: &mut [mlxcel_core::layers::KVCache],
        capture_layer_ids: &[usize],
        chunk: mlxcel_core::prefill_plan::PrefillChunk,
        boundary: mlxcel_core::prefill_plan::PrefillSplits,
        _context_rows: Option<usize>,
        cancel: &AtomicBool,
    ) -> Option<Self::VerifyOut> {
        crate::models::dense_speculative::prefill_planned(
            self,
            prompt,
            caches,
            capture_layer_ids,
            chunk,
            boundary,
            cancel,
        )
    }
    fn exactness_allows(&self, block_size: usize) -> bool {
        DenseSpeculativeTarget::dflash_exactness_allows(self, block_size)
    }
    fn drafter_pairing_error(&self, drafter: &dyn Drafter) -> Option<String> {
        DenseSpeculativeTarget::dflash_drafter_pairing_error(self, drafter)
    }
    fn supports_batched() -> bool {
        false
    }
}

/// Muse Glimmer (issue #1343). The sliding caches are armed with
/// `clamp(block_size * 8, 32, 128)` rows of speculative slack so a verify
/// block appended across the ring boundary can be rewound, the prompt is
/// prefilled over classic decode's pieces, and the first draft sees the
/// newest prompt rows, as many as the drafter's context window holds.
impl DFlashTargetModel for MuseGlimmerTextWrapper {
    fn make_dflash_caches(&self) -> Vec<crate::models::muse_glimmer::MuseCache> {
        self.make_speculative_caches()
    }
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::EveryPromptRow
    }
    fn enable_speculative_buffers(
        &self,
        caches: &mut [crate::models::muse_glimmer::MuseCache],
        block_size: usize,
    ) {
        MuseGlimmerTextWrapper::enable_speculative_buffers(
            self,
            caches,
            crate::models::muse_glimmer::speculative_buffer_size(block_size),
        );
    }
    fn prefill_burst(
        &self,
        prompt: &MlxArray,
        caches: &mut [crate::models::muse_glimmer::MuseCache],
        capture_layer_ids: &[usize],
        chunk: mlxcel_core::prefill_plan::PrefillChunk,
        boundary: mlxcel_core::prefill_plan::PrefillSplits,
        context_rows: Option<usize>,
        cancel: &AtomicBool,
    ) -> Option<Self::VerifyOut> {
        self.prefill_speculative_planned(
            prompt,
            caches,
            capture_layer_ids,
            chunk,
            boundary,
            context_rows,
            cancel,
        )
    }
    fn exactness_allows(&self, block_size: usize) -> bool {
        self.dflash_exactness_allows_every_width(block_size)
    }
    fn required_drafter_family() -> Option<DFlashDrafterFamily> {
        Some(DFlashDrafterFamily::MuseAssistant)
    }
    fn also_admits_drafter_family(family: DFlashDrafterFamily) -> bool {
        family == DFlashDrafterFamily::MixedHiddenDFlash2
    }
    fn supports_batched() -> bool {
        crate::models::muse_glimmer::batched_dflash_enabled()
    }
    fn b1_probed_widths(block_size: usize, dflash2: bool) -> Option<Vec<usize>> {
        Some(if dflash2 {
            crate::models::muse_glimmer::dflash2_verify_widths(block_size)
        } else {
            crate::models::muse_glimmer::probed_verify_widths(block_size)
        })
    }
    /// The assistant's gate passes only when every listed width does. A
    /// DFlash2 drafter's gate measures the requested width, so its narrower
    /// CUDA width stays only when its own probe passed (issue #4419).
    fn b1_exact_widths(&self, block_size: usize, dflash2: bool) -> Option<Vec<usize>> {
        let listed = Self::b1_probed_widths(block_size, dflash2)?;
        Some(if dflash2 {
            exact_listed_widths(listed, block_size, |width| {
                self.dflash_exactness_allows(width)
            })
        } else {
            listed
        })
    }
}

/// Laguna (issue #1351). The sliding-window layers' rotating caches are armed
/// with `block_size` rows of speculative slack before the prefill so a verify
/// block is appended inside the temporal region and rolled back by a tail
/// trim; the first draft sees every prompt row (vLLM's Laguna DFlash proposer
/// hands the drafter the whole prompt, and the drafter keeps the newest
/// window of it). The exactness probe is the measured block-versus-chain
/// gate shared with LFM2 and Muse Glimmer.
impl DFlashTargetModel for crate::models::LagunaWrapper {
    fn make_dflash_caches(&self) -> Vec<crate::models::laguna_layers::LagunaCache> {
        self.model.make_caches()
    }
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::EveryPromptRow
    }
    fn enable_speculative_buffers(
        &self,
        caches: &mut [crate::models::laguna_layers::LagunaCache],
        block_size: usize,
    ) {
        crate::models::LagunaModel::enable_speculative_buffers(&self.model, caches, block_size);
    }
    fn exactness_allows(&self, block_size: usize) -> bool {
        self.model.dflash_exactness_allows(block_size)
    }
    fn required_drafter_family() -> Option<DFlashDrafterFamily> {
        Some(DFlashDrafterFamily::Laguna)
    }
    fn supports_batched() -> bool {
        false
    }
}

/// Raon-1 mini (issue #3436), driven by its DFlash2 drafter: every prompt row
/// seeds the drafter context, the burst caches carry the sequence's
/// reasoning-effort alpha, the width is gated by the exactness probe, and the
/// burst is B = 1 only.
impl DFlashTargetModel for crate::models::Raon1MiniModel {
    fn make_dflash_caches(
        &self,
    ) -> Vec<crate::models::raon1_mini::speculative::Raon1MiniSpecCache> {
        self.make_speculative_caches(None)
    }
    fn make_dflash_caches_for(
        &self,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
    ) -> Vec<crate::models::raon1_mini::speculative::Raon1MiniSpecCache> {
        self.make_speculative_caches(seq_id)
    }
    fn limit_prefill_capture(
        &self,
        caches: &mut [crate::models::raon1_mini::speculative::Raon1MiniSpecCache],
        rows: usize,
    ) {
        crate::models::Raon1MiniModel::limit_prefill_capture(self, caches, rows);
    }
    /// The classic partition of the prompt: Raon-1 mini's prefill splits at
    /// the prompt-cache snapshot boundaries (issue #3458), and drafted text
    /// must equal the text of that split prefill.
    fn prefill_burst(
        &self,
        prompt: &MlxArray,
        caches: &mut [crate::models::raon1_mini::speculative::Raon1MiniSpecCache],
        capture_layer_ids: &[usize],
        chunk: mlxcel_core::prefill_plan::PrefillChunk,
        boundary: mlxcel_core::prefill_plan::PrefillSplits,
        _context_rows: Option<usize>,
        cancel: &AtomicBool,
    ) -> Option<Self::VerifyOut> {
        self.prefill_speculative_planned(prompt, caches, capture_layer_ids, chunk, boundary, cancel)
    }
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::EveryPromptRow
    }
    fn exactness_allows(&self, block_size: usize) -> bool {
        self.dflash_exactness_allows(block_size)
    }
    fn required_drafter_family() -> Option<DFlashDrafterFamily> {
        Some(DFlashDrafterFamily::RaonDFlash2)
    }
    fn supports_batched() -> bool {
        false
    }
}

/// The narrower verify width the Qwen4-Exp width policy may step down to off
/// Metal (issue #4400).
const QWEN4_NARROW_VERIFY_WIDTH: usize = 2;

/// The widths of `listed` a burst whose gate passed at `requested` may
/// verify: `requested` itself and every other listed width `allows` passes,
/// so a narrower width whose own probe failed never reaches the round loop
/// (issue #4400).
///
/// Used by: the Qwen4-Exp, Inkling 2 and Muse Glimmer (DFlash2 drafter)
/// [`DFlashTargetModel::b1_exact_widths`].
pub(crate) fn exact_listed_widths(
    listed: Vec<usize>,
    requested: usize,
    mut allows: impl FnMut(usize) -> bool,
) -> Vec<usize> {
    listed
        .into_iter()
        .filter(|&width| width == requested || allows(width))
        .collect()
}

/// Qwen4-35B-A3B (`qwen4_moe` on the `qwen4_exp` path, issue #3771), driven
/// by a DFlash2 drafter that reads the mixed hidden of its tap layers. Both
/// checkpoints load as the VLM wrapper, which serves a text-only request
/// through its text backbone: every prompt row seeds the drafter context, the
/// prefill follows the classic partition, the width is gated by the MTP
/// block-versus-chain probe on every backend (the verify block is the MTP
/// verify forward plus side-branch captures), and the burst is B = 1 only.
impl DFlashTargetModel for crate::vision::Qwen4ExpVLModel {
    fn make_dflash_caches(&self) -> Vec<crate::models::qwen4_exp::dflash::Qwen4ExpDFlashCache> {
        self.text_model.make_dflash_caches()
    }
    fn limit_prefill_capture(
        &self,
        caches: &mut [crate::models::qwen4_exp::dflash::Qwen4ExpDFlashCache],
        rows: usize,
    ) {
        self.text_model.limit_dflash_prefill_capture(caches, rows);
    }
    fn prefill_burst(
        &self,
        prompt: &MlxArray,
        caches: &mut [crate::models::qwen4_exp::dflash::Qwen4ExpDFlashCache],
        capture_layer_ids: &[usize],
        chunk: mlxcel_core::prefill_plan::PrefillChunk,
        boundary: mlxcel_core::prefill_plan::PrefillSplits,
        _context_rows: Option<usize>,
        cancel: &AtomicBool,
    ) -> Option<Self::VerifyOut> {
        self.text_model
            .dflash_prefill(prompt, caches, capture_layer_ids, chunk, boundary, cancel)
    }
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::EveryPromptRow
    }
    fn exactness_allows(&self, block_size: usize) -> bool {
        // Every backend: the verify block is the MTP verify forward plus
        // side-branch tap captures, so the block-versus-chain probe decides
        // per width. The taps are collapsed in the verify block's
        // decode-equivalent form, which `dflash_verify_taps_match_chained_steps`
        // holds to the single-step captures bit for bit (#4291).
        let exact = self.text_model.mtp_exactness_allows(block_size);
        if exact {
            // Probe the narrower width the policy may step down to on the
            // first call, the startup warm in `with_mtp_policy`, so no
            // request pays for it (issue #4400; about 0.9 s on GB10). Later
            // calls read its memoized verdict. It does not gate the burst.
            let _ = self.b1_exact_widths(block_size, true);
        }
        exact
    }
    fn required_drafter_family() -> Option<DFlashDrafterFamily> {
        Some(DFlashDrafterFamily::MixedHiddenDFlash2)
    }
    fn supports_batched() -> bool {
        false
    }
    /// Off Metal the round loop verifies only probed widths, so a last round
    /// the token budget narrows below them finishes with classic steps
    /// instead of verifying a width the gate never measured there (issue
    /// #4291). The list is also what the acceptance-aware width policy
    /// chooses from (`SpeculativeTarget::adapts_over_probed_widths`): each
    /// round verifies one of these widths or takes a one-row classic step,
    /// whichever emits more tokens per measured millisecond. It holds the
    /// requested width and, below it, width 2 (issue #4400): on GB10 a
    /// width-2 round costs about 1.5 classic steps and a width-3 round about
    /// 1.9, so a round whose first draft lands and whose second does not
    /// pays at width 2 and not at width 3. Metal hands no list, so the policy
    /// stays off there and every width the loop picks verifies, as it has
    /// since #3771.
    fn b1_probed_widths(block_size: usize, _dflash2: bool) -> Option<Vec<usize>> {
        (!mlxcel_core::metal_is_available()).then(|| {
            if block_size > QWEN4_NARROW_VERIFY_WIDTH {
                vec![QWEN4_NARROW_VERIFY_WIDTH, block_size]
            } else {
                vec![block_size]
            }
        })
    }
    /// The narrower width stays only when its own probe passed; the requested
    /// width is the one `exactness_allows` gates the burst on. The shared gate
    /// logs a failing narrower probe as "MTP declined", so the first time that
    /// probe runs this says the burst still drafts at the requested width.
    fn b1_exact_widths(&self, block_size: usize, dflash2: bool) -> Option<Vec<usize>> {
        let listed = Self::b1_probed_widths(block_size, dflash2)?;
        Some(exact_listed_widths(listed, block_size, |width| {
            let first_probe = crate::models::speculative_exactness::cached_exactness_verdict(
                self.text_model.mtp_probe_key(width),
            )
            .is_none();
            let exact = self.text_model.mtp_exactness_allows(width);
            if !exact && first_probe {
                tracing::info!(
                    width,
                    block_size,
                    "Qwen4-Exp DFlash: the narrower verify width is not byte-identical to \
                     the single-token chain on this host, so the width policy leaves it out; \
                     the burst still verifies at block_size (the decline logged above is for \
                     this width only)"
                );
            }
            exact
        }))
    }
}

/// Inkling 2 (issue #3374), driven by the DSpark drafter bundled in its own
/// checkpoint: every prompt row seeds the drafter context, the block width is
/// gated by the exactness probe, and the burst is B = 1 only.
impl DFlashTargetModel for crate::vision::Inkling2VlModel {
    fn make_dflash_caches(&self) -> Vec<mlxcel_core::inkling_layer::InklingLayerCache> {
        self.text.make_speculative_caches()
    }
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::EveryPromptRow
    }
    fn prefill_burst(
        &self,
        prompt: &MlxArray,
        caches: &mut [mlxcel_core::inkling_layer::InklingLayerCache],
        capture_layer_ids: &[usize],
        chunk: mlxcel_core::prefill_plan::PrefillChunk,
        boundary: mlxcel_core::prefill_plan::PrefillSplits,
        _context_rows: Option<usize>,
        cancel: &AtomicBool,
    ) -> Option<Self::VerifyOut> {
        let suppressed = crate::models::inkling2::speculative::suppression_map(
            &LanguageModel::output_suppressed_token_ids(self),
        );
        self.text.prefill_speculative_planned(
            prompt,
            caches,
            capture_layer_ids,
            &suppressed,
            chunk,
            boundary,
            cancel,
        )
    }
    fn exactness_allows(&self, block_size: usize) -> bool {
        let exact = self.text.dflash_exactness_allows(block_size);
        if exact {
            // Probe the narrower CUDA widths on the first call, the startup
            // warm, so no request pays for them (issue #4419). They do not
            // gate the burst.
            let _ = self.b1_exact_widths(block_size, false);
        }
        exact
    }
    fn required_drafter_family() -> Option<DFlashDrafterFamily> {
        Some(DFlashDrafterFamily::Inkling2DSpark)
    }
    /// On CUDA the round loop verifies only probed widths: the requested one
    /// and the narrower [`CUDA_NARROW_VERIFY_WIDTHS`], which the width policy
    /// steps down to when the bundled drafter's 8 rows do not pay (issue
    /// #4419). Elsewhere no list: the Metal row kernel is exact at every
    /// width, and a host without it keeps the requested width as before.
    ///
    /// [`CUDA_NARROW_VERIFY_WIDTHS`]: crate::models::inkling2::speculative::CUDA_NARROW_VERIFY_WIDTHS
    fn b1_probed_widths(block_size: usize, _dflash2: bool) -> Option<Vec<usize>> {
        mlxcel_core::row_invariant::on_cuda().then(|| {
            let mut widths: Vec<usize> =
                crate::models::inkling2::speculative::CUDA_NARROW_VERIFY_WIDTHS
                    .into_iter()
                    .filter(|&width| width < block_size)
                    .collect();
            widths.push(block_size);
            widths
        })
    }
    /// A narrower width stays only when its own probe passed; the requested
    /// width is the one `exactness_allows` gates the burst on.
    fn b1_exact_widths(&self, block_size: usize, dflash2: bool) -> Option<Vec<usize>> {
        let listed = Self::b1_probed_widths(block_size, dflash2)?;
        Some(exact_listed_widths(listed, block_size, |width| {
            self.text.dflash_exactness_allows(width)
        }))
    }
    fn supports_batched() -> bool {
        false
    }
}

/// DeepSeek-V4.1 (issue #3262): fresh model-owned `V41LayerCache`s, every
/// prompt row as the first draft input, the bundled DSpark head only, and
/// B = 1 only. Verification replays each row as a classic decode step, so the
/// block-versus-chain exactness gate is true by construction.
impl DFlashTargetModel for crate::models::DeepSeekV41Model {
    fn make_dflash_caches(&self) -> Vec<crate::models::deepseek_v41::V41LayerCache> {
        self.make_speculative_caches()
    }
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::EveryPromptRow
    }
    fn exactness_allows(&self, _block_size: usize) -> bool {
        // `SpeculativeTarget::verify_forward_with_capture_layers` runs one
        // classic decode step per verify row, so the block is the chain.
        true
    }
    fn required_drafter_family() -> Option<DFlashDrafterFamily> {
        Some(DFlashDrafterFamily::DeepseekV41DSpark)
    }
    fn supports_batched() -> bool {
        false
    }
}

/// The VL wrapper serves a text-only request through its text decoder.
impl DFlashTargetModel for crate::vision::DeepSeekV41VlModel {
    fn make_dflash_caches(&self) -> Vec<crate::models::deepseek_v41::V41LayerCache> {
        self.text_model.make_speculative_caches()
    }
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::EveryPromptRow
    }
    fn exactness_allows(&self, _block_size: usize) -> bool {
        true
    }
    fn required_drafter_family() -> Option<DFlashDrafterFamily> {
        Some(DFlashDrafterFamily::DeepseekV41DSpark)
    }
    fn supports_batched() -> bool {
        false
    }
}

impl DFlashTargetModel for crate::vision::MuseGlimmerVlmModel {
    fn make_dflash_caches(&self) -> Vec<crate::models::muse_glimmer::MuseCache> {
        self.text.make_speculative_caches()
    }
    fn first_hidden_rows() -> FirstHiddenRows {
        FirstHiddenRows::EveryPromptRow
    }
    fn enable_speculative_buffers(
        &self,
        caches: &mut [crate::models::muse_glimmer::MuseCache],
        block_size: usize,
    ) {
        self.text.enable_speculative_buffers(
            caches,
            crate::models::muse_glimmer::speculative_buffer_size(block_size),
        );
    }
    fn prefill_burst(
        &self,
        prompt: &MlxArray,
        caches: &mut [crate::models::muse_glimmer::MuseCache],
        capture_layer_ids: &[usize],
        chunk: mlxcel_core::prefill_plan::PrefillChunk,
        boundary: mlxcel_core::prefill_plan::PrefillSplits,
        context_rows: Option<usize>,
        cancel: &AtomicBool,
    ) -> Option<Self::VerifyOut> {
        self.text.prefill_speculative_planned(
            prompt,
            caches,
            capture_layer_ids,
            chunk,
            boundary,
            context_rows,
            cancel,
        )
    }
    fn exactness_allows(&self, block_size: usize) -> bool {
        self.text.dflash_exactness_allows_every_width(block_size)
    }
    fn required_drafter_family() -> Option<DFlashDrafterFamily> {
        Some(DFlashDrafterFamily::MuseAssistant)
    }
    fn also_admits_drafter_family(family: DFlashDrafterFamily) -> bool {
        family == DFlashDrafterFamily::MixedHiddenDFlash2
    }
    fn supports_batched() -> bool {
        <MuseGlimmerTextWrapper as DFlashTargetModel>::supports_batched()
    }
    fn b1_probed_widths(block_size: usize, dflash2: bool) -> Option<Vec<usize>> {
        <MuseGlimmerTextWrapper as DFlashTargetModel>::b1_probed_widths(block_size, dflash2)
    }
    fn b1_exact_widths(&self, block_size: usize, dflash2: bool) -> Option<Vec<usize>> {
        self.text.b1_exact_widths(block_size, dflash2)
    }
}

/// Whether a queued window led by `head` would pass the batched burst's
/// gates before drafter IO: a target that runs batched, an exact width at two
/// rows ([`batched_window_is_exact`], from the verdicts the startup warm
/// memoized, never a probe on the worker), no adopted prefix, and none of the
/// drafter-specific sampler declines [`super::speculative_burst::dflash_burst_would_engage`]
/// applies. Two rows stand in for the window, whose size is known only once
/// it is collected; a larger window that fails its own probe declines to
/// classic decode there.
///
/// Used by: the scheduler's prefill routing
/// (`BatchScheduler::queued_head_takes_speculative_burst`).
pub(crate) fn batched_window_would_engage(
    model: &crate::LoadedModel,
    drafter_slot: &WorkerDrafterSlot,
    block_size: u32,
    head: &super::sequence::SequenceInfo,
) -> bool {
    head.prefill_start_offset == 0
        && super::speculative_burst::dflash_target_supports_batched(model) == Some(true)
        && slot_drafts_batched(drafter_slot)
        && batched_window_is_exact(model, 2, block_size)
        && !(drafter_slot.drafter_ref().is_some_and(|d| d.greedy_only())
            && !mlxcel_core::drafter::dflash::drafter::sampler_is_greedy(&head.sampling))
        && !(drafter_slot
            .drafter_ref()
            .is_some_and(|d| d.supports_sampled_verify())
            && !mlxcel_core::drafter::dflash::sampled_verify::sampled_verify_serves(&head.sampling))
}

/// Whether the slot's drafter serves a B > 1 window: the resident drafter's
/// [`Drafter::drafts_batched`], or, before the first load, whether the path
/// is a DFlash2 drafter (B = 1, issue #4133), so a Muse Glimmer head with one
/// runs its B = 1 burst rather than a window that would decline to classic.
pub(super) fn slot_drafts_batched(drafter_slot: &WorkerDrafterSlot) -> bool {
    match drafter_slot.drafter_ref() {
        Some(drafter) => drafter.drafts_batched(),
        None => !drafter_slot.is_dflash2_drafter(),
    }
}

/// Whether a DFlash window on `model` may mix prompt lengths and budgets: a
/// target whose rows keep their own caches (Muse Glimmer) with a drafter that
/// serves windows.
///
/// Used by: the scheduler's window collector.
pub(crate) fn row_window_serves(
    model: &crate::LoadedModel,
    drafter_slot: &WorkerDrafterSlot,
) -> bool {
    super::dflash_batched_width::row_window_target(model).is_some()
        && slot_drafts_batched(drafter_slot)
}

/// Prompt length every row window takes, whatever its head's length.
const ROW_WINDOW_SHORT_PROMPT: usize = 4096;

/// Whether a `prompt_len`-token request may join a row window led by a
/// `head_len`-token one. The rows are prefilled one after another before the
/// first shared round, so the head waits for every prompt that joins it: a
/// prompt longer than both the head's and [`ROW_WINDOW_SHORT_PROMPT`] stays
/// queued and leads the next burst, instead of holding a short request behind
/// a prefill it would not have waited for on its own.
///
/// Used by: the scheduler's window collector.
pub(crate) fn row_window_admits_prompt(head_len: usize, prompt_len: usize) -> bool {
    prompt_len <= head_len.max(ROW_WINDOW_SHORT_PROMPT)
}

/// The most new tokens a batched window may generate under the scheduler's
/// context bound: a row stops at the first token with
/// `prompt + generated + 1 >= bound`, so the round loop is told that count
/// and narrows its last blocks to fit instead of verifying positions the
/// stream would discard. Unbounded (or shifting) contexts keep `max_tokens`.
///
/// Used by: `speculative_burst::run_dflash_burst_batched` and
/// `dflash_rows::run_row_window`, per row.
pub(crate) fn batched_max_tokens_within_context(
    max_tokens: usize,
    prompt_len: usize,
    bound: super::finish::ContextBound,
) -> usize {
    match bound.max_kv_size {
        Some(max) if !bound.context_shift => max
            .saturating_sub(prompt_len + 1)
            .clamp(1, max_tokens.max(1)),
        _ => max_tokens.max(1),
    }
}

/// Concatenate the captured hidden slabs along the feature axis:
/// `[B, L, num_layers * hidden]`.
pub(super) fn concat_captured_hidden(slabs: &[UniquePtr<MlxArray>]) -> UniquePtr<MlxArray> {
    let refs: Vec<&MlxArray> = slabs
        .iter()
        .map(|slab| slab.as_ref().expect("hidden state must be non-null"))
        .collect();
    mlxcel_core::concatenate_many(&refs, -1)
}

/// [`required_family_pairing_error`] for target `T` and `drafter`, with the
/// target's second admitted family
/// ([`DFlashTargetModel::also_admits_drafter_family`]) let through.
///
/// Used by: [`run_dflash_on_target`], [`run_dflash_batched_on_target`].
pub(super) fn target_family_pairing_error<T: DFlashTargetModel>(
    drafter: &dyn Drafter,
) -> Option<String> {
    let family = DFlashDrafterFamily::of(drafter);
    if T::also_admits_drafter_family(family) {
        return None;
    }
    required_family_pairing_error(T::required_drafter_family(), family)
}

/// Whether a target that admits one drafter family got it, as the
/// operator-facing reason to decline.
///
/// `None` when the pairing is admissible (no requirement, or the drafter is
/// the required family). Takes the two decided facts rather than the target
/// and the drafter so both run arms and the unit test below share one
/// message per family.
///
/// Used by: [`run_dflash_on_target`], [`run_dflash_batched_on_target`].
fn required_family_pairing_error(
    required: Option<DFlashDrafterFamily>,
    actual: DFlashDrafterFamily,
) -> Option<String> {
    let required = required?;
    if required == actual {
        return None;
    }
    let got = match actual {
        DFlashDrafterFamily::Dflash => "a plain DFlash drafter",
        DFlashDrafterFamily::DSpark => "a DSpark drafter",
        DFlashDrafterFamily::MuseAssistant => "the Muse Glimmer assistant drafter",
        DFlashDrafterFamily::Laguna => "a Laguna DFlash drafter",
        DFlashDrafterFamily::Inkling2DSpark => "the DSpark drafter bundled with Inkling 2",
        DFlashDrafterFamily::DeepseekV41DSpark => "the DSpark drafter bundled with DeepSeek-V4.1",
        DFlashDrafterFamily::RaonDFlash2 => "the Raon-1 mini DFlash2 drafter",
        DFlashDrafterFamily::MixedHiddenDFlash2 => {
            "a DFlash2 drafter that reads one hidden row per tap layer (a qwen4_exp or Muse \
             Glimmer one)"
        }
    };
    Some(match required {
        DFlashDrafterFamily::DSpark => format!(
            "the target is an LFM2 / LFM2.5 checkpoint and the drafter passed to --model-draft is \
             {got}, not a DSpark one. An LFM2 target can only be paired with the LiquidAI \
             DSpark drafter published for that exact checkpoint (LFM2.5-2.6B with \
             LFM2.5-2.6B-DSpark, LFM2.5-8B-A1B with LFM2.5-8B-A1B-DSpark, and so on): another \
             drafter's fc projection reads the residual streams it was trained on, at a width \
             this target does not produce, and its mask token id indexes a different \
             vocabulary. Point --model-draft at the LFM2 DSpark drafter for this checkpoint \
             (a DSpark drafter published for a Qwen3 or Llama target is refused by the \
             drafter's own pairing gate), or drop it to serve this model with classic decode."
        ),
        DFlashDrafterFamily::MuseAssistant => format!(
            "the target is a Muse Glimmer checkpoint and the drafter passed to --model-draft is \
             {got}, not the Muse Glimmer assistant or a Muse Glimmer DFlash2 drafter. A Muse \
             Glimmer target can only be paired with meta-models/Muse-Glimmer-30B-assistant \
             (model_type muse_glimmer_assistant) or a DFlash2DraftModel drafter trained on it \
             (z-lab/Muse-Glimmer-30B-DFlash2, meta-models/Muse-Glimmer-1.5-30B-INT4-assistant): \
             another drafter's fc projection reads the residual streams it was trained on, at \
             a width this target does not produce, and its mask token id indexes a different \
             vocabulary. Point --model-draft at one of those, or drop it to serve this model \
             with classic decode."
        ),
        DFlashDrafterFamily::Laguna => format!(
            "the target is a Laguna checkpoint and the drafter passed to --model-draft is \
             {got}, not a Laguna DFlash one. A Laguna target can only be paired with the \
             Poolside DFlash speculator published for its release (Laguna-XS-2.1 with \
             Laguna-XS-2.1-DFlash, and so on): another drafter's fc projection reads the \
             residual streams it was trained on, at a width this target does not produce, \
             and its mask token id indexes a different vocabulary. Point --model-draft at a \
             Laguna DFlash drafter, or drop it to serve this model with classic decode."
        ),
        DFlashDrafterFamily::Inkling2DSpark => format!(
            "the target is an Inkling 2 checkpoint and the drafter passed to --model-draft is \
             {got}, not its bundled DSpark drafter. An Inkling 2 target drafts with the \
             mtp.safetensors shipped in its own checkpoint: pass the same directory to \
             --model-draft, or drop it to serve this model with classic decode."
        ),
        DFlashDrafterFamily::DeepseekV41DSpark => format!(
            "the target is a DeepSeek-V4.1 checkpoint and the drafter passed to --model-draft is \
             {got}, not its bundled DSpark drafter. A DeepSeek-V4.1 target drafts with the \
             mtp.{{0..num_nextn_predict_layers}}.markov_head.* stages shipped in its own \
             checkpoint: pass the same directory to --model-draft (or a split \
             deepseek_v41_dspark directory built from it), or drop it to serve this model with \
             classic decode."
        ),
        DFlashDrafterFamily::RaonDFlash2 => format!(
            "the target is a Raon-1 mini checkpoint and the drafter passed to --model-draft is \
             {got}, not KRAFTON/Raon-1-mini-dflash2. A Raon-1 mini target drafts with that \
             speculator only: another drafter's fc projection reads residual streams of a width \
             this target does not produce. Point --model-draft at Raon-1-mini-dflash2, or drop \
             it to serve this model with classic decode."
        ),
        DFlashDrafterFamily::MixedHiddenDFlash2 => format!(
            "the target is a Qwen4-35B-A3B (qwen4_moe) checkpoint and the drafter passed to \
             --model-draft is {got}, not a DFlash2 drafter that reads the mixed hidden of its \
             tap layers. A qwen4_exp target drafts with such a drafter only \
             (RadixArk/Qwen4-35B-A3B-Dflash2): another drafter's fc projection reads target \
             features of a width or kind this target does not produce. Point --model-draft at \
             that drafter, or drop it to serve this model with classic decode."
        ),
        DFlashDrafterFamily::Dflash => format!(
            "the target admits only the Qwen 3.5 DFlash drafter and the drafter passed to \
             --model-draft is {got}. Point --model-draft at a DFlash drafter, or drop it to \
             serve this model with classic decode."
        ),
    })
}

/// The prompt rows the first draft round consumes, per
/// [`DFlashTargetModel::first_hidden_rows`].
///
/// Takes the policy rather than the target so the two branches are
/// testable without a loaded checkpoint; the call sites read it off
/// [`DFlashTargetModel::first_hidden_rows`].
///
/// Takes `concatenated` BY VALUE, because the every-row policy wants exactly
/// the array it was handed. `mlxcel_core::copy` is a real MLX `Copy`
/// primitive rather than a handle clone, so returning a copy here allocated a
/// second full `[1, S, len(target_layer_ids) * hidden]` slab per request (168
/// MB at an 8k prompt on LFM2.5-2.6B, 671 MB at 32k) only to satisfy a
/// borrowed signature. Moving ownership in also ends the caller's retention
/// of the original across the whole round loop. The last-position arm slices,
/// and a slice holds its own reference to the input, so dropping the owner
/// here is safe on both arms.
fn first_hidden_for(
    rows: FirstHiddenRows,
    concatenated: UniquePtr<MlxArray>,
    last_pos: i32,
) -> UniquePtr<MlxArray> {
    match rows {
        FirstHiddenRows::EveryPromptRow => concatenated,
        FirstHiddenRows::LastPromptPosition => {
            let shape = mlxcel_core::array_shape(&concatenated);
            debug_assert_eq!(shape.len(), 3, "concatenated hidden must be 3-D");
            mlxcel_core::slice(
                &concatenated,
                &[0, last_pos, 0],
                &[shape[0], last_pos + 1, shape[2]],
            )
        }
    }
}

/// Prompt rows before the first row of `first_hidden`: nonzero only under
/// the every-row policy when the target captured just the newest rows of
/// the prompt ([`DFlashTargetModel::limit_prefill_capture`], issue #3436, or
/// `context_rows` of [`DFlashTargetModel::prefill_burst`]).
pub(super) fn first_context_start(
    rows: FirstHiddenRows,
    prompt_len: usize,
    first_hidden: &MlxArray,
) -> usize {
    match rows {
        FirstHiddenRows::EveryPromptRow => {
            let shape = mlxcel_core::array_shape(first_hidden);
            let captured = shape
                .get(shape.len().saturating_sub(2))
                .map_or(0, |&n| usize::try_from(n).unwrap_or(0));
            prompt_len.saturating_sub(captured)
        }
        FirstHiddenRows::LastPromptPosition => 0,
    }
}

/// DFlash B = 1 burst on any [`DFlashTargetModel`]: prefill through the
/// target's speculative verify hook, first-bonus and first-hidden
/// extraction, then `DFlashGenerator::run`.
///
/// `token_history` is the history-dependent-penalty context for the
/// first-bonus sample (repetition / frequency / presence / DRY); it is
/// forwarded to `sample_token_optimized` so a penalty-bearing request's first
/// bonus is byte-identical to the classic decode path. A drafter using
/// sampled verify also needs this history for its later verify rows.
///
/// `cancel` is checked once per round, and before each piece of the prefill
/// ([`DFlashTargetModel::prefill_burst`]), so a disconnected client's burst
/// stops occupying the worker thread.
/// `logprobs_config` controls per-token log-probability capture: the
/// first-bonus logprob is computed here from the same penalty-adjusted logits
/// the bonus was sampled from, and the round loop computes its tokens'.
///
/// `observer` receives the first bonus when the prefill ends and then each
/// round's tokens, and ends the run with its answer (issue #4403).
///
/// Returns the client-facing drafter acceptance counters (issue #1314), `None`
/// when the run executed no verify round.
///
/// **Drafter bind happens inside the round loop.** `DFlashGenerator::run`
/// binds and resets the drafter on every invocation; do not bind here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_dflash_on_target<T>(
    target: &T,
    prompt_tokens: &[i32],
    sampling: &SamplingConfig,
    token_history: &[i32],
    eos_token_ids: &[i32],
    owned_drafter: Box<dyn Drafter>,
    block_size: u32,
    max_tokens: usize,
    drafter_slot: &mut WorkerDrafterSlot,
    cancel: &AtomicBool,
    logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
    prefill_partition: (
        mlxcel_core::prefill_plan::PrefillChunk,
        mlxcel_core::prefill_plan::PrefillSplits,
    ),
    seq_id: Option<mlxcel_core::cache::SequenceId>,
    observer: &mut RoundObserver<'_>,
) -> Result<Option<SpeculativeStats>, BurstOutcome>
where
    T: DFlashTargetModel,
{
    // An empty prompt would make `last_pos` -1 and hand MLX a negative slice
    // start, which throws inside C++ and crosses the cxx bridge as a process
    // abort rather than a failed request. The scheduler does not produce one
    // today; this is here so it stays a request error if it ever does.
    if prompt_tokens.is_empty() {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(
            "DFlash speculative burst got an empty prompt; there is no last position to \
             sample the first bonus from"
                .to_string(),
        ));
    }

    // Fresh caches for this request; the scheduler-owned `sequence_state`
    // map is never touched, which is why `run_dflash_burst` declines an
    // adopted prompt-cache prefix (`prefill_start_offset > 0`) to classic
    // decode before reaching here.
    // Compatibility gate BEFORE the round loop binds. `DFlashGenerator::run`
    // binds internally, and a bind that succeeds on a mismatched pairing
    // fails later as a shape error deep inside the drafter forward: a DSpark
    // drafter borrows the target's embedding table as both its input
    // embedding and its LM head, and its Markov head is a transition table
    // over the target's vocabulary. A plain DFlash drafter of another width
    // would end the process in its `fc` product (issue #4061).
    if let Err(e) = owned_drafter.validate_target_compat(target as &dyn LanguageModel) {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(format!(
            "DFlash drafter incompatible with target: {e}"
        )));
    }
    // Family half of the same gate, which the drafter cannot decide on its
    // own: a plain DFlash drafter reads the target as a `LanguageModel`, sees
    // no architecture string, and returns `Ok` for an LFM2 or Muse target it
    // cannot run. Past this point the mismatch is an MLX shape throw inside
    // the drafter forward, and an MLX C++ exception crossing the cxx bridge
    // aborts the process rather than failing the request.
    if let Some(reason) = target_family_pairing_error::<T>(owned_drafter.as_ref()) {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(format!(
            "DFlash drafter incompatible with target: {reason}"
        )));
    }
    // The target's own numbers (issue #3261): a tap at or past its depth, or
    // a drafter vocabulary that is not its vocabulary. A no-op for every
    // target that names a required family or keeps the default.
    if let Some(reason) = target.drafter_pairing_error(owned_drafter.as_ref()) {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(format!(
            "DFlash drafter incompatible with target: {reason}"
        )));
    }

    let mut caches: Vec<T::Cache> = target.make_dflash_caches_for(seq_id);
    target.enable_speculative_buffers(&mut caches, block_size as usize);
    let context_rows = owned_drafter.context_window();
    if let Some(window) = context_rows {
        target.limit_prefill_capture(&mut caches, window);
    }

    // Prefill through the speculative verify hook, capturing the layers the
    // drafter checkpoint asks for (`target_layer_ids`).
    let capture_layer_ids = owned_drafter
        .dflash_target_layer_ids()
        .filter(|ids| !ids.is_empty())
        .map(<[usize]>::to_vec)
        .unwrap_or_else(|| target.capture_layer_ids().to_vec());
    let prompt_arr = mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let prefill_verify_start = Instant::now();
    let (chunk, boundary) = prefill_partition;
    let Some(verify_out) = target.prefill_burst(
        &prompt_arr,
        &mut caches,
        &capture_layer_ids,
        chunk,
        boundary,
        context_rows,
        cancel,
    ) else {
        // Ends as classic decode ends a request cancelled between two prefill
        // chunks: an error event, no token, and nothing for the prompt cache.
        drafter_slot.restore_unused(owned_drafter);
        tracing::info!("DFlash prefill stopped: request cancelled (client disconnected)");
        return Err(BurstOutcome::Cancelled);
    };
    let prefill_verify_ms = prefill_verify_start.elapsed().as_secs_f64() * 1000.0;

    // First bonus from the last-position logits, under the request's
    // sampler and penalty history so it matches the classic path's first
    // token byte for byte. Every token of the burst, this one first, takes one
    // draw from the global key sequence unless its noise is keyed (#4135), so
    // seeding it here, as `finish_prefill` does (#347), gives a seeded request
    // classic decode's draws (issue #4306). A request that takes no draw from it
    // leaves it to the rows that do (issue #4403).
    seed_key_sequence_if_read(sampling);
    let first_bonus_start = Instant::now();
    let last_pos = prompt_tokens.len() as i32 - 1;
    let logits = verify_out.logits();
    let logits_shape = mlxcel_core::array_shape(logits);
    let vocab = logits_shape[2];
    // The last logits row: every prompt row's for most targets, the last
    // row only for a target whose plain prefill computes just that one
    // (Raon-1 mini, issue #3436; Muse Glimmer, issue #4308).
    let last_row = logits_shape[1] - 1;
    let last_logits = mlxcel_core::slice(
        logits,
        &[0, last_row, 0],
        &[logits_shape[0], last_row + 1, vocab],
    );
    let (first_bonus_arr, first_bonus_adjusted_logits) =
        mlxcel_core::sampling::sample_token_optimized_at(
            &last_logits,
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

    // First draft input: the captured hidden concatenated along the feature
    // axis, then either the last prompt position or every prompt row.
    let first_hidden_start = Instant::now();
    let hidden_states = verify_out.hidden_states();
    if hidden_states.is_empty() {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(
            "DFlash prefill returned no captured hidden layers".to_string(),
        ));
    }
    let first_hidden = first_hidden_for(
        T::first_hidden_rows(),
        concat_captured_hidden(hidden_states),
        last_pos,
    );
    let first_context_start =
        first_context_start(T::first_hidden_rows(), prompt_tokens.len(), &first_hidden);
    let first_hidden_ms = first_hidden_start.elapsed().as_secs_f64() * 1000.0;

    // Release the prefill's rollback snapshots before the round loop starts.
    // They are sized by the PROMPT, not by a verify block (LFM2 keeps one
    // `[1, S, hidden]` gated conv input per short-conv layer, Qwen 3.5 its GDN
    // states), and nothing past this point reads them: a prefill is never
    // rolled back. Holding `verify_out` to end of scope would pin that for the
    // whole generation. The captured hidden slabs survive regardless, because
    // the lazy `first_hidden` graph references them.
    drop(verify_out);

    let first_logprob: &[_] = if logprobs_config.enabled {
        &[first_bonus_lp]
    } else {
        &[]
    };
    if observer(0, &[first_bonus], first_logprob).is_break() {
        // The request ended on its first token: no round to run.
        drafter_slot.restore_unused(owned_drafter);
        return Ok(None);
    }

    let mut generator = DFlashGenerator::new(
        owned_drafter,
        sampling.clone(),
        block_size,
        mlxcel_core::drafter::dflash::round_loop::DEFAULT_MASK_TOKEN_ID,
    );
    // A sampled verify row reads the history classic decode would (#3436).
    generator.set_token_history(token_history.to_vec());
    generator.set_prompt_len(prompt_tokens.len());
    generator.set_first_context_start(first_context_start);
    if let Some(widths) =
        target.b1_exact_widths(block_size as usize, drafter_slot.is_dflash2_drafter())
    {
        generator.set_probed_widths(widths);
    }
    let result = generator.run_observed(
        target,
        target as &dyn LanguageModel,
        &mut caches,
        first_bonus,
        first_hidden,
        eos_token_ids,
        max_tokens,
        cancel,
        logprobs_config,
        observer,
    );

    // Whatever the round loop's outcome, recover the drafter so the slot is
    // consistent for the next request.
    let recovered = generator.into_drafter();
    drafter_slot.return_drafter(recovered, target as &dyn LanguageModel);

    match result {
        Ok(output) => {
            let diagnostics = output.diagnostics.clone();
            // b10621 spec_decode_* Prometheus counters (#1440).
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
            // The per-round accept lengths, at `debug` because they are one
            // line per burst and only a parity investigation reads them. They
            // are what lets an in-process replay reproduce a served burst's
            // exact cache history (rewind depth per round) rather than a
            // synthetic accept cycle, which is the gap issue #1935's residual
            // divergence is being chased through.
            tracing::debug!(accept_lens = ?output.accept_lens, "DFlash accept lengths");
            // From the same diagnostics the log line reports. The kind is
            // `Dflash` for DSpark too: it is the DFlash round loop and dispatch
            // variant that served the request.
            Ok(SpeculativeStats::from_counts(
                DrafterKind::Dflash,
                diagnostics.rounds,
                diagnostics.proposed_tokens,
                diagnostics.accepted_tokens,
            ))
        }
        Err(e) => Err(BurstOutcome::Error(format!(
            "DFlash round loop failed: {e}"
        ))),
    }
}

/// DFlash batched burst (B > 1) on any [`DFlashTargetModel`]: `[B, L]`
/// prefill, per-row first-bonus and first-hidden extraction, then
/// `DFlashBatchedGenerator::run_batched_observed`.
///
/// Mirrors [`run_dflash_on_target`] for the B > 1 path. The prompts are
/// equal length (window-collector contract) so the `[B, L]` prefill is
/// byte-identical to B separate `[1, L]` prefills. The drafter binds inside
/// `run_batched`, as on the B = 1 path. `row_cancel` holds one flag per row,
/// or nothing when no row can be cancelled; when all of them are set before or
/// after the prefill forward, the run ends as [`BurstOutcome::Cancelled`].
/// `observer` receives each row's tokens as on the B = 1 path and ends rows with
/// its answer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_dflash_batched_on_target<T>(
    target: &T,
    prompts: &[Vec<i32>],
    sampling: &SamplingConfig,
    eos_token_ids: &[i32],
    owned_drafter: Box<dyn Drafter>,
    block_size: u32,
    max_tokens: usize,
    row_cancel: Vec<Arc<AtomicBool>>,
    drafter_slot: &mut WorkerDrafterSlot,
    observer: &mut RoundObserver<'_>,
) -> Result<(), BurstOutcome>
where
    T: DFlashTargetModel,
{
    // Same guard as the B = 1 arm, plus the empty window `prompts[0]` would
    // panic on. Neither is reachable from the scheduler today.
    let Some(first_prompt) = prompts.first().filter(|p| !p.is_empty()) else {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(
            "DFlash batched speculative burst got an empty window or an empty prompt".to_string(),
        ));
    };
    let batch_size = prompts.len();
    let prompt_len = first_prompt.len();

    // Compatibility gate BEFORE the round loop binds. `DFlashGenerator::run`
    // binds internally, and a bind that succeeds on a mismatched pairing
    // fails later as a shape error deep inside the drafter forward: a DSpark
    // drafter borrows the target's embedding table as both its input
    // embedding and its LM head, and its Markov head is a transition table
    // over the target's vocabulary. A plain DFlash drafter of another width
    // would end the process in its `fc` product (issue #4061).
    if let Err(e) = owned_drafter.validate_target_compat(target as &dyn LanguageModel) {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(format!(
            "DFlash drafter incompatible with target: {e}"
        )));
    }
    // Family half of the same gate, as on the B = 1 arm.
    if let Some(reason) = target_family_pairing_error::<T>(owned_drafter.as_ref()) {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(format!(
            "DFlash drafter incompatible with target: {reason}"
        )));
    }
    // And the target's own numbers, as on the B = 1 arm.
    if let Some(reason) = target.drafter_pairing_error(owned_drafter.as_ref()) {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(format!(
            "DFlash drafter incompatible with target: {reason}"
        )));
    }

    let capture_layer_ids = owned_drafter
        .dflash_target_layer_ids()
        .filter(|ids| !ids.is_empty())
        .map(<[usize]>::to_vec)
        .unwrap_or_else(|| target.capture_layer_ids().to_vec());
    let mut caches: Vec<T::Cache> = target.make_dflash_caches();
    target.enable_speculative_buffers(&mut caches, block_size as usize);
    let mut flat_prompt: Vec<i32> = Vec::with_capacity(batch_size * prompt_len);
    for row in prompts {
        flat_prompt.extend_from_slice(row);
    }
    let prompt_arr =
        mlxcel_core::from_slice_i32(&flat_prompt, &[batch_size as i32, prompt_len as i32]);
    // The whole window is one forward, so a window every client left can end
    // only before and after it (issue #4403). It ends as cancelled, not back to
    // classic decode, which would prefill the same prompts again.
    let every_client_left = |slot: &mut WorkerDrafterSlot, drafter: Box<dyn Drafter>| {
        slot.restore_unused(drafter);
        tracing::info!("DFlash window stopped at its prefill: every request was cancelled");
        BurstOutcome::Cancelled
    };
    if every_row_cancelled(&row_cancel) {
        return Err(every_client_left(drafter_slot, owned_drafter));
    }
    let verify_out =
        target.prefill_forward_with_capture_layers(&prompt_arr, &mut caches, &capture_layer_ids);

    // Per-row first bonus from the last prompt position's logits row, the one
    // the row's own B = 1 burst takes (issue #4356).
    let logits = verify_out.logits();
    let logits_shape = mlxcel_core::array_shape(logits);
    let last_pos = prompt_len as i32 - 1;
    let last_row = logits_shape[1] - 1;
    let vocab = logits_shape[2];
    let last_logits = mlxcel_core::slice(
        logits,
        &[0, last_row, 0],
        &[logits_shape[0], last_row + 1, vocab],
    );
    // MLX is lazy: this is where the forward runs, as the sampler's read would
    // make it do.
    mlxcel_core::eval(&last_logits);
    if every_row_cancelled(&row_cancel) {
        return Err(every_client_left(drafter_slot, owned_drafter));
    }
    let first_bonus_per_row =
        mlxcel_core::sampling::sample_seed_rows_alone(&last_logits, sampling, prompts);

    let hidden_states = verify_out.hidden_states();
    if hidden_states.is_empty() {
        drafter_slot.restore_unused(owned_drafter);
        return Err(BurstOutcome::Error(
            "DFlash batched prefill returned no captured hidden layers".to_string(),
        ));
    }
    let first_hidden = first_hidden_for(
        T::first_hidden_rows(),
        concat_captured_hidden(hidden_states),
        last_pos,
    );
    // Same reason as the B = 1 arm: the prefill's rollback snapshots are
    // prompt-sized and a prefill is never rolled back.
    drop(verify_out);

    // A client that left during the prefill is sent no token, as in the batched
    // MTP loop: its row ends without one, which the caller reports as cancelled.
    let ended: Vec<bool> = first_bonus_per_row
        .iter()
        .enumerate()
        .map(|(row, &first)| {
            let left = row_cancel.get(row);
            left.is_some_and(|left| left.load(Ordering::Relaxed))
                || observer(row, &[first], &[]).is_break()
        })
        .collect();
    if ended.iter().all(|&ended| ended) {
        drafter_slot.restore_unused(owned_drafter);
        return Ok(());
    }

    let mut generator = DFlashBatchedGenerator::new(
        owned_drafter,
        sampling.clone(),
        block_size,
        mlxcel_core::drafter::dflash::round_loop::DEFAULT_MASK_TOKEN_ID,
    )
    .with_row_cancel(row_cancel)
    .with_ended_rows(ended);
    let run = generator.run_batched_observed(
        target,
        target as &dyn LanguageModel,
        &mut caches,
        &first_bonus_per_row,
        first_hidden,
        eos_token_ids,
        max_tokens,
        prompts,
        observer,
    );

    let recovered = generator.into_drafter();
    drafter_slot.return_drafter(recovered, target as &dyn LanguageModel);

    match run {
        Ok(output) => {
            debug_assert_eq!(output.tokens.len(), batch_size);
            let rounds = output.accept_lens.first().map_or(0, Vec::len);
            let committed: u32 = output.committed_accept_lens.iter().flatten().sum();
            tracing::info!(
                batch_size,
                block_size,
                rounds,
                clamped_rounds = output.clamped_rounds,
                emitted_tokens = output.stats.generated_tokens,
                committed_accepts = committed,
                decode_ms = output.stats.decode_time_ms,
                "DFlash batched diagnostics"
            );
            tracing::debug!(
                batch_size,
                rounds,
                clamped_rounds = output.clamped_rounds,
                accept_lens = ?output.accept_lens,
                committed_accept_lens = ?output.committed_accept_lens,
                "DFlash batched burst accept lengths (walk vs committed under the active accept policy; \
                 clamped_rounds is non-zero only on the uniform-clamp arm)"
            );
            Ok(())
        }
        Err(e) => Err(BurstOutcome::Error(format!(
            "DFlash batched round loop failed: {e}"
        ))),
    }
}

/// An observer that ends no row and adds row `r`'s tokens to `rows[r]`.
#[cfg(test)]
pub(crate) fn collect_rows(
    rows: &mut Vec<Vec<i32>>,
) -> impl FnMut(usize, &[i32], &[Option<TokenLogprobData>]) -> ControlFlow<()> + '_ {
    |row, tokens, _| {
        if rows.len() <= row {
            rows.resize(row + 1, Vec::new());
        }
        rows[row].extend(tokens);
        ControlFlow::Continue(())
    }
}

#[cfg(test)]
#[path = "dflash_prefill_tests.rs"]
mod prefill_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #4419: on CUDA an Inkling 2 burst hands the round loop the
    /// requested width and the narrower widths the gate probes below it;
    /// elsewhere no list, so Metal's every-width policy and a host without
    /// the row kernel are unchanged.
    #[test]
    fn inkling2_probed_widths_are_listed_on_cuda_only() {
        type Target = crate::vision::Inkling2VlModel;
        let widths = |block| <Target as DFlashTargetModel>::b1_probed_widths(block, false);
        if mlxcel_core::row_invariant::on_cuda() {
            assert_eq!(widths(8), Some(vec![2, 4, 8]));
            assert_eq!(widths(4), Some(vec![2, 4]));
            assert_eq!(widths(2), Some(vec![2]));
        } else {
            assert_eq!(widths(8), None);
        }
    }

    /// Issue #4419: the Glimmer targets list the DFlash2 widths the gate
    /// measures, and the assistant's list is unchanged.
    #[test]
    fn glimmer_probed_widths_follow_the_drafter() {
        type Target = MuseGlimmerTextWrapper;
        let widths =
            |block, dflash2| <Target as DFlashTargetModel>::b1_probed_widths(block, dflash2);
        assert_eq!(
            widths(8, true),
            Some(crate::models::muse_glimmer::dflash2_verify_widths(8))
        );
        assert_eq!(widths(16, false), Some(vec![4, 16]));
    }

    /// The one policy split this trait exists to carry (issue #1339): a Qwen
    /// 3.5 DFlash drafter starts from the last prompt position, an LFM2
    /// DSpark drafter from the whole prompt. Both branches of
    /// [`first_hidden_for`] run here, because feeding a DSpark drafter one
    /// row instead of the prompt is not a shape error anywhere: it silently
    /// leaves the drafter's context cache holding one row and degrades
    /// acceptance.
    #[test]
    fn first_hidden_for_slices_only_under_the_last_position_policy() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let _runtime = crate::initialize_runtime();
        // `[1, 4, 6]`: four prompt rows of six features.
        let values: Vec<f32> = (0..24).map(|v| v as f32).collect();
        let last_pos = 3;

        let whole = first_hidden_for(
            FirstHiddenRows::EveryPromptRow,
            mlxcel_core::from_slice_f32(&values, &[1, 4, 6]),
            last_pos,
        );
        assert_eq!(mlxcel_core::array_shape(&whole), vec![1, 4, 6]);
        assert_eq!(mlxcel_core::utils::array_to_vec_f32(&whole), values);

        let last = first_hidden_for(
            FirstHiddenRows::LastPromptPosition,
            mlxcel_core::from_slice_f32(&values, &[1, 4, 6]),
            last_pos,
        );
        assert_eq!(mlxcel_core::array_shape(&last), vec![1, 1, 6]);
        assert_eq!(
            mlxcel_core::utils::array_to_vec_f32(&last),
            vec![18.0, 19.0, 20.0, 21.0, 22.0, 23.0]
        );
    }

    /// The drafter skips exactly the prompt rows a limited prefill did not
    /// capture, and nothing under the last-position policy (issue #3436).
    #[test]
    fn first_context_start_counts_the_uncaptured_prompt_rows() {
        let _runtime = crate::initialize_runtime();
        let tail = mlxcel_core::zeros(&[1, 3, 6], mlxcel_core::dtype::FLOAT32);
        assert_eq!(
            first_context_start(FirstHiddenRows::EveryPromptRow, 10, &tail),
            7
        );
        assert_eq!(
            first_context_start(FirstHiddenRows::EveryPromptRow, 3, &tail),
            0
        );
        let last = mlxcel_core::zeros(&[1, 1, 6], mlxcel_core::dtype::FLOAT32);
        assert_eq!(
            first_context_start(FirstHiddenRows::LastPromptPosition, 10, &last),
            0
        );
    }

    /// A target that admits one drafter family declines every other by
    /// name, before any forward (issues #1339 and #1343). Both facts the
    /// decision reads are pinned: the family policy each `DFlashTargetModel`
    /// impl declares, and the message the run arms return for an
    /// inadmissible combination. The drafter's own `validate_target_compat`
    /// compares sizes and knows no family.
    #[test]
    fn a_restricted_target_declines_every_other_drafter_family() {
        use DFlashDrafterFamily::{DSpark, Dflash, Laguna, MuseAssistant};
        assert_eq!(
            <crate::models::Lfm2Model as DFlashTargetModel>::required_drafter_family(),
            Some(DSpark)
        );
        assert_eq!(
            <crate::vision::Lfm2VlModel as DFlashTargetModel>::required_drafter_family(),
            Some(DSpark)
        );
        assert_eq!(
            <crate::models::MuseGlimmerTextWrapper as DFlashTargetModel>::required_drafter_family(),
            Some(MuseAssistant)
        );
        assert_eq!(
            <crate::vision::MuseGlimmerVlmModel as DFlashTargetModel>::required_drafter_family(),
            Some(MuseAssistant)
        );
        assert_eq!(
            <crate::models::LagunaWrapper as DFlashTargetModel>::required_drafter_family(),
            Some(Laguna)
        );
        assert_eq!(
            <crate::models::Qwen35Model as DFlashTargetModel>::required_drafter_family(),
            None
        );
        assert_eq!(
            <crate::vision::Qwen35VLModel as DFlashTargetModel>::required_drafter_family(),
            None
        );

        let reason = required_family_pairing_error(Some(DSpark), Dflash)
            .expect("an LFM2 target with a plain DFlash drafter must decline");
        assert!(reason.contains("DSpark"), "{reason}");
        assert!(reason.contains("--model-draft"), "{reason}");

        let reason = required_family_pairing_error(Some(MuseAssistant), Dflash)
            .expect("a Muse target with a plain DFlash drafter must decline");
        assert!(reason.contains("Muse Glimmer assistant"), "{reason}");
        assert!(reason.contains("plain DFlash drafter"), "{reason}");
        let reason = required_family_pairing_error(Some(MuseAssistant), DSpark)
            .expect("a Muse target with a DSpark drafter must decline");
        assert!(reason.contains("DSpark drafter"), "{reason}");
        let reason = required_family_pairing_error(Some(DSpark), MuseAssistant)
            .expect("an LFM2 target with the Muse assistant must decline");
        assert!(reason.contains("Muse Glimmer assistant"), "{reason}");
        let reason = required_family_pairing_error(Some(Laguna), Dflash)
            .expect("a Laguna target with a plain DFlash drafter must decline");
        assert!(reason.contains("Laguna DFlash"), "{reason}");
        assert!(reason.contains("plain DFlash drafter"), "{reason}");
        let reason = required_family_pairing_error(Some(DSpark), Laguna)
            .expect("an LFM2 target with a Laguna drafter must decline");
        assert!(reason.contains("Laguna DFlash drafter"), "{reason}");

        for family in [Dflash, DSpark, MuseAssistant, Laguna] {
            assert!(
                required_family_pairing_error(Some(family), family).is_none(),
                "the published pairing must be admitted: {family:?}"
            );
            assert!(
                required_family_pairing_error(None, family).is_none(),
                "the Qwen 3.5 DFlash pairing must be untouched by this gate: {family:?}"
            );
        }
    }

    /// Issue #3771: a Qwen4-35B-A3B target admits only a mixed-hidden DFlash2
    /// drafter and a Raon-1 mini target only the stream-layout one; neither
    /// admits the other, though both are `DFlash2DraftModel` checkpoints.
    #[test]
    fn qwen4_and_raon_targets_decline_each_others_dflash2_drafter() {
        use DFlashDrafterFamily::{Dflash, MixedHiddenDFlash2, RaonDFlash2};
        assert_eq!(
            <crate::vision::Qwen4ExpVLModel as DFlashTargetModel>::required_drafter_family(),
            Some(MixedHiddenDFlash2)
        );
        assert_eq!(
            <crate::vision::Qwen4ExpVLModel as DFlashTargetModel>::first_hidden_rows(),
            FirstHiddenRows::EveryPromptRow
        );
        assert!(!<crate::vision::Qwen4ExpVLModel as DFlashTargetModel>::supports_batched());
        assert_eq!(
            <crate::models::Raon1MiniModel as DFlashTargetModel>::required_drafter_family(),
            Some(RaonDFlash2)
        );

        let reason = required_family_pairing_error(Some(MixedHiddenDFlash2), RaonDFlash2)
            .expect("a qwen4_exp target with the Raon drafter must decline");
        assert!(reason.contains("Qwen4-35B-A3B"), "{reason}");
        assert!(reason.contains("Raon-1 mini DFlash2 drafter"), "{reason}");
        let reason = required_family_pairing_error(Some(MixedHiddenDFlash2), Dflash)
            .expect("a qwen4_exp target with a plain DFlash drafter must decline");
        assert!(reason.contains("plain DFlash drafter"), "{reason}");
        let reason = required_family_pairing_error(Some(RaonDFlash2), MixedHiddenDFlash2)
            .expect("a Raon target with the qwen4_exp drafter must decline");
        assert!(reason.contains("one hidden row per tap layer"), "{reason}");
        assert!(
            required_family_pairing_error(Some(MixedHiddenDFlash2), MixedHiddenDFlash2).is_none()
        );
    }

    /// Issue #4133: both Muse Glimmer targets admit their assistant and the
    /// DFlash2 drafters (which report the one-row-per-tap family), and still
    /// decline every other family by name. A Raon target does not take the
    /// second family.
    #[test]
    fn muse_glimmer_targets_admit_the_dflash2_drafters_too() {
        use DFlashDrafterFamily::{DSpark, Dflash, MixedHiddenDFlash2, MuseAssistant, RaonDFlash2};
        fn admitted<T: DFlashTargetModel>(family: DFlashDrafterFamily) -> bool {
            T::also_admits_drafter_family(family)
                || required_family_pairing_error(T::required_drafter_family(), family).is_none()
        }
        for family in [MuseAssistant, MixedHiddenDFlash2] {
            assert!(admitted::<crate::models::MuseGlimmerTextWrapper>(family));
            assert!(admitted::<crate::vision::MuseGlimmerVlmModel>(family));
        }
        for family in [Dflash, DSpark, RaonDFlash2] {
            assert!(!admitted::<crate::models::MuseGlimmerTextWrapper>(family));
            assert!(!admitted::<crate::vision::MuseGlimmerVlmModel>(family));
        }
        assert!(!admitted::<crate::models::Raon1MiniModel>(
            MixedHiddenDFlash2
        ));
        let reason = required_family_pairing_error(Some(MuseAssistant), DSpark)
            .expect("a Muse target with a DSpark drafter must decline");
        assert!(reason.contains("DFlash2"), "{reason}");
    }

    /// Issue #4133: before the first drafter load, a slot whose path is a
    /// DFlash2 drafter does not draft a B > 1 window (so
    /// [`batched_window_would_engage`] declines and the head runs its B = 1
    /// burst), while a slot with any other path, or none, still does.
    #[test]
    fn an_unloaded_dflash2_drafter_slot_does_not_draft_batched() {
        fn dispatch(path: &std::path::Path) -> crate::server::SpeculativeDispatch {
            crate::server::SpeculativeDispatch::DFlash {
                draft_model_path: path.to_path_buf(),
                block_size: 8,
                block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
                user_requested_explicit_kind: true,
            }
        }
        let dflash2 = tempfile::tempdir().expect("temp dir");
        std::fs::write(
            dflash2.path().join("config.json"),
            r#"{"architectures": ["DFlash2DraftModel"]}"#,
        )
        .expect("config");
        let plain = tempfile::tempdir().expect("temp dir");
        std::fs::write(
            plain.path().join("config.json"),
            r#"{"architectures": ["Qwen3ForCausalLM"]}"#,
        )
        .expect("config");

        let slot = WorkerDrafterSlot::from_dispatch(&dispatch(dflash2.path()));
        assert!(slot.drafter_ref().is_none());
        assert!(!slot_drafts_batched(&slot));
        let slot = WorkerDrafterSlot::from_dispatch(&dispatch(plain.path()));
        assert!(slot_drafts_batched(&slot));
        // A path with no readable config is not a DFlash2 drafter either.
        let slot = WorkerDrafterSlot::from_dispatch(&dispatch(std::path::Path::new(
            "/nonexistent-dflash-drafter",
        )));
        assert!(slot_drafts_batched(&slot));
    }

    /// Issue #3262: a DeepSeek-V4.1 target requires its own bundled DSpark
    /// drafter and declines an LFM2 DSpark drafter (both are DSpark-family
    /// drafters, but their `main_proj` reads different residual streams), with
    /// a message naming both.
    #[test]
    fn a_v41_target_requires_its_bundled_dspark_and_declines_lfm2() {
        use DFlashDrafterFamily::DeepseekV41DSpark;
        assert_eq!(
            <crate::models::DeepSeekV41Model as DFlashTargetModel>::required_drafter_family(),
            Some(DeepseekV41DSpark)
        );
        assert_eq!(
            <crate::vision::DeepSeekV41VlModel as DFlashTargetModel>::required_drafter_family(),
            Some(DeepseekV41DSpark)
        );
        assert!(
            required_family_pairing_error(Some(DeepseekV41DSpark), DeepseekV41DSpark).is_none(),
            "the V4.1 target must admit its bundled head"
        );
        let reason =
            required_family_pairing_error(Some(DeepseekV41DSpark), DFlashDrafterFamily::DSpark)
                .expect("a V4.1 target with an LFM2 DSpark drafter must decline");
        assert!(reason.contains("DeepSeek-V4.1"), "{reason}");
        assert!(reason.contains("a DSpark drafter"), "{reason}");
        assert!(reason.contains("--model-draft"), "{reason}");
        // A V4.1 head also cannot drive an LFM2 target, and the LFM2 message
        // still names the drafter it received.
        let reason =
            required_family_pairing_error(Some(DFlashDrafterFamily::DSpark), DeepseekV41DSpark)
                .expect("an LFM2 target with the V4.1 head must decline");
        assert!(reason.contains("DSpark drafter"), "{reason}");
        assert!(reason.contains("LFM2"), "{reason}");
    }

    /// The batched variant gate reads its policy off the trait (issue
    /// #1343): Qwen 3.5 and Muse Glimmer (issue #4132, switchable) run the
    /// B > 1 burst, LFM2 declines the window to classic decode.
    #[test]
    fn supports_batched_follows_each_family_policy() {
        assert!(<crate::models::Qwen35Model as DFlashTargetModel>::supports_batched());
        assert!(<crate::vision::Qwen35VLModel as DFlashTargetModel>::supports_batched());
        assert!(!<crate::models::Lfm2Model as DFlashTargetModel>::supports_batched());
        assert!(!<crate::vision::Lfm2VlModel as DFlashTargetModel>::supports_batched());
        let glimmer = crate::models::muse_glimmer::batched_dflash_enabled();
        assert_eq!(
            <crate::models::MuseGlimmerTextWrapper as DFlashTargetModel>::supports_batched(),
            glimmer
        );
        assert_eq!(
            <crate::vision::MuseGlimmerVlmModel as DFlashTargetModel>::supports_batched(),
            glimmer
        );
        assert!(!<crate::models::LagunaWrapper as DFlashTargetModel>::supports_batched());
    }

    /// The per-family policies, so a future `impl` that forgets
    /// `first_hidden_rows` is caught here rather than as a quiet acceptance
    /// regression on the LFM2 or Muse pairing.
    #[test]
    fn first_hidden_rows_defaults_to_the_qwen_policy() {
        assert_eq!(
            FirstHiddenRows::LastPromptPosition,
            <crate::models::Qwen35Model as DFlashTargetModel>::first_hidden_rows()
        );
        assert_eq!(
            FirstHiddenRows::EveryPromptRow,
            <crate::models::Lfm2Model as DFlashTargetModel>::first_hidden_rows()
        );
        assert_eq!(
            FirstHiddenRows::EveryPromptRow,
            <crate::models::MuseGlimmerTextWrapper as DFlashTargetModel>::first_hidden_rows()
        );
        assert_eq!(
            FirstHiddenRows::EveryPromptRow,
            <crate::vision::MuseGlimmerVlmModel as DFlashTargetModel>::first_hidden_rows()
        );
        assert_eq!(
            FirstHiddenRows::EveryPromptRow,
            <crate::models::LagunaWrapper as DFlashTargetModel>::first_hidden_rows()
        );
    }
}

/// The dense Qwen3 and Llama targets (issue #3261), kept in their own file so
/// this module stays readable.
#[cfg(test)]
#[path = "dflash_target_dense_tests.rs"]
mod dense_tests;

#[cfg(test)]
#[path = "dflash_target_history_tests.rs"]
mod history_tests;

#[cfg(test)]
#[path = "dflash_target_pairing_tests.rs"]
mod pairing_tests;
