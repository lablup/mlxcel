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

//! DFlash speculative-decoding round-loop driver (B=1).
//!
//! Rust port of upstream
//! https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/speculative/dflash.py (_dflash_rounds)
//! (`mlx-vlm` HEAD, lines 856–942). sub-12.
//!
//! ## What this module does
//!
//! Once the caller has prefilled the target's KV / GDN caches and sampled
//! the first bonus token from the target's last logits, this module runs
//! the **draft → verify → walk → rollback** round loop:
//!
//! 1. The drafter ([`crate::drafter::Drafter`] trait, `DrafterKind::Dflash`)
//!    produces `block_size - 1` proposal tokens in a single masked forward
//!    that takes the current bonus token plus a `[1, hidden_dim]` row
//!    sliced from the target's multi-layer captured hidden concatenation.
//! 2. The target ([`SpeculativeTarget`] trait) verifies the candidate
//!    block in a single batched forward, returning per-position logits,
//!    fresh per-layer captured hidden states, and GDN rollback snapshots
//!    (Qwen 3.5 hybrid linear-attention state).
//! 3. The walk accepts the longest prefix where the target's token
//!    matches the drafter's proposal, plus one **bonus token** at
//!    the divergence position from the target. The target's token is its
//!    greedy argmax under the request's token bias, or, for a request that
//!    samples or carries penalties and a drafter that supports it, a draw from
//!    the request's own sampler ([`super::sampled_verify`]).
//! 4. On partial acceptance, the target's `rollback_speculative_cache`
//!    trims both KV caches (attention layers) AND replays the GDN state
//!    to the accepted position (linear-attention layers). This dual
//!    rollback is what distinguishes DFlash from the Gemma 4 MTP path
//!    (sub-6).
//!
//! ## Scope
//!
//! **B=1 only.** The batched DFlash round loop (B>1) lands in sub-13
//! this module deliberately omits the per-row tail-zeroing and
//! continuous-batching plumbing that the upstream
//! `_dflash_rounds_batch` carries.
//!
//! ## Why a target trait?
//!
//! The concrete target type for DFlash today is `Qwen35Model` /
//! `Qwen35VLModel`, which live in the **binary** crate (`src/models/`,
//! `src/vision/`) and therefore cannot be named from `mlxcel-core`. The
//! [`SpeculativeTarget`] trait defined here captures exactly the four
//! hooks the round loop needs (verify forward, rollback, accepted-prefix
//! hidden slice, last-token sampling), with associated types for the
//! target's cache slice (`Cache`) and verify-output (`VerifyOut`). The
//! binary side implements this trait once on `Qwen35Model` (lands the `forward_speculative` / `rollback_speculative_cache` methods that the impl wraps) and the round loop becomes target-agnostic.
//!
//! ## Greedy parity gate
//!
//! At `temperature = 0.0`, the round loop is byte-identical to a
//! drafter-less greedy generator: the target's greedy argmax determines
//! both the accept threshold and the bonus token, so every token the
//! loop emits is exactly what the target would have emitted on its own.
//! This is pinned by the synthetic-target unit test
//! [`tests::greedy_parity_with_synthetic_target_for_thirty_two_tokens`].

use crate::drafter::{Drafter, DrafterError};
use crate::ffi::{self, MlxArray};
use crate::generate::{GenerationStats, SamplingConfig};
use crate::speculative::mtp::adaptive::BlockThroughputController;
use crate::speculative::round_observer::{RoundObserver, run_to_end};
use cxx::UniquePtr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Default DFlash draft-block length. Matches the upstream
/// `Qwen3.5-4B-DFlash` checkpoint's `config.json::block_size`.
///
/// Used as the fallback when the caller does not override
/// `DFlashGenerator::block_size`.
pub const DEFAULT_BLOCK_SIZE: u32 = 16;

/// Default mask-token id placed in the drafter's masked forward block at
/// positions `[1, block_size)`. Mirrors upstream
/// `DFlashConfig::mask_token_id = 248_070`, which lives in the Qwen 3.5
/// tokenizer's reserved-token range.
///
/// **Not used by the round loop directly** — the drafter
/// ([`crate::drafter::dflash::DFlashDrafter::draft_block`]) consumes
/// `config.mask_token_id` from its own loaded `DFlashConfig`. This
/// constant exists so binary-side CLI plumbing can plumb an override
/// through the same numeric path the round loop would honor on a future
/// `--draft-mask-id` flag (sub-7).
pub const DEFAULT_MASK_TOKEN_ID: i32 = 248_070;

/// Trait the round loop calls into for the target side of speculative
/// decoding.
///
/// The trait deliberately exposes only the four hooks
/// [`_dflash_rounds`](https://github.com/Blaizzy/mlx-vlm) needs:
///
/// - [`verify_forward`](Self::verify_forward) — one batched forward over
///   `[bonus, d_0, ..., d_{K-1}]` returning per-position logits + the
///   captured multi-layer hiddens + the GDN rollback snapshot.
/// - [`rollback_partial`](Self::rollback_partial) — invoked only when
///   `accepted < block_size - 1`. Trims both KV (attention) and GDN
///   (linear-attention) state to the accepted prefix.
/// - [`concat_hidden_for_drafter`](Self::concat_hidden_for_drafter) —
///   builds the drafter's per-step input by concatenating the captured
///   hidden states from `target_layer_ids` along the feature axis and
///   slicing to row `accepted` (the divergence position).
/// - [`capture_layer_ids`](Self::capture_layer_ids) — returns the
///   target-side layer indices the drafter wants captured. The drafter
///   carries this list in its config (`target_layer_ids`); the target
///   surfaces it back to the round loop so the verify call passes the
///   right indices.
///
/// ## Associated types
///
/// - `Cache` — the target's heterogeneous cache slice element type. For
///   Qwen 3.5 this is `Qwen3NextCache` (attention KV + linear-attention
///   GDN state). The round loop holds `&mut [Self::Cache]` and never
///   inspects its variants directly.
/// - `VerifyOut` — the target's verify-output bundle (logits + captured
///   hidden states + GDN rollback snapshots). For Qwen 3.5 this is
///   `crate::models::qwen3_5::VerifyOutput` from the binary side.
///
/// ## Implementations
///
/// The intended impl lives on `Qwen35Model` / `Qwen35VLModel` in the
/// binary crate. Tests in this module use a small in-crate
/// `SyntheticTarget` (see `tests` submodule) so the round-loop logic can
/// be pinned without dragging the FFI-backed target into the test crate.
pub trait SpeculativeTarget {
    /// The target's per-layer cache slice element type. Heterogeneous
    /// for Qwen 3.5 (attention KV + linear-attention GDN); the trait
    /// stays parametric so the round loop is target-agnostic.
    type Cache;

    /// The target's verify-pass output. Carries the logits the round
    /// loop samples from, the captured per-layer hidden states the
    /// drafter consumes, and the GDN rollback snapshots the rollback
    /// path requires.
    type VerifyOut;

    /// Indices of the target layers whose post-block hidden states the
    /// drafter wants captured. Typically `[1, 8, 15, 22, 29]` for the
    /// Qwen 3.5 4B DFlash checkpoint.
    fn capture_layer_ids(&self) -> &[usize];

    /// Run one verify forward over the candidate block.
    ///
    /// Input `verify_input` has shape `[1, block_size]` and carries
    /// `[bonus, d_0, ..., d_{block_size - 2}]`. The implementation MUST
    /// capture per-layer hidden states for the layers returned by
    /// [`Self::capture_layer_ids`], capture GDN rollback snapshots for
    /// every linear-attention layer, and advance the target's caches
    /// in `caches` over all `block_size` tokens.
    fn verify_forward(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
    ) -> Self::VerifyOut;

    /// Run one verify forward while explicitly specifying which target
    /// layers to capture for the drafter.
    ///
    /// The legacy [`Self::verify_forward`] hook predated support for
    /// checkpoint-specific `target_layer_ids` and lets the target choose its
    /// own default. New DFlash callers should use this method so larger
    /// drafts (for example 27B) can pass the capture list loaded from the
    /// drafter's `config.json`. The default preserves backwards compatibility
    /// for tests/targets that still ignore the explicit list.
    fn verify_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        let _ = capture_layer_ids;
        self.verify_forward(verify_input, caches)
    }

    /// The same forward, run over the PROMPT rather than over a verify block
    /// (issue #1339).
    ///
    /// The burst's first call is the prompt prefill: it needs the captured
    /// hidden states, which is why it goes through a capture-aware forward at
    /// all, and it never needs the rollback snapshots, because a prefill is
    /// never rolled back. The default is
    /// [`Self::verify_forward_with_capture_layers`], so a target that carries
    /// no rollback state, or whose rollback state is small, ignores this hook.
    ///
    /// A target whose rollback snapshots are PROMPT-SIZED should override it
    /// to skip them. LFM2 is the case that motivated the hook: its short-conv
    /// rollback snapshot holds the layer's gated input `[1, S, hidden]`, and
    /// LFM2 is conv-dominant, so capturing on the prefill pins roughly one
    /// prompt-sized buffer per conv layer alive through the eval that
    /// materializes the prefill (about 670 MB at an 8k prompt on a 30-layer
    /// 2.6B checkpoint, about 2.7 GB at 32k) for something nothing reads.
    fn prefill_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        self.verify_forward_with_capture_layers(verify_input, caches, capture_layer_ids)
    }

    /// Whether a verify block of ANY width from 1 up to the requested one
    /// reproduces that many single-token decode steps bit for bit, so the
    /// round loop may narrow the block, or run a one-row classic step with
    /// no draft, without leaving classic decode's text (issue #3410). The
    /// exactness probe runs at the requested width only, so a target says
    /// this only when its forward is row-invariant by construction. `true`
    /// lets [`super::width_policy::ExpectedThroughputWidth`] pick each
    /// round's width; the default keeps the requested width.
    fn exact_at_every_verify_width(&self) -> bool {
        false
    }

    /// Whether the acceptance-aware width policy may choose among the widths
    /// this target's exactness gate measured, plus a one-row classic step
    /// (issue #4260).
    ///
    /// Weaker than [`Self::exact_at_every_verify_width`], and enough for a
    /// target whose gate probes a list: the policy's drafted candidates are
    /// exactly the list the caller passes to
    /// [`DFlashGenerator::set_probed_widths`], so no width the gate did not
    /// measure is ever verified, and without a list the policy stays off. A
    /// one-row step is the decode chain the gate compares against, so width 1
    /// needs no measurement of its own.
    fn adapts_over_probed_widths(&self) -> bool {
        false
    }

    /// One classic decode step (`[1, 1]` input) inside the round loop.
    ///
    /// `reproducible` says the stream's text must not depend on when the
    /// policy switches between drafted rounds and classic steps, which it
    /// decides from measured times: a greedy stream, and one that carries a
    /// seed. The step must then compute what a verify row computes. Without
    /// it (an unseeded sampled stream) a target may run a cheaper decode step
    /// whose logits differ in the last bits. The default runs the verify
    /// forward for both.
    fn classic_step_forward(
        &self,
        input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
        reproducible: bool,
    ) -> Self::VerifyOut {
        let _ = reproducible;
        self.verify_forward_with_capture_layers(input, caches, capture_layer_ids)
    }

    /// Whether the round loop also rolls back the rejected rows of the round
    /// a run ends on (issue #4421).
    ///
    /// A run that ends inside a round (an EOS token, the emission budget, the
    /// observer's `Break`) leaves that round's verify rows in `caches`; the
    /// default skips the rollback, because a burst that owns its caches drops
    /// them next. A target that runs over state someone else keeps (the
    /// scheduler's per-sequence layer state, which the prompt cache snapshots
    /// and classic decode continues from) says `true`: the loop then keeps the
    /// bonus row and one row per token the round emitted before the last, so
    /// the state holds exactly what classic decode would have forwarded. A
    /// classic run that ends on a token rolls back the one-row step it had
    /// queued past it with `accepted == -1` and `block_size == 1` (keep no
    /// row), which such a target's [`Self::rollback_partial`] must accept.
    fn rolls_back_final_round(&self) -> bool {
        false
    }

    /// Rewind the target's caches to the accepted-prefix position.
    ///
    /// Called only when `accepted < block_size - 1`. The implementation
    /// MUST:
    ///
    /// 1. Trim the attention-layer KV caches by `block_size - (accepted + 1)`.
    /// 2. Replay each linear-attention layer's GDN state over the first
    ///    `accepted + 1` positions of the verify-block, starting from
    ///    the snapshot captured during [`Self::verify_forward`].
    ///
    /// For Qwen 3.5 this delegates to
    /// `Qwen35Model::rollback_speculative_cache(caches, verify_out.gdn_states, &[accepted], block_size)`.
    fn rollback_partial(
        &self,
        caches: &mut [Self::Cache],
        verify_out: &Self::VerifyOut,
        accepted: i32,
        block_size: i32,
    );

    /// Rewind the target's caches to the accepted-prefix position of every
    /// row (B > 1 path).
    ///
    /// Mirrors `rollback_partial` but takes a `&[i32]` of length `B`, one
    /// accept count per row. **The uniform-clamp arm guarantees the slice is
    /// uniform** (issue #2353): a rectangular batched cache can keep only one
    /// number of verify positions per row, so
    /// `round_loop_batched::clamp_uniform_acceptance` cuts every round back to
    /// the shortest live row's accept before any token is emitted. Targets
    /// that support per-row accepts (issue #2442) are driven through
    /// [`Self::rollback_partial_batched_rows`] instead. Zeroing a shorter
    /// row's rejected tail is not a substitute for either: a zero key still
    /// scores `q . 0 = 0` and takes `exp(0)` weight in the softmax. The
    /// implementation MUST:
    ///
    /// 1. Trim the attention-layer KV caches by
    ///    `block_size - (accepted[0] + 1)`.
    /// 2. Replay each linear-attention layer's GDN state over the first
    ///    `accepted[0] + 1` positions of the verify block.
    ///
    /// and SHOULD fail loudly on a ragged slice rather than represent it;
    /// the per-row arm never reaches this hook.
    ///
    /// For Qwen 3.5 this delegates directly to
    /// `Qwen35Model::rollback_speculative_cache(caches, verify_out.gdn_states, accepted, block_size)`,
    /// whose uniform arm handles the slice without an assertion.
    ///
    /// The default implementation delegates to [`Self::rollback_partial`]
    /// when `accepted.len() == 1` so single-row targets don't need a
    /// separate impl. For B > 1, every implementation MUST override.
    fn rollback_partial_batched(
        &self,
        caches: &mut [Self::Cache],
        verify_out: &Self::VerifyOut,
        accepted: &[i32],
        block_size: i32,
    ) {
        debug_assert!(
            !accepted.is_empty(),
            "rollback_partial_batched must be called with B >= 1"
        );
        if accepted.len() == 1 {
            self.rollback_partial(caches, verify_out, accepted[0], block_size);
        } else {
            panic!(
                "rollback_partial_batched: target must override for B > 1 (got B = {})",
                accepted.len()
            );
        }
    }

    /// Whether this target can commit a different accept count in every row
    /// of the batched round loop (issue #2442), instead of the uniform clamp
    /// of issue #2353.
    ///
    /// A target that returns `true` must also implement
    /// [`Self::verify_forward_with_row_layout`],
    /// [`Self::rollback_partial_batched_rows`] and
    /// [`Self::batch_cache_offset`]. The round loop only takes the per-row
    /// path when this is `true` and the caller has enabled it.
    fn supports_per_row_accepts(&self) -> bool {
        false
    }

    /// Whether this instance's caches can hold the per-row layout for the
    /// batch (issue #2442).
    ///
    /// [`Self::supports_per_row_accepts`] is the family-level answer; this is
    /// the instance-level one. A quantized or paged attention cache cannot be
    /// compacted row by row, so such a burst falls back to the uniform clamp
    /// instead of panicking. Defaults to `false`, matching the family gate.
    fn row_layout_supported(&self, caches: &[Self::Cache]) -> bool {
        let _ = caches;
        false
    }

    /// Physical cache offset (number of positions written) shared by the
    /// batch after prefill.
    ///
    /// The per-row round loop seeds every row's logical valid end from this
    /// value before round 0; rows then diverge by their own accepts. Only
    /// called when [`Self::supports_per_row_accepts`] is `true`.
    fn batch_cache_offset(caches: &[Self::Cache]) -> i32 {
        let _ = caches;
        0
    }

    /// Run one verify forward for a batch whose rows have different logical
    /// valid ends (issue #2442).
    ///
    /// `row_valid_ends[r]` is row `r`'s logical valid end before this round's
    /// block: the number of positions in the row's contiguous valid prefix.
    /// The shared physical cache offset is `max(row_valid_ends)`; rows below
    /// it carry a stale gap `[row_valid_ends[r], offset)` that the forward
    /// MUST exclude from attention and rotate around (the Gemma 4
    /// `DivergentVerifyRows` layout). The block's own tokens sit at the
    /// shared offset and are valid for every row.
    ///
    /// The default implementation ignores the layout and delegates to
    /// [`Self::verify_forward_with_capture_layers`], which is correct only
    /// when every row's valid end equals the physical offset.
    fn verify_forward_with_row_layout(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
        row_valid_ends: &[i32],
    ) -> Self::VerifyOut {
        let _ = row_valid_ends;
        self.verify_forward_with_capture_layers(verify_input, caches, capture_layer_ids)
    }

    /// Rewind a ragged batch: row `r` keeps its first `accepted[r] + 1`
    /// block positions and every row's attention caches are compacted back
    /// to a contiguous valid prefix (issue #2442).
    ///
    /// `row_valid_ends_pre[r]` is row `r`'s logical valid end before the
    /// verify block, so the new end is `row_valid_ends_pre[r] + accepted[r] + 1`.
    /// The implementation MUST move each row's accepted block from the shared
    /// physical offset back to that row's logical end (so the next round sees
    /// a contiguous `[0, valid_end)` prefix), zero the vacated gaps, and set
    /// the physical cache offset to the maximum new valid end. Linear-attention
    /// (GDN) states are replayed per row over that row's own accepted prefix.
    ///
    /// The default implementation delegates to
    /// [`Self::rollback_partial_batched`], which is correct only for a
    /// uniform accept.
    fn rollback_partial_batched_rows(
        &self,
        caches: &mut [Self::Cache],
        verify_out: &Self::VerifyOut,
        accepted: &[i32],
        row_valid_ends_pre: &[i32],
        block_size: i32,
    ) {
        let _ = row_valid_ends_pre;
        self.rollback_partial_batched(caches, verify_out, accepted, block_size);
    }

    /// Build the drafter's per-round hidden input by concatenating the
    /// captured per-layer hidden states along the feature axis.
    ///
    /// Returned tensor has shape `[B, block_size, num_capture_layers * hidden_size]`.
    /// For B = 1 (and the B = 1 round loop) this is `[1, bs, dim]`.
    /// For the Qwen 3.5 4B DFlash drafter with
    /// `target_layer_ids = [1, 8, 15, 22, 29]` and `hidden_size = 2560`,
    /// the full tensor is `[B, bs, 12800]`.
    ///
    /// The round loop slices this tensor to `[B, max(accepted) + 1, dim]`
    /// on partial-accept rounds (mirroring upstream
    /// `hidden = hidden[:, :max_a + 1, :]`); on full-accept rounds the
    /// loop forwards the full block. The target trait stays simple and
    /// the slice logic lives in one place.
    fn concat_hidden_for_drafter(&self, verify_out: &Self::VerifyOut) -> UniquePtr<MlxArray>;

    /// Read the per-position logits out of `verify_out` for use by the
    /// round loop's argmax pass. Returned tensor has shape
    /// `[B, block_size, vocab]`. For the B = 1 path this is
    /// `[1, block_size, vocab]`.
    fn verify_logits<'a>(&self, verify_out: &'a Self::VerifyOut) -> &'a MlxArray;
}

/// B=1 DFlash speculative-decoding round-loop driver.
///
/// Construction owns the boxed drafter and the runtime parameters; the
/// target is borrowed at call time via [`Self::run`]. This split keeps
/// the generator reusable across multiple prompts (the drafter cache
/// resets between runs via [`Drafter::reset`]) while still letting the
/// caller hold a borrow of the target.
///
/// See the module docstring for the algorithm and the
/// [`SpeculativeTarget`] trait for the target-side contract.
pub struct DFlashGenerator {
    drafter: Box<dyn Drafter>,
    sampler: SamplingConfig,
    block_size: u32,
    /// Mask-token id forwarded for documentation. The drafter consumes
    /// its own `DFlashConfig::mask_token_id` directly; this field
    /// exists so a future CLI override can be plumbed through a single
    /// numeric path without touching the drafter signature. Stored here
    /// because a `--draft-mask-id` flag (planned in sub-7) would
    /// configure the generator, not the drafter, to keep the drafter
    /// itself stateless wrt round-loop runtime options.
    #[allow(dead_code)]
    mask_token_id: i32,
    /// Tokens emitted across the round-loop body. Kept on the generator
    /// so the caller can inspect the accept-lens / token sequence after
    /// a run (for tests and benchmark instrumentation).
    generated_tokens: Vec<i32>,
    /// Per-round accept counts (in `0..=block_size - 1`). Index `i` is
    /// the accept count of round `i + 1` (round 0 is the prefill-side
    /// first-bonus emission, which has no walk). Used by tests to pin
    /// the upstream `accept_lens` parity.
    accept_lens: Vec<u32>,
    /// History before the first bonus (the prompt when the sampler reads
    /// history), for the sampled verify rows (issue #3436).
    token_history: Vec<i32>,
    /// The prompt's token count, which places the sampled verify rows at
    /// their absolute positions for a keyed draw (#4135). `None` until the
    /// caller sets it; the rows then keep the unkeyed draw.
    prompt_len: Option<usize>,
    /// Prompt rows before the first hidden's first row, which the target did
    /// not capture (issue #3436); handed to [`Drafter::skip_context`] after
    /// the drafter resets.
    first_context_start: usize,
    /// The verify widths the target's exactness gate measured, when the
    /// caller supplies them (issue #4172). A round whose width falls outside
    /// this set (the emission budget narrows the last blocks) would verify
    /// at an unprobed width, so the loop finishes the remaining tokens with
    /// classic steps instead. `None` keeps every width, as before.
    probed_widths: Option<Vec<usize>>,
    /// Hand a classic run to the caller instead of running it in the loop
    /// ([`Self::set_classic_handoff`], issue #4421).
    classic_handoff: bool,
    /// A scripted target can supply deterministic width-policy costs without
    /// changing the timings reported in diagnostics.
    #[cfg(test)]
    policy_ms_per_row: Option<f64>,
    /// The loop state of a run that handed a classic run to the caller, kept
    /// for [`Self::resume_observed`].
    suspended: Option<Box<LoopState>>,
}

/// A classic run the round loop hands to its caller (issue #4421): the
/// caller decodes [`Self::steps`] tokens with its own decode step, starting
/// from the last token the run emitted, on the state the run was given, and
/// captures for each step the hidden row the drafter reads
/// ([`SpeculativeTarget::concat_hidden_for_drafter`] of a one-row forward).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassicHandoff {
    /// Classic steps the caller runs.
    pub steps: usize,
    /// Whether the loop wants the sequence back after those steps
    /// ([`DFlashGenerator::resume_observed`]). `false` when the steps are the
    /// rest of the emission budget.
    pub resumes: bool,
}

/// Fewest classic steps worth handing to the caller. Below it the run stays
/// in the loop: the first classic run of a policy over probed widths is
/// three steps that only time a decode step.
pub(crate) const HANDOFF_MIN_STEPS: usize = 4;

/// What the round loop carries from one round to the next.
struct LoopState {
    width_controller: Option<BlockThroughputController>,
    width_policy: Option<super::width_policy::ExpectedThroughputWidth>,
    sampler_state: Option<crate::sampling::SamplerState>,
    first_bonus: i32,
    bonus: i32,
    /// Committed target hidden rows the drafter has not consumed yet.
    hidden: UniquePtr<MlxArray>,
    emitted: usize,
    logprobs: Vec<Option<crate::sampling::TokenLogprobData>>,
    diagnostics: DFlashDiagnostics,
    capture_layer_ids: Vec<usize>,
    decode_start: Instant,
}

impl DFlashGenerator {
    /// Construct a new generator with the given drafter and sampler.
    ///
    /// `block_size` is the draft-block length the round loop will request
    /// from the drafter every round. Defaults to [`DEFAULT_BLOCK_SIZE`]
    /// when constructing with [`Self::with_drafter`].
    ///
    /// `mask_token_id` is informational on the generator side (the
    /// drafter uses its own `DFlashConfig::mask_token_id` internally);
    /// stored so a future `--draft-mask-id` CLI flag can wire through
    /// without reshaping the drafter signature.
    pub fn new(
        drafter: Box<dyn Drafter>,
        sampler: SamplingConfig,
        block_size: u32,
        mask_token_id: i32,
    ) -> Self {
        Self {
            drafter,
            sampler,
            block_size,
            mask_token_id,
            generated_tokens: Vec::new(),
            accept_lens: Vec::new(),
            token_history: Vec::new(),
            prompt_len: None,
            first_context_start: 0,
            probed_widths: None,
            classic_handoff: false,
            #[cfg(test)]
            policy_ms_per_row: None,
            suspended: None,
        }
    }

    /// Hand classic runs to the caller (issue #4421).
    ///
    /// When the width policy asks for a classic run long enough to be worth
    /// it, a greedy run without logprobs then returns from
    /// [`Self::run_observed`] with [`DFlashRunOutput::handoff`] set instead
    /// of running the steps itself, and waits for
    /// [`Self::resume_observed`]. The caller owns a decode step that is
    /// faster than a one-row verify forward with a rollback capture (the
    /// scheduler's decode tick), runs it over the same state, and captures
    /// the drafter's hidden row of every step, so the drafter's context is
    /// the one the loop's own classic steps would have built. Off by
    /// default: the loop then runs every classic step itself, as before.
    pub fn set_classic_handoff(&mut self, enabled: bool) {
        self.classic_handoff = enabled;
    }

    /// Whether a run handed a classic run to the caller and waits for
    /// [`Self::resume_observed`].
    pub fn is_suspended(&self) -> bool {
        self.suspended.is_some()
    }

    /// End a suspended run without resuming it: the caller decoded the rest
    /// of the request, or keeps the sequence, after `classic_steps` tokens of
    /// its own in `classic_ms`. Returns the run's diagnostics with those
    /// steps counted, or `None` when no run is suspended.
    pub fn abandon_suspended(
        &mut self,
        classic_steps: usize,
        classic_ms: f64,
    ) -> Option<DFlashDiagnostics> {
        let state = self.suspended.take()?;
        let mut diagnostics = state.diagnostics;
        diagnostics.rounds += classic_steps;
        diagnostics.classic_steps += classic_steps;
        diagnostics.zero_accept_rounds += classic_steps;
        diagnostics.handed_classic_steps += classic_steps;
        diagnostics.handed_classic_time_ms += classic_ms;
        diagnostics.emitted_tokens = self.generated_tokens.len() + classic_steps;
        diagnostics.total_decode_time_ms = state.decode_start.elapsed().as_secs_f64() * 1000.0;
        if let Some(policy) = &state.width_policy {
            tracing::debug!(policy = %policy.summary(), "DFlash acceptance-aware verify width");
        }
        self.reset_run_state();
        Some(diagnostics)
    }

    /// Restrict verify rounds to the widths the exactness gate measured
    /// (issue #4172); a narrower budget-clamped width finishes with classic
    /// steps instead of an unprobed verify.
    pub fn set_probed_widths(&mut self, widths: Vec<usize>) {
        self.probed_widths = Some(widths);
    }

    /// The prompt's token count: the first bonus sits at this position and
    /// the round loop's tokens follow it, so a seeded row's sampled verify
    /// rows key their noise as plain decode would (#4135).
    pub fn set_prompt_len(&mut self, prompt_len: usize) {
        self.prompt_len = Some(prompt_len);
    }

    /// The history plain decode starts from (the prompt when the sampler
    /// reads history), which a sampled verify row extends with the first
    /// bonus, the emitted tokens and the accepted drafts (issue #3436).
    pub fn set_token_history(&mut self, history: Vec<i32>) {
        self.token_history = history;
    }

    /// The first hidden starts `rows` prompt rows in: the target captured
    /// only the newest [`Drafter::context_window`] rows of the prompt
    /// (issue #3436).
    pub fn set_first_context_start(&mut self, rows: usize) {
        self.first_context_start = rows;
    }

    /// Convenience constructor that uses the [`DEFAULT_BLOCK_SIZE`] and
    /// [`DEFAULT_MASK_TOKEN_ID`] defaults.
    pub fn with_drafter(drafter: Box<dyn Drafter>, sampler: SamplingConfig) -> Self {
        Self::new(drafter, sampler, DEFAULT_BLOCK_SIZE, DEFAULT_MASK_TOKEN_ID)
    }

    /// Tokens emitted by the round loop. Excludes the first bonus token
    /// the caller passes into [`Self::run`] (that token is the caller's
    /// own and the caller is expected to have already emitted it).
    pub fn tokens(&self) -> &[i32] {
        &self.generated_tokens
    }

    /// Per-round accept counts. `accept_lens()[i]` is the count for the
    /// `i`-th round the loop executed. Pinned by tests.
    pub fn accept_lens(&self) -> &[u32] {
        &self.accept_lens
    }

    /// Drafter handle for tests that need to inspect or fault-inject
    /// drafter state. Production callers typically need only
    /// [`Self::run`].
    pub fn drafter(&self) -> &dyn Drafter {
        self.drafter.as_ref()
    }

    /// Drafter mutable handle for tests / advanced callers.
    pub fn drafter_mut(&mut self) -> &mut dyn Drafter {
        self.drafter.as_mut()
    }

    /// Consume the generator and return the boxed drafter handle.
    ///
    /// Used by the server-side speculative burst path so a
    /// loaded drafter can be reused across multiple requests on the same
    /// worker thread without re-loading from disk. The caller is
    /// expected to [`Drafter::reset`] the returned handle before the
    /// next burst so per-run drafter state (DFlash's own KV cache) is
    /// cleared.
    pub fn into_drafter(self) -> Box<dyn Drafter> {
        self.drafter
    }

    /// The history a sampled draw after the emitted tokens reads: the caller's
    /// ([`Self::set_token_history`]), the first bonus, then the emitted tokens.
    fn history_from(&self, first_bonus: i32) -> Vec<i32> {
        self.token_history
            .iter()
            .copied()
            .chain(std::iter::once(first_bonus))
            .chain(self.generated_tokens.iter().copied())
            .collect()
    }

    /// Resets per-run state on the generator (token buffer + accept-len
    /// history). Does NOT reset the drafter — that is the caller's
    /// responsibility via [`Drafter::reset`] because reset needs a
    /// concrete `&dyn LanguageModel` target the round loop does not
    /// itself hold.
    fn reset_run_state(&mut self) {
        self.generated_tokens.clear();
        self.accept_lens.clear();
        // A fresh run ends a suspended one: its loop state describes caches
        // and a drafter context the new run resets (issue #4421).
        self.suspended = None;
    }
}

/// Greedy speculative walk for a single batch.
///
/// Rust port of upstream
/// https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/speculative/common.py (_speculative_walk).
///
/// Given `draft_tokens` (the drafter's `K-1` proposals) and `target_tokens`
/// (the target's per-position argmax across all `K` verify positions),
/// accepts the longest prefix where the target's greedy choice matches
/// the drafter's proposal, then takes the target's choice at the
/// divergence position as a **bonus token**.
///
/// Returns `(accepted, new_tokens)` where:
/// - `accepted` ∈ `[0, draft_tokens.len()]` is the prefix length.
/// - `new_tokens` = `draft_tokens[..accepted] + [target_tokens[accepted]]`,
///   truncated to `budget`. Length is `min(accepted + 1, budget)`.
///
/// **At `temperature = 0.0`**, this is the greedy-parity gate: every
/// token emitted by the loop is the target's own argmax extension of
/// the previously emitted prefix, so the loop is byte-identical to a
/// drafter-less generator.
pub(crate) fn speculative_walk(
    draft_tokens: &[i32],
    target_tokens: &[i32],
    budget: usize,
) -> (usize, Vec<i32>) {
    // Compare position-by-position up to min(draft, target_excluding_last).
    // The target tensor has one more position than the drafter's proposals
    // (the trailing position is the post-block argmax, which the walk
    // takes as the bonus token only if the entire prefix matched).
    let n = draft_tokens
        .len()
        .min(target_tokens.len().saturating_sub(0));
    let mut accepted = 0;
    while accepted < n {
        // Guard against target_tokens being shorter than expected (degenerate
        // case the synthetic target tests can trip — the FFI-backed verify
        // forward will always return block_size tokens).
        if accepted >= target_tokens.len() {
            break;
        }
        if draft_tokens[accepted] != target_tokens[accepted] {
            break;
        }
        accepted += 1;
    }

    // The bonus token is the target's choice at the divergence position
    // (or at the end of the block if every proposal was accepted).
    // Mirrors upstream `t[accepted]` indexing.
    let bonus_idx = accepted.min(target_tokens.len().saturating_sub(1));
    let mut new_tokens: Vec<i32> = draft_tokens[..accepted].to_vec();
    if bonus_idx < target_tokens.len() {
        new_tokens.push(target_tokens[bonus_idx]);
    }

    // Truncate to the caller's budget.
    if new_tokens.len() > budget {
        new_tokens.truncate(budget);
    }
    (accepted, new_tokens)
}

/// Round-loop run output: emitted tokens (excludes the caller's first
/// bonus) plus generation timing statistics.
pub struct DFlashRunOutput {
    /// Tokens emitted by the round loop, not including the first bonus
    /// token the caller passed into [`DFlashGenerator::run`].
    pub tokens: Vec<i32>,
    /// Per-token log-probability data, index-aligned 1:1 with
    /// [`Self::tokens`]. Empty when the caller's [`LogprobsConfig`] is
    /// disabled (zero-overhead path); otherwise one
    /// `Option<TokenLogprobData>` per emitted token. The server reads the
    /// same entries round by round from its observer
    /// ([`DFlashGenerator::run_observed`]), so speculative responses carry
    /// the same `TokenWithLogprobs` payload as the classic decode path.
    pub logprobs: Vec<Option<crate::sampling::TokenLogprobData>>,
    /// Per-round accept counts for diagnostic logging and tests.
    pub accept_lens: Vec<u32>,
    /// Wall-clock decode statistics. Prefill stats are the caller's
    /// responsibility (the loop runs after prefill).
    pub stats: GenerationStats,
    /// Acceptance counters and per-phase timings for real-model
    /// performance diagnosis. Cumulative over the whole run, the segments
    /// before a [`Self::handoff`] included.
    pub diagnostics: DFlashDiagnostics,
    /// `Some` when the run stopped to hand a classic run to the caller
    /// ([`DFlashGenerator::set_classic_handoff`], issue #4421). The run is
    /// then not over: [`Self::tokens`], [`Self::logprobs`] and
    /// [`Self::accept_lens`] are empty and arrive with the output of the
    /// final [`DFlashGenerator::resume_observed`]. The observer has seen
    /// every token emitted so far.
    pub handoff: Option<ClassicHandoff>,
}

/// Acceptance counters and per-phase timings for one B=1 DFlash run.
///
/// These counters intentionally live in the core round loop rather than
/// the server wrapper so both offline and server call sites can explain
/// why a DFlash pairing is fast or slow: low acceptance, draft overhead,
/// target verify cost, hidden concatenation/slicing, rollback, or host-side
/// argmax/logprob extraction.
#[derive(Debug, Clone, Default)]
pub struct DFlashDiagnostics {
    /// Configured draft block length (`K`).
    pub block_size: u32,
    /// Number of draft/verify/walk rounds executed.
    pub rounds: usize,
    /// Number of proposal tokens asked from the drafter.
    pub proposed_tokens: usize,
    /// Number of proposal tokens accepted by the target.
    pub accepted_tokens: usize,
    /// Number of tokens emitted by the round loop, excluding the caller's
    /// first bonus token.
    pub emitted_tokens: usize,
    /// Rounds with `accepted == 0`.
    pub zero_accept_rounds: usize,
    /// Rounds with `0 < accepted < proposals`.
    pub partial_accept_rounds: usize,
    /// Rounds with every proposal accepted.
    pub full_accept_rounds: usize,
    /// Rounds the acceptance-aware width policy ran as a one-row classic
    /// decode step, with no draft (issue #3410). Counted in [`Self::rounds`].
    pub classic_steps: usize,
    /// Of [`Self::classic_steps`], the ones the caller ran with its own
    /// decode step after a [`ClassicHandoff`] (issue #4421).
    pub handed_classic_steps: usize,
    /// Wall time of the handed classic steps, as the caller reported it.
    pub handed_classic_time_ms: f64,
    /// Time spent binding/resetting the drafter at the start of the run.
    pub bind_reset_time_ms: f64,
    /// Time spent inside drafter `draft_block`.
    pub draft_time_ms: f64,
    /// Time spent constructing target verify-forward graphs. MLX evaluates
    /// lazily, so the device work for this graph is usually synchronized by
    /// [`Self::target_argmax_time_ms`] below.
    pub verify_time_ms: f64,
    /// Time spent converting target verify logits to greedy token ids. This
    /// includes the lazy target verify + LM-head graph synchronization when
    /// MLX has not materialized the verify logits yet.
    pub target_argmax_time_ms: f64,
    /// Time spent computing optional per-token logprob payloads.
    pub logprobs_time_ms: f64,
    /// Time spent in the host-side speculative walk.
    pub walk_time_ms: f64,
    /// Time spent concatenating/slicing captured target hiddens for the next
    /// drafter round.
    pub hidden_concat_time_ms: f64,
    /// Time spent rolling target caches back after partial accepts.
    pub rollback_time_ms: f64,
    /// End-to-end round-loop decode time, excluding bind/reset and target
    /// prefill handled by the caller.
    pub total_decode_time_ms: f64,
}

impl DFlashDiagnostics {
    /// Fraction of proposed tokens accepted by the target.
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed_tokens > 0 {
            self.accepted_tokens as f64 / self.proposed_tokens as f64
        } else {
            0.0
        }
    }

    /// Average number of emitted tokens produced per target verify forward.
    pub fn emitted_per_verify(&self) -> f64 {
        if self.rounds > 0 {
            self.emitted_tokens as f64 / self.rounds as f64
        } else {
            0.0
        }
    }
}

impl DFlashGenerator {
    /// Run the round loop.
    ///
    /// # Arguments
    ///
    /// - `target` — implements [`SpeculativeTarget`] over the target
    ///   model's cache type.
    /// - `caches` — the target's per-layer cache slice, already filled
    ///   by the caller's prefill. The round loop will advance and
    ///   selectively rewind these caches.
    /// - `first_bonus` — the first bonus token sampled from the
    ///   target's last logits after prefill. The round loop does NOT
    ///   emit this token (the caller is expected to have already
    ///   delivered it to whatever stream consumes generated tokens);
    ///   it is used only to seed the first verify-input.
    /// - `first_hidden` — the multi-layer hidden concatenation at the
    ///   last position of the prefill (shape
    ///   `[1, 1, num_capture_layers * hidden_size]`). The caller is
    ///   responsible for building this from the target's prefill
    ///   `forward_speculative` output; the round loop only consumes it.
    /// - `eos_token_ids` — token ids that should stop generation. The
    ///   loop stops on the first emitted token that matches any id in
    ///   this slice. Empty slice = no EOS stop (the loop runs to
    ///   `max_tokens`).
    /// - `max_tokens` — generation budget INCLUDING the first bonus
    ///   token. The loop emits at most `max_tokens - 1` further tokens.
    /// - `cancel` — cooperative-cancellation flag. Checked **once per
    ///   round** (not per token) at the top of the round loop; when set,
    ///   the loop returns early with whatever tokens it has already
    ///   emitted. The server-side burst path passes `&seq.cancelled` so
    ///   a client disconnect mid-burst stops occupying the worker thread.
    ///   The offline CLI path passes
    ///   `&AtomicBool::new(false)`.
    /// - `logprobs_config` — per-token log-probability capture control.
    ///   When [`LogprobsConfig::enabled`] is false the returned
    ///   [`DFlashRunOutput::logprobs`] vec is empty (zero-overhead
    ///   path); when true it carries one `Option<TokenLogprobData>` per
    ///   emitted token, index-aligned with [`DFlashRunOutput::tokens`].
    ///   They are computed from the logits the token was picked from, as
    ///   classic decode's are: the sampler-adjusted rows (token bias,
    ///   penalties) where the run samples its verify rows
    ///   ([`super::sampled_verify`]), else the biased verify logits, which
    ///   carry no penalty.
    ///
    /// # Returns
    ///
    /// A [`DFlashRunOutput`] carrying the emitted tokens (excludes
    /// `first_bonus`), the index-aligned per-token logprobs, and the
    /// per-round accept counts.
    ///
    /// # Errors
    ///
    /// Propagates [`DrafterError`] from the drafter's `draft_block` /
    /// `reset` / `bind` calls. Other failure modes are not currently
    /// surfaced because the target trait's methods are infallible by
    /// design (failures inside `verify_forward` panic, matching the
    /// rest of mlxcel-core's FFI-backed model paths).
    // Each argument here represents a distinct piece of generation
    // state (target, target-LM, caches, first bonus, first hidden,
    // EOS, budget, cancel, logprobs) that cannot be folded together
    // without losing clarity at the only call site (the binary's
    // `generate` command).
    #[allow(clippy::too_many_arguments)]
    pub fn run<T: SpeculativeTarget>(
        &mut self,
        target: &T,
        target_lm: &dyn crate::generate::LanguageModel,
        caches: &mut [T::Cache],
        first_bonus: i32,
        first_hidden: UniquePtr<MlxArray>,
        eos_token_ids: &[i32],
        max_tokens: usize,
        cancel: &AtomicBool,
        logprobs_config: &crate::sampling::LogprobsConfig,
    ) -> Result<DFlashRunOutput, DrafterError> {
        self.run_observed(
            target,
            target_lm,
            caches,
            first_bonus,
            first_hidden,
            eos_token_ids,
            max_tokens,
            cancel,
            logprobs_config,
            &mut run_to_end,
        )
    }

    /// [`Self::run`] with `observer` called as row 0 after every round and
    /// every classic step. A `Break` ends the run there, as an EOS token does.
    /// `first_bonus` is the caller's, so the observer never sees it.
    #[allow(clippy::too_many_arguments)]
    pub fn run_observed<T: SpeculativeTarget>(
        &mut self,
        target: &T,
        target_lm: &dyn crate::generate::LanguageModel,
        caches: &mut [T::Cache],
        first_bonus: i32,
        first_hidden: UniquePtr<MlxArray>,
        eos_token_ids: &[i32],
        max_tokens: usize,
        cancel: &AtomicBool,
        logprobs_config: &crate::sampling::LogprobsConfig,
        observer: &mut RoundObserver<'_>,
    ) -> Result<DFlashRunOutput, DrafterError> {
        self.reset_run_state();

        // Bind + reset the drafter against the target. `bind` is a
        // capability smoke-test (target must expose embed_tokens);
        // `reset` clears the drafter's own KV cache between runs.
        let bind_reset_start = Instant::now();
        self.drafter.bind(target_lm)?;
        self.drafter.reset(target_lm)?;
        if self.first_context_start > 0 {
            self.drafter.skip_context(self.first_context_start);
        }
        let bind_reset_time = bind_reset_start.elapsed();

        let diagnostics = DFlashDiagnostics {
            block_size: self.block_size,
            bind_reset_time_ms: bind_reset_time.as_secs_f64() * 1000.0,
            ..DFlashDiagnostics::default()
        };
        let capture_layer_ids = self
            .drafter
            .dflash_target_layer_ids()
            .filter(|ids| !ids.is_empty())
            .map(<[usize]>::to_vec)
            .unwrap_or_else(|| target.capture_layer_ids().to_vec());

        if max_tokens <= 1 {
            // First bonus is the caller's own; we have no further work.
            return Ok(DFlashRunOutput {
                tokens: Vec::new(),
                logprobs: Vec::new(),
                accept_lens: Vec::new(),
                stats: build_zero_stats(),
                diagnostics,
                handoff: None,
            });
        }

        let decode_start = Instant::now();

        let block_size_cfg = self.block_size as usize;
        // Verify-width policy (issue #1343). A drafter that declares a
        // configured depth below the requested width, and does not insist
        // on the requested width, runs the same throughput comparator the
        // MTP loop runs: warm up at the configured depth, then alternate
        // measurement windows between the depth and the requested ceiling
        // and hold whichever emits more tokens per millisecond. The Muse
        // Glimmer assistant is the case: on an M5 Max its published 16-row
        // block measures below classic decode on natural text (1.9 accepted
        // per round, 13 to 18 tok/s against 18) and 2x above it at 4 rows
        // (34 to 41 tok/s), while repetitive text accepts 14 of 15 at 16 rows
        // (94 tok/s), so neither fixed width is right. Since issue #4260 the
        // width policy below replaces this comparator for Glimmer unless
        // `MLXCEL_DFLASH_ADAPTIVE_WIDTH=0`. The Qwen 3.5 DFlash
        // drafter declares no depth and the DSpark drafter prefers its
        // requested width, so both keep running at `block_size` unchanged.
        let mut width_controller = if self.drafter.prefer_requested_block_size() {
            None
        } else {
            self.drafter
                .configured_block_size()
                .filter(|&depth| depth > 1 && depth < block_size_cfg)
                .map(|depth| {
                    tracing::debug!(
                        requested = block_size_cfg,
                        configured = depth,
                        "DFlash verify width starts at the drafter's configured depth and \
                         widens to the requested ceiling only when a measurement window \
                         emits more tokens per millisecond there"
                    );
                    BlockThroughputController::new(block_size_cfg, depth)
                })
        };
        // Acceptance-aware width (issue #3410): for a target exact at every
        // width, each round's width maximizes expected tokens per measured
        // millisecond, down to a one-row classic step when no draft pays.
        let adaptive = super::width_policy::adaptive_width_enabled() && block_size_cfg > 1;
        let width_policy = if !adaptive {
            None
        } else if target.exact_at_every_verify_width() {
            Some(super::width_policy::ExpectedThroughputWidth::new(
                block_size_cfg,
            ))
        } else if target.adapts_over_probed_widths() {
            // Only the widths the gate measured, starting at the depth the
            // comparator above would start at (issue #4260).
            self.probed_widths.as_deref().map(|widths| {
                let widths: Vec<usize> = widths
                    .iter()
                    .copied()
                    .filter(|&w| w <= block_size_cfg)
                    .collect();
                let start = if self.drafter.prefer_requested_block_size() {
                    block_size_cfg
                } else {
                    self.drafter
                        .configured_block_size()
                        .unwrap_or(block_size_cfg)
                };
                let policy =
                    super::width_policy::ExpectedThroughputWidth::over_widths(&widths, start);
                // Repeating a paying round was measured on CUDA only (Qwen4
                // on GB10, issue #4400); Metal keeps the averages alone.
                if ffi::metal_is_available() {
                    policy
                } else {
                    policy.repeating_paying_rounds()
                }
            })
        } else {
            None
        };
        if width_policy.is_some() {
            width_controller = None;
        }
        self.drive(
            target,
            caches,
            LoopState {
                width_controller,
                width_policy,
                sampler_state: None,
                first_bonus,
                bonus: first_bonus,
                hidden: first_hidden,
                // `emitted` counts ALL tokens the caller will see, including
                // `first_bonus`, which is emitted before the loop.
                emitted: 1,
                logprobs: Vec::new(),
                diagnostics,
                capture_layer_ids,
                decode_start,
            },
            eos_token_ids,
            max_tokens,
            cancel,
            logprobs_config,
            observer,
        )
    }

    /// Continue a run that handed a classic run to the caller
    /// ([`DFlashRunOutput::handoff`], issue #4421).
    ///
    /// `classic_tokens` are the tokens the caller's decode step produced
    /// after the last token the run emitted, in order, `classic_rows` the
    /// drafter's hidden row of each of those steps (`[1, steps, dim]`, the
    /// rows [`SpeculativeTarget::concat_hidden_for_drafter`] gives for the
    /// same one-row forwards), and `classic_ms` the time the steps took.
    /// `caches` hold every one of the tokens except the last, the state a
    /// classic step leaves; the last is the next bonus. The observer is not
    /// shown these tokens: the caller streamed them.
    ///
    /// # Errors
    /// [`DrafterError::DraftFailed`] when no run is suspended, when
    /// `classic_tokens` is empty (the caller decodes at least one token
    /// before it resumes), or when `classic_rows` does not hold one row per
    /// token. The run stays suspended in the last two cases, so the caller
    /// can end it with [`Self::abandon_suspended`].
    #[allow(clippy::too_many_arguments)]
    pub fn resume_observed<T: SpeculativeTarget>(
        &mut self,
        target: &T,
        caches: &mut [T::Cache],
        classic_tokens: &[i32],
        classic_rows: UniquePtr<MlxArray>,
        classic_ms: f64,
        eos_token_ids: &[i32],
        max_tokens: usize,
        cancel: &AtomicBool,
        logprobs_config: &crate::sampling::LogprobsConfig,
        observer: &mut RoundObserver<'_>,
    ) -> Result<DFlashRunOutput, DrafterError> {
        if self.suspended.is_none() {
            return Err(DrafterError::DraftFailed {
                reason: "DFlash round loop resumed without a suspended run".to_string(),
            });
        }
        let Some(&last) = classic_tokens.last() else {
            return Err(DrafterError::DraftFailed {
                reason: "DFlash round loop resumed without a classic token".to_string(),
            });
        };
        let ran = classic_tokens.len();
        let rows = if classic_rows.is_null() {
            Vec::new()
        } else {
            ffi::array_shape(&classic_rows)
        };
        if rows.len() != 3 || rows[0] != 1 || rows[1] as usize != ran {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "DFlash round loop resumed with hidden rows of shape {rows:?} for {ran} \
                     classic tokens"
                ),
            });
        }
        let mut state = *self.suspended.take().expect("checked above");
        self.generated_tokens.extend_from_slice(classic_tokens);
        self.accept_lens.extend(std::iter::repeat_n(0, ran));
        state.emitted += ran;
        state.bonus = last;
        state.diagnostics.rounds += ran;
        state.diagnostics.classic_steps += ran;
        state.diagnostics.zero_accept_rounds += ran;
        state.diagnostics.handed_classic_steps += ran;
        state.diagnostics.handed_classic_time_ms += classic_ms;
        if let Some(policy) = &mut state.width_policy {
            let step_ms = policy.classic_cost_sample(ran, classic_ms, None);
            policy.record_classic_steps(ran, step_ms);
        }
        // The rows of the handed steps follow the ones the run had not
        // drafted from yet, as the rows of the loop's own classic steps do.
        state.hidden = if state.hidden.is_null() {
            classic_rows
        } else {
            crate::concatenate(&state.hidden, &classic_rows, 1)
        };
        self.drive(
            target,
            caches,
            state,
            eos_token_ids,
            max_tokens,
            cancel,
            logprobs_config,
            observer,
        )
    }

    /// The round loop proper, from `state` to the end of the run or to a
    /// [`ClassicHandoff`].
    #[allow(clippy::too_many_arguments)]
    fn drive<T: SpeculativeTarget>(
        &mut self,
        target: &T,
        caches: &mut [T::Cache],
        state: LoopState,
        eos_token_ids: &[i32],
        max_tokens: usize,
        cancel: &AtomicBool,
        logprobs_config: &crate::sampling::LogprobsConfig,
        observer: &mut RoundObserver<'_>,
    ) -> Result<DFlashRunOutput, DrafterError> {
        let LoopState {
            mut width_controller,
            mut width_policy,
            mut sampler_state,
            first_bonus,
            mut bonus,
            // Committed target hidden rows the drafter has not consumed yet:
            // the last drafted round's accepted rows, then one row per
            // classic step.
            mut hidden,
            mut emitted,
            // Per-token logprobs, index-aligned with `self.generated_tokens`
            // (which EXCLUDES the first bonus, whose logprob is the caller's
            // responsibility). Stays empty when logprobs are disabled.
            mut logprobs,
            mut diagnostics,
            capture_layer_ids,
            decode_start,
        } = state;
        let block_size_cfg = self.block_size as usize;
        let reproducible = stream_must_reproduce(&self.sampler);
        let sampled_verify =
            super::sampled_verify::uses_sampled_verify(self.drafter.as_ref(), &self.sampler);
        let mut classic_hidden: Vec<UniquePtr<MlxArray>> = Vec::new();

        loop {
            if emitted >= max_tokens {
                break;
            }
            // Cooperative cancellation: checked once per round (cheap —
            // a single relaxed atomic load), not per token. On a client
            // disconnect mid-burst the server flips `seq.cancelled` and
            // this loop bails out with the tokens emitted so far rather
            // than running the full `max_tokens` budget and
            // head-of-line-blocking the next request.
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            // Upstream: bs = min(block_total, max_tokens - emitted + 1)
            let remaining_plus_one = max_tokens - emitted + 1;
            let bs = match (&width_policy, &width_controller) {
                (Some(policy), _) => policy.decide(remaining_plus_one),
                (None, Some(controller)) => controller.decide(remaining_plus_one),
                (None, None) => block_size_cfg.min(remaining_plus_one),
            };
            // A width the exactness gate never measured (the budget clamp
            // narrowed the block below the probed widths) must not verify:
            // classic steps finish the remaining tokens (issue #4172).
            let unprobed = bs > 1
                && self
                    .probed_widths
                    .as_ref()
                    .is_some_and(|widths| !widths.contains(&bs));
            // A one-row round is a classic decode step, which only the width
            // policy asks for; otherwise a width of 1 drafts nothing.
            let classic_step = (bs == 1 && width_policy.is_some()) || unprobed;
            if bs <= 1 && !classic_step {
                break;
            }

            // ---- Classic steps ----
            // The width policy found no draft width that pays: run classic
            // decode steps back to back, pipelined, up to its next re-try
            // of the drafter. Their hidden rows queue for that draft.
            if classic_step {
                if unprobed {
                    // The fallback consumes the rest of the budget, so this
                    // fires at most once per run.
                    tracing::debug!(
                        width = bs,
                        probed = ?self.probed_widths,
                        "DFlash verify width not probed by the exactness gate; \
                         finishing with classic steps"
                    );
                }
                let steps = if unprobed {
                    max_tokens - emitted
                } else {
                    width_policy
                        .as_ref()
                        .map_or(1, |p| p.classic_run_len())
                        .min(max_tokens - emitted)
                };
                // Hand the run to the caller's decode step when it is long
                // enough (issue #4421). The caller's sampler and logprobs are
                // its own, so only a greedy run without logprobs is handed;
                // the first classic run of a policy stays here, because it
                // times the step the policy compares drafted rounds against.
                if self.classic_handoff
                    && !sampled_verify
                    && !logprobs_config.enabled
                    && steps >= HANDOFF_MIN_STEPS
                    && (unprobed
                        || width_policy
                            .as_ref()
                            .is_some_and(|policy| policy.classic_step_measured()))
                {
                    // The rows the drafter has not read yet wait with the run.
                    if !classic_hidden.is_empty() {
                        let mut rows: Vec<&MlxArray> = hidden.as_ref().into_iter().collect();
                        rows.extend(classic_hidden.iter().map(|row| &**row));
                        hidden = crate::concatenate_many(&rows, 1);
                    }
                    diagnostics.emitted_tokens = self.generated_tokens.len();
                    diagnostics.total_decode_time_ms =
                        decode_start.elapsed().as_secs_f64() * 1000.0;
                    // A run that reaches the end of the emission budget, the
                    // unprobed tail or a policy run the budget cut short,
                    // has nothing to come back to: the caller finishes the
                    // request and need not capture the drafter's rows.
                    let handoff = ClassicHandoff {
                        steps,
                        resumes: !unprobed && emitted + steps < max_tokens,
                    };
                    let reported = diagnostics.clone();
                    self.suspended = Some(Box::new(LoopState {
                        width_controller,
                        width_policy,
                        sampler_state,
                        first_bonus,
                        bonus,
                        hidden,
                        emitted,
                        logprobs,
                        diagnostics,
                        capture_layer_ids,
                        decode_start,
                    }));
                    return Ok(DFlashRunOutput {
                        tokens: Vec::new(),
                        logprobs: Vec::new(),
                        accept_lens: Vec::new(),
                        stats: build_zero_stats(),
                        diagnostics: reported,
                        handoff: Some(handoff),
                    });
                }
                let run = super::classic_steps::run_classic_steps(
                    target,
                    caches,
                    &capture_layer_ids,
                    bonus,
                    steps,
                    eos_token_ids,
                    cancel,
                    logprobs_config,
                    super::classic_steps::ClassicRule {
                        sampler: &self.sampler,
                        sampled: sampled_verify,
                        history: if sampled_verify && self.sampler.needs_token_history() {
                            self.history_from(first_bonus)
                        } else {
                            Vec::new()
                        },
                        state: &mut sampler_state,
                        base_position: self
                            .prompt_len
                            .map(|len| len + 1 + self.generated_tokens.len()),
                        reproducible,
                    },
                    observer,
                );
                diagnostics.verify_time_ms += run.elapsed_ms;
                let ran = run.tokens.len();
                diagnostics.rounds += ran;
                diagnostics.classic_steps += ran;
                diagnostics.zero_accept_rounds += ran;
                self.accept_lens.extend(std::iter::repeat_n(0, ran));
                if let Some(policy) = &mut width_policy {
                    let elapsed_ms = run.elapsed_ms;
                    #[cfg(test)]
                    let elapsed_ms = self
                        .policy_ms_per_row
                        .map_or(elapsed_ms, |ms| ms * ran as f64);
                    let step_ms = policy.classic_cost_sample(ran, elapsed_ms, run.step_ms);
                    policy.record_classic_steps(ran, step_ms);
                }
                classic_hidden.extend(run.hidden);
                if logprobs_config.enabled {
                    logprobs.extend(run.logprobs);
                }
                self.generated_tokens.extend_from_slice(&run.tokens);
                emitted += ran;
                if let Some(last) = run.tokens.last() {
                    bonus = *last;
                }
                if run.ended || ran == 0 || emitted >= max_tokens {
                    break;
                }
                if crate::memory::should_clear_cache_at(
                    emitted,
                    crate::memory::cache_clear_interval(),
                ) {
                    ffi::clear_memory_cache();
                }
                continue;
            }

            let round_started = Instant::now();

            // ---- Draft ----
            if !classic_hidden.is_empty() {
                let mut rows: Vec<&MlxArray> = vec![&hidden];
                rows.extend(classic_hidden.iter().map(|row| &**row));
                hidden = crate::concatenate_many(&rows, 1);
                classic_hidden.clear();
            }
            let phase_start = Instant::now();
            let draft_tokens_arr = self.drafter.draft_block_array(
                bonus,
                Some(hidden.as_ref().expect("hidden must be Some")),
                bs,
                &self.sampler,
            )?;
            // Keep proposals on-device for the target verify input. This is
            // the main upstream parity point: Python does not copy
            // `draft_tokens` to host until `_speculative_walk`; it feeds the
            // array directly into `mx.concatenate([bonus, draft_tokens])`.
            let draft_tokens_arr = ffi::astype(&draft_tokens_arr, crate::dtype::INT32);
            ffi::async_eval(&draft_tokens_arr);
            diagnostics.draft_time_ms += phase_start.elapsed().as_secs_f64() * 1000.0;
            let draft_shape = ffi::array_shape(&draft_tokens_arr);
            debug_assert_eq!(
                draft_shape,
                vec![1, (bs - 1) as i32],
                "DFlash drafter must produce [1, bs - 1] proposal ids"
            );

            // ---- Verify ----
            // Build the verify input `[bonus, d_0, ..., d_{bs - 2}]`.
            let bonus_arr = ffi::from_slice_i32(&[bonus], &[1, 1]);
            let verify_input = crate::concatenate(&bonus_arr, &draft_tokens_arr, 1);
            let phase_start = Instant::now();
            let verify_out = target.verify_forward_with_capture_layers(
                &verify_input,
                caches,
                &capture_layer_ids,
            );
            diagnostics.verify_time_ms += phase_start.elapsed().as_secs_f64() * 1000.0;

            // ---- Argmax of the target's per-position logits ----
            // The target tokens of a greedy request, and of any request whose
            // drafter does not support sampled verify; a sampled run replaces
            // them below.
            let verify_logits = target.verify_logits(&verify_out);
            let phase_start = Instant::now();
            // The request's token bias first, as classic decode applies it,
            // so a suppressed placeholder id (issue #350, Muse Glimmer) cannot
            // win a verify position. An empty bias skips the edit.
            let biased_logits = (!self.sampler.token_bias.is_empty()).then(|| {
                crate::sampling::apply_token_bias(verify_logits, &self.sampler.token_bias)
            });
            let verify_logits = biased_logits.as_deref().unwrap_or(verify_logits);
            let target_tokens_arr = argmax_logits_to_array(verify_logits, bs as i32);

            // Build the next round's hidden graph before host materialization,
            // then async-evaluate it together with target tokens. This mirrors
            // upstream `mx.async_eval(target_tokens, hidden)` and lets hidden
            // preparation overlap the host-side speculative walk.
            let hidden_phase_start = Instant::now();
            let full_hidden = target.concat_hidden_for_drafter(&verify_out);
            diagnostics.hidden_concat_time_ms +=
                hidden_phase_start.elapsed().as_secs_f64() * 1000.0;
            // SAFETY: both arrays are live for the duration of this call, and
            // the FFI bridge consumes the stack pointer slice synchronously to
            // schedule MLX evaluation.
            unsafe {
                let evals: [*const MlxArray; 2] = [
                    target_tokens_arr.as_ref().expect("target tokens") as *const MlxArray,
                    full_hidden.as_ref().expect("full hidden") as *const MlxArray,
                ];
                ffi::async_eval_all(&evals);
            }
            let (draft_tokens, target_tokens) = materialize_draft_and_target_tokens(
                &draft_tokens_arr,
                &target_tokens_arr,
                bs - 1,
                bs,
            );
            // A deterministic draft under sampling: the target tokens are
            // the sampler's draws, so the walk keeps plain sampling's
            // distribution (issue #3436). The sampler applies the token bias
            // itself, so it reads the raw logits, as a classic step's does: a
            // bias applied twice here and once there would let the time the
            // width policy switches change the text (issue #4260).
            let (target_tokens, sampled_logits) = if sampled_verify {
                let history: Vec<i32> = if self.sampler.needs_token_history() {
                    self.history_from(first_bonus)
                } else {
                    Vec::new()
                };
                // Row 0 follows the first bonus and every emitted token.
                let base_position = self
                    .prompt_len
                    .map(|len| len + 1 + self.generated_tokens.len());
                let (tokens, adjusted) = super::sampled_verify::sample_verify_rows(
                    target.verify_logits(&verify_out),
                    &draft_tokens,
                    &self.sampler,
                    history,
                    &mut sampler_state,
                    base_position,
                );
                (tokens, Some(adjusted))
            } else {
                (target_tokens, None)
            };
            diagnostics.target_argmax_time_ms += phase_start.elapsed().as_secs_f64() * 1000.0;

            // Per-position log-probability data, aligned 1:1 with
            // `target_tokens`. `None` (zero-overhead — no slicing, no
            // log-softmax) when logprobs are disabled.
            let phase_start = Instant::now();
            // Sampled rows report from the sampler-adjusted logits, as
            // plain decode does (penalties and bias applied, issue #3436).
            let target_logprobs = per_position_logprobs(
                sampled_logits.as_deref().unwrap_or(verify_logits),
                &target_tokens,
                logprobs_config,
            );
            diagnostics.logprobs_time_ms += phase_start.elapsed().as_secs_f64() * 1000.0;

            // ---- Walk ----
            let budget = max_tokens.saturating_sub(emitted);
            let phase_start = Instant::now();
            let (accepted, new_tokens) = speculative_walk(&draft_tokens, &target_tokens, budget);
            diagnostics.walk_time_ms += phase_start.elapsed().as_secs_f64() * 1000.0;
            self.accept_lens.push(accepted as u32);
            // Per-round transcript, at `debug` (issue #1935). Every field is
            // already on the host, so an enabled callsite costs no device work
            // and a disabled one costs the level check: `bonus` followed by
            // `draft_tokens` IS the verify input, and `target_tokens` is the
            // block argmax the walk just consumed. With this a served run's
            // round algebra (whether the next round's bonus follows from this
            // round's emission, whether the kept prefix is what the caches
            // hold) is checkable offline against a classic transcript, with no
            // GPU and nothing replayed. That is what separates a round-loop or
            // wrapper defect from a target-forward one.
            tracing::debug!(
                round = diagnostics.rounds,
                bs,
                bonus,
                ?draft_tokens,
                ?target_tokens,
                accepted,
                ?new_tokens,
                "DFlash round transcript"
            );
            diagnostics.rounds += 1;
            diagnostics.proposed_tokens += draft_tokens.len();
            diagnostics.accepted_tokens += accepted;
            if accepted == 0 {
                diagnostics.zero_accept_rounds += 1;
            } else if accepted == draft_tokens.len() {
                diagnostics.full_accept_rounds += 1;
            } else {
                diagnostics.partial_accept_rounds += 1;
            }

            // ---- Emit ----
            // Track EOS in the same loop body so we can stop early
            // exactly the way the upstream `for tok in new_tokens` yields
            // tokens one at a time. `new_tokens[i] == target_tokens[i]`
            // for every `i` (accepted draft tokens matched the target by
            // construction; the final entry is the target's bonus), so
            // `target_logprobs[i]` is the correct log-probability for
            // `new_tokens[i]`.
            let mut ended = false;
            let (seen, seen_logprobs) = (self.generated_tokens.len(), logprobs.len());
            for (i, tok) in new_tokens.iter().enumerate() {
                self.generated_tokens.push(*tok);
                if logprobs_config.enabled {
                    // Defensive `.get(i)`: `target_logprobs` is aligned
                    // 1:1 with `target_tokens` (length `bs`) and
                    // `new_tokens.len() <= bs`, so `i` is always in
                    // range — a missing entry degrades to `None` rather
                    // than panicking.
                    let lp = target_logprobs.as_ref().and_then(|v| v.get(i).cloned());
                    logprobs.push(lp);
                }
                emitted += 1;
                if eos_token_ids.contains(tok) {
                    ended = true;
                    break;
                }
                if emitted >= max_tokens {
                    break;
                }
            }
            // Feed the width comparator what this round delivered against
            // what it cost, the same window sums the MTP loop reads.
            if let Some(controller) = &mut width_controller {
                controller.record_round(
                    bs,
                    new_tokens.len(),
                    round_started.elapsed().as_secs_f64() * 1000.0,
                );
            }
            if let Some(policy) = &mut width_policy {
                let round_ms = round_started.elapsed().as_secs_f64() * 1000.0;
                #[cfg(test)]
                let round_ms = self.policy_ms_per_row.map_or(round_ms, |ms| ms * bs as f64);
                policy.record_round(bs, accepted, round_ms);
            }
            // After the round is timed: the caller's work is no part of what
            // this width costs. A classic run hands its tokens over while the
            // next step runs on the device, so there it costs no time either
            // unless it outlasts that step.
            ended |= observer(
                0,
                &self.generated_tokens[seen..],
                &logprobs[seen_logprobs..],
            )
            .is_break();
            // The round the run ends on: the bonus row and one row per token
            // emitted before the last stay, for a target whose state outlives
            // the run (issue #4421).
            let ending = ended || emitted >= max_tokens;
            let kept = self.generated_tokens.len() - seen;
            if ending && kept < bs && kept > 0 && target.rolls_back_final_round() {
                let phase_start = Instant::now();
                target.rollback_partial(caches, &verify_out, kept as i32 - 1, bs as i32);
                diagnostics.rollback_time_ms += phase_start.elapsed().as_secs_f64() * 1000.0;
            }
            if ended {
                break;
            }

            // ---- Update bonus + next-round hidden ----
            //
            // Upstream:
            //   if accepted < bs - 1:
            //       hidden = hidden[:, : accepted + 1, :]
            //   b = new_tokens[-1] if new_tokens else b
            //
            // Whether `accepted < bs - 1` or not, the next round's
            // drafter input is the captured hidden row at position
            // `accepted`. We materialize that row via
            // `concat_hidden_for_drafter` so the round loop never has to
            // know the per-layer hidden topology.
            if let Some(last) = new_tokens.last() {
                bonus = *last;
            }

            if emitted >= max_tokens {
                break;
            }

            // Full-accept keeps the already-built [1, bs, dim] tensor;
            // partial-accept slices to [1, accepted+1, dim] so the drafter's
            // cross-attention only sees the validated context.
            if (accepted as i32) < (bs as i32) - 1 {
                let full_shape = ffi::array_shape(&full_hidden);
                debug_assert_eq!(
                    full_shape.len(),
                    3,
                    "concat_hidden_for_drafter must return a 3D [1, bs, dim] tensor"
                );
                hidden = ffi::slice(
                    &full_hidden,
                    &[0, 0, 0],
                    &[full_shape[0], accepted as i32 + 1, full_shape[2]],
                );
            } else {
                hidden = full_hidden;
            }

            // ---- Rollback (only on partial acceptance) ----
            //
            // The verify forward advanced the target's caches by `bs`
            // tokens. We accepted `accepted` drafter proposals plus one
            // bonus → keep `accepted + 1` positions; the remaining
            // `bs - (accepted + 1)` cache positions must be rolled back.
            //
            // For Qwen 3.5 (hybrid Mamba+Transformer), rollback is
            // dual: KV trim for attention layers + GDN state replay for
            // linear-attention layers. The target trait method handles
            // both.
            if accepted < bs - 1 {
                let phase_start = Instant::now();
                target.rollback_partial(caches, &verify_out, accepted as i32, bs as i32);
                diagnostics.rollback_time_ms += phase_start.elapsed().as_secs_f64() * 1000.0;
            }

            // Periodic memory cache clear, backend-aware cadence (#627): disabled
            // by default on CUDA, 256 on Metal/CPU, MLXCEL_CACHE_CLEAR_INTERVAL
            // overrides. The should_clear_cache_at guard also drops the clear at
            // emitted == 0 that the old `emitted % 256 == 0` fired.
            if crate::memory::should_clear_cache_at(emitted, crate::memory::cache_clear_interval())
            {
                ffi::clear_memory_cache();
            }
        }

        if let Some(policy) = &width_policy {
            tracing::debug!(policy = %policy.summary(), "DFlash acceptance-aware verify width");
        }
        let decode_elapsed = decode_start.elapsed();
        diagnostics.emitted_tokens = self.generated_tokens.len();
        diagnostics.total_decode_time_ms = decode_elapsed.as_secs_f64() * 1000.0;

        let stats = GenerationStats {
            prompt_tokens: 0,
            generated_tokens: self.generated_tokens.len(),
            prefill_time_ms: 0.0,
            decode_time_ms: diagnostics.total_decode_time_ms,
            prefill_tok_per_sec: 0.0,
            decode_tok_per_sec: tokens_per_second(self.generated_tokens.len(), decode_elapsed),
        };

        Ok(DFlashRunOutput {
            tokens: std::mem::take(&mut self.generated_tokens),
            logprobs,
            accept_lens: std::mem::take(&mut self.accept_lens),
            stats,
            diagnostics,
            handoff: None,
        })
    }
}

/// Per-position argmax over `logits` of shape `[1, seq_len, vocab]`.
///
/// Equivalent to upstream `sampler(verify_out.logits)` with the greedy
/// `sampler = argmax(axis=-1)`. A request that samples or carries penalties
/// draws its verify rows through [`super::sampled_verify`] instead, when its
/// drafter supports that.
///
/// This argmax is raw: it applies no token bias. The round loop's verify
/// step applies the request's bias before calling it (issue #350; Muse
/// Glimmer suppresses its multimodal placeholder ids and runs this loop,
/// issue #4132), so a suppressed id cannot win a verify position. The
/// classic steps in `classic_steps.rs` apply it the same way.
pub(super) fn argmax_logits_to_array(logits: &MlxArray, seq_len: i32) -> UniquePtr<MlxArray> {
    let shape = ffi::array_shape(logits);
    debug_assert!(shape.len() == 3, "expected [1, seq_len, vocab] logits");
    debug_assert_eq!(shape[1], seq_len, "logits seq dim must match block_size");
    ffi::argmax_last_axis(logits)
}

/// Whether a stream's text must not depend on when the width policy switches
/// kernels (see [`SpeculativeTarget::classic_step_forward`]): it is greedy, or
/// it carries a seed and a repeat of the request should print the same text.
pub(super) fn stream_must_reproduce(sampler: &SamplingConfig) -> bool {
    super::drafter::sampler_is_greedy(sampler) || sampler.seed.is_some()
}

/// Materialize draft and target tokens with one combined device→host copy.
///
/// Mirrors upstream `_speculative_walk`, which concatenates flattened
/// `draft_tokens` and `target_tokens` before calling `.tolist()`. Keeping the
/// draft proposals device-side until this point avoids an early sync between
/// draft and verify, and concatenating both token arrays here avoids two
/// separate host copies.
fn materialize_draft_and_target_tokens(
    draft_tokens: &MlxArray,
    target_tokens: &MlxArray,
    n_draft: usize,
    n_target: usize,
) -> (Vec<i32>, Vec<i32>) {
    let draft_i32 = ffi::astype(draft_tokens, crate::dtype::INT32);
    let target_i32 = ffi::astype(target_tokens, crate::dtype::INT32);
    let draft_flat = ffi::reshape(&draft_i32, &[n_draft as i32]);
    let target_flat = ffi::reshape(&target_i32, &[n_target as i32]);
    let combined = crate::concatenate(&draft_flat, &target_flat, 0);
    let mut combined_vec = super::materialize_argmax_i32_vec(&combined, n_draft + n_target);
    let target_vec = combined_vec.split_off(n_draft);
    (combined_vec, target_vec)
}

/// Compute per-position [`crate::sampling::TokenLogprobData`] for a
/// `[1, seq_len, vocab]` verify-logits tensor, one entry per position
/// aligned 1:1 with `target_tokens`.
///
/// `logits` must be the row each token was picked from, as classic decode
/// passes to `compute_logprobs`: the sampler-adjusted rows of a sampled
/// verify (token bias and penalties applied, no temperature), or the biased
/// verify logits where the target token is their argmax.
///
/// Returns `None` when `logprobs_config.enabled` is false (the
/// zero-overhead path — no slicing, no log-softmax).
pub(super) fn per_position_logprobs(
    logits: &MlxArray,
    target_tokens: &[i32],
    logprobs_config: &crate::sampling::LogprobsConfig,
) -> Option<Vec<crate::sampling::TokenLogprobData>> {
    if !logprobs_config.enabled {
        return None;
    }
    let shape = ffi::array_shape(logits);
    debug_assert!(shape.len() == 3, "expected [1, seq_len, vocab] logits");
    let vocab = shape[2];
    let mut out: Vec<crate::sampling::TokenLogprobData> = Vec::with_capacity(target_tokens.len());
    for (pos, &tok) in target_tokens.iter().enumerate() {
        // Slice position `pos` to a `[1, vocab]` tensor — the shape
        // `compute_logprobs` expects.
        let pos_i32 = pos as i32;
        let pos_logits_3d = ffi::slice(logits, &[0, pos_i32, 0], &[1, pos_i32 + 1, vocab]);
        let pos_logits = ffi::reshape(&pos_logits_3d, &[1, vocab]);
        // `compute_logprobs` returns `Some` here because
        // `logprobs_config.enabled` is true (checked above); the
        // `unwrap_or` is a defensive fallback that should never fire.
        let lp = crate::sampling::compute_logprobs(&pos_logits, tok, logprobs_config).unwrap_or(
            crate::sampling::TokenLogprobData {
                token_id: tok,
                logprob: 0.0,
                top_alternatives: Vec::new(),
            },
        );
        out.push(lp);
    }
    Some(out)
}

/// Zero generation stats, used when [`DFlashGenerator::run`] short-circuits
/// (e.g. `max_tokens <= 1`).
fn build_zero_stats() -> GenerationStats {
    GenerationStats {
        prompt_tokens: 0,
        generated_tokens: 0,
        prefill_time_ms: 0.0,
        decode_time_ms: 0.0,
        prefill_tok_per_sec: 0.0,
        decode_tok_per_sec: 0.0,
    }
}

/// Compute decode throughput in tokens/sec, guarding against
/// divide-by-zero when the loop runs for less than a measurable
/// interval.
fn tokens_per_second(tokens: usize, elapsed: Duration) -> f64 {
    let secs = elapsed.as_secs_f64();
    if secs > 0.0 {
        tokens as f64 / secs
    } else {
        0.0
    }
}

#[cfg(test)]
#[path = "round_loop_handoff_tests.rs"]
mod handoff_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drafter::{DrafterKind, SharedKv};
    use crate::generate::LanguageModel;
    use crate::layers::KVCache;
    use crate::weights::WeightMap;
    use std::cell::Cell;
    use std::ops::ControlFlow;
    use std::rc::Rc;

    /// Sanity: walk accepts the full prefix when drafter matches target
    /// position-by-position, and the bonus is the target's choice at
    /// position `accepted = K - 1` (i.e. one past the last proposal).
    #[test]
    fn speculative_walk_accepts_full_prefix() {
        let draft = vec![10, 20, 30];
        // Target has one more position than draft (the verify pass
        // outputs K logit positions over K input tokens).
        let target = vec![10, 20, 30, 99];
        let (accepted, new_tokens) = speculative_walk(&draft, &target, 100);
        assert_eq!(accepted, 3, "all proposals match");
        assert_eq!(new_tokens, vec![10, 20, 30, 99]);
    }

    /// Walk truncates `new_tokens` to `budget`. This pins the
    /// `(d[:acc] + [t[acc]])[:budget]` upstream slice semantics.
    #[test]
    fn speculative_walk_truncates_to_budget() {
        let draft = vec![10, 20, 30];
        let target = vec![10, 20, 30, 99];
        let (_, new_tokens) = speculative_walk(&draft, &target, 2);
        assert_eq!(new_tokens.len(), 2, "must respect budget");
        assert_eq!(new_tokens, vec![10, 20]);
    }

    /// Walk stops at the first mismatch and takes the target's choice
    /// at that position. This is the load-bearing greedy semantics.
    #[test]
    fn speculative_walk_stops_at_first_mismatch() {
        let draft = vec![10, 20, 30];
        let target = vec![10, 25, 30, 99];
        let (accepted, new_tokens) = speculative_walk(&draft, &target, 100);
        assert_eq!(accepted, 1, "mismatch at position 1");
        // Accepted prefix + bonus from target at divergence position.
        assert_eq!(new_tokens, vec![10, 25]);
    }

    /// Zero acceptance: bonus is the target's choice at position 0.
    #[test]
    fn speculative_walk_zero_accept_returns_single_bonus() {
        let draft = vec![10, 20, 30];
        let target = vec![99, 25, 30, 42];
        let (accepted, new_tokens) = speculative_walk(&draft, &target, 100);
        assert_eq!(accepted, 0);
        assert_eq!(new_tokens, vec![99]);
    }

    /// Empty draft is a degenerate case (block_size == 1) that the round
    /// loop short-circuits on; we still pin walk's behavior for it.
    #[test]
    fn speculative_walk_empty_draft_returns_target_first_token() {
        let draft: Vec<i32> = Vec::new();
        let target = vec![42];
        let (accepted, new_tokens) = speculative_walk(&draft, &target, 100);
        assert_eq!(accepted, 0);
        assert_eq!(new_tokens, vec![42]);
    }

    // ============================================================
    // Synthetic target + drafter test fixtures
    //
    // The fixtures below pin the round-loop control flow without
    // dragging the FFI-backed `Qwen35Model` into the test crate. They
    // are deliberately small (no real attention or matmul) so the
    // tests run on every developer workstation regardless of MLX
    // availability beyond the basic FFI surface mlxcel-core already
    // links against.
    //
    // Greedy-parity invariant (pinned by `greedy_parity_*` tests):
    //   At temp = 0.0, the round loop is byte-identical to a
    //   drafter-less greedy generator over the same target — the
    //   target's argmax determines both the accept threshold and the
    //   bonus token at every position.
    // ============================================================

    /// Synthetic target cache: a single i32 offset that counts how many
    /// tokens have been "advanced" through the cache. Just enough state
    /// to verify the rollback hook trims by the expected amount.
    #[derive(Debug, Default)]
    struct SyntheticCache {
        offset: i32,
    }

    /// Verify-pass output for the synthetic target. Stores the verify
    /// input length so `rollback_partial` can recompute the trim
    /// amount, and the per-position argmax sequence the round loop
    /// will consume.
    struct SyntheticVerifyOut {
        /// Logits of shape `[1, K, vocab]` where K = verify input length.
        logits: UniquePtr<MlxArray>,
        /// The synthetic captured-hidden tensor of shape
        /// `[1, K, concat_hidden_dim]`. The synthetic target builds
        /// this deterministically from the verify input.
        captured_hidden: UniquePtr<MlxArray>,
        /// Verify input length (== block_size for the round loop's call).
        verify_len: i32,
    }

    /// Driver function shape: given a `position` index in the verify
    /// block (0-based: 0 is the bonus, 1..K are the masked proposal
    /// positions), return the target's argmax token at that position.
    /// The round-loop test seeds this so the accept pattern is
    /// deterministic.
    ///
    /// The closure also receives the current bonus token so synthetic
    /// targets can model "argmax depends on previous token" patterns
    /// (which is what a real causal LM does).
    type SyntheticArgmaxFn = dyn Fn(i32, i32) -> i32;

    /// Synthetic target implementing [`SpeculativeTarget`] over the
    /// trivial `SyntheticCache`.
    struct SyntheticTarget {
        capture_layer_ids: Vec<usize>,
        concat_hidden_dim: i32,
        argmax_fn: Box<SyntheticArgmaxFn>,
        /// Recorded rollback events: `(accepted, block_size)` pairs.
        /// Tests inspect this slice to confirm rollback_partial is
        /// called exactly on the partial-acceptance rounds.
        rollback_events: Rc<Cell<Vec<(i32, i32)>>>,
        /// Recorded verify-input lengths. Tests inspect this to confirm
        /// the round loop calls `verify_forward` with the expected `K`.
        verify_call_lens: Rc<Cell<Vec<i32>>>,
        /// Recorded capture-layer id slices received by
        /// `verify_forward_with_capture_layers`.
        verify_capture_layer_ids: Rc<Cell<Vec<Vec<usize>>>>,
        /// Current bonus that was sent into the last verify call. Used
        /// to derive per-position target tokens deterministically.
        last_bonus: Rc<Cell<i32>>,
    }

    impl SyntheticTarget {
        fn new<F: Fn(i32, i32) -> i32 + 'static>(
            capture_layer_ids: Vec<usize>,
            concat_hidden_dim: i32,
            argmax_fn: F,
        ) -> Self {
            Self {
                capture_layer_ids,
                concat_hidden_dim,
                argmax_fn: Box::new(argmax_fn),
                rollback_events: Rc::new(Cell::new(Vec::new())),
                verify_call_lens: Rc::new(Cell::new(Vec::new())),
                verify_capture_layer_ids: Rc::new(Cell::new(Vec::new())),
                last_bonus: Rc::new(Cell::new(0)),
            }
        }

        fn rollback_events(&self) -> Vec<(i32, i32)> {
            let v = self.rollback_events.take();
            self.rollback_events.set(v.clone());
            v
        }

        fn verify_call_lens(&self) -> Vec<i32> {
            let v = self.verify_call_lens.take();
            self.verify_call_lens.set(v.clone());
            v
        }

        fn verify_capture_layer_ids(&self) -> Vec<Vec<usize>> {
            let v = self.verify_capture_layer_ids.take();
            self.verify_capture_layer_ids.set(v.clone());
            v
        }
    }

    impl SpeculativeTarget for SyntheticTarget {
        type Cache = SyntheticCache;
        type VerifyOut = SyntheticVerifyOut;

        fn capture_layer_ids(&self) -> &[usize] {
            &self.capture_layer_ids
        }

        fn verify_forward(
            &self,
            verify_input: &MlxArray,
            caches: &mut [Self::Cache],
        ) -> Self::VerifyOut {
            let shape = ffi::array_shape(verify_input);
            let k = shape[1];
            // Record the call length for test inspection.
            let mut lens = self.verify_call_lens.take();
            lens.push(k);
            self.verify_call_lens.set(lens);

            // Advance the synthetic caches by K positions.
            for c in caches.iter_mut() {
                c.offset += k;
            }

            // Build the target's per-position argmax. We need to know
            // the verify-input token at every position to feed the
            // synthetic `argmax_fn`. Read the input back via per-cell
            // scalar extraction.
            let mut target_tokens: Vec<i32> = Vec::with_capacity(k as usize);
            for s in 0..k {
                let cell = ffi::slice(verify_input, &[0, s], &[1, s + 1]);
                let scalar = ffi::reshape(&cell, &[]);
                target_tokens.push(ffi::item_i32(&scalar));
            }

            // Synthesize argmax tokens position-by-position. Position
            // index `s` is fed the verify-input token at that position
            // as "previous token" context.
            let argmax: Vec<i32> = (0..k as usize)
                .map(|s| (self.argmax_fn)(s as i32, target_tokens[s]))
                .collect();

            // Build a one-hot logits tensor: at position s, the channel
            // index `argmax[s]` is +10.0, all others are -10.0. The
            // vocab is generously sized so synthetic argmax chains and
            // mismatch sentinels both fit without overflow.
            const VOCAB: usize = 1024;
            let mut buf = vec![-10.0f32; k as usize * VOCAB];
            for s in 0..k as usize {
                let id = argmax[s];
                debug_assert!(
                    (0..VOCAB as i32).contains(&id),
                    "synthetic test token out of vocab: got {id}, vocab = {VOCAB}"
                );
                buf[s * VOCAB + id as usize] = 10.0;
            }
            let logits = ffi::from_slice_f32(&buf, &[1, k, VOCAB as i32]);

            // Record the bonus the loop sent (verify position 0).
            self.last_bonus.set(target_tokens[0]);

            // Synthetic captured hidden: a deterministic ramp tensor of
            // shape `[1, K, concat_hidden_dim]` that any later
            // `concat_hidden_for_drafter` slice can reproduce.
            let hidden = ffi::zeros(&[1, k, self.concat_hidden_dim], crate::dtype::FLOAT32);

            SyntheticVerifyOut {
                logits,
                captured_hidden: hidden,
                verify_len: k,
            }
        }

        fn verify_forward_with_capture_layers(
            &self,
            verify_input: &MlxArray,
            caches: &mut [Self::Cache],
            capture_layer_ids: &[usize],
        ) -> Self::VerifyOut {
            let mut ids = self.verify_capture_layer_ids.take();
            ids.push(capture_layer_ids.to_vec());
            self.verify_capture_layer_ids.set(ids);
            self.verify_forward(verify_input, caches)
        }

        fn rollback_partial(
            &self,
            caches: &mut [Self::Cache],
            verify_out: &Self::VerifyOut,
            accepted: i32,
            block_size: i32,
        ) {
            // The round loop guarantees `accepted < block_size - 1`
            // when rollback_partial is called. Trim by the same
            // formula as the real target.
            let n = accepted + 1;
            let trim = block_size - n;
            for c in caches.iter_mut() {
                c.offset -= trim;
            }
            // Record the event for test inspection. Drop the verify_out
            // reference; we only use its `verify_len` field as a sanity
            // probe.
            debug_assert_eq!(verify_out.verify_len, block_size);
            let mut ev = self.rollback_events.take();
            ev.push((accepted, block_size));
            self.rollback_events.set(ev);
        }

        fn concat_hidden_for_drafter(&self, verify_out: &Self::VerifyOut) -> UniquePtr<MlxArray> {
            // Return the full captured hidden tensor; the round loop
            // does its own axis-1 slice on partial accept.
            ffi::slice(
                &verify_out.captured_hidden,
                &[0, 0, 0],
                &[1, verify_out.verify_len, self.concat_hidden_dim],
            )
        }

        fn verify_logits<'a>(&self, verify_out: &'a Self::VerifyOut) -> &'a MlxArray {
            verify_out.logits.as_ref().expect("logits must be Some")
        }
    }

    /// A `LanguageModel` shim used only by `Drafter::bind`'s
    /// `embed_tokens` capability smoke-test. Forwards a trivial one-hot
    /// embedding so the bind path returns `Ok(())` without exercising
    /// any real attention or matmul.
    struct EmbedOnlyLm;

    impl LanguageModel for EmbedOnlyLm {
        fn forward(
            &self,
            _input_ids: &MlxArray,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            ffi::zeros(&[1, 1, 1], crate::dtype::FLOAT32)
        }
        fn make_caches(&self) -> Vec<KVCache> {
            Vec::new()
        }
        fn num_layers(&self) -> usize {
            0
        }
        fn eos_token_ids(&self) -> Vec<i32> {
            Vec::new()
        }
        fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
            let shape = ffi::array_shape(input_ids);
            Some(ffi::zeros(&[shape[0], shape[1], 1], crate::dtype::FLOAT32))
        }
    }

    /// Synthetic drafter that returns a fixed-length proposal sequence
    /// at every `draft_block` call. The proposals are generated by a
    /// caller-supplied closure so each test can pin a specific
    /// accept pattern.
    type SyntheticProposeFn = dyn FnMut(i32, usize) -> Vec<i32>;

    struct SyntheticDrafter {
        propose: Box<SyntheticProposeFn>,
        bind_calls: u32,
        reset_calls: u32,
        target_layer_ids: Option<Vec<usize>>,
        /// `configured_block_size()` answer; `None` keeps the trait default.
        configured_depth: Option<usize>,
        /// `prefer_requested_block_size()` answer.
        prefer_requested: bool,
        /// Row count (`shape[1]`) of the `hidden` tensor each `draft_block`
        /// call received, in call order. A DSpark drafter appends every
        /// row to its own context cache, so the DSpark parity test pins
        /// that the first round sees the whole prompt and every later
        /// round sees exactly the rows committed since.
        seen_hidden_rows: Rc<Cell<Vec<i32>>>,
    }

    impl SyntheticDrafter {
        fn new<F: FnMut(i32, usize) -> Vec<i32> + 'static>(propose: F) -> Self {
            Self {
                propose: Box::new(propose),
                bind_calls: 0,
                reset_calls: 0,
                target_layer_ids: None,
                configured_depth: None,
                prefer_requested: false,
                seen_hidden_rows: Rc::new(Cell::new(Vec::new())),
            }
        }

        fn with_target_layer_ids(mut self, target_layer_ids: Vec<usize>) -> Self {
            self.target_layer_ids = Some(target_layer_ids);
            self
        }

        fn with_configured_depth(mut self, depth: usize, prefer_requested: bool) -> Self {
            self.configured_depth = Some(depth);
            self.prefer_requested = prefer_requested;
            self
        }

        fn hidden_rows_recorder(&self) -> Rc<Cell<Vec<i32>>> {
            self.seen_hidden_rows.clone()
        }
    }

    impl Drafter for SyntheticDrafter {
        fn bind(&mut self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
            // Trigger the same `embed_tokens` smoke-test the real
            // DFlashDrafter performs.
            let dummy = ffi::from_slice_i32(&[0_i32], &[1, 1]);
            let embedded = target.embed_tokens(&dummy);
            if embedded.is_none() {
                return Err(DrafterError::BindFailed {
                    reason: "embed_tokens missing on test target".to_string(),
                });
            }
            self.bind_calls += 1;
            Ok(())
        }

        fn reset(&mut self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
            self.bind(target)?;
            self.reset_calls += 1;
            Ok(())
        }

        fn dflash_target_layer_ids(&self) -> Option<&[usize]> {
            self.target_layer_ids.as_deref()
        }

        fn configured_block_size(&self) -> Option<usize> {
            self.configured_depth
        }

        fn prefer_requested_block_size(&self) -> bool {
            self.prefer_requested
        }

        fn set_shared_kv(
            &mut self,
            _shared_kv: SharedKv<'_>,
            _kv_offset: usize,
            _position: usize,
            _left_padding: usize,
        ) -> Result<(), DrafterError> {
            // DFlash does not use shared_kv.
            Ok(())
        }

        fn draft_block(
            &mut self,
            last_bonus: i32,
            hidden: Option<&MlxArray>,
            block_size: usize,
            _sampler: &SamplingConfig,
        ) -> Result<Vec<i32>, DrafterError> {
            if let Some(h) = hidden {
                let mut rows = self.seen_hidden_rows.take();
                rows.push(ffi::array_shape(h)[1]);
                self.seen_hidden_rows.set(rows);
            }
            // DFlash drafter returns `block_size - 1` proposals.
            let proposals = (self.propose)(last_bonus, block_size);
            debug_assert_eq!(
                proposals.len(),
                block_size - 1,
                "synthetic drafter must produce block_size - 1 proposals"
            );
            Ok(proposals)
        }

        fn sanitize(&mut self, _weights: &mut WeightMap) -> Result<(), DrafterError> {
            Ok(())
        }

        fn kind(&self) -> DrafterKind {
            DrafterKind::Dflash
        }
    }

    /// Helper: drive the round loop with a synthetic target whose
    /// argmax pattern is a deterministic function of position, and a
    /// synthetic drafter whose proposals partially match the target.
    /// Returns the emitted tokens and per-round accept counts.
    fn run_synthetic_round_loop(
        block_size: u32,
        max_tokens: usize,
        first_bonus: i32,
        argmax_fn: impl Fn(i32, i32) -> i32 + 'static,
        propose_fn: impl FnMut(i32, usize) -> Vec<i32> + 'static,
    ) -> (DFlashRunOutput, Vec<(i32, i32)>, Vec<i32>) {
        let target = SyntheticTarget::new(vec![1, 8, 15, 22, 29], 5 * 8, argmax_fn);
        let mut caches: Vec<SyntheticCache> = (0..3).map(|_| SyntheticCache::default()).collect();

        let drafter = SyntheticDrafter::new(propose_fn);
        let lm = EmbedOnlyLm;
        let mut r#gen = DFlashGenerator::with_drafter(Box::new(drafter), SamplingConfig::greedy());
        // Round loop pulls block_size from the generator.
        r#gen.block_size = block_size;

        // Build the initial hidden as a `[1, 1, concat_hidden_dim]` tensor.
        // The synthetic target's concat_hidden_for_drafter slices the
        // captured-hidden tensor every round; the very first hidden is
        // a free-form ramp the caller supplies (the prefill produced it
        // in the real pipeline).
        let first_hidden = ffi::zeros(&[1, 1, 5 * 8], crate::dtype::FLOAT32);

        let out = r#gen
            .run(
                &target,
                &lm,
                &mut caches,
                first_bonus,
                first_hidden,
                &[],
                max_tokens,
                &AtomicBool::new(false),
                &crate::sampling::LogprobsConfig::default(),
            )
            .expect("synthetic round loop must not fail");
        let rollback_events = target.rollback_events();
        let verify_lens = target.verify_call_lens();
        (out, rollback_events, verify_lens)
    }

    // --------------------------------------------------------------
    // Round-loop control-flow tests
    // --------------------------------------------------------------

    /// A drafter that declares a configured depth below the requested width
    /// (the Muse Glimmer assistant, issue #1343) is drafted at that depth
    /// through the warm-up and the first measurement window, never at the
    /// ceiling; a drafter that prefers the requested width (DSpark) and one
    /// that declares no depth (Qwen 3.5 DFlash) draft at the requested width
    /// from the first round.
    #[test]
    fn dflash_round_loop_starts_at_the_configured_depth() {
        let widths_for = |configured: Option<(usize, bool)>| -> Vec<usize> {
            let seen: Rc<Cell<Vec<usize>>> = Rc::new(Cell::new(Vec::new()));
            let recorder = seen.clone();
            let target = SyntheticTarget::new(vec![1, 8, 15, 22, 29], 5 * 8, |_s, prev| prev + 1);
            let mut caches: Vec<SyntheticCache> =
                (0..3).map(|_| SyntheticCache::default()).collect();
            let mut drafter = SyntheticDrafter::new(move |bonus, bs| {
                let mut widths = recorder.take();
                widths.push(bs);
                recorder.set(widths);
                (1..bs as i32).map(|s| bonus + s).collect()
            });
            if let Some((depth, prefer)) = configured {
                drafter = drafter.with_configured_depth(depth, prefer);
            }
            let mut r#gen =
                DFlashGenerator::with_drafter(Box::new(drafter), SamplingConfig::greedy());
            r#gen.block_size = 6;
            let first_hidden = ffi::zeros(&[1, 1, 5 * 8], crate::dtype::FLOAT32);
            r#gen
                .run(
                    &target,
                    &EmbedOnlyLm,
                    &mut caches,
                    0,
                    first_hidden,
                    &[],
                    60,
                    &AtomicBool::new(false),
                    &crate::sampling::LogprobsConfig::default(),
                )
                .expect("synthetic round loop must not fail");
            seen.take()
        };

        let configured = widths_for(Some((3, false)));
        assert!(configured.len() >= 8, "sixty tokens need several rounds");
        assert!(
            configured.iter().all(|&w| w == 3),
            "every round of a 60-token run stays inside the warm-up and first window at the \
             configured depth 3, never the requested 6: {configured:?}"
        );

        let dspark_like = widths_for(Some((3, true)));
        assert!(
            dspark_like.iter().all(|&w| w == 6 || w < 6 && w > 1),
            "a drafter that prefers the requested width drafts at 6 (narrower only at the \
             budget's end): {dspark_like:?}"
        );
        assert_eq!(dspark_like[0], 6);

        let plain = widths_for(None);
        assert_eq!(
            plain[0], 6,
            "no configured depth: the requested width from round one"
        );
    }

    /// The round loop must prefer the drafter checkpoint's
    /// `target_layer_ids` over the target-side fallback. This is
    /// load-bearing for larger DFlash drafts whose capture list differs
    /// from the original 4B `[1, 8, 15, 22, 29]` default.
    #[test]
    fn round_loop_passes_drafter_target_layer_ids_to_verify() {
        let drafter_ids = vec![1, 16, 31, 46, 61];
        let target =
            SyntheticTarget::new(vec![1, 8, 15, 22, 29], 5 * 8, |_s: i32, prev_token: i32| {
                prev_token + 1
            });
        let mut caches: Vec<SyntheticCache> = (0..3).map(|_| SyntheticCache::default()).collect();

        let drafter =
            SyntheticDrafter::new(|bonus, bs| (1..bs as i32).map(|s| bonus + s).collect())
                .with_target_layer_ids(drafter_ids.clone());
        let lm = EmbedOnlyLm;
        let mut r#gen = DFlashGenerator::new(
            Box::new(drafter),
            SamplingConfig::greedy(),
            4,
            DEFAULT_MASK_TOKEN_ID,
        );
        let first_hidden = ffi::zeros(&[1, 1, 5 * 8], crate::dtype::FLOAT32);

        let _ = r#gen
            .run(
                &target,
                &lm,
                &mut caches,
                100,
                first_hidden,
                &[],
                8,
                &AtomicBool::new(false),
                &crate::sampling::LogprobsConfig::default(),
            )
            .expect("synthetic round loop must not fail");

        let seen = target.verify_capture_layer_ids();
        assert!(!seen.is_empty(), "verify should run at least one round");
        assert!(
            seen.iter().all(|ids| ids == &drafter_ids),
            "verify must receive drafter target_layer_ids; got {seen:?}",
        );
    }

    /// All proposals match: every round accepts `block_size - 1` and
    /// rollback is NEVER invoked. Pins the "full-accept" hot path.
    ///
    /// Synthetic LM convention: argmax at verify position `s` is "the
    /// next token after the verify-input token at position s". We use
    /// an increment model: `argmax(s, prev) = prev + 1`. Then a perfect
    /// drafter starting from bonus `b` proposes `[b+1, b+2, ..., b+K-1]`
    /// for block_size K, and the target argmax over `[b, b+1, ..., b+K-1]`
    /// produces `[b+1, b+2, ..., b+K]`. Walk: drafter's positions 0..K-1
    /// each match target's positions 0..K-1 → accepted = K-1; the bonus
    /// for the next round is target[K-1] = b+K.
    #[test]
    fn round_loop_full_accept_every_round_skips_rollback() {
        let argmax_fn = |_s: i32, prev_token: i32| prev_token + 1;
        let propose_fn =
            |bonus: i32, bs: usize| -> Vec<i32> { (1..bs as i32).map(|s| bonus + s).collect() };

        let (out, rollback_events, verify_lens) = run_synthetic_round_loop(
            8, /*max_tokens=*/ 24, /*first_bonus=*/ 100, argmax_fn, propose_fn,
        );

        // Each round must have accepted exactly `block_size - 1 = 7`.
        for (i, acc) in out.accept_lens.iter().enumerate() {
            assert_eq!(
                *acc, 7,
                "round {i} should accept all 7 proposals at full match"
            );
        }
        // No rollback was invoked.
        assert!(
            rollback_events.is_empty(),
            "full-accept must never call rollback_partial, got {rollback_events:?}"
        );
        // Verify-call lengths are all `block_size = 8` (until the loop
        // tightens `bs` to fit the remaining budget at the tail).
        assert!(
            verify_lens.iter().all(|&k| (2..=8).contains(&k)),
            "verify lens must be in [2, 8]; got {verify_lens:?}"
        );
    }

    /// Drafter intentionally mismatches at proposal position 4: every
    /// round must accept exactly 3 (the matching prefix) and call
    /// rollback with `(accepted=3, block_size=8)`. Pins the
    /// partial-acceptance code path and the rollback formula
    /// (`trim = block_size - (accepted + 1)`).
    ///
    /// Convention reminder: drafter's proposal at index `i` (i ∈ [0, K-1))
    /// is compared against target's argmax at verify position `i`.
    /// For the increment model, target argmax at position `i` (with
    /// input `bonus + i`) is `bonus + i + 1`. So a "matching" drafter
    /// proposal at index `i` must be `bonus + i + 1`, which equals
    /// `bonus + (i + 1)`. With bonus=100 and a perfect drafter for
    /// indices 0..3 then mismatches: `[101, 102, 103, 999, 999, 999, 999]`.
    #[test]
    fn round_loop_partial_accept_invokes_rollback_with_correct_args() {
        let argmax_fn = |_s: i32, prev_token: i32| prev_token + 1;
        let propose_fn = |bonus: i32, bs: usize| -> Vec<i32> {
            // Proposals are indexed 0..K-1; proposal i must match
            // bonus + i + 1 to be accepted. Match for i ∈ [0, 3),
            // mismatch from i = 3.
            let mut out = Vec::with_capacity(bs - 1);
            for i in 0..bs - 1 {
                if i < 3 {
                    out.push(bonus + i as i32 + 1);
                } else {
                    out.push(999); // wildly wrong → mismatch
                }
            }
            out
        };

        let (out, rollback_events, _) = run_synthetic_round_loop(
            8, /*max_tokens=*/ 32, /*first_bonus=*/ 100, argmax_fn, propose_fn,
        );

        for (i, acc) in out.accept_lens.iter().enumerate() {
            assert_eq!(
                *acc, 3,
                "round {i} should accept the 3-token matching prefix"
            );
        }
        // Rollback was invoked with (accepted=3, block_size=8) every round.
        assert!(
            !rollback_events.is_empty(),
            "partial accept must invoke rollback_partial"
        );
        for ev in &rollback_events {
            assert_eq!(*ev, (3, 8), "rollback args must be (3, 8); got {ev:?}");
        }
    }

    /// Pins the expected accept-len progression for 3 rounds at
    /// block_size = 8 (the acceptance criterion).
    #[test]
    fn round_loop_accept_lens_progress_pins_three_rounds_at_block_size_8() {
        // Round 1: drafter matches the first 1 position (accept 1).
        // Round 2: drafter matches the first 4 positions (accept 4).
        // Round 3: drafter matches all positions (accept 7).
        let round = Rc::new(Cell::new(0u32));
        let round_clone = round.clone();
        let argmax_fn = |_s: i32, prev_token: i32| prev_token + 1;
        let propose_fn = move |bonus: i32, bs: usize| -> Vec<i32> {
            let r = round_clone.get();
            round_clone.set(r + 1);
            let want_accept = match r {
                0 => 1usize,
                1 => 4usize,
                _ => bs - 1, // accept all
            };
            (0..bs - 1)
                .map(|i| {
                    if i < want_accept {
                        bonus + i as i32 + 1
                    } else {
                        999
                    }
                })
                .collect()
        };

        let (out, rollback_events, _) = run_synthetic_round_loop(
            8, /*max_tokens=*/ 24, /*first_bonus=*/ 100, argmax_fn, propose_fn,
        );

        assert!(
            out.accept_lens.len() >= 3,
            "must run at least 3 rounds, got {:?}",
            out.accept_lens
        );
        assert_eq!(out.accept_lens[0], 1, "round 1 accept count");
        assert_eq!(out.accept_lens[1], 4, "round 2 accept count");
        assert_eq!(out.accept_lens[2], 7, "round 3 accept count");

        // Rollback called on rounds 1 and 2 (partial accept) but NOT
        // on round 3 (full accept). Count only partial-accept events
        // (`accepted < block_size - 1`).
        let partial_count = rollback_events.iter().filter(|(a, b)| *a < *b - 1).count();
        assert!(
            partial_count >= 2,
            "rollback should fire on partial-accept rounds 1 and 2; got {rollback_events:?}"
        );
    }

    /// The trait-method matrix says `rollback_partial` MUST NOT be
    /// called on full-accept rounds. Pin that boundary explicitly
    /// (this is a separate gate from "partial calls rollback" — it
    /// guards the wasted GDN replay on the hot path).
    #[test]
    fn round_loop_skips_rollback_on_full_accept_round() {
        // First and third rounds fully accept; second round mismatches
        // at index 3.
        let round = Rc::new(Cell::new(0u32));
        let round_clone = round.clone();
        let argmax_fn = |_s: i32, prev_token: i32| prev_token + 1;
        let propose_fn = move |bonus: i32, bs: usize| -> Vec<i32> {
            let r = round_clone.get();
            round_clone.set(r + 1);
            (0..bs - 1)
                .map(|i| {
                    if r == 1 && i >= 3 {
                        999 // round 2: mismatch from index 3
                    } else {
                        bonus + i as i32 + 1
                    }
                })
                .collect()
        };

        let (_out, rollback_events, _) = run_synthetic_round_loop(
            8, /*max_tokens=*/ 24, /*first_bonus=*/ 100, argmax_fn, propose_fn,
        );

        // Exactly one rollback event (round 2), not two or three.
        assert_eq!(
            rollback_events.len(),
            1,
            "only the partial-accept round must invoke rollback, got {rollback_events:?}"
        );
        assert_eq!(rollback_events[0], (3, 8));
    }

    // --------------------------------------------------------------
    // Greedy-parity gate
    // --------------------------------------------------------------

    /// Greedy parity at `temp = 0.0`: the round loop's emitted token
    /// stream is byte-identical to what a drafter-less greedy generator
    /// would produce given the same target. Tests this for ≥32 tokens.
    ///
    /// We don't need a real Qwen 3.5 model for this test — the
    /// invariant is a property of `_dflash_rounds`'s control flow:
    /// the target's argmax at every verify position determines what
    /// the round loop emits, regardless of what the drafter proposed.
    /// So any synthetic argmax function `argmax_fn` defines a unique
    /// "drafter-less" reference sequence, and the round loop with
    /// ANY drafter (matching or not) must reproduce that sequence
    /// at temp=0.
    ///
    /// Reference model: `argmax(prev) = (prev.rem_euclid(prime) + delta)
    /// % 200 + 30`. Deterministic positive output bounded in [30, 230)
    /// regardless of input sign, so the vocab-bound check in the
    /// synthetic target's logits assembly never trips.
    #[test]
    fn greedy_parity_with_synthetic_target_for_thirty_two_tokens() {
        fn chain_next(prev: i32) -> i32 {
            (prev.rem_euclid(101) * 7 + 13).rem_euclid(200) + 30
        }
        let argmax_fn = |_s: i32, prev_token: i32| chain_next(prev_token);

        let first_bonus = 100i32;
        let max_tokens = 33; // 1 first_bonus + 32 round-loop emissions
        // Build the reference greedy sequence.
        let mut reference: Vec<i32> = Vec::with_capacity(max_tokens);
        reference.push(first_bonus);
        for _ in 1..max_tokens {
            let prev = *reference.last().unwrap();
            reference.push(chain_next(prev));
        }

        // Variant 1: drafter that ALWAYS mismatches (accepts 0 per round).
        // Sentinel 0 is in-vocab and distinct from any value the chain
        // can produce ([30, 230)).
        let propose_always_wrong =
            |_bonus: i32, bs: usize| -> Vec<i32> { (1..bs as i32).map(|_| 0).collect() };
        let (out, _, _) =
            run_synthetic_round_loop(8, max_tokens, first_bonus, argmax_fn, propose_always_wrong);

        let reference_tail = &reference[1..];
        assert_eq!(
            out.tokens.len(),
            reference_tail.len(),
            "round loop must emit exactly max_tokens - 1 tokens (got {}); reference tail len = {}",
            out.tokens.len(),
            reference_tail.len()
        );
        for (i, (got, want)) in out.tokens.iter().zip(reference_tail.iter()).enumerate() {
            assert_eq!(
                got, want,
                "token {i} diverged from greedy reference: got {got}, want {want}"
            );
        }

        // Variant 2: drafter that proposes the correct chain locally
        // for the first half of each block, then a constant sentinel.
        // At temp=0 the loop's output MUST still be byte-identical.
        let propose_partial = |bonus: i32, bs: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(bs - 1);
            let mut prev = bonus;
            for i in 0..bs - 1 {
                let next = chain_next(prev);
                if i < bs / 2 {
                    out.push(next);
                } else {
                    // Distinct in-vocab sentinel not in the chain image.
                    out.push(1);
                }
                prev = next;
            }
            out
        };
        let (out2, _, _) =
            run_synthetic_round_loop(8, max_tokens, first_bonus, argmax_fn, propose_partial);

        assert_eq!(
            out2.tokens, out.tokens,
            "byte-identical output with a different drafter at temp=0"
        );
        for (i, (got, want)) in out2.tokens.iter().zip(reference_tail.iter()).enumerate() {
            assert_eq!(
                got, want,
                "variant-2 token {i} diverged from greedy reference: got {got}, want {want}"
            );
        }

        // Variant 3: oracle drafter that always proposes correctly.
        // Should produce the same byte sequence with full acceptance.
        let propose_oracle = |bonus: i32, bs: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(bs - 1);
            let mut prev = bonus;
            for _ in 0..bs - 1 {
                let next = chain_next(prev);
                out.push(next);
                prev = next;
            }
            out
        };
        let (out3, _, _) =
            run_synthetic_round_loop(8, max_tokens, first_bonus, argmax_fn, propose_oracle);
        assert_eq!(
            out3.tokens, out.tokens,
            "byte-identical output with an oracle drafter (full-accept hot path)"
        );
    }

    /// DSpark greedy parity (issue #1339) over 64 tokens.
    ///
    /// Two things differ from the Qwen 3.5 DFlash round above and both are
    /// pinned here. First, the caller feeds the drafter EVERY prompt row on
    /// the first round (`first_hidden` is `[1, S, dim]`, not `[1, 1, dim]`)
    /// so the drafter's own context cache holds the whole prompt; the loop
    /// must pass that tensor through untouched and then hand the drafter
    /// exactly the rows committed by each verify (`accepted + 1` after a
    /// partial accept, the full block after a full accept). Second, a DSpark
    /// drafter proposes a Markov chain seeded from the anchor; a chain that
    /// is right for a prefix and wrong after it is the common case, and the
    /// exact-match walk must still emit the target's own greedy stream.
    #[test]
    fn dspark_round_loop_greedy_parity_for_sixty_four_tokens() {
        fn chain_next(prev: i32) -> i32 {
            (prev.rem_euclid(103) * 11 + 17).rem_euclid(200) + 30
        }
        let argmax_fn = |_s: i32, prev_token: i32| chain_next(prev_token);

        let first_bonus = 77i32;
        let max_tokens = 65; // first bonus + 64 round-loop emissions
        let mut reference: Vec<i32> = Vec::with_capacity(max_tokens);
        reference.push(first_bonus);
        for _ in 1..max_tokens {
            let prev = *reference.last().unwrap();
            reference.push(chain_next(prev));
        }

        // A DSpark-shaped drafter: a chain from the anchor that is exact for
        // a round-dependent prefix and then wanders (the sentinel 1 is
        // outside the chain's image [30, 230)).
        let round = Rc::new(Cell::new(0usize));
        let round_for_drafter = round.clone();
        let propose = move |anchor: i32, bs: usize| -> Vec<i32> {
            let r = round_for_drafter.get();
            round_for_drafter.set(r + 1);
            let correct_prefix = match r % 4 {
                0 => bs - 1, // full accept
                1 => 0,      // zero accept
                2 => 2,
                _ => (bs - 1) / 2,
            };
            let mut out = Vec::with_capacity(bs - 1);
            let mut prev = anchor;
            for i in 0..bs - 1 {
                let next = chain_next(prev);
                out.push(if i < correct_prefix { next } else { 1 });
                prev = next;
            }
            out
        };

        const PROMPT_ROWS: i32 = 5;
        const HIDDEN_DIM: i32 = 5 * 8;
        let target = SyntheticTarget::new(vec![2, 9, 17, 21, 27], HIDDEN_DIM, argmax_fn);
        let mut caches: Vec<SyntheticCache> = (0..3).map(|_| SyntheticCache::default()).collect();
        let drafter = SyntheticDrafter::new(propose);
        let seen_rows = drafter.hidden_rows_recorder();
        let lm = EmbedOnlyLm;
        let block_size = 8u32;
        let mut r#gen = DFlashGenerator::new(
            Box::new(drafter),
            SamplingConfig::greedy(),
            block_size,
            125_017,
        );
        // Whole-prompt first hidden: one row per prompt token.
        let first_hidden = ffi::zeros(&[1, PROMPT_ROWS, HIDDEN_DIM], crate::dtype::FLOAT32);

        let out = r#gen
            .run(
                &target,
                &lm,
                &mut caches,
                first_bonus,
                first_hidden,
                &[],
                max_tokens,
                &AtomicBool::new(false),
                &crate::sampling::LogprobsConfig::default(),
            )
            .expect("DSpark synthetic round loop must not fail");

        let reference_tail = &reference[1..];
        assert_eq!(out.tokens.len(), reference_tail.len());
        for (i, (got, want)) in out.tokens.iter().zip(reference_tail.iter()).enumerate() {
            assert_eq!(
                got, want,
                "token {i} diverged from the greedy reference: got {got}, want {want}"
            );
        }

        // The accept pattern followed the drafter's round schedule, so the
        // loop really exercised full, zero and partial accepts.
        assert!(out.accept_lens.len() >= 4, "{:?}", out.accept_lens);
        assert_eq!(out.accept_lens[0], block_size - 1, "round 0 full accept");
        assert_eq!(out.accept_lens[1], 0, "round 1 zero accept");
        assert_eq!(out.accept_lens[2], 2, "round 2 partial accept");

        // Hidden rows handed to the drafter: the whole prompt first, then
        // exactly the committed rows of each verify.
        let rows = seen_rows.take();
        assert_eq!(rows.len(), out.accept_lens.len());
        assert_eq!(
            rows[0], PROMPT_ROWS,
            "first draft must see every prompt row"
        );
        let verify_lens = target.verify_call_lens();
        for (i, accepted) in out.accept_lens.iter().enumerate().take(rows.len() - 1) {
            let bs = verify_lens[i];
            let expected = if (*accepted as i32) < bs - 1 {
                *accepted as i32 + 1
            } else {
                bs
            };
            assert_eq!(
                rows[i + 1],
                expected,
                "round {} draft must see the rows committed by round {i} (accepted {accepted}, bs {bs})",
                i + 1
            );
        }
    }

    /// EOS handling: when an emitted token equals an EOS id, the round
    /// loop stops emitting further tokens.
    ///
    /// Design: target uses the increment model `argmax = prev + 1`,
    /// `first_bonus = 100`, EOS id = 104. The drafter perfectly
    /// proposes `[101, 102, 103, 104, ...]`. Walk accepts all matching
    /// proposals up to 104, emits {101, 102, 103, 104}, stops on 104.
    #[test]
    fn round_loop_stops_on_eos_emission() {
        let argmax_fn = |_s: i32, prev: i32| prev + 1;
        let propose_fn =
            |bonus: i32, bs: usize| -> Vec<i32> { (1..bs as i32).map(|s| bonus + s).collect() };
        let target = SyntheticTarget::new(vec![1, 8, 15, 22, 29], 5 * 8, argmax_fn);
        let mut caches: Vec<SyntheticCache> = (0..3).map(|_| SyntheticCache::default()).collect();
        let drafter = SyntheticDrafter::new(propose_fn);
        let lm = EmbedOnlyLm;
        let mut r#gen = DFlashGenerator::with_drafter(Box::new(drafter), SamplingConfig::greedy());
        r#gen.block_size = 8;
        let first_hidden = ffi::zeros(&[1, 1, 5 * 8], crate::dtype::FLOAT32);
        let out = r#gen
            .run(
                &target,
                &lm,
                &mut caches,
                /*first_bonus=*/ 100,
                first_hidden,
                /*eos_token_ids=*/ &[104],
                /*max_tokens=*/ 100,
                /*cancel=*/ &AtomicBool::new(false),
                /*logprobs_config=*/ &crate::sampling::LogprobsConfig::default(),
            )
            .expect("synthetic round loop");

        // Emitted: {101, 102, 103, 104}. Stop after EOS.
        assert_eq!(out.tokens, vec![101, 102, 103, 104]);
        // Single round, accepted = 7 (full match prefix; the EOS at
        // index 3 of new_tokens is inside the accepted-prefix vector).
        assert_eq!(out.accept_lens, vec![7]);
    }

    /// max_tokens=1: round loop emits nothing (the caller has already
    /// emitted the first bonus).
    #[test]
    fn round_loop_max_tokens_one_emits_nothing() {
        let argmax_fn = |_s: i32, _prev: i32| 99;
        let propose_fn =
            |_bonus: i32, bs: usize| -> Vec<i32> { (1..bs as i32).map(|_| 0).collect() };
        let (out, rollback_events, verify_lens) = run_synthetic_round_loop(
            8, /*max_tokens=*/ 1, /*first_bonus=*/ 100, argmax_fn, propose_fn,
        );

        assert!(
            out.tokens.is_empty(),
            "max_tokens=1 must emit no further tokens"
        );
        assert!(out.accept_lens.is_empty());
        assert!(rollback_events.is_empty());
        assert!(verify_lens.is_empty());
    }

    /// Issue #4172 item 5: with probed widths `{4}`, the budget clamp that
    /// would narrow the last block to width 3 runs classic steps instead,
    /// and the emitted tokens stay the target's chain.
    #[test]
    fn an_unprobed_budget_width_finishes_with_classic_steps() {
        let run = |probed: Option<Vec<usize>>| {
            let target = SyntheticTarget::new(vec![1, 8, 15, 22, 29], 5 * 8, |_s, prev| prev + 1);
            let mut caches: Vec<SyntheticCache> =
                (0..3).map(|_| SyntheticCache::default()).collect();
            // An oracle drafter: every round accepts all three proposals.
            let drafter =
                SyntheticDrafter::new(|bonus, bs| (1..bs as i32).map(|s| bonus + s).collect());
            let mut r#gen =
                DFlashGenerator::with_drafter(Box::new(drafter), SamplingConfig::greedy());
            r#gen.block_size = 4;
            if let Some(widths) = probed {
                r#gen.set_probed_widths(widths);
            }
            let out = r#gen
                .run(
                    &target,
                    &EmbedOnlyLm,
                    &mut caches,
                    0,
                    ffi::zeros(&[1, 1, 5 * 8], crate::dtype::FLOAT32),
                    &[],
                    // 1 + 4 + 4 emitted, then 2 tokens of budget: width 3.
                    11,
                    &AtomicBool::new(false),
                    &crate::sampling::LogprobsConfig::default(),
                )
                .expect("synthetic round loop must not fail");
            (out.tokens, target.verify_call_lens())
        };
        let (unrestricted, unrestricted_lens) = run(None);
        assert_eq!(unrestricted_lens.last(), Some(&3), "{unrestricted_lens:?}");
        let (tokens, lens) = run(Some(vec![4]));
        assert_eq!(tokens, unrestricted);
        assert_eq!(tokens, (1..=10).collect::<Vec<i32>>());
        assert!(
            lens.iter().all(|&len| len == 4 || len == 1),
            "no verify at an unprobed width: {lens:?}"
        );
        assert_eq!(lens[lens.len() - 2..], [1, 1], "{lens:?}");
    }

    /// Issue #4307: a burst whose flag is set during a round ends after that
    /// round, with that round's tokens.
    #[test]
    fn a_burst_stops_within_one_round_of_its_cancel() {
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        let client = cancel.clone();
        let mut round = 0;
        let drafter = SyntheticDrafter::new(move |bonus, bs| {
            round += 1;
            if round == 2 {
                client.store(true, Ordering::Relaxed);
            }
            (1..bs as i32).map(|s| bonus + s).collect()
        });
        let target = SyntheticTarget::new(vec![1, 8, 15, 22, 29], 5 * 8, |_s, prev| prev + 1);
        let mut caches: Vec<SyntheticCache> = (0..3).map(|_| SyntheticCache::default()).collect();
        let mut r#gen = DFlashGenerator::with_drafter(Box::new(drafter), SamplingConfig::greedy());
        r#gen.block_size = 4;
        let out = r#gen
            .run(
                &target,
                &EmbedOnlyLm,
                &mut caches,
                0,
                ffi::zeros(&[1, 1, 5 * 8], crate::dtype::FLOAT32),
                &[],
                1000,
                &cancel,
                &crate::sampling::LogprobsConfig::default(),
            )
            .expect("synthetic round loop must not fail");
        assert_eq!(target.verify_call_lens(), [4, 4]);
        assert_eq!(out.tokens, (1..=8).collect::<Vec<i32>>());
    }

    /// Issue #4403: the observer gets every round's tokens once and its answer
    /// ends the run with that round, whether it is a drafted one or, with no
    /// probed width, a classic step.
    #[test]
    fn the_observers_break_ends_the_run_with_its_round() {
        for (widths, lens, observed) in [
            (None, vec![4, 4], vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]]),
            // One step past the end is already queued, as after an EOS token.
            (Some(vec![]), vec![1, 1, 1], vec![vec![1], vec![2]]),
        ] {
            let drafter =
                SyntheticDrafter::new(|bonus, bs| (1..bs as i32).map(|s| bonus + s).collect());
            let target = SyntheticTarget::new(vec![1, 8, 15, 22, 29], 5 * 8, |_s, prev| prev + 1);
            let mut caches: Vec<SyntheticCache> =
                (0..3).map(|_| SyntheticCache::default()).collect();
            let mut r#gen =
                DFlashGenerator::with_drafter(Box::new(drafter), SamplingConfig::greedy());
            r#gen.block_size = 4;
            if let Some(widths) = widths {
                r#gen.set_probed_widths(widths);
            }
            let mut seen: Vec<Vec<i32>> = Vec::new();
            let out = r#gen
                .run_observed(
                    &target,
                    &EmbedOnlyLm,
                    &mut caches,
                    0,
                    ffi::zeros(&[1, 1, 5 * 8], crate::dtype::FLOAT32),
                    &[],
                    1000,
                    &AtomicBool::new(false),
                    &crate::sampling::LogprobsConfig::default(),
                    &mut |row, tokens, logprobs| {
                        assert_eq!(row, 0);
                        assert!(logprobs.is_empty());
                        seen.push(tokens.to_vec());
                        if seen.len() == 2 {
                            ControlFlow::Break(())
                        } else {
                            ControlFlow::Continue(())
                        }
                    },
                )
                .expect("synthetic round loop must not fail");
            assert_eq!(target.verify_call_lens(), lens);
            assert_eq!(seen, observed);
            assert_eq!(out.tokens, observed.concat());
        }
    }
}
