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

//! MTP target adapter for Mellum (issue #3263).
//!
//! Wires [`MellumWrapper`] to the
//! [`mlxcel_core::speculative::mtp::target::MtpTarget`] trait for the bundled
//! `mellum_mtp` head ([`crate::models::mellum_mtp_drafter`]).
//!
//! ## Cache ownership
//!
//! Mellum's full and sliding caches are scheduler-owned layer state (ADR
//! 0010). The server borrows the sequence's pool state into the adapter for
//! one tick ([`MellumMtpTargetAdapter::for_sequence`]); the offline CLI runs
//! on the wrapper's fallback slot ([`MellumMtpTargetAdapter::fallback`]).
//! Because the speculative rounds advance the same pool state classic decode
//! would, an adopted prompt-cache prefix is reused (only the suffix is
//! prefilled) and the finished burst's donation reads a state that matches
//! its tokens.
//!
//! ## Exactness
//!
//! The prefill splits the prompt where classic serving does
//! ([`mtp_prefill_ranges`]), and the verify replays the block as single-token
//! decode steps with an exact undo log on the rotating caches; see
//! `mellum_mtp_hooks` for why. Temperature-0 output is the classic decode's,
//! past the sliding window included.
//!
//! ## Hidden-state semantics
//!
//! The head consumes the target's post-final-norm hidden, one per position,
//! as upstream `MellumMTPDraftModel` documents.
//!
//! ## Scope
//!
//! B = 1. Tree rounds are refused by name; the batched methods keep their
//! refusing defaults, so a B > 1 window declines to classic decode.

use std::cell::RefCell;
use std::sync::atomic::AtomicBool;

use mlxcel_core::cache::LayerState;
use mlxcel_core::generate::SamplingConfig;
use mlxcel_core::prefill_plan::{PrefillChunk, PrefillSplits};
use mlxcel_core::sampling::{LogprobsConfig, TokenLogprobData};
use mlxcel_core::speculative::mtp::target::{
    MtpTarget, MtpVerifyOutput, TreeVerifyUnsupported, VerifyCaptured, VerifyForwardOutput,
};
use mlxcel_core::speculative::mtp::tree::DraftTree;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::gemma4_mtp_target::{Gemma4MtpTargetAdapter, mtp_prefill_ranges};
use crate::models::mellum::MellumWrapper;
use crate::models::mtp_prefill_capture::{PrefillCapture, run_prefill_segments};

pub struct MellumMtpTargetAdapter<'a> {
    model: &'a MellumWrapper,
    /// The sequence's scheduler-owned layer state, borrowed from the pool for
    /// this tick (`None` for the offline CLI fallback slot).
    state: RefCell<Option<&'a mut [LayerState]>>,
    /// Adopted prompt-cache prefix length (issue #518): only the suffix is
    /// forwarded, and the seed advertises no full prompt hidden, so the
    /// drafter builds its history from accepted tokens only.
    prefill_start_offset: usize,
    /// Serving prefill chunk; the offline CLI keeps the process default.
    prefill_chunk_size: PrefillChunk,
    /// Snapshot boundaries the classic scheduler splits its prefill at.
    prefill_boundary: PrefillSplits,
    /// Prompt positions the scheduler copies the state at during the prefill
    /// (issue #3922).
    prefill_capture: Option<PrefillCapture<'a>>,
}

impl<'a> MellumMtpTargetAdapter<'a> {
    /// Route every call through the wrapper's fallback slot (offline CLI).
    pub fn fallback(model: &'a MellumWrapper) -> Self {
        Self::with_state(model, None)
    }

    /// Route every call through a scheduler sequence's pool-owned layer
    /// state. The scheduler declines before building the adapter when the
    /// pool holds no state for the sequence.
    pub fn for_sequence(model: &'a MellumWrapper, state: Option<&'a mut [LayerState]>) -> Self {
        Self::with_state(model, state)
    }

    fn with_state(model: &'a MellumWrapper, state: Option<&'a mut [LayerState]>) -> Self {
        Self {
            model,
            state: RefCell::new(state),
            prefill_start_offset: 0,
            prefill_chunk_size: PrefillChunk::process_default(),
            prefill_boundary: PrefillSplits::NONE,
            prefill_capture: None,
        }
    }

    #[must_use]
    pub fn with_prefill_start_offset(mut self, prefill_start_offset: usize) -> Self {
        self.prefill_start_offset = prefill_start_offset;
        self
    }

    /// Run the prompt prefill in the serving `chunk_size` (`0` is one call).
    #[must_use]
    pub fn with_prefill_chunk_size(mut self, chunk_size: impl Into<PrefillChunk>) -> Self {
        self.prefill_chunk_size = chunk_size.into();
        self
    }

    /// Split the prefill at the classic scheduler's snapshot boundaries.
    #[must_use]
    pub fn with_prefill_boundary(mut self, boundary: impl Into<PrefillSplits>) -> Self {
        self.prefill_boundary = boundary.into();
        self
    }

    /// Copy the sequence state at the capture's positions during the prefill
    /// (issue #3922). Only the scheduler's pool state is captured; the
    /// offline fallback slot has no prompt cache.
    #[must_use]
    pub fn with_prefill_capture(mut self, capture: Option<PrefillCapture<'a>>) -> Self {
        self.prefill_capture = capture;
        self
    }

    fn kv_offset(&self) -> usize {
        let mut state = self.state.borrow_mut();
        self.model
            .mtp_cache_offset_for_sequence(state.as_deref_mut())
            .max(0) as usize
    }
}

impl<'a> MtpTarget for MellumMtpTargetAdapter<'a> {
    fn prefill_and_seed(
        &self,
        prompt_tokens: &[i32],
        sampler: &SamplingConfig,
        token_history: &[i32],
        logprobs_config: &LogprobsConfig,
        cancel: &AtomicBool,
    ) -> Option<(i32, MtpVerifyOutput, Option<TokenLogprobData>)> {
        let offset = self.prefill_start_offset.min(prompt_tokens.len());
        let ranges = mtp_prefill_ranges(
            offset,
            prompt_tokens.len(),
            self.prefill_chunk_size,
            self.prefill_boundary,
        );
        let (logits, hidden) = run_prefill_segments(
            &ranges,
            self.prefill_capture.as_ref(),
            |segment| {
                let mut state = self.state.borrow_mut();
                self.model.mtp_prefill_for_sequence(
                    prompt_tokens,
                    segment,
                    state.as_deref_mut(),
                    cancel,
                )
            },
            |end| {
                if let (Some(capture), Some(state)) = (
                    self.prefill_capture.as_ref(),
                    self.state.borrow().as_deref(),
                ) {
                    capture.take(end, state);
                }
            },
        )?;
        let (token_arr, adjusted_logits) = mlxcel_core::sampling::sample_token_optimized_at(
            &logits,
            sampler,
            token_history,
            prompt_tokens.len(),
        );
        mlxcel_core::eval(&token_arr);
        let first_bonus = mlxcel_core::item_i32(&token_arr);
        let first_bonus_lp =
            mlxcel_core::sampling::compute_logprobs(&adjusted_logits, first_bonus, logprobs_config);

        let next_hidden = Gemma4MtpTargetAdapter::last_position_hidden(&hidden);
        let verify_hidden_full = (offset == 0).then_some(hidden);
        let kv_offset = self.kv_offset();
        let seed = MtpVerifyOutput {
            next_hidden,
            next_shared_kv: Vec::new(),
            kv_offset,
            bonus_position: kv_offset.saturating_sub(1),
            verify_hidden_full,
        };
        Some((first_bonus, seed, first_bonus_lp))
    }

    fn embed_token(&self, token_id: i32) -> UniquePtr<MlxArray> {
        let input_ids = mlxcel_core::from_slice_i32(&[token_id], &[1, 1]);
        mlxcel_core::generate::LanguageModel::embed_tokens(self.model, &input_ids)
            .expect("MellumWrapper exposes its embed_tokens table")
    }

    fn verify_forward_tree(
        &self,
        _tree: &DraftTree,
        _sampler: &SamplingConfig,
        _logprobs_config: &LogprobsConfig,
    ) -> Result<VerifyForwardOutput, TreeVerifyUnsupported> {
        Err(TreeVerifyUnsupported {
            reason: "Mellum MTP verifies a linear block by replaying decode steps on its rotating \
                     sliding-window caches; a draft tree would need a tree mask and a scattered \
                     rollback those caches do not provide",
        })
    }

    fn verify_forward(
        &self,
        verify_input: &[i32],
        sampler: &SamplingConfig,
        logprobs_config: &LogprobsConfig,
        draw_position: usize,
    ) -> VerifyForwardOutput {
        let (logits, hidden) = {
            let mut state = self.state.borrow_mut();
            self.model
                .mtp_verify_for_sequence(verify_input, state.as_deref_mut())
        };
        // The output-suppression bias goes before the argmax and the logprob
        // extraction (issue #350); an empty map is the raw logits.
        let logits = if sampler.token_bias.is_empty() {
            logits
        } else {
            mlxcel_core::sampling::apply_token_bias(&logits, &sampler.token_bias)
        };
        let target_tokens = Gemma4MtpTargetAdapter::verify_tokens(&logits, sampler, draw_position);
        let target_logprobs =
            Gemma4MtpTargetAdapter::per_position_logprobs(&logits, &target_tokens, logprobs_config);
        VerifyForwardOutput {
            target_tokens,
            target_logprobs,
            captured: VerifyCaptured {
                tensors: vec![hidden],
                scalars: vec![verify_input.len() as i32],
            },
        }
    }

    fn verify_finalize_tree(
        &self,
        _path: &[usize],
        _block_size: usize,
        _captured: VerifyCaptured,
    ) -> Result<MtpVerifyOutput, TreeVerifyUnsupported> {
        Err(TreeVerifyUnsupported {
            reason: "Mellum MTP rolls its rotating caches back through a decode-write undo log, \
                     which unwinds a contiguous tail and cannot keep a scattered tree path",
        })
    }

    fn verify_finalize(
        &self,
        accepted: usize,
        block_size: usize,
        captured: VerifyCaptured,
    ) -> MtpVerifyOutput {
        let VerifyCaptured { tensors, scalars } = captured;
        let hidden = tensors
            .into_iter()
            .next()
            .expect("VerifyCaptured carries the verify hidden at index 0");
        let block_len = scalars.first().copied().unwrap_or(block_size as i32);
        let next_hidden = Gemma4MtpTargetAdapter::hidden_at_position(&hidden, accepted);
        // Keep the bonus plus the accepted drafts.
        let rejected = block_len - (accepted as i32 + 1).min(block_len);
        if rejected > 0 {
            let mut state = self.state.borrow_mut();
            if let Err(err) = self
                .model
                .mtp_rollback_for_sequence(state.as_deref_mut(), rejected)
            {
                tracing::error!(
                    error = %err,
                    accepted,
                    block_size,
                    "Mellum MTP rollback failed; the sequence state may be ahead of its tokens"
                );
            }
        }
        let kv_offset = self.kv_offset();
        MtpVerifyOutput {
            next_hidden,
            next_shared_kv: Vec::new(),
            kv_offset,
            bonus_position: kv_offset.saturating_sub(1),
            verify_hidden_full: Some(hidden),
        }
    }

    fn num_layers(&self) -> usize {
        mlxcel_core::generate::LanguageModel::num_layers(self.model)
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        mlxcel_core::generate::LanguageModel::eos_token_ids(self.model)
    }
}
