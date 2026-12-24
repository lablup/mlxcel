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

//! MTP target adapter for Nemotron-H (issue #3260).
//!
//! Wires [`NemotronHModel`] to the
//! [`mlxcel_core::speculative::mtp::target::MtpTarget`] trait, the role
//! [`crate::models::qwen4_exp_mtp_target`] plays for Qwen3.8-Flash-Next. One
//! adapter serves both loaded shapes: a text-only Nemotron-H
//! (`LoadedModel::NemotronH`) and the Omni wrapper's text model
//! (`LoadedModel::NemotronHNanoOmniVLM`, which Nemotron 3.5 Super VL loads
//! as), built with [`NemotronHMtpTargetAdapter::fallback`] /
//! [`NemotronHMtpTargetAdapter::for_sequence`] or their `_vl` twins.
//! Multimodal requests never reach it: the burst's multimodal gate declines
//! them to classic decode.
//!
//! ## Cache ownership
//!
//! `MtpTarget` is `&self`-only with no cache parameter. Every call routes
//! through the model's sequence-routed hooks, on the scheduler sequence's
//! pool-owned layer state or on the fallback slot the offline CLI decodes
//! on, so the adapter is a stateless view the tick-cooperative slice path can
//! rebuild every scheduler tick. The verify forward's rollback capture (the
//! Mamba-2 conv window and SSM state after every block position) rides in
//! [`VerifyCaptured`], so it survives the adapter being rebuilt between
//! `verify_forward` and `verify_finalize`.
//!
//! ## Hidden-state semantics
//!
//! The head consumes the target's post `norm_f` hidden, `[1, L, hidden]`
//! (upstream `speculative_draft_hidden` returns it unchanged).
//!
//! ## Scope
//!
//! B = 1, text only. The batched and tree methods keep their refusing
//! defaults or refuse by name: a Mamba-2 recurrence has no attention mask, so
//! a flattened tree would fold state through siblings.

use std::cell::RefCell;
use std::sync::atomic::AtomicBool;

use mlxcel_core::cache::{LayerState, SequenceId};
use mlxcel_core::generate::SamplingConfig;
use mlxcel_core::prefill_plan::{PrefillChunk, PrefillSplits};
use mlxcel_core::sampling::{LogprobsConfig, TokenLogprobData};
use mlxcel_core::speculative::mtp::target::{
    MtpTarget, MtpVerifyOutput, TreeVerifyUnsupported, VerifyCaptured, VerifyForwardOutput,
};
use mlxcel_core::speculative::mtp::tree::DraftTree;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::gemma4_mtp_target::Gemma4MtpTargetAdapter;
use crate::models::mtp_prefill_capture::{PrefillCapture, run_prefill_segments};
use crate::models::nemotron_h::{NemotronHModel, NemotronMambaCache, NemotronSpeculativeCapture};
use crate::vision::NemotronHNanoOmniVlModel;

pub struct NemotronHMtpTargetAdapter<'a> {
    model: &'a NemotronHModel,
    /// EOS ids of the loaded model: the wrapper's when it declares any.
    eos_token_ids: Vec<i32>,
    /// The sequence's scheduler-owned layer state, borrowed from the pool for
    /// this tick (`None` for the offline CLI fallback slot).
    state: RefCell<Option<&'a mut [LayerState]>>,
    /// Adopted prompt-cache prefix length (issue #518): only the suffix is
    /// forwarded, and the seed advertises no full prompt hidden, so the
    /// drafter builds its history from accepted tokens only.
    prefill_start_offset: usize,
    /// Chunk the prompt prefill runs in. The server sets its configured
    /// `prefill_chunk_size`, which the classic decode it must match byte for
    /// byte also uses; the offline CLI keeps the process default.
    prefill_chunk_size: PrefillChunk,
    /// Snapshot boundaries the classic scheduler splits its prefill at
    /// (issue #3922).
    prefill_boundary: PrefillSplits,
    /// Prompt positions the scheduler copies the state at during the prefill
    /// (issue #3922).
    prefill_capture: Option<PrefillCapture<'a>>,
}

impl<'a> NemotronHMtpTargetAdapter<'a> {
    fn new(
        model: &'a NemotronHModel,
        eos_token_ids: Vec<i32>,
        state: Option<&'a mut [LayerState]>,
    ) -> Self {
        Self {
            model,
            eos_token_ids,
            state: RefCell::new(state),
            prefill_start_offset: 0,
            prefill_chunk_size: PrefillChunk::process_default(),
            prefill_boundary: PrefillSplits::NONE,
            prefill_capture: None,
        }
    }

    /// Route every call through the text model's fallback slot (offline CLI).
    pub fn fallback(model: &'a NemotronHModel) -> Self {
        let eos = mlxcel_core::generate::LanguageModel::eos_token_ids(model);
        Self::new(model, eos, None)
    }

    /// [`Self::fallback`] over the Omni wrapper's text model.
    pub fn fallback_vl(vlm: &'a NemotronHNanoOmniVlModel) -> Self {
        let eos = mlxcel_core::generate::LanguageModel::eos_token_ids(vlm);
        Self::new(&vlm.text_model, eos, None)
    }

    /// Route every call through a scheduler sequence's pool-owned layer
    /// state. Nemotron-H keeps no per-id state of its own, so `_seq_id` only
    /// documents which sequence the state belongs to.
    pub fn for_sequence(
        model: &'a NemotronHModel,
        _seq_id: SequenceId,
        state: Option<&'a mut [LayerState]>,
    ) -> Self {
        let eos = mlxcel_core::generate::LanguageModel::eos_token_ids(model);
        Self::new(model, eos, state)
    }

    /// [`Self::for_sequence`] over the Omni wrapper's text model.
    pub fn for_sequence_vl(
        vlm: &'a NemotronHNanoOmniVlModel,
        _seq_id: SequenceId,
        state: Option<&'a mut [LayerState]>,
    ) -> Self {
        let eos = mlxcel_core::generate::LanguageModel::eos_token_ids(vlm);
        Self::new(&vlm.text_model, eos, state)
    }

    #[must_use]
    pub fn with_prefill_start_offset(mut self, prefill_start_offset: usize) -> Self {
        self.prefill_start_offset = prefill_start_offset;
        self
    }

    /// Run the prompt prefill in `chunk_size` pieces (`0` is one call).
    #[must_use]
    pub fn with_prefill_chunk_size(mut self, chunk_size: impl Into<PrefillChunk>) -> Self {
        self.prefill_chunk_size = chunk_size.into();
        self
    }

    /// Split the prefill at the classic scheduler's snapshot boundaries
    /// (issue #3922), as classic serving splits the same prompt.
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
            .speculative_cache_offset_for_sequence(state.as_deref_mut())
            .max(0) as usize
    }
}

/// Flatten a verify block's hidden and rollback capture into
/// [`VerifyCaptured`].
///
/// - `tensors[0]` is the post `norm_f` hidden `[1, block, H]`; then, per
///   Mamba layer and per kept length `0..=block`, the conv window and the
///   SSM state, each present only when its flag says so.
/// - `scalars` is `[block_len, mamba_layers]`, then two flags
///   (`has_conv`, `has_ssm`) per (layer, kept length) in the same order.
///
/// Pinned by `captured_round_trip_preserves_the_mamba_history`.
fn flatten_captured(
    hidden: UniquePtr<MlxArray>,
    capture: NemotronSpeculativeCapture,
) -> VerifyCaptured {
    let NemotronSpeculativeCapture { block_len, mamba } = capture;
    let mut scalars = vec![block_len as i32, mamba.len() as i32];
    let mut tensors = vec![hidden];
    for states in mamba {
        debug_assert_eq!(states.len(), block_len + 1);
        for state in states {
            scalars.push(i32::from(state.conv_state.is_some()));
            scalars.push(i32::from(state.ssm_state.is_some()));
            tensors.extend(state.conv_state);
            tensors.extend(state.ssm_state);
        }
    }
    VerifyCaptured { tensors, scalars }
}

/// Inverse of [`flatten_captured`].
fn unflatten_captured(
    captured: VerifyCaptured,
) -> (UniquePtr<MlxArray>, NemotronSpeculativeCapture) {
    let VerifyCaptured { tensors, scalars } = captured;
    let mut tensors = tensors.into_iter();
    let hidden = tensors
        .next()
        .expect("VerifyCaptured carries the hidden tensor at index 0");
    let block_len = scalars[0] as usize;
    let layers = scalars[1] as usize;
    assert_eq!(
        scalars.len(),
        2 + 2 * layers * (block_len + 1),
        "VerifyCaptured scalars must carry two flags per (Mamba layer, kept length)"
    );
    let mut flags = scalars[2..].chunks_exact(2);
    let mamba = (0..layers)
        .map(|_| {
            (0..=block_len)
                .map(|_| {
                    let flag = flags.next().expect("length checked above");
                    NemotronMambaCache {
                        conv_state: (flag[0] != 0).then(|| tensors.next().expect("conv state")),
                        ssm_state: (flag[1] != 0).then(|| tensors.next().expect("ssm state")),
                    }
                })
                .collect()
        })
        .collect();
    assert!(
        tensors.next().is_none(),
        "VerifyCaptured tensor count disagrees with the scalar encoding"
    );
    (hidden, NemotronSpeculativeCapture { block_len, mamba })
}

impl<'a> MtpTarget for NemotronHMtpTargetAdapter<'a> {
    fn prefill_and_seed(
        &self,
        prompt_tokens: &[i32],
        sampler: &SamplingConfig,
        token_history: &[i32],
        logprobs_config: &LogprobsConfig,
        cancel: &AtomicBool,
    ) -> Option<(i32, MtpVerifyOutput, Option<TokenLogprobData>)> {
        let offset = self.prefill_start_offset.min(prompt_tokens.len());
        let ranges = self.model.mtp_prefill_ranges(
            prompt_tokens.len(),
            offset,
            self.prefill_boundary,
            self.prefill_chunk_size,
        );
        let (last_logits, hidden) = run_prefill_segments(
            &ranges,
            self.prefill_capture.as_ref(),
            |segment| {
                let mut state = self.state.borrow_mut();
                self.model
                    .forward_prefill_ranges_with_hidden_for_sequence(
                        prompt_tokens,
                        segment,
                        state.as_deref_mut(),
                        cancel,
                    )
                    .expect("the MTP gates admit a Nemotron-H prompt with a suffix to forward")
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
            &last_logits,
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
        self.model.input_embeddings(&input_ids)
    }

    fn verify_forward_tree(
        &self,
        _tree: &DraftTree,
        _sampler: &SamplingConfig,
        _logprobs_config: &LogprobsConfig,
    ) -> Result<VerifyForwardOutput, TreeVerifyUnsupported> {
        Err(TreeVerifyUnsupported {
            reason: "Nemotron-H is a Mamba-2 hybrid; the recurrence has no attention mask, so a \
                     flattened tree would fold state through siblings",
        })
    }

    fn verify_forward(
        &self,
        verify_input: &[i32],
        sampler: &SamplingConfig,
        logprobs_config: &LogprobsConfig,
        draw_position: usize,
    ) -> VerifyForwardOutput {
        let out = {
            let mut state = self.state.borrow_mut();
            self.model
                .forward_speculative_for_sequence(verify_input, state.as_deref_mut())
                .expect("a verify block holds at least the bonus token")
        };
        // The output-suppression bias goes before the argmax and the logprob
        // extraction (issue #350); an empty map is the raw logits.
        let logits = if sampler.token_bias.is_empty() {
            out.logits
        } else {
            mlxcel_core::sampling::apply_token_bias(&out.logits, &sampler.token_bias)
        };
        let target_tokens = Gemma4MtpTargetAdapter::verify_tokens(&logits, sampler, draw_position);
        let target_logprobs =
            Gemma4MtpTargetAdapter::per_position_logprobs(&logits, &target_tokens, logprobs_config);
        VerifyForwardOutput {
            target_tokens,
            target_logprobs,
            captured: flatten_captured(out.hidden, out.capture),
        }
    }

    fn verify_finalize_tree(
        &self,
        _path: &[usize],
        _block_size: usize,
        _captured: VerifyCaptured,
    ) -> Result<MtpVerifyOutput, TreeVerifyUnsupported> {
        Err(TreeVerifyUnsupported {
            reason: "Nemotron-H restores its Mamba-2 state from a per-position history of one \
                     linear block, and a scattered tree path has no such history",
        })
    }

    fn verify_finalize(
        &self,
        accepted: usize,
        block_size: usize,
        captured: VerifyCaptured,
    ) -> MtpVerifyOutput {
        let (hidden, capture) = unflatten_captured(captured);
        let next_hidden = Gemma4MtpTargetAdapter::hidden_at_position(&hidden, accepted);
        // Keep the bonus plus the accepted drafts; a fully accepted block is
        // simply committed.
        let keep = (accepted + 1).min(capture.block_len);
        if keep < capture.block_len {
            let mut state = self.state.borrow_mut();
            if let Err(err) = self.model.rollback_speculative_cache_for_sequence(
                state.as_deref_mut(),
                &capture,
                keep,
            ) {
                tracing::error!(
                    error = %err,
                    accepted,
                    block_size,
                    "Nemotron-H MTP rollback failed; the sequence state may be ahead of its tokens"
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
        self.eos_token_ids.clone()
    }
}

#[cfg(test)]
#[path = "nemotron_h_mtp_target_tests.rs"]
mod tests;
