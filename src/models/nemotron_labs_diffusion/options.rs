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

//! Option, mode, stats and trace types for Nemotron-Labs-Diffusion's
//! model-owned decode loops.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use super::sampler::NldSampler;

/// Default block length (mlx-vlm's `default_block_length or 32`).
pub const DEFAULT_BLOCK_LENGTH: usize = 32;
/// Default confidence threshold (mlx-vlm `DEFAULT_DIFFUSION_CONFIDENCE_THRESHOLD`
/// and the `ModelConfig.default_diffusion_threshold` default).
pub const DEFAULT_THRESHOLD: f32 = 0.9;
/// The threshold of a checkpoint whose `default_diffusion_threshold` is an
/// explicit `null`: `mlx_vlm.generate` then passes none and `generate_blocks`
/// falls to its own default.
pub const NULL_CONFIG_THRESHOLD: f32 = 0.95;
/// Default lower bound of the `confidence_threshold_bound` sampler
/// (`ModelConfig.default_diffusion_min_threshold`).
pub const DEFAULT_MIN_THRESHOLD: f32 = 0.45;
/// The lower bound of a checkpoint whose `default_diffusion_min_threshold`
/// is an explicit `null` (`generate_blocks`' `0.5 if min_threshold is None`).
pub const NULL_CONFIG_MIN_THRESHOLD: f32 = 0.5;
/// Default positional-threshold factor of `confidence_threshold_bound`
/// (`ModelConfig.default_diffusion_sampling_scaling_factor`). The other
/// samplers default to 1.
pub const DEFAULT_BOUND_SCALING_FACTOR: f32 = 2.0;

/// How a request decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NldGenerationMode {
    /// Left-to-right decoding through the ordinary engine.
    Ar,
    /// Block diffusion through
    /// [`super::NemotronLabsDiffusionModel::generate_diffusion_streaming`].
    Diffusion,
    /// Self-speculative decoding through
    /// [`super::NemotronLabsDiffusionModel::generate_linear_speculative_streaming`]:
    /// a LoRA draft of the next window, verified causally.
    LinearSpeculative,
}

impl NldGenerationMode {
    /// Parse a mode name: `ar` / `autoregressive`, `diffusion` /
    /// `block-diffusion` / `block_diffusion`, and `linear_speculative` /
    /// `linear_spec` / `linear-speculative`.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ar" | "autoregressive" => Ok(Self::Ar),
            "diffusion" | "block-diffusion" | "block_diffusion" => Ok(Self::Diffusion),
            "linear_speculative" | "linear_spec" | "linear-speculative" => {
                Ok(Self::LinearSpeculative)
            }
            other => Err(format!(
                "unknown Nemotron-Labs-Diffusion generation mode {other:?}; expected \"ar\", \
                 \"diffusion\" or \"linear_speculative\""
            )),
        }
    }

    /// The canonical name, as `--generation-mode` spells it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Ar => "ar",
            Self::Diffusion => "diffusion",
            Self::LinearSpeculative => "linear_speculative",
        }
    }
}

/// Options for one block-diffusion or self-speculative generation.
#[derive(Debug, Clone)]
pub struct NldGenerateOptions {
    /// Maximum number of new tokens.
    pub max_new_tokens: usize,
    /// Block length (positive). Self-speculative decoding drafts windows of
    /// at most `min(block_length, 32)` tokens.
    pub block_length: usize,
    /// Denoising steps per block; `None` takes the checkpoint's
    /// `default_diffusion_steps`. Clamped to `[1, block length]`.
    pub steps: Option<usize>,
    /// Confidence threshold in `[0, 1]`; `None` takes the checkpoint's
    /// `default_diffusion_threshold` ([`DEFAULT_THRESHOLD`] when the key is
    /// absent, [`NULL_CONFIG_THRESHOLD`] when it is `null`).
    pub threshold: Option<f32>,
    /// The reveal rule; `None` takes the checkpoint's
    /// `default_diffusion_sampler` (`native` when absent).
    pub sampler: Option<NldSampler>,
    /// Lower bound of `confidence_threshold_bound`; `None` takes the
    /// checkpoint's `default_diffusion_min_threshold`
    /// ([`DEFAULT_MIN_THRESHOLD`] when absent).
    pub min_threshold: Option<f32>,
    /// Factor of the positional threshold `1 - factor / (rank + 2)`; `None`
    /// takes the checkpoint's `default_diffusion_sampling_scaling_factor`
    /// ([`DEFAULT_BOUND_SCALING_FACTOR`]) for `confidence_threshold_bound`
    /// and 1 for the other samplers.
    pub sampling_scaling_factor: Option<f32>,
    /// Positions the `fixed` sampler reveals per step (at least one).
    pub num_to_transfer: usize,
    /// Cap on the positions one step reveals, clamped to
    /// `[1, block length]`. `native` ignores it.
    pub max_transfer_per_step: Option<usize>,
    /// Weight in `[0, 1]` of the causal hidden states mixed into each
    /// denoising step; `0` runs no causal forward. Block diffusion only.
    pub ar_weight: f32,
    /// Sampling temperature; `<= 0` is greedy.
    pub temperature: f32,
    /// Top-k cutoff for `temperature > 0` (`<= 0` disables).
    pub top_k: i32,
    /// Top-p cutoff for `temperature > 0` (`>= 1` disables).
    pub top_p: f32,
    /// Extra stop ids, unioned with the checkpoint EOS set.
    pub extra_eos_token_ids: Vec<i32>,
    /// Polled once per denoising step, and once per self-speculative round.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for NldGenerateOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            block_length: DEFAULT_BLOCK_LENGTH,
            steps: None,
            threshold: None,
            sampler: None,
            min_threshold: None,
            sampling_scaling_factor: None,
            num_to_transfer: 1,
            max_transfer_per_step: None,
            ar_weight: 0.0,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            extra_eos_token_ids: Vec::new(),
            cancel: None,
        }
    }
}

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NldFinishReason {
    /// Reached `max_new_tokens`.
    Length,
    /// Reached an EOS / stop token.
    Stop,
    /// The callback or the cancel flag stopped it.
    Aborted,
    /// The final tokens repeat a pattern the caller asked to stop on. Only MIR
    /// checks for one.
    RepetitionLoop,
}

/// Counters for one generation.
#[derive(Debug, Clone)]
pub struct NldGenerationStats {
    pub prompt_tokens: usize,
    pub prompt_time_s: f64,
    pub prompt_tps: f64,
    pub generated_tokens: usize,
    pub generation_time_s: f64,
    pub generation_tps: f64,
    /// Bidirectional denoising forwards over all blocks.
    pub denoising_steps: usize,
    /// Blocks started.
    pub blocks: usize,
    /// Extra causal forwards run for `ar_weight > 0`, one per denoising step.
    pub mixed_ar_forwards: usize,
    /// Self-speculative rounds (one verify forward each).
    pub spec_rounds: usize,
    /// Self-speculative LoRA draft forwards.
    pub draft_forwards: usize,
    /// Self-speculative causal verify forwards.
    pub verify_forwards: usize,
    /// Tokens the self-speculative rounds accepted (the first token comes
    /// from the prefill and is not counted).
    pub accepted_tokens: usize,
    pub finish_reason: NldFinishReason,
}

impl NldGenerationStats {
    pub(super) fn new(prompt_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            prompt_time_s: 0.0,
            prompt_tps: 0.0,
            generated_tokens: 0,
            generation_time_s: 0.0,
            generation_tps: 0.0,
            denoising_steps: 0,
            blocks: 0,
            mixed_ar_forwards: 0,
            spec_rounds: 0,
            draft_forwards: 0,
            verify_forwards: 0,
            accepted_tokens: 0,
            finish_reason: NldFinishReason::Length,
        }
    }

    /// Mean tokens accepted per self-speculative round.
    pub fn mean_accepted_per_round(&self) -> f64 {
        if self.spec_rounds == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.spec_rounds as f64
        }
    }
}

/// One forward of the block loop, for tracing against the reference.
#[derive(Debug, Clone, PartialEq)]
pub enum NldStepTrace {
    /// The canvas fed to denoising step `step` of block `block`.
    Denoise {
        block: usize,
        step: usize,
        canvas: Vec<i32>,
    },
    /// What that step scored: the masked block positions, the token chosen
    /// for each, and its confidence (absent on a step that reveals every
    /// position without comparing).
    Scored {
        block: usize,
        step: usize,
        positions: Vec<i32>,
        tokens: Vec<i32>,
        confidence: Option<Vec<f32>>,
    },
    /// The finished canvas of block `block`, committed to the caches.
    Commit { block: usize, canvas: Vec<i32> },
}

/// One self-speculative round, for tracing against the reference.
#[derive(Debug, Clone, PartialEq)]
pub struct NldSpecRound {
    /// Positions drafted and verified this round.
    pub window: usize,
    /// The block the verify forward read: the opening token, then the draft.
    pub draft_canvas: Vec<i32>,
    /// The causal head's token after each position of `draft_canvas`.
    pub verify_tokens: Vec<i32>,
    /// Tokens of `verify_tokens` accepted.
    pub accepted: usize,
}
