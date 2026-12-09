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

//! Block-diffusion generation for Nemotron-Labs-Diffusion.
//!
//! A port of mlx-vlm `LanguageModel.generate_blocks` with
//! `head_scoring="full"` and `eos_early_stop=True`, as `mlx_vlm.generate`
//! calls it:
//!
//! 1. The prompt is prefilled causally into per-layer KV caches and the
//!    autoregressive head picks the next token.
//! 2. Each block of `block_length` positions (the last one is cut to the
//!    remaining budget) holds that token followed by mask tokens. Up to
//!    `min(steps, block_length)` denoising steps each run the block
//!    bidirectionally against the frozen prefix, score only the still-masked
//!    positions, and reveal the ones the sampler keeps
//!    ([`super::sampler`]), always including the most confident one so every
//!    step makes progress. The last step reveals everything left.
//! 3. The finished block is committed causally into the caches and the head
//!    picks the token that opens the next block.
//! 4. Generation stops after the block that holds the first EOS, or at the
//!    token budget.
//!
//! The confidence is `exp(logit[token] - logsumexp(logits))` in the logits'
//! own dtype and the samplers compare in that dtype, as the reference does,
//! so a bf16 model compares against `bf16(0.9) = 0.8984375`.
//!
//! With `ar_weight > 0` each step also runs the block causally (read-only)
//! and scores `(1 - w) * h_bi + w * shift(h_causal)`, where the shift moves
//! the causal hidden states one position right and keeps the bidirectional
//! state of the opening token.
//!
//! The `native` sampler runs every forward with the reference's f32 eager
//! attention; the other samplers use MLX's fast attention
//! ([`super::NldAttention`]).
//!
//! One shortcut changes no output: a block whose opening token is already EOS
//! is not denoised, because the reference truncates at that EOS anyway.

use std::sync::atomic::Ordering;
use std::time::Instant;

use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

use super::forward::NldAttention;
use super::options::{
    DEFAULT_BOUND_SCALING_FACTOR, NldFinishReason, NldGenerateOptions, NldGenerationStats,
    NldStepTrace,
};
use super::sampler::{NldSampler, RevealRule};
use super::sampling::{to_vec_f32, to_vec_i32};
use super::{FAST_PREFILL_CHUNK, NemotronLabsDiffusionModel, PREFILL_CHUNK};

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

/// Lengths of the blocks covering `gen_length` tokens: full blocks, then the
/// remainder (mlx-vlm `current_block_length = min(block_length, remaining)`).
///
/// Lazy, so a huge `gen_length` costs nothing until generation reaches it.
pub fn block_lengths(
    gen_length: usize,
    block_length: usize,
) -> impl ExactSizeIterator<Item = usize> {
    let block_length = block_length.max(1);
    (0..gen_length.div_ceil(block_length))
        .map(move |i| block_length.min(gen_length - i * block_length))
}

/// Denoising steps a block of `len` positions gets: `min(steps, len)`, at
/// least one, and none for a one-position block (nothing is masked).
pub fn denoise_step_count(steps: usize, len: usize) -> usize {
    if len <= 1 { 0 } else { steps.clamp(1, len) }
}

/// Index of the first EOS in `tokens`.
pub fn first_eos(tokens: &[i32], eos: &[i32]) -> Option<usize> {
    tokens.iter().position(|t| eos.contains(t))
}

/// The settings one block-diffusion generation runs with, after the request
/// options fell back to the checkpoint's defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NldDiffusionSettings {
    /// Denoising steps per block, at least one.
    pub steps: usize,
    /// The reveal rule and its parameters.
    pub rule: RevealRule,
    /// The attention every forward of the generation uses.
    pub attention: NldAttention,
    /// Weight of the causal hidden states mixed into each step.
    pub ar_weight: f32,
}

/// What one denoising step produced for the masked positions it scored.
pub(crate) struct NldStepOutcome {
    /// The token chosen for each masked position.
    pub tokens: Vec<i32>,
    /// Its confidence; absent on a step that reveals without comparing.
    pub confidence: Option<Vec<f32>>,
    /// Whether the step reveals it.
    pub reveal: Vec<bool>,
}

/// Tokens per prefill forward for `attention`.
pub(super) fn prefill_chunk_len(attention: NldAttention) -> usize {
    match attention {
        NldAttention::Eager => PREFILL_CHUNK,
        NldAttention::Fast => FAST_PREFILL_CHUNK,
    }
}

impl NemotronLabsDiffusionModel {
    /// Resolve `options` against the checkpoint defaults and validate them.
    pub fn resolve_diffusion_settings(
        &self,
        options: &NldGenerateOptions,
    ) -> Result<NldDiffusionSettings, String> {
        if options.block_length == 0 {
            return Err("Nemotron-Labs-Diffusion: block length must be a positive integer".into());
        }
        let unit = |name: &str, value: f32| {
            if (0.0..=1.0).contains(&value) {
                Ok(value)
            } else {
                Err(format!(
                    "Nemotron-Labs-Diffusion: {name} {value} is outside [0, 1]"
                ))
            }
        };
        let threshold = unit(
            "diffusion threshold",
            options.threshold.unwrap_or(self.default_threshold),
        )?;
        if !(0.0..=1.0).contains(&options.ar_weight) {
            return Err(format!(
                "Nemotron-Labs-Diffusion: ar_weight must be between 0.0 and 1.0 (got {})",
                options.ar_weight
            ));
        }
        let sampler = match options.sampler {
            Some(sampler) => sampler,
            None => NldSampler::parse(&self.default_sampler)
                .and_then(|parsed| {
                    parsed.ok_or_else(|| "\"default\" does not name a sampler".to_string())
                })
                .map_err(|e| {
                    format!(
                        "Nemotron-Labs-Diffusion: invalid default_diffusion_sampler in config.json: {e}"
                    )
                })?,
        };
        let min_threshold = unit(
            "diffusion min threshold",
            options.min_threshold.unwrap_or(self.default_min_threshold),
        )?;
        let scaling_factor = options.sampling_scaling_factor.unwrap_or(match sampler {
            NldSampler::ConfidenceThresholdBound => self
                .default_scaling_factor
                .unwrap_or(DEFAULT_BOUND_SCALING_FACTOR),
            _ => 1.0,
        });
        if !scaling_factor.is_finite() {
            return Err(format!(
                "Nemotron-Labs-Diffusion: diffusion scaling factor {scaling_factor} is not finite"
            ));
        }
        Ok(NldDiffusionSettings {
            steps: options.steps.unwrap_or(self.default_steps).max(1),
            rule: RevealRule {
                sampler,
                threshold,
                min_threshold,
                scaling_factor,
                num_to_transfer: options.num_to_transfer,
                max_transfer_per_step: options
                    .max_transfer_per_step
                    .map(|cap| cap.clamp(1, options.block_length)),
            },
            attention: sampler.attention(),
            ar_weight: options.ar_weight,
        })
    }

    /// Final-normed hidden states one denoising step scores for the block
    /// `ids` `[1, L]`: the bidirectional states, mixed with the shifted
    /// causal ones when `ar_weight > 0`.
    pub(crate) fn denoise_hidden(
        &self,
        ids: &MlxArray,
        caches: &[KVCache],
        attention: NldAttention,
        ar_weight: f32,
    ) -> UniquePtr<MlxArray> {
        let hidden = self.hidden_readonly(ids, caches, attention);
        if ar_weight <= 0.0 {
            return hidden;
        }
        let causal = self.hidden_readonly_causal(ids, caches, attention);
        let shape = mlxcel_core::array_shape(&hidden);
        let (len, width) = (shape[1], shape[2]);
        let first = mlxcel_core::slice(&hidden, &[0, 0, 0], &[1, 1, width]);
        let rest = mlxcel_core::slice(&causal, &[0, 0, 0], &[1, len - 1, width]);
        let shifted = mlxcel_core::concatenate(&first, &rest, 1);
        // `(1.0 - w) * h + w * shifted` with the scalars in the activation
        // dtype, as Python's weak floats are.
        let dt = mlxcel_core::array_dtype(&hidden);
        let keep = mlxcel_core::full_f32(&[], (1.0 - f64::from(ar_weight)) as f32, dt);
        let mix = mlxcel_core::full_f32(&[], ar_weight, dt);
        let mixed = mlxcel_core::add(
            &mlxcel_core::multiply(&keep, &hidden),
            &mlxcel_core::multiply(&mix, &shifted),
        );
        mlxcel_core::astype(&mixed, dt)
    }

    /// One denoising step over `block` against the frozen `caches`: score
    /// the `masked` positions and decide which to reveal. `force` is the
    /// block's last step, which reveals everything.
    pub(crate) fn denoise_step(
        &self,
        block: &[i32],
        masked: &[i32],
        caches: &[KVCache],
        settings: &NldDiffusionSettings,
        options: &NldGenerateOptions,
        force: bool,
    ) -> NldStepOutcome {
        let ids = mlxcel_core::from_slice_i32(block, &[1, block.len() as i32]);
        let hidden = self.denoise_hidden(&ids, caches, settings.attention, settings.ar_weight);
        let index = mlxcel_core::from_slice_i32(masked, &[masked.len() as i32]);
        let rows = mlxcel_core::take(&hidden, &index, 1);
        let logits = self.project(&rows);
        let need_conf = !force && masked.len() > 1;
        let (tokens, conf) = self.choose(&logits, options, need_conf);
        let tokens = to_vec_i32(&tokens);
        match conf {
            Some(conf) => {
                let conf = mlxcel_core::reshape(&conf, &[masked.len() as i32]);
                let host = to_vec_f32(&conf);
                let reveal = settings.rule.select(&conf, &host, false);
                NldStepOutcome {
                    tokens,
                    confidence: Some(host),
                    reveal,
                }
            }
            None => NldStepOutcome {
                tokens,
                confidence: None,
                reveal: vec![true; masked.len()],
            },
        }
    }

    /// Causal prefill of `prompt_tokens` into `caches`, returning the last
    /// forward's hidden states. `Eager` prefills in [`PREFILL_CHUNK`] chunks
    /// to bound its f32 score tensor; `Fast` in [`FAST_PREFILL_CHUNK`] chunks
    /// to bound the MLP activations, which keeps a prompt that short in one
    /// pass, as the reference runs it.
    pub(super) fn prefill(
        &self,
        prompt_tokens: &[i32],
        caches: &mut [KVCache],
        attention: NldAttention,
    ) -> UniquePtr<MlxArray> {
        let mut last_hidden = None;
        for chunk in prompt_tokens.chunks(prefill_chunk_len(attention)) {
            let ids = mlxcel_core::from_slice_i32(chunk, &[1, chunk.len() as i32]);
            let hidden = self.hidden_append(&ids, caches, attention);
            for cache in caches.iter() {
                cache.eval_state();
            }
            last_hidden = Some(hidden);
        }
        last_hidden.expect("non-empty prompt")
    }

    /// The checks every model-owned decode loop runs on its prompt.
    pub(super) fn validate_prompt(&self, prompt_tokens: &[i32]) -> Result<(), String> {
        if prompt_tokens.is_empty() {
            return Err("Nemotron-Labs-Diffusion: the prompt must hold at least one token".into());
        }
        if let Some(&bad) = prompt_tokens
            .iter()
            .find(|&&t| t < 0 || t >= self.vocab_size)
        {
            return Err(format!(
                "Nemotron-Labs-Diffusion: prompt token {bad} is out of range for vocab_size {}",
                self.vocab_size
            ));
        }
        Ok(())
    }

    /// The checkpoint EOS set unioned with the request's extra stop ids.
    pub(super) fn stop_ids(&self, options: &NldGenerateOptions) -> Vec<i32> {
        let mut eos = self.eos_token_ids.clone();
        for &id in &options.extra_eos_token_ids {
            if !eos.contains(&id) {
                eos.push(id);
            }
        }
        eos
    }

    /// Stream one block-diffusion generation. `on_token` gets each committed
    /// token and returns `false` to stop; EOS ends generation without being
    /// emitted.
    pub fn generate_diffusion_streaming<F: FnMut(i32) -> bool>(
        &self,
        prompt_tokens: &[i32],
        options: &NldGenerateOptions,
        on_token: F,
    ) -> Result<NldGenerationStats, String> {
        self.generate_diffusion_traced(prompt_tokens, options, on_token, |_| {})
    }

    /// [`Self::generate_diffusion_streaming`] that also reports every block
    /// forward to `on_step`.
    pub fn generate_diffusion_traced<F, T>(
        &self,
        prompt_tokens: &[i32],
        options: &NldGenerateOptions,
        mut on_token: F,
        mut on_step: T,
    ) -> Result<NldGenerationStats, String>
    where
        F: FnMut(i32) -> bool,
        T: FnMut(&NldStepTrace),
    {
        self.validate_prompt(prompt_tokens)?;
        let settings = self.resolve_diffusion_settings(options)?;
        let attention = settings.attention;
        let eos = self.stop_ids(options);
        let cancelled = || {
            options
                .cancel
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Relaxed))
        };

        let prompt_len = prompt_tokens.len();
        let mut stats = NldGenerationStats::new(prompt_len);
        if options.max_new_tokens == 0 {
            return Ok(stats);
        }

        // 1. Prefill.
        let prefill_start = Instant::now();
        let mut caches = self.make_diffusion_caches();
        let last_hidden = self.prefill(prompt_tokens, &mut caches, attention);
        let mut next = self.next_token(&last_hidden, options);
        drop(last_hidden);
        mlxcel_core::clear_memory_cache();
        stats.prompt_time_s = prefill_start.elapsed().as_secs_f64().max(1e-9);
        stats.prompt_tps = prompt_len as f64 / stats.prompt_time_s;
        let generation_start = Instant::now();

        let lengths = block_lengths(options.max_new_tokens, options.block_length);
        let num_blocks = lengths.len();
        let mask = self.mask_token_id;
        'blocks: for (block_idx, len) in lengths.enumerate() {
            stats.blocks += 1;
            let mut block = vec![mask; len];
            block[0] = next;
            let block_steps = if eos.contains(&next) {
                0
            } else {
                denoise_step_count(settings.steps, len)
            };

            // 2. Denoise. Like the reference, the step scores the first
            // `masked_count` mask positions and counts reveals down, so a
            // position whose sampled token is the mask id itself is not
            // scored again.
            let mut masked_count = len.saturating_sub(1);
            for step in 0..block_steps {
                if cancelled() {
                    stats.finish_reason = NldFinishReason::Aborted;
                    break 'blocks;
                }
                if masked_count == 0 {
                    break;
                }
                let masked: Vec<i32> = (0..len)
                    .filter(|&j| block[j] == mask)
                    .take(masked_count)
                    .map(|j| j as i32)
                    .collect();
                if masked.is_empty() {
                    break;
                }
                let force = step + 1 == block_steps;
                on_step(&NldStepTrace::Denoise {
                    block: block_idx,
                    step,
                    canvas: block.clone(),
                });
                let outcome =
                    self.denoise_step(&block, &masked, &caches, &settings, options, force);
                stats.denoising_steps += 1;
                if settings.ar_weight > 0.0 {
                    stats.mixed_ar_forwards += 1;
                }
                on_step(&NldStepTrace::Scored {
                    block: block_idx,
                    step,
                    positions: masked.clone(),
                    tokens: outcome.tokens.clone(),
                    confidence: outcome.confidence,
                });
                for (i, &reveal) in outcome.reveal.iter().enumerate() {
                    if reveal {
                        block[masked[i] as usize] = outcome.tokens[i];
                    }
                }
                mlxcel_core::clear_memory_cache();
                if force {
                    break;
                }
                masked_count -= outcome.reveal.iter().filter(|&&r| r).count();
            }

            // 3. Emit up to the first EOS.
            let end = first_eos(&block, &eos);
            for &token in &block[..end.unwrap_or(len)] {
                stats.generated_tokens += 1;
                if !on_token(token) {
                    stats.finish_reason = NldFinishReason::Aborted;
                    break 'blocks;
                }
            }
            if end.is_some() {
                stats.finish_reason = NldFinishReason::Stop;
                break;
            }
            if block_idx + 1 == num_blocks {
                stats.finish_reason = NldFinishReason::Length;
                break;
            }

            // 4. Commit and pick the token that opens the next block.
            on_step(&NldStepTrace::Commit {
                block: block_idx,
                canvas: block.clone(),
            });
            let ids = mlxcel_core::from_slice_i32(&block, &[1, len as i32]);
            let hidden = self.hidden_append(&ids, &mut caches, attention);
            for cache in &caches {
                cache.eval_state();
            }
            next = self.next_token(&hidden, options);
            mlxcel_core::clear_memory_cache();
        }

        stats.generation_time_s = generation_start.elapsed().as_secs_f64().max(1e-9);
        stats.generation_tps = stats.generated_tokens as f64 / stats.generation_time_s;
        Ok(stats)
    }
}
