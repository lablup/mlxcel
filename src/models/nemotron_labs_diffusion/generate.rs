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
//! A port of mlx-vlm `LanguageModel.generate_blocks` with its default
//! `native` sampler, `head_scoring="full"`, `ar_weight=0` and
//! `eos_early_stop=True`, as `mlx_vlm.generate` calls it:
//!
//! 1. The prompt is prefilled causally into per-layer KV caches and the
//!    autoregressive head picks the next token.
//! 2. Each block of `block_length` positions (the last one is cut to the
//!    remaining budget) holds that token followed by mask tokens. Up to
//!    `min(steps, block_length)` denoising steps each run the block
//!    bidirectionally against the frozen prefix, score only the still-masked
//!    positions, and reveal every one whose chosen-token probability is at
//!    least `threshold`, plus the single most confident one so every step
//!    makes progress. The last step reveals everything left.
//! 3. The finished block is committed causally into the caches and the head
//!    picks the token that opens the next block.
//! 4. Generation stops after the block that holds the first EOS, or at the
//!    token budget.
//!
//! The confidence is `exp(logit[token] - logsumexp(logits))` in the logits'
//! own dtype and the threshold compares in that dtype, as the reference's
//! `token_prob >= threshold` does, so a bf16 model compares against
//! `bf16(0.9) = 0.8984375`.
//!
//! Every forward here uses the reference's f32 eager attention
//! ([`super::eager_attention`]), which the `native` sampler switches on.
//!
//! One shortcut changes no output: a block whose opening token is already EOS
//! is not denoised, because the reference truncates at that EOS anyway.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::{NemotronLabsDiffusionModel, PREFILL_CHUNK};

/// Default block length (mlx-vlm's `default_block_length or 32`).
pub const DEFAULT_BLOCK_LENGTH: usize = 32;
/// Default confidence threshold (mlx-vlm `DEFAULT_DIFFUSION_CONFIDENCE_THRESHOLD`
/// and the `ModelConfig.default_diffusion_threshold` default).
pub const DEFAULT_THRESHOLD: f32 = 0.9;

/// How a request decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NldGenerationMode {
    /// Left-to-right decoding through the ordinary engine.
    Ar,
    /// Block diffusion through [`NemotronLabsDiffusionModel::generate_diffusion_streaming`].
    Diffusion,
}

impl NldGenerationMode {
    /// Parse a mode name. `ar` / `autoregressive` and `diffusion` /
    /// `block-diffusion` / `block_diffusion` are accepted; the reference's
    /// self-speculative `linear_speculative` mode is refused as not ported.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ar" | "autoregressive" => Ok(Self::Ar),
            "diffusion" | "block-diffusion" | "block_diffusion" => Ok(Self::Diffusion),
            "linear_speculative" | "linear_spec" | "linear-speculative" => Err(
                "Nemotron-Labs-Diffusion self-speculative (linear_speculative) decoding is not \
                 supported yet; use \"ar\" or \"diffusion\""
                    .to_string(),
            ),
            other => Err(format!(
                "unknown Nemotron-Labs-Diffusion generation mode {other:?}; expected \"ar\" or \
                 \"diffusion\""
            )),
        }
    }
}

/// Options for one block-diffusion generation.
#[derive(Debug, Clone)]
pub struct NldGenerateOptions {
    /// Maximum number of new tokens.
    pub max_new_tokens: usize,
    /// Block length (positive).
    pub block_length: usize,
    /// Denoising steps per block; `None` takes the checkpoint's
    /// `default_diffusion_steps`. Clamped to `[1, block length]`.
    pub steps: Option<usize>,
    /// Confidence threshold in `[0, 1]`; `None` takes the checkpoint's
    /// `default_diffusion_threshold`, else [`DEFAULT_THRESHOLD`].
    pub threshold: Option<f32>,
    /// Sampling temperature; `<= 0` is greedy.
    pub temperature: f32,
    /// Top-k cutoff for `temperature > 0` (`<= 0` disables).
    pub top_k: i32,
    /// Top-p cutoff for `temperature > 0` (`>= 1` disables).
    pub top_p: f32,
    /// Extra stop ids, unioned with the checkpoint EOS set.
    pub extra_eos_token_ids: Vec<i32>,
    /// Polled once per denoising step.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for NldGenerateOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            block_length: DEFAULT_BLOCK_LENGTH,
            steps: None,
            threshold: None,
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
    pub finish_reason: NldFinishReason,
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

/// Which masked positions one denoising step reveals.
///
/// `keep[i]` says masked position `i` cleared the threshold and `conf[i]` is
/// its confidence. On the forced last step, or when one position is left,
/// every position is revealed. Otherwise the kept ones plus the most
/// confident one (the first on a tie, like a stable descending sort).
pub fn select_transfer(keep: &[bool], conf: &[f32], force: bool) -> Vec<bool> {
    debug_assert_eq!(keep.len(), conf.len());
    if force || keep.len() <= 1 {
        return vec![true; keep.len()];
    }
    let mut out = keep.to_vec();
    let mut best = 0;
    for (i, &c) in conf.iter().enumerate() {
        if c > conf[best] {
            best = i;
        }
    }
    out[best] = true;
    out
}

/// Index of the first EOS in `tokens`.
pub fn first_eos(tokens: &[i32], eos: &[i32]) -> Option<usize> {
    tokens.iter().position(|t| eos.contains(t))
}

/// The most negative finite value of `dt` (`mx.finfo(dt).min`).
fn dtype_min(dt: i32) -> f32 {
    if dt == dtype::BFLOAT16 {
        -3.389_531_4e38
    } else if dt == dtype::FLOAT16 {
        -65504.0
    } else {
        f32::MIN
    }
}

fn to_vec_i32(array: &MlxArray) -> Vec<i32> {
    let a = mlxcel_core::astype(array, dtype::INT32);
    mlxcel_core::eval(&a);
    mlxcel_core::array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|b| i32::from_ne_bytes(b.try_into().expect("4-byte i32")))
        .collect()
}

fn to_vec_f32(array: &MlxArray) -> Vec<f32> {
    let a = mlxcel_core::astype(array, dtype::FLOAT32);
    mlxcel_core::eval(&a);
    mlxcel_core::array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes(b.try_into().expect("4-byte f32")))
        .collect()
}

/// Apply temperature, top-k and top-p to `logits` `[..., vocab]` in their own
/// dtype, as mlx-vlm `_sample_with_temperature_topk_topp` does before
/// sampling: top-k keeps logits at or above the k-th largest, top-p keeps the
/// smallest descending prefix whose f32 probability mass reaches `p`, and
/// every dropped logit becomes the dtype's most negative finite value.
pub(crate) fn process_logits(
    logits: &MlxArray,
    temperature: f32,
    top_k: i32,
    top_p: f32,
) -> UniquePtr<MlxArray> {
    let dt = mlxcel_core::array_dtype(logits);
    let neg = mlxcel_core::full_f32(&[], dtype_min(dt), dt);
    let mut out = if (temperature - 1.0).abs() > f32::EPSILON {
        let t = mlxcel_core::full_f32(&[], temperature, dt);
        mlxcel_core::divide(logits, &t)
    } else {
        mlxcel_core::copy(logits)
    };
    let vocab = *mlxcel_core::array_shape(&out)
        .last()
        .expect("logits rank >= 1");
    if top_k > 0 && top_k < vocab {
        let top = mlxcel_core::topk(&out, top_k, -1);
        let kth = mlxcel_core::min_axis(&top, -1, true);
        let drop = mlxcel_core::less(&out, &kth);
        out = mlxcel_core::where_cond(&drop, &neg, &out);
    }
    if top_p < 1.0 {
        let order = mlxcel_core::argsort(&mlxcel_core::negative(&out), -1);
        let sorted = mlxcel_core::take_along_axis(&out, &order, -1);
        let probs = mlxcel_core::softmax_precise(&mlxcel_core::astype(&sorted, dtype::FLOAT32), -1);
        let cumulative = mlxcel_core::cumsum(&probs, -1, false, true);
        let p = mlxcel_core::full_f32(&[], top_p, dtype::FLOAT32);
        let over = mlxcel_core::greater(&cumulative, &p);
        // Shift right by one so the token that crosses `p` is kept.
        let shape = mlxcel_core::array_shape(&over);
        let rank = shape.len();
        let mut head_stop = shape.clone();
        head_stop[rank - 1] = vocab - 1;
        let starts = vec![0; rank];
        let head = mlxcel_core::slice(&over, &starts, &head_stop);
        let mut first_shape = shape.clone();
        first_shape[rank - 1] = 1;
        let first = mlxcel_core::astype(
            &mlxcel_core::zeros(&first_shape, dtype::INT32),
            mlxcel_core::array_dtype(&over),
        );
        let sorted_drop = mlxcel_core::concatenate(&first, &head, -1);
        let inverse = mlxcel_core::argsort(&order, -1);
        let drop = mlxcel_core::take_along_axis(&sorted_drop, &inverse, -1);
        out = mlxcel_core::where_cond(&drop, &neg, &out);
    }
    out
}

impl NemotronLabsDiffusionModel {
    /// Tokens for `logits` `[1, R, vocab]`: argmax when greedy, otherwise a
    /// categorical draw from the processed logits. With `want_conf`, also
    /// the chosen token's probability under the (processed) logits, in the
    /// logits' dtype.
    pub(super) fn choose(
        &self,
        logits: &MlxArray,
        options: &NldGenerateOptions,
        want_conf: bool,
    ) -> (UniquePtr<MlxArray>, Option<UniquePtr<MlxArray>>) {
        let processed = if options.temperature > 0.0 {
            process_logits(logits, options.temperature, options.top_k, options.top_p)
        } else {
            mlxcel_core::copy(logits)
        };
        let tokens = if options.temperature > 0.0 {
            mlxcel_core::random_categorical(&mlxcel_core::astype(&processed, dtype::FLOAT32), -1)
        } else {
            mlxcel_core::argmax(&processed, -1, false)
        };
        let tokens = mlxcel_core::astype(&tokens, dtype::INT32);
        if !want_conf {
            return (tokens, None);
        }
        let chosen = mlxcel_core::squeeze_axis(
            &mlxcel_core::take_along_axis(&processed, &mlxcel_core::expand_dims(&tokens, -1), -1),
            -1,
        );
        let lse = mlxcel_core::logsumexp_axis(&processed, -1, false);
        let conf = mlxcel_core::exp(&mlxcel_core::subtract(&chosen, &lse));
        (tokens, Some(conf))
    }

    /// The token the autoregressive head picks after `hidden` `[1, L, H]`.
    fn next_token(&self, hidden: &MlxArray, options: &NldGenerateOptions) -> i32 {
        let shape = mlxcel_core::array_shape(hidden);
        let last = mlxcel_core::slice(hidden, &[0, shape[1] - 1, 0], &[1, shape[1], shape[2]]);
        let logits = self.project(&last);
        let (token, _) = self.choose(&logits, options, false);
        to_vec_i32(&token)[0]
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
        if prompt_tokens.is_empty() {
            return Err("Nemotron-Labs-Diffusion: the prompt must hold at least one token".into());
        }
        if options.block_length == 0 {
            return Err("Nemotron-Labs-Diffusion: block length must be a positive integer".into());
        }
        let threshold = options
            .threshold
            .or(self.default_threshold)
            .unwrap_or(DEFAULT_THRESHOLD);
        if !(0.0..=1.0).contains(&threshold) {
            return Err(format!(
                "Nemotron-Labs-Diffusion: diffusion threshold {threshold} is outside [0, 1]"
            ));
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
        let steps = options.steps.unwrap_or(self.default_steps).max(1);
        let mut eos = self.eos_token_ids.clone();
        for &id in &options.extra_eos_token_ids {
            if !eos.contains(&id) {
                eos.push(id);
            }
        }
        let cancelled = || {
            options
                .cancel
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Relaxed))
        };

        let prompt_len = prompt_tokens.len();
        let mut stats = NldGenerationStats {
            prompt_tokens: prompt_len,
            prompt_time_s: 0.0,
            prompt_tps: 0.0,
            generated_tokens: 0,
            generation_time_s: 0.0,
            generation_tps: 0.0,
            denoising_steps: 0,
            blocks: 0,
            finish_reason: NldFinishReason::Length,
        };
        if options.max_new_tokens == 0 {
            return Ok(stats);
        }

        // 1. Prefill, chunked to bound the eager f32 score tensor.
        let prefill_start = Instant::now();
        let mut caches = self.make_diffusion_caches();
        let mut last_hidden = None;
        for chunk in prompt_tokens.chunks(PREFILL_CHUNK) {
            let ids = mlxcel_core::from_slice_i32(chunk, &[1, chunk.len() as i32]);
            let hidden = self.hidden_append(&ids, &mut caches);
            for cache in &caches {
                cache.eval_state();
            }
            last_hidden = Some(hidden);
        }
        let mut next = self.next_token(last_hidden.as_ref().expect("non-empty prompt"), options);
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
                denoise_step_count(steps, len)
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
                let ids = mlxcel_core::from_slice_i32(&block, &[1, len as i32]);
                let hidden = self.hidden_readonly(&ids, &caches);
                let index = mlxcel_core::from_slice_i32(&masked, &[masked.len() as i32]);
                let rows = mlxcel_core::take(&hidden, &index, 1);
                let logits = self.project(&rows);
                let need_conf = !force && masked.len() > 1;
                let (tokens, conf) = self.choose(&logits, options, need_conf);
                stats.denoising_steps += 1;
                let tokens = to_vec_i32(&tokens);
                let (transfer, confidence) = match conf {
                    Some(conf) => {
                        let cut =
                            mlxcel_core::full_f32(&[], threshold, mlxcel_core::array_dtype(&conf));
                        let keep = to_vec_i32(&mlxcel_core::greater_equal(&conf, &cut));
                        let keep: Vec<bool> = keep.iter().map(|&k| k != 0).collect();
                        let conf = to_vec_f32(&conf);
                        (select_transfer(&keep, &conf, false), Some(conf))
                    }
                    None => (vec![true; masked.len()], None),
                };
                on_step(&NldStepTrace::Scored {
                    block: block_idx,
                    step,
                    positions: masked.clone(),
                    tokens: tokens.clone(),
                    confidence,
                });
                for (i, &reveal) in transfer.iter().enumerate() {
                    if reveal {
                        block[masked[i] as usize] = tokens[i];
                    }
                }
                mlxcel_core::clear_memory_cache();
                if force {
                    break;
                }
                masked_count -= transfer.iter().filter(|&&r| r).count();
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
            let hidden = self.hidden_append(&ids, &mut caches);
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
