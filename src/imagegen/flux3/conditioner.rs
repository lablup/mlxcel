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

//! FLUX.3 prompt conditioning.
//!
//! A port of `Flux3Tokenizer` and `Flux3TextEncoder.get_prompt_embeds` in
//! <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/flux3/text_encoder.py>.
//! The prompt is one user turn through the tokenizer's chat template with the
//! generation prompt, right-padded to `ceil(real / 80) * 80` tokens (capped,
//! truncating, at the request's `max_sequence_length` and 4096). Real tokens
//! sit at positions `0..n` and every padded token at position 1
//! (`cumsum(mask) - 1`, padding set to 1), under a causal mask that also
//! hides padded keys. The hidden states after the tapped layers (pre-norm;
//! the final norm only when the last layer is tapped) are concatenated to
//! `[1, T, 8 * 2560]` and cast to bf16.
//!
//! The Qwen3-VL text backbone loads only up to the deepest tapped layer, in
//! bf16, as upstream's `load_text_encoder` does.

use std::path::Path;

use anyhow::{Result, bail};
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::config::Flux3Config;
use crate::imagegen::flux2::prompt::{Flux2Tokenizer, prepare_text_ids};
use crate::imagegen::qwen3_text_encoder::Qwen3TextEncoder;

/// Upstream `Flux3Tokenizer.tokenize`'s padded length: the real token count,
/// capped at `cap`, rounded up to a multiple of `pad_multiple`, capped again.
#[must_use]
pub fn padded_length(real_tokens: usize, pad_multiple: usize, cap: usize) -> usize {
    let real = real_tokens.min(cap);
    (real.div_ceil(pad_multiple) * pad_multiple).min(cap)
}

/// `cumsum(mask) - 1`, with every padded position set to 1.
#[must_use]
pub fn padding_positions(attention_mask: &[i32]) -> Vec<i32> {
    let mut seen = 0;
    attention_mask
        .iter()
        .map(|&m| {
            seen += m;
            if m == 0 { 1 } else { seen - 1 }
        })
        .collect()
}

/// Encoded prompt features and their text ids.
pub struct PromptFeatures {
    /// `[1, T, len(text_layers) * hidden]` bf16.
    pub embeds: UniquePtr<MlxArray>,
    /// `[T, 4]` int32 `(0, 0, 0, i)`.
    pub text_ids: UniquePtr<MlxArray>,
}

/// The tokenizer of `text_encoder/` and the padding rule.
pub struct Flux3Tokenizer {
    inner: Flux2Tokenizer,
    pad_multiple: usize,
    max_tokens: usize,
}

impl Flux3Tokenizer {
    /// Load `<text_encoder>/tokenizer.json` and its chat template.
    ///
    /// FLUX.2's tokenizer wrapper renders the template with
    /// `enable_thinking=False`; the Qwen3-VL template reads no such variable,
    /// so the rendered prompt is upstream's.
    pub fn load(text_encoder: &Path, config: &Flux3Config) -> Result<Self> {
        Ok(Self {
            inner: Flux2Tokenizer::load(text_encoder)?,
            pad_multiple: config.pad_multiple,
            max_tokens: config.max_tokens,
        })
    }

    /// Unpadded token count of the formatted prompt.
    pub fn count_tokens(&self, prompt: &str) -> Result<usize> {
        self.inner.count_tokens(prompt)
    }

    /// Token ids and mask, padded per [`padded_length`] with the cap
    /// `min(max_sequence_length, max_tokens)`.
    pub fn tokenize(
        &self,
        prompt: &str,
        max_sequence_length: Option<usize>,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let cap = max_sequence_length
            .unwrap_or(self.max_tokens)
            .min(self.max_tokens);
        if cap == 0 {
            bail!("max_sequence_length must be positive");
        }
        let length = padded_length(self.count_tokens(prompt)?, self.pad_multiple, cap);
        let tokens = self.inner.tokenize(prompt, length)?;
        Ok((tokens.input_ids, tokens.attention_mask))
    }
}

/// The truncated Qwen3-VL text backbone.
pub struct Flux3TextEncoder {
    encoder: Qwen3TextEncoder,
    layers: Vec<usize>,
    /// Depth of the full backbone: the final norm applies at this layer.
    total_layers: usize,
}

impl Flux3TextEncoder {
    /// Load layers `1..=max(text_layers)` of `text_encoder/` in bf16.
    pub fn load(text_encoder: &Path, config: &Flux3Config) -> Result<Self> {
        let total_layers = check_backbone(text_encoder, config)?;
        let last = config.last_text_layer();
        let encoder = Qwen3TextEncoder::load_first_layers(text_encoder, last, dtype::BFLOAT16)?;
        Ok(Self {
            encoder,
            layers: config.text_layers.clone(),
            total_layers,
        })
    }

    /// Upstream `get_prompt_embeds` for one prompt.
    pub fn prompt_features(
        &self,
        input_ids: &[i32],
        attention_mask: &[i32],
    ) -> Result<PromptFeatures> {
        let t = i32::try_from(input_ids.len())?;
        let ids = mlxcel_core::from_slice_i32(input_ids, &[1, t]);
        let mask = mlxcel_core::from_slice_i32(attention_mask, &[1, t]);
        let positions = mlxcel_core::from_slice_i32(&padding_positions(attention_mask), &[1, t]);
        let states = self
            .encoder
            .hidden_states_at(&ids, Some(&mask), &positions)?;
        let features: Vec<UniquePtr<MlxArray>> = self
            .layers
            .iter()
            .map(|&layer| {
                if layer == self.total_layers {
                    self.encoder.final_norm(&states[layer])
                } else {
                    mlxcel_core::copy(&states[layer])
                }
            })
            .collect();
        let embeds = mlxcel_core::astype(
            &mlxcel_core::concatenate_many(&features.iter().map(|a| &**a).collect::<Vec<_>>(), -1),
            dtype::BFLOAT16,
        );
        mlxcel_core::eval(&embeds);
        let text_ids = mlxcel_core::reshape(&prepare_text_ids(1, t), &[t, 4]);
        mlxcel_core::eval(&text_ids);
        Ok(PromptFeatures { embeds, text_ids })
    }
}

/// Check `text_encoder/config.json` against the transformer config: every
/// tapped layer exists, and the tapped hidden states concatenate to the
/// transformer's text input width. Returns the backbone depth.
///
/// The pipeline runs this when the package loads, so a mismatched text
/// encoder fails with a named error before any request rather than as a
/// shape error inside the first denoising step.
pub fn check_backbone(text_encoder: &Path, config: &Flux3Config) -> Result<usize> {
    let path = text_encoder.join("config.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|e| anyhow::anyhow!("cannot read {}: {e}", path.display()))?;
    let value: serde_json::Value =
        serde_json::from_str(&crate::models::sanitize_config_json(&text))
            .map_err(|e| anyhow::anyhow!("cannot parse {}: {e}", path.display()))?;
    check_backbone_config(&value, config).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))
}

/// [`check_backbone`] on a parsed `config.json`.
pub fn check_backbone_config(value: &serde_json::Value, config: &Flux3Config) -> Result<usize> {
    let inner = value
        .get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(value);
    let field = |key: &str| {
        inner
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| anyhow::anyhow!("text encoder config has no {key}"))
    };
    let total_layers = field("num_hidden_layers")?;
    let hidden = field("hidden_size")?;
    if config.last_text_layer() > total_layers {
        bail!(
            "FLUX.3 text feature layers {:?} are outside the {total_layers}-layer text backbone",
            config.text_layers
        );
    }
    let width = hidden * config.text_layers.len();
    if usize::try_from(config.in_channels.text).ok() != Some(width) {
        bail!(
            "FLUX.3 text features are {} layers x {hidden} = {width} wide, but \
             `dit.in_channels.text` is {}",
            config.text_layers.len(),
            config.in_channels.text
        );
    }
    Ok(total_layers)
}

#[cfg(test)]
#[path = "conditioner_tests.rs"]
mod tests;
