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

//! Qwen3 hidden-state conditioner for image-generation text encoders.
//!
//! FLUX.2, Z-Image, Ideogram 4 and Bonsai condition their transformers on
//! intermediate hidden states of a Qwen3 language model rather than on its
//! logits. This is a port of `Qwen3TextEncoder` in
//! <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/flux2/qwen/text_encoder.py>
//! (imported there by `z_image`, `ideogram4` and `bonsai`), built on
//! [`Qwen3Model`] instead of a second copy of the decoder.
//!
//! [`Qwen3TextEncoder::hidden_states`] returns `num_layers + 1` arrays: index 0
//! is the token embeddings and index `i >= 1` is the output of decoder layer `i`
//! (1-based) before the final norm, run under a causal plus key-padding
//! additive mask with positions `0..T` and standard RoPE. Attention runs in
//! the weights' dtype, where upstream (`qwen/attention.py`) runs SDPA in f32.
//! Measured on the real checkpoints, f32 attention moves the conditioning by
//! about 1e-3 while its distance to upstream's stays near 1.19e-2 (#2666), so
//! the attention dtype is not the parity gap.
//! [`Qwen3TextEncoder::stacked_prompt_embeds`] stacks chosen entries into the
//! `[B, T, n * H]` layout FLUX.2 uses.
//!
//! [`Qwen3TextEncoder::hidden_states_at`] is the same walk at caller-chosen
//! positions (FLUX.3 puts every padded token at position 1), and
//! [`Qwen3TextEncoder::load_first_layers`] builds only the layers a
//! conditioner taps.
//!
//! Used by: Flux2, ZImage, Ideogram4, Bonsai, Flux3.

use std::path::Path;

use anyhow::{Context, Result, bail};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde_json::Value;

use crate::models::qwen3::{ModelArgs, Qwen3Model};

/// Additive mask value for a blocked position.
///
/// Finite on purpose. Upstream uses `-inf`, which is identical for every row
/// that has at least one visible key (the softmax weight underflows to exactly
/// zero either way) but turns a row with none into NaN, and a NaN row at a
/// padded position then poisons the valid positions through the next layer's
/// `0 * NaN`. `-30000` is exact in f16, bf16 and f32 and still underflows
/// `exp`; an all-blocked row becomes a uniform average instead of NaN.
const MASK_FILL: f32 = -30000.0;

/// Which tensors of a checkpoint belong to the language model, and the key the
/// [`Qwen3Model`] loader expects for them.
///
/// Accepts the layouts the conditioner checkpoints ship: `model.layers.N...`,
/// `model.language_model.layers.N...` (transformers Qwen3-VL) and
/// `language_model.model.layers.N...` (mlx-vlm conversions). `lm_head.*` and
/// every non-text tensor (vision tower, projector, ...) are dropped.
fn text_key(key: &str) -> Option<String> {
    let mut rest = key;
    loop {
        if let Some(stripped) = rest.strip_prefix("model.") {
            rest = stripped;
        } else if let Some(stripped) = rest.strip_prefix("language_model.") {
            rest = stripped;
        } else {
            break;
        }
    }
    ["embed_tokens.", "layers.", "norm."]
        .iter()
        .any(|p| rest.starts_with(p))
        .then(|| format!("model.{rest}"))
}

/// Keep the text tensors of `weights`, renamed for [`Qwen3Model::from_weights`].
fn normalize_weights(weights: WeightMap) -> WeightMap {
    weights
        .into_iter()
        .filter_map(|(key, value)| text_key(&key).map(|k| (k, value)))
        .collect()
}

/// The Qwen3 language-model fields of a checkpoint `config.json`.
///
/// Top-level for a plain Qwen3 checkpoint, nested under `text_config` for a
/// Qwen3-VL one. Quantization metadata may sit on the outer object.
fn language_config(config: &Value) -> Result<Value> {
    let mut inner = match config.get("text_config") {
        Some(text) if text.is_object() => text.clone(),
        _ => config.clone(),
    };
    let object = inner
        .as_object_mut()
        .context("config.json must be a JSON object")?;
    object
        .entry("model_type")
        .or_insert_with(|| Value::String("qwen3".to_string()));
    for key in ["quantization", "quantization_config"] {
        if !object.contains_key(key)
            && let Some(outer) = config.get(key)
        {
            object.insert(key.to_string(), outer.clone());
        }
    }
    Ok(inner)
}

/// Qwen3 language model exposed as a multi-layer hidden-state extractor.
pub struct Qwen3TextEncoder {
    model: Qwen3Model,
    hidden_size: i32,
    head_dim: i32,
    rope_theta: f32,
}

/// The decoder layer a weight belongs to, for a key [`text_key`] keeps.
fn layer_of(key: &str) -> Option<usize> {
    let rest = text_key(key)?;
    let rest = rest.strip_prefix("model.layers.")?;
    rest.split('.').next()?.parse().ok()
}

impl Qwen3TextEncoder {
    /// Load a text-encoder directory (`config.json` plus safetensors).
    ///
    /// bf16 weights are converted per the load-time dtype policy
    /// (`bf16_to_f16_at_load`); MLX affine `quantization` is honored.
    pub fn load(dir: &Path) -> Result<Self> {
        let config_path = dir.join("config.json");
        let text = std::fs::read_to_string(&config_path)
            .with_context(|| format!("cannot read {}", config_path.display()))?;
        let config: Value = serde_json::from_str(&crate::models::sanitize_config_json(&text))
            .with_context(|| format!("cannot parse {}", config_path.display()))?;
        let mut weights = mlxcel_core::weights::load_weights_from_dir(dir)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("cannot load text encoder weights from {}", dir.display()))?;
        let quantized = config.get("quantization").is_some()
            || config
                .get("text_config")
                .and_then(|t| t.get("quantization"))
                .is_some();
        if crate::models::bf16_to_f16_at_load(quantized, Some(&config)) {
            let _ = crate::models::convert_bf16_weights(&mut weights);
        }
        Self::from_weights(&config, weights)
    }

    /// Build from an in-memory weight map, in any of the layouts [`text_key`]
    /// accepts. The caller owns the dtype: nothing is converted here, so a
    /// family that dequantizes first (Ideogram 4's FP8) hands over its result.
    pub fn from_weights(config: &Value, weights: WeightMap) -> Result<Self> {
        let language = language_config(config)?;
        let mut args: ModelArgs = serde_json::from_value(language)
            .context("config.json is not a Qwen3 language-model config")?;
        // Standard RoPE: positions are 0..T on every axis, so M-RoPE sections add
        // nothing for text, and the tables must not depend on `rope_scaling`.
        args.rope_scaling = None;
        // The hidden-state path never reads a head; do not require one.
        args.tie_word_embeddings = true;
        let weights = normalize_weights(weights);
        let hidden_size = args.hidden_size as i32;
        let head_dim = args.head_dim as i32;
        let rope_theta = args.rope_theta;
        // Upstream mlx-vlm `models/flux2/qwen/attention.py:148-162` (git
        // 73d366ec) casts q, k and v to f32 for SDPA and the output back to
        // the query dtype; this encoder keeps the activation dtype. Measured
        // on GB10 against the CUDA oracle (#2666), f32 attention moves the
        // FLUX.2 prompt embeddings by about 1e-3 while their distance to
        // upstream's stays near 1.19e-2 (likewise for the Z-Image and
        // Ideogram 4 features), and the end-to-end runs then move by
        // bf16-noise amounts that take Bonsai and Ideogram 4 past their
        // parity gates. The residual is likely bf16 GEMM reduction order
        // between the two MLX builds (not measured).
        let model = Qwen3Model::from_weights(&weights, &args)
            .map_err(anyhow::Error::msg)
            .context("cannot build the Qwen3 text encoder")?;
        Ok(Self {
            model,
            hidden_size,
            head_dim,
            rope_theta,
        })
    }

    /// Load only decoder layers `1..=num_layers` of a text-encoder directory,
    /// with every floating tensor cast to `compute_dtype`.
    ///
    /// A conditioner that taps hidden states up to layer `n` never needs the
    /// layers after it; their tensors (and every non-text tensor) are not
    /// read. The final norm is kept, so [`Self::final_norm`] still works when
    /// `num_layers` is the full depth.
    ///
    /// Used by: Flux3 (`imagegen::flux3::conditioner`).
    pub fn load_first_layers(dir: &Path, num_layers: usize, compute_dtype: i32) -> Result<Self> {
        let config_path = dir.join("config.json");
        let text = std::fs::read_to_string(&config_path)
            .with_context(|| format!("cannot read {}", config_path.display()))?;
        let mut config: Value =
            serde_json::from_str(&crate::models::sanitize_config_json(&text))
                .with_context(|| format!("cannot parse {}", config_path.display()))?;
        let nested = config.get("text_config").is_some_and(Value::is_object);
        let target = if nested {
            config.get_mut("text_config").expect("checked above")
        } else {
            &mut config
        };
        let total = target
            .get("num_hidden_layers")
            .and_then(Value::as_u64)
            .context("text encoder config.json has no num_hidden_layers")?;
        if num_layers == 0 || num_layers as u64 > total {
            bail!("text feature layer {num_layers} is outside the {total}-layer text backbone");
        }
        target["num_hidden_layers"] = Value::from(num_layers as u64);
        let weights = mlxcel_core::weights::load_weights_from_dir_filtered(dir, |key| {
            text_key(key).is_some() && layer_of(key).is_none_or(|layer| layer < num_layers)
        })
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("cannot load text encoder weights from {}", dir.display()))?;
        let weights = weights
            .into_iter()
            .map(|(k, v)| {
                let floating = matches!(
                    mlxcel_core::array_dtype(&v),
                    dtype::FLOAT16 | dtype::FLOAT32 | dtype::BFLOAT16
                );
                let v = if floating && mlxcel_core::array_dtype(&v) != compute_dtype {
                    mlxcel_core::astype(&v, compute_dtype)
                } else {
                    v
                };
                (k, v)
            })
            .collect();
        Self::from_weights(&config, weights)
    }

    /// The model's final RMS norm.
    ///
    /// Used by: Flux3 (applied only when the last layer is tapped).
    #[must_use]
    pub fn final_norm(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        self.model.norm.forward(h)
    }

    /// Number of decoder layers.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.model.layers.len()
    }

    /// Width `H` of one hidden state.
    #[must_use]
    pub fn hidden_size(&self) -> i32 {
        self.hidden_size
    }

    /// Additive `[B, 1, T, T]` mask: causal, plus `FILL` on keys whose
    /// `attention_mask` entry is not 1.
    fn attention_bias(
        attention_mask: Option<&MlxArray>,
        batch: i32,
        len: i32,
    ) -> UniquePtr<MlxArray> {
        let positions = mlxcel_core::arange_i32(0, len, 1);
        let query = mlxcel_core::reshape(&positions, &[len, 1]);
        let key = mlxcel_core::reshape(&positions, &[1, len]);
        let allowed = mlxcel_core::less_equal(&key, &query);
        let causal = mlxcel_core::where_cond(
            &allowed,
            &mlxcel_core::zeros(&[len, len], dtype::FLOAT32),
            &mlxcel_core::full_f32(&[len, len], MASK_FILL, dtype::FLOAT32),
        );
        let causal = mlxcel_core::reshape(&causal, &[1, 1, len, len]);
        let Some(mask) = attention_mask else {
            return mlxcel_core::broadcast_to(&causal, &[batch, 1, len, len]);
        };
        let visible = mlxcel_core::equal(
            &mlxcel_core::astype(mask, dtype::INT32),
            &mlxcel_core::full_f32(&[1], 1.0, dtype::INT32),
        );
        let padding = mlxcel_core::where_cond(
            &visible,
            &mlxcel_core::zeros(&[batch, len], dtype::FLOAT32),
            &mlxcel_core::full_f32(&[batch, len], MASK_FILL, dtype::FLOAT32),
        );
        let padding = mlxcel_core::reshape(&padding, &[batch, 1, 1, len]);
        mlxcel_core::add(&causal, &padding)
    }

    /// Embeddings and every decoder layer's output (before the final norm).
    ///
    /// `input_ids` is `[B, T]`. `attention_mask` is `[B, T]` with 1 for real
    /// tokens (anything else is padding); `None` means all real.
    pub fn hidden_states(
        &self,
        input_ids: &MlxArray,
        attention_mask: Option<&MlxArray>,
    ) -> Result<Vec<UniquePtr<MlxArray>>> {
        let shape = mlxcel_core::array_shape(input_ids);
        if shape.len() != 2 {
            bail!("input_ids must be [B, T], got {shape:?}");
        }
        if let Some(mask) = attention_mask {
            let mask_shape = mlxcel_core::array_shape(mask);
            if mask_shape != shape {
                bail!("attention_mask {mask_shape:?} must match input_ids {shape:?}");
            }
        }
        let bias = Self::attention_bias(attention_mask, shape[0], shape[1]);
        Ok(self.model.forward_all_hidden(input_ids, Some(&bias)))
    }

    /// [`Self::hidden_states`] at explicit `position_ids` (`[B, T]` int32)
    /// instead of `0..T`.
    ///
    /// The rotation follows mlx-vlm's Qwen3-VL language model with the same
    /// position on all three M-RoPE axes (text only, where the sections
    /// collapse to ordinary RoPE): angles `position * inv_freq` in f32 with
    /// `inv_freq = 1 / theta^(2i / head_dim)`, `cos` and `sin` of the doubled
    /// table cast to the activation dtype, then `q * cos + rotate_half(q) * sin`.
    ///
    /// Used by: Flux3 (padded tokens at position 1).
    pub fn hidden_states_at(
        &self,
        input_ids: &MlxArray,
        attention_mask: Option<&MlxArray>,
        position_ids: &MlxArray,
    ) -> Result<Vec<UniquePtr<MlxArray>>> {
        let shape = mlxcel_core::array_shape(input_ids);
        if shape.len() != 2 {
            bail!("input_ids must be [B, T], got {shape:?}");
        }
        for (name, other) in [
            ("attention_mask", attention_mask),
            ("position_ids", Some(position_ids)),
        ] {
            if let Some(other) = other {
                let other_shape = mlxcel_core::array_shape(other);
                if other_shape != shape {
                    bail!("{name} {other_shape:?} must match input_ids {shape:?}");
                }
            }
        }
        let (b, t) = (shape[0], shape[1]);
        let bias = Self::attention_bias(attention_mask, b, t);
        let mut h = self.model.embed_tokens.forward(input_ids);
        let (cos, sin) = self.rope_tables(position_ids, mlxcel_core::array_dtype(&h));
        let mut states = Vec::with_capacity(self.model.layers.len() + 1);
        states.push(mlxcel_core::copy(&h));
        for layer in &self.model.layers {
            h = layer.forward_at_positions(&h, &cos, &sin, Some(&bias));
            states.push(mlxcel_core::copy(&h));
        }
        Ok(states)
    }

    /// `[B, 1, T, head_dim]` rotate-half `cos` and `sin` tables in `out_dtype`.
    fn rope_tables(
        &self,
        position_ids: &MlxArray,
        out_dtype: i32,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let half = self.head_dim / 2;
        let shape = mlxcel_core::array_shape(position_ids);
        let (b, t) = (shape[0], shape[1]);
        let exponent = mlxcel_core::divide(
            &mlxcel_core::astype(
                &mlxcel_core::arange_i32(0, self.head_dim, 2),
                dtype::FLOAT32,
            ),
            &mlxcel_core::full_f32(&[1], self.head_dim as f32, dtype::FLOAT32),
        );
        let inv_freq = mlxcel_core::divide(
            &mlxcel_core::full_f32(&[1], 1.0, dtype::FLOAT32),
            &mlxcel_core::power(
                &mlxcel_core::full_f32(&[1], self.rope_theta, dtype::FLOAT32),
                &exponent,
            ),
        );
        let positions = mlxcel_core::astype(position_ids, dtype::FLOAT32);
        let freqs = mlxcel_core::multiply(
            &mlxcel_core::reshape(&positions, &[b, t, 1]),
            &mlxcel_core::reshape(&inv_freq, &[1, 1, half]),
        );
        let emb = mlxcel_core::concatenate(&freqs, &freqs, -1);
        let table = |a: UniquePtr<MlxArray>| {
            mlxcel_core::reshape(
                &mlxcel_core::astype(&a, out_dtype),
                &[b, 1, t, self.head_dim],
            )
        };
        (table(mlxcel_core::cos(&emb)), table(mlxcel_core::sin(&emb)))
    }

    /// Stack the hidden states at `layers` into `[B, T, layers.len() * H]`.
    ///
    /// Entries are indexed as in [`Self::hidden_states`] (0 = embeddings), and
    /// concatenated in the order given: the FLUX.2 layout, `stack(axis=1)`
    /// followed by a `[B, n, T, H] -> [B, T, n * H]` reshape.
    pub fn stacked_prompt_embeds(
        &self,
        input_ids: &MlxArray,
        attention_mask: Option<&MlxArray>,
        layers: &[usize],
    ) -> Result<UniquePtr<MlxArray>> {
        if layers.is_empty() {
            bail!("at least one hidden-state layer is required");
        }
        let states = self.hidden_states(input_ids, attention_mask)?;
        if let Some(bad) = layers.iter().find(|&&l| l >= states.len()) {
            bail!(
                "hidden-state layer {bad} is out of range for a {}-layer model (valid: 0..={})",
                self.num_layers(),
                self.num_layers()
            );
        }
        let chosen: Vec<UniquePtr<MlxArray>> = layers
            .iter()
            .map(|&l| mlxcel_core::expand_dims(&states[l], 1))
            .collect();
        let stacked =
            mlxcel_core::concatenate_many(&chosen.iter().map(|a| &**a).collect::<Vec<_>>(), 1);
        let shape = mlxcel_core::array_shape(&stacked);
        let (b, n, t, h) = (shape[0], shape[1], shape[2], shape[3]);
        let swapped = mlxcel_core::transpose_axes(&stacked, &[0, 2, 1, 3]);
        Ok(mlxcel_core::reshape(&swapped, &[b, t, n * h]))
    }
}

#[cfg(test)]
#[path = "qwen3_text_encoder_tests.rs"]
mod tests;
