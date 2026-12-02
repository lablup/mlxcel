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

//! Mistral Multimodal Embed's text and image dual encoder.
//!
//! Portions of this file are derived from Mistral AI's Apache-2.0 reference
//! and mlx-vlm
//! (https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/mistral_contrastive/mistral_contrastive.py,
//! commit c745aa70), licensed under the MIT License. See the top-level NOTICE
//! file for the attribution carried forward.

use anyhow::{Context, Result, ensure};
use mlxcel_core as mx;
use mx::layers::{Linear, UnifiedEmbedding, UnifiedLinear, attention};
use mx::weights::WeightMap;
use mx::{MlxArray, UniquePtr};
use serde::Deserialize;
use serde_json::Value;

use crate::embeddings::model::{EmbeddingBatch, EmbeddingModel, EmbeddingOutput, ImageInput};
use crate::embeddings::pooling::PoolingMode;
use crate::models::embedding_gemma2::quant_params_for_prefix;
use crate::vision::dense::preprocess::conv_weight_to_channels_last;

type Array = UniquePtr<MlxArray>;

#[derive(Deserialize)]
#[serde(default)]
struct Config {
    model_type: String,
    eos_token_id: i32,
    projection_dim: i32,
    text_vocab_size: i32,
    text_dim: i32,
    text_head_dim: i32,
    text_intermediate_size: i32,
    text_num_attention_heads: i32,
    text_num_hidden_layers: usize,
    text_norm_eps: f32,
    text_rope_theta: f32,
    vision_dim: i32,
    vision_head_dim: i32,
    vision_intermediate_size: i32,
    vision_num_attention_heads: i32,
    vision_num_hidden_layers: usize,
    vision_norm_eps: f32,
    vision_rope_theta: f32,
    num_channels: i32,
    patch_size: i32,
    spatial_merge_size: i32,
    ln_pre: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_type: "mistral_contrastive".into(),
            eos_token_id: 2,
            projection_dim: 1024,
            text_vocab_size: 131072,
            text_dim: 1792,
            text_head_dim: 128,
            text_intermediate_size: 4864,
            text_num_attention_heads: 14,
            text_num_hidden_layers: 14,
            text_norm_eps: 1e-5,
            text_rope_theta: 1e6,
            vision_dim: 1024,
            vision_head_dim: 128,
            vision_intermediate_size: 4096,
            vision_num_attention_heads: 8,
            vision_num_hidden_layers: 24,
            vision_norm_eps: 1e-5,
            vision_rope_theta: 1e4,
            num_channels: 3,
            patch_size: 14,
            spatial_merge_size: 2,
            ln_pre: true,
        }
    }
}

// The reference rounds the normalized activations *before* scaling.
struct Norm {
    weight: Array,
    eps: f32,
}

impl Norm {
    fn load(weights: &WeightMap, prefix: &str, eps: f32) -> Result<Self> {
        let key = format!("{prefix}.weight");
        Ok(Self {
            weight: mx::weights::clone_weight(weights, &key)
                .with_context(|| format!("missing {key}"))?,
            eps,
        })
    }

    fn forward(&self, x: &MlxArray) -> Array {
        mx::multiply(&mx::fast_rms_norm_no_weight(x, self.eps), &self.weight)
    }
}

enum Rotary {
    Text { theta: f32 },
    Spatial { cos: Array, sin: Array },
}

impl Rotary {
    fn spatial(height: i32, width: i32, head_dim: i32, theta: f32) -> Self {
        let mut angles = Vec::new();
        for row in 0..height {
            for col in 0..width {
                // The first half of the pairs uses even frequencies on rows;
                // the second uses odd frequencies on columns.
                for (parity, position) in [(0, row), (1, col)] {
                    for pair in (parity..head_dim / 2).step_by(2) {
                        angles.push(
                            position as f32 * theta.powf(-((2 * pair) as f32) / head_dim as f32),
                        );
                    }
                }
            }
        }
        let angles = mx::from_slice_f32(&angles, &[1, 1, height * width, head_dim / 2]);
        Self::Spatial {
            cos: mx::cos(&angles),
            sin: mx::sin(&angles),
        }
    }

    fn apply(&self, x: &MlxArray) -> Array {
        let shape = mx::array_shape(x);
        let dim = shape[3];
        match self {
            Self::Text { theta } => mx::fast_rope(x, dim, true, *theta, 1., 0),
            Self::Spatial { cos, sin } => {
                let dtype = mx::array_dtype(x);
                let pairs = mx::reshape(
                    &mx::astype(x, mx::dtype::FLOAT32),
                    &[shape[0], shape[1], shape[2], dim / 2, 2],
                );
                let even = mx::take(&pairs, &mx::from_slice_i32(&[0], &[]), -1);
                let odd = mx::take(&pairs, &mx::from_slice_i32(&[1], &[]), -1);
                let real = mx::subtract(&mx::multiply(&even, cos), &mx::multiply(&odd, sin));
                let imag = mx::add(&mx::multiply(&odd, cos), &mx::multiply(&even, sin));
                mx::astype(
                    &mx::reshape(&mx::utils::stack_arrays(&[real, imag], -1), &shape),
                    dtype,
                )
            }
        }
    }
}

struct Block {
    input_norm: Norm,
    post_norm: Norm,
    q: UnifiedLinear,
    k: UnifiedLinear,
    v: UnifiedLinear,
    o: UnifiedLinear,
    gate: UnifiedLinear,
    up: UnifiedLinear,
    down: UnifiedLinear,
    heads: i32,
    head_dim: i32,
}

impl Block {
    fn load(
        weights: &WeightMap,
        config: &Value,
        prefix: &str,
        eps: f32,
        heads: i32,
        head_dim: i32,
    ) -> Result<Self> {
        let linear = |suffix: &str| -> Result<UnifiedLinear> {
            let name = format!("{prefix}.{suffix}");
            if prefix.starts_with("vision_model.") {
                return Ok(UnifiedLinear::Regular(
                    Linear::from_weights(weights, &name).map_err(anyhow::Error::msg)?,
                ));
            }
            let (group, bits) = quant_params_for_prefix(config, &name);
            UnifiedLinear::from_weights(weights, &name, group, bits).map_err(anyhow::Error::msg)
        };
        Ok(Self {
            input_norm: Norm::load(weights, &format!("{prefix}.input_layernorm"), eps)?,
            post_norm: Norm::load(weights, &format!("{prefix}.post_attention_layernorm"), eps)?,
            q: linear("self_attn.q_proj")?,
            k: linear("self_attn.k_proj")?,
            v: linear("self_attn.v_proj")?,
            o: linear("self_attn.o_proj")?,
            gate: linear("mlp.gate_proj")?,
            up: linear("mlp.up_proj")?,
            down: linear("mlp.down_proj")?,
            heads,
            head_dim,
        })
    }

    fn forward(&self, x: &MlxArray, rotary: &Rotary, mask: Option<&MlxArray>) -> Array {
        let shape = mx::array_shape(x);
        let h = self.input_norm.forward(x);
        let project = |linear: &UnifiedLinear| {
            mx::transpose_axes(
                &mx::reshape(
                    &linear.forward(&h),
                    &[shape[0], shape[1], self.heads, self.head_dim],
                ),
                &[0, 2, 1, 3],
            )
        };
        let attn = attention(
            &rotary.apply(&project(&self.q)),
            &rotary.apply(&project(&self.k)),
            &project(&self.v),
            1. / (self.head_dim as f32).sqrt(),
            mask,
            0.,
            0,
        );
        let attn = mx::reshape(
            &mx::transpose_axes(&attn, &[0, 2, 1, 3]),
            &[shape[0], shape[1], -1],
        );
        let x = mx::add(x, &self.o.forward(&attn));
        let h = self.post_norm.forward(&x);
        let mlp = mx::compiled_swiglu_activation(&self.gate.forward(&h), &self.up.forward(&h));
        mx::add(&x, &self.down.forward(&mlp))
    }
}

pub struct MistralContrastiveModel {
    config: Config,
    tokens: UnifiedEmbedding,
    text_layers: Vec<Block>,
    text_norm: Norm,
    text_projection: Linear,
    patch_weight: Array,
    ln_pre: Option<Norm>,
    vision_layers: Vec<Block>,
    pre_merger: Norm,
    merger: Linear,
    pre_projection: Norm,
    visual_projection: Linear,
    _logit_scale: Array,
}

impl MistralContrastiveModel {
    /// Load the text and image towers from the shared sanitized checkpoint.
    pub fn load(config: &Value, weights: &WeightMap) -> Result<Self> {
        let c: Config = serde_json::from_value(config.clone())?;
        ensure!(
            (0..c.text_vocab_size).contains(&c.eos_token_id),
            "eos_token_id must be in the text vocabulary"
        );
        ensure!(
            c.model_type == "mistral_contrastive",
            "expected mistral_contrastive config"
        );
        ensure!(
            c.text_head_dim > 0
                && c.text_head_dim % 2 == 0
                && c.vision_head_dim > 0
                && c.vision_head_dim % 2 == 0,
            "RoPE requires even head dimensions"
        );
        ensure!(
            c.text_num_attention_heads > 0
                && c.vision_num_attention_heads > 0
                && c.projection_dim > 0
                && c.text_dim > 0
                && c.vision_dim > 0
                && c.text_intermediate_size > 0
                && c.vision_intermediate_size > 0
                && c.text_vocab_size > 0,
            "invalid tower dimensions"
        );
        ensure!(
            c.num_channels == 3
                && c.patch_size > 0
                && c.spatial_merge_size > 0
                && c.patch_size.checked_mul(c.spatial_merge_size).is_some(),
            "invalid RGB patch configuration"
        );
        let blocks = |name: &str, count: usize, eps: f32, heads: i32, head_dim: i32| {
            (0..count)
                .map(|i| {
                    Block::load(
                        weights,
                        config,
                        &format!("{name}.layers.{i}"),
                        eps,
                        heads,
                        head_dim,
                    )
                })
                .collect::<Result<Vec<_>>>()
        };
        let linear = |name: &str| Linear::from_weights(weights, name).map_err(anyhow::Error::msg);
        let vision_norm =
            |name: &str| Norm::load(weights, &format!("vision_model.{name}"), c.vision_norm_eps);
        let name = "text_model.embed_tokens";
        let (group, bits) = quant_params_for_prefix(config, name);
        let patch_weight = conv_weight_to_channels_last(
            weights
                .get("vision_model.patch_conv.weight")
                .context("missing vision_model.patch_conv.weight")?,
            c.num_channels,
        )?;
        ensure!(
            mx::array_shape(&patch_weight)
                == [c.vision_dim, c.patch_size, c.patch_size, c.num_channels],
            "patch conv shape does not match configuration"
        );
        Ok(Self {
            tokens: UnifiedEmbedding::from_weights(weights, name, group, bits)
                .map_err(anyhow::Error::msg)?,
            text_layers: blocks(
                "text_model",
                c.text_num_hidden_layers,
                c.text_norm_eps,
                c.text_num_attention_heads,
                c.text_head_dim,
            )?,
            text_norm: Norm::load(weights, "text_model.norm", c.text_norm_eps)?,
            text_projection: linear("text_model.text_projection")?,
            patch_weight,
            ln_pre: c.ln_pre.then(|| vision_norm("ln_pre")).transpose()?,
            vision_layers: blocks(
                "vision_model",
                c.vision_num_hidden_layers,
                c.vision_norm_eps,
                c.vision_num_attention_heads,
                c.vision_head_dim,
            )?,
            pre_merger: vision_norm("pre_mm_projector_norm")?,
            merger: linear("vision_model.patch_merger.merging_layer")?,
            pre_projection: vision_norm("contrastive_pre_norm")?,
            visual_projection: linear("vision_model.visual_projection")?,
            _logit_scale: mx::astype(
                weights.get("logit_scale").context("missing logit_scale")?,
                mx::dtype::FLOAT32,
            ),
            config: c,
        })
    }

    fn text(&self, batch: &EmbeddingBatch) -> Result<Array> {
        let eos = mx::from_slice_i32(&[self.config.eos_token_id], &[1]);
        let matches = mx::logical_and(&mx::equal(batch.input_ids, &eos), batch.attention_mask);
        let present = mx::array_to_raw_bytes(&mx::any_axis(&matches, 1, false));
        if let Some(index) = present.iter().position(|&v| v == 0) {
            anyhow::bail!(
                "text item {index} has no eos_token_id={}",
                self.config.eos_token_id
            );
        }
        let mut x = self.tokens.forward(batch.input_ids);
        let mask = mx::utils::create_causal_padding_mask(batch.attention_mask, 0);
        let rotary = Rotary::Text {
            theta: self.config.text_rope_theta,
        };
        for layer in &self.text_layers {
            x = layer.forward(&x, &rotary, Some(&mask));
        }
        let index = mx::expand_dims(
            &mx::argmax(&mx::astype(&matches, mx::dtype::INT32), 1, true),
            -1,
        );
        let pooled = mx::squeeze_axis(
            &mx::take_along_axis(&self.text_norm.forward(&x), &index, 1),
            1,
        );
        Ok(self.text_projection.forward(&pooled))
    }

    fn image(&self, image: &image::DynamicImage) -> Result<(EmbeddingOutput, usize)> {
        let c = &self.config;
        let pixels = crate::vision::dense::preprocess::preprocess_mistral_contrastive(image)?;
        let size = mx::array_shape(&pixels);
        let unit = c.patch_size * c.spatial_merge_size;
        ensure!(
            size[1] % unit == 0 && size[2] % unit == 0,
            "image shape {size:?} must be aligned to patch/merge unit {unit}"
        );
        let pixels = mx::astype(&pixels, mx::array_dtype(&self.patch_weight));
        let patches = mx::conv2d(
            &pixels,
            &self.patch_weight,
            c.patch_size,
            c.patch_size,
            0,
            0,
            1,
            1,
            1,
        );
        let shape = mx::array_shape(&patches);
        let (height, width, dim) = (shape[1], shape[2], shape[3]);
        let mut x = mx::reshape(&patches, &[1, height * width, dim]);
        if let Some(norm) = &self.ln_pre {
            x = norm.forward(&x);
        }
        let rotary = Rotary::spatial(height, width, c.vision_head_dim, c.vision_rope_theta);
        for layer in &self.vision_layers {
            x = layer.forward(&x, &rotary, None);
        }
        let s = c.spatial_merge_size;
        let tiles = mx::reshape(
            &self.pre_merger.forward(&x),
            &[1, height / s, s, width / s, s, dim],
        );
        let unfolded = mx::reshape(
            &mx::transpose_axes(&tiles, &[0, 1, 3, 5, 2, 4]),
            &[1, -1, dim * s * s],
        );
        let x = self.pre_projection.forward(&self.merger.forward(&unfolded));
        // Each merged patch contributes one visual token to the pooled image.
        let visual_tokens = mx::array_shape(&x)[1] as usize;
        let embeddings = self.visual_projection.forward(&mx::max_axis(&x, 1, false));
        Ok((
            EmbeddingOutput {
                embeddings,
                last_hidden_state: None,
            },
            visual_tokens,
        ))
    }
}

impl EmbeddingModel for MistralContrastiveModel {
    fn embed(&self, batch: &EmbeddingBatch) -> Result<EmbeddingOutput> {
        let features = match batch.images.unwrap_or_default() {
            [] => self.text(batch)?,
            [image] => return Ok(self.image(&image.image)?.0),
            _ => anyhow::bail!("Mistral Multimodal Embed accepts one image per forward"),
        };
        Ok(EmbeddingOutput {
            embeddings: features,
            last_hidden_state: None,
        })
    }

    fn embed_image_only(&self, image: &ImageInput) -> Result<Option<(EmbeddingOutput, usize)>> {
        self.image(&image.image).map(Some)
    }

    fn default_pooling(&self) -> PoolingMode {
        PoolingMode::LastToken
    }
    fn required_eos_token(&self) -> Option<u32> {
        Some(self.config.eos_token_id as u32)
    }

    fn embedding_dim(&self) -> usize {
        self.config.projection_dim as usize
    }
    fn supports_images(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mistral_contrastive_config_defaults() {
        let c: Config = serde_json::from_str("{}").unwrap();
        assert_eq!(
            (
                c.text_dim,
                c.text_num_hidden_layers,
                c.text_num_attention_heads
            ),
            (1792, 14, 14)
        );
        assert_eq!(
            (
                c.vision_dim,
                c.vision_num_hidden_layers,
                c.vision_num_attention_heads
            ),
            (1024, 24, 8)
        );
        assert_eq!(
            (c.text_head_dim, c.vision_head_dim, c.projection_dim),
            (128, 128, 1024)
        );
        assert_eq!(
            (c.text_intermediate_size, c.vision_intermediate_size),
            (4864, 4096)
        );
        assert_eq!((c.text_rope_theta, c.vision_rope_theta), (1e6, 1e4));
        assert_eq!((c.text_norm_eps, c.vision_norm_eps), (1e-5, 1e-5));
        assert_eq!(
            (c.eos_token_id, c.patch_size, c.spatial_merge_size),
            (2, 14, 2)
        );
        assert!(c.ln_pre);
    }
}
