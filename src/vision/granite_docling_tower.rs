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

//! Granite Docling fixed-tile vision encoder and coarse connector.
//! Derived from mlx-vlm (MIT), mlx_vlm/models/granite_docling/{config,vision}.py.

use super::encoders::siglip::{EncoderBlockShape, EncoderLayer, VisionMlpActivation};
use super::feature_cache::DeepStackFeatures;
use super::weights::{load_dense_param, resolve_param_quantization};
use mlxcel_core as mx;
use mx::layers::{LayerNorm, UnifiedLinear};
use mx::utils::GeluActivation;
use mx::weights::WeightMap;
use mx::{MlxArray, UniquePtr};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct GraniteDoclingVisionConfig {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_channels: i32,
    pub image_size: i32,
    pub patch_size: i32,
    pub layer_norm_eps: f32,
    pub out_hidden_size: i32,
    pub scale_factor: i32,
    pub deepstack_visual_indexes: Vec<usize>,
    pub use_fine_route: bool,
}

impl Default for GraniteDoclingVisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: 768,
            intermediate_size: 3072,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            num_channels: 3,
            image_size: 512,
            patch_size: 16,
            layer_norm_eps: 1e-6,
            out_hidden_size: 1024,
            scale_factor: 4,
            deepstack_visual_indexes: vec![3, 7, 10],
            use_fine_route: true,
        }
    }
}

impl GraniteDoclingVisionConfig {
    pub fn validate(&self) -> Result<(), String> {
        let h = self.hidden_size;
        let s = self.scale_factor;
        if h <= 0
            || self.num_attention_heads == 0
            || !(h as usize).is_multiple_of(self.num_attention_heads)
            || self.intermediate_size <= 0
            || self.num_hidden_layers == 0
            || self.num_channels <= 0
            || !self.layer_norm_eps.is_finite()
            || self.layer_norm_eps <= 0.0
        {
            return Err("invalid Granite Docling vision encoder dimensions or epsilon".into());
        }
        if self.image_size <= 0
            || self.patch_size <= 0
            || self.image_size % self.patch_size != 0
            || s <= 0
            || (self.image_size / self.patch_size) % s != 0
        {
            return Err(
                "patch_size must divide image_size and scale_factor must divide the patch grid"
                    .into(),
            );
        }
        let side = self.image_size / self.patch_size;
        if self.out_hidden_size <= 0
            || self.out_hidden_size % 4 != 0
            || side.checked_mul(side).is_none()
            || h.checked_mul(s).and_then(|v| v.checked_mul(s)).is_none()
        {
            return Err(
                "invalid connector dimensions (out_hidden_size must be divisible by four)".into(),
            );
        }
        if self
            .deepstack_visual_indexes
            .iter()
            .any(|&i| i >= self.num_hidden_layers)
            || self
                .deepstack_visual_indexes
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                != self.deepstack_visual_indexes.len()
        {
            return Err("deepstack_visual_indexes must name distinct encoder layers".into());
        }
        Ok(())
    }
}

struct Merger {
    norm: LayerNorm,
    fc1: UnifiedLinear,
    fc2: UnifiedLinear,
}

pub struct GraniteDoclingTower {
    config: GraniteDoclingVisionConfig,
    patch: UniquePtr<MlxArray>,
    patch_bias: UniquePtr<MlxArray>,
    learned_position: UniquePtr<MlxArray>,
    layers: Vec<EncoderLayer>,
    post_norm: LayerNorm,
    input_norm: LayerNorm,
    projection: UnifiedLinear,
    position: UniquePtr<MlxArray>,
    mid_norm: LayerNorm,
    fc2: UnifiedLinear,
    out_norm: LayerNorm,
    mergers: Vec<Merger>,
}

fn sincos(dim: i32, side: i32) -> UniquePtr<MlxArray> {
    let quarter = dim / 4;
    let omega: Vec<_> = (0..quarter)
        .map(|i| 10000_f64.powf(-f64::from(i) / f64::from(quarter)))
        .collect();
    let mut table = Vec::new();
    for y in 0..side {
        for x in 0..side {
            for pos in [x, y] {
                table.extend(omega.iter().map(|&w| (f64::from(pos) * w).sin() as f32));
                table.extend(omega.iter().map(|&w| (f64::from(pos) * w).cos() as f32));
            }
        }
    }
    mx::from_slice_f32(&table, &[side * side, dim])
}

fn pixel_shuffle(x: &MlxArray, side: i32, scale: i32) -> UniquePtr<MlxArray> {
    let shape = mx::array_shape(x);
    let (batch, dim, grid) = (shape[0], shape[2], side / scale);
    let x = mx::reshape(x, &[batch, side, grid, dim * scale]);
    let x = mx::transpose_axes(&x, &[0, 2, 1, 3]);
    let x = mx::reshape(&x, &[batch, grid, grid, dim * scale * scale]);
    let x = mx::transpose_axes(&x, &[0, 2, 1, 3]);
    mx::reshape(&x, &[batch, grid * grid, dim * scale * scale])
}

impl GraniteDoclingTower {
    /// Accepts sanitized vision_model.* keys. Both HF and MLX conv layouts are accepted.
    pub fn from_weights(
        weights: &WeightMap,
        config: &GraniteDoclingVisionConfig,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        config.validate()?;
        let quant = Some((group_size, bits));
        let h = config.hidden_size;
        let out = config.out_hidden_size;
        let p = config.patch_size;
        let c = config.num_channels;
        let side = config.image_size / p;
        let scale = config.scale_factor;
        let merged = h * scale * scale;
        let patch_key = "vision_model.embeddings.patch_embedding.weight";
        let patch = match load_dense_param(weights, patch_key, &[h, p, p, c], quant) {
            Ok(patch) => patch,
            Err(err) => {
                let pt =
                    load_dense_param(weights, patch_key, &[h, c, p, p], quant).map_err(|_| err)?;
                mx::transpose_axes(&pt, &[0, 2, 3, 1])
            }
        };
        let dense = |name: &str, shape: &[i32]| {
            load_dense_param(weights, &format!("vision_model.{name}"), shape, quant)
        };
        let norm = |name: &str, width, eps| -> Result<_, String> {
            Ok(LayerNorm::new(
                dense(&format!("{name}.weight"), &[width])?,
                Some(dense(&format!("{name}.bias"), &[width])?),
                eps,
            ))
        };
        let validate_linear = |name: &str, input, output, bias| -> Result<_, String> {
            let key = format!("vision_model.{name}.weight");
            let layout = resolve_param_quantization(weights, &key, &[output, input], quant)?;
            if bias {
                let key = format!("vision_model.{name}.bias");
                if resolve_param_quantization(weights, &key, &[output], quant)?.is_some() {
                    return Err(format!("unsupported packed linear bias {key}"));
                }
            }
            Ok(layout.unwrap_or((group_size, bits)))
        };
        let linear = |name: &str, input, output, bias| {
            let (g, b) = validate_linear(name, input, output, bias)?;
            UnifiedLinear::from_weights(weights, &format!("vision_model.{name}"), g, b)
        };
        let mut layers = Vec::new();
        for idx in 0..config.num_hidden_layers {
            let base = format!("encoder.layers.{idx}");
            // EncoderLayer loads norms and biases directly; those vectors are dense in MLX checkpoints.
            for ln in ["layer_norm1", "layer_norm2"] {
                for suffix in ["weight", "bias"] {
                    let key = format!("vision_model.{base}.{ln}.{suffix}");
                    if resolve_param_quantization(weights, &key, &[h], quant)?.is_some() {
                        return Err(format!("unsupported packed encoder layer norm {key}"));
                    }
                }
            }
            layers.push(EncoderLayer::from_weights_with_projections(
                weights,
                &format!("vision_model.{base}"),
                EncoderBlockShape {
                    hidden_size: h as usize,
                    num_attention_heads: config.num_attention_heads,
                    layer_norm_eps: config.layer_norm_eps,
                },
                VisionMlpActivation::PytorchTanhCompiled,
                |name| {
                    let (input, output) = match name {
                        "mlp.fc1" => (h, config.intermediate_size),
                        "mlp.fc2" => (config.intermediate_size, h),
                        _ => (h, h),
                    };
                    linear(&format!("{base}.{name}"), input, output, true)
                },
            )?);
        }
        let mut mergers = Vec::new();
        for idx in 0..config.deepstack_visual_indexes.len() {
            let base = format!("connector.coarse.deepstack_mergers.{idx}");
            mergers.push(Merger {
                norm: norm(&format!("{base}.layer_norm"), merged, 1e-5)?,
                fc1: linear(&format!("{base}.linear_1"), merged, out, true)?,
                fc2: linear(&format!("{base}.linear_2"), out, out, true)?,
            });
        }
        Ok(Self {
            config: config.clone(),
            patch,
            patch_bias: dense("embeddings.patch_embedding.bias", &[h])?,
            learned_position: dense("embeddings.position_embedding.weight", &[side * side, h])?,
            layers,
            post_norm: norm("post_layernorm", h, config.layer_norm_eps)?,
            input_norm: norm("connector.ln_in", h, 1e-5)?,
            projection: linear("connector.coarse.projection", merged, out, false)?,
            position: sincos(out, side / scale),
            mid_norm: norm("connector.ln_mid", out, 1e-5)?,
            fc2: linear("connector.mlp_fc2", out, out, false)?,
            out_norm: norm("connector.ln_out", out, 1e-5)?,
            mergers,
        })
    }

    /// Real page tiles in NHWC order; outputs [tiles*tokens_per_tile, text_hidden].
    pub fn forward(&self, pixels: &MlxArray) -> Result<DeepStackFeatures, String> {
        let cfg = &self.config;
        let shape = mx::array_shape(pixels);
        if shape.len() != 4
            || shape[0] <= 0
            || shape[1..] != [cfg.image_size, cfg.image_size, cfg.num_channels]
        {
            return Err(format!(
                "expected nonempty NHWC Granite Docling tiles, got {shape:?}"
            ));
        }
        let p = cfg.patch_size;
        let side = cfg.image_size / p;
        let shuffle = |x: &MlxArray| pixel_shuffle(x, side, cfg.scale_factor);
        let flatten = |x: &MlxArray| mx::reshape(x, &[-1, cfg.out_hidden_size]);
        let pixels = mx::astype(pixels, mx::array_dtype(&self.patch));
        let conv = mx::conv2d(&pixels, &self.patch, p, p, 0, 0, 1, 1, 1);
        let patches = mx::reshape(
            &mx::add(&conv, &self.patch_bias),
            &[shape[0], side * side, cfg.hidden_size],
        );
        let mut x = mx::add(&patches, &self.learned_position);
        let mut deepstack = Vec::new();
        for (idx, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x, None);
            if cfg.deepstack_visual_indexes.contains(&idx) {
                let merger = &self.mergers[deepstack.len()];
                let z = merger.fc1.forward(&merger.norm.forward(&shuffle(&x)));
                deepstack.push(flatten(&merger.fc2.forward(&GeluActivation::Erf.apply(&z))));
            }
        }
        let x = self.input_norm.forward(&self.post_norm.forward(&x));
        let x = self.projection.forward(&shuffle(&x));
        let x = mx::add(&x, &mx::astype(&self.position, mx::array_dtype(&x)));
        let x = self
            .fc2
            .forward(&GeluActivation::Erf.apply(&self.mid_norm.forward(&x)));
        Ok(DeepStackFeatures::new(
            flatten(&self.out_norm.forward(&x)),
            deepstack,
        ))
    }
}

#[cfg(test)]
#[path = "granite_docling_tower_tests.rs"]
mod tests;
