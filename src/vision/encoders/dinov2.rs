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

//! Shared DINOv2 image encoder for standalone features and dense models.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use mlxcel_core::layers::LayerNorm;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::vision::dense::interpolate::{
    resize_bicubic_nhwc, resize_bicubic_objects_nhwc, resize_bilinear_nhwc,
    resize_bilinear_objects_nhwc,
};
use crate::vision::dense::preprocess::normalize_imagenet;

pub use super::dinov2_config::Dinov2Config;
use super::dinov2_config::{
    MAX_DINOV2_BATCH_PATCH_TOKENS, MAX_DINOV2_BATCH_SEQUENCE_TOKENS, MAX_DINOV2_PATCH_TOKENS,
    MAX_DINOV2_RUNTIME_PIXELS,
};
pub use super::dinov2_layers::{Attention, Mlp};
use super::dinov2_layers::{Block, PatchEmbed, load_norm, norm_with_policy};
use super::dinov2_weights::{sanitize_scoped_weights, sanitize_weights};

pub struct Dinov2Features {
    pub x_norm: UniquePtr<MlxArray>,
    pub x_norm_cls_token: UniquePtr<MlxArray>,
    pub x_norm_register_tokens: UniquePtr<MlxArray>,
    pub x_norm_patch_tokens: UniquePtr<MlxArray>,
    pub x_prenorm: UniquePtr<MlxArray>,
}

pub struct Dinov2Output {
    pub last_hidden_state: UniquePtr<MlxArray>,
    pub pooler_output: UniquePtr<MlxArray>,
    pub hidden_patch_tokens: UniquePtr<MlxArray>,
}

// Used by: Dinov2, VideoDepthAnything, MoGe3, Sam3dObjects
pub struct Dinov2 {
    pub config: Dinov2Config,
    patch_embed: PatchEmbed,
    cls_token: UniquePtr<MlxArray>,
    pos_embed: UniquePtr<MlxArray>,
    mask_token: UniquePtr<MlxArray>,
    register_tokens: Option<UniquePtr<MlxArray>>,
    blocks: Vec<Block>,
    norm: LayerNorm,
    objects_policy: bool,
}

impl Dinov2 {
    pub fn load(path: &Path) -> Result<Self> {
        let config = Dinov2Config::from_path(path)?;
        let weights = mlxcel_core::weights::load_weights_from_dir(path)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("load DINOv2 weights from {}", path.display()))?;
        let mut weights = sanitize_weights(weights).context("sanitize DINOv2 weights")?;
        if !crate::models::apple_host_keeps_bf16() {
            let _ = crate::models::convert_bf16_weights(&mut weights);
        }
        Self::from_weights(&weights, config).map_err(anyhow::Error::msg)
    }

    pub fn from_weights(
        weights: &WeightMap,
        config: Dinov2Config,
    ) -> std::result::Result<Self, String> {
        config.validate().map_err(|error| error.to_string())?;
        let hidden = config.hidden_size;
        let base_grid = config.image_size / config.patch_size;
        let hidden =
            i32::try_from(hidden).map_err(|_| "DINOv2 hidden_size exceeds i32".to_string())?;
        let positions = base_grid
            .checked_mul(base_grid)
            .and_then(|count| count.checked_add(1))
            .and_then(|count| i32::try_from(count).ok())
            .ok_or_else(|| "DINOv2 position table size exceeds i32".to_string())?;
        let learned = |key: &str, shape: &[i32]| {
            if !weights.contains_key(key) {
                return Err(format!("DINOv2 weight not found: {key}"));
            }
            crate::vision::weights::load_dense_param(weights, key, shape, None)
        };
        let cls_token = learned("cls_token", &[1, 1, hidden])?;
        let pos_embed = learned("pos_embed", &[1, positions, hidden])?;

        let stored_mask = weights
            .get("mask_token")
            .ok_or_else(|| "DINOv2 weight not found: mask_token".to_string())?;
        let mask_shape = mlxcel_core::array_shape(stored_mask);
        let expected_mask_shape = if mask_shape.len() == 2 && mask_shape[0] == 1 {
            vec![1, hidden]
        } else if mask_shape.len() == 3 && mask_shape[..2] == [1, 1] {
            vec![1, 1, hidden]
        } else {
            return Err(format!(
                "DINOv2 mask_token: expected [1, {hidden}] or [1, 1, {hidden}], got {mask_shape:?}"
            ));
        };
        let mask_token = learned("mask_token", &expected_mask_shape)?;
        let register_tokens = if config.num_register_tokens == 0 {
            None
        } else {
            let registers = i32::try_from(config.num_register_tokens)
                .map_err(|_| "DINOv2 register token count exceeds i32".to_string())?;
            Some(learned("register_tokens", &[1, registers, hidden])?)
        };
        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            blocks.push(Block::from_weights(weights, &config, index)?);
        }
        Ok(Self {
            patch_embed: PatchEmbed::from_weights(weights, &config)?,
            norm: load_norm(weights, "norm", config.hidden_size, config.layer_norm_eps)?,
            objects_policy: false,
            config,
            cls_token,
            pos_embed,
            mask_token,
            register_tokens,
            blocks,
        })
    }

    /// Construct a reusable backbone from raw Hugging Face weights nested in a
    /// larger checkpoint. The source map is retained for sibling model heads.
    pub fn from_hf_weights(
        weights: &WeightMap,
        config: Dinov2Config,
        prefix: &str,
    ) -> std::result::Result<Self, String> {
        let mut weights =
            sanitize_scoped_weights(weights, prefix).map_err(|error| error.to_string())?;
        if !crate::models::apple_host_keeps_bf16() {
            let _ = crate::models::convert_bf16_weights(&mut weights);
        }
        Self::from_weights(&weights, config)
    }

    /// Construct from a larger checkpoint after the caller has already
    /// applied one model-wide dtype policy. This keeps the backbone and its
    /// sibling head in the same dtype while retaining the shared DINOv2 key
    /// sanitizer and shape validation.
    pub fn from_hf_weights_preserve_dtype(
        weights: &WeightMap,
        config: Dinov2Config,
        prefix: &str,
    ) -> std::result::Result<Self, String> {
        let weights =
            sanitize_scoped_weights(weights, prefix).map_err(|error| error.to_string())?;
        Self::from_weights(&weights, config)
    }

    /// Enable SAM 3D F32 normalization and compiled BF16 GELU without changing checkpoint precision.
    pub fn with_objects_policy(mut self) -> Self {
        self.objects_policy = true;
        self
    }

    pub(crate) fn uses_objects_policy(&self) -> bool {
        self.objects_policy
    }

    pub fn dtype(&self) -> i32 {
        mlxcel_core::array_dtype(&self.cls_token)
    }

    pub fn interpolate_pos_encoding(
        &self,
        tokens: &MlxArray,
        height: usize,
        width: usize,
    ) -> Result<UniquePtr<MlxArray>> {
        let token_shape = mlxcel_core::array_shape(tokens);
        ensure!(
            token_shape.len() == 3
                && token_shape[1] > 0
                && token_shape[2] == self.config.hidden_size as i32,
            "DINOv2 tokens must have shape [batch, tokens, {}] with at least one token",
            self.config.hidden_size
        );
        ensure!(
            height > 0
                && width > 0
                && height.is_multiple_of(self.config.patch_size)
                && width.is_multiple_of(self.config.patch_size),
            "DINOv2 interpolation size must be a positive patch multiple"
        );
        let target_patches = (height / self.config.patch_size)
            .checked_mul(width / self.config.patch_size)
            .ok_or_else(|| anyhow::anyhow!("DINOv2 target patch count overflowed"))?;
        ensure!(
            target_patches <= i32::MAX as usize && token_shape[1] as usize == target_patches + 1,
            "DINOv2 token count does not match the requested image grid"
        );
        let positions = mlxcel_core::array_shape(&self.pos_embed)[1] as usize - 1;
        if token_shape[1] as usize - 1 == positions && height == width {
            return Ok(mlxcel_core::copy(&self.pos_embed));
        }
        let side = (positions as f64).sqrt() as usize;
        ensure!(
            side * side == positions,
            "DINOv2 patch position count {positions} is not square"
        );
        let hidden = self.config.hidden_size as i32;
        let class = mlxcel_core::slice(&self.pos_embed, &[0, 0, 0], &[1, 1, hidden]);
        let patches = mlxcel_core::slice(
            &self.pos_embed,
            &[0, 1, 0],
            &[1, positions as i32 + 1, hidden],
        );
        let patches = mlxcel_core::reshape(&patches, &[1, side as i32, side as i32, hidden]);
        let patches = mlxcel_core::astype(&patches, mlxcel_core::dtype::FLOAT32);
        let patches = if self.objects_policy {
            let grid = (
                height / self.config.patch_size,
                width / self.config.patch_size,
            );
            let offset = self.config.interpolate_offset;
            let scales = (offset > 0.0).then(|| {
                (
                    objects_position_scale(grid.0, side, offset),
                    objects_position_scale(grid.1, side, offset),
                )
            });
            resize_bicubic_objects_nhwc(
                &patches,
                scales.is_none().then_some(grid),
                scales,
                offset == 0.0 && self.config.interpolate_antialias,
            )?
        } else if self.config.interpolate_offset > 0.0 {
            let offset = self.config.interpolate_offset;
            resize_bicubic_nhwc(
                &patches,
                None,
                Some((
                    ((height / self.config.patch_size) as f32 + offset) / side as f32,
                    ((width / self.config.patch_size) as f32 + offset) / side as f32,
                )),
                false,
            )?
        } else {
            resize_bicubic_nhwc(
                &patches,
                Some((
                    height / self.config.patch_size,
                    width / self.config.patch_size,
                )),
                None,
                self.config.interpolate_antialias,
            )?
        };
        let patches = mlxcel_core::reshape(&patches, &[1, -1, hidden]);
        let positions = mlxcel_core::concatenate(&class, &patches, 1);
        Ok(mlxcel_core::astype(
            &positions,
            mlxcel_core::array_dtype(tokens),
        ))
    }

    pub fn prepare_tokens(
        &self,
        image: &MlxArray,
        bool_masked_pos: Option<&MlxArray>,
    ) -> Result<UniquePtr<MlxArray>> {
        let image_shape = mlxcel_core::array_shape(image);
        let (batch, height, width) = (
            image_shape.first().copied().unwrap_or(0),
            image_shape.get(1).copied().unwrap_or(0),
            image_shape.get(2).copied().unwrap_or(0),
        );
        let mut patches = self.patch_embed.forward(image)?;
        let patch_shape = mlxcel_core::array_shape(&patches);
        let runtime_tokens = (patch_shape[1] as usize)
            .checked_add(self.config.num_register_tokens)
            .and_then(|tokens| tokens.checked_add(1))
            .ok_or_else(|| anyhow::anyhow!("DINOv2 runtime token count overflowed"))?;
        ensure!(
            runtime_tokens <= i32::MAX as usize,
            "DINOv2 runtime token count exceeds the MLX shape range"
        );
        let batch_tokens = (batch as usize)
            .checked_mul(runtime_tokens)
            .ok_or_else(|| anyhow::anyhow!("DINOv2 batch sequence token count overflowed"))?;
        ensure!(
            batch_tokens <= MAX_DINOV2_BATCH_SEQUENCE_TOKENS,
            "DINOv2 batch sequence token count exceeds the safety limit {MAX_DINOV2_BATCH_SEQUENCE_TOKENS}"
        );
        if let Some(mask) = bool_masked_pos {
            ensure!(
                mlxcel_core::array_shape(mask) == [batch, patch_shape[1]],
                "DINOv2 bool_masked_pos must have shape [{batch}, {}]",
                patch_shape[1]
            );
            ensure!(
                mlxcel_core::array_dtype(mask) == mlxcel_core::dtype::BOOL,
                "DINOv2 bool_masked_pos must have bool dtype"
            );
            let mask = mlxcel_core::reshape(mask, &[batch, patch_shape[1], 1]);
            let token =
                mlxcel_core::reshape(&self.mask_token, &[1, 1, self.config.hidden_size as i32]);
            let token = mlxcel_core::astype(&token, mlxcel_core::array_dtype(&patches));
            let token = mlxcel_core::broadcast_to(
                &token,
                &[batch, patch_shape[1], self.config.hidden_size as i32],
            );
            patches = mlxcel_core::where_cond(&mask, &token, &patches);
        }
        let cls =
            mlxcel_core::broadcast_to(&self.cls_token, &[batch, 1, self.config.hidden_size as i32]);
        let mut tokens = mlxcel_core::concatenate(&cls, &patches, 1);
        let positions = self.interpolate_pos_encoding(&tokens, height as usize, width as usize)?;
        tokens = mlxcel_core::add(&tokens, &positions);
        if let Some(registers) = &self.register_tokens {
            let registers = mlxcel_core::broadcast_to(
                registers,
                &[
                    batch,
                    self.config.num_register_tokens as i32,
                    self.config.hidden_size as i32,
                ],
            );
            let class = mlxcel_core::slice(
                &tokens,
                &[0, 0, 0],
                &[batch, 1, self.config.hidden_size as i32],
            );
            let patches = mlxcel_core::slice(
                &tokens,
                &[0, 1, 0],
                &[batch, patch_shape[1] + 1, self.config.hidden_size as i32],
            );
            tokens = mlxcel_core::concatenate_many(&[&class, &registers, &patches], 1);
        }
        Ok(tokens)
    }

    /// Bounded, test-only first-block boundaries for cross-runtime localization.
    #[cfg(test)]
    pub(crate) fn objects_stage_diagnostics(
        &self,
        normalized_image: &MlxArray,
    ) -> Result<std::collections::BTreeMap<String, UniquePtr<MlxArray>>> {
        ensure!(
            self.objects_policy,
            "Objects diagnostics require Objects policy"
        );
        let tokens = self.prepare_tokens(normalized_image, None)?;
        let block = self
            .blocks
            .first()
            .context("DINO diagnostics need block zero")?;
        let mut outputs = block.objects_stage_diagnostics(&tokens)?;
        outputs.insert("prepared_tokens".into(), tokens);
        Ok(outputs)
    }

    fn encode(
        &self,
        image: &MlxArray,
        bool_masked_pos: Option<&MlxArray>,
    ) -> Result<UniquePtr<MlxArray>> {
        let mut hidden = self.prepare_tokens(image, bool_masked_pos)?;
        for block in &self.blocks {
            hidden = if self.objects_policy {
                block.forward_with_norm_policy(&hidden, true)?
            } else {
                block.forward(&hidden)?
            };
        }
        Ok(hidden)
    }

    pub fn forward_features(
        &self,
        image: &MlxArray,
        bool_masked_pos: Option<&MlxArray>,
    ) -> Result<Dinov2Features> {
        let prenorm = self.encode(image, bool_masked_pos)?;
        let normed = norm_with_policy(&self.norm, &prenorm, self.objects_policy);
        let shape = mlxcel_core::array_shape(&normed);
        let registers = self.config.num_register_tokens as i32;
        let cls = mlxcel_core::slice(&normed, &[0, 0, 0], &[shape[0], 1, shape[2]]);
        let cls = mlxcel_core::reshape(&cls, &[shape[0], shape[2]]);
        let register_tokens = if registers == 0 {
            mlxcel_core::zeros(&[shape[0], 0, shape[2]], mlxcel_core::array_dtype(&normed))
        } else {
            mlxcel_core::slice(&normed, &[0, 1, 0], &[shape[0], 1 + registers, shape[2]])
        };
        let patch_tokens = mlxcel_core::slice(
            &normed,
            &[0, 1 + registers, 0],
            &[shape[0], shape[1], shape[2]],
        );
        Ok(Dinov2Features {
            x_norm: normed,
            x_norm_cls_token: cls,
            x_norm_register_tokens: register_tokens,
            x_norm_patch_tokens: patch_tokens,
            x_prenorm: prenorm,
        })
    }

    pub fn forward(
        &self,
        image: &MlxArray,
        bool_masked_pos: Option<&MlxArray>,
    ) -> Result<Dinov2Output> {
        let features = self.forward_features(image, bool_masked_pos)?;
        Ok(Dinov2Output {
            last_hidden_state: features.x_norm,
            pooler_output: features.x_norm_cls_token,
            hidden_patch_tokens: features.x_norm_patch_tokens,
        })
    }

    pub fn get_intermediate_layers(
        &self,
        image: &MlxArray,
        indices: &[usize],
    ) -> Result<Vec<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>> {
        ensure!(
            indices.len() <= self.blocks.len(),
            "DINOv2 intermediate layer request cannot exceed model depth"
        );
        for &index in indices {
            ensure!(
                index < self.blocks.len(),
                "DINOv2 intermediate layer index {index} is outside depth {}",
                self.blocks.len()
            );
        }
        let mut unique_indices = indices.to_vec();
        unique_indices.sort_unstable();
        unique_indices.dedup();
        ensure!(
            unique_indices.len() == indices.len(),
            "DINOv2 intermediate layer indices must be unique"
        );
        let mut outputs: Vec<Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>> =
            (0..indices.len()).map(|_| None).collect();
        let mut hidden = self.prepare_tokens(image, None)?;
        for (index, block) in self.blocks.iter().enumerate() {
            hidden = if self.objects_policy {
                block.forward_with_norm_policy(&hidden, true)?
            } else {
                block.forward(&hidden)?
            };
            let requested: Vec<usize> = indices
                .iter()
                .enumerate()
                .filter_map(|(position, requested)| (*requested == index).then_some(position))
                .collect();
            if requested.is_empty() {
                continue;
            }
            let normalized = norm_with_policy(&self.norm, &hidden, self.objects_policy);
            let shape = mlxcel_core::array_shape(&normalized);
            for position in requested {
                let patches = mlxcel_core::slice(
                    &normalized,
                    &[0, 1 + self.config.num_register_tokens as i32, 0],
                    &[shape[0], shape[1], shape[2]],
                );
                let cls = mlxcel_core::slice(&normalized, &[0, 0, 0], &[shape[0], 1, shape[2]]);
                outputs[position] =
                    Some((patches, mlxcel_core::reshape(&cls, &[shape[0], shape[2]])));
            }
        }
        outputs
            .into_iter()
            .map(|output| {
                output.ok_or_else(|| anyhow::anyhow!("DINOv2 intermediate output missing"))
            })
            .collect()
    }
}

// Preserve Python host arithmetic until the interpolation tensor scalar is made.
// The config retains its existing F32 offset; the released 0.1 offset yields
// the same final F32 scales as Python's double offset on the bundled grids.
fn objects_position_scale(grid: usize, side: usize, offset: f32) -> f64 {
    (grid as f64 + f64::from(offset)) / side as f64
}

#[path = "dinov2_adapter.rs"]
mod adapter;
pub use adapter::{DINOv2Encoder, Dinov2Encoder};

#[cfg(test)]
#[path = "dinov2_tests.rs"]
mod tests;
