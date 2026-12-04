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
// Derived from mlx-vlm's LFM3-VL (MIT project), Copyright 2026 The
// HuggingFace Team. See NOTICE.

//! LFM3-VL (`lfm3_vl`) VLM loader.
//!
//! Layout: the text backbone under `language_model.model.*` (the layout
//! [`Lfm3Model::from_weights`] expects after it strips the prefix), the vision
//! tower under `vision_tower.*` (source precision in every released MLX
//! conversion) and the projector under `multi_modal_projector.*`. Raw HF
//! exports use `model.language_model.*` / `model.vision_tower.*`; the sanitize
//! below maps both and is idempotent.
//!
//! A LiquidAI `d1` decision checkpoint shares `model_type: lfm3_vl` but
//! declares `D1Model`; it is refused before any weight is read.

use anyhow::{Result, bail};
use serde::Deserialize;
use serde_json::Value;
use std::path::Path;

use super::{load_vlm_weights_common, read_sanitized_vlm_config};
use crate::LoadedModel;
use crate::models;
use crate::vision;

#[cfg(test)]
#[path = "vlm_lfm3_vl_tests.rs"]
mod tests;

const DEFAULT_IMAGE_TOKEN_ID: i32 = 125_030;
const DEFAULT_VIDEO_TOKEN_ID: i32 = 125_029;
const DEFAULT_VISION_START_ID: i32 = 125_009;
const DEFAULT_VISION_END_ID: i32 = 125_010;

#[derive(Debug, Deserialize)]
struct Lfm3VlConfig {
    text_config: Value,
    vision_config: vision::encoders::lfm3_vl::Lfm3VlVisionConfig,
    #[serde(default = "default_downsample_factor")]
    downsample_factor: i32,
    projector_hidden_size: i32,
    #[serde(default = "default_projector_activation")]
    projector_hidden_act: String,
    #[serde(default = "default_true")]
    projector_bias: bool,
    #[serde(default = "default_projector_layer_norm_eps")]
    projector_layer_norm_eps: f32,
    #[serde(default)]
    image_token_id: Option<i32>,
    #[serde(default)]
    video_token_id: Option<i32>,
    #[serde(default)]
    vision_start_token_id: Option<i32>,
    #[serde(default)]
    vision_end_token_id: Option<i32>,
    #[serde(default)]
    quantization: Option<Value>,
}

fn default_downsample_factor() -> i32 {
    2
}
fn default_projector_activation() -> String {
    "gelu".into()
}
fn default_true() -> bool {
    true
}
fn default_projector_layer_norm_eps() -> f32 {
    1e-6
}

/// `true` when a `lfm3_vl` checkpoint is a LiquidAI `d1` decision model.
///
/// Detection reads `model_type` alone, so the generation loader must refuse a
/// decision checkpoint itself. Both the `architectures` entry and the
/// `auto_map.AutoModel` form are accepted, as the checkpoint families use
/// either.
#[must_use]
pub fn is_lfm3_d1_config(config: &Value) -> bool {
    let declared = config
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|archs| {
            archs
                .iter()
                .any(|arch| arch.as_str().is_some_and(|arch| arch.ends_with("D1Model")))
        });
    let auto_model = config
        .get("auto_map")
        .and_then(|map| map.get("AutoModel"))
        .and_then(Value::as_str)
        .is_some_and(|name| name.ends_with("D1Model"));
    declared || auto_model
}

/// Reject quantization schemes the LFM3-VL port does not implement.
///
/// The released MLX conversions are affine 4/5/6/8-bit or plain bf16. An FP8
/// or NVFP4 export must fail here with a named error instead of loading with
/// the wrong dequantization.
pub fn validate_lfm3_vl_quantization(config: &Value) -> Result<(), String> {
    if let Some(mode) = config
        .get("quantization")
        .and_then(|q| q.get("mode"))
        .and_then(Value::as_str)
        && mode != "affine"
    {
        return Err(format!(
            "LFM3-VL does not support `{mode}` quantization; use an affine MLX 4/5/6/8-bit or \
             bf16 conversion"
        ));
    }
    if let Some(method) = config
        .get("quantization_config")
        .and_then(|q| q.get("quant_method"))
        .and_then(Value::as_str)
        && method != "affine"
    {
        return Err(format!(
            "LFM3-VL does not support `{method}` quantization; use an affine MLX 4/5/6/8-bit or \
             bf16 conversion"
        ));
    }
    Ok(())
}

/// Map raw HF and MLX weight names to the canonical LFM3-VL layout.
///
/// Idempotent: an already-sanitized MLX conversion passes through with the
/// two depthwise-convolution transposes skipped on their second run, because
/// both are guarded on the PyTorch `[C, 1, ...]` shape.
pub fn sanitize_lfm3_vl_weights(
    weights: mlxcel_core::weights::WeightMap,
    tie_word_embeddings: bool,
) -> Result<mlxcel_core::weights::WeightMap, String> {
    let mut out = mlxcel_core::weights::WeightMap::new();
    for (key, value) in weights {
        let name = if let Some(rest) = key.strip_prefix("model.language_model.") {
            format!("language_model.model.{rest}")
        } else if let Some(rest) = key.strip_prefix("model.") {
            rest.to_string()
        } else if key.starts_with("lm_head.") {
            format!("language_model.{key}")
        } else {
            key
        };
        if tie_word_embeddings && name == "language_model.lm_head.weight" {
            continue;
        }
        let shape = mlxcel_core::array_shape(&value);
        let value = if name.ends_with("conv.conv.weight") && shape.get(1) == Some(&1) {
            mlxcel_core::transpose_axes(&value, &[0, 2, 1])
        } else if name.ends_with("spatial_conv.weight") && shape.get(1) == Some(&1) {
            mlxcel_core::transpose_axes(&value, &[0, 2, 3, 1])
        } else {
            value
        };
        if out.insert(name.clone(), value).is_some() {
            return Err(format!("duplicate LFM3-VL weight: {name}"));
        }
    }
    Ok(out)
}

fn optional_pixel_bounds(processor: Option<&Value>, fallback: (usize, usize)) -> (usize, usize) {
    let Some(processor) = processor else {
        return fallback;
    };
    let size = processor.get("size");
    let min = size
        .and_then(|s| s.get("shortest_edge"))
        .and_then(Value::as_u64)
        .or_else(|| processor.get("min_pixels").and_then(Value::as_u64));
    let max = size
        .and_then(|s| s.get("longest_edge"))
        .and_then(Value::as_u64)
        .or_else(|| processor.get("max_pixels").and_then(Value::as_u64));
    (
        min.and_then(|v| usize::try_from(v).ok())
            .unwrap_or(fallback.0),
        max.and_then(|v| usize::try_from(v).ok())
            .unwrap_or(fallback.1),
    )
}

fn parse_video_config(processor: Option<&Value>) -> vision::processors::lfm3_vl::Lfm3VlVideoConfig {
    let mut config = vision::processors::lfm3_vl::Lfm3VlVideoConfig::default();
    let Some(processor) = processor else {
        return config;
    };
    if let Some(fps) = processor.get("fps").and_then(Value::as_f64) {
        config.fps = fps;
    }
    if let Some(frames) = processor.get("min_frames").and_then(Value::as_u64) {
        config.min_frames = usize::try_from(frames).unwrap_or(config.min_frames);
    }
    if let Some(frames) = processor.get("max_frames").and_then(Value::as_u64) {
        config.max_frames = usize::try_from(frames).unwrap_or(config.max_frames);
    }
    let (min, max) = optional_pixel_bounds(Some(processor), (config.min_pixels, config.max_pixels));
    config.min_pixels = min;
    config.max_pixels = max;
    config
}

/// Load an LFM3-VL VLM (linear-patchifier vision tower + LayerNorm/GELU
/// projector + LFM3 hybrid text backbone).
pub(crate) fn load_lfm3_vl(model_path: &Path) -> Result<LoadedModel> {
    load_lfm3_vl_with(model_path, || load_vlm_weights_common(model_path, None))
}

/// Load an LFM3-VL checkpoint for the decision loader.
///
/// `LiquidAI/d1-2B` shares `model_type: lfm3_vl` and is refused by the
/// generation loader. The decision path reads the same stack with the same
/// tower, projector and text backbone; only the `D1Model` refusal is skipped.
///
/// Used by: `crate::decision::d1_lfm3`.
pub(crate) fn load_lfm3_vl_decision(model_path: &Path) -> Result<LoadedModel> {
    load_lfm3_vl_stack(
        model_path,
        || load_vlm_weights_common(model_path, None),
        true,
    )
}

fn load_lfm3_vl_with(
    model_path: &Path,
    load_weights: impl FnOnce() -> Result<mlxcel_core::weights::WeightMap>,
) -> Result<LoadedModel> {
    load_lfm3_vl_stack(model_path, load_weights, false)
}

fn load_lfm3_vl_stack(
    model_path: &Path,
    load_weights: impl FnOnce() -> Result<mlxcel_core::weights::WeightMap>,
    allow_d1: bool,
) -> Result<LoadedModel> {
    let (config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    if !allow_d1 && is_lfm3_d1_config(&full_config) {
        bail!(
            "{} is a LiquidAI d1 decision checkpoint; it does not generate text",
            model_path.display()
        );
    }
    validate_lfm3_vl_quantization(&full_config).map_err(anyhow::Error::msg)?;
    let config: Lfm3VlConfig = serde_json::from_str(&config_str)
        .map_err(|e| anyhow::anyhow!("Failed to parse LFM3-VL config.json: {e}"))?;
    config
        .vision_config
        .validate()
        .map_err(anyhow::Error::msg)?;
    if config.projector_hidden_act != "gelu" {
        bail!(
            "LFM3-VL supports a GELU projector (projector_hidden_act: {})",
            config.projector_hidden_act
        );
    }
    if config.downsample_factor != config.vision_config.spatial_merge_size {
        bail!(
            "LFM3-VL projector downsampling ({}) must match the vision spatial merge size ({})",
            config.downsample_factor,
            config.vision_config.spatial_merge_size
        );
    }
    if config.projector_hidden_size <= 0 {
        bail!("LFM3-VL projector_hidden_size must be positive");
    }
    if !config.projector_bias {
        bail!("LFM3-VL requires a biased projector (projector_bias: false)");
    }

    // Text backbone args from `text_config`, inheriting the top-level
    // quantization block (the MLX-8bit conversion declares it there).
    let mut text_config_value = config.text_config.clone();
    if text_config_value.get("quantization").is_none()
        && let Some(q) = config.quantization.as_ref()
    {
        super::require_object_mut(&mut text_config_value, "LFM3-VL text_config")?
            .insert("quantization".to_string(), q.clone());
    }
    let text_args: models::lfm3::Lfm3Args = serde_json::from_value(text_config_value)
        .map_err(|e| anyhow::anyhow!("Failed to parse LFM3-VL text_config: {e}"))?;

    let mut weights = load_weights()?;
    let hw = mlxcel_core::hardware::get_hardware();
    if hw.is_apple_silicon() {
        let had_bf16 = models::convert_bf16_weights_with_keep(&mut weights, |key| {
            key.ends_with(".scales") || key.ends_with(".biases")
        });
        if had_bf16 {
            models::warn_bf16_precision();
        }
    }
    let weights = sanitize_lfm3_vl_weights(weights, text_args_tied(&config.text_config))
        .map_err(anyhow::Error::msg)?;

    // Split the sanitized map without copying the large text tensors.
    let mut text_weights = mlxcel_core::weights::WeightMap::new();
    let mut media_weights = mlxcel_core::weights::WeightMap::new();
    for (key, value) in weights {
        if key.starts_with("language_model.") {
            text_weights.insert(key, value);
        } else if key.starts_with("vision_tower.") || key.starts_with("multi_modal_projector.") {
            media_weights.insert(key, value);
        }
    }

    let text_model = models::lfm3::Lfm3Model::from_weights(text_args, text_weights)
        .map_err(|e| anyhow::anyhow!("Failed to load LFM3-VL text backbone: {e}"))?;
    let eos_token_ids = mlxcel_core::generate::LanguageModel::eos_token_ids(&text_model);

    let gs_bits = config
        .quantization
        .as_ref()
        .and_then(|q| {
            Some((
                i32::try_from(q.get("group_size")?.as_i64()?).ok()?,
                i32::try_from(q.get("bits")?.as_i64()?).ok()?,
            ))
        })
        .unwrap_or((64, 4));

    let vision_tower = vision::encoders::lfm3_vl::Lfm3VlVisionTower::from_weights(
        &media_weights,
        "vision_tower",
        &config.vision_config,
        gs_bits.0,
        gs_bits.1,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load LFM3-VL vision tower: {e}"))?;
    let projector = vision::connectors::lfm3_vl::Lfm3VlProjector::from_weights(
        &media_weights,
        "multi_modal_projector",
        config.vision_config.hidden_size,
        config.downsample_factor,
        config.projector_layer_norm_eps,
        gs_bits.0,
        gs_bits.1,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load LFM3-VL projector: {e}"))?;

    // Processor sidecars: `image_processor` and `video_processor` live in
    // processor_config.json; `preprocessor_config.json` is the compatibility
    // fallback for the image bounds.
    let processor_config = read_json_file(&model_path.join("processor_config.json"))?;
    let preprocessor_config = read_json_file(&model_path.join("preprocessor_config.json"))?;
    let image_sidecar = processor_config
        .as_ref()
        .and_then(|c| c.get("image_processor"))
        .or(preprocessor_config.as_ref());
    let (image_min, image_max) = optional_pixel_bounds(image_sidecar, (65_536, 16_777_216));
    let video_config = parse_video_config(
        processor_config
            .as_ref()
            .and_then(|c| c.get("video_processor")),
    );
    video_config.validate().map_err(anyhow::Error::msg)?;

    let patch_size = usize::try_from(config.vision_config.patch_size)
        .map_err(|_| anyhow::anyhow!("LFM3-VL patch_size must be positive"))?;
    let temporal_patch_size = usize::try_from(config.vision_config.temporal_patch_size)
        .map_err(|_| anyhow::anyhow!("LFM3-VL temporal_patch_size must be positive"))?;
    let merge_size = usize::try_from(config.vision_config.spatial_merge_size)
        .map_err(|_| anyhow::anyhow!("LFM3-VL spatial_merge_size must be positive"))?;
    let processor = vision::processors::lfm3_vl::Lfm3VlProcessor::new(
        patch_size,
        temporal_patch_size,
        merge_size,
        image_min,
        image_max,
        video_config,
    );
    let patch_dim = config.vision_config.patch_dim();

    let vlm = vision::Lfm3VlModel {
        text_model,
        vision_tower,
        projector,
        processor,
        image_token_id: config.image_token_id.unwrap_or(DEFAULT_IMAGE_TOKEN_ID),
        video_token_id: config.video_token_id.unwrap_or(DEFAULT_VIDEO_TOKEN_ID),
        vision_start_token_id: config
            .vision_start_token_id
            .unwrap_or(DEFAULT_VISION_START_ID),
        vision_end_token_id: config.vision_end_token_id.unwrap_or(DEFAULT_VISION_END_ID),
        spatial_merge_size: config.vision_config.spatial_merge_size,
        patch_dim,
        eos_token_ids,
    };
    Ok(LoadedModel::Lfm3VL(vlm))
}

fn text_args_tied(text_config: &Value) -> bool {
    text_config
        .get("tie_word_embeddings")
        .and_then(Value::as_bool)
        .unwrap_or(true)
}

fn read_json_file(path: &Path) -> Result<Option<Value>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(serde_json::from_str(&text).map_err(|e| {
            anyhow::anyhow!("Failed to parse {}: {e}", path.display())
        })?)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(anyhow::anyhow!("Failed to read {}: {err}", path.display())),
    }
}
