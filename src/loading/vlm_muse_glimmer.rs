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

//! Muse Glimmer VLM loading boundary.
//!
//! Builds the concrete Muse model from the canonical BF16 checkpoint or the
//! mlx-vlm affine-quantized checkpoint layout.
//! Request-time image expansion and ordered feature scatter are provided by
//! the dedicated Muse multimodal runtime.

use anyhow::Result;
use mlxcel_core::weights::WeightMap;
use serde_json::Value;
use std::path::Path;

use crate::LoadedModel;
use crate::models::muse_glimmer::{
    MuseGlimmerConfig, MuseGlimmerTextModel, MuseGlimmerTextWrapper,
};
use crate::models::muse_glimmer_config::inherit_muse_text_quantization;
use crate::vision::encoders::muse_glimmer::{
    MUSE_GLIMMER_VISION_TOWER_ROOT, MuseGlimmerVisionTower,
};
use crate::vision::encoders::muse_glimmer_fusion::{
    MUSE_GLIMMER_VISION_ADAPTER_ROOT, MUSE_GLIMMER_VISION_PROJECTION_ROOT, MuseGlimmerVisionFusion,
};
use crate::vision::muse_glimmer_vlm::MuseGlimmerVlmModel;
use crate::vision::processors::muse_glimmer::MuseGlimmerImageProcessor;
use crate::vision::processors::muse_glimmer_video::MuseGlimmerVideoProcessor;

use super::{load_vlm_weights_common_filtered, read_sanitized_vlm_config};
use crate::loading::muse_glimmer_fractional_q4::{
    convert_fractional_q4_weights, prepare_glimmer_15_config,
};
use crate::loading::muse_glimmer_vision_packed::convert_glimmer_15_vision_weights;

pub(crate) const MUSE_GLIMMER_LANGUAGE_ROOT: &str = "model.language_model";
pub(crate) const MUSE_GLIMMER_LM_HEAD_ROOT: &str = "lm_head";
/// Text-tower roots a flattened checkpoint keeps directly under `model.`.
const MUSE_GLIMMER_FLAT_TEXT_ROOTS: &[&str] = &["layers.", "embed_tokens.", "norm."];
#[allow(dead_code)]
pub(crate) const MUSE_GLIMMER_DEFAULT_EOS: &[i32] = &[200_001, 200_008];
#[allow(dead_code)]
pub(crate) const MUSE_GLIMMER_IMAGE_TOKEN_ID: i32 = 200_092;
#[allow(dead_code)]
pub(crate) const MUSE_GLIMMER_VIDEO_TOKEN_ID: i32 = 200_091;
#[allow(dead_code)]
pub(crate) const MUSE_GLIMMER_PAD_TOKEN_ID: i32 = 200_018;

pub(crate) fn load_muse_glimmer_vlm(model_path: &Path) -> Result<LoadedModel> {
    Ok(LoadedModel::MuseGlimmerVLM(load_muse_glimmer_vlm_model(
        model_path,
    )?))
}

/// Load a text-only Muse Glimmer checkpoint: an mlx-lm conversion with a flat
/// config (ml-explore/mlx-lm#1710), or a nested config whose checkpoint ships
/// no vision tower. Only the text tower and `lm_head` are read; any vision
/// tensors are skipped (#2384).
pub(crate) fn load_muse_glimmer_text(model_path: &Path) -> Result<MuseGlimmerTextWrapper> {
    let (text_model, config) = load_muse_glimmer_text_model(model_path)?;
    Ok(
        MuseGlimmerTextWrapper::new(text_model).with_media_token_ids(
            config.image_token_id.unwrap_or(MUSE_GLIMMER_IMAGE_TOKEN_ID),
            config.video_token_id.unwrap_or(MUSE_GLIMMER_VIDEO_TOKEN_ID),
        ),
    )
}

/// The text decoder of any Muse Glimmer checkpoint, with its parsed config.
/// The vision tensors are dropped before the 1.5 conversion, because the 1.5
/// vision tower is packed in another layout that the text conversion refuses
/// (issue #4405).
///
/// Used by: [`load_muse_glimmer_text`], `MuseGlimmerTextModel::load`.
pub(crate) fn load_muse_glimmer_text_model(
    model_path: &Path,
) -> Result<(MuseGlimmerTextModel, MuseGlimmerConfig)> {
    let config = parse_muse_glimmer_config(model_path)?;
    config.text_config.validate().map_err(anyhow::Error::msg)?;
    let weights = normalize_muse_glimmer_weights(load_vlm_weights_common_filtered(
        model_path,
        None,
        keep_muse_glimmer_text_weight,
    )?)?;
    let weights = if config.text_config.numerics.is_glimmer_1_5() {
        convert_fractional_q4_weights(weights)?
    } else {
        weights
    };
    ensure_supported_muse_weight_map(&weights, &config)?;
    let text_model = build_muse_glimmer_text_from_weights(
        &weights,
        &config,
        crate::loading::read_eos_token_ids(model_path),
    )?;
    Ok((text_model, config))
}

fn keep_muse_glimmer_text_weight(key: &str) -> bool {
    matches!(
        classify_muse_weight_key(key),
        Some(MuseWeightRoot::LanguageModel | MuseWeightRoot::LmHead)
    )
}

#[allow(dead_code)]
pub(crate) fn load_muse_glimmer_vlm_model(model_path: &Path) -> Result<MuseGlimmerVlmModel> {
    let config = parse_muse_glimmer_config(model_path)?;
    ensure_supported_muse_vlm_config(&config)?;
    if model_path.join("model.safetensors.index.json").exists() {
        let _ = read_muse_weight_inventory_from_index(model_path)?;
    }
    let processor = MuseGlimmerImageProcessor::from_model_dir(model_path, &config.vision_config)
        .map_err(anyhow::Error::msg)?;
    // The original 1.0 and 1.5 releases declare a video processor; some MLX
    // conversions ship none and take no video (issues #4131, #4323).
    let video_processor = MuseGlimmerVideoProcessor::from_model_dir(model_path, &processor)
        .map_err(anyhow::Error::msg)?;
    let weights = normalize_muse_glimmer_weights(load_vlm_weights_common_filtered(
        model_path,
        None,
        keep_muse_glimmer_weight,
    )?)?;
    // Glimmer 1.5 (issue #4130): the packed vision tower converts first, so
    // the text conversion below sees only the text tower's packed modules.
    let weights = if config.text_config.numerics.is_glimmer_1_5() {
        convert_fractional_q4_weights(convert_glimmer_15_vision_weights(
            weights,
            config.vision_config.num_hidden_layers,
        )?)?
    } else {
        weights
    };
    ensure_supported_muse_weight_map(&weights, &config)?;
    Ok(build_muse_glimmer_vlm_from_weights(
        &weights,
        &config,
        processor,
        crate::loading::read_eos_token_ids(model_path),
    )?
    .with_video_processor(video_processor))
}

pub(crate) fn parse_muse_glimmer_config(model_path: &Path) -> Result<MuseGlimmerConfig> {
    let (_config_str, mut full_config) = read_sanitized_vlm_config(model_path)?;
    let numerics = prepare_glimmer_15_config(model_path, &mut full_config)?;
    inherit_muse_text_quantization(&mut full_config).map_err(anyhow::Error::msg)?;
    let mut config: MuseGlimmerConfig = serde_json::from_value(full_config)
        .map_err(|e| anyhow::anyhow!("Failed to parse Muse Glimmer config.json: {}", e))?;
    if let Some(numerics) = numerics {
        config.text_config.numerics = numerics;
    }
    Ok(config)
}

pub(crate) fn build_muse_glimmer_vlm_from_weights(
    weights: &WeightMap,
    config: &MuseGlimmerConfig,
    processor: MuseGlimmerImageProcessor,
    eos_token_ids: Vec<i32>,
) -> Result<MuseGlimmerVlmModel> {
    ensure_supported_muse_vlm_config(config)?;
    ensure_supported_muse_weight_map(weights, config)?;
    let text_model = build_muse_glimmer_text_from_weights(weights, config, eos_token_ids)?;
    let text = MuseGlimmerTextWrapper::new(text_model);
    let vision_tower = if config.text_config.numerics.is_glimmer_1_5() {
        MuseGlimmerVisionTower::from_packed_weights(weights, &config.vision_config)
    } else {
        MuseGlimmerVisionTower::from_weights(weights, &config.vision_config)
    }
    .map_err(anyhow::Error::msg)?;
    let vision_fusion =
        MuseGlimmerVisionFusion::from_weights(weights, config).map_err(anyhow::Error::msg)?;
    MuseGlimmerVlmModel::new(text, vision_tower, vision_fusion, processor, config)
        .map_err(anyhow::Error::msg)
}

pub(crate) fn build_muse_glimmer_text_from_weights(
    weights: &WeightMap,
    config: &MuseGlimmerConfig,
    eos_token_ids: Vec<i32>,
) -> Result<MuseGlimmerTextModel> {
    let eos = if eos_token_ids.is_empty() {
        MUSE_GLIMMER_DEFAULT_EOS.to_vec()
    } else {
        eos_token_ids
    };
    let suppressed = vec![
        config.image_token_id.unwrap_or(MUSE_GLIMMER_IMAGE_TOKEN_ID),
        config.video_token_id.unwrap_or(MUSE_GLIMMER_VIDEO_TOKEN_ID),
        MUSE_GLIMMER_PAD_TOKEN_ID,
    ];
    MuseGlimmerTextModel::from_weights(
        weights,
        &config.text_config,
        MUSE_GLIMMER_LANGUAGE_ROOT,
        MUSE_GLIMMER_LM_HEAD_ROOT,
        eos,
        suppressed,
    )
    .map_err(anyhow::Error::msg)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum MuseWeightRoot {
    LanguageModel,
    VisionTower,
    VisionAdapter,
    VisionProjection,
    LmHead,
}

impl MuseWeightRoot {
    fn prefix(self) -> &'static str {
        match self {
            Self::LanguageModel => MUSE_GLIMMER_LANGUAGE_ROOT,
            Self::VisionTower => MUSE_GLIMMER_VISION_TOWER_ROOT,
            Self::VisionAdapter => MUSE_GLIMMER_VISION_ADAPTER_ROOT,
            Self::VisionProjection => MUSE_GLIMMER_VISION_PROJECTION_ROOT,
            Self::LmHead => MUSE_GLIMMER_LM_HEAD_ROOT,
        }
    }

    fn all() -> [Self; 5] {
        [
            Self::LanguageModel,
            Self::VisionTower,
            Self::VisionAdapter,
            Self::VisionProjection,
            Self::LmHead,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MuseWeightInventory {
    pub language_model: usize,
    pub vision_tower: usize,
    pub vision_adapter: usize,
    pub vision_projection: usize,
    pub lm_head: usize,
    pub total: usize,
}

impl MuseWeightInventory {
    fn increment(&mut self, root: MuseWeightRoot) {
        match root {
            MuseWeightRoot::LanguageModel => self.language_model += 1,
            MuseWeightRoot::VisionTower => self.vision_tower += 1,
            MuseWeightRoot::VisionAdapter => self.vision_adapter += 1,
            MuseWeightRoot::VisionProjection => self.vision_projection += 1,
            MuseWeightRoot::LmHead => self.lm_head += 1,
        }
        self.total += 1;
    }

    fn ensure_complete(self) -> Result<()> {
        for (count, label) in [
            (self.language_model, MUSE_GLIMMER_LANGUAGE_ROOT),
            (self.vision_tower, MUSE_GLIMMER_VISION_TOWER_ROOT),
            (self.vision_adapter, MUSE_GLIMMER_VISION_ADAPTER_ROOT),
            (self.vision_projection, MUSE_GLIMMER_VISION_PROJECTION_ROOT),
            (self.lm_head, MUSE_GLIMMER_LM_HEAD_ROOT),
        ] {
            if count == 0 {
                return Err(anyhow::anyhow!(
                    "Muse Glimmer checkpoint is missing {label} weights"
                ));
            }
        }
        Ok(())
    }
}

pub(crate) fn classify_muse_weight_key(key: &str) -> Option<MuseWeightRoot> {
    let key = normalize_muse_weight_key(key);
    MuseWeightRoot::all()
        .into_iter()
        .find(|root| key.starts_with(&format!("{}.", root.prefix())))
}

pub(crate) fn keep_muse_glimmer_weight(key: &str) -> bool {
    classify_muse_weight_key(key).is_some()
}

/// Normalize the published Muse checkpoint layouts to the names consumed by
/// the Rust model. Meta BF16 already uses the canonical `model.*` roots;
/// mlx-vlm exports strip that wrapper and nests the head below
/// `language_model.lm_head`. The flattened OptiQ layout
/// (`mlx-community/Muse-Glimmer-30B-OptiQ-4bit`, Blaizzy/mlx-vlm#2118) and an
/// mlx-lm text-only conversion (ml-explore/mlx-lm#1710) keep the text tower
/// under bare `model.layers.*` / `model.embed_tokens.*` / `model.norm.*`,
/// which map below `model.language_model` (#2384). Only those three text
/// roots move, so an unknown `model.*` key (`model.mm_projector.*`) still
/// fails classification instead of being swallowed as a text weight.
pub(crate) fn normalize_muse_weight_key(key: &str) -> String {
    if let Some(rest) = key.strip_prefix("model.")
        && MUSE_GLIMMER_FLAT_TEXT_ROOTS
            .iter()
            .any(|root| rest.starts_with(root))
    {
        return format!("{MUSE_GLIMMER_LANGUAGE_ROOT}.{rest}");
    }
    if let Some(rest) = key.strip_prefix("language_model.model.") {
        return format!("{MUSE_GLIMMER_LANGUAGE_ROOT}.{rest}");
    }
    if let Some(rest) = key.strip_prefix("language_model.lm_head.") {
        return format!("{MUSE_GLIMMER_LM_HEAD_ROOT}.{rest}");
    }
    for (raw_root, canonical_root) in [
        ("vision_tower.", MUSE_GLIMMER_VISION_TOWER_ROOT),
        ("vision_adapter.", MUSE_GLIMMER_VISION_ADAPTER_ROOT),
        ("vision_projection.", MUSE_GLIMMER_VISION_PROJECTION_ROOT),
    ] {
        if let Some(rest) = key.strip_prefix(raw_root) {
            return format!("{canonical_root}.{rest}");
        }
    }
    key.to_string()
}

pub(crate) fn normalize_muse_glimmer_weights(raw_weights: WeightMap) -> Result<WeightMap> {
    let mut weights = WeightMap::new();
    for (raw_key, value) in raw_weights {
        let key = normalize_muse_weight_key(&raw_key);
        if weights.contains_key(&key) {
            return Err(anyhow::anyhow!(
                "Muse Glimmer checkpoint keys {raw_key:?} and another source both normalize to {key:?}"
            ));
        }
        weights.insert(key, value);
    }
    Ok(weights)
}

pub(crate) fn read_muse_weight_inventory_from_index(
    model_path: &Path,
) -> Result<MuseWeightInventory> {
    let index_path = model_path.join("model.safetensors.index.json");
    let raw = std::fs::read_to_string(&index_path)
        .map_err(|err| anyhow::anyhow!("Failed to read {}: {err}", index_path.display()))?;
    let index: Value = serde_json::from_str(&raw)
        .map_err(|err| anyhow::anyhow!("Failed to parse {}: {err}", index_path.display()))?;
    let weight_map = index
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("Muse Glimmer safetensors index has no weight_map"))?;

    let mut inventory = MuseWeightInventory {
        language_model: 0,
        vision_tower: 0,
        vision_adapter: 0,
        vision_projection: 0,
        lm_head: 0,
        total: 0,
    };
    for key in weight_map.keys() {
        let root = classify_muse_weight_key(key)
            .ok_or_else(|| anyhow::anyhow!("Unknown Muse Glimmer checkpoint weight root: {key}"))?;
        inventory.increment(root);
    }
    inventory.ensure_complete()?;
    Ok(inventory)
}

fn ensure_supported_muse_vlm_config(config: &MuseGlimmerConfig) -> Result<()> {
    config.validate().map_err(anyhow::Error::msg)?;
    if config.vision_config.patch_temporal != 2 {
        return Err(anyhow::anyhow!(
            "Muse Glimmer VLM supports patch_temporal 2 only, got {}; other video temporal layouts are not supported",
            config.vision_config.patch_temporal
        ));
    }
    if config.vision_config.merge_size != 2 {
        return Err(anyhow::anyhow!(
            "Muse Glimmer VLM supports only the published 2x2 visual token merge"
        ));
    }
    Ok(())
}

pub(crate) fn ensure_supported_muse_weight_map(
    weights: &WeightMap,
    config: &MuseGlimmerConfig,
) -> Result<()> {
    let mut scale_count = 0usize;
    for key in weights.keys() {
        let sidecar_suffix = [".scales", ".biases", ".global_scale"]
            .into_iter()
            .find(|suffix| key.ends_with(suffix));
        let Some(suffix) = sidecar_suffix else {
            continue;
        };
        // Only the Glimmer 1.5 release packs its vision tower (issue #4130).
        let packed_tower = config.text_config.numerics.is_glimmer_1_5()
            && crate::loading::muse_glimmer_vision_packed::is_packed_tower_sidecar(key);
        if !key.starts_with(&format!("{MUSE_GLIMMER_LANGUAGE_ROOT}."))
            && !key.starts_with(&format!("{MUSE_GLIMMER_LM_HEAD_ROOT}."))
            && !key.starts_with(&format!("{MUSE_GLIMMER_VISION_ADAPTER_ROOT}."))
            && !key.starts_with(&format!("{MUSE_GLIMMER_VISION_PROJECTION_ROOT}."))
            && !packed_tower
        {
            return Err(anyhow::anyhow!(
                "Muse Glimmer supports quantized text and vision-fusion weights only; found unsupported vision-tower sidecar {key}"
            ));
        }
        if config.text_config.quantization.is_none() {
            return Err(anyhow::anyhow!(
                "Muse Glimmer checkpoint contains quantization sidecar {key}, but config.json declares no quantization contract"
            ));
        }
        if suffix == ".global_scale" {
            return Err(anyhow::anyhow!(
                "Muse Glimmer pinned affine-Q4 layout does not support global-scale sidecar {key}"
            ));
        }
        let prefix = key.strip_suffix(suffix).unwrap_or(key);
        if !weights.contains_key(&format!("{prefix}.weight")) {
            return Err(anyhow::anyhow!(
                "Muse Glimmer quantization sidecar {key} has no matching {prefix}.weight"
            ));
        }
        if suffix == ".scales" {
            scale_count += 1;
            if !weights.contains_key(&format!("{prefix}.biases")) {
                return Err(anyhow::anyhow!(
                    "Muse Glimmer affine quantization sidecar {key} has no matching {prefix}.biases"
                ));
            }
        } else if !weights.contains_key(&format!("{prefix}.scales")) {
            return Err(anyhow::anyhow!(
                "Muse Glimmer quantization sidecar {key} has no matching {prefix}.scales"
            ));
        }
    }
    if config.text_config.quantization.is_some() && scale_count == 0 {
        return Err(anyhow::anyhow!(
            "Muse Glimmer config.json declares quantization, but the checkpoint contains no supported .scales tensors"
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "vlm_muse_glimmer_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "vlm_muse_glimmer_15_parity_tests.rs"]
mod glimmer_15_parity_tests;

#[cfg(test)]
#[path = "vlm_muse_glimmer_10_video_parity_tests.rs"]
mod glimmer_10_video_parity_tests;

#[cfg(test)]
#[path = "vlm_muse_glimmer_text_load_tests.rs"]
mod text_load_tests;
