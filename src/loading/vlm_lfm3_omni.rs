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
// Derived from mlx-vlm's LFM3-Omni (MIT project); see NOTICE.

//! LFM3-Omni (`lfm3_omni`) loader.
//!
//! Layout: the LFM3-VL vision tower and projector (`vision_tower.*`,
//! `multi_modal_projector.*`) plus LFM3-Audio's modules (`language_model.*`,
//! `audio_tower.*`, `audio_projector.*`, `depth_decoder.*`,
//! `codebook_embedding.*`) and the unchanged `audio_tokenizer/` codec. Raw HF
//! exports name the audio encoder `audio_encoder.*`; the composed sanitize chain
//! in [`crate::models::lfm3_omni`] renames it.
//!
//! A LiquidAI `d1-Omni` decision checkpoint shares `model_type: lfm3_omni` but
//! declares `D1Model`; it is refused here before any weight is read, reusing
//! the LFM3-VL helper.
//!
//! Used by: `loading::try_load_vlm_model_from_dir`.

use anyhow::{Result, bail};
use std::path::Path;

use super::{load_vlm_weights_common, read_sanitized_vlm_config};
use crate::LoadedModel;
use crate::models;
use crate::vision;

/// Load an LFM3-Omni checkpoint.
pub(crate) fn load_lfm3_omni(model_path: &Path) -> Result<LoadedModel> {
    load_lfm3_omni_stack(model_path, false)
}

/// Load an LFM3-Omni checkpoint for the decision loader.
///
/// `LiquidAI/d1-Omni-2B` shares `model_type: lfm3_omni` and is refused by the
/// generation loader. The decision path reads the same vision tower, audio
/// encoder and text backbone; only the `D1Model` refusal is skipped.
///
/// Used by: `crate::decision::d1_lfm3`.
pub(crate) fn load_lfm3_omni_decision(model_path: &Path) -> Result<LoadedModel> {
    load_lfm3_omni_stack(model_path, true)
}

fn load_lfm3_omni_stack(model_path: &Path, allow_d1: bool) -> Result<LoadedModel> {
    let (config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    if !allow_d1 && crate::loading::is_lfm3_d1_config(&full_config) {
        bail!(
            "{} is a LiquidAI d1 decision checkpoint; it does not generate text",
            model_path.display()
        );
    }
    crate::loading::validate_lfm3_vl_quantization(&full_config).map_err(anyhow::Error::msg)?;
    let config = models::Lfm3OmniConfig::parse(&config_str).map_err(anyhow::Error::msg)?;

    // The log-mel front end is fixed in code: a processor_config.json that
    // describes a different transform is refused, naming the keys.
    let processor_config = read_json_file(&model_path.join("processor_config.json"))?;
    vision::processors::lfm3_omni::validate_processor_config(processor_config.as_ref())
        .map_err(anyhow::Error::msg)?;

    let mut weights = load_vlm_weights_common(model_path, None)?;
    let hardware = mlxcel_core::hardware::get_hardware();
    if hardware.is_apple_silicon() {
        let had_bf16 = models::convert_bf16_weights_with_keep(&mut weights, |key| {
            key.ends_with(".scales") || key.ends_with(".biases")
        });
        if had_bf16 {
            models::warn_bf16_precision();
        }
    }
    let model = models::Lfm3OmniModel::from_weights(config, weights, model_path.to_path_buf())
        .map_err(|error| anyhow::anyhow!("Failed to load LFM3-Omni: {error}"))?;
    let processor = build_processor(&model, processor_config.as_ref())?;
    Ok(LoadedModel::Lfm3Omni(model.with_processor(processor)))
}

/// Build the LFM3-Omni processor from the released `processor_config.json`
/// bounds and video sampling settings.
fn build_processor(
    model: &models::Lfm3OmniModel,
    processor_config: Option<&serde_json::Value>,
) -> Result<vision::processors::lfm3_omni::Lfm3OmniProcessor> {
    use vision::processors::lfm3_omni::Lfm3OmniProcessor;
    use vision::processors::lfm3_vl::{Lfm3VlProcessor, Lfm3VlVideoConfig};

    let config = &model.config.vision;
    let patch_size = usize::try_from(config.patch_size)
        .map_err(|_| anyhow::anyhow!("LFM3-Omni patch_size must be positive"))?;
    let temporal_patch_size = usize::try_from(config.temporal_patch_size)
        .map_err(|_| anyhow::anyhow!("LFM3-Omni temporal_patch_size must be positive"))?;
    let merge_size = usize::try_from(config.spatial_merge_size)
        .map_err(|_| anyhow::anyhow!("LFM3-Omni spatial_merge_size must be positive"))?;

    let image = processor_config.and_then(|config| config.get("image_processor"));
    let (image_min, image_max) = pixel_bounds(image, (65_536, 16_777_216));
    let mut video = Lfm3VlVideoConfig::default();
    if let Some(sidecar) = processor_config.and_then(|config| config.get("video_processor")) {
        if let Some(fps) = sidecar.get("fps").and_then(serde_json::Value::as_f64) {
            video.fps = fps;
        }
        if let Some(frames) = sidecar
            .get("min_frames")
            .and_then(serde_json::Value::as_u64)
        {
            video.min_frames = usize::try_from(frames).unwrap_or(video.min_frames);
        }
        if let Some(frames) = sidecar
            .get("max_frames")
            .and_then(serde_json::Value::as_u64)
        {
            video.max_frames = usize::try_from(frames).unwrap_or(video.max_frames);
        }
        let (min, max) = pixel_bounds(Some(sidecar), (video.min_pixels, video.max_pixels));
        video.min_pixels = min;
        video.max_pixels = max;
    }
    video
        .validate()
        .map_err(|error| anyhow::anyhow!("LFM3-Omni video config: {error}"))?;

    let vl = Lfm3VlProcessor::new(
        patch_size,
        temporal_patch_size,
        merge_size,
        image_min,
        image_max,
        video,
    );
    Ok(Lfm3OmniProcessor::new(vl))
}

fn pixel_bounds(sidecar: Option<&serde_json::Value>, fallback: (usize, usize)) -> (usize, usize) {
    let Some(sidecar) = sidecar else {
        return fallback;
    };
    let size = sidecar.get("size");
    let min = size
        .and_then(|size| size.get("shortest_edge"))
        .and_then(serde_json::Value::as_u64)
        .or_else(|| {
            sidecar
                .get("min_pixels")
                .and_then(serde_json::Value::as_u64)
        });
    let max = size
        .and_then(|size| size.get("longest_edge"))
        .and_then(serde_json::Value::as_u64)
        .or_else(|| {
            sidecar
                .get("max_pixels")
                .and_then(serde_json::Value::as_u64)
        });
    (
        min.and_then(|value| usize::try_from(value).ok())
            .unwrap_or(fallback.0),
        max.and_then(|value| usize::try_from(value).ok())
            .unwrap_or(fallback.1),
    )
}

fn read_json_file(path: &Path) -> Result<Option<serde_json::Value>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(serde_json::from_str(&text).map_err(|error| {
            anyhow::anyhow!("Failed to parse {}: {error}", path.display())
        })?)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(anyhow::anyhow!(
            "Failed to read {}: {error}",
            path.display()
        )),
    }
}
