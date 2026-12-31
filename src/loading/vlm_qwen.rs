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

//! Qwen-VL family loaders.
//!
//! Families:
//! - Qwen2-VL
//! - Qwen2.5-VL
//! - Qwen3-VL / Qwen3-VL-MoE
//! - Qwen3.5-VL / Qwen3.5-VL-MoE
//!
//! This file centralizes Qwen-specific token defaults, quantization inheritance,
//! and weight-key remapping so the generic VLM router does not need to know
//! about Qwen family details.

use anyhow::Result;
#[cfg(feature = "xla-iree")]
use image::imageops::FilterType;
use mlxcel_core::weights::WeightMap;
use std::path::Path;

use crate::LoadedModel;
use crate::models;
#[cfg(feature = "xla-iree")]
use crate::multimodal::host_preprocessor::{
    HostPreprocessorError, Qwen2VlIreeHostPreprocessor, Qwen3VlIreeHostPreprocessor,
};
use crate::vision;

#[cfg(feature = "xla-iree")]
use super::load_vlm_weights_common_filtered_canonical;
use super::qwen3_vision::load_qwen3_vl_vision_encoder;
use super::{
    Qwen35VlmVariant, QwenVisionTokenIds, inherit_qwen_text_quantization,
    inherit_qwen_vision_quantization, load_vlm_weights_common, load_vlm_weights_common_filtered,
    parse_required_vlm_subconfig, parse_vlm_config, qwen_vl_processor, qwen_vl_processor_with_norm,
    qwen_vl_token_ids, qwen35_vl_token_ids, read_sanitized_vlm_config, remap_qwen3_vl_weights,
    strip_language_model_prefix, wrap_qwen35_vlm,
};

/// Vision config for a checkpoint loaded with no vision tower (#1367): the
/// `vision_config` object when the file still carries one, with the one field
/// the structs require (`hidden_size`) filled in. Only the processor geometry
/// (`patch_size`, `spatial_merge_size`, ...) is read from it, so a missing or
/// empty block falls back to the family defaults.
pub(super) fn text_only_vision_config<T: serde::de::DeserializeOwned>(
    full_config: &serde_json::Value,
    label: &str,
) -> Result<T> {
    let mut value = full_config
        .get("vision_config")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    if let Some(map) = value.as_object_mut() {
        map.entry("hidden_size").or_insert(serde_json::json!(0));
    }
    serde_json::from_value(value).map_err(|e| anyhow::anyhow!("Failed to parse {label}: {e}"))
}

/// `full_config` with `vision_config.in_chans` dropped when `in_channels` is
/// also present, else `full_config` itself.
///
/// A `transformers` re-export (NVIDIA's ModelOpt checkpoints among them)
/// writes both `in_channels` and its older name `in_chans`. The Qwen vision
/// structs take either through a serde alias, and serde rejects the pair as a
/// duplicate field. One name alone is left as it is.
///
/// Used by: [`qwen_vision_config`] and the Qwen2-VL / Qwen2.5-VL IREE host
/// preprocessor loaders
fn without_duplicate_in_chans(
    full_config: &serde_json::Value,
) -> std::borrow::Cow<'_, serde_json::Value> {
    let has_both = full_config.get("vision_config").is_some_and(|vision| {
        vision.get("in_channels").is_some() && vision.get("in_chans").is_some()
    });
    if !has_both {
        return std::borrow::Cow::Borrowed(full_config);
    }
    let mut config = full_config.clone();
    if let Some(vision) = config
        .get_mut("vision_config")
        .and_then(serde_json::Value::as_object_mut)
    {
        vision.remove("in_chans");
    }
    std::borrow::Cow::Owned(config)
}

/// Parse the vision config when a tower is being loaded, else the text-only
/// stand-in of [`text_only_vision_config`].
fn qwen_vision_config<T: serde::de::DeserializeOwned>(
    full_config: &serde_json::Value,
    has_vision: bool,
    label: &str,
) -> Result<T> {
    let full_config = without_duplicate_in_chans(full_config);
    let full_config = full_config.as_ref();
    if has_vision {
        parse_required_vlm_subconfig(full_config, "vision_config", label)
    } else {
        text_only_vision_config(full_config, label)
    }
}

/// Load the vision tower unless the checkpoint is text-only.
fn load_qwen_vision_encoder<E>(
    has_vision: bool,
    build: impl FnOnce() -> Result<E>,
) -> Result<Option<E>> {
    if has_vision {
        build().map(Some)
    } else {
        Ok(None)
    }
}

/// Load a Qwen2-VL model (custom ViT + Qwen2 language model with MRoPE)
pub(crate) fn load_qwen2_vl(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::qwen2_vl::{Qwen2VLVisionConfig, Qwen2VLVisionEncoder};

    let (config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let has_vision = models::vlm_has_vision(&full_config, model_path);

    // Text config is at root level for Qwen2-VL (not inside text_config sub-object)
    let text_config: models::qwen2_vl::Qwen2VLConfig =
        parse_vlm_config(&config_str, "Qwen2VL text config")?;

    // Vision config is in vision_config sub-object
    let mut vision_config: Qwen2VLVisionConfig =
        qwen_vision_config(&full_config, has_vision, "Qwen2VL vision config")?;

    inherit_qwen_vision_quantization(&mut vision_config, &full_config);

    let mut weights = strip_language_model_prefix(load_vlm_weights_common(model_path, None)?);

    // Sanitize tied embeddings
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    // Build text model
    let text_model = models::Qwen2VLModel::from_weights(&weights, &text_config)
        .map_err(|e| anyhow::anyhow!("Failed to load Qwen2VL text model: {}", e))?;

    // Build vision encoder
    let vision_encoder = load_qwen_vision_encoder(has_vision, || {
        Qwen2VLVisionEncoder::from_weights(&weights, &vision_config, "vision_tower")
            .map_err(|e| anyhow::anyhow!("Failed to load Qwen2VL vision encoder: {}", e))
    })?;

    // Build image processor
    let processor = qwen_vl_processor(model_path, &vision_config)?;

    // Get token IDs from config
    let token_ids = qwen_vl_token_ids(
        &full_config,
        QwenVisionTokenIds {
            image_token_id: 151655,
            video_token_id: 151656,
            vision_start_token_id: 151652,
        },
    )?;

    let vlm = vision::Qwen2VLModel {
        text_model,
        vision_encoder,
        text_only_path: (!has_vision).then(|| model_path.display().to_string()),
        processor,
        image_token_id: token_ids.image_token_id,
        video_token_id: token_ids.video_token_id,
        vision_start_token_id: token_ids.vision_start_token_id,
        spatial_merge_size: vision_config.spatial_merge_size,
    };

    Ok(LoadedModel::Qwen2VL(vlm))
}

/// Load only Qwen2-VL host patch preprocessing and the text embedding table;
/// the complete vision tower and merger are resident in IREE.
#[cfg(feature = "xla-iree")]
pub(crate) fn load_qwen2_vl_iree_host_preprocessor(
    model_path: &Path,
    device: &str,
) -> Result<Qwen2VlIreeHostPreprocessor, HostPreprocessorError> {
    use mlxcel_core::layers::UnifiedEmbedding;
    use vision::encoders::qwen2_vl::Qwen2VLVisionConfig;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)
        .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    if full_config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        != Some("qwen2_vl")
    {
        return Err(HostPreprocessorError::FamilyMismatch {
            actual: full_config
                .get("model_type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("<missing>")
                .to_string(),
        });
    }
    if !full_config
        .get("vision_config")
        .is_some_and(serde_json::Value::is_object)
    {
        return Err(HostPreprocessorError::FamilyMismatch {
            actual: "unqualified qwen2_vl config without vision_config".to_string(),
        });
    }
    let mut vision_config: Qwen2VLVisionConfig = parse_required_vlm_subconfig(
        without_duplicate_in_chans(&full_config).as_ref(),
        "vision_config",
        "Qwen2VL vision config",
    )
    .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    inherit_qwen_vision_quantization(&mut vision_config, &full_config);
    let weights = load_vlm_weights_common_filtered_canonical(model_path, |name| {
        let canonical = name.strip_prefix("language_model.").unwrap_or(name);
        canonical.starts_with("model.embed_tokens.")
    })
    .map(strip_language_model_prefix)
    .map_err(|error| HostPreprocessorError::WeightLoad(error.to_string()))?;
    let quant_group_size = full_config
        .get("quantization")
        .and_then(|value| value.get("group_size"))
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(0) as i32;
    let quant_bits = full_config
        .get("quantization")
        .and_then(|value| value.get("bits"))
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(0) as i32;
    let text_embeddings = UnifiedEmbedding::from_weights(
        &weights,
        "model.embed_tokens",
        quant_group_size,
        quant_bits,
    )
    .map_err(|error| {
        HostPreprocessorError::WeightLoad(format!(
            "missing or invalid Qwen2-VL text embedding table: {error}"
        ))
    })?;
    let hidden_size = full_config
        .get("hidden_size")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|&value| value > 0)
        .ok_or_else(|| {
            HostPreprocessorError::InvalidConfig(
                "Qwen2-VL hidden_size must be a positive integer".to_string(),
            )
        })?;
    let max_sequence_len = full_config
        .get("max_position_embeddings")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|&value| value > 0)
        .ok_or_else(|| {
            HostPreprocessorError::InvalidConfig(
                "Qwen2-VL max_position_embeddings must be a positive integer".to_string(),
            )
        })?;
    let token_ids = qwen_vl_token_ids(
        &full_config,
        QwenVisionTokenIds {
            image_token_id: 151655,
            video_token_id: 151656,
            vision_start_token_id: 151652,
        },
    )
    .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    let processor = qwen_vl_processor(model_path, &vision_config)
        .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    let projector = mlxcel_xla::IreeQwen2VlProjector::load(model_path, device)
        .map_err(HostPreprocessorError::Iree)?;
    Qwen2VlIreeHostPreprocessor::from_parts(
        processor,
        text_embeddings,
        projector,
        token_ids.image_token_id,
        token_ids.video_token_id,
        token_ids.vision_start_token_id,
        vision_config.spatial_merge_size,
        hidden_size,
        max_sequence_len,
        device.to_string(),
    )
}

/// Rewrite one raw-HuggingFace Qwen2.5-VL weight key into the names this tree
/// loads the model under.
///
/// A `transformers` export of Qwen2.5-VL names the vision tower `visual.*`
/// (older exports) or `model.visual.*` (the nested layout newer exports use,
/// which pairs it with `model.language_model.*`), while the encoder here reads
/// `vision_tower.*` and the decoder reads `model.*`. mlx-community conversions
/// already carry both target names, so every rule below misses on them and the
/// map comes back unchanged.
///
/// `lm_head.*` and `vision_tower.merger.*` are deliberately untouched: the head
/// is already at its final name, and the merger is inside the tower that the
/// `visual.` rule renames as a whole.
fn rewrite_qwen2_5_vl_native_key(key: &str) -> String {
    if let Some(rest) = key.strip_prefix("model.visual.") {
        format!("vision_tower.{rest}")
    } else if let Some(rest) = key.strip_prefix("model.language_model.") {
        format!("model.{rest}")
    } else if let Some(rest) = key.strip_prefix("visual.") {
        format!("vision_tower.{rest}")
    } else {
        key.to_string()
    }
}

/// Apply [`rewrite_qwen2_5_vl_native_key`] to a whole weight map. A no-op on an
/// mlx-community conversion.
fn remap_qwen2_5_vl_native_keys(raw_weights: WeightMap) -> WeightMap {
    let mut weights = WeightMap::new();
    for (key, value) in raw_weights {
        weights.insert(rewrite_qwen2_5_vl_native_key(&key), value);
    }
    weights
}

/// Bring a Qwen2.5-VL checkpoint's weights to the names and formats the
/// loader reads: the native-key remap, the tied embedding, and for an NVIDIA
/// ModelOpt NVFP4 export the repack of each `{weight, weight_scale,
/// weight_scale_2}` triplet to MLX native NVFP4, as the text-only and Qwen3.5
/// VLM routes do. Without the repack the packed `uint8` codes reach the
/// linear loaders as they are.
///
/// Returns the weights and whether the checkpoint was a ModelOpt NVFP4 one
/// (declared in `quantization_config` or in `hf_quant_config.json`), so the
/// caller can give the text config that layout.
fn prepare_qwen2_5_vl_weights(
    raw_weights: WeightMap,
    full_config: &serde_json::Value,
    model_path: &Path,
) -> Result<(WeightMap, bool)> {
    let mut weights = remap_qwen2_5_vl_native_keys(strip_language_model_prefix(raw_weights));
    models::sanitize_tied_embeddings(&mut weights, full_config);
    let modelopt_nvfp4 = models::is_modelopt_nvfp4_text_checkpoint(Some(full_config), model_path);
    if modelopt_nvfp4 {
        models::sanitize_modelopt_nvfp4_weights(&mut weights, Some(full_config))
            .map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    Ok((weights, modelopt_nvfp4))
}

/// Load the Qwen2.5-VL processor and text embedding table while keeping its
/// windowed vision tower and merger resident in IREE.
#[cfg(feature = "xla-iree")]
pub(crate) fn load_qwen2_5_vl_iree_host_preprocessor(
    model_path: &Path,
    device: &str,
) -> Result<Qwen2VlIreeHostPreprocessor, HostPreprocessorError> {
    use mlxcel_core::layers::UnifiedEmbedding;
    use vision::encoders::qwen2_5_vl::Qwen25VLVisionConfig;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)
        .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    if full_config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        != Some("qwen2_5_vl")
    {
        return Err(HostPreprocessorError::FamilyMismatch {
            actual: full_config
                .get("model_type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("<missing>")
                .to_string(),
        });
    }
    let mut vision_config: Qwen25VLVisionConfig = parse_required_vlm_subconfig(
        without_duplicate_in_chans(&full_config).as_ref(),
        "vision_config",
        "Qwen2.5VL vision config",
    )
    .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    inherit_qwen_vision_quantization(&mut vision_config, &full_config);
    let weights = load_vlm_weights_common_filtered_canonical(model_path, |name| {
        let canonical = name.strip_prefix("language_model.").unwrap_or(name);
        canonical.starts_with("model.embed_tokens.")
    })
    .map(strip_language_model_prefix)
    .map_err(|error| HostPreprocessorError::WeightLoad(error.to_string()))?;
    let quant_group_size = full_config
        .get("quantization")
        .and_then(|value| value.get("group_size"))
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(0) as i32;
    let quant_bits = full_config
        .get("quantization")
        .and_then(|value| value.get("bits"))
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(0) as i32;
    let text_embeddings = UnifiedEmbedding::from_weights(
        &weights,
        "model.embed_tokens",
        quant_group_size,
        quant_bits,
    )
    .map_err(|error| {
        HostPreprocessorError::WeightLoad(format!(
            "missing or invalid Qwen2.5-VL text embedding table: {error}"
        ))
    })?;
    let hidden_size = full_config
        .get("hidden_size")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|&value| value > 0)
        .ok_or_else(|| {
            HostPreprocessorError::InvalidConfig(
                "Qwen2.5-VL hidden_size must be a positive integer".to_string(),
            )
        })?;
    let max_sequence_len = full_config
        .get("max_position_embeddings")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|&value| value > 0)
        .ok_or_else(|| {
            HostPreprocessorError::InvalidConfig(
                "Qwen2.5-VL max_position_embeddings must be a positive integer".to_string(),
            )
        })?;
    let token_ids = qwen_vl_token_ids(
        &full_config,
        QwenVisionTokenIds {
            image_token_id: 151655,
            video_token_id: 151656,
            vision_start_token_id: 151652,
        },
    )
    .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    let processor = qwen_vl_processor(model_path, &vision_config)
        .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    let projector = mlxcel_xla::IreeQwen2VlProjector::load(model_path, device)
        .map_err(HostPreprocessorError::Iree)?;
    Qwen2VlIreeHostPreprocessor::from_parts(
        processor,
        text_embeddings,
        projector,
        token_ids.image_token_id,
        token_ids.video_token_id,
        token_ids.vision_start_token_id,
        vision_config.spatial_merge_size,
        hidden_size,
        max_sequence_len,
        device.to_string(),
    )
}

/// Load only Qwen3-VL image patch preprocessing and the dense text embedding
/// table. The full vision tower and all DeepStack mergers remain resident in
/// IREE; MoE checkpoints are deliberately rejected by the runtime config.
#[cfg(feature = "xla-iree")]
pub(crate) fn load_qwen3_vl_iree_host_preprocessor(
    model_path: &Path,
    device: &str,
) -> Result<Qwen3VlIreeHostPreprocessor, HostPreprocessorError> {
    use mlxcel_core::layers::UnifiedEmbedding;
    use vision::encoders::qwen3_vl::Qwen3VLVisionConfig;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)
        .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    if full_config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        != Some("qwen3_vl")
    {
        return Err(HostPreprocessorError::FamilyMismatch {
            actual: full_config
                .get("model_type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("<missing>")
                .to_string(),
        });
    }
    let text_config = full_config
        .get("text_config")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| {
            HostPreprocessorError::InvalidConfig(
                "Qwen3-VL text_config must be an object".to_string(),
            )
        })?;
    if text_config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        != Some("qwen3_vl_text")
    {
        return Err(HostPreprocessorError::FamilyMismatch {
            actual: text_config
                .get("model_type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("<missing>")
                .to_string(),
        });
    }
    let mut vision_config: Qwen3VLVisionConfig =
        parse_required_vlm_subconfig(&full_config, "vision_config", "Qwen3VL vision config")
            .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    inherit_qwen_vision_quantization(&mut vision_config, &full_config);
    let weights = load_vlm_weights_common_filtered_canonical(model_path, |name| {
        name.starts_with("language_model.model.embed_tokens.")
            || name.starts_with("model.language_model.embed_tokens.")
    })
    .map(|weights| remap_qwen3_vl_weights(weights, false))
    .map_err(|error| HostPreprocessorError::WeightLoad(error.to_string()))?;
    let quant_group_size = full_config
        .get("quantization")
        .and_then(|value| value.get("group_size"))
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(0) as i32;
    let quant_bits = full_config
        .get("quantization")
        .and_then(|value| value.get("bits"))
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(0) as i32;
    let text_embeddings = UnifiedEmbedding::from_weights(
        &weights,
        "model.embed_tokens",
        quant_group_size,
        quant_bits,
    )
    .map_err(|error| {
        HostPreprocessorError::WeightLoad(format!(
            "missing or invalid Qwen3-VL text embedding table: {error}"
        ))
    })?;
    let positive_text_field = |field: &str| {
        text_config
            .get(field)
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .filter(|&value| value > 0)
            .ok_or_else(|| {
                HostPreprocessorError::InvalidConfig(format!(
                    "Qwen3-VL text_config.{field} must be a positive integer"
                ))
            })
    };
    let hidden_size = positive_text_field("hidden_size")?;
    let max_sequence_len = positive_text_field("max_position_embeddings")?;
    let token_ids = qwen_vl_token_ids(
        &full_config,
        QwenVisionTokenIds {
            image_token_id: 151655,
            video_token_id: 151656,
            vision_start_token_id: 151652,
        },
    )
    .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    // The IREE vision artifact was validated against HF's bicubic resize at the
    // checkpoint's own bounds, so require both explicitly before building the
    // processor; the eager loader applies the same policy through the shared
    // helper, which keeps the two backends on one image grid (#3290).
    let processor_policy = load_qwen3_vl_processor_policy(model_path)?;
    let processor =
        qwen_vl_processor_with_norm(model_path, &vision_config, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            .map_err(|error| HostPreprocessorError::InvalidConfig(error.to_string()))?;
    debug_assert_eq!(
        (processor.min_pixels, processor.max_pixels),
        (processor_policy.min_pixels, processor_policy.max_pixels)
    );
    debug_assert_eq!(processor.resize_filter(), FilterType::CatmullRom);
    let projector = mlxcel_xla::IreeQwen3VlProjector::load(model_path, device)
        .map_err(HostPreprocessorError::Iree)?;
    Qwen3VlIreeHostPreprocessor::from_parts(
        processor,
        text_embeddings,
        projector,
        token_ids.image_token_id,
        token_ids.video_token_id,
        token_ids.vision_start_token_id,
        vision_config.spatial_merge_size,
        hidden_size,
        max_sequence_len,
        device.to_string(),
    )
}

#[cfg(feature = "xla-iree")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Qwen3VlProcessorPolicy {
    min_pixels: usize,
    max_pixels: usize,
}

#[cfg(feature = "xla-iree")]
fn load_qwen3_vl_processor_policy(
    model_path: &Path,
) -> Result<Qwen3VlProcessorPolicy, HostPreprocessorError> {
    let policy = super::qwen_image_policy::QwenImageResizePolicy::read(model_path)
        .map_err(HostPreprocessorError::InvalidConfig)?;
    let (Some(min_pixels), Some(max_pixels)) = (policy.min_pixels, policy.max_pixels) else {
        return Err(HostPreprocessorError::InvalidConfig(
            "Qwen3-VL preprocessor_config.json requires size.shortest_edge/min_pixels and \
             size.longest_edge/max_pixels"
                .to_string(),
        ));
    };
    match policy.resample {
        Some(super::qwen_image_policy::PIL_BICUBIC) => {}
        Some(other) => {
            return Err(HostPreprocessorError::InvalidConfig(format!(
                "Qwen3-VL IREE vision requires PIL BICUBIC resample=3, got {other}"
            )));
        }
        None => {
            return Err(HostPreprocessorError::InvalidConfig(
                "Qwen3-VL preprocessor_config.json resample must be integer 3 (PIL BICUBIC)"
                    .to_string(),
            ));
        }
    }
    Ok(Qwen3VlProcessorPolicy {
        min_pixels,
        max_pixels,
    })
}

#[cfg(all(test, feature = "xla-iree"))]
mod qwen3_vl_iree_processor_policy_tests {
    use super::{Qwen3VlProcessorPolicy, load_qwen3_vl_processor_policy};

    fn write_policy(value: serde_json::Value) -> tempfile::TempDir {
        let model = tempfile::tempdir().unwrap();
        std::fs::write(
            model.path().join("preprocessor_config.json"),
            serde_json::to_vec(&value).unwrap(),
        )
        .unwrap();
        model
    }

    #[test]
    fn reads_canonical_size_bounds_and_bicubic_resampler() {
        let model = write_policy(serde_json::json!({
            "size": {
                "shortest_edge": 65_536,
                "longest_edge": 16_777_216
            },
            "resample": 3
        }));
        assert_eq!(
            load_qwen3_vl_processor_policy(model.path()).unwrap(),
            Qwen3VlProcessorPolicy {
                min_pixels: 65_536,
                max_pixels: 16_777_216,
            }
        );
    }

    #[test]
    fn accepts_explicit_legacy_pixel_bound_keys() {
        let model = write_policy(serde_json::json!({
            "min_pixels": 65_536,
            "max_pixels": 16_777_216,
            "resample": 3
        }));
        assert_eq!(
            load_qwen3_vl_processor_policy(model.path()).unwrap(),
            Qwen3VlProcessorPolicy {
                min_pixels: 65_536,
                max_pixels: 16_777_216,
            }
        );
    }

    #[test]
    fn missing_or_malformed_policy_fails_closed() {
        let missing = write_policy(serde_json::json!({"resample": 3}));
        assert!(
            load_qwen3_vl_processor_policy(missing.path())
                .unwrap_err()
                .to_string()
                .contains("shortest_edge")
        );

        let malformed = write_policy(serde_json::json!({
            "size": {
                "shortest_edge": "65536",
                "longest_edge": 16_777_216
            },
            "min_pixels": 65_536,
            "resample": 3
        }));
        assert!(
            load_qwen3_vl_processor_policy(malformed.path())
                .unwrap_err()
                .to_string()
                .contains("positive integer")
        );

        let wrong_resampler = write_policy(serde_json::json!({
            "size": {
                "shortest_edge": 65_536,
                "longest_edge": 16_777_216
            },
            "resample": 1
        }));
        assert!(
            load_qwen3_vl_processor_policy(wrong_resampler.path())
                .unwrap_err()
                .to_string()
                .contains("BICUBIC")
        );
    }
}

/// Load a Qwen2.5-VL model (windowed ViT + Qwen2 language model with MRoPE)
pub(crate) fn load_qwen2_5_vl(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::qwen2_5_vl::{
        Qwen25VLVisionConfig, Qwen25VLVisionEncoder, normalize_patch_embed_layout,
    };

    let (config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let has_vision = models::vlm_has_vision(&full_config, model_path);

    let mut text_config: models::qwen2_vl::Qwen2VLConfig =
        parse_vlm_config(&config_str, "Qwen2.5VL text config")?;

    let mut vision_config: Qwen25VLVisionConfig =
        qwen_vision_config(&full_config, has_vision, "Qwen2.5VL vision config")?;

    inherit_qwen_vision_quantization(&mut vision_config, &full_config);

    let (mut weights, modelopt_nvfp4) = prepare_qwen2_5_vl_weights(
        load_vlm_weights_common(model_path, None)?,
        &full_config,
        model_path,
    )?;
    if modelopt_nvfp4 {
        text_config.declare_modelopt_nvfp4_layout();
    }
    // A raw `transformers` export keeps `Conv3d`'s native filter layout, which
    // the encoder would reshape without complaint and then read scrambled.
    if normalize_patch_embed_layout(&mut weights, "vision_tower", vision_config.in_channels) {
        tracing::debug!(
            "Qwen2.5-VL: converted patch_embed.proj.weight from the PyTorch Conv3d layout"
        );
    }

    let text_model = models::Qwen2VLModel::from_weights(&weights, &text_config)
        .map_err(|e| anyhow::anyhow!("Failed to load Qwen2.5VL text model: {}", e))?;

    let vision_encoder = load_qwen_vision_encoder(has_vision, || {
        Qwen25VLVisionEncoder::from_weights(&weights, &vision_config, "vision_tower")
            .map_err(|e| anyhow::anyhow!("Failed to load Qwen2.5VL vision encoder: {}", e))
    })?;

    let processor = qwen_vl_processor(model_path, &vision_config)?;
    let token_ids = qwen_vl_token_ids(
        &full_config,
        QwenVisionTokenIds {
            image_token_id: 151655,
            video_token_id: 151656,
            vision_start_token_id: 151652,
        },
    )?;

    let vlm = vision::Qwen25VLModel {
        text_model,
        vision_encoder,
        text_only_path: (!has_vision).then(|| model_path.display().to_string()),
        processor,
        image_token_id: token_ids.image_token_id,
        video_token_id: token_ids.video_token_id,
        vision_start_token_id: token_ids.vision_start_token_id,
        spatial_merge_size: vision_config.spatial_merge_size,
        video_tokens_per_second: vision_config.tokens_per_second,
    };

    Ok(LoadedModel::Qwen25VL(vlm))
}

/// Bring a dense Qwen3-VL checkpoint's weights to the names and formats the
/// loader reads: the key remap, the tied embedding, and for an NVFP4 export
/// from NVIDIA ModelOpt or compressed-tensors (llm-compressor) the repack of
/// each quantized linear to MLX native NVFP4, as the text-only, Qwen3.5 VLM
/// and Qwen2.5-VL routes do. Without the repack the text model does not find
/// a compressed-tensors export's `weight` at all, and reads a ModelOpt
/// export's packed codes as they are.
///
/// Returns the weights and whether the checkpoint was such an export, so the
/// caller can give the text config that layout.
///
/// Only the language model may be quantized this way. The vision tower loads
/// with the MLX `quantization` block's layout, which these exports do not
/// have, so one with packed vision linears is refused here by name.
fn prepare_qwen3_vl_weights(
    raw_weights: WeightMap,
    full_config: &serde_json::Value,
    model_path: &Path,
) -> Result<(WeightMap, bool)> {
    let mut weights = remap_qwen3_vl_weights(raw_weights, false);
    models::sanitize_tied_embeddings(&mut weights, full_config);
    let external_nvfp4 = models::is_modelopt_nvfp4_text_checkpoint(Some(full_config), model_path);
    if external_nvfp4 {
        let packed_vision_linear = weights
            .keys()
            .filter(|key| key.starts_with("vision_tower."))
            .filter(|key| key.ends_with(".weight_packed") || key.ends_with(".weight_scale_2"))
            .min();
        if let Some(key) = packed_vision_linear {
            anyhow::bail!(
                "Qwen3-VL: this NVFP4 export also quantizes the vision tower ({key}), which \
                 this loader does not support; only the language model may be NVFP4"
            );
        }
        models::sanitize_modelopt_nvfp4_weights(&mut weights, Some(full_config))
            .map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    Ok((weights, external_nvfp4))
}

/// Load a Qwen3-VL model (ViT + interleaved MRoPE + DeepStack)
pub(crate) fn load_qwen3_vl(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::qwen3_vl::Qwen3VLVisionConfig;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let has_vision = models::vlm_has_vision(&full_config, model_path);

    let mut text_config: models::qwen3_vl::Qwen3VLConfig =
        parse_required_vlm_subconfig(&full_config, "text_config", "Qwen3VL text config")?;
    inherit_qwen_text_quantization(&mut text_config, &full_config);

    let mut vision_config: Qwen3VLVisionConfig =
        qwen_vision_config(&full_config, has_vision, "Qwen3VL vision config")?;
    inherit_qwen_vision_quantization(&mut vision_config, &full_config);

    let (mut weights, external_nvfp4) = prepare_qwen3_vl_weights(
        load_vlm_weights_common(model_path, None)?,
        &full_config,
        model_path,
    )?;
    if external_nvfp4 {
        text_config.declare_modelopt_nvfp4_layout();
    }

    let text_model = models::Qwen3VLModel::from_weights(&weights, &text_config)
        .map_err(|e| anyhow::anyhow!("Failed to load Qwen3VL text model: {}", e))?;

    let vision_encoder = load_qwen_vision_encoder(has_vision, || {
        load_qwen3_vl_vision_encoder(&mut weights, &vision_config, "vision_tower")
            .map_err(|e| anyhow::anyhow!("Failed to load Qwen3VL vision encoder: {}", e))
    })?;

    let processor =
        qwen_vl_processor_with_norm(model_path, &vision_config, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])?;
    let token_ids = qwen_vl_token_ids(
        &full_config,
        QwenVisionTokenIds {
            image_token_id: 151655,
            video_token_id: 151656,
            vision_start_token_id: 151652,
        },
    )?;

    let vlm = vision::Qwen3VLModel {
        text_model,
        vision_encoder,
        text_only_path: (!has_vision).then(|| model_path.display().to_string()),
        processor,
        image_token_id: token_ids.image_token_id,
        video_token_id: token_ids.video_token_id,
        vision_start_token_id: token_ids.vision_start_token_id,
        spatial_merge_size: vision_config.spatial_merge_size,
    };

    Ok(LoadedModel::Qwen3VL(vlm))
}

pub(crate) fn load_qwen3_vl_moe(model_path: &Path) -> Result<LoadedModel> {
    crate::models::switch_layers::with_owned_stack_cache(
        |materialized| load_qwen3_vl_moe_tracked(model_path, materialized),
        anyhow::Error::msg,
    )
}

fn load_qwen3_vl_moe_tracked(model_path: &Path, materialized: &mut bool) -> Result<LoadedModel> {
    use vision::encoders::qwen3_vl::Qwen3VLVisionConfig;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let has_vision = models::vlm_has_vision(&full_config, model_path);

    let mut text_config: models::qwen3_vl_moe::Qwen3VLMoeConfig =
        parse_required_vlm_subconfig(&full_config, "text_config", "Qwen3VLMoe text config")?;
    inherit_qwen_text_quantization(&mut text_config, &full_config);

    let mut vision_config: Qwen3VLVisionConfig =
        qwen_vision_config(&full_config, has_vision, "Qwen3VLMoe vision config")?;
    inherit_qwen_vision_quantization(&mut vision_config, &full_config);

    let mut weights = remap_qwen3_vl_weights(load_vlm_weights_common(model_path, None)?, true);
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    let text_model = crate::models::switch_layers::stack_experts_in_range(
        &mut weights,
        0..text_config.num_hidden_layers,
        Some(text_config.num_experts),
    )
    .and_then(|stacked| {
        *materialized = stacked;
        models::Qwen3VLMoeModel::from_weights(&weights, &text_config)
    })
    .map_err(|e| anyhow::anyhow!("Failed to load Qwen3VLMoe text model: {}", e))?;

    let vision_encoder = load_qwen_vision_encoder(has_vision, || {
        load_qwen3_vl_vision_encoder(&mut weights, &vision_config, "vision_tower")
            .map_err(|e| anyhow::anyhow!("Failed to load Qwen3VLMoe vision encoder: {}", e))
    })?;

    let processor =
        qwen_vl_processor_with_norm(model_path, &vision_config, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])?;
    let token_ids = qwen_vl_token_ids(
        &full_config,
        QwenVisionTokenIds {
            image_token_id: 151655,
            video_token_id: 151656,
            vision_start_token_id: 151652,
        },
    )?;

    let vlm = vision::Qwen3VLMoeModel {
        text_model,
        vision_encoder,
        text_only_path: (!has_vision).then(|| model_path.display().to_string()),
        processor,
        image_token_id: token_ids.image_token_id,
        video_token_id: token_ids.video_token_id,
        vision_start_token_id: token_ids.vision_start_token_id,
        spatial_merge_size: vision_config.spatial_merge_size,
    };

    Ok(LoadedModel::Qwen3VLMoe(vlm))
}

/// Load a Qwen3.5 VLM (Qwen3-VL vision encoder + Qwen3.5 hybrid text backbone)
pub(crate) fn load_qwen3_5_vlm(model_path: &Path) -> Result<LoadedModel> {
    load_qwen3_5_vlm_with_variant(model_path, Qwen35VlmVariant::Dense)
}

/// Load a Qwen3.5 MoE VLM (Qwen3-VL vision encoder + Qwen3.5 MoE hybrid text backbone)
pub(crate) fn load_qwen3_5_moe_vlm(model_path: &Path) -> Result<LoadedModel> {
    load_qwen3_5_vlm_with_variant(model_path, Qwen35VlmVariant::Moe)
}

/// Load SenseNova-Loop (`sensenova_loop`, #3217): the Qwen3.5 VLM steps, plus
/// the validated execution plan and the mHC routers installed on the text
/// model, wrapped as [`LoadedModel::SenseNovaLoopVLM`].
pub(crate) fn load_sensenova_loop_vlm(model_path: &Path) -> Result<LoadedModel> {
    load_qwen3_5_vlm_with_variant(model_path, Qwen35VlmVariant::SenseNovaLoop)
}

/// Split a Qwen3.5 VLM checkpoint into the text model's weights and the vision
/// tower's, each under its own key names, and repack a ModelOpt NVFP4 export's
/// text weights.
///
/// ModelOpt stores each quantized linear as a `{weight, weight_scale,
/// weight_scale_2}` triplet. The text-only loader repacks them inside
/// `load_text_weights`; this route reads the checkpoint itself, so the same
/// repack has to run here, or the packed `uint8` planes reach the model as
/// dense weights. It runs on the split map: the keys then carry the text
/// model's own names, and the vision tower, which ModelOpt leaves unquantized,
/// has no triplets.
///
/// Used by: [`load_qwen3_5_vlm_with_variant`]
pub(super) fn split_qwen3_5_vlm_weights(
    raw_weights: WeightMap,
    full_config: &serde_json::Value,
    model_path: &Path,
) -> Result<(WeightMap, WeightMap)> {
    let mut text_weights = WeightMap::new();
    let mut vision_weights = WeightMap::new();

    for (key, value) in raw_weights {
        if key.starts_with("model.language_model.") || key.starts_with("language_model.model.") {
            let new_key = key
                .replace("model.language_model.", "model.")
                .replace("language_model.model.", "model.");
            text_weights.insert(new_key, value);
        } else if key.starts_with("model.visual.") {
            let new_key = key.replacen("model.visual.", "vision_tower.", 1);
            vision_weights.insert(new_key, value);
        } else if key.starts_with("vision_tower.") {
            vision_weights.insert(key, value);
        } else if key.starts_with("language_model.lm_head.") {
            let new_key = key.replacen("language_model.", "", 1);
            text_weights.insert(new_key, value);
        } else if key.starts_with("lm_head.") || key.starts_with("model.") {
            text_weights.insert(key, value);
        }
    }

    if models::is_modelopt_nvfp4_text_checkpoint(Some(full_config), model_path) {
        models::sanitize_modelopt_nvfp4_weights(&mut text_weights, Some(full_config))
            .map_err(|error| anyhow::anyhow!("{error}"))?;
    }

    Ok((text_weights, vision_weights))
}

fn load_qwen3_5_vlm_with_variant(
    model_path: &Path,
    variant: Qwen35VlmVariant,
) -> Result<LoadedModel> {
    crate::models::switch_layers::with_owned_stack_cache(
        |materialized| load_qwen3_5_vlm_with_variant_tracked(model_path, variant, materialized),
        anyhow::Error::msg,
    )
}

fn load_qwen3_5_vlm_with_variant_tracked(
    model_path: &Path,
    variant: Qwen35VlmVariant,
    materialized: &mut bool,
) -> Result<LoadedModel> {
    use vision::encoders::qwen3_vl::Qwen3VLVisionConfig;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    models::qwen3_5::validate_qwen35_wrapper_config(&full_config)?;
    // SenseNova-Loop: refuse an invalid loop or router declaration before any
    // weight is read.
    let loop_plan = match variant {
        Qwen35VlmVariant::SenseNovaLoop => Some(
            models::sensenova_loop::parse_loop_plan(&full_config)
                .map_err(|error| anyhow::anyhow!("{error}"))?,
        ),
        Qwen35VlmVariant::Dense | Qwen35VlmVariant::Moe => None,
    };

    let mut vision_config: Qwen3VLVisionConfig =
        parse_required_vlm_subconfig(&full_config, "vision_config", "Qwen3.5 vision config")?;
    inherit_qwen_vision_quantization(&mut vision_config, &full_config);

    // FP8 releases declare no `quantization` block and ship raw E4M3 bytes:
    // the vendor layout pairs them with one bf16 inverse scale per 128x128
    // block, compressed-tensors with a per-channel or per-block
    // `.weight_scale`. Reconstruct and requantize them to MLX-native mxfp8
    // before the weight map is split, so the sidecars are still paired with
    // their tensors and the vision tower (which the released checkpoints leave
    // unconverted) simply has none to consume.
    let fp8 = models::fp8_checkpoint_quantization(&full_config)
        .map_err(|error| anyhow::anyhow!("{error}"))?;

    let raw_weights = load_vlm_weights_common(model_path, None)?;
    let raw_weights = models::requantize_fp8_weights(raw_weights, fp8)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let (mut text_weights, mut vision_weights) =
        split_qwen3_5_vlm_weights(raw_weights, &full_config, model_path)?;
    if loop_plan.is_some() {
        models::sensenova_loop::prepare_text_weights(&mut text_weights)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
    }

    let mut text_config_val = full_config
        .get("text_config")
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("Missing text_config in config.json"))?;

    if text_config_val.get("quantization").is_none() && full_config.get("quantization").is_some() {
        super::require_object_mut(&mut text_config_val, "Qwen3.5 text_config")?.insert(
            "quantization".to_string(),
            full_config["quantization"].clone(),
        );
    }

    if let Some(detected) = fp8 {
        models::merge_fp8_quantization(&mut text_config_val, detected)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    // An NVFP4 export has no `quantization` block either;
    // `split_qwen3_5_vlm_weights` above repacked its text linears.
    models::merge_modelopt_nvfp4_quantization(&mut text_config_val, &full_config, Some(model_path))
        .map_err(|error| anyhow::anyhow!("{error}"))?;

    // A Prism Hadamard pack declares its rotated-module manifest at the top
    // level. Parse and validate it before the text config so the pack's tied
    // output is reflected in the parsed config; the staged scope then covers
    // exactly the text model construction below.
    let hadamard = mlxcel_core::hadamard::manifest_from_config(&full_config)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    if hadamard.is_some() {
        let tied_output = full_config
            .get("tied_output")
            .and_then(|value| value.as_bool())
            == Some(true);
        let object = super::require_object_mut(&mut text_config_val, "Qwen3.5 text_config")?;
        if tied_output {
            object.insert(
                "tie_word_embeddings".to_string(),
                serde_json::Value::Bool(true),
            );
        } else if !object.contains_key("tie_word_embeddings")
            && let Some(tie) = full_config.get("tie_word_embeddings")
        {
            object.insert("tie_word_embeddings".to_string(), tie.clone());
        }
    }

    let text_config: models::qwen3_5::Qwen35Config = serde_json::from_value(text_config_val)
        .map_err(|e| anyhow::anyhow!("Failed to parse Qwen3.5 text config: {}", e))?;
    text_config.validate_supported()?;

    let mut text_model = models::qwen3_5::with_text_weights_tracked(text_weights, &text_config, materialized, |text_weights| {
    models::sanitize_tied_embeddings(text_weights, &full_config);

    let mut text_model = models::Qwen35Model::from_weights_with_hadamard(
        text_weights,
        &text_config,
        hadamard.as_ref(),
    )
    .map_err(|e| format!("Failed to load Qwen3.5 text model: {}", e))?;
    if let Some(plan) = &loop_plan {
        text_model
            .install_loop(plan, text_weights)?;
        tracing::info!(
            "[SenseNova Loop] {} visits over {} layers ({} full-attention KV slots), mHC {}",
            plan.plan.len(),
            text_config.num_hidden_layers,
            plan.full_attention_visits(),
            plan.mhc.map_or("off".to_string(), |mhc| format!(
                "layers {}..{} x{} streams",
                mhc.start, mhc.end, mhc.streams
            )),
        );
    }

        Ok(text_model)
    }).map_err(anyhow::Error::msg)?;

    let mrope_section = text_config
        .rope_parameters
        .as_ref()
        .and_then(|rp| rp.get("mrope_section"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_i64().map(|i| i as i32))
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| vec![11, 11, 10]);
    let rope_theta = text_config
        .rope_parameters
        .as_ref()
        .and_then(|rp| rp.get("rope_theta"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(10000000.0);
    let rope_dims = text_config.rope_dims() as usize;
    text_model.set_mrope(mrope_section, rope_theta, rope_dims);

    let vision_encoder =
        load_qwen3_vl_vision_encoder(&mut vision_weights, &vision_config, "vision_tower")
            .map_err(|e| anyhow::anyhow!("Failed to load Qwen3.5 vision encoder: {}", e))?;

    let processor =
        qwen_vl_processor_with_norm(model_path, &vision_config, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])?;
    let token_ids = qwen35_vl_token_ids(&full_config, text_config.vocab_size)?;

    let vlm = vision::Qwen35VLModel {
        text_model,
        vision_encoder,
        processor,
        image_token_id: token_ids.image_token_id,
        video_token_id: token_ids.video_token_id,
        vision_start_token_id: token_ids.vision_start_token_id,
        spatial_merge_size: vision_config.spatial_merge_size,
    };

    Ok(wrap_qwen35_vlm(vlm, variant))
}

/// Remap raw GLM-4V (`Glm4vForConditionalGeneration`) weight keys to the
/// mlxcel layout: `model.visual.*` -> `vision_tower.*`,
/// `model.language_model.*` -> `model.*`, `lm_head.*` unchanged.
fn remap_glm4v_weights(
    raw_weights: mlxcel_core::weights::WeightMap,
) -> mlxcel_core::weights::WeightMap {
    let mut weights = mlxcel_core::weights::WeightMap::new();
    for (key, value) in raw_weights {
        let new_key = if let Some(rest) = key.strip_prefix("model.visual.") {
            format!("vision_tower.{}", rest)
        } else if let Some(rest) = key.strip_prefix("visual.") {
            format!("vision_tower.{}", rest)
        } else if let Some(rest) = key.strip_prefix("model.language_model.") {
            format!("model.{}", rest)
        } else if let Some(rest) = key.strip_prefix("language_model.model.") {
            format!("model.{}", rest)
        } else if let Some(rest) = key.strip_prefix("language_model.lm_head.") {
            format!("lm_head.{}", rest)
        } else {
            key
        };
        weights.insert(new_key, value);
    }
    weights
}

/// Load a GLM-4V model (GLM-4V ViT + GLM-4 text backbone with sectioned MRoPE).
pub(crate) fn load_glm4v(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::glm4v::{Glm4vVisionConfig, Glm4vVisionEncoder};

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;

    let mut text_config: models::glm4v::Glm4vTextConfig =
        parse_required_vlm_subconfig(&full_config, "text_config", "GLM-4V text config")?;
    inherit_qwen_text_quantization(&mut text_config, &full_config);

    let mut vision_config: Glm4vVisionConfig =
        parse_required_vlm_subconfig(&full_config, "vision_config", "GLM-4V vision config")?;
    inherit_qwen_vision_quantization(&mut vision_config, &full_config);

    let mut weights = remap_glm4v_weights(load_vlm_weights_common(model_path, None)?);
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    let text_model = models::Glm4vTextModel::from_weights(&weights, &text_config)
        .map_err(|e| anyhow::anyhow!("Failed to load GLM-4V text model: {}", e))?;

    let vision_encoder = Glm4vVisionEncoder::from_weights(&weights, &vision_config, "vision_tower")
        .map_err(|e| anyhow::anyhow!("Failed to load GLM-4V vision encoder: {}", e))?;

    let processor = qwen_vl_processor(model_path, &vision_config)?;
    let token_ids = qwen_vl_token_ids(
        &full_config,
        QwenVisionTokenIds {
            image_token_id: 151363,
            video_token_id: 151364,
            vision_start_token_id: 151339,
        },
    )?;

    let vlm = vision::Glm4vModel {
        text_model,
        vision_encoder,
        processor,
        image_token_id: token_ids.image_token_id,
        video_token_id: token_ids.video_token_id,
        vision_start_token_id: token_ids.vision_start_token_id,
        spatial_merge_size: vision_config.spatial_merge_size,
    };

    Ok(LoadedModel::Glm4v(vlm))
}

/// Drop text decoder layers whose index is `>= num_hidden_layers` (the
/// multi-token-prediction / next-n block). GLM-OCR ships a
/// `num_nextn_predict_layers: 1` MTP block at `model.layers.{num_hidden_layers}.*`
/// that inference never runs; dropping it keeps any layer-count logic honest and
/// avoids leaking unused tensors. Published mlx conversions may have dropped it
/// already, in which case this is a no-op.
fn drop_extra_text_layers(weights: &mut mlxcel_core::weights::WeightMap, num_hidden_layers: usize) {
    let to_remove: Vec<String> = weights
        .keys()
        .filter(|k| {
            k.strip_prefix("model.layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|idx| idx.parse::<usize>().ok())
                .is_some_and(|idx| idx >= num_hidden_layers)
        })
        .cloned()
        .collect();
    for k in to_remove {
        weights.remove(&k);
    }
}

/// Lift GLM-OCR's `rope_parameters.mrope_section` into `rope_scaling`, the
/// field `Glm4vTextConfig` deserializes it from, also when a `rope_scaling`
/// object already exists. GLM-OCR nests it under `rope_parameters` (not
/// `rope_scaling`), so feeding the config through unchanged silently yields the
/// wrong sections. The top-level `partial_rotary_factor` and `rope_theta` come
/// from the shared transformers 5 lift (#2443).
fn normalize_glm_ocr_rope(text_config: &mut serde_json::Value) -> Result<()> {
    // Lift before `rope_scaling` is filled below: a config that has one of its
    // own keeps its flat base over the nested one.
    mlxcel_core::rope_parameters::lift_rope_parameters(text_config);
    let obj = super::require_object_mut(text_config, "GLM-OCR text_config")?;
    let Some(rp) = obj.get("rope_parameters").cloned() else {
        return Ok(());
    };
    if let Some(section) = rp.get("mrope_section").cloned() {
        let rs = obj
            .entry("rope_scaling".to_string())
            .or_insert_with(|| serde_json::json!({}));
        if let Some(rs_obj) = rs.as_object_mut() {
            rs_obj.insert("mrope_section".to_string(), section);
        }
    }
    Ok(())
}

/// Load a GLM-OCR model (GLM-OCR ViT + GLM-4 text backbone, full-width MRoPE).
pub(crate) fn load_glm_ocr(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::glm_ocr::GlmOcrVisionEncoder;
    use vision::encoders::glm4v::Glm4vVisionConfig;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;

    // Text config: lift `rope_parameters`, then reuse the GLM-4V text backbone.
    let mut text_config_val = full_config
        .get("text_config")
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("Missing text_config in config.json"))?;
    normalize_glm_ocr_rope(&mut text_config_val)?;

    let mut text_config: models::glm4v::Glm4vTextConfig =
        serde_json::from_value(text_config_val)
            .map_err(|e| anyhow::anyhow!("Failed to parse GLM-OCR text config: {}", e))?;
    inherit_qwen_text_quantization(&mut text_config, &full_config);

    let mut vision_config: Glm4vVisionConfig =
        parse_required_vlm_subconfig(&full_config, "vision_config", "GLM-OCR vision config")?;
    inherit_qwen_vision_quantization(&mut vision_config, &full_config);

    // Remap raw keys (`model.visual.*` -> `vision_tower.*`,
    // `model.language_model.*` -> `model.*`), then drop the MTP layer.
    let mut weights = remap_glm4v_weights(load_vlm_weights_common(model_path, None)?);
    drop_extra_text_layers(&mut weights, text_config.num_hidden_layers);
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    let text_model = models::Glm4vTextModel::from_weights(&weights, &text_config)
        .map_err(|e| anyhow::anyhow!("Failed to load GLM-OCR text model: {}", e))?;

    let vision_encoder =
        GlmOcrVisionEncoder::from_weights(&weights, &vision_config, "vision_tower")
            .map_err(|e| anyhow::anyhow!("Failed to load GLM-OCR vision encoder: {}", e))?;

    // OCR pixel bounds (preprocessor_config `size` = shortest/longest edge).
    let mut processor = qwen_vl_processor(model_path, &vision_config)?;
    processor.min_pixels = 12544;
    processor.max_pixels = 9633792;

    // GLM-OCR names its start/end tokens `image_start_token_id` /
    // `image_end_token_id` (defaults 59256 / 59257), which are consecutive so the
    // `vision_end = vision_start + 1` insertion assumption still holds.
    let image_token_id = full_config
        .get("image_token_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(59280) as i32;
    let video_token_id = full_config
        .get("video_token_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(59281) as i32;
    let vision_start_token_id = full_config
        .get("image_start_token_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(59256) as i32;

    let vlm = vision::GlmOcrModel {
        text_model,
        vision_encoder,
        processor,
        image_token_id,
        video_token_id,
        vision_start_token_id,
        spatial_merge_size: vision_config.spatial_merge_size,
    };

    Ok(LoadedModel::GlmOcr(vlm))
}

/// Extract the `mrope_section` from a GLM-4V MoE text config, checking both
/// `rope_scaling` and `rope_parameters`; defaults to `[64, 32, 32]`.
fn extract_glm4v_mrope_section(text_config: &serde_json::Value) -> Vec<i32> {
    for key in ["rope_scaling", "rope_parameters"] {
        if let Some(section) = text_config
            .get(key)
            .and_then(|rs| rs.get("mrope_section"))
            .and_then(|v| v.as_array())
        {
            let vals: Vec<i32> = section
                .iter()
                .filter_map(|v| v.as_i64().map(|i| i as i32))
                .collect();
            if !vals.is_empty() {
                return vals;
            }
        }
    }
    vec![64, 32, 32]
}

/// Extract EOS token ids from the top-level or text config; defaults to the
/// GLM-4V MoE end tokens.
fn extract_glm4v_eos_token_ids(
    full_config: &serde_json::Value,
    text_config: &serde_json::Value,
) -> Vec<i32> {
    for cfg in [full_config, text_config] {
        if let Some(eos) = cfg.get("eos_token_id") {
            if let Some(arr) = eos.as_array() {
                let vals: Vec<i32> = arr
                    .iter()
                    .filter_map(|v| v.as_i64().map(|i| i as i32))
                    .collect();
                if !vals.is_empty() {
                    return vals;
                }
            } else if let Some(single) = eos.as_i64() {
                return vec![single as i32];
            }
        }
    }
    vec![151329, 151336, 151338]
}

/// Load a GLM-4V MoE model (GLM-4V ViT + GLM-4 MoE text backbone with MRoPE).
pub(crate) fn load_glm4v_moe(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::glm4v::{Glm4vVisionConfig, Glm4vVisionEncoder};

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;

    // Text config: lift `rope_parameters` through the shared transformers 5
    // lift (#2443), default a still-missing `rope_theta` (required by the
    // GLM-4 MoE args) to 10000, and inherit top-level quantization, then reuse
    // the shared GLM-4 MoE args.
    let mut text_config_val = full_config
        .get("text_config")
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("Missing text_config in config.json"))?;
    models::rope_utils::lift_rope_parameters(&mut text_config_val);
    {
        let obj = super::require_object_mut(&mut text_config_val, "GLM-4V MoE text_config")?;
        if obj.get("rope_theta").and_then(|v| v.as_f64()).is_none() {
            obj.insert("rope_theta".to_string(), serde_json::json!(10000.0));
        }
        if obj.get("quantization_config").is_none()
            && obj.get("group_size").is_none()
            && let Some(q) = full_config.get("quantization")
        {
            obj.insert("quantization_config".to_string(), q.clone());
        }
    }

    let args: models::glm4_moe::ModelArgs = serde_json::from_value(text_config_val.clone())
        .map_err(|e| anyhow::anyhow!("Failed to parse GLM-4V MoE text config: {}", e))?;
    let mrope_section = extract_glm4v_mrope_section(&text_config_val);
    let eos_token_ids = extract_glm4v_eos_token_ids(&full_config, &text_config_val);

    let mut vision_config: Glm4vVisionConfig =
        parse_required_vlm_subconfig(&full_config, "vision_config", "GLM-4V MoE vision config")?;
    inherit_qwen_vision_quantization(&mut vision_config, &full_config);

    let mut weights = remap_glm4v_weights(load_vlm_weights_common(model_path, None)?);
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    let text_model =
        models::Glm4vMoeTextModel::from_weights(&weights, &args, &mrope_section, eos_token_ids)
            .map_err(|e| anyhow::anyhow!("Failed to load GLM-4V MoE text model: {}", e))?;

    let vision_encoder = Glm4vVisionEncoder::from_weights(&weights, &vision_config, "vision_tower")
        .map_err(|e| anyhow::anyhow!("Failed to load GLM-4V MoE vision encoder: {}", e))?;

    let processor = qwen_vl_processor(model_path, &vision_config)?;
    let token_ids = qwen_vl_token_ids(
        &full_config,
        QwenVisionTokenIds {
            image_token_id: 151363,
            video_token_id: 151364,
            vision_start_token_id: 151339,
        },
    )?;

    let vlm = vision::Glm4vMoeModel {
        text_model,
        vision_encoder,
        processor,
        image_token_id: token_ids.image_token_id,
        video_token_id: token_ids.video_token_id,
        vision_start_token_id: token_ids.vision_start_token_id,
        spatial_merge_size: vision_config.spatial_merge_size,
    };

    Ok(LoadedModel::Glm4vMoe(vlm))
}

/// Load a Qwen3-Omni MoE thinker (`qwen3_omni_moe`, stage 1: text output from
/// text + image + audio inputs).
///
/// Verified against `mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit`: text
/// quantized 4-bit under `thinker.language_model.model.*` with pre-stacked
/// `switch_mlp` experts and an untied quantized `lm_head`; vision and audio
/// towers plain bf16 under `thinker.vision_tower.*` / `thinker.audio_tower.*`
/// with conv weights already channels-last. Raw exports instead ship
/// `thinker.model.*` / `thinker.visual.*`; both spellings are remapped. The
/// talker / code2wav speech stack (`talker.*`, `code2wav.*`) is dropped before
/// remap so its arrays are freed; its absence (thinker-only exports) is fine.
/// Speech output loads those prefixes separately and opt-in through
/// [`load_qwen3_omni_speech`], so this default path stays zero-cost.
/// Sub-configs live under `thinker_config`, as do the multimodal token ids.
pub(crate) fn load_qwen3_omni_moe(model_path: &Path) -> Result<LoadedModel> {
    crate::models::switch_layers::with_owned_stack_cache(
        |materialized| load_qwen3_omni_moe_tracked(model_path, materialized),
        anyhow::Error::msg,
    )
}

fn load_qwen3_omni_moe_tracked(model_path: &Path, materialized: &mut bool) -> Result<LoadedModel> {
    use vision::encoders::qwen3_vl::Qwen3VLVisionConfig;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let thinker = full_config
        .get("thinker_config")
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("Missing thinker_config in Qwen3-Omni config.json"))?;

    // Sub-configs carry explicit nulls (e.g. `num_position_embeddings: null`);
    // strip them so serde defaults apply.
    fn strip_nulls(value: &mut serde_json::Value) {
        if let Some(map) = value.as_object_mut() {
            map.retain(|_, v| !v.is_null());
            for v in map.values_mut() {
                strip_nulls(v);
            }
        }
    }
    let subconfig = |key: &str| -> Result<serde_json::Value> {
        let mut v = thinker
            .get(key)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Missing thinker_config.{key} in config.json"))?;
        strip_nulls(&mut v);
        // HF exports carry both `in_channels` and its alias `in_chans`;
        // serde rejects the pair as a duplicate field, so drop the alias.
        if let Some(map) = v.as_object_mut()
            && map.contains_key("in_channels")
        {
            map.remove("in_chans");
        }
        Ok(v)
    };

    let mut text_config: models::qwen3_vl_moe::Qwen3VLMoeConfig =
        serde_json::from_value(subconfig("text_config")?)
            .map_err(|e| anyhow::anyhow!("Failed to parse Qwen3-Omni text config: {}", e))?;
    inherit_qwen_text_quantization(&mut text_config, &full_config);

    let mut vision_config: Qwen3VLVisionConfig =
        serde_json::from_value(subconfig("vision_config")?)
            .map_err(|e| anyhow::anyhow!("Failed to parse Qwen3-Omni vision config: {}", e))?;
    inherit_qwen_vision_quantization(&mut vision_config, &full_config);

    let audio_config: crate::audio::qwen3_omni_moe::Qwen3OmniAudioConfig =
        serde_json::from_value(subconfig("audio_config")?)
            .map_err(|e| anyhow::anyhow!("Failed to parse Qwen3-Omni audio config: {}", e))?;

    // Drop the speech-output stack first so its arrays are freed, then remap
    // the thinker prefixes (converted and raw spellings).
    let raw_weights = load_vlm_weights_common(model_path, None)?;
    let mut weights = mlxcel_core::weights::WeightMap::new();
    for (key, value) in raw_weights {
        if is_qwen3_omni_speech_key(&key) {
            continue;
        }
        // The sinusoidal audio position table is computed at construction.
        if key.ends_with("audio_tower.positional_embedding") {
            continue;
        }
        let new_key = if let Some(rest) = key.strip_prefix("thinker.language_model.") {
            rest.to_string()
        } else if let Some(rest) = key.strip_prefix("thinker.vision_tower.") {
            format!("vision_tower.{rest}")
        } else if let Some(rest) = key.strip_prefix("thinker.visual.") {
            format!("vision_tower.{rest}")
        } else if let Some(rest) = key.strip_prefix("thinker.audio_tower.") {
            format!("audio_tower.{rest}")
        } else if let Some(rest) = key.strip_prefix("thinker.") {
            rest.to_string()
        } else {
            key
        };
        weights.insert(new_key, value);
    }
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    let text_model = crate::models::switch_layers::stack_experts_in_range(
        &mut weights,
        0..text_config.num_hidden_layers,
        Some(text_config.num_experts),
    )
    .and_then(|stacked| {
        *materialized = stacked;
        models::Qwen3VLMoeModel::from_weights(&weights, &text_config)
    })
    .map_err(|e| anyhow::anyhow!("Failed to load Qwen3-Omni text model: {}", e))?;

    let vision_encoder = load_qwen3_vl_vision_encoder(&mut weights, &vision_config, "vision_tower")
        .map_err(|e| anyhow::anyhow!("Failed to load Qwen3-Omni vision encoder: {}", e))?;

    let audio_encoder = crate::audio::qwen3_omni_moe::Qwen3OmniAudioEncoder::from_weights(
        &weights,
        &audio_config,
        "audio_tower",
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Qwen3-Omni audio tower: {}", e))?;

    let processor =
        qwen_vl_processor_with_norm(model_path, &vision_config, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])?;

    let id = |key: &str, default: i64| -> i32 {
        thinker.get(key).and_then(|v| v.as_i64()).unwrap_or(default) as i32
    };

    let vlm = vision::qwen3_omni_moe::Qwen3OmniMoeModel {
        text_model,
        vision_encoder,
        audio_encoder,
        processor,
        image_token_id: id("image_token_id", 151_655),
        video_token_id: id("video_token_id", 151_656),
        vision_start_token_id: id("vision_start_token_id", 151_652),
        audio_token_id: id("audio_token_id", 151_675),
        audio_start_token_id: id("audio_start_token_id", 151_669),
        audio_end_token_id: id("audio_end_token_id", 151_670),
        im_end_token_id: full_config
            .get("im_end_token_id")
            .and_then(|v| v.as_i64())
            .unwrap_or(151_645) as i32,
        spatial_merge_size: vision_config.spatial_merge_size,
    };

    Ok(LoadedModel::Qwen3OmniMoe(vlm))
}

/// Qwen3-Omni speech-output keys: dropped by the default thinker loader,
/// kept (exclusively) by the speech-bundle loader.
fn is_qwen3_omni_speech_key(key: &str) -> bool {
    key.starts_with("talker.") || key.starts_with("code2wav.")
}

/// Load the Qwen3-Omni speech-output stack (stage 2: `talker.*` + `code2wav.*`
/// plus `talker_config` / `code2wav_config` from the config.json root, and the
/// `talker_*` sampling defaults from generation_config.json when present).
///
/// Opt-in by design: [`load_qwen3_omni_moe`] keeps dropping these prefixes,
/// and the CLI calls this lazily only when `--output-audio` is passed, so
/// normal text/vision use pays zero extra memory. Verified against
/// `mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit`: the talker text stack,
/// projections, `codec_head`, and both embedding tables are 4-bit affine
/// quantized; the code predictor and all vocoder convolutions are plain bf16
/// (kept as-is per the quantized-model precision policy); conv weights ship
/// already in the MLX `(out, kernel, in)` layout.
pub fn load_qwen3_omni_speech(
    model_path: &Path,
) -> Result<crate::audio::qwen3_omni_moe::Qwen3OmniSpeech> {
    use crate::audio::qwen3_omni_moe::{Qwen3OmniSpeech, Qwen3OmniSpeechConfig};

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let generation_config = std::fs::read_to_string(model_path.join("generation_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
    let cfg = Qwen3OmniSpeechConfig::parse(&full_config, generation_config.as_ref())
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if !cfg.enable_audio_output {
        anyhow::bail!(
            "This Qwen3-Omni export sets enable_audio_output=false; it carries no usable speech stack"
        );
    }

    let weights = load_vlm_weights_common_filtered(model_path, None, is_qwen3_omni_speech_key)?;
    if weights.is_empty() {
        anyhow::bail!(
            "Checkpoint at {} carries no talker.* / code2wav.* weights (thinker-only export?)",
            model_path.display()
        );
    }

    Qwen3OmniSpeech::from_weights(&weights, cfg)
        .map_err(|e| anyhow::anyhow!("Failed to load Qwen3-Omni speech stack: {e}"))
}

#[cfg(test)]
#[path = "vlm_qwen_tests.rs"]
mod tests;

#[cfg(test)]
mod qwen3_omni_speech_loader_tests {
    use super::is_qwen3_omni_speech_key;

    /// The default thinker path drops exactly the keys the speech bundle
    /// keeps: the two loaders partition a checkpoint's key set.
    #[test]
    fn speech_key_filter_partitions_thinker_and_speech_weights() {
        let dummy = || mlxcel_core::from_slice_f32(&[0.0], &[1]);
        let mut raw = mlxcel_core::weights::WeightMap::new();
        for key in [
            "thinker.language_model.model.embed_tokens.weight",
            "thinker.audio_tower.conv2d1.weight",
            "talker.model.codec_embedding.weight",
            "talker.code_predictor.lm_head.0.weight",
            "code2wav.decoder.0.conv.weight",
            "code2wav.pre_transformer.norm.weight",
        ] {
            raw.insert(key.to_string(), dummy());
        }

        let thinker_keys: Vec<&str> = raw
            .keys()
            .map(String::as_str)
            .filter(|k| !is_qwen3_omni_speech_key(k))
            .collect();
        let speech_keys: Vec<&str> = raw
            .keys()
            .map(String::as_str)
            .filter(|k| is_qwen3_omni_speech_key(k))
            .collect();

        assert_eq!(thinker_keys.len(), 2);
        assert!(thinker_keys.iter().all(|k| k.starts_with("thinker.")));
        assert_eq!(speech_keys.len(), 4);
        assert!(
            speech_keys
                .iter()
                .all(|k| k.starts_with("talker.") || k.starts_with("code2wav."))
        );
        assert_eq!(thinker_keys.len() + speech_keys.len(), raw.len());
    }
}

#[cfg(test)]
mod glm_ocr_loader_tests {
    use super::{drop_extra_text_layers, normalize_glm_ocr_rope};
    use crate::models::glm4v::Glm4vTextConfig;

    #[test]
    fn normalize_lifts_rope_parameters_into_config_fields() {
        // GLM-OCR nests everything under `rope_parameters` with no top-level
        // `rope_scaling` / `partial_rotary_factor` / `rope_theta`.
        let mut cfg = serde_json::json!({
            "model_type": "glm_ocr_text",
            "hidden_size": 1536,
            "num_hidden_layers": 16,
            "intermediate_size": 4608,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "vocab_size": 59392,
            "head_dim": 128,
            "rms_norm_eps": 1e-05,
            "eos_token_id": [59246, 59253],
            "rope_parameters": {
                "rope_type": "default",
                "mrope_section": [16, 24, 24],
                "partial_rotary_factor": 1.0,
                "rope_theta": 10000
            }
        });
        normalize_glm_ocr_rope(&mut cfg).unwrap();
        let parsed: Glm4vTextConfig = serde_json::from_value(cfg).unwrap();
        assert_eq!(parsed.partial_rotary_factor, 1.0);
        assert_eq!(parsed.rope_theta, 10000.0);
        assert_eq!(
            parsed.rope_scaling.as_ref().unwrap().mrope_section,
            vec![16, 24, 24]
        );
        assert_eq!(parsed.eos_token_id, Some(vec![59246, 59253]));
    }

    /// The injected `rope_scaling` must not make the flat base win (#4245).
    #[test]
    fn normalize_lets_the_nested_base_win_over_a_flat_one() {
        let mut cfg = serde_json::json!({
            "hidden_size": 1536,
            "num_hidden_layers": 16,
            "intermediate_size": 4608,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "vocab_size": 59392,
            "partial_rotary_factor": 0.5,
            "rope_theta": 500000.0,
            "rope_parameters": {
                "rope_type": "default",
                "mrope_section": [16, 24, 24],
                "partial_rotary_factor": 1.0,
                "rope_theta": 10000.0
            }
        });
        normalize_glm_ocr_rope(&mut cfg).unwrap();
        let parsed: Glm4vTextConfig = serde_json::from_value(cfg).unwrap();
        assert_eq!(parsed.partial_rotary_factor, 1.0);
        assert_eq!(parsed.rope_theta, 10000.0);
        assert_eq!(parsed.rope_scaling.unwrap().mrope_section, [16, 24, 24]);
    }

    #[test]
    fn normalize_leaves_glm4v_style_config_untouched() {
        // A glm4v config carries `rope_scaling` and top-level scalars; with no
        // `rope_parameters` present, normalization is a no-op.
        let mut cfg = serde_json::json!({
            "hidden_size": 4096,
            "num_hidden_layers": 40,
            "intermediate_size": 13696,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "vocab_size": 151552,
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0,
            "rope_scaling": {"mrope_section": [8, 12, 12]}
        });
        normalize_glm_ocr_rope(&mut cfg).unwrap();
        let parsed: Glm4vTextConfig = serde_json::from_value(cfg).unwrap();
        assert_eq!(parsed.partial_rotary_factor, 0.5);
        assert_eq!(
            parsed.rope_scaling.as_ref().unwrap().mrope_section,
            vec![8, 12, 12]
        );
    }

    #[test]
    fn drop_extra_text_layers_removes_mtp_block() {
        let dummy = || mlxcel_core::from_slice_f32(&[0.0], &[1]);
        let mut weights = mlxcel_core::weights::WeightMap::new();
        for i in 0..16 {
            weights.insert(format!("model.layers.{i}.input_layernorm.weight"), dummy());
        }
        // Next-n prediction block at layer index 16 (num_hidden_layers = 16).
        weights.insert("model.layers.16.eh_proj.weight".to_string(), dummy());
        weights.insert(
            "model.layers.16.shared_head.head.weight".to_string(),
            dummy(),
        );
        weights.insert(
            "model.layers.16.input_layernorm.weight".to_string(),
            dummy(),
        );
        weights.insert("model.embed_tokens.weight".to_string(), dummy());

        drop_extra_text_layers(&mut weights, 16);

        assert!(!weights.keys().any(|k| k.starts_with("model.layers.16.")));
        assert!(weights.contains_key("model.layers.15.input_layernorm.weight"));
        assert!(weights.contains_key("model.embed_tokens.weight"));
        assert_eq!(
            weights
                .keys()
                .filter(|k| k.starts_with("model.layers."))
                .count(),
            16
        );
    }
}
