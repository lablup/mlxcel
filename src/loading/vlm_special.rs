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

//! Special-case VLM loaders that do not fit another family bucket.
//!
//! Families:
//! - Llama4 VLM
//! - MiniCPM-o
//! - Moondream3
//! - Phi4MM
//! - Phi4-SigLIP
//! - Phi3V
//! - Molmo2
//!
//! These architectures need custom config shaping or weight remapping that is
//! distinct from the LLaVA/Qwen/Gemma/SigLIP families, so they are grouped here.

use anyhow::Result;
use mlxcel_core::weights::WeightMap;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

use crate::LoadedModel;
use crate::models;
use crate::moondream2_prompt::Moondream2PromptStyle;
use crate::vision;

use super::{
    load_vlm_weights_common, parse_required_vlm_subconfig, parse_vlm_config,
    read_optional_model_json, read_sanitized_vlm_config,
};

fn phi3_vision_config() -> vision::config::VisionConfig {
    vision::config::VisionConfig {
        model_type: "phi3_v".to_string(),
        hidden_size: 1024,
        image_size: 336,
        intermediate_size: 4096,
        num_attention_heads: 16,
        num_hidden_layers: 24,
        num_channels: 3,
        patch_size: 14,
        layer_norm_eps: 1e-5,
        // The Phi-3-V / Phi-3.5-V remote code builds its CLIP ViT-L/14-336 with
        // `hidden_act="quick_gelu"` (`CLIP_VIT_LARGE_PATCH14_336_CONFIG`); erf
        // before #2548.
        hidden_act: vision::config::VisionHiddenActivation::QuickGelu,
    }
}

const PHI4_FUSED_TEXT_FIELDS: &[&str] = &[
    "vocab_size",
    "num_hidden_layers",
    "intermediate_size",
    "num_attention_heads",
    "rms_norm_eps",
    "hidden_size",
    "num_key_value_heads",
    "rope_theta",
    "rope_parameters",
    "rope_traditional",
    "partial_rotary_factor",
    "rope_scaling",
    "model_type",
    "quantization",
    "tie_word_embeddings",
    "max_position_embeddings",
];

fn parse_quantization_params(full_config: &Value) -> (i32, i32) {
    let group_size = full_config
        .get("quantization")
        .and_then(|value| value.get("group_size"))
        .and_then(|value| value.as_i64())
        .unwrap_or(0) as i32;
    let bits = full_config
        .get("quantization")
        .and_then(|value| value.get("bits"))
        .and_then(|value| value.as_i64())
        .unwrap_or(0) as i32;
    (group_size, bits)
}

fn moondream3_bits(full_config: &Value) -> i32 {
    full_config
        .get("quantization_config")
        .and_then(|value| value.get("bits"))
        .and_then(|value| value.as_i64())
        .map(|value| value as i32)
        .or_else(|| {
            full_config
                .get("quantization_config")
                .and_then(|value| value.get("quant_method"))
                .and_then(|value| value.as_str())
                .and_then(|method| method.strip_prefix("int"))
                .and_then(|bits| bits.parse::<i32>().ok())
        })
        .unwrap_or(4)
}

/// The affine `quantization` block an mlx-vlm conversion writes
/// (`{"group_size": 64, "bits": 4, "mode": "affine"}`), as `(group_size, bits)`.
fn moondream3_mlx_quantization(full_config: &Value) -> (Option<i32>, Option<i32>) {
    let block = full_config.get("quantization");
    let read = |key: &str| {
        block
            .and_then(|value| value.get(key))
            .and_then(Value::as_i64)
            .and_then(|value| i32::try_from(value).ok())
            .filter(|value| *value > 0)
    };
    (read("group_size"), read("bits"))
}

/// Group size for a text-side quantized linear: the original checkpoint's
/// `field` (`text_group_size` / `expert_group_size`), else the mlx-vlm
/// conversion's `quantization.group_size` (#2384), else 128.
fn moondream3_group_size(full_config: &Value, field: &str) -> i32 {
    full_config
        .get(field)
        .and_then(|value| value.as_i64())
        .map(|value| value as i32)
        .or_else(|| moondream3_mlx_quantization(full_config).0)
        .unwrap_or(128)
}

pub(super) fn moondream3_text_config_value(full_config: &Value) -> Value {
    let bits = moondream3_bits(full_config);
    serde_json::json!({
        "model_type": "moondream3",
        "dim": 2048,
        "ff_dim": 8192,
        "n_layers": 24,
        "vocab_size": 51200,
        "max_context": 4096,
        "n_heads": 32,
        "n_kv_heads": 32,
        "prefix_attn": 730,
        "group_size": moondream3_group_size(full_config, "text_group_size"),
        "bits": bits,
        "eos_token_id": 0,
        "moe": {
            "num_experts": 64,
            "start_layer": 4,
            "experts_per_token": 8,
            "expert_inner_dim": 1024,
            "expert_group_size": moondream3_group_size(full_config, "expert_group_size")
        }
    })
}

pub(super) fn moondream3_vision_config_value(full_config: &Value) -> Value {
    // The vision tower's linears are affine-quantized only in an mlx-vlm
    // conversion; take its group size and bits from `quantization` instead of
    // assuming 64 / 4 (#2384).
    let (group_size, bits) = moondream3_mlx_quantization(full_config);
    serde_json::json!({
        "quant_group_size": group_size.unwrap_or(64),
        "quant_bits": bits.unwrap_or(4),
        "enc_dim": 1152,
        "enc_patch_size": 14,
        "enc_n_layers": 27,
        "enc_ff_dim": 4304,
        "enc_n_heads": 16,
        "proj_out_dim": 2048,
        "crop_size": 378,
        "in_channels": 3,
        "max_crops": 12,
        "overlap_margin": 4,
        "proj_inner_dim": 8192
    })
}

/// Map a Moondream3 checkpoint key onto the names the text model and vision
/// tower read (`text.blocks.*`, `text.wte.weight`, `vision.blocks.*`).
///
/// Two layouts are accepted: the original one (`model.text.blocks.*`,
/// `model.text.wte`, `model.vision.blocks.*`) and the mlx-vlm quantized
/// conversion of Blaizzy/mlx-vlm#2301 (`text.model.blocks.*`,
/// `text.model.wte.*`, `text.model.post_ln.*`, `text.lm_head.*`,
/// `vision.encoder.*`, `vision.proj_mlp.*`). The rewrite is idempotent on
/// already-canonical keys. The region branch is dropped.
pub(super) fn rewrite_moondream3_weight_key(key: &str) -> Option<String> {
    let key = key.strip_prefix("model.").unwrap_or(key);
    if key.starts_with("region.") {
        return None;
    }
    let owned;
    let key = if let Some(rest) = key.strip_prefix("text.model.") {
        owned = format!("text.{rest}");
        owned.as_str()
    } else if let Some(rest) = key.strip_prefix("vision.encoder.") {
        owned = format!("vision.{rest}");
        owned.as_str()
    } else {
        key
    };
    if key == "text.wte" {
        Some("text.wte.weight".to_string())
    } else if let Some(prefix) = key.strip_suffix(".weight.packed") {
        Some(format!("{}.weight.packed", prefix))
    } else if let Some(prefix) = key.strip_suffix(".weight.scale") {
        Some(format!("{}.weight.scale", prefix))
    } else if let Some(prefix) = key.strip_suffix(".weight.zero_point") {
        Some(format!("{}.weight.zero_point", prefix))
    } else {
        Some(key.to_string())
    }
}

fn moondream3_qkv_dim(config: &models::moondream3::ModelArgs) -> i32 {
    let head_dim = (config.dim / config.n_heads) as i32;
    (config.n_heads as i32 + 2 * config.n_kv_heads as i32) * head_dim
}

fn moondream3_dense_weight_shape(
    prefix: &str,
    config: &models::moondream3::ModelArgs,
) -> Result<Vec<i32>> {
    if prefix.ends_with(".attn.qkv") {
        Ok(vec![moondream3_qkv_dim(config), config.dim as i32])
    } else if prefix.ends_with(".attn.proj") {
        Ok(vec![config.dim as i32, config.dim as i32])
    } else if prefix.ends_with(".mlp.fc1") {
        Ok(vec![config.ff_dim as i32, config.dim as i32])
    } else if prefix.ends_with(".mlp.fc2") {
        Ok(vec![config.dim as i32, config.ff_dim as i32])
    } else {
        Err(anyhow::anyhow!(
            "Unsupported Moondream3 dense packed weight prefix: {}",
            prefix
        ))
    }
}

fn moondream3_moe_weight_shape(
    prefix: &str,
    config: &models::moondream3::ModelArgs,
) -> Result<Vec<i32>> {
    let moe = config
        .moe
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Moondream3 MoE weight requires moe config"))?;
    let expert_count = moe.num_experts as i32;
    let dim = config.dim as i32;
    let expert_inner_dim = moe.expert_inner_dim as i32;

    if prefix.ends_with(".mlp.fc1") {
        Ok(vec![expert_count, expert_inner_dim * 2, dim])
    } else if prefix.ends_with(".mlp.fc2") {
        Ok(vec![expert_count, dim, expert_inner_dim])
    } else {
        Err(anyhow::anyhow!(
            "Unsupported Moondream3 MoE packed weight prefix: {}",
            prefix
        ))
    }
}

pub(super) fn dequantize_moondream3_weight(
    packed: &mlxcel_core::MlxArray,
    scale: &mlxcel_core::MlxArray,
    zero_point: &mlxcel_core::MlxArray,
    original_shape: &[i32],
) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let packed_shape = mlxcel_core::array_shape(packed);
    let packed_i32 = mlxcel_core::astype(packed, mlxcel_core::dtype::INT32);
    let high_shift = mlxcel_core::from_slice_i32(&[4], &[1]);
    let nibble_mask = mlxcel_core::from_slice_i32(&[0xF], &[1]);

    let high = mlxcel_core::right_shift(&packed_i32, &high_shift);
    let high = mlxcel_core::bitwise_and(&high, &nibble_mask);
    let low = mlxcel_core::bitwise_and(&packed_i32, &nibble_mask);

    let unpacked = if original_shape.len() == 2 {
        let combined = mlxcel_core::concatenate(&high, &low, 0);
        let reorder: Vec<i32> = (0..packed_shape[0])
            .flat_map(|idx| [idx, idx + packed_shape[0]])
            .collect();
        let reorder = mlxcel_core::from_slice_i32(&reorder, &[packed_shape[0] * 2]);
        mlxcel_core::take(&combined, &reorder, 0)
    } else {
        let combined = mlxcel_core::concatenate(&high, &low, 1);
        let reorder: Vec<i32> = (0..packed_shape[1])
            .flat_map(|idx| [idx, idx + packed_shape[1]])
            .collect();
        let reorder = mlxcel_core::from_slice_i32(&reorder, &[packed_shape[1] * 2]);
        mlxcel_core::take(&combined, &reorder, 1)
    };

    let unpacked = mlxcel_core::astype(&unpacked, mlxcel_core::dtype::FLOAT32);
    let centered = mlxcel_core::subtract(&unpacked, zero_point);
    let dequantized = mlxcel_core::multiply(&centered, scale);
    let dequantized = mlxcel_core::astype(&dequantized, mlxcel_core::dtype::BFLOAT16);
    mlxcel_core::reshape(&dequantized, original_shape)
}

fn remap_moondream3_weights(
    raw_weights: &WeightMap,
    text_config: &models::moondream3::ModelArgs,
) -> Result<WeightMap> {
    let mut weights = WeightMap::new();

    for (key, value) in raw_weights {
        let Some(new_key) = rewrite_moondream3_weight_key(key) else {
            continue;
        };

        if new_key.ends_with(".weight.packed")
            || new_key.ends_with(".weight.scale")
            || new_key.ends_with(".weight.zero_point")
        {
            continue;
        }

        weights.insert(new_key, mlxcel_core::copy(value));
    }

    for key in raw_weights.keys() {
        let Some(prefix) = key.strip_suffix(".weight.packed") else {
            continue;
        };
        let Some(new_prefix) = rewrite_moondream3_weight_key(prefix) else {
            continue;
        };

        let packed = raw_weights
            .get(&format!("{}.weight.packed", prefix))
            .ok_or_else(|| anyhow::anyhow!("Missing Moondream3 packed weight for {}", prefix))?;
        let scale = raw_weights
            .get(&format!("{}.weight.scale", prefix))
            .ok_or_else(|| anyhow::anyhow!("Missing Moondream3 weight scale for {}", prefix))?;
        let zero_point = raw_weights
            .get(&format!("{}.weight.zero_point", prefix))
            .ok_or_else(|| anyhow::anyhow!("Missing Moondream3 zero_point for {}", prefix))?;

        let packed_shape = mlxcel_core::array_shape(packed);
        let original_shape = match packed_shape.len() {
            2 => moondream3_dense_weight_shape(&new_prefix, text_config)?,
            3 => moondream3_moe_weight_shape(&new_prefix, text_config)?,
            _ => {
                return Err(anyhow::anyhow!(
                    "Unsupported Moondream3 packed rank {} for {}",
                    packed_shape.len(),
                    new_prefix
                ));
            }
        };

        let weight = dequantize_moondream3_weight(packed, scale, zero_point, &original_shape);
        weights.insert(format!("{}.weight", new_prefix), weight);
    }

    let ptrs: Vec<*const mlxcel_core::MlxArray> = weights
        .values()
        .filter_map(|value| value.as_ref().map(|array| array as *const _))
        .collect();
    if !ptrs.is_empty() {
        unsafe { mlxcel_core::eval_all(&ptrs) };
    }

    Ok(weights)
}

pub(super) fn remap_minicpmo_text_weights(raw_weights: &WeightMap) -> WeightMap {
    let mut weights = WeightMap::new();
    for (key, value) in raw_weights {
        let new_key = if let Some(stripped) = key.strip_prefix("language_model.") {
            stripped.to_string()
        } else {
            key.clone()
        };
        weights.insert(new_key, mlxcel_core::copy(value));
    }
    weights
}

fn minicpmo_processor_config_value(model_path: &Path, full_config: &Value) -> Option<Value> {
    read_optional_model_json(model_path, "preprocessor_config.json")
        .or_else(|| {
            read_optional_model_json(model_path, "processor_config.json")
                .and_then(|value| value.get("image_processor").cloned().or(Some(value)))
        })
        .or_else(|| Some(full_config.clone()))
}

pub(crate) fn load_minicpmo_vlm(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::minicpmo::{
        MiniCPMOResampler, MiniCPMOVisionConfig, MiniCPMOVisionModel,
    };
    use vision::processors::minicpmo::MiniCPMOProcessor;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    // MiniCPM-o uses standard Qwen3 (NOT Qwen3-VL) as text backbone
    let mut text_config: models::qwen3::ModelArgs = serde_json::from_value(full_config.clone())
        .map_err(|e| anyhow::anyhow!("Failed to parse MiniCPM-o text config: {}", e))?;
    text_config.set_checkpoint_label(model_path);
    let mut vision_config: MiniCPMOVisionConfig =
        parse_required_vlm_subconfig(&full_config, "vision_config", "MiniCPM-o vision config")?;
    // `vision_config.hidden_act` decides the encoder MLP GELU (#2548).
    vision_config.mlp_activation = vision::encoders::minicpmo::mlp_activation_from_vision_config(
        full_config
            .get("vision_config")
            .unwrap_or(&serde_json::Value::Null),
    )
    .map_err(|e| anyhow::anyhow!(e))?;
    let processor_config = minicpmo_processor_config_value(model_path, &full_config)
        .unwrap_or_else(|| full_config.clone());

    let raw_weights = load_vlm_weights_common(model_path, None)?;
    let text_weights = remap_minicpmo_text_weights(&raw_weights);
    let (group_size, bits) = parse_quantization_params(&full_config);

    let text_model = models::Qwen3Model::from_weights(&text_weights, &text_config)
        .map_err(|e| anyhow::anyhow!("Failed to load MiniCPM-o text model: {}", e))?;
    let vision_tower = MiniCPMOVisionModel::from_weights(
        &raw_weights,
        &vision_config,
        "vision_tower",
        group_size,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load MiniCPM-o vision tower: {}", e))?;
    let resampler = MiniCPMOResampler::from_weights(
        &raw_weights,
        "resampler",
        text_config.hidden_size,
        (text_config.hidden_size / 128).max(1),
        group_size,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load MiniCPM-o resampler: {}", e))?;

    let processor = MiniCPMOProcessor::new(
        processor_config
            .get("patch_size")
            .and_then(|value| value.as_u64())
            .unwrap_or(14) as usize,
        processor_config
            .get("scale_resolution")
            .and_then(|value| value.as_u64())
            .unwrap_or(448) as usize,
        processor_config
            .get("image_feature_size")
            .and_then(|value| value.as_u64())
            .unwrap_or(
                full_config
                    .get("query_num")
                    .and_then(|value| value.as_u64())
                    .unwrap_or(64),
            ) as usize,
    );

    let eos_token_ids = match full_config.get("eos_token_id") {
        Some(Value::Array(values)) => values
            .iter()
            .filter_map(|value| value.as_i64().map(|id| id as i32))
            .collect(),
        Some(Value::Number(value)) => value.as_i64().map(|id| vec![id as i32]).unwrap_or_default(),
        _ => Vec::new(),
    };

    Ok(LoadedModel::MiniCPMOVLM(vision::MiniCPMOVLModel {
        text_model,
        vision_tower,
        resampler,
        processor,
        eos_token_ids,
    }))
}

/// Remap MiniCPM-V 4.6 checkpoint weight keys to flat namespaces.
///
/// Checkpoint layout → mlxcel layout:
///   `model.language_model.*`               → `language_model.*`
///   `model.lm_head.*`                      → `lm_head.*`
///   `model.vision_tower.vit_merger.*`      → `vit_merger.*`
///   `model.vision_tower.*`                 → `vision_tower.*`
///   `model.vpm.*`                          → `vision_tower.*`
///   `model.vit_merger.*`                   → `vit_merger.*`
///   `model.merger.*`                       → `merger.*`
///   `model.llm.*`                          → `language_model.*`  (compat)
///   `model.visual.*`                       → `vision_tower.*`  (compat)
fn remap_minicpmv4_6_weights(raw_weights: &WeightMap) -> WeightMap {
    let mut weights = WeightMap::new();

    for (key, value) in raw_weights {
        if key.contains("position_ids") {
            continue;
        }

        let stripped = key.strip_prefix("model.").unwrap_or(key.as_str());

        let new_key = if let Some(rest) = stripped.strip_prefix("language_model.") {
            format!("language_model.{}", rest)
        } else if let Some(rest) = stripped.strip_prefix("lm_head.") {
            format!("lm_head.{}", rest)
        } else if let Some(rest) = stripped.strip_prefix("vision_tower.vit_merger.") {
            format!("vit_merger.{}", rest)
        } else if let Some(rest) = stripped.strip_prefix("vision_tower.") {
            format!("vision_tower.{}", rest)
        } else if let Some(rest) = stripped.strip_prefix("vpm.") {
            format!("vision_tower.{}", rest)
        } else if let Some(rest) = stripped.strip_prefix("vit_merger.") {
            format!("vit_merger.{}", rest)
        } else if let Some(rest) = stripped.strip_prefix("merger.") {
            format!("merger.{}", rest)
        } else if let Some(rest) = stripped.strip_prefix("llm.") {
            // Backward-compat: older naming
            format!("language_model.{}", rest)
        } else if let Some(rest) = stripped.strip_prefix("visual.") {
            format!("vision_tower.{}", rest)
        } else {
            continue;
        };

        weights.insert(new_key, mlxcel_core::copy(value));
    }

    weights
}

/// Extract text-model weights from the full remapped map.
/// Qwen35Model::from_weights expects keys WITHOUT a "language_model." prefix.
fn minicpmv4_6_text_weights(weights: &mut WeightMap) -> WeightMap {
    // Move text tensors so the vision map cannot pin expert sources.
    weights
        .extract_if(|key, _| key.starts_with("language_model.") || key.starts_with("lm_head."))
        .map(|(key, value)| {
            (
                key.strip_prefix("language_model.")
                    .unwrap_or(&key)
                    .to_owned(),
                value,
            )
        })
        .collect()
}

/// mlx-vlm overlays processor_config.image_processor on preprocessor_config.
fn minicpmv47_processor_config(model_path: &Path) -> Result<Value> {
    let mut merged = serde_json::Map::new();
    for name in ["preprocessor_config.json", "processor_config.json"] {
        let path = model_path.join(name);
        if !path.try_exists()? {
            continue;
        }
        let value: Value = serde_json::from_reader(std::fs::File::open(path)?)
            .map_err(|e| anyhow::anyhow!("Invalid MiniCPM-V 4.7 {name}: {e}"))?;
        let obj = if name == "processor_config.json" {
            let Some(image) = value.get("image_processor") else {
                continue;
            };
            image
        } else {
            &value
        };
        merged.extend(
            obj.as_object()
                .ok_or_else(|| anyhow::anyhow!("Invalid image processor in {name}"))?
                .clone(),
        );
    }
    Ok(Value::Object(merged))
}

pub(crate) fn load_minicpmv4_6_vlm(model_path: &Path) -> Result<LoadedModel> {
    crate::models::switch_layers::with_owned_stack_cache(
        |materialized| load_minicpmv4_6_vlm_tracked(model_path, materialized),
        anyhow::Error::msg,
    )
}

fn load_minicpmv4_6_vlm_tracked(model_path: &Path, materialized: &mut bool) -> Result<LoadedModel> {
    use vision::encoders::minicpmv4_6::{
        MiniCPMV46Config, MiniCPMV46VisionConfig, MiniCPMV46VisionModel,
    };
    use vision::minicpmv4_6_vl::MiniCPMV46VLModel;
    use vision::processors::minicpmo::MiniCPMOProcessor;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;

    let is_ocr = super::is_minicpm_ocr(&full_config);
    let is_v47 = full_config["model_type"] == "minicpmv4_7";
    let family = if is_v47 {
        "MiniCPM-V 4.7"
    } else if is_ocr {
        "MiniCPM-OCR"
    } else {
        "MiniCPM-V 4.6"
    };

    // MiniCPM-V 4.6 uses Qwen3.5-Text (hybrid linear+full-attention) as the
    // language backbone. The LLM fields are nested under "text_config"; fall
    // back to root if absent (future-proofing and test configs).
    let mut text_config_value = full_config
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| full_config.clone());
    inherit_quantization_if_missing(&mut text_config_value, &full_config)?;
    let text_config: models::qwen3_5::Qwen35Config = serde_json::from_value(text_config_value)
        .map_err(|e| anyhow::anyhow!("Failed to parse {family} text config: {e}"))?;
    // The gated-delta / MRoPE invariants `validate_supported` enforces belong
    // to `Qwen35Model`, which this loader builds via `from_weights` below,
    // not to the `qwen3_5` model_type string. A MiniCPM-V 4.6 checkpoint that
    // declares `output_gate_type: "sigmoid"` (or a non-interleaved MRoPE
    // layout) would otherwise hit the same silently-wrong-output path this
    // guard was written to close for the other five Qwen3.5-family sites.
    text_config.validate_supported()?;

    if is_v47 {
        anyhow::ensure!(
            matches!(
                (text_config.model_type.as_str(), text_config.num_experts > 0),
                ("qwen3_5_text", false) | ("qwen3_5_moe_text", true)
            ),
            "{family}: unsupported text_config.model_type {} with num_experts {}",
            text_config.model_type,
            text_config.num_experts
        );
        anyhow::ensure!(
            full_config["mrope_mode"] == "canvas",
            "{family} requires mrope_mode=canvas; got {}",
            full_config["mrope_mode"]
        );
        anyhow::ensure!(
            matches!(full_config["downsample_mode"].as_str(), Some("4x" | "16x")),
            "{family} requires downsample_mode=4x or 16x; got {}",
            full_config["downsample_mode"]
        );
    }

    let vision_config: MiniCPMV46VisionConfig = parse_required_vlm_subconfig(
        &full_config,
        "vision_config",
        &format!("{family} vision config"),
    )?;

    let mut model_cfg: MiniCPMV46Config = serde_json::from_value(full_config.clone())
        .map_err(|e| anyhow::anyhow!("Failed to parse {family} model config: {e}"))?;

    let preprocessor_path = model_path.join("preprocessor_config.json");
    let has_ocr_preprocessor = is_ocr && preprocessor_path.try_exists()?;
    let processor_config = if is_v47 {
        minicpmv47_processor_config(model_path)?
    } else if has_ocr_preprocessor {
        serde_json::from_reader(std::fs::File::open(&preprocessor_path)?)
            .map_err(|e| anyhow::anyhow!("Invalid MiniCPM-OCR preprocessor_config.json: {e}"))?
    } else {
        minicpmo_processor_config_value(model_path, &full_config)
            .unwrap_or_else(|| full_config.clone())
    };

    use vision::encoders::minicpmv4_6::DownsampleMode;
    use vision::minicpmv4_6_vl::MiniCPMVProcessor;
    let slicing_processor = if is_ocr || is_v47 {
        let mut processor: vision::processors::minicpm_ocr::MiniCPMOcrProcessor =
            serde_json::from_value(processor_config.clone()).map_err(|e| {
                let source = if has_ocr_preprocessor {
                    "preprocessor_config.json"
                } else {
                    "processor configuration"
                };
                anyhow::anyhow!("Invalid {family} {source}: {e}")
            })?;
        if let (Some(config_mode), Some(processor_mode)) =
            (model_cfg.downsample_mode, processor.downsample_mode)
            && config_mode != processor_mode
        {
            tracing::warn!(
                ?config_mode,
                ?processor_mode,
                "MiniCPM downsample_mode mismatch; using config.json for both the encoder and processor"
            );
        }
        let mode = model_cfg
            .downsample_mode
            .or(processor.downsample_mode)
            .unwrap_or(DownsampleMode::X4);
        model_cfg.downsample_mode = Some(mode);
        processor.downsample_mode = Some(mode);
        anyhow::ensure!(
            processor.patch_size as usize == vision_config.patch_size
                && model_cfg.merge_kernel_size == [2, 2]
                && model_cfg.merger_times == 1
                && vision_config.window_kernel_size == [2, 2],
            "{family} processor and encoder geometry disagree"
        );
        processor.validate()?;
        Some(processor)
    } else {
        None
    };

    let raw_weights = load_vlm_weights_common(model_path, None)?;
    let (group_size, bits) = parse_quantization_params(&full_config);

    // Remap all keys to flat namespaces.
    let mut weights = remap_minicpmv4_6_weights(&raw_weights);
    drop(raw_weights);

    // Build text-only weight map (de-prefixed for Qwen35Model).
    let mut text_weights =
        models::qwen3_5::restore_text_model_prefix(minicpmv4_6_text_weights(&mut weights));

    // HF adds one in float32. Promote before either the text dtype policy or
    // Qwen3.5's raw-layout sanitization (converted norms are already shifted).
    if is_ocr {
        for (key, value) in &mut text_weights {
            if models::qwen3_5::is_shifted_norm(key) {
                *value = mlxcel_core::astype(value, mlxcel_core::dtype::FLOAT32);
            }
        }
    }

    // Apply bf16→f16 for non-quantized text model weights on Apple Silicon.
    if bits == 0 {
        let hw = mlxcel_core::hardware::get_hardware();
        if hw.is_apple_silicon() {
            let had_bf16 = models::convert_bf16_weights_with_keep(&mut text_weights, |key| {
                key.ends_with(".scales") || key.ends_with(".biases")
            });
            if had_bf16 {
                models::warn_bf16_precision();
            }
        }
    }

    // Qwen3.5 hybrid-backbone sanitization. Applies the GatedDelta
    // `conv1d.weight` transpose and the RMSNorm `+1.0` shift, and (for MoE
    // checkpoints) stacks `switch_mlp` experts / splits `gate_up_proj`.
    // Without this, raw-layout / MTP / MoE Qwen3.5 checkpoints load with the
    // WRONG weights. Mirrors the Qwen3.5 VLM loader (`vlm_qwen.rs`) and the
    // special Qwen3.5 text loader (`special.rs`). `sanitize_weights` covers
    // both dense and MoE layouts (steps 6-8), and the text weights are
    // already de-prefixed to the `model.*` / `lm_head.*` namespace it expects.
    let mut text_model = models::qwen3_5::with_text_weights_tracked(
        text_weights,
        &text_config,
        materialized,
        |text_weights| {
            models::sanitize_tied_embeddings(text_weights, &full_config);

            let text_model = models::Qwen35Model::from_weights(text_weights, &text_config)
                .map_err(|e| format!("Failed to load {family} text model: {e}"))?;

            Ok(text_model)
        },
    )
    .map_err(anyhow::Error::msg)?;

    if is_ocr {
        text_model.preserve_norm_input_dtype();
    }

    if is_v47 {
        let rope = &full_config["text_config"]["rope_parameters"];
        let section: [i32; 3] = serde_json::from_value(rope["mrope_section"].clone())
            .map_err(|e| anyhow::anyhow!("Invalid {family} mrope_section: {e}"))?;
        let dims = text_config.rope_dims();
        anyhow::ensure!(
            section.iter().all(|&n| n >= 0)
                && section.iter().map(|&n| i64::from(n)).sum::<i64>() * 2 == i64::from(dims),
            "{family} mrope_section {section:?} must cover {dims} rotary dimensions"
        );
        let theta = rope["rope_theta"].as_f64().unwrap_or(10_000_000.) as f32;
        text_model.set_mrope(section.to_vec(), theta, dims as usize);
    }

    // MiniCPMV46VisionModel::from_weights uses the remapped weight map with:
    //   vision tower   prefix = "vision_tower"
    //   vit_merger     prefix = "vit_merger"
    //   merger         prefix = "merger"
    let vision_model = MiniCPMV46VisionModel::from_weights(
        &weights,
        &vision_config,
        &model_cfg,
        "vision_tower",
        "vit_merger",
        "merger",
        group_size,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load {family} vision model: {e}"))?;

    // "query_num" is the mlx-vlm upstream field; "image_feature_size" appears in
    // the processor_config.json image_processor dict of real checkpoints.
    let image_feature_size = processor_config
        .get("query_num")
        .or_else(|| processor_config.get("image_feature_size"))
        .or_else(|| full_config.get("query_num"))
        .and_then(|v| v.as_u64())
        .unwrap_or(64) as usize;

    let patch_size = processor_config
        .get("patch_size")
        .and_then(|v| v.as_u64())
        .unwrap_or(14) as usize;

    let scale_resolution = processor_config
        .get("scale_resolution")
        .and_then(|v| v.as_u64())
        .unwrap_or(448) as usize;

    let resize_multiple_for_axis = |axis: usize| -> Result<usize> {
        let vit_factor = if model_cfg.downsample_mode == Some(DownsampleMode::X4) {
            1
        } else {
            vision_config.window_kernel_size[axis].max(1)
        };
        let merge_factor = model_cfg.merge_kernel_size[axis].max(1);
        let mut downsample = vit_factor;
        for _ in 0..model_cfg.merger_times {
            downsample = downsample.checked_mul(merge_factor).ok_or_else(|| {
                anyhow::anyhow!(
                    "MiniCPM-V 4.6 image downsample factor overflowed while building processor"
                )
            })?;
        }
        patch_size.checked_mul(downsample).ok_or_else(|| {
            anyhow::anyhow!("MiniCPM-V 4.6 resize alignment overflowed while building processor")
        })
    };

    // Upstream MiniCPM-V 4.6 `_find_best_resize` aligns dimensions to
    // `patch_size * 4` for the default 2x2 VitMerger followed by a 2x2
    // Merger.  Compute that alignment from config instead of hardcoding 4 so
    // rectangular images still reserve the same number of text placeholders as
    // vision tokens emitted by the dynamic grid.
    let processor = match slicing_processor {
        Some(processor) if is_v47 => {
            let token = |name: &str| -> Result<i32> {
                full_config[name]
                    .as_i64()
                    .and_then(|v| i32::try_from(v).ok())
                    .filter(|v| *v >= 0)
                    .ok_or_else(|| {
                        anyhow::anyhow!("Invalid {family} token id {name}: {}", full_config[name])
                    })
            };
            MiniCPMVProcessor::V47 {
                processor,
                markers: vision::minicpmv4_7_rope::CanvasMarkers {
                    image_start_id: token("image_start_id")?,
                    image_end_id: token("image_end_id")?,
                    slice_start_id: token("slice_start_id")?,
                    slice_end_id: token("slice_end_id")?,
                    newline_id: token("newline_id")?,
                },
                image_token_id: token("image_token_id")?,
                video_token_id: token("video_token_id")?,
                merge_factor: model_cfg
                    .downsample_mode
                    .unwrap_or(DownsampleMode::X16)
                    .merge_factor(),
            }
        }
        Some(processor) => MiniCPMVProcessor::Ocr(processor),
        None => MiniCPMVProcessor::V46(MiniCPMOProcessor::new_with_resize_multiples(
            patch_size,
            scale_resolution,
            image_feature_size,
            resize_multiple_for_axis(0)?,
            resize_multiple_for_axis(1)?,
        )),
    };
    let eos_token_ids = if is_ocr {
        crate::read_eos_token_ids(model_path)
    } else {
        crate::loading::parse_eos_token_ids(&full_config)
    };

    Ok(LoadedModel::MiniCPMV46VLM(MiniCPMV46VLModel {
        text_model,
        vision_model,
        processor,
        eos_token_ids,
    }))
}

pub(crate) fn load_moondream3_vlm(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::moondream3::{Moondream3VisionConfig, Moondream3VisionModel};
    use vision::processors::moondream3::Moondream3Processor;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let text_config: models::moondream3::ModelArgs =
        serde_json::from_value(moondream3_text_config_value(&full_config))
            .map_err(|err| anyhow::anyhow!("Failed to parse Moondream3 text config: {}", err))?;
    let vision_config: Moondream3VisionConfig =
        serde_json::from_value(moondream3_vision_config_value(&full_config))
            .map_err(|err| anyhow::anyhow!("Failed to parse Moondream3 vision config: {}", err))?;

    let raw_weights = load_vlm_weights_common(model_path, None)?;
    let weights = remap_moondream3_weights(&raw_weights, &text_config)?;

    let text_model = models::Moondream3Model::from_weights(&weights, &text_config)
        .map_err(|err| anyhow::anyhow!("Failed to load Moondream3 text model: {}", err))?;
    let vision_tower = Moondream3VisionModel::from_weights(&weights, &vision_config)
        .map_err(|err| anyhow::anyhow!("Failed to load Moondream3 vision tower: {}", err))?;
    let processor = Moondream3Processor::new(
        vision_config.crop_size,
        vision_config.enc_patch_size,
        vision_config.max_crops,
        vision_config.overlap_margin,
    );

    Ok(LoadedModel::Moondream3VLM(vision::Moondream3VLModel {
        text_model,
        vision_tower,
        processor,
        eos_token_ids: vec![text_config.eos_token_id],
    }))
}

/// GPT-2 / CodeGen `<|endoftext|>` id. The legacy-era moondream2 tokenizer
/// uses this single token as its begin-of-text, end-of-text and unknown
/// token, so it is the resolution fallback for both bos and eos on
/// legacy-era checkpoints.
const MOONDREAM2_ENDOFTEXT_ID: i32 = 50256;

/// Resolve the moondream2 begin/end-of-text id from the checkpoint.
///
/// The shipped `vikhyatk/moondream2` checkpoint (`model_type: "moondream1"`)
/// leaves both the top-level `eos_token_id` and the nested `config` object
/// empty, so the id depends on which tokenizer generation the weights were
/// trained against (see
/// [`crate::moondream2_prompt::detect_moondream2_prompt_style`]):
///
/// - starmie era (revision 2025-06-21+): `<|endoftext|>` is id 0 in
///   `moondream/starmie-v1`, the same contract Moondream3 uses. The stale
///   GPT-2 `tokenizer_config.json` still present in those snapshots must NOT
///   be consulted: it reports 50256, an id the starmie-era model never
///   emits, so generation would run past the true stop token (0) into
///   degenerate repetition.
/// - legacy era (revisions 2025-01-09 .. 2025-04-14): the GPT-2/CodeGen
///   tokenizer shipped in the checkpoint is the correct one, and its
///   `<|endoftext|>` is id 50256.
///
/// Resolution order: explicit `eos_token_id` in config.json (top-level, then
/// the nested `config` object), then the starmie id for starmie-era
/// checkpoints, then the tokenizer's declared `eos_token` id, then the GPT-2
/// fallback (50256).
pub(super) fn resolve_moondream2_eos_token_id(
    full_config: &Value,
    tokenizer_config: Option<&Value>,
    prompt_style: Moondream2PromptStyle,
) -> i32 {
    if let Some(id) = full_config.get("eos_token_id").and_then(Value::as_i64) {
        return id as i32;
    }
    if let Some(id) = full_config
        .get("config")
        .and_then(|nested| nested.get("eos_token_id"))
        .and_then(Value::as_i64)
    {
        return id as i32;
    }
    if prompt_style == Moondream2PromptStyle::StarmieTemplates {
        return crate::moondream2_prompt::MOONDREAM2_STARMIE_BOS_ID;
    }
    if let Some(id) = tokenizer_config.and_then(moondream2_tokenizer_eos_token_id) {
        return id;
    }
    MOONDREAM2_ENDOFTEXT_ID
}

/// Look up the id of the tokenizer's declared `eos_token` string inside
/// `added_tokens_decoder`, matching the moondream2 `tokenizer_config.json`
/// shape (`eos_token: "<|endoftext|>"`, `added_tokens_decoder: { "50256": {
/// "content": "<|endoftext|>", .. } }`). `eos_token` may be a bare string or an
/// object carrying a `content` field.
fn moondream2_tokenizer_eos_token_id(tokenizer_config: &Value) -> Option<i32> {
    let eos_str = match tokenizer_config.get("eos_token")? {
        Value::String(text) => text.as_str(),
        Value::Object(entry) => entry.get("content")?.as_str()?,
        _ => return None,
    };
    let decoder = tokenizer_config.get("added_tokens_decoder")?.as_object()?;
    decoder.iter().find_map(|(id, entry)| {
        (entry.get("content").and_then(Value::as_str) == Some(eos_str))
            .then(|| id.parse::<i32>().ok())
            .flatten()
    })
}

pub(super) fn moondream2_text_config_value(full_config: &Value, special_token_id: i32) -> Value {
    let (group_size, bits) = parse_quantization_params(full_config);
    let group_size = if group_size > 0 { group_size } else { 64 };
    let bits = if bits > 0 { bits } else { 4 };
    serde_json::json!({
        "model_type": "moondream2",
        "dim": 2048,
        "ff_dim": 8192,
        "n_layers": 24,
        "vocab_size": 51200,
        "max_context": 2048,
        "n_heads": 32,
        "n_kv_heads": 32,
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5,
        "layer_norm_eps": 1e-5,
        "group_size": group_size,
        "bits": bits,
        "eos_token_id": special_token_id,
        "bos_token_id": special_token_id
    })
}

/// Rewrite a Moondream2 checkpoint weight key into the layout consumed by the
/// text/vision loaders.
///
/// The shipped `vikhyatk/moondream2` checkpoint (config `model_type`
/// `moondream1`) uses the same unified `model.text.blocks.*` /
/// `model.vision.blocks.*` key space as Moondream3. The `model.` prefix is
/// stripped, the tied `text.wte` parameter gains the `.weight` suffix expected
/// by `UnifiedEmbedding`, and the unused region head plus any `position_ids`
/// buffers are dropped.
pub(super) fn rewrite_moondream2_weight_key(key: &str) -> Option<String> {
    if key.contains("position_ids") {
        return None;
    }
    if key.starts_with("model.region.") || key.starts_with("region.") {
        return None;
    }

    let key = key.strip_prefix("model.").unwrap_or(key);
    if key == "text.wte" {
        Some("text.wte.weight".to_string())
    } else {
        Some(key.to_string())
    }
}

fn remap_moondream2_weights(raw_weights: &WeightMap) -> WeightMap {
    let mut weights = WeightMap::new();
    for (key, value) in raw_weights {
        if let Some(new_key) = rewrite_moondream2_weight_key(key) {
            weights.insert(new_key, mlxcel_core::copy(value));
        }
    }

    let ptrs: Vec<*const mlxcel_core::MlxArray> = weights
        .values()
        .filter_map(|value| value.as_ref().map(|array| array as *const _))
        .collect();
    if !ptrs.is_empty() {
        unsafe { mlxcel_core::eval_all(&ptrs) };
    }

    weights
}

pub(crate) fn load_moondream2_vlm(model_path: &Path) -> Result<LoadedModel> {
    // Moondream2 shares Moondream3's vision tower and crop preprocessor; only the
    // text decoder differs (dense Phi-style instead of sparse MoE).
    use vision::encoders::moondream3::{Moondream3VisionConfig, Moondream3VisionModel};
    use vision::processors::moondream3::Moondream3Processor;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let tokenizer_config = read_optional_json_config(model_path, "tokenizer_config.json");
    let prompt_style = crate::moondream2_prompt::detect_moondream2_prompt_style(model_path);
    let eos_token_id =
        resolve_moondream2_eos_token_id(&full_config, tokenizer_config.as_ref(), prompt_style);
    let text_config: models::moondream2::ModelArgs =
        serde_json::from_value(moondream2_text_config_value(&full_config, eos_token_id))
            .map_err(|err| anyhow::anyhow!("Failed to parse Moondream2 text config: {}", err))?;
    let vision_config: Moondream3VisionConfig =
        serde_json::from_value(moondream3_vision_config_value(&full_config))
            .map_err(|err| anyhow::anyhow!("Failed to parse Moondream2 vision config: {}", err))?;

    let raw_weights = load_vlm_weights_common(model_path, None)?;
    let weights = remap_moondream2_weights(&raw_weights);

    let text_model = models::Moondream2Model::from_weights(&weights, &text_config)
        .map_err(|err| anyhow::anyhow!("Failed to load Moondream2 text model: {}", err))?;
    let vision_tower = Moondream3VisionModel::from_weights(&weights, &vision_config)
        .map_err(|err| anyhow::anyhow!("Failed to load Moondream2 vision tower: {}", err))?;
    let processor = Moondream3Processor::new(
        vision_config.crop_size,
        vision_config.enc_patch_size,
        vision_config.max_crops,
        vision_config.overlap_margin,
    );

    Ok(LoadedModel::Moondream2VLM(vision::Moondream2VLModel {
        text_model,
        vision_tower,
        processor,
        eos_token_ids: vec![eos_token_id],
        prompt_style,
    }))
}

/// Read and parse an optional JSON sidecar (e.g. `tokenizer_config.json`) from a
/// model directory. Returns `None` when the file is absent or unparseable.
fn read_optional_json_config(model_path: &Path, file_name: &str) -> Option<Value> {
    let content = std::fs::read_to_string(model_path.join(file_name)).ok()?;
    serde_json::from_str(&content).ok()
}

pub(super) fn rewrite_phi4_siglip_weight_key(key: &str) -> Option<String> {
    if key.contains("position_ids") || key.contains("vision_model.head.") {
        None
    } else if let Some(rest) = key.strip_prefix("model.vision_tower.") {
        Some(format!("vision_tower.{}", rest))
    } else if let Some(rest) = key.strip_prefix("model.mm_projector.0.") {
        Some(format!("mm_projector_linear1.{}", rest))
    } else if let Some(rest) = key.strip_prefix("model.mm_projector.2.") {
        Some(format!("mm_projector_linear2.{}", rest))
    } else {
        Some(key.to_string())
    }
}

fn remap_phi4_siglip_weights(raw_weights: WeightMap) -> WeightMap {
    let mut weights = WeightMap::new();
    for (key, value) in raw_weights {
        let Some(new_key) = rewrite_phi4_siglip_weight_key(&key) else {
            continue;
        };
        weights.insert(new_key, value);
    }
    weights
}

pub(super) fn phi4_siglip_text_config_value(full_config: &Value) -> Result<Value> {
    let mut text_config = full_config
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));

    let text_obj = super::require_object_mut(&mut text_config, "Phi4-SigLIP text_config")?;
    for &field in PHI4_FUSED_TEXT_FIELDS {
        if let Some(value) = full_config.get(field) {
            text_obj
                .entry(field.to_string())
                .or_insert_with(|| value.clone());
        }
    }

    Ok(text_config)
}

fn phi4mm_lora_scale(
    full_config: &Value,
    adapter: &str,
    default_rank: f64,
    default_alpha: f64,
) -> f32 {
    let config_key = format!("{adapter}_lora");
    let lora = full_config.get(&config_key).and_then(Value::as_object);
    let rank = lora
        .and_then(|cfg| cfg.get("r"))
        .and_then(Value::as_f64)
        .unwrap_or(default_rank);
    let alpha = lora
        .and_then(|cfg| cfg.get("lora_alpha"))
        .and_then(Value::as_f64)
        .unwrap_or(default_alpha);
    (alpha / rank.max(1.0)) as f32
}

fn flatten_phi4mm_patch_embedding(
    weight: &mlxcel_core::MlxArray,
) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let shape = mlxcel_core::array_shape(weight);
    if shape.len() != 4 {
        return mlxcel_core::copy(weight);
    }

    // Transpose only genuine PyTorch-layout weights; channel-last checkpoints
    // are already `[out, kH, kW, in]` and must skip it (issue #428). The
    // reshape/flatten below runs unconditionally either way.
    let transposed = if crate::loading::conv2d_weight_is_channel_last(&shape) {
        mlxcel_core::copy(weight)
    } else {
        mlxcel_core::transpose_axes(weight, &[0, 2, 3, 1])
    };
    mlxcel_core::reshape(&transposed, &[shape[0], shape[1] * shape[2] * shape[3]])
}

fn rewrite_phi4mm_weight_key(key: &str) -> Option<String> {
    if key.contains("position_ids") || key.contains("img_processor.head.") {
        None
    } else if let Some(rest) = key.strip_prefix("model.embed_tokens_extend.audio_embed.") {
        Some(format!("audio_embed.{rest}"))
    } else if key == "model.embed_tokens_extend.image_embed.glb_GN" {
        Some("glb_GN".to_string())
    } else if key == "model.embed_tokens_extend.image_embed.sub_GN" {
        Some("sub_GN".to_string())
    } else if let Some(rest) =
        key.strip_prefix("model.embed_tokens_extend.image_embed.img_processor.")
    {
        Some(format!("vision_tower.vision_tower.vision_model.{}", rest))
    } else if let Some(rest) =
        key.strip_prefix("model.embed_tokens_extend.image_embed.img_projection.0.")
    {
        Some(format!("mm_projector_linear1.{}", rest))
    } else if let Some(rest) =
        key.strip_prefix("model.embed_tokens_extend.image_embed.img_projection.2.")
    {
        Some(format!("mm_projector_linear2.{}", rest))
    } else {
        Some(key.to_string())
    }
}

pub(super) fn phi4mm_text_config_value(full_config: &Value) -> Result<Value> {
    let mut text_config = full_config
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));

    let text_obj = super::require_object_mut(&mut text_config, "Phi4MM text_config")?;
    for &field in PHI4_FUSED_TEXT_FIELDS {
        if let Some(value) = full_config.get(field) {
            text_obj
                .entry(field.to_string())
                .or_insert_with(|| value.clone());
        }
    }

    Ok(text_config)
}

pub(super) fn phi4mm_vision_config_value(full_config: &Value) -> Value {
    let image_size = full_config
        .get("embd_layer")
        .and_then(|layer| layer.get("image_embd_layer"))
        .and_then(|layer| layer.get("crop_size"))
        .and_then(Value::as_u64)
        .unwrap_or(448);
    let patch_size = full_config
        .get("vision_config")
        .and_then(|cfg| cfg.get("patch_size"))
        .and_then(Value::as_u64)
        .unwrap_or(14);

    serde_json::json!({
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_hidden_layers": 27,
        "num_attention_heads": 16,
        "num_channels": 3,
        "image_size": image_size,
        "patch_size": patch_size,
        "num_patches": (image_size / patch_size).pow(2),
        "layer_norm_eps": 1e-6
    })
}

struct Phi4MMLoRAPair {
    adapter: &'static str,
    base_key: String,
    a: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    b: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
}

type PartialPhi4MMLoRA = (
    Option<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>>,
    Option<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>>,
);

/// Returns (remapped_weights, lora_pairs) where lora_pairs contains
/// the raw LoRA A/B weights for runtime on-the-fly application.
fn remap_phi4mm_weights(raw_weights: WeightMap) -> Result<(WeightMap, Vec<Phi4MMLoRAPair>)> {
    let mut partial_loras: HashMap<(&'static str, String), PartialPhi4MMLoRA> = HashMap::new();
    let mut base_weights = WeightMap::new();

    for (key, value) in raw_weights {
        let mut lora_component = None;
        for (adapter, suffix, is_a) in [
            ("vision", ".lora_A.vision.weight", true),
            ("vision", ".lora_B.vision.weight", false),
            ("speech", ".lora_A.speech.weight", true),
            ("speech", ".lora_B.speech.weight", false),
        ] {
            if let Some(base_key) = key.strip_suffix(suffix) {
                lora_component = Some((adapter, base_key.to_string(), is_a));
                break;
            }
        }
        if let Some((adapter, base_key, is_a)) = lora_component {
            let final_key = rewrite_phi4mm_weight_key(&format!("{base_key}.weight"))
                .ok_or_else(|| {
                    anyhow::anyhow!("Phi4MM {adapter} LoRA has rejected base key {base_key}")
                })?
                .replace(".base_layer.", ".");
            let pair = partial_loras
                .entry((adapter, final_key))
                .or_insert((None, None));
            if is_a {
                pair.0 = Some(value);
            } else {
                pair.1 = Some(value);
            }
            continue;
        }

        let Some(mut new_key) = rewrite_phi4mm_weight_key(&key) else {
            continue;
        };
        if new_key.contains(".base_layer.") {
            new_key = new_key.replace(".base_layer.", ".");
        }

        let shape = mlxcel_core::array_shape(&value);
        let value = if new_key.ends_with("patch_embedding.weight") {
            flatten_phi4mm_patch_embedding(&value)
        } else if new_key.starts_with("audio_embed.encoder.")
            && new_key.ends_with(".weight")
            && shape.len() == 4
        {
            mlxcel_core::transpose_axes(&value, &[0, 2, 3, 1])
        } else if new_key.starts_with("audio_embed.encoder.")
            && new_key.ends_with(".weight")
            && shape.len() == 3
        {
            mlxcel_core::transpose_axes(&value, &[0, 2, 1])
        } else {
            value
        };
        base_weights.insert(new_key, value);
    }

    let mut lora_pairs = Vec::with_capacity(partial_loras.len());
    for ((adapter, base_key), (lora_a, lora_b)) in partial_loras {
        let (Some(a), Some(b)) = (lora_a, lora_b) else {
            return Err(anyhow::anyhow!(
                "Incomplete Phi4MM {adapter} LoRA pair for {base_key}"
            ));
        };
        if !base_weights.contains_key(&base_key) {
            return Err(anyhow::anyhow!(
                "Phi4MM {adapter} LoRA base weight is missing: {base_key}"
            ));
        }
        lora_pairs.push(Phi4MMLoRAPair {
            adapter,
            base_key,
            a,
            b,
        });
    }

    Ok((base_weights, lora_pairs))
}

pub(crate) fn load_phi4mm_vlm(model_path: &Path) -> Result<LoadedModel> {
    use crate::audio::phi4mm::{
        Phi4MMAudioConfig, Phi4MMAudioEncoder, Phi4MMAudioFeatureExtractor, Phi4MMAudioProjection,
    };
    use vision::encoders::phi4_siglip::{Phi4SigLipVisionConfig, Phi4SigLipVisionEncoder};
    use vision::phi4mm_vl::Phi4MMRequestModes;
    use vision::processors::phi4mm::Phi4MMProcessor;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;

    let mut text_config_value = phi4mm_text_config_value(&full_config)?;
    inherit_quantization_if_missing(&mut text_config_value, &full_config)?;
    let text_config: models::phi4mm::ModelArgs = serde_json::from_value(text_config_value)
        .map_err(|e| anyhow::anyhow!("Failed to parse Phi4MM text config: {}", e))?;

    let vision_config: Phi4SigLipVisionConfig =
        serde_json::from_value(phi4mm_vision_config_value(&full_config))
            .map_err(|e| anyhow::anyhow!("Failed to parse Phi4MM vision config: {}", e))?;
    let audio_config =
        Phi4MMAudioConfig::from_model_config(&full_config).map_err(anyhow::Error::msg)?;

    let select_layer = -2isize;
    let vision_lora_scale = phi4mm_lora_scale(&full_config, "vision", 256.0, 512.0);
    let speech_lora_scale = phi4mm_lora_scale(&full_config, "speech", 320.0, 640.0);

    // Read HD transform config
    let image_embd_layer = full_config
        .get("embd_layer")
        .and_then(|layer| layer.get("image_embd_layer"));
    let crop_size = image_embd_layer
        .and_then(|cfg| cfg.get("crop_size"))
        .and_then(Value::as_u64)
        .unwrap_or(448) as usize;
    let hd_transform_order = image_embd_layer
        .and_then(|cfg| cfg.get("hd_transform_order"))
        .and_then(Value::as_str)
        .unwrap_or("glb_sub")
        .to_string();

    // Read dynamic_hd and the audio waveform contract from the same pinned
    // processor metadata. Missing metadata uses revision-pinned defaults.
    let preprocessor_config = {
        let preproc_path = model_path.join("preprocessor_config.json");
        if preproc_path.exists() {
            let preproc_str = std::fs::read_to_string(&preproc_path)
                .map_err(|e| anyhow::anyhow!("Failed to read preprocessor_config.json: {}", e))?;
            Some(
                serde_json::from_str::<serde_json::Value>(&preproc_str).map_err(|e| {
                    anyhow::anyhow!("Failed to parse preprocessor_config.json: {}", e)
                })?,
            )
        } else {
            None
        }
    };
    let dynamic_hd = preprocessor_config
        .as_ref()
        .and_then(|preproc| preproc.get("dynamic_hd"))
        .and_then(Value::as_u64)
        .unwrap_or(36) as usize;
    let audio_preprocess_policy = crate::audio::AudioFamilyPolicy::from_phi4mm_configs(
        &full_config,
        preprocessor_config.as_ref(),
    )
    .map_err(|error| anyhow::anyhow!("Failed to load Phi4MM audio policy: {error}"))?;

    let (mut weights, lora_pairs) =
        remap_phi4mm_weights(load_vlm_weights_common(model_path, None)?)?;
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    // Load glb_GN and sub_GN learnable separator weights
    let glb_gn = weights
        .get("glb_GN")
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| anyhow::anyhow!("Phi4MM glb_GN weight not found"))?;
    let sub_gn = weights
        .get("sub_GN")
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| anyhow::anyhow!("Phi4MM sub_GN weight not found"))?;

    let mut text_model = models::Phi4MMModel::from_weights(&weights, &text_config)
        .map_err(|e| anyhow::anyhow!("Failed to load Phi4MM text model: {}", e))?;

    // Register both official request-time adapters on every decoder projection.
    // The request-scoped runtime selects language / vision / speech before each
    // prefill and decode call; loading fails closed on any incomplete pair.
    let mut lora_set_count: HashMap<&'static str, usize> = HashMap::new();
    for pair in lora_pairs {
        // key = "model.layers.N.{section}.{proj}.weight"
        let parts: Vec<&str> = pair.base_key.split('.').collect();
        if parts.len() != 6 || parts[0] != "model" || parts[1] != "layers" || parts[5] != "weight" {
            return Err(anyhow::anyhow!(
                "unsupported Phi4MM {} LoRA base key: {}",
                pair.adapter,
                pair.base_key
            ));
        }
        let layer_idx = parts[2]
            .parse::<usize>()
            .map_err(|_| anyhow::anyhow!("invalid Phi4MM LoRA layer in {}", pair.base_key))?;
        if layer_idx >= text_model.layers.len() {
            return Err(anyhow::anyhow!(
                "Phi4MM {} LoRA layer {} is out of range",
                pair.adapter,
                layer_idx
            ));
        }
        let layer = &mut text_model.layers[layer_idx];
        let linear = match (parts[3], parts[4]) {
            ("self_attn", "qkv_proj") => &mut layer.self_attn.qkv_proj,
            ("self_attn", "o_proj") => &mut layer.self_attn.o_proj,
            ("mlp", "gate_up_proj") => &mut layer.mlp.gate_up_proj,
            ("mlp", "down_proj") => &mut layer.mlp.down_proj,
            _ => {
                return Err(anyhow::anyhow!(
                    "unsupported Phi4MM {} LoRA projection: {}",
                    pair.adapter,
                    pair.base_key
                ));
            }
        };
        let scale = if pair.adapter == "speech" {
            speech_lora_scale
        } else {
            vision_lora_scale
        };
        linear
            .set_lora_named(pair.adapter, pair.a, pair.b, scale)
            .map_err(anyhow::Error::msg)?;
        *lora_set_count.entry(pair.adapter).or_default() += 1;
    }
    let expected_lora_count = text_config.num_hidden_layers * 4;
    for adapter in ["vision", "speech"] {
        let actual = lora_set_count.get(adapter).copied().unwrap_or_default();
        if actual != expected_lora_count {
            return Err(anyhow::anyhow!(
                "Phi4MM {adapter} LoRA is incomplete: loaded {actual}, expected {expected_lora_count}"
            ));
        }
    }
    for layer in &text_model.layers {
        layer
            .self_attn
            .qkv_proj
            .select_lora(None)
            .map_err(anyhow::Error::msg)?;
        layer
            .self_attn
            .o_proj
            .select_lora(None)
            .map_err(anyhow::Error::msg)?;
        layer
            .mlp
            .gate_up_proj
            .select_lora(None)
            .map_err(anyhow::Error::msg)?;
        layer
            .mlp
            .down_proj
            .select_lora(None)
            .map_err(anyhow::Error::msg)?;
    }

    let vision_tower = Phi4SigLipVisionEncoder::from_weights(
        &weights,
        &vision_config,
        "vision_tower.vision_tower.vision_model",
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Phi4MM vision tower: {}", e))?;

    let mm_projector_linear1 = mlxcel_core::layers::UnifiedLinear::from_weights(
        &weights,
        "mm_projector_linear1",
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Phi4MM mm_projector_linear1: {}", e))?;
    let mm_projector_linear2 = mlxcel_core::layers::UnifiedLinear::from_weights(
        &weights,
        "mm_projector_linear2",
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Phi4MM mm_projector_linear2: {}", e))?;
    let audio_encoder =
        Phi4MMAudioEncoder::from_weights(&weights, &audio_config, "audio_embed.encoder")
            .map_err(anyhow::Error::msg)?;
    let audio_projection =
        Phi4MMAudioProjection::from_weights(&weights, "audio_embed.audio_projection")
            .map_err(anyhow::Error::msg)?;

    let processor = Phi4MMProcessor::new(crop_size, vision_config.patch_size, dynamic_hd);
    let eos_token_ids = match full_config.get("eos_token_id") {
        Some(Value::Array(values)) => values
            .iter()
            .filter_map(|value| value.as_i64().map(|id| id as i32))
            .collect(),
        Some(Value::Number(value)) => value.as_i64().map(|id| vec![id as i32]).unwrap_or_default(),
        _ => Vec::new(),
    };

    Ok(LoadedModel::Phi4MMVLM(vision::Phi4MMVLModel {
        text_model,
        vision_tower,
        mm_projector_linear1,
        mm_projector_linear2,
        processor,
        audio_encoder,
        audio_projection,
        audio_extractor: Phi4MMAudioFeatureExtractor::new(),
        audio_preprocess_policy,
        select_layer,
        eos_token_ids,
        glb_gn,
        sub_gn,
        hd_transform_order,
        request_modes: Phi4MMRequestModes::default(),
    }))
}

/// Load only Phi4MM's canonical text embedding table for the XLA audio
/// producer. Decoder layers, LM head, vision tower, and MLX audio encoder are
/// deliberately excluded.
#[cfg(feature = "xla-iree")]
pub(crate) fn load_phi4mm_xla_text_embeddings(
    model_path: &Path,
) -> Result<(mlxcel_core::layers::UnifiedEmbedding, usize, usize)> {
    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    if full_config.get("model_type").and_then(Value::as_str) != Some("phi4mm") {
        return Err(anyhow::anyhow!(
            "{} is not a Phi4MM checkpoint",
            model_path.display()
        ));
    }
    let mut text_config_value = phi4mm_text_config_value(&full_config)?;
    inherit_quantization_if_missing(&mut text_config_value, &full_config)?;
    let text_config: models::phi4mm::ModelArgs = serde_json::from_value(text_config_value)
        .map_err(|error| anyhow::anyhow!("Failed to parse Phi4MM text config: {error}"))?;
    let weights = super::load_vlm_weights_common_filtered_canonical(model_path, |name| {
        name.starts_with("model.embed_tokens.")
    })?;
    let embeddings = mlxcel_core::layers::UnifiedEmbedding::from_weights(
        &weights,
        "model.embed_tokens",
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|error| anyhow::anyhow!("invalid Phi4MM text embedding table: {error}"))?;
    Ok((
        embeddings,
        text_config.hidden_size,
        text_config.max_position_embeddings,
    ))
}

/// Load only Molmo2's dual text embedding table for prepared XLA prefills.
#[cfg(feature = "xla-iree")]
pub(crate) fn load_molmo2_xla_text_embeddings(
    model_path: &Path,
) -> Result<(models::molmo2::Molmo2Embedding, usize, usize)> {
    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    if full_config.get("model_type").and_then(Value::as_str) != Some("molmo2") {
        return Err(anyhow::anyhow!(
            "{} is not a Molmo2 checkpoint",
            model_path.display()
        ));
    }
    let text = full_config
        .get("text_config")
        .ok_or_else(|| anyhow::anyhow!("Molmo2 config is missing text_config"))?;
    let mut text_config_value = text.clone();
    inherit_quantization_if_missing(&mut text_config_value, &full_config)?;
    let text_config: models::molmo2::Molmo2TextConfig =
        serde_json::from_value(text_config_value)
            .map_err(|error| anyhow::anyhow!("invalid Molmo2 text config: {error}"))?;
    let hidden_size = text_config.hidden_size;
    let max_sequence_len = text
        .get("max_position_embeddings")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow::anyhow!("Molmo2 text_config.max_position_embeddings is required"))?
        as usize;
    let raw_weights = super::load_vlm_weights_common_filtered_canonical(model_path, |name| {
        [
            "language_model.model.wte.embedding",
            "language_model.model.wte.new_embedding",
            "model.transformer.wte.embedding",
            "model.transformer.wte.new_embedding",
        ]
        .iter()
        .any(|base| {
            name == *base
                || name
                    .strip_prefix(*base)
                    .is_some_and(|suffix| suffix == ".scales" || suffix == ".biases")
        })
    })?;
    let weights = remap_molmo2_weights(raw_weights);
    let embeddings = models::molmo2::Molmo2Embedding::from_weights(
        &weights,
        "language_model.model.wte",
        text_config.vocab_size,
        text_config.additional_vocab_size,
        text_config.hidden_size,
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|error| anyhow::anyhow!("invalid Molmo2 text embedding tables: {error}"))?;
    Ok((embeddings, hidden_size, max_sequence_len))
}

/// Filtered Phi4MM host components used by the XLA prepared-prefill producer.
///
/// The struct deliberately contains no text decoder, LM head, audio encoder, or
/// decoder LoRA tensors. The latter are owned by the IREE runtime bundle.
#[cfg(feature = "xla-iree")]
pub(crate) struct Phi4MMXlaVisionComponents {
    pub vision_tower: vision::encoders::phi4_siglip::Phi4SigLipVisionEncoder,
    pub mm_projector_linear1: mlxcel_core::layers::UnifiedLinear,
    pub mm_projector_linear2: mlxcel_core::layers::UnifiedLinear,
    pub processor: vision::processors::phi4mm::Phi4MMProcessor,
    pub select_layer: isize,
    pub glb_gn: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    pub sub_gn: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    pub hd_transform_order: String,
}

/// Load the canonical Phi4MM embedding lookup and image encoder/projector
/// without constructing any MLX language or audio inference layers.
#[cfg(feature = "xla-iree")]
pub(crate) fn load_phi4mm_xla_media_components(
    model_path: &Path,
) -> Result<(
    mlxcel_core::layers::UnifiedEmbedding,
    usize,
    usize,
    Phi4MMXlaVisionComponents,
)> {
    use vision::encoders::phi4_siglip::{Phi4SigLipVisionConfig, Phi4SigLipVisionEncoder};
    use vision::processors::phi4mm::Phi4MMProcessor;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    if full_config.get("model_type").and_then(Value::as_str) != Some("phi4mm") {
        return Err(anyhow::anyhow!(
            "{} is not a Phi4MM checkpoint",
            model_path.display()
        ));
    }
    let mut text_config_value = phi4mm_text_config_value(&full_config)?;
    inherit_quantization_if_missing(&mut text_config_value, &full_config)?;
    let text_config: models::phi4mm::ModelArgs = serde_json::from_value(text_config_value)
        .map_err(|error| anyhow::anyhow!("Failed to parse Phi4MM text config: {error}"))?;
    let vision_config: Phi4SigLipVisionConfig =
        serde_json::from_value(phi4mm_vision_config_value(&full_config))
            .map_err(|error| anyhow::anyhow!("Failed to parse Phi4MM vision config: {error}"))?;

    let image_prefix = "model.embed_tokens_extend.image_embed.";
    let raw_weights = super::load_vlm_weights_common_filtered_canonical(model_path, |name| {
        name.starts_with("model.embed_tokens.") || name.starts_with(image_prefix)
    })?;
    let (mut weights, lora_pairs) = remap_phi4mm_weights(raw_weights)?;
    if !lora_pairs.is_empty() {
        return Err(anyhow::anyhow!(
            "filtered Phi4MM XLA media loader unexpectedly retained decoder LoRA tensors"
        ));
    }
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    let text_embeddings = mlxcel_core::layers::UnifiedEmbedding::from_weights(
        &weights,
        "model.embed_tokens",
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|error| anyhow::anyhow!("invalid Phi4MM text embedding table: {error}"))?;
    let vision_tower = Phi4SigLipVisionEncoder::from_weights(
        &weights,
        &vision_config,
        "vision_tower.vision_tower.vision_model",
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|error| anyhow::anyhow!("Failed to load Phi4MM vision tower: {error}"))?;
    let mm_projector_linear1 = mlxcel_core::layers::UnifiedLinear::from_weights(
        &weights,
        "mm_projector_linear1",
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|error| anyhow::anyhow!("Failed to load Phi4MM mm_projector_linear1: {error}"))?;
    let mm_projector_linear2 = mlxcel_core::layers::UnifiedLinear::from_weights(
        &weights,
        "mm_projector_linear2",
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|error| anyhow::anyhow!("Failed to load Phi4MM mm_projector_linear2: {error}"))?;
    let glb_gn = weights
        .get("glb_GN")
        .map(|weight| mlxcel_core::copy(weight))
        .ok_or_else(|| anyhow::anyhow!("Phi4MM glb_GN weight not found"))?;
    let sub_gn = weights
        .get("sub_GN")
        .map(|weight| mlxcel_core::copy(weight))
        .ok_or_else(|| anyhow::anyhow!("Phi4MM sub_GN weight not found"))?;

    let image_embd_layer = full_config
        .get("embd_layer")
        .and_then(|layer| layer.get("image_embd_layer"));
    let crop_size = image_embd_layer
        .and_then(|config| config.get("crop_size"))
        .and_then(Value::as_u64)
        .unwrap_or(448) as usize;
    let hd_transform_order = image_embd_layer
        .and_then(|config| config.get("hd_transform_order"))
        .and_then(Value::as_str)
        .unwrap_or("glb_sub")
        .to_string();
    let dynamic_hd = read_optional_model_json(model_path, "preprocessor_config.json")
        .as_ref()
        .and_then(|config| config.get("dynamic_hd"))
        .and_then(Value::as_u64)
        .unwrap_or(36) as usize;

    Ok((
        text_embeddings,
        text_config.hidden_size,
        text_config.max_position_embeddings,
        Phi4MMXlaVisionComponents {
            vision_tower,
            mm_projector_linear1,
            mm_projector_linear2,
            processor: Phi4MMProcessor::new(crop_size, vision_config.patch_size, dynamic_hd),
            select_layer: -2,
            glb_gn,
            sub_gn,
            hd_transform_order,
        },
    ))
}

pub(crate) fn load_phi4_siglip_vlm(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::phi4_siglip::{Phi4SigLipVisionConfig, Phi4SigLipVisionEncoder};
    use vision::processors::phi4_siglip::Phi4SigLipProcessor;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;

    let mut text_config_value = phi4_siglip_text_config_value(&full_config)?;
    inherit_quantization_if_missing(&mut text_config_value, &full_config)?;
    let text_config: models::phi3::ModelArgs = serde_json::from_value(text_config_value)
        .map_err(|e| anyhow::anyhow!("Failed to parse Phi4-SigLIP text config: {}", e))?;

    let vision_config: Phi4SigLipVisionConfig =
        parse_required_vlm_subconfig(&full_config, "vision_config", "Phi4-SigLIP vision config")?;

    let mm_hidden_size = full_config
        .get("mm_hidden_size")
        .and_then(|v| v.as_i64())
        .unwrap_or(vision_config.hidden_size as i64) as usize;
    let select_layer = full_config
        .get("mm_vision_select_layer")
        .and_then(|v| v.as_i64())
        .unwrap_or(-2) as isize;
    let min_num_patches = full_config
        .get("min_num_patches")
        .and_then(|v| v.as_u64())
        .unwrap_or(vision_config.num_patches as u64) as usize;
    let max_num_patches = full_config
        .get("max_num_patches")
        .and_then(|v| v.as_u64())
        .unwrap_or((vision_config.image_size / vision_config.patch_size).pow(2) as u64)
        as usize;

    let mut weights = remap_phi4_siglip_weights(load_vlm_weights_common(model_path, None)?);
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    let text_model = models::Phi3Model::from_weights(&weights, &text_config)
        .map_err(|e| anyhow::anyhow!("Failed to load Phi4-SigLIP text model: {}", e))?;
    let vision_tower = Phi4SigLipVisionEncoder::from_weights(
        &weights,
        &vision_config,
        "vision_tower.vision_tower.vision_model",
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Phi4-SigLIP vision tower: {}", e))?;

    let mm_projector_linear1 = mlxcel_core::layers::UnifiedLinear::from_weights(
        &weights,
        "mm_projector_linear1",
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Phi4-SigLIP mm_projector_linear1: {}", e))?;
    let mm_projector_linear2 = mlxcel_core::layers::UnifiedLinear::from_weights(
        &weights,
        "mm_projector_linear2",
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Phi4-SigLIP mm_projector_linear2: {}", e))?;

    let processor =
        Phi4SigLipProcessor::new(vision_config.patch_size, min_num_patches, max_num_patches);

    let eos_token_ids = match full_config.get("eos_token_id") {
        Some(Value::Array(values)) => values
            .iter()
            .filter_map(|value| value.as_i64().map(|id| id as i32))
            .collect(),
        Some(Value::Number(value)) => value
            .as_i64()
            .map(|id| vec![id as i32])
            .unwrap_or_else(Vec::new),
        _ => Vec::new(),
    };
    let _ = mm_hidden_size;

    let vlm = vision::Phi4SigLipVLModel {
        text_model,
        vision_tower,
        mm_projector_linear1,
        mm_projector_linear2,
        processor,
        select_layer,
        eos_token_ids,
    };

    Ok(LoadedModel::Phi4SigLipVLM(vlm))
}

pub(super) fn rewrite_phi3_weight_key(key: &str) -> Option<String> {
    if key.contains("position_ids") {
        None
    } else if let Some(rest) = key.strip_prefix("model.vision_embed_tokens.img_processor.") {
        Some(format!("vision_tower.{}", rest))
    } else if let Some(rest) = key.strip_prefix("model.vision_embed_tokens.img_projection.0.") {
        Some(format!("img_projection.0.{}", rest))
    } else if let Some(rest) = key.strip_prefix("model.vision_embed_tokens.img_projection.2.") {
        Some(format!("img_projection.2.{}", rest))
    } else if key == "model.vision_embed_tokens.glb_GN" {
        Some("glb_GN".to_string())
    } else if key == "model.vision_embed_tokens.sub_GN" {
        Some("sub_GN".to_string())
    } else {
        Some(key.to_string())
    }
}

pub(super) fn should_transpose_phi3_patch_embedding(shape: &[i32]) -> bool {
    // A 4D weight that is not already MLX channel-last is PyTorch layout and
    // must be transposed. Delegates to the shared layout guard (issue #428);
    // for a non-4D shape `conv2d_weight_is_channel_last` is `false`, so this
    // returns `false` (no transpose), preserving the original behavior.
    shape.len() == 4 && !crate::loading::conv2d_weight_is_channel_last(shape)
}

fn remap_phi3_weights(raw_weights: WeightMap) -> WeightMap {
    let mut weights = WeightMap::new();
    for (key, value) in raw_weights {
        let Some(new_key) = rewrite_phi3_weight_key(&key) else {
            continue;
        };

        let mapped_value = if new_key.contains("patch_embedding.weight")
            && should_transpose_phi3_patch_embedding(&mlxcel_core::array_shape(&value))
        {
            mlxcel_core::transpose_axes(&value, &[0, 2, 3, 1])
        } else {
            value
        };

        weights.insert(new_key, mapped_value);
    }
    weights
}

pub(super) fn phi3_num_crops(full_config: &Value, preprocessor_config: Option<&Value>) -> usize {
    if let Some(config) = preprocessor_config {
        return config
            .get("num_crops")
            .and_then(|v| v.as_u64())
            .unwrap_or(4) as usize;
    }

    full_config
        .get("vision_config")
        .and_then(|vc| vc.get("num_crops"))
        .and_then(|v| v.as_u64())
        .unwrap_or(16) as usize
}

pub(crate) fn load_phi3_vlm(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::siglip::SigLipVisionModel;
    use vision::processors::phi3_v::Phi3VProcessor;

    let (config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let text_args: models::phi3::ModelArgs = parse_vlm_config(&config_str, "text config")?;

    let image_dim_out = phi3_vision_config().hidden_size;
    let mut weights = remap_phi3_weights(load_vlm_weights_common(model_path, None)?);
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    let text_model = models::Phi3Model::from_weights(&weights, &text_args)
        .map_err(|e| anyhow::anyhow!("Failed to load text model: {}", e))?;

    let vision_encoder = SigLipVisionModel::from_weights(
        &weights,
        &phi3_vision_config(),
        "vision_tower.vision_model",
    )
    .map_err(|e| anyhow::anyhow!("Failed to load vision encoder: {}", e))?
    .with_feature_selection(-2, "default".to_string());

    let glb_gn = weights
        .get("glb_GN")
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| anyhow::anyhow!("glb_GN weight not found"))?;
    let sub_gn = weights
        .get("sub_GN")
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| anyhow::anyhow!("sub_GN weight not found"))?;

    let group_size = text_args.group_size();
    let bits = text_args.bits();
    let img_proj_linear1 = mlxcel_core::layers::UnifiedLinear::from_weights(
        &weights,
        "img_projection.0",
        group_size,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load img_projection.0: {}", e))?;
    let img_proj_linear2 = mlxcel_core::layers::UnifiedLinear::from_weights(
        &weights,
        "img_projection.2",
        group_size,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load img_projection.2: {}", e))?;

    let preprocessor_config = read_optional_model_json(model_path, "preprocessor_config.json");
    let processor = Phi3VProcessor::new(phi3_num_crops(&full_config, preprocessor_config.as_ref()));

    let vlm = vision::Phi3VLModel {
        text_model,
        vision_encoder,
        glb_gn,
        sub_gn,
        img_proj_linear1,
        img_proj_linear2,
        processor,
        image_dim_out,
    };

    Ok(LoadedModel::Phi3VLM(vlm))
}

pub(super) fn cap_molmo2_vit_num_layers(num_layers: usize) -> usize {
    num_layers.min(25)
}

pub(super) fn parse_molmo2_vit_layers(adapter_config: &Value) -> Vec<i32> {
    adapter_config
        .get("vit_layers")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_i64().map(|n| n as i32))
                .collect()
        })
        .unwrap_or_else(|| vec![-3, -9])
}

/// Resolve adapter layer indices against the checkpoint's declared ViT depth.
///
/// Molmo2 declares 27 logical layers but the pinned adapter selects `[-3, -9]`
/// and therefore persists only the first 25 blocks. Resolving after truncating
/// to the persisted execution depth would silently select `[22, 16]` instead
/// of the canonical `[24, 18]`.
pub(super) fn resolve_molmo2_vit_layers(
    declared_layers: usize,
    configured_layers: &[i32],
) -> Result<Vec<usize>, String> {
    if declared_layers == 0 {
        return Err("Molmo2 ViT must declare at least one layer".to_string());
    }
    if configured_layers.is_empty() {
        return Err("Molmo2 adapter must select at least one ViT layer".to_string());
    }
    configured_layers
        .iter()
        .enumerate()
        .map(|(index, &layer)| {
            let resolved = if layer < 0 {
                i64::try_from(declared_layers)
                    .map_err(|_| "Molmo2 declared ViT layer count does not fit i64".to_string())?
                    + i64::from(layer)
            } else {
                i64::from(layer)
            };
            usize::try_from(resolved)
                .ok()
                .filter(|&resolved| resolved < declared_layers)
                .ok_or_else(|| {
                    format!(
                        "Molmo2 vit_layers[{index}]={layer} resolves outside [0,{declared_layers})"
                    )
                })
        })
        .collect()
}

pub(super) fn molmo2_vit_execution_depth(selected_layers: &[usize]) -> Result<usize, String> {
    selected_layers
        .iter()
        .copied()
        .max()
        .and_then(|layer| layer.checked_add(1))
        .ok_or_else(|| "Molmo2 adapter must select at least one ViT layer".to_string())
}

pub(super) fn rewrite_molmo2_weight_key(key: &str) -> String {
    let mut new_key = key.to_string();
    if new_key.starts_with("model.transformer.") {
        new_key = new_key.replacen("model.transformer.", "language_model.model.", 1);
    }
    if new_key.starts_with("model.vision_backbone.") {
        new_key = new_key.replacen("model.vision_backbone.", "vision_tower.", 1);
    }
    if new_key.starts_with("lm_head.") {
        new_key = new_key.replacen("lm_head.", "language_model.lm_head.", 1);
    }
    new_key.replace(".transformer.resblocks.", ".transformer.")
}

fn remap_molmo2_weights(raw_weights: WeightMap) -> WeightMap {
    let mut weights = WeightMap::new();
    for (key, value) in raw_weights {
        weights.insert(rewrite_molmo2_weight_key(&key), value);
    }
    weights
}

pub(super) fn molmo2_max_crops(preprocessor_config: Option<&Value>) -> usize {
    preprocessor_config
        .and_then(|config| config.get("max_crops"))
        .and_then(|v| v.as_u64())
        .unwrap_or(8) as usize
}

/// Rewrite original-HF Molmo v1 weight keys to the standard mlx-vlm layout.
///
/// Unlike Molmo2, v1 keeps the `.transformer.resblocks.N` vision path intact
/// (the encoder loads from that exact prefix). mlx-vlm checkpoints already use
/// the target naming, in which case this is a no-op per key.
pub(super) fn rewrite_molmo_weight_key(key: &str) -> String {
    let mut new_key = key.to_string();
    if new_key.starts_with("model.transformer.") {
        new_key = new_key.replacen("model.transformer.", "language_model.model.", 1);
    }
    if new_key.starts_with("model.vision_backbone.") {
        new_key = new_key.replacen("model.vision_backbone.", "vision_tower.", 1);
    }
    new_key
}

fn remap_molmo_weights(raw_weights: WeightMap) -> WeightMap {
    let mut weights = WeightMap::new();
    for (key, value) in raw_weights {
        weights.insert(rewrite_molmo_weight_key(&key), value);
    }
    weights
}

/// Read a vision config field with a reference default. Molmo-7B ships an almost
/// empty `vision_config`, so most fields fall back to the dataclass defaults.
pub(super) fn molmo_vision_i32(vision_config: &Value, key: &str, default: i32) -> i32 {
    vision_config
        .get(key)
        .and_then(|v| v.as_i64())
        .unwrap_or(default as i64) as i32
}

pub(crate) fn load_molmo_vlm(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::molmo::{MolmoVisionConfig, MolmoVisionModel};
    use vision::processors::molmo::{MolmoImageTokens, MolmoProcessor};

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;

    // Text config: Molmo-7B is flat (text fields at the top level). The
    // MolmoTextConfig serde defaults + aliases tolerate both flat and nested
    // `text_config` schemas.
    let mut text_config_value = full_config
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| full_config.clone());
    inherit_quantization_if_missing(&mut text_config_value, &full_config)?;
    let text_config: models::molmo::MolmoTextConfig = serde_json::from_value(text_config_value)
        .map_err(|e| anyhow::anyhow!("Failed to parse Molmo text config: {}", e))?;

    // Vision config: apply reference `VisionConfig` defaults for the many fields
    // Molmo-7B omits from its minimal `vision_config`.
    let empty = Value::Object(Default::default());
    let vision_config = full_config.get("vision_config").unwrap_or(&empty);
    let mut vit_layers = full_config
        .get("vit_layers")
        .or_else(|| vision_config.get("vit_layers"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_i64().map(|n| n as i32))
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| vec![-2, -9]);
    if vit_layers.is_empty() {
        vit_layers = vec![-2, -9];
    }

    let image_patch_size = molmo_vision_i32(vision_config, "image_patch_size", 14) as usize;
    let image_default_input = vision_config
        .get("image_default_input_size")
        .and_then(|v| v.as_array())
        .and_then(|a| {
            let h = a.first()?.as_i64()? as i32;
            let w = a.get(1)?.as_i64()? as i32;
            Some((h, w))
        })
        .unwrap_or((336, 336));
    let patch_h = image_default_input.0 / image_patch_size as i32;
    let patch_w = image_default_input.1 / image_patch_size as i32;

    let vision_cfg = MolmoVisionConfig {
        image_num_layers: molmo_vision_i32(vision_config, "image_num_layers", 23) as usize,
        image_emb_dim: molmo_vision_i32(vision_config, "image_emb_dim", 1024),
        image_num_heads: molmo_vision_i32(vision_config, "image_num_heads", 16),
        image_num_kv_heads: molmo_vision_i32(vision_config, "image_num_key_value_heads", 16),
        image_head_dim: molmo_vision_i32(vision_config, "image_head_dim", 64),
        image_num_pos: molmo_vision_i32(vision_config, "image_num_pos", 577) as usize,
        image_norm_eps: vision_config
            .get("image_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-5) as f32,
        image_num_patch: (patch_h, patch_w),
        image_pooling_h: molmo_vision_i32(vision_config, "image_pooling_h", 2),
        image_pooling_w: molmo_vision_i32(vision_config, "image_pooling_w", 2),
        vit_layers,
        group_size: text_config.group_size(),
        bits: text_config.bits(),
    };

    // Load + remap weights, then convert plain bf16 -> f16 on Apple Silicon
    // (keeping quantization scales/biases as bf16). `load_vlm_weights_common`
    // skips conversion because the model is quantized.
    let mut weights = remap_molmo_weights(load_vlm_weights_common(model_path, None)?);
    let hw = mlxcel_core::hardware::get_hardware();
    if hw.is_apple_silicon() {
        let had_bf16 = models::convert_bf16_weights_with_keep(&mut weights, |key| {
            key.ends_with(".scales") || key.ends_with(".biases")
        });
        if had_bf16 {
            models::warn_bf16_precision();
        }
    }
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    let text_model =
        models::MolmoModel::from_weights(&weights, &text_config, "language_model.model")
            .map_err(|e| anyhow::anyhow!("Failed to load Molmo text model: {}", e))?;

    let vision_tower = MolmoVisionModel::from_weights(&weights, "vision_tower", vision_cfg)
        .map_err(|e| anyhow::anyhow!("Failed to load Molmo vision model: {}", e))?;

    // Processor configuration (preprocessor_config.json drives crop/margin/mean).
    let preprocessor_config = read_optional_model_json(model_path, "preprocessor_config.json");
    let max_crops = preprocessor_config
        .as_ref()
        .and_then(|c| c.get("max_crops"))
        .and_then(|v| v.as_u64())
        .unwrap_or(12) as usize;
    let overlap = preprocessor_config
        .as_ref()
        .and_then(|c| c.get("overlap_margins"))
        .and_then(|v| v.as_array())
        .and_then(|a| {
            let l = a.first()?.as_u64()? as usize;
            let r = a.get(1)?.as_u64()? as usize;
            Some((l, r))
        });
    let base_size = preprocessor_config
        .as_ref()
        .and_then(|c| c.get("base_image_input_size"))
        .and_then(|v| v.as_array())
        .and_then(|a| {
            let h = a.first()?.as_u64()? as usize;
            let w = a.get(1)?.as_u64()? as usize;
            Some((h, w))
        });
    let token_len = preprocessor_config.as_ref().and_then(|c| {
        let h = c.get("image_token_length_h")?.as_u64()? as usize;
        let w = c.get("image_token_length_w")?.as_u64()? as usize;
        Some((h, w))
    });
    let mean = read_clip_triple(preprocessor_config.as_ref(), "image_mean");
    let std = read_clip_triple(preprocessor_config.as_ref(), "image_std");

    let tokens = MolmoImageTokens::default();
    let processor = MolmoProcessor::new(
        max_crops,
        overlap,
        Some(image_patch_size),
        base_size,
        token_len,
        mean,
        std,
        tokens,
    );

    let vlm = vision::MolmoVLModel {
        text_model,
        vision_tower,
        processor,
    };

    Ok(LoadedModel::MolmoVLM(vlm))
}

/// Read a 3-element CLIP normalization triple from the preprocessor config.
pub(super) fn read_clip_triple(config: Option<&Value>, key: &str) -> Option<[f32; 3]> {
    config
        .and_then(|c| c.get(key))
        .and_then(|v| v.as_array())
        .and_then(|a| {
            let x = a.first()?.as_f64()? as f32;
            let y = a.get(1)?.as_f64()? as f32;
            let z = a.get(2)?.as_f64()? as f32;
            Some([x, y, z])
        })
}

fn molmo2_vision_config_sections(full_config: &Value) -> (&Value, &Value) {
    // Official Molmo2 exports carry an empty `vision_config` compatibility
    // object alongside the authoritative top-level sections. Prefer those
    // explicit sections so the empty wrapper cannot trigger fallback depths.
    let nested = full_config.get("vision_config");
    let vit_config = full_config
        .get("vit_config")
        .or_else(|| nested.and_then(|config| config.get("vit_config")))
        .or_else(|| nested.filter(|config| config.get("num_hidden_layers").is_some()))
        .unwrap_or(full_config);
    let adapter_config = full_config
        .get("adapter_config")
        .or_else(|| nested.and_then(|config| config.get("adapter_config")))
        .or_else(|| nested.filter(|config| config.get("vit_layers").is_some()))
        .unwrap_or(full_config);
    (vit_config, adapter_config)
}

fn build_molmo2_vision_model(
    weights: &WeightMap,
    full_config: &Value,
    text_hidden_size: usize,
) -> Result<vision::encoders::molmo2::Molmo2VisionModel> {
    use vision::encoders::molmo2::Molmo2VisionModel;

    let (vit_config, adapter_config) = molmo2_vision_config_sections(full_config);
    let vit_hidden_act = vit_config
        .get("hidden_act")
        .and_then(Value::as_str)
        .unwrap_or("gelu_pytorch_tanh");
    if vit_hidden_act != "gelu_pytorch_tanh" {
        return Err(anyhow::anyhow!(
            "Molmo2 vision hidden_act `{vit_hidden_act}` is unsupported; expected `gelu_pytorch_tanh`"
        ));
    }

    // Resolve negative adapter indices against the declared depth before
    // deriving the smaller prefix of blocks that the checkpoint must execute.
    let vit_declared_num_layers = vit_config
        .get("num_hidden_layers")
        .and_then(|v| v.as_u64())
        .unwrap_or(25) as usize;
    let vit_layers = resolve_molmo2_vit_layers(
        vit_declared_num_layers,
        &parse_molmo2_vit_layers(adapter_config),
    )
    .map_err(anyhow::Error::msg)?;
    let vit_num_layers = molmo2_vit_execution_depth(&vit_layers).map_err(anyhow::Error::msg)?;
    let vit_hidden_size = vit_config
        .get("hidden_size")
        .and_then(|v| v.as_i64())
        .unwrap_or(1152) as i32;
    let vit_intermediate_size = vit_config
        .get("intermediate_size")
        .and_then(|v| v.as_i64())
        .unwrap_or(4304) as i32;
    let vit_num_heads = vit_config
        .get("num_attention_heads")
        .and_then(|v| v.as_i64())
        .unwrap_or(16) as i32;
    let vit_num_kv_heads = vit_config
        .get("num_key_value_heads")
        .and_then(|v| v.as_i64())
        .unwrap_or(16) as i32;
    let vit_head_dim = vit_config
        .get("head_dim")
        .and_then(|v| v.as_i64())
        .unwrap_or(72) as i32;
    let vit_image_num_pos = vit_config
        .get("image_num_pos")
        .and_then(|v| v.as_u64())
        .unwrap_or(729) as usize;
    let vit_layer_norm_eps = vit_config
        .get("layer_norm_eps")
        .and_then(|v| v.as_f64())
        .unwrap_or(1e-6) as f32;
    let vit_float32_attention = vit_config
        .get("float32_attention")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let adapter_hidden_size = adapter_config
        .get("hidden_size")
        .and_then(|v| v.as_i64())
        .unwrap_or(1152) as i32;
    let adapter_intermediate_size = adapter_config
        .get("intermediate_size")
        .and_then(|v| v.as_i64())
        .unwrap_or(9728) as i32;
    let adapter_text_hidden_size = adapter_config
        .get("text_hidden_size")
        .and_then(|v| v.as_i64())
        .unwrap_or(text_hidden_size as i64) as i32;
    let adapter_num_heads = adapter_config
        .get("num_attention_heads")
        .and_then(|v| v.as_i64())
        .unwrap_or(16) as i32;
    let adapter_num_kv_heads = adapter_config
        .get("num_key_value_heads")
        .and_then(|v| v.as_i64())
        .unwrap_or(16) as i32;
    let adapter_head_dim = adapter_config
        .get("head_dim")
        .and_then(|v| v.as_i64())
        .unwrap_or(72) as i32;
    let adapter_float32_attention = adapter_config
        .get("float32_attention")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let pooling_attention_mask = adapter_config
        .get("pooling_attention_mask")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let (group_size, bits) = parse_quantization_params(full_config);
    let group_size = if group_size > 0 { group_size } else { 64 };
    let bits = if bits > 0 { bits } else { 4 };

    Molmo2VisionModel::from_weights(
        weights,
        "vision_tower",
        vit_num_layers,
        vit_hidden_size,
        vit_intermediate_size,
        vit_num_heads,
        vit_num_kv_heads,
        vit_head_dim,
        vit_image_num_pos,
        vit_layer_norm_eps,
        vit_float32_attention,
        adapter_hidden_size,
        adapter_intermediate_size,
        adapter_text_hidden_size,
        adapter_num_heads,
        adapter_num_kv_heads,
        adapter_head_dim,
        adapter_float32_attention,
        &vit_layers,
        pooling_attention_mask,
        group_size,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load vision model: {}", e))
}

fn build_molmo2_processor(model_path: &Path) -> vision::processors::molmo2::Molmo2Processor {
    let preprocessor_config = read_optional_model_json(model_path, "preprocessor_config.json");
    vision::processors::molmo2::Molmo2Processor::new(
        molmo2_max_crops(preprocessor_config.as_ref()),
        None,
        None,
        None,
        None,
    )
}

/// Vision-only MLX reference used by the ignored Molmo2 XLA parity gate.
///
/// This diagnostics surface filters the checkpoint before loading and never
/// constructs the text decoder, LM head, or text embedding tables.
#[cfg(any(test, feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
#[cfg_attr(test, allow(dead_code))]
pub struct Molmo2XlaVisionReference {
    vision_tower: vision::encoders::molmo2::Molmo2VisionModel,
    processor: vision::processors::molmo2::Molmo2Processor,
    image_patch_id: i32,
    text_hidden_size: usize,
}

/// Eager MLX projection and the exact processor payload that produced it.
#[cfg(any(test, feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
#[cfg_attr(test, allow(dead_code))]
pub struct Molmo2XlaVisionReferenceProjection {
    pub processed: vision::processors::molmo2::Molmo2ProcessorOutput,
    pub values: Vec<f32>,
    pub shape: [usize; 2],
    pub active_groups: Vec<usize>,
    pub stages: Vec<Molmo2XlaVisionReferenceStage>,
}

#[cfg(any(test, feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
#[cfg_attr(test, allow(dead_code))]
pub struct Molmo2XlaVisionReferenceStage {
    pub name: String,
    pub values: Vec<f32>,
    pub shape: Vec<usize>,
}

#[cfg(any(test, feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
#[cfg_attr(test, allow(dead_code))]
impl Molmo2XlaVisionReference {
    pub fn image_patch_id(&self) -> i32 {
        self.image_patch_id
    }

    pub fn text_hidden_size(&self) -> usize {
        self.text_hidden_size
    }

    pub fn project(
        &self,
        image: &image::DynamicImage,
    ) -> Result<Molmo2XlaVisionReferenceProjection> {
        let processed = self.processor.preprocess_image(image);
        let [crops, patches, patch_dim] = processed.pixel_values_shape;
        let [groups, group_size] = processed.image_token_pooling_shape;
        let active_groups = processed
            .image_token_pooling
            .chunks_exact(group_size as usize)
            .enumerate()
            .filter_map(|(group, values)| values.iter().any(|&value| value >= 0).then_some(group))
            .collect::<Vec<_>>();
        let images =
            mlxcel_core::from_slice_f32(&processed.pixel_values, &[1, crops, patches, patch_dim]);
        let pooling =
            mlxcel_core::from_slice_i32(&processed.image_token_pooling, &[1, groups, group_size]);
        #[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
        let (projected, stages) = {
            let (projected, diagnostics) = self.vision_tower.forward_diagnostics(&images, &pooling);
            let stages = diagnostics
                .stages
                .into_iter()
                .map(|stage| {
                    let tensor = mlxcel_core::astype(&stage.tensor, mlxcel_core::dtype::FLOAT32);
                    let shape = mlxcel_core::array_shape(&tensor)
                        .into_iter()
                        .map(|dimension| {
                            usize::try_from(dimension).map_err(|_| {
                                anyhow::anyhow!(
                                    "Molmo2 MLX stage {} has a negative dimension",
                                    stage.name
                                )
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let raw = mlxcel_core::try_array_to_raw_bytes(&tensor).map_err(|error| {
                        anyhow::anyhow!("Failed to export Molmo2 MLX stage {}: {error}", stage.name)
                    })?;
                    if raw.len() != shape.iter().product::<usize>() * std::mem::size_of::<f32>() {
                        return Err(anyhow::anyhow!(
                            "Molmo2 MLX stage {} byte count disagrees with shape {shape:?}",
                            stage.name
                        ));
                    }
                    Ok(Molmo2XlaVisionReferenceStage {
                        name: stage.name,
                        values: raw
                            .chunks_exact(4)
                            .map(|chunk| {
                                f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                            })
                            .collect(),
                        shape,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            (projected, stages)
        };
        #[cfg(not(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu")))]
        let (projected, stages) = (
            self.vision_tower.forward(&images, &pooling),
            Vec::<Molmo2XlaVisionReferenceStage>::new(),
        );
        let projected = mlxcel_core::astype(&projected, mlxcel_core::dtype::FLOAT32);
        let raw = mlxcel_core::try_array_to_raw_bytes(&projected)
            .map_err(|error| anyhow::anyhow!("Failed to export Molmo2 MLX projection: {error}"))?;
        if !raw.len().is_multiple_of(4) {
            return Err(anyhow::anyhow!(
                "Molmo2 MLX projection byte count is not f32-aligned"
            ));
        }
        let dimensions = mlxcel_core::array_shape(&projected);
        if dimensions.len() != 2 {
            return Err(anyhow::anyhow!(
                "Molmo2 MLX projection shape must be rank 2, got {dimensions:?}"
            ));
        }
        let shape = [
            usize::try_from(dimensions[0])
                .map_err(|_| anyhow::anyhow!("Molmo2 MLX projection has a negative row count"))?,
            usize::try_from(dimensions[1]).map_err(|_| {
                anyhow::anyhow!("Molmo2 MLX projection has a negative hidden dimension")
            })?,
        ];
        let values = raw
            .chunks_exact(4)
            .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect::<Vec<_>>();
        if shape != [active_groups.len(), self.text_hidden_size]
            || values.len() != shape[0] * shape[1]
        {
            return Err(anyhow::anyhow!(
                "Molmo2 MLX projection shape {shape:?} disagrees with {} active groups and hidden size {}",
                active_groups.len(),
                self.text_hidden_size
            ));
        }
        Ok(Molmo2XlaVisionReferenceProjection {
            processed,
            values,
            shape,
            active_groups,
            stages,
        })
    }
}

/// Load only Molmo2's eager vision encoder/projector for diagnostics.
#[cfg(any(test, feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
#[cfg_attr(test, allow(dead_code))]
pub fn load_molmo2_xla_vision_reference(model_path: &Path) -> Result<Molmo2XlaVisionReference> {
    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    if full_config.get("model_type").and_then(Value::as_str) != Some("molmo2") {
        return Err(anyhow::anyhow!(
            "{} is not a Molmo2 checkpoint",
            model_path.display()
        ));
    }
    let text_hidden_size = full_config
        .get("text_config")
        .and_then(|text| text.get("hidden_size"))
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow::anyhow!("Molmo2 text_config.hidden_size is required"))?
        as usize;
    let mut raw_weights = models::load_weights_from_dir_with_filter(
        model_path,
        |name| name.starts_with("vision_tower.") || name.starts_with("model.vision_backbone."),
        false,
    )
    .map_err(anyhow::Error::msg)?;
    super::finish_vlm_weights_common(model_path, &mut raw_weights, None, false)?;
    let weights = remap_molmo2_weights(raw_weights);
    let vision_tower = build_molmo2_vision_model(&weights, &full_config, text_hidden_size)?;
    let image_patch_id = full_config
        .get("image_patch_id")
        .and_then(Value::as_i64)
        .unwrap_or(151938) as i32;
    Ok(Molmo2XlaVisionReference {
        vision_tower,
        processor: build_molmo2_processor(model_path),
        image_patch_id,
        text_hidden_size,
    })
}

pub(crate) fn load_molmo2_vlm(model_path: &Path) -> Result<LoadedModel> {
    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;

    let mut text_config_value = full_config
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| full_config.clone());
    inherit_quantization_if_missing(&mut text_config_value, &full_config)?;
    let text_config: models::molmo2::Molmo2TextConfig =
        serde_json::from_value(text_config_value)
            .map_err(|e| anyhow::anyhow!("Failed to parse text config: {}", e))?;

    let image_patch_id = full_config
        .get("image_patch_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(151938) as i32;
    let image_end_token_id = full_config
        .get("image_end_token_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(151937) as i32;

    let mut weights = remap_molmo2_weights(load_vlm_weights_common(model_path, None)?);
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    let text_model =
        models::Molmo2Model::from_weights(&weights, &text_config, "language_model.model")
            .map_err(|e| anyhow::anyhow!("Failed to load text model: {}", e))?;

    let vision_tower = build_molmo2_vision_model(&weights, &full_config, text_config.hidden_size)?;
    let processor = build_molmo2_processor(model_path);

    let vlm = vision::Molmo2VLModel {
        text_model,
        vision_tower,
        processor,
        image_patch_id,
        image_end_token_id,
    };

    Ok(LoadedModel::Molmo2VLM(vlm))
}

pub(crate) fn load_molmo_point_vlm(model_path: &Path) -> Result<LoadedModel> {
    use vision::encoders::molmo_point::{MolmoPointConnector, PointPredictor};
    use vision::encoders::molmo2::Molmo2VisionTransformer;
    use vision::molmo_point_vl::{MolmoPointConfig, MolmoPointVLModel};
    use vision::processors::molmo2::Molmo2Processor;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;

    // Parse text config
    let mut text_config_value = full_config
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| full_config.clone());
    inherit_quantization_if_missing(&mut text_config_value, &full_config)?;
    let text_config: models::molmo2::Molmo2TextConfig =
        serde_json::from_value(text_config_value)
            .map_err(|e| anyhow::anyhow!("Failed to parse text config: {e}"))?;

    // Parse vision config (may be in vit_config or vision_config)
    let vit_config = full_config
        .get("vit_config")
        .or_else(|| full_config.get("vision_config"))
        .unwrap_or(&full_config);

    // Parse adapter config
    let adapter_config = full_config.get("adapter_config").unwrap_or(&full_config);

    // ViT parameters
    let vit_num_layers = cap_molmo2_vit_num_layers(
        vit_config
            .get("num_hidden_layers")
            .and_then(|v| v.as_u64())
            .unwrap_or(27) as usize,
    );
    let vit_hidden_size = vit_config
        .get("hidden_size")
        .and_then(|v| v.as_i64())
        .unwrap_or(1152) as i32;
    let vit_intermediate_size = vit_config
        .get("intermediate_size")
        .and_then(|v| v.as_i64())
        .unwrap_or(4304) as i32;
    let vit_num_heads = vit_config
        .get("num_attention_heads")
        .and_then(|v| v.as_i64())
        .unwrap_or(16) as i32;
    let vit_num_kv_heads = vit_config
        .get("num_key_value_heads")
        .and_then(|v| v.as_i64())
        .unwrap_or(16) as i32;
    let vit_head_dim = vit_config
        .get("head_dim")
        .and_then(|v| v.as_i64())
        .unwrap_or(72) as i32;
    let vit_image_num_pos = vit_config
        .get("image_num_pos")
        .and_then(|v| v.as_u64())
        .unwrap_or(729) as usize;
    let vit_layer_norm_eps = vit_config
        .get("layer_norm_eps")
        .and_then(|v| v.as_f64())
        .unwrap_or(1e-6) as f32;

    // Adapter parameters
    let adapter_num_heads = adapter_config
        .get("num_attention_heads")
        .and_then(|v| v.as_i64())
        .unwrap_or(16) as i32;
    let adapter_num_kv_heads = adapter_config
        .get("num_key_value_heads")
        .and_then(|v| v.as_i64())
        .unwrap_or(16) as i32;
    let adapter_head_dim = adapter_config
        .get("head_dim")
        .and_then(|v| v.as_i64())
        .unwrap_or(72) as i32;
    let pooling_attention_mask = adapter_config
        .get("pooling_attention_mask")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let positional_embeddings_size = adapter_config
        .get("positional_embeddings")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);

    // Resolve vit_layers (may be in adapter_config)
    let vit_layers_raw = parse_molmo2_vit_layers(adapter_config);
    let vit_layers_resolved: Vec<usize> = vit_layers_raw
        .iter()
        .map(|&layer| {
            if layer < 0 {
                (layer + vit_num_layers as i32) as usize
            } else {
                layer as usize
            }
        })
        .collect();

    // Truncate ViT to only the layers we need
    let last_layer_needed = *vit_layers_resolved.iter().max().unwrap_or(&0) + 1;
    let actual_vit_layers = last_layer_needed.min(vit_num_layers);

    // Model-level config
    let image_patch_id = full_config
        .get("image_patch_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(151938) as i32;
    let image_end_token_id = full_config
        .get("image_end_token_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(151937) as i32;
    let image_non_indexable_patch_id = full_config
        .get("image_non_indexable_patch_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(151942) as i32;
    let patch_token_id = full_config
        .get("patch_token_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(151947) as i32;
    let subpatch_token_id = full_config
        .get("subpatch_token_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(151948) as i32;
    let location_token_id = full_config
        .get("location_token_id")
        .and_then(|v| v.as_i64())
        .unwrap_or(151949) as i32;
    let no_more_points_class = full_config
        .get("no_more_points_class")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let norm_logits = full_config
        .get("norm_logits")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let patch_location = full_config
        .get("patch_location")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let patch_embed_dim = full_config
        .get("patch_embed_dim")
        .and_then(|v| v.as_i64())
        .unwrap_or(512) as i32;
    let layer_norm_x = full_config
        .get("layer_norm_x")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let token_prediction_rotary = full_config
        .get("token_prediction_rotary")
        .and_then(|v| v.as_str())
        .unwrap_or("one_d");
    let token_prediction_rotary_theta = full_config
        .get("token_prediction_rotary_theta")
        .and_then(|v| v.as_f64())
        .unwrap_or(50000.0) as f32;

    // Load and remap weights
    let weights = remap_molmo_point_weights(load_vlm_weights_common(model_path, None)?);

    // Load language model (uses Molmo2 text config)
    let language_model =
        models::molmo_point::MolmoPointLanguageModel::from_weights(&weights, &text_config, "lm")
            .map_err(|e| anyhow::anyhow!("Failed to load language model: {e}"))?;

    // Load vision model (ViT, possibly truncated)
    let vision_model = Molmo2VisionTransformer::from_weights(
        &weights,
        "vision_model",
        actual_vit_layers,
        vit_hidden_size,
        vit_intermediate_size,
        vit_num_heads,
        vit_num_kv_heads,
        vit_head_dim,
        vit_image_num_pos,
        vit_layer_norm_eps,
        true, // float32_attention
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|e| anyhow::anyhow!("Failed to load vision model: {e}"))?;

    // Load connector
    let connector = MolmoPointConnector::from_weights(
        &weights,
        "connector",
        adapter_num_heads,
        adapter_num_kv_heads,
        adapter_head_dim,
        positional_embeddings_size,
        pooling_attention_mask,
        text_config.group_size(),
        text_config.bits(),
    )
    .map_err(|e| anyhow::anyhow!("Failed to load connector: {e}"))?;

    // Load point predictor
    let point_predictor = PointPredictor::from_weights(
        &weights,
        "point_predictor",
        text_config.layer_norm_eps,
        layer_norm_x,
        token_prediction_rotary,
        token_prediction_rotary_theta,
        patch_embed_dim,
        patch_location.is_some(),
    )
    .map_err(|e| anyhow::anyhow!("Failed to load point predictor: {e}"))?;

    // Load ViT feature embedding (vit_dim -> llm_dim)
    let build_vit_embedding =
        mlxcel_core::layers::Linear::from_weights(&weights, "build_vit_embedding")
            .map_err(|e| anyhow::anyhow!("Failed to load build_vit_embedding: {e}"))?;

    // Processor
    let preprocessor_config = read_optional_model_json(model_path, "preprocessor_config.json");
    let max_crops = preprocessor_config
        .as_ref()
        .and_then(|c| c.get("max_crops"))
        .and_then(|v| v.as_u64())
        .unwrap_or(24) as usize;
    let processor = Molmo2Processor::new(max_crops, None, None, None, None);

    let config = MolmoPointConfig {
        image_patch_id,
        image_end_token_id,
        image_non_indexable_patch_id,
        patch_token_id,
        subpatch_token_id,
        location_token_id,
        no_more_points_class,
        norm_logits,
        patch_location,
        vit_layers: vit_layers_raw,
        hidden_size: text_config.hidden_size as i32,
    };

    let vlm = MolmoPointVLModel {
        language_model,
        vision_model,
        connector,
        point_predictor,
        build_vit_embedding,
        processor,
        config,
        vit_layers: vit_layers_resolved,
    };

    Ok(LoadedModel::MolmoPointVLM(vlm))
}

/// Remap Molmo-Point weight keys from HuggingFace format.
///
/// HF keys:
///   model.transformer.* -> lm.model.*
///   model.lm_head.* -> lm.lm_head.*
///   model.vit.transformer.resblocks.* -> vision_model.resblocks.*
///   model.vit.* -> vision_model.*
fn remap_molmo_point_weights(raw_weights: WeightMap) -> WeightMap {
    let mut weights = WeightMap::new();
    for (key, value) in raw_weights {
        let mut new_key = key.clone();

        // Strip "model." prefix
        if new_key.starts_with("model.") {
            new_key = new_key[6..].to_string();
        }

        // lm_head -> lm.lm_head
        if new_key.starts_with("lm_head.") {
            new_key = format!("lm.{new_key}");
        }

        // transformer.* -> lm.model.*
        if new_key.starts_with("transformer.") {
            new_key = format!("lm.model.{}", &new_key[12..]);
        }

        // vit.transformer.resblocks -> vision_model.transformer
        new_key = new_key.replace("vit.transformer.resblocks", "vision_model.transformer");

        // vit.* -> vision_model.* (remaining keys)
        if new_key.starts_with("vit.") {
            new_key = format!("vision_model.{}", &new_key[4..]);
        }

        // Cast float32 weights to float16
        let dtype = mlxcel_core::array_dtype(&value);
        let value = if dtype == mlxcel_core::dtype::FLOAT32 {
            mlxcel_core::astype(&value, mlxcel_core::dtype::FLOAT16)
        } else {
            mlxcel_core::copy(&value)
        };

        weights.insert(new_key, value);
    }
    weights
}

pub(super) fn inherit_quantization_if_missing(
    text_config: &mut Value,
    full_config: &Value,
) -> Result<()> {
    if text_config.get("quantization").is_none()
        && let Some(q) = full_config.get("quantization")
    {
        super::require_object_mut(text_config, "special VLM text_config")?
            .insert("quantization".to_string(), q.clone());
    }
    Ok(())
}

fn language_model_only_weights(weights: &WeightMap) -> WeightMap {
    let mut text_weights = WeightMap::new();
    for (key, value) in weights {
        if key.starts_with("language_model.") {
            text_weights.insert(key.clone(), mlxcel_core::copy(value));
        }
    }
    text_weights
}

pub(super) fn llama4_vision_prefix(weights: &WeightMap) -> &'static str {
    if weights.contains_key("vision_model.patch_embedding.linear.weight") {
        "vision_model"
    } else {
        "vision_tower"
    }
}

pub(super) fn llama4_quantization_params(full_config: &Value) -> (i32, i32) {
    let group_size = full_config
        .get("quantization")
        .and_then(|q| q.get("group_size"))
        .and_then(|v| v.as_i64())
        .unwrap_or(64) as i32;
    let bits = full_config
        .get("quantization")
        .and_then(|q| q.get("bits"))
        .and_then(|v| v.as_i64())
        .unwrap_or(4) as i32;
    (group_size, bits)
}

pub(super) fn llama4_token_ids(full_config: &Value) -> (i32, i32) {
    let image_token_id = full_config
        .get("image_token_index")
        .or_else(|| full_config.get("image_token_id"))
        .and_then(|v| v.as_i64())
        .unwrap_or(200092) as i32;
    let pad_token_id = full_config
        .get("text_config")
        .and_then(|tc| tc.get("pad_token_id"))
        .and_then(|v| v.as_i64())
        .unwrap_or(200018) as i32;
    (image_token_id, pad_token_id)
}

pub(super) fn llama4_mm_tokens_per_image(
    vision_config: &vision::encoders::llama4::Llama4VisionConfig,
) -> usize {
    let num_patches = (vision_config.image_size / vision_config.patch_size).pow(2);
    (num_patches as f32 * vision_config.pixel_shuffle_ratio.powi(2)) as usize
}

pub(crate) fn load_llama4_vlm(model_path: &Path) -> Result<LoadedModel> {
    use vision::connectors::linear::LinearProjector;
    use vision::encoders::llama4::{Llama4VisionConfig, Llama4VisionModel};
    use vision::processors::siglip::SigLipProcessor;

    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let text_config_value = if let Some(tc) = full_config.get("text_config") {
        let mut tc = tc.clone();
        inherit_quantization_if_missing(&mut tc, &full_config)?;
        tc
    } else {
        full_config.clone()
    };

    let text_args: models::llama4::TextArgs = serde_json::from_value(text_config_value)
        .map_err(|e| anyhow::anyhow!("Failed to parse Llama4 text config: {}", e))?;
    let vision_config: Llama4VisionConfig = serde_json::from_value(
        full_config
            .get("vision_config")
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Missing vision_config in config.json"))?,
    )
    .map_err(|e| anyhow::anyhow!("Failed to parse vision_config: {}", e))?;

    let weights = load_vlm_weights_common(model_path, None)?;
    let mut text_weights = language_model_only_weights(&weights);
    models::sanitize_tied_embeddings(&mut text_weights, &full_config);

    let text_model = models::Llama4CxxModel::from_weights(&text_weights, &text_args)
        .map_err(|e| anyhow::anyhow!("Failed to load Llama4 text model: {}", e))?;
    let text_wrapper = models::Llama4Wrapper::new(text_model);

    let (quant_group_size, quant_bits) = llama4_quantization_params(&full_config);
    let vision_encoder = Llama4VisionModel::from_weights(
        &weights,
        &vision_config,
        llama4_vision_prefix(&weights),
        quant_group_size,
        quant_bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Llama4 vision encoder: {}", e))?;

    let connector = LinearProjector::from_weights(
        &weights,
        "multi_modal_projector",
        quant_group_size,
        quant_bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Llama4 projector: {}", e))?;

    let (image_token_id, pad_token_id) = llama4_token_ids(&full_config);
    let vision_module = vision::VisionModule {
        encoder: Box::new(vision_encoder),
        connector: Box::new(connector),
        processor: Box::new(SigLipProcessor::new(vision_config.image_size)),
        image_token_id,
        pad_token_id,
        hidden_size: text_args.hidden_size,
        boi_token_id: 0,
        eoi_token_id: 0,
        mm_tokens_per_image: llama4_mm_tokens_per_image(&vision_config),
        merge_strategy: vision::MergeStrategy::LLaVA,
        has_bos: true,
        separator_token_id: None,
        suffix_tokens: Vec::new(),
        block_prefix_tokens: Vec::new(),
        block_suffix_tokens: Vec::new(),
        pixtral_layout: None,
        newline_runs: std::sync::OnceLock::new(),
    };

    let vlm = vision::VisionLanguageModel {
        text_model: Box::new(LoadedModel::Llama4(text_wrapper)),
        vision: vision_module,
    };

    Ok(LoadedModel::Llama4VLM(vlm))
}

#[cfg(test)]
#[path = "vlm_special_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "minicpm_ocr_tests.rs"]
mod minicpm_ocr_tests;
