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

//! GLM-5 Next (`glm5_next`, issue #2403) loader: config validation, the
//! MTP-free weight filter, sanitize, then the text stack and vision tower.
//!
//! The checkpoint stays in its own dtype. The HyperConnection streams carry
//! four summed residual copies through 45 layers, so bf16 keeps the headroom
//! the reference runs in; float16 would buy nothing on a 4-bit MoE.

use anyhow::{Result, anyhow};
use serde_json::Value;
use std::path::Path;

use crate::LoadedModel;
use crate::models::Glm5NextModel;
use crate::models::glm5_next::Glm5NextTextConfig;
use crate::models::glm5_next::sanitize::sanitize_weights;
use crate::vision::encoders::glm5_next::{Glm5NextVisionConfig, Glm5NextVisionEncoder};
use crate::vision::glm5_next::{Glm5NextMediaTokenIds, Glm5NextVLModel};
use crate::vision::processors::glm5_next::Glm5NextProcessor;

use super::{parse_required_vlm_subconfig, read_sanitized_vlm_config};

/// Keep every tensor except the multi-token-prediction layers, which sit at
/// `layers.{num_hidden_layers}` and above and are never run.
pub(crate) fn keep_glm5_next_weight(key: &str, num_hidden_layers: usize) -> bool {
    for prefix in [
        "model.language_model.layers.",
        "language_model.model.layers.",
        "model.layers.",
    ] {
        if let Some(rest) = key.strip_prefix(prefix) {
            return rest
                .split('.')
                .next()
                .and_then(|n| n.parse::<usize>().ok())
                .is_none_or(|n| n < num_hidden_layers);
        }
    }
    true
}

/// Parse and validate the text config, carrying the top-level quantization
/// block in so per-path bit widths resolve.
pub(crate) fn parse_text_config(full_config: &Value) -> Result<Glm5NextTextConfig> {
    let text = full_config
        .get("text_config")
        .cloned()
        .ok_or_else(|| anyhow!("glm5_next: config.json has no `text_config`"))?;
    let mut config = Glm5NextTextConfig::from_value(text).map_err(|e| anyhow!("{e}"))?;
    config.quantization = full_config
        .get("quantization")
        .or_else(|| full_config.get("quantization_config"))
        .cloned();
    Ok(config)
}

/// The prompt-structure token ids, from the top level of `config.json`.
pub(crate) fn parse_media_token_ids(full_config: &Value) -> Result<Glm5NextMediaTokenIds> {
    let defaults = Glm5NextMediaTokenIds::default();
    let read = |key: &str, fallback: i32| -> Result<i32> {
        match full_config.get(key) {
            None | Some(Value::Null) => Ok(fallback),
            Some(v) => v
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .filter(|v| *v >= 0)
                .ok_or_else(|| {
                    anyhow!("glm5_next: `{key}` must be a non-negative token id, got {v}")
                }),
        }
    };
    let ids = Glm5NextMediaTokenIds {
        image: read("image_token_id", defaults.image)?,
        video: read("video_token_id", defaults.video)?,
        image_start: read("image_start_token_id", defaults.image_start)?,
        image_end: read("image_end_token_id", defaults.image_end)?,
        video_start: read("video_start_token_id", defaults.video_start)?,
        video_end: read("video_end_token_id", defaults.video_end)?,
    };
    let all = [
        ("image_token_id", ids.image),
        ("video_token_id", ids.video),
        ("image_start_token_id", ids.image_start),
        ("image_end_token_id", ids.image_end),
        ("video_start_token_id", ids.video_start),
        ("video_end_token_id", ids.video_end),
    ];
    for (i, (a, x)) in all.iter().enumerate() {
        for (b, y) in &all[i + 1..] {
            if x == y {
                return Err(anyhow!("glm5_next: `{a}` and `{b}` are both {x}"));
            }
        }
    }
    Ok(ids)
}

/// Processor settings from `processor_config.json` (nested) or the two
/// standalone preprocessor files; reference defaults for anything missing.
pub(crate) fn load_processor(model_path: &Path) -> Result<Glm5NextProcessor> {
    let read = |name: &str| -> Result<Option<Value>> {
        let path = model_path.join(name);
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path)
            .map_err(|e| anyhow!("glm5_next: failed to read {name}: {e}"))?;
        serde_json::from_str(&text)
            .map(Some)
            .map_err(|e| anyhow!("glm5_next: failed to parse {name}: {e}"))
    };
    let nested = read("processor_config.json")?;
    let image = match read("preprocessor_config.json")? {
        Some(v) => Some(v),
        None => nested
            .as_ref()
            .and_then(|v| v.get("image_processor"))
            .cloned(),
    };
    let video = match read("video_preprocessor_config.json")? {
        Some(v) => Some(v),
        None => nested
            .as_ref()
            .and_then(|v| v.get("video_processor"))
            .cloned(),
    };
    Glm5NextProcessor::from_configs(image.as_ref(), video.as_ref()).map_err(|e| anyhow!("{e}"))
}

/// Refuse a processor whose patch geometry disagrees with the tower's.
pub(crate) fn check_processor_matches_vision(
    vision: &Glm5NextVisionConfig,
    processor: &Glm5NextProcessor,
) -> Result<()> {
    for (field, tower, proc) in [
        ("patch_size", vision.patch_size, processor.patch_size),
        (
            "temporal_patch_size",
            vision.temporal_patch_size,
            processor.temporal_patch_size,
        ),
        (
            "spatial_merge_size",
            vision.spatial_merge_size,
            processor.merge_size,
        ),
    ] {
        if tower != proc {
            return Err(anyhow!(
                "glm5_next: vision_config.{field} ({tower}) does not match the processor's ({proc})"
            ));
        }
    }
    Ok(())
}

pub(crate) fn load_glm5_next_vlm(model_path: &Path) -> Result<LoadedModel> {
    crate::models::switch_layers::with_owned_stack_cache(
        |materialized| load_glm5_next_vlm_tracked(model_path, materialized),
        anyhow::Error::msg,
    )
}

fn load_glm5_next_vlm_tracked(model_path: &Path, materialized: &mut bool) -> Result<LoadedModel> {
    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;
    let text_config = parse_text_config(&full_config)?;
    let mut vision_config: Glm5NextVisionConfig =
        parse_required_vlm_subconfig(&full_config, "vision_config", "GLM-5 Next vision config")?;
    vision_config.validate().map_err(|e| anyhow!("{e}"))?;
    if vision_config.out_hidden_size != text_config.hidden_size {
        return Err(anyhow!(
            "glm5_next: vision_config.out_hidden_size ({}) does not match text_config.hidden_size ({})",
            vision_config.out_hidden_size,
            text_config.hidden_size
        ));
    }
    let (gs, bits) = text_config.group_size_and_bits();
    vision_config.quant_group_size = gs;
    vision_config.quant_bits = bits;
    let tokens = parse_media_token_ids(&full_config)?;
    let processor = load_processor(model_path)?;
    check_processor_matches_vision(&vision_config, &processor)?;

    let num_layers = text_config.num_hidden_layers;
    tracing::info!("[GLM5-Next] Loading weights ({num_layers} layers, MTP dropped)...");
    let weights = mlxcel_core::weights::load_weights_from_dir_index_filtered(model_path, |k| {
        keep_glm5_next_weight(k, num_layers)
    })
    .map_err(|e| anyhow!("{e}"))?;

    #[cfg(feature = "surgery")]
    let weights = {
        let mut weights = weights;
        if let Some(pipeline) = crate::surgery::snapshot_active_pipeline() {
            let transform: &dyn mlxcel_core::weights::WeightTransform = pipeline.as_ref();
            transform
                .apply(&mut weights, &full_config)
                .map_err(|e| anyhow!("GLM-5 Next surgery pipeline: {e}"))?;
        }
        weights
    };

    let mut weights = sanitize_weights(weights, &text_config, vision_config.in_channels as i32)
        .map_err(|e| anyhow!("{e}"))?;
    if !weights.keys().any(|k| k.starts_with("visual.")) {
        return Err(anyhow!(
            "glm5_next: no vision tower tensors (`model.visual.*`) in {}",
            model_path.display()
        ));
    }

    tracing::info!("[GLM5-Next] Building text stack...");
    let mut text = crate::models::switch_layers::stack_experts_in_range(
        &mut weights,
        0..text_config.num_hidden_layers,
        Some(text_config.n_routed_experts),
    )
    .and_then(|stacked| {
        *materialized = stacked;
        Glm5NextModel::from_weights(&weights, &text_config)
    })
    .map_err(|e| anyhow!("Failed to load the GLM-5 Next text stack: {e}"))?;
    let eos = crate::loading::read_eos_token_ids(model_path);
    if !eos.is_empty() {
        text.set_eos_token_ids(eos);
    }

    tracing::info!(
        "[GLM5-Next] Building vision tower ({} blocks)...",
        vision_config.depth
    );
    let vision = Glm5NextVisionEncoder::from_weights(&weights, &vision_config, "visual")
        .map_err(|e| anyhow!("Failed to load the GLM-5 Next vision tower: {e}"))?;
    drop(weights);

    tracing::info!("[GLM5-Next] Model loaded successfully");
    Ok(LoadedModel::Glm5NextVLM(Glm5NextVLModel {
        text,
        vision,
        processor,
        tokens,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn drops_only_the_mtp_layers() {
        assert!(keep_glm5_next_weight(
            "model.language_model.layers.44.mlp.gate.weight",
            45
        ));
        assert!(!keep_glm5_next_weight(
            "model.language_model.layers.45.eh_proj.weight",
            45
        ));
        assert!(!keep_glm5_next_weight("model.layers.46.enorm.weight", 45));
        assert!(keep_glm5_next_weight(
            "model.visual.blocks.30.attn.qkv.weight",
            45
        ));
        assert!(keep_glm5_next_weight("lm_head.weight", 45));
    }

    #[test]
    fn media_token_ids_default_and_refuse_collisions() {
        let ids = parse_media_token_ids(&json!({})).expect("defaults");
        assert_eq!(ids, Glm5NextMediaTokenIds::default());
        let err = parse_media_token_ids(&json!({"video_token_id": 154854})).unwrap_err();
        assert!(err.to_string().contains("image_token_id"), "{err}");
        let err = parse_media_token_ids(&json!({"image_token_id": -1})).unwrap_err();
        assert!(err.to_string().contains("image_token_id"), "{err}");
    }

    #[test]
    fn processor_must_match_the_tower_geometry() {
        let vision: Glm5NextVisionConfig = serde_json::from_value(json!({})).expect("defaults");
        let processor = Glm5NextProcessor::default();
        check_processor_matches_vision(&vision, &processor).expect("defaults agree");
        let bad = Glm5NextProcessor {
            merge_size: 4,
            ..processor
        };
        let err = check_processor_matches_vision(&vision, &bad).unwrap_err();
        assert!(err.to_string().contains("spatial_merge_size"), "{err}");
    }

    #[test]
    fn text_config_carries_the_quantization_block() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/glm5_next/config.json");
        let mut full: Value =
            serde_json::from_str(&std::fs::read_to_string(fixture).unwrap()).unwrap();
        full["quantization"] = json!({
            "group_size": 64,
            "bits": 4,
            "model.layers.3.mlp.switch_mlp.down_proj": {"group_size": 64, "bits": 5}
        });
        let config = parse_text_config(&full).expect("text config");
        assert_eq!(
            config.quantization_for("model.layers.3.mlp.switch_mlp.down_proj"),
            (64, 5)
        );
        assert_eq!(
            config.quantization_for("model.layers.3.mlp.switch_mlp.up_proj"),
            (64, 4)
        );
    }
}
