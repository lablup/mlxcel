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

//! Pixtral-family VLM loaders.
//!
//! Families:
//! - Pixtral
//! - Mistral3 VLM
//!
//! These families share Pixtral vision-tower assembly and Mistral-compatible
//! text-config shaping, so the family-specific normalization stays here.

use anyhow::Result;
use mlxcel_core::weights::WeightMap;
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::LoadedModel;
use crate::models;
use crate::vision;
use crate::vision::processors::pixtral::{PixtralLayout, PixtralProcessor};

use super::llava::infer_llama_config_from_weights;
use super::{load_vlm_weights_common, read_sanitized_vlm_config, strip_language_model_prefix};
use crate::model_metadata::is_mistral4_config;

fn read_json_file(path: PathBuf) -> Option<Value> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
}

/// Remap the transformers-5 key layout onto the names the Mistral 3 loaders
/// read (issue #3239).
///
/// `mistralai/Mistral-Medium-3.5-128B` (and its siblings) nest the language
/// tower one level deeper than earlier exports:
///
/// * `model.language_model.layers.*` → `model.layers.*`
/// * `model.vision_tower.*` → `vision_tower.*`
/// * `model.multi_modal_projector.*` → `multi_modal_projector.*`
/// * `lm_head.weight` is unchanged
///
/// Applied only when the checkpoint uses that layout, detected by the presence
/// of a `model.language_model.` key, so the `language_model.`-prefixed exports
/// that `strip_language_model_prefix` handles keep their keys exactly as they
/// were. A no-op on every checkpoint that lacks the deeper prefix.
pub(super) fn remap_transformers_five_prefixes(weights: &mut WeightMap) {
    const NESTED: &str = "model.language_model.";
    if !weights.keys().any(|key| key.starts_with(NESTED)) {
        return;
    }
    let renames: Vec<(String, String)> = weights
        .keys()
        .filter_map(|key| {
            let renamed = if let Some(rest) = key.strip_prefix(NESTED) {
                format!("model.{rest}")
            } else if let Some(rest) = key.strip_prefix("model.vision_tower.") {
                format!("vision_tower.{rest}")
            } else {
                let rest = key.strip_prefix("model.multi_modal_projector.")?;
                format!("multi_modal_projector.{rest}")
            };
            Some((key.clone(), renamed))
        })
        .collect();
    for (old, new) in renames {
        if let Some(value) = weights.remove(&old) {
            weights.insert(new, value);
        }
    }
}

/// Resolve the `[IMG] / [IMG_BREAK] / [IMG_END]` token ids for the Pixtral row
/// layout. Token strings come from `processor_config.json`; the id mapping comes
/// from `tokenizer_config.json`'s `added_tokens_decoder`. Falls back to the
/// well-known ids (10 / 12 / 13) shared by pixtral-12b and mistral-small-3.1
/// when a file or entry is missing.
fn resolve_pixtral_row_tokens(model_path: &Path, image_token_id: i32) -> (i32, i32, i32) {
    let proc_cfg = read_json_file(model_path.join("processor_config.json"));
    let token_str = |key: &str, default: &str| -> String {
        proc_cfg
            .as_ref()
            .and_then(|c| c.get(key))
            .and_then(|v| v.as_str())
            .unwrap_or(default)
            .to_string()
    };
    let img_str = token_str("image_token", "[IMG]");
    let brk_str = token_str("image_break_token", "[IMG_BREAK]");
    let end_str = token_str("image_end_token", "[IMG_END]");

    // added_tokens_decoder maps id -> { "content": "[IMG_BREAK]", ... }; invert
    // to content -> id so we can look each special string up by name.
    let mut content_to_id: HashMap<String, i32> = HashMap::new();
    if let Some(tok_cfg) = read_json_file(model_path.join("tokenizer_config.json"))
        && let Some(map) = tok_cfg
            .get("added_tokens_decoder")
            .and_then(|v| v.as_object())
    {
        for (id_str, entry) in map {
            if let (Ok(id), Some(content)) = (
                id_str.parse::<i32>(),
                entry.get("content").and_then(|c| c.as_str()),
            ) {
                content_to_id.insert(content.to_string(), id);
            }
        }
    }

    let img_id = content_to_id
        .get(&img_str)
        .copied()
        .unwrap_or(image_token_id);
    let brk_id = content_to_id.get(&brk_str).copied().unwrap_or(12);
    let end_id = content_to_id.get(&end_str).copied().unwrap_or(13);
    (img_id, brk_id, end_id)
}

/// Build the dynamic aspect-ratio [`PixtralLayout`] shared by Pixtral and
/// Mistral3. `spatial_merge_size` is 1 for Pixtral and 2 for Mistral3.
fn build_pixtral_layout(
    model_path: &Path,
    pixtral_config: &vision::encoders::pixtral::PixtralVisionConfig,
    image_token_id: i32,
    spatial_merge_size: usize,
) -> PixtralLayout {
    // `size.longest_edge` from the (pre)processor config; both checkpoints set
    // it equal to vision_config.image_size, which is the fallback.
    let longest_edge = read_json_file(model_path.join("preprocessor_config.json"))
        .or_else(|| read_json_file(model_path.join("processor_config.json")))
        .and_then(|c| {
            c.get("size")
                .and_then(|s| s.get("longest_edge"))
                .and_then(|v| v.as_u64())
        })
        .map(|v| v as usize)
        .unwrap_or(pixtral_config.image_size);

    // The encoder's 2D-RoPE table is sized `image_size / patch_size` per side, so
    // a resized image may never have more patches per side than that. Clamp the
    // effective longest edge to `image_size` so a checkpoint whose `longest_edge`
    // exceeds `image_size` cannot drive the patch grid past the RoPE table (which
    // would wrap position ids or panic). The shipped checkpoints set the two
    // equal, so this clamp is a no-op for them.
    let longest_edge = longest_edge.min(pixtral_config.image_size);

    let processor =
        PixtralProcessor::new(pixtral_config.patch_size, spatial_merge_size, longest_edge);
    let (image_token_id, image_break_token_id, image_end_token_id) =
        resolve_pixtral_row_tokens(model_path, image_token_id);

    PixtralLayout {
        processor,
        image_token_id,
        image_break_token_id,
        image_end_token_id,
    }
}

struct PixtralFamilyContext {
    full_config: Value,
    weights: WeightMap,
    text_model: LoadedModel,
    text_hidden_size: usize,
    hidden_size: usize,
    image_token_id: i32,
    pad_token_id: i32,
    quant_group_size: i32,
    quant_bits: i32,
    pixtral_config: vision::encoders::pixtral::PixtralVisionConfig,
    vision_feature_layer: i32,
    rms_norm_eps: f32,
}

pub(super) fn apply_mistral_attention_head_override(
    text_config_value: &mut Value,
    weights: &WeightMap,
) {
    if let Some(obj) = text_config_value.as_object_mut() {
        let head_dim = obj.get("head_dim").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
        if let Some(w) = weights
            .get("model.layers.0.self_attn.q_proj.scales")
            .or_else(|| weights.get("model.layers.0.self_attn.q_proj.weight"))
        {
            let shape = mlxcel_core::array_shape(w);
            if !shape.is_empty() {
                let q_out = shape[0] as usize;
                obj.insert(
                    "num_attention_heads".to_string(),
                    Value::Number(serde_json::Number::from(q_out / head_dim)),
                );
            }
        }
    }
}

pub(super) fn build_mistral_text_config(full_config: &Value, weights: &WeightMap) -> Result<Value> {
    let mut text_config_value = full_config
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    infer_llama_config_from_weights(&mut text_config_value, weights);
    apply_mistral_attention_head_override(&mut text_config_value, weights);
    // The quantization block comes from the wrapper (issue #3239); the shared
    // helper lives in `models::config` so the text-only Ministral 3 loader
    // reads the same rule (issue #4358).
    crate::models::config::inherit_quantization_if_missing(&mut text_config_value, full_config)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(text_config_value)
}

/// Which text backbone a `mistral3` wrapper config builds (issue #4358).
///
/// `ministral3` is the Ministral 3 text decoder, not a Llama-shaped backbone:
/// it carries `rope_parameters` (YaRN + Llama 4 attention scale),
/// `sliding_window` and `layer_types`, which `Llama3Model` drops.
/// `mistral4` is the MLA + MoE backbone. Every other backbone (Pixtral, Mistral
/// Small 3.1, Mistral Medium 3.5, Devstral) keeps the Llama loader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PixtralBackboneRoute {
    Ministral3,
    Mistral4,
    Llama,
}

pub(super) fn pixtral_backbone_route(full_config: &Value) -> PixtralBackboneRoute {
    if crate::model_metadata::is_ministral3_config(full_config) {
        PixtralBackboneRoute::Ministral3
    } else if is_mistral4_config(full_config) {
        PixtralBackboneRoute::Mistral4
    } else {
        PixtralBackboneRoute::Llama
    }
}

fn build_pixtral_family_context(model_path: &Path) -> Result<PixtralFamilyContext> {
    let (_config_str, mut full_config) = read_sanitized_vlm_config(model_path)?;

    // The transformers-5 spellings `mistralai/Mistral-Medium-3.5-128B` ships are
    // not what either loader reads: every language tensor carries
    // `model.language_model.`, the tower `model.vision_tower.` and the connector
    // `model.multi_modal_projector.`, while `strip_language_model_prefix` only
    // strips the bare `language_model.` and `sanitize_pixtral_weights` expects
    // `vision_tower` at the top level (issue #3239). Remap before either runs,
    // and only when the checkpoint actually uses that layout, so every existing
    // `language_model.`-prefixed Mistral 3 export keeps its keys untouched.
    let mut weights = load_vlm_weights_common(model_path, None)?;
    remap_transformers_five_prefixes(&mut weights);
    let mut weights = strip_language_model_prefix(weights);
    // Per-tensor FP8 is rewritten before the vision sanitizer so it sees the
    // same key names on both layouts. Only a declared checkpoint is touched: a
    // block FP8 export (`weight_block_size` set) carries `.weight_scale_inv`
    // too, and the rewrite would refuse its non-scalar scales.
    if crate::models::per_tensor_fp8_declared(&full_config) {
        crate::models::rewrite_per_tensor_fp8(&mut weights).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    vision::encoders::pixtral::sanitize_pixtral_weights(&mut weights);
    models::sanitize_tied_embeddings(&mut weights, &full_config);

    // The `mxfp8` block this checkpoint needs is declared as
    // `quantization_config`, which `inherit_quantization_if_missing` does not
    // read. Insert it before the text args are parsed (an explicit
    // `quantization` still wins).
    crate::models::merge_per_tensor_fp8_quantization(&mut full_config)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    // `text_config_value` is the Llama-shaped view of the backbone config. It
    // is only used below for scalar context fields (hidden_size, rms_norm_eps);
    // those keys come straight from text_config and survive the Llama massaging
    // (infer_llama_config_from_weights only fills missing fields and never
    // touches rms_norm_eps; apply_mistral_attention_head_override is a no-op
    // when q_proj weights are absent), so it stays correct on both branches.
    let text_config_value = build_mistral_text_config(&full_config, &weights)?;

    // The Mistral3 VLM container wraps either a standard Llama/Mistral text
    // backbone (q_proj) or a `mistral4` MLA + MoE backbone (q_a_proj /
    // kv_a_proj_with_mqa / kv_b_proj, no q_proj). Route the MLA case to the
    // Mistral4 loader, mirroring the text-only `load_llama_family_from_weights`
    // path in `src/loading/mod.rs`; the Llama loader cannot find `q_proj` for an
    // MLA backbone and fails with a weight-not-found error. The
    // `language_model.` prefix is already stripped above, so the weights sit at
    // the bare `model.layers...` namespace both loaders expect. See
    // lablup/mlxcel#423.
    let text_model = match pixtral_backbone_route(&full_config) {
        PixtralBackboneRoute::Ministral3 => {
            // Build it through the same resolver the text-only loader uses, so
            // the vision route keeps the long-context attention scale and the
            // sliding layers (issue #4358).
            let text_config = models::config::ministral3_text_config(&full_config)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let text_args: models::ministral3::ModelArgs = serde_json::from_value(text_config)
                .map_err(|e| anyhow::anyhow!("Failed to parse text_config as Ministral3: {}", e))?;
            models::Ministral3Model::from_weights(&weights, &text_args)
                .map(|model| LoadedModel::Ministral3(models::Ministral3Wrapper::new(model)))
                .map_err(|e| anyhow::anyhow!("Failed to load Ministral3 text model: {}", e))?
        }
        PixtralBackboneRoute::Mistral4 => {
            // Build the Mistral4 args from the RAW text_config, not the
            // Llama-massaged `text_config_value`: infer_llama_config_from_weights and
            // apply_mistral_attention_head_override key off `q_proj` and can corrupt
            // the MLA head layout. Inherit the top-level quantization block when
            // text_config omits it so group_size/bits are present.
            let mut mistral4_text_config = full_config
                .get("text_config")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("Missing text_config for Mistral4 VLM backbone"))?;
            crate::models::config::inherit_quantization_if_missing(
                &mut mistral4_text_config,
                &full_config,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            let text_args: models::mistral4::Mistral4Config =
                serde_json::from_value(mistral4_text_config).map_err(|e| {
                    anyhow::anyhow!("Failed to parse text_config as Mistral4: {}", e)
                })?;
            models::mistral4::sanitize_weights(&mut weights, &text_args, "")
                .map_err(|e| anyhow::anyhow!("Failed to sanitize Mistral4 weights: {}", e))?;
            models::Mistral4Model::from_weights(&weights, &text_args)
                .map(LoadedModel::Mistral4)
                .map_err(|e| anyhow::anyhow!("Failed to load Mistral4 text model: {}", e))?
        }
        PixtralBackboneRoute::Llama => {
            let mut text_args: models::llama3::ModelArgs =
                serde_json::from_value(text_config_value.clone()).map_err(|e| {
                    anyhow::anyhow!("Failed to parse text_config as Mistral: {}", e)
                })?;
            text_args.set_checkpoint_label(model_path);
            models::Llama3Model::from_weights(&weights, &text_args)
                .map(LoadedModel::Llama)
                .map_err(|e| anyhow::anyhow!("Failed to load text model: {}", e))?
        }
    };

    let vision_config_value = full_config
        .get("vision_config")
        .ok_or_else(|| anyhow::anyhow!("vision_config not found in config.json"))?;
    let pixtral_config =
        vision::encoders::pixtral::PixtralVisionConfig::from_json(vision_config_value);

    Ok(PixtralFamilyContext {
        text_hidden_size: text_config_value
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(4096) as usize,
        hidden_size: full_config
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize,
        image_token_id: full_config
            .get("image_token_index")
            .or_else(|| full_config.get("image_token_id"))
            .and_then(|v| v.as_i64())
            .unwrap_or(10) as i32,
        pad_token_id: full_config
            .get("pad_token_id")
            .and_then(|v| v.as_i64())
            .unwrap_or(0) as i32,
        quant_group_size: full_config
            .get("quantization")
            .and_then(|q| q.get("group_size"))
            .and_then(|v| v.as_i64())
            .unwrap_or(64) as i32,
        quant_bits: full_config
            .get("quantization")
            .and_then(|q| q.get("bits"))
            .and_then(|v| v.as_i64())
            .unwrap_or(4) as i32,
        vision_feature_layer: full_config
            .get("vision_feature_layer")
            .and_then(|v| v.as_i64())
            .unwrap_or(-1) as i32,
        rms_norm_eps: text_config_value
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-5) as f32,
        full_config,
        weights,
        text_model,
        pixtral_config,
    })
}

/// Load a Pixtral VLM model (Pixtral ViT with 2D RoPE + Mistral text + MLP projector).
pub(crate) fn load_pixtral_vlm(model_path: &Path) -> Result<LoadedModel> {
    use vision::connectors::mlp::MLPProjector;
    use vision::encoders::pixtral::PixtralVisionModel;

    let context = build_pixtral_family_context(model_path)?;

    let vision_encoder = PixtralVisionModel::from_weights(
        &context.weights,
        &context.pixtral_config,
        "vision_tower.vision_model",
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Pixtral vision encoder: {}", e))?
    .with_feature_layer(context.vision_feature_layer);

    let connector = MLPProjector::from_weights(
        &context.weights,
        "multi_modal_projector",
        context.quant_group_size,
        context.quant_bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load MLP projector: {}", e))?;

    // Pixtral has no spatial merge (spatial_merge_size = 1); the row layout and
    // resize round-up both key off patch_size alone here.
    let layout = build_pixtral_layout(
        model_path,
        &context.pixtral_config,
        context.image_token_id,
        1,
    );
    let processor = layout.processor.clone();
    let num_patches =
        (context.pixtral_config.image_size / context.pixtral_config.patch_size).pow(2);
    let mm_tokens_per_image = context
        .full_config
        .get("mm_tokens_per_image")
        .and_then(|v| v.as_u64())
        .unwrap_or(num_patches as u64) as usize;

    let vision_module = vision::VisionModule {
        encoder: Box::new(vision_encoder),
        connector: Box::new(connector),
        processor: Box::new(processor),
        image_token_id: layout.image_token_id,
        pad_token_id: context.pad_token_id,
        hidden_size: if context.hidden_size > 0 {
            context.hidden_size
        } else {
            context.text_hidden_size
        },
        boi_token_id: 0,
        eoi_token_id: 0,
        mm_tokens_per_image,
        merge_strategy: vision::MergeStrategy::LLaVA,
        has_bos: true,
        separator_token_id: None,
        suffix_tokens: Vec::new(),
        block_prefix_tokens: Vec::new(),
        block_suffix_tokens: Vec::new(),
        pixtral_layout: Some(layout),
        newline_runs: std::sync::OnceLock::new(),
    };

    let vlm = vision::VisionLanguageModel {
        text_model: Box::new(context.text_model),
        vision: vision_module,
    };

    Ok(LoadedModel::LlavaVLM(vlm))
}

/// Load a Mistral 3 VLM model (Pixtral ViT + PatchMerger projector + Mistral text model).
pub(crate) fn load_mistral3_vlm(model_path: &Path) -> Result<LoadedModel> {
    use vision::connectors::mistral3::Mistral3Projector;
    use vision::encoders::pixtral::PixtralVisionModel;

    let context = build_pixtral_family_context(model_path)?;

    let vision_encoder = PixtralVisionModel::from_weights(
        &context.weights,
        &context.pixtral_config,
        "vision_tower.vision_model",
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Pixtral vision encoder: {}", e))?
    .with_feature_layer(context.vision_feature_layer);

    let patch_h = (context.pixtral_config.image_size / context.pixtral_config.patch_size) as i32;
    let spatial_merge_size = context
        .full_config
        .get("spatial_merge_size")
        .and_then(|v| v.as_i64())
        .unwrap_or(2) as i32;

    let connector = Mistral3Projector::from_weights(
        &context.weights,
        "multi_modal_projector",
        context.quant_group_size,
        context.quant_bits,
        patch_h,
        spatial_merge_size,
        context.rms_norm_eps,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Mistral3 projector: {}", e))?;

    let layout = build_pixtral_layout(
        model_path,
        &context.pixtral_config,
        context.image_token_id,
        spatial_merge_size as usize,
    );
    let processor = layout.processor.clone();
    let num_patches_per_side =
        context.pixtral_config.image_size / context.pixtral_config.patch_size;
    let merged_per_side = num_patches_per_side / spatial_merge_size as usize;
    let mm_tokens_per_image = context
        .full_config
        .get("mm_tokens_per_image")
        .and_then(|v| v.as_u64())
        .unwrap_or((merged_per_side * merged_per_side) as u64)
        as usize;

    let vision_module = vision::VisionModule {
        encoder: Box::new(vision_encoder),
        connector: Box::new(connector),
        processor: Box::new(processor),
        image_token_id: layout.image_token_id,
        pad_token_id: context.pad_token_id,
        hidden_size: if context.hidden_size > 0 {
            context.hidden_size
        } else {
            context.text_hidden_size
        },
        boi_token_id: 0,
        eoi_token_id: 0,
        mm_tokens_per_image,
        merge_strategy: vision::MergeStrategy::LLaVA,
        has_bos: true,
        separator_token_id: None,
        suffix_tokens: Vec::new(),
        block_prefix_tokens: Vec::new(),
        block_suffix_tokens: Vec::new(),
        pixtral_layout: Some(layout),
        newline_runs: std::sync::OnceLock::new(),
    };

    let vlm = vision::VisionLanguageModel {
        text_model: Box::new(context.text_model),
        vision: vision_module,
    };

    Ok(LoadedModel::LlavaVLM(vlm))
}

#[cfg(test)]
#[path = "vlm_pixtral_tests.rs"]
mod tests;
