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

//! Coarse-route Granite for Docling loader. Derived from mlx-vlm's
//! granite_docling/{config,granite_docling}.py (MIT).
use crate::vision::{
    GraniteDoclingVlModel,
    granite_docling_tower::{GraniteDoclingTower, GraniteDoclingVisionConfig},
    processors::granite_docling::GraniteDoclingProcessor,
};
use crate::{
    LoadedModel,
    models::granite::{GraniteModel, ModelArgs},
};
use anyhow::{Context, Result, ensure};
use mlxcel_core::weights::WeightMap;
use serde_json::{Value, json};
use std::path::Path;

fn text_args(config: &Value) -> Result<ModelArgs> {
    let mut text = json!({
        "model_type": "granite_docling_text", "hidden_size": 1024,
        "intermediate_size": 2048, "num_hidden_layers": 28,
        "num_attention_heads": 16, "num_key_value_heads": 4,
        "rms_norm_eps": 1e-5, "vocab_size": 133800,
        "max_position_embeddings": 32768, "embedding_multiplier": 12.0,
        "logits_scaling": 4.0, "residual_multiplier": 0.263,
        "attention_multiplier": 0.015625
    });
    if let Some(fields) = config.get("text_config") {
        let fields = fields
            .as_object()
            .context("expected a Docling text_config object")?;
        text.as_object_mut().unwrap().extend(fields.clone());
    }
    if text["num_key_value_heads"].is_null() {
        text["num_key_value_heads"] = text["num_attention_heads"].clone();
    }
    // Transformers 5 rope_parameters wins over legacy flat settings in
    // Granite Docling checkpoints containing both representations.
    if let Some(theta) = text["rope_parameters"].get("rope_theta").cloned() {
        text["rope_theta"] = theta;
    }
    if text["quantization"].is_null() {
        text["quantization"] = config["quantization"].clone();
    }
    let args: ModelArgs =
        serde_json::from_value(text).context("invalid Granite Docling text_config")?;
    ensure!(
        args.hidden_size > 0
            && args.num_attention_heads > 0
            && args.num_key_value_heads > 0
            && args
                .num_attention_heads
                .is_multiple_of(args.num_key_value_heads)
            && args.head_dim() > 0
            && args.num_hidden_layers > 0,
        "invalid Granite Docling text dimensions"
    );
    Ok(args)
}

fn canonical_key(key: &str) -> String {
    if let Some(text) = key.strip_prefix("model.text_model.") {
        format!("model.{text}")
    } else if let Some(vision) = key.strip_prefix("model.vision_model.") {
        format!("vision_model.{vision}")
    } else {
        key.strip_prefix("language_model.")
            .unwrap_or(key)
            .to_owned()
    }
}

pub(crate) fn load_granite_docling_vlm(model_path: &Path) -> Result<LoadedModel> {
    let (_, config) = super::read_sanitized_vlm_config(model_path)?;
    let args = text_args(&config)?;
    let vision: GraniteDoclingVisionConfig = serde_json::from_value(
        config
            .get("vision_config")
            .cloned()
            .unwrap_or_else(|| json!({})),
    )?;
    vision.validate().map_err(anyhow::Error::msg)?;
    ensure!(
        vision.out_hidden_size as usize == args.hidden_size,
        "vision_config.out_hidden_size ({}) must equal text_config.hidden_size ({})",
        vision.out_hidden_size,
        args.hidden_size
    );
    ensure!(
        config["density_router_hidden_size"].is_null() || vision.use_fine_route,
        "density router requires use_fine_route"
    );
    ensure!(
        vision.deepstack_visual_indexes.len() <= args.num_hidden_layers,
        "more DeepStack taps than Granite decoder layers"
    );
    let image_token_id: i32 = serde_json::from_value(
        config
            .get("image_token_id")
            .cloned()
            .unwrap_or(json!(100337)),
    )?;
    ensure!(
        image_token_id >= 0 && (image_token_id as usize) < args.vocab_size,
        "Docling image_token_id outside text vocabulary"
    );
    let side = (vision.image_size / vision.patch_size / vision.scale_factor) as usize;
    let processor = GraniteDoclingProcessor::from_model_dir(
        model_path,
        vision.image_size as usize,
        side * side,
    )?;
    let raw = super::load_vlm_weights_common_filtered(model_path, None, |k| {
        !k.starts_with("mtp.")
            && !k.ends_with("position_ids")
            && !k.starts_with("model.density_router.")
            && !k.starts_with("density_router.")
            && !(args.tie_word_embeddings
                && (k.starts_with("lm_head.") || k.starts_with("language_model.lm_head.")))
    })?;
    let mut weights = WeightMap::with_capacity(raw.len());
    for (name, tensor) in raw {
        let key = canonical_key(&name);
        ensure!(
            weights.insert(key, tensor).is_none(),
            "duplicate Docling tensor after canonicalizing {name}"
        );
    }
    let text_model = GraniteModel::from_weights(&weights, &args).map_err(anyhow::Error::msg)?;
    let vision_tower =
        GraniteDoclingTower::from_weights(&weights, &vision, args.group_size(), args.bits())
            .map_err(anyhow::Error::msg)?;
    let eos_token_ids = crate::loading::merged_eos_token_ids(
        crate::loading::parse_eos_token_ids(&config["text_config"]),
        model_path,
    );
    Ok(LoadedModel::GraniteDoclingVLM(GraniteDoclingVlModel {
        text_model,
        vision_tower,
        processor,
        hidden_size: vision.out_hidden_size,
        image_token_id,
        eos_token_ids,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn granite_docling_defaults_and_checkpoint_overrides() {
        let default = text_args(&json!({})).unwrap();
        assert_eq!((default.hidden_size, default.num_hidden_layers), (1024, 28));
        let real = text_args(&json!({"text_config": {"num_key_value_heads":null, "rope_parameters":{"rope_type":"default","rope_theta":10000000}}, "quantization":{"group_size":32,"bits":8}})).unwrap();
        assert_eq!(real.num_key_value_heads, real.num_attention_heads);
        assert_eq!(real.rope_theta, 10_000_000.);
        assert_eq!((real.group_size(), real.bits()), (32, 8));
        for (raw, expected) in [
            (
                "model.vision_model.embeddings.weight",
                "vision_model.embeddings.weight",
            ),
            ("model.text_model.norm.weight", "model.norm.weight"),
            ("language_model.lm_head.scales", "lm_head.scales"),
        ] {
            assert_eq!(canonical_key(raw), expected);
            assert_eq!(canonical_key(expected), expected);
        }
    }
}
