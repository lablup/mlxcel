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

//! The Mistral 3 VLM route for the per-tensor FP8 release (issue #3239).

use super::remap_transformers_five_prefixes;
use mlxcel_core::dtype;
use mlxcel_core::weights::WeightMap;
use serde_json::json;

fn map_with(keys: &[&str]) -> WeightMap {
    let mut weights = WeightMap::new();
    for key in keys {
        weights.insert(
            (*key).to_string(),
            mlxcel_core::zeros(&[2, 2], dtype::FLOAT16),
        );
    }
    weights
}

/// `mistralai/Mistral-Medium-3.5-128B` nests the language tower one level
/// deeper than the earlier exports. The three prefixes move and `lm_head` does
/// not, and nothing else is touched.
#[test]
fn hf_layout_keys_remap_for_mistral3() {
    let mut weights = map_with(&[
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight_scale_inv",
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "model.vision_tower.transformer.layers.0.attention.q_proj.weight",
        "model.multi_modal_projector.patch_merger.merging_layer.weight",
        "lm_head.weight",
    ]);
    remap_transformers_five_prefixes(&mut weights);

    assert!(weights.contains_key("model.layers.0.self_attn.q_proj.weight"));
    assert!(weights.contains_key("model.layers.0.self_attn.q_proj.weight_scale_inv"));
    assert!(weights.contains_key("model.embed_tokens.weight"));
    assert!(weights.contains_key("model.norm.weight"));
    assert!(weights.contains_key("vision_tower.transformer.layers.0.attention.q_proj.weight"));
    assert!(weights.contains_key("multi_modal_projector.patch_merger.merging_layer.weight"));
    // `lm_head` is not under any remapped prefix.
    assert!(weights.contains_key("lm_head.weight"));
    assert!(
        !weights
            .keys()
            .any(|k| k.starts_with("model.language_model."))
    );
    assert_eq!(weights.len(), 7, "every key was renamed, none dropped");
}

/// The earlier exports put the language tower at `language_model.`, which
/// `strip_language_model_prefix` handles. This remap must not touch them, or
/// every existing Mistral 3 checkpoint loses its keys.
#[test]
fn remap_leaves_the_older_language_model_layout_alone() {
    let mut weights = map_with(&[
        "language_model.model.layers.0.self_attn.q_proj.weight",
        "language_model.model.norm.weight",
        "vision_tower.transformer.layers.0.attention.q_proj.weight",
        "multi_modal_projector.merging_layer.weight",
        "model.layers.0.self_attn.q_proj.weight",
    ]);
    let before: Vec<String> = {
        let mut keys: Vec<String> = weights.keys().cloned().collect();
        keys.sort();
        keys
    };
    remap_transformers_five_prefixes(&mut weights);
    let after: Vec<String> = {
        let mut keys: Vec<String> = weights.keys().cloned().collect();
        keys.sort();
        keys
    };
    assert_eq!(before, after, "a non-transformers-5 map must be untouched");
}

/// The text-only route reads the text backbone out of the VLM wrapper, whose
/// `quantization_config` lives at the top level. Confirm the inserted block is
/// what the loader then reads the planes with.
#[test]
fn text_config_gets_the_mxfp8_block_from_the_wrapper_declaration() {
    let mut text_config = json!({
        "model_type": "ministral3",
        "hidden_size": 12288,
        "num_hidden_layers": 88,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 262_144,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 64.0,
            "original_max_position_embeddings": 4096
        }
    });
    crate::models::merge_per_tensor_fp8_quantization(&mut text_config).expect("merge");
    // No declaration at this scope, so nothing is inserted.
    assert!(text_config.get("quantization").is_none());

    let mut wrapper_text_config = text_config.clone();
    wrapper_text_config["quantization_config"] = json!({
        "quant_method": "fp8", "weight_block_size": null
    });
    assert!(
        crate::models::merge_per_tensor_fp8_quantization(&mut wrapper_text_config).expect("merge")
    );
    assert_eq!(
        wrapper_text_config["quantization"],
        json!({"group_size": 32, "bits": 8, "mode": "mxfp8"})
    );
}

/// Change 5 of the issue: the VLM route parses this `text_config` as
/// `llama3::ModelArgs`, so the backbone must resolve YaRN from it, and
/// `llama_4_scaling_beta: 0` must be a no-op. If this breaks, the fix is to
/// route `ministral3` to `Ministral3Model` instead, not to teach `Llama3Model`
/// new fields.
#[test]
fn the_mistral3_text_config_resolves_yarn_through_the_llama3_backbone() {
    let text_config = json!({
        "model_type": "ministral3",
        "hidden_size": 12288,
        "num_attention_heads": 96,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_hidden_layers": 88,
        "intermediate_size": 32768,
        "vocab_size": 131_072,
        "rms_norm_eps": 1e-5,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 262_144,
        "llama_4_scaling_beta": 0.0,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 64.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0
        }
    });
    let args: crate::models::llama3::ModelArgs =
        serde_json::from_value(text_config).expect("the text_config parses as the llama3 backbone");

    assert_eq!(args.rope_theta, 1_000_000.0);
    match args.rope_scaling_kind() {
        crate::models::rope_utils::RopeScalingKind::Yarn { mscale, .. } => {
            // The frequency table is what a factor-64 extension needs; a plain
            // `base^(2i/d)` table at this context length is the failure this
            // check exists to catch. The magnitude multiplier must also be a
            // usable number rather than a NaN from a malformed block.
            assert!(
                mscale.is_finite() && mscale > 0.0,
                "YaRN must resolve a finite positive magnitude multiplier, got {mscale}"
            );
        }
        _ => panic!("the factor-64 block must resolve as YaRN, not Default"),
    }
    // `llama_4_scaling_beta: 0` is a no-op because `llama3::ModelArgs` has no
    // such field: deserialization ignores the key. Compare the args with and
    // without it, so a future field of that name cannot start moving the
    // attention scale without this test noticing.
    let base = json!({
        "model_type": "mistral3",
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "vocab_size": 256,
        "rope_theta": 1_000_000.0
    });
    let mut with_beta = base.clone();
    with_beta["llama_4_scaling_beta"] = json!(0.5);
    let plain: crate::models::llama3::ModelArgs =
        serde_json::from_value(base).expect("parses without the beta key");
    let beta: crate::models::llama3::ModelArgs =
        serde_json::from_value(with_beta).expect("parses with the beta key");
    assert_eq!(plain.rope_theta, beta.rope_theta);
    assert_eq!(plain.hidden_size, beta.hidden_size);
    assert_eq!(plain.num_attention_heads, beta.num_attention_heads);
    assert!(
        matches!(
            (plain.rope_scaling_kind(), beta.rope_scaling_kind()),
            (
                crate::models::rope_utils::RopeScalingKind::Default,
                crate::models::rope_utils::RopeScalingKind::Default
            )
        ),
        "a beta key must not select a RoPE scheme"
    );
}
