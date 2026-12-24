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

use super::{
    apply_mistral_attention_head_override, build_mistral_text_config,
    inherit_quantization_if_missing, remap_transformers_five_prefixes,
};
use mlxcel_core::dtype;
use mlxcel_core::weights::WeightMap;
use serde_json::json;

use crate::models::rope_utils::Llama4QueryScale;

fn mistral_weight_map() -> WeightMap {
    let mut weights = WeightMap::new();
    weights.insert(
        "model.norm.weight".to_string(),
        mlxcel_core::ones(&[5120], dtype::FLOAT32),
    );
    weights.insert(
        "model.layers.0.mlp.gate_proj.weight".to_string(),
        mlxcel_core::ones(&[14336, 5120], dtype::FLOAT32),
    );
    weights.insert(
        "model.layers.31.self_attn.q_proj.weight".to_string(),
        mlxcel_core::ones(&[4096, 5120], dtype::FLOAT32),
    );
    weights.insert(
        "model.layers.0.self_attn.q_proj.weight".to_string(),
        mlxcel_core::ones(&[4096, 5120], dtype::FLOAT32),
    );
    weights
}

#[test]
fn apply_mistral_attention_head_override_uses_q_proj_shape() {
    let mut text_config = json!({
        "hidden_size": 5120,
        "head_dim": 128,
        "num_attention_heads": 40
    });

    apply_mistral_attention_head_override(&mut text_config, &mistral_weight_map());

    assert_eq!(text_config["num_attention_heads"], 32);
}

#[test]
fn build_mistral_text_config_infers_and_inherits_quantization() {
    let text_config = build_mistral_text_config(
        &json!({
            "text_config": {
                "head_dim": 128
            },
            "quantization": {
                "group_size": 128,
                "bits": 8
            }
        }),
        &mistral_weight_map(),
    )
    .unwrap();

    assert_eq!(text_config["hidden_size"], 5120);
    assert_eq!(text_config["num_hidden_layers"], 32);
    assert_eq!(text_config["intermediate_size"], 14336);
    assert_eq!(text_config["num_attention_heads"], 32);
    assert_eq!(text_config["quantization"]["group_size"], 128);
    assert_eq!(text_config["quantization"]["bits"], 8);
}

#[test]
fn build_mistral_text_config_preserves_existing_quantization() {
    let text_config = build_mistral_text_config(
        &json!({
            "text_config": {
                "head_dim": 128,
                "quantization": {
                    "group_size": 64,
                    "bits": 4
                }
            },
            "quantization": {
                "group_size": 128,
                "bits": 8
            }
        }),
        &mistral_weight_map(),
    )
    .unwrap();

    assert_eq!(text_config["quantization"]["group_size"], 64);
    assert_eq!(text_config["quantization"]["bits"], 4);
}

#[test]
fn inherit_quantization_if_missing_rejects_non_object_configs() {
    let mut text_config = json!(true);
    let full_config = json!({
        "quantization": {"group_size": 128, "bits": 8}
    });

    let err = inherit_quantization_if_missing(&mut text_config, &full_config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("Pixtral/Mistral3") && err.contains("text_config"));
}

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

/// The text-only route (`Ministral3Model::load_from_text_config`) parses
/// `text_config` on its own, while the checkpoint declares
/// `quantization_config` on the wrapper beside it, as both
/// `mistralai/Mistral-Medium-3.5-128B` and `mistralai/Ministral-3-3B-Instruct-2512`
/// do. The declaration must be read from the wrapper; checking `text_config`
/// alone never sees it.
#[test]
fn text_config_gets_the_mxfp8_block_from_the_wrapper_declaration() {
    let wrapper = json!({
        "model_type": "mistral3",
        "quantization_config": {
            "activation_scheme": "static",
            "dequantize": false,
            "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head"],
            "quant_method": "fp8",
            "weight_block_size": null
        },
        "text_config": {"model_type": "ministral3", "hidden_size": 12288}
    });
    let mut text_config = wrapper["text_config"].clone();
    // The nested config carries no declaration of its own.
    assert!(
        !crate::models::merge_per_tensor_fp8_quantization(&mut text_config.clone()).expect("merge")
    );
    assert!(
        crate::models::merge_per_tensor_fp8_quantization_into(&wrapper, &mut text_config)
            .expect("merge")
    );
    assert_eq!(
        text_config["quantization"],
        json!({"group_size": 32, "bits": 8, "mode": "mxfp8"})
    );

    // An explicit block on the text config still wins.
    let mut explicit = json!({"quantization": {"group_size": 64, "bits": 4}});
    assert!(
        !crate::models::merge_per_tensor_fp8_quantization_into(&wrapper, &mut explicit)
            .expect("merge")
    );
    assert_eq!(
        explicit["quantization"],
        json!({"group_size": 64, "bits": 4})
    );

    // A block FP8 wrapper is the other route's input.
    let mut block_wrapper = wrapper.clone();
    block_wrapper["quantization_config"]["weight_block_size"] = json!([128, 128]);
    let mut untouched = wrapper["text_config"].clone();
    assert!(
        !crate::models::merge_per_tensor_fp8_quantization_into(&block_wrapper, &mut untouched)
            .expect("merge")
    );
    assert!(untouched.get("quantization").is_none());
}

/// The VLM route merges into the wrapper and `build_mistral_text_config`
/// inherits the block, so the Llama backbone reads the planes as `mxfp8`.
#[test]
fn vlm_text_config_inherits_the_merged_mxfp8_block() {
    let mut wrapper = json!({
        "model_type": "mistral3",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": null},
        "text_config": {"model_type": "ministral3", "head_dim": 128}
    });
    assert!(crate::models::merge_per_tensor_fp8_quantization(&mut wrapper).expect("merge"));
    let text_config = build_mistral_text_config(&wrapper, &mistral_weight_map()).unwrap();
    assert_eq!(
        text_config["quantization"],
        json!({"group_size": 32, "bits": 8, "mode": "mxfp8"})
    );
}

/// The VLM route parses this `text_config` as `llama3::ModelArgs`, so the
/// backbone must resolve YaRN and the query scale from it (#3239, #4358).
/// `llama_4_scaling_beta: 0` must scale nothing.
#[test]
fn the_mistral3_text_config_resolves_yarn_through_the_llama3_backbone() {
    // `text_config` of `mistralai/Mistral-Medium-3.5-128B` as published: the
    // transformers-5 `rope_parameters` block, which the Llama args lift into
    // `rope_theta` plus `rope_scaling`.
    let text_config = json!({
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 12288,
        "intermediate_size": 28672,
        "max_position_embeddings": 262_144,
        "model_type": "ministral3",
        "num_attention_heads": 96,
        "num_hidden_layers": 88,
        "num_key_value_heads": 8,
        "pad_token_id": 11,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {
            "beta_fast": 4.0,
            "beta_slow": 1.0,
            "factor": 64.0,
            "llama_4_scaling_beta": 0,
            "mscale": 1.0,
            "mscale_all_dim": 0.0,
            "original_max_position_embeddings": 4096,
            "rope_theta": 1_000_000.0,
            "rope_type": "yarn",
            "type": "yarn"
        },
        "sliding_window": null,
        "tie_word_embeddings": false,
        "vocab_size": 131_072
    });
    let args: crate::models::llama3::ModelArgs =
        serde_json::from_value(text_config).expect("the text_config parses as the llama3 backbone");

    assert_eq!(args.rope_theta, 1_000_000.0);
    let scaling = args
        .rope_scaling
        .as_ref()
        .expect("the rope_parameters block lifts into rope_scaling");
    assert_eq!(scaling.factor, Some(64.0));
    assert_eq!(scaling.original_max_position_embeddings, Some(4096.0));
    assert_eq!(scaling.beta_fast, Some(4.0));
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
    assert_eq!(scaling.llama_4_scaling_beta, Some(0.0));
    assert_eq!(Llama4QueryScale::resolve(Some(scaling)), Ok(None));

    // The key scales queries from inside the rope block only. Outside it, it is
    // not a config key of any reference and must not select a RoPE scheme.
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
    assert_eq!(
        Llama4QueryScale::resolve(beta.rope_scaling.as_ref()),
        Ok(None)
    );
}
