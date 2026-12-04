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

use serde_json::{Value, json};

use super::*;

/// The released checkpoint's text config, minus `layer_types` (derived from
/// `full_attention_interval`) and the per-module quantization overrides.
fn released() -> Value {
    json!({
        "model_type": "qwen4_exp_text",
        "hidden_size": 2560,
        "num_hidden_layers": 48,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_value_heads": 48,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "shared_expert_intermediate_size": 640,
        "moe_intermediate_size": 640,
        "rms_norm_eps": 1e-6,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "hc_count": 4,
        "hc_lowrank": 320,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2560,
        "eos_token_id": 248044,
        "output_gate_type": "sigmoid",
        "rope_parameters": {
            "mrope_interleaved": true,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default"
        },
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "model.layers.0.mlp.switch_mlp.gate_proj": {"group_size": 64, "bits": 2, "mode": "affine"},
            "model.layers.0.attn_hyper_connection.input_mix_weight_down": {"group_size": 64, "bits": 8, "mode": "affine"},
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_7": {"group_size": 32, "bits": 4, "mode": "affine"}
        }
    })
}

fn resolve(patch: Value) -> Result<ResolvedQwen4ExpConfig, Qwen4ExpConfigError> {
    let mut raw = released();
    for (key, value) in patch.as_object().expect("patch is an object") {
        raw[key] = value.clone();
    }
    let config: Qwen4ExpConfig = serde_json::from_value(raw).expect("config deserializes");
    config.resolve()
}

#[test]
fn sparse_attention_switches_default_and_override_independently() {
    let defaults = resolve(json!({})).unwrap().raw;
    assert!(defaults.sparse_attention);
    assert_eq!(defaults.sparse_prefill_min_context, 32768);
    assert!(defaults.sparse_prefill_fused);

    let config = resolve(json!({
        "sparse_attention": false,
        "sparse_prefill_min_context": 0,
        "sparse_prefill_fused": false,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "indexed_attention"],
        "ple_layer_ids": [1],
    }))
    .unwrap();
    assert!(!config.raw.sparse_attention);
    assert_eq!(config.raw.sparse_prefill_min_context, 0);
    assert!(!config.raw.sparse_prefill_fused);
    assert_eq!(config.layer_types.unwrap()[1], QWEN_SPARSE_ATTENTION);
}

#[test]
fn released_config_resolves_to_the_published_geometry() {
    let config = resolve(json!({})).unwrap();
    assert_eq!(config.head_dim, 256);
    assert_eq!(config.rope_dims(), 64);
    assert_eq!(config.ngram_heads(), 16);
    assert_eq!(config.eos_token_id, Some(248044));
    assert_eq!(config.output_gate, OutputGate::Sigmoid);
    let attention: Vec<usize> = (0..48).filter(|&i| !config.is_linear_layer(i)).collect();
    assert_eq!(attention, (3..48).step_by(4).collect::<Vec<_>>());
    assert_eq!(config.ple_index(1), Some(0));
    assert_eq!(config.ple_index(2), None);
}

#[test]
fn quantization_overrides_are_resolved_per_module() {
    let config = resolve(json!({})).unwrap();
    let table = &config.quantization;
    assert_eq!(
        table.for_module("model.layers.0.mlp.switch_mlp.gate_proj"),
        (64, 2)
    );
    assert_eq!(
        table.for_module("model.layers.0.attn_hyper_connection.input_mix_weight_down"),
        (64, 8)
    );
    assert_eq!(
        table.for_module("model.layers.1.ple.ple_embedding.ngram_embedding.shards.7"),
        (32, 4),
        "override keys are canonicalized like weight keys"
    );
    assert_eq!(table.for_module("model.layers.5.self_attn.q_proj"), (64, 4));
}

#[test]
fn full_attention_layer_types_are_renamed_to_qwen_sparse_attention() {
    let types: Vec<&str> = (0..48)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let config = resolve(json!({ "layer_types": types })).unwrap();
    let kinds = config.layer_types.as_ref().expect("listed kinds are kept");
    assert_eq!(kinds[3], QWEN_SPARSE_ATTENTION);
    assert_eq!(kinds[0], LINEAR_ATTENTION);
}

/// The layer count is not bounded until the weights load, so kinds derived
/// from `full_attention_interval` are answered per layer, not materialized.
#[test]
fn derived_layer_kinds_keep_no_per_layer_list() {
    assert!(resolve(json!({})).unwrap().layer_types.is_none());

    let layers: u64 = 1 << 40;
    let config = resolve(json!({ "num_hidden_layers": layers })).unwrap();
    assert!(config.layer_types.is_none());
    assert!(config.is_linear_layer(0));
    assert!(!config.is_linear_layer(layers as usize - 1));
}

#[test]
fn eos_list_resolves_to_its_first_entry() {
    let config = resolve(json!({ "eos_token_id": [248044, 248046] })).unwrap();
    assert_eq!(config.eos_token_id, Some(248044));
}

/// One test per rejection, each patching one field of the released config.
macro_rules! rejects {
    ($($name:ident: $patch:expr => $expected:expr;)+) => {
        $(
            #[test]
            fn $name() {
                assert_eq!(resolve($patch).unwrap_err(), $expected);
            }
        )+
    };
}

rejects! {
    rejects_layer_types_of_the_wrong_length:
        json!({ "layer_types": ["linear_attention", "full_attention"] })
        => Qwen4ExpConfigError::LayerTypesLength { got: 2, expected: 48 };
    rejects_unknown_layer_types:
        json!({ "num_hidden_layers": 4, "ple_layer_ids": [], "layer_types": ["linear_attention", "sliding_attention", "linear_attention", "full_attention"] })
        => Qwen4ExpConfigError::UnsupportedLayerTypes(vec!["sliding_attention".to_string()]);
    rejects_a_single_hyper_connection_stream:
        json!({ "hc_count": 1 })
        => Qwen4ExpConfigError::HcCount(1);
    rejects_an_unknown_output_gate:
        json!({ "output_gate_type": "relu" })
        => Qwen4ExpConfigError::OutputGateType(Some("relu".to_string()));
    rejects_a_null_output_gate:
        json!({ "output_gate_type": null })
        => Qwen4ExpConfigError::OutputGateType(None);
    rejects_more_than_one_indexer_key_head:
        json!({ "indexer_kv_heads": 2 })
        => Qwen4ExpConfigError::IndexerKvHeads(2);
    rejects_a_zero_indexer_compress_ratio:
        json!({ "indexer_compress_ratio": 0 })
        => Qwen4ExpConfigError::IndexerCompressRatio;
    rejects_an_indexer_budget_that_is_not_a_whole_number_of_blocks:
        json!({ "indexer_budget": 2050 })
        => Qwen4ExpConfigError::IndexerBudget { budget: 2050, ratio: 4 };
    rejects_a_ple_width_not_divisible_by_the_ngram_heads:
        json!({ "ple_embed_dim": 2561 })
        => Qwen4ExpConfigError::PleEmbedDim { ple_embed_dim: 2561, ngram_heads: 16 };
    rejects_unigram_only_ngrams:
        json!({ "ngram_size": 1 })
        => Qwen4ExpConfigError::PleEmbedDim { ple_embed_dim: 2560, ngram_heads: 0 };
    rejects_zero_indexed_ple_layers:
        json!({ "ple_layer_ids": [0] })
        => Qwen4ExpConfigError::PleLayerIds { invalid: vec![0], num_hidden_layers: 48 };
    rejects_ple_layers_past_the_last_layer:
        json!({ "ple_layer_ids": [49] })
        => Qwen4ExpConfigError::PleLayerIds { invalid: vec![49], num_hidden_layers: 48 };
    rejects_ple_on_an_attention_layer:
        json!({ "ple_layer_ids": [4] })
        => Qwen4ExpConfigError::PleOnNonLinearLayer(vec![4]);
    rejects_ple_without_an_eos_token:
        json!({ "eos_token_id": null })
        => Qwen4ExpConfigError::MissingEosForPle;
    rejects_a_non_integer_eos_token:
        json!({ "eos_token_id": "248044" })
        => Qwen4ExpConfigError::EosTokenId("\"248044\"".to_string());
    rejects_rope_parameters_missing_required_keys:
        json!({ "rope_parameters": { "rope_theta": 10000000 } })
        => Qwen4ExpConfigError::RopeParameters(vec![
            "mrope_section".to_string(),
            "type".to_string(),
            "partial_rotary_factor".to_string(),
        ]);
    rejects_a_malformed_mrope_section:
        json!({ "rope_parameters": { "type": "default", "mrope_section": "11,11,10", "rope_theta": 10000000, "partial_rotary_factor": 0.25 } })
        => Qwen4ExpConfigError::RopeParameterType { field: "mrope_section", value: "\"11,11,10\"".to_string() };
    rejects_ple_storage_without_a_manifest:
        json!({ "ple_storage": { "cache_rows": 16 } })
        => Qwen4ExpConfigError::PleStorage { field: "manifest", reason: "ple_storage requires a manifest path".to_string() };
    rejects_a_negative_ple_storage_cache_rows:
        json!({ "ple_storage": { "manifest": "ple.json", "cache_rows": -1 } })
        => Qwen4ExpConfigError::PleStorage { field: "cache_rows", reason: "must be a non-negative integer, got -1".to_string() };
    rejects_a_zero_hidden_size:
        json!({ "hidden_size": 0 })
        => Qwen4ExpConfigError::Zero { field: "hidden_size" };
    rejects_a_zero_indexer_budget:
        json!({ "indexer_budget": 0 })
        => Qwen4ExpConfigError::Zero { field: "indexer_budget" };
    rejects_kv_heads_that_do_not_divide_the_query_heads:
        json!({ "num_key_value_heads": 5 })
        => Qwen4ExpConfigError::HeadGrouping { heads: 24, kv_heads: 5 };
    rejects_more_experts_per_token_than_experts:
        json!({ "num_experts_per_tok": 513 })
        => Qwen4ExpConfigError::ExpertsPerToken { per_token: 513, experts: 512 };
    rejects_a_dimension_past_the_i32_limit:
        json!({ "hidden_size": 2_147_483_648u64 })
        => Qwen4ExpConfigError::I32Limit { field: "hidden_size", value: 2_147_483_648 };
    rejects_a_compress_ratio_that_would_truncate_to_zero:
        json!({ "indexer_compress_ratio": 4_294_967_296u64 })
        => Qwen4ExpConfigError::I32Limit { field: "indexer_compress_ratio", value: 4_294_967_296 };
    rejects_a_product_past_the_i32_limit:
        json!({ "hc_count": 1_048_576 })
        => Qwen4ExpConfigError::I32Limit { field: "hc_count * hidden_size", value: 2_684_354_560 };
    rejects_a_rotary_width_wider_than_the_head:
        json!({ "rope_parameters": { "type": "default", "mrope_section": [11, 11, 10], "rope_theta": 10000000, "partial_rotary_factor": 1.5 } })
        => Qwen4ExpConfigError::RopeWidth { rope_dims: 384, head_dim: 256 };
    rejects_an_odd_rotary_width:
        json!({ "rope_parameters": { "type": "default", "mrope_section": [11, 11, 10], "rope_theta": 10000000, "partial_rotary_factor": 0.25390625 } })
        => Qwen4ExpConfigError::RopeWidth { rope_dims: 65, head_dim: 256 };
    rejects_an_empty_mrope_section:
        json!({ "rope_parameters": { "type": "default", "mrope_section": [], "rope_theta": 10000000, "partial_rotary_factor": 0.25 } })
        => Qwen4ExpConfigError::MropeSection { section: vec![], half: 32 };
    rejects_a_fourth_mrope_section:
        json!({ "rope_parameters": { "type": "default", "mrope_section": [11, 11, 10, 1], "rope_theta": 10000000, "partial_rotary_factor": 0.25 } })
        => Qwen4ExpConfigError::MropeSection { section: vec![11, 11, 10, 1], half: 32 };
    rejects_a_negative_mrope_section:
        json!({ "rope_parameters": { "type": "default", "mrope_section": [11, -1, 10], "rope_theta": 10000000, "partial_rotary_factor": 0.25 } })
        => Qwen4ExpConfigError::MropeSection { section: vec![11, -1, 10], half: 32 };
    rejects_an_mrope_section_wider_than_the_rotary_half:
        json!({ "rope_parameters": { "type": "default", "mrope_section": [11, 700000000, 10], "rope_theta": 10000000, "partial_rotary_factor": 0.25 } })
        => Qwen4ExpConfigError::MropeSection { section: vec![11, 700_000_000, 10], half: 32 };
}

/// A pair reaches `gather_qmm` / `quantized_matmul` either as the default the
/// text config inherits from the top-level block or as one module's override.
#[test]
fn hostile_quantization_pairs_are_refused_as_default_and_as_override() {
    use crate::models::switch_layers::HOSTILE_QUANT_PARAMS;

    let mut text = released();
    text.as_object_mut()
        .expect("released config is an object")
        .remove("quantization");
    let full = |quantization: Value| json!({ "text_config": text, "quantization": quantization });
    text_config_from_full(&full(json!({ "group_size": 64, "bits": 4 })))
        .expect("an honest inherited quantization block resolves");

    for (group_size, bits, field) in HOSTILE_QUANT_PARAMS {
        for (module, quantization) in [
            (
                "<default>",
                json!({ "group_size": group_size, "bits": bits }),
            ),
            (
                "model.layers.0.mlp.switch_mlp.up_proj",
                json!({
                    "group_size": 64,
                    "bits": 4,
                    "model.layers.0.mlp.switch_mlp.up_proj": { "group_size": group_size, "bits": bits }
                }),
            ),
        ] {
            let error = text_config_from_full(&full(quantization)).expect_err(&format!(
                "{module} (group_size {group_size}, bits {bits}) must be refused"
            ));
            assert!(
                error.contains(&format!("quantization.{module} declares"))
                    && error.contains(&format!("quantization.{field} (")),
                "{module} (group_size {group_size}, bits {bits}) must be blamed on {field}: {error}"
            );
        }
    }
}

fn qwen4_moe_config(name: &str) -> Value {
    let path = format!(
        "{}/tests/fixtures/qwen4_moe/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}")))
        .expect("config.json parses")
}

/// Issue #3767: the released `Qwen/Qwen4-35B-A3B` text config, and the
/// mlx-lm conversion's copy of it, resolve to the published geometry.
#[test]
fn qwen4_moe_released_text_config_resolves_to_the_published_geometry() {
    for name in [
        "Qwen4-35B-A3B.config.json",
        "Qwen4-35B-A3B-4bit-text.config.json",
    ] {
        let full = qwen4_moe_config(name);
        let config = text_config_from_full(&full).unwrap_or_else(|e| panic!("{name}: {e}"));
        let raw = &config.raw;
        assert_eq!(raw.model_type, "qwen4_moe_text");

        // 40 layers, every fourth one Qwen Sparse Attention: the checkpoint
        // spells them `full_attention`, and each carries an indexer.
        assert_eq!(raw.num_hidden_layers, 40);
        let kinds = config
            .layer_types
            .as_ref()
            .expect("layer_types are explicit");
        assert_eq!(
            kinds
                .iter()
                .filter(|kind| *kind == QWEN_SPARSE_ATTENTION)
                .count(),
            10,
            "{name}"
        );
        assert_eq!(
            kinds
                .iter()
                .filter(|kind| *kind == LINEAR_ATTENTION)
                .count(),
            30
        );
        assert!((0..40).all(|layer| config.is_linear_layer(layer) == ((layer + 1) % 4 != 0)));

        assert_eq!((raw.num_experts, raw.num_experts_per_tok), (256, 8));
        assert_eq!(
            (
                raw.moe_intermediate_size,
                raw.shared_expert_intermediate_size
            ),
            (512, 512)
        );
        assert_eq!((raw.hc_count, raw.hc_lowrank), (4, 256));
        assert_eq!(raw.split_ngram_parts, 128);
        assert_eq!((raw.ngram_size, raw.heads_per_ngram), (3, 8));
        assert_eq!(config.ngram_heads(), 16);
        assert_eq!(raw.ngram_vocab_size_base, 10_000_000);
        assert_eq!(config.ple_layer_ids, [2]);
        assert_eq!(config.ple_embed_dim, 2048);
        assert_eq!(
            (
                raw.indexer_n_heads,
                raw.indexer_kv_heads,
                raw.indexer_head_dim
            ),
            (4, 1, 128)
        );
        assert_eq!((raw.indexer_budget, raw.indexer_compress_ratio), (2048, 4));

        // Interleaved MRoPE over [11, 11, 10] on a quarter of each head,
        // read from `rope_parameters` (which spells its type `rope_type`).
        assert_eq!(config.rope.mrope_section, [11, 11, 10]);
        assert_eq!(config.rope.partial_rotary_factor, 0.25);
        assert_eq!(config.rope.rope_theta, 10_000_000.0);
        assert_eq!(config.head_dim, 256);
        assert_eq!(config.rope_dims(), 64);
        assert_eq!(
            full["text_config"]["rope_parameters"]["mrope_interleaved"],
            true
        );

        // The config has no `norm_topk_prob`; transformers defaults it to
        // true (`configuration_qwen4_moe.py`), and so does the routing here.
        assert!(full["text_config"].get("norm_topk_prob").is_none());
        assert!(raw.norm_topk_prob);

        assert_eq!(config.output_gate, OutputGate::Sigmoid);
        // The n-gram context resets at the text config's EOS, not at the
        // generation stop list.
        assert_eq!(config.eos_token_id, Some(248_044));
        assert_eq!(raw.max_position_embeddings, 1_048_576);
        assert!(!raw.tie_word_embeddings);
    }
}

fn qwen4_moe_text(patch: Value) -> Result<ResolvedQwen4ExpConfig, String> {
    let mut full = qwen4_moe_config("Qwen4-35B-A3B.config.json");
    for (key, value) in patch.as_object().expect("patch is an object") {
        if value.is_null() {
            full["text_config"].as_object_mut().unwrap().remove(key);
        } else {
            full["text_config"][key] = value.clone();
        }
    }
    text_config_from_full(&full)
}

/// An explicit `norm_topk_prob: false` is carried to the routing, where the
/// MoE block skips the top-k renormalization.
#[test]
fn qwen4_moe_explicit_norm_topk_prob_false_is_honored() {
    assert!(
        !qwen4_moe_text(json!({"norm_topk_prob": false}))
            .unwrap()
            .raw
            .norm_topk_prob
    );
    assert!(
        qwen4_moe_text(json!({"norm_topk_prob": true}))
            .unwrap()
            .raw
            .norm_topk_prob
    );
}

/// `qwen4_moe`'s config class defaults `output_gate_type` from `hidden_act`
/// (mlx-vlm `mlx_vlm/models/qwen4_moe/config.py`); `qwen4_exp` does not.
#[test]
fn qwen4_moe_output_gate_defaults_from_hidden_act() {
    // The released config names it; that wins.
    assert_eq!(
        qwen4_moe_text(json!({})).unwrap().output_gate,
        OutputGate::Sigmoid
    );
    // Absent or null: `hidden_act` (silu on the release) decides.
    let absent = qwen4_moe_text(json!({"output_gate_type": null})).unwrap();
    assert_eq!(absent.output_gate, OutputGate::Silu);
    let mut full = qwen4_moe_config("Qwen4-35B-A3B.config.json");
    full["text_config"]["output_gate_type"] = Value::Null;
    assert_eq!(
        text_config_from_full(&full).unwrap().output_gate,
        OutputGate::Silu
    );
    full["text_config"]["hidden_act"] = json!("sigmoid");
    assert_eq!(
        text_config_from_full(&full).unwrap().output_gate,
        OutputGate::Sigmoid
    );
    // An activation that is not a gate is still refused by name.
    full["text_config"]["hidden_act"] = json!("gelu");
    let error = text_config_from_full(&full).unwrap_err();
    assert!(error.contains("output_gate_type"), "{error}");

    // `qwen4_exp` keeps its own contract: absent means sigmoid, null is refused.
    assert_eq!(resolve(json!({})).unwrap().output_gate, OutputGate::Sigmoid);
    assert!(resolve(json!({"output_gate_type": null})).is_err());
}

/// `qwen4_moe` normalizes `rope_parameters` (mlx-vlm
/// `normalize_rope_parameters`): absent keys take the Qwen4 defaults, where
/// `qwen4_exp` requires all four.
#[test]
fn qwen4_moe_rope_parameters_take_the_qwen4_defaults_when_absent() {
    let config = qwen4_moe_text(json!({"rope_parameters": {"rope_theta": 5000000}})).unwrap();
    assert_eq!(config.rope.rope_theta, 5_000_000.0);
    assert_eq!(config.rope.partial_rotary_factor, 1.0);
    assert_eq!(config.rope.mrope_section, [11, 11, 10]);
    assert_eq!(config.rope_dims(), 256);

    let config = qwen4_moe_text(json!({"rope_parameters": null})).unwrap();
    assert_eq!(config.rope.rope_theta, 10_000.0);
    assert_eq!(config.rope.partial_rotary_factor, 1.0);

    // Not a `qwen4_moe` text config: the strict contract is unchanged.
    assert!(matches!(
        resolve(json!({"rope_parameters": {"rope_theta": 10000000}})),
        Err(Qwen4ExpConfigError::RopeParameters(_))
    ));
}

/// A top-level boolean `tie_word_embeddings` overrides the text config's,
/// as upstream's `Model.__init__` does.
#[test]
fn top_level_tie_word_embeddings_overrides_the_text_config() {
    let mut full = qwen4_moe_config("Qwen4-35B-A3B.config.json");
    full["text_config"]["tie_word_embeddings"] = json!(false);
    full["tie_word_embeddings"] = json!(true);
    assert!(
        text_config_from_full(&full)
            .unwrap()
            .raw
            .tie_word_embeddings
    );
    full.as_object_mut().unwrap().remove("tie_word_embeddings");
    assert!(
        !text_config_from_full(&full)
            .unwrap()
            .raw
            .tie_word_embeddings
    );
}
