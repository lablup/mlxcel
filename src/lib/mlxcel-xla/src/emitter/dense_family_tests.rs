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

use super::*;
use crate::emitter::config::{Config, NormStyle, RopeScaling, WeightScheme};
use crate::emitter::{emit_decode, emit_decode_batched, emit_decode_ragged, emit_prefill};
use crate::weights::weight_specs;

const MISTRAL: &str = include_str!("../../assets/mistral/config.json");
const ERNIE4_5: &str = include_str!("../../assets/ernie4_5/config.json");
const EXAONE4: &str = include_str!("../../assets/exaone4/config.json");
const HUNYUAN: &str = include_str!("../../assets/hunyuan_v1_dense/config.json");
const OLMO: &str = include_str!("../../assets/olmo/config.json");
const GLM4: &str = include_str!("../../assets/glm4/config.json");

fn parse(json: &str) -> Config {
    Config::from_json_str(json).unwrap_or_else(|e| panic!("config parses: {e}"))
}

/// `json` with `key` set to `value` (a JSON literal).
fn with(json: &str, key: &str, value: &str) -> String {
    let mut config: serde_json::Value = serde_json::from_str(json).expect("fixture is JSON");
    config[key] = serde_json::from_str(value).expect("value is JSON");
    config.to_string()
}

fn refusal(json: &str) -> String {
    Config::from_json_str(json).expect_err("the config is refused")
}

/// The names the loader reads for `config`, in upload order.
fn tensor_names(config: &Config) -> Vec<String> {
    weight_specs(config)
        .iter()
        .map(|spec| format!("{spec:?}"))
        .collect()
}

#[test]
fn every_model_type_has_one_row() {
    let mut seen = std::collections::HashSet::new();
    for family in FAMILIES {
        for model_type in family.model_types {
            assert!(seen.insert(*model_type), "{model_type} is listed twice");
            assert_eq!(
                lookup(Some(model_type)).map(|row| row.label),
                Some(family.label)
            );
        }
    }
    assert!(lookup(Some("qwen3")).is_none(), "qwen3 keeps its own arm");
    assert!(lookup(None).is_none());
}

/// GraniteMoE (#4196) is not a dense family, but its block is the Granite row.
#[test]
fn granitemoe_takes_the_granite_block() {
    assert!(lookup(Some("granitemoe")).is_none());
    assert_eq!(
        block_lookup(Some("granitemoe")).map(|row| row.label),
        Some("Granite")
    );
    assert_eq!(
        block_lookup(Some("llama")).map(|row| row.label),
        Some("Llama")
    );
    assert!(block_lookup(Some("qwen3_moe")).is_none());
}

/// A spec-crate row and the table row for the same family agree: the emitter
/// reads the shared facts instead of holding a second copy.
#[test]
fn rows_read_the_shared_family_facts() {
    for model_type in [
        "ministral3",
        "ernie4_5",
        "exaone4",
        "hunyuan_v1_dense",
        "olmo",
        "glm4",
        "cohere",
    ] {
        let row = lookup(Some(model_type)).expect("table row");
        let facts = mlxcel_model_spec::dense_family::dense_family_facts(model_type)
            .unwrap_or_else(|| panic!("{model_type} has shared facts"));
        assert_eq!(row.facts, facts, "{model_type}");
    }
}

#[test]
fn unsupported_family_message_lists_the_table() {
    let err = refusal(&with(MISTRAL, "model_type", "\"no_such_family\""));
    for label in [
        "Llama",
        "Mistral",
        "ERNIE-4.5",
        "EXAONE-4",
        "HunYuan",
        "OLMo",
        "GLM-4",
        "GLM-4.5",
        "dots.llm1",
        "ERNIE-4.5-MoE",
        "GraniteMoE",
    ] {
        assert!(err.contains(label), "names {label}: {err}");
    }
    assert!(err.contains("no_such_family"), "{err}");
    assert!(!err.contains("#501"), "no stale issue reference: {err}");
}

#[test]
fn mistral_is_untied_llama() {
    let c = parse(MISTRAL);
    assert_eq!(c.weight_scheme, WeightScheme::Llama);
    assert!(!c.tie_word_embeddings);
    assert!(!c.rope_interleaved && c.qk_norm.is_none() && !c.qkv_bias);
    // The config leaves the tie out: Mistral's default is untied.
    let mut config: serde_json::Value = serde_json::from_str(MISTRAL).unwrap();
    config
        .as_object_mut()
        .unwrap()
        .remove("tie_word_embeddings");
    assert!(!parse(&config.to_string()).tie_word_embeddings);
    // The same graph as an untied Llama with the same numbers.
    let llama = parse(&with(MISTRAL, "model_type", "\"llama\""));
    assert_eq!(emit_decode(&c, true), emit_decode(&llama, true));
    assert_eq!(emit_prefill(&c, true), emit_prefill(&llama, true));
}

#[test]
fn mistral_refuses_a_sliding_window() {
    let err = refusal(&with(MISTRAL, "sliding_window", "4096"));
    assert!(err.contains("sliding_window = 4096"), "{err}");
}

#[test]
fn ernie4_5_is_llama_with_interleaved_rope() {
    let c = parse(ERNIE4_5);
    assert!(c.rope_interleaved);
    assert!(c.tie_word_embeddings);
    let llama = parse(&with(ERNIE4_5, "model_type", "\"llama\""));
    assert!(!llama.rope_interleaved);
    assert_ne!(emit_decode(&c, true), emit_decode(&llama, true));
    let mut half_split = c.clone();
    half_split.rope_interleaved = false;
    assert_eq!(emit_decode(&half_split, true), emit_decode(&llama, true));
}

#[test]
fn ernie4_5_refuses_use_bias() {
    let err = refusal(&with(ERNIE4_5, "use_bias", "true"));
    assert!(err.contains("use_bias = true"), "{err}");
}

#[test]
fn exaone4_is_post_norm_with_qk_norm_before_rope() {
    let c = parse(EXAONE4);
    assert_eq!(c.norm_style, NormStyle::OlmoPost);
    let qk = c.qk_norm.expect("q/k norm");
    assert!(qk.per_head && !qk.one_plus);
    assert!(!c.qk_norm_after_rope);
    assert!(matches!(c.rope, RopeScaling::Llama3 { .. }));
    assert!(c.tie_word_embeddings);
    let names = tensor_names(&c);
    assert!(names.iter().any(|n| n.contains("self_attn.q_norm.weight")));
    assert!(
        names
            .iter()
            .any(|n| n.contains("post_feedforward_layernorm.weight"))
    );
    assert!(!names.iter().any(|n| n.contains("input_layernorm")));
}

#[test]
fn partial_rotary_width_must_be_even_and_positive() {
    for factor in ["0.0", "-0.5", "0.3"] {
        let err = refusal(&with(GLM4, "partial_rotary_factor", factor));
        assert!(err.contains("partial_rotary_factor"), "{factor}: {err}");
    }
}

#[test]
fn exaone4_refuses_hybrid_attention() {
    let err = refusal(&with(EXAONE4, "sliding_window_pattern", "\"LLLG\""));
    assert!(err.contains("sliding_window_pattern = \"LLLG\""), "{err}");
    let err = refusal(&with(
        EXAONE4,
        "layer_types",
        "[\"sliding_attention\", \"full_attention\"]",
    ));
    assert!(err.contains("layer_types"), "{err}");
    let all_global = parse(&with(
        EXAONE4,
        "layer_types",
        "[\"full_attention\", \"full_attention\"]",
    ));
    assert!(all_global.qk_norm.is_some());
}

#[test]
fn hunyuan_norms_after_rope_on_the_alpha_base() {
    let c = parse(HUNYUAN);
    let qk = c.qk_norm.expect("q/k norm");
    assert!(qk.per_head);
    assert!(c.qk_norm_after_rope);
    assert_eq!(c.rope, RopeScaling::Plain);
    // head_dim 4: 10000 * 1000^(4/2).
    let expected = f64::from(mlxcel_model_spec::dense_family::ntk_alpha_rope_base(
        10000.0, 1000.0, 4,
    ));
    assert_eq!(c.rope_theta, expected);
    assert!(c.rope_theta > 9.0e9, "{}", c.rope_theta);
    let names = tensor_names(&c);
    assert!(
        names
            .iter()
            .any(|n| n.contains("self_attn.query_layernorm.weight"))
    );
    assert!(
        names
            .iter()
            .any(|n| n.contains("self_attn.key_layernorm.weight"))
    );

    // Norm placement is in the graph: moving it before RoPE changes the emit.
    let mut before = c.clone();
    before.qk_norm_after_rope = false;
    assert_ne!(emit_decode(&c, true), emit_decode(&before, true));
}

#[test]
fn hunyuan_without_alpha_or_qk_norm() {
    let plain = parse(&with(HUNYUAN, "rope_scaling", "null"));
    assert_eq!(plain.rope_theta, 10000.0);
    let zero = parse(&with(
        HUNYUAN,
        "rope_scaling",
        r#"{"type":"dynamic","alpha":0}"#,
    ));
    assert_eq!(zero.rope_theta, 10000.0);
    let off = parse(&with(HUNYUAN, "use_qk_norm", "false"));
    assert!(off.qk_norm.is_none() && !off.qk_norm_after_rope);
    let err = refusal(&with(
        HUNYUAN,
        "rope_scaling",
        r#"{"type":"dynamic","alpha":-2.0}"#,
    ));
    assert!(err.contains("alpha"), "{err}");
}

/// The alpha stretch belongs to HunYuan's facts: another family's `dynamic`
/// block keeps its base.
#[test]
fn alpha_base_applies_to_ntk_alpha_families_only() {
    let llama = parse(&with(HUNYUAN, "model_type", "\"llama\""));
    assert_eq!(llama.rope_theta, 10000.0);
}

#[test]
fn olmo_maps_its_config_and_reads_no_norm_tensors() {
    let c = parse(OLMO);
    assert_eq!(c.weight_scheme, WeightScheme::Olmo);
    assert_eq!((c.hidden, c.n_q, c.n_kv, c.n_layers), (8, 2, 2, 2));
    assert_eq!(c.head_dim, 4);
    // mlp_ratio 4 is the fused width; each half is 16.
    assert_eq!(c.inter, 16);
    // The embedding table is `embedding_size` rows, not `vocab_size`.
    assert_eq!(c.vocab, 12);
    assert!(c.layernorm && c.norm_weightless && !c.norm_bias);
    assert!(c.fused_qkv && c.fused_gate_up);
    assert!(c.tie_word_embeddings);
    assert_eq!(c.eps, mlxcel_model_spec::dense_family::OLMO_NORM_EPS);

    let names = tensor_names(&c);
    assert!(
        names
            .iter()
            .any(|n| n.contains("model.transformer.wte.weight"))
    );
    assert!(
        names
            .iter()
            .any(|n| n.contains("model.transformer.blocks.1.att_proj.weight"))
    );
    assert!(
        names
            .iter()
            .any(|n| n.contains("model.transformer.blocks.0.ff_proj.weight"))
    );
    assert!(!names.iter().any(|n| n.contains("unused.")), "{names:?}");
    assert!(!emit_decode(&c, true).contains("in_ln"));
    assert!(!emit_decode(&c, true).contains("final_norm"));

    let untied = parse(&with(OLMO, "weight_tying", "false"));
    assert!(
        tensor_names(&untied)
            .iter()
            .any(|n| n.contains("model.transformer.ff_out.weight"))
    );
}

/// OLMo's norms have no weight, so nothing multiplies the normalized value: no
/// graph has a multiply by a broadcast constant one.
#[test]
fn olmo_norms_multiply_by_no_ones() {
    let c = parse(OLMO);
    let graphs = [
        ("decode", emit_decode(&c, true)),
        ("prefill", emit_prefill(&c, true)),
        ("ragged", emit_decode_ragged(&c, 2, false).unwrap()),
    ];
    for (kind, graph) in graphs {
        let defined = |pred: &dyn Fn(&str) -> bool| -> Vec<String> {
            graph
                .lines()
                .filter_map(|line| line.trim().split_once(" = "))
                .filter(|(_, op)| pred(op))
                .map(|(name, _)| name.to_string())
                .collect()
        };
        // The operands of an op, up to its attributes or its type.
        let reads = |op: &str, name: &str| op.split([' ', ',', ':']).any(|token| token == name);
        let ones = defined(&|op| op.starts_with("stablehlo.constant dense<0x3F800000>"));
        assert!(!ones.is_empty(), "{kind}: the emitter's shared one");
        let mut spread = ones;
        for _ in 0..2 {
            let next = defined(&|op| {
                op.starts_with("stablehlo.broadcast_in_dim")
                    && spread.iter().any(|name| reads(op, name))
            });
            spread.extend(next);
        }
        let scaled = defined(&|op| {
            op.starts_with("stablehlo.multiply") && spread.iter().any(|name| reads(op, name))
        });
        assert_eq!(scaled, Vec::<String>::new(), "{kind}: multiplies by ones");
        // Both block norms of both layers and the final norm are still there.
        assert_eq!(graph.matches("stablehlo.rsqrt").count(), 5, "{kind}");
    }
}

/// The superseded uniform batched decode normalizes with RMSNorm only, so it
/// refuses a LayerNorm family, with or without a norm weight.
#[test]
fn uniform_batched_decode_refuses_layernorm_families() {
    let starcoder2 = parse(include_str!("../../assets/starcoder2/config.json"));
    assert!(starcoder2.layernorm && !starcoder2.norm_weightless);
    for c in [parse(OLMO), starcoder2] {
        let err = emit_decode_batched(&c, 2, false).unwrap_err();
        assert!(err.contains("no LayerNorm"), "{err}");
    }
}

#[test]
fn olmo_refuses_unreproduced_variants_by_name() {
    let cases = [
        ("clip_qkv", "8.0", "clip_qkv = 8.0"),
        ("rope", "false", "rope = false"),
        ("alibi", "true", "alibi = true"),
        ("block_type", "\"parallel\"", "block_type = \"parallel\""),
        ("activation_type", "\"gelu\"", "activation_type = \"gelu\""),
        ("layer_norm_type", "\"rms\"", "layer_norm_type = \"rms\""),
        (
            "layer_norm_with_affine",
            "true",
            "layer_norm_with_affine = true",
        ),
        (
            "attention_layer_norm",
            "true",
            "attention_layer_norm = true",
        ),
        (
            "multi_query_attention",
            "true",
            "multi_query_attention = true",
        ),
        ("include_bias", "true", "include_bias = true"),
        ("scale_logits", "true", "scale_logits = true"),
    ];
    for (key, value, named) in cases {
        let err = refusal(&with(OLMO, key, value));
        assert!(err.contains(named), "{key}: {err}");
    }
    // A null clip is the released checkpoints' value.
    parse(&with(OLMO, "clip_qkv", "null"));
}

#[test]
fn olmo_refuses_grouped_key_value_heads() {
    // The fixture has two query heads.
    let err = refusal(&with(OLMO, "n_kv_heads", "1"));
    assert!(err.contains("n_kv_heads = 1"), "{err}");
    parse(&with(OLMO, "n_kv_heads", "2"));
    parse(&with(OLMO, "n_kv_heads", "null"));
}

#[test]
fn llama_shaped_rows_refuse_attention_bias() {
    for model_type in ["\"llama\"", "\"mistral\"", "\"minicpm\""] {
        let json = with(MISTRAL, "model_type", model_type);
        let err = refusal(&with(&json, "attention_bias", "true"));
        assert!(err.contains("attention_bias = true"), "{model_type}: {err}");
    }
}

#[test]
fn glm4_is_sandwich_norm_with_partial_interleaved_rope() {
    let c = parse(GLM4);
    assert_eq!(c.weight_scheme, WeightScheme::Glm4);
    assert_eq!(c.norm_style, NormStyle::GemmaFf);
    assert!(c.qkv_bias && !c.attn_o_bias && !c.mlp_bias);
    assert!(c.fused_gate_up && !c.fused_qkv);
    assert!(c.rope_interleaved);
    assert_eq!(c.rotary_dim, Some(2));
    assert!(!c.tie_word_embeddings);

    let names = tensor_names(&c);
    for name in [
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_self_attn_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.post_mlp_layernorm.weight",
        "model.layers.0.mlp.gate_up_proj.weight",
        "model.layers.0.self_attn.q_proj.bias",
    ] {
        assert!(names.iter().any(|n| n.contains(name)), "{name}: {names:?}");
    }
}

#[test]
fn glm4_reads_its_config_switches() {
    let no_bias = parse(&with(GLM4, "attention_bias", "false"));
    assert!(!no_bias.qkv_bias);
    let half_split = parse(&with(GLM4, "rope_traditional", "false"));
    assert!(!half_split.rope_interleaved);
    let full = parse(&with(GLM4, "partial_rotary_factor", "1.0"));
    assert_eq!(full.rotary_dim, None);
    // An absent factor is GLM-4's 0.5.
    let mut config: serde_json::Value = serde_json::from_str(GLM4).unwrap();
    config
        .as_object_mut()
        .unwrap()
        .remove("partial_rotary_factor");
    assert_eq!(parse(&config.to_string()).rotary_dim, Some(2));
}
