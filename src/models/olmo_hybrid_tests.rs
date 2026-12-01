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

//! Unit tests for OLMo Hybrid (#2377): the layer schedule, the conv-state
//! retention and chunked-prefill contract of the linear layers, the
//! full-width q/k norms of the full layers, config parsing, and the NoPE
//! resolution of the published checkpoint shapes.

use super::*;
use mlxcel_core::utils::array_to_vec_f32;
use mlxcel_core::weights::WeightMap;
use serde_json::json;

const H: i32 = 8;
const FFN: i32 = 16;
const VOCAB: i32 = 12;
const HEADS: i32 = 2;
const HD: i32 = 4;
const LINEAR_STATE_HEADS: i32 = 2;
const LINEAR_STATE_HEAD_DIM: i32 = 4;
const KEY_DIM: i32 = LINEAR_STATE_HEADS * LINEAR_STATE_HEAD_DIM;
const VALUE_DIM: i32 = LINEAR_STATE_HEADS * LINEAR_STATE_HEAD_DIM;
const KERNEL: i32 = 4;

fn tiny_config() -> OlmoHybridConfig {
    serde_json::from_value(json!({
        "model_type": "olmo_hybrid",
        "hidden_size": H,
        "intermediate_size": FFN,
        "num_hidden_layers": 4,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "rms_norm_eps": 1e-6,
        "vocab_size": VOCAB,
        "max_position_embeddings": 64,
        "linear_num_key_heads": LINEAR_STATE_HEADS,
        "linear_num_value_heads": LINEAR_STATE_HEADS,
        "linear_key_head_dim": LINEAR_STATE_HEAD_DIM,
        "linear_value_head_dim": LINEAR_STATE_HEAD_DIM,
        "linear_conv_kernel_dim": KERNEL,
        "linear_allow_neg_eigval": true,
        "tie_word_embeddings": false,
        "attention_bias": false,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention"
        ]
    }))
    .expect("tiny olmo_hybrid config parses")
}

fn deterministic(shape: &[i32], phase: f32) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let values: Vec<f32> = (0..n)
        .map(|i| ((i as f32 + phase) * 0.31).sin() * 0.2)
        .collect();
    mlxcel_core::from_slice_f32(&values, shape)
}

fn ones(shape: &[i32]) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    mlxcel_core::from_slice_f32(&vec![1.0; n as usize], shape)
}

fn add(weights: &mut WeightMap, phase: &mut f32, name: impl Into<String>, shape: &[i32]) {
    *phase += 3.0;
    weights.insert(name.into(), deterministic(shape, *phase));
}

fn tiny_weights(config: &OlmoHybridConfig) -> WeightMap {
    let mut weights = WeightMap::new();
    let mut phase = 1.0f32;
    add(
        &mut weights,
        &mut phase,
        "model.embed_tokens.weight",
        &[VOCAB, H],
    );
    weights.insert("model.norm.weight".into(), ones(&[H]));
    add(&mut weights, &mut phase, "lm_head.weight", &[VOCAB, H]);

    for (i, kind) in config.resolved_layer_types().iter().enumerate() {
        let p = format!("model.layers.{i}");
        add(
            &mut weights,
            &mut phase,
            format!("{p}.mlp.gate_proj.weight"),
            &[FFN, H],
        );
        add(
            &mut weights,
            &mut phase,
            format!("{p}.mlp.up_proj.weight"),
            &[FFN, H],
        );
        add(
            &mut weights,
            &mut phase,
            format!("{p}.mlp.down_proj.weight"),
            &[H, FFN],
        );
        weights.insert(format!("{p}.post_attention_layernorm.weight"), ones(&[H]));
        if kind == "linear_attention" {
            weights.insert(format!("{p}.input_layernorm.weight"), ones(&[H]));
            let entries: [(&str, &[i32]); 10] = [
                ("linear_attn.q_proj.weight", &[KEY_DIM, H]),
                ("linear_attn.k_proj.weight", &[KEY_DIM, H]),
                ("linear_attn.v_proj.weight", &[VALUE_DIM, H]),
                ("linear_attn.a_proj.weight", &[LINEAR_STATE_HEADS, H]),
                ("linear_attn.b_proj.weight", &[LINEAR_STATE_HEADS, H]),
                ("linear_attn.g_proj.weight", &[VALUE_DIM, H]),
                ("linear_attn.o_proj.weight", &[H, VALUE_DIM]),
                ("linear_attn.q_conv1d.weight", &[KEY_DIM, 1, KERNEL]),
                ("linear_attn.k_conv1d.weight", &[KEY_DIM, 1, KERNEL]),
                ("linear_attn.v_conv1d.weight", &[VALUE_DIM, 1, KERNEL]),
            ];
            for (name, shape) in entries {
                add(&mut weights, &mut phase, format!("{p}.{name}"), shape);
            }
            weights.insert(
                format!("{p}.linear_attn.A_log"),
                mlxcel_core::from_slice_f32(
                    &vec![-1.0; LINEAR_STATE_HEADS as usize],
                    &[LINEAR_STATE_HEADS],
                ),
            );
            weights.insert(
                format!("{p}.linear_attn.dt_bias"),
                mlxcel_core::from_slice_f32(
                    &vec![0.0; LINEAR_STATE_HEADS as usize],
                    &[LINEAR_STATE_HEADS],
                ),
            );
            weights.insert(
                format!("{p}.linear_attn.o_norm.weight"),
                ones(&[LINEAR_STATE_HEAD_DIM]),
            );
        } else {
            for (name, shape) in [
                ("self_attn.q_proj.weight", [H, H]),
                ("self_attn.k_proj.weight", [H, H]),
                ("self_attn.v_proj.weight", [H, H]),
                ("self_attn.o_proj.weight", [H, H]),
            ] {
                add(&mut weights, &mut phase, format!("{p}.{name}"), &shape);
            }
            weights.insert(format!("{p}.self_attn.q_norm.weight"), ones(&[H]));
            weights.insert(format!("{p}.self_attn.k_norm.weight"), ones(&[H]));
            weights.insert(format!("{p}.post_feedforward_layernorm.weight"), ones(&[H]));
        }
    }
    weights
}

fn tiny_model() -> OlmoHybridModel {
    let config = tiny_config();
    let weights = tiny_weights(&config);
    OlmoHybridModel::from_weights(&weights, &config).expect("tiny olmo_hybrid builds")
}

fn ids(values: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(values, &[1, values.len() as i32])
}

fn assert_allclose(actual: &MlxArray, expected: &MlxArray, tol: f64) {
    let close = mlxcel_core::allclose(actual, expected, tol, tol);
    mlxcel_core::eval(&close);
    assert!(mlxcel_core::item_bool(&close), "arrays differ beyond {tol}");
}

/// Each linear layer keeps exactly `kernel - 1` rows per conv state, with the
/// projection's own channel count.
#[test]
fn linear_layers_keep_kernel_minus_one_conv_rows_per_projection() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let mut caches = model.make_internal_caches();
    let output = model.forward(&ids(&[1, 2, 3]), &mut caches, None);
    mlxcel_core::eval(&output);

    let mut checked = 0;
    for (idx, cache) in caches.iter().enumerate() {
        let OlmoHybridCache::Linear(delta) = cache else {
            continue;
        };
        for (state, channels) in [
            (&delta.q_conv_state, KEY_DIM),
            (&delta.k_conv_state, KEY_DIM),
            (&delta.v_conv_state, VALUE_DIM),
        ] {
            let state = state.as_ref().expect("conv state materialized");
            let shape = mlxcel_core::array_shape(state);
            assert_eq!(shape[0], 1, "layer {idx} conv batch");
            assert_eq!(shape[1], KERNEL - 1, "layer {idx} conv rows");
            assert_eq!(shape[2], channels, "layer {idx} conv channels");
        }
        assert_eq!(delta.offset, 3, "layer {idx} offset");
        checked += 1;
    }
    assert_eq!(checked, 3, "expected three linear layers");
}

/// Two consecutive multi-token forwards through the model-owned state equal
/// one-shot prefill of the concatenated prompt.
#[test]
fn chunked_prefill_matches_one_shot_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let chunked = tiny_model();
    let one_shot = tiny_model();
    let tokens = [1, 3, 5, 7, 2];

    let reference = LanguageModel::forward(&one_shot, &ids(&tokens), &mut [], None);
    let mut sink = Vec::new();
    LanguageModel::forward(&chunked, &ids(&tokens[..3]), &mut sink, None);
    let second = LanguageModel::forward(&chunked, &ids(&tokens[3..]), &mut sink, None);

    let expected = mlxcel_core::slice(&reference, &[0, 3, 0], &[1, 5, VOCAB]);
    assert_allclose(&second, &expected, 1e-4);
}

/// Full layers normalize q and k over the full projection width, before the
/// head split.
#[test]
fn full_layer_qk_norms_span_the_full_projection_width() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let mut full_layers = 0;
    for layer in &model.layers {
        if let OlmoAttention::Full(attn) = &layer.attention {
            assert_eq!(
                mlxcel_core::array_shape(&attn.q_norm.weight),
                vec![HEADS * HD],
                "q_norm must cover every query head"
            );
            assert_eq!(
                mlxcel_core::array_shape(&attn.k_norm.weight),
                vec![HEADS * HD],
                "k_norm must cover every key head"
            );
            full_layers += 1;
        }
    }
    assert_eq!(full_layers, 1);
    assert_eq!(model.full_attention_idx, Some(3));
}

fn config_from(mut value: serde_json::Value) -> OlmoHybridConfig {
    let object = value.as_object_mut().expect("config object");
    object.insert("model_type".into(), json!("olmo_hybrid"));
    object.insert("hidden_size".into(), json!(H));
    object.insert("intermediate_size".into(), json!(FFN));
    object.insert("num_hidden_layers".into(), json!(1));
    object.insert("num_attention_heads".into(), json!(HEADS));
    object.insert("num_key_value_heads".into(), json!(HEADS));
    object.insert("rms_norm_eps".into(), json!(1e-6));
    object.insert("vocab_size".into(), json!(VOCAB));
    object.insert("max_position_embeddings".into(), json!(64));
    object.insert("linear_num_key_heads".into(), json!(LINEAR_STATE_HEADS));
    object.insert("linear_num_value_heads".into(), json!(LINEAR_STATE_HEADS));
    object.insert("linear_key_head_dim".into(), json!(LINEAR_STATE_HEAD_DIM));
    object.insert("linear_value_head_dim".into(), json!(LINEAR_STATE_HEAD_DIM));
    object.insert("linear_conv_kernel_dim".into(), json!(KERNEL));
    object.insert("linear_allow_neg_eigval".into(), json!(true));
    object.insert("tie_word_embeddings".into(), json!(false));
    object
        .entry("layer_types")
        .or_insert_with(|| json!(["full_attention"]));
    let layers = object["layer_types"]
        .as_array()
        .map(|types| types.len())
        .unwrap_or(1);
    object.insert("num_hidden_layers".into(), json!(layers));
    serde_json::from_value(value).expect("config parses")
}

/// The four published checkpoint shapes resolve to NoPE, and only an explicit
/// numeric theta enables RoPE.
#[test]
fn resolve_rope_theta_matches_the_four_published_configs() {
    // Olmo-Hybrid-7B and -Instruct-SFT-7B.
    let sft = config_from(json!({"rope_parameters": {"rope_theta": null}}));
    assert_eq!(sft.resolve_rope_theta(), None);

    // Olmo-Hybrid-Instruct-DPO-7B.
    let dpo = config_from(json!({
        "rope_parameters": {"rope_theta": null, "rope_type": "default"}
    }));
    assert_eq!(dpo.resolve_rope_theta(), None);

    // Olmo-Hybrid-Think-SFT-7B: transformers builds no rotary embedding.
    let think = config_from(json!({"rope_parameters": null}));
    assert_eq!(think.resolve_rope_theta(), None);

    // A config with an explicit numeric theta runs RoPE.
    let numeric = config_from(json!({"rope_parameters": {"rope_theta": 500000.0}}));
    assert_eq!(numeric.resolve_rope_theta(), Some(500000.0));

    // Top-level theta with no nested block is RoPE too.
    let flat = config_from(json!({"rope_theta": 10000.0}));
    assert_eq!(flat.resolve_rope_theta(), Some(10000.0));

    // A nested object without a theta falls back to the transformers default.
    let defaulted = config_from(json!({"rope_parameters": {}}));
    assert_eq!(defaulted.resolve_rope_theta(), Some(10000.0));
}

/// The real SFT `config.json` shape parses, infers `head_dim`, applies the
/// 1e-5 `layer_norm_epsilon` default, and derives the 3+1 layer schedule.
#[test]
fn real_sft_config_shape_parses() {
    let config: OlmoHybridConfig = serde_json::from_value(json!({
        "model_type": "olmo_hybrid",
        "architectures": ["OlmoHybridForCausalLM"],
        "hidden_size": 3840,
        "intermediate_size": 11008,
        "num_hidden_layers": 32,
        "num_attention_heads": 30,
        "num_key_value_heads": 30,
        "rms_norm_eps": 1e-6,
        "vocab_size": 100352,
        "max_position_embeddings": 32768,
        "linear_num_key_heads": 30,
        "linear_num_value_heads": 30,
        "linear_key_head_dim": 96,
        "linear_value_head_dim": 192,
        "linear_conv_kernel_dim": 4,
        "linear_allow_neg_eigval": true,
        "tie_word_embeddings": false,
        "attention_bias": false,
        "eos_token_id": 100257,
        "rope_parameters": {"rope_theta": null}
    }))
    .expect("real SFT config parses");

    assert_eq!(config.head_dim(), 128);
    assert_eq!(config.num_kv_heads(), 30);
    assert!((config.layer_norm_epsilon - 1e-5).abs() < 1e-9);
    assert_eq!(config.eos_token_ids(), vec![100257]);
    assert_eq!(config.resolve_rope_theta(), None);

    let types = config.resolved_layer_types();
    assert_eq!(types.len(), 32);
    for (i, kind) in types.iter().enumerate() {
        assert_eq!(
            kind == "full_attention",
            (i + 1) % 4 == 0,
            "layer {i} schedule"
        );
    }
    config.validate_layer_types().expect("schedule validates");
}

/// An unknown `layer_types` entry is a load error, not a silent full layer.
#[test]
fn unknown_layer_type_is_rejected() {
    let config = config_from(json!({"layer_types": ["linear_attention", "banana"]}));
    let err = OlmoHybridModel::from_weights(&WeightMap::new(), &config)
        .err()
        .expect("unknown layer type must fail the build");
    assert!(err.contains("unknown layer type"), "{err}");
}

/// Prefill then decode produces finite logits of the expected shapes.
#[test]
fn prefill_and_decode_produce_finite_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();

    let prefill = LanguageModel::forward(&model, &ids(&[1, 2, 3, 4]), &mut [], None);
    assert_eq!(mlxcel_core::array_shape(&prefill), vec![1, 4, VOCAB]);
    let decode = LanguageModel::forward(&model, &ids(&[5]), &mut [], None);
    assert_eq!(mlxcel_core::array_shape(&decode), vec![1, 1, VOCAB]);

    for value in array_to_vec_f32(&prefill)
        .into_iter()
        .chain(array_to_vec_f32(&decode))
    {
        assert!(value.is_finite(), "non-finite logit {value}");
    }
}

/// `last_row_logits` projects only the sampled row and keeps the state
/// advanced, matching the full forward's last row.
#[test]
fn last_row_logits_match_the_full_forward_last_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let full = tiny_model();
    let row = tiny_model();
    let tokens = [1, 4, 2, 7];

    let reference = LanguageModel::forward(&full, &ids(&tokens), &mut [], None);
    let expected = mlxcel_core::slice(&reference, &[0, 3, 0], &[1, 4, VOCAB]);
    let got = LanguageModel::last_row_logits(&row, &ids(&tokens), None, None, &mut [], None, 3)
        .expect("last row logits available");
    assert_eq!(mlxcel_core::array_shape(&got), vec![1, 1, VOCAB]);
    assert_allclose(&got, &expected, 1e-4);
}
