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

//! Tests for Ling-3.0 (`bailing_moe_v3`): the config and its refusals, the
//! layer-kind predicate, the three checkpoint layouts, a KDA forward against a
//! float64 hand computation, the per-head MLA gate, the quantized `kv_b_proj`
//! split, and prefill/decode/batch consistency of the whole stack.

use super::{
    BailingMoeV3Model, GatedMlaAttention, KdaAttention, ModelArgs, sanitize_weights,
    validate_weights,
};
use crate::models::kimi_linear::KimiDeltaCache;
use crate::models::mla_rope::MlaRope;
use mlxcel_core::cache::{LayerState, LayerStateForward};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::KVCache;
use mlxcel_core::utils::array_to_vec_f32;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::{Value, json};

// Fixtures.

/// `rapid-mlx/Ling-3.0-tiny-MLX-4bit`'s `config.json` (revision `9ff45b05`),
/// trimmed to the fields upstream reads plus every refused flag.
fn real_config_json() -> Value {
    // Parsed from text: as a `json!` literal this object exceeds the macro
    // recursion limit.
    serde_json::from_str(
        r#"{
        "architectures": ["BailingMoeV3ForCausalLM"],
        "model_type": "bailing_hybrid",
        "eos_token_id": 156895,
        "expert_swiglu_limit_list": null,
        "first_k_dense_replace": 1,
        "gated_attention_proj_granularity_type": "head_wise",
        "head_dim": 128,
        "hidden_size": 1536,
        "intermediate_size": 4608,
        "kda_lower_bound": -5,
        "kda_safe_gate": true,
        "kv_lora_rank": 512,
        "layer_group_size": 4,
        "max_position_embeddings": 131072,
        "moe_intermediate_size": 512,
        "moe_router_enable_expert_bias": true,
        "moe_shared_expert_intermediate_size": 512,
        "n_group": 8,
        "no_kda_lora": true,
        "norm_topk_prob": true,
        "num_attention_heads": 16,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 24,
        "num_key_value_heads": 16,
        "num_nextn_predict_layers": 0,
        "num_shared_experts": 1,
        "q_lora_rank": 256,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
        "rms_norm_eps": 1e-06,
        "rope_interleave": true,
        "rope_scaling": null,
        "rope_theta": 6000000,
        "routed_scaling_factor": 2.5,
        "scale_router_input": false,
        "score_function": "sigmoid",
        "share_expert_swiglu_limit_list": null,
        "short_conv_kernel_size": 4,
        "tie_word_embeddings": false,
        "topk_group": 4,
        "up_proj_norm": false,
        "use_kda_lora": false,
        "use_mla_nope": false,
        "use_nGPT": false,
        "v_head_dim": 128,
        "value_norm": false,
        "vocab_size": 157184
    }"#,
    )
    .unwrap()
}

fn config_from(value: Value) -> ModelArgs {
    serde_json::from_value(value).expect("config parses")
}

fn with(mut base: Value, key: &str, value: Value) -> Value {
    base[key] = value;
    base
}

/// A three-layer stack: layer 0 KDA + dense MLP, layer 1 MLA (`(1 + 1) % 2 ==
/// 0`) + MoE, layer 2 MLA as the trailing partial group + MoE.
fn tiny_config_json() -> Value {
    json!({
        "model_type": "bailing_hybrid",
        "vocab_size": 32,
        "hidden_size": 8,
        "intermediate_size": 16,
        "moe_intermediate_size": 8,
        "moe_shared_expert_intermediate_size": 8,
        "num_hidden_layers": 3,
        "num_attention_heads": 2,
        "head_dim": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_shared_experts": 1,
        "first_k_dense_replace": 1,
        "n_group": 2,
        "topk_group": 1,
        "routed_scaling_factor": 2.5,
        "layer_group_size": 2,
        "q_lora_rank": 4,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 2,
        "qk_rope_head_dim": 2,
        "v_head_dim": 3,
        "short_conv_kernel_size": 3,
        "rope_theta": 10000.0,
    })
}

/// Deterministic values in `[-scale, scale)`.
fn det(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9).wrapping_add(0x7F4A_7C15);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0 * scale
        })
        .collect()
}

fn arr(data: &[f32], shape: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_f32(data, shape)
}

fn filled(shape: &[i32], seed: u32) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    arr(&det(n as usize, seed, 0.5), shape)
}

fn ones(shape: &[i32]) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    arr(&vec![1.0; n as usize], shape)
}

fn insert_kda(w: &mut WeightMap, a: &str, args: &ModelArgs, seed: u32) {
    let hidden = args.hidden_size as i32;
    let heads = args.num_attention_heads as i32;
    let width = args.kda_projection_dim() as i32;
    let kernel = args.short_conv_kernel_size as i32;
    for (i, name) in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"]
        .iter()
        .enumerate()
    {
        w.insert(
            format!("{a}.{name}.weight"),
            filled(&[width, hidden], seed + i as u32),
        );
    }
    w.insert(
        format!("{a}.b_proj.weight"),
        filled(&[heads, hidden], seed + 7),
    );
    w.insert(
        format!("{a}.o_proj.weight"),
        filled(&[hidden, width], seed + 8),
    );
    for (i, name) in ["q_conv1d", "k_conv1d", "v_conv1d"].iter().enumerate() {
        w.insert(
            format!("{a}.{name}.weight"),
            filled(&[width, kernel, 1], seed + 10 + i as u32),
        );
    }
    w.insert(format!("{a}.A_log"), filled(&[heads], seed + 20));
    w.insert(format!("{a}.dt_bias"), filled(&[width], seed + 21));
    w.insert(
        format!("{a}.o_norm.weight"),
        filled(&[args.head_dim() as i32], seed + 22),
    );
}

fn insert_mla(w: &mut WeightMap, a: &str, args: &ModelArgs, seed: u32) {
    let hidden = args.hidden_size as i32;
    let heads = args.num_attention_heads as i32;
    let nope = args.qk_nope_head_dim as i32;
    let rope = args.qk_rope_head_dim as i32;
    let v = args.v_head_dim as i32;
    let kv_lora = args.kv_lora_rank as i32;
    match args.q_lora_rank {
        Some(rank) => {
            let rank = rank as i32;
            w.insert(
                format!("{a}.q_a_proj.weight"),
                filled(&[rank, hidden], seed),
            );
            w.insert(format!("{a}.q_a_layernorm.weight"), ones(&[rank]));
            w.insert(
                format!("{a}.q_b_proj.weight"),
                filled(&[heads * (nope + rope), rank], seed + 1),
            );
        }
        None => {
            w.insert(
                format!("{a}.q_proj.weight"),
                filled(&[heads * (nope + rope), hidden], seed),
            );
        }
    }
    w.insert(
        format!("{a}.kv_a_proj_with_mqa.weight"),
        filled(&[kv_lora + rope, hidden], seed + 2),
    );
    w.insert(format!("{a}.kv_a_layernorm.weight"), ones(&[kv_lora]));
    w.insert(
        format!("{a}.kv_b_proj.weight"),
        filled(&[heads * (nope + v), kv_lora], seed + 3),
    );
    w.insert(
        format!("{a}.g_proj.weight"),
        filled(&[heads, hidden], seed + 4),
    );
    w.insert(
        format!("{a}.dense.weight"),
        filled(&[hidden, heads * v], seed + 5),
    );
}

/// The HF/mlx-lm key names for `args` (per-layer conv weights already in the
/// MLX `[C, K, 1]` layout), with a pre-stacked `mlp.experts.{proj}` as
/// `rapid-mlx` ships it.
fn tiny_weights(args: &ModelArgs) -> WeightMap {
    let mut w = WeightMap::new();
    let hidden = args.hidden_size as i32;
    let vocab = args.vocab_size as i32;
    let experts = args.num_experts as i32;
    w.insert(
        "model.word_embeddings.weight".into(),
        filled(&[vocab, hidden], 1),
    );
    w.insert("model.norm.weight".into(), ones(&[hidden]));
    w.insert("lm_head.weight".into(), filled(&[vocab, hidden], 2));
    for layer in 0..args.num_hidden_layers {
        let p = format!("model.layers.{layer}");
        let seed = 100 * (layer as u32 + 1);
        if args.is_kda_layer(layer) {
            insert_kda(&mut w, &format!("{p}.attention"), args, seed);
        } else {
            insert_mla(&mut w, &format!("{p}.attention"), args, seed);
        }
        w.insert(format!("{p}.input_layernorm.weight"), ones(&[hidden]));
        w.insert(
            format!("{p}.post_attention_layernorm.weight"),
            ones(&[hidden]),
        );
        let m = format!("{p}.mlp");
        if args.is_moe_layer(layer) {
            let inter = args.moe_intermediate_size as i32;
            w.insert(
                format!("{m}.gate.weight"),
                filled(&[experts, hidden], seed + 50),
            );
            w.insert(
                format!("{m}.gate.expert_bias"),
                filled(&[experts], seed + 51),
            );
            w.insert(
                format!("{m}.experts.gate_proj.weight"),
                filled(&[experts, inter, hidden], seed + 52),
            );
            w.insert(
                format!("{m}.experts.up_proj.weight"),
                filled(&[experts, inter, hidden], seed + 53),
            );
            w.insert(
                format!("{m}.experts.down_proj.weight"),
                filled(&[experts, hidden, inter], seed + 54),
            );
            let shared = args.shared_expert_intermediate_size() as i32;
            let s = format!("{m}.shared_experts");
            w.insert(
                format!("{s}.gate_proj.weight"),
                filled(&[shared, hidden], seed + 55),
            );
            w.insert(
                format!("{s}.up_proj.weight"),
                filled(&[shared, hidden], seed + 56),
            );
            w.insert(
                format!("{s}.down_proj.weight"),
                filled(&[hidden, shared], seed + 57),
            );
        } else {
            let inter = args.intermediate_size as i32;
            w.insert(
                format!("{m}.gate_proj.weight"),
                filled(&[inter, hidden], seed + 50),
            );
            w.insert(
                format!("{m}.up_proj.weight"),
                filled(&[inter, hidden], seed + 51),
            );
            w.insert(
                format!("{m}.down_proj.weight"),
                filled(&[hidden, inter], seed + 52),
            );
        }
    }
    w
}

fn tiny_model() -> (BailingMoeV3Model, ModelArgs) {
    let args = config_from(tiny_config_json());
    args.validate().unwrap();
    let mut weights = tiny_weights(&args);
    let model = BailingMoeV3Model::from_weights(&mut weights, &args).unwrap();
    (model, args)
}

fn values(x: &MlxArray) -> Vec<f32> {
    let n: i32 = mlxcel_core::array_shape(x).iter().product();
    array_to_vec_f32(&mlxcel_core::reshape(
        &mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32),
        &[n],
    ))
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - e).abs() <= tol * (1.0 + e.abs()),
            "{what}[{i}]: {a} vs {e}"
        );
    }
}

// 1. Config parsing, layer kinds and validation.

#[test]
fn real_config_parses_and_validates() {
    let args = config_from(real_config_json());
    args.validate().unwrap();
    assert_eq!(args.head_dim(), 128);
    assert_eq!(args.kda_projection_dim(), 2048);
    assert_eq!(args.q_head_dim(), 192);
    assert_eq!(args.kda_lower_bound, -5.0);
    assert_eq!(args.shared_expert_intermediate_size(), 512);
    assert_eq!(args.eos_token_ids(), vec![156895]);
    assert_eq!((args.group_size(), args.bits()), (64, 4));
    // `rope_scaling: null`: the plain `qk_head_dim ** -0.5`.
    assert_eq!(args.attention_scale(), 192f32.powf(-0.5));
    // MLA every fourth layer, KDA elsewhere; layer 0 dense, the rest MoE.
    let mla: Vec<usize> = (0..24).filter(|&i| !args.is_kda_layer(i)).collect();
    assert_eq!(mla, vec![3, 7, 11, 15, 19, 23]);
    assert!(!args.is_moe_layer(0));
    assert!((1..24).all(|i| args.is_moe_layer(i)));
}

#[test]
fn config_defaults_match_upstream() {
    let mut value = real_config_json();
    let object = value.as_object_mut().unwrap();
    for key in [
        "kda_lower_bound",
        "kda_safe_gate",
        "no_kda_lora",
        "short_conv_kernel_size",
        "rope_interleave",
        "first_k_dense_replace",
        "num_shared_experts",
        "rope_theta",
        "rms_norm_eps",
        "max_position_embeddings",
        "head_dim",
        "moe_shared_expert_intermediate_size",
        "q_lora_rank",
    ] {
        object.remove(key);
    }
    let args = config_from(value);
    args.validate().unwrap();
    assert_eq!(args.kda_lower_bound, -5.0);
    assert!(args.kda_safe_gate && args.no_kda_lora && args.rope_interleave);
    assert_eq!(args.short_conv_kernel_size, 4);
    assert_eq!(args.first_k_dense_replace, 1);
    assert_eq!(args.num_shared_experts, 1);
    assert_eq!(args.rope_theta, 6_000_000.0);
    assert_eq!(args.max_position_embeddings, 131_072);
    // mlx-lm's `ModelArgs` defaults, not `hidden_size / num_attention_heads`
    // (96 here) or `moe_intermediate_size`.
    assert_eq!(args.head_dim(), 128);
    assert_eq!(args.shared_expert_intermediate_size(), 512);
    assert_eq!(args.q_lora_rank, Some(256));

    // An explicit `null` still selects the direct `q_proj`.
    let args = config_from(with(real_config_json(), "q_lora_rank", Value::Null));
    args.validate().unwrap();
    assert_eq!(args.q_lora_rank, None);
}

#[test]
fn a_trailing_partial_group_is_all_mla() {
    // 6 layers in groups of 4: layer 3 by the modulus, 4 and 5 as the tail.
    let args = config_from(with(real_config_json(), "num_hidden_layers", json!(6)));
    let kinds: Vec<bool> = (0..6).map(|i| args.is_kda_layer(i)).collect();
    assert_eq!(kinds, vec![true, true, true, false, false, false]);

    // Fewer layers than one group: every layer is the tail.
    let args = config_from(with(real_config_json(), "num_hidden_layers", json!(3)));
    assert!((0..3).all(|i| !args.is_kda_layer(i)));

    // A group size of 1 makes every layer MLA.
    let args = config_from(with(real_config_json(), "layer_group_size", json!(1)));
    args.validate().unwrap();
    assert!((0..24).all(|i| !args.is_kda_layer(i)));
}

#[test]
fn first_k_dense_replace_bounds() {
    let args = config_from(with(real_config_json(), "first_k_dense_replace", json!(0)));
    args.validate().unwrap();
    assert!((0..24).all(|i| args.is_moe_layer(i)));

    let args = config_from(with(real_config_json(), "first_k_dense_replace", json!(24)));
    args.validate().unwrap();
    assert!((0..24).all(|i| !args.is_moe_layer(i)));

    let args = config_from(with(real_config_json(), "first_k_dense_replace", json!(25)));
    assert!(
        args.validate()
            .unwrap_err()
            .contains("first_k_dense_replace")
    );
}

#[test]
fn shared_expert_width_multiplies_by_the_shared_count() {
    let args = config_from(with(real_config_json(), "num_shared_experts", json!(2)));
    assert_eq!(args.shared_expert_intermediate_size(), 1024);
    let args = config_from(with(real_config_json(), "num_shared_experts", json!(0)));
    args.validate().unwrap();
    assert_eq!(args.shared_expert_intermediate_size(), 0);
}

#[test]
fn every_unsupported_variant_is_refused_by_name() {
    let cases: Vec<(&str, Value, &str)> = vec![
        ("use_kda_lora", json!(true), "use_kda_lora"),
        ("no_kda_lora", json!(false), "no_kda_lora"),
        ("kda_safe_gate", json!(false), "kda_safe_gate"),
        ("rope_interleave", json!(false), "rope_interleave"),
        ("scale_router_input", json!(true), "scale_router_input"),
        ("up_proj_norm", json!(true), "up_proj_norm"),
        ("value_norm", json!(true), "value_norm"),
        ("use_nGPT", json!(true), "use_nGPT"),
        ("use_mla_nope", json!(true), "use_mla_nope"),
        ("norm_topk_prob", json!(false), "norm_topk_prob"),
        ("score_function", json!("softmax"), "score_function"),
        (
            "gated_attention_proj_granularity_type",
            json!("element_wise"),
            "element_wise",
        ),
        (
            "expert_swiglu_limit_list",
            json!([0, 0, 10]),
            "expert_swiglu_limit_list",
        ),
        (
            "share_expert_swiglu_limit_list",
            json!([10]),
            "share_expert_swiglu_limit_list",
        ),
    ];
    for (key, value, needle) in cases {
        let args = config_from(with(real_config_json(), key, value.clone()));
        let error = args
            .validate()
            .expect_err(&format!("{key} = {value} must be refused"));
        assert!(error.contains(needle), "{key}: {error}");
        assert!(error.contains("does not implement"), "{key}: {error}");
    }
}

#[test]
fn an_all_zero_swiglu_limit_list_clips_nothing_and_is_accepted() {
    // A zero limit means "no clipping" per layer, so an all-zero list is the
    // same computation as `null`.
    let value = with(
        real_config_json(),
        "expert_swiglu_limit_list",
        json!([0, 0.0, 0]),
    );
    let value = with(value, "share_expert_swiglu_limit_list", json!([]));
    config_from(value).validate().unwrap();
}

#[test]
fn validation_rejects_out_of_range_scalars() {
    for (key, value, needle) in [
        ("layer_group_size", json!(0), "layer_group_size"),
        ("short_conv_kernel_size", json!(0), "short_conv_kernel_size"),
        (
            "short_conv_kernel_size",
            json!(65),
            "short_conv_kernel_size",
        ),
        ("kda_lower_bound", json!(0.5), "kda_lower_bound"),
        ("num_attention_heads", json!(0), "num_attention_heads"),
        ("qk_rope_head_dim", json!(63), "qk_rope_head_dim"),
        ("head_dim", json!(0), "head_dim"),
        (
            "moe_shared_expert_intermediate_size",
            json!(0),
            "moe_shared_expert_intermediate_size",
        ),
        ("n_group", json!(3), "n_group"),
        ("topk_group", json!(9), "topk_group"),
        ("num_experts_per_tok", json!(0), "num_experts_per_tok"),
    ] {
        let args = config_from(with(real_config_json(), key, value.clone()));
        let error = args
            .validate()
            .expect_err(&format!("{key} = {value} must be refused"));
        assert!(error.contains(needle), "{key}: {error}");
    }
    // JSON has no NaN or infinity, so the non-finite scalars are set directly.
    let mut args = config_from(real_config_json());
    args.routed_scaling_factor = f32::NAN;
    assert!(
        args.validate()
            .unwrap_err()
            .contains("routed_scaling_factor")
    );
    let mut args = config_from(real_config_json());
    args.kda_lower_bound = f32::NEG_INFINITY;
    assert!(args.validate().unwrap_err().contains("kda_lower_bound"));
}

#[test]
fn top_k_must_fit_in_the_kept_groups() {
    // 8 groups of 16, 4 kept: 64 experts survive the group mask, so a top-65
    // would have to select a dropped (-inf) expert.
    let args = config_from(with(real_config_json(), "num_experts_per_tok", json!(64)));
    args.validate().unwrap();
    let args = config_from(with(real_config_json(), "num_experts_per_tok", json!(65)));
    assert!(args.validate().unwrap_err().contains("groups keep"));
}

// 2. Sanitize.

#[test]
fn sanitize_normalizes_the_rapid_mlx_and_hf_layouts() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = config_from(tiny_config_json());
    let width = args.kda_projection_dim() as i32;
    let kernel = args.short_conv_kernel_size as i32;

    let mut w = tiny_weights(&args);
    // rapid-mlx spells the conv `.conv.weight` (MLX layout).
    let conv = w
        .remove("model.layers.0.attention.q_conv1d.weight")
        .unwrap();
    w.insert("model.layers.0.attention.q_conv1d.conv.weight".into(), conv);
    // HF: a raw `[C, 1, K]` conv and the transformers 5 KDA `dense`.
    let raw: Vec<f32> = (0..width * kernel).map(|i| i as f32).collect();
    w.insert(
        "model.layers.0.attention.k_conv1d.weight".into(),
        arr(&raw, &[width, 1, kernel]),
    );
    let o_proj = w.remove("model.layers.0.attention.o_proj.weight").unwrap();
    w.insert("model.layers.0.attention.dense.weight".into(), o_proj);
    // An MTP trailer layer and a top-level `mtp.*` head.
    w.insert("model.layers.3.attention.dense.weight".into(), ones(&[2]));
    w.insert("mtp.eh_proj.weight".into(), ones(&[2]));

    let s = sanitize_weights(w, &args).unwrap();
    let a = "model.layers.0.attention";
    assert!(!s.contains_key(&format!("{a}.q_conv1d.conv.weight")));
    for name in ["q_conv1d", "k_conv1d", "v_conv1d"] {
        let shape = mlxcel_core::array_shape(&s[&format!("{a}.{name}.weight")]);
        assert_eq!(shape, vec![width, kernel, 1], "{name}");
    }
    // `[C, 1, K] -> [C, K, 1]` keeps each channel's taps in order.
    let k_conv = values(&s[&format!("{a}.k_conv1d.weight")]);
    assert_eq!(k_conv, raw);
    assert!(s.contains_key(&format!("{a}.o_proj.weight")));
    assert!(!s.contains_key(&format!("{a}.dense.weight")));
    // MLA keeps `dense` as its output projection and gets the split pair.
    let m = "model.layers.1.attention";
    assert!(s.contains_key(&format!("{m}.dense.weight")));
    assert!(!s.contains_key(&format!("{m}.kv_b_proj.weight")));
    assert_eq!(
        mlxcel_core::array_shape(&s[&format!("{m}.embed_q.weight")]),
        vec![2, 4, 2]
    );
    assert_eq!(
        mlxcel_core::array_shape(&s[&format!("{m}.unembed_out.weight")]),
        vec![2, 3, 4]
    );
    // Pre-stacked experts move to `switch_mlp`; the router is float32.
    let p = "model.layers.1.mlp";
    assert!(s.contains_key(&format!("{p}.switch_mlp.gate_proj.weight")));
    assert!(!s.contains_key(&format!("{p}.experts.gate_proj.weight")));
    assert_eq!(
        mlxcel_core::array_dtype(&s[&format!("{p}.gate.weight")]),
        mlxcel_core::dtype::FLOAT32
    );
    assert!(!s.contains_key("model.layers.3.attention.dense.weight"));
    assert!(!s.contains_key("mtp.eh_proj.weight"));
    validate_weights(&s, &args).unwrap();

    // Idempotent: a second pass changes nothing.
    let keys: Vec<String> = {
        let mut k: Vec<String> = s.keys().cloned().collect();
        k.sort();
        k
    };
    let again = sanitize_weights(s, &args).unwrap();
    let mut again_keys: Vec<String> = again.keys().cloned().collect();
    again_keys.sort();
    assert_eq!(keys, again_keys);
    assert_eq!(values(&again[&format!("{a}.k_conv1d.weight")]), raw);
}

#[test]
fn sanitize_casts_a_bf16_router_to_float32_and_leaves_a_quantized_one() {
    let args = config_from(tiny_config_json());
    let mut w = tiny_weights(&args);
    // Layer 1 carries a bf16 router; layer 2's bf16 plane stands in for a
    // quantized router (it has `.scales`), which must not be cast.
    for layer in [1, 2] {
        let key = format!("model.layers.{layer}.mlp.gate.weight");
        let bf16 = mlxcel_core::astype(&w[&key], mlxcel_core::dtype::BFLOAT16);
        w.insert(key, bf16);
    }
    w.insert(
        "model.layers.2.mlp.gate.scales".into(),
        ones(&[args.num_experts as i32, 1]),
    );
    let s = sanitize_weights(w, &args).unwrap();
    assert_eq!(
        mlxcel_core::array_dtype(&s["model.layers.1.mlp.gate.weight"]),
        mlxcel_core::dtype::FLOAT32
    );
    assert_eq!(
        mlxcel_core::array_dtype(&s["model.layers.2.mlp.gate.weight"]),
        mlxcel_core::dtype::BFLOAT16,
        "a quantized router is left as shipped"
    );
}

#[test]
fn tied_embeddings_drop_the_head() {
    let args = config_from(with(tiny_config_json(), "tie_word_embeddings", json!(true)));
    let s = sanitize_weights(tiny_weights(&args), &args).unwrap();
    assert!(!s.contains_key("lm_head.weight"));
    validate_weights(&s, &args).unwrap();
}

/// A `kv_lora_rank = 64` MLA-only config, one group of 64 per row.
fn quantized_mla_config() -> ModelArgs {
    let value = with(tiny_config_json(), "layer_group_size", json!(1));
    let value = with(value, "kv_lora_rank", json!(64));
    config_from(value)
}

#[test]
fn a_quantized_kv_b_proj_is_dequantized_then_split() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // The rapid-mlx checkpoint ships `kv_b_proj` affine-quantized. mlx-lm
    // refuses it; the Kimi Linear sanitizer's dequantize-then-split is used.
    let args = quantized_mla_config();
    let heads = 2;
    let (nope, v, kv_lora) = (2, 3, 64);
    let dense = filled(&[heads * (nope + v), kv_lora], 7);
    let qw = mlxcel_core::quantize_weights_w(&dense, 64, 8);
    let qs = mlxcel_core::quantize_weights_scales(&dense, 64, 8);
    let qb = mlxcel_core::quantize_weights_biases(&dense, 64, 8);
    let deq = unsafe { mlxcel_core::dequantize(&qw, &qs, &*qb as *const _, 64, 8, "affine") };

    let a = "model.layers.0.attention";
    let mut w = WeightMap::new();
    w.insert(format!("{a}.kv_b_proj.weight"), qw);
    w.insert(format!("{a}.kv_b_proj.scales"), qs);
    w.insert(format!("{a}.kv_b_proj.biases"), qb);
    let s = sanitize_weights(w, &args).unwrap();
    assert!(!s.contains_key(&format!("{a}.kv_b_proj.scales")));

    // embed_q[h, c, n] = W[h * (nope + v) + n, c]; unembed_out[h, j, c] =
    // W[h * (nope + v) + nope + j, c], with W the dequantized plane.
    let full = values(&deq);
    let embed_q = values(&s[&format!("{a}.embed_q.weight")]);
    let unembed = values(&s[&format!("{a}.unembed_out.weight")]);
    let row = |r: i32, c: i32| full[(r * kv_lora + c) as usize];
    for h in 0..heads {
        for c in 0..kv_lora {
            for n in 0..nope {
                let got = embed_q[((h * kv_lora + c) * nope + n) as usize];
                assert_eq!(got, row(h * (nope + v) + n, c));
            }
            for j in 0..v {
                let got = unembed[((h * v + j) * kv_lora + c) as usize];
                assert_eq!(got, row(h * (nope + v) + nope + j, c));
            }
        }
    }
    // And the dequantized split is within 8-bit error of the dense one.
    assert_close(&full, &values(&dense), 0.01, "dequantized kv_b_proj");
}

#[test]
fn a_kv_b_proj_with_scales_but_no_biases_is_refused() {
    let args = quantized_mla_config();
    let a = "model.layers.0.attention";
    let mut w = WeightMap::new();
    w.insert(
        format!("{a}.kv_b_proj.weight"),
        mlxcel_core::zeros(&[10, 16], mlxcel_core::dtype::UINT32),
    );
    w.insert(format!("{a}.kv_b_proj.scales"), ones(&[10, 1]));
    let error = sanitize_weights(w, &args).err().expect("refused");
    assert!(error.contains("no biases"), "{error}");
}

#[test]
fn validate_weights_names_a_mis_shaped_tensor() {
    let args = config_from(tiny_config_json());
    let good = sanitize_weights(tiny_weights(&args), &args).unwrap();
    validate_weights(&good, &args).unwrap();
    for (key, shape) in [
        ("model.layers.0.attention.f_proj.weight", vec![7, 8]),
        ("model.layers.0.attention.b_proj.weight", vec![3, 8]),
        ("model.layers.0.attention.q_conv1d.weight", vec![8, 2, 1]),
        ("model.layers.0.attention.dt_bias", vec![7]),
        ("model.layers.1.attention.g_proj.weight", vec![3, 8]),
        ("model.layers.1.attention.embed_q.weight", vec![2, 2, 4]),
        ("model.layers.1.mlp.gate.expert_bias", vec![5]),
    ] {
        let mut w = sanitize_weights(tiny_weights(&args), &args).unwrap();
        w.insert(key.into(), filled(&shape, 3));
        let error = validate_weights(&w, &args).expect_err(key);
        assert!(
            error.contains(key.rsplit_once('.').unwrap().0),
            "{key}: {error}"
        );
    }
}

#[test]
fn validate_weights_checks_the_routed_expert_stack() {
    // The router can pick any index below `num_experts` (4), and the per-expert
    // stacker in `SwitchGLU` does not know that count, so a short or mis-sized
    // routed stack has to be refused here, by name, in either layout.
    let args = config_from(tiny_config_json());
    let (experts, hidden, inter) = (4, 8, 8);
    let m = "model.layers.1.mlp";
    let sanitized = || sanitize_weights(tiny_weights(&args), &args).unwrap();

    // Pre-stacked: one plane short (3 of 4), every projection.
    for (proj, shape) in [
        ("gate_proj", [experts - 1, inter, hidden]),
        ("up_proj", [experts - 1, inter, hidden]),
        ("down_proj", [experts - 1, hidden, inter]),
    ] {
        let key = format!("{m}.switch_mlp.{proj}.weight");
        let mut w = sanitized();
        w.insert(key.clone(), filled(&shape, 9));
        let error = validate_weights(&w, &args).expect_err(&key);
        assert!(
            error.contains(&key) && error.contains("num_experts (4) exceeds the 3 expert planes"),
            "{key}: {error}"
        );
    }
    // Pre-stacked: wrong per-expert width (rows, then the input axis), and a
    // 2-D plane with no expert axis.
    for shape in [
        vec![experts, inter - 1, hidden],
        vec![experts, inter, hidden + 1],
        vec![inter, hidden],
    ] {
        let key = format!("{m}.switch_mlp.gate_proj.weight");
        let mut w = sanitized();
        w.insert(key.clone(), filled(&shape, 9));
        let error = validate_weights(&w, &args).expect_err(&format!("{shape:?}"));
        assert!(error.contains(&key), "{shape:?}: {error}");
    }
    // More planes than the config claims are unreachable and accepted.
    let mut w = sanitized();
    w.insert(
        format!("{m}.switch_mlp.gate_proj.weight"),
        filled(&[experts + 1, inter, hidden], 9),
    );
    validate_weights(&w, &args).unwrap();

    // HF per-expert layout (`experts.{e}.{proj}`), complete: accepted.
    let per_expert = || {
        let mut w = sanitized();
        for (proj, out, inp) in [
            ("gate_proj", inter, hidden),
            ("up_proj", inter, hidden),
            ("down_proj", hidden, inter),
        ] {
            w.remove(&format!("{m}.switch_mlp.{proj}.weight"));
            for e in 0..experts {
                w.insert(
                    format!("{m}.experts.{e}.{proj}.weight"),
                    filled(&[out, inp], 60 + e as u32),
                );
            }
        }
        w
    };
    validate_weights(&per_expert(), &args).unwrap();
    // Missing the last expert, or one in the middle (the stacker would stop at
    // the gap and register a short stack): refused, naming the missing tensor.
    for e in [experts - 1, 1] {
        let key = format!("{m}.experts.{e}.up_proj.weight");
        let mut w = per_expert();
        w.remove(&key);
        let error = validate_weights(&w, &args).expect_err(&key);
        assert!(error.contains(&key), "{key}: {error}");
    }
    // One per-expert plane of the wrong width.
    let key = format!("{m}.experts.2.down_proj.weight");
    let mut w = per_expert();
    w.insert(key.clone(), filled(&[hidden, inter + 1], 9));
    let error = validate_weights(&w, &args).expect_err(&key);
    assert!(error.contains(&key), "{key}: {error}");
}

// 3. KDA against a float64 hand computation.

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `w` is row-major `[rows, cols]`.
fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    (0..rows)
        .map(|r| (0..cols).map(|c| f64::from(w[r * cols + c]) * x[c]).sum())
        .collect()
}

#[test]
fn kda_forward_matches_a_hand_computed_lower_bounded_delta_rule() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Two heads of width 4, a kernel-3 conv, three tokens, then one more
    // decoded through the carried state.
    let value = with(tiny_config_json(), "hidden_size", json!(6));
    let args = config_from(value);
    let (hidden, heads, d, k) = (6usize, 2usize, 4usize, 3usize);
    let width = heads * d;
    let lb = f64::from(args.kda_lower_bound);

    let a = "model.layers.0.attention";
    let mut w = WeightMap::new();
    insert_kda(&mut w, a, &args, 900);
    let get = |name: &str| values(&w[&format!("{a}.{name}")]);
    let (wq, wk, wv) = (
        get("q_proj.weight"),
        get("k_proj.weight"),
        get("v_proj.weight"),
    );
    let (wf, wg, wb, wo) = (
        get("f_proj.weight"),
        get("g_proj.weight"),
        get("b_proj.weight"),
        get("o_proj.weight"),
    );
    let convs = [
        get("q_conv1d.weight"),
        get("k_conv1d.weight"),
        get("v_conv1d.weight"),
    ];
    let (a_log, dt_bias, o_norm) = (get("A_log"), get("dt_bias"), get("o_norm.weight"));
    let kda = KdaAttention::from_weights(&w, &args, a).unwrap();

    let steps = 4;
    let xs: Vec<f32> = det(steps * hidden, 77, 1.0);

    // Reference.
    let silu = |z: f64| z * sigmoid(z);
    let mut history: [Vec<Vec<f64>>; 3] = Default::default();
    let mut state = vec![vec![vec![0f64; d]; d]; heads]; // [h][dv][dk]
    let mut expected = Vec::new();
    for t in 0..steps {
        let x: Vec<f64> = xs[t * hidden..(t + 1) * hidden]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let projected = [
            matvec(&wq, width, hidden, &x),
            matvec(&wk, width, hidden, &x),
            matvec(&wv, width, hidden, &x),
        ];
        let mut conv_out = [vec![0f64; width], vec![0f64; width], vec![0f64; width]];
        for p in 0..3 {
            history[p].push(projected[p].clone());
            for c in 0..width {
                let mut acc = 0.0;
                for j in 0..k {
                    // out_t = sum_j w[c, j] * in_{t - (k - 1) + j}, zero before 0.
                    let idx = t as isize - (k as isize - 1) + j as isize;
                    if idx >= 0 {
                        acc += f64::from(convs[p][c * k + j]) * history[p][idx as usize][c];
                    }
                }
                conv_out[p][c] = silu(acc);
            }
        }
        let f = matvec(&wf, width, hidden, &x);
        let gate = matvec(&wg, width, hidden, &x);
        let b = matvec(&wb, heads, hidden, &x);
        let mut out = vec![0f64; width];
        for h in 0..heads {
            let q = &conv_out[0][h * d..(h + 1) * d];
            let kk = &conv_out[1][h * d..(h + 1) * d];
            let v = &conv_out[2][h * d..(h + 1) * d];
            let qn: f64 = (q.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
            let kn: f64 = (kk.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
            let q: Vec<f64> = q.iter().map(|x| x / qn / (d as f64).sqrt()).collect();
            let kk: Vec<f64> = kk.iter().map(|x| x / kn).collect();
            let a_h = f64::from(a_log[h]).exp();
            let g: Vec<f64> = (0..d)
                .map(|j| {
                    let z = a_h * (f[h * d + j] + f64::from(dt_bias[h * d + j]));
                    (lb * sigmoid(z)).exp()
                })
                .collect();
            let beta = sigmoid(b[h]);
            let s = &mut state[h];
            for row in s.iter_mut() {
                for (dk, cell) in row.iter_mut().enumerate() {
                    *cell *= g[dk];
                }
            }
            for dv in 0..d {
                let mem: f64 = (0..d).map(|dk| s[dv][dk] * kk[dk]).sum();
                let delta = (v[dv] - mem) * beta;
                for dk in 0..d {
                    s[dv][dk] += delta * kk[dk];
                }
            }
            let y: Vec<f64> = (0..d)
                .map(|dv| (0..d).map(|dk| s[dv][dk] * q[dk]).sum())
                .collect();
            let rms = (y.iter().map(|x| x * x).sum::<f64>() / d as f64 + 1e-6).sqrt();
            for j in 0..d {
                out[h * d + j] = y[j] / rms * f64::from(o_norm[j]) * sigmoid(gate[h * d + j]);
            }
        }
        expected.extend(
            matvec(&wo, hidden, width, &out)
                .into_iter()
                .map(|v| v as f32),
        );
    }

    // Three-token prefill, then one decode step on the carried state.
    let mut cache = KimiDeltaCache::new();
    let prefill = kda.forward(&arr(&xs[..3 * hidden], &[1, 3, hidden as i32]), &mut cache);
    let decode = kda.forward(&arr(&xs[3 * hidden..], &[1, 1, hidden as i32]), &mut cache);
    assert_eq!(cache.offset, 4);
    let mut actual = values(&prefill);
    actual.extend(values(&decode));
    assert_close(&actual, &expected, 2e-4, "KDA output");
}

// 4. The per-head MLA gate.

#[test]
fn the_mla_gate_scales_each_head_by_its_own_sigmoid() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Direct `q_proj` (q_lora_rank null), two heads of v width 3, hidden 6.
    let value = with(tiny_config_json(), "q_lora_rank", Value::Null);
    let value = with(value, "hidden_size", json!(6));
    let args = config_from(value);
    let (hidden, heads, v) = (6usize, 2usize, 3usize);
    let a = "model.layers.1.attention";
    let mut w = WeightMap::new();
    insert_mla(&mut w, a, &args, 300);
    // An identity `dense`, so the output is the gated per-head output itself.
    let mut eye = vec![0f32; 36];
    for i in 0..6 {
        eye[i * 6 + i] = 1.0;
    }
    w.insert(format!("{a}.dense.weight"), arr(&eye, &[6, 6]));
    // Head 0 gated near 1, head 1 near 0, from the first input feature.
    let mut gate = vec![0f32; heads * hidden];
    gate[0] = 3.0;
    gate[hidden] = -3.0;
    w.insert(format!("{a}.g_proj.weight"), arr(&gate, &[2, 6]));
    let w = sanitize_weights(w, &args).unwrap();
    let rope = MlaRope::from_block(None, args.qk_rope_head_dim, args.rope_theta, None, "test");
    let mla = GatedMlaAttention::from_weights(&w, &args, a, rope).unwrap();

    let xs = det(2 * hidden, 5, 1.0);
    let x = arr(&xs, &[1, 2, hidden as i32]);
    let ungated = values(&mla.attend(&x, &mut KVCache::new()));
    let gated = values(&mla.forward(&x, &mut KVCache::new()));
    for t in 0..2 {
        let x0 = f64::from(xs[t * hidden]);
        for h in 0..heads {
            let g = sigmoid(f64::from(gate[h * hidden]) * x0) as f32;
            for j in 0..v {
                let i = (t * heads + h) * v + j;
                let expected = ungated[i] * g;
                assert!(
                    (gated[i] - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
                    "t {t} head {h} [{j}]: {} vs {expected}",
                    gated[i]
                );
            }
        }
    }
}

// 5. The whole stack.

fn logits_of(model: &BailingMoeV3Model, tokens: &[i32]) -> Vec<f32> {
    let mut caches = model.make_caches();
    let ids = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
    values(&model.forward(&ids, &mut caches, None))
}

#[test]
fn decode_after_prefill_matches_a_single_full_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (model, args) = tiny_model();
    let vocab = args.vocab_size;
    let full = logits_of(&model, &[3, 1, 4, 1, 5]);
    assert_eq!(full.len(), 5 * vocab);

    // Prefill two tokens, then decode three one at a time: the KDA conv tails
    // and delta state, and the MLA latent cache, all carry across calls, and
    // the decode MLA takes the absorbed path the prefill does not.
    let mut caches = model.make_caches();
    let mut stepped = values(&model.forward(
        &mlxcel_core::from_slice_i32(&[3, 1], &[1, 2]),
        &mut caches,
        None,
    ));
    for token in [4, 1, 5] {
        let ids = mlxcel_core::from_slice_i32(&[token], &[1, 1]);
        stepped.extend(values(&model.forward(&ids, &mut caches, None)));
    }
    assert_close(&stepped, &full, 1e-3, "stepped vs full logits");
}

#[test]
fn a_new_prompt_resets_the_fallback_state() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (model, _) = tiny_model();
    let first = logits_of(&model, &[7, 8, 9]);
    let _ = logits_of(&model, &[1, 2, 3, 4]);
    // Carried state from the second prompt would move these by far more.
    assert_close(
        &logits_of(&model, &[7, 8, 9]),
        &first,
        1e-5,
        "re-run logits",
    );
}

#[test]
fn layer_state_rows_match_their_single_row_forwards() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (model, args) = tiny_model();
    let kinds = model.layer_state_kinds().unwrap();
    assert_eq!(kinds.len(), 3);

    let run = |rows: &mut [&mut [LayerState]], ids: &[i32], len: i32| {
        let input = mlxcel_core::from_slice_i32(ids, &[rows.len() as i32, len]);
        values(
            &model
                .forward_layer_state(&LayerStateForward::tokens(&input), rows)
                .unwrap(),
        )
    };
    // Two sequences prefill alone, then decode together as one batch.
    let mut a = model.make_layer_state().unwrap();
    let mut b = model.make_layer_state().unwrap();
    run(&mut [&mut a[..]], &[1, 2, 3], 3);
    run(&mut [&mut b[..]], &[9, 8], 2);
    let batched = run(&mut [&mut a[..], &mut b[..]], &[4, 7], 1);

    let mut a2 = model.make_layer_state().unwrap();
    let mut b2 = model.make_layer_state().unwrap();
    run(&mut [&mut a2[..]], &[1, 2, 3], 3);
    run(&mut [&mut b2[..]], &[9, 8], 2);
    let mut alone = run(&mut [&mut a2[..]], &[4], 1);
    alone.extend(run(&mut [&mut b2[..]], &[7], 1));
    assert_close(&batched, &alone, 1e-5, "batched vs per-row decode");
    assert_eq!(batched.len(), 2 * args.vocab_size);

    // A wrong-kind row is refused, not run.
    let mut wrong = model.make_layer_state().unwrap();
    wrong.swap(0, 1);
    let input = mlxcel_core::from_slice_i32(&[1], &[1, 1]);
    let error = model
        .forward_layer_state(&LayerStateForward::tokens(&input), &mut [&mut wrong[..]])
        .err()
        .expect("mismatched state refused");
    assert!(error.contains("layer 0"), "{error}");
}

#[test]
fn the_model_reports_the_hybrid_state_contract() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (model, _) = tiny_model();
    assert_eq!(model.num_layers(), 3);
    assert!(model.supports_batching());
    assert!(model.supports_snapshot_reuse());
    assert!(!model.supports_padded_prefill());
    assert!(!model.supports_chunked_prefill());
    let spec = model.layer_state_snapshot_spec().unwrap();
    assert_eq!(spec.family, "bailing_moe_v3");
    // KDA holds no KV; the two MLA layers store the fp16 latent pair.
    let modes = model.kv_cache_storage_modes().unwrap();
    assert!(modes[0].is_none());
    assert!(modes[1].is_some() && modes[2].is_some());
}

// 6. Detection and registration.

#[test]
fn detection_routes_the_v3_architecture_to_this_family() {
    use crate::models::ModelType;
    use crate::models::detection::bailing_hybrid_model_type;
    assert_eq!(
        bailing_hybrid_model_type(&real_config_json()).unwrap(),
        ModelType::BailingMoeV3
    );
    let v2_5 = with(
        real_config_json(),
        "architectures",
        json!(["BailingMoeV2_5ForCausalLM"]),
    );
    assert_eq!(
        bailing_hybrid_model_type(&v2_5).unwrap(),
        ModelType::BailingHybrid
    );
    let absent = {
        let mut v = real_config_json();
        v.as_object_mut().unwrap().remove("architectures");
        v
    };
    assert_eq!(
        bailing_hybrid_model_type(&absent).unwrap(),
        ModelType::BailingHybrid
    );
    assert_eq!(ModelType::BailingMoeV3.registry_id(), "bailing_moe_v3");
}
