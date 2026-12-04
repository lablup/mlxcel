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

//! Checkpoint-free tests for the Ling-2.6-flash / `bailing_hybrid` loader.
//!
//! Four groups carry the weight, because a load cannot see any of them:
//!
//! 1. **`layer_decay_unshifted`**, which is read from no tensor. Reusing the
//!    Ring schedule shifts every layer's decay one position and nothing in the
//!    checkpoint disagrees.
//! 2. **The global-layer predicate**, which decides which attention flavour
//!    each layer gets.
//! 3. **The `-inf` group mask.** The `expert_bias` can make a kept score
//!    negative, and the shared zero fill would then rank dropped experts above
//!    it. The test asserts the selected set, so a zero fill fails it.
//! 4. **Sanitize**, which splits `kv_b_proj` and drops the MTP trailer layer.
//!
//! A fifth test pins the dispatch of `BailingMoeV3ForCausalLM`, the Ling-3.x
//! stack that shares this `model_type`, to the separate `bailing_moe_v3`
//! decoder.

use super::{
    ModelArgs, Quantization, TokenIdField, chunked_prefill_enabled_from, sanitize_weights,
    validate_weights,
};
use crate::models::bailing_moe::BailingMoeGate;
use crate::models::bailing_moe_linear::{layer_decay, layer_decay_unshifted};
use crate::models::detection::bailing_hybrid_model_type;
use crate::models::switch_layers::{GroupMaskFill, group_mask_scores_with_fill};
use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// The real `mlx-community/Ling-2.6-flash-mlx-4bit` config, field for field.
///
/// Reproduced because the parse test's point is that serde accepts the file as
/// shipped, including the fields this loader ignores (`num_key_value_heads`,
/// `torch_dtype`, `attention_dropout`, `auto_map`).
const LING_2_6_FLASH_CONFIG: &str = r#"{
    "architectures": ["BailingMoeV2_5ForCausalLM"],
    "attention_dropout": 0.0,
    "auto_map": {
        "AutoConfig": "configuration_bailing_moe_v2.BailingMoeV2Config",
        "AutoModelForCausalLM": "modeling_bailing_moe_v2.BailingMoeV2ForCausalLM"
    },
    "first_k_dense_replace": 1,
    "group_norm_size": 4,
    "head_dim": 128,
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "kv_lora_rank": 512,
    "layer_group_size": 8,
    "moe_intermediate_size": 512,
    "moe_router_enable_expert_bias": true,
    "moe_shared_expert_intermediate_size": 1024,
    "model_type": "bailing_hybrid",
    "n_group": 8,
    "norm_topk_prob": true,
    "num_attention_heads": 32,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 32,
    "num_key_value_heads": 32,
    "num_nextn_predict_layers": 1,
    "num_shared_experts": 1,
    "partial_rotary_factor": 0.5,
    "q_lora_rank": 1536,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-06,
    "rope_interleave": true,
    "rope_scaling": null,
    "rope_theta": 6000000.0,
    "routed_scaling_factor": 2.5,
    "score_function": "sigmoid",
    "tie_word_embeddings": false,
    "topk_group": 4,
    "torch_dtype": "bfloat16",
    "use_bias": false,
    "use_qk_norm": true,
    "use_qkv_bias": false,
    "v_head_dim": 128,
    "vocab_size": 157184,
    "eos_token_id": [156892, 156895]
}"#;

fn real_config() -> ModelArgs {
    let args: ModelArgs = serde_json::from_str(LING_2_6_FLASH_CONFIG).unwrap();
    args.validate().unwrap();
    args
}

fn config_from(value: Value) -> ModelArgs {
    serde_json::from_value(value).unwrap()
}

// 1. The decay schedule.

#[test]
fn layer_decay_unshifted_matches_the_upstream_formula_by_hand() {
    // slopes for 32 heads: slope_0 = 2^(-1/4) = 0.84089641525..., then
    // `1 - layer_idx / 31 + 1e-5`.
    let decay_0 = layer_decay_unshifted(32, 0, 32);
    assert_eq!(decay_0.len(), 32);
    assert!(
        (decay_0[0] as f64 - -0.840904824217867_f64).abs() < 1e-6,
        "layer 0 head 0: {}",
        decay_0[0]
    );

    let decay_1 = layer_decay_unshifted(32, 1, 32);
    assert!(
        (decay_1[0] as f64 - -0.813779133403231_f64).abs() < 1e-6,
        "layer 1 head 0: {}",
        decay_1[0]
    );

    let decay_last = layer_decay_unshifted(32, 31, 32);
    // `1 - 31 / 31 + 1e-5` is 1e-5, so the last layer barely decays.
    assert!(
        (decay_last[0] as f64 - -8.408964152537146e-06_f64).abs() < 1e-9,
        "layer 31 head 0: {}",
        decay_last[0]
    );

    // Every head's decay is negative and shrinks with the head index, so
    // `exp(g)` stays inside (0, 1) and the recurrence decays.
    for layer in [0usize, 1, 31] {
        let decay = layer_decay_unshifted(32, layer, 32);
        for pair in decay.windows(2) {
            assert!(pair[1] > pair[0] && pair[0] < 0.0);
        }
        assert!(decay.iter().all(|g| g.exp() < 1.0 && g.exp() > 0.0));
    }
}

#[test]
fn layer_decay_unshifted_differs_from_the_ring_schedule() {
    // Layer 0 has the same factor on both schedules: the shift clamps
    // `layer_idx - 1` to 0, which is also `layer_idx` at 0.
    assert_eq!(
        layer_decay_unshifted(32, 0, 32),
        layer_decay(32, 0, 32),
        "layer 0 must agree with the Ring schedule"
    );

    // Layer 1 is already different: Ring clamps `1 - 1` to 0 and reuses layer
    // 0's factor, while the unshifted schedule uses `1 - 1/31`.
    assert_eq!(
        layer_decay(32, 1, 32),
        layer_decay(32, 0, 32),
        "the Ring schedule is expected to clamp layer 1 onto layer 0"
    );
    assert_ne!(
        layer_decay_unshifted(32, 1, 32),
        layer_decay(32, 1, 32),
        "layer 1 must not reuse layer 0's factor; a Ring shift is wrong here"
    );

    // Every layer past 1 keeps the one-position shift.
    for layer in 2..32 {
        assert_ne!(
            layer_decay_unshifted(32, layer, 32),
            layer_decay(32, layer, 32),
            "layer {layer}: the Ring schedule must not be reused"
        );
    }

    // The last layer is the clearest witness: the unshifted factor is 1e-5,
    // the Ring factor is `2 / 31 + 1e-5`.
    let unshifted_last = layer_decay_unshifted(32, 31, 32)[0];
    let ring_last = layer_decay(32, 31, 32)[0];
    assert!(unshifted_last > ring_last);
    assert!((unshifted_last / ring_last - (1e-5 / (1.0 - 30.0 / 31.0 + 1e-5))).abs() < 1e-3);
}

// 2. The global-layer predicate.

#[test]
fn global_layers_are_every_eighth_layer_on_the_flash() {
    let args = real_config();
    assert_eq!(args.num_hidden_layers, 32);
    assert_eq!(args.layer_group_size, 8);
    let global: Vec<usize> = (0..32).filter(|&i| args.is_global_layer(i)).collect();
    assert_eq!(global, vec![7, 15, 23, 31]);
    assert_eq!(args.global_layer_index(), Some(7));
}

#[test]
fn a_tail_that_does_not_divide_evenly_makes_every_leftover_layer_global() {
    // 30 layers, group 8: three whole groups cover 0..24, so the modulus
    // selects 7, 15 and 23 and the tail clause promotes 24..29.
    let args = config_from(json!({
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 30,
        "num_attention_heads": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "n_group": 2,
        "topk_group": 1,
        "layer_group_size": 8,
        "group_norm_size": 4,
        "vocab_size": 128,
        "routed_scaling_factor": 1.0,
        "kv_lora_rank": 16,
        "qk_rope_head_dim": 8,
        "qk_nope_head_dim": 8,
        "v_head_dim": 8,
    }));
    let global: Vec<usize> = (0..30).filter(|&i| args.is_global_layer(i)).collect();
    assert_eq!(global, vec![7, 15, 23, 24, 25, 26, 27, 28, 29]);

    // A stack shorter than one group is entirely tail, so layer 0 is global.
    let short = config_from(json!({
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "n_group": 2,
        "topk_group": 1,
        "layer_group_size": 8,
        "group_norm_size": 4,
        "vocab_size": 128,
        "routed_scaling_factor": 1.0,
        "kv_lora_rank": 16,
        "qk_rope_head_dim": 8,
        "qk_nope_head_dim": 8,
        "v_head_dim": 8,
    }));
    let global: Vec<usize> = (0..3).filter(|&i| short.is_global_layer(i)).collect();
    assert_eq!(global, vec![0, 1, 2]);
    assert_eq!(short.global_layer_index(), Some(0));
}

// 3. Group-limited routing.

fn identity_gate(
    expert_bias: &[f32],
    n_group: i32,
    topk_group: i32,
    fill: GroupMaskFill,
) -> BailingMoeGate {
    let num_experts = expert_bias.len() as i32;
    let mut weights = WeightMap::new();
    weights.insert(
        "gate.weight".into(),
        mlxcel_core::eye(num_experts, num_experts, 0, mlxcel_core::dtype::FLOAT32),
    );
    BailingMoeGate {
        gate_proj: UnifiedLinear::from_weights(&weights, "gate", 64, 4).unwrap(),
        expert_bias: Some(mlxcel_core::from_slice_f32(expert_bias, &[num_experts])),
        top_k: 2,
        n_group,
        topk_group,
        routed_scaling_factor: 1.0,
        norm_topk_prob: false,
        normalize_top1: false,
        score_function: crate::models::bailing_moe::ScoreFunction::Sigmoid,
        group_mask_fill: fill,
    }
}

fn row(values: &[f32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_f32(values, &[1, values.len() as i32])
}

fn flat_i32(x: &MlxArray) -> Vec<i32> {
    let shape = mlxcel_core::array_shape(x);
    let n: i32 = shape.iter().product();
    let flat = mlxcel_core::reshape(x, &[n]);
    (0..n)
        .map(|i| mlxcel_core::item_i32(&mlxcel_core::slice(&flat, &[i], &[i + 1])))
        .collect()
}

fn flat_f32(x: &MlxArray) -> Vec<f32> {
    let shape = mlxcel_core::array_shape(x);
    let n: i32 = shape.iter().product();
    let flat = mlxcel_core::reshape(x, &[n]);
    (0..n)
        .map(|i| mlxcel_core::item_f32(&mlxcel_core::slice(&flat, &[i], &[i + 1])))
        .collect()
}

#[test]
fn group_mask_with_neg_inf_keeps_a_negative_kept_group_over_a_zero_fill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Four experts in two groups; sigmoid(0) = 0.5, and the bias makes every
    // selection score negative:
    //   group 0: -1.5, -1.5  (sum -3.0)
    //   group 1: -0.5, -0.5  (sum -1.0)
    // Group 1 wins, so group 0 must be dropped. A zero fill would lift the
    // dropped experts to 0.0, which outranks the kept -0.5 and hands the top-2
    // row to the wrong group.
    let scores = row(&[-1.5, -1.5, -0.5, -0.5]);
    let neg_inf = group_mask_scores_with_fill(&scores, 2, 1, GroupMaskFill::NegInf);
    let values = flat_f32(&neg_inf);
    assert!(values[0].is_infinite() && values[0] < 0.0, "{values:?}");
    assert!(values[1].is_infinite() && values[1] < 0.0, "{values:?}");
    assert_eq!(&values[2..], &[-0.5, -0.5]);

    let zero = group_mask_scores_with_fill(&scores, 2, 1, GroupMaskFill::Zero);
    assert_eq!(&flat_f32(&zero)[..2], &[0.0, 0.0]);
}

#[test]
fn the_hybrid_gate_selects_the_kept_group_when_its_scores_are_negative() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Same row through the router: logits 0 -> sigmoid 0.5, bias as above.
    let bias = [-2.0, -2.0, -1.0, -1.0];
    let gate = identity_gate(&bias, 2, 1, GroupMaskFill::NegInf);
    let (indices, _) = gate.forward(&row(&[0.0, 0.0, 0.0, 0.0]));
    let mut selected = flat_i32(&indices);
    selected.sort_unstable();
    assert_eq!(
        selected,
        vec![2, 3],
        "the -inf fill must keep group 1; a zero fill selects the dropped group"
    );

    // The zero fill selects the dropped group's experts instead, which is the
    // failure mode the -inf fill exists to prevent.
    let zero_gate = identity_gate(&bias, 2, 1, GroupMaskFill::Zero);
    let (zero_indices, _) = zero_gate.forward(&row(&[0.0, 0.0, 0.0, 0.0]));
    let mut zero_selected = flat_i32(&zero_indices);
    zero_selected.sort_unstable();
    assert_eq!(zero_selected, vec![0, 1]);
}

#[test]
fn topk_group_equal_to_n_group_skips_the_mask() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // n_drop == 0 keeps every group, so a negative score survives untouched.
    let gate = identity_gate(&[-2.0, -2.0, -1.0, -1.0], 2, 2, GroupMaskFill::NegInf);
    let (indices, _) = gate.forward(&row(&[0.0, 0.0, 0.0, 0.0]));
    let mut selected = flat_i32(&indices);
    selected.sort_unstable();
    assert_eq!(selected, vec![2, 3]);
}

// 4. Sanitize.

fn temp_path(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("mlxcel_bailing_hybrid_test_{name}_{nanos}"))
}

fn arange(shape: &[i32]) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

fn small_config(n_layers: usize) -> ModelArgs {
    config_from(json!({
        "hidden_size": 8,
        "intermediate_size": 16,
        "moe_intermediate_size": 8,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 2,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "n_group": 2,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "layer_group_size": 8,
        "group_norm_size": 2,
        "vocab_size": 32,
        "routed_scaling_factor": 2.5,
        "head_dim": 4,
        "kv_lora_rank": 2,
        "qk_rope_head_dim": 2,
        "qk_nope_head_dim": 2,
        "v_head_dim": 3,
    }))
}

#[test]
fn sanitize_splits_kv_b_proj_and_drops_the_mtp_layer() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = small_config(2);
    let mut weights = WeightMap::new();
    weights.insert(
        "model.layers.0.attention.kv_b_proj.weight".into(),
        arange(&[10, 2]),
    );
    weights.insert("model.layers.0.mlp.gate.weight".into(), arange(&[4, 8]));
    weights.insert("model.layers.0.mlp.gate.expert_bias".into(), arange(&[4]));
    weights.insert(
        "model.layers.0.mlp.shared_experts.gate_proj.weight".into(),
        arange(&[8, 8]),
    );
    weights.insert("model.layers.1.input_layernorm.weight".into(), arange(&[8]));
    // The MTP trailer the checkpoint appends past the decoder stack.
    weights.insert(
        "model.layers.2.attention.kv_b_proj.weight".into(),
        arange(&[10, 2]),
    );
    weights.insert("model.layers.2.mlp.gate.weight".into(), arange(&[4, 8]));

    let sanitized = sanitize_weights(weights, &args).unwrap();

    assert!(
        !sanitized.contains_key("model.layers.0.attention.kv_b_proj.weight"),
        "the source plane must not survive the split"
    );
    let embed_q = sanitized
        .get("model.layers.0.attention.embed_q.weight")
        .expect("embed_q is emitted");
    assert_eq!(mlxcel_core::array_shape(embed_q), vec![2, 2, 2]);
    let unembed_out = sanitized
        .get("model.layers.0.attention.unembed_out.weight")
        .expect("unembed_out is emitted");
    assert_eq!(mlxcel_core::array_shape(unembed_out), vec![2, 3, 2]);

    // w3d[h][row][lat] = (h * head_dim + row) * kv_lora + lat
    // embed[h][lat][nope] = w3d[h][nope][lat]
    // unembed[h][v][lat]  = w3d[h][qk_nope + v][lat]
    let embed = flat_f32(embed_q);
    assert_eq!(embed[0], 0.0);
    assert_eq!(embed[3], 3.0); // h=0, lat=1, nope=1
    assert_eq!(embed[4], 10.0); // h=1, lat=0, nope=0
    let unembed = flat_f32(unembed_out);
    assert_eq!(unembed[0], 4.0); // h=0, v=0, lat=0 -> row 2
    assert_eq!(unembed[11], 19.0); // h=1, v=2, lat=1 -> row 7

    assert_eq!(
        mlxcel_core::array_shape(
            sanitized
                .get("model.layers.0.mlp.gate.gate_proj.weight")
                .expect("the router rename lands on gate_proj")
        ),
        vec![4, 8]
    );
    assert!(sanitized.contains_key("model.layers.0.mlp.gate.expert_bias"));
    assert!(sanitized.contains_key("model.layers.0.mlp.shared_experts.gate_proj.weight"));
    assert!(sanitized.contains_key("model.layers.1.input_layernorm.weight"));

    // The MTP layer, including its router and attention, is gone; no real
    // layer or shared-expert key is touched by the tail drop.
    assert!(
        sanitized
            .keys()
            .all(|key| !key.starts_with("model.layers.2.")),
        "the MTP trailer must be dropped"
    );

    // Idempotent: a checkpoint that already ships the split (the mlx-community
    // `-mlx-*bit` layout) is left alone.
    let again = sanitize_weights(sanitized, &args).unwrap();
    assert_eq!(
        mlxcel_core::array_shape(
            again
                .get("model.layers.0.attention.embed_q.weight")
                .unwrap()
        ),
        vec![2, 2, 2]
    );
}

// 5. The Ling-3.x dispatch.

#[test]
fn bailing_moe_v3_config_selects_the_v3_decoder() {
    // Ling-3.0 shares this `model_type` but is the KDA + head-gated MLA stack
    // (#2385); `architectures` routes it to its own decoder, never this one.
    let v = json!({
        "model_type": "bailing_hybrid",
        "architectures": ["BailingMoeV3ForCausalLM"],
    });
    assert_eq!(
        bailing_hybrid_model_type(&v).unwrap(),
        crate::models::ModelType::BailingMoeV3
    );
}

#[test]
fn bailing_hybrid_detection_reads_architectures() {
    // The V2.5 architecture and an absent list both select this family.
    assert_eq!(
        bailing_hybrid_model_type(&json!({
            "model_type": "bailing_hybrid",
            "architectures": ["BailingMoeV2_5ForCausalLM"],
        }))
        .unwrap(),
        crate::models::ModelType::BailingHybrid
    );
    assert_eq!(
        bailing_hybrid_model_type(&json!({"model_type": "bailing_hybrid"})).unwrap(),
        crate::models::ModelType::BailingHybrid
    );
    assert_eq!(
        bailing_hybrid_model_type(&json!({
            "model_type": "bailing_hybrid",
            "architectures": [],
        }))
        .unwrap(),
        crate::models::ModelType::BailingHybrid
    );

    // An unknown architecture is refused rather than guessed onto V2.5.
    let error = bailing_hybrid_model_type(&json!({
        "model_type": "bailing_hybrid",
        "architectures": ["SomethingElseForCausalLM"],
    }))
    .unwrap_err()
    .to_string();
    assert!(error.contains("SomethingElseForCausalLM"), "{error}");
}

#[test]
fn detection_end_to_end_does_not_load_v3_as_bailing_hybrid() {
    // The dispatch path, not just the helper: a directory whose config.json is
    // the V3 architecture under this model_type must not detect as this family.
    let dir = temp_path("v3");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        json!({
            "model_type": "bailing_hybrid",
            "architectures": ["BailingMoeV3ForCausalLM"],
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(
        crate::models::detection::get_model_type(&dir).unwrap(),
        crate::models::ModelType::BailingMoeV3
    );
    std::fs::remove_dir_all(&dir).unwrap();

    let dir = temp_path("v2_5");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        json!({
            "model_type": "bailing_hybrid",
            "architectures": ["BailingMoeV2_5ForCausalLM"],
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(
        crate::models::detection::get_model_type(&dir).unwrap(),
        crate::models::ModelType::BailingHybrid
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

// Config parsing and validation.

#[test]
fn real_config_parses_and_validates() {
    let args = real_config();
    assert_eq!(args.model_type, "bailing_hybrid");
    assert_eq!(args.head_dim(), 128);
    assert_eq!(args.q_head_dim(), 192);
    assert_eq!(args.gla_rope_dims(), 64);
    assert_eq!(args.gla_qkv_out_features(), 3 * 32 * 128);
    assert_eq!(args.shared_expert_intermediate_size(), 1024);
    assert!(args.is_moe_layer(1));
    assert!(!args.is_moe_layer(0));
    assert_eq!(args.eos_token_ids(), vec![156892, 156895]);
    assert_eq!(
        args.score_function(),
        crate::models::bailing_moe::ScoreFunction::Sigmoid
    );
    assert!(!args.tie_word_embeddings);
}

#[test]
fn shared_expert_width_follows_upstream_or_precedence() {
    // Upstream `bailing_hybrid` sizes the shared MLP as
    // `moe_shared_expert_intermediate_size or moe_intermediate_size *
    // num_shared_experts`: a declared width is used as-is, and only an absent or
    // zero one falls back to the product. `bailing_moe_linear` multiplies outside
    // the `or` instead, so this pins the difference.
    let mut args = real_config();
    args.num_shared_experts = 2;
    args.moe_shared_expert_intermediate_size = Some(1024);
    assert_eq!(
        args.shared_expert_intermediate_size(),
        1024,
        "a declared shared width is not multiplied by the shared-expert count"
    );
    args.moe_shared_expert_intermediate_size = None;
    assert_eq!(args.shared_expert_intermediate_size(), 512 * 2);
    args.moe_shared_expert_intermediate_size = Some(0);
    assert_eq!(args.shared_expert_intermediate_size(), 512 * 2);
}

#[test]
fn config_defaults_match_upstream() {
    let args = config_from(json!({
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "n_group": 2,
        "topk_group": 1,
        "layer_group_size": 4,
        "group_norm_size": 4,
        "vocab_size": 128,
        "routed_scaling_factor": 1.0,
        "kv_lora_rank": 16,
        "qk_rope_head_dim": 8,
        "qk_nope_head_dim": 8,
        "v_head_dim": 8,
    }));
    assert_eq!(args.model_type, "bailing_hybrid");
    assert!(args.rope_interleave);
    assert!((args.partial_rotary_factor - 0.5).abs() < f32::EPSILON);
    assert!(args.use_qk_norm);
    assert_eq!(args.score_function, "sigmoid");
    assert!(args.norm_topk_prob);
    assert!(args.moe_router_enable_expert_bias);
    assert!(!args.use_qkv_bias);
    assert!(!args.use_bias);
    assert!(!args.tie_word_embeddings);
    assert_eq!(args.num_nextn_predict_layers, 0);
    assert!(args.head_dim.is_none());
    assert_eq!(args.head_dim(), 16);
}

#[test]
fn validation_rejects_an_unusable_rotary_width() {
    let mut args = real_config();
    args.partial_rotary_factor = 1.5;
    let error = args.validate().unwrap_err();
    assert!(error.contains("rotary width"), "{error}");
}

#[test]
fn validation_accepts_one_expert_per_group() {
    let mut args = real_config();
    args.n_group = args.num_experts;
    args.validate().unwrap();
}

#[test]
fn validation_rejects_topk_group_above_n_group() {
    let mut args = real_config();
    args.topk_group = args.n_group + 1;
    let error = args.validate().unwrap_err();
    assert!(error.contains("topk_group"), "{error}");
}

#[test]
fn validation_rejects_an_odd_mla_rotary_width() {
    // The GLA rotary width is checked even; the MLA width is a separate config
    // field and needs the same check, or `fast_rope` throws at the first
    // forward pass rather than the load returning an error.
    let mut args = real_config();
    args.qk_rope_head_dim = 63;
    let error = args.validate().unwrap_err();
    assert!(error.contains("qk_rope_head_dim"), "{error}");
}

#[test]
fn validate_weights_rejects_a_mis_shaped_absorbed_plane_and_expert_bias() {
    let args = tiny_config();

    // The pre-split layout the mlx-community conversion ships.
    let mut weights = tiny_weights(&args);
    validate_weights(&weights, &args).unwrap();
    weights.insert(
        "model.layers.1.attention.embed_q.weight".into(),
        filled(&[2, 2, 3]),
    );
    let error = validate_weights(&weights, &args).unwrap_err();
    assert!(error.contains("embed_q"), "{error}");

    // The raw layout: `split_kv_b_proj` reshapes with -1, so a wrong latent
    // width has to be caught here.
    let mut weights = tiny_weights(&args);
    weights.remove("model.layers.1.attention.embed_q.weight");
    weights.remove("model.layers.1.attention.unembed_out.weight");
    weights.insert(
        "model.layers.1.attention.kv_b_proj.weight".into(),
        filled(&[2 * (2 + 3), 3]),
    );
    let error = validate_weights(&weights, &args).unwrap_err();
    assert!(error.contains("kv_b_proj"), "{error}");
    weights.insert(
        "model.layers.1.attention.kv_b_proj.weight".into(),
        filled(&[2 * (2 + 3), 2]),
    );
    validate_weights(&weights, &args).unwrap();

    // The router correction bias is added to the score row, so its length has
    // to match the expert count.
    let mut weights = tiny_weights(&args);
    weights.insert("model.layers.1.mlp.gate.expert_bias".into(), zeros(&[3]));
    let error = validate_weights(&weights, &args).unwrap_err();
    assert!(error.contains("expert_bias"), "{error}");
}

/// `embed_q` is `[H, kv_lora_rank, qk_nope_head_dim]`, the layout
/// `split_kv_b_proj` produces and mlx-lm's `MultiLinear(nope, kv_lora, H)`
/// stores. `tiny_config` sets `kv_lora_rank == qk_nope_head_dim`, which hides
/// an axis swap, so this walks unequal pairs on both sides plus Ling-2.6-flash's
/// 4:1 ratio (512 / 128) and an extreme 8:1, for the pre-split layout the
/// mlx-community conversion ships and for a raw `kv_b_proj` that
/// `sanitize_weights` splits itself.
#[test]
fn validate_weights_reads_embed_q_as_kv_lora_by_nope() {
    for (kv_lora, nope) in [(2, 2), (4, 2), (2, 4), (8, 2), (8, 1)] {
        let mut args = tiny_config();
        args.kv_lora_rank = kv_lora;
        args.qk_nope_head_dim = nope;
        args.validate().unwrap();
        let heads = args.num_attention_heads as i32;
        let v = args.v_head_dim as i32;
        let (kv_lora, nope) = (kv_lora as i32, nope as i32);
        let case = format!("kv_lora_rank {kv_lora}, qk_nope_head_dim {nope}");

        // Pre-split planes.
        let mut weights = tiny_weights(&args);
        assert_eq!(
            mlxcel_core::array_shape(&weights["model.layers.1.attention.embed_q.weight"]),
            vec![heads, kv_lora, nope],
            "{case}"
        );
        validate_weights(&weights, &args).unwrap_or_else(|e| panic!("{case}: {e}"));
        // The transposed plane is a different matmul, so it must still be
        // refused whenever the two widths differ.
        if kv_lora != nope {
            weights.insert(
                "model.layers.1.attention.embed_q.weight".into(),
                filled(&[heads, nope, kv_lora]),
            );
            let error = validate_weights(&weights, &args).unwrap_err();
            assert!(error.contains("embed_q"), "{case}: {error}");
        }

        // Raw `kv_b_proj` (`[H * (nope + v), kv_lora]`), split by sanitize.
        let mut weights = tiny_weights(&args);
        weights.remove("model.layers.1.attention.embed_q.weight");
        weights.remove("model.layers.1.attention.unembed_out.weight");
        weights.insert(
            "model.layers.1.attention.kv_b_proj.weight".into(),
            filled(&[heads * (nope + v), kv_lora]),
        );
        let weights = sanitize_weights(weights, &args).unwrap();
        assert_eq!(
            mlxcel_core::array_shape(&weights["model.layers.1.attention.embed_q.weight"]),
            vec![heads, kv_lora, nope],
            "{case}"
        );
        assert_eq!(
            mlxcel_core::array_shape(&weights["model.layers.1.attention.unembed_out.weight"]),
            vec![heads, v, kv_lora],
            "{case}"
        );
        validate_weights(&weights, &args).unwrap_or_else(|e| panic!("{case}: {e}"));
    }
}

#[test]
fn chunked_prefill_gate_reads_the_off_spellings() {
    assert!(chunked_prefill_enabled_from(None));
    for on in ["1", "true", "yes", "on", "anything"] {
        assert!(chunked_prefill_enabled_from(Some(on)), "{on}");
    }
    for off in ["0", "false", "off", "no", " OFF "] {
        assert!(!chunked_prefill_enabled_from(Some(off)), "{off}");
    }
}

/// The `TokenIdField` and `Quantization` types exist so the real config's
/// `eos_token_id` and `quantization` blocks parse; pin both spellings.
#[test]
fn token_id_and_quantization_fields_parse() {
    let single: TokenIdField = serde_json::from_str("156892").unwrap();
    assert_eq!(single.ids(), vec![156892]);
    let multiple: TokenIdField = serde_json::from_str("[1, 2]").unwrap();
    assert_eq!(multiple.ids(), vec![1, 2]);
    let quantization: Quantization =
        serde_json::from_str(r#"{"group_size": 64, "bits": 4}"#).unwrap();
    assert_eq!((quantization.group_size, quantization.bits), (64, 4));
}

// 6. A synthetic end-to-end forward.

/// Deterministic pseudo-random filler in `[-0.5, 0.5)`.
fn filled(shape: &[i32]) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let mut state: u32 = 0x9E37_79B9;
    let data: Vec<f32> = (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

fn ones(shape: &[i32]) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    mlxcel_core::from_slice_f32(&vec![1.0; n as usize], shape)
}

fn zeros(shape: &[i32]) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    mlxcel_core::from_slice_f32(&vec![0.0; n as usize], shape)
}

/// A two-layer checkpoint: layer 0 is GLA plus a dense MLP, layer 1 is MLA plus
/// the sparse block (group 2 promotes layer 1 to the tail MLA).
fn tiny_weights(args: &ModelArgs) -> WeightMap {
    let mut w = WeightMap::new();
    let hidden = args.hidden_size as i32;
    let heads = args.num_attention_heads as i32;
    let head_dim = args.head_dim() as i32;
    let gla_width = heads * head_dim;
    let nope = args.qk_nope_head_dim as i32;
    let v = args.v_head_dim as i32;
    let kv_lora = args.kv_lora_rank as i32;
    let rope = args.qk_rope_head_dim as i32;
    let q_lora = args.q_lora_rank.unwrap() as i32;

    w.insert(
        "model.word_embeddings.weight".into(),
        filled(&[args.vocab_size as i32, hidden]),
    );
    w.insert("model.norm.weight".into(), ones(&[hidden]));
    w.insert(
        "lm_head.weight".into(),
        filled(&[args.vocab_size as i32, hidden]),
    );

    // Layer 0: GLA + dense MLP.
    let a = "model.layers.0.attention";
    w.insert(
        format!("{a}.query_key_value.weight"),
        filled(&[3 * gla_width, hidden]),
    );
    w.insert(format!("{a}.dense.weight"), filled(&[hidden, gla_width]));
    w.insert(format!("{a}.g_proj.weight"), filled(&[gla_width, hidden]));
    w.insert(format!("{a}.g_norm.weight"), ones(&[gla_width]));
    w.insert(format!("{a}.query_layernorm.weight"), ones(&[head_dim]));
    w.insert(format!("{a}.key_layernorm.weight"), ones(&[head_dim]));
    w.insert(
        "model.layers.0.input_layernorm.weight".into(),
        ones(&[hidden]),
    );
    w.insert(
        "model.layers.0.post_attention_layernorm.weight".into(),
        ones(&[hidden]),
    );
    let i = args.intermediate_size as i32;
    w.insert(
        "model.layers.0.mlp.gate_proj.weight".into(),
        filled(&[i, hidden]),
    );
    w.insert(
        "model.layers.0.mlp.up_proj.weight".into(),
        filled(&[i, hidden]),
    );
    w.insert(
        "model.layers.0.mlp.down_proj.weight".into(),
        filled(&[hidden, i]),
    );

    // Layer 1: MLA plus the sparse block.
    let a = "model.layers.1.attention";
    w.insert(format!("{a}.q_a_proj.weight"), filled(&[q_lora, hidden]));
    w.insert(format!("{a}.q_a_layernorm.weight"), ones(&[q_lora]));
    w.insert(
        format!("{a}.q_b_proj.weight"),
        filled(&[heads * (nope + rope), q_lora]),
    );
    w.insert(
        format!("{a}.kv_a_proj_with_mqa.weight"),
        filled(&[kv_lora + rope, hidden]),
    );
    w.insert(format!("{a}.kv_a_layernorm.weight"), ones(&[kv_lora]));
    w.insert(
        format!("{a}.embed_q.weight"),
        filled(&[heads, kv_lora, nope]),
    );
    w.insert(
        format!("{a}.unembed_out.weight"),
        filled(&[heads, v, kv_lora]),
    );
    w.insert(format!("{a}.dense.weight"), filled(&[hidden, heads * v]));
    w.insert(
        "model.layers.1.input_layernorm.weight".into(),
        ones(&[hidden]),
    );
    w.insert(
        "model.layers.1.post_attention_layernorm.weight".into(),
        ones(&[hidden]),
    );
    let m = args.moe_intermediate_size as i32;
    let experts = args.num_experts as i32;
    w.insert(
        "model.layers.1.mlp.gate.gate_proj.weight".into(),
        filled(&[experts, hidden]),
    );
    w.insert(
        "model.layers.1.mlp.gate.expert_bias".into(),
        zeros(&[experts]),
    );
    w.insert(
        "model.layers.1.mlp.switch_mlp.gate_proj.weight".into(),
        filled(&[experts, m, hidden]),
    );
    w.insert(
        "model.layers.1.mlp.switch_mlp.up_proj.weight".into(),
        filled(&[experts, m, hidden]),
    );
    w.insert(
        "model.layers.1.mlp.switch_mlp.down_proj.weight".into(),
        filled(&[experts, hidden, m]),
    );
    let s = args.shared_expert_intermediate_size() as i32;
    w.insert(
        "model.layers.1.mlp.shared_experts.gate_proj.weight".into(),
        filled(&[s, hidden]),
    );
    w.insert(
        "model.layers.1.mlp.shared_experts.up_proj.weight".into(),
        filled(&[s, hidden]),
    );
    w.insert(
        "model.layers.1.mlp.shared_experts.down_proj.weight".into(),
        filled(&[hidden, s]),
    );
    w
}

fn tiny_config() -> ModelArgs {
    config_from(json!({
        "hidden_size": 8,
        "intermediate_size": 16,
        "moe_intermediate_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_shared_experts": 1,
        "n_group": 2,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "layer_group_size": 2,
        "group_norm_size": 2,
        "vocab_size": 32,
        "routed_scaling_factor": 2.5,
        "head_dim": 4,
        "q_lora_rank": 4,
        "kv_lora_rank": 2,
        "qk_rope_head_dim": 2,
        "qk_nope_head_dim": 2,
        "v_head_dim": 3,
        "moe_shared_expert_intermediate_size": 8,
    }))
}

fn assert_finite(x: &MlxArray, what: &str) {
    let shape = mlxcel_core::array_shape(x);
    let n: i32 = shape.iter().product();
    let flat = mlxcel_core::reshape(x, &[n]);
    for i in 0..n {
        let value = mlxcel_core::item_f32(&mlxcel_core::slice(&flat, &[i], &[i + 1]));
        assert!(value.is_finite(), "{what}[{i}] is {value}");
    }
}

#[test]
fn synthetic_forward_runs_prefill_and_decode_over_both_layer_kinds() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::generate::LanguageModel;

    let args = tiny_config();
    args.validate().unwrap();
    let weights = tiny_weights(&args);
    let model = super::BailingHybridModel::from_weights(&weights, &args).unwrap();

    // A multi-token prefill takes the chunked GLA path on layer 0 and the
    // materializing MLA path on layer 1.
    let prompt = mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]);
    let mut caches = model.make_caches();
    let logits = model.forward(&prompt, &mut caches, None);
    assert_eq!(
        mlxcel_core::array_shape(&logits),
        vec![1, 3, args.vocab_size as i32]
    );
    assert_finite(&logits, "prefill logits");

    // Decode reuses the model-owned state; layer 0 runs the single-step GLA
    // path and layer 1 the absorbed MLA path.
    let token = mlxcel_core::from_slice_i32(&[4], &[1, 1]);
    let logits = model.forward(&token, &mut caches, None);
    assert_eq!(
        mlxcel_core::array_shape(&logits),
        vec![1, 1, args.vocab_size as i32]
    );
    assert_finite(&logits, "decode logits");

    // Two more decode steps, so the float32 GLA state carries across tokens.
    let logits = model.forward(&token, &mut caches, None);
    assert_finite(&logits, "second decode logits");

    assert_eq!(model.num_layers(), 2);
    assert!(model.supports_snapshot_reuse());
    assert!(!model.supports_padded_prefill());
    assert!(!model.supports_chunked_prefill());
}

/// Ling-2.6-flash has `kv_lora_rank` 512 and `qk_nope_head_dim` 128. With the
/// two widths unequal the model has to load and run both MLA paths: the
/// materializing prefill (`embed_q` applied to the latent without a transpose)
/// and the absorbed decode (`embed_q` applied to the nope query).
#[test]
fn synthetic_forward_runs_with_kv_lora_rank_unequal_to_nope() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::generate::LanguageModel;

    let mut args = tiny_config();
    args.kv_lora_rank = 8;
    args.qk_nope_head_dim = 2;
    args.validate().unwrap();
    let weights = tiny_weights(&args);
    let model = super::BailingHybridModel::from_weights(&weights, &args).unwrap();

    let prompt = mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]);
    let mut caches = model.make_caches();
    let logits = model.forward(&prompt, &mut caches, None);
    assert_eq!(
        mlxcel_core::array_shape(&logits),
        vec![1, 3, args.vocab_size as i32]
    );
    assert_finite(&logits, "prefill logits");

    let token = mlxcel_core::from_slice_i32(&[4], &[1, 1]);
    let logits = model.forward(&token, &mut caches, None);
    assert_eq!(
        mlxcel_core::array_shape(&logits),
        vec![1, 1, args.vocab_size as i32]
    );
    assert_finite(&logits, "decode logits");
}

#[test]
fn synthetic_state_snapshots_round_trip_both_cache_kinds() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::cache::SequenceId;
    use mlxcel_core::generate::LanguageModel;

    let args = tiny_config();
    let weights = tiny_weights(&args);
    let model = super::BailingHybridModel::from_weights(&weights, &args).unwrap();
    let mut unused = model.make_caches();

    let seq_a = SequenceId::from_raw(4101);
    let seq_b = SequenceId::from_raw(4102);
    model.prepare_sequence_state(seq_a);
    let prompt = mlxcel_core::from_slice_i32(&[1, 2, 3, 4, 5], &[1, 5]);
    let _ = model.forward_with_sequence_id(&prompt, Some(seq_a), &mut unused, None);

    // Both flavours advance with the prompt: the GLA layer's own counter and
    // the MLA layer's KV offset, which is the one every GLA layer's RoPE reads.
    let (gla_offset, mla_offset) = model
        .sequence_state
        .with_sequence_state_ref(seq_a, |caches| match (&caches[0], &caches[1]) {
            (
                super::BailingLinearCache::Linear(linear),
                super::BailingLinearCache::Attention(kv),
            ) => (linear.offset, kv.offset),
            _ => panic!("layer 0 must be GLA and layer 1 MLA"),
        })
        .expect("the prepared sequence state must be available");
    assert_eq!(gla_offset, 5);
    assert_eq!(mla_offset, 5);

    let snapshot = model
        .snapshot_sequence_state(seq_a, 5)
        .expect("both cache kinds are snapshotable");
    assert_eq!(snapshot.family(), "bailing_hybrid");

    // Restoring the snapshot into a fresh sequence must reproduce the same next
    // token, which exercises the GLA state and the MLA latent rows together.
    model.prepare_sequence_state(seq_b);
    model.restore_sequence_state(seq_b, &snapshot).unwrap();

    let token = mlxcel_core::from_slice_i32(&[6], &[1, 1]);
    let from_a = flat_f32(&model.forward_with_sequence_id(&token, Some(seq_a), &mut unused, None));
    let from_b = flat_f32(&model.forward_with_sequence_id(&token, Some(seq_b), &mut unused, None));
    assert_eq!(from_a.len(), from_b.len());
    for (a, b) in from_a.iter().zip(&from_b) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
}

#[test]
fn synthetic_batched_decode_matches_per_row_forwards() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::cache::SequenceId;
    use mlxcel_core::generate::LanguageModel;

    let args = tiny_config();
    let weights = tiny_weights(&args);
    let model = super::BailingHybridModel::from_weights(&weights, &args).unwrap();
    let mut unused = model.make_caches();

    let ids = [SequenceId::from_raw(5101), SequenceId::from_raw(5102)];
    let prompts = [
        mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]),
        mlxcel_core::from_slice_i32(&[7, 8], &[1, 2]),
    ];
    let mut snapshots = Vec::new();
    for (id, prompt) in ids.iter().zip(&prompts) {
        model.prepare_sequence_state(*id);
        let _ = model.forward_with_sequence_id(prompt, Some(*id), &mut unused, None);
        let len = mlxcel_core::array_shape(prompt)[1] as usize;
        snapshots.push(
            model
                .snapshot_sequence_state(*id, len)
                .expect("both cache kinds are snapshotable"),
        );
    }

    let tokens = mlxcel_core::from_slice_i32(&[5, 9], &[2, 1]);
    let mut row_caches: Vec<Vec<mlxcel_core::layers::KVCache>> =
        (0..2).map(|_| model.make_caches()).collect();
    let mut batch_caches: Vec<&mut [mlxcel_core::layers::KVCache]> = row_caches
        .iter_mut()
        .map(|row| row.as_mut_slice())
        .collect();
    let batched = model.forward_batched_with_ids(&tokens, Some(&ids), &mut batch_caches, None);
    assert_eq!(
        mlxcel_core::array_shape(&batched),
        vec![2, 1, args.vocab_size as i32]
    );
    let actual = flat_f32(&batched);

    // Rewind each sequence to the prefill snapshot and run the same token as a
    // single-sequence forward; the batched row must equal it.
    let width = args.vocab_size;
    for (row, id) in ids.iter().enumerate() {
        model.restore_sequence_state(*id, &snapshots[row]).unwrap();
        let token = mlxcel_core::from_slice_i32(&[tokens_i32(row)], &[1, 1]);
        let expected =
            flat_f32(&model.forward_with_sequence_id(&token, Some(*id), &mut unused, None));
        let row_values = &actual[row * width..(row + 1) * width];
        for (i, value) in expected.iter().enumerate() {
            assert!(
                (value - row_values[i]).abs() < 1e-5,
                "row {row} col {i}: {value} vs {}",
                row_values[i]
            );
        }
    }
}

/// The token id each batched row decodes, matching `synthetic_*` tokens above.
fn tokens_i32(row: usize) -> i32 {
    [5, 9][row]
}
