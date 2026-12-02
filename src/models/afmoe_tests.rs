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

//! Unit tests for the Arcee AFMoE loader.
//!
//! Everything here is checkpoint-free. The groups that carry the most weight
//! cover what a passing real-checkpoint run cannot distinguish from a wrong
//! implementation:
//!
//! 1. **The hybrid schedule comes from `layer_types`, not a modulus.** The
//!    config declares `global_attn_every_n_layers` beside the list and upstream
//!    never reads it, so a port that trusts the modulus agrees with Trinity by
//!    coincidence and diverges on any checkpoint whose list is irregular.
//! 2. **The muP embedding scale**, which is a config flag rather than a tensor,
//!    so nothing in the checkpoint disagrees if it is dropped.
//! 3. **The four sandwich norms and the attention gate**, the tensors a
//!    qwen3_moe-shaped loader would never look for.
//! 4. **Reference-free causality**, since generation calls `forward` with
//!    `mask == None` and a bidirectional prefill is fluent and wrong.

use super::{AfmoeModel, AfmoeMoe, ModelArgs, Quantization, ScoreFunc, validate_weights};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

// The real checkpoint's config.

/// `mlx-community/Trinity-Nano-Preview-4bit`'s `config.json`.
///
/// `layer_types` is truncated to its first 8 entries (the real file lists 56)
/// and `num_hidden_layers` set to match, so the constant stays readable.
/// Everything else is field for field, including keys this loader ignores.
const TRINITY_CONFIG: &str = r#"{
    "architectures": ["AfmoeForCausalLM"],
    "attention_dropout": 0.0,
    "dtype": "bfloat16",
    "global_attn_every_n_layers": 4,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "initializer_range": 0.02,
    "intermediate_size": 3072,
    "layer_types": [
        "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
        "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"
    ],
    "load_balance_coeff": 0.001,
    "max_position_embeddings": 131072,
    "model_type": "afmoe",
    "moe_intermediate_size": 256,
    "mup_enabled": true,
    "n_group": 1,
    "num_attention_heads": 8,
    "num_dense_layers": 2,
    "num_expert_groups": 1,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 8,
    "num_key_value_heads": 2,
    "num_limited_groups": 1,
    "num_shared_experts": 1,
    "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    "rms_norm_eps": 1e-05,
    "rope_scaling": null,
    "rope_theta": 10000,
    "route_norm": true,
    "route_scale": 2.826,
    "score_func": "sigmoid",
    "sliding_window": 2048,
    "tie_word_embeddings": false,
    "topk_group": 1,
    "use_cache": true,
    "use_grouped_mm": true,
    "vocab_size": 200192
}"#;

fn trinity_args() -> ModelArgs {
    serde_json::from_str(TRINITY_CONFIG).expect("Trinity config parses")
}

// Config parsing.

#[test]
fn the_real_config_parses_and_validates() {
    let args = trinity_args();
    assert_eq!(args.model_type, "afmoe");
    assert_eq!(args.hidden_size, 1024);
    assert_eq!(args.head_dim, 128);
    assert_eq!(args.num_attention_heads, 8);
    assert_eq!(args.num_key_value_heads, 2);
    assert_eq!(args.intermediate_size, 3072);
    assert_eq!(args.moe_intermediate_size, 256);
    assert_eq!(args.num_experts, 128);
    assert_eq!(args.num_experts_per_tok, 8);
    assert_eq!(args.num_shared_experts, 1);
    assert_eq!(args.num_dense_layers, 2);
    assert_eq!(args.sliding_window, 2048);
    assert_eq!(args.route_scale, 2.826);
    assert!(args.route_norm);
    assert!(args.mup_enabled);
    assert_eq!(args.score_func(), ScoreFunc::Sigmoid);
    assert_eq!(args.n_group, 1);
    assert_eq!(args.group_size(), 64);
    assert_eq!(args.bits(), 4);
    args.validate().expect("the shipped config is accepted");
}

#[test]
fn the_head_dim_is_read_and_not_derived() {
    // AFMoE declares head_dim rather than deriving hidden_size / num_heads. On
    // Trinity-Nano the two coincide at 128, which is exactly the coincidence
    // that would hide a derived implementation until a sibling breaks it.
    let args = trinity_args();
    assert_eq!(args.hidden_size / args.num_attention_heads, 128);
    assert_eq!(args.head_dim, 128);

    let mut args = trinity_args();
    args.head_dim = 64;
    assert_eq!(args.head_dim, 64, "the declared width wins over the ratio");
    args.validate()
        .expect("a head width that disagrees with the ratio is legal");
}

// The hybrid schedule.

#[test]
fn the_schedule_comes_from_layer_types_not_the_modulus() {
    let args = trinity_args();
    let sliding: Vec<bool> = (0..args.num_hidden_layers)
        .map(|i| args.is_sliding_layer(i))
        .collect();
    assert_eq!(
        sliding,
        vec![true, true, true, false, true, true, true, false]
    );
    assert_eq!(args.full_attention_index(), Some(3));
    assert_eq!(args.sliding_index(), Some(0));
}

#[test]
fn an_irregular_layer_types_list_is_honoured_over_global_attn_every_n_layers() {
    // `global_attn_every_n_layers` is declared in the config and upstream never
    // reads it. A port that trusted the modulus would agree with the list on
    // Trinity and disagree here, which is a case no real-checkpoint run reaches.
    let args: ModelArgs = serde_json::from_str(
        r#"{"model_type": "afmoe", "num_hidden_layers": 5, "global_attn_every_n_layers": 4,
            "layer_types": ["full_attention", "sliding_attention", "sliding_attention",
                            "sliding_attention", "sliding_attention"]}"#,
    )
    .expect("config parses");
    let sliding: Vec<bool> = (0..5).map(|i| args.is_sliding_layer(i)).collect();
    assert_eq!(sliding, vec![false, true, true, true, true]);
    // The modulus would have made layer 3 global; the list says otherwise.
    assert!(args.is_sliding_layer(3));
    assert_eq!(args.full_attention_index(), Some(0));
}

#[test]
fn a_layer_types_list_shorter_than_the_stack_is_rejected() {
    let mut args = trinity_args();
    args.num_hidden_layers = 12; // the list only covers 8
    let err = args
        .validate()
        .expect_err("a short schedule would silently make the tail global");
    assert!(err.contains("layer_types"), "{err}");
}

#[test]
fn an_unrecognized_layer_type_is_rejected() {
    let args: ModelArgs = serde_json::from_str(
        r#"{"model_type": "afmoe", "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "chunked_attention"]}"#,
    )
    .expect("config parses");
    let err = args.validate().expect_err("only two kinds are defined");
    assert!(err.contains("chunked_attention"), "{err}");
}

// The muP scale.

#[test]
fn the_mup_scale_is_the_square_root_of_hidden_size() {
    let args = trinity_args();
    assert!((args.embedding_scale() - 32.0).abs() < 1e-6, "sqrt(1024)");

    let mut args = trinity_args();
    args.mup_enabled = false;
    assert_eq!(args.embedding_scale(), 1.0);
}

// Config guards.

#[test]
fn a_top_k_larger_than_the_expert_count_is_rejected() {
    let mut args = trinity_args();
    args.num_experts_per_tok = 129;
    let err = args
        .validate()
        .expect_err("129 of 128 experts is out of range");
    assert!(err.contains("num_experts_per_tok"), "{err}");
}

#[test]
fn the_grouped_routing_guards_fire_even_though_trinity_never_reaches_them() {
    // n_group is 1 on every published AFMoE checkpoint, so this whole branch is
    // unreachable in a real-model run and is pinned here instead.
    let mut args = trinity_args();
    args.n_group = 4;
    args.topk_group = 4;
    let err = args
        .validate()
        .expect_err("topk_group == n_group puts argpartition out of range");
    assert!(err.contains("topk_group"), "{err}");

    let mut args = trinity_args();
    args.n_group = 5; // 128 is not divisible by 5
    args.topk_group = 2;
    let err = args
        .validate()
        .expect_err("an indivisible expert count cannot be regrouped");
    assert!(err.contains("n_group"), "{err}");

    let mut args = trinity_args();
    args.n_group = 128; // one expert per group
    args.topk_group = 2;
    let err = args
        .validate()
        .expect_err("a group of one cannot be scored by its top two");
    assert!(err.contains("per group"), "{err}");
}

#[test]
fn an_unrecognized_score_func_is_rejected() {
    let mut args = trinity_args();
    args.score_func = "relu".into();
    let err = args.validate().expect_err("only sigmoid and softmax exist");
    assert!(err.contains("score_func"), "{err}");
}

#[test]
fn a_zero_sliding_window_is_rejected_when_a_layer_slides() {
    let mut args = trinity_args();
    args.sliding_window = 0;
    let err = args
        .validate()
        .expect_err("a zero window would keep no keys");
    assert!(err.contains("sliding_window"), "{err}");

    // With no sliding layer the window is never used, so it is not an error.
    let args: ModelArgs = serde_json::from_str(
        r#"{"model_type": "afmoe", "num_hidden_layers": 2, "sliding_window": 0,
            "layer_types": ["full_attention", "full_attention"], "num_dense_layers": 2}"#,
    )
    .expect("config parses");
    args.validate().expect("an unused window may be anything");
}

#[test]
fn an_odd_head_dim_is_rejected() {
    let mut args = trinity_args();
    args.head_dim = 127;
    let err = args.validate().expect_err("RoPE rotates channel pairs");
    assert!(err.contains("head_dim"), "{err}");
}

#[test]
fn a_non_default_rope_scaling_block_is_rejected() {
    let args: ModelArgs = serde_json::from_str(
        r#"{"model_type": "afmoe", "num_hidden_layers": 1, "num_dense_layers": 1,
            "layer_types": ["full_attention"],
            "rope_scaling": {"rope_type": "linear", "factor": 4.0}}"#,
    )
    .expect("config parses");
    let err = args
        .validate()
        .expect_err("a scaled rope block is rejected");
    assert!(err.contains("rope_scaling"), "{err}");
}

#[test]
fn a_zero_scalar_is_rejected_before_it_divides() {
    for mutate in [
        (|a: &mut ModelArgs| a.num_attention_heads = 0) as fn(&mut ModelArgs),
        |a: &mut ModelArgs| a.hidden_size = 0,
        |a: &mut ModelArgs| a.head_dim = 0,
        |a: &mut ModelArgs| a.num_hidden_layers = 0,
        |a: &mut ModelArgs| a.num_key_value_heads = 0,
        |a: &mut ModelArgs| a.vocab_size = 0,
        |a: &mut ModelArgs| a.intermediate_size = 0,
        |a: &mut ModelArgs| a.moe_intermediate_size = 0,
        |a: &mut ModelArgs| a.rms_norm_eps = 0.0,
        |a: &mut ModelArgs| a.rope_theta = 0.0,
    ] {
        let mut args = trinity_args();
        mutate(&mut args);
        assert!(
            args.validate().is_err(),
            "a zero scalar must be rejected at load"
        );
    }
}

// Weight-shape validation.

fn lazy(shape: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::full_f32(shape, 0.0, mlxcel_core::dtype::FLOAT32)
}

fn synthetic_weights(args: &ModelArgs) -> WeightMap {
    let hidden = args.hidden_size as i32;
    let head_dim = args.head_dim as i32;
    let q_size = args.num_attention_heads as i32 * head_dim;
    let kv_size = args.num_key_value_heads as i32 * head_dim;
    let experts = args.num_experts as i32;
    let moe = args.moe_intermediate_size as i32;
    let mut weights = WeightMap::new();

    weights.insert(
        "model.embed_tokens.weight".into(),
        lazy(&[args.vocab_size as i32, hidden]),
    );
    weights.insert("model.norm.weight".into(), lazy(&[hidden]));
    weights.insert(
        "lm_head.weight".into(),
        lazy(&[args.vocab_size as i32, hidden]),
    );

    for layer in 0..args.num_hidden_layers {
        let prefix = format!("model.layers.{layer}");
        let attn = format!("{prefix}.self_attn");
        weights.insert(format!("{attn}.q_proj.weight"), lazy(&[q_size, hidden]));
        weights.insert(format!("{attn}.k_proj.weight"), lazy(&[kv_size, hidden]));
        weights.insert(format!("{attn}.v_proj.weight"), lazy(&[kv_size, hidden]));
        weights.insert(format!("{attn}.o_proj.weight"), lazy(&[hidden, q_size]));
        weights.insert(format!("{attn}.gate_proj.weight"), lazy(&[q_size, hidden]));
        weights.insert(format!("{attn}.q_norm.weight"), lazy(&[head_dim]));
        weights.insert(format!("{attn}.k_norm.weight"), lazy(&[head_dim]));
        for leaf in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_mlp_layernorm",
            "post_mlp_layernorm",
        ] {
            weights.insert(format!("{prefix}.{leaf}.weight"), lazy(&[hidden]));
        }

        let mlp = format!("{prefix}.mlp");
        if args.is_moe_layer(layer) {
            weights.insert(
                format!("{mlp}.router.gate.weight"),
                lazy(&[experts, hidden]),
            );
            weights.insert(format!("{mlp}.expert_bias"), lazy(&[experts]));
            weights.insert(
                format!("{mlp}.experts.gate_proj.weight"),
                lazy(&[experts, moe, hidden]),
            );
            weights.insert(
                format!("{mlp}.experts.up_proj.weight"),
                lazy(&[experts, moe, hidden]),
            );
            weights.insert(
                format!("{mlp}.experts.down_proj.weight"),
                lazy(&[experts, hidden, moe]),
            );
            let shared = args.shared_expert_intermediate_size() as i32;
            weights.insert(
                format!("{mlp}.shared_experts.gate_proj.weight"),
                lazy(&[shared, hidden]),
            );
            weights.insert(
                format!("{mlp}.shared_experts.up_proj.weight"),
                lazy(&[shared, hidden]),
            );
            weights.insert(
                format!("{mlp}.shared_experts.down_proj.weight"),
                lazy(&[hidden, shared]),
            );
        } else {
            let inter = args.intermediate_size as i32;
            weights.insert(format!("{mlp}.gate_proj.weight"), lazy(&[inter, hidden]));
            weights.insert(format!("{mlp}.up_proj.weight"), lazy(&[inter, hidden]));
            weights.insert(format!("{mlp}.down_proj.weight"), lazy(&[hidden, inter]));
        }
    }
    weights
}

/// A shrunk Trinity: 6 layers (2 dense), 4 heads of 16, 8 experts.
fn small_args() -> ModelArgs {
    let mut args = trinity_args();
    args.hidden_size = 64;
    args.head_dim = 16;
    args.num_attention_heads = 4;
    args.num_key_value_heads = 2;
    args.num_hidden_layers = 6;
    args.layer_types = [
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    args.intermediate_size = 128;
    args.moe_intermediate_size = 32;
    args.num_experts = 8;
    args.num_experts_per_tok = 2;
    args.num_dense_layers = 2;
    args.vocab_size = 96;
    args.sliding_window = 8;
    args.quantization = Some(Quantization {
        group_size: 64,
        bits: 4,
    });
    args
}

#[test]
fn a_well_formed_checkpoint_passes_validation() {
    let args = small_args();
    args.validate().expect("the shrunk config is valid");
    let weights = synthetic_weights(&args);
    validate_weights(&weights, &args).expect("the synthetic export validates");
}

#[test]
fn a_missing_attention_gate_is_rejected() {
    // `self_attn.gate_proj` is the feature qwen3_moe has no counterpart for, so
    // a loader modelled on that family would never look for it.
    let args = small_args();
    let mut weights = synthetic_weights(&args);
    weights.remove("model.layers.0.self_attn.gate_proj.weight");
    let err = validate_weights(&weights, &args).expect_err("the attention gate is required");
    assert!(err.contains("gate_proj"), "{err}");
}

#[test]
fn all_four_norms_are_required() {
    // A two-norm pre-norm block would load every other tensor and still
    // generate, so each of the four is checked by name.
    for leaf in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_mlp_layernorm",
        "post_mlp_layernorm",
    ] {
        let args = small_args();
        let mut weights = synthetic_weights(&args);
        weights.remove(&format!("model.layers.0.{leaf}.weight"));
        match validate_weights(&weights, &args) {
            Ok(()) => panic!("{leaf} must be required"),
            Err(err) => assert!(err.contains(leaf), "{err}"),
        }
    }
}

#[test]
fn a_short_expert_stack_is_rejected() {
    let args = small_args();
    let mut weights = synthetic_weights(&args);
    weights.insert(
        "model.layers.2.mlp.experts.gate_proj.weight".into(),
        lazy(&[
            args.num_experts as i32 - 1,
            args.moe_intermediate_size as i32,
            args.hidden_size as i32,
        ]),
    );
    let err = validate_weights(&weights, &args).expect_err("a short stack is rejected");
    assert!(err.contains("num_experts"), "{err}");
}

#[test]
fn a_dense_prefix_layer_is_validated_as_a_plain_mlp() {
    let args = small_args();
    let weights = synthetic_weights(&args);
    assert!(!args.is_moe_layer(0) && !args.is_moe_layer(1));
    assert!(args.is_moe_layer(2));
    assert!(weights.contains_key("model.layers.0.mlp.gate_proj.weight"));
    assert!(!weights.contains_key("model.layers.0.mlp.router.gate.weight"));
    validate_weights(&weights, &args).expect("the dense prefix validates");
}

// End-to-end construction and forward.

fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect()
}

fn filled_weights(args: &ModelArgs) -> WeightMap {
    let mut weights = synthetic_weights(args);
    let mut keys: Vec<String> = weights.keys().cloned().collect();
    // Sorted because `WeightMap` is a `HashMap`: its iteration order is
    // randomized per process, and the seed below advances once per key, so an
    // unsorted walk builds a different random model on every run (issue #1265).
    keys.sort();
    let mut seed = 0xA1B2_C3D4u32;
    for key in keys {
        let shape = mlxcel_core::array_shape(weights.get(&key).expect("key just listed"));
        let n: i32 = shape.iter().product();
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        weights.insert(
            key,
            mlxcel_core::from_slice_f32(&noise(n as usize, seed), &shape),
        );
    }
    weights
}

fn read_all(array: &MlxArray) -> Vec<f32> {
    let flat = mlxcel_core::reshape(array, &[-1]);
    let n = mlxcel_core::array_shape(&flat)[0];
    (0..n)
        .map(|i| mlxcel_core::item_f32(&mlxcel_core::slice(&flat, &[i], &[i + 1])))
        .collect()
}

#[test]
fn a_synthetic_model_builds_and_produces_finite_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = small_args();
    let weights = filled_weights(&args);
    let model = AfmoeModel::from_weights(&weights, &args).expect("the model builds");
    assert_eq!(model.num_layers(), args.num_hidden_layers);

    let tokens = mlxcel_core::from_slice_i32(&[1, 2, 3, 4, 5], &[1, 5]);
    let mut caches = LanguageModel::make_caches(&model);
    let logits = LanguageModel::forward(&model, &tokens, &mut caches, None);
    assert_eq!(
        mlxcel_core::array_shape(&logits),
        vec![1, 5, args.vocab_size as i32]
    );
    for (i, value) in read_all(&mlxcel_core::slice(&logits, &[0, 4, 0], &[1, 5, 16]))
        .iter()
        .enumerate()
    {
        assert!(value.is_finite(), "logit[{i}] is {value}");
    }

    let next = mlxcel_core::from_slice_i32(&[6], &[1, 1]);
    let step = LanguageModel::forward(&model, &next, &mut caches, None);
    assert_eq!(
        mlxcel_core::array_shape(&step),
        vec![1, 1, args.vocab_size as i32]
    );
}

#[test]
fn small_float_moe_keeps_the_native_batched_expert_path() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = small_args();
    let weights = filled_weights(&args);
    let moe = AfmoeMoe::from_weights(&weights, &args, "model.layers.2.mlp").unwrap();
    let input = mlxcel_core::from_slice_f32(
        &noise(3 * args.hidden_size, 0xAF40),
        &[3, 1, args.hidden_size as i32],
    );
    let first = mlxcel_core::slice(&input, &[0, 0, 0], &[1, 1, args.hidden_size as i32]);

    assert!(
        moe.try_forward_full_fused(&first, false).is_none(),
        "the explicit fused gate must preserve the whole-batch path"
    );
    assert!(
        moe.try_forward_full_fused(&first, true).is_none(),
        "float experts must decline the quantized fused kernel"
    );

    let expected = moe.forward(&input);
    let actual = moe.forward_batched_decode(&input);
    let equal = mlxcel_core::array_equal(&actual, &expected, false);
    mlxcel_core::eval(&equal);
    assert!(
        mlxcel_core::item_bool(&equal),
        "unsupported experts must retain the existing native batched graph"
    );
}

#[test]
fn the_prefill_is_causal_without_being_handed_a_mask() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Generation calls `forward` with `mask == None` and the model builds its
    // own masks, one causal and one windowed. A bidirectional prefill produces
    // fluent text, so position 0 is compared directly against a one-token run.
    let args = small_args();
    let weights = filled_weights(&args);
    let model = AfmoeModel::from_weights(&weights, &args).expect("the model builds");
    let vocab = args.vocab_size as i32;

    let one = mlxcel_core::from_slice_i32(&[7], &[1, 1]);
    let mut caches = LanguageModel::make_caches(&model);
    let single = LanguageModel::forward(&model, &one, &mut caches, None);
    let single_row = read_all(&mlxcel_core::slice(&single, &[0, 0, 0], &[1, 1, vocab]));

    let many = mlxcel_core::from_slice_i32(&[7, 11, 13, 17], &[1, 4]);
    let mut caches = LanguageModel::make_caches(&model);
    let prefill = LanguageModel::forward(&model, &many, &mut caches, None);
    let first_row = read_all(&mlxcel_core::slice(&prefill, &[0, 0, 0], &[1, 1, vocab]));

    for (i, (a, b)) in single_row.iter().zip(first_row.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-3,
            "logit {i} at position 0 changed when later tokens were added: {a} vs {b}. \
             The prefill is not causal."
        );
    }
}

/// A cache that reports whatever offset the test asks for and returns fixed
/// keys and values, so an attention block can be run at two different sequence
/// positions over identical inputs.
struct StubCache {
    offset: i32,
    keys: UniquePtr<MlxArray>,
    values: UniquePtr<MlxArray>,
}

impl crate::models::gemma3::CacheInterface for StubCache {
    fn offset(&self) -> i32 {
        self.offset
    }

    fn live_len(&self) -> i32 {
        mlxcel_core::array_shape(&self.keys)[2]
    }

    fn update_and_fetch(
        &mut self,
        _k: UniquePtr<MlxArray>,
        _v: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        (
            mlxcel_core::copy(&self.keys),
            mlxcel_core::copy(&self.values),
        )
    }

    fn attend(
        &mut self,
        q: &MlxArray,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
        scale: f32,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let (keys, values) = self.update_and_fetch(k, v);
        if mask.is_none() && mlxcel_core::array_shape(q)[2] > 1 {
            return mlxcel_core::causal_attention(q, &keys, &values, scale, 0.0, 0);
        }
        mlxcel_core::layers::attention(q, &keys, &values, scale, mask, 0.0, 0)
    }
}

#[test]
fn a_full_attention_layer_is_nope_and_a_sliding_one_is_not() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Upstream builds `self.rope` only when `is_local_attention`, so global
    // layers apply no positional encoding at all. Rotating them anyway loads
    // every tensor, costs nothing, and is invisible at position 0 (where the
    // rotation is the identity), so it is checked directly: a NoPE block must
    // return the same thing at offset 0 and offset 1000 for identical inputs,
    // and a rotating one must not.
    use super::Attention;
    use crate::models::gemma3::CacheInterface;

    let args = small_args();
    let hidden = args.hidden_size as i32;
    let head_dim = args.head_dim as i32;
    let q_size = args.num_attention_heads as i32 * head_dim;
    let kv_size = args.num_key_value_heads as i32 * head_dim;

    let mut weights = WeightMap::new();
    let mut seed = 0x0BAD_F00Du32;
    let put = |weights: &mut WeightMap, key: &str, shape: &[i32], seed: &mut u32| {
        let n: i32 = shape.iter().product();
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        weights.insert(
            key.to_string(),
            mlxcel_core::from_slice_f32(&noise(n as usize, *seed), shape),
        );
    };
    put(
        &mut weights,
        "a.q_proj.weight",
        &[q_size, hidden],
        &mut seed,
    );
    put(
        &mut weights,
        "a.k_proj.weight",
        &[kv_size, hidden],
        &mut seed,
    );
    put(
        &mut weights,
        "a.v_proj.weight",
        &[kv_size, hidden],
        &mut seed,
    );
    put(
        &mut weights,
        "a.o_proj.weight",
        &[hidden, q_size],
        &mut seed,
    );
    put(
        &mut weights,
        "a.gate_proj.weight",
        &[q_size, hidden],
        &mut seed,
    );
    put(&mut weights, "a.q_norm.weight", &[head_dim], &mut seed);
    put(&mut weights, "a.k_norm.weight", &[head_dim], &mut seed);

    let x = mlxcel_core::from_slice_f32(&noise(hidden as usize, 0x1234_ABCD), &[1, 1, hidden]);
    let kv_shape = [1, args.num_key_value_heads as i32, 3, head_dim];
    let kv_len: usize = kv_shape.iter().product::<i32>() as usize;
    let keys = mlxcel_core::from_slice_f32(&noise(kv_len, 0x2222_3333), &kv_shape);
    let values = mlxcel_core::from_slice_f32(&noise(kv_len, 0x4444_5555), &kv_shape);

    let run = |uses_rope: bool, offset: i32| -> Vec<f32> {
        let attn = Attention::from_weights(&weights, &args, "a", uses_rope).expect("attention");
        let mut cache = StubCache {
            offset,
            keys: mlxcel_core::copy(&keys),
            values: mlxcel_core::copy(&values),
        };
        read_all(&attn.forward(&x, &mut cache as &mut dyn CacheInterface, None))
    };

    let nope_near = run(false, 0);
    let nope_far = run(false, 1000);
    for (i, (a, b)) in nope_near.iter().zip(nope_far.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-5,
            "channel {i}: a full-attention layer moved from {a} to {b} when the sequence \
             offset changed, so it is applying RoPE. Upstream builds no rope on a global layer."
        );
    }

    let rope_near = run(true, 0);
    let rope_far = run(true, 1000);
    let moved = rope_near
        .iter()
        .zip(rope_far.iter())
        .any(|(a, b)| (a - b).abs() > 1e-4);
    assert!(
        moved,
        "a sliding layer must rotate, so its output has to depend on the offset; if this fails \
         the NoPE assertion above proves nothing"
    );
}

#[test]
fn the_mup_scale_actually_reaches_the_hidden_state() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // The scale is a config flag, not a tensor, so nothing in the checkpoint
    // disagrees if it is dropped. Run the same weights with it on and off.
    let args = small_args();
    let weights = filled_weights(&args);
    let with_mup = AfmoeModel::from_weights(&weights, &args).expect("builds");

    let mut off = small_args();
    off.mup_enabled = false;
    let without_mup = AfmoeModel::from_weights(&weights, &off).expect("builds");

    let tokens = mlxcel_core::from_slice_i32(&[3, 5], &[1, 2]);
    let mut caches = LanguageModel::make_caches(&with_mup);
    let a = read_all(&LanguageModel::forward(
        &with_mup,
        &tokens,
        &mut caches,
        None,
    ));
    let mut caches = LanguageModel::make_caches(&without_mup);
    let b = read_all(&LanguageModel::forward(
        &without_mup,
        &tokens,
        &mut caches,
        None,
    ));

    let differs = a.iter().zip(b.iter()).any(|(x, y)| (x - y).abs() > 1e-4);
    assert!(
        differs,
        "mup_enabled changed nothing, so the sqrt(hidden_size) scale is not reaching the stack"
    );
}

// -----------------------------------------------------------------
// Exact-prefix snapshot prompt-cache support (issue #1335, migrated to
// scheduler-owned layer state in issue #3324).
//
// The `small_args` fixture has `sliding_window = 8` across six layers, four
// sliding and two full, so a 12-token prompt leaves the sliding rings wrapped
// when the snapshot is taken.
mod snapshot_prompt_cache {
    /// Sequence-id base for this module, so the ids stay readable as
    /// "issue 1335, sequence N" without tripping the inconsistent-digit-
    /// grouping lint that `1335_01` does.
    const SEQ_BASE: u64 = 1_335_000;

    use super::{AfmoeModel, filled_weights, read_all, small_args};
    use crate::models::pooled_model::Pooled;
    use mlxcel_core::cache::{KVCacheMode, SequenceId};
    use mlxcel_core::generate::{LanguageModel, ModelStateSnapshot};

    pub(super) fn model() -> Pooled<AfmoeModel> {
        let args = small_args();
        let weights = filled_weights(&args);
        Pooled::new(AfmoeModel::from_weights(&weights, &args).expect("the model builds"))
    }

    fn prefill(model: &Pooled<AfmoeModel>, seq: SequenceId, tokens: &[i32]) {
        model.prepare_sequence_state(seq);
        let prompt = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let _ = model.forward_with_sequence_id(&prompt, Some(seq), &mut [], None);
    }

    fn decode(model: &Pooled<AfmoeModel>, seq: SequenceId, token: i32) -> Vec<f32> {
        let input = mlxcel_core::from_slice_i32(&[token], &[1, 1]);
        read_all(&model.forward_with_sequence_id(&input, Some(seq), &mut [], None))
    }

    #[test]
    fn afmoe_declares_snapshot_reuse() {
        assert!(model().supports_snapshot_reuse());
    }

    #[test]
    fn snapshot_restore_matches_cold_decode() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let cold = model();
        let seq_cold = SequenceId::from_raw(SEQ_BASE + 21);
        let prompt: Vec<i32> = (0..12).map(|i| i % 90 + 1).collect();
        prefill(&cold, seq_cold, &prompt);

        let snapshot = cold
            .snapshot_sequence_state(seq_cold, prompt.len())
            .expect("AFMoE must donate a non-empty snapshot");
        assert_eq!(snapshot.family(), "afmoe");

        let restored = model();
        let seq_restored = SequenceId::from_raw(SEQ_BASE + 22);
        restored.prepare_sequence_state(seq_restored);
        restored
            .restore_sequence_state(seq_restored, &snapshot)
            .expect("AFMoE must restore its own snapshot");

        for token in [13, 21, 34, 55] {
            let reference = decode(&cold, seq_cold, token);
            let got = decode(&restored, seq_restored, token);
            assert_eq!(got.len(), reference.len());
            for (i, (&g, &w)) in got.iter().zip(reference.iter()).enumerate() {
                let abs = (g - w).abs();
                let rel = abs / w.abs().max(1.0);
                assert!(
                    abs < 1e-3 || rel < 1e-3,
                    "logit[{i}] differs after AFMoE snapshot restore: restored={g}, reference={w}, abs={abs}, rel={rel}"
                );
            }
        }
    }

    #[test]
    fn a_foreign_family_snapshot_is_refused() {
        let model = model();
        let foreign = ModelStateSnapshot::new("gemma3", 4);
        let err = model
            .restore_sequence_state(SequenceId::from_raw(SEQ_BASE + 23), &foreign)
            .expect_err("a Gemma 3 snapshot must not land in AFMoE");
        assert!(err.contains("gemma3"), "unexpected error: {err}");
        assert!(!model.snapshot_truncatable_to(&foreign, 2));
    }

    #[test]
    fn a_quantized_cache_mode_declines_the_restore() {
        // The shared serializer refuses to install an Fp16 snapshot into a
        // cache configured for a quantized mode. `kv_snapshot_tests.rs` pins
        // that check directly; this pins that AFMoE's own wiring surfaces it
        // too, through `set_kv_cache_layer_modes` rather than the raw cache
        // constructors.
        let cold = model();
        let seq_cold = SequenceId::from_raw(SEQ_BASE + 24);
        let prompt: Vec<i32> = (0..12).map(|i| i % 90 + 1).collect();
        prefill(&cold, seq_cold, &prompt);
        let snapshot = cold
            .snapshot_sequence_state(seq_cold, prompt.len())
            .expect("AFMoE must donate a non-empty snapshot");

        let quantized = model();
        quantized.set_kv_cache_layer_modes(vec![KVCacheMode::Int8; quantized.num_layers()]);
        let err = quantized
            .restore_sequence_state(SequenceId::from_raw(SEQ_BASE + 25), &snapshot)
            .expect_err("an Fp16 snapshot must not land in an Int8-configured cache");
        assert!(
            err.contains("does not match configured cache mode"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_wrapped_sliding_ring_declines_a_truncating_restore() {
        // `small_args` puts `sliding_window = 8` under a 12-token prompt, so
        // every sliding layer has wrapped by the time the snapshot is taken
        // (see the module doc above), which is the precondition
        // `RotatingKVCacheSnapshotState::can_truncate_to` refuses.
        let source = model();
        let seq = SequenceId::from_raw(SEQ_BASE + 26);
        let prompt: Vec<i32> = (0..12).map(|i| i % 90 + 1).collect();
        prefill(&source, seq, &prompt);
        let snapshot = source
            .snapshot_sequence_state(seq, prompt.len())
            .expect("AFMoE must donate a non-empty snapshot");
        assert!(
            !source.snapshot_truncatable_to(&snapshot, 4),
            "a wrapped sliding ring no longer keeps logical token t at slot t"
        );

        let err = source
            .restore_sequence_state_truncated(SequenceId::from_raw(SEQ_BASE + 27), &snapshot, 4)
            .expect_err("a declined truncation must not install a partial state");
        assert!(
            err.contains("cannot be truncated"),
            "unexpected error: {err}"
        );
    }
}

#[test]
fn afmoe_loaded_model_chunking_contract_is_safe() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use crate::models::pooled_model::Pooled;
    use mlxcel_core::cache::SequenceId;

    let args = small_args();
    let weights = filled_weights(&args);
    let model = AfmoeModel::from_weights(&weights, &args).expect("the model builds");
    let language_model: &dyn LanguageModel = &model;
    assert!(!language_model.supports_chunked_prefill());

    let two_tokens = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let three_tokens = mlxcel_core::from_slice_i32(&[3, 4, 5], &[1, 3]);
    let mut unused_caches = language_model.make_caches();
    let first = language_model.forward(&two_tokens, &mut unused_caches, None);
    mlxcel_core::eval(&first);
    let second = language_model.forward(&three_tokens, &mut unused_caches, None);
    mlxcel_core::eval(&second);
    {
        let caches = model.fallback.borrow();
        assert_eq!(caches.len(), args.num_hidden_layers);
        for cache in caches.iter() {
            assert_eq!(
                cache.offset(),
                3,
                "independent no-ID prompts must reset each KV cache"
            );
        }
    }

    let pooled = Pooled::new(model);
    let seq = SequenceId::from_raw(2289);
    pooled.prepare_sequence_state(seq);
    let first = pooled.forward_with_sequence_id(&two_tokens, Some(seq), &mut unused_caches, None);
    mlxcel_core::eval(&first);
    let second =
        pooled.forward_with_sequence_id(&three_tokens, Some(seq), &mut unused_caches, None);
    mlxcel_core::eval(&second);
    let snapshot = pooled
        .snapshot_sequence_state(seq, 5)
        .expect("stable-ID continuation donates a snapshot");
    assert_eq!(snapshot.token_len(), 5);
}

#[test]
fn model_owned_batched_multistep() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::batched_decode_harness::assert_model_owned_multistep_allowing_no_ids(
        || {
            let args = small_args();
            crate::models::pooled_model::Pooled::new(
                AfmoeModel::from_weights(&filled_weights(&args), &args).unwrap(),
            )
        },
        &[3; 6],
    );
}

#[test]
fn afmoe_last_row_logits_match_the_full_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::last_row_logits_moe_tests::assert_last_row_logits_under_sequence_ids(
        || {
            let args = small_args();
            crate::models::pooled_model::Pooled::new(
                AfmoeModel::from_weights(&filled_weights(&args), &args).expect("the model builds"),
            )
        },
        crate::models::last_row_logits_harness::TOKENS,
    );
}

mod afmoe_layer_state_tests {
    use super::snapshot_prompt_cache::model as build_pooled;
    use super::{AfmoeModel, small_args};
    use crate::models::gemma3::Cache;
    use crate::models::kv_snapshot::KvSnapshotNames;
    use crate::models::pooled_model::Pooled;
    use mlxcel_core::cache::{LayerState, LayerStateKind, SequenceId, SequenceStateBackend};
    use mlxcel_core::generate::{LanguageModel, ModelStateSnapshot};
    use mlxcel_core::layers::{KVCache, RotatingKVCache};
    use mlxcel_core::{MlxArray, UniquePtr};

    const SEQ_BASE: u64 = 3_324_100;
    const DECODE_STEPS: i32 = 16;

    fn ids(range: std::ops::Range<i32>) -> Vec<i32> {
        range.map(|i| (i % 90) + 1).collect()
    }

    fn bytes(array: &MlxArray) -> Vec<u8> {
        let evaluated = mlxcel_core::contiguous(array, false);
        mlxcel_core::eval(&evaluated);
        mlxcel_core::array_to_raw_bytes(&evaluated)
    }

    fn forward(model: &Pooled<AfmoeModel>, seq: SequenceId, tokens: &[i32]) -> UniquePtr<MlxArray> {
        let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let logits = model.forward_with_sequence_id(&input, Some(seq), &mut [], None);
        mlxcel_core::eval(&logits);
        logits
    }

    fn prefill_partition(
        model: &Pooled<AfmoeModel>,
        seq: SequenceId,
        tokens: &[i32],
        partition: &[usize],
    ) {
        assert_eq!(partition.iter().sum::<usize>(), tokens.len());
        model.prepare_sequence_state(seq);
        let mut start = 0;
        for &piece in partition {
            let _ = forward(model, seq, &tokens[start..start + piece]);
            start += piece;
        }
    }

    fn decode_logits(model: &Pooled<AfmoeModel>, seq: SequenceId, from: i32) -> Vec<Vec<u8>> {
        ids(from..from + DECODE_STEPS)
            .into_iter()
            .map(|token| bytes(&forward(model, seq, &[token])))
            .collect()
    }

    fn assert_bit_exact(got: &[Vec<u8>], want: &[Vec<u8>], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: step count");
        for (step, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g == w, "{what}: decode step {step} logits differ");
        }
    }

    #[test]
    fn afmoe_is_scheduler_owned() {
        let model = build_pooled();
        assert_eq!(
            model.sequence_state_layout().backend,
            SequenceStateBackend::SchedulerOwned
        );
        let args = small_args();
        let expected_kinds: Vec<LayerStateKind> = (0..args.num_hidden_layers)
            .map(|idx| {
                if args.is_sliding_layer(idx) {
                    LayerStateKind::sliding(args.sliding_window as i32)
                } else {
                    LayerStateKind::Full
                }
            })
            .collect();
        assert_eq!(model.layer_state_kinds(), Some(expected_kinds));
        let state = model.make_layer_state().expect("layer state");
        for (idx, layer) in state.iter().enumerate() {
            if args.is_sliding_layer(idx) {
                assert!(matches!(layer, LayerState::Rotating(_)));
            } else {
                assert!(matches!(layer, LayerState::Kv(_)));
            }
        }
        assert!(model.supports_snapshot_reuse());
        assert_eq!(
            model.layer_state_snapshot_spec().map(|spec| spec.family),
            Some("afmoe")
        );
    }

    #[test]
    #[should_panic(expected = "AFMoE state is scheduler-owned")]
    fn a_sequence_id_on_the_kv_slice_entry_is_refused() {
        let model = build_pooled();
        let input = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
        let bare: &AfmoeModel = &model;
        let _ = bare.forward_with_sequence_id(
            &input,
            Some(SequenceId::from_raw(SEQ_BASE)),
            &mut [],
            None,
        );
    }

    #[test]
    #[should_panic(expected = "AFMoE state is scheduler-owned")]
    fn a_sequence_id_on_the_batched_kv_slice_entry_is_refused() {
        let model = build_pooled();
        let input = mlxcel_core::from_slice_i32(&[1, 2], &[2, 1]);
        let bare: &AfmoeModel = &model;
        let seq_ids = [
            SequenceId::from_raw(SEQ_BASE),
            SequenceId::from_raw(SEQ_BASE + 1),
        ];
        let _ =
            bare.forward_batched_with_ids(&input, Some(&seq_ids), &mut [&mut [], &mut []], None);
    }

    fn round_trip(case: u64, prompt_len: i32, partition: &[usize]) -> ModelStateSnapshot {
        let model = build_pooled();
        let prompt = ids(0..prompt_len);
        let (source, cold, restored) = (
            SequenceId::from_raw(SEQ_BASE + case * 10 + 1),
            SequenceId::from_raw(SEQ_BASE + case * 10 + 2),
            SequenceId::from_raw(SEQ_BASE + case * 10 + 3),
        );
        prefill_partition(&model, source, &prompt, partition);
        let snapshot = model
            .snapshot_sequence_state(source, prompt.len())
            .expect("AFMoE donates a snapshot");
        assert_eq!(snapshot.family(), "afmoe");
        assert_eq!(snapshot.token_len(), prompt.len());

        prefill_partition(&model, cold, &prompt, partition);
        let want = decode_logits(&model, cold, prompt_len);

        model
            .restore_sequence_state(restored, &snapshot)
            .expect("restore");
        let got = decode_logits(&model, restored, prompt_len);
        assert_bit_exact(
            &got,
            &want,
            &format!("prompt {prompt_len}, partition {partition:?}"),
        );
        snapshot
    }

    #[test]
    fn an_unwrapped_ring_round_trips_bit_exact() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let snapshot = round_trip(1, 6, &[4, 2]);
        let model = build_pooled();
        assert!(model.snapshot_truncatable_to(&snapshot, 4));
        assert!(model.state_checkpoint_from_snapshot(&snapshot).is_none());
    }

    #[test]
    fn a_wrapped_ring_round_trips_bit_exact() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let snapshot = round_trip(2, 16, &[10, 6]);
        let model = build_pooled();
        assert!(!model.snapshot_truncatable_to(&snapshot, 10));
        let checkpoint = model
            .state_checkpoint_from_snapshot(&snapshot)
            .expect("a wrapped ring has a checkpoint");
        assert!(
            checkpoint
                .tensor_names()
                .all(|name| name.contains(".rotating."))
        );
    }

    #[test]
    fn a_ring_checkpoint_over_a_longer_donor_matches_the_boundary_bit_exact() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let model = build_pooled();
        let prompt = ids(0..20);
        let (source, cold, rebuilt) = (
            SequenceId::from_raw(SEQ_BASE + 41),
            SequenceId::from_raw(SEQ_BASE + 42),
            SequenceId::from_raw(SEQ_BASE + 43),
        );
        prefill_partition(&model, source, &prompt[..12], &[12]);
        let boundary = model.snapshot_sequence_state(source, 12).expect("boundary");
        let checkpoint = model
            .state_checkpoint_from_snapshot(&boundary)
            .expect("ring checkpoint");
        let _ = forward(&model, source, &prompt[12..]);
        let donor = model.snapshot_sequence_state(source, 20).expect("donor");

        prefill_partition(&model, cold, &prompt[..12], &[12]);
        let want = decode_logits(&model, cold, 12);

        model
            .restore_sequence_state_from_checkpoint(rebuilt, &checkpoint, &donor)
            .expect("checkpoint restore");
        let got = decode_logits(&model, rebuilt, 12);
        assert_bit_exact(&got, &want, "checkpoint at 12 over a 20-token donor");
    }

    fn contents(snapshot: &ModelStateSnapshot) -> Vec<(String, Vec<i32>, i32, Vec<u8>)> {
        snapshot
            .tensor_names()
            .map(|name| {
                let tensor = snapshot.tensor(name).expect("named tensor");
                (
                    name.to_string(),
                    mlxcel_core::array_shape(tensor),
                    mlxcel_core::array_dtype(tensor),
                    bytes(tensor),
                )
            })
            .collect()
    }

    #[test]
    fn a_snapshot_has_the_tensors_the_model_owned_path_wrote() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let args = small_args();
        for (case, partition) in [(0u64, &[6usize][..]), (1, &[10, 6][..])] {
            let model = build_pooled();
            let len: usize = partition.iter().sum();
            let prompt = ids(0..len as i32);
            let seq = SequenceId::from_raw(SEQ_BASE + 50 + case);
            prefill_partition(&model, seq, &prompt, partition);
            for token in ids(len as i32..len as i32 + 3) {
                let _ = forward(&model, seq, &[token]);
            }
            let got = model
                .snapshot_sequence_state(seq, len + 3)
                .expect("snapshot");

            let mut caches: Vec<Cache> = (0..args.num_hidden_layers)
                .map(|idx| {
                    if args.is_sliding_layer(idx) {
                        Cache::Rotating(RotatingKVCache::new(args.sliding_window as i32))
                    } else {
                        Cache::Standard(KVCache::new())
                    }
                })
                .collect();
            let mut run = |tokens: &[i32]| {
                let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
                let logits = model.forward_rows(&input, &mut caches, None);
                mlxcel_core::eval(&logits);
            };
            let mut start = 0;
            for &piece in partition {
                run(&prompt[start..start + piece]);
                start += piece;
            }
            for token in ids(len as i32..len as i32 + 3) {
                run(&[token]);
            }
            let names = KvSnapshotNames::new("AFMoE", "standard", "rotating");
            let mut want = ModelStateSnapshot::new("afmoe", len + 3);
            for (idx, cache) in caches.iter().enumerate() {
                cache
                    .snapshot_into(&mut want, &format!("layer{idx}"), names)
                    .expect("model-owned snapshot");
            }

            assert_eq!(got.family(), want.family());
            assert_eq!(got.token_len(), want.token_len());
            let (got, want) = (contents(&got), contents(&want));
            let name_list = |c: &[(String, Vec<i32>, i32, Vec<u8>)]| -> Vec<String> {
                c.iter().map(|t| t.0.clone()).collect()
            };
            assert_eq!(
                name_list(&got),
                name_list(&want),
                "partition {partition:?}: names"
            );
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.1, w.1, "partition {partition:?}: shape of {}", g.0);
                assert_eq!(g.2, w.2, "partition {partition:?}: dtype of {}", g.0);
                assert!(g.3 == w.3, "partition {partition:?}: contents of {}", g.0);
            }
        }
    }
}

pub(crate) fn build_tiny_afmoe() -> AfmoeModel {
    let args = small_args();
    AfmoeModel::from_weights(&filled_weights(&args), &args).expect("the model builds")
}
