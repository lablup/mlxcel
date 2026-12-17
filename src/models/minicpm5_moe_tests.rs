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

//! Checkpoint-free tests for the MiniCPM5 MoE loader and forward pass.

use super::{Attention, EosTokenId, MiniCPM5MoeModel, MlpLayer, ModelArgs, Router, forward_cast};
use mlxcel_core::MlxArray;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;

const HIDDEN: usize = 8;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 4;
const INTERMEDIATE: usize = 8;
const MOE_INTERMEDIATE: usize = 4;
const EXPERTS: usize = 3;
const TOP_K: usize = 2;
const VOCAB: usize = 16;

fn small_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "minicpm5_moe",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "num_hidden_layers": 2,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "n_routed_experts": EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": TOP_K,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 3.66,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5_000_000.0,
        "use_gated_attention": true,
        "tie_word_embeddings": false,
        "eos_token_id": [1, 130073]
    })
}

fn small_args() -> ModelArgs {
    serde_json::from_value(small_config()).expect("small minicpm5_moe config must parse")
}

fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect()
}

fn push(weights: &mut WeightMap, name: &str, shape: &[i32], seed: u32) {
    let n: i32 = shape.iter().product();
    weights.insert(
        name.to_string(),
        mlxcel_core::from_slice_f32(&noise(n as usize, seed), shape),
    );
}

fn full_weights(args: &ModelArgs) -> WeightMap {
    let mut w = WeightMap::new();
    push(
        &mut w,
        "model.embed_tokens.weight",
        &[VOCAB as i32, HIDDEN as i32],
        1,
    );
    for layer in 0..args.num_hidden_layers {
        let p = format!("model.layers.{layer}");
        push(
            &mut w,
            &format!("{p}.input_layernorm.weight"),
            &[HIDDEN as i32],
            2,
        );
        push(
            &mut w,
            &format!("{p}.post_attention_layernorm.weight"),
            &[HIDDEN as i32],
            3,
        );
        let q_out = if args.use_gated_attention {
            (HEADS * 2 * HEAD_DIM) as i32
        } else {
            (HEADS * HEAD_DIM) as i32
        };
        push(
            &mut w,
            &format!("{p}.self_attn.q_proj.weight"),
            &[q_out, HIDDEN as i32],
            4,
        );
        push(
            &mut w,
            &format!("{p}.self_attn.k_proj.weight"),
            &[(KV_HEADS * HEAD_DIM) as i32, HIDDEN as i32],
            5,
        );
        push(
            &mut w,
            &format!("{p}.self_attn.v_proj.weight"),
            &[(KV_HEADS * HEAD_DIM) as i32, HIDDEN as i32],
            6,
        );
        push(
            &mut w,
            &format!("{p}.self_attn.o_proj.weight"),
            &[HIDDEN as i32, (HEADS * HEAD_DIM) as i32],
            7,
        );
        if args.is_moe_layer(layer) {
            push(
                &mut w,
                &format!("{p}.mlp.gate.weight"),
                &[EXPERTS as i32, HIDDEN as i32],
                8,
            );
            push(
                &mut w,
                &format!("{p}.mlp.gate.e_score_correction_bias"),
                &[EXPERTS as i32],
                9,
            );
            for (leaf, out, input) in [
                ("gate_proj", MOE_INTERMEDIATE, HIDDEN),
                ("up_proj", MOE_INTERMEDIATE, HIDDEN),
                ("down_proj", HIDDEN, MOE_INTERMEDIATE),
            ] {
                push(
                    &mut w,
                    &format!("{p}.mlp.switch_mlp.{leaf}.weight"),
                    &[EXPERTS as i32, out as i32, input as i32],
                    10,
                );
            }
            for (leaf, out, input) in [
                ("gate_proj", MOE_INTERMEDIATE, HIDDEN),
                ("up_proj", MOE_INTERMEDIATE, HIDDEN),
                ("down_proj", HIDDEN, MOE_INTERMEDIATE),
            ] {
                push(
                    &mut w,
                    &format!("{p}.mlp.shared_experts.{leaf}.weight"),
                    &[out as i32, input as i32],
                    11,
                );
            }
        } else {
            for (leaf, out, input) in [
                ("gate_proj", INTERMEDIATE, HIDDEN),
                ("up_proj", INTERMEDIATE, HIDDEN),
                ("down_proj", HIDDEN, INTERMEDIATE),
            ] {
                push(
                    &mut w,
                    &format!("{p}.mlp.{leaf}.weight"),
                    &[out as i32, input as i32],
                    12,
                );
            }
        }
    }
    push(&mut w, "model.norm.weight", &[HIDDEN as i32], 13);
    push(&mut w, "lm_head.weight", &[VOCAB as i32, HIDDEN as i32], 14);
    w
}

fn read_all(array: &MlxArray) -> Vec<f32> {
    let flat = mlxcel_core::reshape(array, &[-1]);
    let n = mlxcel_core::array_shape(&flat)[0];
    (0..n)
        .map(|i| mlxcel_core::item_f32(&mlxcel_core::slice(&flat, &[i], &[i + 1])))
        .collect()
}

fn read_i32(array: &MlxArray) -> Vec<i32> {
    let ints = mlxcel_core::astype(array, mlxcel_core::dtype::INT32);
    let flat = mlxcel_core::reshape(&ints, &[-1]);
    let n = mlxcel_core::array_shape(&flat)[0];
    (0..n)
        .map(|i| mlxcel_core::item_i32(&mlxcel_core::slice(&flat, &[i], &[i + 1])))
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "{what}[{i}]: got {g}, want {w} (tol {tol})"
        );
    }
}

#[test]
fn config_parses_defaults_and_eos_ids() {
    let args: ModelArgs = serde_json::from_value(small_config()).unwrap();
    assert!(!args.is_moe_layer(0));
    assert!(args.is_moe_layer(1));
    assert_eq!(args.eos_token_ids(), vec![1, 130073]);
    assert_eq!(args.group_size(), 64);
    assert_eq!(args.bits(), 4);

    // Single eos id, omitted optional keys and the quantization block.
    let minimal: ModelArgs = serde_json::from_value(serde_json::json!({
        "model_type": "minicpm5_moe",
        "vocab_size": 16,
        "hidden_size": 8,
        "intermediate_size": 8,
        "moe_intermediate_size": 4,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "eos_token_id": 7,
        "quantization": {"bits": 4, "group_size": 128, "mode": "affine"}
    }))
    .unwrap();
    assert_eq!(minimal.first_k_dense_replace, 0);
    assert!(minimal.norm_topk_prob);
    assert_eq!(minimal.n_group, 1);
    assert_eq!(minimal.topk_group, 1);
    assert_eq!(minimal.n_shared_experts, 1);
    assert_eq!(minimal.eos_token_ids(), vec![7]);
    assert!(matches!(minimal.eos_token_id, Some(EosTokenId::One(7))));
    assert_eq!(minimal.group_size(), 128);

    let defaults: ModelArgs = serde_json::from_value(serde_json::json!({
        "model_type": "minicpm5_moe",
        "vocab_size": 16, "hidden_size": 8, "intermediate_size": 8,
        "moe_intermediate_size": 4, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
        "n_routed_experts": 4, "num_experts_per_tok": 2
    }))
    .unwrap();
    assert_eq!(defaults.routed_scaling_factor, 1.0);
    assert_eq!(defaults.rms_norm_eps, 1e-6);
    assert_eq!(defaults.rope_theta, 10000.0);
    assert_eq!(defaults.hidden_act, "silu");
    assert!(!defaults.use_gated_attention);
    assert!(defaults.eos_token_ids().is_empty());
}

#[test]
fn rope_accepts_default_and_refuses_scaling() {
    let mut args = small_args();
    assert_eq!(args.rope_base().unwrap(), 5_000_000.0);

    args.rope_scaling = Some(serde_json::json!({"rope_type": "default", "rope_theta": 123.0}));
    assert_eq!(args.rope_base().unwrap(), 123.0);

    args.rope_scaling = Some(serde_json::json!({"type": "yarn", "factor": 4.0}));
    let err = args.rope_base().unwrap_err();
    assert!(err.contains("without scaling"), "{err}");

    args.rope_scaling = None;
    args.rope_parameters = Some(serde_json::json!({"rope_type": "linear"}));
    assert!(args.rope_base().is_err());
}

#[test]
fn router_selects_with_bias_and_weights_from_unbiased_scores() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let scores = mlxcel_core::from_slice_f32(&[0.1, 0.9, 0.2, 0.8], &[1, 4]);
    let bias = mlxcel_core::from_slice_f32(&[0.0, 0.0, 0.0, 0.5], &[4]);
    let router = Router {
        weight: mlxcel_core::zeros(&[4, 1], mlxcel_core::dtype::FLOAT32),
        e_score_correction_bias: bias,
        n_group: 1,
        topk_group: 1,
        top_k: 2,
        norm_topk_prob: true,
        routed_scaling_factor: 3.66,
    };
    let (indices, weights) = router.route_scores(&scores);
    assert_eq!(read_i32(&indices), vec![3, 1]);
    let got = read_all(&weights);
    assert_close(&got, &[0.8 / 1.7, 0.9 / 1.7], 1e-6, "normalized weights");

    // Without normalization the weights are the raw unbiased sigmoid scores.
    let router = Router {
        norm_topk_prob: false,
        ..router
    };
    let (indices, weights) = router.route_scores(&scores);
    assert_eq!(read_i32(&indices), vec![3, 1]);
    assert_close(&read_all(&weights), &[0.8, 0.9], 1e-6, "raw weights");
}

#[test]
fn gated_attention_splits_query_and_gate_per_head() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut args = small_args();
    args.num_hidden_layers = 1;
    args.first_k_dense_replace = 1;

    // x = [1, 0, ...] so a projection row's first column is its output value.
    let x = mlxcel_core::from_slice_f32(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[1, 1, 8]);

    let mut w = WeightMap::new();
    // v_proj rows produce v = [1, 2, 3, 4] for x.
    let mut v = vec![0.0f32; 4 * HIDDEN];
    for row in 0..4 {
        v[row * HIDDEN] = (row + 1) as f32;
    }
    w.insert(
        "attn.v_proj.weight".into(),
        mlxcel_core::from_slice_f32(&v, &[4, 8]),
    );
    // q_proj: 2 heads * (4 query + 4 gate). Queries zero; head 0 gate logit 0
    // (sigmoid 0.5), head 1 gate logit 10.
    let mut q = vec![0.0f32; 16 * HIDDEN];
    for dim in 0..4 {
        q[(8 + 4 + dim) * HIDDEN] = 10.0;
    }
    w.insert(
        "attn.q_proj.weight".into(),
        mlxcel_core::from_slice_f32(&q, &[16, 8]),
    );
    w.insert(
        "attn.k_proj.weight".into(),
        mlxcel_core::zeros(&[4, 8], mlxcel_core::dtype::FLOAT32),
    );
    let mut o = vec![0.0f32; HIDDEN * HIDDEN];
    for i in 0..HIDDEN {
        o[i * HIDDEN + i] = 1.0;
    }
    w.insert(
        "attn.o_proj.weight".into(),
        mlxcel_core::from_slice_f32(&o, &[8, 8]),
    );

    let attn = Attention::from_weights(&w, &args, "attn", args.rope_theta).unwrap();
    let mut cache = mlxcel_core::layers::KVCache::new();
    let out = attn.forward(&x, &mut cache, None);
    let s = 1.0 / (1.0 + (-10.0f32).exp());
    let want = [0.5, 1.0, 1.5, 2.0, s, 2.0 * s, 3.0 * s, 4.0 * s];
    assert_close(&read_all(&out), &want, 1e-5, "gated attention output");

    // Without the gate the q_proj is half as wide and the output is plain v.
    args.use_gated_attention = false;
    w.insert(
        "attn.q_proj.weight".into(),
        mlxcel_core::zeros(&[8, 8], mlxcel_core::dtype::FLOAT32),
    );
    let attn = Attention::from_weights(&w, &args, "attn", args.rope_theta).unwrap();
    let mut cache = mlxcel_core::layers::KVCache::new();
    let out = attn.forward(&x, &mut cache, None);
    assert_close(
        &read_all(&out),
        &[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
        1e-5,
        "ungated attention output",
    );
}

#[test]
fn forward_cast_restores_the_activation_dtype_below_float32_affine_scales() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // A bf16 quantized linear whose scales and biases are stored in f32, as
    // the published checkpoint does; the projection promotes, the wrapper
    // casts back.
    let mut w = WeightMap::new();
    let dense = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&noise(16 * 32, 77), &[16, 32]),
        mlxcel_core::dtype::BFLOAT16,
    );
    let q = mlxcel_core::quantize_weights(&dense, 32, 4);
    w.insert("p.weight".into(), mlxcel_core::quantized_weights_w(&q));
    w.insert(
        "p.scales".into(),
        mlxcel_core::astype(
            &mlxcel_core::quantized_weights_scales(&q),
            mlxcel_core::dtype::FLOAT32,
        ),
    );
    w.insert(
        "p.biases".into(),
        mlxcel_core::astype(
            &mlxcel_core::quantized_weights_biases(&q),
            mlxcel_core::dtype::FLOAT32,
        ),
    );
    let linear =
        mlxcel_core::layers::UnifiedLinear::from_weights(&w, "p", 32, 4).expect("linear loads");
    let x = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&noise(2 * 32, 5), &[2, 32]),
        mlxcel_core::dtype::BFLOAT16,
    );
    let raw = linear.forward(&x);
    // Metal and CPU promote to the f32 scales; a backend whose quantized
    // kernel already returns the activation dtype (CUDA on GB10) makes the
    // cast a no-op. Either way the wrapper must hand back bf16.
    let raw_dtype = mlxcel_core::array_dtype(&raw);
    assert!(
        raw_dtype == mlxcel_core::dtype::FLOAT32 || raw_dtype == mlxcel_core::dtype::BFLOAT16,
        "unexpected projection dtype {raw_dtype}"
    );
    let cast = forward_cast(&linear, &x);
    assert_eq!(
        mlxcel_core::array_dtype(&cast),
        mlxcel_core::dtype::BFLOAT16
    );
    let expected = mlxcel_core::astype(&raw, mlxcel_core::dtype::BFLOAT16);
    let equal = mlxcel_core::array_equal(&cast, &expected, false);
    mlxcel_core::eval(&equal);
    assert!(mlxcel_core::item_bool(&equal));
}

#[test]
fn synthetic_model_runs_dense_and_moe_layers_and_decodes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = small_args();
    let weights = full_weights(&args);
    let model = MiniCPM5MoeModel::from_weights(&weights, &args).expect("model builds");

    assert!(matches!(&model.layers[0].mlp, MlpLayer::Dense(_)));
    assert!(matches!(&model.layers[1].mlp, MlpLayer::Moe(_)));
    assert_eq!(LanguageModel::eos_token_ids(&model), vec![1, 130073]);

    let tokens = mlxcel_core::from_slice_i32(&[1, 2, 3, 4], &[1, 4]);
    let mut caches = LanguageModel::make_caches(&model);
    let first = LanguageModel::forward(&model, &tokens, &mut caches, None);
    let first_values = read_all(&first);
    assert_eq!(mlxcel_core::array_shape(&first), vec![1, 4, VOCAB as i32]);
    assert!(first_values.iter().all(|v| v.is_finite()));
    assert!(
        first_values.iter().any(|v| v.abs() > 1e-4),
        "logits are not all zero"
    );
    // The last row equals the dedicated last-row projection.
    let last_pos = 3usize;
    let h = {
        let mut caches = LanguageModel::make_caches(&model);
        let row = model.last_row_logits(&tokens, None, None, &mut caches, None, last_pos);
        read_all(&row.expect("last row logits"))
    };
    let mut tail = Vec::new();
    for i in 0..VOCAB {
        let idx = last_pos * VOCAB + i;
        tail.push(first_values[idx]);
    }
    assert_close(&tail, &h, 1e-4, "last-row logits match full forward");

    // Decode one more token against the populated caches.
    let next = mlxcel_core::from_slice_i32(&[5], &[1, 1]);
    let step = LanguageModel::forward(&model, &next, &mut caches, None);
    assert_eq!(mlxcel_core::array_shape(&step), vec![1, 1, VOCAB as i32]);
    assert!(read_all(&step).iter().all(|v| v.is_finite()));
}

#[test]
fn model_rejects_unsupported_activation_and_scaled_rope() {
    let args = small_args();
    let weights = full_weights(&args);

    let mut bad = args.clone();
    bad.hidden_act = "gelu".to_string();
    let err = match MiniCPM5MoeModel::from_weights(&weights, &bad) {
        Err(err) => err,
        Ok(_) => panic!("gelu activation must be rejected"),
    };
    assert!(err.contains("silu"), "{err}");

    let mut bad = args.clone();
    bad.rope_scaling = Some(serde_json::json!({"type": "linear"}));
    assert!(MiniCPM5MoeModel::from_weights(&weights, &bad).is_err());
}

#[test]
fn tied_embeddings_omit_the_lm_head() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut args = small_args();
    args.tie_word_embeddings = true;
    let mut weights = full_weights(&args);
    // A tied checkpoint carries no lm_head tensor.
    weights.remove("lm_head.weight");
    let model = MiniCPM5MoeModel::from_weights(&weights, &args).expect("tied model builds");
    assert!(model.lm_head.is_none());
    let tokens = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let mut caches = LanguageModel::make_caches(&model);
    let logits = LanguageModel::forward(&model, &tokens, &mut caches, None);
    assert_eq!(mlxcel_core::array_shape(&logits), vec![1, 2, VOCAB as i32]);
}

#[test]
fn invalid_geometry_fails_before_tensor_loading() {
    let weights = WeightMap::new();
    for (groups, kept, k) in [(0, 1, 1), (2, 1, 1), (3, 1, 2), (1, 1, 0), (1, 2, 1)] {
        let mut args = small_args();
        args.n_group = groups;
        args.topk_group = kept;
        args.num_experts_per_tok = k;
        assert!(matches!(MiniCPM5MoeModel::from_weights(&weights, &args),
            Err(e) if e.contains("expert routing")));
    }
    let mut args = small_args();
    args.head_dim = i32::MAX as usize - 1;
    assert!(matches!(MiniCPM5MoeModel::from_weights(&weights, &args),
        Err(e) if e.contains("attention head")));
    let mut args = small_args();
    args.num_key_value_heads = 0;
    assert!(matches!(MiniCPM5MoeModel::from_weights(&weights, &args),
        Err(e) if e.contains("attention head")));
}
