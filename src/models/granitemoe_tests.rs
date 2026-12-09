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

//! Unit tests for GraniteMoE: config parsing and validation, the reference
//! sanitize, the top-k router and float32 combine against a host computation,
//! and the decode contracts (native batched decode, last-row logits) on a tiny
//! synthetic model, plus a one-layer host forward that pins the four Granite
//! scalar multipliers. Real-checkpoint parity against mlx-lm is recorded in
//! `docs/supported-models.md`.

use super::{GraniteMoeMoE, GraniteMoeModel, ModelArgs, sanitize_weights};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, from_slice_f32};

/// The published `ibm-granite/granite-3.0-1b-a400m-instruct` config.
const GRANITE_30_1B_A400M_CONFIG: &str = r#"{
    "architectures": ["GraniteMoeForCausalLM"],
    "attention_bias": false,
    "attention_dropout": 0.0,
    "attention_multiplier": 0.015625,
    "bos_token_id": 0,
    "embedding_multiplier": 12.0,
    "eos_token_id": 0,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "initializer_range": 0.02,
    "intermediate_size": 512,
    "logits_scaling": 6.0,
    "max_position_embeddings": 4096,
    "model_type": "granitemoe",
    "num_attention_heads": 16,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 24,
    "num_key_value_heads": 8,
    "num_local_experts": 32,
    "output_router_logits": false,
    "pad_token_id": 0,
    "residual_multiplier": 0.22,
    "rms_norm_eps": 1e-06,
    "rope_scaling": null,
    "rope_theta": 10000,
    "router_aux_loss_coef": 0.0,
    "tie_word_embeddings": true,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.46.0.dev0",
    "use_cache": true,
    "vocab_size": 49155
}"#;

const HIDDEN: usize = 8;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = HIDDEN / HEADS;
const FFN: usize = 4;
const EXPERTS: usize = 4;
const VOCAB: usize = 16;

fn tiny_config(top_k: usize, tied: bool) -> serde_json::Value {
    serde_json::json!({
        "model_type": "granitemoe",
        "hidden_size": HIDDEN, "intermediate_size": FFN,
        "num_hidden_layers": 2, "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS, "rms_norm_eps": 1e-6,
        "vocab_size": VOCAB, "logits_scaling": 2.0,
        "attention_multiplier": 0.5, "embedding_multiplier": 3.0,
        "residual_multiplier": 0.5, "rope_theta": 10000.0,
        "num_local_experts": EXPERTS, "num_experts_per_tok": top_k,
        "tie_word_embeddings": tied
    })
}

fn tiny_args(top_k: usize, tied: bool) -> ModelArgs {
    serde_json::from_value(tiny_config(top_k, tied)).expect("parse tiny granitemoe config")
}

/// Deterministic values in [-scale, scale): a small LCG so every weight is
/// distinct and no symmetric layout can make a wrong permutation pass.
fn values(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn tensor(seed: u32, shape: &[usize], scale: f32) -> UniquePtr<MlxArray> {
    let n = shape.iter().product();
    let dims: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    from_slice_f32(&values(seed, n, scale), &dims)
}

fn to_vec(a: &MlxArray) -> Vec<f32> {
    let a = mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&a);
    mlxcel_core::array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Raw IBM layout: fused `input_linear` `[E, 2F, H]` and `output_linear`.
fn tiny_weights(layers: usize, tied: bool) -> WeightMap {
    let mut w = WeightMap::new();
    w.insert(
        "model.embed_tokens.weight".into(),
        tensor(1, &[VOCAB, HIDDEN], 1.0),
    );
    w.insert("model.norm.weight".into(), tensor(2, &[HIDDEN], 0.2));
    if !tied {
        w.insert("lm_head.weight".into(), tensor(3, &[VOCAB, HIDDEN], 0.5));
    }
    for l in 0..layers {
        let p = format!("model.layers.{l}");
        let s = 10 + 20 * l as u32;
        w.insert(
            format!("{p}.input_layernorm.weight"),
            tensor(s, &[HIDDEN], 1.0),
        );
        w.insert(
            format!("{p}.post_attention_layernorm.weight"),
            tensor(s + 1, &[HIDDEN], 1.0),
        );
        let attn = format!("{p}.self_attn");
        w.insert(
            format!("{attn}.q_proj.weight"),
            tensor(s + 2, &[HEADS * HEAD_DIM, HIDDEN], 0.5),
        );
        w.insert(
            format!("{attn}.k_proj.weight"),
            tensor(s + 3, &[KV_HEADS * HEAD_DIM, HIDDEN], 0.5),
        );
        w.insert(
            format!("{attn}.v_proj.weight"),
            tensor(s + 4, &[KV_HEADS * HEAD_DIM, HIDDEN], 0.5),
        );
        w.insert(
            format!("{attn}.o_proj.weight"),
            tensor(s + 5, &[HIDDEN, HEADS * HEAD_DIM], 0.5),
        );
        let moe = format!("{p}.block_sparse_moe");
        w.insert(
            format!("{moe}.router.layer.weight"),
            tensor(s + 6, &[EXPERTS, HIDDEN], 1.0),
        );
        w.insert(
            format!("{moe}.input_linear.weight"),
            tensor(s + 7, &[EXPERTS, 2 * FFN, HIDDEN], 0.5),
        );
        w.insert(
            format!("{moe}.output_linear.weight"),
            tensor(s + 8, &[EXPERTS, HIDDEN, FFN], 0.5),
        );
    }
    w
}

fn tiny_model(top_k: usize, tied: bool) -> GraniteMoeModel {
    let args = tiny_args(top_k, tied);
    let mut weights = tiny_weights(args.base.num_hidden_layers, tied);
    GraniteMoeModel::from_weights(&mut weights, &args).expect("tiny granitemoe loads")
}

#[test]
fn granitemoe_config_parses_published_1b_a400m() {
    let args: ModelArgs =
        serde_json::from_str(GRANITE_30_1B_A400M_CONFIG).expect("parse granitemoe config");
    assert_eq!(args.base.model_type, "granitemoe");
    assert_eq!(args.base.hidden_size, 1024);
    assert_eq!(args.base.intermediate_size, 512);
    assert_eq!(args.base.head_dim(), 64);
    assert_eq!(args.base.attention_multiplier, 0.015625);
    assert_eq!(args.base.embedding_multiplier, 12.0);
    assert_eq!(args.base.residual_multiplier, 0.22);
    assert_eq!(args.base.logits_scaling, 6.0);
    assert!(args.base.tie_word_embeddings);
    assert!(args.base.quantization.is_none());
    assert_eq!(args.num_local_experts, 32);
    assert_eq!(args.num_experts_per_tok, 8);
    assert_eq!(args.eos_token_ids(), vec![0]);
    args.validate().expect("published config is valid");
}

#[test]
fn granitemoe_config_lifts_transformers5_rope_parameters() {
    let mut config: serde_json::Value = serde_json::from_str(GRANITE_30_1B_A400M_CONFIG).unwrap();
    let obj = config.as_object_mut().unwrap();
    obj.remove("rope_theta");
    obj.remove("rope_scaling");
    obj.insert(
        "rope_parameters".into(),
        serde_json::json!({ "rope_type": "default", "rope_theta": 10000000.0 }),
    );
    let args: ModelArgs = serde_json::from_value(config).expect("parse lifted config");
    assert_eq!(args.base.rope_theta, 10_000_000.0);
    args.validate().expect("a default rope block is plain RoPE");
}

#[test]
fn granitemoe_validate_bounds_expert_fanout_and_rejects_rope_scaling() {
    // top_k == 1 and top_k == num_local_experts are the two valid extremes.
    tiny_args(1, true).validate().expect("top_k = 1");
    tiny_args(EXPERTS, true)
        .validate()
        .expect("top_k = num_local_experts");

    let err = tiny_args(0, true).validate().unwrap_err();
    assert!(err.contains("num_experts_per_tok (0)"), "{err}");
    let err = tiny_args(EXPERTS + 1, true).validate().unwrap_err();
    assert!(err.contains("num_experts_per_tok (5)"), "{err}");

    let mut no_experts = tiny_config(1, true);
    no_experts["num_local_experts"] = 0.into();
    let err = serde_json::from_value::<ModelArgs>(no_experts)
        .unwrap()
        .validate()
        .unwrap_err();
    assert!(
        err.contains("num_local_experts must be at least 1"),
        "{err}"
    );

    let mut uneven = tiny_config(2, true);
    uneven["num_key_value_heads"] = 3.into();
    let err = serde_json::from_value::<ModelArgs>(uneven)
        .unwrap()
        .validate()
        .unwrap_err();
    assert!(
        err.contains("not a multiple of num_key_value_heads"),
        "{err}"
    );

    let mut scaled = tiny_config(2, true);
    scaled["rope_scaling"] = serde_json::json!({ "type": "linear", "factor": 2.0 });
    let err = serde_json::from_value::<ModelArgs>(scaled)
        .unwrap()
        .validate()
        .unwrap_err();
    assert!(err.contains("rope_scaling"), "{err}");

    let mut missing = tiny_config(2, true);
    missing
        .as_object_mut()
        .unwrap()
        .remove("num_experts_per_tok");
    assert!(serde_json::from_value::<ModelArgs>(missing).is_err());
}

#[test]
fn sanitize_splits_fused_input_linear_gate_first_and_renames_output_linear() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args(2, true);
    let mut weights = tiny_weights(2, true);
    let fused = to_vec(
        weights
            .get("model.layers.1.block_sparse_moe.input_linear.weight")
            .unwrap(),
    );
    let down = to_vec(
        weights
            .get("model.layers.1.block_sparse_moe.output_linear.weight")
            .unwrap(),
    );
    sanitize_weights(&mut weights, &args).expect("sanitize raw layout");

    let p = "model.layers.1.block_sparse_moe";
    assert!(!weights.contains_key(&format!("{p}.input_linear.weight")));
    assert!(!weights.contains_key(&format!("{p}.output_linear.weight")));
    let gate = weights
        .get(&format!("{p}.switch_mlp.gate_proj.weight"))
        .unwrap();
    let up = weights
        .get(&format!("{p}.switch_mlp.up_proj.weight"))
        .unwrap();
    assert_eq!(
        mlxcel_core::array_shape(gate),
        vec![EXPERTS as i32, FFN as i32, HIDDEN as i32]
    );
    assert_eq!(
        mlxcel_core::array_shape(up),
        vec![EXPERTS as i32, FFN as i32, HIDDEN as i32]
    );
    let (gate, up) = (to_vec(gate), to_vec(up));
    for e in 0..EXPERTS {
        let row = |r: usize| &fused[(e * 2 * FFN + r) * HIDDEN..(e * 2 * FFN + r + 1) * HIDDEN];
        for r in 0..FFN {
            assert_eq!(
                &gate[(e * FFN + r) * HIDDEN..(e * FFN + r + 1) * HIDDEN],
                row(r)
            );
            assert_eq!(
                &up[(e * FFN + r) * HIDDEN..(e * FFN + r + 1) * HIDDEN],
                row(FFN + r)
            );
        }
    }
    assert_eq!(
        to_vec(
            weights
                .get(&format!("{p}.switch_mlp.down_proj.weight"))
                .unwrap()
        ),
        down
    );

    // An already-split (mlx_lm.convert) layout passes through untouched.
    let keys_before: Vec<String> = {
        let mut k: Vec<String> = weights.keys().cloned().collect();
        k.sort();
        k
    };
    sanitize_weights(&mut weights, &args).expect("second sanitize is a no-op");
    let mut keys_after: Vec<String> = weights.keys().cloned().collect();
    keys_after.sort();
    assert_eq!(keys_before, keys_after);
}

/// #3760: the sorted CUDA `gather_mm` addresses expert `g` at
/// `g * rows * cols`, so a gate/up stack left as a middle-axis view of
/// `input_linear` (expert stride `2F * H`) is read from the wrong place.
/// Sanitize must store both halves packed, with the values of the split.
#[test]
fn sanitize_stores_gate_and_up_batch_packed() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args(2, true);
    let mut weights = tiny_weights(2, true);
    let p = "model.layers.0.block_sparse_moe";
    let fused = mlxcel_core::copy(weights.get(&format!("{p}.input_linear.weight")).unwrap());
    let split_gate = mlxcel_core::utils::slice_axis(&fused, 1, 0, FFN as i32);
    let split_up = mlxcel_core::utils::slice_axis(&fused, 1, FFN as i32, 2 * FFN as i32);
    mlxcel_core::eval(&split_gate);
    // The control: the split itself is the view the kernel misreads.
    assert_eq!(
        mlxcel_core::array_strides(&split_gate),
        vec![(2 * FFN * HIDDEN) as i64, HIDDEN as i64, 1]
    );
    sanitize_weights(&mut weights, &args).unwrap();

    let packed = vec![(FFN * HIDDEN) as i64, HIDDEN as i64, 1];
    for (name, split) in [("gate_proj", &split_gate), ("up_proj", &split_up)] {
        let stored = weights
            .get(&format!("{p}.switch_mlp.{name}.weight"))
            .unwrap();
        // Already materialized by sanitize; this eval only makes the check
        // independent of that.
        mlxcel_core::eval(stored);
        assert_eq!(
            mlxcel_core::array_strides(stored),
            packed,
            "{name} must be batch-packed"
        );
        assert_eq!(to_vec(stored), to_vec(split), "{name} values");
    }
}

#[test]
fn sanitize_refuses_quantized_fused_or_odd_input_linear() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args(2, true);
    let p = "model.layers.0.block_sparse_moe";

    let mut quantized = tiny_weights(2, true);
    quantized.insert(
        format!("{p}.input_linear.scales"),
        tensor(99, &[EXPERTS, 2 * FFN, 1], 1.0),
    );
    let err = sanitize_weights(&mut quantized, &args).unwrap_err();
    assert!(err.contains("input_linear is quantized and fused"), "{err}");

    let mut odd = tiny_weights(2, true);
    odd.insert(
        format!("{p}.input_linear.weight"),
        tensor(98, &[EXPERTS, 2 * FFN + 1, HIDDEN], 1.0),
    );
    let err = sanitize_weights(&mut odd, &args).unwrap_err();
    assert!(
        err.contains("expected [experts, 2 * intermediate, hidden]"),
        "{err}"
    );
}

/// Host reference for one token: softmax over the top-k router logits, a
/// SwiGLU per selected expert, and the gate-weighted sum.
fn host_moe(
    x: &[f32],
    router: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    k: usize,
) -> Vec<f32> {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f32>();
    let logits: Vec<f32> = (0..EXPERTS)
        .map(|e| dot(x, &router[e * HIDDEN..(e + 1) * HIDDEN]))
        .collect();
    let mut order: Vec<usize> = (0..EXPERTS).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let chosen = &order[..k];
    let max = chosen
        .iter()
        .map(|&e| logits[e])
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = chosen.iter().map(|&e| (logits[e] - max).exp()).collect();
    let total: f32 = exps.iter().sum();
    let mut out = vec![0.0; HIDDEN];
    for (&e, w) in chosen.iter().zip(exps.iter().map(|v| v / total)) {
        let act: Vec<f32> = (0..FFN)
            .map(|r| {
                let off = (e * FFN + r) * HIDDEN;
                let g = dot(x, &gate[off..off + HIDDEN]);
                let u = dot(x, &up[off..off + HIDDEN]);
                g / (1.0 + (-g).exp()) * u
            })
            .collect();
        for (h, o) in out.iter_mut().enumerate() {
            let off = (e * HIDDEN + h) * FFN;
            *o += w * dot(&act, &down[off..off + FFN]);
        }
    }
    out
}

#[test]
fn moe_routes_top_k_and_matches_host_reference_at_every_fanout() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // k = 1, an interior k, and k = num_local_experts (every expert kept).
    for k in [1, 2, EXPERTS] {
        let args = tiny_args(k, true);
        let mut weights = tiny_weights(2, true);
        sanitize_weights(&mut weights, &args).unwrap();
        let p = "model.layers.0.block_sparse_moe";
        let moe = GraniteMoeMoE::from_weights(&weights, &args, p).expect("load moe block");
        let router = to_vec(weights.get(&format!("{p}.router.layer.weight")).unwrap());
        let gate = to_vec(
            weights
                .get(&format!("{p}.switch_mlp.gate_proj.weight"))
                .unwrap(),
        );
        let up = to_vec(
            weights
                .get(&format!("{p}.switch_mlp.up_proj.weight"))
                .unwrap(),
        );
        let down = to_vec(
            weights
                .get(&format!("{p}.switch_mlp.down_proj.weight"))
                .unwrap(),
        );

        let tokens = 5;
        let x = values(77, tokens * HIDDEN, 1.0);
        let out = moe.forward(&from_slice_f32(&x, &[1, tokens as i32, HIDDEN as i32]));
        assert_eq!(
            mlxcel_core::array_shape(&out),
            vec![1, tokens as i32, HIDDEN as i32]
        );
        let got = to_vec(&out);
        for t in 0..tokens {
            let row = &x[t * HIDDEN..(t + 1) * HIDDEN];
            let want = host_moe(row, &router, &gate, &up, &down, k);
            for h in 0..HIDDEN {
                let (g, w) = (got[t * HIDDEN + h], want[h]);
                assert!((g - w).abs() < 1e-4, "k={k} token {t} dim {h}: {g} vs {w}");
            }
        }
    }
}

/// The same host reference at `tokens * k >= 64`, where `SwitchGLU` sorts the
/// routed rows and the GPU takes the sorted `gather_mm` (64 is the
/// boundary). Before sanitize packed gate/up, this read the wrong experts on
/// CUDA (#3760); the five-token test above stays on the unsorted path.
#[test]
fn moe_matches_host_reference_on_the_sorted_gather_path() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for (k, tokens) in [(EXPERTS, 16), (2, 40)] {
        let args = tiny_args(k, true);
        let mut weights = tiny_weights(2, true);
        sanitize_weights(&mut weights, &args).unwrap();
        let p = "model.layers.1.block_sparse_moe";
        let moe = GraniteMoeMoE::from_weights(&weights, &args, p).expect("load moe block");
        let get = |name: &str| to_vec(weights.get(&format!("{p}.{name}.weight")).unwrap());
        let router = get("router.layer");
        let gate = get("switch_mlp.gate_proj");
        let up = get("switch_mlp.up_proj");
        let down = get("switch_mlp.down_proj");

        let x = values(91, tokens * HIDDEN, 1.0);
        let got = to_vec(&moe.forward(&from_slice_f32(&x, &[1, tokens as i32, HIDDEN as i32])));
        for t in 0..tokens {
            let row = &x[t * HIDDEN..(t + 1) * HIDDEN];
            let want = host_moe(row, &router, &gate, &up, &down, k);
            for h in 0..HIDDEN {
                let (g, w) = (got[t * HIDDEN + h], want[h]);
                assert!(
                    (g - w).abs() < 1e-3 * (1.0 + w.abs()),
                    "k={k} tokens={tokens} token {t} dim {h}: {g} vs {w}"
                );
            }
        }
    }
}

#[test]
fn untied_head_is_loaded_and_used() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let ids = mlxcel_core::from_slice_i32(&[1, 5, 9], &[1, 3]);
    let tied = tiny_model(2, true);
    let untied = tiny_model(2, false);
    let a = to_vec(&mlxcel_core::generate::LanguageModel::forward(
        &tied,
        &ids,
        &mut mlxcel_core::generate::LanguageModel::make_caches(&tied),
        None,
    ));
    let b = to_vec(&mlxcel_core::generate::LanguageModel::forward(
        &untied,
        &ids,
        &mut mlxcel_core::generate::LanguageModel::make_caches(&untied),
        None,
    ));
    assert_eq!(a.len(), 3 * VOCAB);
    assert!(a.iter().all(|v| v.is_finite()) && b.iter().all(|v| v.is_finite()));
    assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-3));

    // An untied config without `lm_head.weight` is a load error, not a silent tie.
    let args = tiny_args(2, false);
    let mut weights = tiny_weights(2, true);
    let err = GraniteMoeModel::from_weights(&mut weights, &args)
        .err()
        .expect("missing head");
    assert!(err.contains("lm_head"), "{err}");
}

#[test]
fn native_decode_matches_sequential_at_different_offsets() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(2, true);
    crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
        &model,
        &[&[1], &[2, 3], &[4, 5, 6]],
        &[7, 0, 2],
        1e-4,
    );
}

#[test]
fn last_row_logits_match_full_and_chunked_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::last_row_logits_harness::assert_last_row_logits(
        || tiny_model(2, true),
        &[3, 1, 4, 1, 5, 9, 2, 6],
    );
}

#[test]
fn last_row_logits_match_on_the_embeddings_path() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::last_row_logits_harness::assert_last_row_logits_with_embeddings(
        || tiny_model(2, true),
        &[3, 1, 4, 1, 5, 9, 2, 6],
    );
}

/// A prompt prefill followed by single-token cached decode steps gives, at
/// every position, the row one uncached forward over the whole sequence
/// gives there (two layers, top-2 of 4 experts, tied head).
#[test]
fn prefill_then_decode_matches_full_forward() {
    use mlxcel_core::generate::LanguageModel;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tokens: &[i32] = &[3, 1, 4, 1, 5, 9, 2, 6];
    let prompt_len = 4;
    let model = tiny_model(2, true);

    let full_ids = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
    let full = to_vec(&model.forward(&full_ids, &mut model.make_caches(), None));
    assert_eq!(full.len(), tokens.len() * VOCAB);

    let mut caches = model.make_caches();
    let prompt = mlxcel_core::from_slice_i32(&tokens[..prompt_len], &[1, prompt_len as i32]);
    let mut rows = to_vec(&model.forward(&prompt, &mut caches, None));
    for &t in &tokens[prompt_len..] {
        let step = mlxcel_core::from_slice_i32(&[t], &[1, 1]);
        rows.extend(to_vec(&model.forward(&step, &mut caches, None)));
    }
    assert_eq!(rows.len(), full.len());
    for (pos, (a, b)) in rows.chunks(VOCAB).zip(full.chunks(VOCAB)).enumerate() {
        let diff = max_abs_diff(a, b);
        assert!(
            diff < 1e-4,
            "position {pos}: incremental and full forward differ by {diff}"
        );
    }
}

/// The four Granite scalar multipliers, in the order they apply.
#[derive(Clone, Copy, Debug)]
struct Multipliers {
    embedding: f32,
    attention: f32,
    residual: f32,
    logits_scaling: f32,
}

fn host_rms_norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + 1e-6).sqrt();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

/// `W x` for a row-major `[rows, x.len()]` weight.
fn host_matvec(w: &[f32], x: &[f32], rows: usize) -> Vec<f32> {
    let cols = x.len();
    (0..rows)
        .map(|r| {
            w[r * cols..(r + 1) * cols]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

/// Non-traditional RoPE (rotate halves) at base 10000 on one head.
fn host_rope(x: &mut [f32], pos: usize) {
    let half = HEAD_DIM / 2;
    for i in 0..half {
        let freq = 10000f32.powf(-((2 * i) as f32) / HEAD_DIM as f32);
        let (sin, cos) = (pos as f32 * freq).sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = a * sin + b * cos;
    }
}

/// Host forward of a one-layer, tied-head model over `ids` (positions from
/// 0), returning every position's logits row by row.
fn host_one_layer_logits(w: &WeightMap, ids: &[usize], m: Multipliers, k: usize) -> Vec<f32> {
    let get = |name: &str| to_vec(w.get(name).unwrap_or_else(|| panic!("missing {name}")));
    let p = "model.layers.0";
    let embed = get("model.embed_tokens.weight");
    let in_norm = get(&format!("{p}.input_layernorm.weight"));
    let post_norm = get(&format!("{p}.post_attention_layernorm.weight"));
    let final_norm = get("model.norm.weight");
    let wq = get(&format!("{p}.self_attn.q_proj.weight"));
    let wk = get(&format!("{p}.self_attn.k_proj.weight"));
    let wv = get(&format!("{p}.self_attn.v_proj.weight"));
    let wo = get(&format!("{p}.self_attn.o_proj.weight"));
    let moe = format!("{p}.block_sparse_moe");
    let router = get(&format!("{moe}.router.layer.weight"));
    let gate = get(&format!("{moe}.switch_mlp.gate_proj.weight"));
    let up = get(&format!("{moe}.switch_mlp.up_proj.weight"));
    let down = get(&format!("{moe}.switch_mlp.down_proj.weight"));

    let x: Vec<Vec<f32>> = ids
        .iter()
        .map(|&t| {
            embed[t * HIDDEN..(t + 1) * HIDDEN]
                .iter()
                .map(|v| v * m.embedding)
                .collect()
        })
        .collect();
    let (mut q, mut keys, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for (pos, xt) in x.iter().enumerate() {
        let n = host_rms_norm(xt, &in_norm);
        let mut qt = host_matvec(&wq, &n, HEADS * HEAD_DIM);
        let mut kt = host_matvec(&wk, &n, KV_HEADS * HEAD_DIM);
        for head in qt.chunks_exact_mut(HEAD_DIM) {
            host_rope(head, pos);
        }
        for head in kt.chunks_exact_mut(HEAD_DIM) {
            host_rope(head, pos);
        }
        q.push(qt);
        keys.push(kt);
        vals.push(host_matvec(&wv, &n, KV_HEADS * HEAD_DIM));
    }

    let mut logits = Vec::with_capacity(ids.len() * VOCAB);
    for t in 0..ids.len() {
        let mut attn = vec![0.0; HEADS * HEAD_DIM];
        for h in 0..HEADS {
            let kv = (h / (HEADS / KV_HEADS)) * HEAD_DIM;
            let qh = &q[t][h * HEAD_DIM..(h + 1) * HEAD_DIM];
            let scores: Vec<f32> = (0..=t)
                .map(|s| {
                    m.attention
                        * qh.iter()
                            .zip(&keys[s][kv..kv + HEAD_DIM])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f32 = exps.iter().sum();
            for (s, e) in exps.iter().enumerate() {
                for d in 0..HEAD_DIM {
                    attn[h * HEAD_DIM + d] += e / total * vals[s][kv + d];
                }
            }
        }
        let o = host_matvec(&wo, &attn, HIDDEN);
        let h1: Vec<f32> = x[t]
            .iter()
            .zip(&o)
            .map(|(a, b)| a + m.residual * b)
            .collect();
        let ff = host_moe(
            &host_rms_norm(&h1, &post_norm),
            &router,
            &gate,
            &up,
            &down,
            k,
        );
        let h2: Vec<f32> = h1
            .iter()
            .zip(&ff)
            .map(|(a, b)| a + m.residual * b)
            .collect();
        let normed = host_rms_norm(&h2, &final_norm);
        logits.extend(
            host_matvec(&embed, &normed, VOCAB)
                .into_iter()
                .map(|v| v / m.logits_scaling),
        );
    }
    logits
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn one_layer_forward_applies_all_four_granite_multipliers() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Distinct values, none of them 1 and the attention one four times
    // 1/sqrt(head_dim), so dropping or swapping any multiplier shows. A small
    // embedding multiplier keeps the embedding from swamping the attention and
    // MoE branches in the residual stream.
    let m = Multipliers {
        embedding: 0.5,
        attention: 2.0,
        residual: 0.4,
        logits_scaling: 2.5,
    };
    let k = 2;
    let mut config = tiny_config(k, true);
    config["num_hidden_layers"] = 1.into();
    config["embedding_multiplier"] = m.embedding.into();
    config["attention_multiplier"] = m.attention.into();
    config["residual_multiplier"] = m.residual.into();
    config["logits_scaling"] = m.logits_scaling.into();
    let args: ModelArgs = serde_json::from_value(config).expect("parse one-layer config");
    let mut weights = tiny_weights(1, true);
    sanitize_weights(&mut weights, &args).unwrap();

    let ids = [1usize, 5, 9, 3];
    let want = host_one_layer_logits(&weights, &ids, m, k);
    let dropped = [
        (
            "embedding_multiplier",
            Multipliers {
                embedding: 1.0,
                ..m
            },
        ),
        (
            "attention_multiplier",
            Multipliers {
                attention: 1.0 / (HEAD_DIM as f32).sqrt(),
                ..m
            },
        ),
        ("residual_multiplier", Multipliers { residual: 1.0, ..m }),
        (
            "logits_scaling",
            Multipliers {
                logits_scaling: 1.0,
                ..m
            },
        ),
    ]
    .map(|(name, alt)| (name, host_one_layer_logits(&weights, &ids, alt, k)));

    let model = GraniteMoeModel::from_weights(&mut weights, &args).expect("one-layer model");
    let input = mlxcel_core::from_slice_i32(
        &ids.iter().map(|&t| t as i32).collect::<Vec<_>>(),
        &[1, ids.len() as i32],
    );
    let got = to_vec(&mlxcel_core::generate::LanguageModel::forward(
        &model,
        &input,
        &mut mlxcel_core::generate::LanguageModel::make_caches(&model),
        None,
    ));

    let tolerance = 1e-4;
    let err = max_abs_diff(&got, &want);
    assert!(
        err < tolerance,
        "logits differ from the host reference by {err}"
    );
    // The reference with any one multiplier replaced by its neutral value is
    // far from what the model computes, so each multiplier is exercised.
    for (name, alt) in &dropped {
        let gap = max_abs_diff(&got, alt);
        eprintln!("without {name} the host reference moves by {gap}");
        assert!(
            gap > 100.0 * tolerance,
            "without {name} the host reference is only {gap} away"
        );
    }
}

/// Each packed plane is valid only at its own module's group size. The
/// surrounding dense weights avoid requiring a checkpoint or an MXFP kernel.
#[test]
fn load_resolves_mixed_groups_for_dense_and_stacked_expert_projections() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut config = tiny_config(2, false);
    config["hidden_size"] = 64.into();
    config["intermediate_size"] = 64.into();
    config["num_hidden_layers"] = 1.into();
    config["quantization"] = serde_json::json!({"group_size": 32, "bits": 8});
    let mut weights = WeightMap::new();
    for name in [
        "model.norm",
        "model.layers.0.input_layernorm",
        "model.layers.0.post_attention_layernorm",
    ] {
        weights.insert(format!("{name}.weight"), tensor(2, &[64], 0.2));
    }
    let root = "model.layers.0.block_sparse_moe";
    for (key, shape, group) in [
        ("model.embed_tokens".to_owned(), vec![VOCAB, 64], 64),
        ("lm_head".to_owned(), vec![VOCAB, 64], 64),
        (
            "model.layers.0.self_attn.q_proj".to_owned(),
            vec![64, 64],
            32,
        ),
        (
            "model.layers.0.self_attn.k_proj".to_owned(),
            vec![32, 64],
            32,
        ),
        (
            "model.layers.0.self_attn.v_proj".to_owned(),
            vec![32, 64],
            32,
        ),
        (
            "model.layers.0.self_attn.o_proj".to_owned(),
            vec![64, 64],
            64,
        ),
        (format!("{root}.router.layer"), vec![EXPERTS, 64], 64),
        (
            format!("{root}.switch_mlp.gate_proj"),
            vec![EXPERTS, 64, 64],
            32,
        ),
        (
            format!("{root}.switch_mlp.up_proj"),
            vec![EXPERTS, 64, 64],
            32,
        ),
        (
            format!("{root}.switch_mlp.down_proj"),
            vec![EXPERTS, 64, 64],
            64,
        ),
    ] {
        let plane = mlxcel_core::quantize_weights(&tensor(1, &shape, 0.5), group, 8);
        for (suffix, data) in [
            ("weight", mlxcel_core::quantized_weights_w(&plane)),
            ("scales", mlxcel_core::quantized_weights_scales(&plane)),
            ("biases", mlxcel_core::quantized_weights_biases(&plane)),
        ] {
            weights.insert(format!("{key}.{suffix}"), data);
        }
        if group != 32 {
            config["quantization"][key] = serde_json::json!({"group_size": group, "bits": 8});
        }
    }
    let args: ModelArgs = serde_json::from_value(config).unwrap();
    GraniteMoeModel::from_weights(&mut weights, &args).expect("load per-projection group sizes");
}

#[test]
fn only_exact_module_overrides_replace_global_quantization_fields() {
    let mut config = tiny_config(2, true);
    config["quantization"] = serde_json::json!({
        "group_size": 32, "bits": 8, "mode": "mxfp8",
        "model.layers.0.self_attn.o_proj": {"group_size": 64},
        "model.layers.1.self_attn.o_proj": {"bits": 4},
        "model.embed_tokens": false,
        "lm_head": {"group_size": 0}
    });
    let args: ModelArgs = serde_json::from_value(config).unwrap();
    for (key, expected) in [
        ("model.layers.0.self_attn.o_proj", (64, 8)),
        ("model.layers.1.self_attn.o_proj", (32, 4)),
        ("model.layers.0.self_attn.q_proj", (32, 8)),
        ("model.embed_tokens", (32, 8)),
    ] {
        assert_eq!(args.base.quant_for(key).unwrap(), expected, "{key}");
    }
    let err = args.base.quant_for("lm_head").unwrap_err();
    assert!(
        err.contains("lm_head") && err.contains("group_size"),
        "{err}"
    );
}
