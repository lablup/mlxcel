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

//! Unit tests for GLM (`glm`, `GlmForCausalLM`).
//!
//! The config tests pin the transformers `GlmConfig` defaults, above all the
//! 0.5 `partial_rotary_factor` that the GLM-4-9B configs leave out. The
//! forward test runs a two-layer model against an independent f64 reference
//! written from transformers' `modeling_glm.py` (interleaved rotation of the
//! leading `partial_rotary_factor * head_dim` dimensions, two norms per
//! block, Q/K/V biases, tied head), and checks that the reference would have
//! caught a full-head rotation. Real checkpoints are compared with
//! transformers in `tests/glm_parity.rs`.

use super::{GlmModel, ModelArgs};
use mlxcel_core::weights::WeightMap;
use serde_json::{Value, json};

/// `zai-org/glm-4-9b-chat-hf`'s `config.json` (no `partial_rotary_factor`).
const GLM4_9B_CHAT_CONFIG: &str = r#"{
    "architectures": ["GlmForCausalLM"],
    "attention_bias": true,
    "attention_dropout": 0.0,
    "eos_token_id": [151329, 151336, 151338],
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 13696,
    "max_position_embeddings": 131072,
    "model_type": "glm",
    "num_attention_heads": 32,
    "num_hidden_layers": 40,
    "num_key_value_heads": 2,
    "pad_token_id": 151329,
    "rms_norm_eps": 1.5625e-07,
    "rope_theta": 10000.0,
    "tie_word_embeddings": false,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.46.0.dev0",
    "use_cache": true,
    "vocab_size": 151552
}"#;

/// `zai-org/glm-edge-1.5b-chat`'s `config.json`.
const GLM_EDGE_1_5B_CONFIG: &str = r#"{
    "architectures": ["GlmForCausalLM"],
    "partial_rotary_factor": 1.0,
    "attention_bias": false,
    "attention_dropout": 0.0,
    "eos_token_id": [59246, 59253, 59255],
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "intermediate_size": 6144,
    "max_position_embeddings": 8192,
    "model_type": "glm",
    "num_attention_heads": 16,
    "num_hidden_layers": 28,
    "num_key_value_heads": 4,
    "pad_token_id": 59246,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0,
    "tie_word_embeddings": true,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.47.0.dev0",
    "use_cache": true,
    "vocab_size": 59264
}"#;

/// `zai-org/glm-edge-v-2b`'s `config.json` (revision
/// 2053707733f99ab52e943904f43c2359a94301ef): GLM-Edge-V says `glm` too, and
/// adds a SigLIP `vision_config` whose tower ships under `model.vision.*`.
const GLM_EDGE_V_2B_CONFIG: &str = r#"{
    "architectures": ["GlmForCausalLM"],
    "attention_bias": false,
    "attention_dropout": 0.0,
    "boi_token_id": 59256,
    "eoi_token_id": 59257,
    "eos_token_id": [59246, 59253, 59255],
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "intermediate_size": 6144,
    "max_position_embeddings": 4096,
    "model_type": "glm",
    "num_attention_heads": 16,
    "num_hidden_layers": 28,
    "num_key_value_heads": 4,
    "pad_token_id": 59246,
    "partial_rotary_factor": 1.0,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0,
    "tie_word_embeddings": true,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.47.0.dev0",
    "use_cache": true,
    "vision_config": {
        "hidden_size": 1152,
        "image_size": 672,
        "intermediate_size": 4304,
        "model_type": "siglip_vision_model",
        "num_attention_heads": 16,
        "num_hidden_layers": 27,
        "patch_size": 14,
        "torch_dtype": "bfloat16"
    },
    "vocab_size": 59264
}"#;

fn parse(value: Value) -> Result<ModelArgs, String> {
    serde_json::from_value(value).map_err(|e| e.to_string())
}

fn minimal(extra: Value) -> Value {
    let mut config = json!({
        "model_type": "glm",
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "vocab_size": 32
    });
    for (k, v) in extra.as_object().unwrap() {
        config[k] = v.clone();
    }
    config
}

#[test]
fn glm4_9b_config_rotates_half_of_each_head() {
    let args: ModelArgs = serde_json::from_str(GLM4_9B_CHAT_CONFIG).expect("9B config parses");
    // transformers' GlmConfig reads the missing key as 0.5; mlx-lm's `glm`
    // module rotates the whole head here instead.
    assert_eq!(args.partial_rotary_factor, 0.5);
    assert_eq!(args.rope_dims(), 64);
    assert!(args.attention_bias);
    assert_eq!(args.tie_word_embeddings, Some(false));
    assert_eq!(args.rms_norm_eps, 1.5625e-07);
    assert_eq!(args.eos_token_ids().unwrap(), vec![151329, 151336, 151338]);
    args.validate().expect("9B config is supported");
}

#[test]
fn glm_edge_config_rotates_the_whole_head_and_ties_the_head() {
    let args: ModelArgs = serde_json::from_str(GLM_EDGE_1_5B_CONFIG).expect("edge config parses");
    assert_eq!(args.partial_rotary_factor, 1.0);
    assert_eq!(args.rope_dims(), 128);
    assert_eq!(args.tie_word_embeddings, Some(true));
    assert_eq!(args.rms_norm_eps, 1e-5);
    assert_eq!(args.eos_token_ids().unwrap(), vec![59246, 59253, 59255]);
    args.validate().expect("edge config is supported");
}

#[test]
fn missing_keys_take_the_transformers_glm_config_defaults() {
    let args = parse(json!({
        "model_type": "glm",
        "hidden_size": 4096,
        "num_hidden_layers": 40,
        "intermediate_size": 13696,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "vocab_size": 151552
    }))
    .unwrap();
    assert_eq!(args.head_dim, 128);
    assert_eq!(args.partial_rotary_factor, 0.5);
    assert_eq!(args.rope_theta, 10000.0);
    assert_eq!(args.rms_norm_eps, 1.5625e-07);
    assert!(args.attention_bias);
    // Kept distinct from an explicit `false`: mlx-lm defaults the tying to
    // `true`, so an absent field may only be resolved against the weights.
    assert_eq!(args.tie_word_embeddings, None);
    assert_eq!(args.eos_token_ids().unwrap(), vec![151329, 151336, 151338]);
}

#[test]
fn transformers_5_rope_parameters_are_lifted() {
    let args = parse(minimal(json!({
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 50000.0,
            "partial_rotary_factor": 1.0
        }
    })))
    .unwrap();
    assert_eq!(args.rope_theta, 50000.0);
    assert_eq!(args.partial_rotary_factor, 1.0);
    assert_eq!(args.rope_dims(), 4);
    args.validate().unwrap();

    // `rope_parameters` without the factor keeps the 0.5 default.
    let args = parse(minimal(json!({
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}
    })))
    .unwrap();
    assert_eq!(args.rope_dims(), 2);
}

#[test]
fn single_integer_eos_is_read() {
    let args = parse(minimal(json!({"eos_token_id": 7}))).unwrap();
    assert_eq!(args.eos_token_ids().unwrap(), vec![7]);
    // An empty list falls back to the GlmConfig default instead of leaving
    // generation with no stop token. This is mlxcel's choice: transformers'
    // GlmConfig fills in the default only when `eos_token_id` is absent or
    // null, and keeps an explicit `[]`.
    let args = parse(minimal(json!({"eos_token_id": []}))).unwrap();
    assert_eq!(args.eos_token_ids().unwrap(), vec![151329, 151336, 151338]);
}

#[test]
fn unsupported_configs_are_refused() {
    let refused = |extra: Value, needle: &str| {
        let err = parse(minimal(extra.clone()))
            .unwrap()
            .validate()
            .expect_err(&format!("{extra} must be refused"));
        assert!(err.contains(needle), "{extra}: {err}");
    };
    // Rotary factor boundaries: 0, above 1, and one that leaves an odd
    // number of rotary dimensions (0.75 * 4 = 3) or none (0.1 * 4 = 0).
    refused(json!({"partial_rotary_factor": 0.0}), "(0, 1]");
    refused(json!({"partial_rotary_factor": 1.5}), "(0, 1]");
    refused(json!({"partial_rotary_factor": -0.5}), "(0, 1]");
    refused(json!({"partial_rotary_factor": 0.75}), "positive even");
    refused(json!({"partial_rotary_factor": 0.1}), "positive even");
    // Head counts.
    refused(json!({"num_key_value_heads": 0}), "must be positive");
    refused(json!({"num_attention_heads": 0}), "must be positive");
    refused(
        json!({"num_attention_heads": 3, "num_key_value_heads": 2}),
        "not a multiple",
    );
    // Scaled RoPE is not implemented, so it is not run unscaled.
    refused(
        json!({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}),
        "`linear`",
    );
    refused(
        json!({"rope_scaling": {"type": "yarn", "factor": 4.0}}),
        "`yarn`",
    );
    // A negative or out-of-range eos id can never be matched.
    refused(json!({"eos_token_id": [-1]}), "eos_token_id");
    refused(json!({"eos_token_id": 4294967296u64}), "eos_token_id");

    // The accepted edges.
    for extra in [
        json!({"partial_rotary_factor": 1.0}),
        json!({"partial_rotary_factor": 0.5}),
        json!({"rope_scaling": null}),
        json!({"rope_scaling": {"rope_type": "default"}}),
        json!({"num_attention_heads": 2, "num_key_value_heads": 2}),
    ] {
        parse(minimal(extra.clone()))
            .unwrap()
            .validate()
            .unwrap_or_else(|e| panic!("{extra} must be accepted: {e}"));
    }
}

// ---------------------------------------------------------------------------
// Forward against an f64 reference of transformers' GlmForCausalLM.

const H: usize = 8;
const NH: usize = 2;
const NKV: usize = 1;
const HD: usize = 4;
const I: usize = 16;
const V: usize = 32;
const LAYERS: usize = 2;
const EPS: f64 = 1e-5;
const THETA: f64 = 10000.0;

/// Weights as row-major f64 tables, kept beside the MLX copies.
struct Tables {
    map: std::collections::HashMap<String, (Vec<f64>, Vec<i32>)>,
    phase: usize,
}

impl Tables {
    fn add(&mut self, name: String, shape: &[usize], base: f64, amplitude: f64) {
        self.phase += 7;
        let len: usize = shape.iter().product();
        let data = (0..len)
            .map(|i| base + ((i + self.phase) as f64 * 0.731).sin() * amplitude)
            .map(|v| v as f32 as f64)
            .collect();
        let shape = shape.iter().map(|&d| d as i32).collect();
        self.map.insert(name, (data, shape));
    }

    fn get(&self, name: &str) -> &[f64] {
        &self.map[name].0
    }

    fn weight_map(&self) -> WeightMap {
        let mut weights = WeightMap::new();
        for (name, (data, shape)) in &self.map {
            let data: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            weights.insert(name.clone(), mlxcel_core::from_slice_f32(&data, shape));
        }
        weights
    }
}

fn tables() -> Tables {
    let mut t = Tables {
        map: Default::default(),
        phase: 1,
    };
    t.add("model.embed_tokens.weight".into(), &[V, H], 0.0, 0.5);
    t.add("model.norm.weight".into(), &[H], 0.9, 0.2);
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        t.add(format!("{p}.input_layernorm.weight"), &[H], 0.9, 0.2);
        t.add(
            format!("{p}.post_attention_layernorm.weight"),
            &[H],
            0.9,
            0.2,
        );
        let a = format!("{p}.self_attn");
        t.add(format!("{a}.q_proj.weight"), &[NH * HD, H], 0.0, 0.4);
        t.add(format!("{a}.q_proj.bias"), &[NH * HD], 0.0, 0.3);
        t.add(format!("{a}.k_proj.weight"), &[NKV * HD, H], 0.0, 0.4);
        t.add(format!("{a}.k_proj.bias"), &[NKV * HD], 0.0, 0.3);
        t.add(format!("{a}.v_proj.weight"), &[NKV * HD, H], 0.0, 0.4);
        t.add(format!("{a}.v_proj.bias"), &[NKV * HD], 0.0, 0.3);
        t.add(format!("{a}.o_proj.weight"), &[H, NH * HD], 0.0, 0.4);
        t.add(
            format!("{p}.mlp.gate_up_proj.weight"),
            &[2 * I, H],
            0.0,
            0.3,
        );
        t.add(format!("{p}.mlp.down_proj.weight"), &[H, I], 0.0, 0.3);
    }
    t
}

fn rms_norm(x: &[f64], w: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms + EPS).sqrt();
    x.iter().zip(w).map(|(v, g)| v * r * g).collect()
}

fn linear(w: &[f64], b: Option<&[f64]>, x: &[f64]) -> Vec<f64> {
    let out = w.len() / x.len();
    (0..out)
        .map(|o| {
            let dot: f64 = (0..x.len()).map(|i| w[o * x.len() + i] * x[i]).sum();
            dot + b.map_or(0.0, |b| b[o])
        })
        .collect()
}

/// transformers' `apply_rotary_pos_emb` for GLM: the leading `rot` dims of a
/// head rotate as interleaved pairs, the rest pass through.
fn rope(head: &mut [f64], pos: usize, rot: usize) {
    for i in 0..rot / 2 {
        let freq = THETA.powf(-((2 * i) as f64) / rot as f64);
        let (s, c) = (pos as f64 * freq).sin_cos();
        let (x0, x1) = (head[2 * i], head[2 * i + 1]);
        head[2 * i] = x0 * c - x1 * s;
        head[2 * i + 1] = x1 * c + x0 * s;
    }
}

fn reference_logits(t: &Tables, tokens: &[i32], rot: usize) -> Vec<Vec<f64>> {
    let emb = t.get("model.embed_tokens.weight");
    let mut hs: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&tok| emb[tok as usize * H..(tok as usize + 1) * H].to_vec())
        .collect();
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        let a = format!("{p}.self_attn");
        let w = |n: &str| t.get(&format!("{a}.{n}"));
        let mut qs = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for (pos, h) in hs.iter().enumerate() {
            let x = rms_norm(h, t.get(&format!("{p}.input_layernorm.weight")));
            let mut q = linear(w("q_proj.weight"), Some(w("q_proj.bias")), &x);
            let mut k = linear(w("k_proj.weight"), Some(w("k_proj.bias")), &x);
            for head in q.chunks_mut(HD) {
                rope(head, pos, rot);
            }
            for head in k.chunks_mut(HD) {
                rope(head, pos, rot);
            }
            qs.push(q);
            ks.push(k);
            vs.push(linear(w("v_proj.weight"), Some(w("v_proj.bias")), &x));
        }
        for (pos, h) in hs.iter_mut().enumerate() {
            let mut attn = vec![0.0; NH * HD];
            for head in 0..NH {
                let kvh = head / (NH / NKV);
                let q = &qs[pos][head * HD..(head + 1) * HD];
                let scores: Vec<f64> = (0..=pos)
                    .map(|j| {
                        let k = &ks[j][kvh * HD..(kvh + 1) * HD];
                        q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (HD as f64).sqrt()
                    })
                    .collect();
                let m = scores.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for (j, ej) in e.iter().enumerate() {
                    for d in 0..HD {
                        attn[head * HD + d] += ej / z * vs[j][kvh * HD + d];
                    }
                }
            }
            let o = linear(w("o_proj.weight"), None, &attn);
            for (hv, ov) in h.iter_mut().zip(&o) {
                *hv += ov;
            }
            let x = rms_norm(h, t.get(&format!("{p}.post_attention_layernorm.weight")));
            let gu = linear(t.get(&format!("{p}.mlp.gate_up_proj.weight")), None, &x);
            let act: Vec<f64> = (0..I)
                .map(|i| {
                    let g = gu[i];
                    g / (1.0 + (-g).exp()) * gu[I + i]
                })
                .collect();
            let d = linear(t.get(&format!("{p}.mlp.down_proj.weight")), None, &act);
            for (hv, dv) in h.iter_mut().zip(&d) {
                *hv += dv;
            }
        }
    }
    // Untied when the tables carry an `lm_head`, tied to the embedding
    // otherwise.
    let head = t
        .map
        .get("lm_head.weight")
        .map_or(emb, |(data, _)| data.as_slice());
    hs.iter()
        .map(|h| linear(head, None, &rms_norm(h, t.get("model.norm.weight"))))
        .collect()
}

fn tiny_args(extra: Value) -> ModelArgs {
    let mut config = minimal(json!({
        "num_hidden_layers": LAYERS,
        "rms_norm_eps": EPS,
        "tie_word_embeddings": true,
        "attention_bias": true
    }));
    for (k, v) in extra.as_object().unwrap() {
        config[k] = v.clone();
    }
    parse(config).unwrap()
}

fn mlxcel_logits(model: &GlmModel, tokens: &[i32]) -> Vec<Vec<f64>> {
    let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
    let mut caches = model.make_caches();
    let logits = model.forward(&input, &mut caches, None);
    let flat = mlxcel_core::utils::array_to_vec_f32(&mlxcel_core::astype(
        &logits,
        mlxcel_core::dtype::FLOAT32,
    ));
    assert_eq!(flat.len(), tokens.len() * V);
    flat.chunks(V)
        .map(|row| row.iter().map(|&v| v as f64).collect())
        .collect()
}

fn max_abs_diff(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn forward_matches_the_transformers_reference_with_the_default_half_rotation() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let t = tables();
    // No `partial_rotary_factor` in the config: 0.5, so 2 of 4 dims rotate.
    let args = tiny_args(json!({}));
    assert_eq!(args.rope_dims(), 2);
    let model = GlmModel::from_weights(&t.weight_map(), &args).expect("tiny GLM builds");
    assert!(
        model.lm_head.is_none(),
        "tied config keeps no separate head"
    );

    let tokens = [3, 17, 5, 29, 11, 0];
    let got = mlxcel_logits(&model, &tokens);
    let half = reference_logits(&t, &tokens, 2);
    let full = reference_logits(&t, &tokens, HD);
    let err = max_abs_diff(&got, &half);
    assert!(err < 1e-4, "max |mlxcel - reference| = {err}");
    // The reference separates the two readings: a full-head rotation (what
    // mlx-lm does for the 9B) would be far outside the tolerance.
    let gap = max_abs_diff(&half, &full);
    assert!(gap > 1e-2, "half vs full rotation differ by only {gap}");

    // Incremental decode after a prefill gives the same last-row logits.
    let mut caches = model.make_caches();
    let prefix = mlxcel_core::from_slice_i32(&tokens[..5], &[1, 5]);
    let _ = model.forward(&prefix, &mut caches, None);
    let step = mlxcel_core::from_slice_i32(&tokens[5..], &[1, 1]);
    let last = mlxcel_core::utils::array_to_vec_f32(&mlxcel_core::astype(
        &model.forward(&step, &mut caches, None),
        mlxcel_core::dtype::FLOAT32,
    ));
    let last: Vec<f64> = last.iter().map(|&v| v as f64).collect();
    let err = max_abs_diff(&[last], &half[5..]);
    assert!(err < 1e-4, "decode step vs reference: {err}");
}

#[test]
fn forward_matches_the_reference_with_a_full_rotation_and_untied_head() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut t = tables();
    // An untied head with its own values, so a model that projected through
    // the embedding instead would miss the reference.
    t.add("lm_head.weight".into(), &[V, H], 0.0, 0.5);
    let args = tiny_args(json!({"partial_rotary_factor": 1.0, "tie_word_embeddings": false}));
    assert_eq!(args.rope_dims(), HD);
    let model = GlmModel::from_weights(&t.weight_map(), &args).expect("tiny GLM builds");
    assert!(model.lm_head.is_some());

    let tokens = [3, 17, 5, 29, 11, 0];
    let untied = reference_logits(&t, &tokens, HD);
    let head = t.map.remove("lm_head.weight").unwrap();
    let through_embedding = reference_logits(&t, &tokens, HD);
    t.map.insert("lm_head.weight".into(), head);
    let gap = max_abs_diff(&untied, &through_embedding);
    assert!(gap > 1e-2, "lm_head vs embedding head differ by only {gap}");

    // A single token: position 0, no rotation at all (the 1-row boundary).
    for tokens in [&[9][..], &[3, 17, 5, 29, 11, 0][..]] {
        let got = mlxcel_logits(&model, tokens);
        let err = max_abs_diff(&got, &reference_logits(&t, tokens, HD));
        assert!(err < 1e-4, "{tokens:?}: max |mlxcel - reference| = {err}");
    }
}

#[test]
fn missing_post_attention_norm_or_lm_head_is_reported_by_name() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let t = tables();
    let mut weights = t.weight_map();
    weights.remove("model.layers.1.post_attention_layernorm.weight");
    let err = GlmModel::from_weights(&weights, &tiny_args(json!({})))
        .err()
        .expect("missing norm is an error");
    assert!(
        err.contains("model.layers.1.post_attention_layernorm.weight"),
        "{err}"
    );

    let err = GlmModel::from_weights(
        &t.weight_map(),
        &tiny_args(json!({"tie_word_embeddings": false})),
    )
    .err()
    .expect("untied config without lm_head is an error");
    assert!(err.contains("lm_head"), "{err}");
}

/// Issue #3783 item 1: an MLX export that omits `tie_word_embeddings` and
/// drops `lm_head` must load, using the tied embedding, because mlx-lm's
/// default is tied while transformers' is untied.
#[test]
fn absent_tie_word_embeddings_uses_the_tied_embedding_when_lm_head_is_missing() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let t = tables();
    let tokens = [0i32, 3, 7];

    // `tiny_args` sets the field; drop it to model the MLX export.
    let mut config = minimal(json!({
        "num_hidden_layers": LAYERS,
        "rms_norm_eps": EPS,
        "attention_bias": true
    }));
    config
        .as_object_mut()
        .unwrap()
        .remove("tie_word_embeddings");
    let args = parse(config.clone()).unwrap();
    assert_eq!(args.tie_word_embeddings, None, "the field must be absent");

    // `tables()` has no `lm_head.weight`, so this is the failing case on main.
    let model = GlmModel::from_weights(&t.weight_map(), &args)
        .expect("an absent field with no lm_head must tie the embedding");
    assert!(model.lm_head.is_none());

    // The tied head is the embedding matrix, so the logits match the tied
    // reference forward exactly rather than only approximately.
    let tied_args = tiny_args(json!({}));
    let tied = GlmModel::from_weights(&t.weight_map(), &tied_args).expect("tied model");
    let got = mlxcel_logits(&model, &tokens);
    let want = mlxcel_logits(&tied, &tokens);
    assert!(
        max_abs_diff(&got, &want) == 0.0,
        "tied forward must be byte-identical: {}",
        max_abs_diff(&got, &want)
    );
    assert_eq!(got.len(), tokens.len());
}

/// Issue #3783 item 1: an absent field does not override a real `lm_head`,
/// and an explicit `false` still demands one.
#[test]
fn lm_head_wins_over_an_absent_field_and_false_still_demands_it() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut t = tables();
    // `lm_head` of shape [V, H], distinct from the embedding.
    t.add("lm_head.weight".into(), &[V, H], 0.25, 0.4);

    let mut config = minimal(json!({
        "num_hidden_layers": LAYERS,
        "rms_norm_eps": EPS,
        "attention_bias": true
    }));
    config
        .as_object_mut()
        .unwrap()
        .remove("tie_word_embeddings");
    let absent = parse(config).unwrap();
    let model = GlmModel::from_weights(&t.weight_map(), &absent)
        .expect("an absent field with lm_head present loads");
    assert!(
        model.lm_head.is_some(),
        "a present lm_head must be used when the field is absent"
    );

    // An explicit `false` without `lm_head.weight` is still an error.
    let mut weights = t.weight_map();
    weights.remove("lm_head.weight");
    let err = GlmModel::from_weights(&weights, &tiny_args(json!({"tie_word_embeddings": false})))
        .err()
        .expect("explicit false without lm_head must fail");
    assert!(err.contains("lm_head"), "{err}");
}

#[test]
fn glm_edge_v_config_parses_as_the_text_decoder() {
    let args: ModelArgs = serde_json::from_str(GLM_EDGE_V_2B_CONFIG).expect("edge-v config parses");
    assert!(args.has_vision_tower());
    // The text decoder is GLM-Edge's: whole-head rotation, tied head.
    assert_eq!(args.rope_dims(), 128);
    assert_eq!(args.tie_word_embeddings, Some(true));
    assert_eq!(args.eos_token_ids().unwrap(), vec![59246, 59253, 59255]);
    args.validate()
        .expect("a vision_config does not refuse the text decoder");

    // `null` and `{}` declare no tower, as in `detection::has_vision_config`.
    for vision_config in [Value::Null, json!({})] {
        let args = parse(minimal(json!({ "vision_config": vision_config }))).unwrap();
        assert!(!args.has_vision_tower(), "{:?}", args.vision_config);
    }
    assert!(!parse(minimal(json!({}))).unwrap().has_vision_tower());
}

/// A GLM-Edge-V-shaped checkpoint directory (the tiny decoder plus tensors
/// under the real tower's names) is detected as `glm` and loads through
/// `GlmModel::load` as the text decoder: the tower tensors reach the weight
/// map, are counted as ignored, and leave the logits exactly as they are
/// without them.
#[test]
fn glm_edge_v_vision_tower_weights_are_ignored_on_load() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let t = tables();
    let mut tensors: Vec<(String, Vec<i32>, Vec<f32>)> = t
        .map
        .iter()
        .map(|(name, (data, shape))| {
            let data = data.iter().map(|&v| v as f32).collect();
            (name.clone(), shape.clone(), data)
        })
        .collect();
    let tower = [
        (
            "model.vision.vit.model.vision_model.embeddings.patch_embedding.weight",
            vec![6, 3, 2, 2],
        ),
        (
            "model.vision.adapter.linear_proj.linear_proj.weight",
            vec![H as i32, 6],
        ),
        ("model.vision.adapter.boi", vec![1, 1, H as i32]),
    ];
    for (name, shape) in &tower {
        let len = shape.iter().product::<i32>() as usize;
        tensors.push((name.to_string(), shape.clone(), vec![0.25; len]));
    }

    let mut config = minimal(json!({
        "num_hidden_layers": LAYERS,
        "rms_norm_eps": EPS,
        "tie_word_embeddings": true,
        "attention_bias": true,
        "architectures": ["GlmForCausalLM"],
        "boi_token_id": 30,
        "eoi_token_id": 31
    }));
    let edge_v: Value = serde_json::from_str(GLM_EDGE_V_2B_CONFIG).unwrap();
    config["vision_config"] = edge_v["vision_config"].clone();

    let dir = crate::models::embedding_test_support::temp_dir("glm_edge_v");
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    crate::models::embedding_test_support::write_f32_safetensors(
        &dir.join("model.safetensors"),
        &tensors,
    );

    assert_eq!(
        crate::models::detection::get_model_type(&dir).unwrap(),
        crate::models::ModelType::Glm
    );
    let weights = crate::models::load_text_weights(&dir, None).unwrap();
    assert_eq!(
        super::ignored_vision_tower_tensors(&weights),
        tower.len(),
        "the tower tensors are in the loaded map, unread by the decoder"
    );
    drop(weights);

    let (model, args) = GlmModel::load(&dir).expect("edge-v checkpoint loads text-only");
    assert!(args.has_vision_tower());
    let tokens = [3, 17, 5, 29, 11, 0];
    let err = max_abs_diff(
        &mlxcel_logits(&model, &tokens),
        &reference_logits(&t, &tokens, 2),
    );
    assert!(err < 1e-4, "max |mlxcel - reference| = {err}");

    std::fs::remove_dir_all(&dir).unwrap();
}
