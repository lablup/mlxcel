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

//! Ricursive (Ripple) tests: the block numerics against hand computations, the
//! whole tiny model against a host-side f32 replay of the reference forward,
//! cached prefill and decode across the sliding window, config validation and
//! the shared last-row and native-batch contracts.

use super::{ModelArgs, RicursiveModel, RicursiveRope, RicursiveWrapper, value_residual_lerp};
use crate::models::deepseek_v4::moe::limited_swiglu_f32_silu;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::last_row_logits_harness::last_row_case;
use crate::models::pooled_model::Pooled;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use safetensors::Dtype as SafeDtype;
use safetensors::tensor::TensorView;
use std::collections::BTreeMap;

const HIDDEN: usize = 8;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 4;
const INTER: usize = 16;
const VOCAB: usize = 16;
const WINDOW: usize = 4;
const LAYER_TYPES: [&str; 3] = ["sliding_attention", "full_attention", "sliding_attention"];

fn values(x: &MlxArray) -> Vec<f32> {
    let x = mlxcel_core::astype(x, dtype::FLOAT32);
    mlxcel_core::eval(&x);
    mlxcel_core::utils::array_to_vec_f32(&x)
}

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

fn config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "ricursive",
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYER_TYPES.len(),
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "intermediate_size": INTER,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window": WINDOW,
        "layer_types": LAYER_TYPES,
        "use_gated_attention": true,
        "gate_full_precision": true,
        "use_valres": true,
        "ffn_clamp_threshold": 0.2,
        "embed_scale": 2.0,
        "tie_word_embeddings": false,
        "eos_token_id": [14, 15],
        "hidden_act": "silu"
    })
}

fn args_from(value: serde_json::Value) -> ModelArgs {
    serde_json::from_value(value).unwrap()
}

fn args() -> ModelArgs {
    args_from(config())
}

/// Host copies of the tiny checkpoint, `name -> (values, shape)`.
type HostWeights = BTreeMap<String, (Vec<f32>, Vec<usize>)>;

fn patterned(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 37 + seed * 17) % 101) as f32 - 50.0) * scale)
        .collect()
}

/// Nonzero weights everywhere and norm weights away from 1, so taking `h0`
/// after a norm or skipping a norm's weight changes the logits. The two
/// sliding layers' `value_res_lambda` blend below and above 0.5.
fn host_weights(layers: usize) -> HostWeights {
    let mut w = HostWeights::new();
    let mut seed = 0;
    let mut put = |w: &mut HostWeights, name: String, shape: Vec<usize>, kind: &str| {
        seed += 1;
        let len = shape.iter().product();
        let data = match kind {
            "norm" => patterned(len, seed, 0.006)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect(),
            _ => patterned(len, seed, 0.004),
        };
        w.insert(name, (data, shape));
    };
    put(
        &mut w,
        "model.embed_tokens.weight".into(),
        vec![VOCAB, HIDDEN],
        "w",
    );
    put(&mut w, "lm_head.weight".into(), vec![VOCAB, HIDDEN], "w");
    put(&mut w, "model.norm.weight".into(), vec![HIDDEN], "norm");
    for layer in 0..layers {
        let p = format!("model.layers.{layer}");
        for (name, shape) in [
            ("self_attn.q_proj", vec![HEADS * HEAD_DIM, HIDDEN]),
            ("self_attn.k_proj", vec![KV_HEADS * HEAD_DIM, HIDDEN]),
            ("self_attn.v_proj", vec![KV_HEADS * HEAD_DIM, HIDDEN]),
            ("self_attn.o_proj", vec![HIDDEN, HEADS * HEAD_DIM]),
            ("self_attn.g_proj", vec![HEADS * HEAD_DIM, HIDDEN]),
            ("mlp.gate_proj", vec![INTER, HIDDEN]),
            ("mlp.up_proj", vec![INTER, HIDDEN]),
            ("mlp.down_proj", vec![HIDDEN, INTER]),
        ] {
            put(&mut w, format!("{p}.{name}.weight"), shape, "w");
        }
        for name in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            put(&mut w, format!("{p}.{name}.weight"), vec![HIDDEN], "norm");
        }
        for name in ["q_norm", "k_norm"] {
            put(
                &mut w,
                format!("{p}.self_attn.{name}.weight"),
                vec![HEAD_DIM],
                "norm",
            );
        }
        let lambda = [-1.1, 0.9, 0.3][layer % 3];
        w.insert(
            format!("{p}.self_attn.value_res_lambda"),
            (vec![lambda], vec![1]),
        );
    }
    // Spread the embedding rows so the residual stream differs per token.
    let embed = &mut w.get_mut("model.embed_tokens.weight").unwrap().0;
    for (i, v) in embed.iter_mut().enumerate() {
        *v *= 1.0 + (i / HIDDEN) as f32;
    }
    w
}

fn weight_map(host: &HostWeights) -> WeightMap {
    let mut map = WeightMap::new();
    for (name, (data, shape)) in host {
        let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
        map.insert(name.clone(), mlxcel_core::from_slice_f32(data, &shape));
    }
    map
}

fn tiny_model() -> RicursiveModel {
    RicursiveModel::from_weights(&weight_map(&host_weights(LAYER_TYPES.len())), &args()).unwrap()
}

pub(crate) fn tiny_wrapper() -> RicursiveWrapper {
    RicursiveWrapper::new(tiny_model())
}

// Host replay of the reference forward (mlx-vlm `ricursive/language.py`) in
// f32, where every rounding to the activation dtype is the identity.

fn linear(w: &(Vec<f32>, Vec<usize>), x: &[f32]) -> Vec<f32> {
    let (data, shape) = w;
    let (out, inp) = (shape[0], shape[1]);
    assert_eq!(x.len(), inp);
    (0..out)
        .map(|o| (0..inp).map(|i| data[o * inp + i] * x[i]).sum())
        .collect()
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (mean + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * r * w).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rope(x: &[f32], pos: usize) -> Vec<f32> {
    let half = x.len() / 2;
    let mut out = x.to_vec();
    for i in 0..half {
        let inv = 1.0 / 10000f64.powf((2 * i) as f64 / x.len() as f64);
        let theta = pos as f64 * inv;
        let (s, c) = (theta.sin() as f32, theta.cos() as f32);
        out[i] = x[i] * c - x[i + half] * s;
        out[i + half] = x[i + half] * c + x[i] * s;
    }
    out
}

/// `[position][vocab]` logits of one full forward over `tokens`.
fn reference_logits(w: &HostWeights, args: &ModelArgs, tokens: &[i32]) -> Vec<Vec<f32>> {
    let get = |name: &str| w.get(name).unwrap_or_else(|| panic!("{name}"));
    let eps = args.rms_norm_eps;
    let embed = get("model.embed_tokens.weight");
    let scale = args.embed_scale.unwrap_or(1.0) as f32;
    let h0: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&t| {
            let row = t as usize * HIDDEN;
            embed.0[row..row + HIDDEN]
                .iter()
                .map(|v| v * scale)
                .collect()
        })
        .collect();
    let mut xs = h0.clone();
    let n = tokens.len();
    let group = HEADS / KV_HEADS;
    for layer in 0..args.num_hidden_layers {
        let p = format!("model.layers.{layer}");
        let norm = |name: &str, x: &[f32]| rms(x, &get(&format!("{p}.{name}.weight")).0, eps);
        let sliding = args.is_sliding(layer);
        let xn: Vec<Vec<f32>> = xs.iter().map(|x| norm("input_layernorm", x)).collect();
        let blend = sigmoid(get(&format!("{p}.self_attn.value_res_lambda")).0[0]);
        let per_head = |proj: &str, norm_name: &str, x: &[f32], heads: usize, pos: usize| {
            let flat = linear(get(&format!("{p}.self_attn.{proj}.weight")), x);
            (0..heads)
                .map(|h| {
                    let head = &flat[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                    let head = if norm_name.is_empty() {
                        head.to_vec()
                    } else {
                        rms(
                            head,
                            &get(&format!("{p}.self_attn.{norm_name}.weight")).0,
                            eps,
                        )
                    };
                    if sliding && !norm_name.is_empty() {
                        rope(&head, pos)
                    } else {
                        head
                    }
                })
                .collect::<Vec<_>>()
        };
        let q: Vec<_> = (0..n)
            .map(|t| per_head("q_proj", "q_norm", &xn[t], HEADS, t))
            .collect();
        let k: Vec<_> = (0..n)
            .map(|t| per_head("k_proj", "k_norm", &xn[t], KV_HEADS, t))
            .collect();
        let v: Vec<_> = (0..n)
            .map(|t| {
                let mixed: Vec<f32> = h0[t]
                    .iter()
                    .zip(&xn[t])
                    .map(|(seed, end)| seed + blend * (end - seed))
                    .collect();
                per_head("v_proj", "", &mixed, KV_HEADS, t)
            })
            .collect();
        for t in 0..n {
            let mut out: Vec<f32> = Vec::with_capacity(HEADS * HEAD_DIM);
            for (h, q_head) in q[t].iter().enumerate() {
                let kh = h / group;
                let keys: Vec<usize> = (0..=t)
                    .filter(|&s| !sliding || args.sliding_window.is_none_or(|win| t - s < win))
                    .collect();
                let scores: Vec<f32> = keys
                    .iter()
                    .map(|&s| {
                        let dot: f32 = q_head.iter().zip(&k[s][kh]).map(|(a, b)| a * b).sum();
                        dot / (HEAD_DIM as f32).sqrt()
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f32::MIN, f32::max);
                let exp: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f32 = exp.iter().sum();
                let mut head_out = [0.0f32; HEAD_DIM];
                for (&s, e) in keys.iter().zip(&exp) {
                    for (acc, value) in head_out.iter_mut().zip(&v[s][kh]) {
                        *acc += e / total * value;
                    }
                }
                out.extend(head_out);
            }
            let gate = linear(get(&format!("{p}.self_attn.g_proj.weight")), &xn[t]);
            let gated: Vec<f32> = out
                .iter()
                .zip(&gate)
                .map(|(o, g)| o * sigmoid(*g))
                .collect();
            let attn = linear(get(&format!("{p}.self_attn.o_proj.weight")), &gated);
            let attn = norm("post_attention_layernorm", &attn);
            let x: Vec<f32> = xs[t].iter().zip(&attn).map(|(a, b)| a + b).collect();
            let m = norm("pre_feedforward_layernorm", &x);
            let limit = args.clamp_threshold();
            let g = linear(get(&format!("{p}.mlp.gate_proj.weight")), &m);
            let u = linear(get(&format!("{p}.mlp.up_proj.weight")), &m);
            let act: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(&g, &u)| {
                    let (g, u) = match limit {
                        Some(l) => (g.min(l), u.clamp(-l, l)),
                        None => (g, u),
                    };
                    g * sigmoid(g) * u
                })
                .collect();
            let down = linear(get(&format!("{p}.mlp.down_proj.weight")), &act);
            let down = norm("post_feedforward_layernorm", &down);
            xs[t] = x.iter().zip(&down).map(|(a, b)| a + b).collect();
        }
    }
    xs.iter()
        .map(|x| {
            linear(
                get("lm_head.weight"),
                &rms(x, &get("model.norm.weight").0, eps),
            )
        })
        .collect()
}

fn assert_rows_close(actual: &[f32], expected: &[Vec<f32>], tol: f32, what: &str) {
    let flat: Vec<f32> = expected.iter().flatten().copied().collect();
    assert_eq!(actual.len(), flat.len(), "{what}: logit count");
    let worst = actual
        .iter()
        .zip(&flat)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(worst <= tol, "{what}: max logit error {worst}");
}

const PROMPT: [i32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 7];

/// The whole tiny model, one prefill longer than the window, against the
/// host replay. This pins `h0` as the scaled embedding before the first norm,
/// RoPE on sliding layers only, the window, the gate, the clamp and the four
/// norms.
#[test]
fn full_forward_matches_the_reference_replay() {
    let _guard = mlx_test_guard();
    let host = host_weights(LAYER_TYPES.len());
    let expected = reference_logits(&host, &args(), &PROMPT);
    let model = tiny_wrapper();
    let mut caches = model.make_caches();
    let logits = model.forward(&ids(&PROMPT), &mut caches, None);
    assert_eq!(
        mlxcel_core::array_shape(&logits),
        vec![1, PROMPT.len() as i32, VOCAB as i32]
    );
    assert_rows_close(&values(&logits), &expected, 1e-4, "single prefill");
}

/// The replay itself must be sensitive to what the test claims it pins:
/// taking `h0` after the first `input_layernorm`, or rotating the full
/// layer, moves the logits well beyond the comparison tolerance.
#[test]
fn reference_replay_separates_the_value_residual_source_and_the_rope_layers() {
    let host = host_weights(LAYER_TYPES.len());
    let base = reference_logits(&host, &args(), &PROMPT);
    let max_diff = |a: &[Vec<f32>], b: &[Vec<f32>]| {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    // Every layer rotating: the full layer is no longer NoPE.
    let mut all_sliding = config();
    all_sliding["layer_types"] = serde_json::json!([
        "sliding_attention",
        "sliding_attention",
        "sliding_attention"
    ]);
    all_sliding["sliding_window"] = serde_json::json!(64);
    let mut wide = config();
    wide["sliding_window"] = serde_json::json!(64);
    let rotated = reference_logits(&host, &args_from(all_sliding), &PROMPT);
    let unrotated = reference_logits(&host, &args_from(wide), &PROMPT);
    assert!(max_diff(&rotated, &unrotated) > 1e-3);
    // No value residual at all (blend 1 everywhere) stands in for `h0`
    // taken after the norm on layer 0, where `lerp(norm(h0), norm(h0), b)`
    // is `norm(h0)`.
    let mut no_residual = host.clone();
    for layer in 0..LAYER_TYPES.len() {
        no_residual
            .get_mut(&format!("model.layers.{layer}.self_attn.value_res_lambda"))
            .unwrap()
            .0[0] = 40.0;
    }
    let plain = reference_logits(&no_residual, &args(), &PROMPT);
    assert!(max_diff(&base, &plain) > 1e-3);
}

/// One prefill equals a chunked prefill (pieces of 3, 5 and 3) and equals a
/// 3-token prefill followed by single-token decode, across the 4-token
/// window, row by row.
#[test]
fn full_prefill_matches_chunked_prefill_and_decode_across_the_window() {
    let _guard = mlx_test_guard();
    let full_model = tiny_wrapper();
    let mut caches = full_model.make_caches();
    let full = values(&full_model.forward(&ids(&PROMPT), &mut caches, None));

    let chunked_model = tiny_wrapper();
    let mut caches = chunked_model.make_caches();
    let mut chunked = Vec::new();
    for piece in [&PROMPT[..3], &PROMPT[3..8], &PROMPT[8..]] {
        chunked.extend(values(&chunked_model.forward(
            &ids(piece),
            &mut caches,
            None,
        )));
    }

    let decode_model = tiny_wrapper();
    let mut caches = decode_model.make_caches();
    let mut decoded = values(&decode_model.forward(&ids(&PROMPT[..3]), &mut caches, None));
    for &token in &PROMPT[3..] {
        decoded.extend(values(&decode_model.forward(
            &ids(&[token]),
            &mut caches,
            None,
        )));
    }
    let rows: Vec<Vec<f32>> = full.chunks(VOCAB).map(<[f32]>::to_vec).collect();
    assert_rows_close(&chunked, &rows, 1e-5, "chunked prefill");
    assert_rows_close(&decoded, &rows, 1e-5, "prefill then decode");

    // The sliding layers keep a ring of the window; the full layer grows.
    let model = decode_model.model();
    let kinds = model.layer_kinds();
    assert_eq!(
        kinds,
        vec![
            mlxcel_core::cache::LayerStateKind::sliding(WINDOW as i32),
            mlxcel_core::cache::LayerStateKind::Full,
            mlxcel_core::cache::LayerStateKind::sliding(WINDOW as i32),
        ]
    );
}

/// One wrapper reused across requests: after a long prompt that wraps the
/// sliding rings and grows the full layer, `make_caches` (and
/// `reset_runtime_state`) must clear the fallback state, so a following
/// prompt shorter than the window gives the same logits as a fresh wrapper.
#[test]
fn make_caches_resets_state_for_a_short_follow_up_prompt() {
    let _guard = mlx_test_guard();
    let short = [8, 2, 6];
    let fresh = tiny_wrapper();
    let mut caches = fresh.make_caches();
    let expected = values(&fresh.forward(&ids(&short), &mut caches, None));
    let expected: Vec<Vec<f32>> = expected.chunks(VOCAB).map(<[f32]>::to_vec).collect();

    let reused = tiny_wrapper();
    let mut caches = reused.make_caches();
    reused.forward(&ids(&PROMPT), &mut caches, None);
    let mut caches = reused.make_caches();
    let after_make = values(&reused.forward(&ids(&short), &mut caches, None));
    assert_rows_close(
        &after_make,
        &expected,
        0.0,
        "short prompt after make_caches",
    );

    reused.forward(&ids(&PROMPT), &mut caches, None);
    reused.reset_runtime_state();
    let after_reset = values(&reused.forward(&ids(&short), &mut caches, None));
    assert_rows_close(
        &after_reset,
        &expected,
        0.0,
        "short prompt after reset_runtime_state",
    );
}

#[test]
fn value_residual_lerp_matches_torch_lerp_below_and_above_half() {
    let _guard = mlx_test_guard();
    let residual = [1.0f32, -2.0, 0.5, 3.0];
    let x = [3.0f32, 1.0, -0.5, -1.0];
    // sigmoid(-ln 3) = 0.25 takes `seed + b * delta`; sigmoid(ln 3) = 0.75
    // takes `end + (b - 1) * delta`; sigmoid(0) = 0.5 is the upper branch.
    for lambda in [-(3.0f32.ln()), 3.0f32.ln(), 0.0] {
        let blend = sigmoid(lambda);
        let out = values(&value_residual_lerp(
            &mlxcel_core::from_slice_f32(&residual, &[4]),
            &mlxcel_core::from_slice_f32(&x, &[4]),
            &mlxcel_core::from_slice_f32(&[lambda], &[1]),
        ));
        for i in 0..4 {
            let delta = x[i] - residual[i];
            let expected = if blend < 0.5 {
                residual[i] + blend * delta
            } else {
                x[i] + (blend - 1.0) * delta
            };
            assert!(
                (out[i] - expected).abs() < 1e-6,
                "lambda {lambda}: element {i} is {}, expected {expected}",
                out[i]
            );
        }
    }
    // The extremes select the endpoints: `h0` for a large negative lambda,
    // the normalized input for a large positive one.
    let at = |lambda: f32| {
        values(&value_residual_lerp(
            &mlxcel_core::from_slice_f32(&residual, &[4]),
            &mlxcel_core::from_slice_f32(&x, &[4]),
            &mlxcel_core::from_slice_f32(&[lambda], &[1]),
        ))
    };
    assert_eq!(at(-60.0), residual);
    assert_eq!(at(60.0), x);
}

/// bf16 activations: the blend is rounded to bf16 before the FP32 lerp, and
/// the result is rounded once.
#[test]
fn value_residual_lerp_rounds_the_blend_and_the_result_to_the_activation_dtype() {
    let _guard = mlx_test_guard();
    let bf16 = |data: &[f32]| {
        mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(data, &[data.len() as i32]),
            dtype::BFLOAT16,
        )
    };
    let residual = bf16(&[0.1, -1.7, 2.25, 0.003]);
    let x = bf16(&[1.3, 0.6, -0.9, 5.5]);
    let lambda = mlxcel_core::astype(&mlxcel_core::from_slice_f32(&[0.37], &[1]), dtype::BFLOAT16);
    let out = value_residual_lerp(&residual, &x, &lambda);
    assert_eq!(mlxcel_core::array_dtype(&out), dtype::BFLOAT16);
    // The same steps spelled out with MLX ops.
    let f32 = dtype::FLOAT32;
    let blend = mlxcel_core::sigmoid(&mlxcel_core::astype(&lambda, f32));
    let blend = mlxcel_core::astype(&mlxcel_core::astype(&blend, dtype::BFLOAT16), f32);
    let seed = mlxcel_core::astype(&residual, f32);
    let end = mlxcel_core::astype(&x, f32);
    let delta = mlxcel_core::subtract(&end, &seed);
    let b = values(&blend)[0];
    assert!(b > 0.5, "lambda 0.37 must take the upper branch");
    let one = mlxcel_core::full_f32(&[1], 1.0, f32);
    let upper = mlxcel_core::add(
        &end,
        &mlxcel_core::multiply(&mlxcel_core::subtract(&blend, &one), &delta),
    );
    let expected = mlxcel_core::astype(&upper, dtype::BFLOAT16);
    assert_eq!(values(&out), values(&expected));
}

/// Normalize in FP32, round to bf16, then scale (the reference `_rms_norm`):
/// on a constructed bf16 row the block norm gives exactly those bits, and the
/// single-rounding form (`rms_norm_round_once`, scale before rounding) gives
/// different ones.
#[test]
fn rms_norm_rounds_before_applying_the_weight() {
    let _guard = mlx_test_guard();
    // Squares and their sum are exact in FP32 and the length is a power of
    // two, so the mean, and with it the normalizer, does not depend on the
    // reduction order.
    let row: Vec<f32> = (0..64)
        .map(|i| [1.0, -1.5, 2.0, 0.75, -3.0, 1.25, -0.5, 2.5][i % 8] * (1.0 + (i / 8) as f32))
        .collect();
    let weight: Vec<f32> = (0..64).map(|i| 1.0 + 0.0390625 * (i % 7) as f32).collect();
    let x = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&row, &[1, 64]),
        dtype::BFLOAT16,
    );
    let w = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&weight, &[64]),
        dtype::BFLOAT16,
    );
    let eps = 1e-6;
    let host = host_weights(1);
    let mut map = weight_map(&host);
    map.insert(
        "model.layers.0.input_layernorm.weight".into(),
        mlxcel_core::copy(&w),
    );
    let mut value = config();
    value["num_hidden_layers"] = serde_json::json!(1);
    value["layer_types"] = serde_json::json!(["sliding_attention"]);
    let model = RicursiveModel::from_weights(&map, &args_from(value)).unwrap();
    let ours = model.layers[0].input_layernorm.forward(&x);
    assert_eq!(mlxcel_core::array_dtype(&ours), dtype::BFLOAT16);

    let f32 = dtype::FLOAT32;
    let hidden = mlxcel_core::astype(&x, f32);
    let variance = mlxcel_core::mean_axis(&mlxcel_core::square(&hidden), -1, true);
    let eps_arr = mlxcel_core::full_f32(&[1], eps, f32);
    let normalized = mlxcel_core::multiply(
        &hidden,
        &mlxcel_core::rsqrt(&mlxcel_core::add(&variance, &eps_arr)),
    );
    let round_then_scale =
        mlxcel_core::multiply(&mlxcel_core::astype(&normalized, dtype::BFLOAT16), &w);
    let scale_then_round = mlxcel_core::layers::rms_norm_round_once(&x, &w, eps);

    let ours = values(&ours);
    let reference = values(&round_then_scale);
    let single = values(&scale_then_round);
    assert_eq!(ours, reference, "the block norm must round before scaling");
    let differing = single
        .iter()
        .zip(&reference)
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        differing > 0,
        "the constructed row must separate the two orders"
    );
}

/// In FP32 (no rounding) the reference rotary matches MLX's non-traditional
/// `fast_rope` at a nonzero offset, so the half split, the frequencies and the
/// offset are the standard ones.
#[test]
fn rope_matches_rotate_half_rope_at_an_offset() {
    let _guard = mlx_test_guard();
    let head_dim = 8;
    let data = patterned(2 * 3 * head_dim, 5, 0.03);
    let x = mlxcel_core::from_slice_f32(&data, &[1, 2, 3, head_dim as i32]);
    let rope = RicursiveRope::new(head_dim, 10_000.0);
    let angles = rope.angles(&[7], 3, dtype::FLOAT32);
    let ours = values(&rope.apply(&x, &angles));
    let fast = values(&mlxcel_core::fast_rope(
        &x,
        head_dim as i32,
        false,
        10_000.0,
        1.0,
        7,
    ));
    let worst = ours
        .iter()
        .zip(&fast)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(worst < 1e-5, "max rope difference {worst}");
    // Per-row offsets: row 1 at offset 7 equals the single-row result.
    let batched = mlxcel_core::concatenate(&x, &x, 0);
    let angles = rope.angles(&[0, 7], 3, dtype::FLOAT32);
    let rows = values(&rope.apply(&batched, &angles));
    assert_eq!(rows[ours.len()..], ours[..]);
}

#[test]
fn rope_and_cache_kind_follow_layer_types() {
    let _guard = mlx_test_guard();
    let model = tiny_model();
    let sliding: Vec<bool> = model
        .layers
        .iter()
        .map(|l| l.self_attn.is_sliding)
        .collect();
    assert_eq!(sliding, [true, false, true]);
    // Without `layer_types` every fifth layer (i % 5 == 4) is full.
    let mut value = config();
    value.as_object_mut().unwrap().remove("layer_types");
    value["num_hidden_layers"] = serde_json::json!(10);
    let args = args_from(value);
    let full: Vec<usize> = (0..10).filter(|&i| !args.is_sliding(i)).collect();
    assert_eq!(full, [4, 9]);
    // A null window keeps the rotation but gives every layer a growing cache.
    let mut value = config();
    value["sliding_window"] = serde_json::Value::Null;
    let args = args_from(value);
    assert_eq!(args.sliding_window, None);
    let model =
        RicursiveModel::from_weights(&weight_map(&host_weights(LAYER_TYPES.len())), &args).unwrap();
    assert!(
        model
            .layer_kinds()
            .iter()
            .all(|kind| *kind == mlxcel_core::cache::LayerStateKind::Full)
    );
    assert!(model.layers[0].self_attn.is_sliding);
}

/// A null window: the rotating layers see the whole prompt, and the logits
/// match the replay without a window, which differs from the windowed one
/// at this length.
#[test]
fn null_window_matches_the_reference_replay_without_a_window() {
    let _guard = mlx_test_guard();
    let mut value = config();
    value["sliding_window"] = serde_json::Value::Null;
    let args = args_from(value);
    let host = host_weights(LAYER_TYPES.len());
    let model =
        RicursiveWrapper::new(RicursiveModel::from_weights(&weight_map(&host), &args).unwrap());
    let mut caches = model.make_caches();
    let logits = values(&model.forward(&ids(&PROMPT), &mut caches, None));
    let unwindowed = reference_logits(&host, &args, &PROMPT);
    assert_rows_close(&logits, &unwindowed, 1e-4, "null window");
    let windowed = reference_logits(&host, &self::args(), &PROMPT);
    let diff = windowed
        .iter()
        .flatten()
        .zip(unwindowed.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff > 1e-4,
        "the window must matter at this length ({diff})"
    );
}

#[test]
fn embed_scale_null_matches_a_folded_table() {
    let _guard = mlx_test_guard();
    let host = host_weights(LAYER_TYPES.len());
    let scaled = tiny_wrapper();
    let mut caches = scaled.make_caches();
    let reference = values(&scaled.forward(&ids(&PROMPT), &mut caches, None));

    // Fold the power-of-two scale into the table and set embed_scale null.
    let mut folded = host.clone();
    for v in &mut folded.get_mut("model.embed_tokens.weight").unwrap().0 {
        *v *= 2.0;
    }
    let mut value = config();
    value["embed_scale"] = serde_json::Value::Null;
    let unscaled_args = args_from(value);
    let model = RicursiveWrapper::new(
        RicursiveModel::from_weights(&weight_map(&folded), &unscaled_args).unwrap(),
    );
    let mut caches = model.make_caches();
    assert_eq!(
        values(&model.forward(&ids(&PROMPT), &mut caches, None)),
        reference
    );

    // A null scale over the unfolded table is a different model.
    let model = RicursiveWrapper::new(
        RicursiveModel::from_weights(&weight_map(&host), &unscaled_args).unwrap(),
    );
    let mut caches = model.make_caches();
    assert_ne!(
        values(&model.forward(&ids(&PROMPT), &mut caches, None)),
        reference
    );
}

#[test]
fn clipped_swiglu_clamps_at_the_threshold_and_not_without_one() {
    let _guard = mlx_test_guard();
    let gate = [-30.0f32, 19.5, 20.0, 25.0, 3.0, -0.5];
    let up = [-25.0f32, 5.0, 20.0, 30.0, -21.0, 0.25];
    let silu = |g: f32| g * sigmoid(g);
    let run = |limit: f32| {
        values(&limited_swiglu_f32_silu(
            &mlxcel_core::from_slice_f32(&gate, &[6]),
            &mlxcel_core::from_slice_f32(&up, &[6]),
            limit,
        ))
    };
    let clamped = run(20.0);
    let unclamped = run(0.0);
    for i in 0..6 {
        let expected = silu(gate[i].min(20.0)) * up[i].clamp(-20.0, 20.0);
        assert!(
            (clamped[i] - expected).abs() <= 1e-4 * expected.abs().max(1.0),
            "clamped element {i}: {} vs {expected}",
            clamped[i]
        );
        let expected = silu(gate[i]) * up[i];
        assert!(
            (unclamped[i] - expected).abs() <= 1e-4 * expected.abs().max(1.0),
            "unclamped element {i}: {} vs {expected}",
            unclamped[i]
        );
    }
    // Gate 25 is held at 20 and up 30 at 20: silu(20) * 20.
    assert!((clamped[3] - silu(20.0) * 20.0).abs() < 1e-3);
    assert!((unclamped[3] - silu(25.0) * 30.0).abs() < 1e-3);
    // The config maps a null or zero threshold to no clamp.
    let mut value = config();
    value["ffn_clamp_threshold"] = serde_json::Value::Null;
    assert_eq!(args_from(value).clamp_threshold(), None);
    let mut value = config();
    value["ffn_clamp_threshold"] = serde_json::json!(0.0);
    assert_eq!(args_from(value).clamp_threshold(), None);
    assert_eq!(args().clamp_threshold(), Some(0.2));
}

/// bf16: the SiLU runs in FP32 and is rounded once before the bf16
/// multiplication by `up`.
#[test]
fn clipped_swiglu_rounds_the_fp32_silu_once() {
    let _guard = mlx_test_guard();
    let gate_data = patterned(256, 3, 0.07);
    let up_data = patterned(256, 4, 0.05);
    let bf16 = |d: &[f32]| {
        mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(d, &[d.len() as i32]),
            dtype::BFLOAT16,
        )
    };
    let (gate, up) = (bf16(&gate_data), bf16(&up_data));
    let out = limited_swiglu_f32_silu(&gate, &up, 20.0);
    assert_eq!(mlxcel_core::array_dtype(&out), dtype::BFLOAT16);
    let silu = mlxcel_core::utils::silu(&mlxcel_core::astype(&gate, dtype::FLOAT32));
    let expected = mlxcel_core::multiply(&mlxcel_core::astype(&silu, dtype::BFLOAT16), &up);
    assert_eq!(values(&out), values(&expected));
}

fn load_error(value: serde_json::Value, weights: &WeightMap) -> String {
    match RicursiveModel::from_weights(weights, &args_from(value)) {
        Ok(_) => panic!("expected a load error"),
        Err(err) => err,
    }
}

#[test]
fn config_and_weight_validation_reject_by_name() {
    let _guard = mlx_test_guard();
    let weights = weight_map(&host_weights(LAYER_TYPES.len()));
    let cases: Vec<(serde_json::Value, &str)> = vec![
        (
            serde_json::json!({"layer_types": ["sliding_attention", "full_attention"]}),
            "layer_types has 2 entries, num_hidden_layers is 3",
        ),
        (
            serde_json::json!({"layer_types": ["sliding_attention", "chunked_attention", "full_attention"]}),
            "unsupported layer type \"chunked_attention\" at layer 1",
        ),
        (
            serde_json::json!({"hidden_act": "gelu"}),
            "unsupported hidden_act \"gelu\"",
        ),
        (
            serde_json::json!({"num_attention_heads": 3, "num_key_value_heads": 2}),
            "num_attention_heads (3) must be a positive multiple of num_key_value_heads (2)",
        ),
        (
            serde_json::json!({"num_key_value_heads": 0}),
            "must be a positive multiple of num_key_value_heads (0)",
        ),
        (
            serde_json::json!({"sliding_window": 0}),
            "sliding_window must be between 1 and",
        ),
        (
            serde_json::json!({"ffn_clamp_threshold": -1.0}),
            "ffn_clamp_threshold (-1) must be finite and non-negative",
        ),
        (
            serde_json::json!({"head_dim": 3}),
            "head_dim (3) must be positive and even",
        ),
        (
            serde_json::json!({"num_hidden_layers": 0, "layer_types": []}),
            "num_hidden_layers must be positive",
        ),
    ];
    for (patch, message) in cases {
        let mut value = config();
        for (key, v) in patch.as_object().unwrap() {
            value[key] = v.clone();
        }
        let err = load_error(value, &weights);
        assert!(err.starts_with("Ricursive"), "{err}");
        assert!(err.contains(message), "{err} does not mention {message}");
    }

    // value_res_lambda: missing, quantized, wrong dtype, wrong size.
    let key = "model.layers.1.self_attn.value_res_lambda";
    let mut missing = weight_map(&host_weights(LAYER_TYPES.len()));
    missing.remove(key);
    let err = load_error(config(), &missing);
    assert!(
        err.contains("use_valres is true") && err.contains(key),
        "{err}"
    );
    let mut no_valres = config();
    no_valres["use_valres"] = serde_json::json!(false);
    assert!(RicursiveModel::from_weights(&missing, &args_from(no_valres)).is_ok());

    let mut quantized = weight_map(&host_weights(LAYER_TYPES.len()));
    quantized.insert(
        format!("{key}.scales"),
        mlxcel_core::ones(&[1], dtype::FLOAT32),
    );
    let err = load_error(config(), &quantized);
    assert!(err.contains("is quantized") && err.contains(key), "{err}");

    let mut half = weight_map(&host_weights(LAYER_TYPES.len()));
    half.insert(key.into(), mlxcel_core::ones(&[1], dtype::FLOAT16));
    let err = load_error(config(), &half);
    assert!(err.contains("must be float32 or bfloat16"), "{err}");

    let mut wide = weight_map(&host_weights(LAYER_TYPES.len()));
    wide.insert(key.into(), mlxcel_core::ones(&[2], dtype::FLOAT32));
    let err = load_error(config(), &wide);
    assert!(err.contains("must hold one value"), "{err}");
}

/// mlx-vlm conversions prefix every key with `language_model.`; a tied
/// checkpoint drops `lm_head` and projects through the embedding.
#[test]
fn language_model_prefix_and_tied_head_load() {
    let _guard = mlx_test_guard();
    let host = host_weights(LAYER_TYPES.len());
    let plain = tiny_wrapper();
    let mut caches = plain.make_caches();
    let reference = values(&plain.forward(&ids(&PROMPT), &mut caches, None));

    let mut prefixed = WeightMap::new();
    for (name, value) in weight_map(&host) {
        prefixed.insert(format!("language_model.{name}"), value);
    }
    let model = RicursiveWrapper::new(RicursiveModel::from_weights(&prefixed, &args()).unwrap());
    let mut caches = model.make_caches();
    assert_eq!(
        values(&model.forward(&ids(&PROMPT), &mut caches, None)),
        reference
    );

    let mut tied_host = host.clone();
    let embed = tied_host["model.embed_tokens.weight"].clone();
    tied_host.insert("lm_head.weight".into(), embed);
    let mut tied = config();
    tied["tie_word_embeddings"] = serde_json::json!(true);
    let mut tied_weights = weight_map(&host);
    tied_weights.remove("lm_head.weight");
    let model = RicursiveWrapper::new(
        RicursiveModel::from_weights(&tied_weights, &args_from(tied)).unwrap(),
    );
    let mut caches = model.make_caches();
    let expected = reference_logits(&tied_host, &args(), &PROMPT);
    assert_rows_close(
        &values(&model.forward(&ids(&PROMPT), &mut caches, None)),
        &expected,
        1e-4,
        "tied head",
    );
}

/// The ModelOpt NVFP4 export is refused by name before any weight is read.
#[test]
fn modelopt_nvfp4_export_is_refused_by_name() {
    let dir = std::env::temp_dir().join(format!("mlxcel-ricursive-nvfp4-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut value = config();
    value["quantization_config"] = serde_json::json!({
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}
    });
    std::fs::write(dir.join("config.json"), value.to_string()).unwrap();
    let err = match RicursiveModel::load(&dir) {
        Ok(_) => panic!("a ModelOpt NVFP4 export must not load"),
        Err(err) => err,
    };
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(
        err.contains("Ricursive: ModelOpt NVFP4 checkpoints are not supported yet"),
        "{err}"
    );
}

/// Round-to-nearest-even bf16 bytes of `values`, little endian.
fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| {
            let bits = v.to_bits();
            let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16;
            (rounded as u16).to_le_bytes()
        })
        .collect()
}

/// A bf16 checkpoint keeps its dtype through the shared loader on the arms
/// that cast bf16 to f16: the Apple Silicon default for unquantized
/// checkpoints and, on CUDA, the `MLXCEL_CUDA_F16_NORMALIZE` opt-in set here.
/// A cast turned every `value_res_lambda` into f16, which the loader refuses.
/// The loaded model matches the same weights built in memory as bf16.
#[test]
fn bf16_checkpoint_loads_in_bf16_under_the_f16_opt_in() {
    let _guard = mlx_test_guard();
    let host = host_weights(LAYER_TYPES.len());
    let dir = tempfile::tempdir().expect("tempdir");
    let tensors: Vec<(String, Vec<usize>, Vec<u8>)> = host
        .iter()
        .map(|(name, (data, shape))| (name.clone(), shape.clone(), bf16_bytes(data)))
        .collect();
    let views: Vec<(String, TensorView<'_>)> = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            let view = TensorView::new(SafeDtype::BF16, shape.clone(), bytes).expect("view");
            (name.clone(), view)
        })
        .collect();
    safetensors::serialize_to_file(views, None, &dir.path().join("model.safetensors"))
        .expect("serialize");
    std::fs::write(dir.path().join("config.json"), config().to_string()).unwrap();

    let loaded = {
        let _env = crate::test_support::env_lock::env_lock();
        let saved: Vec<(&str, Option<std::ffi::OsString>)> =
            ["MLXCEL_CUDA_F16_NORMALIZE", "MLXCEL_KEEP_BF16"]
                .into_iter()
                .map(|name| (name, std::env::var_os(name)))
                .collect();
        // SAFETY: tests are serialized through `env_lock`.
        unsafe {
            std::env::set_var("MLXCEL_CUDA_F16_NORMALIZE", "1");
            std::env::remove_var("MLXCEL_KEEP_BF16");
        }
        let loaded = RicursiveModel::load(dir.path());
        // SAFETY: tests are serialized through `env_lock`.
        unsafe {
            for (name, value) in saved {
                match value {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        }
        loaded
    };
    let (model, _) = loaded.unwrap_or_else(|err| panic!("the bf16 checkpoint must load: {err}"));
    for layer in &model.layers {
        let lambda = layer.self_attn.value_res_lambda.as_ref().unwrap();
        assert_eq!(mlxcel_core::array_dtype(lambda), dtype::BFLOAT16);
    }

    let mut in_memory = WeightMap::new();
    for (name, value) in weight_map(&host) {
        in_memory.insert(name, mlxcel_core::astype(&value, dtype::BFLOAT16));
    }
    let reference =
        RicursiveWrapper::new(RicursiveModel::from_weights(&in_memory, &args()).unwrap());
    let mut caches = reference.make_caches();
    let expected = values(&reference.forward(&ids(&PROMPT), &mut caches, None));
    let model = RicursiveWrapper::new(model);
    let mut caches = model.make_caches();
    assert_eq!(
        values(&model.forward(&ids(&PROMPT), &mut caches, None)),
        expected
    );
}

/// The window each layer hands the maskless prefill and decode kernels: the
/// sliding window on sliding layers, 0 (none) on full layers and on every
/// layer when the window is null. The tiny model's prefill takes the masked
/// path and its decode cache already holds only the window, so no forward
/// test reads this value; it is pinned here.
#[test]
fn attention_window_is_the_sliding_window_on_sliding_layers_only() {
    let _guard = mlx_test_guard();
    let host = host_weights(LAYER_TYPES.len());
    let windows = |args: &ModelArgs| -> Vec<i32> {
        RicursiveModel::from_weights(&weight_map(&host), args)
            .unwrap()
            .layers
            .iter()
            .map(|layer| layer.self_attn.window)
            .collect()
    };
    let w = WINDOW as i32;
    assert_eq!(windows(&args()), [w, 0, w]);
    let mut one = config();
    one["sliding_window"] = serde_json::json!(1);
    assert_eq!(windows(&args_from(one)), [1, 0, 1]);
    let mut null = config();
    null["sliding_window"] = serde_json::Value::Null;
    assert_eq!(windows(&args_from(null)), [0, 0, 0]);
}

/// Mixed conversions (`araysuter/Ripple-65B-Preview-MLX-mixed-2bit`) carry
/// per-module `bits`/`group_size` entries this loader would read with the
/// default pair; they are refused by name. Entries repeating the default
/// load.
#[test]
fn per_module_quantization_overrides_are_refused_by_name() {
    let with_quantization = |q: serde_json::Value| {
        let mut value = config();
        value["quantization"] = q;
        args_from(value).validate()
    };
    assert!(with_quantization(serde_json::json!({"group_size": 64, "bits": 4})).is_ok());
    assert!(
        with_quantization(serde_json::json!({
            "group_size": 64, "bits": 4, "mode": "affine",
            "model.layers.0.mlp.down_proj": {"group_size": 64, "bits": 4, "mode": "affine"},
            "lm_head": {"group_size": 64, "bits": 4}
        }))
        .is_ok()
    );
    for (path, entry) in [
        (
            "model.layers.0.mlp.down_proj",
            serde_json::json!({"group_size": 32, "bits": 2, "mode": "affine"}),
        ),
        (
            "model.embed_tokens",
            serde_json::json!({"group_size": 64, "bits": 8, "mode": "affine"}),
        ),
        (
            "lm_head",
            serde_json::json!({"group_size": 32, "bits": 4, "mode": "mxfp4"}),
        ),
        ("model.layers.3.self_attn.g_proj", serde_json::json!(false)),
    ] {
        let mut q = serde_json::json!({"group_size": 64, "bits": 4, "mode": "affine"});
        q[path] = entry;
        let err = with_quantization(q).unwrap_err();
        assert!(
            err.starts_with("Ricursive: per-module quantization overrides are not supported")
                && err.contains(path)
                && err.contains("frogggias/Ripple-65B-Preview-MLX-4bit"),
            "{err}"
        );
    }
}

#[test]
fn eos_ids_come_from_the_config() {
    let _guard = mlx_test_guard();
    assert_eq!(tiny_wrapper().eos_token_ids(), vec![14, 15]);
}

#[test]
fn ricursive_native_isolation() {
    let _guard = mlx_test_guard();
    crate::models::mixed_cache_batched_decode_tests::contracts(
        || Pooled::new(tiny_wrapper()),
        |m, id| m.sequence_offsets(id),
    );
}

last_row_case!(ricursive_last_row_logits, || Pooled::new(tiny_wrapper()));
