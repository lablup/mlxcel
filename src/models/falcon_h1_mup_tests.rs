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

//! Falcon-H1 MUP multipliers on both checkpoint layouts (issue #3798).
//!
//! The oracle is a host-side f32 forward written from `transformers`
//! `modeling_falcon_h1.py`, independent of the MLX graph: every multiplier
//! is applied to activations where the reference applies it, and the Mamba2
//! scan is the plain sequential recurrence. A tiny two-layer model with
//! distinct non-unit multipliers (including `attention_in_multiplier`, so q,
//! k and v all carry it) is loaded
//!
//! - in raw Hugging Face layout (PyTorch `conv1d`, nothing folded), which the
//!   loader must fold, with and without biases and with a tied head, and
//! - in MLX layout as mlx-lm converts it (every multiplier but
//!   `key_multiplier` folded, except `attention_in_multiplier` on `v_proj`
//!   and every bias), which the loader must not fold again while still
//!   applying `key_multiplier` exactly once and closing the two gaps
//!   (#3806), with and without biases and with a tied head.
//!
//! Both must give the oracle's logits on prefill, on a cached decode step and
//! through native batched decode.

use super::falcon_h1::{FalconH1Model, ModelArgs};
use crate::models::embedding_test_support::{Rng, max_abs_diff, mlx_test_guard, to_vec};
use crate::models::pooled_model::Pooled;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;
use std::collections::BTreeMap;

const VOCAB: usize = 24;
const HIDDEN: usize = 8;
const LAYERS: usize = 2;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 4;
const D_SSM: usize = 8;
const SSM_HEADS: usize = 2;
const SSM_HEAD_DIM: usize = 4;
/// `mamba_n_groups * mamba_d_state`, the width of the B and C segments. It is
/// the same for one group of 64 states and for two groups of 32, so both
/// geometries share every tensor shape and only the segment grouping moves.
/// (The fused CUDA SSM decode step needs `mamba_d_state` to be a multiple of
/// 32, as every released config's is.)
const GS: usize = 64;
const D_CONV: usize = 3;
const FF: usize = 16;
const CONV_DIM: usize = D_SSM + 2 * GS;
const PROJ: usize = D_SSM + CONV_DIM + SSM_HEADS;
const THETA: f32 = 10_000.0;
const EPS: f32 = 1e-5;
/// f32 on both sides, so the gap is accumulation order: about 4e-7 on GB10.
/// A missing or misplaced multiplier moves these logits by 1e-2 to 2.
const TOL: f32 = 1e-4;

#[derive(Clone, Copy)]
struct Mup {
    embedding: f32,
    lm_head: f32,
    attention_in: f32,
    attention_out: f32,
    key: f32,
    ssm_in: f32,
    ssm_out: f32,
    ssm: [f32; 5],
    mlp: [f32; 2],
    /// `mamba_n_groups` (`mamba_d_state = GS / groups`). Not a multiplier,
    /// but it travels with them to the config and the oracle.
    groups: usize,
}

/// Distinct values, so a factor applied to the wrong tensor or segment shows.
const MUP: Mup = Mup {
    embedding: 2.5,
    lm_head: 0.6,
    attention_in: 1.5,
    attention_out: 0.75,
    key: 0.4,
    ssm_in: 1.25,
    ssm_out: 0.8,
    ssm: [0.5, 1.5, 0.75, 1.25, 2.0],
    mlp: [0.9, 0.6],
    groups: 1,
};

/// Host tensors: name -> (shape, row-major data).
type Host = BTreeMap<String, (Vec<i32>, Vec<f32>)>;

fn config_json(mup: &Mup, tied: bool, bias: bool) -> serde_json::Value {
    serde_json::json!({
        "model_type": "falcon_h1", "vocab_size": VOCAB, "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS, "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "rope_theta": THETA,
        "rms_norm_eps": EPS, "mamba_d_ssm": D_SSM, "mamba_n_heads": SSM_HEADS,
        "mamba_d_head": SSM_HEAD_DIM, "mamba_d_state": GS / mup.groups,
        "mamba_n_groups": mup.groups,
        "mamba_d_conv": D_CONV, "mamba_rms_norm": false, "mamba_conv_bias": true,
        "tie_word_embeddings": tied, "attention_bias": bias, "mlp_bias": bias,
        "projectors_bias": bias, "mamba_proj_bias": bias,
        "embedding_multiplier": mup.embedding, "lm_head_multiplier": mup.lm_head,
        "attention_in_multiplier": mup.attention_in,
        "attention_out_multiplier": mup.attention_out, "key_multiplier": mup.key,
        "ssm_in_multiplier": mup.ssm_in, "ssm_out_multiplier": mup.ssm_out,
        "ssm_multipliers": mup.ssm, "mlp_multipliers": mup.mlp,
    })
}

fn config(mup: &Mup, tied: bool, bias: bool) -> ModelArgs {
    serde_json::from_value(config_json(mup, tied, bias)).expect("parse Falcon-H1 config")
}

/// A raw Hugging Face checkpoint: PyTorch `conv1d` layout, nothing folded.
fn raw_hf_weights(tied: bool, bias: bool) -> Host {
    let mut rng = Rng::new(3798);
    let mut host = Host::new();
    let mut put = |name: &str, shape: &[usize], scale: f32, offset: f32| {
        let count = shape.iter().product();
        let data = rng
            .values(count, scale)
            .iter()
            .map(|v| v + offset)
            .collect();
        let shape = shape.iter().map(|&d| d as i32).collect();
        host.insert(name.to_string(), (shape, data));
    };
    put("model.embed_tokens.weight", &[VOCAB, HIDDEN], 0.5, 0.0);
    if !tied {
        put("lm_head.weight", &[VOCAB, HIDDEN], 0.5, 0.0);
    }
    put("model.final_layernorm.weight", &[HIDDEN], 0.1, 1.0);
    for layer in 0..LAYERS {
        let p = format!("model.layers.{layer}");
        put(&format!("{p}.input_layernorm.weight"), &[HIDDEN], 0.1, 1.0);
        put(&format!("{p}.pre_ff_layernorm.weight"), &[HIDDEN], 0.1, 1.0);
        let linears: [(&str, usize, usize, f32); 9] = [
            ("mamba.in_proj", PROJ, HIDDEN, 0.3),
            ("mamba.out_proj", HIDDEN, D_SSM, 0.3),
            ("self_attn.q_proj", HEADS * HEAD_DIM, HIDDEN, 0.6),
            ("self_attn.k_proj", KV_HEADS * HEAD_DIM, HIDDEN, 0.6),
            ("self_attn.v_proj", KV_HEADS * HEAD_DIM, HIDDEN, 0.3),
            ("self_attn.o_proj", HIDDEN, HEADS * HEAD_DIM, 0.3),
            ("feed_forward.gate_proj", FF, HIDDEN, 0.3),
            ("feed_forward.up_proj", FF, HIDDEN, 0.3),
            ("feed_forward.down_proj", HIDDEN, FF, 0.3),
        ];
        for (name, out, inp, scale) in linears {
            put(&format!("{p}.{name}.weight"), &[out, inp], scale, 0.0);
            if bias {
                put(&format!("{p}.{name}.bias"), &[out], 0.5, 0.0);
            }
        }
        put(
            &format!("{p}.mamba.conv1d.weight"),
            &[CONV_DIM, 1, D_CONV],
            0.4,
            0.0,
        );
        put(&format!("{p}.mamba.conv1d.bias"), &[CONV_DIM], 0.1, 0.0);
        put(&format!("{p}.mamba.dt_bias"), &[SSM_HEADS], 0.3, 0.0);
        put(&format!("{p}.mamba.A_log"), &[SSM_HEADS], 0.5, 0.0);
        put(&format!("{p}.mamba.D"), &[SSM_HEADS], 0.3, 1.0);
    }
    host
}

/// Which `mup_vector` segment (`z, x, B, C, dt`) an `in_proj` row belongs to.
fn in_proj_segment(row: usize) -> usize {
    match row {
        r if r < D_SSM => 0,
        r if r < 2 * D_SSM => 1,
        r if r < 2 * D_SSM + GS => 2,
        r if r < 2 * D_SSM + 2 * GS => 3,
        _ => 4,
    }
}

/// mlx-lm `falcon_h1` `sanitize()` on a raw checkpoint (main, 2d4df8d94a;
/// the same in the 0.32.2 release): folds every multiplier into the weights
/// except `key_multiplier` (its `key_proj.weight` branch never matches) and
/// `attention_in_multiplier` on `v_proj`, leaves biases alone, and moves
/// `conv1d` to `[C, K, 1]`. The loader closes both gaps (#3806), so the
/// result must read as the raw checkpoint for any multipliers and biases.
fn mlx_lm_conversion(raw: &Host, mup: &Mup) -> Host {
    raw.iter()
        .map(|(name, (shape, data))| {
            let scale = |f: f32| data.iter().map(|v| v * f).collect::<Vec<f32>>();
            let data = if name.ends_with("embed_tokens.weight") {
                scale(mup.embedding)
            } else if name.ends_with("lm_head.weight") {
                scale(mup.lm_head)
            } else if name.ends_with("q_proj.weight") || name.ends_with("k_proj.weight") {
                scale(mup.attention_in)
            } else if name.ends_with("o_proj.weight") {
                scale(mup.attention_out)
            } else if name.ends_with("out_proj.weight") {
                scale(mup.ssm_out)
            } else if name.ends_with("gate_proj.weight") {
                scale(mup.mlp[0])
            } else if name.ends_with("down_proj.weight") {
                scale(mup.mlp[1])
            } else if name.ends_with("in_proj.weight") {
                data.chunks(HIDDEN)
                    .enumerate()
                    .flat_map(|(row, values)| {
                        let f = mup.ssm_in * mup.ssm[in_proj_segment(row)];
                        values.iter().map(move |v| v * f)
                    })
                    .collect()
            } else {
                data.clone()
            };
            let shape = if name.ends_with("conv1d.weight") {
                // [C, 1, K] -> [C, K, 1] keeps the row-major element order.
                vec![shape[0], shape[2], shape[1]]
            } else {
                shape.clone()
            };
            (name.clone(), (shape, data))
        })
        .collect()
}

fn to_weight_map(host: &Host) -> WeightMap {
    let mut weights = WeightMap::new();
    for (name, (shape, data)) in host {
        weights.insert(name.clone(), mlxcel_core::from_slice_f32(data, shape));
    }
    weights
}

fn load(host: &Host, mup: &Mup, tied: bool, bias: bool) -> Result<FalconH1Model, String> {
    FalconH1Model::from_weights(config(mup, tied, bias), to_weight_map(host))
}

// Host-side reference forward (transformers `FalconH1ForCausalLM`).

fn tensor<'a>(host: &'a Host, name: &str) -> &'a [f32] {
    &host.get(name).unwrap_or_else(|| panic!("missing {name}")).1
}

/// `x [n, inp] @ w[out, inp]^T + b`.
fn linear(x: &[f32], w: &[f32], b: Option<&[f32]>, out: usize, inp: usize) -> Vec<f32> {
    let n = x.len() / inp;
    let mut y = vec![0.0; n * out];
    for t in 0..n {
        for o in 0..out {
            let mut acc = b.map_or(0.0, |b| b[o]);
            for i in 0..inp {
                acc += x[t * inp + i] * w[o * inp + i];
            }
            y[t * out + o] = acc;
        }
    }
    y
}

fn host_linear(host: &Host, prefix: &str, x: &[f32], out: usize, inp: usize) -> Vec<f32> {
    let bias = host
        .get(&format!("{prefix}.bias"))
        .map(|(_, b)| b.as_slice());
    linear(x, tensor(host, &format!("{prefix}.weight")), bias, out, inp)
}

fn rms_norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let d = w.len();
    x.chunks(d)
        .flat_map(|row| {
            let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let r = 1.0 / (ms + EPS).sqrt();
            row.iter().zip(w).map(move |(v, w)| v * r * w)
        })
        .collect()
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn scaled(x: &[f32], f: f32) -> Vec<f32> {
    x.iter().map(|v| v * f).collect()
}

/// `FalconH1Mixer.torch_forward` without a cache, `mamba_rms_norm == false`.
fn hf_mamba(host: &Host, p: &str, x: &[f32], mup: &Mup) -> Vec<f32> {
    let n = x.len() / HIDDEN;
    let mut proj = host_linear(
        host,
        &format!("{p}.in_proj"),
        &scaled(x, mup.ssm_in),
        PROJ,
        HIDDEN,
    );
    for t in 0..n {
        for j in 0..PROJ {
            proj[t * PROJ + j] *= mup.ssm[in_proj_segment(j)];
        }
    }
    let conv_w = tensor(host, &format!("{p}.conv1d.weight"));
    let conv_b = tensor(host, &format!("{p}.conv1d.bias"));
    let mut conv = vec![0.0; n * CONV_DIM];
    for t in 0..n {
        for c in 0..CONV_DIM {
            let mut acc = conv_b[c];
            for k in 0..D_CONV {
                if t + k >= D_CONV - 1 {
                    let src = t + k - (D_CONV - 1);
                    acc += conv_w[c * D_CONV + k] * proj[src * PROJ + D_SSM + c];
                }
            }
            conv[t * CONV_DIM + c] = silu(acc);
        }
    }
    let dt_bias = tensor(host, &format!("{p}.dt_bias"));
    let a_log = tensor(host, &format!("{p}.A_log"));
    let d = tensor(host, &format!("{p}.D"));
    // Head `h` reads the B/C of group `h / (heads / groups)`
    // (`repeat_interleave` over the group axis in the reference).
    let d_state = GS / mup.groups;
    let heads_per_group = SSM_HEADS / mup.groups;
    let mut state = vec![0.0f32; SSM_HEADS * SSM_HEAD_DIM * d_state];
    let mut y = vec![0.0; n * D_SSM];
    for t in 0..n {
        for h in 0..SSM_HEADS {
            let g = h / heads_per_group;
            let b_at = t * CONV_DIM + D_SSM + g * d_state;
            let b = &conv[b_at..b_at + d_state];
            let c = &conv[b_at + GS..b_at + GS + d_state];
            let raw_dt = proj[t * PROJ + D_SSM + CONV_DIM + h] + dt_bias[h];
            let dt = (1.0 + raw_dt.exp()).ln(); // softplus; limit (0, inf)
            let decay = (dt * -a_log[h].exp()).exp();
            for q in 0..SSM_HEAD_DIM {
                let ch = h * SSM_HEAD_DIM + q;
                let xv = conv[t * CONV_DIM + ch];
                let mut acc = d[h] * xv;
                for s in 0..d_state {
                    let st = &mut state[(h * SSM_HEAD_DIM + q) * d_state + s];
                    *st = *st * decay + dt * xv * b[s];
                    acc += *st * c[s];
                }
                y[t * D_SSM + ch] = acc * silu(proj[t * PROJ + ch]);
            }
        }
    }
    let out = host_linear(host, &format!("{p}.out_proj"), &y, HIDDEN, D_SSM);
    scaled(&out, mup.ssm_out)
}

/// Non-interleaved (`rotate_half`) RoPE on one head vector at position `t`.
fn rope(v: &mut [f32], t: usize) {
    let half = HEAD_DIM / 2;
    for i in 0..half {
        let inv = THETA.powf(-((2 * i) as f32) / HEAD_DIM as f32);
        let (sin, cos) = (t as f32 * inv).sin_cos();
        let (x1, x2) = (v[i], v[i + half]);
        v[i] = x1 * cos - x2 * sin;
        v[i + half] = x2 * cos + x1 * sin;
    }
}

/// `FalconH1Attention` (causal, GQA) on `x * attention_in_multiplier`.
fn hf_attention(host: &Host, p: &str, x: &[f32], mup: &Mup) -> Vec<f32> {
    let n = x.len() / HIDDEN;
    let x = scaled(x, mup.attention_in);
    let mut q = host_linear(host, &format!("{p}.q_proj"), &x, HEADS * HEAD_DIM, HIDDEN);
    let k = host_linear(
        host,
        &format!("{p}.k_proj"),
        &x,
        KV_HEADS * HEAD_DIM,
        HIDDEN,
    );
    let mut k = scaled(&k, mup.key);
    let v = host_linear(
        host,
        &format!("{p}.v_proj"),
        &x,
        KV_HEADS * HEAD_DIM,
        HIDDEN,
    );
    for t in 0..n {
        for h in 0..HEADS {
            let o = (t * HEADS + h) * HEAD_DIM;
            rope(&mut q[o..o + HEAD_DIM], t);
        }
        for h in 0..KV_HEADS {
            let o = (t * KV_HEADS + h) * HEAD_DIM;
            rope(&mut k[o..o + HEAD_DIM], t);
        }
    }
    let mut attn = vec![0.0; n * HEADS * HEAD_DIM];
    for t in 0..n {
        for h in 0..HEADS {
            let kv = h / (HEADS / KV_HEADS);
            let qv = &q[(t * HEADS + h) * HEAD_DIM..][..HEAD_DIM];
            let scores: Vec<f32> = (0..=t)
                .map(|u| {
                    let kv_row = &k[(u * KV_HEADS + kv) * HEAD_DIM..][..HEAD_DIM];
                    qv.iter().zip(kv_row).map(|(a, b)| a * b).sum::<f32>()
                        / (HEAD_DIM as f32).sqrt()
                })
                .collect();
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (u, e) in exps.iter().enumerate() {
                let v_row = &v[(u * KV_HEADS + kv) * HEAD_DIM..][..HEAD_DIM];
                for i in 0..HEAD_DIM {
                    attn[(t * HEADS + h) * HEAD_DIM + i] += e / sum * v_row[i];
                }
            }
        }
    }
    let out = host_linear(
        host,
        &format!("{p}.o_proj"),
        &attn,
        HIDDEN,
        HEADS * HEAD_DIM,
    );
    scaled(&out, mup.attention_out)
}

/// `FalconH1MLP`: `down(up(x) * silu(gate(x) * m0)) * m1`.
fn hf_mlp(host: &Host, p: &str, x: &[f32], mup: &Mup) -> Vec<f32> {
    let gate = host_linear(host, &format!("{p}.gate_proj"), x, FF, HIDDEN);
    let up = host_linear(host, &format!("{p}.up_proj"), x, FF, HIDDEN);
    let act: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| silu(g * mup.mlp[0]) * u)
        .collect();
    scaled(
        &host_linear(host, &format!("{p}.down_proj"), &act, HIDDEN, FF),
        mup.mlp[1],
    )
}

/// Full-sequence logits `[n, VOCAB]` from a raw (unfolded) checkpoint.
fn hf_logits(raw: &Host, mup: &Mup, tied: bool, ids: &[i32]) -> Vec<f32> {
    let embed = tensor(raw, "model.embed_tokens.weight");
    let mut h: Vec<f32> = ids
        .iter()
        .flat_map(|&id| {
            embed[id as usize * HIDDEN..][..HIDDEN]
                .iter()
                .map(|v| v * mup.embedding)
        })
        .collect();
    for layer in 0..LAYERS {
        let p = format!("model.layers.{layer}");
        let normed = rms_norm(&h, tensor(raw, &format!("{p}.input_layernorm.weight")));
        let mamba = hf_mamba(raw, &format!("{p}.mamba"), &normed, mup);
        let attn = hf_attention(raw, &format!("{p}.self_attn"), &normed, mup);
        for i in 0..h.len() {
            h[i] += mamba[i] + attn[i];
        }
        let normed = rms_norm(&h, tensor(raw, &format!("{p}.pre_ff_layernorm.weight")));
        let mlp = hf_mlp(raw, &format!("{p}.feed_forward"), &normed, mup);
        for i in 0..h.len() {
            h[i] += mlp[i];
        }
    }
    let h = rms_norm(&h, tensor(raw, "model.final_layernorm.weight"));
    let head = if tied {
        "model.embed_tokens.weight"
    } else {
        "lm_head.weight"
    };
    scaled(
        &linear(&h, tensor(raw, head), None, VOCAB, HIDDEN),
        mup.lm_head,
    )
}

const PROMPT: [i32; 6] = [3, 17, 5, 22, 9, 1];

/// Prefill over the whole prompt, then prefill all but the last token and
/// decode the last one through the cached path; both against the oracle.
fn assert_matches_reference(model: &FalconH1Model, raw: &Host, mup: &Mup, tied: bool, label: &str) {
    let expected = hf_logits(raw, mup, tied, &PROMPT);
    let n = PROMPT.len();

    let mut caches = LanguageModel::make_caches(model);
    let input = mlxcel_core::from_slice_i32(&PROMPT, &[1, n as i32]);
    let prefill = to_vec(&model.forward(&input, &mut caches, None));
    let gap = max_abs_diff(&prefill, &expected);
    assert!(
        gap <= TOL,
        "{label}: prefill logits differ from the reference by {gap}"
    );

    let mut caches = LanguageModel::make_caches(model);
    let head = mlxcel_core::from_slice_i32(&PROMPT[..n - 1], &[1, n as i32 - 1]);
    let _ = model.forward(&head, &mut caches, None);
    let last = mlxcel_core::from_slice_i32(&PROMPT[n - 1..], &[1, 1]);
    let decode = to_vec(&model.forward(&last, &mut caches, None));
    let gap = max_abs_diff(&decode, &expected[(n - 1) * VOCAB..]);
    assert!(
        gap <= TOL,
        "{label}: decode-step logits differ from the reference by {gap}"
    );
}

/// The oracle must be able to tell a missing or doubled `key_multiplier`
/// apart, or the layout tests below would prove nothing about it.
#[test]
fn falcon_h1_reference_is_sensitive_to_key_multiplier() {
    let raw = raw_hf_weights(false, false);
    let base = hf_logits(&raw, &MUP, false, &PROMPT);
    for key in [1.0, MUP.key * MUP.key] {
        let other = hf_logits(&raw, &Mup { key, ..MUP }, false, &PROMPT);
        let gap = max_abs_diff(&base, &other);
        assert!(
            gap > 50.0 * TOL,
            "key_multiplier {key} moves logits by only {gap}"
        );
    }
}

#[test]
fn falcon_h1_raw_hf_checkpoint_folds_mup_multipliers() {
    let _guard = mlx_test_guard();
    for (tied, bias) in [(false, false), (true, false), (false, true)] {
        let raw = raw_hf_weights(tied, bias);
        let model = load(&raw, &MUP, tied, bias).expect("load raw checkpoint");
        let label = format!("raw HF (tied {tied}, biases {bias})");
        assert_matches_reference(&model, &raw, &MUP, tied, &label);
    }
}

/// An mlx-lm conversion with a non-unit `attention_in_multiplier` (1.5,
/// which mlx-lm leaves off `v_proj`) and, in the biased cases, every bias
/// unscaled: the loader adds what the fold left out and nothing else. The
/// commit before #3806 only warned here and failed this test.
#[test]
fn falcon_h1_mlx_layout_applies_key_multiplier_once_and_closes_fold_gaps() {
    let _guard = mlx_test_guard();
    for (tied, bias) in [(false, false), (true, false), (false, true), (true, true)] {
        let raw = raw_hf_weights(tied, bias);
        let converted = mlx_lm_conversion(&raw, &MUP);
        let model = load(&converted, &MUP, tied, bias).expect("load MLX-layout checkpoint");
        let label = format!("mlx-lm conversion (tied {tied}, biases {bias})");
        assert_matches_reference(&model, &raw, &MUP, tied, &label);
    }
}

/// Raw and MLX layouts of the same model give the same logits, biases and a
/// non-unit `attention_in_multiplier` included.
#[test]
fn falcon_h1_raw_and_mlx_layouts_agree() {
    let _guard = mlx_test_guard();
    let raw = raw_hf_weights(false, true);
    let input = mlxcel_core::from_slice_i32(&PROMPT, &[1, PROMPT.len() as i32]);
    let logits = |host: &Host| {
        let model = load(host, &MUP, false, true).expect("load");
        let mut caches = LanguageModel::make_caches(&model);
        to_vec(&model.forward(&input, &mut caches, None))
    };
    let gap = max_abs_diff(&logits(&raw), &logits(&mlx_lm_conversion(&raw, &MUP)));
    assert!(gap <= TOL, "raw and MLX layouts differ by {gap}");
}

/// Each gap the loader closes moves the oracle's logits, so the tests above
/// would fail if it were left open: a conversion read without the `v_proj`
/// factor, or with one bias unscaled, is the reference of a different model.
#[test]
fn falcon_h1_reference_is_sensitive_to_each_mlx_lm_fold_gap() {
    let raw = raw_hf_weights(false, true);
    let base = hf_logits(&raw, &MUP, false, &PROMPT);
    // `v_proj` without `attention_in_multiplier`: divide it back out.
    let mut v_open = raw.clone();
    for layer in 0..LAYERS {
        let (_, data) = v_open
            .get_mut(&format!("model.layers.{layer}.self_attn.v_proj.weight"))
            .unwrap();
        data.iter_mut().for_each(|v| *v /= MUP.attention_in);
    }
    let gaps = std::iter::once(("v_proj weight".to_string(), v_open)).chain(
        [
            "self_attn.o_proj",
            "mamba.out_proj",
            "feed_forward.gate_proj",
            "feed_forward.down_proj",
            "mamba.in_proj",
        ]
        .into_iter()
        .map(|module| {
            // A bias left at the value mlx-lm stores: its output factor
            // divided back out (per segment for `in_proj`).
            let mut open = raw.clone();
            for layer in 0..LAYERS {
                let (_, data) = open
                    .get_mut(&format!("model.layers.{layer}.{module}.bias"))
                    .unwrap();
                for (row, v) in data.iter_mut().enumerate() {
                    *v /= match module {
                        "self_attn.o_proj" => MUP.attention_out,
                        "mamba.out_proj" => MUP.ssm_out,
                        "feed_forward.gate_proj" => MUP.mlp[0],
                        "feed_forward.down_proj" => MUP.mlp[1],
                        _ => MUP.ssm[in_proj_segment(row)],
                    };
                }
            }
            (format!("{module} bias"), open)
        }),
    );
    for (gap, open) in gaps {
        let moved = max_abs_diff(&base, &hf_logits(&open, &MUP, false, &PROMPT));
        assert!(
            moved > 50.0 * TOL,
            "leaving the {gap} gap open moves logits by only {moved}"
        );
    }
}

/// Native batched decode takes its keys from the same projection as the
/// single-row path, so every row equals its own single-row decode.
#[test]
fn falcon_h1_batched_decode_applies_key_multiplier() {
    let _guard = mlx_test_guard();
    let build =
        || Pooled::new(load(&raw_hf_weights(false, false), &MUP, false, false).expect("load"));
    super::falcon_h1_tests::assert_batched_rows_match_solo(build);
}

/// The same on an mlx-lm conversion with both fold gaps (#3806): native
/// batched decode takes its values from the same `v_proj` input scaling and
/// its biases from the same load-time fold as the single-row path.
#[test]
fn falcon_h1_batched_decode_closes_mlx_lm_fold_gaps() {
    let _guard = mlx_test_guard();
    let build = || {
        let converted = mlx_lm_conversion(&raw_hf_weights(false, true), &MUP);
        Pooled::new(load(&converted, &MUP, false, true).expect("load"))
    };
    super::falcon_h1_tests::assert_batched_rows_match_solo(build);
}

fn load_err(host: &Host, config: serde_json::Value) -> String {
    let args: ModelArgs = serde_json::from_value(config).expect("parse config");
    match FalconH1Model::from_weights(args, to_weight_map(host)) {
        Ok(_) => panic!("expected the load to be refused"),
        Err(e) => e,
    }
}

#[test]
fn falcon_h1_refuses_malformed_multiplier_lists() {
    let _guard = mlx_test_guard();
    let raw = raw_hf_weights(false, false);
    let mut config = config_json(&MUP, false, false);
    config["ssm_multipliers"] = serde_json::json!([0.5, 1.5, 0.75, 1.25]);
    let err = load_err(&raw, config);
    assert!(
        err.contains("ssm_multipliers") && err.contains("5 entries"),
        "{err}"
    );

    let mut config = config_json(&MUP, false, false);
    config["mlp_multipliers"] = serde_json::json!([0.9]);
    let err = load_err(&raw, config);
    assert!(
        err.contains("mlp_multipliers") && err.contains("2 entries"),
        "{err}"
    );

    let mut config = config_json(&MUP, false, false);
    config["embedding_multiplier"] = serde_json::json!(0.0);
    let err = load_err(&raw, config);
    assert!(err.contains("embedding_multiplier"), "{err}");

    // Two finite factors whose tied-head quotient overflows f32 (1e40) or
    // underflows to zero (2^-160, and 2^-150, half the smallest subnormal),
    // on either layout; the largest finite, the smallest normal and the
    // subnormal quotients (2^-127, 2^-149, both exact) still load.
    let tied = raw_hf_weights(true, false);
    for host in [tied.clone(), mlx_lm_conversion(&tied, &MUP)] {
        for (lm_head, embedding) in [
            (1e20, 1e-20),
            (2f64.powi(-60), 2f64.powi(100)),
            (2f64.powi(-100), 2f64.powi(50)),
        ] {
            let mut config = config_json(&MUP, true, false);
            config["lm_head_multiplier"] = serde_json::json!(lm_head);
            config["embedding_multiplier"] = serde_json::json!(embedding);
            let err = load_err(&host, config);
            assert!(
                err.contains("lm_head_multiplier") && err.contains("embedding_multiplier"),
                "{lm_head} / {embedding}: {err}"
            );
        }
        for (lm_head, embedding, ratio) in [
            (f32::MAX, 1.0, f32::MAX),
            (f32::MIN_POSITIVE, 1.0, f32::MIN_POSITIVE),
            (f32::MIN_POSITIVE, 2.0, f32::from_bits(0x0040_0000)),
            (2f32.powi(-100), 2f32.powi(49), f32::from_bits(1)),
            (0.0, 1.0, 0.0),
        ] {
            let mut config = config_json(&MUP, true, false);
            config["lm_head_multiplier"] = serde_json::json!(lm_head);
            config["embedding_multiplier"] = serde_json::json!(embedding);
            let args: ModelArgs = serde_json::from_value(config).expect("parse config");
            assert_eq!(args.tied_head_factor().to_bits(), ratio.to_bits());
            args.validate_multipliers()
                .unwrap_or_else(|e| panic!("{lm_head} / {embedding} is accepted: {e}"));
        }
    }
}

/// The tied head multiplies its logits by `lm_head / embedding` unless that
/// factor is exactly 1.0, on the single-row forward and on native batched
/// decode: one ulp above 1.0 (`1 + f32::EPSILON`) or below it (`1 - 2^-24`)
/// still scales every logit, bit for bit as `logits * factor`. Before #3806
/// both forwards skipped any factor within `f32::EPSILON` of 1.0.
#[test]
fn falcon_h1_tied_head_skips_its_logit_factor_only_at_exactly_one() {
    use mlxcel_core::cache::SequenceId;
    let _guard = mlx_test_guard();
    let raw = raw_hf_weights(true, false);
    let model = |lm_head: f32| {
        let mup = Mup {
            embedding: 1.0,
            lm_head,
            ..MUP
        };
        load(&raw, &mup, true, false).expect("load tied checkpoint")
    };
    let prefill = |model: &FalconH1Model| {
        let input = mlxcel_core::from_slice_i32(&PROMPT, &[1, PROMPT.len() as i32]);
        let mut caches = LanguageModel::make_caches(model);
        to_vec(&model.forward(&input, &mut caches, None))
    };
    let batched = |model: FalconH1Model| {
        let model = Pooled::new(model);
        let ids = [SequenceId::from_raw(2001), SequenceId::from_raw(2002)];
        let mut caches: Vec<_> = ids
            .iter()
            .map(|id| {
                model.prepare_sequence_state(*id);
                LanguageModel::make_caches(&model)
            })
            .collect();
        let mut refs: Vec<_> = caches.iter_mut().map(Vec::as_mut_slice).collect();
        let input = mlxcel_core::from_slice_i32(&[2, 3], &[2, 1]);
        to_vec(&model.forward_batched_with_ids(&input, Some(&ids), &mut refs, None))
    };
    let bits = |xs: &[f32]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let base_prefill = prefill(&model(1.0));
    let base_batched = batched(model(1.0));
    assert_eq!(base_prefill.len(), PROMPT.len() * VOCAB);
    assert_eq!(base_batched.len(), 2 * VOCAB);
    for factor in [1.0 + f32::EPSILON, 1.0 - f32::EPSILON / 2.0] {
        for (path, base, got) in [
            ("prefill", &base_prefill, prefill(&model(factor))),
            ("batched decode", &base_batched, batched(model(factor))),
        ] {
            assert!(
                base.iter().all(|x| x.is_finite() && *x != 0.0),
                "{path}: logits"
            );
            let want: Vec<f32> = base.iter().map(|x| x * factor).collect();
            assert_eq!(bits(&got), bits(&want), "{path}: logits * {factor}");
            assert!(
                got.iter().zip(base.iter()).all(|(g, b)| g != b),
                "{path}: a factor of {factor} must move every logit"
            );
        }
    }
}

/// A subnormal tied-head ratio is applied, not refused or flushed: at
/// `lm_head / embedding = 2^-126 / 2 = 2^-127` and `2^-110 / 2^20 = 2^-130`
/// (both exact), every logit of either layout, on prefill and on native
/// batched decode, is the logit of the same checkpoint with a ratio of 1.0
/// times the ratio, bit for bit wherever that product is a normal f32 (a
/// subnormal product may be flushed to zero by the backend). The second pair
/// puts every logit in the normal range, the first one only some of them
/// (`2 * 2^-127 = 2^-126`).
#[test]
fn falcon_h1_tied_head_applies_a_subnormal_logit_ratio() {
    use mlxcel_core::cache::SequenceId;
    let _guard = mlx_test_guard();
    let raw = raw_hf_weights(true, false);
    let prefill = |model: &FalconH1Model| {
        let input = mlxcel_core::from_slice_i32(&PROMPT, &[1, PROMPT.len() as i32]);
        let mut caches = LanguageModel::make_caches(model);
        to_vec(&model.forward(&input, &mut caches, None))
    };
    let batched = |model: FalconH1Model| {
        let model = Pooled::new(model);
        let ids = [SequenceId::from_raw(2101), SequenceId::from_raw(2102)];
        let mut caches: Vec<_> = ids
            .iter()
            .map(|id| {
                model.prepare_sequence_state(*id);
                LanguageModel::make_caches(&model)
            })
            .collect();
        let mut refs: Vec<_> = caches.iter_mut().map(Vec::as_mut_slice).collect();
        let input = mlxcel_core::from_slice_i32(&[2, 3], &[2, 1]);
        to_vec(&model.forward_batched_with_ids(&input, Some(&ids), &mut refs, None))
    };
    for (lm_head, embedding, all_normal) in [
        (f32::MIN_POSITIVE, 2.0, false),
        (2f32.powi(-110), 2f32.powi(20), true),
    ] {
        let ratio = lm_head / embedding;
        assert!(ratio != 0.0 && !ratio.is_normal(), "{ratio} is subnormal");
        for layout in ["raw HF", "mlx-lm"] {
            let model = |lm_head: f32| {
                let mup = Mup {
                    embedding,
                    lm_head,
                    ..MUP
                };
                let host = if layout == "raw HF" {
                    raw.clone()
                } else {
                    mlx_lm_conversion(&raw, &mup)
                };
                load(&host, &mup, true, false).expect("load tied checkpoint")
            };
            for (path, base, got) in [
                (
                    "prefill",
                    prefill(&model(embedding)),
                    prefill(&model(lm_head)),
                ),
                (
                    "batched decode",
                    batched(model(embedding)),
                    batched(model(lm_head)),
                ),
            ] {
                let case = format!("{layout} {path}, {lm_head} / {embedding}");
                assert_eq!(got.len(), base.len(), "{case}");
                assert!(base.iter().all(|x| x.is_finite()), "{case}: logits");
                let mut normal = 0;
                for (i, (g, b)) in got.iter().zip(&base).enumerate() {
                    // Exact: the ratio is a power of two.
                    let want = (f64::from(*b) * f64::from(ratio)) as f32;
                    if want.is_normal() {
                        normal += 1;
                        assert_eq!(g.to_bits(), want.to_bits(), "{case}: logit {i}");
                    } else {
                        assert!(
                            g.to_bits() == want.to_bits() || *g == 0.0,
                            "{case}: logit {i} is {g}, want {want} or a flushed zero"
                        );
                    }
                }
                eprintln!(
                    "{case}: {normal} of {} logits normal, all bit-exact",
                    base.len()
                );
                if all_normal {
                    assert_eq!(normal, base.len(), "{case}: every logit is normal");
                } else {
                    assert!(normal > 0, "{case}: some logit is normal");
                }
            }
        }
    }
}

#[test]
fn falcon_h1_refuses_mixed_conv_layouts() {
    let _guard = mlx_test_guard();
    let raw = raw_hf_weights(false, false);
    let mut mixed = raw.clone();
    let name = "model.layers.1.mamba.conv1d.weight".to_string();
    let (shape, data) = raw[&name].clone();
    mixed.insert(name, (vec![shape[0], shape[2], shape[1]], data));
    let err = load_err(&mixed, config_json(&MUP, false, false));
    assert!(err.contains("mixes conv1d layouts"), "{err}");
}

#[test]
fn falcon_h1_refuses_quantized_raw_layout() {
    let _guard = mlx_test_guard();
    let mut raw = raw_hf_weights(false, false);
    raw.insert(
        "model.layers.0.self_attn.o_proj.scales".to_string(),
        (vec![HIDDEN as i32, 1], vec![1.0; HIDDEN]),
    );
    let err = load_err(&raw, config_json(&MUP, false, false));
    assert!(
        err.contains("model.layers.0.self_attn.o_proj") && err.contains("quantized"),
        "{err}"
    );
}

#[test]
fn falcon_h1_refuses_in_proj_rows_that_disagree_with_config() {
    let _guard = mlx_test_guard();
    let raw = raw_hf_weights(false, false);
    let mut config = config_json(&MUP, false, false);
    // 2 * 8 + 2 * 64 + 4 = 148 rows expected, 146 stored; conv_dim is unchanged.
    config["mamba_n_heads"] = serde_json::json!(4);
    let err = load_err(&raw, config);
    assert!(
        err.contains("model.layers.0.mamba.in_proj.weight") && err.contains("148"),
        "{err}"
    );
}

/// Two Mamba2 groups, as `tiiuae/Falcon-H1-34B-Instruct` has
/// (`mamba_n_groups: 2`; the other released configs have 1). The B and C
/// segments are `mamba_n_groups * mamba_d_state` rows each, so an `in_proj`
/// fold that sized them by `mamba_d_state` alone would mis-scale rows here,
/// while the one-group cases above cannot tell the two apart.
#[test]
fn falcon_h1_two_groups_fold_in_proj_segments_on_both_layouts() {
    let _guard = mlx_test_guard();
    let two = Mup { groups: 2, ..MUP };

    // The oracle reads B/C per group, so the grouping changes its logits
    // well above f32 noise (about 4e-7), and a model that grouped heads
    // differently could not pass within TOL.
    let raw = raw_hf_weights(false, false);
    let gap = max_abs_diff(
        &hf_logits(&raw, &two, false, &PROMPT),
        &hf_logits(&raw, &MUP, false, &PROMPT),
    );
    assert!(
        gap > 5.0 * TOL,
        "groups 2 vs 1 move the oracle by only {gap}"
    );

    for bias in [false, true] {
        let raw = raw_hf_weights(false, bias);
        let model = load(&raw, &two, false, bias).expect("load raw two-group checkpoint");
        let label = format!("raw HF, two groups (biases {bias})");
        assert_matches_reference(&model, &raw, &two, false, &label);
    }

    for bias in [false, true] {
        let raw = raw_hf_weights(false, bias);
        let converted = mlx_lm_conversion(&raw, &two);
        let model = load(&converted, &two, false, bias).expect("load MLX two-group checkpoint");
        let label = format!("mlx-lm conversion, two groups (biases {bias})");
        assert_matches_reference(&model, &raw, &two, false, &label);
    }
}

#[test]
fn falcon_h1_refuses_conv1d_shapes_that_disagree_with_config() {
    let _guard = mlx_test_guard();
    // Rank 2 in one layer.
    let mut bad = raw_hf_weights(false, false);
    let name = "model.layers.1.mamba.conv1d.weight".to_string();
    let data = bad[&name].1.clone();
    bad.insert(name, (vec![CONV_DIM as i32, D_CONV as i32], data));
    let err = load_err(&bad, config_json(&MUP, false, false));
    assert!(
        err.contains("model.layers.1.mamba.conv1d.weight") && err.contains("[136, 1, 3]"),
        "{err}"
    );

    // conv_dim from the config (8 + 2 * 16 = 40) disagrees with the stored 136.
    let mut config = config_json(&MUP, false, false);
    config["mamba_d_state"] = serde_json::json!(16);
    let err = load_err(&raw_hf_weights(false, false), config);
    assert!(
        err.contains("mamba.conv1d.weight") && err.contains("[40, 1, 3]"),
        "{err}"
    );
}

/// `mamba_d_conv == 1` makes `conv1d` `[conv_dim, 1, 1]` in both layouts.
#[test]
fn falcon_h1_d_conv_one_is_refused_only_when_the_fold_matters() {
    let _guard = mlx_test_guard();
    let mut raw = raw_hf_weights(false, false);
    for layer in 0..LAYERS {
        let name = format!("model.layers.{layer}.mamba.conv1d.weight");
        raw.insert(name, (vec![CONV_DIM as i32, 1, 1], vec![0.3; CONV_DIM]));
    }
    let mut config = config_json(&MUP, false, false);
    config["mamba_d_conv"] = serde_json::json!(1);
    let err = load_err(&raw, config);
    assert!(
        err.contains("mamba_d_conv = 1") && err.contains("mamba.conv1d.weight"),
        "{err}"
    );

    // Every folded multiplier at 1.0: the layout question has no effect, so
    // the checkpoint loads (`key_multiplier` is runtime-only either way).
    let unit = Mup {
        embedding: 1.0,
        lm_head: 1.0,
        attention_in: 1.0,
        attention_out: 1.0,
        ssm_in: 1.0,
        ssm_out: 1.0,
        ssm: [1.0; 5],
        mlp: [1.0; 2],
        ..MUP
    };
    let mut config = config_json(&unit, false, false);
    config["mamba_d_conv"] = serde_json::json!(1);
    let args: ModelArgs = serde_json::from_value(config).expect("parse config");
    assert!(args.raw_fold_is_identity());
    if let Err(e) = FalconH1Model::from_weights(args, to_weight_map(&raw)) {
        panic!("unit multipliers with mamba_d_conv = 1 must load: {e}");
    }
}
