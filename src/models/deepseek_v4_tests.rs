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

//! Unit and reference-parity tests for the DeepSeek-V4 port.
//!
//! The numeric fixtures (`HC_*`, `YARN_FREQS`, `LSW_*`, `SSP_*`, `SC_*`,
//! `OC_*`) were computed in float64 by replaying the reference math from
//! `references/mlx-vlm/mlx_vlm/models/deepseek_v4/` (`_hc_split_sinkhorn_ops`,
//! `DeepseekV4RoPE.__init__`, `_limited_swiglu`, `_score_func`,
//! `_simple_compress_kv`, `_overlap_compress_kv`) outside MLX, so a port bug
//! and a fixture bug cannot share a cause.

use mlxcel_core::utils::array_to_vec_f32;
use mlxcel_core::weights::WeightMap;

use super::attention::{BAND_ROWS, MAX_UNSPLIT_ROWS};
use super::compress::{
    OverlapRows, PoolingCache, overlap_compress_kv, pool_visible_counts, simple_compress_kv,
};
use super::indexer::{Indexer, use_hierarchy};
use super::moe::{DeepseekV4MoE, LimitedMlp, MoEGate, limited_swiglu};
use super::rope::{V4Rope, v4_rope_base_freqs, v4_rope_padded_freqs};
use super::*;

// Deterministic pseudo-noise so quantization-free fixtures stay varied and
// finite without a random dependency.
fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (((state >> 8) as f32 / (1 << 24) as f32) - 0.5) * 0.5
        })
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let denom = e.abs().max(1.0);
        assert!(
            (a - e).abs() / denom < tol,
            "{what}[{i}]: got {a}, expected {e} (tol {tol})"
        );
    }
}

fn tiny_args_json() -> &'static str {
    r#"{
        "model_type": "deepseek_v4",
        "vocab_size": 32,
        "hidden_size": 8,
        "num_hidden_layers": 3,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "q_lora_rank": 6,
        "qk_rope_head_dim": 4,
        "o_groups": 2,
        "o_lora_rank": 4,
        "moe_intermediate_size": 8,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "num_hash_layers": 1,
        "norm_topk_prob": true,
        "scoring_func": "sqrtsoftplus",
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        "compress_ratios": [0, 128, 4],
        "compress_rope_theta": 160000.0,
        "sliding_window": 32,
        "hc_mult": 2,
        "hc_sinkhorn_iters": 3,
        "hc_eps": 1e-6,
        "index_n_heads": 2,
        "index_head_dim": 8,
        "index_topk": 4,
        "index_block": 2,
        "index_keep": 2,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_scaling": {"type": "yarn", "factor": 16, "original_max_position_embeddings": 65536,
                          "beta_fast": 32, "beta_slow": 1},
        "eos_token_id": 1
    }"#
}

fn tiny_args() -> ModelArgs {
    let args: ModelArgs = serde_json::from_str(tiny_args_json()).expect("tiny config parses");
    args.normalized().expect("tiny config validates")
}

fn put(weights: &mut WeightMap, name: &str, shape: &[i32], seed: u32) {
    let n: i32 = shape.iter().product();
    weights.insert(
        name.to_string(),
        mlxcel_core::from_slice_f32(&noise(n as usize, seed), shape),
    );
}

fn put_ones(weights: &mut WeightMap, name: &str, n: i32) {
    weights.insert(
        name.to_string(),
        mlxcel_core::from_slice_f32(&vec![1.0; n as usize], &[n]),
    );
}

/// A full raw-f32 weight map for [`tiny_args`], exercising the 2-D `wo_a`
/// reshape and the int64 `tid2eid` cast the real checkpoint needs.
fn tiny_weight_map(args: &ModelArgs) -> WeightMap {
    let mut w = WeightMap::new();
    let hidden = args.hidden_size as i32;
    let hc = args.hc_mult as i32;
    let mix = (2 + hc) * hc;
    let heads = args.num_attention_heads as i32;
    let head_dim = args.head_dim as i32;
    let q_lora = args.q_lora_rank as i32;
    let o_groups = args.o_groups as i32;
    let o_lora = args.o_lora_rank as i32;
    let experts = args.n_routed_experts as i32;
    let inter = args.moe_intermediate_size as i32;
    let idx_heads = args.index_n_heads as i32;
    let idx_hd = args.index_head_dim as i32;

    put(
        &mut w,
        "model.embed_tokens.weight",
        &[args.vocab_size as i32, hidden],
        1,
    );
    put_ones(&mut w, "model.norm.weight", hidden);
    put(&mut w, "model.hc_head.fn", &[hc, hc * hidden], 2);
    put(&mut w, "model.hc_head.base", &[hc], 3);
    put_ones(&mut w, "model.hc_head.scale", 1);
    put(
        &mut w,
        "lm_head.weight",
        &[args.vocab_size as i32, hidden],
        4,
    );

    for (i, &ratio) in args.compress_ratios.iter().enumerate() {
        let seed = (i as u32 + 2) * 1000;
        let p = format!("model.layers.{i}");
        put(
            &mut w,
            &format!("{p}.attn.wq_a.weight"),
            &[q_lora, hidden],
            seed + 1,
        );
        put_ones(&mut w, &format!("{p}.attn.q_norm.weight"), q_lora);
        put(
            &mut w,
            &format!("{p}.attn.wq_b.weight"),
            &[heads * head_dim, q_lora],
            seed + 2,
        );
        put(
            &mut w,
            &format!("{p}.attn.wkv.weight"),
            &[head_dim, hidden],
            seed + 3,
        );
        put_ones(&mut w, &format!("{p}.attn.kv_norm.weight"), head_dim);
        // 2-D on purpose: sanitize must reshape into [o_groups, o_lora, -1].
        put(
            &mut w,
            &format!("{p}.attn.wo_a.weight"),
            &[o_groups * o_lora, heads * head_dim / o_groups],
            seed + 4,
        );
        put(
            &mut w,
            &format!("{p}.attn.wo_b.weight"),
            &[hidden, o_groups * o_lora],
            seed + 5,
        );
        put(&mut w, &format!("{p}.attn.attn_sink"), &[heads], seed + 6);
        put_ones(&mut w, &format!("{p}.attn_norm.weight"), hidden);
        put_ones(&mut w, &format!("{p}.ffn_norm.weight"), hidden);
        for hc_name in ["attn_hc", "ffn_hc"] {
            put(
                &mut w,
                &format!("{p}.{hc_name}.fn"),
                &[mix, hc * hidden],
                seed + 7,
            );
            put(&mut w, &format!("{p}.{hc_name}.base"), &[mix], seed + 8);
            put_ones(&mut w, &format!("{p}.{hc_name}.scale"), 3);
        }
        if ratio > 0 {
            let out_dim = head_dim * if ratio == 4 { 2 } else { 1 };
            let c = format!("{p}.attn.compressor");
            put(
                &mut w,
                &format!("{c}.wkv.weight"),
                &[out_dim, hidden],
                seed + 9,
            );
            put(
                &mut w,
                &format!("{c}.wgate.weight"),
                &[out_dim, hidden],
                seed + 10,
            );
            put(
                &mut w,
                &format!("{c}.ape"),
                &[ratio as i32, out_dim],
                seed + 11,
            );
            put_ones(&mut w, &format!("{c}.norm.weight"), head_dim);
        }
        if ratio == 4 {
            let ix = format!("{p}.attn.indexer");
            put(
                &mut w,
                &format!("{ix}.wq_b.weight"),
                &[idx_heads * idx_hd, q_lora],
                seed + 12,
            );
            put(
                &mut w,
                &format!("{ix}.weights_proj.weight"),
                &[idx_heads, hidden],
                seed + 13,
            );
            let c = format!("{ix}.compressor");
            put(
                &mut w,
                &format!("{c}.wkv.weight"),
                &[2 * idx_hd, hidden],
                seed + 14,
            );
            put(
                &mut w,
                &format!("{c}.wgate.weight"),
                &[2 * idx_hd, hidden],
                seed + 15,
            );
            put(&mut w, &format!("{c}.ape"), &[4, 2 * idx_hd], seed + 16);
            put_ones(&mut w, &format!("{c}.norm.weight"), idx_hd);
        }
        put(
            &mut w,
            &format!("{p}.ffn.gate.weight"),
            &[experts, hidden],
            seed + 17,
        );
        if i < args.num_hash_layers {
            // int64 on purpose: the checkpoint ships the table as I64.
            let table: Vec<i64> = (0..args.vocab_size as i64 * 2)
                .map(|v| (v * 7 + 3) % i64::from(experts))
                .collect();
            w.insert(
                format!("{p}.ffn.gate.tid2eid"),
                mlxcel_core::from_slice_i64(&table, &[args.vocab_size as i32, 2]),
            );
        } else {
            put(
                &mut w,
                &format!("{p}.ffn.gate.e_score_correction_bias"),
                &[experts],
                seed + 18,
            );
        }
        for name in ["gate_proj", "up_proj", "down_proj"] {
            let (out, inp) = if name == "down_proj" {
                (hidden, inter)
            } else {
                (inter, hidden)
            };
            put(
                &mut w,
                &format!("{p}.ffn.switch_mlp.{name}.weight"),
                &[experts, out, inp],
                seed + 19,
            );
            put(
                &mut w,
                &format!("{p}.ffn.shared_experts.{name}.weight"),
                &[out, inp],
                seed + 20,
            );
        }
    }
    w
}

// ---------------------------------------------------------------------------
// Config parsing and validation.
// ---------------------------------------------------------------------------

#[test]
fn deepseek_v4_default_compress_ratios_match_reference_post_init() {
    let args: ModelArgs = serde_json::from_str(
        r#"{"model_type":"deepseek_v4","vocab_size":1000,"hidden_size":64,
            "num_hidden_layers":5,"num_attention_heads":8,"head_dim":16,
            "qk_rope_head_dim":4,"index_head_dim":8,"o_groups":2,"o_lora_rank":4,
            "q_lora_rank":8,"n_routed_experts":4,"num_experts_per_tok":2,
            "num_hash_layers":1}"#,
    )
    .expect("parse");
    let args = args.normalized().expect("normalize");
    assert_eq!(args.compress_ratios, vec![0, 128, 4, 128, 0]);
}

#[test]
fn deepseek_v4_config_rejects_hostile_values() {
    let base: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
    let cases: &[(&str, serde_json::Value)] = &[
        ("num_key_value_heads", serde_json::json!(2)),
        ("compress_ratios", serde_json::json!([0, 7, 4])),
        ("compress_ratios", serde_json::json!([0, 128])),
        ("scoring_func", serde_json::json!("softplus2")),
        ("num_experts_per_tok", serde_json::json!(5)),
        ("num_experts_per_tok", serde_json::json!(0)),
        ("hc_mult", serde_json::json!(0)),
        ("hc_eps", serde_json::json!(0.0)),
        ("o_groups", serde_json::json!(3)),
        ("head_dim", serde_json::json!(2)),
        ("qk_rope_head_dim", serde_json::json!(3)),
        (
            "rope_scaling",
            serde_json::json!({"type": "linear", "factor": 2}),
        ),
        ("sliding_window", serde_json::json!(0)),
        ("num_hash_layers", serde_json::json!(4)),
        ("index_block", serde_json::json!(0)),
        ("index_keep", serde_json::json!(0)),
        // Above i32::MAX: the cast to i32 truncates instead of failing, so
        // the ceiling has to be enforced at validation.
        ("hidden_size", serde_json::json!(4_294_967_296_u64)),
        ("index_topk", serde_json::json!(4_294_967_296_u64)),
    ];
    for (field, value) in cases {
        let mut cfg = base.clone();
        cfg[field] = value.clone();
        let args: ModelArgs = serde_json::from_value(cfg).expect("parse");
        assert!(
            args.normalized().is_err(),
            "config with hostile {field} was accepted"
        );
    }
    // Positive control: the unmodified config validates.
    let args: ModelArgs = serde_json::from_value(base).expect("parse");
    assert!(args.normalized().is_ok());
}

#[test]
fn deepseek_v4_expert_quantization_override_is_per_path() {
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
    cfg["quantization"] = serde_json::json!({
        "group_size": 64, "bits": 4, "mode": "affine",
        "model.layers.0.ffn.switch_mlp.gate_proj":
            {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    });
    let args: ModelArgs = serde_json::from_value(cfg).expect("parse");
    let args = args.normalized().expect("validate");
    let (gs, bits, mode) = args.expert_quantization("model.layers.0.ffn.switch_mlp.gate_proj");
    assert_eq!((gs, bits, mode.as_str()), (32, 4, "mxfp4"));
    let (gs, bits, mode) = args.expert_quantization("model.layers.0.ffn.switch_mlp.up_proj");
    assert_eq!((gs, bits, mode.as_str()), (64, 4, "affine"));
}

#[test]
fn deepseek_v4_config_rejects_hostile_quantization_overrides() {
    for (group_size, bits, _) in crate::models::switch_layers::HOSTILE_QUANT_PARAMS {
        let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
        cfg["quantization"] = serde_json::json!({
            "group_size": 64, "bits": 4,
            "model.layers.0.ffn.switch_mlp.gate_proj":
                {"group_size": group_size, "bits": bits}
        });
        let args: ModelArgs = serde_json::from_value(cfg).expect("parse");
        assert!(
            args.normalized().is_err(),
            "hostile override ({group_size}, {bits}) was accepted"
        );
    }
    for mode in crate::models::switch_layers::HOSTILE_QUANT_MODES {
        let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
        cfg["quantization"] = serde_json::json!({
            "group_size": 64, "bits": 4,
            "model.layers.0.ffn.switch_mlp.gate_proj":
                {"group_size": 64, "bits": 4, "mode": mode}
        });
        let args: ModelArgs = serde_json::from_value(cfg).expect("parse");
        assert!(
            args.normalized().is_err(),
            "hostile override mode {mode:?} was accepted"
        );
    }
    // Positive control: a valid mxfp4 override passes.
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
    cfg["quantization"] = serde_json::json!({
        "group_size": 64, "bits": 4,
        "model.layers.0.ffn.switch_mlp.gate_proj":
            {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    });
    let args: ModelArgs = serde_json::from_value(cfg).expect("parse");
    assert!(args.normalized().is_ok());
}

// ---------------------------------------------------------------------------
// RoPE tables.
// ---------------------------------------------------------------------------

// Computed by replaying DeepseekV4RoPE.__init__ in float64:
// dims=8, base=160000, yarn factor=16, orig=65536, beta 32/1.
const YARN_FREQS: &[f32] = &[1.0, 20.0, 581.818_2, 21333.333];

#[test]
fn v4_rope_yarn_freqs_match_reference() {
    let scaling = RopeScalingV4 {
        scaling_type: Some("yarn".to_string()),
        factor: Some(16.0),
        original_max_position_embeddings: Some(65536),
        beta_fast: Some(32.0),
        beta_slow: Some(1.0),
    };
    let freqs = v4_rope_base_freqs(8, 160000.0, Some(&scaling)).expect("yarn freqs");
    assert_close(&freqs, YARN_FREQS, 1e-4, "yarn freqs");

    // No scaling: plain base**(2i/dims) wavelengths.
    let plain = v4_rope_base_freqs(4, 10000.0, None).expect("plain freqs");
    assert_close(&plain, &[1.0, 100.0], 1e-5, "plain freqs");
}

/// `v4_rope_base_freqs` is reachable directly from `ModelArgs::validate`
/// (there is no other guard on `qk_rope_head_dim` / `compress_rope_theta`
/// once they pass their own earlier, narrower checks), and separately from
/// any future caller that builds a `RopeScalingV4` by hand. The hostile-value
/// table in `deepseek_v4_config_rejects_hostile_values` only exercises the
/// "unsupported type" arm through a full config; the yarn-specific field
/// checks below have no coverage at all before this test.
#[test]
fn v4_rope_base_freqs_rejects_bad_dims_base_and_incomplete_yarn_scaling() {
    // `dims` must be a positive even number.
    assert!(v4_rope_base_freqs(0, 10000.0, None).is_err());
    assert!(v4_rope_base_freqs(-4, 10000.0, None).is_err());
    assert!(v4_rope_base_freqs(3, 10000.0, None).is_err(), "odd dims");

    // `base` must be finite and > 1.
    assert!(v4_rope_base_freqs(8, 1.0, None).is_err());
    assert!(v4_rope_base_freqs(8, 0.0, None).is_err());
    assert!(v4_rope_base_freqs(8, f32::NAN, None).is_err());
    assert!(v4_rope_base_freqs(8, f32::INFINITY, None).is_err());

    // A complete yarn block is the positive control every case below is one
    // field away from.
    let complete = RopeScalingV4 {
        scaling_type: Some("yarn".to_string()),
        factor: Some(16.0),
        original_max_position_embeddings: Some(65536),
        beta_fast: Some(32.0),
        beta_slow: Some(1.0),
    };
    assert!(v4_rope_base_freqs(8, 160000.0, Some(&complete)).is_ok());

    // A real checkpoint's `rope_scaling` block is caller-supplied JSON, not a
    // value this port controls, so `factor` / `original_max_position_embeddings`
    // arriving absent (rather than merely zero) is a real shape a `deepseek_yarn`
    // config can take.
    let mut missing_factor = complete.clone();
    missing_factor.factor = None;
    let err = v4_rope_base_freqs(8, 160000.0, Some(&missing_factor)).unwrap_err();
    assert!(err.contains("factor"), "error must name factor: {err}");

    let mut missing_orig = complete.clone();
    missing_orig.original_max_position_embeddings = None;
    let err = v4_rope_base_freqs(8, 160000.0, Some(&missing_orig)).unwrap_err();
    assert!(
        err.contains("original_max_position_embeddings"),
        "error must name the missing field: {err}"
    );

    let mut zero_factor = complete.clone();
    zero_factor.factor = Some(0.0);
    assert!(v4_rope_base_freqs(8, 160000.0, Some(&zero_factor)).is_err());

    let mut negative_factor = complete.clone();
    negative_factor.factor = Some(-1.0);
    assert!(v4_rope_base_freqs(8, 160000.0, Some(&negative_factor)).is_err());

    let mut zero_orig = complete.clone();
    zero_orig.original_max_position_embeddings = Some(0);
    assert!(v4_rope_base_freqs(8, 160000.0, Some(&zero_orig)).is_err());

    // `"deepseek_yarn"` is the alias the reference also accepts; anything
    // else is rejected.
    let mut aliased = complete.clone();
    aliased.scaling_type = Some("deepseek_yarn".to_string());
    assert!(v4_rope_base_freqs(8, 160000.0, Some(&aliased)).is_ok());

    let mut unsupported = complete;
    unsupported.scaling_type = Some("linear".to_string());
    let err = v4_rope_base_freqs(8, 160000.0, Some(&unsupported)).unwrap_err();
    assert!(
        err.contains("linear"),
        "error must name the unsupported type: {err}"
    );
}

#[test]
fn v4_rope_padded_freqs_prefix_negate_and_scale() {
    let base = vec![1.0_f32, 20.0];
    // head_dim 12, dims 4 -> 4 leading inf pairs.
    let fwd = v4_rope_padded_freqs(&base, 4, 12, 1, false).expect("fwd");
    assert_eq!(fwd.len(), 6);
    assert!(fwd[..4].iter().all(|v| v.is_infinite() && *v > 0.0));
    assert_close(&fwd[4..], &[1.0, 20.0], 1e-6, "fwd tail");

    let inv = v4_rope_padded_freqs(&base, 4, 12, 1, true).expect("inv");
    assert_close(&inv[4..], &[-1.0, -20.0], 1e-6, "inverse tail negated");
    // The inf prefix must NOT be negated into -inf (a -inf frequency would
    // rotate; the reference negates only after padding decides the pairs).
    assert!(inv[..4].iter().all(|v| v.is_infinite() && *v > 0.0));

    let pooled = v4_rope_padded_freqs(&base, 4, 4, 4, false).expect("pooled");
    assert_close(&pooled, &[0.25, 5.0], 1e-6, "freq_scale divides the table");
}

#[test]
fn v4_rope_forward_then_inverse_is_identity() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let rope = V4Rope::new(4, 10000.0, None, 1, &[(8, false), (8, true)]).expect("rope");
    let x = mlxcel_core::from_slice_f32(&noise(2 * 8, 7), &[1, 1, 2, 8]);
    let roped = rope.apply(&x, 37, false);
    let back = rope.apply(&roped, 37, true);
    assert_close(
        &array_to_vec_f32(&back),
        &array_to_vec_f32(&x),
        1e-4,
        "rope inverse undoes forward",
    );
    // And the rotation must actually do something at a nonzero offset.
    let moved = array_to_vec_f32(&roped);
    let orig = array_to_vec_f32(&x);
    assert!(
        moved.iter().zip(&orig).any(|(a, b)| (a - b).abs() > 1e-3),
        "rope at offset 37 must rotate the tail lanes"
    );
    // Leading (nope) lanes are inf-frequency and must be untouched.
    assert_close(&moved[..4], &orig[..4], 1e-6, "nope lanes unrotated");
}

// ---------------------------------------------------------------------------
// HyperConnections: float64 replay of `_hc_split_sinkhorn_ops` with
// hc=4, hidden=2, iters=5, eps=1e-6 over HC_X and the HC_FN/BASE/SCALE
// parameters below.
// ---------------------------------------------------------------------------

const HC_X: &[f32] = &[0.5, -1.0, 1.5, 0.25, -0.75, 2.0, 0.1, -0.3];
const HC_POST: &[f32] = &[0.82569532, 0.78207842, 0.764_055_8, 0.772_175_2];
const HC_COMB: &[f32] = &[
    0.17882462, 0.21570121, 0.26847933, 0.33699383, 0.18062745, 0.23122135, 0.27858402, 0.30956618,
    0.27885287, 0.27492428, 0.2457538, 0.20046805, 0.36169405, 0.27815216, 0.20718185, 0.15297094,
];
const HC_COLLAPSED: &[f32] = &[0.7802578, 0.36594218];
const HC_SCALE: &[f32] = &[1.1, 0.9, 1.3];

fn hc_fixture_weights() -> WeightMap {
    let hc = 4;
    let d = 2;
    let mix = (2 + hc) * hc;
    let fn_vals: Vec<f32> = (0..mix)
        .flat_map(|i| {
            (0..hc * d).map(move |j| ((0.3 * i as f64 + 0.7 * j as f64).sin() * 0.5) as f32)
        })
        .collect();
    let base_vals: Vec<f32> = (0..mix)
        .map(|i| ((0.11 * i as f64).cos() * 0.2) as f32)
        .collect();
    let mut w = WeightMap::new();
    w.insert(
        "hc.fn".to_string(),
        mlxcel_core::from_slice_f32(&fn_vals, &[mix, hc * d]),
    );
    w.insert(
        "hc.base".to_string(),
        mlxcel_core::from_slice_f32(&base_vals, &[mix]),
    );
    w.insert(
        "hc.scale".to_string(),
        mlxcel_core::from_slice_f32(HC_SCALE, &[3]),
    );
    w
}

#[test]
fn hyper_connection_matches_reference_sinkhorn_math() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let weights = hc_fixture_weights();
    let hc = hyper::HyperConnection::from_weights(&weights, "hc", 2, 4, 5, 1e-6, 1e-6)
        .expect("hc fixture loads");
    let x = mlxcel_core::from_slice_f32(HC_X, &[1, 1, 4, 2]);
    let (collapsed, post, comb) = hc.forward(&x);
    assert_close(
        &array_to_vec_f32(&collapsed),
        HC_COLLAPSED,
        2e-4,
        "hc collapsed",
    );
    assert_close(&array_to_vec_f32(&post), HC_POST, 2e-4, "hc post");
    let comb_v = array_to_vec_f32(&comb);
    assert_close(&comb_v, HC_COMB, 2e-4, "hc comb");
    // Sinkhorn output must be near doubly stochastic.
    for r in 0..4 {
        let row: f32 = comb_v[r * 4..(r + 1) * 4].iter().sum();
        assert!((row - 1.0).abs() < 1e-3, "comb row {r} sums to {row}");
        let col: f32 = (0..4).map(|c| comb_v[c * 4 + r]).sum();
        assert!((col - 1.0).abs() < 1e-3, "comb col {r} sums to {col}");
    }
}

#[test]
fn hc_expand_folds_output_back_into_widened_residual() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let weights = hc_fixture_weights();
    let hc = hyper::HyperConnection::from_weights(&weights, "hc", 2, 4, 5, 1e-6, 1e-6)
        .expect("hc fixture loads");
    let residual = mlxcel_core::from_slice_f32(HC_X, &[1, 1, 4, 2]);
    let (_, post, comb) = hc.forward(&residual);
    let x_out = mlxcel_core::from_slice_f32(&[0.3, -0.6], &[1, 1, 2]);
    let expanded = hyper::hc_expand(&x_out, &residual, &post, &comb);
    let got = array_to_vec_f32(&expanded);

    let post_v = array_to_vec_f32(&post);
    let comb_v = array_to_vec_f32(&comb);
    let x_v = [0.3_f32, -0.6];
    let mut expected = vec![0.0_f32; 8];
    for h in 0..4 {
        for d in 0..2 {
            // comb.T @ residual: entry [h][r] of comb.T is comb[r][h].
            let mixed: f32 = (0..4).map(|r| comb_v[r * 4 + h] * HC_X[r * 2 + d]).sum();
            expected[h * 2 + d] = post_v[h] * x_v[d] + mixed;
        }
    }
    assert_close(&got, &expected, 2e-4, "hc_expand");
}

/// With one routed expert the branch skips the gate and the gather, and must
/// return what they return. More experts keep the general path.
#[test]
fn single_routed_expert_matches_the_gated_path() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("json");
    cfg["n_routed_experts"] = serde_json::json!(1);
    cfg["num_experts_per_tok"] = serde_json::json!(1);
    let args: ModelArgs = serde_json::from_value(cfg).expect("config");
    let args = args.normalized().expect("valid");
    let weights = super::sanitize::sanitize_weights(&tiny_weight_map(&args), &args).expect("map");
    let ids = mlxcel_core::from_slice_i32(&[3, 1, 4, 1, 5, 9], &[2, 3]);
    let x = mlxcel_core::from_slice_f32(&noise(48, 77), &[2, 3, 8]);
    for layer in 1..3 {
        let prefix = format!("model.layers.{layer}.ffn");
        let moe = DeepseekV4MoE::from_weights(&weights, &args, &prefix, layer).expect("moe");
        let (shortcut, general) = moe.routed_both_ways(&x, &ids);
        let shortcut = shortcut.expect("one dense expert takes the shortcut");
        assert_eq!(mlxcel_core::array_shape(&shortcut), [2, 3, 8]);
        assert_close(
            &array_to_vec_f32(&shortcut),
            &array_to_vec_f32(&general),
            1e-6,
            "single expert",
        );
        // The residual keeps its dtype when the expert ships a wider one.
        let narrow = mlxcel_core::astype(&x, mlxcel_core::dtype::BFLOAT16);
        let (shortcut, general) = moe.routed_both_ways(&narrow, &ids);
        for out in [&shortcut.expect("shortcut"), &general] {
            assert_eq!(mlxcel_core::array_dtype(out), mlxcel_core::dtype::BFLOAT16);
        }
    }

    let args = tiny_args();
    let weights = super::sanitize::sanitize_weights(&tiny_weight_map(&args), &args).expect("map");
    let moe = DeepseekV4MoE::from_weights(&weights, &args, "model.layers.1.ffn", 1).expect("moe");
    assert!(moe.routed_both_ways(&x, &ids).0.is_none());
}

/// The shortcut also serves a quantized expert, tensor scale included.
#[test]
fn single_nvfp4_expert_matches_the_gated_path() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("json");
    for (key, value) in [
        ("hidden_size", 32),
        ("moe_intermediate_size", 64),
        ("n_routed_experts", 1),
        ("num_experts_per_tok", 1),
    ] {
        cfg[key] = value.into();
    }
    cfg["quantization"] = serde_json::json!({"group_size": 16, "bits": 4, "mode": "nvfp4"});
    let args: ModelArgs = serde_json::from_value(cfg).expect("config");
    let args = args.normalized().expect("valid");
    let mut weights =
        super::sanitize::sanitize_weights(&tiny_weight_map(&args), &args).expect("map");
    let prefix = "model.layers.1.ffn";
    for (proj, scale) in [("gate_proj", 0.5), ("up_proj", 2.0), ("down_proj", 0.25)] {
        let path = format!("{prefix}.switch_mlp.{proj}");
        let dense = &weights[&format!("{path}.weight")];
        let packed = mlxcel_core::quantize_weights_with_mode(dense, 16, 4, "nvfp4");
        for (leaf, plane) in [
            ("weight", mlxcel_core::quantized_weights_w(&packed)),
            ("scales", mlxcel_core::quantized_weights_scales(&packed)),
            (
                "inv_global_scale",
                mlxcel_core::from_slice_f32(&[scale], &[1]),
            ),
        ] {
            weights.insert(format!("{path}.{leaf}"), plane);
        }
    }
    let moe = DeepseekV4MoE::from_weights(&weights, &args, prefix, 1).expect("moe");
    let ids = mlxcel_core::from_slice_i32(&[3, 1, 4, 1, 5, 9], &[1, 6]);
    let x = mlxcel_core::from_slice_f32(&noise(6 * 32, 77), &[1, 6, 32]);
    let (shortcut, general) = moe.routed_both_ways(&x, &ids);
    let general = array_to_vec_f32(&general);
    assert!(general.iter().any(|v| v.abs() > 1e-3));
    let shortcut = array_to_vec_f32(&shortcut.expect("one expert takes the shortcut"));
    assert_close(&shortcut, &general, 1e-5, "nvfp4 expert");
}

/// Every query lands in one band, and a band starts at the oldest key any of
/// its queries sees: position `p` sees the keys in `(p - window, p]`. That
/// holds for the smallest and the largest window a config may declare; an i32
/// that wraps would hand `slice_axis` a negative index, which it counts from
/// the end.
#[test]
fn window_bands_cover_every_query_and_its_window() {
    for (length, history, window) in [
        (1, 0, 4),
        (300, 0, 32),
        (257, 31, 32),
        (128, 5, 256),
        (900, 255, 256),
        (300, 0, 1),
        (300, 40, i32::MAX),
    ] {
        for rows in [2, 128, i32::MAX] {
            let mut next = 0;
            for (start, end, first) in super::window_bands(length, history, window, rows) {
                assert_eq!(start, next);
                assert!(end > start && end - start <= rows);
                let oldest = (0..history + end)
                    .find(|key| (start..end).any(|query| history + query - key < window));
                assert_eq!(
                    Some(first),
                    oldest,
                    "{length} after {history}, {start}..{end}"
                );
                next = end;
            }
            assert_eq!(next, length);
        }
    }
    let last = super::window_bands(300, i32::MAX - 300, 1, BAND_ROWS).last();
    assert_eq!(last, Some((256, 300, i32::MAX - 44)));
}

/// A long prefill chunk is scored in bands (#4628), which must return what
/// one pass over all of the keys returns: for a window narrower and wider than
/// a band and at both ends of the accepted range, fresh and continued, last
/// bands from one row to a full band, two sequences, and pooled rows that are
/// absent, attended densely, or picked by `index_topk`.
#[test]
fn banded_attention_matches_one_pass_over_all_keys() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for window in [32, BAND_ROWS + 72, 1, i32::MAX] {
        let mut args = tiny_args();
        args.sliding_window = window as usize;
        let weights = super::sanitize::sanitize_weights(&tiny_weight_map(&args), &args).unwrap();
        for layer in 0..3 {
            let prefix = format!("model.layers.{layer}.attn");
            let attn = V4Attention::from_weights(&weights, &args, &prefix, layer).expect("attn");
            for (b, l, history) in [
                (1, 2 * BAND_ROWS + 1, 0),
                (2, 2 * BAND_ROWS + 44, 5),
                (1, 3 * BAND_ROWS, BAND_ROWS + 71),
                (1, 3 * BAND_ROWS + 8, BAND_ROWS + 71),
            ] {
                // The cache keeps at most `window - 1` rows.
                let history = history.min(window - 1);
                // Wide enough that one missing key moves some output of every
                // case by 3.6e-3 or more, so the tolerance can leave room for
                // CUDA's TF32 matmuls.
                let normal = |shape: &[i32], seed| {
                    let n: i32 = shape.iter().product();
                    let values: Vec<f32> =
                        noise(n as usize, seed).iter().map(|v| v * 8.0).collect();
                    mlxcel_core::from_slice_f32(&values, shape)
                };
                assert!(l > MAX_UNSPLIT_ROWS);
                let q = normal(&[b, 2, l, 8], 11);
                let kv = normal(&[b, 1, history + l, 8], 12);
                let mask = create_sliding_window_prefill_mask(l, history, window);
                // Keys the cache does not hold are cut off the front.
                let wide = create_sliding_window_prefill_mask(l, history + 3, window);
                let pool_sizes: &[i32] = if layer == 0 { &[0] } else { &[3, 20] };
                for &np in pool_sizes {
                    let pooled = (np > 0).then(|| normal(&[b, np, 8], 13));
                    let k = np.min(args.index_topk as i32);
                    let topk = (layer == 2).then(|| {
                        let picks: Vec<i32> = (0..b * l)
                            .flat_map(|row| (0..k).map(move |i| (row + i) % np))
                            .collect();
                        mlxcel_core::from_slice_i32(&picks, &[b, l, k])
                    });
                    let pool_mask = super::compress::pool_mask_additive(l, 16, 8, np);
                    let run = |banded: bool| {
                        let (pooled, topk) = (pooled.as_deref(), topk.as_deref());
                        let pool_mask = pool_mask.as_deref();
                        let out = if banded {
                            attn.attend(&q, &kv, Some(&wide), pooled, topk, pool_mask)
                        } else {
                            attn.attend_rows(&q, &kv, Some(&mask), pooled, topk, pool_mask)
                        };
                        assert_eq!(mlxcel_core::array_shape(&out), [b, 2, l, 8]);
                        array_to_vec_f32(&out)
                    };
                    let what = format!(
                        "window {window}, layer {layer}, {b} x {l} after {history}, {np} pooled"
                    );
                    assert_close(&run(true), &run(false), 1e-3, &what);
                }
            }
        }
    }
}

/// The same through the whole model: a prompt chunk longer than a band, fresh
/// and continued, against chunks too short to be split, and against the
/// read-only forward.
#[test]
fn tiny_model_long_chunk_matches_chunks_shorter_than_a_band() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut args = tiny_args();
    // Keeps every pooled row in the softmax: past `index_topk`, equal scores
    // may be picked differently by differently shaped calls.
    args.index_topk = 512;
    let (head, len) = (5, 2 * BAND_ROWS + 44);
    let ids: Vec<i32> = (0..2 * (head + len))
        .map(|v| (v * 7 + v / 31) % 31)
        .collect();
    let ids = mlxcel_core::from_slice_i32(&ids, &[2, head + len]);
    for window in [32, BAND_ROWS + 72, 1, i32::MAX] {
        args.sliding_window = window as usize;
        let model = DeepSeekV4Model::from_weights(&tiny_weight_map(&args), &args).unwrap();
        let run = |ends: &[i32]| {
            let mut caches = model.make_internal_caches();
            let mut start = 0;
            let mut logits = Vec::new();
            for &end in ends {
                let rows = mlxcel_core::utils::slice_axis(&ids, 1, start, end);
                logits.push(model.forward_with_caches(&rows, &mut caches));
                start = end;
            }
            let logits: Vec<_> = logits.iter().map(|l| &**l).collect();
            mlxcel_core::concatenate_many(&logits, 1)
        };
        let short: Vec<i32> = (1..=4).map(|i| (i * 100).min(head + len)).collect();
        let short = array_to_vec_f32(&run(&short));
        for ends in [&[head + len][..], &[head, head + len]] {
            let what = format!("window {window}, chunks up to {ends:?}");
            assert_close(&array_to_vec_f32(&run(ends)), &short, 3e-3, &what);
        }

        let row = mlxcel_core::utils::slice_axis(&ids, 0, 0, 1);
        let mut sequence = model.new_canvas_sequence();
        let prompt = mlxcel_core::utils::slice_axis(&row, 1, 0, head);
        let _ = model.forward_with_caches(&prompt, &mut sequence.caches);
        let rest = mlxcel_core::utils::slice_axis(&row, 1, head, head + len);
        let read = array_to_vec_f32(&model.read_causal(&rest, &sequence).0);
        let written = &short[(head * 32) as usize..((head + len) * 32) as usize];
        assert_close(&read, written, 3e-3, &format!("window {window}, read-only"));
    }
}

/// The fused kernels against the graph ops at the real iteration count: for
/// several rows and more channels than one threadgroup has threads, for a
/// single narrow row, whose `post` MLX passes in another address space, and
/// for the `hc_eps` of 0 that GLM5-Next configs may declare.
#[test]
fn fused_hyper_connection_kernels_match_graph_ops() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !mlxcel_core::hc_kernels_available() {
        eprintln!("skipped: no fused HyperConnection kernel on this backend");
        return;
    }
    for (b, l, d, eps) in [(2, 3, 1032, 1e-6), (1, 1, 8, 1e-6), (2, 3, 16, 0.0)] {
        check_fused_hyper_connection(b, l, d, eps);
    }
    // MLX passes fewer than 8 elements as `constant`, which `hc_expand` cannot
    // load as vectors.
    let narrow = mlxcel_core::from_slice_f32(&[1.0; 16], &[1, 1, 4, 4]);
    assert!(!hyper::fused_state_eligible(&narrow));
}

/// The kernels launch 256 threads per token and index the state in 32 bits. A
/// pass past either limit would wrap, so it keeps the graph ops, and the
/// launchers refuse it. The states here are shapes only, never evaluated.
#[test]
fn a_state_too_large_for_one_launch_keeps_the_graph_ops() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !mlxcel_core::hc_kernels_available() {
        eprintln!("skipped: no fused HyperConnection kernel on this backend");
        return;
    }
    let zeros = |shape: &[i32]| mlxcel_core::zeros(shape, mlxcel_core::dtype::FLOAT32);
    let (scale, base) = (zeros(&[3]), zeros(&[24]));
    for (d, most) in [(8, (1 << 23) - 1), (4096, (1 << 19) - 1)] {
        for (l, fits) in [(most, true), (most + 1, false), (i32::MAX, false)] {
            let state = zeros(&[1, l, 4, d]);
            assert_eq!(hyper::fused_state_eligible(&state), fits, "{l} x {d}");
            let mut out = [UniquePtr::null(), UniquePtr::null(), UniquePtr::null()];
            let [collapsed, post, comb] = &mut out;
            let mixes = zeros(&[1, l, 24]);
            let collapse = mlxcel_core::hc_collapse_fused(
                &state, &mixes, &scale, &base, 20, 1e-6, collapsed, post, comb,
            );
            assert_eq!(collapse.is_ok(), fits, "collapse {l} x {d}");
            let (x, post, comb) = (zeros(&[1, l, d]), zeros(&[1, l, 4]), zeros(&[1, l, 4, 4]));
            let expand = mlxcel_core::hc_expand_fused(&x, &state, &post, &comb);
            assert_eq!(expand.is_ok(), fits, "expand {l} x {d}");
        }
    }
}

/// The round count of a config is a loop bound on the GPU. GLM5-Next and
/// DeepSeek-V4.1 do not check it themselves, and a count past 32 bits used to
/// be cut to its low half.
#[test]
fn an_implausible_sinkhorn_round_count_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let weights = hc_fixture_weights();
    let load = |iters| {
        hyper::HyperConnection::from_weights(&weights, "hc", 2, 4, iters, 1e-6, 1e-6).map(|_| ())
    };
    assert_eq!(load(hyper::MAX_SINKHORN_ITERS), Ok(()));
    for iters in [hyper::MAX_SINKHORN_ITERS + 1, (1 << 32) + 20] {
        let err = load(iters).unwrap_err();
        assert!(
            err.contains(&format!("hc_sinkhorn_iters ({iters})")),
            "{err}"
        );
    }
}

fn check_fused_hyper_connection(b: i32, l: i32, d: i32, eps: f32) {
    let noise = |n: i32, scale: f32, seed: u32| -> Vec<f32> {
        let unit = noise(n as usize, seed);
        unit.iter().map(|v| v * 2.0 * scale).collect()
    };
    let mut w = WeightMap::new();
    let mut put = |name: &str, v: &[f32], shape: &[i32]| {
        w.insert(name.to_string(), mlxcel_core::from_slice_f32(v, shape));
    };
    put("hc.fn", &noise(24 * 4 * d, 0.1, 1), &[24, 4 * d]);
    put("hc.base", &noise(24, 4.0, 2), &[24]);
    put("hc.scale", &[0.7, 1.3, 0.9], &[3]);
    let load = |w: &WeightMap| {
        hyper::HyperConnection::from_weights(w, "hc", d, 4, 20, eps, 1e-6).expect("hc loads")
    };
    let hc = load(&w);
    // GLM5-Next ships `fn` in bf16.
    let narrow = mlxcel_core::astype(&w["hc.fn"], mlxcel_core::dtype::BFLOAT16);
    w.insert("hc.fn".to_string(), narrow);
    let narrow = load(&w);
    for (dtype, tol) in [
        (mlxcel_core::dtype::FLOAT32, 1e-5),
        (mlxcel_core::dtype::BFLOAT16, 1.6e-2),
        (mlxcel_core::dtype::FLOAT16, 2e-3),
    ] {
        let cast = |v: &[f32], shape: &[i32]| {
            mlxcel_core::astype(&mlxcel_core::from_slice_f32(v, shape), dtype)
        };
        let state = cast(&noise(b * l * 4 * d, 3.0, 3), &[b, l, 4, d]);
        let v =
            |a: &MlxArray| array_to_vec_f32(&mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32));
        // `hc_expand` takes its kernel on the same condition.
        assert!(hyper::fused_state_eligible(&state));
        for hc in [&narrow, &hc] {
            assert!(hc.fused_eligible(&state));
            let (got, post, comb) = hc.forward(&state);
            let (want, want_post, want_comb) = hc.forward_ops(&state);
            assert_eq!(mlxcel_core::array_dtype(&got), dtype);
            assert_eq!(mlxcel_core::array_shape(&got), [b, l, d]);
            assert_close(&v(&got), &v(&want), tol, "collapsed");
            assert_close(&v(&post), &v(&want_post), 1e-5, "post");
            assert_close(&v(&comb), &v(&want_comb), 1e-5, "comb");
        }

        let (_, post, comb) = hc.forward_ops(&state);
        let out = cast(&noise(b * l * d, 2.0, 4), &[b, l, d]);
        let got = hyper::hc_expand(&out, &state, &post, &comb);
        let want = hyper::hc_expand_ops(&out, &state, &post, &comb);
        assert_eq!(mlxcel_core::array_dtype(&got), dtype);
        assert_close(&v(&got), &v(&want), tol, "expanded");
    }
}

#[test]
fn hyper_head_collapse_is_sigmoid_gated_sum() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // fn = 0, base = 0, scale = 1 -> pre = sigmoid(0) + eps per lane, so the
    // head must collapse to (0.5 + eps) * sum over the widened axis.
    let mut w = WeightMap::new();
    w.insert(
        "head.fn".to_string(),
        mlxcel_core::from_slice_f32(&[0.0; 8], &[2, 4]),
    );
    w.insert(
        "head.base".to_string(),
        mlxcel_core::from_slice_f32(&[0.0; 2], &[2]),
    );
    w.insert(
        "head.scale".to_string(),
        mlxcel_core::from_slice_f32(&[1.0], &[1]),
    );
    let head = hyper::HyperHead::from_weights(&w, "head", 2, 2, 1e-6, 1e-6).expect("head");
    let x = mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]);
    let out = array_to_vec_f32(&head.forward(&x));
    assert_close(
        &out,
        &[(1.0 + 3.0) * 0.500001, (2.0 + 4.0) * 0.500001],
        1e-4,
        "hyper head",
    );
}

// ---------------------------------------------------------------------------
// Attention: ratio dispatch and load-time shape checks.
// ---------------------------------------------------------------------------

#[test]
fn attn_kind_for_ratio_maps_known_ratios_and_rejects_unknown() {
    assert_eq!(
        attention::AttnKind::for_ratio(0),
        Ok(attention::AttnKind::Local)
    );
    assert_eq!(
        attention::AttnKind::for_ratio(128),
        Ok(attention::AttnKind::Compressed)
    );
    assert_eq!(
        attention::AttnKind::for_ratio(4),
        Ok(attention::AttnKind::Sparse)
    );

    // `ModelArgs::validate` rejects any other ratio before a layer is ever
    // built, so this arm is defense in depth rather than a reachable load
    // path; it is still worth pinning directly since nothing else calls it
    // with an untrusted value.
    let err = attention::AttnKind::for_ratio(7).unwrap_err();
    assert!(
        err.contains('7'),
        "error must name the offending ratio: {err}"
    );
}

#[test]
fn attention_rejects_wrong_shaped_attn_sink() {
    let args = tiny_args();

    // Positive control: the honest `[num_attention_heads]` sink loads.
    let weights = tiny_weight_map(&args);
    DeepSeekV4Model::from_weights(&weights, &args).expect("honest attn_sink loads");

    // `dense_sdpa` reshapes this straight to `[1, h, 1, 1]` and adds it into
    // the softmax normalizer; a mismatched head count is an MLX throw at the
    // first forward pass rather than a load error without this check.
    let heads = args.num_attention_heads as i32;
    let mut weights = tiny_weight_map(&args);
    put(
        &mut weights,
        "model.layers.0.attn.attn_sink",
        &[heads + 1],
        61,
    );
    let err = DeepSeekV4Model::from_weights(&weights, &args)
        .err()
        .expect("wrong-length attn_sink must be rejected");
    assert!(
        err.contains("attn_sink"),
        "error must name the tensor: {err}"
    );
}

// ---------------------------------------------------------------------------
// Pooling cache and compressors.
// ---------------------------------------------------------------------------

#[test]
fn pooling_cache_prompt_then_decode_emits_full_windows_only() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut pool = PoolingCache::new(4);
    let vals: Vec<f32> = (0..12).map(|v| v as f32).collect(); // [1, 6, 2]
    let kv = mlxcel_core::from_slice_f32(&vals, &[1, 6, 2]);
    let gate = mlxcel_core::from_slice_f32(&vals, &[1, 6, 2]);

    // Prompt: 6 tokens = one full window + remainder 2, base offset 0.
    let (r_kv, _r_gate, base) = pool.accumulate_windows(&kv, &gate, 0);
    assert_eq!(mlxcel_core::array_shape(&r_kv), vec![1, 4, 2]);
    assert_eq!(base, 0);
    assert_eq!(pool.remainder, 2);
    assert_close(
        &array_to_vec_f32(&r_kv),
        &vals[..8],
        1e-6,
        "ready window rows",
    );

    // Decode token 7: window still incomplete.
    let t6 = mlxcel_core::from_slice_f32(&[12.0, 13.0], &[1, 1, 2]);
    let (r_kv, _, _) = pool.accumulate_windows(&t6, &t6, 6);
    assert_eq!(mlxcel_core::array_shape(&r_kv)[1], 0);
    assert_eq!(pool.remainder, 3);

    // Decode token 8 completes the window [4..8): base = 7 - 4 + 1 = 4.
    let t7 = mlxcel_core::from_slice_f32(&[14.0, 15.0], &[1, 1, 2]);
    let (r_kv, _, base) = pool.accumulate_windows(&t7, &t7, 7);
    assert_eq!(mlxcel_core::array_shape(&r_kv), vec![1, 4, 2]);
    assert_eq!(base, 4);
    assert_eq!(pool.remainder, 0);
    assert_close(
        &array_to_vec_f32(&r_kv),
        &[8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        1e-6,
        "decode-completed window",
    );

    // The pooled buffer grows only through update_and_fetch, which hands back
    // a borrow of the cache's own buffer rather than a copy of it.
    let px = mlxcel_core::from_slice_f32(&[1.0, 2.0], &[1, 1, 2]);
    let pooled = pool.update_and_fetch(px);
    assert_eq!(mlxcel_core::array_shape(pooled), vec![1, 1, 2]);
    assert_close(
        &array_to_vec_f32(pooled),
        &[1.0, 2.0],
        1e-6,
        "first pooled row",
    );
    let empty = mlxcel_core::zeros(&[1, 0, 2], mlxcel_core::dtype::FLOAT32);
    let pooled = pool.update_and_fetch(empty);
    assert_eq!(mlxcel_core::array_shape(pooled), vec![1, 1, 2]);
    // The empty append must not disturb the contents it borrows back.
    assert_close(
        &array_to_vec_f32(pooled),
        &[1.0, 2.0],
        1e-6,
        "empty append leaves the buffer intact",
    );
}

#[test]
fn pooling_cache_eval_state_is_safe_and_neutral_in_every_state() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // `eval_state` is a barrier, not a mutation: it must be callable in every
    // state the cache can be in, and a cache driven WITH it must emit exactly
    // what an identically driven cache without it emits.
    // 8 tokens of width 2: 2 to leave a remainder, then 6 to complete two
    // full ratio-4 windows across the remainder boundary.
    let vals: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let mut barriered = PoolingCache::new(4);
    let mut plain = PoolingCache::new(4);

    // Freshly constructed: all three buffers are `None`, so the barrier has
    // nothing to force and must still be a no-op rather than a panic.
    barriered.eval_state();
    assert_eq!(barriered.remainder, 0);

    // Prompt mode completing NO window: 2 tokens at ratio 4 only fill the
    // remainder buffer, so `pooled` is still `None` while `buf_kv` /
    // `buf_gate` now carry live `slice_update` chains.
    let head = mlxcel_core::from_slice_f32(&vals[..4], &[1, 2, 2]);
    let (r_kv, _, _) = barriered.accumulate_windows(&head, &head, 0);
    let (p_kv, _, _) = plain.accumulate_windows(&head, &head, 0);
    assert_eq!(mlxcel_core::array_shape(&r_kv)[1], 0);
    assert_eq!(mlxcel_core::array_shape(&p_kv)[1], 0);
    assert_eq!(barriered.remainder, 2);
    barriered.eval_state();
    assert_eq!(barriered.remainder, 2);

    // Prompt mode that DOES complete windows: 6 more tokens carry the
    // 2-token remainder to 8 usable rows, two full ratio-4 windows, base 0.
    let tail = mlxcel_core::from_slice_f32(&vals[4..], &[1, 6, 2]);
    let (r_kv, r_gate, base) = barriered.accumulate_windows(&tail, &tail, 2);
    let (p_kv, _, p_base) = plain.accumulate_windows(&tail, &tail, 2);
    assert_eq!(mlxcel_core::array_shape(&r_kv), vec![1, 8, 2]);
    assert_eq!(base, 0);
    assert_eq!(base, p_base);
    assert_eq!(barriered.remainder, 0);
    barriered.eval_state();
    assert_eq!(barriered.remainder, 0);
    // Forcing the buffers must not disturb the rows the call already emitted,
    // and the barriered cache must still agree with the plain one.
    assert_close(
        &array_to_vec_f32(&r_kv),
        &vals,
        1e-6,
        "windows survive the barrier",
    );
    assert_close(
        &array_to_vec_f32(&r_gate),
        &vals,
        1e-6,
        "gate windows survive the barrier",
    );
    assert_close(
        &array_to_vec_f32(&r_kv),
        &array_to_vec_f32(&p_kv),
        1e-6,
        "barriered cache emits what the plain one emits",
    );

    // With `pooled` populated: force it, then confirm the borrow reads back
    // unchanged and a later append still lands on top of it.
    let px = mlxcel_core::from_slice_f32(&[7.0, -3.0], &[1, 1, 2]);
    let pooled = barriered.update_and_fetch(px);
    assert_eq!(mlxcel_core::array_shape(pooled), vec![1, 1, 2]);
    barriered.eval_state();
    let px2 = mlxcel_core::from_slice_f32(&[1.5, 0.25], &[1, 1, 2]);
    let pooled = barriered.update_and_fetch(px2);
    assert_eq!(mlxcel_core::array_shape(pooled), vec![1, 2, 2]);
    assert_close(
        &array_to_vec_f32(pooled),
        &[7.0, -3.0, 1.5, 0.25],
        1e-6,
        "pooled rows survive the barrier and keep appending",
    );

    // And once more after a decode-mode accumulate, the state the real decode
    // loop leaves the cache in between completed windows.
    let t = mlxcel_core::from_slice_f32(&[2.0, -2.0], &[1, 1, 2]);
    let (r_kv, _, _) = barriered.accumulate_windows(&t, &t, 8);
    assert_eq!(mlxcel_core::array_shape(&r_kv)[1], 0);
    assert_eq!(barriered.remainder, 1);
    barriered.eval_state();
    assert_eq!(barriered.remainder, 1);
}

#[test]
fn pooling_cache_remainder_survives_an_overlapping_tail_write() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // A prompt-mode call that both completes a window across the previous
    // remainder AND leaves a new remainder reads the old remainder rows out of
    // `buf_kv` (lazily, through `r_kv`) and writes the new tail over the same
    // rows with `slice_update`. `eval_state` forces the buffer first, so the
    // update runs while `r_kv` still has to read the old rows. A backend that
    // writes the update into the old buffer in place (ROCm before #2052)
    // hands `r_kv` the new tail instead of the remainder it captured.
    // 2 tokens of width 2 leave remainder 2 at ratio 4; 7 more make 9: two
    // full windows (rows 0..8) and a new remainder of 1 written at row 0.
    // Hold the default device so a concurrent CPU-guarded test cannot move
    // this one off the GPU.
    let vals: Vec<f32> = (0..18).map(|v| v as f32).collect();
    let mut cache = PoolingCache::new(4);
    let head = mlxcel_core::from_slice_f32(&vals[..4], &[1, 2, 2]);
    let _ = cache.accumulate_windows(&head, &head, 0);
    cache.eval_state();
    assert_eq!(cache.remainder, 2);

    let tail = mlxcel_core::from_slice_f32(&vals[4..], &[1, 7, 2]);
    let (r_kv, r_gate, base) = cache.accumulate_windows(&tail, &tail, 2);
    assert_eq!(base, 0);
    assert_eq!(cache.remainder, 1);
    // The model's order: the cache barrier runs before anything reads the
    // windows this call returned.
    cache.eval_state();
    assert_close(
        &array_to_vec_f32(&r_kv),
        &vals[..16],
        1e-6,
        "completed windows keep the remainder rows they were built from",
    );
    assert_close(
        &array_to_vec_f32(&r_gate),
        &vals[..16],
        1e-6,
        "completed gate windows keep the remainder rows they were built from",
    );
}

#[test]
fn tiny_model_chunked_prefill_with_pool_remainder_matches_cpu() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Model-level form of the test above. A 14 + 4 split leaves a ratio-4
    // remainder of 2 after the first chunk, and the second chunk completes a
    // window across it while leaving a new remainder of 2, so the tail write
    // overlaps the rows the completed window reads. On ROCm before #2052 the
    // GPU wrote that tail into the buffer the window was still reading and
    // the logits moved. The same split on the CPU stream is the control.
    let args = tiny_args();
    let weights = tiny_weight_map(&args);
    let model = DeepSeekV4Model::from_weights(&weights, &args).expect("tiny model builds");
    let prompt: Vec<i32> = (0..18).map(|v| (v * 3 + 1) % 31).collect();

    let run = || {
        let mut caches = model.make_internal_caches();
        let chunk_a = mlxcel_core::from_slice_i32(&prompt[..14], &[1, 14]);
        let _ = model.forward_with_caches(&chunk_a, &mut caches);
        let chunk_b = mlxcel_core::from_slice_i32(&prompt[14..], &[1, 4]);
        let out = model.forward_with_caches(&chunk_b, &mut caches);
        array_to_vec_f32(&mlxcel_core::utils::slice_axis(&out, 1, 3, 4))
    };
    let on_default = run();
    let on_cpu = {
        let _guard = mlxcel_core::streams::DefaultDeviceGuard::cpu();
        run()
    };
    assert!(
        on_cpu.iter().all(|x| x.is_finite()),
        "CPU logits must be finite"
    );
    // On gfx1151 the fixed build agrees with the CPU within 1e-5 relative;
    // the old donation moved the first logit by about 9e-3 relative. 3e-3
    // leaves room for CUDA's default TF32 matmuls.
    assert_close(
        &on_default,
        &on_cpu,
        3e-3,
        "chunked prefill, default device vs CPU",
    );
}

#[test]
fn pool_visibility_counts_match_reference_make_mask() {
    // Query at absolute position offset + j sees pooled rows
    // < (offset + 1 + j) / ratio.
    assert_eq!(pool_visible_counts(4, 0, 4, 10), vec![0, 0, 0, 1]);
    assert_eq!(pool_visible_counts(3, 6, 4, 10), vec![1, 2, 2]);
    assert_eq!(pool_visible_counts(2, 100, 4, 3), vec![3, 3]);
}

// Float64 replay of `_simple_compress_kv` (nw=2, r=2, d=2).
const SC_KV: &[f32] = &[0.5, -1.0, 1.0, 2.0, -0.5, 0.25, 2.0, -1.5];
const SC_GATE: &[f32] = &[0.2, -0.4, 0.6, 0.1, -0.3, 0.8, 0.4, 0.5];
const SC_APE: &[f32] = &[0.05, -0.1, 0.2, 0.3];
const SC_OUT: &[f32] = &[0.8170678, 1.1328485, 1.2514179, -0.66871358];

#[test]
fn simple_compress_matches_reference_math() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let kv = mlxcel_core::from_slice_f32(SC_KV, &[1, 2, 2, 2]);
    let gate = mlxcel_core::from_slice_f32(SC_GATE, &[1, 2, 2, 2]);
    let ape = mlxcel_core::from_slice_f32(SC_APE, &[2, 2]);
    let out = simple_compress_kv(&kv, &gate, &ape);
    assert_eq!(mlxcel_core::array_shape(&out), vec![1, 2, 2]);
    assert_close(&array_to_vec_f32(&out), SC_OUT, 2e-4, "simple compress");
}

// Float64 replay of `_overlap_compress_kv` (nw=2, r=2, d=4 -> out 2).
const OC_KV: &[f32] = &[
    0.5, -1.0, 0.3, 0.7, 1.0, 2.0, -0.2, 0.4, -0.5, 0.25, 0.9, -0.6, 2.0, -1.5, 0.1, 1.2,
];
const OC_GATE: &[f32] = &[
    0.2, -0.4, 0.5, -0.1, 0.6, 0.1, -0.7, 0.9, -0.3, 0.8, 0.2, 0.4, 0.4, 0.5, -0.2, 0.3,
];
const OC_APE: &[f32] = &[0.05, -0.1, 0.15, -0.2, 0.2, 0.3, -0.25, 0.1];
const OC_OUT: &[f32] = &[0.21600919, 0.46424951, 0.756_068_8, 0.713_791_5];

#[test]
fn overlap_compress_matches_reference_math() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let kv = mlxcel_core::from_slice_f32(OC_KV, &[1, 2, 2, 4]);
    let gate = mlxcel_core::from_slice_f32(OC_GATE, &[1, 2, 2, 4]);
    let ape = mlxcel_core::from_slice_f32(OC_APE, &[2, 4]);
    let out = overlap_compress_kv(&kv, &gate, &ape, None);
    assert_eq!(mlxcel_core::array_shape(&out), vec![1, 2, 2]);
    assert_close(&array_to_vec_f32(&out), OC_OUT, 2e-4, "overlap compress");
}

/// The second window on its own, given the first one's half, is the second
/// row of the two-window call.
#[test]
fn overlap_compress_continues_from_the_previous_window() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let half = |v: &[f32]| mlxcel_core::from_slice_f32(&[v[0], v[1], v[4], v[5]], &[1, 2, 2]);
    let previous = OverlapRows {
        kv: half(OC_KV),
        gate: half(OC_GATE),
    };
    let kv = mlxcel_core::from_slice_f32(&OC_KV[8..], &[1, 1, 2, 4]);
    let gate = mlxcel_core::from_slice_f32(&OC_GATE[8..], &[1, 1, 2, 4]);
    let ape = mlxcel_core::from_slice_f32(OC_APE, &[2, 4]);
    let out = overlap_compress_kv(&kv, &gate, &ape, Some(&previous));
    assert_close(
        &array_to_vec_f32(&out),
        &OC_OUT[2..],
        2e-4,
        "second window with its predecessor",
    );
}

/// How the batching tests below cut a token stream into forwards.
fn stream_cuts(len: i32) -> [(&'static str, Vec<i32>); 3] {
    let mut chunks = vec![5, 3, 6, 1, 7];
    chunks.push(len - chunks.iter().sum::<i32>());
    [
        ("one forward", vec![len]),
        ("chunks", chunks),
        ("single tokens", vec![1; len as usize]),
    ]
}

/// #4601: pooled rows depend on the tokens, not on how they were batched.
/// Without the carried window every row completed in a later call pools an
/// empty prefix instead of its predecessor.
#[test]
fn pooled_rows_do_not_depend_on_batching() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args();
    let ix = Indexer::from_weights(&indexer_fixture(&args), &args, "ix", 4).expect("indexer");
    let len = 34;
    let x = mlxcel_core::from_slice_f32(&noise((len * 8) as usize, 21), &[1, len, 8]);

    let mut whole: Option<Vec<f32>> = None;
    for (how, cuts) in stream_cuts(len) {
        let mut pool = PoolingCache::new(4);
        let mut at = 0;
        for n in cuts {
            let part = mlxcel_core::utils::slice_axis(&x, 1, at, at + n);
            let _ = ix.compressor.forward(&part, &mut pool, at);
            pool.eval_state();
            at += n;
        }
        assert_eq!(at, len);
        let rows = pool.pooled().expect("pooled rows");
        assert_eq!(mlxcel_core::array_shape(rows), vec![1, 8, 8]);
        let rows = array_to_vec_f32(rows);
        match &whole {
            None => whole = Some(rows),
            Some(whole) => assert_close(&rows, whole, 1e-5, how),
        }
    }
}

/// The same at model level, over scheduler-owned state: both pools of the
/// sparse layer and the logits agree, and the carried window goes back into
/// its slots after every forward.
#[test]
fn model_pooled_state_does_not_depend_on_batching() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args();
    let model = tiny_deepseek_v4_model();
    let len = 26;
    let tokens: Vec<i32> = (0..len).map(|v| (v * 3 + 1) % 31).collect();

    let mut whole: Option<Vec<Vec<f32>>> = None;
    for (how, cuts) in stream_cuts(len) {
        let mut state = model.make_layer_state().expect("layer state");
        let mut at = 0usize;
        let mut last = Vec::new();
        for n in cuts {
            let ids = mlxcel_core::from_slice_i32(&tokens[at..at + n as usize], &[1, n]);
            let logits = model
                .forward_layer_state(&LayerStateForward::tokens(&ids), &mut [&mut state])
                .expect("forward");
            last = array_to_vec_f32(&mlxcel_core::utils::slice_axis(&logits, 1, n - 1, n));
            at += n as usize;
        }
        let LayerState::Composite(parts) = &state[2] else {
            panic!("the ratio-4 layer is composite");
        };
        assert_eq!(args.compress_ratios[2], 4);
        let mut got = vec![last];
        for part in &parts[1..] {
            let pool = part.as_recurrent().expect("pool slots");
            for slot in ["pooled", "overlap_kv", "overlap_gate"] {
                got.push(array_to_vec_f32(pool.get(slot).expect(slot)));
            }
        }
        match &whole {
            None => whole = Some(got),
            Some(whole) => {
                for (got, whole) in got.iter().zip(whole) {
                    assert_close(got, whole, 5e-3, how);
                }
            }
        }
    }
}

/// State without the carried window is refused, not continued with an empty
/// prefix, and the refusal leaves it whole.
#[test]
fn pooled_state_without_its_overlap_window_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_deepseek_v4_model();
    let mut state = model.make_layer_state().expect("layer state");
    let ids = mlxcel_core::from_slice_i32(&[1, 2, 3, 4, 5, 6], &[1, 6]);
    let request = LayerStateForward::tokens(&ids);
    model
        .forward_layer_state(&request, &mut [&mut state])
        .expect("a fresh state runs");
    if let LayerState::Composite(parts) = &mut state[2] {
        parts[2]
            .as_recurrent_mut()
            .expect("indexer pool")
            .put("overlap_kv", None);
    }
    let err = model
        .forward_layer_state(&request, &mut [&mut state])
        .err()
        .expect("state without the overlap window must be refused");
    assert!(
        err.contains("layer 2") && err.contains("cannot be continued"),
        "{err}"
    );
    assert!(state.iter().all(|layer| layer.offset() == 6));
}

#[test]
fn compressor_rejects_wrong_shaped_ape() {
    let args = tiny_args();

    // Positive control: `tiny_weight_map` ships an honest `[ratio, out_dim]`
    // `ape` for every compressed / sparse layer.
    let weights = tiny_weight_map(&args);
    DeepSeekV4Model::from_weights(&weights, &args).expect("honest ape loads");

    // Layer 1 runs the ratio-128 compressed path (`tiny_args`'s
    // `compress_ratios` is `[0, 128, 4]`), so its `ape` must be exactly
    // `[128, head_dim]`; `simple_compress_kv` broadcasts `ape` directly
    // against the pooled window, so a wrong leading dimension is an MLX
    // throw at the first forward pass rather than a load error without this
    // check.
    let head_dim = args.head_dim as i32;
    let mut weights = tiny_weight_map(&args);
    put(
        &mut weights,
        "model.layers.1.attn.compressor.ape",
        &[127, head_dim],
        62,
    );
    let err = DeepSeekV4Model::from_weights(&weights, &args)
        .err()
        .expect("wrong-shaped ape must be rejected");
    assert!(err.contains("ape"), "error must name the tensor: {err}");
}

// ---------------------------------------------------------------------------
// MoE: limited SwiGLU, sqrtsoftplus scoring, bias contract, hash routing.
// ---------------------------------------------------------------------------

// Float64 replay of `_limited_swiglu` at limit 10.
const LSW_GATE: &[f32] = &[-20.0, -5.0, 0.0, 5.0, 20.0];
const LSW_UP: &[f32] = &[12.0, -12.0, 3.0, -3.0, 0.5];
const LSW_OUT: &[f32] = &[-4.1223072e-07, 0.33464255, 0.0, -14.899607, 4.999773];

#[test]
fn limited_swiglu_clamps_match_reference() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let gate = mlxcel_core::from_slice_f32(LSW_GATE, &[5]);
    let up = mlxcel_core::from_slice_f32(LSW_UP, &[5]);
    let out = limited_swiglu(&gate, &up, 10.0);
    assert_close(&array_to_vec_f32(&out), LSW_OUT, 2e-4, "limited swiglu");

    // limit <= 0 disables the clamp entirely.
    let unclamped = limited_swiglu(&gate, &up, 0.0);
    let v = array_to_vec_f32(&unclamped);
    let silu20 = 20.0_f32 / (1.0 + (-20.0_f32).exp());
    assert!((v[4] - silu20 * 0.5).abs() < 1e-3, "unclamped tail");
}

// Float64 replay of `_score_func("sqrtsoftplus")`.
const SSP_IN: &[f32] = &[-4.0, -1.0, 0.0, 0.5, 3.0];
const SSP_OUT: &[f32] = &[0.13472167, 0.55969785, 0.83255461, 0.986_953_4, 1.7460204];

#[test]
fn moe_gate_bias_selects_but_unbiased_scores_weight() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // hidden = 5, experts = 5: x = one-hot rows so logits = gate row dot,
    // with gate weight = I * SSP_IN scaled so scores are exactly
    // sqrtsoftplus(SSP_IN) per expert for x = all-ones? Simpler: hidden = 1,
    // gate weight column = SSP_IN, x = [1] -> logits = SSP_IN.
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
    cfg["hidden_size"] = serde_json::json!(1);
    cfg["n_routed_experts"] = serde_json::json!(5);
    cfg["num_experts_per_tok"] = serde_json::json!(2);
    // hidden=1 fails head/o_group checks only if attention reads it; gate
    // math needs a valid config, so keep attention fields consistent.
    cfg["head_dim"] = serde_json::json!(8);
    let args: ModelArgs = serde_json::from_value(cfg).expect("parse");
    let args = args.normalized().expect("validate");

    let mut w = WeightMap::new();
    w.insert(
        "gate.weight".to_string(),
        mlxcel_core::from_slice_f32(SSP_IN, &[5, 1]),
    );
    // Bias pushes expert 0 (lowest score) into the top-2 and pushes expert 4
    // (highest score) out.
    w.insert(
        "gate.e_score_correction_bias".to_string(),
        mlxcel_core::from_slice_f32(&[10.0, 0.0, 0.0, 0.0, -10.0], &[5]),
    );
    let gate = MoEGate::from_weights(&w, &args, "gate", false).expect("gate");

    let x = mlxcel_core::from_slice_f32(&[1.0], &[1, 1, 1]);
    let ids = mlxcel_core::from_slice_i32(&[0], &[1, 1]);
    let (inds, weights) = gate.forward(&x, &ids);
    let mut got_inds = array_to_vec_f32(&mlxcel_core::astype(&inds, mlxcel_core::dtype::FLOAT32));
    got_inds.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(got_inds, vec![0.0, 3.0], "bias must steer selection");

    // Weights come from the UNBIASED sqrtsoftplus scores, renormalised and
    // scaled by routed_scaling_factor = 1.5.
    let w_v = array_to_vec_f32(&weights);
    let inds_v = array_to_vec_f32(&mlxcel_core::astype(&inds, mlxcel_core::dtype::FLOAT32));
    let s: Vec<f32> = inds_v.iter().map(|&i| SSP_OUT[i as usize]).collect();
    let sum: f32 = s.iter().sum();
    let expected: Vec<f32> = s.iter().map(|v| v / (sum + 1e-20) * 1.5).collect();
    assert_close(&w_v, &expected, 2e-4, "unbiased weighting contract");
}

#[test]
fn moe_gate_hash_routing_takes_indices_from_tid2eid() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args();
    let mut w = WeightMap::new();
    put(&mut w, "gate.weight", &[4, 8], 99);
    let table: Vec<i64> = (0..64).map(|v| (v * 5 + 1) % 4).collect();
    w.insert(
        "gate.tid2eid".to_string(),
        mlxcel_core::from_slice_i64(&table, &[32, 2]),
    );
    let gate = MoEGate::from_weights(&w, &args, "gate", true).expect("hash gate");

    let x = mlxcel_core::from_slice_f32(&noise(2 * 8, 5), &[1, 2, 8]);
    let ids = mlxcel_core::from_slice_i32(&[7, 21], &[1, 2]);
    let (inds, weights) = gate.forward(&x, &ids);
    assert_eq!(mlxcel_core::array_shape(&inds), vec![1, 2, 2]);
    let got = array_to_vec_f32(&mlxcel_core::astype(&inds, mlxcel_core::dtype::FLOAT32));
    let expected: Vec<f32> = [7_i64, 21]
        .iter()
        .flat_map(|&t| {
            [
                table[(t * 2) as usize] as f32,
                table[(t * 2 + 1) as usize] as f32,
            ]
        })
        .collect();
    assert_close(&got, &expected, 1e-6, "hash indices come from the table");
    // Weights stay positive and finite (renormalised sqrtsoftplus).
    assert!(
        array_to_vec_f32(&weights)
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
    );
}

#[test]
fn moe_gate_rejects_wrong_shaped_router_weight() {
    let args = tiny_args();
    let mut w = WeightMap::new();
    // `tiny_args` has n_routed_experts = 4, hidden_size = 8; one extra row.
    put(&mut w, "gate.weight", &[5, 8], 65);
    let err = MoEGate::from_weights(&w, &args, "gate", false)
        .err()
        .expect("wrong-shaped router weight must be rejected");
    assert!(
        err.contains("gate.weight"),
        "error must name the tensor: {err}"
    );
}

#[test]
fn moe_gate_rejects_wrong_shaped_tid2eid_table() {
    let args = tiny_args();
    let mut w = WeightMap::new();
    put(&mut w, "gate.weight", &[4, 8], 66);
    // The table must be `[vocab_size, num_experts_per_tok]` == `[32, 2]`; one
    // extra column is a SHAPE defect distinct from the out-of-range VALUE
    // defect `hash_routing_rejects_out_of_range_tid2eid_entries` covers.
    let table: Vec<i64> = (0..32 * 3).map(|v| (v * 5 + 1) % 4).collect();
    w.insert(
        "gate.tid2eid".to_string(),
        mlxcel_core::from_slice_i64(&table, &[32, 3]),
    );
    let err = MoEGate::from_weights(&w, &args, "gate", true)
        .err()
        .expect("wrong-shaped tid2eid table must be rejected");
    assert!(err.contains("tid2eid"), "error must name the tensor: {err}");
}

// ---------------------------------------------------------------------------
// HiSA: hierarchical selection must agree with the flat fallback.
// ---------------------------------------------------------------------------

fn indexer_fixture(args: &ModelArgs) -> WeightMap {
    let mut w = WeightMap::new();
    let hidden = args.hidden_size as i32;
    let q_lora = args.q_lora_rank as i32;
    let idx_heads = args.index_n_heads as i32;
    let idx_hd = args.index_head_dim as i32;
    put(&mut w, "ix.wq_b.weight", &[idx_heads * idx_hd, q_lora], 11);
    put(&mut w, "ix.weights_proj.weight", &[idx_heads, hidden], 12);
    put(
        &mut w,
        "ix.compressor.wkv.weight",
        &[2 * idx_hd, hidden],
        13,
    );
    put(
        &mut w,
        "ix.compressor.wgate.weight",
        &[2 * idx_hd, hidden],
        14,
    );
    put(&mut w, "ix.compressor.ape", &[4, 2 * idx_hd], 15);
    put_ones(&mut w, "ix.compressor.norm.weight", idx_hd);
    w
}

fn selection_rows(sel: &MlxArray, k: usize) -> Vec<Vec<i32>> {
    let v = array_to_vec_f32(&mlxcel_core::astype(sel, mlxcel_core::dtype::FLOAT32));
    v.chunks(k)
        .map(|c| {
            let mut r: Vec<i32> = c.iter().map(|f| *f as i32).collect();
            r.sort_unstable();
            r
        })
        .collect()
}

/// Strictly positive inputs: every q / pooled entry is in (0.75, 1.25) and
/// every head weight positive, so the ReLU is the identity, all scores are
/// unique with probability 1, and argpartition tie-breaking cannot mask a
/// real disagreement between the selection paths.
fn positive(n: usize, seed: u32) -> Vec<f32> {
    noise(n, seed).iter().map(|v| 1.0 + v).collect()
}

#[test]
fn hisa_selection_agrees_with_flat_fallback() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // block=2, keep=6 keeps every one of the 6 blocks of Np = 12 pooled
    // rows, so the hierarchy must select exactly what the flat path selects
    // on the same scores.
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
    cfg["index_keep"] = serde_json::json!(6);
    let args: ModelArgs = serde_json::from_value(cfg).expect("parse");
    let args = args.normalized().expect("validate");
    let weights = indexer_fixture(&args);
    let ix = Indexer::from_weights(&weights, &args, "ix", 4).expect("indexer");

    let (h, l, d, np, k) = (2, 48, 8, 12, 4);
    let q = mlxcel_core::from_slice_f32(&positive((h * l * d) as usize, 41), &[1, h, l, d]);
    let pooled = mlxcel_core::from_slice_f32(&positive((np * d) as usize, 42), &[1, np, d]);
    let w = mlxcel_core::from_slice_f32(&positive((l * h) as usize, 43), &[1, l, h]);
    let counts = pool_visible_counts(l, 0, 4, np);

    let sel_h = ix.hisa_select_batched(&q, &pooled, &w, k, &counts);
    let sel_f = ix.flat_select(&q, &pooled, &w, k, Some(&counts));
    assert_eq!(mlxcel_core::array_shape(&sel_h), vec![1, l, k]);
    let rows_h = selection_rows(&sel_h, k as usize);
    let rows_f = selection_rows(&sel_f, k as usize);
    for j in 0..l as usize {
        // Rows with fewer than k visible pooled positions pick arbitrary
        // masked filler; the sparse mask hides those downstream, so parity is
        // only meaningful where at least k rows are visible.
        if counts[j] >= k {
            assert_eq!(
                rows_h[j], rows_f[j],
                "hierarchical and flat selection diverge at row {j}"
            );
            assert!(
                rows_h[j].iter().all(|&i| i < counts[j]),
                "row {j} selected an invisible pooled row"
            );
        }
    }

    // Decode fast path (L == 1, no mask): same selection as flat over the
    // full prefix.
    let q1 = mlxcel_core::from_slice_f32(&positive((h * d) as usize, 51), &[1, h, 1, d]);
    let w1 = mlxcel_core::from_slice_f32(&positive(h as usize, 52), &[1, 1, h]);
    let sel_h = ix.hisa_select_decode(&q1, &pooled, &w1, k);
    let sel_f = ix.flat_select(&q1, &pooled, &w1, k, None);
    assert_eq!(
        selection_rows(&sel_h, k as usize),
        selection_rows(&sel_f, k as usize),
        "decode fast path diverges from flat"
    );
}

#[test]
fn indexer_forward_dispatches_and_respects_visibility() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // End-to-end through the projections and pooling: 48 tokens at ratio 4
    // produce Np = 12 >= index_block * index_keep, so the batched HiSA path
    // runs; the selection must stay inside each row's visible prefix
    // wherever at least k rows are visible.
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
    cfg["index_keep"] = serde_json::json!(6);
    let args: ModelArgs = serde_json::from_value(cfg).expect("parse");
    let args = args.normalized().expect("validate");
    let weights = indexer_fixture(&args);
    let ix = Indexer::from_weights(&weights, &args, "ix", 4).expect("indexer");
    let rope =
        V4Rope::new(4, 160000.0, args.rope_scaling.as_ref(), 1, &[(8, false)]).expect("rope");

    let l = 48;
    let x = mlxcel_core::from_slice_f32(&noise((l * 8) as usize, 21), &[1, l, 8]);
    let q_res = mlxcel_core::from_slice_f32(&noise((l * 6) as usize, 22), &[1, l, 6]);
    let mut pool = PoolingCache::new(4);
    let sel = ix
        .forward(&x, &q_res, &rope, &mut pool, 0)
        .expect("prefill selects");
    assert_eq!(mlxcel_core::array_shape(&sel), vec![1, l, 4]);
    let rows = selection_rows(&sel, 4);
    let counts = pool_visible_counts(l, 0, 4, 12);
    for (j, row) in rows.iter().enumerate() {
        if counts[j] >= 4 {
            assert!(
                row.iter().all(|&i| i >= 0 && i < counts[j]),
                "row {j} selected outside its visible prefix: {row:?}"
            );
        }
    }

    // A decode step continues from the same pooling cache.
    let x1 = mlxcel_core::from_slice_f32(&noise(8, 31), &[1, 1, 8]);
    let q1 = mlxcel_core::from_slice_f32(&noise(6, 32), &[1, 1, 6]);
    let sel = ix
        .forward(&x1, &q1, &rope, &mut pool, l)
        .expect("decode selects");
    assert_eq!(mlxcel_core::array_shape(&sel), vec![1, 1, 4]);
    let row = &selection_rows(&sel, 4)[0];
    assert!(row.iter().all(|&i| (0..12).contains(&i)));
}

// ---------------------------------------------------------------------------
// Sanitize and coverage.
// ---------------------------------------------------------------------------

#[test]
fn sanitize_maps_legacy_plane_onto_canonical_names() {
    let args = tiny_args();
    let mut legacy = WeightMap::new();
    put(&mut legacy, "embed.weight", &[32, 8], 1);
    put(&mut legacy, "norm.weight", &[8], 2);
    put(&mut legacy, "head.weight", &[32, 8], 3);
    put(&mut legacy, "hc_head_fn", &[2, 16], 4);
    put(&mut legacy, "layers.0.hc_attn_fn", &[8, 16], 5);
    put(&mut legacy, "layers.0.hc_ffn_scale", &[3], 6);
    put(&mut legacy, "layers.0.ffn.gate.bias", &[4], 7);
    put(
        &mut legacy,
        "layers.0.ffn.shared_experts.w1.weight",
        &[8, 8],
        8,
    );
    put(&mut legacy, "mtp.some.tensor", &[2], 9);
    put(&mut legacy, "layers.7.attn.wq_a.weight", &[6, 8], 10);
    for e in 0..4 {
        put(
            &mut legacy,
            &format!("layers.0.ffn.experts.{e}.w2.weight"),
            &[8, 8],
            20 + e,
        );
    }
    for prefix in ["", "language_model."] {
        let weights = legacy
            .iter()
            .map(|(k, v)| (format!("{prefix}{k}"), mlxcel_core::copy(v)))
            .collect();
        let out = sanitize::sanitize_weights(&weights, &args).expect("sanitize");
        for key in [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.hc_head.fn",
            "model.layers.0.attn_hc.fn",
            "model.layers.0.ffn_hc.scale",
            "model.layers.0.ffn.gate.e_score_correction_bias",
            "model.layers.0.ffn.shared_experts.gate_proj.weight",
            "model.layers.0.ffn.switch_mlp.down_proj.weight",
        ] {
            assert!(out.contains_key(key), "missing canonical key {key}");
        }
        assert!(
            !out.keys().any(|k| k.starts_with("mtp.")),
            "mtp.* must be dropped"
        );
        assert!(
            !out.keys().any(|k| k.contains("layers.7")),
            "layers beyond num_hidden_layers must be dropped"
        );
        let stacked = out
            .get("model.layers.0.ffn.switch_mlp.down_proj.weight")
            .expect("stacked experts");
        assert_eq!(mlxcel_core::array_shape(stacked), vec![4, 8, 8]);
    }
}

/// mlx-vlm saves every name, and every quantization path, under
/// `language_model.` (kwonhan/MIR-11B-preview-MLX-BF16).
#[test]
fn mlx_vlm_names_load_like_the_unprefixed_ones() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args();
    let plain = tiny_weight_map(&args);
    let mut prefixed = WeightMap::new();
    for (k, v) in &plain {
        prefixed.insert(format!("language_model.{k}"), mlxcel_core::copy(v));
    }
    let ids = mlxcel_core::from_slice_i32(&[1, 2, 3, 4], &[1, 4]);
    let logits = |weights: &WeightMap| {
        let model = DeepSeekV4Model::from_weights(weights, &args).expect("load");
        let logits = model.forward_with_caches(&ids, &mut model.make_internal_caches());
        mlxcel_core::utils::array_to_vec_f32(&logits)
    };
    assert_eq!(logits(&plain), logits(&prefixed));
}

/// Two names can become one at any step of the renaming. The order of a hash
/// map would then decide which tensor is served.
#[test]
fn two_tensors_for_one_name_are_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args();
    let refused = |names: &[String], what: &str| {
        let mut weights = WeightMap::new();
        for name in names {
            put(&mut weights, name, &[8, 8], 1);
            if name.ends_with(".wq_a.weight") {
                let packed = mlxcel_core::astype(&weights[name], mlxcel_core::dtype::UINT8);
                weights.insert(name.clone(), packed);
            }
        }
        let err = sanitize::sanitize_weights(&weights, &args)
            .err()
            .unwrap_or_else(|| panic!("{names:?} loaded"));
        assert!(err.contains(&format!("two tensors for `{what}`")), "{err}");
    };
    for (first, second, what) in [
        // Equal without the prefix.
        ("norm.weight", "language_model.norm.weight", "norm.weight"),
        // Equal after the renames.
        ("model.norm.weight", "norm.weight", "model.norm.weight"),
        (
            "model.norm.weight",
            "language_model.norm.weight",
            "model.norm.weight",
        ),
        (
            "head.weight",
            "language_model.lm_head.weight",
            "lm_head.weight",
        ),
    ] {
        refused(&[first.to_string(), second.to_string()], what);
    }
    // Equal once the experts are stacked.
    let stacked = "model.layers.0.ffn.switch_mlp.gate_proj.weight";
    for prefix in ["", "language_model."] {
        let mut names: Vec<String> = (0..4)
            .map(|e| format!("layers.0.ffn.experts.{e}.w1.weight"))
            .collect();
        names.push(format!("{prefix}{stacked}"));
        refused(&names, stacked);
    }
    // Equal once `.scale` is spelled `.scales`.
    let stem = "model.layers.0.attn.wq_a";
    let names = ["scale", "scales", "weight"].map(|suffix| format!("{stem}.{suffix}"));
    refused(&names, &format!("{stem}.scales"));
}

/// The names come from the checkpoint, so an error may not repeat a control
/// character or an unbounded string.
#[test]
fn a_refused_tensor_name_is_printed_escaped_and_short() {
    let name = format!("a\n\u{202e}{}", "b".repeat(5000));
    let mut weights = WeightMap::new();
    put(&mut weights, &name, &[1], 1);
    put(&mut weights, &format!("language_model.{name}"), &[1], 2);
    let err = sanitize::sanitize_weights(&weights, &tiny_args())
        .err()
        .expect("refused");
    assert!(err.contains("two tensors for `a"), "{err}");
    assert!(err.len() < 300, "{} bytes", err.len());
    assert!(!err.contains(['\n', '\u{202e}']), "{err:?}");
}

#[test]
fn mlx_vlm_quantization_paths_reach_their_modules() {
    let mut args = tiny_args();
    let block = serde_json::json!({
        "group_size": 64, "bits": 4,
        "language_model.model.layers.0.ffn.switch_mlp.up_proj": {"group_size": 32, "bits": 8}
    });
    args.quantization = Some(serde_json::from_value(block).unwrap());
    let path = "model.layers.0.ffn.switch_mlp.up_proj";
    let found = args.quantization_override(path).expect("override");
    assert_eq!((found.group_size, found.bits), (32, 8));
    assert!(args.quantization_override("lm_head").is_none());
}

/// A conversion can list one module under both spellings. `true` only says
/// that the module is quantized, and two sets of parameters have to agree.
#[test]
fn a_module_listed_under_both_quantization_paths_has_one_meaning() {
    let path = "model.layers.0.ffn.switch_mlp.up_proj";
    let args = |plain: serde_json::Value, prefixed: serde_json::Value| {
        let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).unwrap();
        cfg["quantization"] = serde_json::json!({"group_size": 64, "bits": 4});
        cfg["quantization"][path] = plain;
        cfg["quantization"][format!("language_model.{path}")] = prefixed;
        serde_json::from_value::<ModelArgs>(cfg).unwrap()
    };
    let wide = serde_json::json!({"group_size": 32, "bits": 8});
    let affine = serde_json::json!({"group_size": 32, "bits": 8, "mode": "affine"});
    for (plain, prefixed) in [
        (true.into(), wide.clone()),
        (wide.clone(), true.into()),
        (wide.clone(), affine),
    ] {
        let args = args(plain, prefixed).normalized().expect("valid");
        assert_eq!(args.expert_quantization(path), (32, 8, "affine".into()));
    }
    let other = serde_json::json!({"group_size": 64, "bits": 8});
    let err = args(wide, other).normalized().expect_err("refused");
    assert!(err.contains("different parameters"), "{err}");
}

/// 32/8 describes as many packed bits as 64/4, so only the input width shows
/// that the override does not fit the plane. `gather_qmm` would abort on it.
#[test]
fn an_expert_override_of_another_width_is_refused_at_load() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).unwrap();
    cfg["hidden_size"] = 64.into();
    cfg["quantization"] = serde_json::json!({"group_size": 64, "bits": 4});
    let args: ModelArgs = serde_json::from_value(cfg.clone()).unwrap();
    let mut weights = tiny_weight_map(&args.clone().normalized().unwrap());
    let path = "model.layers.0.ffn.switch_mlp.up_proj";
    let key = format!("{path}.weight");
    let packed = mlxcel_core::quantize_weights(&weights[&key], 64, 4);
    weights.insert(key, mlxcel_core::quantized_weights_w(&packed));
    weights.insert(
        format!("{path}.scales"),
        mlxcel_core::quantized_weights_scales(&packed),
    );
    weights.insert(
        format!("{path}.biases"),
        mlxcel_core::quantized_weights_biases(&packed),
    );
    DeepSeekV4Model::from_weights(&weights, &args).expect("the layout that was saved");

    cfg["quantization"][format!("language_model.{path}")] =
        serde_json::json!({"group_size": 32, "bits": 8});
    let args: ModelArgs = serde_json::from_value(cfg).unwrap();
    let err = DeepSeekV4Model::from_weights(&weights, &args)
        .err()
        .expect("refused");
    assert!(err.contains("input width"), "{err}");
}

/// The block-float recipe mlx-vlm quantizes DeepSeek-V4 with: MXFP4 routed
/// experts, MXFP8 shared experts and attention projections, and an affine
/// default. The FP4 marks go on before the names change, and the expert mode
/// comes from the override table, so both have to follow the prefix. The
/// config of a conversion that kept its quantization still lists the paths
/// without it.
#[test]
fn a_quantized_mlx_vlm_conversion_loads_like_the_unprefixed_one() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).unwrap();
    for (key, value) in [
        ("hidden_size", 32),
        ("moe_intermediate_size", 32),
        ("head_dim", 32),
        ("q_lora_rank", 32),
        ("o_lora_rank", 16),
    ] {
        cfg[key] = value.into();
    }
    let args: ModelArgs = serde_json::from_value(cfg.clone()).unwrap();
    let mut plain = tiny_weight_map(&args.normalized().unwrap());
    let mut modes = Vec::new();
    for name in plain.keys() {
        let Some(path) = name.strip_suffix(".weight") else {
            continue;
        };
        if path.contains(".ffn.switch_mlp.") {
            modes.push((path.to_string(), 4, "mxfp4"));
        } else if [".ffn.shared_experts.", ".attn.w", ".attn.indexer.wq"]
            .iter()
            .any(|part| path.contains(part))
        {
            modes.push((path.to_string(), 8, "mxfp8"));
        }
    }
    for (path, bits, mode) in &modes {
        let key = format!("{path}.weight");
        let packed = mlxcel_core::quantize_weights_with_mode(&plain[&key], 32, *bits, mode);
        plain.insert(key, mlxcel_core::quantized_weights_w(&packed));
        plain.insert(
            format!("{path}.scales"),
            mlxcel_core::quantized_weights_scales(&packed),
        );
    }

    let ids = mlxcel_core::from_slice_i32(&(0..26).collect::<Vec<i32>>(), &[1, 26]);
    let logits = |weight_prefix: &str, path_prefix: &str| {
        let mut quantization = serde_json::json!({"group_size": 64, "bits": 8, "mode": "affine"});
        for (path, bits, mode) in &modes {
            quantization[format!("{path_prefix}{path}")] =
                serde_json::json!({"group_size": 32, "bits": bits, "mode": mode});
        }
        let mut cfg = cfg.clone();
        cfg["quantization"] = quantization;
        let mut weights: WeightMap = plain
            .iter()
            .map(|(k, v)| (format!("{weight_prefix}{k}"), mlxcel_core::copy(v)))
            .collect();
        crate::models::annotate_dense_fp4_execution(&mut weights, Some(&cfg), None).unwrap();
        let marked = format!(
            "{weight_prefix}model.layers.0.ffn.switch_mlp.up_proj{}",
            mlxcel_core::layers::DENSE_FP4_WEIGHT_ONLY_MARKER
        );
        assert!(weights.contains_key(&marked), "{marked}");
        let args: ModelArgs = serde_json::from_value(cfg).unwrap();
        let model = DeepSeekV4Model::from_weights(&weights, &args).expect("load");
        assert!(model.is_quantized());
        array_to_vec_f32(&model.forward_with_caches(&ids, &mut model.make_internal_caches()))
    };
    assert!(!tiny_deepseek_v4_model().is_quantized());
    let expected = logits("", "");
    assert!(expected.iter().all(|x| x.is_finite()));
    assert_eq!(logits("language_model.", "language_model."), expected);
    assert_eq!(logits("language_model.", ""), expected);
}

/// One quantized module is enough, under its legacy name too. The dense model
/// has hyper-connection `.scale` parameters, which are not quantization.
#[test]
fn a_checkpoint_with_one_quantized_module_is_quantized() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).unwrap();
    cfg["hidden_size"] = 32.into();
    cfg["quantization"] = serde_json::json!({"group_size": 32, "bits": 8});
    let args: ModelArgs = serde_json::from_value(cfg).unwrap();
    let dense = tiny_weight_map(&args.clone().normalized().unwrap());
    let quantized = |weights: &WeightMap| {
        let model = DeepSeekV4Model::from_weights(weights, &args).expect("load");
        model.is_quantized()
    };
    assert!(dense.keys().any(|name| name.ends_with(".scale")));
    assert!(!quantized(&dense));

    let packed = mlxcel_core::quantize_weights(&dense["lm_head.weight"], 32, 8);
    for name in ["lm_head", "head"] {
        let mut weights: WeightMap = dense
            .iter()
            .filter(|(k, _)| *k != "lm_head.weight")
            .map(|(k, v)| (k.clone(), mlxcel_core::copy(v)))
            .collect();
        for (suffix, plane) in [
            ("weight", mlxcel_core::quantized_weights_w(&packed)),
            ("scales", mlxcel_core::quantized_weights_scales(&packed)),
            ("biases", mlxcel_core::quantized_weights_biases(&packed)),
        ] {
            weights.insert(format!("{name}.{suffix}"), plane);
        }
        assert!(quantized(&weights), "{name}");
    }
}

/// The `nvfp4/` export of MIR-11B-preview: the declaration it ships.
fn fp8_nvfp4_declaration() -> serde_json::Value {
    let experts = ["w1", "w2", "w3"].map(|w| {
        (
            format!("layers.0.ffn.experts.0.{w}"),
            serde_json::json!({"quant_algo": "NVFP4", "group_size": 16}),
        )
    });
    serde_json::json!({
        "quant_method": "fp8", "activation_scheme": "dynamic", "fmt": "e4m3",
        "scale_fmt": "ue8m0", "weight_block_size": [128, 128], "moe_quant_algo": "NVFP4",
        "quantized_layers": serde_json::Map::from_iter(experts),
    })
}

fn args_with_declaration(declaration: serde_json::Value) -> Result<ModelArgs, String> {
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).unwrap();
    cfg["n_routed_experts"] = 1.into();
    cfg["num_experts_per_tok"] = 1.into();
    cfg["quantization_config"] = declaration;
    serde_json::from_value(cfg).map_err(|e| e.to_string())
}

#[test]
fn the_fp8_nvfp4_declaration_becomes_an_mlx_block() {
    let args = args_with_declaration(fp8_nvfp4_declaration()).expect("parses");
    let args = args.normalized().expect("valid");
    assert_eq!((args.group_size(), args.bits()), (32, 8));
    for proj in ["gate_proj", "down_proj", "up_proj"] {
        let path = format!("model.layers.0.ffn.switch_mlp.{proj}");
        assert_eq!(args.expert_quantization(&path), (16, 4, "nvfp4".into()));
    }

    for (key, value) in [
        ("fmt", serde_json::json!("e5m2")),
        ("scale_fmt", serde_json::json!("f32")),
        ("weight_block_size", serde_json::json!([64, 64])),
        ("moe_quant_algo", serde_json::json!(null)),
        ("quantized_layers", serde_json::json!(null)),
        (
            "quantized_layers",
            serde_json::json!({"layers.0.ffn.experts.0.w1": {"quant_algo": "FP8", "group_size": 16}}),
        ),
        (
            "quantized_layers",
            serde_json::json!({"layers.0.attn.wq_a": {"quant_algo": "NVFP4", "group_size": 16}}),
        ),
    ] {
        let mut declaration = fp8_nvfp4_declaration();
        declaration[key] = value;
        let err = args_with_declaration(declaration).expect_err(key);
        assert!(err.contains("DeepSeek-V4 fp8 quantization_config"), "{err}");
    }
}

/// The planes built from the export's bytes hold the weights those bytes
/// define: E4M3 times the E8M0 scale of the 128x128 block, and E2M1 times the
/// block scale times the tensor scale.
#[test]
fn fp8_blocks_and_nvfp4_experts_keep_their_values() {
    use mlxcel_core::dtype::{FLOAT32, UINT8};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = args_with_declaration(fp8_nvfp4_declaration()).expect("parses");
    let bytes = |values: Vec<i32>, shape: &[i32]| {
        mlxcel_core::astype(&mlxcel_core::from_slice_i32(&values, shape), UINT8)
    };
    let e4m3 = |b: i32| crate::models::sanitize::f8_e4m3_to_f32(b as u8);
    let e2m1 = |n: i32| {
        let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(n & 7) as usize];
        if n & 8 == 0 { v } else { -v }
    };

    // 256x256: four blocks with different scales. 0x7F and 0xFF are NaN.
    let fp8: Vec<i32> = (0..256 * 256).map(|i| (i * 7 + i / 256) % 127).collect();
    let blocks = [120, 125, 127, 130];
    // 32x64 NVFP4: two codes per byte, one block scale per 16 inputs.
    let codes: Vec<i32> = (0..32 * 32).map(|i| (i * 11 + i / 32) % 256).collect();
    let scales: Vec<i32> = (0..32 * 4).map(|i| 40 + i % 60).collect();
    let tensor_scale = 0.037f32;

    let mut weights = WeightMap::new();
    let (p, x) = ("layers.0.attn.wq_a", "layers.0.ffn.experts.0.w1");
    weights.insert(format!("{p}.weight"), bytes(fp8.clone(), &[256, 256]));
    weights.insert(format!("{p}.scale"), bytes(blocks.to_vec(), &[2, 2]));
    weights.insert(format!("{x}.weight"), bytes(codes.clone(), &[32, 32]));
    weights.insert(format!("{x}.weight_scale"), bytes(scales.clone(), &[32, 4]));
    for (leaf, value) in [("weight_scale_2", tensor_scale), ("input_scale", 0.5)] {
        weights.insert(
            format!("{x}.{leaf}"),
            mlxcel_core::from_slice_f32(&[value], &[]),
        );
    }
    let out = sanitize::sanitize_weights(&weights, &args).expect("sanitize");
    assert!(!out.keys().any(|k| k.contains("input_scale")));

    let identity = |n: i32, lead: &[i32]| {
        let shape: Vec<i32> = lead.iter().copied().chain([n, n]).collect();
        let eye: Vec<f32> = (0..n * n).map(|i| f32::from(i / n == i % n)).collect();
        mlxcel_core::from_slice_f32(&eye, &shape)
    };
    // `I @ W^T`: entry `[col, row]` is the weight at `[row, col]`.
    let layer =
        mlxcel_core::layers::UnifiedLinear::from_weights(&out, "model.layers.0.attn.wq_a", 32, 8)
            .expect("fp8 layer");
    let got = array_to_vec_f32(&mlxcel_core::astype(
        &layer.forward(&identity(256, &[])),
        FLOAT32,
    ));
    for row in 0..256usize {
        for col in 0..256usize {
            let scale = 2f32.powi(blocks[row / 128 * 2 + col / 128] - 127);
            assert_eq!(got[col * 256 + row], e4m3(fp8[row * 256 + col]) * scale);
        }
    }

    let prefix = "model.layers.0.ffn.switch_mlp.gate_proj";
    let expert = crate::models::switch_layers::SwitchLinear::from_weights_with_mode(
        &out, prefix, 16, 4, "nvfp4",
    )
    .expect("nvfp4 expert");
    let first = mlxcel_core::astype(
        &mlxcel_core::from_slice_i32(&[0], &[1]),
        mlxcel_core::dtype::UINT32,
    );
    let got = array_to_vec_f32(&expert.forward(&identity(64, &[1]), &first, false));
    for row in 0..32usize {
        for col in 0..64usize {
            let byte = codes[row * 32 + col / 2];
            let code = if col % 2 == 0 { byte & 15 } else { byte >> 4 };
            let want = e2m1(code) * e4m3(scales[row * 4 + col / 16]) * tensor_scale;
            assert_close(&[got[col * 32 + row]], &[want], 1e-6, "nvfp4 weight");
        }
    }
}

/// A legacy-namespace MLX quant ships `embed.{weight,scales,biases}` and
/// `head.{weight,scales,biases}`. All six planes must reach the canonical
/// names, with nothing left under the legacy stems (#2384,
/// Blaizzy/mlx-vlm#2277).
#[test]
fn sanitize_renames_legacy_embed_and_head_quantization_planes() {
    let args = tiny_args();
    let mut legacy = WeightMap::new();
    for stem in ["embed", "head"] {
        put(&mut legacy, &format!("{stem}.weight"), &[32, 1], 1);
        put(&mut legacy, &format!("{stem}.scales"), &[32, 1], 2);
        put(&mut legacy, &format!("{stem}.biases"), &[32, 1], 3);
    }
    let out = sanitize::sanitize_weights(&legacy, &args).expect("sanitize");
    for canonical in ["model.embed_tokens", "lm_head"] {
        for suffix in ["weight", "scales", "biases"] {
            let key = format!("{canonical}.{suffix}");
            assert!(out.contains_key(&key), "missing canonical key {key}");
        }
    }
    assert!(
        !out.keys()
            .any(|k| k.starts_with("embed.") || k.starts_with("head.")),
        "legacy embed/head planes left behind: {:?}",
        out.keys().collect::<Vec<_>>()
    );
    assert_eq!(out.len(), 6);
}

#[test]
fn sanitize_rejects_incomplete_legacy_expert_plane() {
    let args = tiny_args();

    // Positive control: `tiny_args`' n_routed_experts (4) legacy per-expert
    // planes present sanitizes fine.
    let mut complete = WeightMap::new();
    for e in 0..4 {
        put(
            &mut complete,
            &format!("layers.0.ffn.experts.{e}.w2.weight"),
            &[8, 8],
            30 + e,
        );
    }
    sanitize::sanitize_weights(&complete, &args).expect("complete expert set sanitizes");

    // Missing expert 2 of 4. Pass 4 joins the legacy per-expert tensors by
    // index into `switch_mlp`'s stacked `[num_experts, out, in]` layout; the
    // same defect class `bailing_moe` documents (docs/supported-models.md):
    // a checkpoint missing a late expert must be rejected here rather than
    // register a short stack the router can index past.
    let mut incomplete = WeightMap::new();
    for e in [0, 1, 3] {
        put(
            &mut incomplete,
            &format!("layers.0.ffn.experts.{e}.w2.weight"),
            &[8, 8],
            30 + e,
        );
    }
    let err = sanitize::sanitize_weights(&incomplete, &args)
        .err()
        .expect("missing expert plane must be rejected");
    assert!(
        err.contains("layers.0.ffn.experts.2.w2.weight"),
        "error must name the missing expert plane: {err}"
    );
}

#[test]
fn sanitize_reshapes_wo_a_and_casts_tid2eid() {
    let args = tiny_args();
    let w = tiny_weight_map(&args);
    let out = sanitize::sanitize_weights(&w, &args).expect("sanitize");
    let wo_a = out.get("model.layers.0.attn.wo_a.weight").expect("wo_a");
    assert_eq!(mlxcel_core::array_shape(wo_a), vec![2, 4, 8]);
    let tid = out.get("model.layers.0.ffn.gate.tid2eid").expect("tid2eid");
    assert_eq!(mlxcel_core::array_dtype(tid), mlxcel_core::dtype::INT32);
}

#[test]
fn weight_coverage_rejects_missing_and_unknown_tensors() {
    let args = tiny_args();
    let full = tiny_weight_map(&args);
    let sanitized = sanitize::sanitize_weights(&full, &args).expect("sanitize");
    sanitize::validate_weight_coverage(&sanitized, &args).expect("tiny map covers the config");

    let mut missing = WeightMap::new();
    for (k, v) in sanitized.iter() {
        if k != "model.layers.2.attn.indexer.wq_b.weight" {
            missing.insert(k.clone(), mlxcel_core::copy(v));
        }
    }
    let err = sanitize::validate_weight_coverage(&missing, &args).unwrap_err();
    assert!(
        err.contains("model.layers.2.attn.indexer.wq_b.weight"),
        "error must name the missing tensor: {err}"
    );

    let mut unknown = WeightMap::new();
    for (k, v) in sanitized.iter() {
        unknown.insert(k.clone(), mlxcel_core::copy(v));
    }
    unknown.insert(
        "model.layers.0.attn.kv_b_proj.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0], &[1]),
    );
    let err = sanitize::validate_weight_coverage(&unknown, &args).unwrap_err();
    assert!(
        err.contains("kv_b_proj"),
        "error must name the unknown tensor: {err}"
    );
}

/// The loaders mark every FP4 projection in the weight map before the model
/// checks it, so a mark on a projection is not an unknown tensor.
#[test]
fn weight_coverage_accepts_fp4_markers_on_projections_only() {
    let args = tiny_args();
    let mut w = sanitize::sanitize_weights(&tiny_weight_map(&args), &args).expect("sanitize");
    let mark = |w: &mut WeightMap, base: &str| {
        for key in mlxcel_core::layers::dense_fp4_marker_keys(base) {
            w.insert(key, mlxcel_core::from_slice_f32(&[1.0], &[1]));
        }
    };
    for base in ["switch_mlp.up_proj", "shared_experts.down_proj"] {
        mark(&mut w, &format!("model.layers.0.ffn.{base}"));
    }
    sanitize::validate_weight_coverage(&w, &args).expect("markers are not checkpoint tensors");

    mark(&mut w, "model.layers.0.ffn.stray_proj");
    let err = sanitize::validate_weight_coverage(&w, &args).unwrap_err();
    assert!(err.contains("stray_proj"), "{err}");
}

#[test]
fn hash_routing_rejects_out_of_range_tid2eid_entries() {
    let args = tiny_args();
    let experts = args.n_routed_experts as i64;
    let vocab = args.vocab_size as i32;
    // Same table `tiny_weight_map` builds, so the only difference between the
    // control and the hostile cases is the single poisoned entry.
    let honest: Vec<i64> = (0..args.vocab_size as i64 * 2)
        .map(|v| (v * 7 + 3) % experts)
        .collect();

    // Positive control: the honest table loads.
    let weights = tiny_weight_map(&args);
    DeepSeekV4Model::from_weights(&weights, &args).expect("honest tid2eid table loads");

    // MLX gathers do not clamp, so an id at or above `n_routed_experts`, or a
    // negative one that `offset_neg_idx` cannot fold back into range, is an
    // out-of-bounds read at the first forward pass.
    for (what, poison) in [("above n_routed_experts", experts), ("negative", -1)] {
        let mut table = honest.clone();
        table[5] = poison;
        let mut weights = tiny_weight_map(&args);
        weights.insert(
            "model.layers.0.ffn.gate.tid2eid".to_string(),
            mlxcel_core::from_slice_i64(&table, &[vocab, 2]),
        );
        let err = DeepSeekV4Model::from_weights(&weights, &args)
            .err()
            .unwrap_or_else(|| panic!("{what} tid2eid entry was accepted"));
        assert!(
            err.contains("tid2eid"),
            "{what}: error must name the tensor: {err}"
        );
    }
}

#[test]
fn biased_routing_rejects_wrong_length_score_correction_bias() {
    let args = tiny_args();
    let experts = args.n_routed_experts as i32;

    // Positive control: the `[n_routed_experts]` bias loads.
    let weights = tiny_weight_map(&args);
    DeepSeekV4Model::from_weights(&weights, &args).expect("correct-length bias loads");

    // `MoEGate::forward` adds this onto a `[B, L, n_routed_experts]` score
    // row; a mismatched length is an MLX throw at the first forward pass, so
    // it has to fail here instead.
    for len in [experts - 1, experts + 1] {
        let mut weights = tiny_weight_map(&args);
        put(
            &mut weights,
            "model.layers.1.ffn.gate.e_score_correction_bias",
            &[len],
            77,
        );
        let err = DeepSeekV4Model::from_weights(&weights, &args)
            .err()
            .unwrap_or_else(|| panic!("bias of length {len} was accepted"));
        assert!(
            err.contains("e_score_correction_bias"),
            "length {len}: error must name the tensor: {err}"
        );
    }
}

#[test]
fn sanitize_rejects_wo_a_plane_that_does_not_divide_into_groups() {
    let args = tiny_args();
    let divisor = (args.o_groups * args.o_lora_rank) as i32;

    // Positive control: the 2-D plane `tiny_weight_map` ships reshapes.
    let weights = tiny_weight_map(&args);
    sanitize::sanitize_weights(&weights, &args).expect("well-sized wo_a plane reshapes");

    // 63 elements against a divisor of 8. Pass 5 runs before
    // `validate_weight_coverage`, so without the guard MLX's `reshape` would
    // throw and abort the process mid-load.
    let mut weights = tiny_weight_map(&args);
    put(&mut weights, "model.layers.0.attn.wo_a.weight", &[7, 9], 88);
    let err = sanitize::sanitize_weights(&weights, &args)
        .err()
        .expect("indivisible wo_a plane must be rejected");
    assert!(
        err.contains("model.layers.0.attn.wo_a.weight") && err.contains(&divisor.to_string()),
        "error must name the tensor and the divisor: {err}"
    );

    // The same rejection has to surface as a load error, not an abort.
    let err = DeepSeekV4Model::from_weights(&weights, &args)
        .err()
        .expect("indivisible wo_a plane must fail the load");
    assert!(
        err.contains("model.layers.0.attn.wo_a.weight"),
        "load error must name the tensor: {err}"
    );
}

// ---------------------------------------------------------------------------
// End-to-end: a tiny synthetic model over all three attention kinds.
// ---------------------------------------------------------------------------

#[test]
fn tiny_model_prefill_and_decode_produce_finite_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args();
    let weights = tiny_weight_map(&args);
    let model = DeepSeekV4Model::from_weights(&weights, &args).expect("tiny model builds");

    // 26-token prefill: the ratio-4 layer accumulates Np = 6 > index_topk =
    // 4, driving the sparse split-softmax path and the batched HiSA
    // selection; the ratio-128 layer runs with an empty pool; layer 0 stays
    // local. Layer 0 routes by tid2eid (hash), the rest by bias.
    let prompt: Vec<i32> = (0..26).map(|v| v % 31).collect();
    let input = mlxcel_core::from_slice_i32(&prompt, &[1, 26]);
    let mut caches = model.make_internal_caches();
    let logits = model.forward_with_caches(&input, &mut caches);
    assert_eq!(mlxcel_core::array_shape(&logits), vec![1, 26, 32]);
    let v = array_to_vec_f32(&mlxcel_core::utils::slice_axis(&logits, 1, 25, 26));
    assert!(
        v.iter().all(|x| x.is_finite()),
        "prefill logits must be finite"
    );

    // Ten decode steps continue from the same caches (rotating window,
    // pooling remainders, HiSA decode fast path once Np >= block * keep).
    // Ten rather than three so the ratio-4 layer completes several more
    // windows under decode and the per-forward pooling-cache barrier is
    // exercised repeatedly rather than once or twice.
    for (step, &tok) in [3_i32, 14, 8, 21, 5, 30, 12, 1, 27, 9].iter().enumerate() {
        let input = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        let logits = model.forward_with_caches(&input, &mut caches);
        assert_eq!(mlxcel_core::array_shape(&logits), vec![1, 1, 32]);
        let v = array_to_vec_f32(&logits);
        assert!(
            v.iter().all(|x| x.is_finite()),
            "decode step {step} logits must be finite"
        );
    }

    // The local rotating caches advanced in lockstep across all layers.
    for cache in &caches {
        assert_eq!(cache.local.offset, 36);
    }
    assert!(caches[0].pool.is_none() && caches[0].idx_pool.is_none());
    assert!(caches[1].pool.is_some() && caches[1].idx_pool.is_none());
    assert!(caches[2].pool.is_some() && caches[2].idx_pool.is_some());
}

#[test]
fn tiny_model_chunked_prefill_matches_single_pass() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args();
    let weights = tiny_weight_map(&args);
    let model = DeepSeekV4Model::from_weights(&weights, &args).expect("tiny model builds");

    // 18 tokens keep the sparse layer's Np at 4 <= index_topk, so both the
    // single pass and the chunked pass stay on the DENSE local+pooled path
    // (above index_topk the top-k indexer can legitimately tie-break exact
    // zero ReLU scores differently between differently-shaped calls).
    let prompt: Vec<i32> = (0..18).map(|v| (v * 3 + 1) % 31).collect();

    let input = mlxcel_core::from_slice_i32(&prompt, &[1, 18]);
    let mut caches = model.make_internal_caches();
    let full = model.forward_with_caches(&input, &mut caches);
    let full_last = array_to_vec_f32(&mlxcel_core::utils::slice_axis(&full, 1, 17, 18));

    // Same prompt in two chunks (10 + 8) through fresh caches: the pooling
    // remainder path and the rotating continuation append must reproduce the
    // single-pass last-position logits.
    let mut caches = model.make_internal_caches();
    let chunk_a = mlxcel_core::from_slice_i32(&prompt[..10], &[1, 10]);
    let _ = model.forward_with_caches(&chunk_a, &mut caches);
    let chunk_b = mlxcel_core::from_slice_i32(&prompt[10..], &[1, 8]);
    let chunked = model.forward_with_caches(&chunk_b, &mut caches);
    let chunked_last = array_to_vec_f32(&mlxcel_core::utils::slice_axis(&chunked, 1, 7, 8));

    assert_close(&chunked_last, &full_last, 5e-3, "chunked prefill parity");
}

#[test]
fn tiny_model_cache_barrier_is_observationally_neutral() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args();
    let weights = tiny_weight_map(&args);
    let model = DeepSeekV4Model::from_weights(&weights, &args).expect("tiny model builds");

    // `forward_with_caches` already forces the pooling caches once, after the
    // layer loop. Forcing them AGAIN between steps must not move a single
    // logit: an MLX `eval` materialises a graph, it does not change the values
    // in it. Drift here would mean the barrier alters what the pooling caches
    // subsequently emit rather than only when they are materialised, which is
    // the one way the added barrier could be observable.
    let prompt: Vec<i32> = (0..26).map(|v| v % 31).collect();
    let input = mlxcel_core::from_slice_i32(&prompt, &[1, 26]);
    let steps = [3_i32, 14, 8, 21, 5, 30, 12, 1, 27, 9];

    let mut plain = model.make_internal_caches();
    let _ = model.forward_with_caches(&input, &mut plain);
    let mut plain_last = Vec::new();
    for &tok in &steps {
        let step = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        plain_last = array_to_vec_f32(&model.forward_with_caches(&step, &mut plain));
    }

    let mut barriered = model.make_internal_caches();
    let _ = model.forward_with_caches(&input, &mut barriered);
    eval_cache_state(&barriered, false);
    let mut barriered_last = Vec::new();
    for &tok in &steps {
        let step = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        barriered_last = array_to_vec_f32(&model.forward_with_caches(&step, &mut barriered));
        eval_cache_state(&barriered, false);
    }

    assert_eq!(plain_last.len(), 32);
    assert!(
        plain_last.iter().all(|x| x.is_finite()),
        "decode logits must be finite"
    );
    assert_close(
        &barriered_last,
        &plain_last,
        1e-6,
        "extra cache barriers must not move the logits",
    );
    for (a, b) in barriered.iter().zip(&plain) {
        assert_eq!(a.local.offset, b.local.offset);
        assert_eq!(
            a.pool.as_ref().map(|p| p.remainder),
            b.pool.as_ref().map(|p| p.remainder)
        );
        assert_eq!(
            a.idx_pool.as_ref().map(|p| p.remainder),
            b.idx_pool.as_ref().map(|p| p.remainder)
        );
    }
}

#[test]
fn real_checkpoint_config_shape_parses_with_both_quantization_keys() {
    // The real DeepSeek-V4-Flash-4bit config.json carries BOTH `quantization`
    // and `quantization_config` (identical blocks). serde must accept that
    // rather than erroring on a duplicate field, and the 44-entry
    // compress_ratios list (one extra for the dropped MTP layer) must be
    // truncated to num_hidden_layers before validation, as the reference
    // __post_init__ does.
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
    let quant = serde_json::json!({
        "group_size": 64, "bits": 4, "mode": "affine",
        "model.layers.0.ffn.switch_mlp.gate_proj":
            {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    });
    cfg["quantization"] = quant.clone();
    cfg["quantization_config"] = quant;
    cfg["compress_ratios"] = serde_json::json!([0, 128, 4, 0]);
    let args: ModelArgs =
        serde_json::from_value(cfg).expect("config with both quantization keys must parse");
    let args = args
        .normalized()
        .expect("over-length compress_ratios must truncate to num_hidden_layers");
    assert_eq!(args.compress_ratios, vec![0, 128, 4]);
    let (gs, bits, mode) = args.expert_quantization("model.layers.0.ffn.switch_mlp.gate_proj");
    assert_eq!((gs, bits, mode.as_str()), (32, 4, "mxfp4"));
}

#[test]
fn eos_token_id_parses_from_config() {
    let args = tiny_args();
    assert_eq!(args.eos_token_ids(), vec![1]);
}

#[test]
fn eos_token_ids_falls_back_to_default_when_absent_or_empty() {
    // `eos_token_id` entirely absent from config.
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
    cfg.as_object_mut()
        .expect("config is a JSON object")
        .remove("eos_token_id");
    let args: ModelArgs = serde_json::from_value(cfg).expect("parse without eos_token_id");
    assert_eq!(
        args.eos_token_ids(),
        vec![1],
        "an absent eos_token_id must fall back to the default id"
    );

    // `eos_token_id: []`: the `TokenIdField::Multiple` arm guards against an
    // empty list specifically (`if !ids.is_empty()`), since generation would
    // otherwise carry no stop id at all.
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
    cfg["eos_token_id"] = serde_json::json!([]);
    let args: ModelArgs =
        serde_json::from_value(cfg).expect("parse with an empty eos_token_id list");
    assert_eq!(
        args.eos_token_ids(),
        vec![1],
        "an empty eos_token_id list must also fall back to the default"
    );
}

/// The hierarchy is specified to ignore the tail rows in `[nb * b, Np)`: they
/// summarize the newest tokens, which the local sliding window already carries
/// at full resolution. `hisa_selection_agrees_with_flat_fallback` plants its
/// score mass inside the retained blocks, so it cannot tell "the tail is
/// excluded by design" from "the tail happens to be unreachable". This test
/// makes the single tail row the most attractive candidate in the pool, then
/// asserts the flat scan takes it (the positive control, without which the
/// test would pass on a pool the hierarchy could never have reached anyway)
/// and that neither hierarchical path does.
#[test]
fn hisa_selection_never_returns_a_tail_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
    cfg["index_keep"] = serde_json::json!(6);
    let args: ModelArgs = serde_json::from_value(cfg).expect("parse");
    let args = args.normalized().expect("validate");
    let weights = indexer_fixture(&args);
    let ix = Indexer::from_weights(&weights, &args, "ix", 4).expect("indexer");

    // block 2 * keep 6 spans 12 rows; Np = 13 leaves exactly one tail row.
    let (h, d, np, k) = (2, 8, 13, 4);
    let blk = args.index_block as i32;
    let usable = (np / blk) * blk;
    assert_eq!(usable, 12, "fixture must leave a tail row outside nb * b");

    let mut pooled_v = positive((np * d) as usize, 61);
    for e in pooled_v.iter_mut().skip((usable * d) as usize) {
        *e *= 8.0;
    }
    let pooled = mlxcel_core::from_slice_f32(&pooled_v, &[1, np, d]);

    let q1 = mlxcel_core::from_slice_f32(&positive((h * d) as usize, 62), &[1, h, 1, d]);
    let w1 = mlxcel_core::from_slice_f32(&positive(h as usize, 63), &[1, 1, h]);

    let flat = selection_rows(&ix.flat_select(&q1, &pooled, &w1, k, None), k as usize);
    assert!(
        flat[0].contains(&usable),
        "positive control failed: the flat scan should rank the dominant tail \
         row {usable} inside its top-{k}, got {:?}",
        flat[0]
    );

    let decode = selection_rows(&ix.hisa_select_decode(&q1, &pooled, &w1, k), k as usize);
    assert!(
        decode[0].iter().all(|&i| i < usable),
        "decode hierarchy returned a tail row (>= {usable}): {:?}",
        decode[0]
    );

    let l = 48;
    let q = mlxcel_core::from_slice_f32(&positive((h * l * d) as usize, 64), &[1, h, l, d]);
    let w = mlxcel_core::from_slice_f32(&positive((l * h) as usize, 65), &[1, l, h]);
    let counts = pool_visible_counts(l, 0, 4, np);
    let batched = selection_rows(
        &ix.hisa_select_batched(&q, &pooled, &w, k, &counts),
        k as usize,
    );
    for (j, row) in batched.iter().enumerate() {
        if counts[j] >= k {
            assert!(
                row.iter().all(|&i| i < usable),
                "batched hierarchy returned a tail row (>= {usable}) at query {j}: {row:?}"
            );
        }
    }
}

/// Issue #550: the routed experts and the shared expert must clamp the SwiGLU
/// pre-activations identically. Both call `limited_swiglu` today, but that is
/// a shared call site rather than an enforced contract, and a future refactor
/// that gives either path its own activation would be silent: unclamped output
/// stays finite and fluent.
///
/// With one routed expert, `num_experts_per_tok == 1` and `norm_topk_prob`,
/// the router weight is exactly 1 before `routed_scaling_factor`, so the block
/// reduces to `routed_scaling_factor * expert0(x) + shared(x)`. Giving expert 0
/// the shared expert's own planes makes that `2.5 * shared(x)` and only if both
/// paths clamp the same way. The input drives both pre-activations well past
/// `swiglu_limit`, so dropping the clamp on either side breaks the identity.
#[test]
fn routed_and_shared_experts_clamp_swiglu_identically() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    const INTER: i32 = 3;
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
    cfg["moe_intermediate_size"] = serde_json::json!(INTER);
    cfg["n_routed_experts"] = serde_json::json!(1);
    cfg["num_experts_per_tok"] = serde_json::json!(1);
    cfg["n_shared_experts"] = serde_json::json!(1);
    cfg["num_hash_layers"] = serde_json::json!(0);
    cfg["swiglu_limit"] = serde_json::json!(1.0);
    let args: ModelArgs = serde_json::from_value(cfg).expect("parse");
    let args = args.normalized().expect("validate");
    let hidden = args.hidden_size as i32;

    // All-ones projections: with x = 2, every gate and up pre-activation is
    // `2 * hidden`, far above swiglu_limit = 1.0, so the clamp is load-bearing.
    let ones = |n: usize| vec![1.0f32; n];
    let mut w = WeightMap::new();
    for (name, shape) in [
        ("gate_proj", vec![INTER, hidden]),
        ("up_proj", vec![INTER, hidden]),
        ("down_proj", vec![hidden, INTER]),
    ] {
        let n = shape.iter().product::<i32>() as usize;
        w.insert(
            format!("ffn.shared_experts.{name}.weight"),
            mlxcel_core::from_slice_f32(&ones(n), &shape),
        );
        // The routed stack is the same plane with a leading expert axis.
        let stacked: Vec<i32> = std::iter::once(1).chain(shape.iter().copied()).collect();
        w.insert(
            format!("ffn.switch_mlp.{name}.weight"),
            mlxcel_core::from_slice_f32(&ones(n), &stacked),
        );
    }
    w.insert(
        "ffn.gate.weight".to_string(),
        mlxcel_core::from_slice_f32(&vec![0.1f32; hidden as usize], &[1, hidden]),
    );
    w.insert(
        "ffn.gate.e_score_correction_bias".to_string(),
        mlxcel_core::from_slice_f32(&[0.0], &[1]),
    );

    let moe = DeepseekV4MoE::from_weights(&w, &args, "ffn", 0).expect("moe");
    let shared = LimitedMlp::from_weights(&w, &args, "ffn.shared_experts").expect("shared");

    let x = mlxcel_core::from_slice_f32(&vec![2.0f32; hidden as usize], &[1, 1, hidden]);
    let ids = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&[0.0], &[1, 1]),
        mlxcel_core::dtype::INT32,
    );

    let shared_only = array_to_vec_f32(&shared.forward(&x));
    // One dense expert takes a shortcut in `forward`, so check the gated path
    // on its own too.
    let scale = args.routed_scaling_factor;
    let gated = moe.routed_both_ways(&x, &ids).1;
    for (path, out, scale) in [
        ("block", moe.forward(&x, &ids), 1.0 + scale),
        ("gated experts", gated, scale),
    ] {
        let got = array_to_vec_f32(&out);
        assert_eq!(got.len(), shared_only.len());
        for (i, (g, s)) in got.iter().zip(shared_only.iter()).enumerate() {
            let want = scale * s;
            assert!(
                (g - want).abs() < 1e-4,
                "{path}, channel {i}: routed and shared clamp differently, got {g}, expected \
                 {scale} * {s} = {want}"
            );
        }
    }
    // Guard the guard: an unclamped block would land far from this value, so
    // the identity above is only meaningful if the clamp actually bound.
    let unclamped = (2.0f32 * hidden as f32).max(0.0);
    assert!(
        unclamped > args.swiglu_limit,
        "fixture must drive pre-activations past swiglu_limit"
    );
}

/// The hierarchy gate, including the `MLXCEL_V4_FLAT_INDEX` override and the
/// `i64` widening that keeps a large `index_block` from wrapping an `i32` into
/// a state where `nb` is 0 and `argpartition(kth = -1)` aborts the process.
#[test]
fn use_hierarchy_gates_on_size_and_honours_the_flat_override() {
    // Real-checkpoint shape: block 64 * keep 16 = 1024 pooled rows needed.
    assert!(
        !use_hierarchy(64, 16, 1023, 512, false),
        "one row short of index_block * index_keep must stay on the flat scan"
    );
    assert!(
        use_hierarchy(64, 16, 1024, 512, false),
        "at index_block * index_keep the hierarchy engages"
    );
    // At 2234 tokens and ratio 4 the pooled count is 558, which clears
    // index_topk (sparse attention runs) but not the hierarchy threshold.
    assert!(
        !use_hierarchy(64, 16, 2234 / 4, 512, false),
        "the 2234-token real-model gate lands on the flat scan, not the hierarchy"
    );
    // 4400 tokens at ratio 4 gives 1100 pooled rows, past the threshold.
    assert!(
        use_hierarchy(64, 16, 4400 / 4, 512, false),
        "the long real-model gate must reach the hierarchy"
    );

    // The override wins over an otherwise-passing gate.
    assert!(
        !use_hierarchy(64, 16, 4096, 512, true),
        "MLXCEL_V4_FLAT_INDEX must force the flat scan"
    );

    // Disabled hierarchy, and too few fine candidates to fill the top-k.
    assert!(!use_hierarchy(0, 16, 4096, 512, false));
    assert!(
        !use_hierarchy(64, 4, 4096, 512, false),
        "block_span 256 < k 512 cannot fill the selection"
    );

    // The wrap guard: index_block * index_keep overflows i32 here. In i32 the
    // product is negative, so `np >= block_span` would pass while
    // `nb = np / index_block` is 0.
    assert!(
        !use_hierarchy(i32::MAX, 4, 4096, 512, false),
        "an i32-overflowing block span must not open the gate"
    );
}

/// Issue #1859: `LimitedSwitchGlu::forward` now shares the `uint32` expert ids
/// across all three projections and the broadcast `lhs_indices` across
/// `gate_proj` and `up_proj`, matching `SwitchGLU::forward` (#1713). It must
/// remain bit-identical to the per-call gather form across decode and prefill
/// shapes while eliminating two redundant `AsType(uint32)` nodes per layer when
/// handed `int32` router indices.
#[test]
fn limited_switch_glu_shares_gather_indices_and_is_bit_identical_to_per_call_form() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args();
    let weights = tiny_weight_map(&args);
    let moe = DeepseekV4MoE::from_weights(&weights, &args, "model.layers.1.ffn", 1).expect("moe");
    let hidden = args.hidden_size as i32;
    let experts = args.n_routed_experts as i32;
    let top_k = args.num_experts_per_tok as i32;

    let per_call_reference = |x: &MlxArray, indices: &MlxArray| {
        let x_exp = mlxcel_core::expand_dims(x, -2);
        let x_exp = mlxcel_core::expand_dims(&x_exp, -3);
        let gate = moe.switch_mlp.gate_proj.forward(&x_exp, indices, false);
        let up = moe.switch_mlp.up_proj.forward(&x_exp, indices, false);
        let h = limited_swiglu(&gate, &up, moe.switch_mlp.limit);
        let out = moe.switch_mlp.down_proj.forward(&h, indices, false);
        mlxcel_core::squeeze_axis(&out, -2)
    };

    for (b, l) in [(1, 1), (1, 3), (2, 2)] {
        let x = mlxcel_core::from_slice_f32(&noise((b * l * hidden) as usize, 91), &[b, l, hidden]);
        let ids: Vec<i32> = (0..b * l * top_k).map(|i| (i * 3 + 1) % experts).collect();
        let ids_i32 = mlxcel_core::from_slice_i32(&ids, &[b, l, top_k]);
        let ids_u32: Vec<u32> = ids.iter().map(|&e| e as u32).collect();
        let ids_u32 = mlxcel_core::from_slice_u32(&ids_u32, &[b, l, top_k]);

        // Unevaluated AsType count on int32 router indices: sharing the uint32
        // rhs cast across gate/up/down drops two AsType nodes per layer.
        let actual_i32 = moe.switch_mlp.forward(&x, &ids_i32);
        let expected_i32 = per_call_reference(&x, &ids_i32);
        let actual_astype = mlxcel_core::count_astype_nodes_pair(&actual_i32, &actual_i32);
        let expected_astype = mlxcel_core::count_astype_nodes_pair(&expected_i32, &expected_i32);
        assert_eq!(
            actual_astype + 2,
            expected_astype,
            "sharing gather indices must eliminate 2 AsType(uint32) nodes per MoE layer \
             (b={b}, l={l})"
        );
        assert!(
            mlxcel_core::item_bool(&mlxcel_core::array_equal(&actual_i32, &expected_i32, false)),
            "LimitedSwitchGlu::forward diverged from per-call reference on int32 ids (b={b}, l={l})"
        );

        let actual_u32 = moe.switch_mlp.forward(&x, &ids_u32);
        let expected_u32 = per_call_reference(&x, &ids_u32);
        assert!(
            mlxcel_core::item_bool(&mlxcel_core::array_equal(&actual_u32, &expected_u32, false)),
            "LimitedSwitchGlu::forward diverged from per-call reference on uint32 ids (b={b}, l={l})"
        );
    }
}

#[test]
fn model_owned_batched_multistep() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::batched_decode_harness::assert_model_owned_multistep_with_lengths(
        || {
            let args = tiny_args();
            crate::models::pooled_model::Pooled::new(
                DeepSeekV4Model::from_weights(&tiny_weight_map(&args), &args).unwrap(),
            )
        },
        [2, 7, 127],
    );
}

/// Issue #2790: DeepSeek V4 has no mode table; every layer keeps an FP16
/// local `RotatingKVCache`. Its storage report says so instead of returning
/// `None`, which made the server count the configured table as applied.
#[test]
fn deepseek_v4_reports_fp16_storage_for_every_layer() {
    let args = tiny_args();
    let model =
        DeepSeekV4Model::from_weights(&tiny_weight_map(&args), &args).expect("tiny model builds");
    let storage = model.kv_cache_storage_modes().expect("a storage report");
    assert_eq!(storage.len(), model.num_layers());
    assert!(
        storage
            .iter()
            .all(|mode| *mode == Some(mlxcel_core::cache::KVCacheMode::Fp16)),
        "{storage:?}"
    );
}

// Issue #2798: the local-cache window is validated, not only checked for zero.
#[test]
fn deepseek_v4_config_rejects_an_unusable_sliding_window() {
    for window in [0u64, i32::MAX as u64 + 1] {
        let mut config: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
        config["sliding_window"] = serde_json::json!(window);
        let args: ModelArgs = serde_json::from_value(config).expect("parse tiny args");
        let err = args
            .normalized()
            .expect_err("an unusable sliding window must fail the load");
        assert!(err.contains("DeepSeek-V4"), "{err}");
        assert!(err.contains(&format!("got {window}")), "{err}");
    }
}

/// The prefill's sampled row is projected alone (#3070): the hook answers,
/// and each last-logits entry point returns the full forward's row as
/// `[1, 1, vocab]`.
///
/// The chunked check splits 16 + 2 at the tolerance of
/// `tiny_model_chunked_prefill_matches_single_pass`.
#[test]
fn deepseek_v4_last_row_logits_match_the_full_forward() {
    use mlxcel_core::cache::SequenceId;
    use mlxcel_core::generate::{LanguageModel, logits_at_position};

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args();
    let make = || {
        DeepSeekV4Model::from_weights(&tiny_weight_map(&args), &args).expect("tiny model builds")
    };
    let prompt: Vec<i32> = (0..18).map(|v| (v * 3 + 1) % 31).collect();
    let input = mlxcel_core::from_slice_i32(&prompt, &[1, 18]);
    let vocab = args.vocab_size as i32;

    let reference = make();
    let full = reference.forward_with_sequence_id(&input, None, &mut [], None);
    let row_of = |pos: usize| array_to_vec_f32(&logits_at_position(&full, pos));
    let check = |row: &mlxcel_core::MlxArray, pos: usize, tol: f32, what: &str| {
        assert_eq!(mlxcel_core::array_shape(row), vec![1, 1, vocab], "{what}");
        assert_close(&array_to_vec_f32(row), &row_of(pos), tol, what);
    };

    let model = make();
    let row = model
        .last_row_logits(&input, None, None, &mut [], None, 17)
        .expect("DeepSeek-V4 implements last_row_logits");
    check(&row, 17, 1e-4, "last_row_logits");

    let model = make();
    let row = model.forward_last_logits(&input, &mut [], None, 17);
    check(&row, 17, 1e-4, "forward_last_logits");

    // The engine's entry points under a prepared id, at a mid position. The
    // embeddings entry runs the text forward for this text-only family.
    let seq = SequenceId::from_raw(307_400);
    let model = crate::models::pooled_model::Pooled::new(make());
    model.prepare_sequence_state(seq);
    let row = model
        .try_forward_last_logits_with_sequence_id(&input, Some(seq), &mut [], None, 5)
        .expect("in-process prefill forward succeeds");
    check(&row, 5, 1e-4, "try_forward_last_logits_with_sequence_id");
    let model = crate::models::pooled_model::Pooled::new(make());
    model.prepare_sequence_state(seq);
    let ignored = mlxcel_core::zeros(&[1, 18, 8], mlxcel_core::dtype::FLOAT32);
    let row = model.forward_last_logits_with_embeddings_and_sequence_id(
        &input,
        Some(&ignored),
        Some(seq),
        &mut [],
        None,
        5,
    );
    check(&row, 5, 1e-4, "embeddings entry point");

    let model = crate::models::pooled_model::Pooled::new(make());
    model.prepare_sequence_state(seq);
    let chunk_a = mlxcel_core::from_slice_i32(&prompt[..16], &[1, 16]);
    let head = model.forward_last_logits_with_sequence_id(&chunk_a, Some(seq), &mut [], None, 15);
    mlxcel_core::eval(&head);
    let chunk_b = mlxcel_core::from_slice_i32(&prompt[16..], &[1, 2]);
    let tail = model.forward_last_logits_with_sequence_id(&chunk_b, Some(seq), &mut [], None, 1);
    check(&tail, 17, 5e-3, "second piece of a chunked prefill");
}

#[test]
fn deepseek_v4_scheduler_owned_layout_and_paged_lengths() {
    use mlxcel_core::cache::{LayerStateForward, LayerStateKind, SequenceStateBackend};

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args();
    let model =
        DeepSeekV4Model::from_weights(&tiny_weight_map(&args), &args).expect("tiny model builds");

    assert_eq!(
        model.sequence_state_layout().backend,
        SequenceStateBackend::SchedulerOwned
    );
    assert!(model.make_caches().is_empty());
    assert!(!model.supports_snapshot_reuse());

    let kinds = model.layer_state_kinds().expect("layer_state_kinds");
    let w = args.sliding_window as i32;
    assert_eq!(
        kinds,
        vec![
            LayerStateKind::sliding(w),
            LayerStateKind::composite([LayerStateKind::sliding(w), LayerStateKind::Recurrent]),
            LayerStateKind::composite([
                LayerStateKind::sliding(w),
                LayerStateKind::Recurrent,
                LayerStateKind::Recurrent,
            ]),
        ]
    );

    // Advance past the sliding window and verify paged lengths report the
    // monotonic `local.offset`, not the bounded visible window.
    let mut state = model.make_layer_state().expect("make_layer_state");
    let prompt_len = (w + 4) as usize;
    let tokens: Vec<i32> = (0..prompt_len).map(|i| (i % 7) as i32).collect();
    let input = mlxcel_core::from_slice_i32(&tokens, &[1, prompt_len as i32]);
    let logits = model
        .forward_layer_state(&LayerStateForward::tokens(&input), &mut [&mut state])
        .expect("forward_layer_state");
    mlxcel_core::eval(&logits);
    assert_eq!(
        model.layer_state_paged_lengths(&state),
        vec![prompt_len; model.num_layers()],
        "DeepSeek V4 paged lengths must mirror monotonic local.offset"
    );
}

#[test]
#[should_panic(expected = "forward_layer_state")]
fn deepseek_v4_bare_wrapper_refuses_sequence_id() {
    let args = tiny_args();
    let model =
        DeepSeekV4Model::from_weights(&tiny_weight_map(&args), &args).expect("tiny model builds");
    let input = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let _ = model.forward_with_sequence_id(
        &input,
        Some(mlxcel_core::cache::SequenceId::from_raw(42)),
        &mut [],
        None,
    );
}

/// What a sequence keeps alive is its state: no row, hidden state or graph node
/// of an earlier step. The window's values are the tensor nothing else reads.
#[test]
fn decoding_retains_nothing_beyond_the_sequence_state() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_deepseek_v4_model();
    let mut caches = model.make_internal_caches();
    let retained = |caches: &[V4LayerCache]| {
        let state: usize = caches
            .iter()
            .flat_map(V4LayerCache::state_arrays)
            .map(mlxcel_core::array_nbytes)
            .sum();
        mlxcel_core::memory::active_memory() as i64 - state as i64
    };
    let decode = |steps: i32, caches: &mut Vec<V4LayerCache>| {
        for token in 0..steps {
            let step = mlxcel_core::from_slice_i32(&[token % 31], &[1, 1]);
            mlxcel_core::eval(&model.forward_with_caches(&step, caches));
        }
    };
    decode(256, &mut caches);
    let before = retained(&caches);
    decode(256, &mut caches);
    let growth = retained(&caches) - before;
    assert!(growth < 4096, "256 more steps retain {growth} bytes");
}

pub(crate) fn tiny_deepseek_v4_model() -> DeepSeekV4Model {
    let args = tiny_args();
    DeepSeekV4Model::from_weights(&tiny_weight_map(&args), &args).expect("tiny model builds")
}

/// `[MASK]` of [`tiny_mir_model`].
pub(crate) const TINY_MASK: i32 = 40;

/// A tiny MIR: vocabulary 80 with `[MASK]` at [`TINY_MASK`], a window of 48,
/// and one layer per entry of `ratios`.
pub(crate) fn tiny_mir_model(ratios: &[i64]) -> DeepSeekV4Model {
    let mut model = tiny_mir_base(ratios, |_| {});
    model.enable_mir_with(TINY_MASK, 80).expect("MIR decoding");
    model
}

/// The checkpoint of [`tiny_mir_model`] with its weights changed by `edit`,
/// before MIR decoding is enabled.
pub(crate) fn tiny_mir_base(ratios: &[i64], edit: impl FnOnce(&mut WeightMap)) -> DeepSeekV4Model {
    let mut cfg: serde_json::Value = serde_json::from_str(tiny_args_json()).expect("parse");
    cfg["vocab_size"] = serde_json::json!(80);
    cfg["sliding_window"] = serde_json::json!(48);
    cfg["num_hidden_layers"] = serde_json::json!(ratios.len());
    cfg["compress_ratios"] = serde_json::json!(ratios);
    let args: ModelArgs = serde_json::from_value(cfg).expect("parse");
    let args = args.normalized().expect("validate");
    let mut weights = tiny_weight_map(&args);
    edit(&mut weights);
    DeepSeekV4Model::from_weights(&weights, &args).expect("tiny MIR builds")
}
