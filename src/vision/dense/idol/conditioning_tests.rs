// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! The SAM 3D Body tower, loaded through the key map, against a direct
//! Hugging Face `DINOv3ViTModel` forward written from mlx-vlm's
//! `mlx_vlm/models/idol/conditioning.py` (shared random weights).
use super::super::test_support::{Weights, host, max_abs_diff};
use super::*;

const HIDDEN: i32 = 8;
const HEADS: i32 = 2;
const LAYERS: usize = 2;
const MLP: i32 = 16;
const PATCH: i32 = 2;
const IMAGE: i32 = 4;
const REGISTERS: i32 = 4;

fn config() -> Dinov3Config {
    serde_json::from_value(serde_json::json!({
        "hidden_size": HIDDEN, "num_attention_heads": HEADS, "num_hidden_layers": LAYERS,
        "intermediate_size": MLP, "patch_size": PATCH, "num_register_tokens": REGISTERS,
        "rope_theta": 100.0, "use_gated_mlp": true, "hidden_act": "silu", "key_bias": false
    }))
    .unwrap()
}

fn hf_weights(prefix: &str) -> Weights {
    let mut w = Weights::new();
    w.random("embeddings.cls_token", &[1, 1, HIDDEN], 1.0);
    w.random("embeddings.mask_token", &[1, 1, HIDDEN], 1.0);
    w.random("embeddings.register_tokens", &[1, REGISTERS, HIDDEN], 1.0);
    w.random(
        "embeddings.patch_embeddings.weight",
        &[HIDDEN, 3, PATCH, PATCH],
        0.5,
    );
    w.random("embeddings.patch_embeddings.bias", &[HIDDEN], 0.1);
    for i in 0..LAYERS {
        let p = format!("{prefix}layer.{i}");
        for norm in ["norm1", "norm2"] {
            w.random(&format!("{p}.{norm}.weight"), &[HIDDEN], 1.0);
            w.random(&format!("{p}.{norm}.bias"), &[HIDDEN], 0.1);
        }
        for (name, bias) in [
            ("q_proj", true),
            ("k_proj", false),
            ("v_proj", true),
            ("o_proj", true),
        ] {
            w.linear(&format!("{p}.attention.{name}"), HIDDEN, HIDDEN, bias);
        }
        w.random(&format!("{p}.layer_scale1.lambda1"), &[HIDDEN], 1.0);
        w.random(&format!("{p}.layer_scale2.lambda1"), &[HIDDEN], 1.0);
        w.linear(&format!("{p}.mlp.gate_proj"), HIDDEN, MLP, true);
        w.linear(&format!("{p}.mlp.up_proj"), HIDDEN, MLP, true);
        w.linear(&format!("{p}.mlp.down_proj"), MLP, HIDDEN, true);
    }
    w.random("norm.weight", &[HIDDEN], 1.0);
    w.random("norm.bias", &[HIDDEN], 0.1);
    w
}

fn get<'a>(w: &'a WeightMap, key: &str) -> &'a MlxArray {
    w.get(key).unwrap_or_else(|| panic!("missing {key}"))
}

fn linear(w: &WeightMap, prefix: &str, x: &MlxArray) -> Array {
    let y = mx::matmul(x, &mx::transpose(get(w, &format!("{prefix}.weight"))));
    match w.get(&format!("{prefix}.bias")) {
        Some(b) => mx::add(&y, b),
        None => y,
    }
}

fn norm(w: &WeightMap, prefix: &str, x: &MlxArray) -> Array {
    // SAFETY: both affine arrays are owned by the weight map.
    unsafe {
        mx::fast_layer_norm(
            x,
            get(w, &format!("{prefix}.weight")),
            get(w, &format!("{prefix}.bias")),
            1e-5,
        )
    }
}

/// HF DINOv3 forward: CLS + registers + patches, axial RoPE on the patches,
/// gated SiLU MLP, LayerScale, final LayerNorm. Plain softmax attention.
fn reference(w: &WeightMap, image: &MlxArray, theta: f64) -> Array {
    let n_side = IMAGE / PATCH;
    let patches = n_side * n_side;
    let weight = mx::transpose_axes(get(w, "embeddings.patch_embeddings.weight"), &[0, 2, 3, 1]);
    let x = mx::conv2d(image, &weight, PATCH, PATCH, 0, 0, 1, 1, 1);
    let x = mx::add(&x, get(w, "embeddings.patch_embeddings.bias"));
    let x = mx::reshape(&x, &[1, patches, HIDDEN]);
    let mut x = mx::concatenate_many(
        &[
            get(w, "embeddings.cls_token"),
            get(w, "embeddings.register_tokens"),
            &x,
        ],
        1,
    );
    let d = HIDDEN / HEADS;
    // coords (i + 0.5) / n * 2 - 1 per axis; angles 2 pi * coord * theta^(-4j/d).
    let mut angles = Vec::new();
    for i in 0..n_side {
        for j in 0..n_side {
            let coord = |k: i32| (f64::from(k) + 0.5) / f64::from(n_side) * 2.0 - 1.0;
            let mut row = Vec::new();
            for c in [coord(i), coord(j)] {
                for k in 0..d / 4 {
                    row.push(
                        std::f64::consts::TAU * c * theta.powf(-4.0 * f64::from(k) / f64::from(d)),
                    );
                }
            }
            let twice: Vec<f64> = row.iter().chain(row.iter()).copied().collect();
            angles.extend(twice);
        }
    }
    let sin: Vec<f32> = angles.iter().map(|a| a.sin() as f32).collect();
    let cos: Vec<f32> = angles.iter().map(|a| a.cos() as f32).collect();
    let sin = mx::from_slice_f32(&sin, &[1, 1, patches, d]);
    let cos = mx::from_slice_f32(&cos, &[1, 1, patches, d]);
    let tokens = 1 + REGISTERS + patches;
    let rope = |t: &MlxArray| {
        let head = mx::slice(t, &[0, 0, 0, 0], &[1, HEADS, 1 + REGISTERS, d]);
        let body = mx::slice(t, &[0, 0, 1 + REGISTERS, 0], &[1, HEADS, tokens, d]);
        let first = mx::slice(&body, &[0, 0, 0, 0], &[1, HEADS, patches, d / 2]);
        let second = mx::slice(&body, &[0, 0, 0, d / 2], &[1, HEADS, patches, d]);
        let rotated = mx::concatenate(&mx::negative(&second), &first, -1);
        let body = mx::add(&mx::multiply(&body, &cos), &mx::multiply(&rotated, &sin));
        mx::concatenate(&head, &body, 2)
    };
    for i in 0..LAYERS {
        let p = format!("layer.{i}");
        let h = norm(w, &format!("{p}.norm1"), &x);
        let split = |name: &str| {
            let y = linear(w, &format!("{p}.attention.{name}"), &h);
            mx::transpose_axes(&mx::reshape(&y, &[1, tokens, HEADS, d]), &[0, 2, 1, 3])
        };
        let (q, k, v) = (
            rope(&split("q_proj")),
            rope(&split("k_proj")),
            split("v_proj"),
        );
        let scores = mx::multiply(
            &mx::matmul(&q, &mx::transpose_axes(&k, &[0, 1, 3, 2])),
            &mx::full_f32(&[], (f64::from(d)).powf(-0.5) as f32, F32),
        );
        let attended = mx::matmul(&mx::softmax(&scores, -1), &v);
        let attended = mx::reshape(
            &mx::transpose_axes(&attended, &[0, 2, 1, 3]),
            &[1, tokens, HIDDEN],
        );
        let attended = linear(w, &format!("{p}.attention.o_proj"), &attended);
        x = mx::add(
            &x,
            &mx::multiply(&attended, get(w, &format!("{p}.layer_scale1.lambda1"))),
        );
        let h = norm(w, &format!("{p}.norm2"), &x);
        let gated = mx::multiply(
            &mx::silu(&linear(w, &format!("{p}.mlp.gate_proj"), &h)),
            &linear(w, &format!("{p}.mlp.up_proj"), &h),
        );
        let mlp = linear(w, &format!("{p}.mlp.down_proj"), &gated);
        x = mx::add(
            &x,
            &mx::multiply(&mlp, get(w, &format!("{p}.layer_scale2.lambda1"))),
        );
    }
    norm(w, "norm", &x)
}

fn body_tower(prefix: &str, dtype: i32) -> (Weights, Backbone) {
    let hf = hf_weights(prefix);
    let copy: WeightMap = hf
        .map
        .iter()
        .map(|(k, v)| (k.clone(), mx::copy(v)))
        .collect();
    let mapped = dinov3_to_body_weights(copy, &config(), dtype).unwrap();
    let body = config().body_config(IMAGE as u32).unwrap();
    (hf, Backbone::from_weights(&mapped, &body).unwrap())
}

#[test]
fn body_tower_matches_hf_dinov3_with_shared_weights() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let image = mx::from_slice_f32(
        &super::super::test_support::values(9, (IMAGE * IMAGE * 3) as usize, 1.0),
        &[1, IMAGE, IMAGE, 3],
    );
    for prefix in ["", "model."] {
        let (hf, tower) = body_tower(prefix, F32);
        let canonical: WeightMap = hf
            .map
            .iter()
            .map(|(k, v)| {
                (
                    k.strip_prefix("model.").unwrap_or(k).to_string(),
                    mx::copy(v),
                )
            })
            .collect();
        let expected = host(&reference(&canonical, &image, 100.0));
        let got = tower.forward_tokens(&image).unwrap();
        assert_eq!(mx::array_shape(&got), [1, 1 + REGISTERS + 4, HIDDEN]);
        let diff = max_abs_diff(&host(&got), &expected);
        assert!(diff < 1e-4, "prefix {prefix:?}: max diff {diff}");
    }
}

#[test]
fn half_precision_tower_keeps_its_dtype_and_stays_close() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let image = mx::from_slice_f32(
        &super::super::test_support::values(5, (IMAGE * IMAGE * 3) as usize, 1.0),
        &[1, IMAGE, IMAGE, 3],
    );
    let (_, f32_tower) = body_tower("", F32);
    let (_, bf16_tower) = body_tower("", mx::dtype::BFLOAT16);
    let full = host(&f32_tower.forward_tokens(&image).unwrap());
    let half = bf16_tower
        .forward_tokens(&mx::astype(&image, mx::dtype::BFLOAT16))
        .unwrap();
    assert_eq!(mx::array_dtype(&half), mx::dtype::BFLOAT16);
    let half = host(&half);
    let dot: f64 = full
        .iter()
        .zip(&half)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum();
    let na: f64 = full
        .iter()
        .map(|a| f64::from(*a).powi(2))
        .sum::<f64>()
        .sqrt();
    let nb: f64 = half
        .iter()
        .map(|b| f64::from(*b).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(dot / (na * nb) > 0.999, "cosine {}", dot / (na * nb));
    // The SAM 3D Body entry point still demands an F32 image.
    assert!(
        bf16_tower
            .forward(&mx::astype(&image, mx::dtype::BFLOAT16))
            .is_err()
    );
}

#[test]
fn unsupported_dinov3_variants_and_keys_are_refused() {
    let mut plain = config();
    plain.use_gated_mlp = false;
    plain.hidden_act = "gelu".into();
    assert!(plain.body_config(IMAGE as u32).is_err());
    let mut biased = config();
    biased.key_bias = true;
    assert!(biased.body_config(IMAGE as u32).is_err());
    assert!(config().body_config(IMAGE as u32 + 1).is_err());
    let mut w = hf_weights("");
    w.fill("unexpected.tensor", &[1], 0.0);
    assert!(dinov3_to_body_weights(w.map, &config(), F32).is_err());
}

#[test]
fn rope_periods_follow_rope_theta() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mapped = dinov3_to_body_weights(WeightMap::new(), &config(), F32).unwrap();
    // head_dim 4: one period, theta^0.
    assert_eq!(host(&mapped["backbone.rope_embed.periods"]), [1.0]);
    let mut wide = config();
    wide.hidden_size = 32;
    let mapped = dinov3_to_body_weights(WeightMap::new(), &wide, F32).unwrap();
    // head_dim 16: theta^(4j/16) for j = 0..4.
    let periods = host(&mapped["backbone.rope_embed.periods"]);
    let expected: Vec<f32> = (0..4)
        .map(|j| 100f64.powf(f64::from(j) / 4.0) as f32)
        .collect();
    assert!(max_abs_diff(&periods, &expected) < 1e-4);
}
