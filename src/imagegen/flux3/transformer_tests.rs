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

//! The tiny transformer (hidden 32, two heads, two early and two single
//! blocks) against upstream's `Flux3Transformer` run in f32 on the same
//! closed-form weights and inputs
//! (`tests/fixtures/flux3/generate_flux3_unit_fixtures.py`, mlx-vlm e8035ae,
//! mlx 0.32.5 on CUDA).

use serde_json::json;

use super::*;
use crate::imagegen::flux2::prompt::prepare_text_ids;
use crate::imagegen::flux3::pipeline::{f32_values, image_ids};

/// Largest absolute difference to upstream's f32 output.
const F32_TOL: f32 = 2e-6;

const TEXT_ONLY: [f32; 48] = [
    -0.040383007,
    0.06815505,
    -0.21934871,
    -0.030426612,
    0.036689263,
    -0.088907346,
    0.11099311,
    0.06557587,
    0.14486197,
    0.079868495,
    0.023727277,
    0.041236956,
    -0.08028561,
    -0.12379945,
    -0.016294345,
    0.003125458,
    0.029181222,
    -0.02373375,
    0.13588555,
    0.06272204,
    -0.0011326522,
    0.037120454,
    -0.07393238,
    -0.051565405,
    0.035431266,
    0.06312043,
    -0.13219026,
    -0.046769775,
    -0.036931373,
    -0.09694448,
    0.06925233,
    0.056973174,
    0.13613816,
    0.06489733,
    0.055260442,
    0.052407272,
    -0.07154801,
    -0.10060672,
    -0.0329722,
    -0.010305762,
    0.027590372,
    -0.024754215,
    0.13612452,
    0.062478174,
    -0.00019982457,
    0.038708564,
    -0.0740286,
    -0.05179169,
];

const WITH_REFERENCE: [f32; 48] = [
    -0.04039464,
    0.06815605,
    -0.21932814,
    -0.030436516,
    0.03667918,
    -0.08890036,
    0.11100228,
    0.06556994,
    0.14481576,
    0.079883955,
    0.02379406,
    0.041193306,
    -0.080329165,
    -0.12378503,
    -0.01624422,
    0.0031068008,
    0.029170197,
    -0.023731798,
    0.1359022,
    0.06271337,
    -0.0011411458,
    0.037125636,
    -0.073922805,
    -0.05157044,
    0.03541772,
    0.063122146,
    -0.13217236,
    -0.046780005,
    -0.036940247,
    -0.0969379,
    0.06926347,
    0.05696777,
    0.13609621,
    0.06491209,
    0.055325747,
    0.05236748,
    -0.071589656,
    -0.10059348,
    -0.03292625,
    -0.010324255,
    0.027579848,
    -0.024752356,
    0.13614032,
    0.06246996,
    -0.0002078563,
    0.038713507,
    -0.07401947,
    -0.05179646,
];

const BASE_TEXT_ONLY: [f32; 48] = [
    -0.04242853,
    0.07064815,
    -0.22033152,
    -0.03208273,
    0.03989867,
    -0.09205873,
    0.11156313,
    0.067058176,
    0.14945695,
    0.07633496,
    0.023056082,
    0.04387919,
    -0.08294552,
    -0.12139275,
    -0.013943467,
    -0.0019835224,
    0.03334337,
    -0.02856987,
    0.13888444,
    0.06373749,
    -0.0037133023,
    0.04185174,
    -0.072967105,
    -0.055268697,
    0.034952372,
    0.065016456,
    -0.13496962,
    -0.046689004,
    -0.03471911,
    -0.10033111,
    0.07085741,
    0.056920655,
    0.14110456,
    0.060657322,
    0.055390067,
    0.055010006,
    -0.07461244,
    -0.09730911,
    -0.030791625,
    -0.015633555,
    0.031723,
    -0.029573537,
    0.13914533,
    0.06346613,
    -0.0027563795,
    0.043432113,
    -0.07307912,
    -0.05545705,
];

fn tiny_config(flow_map: bool) -> Flux3Config {
    Flux3Config::from_value(&json!({
        "model": "flux-3-image-klein",
        "dit": {
            "hidden": 32, "heads": 2, "depth": 2, "depth_single": 2, "mlp_ratio": 3.0,
            "axes_dim": [4, 4, 4, 4], "theta": 10000,
            "in_channels": {"image": 8, "image_cond": 8, "text": 12},
            "image_rope_scale": 0.5, "flow_map": flow_map
        }
    }))
    .unwrap()
}

/// `((i * 7919 + k * 104729) % 2001 - 1000) / 1000 * scale` as f32.
fn formula(count: usize, k: usize, scale: f64) -> Vec<f32> {
    (0..count as i64)
        .map(|i| {
            let v = ((i * 7919 + k as i64 * 104_729) % 2001 - 1000) as f64 / 1000.0 * scale;
            v as f32
        })
        .collect()
}

/// The shape of every tensor of the tiny model, keyed as the package names it.
fn shapes(config: &Flux3Config) -> Vec<(String, Vec<i32>)> {
    let h = config.hidden;
    let mlp = config.mlp_hidden();
    let d = config.head_dim();
    expected_keys(config)
        .into_iter()
        .map(|key| {
            let shape = if key.ends_with("_norm.scale") {
                vec![d]
            } else if key.ends_with("mlp_in.weight") {
                vec![2 * mlp, h]
            } else if key.ends_with("mlp_out.weight") {
                vec![h, mlp]
            } else if key.ends_with(".lin.weight") {
                vec![3 * h, h]
            } else if key.ends_with("adaLN_modulation.1.weight") {
                vec![2 * h, h]
            } else if key.ends_with("in_layer.weight") {
                vec![h, TIME_EMBED_DIM]
            } else if key == "emb_in.image.weight" || key == "emb_in.image_cond.weight" {
                vec![h, 8]
            } else if key == "txt_in.weight" {
                vec![h, 12]
            } else if key == "final_layer.image.linear.weight" {
                vec![8, h]
            } else {
                vec![h, h]
            };
            (key, shape)
        })
        .collect()
}

/// The closed-form weights, tensor `k` in sorted key order.
fn tiny_weights(config: &Flux3Config) -> WeightMap {
    shapes(config)
        .into_iter()
        .enumerate()
        .map(|(k, (key, shape))| {
            let n: i32 = shape.iter().product();
            (
                key,
                mlxcel_core::from_slice_f32(&formula(n as usize, k, 0.05), &shape),
            )
        })
        .collect()
}

fn tokens(shape: &[i32], k: usize) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    mlxcel_core::from_slice_f32(&formula(n as usize, k, 1.0), shape)
}

fn tiny(flow_map: bool) -> Flux3Transformer {
    let config = tiny_config(flow_map);
    let weights = tiny_weights(&config);
    Flux3Transformer::from_weights(config, weights, dtype::FLOAT32).unwrap()
}

fn assert_close(got: &MlxArray, want: &[f32], label: &str) {
    let got = f32_values(got);
    assert_eq!(got.len(), want.len(), "{label}");
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0_f32, f32::max);
    assert!(worst <= F32_TOL, "{label}: max abs diff {worst}");
}

struct Case {
    text: UniquePtr<MlxArray>,
    text_ids: UniquePtr<MlxArray>,
    image: UniquePtr<MlxArray>,
    image_ids: UniquePtr<MlxArray>,
    cond: UniquePtr<MlxArray>,
    cond_ids: UniquePtr<MlxArray>,
}

impl Case {
    fn new() -> Self {
        Self {
            text: tokens(&[1, 5, 12], 1001),
            text_ids: mlxcel_core::reshape(&prepare_text_ids(1, 5), &[5, 4]),
            image: tokens(&[1, 6, 8], 1002),
            image_ids: image_ids(32, 48, None, 0.5),
            cond: tokens(&[1, 4, 8], 1003),
            cond_ids: image_ids(32, 32, Some(0), 0.5),
        }
    }

    fn inputs(&self, with_reference: bool) -> Flux3Inputs<'_> {
        Flux3Inputs {
            image: ModeInput {
                tokens: &self.image,
                ids: &self.image_ids,
            },
            image_cond: with_reference.then(|| ModeInput {
                tokens: &self.cond,
                ids: &self.cond_ids,
            }),
            text: ModeInput {
                tokens: &self.text,
                ids: &self.text_ids,
            },
        }
    }
}

#[test]
fn the_tiny_transformer_matches_upstream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let case = Case::new();
    let flow = tiny(true);
    let text_only = flow.forward(&case.inputs(false), 0.7, Some(0.55)).unwrap();
    assert_eq!(mlxcel_core::array_shape(&text_only), vec![1, 6, 8]);
    assert_close(&text_only, &TEXT_ONLY, "text only");
    let with_reference = flow.forward(&case.inputs(true), 0.7, Some(0.55)).unwrap();
    assert_close(&with_reference, &WITH_REFERENCE, "text and one reference");
    let base = tiny(false).forward(&case.inputs(false), 0.7, None).unwrap();
    assert_close(&base, &BASE_TEXT_ONLY, "no flow map");
}

#[test]
fn the_cases_are_distinguishable() {
    // The tolerance is far below the differences the reference stream and the
    // flow-map embedding make, so each case checks its own path.
    let gap = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    };
    assert!(gap(&TEXT_ONLY, &WITH_REFERENCE) > 20.0 * F32_TOL);
    assert!(gap(&TEXT_ONLY, &BASE_TEXT_ONLY) > 1000.0 * F32_TOL);
}

#[test]
fn the_target_time_goes_with_the_flow_map_only() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let case = Case::new();
    let e = tiny(true)
        .forward(&case.inputs(false), 0.7, None)
        .err()
        .unwrap();
    assert!(e.to_string().contains("flow-map"), "{e}");
    let e = tiny(false)
        .forward(&case.inputs(false), 0.7, Some(0.5))
        .err()
        .unwrap();
    assert!(e.to_string().contains("flow-map"), "{e}");
    // The flow map's output moves with the target time.
    let flow = tiny(true);
    let a = f32_values(&flow.forward(&case.inputs(false), 0.7, Some(0.55)).unwrap());
    let b = f32_values(&flow.forward(&case.inputs(false), 0.7, Some(0.1)).unwrap());
    assert_ne!(a, b);
}

#[test]
fn timestep_embedding_rounds_the_scaled_time_to_bf16() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // bf16(0.3) = 0.30078125; 1000 * that = 300.78125, which bf16 rounds to
    // 300. The embedding's first frequency is 1, so its first two lanes are
    // cos(300) and sin(300), not cos(300.78...).
    let t = mlxcel_core::full_f32(&[1], 0.3, dtype::BFLOAT16);
    let emb = flux3_timestep_embedding(&t);
    assert_eq!(mlxcel_core::array_shape(&emb), vec![1, 1, 256]);
    assert_eq!(mlxcel_core::array_dtype(&emb), dtype::BFLOAT16);
    let v = f32_values(&emb);
    // Round to the nearest bf16, ties to even.
    let bf16 = |x: f32| {
        let b = x.to_bits();
        f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
    };
    assert_eq!(v[0], bf16(300.0_f32.cos()));
    assert_eq!(v[128], bf16(300.0_f32.sin()));
    assert_ne!(v[0], bf16(300.78125_f32.cos()));
    // In f32 nothing is rounded: 1000 * 0.3 = 300.0 (f32), exactly.
    let t = mlxcel_core::full_f32(&[2], 0.25, dtype::FLOAT32);
    let emb = flux3_timestep_embedding(&t);
    assert_eq!(mlxcel_core::array_shape(&emb), vec![2, 1, 256]);
    let v = f32_values(&emb);
    assert!((v[0] - 250.0_f32.cos()).abs() < 1e-6);
}

#[test]
fn the_published_package_has_359_tensors() {
    // `manifest.json` of flux-3-image-klein: "tensors": 359; the base model
    // has no `ref_time_in`.
    assert_eq!(expected_keys(&Flux3Config::default()).len(), 359);
    let base = Flux3Config {
        flow_map: false,
        ..Flux3Config::default()
    };
    assert_eq!(expected_keys(&base).len(), 357);
}

#[test]
fn a_mismatched_package_names_missing_and_unexpected_tensors() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = tiny_config(true);
    let mut weights = tiny_weights(&config);
    weights.remove("txt_in.weight");
    weights.insert(
        "transformer.extra.weight".into(),
        mlxcel_core::zeros(&[1], dtype::FLOAT32),
    );
    let e = Flux3Transformer::from_weights(config, weights, dtype::FLOAT32)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("missing [txt_in.weight]"), "{e}");
    assert!(e.contains("unexpected [transformer.extra.weight]"), "{e}");
}

#[test]
fn bf16_weights_run_in_bf16() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = tiny_config(true);
    let weights = tiny_weights(&config);
    let model = Flux3Transformer::from_weights(config, weights, dtype::BFLOAT16).unwrap();
    let case = Case::new();
    let out = model.forward(&case.inputs(true), 0.7, Some(0.55)).unwrap();
    assert_eq!(mlxcel_core::array_dtype(&out), dtype::BFLOAT16);
    // bf16 stays near the f32 reference.
    let got = f32_values(&out);
    let worst = got
        .iter()
        .zip(&WITH_REFERENCE)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0_f32, f32::max);
    assert!(worst < 0.02, "bf16 vs f32 {worst}");
}
