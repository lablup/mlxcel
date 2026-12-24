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

//! Gemma 4 vision output standardization loads and applies `std_bias` /
//! `std_scale` (issue #4273 item 1).
//!
//! transformers computes `(x - std_bias.float()) * std_scale.float()` after the
//! pooler's `sqrt(hidden_size)` scale (modeling_gemma4.py:2099-2104). The
//! pre-fix encoder subtracted zeros and multiplied by ones, so a tower built
//! with `standardize: true` returned the unstandardized features.

use mlxcel_core::utils::array_to_vec_f32;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{Gemma4VisionConfig, Gemma4VisionModel};

/// Deterministic linear congruential generator, so the test does not depend on
/// a random-number crate or its version.
struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (self.0 >> 33) as u32;
        (bits as f32 / (1u32 << 31) as f32) * 2.0 - 1.0
    }

    fn values(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.next_f32() * scale).collect()
    }

    fn insert(&mut self, weights: &mut WeightMap, name: &str, shape: &[i32], scale: f32) {
        let count: usize = shape.iter().map(|&d| d as usize).product();
        let values = self.values(count, scale);
        weights.insert(
            name.to_string(),
            mlxcel_core::from_slice_f32(&values, shape),
        );
    }
}

const HIDDEN: usize = 8;
const INTERMEDIATE: usize = 16;
const HEADS: usize = 2;
const HEAD_DIM: usize = 4;
const PATCH: usize = 2;
const POS: usize = 4;

fn tiny_config(standardize: bool) -> Gemma4VisionConfig {
    serde_json::from_value(serde_json::json!({
        "model_type": "gemma4_vision",
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 1,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "head_dim": HEAD_DIM,
        "patch_size": PATCH,
        "pooling_kernel_size": 1,
        "position_embedding_size": POS,
        "standardize": standardize,
    }))
    .unwrap()
}

/// Weights for one tiny Gemma 4 vision tower under `prefix`.
fn tower_weights(rng: &mut Lcg, prefix: &str) -> WeightMap {
    let mut weights = WeightMap::new();
    rng.insert(
        &mut weights,
        &format!("{prefix}.patch_embedder.input_proj.weight"),
        &[HIDDEN as i32, (3 * PATCH * PATCH) as i32],
        0.2,
    );
    rng.insert(
        &mut weights,
        &format!("{prefix}.patch_embedder.position_embedding_table"),
        &[2, POS as i32, HIDDEN as i32],
        0.1,
    );
    let layer = format!("{prefix}.encoder.layers.0");
    for projection in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        rng.insert(
            &mut weights,
            &format!("{layer}.self_attn.{projection}.linear.weight"),
            &[HIDDEN as i32, HIDDEN as i32],
            0.2,
        );
    }
    for norm in ["q_norm", "k_norm"] {
        rng.insert(
            &mut weights,
            &format!("{layer}.self_attn.{norm}.weight"),
            &[HEAD_DIM as i32],
            0.1,
        );
    }
    for norm in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ] {
        let mut values = rng.values(HIDDEN, 0.1);
        for value in &mut values {
            *value += 1.0;
        }
        weights.insert(
            format!("{layer}.{norm}.weight"),
            mlxcel_core::from_slice_f32(&values, &[HIDDEN as i32]),
        );
    }
    for (name, shape) in [
        ("gate_proj", [INTERMEDIATE as i32, HIDDEN as i32]),
        ("up_proj", [INTERMEDIATE as i32, HIDDEN as i32]),
        ("down_proj", [HIDDEN as i32, INTERMEDIATE as i32]),
    ] {
        rng.insert(
            &mut weights,
            &format!("{layer}.mlp.{name}.linear.weight"),
            &shape,
            0.2,
        );
    }
    weights
}

fn insert_standardization(weights: &mut WeightMap, prefix: &str, bias: &[f32], scale: &[f32]) {
    weights.insert(
        format!("{prefix}.std_bias"),
        mlxcel_core::from_slice_f32(bias, &[HIDDEN as i32]),
    );
    weights.insert(
        format!("{prefix}.std_scale"),
        mlxcel_core::from_slice_f32(scale, &[HIDDEN as i32]),
    );
}

fn pixel_values(rng: &mut Lcg) -> UniquePtr<MlxArray> {
    let count = 3 * (2 * PATCH) * (2 * PATCH);
    let values = rng.values(count, 1.0);
    mlxcel_core::from_slice_f32(&values, &[1, 3, (2 * PATCH) as i32, (2 * PATCH) as i32])
}

fn read(array: &MlxArray) -> Vec<f32> {
    mlxcel_core::eval(array);
    array_to_vec_f32(array)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn standardization_subtracts_bias_and_scales_each_channel() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prefix = "vision_tower";
    let bias: Vec<f32> = (0..HIDDEN).map(|i| (i as f32 - 3.5) * 4.0).collect();
    let scale: Vec<f32> = (0..HIDDEN).map(|i| 0.25 + 0.05 * i as f32).collect();

    // The unstandardized tower returns the raw pooled, sqrt-scaled features.
    let mut raw_rng = Lcg(0x5161_1DEF_0000_0002);
    let raw_weights = tower_weights(&mut raw_rng, prefix);
    let raw_tower =
        Gemma4VisionModel::from_weights(&raw_weights, prefix, &tiny_config(false), 64, 4).unwrap();
    let pixels = pixel_values(&mut raw_rng);
    let raw = read(&raw_tower.forward(&pixels, (2, 2)));
    assert_eq!(raw.len(), 4 * HIDDEN);

    // The standardized tower applies `(x - std_bias) * std_scale` per channel.
    let mut rng = Lcg(0x5161_1DEF_0000_0002);
    let mut weights = tower_weights(&mut rng, prefix);
    insert_standardization(&mut weights, prefix, &bias, &scale);
    let tower =
        Gemma4VisionModel::from_weights(&weights, prefix, &tiny_config(true), 64, 4).unwrap();
    let got = read(&tower.forward(&pixels, (2, 2)));

    let expected: Vec<f32> = raw
        .iter()
        .enumerate()
        .map(|(i, value)| (value - bias[i % HIDDEN]) * scale[i % HIDDEN])
        .collect();
    assert!(
        max_abs_diff(&got, &expected) < 1e-5,
        "standardized features differ from (x - std_bias) * std_scale: got {got:?}, expected {expected:?}"
    );
    // The pre-fix no-op returned `raw` unchanged, so the assertion above fails
    // on current code: the two outputs are far apart with these values.
    assert!(max_abs_diff(&got, &raw) > 1.0);
}

#[test]
fn missing_standardization_tensor_fails_load_by_name() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prefix = "vision_tower";
    let bias = vec![0.0_f32; HIDDEN];
    let scale = vec![1.0_f32; HIDDEN];

    let mut rng = Lcg(0x5161_1DEF_0000_0003);
    let mut no_bias = tower_weights(&mut rng, prefix);
    no_bias.insert(
        format!("{prefix}.std_scale"),
        mlxcel_core::from_slice_f32(&scale, &[HIDDEN as i32]),
    );
    let error = Gemma4VisionModel::from_weights(&no_bias, prefix, &tiny_config(true), 64, 4)
        .err()
        .expect("missing std_bias must fail the load");
    assert!(
        error.contains("std_bias"),
        "error should name the missing tensor: {error}"
    );

    let mut no_scale = tower_weights(&mut rng, prefix);
    no_scale.insert(
        format!("{prefix}.std_bias"),
        mlxcel_core::from_slice_f32(&bias, &[HIDDEN as i32]),
    );
    let error = Gemma4VisionModel::from_weights(&no_scale, prefix, &tiny_config(true), 64, 4)
        .err()
        .expect("missing std_scale must fail the load");
    assert!(
        error.contains("std_scale"),
        "error should name the missing tensor: {error}"
    );

    let mut short = tower_weights(&mut rng, prefix);
    short.insert(
        format!("{prefix}.std_bias"),
        mlxcel_core::from_slice_f32(&bias[..HIDDEN - 1], &[HIDDEN as i32 - 1]),
    );
    short.insert(
        format!("{prefix}.std_scale"),
        mlxcel_core::from_slice_f32(&scale, &[HIDDEN as i32]),
    );
    let error = Gemma4VisionModel::from_weights(&short, prefix, &tiny_config(true), 64, 4)
        .err()
        .expect("wrong-length std_bias must fail the load");
    assert!(
        error.contains("std_bias"),
        "error should name the mismatched tensor: {error}"
    );
}

#[test]
fn standardize_false_leaves_features_untouched_and_loads_no_tensors() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // EmbeddingGemma 2 declares `standardize: false` and ships no std tensors;
    // the tower must load without them and keep returning the raw features.
    let prefix = "vision_tower";
    let mut rng = Lcg(0x5161_1DEF_0000_0004);
    let weights = tower_weights(&mut rng, prefix);
    let tower =
        Gemma4VisionModel::from_weights(&weights, prefix, &tiny_config(false), 64, 4).unwrap();
    let pixels = pixel_values(&mut rng);
    let out = read(&tower.forward(&pixels, (2, 2)));
    assert!(out.iter().all(|value| value.is_finite()));
    assert_eq!(out.len(), 4 * HIDDEN);
}
