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

use super::*;
use crate::imagegen::testing::values;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::qwen3_5_sequence_tower::tests::{
    assert_within_floor, refs, tiny_input, tiny_weights,
};

fn config() -> GatedDeltaSequenceConfig {
    GatedDeltaSequenceConfig {
        num_key_heads: 2,
        num_value_heads: 2,
        key_head_dim: 32,
        value_head_dim: 32,
        conv_kernel: 4,
        norm_eps: 1e-6,
        group_size: 64,
        bits: 4,
    }
}

fn layer(weights: &WeightMap) -> GatedDeltaSequence {
    GatedDeltaSequence::from_weights(weights, config(), "tower.layers.1.linear_attn").unwrap()
}

fn rows(x: &MlxArray, from: i32, to: i32) -> Vec<f32> {
    let mut start = vec![0; mlxcel_core::array_shape(x).len()];
    let mut stop = mlxcel_core::array_shape(x);
    start[1] = from;
    stop[1] = to;
    values(&mlxcel_core::slice(x, &start, &stop))
}

#[test]
fn prefix_reversal_keeps_padding_and_is_an_involution() {
    let _guard = mlx_test_guard();
    let order = prefix_reversal(3, 5).unwrap();
    assert_eq!(values(&order), [2.0, 1.0, 0.0, 3.0, 4.0]);
    let twice = mlxcel_core::take(&order, &order, 0);
    assert_eq!(values(&twice), [0.0, 1.0, 2.0, 3.0, 4.0]);
    assert!(prefix_reversal(6, 5).is_err());
}

#[test]
fn both_directions_match_the_reference() {
    let _guard = mlx_test_guard();
    let gdn = layer(&tiny_weights("tower."));
    let refs = refs();
    let x = tiny_input();
    let order = prefix_reversal(14, 19).unwrap();
    for (name, order) in [("gdn", None), ("gdn.reversed", Some(&*order))] {
        let out = gdn.forward(&x, order);
        for (part, got) in [("output", &out.output), ("query", &out.query)] {
            let want = &refs[&format!("{name}.{part}")];
            assert_eq!(
                mlxcel_core::array_shape(got),
                mlxcel_core::array_shape(want)
            );
            assert_within_floor(&format!("{name}.{part}"), &values(got), &refs);
        }
    }
}

/// Running backwards is running forwards over flipped input.
#[test]
fn reversed_scan_equals_flipping_the_input_by_hand() {
    let _guard = mlx_test_guard();
    let gdn = layer(&tiny_weights("tower."));
    let x = tiny_input();
    let order = prefix_reversal(19, 19).unwrap();
    let by_hand = gdn.forward(&mlxcel_core::take(&x, &order, 1), None);
    let reversed = gdn.forward(&x, Some(&order));
    let flipped = mlxcel_core::take(&by_hand.output, &order, 1);
    assert_eq!(values(&reversed.output), values(&flipped));
}

/// The scan is causal in its own direction, so padding after the valid prefix
/// cannot reach it in either direction.
#[test]
fn padding_does_not_reach_the_valid_prefix() {
    let _guard = mlx_test_guard();
    let gdn = layer(&tiny_weights("tower."));
    let x = tiny_input();
    let noisy = mlxcel_core::utils::concatenate(
        &mlxcel_core::slice(&x, &[0, 0, 0], &[1, 14, 64]),
        &mlxcel_core::full_f32(&[1, 5, 64], 3.0, dtype::BFLOAT16),
        1,
    );
    let order = prefix_reversal(14, 19).unwrap();
    for order in [None, Some(&*order)] {
        let (a, b) = (gdn.forward(&x, order), gdn.forward(&noisy, order));
        assert_eq!(rows(&a.output, 0, 14), rows(&b.output, 0, 14));
        assert_ne!(rows(&a.output, 14, 19), rows(&b.output, 14, 19));
    }
}

#[test]
fn conv_weight_loads_from_either_layout_only() {
    let _guard = mlx_test_guard();
    let mut weights = tiny_weights("tower.");
    let name = "tower.layers.1.linear_attn.conv1d.weight";
    let want = values(&layer(&weights).forward(&tiny_input(), None).output);
    let swapped = mlxcel_core::swap_axes(&weights[name], 1, 2);
    weights.insert(name.to_string(), swapped);
    assert_eq!(
        values(&layer(&weights).forward(&tiny_input(), None).output),
        want
    );
    weights.insert(
        name.to_string(),
        mlxcel_core::zeros(&[192, 5, 1], dtype::BFLOAT16),
    );
    let error = GatedDeltaSequence::from_weights(&weights, config(), "tower.layers.1.linear_attn")
        .err()
        .unwrap();
    assert!(error.contains("[192, 5, 1]"), "{error}");
}
