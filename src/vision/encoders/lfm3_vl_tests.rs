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

// `expect_err` requires Debug on the Ok payload, which MLX arrays do not
// implement; these are all error-path assertions.
#![allow(clippy::err_expect)]

use mlxcel_core::weights::WeightMap;

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;

fn extract_f32(arr: &MlxArray) -> Vec<f32> {
    let f = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&f);
    mlxcel_core::array_to_raw_bytes(&f)
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn grid_positions_visit_merge_blocks_before_inner_positions() {
    // A 4x6 grid with merge size 2: three 2x2 blocks across the top row,
    // then three below, each block raster over its four in-block positions.
    let positions = grid_positions(4, 6, 2);
    let expected = vec![
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (0, 4),
        (0, 5),
        (1, 4),
        (1, 5),
        (2, 0),
        (2, 1),
        (3, 0),
        (3, 1),
        (2, 2),
        (2, 3),
        (3, 2),
        (3, 3),
        (2, 4),
        (2, 5),
        (3, 4),
        (3, 5),
    ];
    assert_eq!(positions, expected);
    // Every cell appears exactly once.
    let mut sorted = positions.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), 24);
}

#[test]
fn axial_rope_tables_match_a_hand_computed_table() {
    // head_dim 8 -> spatial_dim 4, two frequencies [theta^0, theta^(-1/2)].
    // A 2x2 grid with merge 2 is a single block: (0,0), (0,1), (1,0), (1,1).
    let theta = 4.0f32;
    let (cos, sin) = axial_rope_tables(2, 2, 8, theta, 2);
    assert_eq!(cos.len(), 4 * 8);
    assert_eq!(sin.len(), 4 * 8);
    let f0 = 1.0f32;
    let f1 = (4.0f32).powf(-0.5); // 0.5
    // Row 0, col 0: every angle is zero.
    for i in 0..8 {
        let got = cos[i];
        assert!((got - 1.0).abs() < 1e-6, "cos[0][{i}] = {got}");
        assert!(sin[i].abs() < 1e-6, "sin[0][{i}] = {}", sin[i]);
    }
    // Row 4 (row 0, col 1): angles [0, 0, f0, f1] duplicated.
    let angles = [0.0f32, 0.0, f0, f1, 0.0, 0.0, f0, f1];
    for (i, angle) in angles.iter().enumerate() {
        let idx = 8 + i;
        assert!(
            (cos[idx] - angle.cos()).abs() < 1e-6,
            "cos[1][{i}] mismatch"
        );
        assert!(
            (sin[idx] - angle.sin()).abs() < 1e-6,
            "sin[1][{i}] mismatch"
        );
    }
    // Row 8 (row 1, col 0): angles [f0, f1, 0, 0] duplicated.
    let angles = [f0, f1, 0.0, 0.0, f0, f1, 0.0, 0.0];
    for (i, angle) in angles.iter().enumerate() {
        let idx = 16 + i;
        assert!(
            (cos[idx] - angle.cos()).abs() < 1e-6,
            "cos[2][{i}] mismatch"
        );
        assert!(
            (sin[idx] - angle.sin()).abs() < 1e-6,
            "sin[2][{i}] mismatch"
        );
    }
}

#[test]
fn vision_conv_merge_order_round_trip_is_the_identity() {
    let _guard = mlx_test_guard();
    let (h, w, c) = (4, 6, 3);
    let values = (0..h * w * c)
        .map(|i| i as f32 * 0.25 - 3.0)
        .collect::<Vec<_>>();
    let merged = mlxcel_core::from_slice_f32(&values, &[1, h * w, c]);
    let raster = reorder_merge_to_raster(&merged, h, w, 2);
    assert_eq!(mlxcel_core::array_shape(&raster), vec![1, h, w, c]);
    let back = reorder_raster_to_merge(&raster, h, w, 2);
    assert_eq!(mlxcel_core::array_shape(&back), vec![1, h * w, c]);
    assert_eq!(extract_f32(&back), values);
}

fn linear(weights: &mut WeightMap, name: &str, out_dim: i32, in_dim: i32, scale: f32) {
    let values = (0..out_dim * in_dim)
        .map(|i| ((i as f32 * 0.37).sin() + 0.5) * scale)
        .collect::<Vec<_>>();
    weights.insert(
        format!("{name}.weight"),
        mlxcel_core::from_slice_f32(&values, &[out_dim, in_dim]),
    );
}

fn norm(weights: &mut WeightMap, name: &str, dim: i32) {
    weights.insert(
        format!("{name}.weight"),
        mlxcel_core::ones(&[dim], mlxcel_core::dtype::FLOAT32),
    );
}

fn tiny_tower(layer_types: &[&str]) -> (Lfm3VlVisionTower, i32, i32) {
    let cfg = Lfm3VlVisionConfig {
        hidden_size: 8,
        intermediate_size: 12,
        num_hidden_layers: layer_types.len(),
        num_attention_heads: 2,
        num_key_value_heads: 1,
        in_channels: 1,
        patch_size: 2,
        temporal_patch_size: 1,
        spatial_merge_size: 2,
        conv_kernel_size: 3,
        norm_eps: 1e-5,
        layer_types: layer_types.iter().map(|s| (*s).to_string()).collect(),
        rope_parameters: Lfm3VlRopeParameters {
            rope_type: "axial".into(),
            rope_theta: 1e4,
        },
    };
    let patch_dim = cfg.patch_dim();
    let mut weights = WeightMap::new();
    linear(&mut weights, "v.patchifier", 8, patch_dim, 0.2);
    norm(&mut weights, "v.embedding_norm", 8);
    for (index, kind) in layer_types.iter().enumerate() {
        let p = format!("v.layers.{index}");
        norm(&mut weights, &format!("{p}.operator_norm"), 8);
        norm(&mut weights, &format!("{p}.ffn_norm"), 8);
        linear(&mut weights, &format!("{p}.feed_forward.w1"), 12, 8, 0.2);
        linear(&mut weights, &format!("{p}.feed_forward.w2"), 8, 12, 0.2);
        linear(&mut weights, &format!("{p}.feed_forward.w3"), 12, 8, 0.2);
        // head_dim = 8 / 2 = 4
        if *kind == "full_attention" {
            linear(&mut weights, &format!("{p}.self_attn.q_proj"), 8, 8, 0.2);
            linear(&mut weights, &format!("{p}.self_attn.k_proj"), 4, 8, 0.2);
            linear(&mut weights, &format!("{p}.self_attn.v_proj"), 4, 8, 0.2);
            linear(&mut weights, &format!("{p}.self_attn.out_proj"), 8, 8, 0.2);
            norm(&mut weights, &format!("{p}.self_attn.q_layernorm"), 4);
            norm(&mut weights, &format!("{p}.self_attn.k_layernorm"), 4);
        } else {
            linear(&mut weights, &format!("{p}.conv.in_proj"), 24, 8, 0.2);
            linear(&mut weights, &format!("{p}.conv.out_proj"), 8, 8, 0.2);
            let values = (0..8 * 3 * 3)
                .map(|i| ((i as f32 * 0.11).cos()) * 0.1)
                .collect::<Vec<_>>();
            weights.insert(
                format!("{p}.conv.spatial_conv.weight"),
                mlxcel_core::from_slice_f32(&values, &[8, 3, 3, 1]),
            );
        }
    }
    let tower = Lfm3VlVisionTower::from_weights(&weights, "v", &cfg, 64, 4)
        .expect("build tiny LFM3-VL vision tower");
    (tower, patch_dim, 8)
}

fn two_frame_pixels(patch_dim: i32, frames: i32, grid: i32) -> Vec<f32> {
    let rows = frames * grid * grid;
    (0..rows * patch_dim)
        .map(|i| ((i as f32 * 0.13).sin()) * 0.5)
        .collect()
}

#[test]
fn frame_local_loop_matches_running_each_temporal_group_alone() {
    let _guard = mlx_test_guard();
    for layer_types in [&["full_attention"][..], &["conv"][..]] {
        let (tower, patch_dim, hidden) = tiny_tower(layer_types);
        let (h, w, t) = (4i32, 4i32, 2i32);
        let values = two_frame_pixels(patch_dim, t, h);
        let all = mlxcel_core::from_slice_f32(&values, &[t * h * w, patch_dim]);
        let combined = tower
            .forward(&all, &[(t, h, w)])
            .expect("combined frame forward");
        assert_eq!(mlxcel_core::array_shape(&combined), vec![t * h * w, hidden]);

        // Slice each frame's patches out and run it on its own.
        let frame_rows = (h * w) as usize;
        let mut alone = Vec::new();
        for frame in 0..t as usize {
            let start = frame * frame_rows;
            let rows = values
                [start * patch_dim as usize..(start + frame_rows) * patch_dim as usize]
                .to_vec();
            let one = mlxcel_core::from_slice_f32(&rows, &[frame_rows as i32, patch_dim]);
            let out = tower.forward(&one, &[(1, h, w)]).expect("single frame");
            alone.extend(extract_f32(&out));
        }
        assert_eq!(extract_f32(&combined), alone, "types {layer_types:?}");
    }
}

#[test]
fn patch_count_mismatch_is_an_error() {
    let _guard = mlx_test_guard();
    let (tower, patch_dim, _) = tiny_tower(&["full_attention"]);
    let pixels = mlxcel_core::from_slice_f32(&vec![0.0; 5 * patch_dim as usize], &[5, patch_dim]);
    let err = tower
        .forward(&pixels, &[(1, 2, 2)])
        .err()
        .expect("expected an error");
    assert!(err.contains("does not match grid_thw"), "{err}");
}

#[test]
fn config_validation_names_bad_layer_types_and_rope() {
    let cfg = Lfm3VlVisionConfig {
        layer_types: vec!["conv".into()],
        num_hidden_layers: 2,
        ..Lfm3VlVisionConfig::default()
    };
    assert!(
        cfg.validate()
            .err()
            .expect("expected an error")
            .contains("layer_types")
    );
    let mut cfg = Lfm3VlVisionConfig {
        num_hidden_layers: 1,
        layer_types: vec!["conv".into()],
        ..Lfm3VlVisionConfig::default()
    };
    cfg.rope_parameters.rope_type = "default".into();
    assert!(
        cfg.validate()
            .err()
            .expect("expected an error")
            .contains("axial")
    );
}
