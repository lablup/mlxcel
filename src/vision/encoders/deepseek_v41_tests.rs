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

//! Unit tests for the DeepSeek-V4.1 ViT and Aligner contracts.

use super::{apply_rotary, space_to_depth, vision_cos_sin};
use crate::models::embedding_test_support::mlx_test_guard;
use mlxcel_core::utils::array_to_vec_f32;

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 1e-6,
            "[{index}] expected {e}, got {a} (full: {actual:?})"
        );
    }
}

/// Hand-computed 2D RoPE tables for a 2x2 grid with `rope_dim = 4` and
/// `theta = 10000`: `inv_freq = [1, 0.01]`, so each position is
/// `[h, h*0.01, w, w*0.01]` and cos/sin are the elementwise trig of that row.
#[test]
fn two_dimensional_rope_tables_match_hand_computed_values() {
    let _guard = mlx_test_guard();
    let (cos, sin) = vision_cos_sin(2, 2, 4, 10_000.0);
    assert_eq!(mlxcel_core::array_shape(&cos), vec![4, 1, 4]);
    assert_eq!(mlxcel_core::array_shape(&sin), vec![4, 1, 4]);

    let cos_one = 0.540_302_3;
    let small_cos = 0.999_95;
    let small_sin = 0.009_999_83;
    let big_sin = 0.841_470_96;

    assert_close(
        &array_to_vec_f32(&cos),
        &[
            1.0, 1.0, 1.0, 1.0, // (0,0)
            1.0, 1.0, cos_one, small_cos, // (0,1)
            cos_one, small_cos, 1.0, 1.0, // (1,0)
            cos_one, small_cos, cos_one, small_cos, // (1,1)
        ],
    );
    assert_close(
        &array_to_vec_f32(&sin),
        &[
            0.0, 0.0, 0.0, 0.0, // (0,0)
            0.0, 0.0, big_sin, small_sin, // (0,1)
            big_sin, small_sin, 0.0, 0.0, // (1,0)
            big_sin, small_sin, big_sin, small_sin, // (1,1)
        ],
    );
}

/// The rotation is the half-split pair the reference applies, not the
/// interleaved (`traditional`) pairing: `[x0*c0 - x2*s0, x1*c1 - x3*s1,
/// x2*c0 + x0*s0, x3*c1 + x1*s1]`.
#[test]
fn apply_rotary_uses_half_split_pairing() {
    let _guard = mlx_test_guard();
    let x = mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4]);
    let cos = mlxcel_core::from_slice_f32(&[0.0, 1.0], &[1, 1, 2]);
    let sin = mlxcel_core::from_slice_f32(&[1.0, 0.0], &[1, 1, 2]);
    let out = apply_rotary(&x, &cos, &sin);
    assert_eq!(mlxcel_core::array_shape(&out), vec![1, 1, 4]);
    assert_close(&array_to_vec_f32(&out), &[-3.0, 2.0, 1.0, 4.0]);
}

/// A 3x3 grid with `r = 2` rounds up to 2x2 output blocks, zero-pads the
/// trailing row and column, and emits each block channel-major (`d`, then
/// row, then column).
#[test]
fn aligner_groups_channel_major_and_zero_pads_the_trailing_block() {
    let _guard = mlx_test_guard();
    // Values 1..=9 in row-major ViT order, one channel.
    let patches =
        mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[9, 1]);
    let out = space_to_depth(&patches, 3, 3, 2, 1);
    assert_eq!(mlxcel_core::array_shape(&out), vec![4, 4]);
    let expected = [
        // out(0,0): rows 0-1 x cols 0-1 -> [[1,2],[4,5]]
        1.0, 2.0, 4.0, 5.0, // out(0,1): cols 2-3, column 3 padded -> [[3,0],[6,0]]
        3.0, 0.0, 6.0, 0.0, // out(1,0): row 3 padded -> [[7,8],[0,0]]
        7.0, 8.0, 0.0, 0.0, // out(1,1): [[9,0],[0,0]]
        9.0, 0.0, 0.0, 0.0,
    ];
    assert_close(&array_to_vec_f32(&out), &expected);
}

/// With two channels the emitted row is channel-major: every `r*r` neighbour
/// of channel 0, then every neighbour of channel 1.
#[test]
fn space_to_depth_is_channel_major_across_a_block() {
    let _guard = mlx_test_guard();
    // 2x2 grid, two channels: [[c0: 1,2 / 3,4], [c1: 10,20 / 30,40]].
    let patches =
        mlxcel_core::from_slice_f32(&[1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0], &[4, 2]);
    let out = space_to_depth(&patches, 2, 2, 2, 2);
    assert_eq!(mlxcel_core::array_shape(&out), vec![1, 8]);
    assert_close(
        &array_to_vec_f32(&out),
        &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
    );
}
