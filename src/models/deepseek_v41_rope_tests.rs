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

//! Regression tests for the V4.1 RoPE rotation axis and group position.

use super::V41Rope;
use mlxcel_core::utils::array_to_vec_f32;

fn values(count: usize) -> Vec<f32> {
    (0..count).map(|i| i as f32 * 0.1 - 0.5).collect()
}

/// A query tensor is `[B, L, H, D]`, and MLX's fast RoPE rotates along the
/// second-to-last axis. Without the `[B, H, L, D]` transpose the rotation runs
/// along the head axis, so two identical heads of one token get different
/// offsets. This pins the transpose.
#[test]
fn rank_four_rotates_the_token_axis_not_the_head_axis() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let rope = V41Rope::new(2, 10_000.0, None).expect("rope");
    // [B=1, L=3, H=2, D=2]; both heads of each position hold the same pair.
    let mut data = Vec::new();
    for position in 0..3 {
        let a = 0.2 * position as f32 + 0.1;
        let b = 0.05 * position as f32 - 0.4;
        for _head in 0..2 {
            data.push(a);
            data.push(b);
        }
    }
    let x = mlxcel_core::from_slice_f32(&data, &[1, 3, 2, 2]);
    let out = array_to_vec_f32(&rope.apply(&x, 0, 1.0, false));
    for position in 0..3 {
        let base = position * 4;
        assert_eq!(
            out[base..base + 2],
            out[base + 2..base + 4],
            "position {position}: identical heads must rotate identically"
        );
    }
    // Distinct positions still take distinct angles (dims 2 makes the angle the
    // raw position, so positions 1 and 2 differ).
    assert_ne!(out[4..6], out[8..10]);
}

/// Compressed rows rotate with `offset = first_group` and `scale = ratio`, so
/// group `j` lands on the angle of absolute token position
/// `(first_group + j) * ratio`.
#[test]
fn compressed_groups_rotate_at_the_scaled_group_offset() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let rope = V41Rope::new(2, 10_000.0, None).expect("rope");
    // [B=1, G=2, D=2], each group a single pair (1, 0), so the rotation is
    // (cos, sin) of the group's absolute angle.
    let x = mlxcel_core::from_slice_f32(&[1.0, 0.0, 1.0, 0.0], &[1, 2, 2]);
    let out = array_to_vec_f32(&rope.apply(&x, 3, 2.0, false));
    for (group, expected_angle) in [6.0_f32, 8.0].iter().enumerate() {
        let base = group * 2;
        assert!(
            (out[base] - expected_angle.cos()).abs() < 1e-5,
            "group {group} cos: got {}, expected {}",
            out[base],
            expected_angle.cos()
        );
        assert!(
            (out[base + 1] - expected_angle.sin()).abs() < 1e-5,
            "group {group} sin: got {}, expected {}",
            out[base + 1],
            expected_angle.sin()
        );
    }
}

/// The inverse rotation undoes the forward one on the rank-4 path.
#[test]
fn inverse_rope_restores_the_query_tensor() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let rope = V41Rope::new(2, 10_000.0, None).expect("rope");
    let x = mlxcel_core::from_slice_f32(&values(12), &[1, 3, 2, 2]);
    let forward = rope.apply(&x, 5, 1.0, false);
    let restored = array_to_vec_f32(&rope.apply(&forward, 5, 1.0, true));
    for (original, round_trip) in array_to_vec_f32(&x).iter().zip(restored.iter()) {
        assert!(
            (original - round_trip).abs() < 1e-5,
            "{original} did not round-trip: {round_trip}"
        );
    }
}
