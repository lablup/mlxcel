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

//! Span-layout and merge-contract tests for the DeepSeek-V4.1 VLM wrapper.

use super::build_span_rows;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::vision::merge::masked_scatter;
use mlxcel_core::utils::array_to_vec_f32;

#[test]
fn span_rows_interleave_aligner_rows_with_a_newline_per_row() {
    let _guard = mlx_test_guard();
    // 2x3 Aligner grid: values 0..6 in reading order, one channel.
    let aligner = mlxcel_core::from_slice_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[6, 1]);
    let start = mlxcel_core::from_slice_f32(&[100.0], &[1]);
    let newline = mlxcel_core::from_slice_f32(&[200.0], &[1]);
    let end = mlxcel_core::from_slice_f32(&[300.0], &[1]);
    let rows = build_span_rows(&aligner, 2, 3, &start, &newline, &end, 1);
    assert_eq!(mlxcel_core::array_shape(&rows), vec![2 * (3 + 1) + 2, 1]);
    assert_eq!(
        array_to_vec_f32(&rows),
        vec![100.0, 0.0, 1.0, 2.0, 200.0, 3.0, 4.0, 5.0, 200.0, 300.0]
    );
}

/// The wrapper scatters in prompt order through the shared `masked_scatter`
/// contract: every masked position takes the next feature row, untouched
/// positions keep the text embedding.
#[test]
fn merge_scatters_span_rows_into_the_image_positions_in_order() {
    let _guard = mlx_test_guard();
    let base = mlxcel_core::from_slice_f32(&[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0], &[1, 4, 2]);
    let input_ids = mlxcel_core::from_slice_i32(&[0, 7, 7, 0], &[1, 4]);
    let token = mlxcel_core::from_slice_i32(&[7], &[1]);
    let mask = mlxcel_core::equal(&input_ids, &token);
    let mask = mlxcel_core::broadcast_to(
        &mlxcel_core::expand_dims(&mask, -1),
        &mlxcel_core::array_shape(&base),
    );
    let features = mlxcel_core::from_slice_f32(&[10.0, 11.0, 12.0, 13.0], &[1, 2, 2]);
    let merged = masked_scatter(&base, &mask, &features);
    assert_eq!(
        array_to_vec_f32(&merged),
        vec![1.0, 1.0, 10.0, 11.0, 12.0, 13.0, 4.0, 4.0]
    );
}

#[test]
fn missing_vision_tower_message_names_the_family_and_the_fix() {
    let message = super::missing_vision_tower_message();
    assert!(message.contains("DeepSeek-V4.1"), "{message}");
    assert!(message.contains("vision"), "{message}");
    assert!(message.contains("text-only"), "{message}");
}
