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

fn read_f32(array: &MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, mlxcel_core::dtype::FLOAT32);
    match mlxcel_core::try_array_to_raw_bytes(&array) {
        Ok(bytes) => bytes
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        Err(_) => Vec::new(),
    }
}

#[test]
fn expand_audio_repeats_each_placeholder_by_its_clip_count() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let ids = [1, 77, 2, 77, 3];
    let expanded = expand_audio(&ids, 77, &[2, 3]).expect("expansion");
    assert_eq!(expanded, vec![1, 77, 77, 2, 77, 77, 77, 3]);
}

#[test]
fn expand_audio_names_both_counts_on_a_mismatch() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let error = expand_audio(&[1, 77, 2], 77, &[2, 3]).expect_err("count mismatch");
    assert!(error.contains("1"), "{error}");
    assert!(error.contains("2"), "{error}");
}

#[test]
fn merge_speech_scatters_features_onto_placeholder_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let embeddings =
        mlxcel_core::from_slice_f32(&[0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0], &[1, 4, 2]);
    let ids = mlxcel_core::from_slice_i32(&[1, 77, 2, 77], &[1, 4]);
    let features = mlxcel_core::from_slice_f32(&[9.0, 9.0, 8.0, 8.0], &[2, 2]);
    let merged = merge_speech(&embeddings, &ids, Some(&features), 77).expect("merge");
    let values = read_f32(&merged);
    assert_eq!(values, vec![0.0, 0.0, 9.0, 9.0, 2.0, 2.0, 8.0, 8.0]);
}

#[test]
fn merge_speech_with_no_placeholder_is_a_copy() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let embeddings = mlxcel_core::from_slice_f32(&[1.0, 2.0], &[1, 1, 2]);
    let ids = mlxcel_core::from_slice_i32(&[5], &[1, 1]);
    let merged = merge_speech(&embeddings, &ids, None, 77).expect("merge");
    assert_eq!(read_f32(&merged), vec![1.0, 2.0]);
}

#[test]
fn append_eos_frame_adds_one_full_eos_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let codes = mlxcel_core::from_slice_i32(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], &[1, 12]);
    let extended = append_eos_frame(&codes, 2016, 12).expect("append");
    assert_eq!(mlxcel_core::array_shape(&extended), vec![2, 12]);
    let values = super::super::sampler::read_i32(&extended);
    assert_eq!(&values[..12], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    assert_eq!(&values[12..], &[2016; 12]);
}
