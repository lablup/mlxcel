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

//! The depth decoder's frame helpers: EOS normalization and the per-codebook
//! embedding sum.

use super::*;
use mlxcel_core::layers::Embedding;

fn table(rows: usize, width: usize) -> Embedding {
    let values: Vec<f32> = (0..rows * width).map(|i| (i % 7) as f32).collect();
    Embedding::new(mlxcel_core::from_slice_f32(
        &values,
        &[rows as i32, width as i32],
    ))
}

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
fn a_frame_with_an_eos_code_becomes_all_eos() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    assert_eq!(
        normalize_eos([3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 2016], 2016),
        [2016; 12]
    );
    assert_eq!(
        normalize_eos([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 2016),
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    );
}

#[test]
fn embed_frames_sums_the_per_codebook_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Table rows hold `(row % 7)`; code k reads row `code[k] + 2k`, and the
    // frame embedding is the sum over the 12 codebooks.
    let width = 2;
    // 12 codebooks x 4 codes: codebook k reads row `code[k] + 4k`.
    let table = table(48, width);
    let codes = [0i32, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
    let frame = mlxcel_core::from_slice_i32(&codes, &[1, 12]);
    let embedded = embed_frames(&table, &frame);
    let values = read_f32(&embedded);
    assert_eq!(values.len(), width);
    for (col, value) in values.iter().enumerate() {
        let expected: f32 = (0..12)
            .map(|k| (((codes[k] as usize + 4 * k) * width + col) % 7) as f32)
            .sum();
        assert!(
            (value - expected).abs() < 1e-5,
            "col {col}: value {value} vs {expected}"
        );
    }
}
