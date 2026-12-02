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

use super::cast_for_embedding_merge;
use crate::vision::encoders::minicpmo::concat_arrays;
use mlxcel_core::{
    array_dtype, array_shape, astype, dtype, expand_dims, from_slice_f32, from_slice_i32,
    layers::UnifiedEmbedding, utils::array_to_vec_f32, weights::WeightMap, zeros,
};

#[test]
fn minicpmv47_packed_embeddings_keep_pixels_and_features_fractional() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // One affine group of 64 zero nibbles dequantizes to its bias, 0.25.
    let mut weights = WeightMap::new();
    weights.insert("table.weight".into(), zeros(&[1, 8], dtype::UINT32));
    for (name, value) in [("scales", 0.5), ("biases", 0.25)] {
        let plane = astype(&from_slice_f32(&[value], &[1, 1]), dtype::FLOAT16);
        weights.insert(format!("table.{name}"), plane);
    }
    let table = UnifiedEmbedding::from_weights(&weights, "table", 64, 4).unwrap();
    assert_eq!(array_dtype(table.weight()), dtype::UINT32);
    let embeddings = table.forward(&from_slice_i32(&[0], &[1, 1]));
    assert_eq!(array_dtype(&embeddings), dtype::FLOAT16);

    let pixels = from_slice_f32(&[-0.5, 0.75], &[1, 1, 1, 2]);
    let tower_input = cast_for_embedding_merge(&pixels, &embeddings);
    assert_eq!(array_dtype(&tower_input), dtype::FLOAT16);
    assert_eq!(array_to_vec_f32(&tower_input), [-0.5, 0.75]);

    let mut feature_values = [0.375; 64];
    feature_values[63] = -0.125;
    let projected = from_slice_f32(&feature_values, &[1, 64]);
    let features = cast_for_embedding_merge(&projected, &embeddings);
    let merged = concat_arrays(&[embeddings, expand_dims(&features, 0)], 1);
    assert_eq!(array_dtype(&merged), dtype::FLOAT16);
    assert_eq!(array_shape(&merged), [1, 2, 64]);
    let values = array_to_vec_f32(&merged);
    assert_eq!(&values[..64], &[0.25; 64]);
    assert_eq!(&values[64..], &feature_values);
}
