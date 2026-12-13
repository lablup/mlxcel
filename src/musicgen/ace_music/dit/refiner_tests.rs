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
use crate::imagegen::testing::{det, values};
use crate::models::embedding_test_support::mlx_test_guard;
use crate::musicgen::ace_music::dit::config;

const PREFIX: &str = "model.transformer.layers.";

fn weights() -> WeightMap {
    let mut weights = WeightMap::new();
    for i in 2..8 {
        for (field, shape) in FIELDS.iter().zip([&[16, 64][..], &[16, 64], &[]]) {
            let name = format!("{PREFIX}{i}.{field}");
            let value = det(&name, shape, 0.3, 0.0);
            let value = if shape.is_empty() {
                value
            } else {
                mlxcel_core::astype(&value, dtype::BFLOAT16)
            };
            weights.insert(name, value);
        }
    }
    weights
}

fn take(weights: &mut WeightMap) -> Result<Refiner, RefinerError> {
    let config = config::tests::tiny(|_| ()).unwrap();
    Refiner::take(weights, PREFIX, &config.backbone)
}

#[test]
fn each_kind_of_bad_set_has_its_own_error() {
    let _guard = mlx_test_guard();
    let mut whole = weights();
    take(&mut whole).unwrap();
    assert!(whole.is_empty());

    assert_eq!(
        take(&mut WeightMap::new()).err(),
        Some(RefinerError::Missing { first: 2, last: 7 })
    );

    let scale = format!("{PREFIX}4.refiner_scale");
    let mut partial = weights();
    partial.remove(&scale);
    assert_eq!(
        take(&mut partial).err(),
        Some(RefinerError::Incomplete(scale.clone()))
    );

    for extra in [
        format!("{PREFIX}1.refiner_key"),
        "prompt_encoder.transformer.layers.2.refiner_value".to_string(),
    ] {
        let mut more = weights();
        more.insert(
            extra.clone(),
            mlxcel_core::zeros(&[16, 64], dtype::BFLOAT16),
        );
        assert_eq!(take(&mut more).err(), Some(RefinerError::Unexpected(extra)));
    }

    let key = format!("{PREFIX}7.refiner_key");
    let mut misshapen = weights();
    misshapen.insert(key.clone(), mlxcel_core::zeros(&[8, 64], dtype::BFLOAT16));
    assert_eq!(
        take(&mut misshapen).err(),
        Some(RefinerError::Shape {
            name: key,
            found: vec![8, 64],
            expected: vec![16, 64],
        })
    );

    let mut narrow = weights();
    narrow.insert(scale.clone(), mlxcel_core::zeros(&[], dtype::BFLOAT16));
    assert_eq!(
        take(&mut narrow).err(),
        Some(RefinerError::Dtype {
            name: scale,
            expected: "F32",
        })
    );
}

#[test]
fn only_attended_audio_rows_of_refined_layers_change() {
    let _guard = mlx_test_guard();
    let refiner = take(&mut weights()).unwrap();
    let native = |name: &str, shape: &[i32]| {
        mlxcel_core::astype(&det(name, shape, 1.0, 0.0), dtype::BFLOAT16)
    };
    let output = native("output", &[1, 9, 64]);
    let query = native("query", &[1, 9, 2, 32]);
    // Four positions of text, then five audio rows with the last one masked.
    let valid = mlxcel_core::astype(
        &mlxcel_core::from_slice_i32(&[1, 1, 1, 1, 0], &[1, 5, 1]),
        dtype::BOOL,
    );
    let apply = |layer| {
        let mixer = MixerOutput {
            layer,
            output: &output,
            query: &query,
        };
        refiner.apply(&mixer, 4, &valid)
    };
    assert!(apply(1).is_none());
    let refined = values(&apply(2).unwrap());
    let before = values(&output);
    let row = |v: &[f32], i: usize| v[i * 64..(i + 1) * 64].to_vec();
    for i in 0..9 {
        let same = row(&refined, i) == row(&before, i);
        assert_eq!(same, !(4..8).contains(&i), "row {i}");
    }
}
