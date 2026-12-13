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

//! `quantize_matrices_in_place`.

use super::*;
use crate::dtype;
use crate::layers::UnifiedLinear;

fn ramp(shape: &[i32]) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let values: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
    ffi::astype(&ffi::from_slice_f32(&values, shape), dtype::BFLOAT16)
}

fn raw(x: &MlxArray) -> Vec<u8> {
    ffi::eval(x);
    ffi::array_to_raw_bytes(x)
}

#[test]
fn only_matrices_are_quantized_and_they_load() {
    let mut weights = WeightMap::new();
    let dense = ramp(&[8, 64]);
    weights.insert("a.proj.weight".into(), ffi::copy(&dense));
    weights.insert("a.norm.weight".into(), ramp(&[64]));
    weights.insert("a.conv.weight".into(), ramp(&[8, 1, 4]));
    weights.insert("a.table".into(), ramp(&[2, 64]));
    quantize_matrices_in_place(&mut weights, 64, 8).unwrap();

    let mut keys: Vec<&str> = weights.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "a.conv.weight",
            "a.norm.weight",
            "a.proj.biases",
            "a.proj.scales",
            "a.proj.weight",
            "a.table"
        ]
    );
    let direct = ffi::quantize_weights(&dense, 64, 8);
    assert_eq!(
        raw(&weights["a.proj.weight"]),
        raw(&ffi::quantized_weights_w(&direct))
    );
    let layer = UnifiedLinear::from_weights(&weights, "a.proj", 64, 8).unwrap();
    assert!(layer.is_quantized());
}

#[test]
fn a_width_that_does_not_divide_is_named() {
    let mut weights = WeightMap::new();
    weights.insert("odd.weight".into(), ramp(&[4, 48]));
    let err = quantize_matrices_in_place(&mut weights, 64, 4).unwrap_err();
    assert!(err.contains("odd.weight") && err.contains("48"), "{err}");
}

#[test]
fn an_unsupported_bit_width_is_refused_before_any_tensor_is_touched() {
    let mut weights = WeightMap::new();
    weights.insert("a.weight".into(), ramp(&[4, 64]));
    assert!(quantize_matrices_in_place(&mut weights, 64, 7).is_err());
    assert!(weights.contains_key("a.weight") && weights.len() == 1);
}

/// A packed weight is an integer matrix; MLX would throw on it.
#[test]
fn an_already_packed_matrix_is_named() {
    let mut weights = WeightMap::new();
    let packed = ffi::quantize_weights(&ramp(&[4, 512]), 64, 8);
    weights.insert("a.weight".into(), ffi::quantized_weights_w(&packed));
    let err = quantize_matrices_in_place(&mut weights, 64, 8).unwrap_err();
    assert!(
        err.contains("a.weight") && err.contains("floating"),
        "{err}"
    );
}
