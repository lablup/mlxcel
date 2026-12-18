// Copyright 2026 Lablup Inc.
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

//! A packed plane whose weight is not `uint32`, or a bias-free plane whose
//! scales are not `uint8`, is refused when `UnifiedLinear` or
//! `QuantizedEmbedding` loads it (issue #4119). MLX throws on either at the
//! first forward, where the throw is an uncatchable abort.

use super::{QuantizedEmbedding, UnifiedEmbedding, UnifiedLinear};
use crate::hardware::{QuantMode, QuantModeSupport, quant_mode_support};
use crate::{dtype, ffi, weights::WeightMap};

/// A 4-bit affine plane: `[16, 8]` packed words describe 64 inputs, one group
/// of 64 per row, with scales and biases in `scales_dtype`.
fn affine_plane(scales_dtype: i32) -> WeightMap {
    let mut weights = WeightMap::new();
    weights.insert("p.weight".into(), ffi::zeros(&[16, 8], dtype::UINT32));
    weights.insert("p.scales".into(), ffi::ones(&[16, 1], scales_dtype));
    weights.insert("p.biases".into(), ffi::zeros(&[16, 1], scales_dtype));
    weights
}

/// A bias-free mxfp4 plane: `[16, 8]` packed words, two groups of 32 per row,
/// with scales in `scales_dtype`.
fn bias_free_plane(scales_dtype: i32) -> WeightMap {
    let mut weights = WeightMap::new();
    weights.insert("p.weight".into(), ffi::zeros(&[16, 8], dtype::UINT32));
    weights.insert("p.scales".into(), ffi::ones(&[16, 2], scales_dtype));
    weights
}

/// A real block-float plane as MLX quantizes it.
fn quantized_plane(mode: &str, group_size: i32, bits: i32) -> WeightMap {
    let values: Vec<f32> = (0..16 * 64)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02)
        .collect();
    let dense = ffi::from_slice_f32(&values, &[16, 64]);
    let packed = ffi::quantize_weights_with_mode(&dense, group_size, bits, mode);
    WeightMap::from([
        ("p.weight".to_string(), ffi::quantized_weights_w(&packed)),
        (
            "p.scales".to_string(),
            ffi::quantized_weights_scales(&packed),
        ),
    ])
}

#[test]
fn unified_linear_refuses_a_packed_weight_that_is_not_uint32() {
    for float in [dtype::FLOAT32, dtype::BFLOAT16] {
        for with_biases in [true, false] {
            let mut weights = if with_biases {
                affine_plane(dtype::FLOAT16)
            } else {
                bias_free_plane(dtype::UINT8)
            };
            weights.insert("p.weight".into(), ffi::zeros(&[16, 8], float));
            let name = dtype::name(float);
            let err = UnifiedLinear::from_weights(&weights, "p", 64, 4)
                .err()
                .expect("a float packed weight must be refused");
            assert!(
                err.contains("p.weight") && err.contains(name) && err.contains("uint32"),
                "{err}"
            );
            let mode = if with_biases { "affine" } else { "mxfp4" };
            let err = UnifiedLinear::from_weights_with_mode(&weights, "p", 32, 4, mode)
                .err()
                .expect("a float packed weight must be refused with an explicit mode");
            assert!(err.contains("p.weight") && err.contains(name), "{err}");
        }
    }
}

#[test]
fn unified_linear_refuses_a_bias_free_plane_with_float_scales() {
    for float in [dtype::FLOAT32, dtype::FLOAT16, dtype::BFLOAT16] {
        let weights = bias_free_plane(float);
        let name = dtype::name(float);
        let err = UnifiedLinear::from_weights(&weights, "p", 64, 4)
            .err()
            .expect("float block-float scales must be refused");
        assert!(
            err.contains("p.scales") && err.contains(name) && err.contains("uint8"),
            "{err}"
        );
        let err = UnifiedLinear::from_weights_with_mode(&weights, "p", 32, 4, "mxfp4")
            .err()
            .expect("float block-float scales must be refused with an explicit mode");
        assert!(err.contains("p.scales") && err.contains(name), "{err}");
    }
}

#[test]
fn quantized_embedding_refuses_a_bias_free_table_with_float_scales() {
    for float in [dtype::FLOAT32, dtype::FLOAT16, dtype::BFLOAT16] {
        let weights = bias_free_plane(float);
        let name = dtype::name(float);
        let err = QuantizedEmbedding::from_weights_with_mode(&weights, "p", 32, 4, "mxfp4")
            .err()
            .expect("float block-float scales must be refused");
        assert!(
            err.contains("p.scales") && err.contains(name) && err.contains("uint8"),
            "{err}"
        );
        let err = UnifiedEmbedding::from_weights(&weights, "p", 64, 4)
            .err()
            .expect("float block-float scales must be refused through the auto-detecting loader");
        assert!(err.contains("p.scales") && err.contains(name), "{err}");
    }
}

#[test]
fn honest_planes_still_load() {
    // Affine planes keep float scales and biases in every dtype a converter
    // writes.
    for float in [dtype::FLOAT32, dtype::FLOAT16, dtype::BFLOAT16] {
        let weights = affine_plane(float);
        let layer = UnifiedLinear::from_weights(&weights, "p", 64, 4)
            .unwrap_or_else(|e| panic!("affine {} plane must load: {e}", dtype::name(float)));
        assert!(matches!(layer, UnifiedLinear::Quantized { .. }));
        QuantizedEmbedding::from_weights_with_mode(&weights, "p", 64, 4, "affine")
            .unwrap_or_else(|e| panic!("affine {} table must load: {e}", dtype::name(float)));
    }
    // Real block-float planes, where the backend runs the mode.
    for (mode, kind, group_size, bits) in [
        ("nvfp4", QuantMode::Nvfp4, 16, 4),
        ("mxfp4", QuantMode::Mxfp4, 32, 4),
        ("mxfp8", QuantMode::Mxfp8, 32, 8),
    ] {
        if quant_mode_support(kind) != QuantModeSupport::Native {
            continue;
        }
        let weights = quantized_plane(mode, group_size, bits);
        match UnifiedLinear::from_weights(&weights, "p", 64, 4)
            .unwrap_or_else(|e| panic!("{mode} plane must load: {e}"))
        {
            UnifiedLinear::Quantized { weight, .. } => {
                assert_eq!(
                    (weight.mode.as_str(), weight.group_size),
                    (mode, group_size)
                );
            }
            _ => panic!("{mode} plane must load quantized"),
        }
        let table = UnifiedEmbedding::from_weights(&weights, "p", 64, 4)
            .unwrap_or_else(|e| panic!("{mode} table must load: {e}"));
        assert!(matches!(table, UnifiedEmbedding::Quantized(_)));
    }
}

#[test]
fn fused_qkv_refuses_planes_of_the_wrong_dtype() {
    use super::FusedQKVLinear;
    let triple = |weight_dtype: i32, scales_dtype: i32, with_biases: bool| {
        let mut weights = WeightMap::new();
        for p in ["a.q_proj", "a.k_proj", "a.v_proj"] {
            weights.insert(format!("{p}.weight"), ffi::zeros(&[16, 8], weight_dtype));
            let groups = if with_biases { 1 } else { 2 };
            weights.insert(
                format!("{p}.scales"),
                ffi::ones(&[16, groups], scales_dtype),
            );
            if with_biases {
                weights.insert(format!("{p}.biases"), ffi::zeros(&[16, 1], scales_dtype));
            }
        }
        weights
    };
    let load = |weights: &WeightMap, group_size: i32, mode: &str| {
        FusedQKVLinear::from_weights_separate_with_mode(weights, "a", group_size, 4, 1, 1, 16, mode)
    };
    let err = load(&triple(dtype::FLOAT32, dtype::FLOAT16, true), 64, "affine")
        .err()
        .expect("a float packed q/k/v weight must be refused");
    assert!(
        err.contains("a.q_proj.weight") && err.contains("float32"),
        "{err}"
    );
    if quant_mode_support(QuantMode::Mxfp4) == QuantModeSupport::Native {
        let err = load(&triple(dtype::UINT32, dtype::FLOAT32, false), 32, "mxfp4")
            .err()
            .expect("float block-float q/k/v scales must be refused");
        assert!(
            err.contains("a.q_proj.scales") && err.contains("uint8"),
            "{err}"
        );
    }
    load(&triple(dtype::UINT32, dtype::FLOAT16, true), 64, "affine")
        .expect("an honest affine q/k/v triple must still load");
}
