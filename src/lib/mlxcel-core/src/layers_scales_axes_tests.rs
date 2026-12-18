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

//! A quantized plane whose `scales` cover fewer output rows than its `weight`
//! is refused at load (issue #3457). MLX validates only the batch axes and
//! the last axis, so before the check such a plane loaded and its qmv kernel
//! read past the scales buffer. The quantized embedding loader takes the same
//! check (issue #3568): its lookup gathers `scales` and `biases` rows by token
//! id, and its tied head indexes `scales` by output row in qmv.

use super::{
    QuantizedEmbedding, QuantizedMultiLinear, UnifiedEmbedding, UnifiedLinear,
    check_scales_leading_axes,
};
use crate::{dtype, ffi, weights::WeightMap};

/// A 4-bit affine plane: `[64, 8]` packed words describe 64 inputs, one group
/// of 64 per row, with `scale_rows` rows of scales and biases.
fn affine_plane(scale_rows: i32) -> WeightMap {
    let mut weights = WeightMap::new();
    weights.insert("p.weight".into(), ffi::zeros(&[64, 8], dtype::UINT32));
    weights.insert(
        "p.scales".into(),
        ffi::zeros(&[scale_rows, 1], dtype::FLOAT16),
    );
    weights.insert(
        "p.biases".into(),
        ffi::zeros(&[scale_rows, 1], dtype::FLOAT16),
    );
    weights
}

#[test]
fn unified_linear_refuses_scales_with_fewer_rows_than_the_weight() {
    let weights = affine_plane(32);
    let err = UnifiedLinear::from_weights_with_mode(&weights, "p", 64, 4, "affine")
        .err()
        .expect("short scales must be refused");
    assert!(err.contains("p.scales"), "{err}");
    assert!(err.contains("[32, 1]") && err.contains("[64, 8]"), "{err}");

    UnifiedLinear::from_weights_with_mode(&affine_plane(64), "p", 64, 4, "affine")
        .expect("matching scales still load");
}

#[test]
fn leading_axes_check_names_each_mismatch() {
    assert!(check_scales_leading_axes("p", &[64, 8], &[64, 1], Some(&[64, 1])).is_ok());
    let rank = check_scales_leading_axes("p", &[64, 8], &[64], None).unwrap_err();
    assert!(
        rank.contains("p.scales") && rank.contains("same rank"),
        "{rank}"
    );
    let experts = check_scales_leading_axes("p", &[4, 64, 8], &[3, 64, 1], None).unwrap_err();
    assert!(
        experts.contains("p.scales") && experts.contains("[3, 64, 1]"),
        "{experts}"
    );
    let biases = check_scales_leading_axes("p", &[64, 8], &[64, 1], Some(&[32, 1])).unwrap_err();
    assert!(biases.contains("p.biases"), "{biases}");
}

#[test]
fn quantized_embedding_refuses_scales_with_fewer_rows_than_the_weight() {
    let err = QuantizedEmbedding::from_weights_with_mode(&affine_plane(32), "p", 64, 4, "affine")
        .err()
        .expect("short scales must be refused");
    assert!(err.contains("p.scales"), "{err}");
    assert!(err.contains("[32, 1]") && err.contains("[64, 8]"), "{err}");

    QuantizedEmbedding::from_weights_with_mode(&affine_plane(64), "p", 64, 4, "affine")
        .expect("matching scales still load");
}

#[test]
fn unified_embedding_refuses_scales_with_fewer_rows_than_the_weight() {
    let err = UnifiedEmbedding::from_weights(&affine_plane(32), "p", 64, 4)
        .err()
        .expect("short scales must be refused through the auto-detecting loader");
    assert!(err.contains("p.scales"), "{err}");
    assert!(err.contains("[32, 1]") && err.contains("[64, 8]"), "{err}");

    let table = UnifiedEmbedding::from_weights(&affine_plane(64), "p", 64, 4)
        .expect("matching scales still load");
    assert!(matches!(table, UnifiedEmbedding::Quantized(_)));
}

#[test]
fn quantized_embedding_refuses_short_biases_under_matching_scales() {
    let mut weights = affine_plane(64);
    weights.insert("p.biases".into(), ffi::zeros(&[32, 1], dtype::FLOAT16));
    let err = QuantizedEmbedding::from_weights_with_mode(&weights, "p", 64, 4, "affine")
        .err()
        .expect("short biases must be refused");
    assert!(err.contains("p.biases") && err.contains("[32, 1]"), "{err}");
    let err = UnifiedEmbedding::from_weights(&weights, "p", 64, 4)
        .err()
        .expect("short biases must be refused through the auto-detecting loader");
    assert!(err.contains("p.biases") && err.contains("[32, 1]"), "{err}");
}

#[test]
fn block_float_embedding_checks_scales_rows_without_biases() {
    // mxfp4: 4-bit, group_size 32, no zero points. `[64, 8]` packed words
    // describe 64 inputs, two groups of 32 per row.
    let plane = |scale_rows: i32| {
        let mut weights = WeightMap::new();
        weights.insert("p.weight".into(), ffi::zeros(&[64, 8], dtype::UINT32));
        weights.insert(
            "p.scales".into(),
            ffi::zeros(&[scale_rows, 2], dtype::UINT8),
        );
        weights
    };
    let table = UnifiedEmbedding::from_weights(&plane(64), "p", 32, 4)
        .expect("a matching block-float table still loads");
    match table {
        UnifiedEmbedding::Quantized(q) => assert_eq!(q.mode, "mxfp4"),
        UnifiedEmbedding::HadamardQuantized { .. } => {
            panic!("a table without a staged Hadamard manifest must not load rotated")
        }
        UnifiedEmbedding::Regular(_) => panic!("a .scales table must load quantized"),
    }
    let err = UnifiedEmbedding::from_weights(&plane(16), "p", 32, 4)
        .err()
        .expect("short block-float scales must be refused");
    assert!(err.contains("p.scales") && err.contains("[16, 2]"), "{err}");
}

/// A 4-bit affine MLA multi-linear plane: 4 heads of `[16, 8]` packed words,
/// one group of 64 inputs per row, with `scale_heads` x `scale_rows` scales and
/// `bias_heads` x `scale_rows` biases.
fn multi_linear_plane(scale_heads: i32, scale_rows: i32, bias_heads: i32) -> WeightMap {
    let mut weights = WeightMap::new();
    weights.insert("m.weight".into(), ffi::zeros(&[4, 16, 8], dtype::UINT32));
    weights.insert(
        "m.scales".into(),
        ffi::zeros(&[scale_heads, scale_rows, 1], dtype::FLOAT16),
    );
    weights.insert(
        "m.biases".into(),
        ffi::zeros(&[bias_heads, scale_rows, 1], dtype::FLOAT16),
    );
    weights
}

#[test]
fn quantized_multi_linear_refuses_short_scales_leading_axes() {
    // Issue #4107: the MLA `embed_q` / `unembed_out` loader skipped the check,
    // so a short head or row axis loaded and qmv read past the scales buffer.
    let err = QuantizedMultiLinear::from_weights(&multi_linear_plane(4, 8, 4), "m", 64, 4)
        .err()
        .expect("short scales rows must be refused");
    assert!(
        err.contains("m.scales") && err.contains("[4, 8, 1]"),
        "{err}"
    );
    assert!(err.contains("[4, 16, 8]"), "{err}");

    let err = QuantizedMultiLinear::from_weights(&multi_linear_plane(2, 16, 2), "m", 64, 4)
        .err()
        .expect("short scales heads must be refused");
    assert!(
        err.contains("m.scales") && err.contains("[2, 16, 1]"),
        "{err}"
    );

    let layer = QuantizedMultiLinear::from_weights(&multi_linear_plane(4, 16, 4), "m", 64, 4)
        .expect("a well-formed plane still loads");
    assert_eq!((layer.group_size, layer.bits), (64, 4));
}

#[test]
fn quantized_multi_linear_refuses_biases_that_differ_from_scales() {
    let err = QuantizedMultiLinear::from_weights(&multi_linear_plane(4, 16, 2), "m", 64, 4)
        .err()
        .expect("short biases must be refused");
    assert!(
        err.contains("m.biases") && err.contains("[2, 16, 1]"),
        "{err}"
    );
}

#[test]
fn quantized_embedding_refuses_a_packed_table_that_is_not_uint32() {
    // Issue #4107: MLX throws on a non-uint32 packed table at the first lookup,
    // as an uncatchable abort across the bridge, so the loader refuses it.
    for float in [dtype::FLOAT32, dtype::BFLOAT16] {
        let mut weights = affine_plane(64);
        weights.insert("p.weight".into(), ffi::zeros(&[64, 8], float));
        let err = QuantizedEmbedding::from_weights_with_mode(&weights, "p", 64, 4, "affine")
            .err()
            .expect("a float packed table must be refused");
        let name = dtype::name(float);
        assert!(err.contains("p.weight") && err.contains(name), "{err}");
        let err = UnifiedEmbedding::from_weights(&weights, "p", 64, 4)
            .err()
            .expect("a float packed table must be refused through the auto-detecting loader");
        assert!(err.contains("p.weight") && err.contains(name), "{err}");
    }
}

#[test]
fn quantized_multi_linear_refuses_a_packed_weight_that_is_not_uint32() {
    // Issue #4110: MLX throws on a non-uint32 packed plane inside
    // `quantized_matmul` at the first MLA forward, as an uncatchable abort
    // across the bridge, so the loader refuses it. Both the affine plane and a
    // bias-free one take the guard.
    for float in [dtype::FLOAT32, dtype::BFLOAT16] {
        for with_biases in [true, false] {
            let mut weights = multi_linear_plane(4, 16, 4);
            if !with_biases {
                weights.remove("m.biases");
            }
            weights.insert("m.weight".into(), ffi::zeros(&[4, 16, 8], float));
            let err = QuantizedMultiLinear::from_weights(&weights, "m", 64, 4)
                .err()
                .expect("a float packed MLA plane must be refused");
            let name = dtype::name(float);
            assert!(err.contains("m.weight") && err.contains(name), "{err}");
        }
    }
}

#[test]
fn quantized_multi_linear_checks_a_declared_pair_against_the_widths() {
    // Issue #4110: a bias-free plane is block-float, so it runs only if its
    // scales are uint8 and its shapes name a layout MLX has a kernel for.
    // `[4, 16, 8]` packed words at 4-bit describe 64 inputs.
    let bias_free = |scales: crate::UniquePtr<crate::MlxArray>| {
        let mut weights = WeightMap::new();
        weights.insert("m.weight".into(), ffi::zeros(&[4, 16, 8], dtype::UINT32));
        weights.insert("m.scales".into(), scales);
        weights
    };

    // Float scales are refused by dtype, whatever the declared pair, including
    // one that matches the widths (two groups of 32 at 4-bit is 64 inputs):
    // MLX throws "Scale type must be uint8" for them inside quantized_matmul.
    for (scale_groups, group_size, bits) in [(2, 32, 4), (1, 32, 4), (1, 64, 8)] {
        let weights = bias_free(ffi::zeros(&[4, 16, scale_groups], dtype::FLOAT16));
        let err = QuantizedMultiLinear::from_weights(&weights, "m", group_size, bits)
            .err()
            .unwrap_or_else(|| {
                panic!("float16 scales at {group_size} / {bits} must be refused at load")
            });
        assert!(
            err.contains("m.scales") && err.contains("float16") && err.contains("uint8"),
            "{err}"
        );
    }

    // Byte scales whose ratio (8 words per group of 1) names no block-float
    // layout MLX has a kernel for.
    let weights = bias_free(ffi::zeros(&[4, 16, 8], dtype::UINT8));
    let err = QuantizedMultiLinear::from_weights(&weights, "m", 64, 4)
        .err()
        .expect("byte scales that name no block-float layout must be refused");
    assert!(
        err.contains("m.weight") && err.contains("[4, 16, 8]"),
        "{err}"
    );

    // Positive controls: uint8 scales at two groups of 32 (mxfp4) load when
    // the backend runs the mode, and the affine plane keeps loading.
    let weights = bias_free(ffi::zeros(&[4, 16, 2], dtype::UINT8));
    let runnable = crate::hardware::QuantMode::from_mlx_name("mxfp4")
        .map(crate::hardware::quant_mode_support)
        == Some(crate::hardware::QuantModeSupport::Native);
    let result = QuantizedMultiLinear::from_weights(&weights, "m", 32, 4);
    if runnable {
        let layer = result.expect("a uint8 mxfp4 plane must load");
        assert_eq!((layer.mode, layer.group_size, layer.bits), ("mxfp4", 32, 4));
    }
    QuantizedMultiLinear::from_weights(&multi_linear_plane(4, 16, 4), "m", 64, 4)
        .expect("an honest affine plane must still load");
}
