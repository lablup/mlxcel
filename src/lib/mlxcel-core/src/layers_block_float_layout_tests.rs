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

//! Bias-free embedding tables and MLA projections are read in the block-float
//! layout their shapes name, whatever pair the config declares (issue #4061).

use super::{MultiLinear, QuantizedEmbedding, QuantizedMultiLinear, UnifiedEmbedding};
use crate::hardware::{QuantMode, QuantModeSupport, quant_mode_support};
use crate::{MlxArray, UniquePtr, ffi, utils::array_to_vec_f32, weights::WeightMap};

const ROWS: i32 = 6;
const WIDTH: i32 = 64;

/// Mode, group size, bits, and a declared pair that is another layout.
type Layout = (&'static str, QuantMode, i32, i32, (i32, i32));

const LAYOUTS: [Layout; 3] = [
    ("nvfp4", QuantMode::Nvfp4, 16, 4, (64, 4)),
    ("mxfp4", QuantMode::Mxfp4, 32, 4, (16, 4)),
    ("mxfp8", QuantMode::Mxfp8, 32, 8, (64, 4)),
];

/// A matrix `t` without biases.
fn packed(mode: &str, group_size: i32, bits: i32) -> WeightMap {
    let values: Vec<f32> = (0..ROWS * WIDTH)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02)
        .collect();
    let dense = ffi::from_slice_f32(&values, &[ROWS, WIDTH]);
    let packed = ffi::quantize_weights_with_mode(&dense, group_size, bits, mode);
    WeightMap::from([
        ("t.weight".to_string(), ffi::quantized_weights_w(&packed)),
        (
            "t.scales".to_string(),
            ffi::quantized_weights_scales(&packed),
        ),
    ])
}

/// The matrix as MLX dequantizes it when it is told the right layout.
fn reference(weights: &WeightMap, mode: &str, group_size: i32, bits: i32) -> UniquePtr<MlxArray> {
    // SAFETY: a null `biases` is what the block-float modes take.
    unsafe {
        ffi::dequantize(
            &weights["t.weight"],
            &weights["t.scales"],
            std::ptr::null(),
            group_size,
            bits,
            mode,
        )
    }
}

fn assert_close(what: &str, got: &MlxArray, want: &MlxArray) {
    assert_eq!(ffi::array_shape(got), ffi::array_shape(want), "{what}");
    let floats = |array: &MlxArray| {
        let array = ffi::contiguous(&ffi::astype(array, crate::dtype::FLOAT32), false);
        ffi::eval(&array);
        array_to_vec_f32(&array)
    };
    for (got, want) in floats(got).into_iter().zip(floats(want)) {
        assert!((got - want).abs() <= 1e-3, "{what}: {got}, not {want}");
    }
}

/// A `[1, 2, WIDTH]` activation.
fn activation() -> UniquePtr<MlxArray> {
    let values: Vec<f32> = (0..2 * WIDTH).map(|i| (i % 7) as f32 * 0.01).collect();
    ffi::from_slice_f32(&values, &[1, 2, WIDTH])
}

fn dense_product(x: &MlxArray, matrix: &MlxArray) -> UniquePtr<MlxArray> {
    let matrix = ffi::astype(matrix, crate::dtype::FLOAT32);
    ffi::matmul(x, &ffi::transpose(&matrix))
}

#[test]
fn a_bias_free_table_is_read_in_the_layout_of_its_shapes() {
    let _lock = crate::streams::lock_default_device();
    for (mode, kind, group_size, bits, other) in LAYOUTS {
        if quant_mode_support(kind) != QuantModeSupport::Native {
            continue;
        }
        let weights = packed(mode, group_size, bits);
        for declared in [(group_size, bits), other] {
            let what = format!("{mode} declared as {declared:?}");
            let table = UnifiedEmbedding::from_weights(&weights, "t", declared.0, declared.1)
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            // First, because MLX ends the process on a lookup in another one.
            let layout = table.quantized().expect("a packed table");
            assert_eq!(
                (layout.mode.as_str(), layout.group_size, layout.bits),
                (mode, group_size, bits),
                "{what}"
            );

            let dense = reference(&weights, mode, group_size, bits);
            let ids = ffi::from_slice_i32(&[4, 0, ROWS - 1], &[3]);
            assert_close(&what, &table.forward(&ids), &ffi::take(&dense, &ids, 0));
            let x = activation();
            assert_close(&what, &table.as_linear(&x), &dense_product(&x, &dense));
        }
    }
}

#[test]
fn a_bias_free_multi_linear_is_read_in_the_layout_of_its_shapes() {
    let _lock = crate::streams::lock_default_device();
    for (mode, kind, group_size, bits, other) in LAYOUTS {
        if quant_mode_support(kind) != QuantModeSupport::Native {
            continue;
        }
        // One head per row pair: `[heads, out, in]`.
        let flat = packed(mode, group_size, bits);
        let weights: WeightMap = flat
            .iter()
            .map(|(name, plane)| {
                let columns = ffi::array_shape(plane)[1];
                (name.clone(), ffi::reshape(plane, &[2, ROWS / 2, columns]))
            })
            .collect();
        for declared in [(group_size, bits), other] {
            let what = format!("{mode} declared as {declared:?}");
            let projection =
                QuantizedMultiLinear::from_weights(&weights, "t", declared.0, declared.1)
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
            assert_eq!(
                (projection.mode, projection.group_size, projection.bits),
                (mode, group_size, bits),
                "{what}"
            );

            let dense = ffi::reshape(
                &reference(&flat, mode, group_size, bits),
                &[2, ROWS / 2, WIDTH],
            );
            assert_close(&what, &projection.dequantize(), &dense);
            let x = ffi::broadcast_to(&activation(), &[1, 2, 2, WIDTH]);
            let matrix = ffi::astype(&dense, crate::dtype::FLOAT32);
            let want = ffi::matmul(&x, &ffi::swap_axes(&matrix, -1, -2));
            assert_close(&what, &projection.forward(&x), &want);
        }
    }
}

/// Zero points make a table affine whatever its shapes look like, and shapes of
/// no block-float layout leave the declared pair in place.
#[test]
fn other_tables_keep_the_declared_layout() {
    let _lock = crate::streams::lock_default_device();
    let values: Vec<f32> = (0..ROWS * WIDTH).map(|i| (i % 13) as f32 * 0.1).collect();
    let dense = ffi::from_slice_f32(&values, &[ROWS, WIDTH]);
    // Groups of 32 have the word and scale counts of MXFP4 and MXFP8.
    for (group_size, bits) in [(32, 4), (32, 8), (64, 4), (64, 8)] {
        let packed = ffi::quantize_weights(&dense, group_size, bits);
        let weights = WeightMap::from([
            ("t.weight".to_string(), ffi::quantized_weights_w(&packed)),
            (
                "t.scales".to_string(),
                ffi::quantized_weights_scales(&packed),
            ),
            (
                "t.biases".to_string(),
                ffi::quantized_weights_biases(&packed),
            ),
        ]);
        let table = QuantizedEmbedding::from_weights(&weights, "t", group_size, bits)
            .expect("an affine table");
        assert_eq!(
            (table.mode.as_str(), table.group_size, table.bits),
            ("affine", group_size, bits)
        );
        // SAFETY: the biases outlive the call.
        let reference = unsafe {
            ffi::dequantize(
                &weights["t.weight"],
                &weights["t.scales"],
                weights["t.biases"].as_ref().expect("biases"),
                group_size,
                bits,
                "affine",
            )
        };
        let ids = ffi::from_slice_i32(&[2, 5], &[2]);
        let (got, want) = (table.forward(&ids), ffi::take(&reference, &ids, 0));
        ffi::eval(&got);
        ffi::eval(&want);
        assert_eq!(
            ffi::array_to_raw_bytes(&got),
            ffi::array_to_raw_bytes(&want)
        );
        let MultiLinear::Quantized(projection) =
            MultiLinear::from_weights(&weights, "t", group_size, bits).expect("affine")
        else {
            panic!("the projection is packed");
        };
        assert_eq!(
            (projection.mode, projection.group_size, projection.bits),
            ("affine", group_size, bits)
        );
    }

    // Floating point scales belong to no block-float mode.
    let weights = WeightMap::from([
        (
            "t.weight".to_string(),
            ffi::zeros(&[ROWS, 8], crate::dtype::UINT32),
        ),
        (
            "t.scales".to_string(),
            ffi::zeros(&[ROWS, 2], crate::dtype::FLOAT32),
        ),
    ]);
    if quant_mode_support(QuantMode::Mxfp4) == QuantModeSupport::Native {
        let table = QuantizedEmbedding::from_weights(&weights, "t", 32, 4).expect("declared");
        assert_eq!(
            (table.mode.as_str(), table.group_size, table.bits),
            ("mxfp4", 32, 4)
        );
    }
    // The MLA projection refuses them at load instead: MLX throws "Scale type
    // must be uint8" for a block-float plane inside quantized_matmul, an
    // uncatchable abort at the first forward (issue #4110).
    let err = QuantizedMultiLinear::from_weights(&weights, "t", 32, 4)
        .err()
        .expect("float scales on a bias-free MLA plane must be refused");
    assert!(err.contains("t.scales") && err.contains("float32"), "{err}");
}
