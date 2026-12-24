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

use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::{decode_equivalent_projection, verify_rows_projection};

fn synth(shape: &[i32], phase: f32) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|i| 0.5 * (0.37 * i as f32 + phase).sin())
        .collect();
    mlxcel_core::astype(&mlxcel_core::from_slice_f32(&data, shape), dtype::BFLOAT16)
}

fn quantized_linear(out_dim: i32, in_dim: i32) -> UnifiedLinear {
    let packed = mlxcel_core::quantize_weights(&synth(&[out_dim, in_dim], 0.3), 64, 4);
    let mut weights = WeightMap::new();
    weights.insert(
        "proj.weight".to_string(),
        mlxcel_core::quantized_weights_w(&packed),
    );
    weights.insert(
        "proj.scales".to_string(),
        mlxcel_core::quantized_weights_scales(&packed),
    );
    weights.insert(
        "proj.biases".to_string(),
        mlxcel_core::quantized_weights_biases(&packed),
    );
    UnifiedLinear::from_weights(&weights, "proj", 64, 4).expect("quantized linear")
}

fn row_bytes(array: &MlxArray, row: i32) -> Vec<u8> {
    let shape = mlxcel_core::array_shape(array);
    let row = mlxcel_core::slice(array, &[0, row, 0], &[shape[0], row + 1, shape[2]]);
    let row = mlxcel_core::contiguous(&row, false);
    mlxcel_core::eval(&row);
    mlxcel_core::array_to_raw_bytes(&row)
}

/// Issue #4228: off Metal a quantized verify projection runs a block in
/// calls of at most `OFF_METAL_ROW_EXACT_QUANTIZED_ROWS` rows, so every row
/// keeps the bytes of the single-row decode call at any block width, including
/// widths at and past CUDA's 8-row `qmv` window, where one call would take
/// `qmm_sm80`. The grouping is asserted on every backend; that a group keeps
/// each row's single-row bytes is a property of the device's kernels, so it
/// is asserted where it was measured (compute capability 12.1) and printed
/// elsewhere. On Metal the projections keep their single call, which the
/// exactness probe covers there.
#[test]
fn quantized_verify_rows_match_single_row_calls_off_metal() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if mlxcel_core::metal_is_available() {
        return;
    }
    let measured = super::verify_row_groups_measured_exact();
    // The 8-row boundary below was measured on compute capability 12.1; 10.x
    // routes up to 64 affine rows through `affine_qmv_tc` instead.
    let sm_121 = mlxcel_core::cuda_arch::cuda_compute_capability() == Some((12, 1));
    let linear = quantized_linear(256, 256);
    assert!(matches!(linear, UnifiedLinear::Quantized { .. }));
    let group = super::OFF_METAL_ROW_EXACT_QUANTIZED_ROWS;
    for rows in [2, 7, 8, 9, 15, 16, 33] {
        let x = synth(&[1, rows, 256], rows as f32);
        // The calls the helpers promise: consecutive groups of at most
        // `group` rows, each one `forward`.
        let grouped: Vec<Vec<u8>> = (0..rows)
            .map(|row| {
                let start = row / group * group;
                let stop = (start + group).min(rows);
                let x_group = mlxcel_core::slice(&x, &[0, start, 0], &[1, stop, 256]);
                row_bytes(&linear.forward(&x_group), row - start)
            })
            .collect();
        let singles: Vec<Vec<u8>> = (0..rows)
            .map(|row| {
                let x_row = mlxcel_core::slice(&x, &[0, row, 0], &[1, row + 1, 256]);
                row_bytes(&linear.forward(&x_row), 0)
            })
            .collect();
        for (label, out) in [
            (
                "decode_equivalent_projection",
                decode_equivalent_projection(&linear, &x),
            ),
            (
                "verify_rows_projection",
                verify_rows_projection(&linear, &x),
            ),
        ] {
            assert_eq!(mlxcel_core::array_shape(&out), vec![1, rows, 256]);
            for row in 0..rows {
                let bytes = row_bytes(&out, row);
                assert!(
                    bytes == grouped[row as usize],
                    "{label}: {rows} rows, row {row} differs from its {group}-row group call"
                );
                if measured {
                    assert!(
                        bytes == singles[row as usize],
                        "{label}: {rows} rows, row {row} differs from its single-row call"
                    );
                }
            }
        }
        let group_differs = (0..rows)
            .filter(|&row| grouped[row as usize] != singles[row as usize])
            .count();
        let whole = linear.forward(&x);
        let differing = (0..rows)
            .filter(|&row| row_bytes(&whole, row) != singles[row as usize])
            .count();
        eprintln!(
            "{rows} rows: {group_differs} rows of the {group}-row groups and {differing} rows \
             of one call differ from single-row calls"
        );
        // Why the row groups exist: measured on GB10 (sm_121), one call keeps
        // every row's bytes through 7 rows and changes all of them from 8.
        if rows >= 8 && sm_121 {
            assert!(
                differing > 0,
                "{rows} rows in one call now match single-row calls; the CUDA qmv window moved"
            );
        }
    }
}

/// Off Metal a dense verify projection runs one row at a time, so every row
/// gets decode's `gemv` bytes (the ModelOpt NVFP4 pack keeps the GatedDeltaNet
/// and PLE projections dense; issue #4228).
#[test]
fn dense_verify_rows_match_single_row_calls_off_metal() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if mlxcel_core::metal_is_available() {
        return;
    }
    let mut weights = WeightMap::new();
    weights.insert("proj.weight".to_string(), synth(&[96, 128], 0.9));
    let linear = UnifiedLinear::from_weights(&weights, "proj", 64, 4).expect("dense linear");
    assert!(matches!(linear, UnifiedLinear::Regular(_)));
    for rows in [2, 4, 8] {
        let x = synth(&[1, rows, 128], rows as f32 + 0.5);
        let out = verify_rows_projection(&linear, &x);
        assert_eq!(mlxcel_core::array_shape(&out), vec![1, rows, 96]);
        for row in 0..rows {
            let x_row = mlxcel_core::slice(&x, &[0, row, 0], &[1, row + 1, 128]);
            assert!(
                row_bytes(&out, row) == row_bytes(&linear.forward(&x_row), 0),
                "{rows} rows, row {row} differs from its single-row call"
            );
        }
    }
}

/// The row groups are consecutive calls of `chunk` rows with a shorter last
/// one, and their outputs come back in row order. Independent of the backend:
/// the projection only copies, so the output must equal the input.
#[test]
fn row_chunks_call_consecutive_groups_and_keep_row_order() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    const WIDTH: i32 = 3;
    for rows in [2, 7, 8, 15, 16] {
        // Every value differs, so a reordered or repeated group shows.
        let data: Vec<f32> = (0..rows * WIDTH).map(|i| i as f32).collect();
        let x = mlxcel_core::from_slice_f32(&data, &[1, rows, WIDTH]);
        for chunk in [1, 7] {
            let calls = std::cell::RefCell::new(Vec::new());
            let out = super::in_row_chunks(&x, chunk, |group| {
                calls.borrow_mut().push(mlxcel_core::array_shape(group)[1]);
                mlxcel_core::copy(group)
            });
            let mut expected = vec![chunk; (rows / chunk) as usize];
            if rows % chunk != 0 {
                expected.push(rows % chunk);
            }
            assert_eq!(
                calls.into_inner(),
                expected,
                "{rows} rows, chunks of {chunk}"
            );
            assert_eq!(mlxcel_core::array_shape(&out), vec![1, rows, WIDTH]);
            for row in 0..rows {
                assert!(
                    row_bytes(&out, row) == row_bytes(&x, row),
                    "{rows} rows, chunks of {chunk}: row {row} moved"
                );
            }
        }
    }
}
