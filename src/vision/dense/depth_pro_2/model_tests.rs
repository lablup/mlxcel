// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

use mlxcel_core::utils::array_to_vec_f32;

use super::*;

fn ramp(shape: [i32; 4]) -> Array {
    let count = shape.iter().product::<i32>() as usize;
    let data: Vec<f32> = (0..count).map(|value| value as f32).collect();
    mlxcel_core::from_slice_f32(&data, &shape)
}

#[test]
fn edge_padding_reaches_the_next_multiple_of_32() {
    for (height, width, padded) in [
        (1, 1, (32, 32)),
        (31, 33, (32, 64)),
        (32, 32, (32, 32)),
        (90, 120, (96, 128)),
        (40, 128, (64, 128)),
    ] {
        let x = ramp([2, height, width, 3]);
        let out = edge_pad(&x, 32).unwrap();
        assert_eq!(
            mlxcel_core::array_shape(&out),
            [2, padded.0, padded.1, 3],
            "{height}x{width}"
        );
    }
}

#[test]
fn edge_padding_repeats_the_last_row_column_and_corner() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // One frame, 2x3, one channel per position is enough to read the layout.
    let x = ramp([1, 2, 3, 3]);
    let source = array_to_vec_f32(&x);
    let out = array_to_vec_f32(&edge_pad(&x, 4).unwrap());
    let value =
        |data: &[f32], width: usize, y: usize, x: usize, c: usize| data[(y * width + x) * 3 + c];
    for y in 0..4 {
        for column in 0..4 {
            for c in 0..3 {
                let (sy, sx) = (y.min(1), column.min(2));
                assert_eq!(value(&out, 4, y, column, c), value(&source, 3, sy, sx, c));
            }
        }
    }
    // Already aligned input is returned unchanged.
    let aligned = ramp([1, 4, 4, 3]);
    assert_eq!(
        array_to_vec_f32(&edge_pad(&aligned, 4).unwrap()),
        array_to_vec_f32(&aligned)
    );
    assert!(edge_pad(&mlxcel_core::from_slice_f32(&[0.0; 3], &[1, 3]), 32).is_err());
}
