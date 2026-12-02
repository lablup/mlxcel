// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

use mlxcel_core::utils::array_to_vec_f32;

use super::*;

fn arange(shape: &[i32]) -> Array {
    let count = shape.iter().product::<i32>() as usize;
    let data: Vec<f32> = (0..count).map(|value| value as f32).collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

/// Value at a row-major index of `shape`.
fn at(values: &[f32], shape: [usize; 4], index: [usize; 4]) -> f32 {
    let flat = ((index[0] * shape[1] + index[1]) * shape[2] + index[2]) * shape[3] + index[3];
    values[flat]
}

#[test]
fn conv2d_relayout_transposes_pytorch_kernels_once() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Conv2d(3 -> 2, 4x4): PyTorch (O, I, kh, kw) = (2, 3, 4, 4).
    let torch = arange(&[2, 3, 4, 4]);
    let torch_values = array_to_vec_f32(&torch);
    let mlx = relayout_kernel(&torch, ConvKind::Conv, 2, 4, 3, "k").unwrap();
    assert_eq!(mlxcel_core::array_shape(&mlx), [2, 4, 4, 3]);
    let mlx_values = array_to_vec_f32(&mlx);
    for o in 0..2 {
        for y in 0..4 {
            for x in 0..4 {
                for i in 0..3 {
                    assert_eq!(
                        at(&mlx_values, [2, 4, 4, 3], [o, y, x, i]),
                        at(&torch_values, [2, 3, 4, 4], [o, i, y, x])
                    );
                }
            }
        }
    }
    // Idempotent: an MLX-layout kernel is kept as is.
    let again = relayout_kernel(&mlx, ConvKind::Conv, 2, 4, 3, "k").unwrap();
    assert_eq!(array_to_vec_f32(&again), mlx_values);
}

#[test]
fn conv_transpose_relayout_uses_input_output_axes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // ConvTranspose2d(2 -> 2, 3x3) is stored (I, O, kh, kw) by PyTorch, and
    // its MLX weight is (O, kh, kw, I): axes (1, 2, 3, 0), not (0, 2, 3, 1).
    let torch = arange(&[2, 2, 3, 3]);
    let torch_values = array_to_vec_f32(&torch);
    let mlx = relayout_kernel(&torch, ConvKind::Transposed, 2, 3, 2, "t").unwrap();
    assert_eq!(mlxcel_core::array_shape(&mlx), [2, 3, 3, 2]);
    let mlx_values = array_to_vec_f32(&mlx);
    for o in 0..2 {
        for y in 0..3 {
            for x in 0..3 {
                for i in 0..2 {
                    assert_eq!(
                        at(&mlx_values, [2, 3, 3, 2], [o, y, x, i]),
                        at(&torch_values, [2, 2, 3, 3], [i, o, y, x])
                    );
                }
            }
        }
    }
    let again = relayout_kernel(&mlx, ConvKind::Transposed, 2, 3, 2, "t").unwrap();
    assert_eq!(array_to_vec_f32(&again), mlx_values);
}

#[test]
fn relayout_keeps_kernels_whose_layouts_coincide() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // When both layouts have the same shape upstream keeps the stored kernel,
    // because its rule compares shapes; so does this one.
    let square = arange(&[2, 2, 2, 2]);
    let kept = relayout_kernel(&square, ConvKind::Transposed, 2, 2, 2, "s").unwrap();
    assert_eq!(array_to_vec_f32(&kept), array_to_vec_f32(&square));
}

#[test]
fn relayout_rejects_other_shapes_naming_the_key() {
    let wrong = arange(&[2, 3, 4, 5]);
    let message = relayout_kernel(&wrong, ConvKind::Conv, 2, 4, 3, "decoder.convs.0.weight")
        .err()
        .unwrap()
        .to_string();
    assert!(message.contains("decoder.convs.0.weight"), "{message}");
    assert!(
        message.contains("[2, 4, 4, 3]") && message.contains("[2, 3, 4, 4]"),
        "{message}"
    );
}

#[test]
fn checkpoints_must_hold_one_floating_dtype() {
    let mut weights = WeightMap::new();
    weights.insert("a".into(), arange(&[2]));
    weights.insert("b".into(), arange(&[3]));
    validate_uniform_floating_dtype(&weights).unwrap();
    weights.insert(
        "c".into(),
        mlxcel_core::astype(&arange(&[2]), mlxcel_core::dtype::FLOAT16),
    );
    let message = validate_uniform_floating_dtype(&weights)
        .unwrap_err()
        .to_string();
    assert!(message.contains("weight c"), "{message}");
    weights.remove("c");
    weights.insert(
        "d".into(),
        mlxcel_core::astype(&arange(&[2]), mlxcel_core::dtype::INT32),
    );
    assert!(validate_uniform_floating_dtype(&weights).is_err());
    assert!(validate_uniform_floating_dtype(&WeightMap::new()).is_err());
}

#[test]
fn layers_check_exact_shapes_and_bias_presence() {
    let mut weights = WeightMap::new();
    weights.insert("l.weight".into(), arange(&[4, 3]));
    weights.insert("l.bias".into(), arange(&[4]));
    linear(&weights, "l", 3, 4, true).unwrap();
    assert!(linear(&weights, "l", 4, 3, true).is_err());
    // A bias the module does not declare is a layout error, not ignored.
    assert!(linear(&weights, "l", 3, 4, false).is_err());
    weights.remove("l.bias");
    assert!(linear(&weights, "l", 3, 4, true).is_err());
    let message = exact(&weights, "missing", &[1]).err().unwrap().to_string();
    assert!(message.contains("missing"), "{message}");
    assert!(exact(&weights, "l.weight", &[0, 3]).is_err());
}
