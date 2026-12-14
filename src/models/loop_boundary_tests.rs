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

use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::{LoopBoundary, LoopBoundaryParams};
use crate::models::embedding_test_support::mlx_test_guard;

const WIDTH: usize = 2;

fn array(values: &[f32], shape: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_f32(values, shape)
}

fn values(tensor: &MlxArray) -> Vec<f32> {
    let tensor = mlxcel_core::astype(tensor, dtype::FLOAT32);
    mlxcel_core::array_to_raw_bytes(&tensor)
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("4 bytes")))
        .collect()
}

/// Identity-swap projection, so `write = [2 * h1, 3 * h0]`; four positions.
fn params(ortho_eps: Option<f32>) -> LoopBoundaryParams {
    LoopBoundaryParams {
        projection: array(&[0.0, 1.0, 1.0, 0.0], &[2, 2]),
        scale: array(&[2.0, 3.0], &[2]),
        decay: array(&[0.5, 0.25], &[2]),
        initial: array(&[8.0, 8.0, 16.0, 16.0, 24.0, 24.0, 32.0, 32.0], &[4, 2]),
        ortho_eps,
        entry_visits: vec![1, 3],
    }
}

#[test]
fn the_first_entry_reads_the_table_and_later_entries_decay_the_state() {
    let _guard = mlx_test_guard();
    let boundary = LoopBoundary::new(params(None), WIDTH).expect("boundary");
    let mut pass = boundary.begin(vec![1], 2);
    let hidden = array(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2]);
    assert!(pass.apply(0, &hidden).is_none());
    let first = pass.apply(1, &hidden).expect("first entry");
    // positions 1 and 2: [16, 16] and [24, 24], decayed, plus the write.
    assert_eq!(
        values(&first),
        [8.0 + 4.0, 4.0 + 3.0, 12.0 + 8.0, 6.0 + 9.0]
    );
    assert!(pass.apply(2, &first).is_none());
    let later = array(&[10.0, 20.0, 30.0, 40.0], &[1, 2, 2]);
    let second = pass.apply(3, &later).expect("second entry");
    // The write is the one the first entry computed.
    assert_eq!(
        values(&second),
        [5.0 + 4.0, 5.0 + 3.0, 15.0 + 8.0, 10.0 + 9.0]
    );
}

#[test]
fn every_row_starts_at_its_own_position() {
    let _guard = mlx_test_guard();
    let boundary = LoopBoundary::new(params(None), WIDTH).expect("boundary");
    let zeros = array(&[0.0; 4], &[2, 1, 2]);
    let batched = boundary
        .begin(vec![3, 0], 1)
        .apply(1, &zeros)
        .expect("entry");
    assert_eq!(values(&batched), [16.0, 8.0, 4.0, 2.0]);
    assert_eq!(mlxcel_core::array_shape(&batched), [2, 1, 2]);
}

fn bf16_boundary(eps: Option<f32>) -> LoopBoundary {
    let mut params = params(eps);
    for tensor in [
        &mut params.projection,
        &mut params.scale,
        &mut params.decay,
        &mut params.initial,
    ] {
        *tensor = mlxcel_core::astype(tensor, dtype::BFLOAT16);
    }
    LoopBoundary::new(params, WIDTH).expect("boundary")
}

#[test]
fn float32_hidden_keeps_its_low_bits_across_bf16_entries() {
    let _guard = mlx_test_guard();
    let boundary = bf16_boundary(None);
    let mut pass = boundary.begin(vec![0], 1);
    // These increments vanish if either product is rounded to bf16.
    let x = 1.0 + 1.0 / 512.0;
    let y = 2.0 + 1.0 / 256.0;
    let hidden = array(&[x, y], &[1, 1, 2]);
    let first = pass.apply(1, &hidden).expect("first entry");
    assert_eq!(mlxcel_core::array_dtype(&first), dtype::FLOAT32);
    assert_eq!(values(&first), [4.0 + 2.0 * y, 2.0 + 3.0 * x]);
    let next = pass.apply(3, &first).expect("next entry");
    assert_eq!(mlxcel_core::array_dtype(&next), dtype::FLOAT32);
    assert_eq!(values(&next), [2.0 + 3.0 * y, 0.5 + 3.75 * x]);
}

#[test]
fn orthogonalization_removes_the_write_direction_and_keeps_the_dtype() {
    let _guard = mlx_test_guard();
    let boundary = bf16_boundary(Some(1e-6));
    let hidden = mlxcel_core::astype(&array(&[1.0, 0.0], &[1, 1, 2]), dtype::BFLOAT16);
    let out = boundary.begin(vec![0], 1).apply(1, &hidden).expect("entry");
    // write = [0, 3]; retained [4, 2] loses its second component.
    assert_eq!(mlxcel_core::array_dtype(&out), dtype::BFLOAT16);
    assert_eq!(values(&out), [4.0, 3.0]);
}

#[test]
fn spans_past_the_table_are_refused() {
    let _guard = mlx_test_guard();
    let boundary = LoopBoundary::new(params(None), WIDTH).expect("boundary");
    assert_eq!(boundary.positions(), 4);
    assert!(boundary.check_span(0, 4).is_ok());
    let error = boundary.check_span(3, 2).expect_err("past the end");
    assert!(error.contains("limit of 4 tokens"), "{error}");
    assert!(boundary.check_span(i32::MAX, 1).is_err());
    assert!(boundary.check_span(-1, 1).is_err());
}

#[test]
fn wrong_shapes_are_named() {
    let _guard = mlx_test_guard();
    let cases: [(&str, fn(&mut LoopBoundaryParams)); 4] = [
        ("projection", |p| p.projection = array(&[0.0; 4], &[4, 1])),
        ("scale", |p| p.scale = array(&[0.0; 3], &[3])),
        ("decay", |p| p.decay = array(&[0.0; 2], &[1, 2])),
        ("initial state", |p| p.initial = array(&[0.0; 4], &[4])),
    ];
    for (name, change) in cases {
        let mut params = params(None);
        change(&mut params);
        let error = LoopBoundary::new(params, WIDTH).err().expect("refused");
        assert!(error.contains(name), "{error}");
    }
}
