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

use super::accumulate_groups;
use mlxcel_core::utils::array_to_vec_f32;
use mlxcel_core::{MlxArray, UniquePtr};

fn sequence(values: &[f32], shape: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_f32(values, shape)
}

fn flat(a: &MlxArray) -> Vec<f32> {
    array_to_vec_f32(&mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32))
}

/// `[1, 10, 2]` deterministic rows; `gate` is a different function of the
/// position so the softmax weights are not all equal.
fn full_sequence() -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let mut kv = Vec::new();
    let mut gate = Vec::new();
    for t in 0..10 {
        let base = t as f32;
        kv.extend_from_slice(&[base, base + 0.5]);
        gate.extend_from_slice(&[base * 0.25, -base * 0.1]);
    }
    (sequence(&kv, &[1, 10, 2]), sequence(&gate, &[1, 10, 2]))
}

fn slice(seq: &MlxArray, start: i32, end: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::utils::slice_axis(seq, 1, start, end)
}

#[test]
fn chunked_prefill_matches_one_shot_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let ratio = 2;
    let (kv, gate) = full_sequence();

    let (one_shot, pending_kv, pending_gate, first) =
        accumulate_groups(None, None, &kv, &gate, ratio);
    let one_shot = one_shot.expect("10 tokens form groups");
    assert_eq!(first, 0);
    assert_eq!(mlxcel_core::array_shape(&pending_kv.unwrap())[1], 0);
    assert_eq!(mlxcel_core::array_shape(&pending_gate.unwrap())[1], 0);

    // Split 10 tokens into 3 + 7 and carry the open rows across the boundary.
    let chunk_a = slice(&kv, 0, 3);
    let chunk_b = slice(&kv, 3, 10);
    let gate_a = slice(&gate, 0, 3);
    let gate_b = slice(&gate, 3, 10);

    let (latent_a, pending_kv, pending_gate, first_a) =
        accumulate_groups(None, None, &chunk_a, &gate_a, ratio);
    let latent_a = latent_a.expect("3 tokens form one full group");
    assert_eq!(first_a, 0);
    assert_eq!(mlxcel_core::array_shape(pending_kv.as_ref().unwrap())[1], 1);
    assert_eq!(
        mlxcel_core::array_shape(pending_gate.as_ref().unwrap())[1],
        1
    );

    let (latent_b, pending_kv, pending_gate, first_b) = accumulate_groups(
        pending_kv.as_deref(),
        pending_gate.as_deref(),
        &chunk_b,
        &gate_b,
        ratio,
    );
    let latent_b = latent_b.expect("7 more tokens plus 1 pending form 4 groups");
    // Pending before this call is 1 row, so the first new group starts at
    // (3 - 1) / 2 = 1.
    assert_eq!(first_b, 1);
    assert_eq!(mlxcel_core::array_shape(&pending_kv.unwrap())[1], 0);
    assert_eq!(mlxcel_core::array_shape(&pending_gate.unwrap())[1], 0);

    let chunked = mlxcel_core::concatenate(&latent_a, &latent_b, 1);
    let expected = flat(&one_shot);
    let got = flat(&chunked);
    assert_eq!(got.len(), expected.len());
    for (index, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "chunked output differs at {index}: {a} vs {b}"
        );
    }
}

#[test]
fn a_prompt_shorter_than_one_group_emits_nothing() {
    let kv = sequence(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2]);
    let gate = sequence(&[0.0, 0.0, 0.0, 0.0], &[1, 2, 2]);
    let (latent, pending_kv, pending_gate, first) = accumulate_groups(None, None, &kv, &gate, 4);
    assert!(latent.is_none());
    assert_eq!(first, 0);
    assert_eq!(mlxcel_core::array_shape(&pending_kv.unwrap())[1], 2);
    assert_eq!(mlxcel_core::array_shape(&pending_gate.unwrap())[1], 2);
}

#[test]
fn pooling_weights_each_row_by_its_group_softmax() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // One group of 2, both rows: gate [0, 0] -> weights [0.5, 0.5], so the
    // latent is the mean of the two rows.
    let kv = sequence(&[1.0, 3.0, 5.0, 7.0], &[1, 2, 2]);
    let gate = sequence(&[0.0, 0.0, 0.0, 0.0], &[1, 2, 2]);
    let (latent, _, _, _) = accumulate_groups(None, None, &kv, &gate, 2);
    let got = flat(&latent.unwrap());
    assert!((got[0] - 3.0).abs() < 1e-6, "got {got:?}");
    assert!((got[1] - 5.0).abs() < 1e-6, "got {got:?}");
}

#[test]
fn pooling_separates_non_overlapping_groups() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Ratio 2 over 4 rows: group 0 is rows 0-1, group 1 rows 2-3.
    let kv = sequence(&[1.0, 1.0, 3.0, 3.0, 10.0, 10.0, 20.0, 20.0], &[1, 4, 2]);
    let gate = sequence(&[0.0; 8], &[1, 4, 2]);
    let (latent, _, _, _) = accumulate_groups(None, None, &kv, &gate, 2);
    let got = flat(&latent.unwrap());
    assert_eq!(got, vec![2.0, 2.0, 15.0, 15.0]);
}
