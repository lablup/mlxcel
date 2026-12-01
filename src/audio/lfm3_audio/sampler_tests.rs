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

fn logits_row(values: &[f32]) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    mlxcel_core::from_slice_f32(values, &[1, values.len() as i32])
}

fn greedy(
    logits: &mlxcel_core::MlxArray,
    penalty: Option<f32>,
    history: Option<&mlxcel_core::MlxArray>,
    suppress: &[i32],
) -> i32 {
    read_i32(&sample(
        logits,
        Some(0.0),
        None,
        None,
        None,
        penalty,
        history,
        suppress,
    ))
    .first()
    .copied()
    .unwrap_or(-1)
}

#[test]
fn greedy_takes_the_argmax() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let logits = logits_row(&[0.0, 10.0, 9.0]);
    assert_eq!(greedy(&logits, None, None, &[]), 1);
}

#[test]
fn repetition_penalty_applies_when_greedy() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let logits = logits_row(&[0.0, 10.0, 9.0]);
    // The history token is scaled down (positive score -> divide), so the
    // unpenalized runner-up wins.
    let history = mlxcel_core::from_slice_i32(&[1], &[1]);
    assert_eq!(greedy(&logits, Some(2.0), Some(&history), &[]), 2);
}

#[test]
fn suppression_masks_the_winner() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let logits = logits_row(&[0.0, 10.0, 9.0]);
    assert_eq!(greedy(&logits, None, None, &[1]), 2);
}

#[test]
fn maskgit_reveals_the_scheduled_slots_per_pass() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let schedule = [4usize, 4, 4];
    let order: [usize; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let audio = AudioSampling {
        temperature: 0.0,
        top_k: 0,
        repetition_penalty: 1.0,
        repetition_window: 64,
    };
    let mut entered = Vec::new();
    let codes = sample_frame_with(12, &schedule, &audio, &order, None, |_codes, revealed| {
        entered.push(*revealed);
        mlxcel_core::zeros(&[1, 12, 4], mlxcel_core::dtype::FLOAT32)
    });
    assert_eq!(entered.len(), 3, "one depth call per MaskGIT pass");

    let mut expected = [false; 12];
    for (pass, revealed) in entered.iter().enumerate() {
        assert_eq!(
            *revealed, expected,
            "pass {pass} saw the wrong revealed set"
        );
        for slot in pass * 4..(pass + 1) * 4 {
            expected[order[slot]] = true;
        }
    }
    assert_eq!(codes, [0i32; 12], "greedy uniform logits pick code 0");
}

#[test]
fn frame_order_is_a_permutation_and_varies_by_frame() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let first = frame_order_for(7, 0);
    let second = frame_order_for(7, 1);
    let mut sorted = first.to_vec();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..12).collect::<Vec<_>>());
    assert_ne!(first, second, "the seed advances per frame");
}
