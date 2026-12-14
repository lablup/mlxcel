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

//! The penalty against ACE-Music's `penalize_rows`, recorded by
//! `tests/fixtures/generate_ace_music_stages_fixture.py`.

use serde_json::Value;

use super::{apply_count_scaled_penalty, apply_count_scaled_penalty_to_window};
use crate::test_support::sampling_fixture::{assert_near, fixture, matrix, read};
use crate::{array_dtype, astype, dtype, from_slice_f32, from_slice_i32};

fn histories(case: &Value) -> Vec<Vec<i32>> {
    serde_json::from_value(case["histories"].clone()).expect("histories")
}

#[test]
fn matches_the_reference_for_one_row_and_several() {
    let cases = fixture("penalties");
    assert!(cases.len() >= 9);
    for case in &cases {
        let (values, shape) = matrix(&case["logits"]);
        let mut logits = from_slice_f32(&values, &shape);
        if case["bf16"].as_bool().expect("bf16") {
            logits = astype(&logits, dtype::BFLOAT16);
        }
        let histories = histories(case);
        let rows: Vec<&[i32]> = histories.iter().map(Vec::as_slice).collect();
        let out = apply_count_scaled_penalty(
            &logits,
            &rows,
            case["penalty"].as_f64().expect("penalty") as f32,
            case["window"].as_u64().expect("window") as usize,
        );
        // Metal's `pow` is what the reference ran; other backends may round it
        // one step apart.
        assert_near(&read(&out), &matrix(&case["out"]).0, 4.0 * f32::EPSILON);
    }
}

/// The count matters, zero is divided, a negative logit moves down, and only
/// the window is looked at.
#[test]
fn scales_by_the_count_inside_the_window() {
    let logits = from_slice_f32(&[4.0, -4.0, 0.0, 8.0], &[1, 4]);
    let history = [3, 3, 0, 0, 1, 2, 0];
    let out = read(&apply_count_scaled_penalty(&logits, &[&history], 2.0, 5));
    assert_eq!(out, [0.5, -8.0, 0.0, 8.0]);
}

#[test]
fn nothing_to_penalize_keeps_the_logits_and_their_dtype() {
    let logits = astype(&from_slice_f32(&[4.0, -4.0], &[1, 2]), dtype::BFLOAT16);
    let history: &[i32] = &[0, 1];
    for (history, penalty, window) in [
        (history, 1.0, 5),
        (history, 2.0, 0),
        (&[], 2.0, 5),
        (&[-1, 2, i32::MAX, i32::MIN], 2.0, 5),
    ] {
        let out = apply_count_scaled_penalty(&logits, &[history], penalty, window);
        assert_eq!(array_dtype(&out), dtype::BFLOAT16);
        assert_eq!(read(&out), [4.0, -4.0]);
    }
}

/// Rows with fewer distinct tokens, and an empty one, are not touched beyond
/// their own window.
#[test]
fn rows_keep_their_own_windows() {
    let logits = from_slice_f32(&[4.0, 4.0, 4.0].repeat(3), &[3, 3]);
    let rows: [&[i32]; 3] = [&[0, 1, 2], &[1, 1], &[]];
    let out = read(&apply_count_scaled_penalty(&logits, &rows, 2.0, 8));
    assert_eq!(out, [2.0, 2.0, 2.0, 4.0, 1.0, 4.0, 4.0, 4.0, 4.0]);
}

/// A window on the device gives the same bits as one on the host, repeated
/// tokens included.
#[test]
fn a_device_window_equals_the_host_window() {
    let values: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin() * 12.0).collect();
    let windows: [&[i32]; 4] = [&[5], &[3, 3, 3], &[9, 1, 63, 1, 0, 9, 9], &[]];
    for kind in [dtype::BFLOAT16, dtype::FLOAT32] {
        let logits = astype(&from_slice_f32(&values, &[1, 64]), kind);
        for window in windows {
            for penalty in [1.0, 1.005, 1.2] {
                let host = apply_count_scaled_penalty(&logits, &[window], penalty, 50);
                let device =
                    (!window.is_empty()).then(|| from_slice_i32(window, &[1, window.len() as i32]));
                let device =
                    apply_count_scaled_penalty_to_window(&logits, device.as_deref(), penalty);
                assert_eq!(array_dtype(&device), array_dtype(&host));
                assert_eq!(read(&device), read(&host), "{window:?} {penalty}");
            }
        }
    }
}
