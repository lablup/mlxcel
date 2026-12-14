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

//! The truncation against ACE-Music's `truncate`, recorded by
//! `tests/fixtures/generate_ace_music_stages_fixture.py`.

use super::truncate_top_k_top_p;
use crate::test_support::sampling_fixture::{assert_near, fixture, matrix, read};
use crate::{ffi, from_slice_f32};

#[test]
fn matches_the_reference_with_ties_at_both_cuts() {
    let cases = fixture("truncations");
    assert!(cases.len() >= 24);
    for case in &cases {
        let (values, shape) = matrix(&case["probs"]);
        let top_k = case["top_k"].as_u64().expect("top_k") as usize;
        let top_p = case["top_p"].as_f64().expect("top_p") as f32;
        let out = truncate_top_k_top_p(&from_slice_f32(&values, &shape), top_k, top_p);
        let (expected, _) = matrix(&case["out"]);
        // Every sum of these rows is exact, so only the division can round.
        assert_near(&read(&out), &expected, f32::EPSILON);
    }
}

/// Long rows that hold every value about 20 times, so both cuts fall in a tie.
#[test]
fn keeps_the_reference_tokens_of_a_long_row() {
    const VOCAB: usize = 20_000;
    let logits: Vec<f32> = (0..2 * VOCAB)
        .map(|at| (at / VOCAB, at % VOCAB))
        .map(|(row, id)| ((id * (7919 + 2 * row) + 13 * row) % 1009) as f32 / 64.0)
        .collect();
    let probs = ffi::softmax(&from_slice_f32(&logits, &[2, VOCAB as i32]), -1);
    for case in &fixture("long_truncations") {
        let top_k = case["top_k"].as_u64().expect("top_k") as usize;
        let top_p = case["top_p"].as_f64().expect("top_p") as f32;
        let out = read(&truncate_top_k_top_p(&probs, top_k, top_p));
        let rows = case["rows"].as_array().expect("rows");
        for (row, expected) in out.chunks_exact(VOCAB).zip(rows) {
            let kept: Vec<usize> = (0..row.len()).filter(|&id| row[id] > 0.0).collect();
            assert_eq!(
                kept.len() as u64,
                expected["count"].as_u64().expect("count")
            );
            let ids: Vec<usize> = serde_json::from_value(expected["ids"].clone()).expect("ids");
            assert_eq!(kept[..ids.len()], ids[..]);
            let probs: Vec<f32> = serde_json::from_value(expected["probs"].clone()).expect("probs");
            let ours: Vec<f32> = ids.iter().map(|&id| row[id]).collect();
            assert_near(&ours, &probs, 1e-5);
        }
    }
}

#[test]
fn both_cuts_off_return_the_row() {
    let probs = from_slice_f32(&[0.5, 0.25, 0.25], &[1, 3]);
    for (top_k, top_p) in [(0, 1.0), (3, 1.0), (usize::MAX, 2.0)] {
        assert_eq!(
            read(&truncate_top_k_top_p(&probs, top_k, top_p)),
            [0.5, 0.25, 0.25]
        );
    }
}
