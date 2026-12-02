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

//! The two prefix rules of the d1-omni trunk on a synthetic three-layer
//! LFM2 stack (conv, attention, conv), checkpoint-free.

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::Trunk;
use crate::decision::marker_head::MarkerBatch;
use crate::models::lfm2::Lfm2Model;
use crate::models::lfm2_embedding::lfm2_embedding_tests::{tiny_args, tiny_weights};

const PREFIX: usize = 5;

/// The tiny weights with the `model.` root removed, as the checkpoint's
/// `encoder.` tensors arrive once their own prefix is stripped.
fn encoder_weights() -> WeightMap {
    tiny_weights(&tiny_args())
        .into_iter()
        .map(|(key, value)| (key.trim_start_matches("model.").to_string(), value))
        .collect()
}

fn trunk() -> Trunk {
    Trunk::from_weights(tiny_args(), encoder_weights()).expect("tiny trunk builds")
}

fn media_with(seed: usize) -> UniquePtr<MlxArray> {
    let width = tiny_args().hidden_size;
    let values: Vec<f32> = (0..PREFIX * width)
        .map(|i| (((i + seed) * 37 % 101) as f32 / 101.0) - 0.5)
        .collect();
    mlxcel_core::from_slice_f32(&values, &[PREFIX as i32, width as i32])
}

fn media() -> UniquePtr<MlxArray> {
    media_with(0)
}

fn values(array: &MlxArray) -> Vec<f32> {
    mlxcel_core::eval(array);
    mlxcel_core::utils::array_to_vec_f32(array)
}

fn hidden(trunk: &Trunk, prefix: Option<&MlxArray>, ids: &[u32]) -> (Vec<f32>, i32) {
    let batch = MarkerBatch::pad(&[(ids.to_vec(), vec![1])], 0).expect("batch");
    let (hidden, p) = trunk.hidden(prefix, &batch).expect("forward");
    (values(&hidden), p)
}

fn max_gap(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// With a media prefix, perturbing a text token, the first one included
/// (the position the last media one would read through the conv's right
/// tap), leaves every prefix position's output unchanged, while the text
/// outputs do change.
#[test]
fn prefix_outputs_do_not_depend_on_the_text() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let trunk = trunk();
    let media = media();
    let width = tiny_args().hidden_size;
    let base = [3u32, 9, 4, 11, 6];
    let (reference, p) = hidden(&trunk, Some(&media), &base);
    assert_eq!(p as usize, PREFIX);
    for position in 0..base.len() {
        let mut changed = base;
        changed[position] = 20 + position as u32;
        let (other, _) = hidden(&trunk, Some(&media), &changed);
        let prefix_gap = max_gap(&reference[..PREFIX * width], &other[..PREFIX * width]);
        assert_eq!(
            prefix_gap, 0.0,
            "changing text token {position} moved the prefix outputs by {prefix_gap}"
        );
        let text_gap = max_gap(&reference[PREFIX * width..], &other[PREFIX * width..]);
        assert!(text_gap > 1e-4, "text token {position} had no effect");
    }
}

/// The text reads the prefix: a different prefix moves the text outputs.
#[test]
fn text_outputs_read_the_prefix() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let trunk = trunk();
    let media = media();
    let shifted = media_with(13);
    let ids = [3u32, 9, 4];
    let width = tiny_args().hidden_size;
    let (a, _) = hidden(&trunk, Some(&media), &ids);
    let (b, _) = hidden(&trunk, Some(&shifted), &ids);
    assert!(max_gap(&a[PREFIX * width..], &b[PREFIX * width..]) > 1e-4);
}

/// Without media the trunk is LFM2.5-Encoder's bidirectional stack: the
/// explicit tap sum agrees with the `conv1d` forward of
/// `forward_hidden_bidirectional` to f32 rounding, padded rows included.
#[test]
fn text_rows_match_the_bidirectional_lfm2_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let trunk = trunk();
    let rows = vec![(vec![3u32, 9, 4, 11, 6], vec![1]), (vec![5u32, 2], vec![0])];
    let batch = MarkerBatch::pad(&rows, 0).expect("batch");
    let (ours, p) = trunk.hidden(None, &batch).expect("forward");
    assert_eq!(p, 0);
    let mut weights = WeightMap::new();
    for (key, value) in tiny_weights(&tiny_args()) {
        weights.insert(key, value);
    }
    let reference = Lfm2Model::from_weights(tiny_args(), weights).expect("reference builds");
    let (ids, attention) = batch.arrays();
    let theirs = reference.forward_hidden_bidirectional(&ids, &attention);
    let (ours, theirs) = (values(&ours), values(&theirs));
    let width = tiny_args().hidden_size;
    // Compare the real positions only: row 0 all five, row 1 its two.
    let real = |row: usize, len: usize| row * 5 * width..(row * 5 + len) * width;
    for (row, len) in [(0, 5), (1, 2)] {
        let gap = max_gap(&ours[real(row, len)], &theirs[real(row, len)]);
        assert!(gap <= 1e-5, "row {row}: {gap}");
    }
}

/// Rows that continue a media prefix run once (`prefix_state`, then
/// `text_hidden_after`) get the text outputs of the full forward over prefix
/// plus text, padded rows included: the shared prefix is an optimization,
/// not a different model.
#[test]
fn shared_prefix_text_matches_the_full_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let trunk = trunk();
    let media = media();
    let rows = vec![
        (vec![3u32, 9, 4, 11, 6], vec![1]),
        (vec![5u32, 2], vec![0]),
        (vec![7u32, 8, 1], vec![2]),
    ];
    let batch = MarkerBatch::pad(&rows, 0).expect("batch");
    let full = values(
        &trunk
            .text_hidden(Some(&media), &batch)
            .expect("full forward"),
    );
    let state = trunk.prefix_state(&media).expect("prefix state");
    assert_eq!(state.length() as usize, PREFIX);
    let shared = values(
        &trunk
            .text_hidden_after(&state, &batch)
            .expect("shared forward"),
    );
    assert_eq!(full.len(), shared.len());
    // Measured 9.3e-10. Dropping the conv's prefix tap moves the tiny
    // model's text by only 1e-6 to 3e-6 (its attention layer reads the
    // prefix either way), so the bound sits well below that.
    let gap = max_gap(&full, &shared);
    assert!(gap <= 1e-7, "shared prefix vs full forward: {gap}");
    // The state is reusable: a second batch over it reads the same prefix.
    let again = values(
        &trunk
            .text_hidden_after(&state, &batch)
            .expect("second batch"),
    );
    assert_eq!(max_gap(&shared, &again), 0.0);
    // And it is the prefix's: another prefix moves the text outputs.
    let other = trunk.prefix_state(&media_with(13)).expect("prefix state");
    let moved = values(
        &trunk
            .text_hidden_after(&other, &batch)
            .expect("other prefix"),
    );
    assert!(max_gap(&shared, &moved) > 1e-4);
}
