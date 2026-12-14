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

//! A repetition penalty scaled by how often a token occurs in a window.
//!
//! Each distinct token of the last `window` generated tokens has its logit
//! moved away from being chosen by `penalty ** count`: a negative logit is
//! multiplied, any other divided. This is not [`crate::sampling`]'s repetition
//! penalty, which counts a repeated token once, nor the frequency penalty,
//! which subtracts.
//!
//! Derived from `penalize_rows` in ACE-Music's
//! `acemusic/backend/mlx/sampled_round.py` (Apache License 2.0). See `NOTICE`.
//!
//! Used by: ACE-Music song stages

use std::collections::BTreeMap;

use crate::{MlxArray, UniquePtr, dtype, ffi};

/// Penalize `logits` of shape `[rows, vocab]`, row `i` by the last `window`
/// tokens of `histories[i]`. Tokens outside the vocabulary are ignored.
///
/// The result is float32, because a bf16 logit near 12 moves in steps of 1/16,
/// coarser than a mild penalty. With nothing to penalize the logits come back
/// as they are, in their own dtype.
///
/// # Panics
///
/// When `histories` does not hold one history per row.
#[must_use]
pub fn apply_count_scaled_penalty(
    logits: &MlxArray,
    histories: &[&[i32]],
    penalty: f32,
    window: usize,
) -> UniquePtr<MlxArray> {
    let shape = ffi::array_shape(logits);
    assert_eq!(shape.len(), 2, "logits must be [rows, vocab]");
    let (rows, vocab) = (shape[0], shape[1]);
    assert_eq!(rows as usize, histories.len(), "one history per row");

    let counts: Vec<BTreeMap<i32, u32>> = histories
        .iter()
        .map(|history| {
            let mut counts = BTreeMap::new();
            for &token in &history[history.len().saturating_sub(window)..] {
                if (0..vocab).contains(&token) {
                    *counts.entry(token).or_insert(0) += 1;
                }
            }
            counts
        })
        .collect();
    let width = counts.iter().map(BTreeMap::len).max().unwrap_or(0);
    if width == 0 || penalty == 1.0 {
        return ffi::copy(logits);
    }

    // Rows with fewer distinct tokens are padded with their first entry, which
    // writes the same value again, or with a count of 0, which changes nothing.
    let mut index = Vec::with_capacity(counts.len() * width);
    let mut occurrences = Vec::with_capacity(counts.len() * width);
    for row in &counts {
        let pad = row.first_key_value().map_or((0, 0), |(&t, &n)| (t, n));
        let entries = row.iter().map(|(&t, &n)| (t, n));
        for (token, count) in entries.chain(std::iter::repeat(pad)).take(width) {
            index.push(token);
            occurrences.push(count as f32);
        }
    }
    let shape = [rows, width as i32];
    scale_by_count(
        logits,
        &ffi::from_slice_i32(&index, &shape),
        &ffi::from_slice_f32(&occurrences, &shape),
        penalty,
    )
}

/// [`apply_count_scaled_penalty`] for one row whose window is on the device:
/// drafted tokens can be penalized before they are read back.
///
/// `logits` is `[1, vocab]` and `window` the int32 `[1, length]` tokens to
/// count, every one of them inside the vocabulary; no window at all is `None`.
/// The result is the host version's, bit for bit.
///
/// # Panics
///
/// When `logits` is not one row or `window` is not `[1, length]`.
#[must_use]
pub fn apply_count_scaled_penalty_to_window(
    logits: &MlxArray,
    window: Option<&MlxArray>,
    penalty: f32,
) -> UniquePtr<MlxArray> {
    let shape = ffi::array_shape(logits);
    assert!(
        matches!(shape.as_slice(), [1, _]),
        "logits must be [1, vocab]"
    );
    let Some(window) = window.filter(|_| penalty != 1.0) else {
        return ffi::copy(logits);
    };
    let shape = ffi::array_shape(window);
    let [1, length] = *shape.as_slice() else {
        panic!("the window must be [1, length], got {shape:?}");
    };
    if length == 0 {
        return ffi::copy(logits);
    }
    // A token that occurs twice is listed twice, each time with its full
    // count, and so writes the same value twice.
    let same = ffi::equal(window, &ffi::reshape(window, &[length, 1]));
    let occurrences = ffi::sum_axis(&ffi::astype(&same, dtype::FLOAT32), 0, true);
    scale_by_count(logits, window, &occurrences, penalty)
}

/// Move the logits at `index` away from being chosen by
/// `penalty ** occurrences`, both `[rows, entries]`.
fn scale_by_count(
    logits: &MlxArray,
    index: &MlxArray,
    occurrences: &MlxArray,
    penalty: f32,
) -> UniquePtr<MlxArray> {
    let multiplier = ffi::power(&ffi::full_f32(&[1], penalty, dtype::FLOAT32), occurrences);

    let logits = ffi::astype(logits, dtype::FLOAT32);
    let values = ffi::take_along_axis(&logits, index, -1);
    let scaled = ffi::where_cond(
        &ffi::less(&values, &ffi::full_f32(&[1], 0.0, dtype::FLOAT32)),
        &ffi::multiply(&values, &multiplier),
        &ffi::divide(&values, &multiplier),
    );
    ffi::put_along_axis(&logits, index, &scaled, -1)
}

#[cfg(test)]
#[path = "sampling_window_penalty_tests.rs"]
mod tests;
