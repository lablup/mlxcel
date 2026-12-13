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

//! Exact top-k, then top-p on what top-k left, over probability rows.
//!
//! Top-k keeps exactly `k` tokens and top-p is measured on the renormalized
//! remainder. Where several tokens share the last value taken, the lowest ids
//! fill the remaining places. The filters in [`crate::sampling`] keep every
//! token tied at the top-k cut and measure top-p on the untruncated row, so
//! they accept a different set whenever values tie, which bf16 logits do often.
//!
//! Derived from `truncate` in ACE-Music's
//! `acemusic/backend/mlx/sampled_round.py` (Apache License 2.0). See `NOTICE`.
//!
//! Used by: ACE-Music song stages

use crate::{MlxArray, UniquePtr, dtype, ffi};

/// Truncate float32 probabilities `[..., vocab]` and renormalize every row.
///
/// `top_k` of 0 or at least the row size, and `top_p` of at least 1, turn that
/// cut off. A token is inside the nucleus while the mass before it is below
/// `top_p` of the top-k mass, so `top_p` must be positive to keep any.
#[must_use]
pub fn truncate_top_k_top_p(probs: &MlxArray, top_k: usize, top_p: f32) -> UniquePtr<MlxArray> {
    let vocab = ffi::array_shape(probs).last().copied().unwrap_or(0);
    let top_k = i32::try_from(top_k).unwrap_or(i32::MAX);
    let limited = 0 < top_k && top_k < vocab;
    if vocab == 0 || (top_p >= 1.0 && !limited) {
        return ffi::copy(probs);
    }
    let scalar = |value: f32| ffi::full_f32(&[1], value, dtype::FLOAT32);
    let count = |mask: &MlxArray| ffi::sum_axis(&ffi::astype(mask, dtype::FLOAT32), -1, true);

    // The cut is decided on the k largest values alone: how many are taken, the
    // last value taken, and how many of its copies fit.
    let ordered = if limited {
        let top = ffi::topk(probs, top_k, -1);
        ffi::negative(&ffi::sort(&ffi::negative(&top), -1))
    } else {
        ffi::negative(&ffi::sort(&ffi::negative(probs), -1))
    };
    let before = ffi::subtract(&ffi::cumsum(&ordered, -1, false, true), &ordered);
    let nucleus = if top_p < 1.0 {
        ffi::multiply(&ffi::sum_axis(&ordered, -1, true), &scalar(top_p))
    } else {
        scalar(f32::INFINITY)
    };
    let inside = ffi::less(&before, &nucleus);
    let cutoff = ffi::min_axis(
        &ffi::where_cond(&inside, &ordered, &scalar(f32::INFINITY)),
        -1,
        true,
    );
    let budget = ffi::subtract(&count(&inside), &count(&ffi::greater(&ordered, &cutoff)));
    let mass = ffi::sum_axis(&ffi::where_cond(&inside, &ordered, &scalar(0.0)), -1, true);

    // Over the whole row: two comparisons and a running count of the tied
    // tokens, exact in float32 far beyond any vocabulary size.
    let tied = ffi::equal(probs, &cutoff);
    let rank = ffi::cumsum(&ffi::astype(&tied, dtype::FLOAT32), -1, false, true);
    let keep = ffi::logical_or(
        &ffi::greater(probs, &cutoff),
        &ffi::logical_and(&tied, &ffi::less_equal(&rank, &budget)),
    );
    ffi::divide(
        &ffi::where_cond(&keep, probs, &scalar(0.0)),
        &ffi::maximum(&mass, &scalar(1e-12)),
    )
}

#[cfg(test)]
#[path = "sampling_exact_truncation_tests.rs"]
mod tests;
