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

//! Batched (B > 1) drafting for the Muse Glimmer assistant (issue #4132).
//!
//! One draft forward serves every row of a batched DFlash window: the block
//! is `[owners, block_size]` (row `r` is `[bonus_r, mask, ...]`) and the
//! context is the `[owners, rows, dim]` slab of the target's tapped hidden
//! rows each owner has not consumed yet. The batched round loop commits one
//! accept count per round for every row (the uniform clamp, issue #2353), so
//! every owner hands over the same number of new context rows and the
//! per-layer context windows stay rectangular `[B, H, S, D]` arrays whose
//! absolute positions advance together.
//!
//! A non-finite draft score is reported as [`DrafterError::NonFiniteDraft`]
//! naming the rows. Drafts only propose and the target's verify decides the
//! output, so the batched round loop stops drafting for the rest of that
//! window and keeps verifying, rather than failing every request in it
//! (issue #4172).

use crate::drafter::DrafterError;
use crate::ffi::{self, MlxArray};
use cxx::UniquePtr;

/// `[batch, block_size]` draft input: row `r` is `last_bonus[r]` followed by
/// `block_size - 1` mask placeholders.
///
/// Used by: `MuseAssistantDrafter::draft_block_batched`.
pub(crate) fn block_input_batched(
    last_bonus: &[i32],
    mask_token_id: i32,
    block_size: usize,
) -> UniquePtr<MlxArray> {
    let mut block: Vec<i32> = Vec::with_capacity(last_bonus.len() * block_size);
    for &bonus in last_bonus {
        block.push(bonus);
        block.extend(std::iter::repeat_n(mask_token_id, block_size - 1));
    }
    ffi::from_slice_i32(&block, &[last_bonus.len() as i32, block_size as i32])
}

/// Lazy `[B]` int32 flags, 1 where every score of that row of the
/// `[B, L, vocab]` draft logits is finite. Built without evaluating, so the
/// flags materialize in the same evaluation as the sampled draft tokens
/// (issue #4172: one GPU sync per draft round, not two).
///
/// Used by: `MuseAssistantDrafter::draft_block_batched`.
pub(crate) fn finite_row_flags(logits: &MlxArray) -> UniquePtr<MlxArray> {
    let finite = ffi::isfinite(logits);
    let per_row = ffi::all_axis(&ffi::all_axis(&finite, -1, false), -1, false);
    ffi::astype(&per_row, crate::dtype::INT32)
}

/// The rows whose [`finite_row_flags`] entry is 0. `flags` must already be
/// evaluated (see [`materialize`]); reading it back does not sync again.
///
/// Used by: `MuseAssistantDrafter::draft_block_batched`.
pub(crate) fn nonfinite_rows(flags: &MlxArray) -> Vec<usize> {
    let rows = ffi::array_shape(flags).first().copied().unwrap_or(0).max(0) as usize;
    crate::drafter::dflash::materialize_argmax_i32_vec(flags, rows)
        .into_iter()
        .enumerate()
        .filter_map(|(row, ok)| (ok == 0).then_some(row))
        .collect()
}

/// Evaluate `arrays` together, the one GPU sync of a batched draft round.
///
/// Used by: `MuseAssistantDrafter::draft_block_batched`.
pub(crate) fn materialize(arrays: &[&MlxArray]) {
    #[cfg(test)]
    MATERIALIZATIONS.with(|count| count.set(count.get() + 1));
    let pointers: Vec<*const MlxArray> = arrays.iter().map(|a| *a as *const MlxArray).collect();
    // SAFETY: every pointer comes from a live `&MlxArray` borrowed for the
    // duration of the call; the bridge evaluates them and keeps none.
    unsafe { ffi::eval_all(&pointers) };
}

#[cfg(test)]
thread_local! {
    /// [`materialize`] calls on this thread: the test hook behind the
    /// one-evaluation-per-round assertion.
    pub(crate) static MATERIALIZATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The error a non-finite draft score is reported with.
///
/// Used by: `MuseAssistantDrafter::draft_block_batched`.
pub(crate) fn nonfinite_error(rows: &[usize]) -> DrafterError {
    DrafterError::NonFiniteDraft {
        rows: rows.to_vec(),
    }
}
