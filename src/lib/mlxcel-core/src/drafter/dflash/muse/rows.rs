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

//! Drafting for a window of rows with separate contexts (issues #4132 and
//! #4260).
//!
//! One draft forward serves every live row of a DFlash window: the block is
//! `[rows, block_size]` (row `r` is `[bonus_r, mask, ...]`), and each row
//! brings the target's tapped hidden rows it committed since its last draft,
//! a different number per row. Every row owns its per-layer context windows,
//! so its absolute positions and its sliding mask are the ones its own B = 1
//! run has. The weight products take the rows of all of them at once: the
//! context rows are packed end to end into one `[1, sum(S_r), dim]` slab, and
//! only the attention runs per row
//! ([`super::attention::MuseAssistantAttention::forward_rows`]).
//!
//! The result stays lazy, finiteness flags included, so a draft round costs
//! no GPU sync of its own (issue #4172); the round loop reads it with the
//! verify it feeds. Drafts only propose, so a non-finite score ends drafting
//! for the window rather than failing its requests.

use crate::ffi::{self, MlxArray};
use cxx::UniquePtr;

/// `[rows, block_size]` draft input: row `r` is `last_bonus[r]` followed by
/// `block_size - 1` mask placeholders.
///
/// Used by: `MuseAssistantDrafter::draft_rows`.
pub(crate) fn block_input_rows(
    last_bonus: impl ExactSizeIterator<Item = i32>,
    mask_token_id: i32,
    block_size: usize,
) -> UniquePtr<MlxArray> {
    let rows = last_bonus.len();
    let mut block: Vec<i32> = Vec::with_capacity(rows * block_size);
    for bonus in last_bonus {
        block.push(bonus);
        block.extend(std::iter::repeat_n(mask_token_id, block_size - 1));
    }
    ffi::from_slice_i32(&block, &[rows as i32, block_size as i32])
}

/// Lazy `[rows]` int32 flags, 1 where every score of that row of the
/// `[rows, L, vocab]` draft logits is finite.
///
/// Used by: `MuseAssistantDrafter::draft_rows`.
pub(crate) fn finite_row_flags(logits: &MlxArray) -> UniquePtr<MlxArray> {
    let finite = ffi::isfinite(logits);
    let per_row = ffi::all_axis(&ffi::all_axis(&finite, -1, false), -1, false);
    ffi::astype(&per_row, crate::dtype::INT32)
}
