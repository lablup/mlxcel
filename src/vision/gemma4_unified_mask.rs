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

//! Gemma 4 Unified multimodal token-type and blockwise bidirectional
//! attention helpers (host-side, pure logic).
//!
//! These derive the `mm_token_type_ids` signal and the per-position vision
//! block-id vector (issue §6) consumed by the runtime overlay in
//! [`crate::models::gemma4`]. Kept in a separate module from
//! [`crate::vision::gemma4_unified`] so the model file stays under the 500-line
//! cap and the pure derivation logic is independently unit-testable.

/// Per-token multimodal type ids (issue §6 table).
pub mod token_type {
    pub const TEXT: i32 = 0;
    pub const IMAGE: i32 = 1;
    pub const VIDEO: i32 = 2;
    pub const AUDIO: i32 = 3;
}

/// Multimodal token ids that drive `mm_token_type_ids` and the block overlay.
#[derive(Debug, Clone, Copy)]
pub struct UnifiedTokenIds {
    pub image: i32,
    pub video: i32,
    pub audio: i32,
}

/// Derive `mm_token_type_ids` (issue §6) from a host token-id slice: 0 text,
/// 1 image, 2 video, 3 audio.
pub fn derive_mm_token_type_ids(input_ids: &[i32], ids: UnifiedTokenIds) -> Vec<i32> {
    input_ids
        .iter()
        .map(|&t| {
            if t == ids.image {
                token_type::IMAGE
            } else if t == ids.video {
                token_type::VIDEO
            } else if t == ids.audio {
                token_type::AUDIO
            } else {
                token_type::TEXT
            }
        })
        .collect()
}

/// Compute the per-position vision block-id vector for the blockwise
/// bidirectional overlay, or `None` when the overlay must be disabled.
///
/// Enabled only when (issue §6): `use_bidirectional` is set, prefill
/// (`len > 1`), and at least one image/video token is present. Audio tokens do
/// not participate in the overlay and stay at `-1`. Each contiguous
/// image/video run gets a distinct non-negative id; every other position is
/// `-1`.
pub fn compute_vision_block_ids(
    input_ids: &[i32],
    ids: UnifiedTokenIds,
    use_bidirectional: bool,
) -> Option<Vec<i32>> {
    if !use_bidirectional || input_ids.len() <= 1 {
        return None;
    }
    let types = derive_mm_token_type_ids(input_ids, ids);
    let has_vision = types
        .iter()
        .any(|&t| t == token_type::IMAGE || t == token_type::VIDEO);
    if !has_vision {
        return None;
    }

    let mut block_ids = vec![-1i32; types.len()];
    let mut current_block = -1i32;
    let mut prev_vision = false;
    for (i, &t) in types.iter().enumerate() {
        let is_vision = t == token_type::IMAGE || t == token_type::VIDEO;
        if is_vision {
            if !prev_vision {
                current_block += 1;
            }
            block_ids[i] = current_block;
        }
        prev_vision = is_vision;
    }
    Some(block_ids)
}

/// Build the per-position vision block-id array (`INT32`, shape `[seq_len]`)
/// for the blockwise bidirectional overlay, or `None` when the overlay must
/// be disabled.
///
/// Shared by the `gemma4` (`31B`/`26B-A4B`, [`crate::vision::gemma4_vl`]) and
/// `gemma4_unified` (`12B`) runtimes so both derive the same blocks from the
/// image/video placeholders. Enabled only for a single-row prefill
/// (`seq_len > 1`, batch 1) that carries at least one image or video token and
/// a checkpoint whose `use_bidirectional_attention` selects `"vision"`. Each
/// contiguous image/video run gets a distinct non-negative id; every other
/// position is `-1`.
pub fn vision_block_ids_array(
    input_ids: &mlxcel_core::MlxArray,
    image_token_id: i32,
    video_token_id: i32,
    use_bidirectional: bool,
) -> Option<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>> {
    if !use_bidirectional {
        return None;
    }
    let shape = mlxcel_core::array_shape(input_ids);
    let seq_len = *shape.last()?;
    // Single-row prefill only (batch 1). Batched VLM prefill re-enters one
    // row at a time, so a >2-D or multi-row tensor is not handled here.
    if seq_len <= 1 || (shape.len() == 2 && shape[0] != 1) || shape.len() > 2 {
        return None;
    }

    let ids = mlxcel_core::astype(input_ids, mlxcel_core::dtype::INT32);
    let ids = mlxcel_core::reshape(&ids, &[seq_len]);

    let image = mlxcel_core::from_slice_i32(&[image_token_id], &[1]);
    let video = mlxcel_core::from_slice_i32(&[video_token_id], &[1]);
    let is_image = mlxcel_core::equal(&ids, &image);
    let is_video = mlxcel_core::equal(&ids, &video);
    let is_vision = mlxcel_core::logical_or(&is_image, &is_video);

    // Gate: vision present. Reduce to a scalar.
    let is_vision_i32 = mlxcel_core::astype(&is_vision, mlxcel_core::dtype::INT32);
    let vision_count = mlxcel_core::item_i32(&mlxcel_core::sum_all(&is_vision_i32));
    if vision_count == 0 {
        return None;
    }

    // Block-start[i] = is_vision[i] && !is_vision[i-1]. Build the shifted
    // (previous-position) vision mask by padding a 0 in front and dropping
    // the last element.
    let prev_padded = mlxcel_core::pad(&is_vision_i32, &[1, 0], 0.0); // [seq_len + 1]
    let prev = mlxcel_core::slice(&prev_padded, &[0], &[seq_len]); // [seq_len]
    let zero = mlxcel_core::from_slice_i32(&[0], &[1]);
    let prev_off = mlxcel_core::equal(&prev, &zero); // !is_vision[i-1]
    let start = mlxcel_core::logical_and(&is_vision, &prev_off);
    let start_i32 = mlxcel_core::astype(&start, mlxcel_core::dtype::INT32);

    // block_num = cumsum(start) (1-based within vision runs).
    let block_num = mlxcel_core::cumsum(&start_i32, 0, false, true);
    let one = mlxcel_core::from_slice_i32(&[1], &[1]);
    let block_id_vision = mlxcel_core::subtract(&block_num, &one); // 0-based
    let neg_one = mlxcel_core::from_slice_i32(&[-1], &[1]);
    // Where not vision, use -1.
    let block_ids = mlxcel_core::where_cond(&is_vision, &block_id_vision, &neg_one);
    Some(mlxcel_core::astype(&block_ids, mlxcel_core::dtype::INT32))
}

#[cfg(test)]
#[path = "gemma4_unified_tests.rs"]
mod tests;
