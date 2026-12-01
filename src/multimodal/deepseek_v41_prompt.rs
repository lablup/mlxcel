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

//! DeepSeek-V4.1 prompt image-token expansion.
//!
//! Each `image_token_id` placeholder expands in place to that image's span
//! length (`n_llm_h * (n_llm_w + 1) + 2`, decided by the processor). Every span
//! position carries `image_token_id`; the span's internal
//! `IMAGE_START` / `IMAGE_NEW_LINE` / `IMAGE_END` structure is carried by the
//! feature rows, not by distinct token ids. The reference requires the number
//! of placeholders to equal the number of images, and so does this expansion.

use thiserror::Error;

/// Invalid DeepSeek-V4.1 image-placeholder layouts.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DeepSeekV41PromptError {
    #[error(
        "DeepSeek-V4.1 prompt contains {placeholder_count} image placeholder(s), but {image_count} image(s) were provided"
    )]
    MediaCardinality {
        placeholder_count: usize,
        image_count: usize,
    },
    #[error("DeepSeek-V4.1 image-token expansion capacity overflowed")]
    CapacityOverflow,
    #[error("DeepSeek-V4.1 image spans must be positive")]
    EmptySpan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InsertedDeepSeekV41Tokens {
    pub image_blocks: usize,
    pub total_image_tokens: i32,
}

/// Expand each placeholder in `prompt_tokens` to `span_lengths[i]` copies of
/// `image_token_id`, in order.
pub fn insert_deepseek_v41_image_tokens(
    prompt_tokens: &mut Vec<i32>,
    span_lengths: &[i32],
    image_token_id: i32,
) -> Result<InsertedDeepSeekV41Tokens, DeepSeekV41PromptError> {
    if span_lengths.iter().any(|&length| length <= 0) {
        return Err(DeepSeekV41PromptError::EmptySpan);
    }
    let placeholders = prompt_tokens
        .iter()
        .filter(|&&token| token == image_token_id)
        .count();
    if placeholders != span_lengths.len() {
        return Err(DeepSeekV41PromptError::MediaCardinality {
            placeholder_count: placeholders,
            image_count: span_lengths.len(),
        });
    }
    let total = span_lengths.iter().try_fold(0i32, |sum, &length| {
        sum.checked_add(length)
            .ok_or(DeepSeekV41PromptError::CapacityOverflow)
    })?;
    let length = (prompt_tokens.len() - placeholders)
        .checked_add(total as usize)
        .ok_or(DeepSeekV41PromptError::CapacityOverflow)?;
    i32::try_from(length).map_err(|_| DeepSeekV41PromptError::CapacityOverflow)?;

    let mut expanded = Vec::new();
    expanded
        .try_reserve_exact(length)
        .map_err(|_| DeepSeekV41PromptError::CapacityOverflow)?;
    let mut spans = span_lengths.iter();
    for &token in prompt_tokens.iter() {
        if token == image_token_id {
            let span = *spans.next().ok_or(DeepSeekV41PromptError::EmptySpan)?;
            expanded.extend(std::iter::repeat_n(image_token_id, span as usize));
        } else {
            expanded.push(token);
        }
    }
    *prompt_tokens = expanded;
    Ok(InsertedDeepSeekV41Tokens {
        image_blocks: span_lengths.len(),
        total_image_tokens: total,
    })
}

#[cfg(test)]
#[path = "deepseek_v41_prompt_tests.rs"]
mod deepseek_v41_prompt_tests;
