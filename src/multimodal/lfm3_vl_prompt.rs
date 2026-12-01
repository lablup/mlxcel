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
// Derived from mlx-vlm's LFM3-VL (MIT project), Copyright 2026 The
// HuggingFace Team. See NOTICE.

//! LFM3-VL prompt token expansion.
//!
//! The chat template renders one `<|vision_start|><|image|><|vision_end|>` per
//! image and `<|vision_start|><|video|><|vision_end|>` per video. Expansion
//! replaces the placeholder token only:
//!
//! - each `<|image|>` becomes `h * w / merge_size^2` copies of itself;
//! - each `<|video|>` becomes, for every temporal group,
//!   `<{seconds:.1f} seconds><|vision_start|>` + `<|video|>` repeated
//!   `h * w / merge_size^2` times + `<|vision_end|>`.
//!
//! The timestamp text is tokenized with the checkpoint tokenizer because
//! `<0.5 seconds>` is not a single special token. The video rule and the
//! redundant inner start/end markers match the reference processor's
//! `replace_video_token` / `_expand` behaviour.
//!
//! Used by: `multimodal::vlm_runtime`, `server::model_worker`.

use anyhow::{Result, bail};

/// Counts reported by a successful expansion.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InsertedLfm3VlTokens {
    pub image_blocks: usize,
    pub total_image_tokens: usize,
    pub video_blocks: usize,
    pub total_video_tokens: usize,
}

fn merged_tokens(grid: (i32, i32, i32), merge_size: i32) -> Result<usize> {
    let (t, h, w) = grid;
    if t <= 0 || h <= 0 || w <= 0 {
        bail!("LFM3-VL media grid contains non-positive {t}x{h}x{w}");
    }
    let merge = i64::from(merge_size.max(1));
    let total = i64::from(t) * i64::from(h) * i64::from(w);
    if total % (merge * merge) != 0 {
        bail!("LFM3-VL media grid {t}x{h}x{w} is not a multiple of merge size {merge_size}");
    }
    usize::try_from(total / (merge * merge))
        .map_err(|_| anyhow::anyhow!("LFM3-VL media token count exceeds usize"))
}

/// Replace every `<|image|>` token with one image's merged-token run.
pub fn expand_lfm3_vl_image_tokens(
    tokens: &mut Vec<i32>,
    image_token_id: i32,
    grids: &[(i32, i32, i32)],
    merge_size: i32,
) -> Result<InsertedLfm3VlTokens> {
    if grids.is_empty() {
        return Ok(InsertedLfm3VlTokens::default());
    }
    let mut counts = Vec::with_capacity(grids.len());
    for &grid in grids {
        counts.push(merged_tokens(grid, merge_size)?);
    }
    let mut next = 0usize;
    let mut out = Vec::with_capacity(tokens.len());
    for &token in tokens.iter() {
        if token == image_token_id {
            if next == counts.len() {
                bail!(
                    "LFM3-VL prompt has more <|image|> placeholders than the {} image(s) supplied",
                    counts.len()
                );
            }
            out.extend(std::iter::repeat_n(image_token_id, counts[next]));
            next += 1;
        } else {
            out.push(token);
        }
    }
    if next != counts.len() {
        bail!(
            "LFM3-VL prompt has {next} <|image|> placeholder(s), but {} image(s) were supplied",
            counts.len()
        );
    }
    let total = counts.iter().sum();
    *tokens = out;
    Ok(InsertedLfm3VlTokens {
        image_blocks: counts.len(),
        total_image_tokens: total,
        ..InsertedLfm3VlTokens::default()
    })
}

/// Render one temporal group's timestamp as the reference does.
#[must_use]
pub fn lfm3_video_timestamp_text(seconds: f64) -> String {
    format!("<{seconds:.1} seconds>")
}

/// Replace every `<|video|>` token with its per-temporal-group run.
///
/// `grids[v]` is the video's `(grid_t, grid_h, grid_w)`; `group_seconds[v]`
/// holds one timestamp per temporal group.
#[allow(clippy::too_many_arguments)]
pub fn expand_lfm3_vl_video_tokens<E>(
    tokens: &mut Vec<i32>,
    video_token_id: i32,
    vision_start_token_id: i32,
    vision_end_token_id: i32,
    merge_size: i32,
    grids: &[(i32, i32, i32)],
    group_seconds: &[Vec<f64>],
    encode_text: E,
) -> Result<InsertedLfm3VlTokens>
where
    E: Fn(&str) -> Result<Vec<i32>>,
{
    if grids.is_empty() {
        return Ok(InsertedLfm3VlTokens::default());
    }
    if group_seconds.len() != grids.len() {
        bail!(
            "LFM3-VL video timing covers {} video(s), but {} video grid(s) were supplied",
            group_seconds.len(),
            grids.len()
        );
    }
    let mut blocks = Vec::with_capacity(grids.len());
    let mut total_video_tokens = 0usize;
    for (index, &grid) in grids.iter().enumerate() {
        let (t, _, _) = grid;
        let per_group = merged_tokens(grid, merge_size)? / t.max(1) as usize;
        let seconds = &group_seconds[index];
        if seconds.len() != t as usize {
            bail!(
                "LFM3-VL video {index} has {t} temporal group(s), but {} timestamp(s) were provided",
                seconds.len()
            );
        }
        let mut block = Vec::new();
        for &secs in seconds {
            if !secs.is_finite() || secs < 0.0 {
                bail!("LFM3-VL video timestamps must be finite non-negative seconds");
            }
            block.extend(encode_text(&lfm3_video_timestamp_text(secs))?);
            block.push(vision_start_token_id);
            block.extend(std::iter::repeat_n(video_token_id, per_group));
            block.push(vision_end_token_id);
        }
        total_video_tokens += per_group * t.max(1) as usize;
        blocks.push(block);
    }

    let mut next = 0usize;
    let mut out = Vec::with_capacity(tokens.len());
    for &token in tokens.iter() {
        if token == video_token_id {
            if next == blocks.len() {
                bail!(
                    "LFM3-VL prompt has more <|video|> placeholders than the {} video(s) supplied",
                    blocks.len()
                );
            }
            out.extend_from_slice(&blocks[next]);
            next += 1;
        } else {
            out.push(token);
        }
    }
    if next != blocks.len() {
        bail!(
            "LFM3-VL prompt has {next} <|video|> placeholder(s), but {} video(s) were supplied",
            blocks.len()
        );
    }
    *tokens = out;
    Ok(InsertedLfm3VlTokens {
        video_blocks: blocks.len(),
        total_video_tokens,
        ..InsertedLfm3VlTokens::default()
    })
}

#[cfg(test)]
#[path = "lfm3_vl_prompt_tests.rs"]
mod tests;
