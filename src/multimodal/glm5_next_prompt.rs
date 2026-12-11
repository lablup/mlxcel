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

// Portions of this file are derived from mlx-vlm
// (https://github.com/Blaizzy/mlx-vlm), Copyright 2025 Prince Canuma,
// licensed under the MIT License. See the top-level NOTICE.

//! GLM-5 Next prompt expansion (issue #2403).
//!
//! The chat template emits `<|begin_of_image|><|image|><|end_of_image|>` per
//! image and `<|begin_of_video|><|video|><|end_of_video|>` per clip. Each
//! image's `<|image|>` becomes `t*h*w/4` placeholders. Each `<|video|>`
//! becomes, per temporal group, `<|begin_of_image|>` + `h*w/4` `<|image|>` +
//! `<|end_of_image|>` + `"{t:.1f} seconds"`, where `t` is the source time of
//! the group's first frame. The expansion runs on token ids: every piece it
//! inserts sits between special tokens, so tokenizing the timestamp text on
//! its own yields the ids the reference gets from tokenizing the whole
//! string.
//!
//! Reference: references/mlx-vlm/mlx_vlm/models/glm5_next/processing.py
//! (`Glm5NextProcessor.__call__`, `_video_replacement`).

use anyhow::{Result, anyhow};
use image::DynamicImage;

use crate::vision::glm5_next::{Glm5NextMediaTokenIds, Glm5NextVLModel};
use crate::vision::merge::InputEmbeddings;

/// The user-turn marker a raw-prompt splice lands after.
pub const USER_TURN: &str = "<|user|>";

/// One decoded clip: its frames and each frame's source time in seconds.
pub struct Glm5NextClip {
    pub frames: Vec<DynamicImage>,
    pub frame_times: Vec<f64>,
}

/// The token layout of one processed clip.
#[derive(Debug, Clone, PartialEq)]
pub struct Glm5NextVideoLayout {
    /// Placeholders per temporal group (`h * w / 4`).
    pub tokens_per_group: usize,
    /// One timestamp per temporal group.
    pub timestamps: Vec<f64>,
}

/// What the expansion placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Glm5NextPromptStats {
    pub image_blocks: usize,
    pub video_blocks: usize,
    pub total_image_tokens: usize,
    pub total_video_tokens: usize,
    /// No marker was found and the blocks were placed at the prompt start.
    pub spliced: bool,
}

/// Upstream `_video_replacement` timestamps: every `temporal`-th frame time,
/// padded with the last one (or `0.0`) and cut to `groups`.
pub fn group_timestamps(frame_times: &[f64], groups: usize, temporal: usize) -> Vec<f64> {
    let mut times: Vec<f64> = frame_times
        .iter()
        .copied()
        .step_by(temporal.max(1))
        .collect();
    if times.is_empty() {
        times.push(0.0);
    }
    let last = *times.last().expect("non-empty");
    times.resize(groups.max(times.len()), last);
    times.truncate(groups);
    times
}

fn image_block(tokens: &Glm5NextMediaTokenIds, count: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(count + 2);
    out.push(tokens.image_start);
    out.extend(std::iter::repeat_n(tokens.image, count));
    out.push(tokens.image_end);
    out
}

fn video_groups<E>(
    tokens: &Glm5NextMediaTokenIds,
    layout: &Glm5NextVideoLayout,
    encode: &mut E,
) -> Vec<i32>
where
    E: FnMut(&str) -> Vec<i32>,
{
    let mut out = Vec::new();
    for t in &layout.timestamps {
        out.extend(image_block(tokens, layout.tokens_per_group));
        out.extend(encode(&format!("{t:.1} seconds")));
    }
    out
}

/// Expand the template's media markers in `prompt` (see the module docs).
///
/// A prompt with no marker of a kind gets one block per item of that kind
/// where the template would have put it: right after the last `<|user|>`
/// (`user_turn`), or at the start when there is none (a raw prompt). Any
/// other count disagreement is refused.
pub fn expand_glm5_next_media_tokens<E>(
    prompt: &mut Vec<i32>,
    tokens: &Glm5NextMediaTokenIds,
    image_counts: &[usize],
    videos: &[Glm5NextVideoLayout],
    user_turn: Option<i32>,
    mut encode: E,
) -> Result<Glm5NextPromptStats>
where
    E: FnMut(&str) -> Vec<i32>,
{
    let mut depth = 0i64;
    let (mut image_markers, mut video_markers) = (0usize, 0usize);
    for &id in prompt.iter() {
        if id == tokens.video_start {
            depth += 1;
        } else if id == tokens.video_end {
            depth -= 1;
        } else if id == tokens.image && depth <= 0 {
            image_markers += 1;
        } else if id == tokens.video {
            video_markers += 1;
        }
    }
    let splice_images = image_markers == 0 && !image_counts.is_empty();
    let splice_videos = video_markers == 0 && !videos.is_empty();
    if !splice_images && image_markers != image_counts.len() {
        return Err(anyhow!(
            "glm5_next: the prompt carries {image_markers} image marker(s) but {} image(s) were \
             supplied",
            image_counts.len()
        ));
    }
    if !splice_videos && video_markers != videos.len() {
        return Err(anyhow!(
            "glm5_next: the prompt carries {video_markers} video marker(s) but {} video(s) were \
             supplied",
            videos.len()
        ));
    }

    let stats = Glm5NextPromptStats {
        image_blocks: image_counts.len(),
        video_blocks: videos.len(),
        total_image_tokens: image_counts.iter().sum(),
        total_video_tokens: videos
            .iter()
            .map(|v| v.tokens_per_group * v.timestamps.len())
            .sum(),
        spliced: splice_images || splice_videos,
    };

    // Splice only when a kind has no marker at all; otherwise every marker
    // is expanded wherever it sits, including earlier user turns.
    let splice_at = if splice_images || splice_videos {
        user_turn
            .and_then(|user| prompt.iter().rposition(|&id| id == user))
            .map_or(0, |pos| pos + 1)
    } else {
        usize::MAX
    };
    let mut out =
        Vec::with_capacity(prompt.len() + stats.total_image_tokens + stats.total_video_tokens);
    let emit_splice = |out: &mut Vec<i32>, encode: &mut E| {
        if splice_images {
            for &count in image_counts {
                out.extend(image_block(tokens, count));
            }
        }
        if splice_videos {
            for layout in videos {
                out.push(tokens.video_start);
                out.extend(video_groups(tokens, layout, encode));
                out.push(tokens.video_end);
            }
        }
    };
    // The same depth walk as the count above, over the whole prompt, so the
    // markers expanded here are exactly the markers counted there.
    let (mut next_image, mut next_video) = (0usize, 0usize);
    depth = 0;
    for (pos, &id) in prompt.iter().enumerate() {
        if pos == splice_at {
            emit_splice(&mut out, &mut encode);
        }
        if id == tokens.video_start {
            depth += 1;
            out.push(id);
        } else if id == tokens.video_end {
            depth -= 1;
            out.push(id);
        } else if id == tokens.image && depth <= 0 && !splice_images {
            let count = image_counts.get(next_image).copied().ok_or_else(|| {
                anyhow!("glm5_next: image marker {next_image} has no supplied image")
            })?;
            out.extend(std::iter::repeat_n(tokens.image, count));
            next_image += 1;
        } else if id == tokens.video && !splice_videos {
            let layout = videos.get(next_video).ok_or_else(|| {
                anyhow!("glm5_next: video marker {next_video} has no supplied video")
            })?;
            out.extend(video_groups(tokens, layout, &mut encode));
            next_video += 1;
        } else {
            out.push(id);
        }
    }
    if splice_at == prompt.len() {
        emit_splice(&mut out, &mut encode);
    }
    *prompt = out;
    Ok(stats)
}

/// Preprocess `images` and `clips`, expand the prompt, run the tower and
/// scatter the features.
pub fn compute_glm5_next_media_embeddings<E>(
    model: &Glm5NextVLModel,
    prompt_tokens: &mut Vec<i32>,
    images: &[DynamicImage],
    clips: &[Glm5NextClip],
    mut encode: E,
) -> Result<(InputEmbeddings, Glm5NextPromptStats)>
where
    E: FnMut(&str) -> Vec<i32>,
{
    if images.is_empty() && clips.is_empty() {
        return Err(anyhow!(
            "glm5_next media embedding requested with no images or videos"
        ));
    }
    let processor = &model.processor;
    let image_pixels = if images.is_empty() {
        None
    } else {
        Some(
            processor
                .preprocess_images(images)
                .map_err(|e| anyhow!("{e}"))?,
        )
    };
    let image_counts: Vec<usize> = image_pixels
        .as_ref()
        .map(|p| {
            p.grid_thw
                .iter()
                .map(|&g| g.0 as usize * processor.tokens_per_group(g))
                .collect()
        })
        .unwrap_or_default();

    let video_pixels = if clips.is_empty() {
        None
    } else {
        let frames: Vec<&[DynamicImage]> = clips.iter().map(|c| c.frames.as_slice()).collect();
        Some(
            processor
                .preprocess_videos(&frames)
                .map_err(|e| anyhow!("{e}"))?,
        )
    };
    let layouts: Vec<Glm5NextVideoLayout> = video_pixels
        .as_ref()
        .map(|p| {
            p.grid_thw
                .iter()
                .zip(clips)
                .map(|(&g, clip)| Glm5NextVideoLayout {
                    tokens_per_group: processor.tokens_per_group(g),
                    timestamps: group_timestamps(
                        &clip.frame_times,
                        g.0 as usize,
                        processor.temporal_patch_size,
                    ),
                })
                .collect()
        })
        .unwrap_or_default();

    // The tokenizer splits added special tokens out of any text, so this is
    // the `<|user|>` id when the vocabulary has one.
    let user_turn = match encode(USER_TURN).as_slice() {
        [id] => Some(*id),
        _ => None,
    };
    let stats = expand_glm5_next_media_tokens(
        prompt_tokens,
        &model.tokens,
        &image_counts,
        &layouts,
        user_turn,
        encode,
    )?;
    // Enough to tell two fronts' preparations apart without dumping the
    // prompt: its length, an order-sensitive digest of the ids, and the
    // timestamps each clip was labelled with.
    if tracing::enabled!(tracing::Level::DEBUG) {
        let digest = prompt_tokens
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, &t| {
                (h ^ t as u32 as u64).wrapping_mul(0x0100_0000_01b3)
            });
        let pixel_sum = |p: Option<&crate::vision::processors::glm5_next::Glm5NextPixels>| {
            p.map(|p| {
                let s = mlxcel_core::sum_all(&p.pixel_values);
                mlxcel_core::eval(&s);
                mlxcel_core::item_f32(&s)
            })
        };
        tracing::debug!(
            prompt_len = prompt_tokens.len(),
            prompt_digest = format!("{digest:016x}"),
            timestamps = ?layouts.iter().map(|l| &l.timestamps).collect::<Vec<_>>(),
            image_pixel_sum = ?pixel_sum(image_pixels.as_ref()),
            video_pixel_sum = ?pixel_sum(video_pixels.as_ref()),
            "glm5_next media prompt"
        );
    }
    let embeddings = model
        .input_embeddings(prompt_tokens, image_pixels.as_ref(), video_pixels.as_ref())
        .map_err(|e| anyhow!("{e}"))?;
    Ok((embeddings, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids() -> Glm5NextMediaTokenIds {
        Glm5NextMediaTokenIds::default()
    }

    fn encode(text: &str) -> Vec<i32> {
        text.bytes().map(i32::from).collect()
    }

    #[test]
    fn timestamps_take_every_group_start_and_pad_with_the_last() {
        assert_eq!(
            group_timestamps(&[0.0, 0.5, 1.0, 1.5], 2, 2),
            vec![0.0, 1.0]
        );
        assert_eq!(
            group_timestamps(&[0.0, 0.5, 1.0], 3, 2),
            vec![0.0, 1.0, 1.0]
        );
        assert_eq!(group_timestamps(&[], 2, 2), vec![0.0, 0.0]);
    }

    #[test]
    fn expands_template_markers_in_place() {
        let t = ids();
        let mut prompt = vec![
            1,
            t.image_start,
            t.image,
            t.image_end,
            t.video_start,
            t.video,
            t.video_end,
            2,
        ];
        let layout = Glm5NextVideoLayout {
            tokens_per_group: 2,
            timestamps: vec![0.0, 1.0],
        };
        let stats = expand_glm5_next_media_tokens(
            &mut prompt,
            &t,
            &[3],
            std::slice::from_ref(&layout),
            None,
            encode,
        )
        .unwrap();
        assert_eq!(stats.total_image_tokens, 3);
        assert_eq!(stats.total_video_tokens, 4);
        assert!(!stats.spliced);
        let mut want = vec![
            1,
            t.image_start,
            t.image,
            t.image,
            t.image,
            t.image_end,
            t.video_start,
        ];
        for ts in ["0.0 seconds", "1.0 seconds"] {
            want.extend([t.image_start, t.image, t.image, t.image_end]);
            want.extend(encode(ts));
        }
        want.extend([t.video_end, 2]);
        assert_eq!(prompt, want);
        // The scatter sees three image rows then four video rows.
        let (images, videos) = crate::vision::glm5_next::media_positions(&prompt, &t);
        assert_eq!((images.len(), videos.len()), (3, 4));
    }

    #[test]
    fn splices_blocks_into_a_raw_prompt_and_refuses_partial_markers() {
        let t = ids();
        let mut prompt = vec![7, 8];
        let stats =
            expand_glm5_next_media_tokens(&mut prompt, &t, &[2], &[], None, encode).unwrap();
        assert!(stats.spliced);
        assert_eq!(
            prompt,
            vec![t.image_start, t.image, t.image, t.image_end, 7, 8]
        );

        // With a user turn, the blocks open it, where the template puts them.
        const USER: i32 = 900;
        let mut prompt = vec![1, USER, 5, 2, USER, 7, 8];
        expand_glm5_next_media_tokens(&mut prompt, &t, &[1], &[], Some(USER), encode).unwrap();
        assert_eq!(
            prompt,
            vec![
                1,
                USER,
                5,
                2,
                USER,
                t.image_start,
                t.image,
                t.image_end,
                7,
                8
            ]
        );

        let mut prompt = vec![t.image_start, t.image, t.image_end];
        let err =
            expand_glm5_next_media_tokens(&mut prompt, &t, &[1, 1], &[], None, encode).unwrap_err();
        assert!(err.to_string().contains("1 image marker") && err.to_string().contains("2 image"));
    }

    #[test]
    fn expands_markers_in_earlier_user_turns() {
        // A multi-turn chat with an image in the first user turn: the marker
        // sits before the last `<|user|>` and must still expand.
        let t = ids();
        const USER: i32 = 900;
        let mut prompt = vec![USER, t.image_start, t.image, t.image_end, 5, USER, 7];
        let stats =
            expand_glm5_next_media_tokens(&mut prompt, &t, &[2], &[], Some(USER), encode).unwrap();
        assert!(!stats.spliced);
        assert_eq!(
            prompt,
            vec![
                USER,
                t.image_start,
                t.image,
                t.image,
                t.image_end,
                5,
                USER,
                7
            ]
        );
    }

    #[test]
    fn injected_video_span_before_the_last_user_turn_is_refused_not_a_panic() {
        // Request text can carry special tokens. An unclosed
        // `<|begin_of_video|>` before the last user turn hides later image
        // markers from the count; the expansion must not then index past the
        // supplied images.
        let t = ids();
        const USER: i32 = 900;
        let mut prompt = vec![t.image, t.video_start, USER, t.image, t.image];
        let result = expand_glm5_next_media_tokens(&mut prompt, &t, &[1], &[], Some(USER), encode);
        // Every counted marker expands; the hidden ones stay video-span
        // placeholders, which the feature-count check refuses later.
        let stats = result.unwrap();
        assert_eq!(stats.total_image_tokens, 1);
        let (images, videos) = crate::vision::glm5_next::media_positions(&prompt, &t);
        assert_eq!((images.len(), videos.len()), (1, 2));
    }
}
