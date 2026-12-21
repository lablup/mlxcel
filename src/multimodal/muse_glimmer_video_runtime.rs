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

//! Muse Glimmer 1.5 mixed image and video prompts (issue #4131).
//!
//! The chat template renders one `<|video|>` marker per video part. Each
//! marker expands the way the reference's `prompt_preparation.cpp` lays a
//! clip out: `<|vid_start|>`, then for every sampled pair
//! (`<|vid_frame_separator|>` before all but the first) the tokenized
//! `Time: {t:.1}s` label and one `<|video|>` slot per pair token, then
//! `<|vid_end|>`. Images keep their `<|image_start|> <|patch|>* <|image_end|>`
//! blocks, and the projected features of both scatter in prompt order.

use anyhow::{Result, bail};
use image::DynamicImage;
use mlxcel_core::{MlxArray, UniquePtr};

use super::muse_glimmer_prompt::{
    MuseGlimmerPromptTokens, expand_muse_glimmer_image_placeholders, image_placeholder_tokens,
};
use crate::vision::MuseGlimmerVlmModel;
use crate::vision::merge::InputEmbeddings;
use crate::vision::processors::muse_glimmer_video::{
    MAX_IMAGE_PIXELS, MAX_MEDIA_PER_PROMPT, MAX_VIDEO_PIXELS,
};

pub(crate) const VIDEO_START_TOKEN_ID: i32 = 200_082;
pub(crate) const VIDEO_END_TOKEN_ID: i32 = 200_083;
pub(crate) const VIDEO_FRAME_SEPARATOR_TOKEN_ID: i32 = 200_087;

/// One decoded clip: its sampled pairs at the clip's shared frame size.
pub(crate) struct MuseGlimmerDecodedVideo {
    /// `(first frame, second frame, timestamp label)` per pair, in order.
    pub pairs: Vec<(DynamicImage, DynamicImage, String)>,
    pub height: u32,
    pub width: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Media {
    Image,
    Video,
}

/// Request statistics for logging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MuseGlimmerMediaStats {
    pub image_tokens: usize,
    pub video_pairs: usize,
    pub video_tokens: usize,
}

/// Check the per-prompt media counts and pixel budgets the way the reference
/// does (`prompt_preparation.cpp`): still images charge their decoded source
/// pixels against 16 Mi, and with video every sampled frame's resized pixels
/// join them against 96 Mi.
pub(crate) fn check_media_budgets(
    _model: &MuseGlimmerVlmModel,
    images: &[DynamicImage],
    videos: &[(u32, u32, usize)],
) -> Result<()> {
    if images.len() > MAX_MEDIA_PER_PROMPT || videos.len() > MAX_MEDIA_PER_PROMPT {
        bail!(
            "Muse Glimmer accepts at most {MAX_MEDIA_PER_PROMPT} images and \
             {MAX_MEDIA_PER_PROMPT} videos per prompt; got {} and {}",
            images.len(),
            videos.len()
        );
    }
    let image_pixels = images.iter().fold(0u64, |acc, image| {
        acc.saturating_add(u64::from(image.height()) * u64::from(image.width()))
    });
    if image_pixels > MAX_IMAGE_PIXELS {
        bail!(
            "Muse Glimmer images hold {image_pixels} decoded pixels, above the \
             {MAX_IMAGE_PIXELS}-pixel prompt limit; send fewer or smaller images"
        );
    }
    let video_pixels = videos.iter().fold(0u64, |acc, &(h, w, pairs)| {
        acc.saturating_add((u64::from(h) * u64::from(w)).saturating_mul(2 * pairs as u64))
    });
    let total = image_pixels.saturating_add(video_pixels);
    if !videos.is_empty() && total > MAX_VIDEO_PIXELS {
        bail!(
            "Muse Glimmer media need {total} pixels with every sampled video frame, above \
             the {MAX_VIDEO_PIXELS}-pixel prompt limit. Trim or split the clip"
        );
    }
    Ok(())
}

/// Expand image and video markers and build the merged input embeddings.
/// `encode` tokenizes a timestamp label without special tokens.
pub(crate) fn prepare_muse_glimmer_media_embeddings<E>(
    model: &MuseGlimmerVlmModel,
    prompt_tokens: &mut Vec<i32>,
    images: &[DynamicImage],
    videos: &[MuseGlimmerDecodedVideo],
    mut encode: E,
) -> Result<(InputEmbeddings, MuseGlimmerMediaStats)>
where
    E: FnMut(&str) -> Result<Vec<i32>>,
{
    let video = model
        .video_processor
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("this Muse Glimmer checkpoint does not support video"))?;
    let sizes: Vec<_> = videos
        .iter()
        .map(|clip| (clip.height, clip.width, clip.pairs.len()))
        .collect();
    check_media_budgets(model, images, &sizes)?;
    let tokens = MuseGlimmerPromptTokens {
        image_token_id: model.image_token_id(),
        ..MuseGlimmerPromptTokens::default()
    };
    let video_token = model.video_token_id();
    for reserved in [
        VIDEO_START_TOKEN_ID,
        VIDEO_END_TOKEN_ID,
        VIDEO_FRAME_SEPARATOR_TOKEN_ID,
    ] {
        if prompt_tokens.contains(&reserved) {
            bail!("Muse Glimmer prompt text contains a reserved video control token {reserved}");
        }
    }
    let markers = prompt_tokens
        .iter()
        .filter(|&&id| id == video_token)
        .count();
    if markers != videos.len() {
        bail!(
            "Muse Glimmer prompt contains {markers} video marker(s) but {} video(s) were provided",
            videos.len()
        );
    }
    let order: Vec<Media> = prompt_tokens
        .iter()
        .filter_map(|&id| {
            if id == video_token {
                Some(Media::Video)
            } else if id == tokens.image_placeholder_token_id || id == tokens.image_token_id {
                Some(Media::Image)
            } else {
                None
            }
        })
        .collect();

    // Images: one tower call over every image, split per image afterwards.
    let mut image_features = Vec::with_capacity(images.len());
    let mut image_tokens = 0usize;
    if !images.is_empty() {
        let (pixels, grids) = model.preprocess_images(images);
        expand_muse_glimmer_image_placeholders(
            prompt_tokens,
            &grids,
            model.image_processor.merge_size,
            tokens,
        )
        .map_err(anyhow::Error::msg)?;
        let all = model
            .encode_and_fuse_images(&pixels, &grids)
            .map_err(anyhow::Error::msg)?;
        let hidden = mlxcel_core::array_shape(&all)[1];
        let mut offset = 0i32;
        for &grid in &grids {
            let rows = image_placeholder_tokens(grid, model.image_processor.merge_size)
                .map_err(anyhow::Error::msg)? as i32;
            image_features.push(mlxcel_core::slice(
                &all,
                &[offset, 0],
                &[offset + rows, hidden],
            ));
            offset += rows;
            image_tokens += rows as usize;
        }
    } else if order.contains(&Media::Image) {
        bail!("Muse Glimmer prompt contains image marker tokens but no images were provided");
    }

    // Videos: expand each marker, encoding every pair.
    let mut video_features = Vec::with_capacity(videos.len());
    let mut video_tokens = 0usize;
    let mut video_pairs = 0usize;
    let mut expanded = Vec::with_capacity(prompt_tokens.len());
    let mut next_video = 0usize;
    for &id in prompt_tokens.iter() {
        if id != video_token {
            expanded.push(id);
            continue;
        }
        let clip = &videos[next_video];
        next_video += 1;
        let per_pair = video.pair_tokens(clip.height, clip.width);
        expanded.push(VIDEO_START_TOKEN_ID);
        let mut clip_features = Vec::with_capacity(clip.pairs.len());
        for (index, (first, second, label)) in clip.pairs.iter().enumerate() {
            if index > 0 {
                expanded.push(VIDEO_FRAME_SEPARATOR_TOKEN_ID);
            }
            let label_ids = encode(label)?;
            if label_ids
                .iter()
                .any(|&t| t == video_token || t == tokens.image_token_id)
            {
                bail!("Muse Glimmer timestamp {label:?} tokenized into a media slot token");
            }
            expanded.extend(label_ids);
            expanded.extend(std::iter::repeat_n(video_token, per_pair));
            let features = model
                .encode_video_pair(first, second, clip.height, clip.width)
                .map_err(anyhow::Error::msg)?;
            check_rows(&features, per_pair)?;
            // Evaluate per pair so a clip of hundreds of pairs holds only the
            // projected rows, not every pair's pixel input and tower graph.
            mlxcel_core::eval(&features);
            clip_features.push(features);
            video_tokens += per_pair;
            video_pairs += 1;
        }
        expanded.push(VIDEO_END_TOKEN_ID);
        video_features.push(clip_features);
    }
    *prompt_tokens = expanded;

    let mut images_iter = image_features.into_iter();
    let mut videos_iter = video_features.into_iter();
    let mut ordered: Vec<UniquePtr<MlxArray>> = Vec::new();
    for media in order {
        match media {
            Media::Image => ordered.extend(images_iter.next()),
            Media::Video => ordered.extend(videos_iter.next().into_iter().flatten()),
        }
    }
    let features = concat_rows(ordered)?;
    let input_ids = mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let text = model
        .text_embeddings(&input_ids)
        .map_err(anyhow::Error::msg)?;
    let embeddings = crate::vision::merge::merge_llava_any(
        &[tokens.image_token_id, video_token],
        &features,
        &text,
        &input_ids,
    );
    Ok((
        embeddings,
        MuseGlimmerMediaStats {
            image_tokens,
            video_pairs,
            video_tokens,
        },
    ))
}

fn check_rows(features: &MlxArray, rows: usize) -> Result<()> {
    let shape = mlxcel_core::array_shape(features);
    if shape.len() != 2 || shape[0] as usize != rows {
        bail!("Muse Glimmer video pair produced {shape:?} features, expected {rows} rows");
    }
    Ok(())
}

fn concat_rows(mut parts: Vec<UniquePtr<MlxArray>>) -> Result<UniquePtr<MlxArray>> {
    match parts.len() {
        0 => bail!("Muse Glimmer media request produced no features"),
        1 => Ok(parts.remove(0)),
        _ => Ok(crate::vision::encoders::qwen2_vl::concat_many(&parts, 0)),
    }
}

// Covered by `loading::vlm::muse_glimmer::tests` (synthetic VLM) and the
// ignored real-checkpoint parity test there.
