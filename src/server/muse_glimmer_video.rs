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

//! Muse Glimmer 1.5 video requests on the server and `mlxcel generate`
//! (issue #4131).
//!
//! Decodes each clip's sampled frames with the reference sampler
//! ([`MuseGlimmerVideoProcessor::sample_indices`]), then hands images and
//! pairs to the Glimmer media runtime. The 20 MiB encoded-media budget covers
//! image bytes and video file sizes together.

use anyhow::{Result, anyhow, bail};
use image::DynamicImage;

use crate::multimodal::muse_glimmer_video_runtime::{
    MuseGlimmerDecodedVideo, prepare_muse_glimmer_media_embeddings,
};
use crate::multimodal::video::{
    self, DecodeControl, FrameGeometry, FramePixelTarget, VideoDecodeBudget,
};
use crate::server::media::ResolvedVideo;
use crate::server::video_decode::NATIVE_DECODE_PIXEL_HEADROOM;
use crate::tokenizer::MlxcelTokenizer;
use crate::vision::MuseGlimmerVlmModel;
use crate::vision::merge::InputEmbeddings;
use crate::vision::processors::muse_glimmer_video::{
    MAX_MEDIA_BYTES, MAX_MEDIA_PER_PROMPT, MuseGlimmerVideoPair, MuseGlimmerVideoProcessor,
};

pub(crate) fn prepare_muse_glimmer_video_embeddings(
    model: &MuseGlimmerVlmModel,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    videos: &[ResolvedVideo],
) -> Result<Option<InputEmbeddings>> {
    let processor = model.video_processor.as_ref().ok_or_else(|| {
        anyhow!(
            "this Muse Glimmer checkpoint declares no video processor (only Glimmer 1.5 \
             takes video); send images instead"
        )
    })?;
    if !video::ffmpeg_available() {
        bail!(
            "Video input requires `ffmpeg` on PATH. Install ffmpeg (e.g. `brew install ffmpeg` \
             on macOS or `apt install ffmpeg` on Linux) and retry."
        );
    }
    if videos.len() > MAX_MEDIA_PER_PROMPT || images.len() > MAX_MEDIA_PER_PROMPT {
        bail!(
            "Muse Glimmer accepts at most {MAX_MEDIA_PER_PROMPT} images and \
             {MAX_MEDIA_PER_PROMPT} videos per prompt"
        );
    }
    let mut bytes: u64 = images.iter().map(|image| image.len() as u64).sum();
    for resolved in videos {
        let path = resolved.source.canonical_path();
        let len = std::fs::metadata(path)
            .map_err(|err| anyhow!("Failed to stat video {}: {err}", path.display()))?
            .len();
        bytes = bytes.saturating_add(len);
    }
    if bytes > MAX_MEDIA_BYTES {
        bail!(
            "Muse Glimmer media total {bytes} encoded bytes, above the {MAX_MEDIA_BYTES}-byte \
             prompt limit for images and video together"
        );
    }

    let budget = crate::server::media::request_video_decode_budget();
    let clips = decode_muse_glimmer_videos(processor, videos, &budget)?;
    let decoded_images = if images.is_empty() {
        Vec::new()
    } else {
        crate::server::model_provider::model_worker::decode_request_images(images)?
    };
    let (embeddings, stats) = prepare_muse_glimmer_media_embeddings(
        model,
        prompt_tokens,
        &decoded_images,
        &clips,
        |text| {
            tokenizer
                .encode(text, false)
                .map(|ids| ids.into_iter().map(|id| id as i32).collect())
                .map_err(|err| anyhow!("Failed to tokenize Muse Glimmer timestamp {text:?}: {err}"))
        },
    )?;
    tracing::info!(
        videos = clips.len(),
        video_pairs = stats.video_pairs,
        video_tokens = stats.video_tokens,
        image_tokens = stats.image_tokens,
        "Muse Glimmer video request prepared"
    );
    Ok(Some(embeddings))
}

/// Decode every clip of one request under one shared decoded-frame budget.
///
/// The budget is the request's, so eight clips together stay within
/// `--max-video-decode-bytes` instead of each clip getting its own.
pub(crate) fn decode_muse_glimmer_videos(
    processor: &MuseGlimmerVideoProcessor,
    videos: &[ResolvedVideo],
    budget: &VideoDecodeBudget,
) -> Result<Vec<MuseGlimmerDecodedVideo>> {
    let geometry = MuseGlimmerGeometry(processor);
    let control =
        DecodeControl::new(budget, muse_glimmer_pixel_target(processor)).with_geometry(&geometry);
    let limits = video::VideoLimits::from_env();
    videos
        .iter()
        .map(|resolved| decode_clip(processor, resolved, &limits, control))
        .collect()
}

/// Glimmer resizes every pair under `max_pair_tokens` cells of `cell^2`
/// pixels; a larger source is downscaled while ffmpeg decodes, with the same
/// headroom the other native-video families use.
pub(crate) fn muse_glimmer_pixel_target(processor: &MuseGlimmerVideoProcessor) -> FramePixelTarget {
    let cell = u64::try_from(processor.cell).unwrap_or(u64::MAX);
    let tokens = u64::try_from(processor.max_pair_tokens()).unwrap_or(u64::MAX);
    FramePixelTarget::per_frame(
        tokens
            .saturating_mul(cell.saturating_mul(cell))
            .saturating_mul(NATIVE_DECODE_PIXEL_HEADROOM),
    )
}

/// Glimmer layout: the clip's shared resized frame size.
pub(crate) struct MuseGlimmerGeometry<'a>(pub(crate) &'a MuseGlimmerVideoProcessor);

impl std::fmt::Debug for MuseGlimmerGeometry<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MuseGlimmerGeometry")
    }
}

impl FrameGeometry for MuseGlimmerGeometry<'_> {
    fn layout(&self, _frames: usize, width: u32, height: u32) -> Option<[usize; 4]> {
        let (h, w) = self.0.frame_size(height, width);
        Some([usize::try_from(h).ok()?, usize::try_from(w).ok()?, 0, 0])
    }
}

fn decode_clip(
    processor: &MuseGlimmerVideoProcessor,
    resolved: &ResolvedVideo,
    limits: &video::VideoLimits,
    control: DecodeControl<'_>,
) -> Result<MuseGlimmerDecodedVideo> {
    let canonical = resolved.source.canonical_path().to_path_buf();
    let mut plan: Option<(Vec<usize>, usize, f64)> = None;
    let sampled = video::load_video_source_frames_at_controlled(
        &resolved.source,
        limits,
        control,
        |total, fps| {
            let duration = if fps.is_finite() && fps > 0.0 {
                total as f64 / fps
            } else {
                0.0
            };
            let indices = processor
                .sample_indices(total, duration)
                .map_err(|message| video::VideoError::Extract {
                    path: canonical.clone(),
                    message,
                })?;
            let mut unique = indices.clone();
            unique.dedup();
            plan = Some((indices, total, duration));
            Ok(unique)
        },
    )
    .map_err(|err| {
        anyhow!(
            "Failed to load Muse Glimmer video {}: {err}",
            canonical.display()
        )
    })?;
    let (indices, total, duration) =
        plan.ok_or_else(|| anyhow!("Muse Glimmer video {} was not sampled", canonical.display()))?;
    let Some(first) = sampled.frames.first() else {
        bail!(
            "Muse Glimmer video {} decoded no frames",
            canonical.display()
        );
    };
    let (height, width) = processor.frame_size(first.height(), first.width());
    let pairs = assemble_pairs(
        sampled.frames,
        &sampled.frame_indices,
        &MuseGlimmerVideoProcessor::pairs(&indices, total, duration),
    )
    .map_err(|err| anyhow!("Muse Glimmer video {}: {err}", canonical.display()))?;
    Ok(MuseGlimmerDecodedVideo {
        pairs,
        height,
        width,
    })
}

/// Move decoded frames into their pairs, cloning a frame only when a later
/// pair still needs it. A clip that decoded fewer frames than the probe
/// promised is refused rather than paired with missing frames.
pub(crate) fn assemble_pairs(
    frames: Vec<DynamicImage>,
    frame_indices: &[usize],
    pairs: &[MuseGlimmerVideoPair],
) -> Result<Vec<(DynamicImage, DynamicImage, String)>> {
    if frames.len() != frame_indices.len() {
        bail!(
            "decoded {} frame(s) for {} sampled index(es)",
            frames.len(),
            frame_indices.len()
        );
    }
    let slot = |index: usize| {
        frame_indices
            .binary_search(&index)
            .map_err(|_| anyhow!("the clip ended before frame {index}"))
    };
    let mut uses = vec![0usize; frames.len()];
    for pair in pairs {
        uses[slot(pair.first)?] += 1;
        uses[slot(pair.second)?] += 1;
    }
    let mut frames: Vec<Option<DynamicImage>> = frames.into_iter().map(Some).collect();
    let mut take = |index: usize| -> Result<DynamicImage> {
        let at = slot(index)?;
        uses[at] -= 1;
        let frame = if uses[at] == 0 {
            frames[at].take()
        } else {
            frames[at].clone()
        };
        frame.ok_or_else(|| anyhow!("frame {index} was consumed twice"))
    };
    pairs
        .iter()
        .map(|pair| {
            Ok((
                take(pair.first)?,
                take(pair.second)?,
                pair.timestamp.clone(),
            ))
        })
        .collect()
}

#[cfg(test)]
#[path = "muse_glimmer_video_tests.rs"]
mod tests;
