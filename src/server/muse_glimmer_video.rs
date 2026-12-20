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

use crate::multimodal::muse_glimmer_video_runtime::{
    MuseGlimmerDecodedVideo, prepare_muse_glimmer_media_embeddings,
};
use crate::multimodal::video;
use crate::server::media::ResolvedVideo;
use crate::tokenizer::MlxcelTokenizer;
use crate::vision::MuseGlimmerVlmModel;
use crate::vision::merge::InputEmbeddings;
use crate::vision::processors::muse_glimmer_video::{
    MAX_MEDIA_BYTES, MAX_MEDIA_PER_PROMPT, MuseGlimmerVideoProcessor,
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

    let clips = videos
        .iter()
        .map(|resolved| decode_clip(processor, resolved))
        .collect::<Result<Vec<_>>>()?;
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

fn decode_clip(
    processor: &MuseGlimmerVideoProcessor,
    resolved: &ResolvedVideo,
) -> Result<MuseGlimmerDecodedVideo> {
    let canonical = resolved.source.canonical_path().to_path_buf();
    let mut plan: Option<(Vec<usize>, usize, f64)> = None;
    let sampled = video::load_video_source_frames_at_controlled(
        &resolved.source,
        &video::VideoLimits::from_env(),
        video::DecodeControl::new(
            &crate::server::media::request_video_decode_budget(),
            video::FramePixelTarget::NONE,
        ),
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
    if sampled.frames.len() != sampled.frame_indices.len() || sampled.frames.is_empty() {
        bail!(
            "Muse Glimmer video {} decoded no frames",
            canonical.display()
        );
    }
    let frame = |index: usize| {
        sampled
            .frame_indices
            .iter()
            .position(|&i| i == index)
            .map(|at| &sampled.frames[at])
            .ok_or_else(|| {
                anyhow!(
                    "Muse Glimmer video {} ended before frame {index}",
                    canonical.display()
                )
            })
    };
    let first = &sampled.frames[0];
    let (height, width) = processor.frame_size(first.height(), first.width());
    let pairs = MuseGlimmerVideoProcessor::pairs(&indices, total, duration)
        .into_iter()
        .map(|pair| {
            Ok((
                frame(pair.first)?.clone(),
                frame(pair.second)?.clone(),
                pair.timestamp,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(MuseGlimmerDecodedVideo {
        pairs,
        height,
        width,
    })
}
