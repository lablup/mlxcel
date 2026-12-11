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

//! Server video decode under the request-wide decoded-frame budget (#3879).
//!
//! Every native-video family in the model worker decodes its clips through one
//! of the helpers here, each of which takes the request's
//! [`VideoDecodeBudget`] (from [`super::media::request_video_decode_budget`])
//! and the family's [`FramePixelTarget`]. The helpers need no model weights,
//! only the processor settings, so each family's decode path is testable with
//! a synthetic clip.
//!
//! A family's pixel target is its processor's own per-frame (or per-clip)
//! pixel ceiling times [`NATIVE_DECODE_PIXEL_HEADROOM`]. The headroom keeps
//! the downscaled frame above the size the processor resizes to, so the
//! processor still shrinks it from an image of (almost exactly) the source
//! aspect ratio and lands on the same grid it would have reached from the
//! full-size frame.

use anyhow::{Result, anyhow};
use image::DynamicImage;

use crate::multimodal::glm5_next_prompt::Glm5NextClip;
use crate::multimodal::video::{
    self, DecodeControl, FramePixelTarget, SampledVideo, VideoDecodeBudget, VideoFrameKnobs,
};
use crate::server::media::ResolvedVideo;
use crate::vision::processors::glm5_next::Glm5NextProcessor;
use crate::vision::processors::kimi_vl::KimiVLProcessor;
use crate::vision::processors::lfm3_vl::{Lfm3VlProcessor, sample_frame_indices};
use crate::vision::processors::qwen2_vl::Qwen2VLProcessor;

/// Factor by which a family's pixel target exceeds its processor's ceiling.
pub(crate) const NATIVE_DECODE_PIXEL_HEADROOM: u64 = 2;

pub(crate) const FFMPEG_MISSING_MESSAGE: &str = "Video input requires `ffmpeg` on PATH. Install \
     ffmpeg (e.g. `brew install ffmpeg` on macOS or `apt install ffmpeg` on Linux) and retry.";

fn require_ffmpeg() -> Result<()> {
    if video::ffmpeg_available() {
        Ok(())
    } else {
        Err(anyhow!(FFMPEG_MISSING_MESSAGE))
    }
}

fn headroom(pixels: u64) -> u64 {
    pixels.saturating_mul(NATIVE_DECODE_PIXEL_HEADROOM)
}

fn to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Kimi-VL: MoonViT shrinks a frame whose patch count exceeds
/// `in_token_limit`, so its ceiling is `in_token_limit * patch_size^2` pixels.
pub(crate) fn kimi_vl_pixel_target(processor: &KimiVLProcessor) -> FramePixelTarget {
    let patch = to_u64(processor.patch_size);
    FramePixelTarget::per_frame(headroom(
        to_u64(processor.in_token_limit).saturating_mul(patch.saturating_mul(patch)),
    ))
}

/// Qwen-VL: every frame is resized under the processor's `max_pixels`.
pub(crate) fn qwen_vl_pixel_target(processor: &Qwen2VLProcessor) -> FramePixelTarget {
    let (_, max_pixels) = processor.effective_pixel_bounds();
    FramePixelTarget::per_frame(headroom(to_u64(max_pixels)))
}

/// GLM-5 Next: `smart_resize` holds a clip to `max_video_tokens` tokens of
/// `temporal_patch_size * factor^2` pixels over its temporally aligned frames.
pub(crate) fn glm5_next_pixel_target(processor: &Glm5NextProcessor) -> FramePixelTarget {
    let factor = to_u64(
        processor
            .patch_size
            .saturating_mul(processor.merge_size)
            .saturating_mul(processor.patch_expand_factor),
    );
    let per_token = to_u64(processor.temporal_patch_size).saturating_mul(factor * factor);
    FramePixelTarget::per_clip(
        headroom(to_u64(processor.max_video_tokens).saturating_mul(per_token)),
        processor.temporal_patch_size,
    )
}

/// LFM3-VL and LFM3-Omni: a clip shrinks when `t * h * w` exceeds the video
/// `max_pixels`.
pub(crate) fn lfm3_pixel_target(processor: &Lfm3VlProcessor) -> FramePixelTarget {
    FramePixelTarget::per_clip(
        headroom(to_u64(processor.video_config().max_pixels)),
        processor.temporal_patch_size(),
    )
}

/// Decode every resolved video with the shared knob sampler, honoring the
/// per-video FPS override and otherwise `multimodal::video::DEFAULT_FPS`.
///
/// Every `ResolvedVideo` carries a [`video::VideoSource`] handle; on Unix that
/// is fd-backed, so ffmpeg reads from the open file description the resolver
/// already validated rather than re-opening the canonical path.
///
/// Used by: Gemma 4, Gemma 4 Unified (with and without audio), LLaVA
/// OneVision, and Kimi-VL.
pub(crate) fn decode_request_videos(
    videos: &[ResolvedVideo],
    video_knobs: VideoFrameKnobs,
    budget: &VideoDecodeBudget,
    pixel_target: FramePixelTarget,
) -> Result<Vec<Vec<DynamicImage>>> {
    require_ffmpeg()?;
    let control = DecodeControl::new(budget, pixel_target);
    let mut decoded_videos: Vec<Vec<DynamicImage>> = Vec::with_capacity(videos.len());
    for resolved in videos {
        let fps = resolved.fps.unwrap_or(video::DEFAULT_FPS);
        let frames = video_knobs
            .load_source(&resolved.source, Some(fps), control)
            .map_err(|err| {
                anyhow!(
                    "Failed to load video {:?}: {}",
                    resolved.source.canonical_path(),
                    err
                )
            })?;
        decoded_videos.push(frames);
    }
    tracing::info!(
        "Video request: decoded {} video(s) ({} total frames after sampling)",
        decoded_videos.len(),
        decoded_videos.iter().map(Vec::len).sum::<usize>()
    );
    Ok(decoded_videos)
}

/// Decode Qwen-VL clips with the processor's sampling policy, keeping frame
/// indices for the temporal positions.
pub(crate) fn decode_qwen_vl_videos(
    processor: &Qwen2VLProcessor,
    videos: &[ResolvedVideo],
    video_knobs: VideoFrameKnobs,
    budget: &VideoDecodeBudget,
) -> Result<Vec<SampledVideo>> {
    require_ffmpeg()?;
    let policy = video_knobs.apply_to(processor.video_sampling_policy());
    let limits = video::VideoLimits::from_env();
    let control = DecodeControl::new(budget, qwen_vl_pixel_target(processor));
    videos
        .iter()
        .map(|resolved| {
            let fps = resolved.fps.unwrap_or(processor.video_default_fps);
            video::load_video_source_sampled_controlled(
                &resolved.source,
                Some(fps),
                video_knobs.num_frames,
                policy,
                &limits,
                control,
            )
            .map_err(|err| {
                anyhow!(
                    "Failed to load Qwen-VL video {:?}: {}",
                    resolved.source.canonical_path(),
                    err
                )
            })
        })
        .collect()
}

/// Decode GLM-5 Next clips with the reference frame picker
/// ([`Glm5NextProcessor::sample_video_frame_indices`]), or the shared
/// exact-count sampler under `--video-num-frames`, and attach each frame's
/// source timestamp.
pub(crate) fn decode_glm5_next_clips(
    processor: &Glm5NextProcessor,
    videos: &[ResolvedVideo],
    video_knobs: VideoFrameKnobs,
    budget: &VideoDecodeBudget,
) -> Result<Vec<Glm5NextClip>> {
    require_ffmpeg()?;
    let policy = video_knobs.apply_to(processor.video_sampling_policy());
    let limits = video::VideoLimits::from_env();
    let control = DecodeControl::new(budget, glm5_next_pixel_target(processor));
    let mut clips = Vec::with_capacity(videos.len());
    for resolved in videos {
        let fps = resolved.fps.unwrap_or(processor.video_fps);
        let sampled = match video_knobs.num_frames {
            Some(count) => video::load_video_source_sampled_controlled(
                &resolved.source,
                Some(fps),
                Some(count),
                policy,
                &limits,
                control,
            ),
            None => {
                let canonical = resolved.source.canonical_path().to_path_buf();
                video::load_video_source_frames_at_controlled(
                    &resolved.source,
                    &limits,
                    control,
                    |total, source_fps| {
                        processor
                            .sample_video_frame_indices(total, source_fps, fps, policy.min_frames)
                            .map_err(|message| video::VideoError::Extract {
                                path: canonical.clone(),
                                message,
                            })
                    },
                )
            }
        }
        .map_err(|err| {
            anyhow!(
                "Failed to load GLM-5 Next video {:?}: {}",
                resolved.source.canonical_path(),
                err
            )
        })?;
        let source_fps = if sampled.source_fps.is_finite() && sampled.source_fps > 0.0 {
            sampled.source_fps
        } else {
            fps
        };
        let frame_times = sampled
            .frame_indices
            .iter()
            .map(|&i| i as f64 / source_fps)
            .collect();
        clips.push(Glm5NextClip {
            frames: sampled.frames,
            frame_times,
        });
    }
    Ok(clips)
}

/// Decode LFM3-VL / LFM3-Omni clips with the reference count rule
/// (`int(total / source_fps * target_fps)`), or an exact count under
/// `--video-num-frames`. `family` names the model in load errors.
pub(crate) fn decode_lfm3_clips(
    processor: &Lfm3VlProcessor,
    videos: &[ResolvedVideo],
    video_knobs: VideoFrameKnobs,
    budget: &VideoDecodeBudget,
    family: &str,
) -> Result<Vec<SampledVideo>> {
    require_ffmpeg()?;
    let config = processor.video_config();
    let limits = video::VideoLimits::from_env();
    let control = DecodeControl::new(budget, lfm3_pixel_target(processor));
    let min_frames = video_knobs
        .min_frames
        .unwrap_or(config.min_frames)
        .max(config.min_frames);
    let count_override = video_knobs.num_frames;
    let mut sampled = Vec::with_capacity(videos.len());
    for resolved in videos {
        let target_fps = resolved.fps.unwrap_or(config.fps);
        let canonical = resolved.source.canonical_path().to_path_buf();
        let sampler = |total: usize, source_fps: f64| {
            let result = match count_override {
                Some(count) => Lfm3VlProcessor::sampled_indices_for_count(
                    total,
                    count,
                    min_frames,
                    config.max_frames,
                ),
                None => sample_frame_indices(
                    total,
                    source_fps,
                    target_fps,
                    min_frames,
                    config.max_frames,
                ),
            };
            result.map_err(|message| video::VideoError::Extract {
                path: canonical.clone(),
                message,
            })
        };
        let clip = video::load_video_source_frames_at_controlled(
            &resolved.source,
            &limits,
            control,
            sampler,
        )
        .map_err(|err| {
            anyhow!(
                "Failed to load {family} video {:?}: {}",
                resolved.source.canonical_path(),
                err
            )
        })?;
        sampled.push(clip);
    }
    Ok(sampled)
}

#[cfg(test)]
#[path = "video_decode_tests.rs"]
mod tests;
