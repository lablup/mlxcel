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

//! Muse Glimmer 1.5 video preprocessing (issue #4131).
//!
//! Follows the ExecuTorch reference at 3c0b0e2a0c
//! (`runtime/engine/muse_glimmer_video_sampling.h`, `vision/preprocess.h`,
//! `vision/precompute.py`, `runtime/prompt_preparation.cpp`):
//!
//! - A clip of `n` frames lasting `d` seconds takes
//!   `max(2, floor(min(num_frames, n, d * fps) / 2) * 2)` samples at source
//!   indices `k * (n - 1) / (samples - 1)`, paired in order. Each pair is
//!   labelled `Time: {t:.1}s` with `t` its first frame's index times `d / n`.
//! - Every pair of a clip shares one grid: the image rule on 56-pixel cells
//!   (`2 * patch * merge`) under `min(max_video_frame_tokens, max_image_tokens
//!   / video_compression_ratio)` cells, one output token per cell.
//! - A pair fills the two temporal slots of the patch kernel (first frame in
//!   slot 0); the tower output is averaged over each 2x2 patch block before
//!   the usual 2x2 pixel shuffle, so `video_compression_ratio` is 4.
//! - Request budgets: 20 MiB of encoded media, at most 8 images and 8 videos,
//!   16 Mi resized pixels for still images, and 96 Mi resized pixels for
//!   images and every sampled video frame together. A clip may not exceed
//!   18,000 source frames.

use std::path::Path;

use image::DynamicImage;
use image::imageops::FilterType;
use serde::Deserialize;

use super::muse_glimmer::{MuseGlimmerImageProcessor, smart_resize};

/// Encoded image and video bytes per prompt.
pub const MAX_MEDIA_BYTES: u64 = 20 * 1024 * 1024;
/// Images, and separately videos, per prompt.
pub const MAX_MEDIA_PER_PROMPT: usize = 8;
/// Resized still-image pixels per prompt.
pub const MAX_IMAGE_PIXELS: u64 = 16 * 1024 * 1024;
/// Resized image plus sampled video-frame pixels per prompt with video.
pub const MAX_VIDEO_PIXELS: u64 = 96 * 1024 * 1024;
/// Source frames one clip may hold.
pub const MAX_SOURCE_FRAMES: usize = 18_000;

const TIMESTAMP_PREFIX: &str = "Time: ";

/// The `video_processor` block of `processor_config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerVideoProcessor {
    pub fps: f64,
    pub num_frames: usize,
    pub max_frame_tokens: usize,
    pub compression_ratio: usize,
    /// Pixel cell of one output token: `2 * patch_size * merge_size`.
    pub cell: usize,
    pub patch_size: usize,
    pub image_max_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    video_processor: Option<RawVideoProcessor>,
}

#[derive(Debug, Deserialize)]
struct RawVideoProcessor {
    fps: Option<f64>,
    num_frames: Option<usize>,
    max_video_frame_tokens: Option<usize>,
    video_compression_ratio: Option<usize>,
    patch_size: Option<usize>,
    merge_size: Option<usize>,
    temporal_patch_size: Option<usize>,
}

/// One sampled pair of a clip: source frame indices and the timestamp label.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerVideoPair {
    pub first: usize,
    pub second: usize,
    pub timestamp: String,
}

impl MuseGlimmerVideoProcessor {
    /// The checkpoint's video processor, or `None` when its
    /// `processor_config.json` declares none (Glimmer 1.0). A declared one
    /// this runtime does not reproduce is an error.
    pub fn from_model_dir(
        model_path: &Path,
        image: &MuseGlimmerImageProcessor,
    ) -> Result<Option<Self>, String> {
        let path = model_path.join("processor_config.json");
        if !path.exists() {
            return Ok(None);
        }
        let raw = mlxcel_core::weights::read_regular_file_bounded(
            &path,
            mlxcel_core::weights::MAX_CONFIG_JSON_BYTES,
        )
        .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        let parsed: RawConfig = serde_json::from_str(&raw)
            .map_err(|e| format!("Failed to parse processor_config.json: {e}"))?;
        let Some(video) = parsed.video_processor else {
            return Ok(None);
        };
        Self::from_raw(video, image).map(Some)
    }

    fn from_raw(raw: RawVideoProcessor, image: &MuseGlimmerImageProcessor) -> Result<Self, String> {
        let patch_size = raw.patch_size.unwrap_or(image.patch_size);
        let merge = raw.merge_size.unwrap_or(image.merge_size);
        let temporal = raw.temporal_patch_size.unwrap_or(image.temporal_patch_size);
        let compression_ratio = raw.video_compression_ratio.unwrap_or(4);
        if patch_size != image.patch_size || merge != 2 || temporal != 2 || compression_ratio != 4 {
            return Err(format!(
                "Muse Glimmer video supports the 1.5 layout (patch {}, merge 2, temporal 2, \
                 compression 4); processor_config.json declares patch {patch_size}, merge \
                 {merge}, temporal {temporal}, compression {compression_ratio}",
                image.patch_size
            ));
        }
        let fps = raw.fps.unwrap_or(2.0);
        let num_frames = raw.num_frames.unwrap_or(600);
        let max_frame_tokens = raw.max_video_frame_tokens.unwrap_or(256);
        if !(fps.is_finite() && fps > 0.0) || num_frames < 2 || max_frame_tokens == 0 {
            return Err(format!(
                "Muse Glimmer video processor needs fps > 0, num_frames >= 2 and \
                 max_video_frame_tokens > 0; got {fps}, {num_frames}, {max_frame_tokens}"
            ));
        }
        Ok(Self {
            fps,
            num_frames,
            max_frame_tokens,
            compression_ratio,
            cell: 2 * patch_size * merge,
            patch_size,
            image_max_tokens: image.max_image_tokens,
        })
    }

    /// Output tokens a pair may use: `min(max_video_frame_tokens,
    /// max_image_tokens / video_compression_ratio)`.
    pub fn max_pair_tokens(&self) -> usize {
        self.max_frame_tokens
            .min(self.image_max_tokens / self.compression_ratio)
            .max(1)
    }

    /// The `(height, width)` every pair of a `width x height` clip resizes to.
    pub fn frame_size(&self, height: u32, width: u32) -> (u32, u32) {
        smart_resize(height, width, self.cell as u32, self.max_pair_tokens())
    }

    /// Output tokens of one pair at `frame_size`.
    pub fn pair_tokens(&self, frame_height: u32, frame_width: u32) -> usize {
        (frame_height as usize / self.cell) * (frame_width as usize / self.cell)
    }

    /// Source frame indices to decode for a clip of `frame_count` frames and
    /// `duration` seconds, in order; consecutive entries form the pairs.
    pub fn sample_indices(&self, frame_count: usize, duration: f64) -> Result<Vec<usize>, String> {
        if frame_count == 0 || !(duration.is_finite() && duration > 0.0) {
            return Err(format!(
                "Muse Glimmer video needs a clip with frames and a positive duration; got \
                 {frame_count} frame(s) over {duration} s"
            ));
        }
        if frame_count > MAX_SOURCE_FRAMES {
            return Err(format!(
                "Muse Glimmer video clips may hold at most {MAX_SOURCE_FRAMES} source frames; \
                 this one has {frame_count}. Trim the clip or re-encode it at a lower frame rate"
            ));
        }
        let wanted = (self.num_frames as f64)
            .min(frame_count as f64)
            .min(duration * self.fps);
        let samples = ((wanted as usize) / 2 * 2).max(2);
        Ok((0..samples)
            .map(|k| k * (frame_count - 1) / (samples - 1))
            .collect())
    }

    /// The pairs of `indices` (from [`Self::sample_indices`]) with their labels.
    pub fn pairs(
        indices: &[usize],
        frame_count: usize,
        duration: f64,
    ) -> Vec<MuseGlimmerVideoPair> {
        indices
            .chunks(2)
            .map(|pair| {
                let first = pair[0];
                let seconds = first as f64 * duration / frame_count as f64;
                MuseGlimmerVideoPair {
                    first,
                    second: pair.get(1).copied().unwrap_or(first),
                    timestamp: format!("{TIMESTAMP_PREFIX}{seconds:.1}s"),
                }
            })
            .collect()
    }

    /// One pair's `[patches, 2 * 3 * patch * patch]` rows at `(height,
    /// width)`: both frames resized with Lanczos, normalized with `mean = std
    /// = 0.5`, the first frame in temporal slot 0 and the second in slot 1.
    pub fn pair_pixel_values(
        &self,
        image: &MuseGlimmerImageProcessor,
        first: &DynamicImage,
        second: &DynamicImage,
        height: u32,
        width: u32,
    ) -> Vec<f32> {
        let planes = [first, second].map(|frame| {
            let rgb = if frame.width() == width && frame.height() == height {
                frame.to_rgb8()
            } else {
                frame
                    .resize_exact(width, height, FilterType::Lanczos3)
                    .to_rgb8()
            };
            let (h, w) = (height as usize, width as usize);
            let mut chw = vec![0f32; 3 * h * w];
            for (x, y, pixel) in rgb.enumerate_pixels() {
                for c in 0..3 {
                    let value = f32::from(pixel[c]) * image.rescale_factor;
                    chw[c * h * w + y as usize * w + x as usize] =
                        (value - image.mean[c]) / image.std[c];
                }
            }
            chw
        });
        let (h, w, p) = (height as usize, width as usize, self.patch_size);
        let mut rows = Vec::with_capacity(2 * 3 * h * w);
        for py in 0..h / p {
            for px in 0..w / p {
                for plane in &planes {
                    for c in 0..3 {
                        for dy in 0..p {
                            let start = c * h * w + (py * p + dy) * w + px * p;
                            rows.extend_from_slice(&plane[start..start + p]);
                        }
                    }
                }
            }
        }
        rows
    }
}

/// Whether the checkpoint at `model_path` declares the Glimmer 1.5 video
/// processor. An unreadable or invalid one is not video-capable.
pub fn muse_glimmer_supports_video(model_path: &Path) -> bool {
    // The checkpoint's own image processor, as the loader uses it.
    let Ok(image) = MuseGlimmerImageProcessor::from_model_dir(model_path, &Default::default())
    else {
        return false;
    };
    matches!(
        MuseGlimmerVideoProcessor::from_model_dir(model_path, &image),
        Ok(Some(_))
    )
}

#[cfg(test)]
#[path = "muse_glimmer_video_tests.rs"]
mod tests;
