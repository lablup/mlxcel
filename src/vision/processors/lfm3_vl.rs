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

//! LFM3-VL image and pre-sampled video processor.
//!
//! Images reuse the Qwen smart resize / normalize path ([`Qwen2VLProcessor`])
//! with LFM3's pixel bounds and bicubic resampling. Both images and videos are
//! flattened into the LFM3 patch order, which differs from the Qwen order: each
//! row is `channels * temporal_patch_size * patch_size^2` wide with the
//! channel axis slowest, and a still image is duplicated along the temporal
//! axis into a single patch row.
//!
//! Video frame selection follows the reference's own rule rather than the
//! shared [`FrameSamplingPolicy`]: `count = int(total / source_fps *
//! target_fps)`, clamped to `[min_frames, min(max_frames, total)]`, with source
//! indices `linspace(0, total - 1, count).round()`. An odd sampled count is
//! padded by repeating the last frame, not dropped.
//!
//! Used by: `vision::lfm3_vl::Lfm3VlModel`, `loading::load_lfm3_vl`.

use image::DynamicImage;
use image::imageops::FilterType;
use mlxcel_core::{MlxArray, UniquePtr};

use super::qwen2_vl::Qwen2VLProcessor;

/// Default target frame rate of the released LFM3-VL video processor sidecar.
pub const DEFAULT_VIDEO_FPS: f64 = 2.0;
/// Default sampling floor (`min_frames`) of the released sidecar.
pub const DEFAULT_VIDEO_MIN_FRAMES: usize = 4;
/// Default sampling cap (`max_frames`) of the released sidecar.
pub const DEFAULT_VIDEO_MAX_FRAMES: usize = 768;

/// LFM3-VL video preprocessing bounds parsed from `processor_config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lfm3VlVideoConfig {
    pub fps: f64,
    pub min_frames: usize,
    pub max_frames: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
}

impl Default for Lfm3VlVideoConfig {
    fn default() -> Self {
        Self {
            fps: DEFAULT_VIDEO_FPS,
            min_frames: DEFAULT_VIDEO_MIN_FRAMES,
            max_frames: DEFAULT_VIDEO_MAX_FRAMES,
            min_pixels: 4096,
            max_pixels: 25_165_824,
        }
    }
}

impl Lfm3VlVideoConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err("LFM3-VL video `fps` must be finite and positive".into());
        }
        if self.min_frames == 0 {
            return Err("LFM3-VL video `min_frames` must be positive".into());
        }
        if self.max_frames < self.min_frames {
            return Err(format!(
                "LFM3-VL video requires min_frames <= max_frames, got {}..={}",
                self.min_frames, self.max_frames
            ));
        }
        if self.min_pixels == 0 || self.max_pixels < self.min_pixels {
            return Err(format!(
                "LFM3-VL video requires positive min_pixels <= max_pixels, got {}..={}",
                self.min_pixels, self.max_pixels
            ));
        }
        Ok(())
    }
}

/// Source frame indices for one clip under the reference sampling rule.
///
/// `count = int(total / source_fps * target_fps)`, clamped to
/// `[min_frames, min(max_frames, total)]`, then `linspace(0, total - 1,
/// count).round()` with Python's ties-to-even rounding. At least two frames
/// must remain, because the patchifier's temporal slot folds two frames into
/// one row.
pub fn sample_frame_indices(
    total_frames: usize,
    source_fps: f64,
    target_fps: f64,
    min_frames: usize,
    max_frames: usize,
) -> Result<Vec<usize>, String> {
    if total_frames < 2 {
        return Err(format!(
            "LFM3-VL video requires at least 2 frames, got {total_frames}"
        ));
    }
    if !source_fps.is_finite() || source_fps <= 0.0 {
        return Err("LFM3-VL video source fps must be finite and positive".into());
    }
    if !target_fps.is_finite() || target_fps <= 0.0 {
        return Err("LFM3-VL video target fps must be finite and positive".into());
    }
    if min_frames == 0 {
        return Err("LFM3-VL video min_frames must be positive".into());
    }
    let upper = max_frames.min(total_frames).max(1);
    let raw = (total_frames as f64 / source_fps * target_fps) as usize;
    let count = raw.max(min_frames).min(upper);
    let count = count.min(total_frames).max(1);
    Ok(linspace_indices(total_frames, count))
}

fn linspace_indices(total_frames: usize, count: usize) -> Vec<usize> {
    if count <= 1 {
        return vec![0];
    }
    let last = (total_frames - 1) as f64;
    (0..count)
        .map(|i| {
            let value = i as f64 * last / (count - 1) as f64;
            value.round_ties_even() as usize
        })
        .collect()
}

/// How one temporal group's timestamp is derived from its first and last
/// source frame indices.
///
/// The two released processors differ only in the arithmetic: LFM3-VL divides
/// each index by the frame rate before averaging, while the LFM3-Omni reference
/// divides the index sum once. Mathematically the same value, but the two
/// orderings round differently at a one-decimal boundary (for example indices
/// `[1, 2]` at 10 fps: LFM3-VL yields `0.2`, LFM3-Omni `0.1`). Keeping the rule
/// as a parameter of one implementation means a new family selects a rule
/// instead of copying the loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GroupSecondsRule {
    /// `(first / fps + last / fps) / 2` (LFM3-VL, the Qwen3-VL family).
    #[default]
    PerFrame,
    /// `(first + last) / (2 * fps)` (LFM3-Omni).
    IndexSum,
}

impl GroupSecondsRule {
    /// Per-temporal-group timestamps in seconds for the padded index groups.
    #[must_use]
    pub fn timestamps(self, indices: &[usize], fps: f64, temporal_patch_size: usize) -> Vec<f64> {
        let mut padded = indices.to_vec();
        if temporal_patch_size > 0 {
            let remainder = padded.len() % temporal_patch_size;
            if remainder != 0 {
                let last = padded.last().copied().unwrap_or(0);
                padded.extend(std::iter::repeat_n(last, temporal_patch_size - remainder));
            }
        }
        padded
            .chunks(temporal_patch_size.max(1))
            .map(|group| {
                let first = *group.first().unwrap_or(&0) as f64;
                let last = *group.last().unwrap_or(&0) as f64;
                match self {
                    Self::PerFrame => (first / fps + last / fps) / 2.0,
                    Self::IndexSum => (first + last) / (2.0 * fps),
                }
            })
            .collect()
    }
}

/// Per-temporal-group timestamp in seconds: `(first / fps + last / fps) / 2`.
///
/// `indices` are the sampled source indices; they are padded to a multiple of
/// `temporal_patch_size` by repeating the last index, exactly as the frames are
/// padded by repeating the last frame.
pub fn group_seconds(indices: &[usize], fps: f64, temporal_patch_size: usize) -> Vec<f64> {
    GroupSecondsRule::PerFrame.timestamps(indices, fps, temporal_patch_size)
}

/// Same as [`group_seconds`] under an explicit [`GroupSecondsRule`].
#[must_use]
pub fn group_seconds_with_rule(
    indices: &[usize],
    fps: f64,
    temporal_patch_size: usize,
    rule: GroupSecondsRule,
) -> Vec<f64> {
    rule.timestamps(indices, fps, temporal_patch_size)
}

/// Resolve the target `(height, width)` of one video clip.
///
/// Mirrors `Lfm3VlVideoProcessor._process_one`: upscale a sub-`factor` edge,
/// reject an aspect ratio above 200, round both edges to `factor`, then shrink
/// by `sqrt(t * h * w / max_pixels)` or grow by `sqrt(min_pixels / (t * h *
/// w))` when the rounded grid falls outside the pixel budget.
#[allow(clippy::too_many_arguments)]
pub fn video_target_size(
    frames: usize,
    height: u32,
    width: u32,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(u32, u32), String> {
    if frames == 0 || height == 0 || width == 0 {
        return Err("LFM3-VL video frame dimensions must be positive".into());
    }
    let factor = patch_size.max(1) * merge_size.max(1);
    let factor_f = factor as f64;
    let (mut h, mut w) = (height as f64, width as f64);
    if h.min(w) < factor_f {
        let scale = factor_f / h.min(w);
        h = (h * scale).trunc();
        w = (w * scale).trunc();
    }
    if h.max(w) / h.min(w) > 200.0 {
        return Err(format!(
            "LFM3-VL video aspect ratio {} exceeds 200",
            h.max(w) / h.min(w)
        ));
    }
    let round_to = |edge: f64| (edge / factor_f).round_ties_even() as u32 * factor as u32;
    let mut target_h = round_to(h);
    let mut target_w = round_to(w);
    let t = frames.max(1) as f64;
    let temporal = temporal_patch_size.max(1) as f64;
    let rounded_t = (t / temporal).round_ties_even() * temporal;
    let area = rounded_t * target_h as f64 * target_w as f64;
    if area > max_pixels as f64 {
        let beta = (t * h * w / max_pixels as f64).sqrt();
        target_h = ((h / beta / factor_f).floor().max(1.0) as u32).max(1) * factor as u32;
        target_w = ((w / beta / factor_f).floor().max(1.0) as u32).max(1) * factor as u32;
    } else if area < min_pixels as f64 {
        let beta = (min_pixels as f64 / (t * h * w)).sqrt();
        target_h = (h * beta / factor_f).ceil().max(1.0) as u32 * factor as u32;
        target_w = (w * beta / factor_f).ceil().max(1.0) as u32 * factor as u32;
    }
    Ok((target_h.max(factor as u32), target_w.max(factor as u32)))
}

/// Flatten normalized `[3 * h * w]` frames into LFM3 patch rows.
///
/// Row order is `(temporal group, merge-block row, merge-block column, inner
/// row, inner column)`; each row is `(channel, temporal slot, patch row, patch
/// column)` with the channel axis slowest, matching the checkpoint's
/// `transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)`.
#[allow(clippy::too_many_arguments)]
fn push_patch_rows(
    out: &mut Vec<f32>,
    frames: &[Vec<f32>],
    target_h: u32,
    target_w: u32,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
    in_channels: usize,
) {
    let h_patches = target_h as usize / patch_size;
    let w_patches = target_w as usize / patch_size;
    for block_y in 0..h_patches / merge_size {
        for block_x in 0..w_patches / merge_size {
            for inner_y in 0..merge_size {
                for inner_x in 0..merge_size {
                    let y_start = (block_y * merge_size + inner_y) * patch_size;
                    let x_start = (block_x * merge_size + inner_x) * patch_size;
                    for c in 0..in_channels {
                        for frame in frames.iter().take(temporal_patch_size) {
                            for dy in 0..patch_size {
                                for dx in 0..patch_size {
                                    out.push(
                                        frame[c * target_h as usize * target_w as usize
                                            + (y_start + dy) * target_w as usize
                                            + x_start
                                            + dx],
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// LFM3-VL image and video processor.
pub struct Lfm3VlProcessor {
    image: Qwen2VLProcessor,
    video: Lfm3VlVideoConfig,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
}

impl Lfm3VlProcessor {
    #[must_use]
    pub fn new(
        patch_size: usize,
        temporal_patch_size: usize,
        merge_size: usize,
        image_min_pixels: usize,
        image_max_pixels: usize,
        video: Lfm3VlVideoConfig,
    ) -> Self {
        // LFM3-VL normalizes with the 0.5 / 0.5 mean and standard deviation and
        // resamples with bicubic (PIL `BICUBIC` == `image`'s Catmull-Rom).
        let image = Qwen2VLProcessor::new_with_norm(
            patch_size,
            temporal_patch_size,
            merge_size,
            [0.5; 3],
            [0.5; 3],
        )
        .with_pixel_bounds(image_min_pixels, image_max_pixels)
        .with_resize_filter(FilterType::CatmullRom);
        Self {
            image,
            video,
            patch_size,
            temporal_patch_size,
            merge_size,
        }
    }

    #[must_use]
    pub fn video_config(&self) -> Lfm3VlVideoConfig {
        self.video
    }

    /// The `(height, width)` every frame of a `frames`-frame clip of
    /// `height x width` is resized to ([`video_target_size`] with this
    /// processor's settings).
    pub fn video_target_size(
        &self,
        frames: usize,
        height: u32,
        width: u32,
    ) -> Result<(u32, u32), String> {
        video_target_size(
            frames,
            height,
            width,
            self.patch_size,
            self.temporal_patch_size,
            self.merge_size,
            self.video.min_pixels,
            self.video.max_pixels,
        )
    }

    #[must_use]
    pub fn temporal_patch_size(&self) -> usize {
        self.temporal_patch_size
    }

    /// Source indices for an explicit `--video-num-frames` request, clamped to
    /// the clip and the configured bounds.
    pub fn sampled_indices_for_count(
        total_frames: usize,
        count: usize,
        min_frames: usize,
        max_frames: usize,
    ) -> Result<Vec<usize>, String> {
        if total_frames < 2 {
            return Err(format!(
                "LFM3-VL video requires at least 2 frames, got {total_frames}"
            ));
        }
        let upper = max_frames.min(total_frames).max(1);
        let count = count.max(min_frames).min(upper).min(total_frames).max(1);
        Ok(linspace_indices(total_frames, count))
    }

    /// Preprocess images to `([sum(h*w), patch_dim], image_grid_thw)`.
    ///
    /// Each still image becomes one spatial grid with `grid_t = 1`; its frame
    /// is duplicated along the temporal axis into the patch row, so the row
    /// count is `h * w` and the feature width is
    /// `in_channels * temporal_patch_size * patch_size^2`.
    pub fn preprocess_images(
        &self,
        images: &[DynamicImage],
    ) -> Result<(UniquePtr<MlxArray>, Vec<(i32, i32, i32)>), String> {
        let in_channels = 3usize;
        let patch_dim = in_channels * self.temporal_patch_size * self.patch_size * self.patch_size;
        let mut values: Vec<f32> = Vec::new();
        let mut grid_thw = Vec::with_capacity(images.len());
        for image in images {
            let (height, width) = (image.height().max(1), image.width().max(1));
            let aspect = f64::from(height.max(width)) / f64::from(height.min(width));
            if aspect > 200.0 {
                return Err(format!("LFM3-VL image aspect ratio {aspect} exceeds 200"));
            }
            let (target_h, target_w) = self.image.smart_resize(height, width);
            let normalized = self
                .image
                .normalize_resized_frame(image, target_h, target_w);
            let frames = vec![normalized; self.temporal_patch_size];
            push_patch_rows(
                &mut values,
                &frames,
                target_h,
                target_w,
                self.patch_size,
                self.temporal_patch_size,
                self.merge_size,
                in_channels,
            );
            grid_thw.push((
                1,
                (target_h as usize / self.patch_size) as i32,
                (target_w as usize / self.patch_size) as i32,
            ));
        }
        let rows = grid_thw
            .iter()
            .map(|&(t, h, w)| (t * h * w) as usize)
            .sum::<usize>();
        Ok((
            mlxcel_core::from_slice_f32(&values, &[rows as i32, patch_dim as i32]),
            grid_thw,
        ))
    }

    /// Preprocess pre-sampled frames to `([sum(t*h*w), patch_dim],
    /// video_grid_thw)`.
    ///
    /// `videos[i]` holds the frames already selected by
    /// [`sample_frame_indices`]; an odd count is padded by repeating the last
    /// frame before flattening.
    pub fn preprocess_videos(
        &self,
        videos: &[Vec<DynamicImage>],
    ) -> Result<(UniquePtr<MlxArray>, Vec<(i32, i32, i32)>), String> {
        let in_channels = 3usize;
        let patch_dim = in_channels * self.temporal_patch_size * self.patch_size * self.patch_size;
        let mut values: Vec<f32> = Vec::new();
        let mut grid_thw = Vec::with_capacity(videos.len());
        for (index, frames) in videos.iter().enumerate() {
            let Some(first) = frames.first() else {
                return Err(format!("LFM3-VL video {index} contains no decoded frames"));
            };
            let t = frames.len();
            if t < self.temporal_patch_size {
                return Err(format!(
                    "LFM3-VL video requires at least {} frames, got {t}",
                    self.temporal_patch_size
                ));
            }
            let (target_h, target_w) =
                self.video_target_size(t, first.height().max(1), first.width().max(1))?;
            let mut normalized = frames
                .iter()
                .map(|frame| {
                    self.image
                        .normalize_resized_frame(frame, target_h, target_w)
                })
                .collect::<Vec<_>>();
            let remainder = normalized.len() % self.temporal_patch_size;
            if remainder != 0 {
                let last = normalized
                    .last()
                    .cloned()
                    .ok_or_else(|| format!("LFM3-VL video {index} has no frames"))?;
                normalized.extend(std::iter::repeat_n(
                    last,
                    self.temporal_patch_size - remainder,
                ));
            }
            let grid_t = normalized.len() / self.temporal_patch_size;
            for group in 0..grid_t {
                let start = group * self.temporal_patch_size;
                push_patch_rows(
                    &mut values,
                    &normalized[start..start + self.temporal_patch_size],
                    target_h,
                    target_w,
                    self.patch_size,
                    self.temporal_patch_size,
                    self.merge_size,
                    in_channels,
                );
            }
            grid_thw.push((
                grid_t as i32,
                (target_h as usize / self.patch_size) as i32,
                (target_w as usize / self.patch_size) as i32,
            ));
        }
        let rows = grid_thw
            .iter()
            .map(|&(t, h, w)| (t * h * w) as usize)
            .sum::<usize>();
        Ok((
            mlxcel_core::from_slice_f32(&values, &[rows as i32, patch_dim as i32]),
            grid_thw,
        ))
    }
}

#[cfg(test)]
#[path = "lfm3_vl_tests.rs"]
mod tests;
