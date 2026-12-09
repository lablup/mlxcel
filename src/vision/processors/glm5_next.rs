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

//! GLM-5 Next image and video processor (issue #2403).
//!
//! Each image (or video clip) is resized, aspect preserved, into a content box
//! and zero-padded on the bottom and right to a canvas that is a multiple of
//! `patch_size * merge_size` (28) and holds at most `max_image_tokens` merged
//! tokens per temporal group (`smart_resize`). Pixels are rescaled by 1/255,
//! normalized with the CLIP mean and std, and flattened as
//! `(t, h/m, w/m, m, m, C, T, p, p)` patches. A still image broadcasts its
//! single frame over the `temporal_patch_size` (2) frames; a clip pads its
//! frame count to even with its last frame.
//!
//! Reference: references/mlx-vlm/mlx_vlm/models/glm5_next/processing.py

use image::DynamicImage;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::Value;

const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
#[allow(clippy::excessive_precision)] // The reference constants, verbatim.
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

/// Processor settings (`preprocessor_config.json` /
/// `video_preprocessor_config.json`).
#[derive(Debug, Clone)]
pub struct Glm5NextProcessor {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub patch_expand_factor: usize,
    pub min_image_tokens: usize,
    pub max_image_tokens: usize,
    pub max_video_tokens: usize,
    pub video_fps: f64,
    pub max_video_frames: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub rescale_factor: f32,
}

impl Default for Glm5NextProcessor {
    fn default() -> Self {
        Self {
            patch_size: 14,
            temporal_patch_size: 2,
            merge_size: 2,
            patch_expand_factor: 1,
            min_image_tokens: 16,
            max_image_tokens: 8000,
            max_video_tokens: 240_000,
            video_fps: 2.0,
            max_video_frames: 2048,
            image_mean: CLIP_MEAN,
            image_std: CLIP_STD,
            rescale_factor: 1.0 / 255.0,
        }
    }
}

/// Patches and grids of one processed batch of media.
pub struct Glm5NextPixels {
    /// `[sum t*h*w, C * T * p * p]` float32.
    pub pixel_values: UniquePtr<MlxArray>,
    /// `(t, h, w)` in patch units, one per image or clip.
    pub grid_thw: Vec<(i32, i32, i32)>,
}

/// Canvas and content box for one image or clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Glm5NextGeometry {
    pub target_h: usize,
    pub target_w: usize,
    pub content_h: usize,
    pub content_w: usize,
}

fn align(value: usize, factor: usize) -> usize {
    value.div_ceil(factor) * factor
}

/// `np.linspace(start, end, count, dtype=int)`: evenly spaced, truncated
/// toward zero, the last entry exactly `end`.
fn linspace_indices(start: usize, end: usize, count: usize) -> Vec<usize> {
    match count {
        0 => Vec::new(),
        1 => vec![start],
        _ => {
            let step = (end as f64 - start as f64) / (count - 1) as f64;
            (0..count)
                .map(|i| {
                    if i == count - 1 {
                        end
                    } else {
                        (i as f64 * step + start as f64) as usize
                    }
                })
                .collect()
        }
    }
}

/// Python `round` (banker's rounding) of a non-negative ratio.
fn round_half_even(x: f64) -> usize {
    let r = x.round();
    let r = if (x - x.trunc() - 0.5).abs() < 1e-12 && (r as i64) % 2 != 0 {
        r - 1.0
    } else {
        r
    };
    r.max(0.0) as usize
}

/// Upstream `smart_resize`: the aligned canvas `(h, w)` under a token budget.
pub fn smart_resize(
    num_frames: usize,
    height: usize,
    width: usize,
    temporal_factor: usize,
    factor: usize,
    min_tokens: usize,
    max_tokens: usize,
) -> Result<(usize, usize), String> {
    if num_frames == 0 || height == 0 || width == 0 || temporal_factor == 0 || factor == 0 {
        return Err("glm5_next smart_resize: dimensions and factors must be positive".to_string());
    }
    if min_tokens == 0 || max_tokens == 0 || min_tokens > max_tokens {
        return Err("glm5_next smart_resize: expected 0 < min_tokens <= max_tokens".to_string());
    }
    let per_token = (temporal_factor * factor * factor) as u128;
    let min_pixels = min_tokens as u128 * per_token;
    let max_pixels = max_tokens as u128 * per_token;
    let aligned_frames = temporal_factor
        .max(round_half_even(num_frames as f64 / temporal_factor as f64) * temporal_factor)
        as u128;

    let mut h = align(height, factor);
    let mut w = align(width, factor);
    let mut pixels = aligned_frames * h as u128 * w as u128;
    if pixels < min_pixels {
        let scale = (min_pixels as f64 / (num_frames as f64 * height as f64 * width as f64)).sqrt();
        h = align(((height as f64 * scale).ceil() as usize).max(1), factor);
        w = align(((width as f64 * scale).ceil() as usize).max(1), factor);
        pixels = aligned_frames * h as u128 * w as u128;
    }
    if pixels > max_pixels {
        let minimum = aligned_frames * (factor * factor) as u128;
        if max_pixels < minimum {
            return Err(format!(
                "glm5_next smart_resize: max pixels {max_pixels} is below the {minimum} one \
                 token per frame needs"
            ));
        }
        let (mut low, mut high) = (1usize, height);
        let mut best = (factor, factor);
        while low <= high {
            let content_h = (low + high) / 2;
            let content_w =
                ((width as f64 * content_h as f64 / height as f64).floor() as usize).max(1);
            let candidate = (align(content_h, factor), align(content_w, factor));
            if aligned_frames * candidate.0 as u128 * candidate.1 as u128 <= max_pixels {
                best = candidate;
                low = content_h + 1;
            } else {
                high = content_h - 1;
            }
        }
        (h, w) = best;
    }
    Ok((h, w))
}

impl Glm5NextProcessor {
    /// Read a checkpoint's processor settings, keeping the defaults for any
    /// field the files omit. `image` is `preprocessor_config.json`, `video`
    /// `video_preprocessor_config.json`.
    pub fn from_configs(image: Option<&Value>, video: Option<&Value>) -> Result<Self, String> {
        let mut p = Self::default();
        let read =
            |v: Option<&Value>, key: &str| v.and_then(|v| v.get(key)).and_then(Value::as_u64);
        if let Some(v) = read(image, "patch_size") {
            p.patch_size = v as usize;
        }
        if let Some(v) = read(image, "temporal_patch_size") {
            p.temporal_patch_size = v as usize;
        }
        if let Some(v) = read(image, "merge_size") {
            p.merge_size = v as usize;
        }
        if let Some(v) = read(image, "patch_expand_factor") {
            p.patch_expand_factor = v as usize;
        }
        if let Some(v) = read(image, "min_image_tokens") {
            p.min_image_tokens = v as usize;
        }
        if let Some(v) = read(image, "max_image_tokens") {
            p.max_image_tokens = v as usize;
        }
        if let Some(v) = read(video, "max_image_tokens") {
            p.max_video_tokens = v as usize;
        }
        if let Some(v) = read(video, "max_frames") {
            p.max_video_frames = v as usize;
        }
        if let Some(v) = video.and_then(|v| v.get("fps")).and_then(Value::as_f64) {
            p.video_fps = v;
        }
        let triple = |key: &str| -> Option<[f32; 3]> {
            let arr = image?.get(key)?.as_array()?;
            if arr.len() != 3 {
                return None;
            }
            Some([
                arr[0].as_f64()? as f32,
                arr[1].as_f64()? as f32,
                arr[2].as_f64()? as f32,
            ])
        };
        if let Some(mean) = triple("image_mean") {
            p.image_mean = mean;
        }
        if let Some(std) = triple("image_std") {
            p.image_std = std;
        }
        if let Some(v) = image
            .and_then(|v| v.get("rescale_factor"))
            .and_then(Value::as_f64)
        {
            p.rescale_factor = v as f32;
        }
        p.validate()?;
        Ok(p)
    }

    fn validate(&self) -> Result<(), String> {
        for (field, value) in [
            ("patch_size", self.patch_size),
            ("temporal_patch_size", self.temporal_patch_size),
            ("merge_size", self.merge_size),
            ("patch_expand_factor", self.patch_expand_factor),
            ("min_image_tokens", self.min_image_tokens),
            ("max_image_tokens", self.max_image_tokens),
        ] {
            if value == 0 {
                return Err(format!("glm5_next processor: `{field}` must be positive"));
            }
        }
        if self.min_image_tokens > self.max_image_tokens {
            return Err(
                "glm5_next processor: `min_image_tokens` exceeds `max_image_tokens`".to_string(),
            );
        }
        if !self.image_std.iter().all(|s| s.is_finite() && *s != 0.0) {
            return Err("glm5_next processor: `image_std` must be finite and nonzero".to_string());
        }
        Ok(())
    }

    fn factor(&self) -> usize {
        self.patch_size * self.merge_size * self.patch_expand_factor
    }

    /// Upstream `_resize_geometry` for `frames` frames of `height x width`.
    pub fn geometry(
        &self,
        frames: usize,
        height: usize,
        width: usize,
        max_tokens: usize,
    ) -> Result<Glm5NextGeometry, String> {
        let factor = self.factor();
        let (target_h, target_w) = smart_resize(
            frames,
            height,
            width,
            self.temporal_patch_size,
            factor,
            self.min_image_tokens,
            max_tokens,
        )?;
        let per_token = self.temporal_patch_size * factor * factor;
        let mut scale = (target_h as f64 / height as f64).min(target_w as f64 / width as f64);
        if frames * height * width >= self.min_image_tokens * per_token {
            scale = scale.min(1.0);
        }
        let content_h = ((height as f64 * scale).floor() as usize).clamp(1, target_h);
        let content_w = ((width as f64 * scale).floor() as usize).clamp(1, target_w);
        Ok(Glm5NextGeometry {
            target_h,
            target_w,
            content_h,
            content_w,
        })
    }

    /// Resize into the content box, pad to the canvas, rescale and normalize.
    /// Returns channel-planar `[3, H, W]` float32.
    ///
    /// The resize is Pillow `BICUBIC`, the reference's PIL resize backend.
    fn frame_planes(&self, image: &DynamicImage, g: &Glm5NextGeometry) -> Result<Vec<f32>, String> {
        let rgb = image.to_rgb8();
        let resized = if (rgb.width() as usize, rgb.height() as usize) == (g.content_w, g.content_h)
        {
            rgb
        } else {
            crate::vision::dense::preprocess::resize_pillow_rgb8(
                &rgb,
                g.content_w as u32,
                g.content_h as u32,
                crate::vision::dense::preprocess::PillowResizeFilter::Bicubic,
            )
            .map_err(|e| format!("glm5_next processor: resize failed: {e:#}"))?
        };
        let (h, w) = (g.target_h, g.target_w);
        let mut out = vec![0f32; 3 * h * w];
        for c in 0..3 {
            let plane = &mut out[c * h * w..(c + 1) * h * w];
            for y in 0..h {
                for x in 0..w {
                    let raw = if y < g.content_h && x < g.content_w {
                        resized.get_pixel(x as u32, y as u32).0[c] as f32
                    } else {
                        0.0
                    };
                    plane[y * w + x] =
                        (raw * self.rescale_factor - self.image_mean[c]) / self.image_std[c];
                }
            }
        }
        Ok(out)
    }

    /// Flatten `frames` (each `[3, H, W]`, count a multiple of the temporal
    /// patch) into patch rows. Returns `(rows, (t, h, w))`.
    fn patchify(&self, frames: &[Vec<f32>], g: &Glm5NextGeometry) -> (Vec<f32>, (i32, i32, i32)) {
        let (p, m, tp) = (self.patch_size, self.merge_size, self.temporal_patch_size);
        let (height, width) = (g.target_h, g.target_w);
        let (gh, gw) = (height / p, width / p);
        let gt = frames.len() / tp;
        let row = 3 * tp * p * p;
        let mut out = Vec::with_capacity(gt * gh * gw * row);
        for t in 0..gt {
            for bh in 0..gh / m {
                for bw in 0..gw / m {
                    for mh in 0..m {
                        for mw in 0..m {
                            let (py, px) = ((bh * m + mh) * p, (bw * m + mw) * p);
                            for c in 0..3 {
                                for f in 0..tp {
                                    let frame = &frames[t * tp + f];
                                    for y in 0..p {
                                        let start = c * height * width + (py + y) * width + px;
                                        out.extend_from_slice(&frame[start..start + p]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        (out, (gt as i32, gh as i32, gw as i32))
    }

    /// Process still images (one temporal group each).
    pub fn preprocess_images(&self, images: &[DynamicImage]) -> Result<Glm5NextPixels, String> {
        let mut rows = Vec::new();
        let mut grids = Vec::with_capacity(images.len());
        for image in images {
            let g = self.geometry(
                self.temporal_patch_size,
                image.height() as usize,
                image.width() as usize,
                self.max_image_tokens,
            )?;
            let planes = self.frame_planes(image, &g)?;
            let frames = vec![planes; self.temporal_patch_size];
            let (patch_rows, grid) = self.patchify(&frames, &g);
            rows.extend(patch_rows);
            grids.push(grid);
        }
        Ok(self.pack(rows, grids))
    }

    /// Process video clips (each a list of sampled frames).
    ///
    /// Frames are normalized and patchified one temporal group at a time, so
    /// the float planes of a whole clip are never held next to its patch rows.
    pub fn preprocess_videos<V: AsRef<[DynamicImage]>>(
        &self,
        videos: &[V],
    ) -> Result<Glm5NextPixels, String> {
        let mut rows = Vec::new();
        let mut grids = Vec::with_capacity(videos.len());
        let tp = self.temporal_patch_size;
        for clip in videos {
            let clip = clip.as_ref();
            let first = clip
                .first()
                .ok_or_else(|| "glm5_next processor: a video clip has no frames".to_string())?;
            let g = self.geometry(
                clip.len(),
                first.height() as usize,
                first.width() as usize,
                self.max_video_tokens,
            )?;
            // Pad the frame count to a multiple of the temporal patch with
            // the last frame.
            let groups = clip.len().div_ceil(tp);
            let mut grid = (0i32, 0i32, 0i32);
            for group in 0..groups {
                let frames = (0..tp)
                    .map(|f| {
                        let index = (group * tp + f).min(clip.len() - 1);
                        self.frame_planes(&clip[index], &g)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let (patch_rows, (_, gh, gw)) = self.patchify(&frames, &g);
                rows.extend(patch_rows);
                grid = (grid.0 + 1, gh, gw);
            }
            grids.push(grid);
        }
        Ok(self.pack(rows, grids))
    }

    fn pack(&self, rows: Vec<f32>, grid_thw: Vec<(i32, i32, i32)>) -> Glm5NextPixels {
        let width = (3 * self.temporal_patch_size * self.patch_size * self.patch_size) as i32;
        let n = (rows.len() as i32) / width.max(1);
        Glm5NextPixels {
            pixel_values: mlxcel_core::from_slice_f32(&rows, &[n, width]),
            grid_thw,
        }
    }

    /// Merged tokens of one grid (per temporal group for a video).
    pub fn tokens_per_group(&self, grid: (i32, i32, i32)) -> usize {
        (grid.1 as usize * grid.2 as usize) / (self.merge_size * self.merge_size)
    }

    /// Source frame indices of one clip, as the reference video processor's
    /// `sample_frames` picks them (it samples in the loader, so the frames and
    /// the timestamps the prompt prints both come from these indices).
    ///
    /// `count = int(duration * target_fps)` capped at `max_video_frames`,
    /// with `duration = total / source_fps`. Walking the source timeline, a
    /// frame is taken at the first timestamp at or past each
    /// `1 / target_fps` step until the step reaches `int(duration)`; a short
    /// walk is respread with `linspace(first, last, count)` and an overlong
    /// one replaced by `linspace(0, total - 1, count)`. Duplicates are
    /// dropped. The reference then repeats the last index to an even count;
    /// that is left to [`Self::preprocess_videos`], which pads with the last
    /// frame and so yields the same pixels and group timestamps.
    ///
    /// `min_frames` floors `count`. The reference has no floor and fails on a
    /// clip shorter than half a second at 2 fps (`count == 0`); the floor
    /// (at least `temporal_patch_size`) keeps such a clip usable instead.
    pub fn sample_video_frame_indices(
        &self,
        total_frames: usize,
        source_fps: f64,
        target_fps: f64,
        min_frames: usize,
    ) -> Result<Vec<usize>, String> {
        if total_frames == 0 {
            return Err("glm5_next video sampling: the clip has no frames".to_string());
        }
        if !(source_fps.is_finite() && source_fps > 0.0) {
            return Err(format!(
                "glm5_next video sampling: source fps must be positive and finite, got \
                 {source_fps}"
            ));
        }
        if !(target_fps.is_finite() && target_fps > 0.0) {
            return Err(format!(
                "glm5_next video sampling: target fps must be positive and finite, got \
                 {target_fps}"
            ));
        }
        let duration = total_frames as f64 / source_fps;
        let count = ((duration * target_fps) as usize)
            .min(self.max_video_frames)
            .max(min_frames.max(self.temporal_patch_size))
            .max(1);
        let mut indices = if total_frames < count {
            linspace_indices(0, total_frames - 1, count)
        } else {
            let mut picked = Vec::new();
            let mut current = 0.0f64;
            let interval = 1.0 / target_fps;
            let stop = duration.trunc();
            for index in 0..total_frames {
                if index as f64 / source_fps >= current {
                    current += interval;
                    picked.push(index);
                    if current >= stop {
                        break;
                    }
                }
            }
            picked
        };
        if indices.len() < count {
            let start = indices.first().copied().unwrap_or(0);
            let end = indices.last().copied().unwrap_or(total_frames - 1);
            indices = linspace_indices(start, end, count);
        } else if indices.len() > count {
            indices = linspace_indices(0, total_frames - 1, count);
        }
        indices.dedup();
        Ok(indices)
    }

    /// The frame sampling the reference video processor applies.
    pub fn video_sampling_policy(&self) -> crate::multimodal::video::FrameSamplingPolicy {
        crate::multimodal::video::FrameSamplingPolicy {
            min_frames: self.temporal_patch_size,
            max_frames: self.max_video_frames,
            frame_factor: self.temporal_patch_size,
            reject_over_max: false,
            keep_all_without_target_fps: false,
        }
    }
}

#[cfg(test)]
#[path = "glm5_next_tests.rs"]
mod tests;
