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

//! DeepSeek-V4.1 image processor.
//!
//! Ports the pure planning half of mlx-vlm
//! `mlx_vlm/models/deepseek_v41/processing_deepseek_v41.py` (`plan_image_grid`
//! and its `solve_resize_ratio` / `safe_resize` helpers) plus the pixel path:
//! an optional aspect-ratio clamp, an upscale below `vision_min_pixels`, a
//! round-up to whole 14-pixel patches, a shrink when the reserved span would
//! exceed `vision_max_image_tokens`, gray (`127,127,127`) padding to the target,
//! `(x/255 - 0.5) / 0.5` normalization, and row-major patch flattening in
//! channel-major patch order.
//!
//! Each image reserves `n_llm_h * (n_llm_w + 1) + 2` prompt positions
//! ([`num_image_tokens`]); the ViT grid is `n_vit_h = best_h / patch_size` and
//! `n_vit_w = best_w / patch_size`, and the Aligner rounds that up to the
//! `(n_llm_h, n_llm_w)` grid emitted here.

use image::RgbImage;
use image::imageops::FilterType;
use mlxcel_core::{MlxArray, UniquePtr};

/// Padding colour of `ImageOps.pad`, before normalization.
const GRAY: u8 = 127;

/// Upper bound on the patch edge. The published tower uses 14; anything near
/// this only exists to bound the cell geometry a config can request.
pub const MAX_PATCH_SIZE: i32 = 1024;

/// Upper bound on the Aligner downsample ratio (published value: 3). Together
/// with [`MAX_PATCH_SIZE`] this keeps `patch * downsample`, and the pixel
/// sizes derived from it, well inside `i32`.
pub const MAX_DOWNSAMPLE_RATIO: i32 = 64;

/// Upper bound on the per-image span budget. The published config uses 1024;
/// the cap keeps the worst-case canvas (`tokens * cell^2` pixels) finite even
/// when a checkpoint ships an absurd `vision_max_image_tokens`.
pub const MAX_IMAGE_TOKENS: i64 = 16_384;

/// Upper bound on `vision_min_pixels` (16384 x 16384). The upscale target is a
/// pure sizing step, so an unbounded value only feeds the closed-form shrink.
pub const MAX_MIN_PIXELS: i64 = 268_435_456;

/// Integer ceiling division (the toolchain predates `div_ceil`). Saturating so
/// an extreme caller-supplied dimension cannot overflow the addition.
fn ceil_div(value: i64, divisor: i64) -> i64 {
    value.saturating_add(divisor - 1) / divisor
}

/// Resize plan for one image: the LLM span grid plus the pixel size it came
/// from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageGrid {
    pub n_llm_h: i32,
    pub n_llm_w: i32,
    pub best_w: i32,
    pub best_h: i32,
}

/// Code of one position inside an image span, mirroring the reference
/// `IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageSpanType {
    Start,
    Image,
    NewLine,
    End,
}

impl ImageSpanType {
    /// Code used to build span feature rows, matching the reference constants.
    pub fn code(self) -> i32 {
        match self {
            Self::Start => 0,
            Self::Image => 1,
            Self::NewLine => 2,
            Self::End => 3,
        }
    }
}

/// Number of prompt positions an image span occupies, computed in `i64` and
/// saturated to `i32`, so an out-of-contract grid cannot wrap into a bogus
/// (possibly negative) span length.
pub fn num_image_tokens(n_llm_h: i32, n_llm_w: i32) -> i32 {
    i32::try_from(num_image_tokens_i64(n_llm_h, n_llm_w)).unwrap_or(i32::MAX)
}

fn num_image_tokens_i64(n_llm_h: i32, n_llm_w: i32) -> i64 {
    let h = i64::from(n_llm_h.max(0));
    let w = i64::from(n_llm_w.max(0));
    h.saturating_mul(w.saturating_add(1)).saturating_add(2)
}

/// Default span layout: the Aligner grid in reading order, one `IMAGE_NEW_LINE`
/// per row, framed by `IMAGE_START` and `IMAGE_END`.
pub fn image_token_types(n_llm_h: i32, n_llm_w: i32) -> Vec<ImageSpanType> {
    let (rows, cols) = (n_llm_h.max(0), n_llm_w.max(0));
    let capacity = usize::try_from(num_image_tokens_i64(rows, cols)).unwrap_or(0);
    // A validated plan bounds the span; the clamp only keeps an out-of-contract
    // grid from reserving an unbounded vector up front.
    let mut types = Vec::with_capacity(capacity.min(1_048_576));
    types.push(ImageSpanType::Start);
    for _ in 0..rows {
        types.extend(std::iter::repeat_n(ImageSpanType::Image, cols as usize));
        types.push(ImageSpanType::NewLine);
    }
    types.push(ImageSpanType::End);
    types
}

/// One preprocessed image: its ViT patches and the grid they encode.
pub struct PreparedImage {
    /// `[n_vit_h * n_vit_w, 3 * patch_size * patch_size]`, row-major.
    pub patches: UniquePtr<MlxArray>,
    pub n_vit_h: i32,
    pub n_vit_w: i32,
    pub n_llm_h: i32,
    pub n_llm_w: i32,
}

impl PreparedImage {
    /// Prompt positions this image expands to.
    pub fn span_len(&self) -> i32 {
        num_image_tokens(self.n_llm_h, self.n_llm_w)
    }
}

/// Keep a planned edge inside `i32` without wrapping to a negative value. The
/// validated config bounds make this a no-op for real configs; an
/// out-of-contract value collapses to zero rather than a huge allocation.
fn clamp_dimension(value: i64) -> i32 {
    i32::try_from(value).unwrap_or(0)
}

/// DeepSeek-V4.1 image processor.
#[derive(Debug, Clone, PartialEq)]
pub struct DeepSeekV41Processor {
    pub patch_size: i32,
    pub downsample_ratio: i32,
    pub min_pixels: i64,
    pub max_image_tokens: i64,
    pub max_wh_ratio: Option<f64>,
}

impl Default for DeepSeekV41Processor {
    fn default() -> Self {
        Self {
            patch_size: 14,
            downsample_ratio: 3,
            min_pixels: 295_936,
            max_image_tokens: 1024,
            max_wh_ratio: None,
        }
    }
}

impl DeepSeekV41Processor {
    /// Validate the scalars that size the plan.
    pub fn validate(&self) -> Result<(), String> {
        if self.patch_size <= 0 || self.downsample_ratio <= 0 {
            return Err("DeepSeek-V4.1 patch size and downsample ratio must be positive".into());
        }
        if self.patch_size > MAX_PATCH_SIZE {
            return Err(format!(
                "DeepSeek-V4.1 patch size {} exceeds the supported maximum {}",
                self.patch_size, MAX_PATCH_SIZE
            ));
        }
        if self.downsample_ratio > MAX_DOWNSAMPLE_RATIO {
            return Err(format!(
                "DeepSeek-V4.1 downsample ratio {} exceeds the supported maximum {}",
                self.downsample_ratio, MAX_DOWNSAMPLE_RATIO
            ));
        }
        // The smallest Aligner grid is 1x1, which already reserves
        // `1 * (1 + 1) + 2 = 4` positions; a smaller budget can only produce a
        // zero-edge canvas.
        if self.max_image_tokens < 4 {
            return Err(format!(
                "DeepSeek-V4.1 vision_max_image_tokens must be at least 4, got {}",
                self.max_image_tokens
            ));
        }
        if self.max_image_tokens > MAX_IMAGE_TOKENS {
            return Err(format!(
                "DeepSeek-V4.1 vision_max_image_tokens {} exceeds the supported maximum {}",
                self.max_image_tokens, MAX_IMAGE_TOKENS
            ));
        }
        if self.min_pixels < 0 {
            return Err("DeepSeek-V4.1 vision_min_pixels must be non-negative".into());
        }
        if self.min_pixels > MAX_MIN_PIXELS {
            return Err(format!(
                "DeepSeek-V4.1 vision_min_pixels {} exceeds the supported maximum {}",
                self.min_pixels, MAX_MIN_PIXELS
            ));
        }
        if let Some(ratio) = self.max_wh_ratio
            && !(ratio.is_finite() && ratio > 0.0)
        {
            return Err(format!(
                "DeepSeek-V4.1 vision_max_wh_ratio must be > 0, got {ratio}"
            ));
        }
        Ok(())
    }

    /// Cell size in pixels: one Aligner output position covers this many.
    fn cell(&self) -> i64 {
        let patch = i64::from(self.patch_size.max(1));
        let downsample = i64::from(self.downsample_ratio.max(1));
        patch * downsample
    }

    /// Token grid the Aligner produces from a patch grid of this pixel size.
    /// Rounds up: a partial trailing block is zero-padded, not dropped.
    fn llm_grid(&self, best_h: i64, best_w: i64) -> (i32, i32) {
        let p = i64::from(self.patch_size.max(1));
        let r = i64::from(self.downsample_ratio.max(1));
        let h = i32::try_from(ceil_div(best_h.max(0) / p, r)).unwrap_or(i32::MAX);
        let w = i32::try_from(ceil_div(best_w.max(0) / p, r)).unwrap_or(i32::MAX);
        (h, w)
    }

    /// Largest aspect-preserving pixel size whose token grid still fits in
    /// `max_image_tokens`.
    fn solve_resize_ratio(&self, height: i64, width: i64) -> (i64, i64) {
        let height = height.max(1);
        let width = width.max(1);
        let max_tokens = self.max_image_tokens.max(4);
        let max_n = max_tokens as f64;
        let r = height as f64 / width as f64;
        let max_w_float = ((max_n - 2.0) / r + 0.25).sqrt() - 0.5;
        let max_h_float = max_w_float * r;
        let cell = self.cell();
        if max_w_float < 1.0 {
            return ((max_tokens - 2) / 2 * cell, cell);
        }
        if max_h_float < 1.0 {
            return (cell, (max_tokens - 3) * cell);
        }
        let p = self.patch_size.max(1) as f64;
        let beta = (max_w_float.floor() * cell as f64 / width as f64)
            .min(max_h_float.floor() * cell as f64 / height as f64);
        (
            (height as f64 * beta / p).floor() as i64 * p as i64,
            (width as f64 * beta / p).floor() as i64 * p as i64,
        )
    }

    /// Shrink the pixel size until the image costs at most `max_image_tokens`.
    fn safe_resize(&self, height: i64, width: i64, best_h: i64, best_w: i64) -> ImageGrid {
        let max_tokens = self.max_image_tokens.max(4);
        let (n_llm_h, n_llm_w) = self.llm_grid(best_h, best_w);
        if num_image_tokens_i64(n_llm_h, n_llm_w) <= max_tokens {
            return ImageGrid {
                n_llm_h,
                n_llm_w,
                best_w: clamp_dimension(best_w),
                best_h: clamp_dimension(best_h),
            };
        }
        let (mut best_h, mut best_w) = self.solve_resize_ratio(height, width);
        let (mut n_llm_h, mut n_llm_w) = self.llm_grid(best_h, best_w);
        if num_image_tokens_i64(n_llm_h, n_llm_w) > max_tokens {
            // The closed form assumes the reference's cell geometry; an
            // out-of-contract config (a tiny `max_image_tokens` combined with a
            // huge aspect ratio) can still overshoot. One cell always fits.
            best_h = self.cell();
            best_w = self.cell();
            (n_llm_h, n_llm_w) = self.llm_grid(best_h, best_w);
        }
        ImageGrid {
            n_llm_h,
            n_llm_w,
            best_w: clamp_dimension(best_w),
            best_h: clamp_dimension(best_h),
        }
    }

    /// Resize plan for an image of the given original size; a pure function of
    /// its arguments and this processor's config.
    pub fn plan(&self, width: i32, height: i32) -> ImageGrid {
        let mut width = i64::from(width);
        let mut height = i64::from(height);
        let p = i64::from(self.patch_size.max(1));
        if let Some(max_wh) = self.max_wh_ratio
            && (width as f64) > height as f64 * max_wh
        {
            width = (height as f64 * max_wh) as i64;
        }
        if 0 < width * height && width * height < self.min_pixels {
            let ratio = (self.min_pixels as f64 / (width * height) as f64).sqrt();
            width = (width as f64 * ratio) as i64;
            height = (height as f64 * ratio) as i64;
        }
        let best_w = ceil_div(width, p) * p;
        let best_h = ceil_div(height, p) * p;
        self.safe_resize(height, width, best_h, best_w)
    }

    /// Resize preserving aspect to fit `(tw, th)`, then centre-pad with gray to
    /// exactly `tw x th` (`ImageOps.pad`).
    fn pad_to(&self, rgb: &RgbImage, tw: i32, th: i32) -> RgbImage {
        let (tw, th) = (tw.max(0), th.max(0));
        // `image::imageops::resize` cannot sample an empty source and a
        // zero-edge target needs no resize; both are unreachable from a decoded
        // image, but this keeps a malformed plan from panicking.
        if tw == 0 || th == 0 || rgb.width() == 0 || rgb.height() == 0 {
            return RgbImage::new(tw as u32, th as u32);
        }
        let (w, h) = (rgb.width(), rgb.height());
        let scale = (tw as f64 / w as f64).min(th as f64 / h as f64);
        let new_w = ((w as f64 * scale).round() as u32).max(1);
        let new_h = ((h as f64 * scale).round() as u32).max(1);
        let resized = image::imageops::resize(rgb, new_w, new_h, FilterType::CatmullRom);
        let mut canvas = RgbImage::from_pixel(tw as u32, th as u32, image::Rgb([GRAY, GRAY, GRAY]));
        let ox = (tw as u32).saturating_sub(new_w) / 2;
        let oy = (th as u32).saturating_sub(new_h) / 2;
        image::imageops::overlay(&mut canvas, &resized, ox as i64, oy as i64);
        canvas
    }

    /// Normalize and patchify one already-sized RGB image.
    ///
    /// Row-major ViT order, each patch flattened channel-major: the shape the
    /// reference gets from `reshape(3, n_vit_h, p, n_vit_w, p)
    /// .transpose(1, 3, 0, 2, 4)`.
    fn normalize_patchify(rgb: &RgbImage, p: i32, n_vit_h: i32, n_vit_w: i32) -> Vec<f32> {
        let (n_vit_h, n_vit_w) = (n_vit_h.max(0), n_vit_w.max(0));
        let p = p.max(1) as u32;
        let capacity = usize::try_from(
            i64::from(n_vit_h)
                .saturating_mul(i64::from(n_vit_w))
                .saturating_mul(3)
                .saturating_mul(i64::from(p).saturating_mul(i64::from(p))),
        )
        .unwrap_or(0);
        let mut out = Vec::with_capacity(capacity);
        for py in 0..n_vit_h as u32 {
            for px in 0..n_vit_w as u32 {
                for channel in 0..3u32 {
                    for yy in 0..p {
                        for xx in 0..p {
                            let value = rgb.get_pixel(px * p + xx, py * p + yy)[channel as usize]
                                as f32
                                / 255.0;
                            out.push((value - 0.5) / 0.5);
                        }
                    }
                }
            }
        }
        out
    }

    /// Preprocess one decoded image into ViT patches and its span grid.
    pub fn prepare(&self, image: &image::DynamicImage) -> PreparedImage {
        let rgb = image.to_rgb8();
        let grid = self.plan(rgb.width() as i32, rgb.height() as i32);
        let p = self.patch_size.max(1);
        let n_vit_h = grid.best_h / p;
        let n_vit_w = grid.best_w / p;
        let resized = match self.max_wh_ratio {
            Some(max_wh) if (rgb.width() as f64) >= max_wh * rgb.height() as f64 => {
                image::imageops::resize(
                    &rgb,
                    grid.best_w as u32,
                    grid.best_h as u32,
                    FilterType::CatmullRom,
                )
            }
            _ => self.pad_to(&rgb, grid.best_w, grid.best_h),
        };
        let values = Self::normalize_patchify(&resized, p, n_vit_h, n_vit_w);
        let patch_dim = 3 * p * p;
        let patches = mlxcel_core::from_slice_f32(&values, &[n_vit_h * n_vit_w, patch_dim]);
        PreparedImage {
            patches,
            n_vit_h,
            n_vit_w,
            n_llm_h: grid.n_llm_h,
            n_llm_w: grid.n_llm_w,
        }
    }

    /// Preprocess a request's images in prompt order.
    pub fn preprocess(&self, images: &[image::DynamicImage]) -> Vec<PreparedImage> {
        images.iter().map(|image| self.prepare(image)).collect()
    }
}

#[cfg(test)]
#[path = "deepseek_v41_tests.rs"]
mod deepseek_v41_tests;
