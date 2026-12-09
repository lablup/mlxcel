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

//! FLUX.3 reference images.
//!
//! A port of `prepare_reference` and the reference branch of
//! `Flux3Image._run` in
//! <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/flux3/pipeline.py>.
//! One reference keeps its aspect ratio within 4 MP and 4096 px per side, is
//! Lanczos-resized and reflect-padded (symmetric below 17 px) to multiples of
//! 16, and the output is cropped back to the unpadded area when no size is
//! requested. Several references are each capped at 1 MP and center-cropped
//! to multiples of 16. Each prepared reference is VAE-encoded to bf16 tokens
//! of the `image_cond` stream, with ids on its own `-1 - index` layer.
//!
//! The caller turns references upright by their EXIF orientation when it
//! decodes them (`open_upright` on the CLI, the server's image decoder);
//! `to_rgb8` then drops any alpha channel, as PIL's `convert("RGB")` does.
//! The resize uses the `image` crate's Lanczos3 filter, not PIL's, so a
//! resized reference differs from upstream's by interpolation rounding.

use anyhow::Result;
use image::imageops::FilterType;
use image::{DynamicImage, RgbImage};
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::pipeline::image_ids;
use crate::imagegen::Flux2Vae;
use crate::imagegen::latent::{pack_latents, patchify_latents};

/// Pixel budget of a lone reference and of each of several.
pub const SINGLE_REFERENCE_PIXELS: f64 = 4.0 * 1024.0 * 1024.0;
pub const MULTI_REFERENCE_PIXELS: f64 = 1024.0 * 1024.0;
/// Most reference images one edit takes.
pub const MAX_REFERENCES: usize = 10;

/// `(left, top, right, bottom)` in pixels.
pub type CropBox = (u32, u32, u32, u32);

/// Geometry of a lone reference: the resized size inside the padded canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SingleGeometry {
    pub fit: (u32, u32),
    pub canvas: (u32, u32),
}

impl SingleGeometry {
    /// Where the fitted image sits on the canvas, when padding was added.
    #[must_use]
    pub fn crop(&self) -> Option<CropBox> {
        if self.canvas == self.fit {
            return None;
        }
        let left = (self.canvas.0 - self.fit.0) / 2;
        let top = (self.canvas.1 - self.fit.1) / 2;
        Some((left, top, left + self.fit.0, top + self.fit.1))
    }
}

/// `math.ceil(v / 16) * 16` clamped to `[64, 4096]`.
fn canvas_side(v: u32) -> u32 {
    (v.div_ceil(16) * 16).clamp(64, 4096)
}

/// The single-reference branch of `prepare_reference`, sizes only.
#[must_use]
pub fn single_geometry(width: u32, height: u32) -> SingleGeometry {
    let (w, h) = (f64::from(width), f64::from(height));
    let mut scale = 1.0_f64
        .min((SINGLE_REFERENCE_PIXELS / (w * h)).sqrt())
        .min(4096.0 / w.max(h));
    loop {
        // Python's `round` rounds half to even.
        let fit = (
            ((w * scale).round_ties_even() as u32).max(1),
            ((h * scale).round_ties_even() as u32).max(1),
        );
        let canvas = (canvas_side(fit.0), canvas_side(fit.1));
        if f64::from(canvas.0) * f64::from(canvas.1) <= SINGLE_REFERENCE_PIXELS {
            return SingleGeometry { fit, canvas };
        }
        scale *= 0.995;
    }
}

/// The multi-reference branch of `prepare_reference`, sizes only: the resized
/// size and the centered crop to multiples of 16.
#[must_use]
pub fn multi_geometry(width: u32, height: u32) -> ((u32, u32), CropBox) {
    let (w, h) = (f64::from(width), f64::from(height));
    let scale = 1.0_f64.min((MULTI_REFERENCE_PIXELS / (w * h)).sqrt());
    // `int()` truncates.
    let rw = ((w * scale) as u32).max(16);
    let rh = ((h * scale) as u32).max(16);
    let left = (rw % 16) / 2;
    let top = (rh % 16) / 2;
    (
        (rw, rh),
        (left, top, left + rw / 16 * 16, top + rh / 16 * 16),
    )
}

/// The output size of an edit that names none: the first reference's padded
/// canvas, as upstream takes `references[0].size` for a lone reference.
#[must_use]
pub fn default_edit_size(width: u32, height: u32) -> (u32, u32) {
    single_geometry(width, height).canvas
}

/// `np.pad(mode="reflect")` index for any pad width.
fn reflect_index(i: i64, n: i64) -> u32 {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let i = i.rem_euclid(period);
    (if i >= n { period - i } else { i }) as u32
}

/// `np.pad(mode="symmetric")` index for any pad width.
fn symmetric_index(i: i64, n: i64) -> u32 {
    let period = 2 * n;
    let i = i.rem_euclid(period);
    (if i >= n { period - 1 - i } else { i }) as u32
}

/// A prepared reference and, for a lone padded one, the area to crop back to.
pub struct PreparedReference {
    pub image: RgbImage,
    pub crop: Option<CropBox>,
}

fn resize(rgb: RgbImage, size: (u32, u32)) -> RgbImage {
    if rgb.dimensions() == size {
        return rgb;
    }
    image::imageops::resize(&rgb, size.0, size.1, FilterType::Lanczos3)
}

/// Upstream `prepare_reference(image, multi=...)`.
#[must_use]
pub fn prepare_reference(image: &DynamicImage, multi: bool) -> PreparedReference {
    let rgb = image.to_rgb8();
    let (w, h) = rgb.dimensions();
    if multi {
        let (size, (left, top, right, bottom)) = multi_geometry(w, h);
        let resized = resize(rgb, size);
        let cropped =
            image::imageops::crop_imm(&resized, left, top, right - left, bottom - top).to_image();
        return PreparedReference {
            image: cropped,
            crop: None,
        };
    }
    let geometry = single_geometry(w, h);
    let fitted = resize(rgb, geometry.fit);
    let (fw, fh) = geometry.fit;
    let (cw, ch) = geometry.canvas;
    let left = i64::from((cw - fw) / 2);
    let top = i64::from((ch - fh) / 2);
    let index: fn(i64, i64) -> u32 = if fw.min(fh) > 16 {
        reflect_index
    } else {
        symmetric_index
    };
    let padded = RgbImage::from_fn(cw, ch, |x, y| {
        let sx = index(i64::from(x) - left, i64::from(fw));
        let sy = index(i64::from(y) - top, i64::from(fh));
        *fitted.get_pixel(sx, sy)
    });
    PreparedReference {
        image: padded,
        crop: geometry.crop(),
    }
}

/// `np.asarray(image) / 127.5 - 1` in f32, as `[1, 3, H, W]` for the VAE.
fn pixels_nchw(image: &RgbImage) -> UniquePtr<MlxArray> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let mut chw = vec![0.0_f32; 3 * w * h];
    for (i, px) in image.pixels().enumerate() {
        for c in 0..3 {
            chw[c * w * h + i] = f32::from(px[c]) / 127.5 - 1.0;
        }
    }
    mlxcel_core::from_slice_f32(&chw, &[1, 3, h as i32, w as i32])
}

/// `vae.encode(pixels).astype(bf16)` for every reference, concatenated, and
/// their ids: `([1, sum L_r, 128], [sum L_r, 4])`.
pub fn encode_references(
    vae: &Flux2Vae,
    references: &[RgbImage],
    rope_scale: f32,
) -> Result<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
    let mut tokens = Vec::with_capacity(references.len());
    let mut ids = Vec::with_capacity(references.len());
    for (index, reference) in references.iter().enumerate() {
        let mean = vae.encode(&pixels_nchw(reference))?;
        let normalized = vae.bn_normalize(&*patchify_latents(&mean)?)?;
        let packed = pack_latents(&normalized)?;
        tokens.push(mlxcel_core::astype(&packed, dtype::BFLOAT16));
        ids.push(image_ids(
            reference.height(),
            reference.width(),
            Some(index),
            rope_scale,
        ));
    }
    let tokens = mlxcel_core::concatenate_many(&tokens.iter().map(|a| &**a).collect::<Vec<_>>(), 1);
    let ids = mlxcel_core::concatenate_many(&ids.iter().map(|a| &**a).collect::<Vec<_>>(), 0);
    mlxcel_core::eval(&tokens);
    Ok((tokens, ids))
}

#[cfg(test)]
#[path = "edit_tests.rs"]
mod tests;
