// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! IDOL input preparation (mlx-vlm `mlx_vlm/models/idol/preprocess.py`),
//! adapted from speridlabs/idol-sdk (Apache-2.0). Every step reproduces the
//! Pillow operation upstream calls, on 8-bit pixels.
use crate::vision::dense::preprocess::{PillowResizeFilter, resize_pillow_rgba8};
use anyhow::{Context, Result, ensure};
use image::{RgbImage, RgbaImage};

/// Largest intermediate image, in pixels (an 8192 x 8192 RGBA buffer is
/// 256 MiB). Upstream has no bound: an extreme aspect ratio scaled to a
/// 1024-pixel short side, or a large `crop_margin`, would allocate gigabytes.
pub const MAX_PIXELS: u64 = 8192 * 8192;

fn ensure_pixels(width: u64, height: u64, what: &str) -> Result<()> {
    ensure!(
        width.saturating_mul(height) <= MAX_PIXELS,
        "IDOL {what} would be {width}x{height} pixels, more than {MAX_PIXELS}"
    );
    Ok(())
}

/// Square crop side as a multiple of the object bounding box, per `mode`.
pub fn crop_margin_for(mode: &str) -> Result<f64> {
    match mode {
        "synthetic" => Ok(1.2),
        "real" => Ok(1.7),
        _ => anyhow::bail!("mode must be synthetic or real"),
    }
}

/// `has_real_alpha`: some pixel is not fully opaque.
pub fn has_real_alpha(image: &RgbaImage) -> bool {
    image.pixels().any(|p| p[3] < 255)
}

/// Resize so the short side is `image_size` (Python `round`, ties to even).
pub fn resize_short_side(image: &RgbaImage, image_size: u32) -> Result<RgbaImage> {
    let (width, height) = image.dimensions();
    ensure!(width > 0 && height > 0, "IDOL input image is empty");
    let scale = f64::from(image_size) / f64::from(width.min(height));
    let side = |v: u32| (f64::from(v) * scale).round_ties_even().max(1.0);
    let (w, h) = (side(width), side(height));
    ensure_pixels(w as u64, h as u64, "resized input")?;
    resize_pillow_rgba8(image, w as u32, h as u32, PillowResizeFilter::Lanczos)
}

/// `ImageFilter.MinFilter(3)` on the alpha channel: the 3x3 minimum with
/// replicated edges (Pillow expands the border before the rank filter).
pub fn erode_alpha(image: &mut RgbaImage) {
    let (width, height) = image.dimensions();
    let alpha: Vec<u8> = image.pixels().map(|p| p[3]).collect();
    let (w, h) = (width as i64, height as i64);
    let at = |x: i64, y: i64| alpha[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize];
    for y in 0..h {
        for x in 0..w {
            let mut value = u8::MAX;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    value = value.min(at(x + dx, y + dy));
                }
            }
            image.get_pixel_mut(x as u32, y as u32)[3] = value;
        }
    }
}

/// The square crop box `[left, top, right, bottom]` around the alpha bounding
/// box, `max(1, w, h) * crop_margin` on a side, truncated like Python `int`.
pub fn crop_box(image: &RgbaImage, crop_margin: f64) -> Result<[i64; 4]> {
    let (mut left, mut top, mut right, mut bottom) = (u32::MAX, u32::MAX, 0, 0);
    let mut found = false;
    for (x, y, pixel) in image.enumerate_pixels() {
        if pixel[3] != 0 {
            found = true;
            left = left.min(x);
            top = top.min(y);
            right = right.max(x);
            bottom = bottom.max(y);
        }
    }
    ensure!(
        found,
        "no object found in the image (the alpha channel is empty)"
    );
    let center_x = (f64::from(left) + f64::from(right)) / 2.0;
    let center_y = (f64::from(top) + f64::from(bottom)) / 2.0;
    let extent = 1.max(right - left).max(bottom - top);
    let half = f64::from(extent) / 2.0 * crop_margin;
    Ok([
        (center_x - half) as i64,
        (center_y - half) as i64,
        (center_x + half) as i64,
        (center_y + half) as i64,
    ])
}

/// `Image.crop`: pixels outside the source are transparent black.
pub fn crop(image: &RgbaImage, [left, top, right, bottom]: [i64; 4]) -> Result<RgbaImage> {
    let span = |a: i64, b: i64| {
        b.checked_sub(a)
            .and_then(|v| u32::try_from(v).ok())
            .context("IDOL crop box exceeds the pixel range")
    };
    let (width, height) = (span(left, right)?, span(top, bottom)?);
    ensure!(width > 0 && height > 0, "IDOL crop box is empty");
    ensure_pixels(u64::from(width), u64::from(height), "crop")?;
    let (source_width, source_height) = image.dimensions();
    Ok(RgbaImage::from_fn(width, height, |x, y| {
        let (sx, sy) = (left + i64::from(x), top + i64::from(y));
        if sx >= 0 && sy >= 0 && sx < i64::from(source_width) && sy < i64::from(source_height) {
            *image.get_pixel(sx as u32, sy as u32)
        } else {
            image::Rgba([0, 0, 0, 0])
        }
    }))
}

/// `Image.new("RGB", size, black).paste(image, mask=alpha)`: Pillow's
/// `DIV255(rgb * alpha)` blend onto black.
pub fn composite_on_black(image: &RgbaImage) -> RgbImage {
    let (width, height) = image.dimensions();
    RgbImage::from_fn(width, height, |x, y| {
        let p = image.get_pixel(x, y);
        let blend = |v: u8| {
            let tmp = u32::from(v) * u32::from(p[3]) + 128;
            (((tmp >> 8) + tmp) >> 8) as u8
        };
        image::Rgb([blend(p[0]), blend(p[1]), blend(p[2])])
    })
}

/// Everything after background removal: erode the alpha, crop the square
/// around the object, resize it to `image_size` and composite on black.
pub fn finish(mut image: RgbaImage, image_size: u32, crop_margin: f64) -> Result<RgbImage> {
    erode_alpha(&mut image);
    let cropped = crop(&image, crop_box(&image, crop_margin)?)?;
    let resized = resize_pillow_rgba8(
        &cropped,
        image_size,
        image_size,
        PillowResizeFilter::Lanczos,
    )?;
    Ok(composite_on_black(&resized))
}

pub fn validate_crop_margin(crop_margin: f64) -> Result<()> {
    ensure!(
        crop_margin.is_finite() && crop_margin > 0.0,
        "crop_margin must be positive and finite"
    );
    Ok(())
}

#[cfg(test)]
#[path = "preprocess_tests.rs"]
mod tests;
