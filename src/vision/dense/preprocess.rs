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

//! Shared dense-model image preprocessing.
//!
//! Mistral contrastive preprocessing derives from Mistral AI's Apache-2.0
//! reference via mlx-vlm
//! (https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/mistral_contrastive/processing_mistral_contrastive.py),
//! licensed under the MIT License. See the top-level NOTICE file for the
//! attribution carried forward.

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, RgbImage, RgbaImage};
use mlxcel_core::{MlxArray, UniquePtr};

use super::interpolate::resize_bilinear_nhwc;

pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
pub const DINOV2_PATCH_SIZE: usize = 14;

const PILLOW_PRECISION_BITS: i32 = 22;
const PILLOW_ROUNDING: i64 = 1 << (PILLOW_PRECISION_BITS - 1);

/// Resampling kernels implemented with Pillow's uint8 fixed-point arithmetic.
#[derive(Clone, Copy, Debug)]
pub enum PillowResizeFilter {
    /// Pillow `Resampling.BILINEAR`.
    Bilinear,
    /// Pillow `Resampling.BICUBIC`.
    Bicubic,
    /// Pillow `Resampling.LANCZOS` (truncated sinc, support 3).
    Lanczos,
}

impl PillowResizeFilter {
    fn support(self) -> f64 {
        match self {
            Self::Bilinear => 1.0,
            Self::Bicubic => 2.0,
            Self::Lanczos => 3.0,
        }
    }

    fn evaluate(self, value: f64) -> f64 {
        if let Self::Lanczos = self {
            // Pillow's `lanczos_filter` keeps the half-open `[-3, 3)` window
            // rather than folding the sign first.
            let sinc = |x: f64| {
                if x == 0.0 {
                    1.0
                } else {
                    let x = x * std::f64::consts::PI;
                    x.sin() / x
                }
            };
            return if (-3.0..3.0).contains(&value) {
                sinc(value) * sinc(value / 3.0)
            } else {
                0.0
            };
        }
        let value = value.abs();
        match self {
            Self::Bilinear if value < 1.0 => 1.0 - value,
            Self::Bilinear => 0.0,
            Self::Bicubic if value < 1.0 => ((1.5 * value - 2.5) * value * value) + 1.0,
            Self::Bicubic if value < 2.0 => (((value - 5.0) * value + 8.0) * value - 4.0) * -0.5,
            Self::Bicubic | Self::Lanczos => 0.0,
        }
    }
}

#[derive(Debug)]
struct PillowCoefficients {
    bounds: Vec<(usize, usize)>,
    values: Vec<i32>,
    taps: usize,
}

fn pillow_coefficients(
    input: usize,
    output: usize,
    filter: PillowResizeFilter,
) -> Result<PillowCoefficients> {
    ensure!(
        input > 0 && output > 0,
        "Pillow resize dimensions must be positive"
    );
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = filter.support() * filter_scale;
    let taps = support.ceil() as usize * 2 + 1;
    let count = output
        .checked_mul(taps)
        .ok_or_else(|| anyhow::anyhow!("Pillow resize coefficient count overflowed"))?;
    let mut bounds = Vec::with_capacity(output);
    let mut values = vec![0; count];
    for position in 0..output {
        let center = (position as f64 + 0.5) * scale;
        let start = ((center - support + 0.5) as isize).max(0) as usize;
        let end = ((center + support + 0.5) as usize).min(input);
        let used = end.saturating_sub(start);
        let mut raw = Vec::with_capacity(used);
        let mut total = 0.0;
        for tap in 0..used {
            let value = filter.evaluate(((tap + start) as f64 - center + 0.5) / filter_scale);
            raw.push(value);
            total += value;
        }
        for (tap, value) in raw.into_iter().enumerate() {
            let normalized = if total == 0.0 { value } else { value / total };
            let scaled = normalized * f64::from(1 << PILLOW_PRECISION_BITS);
            values[position * taps + tap] = if scaled < 0.0 {
                (scaled - 0.5) as i32
            } else {
                (scaled + 0.5) as i32
            };
        }
        bounds.push((start, used));
    }
    Ok(PillowCoefficients {
        bounds,
        values,
        taps,
    })
}

fn pillow_clip(value: i64) -> u8 {
    (value >> PILLOW_PRECISION_BITS).clamp(0, 255) as u8
}

/// One horizontal pass over interleaved `CHANNELS`-band 8-bit rows.
fn resize_pillow_horizontal<const CHANNELS: usize>(
    input: &[u8],
    (input_width, height): (usize, usize),
    output_width: usize,
    filter: PillowResizeFilter,
) -> Result<Vec<u8>> {
    let table = pillow_coefficients(input_width, output_width, filter)?;
    let mut output = vec![0; output_width * height * CHANNELS];
    for row in 0..height {
        for column in 0..output_width {
            let (start, used) = table.bounds[column];
            let weights = &table.values[column * table.taps..][..used];
            for channel in 0..CHANNELS {
                let mut sum = PILLOW_ROUNDING;
                for (tap, weight) in weights.iter().enumerate() {
                    let value = input[((row * input_width + start + tap) * CHANNELS) + channel];
                    sum += i64::from(value) * i64::from(*weight);
                }
                output[((row * output_width + column) * CHANNELS) + channel] = pillow_clip(sum);
            }
        }
    }
    Ok(output)
}

/// One vertical pass over interleaved `CHANNELS`-band 8-bit rows.
fn resize_pillow_vertical<const CHANNELS: usize>(
    input: &[u8],
    (width, input_height): (usize, usize),
    output_height: usize,
    filter: PillowResizeFilter,
) -> Result<Vec<u8>> {
    let table = pillow_coefficients(input_height, output_height, filter)?;
    let mut output = vec![0; width * output_height * CHANNELS];
    for row in 0..output_height {
        let (start, used) = table.bounds[row];
        let weights = &table.values[row * table.taps..][..used];
        for column in 0..width {
            for channel in 0..CHANNELS {
                let mut sum = PILLOW_ROUNDING;
                for (tap, weight) in weights.iter().enumerate() {
                    let value = input[(((start + tap) * width + column) * CHANNELS) + channel];
                    sum += i64::from(value) * i64::from(*weight);
                }
                output[((row * width + column) * CHANNELS) + channel] = pillow_clip(sum);
            }
        }
    }
    Ok(output)
}

/// Pillow's two-pass 8-bit resample of interleaved `CHANNELS`-band pixels.
fn resize_pillow_u8<const CHANNELS: usize>(
    input: &[u8],
    (input_width, input_height): (u32, u32),
    (width, height): (u32, u32),
    filter: PillowResizeFilter,
) -> Result<Vec<u8>> {
    ensure!(
        width > 0 && height > 0,
        "Pillow resize dimensions must be positive"
    );
    let (iw, ih, w, h) = (
        input_width as usize,
        input_height as usize,
        width as usize,
        height as usize,
    );
    let horizontal = width != input_width;
    let vertical = height != input_height;
    let height_reduction = i64::from(input_height) - i64::from(height);
    let width_reduction = i64::from(input_width) - i64::from(width);
    let horizontal_first = !(height_reduction > 0 && height_reduction > width_reduction * 2);
    match (horizontal, vertical, horizontal_first) {
        (false, false, _) => Ok(input.to_vec()),
        (true, false, _) => resize_pillow_horizontal::<CHANNELS>(input, (iw, ih), w, filter),
        (false, true, _) => resize_pillow_vertical::<CHANNELS>(input, (iw, ih), h, filter),
        (true, true, true) => resize_pillow_vertical::<CHANNELS>(
            &resize_pillow_horizontal::<CHANNELS>(input, (iw, ih), w, filter)?,
            (w, ih),
            h,
            filter,
        ),
        (true, true, false) => resize_pillow_horizontal::<CHANNELS>(
            &resize_pillow_vertical::<CHANNELS>(input, (iw, ih), h, filter)?,
            (iw, h),
            w,
            filter,
        ),
    }
}

/// Resize RGB8 pixels with Pillow's fixed-point coefficient and pass ordering.
///
/// Used by: `resize_rgb8_bilinear_nhwc_f32` in this module, the DINOv2
/// resize (`dinov2_resize.rs`), the MAGE-Flow conditioner and pipeline, the
/// Nemotron Parse processor, the DeepSeek-OCR, Falcon OCR, Granite Docling,
/// MiniCPM-OCR and OXR processors, and the SAM 3 real-checkpoint tests.
/// Regenerate the list with
/// `git grep -ln 'resize_pillow_rgb8(' -- src`.
pub fn resize_pillow_rgb8(
    image: &RgbImage,
    width: u32,
    height: u32,
    filter: PillowResizeFilter,
) -> Result<RgbImage> {
    let data = resize_pillow_u8::<3>(image.as_raw(), image.dimensions(), (width, height), filter)?;
    RgbImage::from_raw(width, height, data).context("Pillow RGB resize produced a short buffer")
}

/// Pillow `MULDIV255`: `a * b / 255` with its integer rounding.
fn pillow_muldiv255(a: u8, b: u8) -> u8 {
    let tmp = u32::from(a) * u32::from(b) + 128;
    (((tmp >> 8) + tmp) >> 8) as u8
}

/// Pillow's resize of an `RGBA` image: convert to premultiplied `RGBa`,
/// resample all four bands, and convert back (integer division by alpha,
/// with fully transparent and opaque pixels copied unchanged).
///
/// Used by: IDOL preprocessing (`src/vision/dense/idol/preprocess.rs`).
pub fn resize_pillow_rgba8(
    image: &RgbaImage,
    width: u32,
    height: u32,
    filter: PillowResizeFilter,
) -> Result<RgbaImage> {
    ensure!(
        width > 0 && height > 0,
        "Pillow resize dimensions must be positive"
    );
    // `Image.resize` returns `self.copy()` before converting to `RGBa` when
    // the size is unchanged, so a translucent pixel keeps its exact value
    // instead of taking the lossy premultiply round trip.
    if image.dimensions() == (width, height) {
        return Ok(image.clone());
    }
    let mut premultiplied = image.as_raw().clone();
    for pixel in premultiplied.chunks_exact_mut(4) {
        let alpha = pixel[3];
        for value in &mut pixel[..3] {
            *value = pillow_muldiv255(*value, alpha);
        }
    }
    let mut data =
        resize_pillow_u8::<4>(&premultiplied, image.dimensions(), (width, height), filter)?;
    for pixel in data.chunks_exact_mut(4) {
        let alpha = u32::from(pixel[3]);
        if alpha != 0 && alpha != 255 {
            for value in &mut pixel[..3] {
                *value = (255 * u32::from(*value) / alpha).min(255) as u8;
            }
        }
    }
    RgbaImage::from_raw(width, height, data).context("Pillow RGBA resize produced a short buffer")
}

/// Source pixel contributions to each output coordinate for INTER_AREA.
fn area_weights(input: usize, output: usize, downscale: bool) -> Vec<Vec<(usize, f32)>> {
    let scale = input as f64 / output as f64;
    (0..output)
        .map(|position| {
            let start = position as f64 * scale;
            let first = (start.floor() as usize).min(input - 1);
            if downscale {
                let end = ((position + 1) as f64 * scale).min(input as f64);
                (first..end.ceil() as usize)
                    .map(|i| {
                        let overlap = end.min((i + 1) as f64) - start.max(i as f64);
                        (i, (overlap / scale) as f32)
                    })
                    .collect()
            } else {
                // OpenCV uses a two-tap filter on *both* axes when either
                // grows. Its phase differs from half-pixel bilinear resize.
                let phase = ((position + 1) as f64 - (first + 1) as f64 / scale) as f32;
                let fraction = phase.max(0.0).fract();
                vec![
                    (first, 1.0 - fraction),
                    ((first + 1).min(input - 1), fraction),
                ]
            }
        })
        .collect()
}

/// Resize interleaved HWC RGB floats using OpenCV INTER_AREA coordinates.
/// Sizes are (width, height); the result has the same channel order.
pub fn resize_area_f32(
    input: &[f32],
    input_size: (usize, usize),
    output_size: (usize, usize),
) -> Result<Vec<f32>> {
    let (width, height) = input_size;
    let (out_width, out_height) = output_size;
    ensure!(
        width > 0 && height > 0 && out_width > 0 && out_height > 0,
        "area resize dimensions must be positive"
    );
    let rgb_len = |w: usize, h: usize| w.checked_mul(h).and_then(|n| n.checked_mul(3));
    ensure!(
        rgb_len(width, height) == Some(input.len()),
        "invalid area resize RGB buffer"
    );
    let length = rgb_len(out_width, out_height)
        .ok_or_else(|| anyhow::anyhow!("area resize output overflow"))?;
    let downscale = out_width <= width && out_height <= height;
    let columns = area_weights(width, out_width, downscale);
    let rows = area_weights(height, out_height, downscale);
    let mut output = vec![0.0; length];
    for (y, row) in rows.iter().enumerate() {
        for &(src_y, wy) in row {
            for (x, column) in columns.iter().enumerate() {
                let mut rgb = [0.0; 3];
                for &(src_x, wx) in column {
                    let offset = (src_y * width + src_x) * 3;
                    for c in 0..3 {
                        rgb[c] += input[offset + c] * wx;
                    }
                }
                let offset = (y * out_width + x) * 3;
                for c in 0..3 {
                    output[offset + c] += rgb[c] * wy;
                }
            }
        }
    }
    Ok(output)
}

const MISTRAL_CONTRASTIVE_SIZE: u32 = 448;

/// The reference uses defaults for an absent sidecar or omitted keys. Never
/// silently use those defaults for an explicitly different processor.
pub(crate) fn validate_mistral_contrastive_processor(model_dir: &std::path::Path) -> Result<()> {
    let path = model_dir.join("preprocessor_config.json");
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err).with_context(|| format!("failed to read {}", path.display())),
    };
    let config: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse {}", path.display()))?;
    for (key, supported) in [
        ("size", serde_json::json!(MISTRAL_CONTRASTIVE_SIZE)),
        ("transform", serde_json::json!("keep_ratio")),
        ("use_cv2_resize", serde_json::json!(true)),
    ] {
        if let Some(value) = config.get(key) {
            ensure!(
                value == &supported,
                "{}: unsupported {key}={value}; expected {supported}",
                path.display()
            );
        }
    }
    Ok(())
}

fn mistral_contrastive_rgb8(image: &DynamicImage) -> RgbImage {
    if let DynamicImage::ImageLuma16(gray) = image {
        // Pillow opens 16-bit grayscale PNG as I;16. convert("RGB")
        // saturates the integer luminance instead of rescaling its range.
        return RgbImage::from_fn(gray.width(), gray.height(), |x, y| {
            image::Rgb([gray.get_pixel(x, y)[0].min(255) as u8; 3])
        });
    }
    image.to_rgb8()
}

/// Mistral contrastive keep-ratio preprocessing for the NHWC patch convolution.
pub fn preprocess_mistral_contrastive(image: &DynamicImage) -> Result<UniquePtr<MlxArray>> {
    const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
    const STD: [f32; 3] = [0.26862954, 0.261_302_6, 0.275_777_1];
    let rgb = mistral_contrastive_rgb8(image);
    let (width, height) = rgb.dimensions();
    ensure!(width > 0 && height > 0, "empty Mistral contrastive image");
    let scale = f64::from(MISTRAL_CONTRASTIVE_SIZE) / f64::from(width.max(height));
    let align = |side| {
        let rounded = (f64::from(side) * scale).round_ties_even() as usize;
        rounded.max(1).div_ceil(28) * 28
    };
    let output_size = (align(width), align(height));
    let input: Vec<_> = rgb.as_raw().iter().map(|&v| f32::from(v) / 255.0).collect();
    let mut pixels = resize_area_f32(&input, (width as usize, height as usize), output_size)?;
    for pixel in pixels.chunks_exact_mut(3) {
        for c in 0..3 {
            pixel[c] = (pixel[c] - MEAN[c]) / STD[c];
        }
    }
    Ok(mlxcel_core::from_slice_f32(
        &pixels,
        &[1, output_size.1 as i32, output_size.0 as i32, 3],
    ))
}

/// Convert an image to `[1, H, W, 3]` RGB f32 in `[0, 1]`.
///
/// `image`'s RGB32F conversion scales u8 by 255 and u16 by 65535, preserving
/// the integer dtype's full range rather than treating every source as u8.
pub fn image_to_nhwc_f32(image: &DynamicImage) -> UniquePtr<MlxArray> {
    let rgb = image.to_rgb32f();
    let (width, height) = rgb.dimensions();
    mlxcel_core::from_slice_f32(rgb.as_raw(), &[1, height as i32, width as i32, 3])
}

/// Resize RGB bytes with Pillow-compatible bilinear arithmetic before
/// converting to normalized NHWC floats.
pub fn resize_rgb8_bilinear_nhwc_f32(
    image: &DynamicImage,
    width: u32,
    height: u32,
) -> Result<UniquePtr<MlxArray>> {
    ensure!(
        width > 0 && height > 0,
        "RGB resize dimensions must be positive"
    );
    let rgb = image.to_rgb8();
    let resized = resize_pillow_rgb8(&rgb, width, height, PillowResizeFilter::Bilinear)?;
    let values: Vec<f32> = resized
        .as_raw()
        .iter()
        .map(|value| f32::from(*value) / 255.0)
        .collect();
    Ok(mlxcel_core::from_slice_f32(
        &values,
        &[1, height as i32, width as i32, 3],
    ))
}

/// Apply ImageNet RGB channel normalization to an NHWC tensor.
pub fn normalize_imagenet(x: &MlxArray) -> Result<UniquePtr<MlxArray>> {
    let shape = mlxcel_core::array_shape(x);
    ensure!(
        shape.len() == 4 && shape[3] == 3,
        "ImageNet normalization expects NHWC RGB, got {shape:?}"
    );
    let x = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
    let mean = mlxcel_core::from_slice_f32(&IMAGENET_MEAN, &[1, 1, 1, 3]);
    let std = mlxcel_core::from_slice_f32(&IMAGENET_STD, &[1, 1, 1, 3]);
    Ok(mlxcel_core::divide(&mlxcel_core::subtract(&x, &mean), &std))
}

/// Round a positive spatial size to the nearest positive patch multiple.
pub fn size_to_patch_multiple(size: (usize, usize), patch_size: usize) -> Result<(usize, usize)> {
    ensure!(patch_size > 0, "patch size must be positive");
    ensure!(
        size.0 > 0 && size.1 > 0,
        "image dimensions must be positive"
    );
    let align = |value: usize| {
        let rounded = ((value + patch_size / 2) / patch_size) * patch_size;
        rounded.max(patch_size)
    };
    Ok((align(size.0), align(size.1)))
}

/// Bilinearly resize NHWC input so both spatial dimensions are patch-aligned.
pub fn resize_to_patch_multiple(x: &MlxArray, patch_size: usize) -> Result<UniquePtr<MlxArray>> {
    let shape = mlxcel_core::array_shape(x);
    ensure!(shape.len() == 4, "patch resize expects NHWC rank 4");
    let size = size_to_patch_multiple((shape[1] as usize, shape[2] as usize), patch_size)?;
    resize_bilinear_nhwc(x, size, false, true)
}

/// Convert a PyTorch OIHW convolution kernel to MLX OHWI once.
///
/// A trailing `expected_in_channels` axis proves the input is already OHWI and
/// returns a copy. A matching second axis identifies OIHW. Other layouts are
/// rejected instead of being silently transposed. As with other mlxcel vision
/// sanitizers, a shape where both axes equal `expected_in_channels` is treated
/// as already converted; callers should combine this guard with checkpoint-key
/// layout detection for ambiguous RGB 3x3 kernels.
pub fn conv_weight_to_channels_last(
    weight: &MlxArray,
    expected_in_channels: i32,
) -> Result<UniquePtr<MlxArray>> {
    let shape = mlxcel_core::array_shape(weight);
    ensure!(
        shape.len() == 4,
        "convolution weight must be rank 4, got {shape:?}"
    );
    if shape[3] == expected_in_channels {
        return Ok(mlxcel_core::copy(weight));
    }
    ensure!(
        shape[1] == expected_in_channels,
        "convolution weight has no input-channel axis of {expected_in_channels}: {shape:?}"
    );
    Ok(mlxcel_core::transpose_axes(weight, &[0, 2, 3, 1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn area_resize_matches_opencv_float_fixtures() {
        // cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA), OpenCV 5.0.
        // The other two channels scale the first by exact powers of two.
        let input: Vec<_> = [0.125, 0.875, 0.25, 0.75, 0.5, 1.0]
            .into_iter()
            .flat_map(|v| [v, v * 0.5, v * 0.25])
            .collect();
        let cases: &[((usize, usize), &[f32])] = &[
            ((2, 1), &[0.5208334, 0.6458334]),
            (
                (5, 3),
                &[
                    0.125, 0.375, 0.875, 0.4583333, 0.25, 0.4375, 0.5208333, 0.6875, 0.6458334,
                    0.625, 0.75, 0.6666666, 0.5, 0.8333334, 1.0,
                ],
            ),
            ((1, 3), &[0.62500006, 0.6041667, 0.5833333]),
        ];
        for &(size, expected) in cases {
            let actual = resize_area_f32(&input, (3, 2), size).unwrap();
            assert_eq!(actual.len(), expected.len() * 3);
            for (rgb, &value) in actual.chunks_exact(3).zip(expected) {
                for (actual, expected) in rgb.iter().zip([value, value * 0.5, value * 0.25]) {
                    assert!(
                        (actual - expected).abs() <= 1e-6,
                        "{size:?}: {actual} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn mistral_contrastive_processor_checks_checkpoint_settings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("preprocessor_config.json");
        validate_mistral_contrastive_processor(dir.path()).unwrap();
        for valid in [
            "{}",
            r#"{"size":448,"transform":"keep_ratio","use_cv2_resize":true}"#,
        ] {
            std::fs::write(&path, valid).unwrap();
            validate_mistral_contrastive_processor(dir.path()).unwrap();
        }
        for (key, invalid) in [
            ("size", r#"{"size":224}"#),
            ("transform", r#"{"transform":"center_crop"}"#),
            ("use_cv2_resize", r#"{"use_cv2_resize":false}"#),
        ] {
            std::fs::write(&path, invalid).unwrap();
            let error = validate_mistral_contrastive_processor(dir.path()).unwrap_err();
            assert!(error.to_string().contains(key), "{error}");
        }
    }

    #[test]
    fn mistral_contrastive_gray16_matches_pillow_rgb() {
        let samples = vec![0_u16, 1, 127, 254, 255, 256, 32768, 65535];
        let gray = image::ImageBuffer::from_raw(8, 1, samples).unwrap();
        let image = DynamicImage::ImageLuma16(gray);
        let rgb = mistral_contrastive_rgb8(&image);
        for (pixel, value) in rgb.pixels().zip([0, 1, 127, 254, 255, 255, 255, 255]) {
            assert_eq!(pixel.0, [value; 3]);
        }
    }

    #[test]
    fn mistral_contrastive_preprocess_rounds_ties_even_and_normalizes_rgb() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let image =
            DynamicImage::ImageRgb8(RgbImage::from_pixel(896, 57, image::Rgb([255, 0, 128])));
        let array = preprocess_mistral_contrastive(&image).unwrap();
        assert_eq!(mlxcel_core::array_shape(&array), vec![1, 28, 448, 3]);
        let values = mlxcel_core::utils::array_to_vec_f32(&array);
        for (value, expected) in values[..3].iter().zip([1.9303361, -1.7520971, 0.33994877]) {
            assert!((value - expected).abs() <= 1e-6);
        }
    }

    #[test]
    fn u16_images_scale_by_their_dtype_range() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let image = DynamicImage::ImageRgb16(
            image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::from_raw(
                1,
                1,
                vec![u16::MAX, 32768, 0],
            )
            .unwrap(),
        );
        let array = image_to_nhwc_f32(&image);
        let values = mlxcel_core::utils::array_to_vec_f32(&array);
        assert_eq!(values[0], 1.0);
        assert!((values[1] - 32768.0 / 65535.0).abs() < 1e-6);
        assert_eq!(values[2], 0.0);
    }

    #[test]
    fn patch_alignment_uses_nearest_multiple_with_one_patch_minimum() {
        assert_eq!(size_to_patch_multiple((7, 21), 14).unwrap(), (14, 28));
        assert_eq!(size_to_patch_multiple((28, 35), 14).unwrap(), (28, 42));
    }

    #[test]
    fn convolution_permutation_is_idempotent() {
        let raw = mlxcel_core::from_slice_f32(&[0.0; 2 * 4 * 3 * 5], &[2, 4, 3, 5]);
        let converted = conv_weight_to_channels_last(&raw, 4).unwrap();
        assert_eq!(mlxcel_core::array_shape(&converted), vec![2, 3, 5, 4]);
        let twice = conv_weight_to_channels_last(&converted, 4).unwrap();
        assert_eq!(mlxcel_core::array_shape(&twice), vec![2, 3, 5, 4]);
    }

    #[test]
    fn bilinear_resize_matches_pillow_uint8_rounding() {
        let input = (0..3 * 4 * 3)
            .map(|value| (value * 7 + 11) as u8)
            .collect::<Vec<_>>();
        let input = RgbImage::from_raw(4, 3, input).unwrap();
        let output = resize_pillow_rgb8(&input, 7, 5, PillowResizeFilter::Bilinear).unwrap();
        assert_eq!(
            output.as_raw(),
            &[
                11, 18, 25, 19, 26, 33, 31, 38, 45, 43, 50, 57, 54, 61, 68, 66, 73, 80, 74, 81, 88,
                45, 52, 59, 53, 60, 67, 65, 72, 79, 77, 84, 91, 88, 95, 102, 100, 107, 114, 108,
                115, 122, 95, 102, 109, 103, 110, 117, 115, 122, 129, 127, 134, 141, 138, 145, 152,
                150, 157, 164, 158, 165, 172, 145, 152, 159, 153, 160, 167, 165, 172, 179, 177,
                184, 191, 188, 195, 192, 200, 207, 116, 208, 215, 69, 179, 186, 193, 187, 194, 201,
                199, 206, 213, 211, 218, 225, 222, 229, 218, 234, 241, 84, 242, 249, 0,
            ]
        );
    }
}
