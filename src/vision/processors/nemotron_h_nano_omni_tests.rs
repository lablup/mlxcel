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

//! Unit tests for the Nemotron H Nano Omni image processor.

use super::*;
use image::{DynamicImage, RgbImage};

fn make_solid_image(w: u32, h: u32, r: u8, g: u8, b: u8) -> DynamicImage {
    let mut img = RgbImage::new(w, h);
    for px in img.pixels_mut() {
        *px = image::Rgb([r, g, b]);
    }
    DynamicImage::ImageRgb8(img)
}

/// Upstream's `round(orig / patch + 0.5)` is Python's `round`, so an edge
/// that is an even multiple of the patch lands on that multiple. Expected
/// values are mlx-vlm `_compute_target_patches` (e8035ae3), `(w, h)` order.
#[test]
fn compute_target_patches_breaks_ties_to_even_like_python_round() {
    let proc = NemotronHNanoOmniImageProcessor::new(NemotronHNanoOmniProcessorConfig::default());
    // 1024 / 16 + 0.5 = 64.5 -> 64, so 64x64 patches (1024 tokens after 2x2).
    assert_eq!(proc.compute_target_patches(1024, 1024, 13312), (64, 64));
    assert_eq!(proc.compute_target_patches(480, 640, 13312), (40, 30));
    // 720 / 16 + 0.5 = 45.5 -> 46 under both rules; 1280 / 16 is even.
    assert_eq!(proc.compute_target_patches(720, 1280, 13312), (80, 46));
    // 496 / 16 + 0.5 = 31.5 -> 32 under both rules.
    assert_eq!(proc.compute_target_patches(496, 496, 13312), (32, 32));
}

#[test]
fn compute_target_patches_respects_min_floor() {
    let proc = NemotronHNanoOmniImageProcessor::with_defaults();
    // Tiny input but a generous budget should still produce at least
    // `min_num_patches` (1024 by default) when the budget allows.
    let (w_patches, h_patches) = proc.compute_target_patches(64, 64, 4096);
    assert!(
        w_patches * h_patches >= proc.config.min_num_patches,
        "expected at least min_num_patches = {}, got {} = {} * {}",
        proc.config.min_num_patches,
        w_patches * h_patches,
        w_patches,
        h_patches,
    );
}

#[test]
fn compute_target_patches_divisible_by_downsample() {
    let proc = NemotronHNanoOmniImageProcessor::with_defaults();
    // downsample_factor defaults to 2 — both dimensions must be even.
    let (w_patches, h_patches) = proc.compute_target_patches(640, 480, 4096);
    assert_eq!(w_patches % 2, 0, "w_patches {w_patches} not divisible by 2");
    assert_eq!(h_patches % 2, 0, "h_patches {h_patches} not divisible by 2");
}

#[test]
fn compute_target_patches_caps_at_budget() {
    let proc = NemotronHNanoOmniImageProcessor::with_defaults();
    // Tight budget should hold (w * h) <= budget.
    let budget = 1024;
    let (w, h) = proc.compute_target_patches(2048, 2048, budget);
    assert!(
        w * h <= budget,
        "patch count {w}*{h}={} exceeds budget {budget}",
        w * h
    );
}

#[test]
fn preprocess_returns_one_entry_per_image() {
    let proc = NemotronHNanoOmniImageProcessor::with_defaults();
    let images = vec![
        make_solid_image(224, 224, 255, 0, 0),
        make_solid_image(112, 112, 0, 255, 0),
    ];
    let processed = proc.preprocess_batch(&images);
    assert_eq!(processed.len(), 2);
    for entry in &processed {
        let shape = mlxcel_core::array_shape(entry.pixel_values.as_ref().unwrap());
        assert_eq!(shape.len(), 4);
        assert_eq!(shape[0], 1, "batch dim must be 1, got {shape:?}");
        assert_eq!(shape[1], 3, "must be channel-first, got {shape:?}");
        assert!(shape[2] > 0 && shape[3] > 0);
        assert!(entry.num_tokens > 0);
        assert_eq!(
            entry.patch_grid.0 * proc.config.patch_size,
            shape[2] as usize,
            "patch_grid.h * patch_size must match H"
        );
        assert_eq!(
            entry.patch_grid.1 * proc.config.patch_size,
            shape[3] as usize,
            "patch_grid.w * patch_size must match W"
        );
    }
}

#[test]
fn preprocess_normalizes_pixels() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let proc = NemotronHNanoOmniImageProcessor::with_defaults();
    // Pure-red 224x224 patch — channel 0 should become
    // (1.0 - mean[0]) / std[0]; channels 1/2 should be -mean[c] / std[c].
    let image = make_solid_image(224, 224, 255, 0, 0);
    let processed = proc.preprocess_batch(&[image]);
    let entry = processed.into_iter().next().unwrap();

    let pixel_values = entry.pixel_values.as_ref().unwrap();
    // Read first element of each channel.
    mlxcel_core::eval(pixel_values);
    let shape = mlxcel_core::array_shape(pixel_values);
    let h = shape[2];
    let w = shape[3];

    let cfg = NemotronHNanoOmniProcessorConfig::default();
    let expected_r = (1.0 - cfg.norm_mean[0]) / cfg.norm_std[0];
    let expected_g = (0.0 - cfg.norm_mean[1]) / cfg.norm_std[1];
    let expected_b = (0.0 - cfg.norm_mean[2]) / cfg.norm_std[2];

    let r_pixel = mlxcel_core::slice(pixel_values, &[0, 0, 0, 0], &[1, 1, 1, 1]);
    let g_pixel = mlxcel_core::slice(pixel_values, &[0, 1, 0, 0], &[1, 2, 1, 1]);
    let b_pixel = mlxcel_core::slice(pixel_values, &[0, 2, 0, 0], &[1, 3, 1, 1]);
    let r_pixel = mlxcel_core::reshape(&r_pixel, &[1]);
    let g_pixel = mlxcel_core::reshape(&g_pixel, &[1]);
    let b_pixel = mlxcel_core::reshape(&b_pixel, &[1]);

    let r = read_first_f32(&r_pixel);
    let g = read_first_f32(&g_pixel);
    let b = read_first_f32(&b_pixel);

    let _ = (h, w);
    assert!(
        (r - expected_r).abs() < 1e-3,
        "R: got {r}, expected {expected_r}"
    );
    assert!(
        (g - expected_g).abs() < 1e-3,
        "G: got {g}, expected {expected_g}"
    );
    assert!(
        (b - expected_b).abs() < 1e-3,
        "B: got {b}, expected {expected_b}"
    );
}

fn read_first_f32(arr: &mlxcel_core::UniquePtr<mlxcel_core::MlxArray>) -> f32 {
    let raw = arr.as_ref().unwrap();
    mlxcel_core::eval(raw);
    let casted = mlxcel_core::astype(raw, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&casted);
    mlxcel_core::item_f32(casted.as_ref().unwrap())
}

/// Resize must run the shared float32 antialiased bicubic matrix on the
/// unrounded `[0, 255]` pixels, not PIL's u8 clipping path. This checks the
/// result against an independent host contraction of `interp_matrix` and
/// confirms it differs from the old CatmullRom u8 result.
#[test]
fn resize_is_float_antialiased_bicubic() {
    // A trapezoidal ramp: the red channel ramps up to 255 over four pixels,
    // holds, then ramps back down. The u8 CatmullRom path clips the bicubic
    // ringing at 255, while the float path keeps it, so the two arms cannot
    // agree by rounding alone.
    let src = RgbImage::from_fn(64, 64, |x, y| {
        let x = x as i32;
        let red: i32 = if x < 4 {
            x * 85
        } else if x < 28 {
            255
        } else {
            255 - (x - 28) * 85
        };
        image::Rgb([
            red.clamp(0, 255) as u8,
            (y * 4) as u8,
            (((x + y as i32) * 2) % 256) as u8,
        ])
    });

    let proc = NemotronHNanoOmniImageProcessor::with_defaults();
    let out = proc.resize_float_bicubic(&src, 32, 32);
    assert_eq!(out.len(), 32 * 32 * 3);

    // Independent host contraction: height first, then width.
    let w_h = interp_matrix(64, 32, ResampleKernel::Cubic, true);
    let w_w = interp_matrix(64, 32, ResampleKernel::Cubic, true);
    let mut tmp = vec![0.0f32; 32 * 64 * 3];
    for oh in 0..32 {
        for iw in 0..64 {
            for c in 0..3 {
                let mut sum = 0.0f32;
                for ih in 0..64 {
                    sum += w_h[oh * 64 + ih] * src.get_pixel(iw as u32, ih as u32)[c] as f32;
                }
                tmp[(oh * 64 + iw) * 3 + c] = sum;
            }
        }
    }
    let mut expected = vec![0.0f32; 32 * 32 * 3];
    for oh in 0..32 {
        for ow in 0..32 {
            for c in 0..3 {
                let mut sum = 0.0f32;
                for iw in 0..64 {
                    sum += w_w[ow * 64 + iw] * tmp[(oh * 64 + iw) * 3 + c];
                }
                expected[(oh * 32 + ow) * 3 + c] = sum;
            }
        }
    }

    let max_raw_diff = out
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_raw_diff < 1e-4,
        "float resize must equal the interp_matrix product, max |diff| {max_raw_diff}"
    );

    // The previous path resized the u8 image with CatmullRom, which rounds and
    // clips before normalization.
    let old = DynamicImage::ImageRgb8(src)
        .resize_exact(32, 32, image::imageops::FilterType::CatmullRom)
        .to_rgb8();
    let mut max_normalized_diff = 0.0f32;
    for y in 0..32 {
        for x in 0..32 {
            for c in 0..3 {
                let diff =
                    (out[(y * 32 + x) * 3 + c] - old.get_pixel(x as u32, y as u32)[c] as f32).abs()
                        / 255.0;
                max_normalized_diff = max_normalized_diff.max(diff);
            }
        }
    }
    assert!(
        max_normalized_diff > 0.5 / 255.0,
        "float antialiased resize must differ from the CatmullRom u8 result, \
         max normalized diff {max_normalized_diff}"
    );
}
