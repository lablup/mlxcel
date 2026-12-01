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

//! Unit tests for the DeepSeek-V4.1 image resize plan and pixel path.
//!
//! The plan vectors below were produced from the reference
//! `plan_image_grid` (mlx-vlm `processing_deepseek_v41.py`) with the shipped
//! defaults (`patch_size = 14`, `downsample_ratio = 3`, `min_pixels = 295936`,
//! `max_image_tokens = 1024`, no aspect-ratio clamp).

use super::{
    DeepSeekV41Processor, ImageSpanType, MAX_DOWNSAMPLE_RATIO, MAX_IMAGE_TOKENS, MAX_MIN_PIXELS,
    MAX_PATCH_SIZE, ceil_div, image_token_types, num_image_tokens,
};
use crate::models::embedding_test_support::mlx_test_guard;
use mlxcel_core::utils::array_to_vec_f32;

fn processor() -> DeepSeekV41Processor {
    DeepSeekV41Processor::default()
}

fn assert_plan(width: i32, height: i32, n_h: i32, n_w: i32, best_w: i32, best_h: i32) {
    let grid = processor().plan(width, height);
    assert_eq!(
        (grid.n_llm_h, grid.n_llm_w, grid.best_w, grid.best_h),
        (n_h, n_w, best_w, best_h),
        "{width}x{height} plan diverged from mlx-vlm"
    );
    assert_eq!(num_image_tokens(n_h, n_w), n_h * (n_w + 1) + 2);
}

#[test]
fn resize_plan_matches_mlx_vlm_across_aspect_ratios() {
    // Landscape 4:3 above the minimum pixel budget: no upscale.
    assert_plan(640, 480, 12, 16, 644, 490);
    // Wide 16:9, fits the token budget after rounding to 14.
    assert_plan(1920, 1080, 23, 41, 1708, 966);
    // Square 512: same layout as 224 after the upscale.
    assert_plan(512, 512, 13, 13, 546, 546);
}

#[test]
fn resize_plan_upscales_below_the_minimum_pixel_budget() {
    // 224x224 = 50176 px < vision_min_pixels (295936): scale by
    // sqrt(295936 / 50176) and round to 14.
    assert_plan(224, 224, 13, 13, 546, 546);
    // Tall 1:4, also below the minimum.
    assert_plan(100, 400, 26, 7, 280, 1092);
}

#[test]
fn resize_plan_shrinks_a_span_that_would_exceed_max_image_tokens() {
    // 4000x3000 rounds to 4004x3010 and a 72x96 Aligner grid, whose span
    // (6986) is far above vision_max_image_tokens (1024); solve_resize_ratio
    // shrinks it to 1512x1134.
    let raw_h = ceil_div(3010 / 14, 3) as i32;
    let raw_w = ceil_div(4004 / 14, 3) as i32;
    assert!(
        num_image_tokens(raw_h, raw_w) > 1024,
        "fixture must exercise the >1024-token shrink path"
    );

    let grid = processor().plan(4000, 3000);
    assert_eq!(
        (grid.n_llm_h, grid.n_llm_w, grid.best_w, grid.best_h),
        (27, 36, 1512, 1134)
    );
    assert!(num_image_tokens(grid.n_llm_h, grid.n_llm_w) <= 1024);
}

#[test]
fn validate_rejects_out_of_range_vision_budgets() {
    let mut too_small = processor();
    too_small.max_image_tokens = 3;
    assert!(
        too_small.validate().is_err(),
        "a budget below the 4-position minimum must fail"
    );

    let mut too_large = processor();
    too_large.max_image_tokens = MAX_IMAGE_TOKENS + 1;
    assert!(too_large.validate().is_err());

    let mut huge_min_pixels = processor();
    huge_min_pixels.min_pixels = MAX_MIN_PIXELS + 1;
    assert!(huge_min_pixels.validate().is_err());

    let mut huge_patch = processor();
    huge_patch.patch_size = MAX_PATCH_SIZE + 1;
    assert!(huge_patch.validate().is_err());

    let mut huge_downsample = processor();
    huge_downsample.downsample_ratio = MAX_DOWNSAMPLE_RATIO + 1;
    assert!(huge_downsample.validate().is_err());

    for ratio in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
        let mut bad_ratio = processor();
        bad_ratio.max_wh_ratio = Some(ratio);
        assert!(
            bad_ratio.validate().is_err(),
            "ratio {ratio} must be rejected"
        );
    }

    assert!(processor().validate().is_ok());
}

#[test]
fn num_image_tokens_saturates_instead_of_overflowing() {
    assert_eq!(num_image_tokens(1, 1), 4);
    // A huge grid must clamp, not wrap into a negative span.
    assert_eq!(num_image_tokens(i32::MAX, i32::MAX), i32::MAX);
    // Negative edges contribute nothing rather than a giant `as usize` span.
    assert_eq!(num_image_tokens(-5, 7), 2);
    assert_eq!(image_token_types(-5, 7).len(), 2);
}

#[test]
fn extreme_aspect_ratios_stay_within_the_token_budget() {
    for (width, height) in [(16_384, 1), (1, 16_384), (16_384, 2), (3, 16_384)] {
        let grid = processor().plan(width, height);
        assert!(
            grid.best_w > 0 && grid.best_h > 0,
            "{width}x{height} produced a zero pixel edge: {grid:?}"
        );
        assert!(
            grid.n_llm_w > 0 && grid.n_llm_h > 0,
            "{width}x{height} produced a zero span grid: {grid:?}"
        );
        assert!(
            num_image_tokens(grid.n_llm_h, grid.n_llm_w) <= 1024,
            "{width}x{height} span exceeds vision_max_image_tokens"
        );
    }
}

#[test]
fn aspect_ratio_clamp_caps_the_wide_edge() {
    let clamped = DeepSeekV41Processor {
        max_wh_ratio: Some(2.0),
        ..DeepSeekV41Processor::default()
    };
    let grid = clamped.plan(4000, 1000);
    // The clamped image is at most 2:1, so the rendered grid cannot be wider
    // than roughly twice its height (one cell of rounding allowed).
    assert!(grid.best_w <= grid.best_h * 2 + 42, "{grid:?}");
    assert!(num_image_tokens(grid.n_llm_h, grid.n_llm_w) <= 1024);
}

#[test]
fn span_layout_is_start_images_newline_per_row_end() {
    let types = image_token_types(2, 3);
    assert_eq!(types.len() as i32, num_image_tokens(2, 3));
    assert_eq!(types.len(), 2 * (3 + 1) + 2);
    assert_eq!(types[0], ImageSpanType::Start);
    assert_eq!(*types.last().unwrap(), ImageSpanType::End);
    assert_eq!(
        &types[1..5],
        &[
            ImageSpanType::Image,
            ImageSpanType::Image,
            ImageSpanType::Image,
            ImageSpanType::NewLine,
        ]
    );
    assert_eq!(
        &types[5..9],
        &[
            ImageSpanType::Image,
            ImageSpanType::Image,
            ImageSpanType::Image,
            ImageSpanType::NewLine,
        ]
    );
    assert_eq!(
        types.iter().map(|t| t.code()).collect::<Vec<_>>(),
        vec![0, 1, 1, 1, 2, 1, 1, 1, 2, 3]
    );
}

/// Patch order is row-major across patches and channel-major inside a patch,
/// matching `reshape(3, n_vit_h, p, n_vit_w, p).transpose(1, 3, 0, 2, 4)`.
#[test]
fn patchify_is_row_major_across_patches_and_channel_major_inside() {
    let _guard = mlx_test_guard();
    // 2x2 image, patch size 1, so each patch holds one RGB pixel.
    let mut rgb = image::RgbImage::new(2, 2);
    for y in 0..2u32 {
        for x in 0..2u32 {
            rgb.put_pixel(
                x,
                y,
                image::Rgb([
                    (10 + y * 2 + x) as u8,
                    (50 + y * 2 + x) as u8,
                    (90 + y * 2 + x) as u8,
                ]),
            );
        }
    }
    let values = DeepSeekV41Processor::normalize_patchify(&rgb, 1, 2, 2);
    let norm = |v: u8| (v as f32 / 255.0 - 0.5) / 0.5;
    let expected: Vec<f32> = [(0u32, 0u32), (1, 0), (0, 1), (1, 1)]
        .into_iter()
        .flat_map(|(x, y)| {
            [
                norm((10 + y * 2 + x) as u8),
                norm((50 + y * 2 + x) as u8),
                norm((90 + y * 2 + x) as u8),
            ]
        })
        .collect();
    let actual: Vec<f32> = values;
    assert_eq!(actual.len(), expected.len());
    for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (got - want).abs() < 1e-6,
            "[{index}] got {got}, want {want}"
        );
    }
}

#[test]
fn prepare_reports_the_plan_and_patch_count() {
    let _guard = mlx_test_guard();
    let image = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
        640,
        480,
        image::Rgb([GRAY, GRAY, GRAY]),
    ));
    let prepared = processor().prepare(&image);
    assert_eq!((prepared.n_llm_h, prepared.n_llm_w), (12, 16));
    assert_eq!((prepared.n_vit_h, prepared.n_vit_w), (35, 46));
    assert_eq!(prepared.span_len(), 206);
    let shape = mlxcel_core::array_shape(&prepared.patches);
    assert_eq!(shape, vec![35 * 46, 3 * 14 * 14]);
    // Gray (127,127,127) normalizes to a constant.
    let values = array_to_vec_f32(&prepared.patches);
    let expected = (127.0_f32 / 255.0 - 0.5) / 0.5;
    assert!(values.iter().all(|v| (v - expected).abs() < 1e-6));
}

const GRAY: u8 = 127;
