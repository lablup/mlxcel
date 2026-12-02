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

// `expect_err` requires Debug on the Ok payload, which MLX arrays do not
// implement; these are all error-path assertions.
#![allow(clippy::err_expect)]

use image::{DynamicImage, Rgb, RgbImage};

use super::*;

fn processor() -> Lfm3VlProcessor {
    Lfm3VlProcessor::new(16, 2, 2, 65_536, 16_777_216, Lfm3VlVideoConfig::default())
}

/// A processor whose bounds leave a 32x32 input at its own size.
fn tiny_processor() -> Lfm3VlProcessor {
    Lfm3VlProcessor::new(
        16,
        2,
        2,
        1024,
        1_000_000,
        Lfm3VlVideoConfig {
            min_pixels: 1024,
            max_pixels: 1_000_000,
            ..Lfm3VlVideoConfig::default()
        },
    )
}

/// 32x32 image whose top-left 16x16 patch is `color` and the rest white.
fn top_left_patch(color: [u8; 3]) -> DynamicImage {
    let mut image = RgbImage::from_pixel(32, 32, Rgb([255, 255, 255]));
    for y in 0..16 {
        for x in 0..16 {
            image.put_pixel(x, y, Rgb(color));
        }
    }
    DynamicImage::ImageRgb8(image)
}

fn extract_f32(arr: &mlxcel_core::MlxArray) -> Vec<f32> {
    let f = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&f);
    mlxcel_core::array_to_raw_bytes(&f)
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

fn normalized(value: u8) -> f32 {
    (value as f32 / 255.0 - 0.5) / 0.5
}

fn solid(width: u32, height: u32) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_pixel(width, height, Rgb([120, 30, 200])))
}

#[test]
fn image_grids_and_pixel_shapes_match_the_reference_resize() {
    let processor = processor();
    let cases = [
        // (input, expected target, expected grid_h, expected grid_w)
        ((224u32, 224u32), (256u32, 256u32), 16, 16),
        ((177, 100), (352, 224), 14, 22),
        ((1280, 720), (1280, 704), 44, 80),
    ];
    let images = cases
        .iter()
        .map(|((w, h), _, _, _)| solid(*w, *h))
        .collect::<Vec<_>>();
    let (pixels, grids) = processor.preprocess_images(&images).unwrap();
    let patch_dim = 3 * 2 * 16 * 16;
    let expected_rows = cases.iter().map(|(_, _, gh, gw)| gh * gw).sum::<usize>();
    assert_eq!(
        mlxcel_core::array_shape(&pixels),
        vec![expected_rows as i32, patch_dim]
    );
    for (grid, (_, _, gh, gw)) in grids.iter().zip(cases.iter()) {
        assert_eq!(*grid, (1, *gh as i32, *gw as i32));
        // One merged token per 2x2 block.
        let tokens = (grid.1 * grid.2 / 4) as usize;
        assert_eq!(tokens, *gh * *gw / 4);
    }
}

#[test]
fn patch_rows_use_channel_slowest_then_temporal_feature_order() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let processor = tiny_processor();
    let red = [200u8, 100, 50];
    let (pixels, grids) = processor.preprocess_images(&[top_left_patch(red)]).unwrap();
    assert_eq!(grids, vec![(1, 2, 2)]);
    let values = extract_f32(&pixels);
    let patch_dim = 3 * 2 * 16 * 16;
    assert_eq!(values.len(), 4 * patch_dim);
    // Row 0 is the top-left 16x16 patch in channel-slowest order:
    // [c0 temporal0, c0 temporal1, c1 temporal0, c1 temporal1, ...].
    assert!((values[0] - normalized(red[0])).abs() < 1e-4);
    // The duplicated temporal slot repeats the same frame.
    assert!((values[256] - normalized(red[0])).abs() < 1e-4);
    assert!((values[512] - normalized(red[1])).abs() < 1e-4);
    assert!((values[512 + 256] - normalized(red[1])).abs() < 1e-4);
    assert!((values[1024] - normalized(red[2])).abs() < 1e-4);
    // Row 1 is the block's top-right patch, which is white.
    assert!((values[patch_dim] - normalized(255)).abs() < 1e-4);
    // Block order: row 2 is the bottom-left patch of block (0,0), white.
    assert!((values[2 * patch_dim] - normalized(255)).abs() < 1e-4);
}

#[test]
fn video_patch_rows_put_temporal_groups_first() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let processor = tiny_processor();
    let frames = vec![
        top_left_patch([255, 0, 0]),
        top_left_patch([0, 255, 0]),
        top_left_patch([0, 0, 255]),
        top_left_patch([255, 255, 0]),
    ];
    let (pixels, grids) = processor.preprocess_videos(&[frames]).unwrap();
    assert_eq!(grids, vec![(2, 2, 2)]);
    let values = extract_f32(&pixels);
    let patch_dim = 3 * 2 * 16 * 16;
    // Group 0 starts at row 0 with frame 0 (red), group 1 at row 4 with
    // frame 2 (blue).
    assert!((values[0] - normalized(255)).abs() < 1e-4);
    assert!((values[512] - normalized(0)).abs() < 1e-4);
    let group1_row0 = 4 * patch_dim;
    assert!((values[group1_row0] - normalized(0)).abs() < 1e-4);
    assert!((values[group1_row0 + 1024] - normalized(255)).abs() < 1e-4);
}

#[test]
fn image_aspect_ratio_above_200_is_rejected() {
    let processor = processor();
    let err = processor
        .preprocess_images(&[solid(20_000, 50)])
        .err()
        .expect("expected an error");
    assert!(err.contains("exceeds 200"), "{err}");
}

#[test]
fn video_sampling_for_a_30fps_seven_frame_clip_at_2fps() {
    let indices = sample_frame_indices(7, 30.0, 2.0, 4, 768).unwrap();
    assert_eq!(indices, vec![0, 2, 4, 6]);
    let seconds = group_seconds(&indices, 30.0, 2);
    assert_eq!(seconds.len(), 2);
    assert!((seconds[0] - 1.0 / 30.0).abs() < 1e-9);
    assert!((seconds[1] - 5.0 / 30.0).abs() < 1e-9);
    // The rendered marker text uses one decimal place.
    assert_eq!(format!("{:.1}", seconds[0]), "0.0");
    assert_eq!(format!("{:.1}", seconds[1]), "0.2");
}

#[test]
fn video_sampling_pads_an_odd_count_and_never_drops_frames() {
    // 10 frames at 10 fps and a 5 fps target ask for 5 frames; the count is
    // kept (not floored to the temporal patch size) and padded to 6 later.
    let indices = sample_frame_indices(10, 10.0, 5.0, 4, 768).unwrap();
    assert_eq!(indices, vec![0, 2, 4, 7, 9]);
    let seconds = group_seconds(&indices, 10.0, 2);
    // [0,2], [4,7], [9,9] after repeating the final index.
    assert_eq!(seconds.len(), 3);
    assert!((seconds[2] - 9.0 / 10.0).abs() < 1e-9);
}

#[test]
fn video_unsupported_fps_and_short_clips_are_rejected() {
    assert!(sample_frame_indices(7, 0.0, 2.0, 4, 768).is_err());
    assert!(sample_frame_indices(7, 30.0, 0.0, 4, 768).is_err());
    assert!(sample_frame_indices(1, 30.0, 2.0, 4, 768).is_err());
}

#[test]
fn video_preprocess_reports_temporal_groups_and_pads_odd_frames() {
    let processor = processor();
    let frames = (0..5).map(|i| solid(48 + i, 64)).collect::<Vec<_>>();
    let (pixels, grids) = processor.preprocess_videos(&[frames]).unwrap();
    // 5 frames pad to 6 -> 3 temporal groups at a 64x64 target (4x4 patches).
    assert_eq!(grids, vec![(3, 4, 4)]);
    assert_eq!(
        mlxcel_core::array_shape(&pixels),
        vec![3 * 4 * 4, 3 * 2 * 16 * 16]
    );
}

#[test]
fn video_preprocess_rejects_a_gigapixel_aspect_and_one_frame() {
    let processor = processor();
    let wide = (0..4).map(|_| solid(20_000, 40)).collect::<Vec<_>>();
    let err = processor
        .preprocess_videos(&[wide])
        .err()
        .expect("expected an error");
    assert!(err.contains("exceeds 200"), "{err}");
    let one = vec![solid(64, 64)];
    let err = processor
        .preprocess_videos(&[one])
        .err()
        .expect("expected an error");
    assert!(err.contains("at least 2 frames"), "{err}");
}

#[test]
fn video_target_size_upscales_a_small_edge_before_rounding() {
    // A 20x300 clip upscales its short edge to one 32-pixel factor first,
    // giving 32x480, and both edges are already multiples of 32.
    let (h, w) = video_target_size(4, 20, 300, 16, 2, 2, 4096, 25_165_824).unwrap();
    assert_eq!((h, w), (32, 480));
}
