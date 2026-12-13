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

use std::path::PathBuf;

use super::{Glm5NextGeometry, Glm5NextProcessor, smart_resize};

fn expected_json() -> serde_json::Value {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glm5_next/expected.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("expected.json")).expect("parse")
}

/// Every `_resize_geometry` row the reference recorded.
#[test]
fn geometry_matches_the_reference_table() {
    let p = Glm5NextProcessor::default();
    let table = expected_json()["geometry"]
        .as_array()
        .expect("geometry")
        .clone();
    assert!(!table.is_empty());
    for case in table {
        let n = |k: &str| case[k].as_u64().expect(k) as usize;
        let pair = |k: &str| {
            let a = case[k].as_array().expect(k);
            (
                a[0].as_u64().unwrap() as usize,
                a[1].as_u64().unwrap() as usize,
            )
        };
        let mut proc = p.clone();
        proc.min_image_tokens = n("min_image_tokens");
        let g = proc
            .geometry(n("frames"), n("height"), n("width"), n("max_image_tokens"))
            .expect("geometry");
        let (th, tw) = pair("target");
        let (ch, cw) = pair("content");
        assert_eq!(
            g,
            Glm5NextGeometry {
                target_h: th,
                target_w: tw,
                content_h: ch,
                content_w: cw,
            },
            "case {case}"
        );
    }
}

#[test]
fn smart_resize_refuses_degenerate_budgets() {
    assert!(smart_resize(2, 0, 10, 2, 28, 16, 8000).is_err());
    assert!(smart_resize(2, 10, 10, 2, 28, 9000, 8000).is_err());
    // One token per frame needs 2 * 28 * 28 pixels; a budget of 0.5 tokens
    // cannot hold it.
    assert!(smart_resize(4, 1000, 1000, 2, 28, 1, 1).is_err());
}

#[test]
fn images_broadcast_one_frame_and_videos_pad_to_even() {
    let p = Glm5NextProcessor::default();
    // 112x112 is the smallest canvas the 16-token floor allows.
    let img = image::DynamicImage::new_rgb8(112, 112);
    let out = p
        .preprocess_images(std::slice::from_ref(&img))
        .expect("image");
    assert_eq!(out.grid_thw, vec![(1, 8, 8)]);
    assert_eq!(
        mlxcel_core::array_shape(&out.pixel_values),
        vec![64, 3 * 2 * 14 * 14]
    );

    let clip = vec![img.clone(), img.clone(), img];
    let out = p.preprocess_videos(&[clip]).expect("video");
    // Three frames pad to four: two temporal groups.
    assert_eq!(out.grid_thw, vec![(2, 8, 8)]);
    assert_eq!(p.tokens_per_group((2, 8, 8)), 16);
}

/// Patch rows follow `(h/m, w/m, m, m, C, T, p, p)`: the first row is the
/// top-left patch, channel 0 for both frames, then channels 1 and 2.
#[test]
fn patch_rows_follow_the_reference_flatten_order() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let p = Glm5NextProcessor {
        image_mean: [0.0; 3],
        image_std: [1.0; 3],
        rescale_factor: 1.0,
        ..Default::default()
    };
    // 112x112: an 8x8 patch grid, kept unresized. Pixel value encodes
    // (channel, x).
    let mut img = image::RgbImage::new(112, 112);
    for (x, _y, px) in img.enumerate_pixels_mut() {
        *px = image::Rgb([x as u8, 100 + x as u8, 200]);
    }
    let out = p
        .preprocess_images(&[image::DynamicImage::ImageRgb8(img)])
        .expect("image");
    mlxcel_core::eval(&out.pixel_values);
    let flat = mlxcel_core::utils::array_to_vec_f32(&out.pixel_values);
    let row = 3 * 2 * 14 * 14;
    // Row 0: patch (0, 0). Channel 0, frame 0, first pixel row: x = 0..14.
    assert_eq!(
        &flat[..14],
        &(0..14).map(|x| x as f32).collect::<Vec<_>>()[..]
    );
    // Frame 1 of channel 0 repeats frame 0.
    assert_eq!(flat[14 * 14], 0.0);
    // Channel 1 starts after both frames of channel 0.
    assert_eq!(flat[2 * 14 * 14], 100.0);
    // Row 1 is patch (0, 1) of the first 2x2 merge block: x starts at 14.
    assert_eq!(flat[row], 14.0);
    // Row 2 is patch (1, 0) of the same block: x starts at 0 again.
    assert_eq!(flat[2 * row], 0.0);
    // Row 4 starts the next merge block to the right: x = 28.
    assert_eq!(out.grid_thw, vec![(1, 8, 8)]);
    assert_eq!(flat[4 * row], 28.0);
}

/// The reference `Glm5NextVideoProcessor.sample_frames` outputs (mlx-vlm
/// 466069f5, `fps = 2`), minus its trailing duplicate on an odd count, which
/// `preprocess_videos` reproduces by padding with the last frame.
#[test]
fn video_sampling_matches_the_reference_picker() {
    let p = Glm5NextProcessor::default();
    let cases: [(usize, f64, f64, &[usize]); 7] = [
        // 4 s at 25 fps: one frame per half second, groups at 0/1/2/3 s.
        (100, 25.0, 2.0, &[0, 13, 25, 38, 50, 63, 75, 88]),
        (120, 30.0, 2.0, &[0, 15, 30, 45, 60, 75, 90, 105]),
        (30, 30.0, 2.0, &[0, 15]),
        // A short walk is respread over its own span.
        (75, 29.97, 2.0, &[0, 11, 22, 33, 45]),
        // Fewer source frames than the count: linspace over the clip.
        (5, 2.0, 2.0, &[0, 1, 2, 3]),
        (
            250,
            25.0,
            1.0,
            &[0, 25, 50, 75, 100, 125, 150, 175, 200, 225],
        ),
        (10, 1.0, 2.0, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
    ];
    for (total, source_fps, target_fps, want) in cases {
        let got = p
            .sample_video_frame_indices(total, source_fps, target_fps, 0)
            .expect("sample");
        assert_eq!(
            got, want,
            "total {total} at {source_fps} fps, target {target_fps}"
        );
    }
}

#[test]
fn video_sampling_floors_short_clips_and_refuses_bad_rates() {
    let p = Glm5NextProcessor::default();
    // The reference picks nothing for 0.1 s at 2 fps; the floor keeps frame 0.
    assert_eq!(
        p.sample_video_frame_indices(3, 30.0, 2.0, 0).unwrap(),
        vec![0]
    );
    // `--video-min-frames` raises the count.
    assert_eq!(
        p.sample_video_frame_indices(100, 25.0, 2.0, 10)
            .unwrap()
            .len(),
        10
    );
    assert!(p.sample_video_frame_indices(0, 25.0, 2.0, 0).is_err());
    assert!(p.sample_video_frame_indices(10, 0.0, 2.0, 0).is_err());
    assert!(p.sample_video_frame_indices(10, 25.0, f64::NAN, 0).is_err());
}
