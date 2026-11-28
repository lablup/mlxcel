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

//! d1-omni image layout and resize, pinned against mlx-vlm's `vision.py`.

use super::super::mod_tests::{cats, fixture};
use super::{Layout, TILE_RATIOS, image_tokens, layout, preprocess, resize};

#[test]
fn tile_ratios_are_upstreams_sorted_set() {
    let mut expected: Vec<(usize, usize)> = Vec::new();
    for n in 2..=10 {
        for x in 1..=n {
            for y in 1..=n {
                if (2..=10).contains(&(x * y)) && !expected.contains(&(x, y)) {
                    expected.push((x, y));
                }
            }
        }
    }
    let mut ours = TILE_RATIOS.to_vec();
    ours.sort_unstable();
    expected.sort_unstable();
    assert_eq!(ours, expected);
    assert!(
        TILE_RATIOS
            .windows(2)
            .all(|w| w[0].0 * w[0].1 <= w[1].0 * w[1].1)
    );
}

#[test]
fn layouts_match_upstream() {
    for case in fixture()["layouts"].as_array().expect("layouts") {
        let (width, height) = (
            case["width"].as_u64().unwrap() as usize,
            case["height"].as_u64().unwrap() as usize,
        );
        let grid = &case["grid"];
        let thumbnail = &case["thumbnail"];
        let want = Layout {
            grid: (
                grid[0].as_u64().unwrap() as usize,
                grid[1].as_u64().unwrap() as usize,
            ),
            thumbnail: (
                thumbnail[0].as_u64().unwrap() as usize,
                thumbnail[1].as_u64().unwrap() as usize,
            ),
            tiled: case["tiled"].as_bool().unwrap(),
        };
        assert_eq!(layout(width, height), Some(want), "{width}x{height}");
    }
    assert_eq!(layout(0, 10), None);
}

/// The width-then-height integer resize reproduces torchvision's uint8
/// antialiased bilinear bit for bit, downscaling and upscaling.
#[test]
fn resize_matches_upstream_taps() {
    let fixture = fixture();
    let expected = &fixture["resize"];
    let rgb = cats().to_rgb8();
    let (width, height) = (rgb.width() as usize, rgb.height() as usize);
    let pixels = rgb.into_raw();
    let down = resize(&pixels, (height, width), 224, 288);
    let sum: u64 = down.iter().map(|&v| u64::from(v)).sum();
    assert_eq!(sum, expected["cats_224x288_sum"].as_u64().unwrap());
    let first: Vec<u64> = down[..24].iter().map(|&v| u64::from(v)).collect();
    let want: Vec<u64> =
        serde_json::from_value(expected["cats_224x288_first_row"].clone()).unwrap();
    assert_eq!(first, want);
    let center_start = (112 * 288 + 140) * 3;
    let center: Vec<u64> = down[center_start..center_start + 12]
        .iter()
        .map(|&v| u64::from(v))
        .collect();
    let want: Vec<u64> = serde_json::from_value(expected["cats_224x288_center"].clone()).unwrap();
    assert_eq!(center, want);

    let mut crop = Vec::with_capacity(37 * 53 * 3);
    for y in 0..37 {
        crop.extend_from_slice(&pixels[y * width * 3..(y * width + 53) * 3]);
    }
    let up = resize(&crop, (37, 53), 64, 96);
    let sum: u64 = up.iter().map(|&v| u64::from(v)).sum();
    assert_eq!(sum, expected["crop_upscale_64x96_sum"].as_u64().unwrap());
    let first: Vec<u64> = up[..24].iter().map(|&v| u64::from(v)).collect();
    let want: Vec<u64> =
        serde_json::from_value(expected["crop_upscale_64x96_first_row"].clone()).unwrap();
    assert_eq!(first, want);
}

#[test]
fn the_cats_prefix_length_matches_upstream() {
    let want = fixture()["prefixes"]["cats"]["length"].as_u64().unwrap() as usize;
    assert_eq!(image_tokens(640, 480), Some(want));
    let crops = preprocess(&cats()).expect("crops");
    assert_eq!(crops.len(), 1);
    assert_eq!(crops[0].grid, (26, 36));
    assert_eq!(crops[0].patches.len(), 26 * 36 * 768);
    // A tiled frame: eight tiles of 256 tokens and a thumbnail.
    let tiled = layout(1920, 1080).expect("layout");
    assert!(tiled.tiled);
    assert_eq!(
        image_tokens(1920, 1080),
        Some(8 * 256 + (tiled.thumbnail.0 / 32) * (tiled.thumbnail.1 / 32))
    );
}

/// Past an aspect ratio of about 256:1 the smart resize stops bounding the
/// thumbnail: a 1 x 400000 strip still fits the 16384 positions but makes
/// one crop of about 40000 patches. `check_image` refuses it and passes every image
/// whose crops stay within the trained 256 tokens unchanged.
#[test]
fn check_image_refuses_a_crop_past_the_token_range() {
    use super::{MAX_CROP_TOKENS, check_image};
    let strip = image_tokens(400_000, 1).expect("layout");
    assert!(
        strip <= 16_384 - 64,
        "the strip passes the length check: {strip}"
    );
    let error = check_image(400_000, 1).expect_err("the strip is refused");
    assert!(error.contains("10119 positions"), "{error}");
    assert!(check_image(1, 400_000).is_err());
    assert_eq!(check_image(0, 10), Err("empty image".to_string()));
    for (width, height) in [(640, 480), (1920, 1080), (8192, 32), (1, 1), (4000, 4000)] {
        assert_eq!(
            check_image(width, height).ok(),
            image_tokens(width, height),
            "{width}x{height}"
        );
    }
    // The widest strip the trained range admits is still accepted.
    let widest = (1..=1024usize)
        .map(|ratio| (ratio * 64, 64))
        .take_while(|&(w, h)| check_image(w, h).is_ok())
        .last()
        .expect("square-ish strips pass");
    assert!(widest.0 / widest.1 >= 200, "{widest:?}");
    assert!(
        image_tokens(widest.0, widest.1).expect("layout") <= 10 * MAX_CROP_TOKENS + MAX_CROP_TOKENS
    );
}
