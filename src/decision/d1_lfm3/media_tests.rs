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

//! Gates for the media markup, the grid arithmetic and the picture cap.

use super::{cap_pixels, image_markup, merged_tokens};

#[test]
fn a_grid_expands_to_its_merged_rows() {
    assert_eq!(merged_tokens((1, 8, 8), 2).unwrap(), 16);
    assert_eq!(merged_tokens((1, 16, 16), 2).unwrap(), 64);
    let error = merged_tokens((1, 3, 3), 2).unwrap_err();
    assert!(
        error.to_string().contains("multiple of merge size"),
        "{error}"
    );
    assert!(merged_tokens((0, 4, 4), 2).is_err());
    assert!(merged_tokens((1, 4, 4), 0).is_err());
}

#[test]
fn each_picture_gets_one_vision_span_around_its_placeholders() {
    let markup = image_markup(&[(1, 4, 4), (1, 2, 2)], 2).unwrap();
    assert_eq!(
        markup,
        format!(
            "<|vision_start|>{}<|vision_end|><|vision_start|>{}<|vision_end|>",
            "<|image|>".repeat(4),
            "<|image|>"
        )
    );
}

#[test]
fn the_cap_leaves_a_small_picture_and_scales_a_large_one() {
    let small = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(20, 10, |_, _| {
        image::Rgb([255, 0, 0])
    }));
    let capped = cap_pixels(&small, 1000);
    assert_eq!((capped.width(), capped.height()), (20, 10));

    let large = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(200, 100, |_, _| {
        image::Rgb([0, 255, 0])
    }));
    let capped = cap_pixels(&large, 10_000);
    let area = u64::from(capped.width()) * u64::from(capped.height());
    assert!(area <= 10_000, "area {area}");
    let aspect = i64::from(capped.width()) - 2 * i64::from(capped.height());
    assert!(aspect.abs() <= 2, "aspect drift {aspect}");
}
