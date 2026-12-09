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

//! Expected sizes, crops and checksums come from upstream `prepare_reference`
//! (`tests/fixtures/flux3/generate_flux3_unit_fixtures.py`, mlx-vlm e8035ae)
//! on the synthetic picture [`picture`].

use image::{DynamicImage, Rgb, RgbImage, RgbaImage};

use super::*;

/// Pixel `(x, y)` = `((7x + 13y) % 256, (3x + 5y) % 256, (x + y) % 256)`.
fn picture(w: u32, h: u32) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(w, h, |x, y| {
        Rgb([
            ((x * 7 + y * 13) % 256) as u8,
            ((x * 3 + y * 5) % 256) as u8,
            ((x + y) % 256) as u8,
        ])
    }))
}

/// `sum(pixel[i] * (i % 9973))` over the HWC bytes.
fn checksum(image: &RgbImage) -> i64 {
    image
        .as_raw()
        .iter()
        .enumerate()
        .map(|(i, &v)| i64::from(v) * (i as i64 % 9973))
        .sum()
}

/// `(source size, single canvas, crop, multi size)` from upstream.
const GEOMETRY: &[((u32, u32), (u32, u32), Option<CropBox>, (u32, u32))] = &[
    ((512, 512), (512, 512), None, (512, 512)),
    ((20, 18), (64, 64), Some((22, 23, 42, 41)), (16, 16)),
    ((10, 7), (64, 64), Some((27, 28, 37, 35)), (16, 16)),
    (
        (1000, 750),
        (1008, 752),
        Some((4, 1, 1004, 751)),
        (992, 736),
    ),
    ((5000, 100), (4096, 96), Some((0, 7, 4096, 89)), (4992, 96)),
    ((3000, 2000), (2496, 1664), None, (1248, 832)),
];

#[test]
fn reference_sizes_match_upstream() {
    for &(size, canvas, crop, multi) in GEOMETRY {
        let single = single_geometry(size.0, size.1);
        assert_eq!(single.canvas, canvas, "{size:?} canvas");
        assert_eq!(single.crop(), crop, "{size:?} crop");
        assert_eq!(
            default_edit_size(size.0, size.1),
            canvas,
            "{size:?} default"
        );
        let ((rw, rh), (l, t, r, b)) = multi_geometry(size.0, size.1);
        assert!(rw >= r && rh >= b, "{size:?} crop inside the resized image");
        assert_eq!((r - l, b - t), multi, "{size:?} multi");
    }
}

#[test]
fn single_canvases_stay_within_the_pixel_budget() {
    for (w, h) in [
        (1, 1),
        (1, 9000),
        (4096, 4096),
        (2049, 2049),
        (7000, 3),
        (16, 16),
    ] {
        let g = single_geometry(w, h);
        assert!(
            g.canvas.0.is_multiple_of(16) && g.canvas.1.is_multiple_of(16),
            "{w}x{h}"
        );
        assert!((64..=4096).contains(&g.canvas.0) && (64..=4096).contains(&g.canvas.1));
        assert!(u64::from(g.canvas.0) * u64::from(g.canvas.1) <= 4 * 1024 * 1024);
        assert!(g.fit.0 <= g.canvas.0 && g.fit.1 <= g.canvas.1);
    }
}

#[test]
fn padded_pixels_match_upstream() {
    // Sources that need no resize, so the bytes are upstream's exactly:
    // reflect padding (20x18, 1000x750), symmetric padding below 17 px (10x7),
    // and no padding (512x512).
    for (size, want) in [
        ((512, 512), 498_798_440_851_i64),
        ((20, 18), 4_052_491_028),
        ((10, 7), 1_948_614_504),
        ((1000, 750), 1_445_630_626_294),
    ] {
        let prepared = prepare_reference(&picture(size.0, size.1), false);
        assert_eq!(checksum(&prepared.image), want, "{size:?}");
    }
}

#[test]
fn the_crop_recovers_the_unpadded_reference() {
    let source = picture(20, 18);
    let prepared = prepare_reference(&source, false);
    let (l, t, r, b) = prepared.crop.unwrap();
    let back = image::imageops::crop_imm(&prepared.image, l, t, r - l, b - t).to_image();
    assert_eq!(back, source.to_rgb8());
}

#[test]
fn several_references_are_center_cropped_to_multiples_of_16() {
    let prepared = prepare_reference(&picture(20, 18), true);
    assert_eq!(prepared.image.dimensions(), (16, 16));
    assert!(prepared.crop.is_none());
    // (20 % 16) / 2 = 2 columns and (18 % 16) / 2 = 1 row are cut on the left
    // and top.
    assert_eq!(
        prepared.image.get_pixel(0, 0),
        picture(20, 18).to_rgb8().get_pixel(2, 1)
    );
}

#[test]
fn a_transparent_reference_drops_its_alpha() {
    let rgba = DynamicImage::ImageRgba8(RgbaImage::from_fn(64, 64, |x, _| {
        image::Rgba([x as u8, 10, 20, 0])
    }));
    let prepared = prepare_reference(&rgba, false);
    assert_eq!(prepared.image.get_pixel(5, 0), &Rgb([5, 10, 20]));
}
