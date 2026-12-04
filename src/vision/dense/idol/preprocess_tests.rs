// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
use super::*;
use image::Rgba;

/// Pillow 13.0.0 outputs from `tests/fixtures/idol/generate_pillow_cases.py`:
/// `name mode WxH v,v,...` per line.
const CASES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/idol/pillow_cases.txt"
));

fn case(name: &str) -> (u32, u32, Vec<u8>) {
    let line = CASES
        .lines()
        .find(|line| line.split(' ').next() == Some(name))
        .unwrap_or_else(|| panic!("missing case {name}"));
    let fields: Vec<&str> = line.split(' ').collect();
    let (w, h) = fields[2].split_once('x').unwrap();
    let data = fields[3].split(',').map(|v| v.parse().unwrap()).collect();
    (w.parse().unwrap(), h.parse().unwrap(), data)
}

/// The generator's test pattern: RGB from the pixel coordinates, alpha from `alpha`.
fn pattern(w: u32, h: u32, alpha: impl Fn(i64, i64) -> u8) -> RgbaImage {
    RgbaImage::from_fn(w, h, |x, y| {
        let (x, y) = (i64::from(x), i64::from(y));
        Rgba([
            ((x * 37 + y * 11) % 256) as u8,
            ((x * 5 + y * 53 + 7) % 256) as u8,
            ((x * y * 3 + 101) % 256) as u8,
            alpha(x, y),
        ])
    })
}

fn soft(x: i64, y: i64) -> u8 {
    (255 - ((x - 3).abs() + (y - 2).abs()) * 60).clamp(0, 255) as u8
}

/// A translucent rectangle (alpha 94 to 254) in a 24 x 16 image.
fn edge(x: i64, y: i64) -> u8 {
    if (5..=20).contains(&x) && (3..=14).contains(&y) {
        (40 + 9 * x + 5 * y).clamp(0, 254) as u8
    } else {
        0
    }
}

fn blob(x: i64, y: i64) -> u8 {
    let (dx, dy) = ((x - 14) as f64, (y - 9) as f64);
    if dx * dx / 64.0 + dy * dy / 25.0 <= 1.0 {
        200
    } else {
        0
    }
}

#[test]
fn generated_patterns_match_the_fixture_sources() {
    for (name, image) in [
        ("src_soft", pattern(7, 5, soft)),
        ("src_tall", pattern(4, 12, |_, _| 255)),
        ("blob_src", pattern(30, 20, blob)),
        ("edge_src", pattern(24, 16, edge)),
    ] {
        let (w, h, data) = case(name);
        assert_eq!((w, h), image.dimensions(), "{name}");
        assert_eq!(image.as_raw(), &data, "{name}");
    }
}

#[test]
fn rgba_lanczos_resize_matches_pillow() {
    let soft_image = pattern(7, 5, soft);
    // Downscale and upscale with a soft alpha (premultiplied path), then a tall
    // opaque image whose height shrinks more than twice its width: Pillow
    // runs the vertical pass first there.
    for (name, source) in [
        ("soft_4x3", &soft_image),
        ("soft_11x8", &soft_image),
        ("soft_7x5", &soft_image),
        ("tall_3x5", &pattern(4, 12, |_, _| 255)),
    ] {
        let (w, h, expected) = case(name);
        let got = resize_pillow_rgba8(source, w, h, PillowResizeFilter::Lanczos).unwrap();
        assert_eq!(got.as_raw(), &expected, "{name}");
    }
}

#[test]
fn preprocess_matches_upstream_for_both_modes() {
    let source = pattern(30, 20, blob);
    assert!(has_real_alpha(&source));
    for (name, margin) in [("blob_synthetic_16", 1.2), ("blob_real_16", 1.7)] {
        let resized = resize_short_side(&source, 16).unwrap();
        assert_eq!(resized.dimensions(), (24, 16));
        let got = finish(resized, 16, margin).unwrap();
        let (_, _, expected) = case(name);
        assert_eq!(got.as_raw(), &expected, "{name}");
    }
    assert_eq!(crop_margin_for("synthetic").unwrap(), 1.2);
    assert_eq!(crop_margin_for("real").unwrap(), 1.7);
}

#[test]
fn same_size_rgba_resize_is_a_copy_like_pillow() {
    // `Image.resize` to the current size returns `self.copy()`; the RGBa
    // round trip would move 29 of the 30 translucent pixels here.
    let soft_image = pattern(7, 5, soft);
    let (_, _, expected) = case("soft_7x5");
    assert_eq!(soft_image.as_raw(), &expected);
    let got = resize_pillow_rgba8(&soft_image, 7, 5, PillowResizeFilter::Lanczos).unwrap();
    assert_eq!(got.as_raw(), &expected);
    // A 1 x 1 translucent pixel takes the same shortcut.
    let dot = RgbaImage::from_pixel(1, 1, Rgba([101, 7, 200, 15]));
    let got = resize_pillow_rgba8(&dot, 1, 1, PillowResizeFilter::Lanczos).unwrap();
    assert_eq!(got.as_raw(), dot.as_raw());
    assert!(resize_pillow_rgba8(&dot, 0, 1, PillowResizeFilter::Lanczos).is_err());
}

#[test]
fn preprocess_matches_upstream_when_a_resize_keeps_the_size() {
    // The short side is already 16, and the synthetic crop is exactly 16
    // square, so both of upstream's resizes are size-preserving copies.
    let source = pattern(24, 16, edge);
    assert!(has_real_alpha(&source));
    let resized = resize_short_side(&source, 16).unwrap();
    assert_eq!(resized.as_raw(), source.as_raw());
    let mut eroded = resized.clone();
    erode_alpha(&mut eroded);
    assert_eq!(crop_box(&eroded, 1.2).unwrap(), [4, 0, 20, 16]);
    for (name, margin) in [("edge_synthetic_16", 1.2), ("edge_real_16", 1.7)] {
        let got = finish(resize_short_side(&source, 16).unwrap(), 16, margin).unwrap();
        let (_, _, expected) = case(name);
        assert_eq!(got.as_raw(), &expected, "{name}");
    }
}

#[test]
fn crop_geometry_follows_the_alpha_bounding_box() {
    // Object spans x 10..=29 and y 5..=14 (20 x 10): square side 20 * margin
    // around the centre (19.5, 9.5), truncated like Python int().
    let mut image = RgbaImage::new(40, 30);
    for y in 5..=14 {
        for x in 10..=29 {
            image.put_pixel(x, y, Rgba([255, 255, 255, 255]));
        }
    }
    // Bounding box (10, 5)-(29, 14): extent max(1, 19, 9) = 19.
    assert_eq!(crop_box(&image, 1.2).unwrap(), [8, -1, 30, 20]);
    assert_eq!(crop_box(&image, 1.7).unwrap(), [3, -6, 35, 25]);
    // A single pixel still gets a box from max(1, 0, 0).
    let mut dot = RgbaImage::new(5, 5);
    dot.put_pixel(2, 2, Rgba([1, 2, 3, 4]));
    assert_eq!(crop_box(&dot, 1.2).unwrap(), [1, 1, 2, 2]);
    // Out-of-image pixels of the crop are transparent black.
    let cropped = crop(&dot, [-1, -1, 4, 4]).unwrap();
    assert_eq!(cropped.dimensions(), (5, 5));
    assert_eq!(cropped.get_pixel(0, 0), &Rgba([0, 0, 0, 0]));
    assert_eq!(cropped.get_pixel(3, 3), &Rgba([1, 2, 3, 4]));
}

#[test]
fn empty_alpha_is_an_error_even_after_erosion() {
    let clear = RgbaImage::new(8, 8);
    let error = finish(clear, 16, 1.2).unwrap_err().to_string();
    assert_eq!(
        error,
        "no object found in the image (the alpha channel is empty)"
    );
    // A one-pixel object disappears under the 3x3 minimum filter.
    let mut speck = RgbaImage::new(8, 8);
    speck.put_pixel(4, 4, Rgba([9, 9, 9, 255]));
    assert!(finish(speck, 16, 1.2).is_err());
}

#[test]
fn erosion_is_a_3x3_minimum_with_replicated_edges() {
    let mut image = RgbaImage::from_pixel(4, 3, Rgba([0, 0, 0, 200]));
    image.put_pixel(0, 0, Rgba([0, 0, 0, 10]));
    erode_alpha(&mut image);
    let alpha: Vec<u8> = image.pixels().map(|p| p[3]).collect();
    // The corner's minimum reaches its 3x3 neighbourhood only.
    assert_eq!(
        alpha,
        [10, 10, 200, 200, 10, 10, 200, 200, 200, 200, 200, 200]
    );
}

#[test]
fn composite_uses_pillow_div255_rounding() {
    let image = RgbaImage::from_fn(3, 1, |x, _| match x {
        0 => Rgba([255, 128, 1, 255]),
        1 => Rgba([255, 128, 1, 128]),
        _ => Rgba([255, 128, 1, 0]),
    });
    let rgb = composite_on_black(&image);
    assert_eq!(rgb.as_raw(), &[255, 128, 1, 128, 64, 1, 0, 0, 0]);
}

#[test]
fn short_side_resize_rounds_half_to_even() {
    // 3 x 2 to short side 3: 4.5 rounds to 4 (Python round), not 5.
    let image = RgbaImage::from_pixel(3, 2, Rgba([1, 2, 3, 255]));
    assert_eq!(resize_short_side(&image, 3).unwrap().dimensions(), (4, 3));
    // Extreme aspect ratios keep at least one pixel on the long side's partner.
    let strip = RgbaImage::from_pixel(1, 50, Rgba([1, 2, 3, 255]));
    assert_eq!(resize_short_side(&strip, 2).unwrap().dimensions(), (2, 100));
    assert!(resize_short_side(&RgbaImage::new(0, 3), 4).is_err());
}

#[test]
fn crop_margin_validation() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            validate_crop_margin(bad).unwrap_err().to_string(),
            "crop_margin must be positive and finite"
        );
    }
    assert!(validate_crop_margin(1e-3).is_ok());
}

#[test]
fn oversized_intermediates_are_refused() {
    // A 1 x 70000 strip scaled to a 1024-pixel short side, and a margin that
    // makes the crop square larger than 8192 x 8192, both stop before allocating.
    let strip = RgbaImage::from_pixel(1, 70_000, Rgba([1, 2, 3, 255]));
    let error = resize_short_side(&strip, 1024).unwrap_err().to_string();
    assert!(error.contains("resized input"), "{error}");
    let mut image = RgbaImage::new(64, 64);
    image.put_pixel(10, 10, Rgba([1, 1, 1, 255]));
    image.put_pixel(50, 50, Rgba([1, 1, 1, 255]));
    let wide = crop_box(&image, 1000.0).unwrap();
    let error = crop(&image, wide).unwrap_err().to_string();
    assert!(error.contains("crop"), "{error}");
    // The bound itself: 8192 x 8192 passes, one more row does not.
    assert!(ensure_pixels(8192, 8192, "crop").is_ok());
    assert!(ensure_pixels(8192, 8193, "crop").is_err());
    assert!(ensure_pixels(u64::MAX, 2, "crop").is_err());
    // A margin so large that the box saturates i64 is an error, not an overflow.
    let saturated = crop_box(&image, 1e300).unwrap();
    assert!(crop(&image, saturated).is_err());
}
