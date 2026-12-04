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

use super::*;

fn released() -> GraniteEmbeddingImageProcessor {
    GraniteEmbeddingImageProcessor::with_window(4)
}

#[test]
fn patch_grid_matches_the_reference_search() {
    // Expected grids come from the reference `patch_grid` (mlx-vlm
    // ce13e795, identical to the checkpoint's processor) with the released
    // budget 576..=2880, patch 16 and window 4.
    let cases = [
        ((1, 1), (24, 24)),
        ((24, 40), (24, 40)),
        ((384, 384), (24, 24)),
        ((512, 512), (32, 32)),
        ((480, 640), (36, 48)),
        ((640, 480), (48, 36)),
        ((1100, 850), (52, 40)),
        ((700, 1400), (36, 72)),
        ((1600, 400), (96, 24)),
        ((120, 2000), (8, 132)),
        ((4000, 3000), (60, 44)),
        ((800, 800), (52, 52)),
        ((864, 864), (52, 52)),
        ((1024, 768), (60, 44)),
        ((512, 4096), (20, 144)),
        // No window-aligned candidate fits the budget at this ratio, so the
        // reference keeps the aspect ratio and exceeds `max_num_patches`.
        ((1, 10000), (4, 2408)),
        ((10000, 1), (2408, 4)),
        // 12,320 patches, the largest grid the docs cite.
        ((1, 16384), (4, 3080)),
    ];
    let processor = released();
    for ((height, width), expected) in cases {
        assert_eq!(
            processor.patch_grid(height, width).unwrap(),
            expected,
            "{height}x{width}"
        );
    }
}

#[test]
fn patch_grid_is_window_aligned_and_in_budget_for_ordinary_images() {
    let processor = released();
    for (height, width) in [(37, 53), (300, 301), (999, 1000), (2048, 1536), (768, 1366)] {
        let (h, w) = processor.patch_grid(height, width).unwrap();
        assert_eq!(h % 4, 0, "{height}x{width}");
        assert_eq!(w % 4, 0, "{height}x{width}");
        assert!(
            (576..=2880).contains(&(h * w)),
            "{height}x{width} -> {h}x{w}"
        );
    }
}

#[test]
fn patch_grid_rejects_zero_sizes() {
    assert!(patch_grid(0, 10, 16, 4, 576, 2880).is_err());
    assert!(patch_grid(10, 0, 16, 4, 576, 2880).is_err());
    assert!(patch_grid(10, 10, 0, 4, 576, 2880).is_err());
    assert!(patch_grid(10, 10, 16, 0, 576, 2880).is_err());
}

#[test]
fn preprocess_packs_row_major_patches_in_minus_one_to_one() {
    // Smallest budget so the 64x64 image maps to a 4x4 grid at its own size
    // and the resize is the identity.
    let processor = GraniteEmbeddingImageProcessor {
        min_num_patches: 16,
        max_num_patches: 16,
        ..released()
    };
    let mut rgb = image::RgbImage::new(64, 64);
    // Patch (row 0, col 1) starts at x = 16: mark its top-left pixel white.
    rgb.put_pixel(16, 0, image::Rgb([255, 255, 255]));
    let (values, grid) = processor
        .preprocess(&image::DynamicImage::ImageRgb8(rgb))
        .unwrap();
    assert_eq!(grid, (4, 4));
    let patch = 16 * 16 * 3;
    assert_eq!(values.len(), 16 * patch);
    // Black maps to -1, white to +1.
    assert_eq!(values[0], -1.0);
    assert_eq!(&values[patch..patch + 3], &[1.0, 1.0, 1.0]);
    assert!(values[patch + 3..2 * patch].iter().all(|&v| v == -1.0));
}

#[test]
fn processor_config_overrides_and_rejections() {
    let dir = tempfile::tempdir().unwrap();
    // Absent file: released defaults.
    assert_eq!(
        GraniteEmbeddingImageProcessor::from_dir(dir.path(), 4).unwrap(),
        released()
    );
    let write =
        |body: &str| std::fs::write(dir.path().join("processor_config.json"), body).unwrap();

    write(
        r#"{"image_processor": {"min_num_patches": 64, "max_num_patches": 1440, "resample": 2}}"#,
    );
    let processor = GraniteEmbeddingImageProcessor::from_dir(dir.path(), 4).unwrap();
    assert_eq!(
        (processor.min_num_patches, processor.max_num_patches),
        (64, 1440)
    );

    write(r#"{"image_processor": {"resample": 3}}"#);
    assert!(GraniteEmbeddingImageProcessor::from_dir(dir.path(), 4).is_err());
    write(r#"{"image_processor": {"min_num_patches": 3000, "max_num_patches": 2880}}"#);
    assert!(GraniteEmbeddingImageProcessor::from_dir(dir.path(), 4).is_err());
    write(r#"{"image_processor": {"max_num_patches": 8}}"#);
    assert!(GraniteEmbeddingImageProcessor::from_dir(dir.path(), 4).is_err());
    write(r#"{"image_processor": {"image_std": [0.5, 0.0, 0.5]}}"#);
    assert!(GraniteEmbeddingImageProcessor::from_dir(dir.path(), 4).is_err());
    write(r#"{"image_processor": {"do_normalize": false}}"#);
    assert!(GraniteEmbeddingImageProcessor::from_dir(dir.path(), 4).is_err());
}
