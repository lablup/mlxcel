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

use image::DynamicImage;

use super::{cap_processor, capacity_resizes};
use crate::vision::processors::qwen2_vl::Qwen2VLProcessor;

/// The OpenXLA Qwen2-VL / Qwen2.5-VL processor: CLIP norm, 14px patches.
fn qwen2_processor() -> Qwen2VLProcessor {
    cap_processor(
        Qwen2VLProcessor::new(14, 2, 2),
        mlxcel_xla::QWEN2_VL_MAX_IMAGE_PATCHES,
    )
}

/// The OpenXLA Qwen3-VL processor: 16px patches and the checkpoint bounds the
/// Qwen3-VL sidecars declare.
fn qwen3_processor() -> Qwen2VLProcessor {
    cap_processor(
        Qwen2VLProcessor::new_with_norm(16, 2, 2, [0.5; 3], [0.5; 3])
            .with_pixel_bounds(65_536, 16_777_216),
        mlxcel_xla::QWEN3_VL_MAX_IMAGE_PATCHES,
    )
}

fn patches(processor: &Qwen2VLProcessor, height: u32, width: u32) -> usize {
    let image = DynamicImage::new_rgb8(width, height);
    let (t, h, w) = processor.compute_grid_thw(std::slice::from_ref(&image))[0];
    assert_eq!(t, 1);
    assert_eq!(
        h % 2,
        0,
        "grid height must stay divisible by the merge size"
    );
    assert_eq!(w % 2, 0, "grid width must stay divisible by the merge size");
    (h * w) as usize
}

/// A 448px image, a much larger odd-aspect one and a thin strip all fit the
/// largest qualified bucket for both patch sizes (issue #4192). On main the
/// 448px image produced 1024 (Qwen2-VL) and 784 (Qwen3-VL) patches.
#[test]
fn clamped_grids_fit_the_largest_qualified_bucket() {
    for (processor, capacity) in [
        (qwen2_processor(), mlxcel_xla::QWEN2_VL_MAX_IMAGE_PATCHES),
        (qwen3_processor(), mlxcel_xla::QWEN3_VL_MAX_IMAGE_PATCHES),
    ] {
        for (h, w) in [
            (448u32, 448u32),
            (3000, 1700),
            (1700, 3000),
            (4321, 777),
            (100, 10_000),
            (10_000, 100),
            (20_000, 50),
        ] {
            let count = patches(&processor, h, w);
            assert!(
                count <= capacity,
                "{h}x{w} gives {count} patches over the capacity {capacity}"
            );
        }
        // An image already inside the capacity is not touched.
        assert!(capacity_resizes(&processor, &[DynamicImage::new_rgb8(224, 224)]).is_empty());
    }
    assert_eq!(patches(&qwen2_processor(), 448, 448), 256);
    assert_eq!(patches(&qwen3_processor(), 448, 448), 484);
}

/// Only the images the cap changed are reported, with their sizes.
#[test]
fn capacity_resizes_names_only_the_changed_images() {
    let processor = qwen2_processor();
    let resized = capacity_resizes(
        &processor,
        &[
            DynamicImage::new_rgb8(224, 224),
            DynamicImage::new_rgb8(448, 448),
        ],
    );
    assert_eq!(resized, vec!["448x448 -> 224x224".to_string()]);
}
