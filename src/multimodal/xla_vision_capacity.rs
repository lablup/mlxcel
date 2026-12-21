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

//! Fixed-capacity resize for the OpenXLA Qwen-VL vision towers (issue #4192).
//!
//! The compiled Qwen2-VL / Qwen2.5-VL and Qwen3-VL vision graphs admit a fixed
//! largest patch count (`mlxcel_xla::QWEN2_VL_MAX_IMAGE_PATCHES`,
//! `mlxcel_xla::QWEN3_VL_MAX_IMAGE_PATCHES`). The shared processor's
//! `smart_resize` keeps `h * w <= max_pixels`, so capping the resize area at
//! `max_patches * patch_size^2` makes every single image fit that capacity:
//! an oversized image is downscaled instead of refused. The MLX path never
//! sets the cap.

#[cfg(any(feature = "xla-iree", test))]
use image::DynamicImage;

#[cfg(any(feature = "xla-iree", test))]
use crate::vision::processors::qwen2_vl::Qwen2VLProcessor;

/// The resize area at which an image yields at most `max_patches` patches.
#[must_use]
pub(crate) fn capacity_max_pixels(patch_size: usize, max_patches: usize) -> usize {
    max_patches.saturating_mul(patch_size.saturating_mul(patch_size))
}

/// `processor` with its resize area capped at `max_patches` patches.
#[cfg(any(feature = "xla-iree", test))]
#[must_use]
pub(crate) fn cap_processor(processor: Qwen2VLProcessor, max_patches: usize) -> Qwen2VLProcessor {
    let pixels = capacity_max_pixels(processor.patch_size, max_patches);
    processor.with_capacity_max_pixels(pixels)
}

/// The per-image `original -> resized` descriptions for every image the
/// capacity cap changed, in request order. Empty when none was changed.
#[cfg(any(feature = "xla-iree", test))]
#[must_use]
pub(crate) fn capacity_resizes(
    processor: &Qwen2VLProcessor,
    images: &[DynamicImage],
) -> Vec<String> {
    images
        .iter()
        .filter_map(|image| {
            let (orig_h, orig_w) = (image.height(), image.width());
            processor
                .capacity_resize(orig_h, orig_w)
                .map(|((_, _), (h, w))| format!("{orig_w}x{orig_h} -> {w}x{h}"))
        })
        .collect()
}

/// Log once per request when the capacity cap downscaled any of its images.
#[cfg(feature = "xla-iree")]
pub(crate) fn log_capacity_resizes(
    family: &str,
    processor: &Qwen2VLProcessor,
    images: &[DynamicImage],
    max_patches: usize,
) {
    let resized = capacity_resizes(processor, images);
    if !resized.is_empty() {
        tracing::info!(
            family,
            capacity_patches = max_patches,
            resized = ?resized,
            "{family} image downscaled to fit the OpenXLA vision capacity of {max_patches} patches"
        );
    }
}

#[cfg(test)]
#[path = "xla_vision_capacity_tests.rs"]
mod tests;
