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

//! Granite Embedding Vision R2 image processor (aspect-preserving NaFlex
//! patch grids aligned to the connector windows).
//!
//! Each image keeps its aspect ratio. The patch grid `(h, w)` is the
//! candidate around the budget-scaled size that, in order, stays inside
//! `[min_num_patches, max_num_patches]`, best preserves the aspect ratio and
//! best preserves the patch count, with both sides a multiple of the
//! connector's key window. The image is resized to `(16 h, 16 w)` pixels with
//! Pillow's fixed-point bilinear filter, rescaled and normalized to `[-1, 1]`,
//! and packed as `h * w` row-major patches of `16 * 16 * 3` values in
//! `(row, column, channel)` order.
//!
//! Used by: Granite Embedding Vision R2 (`models::granite_embedding_vision`).
//! Reference: mlx-vlm
//! `mlx_vlm/models/granite_embedding_vision/processing_granite_embedding_vision.py`
//! (https://github.com/Blaizzy/mlx-vlm, MIT license), which follows IBM's
//! Apache-2.0 `processing_modernvbert_granite_naflex_qformer.py`
//! (https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2).

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use image::DynamicImage;
use serde_json::Value;

use crate::vision::dense::preprocess::{PillowResizeFilter, resize_pillow_rgb8};

/// Image preprocessing settings from `processor_config.json`'s
/// `image_processor` block.
#[derive(Debug, Clone, PartialEq)]
pub struct GraniteEmbeddingImageProcessor {
    pub patch_size: u32,
    pub min_num_patches: u32,
    pub max_num_patches: u32,
    /// Key window side of the connector; both grid sides are multiples of it.
    pub window_side: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub rescale_factor: f32,
}

impl GraniteEmbeddingImageProcessor {
    /// The released checkpoint's settings for a given connector window.
    pub fn with_window(window_side: u32) -> Self {
        Self {
            patch_size: 16,
            min_num_patches: 576,
            max_num_patches: 2880,
            window_side,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            rescale_factor: (1.0f64 / 255.0) as f32,
        }
    }

    /// Read `processor_config.json` (the `image_processor` block), falling
    /// back to the released defaults for every absent key and rejecting the
    /// settings this port does not implement.
    pub fn from_dir(model_dir: &Path, window_side: u32) -> Result<Self> {
        let mut processor = Self::with_window(window_side);
        let path = model_dir.join("processor_config.json");
        let raw = match std::fs::read_to_string(&path) {
            Ok(raw) => raw,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(processor),
            Err(err) => {
                return Err(err).with_context(|| format!("failed to read {}", path.display()));
            }
        };
        let config: Value = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        let block = config.get("image_processor").unwrap_or(&config);
        let count = |key: &str, default: u32| -> Result<u32> {
            match block.get(key) {
                None => Ok(default),
                Some(value) => value
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .with_context(|| {
                        format!("{}: `{key}` must be a positive integer", path.display())
                    }),
            }
        };
        processor.patch_size = count("patch_size", processor.patch_size)?;
        processor.min_num_patches = count("min_num_patches", processor.min_num_patches)?;
        processor.max_num_patches = count("max_num_patches", processor.max_num_patches)?;
        let triple = |key: &str, default: [f32; 3]| -> Result<[f32; 3]> {
            match block.get(key) {
                None => Ok(default),
                Some(value) => {
                    let values: Vec<f32> = value
                        .as_array()
                        .map(|items| {
                            items
                                .iter()
                                .filter_map(Value::as_f64)
                                .map(|v| v as f32)
                                .collect()
                        })
                        .unwrap_or_default();
                    <[f32; 3]>::try_from(values).map_err(|_| {
                        anyhow::anyhow!("{}: `{key}` must be three numbers", path.display())
                    })
                }
            }
        };
        processor.image_mean = triple("image_mean", processor.image_mean)?;
        processor.image_std = triple("image_std", processor.image_std)?;
        if let Some(value) = block.get("rescale_factor") {
            processor.rescale_factor = value
                .as_f64()
                .with_context(|| format!("{}: `rescale_factor` must be a number", path.display()))?
                as f32;
        }
        // `resample: 2` is Pillow BILINEAR, the only filter ported here.
        if let Some(resample) = block.get("resample")
            && resample.as_u64() != Some(2)
        {
            bail!(
                "{}: unsupported image_processor resample {resample}; Granite Embedding Vision \
                 R2 is ported with Pillow BILINEAR (2) only",
                path.display()
            );
        }
        for key in ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"] {
            if block.get(key).and_then(Value::as_bool) == Some(false) {
                bail!(
                    "{}: `{key}: false` is not supported by the Granite Embedding Vision R2 port",
                    path.display()
                );
            }
        }
        processor.validate()?;
        Ok(processor)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.min_num_patches <= self.max_num_patches,
            "Granite Embedding Vision min_num_patches {} exceeds max_num_patches {}",
            self.min_num_patches,
            self.max_num_patches
        );
        ensure!(
            self.window_side > 0
                && u64::from(self.window_side) * u64::from(self.window_side)
                    <= u64::from(self.max_num_patches),
            "Granite Embedding Vision max_num_patches {} cannot hold one {}x{} window",
            self.max_num_patches,
            self.window_side,
            self.window_side
        );
        ensure!(
            self.image_std.iter().all(|&s| s != 0.0 && s.is_finite()),
            "Granite Embedding Vision image_std must be finite and nonzero"
        );
        Ok(())
    }

    /// Patch grid `(h, w)` for a `height x width` image.
    pub fn patch_grid(&self, height: u32, width: u32) -> Result<(u32, u32)> {
        patch_grid(
            height,
            width,
            self.patch_size,
            self.window_side,
            self.min_num_patches,
            self.max_num_patches,
        )
    }

    /// Resize, normalize and pack one image. Returns `h * w * patch^2 * 3`
    /// values in patch-major order and the patch grid `(h, w)`.
    pub fn preprocess(&self, image: &DynamicImage) -> Result<(Vec<f32>, (u32, u32))> {
        let rgb = image.to_rgb8();
        let (h, w) = self.patch_grid(rgb.height(), rgb.width())?;
        let ps = self.patch_size;
        let resized = resize_pillow_rgb8(&rgb, w * ps, h * ps, PillowResizeFilter::Bilinear)?;
        let ps = ps as usize;
        let (gh, gw) = (h as usize, w as usize);
        let width_px = gw * ps;
        let raw = resized.as_raw();
        let mut out = Vec::with_capacity(gh * gw * ps * ps * 3);
        for row in 0..gh {
            for col in 0..gw {
                for py in 0..ps {
                    let start = ((row * ps + py) * width_px + col * ps) * 3;
                    for (i, &byte) in raw[start..start + ps * 3].iter().enumerate() {
                        let c = i % 3;
                        // float32 throughout, as the reference's NumPy path.
                        let value = f32::from(byte) * self.rescale_factor;
                        out.push((value - self.image_mean[c]) / self.image_std[c]);
                    }
                }
            }
        }
        Ok((out, (h, w)))
    }
}

/// Upstream's grid search, in float64 with Python's round-half-to-even.
///
/// The budget-scaled size `(h, w)` (in patches) seeds a 4x4 neighbourhood of
/// window-aligned candidates: offsets `-2..=1` when the image was shrunk to
/// the budget, `-1..=2` otherwise. Candidates are ranked by (outside the
/// budget, aspect-ratio log error, patch-count log error); the first minimum
/// in search order wins, matching Python's stable `min`.
pub fn patch_grid(
    height: u32,
    width: u32,
    patch_size: u32,
    window_side: u32,
    min_num_patches: u32,
    max_num_patches: u32,
) -> Result<(u32, u32)> {
    ensure!(
        height > 0 && width > 0 && patch_size > 0 && window_side > 0,
        "image and patch sizes must be positive, got {width}x{height} with patch {patch_size}"
    );
    let (min, max) = (f64::from(min_num_patches), f64::from(max_num_patches));
    let mut h = f64::from(height) / f64::from(patch_size);
    let mut w = f64::from(width) / f64::from(patch_size);
    let count = h * w;
    let scale = if count < min {
        (min / count).sqrt()
    } else if count > max {
        (max / count).sqrt()
    } else {
        1.0
    };
    h *= scale;
    w *= scale;
    let offsets: [i64; 4] = if scale < 1.0 {
        [-2, -1, 0, 1]
    } else {
        [-1, 0, 1, 2]
    };
    let window = i64::from(window_side);
    let base_h = (h / window as f64).round_ties_even() as i64;
    let base_w = (w / window as f64).round_ties_even() as i64;
    let mut best: Option<((u8, f64, f64), (i64, i64))> = None;
    for dh in offsets {
        for dw in offsets {
            let nh = (base_h + dh) * window;
            let nw = (base_w + dw) * window;
            if nh < window || nw < window {
                continue;
            }
            let n = (nh * nw) as f64;
            let error = (
                u8::from(!(min <= n && n <= max)),
                ((nw as f64 / nh as f64).ln() - (w / h).ln()).abs(),
                (n / (h * w)).ln().abs(),
            );
            let better = match &best {
                None => true,
                Some((current, _)) => error.partial_cmp(current) == Some(std::cmp::Ordering::Less),
            };
            if better {
                best = Some((error, (nh, nw)));
            }
        }
    }
    let (_, (nh, nw)) =
        best.ok_or_else(|| anyhow::anyhow!("no window-aligned patch grid for {width}x{height}"))?;
    let to_u32 = |v: i64| u32::try_from(v).context("patch grid side overflows u32");
    Ok((to_u32(nh)?, to_u32(nw)?))
}

#[cfg(test)]
#[path = "granite_embedding_vision_tests.rs"]
mod tests;
