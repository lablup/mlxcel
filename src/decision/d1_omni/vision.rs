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

//! Images to prefix embeddings, ported from mlx-vlm's
//! `mlx_vlm/models/d1_omni/vision.py`: LFM2-VL tiling, the SigLIP2 NaFlex
//! tower ([`Lfm2VlVisionTower`]) and the 2x2 pixel-unshuffle projector
//! ([`Lfm2VlConnector`] without its LayerNorm).
//!
//! The preprocessing is ported rather than taken from `Lfm2VlProcessor`,
//! which resizes with the `image` crate's filters: d1-omni resizes with
//! torchvision's uint8 antialiased bilinear (integer filter taps, width pass
//! then height pass), which the ported [`resize`] reproduces bit for bit,
//! and walks the tile grids in CPython's order ([`TILE_RATIOS`]). The smart
//! resize and the "too large" test are the processor's own, which compute
//! the same numbers.

use anyhow::{Result, anyhow};
use image::DynamicImage;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::vision::connectors::lfm2_vl::Lfm2VlConnector;
use crate::vision::encoders::lfm2_vl::{Lfm2VlVisionConfig, Lfm2VlVisionTower};
use crate::vision::processors::lfm2_vl::{Lfm2VlProcessor, Lfm2VlTilingPolicy, is_image_too_large};

/// Tile side, patch side and the most patches one crop holds.
pub(crate) const TILE: usize = 512;
pub(crate) const PATCH: usize = 16;
const DOWNSAMPLE: usize = 2;

/// Upstream's tile grids `(columns, rows)` with 2 to 10 tiles, in the order
/// `sorted({...}, key=lambda r: r[0] * r[1])` yields them on CPython (the
/// set's iteration order breaks ties between equal tile counts).
pub(crate) const TILE_RATIOS: [(usize, usize); 26] = [
    (1, 2),
    (2, 1),
    (3, 1),
    (1, 3),
    (2, 2),
    (4, 1),
    (1, 4),
    (5, 1),
    (1, 5),
    (1, 6),
    (6, 1),
    (3, 2),
    (2, 3),
    (7, 1),
    (1, 7),
    (4, 2),
    (2, 4),
    (1, 8),
    (8, 1),
    (1, 9),
    (3, 3),
    (9, 1),
    (2, 5),
    (5, 2),
    (10, 1),
    (1, 10),
];

/// `layout`: the tile grid `(columns, rows)`, the thumbnail `(height,
/// width)` and whether the image is tiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) grid: (usize, usize),
    pub(crate) thumbnail: (usize, usize),
    pub(crate) tiled: bool,
}

fn processor() -> Lfm2VlProcessor {
    Lfm2VlProcessor::new(
        PATCH,
        DOWNSAMPLE,
        64,
        256,
        Lfm2VlTilingPolicy::default(),
        image::imageops::FilterType::Triangle,
    )
}

/// LFM2-VL's smart resize, tile grid and thumbnail (64 to 256 tokens per
/// crop). `None` for an empty image.
pub(crate) fn layout(width: usize, height: usize) -> Option<Layout> {
    if width.min(height) < 1 {
        return None;
    }
    let (h, w) = processor().smart_resize(height as u32, width as u32);
    let tiled = is_image_too_large(height as u32, width as u32, PATCH, DOWNSAMPLE, 256, 2.0);
    let mut grid = (1, 1);
    if tiled {
        let aspect = width as f64 / height as f64;
        let mut best = f64::INFINITY;
        for (columns, rows) in TILE_RATIOS {
            let diff = (aspect - columns as f64 / rows as f64).abs();
            let large = (width * height) as f64 > 0.5 * (TILE * TILE * columns * rows) as f64;
            if diff < best || (diff == best && large) {
                grid = (columns, rows);
                best = diff;
            }
        }
    }
    Some(Layout {
        grid,
        thumbnail: (h as usize, w as usize),
        tiled,
    })
}

/// `_taps`: torch's uint8 antialiased bilinear taps (a triangle filter in
/// int16 fixed point): per output, the source indices, the integer weights
/// (`taps` per output, row-major) and the fixed-point shift.
pub(crate) fn taps(n_in: usize, n_out: usize) -> (Vec<usize>, Vec<i64>, usize, u32) {
    let scale = n_in as f64 / n_out as f64;
    let support = scale.max(1.0);
    let centers: Vec<f64> = (0..n_out).map(|i| scale * (i as f64 + 0.5)).collect();
    // numpy's `astype(int64)` truncates toward zero.
    let lo: Vec<i64> = centers
        .iter()
        .map(|c| ((c - support + 0.5) as i64).max(0))
        .collect();
    let size: Vec<i64> = centers
        .iter()
        .zip(&lo)
        .map(|(c, &l)| ((c + support + 0.5) as i64).min(n_in as i64) - l)
        .collect();
    let width = size.iter().copied().max().unwrap_or(0).max(0) as usize;
    let mut w = vec![0.0f64; n_out * width];
    for i in 0..n_out {
        for j in 0..width {
            let x = (j as f64 + lo[i] as f64 - centers[i] + 0.5) * (1.0 / support);
            let value = (1.0 - x.abs()).max(0.0);
            w[i * width + j] = if (j as i64) < size[i] { value } else { 0.0 };
        }
        let mut total = w[i * width];
        for j in 1..width {
            total += w[i * width + j];
        }
        for j in 0..width {
            w[i * width + j] /= total;
        }
    }
    let peak = w.iter().copied().fold(0.0f64, f64::max);
    let mut bits = 0u32;
    while bits < 22 && ((0.5 + peak * f64::from(1u32 << (bits + 1))) as i64) < (1 << 15) {
        bits += 1;
    }
    let weights: Vec<i64> = w
        .iter()
        .map(|&value| (0.5 + value * f64::from(1u32 << bits)) as i64)
        .collect();
    let index: Vec<usize> = (0..n_out)
        .flat_map(|i| {
            let start = lo[i] as usize;
            (0..width).map(move |j| (start + j).min(n_in - 1))
        })
        .collect();
    (index, weights, width, bits)
}

/// One resize pass over `axis` (0 rows, 1 columns) of an `[H, W, 3]` uint8
/// image to `n` samples.
fn resize_axis(pixels: &[u8], shape: (usize, usize), axis: usize, n: usize) -> Vec<u8> {
    let (height, width) = shape;
    let n_in = if axis == 0 { height } else { width };
    let (index, weights, taps_per, bits) = taps(n_in, n);
    let (out_h, out_w) = if axis == 0 { (n, width) } else { (height, n) };
    let mut out = vec![0u8; out_h * out_w * 3];
    let round = 1i64 << (bits - 1);
    for y in 0..out_h {
        for x in 0..out_w {
            let o = if axis == 0 { y } else { x };
            for c in 0..3 {
                let mut acc = round;
                for k in 0..taps_per {
                    let src = index[o * taps_per + k];
                    let (sy, sx) = if axis == 0 { (src, x) } else { (y, src) };
                    acc += i64::from(pixels[(sy * width + sx) * 3 + c]) * weights[o * taps_per + k];
                }
                out[(y * out_w + x) * 3 + c] = (acc >> bits).clamp(0, 255) as u8;
            }
        }
    }
    out
}

/// `resize`: torchvision `resize(uint8, BILINEAR, antialias=True)` of an
/// `[H, W, 3]` uint8 image, width pass then height pass, each skipped when
/// that side already has the target size.
pub(crate) fn resize(pixels: &[u8], shape: (usize, usize), height: usize, width: usize) -> Vec<u8> {
    let mut current = pixels.to_vec();
    let (mut h, mut w) = shape;
    if w != width {
        current = resize_axis(&current, (h, w), 1, width);
        w = width;
    }
    if h != height {
        current = resize_axis(&current, (h, w), 0, height);
        h = height;
    }
    debug_assert_eq!(current.len(), h * w * 3);
    current
}

/// One crop's SigLIP2 inputs: `[ph * pw, 3 * 16 * 16]` patches in upstream's
/// `(py, px, channel)` order, scaled to `[-1, 1]`.
pub(crate) struct Crop {
    pub(crate) patches: Vec<f32>,
    pub(crate) grid: (usize, usize),
}

fn crop_patches(pixels: &[u8], height: usize, width: usize) -> Crop {
    let (ph, pw) = (height / PATCH, width / PATCH);
    let mut patches = Vec::with_capacity(ph * pw * 3 * PATCH * PATCH);
    for gy in 0..ph {
        for gx in 0..pw {
            for py in 0..PATCH {
                for px in 0..PATCH {
                    let base = ((gy * PATCH + py) * width + gx * PATCH + px) * 3;
                    for c in 0..3 {
                        patches.push((f32::from(pixels[base + c]) - 127.5) / 127.5);
                    }
                }
            }
        }
    }
    Crop {
        patches,
        grid: (ph, pw),
    }
}

/// `preprocess`: the tiles (row-major) then the thumbnail of one image.
pub(crate) fn preprocess(image: &DynamicImage) -> Option<Vec<Crop>> {
    let rgb = image.to_rgb8();
    let (width, height) = (rgb.width() as usize, rgb.height() as usize);
    let plan = layout(width, height)?;
    let pixels = rgb.into_raw();
    let mut crops = Vec::new();
    if plan.tiled {
        let (columns, rows) = plan.grid;
        let big = resize(&pixels, (height, width), rows * TILE, columns * TILE);
        let big_width = columns * TILE;
        for r in 0..rows {
            for c in 0..columns {
                let mut tile = Vec::with_capacity(TILE * TILE * 3);
                for y in 0..TILE {
                    let start = ((r * TILE + y) * big_width + c * TILE) * 3;
                    tile.extend_from_slice(&big[start..start + TILE * 3]);
                }
                crops.push(crop_patches(&tile, TILE, TILE));
            }
        }
    }
    let (th, tw) = plan.thumbnail;
    let thumbnail = resize(&pixels, (height, width), th, tw);
    crops.push(crop_patches(&thumbnail, th, tw));
    Some(crops)
}

/// Prefix positions one crop takes after the 2x2 unshuffle.
fn crop_tokens(grid: (usize, usize)) -> usize {
    grid.0.div_ceil(DOWNSAMPLE) * grid.1.div_ceil(DOWNSAMPLE)
}

/// Most prefix positions one crop may take: LFM2-VL's `max_image_tokens`.
pub(crate) const MAX_CROP_TOKENS: usize = 256;

/// Prefix positions an image takes, from its layout alone (no resize), so
/// a request over the position budget is refused before the tower runs.
pub(crate) fn image_tokens(width: usize, height: usize) -> Option<usize> {
    let plan = layout(width, height)?;
    let tiles = if plan.tiled {
        plan.grid.0 * plan.grid.1 * crop_tokens((TILE / PATCH, TILE / PATCH))
    } else {
        0
    };
    Some(tiles + thumbnail_tokens(&plan))
}

fn thumbnail_tokens(plan: &Layout) -> usize {
    crop_tokens((plan.thumbnail.0 / PATCH, plan.thumbnail.1 / PATCH))
}

/// [`image_tokens`] for an image the tower may run, or why it may not.
///
/// The smart resize keeps a thumbnail within [`MAX_CROP_TOKENS`] except
/// past an aspect ratio of about 256:1, where it clamps the short side to
/// 32 pixels and the long side keeps growing: a 1 x 400000 strip, a few
/// hundred bytes as a PNG, becomes one SigLIP2 crop of about 40000 patches that
/// still fits the 16384 positions, and a single attention pass over it
/// would exhaust the decision worker's memory. Upstream has no bound; every
/// image whose thumbnail stays within the trained token range is unchanged.
pub(crate) fn check_image(width: usize, height: usize) -> Result<usize, String> {
    let plan = layout(width, height).ok_or_else(|| "empty image".to_string())?;
    let thumbnail = thumbnail_tokens(&plan);
    if thumbnail > MAX_CROP_TOKENS {
        return Err(format!(
            "a {width}x{height} image is too narrow for the vision tower: its \
             thumbnail would take {thumbnail} positions, at most {MAX_CROP_TOKENS}"
        ));
    }
    image_tokens(width, height).ok_or_else(|| "empty image".to_string())
}

/// The SigLIP2 tower and the projector.
pub(crate) struct Vision {
    tower: Lfm2VlVisionTower,
    projector: Lfm2VlConnector,
    dtype: i32,
}

/// `vision_config` as the tower reads it (every layer kept, as upstream's
/// `VisionModel` does).
pub(crate) fn tower_config(config: &serde_json::Value) -> Lfm2VlVisionConfig {
    let defaults = Lfm2VlVisionConfig::default();
    let get = |key: &str, default: usize| {
        config
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .map_or(default, |value| value as usize)
    };
    Lfm2VlVisionConfig {
        hidden_size: get("hidden_size", defaults.hidden_size),
        intermediate_size: get("intermediate_size", defaults.intermediate_size),
        num_hidden_layers: get("num_hidden_layers", defaults.num_hidden_layers),
        num_attention_heads: get("num_attention_heads", defaults.num_attention_heads),
        patch_size: get("patch_size", defaults.patch_size),
        num_patches: get("num_patches", defaults.num_patches),
        layer_norm_eps: config
            .get("layer_norm_eps")
            .and_then(serde_json::Value::as_f64)
            .map_or(defaults.layer_norm_eps, |value| value as f32),
        vision_feature_layer: -1,
    }
}

impl Vision {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &serde_json::Value,
        group_size: i32,
        bits: i32,
    ) -> Result<Self> {
        let cfg = tower_config(config);
        if cfg.patch_size != PATCH {
            return Err(anyhow!(
                "d1-omni vision patch_size {} is not {PATCH}",
                cfg.patch_size
            ));
        }
        let tower =
            Lfm2VlVisionTower::from_weights(weights, "vision.tower", &cfg, group_size, bits)
                .map_err(|error| anyhow!("loading the d1-omni vision tower: {error}"))?;
        let projector = Lfm2VlConnector::from_weights(
            weights,
            "vision.projector",
            DOWNSAMPLE as i32,
            false,
            group_size,
            bits,
        )
        .map_err(|error| anyhow!("loading the d1-omni projector: {error}"))?;
        let dtype = weights
            .get("vision.tower.embeddings.patch_embedding.bias")
            .map_or(mlxcel_core::dtype::FLOAT32, |bias| {
                mlxcel_core::array_dtype(bias)
            });
        Ok(Self {
            tower,
            projector,
            dtype,
        })
    }

    /// `Vision.__call__`: every image's tiles then thumbnail, in order, as
    /// `[P, D]` prefix embeddings. `None` for an empty image.
    pub(crate) fn forward(&self, images: &[DynamicImage]) -> Option<UniquePtr<MlxArray>> {
        let mut out: Vec<UniquePtr<MlxArray>> = Vec::new();
        for image in images {
            for crop in preprocess(image)? {
                let (ph, pw) = crop.grid;
                let patches = mlxcel_core::from_slice_f32(
                    &crop.patches,
                    &[1, (ph * pw) as i32, (3 * PATCH * PATCH) as i32],
                );
                let patches = mlxcel_core::astype(&patches, self.dtype);
                let grid = (ph as i32, pw as i32);
                let hidden = self.tower.forward(&patches, grid);
                out.push(self.projector.forward(&hidden, grid));
            }
        }
        let refs: Vec<&MlxArray> = out.iter().map(|array| &**array).collect();
        Some(mlxcel_core::concatenate_many(&refs, 0))
    }
}

#[cfg(test)]
#[path = "vision_tests.rs"]
mod tests;
