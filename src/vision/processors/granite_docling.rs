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

//! Granite Docling page tiling, derived from mlx-vlm bea7610f (MIT) and
//! the Transformers GraniteDocling PIL image processor (Apache-2.0); see NOTICE.
use crate::vision::dense::preprocess::{PillowResizeFilter, resize_pillow_rgb8};
use anyhow::{Context, Result, ensure};
use image::{DynamicImage, GenericImageView, RgbImage};
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageGrid {
    pub rows: u32,
    pub cols: u32,
}

impl PageGrid {
    pub fn tile_count(self) -> usize {
        let locals = (self.rows * self.cols) as usize;
        locals + usize::from(locals > 1)
    }
}

#[derive(Deserialize)]
#[serde(default)]
pub struct GraniteDoclingProcessor {
    #[serde(skip)]
    pub image_seq_len: usize,
    size: TileSize,
    crop_to_patches: bool,
    min_patches: u32,
    max_patches: u32,
    max_tiles_per_side: u32,
    dense_max_patches: u32,
    dense_max_scale: f64,
    dense_min_aspect: f64,
    dense_max_aspect: f64,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    fine_route: bool,
}

#[derive(Deserialize)]
struct TileSize {
    width: u32,
    height: u32,
}

impl Default for GraniteDoclingProcessor {
    fn default() -> Self {
        Self {
            image_seq_len: 64,
            size: TileSize {
                width: 512,
                height: 512,
            },
            crop_to_patches: true,
            min_patches: 1,
            max_patches: 32,
            max_tiles_per_side: 16,
            dense_max_patches: 0,
            dense_max_scale: 0.,
            dense_min_aspect: 0.,
            dense_max_aspect: 0.,
            image_mean: [0.48145466, 0.4578275, 0.40821073],
            image_std: [0.26862954, 0.261_302_6, 0.275_777_1],
            fine_route: false,
        }
    }
}

impl GraniteDoclingProcessor {
    pub fn from_model_dir(dir: &Path, tile_size: usize, tokens_per_tile: usize) -> Result<Self> {
        let tile = u32::try_from(tile_size)?;
        let mut processor = Self {
            size: TileSize {
                width: tile,
                height: tile,
            },
            ..Default::default()
        };
        for name in ["processor_config.json", "preprocessor_config.json"] {
            let path = dir.join(name);
            if !path.try_exists()? {
                continue;
            }
            let json: serde_json::Value = serde_json::from_reader(std::fs::File::open(&path)?)
                .with_context(|| format!("reading {}", path.display()))?;
            if let Some(count) = json.get("image_seq_len") {
                ensure!(
                    count.as_u64() == Some(tokens_per_tile as u64),
                    "Granite Docling image_seq_len {count} differs from connector output {tokens_per_tile}"
                );
            }
            let options = json.get("image_processor").unwrap_or(&json);
            if options.get("size").is_some()
                || name == "preprocessor_config.json"
                || json.get("image_processor").is_some()
            {
                for flag in ["do_convert_rgb", "do_resize", "do_rescale", "do_normalize"] {
                    ensure!(
                        options
                            .get(flag)
                            .is_none_or(|value| value.as_bool() == Some(true)),
                        "Granite Docling requires {flag}=true"
                    );
                }
                ensure!(
                    options
                        .get("resample")
                        .is_none_or(|v| v.as_u64() == Some(3)),
                    "Granite Docling requires Pillow bicubic resampling"
                );
                ensure!(
                    options
                        .get("rescale_factor")
                        .is_none_or(|v| v.as_f64().is_some_and(|s| (s - 1.0 / 255.0).abs() < 1e-9)),
                    "Granite Docling requires a rescale_factor of 1/255"
                );
                processor = serde_json::from_value(options.clone())?;
                if options.get("size").is_none() {
                    processor.size = TileSize {
                        width: tile,
                        height: tile,
                    };
                }
                break;
            }
        }
        ensure!(
            tile > 0
                && tile <= i32::MAX as u32 / 16
                && processor.size.width == tile
                && processor.size.height == tile,
            "Granite Docling processor tile size must match vision image_size {tile}"
        );
        ensure!(
            (1..=16).contains(&processor.max_tiles_per_side)
                && processor.min_patches > 0
                && processor.min_patches <= processor.max_patches
                && processor.min_patches <= processor.max_tiles_per_side.pow(2),
            "invalid Granite Docling patch limits"
        );
        ensure!(
            processor.image_std.iter().all(|s| s.is_finite() && *s > 0.)
                && processor.image_mean.iter().all(|s| s.is_finite()),
            "invalid Granite Docling normalization"
        );
        ensure!(
            !processor.fine_route,
            "Granite Docling fine routing is unsupported"
        );
        processor.image_seq_len = tokens_per_tile;
        Ok(processor)
    }

    fn closest_grid(&self, width: u32, height: u32, maximum: u32) -> PageGrid {
        let aspect = f64::from(width) / f64::from(height);
        let side = self.max_tiles_per_side.min(maximum);
        let mut grids = Vec::new();
        for cols in 1..=side {
            for rows in 1..=side {
                if (self.min_patches..=maximum).contains(&(rows * cols)) {
                    grids.push(PageGrid { rows, cols });
                }
            }
        }
        grids.sort_by_key(|g| g.rows * g.cols);
        let mut best = PageGrid { rows: 1, cols: 1 };
        let mut distance = f64::INFINITY;
        for grid in grids {
            let delta = (aspect - f64::from(grid.cols) / f64::from(grid.rows)).abs();
            let area = u128::from(grid.rows * grid.cols)
                * u128::from(self.size.width)
                * u128::from(self.size.height);
            if delta < distance
                || (delta == distance && 2 * u128::from(width) * u128::from(height) > area)
            {
                best = grid;
                distance = delta;
            }
        }
        best
    }

    pub fn tile_grid(&self, width: u32, height: u32) -> PageGrid {
        if !self.crop_to_patches || self.max_patches <= 1 {
            return PageGrid { rows: 1, cols: 1 };
        }
        let grid = self.closest_grid(width, height, self.max_patches);
        let aspect = f64::from(width) / f64::from(height);
        if self.dense_max_patches > 0
            && (self.dense_max_scale > 0. || self.dense_min_aspect > 0.)
            && (self.dense_min_aspect <= 0. || aspect > self.dense_min_aspect)
            && (self.dense_max_aspect <= 0. || aspect <= self.dense_max_aspect)
            && (self.dense_max_scale <= 0.
                || f64::from(grid.cols * self.size.width) / f64::from(width) < self.dense_max_scale)
        {
            self.closest_grid(width, height, self.dense_max_patches)
        } else {
            grid
        }
    }

    fn normalized_page(&self, page: &DynamicImage) -> Result<(Vec<f32>, PageGrid)> {
        let (width, height) = page.dimensions();
        ensure!(width > 0 && height > 0, "empty Granite Docling page");
        let rgb = white_background(page)?;
        let grid = self.tile_grid(width, height);
        let tile = self.size.width;
        let resize = |w, h| resize_pillow_rgb8(&rgb, w, h, PillowResizeFilter::Bicubic);
        let canvas = resize(tile * grid.cols, tile * grid.rows)?;
        let len = grid
            .tile_count()
            .checked_mul(tile as usize)
            .and_then(|n| n.checked_mul(tile as usize))
            .and_then(|n| n.checked_mul(3))
            .context("Granite Docling pixel count overflow")?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .context("allocating Granite Docling tiles")?;
        let mut append = |canvas: &RgbImage, x: u32, y: u32| {
            for (_, _, pixel) in canvas.view(x, y, tile, tile).pixels() {
                for channel in 0..3 {
                    values.push(
                        (f32::from(pixel[channel]) / 255. - self.image_mean[channel])
                            / self.image_std[channel],
                    );
                }
            }
        };
        for row in 0..grid.rows {
            for col in 0..grid.cols {
                append(&canvas, col * tile, row * tile);
            }
        }
        if grid.tile_count() > 1 {
            append(&resize(tile, tile)?, 0, 0);
        }
        Ok((values, grid))
    }

    /// One unpadded page of NHWC tiles, global thumbnail last.
    pub fn preprocess(&self, page: &DynamicImage) -> Result<(UniquePtr<MlxArray>, PageGrid)> {
        let (values, grid) = self.normalized_page(page)?;
        let side = self.size.width as i32;
        Ok((
            mlxcel_core::from_slice_f32(&values, &[grid.tile_count() as i32, side, side, 3]),
            grid,
        ))
    }
}

fn white_background(page: &DynamicImage) -> Result<RgbImage> {
    if let DynamicImage::ImageRgba32F(float) = page {
        ensure!(
            float.as_raw().iter().all(|v| (0.0..=1.0).contains(v)),
            "floating-point RGBA channels must be in [0, 1]"
        );
        return Ok(RgbImage::from_fn(page.width(), page.height(), |x, y| {
            let pixel = float.get_pixel(x, y);
            image::Rgb(std::array::from_fn(|c| {
                ((pixel[c] * pixel[3] + 1. - pixel[3]) * 255.).round() as u8
            }))
        }));
    }
    if let DynamicImage::ImageLuma16(gray) = page {
        // Pillow converts I;16 to RGB by clipping, not scaling the full u16 range.
        return Ok(RgbImage::from_fn(gray.width(), gray.height(), |x, y| {
            let value = gray.get_pixel(x, y)[0].min(255) as u8;
            image::Rgb([value; 3])
        }));
    }
    if !page.color().has_alpha() {
        return Ok(page.to_rgb8());
    }
    let rgba = page.to_rgba8();
    Ok(RgbImage::from_fn(page.width(), page.height(), |x, y| {
        let pixel = rgba.get_pixel(x, y);
        let alpha = u32::from(pixel[3]);
        image::Rgb(std::array::from_fn(|c| {
            ((u32::from(pixel[c]) * alpha + 255 * (255 - alpha) + 127) / 255) as u8
        }))
    }))
}

#[cfg(test)]
#[path = "granite_docling_tests.rs"]
mod tests;
