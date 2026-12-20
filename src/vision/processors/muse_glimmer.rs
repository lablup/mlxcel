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

//! Muse Glimmer image processor.
//!
//! The checkpoint processor resizes on the `patch_size * merge_size` grid,
//! converts to RGB, applies Lanczos resize, normalizes with `(x / 255 - 0.5) /
//! 0.5`, and flattens one static image into spatial patch rows whose feature
//! dimension contains two identical temporal frames.

use std::path::Path;

use image::imageops::FilterType;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;

use super::ImageProcessor;
use crate::models::MuseGlimmerVisionConfig;

pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 4096;

#[derive(Debug, Clone)]
pub struct MuseGlimmerImageProcessor {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub max_image_tokens: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub rescale_factor: f32,
    pub do_convert_rgb: bool,
    pub do_resize: bool,
    pub do_rescale: bool,
    pub do_normalize: bool,
}

impl MuseGlimmerImageProcessor {
    pub fn from_vision_config(config: &MuseGlimmerVisionConfig) -> Self {
        Self {
            patch_size: config.patch_size,
            temporal_patch_size: config.patch_temporal,
            merge_size: config.merge_size,
            max_image_tokens: DEFAULT_MAX_IMAGE_TOKENS,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
            do_convert_rgb: true,
            do_resize: true,
            do_rescale: true,
            do_normalize: true,
        }
    }

    pub fn from_model_dir(
        model_path: &Path,
        config: &MuseGlimmerVisionConfig,
    ) -> Result<Self, String> {
        let mut processor = Self::from_vision_config(config);
        let path = model_path.join("processor_config.json");
        if !path.exists() {
            return Ok(processor);
        }
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read processor_config.json: {e}"))?;
        let parsed: RawProcessorConfig = serde_json::from_str(&raw)
            .map_err(|e| format!("Failed to parse processor_config.json: {e}"))?;
        if let Some(image) = parsed.image_processor {
            processor.apply_raw(image)?;
        }
        Ok(processor)
    }

    fn apply_raw(&mut self, raw: RawImageProcessor) -> Result<(), String> {
        self.patch_size = raw.patch_size.unwrap_or(self.patch_size);
        self.temporal_patch_size = raw.temporal_patch_size.unwrap_or(self.temporal_patch_size);
        self.merge_size = raw.merge_size.unwrap_or(self.merge_size);
        self.max_image_tokens = raw.max_image_tokens.unwrap_or(self.max_image_tokens);
        self.mean = vec3(raw.image_mean, self.mean, "image_mean")?;
        self.std = vec3(raw.image_std, self.std, "image_std")?;
        self.rescale_factor = raw.rescale_factor.unwrap_or(self.rescale_factor);
        self.do_convert_rgb = raw.do_convert_rgb.unwrap_or(self.do_convert_rgb);
        self.do_resize = raw.do_resize.unwrap_or(self.do_resize);
        self.do_rescale = raw.do_rescale.unwrap_or(self.do_rescale);
        self.do_normalize = raw.do_normalize.unwrap_or(self.do_normalize);
        if raw.resample.is_some_and(|value| value != 1) {
            return Err("Muse Glimmer processor requires Lanczos resample=1".to_string());
        }
        if self.patch_size == 0 || self.temporal_patch_size == 0 || self.merge_size == 0 {
            return Err(
                "Muse Glimmer processor patch and merge sizes must be non-zero".to_string(),
            );
        }
        if self.max_image_tokens == 0 {
            return Err("Muse Glimmer max_image_tokens must be non-zero".to_string());
        }
        if self.std.contains(&0.0) {
            return Err("Muse Glimmer image_std entries must be non-zero".to_string());
        }
        Ok(())
    }

    pub fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    pub fn min_pixels(&self) -> usize {
        self.factor() * self.factor()
    }

    pub fn max_pixels(&self) -> usize {
        self.max_image_tokens * self.factor() * self.factor()
    }

    pub fn smart_resize(&self, height: u32, width: u32) -> (u32, u32) {
        smart_resize(height, width, self.factor() as u32, self.max_image_tokens)
    }

    pub fn compute_grid_thw(&self, images: &[image::DynamicImage]) -> Vec<(i32, i32, i32)> {
        images
            .iter()
            .map(|image| {
                let (height, width) = self.smart_resize(image.height(), image.width());
                (
                    1,
                    (height as usize / self.patch_size) as i32,
                    (width as usize / self.patch_size) as i32,
                )
            })
            .collect()
    }

    pub fn visual_token_count(&self, grid: (i32, i32, i32)) -> Result<usize, String> {
        let count = merged_visual_token_count(grid, self.merge_size)?;
        if count > self.max_image_tokens {
            return Err(format!(
                "Muse Glimmer image emits {count} visual tokens, above cap {}",
                self.max_image_tokens
            ));
        }
        Ok(count)
    }

    pub fn preprocess_values_with_grid(
        &self,
        images: &[image::DynamicImage],
    ) -> (Vec<f32>, Vec<(i32, i32, i32)>) {
        let grid_thw = self.compute_grid_thw(images);
        let patch_dim = self.temporal_patch_size * 3 * self.patch_size * self.patch_size;
        let total_patches: usize = grid_thw
            .iter()
            .map(|&(_, h, w)| h as usize * w as usize)
            .sum();
        let mut all = Vec::with_capacity(total_patches * patch_dim);

        for (image, &(_, h_patches, w_patches)) in images.iter().zip(&grid_thw) {
            let target_h = h_patches as usize * self.patch_size;
            let target_w = w_patches as usize * self.patch_size;
            let resized = if self.do_resize {
                image.resize_exact(target_w as u32, target_h as u32, FilterType::Lanczos3)
            } else {
                image.clone()
            };
            let rgb = if self.do_convert_rgb {
                resized.to_rgb8()
            } else {
                image::DynamicImage::ImageRgb8(resized.to_rgb8()).to_rgb8()
            };
            let mut chw = vec![0f32; 3 * target_h * target_w];
            for y in 0..target_h {
                for x in 0..target_w {
                    let pixel = rgb.get_pixel(x as u32, y as u32);
                    for c in 0..3 {
                        let mut value = pixel[c] as f32;
                        if self.do_rescale {
                            value *= self.rescale_factor;
                        }
                        if self.do_normalize {
                            value = (value - self.mean[c]) / self.std[c];
                        }
                        chw[c * target_h * target_w + y * target_w + x] = value;
                    }
                }
            }
            for py in 0..h_patches as usize {
                for px in 0..w_patches as usize {
                    let y0 = py * self.patch_size;
                    let x0 = px * self.patch_size;
                    for _ in 0..self.temporal_patch_size {
                        for c in 0..3 {
                            for dy in 0..self.patch_size {
                                for dx in 0..self.patch_size {
                                    let y = y0 + dy;
                                    let x = x0 + dx;
                                    all.push(chw[c * target_h * target_w + y * target_w + x]);
                                }
                            }
                        }
                    }
                }
            }
        }
        (all, grid_thw)
    }

    pub fn preprocess_with_grid(
        &self,
        images: &[image::DynamicImage],
    ) -> (UniquePtr<MlxArray>, Vec<(i32, i32, i32)>) {
        let (values, grid_thw) = self.preprocess_values_with_grid(images);
        let patch_dim = (self.temporal_patch_size * 3 * self.patch_size * self.patch_size) as i32;
        let rows = (values.len() as i32) / patch_dim;
        (
            mlxcel_core::from_slice_f32(&values, &[rows, patch_dim]),
            grid_thw,
        )
    }
}

/// The resized `(height, width)`, multiples of `factor`, under `max_tokens`
/// cells of `factor x factor` pixels.
///
/// The rule of the HF, mlx-vlm and ExecuTorch processors (`smart_resize`,
/// `compute_grid_size`): scale the ideal cell grid down to the cap when it is
/// above it, then take the floor/ceil candidate whose aspect is closest to the
/// image's, walking the candidates in CPython set order so equal-cost ties
/// resolve as the reference does (ExecuTorch 3c0b0e2a0c `vision/preprocess.h`
/// reproduces that order the same way). Below the cap the grid is not simply
/// rounded: a 300x400 image takes 11x15 cells (aspect 0.733), not 11x14
/// (issue #4130).
pub fn smart_resize(height: u32, width: u32, factor: u32, max_tokens: usize) -> (u32, u32) {
    let cell = f64::from(factor.max(1));
    let (height, width) = (height.max(1), width.max(1));
    let mut ideal_h = f64::from(height) / cell;
    let mut ideal_w = f64::from(width) / cell;
    let ratio = ideal_w / ideal_h;
    let max_tokens_f = max_tokens as f64;
    if ideal_h * ideal_w > max_tokens_f {
        ideal_h = (max_tokens_f / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }
    let aspect = f64::from(height) / f64::from(width);
    let mut best: Option<((i64, i64), f64)> = None;
    for (h, w) in grid_candidates_in_set_order(
        ideal_h.floor() as i64,
        ideal_h.ceil() as i64,
        ideal_w.floor() as i64,
        ideal_w.ceil() as i64,
    ) {
        if h < 1 || w < 1 || (h as u128) * (w as u128) > max_tokens as u128 {
            continue;
        }
        let cost = (h as f64 / w as f64 - aspect).abs();
        // Strict `<` in set order: what Python's `min` does.
        if best.is_none_or(|(_, best_cost)| cost < best_cost) {
            best = Some(((h, w), cost));
        }
    }
    // No candidate fits only when the scaled grid is under one cell tall or
    // wide (an aspect above the cap). The reference then takes the rounded
    // grid uncapped; mlxcel departs from it on purpose and keeps the cap: one
    // cell on the short side and at most `max_tokens` cells on the long side,
    // so an extreme strip cannot grow the vision sequence past the cap.
    let (grid_h, grid_w) = best.map(|(grid, _)| grid).unwrap_or_else(|| {
        let cap = i64::try_from(max_tokens.max(1)).unwrap_or(i64::MAX);
        let clamp = |ideal: f64| (ideal.round_ties_even().max(1.0) as i64).min(cap);
        if ideal_h <= ideal_w {
            let h = clamp(ideal_h);
            (h, clamp(ideal_w).min(cap / h).max(1))
        } else {
            let w = clamp(ideal_w);
            (clamp(ideal_h).min(cap / w).max(1), w)
        }
    });
    let factor = i64::from(factor.max(1));
    (
        u32::try_from(grid_h * factor).unwrap_or(u32::MAX),
        u32::try_from(grid_w * factor).unwrap_or(u32::MAX),
    )
}

/// `set(itertools.product([fh, ch], [fw, cw]))` in CPython (3.8+) iteration
/// order: small non-negative ints hash to themselves, 2-tuples use the
/// xxHash-based tuple hash, and at most four entries stay in the 8-slot table
/// with plain perturbed probing.
fn grid_candidates_in_set_order(fh: i64, ch: i64, fw: i64, cw: i64) -> Vec<(i64, i64)> {
    const SLOTS: usize = 8;
    let mut table: [Option<(i64, i64)>; SLOTS] = [None; SLOTS];
    for h in [fh, ch] {
        for w in [fw, cw] {
            let mut perturb = tuple2_hash(h, w);
            let mut i = (perturb & (SLOTS as u64 - 1)) as usize;
            while table[i].is_some_and(|entry| entry != (h, w)) {
                perturb >>= 5;
                i = ((i as u64)
                    .wrapping_mul(5)
                    .wrapping_add(1)
                    .wrapping_add(perturb)
                    & (SLOTS as u64 - 1)) as usize;
            }
            table[i] = Some((h, w));
        }
    }
    table.into_iter().flatten().collect()
}

/// CPython's `hash((a, b))` for small non-negative ints.
fn tuple2_hash(a: i64, b: i64) -> u64 {
    const PRIME1: u64 = 11_400_714_785_074_694_791;
    const PRIME2: u64 = 14_029_467_366_897_019_727;
    const PRIME5: u64 = 2_870_177_450_012_600_261;
    let mut acc = PRIME5;
    for lane in [a, b] {
        acc = acc.wrapping_add((lane as u64).wrapping_mul(PRIME2));
        acc = acc.rotate_left(31);
        acc = acc.wrapping_mul(PRIME1);
    }
    acc = acc.wrapping_add(2 ^ (PRIME5 ^ 3_527_539));
    if acc == u64::MAX { 1_546_275_796 } else { acc }
}

pub fn merged_visual_token_count(
    grid: (i32, i32, i32),
    merge_size: usize,
) -> Result<usize, String> {
    let (t, h, w) = grid;
    if t <= 0 || h <= 0 || w <= 0 {
        return Err(format!("Muse Glimmer grid must be positive, got {grid:?}"));
    }
    let merge = merge_size as i32;
    if merge <= 0 || h % merge != 0 || w % merge != 0 {
        return Err(format!(
            "Muse Glimmer grid {grid:?} is not divisible by merge_size {merge_size}"
        ));
    }
    Ok((t as usize) * (h as usize / merge_size) * (w as usize / merge_size))
}

fn vec3(value: Option<Vec<f32>>, fallback: [f32; 3], label: &str) -> Result<[f32; 3], String> {
    match value {
        Some(v) if v.len() == 3 => Ok([v[0], v[1], v[2]]),
        Some(v) => Err(format!(
            "Muse Glimmer {label} must have 3 entries, got {}",
            v.len()
        )),
        None => Ok(fallback),
    }
}

#[derive(Debug, Deserialize)]
struct RawProcessorConfig {
    image_processor: Option<RawImageProcessor>,
}

#[derive(Debug, Deserialize)]
struct RawImageProcessor {
    patch_size: Option<usize>,
    temporal_patch_size: Option<usize>,
    merge_size: Option<usize>,
    max_image_tokens: Option<usize>,
    image_mean: Option<Vec<f32>>,
    image_std: Option<Vec<f32>>,
    rescale_factor: Option<f32>,
    resample: Option<i32>,
    do_convert_rgb: Option<bool>,
    do_resize: Option<bool>,
    do_rescale: Option<bool>,
    do_normalize: Option<bool>,
}

impl ImageProcessor for MuseGlimmerImageProcessor {
    fn preprocess(&self, images: &[image::DynamicImage]) -> UniquePtr<MlxArray> {
        self.preprocess_with_grid(images).0
    }
}

#[cfg(test)]
#[path = "muse_glimmer_tests.rs"]
mod tests;
