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

//! ERNIE-4.5-VL image processor.
//!
//! Qwen2-VL-family smart resize (factor `patch_size * spatial_merge_size` = 28,
//! CLIP normalization, bicubic), but the patch rows differ in two ways from
//! [`super::qwen2_vl::Qwen2VLProcessor`]: rows are 588 wide
//! (`3 * 14 * 14`, no temporal frame duplication; `grid_thw = (1, gh, gw)`
//! per image) and they are emitted in **merge-window order**, row-major over
//! 2x2 windows and then the intra-window patches row-major. The resampler's
//! spatial fold concatenates 4 consecutive rows as one merge window, so this
//! order is load-bearing.
//!
//! Reference: mlx-vlm
//! <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/ernie4_5_moe_vl/processing_ernie4_5_moe_vl.py>
//! for the patch layout; the checkpoint's own `processing_ernie4_5_vl.py`
//! for the resize (see [`Ernie45VlProcessor::smart_resize`]).

use super::ImageProcessor;
use image::imageops::FilterType;
use mlxcel_core::{MlxArray, UniquePtr};

pub struct Ernie45VlProcessor {
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Default for Ernie45VlProcessor {
    fn default() -> Self {
        Self {
            patch_size: 14,
            spatial_merge_size: 2,
            min_pixels: 56 * 56,        // 3136
            max_pixels: 28 * 28 * 1280, // 1003520
            mean: [0.48145466, 0.4578275, 0.40821073],
            std: [0.26862954, 0.261_302_6, 0.275_777_1],
        }
    }
}

impl Ernie45VlProcessor {
    /// Target size rounded to multiples of `patch_size * spatial_merge_size`,
    /// clamped into `[min_pixels, max_pixels]`. Returns `(height, width)`.
    ///
    /// Reference: `smart_resize` in the `processing_ernie4_5_vl.py` that the
    /// ERNIE 4.5 VL checkpoints ship and load with `trust_remote_code`
    /// (`preprocessor_config.json` names `Ernie4_5_VLImageProcessor` through
    /// `auto_map`; the same file in `baidu/ERNIE-4.5-VL-28B-A3B-PT` at
    /// `e3815e6`, `baidu/ERNIE-4.5-VL-28B-A3B-Thinking` at `e7487b6` and the
    /// validated `mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit`). It
    /// floors the first rounding step at one factor, clamps an aspect ratio
    /// past 200:1 instead of raising, and ceils/floors the rescaled edge
    /// without truncating it first. transformers 5.16.1 `ernie4_5_vl_moe`
    /// was rejected because no ERNIE checkpoint loads it and it drops the
    /// first-step floor and raises past 200:1; mlx-vlm's port was rejected
    /// because its `int()` before `ceil`/`floor` moves an edge (4x15 gives
    /// 28x112 there, 56x112 in the checkpoint code).
    fn smart_resize(&self, orig_h: u32, orig_w: u32) -> (u32, u32) {
        const MAX_RATIO: u64 = 200;
        let factor = (self.patch_size * self.spatial_merge_size) as u64;
        let (min_pixels, max_pixels) = (self.min_pixels as u64, self.max_pixels as u64);
        let area = |h: u64, w: u64| h.saturating_mul(w);
        // `round_by_factor` uses Python's `round`, which rounds half to even.
        let round_by_factor = |n: u64| (n as f64 / factor as f64).round_ties_even() as u64 * factor;
        let floor_by_factor = |n: u64| n / factor * factor;

        // A zero edge (the reference divides by it and raises) is treated as
        // one pixel so `beta` stays finite and no edge saturates.
        let (mut height, mut width) = (u64::from(orig_h.max(1)), u64::from(orig_w.max(1)));
        // Past 200:1 the reference snaps the short side and caps the long one
        // at 200 short sides: 10x3000 becomes 28x5600.
        if height.max(width) > MAX_RATIO.saturating_mul(height.min(width)) {
            let short = factor.max(round_by_factor(height.min(width)));
            let long = floor_by_factor(short.saturating_mul(MAX_RATIO));
            (height, width) = if height > width {
                (long, short)
            } else {
                (short, long)
            };
        }

        let mut h = factor.max(round_by_factor(height));
        let mut w = factor.max(round_by_factor(width));

        // Out of bounds the reference scales the (clamped) original size:
        // `beta = sqrt(h * w / max_pixels)`, then `floor(h / beta / factor)`
        // (`ceil(h * beta / factor)` under `min_pixels`). The one-factor
        // floor on the rescaled edge is a deviation where the reference
        // would produce 0 and raise.
        let orig_area = area(height, width) as f64;
        let (height, width, factor_f) = (height as f64, width as f64, factor as f64);
        let snap = |steps: f64| (steps as u64).max(1).saturating_mul(factor);
        let pixels = area(h, w);
        if pixels > max_pixels {
            let beta = (orig_area / max_pixels as f64).sqrt();
            h = snap((height / beta / factor_f).floor());
            w = snap((width / beta / factor_f).floor());
        } else if pixels < min_pixels {
            let beta = (min_pixels as f64 / orig_area).sqrt();
            h = snap((height * beta / factor_f).ceil());
            w = snap((width * beta / factor_f).ceil());
        }
        (
            u32::try_from(h).unwrap_or(u32::MAX),
            u32::try_from(w).unwrap_or(u32::MAX),
        )
    }

    /// Per image `(t = 1, h_patches, w_patches)`.
    pub fn compute_grid_thw(&self, images: &[image::DynamicImage]) -> Vec<(i32, i32, i32)> {
        images
            .iter()
            .map(|img| {
                let (h, w) = self.smart_resize(img.height(), img.width());
                (
                    1i32,
                    (h as usize / self.patch_size) as i32,
                    (w as usize / self.patch_size) as i32,
                )
            })
            .collect()
    }

    /// Preprocess to `(total_patches, 3 * p * p)` rows in merge-window order
    /// plus `grid_thw`.
    pub fn preprocess_with_grid(
        &self,
        images: &[image::DynamicImage],
    ) -> (UniquePtr<MlxArray>, Vec<(i32, i32, i32)>) {
        let grid_thw = self.compute_grid_thw(images);
        let p = self.patch_size;
        let merge = self.spatial_merge_size;
        let row_width = 3 * p * p;
        let mut all_rows: Vec<f32> = Vec::new();

        for (img_idx, img) in images.iter().enumerate() {
            let (_t, gh, gw) = grid_thw[img_idx];
            let (gh, gw) = (gh as usize, gw as usize);
            let (target_h, target_w) = (gh * p, gw * p);

            let resized =
                img.resize_exact(target_w as u32, target_h as u32, FilterType::CatmullRom);
            let rgb = resized.to_rgb8();

            // Normalize once into channel-major planes.
            let mut planes = vec![0f32; 3 * target_h * target_w];
            for y in 0..target_h {
                for x in 0..target_w {
                    let px = rgb.get_pixel(x as u32, y as u32);
                    for c in 0..3 {
                        let v = px[c] as f32 / 255.0;
                        planes[c * target_h * target_w + y * target_w + x] =
                            (v - self.mean[c]) / self.std[c];
                    }
                }
            }

            // Merge-window row order: (window_row, window_col, intra_row,
            // intra_col); each row flattens (channel, pixel_row, pixel_col).
            for wr in 0..gh / merge {
                for wc in 0..gw / merge {
                    for ir in 0..merge {
                        for ic in 0..merge {
                            let py = wr * merge + ir;
                            let px_col = wc * merge + ic;
                            let y0 = py * p;
                            let x0 = px_col * p;
                            for c in 0..3 {
                                let plane = &planes[c * target_h * target_w..];
                                for dy in 0..p {
                                    let base = (y0 + dy) * target_w + x0;
                                    all_rows.extend_from_slice(&plane[base..base + p]);
                                }
                            }
                        }
                    }
                }
            }
        }

        let total_rows: usize = grid_thw.iter().map(|&(t, h, w)| (t * h * w) as usize).sum();
        let pixel_values =
            mlxcel_core::from_slice_f32(&all_rows, &[total_rows as i32, row_width as i32]);
        (pixel_values, grid_thw)
    }
}

impl ImageProcessor for Ernie45VlProcessor {
    fn preprocess(&self, images: &[image::DynamicImage]) -> UniquePtr<MlxArray> {
        let (pixel_values, _) = self.preprocess_with_grid(images);
        pixel_values
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected values are the reference `smart_resize` (transformers 5.24.1
    /// `ernie4_5_vl_moe` and mlx-vlm `ernie4_5_moe_vl`, which agree), whose
    /// `round_by_factor` uses Python's `round`: a tie goes to the even side.
    #[test]
    fn smart_resize_breaks_ties_to_even_like_python_round() {
        let proc = Ernie45VlProcessor::default();
        // 854 / 28 = 30.5 -> 30; 630 / 28 = 22.5 -> 22; 350 / 28 = 12.5 -> 12.
        assert_eq!(proc.smart_resize(480, 854), (476, 840));
        assert_eq!(proc.smart_resize(630, 1200), (616, 1204));
        assert_eq!(proc.smart_resize(350, 350), (336, 336));
        // A non-tie and an odd tie (1050 / 28 = 37.5 -> 38) do not move.
        assert_eq!(proc.smart_resize(480, 640), (476, 644));
        assert_eq!(proc.smart_resize(700, 1050), (700, 1064));
    }

    #[test]
    fn grid_is_multiple_of_merge_and_rows_are_588_wide() {
        let proc = Ernie45VlProcessor::default();
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            300,
            200,
            image::Rgb([100, 150, 200]),
        ));
        let (pixels, grid) = proc.preprocess_with_grid(std::slice::from_ref(&img));
        let (t, h, w) = grid[0];
        assert_eq!(t, 1);
        assert_eq!(h % 2, 0);
        assert_eq!(w % 2, 0);
        assert_eq!(
            mlxcel_core::array_shape(&pixels),
            vec![h * w, 588],
            "rows must be (patches, 3*14*14) with no temporal duplication"
        );
    }

    #[test]
    fn merge_window_row_order_is_load_bearing() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // A 56x56 image -> 4x4 patch grid -> 4 merge windows of 4 rows each.
        // Paint each 28x28 merge-window block a distinct value; then every 4
        // consecutive output rows must be constant within one window and the
        // window order must be row-major over windows.
        let mut rgb = image::RgbImage::new(56, 56);
        for y in 0..56 {
            for x in 0..56 {
                let wr = y / 28;
                let wc = x / 28;
                let v = (wr * 2 + wc) as u8 * 60 + 30;
                rgb.put_pixel(x, y, image::Rgb([v, v, v]));
            }
        }
        let img = image::DynamicImage::ImageRgb8(rgb);
        // Uniform mean/std so a solid gray block yields constant rows (the
        // default per-channel CLIP constants would vary within a row).
        let proc = Ernie45VlProcessor {
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            ..Ernie45VlProcessor::default()
        };
        let (pixels, grid) = proc.preprocess_with_grid(std::slice::from_ref(&img));
        assert_eq!(grid[0], (1, 4, 4));

        mlxcel_core::eval(&pixels);
        // Row r belongs to window r / 4; all 4 rows of a window share the same
        // (normalized) constant value, and windows come in order 0, 1, 2, 3.
        let mut window_means = Vec::new();
        for window in 0..4 {
            let rows = mlxcel_core::slice(&pixels, &[window * 4, 0], &[window * 4 + 4, 588]);
            let mean = mlxcel_core::mean_axis(&rows, 1, false);
            let mean = mlxcel_core::mean_axis(&mean, 0, false);
            mlxcel_core::eval(&mean);
            window_means.push(mlxcel_core::item_f32(&mean));
            // Within-window variance must be ~0 (solid color block).
            let sq = mlxcel_core::multiply(&rows, &rows);
            let mean_sq = mlxcel_core::mean_axis(&sq, 1, false);
            let mean_sq = mlxcel_core::mean_axis(&mean_sq, 0, false);
            mlxcel_core::eval(&mean_sq);
            let var = mlxcel_core::item_f32(&mean_sq)
                - window_means[window as usize] * window_means[window as usize];
            assert!(
                var.abs() < 1e-3,
                "window {window} rows must be one solid block, var {var}"
            );
        }
        // Values 30, 90, 150, 210 normalized are strictly increasing.
        for i in 1..4 {
            assert!(
                window_means[i] > window_means[i - 1],
                "windows must be emitted row-major: {window_means:?}"
            );
        }
    }

    /// Over `max_pixels` the reference (transformers 5.24.1 `ernie4_5_vl_moe`
    /// and mlx-vlm `ernie4_5_moe_vl`, which agree here) scales the original
    /// size by `beta = sqrt(h * w / max_pixels)`; no input has an even `x.5`
    /// edge, so tie rounding (#3463) does not enter.
    #[test]
    fn smart_resize_rescales_out_of_bounds_images_from_the_original_size() {
        let proc = Ernie45VlProcessor::default();
        assert_eq!(proc.smart_resize(1050, 1680), (784, 1260));
        assert_eq!(proc.smart_resize(772, 1372), (728, 1316));
        assert_eq!(proc.smart_resize(768, 1366), (728, 1316));
        // In bounds, or clamped to the same multiple either way: unchanged.
        assert_eq!(proc.smart_resize(1080, 1920), (728, 1316));
        assert_eq!(proc.smart_resize(3000, 4000), (840, 1148));
        assert_eq!(proc.smart_resize(480, 640), (476, 644));
        assert_eq!(proc.smart_resize(30, 50), (56, 84));
    }

    /// A zero edge must not turn `beta` infinite and saturate the other edge
    /// to `u32::MAX` (a multi-gigabyte resize); it is rescaled as one pixel.
    #[test]
    fn smart_resize_zero_edge_stays_bounded() {
        let p = Ernie45VlProcessor::default();
        assert_eq!(p.smart_resize(0, 10), (28, 196));
        assert_eq!(p.smart_resize(10, 0), (196, 28));
        assert_eq!(p.smart_resize(0, 0), (56, 56));
    }

    /// The checkpoint's `processing_ernie4_5_vl.py` (see `smart_resize`)
    /// floors the first rounding step at one factor, so a thin 10x1000 image
    /// rounds to 28x1008 (28224 pixels, in bounds) and is not rescaled.
    /// transformers 5.16.1 `ernie4_5_vl_moe` has no floor and gives 28x560.
    #[test]
    fn smart_resize_thin_edge_follows_the_checkpoint_code() {
        let p = Ernie45VlProcessor::default();
        assert_eq!(p.smart_resize(10, 1000), (28, 1008));
        assert_eq!(p.smart_resize(1000, 10), (1008, 28));
    }

    /// Under `min_pixels` the checkpoint code ceils `h * beta` directly:
    /// 4x15 gives `beta = sqrt(3136 / 60) = 7.23`, `ceil(28.92 / 28) = 2` and
    /// `ceil(108.4 / 28) = 4`, so 56x112 (transformers agrees). mlx-vlm's
    /// `ceil_by_factor(int(h * beta))` truncates 28.92 to 28 first and
    /// gives 28x112.
    #[test]
    fn smart_resize_min_pixels_branch_does_not_truncate_before_ceil() {
        let p = Ernie45VlProcessor::default();
        assert_eq!(p.smart_resize(4, 15), (56, 112));
        assert_eq!(p.smart_resize(3, 19), (28, 168));
    }

    /// Past 200:1 the checkpoint code clamps the ratio instead of raising:
    /// the short side snaps to `max(28, round_by_factor(short))` and the long
    /// side becomes `floor_by_factor(short * 200)`, then the usual bounds
    /// apply. Values computed with that function: 10x3000 -> 28x5600,
    /// 1x1000 -> 28x5600, 28x8000 -> 28x5600 (mlx-vlm's `height = width //
    /// 200` clamp gives 28x2996, 28x1008 and 28x8008).
    #[test]
    fn smart_resize_clamps_extreme_aspect_like_the_checkpoint_code() {
        let p = Ernie45VlProcessor::default();
        assert_eq!(p.smart_resize(10, 3000), (28, 5600));
        assert_eq!(p.smart_resize(3000, 10), (5600, 28));
        assert_eq!(p.smart_resize(1, 1000), (28, 5600));
        assert_eq!(p.smart_resize(28, 8000), (28, 5600));
    }
}
