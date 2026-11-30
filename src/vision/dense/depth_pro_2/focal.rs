// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

//! Apple's shared focal-length (field-of-view) estimator (mlx-vlm `focal.py`:
//! `FOVHead`, `sincos_positions`, `focal_length_from_fov`,
//! `FocalLengthEstimator`).

use std::path::Path;

use anyhow::{Context, Result, ensure};
use mlxcel_core::MlxArray;
use mlxcel_core::layers::{LayerNorm, Linear};
use mlxcel_core::weights::WeightMap;

use super::config::{INPUT_MULTIPLE, PREFIX_TOKENS, backbone};
use super::trunk::{Block, CrossFrame, Dinov3Trunk};
use super::weights::{self, Array};

const HEAD_DIM: usize = 248;
const HEAD_HEADS: usize = 4;
const LONG_SIDE_RATIO: f64 = 1.7778;
const MAX_SHORT_SIDE: usize = 512;

/// Where the estimator looks: the resize target and an optional centre crop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FocalGeometry {
    pub resize: (usize, usize),
    /// `(height, width)` window kept after the crop, with its top-left offset.
    pub crop: Option<((usize, usize), (usize, usize))>,
}

/// Upstream's resize and crop rule: the short side goes to
/// `max(32, min(512, floor(min(H, W) / 32) * 32))`, both sides round
/// (Python `round`, ties to even) to multiples of 32, and a long side over
/// `1.7778 * short` is centre-cropped to `max(32, floor(1.7778 * short / 32) * 32)`.
pub fn focal_geometry(height: usize, width: usize) -> Result<FocalGeometry> {
    ensure!(
        height > 0 && width > 0,
        "Depth Pro 2 focal estimator needs a non-empty frame"
    );
    let multiple = INPUT_MULTIPLE;
    let short_input = height.min(width);
    let short = multiple.max(MAX_SHORT_SIDE.min(short_input / multiple * multiple));
    let scale = short as f64 / short_input as f64;
    let side = |size: usize| {
        let rounded = (size as f64 * scale / multiple as f64).round_ties_even();
        multiple.max(rounded as usize * multiple)
    };
    let (full_h, full_w) = (side(height), side(width));
    let (short, long) = (full_h.min(full_w), full_h.max(full_w));
    let crop = if long as f64 > LONG_SIDE_RATIO * short as f64 {
        let keep = multiple.max((LONG_SIDE_RATIO * short as f64) as usize / multiple * multiple);
        let start = (long - keep) / 2;
        Some(if full_w > full_h {
            ((full_h, keep), (0, start))
        } else {
            ((keep, full_w), (start, 0))
        })
    } else {
        None
    };
    Ok(FocalGeometry {
        resize: (full_h, full_w),
        crop,
    })
}

/// `sincos_positions(height, width, dim)` as `[height * width, dim]` f32.
pub fn sincos_positions(height: usize, width: usize, dim: usize) -> Result<Vec<f32>> {
    ensure!(
        dim >= 4 && dim.is_multiple_of(4),
        "Depth Pro 2 focal positions need a width divisible by four"
    );
    let quarter = dim / 4;
    let side = height.max(width) as f32;
    // `mx.linspace(0.0, 7.0, n)`, then `pi * 2.0 ** f` in f32.
    let frequencies: Vec<f32> = (0..quarter)
        .map(|index| {
            let t = if quarter == 1 {
                0.0
            } else {
                index as f32 / (quarter - 1) as f32
            };
            std::f32::consts::PI * 2f32.powf(7.0 * t)
        })
        .collect();
    let coordinate =
        |index: usize, size: usize| (index as f32 + 0.5 - (size as f64 / 2.0) as f32) / side;
    let mut values = Vec::with_capacity(height * width * dim);
    for row in 0..height {
        let y = coordinate(row, height);
        for column in 0..width {
            let x = coordinate(column, width);
            values.extend(frequencies.iter().map(|f| (y * f).sin()));
            values.extend(frequencies.iter().map(|f| (y * f).cos()));
            values.extend(frequencies.iter().map(|f| (x * f).sin()));
            values.extend(frequencies.iter().map(|f| (x * f).cos()));
        }
    }
    Ok(values)
}

/// `focal_length_from_fov`: the median of per-frame angles (the lower middle
/// element for an even count, as `torch.median`), on the horizontal angle for
/// portrait frames (`W < H`) and the vertical one otherwise, scaled by the
/// short side. `angles` holds `[horizontal, vertical]` degrees per frame.
pub fn focal_length_from_fov(angles: &[[f32; 2]], height: usize, width: usize) -> Result<f32> {
    ensure!(
        !angles.is_empty(),
        "Depth Pro 2 focal length needs at least one frame"
    );
    let axis = if width < height { 0 } else { 1 };
    let mut values: Vec<f32> = angles.iter().map(|pair| pair[axis]).collect();
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "Depth Pro 2 focal estimator produced a non-finite angle"
    );
    values.sort_by(f32::total_cmp);
    let angle = values[(values.len() - 1) / 2];
    let half_angle = angle * (std::f64::consts::PI / 360.0) as f32;
    Ok((0.5 * height.min(width) as f32) / half_angle.tan())
}

struct FovHead {
    tap_norms: Vec<LayerNorm>,
    proj: Linear,
    query: Array,
    prefix_embed: Array,
    blocks: Vec<Block>,
    norm: LayerNorm,
    out: Linear,
}

impl FovHead {
    fn load(weights: &WeightMap, prefix: &str, trunk_dim: usize) -> Result<Self> {
        let tap_norms = (0..4)
            .map(|index| {
                weights::layer_norm(
                    weights,
                    &format!("{prefix}.tap_norms.{index}"),
                    trunk_dim,
                    1e-5,
                )
            })
            .collect::<Result<_>>()?;
        let blocks = (0..2)
            .map(|index| {
                Block::load(
                    weights,
                    &format!("{prefix}.blocks.{index}"),
                    HEAD_DIM,
                    HEAD_HEADS,
                    false,
                    false,
                )
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            tap_norms,
            proj: weights::linear(
                weights,
                &format!("{prefix}.proj"),
                4 * trunk_dim,
                HEAD_DIM,
                true,
            )?,
            query: weights::exact(weights, &format!("{prefix}.query"), &[1, 1, HEAD_DIM])?,
            prefix_embed: weights::exact(
                weights,
                &format!("{prefix}.prefix_embed"),
                &[1, PREFIX_TOKENS, HEAD_DIM],
            )?,
            blocks,
            norm: weights::layer_norm(weights, &format!("{prefix}.norm"), HEAD_DIM, 1e-5)?,
            out: weights::linear(weights, &format!("{prefix}.out"), HEAD_DIM, 2, true)?,
        })
    }

    /// Raw two-angle logits `[T, 2]` in f32.
    fn forward(&self, taps: &[Array], grid: (usize, usize)) -> Result<Array> {
        let normed: Vec<Array> = taps
            .iter()
            .zip(&self.tap_norms)
            .map(|(tap, norm)| norm.forward(tap))
            .collect();
        let parts: Vec<&MlxArray> = normed.iter().map(|tap| &**tap).collect();
        let x = self
            .proj
            .forward(&mlxcel_core::concatenate_many(&parts, -1));
        let shape = mlxcel_core::array_shape(&x);
        let (frames, tokens, dim) = (shape[0], shape[1], shape[2]);
        let prefix = mlxcel_core::add(
            &mlxcel_core::slice(&x, &[0, 0, 0], &[frames, PREFIX_TOKENS as i32, dim]),
            &self.prefix_embed,
        );
        // Focal inputs are multiples of 32, so the 16 px patch grid is even.
        ensure!(
            grid.0.is_multiple_of(2) && grid.1.is_multiple_of(2),
            "Depth Pro 2 focal grid must be even"
        );
        let (pooled_h, pooled_w) = (grid.0 / 2, grid.1 / 2);
        let (h, w) = (i32::try_from(pooled_h)?, i32::try_from(pooled_w)?);
        let patches = mlxcel_core::slice(&x, &[0, PREFIX_TOKENS as i32, 0], &[frames, tokens, dim]);
        // `mean(axis=(2, 4))` over the 2x2 window, as one four-value reduction.
        let patches = mlxcel_core::reshape(&patches, &[frames, h, 2, w, 2, dim]);
        let patches = mlxcel_core::transpose_axes(&patches, &[0, 1, 3, 2, 4, 5]);
        let patches = mlxcel_core::reshape(&patches, &[frames, h * w, 4, dim]);
        let patches = mlxcel_core::mean_axis(&patches, 2, false);
        let positions = sincos_positions(pooled_h, pooled_w, HEAD_DIM)?;
        let positions = mlxcel_core::from_slice_f32(&positions, &[h * w, dim]);
        let positions = mlxcel_core::astype(&positions, mlxcel_core::array_dtype(&patches));
        let patches = mlxcel_core::add(&patches, &positions);
        let query = mlxcel_core::broadcast_to(&self.query, &[frames, 1, dim]);
        let mut x = mlxcel_core::concatenate_many(&[&query, &prefix, &patches], 1);
        for block in &self.blocks {
            x = block.forward(&x, None)?;
        }
        let first = mlxcel_core::reshape(
            &mlxcel_core::slice(&x, &[0, 0, 0], &[frames, 1, dim]),
            &[frames, dim],
        );
        let out = self.out.forward(&self.norm.forward(&first));
        Ok(mlxcel_core::astype(&out, mlxcel_core::dtype::FLOAT32))
    }
}

/// `FocalLengthEstimator`: a ViT-S DINOv3 trunk with taps `(2, 5, 8, 11)`
/// run per frame, and the FOV head.
pub struct FocalEstimator {
    trunk: Dinov3Trunk,
    head: FovHead,
}

impl FocalEstimator {
    /// Load from `prefix` (`"fov."` when bundled, `""` for `apple/DepthPro2-focal`).
    pub fn load(weights: &WeightMap, prefix: &str) -> Result<Self> {
        let small = backbone("vit_small_patch16_dinov3").expect("ViT-S preset");
        Ok(Self {
            trunk: Dinov3Trunk::load(
                weights,
                &format!("{prefix}trunk"),
                small,
                &[2, 5, 8, 11],
                &[5, 7, 9, 11],
            )?,
            head: FovHead::load(weights, &format!("{prefix}head"), small.dim)?,
        })
    }

    /// The standalone `apple/DepthPro2-focal` checkpoint directory.
    pub fn from_dir(path: &Path) -> Result<Self> {
        ensure!(
            path.is_dir(),
            "Depth Pro 2 focal_checkpoint is not a directory: {}",
            path.display()
        );
        let weights = weights::load(path)?;
        Self::load(&weights, "")
            .with_context(|| format!("load Depth Pro 2 focal estimator from {}", path.display()))
    }

    /// Horizontal and vertical field of view in degrees for each normalized
    /// `[T, H, W, 3]` frame, restored to the full frame after the centre crop.
    pub fn angles(&self, pixels: &MlxArray) -> Result<Vec<[f32; 2]>> {
        let shape = mlxcel_core::array_shape(pixels);
        ensure!(
            shape.len() == 4 && shape[3] == 3,
            "Depth Pro 2 focal estimator expects (T, H, W, 3)"
        );
        let geometry = focal_geometry(shape[1] as usize, shape[2] as usize)?;
        let (full_h, full_w) = geometry.resize;
        let resized = crate::vision::dense::interpolate::resize_bilinear_nhwc(
            pixels,
            (full_h, full_w),
            false,
            true,
        )?;
        let (resized, (crop_h, crop_w)) = match geometry.crop {
            Some(((keep_h, keep_w), (top, left))) => {
                let stop = [
                    shape[0],
                    i32::try_from(top + keep_h)?,
                    i32::try_from(left + keep_w)?,
                    3,
                ];
                let start = [0, i32::try_from(top)?, i32::try_from(left)?, 0];
                (
                    mlxcel_core::slice(&resized, &start, &stop),
                    (keep_h, keep_w),
                )
            }
            None => (resized, (full_h, full_w)),
        };
        let (taps, grid) = self.trunk.encode(&resized, CrossFrame::Independent)?;
        let logits = self.head.forward(&taps, grid)?;
        let one = mlxcel_core::from_slice_f32(&[1.0], &[]);
        let degrees = mlxcel_core::add(
            &one,
            &mlxcel_core::multiply_scalar(&mlxcel_core::sigmoid(&logits), 178.0),
        );
        let degrees = if geometry.crop.is_some() {
            // Restore the full frame's FoV at the same focal length.
            let scale = mlxcel_core::from_slice_f32(
                &[
                    (full_w as f64 / crop_w as f64) as f32,
                    (full_h as f64 / crop_h as f64) as f32,
                ],
                &[2],
            );
            let half =
                mlxcel_core::multiply_scalar(&degrees, (std::f64::consts::PI / 360.0) as f32);
            let restored =
                mlxcel_core::arctan(&mlxcel_core::multiply(&scale, &mlxcel_core::tan(&half)));
            mlxcel_core::multiply_scalar(&restored, (360.0 / std::f64::consts::PI) as f32)
        } else {
            degrees
        };
        mlxcel_core::eval(&degrees);
        let values = mlxcel_core::utils::array_to_vec_f32(&degrees);
        ensure!(
            values.len() == shape[0] as usize * 2,
            "Depth Pro 2 focal estimator returned {} values",
            values.len()
        );
        Ok(values
            .chunks_exact(2)
            .map(|pair| [pair[0], pair[1]])
            .collect())
    }
}

#[cfg(test)]
#[path = "focal_tests.rs"]
mod tests;
