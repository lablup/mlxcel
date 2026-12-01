// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

//! Depth Pro 2 reassembly, DPT decoder and depth head (mlx-vlm
//! `depth_pro_2.py`: `ResidualBlock`, `FusionBlock`, `DPTDecoder`,
//! `Model.__call__`, and `MultiViewEncoder.decode_features` from `encoder.py`).

use anyhow::{Result, ensure};
use mlxcel_core::MlxArray;
use mlxcel_core::weights::WeightMap;

use super::config::{DepthPro2Config, INPUT_MULTIPLE, PREFIX_TOKENS};
use super::focal::FocalEstimator;
use super::trunk::{CrossFrame, CrossFrameCache, Dinov3Trunk};
use super::weights::{Array, Conv2d, ConvTranspose2d};

struct ResidualBlock {
    first: Conv2d,
    second: Conv2d,
}

impl ResidualBlock {
    fn load(weights: &WeightMap, prefix: &str, dim: usize) -> Result<Self> {
        let conv = |index: usize| {
            Conv2d::load(
                weights,
                &format!("{prefix}.residual.{index}"),
                dim,
                dim,
                3,
                1,
                1,
                true,
            )
        };
        Ok(Self {
            first: conv(1)?,
            second: conv(3)?,
        })
    }

    fn forward(&self, x: &MlxArray) -> Array {
        let residual = self.first.forward(&mlxcel_core::relu(x));
        let residual = self.second.forward(&mlxcel_core::relu(&residual));
        mlxcel_core::add(x, &residual)
    }
}

struct FusionBlock {
    resnet1: Option<ResidualBlock>,
    resnet2: ResidualBlock,
    deconv: ConvTranspose2d,
    out_conv: Conv2d,
}

impl FusionBlock {
    fn load(weights: &WeightMap, prefix: &str, dim: usize, with_skip: bool) -> Result<Self> {
        Ok(Self {
            resnet1: with_skip
                .then(|| ResidualBlock::load(weights, &format!("{prefix}.resnet1"), dim))
                .transpose()?,
            resnet2: ResidualBlock::load(weights, &format!("{prefix}.resnet2"), dim)?,
            deconv: ConvTranspose2d::load(weights, &format!("{prefix}.deconv"), dim, 2, false)?,
            out_conv: Conv2d::load(
                weights,
                &format!("{prefix}.out_conv"),
                dim,
                dim,
                1,
                1,
                0,
                true,
            )?,
        })
    }

    fn forward(&self, x: &MlxArray, skip: Option<&MlxArray>) -> Array {
        let x = match (skip, &self.resnet1) {
            (Some(skip), Some(resnet1)) => mlxcel_core::add(x, &resnet1.forward(skip)),
            _ => mlxcel_core::copy(x),
        };
        self.out_conv
            .forward(&self.deconv.forward(&self.resnet2.forward(&x)))
    }
}

enum Resample {
    Up(ConvTranspose2d),
    Down(Conv2d),
}

pub struct DepthPro2Model {
    pub trunk: Dinov3Trunk,
    reassemble: Vec<(Conv2d, Option<Resample>)>,
    decoder_convs: Vec<Conv2d>,
    fusions: Vec<FusionBlock>,
    head_in: Conv2d,
    head_up: ConvTranspose2d,
    head_mid: Conv2d,
    head_out: Conv2d,
    pub fov: Option<FocalEstimator>,
}

impl DepthPro2Model {
    pub fn load(weights: &WeightMap, config: &DepthPro2Config) -> Result<Self> {
        let backbone = config.validate()?;
        let trunk = Dinov3Trunk::load(
            weights,
            "encoder",
            backbone,
            &config.reassembled_blocks,
            &config.cross_frame_blocks,
        )?;
        let widths = &config.dims_reassemble;
        let mut reassemble = Vec::with_capacity(4);
        for (index, &width) in widths.iter().enumerate() {
            let prefix = format!("encoder.reassemble.{index}");
            let project = Conv2d::load(
                weights,
                &format!("{prefix}.0"),
                backbone.dim,
                width,
                1,
                1,
                0,
                true,
            )?;
            let resample = match index {
                0 | 1 => Some(Resample::Up(ConvTranspose2d::load(
                    weights,
                    &format!("{prefix}.1"),
                    width,
                    if index == 0 { 4 } else { 2 },
                    true,
                )?)),
                3 => Some(Resample::Down(Conv2d::load(
                    weights,
                    &format!("{prefix}.1"),
                    width,
                    width,
                    3,
                    2,
                    1,
                    true,
                )?)),
                _ => None,
            };
            reassemble.push((project, resample));
        }
        let dim = config.dim_decoder;
        let decoder_convs = widths
            .iter()
            .enumerate()
            .map(|(index, &width)| {
                Conv2d::load(
                    weights,
                    &format!("decoder.convs.{index}"),
                    width,
                    dim,
                    3,
                    1,
                    1,
                    false,
                )
            })
            .collect::<Result<_>>()?;
        let fusions = (0..4)
            .map(|index| {
                FusionBlock::load(weights, &format!("decoder.fusions.{index}"), dim, index < 3)
            })
            .collect::<Result<_>>()?;
        let half = dim / 2;
        let fov = config
            .fov
            .then(|| FocalEstimator::load(weights, "fov."))
            .transpose()?;
        Ok(Self {
            trunk,
            reassemble,
            decoder_convs,
            fusions,
            head_in: Conv2d::load(weights, "head.0", dim, half, 3, 1, 1, true)?,
            head_up: ConvTranspose2d::load(weights, "head.1", half, 2, true)?,
            head_mid: Conv2d::load(weights, "head.2", half, 32, 3, 1, 1, true)?,
            head_out: Conv2d::load(weights, "head.4", 32, 1, 1, 1, 0, true)?,
            fov,
        })
    }

    /// `MultiViewEncoder.decode_features` for one frame's taps.
    fn decode_features(&self, taps: &[Array], grid: (usize, usize)) -> Result<Vec<Array>> {
        let dim = self.trunk.backbone.dim as i32;
        let (grid_h, grid_w) = (i32::try_from(grid.0)?, i32::try_from(grid.1)?);
        taps.iter()
            .zip(&self.reassemble)
            .map(|(tap, (project, resample))| {
                let shape = mlxcel_core::array_shape(tap);
                let patches = mlxcel_core::slice(tap, &[0, PREFIX_TOKENS as i32, 0], &shape);
                let feature =
                    project.forward(&mlxcel_core::reshape(&patches, &[-1, grid_h, grid_w, dim]));
                Ok(match resample {
                    Some(Resample::Up(layer)) => layer.forward(&feature),
                    Some(Resample::Down(layer)) => layer.forward(&feature),
                    None => feature,
                })
            })
            .collect()
    }

    fn decode(&self, pyramid: &[Array]) -> Array {
        let mut x = self.fusions[3].forward(&self.decoder_convs[3].forward(&pyramid[3]), None);
        for index in [2, 1, 0] {
            let skip = self.decoder_convs[index].forward(&pyramid[index]);
            x = self.fusions[index].forward(&x, Some(&skip));
        }
        x
    }

    /// Conv 3x3 to `dim / 2`, ConvTranspose 2x, Conv 3x3 to 32, ReLU,
    /// Conv 1x1 to 1, ReLU.
    fn head(&self, x: &MlxArray) -> Array {
        let x = self.head_up.forward(&self.head_in.forward(x));
        let x = mlxcel_core::relu(&self.head_mid.forward(&x));
        mlxcel_core::relu(&self.head_out.forward(&x))
    }

    /// `Model.__call__`: focal-normalized inverse depth `[T, H, W]` (f32) for a
    /// normalized `[T, H, W, 3]` clip. `cache` selects one-frame streaming.
    pub fn forward(&self, pixels: &MlxArray, cache: Option<&mut CrossFrameCache>) -> Result<Array> {
        let shape = mlxcel_core::array_shape(pixels);
        ensure!(
            shape.len() == 4 && shape[3] == 3,
            "Depth Pro 2 expects a (T, H, W, 3) RGB clip"
        );
        let (frames, height, width) = (shape[0], shape[1], shape[2]);
        ensure!(
            frames >= 1 && height >= 1 && width >= 1,
            "Depth Pro 2 needs at least one non-empty frame"
        );
        ensure!(
            cache.is_none() || frames == 1,
            "Cached Depth Pro 2 inference takes one frame at a time"
        );
        let padded = edge_pad(pixels, INPUT_MULTIPLE as i32)?;
        let mode = match cache {
            Some(cache) => CrossFrame::Cached(cache),
            None => CrossFrame::Joint,
        };
        let (features, grid) = self.trunk.encode(&padded, mode)?;
        let mut depths = Vec::with_capacity(frames as usize);
        // At native video resolution the pyramid can dominate memory, so decode
        // one frame at a time, as upstream does.
        for frame in 0..frames {
            let taps: Vec<Array> = features
                .iter()
                .map(|feature| {
                    let shape = mlxcel_core::array_shape(feature);
                    let mut stop = shape.clone();
                    stop[0] = frame + 1;
                    mlxcel_core::slice(feature, &[frame, 0, 0], &stop)
                })
                .collect();
            let pyramid = self.decode_features(&taps, grid)?;
            let x = self.decode(&pyramid);
            let x = self.head(&x);
            let depth = mlxcel_core::slice(&x, &[0, 0, 0, 0], &[1, height, width, 1]);
            let depth = mlxcel_core::reshape(&depth, &[1, height, width]);
            let depth = mlxcel_core::astype(&depth, mlxcel_core::dtype::FLOAT32);
            if frames > 1 {
                mlxcel_core::eval(&depth);
            }
            depths.push(depth);
        }
        if frames == 1 {
            return Ok(depths.pop().expect("one frame"));
        }
        let parts: Vec<&MlxArray> = depths.iter().map(|depth| &**depth).collect();
        Ok(mlxcel_core::concatenate_many(&parts, 0))
    }
}

/// `mx.pad(x, ((0, 0), (0, -H % m), (0, -W % m), (0, 0)), mode="edge")`.
pub fn edge_pad(x: &MlxArray, multiple: i32) -> Result<Array> {
    let shape = mlxcel_core::array_shape(x);
    ensure!(shape.len() == 4, "Depth Pro 2 edge padding expects NHWC");
    let mut padded = mlxcel_core::copy(x);
    for axis in [1usize, 2] {
        let size = mlxcel_core::array_shape(&padded)[axis];
        let pad = (multiple - size % multiple) % multiple;
        if pad == 0 {
            continue;
        }
        let dims = mlxcel_core::array_shape(&padded);
        let mut start = [0; 4];
        start[axis] = size - 1;
        let edge = mlxcel_core::slice(&padded, &start, &dims);
        let mut target = dims.clone();
        target[axis] = pad;
        let edge = mlxcel_core::broadcast_to(&edge, &target);
        padded = mlxcel_core::concatenate(&padded, &edge, axis as i32);
    }
    Ok(padded)
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
