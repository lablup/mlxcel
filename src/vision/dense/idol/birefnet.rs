// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! BiRefNet background removal for IDOL (mlx-vlm
//! `mlx_vlm/models/idol/birefnet.py`), adapted from speridlabs/idol-sdk
//! (Apache-2.0). NHWC, f32 for numerical stability, as upstream keeps it.
use super::birefnet_swin::SwinLarge;
use super::deform_conv::{BatchNorm, Conv2d, DeformableConv2d};
use super::layers::{Array, F32, cast};
use crate::vision::dense::interpolate::resize_bilinear_nhwc;
use crate::vision::dense::preprocess::{IMAGENET_MEAN, IMAGENET_STD};
use anyhow::{Result, ensure};
use image::{RgbImage, RgbaImage};
use mlxcel_core::{self as mx, MlxArray, weights::WeightMap};

const INPUT_SIZE: usize = 1024;

/// Bilinear resize with PyTorch's `align_corners=True` convention.
fn resize(x: &MlxArray, h: i32, w: i32) -> Result<Array> {
    let out = resize_bilinear_nhwc(x, (h as usize, w as usize), true, false)?;
    Ok(cast(&out, mx::array_dtype(x)))
}

fn dims(x: &MlxArray) -> (i32, i32) {
    let s = mx::array_shape(x);
    (s[1], s[2])
}

struct AsppModule {
    conv: DeformableConv2d,
    bn: BatchNorm,
}

impl AsppModule {
    fn load(w: &WeightMap, prefix: &str, channels: i32, kernel: i32) -> Result<Self> {
        Ok(Self {
            conv: DeformableConv2d::load(
                w,
                &format!("{prefix}.atrous_conv"),
                channels,
                256,
                kernel,
                kernel / 2,
            )?,
            bn: BatchNorm::load(w, &format!("{prefix}.bn"), 256)?,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<Array> {
        Ok(mx::relu(&self.bn.forward(&*self.conv.forward(x)?)))
    }
}

struct AsppDeformable {
    aspp1: AsppModule,
    deforms: Vec<AsppModule>,
    pool_conv: Conv2d,
    pool_bn: BatchNorm,
    conv1: Conv2d,
    bn1: BatchNorm,
}

impl AsppDeformable {
    fn load(w: &WeightMap, prefix: &str, channels: i32) -> Result<Self> {
        Ok(Self {
            aspp1: AsppModule::load(w, &format!("{prefix}.aspp1"), channels, 1)?,
            deforms: [1, 3, 7]
                .iter()
                .enumerate()
                .map(|(i, &k)| {
                    AsppModule::load(w, &format!("{prefix}.aspp_deforms.{i}"), channels, k)
                })
                .collect::<Result<_>>()?,
            pool_conv: Conv2d::load(
                w,
                &format!("{prefix}.global_avg_pool.1"),
                channels,
                256,
                1,
                1,
                0,
                false,
            )?,
            pool_bn: BatchNorm::load(w, &format!("{prefix}.global_avg_pool.2"), 256)?,
            conv1: Conv2d::load(
                w,
                &format!("{prefix}.conv1"),
                256 * 5,
                channels,
                1,
                1,
                0,
                false,
            )?,
            bn1: BatchNorm::load(w, &format!("{prefix}.bn1"), channels)?,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<Array> {
        let (h, w) = dims(x);
        let mut parts = vec![self.aspp1.forward(x)?];
        for module in &self.deforms {
            parts.push(module.forward(x)?);
        }
        let pooled = mx::mean_axis(&mx::mean_axis(x, 1, true), 2, true);
        let pooled = mx::relu(&self.pool_bn.forward(&*self.pool_conv.forward(&pooled)?));
        parts.push(resize(&pooled, h, w)?);
        let refs: Vec<&MlxArray> = parts.iter().map(|p| &**p).collect();
        let h = self.conv1.forward(&mx::concatenate_many(&refs, -1))?;
        Ok(mx::relu(&self.bn1.forward(&h)))
    }
}

struct DecoderBlock {
    conv_in: Conv2d,
    bn_in: BatchNorm,
    attention: AsppDeformable,
    conv_out: Conv2d,
    bn_out: BatchNorm,
}

impl DecoderBlock {
    fn load(w: &WeightMap, prefix: &str, input: i32, output: i32) -> Result<Self> {
        const INTER: i32 = 64;
        Ok(Self {
            conv_in: Conv2d::load(w, &format!("{prefix}.conv_in"), input, INTER, 3, 1, 1, true)?,
            bn_in: BatchNorm::load(w, &format!("{prefix}.bn_in"), INTER)?,
            attention: AsppDeformable::load(w, &format!("{prefix}.dec_att"), INTER)?,
            conv_out: Conv2d::load(
                w,
                &format!("{prefix}.conv_out"),
                INTER,
                output,
                3,
                1,
                1,
                true,
            )?,
            bn_out: BatchNorm::load(w, &format!("{prefix}.bn_out"), output)?,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<Array> {
        let h = mx::relu(&self.bn_in.forward(&*self.conv_in.forward(x)?));
        let h = self.attention.forward(&h)?;
        Ok(self.bn_out.forward(&*self.conv_out.forward(&h)?))
    }
}

struct SimpleConvs {
    conv1: Conv2d,
    conv_out: Conv2d,
}

impl SimpleConvs {
    fn load(w: &WeightMap, prefix: &str, input: i32, output: i32) -> Result<Self> {
        Ok(Self {
            conv1: Conv2d::load(w, &format!("{prefix}.conv1"), input, 64, 3, 1, 1, true)?,
            conv_out: Conv2d::load(w, &format!("{prefix}.conv_out"), 64, output, 3, 1, 1, true)?,
        })
    }

    fn forward(&self, x: &MlxArray) -> Result<Array> {
        self.conv_out.forward(&*self.conv1.forward(x)?)
    }
}

/// Tile `image [B, H, W, C]` into `[B, h, w, C * (H/h) * (W/w)]` patches.
fn image_to_patches(image: &MlxArray, h: i32, w: i32) -> Array {
    let s = mx::array_shape(image);
    let (b, hf, wf, c) = (s[0], s[1], s[2], s[3]);
    let (hg, wg) = (hf / h, wf / w);
    let x = mx::reshape(image, &[b, hg, h, wg, w, c]);
    let x = mx::transpose_axes(&x, &[0, 2, 4, 5, 1, 3]);
    mx::reshape(&x, &[b, h, w, c * hg * wg])
}

struct Gate {
    conv: Conv2d,
    bn: BatchNorm,
    attention: Conv2d,
}

struct Decoder {
    inputs: Vec<SimpleConvs>,
    blocks: Vec<DecoderBlock>,
    conv_out: Conv2d,
    laterals: Vec<Conv2d>,
    gates: Vec<Gate>,
}

impl Decoder {
    fn load(w: &WeightMap) -> Result<Self> {
        const C: [i32; 4] = [3072, 1536, 768, 384];
        let inputs = [
            (3, C[3] / 8),
            (48, C[2] / 8),
            (192, C[1] / 8),
            (768, C[0] / 8),
            (3072, C[0] / 8),
        ]
        .iter()
        .enumerate()
        .map(|(i, &(a, b))| SimpleConvs::load(w, &format!("decoder.ipt_blk{}", i + 1), a, b))
        .collect::<Result<_>>()?;
        let blocks = [
            (C[3] + C[2] / 8, C[3] / 2),
            (C[2] + C[1] / 8, C[3]),
            (C[1] + C[0] / 8, C[2]),
            (C[0] + C[0] / 8, C[1]),
        ]
        .iter()
        .enumerate()
        .map(|(i, &(a, b))| DecoderBlock::load(w, &format!("decoder.decoder_block{}", i + 1), a, b))
        .collect::<Result<_>>()?;
        let mut laterals = Vec::new();
        let mut gates = Vec::new();
        for (i, channels) in [(2, C[3]), (3, C[2]), (4, C[1])] {
            laterals.push(Conv2d::load(
                w,
                &format!("decoder.lateral_block{i}.conv"),
                channels,
                channels,
                1,
                1,
                0,
                true,
            )?);
            gates.push(Gate {
                conv: Conv2d::load(
                    w,
                    &format!("decoder.gdt_convs_{i}.0"),
                    channels,
                    16,
                    3,
                    1,
                    1,
                    true,
                )?,
                bn: BatchNorm::load(w, &format!("decoder.gdt_convs_{i}.1"), 16)?,
                attention: Conv2d::load(
                    w,
                    &format!("decoder.gdt_convs_attn_{i}.0"),
                    16,
                    1,
                    1,
                    1,
                    0,
                    true,
                )?,
            });
        }
        Ok(Self {
            inputs,
            blocks,
            conv_out: Conv2d::load(
                w,
                "decoder.conv_out1.0",
                C[3] / 2 + C[3] / 8,
                1,
                1,
                1,
                0,
                true,
            )?,
            laterals,
            gates,
        })
    }

    fn forward(&self, x: &MlxArray, skips: [&MlxArray; 3], x4: &MlxArray) -> Result<Array> {
        let mut h = mx::copy(x4);
        // Stages 4, 3 and 2 refine against the stride 16, 8 and 4 features.
        for (stage, skip) in [(4usize, skips[2]), (3, skips[1]), (2, skips[0])] {
            let (hh, hw) = dims(&h);
            let patches = self.inputs[stage].forward(&image_to_patches(x, hh, hw))?;
            h = mx::concatenate(&h, &patches, -1);
            h = self.blocks[stage - 1].forward(&h)?;
            let gate = &self.gates[stage - 2];
            let g = mx::relu(&gate.bn.forward(&*gate.conv.forward(&h)?));
            let g = gate.attention.forward(&g)?;
            let (sh, sw) = dims(skip);
            h = mx::add(
                &*resize(&mx::multiply(&h, &mx::sigmoid(&g)), sh, sw)?,
                &*self.laterals[stage - 2].forward(skip)?,
            );
            mx::eval(&h);
        }
        let (hh, hw) = dims(&h);
        let patches = self.inputs[1].forward(&image_to_patches(x, hh, hw))?;
        h = self.blocks[0].forward(&mx::concatenate(&h, &patches, -1))?;
        let (xh, xw) = dims(x);
        h = resize(&h, xh, xw)?;
        let input = self.inputs[0].forward(x)?;
        self.conv_out.forward(&mx::concatenate(&h, &input, -1))
    }
}

pub struct BiRefNet {
    backbone: SwinLarge,
    squeeze: DecoderBlock,
    decoder: Decoder,
}

impl BiRefNet {
    pub fn from_weights(w: &WeightMap) -> Result<Self> {
        Ok(Self {
            backbone: SwinLarge::load(w)?,
            squeeze: DecoderBlock::load(w, "squeeze_module.0", 3072 + 384 + 768 + 1536, 3072)?,
            decoder: Decoder::load(w)?,
        })
    }

    /// Foreground probability `[B, H, W, 1]` for normalized pixels `[B, H, W, 3]`.
    pub fn forward(&self, x: &MlxArray) -> Result<Array> {
        let (h, w) = dims(x);
        let full = self.backbone.forward(x)?;
        let half = self.backbone.forward(&*resize(x, h / 2, w / 2)?)?;
        let mut levels = Vec::with_capacity(4);
        for (a, b) in full.iter().zip(&half) {
            let (ah, aw) = dims(a);
            levels.push(mx::concatenate(a, &*resize(b, ah, aw)?, -1));
        }
        let (h4, w4) = dims(&levels[3]);
        let mut context = Vec::with_capacity(4);
        for level in &levels[..3] {
            context.push(resize(level, h4, w4)?);
        }
        context.push(mx::copy(&levels[3]));
        let refs: Vec<&MlxArray> = context.iter().map(|c| &**c).collect();
        let squeezed = self.squeeze.forward(&mx::concatenate_many(&refs, -1))?;
        let logits = self
            .decoder
            .forward(x, [&levels[0], &levels[1], &levels[2]], &squeezed)?;
        Ok(mx::sigmoid(&logits))
    }

    /// `remove_background`: predict an alpha channel for an RGB image.
    pub fn remove_background(&self, image: &RgbImage) -> Result<RgbaImage> {
        let (width, height) = image.dimensions();
        ensure!(
            width > 0 && height > 0,
            "IDOL background removal needs pixels"
        );
        let pixels: Vec<f32> = image
            .as_raw()
            .iter()
            .map(|&v| f32::from(v) / 255.0)
            .collect();
        let pixels = mx::from_slice_f32(&pixels, &[1, height as i32, width as i32, 3]);
        let pixels = resize(&pixels, INPUT_SIZE as i32, INPUT_SIZE as i32)?;
        let normalized = mx::divide(
            &mx::subtract(&pixels, &mx::from_slice_f32(&IMAGENET_MEAN, &[3])),
            &mx::from_slice_f32(&IMAGENET_STD, &[3]),
        );
        let alpha = self.forward(&normalized)?;
        let alpha = resize(&cast(&alpha, F32), height as i32, width as i32)?;
        let alpha = mx::clip(
            &alpha,
            &mx::full_f32(&[], 0.0, F32),
            &mx::full_f32(&[], 1.0, F32),
        );
        let alpha = mx::astype(
            &mx::multiply(&alpha, &mx::full_f32(&[], 255.0, F32)),
            mx::dtype::UINT8,
        );
        mx::eval(&alpha);
        let alpha = mx::array_to_raw_bytes(&alpha);
        ensure!(
            alpha.len() == (width * height) as usize,
            "IDOL background alpha has the wrong size"
        );
        Ok(RgbaImage::from_fn(width, height, |x, y| {
            let p = image.get_pixel(x, y);
            image::Rgba([p[0], p[1], p[2], alpha[(y * width + x) as usize]])
        }))
    }
}
