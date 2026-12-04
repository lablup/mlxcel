// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! Gaussian decoder, activations and the 3DGS PLY transform (mlx-vlm
//! `mlx_vlm/models/idol/decoder.py::GaussianFixedlenDecoder` and
//! `gaussian.py`), adapted from speridlabs/idol-sdk (Apache-2.0).
use super::config::{GaussianArgs, RepresentationConfig};
use super::layers::{
    Array, CrossBlock, F16, F32, Linear, add_scalar, cast, layer_norm, mul_scalar, pcd_embed,
    pcd_frequencies_v2, scalar, shaped,
};
use crate::vision::dense::geometry_io::Gaussians;
use anyhow::{Result, ensure};
use mlxcel_core::{self as mx, MlxArray, weights::WeightMap};

/// Per-anchor attribute layout of the decoder output, in upstream order.
const LAYOUT: [(&str, i32); 6] = [
    ("_xyz", 3),
    ("_features_dc", 3),
    ("_scaling", 3),
    ("_rotation", 4),
    ("_opacity", 1),
    ("_offset_scale", 1),
];

pub struct GaussianDecoder {
    in_proj: Linear,
    pos_freqs: Array,
    input_layer: Linear,
    blocks: Vec<CrossBlock>,
    out_proj: Linear,
    perturbation: Array,
    base_offset_scale: Array,
    config: RepresentationConfig,
    channels: i32,
}

/// Activated Gaussians in IDOL's z-up object frame, as host rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IdolGaussians {
    pub xyz: Vec<[f32; 3]>,
    pub features_dc: Vec<[f32; 3]>,
    pub scaling: Vec<[f32; 3]>,
    pub rotation: Vec<[f32; 4]>,
    pub opacity: Vec<f32>,
}

impl GaussianDecoder {
    pub fn from_weights(w: &WeightMap, a: &GaussianArgs) -> Result<Self> {
        let c = a.model_channels;
        let per_anchor = a.representation_config.num_gaussians;
        let width: i32 = LAYOUT.iter().map(|(_, n)| n * per_anchor).sum();
        Ok(Self {
            in_proj: Linear::load(w, "in_proj", F32, a.in_channels, c, true)?,
            pos_freqs: pcd_frequencies_v2(c, 3, 10),
            input_layer: Linear::load(w, "input_layer", F32, c, c, true)?,
            blocks: (0..a.num_blocks)
                .map(|i| {
                    CrossBlock::load(
                        w,
                        &format!("blocks.{i}"),
                        c,
                        a.cond_channels,
                        a.num_heads,
                        a.mlp_ratio,
                    )
                })
                .collect::<Result<_>>()?,
            out_proj: Linear::load(w, "out_proj", F32, c, width, true)?,
            perturbation: shaped(w, "points_offset_perturbation", F32, &[per_anchor, 3])?,
            base_offset_scale: shaped(w, "base_offset_scale", F32, &[])?,
            config: a.representation_config.clone(),
            channels: c,
        })
    }

    pub fn anchors(&self) -> i32 {
        self.config.num_gaussians
    }

    /// Attribute features `[B, P, width]` for anchor points `[B, P, 3]`.
    pub fn forward(&self, points: &MlxArray, cond: &MlxArray) -> Result<Array> {
        let h = mx::add(
            &self.in_proj.forward(points),
            &*pcd_embed(points, &self.pos_freqs, self.channels)?,
        );
        let h = self.input_layer.forward(&h);
        let (mut out, context) = (cast(&h, F16), cast(cond, F16));
        for block in &self.blocks {
            out = block.forward(&out, &context)?;
        }
        Ok(self
            .out_proj
            .forward(&layer_norm(&cast(&out, mx::array_dtype(cond)), 1e-5)))
    }

    /// `features[:, :, range].reshape(B, P, anchors, width)` for one attribute.
    fn attribute(&self, features: &MlxArray, name: &str) -> Array {
        let anchors = self.anchors();
        let mut start = 0;
        for (key, width) in LAYOUT {
            if key == name {
                let s = mx::array_shape(features);
                let slice = mx::slice(
                    features,
                    &[0, 0, start],
                    &[s[0], s[1], start + anchors * width],
                );
                return mx::reshape(&slice, &[s[0], s[1], anchors, width]);
            }
            start += anchors * width;
        }
        unreachable!("unknown IDOL Gaussian attribute {name}")
    }

    /// `to_representation` plus the `Gaussian` activations, for batch row 0.
    pub fn activate(&self, points: &MlxArray, features: &MlxArray) -> Result<IdolGaussians> {
        let s = mx::array_shape(features);
        ensure!(
            s.len() == 3 && s[0] == 1,
            "decode expects a single object (batch size 1)"
        );
        let c = &self.config;
        let offset_scale = mx::softplus(&mx::add(
            &self.attribute(features, "_offset_scale"),
            &self.base_offset_scale,
        ));
        let offset = mx::add(
            &mul_scalar(&self.attribute(features, "_xyz"), c.lr("_xyz")),
            &self.perturbation,
        );
        let xyz = mx::add(
            &mx::multiply(
                &mul_scalar(&mx::tanh(&offset), 0.5 * c.perturbe_size),
                &offset_scale,
            ),
            &mx::expand_dims(points, 2),
        );
        let raw = |name: &str, width: i32| {
            mx::reshape(
                &mul_scalar(&self.attribute(features, name), c.lr(name)),
                &[-1, width],
            )
        };
        let xyz = add_scalar(&mx::reshape(&xyz, &[-1, 3]), -0.5);
        let features_dc = raw("_features_dc", 3);
        // `scaling_bias + log(-expm1(-scaling_bias))`, the softplus inverse offset.
        let scaling_offset = c.scaling_bias + (-(-c.scaling_bias).exp_m1()).ln();
        let scaling = mx::softplus(&add_scalar(&raw("_scaling", 3), scaling_offset));
        let scaling = mx::sqrt(&add_scalar(
            &mx::multiply(&scaling, &scaling),
            c.filter_kernel_size * c.filter_kernel_size,
        ));
        let rotation = mx::add(
            &raw("_rotation", 4),
            &mx::from_slice_f32(&[1.0, 0.0, 0.0, 0.0], &[4]),
        );
        let norm = mx::linalg_norm(&rotation, -1, true);
        let rotation = mx::divide(&rotation, &mx::maximum(&norm, &scalar(1e-12, F32)));
        let opacity_offset = (c.opacity_bias / (1.0 - c.opacity_bias)).ln();
        let opacity = mx::sigmoid(&add_scalar(&raw("_opacity", 1), opacity_offset));
        Ok(IdolGaussians {
            xyz: rows(&xyz),
            features_dc: rows(&features_dc),
            scaling: rows(&scaling),
            rotation: rows(&rotation),
            opacity: mx::utils::array_to_vec_f32(&opacity),
        })
    }
}

fn rows<const N: usize>(x: &MlxArray) -> Vec<[f32; N]> {
    mx::utils::array_to_vec_f32(x)
        .chunks_exact(N)
        .map(|row| std::array::from_fn(|i| row[i]))
        .collect()
}

impl IdolGaussians {
    pub fn len(&self) -> usize {
        self.xyz.len()
    }

    pub fn is_empty(&self) -> bool {
        self.xyz.is_empty()
    }

    /// `Gaussian.save_ply`'s transform: rotate the z-up object to y-up
    /// `(x, -z, y)`, rotate quaternions to match, clip opacity to
    /// `[1e-6, 1 - 1e-6]` and floor scales at `1e-6`. The shared PLY writer's
    /// own clamps are then no-ops, so its logit and log match upstream's.
    pub fn to_ply_gaussians(&self) -> Result<Gaussians> {
        // Checked before the clamps: `f32::max` would turn a NaN scale into
        // 1e-6 where NumPy's `maximum` keeps the NaN and upstream refuses it.
        let finite = self
            .xyz
            .iter()
            .flatten()
            .chain(self.features_dc.iter().flatten())
            .chain(self.scaling.iter().flatten())
            .chain(self.rotation.iter().flatten())
            .chain(self.opacity.iter())
            .all(|v| v.is_finite());
        ensure!(finite, "Cannot export non-finite Gaussian attributes");
        let half = 0.5f64.sqrt();
        let out = Gaussians {
            positions: self.xyz.iter().map(|&[x, y, z]| [x, -z, y]).collect(),
            sh_dc: self.features_dc.clone(),
            scales: self
                .scaling
                .iter()
                .map(|s| s.map(|v| v.max(1e-6)))
                .collect(),
            // NumPy multiplies the f32 differences by an f64 `sqrt(0.5)` and
            // rounds the product to f32 on export.
            rotations: self
                .rotation
                .iter()
                .map(|&[w, x, y, z]| {
                    [w - x, w + x, y - z, y + z].map(|v| (f64::from(v) * half) as f32)
                })
                .collect(),
            opacities: self
                .opacity
                .iter()
                .map(|&p| p.clamp(1e-6, (1.0f64 - 1e-6) as f32))
                .collect(),
        };
        Ok(out)
    }
}

#[cfg(test)]
#[path = "gaussian_tests.rs"]
mod tests;
