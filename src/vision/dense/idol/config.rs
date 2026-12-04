// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! `speridlabs/idol` `config.json`: one block per network plus the encoders.
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub denoiser: Component<DenoiserArgs>,
    pub decoder: Component<OctreeArgs>,
    pub decoder_gs: Component<GaussianArgs>,
    pub image_size: u32,
    pub max_voxel_level: u32,
    pub image_encoders: ImageEncoders,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Component<T> {
    pub name: String,
    pub args: T,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ImageEncoders {
    pub dinov3: String,
    pub flux2_vae: String,
}

fn default_refiners() -> usize {
    2
}
fn default_heads() -> i32 {
    16
}
fn default_mlp_ratio() -> f64 {
    4.0
}

#[derive(Clone, Debug, Deserialize)]
pub struct DenoiserArgs {
    pub q_token_length: i32,
    pub in_channels: i32,
    pub cam_channels: i32,
    pub model_channels: i32,
    pub cond_channels: i32,
    pub cond2_channels: i32,
    pub num_blocks: usize,
    #[serde(default = "default_refiners")]
    pub num_refiner_blocks: usize,
    #[serde(default = "default_heads")]
    pub num_heads: i32,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct OctreeArgs {
    pub model_channels: i32,
    pub cond_channels: i32,
    pub num_blocks: usize,
    pub num_heads: i32,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct GaussianArgs {
    pub in_channels: i32,
    pub model_channels: i32,
    pub cond_channels: i32,
    pub num_blocks: usize,
    pub num_heads: i32,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f64,
    pub representation_config: RepresentationConfig,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RepresentationConfig {
    pub num_gaussians: i32,
    pub lr: BTreeMap<String, f64>,
    pub perturbe_size: f64,
    #[serde(rename = "3d_filter_kernel_size")]
    pub filter_kernel_size: f64,
    pub scaling_bias: f64,
    pub opacity_bias: f64,
}

fn transformer(channels: i32, heads: i32, ratio: f64, name: &str) -> Result<()> {
    ensure!(
        channels > 0 && heads > 0 && channels % heads == 0,
        "IDOL {name}: {channels} channels do not split over {heads} heads"
    );
    ensure!(
        ratio.is_finite() && ratio > 0.0 && f64::from(channels) * ratio < f64::from(i32::MAX),
        "IDOL {name}: invalid mlp_ratio {ratio}"
    );
    Ok(())
}

impl DenoiserArgs {
    pub fn validate(&self) -> Result<()> {
        transformer(
            self.model_channels,
            self.num_heads,
            self.mlp_ratio,
            "denoiser",
        )?;
        ensure!(
            [
                self.q_token_length,
                self.in_channels,
                self.cam_channels,
                self.cond_channels,
                self.cond2_channels
            ]
            .iter()
            .all(|&v| v > 0),
            "IDOL denoiser dimensions must be positive"
        );
        ensure!(
            self.num_refiner_blocks > 0,
            "IDOL denoiser needs at least one refiner block"
        );
        ensure!(
            self.model_channels / self.num_heads >= 6,
            "IDOL denoiser head_dim must cover three rotary axes"
        );
        Ok(())
    }
}

impl RepresentationConfig {
    pub fn lr(&self, name: &str) -> f64 {
        self.lr.get(name).copied().unwrap_or(1.0)
    }
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.denoiser.name == "LatentSeqMMFlowModel"
                && self.decoder.name == "OctreeProbabilityFixedlenDecoder"
                && self.decoder_gs.name == "GaussianFixedlenDecoder",
            "unsupported IDOL network names: {}, {}, {}",
            self.denoiser.name,
            self.decoder.name,
            self.decoder_gs.name
        );
        self.denoiser.args.validate()?;
        let o = &self.decoder.args;
        transformer(o.model_channels, o.num_heads, o.mlp_ratio, "octree decoder")?;
        let g = &self.decoder_gs.args;
        transformer(
            g.model_channels,
            g.num_heads,
            g.mlp_ratio,
            "Gaussian decoder",
        )?;
        ensure!(
            o.cond_channels == self.denoiser.args.in_channels
                && g.cond_channels == self.denoiser.args.in_channels,
            "IDOL decoders must read the denoiser's {}-channel latent",
            self.denoiser.args.in_channels
        );
        ensure!(g.in_channels == 3, "IDOL Gaussian decoder reads 3D points");
        let r = &g.representation_config;
        ensure!(
            r.num_gaussians > 0,
            "IDOL num_gaussians per anchor must be positive"
        );
        ensure!(
            r.scaling_bias > 0.0
                && r.scaling_bias.is_finite()
                && r.opacity_bias > 0.0
                && r.opacity_bias < 1.0
                && r.perturbe_size.is_finite()
                && r.filter_kernel_size.is_finite()
                && r.lr.values().all(|v| v.is_finite()),
            "invalid IDOL representation_config"
        );
        ensure!(
            (1..=16).contains(&self.max_voxel_level),
            "IDOL max_voxel_level must be in [1, 16]"
        );
        ensure!(
            self.image_size >= 16 && self.image_size.is_multiple_of(16) && self.image_size <= 4096,
            "IDOL image_size must be a multiple of 16 in [16, 4096]"
        );
        Ok(())
    }
}
