// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from mlx-vlm `mlx_vlm/models/idol/dit.py`, itself adapted from
// https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_wan.py
// Copyright 2025 The Wan Team and The HuggingFace Team. Licensed under the
// Apache License, Version 2.0.
//! `LatentSeqMMFlowModel`: a rectified-flow transformer over the object latent
//! and one camera token, conditioned on the image tokens. Joint attention over
//! `[latent, image, camera]` with learned (RePo) rotary positions.
use super::config::DenoiserArgs;
use super::layers::{
    Array, F16, F32, Linear, Mlp, RePo, SinusoidalEmbedder, UnifiedBlock, add_scalar, cast,
    layer_norm, pcd_embed, pcd_frequencies, shaped,
};
use anyhow::{Result, ensure};
use mlxcel_core::{self as mx, MlxArray, weights::WeightMap};

/// Image features from the two encoders, `[B, L, 1280]` and `[B, L, 128]`.
pub struct Condition {
    pub feature1: Array,
    pub feature2: Array,
}

impl Condition {
    pub(super) fn zeros_like(&self) -> Self {
        Self {
            feature1: mx::zeros_like(&self.feature1),
            feature2: mx::zeros_like(&self.feature2),
        }
    }

    pub(super) fn concat(&self, other: &Self) -> Self {
        Self {
            feature1: mx::concatenate(&self.feature1, &other.feature1, 0),
            feature2: mx::concatenate(&self.feature2, &other.feature2, 0),
        }
    }
}

pub struct Denoiser {
    pub(super) args: DenoiserArgs,
    t_embedder: SinusoidalEmbedder,
    ada_ln: Linear,
    input_layer: Linear,
    cond_embedder: Linear,
    cond_embedder2: Linear,
    pos_pe: Array,
    pos_freqs: Array,
    noise_repo: Vec<RePo>,
    context_repo: Vec<RePo>,
    repo: Vec<RePo>,
    noise_refiner: Vec<UnifiedBlock>,
    context_refiner: Vec<UnifiedBlock>,
    cam_refiner: Mlp,
    blocks: Vec<UnifiedBlock>,
    shift_table: Array,
    out_layer: Linear,
    cam_out_layer: Linear,
}

impl Denoiser {
    pub fn from_weights(w: &WeightMap, args: &DenoiserArgs) -> Result<Self> {
        args.validate()?;
        let c = args.model_channels;
        let heads = args.num_heads;
        let head_dim = c / heads;
        let ratio = args.mlp_ratio;
        let repo = |name: &str, count: usize| {
            (0..count)
                .map(|i| RePo::load(w, &format!("{name}.{i}"), c, heads, head_dim))
                .collect::<Result<Vec<_>>>()
        };
        let blocks = |name: &str, count: usize, modulation: bool| {
            (0..count)
                .map(|i| UnifiedBlock::load(w, &format!("{name}.{i}"), c, heads, ratio, modulation))
                .collect::<Result<Vec<_>>>()
        };
        let refiners = args.num_refiner_blocks;
        Ok(Self {
            t_embedder: SinusoidalEmbedder::load(w, "t_embedder", c, 10000.0, false)?,
            ada_ln: Linear::load(w, "adaLN_modulation.1", F32, c, 6 * c, true)?,
            input_layer: Linear::load(w, "input_layer", F32, args.in_channels, c, true)?,
            cond_embedder: Linear::load(w, "cond_embedder", F32, args.cond_channels, c, true)?,
            cond_embedder2: Linear::load(w, "cond_embedder2", F32, args.cond2_channels, c, true)?,
            pos_pe: shaped(w, "pos_pe", F32, &[1, args.q_token_length, 3])?,
            pos_freqs: pcd_frequencies(c, 3, 16),
            noise_repo: repo("noise_repo_layers", refiners)?,
            context_repo: repo("context_repo_layers", refiners)?,
            repo: repo("repo_layers", args.num_blocks)?,
            noise_refiner: blocks("noise_refiner", refiners, true)?,
            context_refiner: blocks("context_refiner", refiners, false)?,
            cam_refiner: Mlp::load(w, "cam_refiner", args.cam_channels, c, c, refiners)?,
            blocks: blocks("blocks", args.num_blocks, true)?,
            shift_table: shaped(w, "shift_table", F32, &[1, 2, c])?,
            out_layer: Linear::load(w, "out_layer", F32, c, args.in_channels, true)?,
            cam_out_layer: Linear::load(w, "cam_out_layer", F32, c, args.cam_channels, true)?,
            args: args.clone(),
        })
    }

    /// Velocity for `latent [B, q_token_length, in_channels]` and
    /// `camera [B, 1, cam_channels]` at time `t [B]` in `[0, 1000]`.
    pub fn forward(
        &self,
        latent: &MlxArray,
        camera: &MlxArray,
        t: &MlxArray,
        cond: &Condition,
    ) -> Result<(Array, Array)> {
        let a = &self.args;
        let ls = mx::array_shape(latent);
        let cs = mx::array_shape(camera);
        ensure!(
            ls.len() == 3 && ls[1] == a.q_token_length && ls[2] == a.in_channels,
            "IDOL latent must be [B, {}, {}], got {ls:?}",
            a.q_token_length,
            a.in_channels
        );
        ensure!(
            cs == [ls[0], 1, a.cam_channels],
            "IDOL camera must be [B, 1, {}], got {cs:?}",
            a.cam_channels
        );
        let f1 = mx::array_shape(&cond.feature1);
        let f2 = mx::array_shape(&cond.feature2);
        ensure!(
            f1.len() == 3
                && f1[0] == ls[0]
                && f1[2] == a.cond_channels
                && f2 == [f1[0], f1[1], a.cond2_channels],
            "IDOL condition features must be [B, L, {}] and [B, L, {}], got {f1:?} and {f2:?}",
            a.cond_channels,
            a.cond2_channels
        );
        let mut h_x = cast(&self.input_layer.forward(latent), F16);
        let h_cond = mx::add(
            &self.cond_embedder.forward(&cond.feature1),
            &self.cond_embedder2.forward(&cond.feature2),
        );
        let mut h_cond = cast(&h_cond, F16);
        let t_emb = self.t_embedder.forward(t);
        let t_mod = cast(&self.ada_ln.forward(&mx::silu(&t_emb)), F16);

        let pos = pcd_embed(&self.pos_pe, &self.pos_freqs, a.model_channels)?;
        h_x = mx::add(&h_x, &cast(&pos, F16));
        for (repo, block) in self.noise_repo.iter().zip(&self.noise_refiner) {
            h_x = block.forward(&h_x, Some(&t_mod), &repo.forward(&h_x))?;
        }
        for (repo, block) in self.context_repo.iter().zip(&self.context_refiner) {
            h_cond = block.forward(&h_cond, None, &repo.forward(&h_cond))?;
        }
        let h_cam = cast(&*self.cam_refiner.forward(camera)?, F16);

        let mut h = mx::concatenate_many(&[&*h_x, &*h_cond, &*h_cam], 1);
        for (repo, block) in self.repo.iter().zip(&self.blocks) {
            h = block.forward(&h, Some(&t_mod), &repo.forward(&h))?;
            mx::eval(&h);
        }
        let total = mx::array_shape(&h)[1];
        let c = a.model_channels;
        let b = ls[0];
        let h_x = mx::slice(&h, &[0, 0, 0], &[b, ls[1], c]);
        let h_x = layer_norm(&cast(&h_x, mx::array_dtype(latent)), 1e-5);
        let h_cam = mx::slice(&h, &[0, total - 1, 0], &[b, total, c]);
        let h_cam = layer_norm(&cast(&h_cam, mx::array_dtype(camera)), 1e-5);
        let table = mx::add(&self.shift_table, &mx::expand_dims(&t_emb, 1));
        let shift = mx::slice(&table, &[0, 0, 0], &[b, 1, c]);
        let scale = add_scalar(&mx::slice(&table, &[0, 1, 0], &[b, 2, c]), 1.0);
        let h_x = mx::add(&mx::multiply(&h_x, &scale), &shift);
        let h_cam = mx::add(&mx::multiply(&h_cam, &scale), &shift);
        Ok((
            self.out_layer.forward(&h_x),
            self.cam_out_layer.forward(&h_cam),
        ))
    }
}
