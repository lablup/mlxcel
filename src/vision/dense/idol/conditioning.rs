// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! IDOL image conditioning (mlx-vlm `mlx_vlm/models/idol/conditioning.py`):
//! DINOv3-H+ tokens and FLUX.2 VAE posterior tokens for one prepared image.
//!
//! DINOv3 runs on the SAM 3D Body DINOv3 tower, loaded from the Hugging Face
//! `DINOv3ViTModel` layout through a key map. FLUX.2 runs on the shared
//! `Flux2Vae` encoder.
use super::denoiser::Condition;
use super::layers::{Array, F32, cast, layer_norm, scalar};
use crate::imagegen::latent::{pack_latents, patchify_latents};
use crate::imagegen::vae::{Flux2Vae, Flux2VaeConfig};
use crate::vision::dense::preprocess::{IMAGENET_MEAN, IMAGENET_STD};
use crate::vision::dense::sam3d_body::backbone::Backbone;
use crate::vision::dense::sam3d_body::config::Config as BodyConfig;
use anyhow::{Context, Result, ensure};
use image::RgbImage;
use mlxcel_core::{self as mx, MlxArray, weights::WeightMap};
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// The fields of a Hugging Face `DINOv3ViTModel` config this tower reads.
#[derive(Clone, Debug, Deserialize)]
pub struct Dinov3Config {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_patch")]
    pub patch_size: usize,
    #[serde(default = "default_registers")]
    pub num_register_tokens: usize,
    #[serde(default = "default_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_eps")]
    pub layer_norm_eps: f64,
    #[serde(default)]
    pub use_gated_mlp: bool,
    #[serde(default = "default_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub key_bias: bool,
    #[serde(default = "default_true")]
    pub query_bias: bool,
    #[serde(default = "default_true")]
    pub value_bias: bool,
    #[serde(default = "default_true")]
    pub proj_bias: bool,
    #[serde(default = "default_true")]
    pub mlp_bias: bool,
}

fn default_patch() -> usize {
    16
}
fn default_registers() -> usize {
    4
}
fn default_theta() -> f64 {
    100.0
}
fn default_eps() -> f64 {
    1e-5
}
fn default_act() -> String {
    "gelu".into()
}
fn default_true() -> bool {
    true
}

impl Dinov3Config {
    /// The SAM 3D Body tower implements the gated-SiLU, key-bias-free DINOv3
    /// with LayerNorm eps 1e-5; refuse any other variant rather than run it
    /// with the wrong blocks.
    pub fn body_config(&self, image_size: u32) -> Result<BodyConfig> {
        let heads = self.num_attention_heads;
        ensure!(
            heads > 0
                && self.hidden_size.is_multiple_of(heads)
                && (self.hidden_size / heads).is_multiple_of(4),
            "DINOv3 hidden_size {} does not split into {heads} heads with axial RoPE",
            self.hidden_size
        );
        ensure!(
            self.use_gated_mlp && self.hidden_act == "silu",
            "IDOL supports the gated SiLU DINOv3 (vith16plus); got use_gated_mlp={} hidden_act={}",
            self.use_gated_mlp,
            self.hidden_act
        );
        ensure!(
            !self.key_bias
                && self.query_bias
                && self.value_bias
                && self.proj_bias
                && self.mlp_bias
                && self.layer_norm_eps == 1e-5,
            "unsupported DINOv3 bias or LayerNorm settings"
        );
        ensure!(
            self.patch_size > 0
                && (image_size as usize).is_multiple_of(self.patch_size)
                && self.rope_theta.is_finite()
                && self.rope_theta > 0.0,
            "invalid DINOv3 patch size or rope_theta"
        );
        ensure!(
            self.intermediate_size > 0 && self.num_hidden_layers > 0,
            "invalid DINOv3 depth or MLP width"
        );
        let head_dim = self.hidden_size / heads;
        Ok(BodyConfig {
            embed_dim: self.hidden_size,
            depth: self.num_hidden_layers,
            num_heads: heads,
            head_dim,
            patch_size: self.patch_size,
            image_size: [image_size as usize; 2],
            ffn_ratio: self.intermediate_size as f64 / self.hidden_size as f64,
            num_storage_tokens: self.num_register_tokens,
            rope_periods: head_dim / 4,
            ..BodyConfig::default()
        })
    }
}

/// Rename Hugging Face DINOv3 tensors to the SAM 3D Body backbone schema,
/// casting floats to `dtype`. Transformers has written both `layer.*` and
/// `model.layer.*`; both are accepted. The RoPE periods the HF model computes
/// from `rope_theta` are materialized as `backbone.rope_embed.periods`.
pub fn dinov3_to_body_weights(
    raw: WeightMap,
    config: &Dinov3Config,
    dtype: i32,
) -> Result<WeightMap> {
    let mut out = WeightMap::new();
    for (key, value) in raw {
        let key = key.strip_prefix("model.").unwrap_or(&key).to_string();
        let mapped = if let Some(rest) = key.strip_prefix("layer.") {
            let (index, name) = rest
                .split_once('.')
                .with_context(|| format!("unexpected DINOv3 key {key}"))?;
            let name = match name {
                "layer_scale1.lambda1" => "ls1.gamma".to_string(),
                "layer_scale2.lambda1" => "ls2.gamma".to_string(),
                other => other
                    .replace("mlp.gate_proj", "mlp.w1")
                    .replace("mlp.up_proj", "mlp.w2")
                    .replace("mlp.down_proj", "mlp.w3"),
            };
            format!("backbone.blocks.{index}.{name}")
        } else {
            match key.as_str() {
                "embeddings.cls_token" => "backbone.cls_token".into(),
                "embeddings.register_tokens" => "backbone.storage_tokens".into(),
                "embeddings.patch_embeddings.weight" => {
                    "backbone.patch_embed.projection.weight".into()
                }
                "embeddings.patch_embeddings.bias" => "backbone.patch_embed.projection.bias".into(),
                "norm.weight" => "backbone.norm.weight".into(),
                "norm.bias" => "backbone.norm.bias".into(),
                // The mask token only applies to masked-image pretraining.
                "embeddings.mask_token" => continue,
                _ => anyhow::bail!("unexpected DINOv3 key {key}"),
            }
        };
        let mut value = if matches!(
            mx::array_dtype(&value),
            mx::dtype::FLOAT32 | mx::dtype::FLOAT16 | mx::dtype::BFLOAT16
        ) {
            cast(&value, dtype)
        } else {
            value
        };
        if mapped == "backbone.patch_embed.projection.weight" {
            value = mx::transpose_axes(&value, &[0, 2, 3, 1]);
        }
        out.insert(mapped, value);
    }
    let head_dim = config.hidden_size / config.num_attention_heads;
    let periods: Vec<f32> = (0..head_dim / 4)
        .map(|i| config.rope_theta.powf(4.0 * i as f64 / head_dim as f64) as f32)
        .collect();
    out.insert(
        "backbone.rope_embed.periods".into(),
        mx::from_slice_f32(&periods, &[periods.len() as i32]),
    );
    Ok(out)
}

/// A DINOv3 checkpoint directory, or the directory holding a FLUX.2 VAE
/// (either the VAE folder itself or a model with a `vae/` subfolder).
pub fn vae_dir(path: &Path) -> PathBuf {
    let nested = path.join("vae");
    if nested.is_dir() { nested } else { path.into() }
}

pub struct ImageEncoder {
    dinov3: Backbone,
    dinov3_dtype: i32,
    vae: Flux2Vae,
}

impl ImageEncoder {
    pub fn load(
        dinov3: &Path,
        flux2_vae: &Path,
        dinov3_dtype: i32,
        image_size: u32,
    ) -> Result<Self> {
        let config: Dinov3Config =
            serde_json::from_slice(&crate::models::sanitize_config_json_bytes(
                &std::fs::read(dinov3.join("config.json"))
                    .with_context(|| format!("read {}", dinov3.join("config.json").display()))?,
            ))
            .context("parse DINOv3 config.json")?;
        let body = config.body_config(image_size)?;
        let raw = mx::weights::load_weights_from_dir(dinov3)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("load DINOv3 weights from {}", dinov3.display()))?;
        ensure!(
            !raw.is_empty(),
            "No safetensors weights in {}",
            dinov3.display()
        );
        let weights = dinov3_to_body_weights(raw, &config, dinov3_dtype)?;
        let tower = Backbone::from_weights(&weights, &body)?;
        drop(weights);

        let vae_path = vae_dir(flux2_vae);
        let vae_config = Flux2VaeConfig::from_dir(&vae_path)?;
        ensure!(
            vae_config.latent_channels == 32,
            "Idol requires a FLUX.2 VAE with 32 latent channels and 2x2 packing"
        );
        let raw = mx::weights::load_weights_from_dir(&vae_path)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("load FLUX.2 VAE weights from {}", vae_path.display()))?;
        let vae = Flux2Vae::from_raw_weights(vae_config, raw, true, mx::dtype::BFLOAT16)?;
        Ok(Self {
            dinov3: tower,
            dinov3_dtype,
            vae,
        })
    }

    /// `ImageEncoder.__call__` on prepared RGB pixels. `noise` replaces the
    /// VAE posterior draw (channel-last, like the encoder moments); `None`
    /// draws it from MLX's global generator, as upstream does.
    pub fn encode(&self, image: &RgbImage, noise: Option<&MlxArray>) -> Result<Condition> {
        let pixels = unit_pixels(image);
        let normalized = mx::divide(
            &mx::subtract(&pixels, &mx::from_slice_f32(&IMAGENET_MEAN, &[3])),
            &mx::from_slice_f32(&IMAGENET_STD, &[3]),
        );
        let tokens = self
            .dinov3
            .forward_tokens(&cast(&normalized, self.dinov3_dtype))?;
        let feature1 = layer_norm(&cast(&tokens, F32), 1e-5);
        mx::eval(&feature1);
        let feature2 = self.vae_tokens(&pixels, noise)?;
        mx::eval(&feature2);
        let (s1, s2) = (mx::array_shape(&feature1), mx::array_shape(&feature2));
        ensure!(
            s1[..2] == s2[..2],
            "Encoder token counts differ: {s1:?}, {s2:?}"
        );
        Ok(Condition { feature1, feature2 })
    }

    /// FLUX.2 VAE tokens: sample the posterior, 2x2-patchify with channel order
    /// `(C, py, px)`, batch-norm normalize, flatten, and prepend five zero
    /// tokens so the sequence lines up with DINOv3's CLS and registers.
    fn vae_tokens(&self, pixels: &MlxArray, noise: Option<&MlxArray>) -> Result<Array> {
        let (mean, logvar) = self.vae.moments(&vae_input(pixels))?;
        let noise = match noise {
            Some(noise) => {
                ensure!(
                    mx::array_shape(noise) == mx::array_shape(&mean),
                    "IDOL VAE noise must match the posterior shape {:?}",
                    mx::array_shape(&mean)
                );
                cast(noise, mx::array_dtype(&mean))
            }
            // SAFETY: a null key selects MLX's global key sequence.
            None => unsafe {
                mx::random_normal(
                    &mx::array_shape(&mean),
                    mx::array_dtype(&mean),
                    std::ptr::null(),
                )
            },
        };
        let std = mx::exp(&mx::multiply(
            &scalar(0.5, mx::array_dtype(&logvar)),
            &logvar,
        ));
        let latent = mx::add(&mean, &mx::multiply(&std, &noise));
        let latent = patchify_latents(&mx::transpose_axes(&latent, &[0, 3, 1, 2]))?;
        let tokens = cast(&*pack_latents(&*self.vae.bn_normalize(&latent)?)?, F32);
        let s = mx::array_shape(&tokens);
        let zeros = mx::zeros(&[s[0], 5, s[2]], F32);
        Ok(mx::concatenate(&zeros, &tokens, 1))
    }
}

/// `pixels / 255` as `[1, H, W, 3]` f32.
fn unit_pixels(image: &RgbImage) -> Array {
    let (width, height) = image.dimensions();
    let pixels: Vec<f32> = image
        .as_raw()
        .iter()
        .map(|&v| f32::from(v) / 255.0)
        .collect();
    mx::from_slice_f32(&pixels, &[1, height as i32, width as i32, 3])
}

/// The VAE input, `pixels.astype(bfloat16) * 2 - 1`, channel-first.
fn vae_input(pixels: &MlxArray) -> Array {
    let bf16 = mx::dtype::BFLOAT16;
    let x = mx::subtract(
        &mx::multiply(&cast(pixels, bf16), &scalar(2.0, bf16)),
        &scalar(1.0, bf16),
    );
    mx::transpose_axes(&x, &[0, 3, 1, 2])
}

#[cfg(test)]
impl ImageEncoder {
    /// The VAE posterior mean and clipped log-variance (channel-last) of
    /// prepared pixels, for the parity tests.
    pub(super) fn posterior(&self, image: &RgbImage) -> Result<(Array, Array)> {
        self.vae.moments(&vae_input(&unit_pixels(image)))
    }
}

#[cfg(test)]
#[path = "conditioning_tests.rs"]
mod tests;
