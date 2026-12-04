// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! IDOL (Sperid Labs, `speridlabs/idol`): one object photo to standard 3D
//! Gaussian splats, ported from mlx-vlm's `mlx_vlm/models/idol` (MIT), itself
//! adapted from speridlabs/idol-sdk (Apache-2.0).
//!
//! Pipeline: BiRefNet background removal, DINOv3-H+ and FLUX.2 VAE image
//! tokens, a rectified-flow transformer over an 8192-token object latent and a
//! camera token, an octree point sampler and a Gaussian decoder.
mod birefnet;
mod birefnet_swin;
pub mod camera;
pub mod conditioning;
pub mod config;
mod deform_conv;
pub mod denoiser;
pub mod gaussian;
mod layers;
pub mod octree;
pub mod options;
pub mod preprocess;
pub mod sampler;
#[cfg(test)]
mod test_support;

use super::{DenseInput, DenseOutput, DensePredictor};
use anyhow::{Context, Result, bail};
use config::Config;
use denoiser::{Condition, Denoiser};
use gaussian::{GaussianDecoder, IdolGaussians};
use layers::{Array, F32};
use mlxcel_core::{self as mx, MlxArray, weights::WeightMap};
use octree::{OctreeDecoder, Uniforms};
use options::Options;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

/// The three generation networks of a `speridlabs/idol` checkpoint.
pub struct Idol {
    pub path: PathBuf,
    pub config: Config,
    pub denoiser: Denoiser,
    pub decoder: OctreeDecoder,
    pub decoder_gs: GaussianDecoder,
}

fn load_weights(path: &Path, name: &str) -> Result<WeightMap> {
    let file = path.join(format!("{name}.safetensors"));
    mx::weights::load_safetensors(&file)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("load IDOL weights {}", file.display()))
}

/// `true` when a `config.json` without `model_type` has IDOL's layout:
/// a `LatentSeqMMFlowModel` denoiser plus `decoder_gs` and `image_encoders`.
pub fn is_idol_config(config: &Value) -> bool {
    config.get("model_type").is_none()
        && config
            .pointer("/denoiser/name")
            .and_then(Value::as_str)
            .is_some_and(|name| name == "LatentSeqMMFlowModel")
        && config.get("decoder_gs").is_some_and(Value::is_object)
        && config.get("image_encoders").is_some_and(Value::is_object)
}

impl Idol {
    pub fn load(path: &Path) -> Result<Self> {
        let config: Config = super::registry::read_checkpoint_config(path)?;
        config.validate()?;
        let denoiser =
            Denoiser::from_weights(&load_weights(path, "denoiser")?, &config.denoiser.args)
                .context("load IDOL denoiser")?;
        let decoder =
            OctreeDecoder::from_weights(&load_weights(path, "decoder")?, &config.decoder.args)
                .context("load IDOL octree decoder")?;
        let decoder_gs = GaussianDecoder::from_weights(
            &load_weights(path, "decoder_gs")?,
            &config.decoder_gs.args,
        )
        .context("load IDOL Gaussian decoder")?;
        Ok(Self {
            path: path.into(),
            config,
            denoiser,
            decoder,
            decoder_gs,
        })
    }

    /// Standard-normal noise for the latent and camera tokens.
    pub fn noise(&self, batch: i32) -> (Array, Array) {
        let a = &self.config.denoiser.args;
        // SAFETY: a null key selects MLX's global key sequence, as upstream.
        unsafe {
            (
                mx::random_normal(
                    &[batch, a.q_token_length, a.in_channels],
                    F32,
                    std::ptr::null(),
                ),
                mx::random_normal(&[batch, 1, a.cam_channels], F32, std::ptr::null()),
            )
        }
    }

    /// Octree points, then the Gaussian decoder, for one latent `[1, L, C]`.
    pub fn decode(
        &self,
        latent: &MlxArray,
        num_gaussians: i32,
        uniforms: &mut Uniforms,
    ) -> Result<(Array, IdolGaussians)> {
        let anchors = self.decoder_gs.anchors();
        options::validate_num_gaussians(i64::from(num_gaussians), i64::from(anchors))?;
        let points = self.decoder.sample(
            latent,
            num_gaussians / anchors,
            self.config.max_voxel_level,
            uniforms,
        )?;
        mx::eval(&points);
        let features = self.decoder_gs.forward(&points, latent)?;
        let gaussians = self.decoder_gs.activate(&points, &features)?;
        Ok((points, gaussians))
    }
}

/// Resolve an encoder: an explicit local directory, or the checkpoint's repo
/// id looked up in the local model locations (`./models`, the Hugging Face
/// cache and the mlxcel store) without downloading.
fn resolve_encoder(explicit: Option<&PathBuf>, repo: &str, option: &str) -> Result<PathBuf> {
    if let Some(path) = explicit {
        anyhow::ensure!(
            path.is_dir(),
            "{option}: directory does not exist: {}",
            path.display()
        );
        return Ok(path.clone());
    }
    // The resolver's own miss message tells the user to re-run with an
    // `--offline` flag that `predict` does not have, so it is replaced.
    crate::downloader::resolve_model_source_quietly_with_options(
        Path::new(repo),
        crate::downloader::ModelSourceOptions {
            offline: true,
            ..Default::default()
        },
    )
    .map_err(|_| {
        anyhow::anyhow!(
            "IDOL needs the {option} encoder {repo}, a gated Hugging Face repository that was \
             not found in ./models, the Hugging Face cache or the mlxcel model store: accept its \
             license on huggingface.co, download it, and pass the local directory with \
             --opts '{{\"{option}\": \"<dir>\"}}'"
        )
    })
}

struct Predictor {
    idol: Idol,
}

pub fn load(path: &Path) -> Result<Box<dyn DensePredictor>> {
    Ok(Box::new(Predictor {
        idol: Idol::load(path)?,
    }))
}

impl DensePredictor for Predictor {
    fn family(&self) -> &'static str {
        "idol"
    }

    fn tasks(&self) -> &[&'static str] {
        &["gaussian"]
    }

    fn predict(&self, input: &DenseInput, opts: &Map<String, Value>) -> Result<DenseOutput> {
        let DenseInput::Image(image) = input else {
            bail!("IDOL supports still images only")
        };
        let idol = &self.idol;
        let o = Options::parse(opts, idol.decoder_gs.anchors())?;
        let size = idol.config.image_size;

        let rgba = image.to_rgba8();
        let remover_allowed = !preprocess::has_real_alpha(&rgba) && o.background_removal;
        let mut resized = preprocess::resize_short_side(&rgba, size)?;
        let background_removed = !preprocess::has_real_alpha(&resized);
        if background_removed {
            anyhow::ensure!(
                remover_allowed,
                "An RGB input needs background removal; pass an RGBA image or enable BiRefNet."
            );
            let remover = birefnet::BiRefNet::from_weights(&load_weights(&idol.path, "birefnet")?)
                .context("load BiRefNet")?;
            let rgb = image::DynamicImage::ImageRgba8(resized).to_rgb8();
            resized = remover.remove_background(&rgb)?;
        }
        let prepared = preprocess::finish(resized, size, o.crop_margin)?;

        let encoders = &idol.config.image_encoders;
        let dinov3 = resolve_encoder(o.dinov3.as_ref(), &encoders.dinov3, "dinov3")?;
        let flux2_vae = resolve_encoder(o.flux2_vae.as_ref(), &encoders.flux2_vae, "flux2_vae")?;
        let condition: Condition = {
            let encoder =
                conditioning::ImageEncoder::load(&dinov3, &flux2_vae, o.dinov3_dtype, size)
                    .context("load IDOL image encoders")?;
            // Seed after loading, then continue the stream from the VAE
            // posterior draw into the sampler's noise, as upstream does.
            mx::random_seed(o.seed);
            encoder.encode(&prepared, None)?
        };
        let (latent, camera) = idol.noise(1);
        let (latent, camera) =
            sampler::sample_flow(&idol.denoiser, latent, camera, &condition, &o.sampling)?;
        drop(condition);
        let (_, gaussians) = idol.decode(&latent, o.num_gaussians, &mut Uniforms::Global)?;
        let camera_values = mx::utils::array_to_vec_f32(&camera);
        let camera_token: [f32; 5] = camera_values
            .get(..5)
            .and_then(|v| v.try_into().ok())
            .context("IDOL camera token must have five values")?;
        let decoded = camera::decode_camera(camera_token);

        let mut output = DenseOutput::default();
        output.tensors.insert("latent".into(), latent);
        output.tensors.insert("camera".into(), camera);
        output
            .gaussians
            .push(("gaussian".into(), gaussians.to_ply_gaussians()?));
        output.images.push(("input".into(), prepared));
        output
            .documents
            .push(("camera".into(), serde_json::to_value(decoded)?));
        for (key, value) in [
            ("seed", json!(o.seed)),
            ("steps", json!(o.sampling.steps)),
            ("guidance", json!(o.sampling.cfg_strength)),
            ("rescale_t", json!(o.sampling.rescale_t)),
            ("num_gaussians", json!(o.num_gaussians)),
            ("mode", json!(o.mode)),
            ("crop_margin", json!(o.crop_margin)),
            ("background_removed", json!(background_removed)),
        ] {
            output.meta.insert(key.into(), value);
        }
        Ok(output)
    }
}

#[cfg(test)]
#[path = "real_tests.rs"]
mod real_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_paths_must_exist_and_missing_repositories_name_the_option() {
        let dir = tempfile::tempdir().unwrap();
        let found = resolve_encoder(Some(&dir.path().to_path_buf()), "unused/repo", "dinov3");
        assert_eq!(found.unwrap(), dir.path());
        let missing = dir.path().join("absent");
        let error = resolve_encoder(Some(&missing), "unused/repo", "dinov3").unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("dinov3: directory does not exist"),
            "{error}"
        );
        // A repository id that is in no local location is an error, never a download.
        let error = resolve_encoder(None, "lablup/idol-encoder-that-does-not-exist", "flux2_vae")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("lablup/idol-encoder-that-does-not-exist"),
            "{error}"
        );
        assert!(
            error.contains(r#"--opts '{"flux2_vae": "<dir>"}'"#),
            "{error}"
        );
        assert!(!error.contains("--offline"), "{error}");
    }

    #[test]
    fn idol_layout_detection_needs_every_marker() {
        let config: Value = serde_json::json!({
            "denoiser": {"name": "LatentSeqMMFlowModel"},
            "decoder_gs": {},
            "image_encoders": {}
        });
        assert!(is_idol_config(&config));
        for key in ["decoder_gs", "image_encoders"] {
            let mut partial = config.clone();
            partial.as_object_mut().unwrap().remove(key);
            assert!(!is_idol_config(&partial), "{key}");
        }
        let mut typed = config.clone();
        typed["model_type"] = "idol".into();
        assert!(!is_idol_config(&typed));
        let mut other = config;
        other["denoiser"]["name"] = "LatentFlowModel".into();
        assert!(!is_idol_config(&other));
    }
}
