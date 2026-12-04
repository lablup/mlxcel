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

//! The FLUX.3 pipeline: components, prompt cache, sampling and decode.
//!
//! A port of `timesteps`, `image_ids` and `Flux3Image._run` /
//! `_encode_prompt` in
//! <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/flux3/pipeline.py>.
//! As upstream: the text encoder loads for an unseen prompt and is evicted
//! after encoding, at most four encoded prompts are kept, and the transformer
//! and VAE load on the first request and stay resident.
//!
//! Sampling: `t = linspace(1, 0, steps + 1)` mapped through
//! `alpha * t / (1 + (alpha - 1) * t)`, Euler steps in f32 on a bf16
//! transformer, initial noise `normal((n, L, 128), key(seed))` rounded through
//! bf16. A flow map gets each step's target time; the base model runs an
//! unconditional pass when guidance is not 1.

use std::cell::RefCell;

use anyhow::{Context, Result, bail};
use image::RgbImage;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::conditioner::{Flux3TextEncoder, Flux3Tokenizer, PromptFeatures};
use super::config::{Flux3Config, Flux3Layout};
use super::edit::{CropBox, encode_references};
use super::transformer::{Flux3Inputs, Flux3Transformer, ModeInput};
use super::weights::{load_transformer, load_vae};
use crate::imagegen::Flux2Vae;
use crate::imagegen::latent::unpack_latents;

/// Encoded prompts kept per pipeline, as upstream bounds its cache.
const PROMPT_CACHE_ENTRIES: usize = 4;
/// Pixels per latent token side (8x VAE, 2x2 patches).
pub const TOKEN_PIXELS: u32 = 16;
/// The transformer's dtype on every backend.
pub const TRANSFORMER_DTYPE: i32 = dtype::BFLOAT16;

/// Upstream `timesteps(steps, alpha)`, computed with the same f32 MLX ops.
pub fn timesteps(steps: u32, alpha: f64) -> Result<Vec<f32>> {
    if steps < 1 || !alpha.is_finite() || alpha <= 0.0 {
        bail!("steps and alpha must be positive");
    }
    let n = i32::try_from(steps)? + 1;
    let t = mlxcel_core::linspace(1.0, 0.0, n, dtype::FLOAT32);
    let scalar = |v: f64| mlxcel_core::full_f32(&[1], v as f32, dtype::FLOAT32);
    let numerator = mlxcel_core::multiply(&scalar(alpha), &t);
    let denominator = mlxcel_core::add(
        &scalar(1.0),
        &mlxcel_core::multiply(&scalar(alpha - 1.0), &t),
    );
    let out = mlxcel_core::divide(&numerator, &denominator);
    mlxcel_core::eval(&out);
    Ok(f32_values(&out))
}

/// The f32 values of an f32 array.
pub(crate) fn f32_values(a: &MlxArray) -> Vec<f32> {
    let a = mlxcel_core::astype(a, dtype::FLOAT32);
    mlxcel_core::eval(&a);
    mlxcel_core::array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Upstream `image_ids`: FLUX.2's `(t, h, w, layer)` grid over the
/// `(H/16, W/16)` tokens at `t = 0`, times `[1, scale, scale, 1]`, plus
/// `[0, 0, 0, -1 - r]` for reference `r`. `[L, 4]` f32.
#[must_use]
pub fn image_ids(
    height: u32,
    width: u32,
    reference: Option<usize>,
    scale: f32,
) -> UniquePtr<MlxArray> {
    let (h, w) = (height / TOKEN_PIXELS, width / TOKEN_PIXELS);
    let layer = reference.map_or(0.0, |r| -1.0 - r as f32);
    let mut coords = Vec::with_capacity((h * w * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            coords.extend_from_slice(&[0.0, y as f32 * scale, x as f32 * scale, layer]);
        }
    }
    mlxcel_core::from_slice_f32(&coords, &[(h * w) as i32, 4])
}

/// `normal((n, L, channels), key(seed))` rounded through bf16, in f32.
pub fn initial_noise(
    seed: u64,
    batch: i32,
    height: u32,
    width: u32,
    channels: i32,
) -> UniquePtr<MlxArray> {
    let tokens = ((height / TOKEN_PIXELS) * (width / TOKEN_PIXELS)) as i32;
    let key = mlxcel_core::random_key(seed);
    // SAFETY: `key` is a live array for the duration of the call.
    let noise =
        unsafe { mlxcel_core::random_normal(&[batch, tokens, channels], dtype::FLOAT32, &*key) };
    mlxcel_core::astype(
        &mlxcel_core::astype(&noise, dtype::BFLOAT16),
        dtype::FLOAT32,
    )
}

/// The transformer inputs of one step.
fn step_inputs<'a>(
    latents: &'a MlxArray,
    image_ids: &'a MlxArray,
    cond: Option<(&'a MlxArray, &'a MlxArray)>,
    text: &'a MlxArray,
    text_ids: &'a MlxArray,
) -> Flux3Inputs<'a> {
    Flux3Inputs {
        image: ModeInput {
            tokens: latents,
            ids: image_ids,
        },
        image_cond: cond.map(|(tokens, ids)| ModeInput { tokens, ids }),
        text: ModeInput {
            tokens: text,
            ids: text_ids,
        },
    }
}

/// One sampling run.
pub struct RunSpec<'a> {
    /// The prompt the text encoder reads (boxes already appended).
    pub prompt: &'a str,
    /// The unconditional prompt for the base model's CFG pass.
    pub negative: &'a str,
    pub references: &'a [RgbImage],
    /// `references` already encoded by [`Flux3Pipeline::encode_references`];
    /// an edit that samples several images encodes them once and passes
    /// them here, and `references` is then not read.
    pub encoded_references: Option<&'a EncodedReferences>,
    pub seed: u64,
    pub steps: u32,
    pub width: u32,
    pub height: u32,
    pub guidance: f32,
    pub batch: i32,
    pub max_sequence_length: Option<usize>,
    pub crop: Option<CropBox>,
}

/// VAE tokens `[1, sum L_r, 128]` bf16 and ids `[sum L_r, 4]` of the
/// references of one edit.
pub type EncodedReferences = (UniquePtr<MlxArray>, UniquePtr<MlxArray>);

/// Components of one FLUX.3 package.
pub struct Flux3Pipeline {
    pub(super) layout: Flux3Layout,
    pub(super) config: Flux3Config,
    pub(super) tokenizer: Flux3Tokenizer,
    text_encoder: RefCell<Option<Flux3TextEncoder>>,
    pub(super) transformer: RefCell<Option<Flux3Transformer>>,
    pub(super) vae: RefCell<Option<Flux2Vae>>,
    prompt_cache: RefCell<Vec<((String, Option<usize>), PromptFeatures)>>,
}

fn clone_features(p: &PromptFeatures) -> PromptFeatures {
    PromptFeatures {
        embeds: mlxcel_core::copy(&p.embeds),
        text_ids: mlxcel_core::copy(&p.text_ids),
    }
}

impl Flux3Pipeline {
    /// Read the tokenizer; the networks load on demand.
    pub fn new(layout: Flux3Layout, config: Flux3Config) -> Result<Self> {
        super::conditioner::check_backbone(&layout.text_encoder, &config)?;
        let tokenizer = Flux3Tokenizer::load(&layout.text_encoder, &config)?;
        Ok(Self {
            layout,
            config,
            tokenizer,
            text_encoder: RefCell::new(None),
            transformer: RefCell::new(None),
            vae: RefCell::new(None),
            prompt_cache: RefCell::new(Vec::new()),
        })
    }

    #[must_use]
    pub fn config(&self) -> &Flux3Config {
        &self.config
    }

    /// Upstream `_encode_prompt`: cached, then the text encoder is evicted.
    pub fn encode(
        &self,
        prompt: &str,
        max_sequence_length: Option<usize>,
    ) -> Result<PromptFeatures> {
        let key = (prompt.to_string(), max_sequence_length);
        if let Some((_, hit)) = self.prompt_cache.borrow().iter().find(|(k, _)| *k == key) {
            return Ok(clone_features(hit));
        }
        let (ids, mask) = self.tokenizer.tokenize(prompt, max_sequence_length)?;
        let mut slot = self.text_encoder.borrow_mut();
        if slot.is_none() {
            *slot = Some(Flux3TextEncoder::load(
                &self.layout.text_encoder,
                &self.config,
            )?);
        }
        let encoder = slot.as_ref().context("text encoder slot is empty")?;
        let features = encoder.prompt_features(&ids, &mask)?;
        // evict_text_encoder=True
        *slot = None;
        drop(slot);
        mlxcel_core::clear_memory_cache();
        let mut cache = self.prompt_cache.borrow_mut();
        if cache.len() >= PROMPT_CACHE_ENTRIES {
            cache.remove(0);
        }
        cache.push((key, clone_features(&features)));
        Ok(features)
    }

    /// Put `features` in the prompt cache, so a run conditions on them
    /// instead of this encoder's (the parity tests feed upstream's).
    #[cfg(test)]
    pub(crate) fn prime_prompt(
        &self,
        prompt: &str,
        max_sequence_length: Option<usize>,
        features: PromptFeatures,
    ) {
        let mut cache = self.prompt_cache.borrow_mut();
        cache.retain(|(k, _)| k.0 != prompt || k.1 != max_sequence_length);
        cache.push(((prompt.to_string(), max_sequence_length), features));
    }

    /// Load the transformer and the VAE if they are not resident.
    pub fn ensure_transformer_and_vae(&self) -> Result<()> {
        if self.transformer.borrow().is_none() {
            let transformer =
                load_transformer(&self.layout.transformer, &self.config, TRANSFORMER_DTYPE)?;
            *self.transformer.borrow_mut() = Some(transformer);
        }
        self.ensure_vae()
    }

    /// Load the VAE if it is not resident.
    fn ensure_vae(&self) -> Result<()> {
        if self.vae.borrow().is_none() {
            *self.vae.borrow_mut() = Some(load_vae(&self.layout.vae)?);
        }
        Ok(())
    }

    /// Load the VAE (only: the transformer still loads after the text
    /// encoder is evicted), then encode `references` as the `image_cond`
    /// stream; `None` when there are none.
    pub fn encode_references(&self, references: &[RgbImage]) -> Result<Option<EncodedReferences>> {
        if references.is_empty() {
            return Ok(None);
        }
        self.ensure_vae()?;
        let vae = self.vae.borrow();
        let vae = vae.as_ref().context("VAE is not loaded")?;
        Ok(Some(encode_references(
            vae,
            references,
            self.config.image_rope_scale,
        )?))
    }

    /// The denoising loop: final latent tokens `[n, L, 128]` f32.
    pub fn sample(&self, spec: &RunSpec<'_>) -> Result<UniquePtr<MlxArray>> {
        let positive = self.encode(spec.prompt, spec.max_sequence_length)?;
        let negative = if !self.config.flow_map && spec.guidance != 1.0 {
            Some(self.encode(spec.negative, spec.max_sequence_length)?)
        } else {
            None
        };
        self.ensure_transformer_and_vae()?;
        let encoded;
        let references = match spec.encoded_references {
            Some(given) => Some(given),
            None => {
                encoded = self.encode_references(spec.references)?;
                encoded.as_ref()
            }
        };
        let batch = spec.batch;
        let broadcast = |a: &MlxArray| {
            let s = mlxcel_core::array_shape(a);
            if s[0] == batch {
                mlxcel_core::copy(a)
            } else {
                mlxcel_core::broadcast_to(a, &[batch, s[1], s[2]])
            }
        };
        let text = broadcast(&positive.embeds);
        let negative_text = negative.as_ref().map(|n| broadcast(&n.embeds));
        let cond = references.map(|(tokens, _)| broadcast(tokens));
        let image_ids = image_ids(spec.height, spec.width, None, self.config.image_rope_scale);
        let mut latents = initial_noise(
            spec.seed,
            batch,
            spec.height,
            spec.width,
            self.config.in_channels.image,
        );
        let schedule = timesteps(spec.steps, self.config.alpha)?;
        let transformer = self.transformer.borrow();
        let transformer = transformer.as_ref().context("transformer is not loaded")?;
        let cond_input = cond
            .as_ref()
            .zip(references)
            .map(|(c, (_, ids))| (&**c, &**ids));
        for pair in schedule.windows(2) {
            let (t, target) = (pair[0], pair[1]);
            let flow_target = self.config.flow_map.then_some(target);
            let mut velocity = transformer.forward(
                &step_inputs(&latents, &image_ids, cond_input, &text, &positive.text_ids),
                t,
                flow_target,
            )?;
            if let (Some(neg_text), Some(neg)) = (&negative_text, &negative) {
                let uncond = transformer.forward(
                    &step_inputs(&latents, &image_ids, cond_input, neg_text, &neg.text_ids),
                    t,
                    None,
                )?;
                let diff = mlxcel_core::subtract(&velocity, &uncond);
                let g = mlxcel_core::full_f32(&[1], spec.guidance, mlxcel_core::array_dtype(&diff));
                velocity = mlxcel_core::add(&uncond, &mlxcel_core::multiply(&g, &diff));
            }
            // `(target - t)` is a Python float; it meets f32 state as f32.
            let dt = (f64::from(target) - f64::from(t)) as f32;
            let step = mlxcel_core::multiply(
                &mlxcel_core::full_f32(&[1], dt, dtype::FLOAT32),
                &mlxcel_core::astype(&velocity, dtype::FLOAT32),
            );
            latents = mlxcel_core::add(&latents, &step);
            mlxcel_core::eval(&latents);
        }
        Ok(latents)
    }

    /// Decode latent tokens to `[n, H, W, 3]` u8 pixels, image by image:
    /// denormalize, unpatchify, decode in f32, then
    /// `((clip(x, -1, 1) + 1) * 127.5).astype(uint8)`, cropped to `crop`.
    pub fn decode(
        &self,
        latents: &MlxArray,
        height: u32,
        width: u32,
        crop: Option<CropBox>,
    ) -> Result<UniquePtr<MlxArray>> {
        let vae = self.vae.borrow();
        let vae = vae.as_ref().context("VAE is not loaded")?;
        let (h, w) = (
            (height / TOKEN_PIXELS) as i32,
            (width / TOKEN_PIXELS) as i32,
        );
        let s = mlxcel_core::array_shape(latents);
        let mut images = Vec::with_capacity(s[0] as usize);
        for b in 0..s[0] {
            let one = mlxcel_core::slice(latents, &[b, 0, 0], &[b + 1, s[1], s[2]]);
            let one = mlxcel_core::astype(&one, dtype::FLOAT32);
            let grid = unpack_latents(&one, h, w)?;
            let decoded = vae.decode(&*vae.denormalize_packed_latents(&grid)?)?;
            let nhwc = mlxcel_core::transpose_axes(&decoded, &[0, 2, 3, 1]);
            let f = |v: f32| mlxcel_core::full_f32(&[1], v, dtype::FLOAT32);
            let x = mlxcel_core::clip(&nhwc, &f(-1.0), &f(1.0));
            let x = mlxcel_core::multiply(&mlxcel_core::add(&x, &f(1.0)), &f(127.5));
            let mut pixels = mlxcel_core::astype(&x, dtype::UINT8);
            if let Some((left, top, right, bottom)) = crop {
                let ps = mlxcel_core::array_shape(&pixels);
                pixels = mlxcel_core::slice(
                    &pixels,
                    &[0, top as i32, left as i32, 0],
                    &[ps[0], bottom as i32, right as i32, ps[3]],
                );
            }
            let pixels = mlxcel_core::copy(&pixels);
            mlxcel_core::eval(&pixels);
            images.push(pixels);
        }
        Ok(mlxcel_core::concatenate_many(
            &images.iter().map(|a| &**a).collect::<Vec<_>>(),
            0,
        ))
    }

    /// [`Self::sample`] then [`Self::decode`].
    pub fn run(&self, spec: &RunSpec<'_>) -> Result<UniquePtr<MlxArray>> {
        let latents = self.sample(spec)?;
        self.decode(&latents, spec.height, spec.width, spec.crop)
    }
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
