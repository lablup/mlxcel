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

//! The ACE-Music diffusion transformer: music tokens and a text condition to
//! 128-channel audio latents at 25 frames per second.
//!
//! Port of `acemusic/backend/mlx/dit.py` in ACE-Music-V1-Flash
//! (<https://github.com/ACE-Music/ACE-Music-V1-Flash>, commit d51f48d9).
//!
//! The caller encodes a [`Condition`] once and may reuse it for every window of
//! a song:
//!
//! ```no_run
//! # use mlxcel::musicgen::ace_music::condition::Condition;
//! # use mlxcel::musicgen::ace_music::dit::*;
//! # fn run(condition: &Condition, tokens: &[u32]) -> anyhow::Result<()> {
//! let dit = AceMusicDit::load("checkpoint/dit".as_ref(), TextEncoderPrecision::Bits8)?;
//! let encoded = dit.encode_condition(condition)?;
//! let request = LatentRequest::new(LatentMode::WholeSong, 7);
//! let latents = dit.generate(tokens, &encoded, &request, |_| Ok(()))?;
//! # Ok(())
//! # }
//! ```
//!
//! The backbone runs in the checkpoint's BF16. The weights are read directly,
//! not through a loader that converts BF16 to F16 on Apple Silicon.

mod config;
mod network;
mod refiner;
mod request;

use std::path::Path;

use anyhow::{Context, Result, bail};
use mlxcel_core::layers::UnifiedEmbedding;
use mlxcel_core::utils::concatenate;
use mlxcel_core::weights::{WeightMap, load_safetensors, quantize_matrices_in_place};
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use crate::diffusion::adams_bashforth::{VelocityPoint, solve_ab3};
use crate::diffusion::guidance::{ApgParams, adaptive_projected_guidance};
use crate::imagegen::scheduler::FlowMatchEulerDiscrete;
use crate::models::qwen3_5::Qwen35Config;
use crate::models::qwen3_5_sequence_tower::Qwen35SequenceTower;

pub use config::TextEncoderPrecision;
pub use refiner::RefinerError;
pub use request::{
    DEFAULT_STEPS, LATENT_CHANNELS, LatentMode, LatentRequest, MAX_STEPS, MUSIC_TOKENS,
    WINDOW_FRAMES,
};

use super::condition::{Condition, ConditionIds, ConditionTokenizer};
use config::DitConfig;
use network::{Inputs, Network, evaluate, take};
use request::Layout;

/// One of the two causal text encoders with its own embedding table.
struct TextEncoder {
    embedding: UnifiedEmbedding,
    tower: Qwen35SequenceTower,
    vocab: i32,
}

impl TextEncoder {
    fn from_weights(
        weights: &mut WeightMap,
        prefix: &str,
        config: &Qwen35Config,
        precision: TextEncoderPrecision,
    ) -> Result<Self> {
        let quantization = precision.quantization();
        let (group_size, bits) = quantization
            .as_ref()
            .map_or((64, 4), |q| (q.group_size, q.bits));
        let tower = Qwen35SequenceTower::from_weights(
            weights,
            &format!("{prefix}.transformer."),
            &format!("{prefix}.norm.weight"),
            config,
            quantization,
        )
        .map_err(anyhow::Error::msg)?;

        let name = format!("{prefix}.embed_tokens.weight");
        let table = take(weights, &name, &[-1, config.hidden_size as i32])?;
        let vocab = mlxcel_core::array_shape(&table)[0];
        let mut table = WeightMap::from([("table.weight".to_string(), table)]);
        if precision != TextEncoderPrecision::Bf16 {
            quantize_matrices_in_place(&mut table, group_size, bits)
                .map_err(|e| anyhow::anyhow!("{prefix}: {e}"))?;
        }
        let embedding = UnifiedEmbedding::from_weights(&table, "table", group_size, bits)
            .map_err(anyhow::Error::msg)
            .with_context(|| name)?;
        evaluate(&[embedding.weight()])?;
        Ok(Self {
            embedding,
            tower,
            vocab,
        })
    }

    /// `[n, hidden]` states of `n` token ids.
    fn encode(&self, ids: &[i32]) -> Result<UniquePtr<MlxArray>> {
        // The tokenizer file decides this. MLX throws on an empty sequence,
        // which would end the process.
        if ids.is_empty() {
            bail!("the tokenizer turned a prompt of the condition into no tokens");
        }
        if let Some(id) = ids.iter().find(|id| !(0..self.vocab).contains(*id)) {
            bail!(
                "token id {id} is outside the text encoder's vocabulary of {}",
                self.vocab
            );
        }
        let ids = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
        let states = self
            .tower
            .forward(&self.embedding.forward(&ids), None, None, None);
        Ok(mlxcel_core::squeeze_axis(&states, 0))
    }
}

/// A [`Condition`] after the text encoders.
pub struct EncodedCondition {
    pub(super) caption: UniquePtr<MlxArray>,
    pub(super) lyrics: UniquePtr<MlxArray>,
}

/// The ACE-Music DiT with its text encoders.
pub struct AceMusicDit {
    config: DitConfig,
    tokenizer: ConditionTokenizer,
    caption_encoder: TextEncoder,
    lyrics_encoder: TextEncoder,
    network: Network,
}

impl AceMusicDit {
    /// Load the `dit/` directory of a checkpoint: `config.json`,
    /// `weights.safetensors` and `tokenizer/`.
    ///
    /// `precision` applies to the two text encoders and their embedding
    /// tables. Pass the precision of the language model that writes the music
    /// tokens, which is what upstream does.
    pub fn load(dir: &Path, precision: TextEncoderPrecision) -> Result<Self> {
        let config = DitConfig::load(&dir.join("config.json"))?;
        let tokenizer = ConditionTokenizer::load(&dir.join("tokenizer"))?;
        let path = dir.join("weights.safetensors");
        // Lazy: a tensor's bytes are read when its part is built, and each
        // part takes its tensors out of the map.
        let mut weights = load_safetensors(&path).map_err(anyhow::Error::msg)?;
        Self::from_weights(&mut weights, config, tokenizer, precision)
            .with_context(|| format!("failed to load {}", path.display()))
    }

    fn from_weights(
        weights: &mut WeightMap,
        config: DitConfig,
        tokenizer: ConditionTokenizer,
        precision: TextEncoderPrecision,
    ) -> Result<Self> {
        // First, because it needs no tensor data: a checkpoint without its
        // refiner fails before gigabytes are read.
        let refiner = Network::take_refiner(weights, &config)?;
        let mut encoder =
            |prefix| TextEncoder::from_weights(weights, prefix, &config.text, precision);
        let caption_encoder = encoder("prompt_encoder")?;
        let lyrics_encoder = encoder("lyrics_encoder")?;
        let network = Network::from_weights(weights, &config, refiner)?;
        Ok(Self {
            config,
            tokenizer,
            caption_encoder,
            lyrics_encoder,
            network,
        })
    }

    /// Run the text encoders. The result can be reused for any number of
    /// [`Self::generate`] calls.
    pub fn encode_condition(&self, condition: &Condition) -> Result<EncodedCondition> {
        self.encode_ids(&self.tokenizer.encode(&condition.format()?)?)
    }

    fn encode_ids(&self, ids: &ConditionIds) -> Result<EncodedCondition> {
        let encoded = EncodedCondition {
            caption: self.caption_encoder.encode(&ids.caption)?,
            lyrics: self.lyrics_encoder.encode(&ids.lyrics)?,
        };
        evaluate(&[&encoded.caption, &encoded.lyrics])?;
        Ok(encoded)
    }

    /// Turn music tokens into `[tokens.len(), 128]` float32 latents.
    ///
    /// The request is checked before any model work. `before_evaluation` runs
    /// ahead of each of the `steps + 1` model evaluations; an error from it
    /// ends the call and is returned, which is how a caller cancels.
    pub fn generate<F>(
        &self,
        tokens: &[u32],
        condition: &EncodedCondition,
        request: &LatentRequest<'_>,
        mut before_evaluation: F,
    ) -> Result<UniquePtr<MlxArray>>
    where
        F: FnMut(VelocityPoint) -> Result<()>,
    {
        let layout = Layout::check(tokens, request, self.network.max_rows())?;
        self.network
            .check_condition(&condition.caption, &condition.lyrics)?;
        let grid = FlowMatchEulerDiscrete::static_shift(request.steps, self.config.shift as f32)?;

        let network = &self.network;
        let text = network.text(&condition.caption, &condition.lyrics);
        let text_len = mlxcel_core::array_shape(&text)[0];
        let inputs = network.inputs(tokens, &layout, text_len)?;
        let null_text = (request.cfg_scale != 1.0)
            .then(|| network.null_text(&condition.caption, &condition.lyrics));
        let reference = match request.mode {
            LatentMode::Window {
                reference: Some(r), ..
            } => Some(mlxcel_core::astype(r, dtype::FLOAT32)),
            _ => None,
        };
        let noise = initial_noise(request, &layout, &inputs);
        evaluate(&[&text, &noise])?;

        let mut guidance = Guidance::new(self.config.guidance(request.cfg_scale), layout.rows);
        let result = solve_ab3(&noise, grid.sigmas(), |x, point| {
            before_evaluation(point)?;
            let pinned = reference
                .as_deref()
                .filter(|_| layout.locked > 0)
                .map(|r| pin_locked(x, r, &noise, layout.locked, point.time));
            let x = pinned.as_deref().unwrap_or(x);
            let cond = network.velocity(x, &inputs, &text, point.time);
            let Some(null_text) = &null_text else {
                return Ok(song_velocity(&cond, &inputs.song));
            };
            let uncond = network.velocity(x, &inputs, null_text, point.time);
            guidance.combine(&cond, &uncond, &inputs.song, point.midpoint)
        })?;

        let latents = assemble(&result, reference.as_deref(), &layout);
        mlxcel_core::try_eval(&latents).context("failed to evaluate the latents")?;
        check_finite(&latents, request.cfg_scale)?;
        Ok(latents)
    }
}

/// Guidance with its momentum, which runs along the solver's grid.
struct Guidance {
    params: ApgParams,
    momentum: UniquePtr<MlxArray>,
}

impl Guidance {
    fn new(params: ApgParams, rows: i32) -> Self {
        Self {
            params,
            momentum: mlxcel_core::zeros(&[rows, LATENT_CHANNELS], dtype::BFLOAT16),
        }
    }

    /// The guided velocity over the rows of `song`. A midpoint evaluation uses
    /// the momentum but leaves it as it was.
    fn combine(
        &mut self,
        cond: &MlxArray,
        uncond: &MlxArray,
        song: &MlxArray,
        midpoint: bool,
    ) -> Result<UniquePtr<MlxArray>> {
        let out = adaptive_projected_guidance(cond, uncond, &self.momentum, song, self.params, 0);
        // Both, or the momentum would keep the graphs of the two passes alive.
        evaluate(&[&out.guided, &out.delta])?;
        if !midpoint {
            self.momentum = out.delta;
        }
        Ok(out.guided)
    }
}

/// Refuse latents with a NaN or an infinity, which a decoder would turn into
/// garbage without an error. A guidance scale far out of range, or such a value
/// in the noise, the reference or the weights, leads there.
fn check_finite(latents: &MlxArray, cfg_scale: f64) -> Result<()> {
    let finite = mlxcel_core::all_all(&mlxcel_core::isfinite(latents));
    mlxcel_core::try_eval(&finite).context("failed to check the latents")?;
    if !mlxcel_core::item_bool(&finite) {
        bail!("the DiT produced latents that are not finite (cfg_scale {cfg_scale})");
    }
    Ok(())
}

/// The float32 velocity, zero outside the song.
fn song_velocity(velocity: &MlxArray, song: &MlxArray) -> UniquePtr<MlxArray> {
    mlxcel_core::multiply(
        &mlxcel_core::astype(velocity, dtype::FLOAT32),
        &mlxcel_core::astype(song, dtype::FLOAT32),
    )
}

fn frames_of(x: &MlxArray, from: i32, to: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::slice(x, &[from, 0], &[to, LATENT_CHANNELS])
}

/// `a * (1 - w) + b * w` for a scalar `w`.
fn mix(a: &MlxArray, b: &MlxArray, w: f64) -> UniquePtr<MlxArray> {
    mlxcel_core::add(
        &mlxcel_core::multiply_scalar(a, (1.0 - w) as f32),
        &mlxcel_core::multiply_scalar(b, w as f32),
    )
}

/// The state with its locked rows put back on the reference's own flow line.
fn pin_locked(
    x: &MlxArray,
    reference: &MlxArray,
    noise: &MlxArray,
    locked: i32,
    time: f64,
) -> UniquePtr<MlxArray> {
    let rows = mlxcel_core::array_shape(x)[0];
    let line = mix(
        &frames_of(reference, 0, locked),
        &frames_of(noise, 0, locked),
        time,
    );
    concatenate(&line, &frames_of(x, locked, rows), 0)
}

/// `[rows, 128]` float32 starting state.
fn initial_noise(
    request: &LatentRequest<'_>,
    layout: &Layout,
    inputs: &Inputs,
) -> UniquePtr<MlxArray> {
    let whole = matches!(request.mode, LatentMode::WholeSong);
    let noise = match request.noise {
        Some(noise) => mlxcel_core::astype(noise, dtype::FLOAT32),
        None => {
            let rows = if whole { layout.frames } else { layout.rows };
            let key = mlxcel_core::random_key(request.seed);
            // SAFETY: `key` is a live array for the duration of the call.
            unsafe {
                mlxcel_core::random_normal(
                    &[rows, LATENT_CHANNELS],
                    dtype::FLOAT32,
                    &*key as *const MlxArray,
                )
            }
        }
    };
    let given = mlxcel_core::array_shape(&noise)[0];
    if given == layout.rows {
        noise
    } else if whole {
        // The row that pads an odd song starts at silence. Its velocity is
        // zero, so it stays there.
        concatenate(&noise, &frames_of(&inputs.silence, given, layout.rows), 0)
    } else {
        mlxcel_core::pad(&noise, &[0, layout.rows - given, 0, 0], 0.0)
    }
}

/// The song's frames of `result`, with the reference put back: locked rows
/// unchanged, then a cross-fade over the redone rows.
fn assemble(
    result: &MlxArray,
    reference: Option<&MlxArray>,
    layout: &Layout,
) -> UniquePtr<MlxArray> {
    let Layout {
        frames,
        reference: length,
        locked,
        ..
    } = *layout;
    let Some(reference) = reference.filter(|_| length > 0) else {
        return frames_of(result, 0, frames);
    };
    let fresh = frames_of(result, length, frames);
    let redo = length - locked;
    if redo == 0 {
        return concatenate(reference, &fresh, 0);
    }
    let weight = mlxcel_core::linspace(0.0, 1.0, redo, dtype::FLOAT32);
    let weight = mlxcel_core::reshape(&weight, &[redo, 1]);
    let one = mlxcel_core::full_f32(&[1], 1.0, dtype::FLOAT32);
    let faded = mlxcel_core::add(
        &mlxcel_core::multiply(
            &frames_of(reference, locked, length),
            &mlxcel_core::subtract(&one, &weight),
        ),
        &mlxcel_core::multiply(&frames_of(result, locked, length), &weight),
    );
    let tail = concatenate(&faded, &fresh, 0);
    if locked == 0 {
        return tail;
    }
    concatenate(&frames_of(reference, 0, locked), &tail, 0)
}

#[cfg(test)]
#[path = "dit_tests.rs"]
mod tests;
