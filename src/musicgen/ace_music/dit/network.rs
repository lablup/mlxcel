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

//! The velocity network: per-frame input projection, the backbone and the
//! output head.

use anyhow::{Context, Result, bail};
use mlxcel_core::layers::Linear;
use mlxcel_core::utils::concatenate;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use crate::imagegen::flux2::embeddings::timestep_embedding;
use crate::models::gated_delta::sequence::prefix_reversal;
use crate::models::qwen3_5_sequence_tower::{MixerOutput, Qwen35SequenceTower};

use super::config::DitConfig;
use super::refiner::Refiner;
use super::request::{LATENT_CHANNELS, Layout, MUSIC_TOKENS, WINDOW_FRAMES};

const BACKBONE: &str = "model.transformer.";
/// Width of the sinusoidal timestep embedding.
const TIMESTEP_DIM: i32 = 256;
/// Every fifth frame (5 Hz at 25 frames per second) has a time embedding;
/// index 0 marks the frames in between.
const FRAMES_PER_MARK: i32 = 5;

/// Take `name` out of `weights`, checking its shape and that it is floating
/// point. `-1` accepts any length.
pub(super) fn take(
    weights: &mut WeightMap,
    name: &str,
    shape: &[i32],
) -> Result<UniquePtr<MlxArray>> {
    let value = weights
        .remove(name)
        .with_context(|| format!("missing tensor {name}"))?;
    let found = mlxcel_core::array_shape(&value);
    let matches = found.len() == shape.len()
        && found
            .iter()
            .zip(shape)
            .all(|(f, s)| if *s == -1 { *f > 0 } else { f == s });
    if !matches {
        bail!("tensor {name} has shape {found:?}, expected {shape:?} (-1 is any length)");
    }
    if !dtype::is_float(mlxcel_core::array_dtype(&value)) {
        bail!("tensor {name} is not floating point");
    }
    Ok(value)
}

/// A projection with a bias.
fn biased(weights: &mut WeightMap, name: &str, output: i32, input: i32) -> Result<Linear> {
    Ok(Linear::new(
        take(weights, &format!("{name}.weight"), &[output, input])?,
        Some(take(weights, &format!("{name}.bias"), &[output])?),
    ))
}

/// A convolution with kernel 1, as the projection it is.
fn pointwise(weights: &mut WeightMap, name: &str, output: i32, input: i32) -> Result<Linear> {
    let weight = take(weights, &format!("{name}.weight"), &[output, input, 1])?;
    Ok(Linear::new(
        mlxcel_core::squeeze_axis(&weight, 2),
        Some(take(weights, &format!("{name}.bias"), &[output])?),
    ))
}

/// A transposed convolution with kernel 1: its weight is stored input first.
fn pointwise_transposed(
    weights: &mut WeightMap,
    name: &str,
    output: i32,
    input: i32,
) -> Result<Linear> {
    let weight = take(weights, &format!("{name}.weight"), &[input, output, 1])?;
    let weight = mlxcel_core::transpose(&mlxcel_core::squeeze_axis(&weight, 2));
    Ok(Linear::new(
        mlxcel_core::contiguous(&weight, false),
        Some(take(weights, &format!("{name}.bias"), &[output])?),
    ))
}

fn native(x: &MlxArray) -> UniquePtr<MlxArray> {
    mlxcel_core::astype(x, dtype::BFLOAT16)
}

fn rows_of(x: &MlxArray, from: i32, to: i32) -> UniquePtr<MlxArray> {
    let width = mlxcel_core::array_shape(x)[1];
    mlxcel_core::slice(x, &[from, 0], &[to, width])
}

/// Audio rows a time embedding table of `entries` covers, its first entry being
/// the one for frames without a mark.
fn rows_covered(entries: i32) -> i32 {
    entries.saturating_sub(1).saturating_mul(FRAMES_PER_MARK)
}

/// Copies of `length` rows that cover `rows`, both at least 1.
fn copies_to_cover(rows: i32, length: i32) -> i32 {
    (rows - 1) / length + 1
}

/// Evaluate arrays in order. An MLX failure (a truncated file, an allocation)
/// is an error of the call, where `eval_all` would end the process.
pub(super) fn evaluate(arrays: &[&MlxArray]) -> Result<()> {
    for array in arrays {
        mlxcel_core::try_eval(array).context("MLX evaluation failed")?;
    }
    Ok(())
}

/// Everything about a request that stays the same at every evaluation.
pub(super) struct Inputs {
    /// `[rows, 3 * hidden]`: silence, mask and time embeddings.
    fixed: UniquePtr<MlxArray>,
    /// `[rows, hidden]`
    music: UniquePtr<MlxArray>,
    /// SDPA mask `[1, 1, 1, T]`, `-inf` past the attended positions.
    pub attention: UniquePtr<MlxArray>,
    /// Scan order of the reversed layers.
    pub reverse: UniquePtr<MlxArray>,
    /// `[1, rows, 1]`: the attended audio rows.
    pub attended: UniquePtr<MlxArray>,
    /// `[rows, 1]`: the rows of the song itself.
    pub song: UniquePtr<MlxArray>,
    /// `[rows, 128]`, f32.
    pub silence: UniquePtr<MlxArray>,
}

fn row_mask(rows: i32, valid: i32, shape: &[i32]) -> UniquePtr<MlxArray> {
    let flags: Vec<i32> = (0..rows).map(|i| i32::from(i < valid)).collect();
    mlxcel_core::astype(&mlxcel_core::from_slice_i32(&flags, shape), dtype::BOOL)
}

pub(super) struct Network {
    backbone: Qwen35SequenceTower,
    refiner: Refiner,
    target_proj: Linear,
    source_proj: Linear,
    input_proj: Linear,
    output_proj: Linear,
    flow_head: Linear,
    caption_proj: Linear,
    lyrics_proj: Linear,
    time_in: Linear,
    time_out: Linear,
    music_proj: Linear,
    music_table: UniquePtr<MlxArray>,
    mask_table: UniquePtr<MlxArray>,
    time_table: UniquePtr<MlxArray>,
    /// `[1, hidden]`, the placeholder of a vocal reference.
    vocal: UniquePtr<MlxArray>,
    null_caption: UniquePtr<MlxArray>,
    null_lyrics: UniquePtr<MlxArray>,
    silence: UniquePtr<MlxArray>,
}

impl Network {
    /// Take the refiner's and the network's tensors out of `weights`.
    pub fn take_refiner(
        weights: &mut WeightMap,
        config: &DitConfig,
    ) -> Result<Refiner, super::RefinerError> {
        Refiner::take(weights, &format!("{BACKBONE}layers."), &config.backbone)
    }

    pub fn from_weights(
        weights: &mut WeightMap,
        config: &DitConfig,
        refiner: Refiner,
    ) -> Result<Self> {
        let backbone = Qwen35SequenceTower::from_weights(
            weights,
            BACKBONE,
            "model.final_norm.weight",
            &config.backbone,
            None,
        )
        .map_err(anyhow::Error::msg)?;
        let hidden = config.backbone.hidden_size as i32;
        let text = config.text.hidden_size as i32;
        let w = weights;
        let music_table = take(
            w,
            "model.embeddings.ace_music_token_embed.weight",
            &[MUSIC_TOKENS as i32, -1],
        )?;
        let music_dim = mlxcel_core::array_shape(&music_table)[1];
        let music_proj = take(
            w,
            "model.embeddings.ace_music_token_proj.weight",
            &[hidden, music_dim],
        )?;
        let vocal = take(w, "model.vocal_ref_encoder.null_token", &[1, 1, hidden])?;
        let silence = take(w, "silence_latents", &[1, -1, LATENT_CHANNELS])?;
        let network = Self {
            backbone,
            refiner,
            target_proj: biased(w, "model.target_proj", hidden, LATENT_CHANNELS)?,
            source_proj: biased(w, "model.src_proj", hidden, LATENT_CHANNELS)?,
            input_proj: pointwise(w, "model.proj_in", hidden, 4 * hidden)?,
            output_proj: pointwise_transposed(w, "model.proj_out", hidden, hidden)?,
            flow_head: biased(w, "model.flow_head", LATENT_CHANNELS, hidden)?,
            caption_proj: biased(w, "model.prompt_proj", hidden, text)?,
            lyrics_proj: biased(w, "model.lyric_proj", hidden, text)?,
            time_in: biased(w, "model.t_embed.mlp.0", hidden, TIMESTEP_DIM)?,
            time_out: biased(w, "model.t_embed.mlp.2", hidden, hidden)?,
            music_proj: Linear::new(music_proj, None),
            music_table,
            mask_table: take(w, "model.embeddings.mask_embed.weight", &[2, hidden])?,
            time_table: take(w, "model.embeddings.time_embed.weight", &[-1, hidden])?,
            vocal: mlxcel_core::squeeze_axis(&vocal, 0),
            null_caption: take(w, "prompt_null_emb", &[1, text])?,
            null_lyrics: take(w, "lyrics_null_emb", &[1, text])?,
            silence: mlxcel_core::squeeze_axis(&silence, 0),
        };
        network.evaluate_weights()?;
        if network.max_rows() < WINDOW_FRAMES {
            bail!(
                "model.embeddings.time_embed.weight covers {} frames, fewer than the {WINDOW_FRAMES} of a window",
                network.max_rows()
            );
        }
        Ok(network)
    }

    fn evaluate_weights(&self) -> Result<()> {
        let linears = [
            &self.target_proj,
            &self.source_proj,
            &self.input_proj,
            &self.output_proj,
            &self.flow_head,
            &self.caption_proj,
            &self.lyrics_proj,
            &self.time_in,
            &self.time_out,
            &self.music_proj,
        ];
        let mut arrays: Vec<&MlxArray> = vec![
            &self.music_table,
            &self.mask_table,
            &self.time_table,
            &self.vocal,
            &self.null_caption,
            &self.null_lyrics,
            &self.silence,
        ];
        for linear in linears {
            arrays.push(&linear.weight);
            arrays.extend(linear.bias.as_deref());
        }
        evaluate(&arrays)
    }

    /// Audio rows the time embedding table covers.
    pub fn max_rows(&self) -> usize {
        let entries = mlxcel_core::array_shape(&self.time_table)[0];
        usize::try_from(rows_covered(entries)).unwrap_or(0)
    }

    /// Refuse a condition that another checkpoint encoded at another width.
    pub fn check_condition(&self, caption: &MlxArray, lyrics: &MlxArray) -> Result<()> {
        let width = mlxcel_core::array_shape(&self.null_caption)[1];
        for (name, states) in [("caption", caption), ("lyrics", lyrics)] {
            let found = mlxcel_core::array_shape(states)[1];
            if found != width {
                bail!("the encoded {name} has width {found}, this model needs {width}");
            }
        }
        Ok(())
    }

    /// The text part of the sequence: caption, lyrics, vocal placeholder.
    pub fn text(&self, caption: &MlxArray, lyrics: &MlxArray) -> UniquePtr<MlxArray> {
        let caption = self.caption_proj.forward_fused_bias(caption);
        let lyrics = self.lyrics_proj.forward_fused_bias(lyrics);
        concatenate(&concatenate(&caption, &lyrics, 0), &self.vocal, 0)
    }

    /// [`Self::text`] of the unconditional pass, with the same lengths.
    pub fn null_text(&self, caption: &MlxArray, lyrics: &MlxArray) -> UniquePtr<MlxArray> {
        self.text(
            &mlxcel_core::broadcast_to(&self.null_caption, &mlxcel_core::array_shape(caption)),
            &mlxcel_core::broadcast_to(&self.null_lyrics, &mlxcel_core::array_shape(lyrics)),
        )
    }

    /// Inputs of `layout` for `tokens` after `text_len` positions of text.
    pub fn inputs(&self, tokens: &[u32], layout: &Layout, text_len: i32) -> Result<Inputs> {
        let rows = layout.rows;
        let length = mlxcel_core::array_shape(&self.silence)[0];
        let silence = mlxcel_core::tile(&self.silence, &[copies_to_cover(rows, length), 1]);
        let silence = rows_of(&silence, 0, rows);

        let per_row = |f: &dyn Fn(i32) -> i32| {
            let values: Vec<i32> = (0..rows).map(f).collect();
            mlxcel_core::from_slice_i32(&values, &[rows])
        };
        let masks = per_row(&|i| i32::from(!layout.mark_padding || i < layout.frames));
        let marks = per_row(&|i| {
            if i % FRAMES_PER_MARK == 0 {
                i / FRAMES_PER_MARK + 1
            } else {
                0
            }
        });
        // Rows past the song repeat its last token.
        let last = tokens.len().checked_sub(1).context("no music tokens")?;
        let codes = per_row(&|i| tokens[(i as usize).min(last)] as i32);

        let fixed = concatenate(
            &concatenate(
                &self.source_proj.forward_fused_bias(&native(&silence)),
                &mlxcel_core::take(&self.mask_table, &masks, 0),
                1,
            ),
            &mlxcel_core::take(&self.time_table, &marks, 0),
            1,
        );
        let music = self
            .music_proj
            .forward(&mlxcel_core::take(&self.music_table, &codes, 0));

        // One more position for the timestep.
        let total = text_len + 1 + rows;
        let valid = text_len + 1 + layout.attended;
        let attention: Vec<f32> = (0..total)
            .map(|i| if i < valid { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        let inputs = Inputs {
            fixed,
            music,
            attention: native(&mlxcel_core::from_slice_f32(&attention, &[1, 1, 1, total])),
            reverse: prefix_reversal(valid, total).map_err(anyhow::Error::msg)?,
            attended: row_mask(rows, layout.attended, &[1, rows, 1]),
            song: row_mask(rows, layout.frames, &[rows, 1]),
            silence,
        };
        evaluate(&[
            &inputs.fixed,
            &inputs.music,
            &inputs.attention,
            &inputs.silence,
        ])?;
        Ok(inputs)
    }

    /// One pass: the BF16 velocity of `latent`, `[rows, 128]`, at `time`.
    pub fn velocity(
        &self,
        latent: &MlxArray,
        inputs: &Inputs,
        text: &MlxArray,
        time: f64,
    ) -> UniquePtr<MlxArray> {
        let target = self.target_proj.forward_fused_bias(&native(latent));
        let frames = concatenate(&target, &inputs.fixed, 1);
        let audio = mlxcel_core::add(&self.input_proj.forward_fused_bias(&frames), &inputs.music);

        let time = mlxcel_core::from_slice_f32(&[time as f32], &[1]);
        let time = native(&timestep_embedding(&time, TIMESTEP_DIM));
        let time = mlxcel_core::utils::silu(&self.time_in.forward_fused_bias(&time));
        let time = self.time_out.forward_fused_bias(&time);

        let sequence = concatenate(&concatenate(text, &time, 0), &audio, 0);
        let audio_start = mlxcel_core::array_shape(text)[0] + 1;
        let hook =
            |mixer: &MixerOutput<'_>| self.refiner.apply(mixer, audio_start, &inputs.attended);
        let hidden = self.backbone.forward(
            &mlxcel_core::expand_dims(&sequence, 0),
            Some(&inputs.attention),
            Some(&inputs.reverse),
            Some(&hook),
        );
        let hidden = mlxcel_core::squeeze_axis(&hidden, 0);
        let total = mlxcel_core::array_shape(&hidden)[0];
        let hidden = rows_of(&hidden, audio_start, total);
        self.flow_head
            .forward_fused_bias(&self.output_proj.forward_fused_bias(&hidden))
    }
}

#[cfg(test)]
#[path = "network_tests.rs"]
mod tests;
