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

//! Sampling one stage of a staged generation: from a prompt and the text the
//! stage already holds, until a marker, a stop token or a limit.
//!
//! What a stage is (its vocabulary, sampling values and limit) is an argument,
//! and the model and the tokenizer sit behind traits, so the stage logic built
//! on top runs in tests without weights. What follows what stays with the
//! caller.
//!
//! Every draw takes its random numbers from the stage's seed and the token's
//! position, never from MLX's global generator, so the same seed gives the same
//! tokens whatever else the process samples.
//!
//! Used by: ACE-Music song stages

use mlxcel_core::sampling_exact_truncation::truncate_top_k_top_p;
use mlxcel_core::sampling_window_penalty::{
    apply_count_scaled_penalty, apply_count_scaled_penalty_to_window,
};
use mlxcel_core::utils::splitmix64;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::stage_draft::DraftCounts;

/// How a stage samples: the window penalty, then temperature and softmax, then
/// exact top-k and renormalized top-p.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StageSampling {
    pub temperature: f32,
    /// 0 keeps every token.
    pub top_k: usize,
    pub top_p: f32,
    /// Scales a token's logit once per occurrence among the stage's last
    /// `window` tokens.
    pub penalty: f32,
    pub window: usize,
}

/// Where a draw takes its random numbers from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Draw {
    pub seed: u64,
    /// How many tokens the stage holds before this one.
    pub position: usize,
}

impl StageSampling {
    /// The float32 probabilities of the next token for logits `[rows, size]`.
    /// `histories` holds each row's stage tokens, as positions in the logits.
    pub(crate) fn distribution(
        &self,
        logits: &MlxArray,
        histories: &[&[i32]],
    ) -> UniquePtr<MlxArray> {
        self.truncated(&apply_count_scaled_penalty(
            logits,
            histories,
            self.penalty,
            self.window,
        ))
    }

    /// [`Self::distribution`] of one row whose window, int32 `[1, length]`
    /// positions in the logits, is on the device. Equal bit for bit.
    pub(crate) fn distribution_after(
        &self,
        logits: &MlxArray,
        window: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.truncated(&apply_count_scaled_penalty_to_window(
            logits,
            window,
            self.penalty,
        ))
    }

    /// Temperature, softmax and truncation of penalized logits.
    fn truncated(&self, logits: &MlxArray) -> UniquePtr<MlxArray> {
        let inverse = mlxcel_core::full_f32(&[1], 1.0 / self.temperature, dtype::FLOAT32);
        let logits = mlxcel_core::astype(logits, dtype::FLOAT32);
        let probs = mlxcel_core::softmax(&mlxcel_core::multiply(&logits, &inverse), -1);
        truncate_top_k_top_p(&probs, self.top_k, self.top_p)
    }

    /// Draw a position of logits `[1, size]`.
    ///
    /// # Errors
    ///
    /// When MLX fails, or when the logits give no distribution to draw from.
    pub(crate) fn draw(
        &self,
        logits: &MlxArray,
        history: &[i32],
        draw: Draw,
    ) -> Result<usize, String> {
        let pick = Pick::new(&self.distribution(logits, &[history]), draw);
        // Settles both values read here: one wait for the device per token.
        mlxcel_core::try_eval(&pick.probability).map_err(|error| error.to_string())?;
        check_probability(mlxcel_core::item_f32(&pick.probability))?;
        usize::try_from(mlxcel_core::item_i32(&pick.index)).map_err(|error| error.to_string())
    }
}

/// A draw from probabilities `[1, size]`, not evaluated. Evaluating
/// `probability` settles `index` too.
pub(crate) struct Pick {
    /// The position drawn, int32 `[1, 1]`.
    pub index: UniquePtr<MlxArray>,
    /// Its float32 probability, `[1, 1]`, for [`check_probability`].
    pub probability: UniquePtr<MlxArray>,
}

impl Pick {
    /// Equal probabilities and the same `draw` give the same position.
    pub(crate) fn new(probs: &MlxArray, draw: Draw) -> Self {
        let shape = mlxcel_core::array_shape(probs);
        let key = mlxcel_core::random_key(position_seed(draw));
        // SAFETY: `key` is a live array for the whole call.
        let noise = unsafe { mlxcel_core::random_gumbel(&shape, dtype::FLOAT32, &*key) };
        let scores = mlxcel_core::add(&mlxcel_core::log(probs), &noise);
        let index = mlxcel_core::astype(&mlxcel_core::argmax(&scores, -1, true), dtype::INT32);
        let probability = mlxcel_core::take_along_axis(probs, &index, -1);
        Self { index, probability }
    }
}

/// `Err` when a draw had nothing to draw from: NaN logits reach here as NaN,
/// an empty distribution as 0.
pub(crate) fn check_probability(probability: f32) -> Result<(), String> {
    if !probability.is_finite() || probability <= 0.0 {
        return Err("the model's scores give no token to draw".to_string());
    }
    Ok(())
}

/// One well-mixed key seed per position, so that neighboring stage seeds do
/// not share draws at shifted positions.
fn position_seed(draw: Draw) -> u64 {
    splitmix64(splitmix64(draw.seed).wrapping_add(draw.position as u64))
}

/// What the next call of [`StageModel::advance`] continues.
pub(crate) struct Step<'a, V> {
    /// The newest token, which the model has not run yet. `None` right after
    /// [`StageModel::start`].
    pub unfed: Option<i32>,
    pub vocabulary: V,
    pub sampling: &'a StageSampling,
    /// The stage's own tokens, `unfed` included, never the prompt's.
    pub history: &'a [i32],
    /// Where the first new token draws from; the ones after it follow.
    pub draw: Draw,
    /// Most tokens the stage can still take; at least 1.
    pub most: usize,
}

/// A model that writes one sequence at a time.
pub(crate) trait StageModel {
    /// Names the tokens a stage may emit.
    type Vocabulary: Copy;

    /// How many positions a sequence may take, prompt included.
    fn context(&self) -> usize;

    /// Start a new sequence with `prompt`, which holds at least one token.
    /// `before_evaluation` runs ahead of every piece a long prompt is run in,
    /// and an error from it ends the call and is returned.
    fn start<E: From<String>>(
        &mut self,
        prompt: &[i32],
        before_evaluation: impl FnMut() -> Result<(), E>,
    ) -> Result<(), E>;

    /// Append `token` to the sequence.
    fn feed(&mut self, token: i32) -> Result<(), String>;

    /// Draw the next token from `vocabulary`. `history` holds the stage's own
    /// tokens, never the prompt's.
    fn sample(
        &mut self,
        vocabulary: Self::Vocabulary,
        sampling: &StageSampling,
        history: &[i32],
        draw: Draw,
    ) -> Result<i32, String>;

    /// Told which vocabulary the sequence started next is for.
    fn enter(&mut self, _vocabulary: Self::Vocabulary) {}

    /// The next tokens of the stage, at least one and at most `step.most`.
    ///
    /// A model that drafts returns several. They are the ones `feed` and
    /// `sample` give one at a time, and the caller may stop at any of them;
    /// it then starts a new sequence.
    fn advance(&mut self, step: Step<'_, Self::Vocabulary>) -> Result<Vec<i32>, String> {
        if let Some(token) = step.unfed {
            self.feed(token)?;
        }
        let token = self.sample(step.vocabulary, step.sampling, step.history, step.draw)?;
        Ok(vec![token])
    }

    /// What drafting did since the last call.
    fn take_counts(&mut self) -> DraftCounts {
        DraftCounts::default()
    }
}

/// Text to token ids and back, special tokens written out.
pub(crate) trait TextCodec {
    fn encode(&self, text: &str) -> Result<Vec<i32>, String>;
    fn decode(&self, ids: &[i32]) -> Result<String, String>;
}

/// One stage to decode.
pub(crate) struct Stage<'a, V> {
    pub prompt: &'a [i32],
    pub vocabulary: V,
    pub sampling: StageSampling,
    /// The stage ends once its text holds this marker, which stays in it.
    pub marker: Option<&'a str>,
    /// The stage ends before any of these tokens.
    pub stop_tokens: &'a [i32],
    /// Most tokens the stage may hold, the ones it starts with included.
    pub limit: usize,
    pub seed: u64,
}

/// Why a stage ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StageEnd {
    Marker,
    StopToken,
    /// The stage's limit or the model's context.
    Length,
}

impl<V: Copy> Stage<'_, V> {
    /// Continue the stage's tokens `ids` until it ends.
    ///
    /// Takes at most `limit - ids.len()` tokens, whatever the model writes.
    /// `before_evaluation` runs ahead of every piece of the prefill and of
    /// every further step, which is one token unless the model drafts, with the
    /// tokens the stage holds, which a caller can use while the stage goes on:
    /// they are final, never a draft that may still be rejected. An error from
    /// it ends the stage and is returned, which is how a caller cancels.
    pub(crate) fn decode<M, E>(
        &self,
        model: &mut M,
        codec: &impl TextCodec,
        ids: &mut Vec<i32>,
        mut before_evaluation: impl FnMut(&[i32]) -> Result<(), E>,
    ) -> Result<StageEnd, E>
    where
        M: StageModel<Vocabulary = V>,
        E: From<String>,
    {
        if let Some(marker) = self.marker
            && codec.decode(ids)?.contains(marker)
        {
            return Ok(StageEnd::Marker);
        }
        let limit = self
            .limit
            .min(model.context().saturating_sub(self.prompt.len()));
        if ids.len() >= limit {
            return Ok(StageEnd::Length);
        }
        model.enter(self.vocabulary);
        model.start(&[self.prompt, ids.as_slice()].concat(), || {
            before_evaluation(ids)
        })?;
        let mut unfed = None;
        loop {
            let drawn = model.advance(Step {
                unfed,
                vocabulary: self.vocabulary,
                sampling: &self.sampling,
                history: ids,
                draw: Draw {
                    seed: self.seed,
                    position: ids.len(),
                },
                most: limit - ids.len(),
            })?;
            unfed = Some(
                *drawn
                    .last()
                    .ok_or_else(|| "no token was drawn".to_string())?,
            );
            for token in drawn {
                if self.stop_tokens.contains(&token) {
                    return Ok(StageEnd::StopToken);
                }
                ids.push(token);
                if let Some(marker) = self.marker {
                    // Every token adds at least one byte, so a marker that ends
                    // in the newest token starts within the last `marker.len()`.
                    let tail = &ids[ids.len().saturating_sub(marker.len())..];
                    if codec.decode(tail)?.contains(marker) {
                        return Ok(StageEnd::Marker);
                    }
                }
                if ids.len() >= limit {
                    return Ok(StageEnd::Length);
                }
            }
            before_evaluation(ids)?;
        }
    }
}

#[cfg(test)]
#[path = "stage_decode_tests.rs"]
mod tests;
