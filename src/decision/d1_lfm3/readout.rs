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
// Adapted from the System One code shipped with the LiquidAI d1 checkpoints
// (LFM Open License v1.0) and mlx-vlm's d1_lfm3_vl/d1.py. See NOTICE.

//! Reading the answer slot.
//!
//! Only the option rows of the tied head are computed: the hidden state at
//! the slot, multiplied by the input-embedding rows of that question's option
//! tokens in the checkpoint dtype and read as float32, as upstream does. Each
//! option scores its best form, the scores are divided by the checkpoint's
//! bucket temperature, and a softmax gives the probabilities.

use std::collections::HashMap;

use mlxcel_core::MlxArray;
use serde_json::{Map, json};

use super::super::{Answer, DecisionError, Question, QuestionKind};
use super::calibration::Calibration;
use crate::models::lfm3::Lfm3Model;

fn internal(message: impl Into<String>) -> DecisionError {
    DecisionError::Internal(message.into())
}

fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

fn argmax(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .fold(0, |best, (i, v)| if *v > values[best] { i } else { best })
}

/// Option probabilities from one slot's hidden state and the question's
/// option-token groups.
///
/// `hidden` is the final-norm hidden states `[1, L, H]`; `slot` is the
/// question's answer position; `groups` holds the token ids of each option's
/// forms (`yes` forms, a level digit, or a choice code and its space-prefixed
/// form). Each option takes its best form, then calibration and softmax.
#[allow(clippy::too_many_arguments)]
pub(crate) fn option_probabilities(
    text: &Lfm3Model,
    hidden: &MlxArray,
    slot: usize,
    groups: &[Vec<u32>],
    question: &Question,
    calibration: &Calibration,
    vocab_size: usize,
) -> Result<Vec<f64>, DecisionError> {
    let shape = mlxcel_core::array_shape(hidden);
    if shape.len() != 3 || shape[0] != 1 {
        return Err(internal(format!(
            "the decision hidden state must be [1, L, H], got {shape:?}"
        )));
    }
    let (length, dim) = (shape[1], shape[2]);
    if slot >= length as usize {
        return Err(internal(format!(
            "answer slot {slot} is outside a {length}-token row"
        )));
    }
    if groups.is_empty() {
        return Err(internal("a question has no options to read"));
    }

    let mut tokens: Vec<u32> = Vec::new();
    let mut position: HashMap<u32, usize> = HashMap::new();
    for group in groups {
        if group.is_empty() {
            return Err(internal("an option has no token forms"));
        }
        for &id in group {
            position.entry(id).or_insert_with(|| {
                tokens.push(id);
                tokens.len() - 1
            });
        }
    }
    if let Some(&id) = tokens.iter().find(|&&id| id as usize >= vocab_size) {
        return Err(internal(format!(
            "answer token {id} is outside the {vocab_size}-entry vocabulary"
        )));
    }

    let flat = mlxcel_core::reshape(hidden, &[length, dim]);
    let index = mlxcel_core::from_slice_i32(&[slot as i32], &[1]);
    let picked = mlxcel_core::take(&flat, &index, 0);
    let ids: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
    let ids = mlxcel_core::from_slice_i32(&ids, &[ids.len() as i32]);
    let embed = text.token_embeddings(&ids);
    let embed = mlxcel_core::transpose_axes(&embed, &[1, 0]);
    // As upstream: the matmul runs in the checkpoint dtype and its result is
    // read in float32.
    let logits = mlxcel_core::astype(
        &mlxcel_core::matmul(&picked, &embed),
        mlxcel_core::dtype::FLOAT32,
    );
    let values = mlxcel_core::utils::array_to_vec_f32(&logits);
    if values.len() != tokens.len() {
        return Err(internal(format!(
            "the option head returned {} logits for {} tokens",
            values.len(),
            tokens.len()
        )));
    }

    let scores: Vec<f64> = groups
        .iter()
        .map(|group| {
            let best = group
                .iter()
                .map(|id| values[position[id]])
                .fold(f32::NEG_INFINITY, f32::max);
            f64::from(best)
        })
        .collect();
    Ok(probabilities(&scores, question, calibration))
}

/// Softmax over option scores after the question's calibration temperature.
pub(crate) fn probabilities(
    scores: &[f64],
    question: &Question,
    calibration: &Calibration,
) -> Vec<f64> {
    let adjusted = calibration.apply(question, scores);
    let max = adjusted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = adjusted.iter().map(|score| (score - max).exp()).collect();
    let total: f64 = exps.iter().sum();
    exps.into_iter().map(|value| value / total).collect()
}

/// The answer for one question from its option probabilities, rounded to four
/// places as upstream's `decision_answer` does (the expected score level is
/// computed from the unrounded probabilities, then rounded).
pub(crate) fn answer_for(question: &Question, p: &[f64]) -> Result<Answer, DecisionError> {
    match question.kind {
        QuestionKind::Bool => Ok(Answer::bool(round4(p[0]), Map::new())),
        QuestionKind::Choice => {
            let best = argmax(p);
            let mut metadata = Map::new();
            metadata.insert("confidence".to_string(), json!(round4(p[best])));
            let mut answer =
                Answer::choice(question, p.iter().copied().map(round4).collect(), metadata)?;
            if let Answer::Choice { value, .. } = &mut answer {
                value.clone_from(&question.labels()[best].name);
            }
            Ok(answer)
        }
        QuestionKind::Score => {
            let mut metadata = Map::new();
            metadata.insert("confidence".to_string(), json!(round4(p[argmax(p)])));
            let mut answer = Answer::score(question, p.to_vec(), metadata)?;
            if let Answer::Score {
                value,
                probabilities,
                ..
            } = &mut answer
            {
                *value = round4(*value);
                probabilities.iter_mut().for_each(|v| *v = round4(*v));
            }
            Ok(answer)
        }
        other => Err(internal(format!(
            "d1 on LFM3 does not answer {}",
            other.as_str()
        ))),
    }
}

#[cfg(test)]
#[path = "readout_tests.rs"]
mod tests;
