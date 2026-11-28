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

//! The batch plan, calibration and answers of mlx-vlm's
//! `mlx_vlm/models/d1_omni/d1_omni.py` (`_batches`, `_forward`, `_answer`).

use serde_json::{Map, Value, json};

use super::prompt::{option_count, temperature_key};
use crate::decision::decider2_rows::{calibrated_softmax, round_to};
use crate::decision::laya_sequence::{render_criterion, type_token};
use crate::decision::{Answer, DecisionError, Question, QuestionKind};

/// Upstream's `token_budget`: the most padded positions (`rows * longest`,
/// media prefix included) one forward holds.
pub(crate) const TOKEN_BUDGET: usize = 16_384;

/// `_batches`: the row indices in batches, longest first. A batch grows
/// while `(size + 1) * longest <= budget` and the next row's width is at
/// least half the longest row's; a row over the budget runs alone.
/// `lengths` are the full row lengths (prefix plus text) and set the order
/// and the budget; `widths` are what the rows run (`lengths` again, or the
/// text lengths when the rows continue a shared media prefix). Ties keep
/// request order, as Python's stable `sorted(..., reverse=True)` does.
pub(crate) fn batches(lengths: &[usize], widths: &[usize], budget: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by(|&a, &b| lengths[b].cmp(&lengths[a]));
    let mut out = Vec::new();
    let mut rest = order.as_slice();
    while let Some(&first) = rest.first() {
        let longest = lengths[first];
        let mut size = 1;
        while size < rest.len()
            && (size + 1).saturating_mul(longest) <= budget
            && 2 * widths[rest[size]] >= widths[first]
        {
            size += 1;
        }
        out.push(rest[..size].to_vec());
        rest = &rest[size..];
    }
    out
}

/// The temperature a text row's logits are divided by:
/// `temperatures["{type}:{bucket}"]`, else `temperatures[type]`, else 1.0.
/// Not clamped (unlike Laya's), as upstream.
pub(crate) fn temperature(temperatures: &Map<String, Value>, question: &Question) -> f32 {
    temperatures
        .get(&temperature_key(question))
        .or_else(|| temperatures.get(type_token(question.kind)))
        .and_then(Value::as_f64)
        .map_or(1.0, |value| value as f32)
}

/// One row's option distribution from its marker logits: the first
/// `option_count` logits, divided by the temperature when `calibrate`
/// (text rows only), softmaxed in f32.
pub(crate) fn probabilities(
    logits: &[f32],
    question: &Question,
    calibrate: bool,
    temperatures: &Map<String, Value>,
) -> Result<Vec<f64>, DecisionError> {
    let count = option_count(question);
    let values = logits.get(..count).ok_or_else(|| {
        DecisionError::Internal("d1-omni: the head returned too few logits".into())
    })?;
    let t = if calibrate {
        temperature(temperatures, question)
    } else {
        1.0
    };
    Ok(calibrated_softmax(values, t))
}

/// `_answer`: one question's answer from its distribution in option order.
pub(crate) fn answer(question: &Question, p: &[f64]) -> Result<Answer, DecisionError> {
    let round4 = |value: f64| round_to(value, 4);
    if question.kind == QuestionKind::Bool {
        let probability = p
            .get(1)
            .copied()
            .ok_or_else(|| DecisionError::Internal("d1-omni: a bool needs two options".into()))?;
        return Ok(Answer::bool(round4(probability), Map::new()));
    }
    // `max(range(len(probs)), key=probs.__getitem__)`: the first maximum.
    let best = p.iter().enumerate().fold(
        0,
        |best, (index, value)| if *value > p[best] { index } else { best },
    );
    let mut metadata = Map::new();
    metadata.insert("confidence".to_string(), json!(round4(p[best])));
    let rounded: Vec<f64> = p.iter().copied().map(round4).collect();
    if question.kind == QuestionKind::Score {
        let legend: Map<String, Value> = question
            .raw
            .get("criteria")
            .and_then(Value::as_array)
            .map(|levels| {
                levels
                    .iter()
                    .enumerate()
                    .map(|(index, level)| (index.to_string(), json!(render_criterion(level))))
                    .collect()
            })
            .unwrap_or_default();
        metadata.insert("legend".to_string(), Value::Object(legend));
        let expected: f64 = p
            .iter()
            .enumerate()
            .map(|(index, value)| index as f64 * value)
            .sum();
        let mut answer = Answer::score(question, rounded, metadata)?;
        if let Answer::Score { value, .. } = &mut answer {
            *value = round4(expected);
        }
        return Ok(answer);
    }
    let mut answer = Answer::choice(question, rounded, metadata)?;
    if let Answer::Choice { value, .. } = &mut answer {
        value.clone_from(&question.labels()[best].name);
    }
    Ok(answer)
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
