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

//! NVIDIA Nemotron 3.5 Decision 8B (`model_type: ministral3` with a
//! `NemotronForDecision` architecture or `auto_map` entry).
//!
//! A supervised finetune of Nemotron-Labs-Diffusion-8B, a Ministral 3
//! decoder stack run fully bidirectionally. Port of the checkpoint's
//! `modeling_nemotron_decision.NemotronForDecision` in its default
//! `state_sees_own_question` layout: every question is one read (state,
//! `state_end_token_id`, question, one trailing `readout_token_id`), the
//! final-normed hidden state at the readout runs through the untied
//! `lm_head` in the checkpoint dtype, the logits at the option codes are cast
//! to f32, divided by the type temperature and soft-maxed. The reads are
//! prepared by [`super::nemotron_decision_prompt`].
//!
//! The shared-state layouts (`state_sees_no_questions`,
//! `state_sees_all_questions`), `read_kwargs` and batching several reads into
//! one padded forward are not ported.

use std::path::Path;

use anyhow::{Context, Result, anyhow};
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::{Map, Value, json};

use super::cancellation_requested;
use super::nemotron_decision_prompt::{NemotronPrompter, Read};
use super::{
    Answer, DecisionError, DecisionMedia, DecisionModel, DecisionResult, DecisionUsage, MediaKind,
    Question, QuestionKind,
};
use crate::models::ministral3::Ministral3Model;

/// The architecture name the checkpoint declares.
const ARCHITECTURE: &str = "NemotronForDecision";
/// `config.json` `model_type` of the checkpoint.
const MODEL_TYPE: &str = "ministral3";
/// Backbone positions when `config.json` declares none.
const DEFAULT_MAX_POSITIONS: usize = 262_144;

const TYPES: &[QuestionKind] = &[
    QuestionKind::Choice,
    QuestionKind::Score,
    QuestionKind::Bool,
];

/// `model_type: ministral3` with `architectures[0]` or an `auto_map` value
/// ending in `NemotronForDecision`. The BF16 export carries both; the NVFP4
/// export has no `auto_map`, so the architecture alone must suffice.
pub(crate) fn is_nemotron_decision_config(config: &Value) -> bool {
    if config.get("model_type").and_then(Value::as_str) != Some(MODEL_TYPE) {
        return false;
    }
    let ends = |value: &Value| {
        value
            .as_str()
            .is_some_and(|name| name.ends_with(ARCHITECTURE))
    };
    let by_architecture = config
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|list| list.first())
        .is_some_and(ends);
    let by_auto_map = config
        .get("auto_map")
        .and_then(Value::as_object)
        .is_some_and(|map| map.values().any(ends));
    by_architecture || by_auto_map
}

/// The Nemotron 3.5 Decision scorer.
pub(crate) struct NemotronDecisionModel {
    model: Ministral3Model,
    prompter: NemotronPrompter,
}

// SAFETY: the decision worker and `mlxcel decide` both build the scorer and
// call `predict` on one thread (the worker runs its loader closure on its own
// thread), so the MLX handles inside never move between threads while in
// use. `DecisionModel` requires `Send` only so the boxed scorer can be
// returned from that loader.
unsafe impl Send for NemotronDecisionModel {}

impl NemotronDecisionModel {
    /// Load the checkpoint at `dir`: the decision sidecars first (cheap, and
    /// a missing one fails before the weights load), then the backbone.
    pub(crate) fn load(dir: &Path) -> Result<Self> {
        let config: Value = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|text| serde_json::from_str(&crate::models::sanitize_config_json(&text)).ok())
            .with_context(|| format!("{}: cannot read config.json", dir.display()))?;
        let max_positions = config
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(DEFAULT_MAX_POSITIONS);
        // The embedding and head rows: every id of a read must be below it.
        let vocab_size = config
            .get("vocab_size")
            .or_else(|| config.get("text_config")?.get("vocab_size"))
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .with_context(|| format!("{}: config.json has no vocab_size", dir.display()))?;
        let prompter = NemotronPrompter::load(dir, max_positions, vocab_size)?;
        let (model, _args) = Ministral3Model::load(dir)
            .map_err(|e| anyhow!("{}: Nemotron Decision backbone: {e}", dir.display()))?;
        Ok(Self { model, prompter })
    }

    /// The prepared reads of a request (tokenizer only, no forward).
    pub(crate) fn reads(
        &self,
        state: Option<&Value>,
        questions: &[(String, Question)],
    ) -> Result<Vec<Read>, DecisionError> {
        self.prompter.reads(state, questions)
    }

    /// The option probabilities of one read.
    fn score(&self, read: &Read) -> Result<Vec<f64>, DecisionError> {
        let failed = |what: &str| DecisionError::Internal(format!("nemotron_decision {what}"));
        let length = i32::try_from(read.ids.len()).map_err(|_| failed("read too long"))?;
        let ids: Vec<i32> = read
            .ids
            .iter()
            .map(|&id| i32::try_from(id))
            .collect::<Result<_, _>>()
            .map_err(|_| failed("token id out of range"))?;
        let input = mlxcel_core::from_slice_i32(&ids, &[1, length]);
        // One unpadded read: every key is real, every query sees all of them.
        let mask = mlxcel_core::from_slice_i32(&vec![1; ids.len()], &[1, length]);
        let hidden = self.model.forward_bidirectional_hidden(&input, &mask);
        let width = *mlxcel_core::array_shape(&hidden)
            .last()
            .ok_or_else(|| failed("hidden has no shape"))?;
        let flat = mlxcel_core::reshape(&hidden, &[length, width]);
        let last = mlxcel_core::from_slice_i32(&[length - 1], &[1]);
        let readout = mlxcel_core::reshape(&mlxcel_core::take(&flat, &last, 0), &[1, 1, width]);
        let logits = self.head(&readout);
        let codes: Vec<i32> = read
            .codes
            .iter()
            .map(|&id| i32::try_from(id))
            .collect::<Result<_, _>>()
            .map_err(|_| failed("code id out of range"))?;
        let count = i32::try_from(codes.len()).map_err(|_| failed("too many codes"))?;
        let code_ids = mlxcel_core::from_slice_i32(&codes, &[count]);
        // The head runs in the checkpoint dtype like the reference
        // (`lm_head(selected).float()`); the f32 cast follows the gather.
        let vocab = *mlxcel_core::array_shape(&logits)
            .last()
            .ok_or_else(|| failed("logits have no shape"))?;
        let row = mlxcel_core::reshape(&logits, &[vocab]);
        let selected = mlxcel_core::take(&row, &code_ids, 0);
        mlxcel_core::try_eval(&selected).map_err(|error| {
            DecisionError::Internal(format!("nemotron_decision forward: {error}"))
        })?;
        let logits = mlxcel_core::utils::array_to_vec_f32(&selected);
        Ok(softmax(&logits, read.temperature))
    }

    fn head(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        match &self.model.lm_head {
            Some(head) => head.forward(hidden),
            None => self.model.embed_tokens.as_linear(hidden),
        }
    }
}

/// `softmax(logits / temperature)` in f32 inputs, f64 accumulation.
pub(crate) fn softmax(logits: &[f32], temperature: f64) -> Vec<f64> {
    let scaled: Vec<f64> = logits
        .iter()
        .map(|&logit| f64::from(logit) / temperature)
        .collect();
    let max = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp: Vec<f64> = scaled.iter().map(|value| (value - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.iter().map(|value| value / sum).collect()
}

/// The reference's chance-normalized confidence (`Question.answer`):
/// `(p_best - 1/n) / (1 - 1/n)` for `choice`, one minus the expected
/// distance to the best level over the uniform distance for `score`.
pub(crate) fn system_one_confidence(kind: QuestionKind, probabilities: &[f64]) -> f64 {
    let n = probabilities.len();
    if n <= 1 {
        return 1.0;
    }
    let best = probabilities
        .iter()
        .enumerate()
        .fold(
            0,
            |best, (index, &p)| if p > probabilities[best] { index } else { best },
        );
    let nf = n as f64;
    match kind {
        QuestionKind::Score => {
            let distance: f64 = probabilities
                .iter()
                .enumerate()
                .map(|(level, p)| p * (level as f64 - best as f64).abs())
                .sum();
            let center = (nf - 1.0) / 2.0;
            let uniform: f64 = (0..n)
                .map(|level| (level as f64 - center).abs())
                .sum::<f64>()
                / nf;
            (1.0 - distance / uniform).max(0.0)
        }
        _ => ((probabilities[best] - 1.0 / nf) / (1.0 - 1.0 / nf)).max(0.0),
    }
}

/// The shared-contract answer of one question from its option probabilities.
pub(crate) fn answer(
    question: &Question,
    probabilities: Vec<f64>,
) -> Result<Answer, DecisionError> {
    let mut metadata = Map::new();
    match question.kind {
        QuestionKind::Bool => {
            let p_true = probabilities.get(1).copied().ok_or_else(|| {
                DecisionError::Internal("nemotron_decision: noul needs two options".into())
            })?;
            Ok(Answer::bool(p_true, metadata))
        }
        kind => {
            metadata.insert(
                "system_one_confidence".to_string(),
                json!(system_one_confidence(kind, &probabilities)),
            );
            if kind == QuestionKind::Score {
                Answer::score(question, probabilities, metadata)
            } else {
                Answer::choice(question, probabilities, metadata)
            }
        }
    }
}

impl DecisionModel for NemotronDecisionModel {
    fn decision_types(&self) -> &[QuestionKind] {
        TYPES
    }

    fn decision_media(&self) -> &[MediaKind] {
        &[]
    }

    fn predict(
        &mut self,
        state: Option<&Value>,
        questions: &[(String, Question)],
        _media: DecisionMedia,
    ) -> Result<DecisionResult, DecisionError> {
        let reads = self.reads(state, questions)?;
        let mut answers = Vec::with_capacity(questions.len());
        for ((name, question), read) in questions.iter().zip(&reads) {
            // Many sequential forwards: stop once the caller has timed out.
            if cancellation_requested() {
                return Err(DecisionError::Internal(
                    "nemotron_decision: request cancelled after the caller timed out".into(),
                ));
            }
            let probabilities = self.score(read)?;
            answers.push((name.clone(), answer(question, probabilities)?));
        }
        Ok(DecisionResult {
            answers,
            usage: DecisionUsage {
                input_tokens: reads.iter().map(|read| read.ids.len()).sum(),
            },
        })
    }
}
