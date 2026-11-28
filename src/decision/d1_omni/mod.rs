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

//! LiquidAI d1-omni (`model_type: d1_omni`, `LiquidAI/d1-omni-600M`).
//!
//! A decision model over text, images or audio. Port of mlx-vlm's
//! `mlx_vlm/models/d1_omni/`:
//!
//! - [`trunk`]: the bidirectional LFM2.5-Encoder layers over a media prefix
//!   then text, with the prefix block in the attention mask and the gated
//!   right conv tap at the last media position.
//! - the head is the shared marker head ([`crate::decision::marker_head`]):
//!   `type_emb[qtype]` on every text position, two pre-norm layers with the
//!   text padding as key mask, the scorer at the `<|mask|>` markers.
//! - [`prompt`]: the reserved-delimiter prompt and its option rendering.
//! - [`vision`]: LFM2-VL tiling with torchvision's uint8 resize, the SigLIP2
//!   tower and the projector. [`audio`]: Nemotron-H Nano Omni's front end
//!   and FastConformer, then d1-omni's adapter and residual.
//! - [`rows`]: the batch plan (longest first, a 16384-position budget),
//!   the calibration of text rows and the answers.
//!
//! A request carries images or audio, not both; the check is this model's
//! (upstream moved it out of the shared gate). Each question is one row,
//! the media prefix in front of its text; the image or audio encoders run
//! once per request, and so does the trunk over the prefix when the request
//! has several questions (the rows continue its state).

pub(crate) mod audio;
pub(crate) mod prompt;
pub(crate) mod rows;
pub(crate) mod trunk;
pub(crate) mod vision;

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::{Map, Value};

use self::audio::{Audio, sanitize_audio};
use self::prompt::{D1OmniTokenizer, Prefix, check_question, encode_row, serialize_state};
use self::trunk::{Trunk, trunk_args};
use self::vision::{Vision, check_image};
use super::head_layers::Weights;
use super::laya_sequence::qtype;
use super::marker_head::{
    DecisionHead, MarkerBatch, MarkerScorer, add_type_embedding, sanitize_marker_head,
};
use super::{
    DecisionError, DecisionMedia, DecisionModel, DecisionResult, DecisionUsage, MediaKind,
    Question, QuestionKind,
};
use crate::embeddings::loader::{quantization_params, read_embedding_config};

/// `config.json` `model_type` the loader detects.
pub(crate) const D1_OMNI_MODEL_TYPE: &str = "d1_omni";

const D1_OMNI_TYPES: &[QuestionKind] = &[
    QuestionKind::Choice,
    QuestionKind::Score,
    QuestionKind::Bool,
];
const D1_OMNI_MEDIA: &[MediaKind] = &[MediaKind::Image, MediaKind::Audio];

/// The exclusivity refusal, worded as upstream's.
pub(crate) const MEDIA_EXCLUSIVE: &str = "a request carries images or audio, not both";

/// Most trunk positions one request may score, summed over its rows (the
/// media prefix counted once per question): Laya's and Decider-2b's bound.
/// Upstream has none; without it a body of many short questions would
/// become an unbounded amount of work on the decision worker.
pub(crate) const MAX_REQUEST_TOKENS: usize = super::laya::MAX_REQUEST_TOKENS;

fn internal(error: impl std::fmt::Display) -> DecisionError {
    DecisionError::Internal(format!("d1-omni: {error}"))
}

fn invalid(message: impl Into<String>) -> DecisionError {
    DecisionError::InvalidInput(message.into())
}

/// The parsed `config.json` lengths and calibration.
#[derive(Debug, Clone)]
pub(crate) struct D1OmniConfig {
    pub(crate) max_length: usize,
    pub(crate) image_text_length: usize,
    pub(crate) audio_text_length: usize,
    pub(crate) head_layers: usize,
    pub(crate) temperatures: Map<String, Value>,
}

impl D1OmniConfig {
    pub(crate) fn from_config(config: &Value) -> Self {
        let get = |key: &str, default: usize| {
            config
                .get(key)
                .and_then(Value::as_u64)
                .map_or(default, |value| value as usize)
        };
        Self {
            max_length: get("max_length", 16_384),
            image_text_length: get("image_text_length", 896),
            audio_text_length: get("audio_text_length", 15_360),
            head_layers: get("head_layers", 2),
            temperatures: config
                .get("temperatures")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default(),
        }
    }

    /// The text budget after `prefix` positions of `kind` media, refusing
    /// media that leave fewer than 64 positions.
    pub(crate) fn text_length(&self, kind: Prefix, prefix: usize) -> Result<usize, DecisionError> {
        let trained = match kind {
            Prefix::Text => self.max_length,
            Prefix::Images => self.image_text_length,
            Prefix::Audio => self.audio_text_length,
        };
        let length = trained.min(self.max_length.saturating_sub(prefix));
        if length < 64 {
            return Err(invalid(format!(
                "the media take {prefix} of the {} positions; send fewer images",
                self.max_length
            )));
        }
        Ok(length)
    }
}

/// The head tensors of an MLX quantized conversion as plain weights: the
/// marker head (`head.head.*`) reads float linears, so each quantized
/// `{weight, scales, biases}` triple is dequantized once at load. `head.type_emb`
/// and `head.scorer` are never quantized upstream.
///
/// Each triple loads through [`UnifiedLinear`], which reconciles the declared
/// `group_size` / `bits` with the stored shapes and refuses a plane that
/// matches no packing, so a malformed checkpoint fails here naming the
/// tensor instead of aborting inside MLX's `dequantize` (a C++ exception
/// cannot cross the FFI).
fn dequantize_head(head: WeightMap, group_size: i32, bits: i32) -> Result<WeightMap> {
    let quantized: Vec<String> = head
        .keys()
        .filter_map(|key| key.strip_suffix(".scales").map(str::to_string))
        .collect();
    let mut head = head;
    for prefix in quantized {
        if !head.contains_key(&format!("{prefix}.weight")) {
            bail!("d1-omni head tensor `{prefix}.weight` is missing");
        }
        let dense = UnifiedLinear::from_weights(&head, &prefix, group_size, bits)
            .map_err(|error| anyhow!("d1-omni head `{prefix}`: {error}"))?
            .dequantized_weight();
        head.remove(&format!("{prefix}.scales"));
        head.remove(&format!("{prefix}.biases"));
        head.insert(format!("{prefix}.weight"), dense);
    }
    Ok(head)
}

/// Upstream `sanitize` plus the split into the trunk (`encoder.` stripped),
/// the head and the media towers.
pub(crate) fn split_weights(raw: WeightMap) -> Result<(WeightMap, WeightMap, WeightMap)> {
    let mut encoder = WeightMap::new();
    let mut head = WeightMap::new();
    let mut media = WeightMap::new();
    for (key, value) in sanitize_audio(raw) {
        if key.ends_with("num_batches_tracked") || key.ends_with("position_ids") {
            continue;
        }
        if let Some(rest) = key.strip_prefix("encoder.") {
            encoder.insert(rest.to_string(), value);
        } else if key.starts_with("head.") {
            head.insert(key, value);
        } else {
            media.insert(
                key.replace("vision.tower.vision_model.", "vision.tower."),
                value,
            );
        }
    }
    let head = sanitize_marker_head(head, &["head.scorer"], "d1-omni")?;
    Ok((encoder, head, media))
}

/// The loaded d1-omni scorer.
pub(crate) struct D1OmniModel {
    config: D1OmniConfig,
    trunk: Trunk,
    type_emb: UniquePtr<MlxArray>,
    head: DecisionHead,
    scorer: MarkerScorer,
    vision: Vision,
    audio: Audio,
    tokenizer: D1OmniTokenizer,
    /// Padded positions per forward, [`rows::TOKEN_BUDGET`] outside tests.
    token_budget: usize,
}

// SAFETY: as for the other decision scorers, the worker and `mlxcel decide`
// build and call the model on one thread; `Send` only lets the boxed scorer
// leave the loader closure.
unsafe impl Send for D1OmniModel {}

impl D1OmniModel {
    /// Load the checkpoint at `model_dir` (f32, f16 or MLX 8-bit).
    pub(crate) fn load(model_dir: &Path) -> Result<Self> {
        let config = read_embedding_config(model_dir)?;
        let d1 = D1OmniConfig::from_config(&config);
        let quantization = quantization_params(&config);
        let (group_size, bits) = quantization.map_or((64, 8), |q| (q.group_size, q.bits));
        let text_config = config.get("text_config").cloned().unwrap_or(Value::Null);
        let args = trunk_args(&text_config, quantization)?;
        let width = args.hidden_size;
        let raw = mlxcel_core::weights::load_weights_from_dir(model_dir)
            .map_err(|error| anyhow!("loading the d1-omni weights: {error}"))?;
        let (encoder, head, media) = split_weights(raw)?;
        let head = dequantize_head(head, group_size, bits)?;
        let trunk = Trunk::from_weights(args, encoder)?;
        let w = Weights {
            map: &head,
            family: "d1-omni",
        };
        let type_emb = w.tensor("head.type_emb.weight")?;
        if mlxcel_core::array_shape(&type_emb) != [3, width as i32] {
            bail!(
                "d1-omni head.type_emb.weight has shape {:?}, expected [3, {width}]",
                mlxcel_core::array_shape(&type_emb)
            );
        }
        let head_layers =
            DecisionHead::from_weights(&w, "head.head.layers", d1.head_layers, width)?;
        let scorer = MarkerScorer::from_weights(&w, "head.scorer.layers", width)?;
        let empty = Value::Object(Map::new());
        let vision = Vision::from_weights(
            &media,
            config.get("vision_config").unwrap_or(&empty),
            group_size,
            bits,
        )?;
        let audio = Audio::from_weights(
            &media,
            config.get("audio_config").unwrap_or(&empty),
            group_size,
            bits,
        )?;
        let tokenizer = D1OmniTokenizer::load(model_dir).with_context(|| {
            format!("loading the d1-omni tokenizer from {}", model_dir.display())
        })?;
        Ok(Self {
            config: d1,
            trunk,
            type_emb,
            head: head_layers,
            scorer,
            vision,
            audio,
            tokenizer,
            token_budget: rows::TOKEN_BUDGET,
        })
    }

    /// Run requests in forwards of at most `tokens` padded positions.
    #[cfg(test)]
    pub(crate) fn with_token_budget(mut self, tokens: usize) -> Self {
        self.token_budget = tokens;
        self
    }

    /// The kind of a request's media and the prefix positions it takes,
    /// after the exclusivity and length checks, without running a tower:
    /// [`Self::distributions`] tokenizes every row and applies
    /// [`MAX_REQUEST_TOKENS`] before any GPU work.
    fn media_plan(&self, media: &DecisionMedia) -> Result<(Prefix, usize), DecisionError> {
        if !media.images.is_empty() && media.audio.is_some() {
            return Err(invalid(MEDIA_EXCLUSIVE));
        }
        if !media.images.is_empty() {
            let mut positions = 0usize;
            for (index, image) in media.images.iter().enumerate() {
                let tokens = check_image(image.width() as usize, image.height() as usize)
                    .map_err(|error| invalid(format!("images[{index}]: {error}")))?;
                positions = positions.saturating_add(tokens);
            }
            self.config.text_length(Prefix::Images, positions)?;
            return Ok((Prefix::Images, positions));
        }
        if let Some(samples) = &media.audio {
            let positions = self.audio.prefix_length(samples.len());
            self.config.text_length(Prefix::Audio, positions)?;
            return Ok((Prefix::Audio, positions));
        }
        Ok((Prefix::Text, 0))
    }

    /// The `[P, D]` media prefix of a planned request (`None` for text),
    /// refusing a tower output whose length differs from the plan.
    fn media_prefix(
        &self,
        media: &DecisionMedia,
        kind: Prefix,
        planned: usize,
    ) -> Result<Option<UniquePtr<MlxArray>>, DecisionError> {
        let prefix = match kind {
            Prefix::Text => return Ok(None),
            Prefix::Images => self
                .vision
                .forward(&media.images)
                .ok_or_else(|| invalid("empty image"))?,
            Prefix::Audio => {
                let samples = media.audio.as_deref().unwrap_or_default();
                self.audio.forward(samples)?
            }
        };
        let length = mlxcel_core::array_shape(&prefix)[0] as usize;
        if length != planned {
            return Err(internal(format!(
                "the media prefix has {length} positions, planned {planned}"
            )));
        }
        Ok(Some(prefix))
    }

    /// Marker logits `[B * M]` (row-major) for one batch from the trunk's
    /// text hidden states.
    fn head_logits(
        &self,
        text: &MlxArray,
        batch: &MarkerBatch,
        qtypes: &[i32],
    ) -> Result<Vec<f32>, DecisionError> {
        let hidden = add_type_embedding(text, &self.type_emb, qtypes);
        let mask = batch.key_padding_mask(self.trunk.dtype());
        let hidden = self.head.forward(&hidden, &mask);
        let logits = self
            .scorer
            .forward(&batch.gather_markers(&hidden), &batch.valid);
        mlxcel_core::try_eval(&logits).map_err(|error| internal(format!("forward: {error}")))?;
        Ok(mlxcel_core::utils::array_to_vec_f32(&logits))
    }
}

impl DecisionModel for D1OmniModel {
    fn decision_types(&self) -> &[QuestionKind] {
        D1_OMNI_TYPES
    }

    fn decision_media(&self) -> &[MediaKind] {
        D1_OMNI_MEDIA
    }

    fn predict(
        &mut self,
        state: Option<&Value>,
        questions: &[(String, Question)],
        media: DecisionMedia,
    ) -> Result<DecisionResult, DecisionError> {
        let (distributions, input_tokens) = self.distributions(state, questions, &media)?;
        let mut answers = Vec::with_capacity(questions.len());
        for ((name, question), p) in questions.iter().zip(&distributions) {
            answers.push((name.clone(), rows::answer(question, p)?));
        }
        Ok(DecisionResult {
            answers,
            usage: DecisionUsage { input_tokens },
        })
    }
}

impl D1OmniModel {
    /// `probabilities`: each question's distribution over its options in
    /// option order (`[false, true]` for a bool), and the trunk positions
    /// read (every row counts the media prefix again).
    pub(crate) fn distributions(
        &self,
        state: Option<&Value>,
        questions: &[(String, Question)],
        media: &DecisionMedia,
    ) -> Result<(Vec<Vec<f64>>, usize), DecisionError> {
        for (_, question) in questions {
            check_question(question)?;
        }
        let (kind, positions) = self.media_plan(media)?;
        let max_len = self.config.text_length(kind, positions)?;
        // An audio request's null state reads as `{}`, as audio was trained;
        // any other null state as the empty string.
        let state = match (state, kind) {
            (Some(value), _) => serialize_state(value),
            (None, Prefix::Audio) => "{}".to_string(),
            (None, _) => String::new(),
        };
        let state = self.tokenizer.encode(&state)?;
        let mut rows = Vec::with_capacity(questions.len());
        let mut total = 0usize;
        for (_, question) in questions {
            let row = encode_row(&self.tokenizer, &state, question, max_len, kind)?;
            total = total.saturating_add(positions + row.0.len());
            if total > MAX_REQUEST_TOKENS {
                return Err(invalid(format!(
                    "The questions need more than {MAX_REQUEST_TOKENS} input tokens in total; \
                     send fewer questions or a shorter state"
                )));
            }
            rows.push(row);
        }
        let prefix = self.media_prefix(media, kind, positions)?;
        let lengths: Vec<usize> = rows.iter().map(|(ids, _)| positions + ids.len()).collect();
        // Upstream `_run`: the questions of one media request share its
        // prefix, which then runs once and each batch runs only the text
        // after it; a lone question runs with its prefix.
        let shared = match prefix.as_deref() {
            Some(prefix) if rows.len() > 1 => {
                Some(self.trunk.prefix_state(prefix).map_err(internal)?)
            }
            _ => None,
        };
        let widths: Vec<usize> = if shared.is_some() {
            rows.iter().map(|(ids, _)| ids.len()).collect()
        } else {
            lengths.clone()
        };
        let calibrate = kind == Prefix::Text;
        let mut out: Vec<Option<Vec<f64>>> = vec![None; rows.len()];
        for batch_rows in rows::batches(&lengths, &widths, self.token_budget) {
            let chunk: Vec<(Vec<u32>, Vec<usize>)> =
                batch_rows.iter().map(|&i| rows[i].clone()).collect();
            let batch = MarkerBatch::pad(&chunk, 0).map_err(internal)?;
            let qtypes: Vec<i32> = batch_rows
                .iter()
                .map(|&i| qtype(questions[i].1.kind))
                .collect();
            let text = match &shared {
                Some(state) => self.trunk.text_hidden_after(state, &batch),
                None => self.trunk.text_hidden(prefix.as_deref(), &batch),
            }
            .map_err(internal)?;
            let logits = self.head_logits(&text, &batch, &qtypes)?;
            for (row, &index) in batch_rows.iter().enumerate() {
                let start = row * batch.options;
                let values = logits
                    .get(start..start + batch.options)
                    .ok_or_else(|| internal("the head returned too few logits"))?;
                out[index] = Some(rows::probabilities(
                    values,
                    &questions[index].1,
                    calibrate,
                    &self.config.temperatures,
                )?);
            }
        }
        let distributions = out
            .into_iter()
            .map(|p| p.ok_or_else(|| internal("a question was not scored")))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((distributions, lengths.iter().sum()))
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
pub(crate) mod mod_tests;

#[cfg(test)]
#[path = "parity_tests.rs"]
mod parity_tests;
