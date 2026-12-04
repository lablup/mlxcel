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
// (LFM Open License v1.0) and mlx-vlm's d1_lfm3_vl. See NOTICE.

//! LiquidAI d1 on LFM3: `LiquidAI/d1-2B` and `LiquidAI/d1-Omni-2B`.
//!
//! d1 answers named questions about a state in one forward pass per group of
//! questions and reads probabilities at answer slots; nothing is decoded.
//! This port reuses the LFM3-VL and LFM3-Omni stacks of `#3208` / `#3216`:
//! the text backbone, the vision tower and projector, the audio encoder and
//! projector, and the image/audio processors. The module adds the Set System
//! One prompt, packing, the set-attention mask and the option readout.
//!
//! Ported from mlx-vlm's `mlx_vlm/models/d1_lfm3_vl` (merge `29e033ae`):
//! - [`config`]: the `d1_*` keys.
//! - [`prompt`]: the ChatML prompt, option codes and single-token aliases.
//! - [`pack`]: `pack_set` and the full-attention set mask.
//! - [`readout`]: option logits from the tied head and the shared answers.
//! - [`calibration`]: the bucket temperatures of `calibration.json`.
//! - [`media`]: the tokenizer, picture cap, and picture/audio encoders.
//!
//! Scope: `choice`, `score` and `bool` over pictures (both checkpoints) and
//! audio (Omni only). Multiple choice, the typed reads, estimates, boxes,
//! video and spoken questions are out of scope and refused.

pub(crate) mod calibration;
pub(crate) mod config;
pub(crate) mod media;
pub(crate) mod pack;
pub(crate) mod prompt;
pub(crate) mod readout;

use std::path::Path;

use anyhow::{Context, Result, bail};
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::Value;

use self::calibration::Calibration;
use self::config::D1Config;
use self::media::{D1Tokenizer, MediaFeatures, MediaSource};
use self::pack::pack_set;
use self::prompt::{as_question, prefix_text, question_header, readout_ids, suffix_text};
use self::readout::{answer_for, option_probabilities};
use super::{
    DecisionError, DecisionMedia, DecisionModel, DecisionResult, DecisionUsage, MediaKind,
    Question, QuestionKind,
};
use crate::LoadedModel;
use crate::audio::lfm3_audio::Lfm3AudioModel;
use crate::embeddings::loader::read_embedding_config;
use crate::models::Lfm3OmniModel;
use crate::models::lfm3::Lfm3Model;
use crate::vision::Lfm3VlModel;

/// The question types both checkpoints answer.
const D1_TYPES: &[QuestionKind] = &[
    QuestionKind::Choice,
    QuestionKind::Score,
    QuestionKind::Bool,
];
/// Media of `LiquidAI/d1-2B`.
const D1_MEDIA_VL: &[MediaKind] = &[MediaKind::Image];
/// Media of `LiquidAI/d1-Omni-2B`.
const D1_MEDIA_OMNI: &[MediaKind] = &[MediaKind::Image, MediaKind::Audio];

/// Whether a checkpoint declares the `D1Model` decision architecture.
///
/// Detection accepts either the `architectures` entry or
/// `auto_map.AutoModel`, as the checkpoint families use either.
pub(crate) fn is_d1_config(config: &Value) -> bool {
    crate::loading::is_lfm3_d1_config(config)
}

fn internal(message: impl std::fmt::Display) -> DecisionError {
    DecisionError::Internal(format!("d1 on LFM3: {message}"))
}

fn invalid(message: impl Into<String>) -> DecisionError {
    DecisionError::InvalidInput(message.into())
}

/// One d1 scorer's shared engine: text backbone, tokenizer, config,
/// calibration and media encoders.
struct D1Engine {
    text: Lfm3Model,
    tokenizer: D1Tokenizer,
    config: D1Config,
    calibration: Calibration,
    max_pixels: u64,
    vocab_size: usize,
    media: MediaSource,
}

// SAFETY: `DecisionModel` is `Send` so the boxed scorer can leave the loader
// closure, but the engine is never shared: the server's decision worker loads
// it on its own thread and only that thread calls it, and `mlxcel decide`
// loads and calls it on the main thread. No MLX handle it owns crosses a
// thread.
unsafe impl Send for D1Engine {}

impl D1Engine {
    fn merge(
        &self,
        embeds: &MlxArray,
        ids: &[i32],
        part: &MediaFeatures,
    ) -> Result<UniquePtr<MlxArray>, DecisionError> {
        let placeholders = ids.iter().filter(|&&id| id == part.token_id).count();
        let rows = mlxcel_core::array_shape(&part.features)
            .first()
            .copied()
            .unwrap_or(0) as usize;
        if placeholders != rows {
            return Err(internal(format!(
                "{} placeholders ({placeholders}) and features ({rows}) do not match",
                match part.kind {
                    MediaKind::Image => "image",
                    MediaKind::Audio => "audio",
                    _ => "media",
                }
            )));
        }
        let ids_array = ids_array(ids);
        match part.kind {
            MediaKind::Image => Ok(crate::vision::merge::merge_llava(
                part.token_id,
                &part.features,
                embeds,
                &ids_array,
            )
            .inputs_embeds),
            MediaKind::Audio => crate::audio::lfm3_audio::prompt::merge_speech(
                embeds,
                &ids_array,
                Some(&part.features),
                part.token_id,
            )
            .map_err(internal),
            _ => Err(internal("this model does not support the media kind")),
        }
    }

    fn predict(
        &self,
        state: Option<&Value>,
        questions: &[(String, Question)],
        media: DecisionMedia,
    ) -> Result<DecisionResult, DecisionError> {
        for (_, question) in questions {
            if question.kind == QuestionKind::Choice
                && question.raw.get("multiple").and_then(Value::as_bool) == Some(true)
            {
                return Err(invalid(
                    "d1 multiple-choice questions are not supported yet",
                ));
            }
        }
        let normalized = questions
            .iter()
            .map(|(_, question)| as_question(question))
            .collect::<Result<Vec<_>, _>>()?;
        let scheme = self.config.codes;
        let readouts = normalized
            .iter()
            .map(|question| readout_ids(&self.tokenizer, question, scheme))
            .collect::<Result<Vec<_>, _>>()?;
        let (markup, parts) = self.media.encode(
            &self.text,
            &media.images,
            media.audio.as_deref(),
            self.max_pixels,
        )?;
        let prefix = prefix_text(&self.tokenizer, state, &self.tokenizer.bos, &markup);
        let suffixes = normalized
            .iter()
            .map(|question| suffix_text(&self.tokenizer, question, scheme))
            .collect::<Result<Vec<_>, _>>()?;
        let header = question_header(state);

        let mut answers = Vec::with_capacity(questions.len());
        let mut input_tokens = 0usize;
        for (chunk_index, chunk) in suffixes.chunks(self.config.set_size).enumerate() {
            let row = pack_set(&self.tokenizer, &prefix, chunk, header)?;
            input_tokens = input_tokens.saturating_add(row.ids.len());
            let ids = ids_array(&row.ids);
            let mut embeds = self.text.input_embeddings(&ids);
            for part in &parts {
                embeds = self.merge(&embeds, &row.ids, part)?;
            }
            let hidden = self
                .text
                .forward_hidden_with_layer_masks(&embeds, &row.layer_masks());
            let base = chunk_index * self.config.set_size;
            for (local, groups) in readouts[base..base + chunk.len()].iter().enumerate() {
                let (name, asked) = &questions[base + local];
                let p = option_probabilities(
                    &self.text,
                    &hidden,
                    row.slots[local],
                    groups,
                    asked,
                    &self.calibration,
                    self.vocab_size,
                )?;
                answers.push((name.clone(), answer_for(asked, &p)?));
            }
        }
        Ok(DecisionResult {
            answers,
            usage: DecisionUsage { input_tokens },
        })
    }
}

fn ids_array(ids: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32])
}

fn vocab_size(config: &Value) -> usize {
    config
        .get("text_config")
        .and_then(|text| text.get("vocab_size"))
        .or_else(|| config.get("vocab_size"))
        .and_then(Value::as_u64)
        .and_then(|size| usize::try_from(size).ok())
        .unwrap_or(usize::MAX)
}

fn load_common(model_dir: &Path) -> Result<(Value, D1Config, Calibration, D1Tokenizer)> {
    let config = read_embedding_config(model_dir)?;
    let parsed = D1Config::from_config(&config).map_err(anyhow::Error::msg)?;
    let calibration = Calibration::load(model_dir).map_err(anyhow::Error::msg)?;
    let tokenizer = D1Tokenizer::load(model_dir)?;
    Ok((config, parsed, calibration, tokenizer))
}

/// `LiquidAI/d1-2B`: LFM3-VL with the System One readout.
pub(crate) struct D1Lfm3VlDecisionModel {
    engine: D1Engine,
}

impl D1Lfm3VlDecisionModel {
    pub(crate) fn load(model_dir: &Path) -> Result<Self> {
        let (config, parsed, calibration, tokenizer) = load_common(model_dir)?;
        let max_pixels = parsed.vision_max_pixels();
        let vocab_size = vocab_size(&config);
        let loaded = crate::loading::load_lfm3_vl_decision(model_dir)
            .with_context(|| format!("failed to load {} as LFM3-VL", model_dir.display()))?;
        let LoadedModel::Lfm3VL(vlm) = loaded else {
            bail!("{} did not load as an LFM3-VL stack", model_dir.display());
        };
        let Lfm3VlModel {
            text_model,
            vision_tower,
            projector,
            processor,
            image_token_id,
            spatial_merge_size,
            ..
        } = vlm;
        Ok(Self {
            engine: D1Engine {
                text: text_model,
                tokenizer,
                config: parsed,
                calibration,
                max_pixels,
                vocab_size,
                media: MediaSource::Vl {
                    vision: vision_tower,
                    projector,
                    processor,
                    image_token_id,
                    merge_size: spatial_merge_size,
                },
            },
        })
    }
}

impl DecisionModel for D1Lfm3VlDecisionModel {
    fn decision_types(&self) -> &[QuestionKind] {
        D1_TYPES
    }

    fn decision_media(&self) -> &[MediaKind] {
        D1_MEDIA_VL
    }

    fn predict(
        &mut self,
        state: Option<&Value>,
        questions: &[(String, Question)],
        media: DecisionMedia,
    ) -> Result<DecisionResult, DecisionError> {
        self.engine.predict(state, questions, media)
    }
}

/// `LiquidAI/d1-Omni-2B`: LFM3-Omni with the System One readout.
pub(crate) struct D1Lfm3OmniDecisionModel {
    engine: D1Engine,
}

impl D1Lfm3OmniDecisionModel {
    pub(crate) fn load(model_dir: &Path) -> Result<Self> {
        let (config, parsed, calibration, tokenizer) = load_common(model_dir)?;
        let max_pixels = parsed.vision_max_pixels();
        let vocab_size = vocab_size(&config);
        let loaded = crate::loading::load_lfm3_omni_decision(model_dir)
            .with_context(|| format!("failed to load {} as LFM3-Omni", model_dir.display()))?;
        let LoadedModel::Lfm3Omni(model) = loaded else {
            bail!("{} did not load as an LFM3-Omni stack", model_dir.display());
        };
        let omni_config = &model.config;
        let image_token_id = omni_config.image_token_id;
        let audio_token_id = omni_config.audio.audio_token_id;
        let merge_size = omni_config.vision.spatial_merge_size;
        let Lfm3OmniModel {
            vision,
            projector,
            processor,
            audio,
            ..
        } = model;
        let Lfm3AudioModel {
            backbone, encoder, ..
        } = audio;
        Ok(Self {
            engine: D1Engine {
                text: backbone,
                tokenizer,
                config: parsed,
                calibration,
                max_pixels,
                vocab_size,
                media: MediaSource::Omni {
                    vision,
                    projector,
                    processor,
                    audio: encoder,
                    image_token_id,
                    audio_token_id,
                    merge_size,
                },
            },
        })
    }
}

impl DecisionModel for D1Lfm3OmniDecisionModel {
    fn decision_types(&self) -> &[QuestionKind] {
        D1_TYPES
    }

    fn decision_media(&self) -> &[MediaKind] {
        D1_MEDIA_OMNI
    }

    fn predict(
        &mut self,
        state: Option<&Value>,
        questions: &[(String, Question)],
        media: DecisionMedia,
    ) -> Result<DecisionResult, DecisionError> {
        self.engine.predict(state, questions, media)
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
