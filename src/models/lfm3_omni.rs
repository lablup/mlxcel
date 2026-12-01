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
// Derived from mlx-vlm's LFM3-Omni (MIT project); see NOTICE.

//! LFM3-Omni (`lfm3_omni`): LFM3-Audio with the LFM3-VL vision tower.
//!
//! This is a composition, not a new neural module. The shared LFM3 text
//! backbone, log-mel encoder, MaskGIT depth decoder, codebook table, Liquid
//! codec and slot loop come from [`crate::audio::lfm3_audio`]; the linear
//! patchifier vision tower and LayerNorm/GELU projector come from
//! [`crate::vision::encoders::lfm3_vl`] and
//! [`crate::vision::connectors::lfm3_vl`]. The model scatters image, video and
//! speech features into the prompt token stream in that order, matching the
//! upstream `Model.get_input_embeddings`.
//!
//! The canonical checkpoint layout (`text_config`, `vision_config`,
//! `audio_encoder_config`, `depth_config`) is parsed into the two parents'
//! configs here; the training-export layout (`lfm` / `format_version`) is
//! refused. The speech defaults differ from LFM3-Audio: temperature 0.4,
//! repetition penalty 1.2, no top-k.
//!
//! Used by: `loading::load_lfm3_omni`, `server::lfm3_audio_provider`,
//! `server::model_worker`, `multimodal::vlm_runtime`, `commands::generate`.

use std::path::PathBuf;

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::audio::lfm3_audio::{
    Lfm3AudioModel, SlotConfig, SlotMedia, SlotModel, prompt, sampler::AudioSampling,
};
use crate::vision::connectors::lfm3_vl::Lfm3VlProjector;
use crate::vision::encoders::lfm3_vl::Lfm3VlVisionTower;
use crate::vision::lfm3_vl::Lfm3VlPixels;
use crate::vision::merge::{self, InputEmbeddings};
use crate::vision::processors::lfm3_omni::Lfm3OmniProcessor;
use crate::vision::processors::lfm3_vl::{Lfm3VlProcessor, Lfm3VlVideoConfig};

#[path = "lfm3_omni_config.rs"]
mod config;
#[path = "lfm3_omni_language.rs"]
mod language;
pub use config::Lfm3OmniConfig;

/// Compose the LFM3-VL sanitize and the audio prefix rename into one chain.
///
/// Raw HF exports go through LFM3-VL's sanitize first (the `model.` prefix
/// strip, the `conv.conv`/`spatial_conv` transposes), then `audio_encoder.` is
/// renamed to `audio_tower.`, then the LFM3-Audio sanitize runs (legacy
/// prefixes are no-ops on the canonical layout; the `.to_logits.` drop and the
/// bf16 pin apply). Idempotent on the MLX conversions.
pub fn sanitize_lfm3_omni_weights(
    weights: WeightMap,
    tie_word_embeddings: bool,
) -> Result<WeightMap, String> {
    let weights = crate::loading::sanitize_lfm3_vl_weights(weights, tie_word_embeddings)?;
    let mut renamed = WeightMap::new();
    for (key, value) in weights {
        let name = match key.strip_prefix("audio_encoder.") {
            Some(rest) => format!("audio_tower.{rest}"),
            None => key,
        };
        renamed.insert(name, value);
    }
    crate::audio::lfm3_audio::sanitize_weights(&mut renamed);
    Ok(renamed)
}

/// The composed LFM3-Omni runtime.
pub struct Lfm3OmniModel {
    pub config: Lfm3OmniConfig,
    pub vision: Lfm3VlVisionTower,
    pub projector: Lfm3VlProjector,
    /// The LFM3-Audio half; `audio.backbone` is the shared text model.
    pub audio: Lfm3AudioModel,
    /// Image and video preprocessing (LFM3-VL with the Omni span rules). The
    /// loader replaces this default with one configured from
    /// `processor_config.json`.
    pub processor: Lfm3OmniProcessor,
}

impl Lfm3OmniModel {
    /// Load a checkpoint directory.
    pub fn load(path: &str) -> Result<(Self, Lfm3OmniConfig), String> {
        let dir = std::path::Path::new(path);
        let config_str =
            std::fs::read_to_string(dir.join("config.json")).map_err(|error| error.to_string())?;
        let config = Lfm3OmniConfig::parse(&config_str)?;
        let weights = crate::models::load_text_weights(dir, None)?;
        let model = Self::from_weights(config.clone(), weights, PathBuf::from(path))?;
        Ok((model, config))
    }

    /// Build from the checkpoint weight map.
    pub fn from_weights(
        config: Lfm3OmniConfig,
        weights: WeightMap,
        model_path: PathBuf,
    ) -> Result<Self, String> {
        let tie = config.tie_word_embeddings;
        let weights = sanitize_lfm3_omni_weights(weights, tie)?;
        let mut audio_weights = WeightMap::new();
        let mut media_weights = WeightMap::new();
        for (key, value) in weights {
            if key.starts_with("language_model.")
                || key.starts_with("audio_tower.")
                || key.starts_with("audio_projector.")
                || key.starts_with("depth_decoder.")
                || key.starts_with("codebook_embedding.")
            {
                audio_weights.insert(key, value);
            } else if key.starts_with("vision_tower.") || key.starts_with("multi_modal_projector.")
            {
                media_weights.insert(key, value);
            }
        }
        let audio = Lfm3AudioModel::from_weights(config.audio.clone(), audio_weights, model_path)?;
        let (group_size, bits) = config.group_bits();
        let vision = Lfm3VlVisionTower::from_weights(
            &media_weights,
            "vision_tower",
            &config.vision,
            group_size,
            bits,
        )?;
        let projector = Lfm3VlProjector::from_weights(
            &media_weights,
            "multi_modal_projector",
            config.vision.hidden_size,
            config.downsample_factor,
            config.projector_layer_norm_eps,
            group_size,
            bits,
        )?;
        let processor = default_processor(&config)?;
        Ok(Self {
            config,
            vision,
            projector,
            audio,
            processor,
        })
    }

    /// Replace the default processor with one configured from the checkpoint's
    /// `processor_config.json`.
    #[must_use]
    pub fn with_processor(mut self, processor: Lfm3OmniProcessor) -> Self {
        self.processor = processor;
        self
    }

    #[must_use]
    pub fn image_token_id(&self) -> i32 {
        self.config.image_token_id
    }

    #[must_use]
    pub fn video_token_id(&self) -> i32 {
        self.config.video_token_id
    }

    #[must_use]
    pub fn vision_start_token_id(&self) -> i32 {
        self.config.vision_start_token_id
    }

    #[must_use]
    pub fn vision_end_token_id(&self) -> i32 {
        self.config.vision_end_token_id
    }

    #[must_use]
    pub fn spatial_merge_size(&self) -> i32 {
        self.config.vision.spatial_merge_size
    }

    #[must_use]
    pub fn patch_dim(&self) -> i32 {
        self.config.vision.patch_dim()
    }

    /// The Omni speech sampling defaults (temperature 0.4, penalty 1.2, no
    /// top-k), unlike LFM3-Audio's card values.
    #[must_use]
    pub fn audio_sampling(&self) -> AudioSampling {
        AudioSampling {
            temperature: 0.4,
            top_k: 0,
            repetition_penalty: 1.2,
            repetition_window: 64,
        }
    }

    fn encode_media(&self, pixels: &Lfm3VlPixels) -> Result<UniquePtr<MlxArray>, String> {
        let vision_out = self
            .vision
            .forward(&pixels.pixel_values, &pixels.grid_thw)?;
        self.projector.forward(&vision_out)
    }

    /// Merge image, video and speech features into the text embedding stream.
    ///
    /// `input_ids` must already carry the expanded placeholder runs: image and
    /// video expansion from `multimodal::lfm3_vl_prompt`, speech expansion from
    /// `audio::lfm3_audio::prompt`. Scatter order matches the upstream model:
    /// images, then videos, then the received-speech placeholders.
    pub fn get_input_embeddings(
        &self,
        input_ids: &MlxArray,
        images: Option<&Lfm3VlPixels>,
        videos: Option<&Lfm3VlPixels>,
        media: &SlotMedia,
    ) -> Result<InputEmbeddings, String> {
        let mut embeddings = self.audio.backbone.input_embeddings(input_ids);
        for (label, token_id, pixels) in [
            ("image", self.config.image_token_id, images),
            ("video", self.config.video_token_id, videos),
        ] {
            let Some(pixels) = pixels else {
                continue;
            };
            if pixels.grid_thw.is_empty() {
                continue;
            }
            let features = self.encode_media(pixels)?;
            let feature_rows = mlxcel_core::array_shape(&features)
                .first()
                .copied()
                .unwrap_or(0) as usize;
            let placeholders = count_token_positions(input_ids, token_id);
            if placeholders != feature_rows {
                return Err(format!(
                    "LFM3-Omni {label} tokens ({placeholders}) and features ({feature_rows}) do not match"
                ));
            }
            embeddings =
                merge::merge_llava(token_id, &features, &embeddings, input_ids).inputs_embeds;
        }
        if let Some(features) = &media.audio_features {
            let projected = self.audio.encoder.forward(
                features,
                &media.feature_lengths,
                self.audio.backbone.activation_dtype(),
            )?;
            embeddings = prompt::merge_speech(
                &embeddings,
                input_ids,
                Some(&projected),
                self.config.audio.audio_token_id,
            )?;
        }
        Ok(InputEmbeddings {
            inputs_embeds: embeddings,
            attention_mask_4d: None,
        })
    }
}

/// The ids the text head never samples: the four placeholder ids.
#[must_use]
pub fn suppressed_token_ids(config: &Lfm3OmniConfig) -> Vec<i32> {
    vec![
        config.audio.audio_token_id,
        config.audio.audio_out_token_id,
        config.image_token_id,
        config.video_token_id,
    ]
}

/// Build the default processor from the vision config; the loader replaces the
/// image pixel bounds and video sampling from `processor_config.json`.
fn default_processor(config: &Lfm3OmniConfig) -> Result<Lfm3OmniProcessor, String> {
    let patch_size = usize::try_from(config.vision.patch_size)
        .map_err(|_| "LFM3-Omni patch_size must be positive".to_string())?;
    let temporal_patch_size = usize::try_from(config.vision.temporal_patch_size)
        .map_err(|_| "LFM3-Omni temporal_patch_size must be positive".to_string())?;
    let merge_size = usize::try_from(config.vision.spatial_merge_size)
        .map_err(|_| "LFM3-Omni spatial_merge_size must be positive".to_string())?;
    let vl = Lfm3VlProcessor::new(
        patch_size,
        temporal_patch_size,
        merge_size,
        65_536,
        16_777_216,
        Lfm3VlVideoConfig::default(),
    );
    Ok(Lfm3OmniProcessor::new(vl))
}

fn count_token_positions(input_ids: &MlxArray, token_id: i32) -> usize {
    mlxcel_core::eval(input_ids);
    mlxcel_core::array_to_raw_bytes(input_ids)
        .chunks_exact(4)
        .map(|bytes| i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .filter(|value| *value == token_id)
        .count()
}

impl SlotModel for Lfm3OmniModel {
    fn slot_config(&self) -> SlotConfig {
        self.audio.slot_config()
    }

    fn embed_prompt(
        &self,
        ids: &[i32],
        media: &SlotMedia,
    ) -> Result<(Vec<i32>, UniquePtr<MlxArray>), String> {
        self.audio.embed_prompt(ids, media)
    }

    fn forward_hidden(&self, embeds: &MlxArray) -> UniquePtr<MlxArray> {
        self.audio.forward_hidden(embeds)
    }

    fn text_logits(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        self.audio.text_logits(hidden)
    }

    fn frame_codes(
        &self,
        hidden: &MlxArray,
        audio: &AudioSampling,
        order: &[usize; 12],
        history: Option<&MlxArray>,
    ) -> [i32; 12] {
        self.audio.frame_codes(hidden, audio, order, history)
    }

    fn text_embed(&self, token: i32) -> UniquePtr<MlxArray> {
        self.audio.text_embed(token)
    }

    fn frame_embed(&self, codes: &[i32; 12]) -> UniquePtr<MlxArray> {
        self.audio.frame_embed(codes)
    }
}

#[cfg(test)]
#[path = "lfm3_omni_tests.rs"]
mod tests;
