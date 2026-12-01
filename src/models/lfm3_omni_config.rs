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

use crate::audio::lfm3_audio::Lfm3AudioConfig;
use crate::audio::lfm3_audio::config::{EncoderGeometry, NUM_MEL_BINS};
use crate::models::lfm2;
use crate::models::lfm3::Lfm3Args;
use crate::vision::encoders::lfm3_vl::Lfm3VlVisionConfig;

/// Canonical LFM3-Omni checkpoint config.
#[derive(Debug, Clone)]
pub struct Lfm3OmniConfig {
    /// The LFM3-Audio half: backbone, encoder, depth decoder and speech ids.
    pub audio: Lfm3AudioConfig,
    /// The LFM3-VL vision tower config.
    pub vision: Lfm3VlVisionConfig,
    pub projector_hidden_size: i32,
    pub projector_hidden_act: String,
    pub projector_bias: bool,
    pub projector_layer_norm_eps: f32,
    pub downsample_factor: i32,
    pub image_token_id: i32,
    pub video_token_id: i32,
    pub vision_start_token_id: i32,
    pub vision_end_token_id: i32,
    /// Affine quantization `(group_size, bits)` of the vision/projector blocks,
    /// read from the top-level block; `None` for a bf16 conversion.
    pub quantization: Option<(i32, i32)>,
    /// Whether the checkpoint ties the input embedding and output head.
    pub tie_word_embeddings: bool,
}

fn required(root: &serde_json::Value, key: &str) -> Result<serde_json::Value, String> {
    root.get(key)
        .cloned()
        .ok_or_else(|| format!("LFM3-Omni config.json is missing `{key}`"))
}

fn i32_or(root: &serde_json::Value, key: &str, default: i32) -> i32 {
    root.get(key)
        .and_then(serde_json::Value::as_i64)
        .map_or(default, |value| value as i32)
}

fn usize_or(root: &serde_json::Value, key: &str, default: usize) -> usize {
    root.get(key)
        .and_then(serde_json::Value::as_u64)
        .map_or(default, |value| value as usize)
}

fn f32_or(root: &serde_json::Value, key: &str, default: f32) -> f32 {
    root.get(key)
        .and_then(serde_json::Value::as_f64)
        .map_or(default, |value| value as f32)
}

fn bool_or(root: &serde_json::Value, key: &str, default: bool) -> bool {
    root.get(key)
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(default)
}

fn eos_token_ids(root: &serde_json::Value) -> Vec<i32> {
    match root.get("eos_token_id") {
        Some(serde_json::Value::Number(number)) => {
            vec![number.as_i64().unwrap_or(124_900) as i32]
        }
        Some(serde_json::Value::Array(ids)) => ids
            .iter()
            .filter_map(serde_json::Value::as_i64)
            .map(|value| value as i32)
            .collect(),
        _ => vec![124_900, 125_014],
    }
}

impl Lfm3OmniConfig {
    /// Parse and validate a canonical checkpoint `config.json`.
    pub fn parse(config_str: &str) -> Result<Self, String> {
        let sanitized = crate::models::sanitize_config_json(config_str);
        let root: serde_json::Value =
            serde_json::from_str(&sanitized).map_err(|error| error.to_string())?;
        if root.get("model_type").and_then(serde_json::Value::as_str) != Some("lfm3_omni") {
            return Err("LFM3-Omni config.json must declare model_type lfm3_omni".into());
        }
        if root.get("lfm").is_some() || root.get("format_version").is_some() {
            return Err(
                "LFM3-Omni reads the canonical checkpoint layout only; training exports \
                 (`lfm` / `format_version`) are not supported, load a canonical Hugging Face \
                 checkpoint"
                    .into(),
            );
        }

        // Text backbone. The MLX 8-bit conversion declares quantization at the
        // top level, and only the backbone is quantized.
        let mut text_value = required(&root, "text_config")?;
        if let (Some(quantization), Some(object)) =
            (root.get("quantization"), text_value.as_object_mut())
            && quantization.get("group_size").is_some()
            && object.get("quantization").is_none()
        {
            object.insert("quantization".to_string(), quantization.clone());
        }
        let lm = Lfm3Args::from_checkpoint_json(&text_value)?;
        let text_vocab = text_value
            .get("vocab_size")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(128_000);
        let tie_word_embeddings = bool_or(&text_value, "tie_word_embeddings", true);

        // Audio encoder (`lfm3_omni_encoder` in the canonical layout).
        let encoder_root = required(&root, "audio_encoder_config")?;
        let encoder_text_value = required(&encoder_root, "text_config")?;
        let encoder_text: lfm2::ModelArgs = serde_json::from_value(encoder_text_value)
            .map_err(|error| format!("audio_encoder_config.text_config: {error}"))?;
        let encoder = EncoderGeometry {
            dim_in: usize_or(&encoder_root, "num_mel_bins", NUM_MEL_BINS),
            dim_conv: usize_or(&encoder_root, "conv_channels", 256),
            dim_out: usize_or(&encoder_root, "hidden_size", 768),
            sliding_window: i32_or(&encoder_root, "sliding_window", 32),
        };
        if encoder.dim_in != NUM_MEL_BINS {
            return Err(format!(
                "LFM3-Omni audio_encoder_config.num_mel_bins is {}, the implemented front end \
                 emits {NUM_MEL_BINS} mel bins",
                encoder.dim_in
            ));
        }

        // Bidirectional depth former (an LFM3 config).
        let depth = Lfm3Args::from_checkpoint_json(&required(&root, "depth_config")?)?;

        let codebooks = usize_or(&root, "num_codebooks", 12);
        let codebook_size = usize_or(&root, "codebook_size", 2017);
        if codebooks == 0 || codebook_size < 2 {
            return Err("LFM3-Omni requires positive num_codebooks and codebook_size >= 2".into());
        }
        let maskgit_schedule: Vec<usize> = match root.get("maskgit_schedule") {
            Some(serde_json::Value::Array(values)) => values
                .iter()
                .filter_map(serde_json::Value::as_u64)
                .map(|value| value as usize)
                .collect(),
            _ => {
                let steps = 3.min(codebooks);
                let mut schedule = vec![codebooks / steps; steps];
                schedule[steps - 1] += codebooks % steps;
                schedule
            }
        };
        if maskgit_schedule.iter().any(|&count| count == 0)
            || maskgit_schedule.iter().sum::<usize>() != codebooks
        {
            return Err(format!(
                "LFM3-Omni maskgit_schedule {maskgit_schedule:?} must be positive counts summing \
                 to num_codebooks={codebooks}"
            ));
        }
        let audio_eos_code = i32_or(&root, "audio_eos_code", codebook_size as i32 - 1);
        if audio_eos_code < 0 || audio_eos_code >= codebook_size as i32 {
            return Err(format!(
                "LFM3-Omni audio_eos_code={audio_eos_code} must lie in [0, codebook_size={codebook_size})"
            ));
        }
        let interleaved_n_text = usize_or(&root, "interleaved_n_text", 6);
        let interleaved_n_audio = usize_or(&root, "interleaved_n_audio", 12);
        if interleaved_n_text == 0 || interleaved_n_audio == 0 {
            return Err(
                "LFM3-Omni interleaved_n_text and interleaved_n_audio must be positive".into(),
            );
        }

        let audio_token_id = i32_or(&root, "audio_token_id", 125_031);
        let audio_out_token_id = i32_or(&root, "audio_out_token_id", 125_032);
        let audio_start_token_id = i32_or(&root, "audio_start_token_id", 125_012);
        let text_end_token_id = i32_or(&root, "text_end_token_id", 125_014);
        let mixed_start_token_id = i32_or(&root, "mixed_start_token_id", 125_015);
        let image_token_id = i32_or(&root, "image_token_id", 125_030);
        let video_token_id = i32_or(&root, "video_token_id", 125_029);
        let vision_start_token_id = i32_or(&root, "vision_start_token_id", 125_009);
        let vision_end_token_id = i32_or(&root, "vision_end_token_id", 125_010);

        // Vision tower and projector (the LFM3-VL fields).
        let vision: Lfm3VlVisionConfig = serde_json::from_value(required(&root, "vision_config")?)
            .map_err(|error| format!("LFM3-Omni vision_config: {error}"))?;
        vision.validate()?;
        let downsample_factor = i32_or(&root, "downsample_factor", 2);
        if downsample_factor != vision.spatial_merge_size {
            return Err(format!(
                "LFM3-Omni projector downsampling ({downsample_factor}) must match the vision \
                 spatial merge size ({})",
                vision.spatial_merge_size
            ));
        }
        let projector_hidden_size = i32_or(&root, "projector_hidden_size", 4096);
        if projector_hidden_size <= 0 {
            return Err("LFM3-Omni projector_hidden_size must be positive".into());
        }
        let projector_hidden_act = root
            .get("projector_hidden_act")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("gelu")
            .to_string();
        if projector_hidden_act != "gelu" {
            return Err(format!(
                "LFM3-Omni supports a GELU projector (projector_hidden_act: {projector_hidden_act})"
            ));
        }
        let projector_bias = bool_or(&root, "projector_bias", true);
        if !projector_bias {
            return Err("LFM3-Omni requires a biased projector (projector_bias: false)".into());
        }
        let projector_layer_norm_eps = f32_or(&root, "projector_layer_norm_eps", 1e-6);

        let vocab = text_vocab;
        for (name, id) in [
            ("audio_token_id", audio_token_id),
            ("audio_out_token_id", audio_out_token_id),
            ("audio_start_token_id", audio_start_token_id),
            ("text_end_token_id", text_end_token_id),
            ("mixed_start_token_id", mixed_start_token_id),
            ("image_token_id", image_token_id),
            ("video_token_id", video_token_id),
        ] {
            if id < 0 || i64::from(id) >= vocab {
                return Err(format!(
                    "LFM3-Omni {name}={id} must lie in [0, text_config.vocab_size={vocab})"
                ));
            }
        }

        let audio = Lfm3AudioConfig {
            lm,
            encoder_text,
            encoder,
            depth,
            codebooks,
            codebook_size,
            audio_eos_code,
            maskgit_schedule,
            interleaved_n_text,
            interleaved_n_audio,
            audio_token_id,
            audio_out_token_id,
            audio_start_token_id,
            text_end_token_id,
            mixed_start_token_id,
            eos_token_ids: eos_token_ids(&root),
        };
        let quantization = root.get("quantization").and_then(|block| {
            Some((
                i32::try_from(block.get("group_size")?.as_i64()?).ok()?,
                i32::try_from(block.get("bits")?.as_i64()?).ok()?,
            ))
        });
        Ok(Self {
            audio,
            vision,
            projector_hidden_size,
            projector_hidden_act,
            projector_bias,
            projector_layer_norm_eps,
            downsample_factor,
            image_token_id,
            video_token_id,
            vision_start_token_id,
            vision_end_token_id,
            quantization,
            tie_word_embeddings,
        })
    }

    /// `(group_size, bits)` of the affine quantization block, defaulting to the
    /// same `(64, 4)` the LFM3-VL loader uses when a conversion declares none.
    #[must_use]
    pub fn group_bits(&self) -> (i32, i32) {
        self.quantization.unwrap_or((64, 4))
    }
}
