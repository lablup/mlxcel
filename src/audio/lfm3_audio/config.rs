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
// Adapted from mlx-vlm's LFM3-Audio (`lfm3_audio/config.py`), MIT project;
// see NOTICE.

//! LFM3-Audio checkpoint config: the LFM3 backbone, the LFM2 audio-encoder
//! trunk, the LFM3 depth former, the sampling ids and the validated log-mel
//! front-end constants.

use crate::models::lfm2;
use crate::models::lfm3::Lfm3Args;
use serde_json::Value;

/// Native sample rate the audio front end expects.
pub const SAMPLE_RATE: u32 = 16000;
/// STFT window / FFT size in samples (25 ms at 16 kHz).
pub const N_FFT: usize = 400;
/// STFT hop in samples (10 ms at 16 kHz).
pub const HOP: usize = 160;
/// Mel bins the downsampler reads.
pub const NUM_MEL_BINS: usize = 128;
/// `max(log10(mel), LOG_FLOOR)`.
pub const LOG_FLOOR: f32 = -12.0;
/// Samples per decoded speech frame (80 ms at the codec's 24 kHz).
pub const FRAME_SAMPLES: usize = 1920;
/// Liquid codec output sample rate.
pub const CODEC_SAMPLE_RATE: u32 = 24000;
/// Feature frames collapse 8-to-1 through the three stride-2 convolutions.
pub const ENCODER_STRIDE: usize = 8;

/// The audio encoder's top-level geometry (`encoder` in `config.json`).
#[derive(Debug, Clone, Copy)]
pub struct EncoderGeometry {
    pub dim_in: usize,
    pub dim_conv: usize,
    pub dim_out: usize,
    pub sliding_window: i32,
}

/// Everything the LFM3-Audio runtime needs from `config.json`.
#[derive(Debug, Clone)]
pub struct Lfm3AudioConfig {
    /// The LFM3 text backbone (`lfm`).
    pub lm: Lfm3Args,
    /// The 17-layer LFM2 encoder trunk config (`encoder.lfm`).
    pub encoder_text: lfm2::ModelArgs,
    pub encoder: EncoderGeometry,
    /// The bidirectional depth former (`depthformer`).
    pub depth: Lfm3Args,
    pub codebooks: usize,
    /// `audio_vocab_size`: codes `0..codebook_size-1` plus end-of-speech.
    pub codebook_size: usize,
    pub audio_eos_code: i32,
    /// MaskGIT reveal sizes per pass (`[4, 4, 4]`).
    pub maskgit_schedule: Vec<usize>,
    pub interleaved_n_text: usize,
    pub interleaved_n_audio: usize,
    pub audio_token_id: i32,
    pub audio_out_token_id: i32,
    pub audio_start_token_id: i32,
    pub text_end_token_id: i32,
    pub mixed_start_token_id: i32,
    pub eos_token_ids: Vec<i32>,
}

fn required(value: &Value, key: &str) -> Result<Value, String> {
    value
        .get(key)
        .cloned()
        .ok_or_else(|| format!("LFM3-Audio config.json is missing `{key}`"))
}

fn i32_or(value: &Value, key: &str, default: i32) -> i32 {
    value
        .get(key)
        .and_then(Value::as_i64)
        .map_or(default, |v| v as i32)
}

fn usize_or(value: &Value, key: &str, default: usize) -> usize {
    value
        .get(key)
        .and_then(Value::as_u64)
        .map_or(default, |v| v as usize)
}

impl Lfm3AudioConfig {
    /// Parse and validate a checkpoint `config.json`.
    pub fn parse(config_str: &str) -> Result<Self, String> {
        let sanitized = crate::models::sanitize_config_json(config_str);
        let root: Value = serde_json::from_str(&sanitized).map_err(|e| e.to_string())?;

        if root.get("model_type").and_then(Value::as_str) != Some("lfm3_audio") {
            return Err("LFM3-Audio config.json must declare model_type lfm3_audio".into());
        }

        // The backbone sub-config carries no quantization block; the top level
        // does, and only the backbone is quantized in the MLX conversions.
        let mut lfm = required(&root, "lfm")?;
        if let (Some(top), Some(object)) = (root.get("quantization"), lfm.as_object_mut())
            && top.get("group_size").is_some()
        {
            object.insert("quantization".to_string(), top.clone());
        }
        let lm = Lfm3Args::from_checkpoint_json(&lfm)?;

        let encoder_root = required(&root, "encoder")?;
        let encoder_text_value = required(&encoder_root, "lfm")?;
        let encoder_text: lfm2::ModelArgs =
            serde_json::from_value(encoder_text_value).map_err(|e| format!("encoder.lfm: {e}"))?;
        let encoder = EncoderGeometry {
            dim_in: usize_or(&encoder_root, "dim_in", NUM_MEL_BINS),
            dim_conv: usize_or(&encoder_root, "dim_conv", 256),
            dim_out: usize_or(&encoder_root, "dim_out", 768),
            sliding_window: i32_or(&encoder_root, "sliding_window", 32),
        };
        if encoder.dim_in != NUM_MEL_BINS {
            return Err(format!(
                "LFM3-Audio encoder.dim_in is {}, the implemented front end emits {NUM_MEL_BINS} mel bins",
                encoder.dim_in
            ));
        }

        let depth = Lfm3Args::from_checkpoint_json(&required(&root, "depthformer")?)?;

        let codebooks = usize_or(&root, "codebooks", 12);
        let codebook_size = usize_or(&root, "audio_vocab_size", 2017);
        if codebooks == 0 || codebook_size < 2 {
            return Err("LFM3-Audio requires positive codebooks and audio_vocab_size".into());
        }
        let steps = usize_or(&root, "maskgit_steps", 3).max(1);
        let mut maskgit_schedule = vec![codebooks / steps; steps];
        maskgit_schedule[steps - 1] += codebooks % steps;
        if maskgit_schedule.iter().sum::<usize>() != codebooks {
            return Err("LFM3-Audio MaskGIT schedule does not cover every codebook".into());
        }

        let eos_token_ids = match root.get("eos_token_id") {
            Some(Value::Number(n)) => vec![n.as_i64().unwrap_or(124_900) as i32],
            Some(Value::Array(ids)) => ids
                .iter()
                .filter_map(Value::as_i64)
                .map(|v| v as i32)
                .collect(),
            _ => vec![124_900, 125_014],
        };

        let config = Self {
            lm,
            encoder_text,
            encoder,
            depth,
            codebooks,
            codebook_size,
            audio_eos_code: codebook_size as i32 - 1,
            maskgit_schedule,
            interleaved_n_text: usize_or(&root, "interleaved_n_text", 6),
            interleaved_n_audio: usize_or(&root, "interleaved_n_audio", 12),
            audio_token_id: i32_or(&root, "audio_token_id", 125_031),
            audio_out_token_id: i32_or(&root, "audio_out_token_id", 125_032),
            audio_start_token_id: i32_or(&root, "audio_start_token_id", 125_012),
            text_end_token_id: i32_or(&root, "text_end_token_id", 125_014),
            mixed_start_token_id: i32_or(&root, "mixed_start_token_id", 125_015),
            eos_token_ids,
        };
        config.validate_front_end(&required(&root, "preprocessor")?)?;
        Ok(config)
    }

    /// Feature frames of a clip: right-padded to `400 + k * 160` samples.
    pub fn num_frames(num_samples: usize) -> usize {
        1 + (num_samples.saturating_sub(N_FFT)).div_ceil(HOP)
    }

    /// Backbone embeddings per clip: `ceil(frames / 8)`.
    pub fn num_encoder_tokens(frames: usize) -> usize {
        frames.div_ceil(ENCODER_STRIDE)
    }

    /// Reject a `preprocessor` block that differs from the implemented front
    /// end, naming the key. A silent mismatch would feed the encoder features
    /// from a different transform and produce garbage.
    fn validate_front_end(&self, preprocessor: &Value) -> Result<(), String> {
        let expect_f64 = |key: &str, expected: f64| -> Result<(), String> {
            let value = preprocessor
                .get(key)
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("LFM3-Audio preprocessor.{key} is missing"))?;
            if (value - expected).abs() > 1e-9 {
                return Err(format!(
                    "LFM3-Audio preprocessor.{key} is {value}, the implemented front end requires {expected}"
                ));
            }
            Ok(())
        };
        let expect_str = |key: &str, expected: &str| -> Result<(), String> {
            let value = preprocessor
                .get(key)
                .and_then(Value::as_str)
                .ok_or_else(|| format!("LFM3-Audio preprocessor.{key} is missing"))?;
            if value != expected {
                return Err(format!(
                    "LFM3-Audio preprocessor.{key} is {value:?}, the implemented front end requires {expected:?}"
                ));
            }
            Ok(())
        };
        expect_str("feature_type", "log_mel")?;
        expect_f64("sample_rate", SAMPLE_RATE as f64)?;
        expect_str("waveform_dtype", "float32")?;
        expect_str("channel_reduction", "mean")?;
        expect_f64("n_mels", NUM_MEL_BINS as f64)?;
        expect_f64("n_fft", N_FFT as f64)?;
        expect_f64("win_length", N_FFT as f64)?;
        expect_f64("hop_length", HOP as f64)?;
        expect_str("window", "hann")?;
        expect_str("mel_scale", "slaney")?;
        expect_str("mel_norm", "slaney")?;
        expect_f64("log_base", 10.0)?;
        expect_f64("logmel_floor", LOG_FLOOR as f64)?;
        expect_f64("f_max", 8000.0)?;
        let flags = [
            ("window_periodic", true),
            ("center", false),
            ("normalized", false),
            ("onesided", true),
        ];
        for (key, expected) in flags {
            let value = preprocessor
                .get(key)
                .and_then(Value::as_bool)
                .ok_or_else(|| format!("LFM3-Audio preprocessor.{key} is missing"))?;
            if value != expected {
                return Err(format!(
                    "LFM3-Audio preprocessor.{key} is {value}, the implemented front end requires {expected}"
                ));
            }
        }
        let normalization = preprocessor
            .get("normalization")
            .ok_or("LFM3-Audio preprocessor.normalization is missing")?;
        let norm_type = normalization
            .get("type")
            .and_then(Value::as_str)
            .ok_or("LFM3-Audio preprocessor.normalization.type is missing")?;
        if norm_type != "affine" {
            return Err(format!(
                "LFM3-Audio preprocessor.normalization.type is {norm_type:?}, the implemented front end requires \"affine\""
            ));
        }
        let offset = normalization
            .get("offset")
            .and_then(Value::as_f64)
            .ok_or("LFM3-Audio preprocessor.normalization.offset is missing")?;
        if (offset - 4.0).abs() > 1e-9 {
            return Err(format!(
                "LFM3-Audio preprocessor.normalization.offset is {offset}, the implemented front end requires 4"
            ));
        }
        let divisor = normalization
            .get("divisor")
            .and_then(Value::as_f64)
            .ok_or("LFM3-Audio preprocessor.normalization.divisor is missing")?;
        if (divisor - 4.0).abs() > 1e-9 {
            return Err(format!(
                "LFM3-Audio preprocessor.normalization.divisor is {divisor}, the implemented front end requires 4"
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
pub(super) mod config_tests;
