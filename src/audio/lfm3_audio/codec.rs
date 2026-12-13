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
// Adapted from mlx-vlm's LFM3-Audio (`lfm3_audio/codec.py`), MIT project;
// see NOTICE.

//! Decode-only Liquid codec: FSQ codes `[n_q, T]` -> 24 kHz waveform.
//!
//! The bundled `audio_tokenizer/` (legacy `audio_detokenizer/`) holds a
//! quantizer, an LFM3 decoder trunk with fixed constants and a stored f32 ISTFT
//! window. The codec is loaded lazily on the first speech request.

use super::config::CODEC_SAMPLE_RATE;
use crate::audio::istft::{IstftConfig, istft};
use crate::models::lfm3::{Lfm3Args, Lfm3Model};
use mlxcel_core::layers::Linear;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use std::path::{Path, PathBuf};

/// The Liquid codec's fixed constants (the reference hard-codes them rather than
/// reading `audio_tokenizer/config.json`).
#[derive(Debug, Clone)]
pub struct CodecConfig {
    pub encoder_dim: usize,
    pub quantizer_dim: usize,
    pub fsq_levels: [usize; 4],
    pub n_q: usize,
    pub stft_n_fft: usize,
    pub stft_hop_length: usize,
    pub frame_stack: usize,
    pub decoder_window: usize,
    pub sampling_rate: u32,
}

impl Default for CodecConfig {
    fn default() -> Self {
        Self {
            encoder_dim: 512,
            quantizer_dim: 256,
            fsq_levels: [8, 7, 6, 6],
            n_q: 12,
            stft_n_fft: 1280,
            stft_hop_length: 320,
            frame_stack: 6,
            decoder_window: 30,
            sampling_rate: CODEC_SAMPLE_RATE,
        }
    }
}

impl CodecConfig {
    pub fn codebook_size(&self) -> usize {
        self.fsq_levels.iter().product()
    }

    /// Reject a codec whose STFT geometry differs from the implemented decoder.
    fn validate(&self) -> Result<(), String> {
        if self.stft_n_fft != 1280 || self.stft_hop_length != 320 {
            return Err(format!(
                "Liquid codec requires n_fft 1280 and hop 320, got {} and {}",
                self.stft_n_fft, self.stft_hop_length
            ));
        }
        if !self.stft_n_fft.is_multiple_of(self.stft_hop_length) {
            return Err("Liquid codec requires stft_n_fft % stft_hop_length == 0".into());
        }
        if self.n_q * self.fsq_levels.len() == 0 {
            return Err("Liquid codec requires a positive codebook count".into());
        }
        Ok(())
    }
}

/// FSQ digits of one code (the reference's `(code // [1,8,56,336]) % levels`).
pub fn fsq_digits(code: i32, levels: [usize; 4]) -> [i32; 4] {
    let basis = [1, 8, 56, 336];
    std::array::from_fn(|i| (code / basis[i]) % levels[i] as i32)
}

/// Reject codes outside `[0, codebook_size)`. The LM's audio EOS (2016) and
/// `-1` padding would otherwise map to valid latents.
pub fn validate_code_range(codes: &MlxArray, codebook_size: i32) -> Result<(), String> {
    if mlxcel_core::array_shape(codes).iter().product::<i32>() == 0 {
        return Ok(());
    }
    let min = mlxcel_core::item_i32(&mlxcel_core::min_all(codes));
    let max = mlxcel_core::item_i32(&mlxcel_core::max_all(codes));
    if min < 0 || max >= codebook_size {
        return Err(format!(
            "Liquid codec codes must be in [0, {codebook_size}); strip EOS frames and padding",
        ));
    }
    Ok(())
}

/// FSQ dequantization `[B, n_q, T]` -> `[B, T, n_q * levels]`.
fn quantize(project_out: &Linear, codes: &MlxArray, config: &CodecConfig) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(codes);
    // [B, n_q, T] -> [B, T, n_q] -> [B, T, n_q, 1].
    let transposed = mlxcel_core::transpose_axes(codes, &[0, 2, 1]);
    let expanded = mlxcel_core::reshape(&transposed, &[shape[0], shape[2], shape[1], 1]);
    let basis = mlxcel_core::from_slice_i32(&[1, 8, 56, 336], &[4]);
    let digits = mlxcel_core::floor_divide(&expanded, &basis);
    let levels = mlxcel_core::from_slice_i32(&config.fsq_levels.map(|l| l as i32), &[4]);
    let digits = mlxcel_core::remainder(&digits, &levels);
    let half = config.fsq_levels.map(|l| (l / 2) as f32);
    let half = mlxcel_core::from_slice_f32(&half, &[4]);
    let shifted = mlxcel_core::subtract(&digits, &half);
    let latents = mlxcel_core::divide(&shifted, &half);
    let latents = mlxcel_core::reshape(&latents, &[shape[0], shape[2], -1]);
    let dtype = mlxcel_core::array_dtype(&project_out.weight);
    let latents = mlxcel_core::astype(&latents, dtype);
    project_out.forward(&latents)
}

/// Decode-only Liquid codec.
pub struct LiquidCodec {
    config: CodecConfig,
    project_out: Linear,
    from_quantizer: Linear,
    lfm: Lfm3Model,
    lin: Linear,
    window: Vec<f32>,
}

impl LiquidCodec {
    /// Build from sanitized codec weights.
    pub fn from_weights(weights: &WeightMap, config: CodecConfig) -> Result<Self, String> {
        config.validate()?;
        let project_out = Linear::from_weights(weights, "quantizer.project_out")?;
        let from_quantizer = Linear::from_weights(weights, "from_quantizer")?;
        let lin = Linear::from_weights(weights, "decoder.lin")?;
        let window = match weights.get("decoder.istft.window") {
            Some(window) => {
                let raw = mlxcel_core::astype(window, mlxcel_core::dtype::FLOAT32);
                match mlxcel_core::try_array_to_raw_bytes(&raw) {
                    Ok(bytes) => bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                    Err(_) => vec![0.0; 1280],
                }
            }
            None => {
                return Err("Liquid codec weight map has no decoder.istft.window".to_string());
            }
        };
        let lfm = Lfm3Model::from_hidden_weights(Lfm3Args::liquid_codec(), trunk_weights(weights))?;
        Ok(Self {
            config,
            project_out,
            from_quantizer,
            lfm,
            lin,
            window,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sampling_rate
    }

    pub fn num_codebooks(&self) -> usize {
        self.config.n_q
    }

    /// Decode `[n_q, T]` or `[B, n_q, T]` codes in
    /// `[0, codebook_size)` -> 24 kHz f32 waveform (length `T * 1920`).
    pub fn decode(&self, codes: &MlxArray) -> Result<Vec<f32>, String> {
        let shape = mlxcel_core::array_shape(codes);
        let squeeze = shape.len() == 2;
        if !squeeze && (shape.len() != 3 || shape[1] as usize != self.config.n_q) {
            return Err(format!(
                "Liquid codec expects codes [B, {}, T], got {shape:?}",
                self.config.n_q
            ));
        }
        let batch = if squeeze { 1 } else { shape[0] };
        let frames = if squeeze { shape[1] } else { shape[2] };
        if frames == 0 {
            return Ok(Vec::new());
        }
        let codes = if squeeze {
            mlxcel_core::reshape(codes, &[1, shape[0], shape[1]])
        } else {
            mlxcel_core::copy(codes)
        };
        validate_code_range(&codes, self.config.codebook_size() as i32)?;
        let latents = quantize(&self.project_out, &codes, &self.config);
        let latents = self.from_quantizer.forward(&latents);

        let stacked = mlxcel_core::repeat(&latents, self.config.frame_stack as i32, 1);
        let hidden = self.lfm.forward_hidden_only(&stacked, None);
        let lin = self.lin.forward(&hidden);
        let lin = mlxcel_core::astype(&lin, mlxcel_core::dtype::FLOAT32);
        let bins = self.config.stft_n_fft / 2 + 1;
        let log_mag = mlxcel_core::slice_last_dim(&lin, 0, bins as i32);
        let angle = mlxcel_core::slice_last_dim(&lin, bins as i32, 2 * bins as i32);
        let mag = mlxcel_core::exp(&log_mag);
        let real = mlxcel_core::multiply(&mag, &mlxcel_core::cos(&angle));
        let imag = mlxcel_core::multiply(&mag, &mlxcel_core::sin(&angle));
        // The codec ships its own synthesis window and trims the frame overlap
        // symmetrically ("same" padding).
        let synthesis = IstftConfig {
            n_fft: self.config.stft_n_fft,
            hop: self.config.stft_hop_length,
            window: &self.window,
            clamp_to_window: false,
        };
        let trim = (self.config.stft_n_fft - self.config.stft_hop_length) / 2;
        let spectrum_frames = mlxcel_core::array_shape(&real)[1] as usize;
        let full = synthesis.overlap_add_len(spectrum_frames)?;
        let audio = istft(&real, &imag, &synthesis, trim..full - trim)?;
        let _ = batch;
        Ok(read_f32(&audio))
    }
}

fn read_f32(array: &MlxArray) -> Vec<f32> {
    match mlxcel_core::try_array_to_raw_bytes(&mlxcel_core::astype(
        array,
        mlxcel_core::dtype::FLOAT32,
    )) {
        Ok(bytes) => bytes
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        Err(_) => Vec::new(),
    }
}

/// Keep only the decode half and transpose PyTorch conv layouts, idempotent on the MLX
/// conversions.
pub fn sanitize(weights: WeightMap) -> WeightMap {
    let mut out = WeightMap::new();
    for (mut name, value) in weights {
        name = name.replace("quantizer.fsq.", "quantizer.");
        if !name.starts_with("decoder.")
            && !name.starts_with("from_quantizer.")
            && !name.starts_with("quantizer.project_out.")
        {
            continue;
        }
        let value = if name.ends_with("conv.conv.weight")
            && mlxcel_core::array_shape(&value).get(1) == Some(&1)
        {
            mlxcel_core::transpose_axes(&value, &[0, 2, 1])
        } else {
            value
        };
        out.insert(name, value);
    }
    out
}

/// `decoder.lfm.*` renamed into the `model.*` layout `Lfm3Model` expects.
fn trunk_weights(weights: &WeightMap) -> WeightMap {
    let mut out = WeightMap::new();
    for (key, value) in weights {
        if let Some(rest) = key.strip_prefix("decoder.lfm.") {
            out.insert(format!("model.{rest}"), mlxcel_core::copy(value));
        }
    }
    out
}

/// The codec subfolder under `model_path`.
pub fn codec_dir(model_path: &Path) -> Result<PathBuf, String> {
    for subfolder in ["audio_tokenizer", "audio_detokenizer"] {
        let dir = model_path.join(subfolder);
        if dir.join("config.json").exists() {
            return Ok(dir);
        }
    }
    Err(format!(
        "LFM3-Audio speech output needs a Liquid codec folder (audio_tokenizer/ or audio_detokenizer/) under {}",
        model_path.display()
    ))
}

/// Load and sanitize the codec, keeping the ISTFT window f32 and casting the
/// rest to bf16.
pub fn load_codec(model_path: &Path) -> Result<LiquidCodec, String> {
    let dir = codec_dir(model_path)?;
    let weights = mlxcel_core::weights::load_weights_from_dir(&dir).map_err(|e| {
        format!(
            "Failed to load Liquid codec weights from {}: {e}",
            dir.display()
        )
    })?;
    let sanitized: WeightMap = sanitize(weights)
        .into_iter()
        .map(|(name, value)| {
            if name == "decoder.istft.window" {
                (name, value)
            } else {
                (
                    name,
                    mlxcel_core::astype(&value, mlxcel_core::dtype::BFLOAT16),
                )
            }
        })
        .collect();
    LiquidCodec::from_weights(&sanitized, CodecConfig::default())
}

#[cfg(test)]
#[path = "codec_tests.rs"]
mod codec_tests;
