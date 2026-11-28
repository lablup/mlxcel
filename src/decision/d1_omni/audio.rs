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

//! Speech to prefix embeddings, ported from mlx-vlm's
//! `mlx_vlm/models/d1_omni/audio.py`.
//!
//! A 16 kHz mono clip (cut to 30 s, padded with silence to 0.5 s) becomes
//! NeMo log-mel features (128 bins every 10 ms) through Nemotron-H Nano
//! Omni's [`NemotronOmniFeatureExtractor`], then the 17-layer FastConformer
//! [`NemotronOmniSoundEncoder`] (8x subsampling), then the two modules
//! d1-omni adds: [`Adapter`] (`linear_2(gelu(linear_1(norm(x))))`) and
//! [`Residual`] (`x + up(gelu(down(ln(x))))`). One prefix embedding per
//! 80 ms of audio. [`sanitize_audio`] maps the checkpoint's NeMo names and
//! torch conv layout onto the encoder's.

use anyhow::{Result, anyhow};
use mlxcel_core::layers::{LayerNorm, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::Value;

use crate::audio::nemotron_h_nano_omni::{
    NemotronOmniAudioConfig, NemotronOmniFeatureExtractor, NemotronOmniSoundEncoder,
};
use crate::decision::DecisionError;
use crate::decision::head_layers::{LAYER_NORM_EPS, gelu};

/// Samples per second, the shortest clip (0.5 s) and the longest (30 s).
pub(crate) const SAMPLE_RATE: usize = 16_000;
pub(crate) const MIN_SAMPLES: usize = 8_000;
pub(crate) const MAX_SECONDS: usize = 30;

/// The refusal of a clip the front end cannot featurize.
pub(crate) const NON_FINITE_AUDIO: &str = "the audio holds non-finite samples (NaN or infinity)";

/// `RENAMES`: NeMo names to the encoder's.
const RENAMES: [(&str, &str); 10] = [
    ("encoder.pre_encode.conv.", "encoder.subsampling.layers."),
    ("encoder.pre_encode.out.", "encoder.subsampling.linear."),
    ("self_attn.linear_q.", "self_attn.q_proj."),
    ("self_attn.linear_k.", "self_attn.k_proj."),
    ("self_attn.linear_v.", "self_attn.v_proj."),
    ("self_attn.linear_out.", "self_attn.o_proj."),
    ("self_attn.linear_pos.", "self_attn.relative_k_proj."),
    ("self_attn.pos_bias_u", "self_attn.bias_u"),
    ("self_attn.pos_bias_v", "self_attn.bias_v"),
    ("conv.batch_norm.", "conv.norm."),
];

/// `sanitize_audio`: `audio.*` keys renamed and their torch convolutions
/// moved to MLX layout (`(out, in/groups, *kernel)` to `(out, *kernel,
/// in/groups)`); kernels are square, 1-D convolutions pointwise (kernel 1)
/// or depthwise (`in/groups` 1). Idempotent, so the MLX conversions pass
/// through unchanged. Other keys are returned as they are.
pub(crate) fn sanitize_audio(weights: WeightMap) -> WeightMap {
    let mut out = WeightMap::new();
    for (key, value) in weights {
        if !key.starts_with("audio.") {
            out.insert(key, value);
            continue;
        }
        if key.ends_with("num_batches_tracked") {
            continue;
        }
        let key = RENAMES
            .iter()
            .fold(key, |key, (old, new)| key.replace(old, new));
        let shape = mlxcel_core::array_shape(&value);
        let value = match shape.len() {
            4 if shape[2] == shape[3] => mlxcel_core::transpose_axes(&value, &[0, 2, 3, 1]),
            3 if shape[if key.contains("pointwise") { 2 } else { 1 }] == 1 => {
                mlxcel_core::transpose_axes(&value, &[0, 2, 1])
            }
            _ => value,
        };
        out.insert(key, value);
    }
    out
}

/// `waveform`: mono 16 kHz samples cut to 30 s and padded with silence to
/// 0.5 s (also when there are none).
pub(crate) fn waveform(samples: &[f32]) -> Vec<f32> {
    let mut clip: Vec<f32> = samples
        .iter()
        .take(MAX_SECONDS * SAMPLE_RATE)
        .copied()
        .collect();
    if clip.len() < MIN_SAMPLES {
        clip.resize(MIN_SAMPLES, 0.0);
    }
    clip
}

/// `nn.Linear` that loads quantized or plain, and `nn.LayerNorm`.
fn linear(weights: &WeightMap, prefix: &str, group_size: i32, bits: i32) -> Result<UnifiedLinear> {
    UnifiedLinear::from_weights(weights, prefix, group_size, bits)
        .map_err(|error| anyhow!("d1-omni audio `{prefix}`: {error}"))
}

fn layer_norm(weights: &WeightMap, prefix: &str) -> Result<LayerNorm> {
    let tensor = |name: &str| {
        weights
            .get(&format!("{prefix}.{name}"))
            .map(|value| mlxcel_core::copy(value))
            .ok_or_else(|| anyhow!("d1-omni audio tensor `{prefix}.{name}` is missing"))
    };
    Ok(LayerNorm::new(
        tensor("weight")?,
        Some(tensor("bias")?),
        LAYER_NORM_EPS,
    ))
}

/// `Adapter`: `linear_2(gelu(linear_1(norm(x))))`, `d_model` to the trunk
/// width.
pub(crate) struct Adapter {
    norm: LayerNorm,
    linear_1: UnifiedLinear,
    linear_2: UnifiedLinear,
}

impl Adapter {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let hidden = gelu(&self.linear_1.forward(&self.norm.forward(x)));
        self.linear_2.forward(&hidden)
    }
}

/// `Residual`: `x + up(gelu(down(ln(x))))`.
pub(crate) struct Residual {
    ln: LayerNorm,
    down: UnifiedLinear,
    up: UnifiedLinear,
}

impl Residual {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let hidden = gelu(&self.down.forward(&self.ln.forward(x)));
        mlxcel_core::add(x, &self.up.forward(&hidden))
    }
}

/// `audio_config` mapped onto the Parakeet encoder config upstream builds
/// (`ParakeetConfig(...)` in `Audio.__init__`); every other field keeps
/// its default.
pub(crate) fn encoder_config(config: &Value) -> NemotronOmniAudioConfig {
    let get = |key: &str, default: usize| {
        config
            .get(key)
            .and_then(Value::as_u64)
            .map_or(default, |value| value as usize)
    };
    let d_model = get("d_model", 512);
    NemotronOmniAudioConfig {
        hidden_size: d_model,
        num_attention_heads: get("n_heads", 8),
        num_hidden_layers: get("n_layers", 17),
        intermediate_size: d_model * get("ff_expansion_factor", 4),
        attention_bias: true,
        convolution_bias: true,
        conv_kernel_size: get("conv_kernel_size", 9),
        subsampling_conv_channels: get("subsampling_conv_channels", 256),
        num_mel_bins: get("feat_in", 128),
        // Upstream's subsampling convolutions carry biases.
        subsampling_conv_bias: true,
        ..NemotronOmniAudioConfig::default()
    }
}

/// The audio tower: front end, encoder, adapter and residual.
pub(crate) struct Audio {
    config: NemotronOmniAudioConfig,
    frontend: NemotronOmniFeatureExtractor,
    encoder: NemotronOmniSoundEncoder,
    adapter: Adapter,
    residual: Residual,
    dtype: i32,
}

impl Audio {
    /// Build from sanitized `audio.*` weights.
    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &Value,
        group_size: i32,
        bits: i32,
    ) -> Result<Self> {
        let config = encoder_config(config);
        let encoder =
            NemotronOmniSoundEncoder::from_weights(weights, "audio", &config, group_size, bits)
                .map_err(|error| anyhow!("loading the d1-omni audio encoder: {error}"))?;
        let adapter = Adapter {
            norm: layer_norm(weights, "audio.adapter.norm")?,
            linear_1: linear(weights, "audio.adapter.linear_1", group_size, bits)?,
            linear_2: linear(weights, "audio.adapter.linear_2", group_size, bits)?,
        };
        let residual = Residual {
            ln: layer_norm(weights, "audio.residual.ln")?,
            down: linear(weights, "audio.residual.down", group_size, bits)?,
            up: linear(weights, "audio.residual.up", group_size, bits)?,
        };
        let dtype = weights
            .get("audio.adapter.norm.weight")
            .map_or(mlxcel_core::dtype::FLOAT32, |weight| {
                mlxcel_core::array_dtype(weight)
            });
        Ok(Self {
            // mlx-vlm's front end runs on current mlx-audio's STFT (symmetric
            // Hann, `1 + len / hop` frames); the shared default differs.
            frontend: NemotronOmniFeatureExtractor::new(&config).with_mlx_audio_stft(),
            config,
            encoder,
            adapter,
            residual,
            dtype,
        })
    }

    /// Prefix positions a clip of `samples` samples takes.
    pub(crate) fn prefix_length(&self, samples: usize) -> usize {
        let clip = samples.clamp(MIN_SAMPLES, MAX_SECONDS * SAMPLE_RATE);
        let frames = clip / self.frontend.hop_length();
        self.config.subsampling_output_length(frames)
    }

    /// `Audio.__call__`: one clip to `[P, D]` prefix embeddings, `P` the
    /// encoder's valid frames.
    ///
    /// A clip whose log-mel features are not all finite (a NaN or infinite
    /// sample within the 30 s read) is [`DecisionError::InvalidInput`]: upstream would score it as NaN, which
    /// the shared result check could only report as an internal error.
    pub(crate) fn forward(&self, samples: &[f32]) -> Result<UniquePtr<MlxArray>, DecisionError> {
        let clip = waveform(samples);
        let features = self.frontend.extract_batch(&[&clip]);
        if !features.features.iter().all(|value| value.is_finite()) {
            return Err(DecisionError::InvalidInput(NON_FINITE_AUDIO.to_string()));
        }
        let mel = mlxcel_core::from_slice_f32(&features.features, &features.features_shape);
        let mel = mlxcel_core::astype(&mel, self.dtype);
        let mask =
            mlxcel_core::from_slice_i32(&features.attention_mask, &features.attention_mask_shape);
        let hidden = self
            .encoder
            .forward(&mel, Some(&mask))
            .map_err(|error| DecisionError::Internal(format!("d1-omni audio: {error}")))?;
        let frames: i32 = features.attention_mask.iter().sum();
        let valid = self
            .config
            .subsampling_output_length(usize::try_from(frames).unwrap_or(0));
        let shape = mlxcel_core::array_shape(&hidden);
        let valid = (valid as i32).min(shape[1]);
        let kept = mlxcel_core::slice(&hidden, &[0, 0, 0], &[1, valid, shape[2]]);
        let prefix = self.residual.forward(&self.adapter.forward(&kept));
        Ok(mlxcel_core::squeeze_axis(&prefix, 0))
    }
}

#[cfg(test)]
#[path = "audio_tests.rs"]
mod tests;
