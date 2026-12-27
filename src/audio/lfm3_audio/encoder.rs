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
// Adapted from mlx-vlm's LFM3-Audio (`lfm3_audio/audio.py`), MIT project;
// see NOTICE.

//! LFM3-Audio speech-to-backbone embeddings: three stride-2 convolutions over
//! the (mel, time) plane, the 17-layer LFM2 trunk run causally under a 32-key
//! window, and a LayerNorm/GELU projector that emits one backbone embedding per
//! eight feature frames.

use super::config::{ENCODER_STRIDE, EncoderGeometry, Lfm3AudioConfig, NUM_MEL_BINS};
use crate::models::lfm2::Lfm2Model;
use mlxcel_core::layers::{LayerNorm, Linear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

fn get(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Missing LFM3-Audio weight: {name}"))
}

/// Activate in f32 and round once back to the input dtype, as the reference
/// does for the convolutional SiLU.
fn silu_f32(x: &MlxArray) -> UniquePtr<MlxArray> {
    let dtype = mlxcel_core::array_dtype(x);
    let wide = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::astype(&mlxcel_core::silu(&wide), dtype)
}

fn gelu_f32(x: &MlxArray) -> UniquePtr<MlxArray> {
    let dtype = mlxcel_core::array_dtype(x);
    let wide = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::astype(&mlxcel_core::gelu(&wide), dtype)
}

/// Zero time frames at or past each clip's valid length.
fn mask_time(x: &MlxArray, lengths: &[usize]) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let time = shape[2];
    let arange = mlxcel_core::arange_i32(0, time, 1);
    let lengths = mlxcel_core::from_slice_i32(
        &lengths.iter().map(|&l| l as i32).collect::<Vec<_>>(),
        &[shape[0]],
    );
    let lengths = mlxcel_core::reshape(&lengths, &[shape[0], 1]);
    let keep = mlxcel_core::less(&arange, &lengths);
    let keep = mlxcel_core::astype(&keep, mlxcel_core::array_dtype(x));
    let keep = mlxcel_core::reshape(&keep, &[shape[0], 1, time, 1]);
    mlxcel_core::multiply(x, &keep)
}

fn conv2d(
    x: &MlxArray,
    weight: &MlxArray,
    stride: i32,
    padding: i32,
    groups: i32,
) -> UniquePtr<MlxArray> {
    mlxcel_core::conv2d(x, weight, stride, stride, padding, padding, 1, 1, groups)
}

/// The three-convolution downsampler over NHWC `[B, mel, time, C]`.
struct Downsampler {
    conv_in: UniquePtr<MlxArray>,
    conv_in_bias: Option<UniquePtr<MlxArray>>,
    conv_mid: UniquePtr<MlxArray>,
    conv_mid_bias: Option<UniquePtr<MlxArray>>,
    lin_mid: UniquePtr<MlxArray>,
    lin_mid_bias: Option<UniquePtr<MlxArray>>,
    conv_end: UniquePtr<MlxArray>,
    conv_end_bias: Option<UniquePtr<MlxArray>>,
    lin_end: UniquePtr<MlxArray>,
    lin_end_bias: Option<UniquePtr<MlxArray>>,
    lin_out: Linear,
    channels: usize,
}

impl Downsampler {
    fn from_weights(weights: &WeightMap, geometry: &EncoderGeometry) -> Result<Self, String> {
        let p = "audio_tower.downsample";
        Ok(Self {
            conv_in: get(weights, &format!("{p}.conv_in.weight"))?,
            conv_in_bias: weights
                .get(&format!("{p}.conv_in.bias"))
                .map(|w| mlxcel_core::copy(w)),
            conv_mid: get(weights, &format!("{p}.conv_mid.weight"))?,
            conv_mid_bias: weights
                .get(&format!("{p}.conv_mid.bias"))
                .map(|w| mlxcel_core::copy(w)),
            lin_mid: get(weights, &format!("{p}.lin_mid.weight"))?,
            lin_mid_bias: weights
                .get(&format!("{p}.lin_mid.bias"))
                .map(|w| mlxcel_core::copy(w)),
            conv_end: get(weights, &format!("{p}.conv_end.weight"))?,
            conv_end_bias: weights
                .get(&format!("{p}.conv_end.bias"))
                .map(|w| mlxcel_core::copy(w)),
            lin_end: get(weights, &format!("{p}.lin_end.weight"))?,
            lin_end_bias: weights
                .get(&format!("{p}.lin_end.bias"))
                .map(|w| mlxcel_core::copy(w)),
            lin_out: Linear::from_weights(weights, &format!("{p}.lin_out"))?,
            channels: geometry.dim_conv,
        })
    }

    fn conv_with_bias(
        &self,
        x: &MlxArray,
        weight: &MlxArray,
        bias: &Option<UniquePtr<MlxArray>>,
        stride: i32,
        padding: i32,
        groups: i32,
    ) -> UniquePtr<MlxArray> {
        let dtype = mlxcel_core::array_dtype(weight);
        let x = mlxcel_core::astype(x, dtype);
        let out = conv2d(&x, weight, stride, padding, groups);
        match bias {
            Some(bias) => {
                let bias = mlxcel_core::reshape(bias, &[1, 1, 1, -1]);
                mlxcel_core::add(&out, &bias)
            }
            None => out,
        }
    }

    /// `[B, 128, T, 1]` features and per-clip valid frame counts ->
    /// `[B, ceil(T / 8), channels * 16]` flattened rows.
    fn forward(&self, features: &MlxArray, lengths: &[usize]) -> UniquePtr<MlxArray> {
        let mut lengths: Vec<usize> = lengths.to_vec();
        let x = mlxcel_core::astype(features, mlxcel_core::array_dtype(&self.conv_in));
        let x = mask_time(&x, &lengths);

        let x = self.conv_with_bias(&x, &self.conv_in, &self.conv_in_bias, 2, 1, 1);
        let x = silu_f32(&x);
        lengths.iter_mut().for_each(|l| *l = l.div_ceil(2));
        let x = mask_time(&x, &lengths);

        let x = self.conv_with_bias(
            &x,
            &self.conv_mid,
            &self.conv_mid_bias,
            2,
            1,
            self.channels as i32,
        );
        let x = self.conv_with_bias(&x, &self.lin_mid, &self.lin_mid_bias, 1, 0, 1);
        let x = silu_f32(&x);
        lengths.iter_mut().for_each(|l| *l = l.div_ceil(2));
        let x = mask_time(&x, &lengths);

        let x = self.conv_with_bias(
            &x,
            &self.conv_end,
            &self.conv_end_bias,
            2,
            1,
            self.channels as i32,
        );
        let x = self.conv_with_bias(&x, &self.lin_end, &self.lin_end_bias, 1, 0, 1);
        let x = silu_f32(&x);

        // Flatten (channel, mel) channel-major, as the reference does:
        // transpose (B, F, T, C) -> (B, T, C, F), then reshape to C * F.
        let shape = mlxcel_core::array_shape(&x);
        let (batch, freq, time, channels) = (shape[0], shape[1], shape[2], shape[3]);
        let x = mlxcel_core::transpose_axes(&x, &[0, 2, 3, 1]);
        let x = mlxcel_core::reshape(&x, &[batch, time, channels * freq]);
        let dtype = mlxcel_core::array_dtype(&self.lin_out.weight);
        let x = mlxcel_core::astype(&x, dtype);
        self.lin_out.forward(&x)
    }
}

/// The LayerNorm/GELU projector.
struct Projector {
    norm: LayerNorm,
    linear_1: Linear,
    linear_2: Linear,
}

impl Projector {
    fn from_weights(weights: &WeightMap) -> Result<Self, String> {
        let norm = LayerNorm::new(
            get(weights, "audio_projector.layer_norm.weight")?,
            Some(get(weights, "audio_projector.layer_norm.bias")?),
            1e-5,
        );
        Ok(Self {
            norm,
            linear_1: Linear::from_weights(weights, "audio_projector.linear_1")?,
            linear_2: Linear::from_weights(weights, "audio_projector.linear_2")?,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let h = self.norm.forward(x);
        let dtype = mlxcel_core::array_dtype(&self.linear_1.weight);
        let h = self.linear_1.forward(&mlxcel_core::astype(&h, dtype));
        let h = gelu_f32(&h);
        self.linear_2.forward(&h)
    }
}

/// The full audio encoder: downsampler, LFM2 trunk and projector.
pub struct AudioEncoder {
    downsampler: Downsampler,
    trunk: Lfm2Model,
    projector: Projector,
    window: i32,
    hidden: i32,
}

impl AudioEncoder {
    /// Build from the sanitized checkpoint weights (`audio_tower.*`,
    /// `audio_projector.*`).
    pub fn from_weights(weights: &WeightMap, config: &Lfm3AudioConfig) -> Result<Self, String> {
        let downsampler = Downsampler::from_weights(weights, &config.encoder)?;
        let trunk_weights = trunk_weight_map(weights);
        let trunk = Lfm2Model::from_hidden_weights(config.encoder_text.clone(), trunk_weights)?;
        let projector = Projector::from_weights(weights)?;
        Ok(Self {
            downsampler,
            trunk,
            projector,
            window: config.encoder.sliding_window,
            hidden: config.encoder.dim_out as i32,
        })
    }

    /// `input_features` `[B, 128, T]` (mel-major, zero-padded) and per-clip
    /// valid frame counts -> projected rows `[sum ceil(len / 8), backbone_hidden]`
    /// for the backbone embedding merge.
    pub fn forward(
        &self,
        input_features: &MlxArray,
        lengths: &[usize],
        backbone_dtype: i32,
    ) -> Result<UniquePtr<MlxArray>, String> {
        if lengths.is_empty() {
            return Err("LFM3-Audio encoder received no clips".into());
        }
        let shape = mlxcel_core::array_shape(input_features);
        if shape.len() != 3 || shape[1] as usize != NUM_MEL_BINS {
            return Err(format!(
                "LFM3-Audio input_features must be [B, {NUM_MEL_BINS}, T], got {shape:?}"
            ));
        }
        if lengths.len() != shape[0] as usize {
            return Err(format!(
                "LFM3-Audio feature lengths {} do not match batch {}",
                lengths.len(),
                shape[0]
            ));
        }
        // (B, mel, T) -> (B, mel, T, 1) NHWC.
        let features = mlxcel_core::reshape(input_features, &[shape[0], shape[1], shape[2], 1]);
        let downsampled = self.downsampler.forward(&features, lengths);

        let time = mlxcel_core::array_shape(&downsampled)[1];
        let attention_mask = (time > 1).then(|| {
            mlxcel_core::utils::create_causal_mask_with_window_full(time, 0, Some(self.window))
        });
        let hidden = self
            .trunk
            .forward_hidden_with_mask(&downsampled, attention_mask.as_deref());

        // Keep the first ceil(len / 8) rows of each clip, in clip order.
        let mut rows: Option<UniquePtr<MlxArray>> = None;
        for (batch, &frames) in lengths.iter().enumerate() {
            let keep = (frames.div_ceil(ENCODER_STRIDE)).min(time as usize);
            if keep == 0 {
                continue;
            }
            let batch = batch as i32;
            let piece = mlxcel_core::slice(
                &hidden,
                &[batch, 0, 0],
                &[batch + 1, keep as i32, self.hidden],
            );
            let piece = mlxcel_core::reshape(&piece, &[keep as i32, self.hidden]);
            rows = Some(match rows {
                None => piece,
                Some(acc) => mlxcel_core::concatenate(&acc, &piece, 0),
            });
        }
        let rows = rows.ok_or_else(|| "LFM3-Audio encoder produced no rows".to_string())?;
        let rows = mlxcel_core::astype(&rows, backbone_dtype);
        Ok(self.projector.forward(&rows))
    }
}

/// Rename `audio_tower.lfm.*` into the `model.*` layout `Lfm2Model` expects.
/// The MLP `w1/w2/w3` rename and the conv transpose stay in the shared LFM2
/// sanitizer.
fn trunk_weight_map(weights: &WeightMap) -> WeightMap {
    let mut out = WeightMap::new();
    for (key, value) in weights {
        if let Some(rest) = key.strip_prefix("audio_tower.lfm.") {
            out.insert(format!("model.{rest}"), mlxcel_core::copy(value));
        }
    }
    out
}

#[cfg(test)]
#[path = "encoder_tests.rs"]
pub(super) mod encoder_tests;
