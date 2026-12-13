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
// Ported from ACE-Music-V1-Flash (`acemusic/backend/mlx/audio_decoder.py`),
// Apache License 2.0; see NOTICE.

//! The convolutional network from latents to a complex spectrum.
//!
//! Tensors are `[batch, time, frequency, channels]`.

use mlxcel_core::layers::Linear;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::config::{BASE_BINS, BASE_CHANNELS, BlockSpec, DecoderConfig, PRE_SPLIT, STREAM_BLOCKS};
use crate::audio::snake::snake_fused;

/// Takes named tensors out of the checkpoint, checking shapes and casting.
pub(super) struct Loader {
    weights: WeightMap,
    dtype: i32,
}

impl Loader {
    pub(super) fn new(weights: WeightMap, dtype: i32) -> Self {
        Self { weights, dtype }
    }

    /// The evaluated tensor `name`, which must have `shape`.
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<UniquePtr<MlxArray>, String> {
        let stored = self
            .weights
            .remove(name)
            .ok_or_else(|| format!("decoder weight {name} is missing"))?;
        let actual = mlxcel_core::array_shape(&stored);
        if !actual.iter().map(|&d| d as usize).eq(shape.iter().copied()) {
            return Err(format!(
                "decoder weight {name} has shape {actual:?}, expected {shape:?}"
            ));
        }
        let dtype = mlxcel_core::array_dtype(&stored);
        if ![
            mlxcel_core::dtype::FLOAT32,
            mlxcel_core::dtype::FLOAT16,
            mlxcel_core::dtype::BFLOAT16,
        ]
        .contains(&dtype)
        {
            return Err(format!("decoder weight {name} is not a float tensor"));
        }
        let value = mlxcel_core::astype(&stored, self.dtype);
        mlxcel_core::try_eval(&value)
            .map_err(|e| format!("decoder weight {name} failed to load: {e}"))?;
        Ok(value)
    }

    fn linear(&mut self, name: &str, output: usize, input: usize) -> Result<Linear, String> {
        Ok(Linear::new(
            self.take(&format!("{name}.weight"), &[output, input])?,
            Some(self.take(&format!("{name}.bias"), &[output])?),
        ))
    }

    /// Reject tensors nothing asked for: they mean a different network.
    pub(super) fn finish(self) -> Result<(), String> {
        match self.weights.keys().min() {
            Some(name) => Err(format!("unexpected decoder weight {name}")),
            None => Ok(()),
        }
    }
}

fn eval(x: &MlxArray, stage: &str) -> Result<(), String> {
    mlxcel_core::try_eval(x).map_err(|e| format!("decoder {stage} failed: {e}"))
}

/// Snake factors of one activation, shaped to broadcast against its input.
struct Activation {
    alpha: UniquePtr<MlxArray>,
    inverse_beta: UniquePtr<MlxArray>,
}

impl Activation {
    /// Factors per channel, the last axis.
    fn per_channel(loader: &mut Loader, name: &str, channels: usize) -> Result<Self, String> {
        Ok(Self {
            alpha: loader.take(&format!("{name}.alpha"), &[channels])?,
            inverse_beta: loader.take(&format!("{name}.inverse_beta"), &[channels])?,
        })
    }

    /// Factors per frequency bin, the axis before the channels.
    fn per_bin(loader: &mut Loader, name: &str, bins: usize) -> Result<Self, String> {
        let factors = Self::per_channel(loader, name, bins)?;
        Ok(Self {
            alpha: mlxcel_core::reshape(&factors.alpha, &[bins as i32, 1]),
            inverse_beta: mlxcel_core::reshape(&factors.inverse_beta, &[bins as i32, 1]),
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        snake_fused(x, &self.alpha, &self.inverse_beta)
    }
}

/// Residual 1-D bottleneck from latent channels to the folded feature map.
pub(super) struct Bottleneck {
    act: Activation,
    conv1: Linear,
    act2: Activation,
    conv2: Linear,
    shortcut: Linear,
}

impl Bottleneck {
    pub(super) fn load(loader: &mut Loader, input: usize, output: usize) -> Result<Self, String> {
        let name = "bottleneck_block";
        Ok(Self {
            act: Activation::per_channel(loader, &format!("{name}.act"), input)?,
            conv1: loader.linear(&format!("{name}.conv1"), output, input)?,
            act2: Activation::per_channel(loader, &format!("{name}.act2"), output)?,
            conv2: loader.linear(&format!("{name}.conv2"), output, output)?,
            shortcut: loader.linear(&format!("{name}.shortcut"), output, input)?,
        })
    }

    /// `[B, frames, input]` to `[B, frames, output]`.
    pub(super) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let y = self.conv1.forward(&self.act.forward(x));
        let y = self.conv2.forward(&self.act2.forward(&y));
        mlxcel_core::add(&y, &self.shortcut.forward(x))
    }
}

/// Residual block that upsamples time and frequency by its strides.
pub(super) struct UpsampleBlock {
    time_stride: i32,
    frequency_stride: i32,
    act: Activation,
    /// Reversed along both kernel axes, see [`Self::conv1`].
    conv1_weight: UniquePtr<MlxArray>,
    conv1_bias: UniquePtr<MlxArray>,
    transposed_weight: UniquePtr<MlxArray>,
    /// Padding of the transposed convolution per axis, `(kernel - stride) / 2`.
    padding: [i32; 2],
    transposed_bias: UniquePtr<MlxArray>,
    projection: Linear,
}

/// `[O, H, W, I]` kernel reversed along H and W, evaluated.
fn reverse_kernel(weight: UniquePtr<MlxArray>) -> Result<UniquePtr<MlxArray>, String> {
    let shape = mlxcel_core::array_shape(&weight);
    let mut reversed = weight;
    for axis in [1, 2] {
        let order: Vec<i32> = (0..shape[axis as usize]).rev().collect();
        let order = mlxcel_core::from_slice_i32(&order, &[order.len() as i32]);
        reversed = mlxcel_core::take(&reversed, &order, axis);
    }
    let reversed = mlxcel_core::contiguous(&reversed, false);
    eval(&reversed, "kernel reversal")?;
    Ok(reversed)
}

/// Kernel length of a transposed convolution along one axis.
const fn transposed_kernel(stride: usize) -> usize {
    if stride == 1 { 3 } else { 2 * stride }
}

impl UpsampleBlock {
    /// Load the block `name`, whose input has `bins` bins and `input` channels.
    pub(super) fn load(
        loader: &mut Loader,
        name: &str,
        spec: BlockSpec,
        bins: usize,
        input: usize,
        output: usize,
    ) -> Result<Self, String> {
        let kernel = [spec.time_stride, spec.frequency_stride].map(transposed_kernel);
        let conv1 = loader.take(&format!("{name}.conv1.weight"), &[output, 3, 3, input])?;
        Ok(Self {
            time_stride: spec.time_stride as i32,
            frequency_stride: spec.frequency_stride as i32,
            act: Activation::per_bin(loader, &format!("{name}.act"), bins)?,
            conv1_weight: reverse_kernel(conv1)?,
            conv1_bias: loader.take(&format!("{name}.conv1.bias"), &[output])?,
            transposed_weight: loader.take(
                &format!("{name}.transposed_conv.weight"),
                &[output, kernel[0], kernel[1], output],
            )?,
            padding: [
                ((kernel[0] - spec.time_stride) / 2) as i32,
                ((kernel[1] - spec.frequency_stride) / 2) as i32,
            ],
            transposed_bias: loader.take(&format!("{name}.transposed_conv.bias"), &[output])?,
            projection: loader.linear(&format!("{name}.projection"), output, input)?,
        })
    }

    /// 3x3 convolution with padding 1.
    ///
    /// A stride-1 transposed convolution with the reversed kernel is the same
    /// convolution, but MLX computes it directly, while `conv2d` would take
    /// Winograd on these shapes. In FP16 Winograd costs about 8 dB of
    /// signal-to-noise ratio on the PCM and about 2 GB more peak memory, for
    /// about 15% less time (#3941). MLX's switch, `MLX_CONV_WINOGRAD`, is
    /// process-wide and would change other models.
    fn conv1(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let y = mlxcel_core::conv_transpose2d(x, &self.conv1_weight, 1, 1, 1, 1, 1, 1, 0, 0, 1);
        mlxcel_core::add(&y, &self.conv1_bias)
    }

    /// `[B, T, F, input]` to `[B, T * time_stride, F * frequency_stride, output]`.
    pub(super) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (batch, time, bins) = (shape[0], shape[1], shape[2]);
        // A 1x1 projection commutes with nearest upsampling, so it runs at the
        // input resolution and is broadcast over the upsampled positions.
        let shortcut = mlxcel_core::add(&self.projection.forward(x), &self.transposed_bias);
        let y = self.act.forward(x);
        let y = self.conv1(&y);
        let y = self.act.forward(&y);
        // Splitting this into one convolution per output phase, as upstream does,
        // was 5% faster per song and raised peak memory by 1 GB (#3941).
        let y = mlxcel_core::conv_transpose2d(
            &y,
            &self.transposed_weight,
            self.time_stride,
            self.frequency_stride,
            self.padding[0],
            self.padding[1],
            1,
            1,
            0,
            0,
            1,
        );
        let y = mlxcel_core::reshape(
            &y,
            &[
                batch,
                time,
                self.time_stride,
                bins,
                self.frequency_stride,
                -1,
            ],
        );
        let shortcut = mlxcel_core::reshape(&shortcut, &[batch, time, 1, bins, 1, -1]);
        mlxcel_core::reshape(
            &mlxcel_core::add(&y, &shortcut),
            &[
                batch,
                time * self.time_stride,
                bins * self.frequency_stride,
                -1,
            ],
        )
    }
}

/// The whole network, latents to the real and imaginary spectrum parts.
pub(super) struct Network {
    bottleneck: Bottleneck,
    pre_split: UpsampleBlock,
    stream: Vec<UpsampleBlock>,
    output_weight: UniquePtr<MlxArray>,
    output_bias: UniquePtr<MlxArray>,
}

impl Network {
    pub(super) fn load(loader: &mut Loader, config: &DecoderConfig) -> Result<Self, String> {
        let width = config.width;
        let mut channels = BASE_CHANNELS * width;
        let mut bins = BASE_BINS;
        let bottleneck = Bottleneck::load(loader, config.latent_channels, channels * bins)?;
        let pre_split = UpsampleBlock::load(
            loader,
            "pre_split_block",
            PRE_SPLIT,
            bins,
            channels,
            PRE_SPLIT.channels * width,
        )?;
        channels = PRE_SPLIT.channels * width / 2;
        let mut stream = Vec::with_capacity(STREAM_BLOCKS.len());
        for (index, spec) in STREAM_BLOCKS.into_iter().enumerate() {
            let output = spec.channels * width;
            let name = format!("decoder_stream.{index}");
            stream.push(UpsampleBlock::load(
                loader, &name, spec, bins, channels, output,
            )?);
            channels = output;
            bins *= spec.frequency_stride;
        }
        Ok(Self {
            bottleneck,
            pre_split,
            stream,
            output_weight: loader.take("output_conv.weight", &[2, 7, 7, channels])?,
            output_bias: loader.take("output_conv.bias", &[2])?,
        })
    }

    /// Latents `[frames, latent_channels]` to `[2, 4 * frames, bins, 2]`: the
    /// left and the right channel on the batch axis, the real and the imaginary
    /// part last.
    ///
    /// Each block is evaluated before the next one is built, which releases its
    /// intermediates.
    pub(super) fn forward(&self, latent: &MlxArray) -> Result<UniquePtr<MlxArray>, String> {
        let frames = mlxcel_core::array_shape(latent)[0];
        let x = self.bottleneck.forward(latent);
        // Channels are stored as groups of `BASE_BINS` frequency bins.
        let x = mlxcel_core::reshape(&x, &[1, frames, -1, BASE_BINS as i32]);
        let x = mlxcel_core::transpose_axes(&x, &[0, 1, 3, 2]);
        eval(&x, "bottleneck")?;
        let x = self.pre_split.forward(&x);
        // Half of the channels are the left stream, the other half the right;
        // they share every later weight.
        let shape = mlxcel_core::array_shape(&x);
        let half = shape[3] / 2;
        let left = mlxcel_core::slice_last_dim(&x, 0, half);
        let right = mlxcel_core::slice_last_dim(&x, half, shape[3]);
        let mut x = mlxcel_core::concatenate(&left, &right, 0);
        eval(&x, "pre-split block")?;
        for (index, block) in self.stream.iter().enumerate() {
            x = block.forward(&x);
            eval(&x, &format!("stream block {index}"))?;
        }
        Ok(self.output(&x))
    }

    /// The output convolution.
    pub(super) fn output(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let y = mlxcel_core::conv2d(x, &self.output_weight, 1, 1, 3, 3, 1, 1, 1);
        mlxcel_core::add(&y, &self.output_bias)
    }
}
