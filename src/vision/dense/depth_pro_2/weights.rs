// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

//! Depth Pro 2 weight loading, convolution relayout and exact-shape layers.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use mlxcel_core::layers::{LayerNorm, Linear};
use mlxcel_core::weights::{WeightMap, load_weights_from_dir};
use mlxcel_core::{MlxArray, UniquePtr};

pub type Array = UniquePtr<MlxArray>;

/// Load every tensor of a checkpoint directory and require one floating dtype.
pub fn load(path: &Path) -> Result<WeightMap> {
    let weights = load_weights_from_dir(path)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("load Depth Pro 2 weights from {}", path.display()))?;
    validate_uniform_floating_dtype(&weights)?;
    Ok(weights)
}

fn validate_uniform_floating_dtype(weights: &WeightMap) -> Result<()> {
    let mut target = None;
    let mut keys: Vec<&String> = weights.keys().collect();
    keys.sort();
    for key in keys {
        let value = &weights[key];
        let dtype = mlxcel_core::array_dtype(value);
        ensure!(
            matches!(
                dtype,
                mlxcel_core::dtype::FLOAT32
                    | mlxcel_core::dtype::FLOAT16
                    | mlxcel_core::dtype::BFLOAT16
            ),
            "Depth Pro 2 weight {key} must be floating point"
        );
        let target = *target.get_or_insert(dtype);
        ensure!(
            dtype == target,
            "Depth Pro 2 weight {key} has dtype {dtype}, expected the checkpoint's uniform dtype {target}"
        );
        let shape = mlxcel_core::array_shape(value);
        ensure!(
            !shape.is_empty() && shape.iter().all(|&dim| dim > 0),
            "Depth Pro 2 weight {key} has invalid shape {shape:?}"
        );
    }
    ensure!(target.is_some(), "Depth Pro 2 checkpoint holds no tensors");
    Ok(())
}

fn dims(values: &[usize], key: &str) -> Result<Vec<i32>> {
    values
        .iter()
        .map(|&value| {
            i32::try_from(value)
                .ok()
                .filter(|&value| value > 0)
                .with_context(|| format!("Depth Pro 2 {key} dimension {value} is out of range"))
        })
        .collect()
}

pub fn exact(weights: &WeightMap, key: &str, expected: &[usize]) -> Result<Array> {
    let expected = dims(expected, key)?;
    let value = weights
        .get(key)
        .with_context(|| format!("Depth Pro 2 weight not found: {key}"))?;
    let shape = mlxcel_core::array_shape(value);
    ensure!(
        shape == expected,
        "Depth Pro 2 weight {key} has shape {shape:?}, expected {expected:?}"
    );
    Ok(mlxcel_core::copy(value))
}

fn bias(
    weights: &WeightMap,
    prefix: &str,
    channels: usize,
    present: bool,
) -> Result<Option<Array>> {
    let key = format!("{prefix}.bias");
    if present {
        exact(weights, &key, &[channels]).map(Some)
    } else {
        ensure!(
            !weights.contains_key(&key),
            "Depth Pro 2 bias-free layer {prefix} unexpectedly has a bias"
        );
        Ok(None)
    }
}

pub fn linear(
    weights: &WeightMap,
    prefix: &str,
    input: usize,
    output: usize,
    biased: bool,
) -> Result<Linear> {
    Ok(Linear::new(
        exact(weights, &format!("{prefix}.weight"), &[output, input])?,
        bias(weights, prefix, output, biased)?,
    ))
}

pub fn layer_norm(
    weights: &WeightMap,
    prefix: &str,
    channels: usize,
    eps: f32,
) -> Result<LayerNorm> {
    Ok(LayerNorm::new(
        exact(weights, &format!("{prefix}.weight"), &[channels])?,
        Some(exact(weights, &format!("{prefix}.bias"), &[channels])?),
        eps,
    ))
}

/// Which PyTorch layout a convolution kernel may be stored in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvKind {
    /// `Conv2d`: PyTorch `(O, I, kh, kw)`.
    Conv,
    /// `ConvTranspose2d`: PyTorch `(I, O, kh, kw)`.
    Transposed,
}

/// Upstream `sanitize_convolutions` for one kernel: a kernel already in the
/// MLX `(O, kh, kw, I)` layout is kept, a PyTorch-layout kernel is transposed
/// once, and anything else is an error naming the key. Because the decision is
/// made from the module's own shape, loading an MLX conversion is a no-op and
/// loading a PyTorch checkpoint twice cannot double-transpose.
pub fn relayout_kernel(
    kernel: &MlxArray,
    kind: ConvKind,
    output: usize,
    kernel_size: usize,
    input: usize,
    key: &str,
) -> Result<Array> {
    let mlx = dims(&[output, kernel_size, kernel_size, input], key)?;
    let shape = mlxcel_core::array_shape(kernel);
    if shape == mlx {
        return Ok(mlxcel_core::copy(kernel));
    }
    let (torch, axes) = match kind {
        ConvKind::Conv => (
            dims(&[output, input, kernel_size, kernel_size], key)?,
            [0, 2, 3, 1],
        ),
        ConvKind::Transposed => (
            dims(&[input, output, kernel_size, kernel_size], key)?,
            [1, 2, 3, 0],
        ),
    };
    ensure!(
        shape == torch,
        "Depth Pro 2 weight {key} has shape {shape:?}, expected {mlx:?} (MLX) or {torch:?} (PyTorch)"
    );
    Ok(mlxcel_core::transpose_axes(kernel, &axes))
}

fn kernel(
    weights: &WeightMap,
    prefix: &str,
    kind: ConvKind,
    output: usize,
    kernel_size: usize,
    input: usize,
) -> Result<Array> {
    let key = format!("{prefix}.weight");
    let stored = weights
        .get(&key)
        .with_context(|| format!("Depth Pro 2 weight not found: {key}"))?;
    relayout_kernel(stored, kind, output, kernel_size, input, &key)
}

pub struct Conv2d {
    weight: Array,
    bias: Option<Array>,
    stride: i32,
    padding: i32,
}

impl Conv2d {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        weights: &WeightMap,
        prefix: &str,
        input: usize,
        output: usize,
        kernel_size: usize,
        stride: i32,
        padding: i32,
        biased: bool,
    ) -> Result<Self> {
        Ok(Self {
            weight: kernel(weights, prefix, ConvKind::Conv, output, kernel_size, input)?,
            bias: bias(weights, prefix, output, biased)?,
            stride,
            padding,
        })
    }

    pub fn forward(&self, x: &MlxArray) -> Array {
        let y = mlxcel_core::conv2d(
            x,
            &self.weight,
            self.stride,
            self.stride,
            self.padding,
            self.padding,
            1,
            1,
            1,
        );
        match &self.bias {
            Some(bias) => mlxcel_core::add(&y, bias),
            None => y,
        }
    }
}

/// `nn.ConvTranspose2d(dim, dim, k, stride=k)`, the only form Depth Pro 2 uses.
pub struct ConvTranspose2d {
    weight: Array,
    bias: Option<Array>,
    stride: i32,
}

impl ConvTranspose2d {
    pub fn load(
        weights: &WeightMap,
        prefix: &str,
        channels: usize,
        factor: usize,
        biased: bool,
    ) -> Result<Self> {
        Ok(Self {
            weight: kernel(
                weights,
                prefix,
                ConvKind::Transposed,
                channels,
                factor,
                channels,
            )?,
            bias: bias(weights, prefix, channels, biased)?,
            stride: i32::try_from(factor).context("Depth Pro 2 upsampling factor")?,
        })
    }

    pub fn forward(&self, x: &MlxArray) -> Array {
        let y = mlxcel_core::conv_transpose2d(
            x,
            &self.weight,
            self.stride,
            self.stride,
            0,
            0,
            1,
            1,
            0,
            0,
            1,
        );
        match &self.bias {
            Some(bias) => mlxcel_core::add(&y, bias),
            None => y,
        }
    }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
mod tests;
