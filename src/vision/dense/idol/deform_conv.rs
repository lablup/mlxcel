// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! Convolutions for IDOL's BiRefNet: plain NHWC convolution, inference batch
//! norm, and the modulated deformable convolution of its ASPP blocks
//! (mlx-vlm `mlx_vlm/models/idol/birefnet.py`: `bilinear_sample`,
//! `_DeformableConv2d`), adapted from speridlabs/idol-sdk (Apache-2.0).
//!
//! The deformable convolution samples with bilinear gathers, so background
//! removal needs no torchvision or CUDA extension.
use super::layers::{Array, F32, add_scalar, cast, mul_scalar, scalar, tensor};
use anyhow::{Result, ensure};
use mlxcel_core::{self as mx, MlxArray, weights::WeightMap};

/// NHWC convolution with a PyTorch `[O, I, kh, kw]` checkpoint weight.
pub(super) struct Conv2d {
    /// MLX layout `[O, kh, kw, I]`, f32.
    pub(super) weight: Array,
    bias: Option<Array>,
    stride: i32,
    padding: i32,
}

impl Conv2d {
    pub(super) fn load(
        w: &WeightMap,
        prefix: &str,
        input: i32,
        output: i32,
        kernel: i32,
        stride: i32,
        padding: i32,
        bias: bool,
    ) -> Result<Self> {
        let weight = tensor(w, &format!("{prefix}.weight"), F32)?;
        let shape = mx::array_shape(&weight);
        ensure!(
            shape == [output, input, kernel, kernel],
            "IDOL conv {prefix}: expected [{output}, {input}, {kernel}, {kernel}], got {shape:?}"
        );
        let bias_key = format!("{prefix}.bias");
        ensure!(
            w.contains_key(&bias_key) == bias,
            "IDOL conv {prefix}: expected bias={bias}"
        );
        let bias = bias.then(|| tensor(w, &bias_key, F32)).transpose()?;
        if let Some(bias) = &bias {
            ensure!(
                mx::array_shape(bias) == [output],
                "IDOL conv {prefix}: bad bias shape"
            );
        }
        Ok(Self {
            weight: mx::transpose_axes(&weight, &[0, 2, 3, 1]),
            bias,
            stride,
            padding,
        })
    }

    pub(super) fn out_channels(&self) -> i32 {
        mx::array_shape(&self.weight)[0]
    }

    pub(super) fn forward(&self, x: &MlxArray) -> Result<Array> {
        let (s, p) = (self.stride, self.padding);
        let y = mx::try_conv2d(x, &self.weight, s, s, p, p, 1, 1, 1)?;
        Ok(match &self.bias {
            Some(bias) => mx::add(&y, bias),
            None => y,
        })
    }
}

/// `nn.BatchNorm` in inference: `(x - mean) * rsqrt(var + eps) * weight + bias`.
pub(super) struct BatchNorm {
    mean: Array,
    inv_std: Array,
    weight: Array,
    bias: Array,
}

impl BatchNorm {
    pub(super) fn load(w: &WeightMap, prefix: &str, channels: i32) -> Result<Self> {
        let get = |name: &str| -> Result<Array> {
            let value = tensor(w, &format!("{prefix}.{name}"), F32)?;
            ensure!(
                mx::array_shape(&value) == [channels],
                "IDOL batch norm {prefix}.{name} must have {channels} channels"
            );
            Ok(value)
        };
        let var = get("running_var")?;
        Ok(Self {
            mean: get("running_mean")?,
            inv_std: mx::rsqrt(&add_scalar(&var, 1e-5)),
            weight: get("weight")?,
            bias: get("bias")?,
        })
    }

    pub(super) fn forward(&self, x: &MlxArray) -> Array {
        let h = mx::multiply(&mx::subtract(x, &self.mean), &self.inv_std);
        mx::add(&mx::multiply(&self.weight, &h), &self.bias)
    }
}

/// Bilinear samples of NHWC `x` at fractional rows `y` and columns `xx`
/// (same shape `[B, ...]`), zero outside the image: `[B, ..., C]`.
pub(super) fn bilinear_sample(x: &MlxArray, y: &MlxArray, xx: &MlxArray) -> Array {
    let s = mx::array_shape(x);
    let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
    let y0f = mx::floor(y);
    let x0f = mx::floor(xx);
    let dy = cast(&mx::subtract(y, &y0f), mx::array_dtype(x));
    let dx = cast(&mx::subtract(xx, &x0f), mx::array_dtype(x));
    let y0 = mx::astype(&y0f, mx::dtype::INT32);
    let x0 = mx::astype(&x0f, mx::dtype::INT32);
    let rank = mx::array_shape(y).len();
    let mut batch_shape = vec![1; rank];
    batch_shape[0] = b;
    let batch = mx::reshape(
        &mx::multiply(
            &mx::arange_i32(0, b, 1),
            &mx::full_f32(&[], (h * w) as f32, mx::dtype::INT32),
        ),
        &batch_shape,
    );
    let flat = mx::reshape(x, &[-1, c]);
    let int = |v: i32| mx::full_f32(&[], v as f32, mx::dtype::INT32);
    let gather = |yi: &MlxArray, xi: &MlxArray| {
        let valid = mx::logical_and(
            &mx::logical_and(&mx::greater_equal(yi, &int(0)), &mx::less(yi, &int(h))),
            &mx::logical_and(&mx::greater_equal(xi, &int(0)), &mx::less(xi, &int(w))),
        );
        let row = mx::clip(yi, &int(0), &int(h - 1));
        let column = mx::clip(xi, &int(0), &int(w - 1));
        let index = mx::add(&mx::add(&batch, &mx::multiply(&row, &int(w))), &column);
        let values = mx::take(&flat, &index, 0);
        mx::multiply(
            &values,
            &mx::expand_dims(&mx::astype(&valid, mx::array_dtype(x)), -1),
        )
    };
    let one = |v: &MlxArray| mx::subtract(&scalar(1.0, mx::array_dtype(v)), v);
    let weight = |a: &MlxArray, bw: &MlxArray| mx::expand_dims(&mx::multiply(a, bw), -1);
    let y1 = mx::add(&y0, &int(1));
    let x1 = mx::add(&x0, &int(1));
    let terms = [
        mx::multiply(&gather(&y0, &x0), &weight(&one(&dy), &one(&dx))),
        mx::multiply(&gather(&y1, &x0), &weight(&dy, &one(&dx))),
        mx::multiply(&gather(&y0, &x1), &weight(&one(&dy), &dx)),
        mx::multiply(&gather(&y1, &x1), &weight(&dy, &dx)),
    ];
    let sum = mx::add(&terms[0], &terms[1]);
    let sum = mx::add(&sum, &terms[2]);
    mx::add(&sum, &terms[3])
}

/// Modulated deformable convolution (DCNv2): learned per-tap offsets and a
/// `2 * sigmoid` modulator, then a dense projection of the sampled taps.
pub(super) struct DeformableConv2d {
    offset_conv: Conv2d,
    modulator_conv: Conv2d,
    regular_conv: Conv2d,
    kernel: i32,
    stride: i32,
    padding: i32,
}

impl DeformableConv2d {
    pub(super) fn load(
        w: &WeightMap,
        prefix: &str,
        input: i32,
        output: i32,
        kernel: i32,
        padding: i32,
    ) -> Result<Self> {
        let k2 = kernel * kernel;
        Ok(Self {
            offset_conv: Conv2d::load(
                w,
                &format!("{prefix}.offset_conv"),
                input,
                2 * k2,
                kernel,
                1,
                padding,
                true,
            )?,
            modulator_conv: Conv2d::load(
                w,
                &format!("{prefix}.modulator_conv"),
                input,
                k2,
                kernel,
                1,
                padding,
                true,
            )?,
            regular_conv: Conv2d::load(
                w,
                &format!("{prefix}.regular_conv"),
                input,
                output,
                kernel,
                1,
                padding,
                false,
            )?,
            kernel,
            stride: 1,
            padding,
        })
    }

    pub(super) fn forward(&self, x: &MlxArray) -> Result<Array> {
        let offset = self.offset_conv.forward(x)?;
        let modulator = mul_scalar(&mx::sigmoid(&*self.modulator_conv.forward(x)?), 2.0);
        let s = mx::array_shape(&offset);
        let (b, h, w) = (s[0], s[1], s[2]);
        let k = self.kernel;
        let offset = mx::reshape(&offset, &[b, h, w, k, k, 2]);
        let modulator = mx::reshape(&modulator, &[b, h, w, k, k]);
        let out_channels = self.regular_conv.out_channels();
        let in_channels = mx::array_shape(x)[3];
        // `arange(n) * stride - padding`: small integers, exact in f32.
        let base = |n: i32, shape: &[i32]| {
            let grid = mul_scalar(&mx::arange_f32(0.0, n as f32, 1.0), f64::from(self.stride));
            mx::reshape(&add_scalar(&grid, -f64::from(self.padding)), shape)
        };
        let rows = base(h, &[1, h, 1, 1]);
        let columns = mx::add(
            &base(w, &[1, 1, w, 1]),
            &mx::reshape(&mx::arange_f32(0.0, k as f32, 1.0), &[1, 1, 1, k]),
        );
        let mut out = mx::zeros(&[b, h, w, out_channels], mx::array_dtype(x));
        // One kernel row at a time bounds temporary memory for the 7x7 taps.
        for row in 0..k {
            let tap = |axis: i32| {
                mx::squeeze_axis(
                    &mx::slice(
                        &offset,
                        &[0, 0, 0, row, 0, axis],
                        &[b, h, w, row + 1, k, axis + 1],
                    ),
                    3,
                )
            };
            let dy = mx::squeeze_axis(&tap(0), 4);
            let dx = mx::squeeze_axis(&tap(1), 4);
            let y = mx::add(&add_scalar(&rows, f64::from(row)), &dy);
            let xx = mx::add(&columns, &dx);
            let samples = bilinear_sample(x, &y, &xx);
            let weight = mx::squeeze_axis(
                &mx::slice(&modulator, &[0, 0, 0, row, 0], &[b, h, w, row + 1, k]),
                3,
            );
            let samples = mx::multiply(&samples, &mx::expand_dims(&weight, -1));
            let kernel_row = mx::slice(
                &self.regular_conv.weight,
                &[0, row, 0, 0],
                &[out_channels, row + 1, k, in_channels],
            );
            let kernel_row = mx::reshape(&kernel_row, &[out_channels, -1]);
            let projected = mx::matmul(
                &mx::reshape(&samples, &[b, h, w, -1]),
                &mx::transpose(&kernel_row),
            );
            out = mx::add(&out, &projected);
            mx::eval(&out);
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "deform_conv_tests.rs"]
mod tests;
