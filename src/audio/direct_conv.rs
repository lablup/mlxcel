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

//! Stride-1 2-D convolution that never takes MLX's Winograd route.
//!
//! On Metal `conv2d` runs large stride-1 3x3 convolutions through a Winograd
//! transform, which is faster but loses accuracy in half precision and needs
//! more memory. MLX's switch, `MLX_CONV_WINOGRAD`, is process-wide and would
//! change every other model. A transposed convolution with the reversed kernel
//! is the same convolution, and MLX always computes it directly.
//!
//! Used by: ACE-Music decoder.

use mlxcel_core::{MlxArray, UniquePtr};

/// Convolution over `[B, H, W, C]` with stride 1, symmetric zero padding and a
/// bias.
pub(crate) struct DirectConv2d {
    /// `[out, kernel_h, kernel_w, in]`, reversed along both kernel axes.
    reversed: UniquePtr<MlxArray>,
    bias: UniquePtr<MlxArray>,
    /// Padding of the equivalent transposed convolution, `kernel - 1 - padding`.
    padding: [i32; 2],
}

impl DirectConv2d {
    /// From an `[out, kernel_h, kernel_w, in]` weight as `conv2d` takes it and an
    /// `[out]` bias. `padding` is the padding of that `conv2d`, at most
    /// `kernel - 1` on each axis.
    pub(crate) fn new(
        weight: &MlxArray,
        bias: UniquePtr<MlxArray>,
        padding: [i32; 2],
    ) -> Result<Self, String> {
        let shape = mlxcel_core::array_shape(weight);
        if shape.len() != 4 || mlxcel_core::array_shape(&bias) != shape[..1] {
            return Err(format!(
                "direct convolution: weight must be [out, height, width, in] with an [out] bias, got {shape:?}"
            ));
        }
        let mut transposed_padding = [0; 2];
        for (axis, value) in transposed_padding.iter_mut().enumerate() {
            let kernel = shape[axis + 1];
            if !(0..kernel).contains(&padding[axis]) {
                return Err(format!(
                    "direct convolution: padding {padding:?} must be below the kernel size of {shape:?}"
                ));
            }
            *value = kernel - 1 - padding[axis];
        }
        let reverse = |x: &MlxArray, axis: i32| {
            let order: Vec<i32> = (0..shape[axis as usize]).rev().collect();
            let order = mlxcel_core::from_slice_i32(&order, &[shape[axis as usize]]);
            mlxcel_core::take(x, &order, axis)
        };
        let reversed = mlxcel_core::contiguous(&reverse(&reverse(weight, 1), 2), false);
        mlxcel_core::try_eval(&reversed)
            .map_err(|e| format!("direct convolution: kernel reversal failed: {e}"))?;
        Ok(Self {
            reversed,
            bias,
            padding: transposed_padding,
        })
    }

    /// `x` must have the kernel's input channels.
    pub(crate) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let [pad_h, pad_w] = self.padding;
        let y = mlxcel_core::conv_transpose2d(x, &self.reversed, 1, 1, pad_h, pad_w, 1, 1, 0, 0, 1);
        mlxcel_core::add(&y, &self.bias)
    }
}

#[cfg(test)]
#[path = "direct_conv_tests.rs"]
mod direct_conv_tests;
