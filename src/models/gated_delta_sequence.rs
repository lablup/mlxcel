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

//! Gated Delta Net over a whole sequence, forwards or time-reversed.
//!
//! The cached layers (`Qwen35GatedDeltaNet`, `GatedDeltaNet`) are built for
//! decode: they carry a convolution window and a recurrent state between calls
//! and round both to the activation dtype. An encoder or a diffusion
//! transformer instead sees the complete sequence once, from a zero state, and
//! its reference keeps the recurrence in float32. This module is that form. It
//! also runs the scan backwards for bidirectional stacks, and hands out the
//! query as it leaves the convolution, before normalization.
//!
//! The recurrence itself is [`super::gated_delta_update_precise`] and the
//! gated output norm is [`super::RMSNormGated`]; only the wiring lives here.
//!
//! Used by: `Qwen35SequenceTower` (the ACE-Music DiT and its text encoders)

use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::utils::silu;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::{QK_L2NORM_EPS, RMSNormGated, gated_delta_update_precise, normalize_qk};

/// Geometry of a [`GatedDeltaSequence`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatedDeltaSequenceConfig {
    pub num_key_heads: i32,
    pub num_value_heads: i32,
    pub key_head_dim: i32,
    pub value_head_dim: i32,
    pub conv_kernel: i32,
    /// Epsilon of the gated output norm.
    pub norm_eps: f32,
    /// Declared quantization, read only for packed projections.
    pub group_size: i32,
    pub bits: i32,
}

impl GatedDeltaSequenceConfig {
    fn key_dim(&self) -> i32 {
        self.num_key_heads * self.key_head_dim
    }

    fn value_dim(&self) -> i32 {
        self.num_value_heads * self.value_head_dim
    }

    fn conv_dim(&self) -> i32 {
        2 * self.key_dim() + self.value_dim()
    }
}

/// Result of [`GatedDeltaSequence::forward`], both in input order.
pub struct GatedDeltaSequenceOutput {
    /// `[B, T, hidden]`
    pub output: UniquePtr<MlxArray>,
    /// The query after the convolution and before normalization,
    /// `[B, T, num_key_heads, key_head_dim]`. Lazy: it costs nothing unless
    /// the caller uses it.
    pub query: UniquePtr<MlxArray>,
}

/// A Gated Delta Net layer with separate `in_proj_{qkv,z,b,a}` projections,
/// run over a complete sequence.
///
/// Used by: `Qwen35SequenceTower`
pub struct GatedDeltaSequence {
    config: GatedDeltaSequenceConfig,
    in_proj_qkv: UnifiedLinear,
    in_proj_z: UnifiedLinear,
    in_proj_b: UnifiedLinear,
    in_proj_a: UnifiedLinear,
    out_proj: UnifiedLinear,
    conv1d: UniquePtr<MlxArray>,
    /// Both gate parameters in float32, where the gate is computed.
    a_log: UniquePtr<MlxArray>,
    dt_bias: UniquePtr<MlxArray>,
    norm: RMSNormGated,
}

impl GatedDeltaSequence {
    /// Load `<prefix>.{in_proj_*, out_proj, conv1d, A_log, dt_bias, norm}`.
    ///
    /// `conv1d.weight` is accepted as PyTorch's `[C, 1, K]` or as MLX's
    /// `[C, K, 1]`.
    pub fn from_weights(
        weights: &WeightMap,
        config: GatedDeltaSequenceConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let linear = |name: &str| {
            UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.{name}"),
                config.group_size,
                config.bits,
            )
        };
        let tensor = |name: &str| {
            weights
                .get(&format!("{prefix}.{name}"))
                .ok_or_else(|| format!("Missing weight: {prefix}.{name}"))
        };
        let conv1d = tensor("conv1d.weight")?;
        let (channels, kernel) = (config.conv_dim(), config.conv_kernel);
        let shape = mlxcel_core::array_shape(conv1d);
        let conv1d = if shape == [channels, kernel, 1] {
            mlxcel_core::copy(conv1d)
        } else if shape == [channels, 1, kernel] {
            mlxcel_core::swap_axes(conv1d, 1, 2)
        } else {
            return Err(format!(
                "{prefix}.conv1d.weight has shape {shape:?}, expected [{channels}, 1, {kernel}]"
            ));
        };
        Ok(Self {
            config,
            in_proj_qkv: linear("in_proj_qkv")?,
            in_proj_z: linear("in_proj_z")?,
            in_proj_b: linear("in_proj_b")?,
            in_proj_a: linear("in_proj_a")?,
            out_proj: linear("out_proj")?,
            conv1d,
            a_log: mlxcel_core::astype(tensor("A_log")?, dtype::FLOAT32),
            dt_bias: mlxcel_core::astype(tensor("dt_bias")?, dtype::FLOAT32),
            norm: RMSNormGated::new(mlxcel_core::copy(tensor("norm.weight")?), config.norm_eps),
        })
    }

    /// Run the layer over `x`, `[B, T, hidden]`, from a zero state.
    ///
    /// `order` is an index array of length `T` that is its own inverse, such as
    /// [`prefix_reversal`] builds. The scan then sees `x[:, order]`, and output
    /// and query are put back in input order.
    pub fn forward(&self, x: &MlxArray, order: Option<&MlxArray>) -> GatedDeltaSequenceOutput {
        let Some(order) = order else {
            return self.scan(x);
        };
        let scanned = self.scan(&mlxcel_core::take(x, order, 1));
        GatedDeltaSequenceOutput {
            output: mlxcel_core::take(&scanned.output, order, 1),
            query: mlxcel_core::take(&scanned.query, order, 1),
        }
    }

    fn scan(&self, x: &MlxArray) -> GatedDeltaSequenceOutput {
        let c = &self.config;
        let shape = mlxcel_core::array_shape(x);
        let (batch, time) = (shape[0], shape[1]);
        let activation = mlxcel_core::array_dtype(x);
        let to_f32 = |a: &MlxArray| mlxcel_core::astype(a, dtype::FLOAT32);

        let qkv = mlxcel_core::pad(
            &self.in_proj_qkv.forward(x),
            &[0, 0, c.conv_kernel - 1, 0, 0, 0],
            0.0,
        );
        let qkv = silu(&mlxcel_core::conv1d(
            &qkv,
            &self.conv1d,
            1,
            0,
            1,
            c.conv_dim(),
        ));
        let heads = |from: i32, count: i32, dim: i32| {
            let part = mlxcel_core::slice(&qkv, &[0, 0, from], &[batch, time, from + count * dim]);
            mlxcel_core::reshape(&part, &[batch, time, count, dim])
        };
        let query = heads(0, c.num_key_heads, c.key_head_dim);
        let key = heads(c.key_dim(), c.num_key_heads, c.key_head_dim);
        let value = heads(2 * c.key_dim(), c.num_value_heads, c.value_head_dim);

        let scale = (c.key_head_dim as f32).powf(-0.5);
        let (q, k) = normalize_qk(&to_f32(&query), &to_f32(&key), scale, QK_L2NORM_EPS);
        let (out, _) = gated_delta_update_precise(
            &q,
            &k,
            &to_f32(&value),
            &to_f32(&self.in_proj_a.forward(x)),
            &self.in_proj_b.forward(x),
            &self.a_log,
            &self.dt_bias,
            None,
            None,
        );
        // The recurrence hands back the activation dtype before the norm.
        let out = mlxcel_core::astype(&out, activation);
        let gate = mlxcel_core::reshape(
            &self.in_proj_z.forward(x),
            &[batch, time, c.num_value_heads, c.value_head_dim],
        );
        let out = self.norm.forward(&out, Some(&gate));
        let out = mlxcel_core::reshape(&out, &[batch, time, c.value_dim()]);
        GatedDeltaSequenceOutput {
            output: self.out_proj.forward(&out),
            query,
        }
    }
}

/// Index array that reverses the first `valid` of `len` positions and leaves
/// the padding after them in place: `valid - 1 - i` for `i < valid`, else `i`.
///
/// It is its own inverse, so one array maps into scan order and back.
///
/// Used by: the ACE-Music DiT backbone
pub fn prefix_reversal(valid: i32, len: i32) -> Result<UniquePtr<MlxArray>, String> {
    if valid < 0 || valid > len {
        return Err(format!(
            "cannot reverse {valid} positions of a sequence of {len}"
        ));
    }
    let order: Vec<i32> = (0..len)
        .map(|i| if i < valid { valid - 1 - i } else { i })
        .collect();
    Ok(mlxcel_core::from_slice_i32(&order, &[len]))
}

#[cfg(test)]
#[path = "gated_delta_sequence_tests.rs"]
mod tests;
