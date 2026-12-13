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

//! Manifold-constrained hyper-connections (mHC) for the SenseNova-Loop
//! Qwen 3.5 decoder.
//!
//! Inside the routed layer range the residual is `streams` parallel copies
//! `[B, L, n, D]`, carried between routed layers flattened as `[B, L, n * D]`.
//! Each sublayer (attention, then MLP) asks its router for three coefficient
//! sets computed in float32 from the RMS-normalized flattened residual:
//! `pre` (sigmoid) collapses the streams into the sublayer input, `post`
//! (`2 * sigmoid`) spreads the sublayer output back over the streams, and
//! `mix` (log-space Sinkhorn over an `n x n` logit block) mixes the streams.
//! The collapse and the merge run in the residual dtype, with the float32
//! coefficients cast down first, exactly as the reference does. The first
//! routed layer broadcasts its `[B, L, D]` input to the streams; the last one
//! averages them back.
//!
//! This is neither DeepSeek-V4's Sinkhorn (row softmax plus epsilon and
//! alternating sum normalizations, `deepseek_v4_hyper.rs`) nor Qwen4-Exp's
//! low-rank gated residual (`qwen4_exp_hyper.rs`).
//!
//! Derived from `MHCRouter`, `sinkhorn`, `enter`, `leave` and
//! `MHCDecoderLayer` in `modeling_sensenova_loop.py` shipped with
//! sensenova/SenseNova-Loop-9B (Copyright SenseNova, Apache License 2.0) and
//! from mlx-vlm's `mlx_vlm/models/sensenova_loop/language.py`
//! (Blaizzy/mlx-vlm#2752, MIT License). See `NOTICE`.

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::sensenova_loop::MhcSettings;

/// The router's RMS-norm epsilon (fixed in the reference).
const MHC_NORM_EPS: f32 = 1e-6;

/// Log-space Sinkhorn normalization over the last two axes, in float32.
///
/// Each iteration subtracts the `logsumexp` over the last axis, then over the
/// second-to-last axis; the result is exponentiated once at the end.
pub(crate) fn sinkhorn(logits: &MlxArray, iterations: usize) -> UniquePtr<MlxArray> {
    let mut logits = mlxcel_core::astype(logits, dtype::FLOAT32);
    for _ in 0..iterations {
        let rows = mlxcel_core::logsumexp_axis(&logits, -1, true);
        logits = mlxcel_core::subtract(&logits, &rows);
        let cols = mlxcel_core::logsumexp_axis(&logits, -2, true);
        logits = mlxcel_core::subtract(&logits, &cols);
    }
    mlxcel_core::exp(&logits)
}

/// The coefficients one router produces for one sublayer.
pub(crate) struct MhcRoute {
    /// Collapsed sublayer input `[B, L, D]` in the residual dtype.
    pub(crate) branch: UniquePtr<MlxArray>,
    /// `[B, L, n]` float32.
    pub(crate) post: UniquePtr<MlxArray>,
    /// `[B, L, n, n]` float32.
    pub(crate) mix: UniquePtr<MlxArray>,
}

/// One sublayer's router (`mhc_attn` or `mhc_ffn`).
pub(crate) struct MhcRouter {
    /// `[2n + n*n, n * D]` float32 (`[2n, n * D]` with `fixed_identity`).
    weight: UniquePtr<MlxArray>,
    /// `[2n + n*n]` float32.
    bias: UniquePtr<MlxArray>,
    streams: i32,
    iterations: usize,
    fixed_identity: bool,
    pre_scale: f32,
}

fn float32_tensor(
    weights: &WeightMap,
    key: &str,
    shape: &[i32],
) -> Result<UniquePtr<MlxArray>, String> {
    let tensor = weights
        .get(key)
        .ok_or_else(|| format!("SenseNova Loop: missing mHC router tensor {key}"))?;
    let found = mlxcel_core::array_shape(tensor);
    if found != shape {
        return Err(format!(
            "SenseNova Loop: mHC router tensor {key} has shape {found:?}, expected {shape:?}"
        ));
    }
    let found_dtype = mlxcel_core::array_dtype(tensor);
    if found_dtype != dtype::FLOAT32 {
        return Err(format!(
            "SenseNova Loop: mHC router tensor {key} must be float32 after loading, found dtype \
             {found_dtype}"
        ));
    }
    Ok(mlxcel_core::copy(tensor))
}

impl MhcRouter {
    /// Load `{prefix}.weight` / `{prefix}.bias`, checking shapes and the
    /// float32 dtype. A quantized router (`{prefix}.scales` present) is a
    /// named error: the reference excludes the routers from quantization.
    pub(crate) fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        settings: &MhcSettings,
        hidden_size: usize,
    ) -> Result<Self, String> {
        if weights.contains_key(&format!("{prefix}.scales")) {
            return Err(format!(
                "SenseNova Loop: mHC router {prefix} is quantized; the routers must stay float32 \
                 (reconvert the checkpoint with mhc_attn / mhc_ffn excluded from quantization)"
            ));
        }
        let n = settings.streams;
        let rows = settings.router_rows() as i32;
        Ok(Self {
            weight: float32_tensor(
                weights,
                &format!("{prefix}.weight"),
                &[rows, (n * hidden_size) as i32],
            )?,
            bias: float32_tensor(weights, &format!("{prefix}.bias"), &[rows])?,
            streams: n as i32,
            iterations: settings.iterations,
            fixed_identity: settings.fixed_identity,
            pre_scale: settings.pre_scale,
        })
    }

    /// Route the residual `[B, L, n, D]`: collapse it into the sublayer input
    /// and return the merge coefficients.
    pub(crate) fn route(&self, residual: &MlxArray) -> MhcRoute {
        let shape = mlxcel_core::array_shape(residual);
        let (b, l, d) = (shape[0], shape[1], shape[3]);
        let n = self.streams;
        let residual_dtype = mlxcel_core::array_dtype(residual);

        let flat = mlxcel_core::reshape(residual, &[b, l, n * d]);
        let flat = mlxcel_core::astype(&flat, dtype::FLOAT32);
        let normalized = mlxcel_core::fast_rms_norm_no_weight(&flat, MHC_NORM_EPS);
        let logits = mlxcel_core::matmul(&normalized, &mlxcel_core::transpose(&self.weight));
        let logits = mlxcel_core::add(&logits, &self.bias);

        let pre = mlxcel_core::sigmoid(&mlxcel_core::utils::slice_axis(&logits, -1, 0, n));
        let post = mlxcel_core::sigmoid(&mlxcel_core::utils::slice_axis(&logits, -1, n, 2 * n));
        let post = mlxcel_core::multiply_scalar(&post, 2.0);
        let mix = if self.fixed_identity {
            let eye = mlxcel_core::eye(n, n, 0, dtype::FLOAT32);
            mlxcel_core::broadcast_to(&eye, &[b, l, n, n])
        } else {
            let block = mlxcel_core::utils::slice_axis(&logits, -1, 2 * n, 2 * n + n * n);
            sinkhorn(
                &mlxcel_core::reshape(&block, &[b, l, n, n]),
                self.iterations,
            )
        };

        // (pre[..., None, :] @ residual).squeeze(-2), in the residual dtype.
        let pre = mlxcel_core::astype(&pre, residual_dtype);
        let pre = mlxcel_core::expand_dims(&pre, -2);
        let branch = mlxcel_core::squeeze_axis(&mlxcel_core::matmul(&pre, residual), -2);
        let branch = if self.pre_scale == 1.0 {
            branch
        } else {
            mlxcel_core::multiply_scalar(&branch, self.pre_scale)
        };
        MhcRoute { branch, post, mix }
    }
}

/// Fold a sublayer output back: `mix @ residual + post[..., None] *
/// branch[..., None, :]`, with `mix` cast to the residual dtype and `post` to
/// the branch dtype.
pub(crate) fn merge(
    residual: &MlxArray,
    branch: &MlxArray,
    post: &MlxArray,
    mix: &MlxArray,
) -> UniquePtr<MlxArray> {
    let mix = mlxcel_core::astype(mix, mlxcel_core::array_dtype(residual));
    let mixed = mlxcel_core::matmul(&mix, residual);
    let post = mlxcel_core::astype(post, mlxcel_core::array_dtype(branch));
    let post = mlxcel_core::expand_dims(&post, -1);
    let update = mlxcel_core::multiply(&post, &mlxcel_core::expand_dims(branch, -2));
    mlxcel_core::add(&mixed, &update)
}

/// The two routers of one routed physical layer and where it sits in the
/// routed range.
pub(crate) struct MhcPair {
    pub(crate) attn: MhcRouter,
    pub(crate) ffn: MhcRouter,
    /// This layer's physical index.
    layer: usize,
    settings: MhcSettings,
}

impl MhcPair {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        layer: usize,
        settings: &MhcSettings,
        hidden_size: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer}");
        Ok(Self {
            attn: MhcRouter::from_weights(
                weights,
                &format!("{prefix}.mhc_attn"),
                settings,
                hidden_size,
            )?,
            ffn: MhcRouter::from_weights(
                weights,
                &format!("{prefix}.mhc_ffn"),
                settings,
                hidden_size,
            )?,
            layer,
            settings: *settings,
        })
    }

    /// The residual streams `[B, L, n, D]` this layer starts from: the first
    /// routed layer broadcasts its `[B, L, D]` input, the others unflatten
    /// the `[B, L, n * D]` state the previous routed layer carried.
    pub(crate) fn enter(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let n = self.settings.streams as i32;
        if self.layer == self.settings.start {
            let d = shape[2];
            let x = mlxcel_core::expand_dims(x, -2);
            mlxcel_core::broadcast_to(&x, &[shape[0], shape[1], n, d])
        } else {
            mlxcel_core::reshape(x, &[shape[0], shape[1], n, shape[2] / n])
        }
    }

    /// The hidden state this layer hands on: the stream mean `[B, L, D]` at
    /// the last routed layer, the flattened streams otherwise.
    pub(crate) fn leave(&self, residual: &MlxArray) -> UniquePtr<MlxArray> {
        if self.layer + 1 == self.settings.end {
            mlxcel_core::mean_axis_native_dtype(residual, -2, false)
        } else {
            let shape = mlxcel_core::array_shape(residual);
            mlxcel_core::reshape(residual, &[shape[0], shape[1], shape[2] * shape[3]])
        }
    }

    /// One routed decoder block: route, attend, merge; route, MLP, merge.
    ///
    /// `attend` runs `input_layernorm`'s output through the visit's attention
    /// with its own cache; `mlp` runs the post-attention-normed input through
    /// the MLP. Both are the plain layer's sublayers.
    pub(crate) fn forward_block(
        &self,
        x: &MlxArray,
        input_norm: impl FnOnce(&MlxArray) -> UniquePtr<MlxArray>,
        attend: impl FnOnce(&MlxArray) -> UniquePtr<MlxArray>,
        mlp: impl FnOnce(&MlxArray) -> UniquePtr<MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let residual = self.enter(x);
        let route = self.attn.route(&residual);
        let attended = attend(&input_norm(&route.branch));
        let residual = merge(&residual, &attended, &route.post, &route.mix);
        let route = self.ffn.route(&residual);
        let mlp_out = mlp(&route.branch);
        let residual = merge(&residual, &mlp_out, &route.post, &route.mix);
        self.leave(&residual)
    }
}
