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

//! Gated DeltaProduct (GDP) linear attention: the gated delta rule with
//! several Householder writes per token.
//!
//! ```text
//! q, k, v, gate = wqkv_gate(x)                  widths H*Dk, H*R*Dk, H*R*Dv, H*Dv
//! q, k, v       = silu(causal_depthwise_conv(q | k | v))         float32
//! q, k          = l2norm(q) * Dk^-0.5, l2norm(k)
//! decay, beta   = w_decay_beta(x)               widths H, H*R
//! g             = exp(max(-exp(A_log) * softplus(decay + dt_bias), lower_bound))
//! y, S          = gated_delta_product(q, k, v, g, sigmoid(beta), S)
//! out           = o_proj(rms_norm_per_head(y * silu(gate)) * o_norm)
//! ```
//!
//! The gate is applied before the norm and bypasses the conv.

use super::loader::Loader;
use crate::models::gated_delta::{
    GatedDeltaCache, QK_L2NORM_EPS, gated_delta_product, normalize_qk,
};
use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::utils::{silu, slice_axis, softplus};
use mlxcel_core::{MlxArray, UniquePtr, array_dtype, array_shape, astype, dtype, reshape};

pub(super) struct Gdp {
    wqkv_gate: UnifiedLinear,
    w_decay_beta: UnifiedLinear,
    o_proj: UnifiedLinear,
    /// One `[channels]` float32 row per kernel position, oldest first.
    conv: Vec<UniquePtr<MlxArray>>,
    /// `-exp(A_log)`, `[H]` float32.
    neg_rate: UniquePtr<MlxArray>,
    dt_bias: UniquePtr<MlxArray>,
    o_norm: UniquePtr<MlxArray>,
    eps: f32,
    lower_bound: Option<f32>,
    heads: i32,
    dk: i32,
    dv: i32,
    steps: i32,
}

impl Gdp {
    pub(super) fn load(l: &Loader<'_>, prefix: &str) -> Result<Self, String> {
        let c = l.text();
        let (h, r) = (c.linear_num_key_heads, c.linear_num_householder);
        let (dk, dv) = (c.linear_key_head_dim, c.linear_value_head_dim);
        let channels = h * dk + h * r * (dk + dv);
        let kernel = c.linear_conv_kernel_dim as i32;
        let conv = l.tensor(
            &format!("{prefix}.conv1d.weight"),
            &[channels as i32, kernel, 1],
        )?;
        let conv = astype(&conv, dtype::FLOAT32);
        let conv = (0..kernel)
            .map(|i| reshape(&slice_axis(&conv, 1, i, i + 1), &[channels as i32]))
            .collect();
        let a_log = l.vector_f32(&format!("{prefix}.A_log"), h)?;
        Ok(Self {
            wqkv_gate: l.linear(
                &format!("{prefix}.wqkv_gate"),
                c.hidden_size,
                channels + h * dv,
            )?,
            w_decay_beta: l.linear(
                &format!("{prefix}.w_decay_beta"),
                c.hidden_size,
                h * (1 + r),
            )?,
            o_proj: l.linear(&format!("{prefix}.o_proj"), h * dv, c.hidden_size)?,
            conv,
            neg_rate: mlxcel_core::negative(&mlxcel_core::exp(&a_log)),
            dt_bias: l.vector_f32(&format!("{prefix}.dt_bias"), h)?,
            o_norm: l.vector_f32(&format!("{prefix}.o_norm.weight"), h * dv)?,
            eps: c.rms_norm_eps,
            lower_bound: c.linear_decay_lower_bound,
            heads: h as i32,
            dk: dk as i32,
            dv: dv as i32,
            steps: r as i32,
        })
    }

    /// Causal depthwise conv and SiLU in float32, as a sum over the kernel
    /// positions: `conv1d` on CUDA runs one launch per channel, and there are
    /// 16896. Leaves the last `kernel - 1` raw inputs in the cache.
    fn short_conv(&self, x: &MlxArray, cache: &mut GatedDeltaCache) -> UniquePtr<MlxArray> {
        let s = array_shape(x);
        let keep = self.conv.len() as i32 - 1;
        let state = match cache.conv_state.take() {
            Some(state) => state,
            None => mlxcel_core::zeros(&[s[0], keep, s[2]], array_dtype(x)),
        };
        let padded = mlxcel_core::concatenate(&state, x, 1);
        cache.conv_state = Some(mlxcel_core::utils::materialized_state_tail(&padded, keep));
        let wide = astype(&padded, dtype::FLOAT32);
        let mut sum: Option<UniquePtr<MlxArray>> = None;
        for (i, w) in self.conv.iter().enumerate() {
            let i = i as i32;
            let term = mlxcel_core::multiply(&slice_axis(&wide, 1, i, i + s[1]), w);
            sum = Some(match sum {
                Some(acc) => mlxcel_core::add(&acc, &term),
                None => term,
            });
        }
        silu(&sum.expect("validated: the conv has at least one kernel position"))
    }

    pub(super) fn forward(&self, x: &MlxArray, cache: &mut GatedDeltaCache) -> UniquePtr<MlxArray> {
        let s = array_shape(x);
        let (b, l) = (s[0], s[1]);
        let (h, r, dk, dv) = (self.heads, self.steps, self.dk, self.dv);
        let (qw, kw, vw) = (h * dk, h * r * dk, h * r * dv);

        let all = self.wqkv_gate.forward(x);
        let gate = slice_axis(&all, 2, qw + kw + vw, qw + kw + vw + h * dv);
        let qkv = self.short_conv(&slice_axis(&all, 2, 0, qw + kw + vw), cache);
        let q = reshape(&slice_axis(&qkv, 2, 0, qw), &[b, l, h, dk]);
        let k = reshape(&slice_axis(&qkv, 2, qw, qw + kw), &[b, l, h, r, dk]);
        let v = reshape(
            &slice_axis(&qkv, 2, qw + kw, qw + kw + vw),
            &[b, l, h, r, dv],
        );
        let (q, k) = normalize_qk(&q, &k, (dk as f32).powf(-0.5), QK_L2NORM_EPS);

        let db = astype(&self.w_decay_beta.forward(x), dtype::FLOAT32);
        let decay = mlxcel_core::add(&slice_axis(&db, 2, 0, h), &self.dt_bias);
        let mut log_g = mlxcel_core::multiply(&self.neg_rate, &softplus(&decay));
        if let Some(bound) = self.lower_bound {
            let bound = mlxcel_core::full_f32(&[1], bound, dtype::FLOAT32);
            log_g = mlxcel_core::maximum(&log_g, &bound);
        }
        let g = mlxcel_core::exp(&log_g);
        let beta = reshape(&slice_axis(&db, 2, h, h * (1 + r)), &[b, l, h, r]);
        let beta = mlxcel_core::sigmoid(&beta);

        let (y, state) = gated_delta_product(&q, &k, &v, &g, &beta, cache.state_cache.as_deref());
        cache.state_cache = Some(state);
        cache.advance(l);

        // Gate first, then normalize each head.
        let gate = reshape(&silu(&astype(&gate, dtype::FLOAT32)), &[b, l, h, dv]);
        let y = mlxcel_core::multiply(&astype(&y, dtype::FLOAT32), &gate);
        let y = mlxcel_core::fast_rms_norm_no_weight(&y, self.eps);
        let y = mlxcel_core::multiply(&reshape(&y, &[b, l, h * dv]), &self.o_norm);
        self.o_proj.forward(&astype(&y, array_dtype(x)))
    }
}
