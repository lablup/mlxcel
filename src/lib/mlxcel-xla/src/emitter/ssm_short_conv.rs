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

//! The gated short-convolution mixer of LFM2 / LFM2-MoE (issue #4200).
//!
//! `in_proj(x)` splits into `[B, C, x]` along its output axis
//! ([`mlxcel_model_spec::hybrid_layers::short_conv_in_proj_rows`]), the conv
//! input is `Bx = B * x`, a depthwise causal conv of kernel `conv_L_cache`
//! runs over `Bx`, and the output is `out_proj(C * conv(Bx))`. The carried
//! state is the last `K - 1` rows of `Bx`, one `[K-1, channels]` f32 row per
//! short-conv layer, threaded through the same state ABI as the Mamba conv
//! tail ([`MixerKind::ShortConv`](super::recurrent_config::MixerKind)). The
//! conv itself is the Mamba one ([`conv1d_over_left_context`] and
//! [`tail_of_left_context`] in the prefill, [`conv1d_causal_step`] in a decode
//! step), so prefill and decode round alike.

use super::builder::{Builder, Val};
use super::ssm::{conv1d_causal_step, conv1d_over_left_context, tail_of_left_context, to_f32};

/// The largest `conv_L_cache` a config may declare (issue #4244); released
/// LFM2 checkpoints use 3. The carried state is `kernel - 1` rows per layer.
pub(crate) const MAX_SHORT_CONV_KERNEL: usize = 64;

/// The short-conv mixer's dimensions (`Lfm2Config`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortConvConfig {
    /// `conv_L_cache`: the depthwise conv kernel size.
    pub kernel: usize,
    /// The conv channels (`hidden_size`).
    pub channels: usize,
    /// `conv_bias`: whether the conv adds a `[channels]` bias.
    pub bias: bool,
}

impl ShortConvConfig {
    /// The per-layer carried state `[K-1, channels]`.
    #[must_use]
    pub fn state_dims(&self) -> Vec<usize> {
        vec![self.kernel - 1, self.channels]
    }

    /// `Err` for a kernel the causal conv cannot run (`K < 2`) or above
    /// [`MAX_SHORT_CONV_KERNEL`], for no channels, and for a channel count
    /// whose in-proj or carried-state width overflows.
    pub fn validate(&self) -> Result<(), String> {
        if self.kernel < 2 {
            return Err(format!(
                "lfm2 conv_L_cache = {} must be at least 2",
                self.kernel
            ));
        }
        if self.channels == 0 {
            return Err("lfm2 short conv needs at least one channel".to_string());
        }
        if self.kernel > MAX_SHORT_CONV_KERNEL {
            return Err(format!(
                "lfm2 conv_L_cache = {} is above the supported {MAX_SHORT_CONV_KERNEL}",
                self.kernel
            ));
        }
        if self.channels.checked_mul(3).is_none()
            || self.channels.checked_mul(self.kernel - 1).is_none()
        {
            return Err(format!(
                "lfm2 short conv hidden_size = {} overflows its in_proj or its carried state \
                 (conv_L_cache = {})",
                self.channels, self.kernel
            ));
        }
        Ok(())
    }
}

/// One short-conv layer's weights, in the order `weights::push_ssm_layer_specs`
/// lists them.
#[derive(Clone, Debug)]
pub(crate) struct ShortConvMixerW {
    /// `[3 * channels, hidden]`.
    pub in_proj: Val,
    /// `[channels, 1, K]`, the torch depthwise layout (the loader reshapes an
    /// MLX `[channels, K, 1]` conversion, the same bytes).
    pub conv_w: Val,
    /// `[channels]`, only when `conv_bias`.
    pub conv_b: Option<Val>,
    /// `[hidden, channels]`.
    pub out_proj: Val,
}

/// `(B * x, C)` over `rows` input rows `x [R, hidden]`.
fn gated_input(b: &mut Builder, sc: &ShortConvConfig, w: &ShortConvMixerW, x: &Val) -> (Val, Val) {
    let rows = x.ty.shape[0];
    let x = to_f32(b, x);
    let bcx = b.linear_seq_proj(&x, &w.in_proj);
    let split = mlxcel_model_spec::hybrid_layers::short_conv_in_proj_rows(sc.channels);
    let mut part =
        |range: std::ops::Range<usize>| b.slice(&bcx, &[(0, rows), (range.start, range.end)]);
    let gate_b = part(split.b);
    let gate_c = part(split.c);
    let input = part(split.x);
    (b.multiply(&gate_b, &input), gate_c)
}

/// `out_proj(C * conv)`.
fn gated_output(b: &mut Builder, w: &ShortConvMixerW, gate_c: &Val, conv: &Val) -> Val {
    let y = b.multiply(gate_c, conv);
    b.linear_seq_proj(&y, &w.out_proj)
}

/// One short-conv layer over a padded prompt `x [T, hidden]` with `real_len`
/// live rows, from the carried tail `tail0 [K-1, channels]`. Returns the output
/// rows and the tail ending at `real_len`. Rows past `real_len` only feed rows
/// after them (the conv is causal), so they never reach a live row.
pub(crate) fn short_conv_mixer_prefill(
    b: &mut Builder,
    sc: &ShortConvConfig,
    w: &ShortConvMixerW,
    x: &Val,
    real_len: &Val,
    tail0: &Val,
) -> (Val, Val) {
    let k = sc.kernel;
    let (bx, gate_c) = gated_input(b, sc, w, x);
    let tail0 = to_f32(b, tail0);
    let xp = b.concatenate(&tail0, &bx, 0);
    let conv = conv1d_over_left_context(b, &xp, &w.conv_w, w.conv_b.as_ref(), k);
    let tail = tail_of_left_context(b, &xp, real_len, k);
    (gated_output(b, w, &gate_c, &conv), tail)
}

/// One short-conv decode step over `x [B, hidden]` from `tail [B, K-1, channels]`.
/// Returns the output rows and the advanced tail.
pub(crate) fn short_conv_mixer_step(
    b: &mut Builder,
    sc: &ShortConvConfig,
    w: &ShortConvMixerW,
    x: &Val,
    tail: &Val,
) -> (Val, Val) {
    let (bx, gate_c) = gated_input(b, sc, w, x);
    let (conv, next) = conv1d_causal_step(b, &bx, tail, &w.conv_w, w.conv_b.as_ref(), sc.kernel);
    (gated_output(b, w, &gate_c, &conv), next)
}
