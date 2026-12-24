// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! RecurrentGemma's RG-LRU mixer (epic #564, issue #3356).
//!
//! One block computes `y_branch = gelu(linear_y(x))` and
//! `x_branch = conv1d(linear_x(x))`, gates both with a per-head sigmoid
//! (`input_gate`, `recurrent_gate`), and runs the diagonal recurrence
//!
//! `h_t = exp(log_a_t) * h_{t-1} + sqrt(1 - exp(2 log_a_t)) * (input_gate_t * x_t)`
//!
//! with `log_a_t = -8 * recurrent_gate_t * softplus(recurrent_param)`. That is
//! exactly the #3348 diagonal scan with `N = 1` (issue #3356), so the prefill
//! reuses [`diag_scan_prefill`] and the decode [`diag_scan_step`]. HF's position-0
//! reset is folded into the scan: row 0 gets an `exp(log_a) = 0` decay, which makes
//! `sqrt(1 - exp(2 log_a)) = 1` automatically. Padded prefill rows get `log_a = 0`,
//! a unit decay and a zero input term, so they leave the state untouched.
//!
//! The prefill conv reuses `ssm.rs`'s depthwise causal conv, and both forms run in
//! f32 (the config pins f32 precision and `dot_general_keep_f32` keeps the gates
//! there on the f16 path).

use super::builder::{Builder, Val};
use super::recurrent_gemma_config::RgLruConfig;
use super::ssm::{
    SsmLayerState, add_last, conv1d_causal_step, conv1d_over_left_context, softplus, splat,
    tail_of_left_context, to_f32,
};
use super::ssm_mamba1::{diag_scan_prefill, diag_scan_step};

/// A `log_a` this negative makes `exp(log_a)` and `exp(2 log_a)` underflow to zero
/// in f32, reproducing HF's position-0 reset (unit multiplier, zero decay).
const RESET_LOG_A: f32 = -1.0e4;

/// One RecurrentGemma RG-LRU mixer's weights, in HF checkpoint order.
#[derive(Clone, Debug)]
pub(crate) struct RgLruMixerW {
    /// `[lru_width, hidden]`.
    pub linear_y: Val,
    /// `[lru_width]`.
    pub linear_y_b: Val,
    /// `[lru_width, hidden]`.
    pub linear_x: Val,
    /// `[lru_width]`.
    pub linear_x_b: Val,
    /// `[lru_width, 1, K]`, the torch depthwise Conv1d layout.
    pub conv_w: Val,
    /// `[lru_width]`.
    pub conv_b: Val,
    /// `[hidden, lru_width]`.
    pub linear_out: Val,
    /// `[hidden]`.
    pub linear_out_b: Val,
    /// `[H, W, W]`; `res = x @ weight` per head.
    pub input_gate_w: Val,
    /// `[H, W]`.
    pub input_gate_b: Val,
    /// `[H, W, W]`.
    pub recurrent_gate_w: Val,
    /// `[H, W]`.
    pub recurrent_gate_b: Val,
    /// `[lru_width]`, HF `rg_lru.recurrent_param`.
    pub recurrent_param: Val,
}

fn sigmoid(b: &mut Builder, x: &Val) -> Val {
    let negative = b.negate(x);
    let exponential = b.exponential(&negative);
    let one = splat(b, 1.0, &x.ty.shape);
    let denominator = b.add(&one, &exponential);
    b.divide(&one, &denominator)
}

/// HF `gelu_pytorch_tanh`: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))`.
fn gelu_tanh(b: &mut Builder, x: &Val) -> Val {
    let shape = x.ty.shape.clone();
    let bc = |b: &mut Builder, v: f32, shape: &[usize]| {
        let c = b.const_f32(v);
        b.broadcast(&c, &[], shape.to_vec())
    };
    let c0 = bc(b, (2.0f64 / std::f64::consts::PI).sqrt() as f32, &shape);
    let c1 = bc(b, 0.044715, &shape);
    let half = bc(b, 0.5, &shape);
    let one = bc(b, 1.0, &shape);
    let x2 = b.multiply(x, x);
    let x3 = b.multiply(&x2, x);
    let c1x3 = b.multiply(&c1, &x3);
    let inner1 = b.add(x, &c1x3);
    let inner = b.multiply(&c0, &inner1);
    let t = b.tanh(&inner);
    let onept = b.add(&one, &t);
    let hx = b.multiply(&half, x);
    b.multiply(&hx, &onept)
}

/// `linear(x) + bias` over `[R, in] -> [R, out]`.
fn affine(b: &mut Builder, x: &Val, w: &Val, bias: &Val) -> Val {
    let projected = b.linear_seq_proj(x, w);
    add_last(b, &projected, bias)
}

/// Per-head block-diagonal gate: `sigmoid(x @ weight + bias)` over `[R, D]`.
///
/// `x` is reshaped to `[R, H, W]`, transposed to `[H, R, W]` so the head axis is
/// the leading batch dimension of the contraction, multiplied by the per-head
/// `[H, W, W]` matrix, and transposed back. Runs in f32 so the recurrence stays
/// f32 on the f16 path.
fn head_gate(
    b: &mut Builder,
    x: &Val,
    weight: &Val,
    bias: &Val,
    n_heads: usize,
    block_w: usize,
) -> Val {
    let rows = x.ty.shape[0];
    let d = n_heads * block_w;
    let x = to_f32(b, x);
    let weight = to_f32(b, weight);
    let x3 = b.reshape(&x, vec![rows, n_heads, block_w]);
    let xt = b.transpose(&x3, &[1, 0, 2]); // [H, R, W]
    let gated = b.dot_general_keep_f32(
        &xt,
        &weight,
        &[0],
        &[0],
        &[2],
        &[1],
        vec![n_heads, rows, block_w],
    );
    let gated = b.transpose(&gated, &[1, 0, 2]); // [R, H, W]
    let bias = to_f32(b, bias);
    let bias = b.broadcast(&bias, &[1, 2], vec![rows, n_heads, block_w]);
    let gated = b.add(&gated, &bias);
    let gated = b.reshape(&gated, vec![rows, d]);
    sigmoid(b, &gated)
}

/// The input and recurrent gates over `xc [R, D]`.
fn gates(b: &mut Builder, rg: &RgLruConfig, w: &RgLruMixerW, xc: &Val) -> (Val, Val) {
    let (n, bw) = (rg.n_heads, rg.block_width());
    let input = head_gate(b, xc, &w.input_gate_w, &w.input_gate_b, n, bw);
    let recurrent = head_gate(b, xc, &w.recurrent_gate_w, &w.recurrent_gate_b, n, bw);
    (input, recurrent)
}

/// `log_a = -8 * recurrent_gate * softplus(recurrent_param)` over `[R, D]`.
fn log_decay(b: &mut Builder, rg: &RgLruConfig, w: &RgLruMixerW, recurrent_gate: &Val) -> Val {
    let d = rg.lru_width;
    let rows = recurrent_gate.ty.shape[0];
    let param = to_f32(b, &w.recurrent_param);
    let soft = softplus(b, &param);
    let soft = b.broadcast(&soft, &[1], vec![rows, d]);
    // HF evaluates `-8.0 * recurrent_gate * softplus(...)` left to right; keep
    // that multiply order so the f32 rounding matches exactly.
    let minus_eight = splat(b, -8.0, &[rows, d]);
    let scaled = b.multiply(&minus_eight, recurrent_gate);
    b.multiply(&scaled, &soft)
}

/// `y_branch * <scan output>` through `linear_out`, all `[R, D] -> [R, hidden]`.
fn gate_and_project(b: &mut Builder, w: &RgLruMixerW, scan: &Val, y_branch: &Val) -> Val {
    let d = scan.ty.shape[1];
    let rows = scan.ty.shape[0];
    let scan = b.reshape(scan, vec![rows, d]);
    let mixed = b.multiply(&scan, y_branch);
    affine(b, &mixed, &w.linear_out, &w.linear_out_b)
}

/// One RG-LRU mixer layer over a padded prompt `x [T, hidden]`, from the carried
/// state `h0 [D, 1]` and conv tail `conv0 [K-1, D]`. Returns the output rows,
/// `h_T [D, 1]`, and the new conv tail.
pub(crate) fn rglru_mixer_prefill(
    b: &mut Builder,
    rg: &RgLruConfig,
    w: &RgLruMixerW,
    x: &Val,
    real_len: &Val,
    h0: &Val,
    conv0: &Val,
) -> (Val, Val, Val) {
    let t = x.ty.shape[0];
    let (d, k) = (rg.lru_width, rg.conv_kernel);
    let x = to_f32(b, x);
    // `y_branch = gelu(linear_y(x))`; `x_branch = linear_x(x)` feeds the conv.
    let y_proj = affine(b, &x, &w.linear_y, &w.linear_y_b);
    let y_branch = gelu_tanh(b, &y_proj);
    let x_branch = affine(b, &x, &w.linear_x, &w.linear_x_b);
    let conv0 = to_f32(b, conv0);
    let xp = b.concatenate(&conv0, &x_branch, 0); // [T + K - 1, D]
    let conv = conv1d_over_left_context(b, &xp, &w.conv_w, Some(&w.conv_b), k); // [T, D]
    let tail = tail_of_left_context(b, &xp, real_len, k);

    let (input_gate, recurrent_gate) = gates(b, rg, w, &conv);
    let mut log_a = log_decay(b, rg, w, &recurrent_gate); // [T, D]

    // Padding and position 0 (HF's reset). Both are row predicates broadcast over
    // the channel axis; this is emitted before the scan so the single decay value
    // drives both the state carry and the input multiplier.
    let zero_i = b.const_i32(0);
    let zero_row = b.broadcast(&zero_i, &[], vec![t]);
    let rows = b.iota(t);
    let limit = b.broadcast(real_len, &[], vec![t]);
    // Both picks go through bit masks, because IREE-Metal cannot compile the
    // ordinary row select here (issue #3358). A padded row gets a zero log decay.
    let live = b.compare("LT", &rows, &limit, "SIGNED");
    let live = b.bit_mask(&live);
    let live = b.broadcast(&live, &[0], vec![t, d]);
    log_a = b.select_f32_bits(&live, &log_a, None);
    let first = b.compare("EQ", &rows, &zero_row, "SIGNED");
    let first = b.bit_mask(&first);
    let first = b.broadcast(&first, &[0], vec![t, d]);
    let reset = splat(b, RESET_LOG_A, &[t, d]);
    log_a = b.select_f32_bits(&first, &reset, Some(&log_a));

    let log_a3 = b.reshape(&log_a, vec![t, d, 1]);
    let two = splat(b, 2.0, &[t, d, 1]);
    let doubled = b.multiply(&log_a3, &two);
    let a_square = b.exponential(&doubled);
    let one = splat(b, 1.0, &[t, d, 1]);
    let one_minus = b.subtract(&one, &a_square);
    let multiplier = b.sqrt(&one_minus); // [T, D, 1]
    let gated = b.multiply(&conv, &input_gate);
    let gated3 = b.reshape(&gated, vec![t, d, 1]);
    let bx = b.multiply(&gated3, &multiplier);
    let (scan, h_t) = diag_scan_prefill(b, &log_a3, &bx, None, h0, rg.chunk_size);
    (gate_and_project(b, w, &scan, &y_branch), h_t, tail)
}

/// One batched RG-LRU decode step over `x [B, hidden]` from `st`.
pub(crate) fn rglru_mixer_step(
    b: &mut Builder,
    rg: &RgLruConfig,
    w: &RgLruMixerW,
    x: &Val,
    st: &SsmLayerState,
) -> (Val, SsmLayerState) {
    let batch = x.ty.shape[0];
    let d = rg.lru_width;
    let x = to_f32(b, x);
    let y_proj = affine(b, &x, &w.linear_y, &w.linear_y_b);
    let y_branch = gelu_tanh(b, &y_proj);
    let x_branch = affine(b, &x, &w.linear_x, &w.linear_x_b);
    let (conv, tail) = conv1d_causal_step(
        b,
        &x_branch,
        &st.conv,
        &w.conv_w,
        Some(&w.conv_b),
        rg.conv_kernel,
    );
    let (input_gate, recurrent_gate) = gates(b, rg, w, &conv);
    let log_a = log_decay(b, rg, w, &recurrent_gate);
    let log_a3 = b.reshape(&log_a, vec![batch, d, 1]);
    let two = splat(b, 2.0, &[batch, d, 1]);
    let doubled = b.multiply(&log_a3, &two);
    let a_square = b.exponential(&doubled);
    let one = splat(b, 1.0, &[batch, d, 1]);
    let one_minus = b.subtract(&one, &a_square);
    let multiplier = b.sqrt(&one_minus);
    let gated = b.multiply(&conv, &input_gate);
    let gated3 = b.reshape(&gated, vec![batch, d, 1]);
    let bx = b.multiply(&gated3, &multiplier);
    let h = diag_scan_step(b, &log_a3, &bx, &st.h);
    let scan = b.reshape(&h, vec![batch, d]);
    (
        gate_and_project(b, w, &scan, &y_branch),
        SsmLayerState { h, conv: tail },
    )
}
