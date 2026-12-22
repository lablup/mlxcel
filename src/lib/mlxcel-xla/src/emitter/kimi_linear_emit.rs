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

//! Kimi-Linear's KDA (Kimi Delta Attention) mixer (epic #564, issue #3354).
//!
//! A KDA layer is the per-channel gated delta rule of `src/models/kimi_linear.rs`
//! and HF `recurrent_kimi_delta_attention`: three short causal convs (one over
//! each of the projected q/k/v streams, reusing
//! [`conv1d_causal_prefill`](super::ssm::conv1d_causal_prefill) and friends),
//! per-head L2-normalized q/k, a per-channel log-decay
//! `-exp(A_log) * softplus(f + dt_bias)`, `beta = sigmoid(b_proj(x))`, the
//! delta-rule primitive itself ([`delta_step`](super::delta::delta_step) /
//! [`delta_prefill`](super::delta::delta_prefill)), and an output gate
//! `sigmoid(g) * rms_norm(o)` before `o_proj`.
//!
//! The three convs share one concatenated `[q|k|v]` channel axis in the carried
//! state (`delta_conv [K-1, 3*proj]`), which is exactly a grouped depthwise conv
//! over the concatenated channels: the three checkpoint weights are concatenated
//! along the channel axis in the graph and applied once.

use super::*;

/// One KDA layer's mixer weights, in the checkpoint (MLX-converted) layout.
pub(super) struct KdaMixerW {
    pub q_proj: Val,
    pub k_proj: Val,
    pub v_proj: Val,
    /// `[proj, K, 1]` depthwise conv weights, one per stream.
    pub q_conv: Val,
    pub k_conv: Val,
    pub v_conv: Val,
    /// `[Dk, hidden]` down projection of the per-channel forget gate.
    pub f_a: Val,
    /// `[Hv*Dk, Dk]` up projection of the per-channel forget gate.
    pub f_b: Val,
    /// `[Hv, hidden]` input gate (beta).
    pub b_proj: Val,
    /// `[Dk, hidden]` / `[Hv*Dk, Dk]` output-gate pair.
    pub g_a: Val,
    pub g_b: Val,
    /// `[Hv]`, flattened A_log.
    pub a_log: Val,
    /// `[Hv*Dk]`, flattened dt_bias.
    pub dt_bias: Val,
    /// `[Dk]` gated-RMSNorm weight.
    pub o_norm: Val,
    /// `[hidden, Hv*Dk]`.
    pub o_proj: Val,
}

/// A Kimi-Linear layer's weight handles. The KDA mixer and the MLA projections
/// are mutually exclusive; the FFN (dense, or the MoE bank) is taken last.
pub(super) fn take_layer_weights(
    b: &mut Builder,
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    li: usize,
) -> LayerW {
    let h = c.hidden;
    let inter = c.inter;
    let delta = c
        .delta
        .as_ref()
        .expect("a Kimi-Linear layer has a DeltaConfig");
    let p = |k: &str| format!("params['layers'][{li}]['{k}']");
    let moe_layer = c.is_moe_layer(li);
    let gated = !c.dense_mlp;
    let has_ffn = c.layer_has_ffn(li);
    // Dense MLP weights (a MoE layer takes the expert bank instead).
    let down = (has_ffn && !moe_layer).then(|| take_weight(b, decls, idx, c, h, inter, p("down")));
    let gate = (has_ffn && gated && !moe_layer)
        .then(|| take_weight(b, decls, idx, c, inter, h, p("gate")));
    let in_ln = take_arg(decls, idx, Ty::f32(vec![h]), p("in_ln"));
    let post_ln = take_arg(decls, idx, Ty::f32(vec![h]), p("post_ln"));
    let up = (has_ffn && !moe_layer).then(|| take_weight(b, decls, idx, c, inter, h, p("up")));
    let (delta_w, mla) = if c.layer_mixer(li) == crate::emitter::MixerKind::Kda {
        let proj = delta.projection_dim();
        let (hv, dk) = (delta.n_v_heads, delta.head_k_dim);
        let k = delta.conv_kernel;
        let q_proj = take_weight(b, decls, idx, c, proj, h, p("kda_q_proj"));
        let k_proj = take_weight(b, decls, idx, c, proj, h, p("kda_k_proj"));
        let v_proj = take_weight(b, decls, idx, c, proj, h, p("kda_v_proj"));
        let conv = |decls: &mut Vec<ArgDecl>, idx: &mut usize, name: &str| {
            take_arg(
                decls,
                idx,
                Ty::f32(vec![proj, k, 1]),
                p(&format!("kda_{name}_conv")),
            )
        };
        let q_conv = conv(decls, idx, "q");
        let k_conv = conv(decls, idx, "k");
        let v_conv = conv(decls, idx, "v");
        let f_a = take_weight(b, decls, idx, c, dk, h, p("kda_f_a"));
        let f_b = take_weight(b, decls, idx, c, proj, dk, p("kda_f_b"));
        let b_proj = take_weight(b, decls, idx, c, hv, h, p("kda_b_proj"));
        let g_a = take_weight(b, decls, idx, c, dk, h, p("kda_g_a"));
        let g_b = take_weight(b, decls, idx, c, proj, dk, p("kda_g_b"));
        let a_log = take_arg(decls, idx, Ty::f32(vec![hv]), p("kda_a_log"));
        let dt_bias = take_arg(decls, idx, Ty::f32(vec![hv * dk]), p("kda_dt_bias"));
        let o_norm = take_arg(decls, idx, Ty::f32(vec![dk]), p("kda_o_norm"));
        let o_proj = take_weight(b, decls, idx, c, h, proj, p("kda_o_proj"));
        (
            Some(KdaMixerW {
                q_proj,
                k_proj,
                v_proj,
                q_conv,
                k_conv,
                v_conv,
                f_a,
                f_b,
                b_proj,
                g_a,
                g_b,
                a_log,
                dt_bias,
                o_norm,
                o_proj,
            }),
            None,
        )
    } else {
        let m = c.mla.expect("a Kimi-Linear MLA layer has an MlaConfig");
        let q_proj = take_weight(b, decls, idx, c, c.n_q * m.q_head_dim(), h, p("mla_q"));
        let kv_a = take_weight(b, decls, idx, c, m.cache_dim(), h, p("mla_kv_a"));
        let kv_a_norm = take_arg(
            decls,
            idx,
            Ty::f32(vec![m.kv_lora_rank]),
            p("mla_kv_a_norm"),
        );
        let embed_q = take_arg(
            decls,
            idx,
            Ty::f32(vec![c.n_q, m.kv_lora_rank, m.qk_nope_head_dim]),
            p("mla_embed_q"),
        );
        let unembed_out = take_arg(
            decls,
            idx,
            Ty::f32(vec![c.n_q, m.v_head_dim, m.kv_lora_rank]),
            p("mla_unembed_out"),
        );
        let o = take_weight(b, decls, idx, c, h, c.n_q * m.v_head_dim, p("mla_o"));
        (
            None,
            Some(MlaLayerW {
                q_a: None,
                q_a_norm: None,
                q_b: None,
                q: Some(q_proj),
                kv_a,
                kv_a_norm,
                kv_b: None,
                embed_q: Some(embed_q),
                unembed_out: Some(unembed_out),
                o,
            }),
        )
    };
    let moe = moe_layer.then(|| take_moe_weights(decls, idx, c, li));
    LayerW {
        down,
        gate,
        in_ln: Some(in_ln),
        post_ln: Some(post_ln),
        up,
        wk: None,
        wo: None,
        wq: None,
        wv: None,
        mla,
        bk: None,
        bq: None,
        bv: None,
        q_norm: None,
        k_norm: None,
        pre_ff_ln: None,
        post_ff_ln: None,
        in_ln_bias: None,
        post_ln_bias: None,
        wo_bias: None,
        sinks: None,
        down_bias: None,
        gate_bias: None,
        up_bias: None,
        moe,
        phi4_lora: None,
        ssm: None,
        rwkv7: None,
        delta: None,
        kda: delta_w,
        layer_scalar: None,
        ple: None,
    }
}

/// The concatenated `[q|k|v]` short-conv weight, `[3*proj, 1, K]`.
fn concat_conv_weights(b: &mut Builder, w: &KdaMixerW) -> Val {
    let qk = b.concatenate(&w.q_conv, &w.k_conv, 0);
    b.concatenate(&qk, &w.v_conv, 0)
}

fn sigmoid(b: &mut Builder, x: &Val) -> Val {
    let negative = b.negate(x);
    let exponential = b.exponential(&negative);
    let one = ssm::splat(b, 1.0, &x.ty.shape);
    let denominator = b.add(&one, &exponential);
    b.divide(&one, &denominator)
}

/// The per-channel log-decay `-exp(A_log) * softplus(f + dt_bias)`, shaped like
/// `f` (`[.., Hv, Dk]`). The delta primitive exponentiates this, so it is the
/// log gate HF/HF's `KimiLinearForgetGate` returns; `compute_g` in the MLX model
/// applies the outer `exp` itself, which the primitive does here instead.
fn per_channel_log_gate(b: &mut Builder, c: &Config, w: &KdaMixerW, f: &Val) -> Val {
    let delta = c.delta.as_ref().expect("KDA config");
    let (hv, dk) = (delta.n_v_heads, delta.head_k_dim);
    let rows = f.ty.shape[..f.ty.shape.len() - 2].to_vec();
    let dt_bias = b.reshape(&w.dt_bias, vec![hv, dk]);
    let mut bias_shape = rows.clone();
    bias_shape.extend([hv, dk]);
    let dt_bias = b.broadcast(&dt_bias, &[rows.len(), rows.len() + 1], bias_shape);
    let a_log = b.reshape(&w.a_log, vec![hv, 1]);
    let a_log = b.exponential(&a_log);
    let a_log = b.negate(&a_log);
    // The primitive wants one log-decay per key channel `[rows, Hv, Dk]`, so
    // expand the size-1 key axis here instead of emitting an elementwise
    // multiply that mixes `[rows, Hv, 1]` with `[rows, Hv, Dk]`.
    let mut a_shape = rows;
    a_shape.extend([hv, dk]);
    let a_log = b.broadcast(&a_log, &[a_shape.len() - 2, a_shape.len() - 1], a_shape);
    let shifted = b.add(f, &dt_bias);
    let sp = ssm::softplus(b, &shifted);
    b.multiply(&a_log, &sp)
}

/// Split the concatenated conv output `[rows, 3*proj]` into q/k/v, each
/// `[rows, Hv, Dk]`.
fn split_qkv(b: &mut Builder, c: &Config, conv: &Val, rows: usize) -> (Val, Val, Val) {
    let delta = c.delta.as_ref().expect("KDA config");
    let proj = delta.projection_dim();
    let (hv, dk) = (delta.n_v_heads, delta.head_k_dim);
    let part = |b: &mut Builder, start: usize| {
        let piece = b.slice(conv, &[(0, rows), (start, start + proj)]);
        b.reshape(&piece, vec![rows, hv, dk])
    };
    (part(b, 0), part(b, proj), part(b, 2 * proj))
}

/// Gate the delta output by the output gate and project: `o_proj(flat(rms_norm(o)
/// * sigmoid(gate)))`.
fn gate_and_project(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    w: &KdaMixerW,
    o: &Val,
    gate: &Val,
    rows: usize,
) -> Val {
    let delta = c.delta.as_ref().expect("KDA config");
    let proj = delta.projection_dim();
    let normed = last_axis_rms_norm(b, o, &w.o_norm, k, false);
    let gate = sigmoid(b, gate);
    let gated = b.multiply(&normed, &gate);
    let flat = b.reshape(&gated, vec![rows, proj]);
    b.linear_seq_proj(&flat, &w.o_proj)
}

/// The KDA mixer over a whole prefill `[T, hidden]` with the layer's carried
/// state. Returns the mixer output `[T, hidden]` and the advanced state.
pub(super) fn emit_kda_prefill(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    w: &KdaMixerW,
    hn: &Val,
    real_len: &Val,
    current: &recurrent::DeltaLayerState,
) -> (Val, recurrent::DeltaLayerState) {
    let delta = c.delta.as_ref().expect("KDA config");
    let rows = hn.ty.shape[0];
    let conv_k = delta.conv_kernel;
    let mixed = {
        let q = b.linear_seq_proj(hn, &w.q_proj);
        let kk = b.linear_seq_proj(hn, &w.k_proj);
        let v = b.linear_seq_proj(hn, &w.v_proj);
        let qk = b.concatenate(&q, &kk, 1);
        b.concatenate(&qk, &v, 1)
    };
    let conv_w = concat_conv_weights(b, w);
    let xp = b.concatenate(&current.conv, &mixed, 0);
    let conv = ssm::conv1d_over_left_context(b, &xp, &conv_w, None, conv_k);
    let conv = ssm::silu(b, &conv);
    let tail = ssm::tail_of_left_context(b, &xp, real_len, conv_k);
    let (q, kk, v) = split_qkv(b, c, &conv, rows);

    let f = {
        let low = b.linear_seq_proj(hn, &w.f_a);
        b.linear_seq_proj(&low, &w.f_b)
    };
    let f = b.reshape(&f, vec![rows, delta.n_v_heads, delta.head_k_dim]);
    let log_g = per_channel_log_gate(b, c, w, &f);
    let beta = b.linear_seq_proj(hn, &w.b_proj);
    let beta = sigmoid(b, &beta);

    let (o, s) = delta::delta_prefill(b, delta, &q, &kk, &v, &log_g, &beta, &current.s, real_len);

    let gate = {
        let low = b.linear_seq_proj(hn, &w.g_a);
        b.linear_seq_proj(&low, &w.g_b)
    };
    let gate = b.reshape(&gate, vec![rows, delta.n_v_heads, delta.head_k_dim]);
    let y = gate_and_project(b, c, k, w, &o, &gate, rows);
    (y, recurrent::DeltaLayerState { s, conv: tail })
}

/// One KDA step over `[B, hidden]` rows (single-token decode uses `B = 1`).
pub(super) fn emit_kda_step(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    w: &KdaMixerW,
    hn: &Val,
    current: &recurrent::DeltaLayerState,
) -> (Val, recurrent::DeltaLayerState) {
    let delta = c.delta.as_ref().expect("KDA config");
    let rows = hn.ty.shape[0];
    let conv_k = delta.conv_kernel;
    let mixed = {
        let q = b.linear_seq_proj(hn, &w.q_proj);
        let kk = b.linear_seq_proj(hn, &w.k_proj);
        let v = b.linear_seq_proj(hn, &w.v_proj);
        let qk = b.concatenate(&q, &kk, 1);
        b.concatenate(&qk, &v, 1)
    };
    let conv_w = concat_conv_weights(b, w);
    let (conv, tail) = ssm::conv1d_causal_step(b, &mixed, &current.conv, &conv_w, None, conv_k);
    let conv = ssm::silu(b, &conv);
    let (q, kk, v) = split_qkv(b, c, &conv, rows);

    let f = {
        let low = b.linear_seq_proj(hn, &w.f_a);
        b.linear_seq_proj(&low, &w.f_b)
    };
    let f = b.reshape(&f, vec![rows, delta.n_v_heads, delta.head_k_dim]);
    let log_g = per_channel_log_gate(b, c, w, &f);
    let beta = b.linear_seq_proj(hn, &w.b_proj);
    let beta = sigmoid(b, &beta);

    let (o, s) = delta::delta_step(b, delta, &q, &kk, &v, &log_g, &beta, &current.s);

    let gate = {
        let low = b.linear_seq_proj(hn, &w.g_a);
        b.linear_seq_proj(&low, &w.g_b)
    };
    let gate = b.reshape(&gate, vec![rows, delta.n_v_heads, delta.head_k_dim]);
    let y = gate_and_project(b, c, k, w, &o, &gate, rows);
    (y, recurrent::DeltaLayerState { s, conv: tail })
}

/// Advance a KDA layer from an already-normalized input at the layout's rank.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_kda_mixer(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    lw: &LayerW,
    li: usize,
    hn: &Val,
    layout: &AttnLayout,
    state: &mut recurrent::RecurrentLayers,
) -> Val {
    let w = lw
        .kda
        .as_ref()
        .expect("a KDA layer takes KDA mixer weights");
    let s = c
        .state_layer_index(li)
        .expect("a KDA layer has a state row");
    match layout {
        AttnLayout::Prefill { .. } => {
            let real_len = state.prefill_real_len().clone();
            let current = state.delta_state(s).clone();
            let (y, next) = emit_kda_prefill(b, c, k, w, hn, &real_len, &current);
            state.set_delta_state(s, next);
            y
        }
        AttnLayout::Single { .. } => {
            let row = b.reshape(hn, vec![1, c.hidden]);
            let current = state.delta_state(s).clone();
            let (y, next) = emit_kda_step(b, c, k, w, &row, &current);
            state.set_delta_state(s, next);
            b.reshape(&y, vec![c.hidden])
        }
        AttnLayout::Ragged { .. } => {
            let current = state.delta_state(s).clone();
            let (y, next) = emit_kda_step(b, c, k, w, hn, &current);
            state.set_delta_state(s, next);
            y
        }
    }
}
