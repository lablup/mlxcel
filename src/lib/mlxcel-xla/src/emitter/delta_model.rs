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

//! GatedDeltaNet mixer layer for Qwen3-Next / Qwen3.5 (epic #564, issue #3353).
//!
//! The layer is the HF `Qwen3NextGatedDeltaNet` / `Qwen3_5GatedDeltaNet` block:
//! project `hidden -> (q, k, v, z, b, a)`, run a short causal conv over the
//! concatenated `q | k | v`, compute the log-decay `g = -exp(A_log) *
//! softplus(a + dt_bias)` and `beta = sigmoid(b)`, advance the delta-rule state
//! through [`delta_prefill`]/[`delta_step`], then a gated RMSNorm (`rms_norm(o) *
//! silu(z)`) and `out_proj`.
//!
//! Two checkpoint layouts share the math. Qwen3-Next fuses the projections into
//! `in_proj_qkvz` / `in_proj_ba`, whose per-key-head grouping (`[q, k, v, z]`
//! and `[b, a]`) is unwrapped here exactly as HF's
//! `fix_query_key_value_ordering`. Qwen3.5 ships the separate `in_proj_qkv` /
//! `in_proj_z` / `in_proj_b` / `in_proj_a` tensors. Both produce the flat
//! `q | k | v` conv input and per-head `[.., heads, dim]` activations.
//!
//! The short causal conv reuses [`conv1d_over_left_context`],
//! [`tail_of_left_context`] and [`conv1d_causal_step`] from `ssm.rs`; padded
//! prefill rows are inert because [`delta_prefill`] masks them at `real_len`.

use super::builder::{Builder, Ty, Val};
use super::config::Config;
use super::delta::{DeltaConfig, delta_prefill, delta_step};
use super::model::{ArgDecl, Consts, last_axis_rms_norm, take_arg, take_weight};
use super::moe::sigmoid;
use super::ssm::{
    add_last, conv1d_causal_step, conv1d_over_left_context, silu, softplus, tail_of_left_context,
    to_f32,
};

/// One delta layer's projection weights, in the checkpoint's own layout.
pub(crate) enum DeltaProjW {
    /// Qwen3-Next: fused `in_proj_qkvz` `[2*key_dim + 2*value_dim, H]` and
    /// `in_proj_ba` `[2*Hv, H]`.
    Fused { qkvz: Val, ba: Val },
    /// Qwen3.5: separate `in_proj_qkv` `[conv_dim, H]`, `in_proj_z`
    /// `[value_dim, H]`, `in_proj_b` and `in_proj_a` `[Hv, H]`.
    Split { qkv: Val, z: Val, b: Val, a: Val },
}

/// One GatedDeltaNet layer's weights.
pub(crate) struct DeltaMixerW {
    pub proj: DeltaProjW,
    /// `[conv_dim, 1, K]`, the torch depthwise Conv1d layout.
    pub conv_w: Val,
    /// `[Hv]`.
    pub dt_bias: Val,
    /// `[Hv]`.
    pub a_log: Val,
    /// `[Dv]`, the gated RMSNorm weight.
    pub norm_w: Val,
    /// `[H, value_dim]`.
    pub out_proj: Val,
}

/// One delta layer's carried state.
#[derive(Clone, Debug)]
pub(crate) struct DeltaLayerState {
    /// `[B, Hv, Dk, Dv]` f32 (prefill carries no batch axis).
    pub s: Val,
    /// `[B, K-1, conv_dim]` f32.
    pub conv: Val,
}

/// The flat projected pieces both layouts reduce to: `q`/`k` `[T, key_dim]`,
/// `v`/`z` `[T, value_dim]`, `b`/`a` `[T, Hv]`.
struct FlatProjections {
    q: Val,
    k: Val,
    v: Val,
    z: Val,
    b: Val,
    a: Val,
}

/// Unwrap the fused per-key-head `in_proj_qkvz` / `in_proj_ba` layout.
fn split_fused(
    b: &mut Builder,
    delta: &DeltaConfig,
    rows: usize,
    qkvz: &Val,
    ba: &Val,
) -> FlatProjections {
    let hk = delta.n_k_heads;
    let hf = delta.n_v_heads / delta.n_k_heads;
    let dk = delta.head_k_dim;
    let vh = hf * delta.head_v_dim;
    let key_dim = delta.key_dim();
    let value_dim = delta.value_dim();
    debug_assert_eq!(qkvz.ty.shape, vec![rows, 2 * key_dim + 2 * value_dim]);
    debug_assert_eq!(ba.ty.shape, vec![rows, 2 * delta.n_v_heads]);
    // The per-head widths the fused layout groups by: `[q, k, v, z]` in the
    // key/value projection, and `[b, a]` in the scalar one. Checking the target
    // element count against the projected tensor keeps the grouping honest when
    // `Hv > Hk` (a wrong width here compiles to a reshape element mismatch).
    let per_head_qkvz = 2 * dk + 2 * vh;
    let per_head_ba = 2 * hf;
    assert_eq!(
        rows * hk * per_head_qkvz,
        qkvz.ty.shape[0] * qkvz.ty.shape[1],
        "fused in_proj_qkvz per-head grouping {hk} x {per_head_qkvz}"
    );
    assert_eq!(
        rows * hk * per_head_ba,
        ba.ty.shape[0] * ba.ty.shape[1],
        "fused in_proj_ba per-head grouping {hk} x {per_head_ba}"
    );
    // [T, 2*K + 2*V] -> [T, Hk, 2*Dk + 2*Vh]; per head: [q, k, v, z].
    let grouped = b.reshape(qkvz, vec![rows, hk, per_head_qkvz]);
    let take = |b: &mut Builder, start: usize, width: usize| {
        b.slice(&grouped, &[(0, rows), (0, hk), (start, start + width)])
    };
    let q = take(b, 0, dk);
    let k = take(b, dk, dk);
    let v = take(b, 2 * dk, vh);
    let z = take(b, 2 * dk + vh, vh);
    // [T, Hk, W] -> [T, Hk*W] (head-major, the flat conv order).
    let q = b.reshape(&q, vec![rows, key_dim]);
    let k = b.reshape(&k, vec![rows, key_dim]);
    let v = b.reshape(&v, vec![rows, value_dim]);
    let z = b.reshape(&z, vec![rows, value_dim]);
    // [T, 2*Hv] -> [T, Hk, 2*Hv/Hk]; per head: [b, a] -> [T, Hv]. The per-head
    // b/a width is `Hv/Hk`, not the value-head dim (only q/k/v/z carry features).
    let grouped_ba = b.reshape(ba, vec![rows, hk, per_head_ba]);
    let bpart = b.slice(&grouped_ba, &[(0, rows), (0, hk), (0, hf)]);
    let apart = b.slice(&grouped_ba, &[(0, rows), (0, hk), (hf, 2 * hf)]);
    FlatProjections {
        q,
        k,
        v,
        z,
        b: b.reshape(&bpart, vec![rows, delta.n_v_heads]),
        a: b.reshape(&apart, vec![rows, delta.n_v_heads]),
    }
}

/// Split the separate Qwen3.5 projections into the flat pieces.
fn split_separate(
    b: &mut Builder,
    delta: &DeltaConfig,
    rows: usize,
    qkv: &Val,
    z: &Val,
    bpart: &Val,
    apart: &Val,
) -> FlatProjections {
    let key_dim = delta.key_dim();
    let value_dim = delta.value_dim();
    let q = b.slice(qkv, &[(0, rows), (0, key_dim)]);
    let k = b.slice(qkv, &[(0, rows), (key_dim, 2 * key_dim)]);
    let v = b.slice(qkv, &[(0, rows), (2 * key_dim, 2 * key_dim + value_dim)]);
    FlatProjections {
        q,
        k,
        v,
        z: z.clone(),
        b: bpart.clone(),
        a: apart.clone(),
    }
}

/// Project `rows` input rows and reduce both layouts to the flat pieces.
fn project(b: &mut Builder, delta: &DeltaConfig, w: &DeltaMixerW, x: &Val) -> FlatProjections {
    let rows = x.ty.shape[0];
    match &w.proj {
        DeltaProjW::Fused { qkvz, ba } => {
            let qkvz = b.linear_seq_proj(x, qkvz);
            let ba = b.linear_seq_proj(x, ba);
            split_fused(b, delta, rows, &qkvz, &ba)
        }
        DeltaProjW::Split { qkv, z, b: bp, a } => {
            let qkv = b.linear_seq_proj(x, qkv);
            let z = b.linear_seq_proj(x, z);
            let bp = b.linear_seq_proj(x, bp);
            let a = b.linear_seq_proj(x, a);
            split_separate(b, delta, rows, &qkv, &z, &bp, &a)
        }
    }
}

/// The log-decay gate `g = -exp(A_log) * softplus(a + dt_bias)` `[R, Hv]` and
/// `beta = sigmoid(b)` `[R, Hv]`.
fn gate_and_beta(
    b: &mut Builder,
    k: &Consts,
    delta: &DeltaConfig,
    w: &DeltaMixerW,
    a: &Val,
    bpart: &Val,
) -> (Val, Val) {
    let rows = a.ty.shape[0];
    let hv = delta.n_v_heads;
    let a_plus = add_last(b, a, &w.dt_bias);
    let sp = softplus(b, &a_plus);
    let a_log = to_f32(b, &w.a_log);
    let exp_a = b.exponential(&a_log);
    let exp_a = b.broadcast(&exp_a, &[1], vec![rows, hv]);
    let product = b.multiply(&exp_a, &sp);
    let g = b.negate(&product);
    (g, sigmoid(b, k, bpart))
}

/// The shared tail: gated RMSNorm over `Dv`, gate by `silu(z)`, flatten and
/// `out_proj`. `o`/`z` are `[R, Hv, Dv]`.
fn norm_gate_out(
    b: &mut Builder,
    k: &Consts,
    delta: &DeltaConfig,
    w: &DeltaMixerW,
    o: &Val,
    z: &Val,
) -> Val {
    let rows = o.ty.shape[0];
    // The gated norm is a plain RMSNorm (weight, no `1 + w` offset), unlike the
    // block norms of this family.
    let normed = last_axis_rms_norm(b, o, &w.norm_w, k, false);
    let gate = silu(b, z);
    let gated = b.multiply(&normed, &gate);
    let flat = b.reshape(&gated, vec![rows, delta.value_dim()]);
    b.linear_seq_proj(&flat, &w.out_proj)
}

/// One delta layer over a padded prompt `x [T, H]` with `real_len` live rows,
/// from the carried state `s0 [Hv, Dk, Dv]` and conv tail `conv0 [K-1, Cd]`.
/// Returns the output rows, `s_T`, and the advanced conv tail.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta_mixer_prefill(
    b: &mut Builder,
    k: &Consts,
    delta: &DeltaConfig,
    w: &DeltaMixerW,
    x: &Val,
    real_len: &Val,
    s0: &Val,
    conv0: &Val,
) -> (Val, Val, Val) {
    let rows = x.ty.shape[0];
    let kernel = delta.conv_kernel;
    let p = project(b, delta, w, x);
    // Short causal conv over the concatenated q | k | v.
    let qk = b.concatenate(&p.q, &p.k, 1);
    let mixed = b.concatenate(&qk, &p.v, 1);
    let conv0 = to_f32(b, conv0);
    let xp = b.concatenate(&conv0, &mixed, 0);
    let conv = conv1d_over_left_context(b, &xp, &w.conv_w, None, kernel);
    let tail = tail_of_left_context(b, &xp, real_len, kernel);
    let conv = silu(b, &conv);
    let (q, kk, v) = split_conv(b, delta, rows, &conv);
    let (q, kk) = repeat_heads(b, delta, &q, &kk);
    let (g, beta) = gate_and_beta(b, k, delta, w, &p.a, &p.b);
    let (o, s_t) = delta_prefill(b, delta, &q, &kk, &v, &g, &beta, s0, real_len);
    let z = b.reshape(&p.z, vec![rows, delta.n_v_heads, delta.head_v_dim]);
    let y = norm_gate_out(b, k, delta, w, &o, &z);
    (y, s_t, tail)
}

/// One decode step over `x [B, H]` from `st`; returns the output rows and the
/// advanced state.
pub(crate) fn gated_delta_mixer_step(
    b: &mut Builder,
    k: &Consts,
    delta: &DeltaConfig,
    w: &DeltaMixerW,
    x: &Val,
    st: &DeltaLayerState,
) -> (Val, DeltaLayerState) {
    let batch = x.ty.shape[0];
    let kernel = delta.conv_kernel;
    let p = project(b, delta, w, x);
    let qk = b.concatenate(&p.q, &p.k, 1);
    let mixed = b.concatenate(&qk, &p.v, 1);
    let (conv, tail) = conv1d_causal_step(b, &mixed, &st.conv, &w.conv_w, None, kernel);
    let conv = silu(b, &conv);
    let (q, kk, v) = split_conv(b, delta, batch, &conv);
    let (q, kk) = repeat_heads(b, delta, &q, &kk);
    let (g, beta) = gate_and_beta(b, k, delta, w, &p.a, &p.b);
    let (o, s) = delta_step(b, delta, &q, &kk, &v, &g, &beta, &st.s);
    let z = b.reshape(&p.z, vec![batch, delta.n_v_heads, delta.head_v_dim]);
    let y = norm_gate_out(b, k, delta, w, &o, &z);
    (y, DeltaLayerState { s, conv: tail })
}

/// Split the `[R, conv_dim]` conv output into head-shaped `q`, `k`, `v`.
fn split_conv(b: &mut Builder, delta: &DeltaConfig, rows: usize, conv: &Val) -> (Val, Val, Val) {
    let key_dim = delta.key_dim();
    let value_dim = delta.value_dim();
    let q = b.slice(conv, &[(0, rows), (0, key_dim)]);
    let kk = b.slice(conv, &[(0, rows), (key_dim, 2 * key_dim)]);
    let v = b.slice(conv, &[(0, rows), (2 * key_dim, 2 * key_dim + value_dim)]);
    (
        b.reshape(&q, vec![rows, delta.n_k_heads, delta.head_k_dim]),
        b.reshape(&kk, vec![rows, delta.n_k_heads, delta.head_k_dim]),
        b.reshape(&v, vec![rows, delta.n_v_heads, delta.head_v_dim]),
    )
}

/// Repeat `q`/`k` from `Hk` to `Hv` heads when `Hv > Hk` (`repeat_interleave`:
/// head `h` maps to `Hv/Hk` consecutive output heads).
fn repeat_heads(b: &mut Builder, delta: &DeltaConfig, q: &Val, k: &Val) -> (Val, Val) {
    let (hk, hv) = (delta.n_k_heads, delta.n_v_heads);
    if hv == hk {
        return (q.clone(), k.clone());
    }
    let repeat = hv / hk;
    let dk = delta.head_k_dim;
    let lead = q.ty.shape[..q.ty.shape.len() - 2].to_vec();
    let lead_rank = lead.len();
    let expand = |b: &mut Builder, x: &Val| -> Val {
        let mut wide_shape = lead.clone();
        wide_shape.extend([hk, repeat, dk]);
        // Map [.., hk, dk] to [.., hk, repeat, dk]: the dk axis moves out by one.
        let mut dims: Vec<usize> = (0..=lead_rank).collect();
        dims.push(lead_rank + 2);
        let wide = b.broadcast(x, &dims, wide_shape);
        let mut out = lead.clone();
        out.extend([hv, dk]);
        b.reshape(&wide, out)
    };
    (expand(b, q), expand(b, k))
}

/// Take one delta layer's weights in the order `push_ssm_layer_specs`
/// (`weights.rs`) lists them.
pub(super) fn take_delta_mixer_weights(
    b: &mut Builder,
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    li: usize,
) -> DeltaMixerW {
    let delta = c
        .delta
        .as_ref()
        .expect("a GatedDelta mixer implies a DeltaConfig");
    let h = c.hidden;
    let loc = |name: &str| format!("params['layers'][{li}]['linear_attn.{name}']");
    let proj = if c.delta_fused_proj {
        let qkvz = take_weight(
            b,
            decls,
            idx,
            c,
            2 * delta.key_dim() + 2 * delta.value_dim(),
            h,
            loc("in_proj_qkvz"),
        );
        let ba = take_weight(b, decls, idx, c, 2 * delta.n_v_heads, h, loc("in_proj_ba"));
        DeltaProjW::Fused { qkvz, ba }
    } else {
        let qkv = take_weight(b, decls, idx, c, delta.conv_dim(), h, loc("in_proj_qkv"));
        let z = take_weight(b, decls, idx, c, delta.value_dim(), h, loc("in_proj_z"));
        let bp = take_weight(b, decls, idx, c, delta.n_v_heads, h, loc("in_proj_b"));
        let a = take_weight(b, decls, idx, c, delta.n_v_heads, h, loc("in_proj_a"));
        DeltaProjW::Split { qkv, z, b: bp, a }
    };
    let conv_dim = delta.conv_dim();
    let conv_w = take_arg(
        decls,
        idx,
        Ty::f32(vec![conv_dim, 1, delta.conv_kernel]),
        loc("conv1d.weight"),
    );
    let dt_bias = take_arg(decls, idx, Ty::f32(vec![delta.n_v_heads]), loc("dt_bias"));
    let a_log = take_arg(decls, idx, Ty::f32(vec![delta.n_v_heads]), loc("A_log"));
    let norm_w = take_arg(
        decls,
        idx,
        Ty::f32(vec![delta.head_v_dim]),
        loc("norm.weight"),
    );
    let out_proj = take_weight(b, decls, idx, c, h, delta.value_dim(), loc("out_proj"));
    DeltaMixerW {
        proj,
        conv_w,
        dt_bias,
        a_log,
        norm_w,
        out_proj,
    }
}
