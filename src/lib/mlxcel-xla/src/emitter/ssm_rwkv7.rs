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

//! RWKV7 time-mix kernel and channel mix (issue #3355).
//!
//! The reference is the MLX eager `src/models/rwkv7.rs`. Its WKV7 recurrence is
//! `S_t = S_{t-1} diag(w_t) + (S_{t-1} a_t) b_t^T + v_t k_t^T`, `y_t = S_t r_t`,
//! all in f32. Because `(S a) b^T = S (a b^T)`, one step is the affine map
//! `S -> S M_t + v_t k_t^T` with `M_t = diag(w_t) + a_t b_t^T`. Prefill composes
//! those maps with a log-depth inclusive scan inside a bounded chunk instead of
//! unrolling one step per prompt row: the chunk is a static, part of the
//! artifact identity, and a padded row contributes the scan identity (`M = I`,
//! `v k^T = 0`), so it leaves both the state and the token shifts unchanged.
//!
//! The step form is the single-token decode (and each row of a ragged decode).

use super::builder::{Builder, Precision, ProjectionLayout, Val};
use super::config::Config;
use super::rwkv7_config::{RWKV7_DECAY_COEF, RWKV7_GROUP_NORM_EPS, RWKV7_L2_EPS, Rwkv7Config};
use super::ssm::{splat, to_f32};

/// One low-rank adapter (`lora.0` then `lora.2`), the second projection's bias
/// optional (`g_lora` has none in the fla-hub export).
#[derive(Clone, Debug)]
pub(super) struct LoraW {
    pub lin1: Val,
    pub lin2: Val,
    pub bias: Option<Val>,
}

/// The adapter's activation, applied between `lin1` and `lin2` exactly as
/// `LoRA::forward` in the reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LoraAct {
    None,
    Tanh,
    Sigmoid,
}

/// One RWKV7 block's weights in the order `take_layer_weights` declares them.
#[derive(Clone, Debug)]
pub(super) struct Rwkv7MixerW {
    /// Layer 0's model-wide pre-norm (`None` on every later layer).
    pub pre_norm: Option<Val>,
    /// The six time-mix shift mixing vectors `x_r` / `x_w` / `x_k` / `x_v` /
    /// `x_a` / `x_g`, in that order.
    pub x_shift: [Val; 6],
    /// Per-head vectors `[n_heads, head_dim]`.
    pub k_k: Val,
    pub k_a: Val,
    pub r_k: Val,
    pub r_proj: Val,
    pub k_proj: Val,
    pub v_proj: Val,
    pub o_proj: Val,
    /// The per-head group LayerNorm, `[n_heads, head_dim]` each.
    pub g_norm_w: Val,
    pub g_norm_b: Val,
    pub w_lora: LoraW,
    pub a_lora: LoraW,
    pub g_lora: LoraW,
    /// The value-residual adapter; absent on layer 0, which has no earlier value.
    pub v_lora: Option<LoraW>,
    /// Channel mix: `key [inter, hidden]`, `value [hidden, inter]`, shift `x_k`.
    pub ffn_key: Val,
    pub ffn_value: Val,
    pub ffn_x_k: Val,
}

fn sigmoid(b: &mut Builder, x: &Val) -> Val {
    let one = splat(b, 1.0, &x.ty.shape);
    let negative = b.negate(x);
    let exponential = b.exponential(&negative);
    let denominator = b.add(&one, &exponential);
    b.divide(&one, &denominator)
}

fn relu(b: &mut Builder, x: &Val) -> Val {
    let zero = splat(b, 0.0, &x.ty.shape);
    b.maximum(x, &zero)
}

/// Bias-free RMSNorm over the last axis in f32 (`x * rsqrt(mean(x^2)+eps) * w`).
/// Uses `w`'s flat `[hidden]` shape; all activations are rank two.
fn rms_rows(b: &mut Builder, x: &Val, w: &Val, eps: f32) -> Val {
    let [rows, width] = x.ty.shape.as_slice() else {
        panic!("RWKV7 norms take rank-2 activations");
    };
    let (rows, width) = (*rows, *width);
    let x = to_f32(b, x);
    let square = b.multiply(&x, &x);
    let zero = b.const_f32(0.0);
    let sum = b.reduce_add(&square, 1, &zero);
    let width_splat = splat(b, width as f32, &sum.ty.shape);
    let mean = b.divide(&sum, &width_splat);
    let eps_splat = splat(b, eps, &mean.ty.shape);
    let stabilized = b.add(&mean, &eps_splat);
    let denom = b.rsqrt(&stabilized);
    let denom = b.broadcast(&denom, &[0], vec![rows, width]);
    let normed = b.multiply(&x, &denom);
    let w = to_f32(b, w);
    let w = b.reshape(&w, vec![width]);
    let w = b.broadcast(&w, &[1], vec![rows, width]);
    b.multiply(&normed, &w)
}

/// The per-head LayerNorm of the reference (`LayerNormPerHead`), eps 6.4e-4.
fn group_norm(b: &mut Builder, x: &Val, w: &Val, bias: &Val) -> Val {
    let [rows, heads, dim] = x.ty.shape.as_slice() else {
        panic!("RWKV7 group norm takes [N,H,D]");
    };
    let (rows, heads, dim) = (*rows, *heads, *dim);
    let x = to_f32(b, x);
    let zero = b.const_f32(0.0);
    let inv_dim = splat(b, 1.0 / dim as f32, &[rows, heads]);
    let sum = b.reduce_add(&x, 2, &zero);
    let mean = b.multiply(&sum, &inv_dim);
    let mean = b.broadcast(&mean, &[0, 1], vec![rows, heads, dim]);
    let centered = b.subtract(&x, &mean);
    let square = b.multiply(&centered, &centered);
    let variance = b.reduce_add(&square, 2, &zero);
    let var = b.multiply(&variance, &inv_dim);
    let eps_splat = splat(b, RWKV7_GROUP_NORM_EPS, &var.ty.shape);
    let var_eps = b.add(&var, &eps_splat);
    let std = b.sqrt(&var_eps);
    let std = b.broadcast(&std, &[0, 1], vec![rows, heads, dim]);
    let normed = b.divide(&centered, &std);
    // The checkpoint stores the per-head weight and bias flat (`[hidden]`); the
    // reference reshapes them to `[heads, head_dim]`.
    let w = to_f32(b, w);
    let w = b.reshape(&w, vec![heads, dim]);
    let w = b.broadcast(&w, &[1, 2], vec![rows, heads, dim]);
    let bias = to_f32(b, bias);
    let bias = b.reshape(&bias, vec![heads, dim]);
    let bias = b.broadcast(&bias, &[1, 2], vec![rows, heads, dim]);
    let scaled = b.multiply(&normed, &w);
    b.add(&scaled, &bias)
}

/// Preserve the inputs to the WKV recurrence and the squared-ReLU channel
/// mix. Rounding them to f16 changed the second greedy token on RWKV7 0.1B
/// with the checkpoint vocabulary. Keep f16 storage and the ordinary
/// projection policy for the time-mix output and language model head.
fn mixer_projection(b: &mut Builder, x: &Val, weight: &Val) -> Val {
    if b.precision() != Precision::F16 {
        return b.linear_seq_proj(x, weight);
    }
    let input = to_f32(b, x);
    let weight = to_f32(b, weight);
    let axis = match b.projection_layout() {
        ProjectionLayout::InOut => 0,
        ProjectionLayout::OutIn => 1,
    };
    let shape = vec![input.ty.shape[0], weight.ty.shape[1 - axis]];
    b.dot_general_f32(&input, &weight, &[1], &[axis], shape)
}

/// LoRA-style low-rank adapter with its activation between the two projections.
fn lora(b: &mut Builder, w: &LoraW, x: &Val, act: LoraAct) -> Val {
    let hidden = mixer_projection(b, x, &w.lin1);
    let hidden = match act {
        LoraAct::None => hidden,
        LoraAct::Tanh => b.tanh(&hidden),
        LoraAct::Sigmoid => sigmoid(b, &hidden),
    };
    let out = mixer_projection(b, &hidden, &w.lin2);
    match &w.bias {
        Some(bias) => {
            let bias = to_f32(b, bias);
            let bias = b.broadcast(&bias, &[1], out.ty.shape.clone());
            b.add(&out, &bias)
        }
        None => out,
    }
}

/// Batched `[N,Hh,D,D] @ [N,Hh,D,D]`, kept in f32.
fn mm4(b: &mut Builder, lhs: &Val, rhs: &Val) -> Val {
    let [n, h, d, _] = lhs.ty.shape.as_slice() else {
        panic!("RWKV7 matrix product takes rank-4 operands");
    };
    let (n, h, d) = (*n, *h, *d);
    b.dot_general_keep_f32(lhs, rhs, &[0, 1], &[0, 1], &[3], &[2], vec![n, h, d, d])
}

/// Batched `[N,Hh,D,D] @ [N,Hh,D,1] -> [N,Hh,D]`, kept in f32.
fn mv4(b: &mut Builder, lhs: &Val, rhs: &Val) -> Val {
    let [n, h, d, _] = lhs.ty.shape.as_slice() else {
        panic!("RWKV7 matrix-vector product takes rank-4 operands");
    };
    let (n, h, d) = (*n, *h, *d);
    let out = b.dot_general_keep_f32(lhs, rhs, &[0, 1], &[0, 1], &[3], &[2], vec![n, h, d, 1]);
    b.reshape(&out, vec![n, h, d])
}

/// `[Hh,D,D] @ [Hh,D,D]`, kept in f32.
fn mm3(b: &mut Builder, lhs: &Val, rhs: &Val) -> Val {
    let [h, d, _] = lhs.ty.shape.as_slice() else {
        panic!("RWKV7 matrix product takes rank-3 operands");
    };
    let (h, d) = (*h, *d);
    b.dot_general_keep_f32(lhs, rhs, &[0], &[0], &[2], &[1], vec![h, d, d])
}

/// `[N,Hh,D] -> [N,Hh,D,1]`, the right operand of a matvec.
fn column(b: &mut Builder, v: &Val) -> Val {
    let shape = v.ty.shape.clone();
    b.reshape(v, vec![shape[0], shape[1], shape[2], 1])
}

/// Broadcast `[N,Hh,D]` to `[N,Hh,D,D]` along the row (dim 2) or the column
/// (dim 3) axis.
fn heads4(b: &mut Builder, v: &Val, axis: usize) -> Val {
    let [n, h, d] = v.ty.shape.as_slice() else {
        panic!("RWKV7 per-head operand must be [N,H,D]");
    };
    let dims = if axis == 2 { [0, 1, 2] } else { [0, 1, 3] };
    b.broadcast(v, &dims, vec![*n, *h, *d, *d])
}

/// `[Hh,D,D]` broadcast to `[N,Hh,D,D]`.
fn state4(b: &mut Builder, v: &Val, rows: usize) -> Val {
    let [h, d, _] = v.ty.shape.as_slice() else {
        panic!("RWKV7 state must be [H,D,D]");
    };
    b.broadcast(v, &[1, 2, 3], vec![rows, *h, *d, *d])
}

/// `iota(n) == iota(m)` over `[D,D]`, the scan identity's diagonal.
fn identity(b: &mut Builder, dim: usize) -> Val {
    let i = b.iota(dim);
    let row = b.broadcast(&i, &[1], vec![dim, dim]);
    let col = b.broadcast(&i, &[0], vec![dim, dim]);
    b.compare("EQ", &row, &col, "SIGNED")
}

/// Shift `x [N,Hh,D,D]` down by `by` rows, filling the new prefix with `fill`.
fn shift4(b: &mut Builder, x: &Val, by: usize, fill: &Val) -> Val {
    let [n, h, d, _] = x.ty.shape.as_slice() else {
        panic!("RWKV7 scan shift takes a rank-4 operand");
    };
    let kept = b.slice(x, &[(0, n - by), (0, *h), (0, *d), (0, *d)]);
    b.concatenate(fill, &kept, 0)
}

/// One WKV7 step over a batch of rows: `S' = S diag(w) + (S a) b^T + v k^T`,
/// `y = S' r`. Every operand is per row except the state.
#[allow(clippy::too_many_arguments)]
fn wkv7_step(
    b: &mut Builder,
    r: &Val,
    w: &Val,
    k: &Val,
    v: &Val,
    a: &Val,
    bv: &Val,
    state: &Val,
) -> (Val, Val) {
    let s = to_f32(b, state);
    let a_col = column(b, a);
    let sa = mv4(b, &s, &a_col);
    let sa4 = heads4(b, &sa, 2);
    let bv4 = heads4(b, bv, 3);
    let sab = b.multiply(&sa4, &bv4);
    let v4 = heads4(b, v, 2);
    let k4 = heads4(b, k, 3);
    let vk = b.multiply(&v4, &k4);
    let w4 = heads4(b, w, 3);
    let kept = b.multiply(&s, &w4);
    let partial = b.add(&kept, &vk);
    let advanced = b.add(&partial, &sab);
    let r_col = column(b, r);
    let y = mv4(b, &advanced, &r_col);
    (y, advanced)
}

/// The chunked WKV7 prefill scan over `[T,Hh,D]` operands from `s0 [Hh,D,D]`.
///
/// Padded rows (`t >= real_len`) compose the identity, so they leave the state
/// unchanged. The returned `y` has one row per prompt row.
#[allow(clippy::too_many_arguments)]
fn wkv7_prefill(
    b: &mut Builder,
    r: &Val,
    w: &Val,
    k: &Val,
    v: &Val,
    a: &Val,
    bv: &Val,
    s0: &Val,
    real_len: &Val,
    chunk: usize,
) -> (Val, Val) {
    let [t, h, d] = r.ty.shape.as_slice() else {
        panic!("RWKV7 prefill operands must be [T,H,D]");
    };
    let (t, h, d) = (*t, *h, *d);
    assert!(chunk > 0, "RWKV7 chunk must be positive");
    let mut state = to_f32(b, s0);
    let eye = identity(b, d);
    // The f32 identity the scan fills with; `eye` itself is the selection predicate.
    let one_matrix = splat(b, 1.0, &[d, d]);
    let zero_matrix = splat(b, 0.0, &[d, d]);
    let eye_value = b.select(&eye, &one_matrix, &zero_matrix);
    let zero = b.const_f32(0.0);
    let row_index = b.iota(t);
    let mut output: Option<Val> = None;
    for begin in (0..t).step_by(chunk) {
        let end = (begin + chunk).min(t);
        let rows = end - begin;
        let block = |b: &mut Builder, x: &Val| b.slice(x, &[(begin, end), (0, h), (0, d)]);
        let (rb, wb, kb, vb, ab, bb) = (
            block(b, r),
            block(b, w),
            block(b, k),
            block(b, v),
            block(b, a),
            block(b, bv),
        );
        let eye4 = b.broadcast(&eye, &[2, 3], vec![rows, h, d, d]);
        let eye4_value = b.broadcast(&eye_value, &[2, 3], vec![rows, h, d, d]);
        let zeros = b.broadcast(&zero, &[], vec![rows, h, d, d]);
        // M_t = diag(w_t) + a_t b_t^T; v_t k_t^T is the additive term.
        let w4 = heads4(b, &wb, 3);
        let diagonal = b.select(&eye4, &w4, &zeros);
        let a4 = heads4(b, &ab, 2);
        let b4 = heads4(b, &bb, 3);
        let rank_one = b.multiply(&a4, &b4);
        let mut m = b.add(&diagonal, &rank_one);
        let v4 = heads4(b, &vb, 2);
        let k4 = heads4(b, &kb, 3);
        let mut acc = b.multiply(&v4, &k4);
        // A padded row composes the identity (M = I, v k^T = 0).
        let live = b.slice(&row_index, &[(begin, end)]);
        let limit = b.broadcast(real_len, &[], vec![rows]);
        let live = b.compare("LT", &live, &limit, "SIGNED");
        let mask = b.bit_mask(&live);
        let mask = b.broadcast(&mask, &[0], vec![rows, h, d, d]);
        m = b.select_f32_bits(&mask, &m, Some(&eye4_value));
        acc = b.select_f32_bits(&mask, &acc, None);
        // Inclusive affine scan. Pair (A, B) maps S -> S A + B, and composing an
        // earlier pair (A1, B1) with a later (A2, B2) is (A1 A2, B1 A2 + B2).
        let mut by = 1;
        while by < rows {
            let eye_fill = b.broadcast(&eye_value, &[2, 3], vec![by, h, d, d]);
            let zero_fill = b.broadcast(&zero, &[], vec![by, h, d, d]);
            let m_prev = shift4(b, &m, by, &eye_fill);
            let acc_prev = shift4(b, &acc, by, &zero_fill);
            let m_next = mm4(b, &m_prev, &m);
            let carried = mm4(b, &acc_prev, &m);
            let acc_next = b.add(&carried, &acc);
            m = m_next;
            acc = acc_next;
            by *= 2;
        }
        // y_t = S_in (A_t r_t) + B_t r_t: the prefix matrix reads the state and
        // the accumulated `v k^T` terms separately, so each is one matvec.
        let r_rhs = column(b, &rb);
        let read = mv4(b, &m, &r_rhs);
        let read_rhs = column(b, &read);
        let carried_state = state4(b, &state, rows);
        let carried = mv4(b, &carried_state, &read_rhs);
        let added = mv4(b, &acc, &r_rhs);
        let y = b.add(&carried, &added);
        output = Some(match output {
            Some(previous) => b.concatenate(&previous, &y, 0),
            None => y,
        });
        let last = |b: &mut Builder, x: &Val| {
            let tail = b.slice(x, &[(rows - 1, rows), (0, h), (0, d), (0, d)]);
            b.reshape(&tail, vec![h, d, d])
        };
        let m_last = last(b, &m);
        let acc_last = last(b, &acc);
        let carried = mm3(b, &state, &m_last);
        state = b.add(&carried, &acc_last);
        assert_eq!(
            state.ty.shape,
            vec![h, d, d],
            "the scan keeps [H,D,D] state"
        );
    }
    (
        output.expect("an RWKV7 prefill needs at least one row"),
        state,
    )
}

/// The shifted view of a time-mix (or channel-mix) input. In a sequence the
/// previous token's state leads and the input's own rows shift down by one; in a
/// decode each row's previous value is already its own (`previous` has the same
/// `[B, hidden]` rank), so it is used as-is.
fn token_shift(b: &mut Builder, x: &Val, previous: &Val, sequence: bool) -> Val {
    let [rows, width] = x.ty.shape.as_slice() else {
        panic!("RWKV7 token shift takes a rank-2 activation");
    };
    if !sequence {
        return previous.clone();
    }
    let previous = b.reshape(previous, vec![1, *width]);
    if *rows == 1 {
        return previous;
    }
    let kept = b.slice(x, &[(0, rows - 1), (0, *width)]);
    b.concatenate(&previous, &kept, 0)
}

/// Everything the time mix produces per row: the six per-head WKV7 operands,
/// the gate, and the value residual the next layer reads.
pub(super) struct TimeMixHeads {
    pub r: Val,
    pub w: Val,
    pub k: Val,
    pub v: Val,
    pub a: Val,
    pub b: Val,
    /// The unnormalized key `[N,H,D]`, used by the `r_k` term.
    pub key: Val,
    pub receptance: Val,
    pub value: Val,
    pub gate: Val,
    pub v_first: Val,
}

impl TimeMixHeads {
    fn shape(&self) -> (usize, usize, usize) {
        let s = &self.r.ty.shape;
        (s[0], s[1], s[2])
    }
}

/// Project one time-mix input into its WKV7 operands, following
/// `Rwkv7TimeMixing::forward` op for op.
#[allow(clippy::too_many_arguments)]
fn project_time_mix(
    b: &mut Builder,
    c: &Rwkv7Config,
    w: &Rwkv7MixerW,
    x: &Val,
    previous: &Val,
    sequence: bool,
    v_first: Option<&Val>,
) -> TimeMixHeads {
    let [rows, hidden] = x.ty.shape.as_slice() else {
        panic!("RWKV7 time mix takes a rank-2 activation");
    };
    let (rows, hidden, heads, dim) = (*rows, *hidden, c.n_heads, c.head_dim);
    let x = to_f32(b, x);
    let x_prev = token_shift(b, &x, previous, sequence);
    let xx = b.subtract(&x_prev, &x);
    let mut shifted = Vec::with_capacity(6);
    for vector in &w.x_shift {
        let vector = to_f32(b, vector);
        let vector = b.broadcast(&vector, &[1], vec![rows, hidden]);
        let mixed = b.multiply(&xx, &vector);
        shifted.push(b.add(&x, &mixed));
    }
    let project = |b: &mut Builder, x: &Val, w: &Val| {
        let out = mixer_projection(b, x, w);
        b.reshape(&out, vec![rows, heads, dim])
    };
    let key = project(b, &shifted[2], &w.k_proj);
    let value = project(b, &shifted[3], &w.v_proj);
    let receptance = project(b, &shifted[0], &w.r_proj);
    // The key has three element-wise consumers and the receptance one. Both
    // need detaching: with only the key detached, IREE fuses their product into
    // the receptance projection instead.
    let (key, receptance) = if b.detaches_shared_projections() {
        b.detach_pair(&key, &receptance)
    } else {
        (key, receptance)
    };
    let raw = lora(b, &w.a_lora, &shifted[4], LoraAct::None);
    let iclr = sigmoid(b, &raw);
    let iclr = b.reshape(&iclr, vec![rows, heads, dim]);
    let gate = lora(b, &w.g_lora, &shifted[5], LoraAct::Sigmoid);
    // Layer 0 seeds the value residual; later layers mix it into their own value.
    let (value, v_first) = match (&w.v_lora, v_first) {
        (None, _) => (value.clone(), value),
        (Some(lora_w), Some(earlier)) => {
            let raw = lora(b, lora_w, &shifted[3], LoraAct::None);
            let mix = sigmoid(b, &raw);
            let mix = b.reshape(&mix, vec![rows, heads, dim]);
            let diff = b.subtract(earlier, &value);
            let weighted = b.multiply(&diff, &mix);
            let adjusted = b.add(&value, &weighted);
            (adjusted, earlier.clone())
        }
        (Some(_), None) => panic!("an RWKV7 layer above layer 0 needs the value residual"),
    };
    let raw = lora(b, &w.w_lora, &shifted[1], LoraAct::Tanh);
    let decay = sigmoid(b, &raw);
    let decay = b.reshape(&decay, vec![rows, heads, dim]);
    let coefficient = splat(b, -RWKV7_DECAY_COEF, &decay.ty.shape);
    let scaled_decay = b.multiply(&coefficient, &decay);
    let decay = b.exponential(&scaled_decay);
    // kk = l2norm(key * k_k); the delta term uses -kk and kk * iclr, and the key
    // itself is scaled by (1 + (iclr - 1) k_a).
    let k_k = to_f32(b, &w.k_k);
    let k_k = b.reshape(&k_k, vec![heads, dim]);
    let k_k = b.broadcast(&k_k, &[1, 2], vec![rows, heads, dim]);
    let scaled = b.multiply(&key, &k_k);
    let zero = b.const_f32(0.0);
    let square = b.multiply(&scaled, &scaled);
    let sum = b.reduce_add(&square, 2, &zero);
    let norm = b.sqrt(&sum);
    let floor = splat(b, RWKV7_L2_EPS, &norm.ty.shape);
    let norm = b.maximum(&norm, &floor);
    let norm = b.broadcast(&norm, &[0, 1], vec![rows, heads, dim]);
    let kk = b.divide(&scaled, &norm);
    let one = splat(b, 1.0, &iclr.ty.shape);
    let k_a = to_f32(b, &w.k_a);
    let k_a = b.reshape(&k_a, vec![heads, dim]);
    let k_a = b.broadcast(&k_a, &[1, 2], vec![rows, heads, dim]);
    let centered = b.subtract(&iclr, &one);
    let adjust = b.multiply(&centered, &k_a);
    let scale = b.add(&one, &adjust);
    let key_adjusted = b.multiply(&key, &scale);
    let a = b.negate(&kk);
    let b_vec = b.multiply(&kk, &iclr);
    TimeMixHeads {
        r: receptance.clone(),
        w: decay,
        k: key_adjusted,
        v: value.clone(),
        a,
        b: b_vec,
        key,
        receptance,
        value,
        gate,
        v_first,
    }
}

/// Finish a time mix: per-head norm, the `r_k` term, the gate, `o_proj`.
fn finish_time_mix(b: &mut Builder, c: &Config, w: &Rwkv7MixerW, t: &TimeMixHeads, y: &Val) -> Val {
    let (rows, heads, dim) = t.shape();
    let normed = group_norm(b, y, &w.g_norm_w, &w.g_norm_b);
    let r_k = to_f32(b, &w.r_k);
    let r_k = b.broadcast(&r_k, &[1, 2], vec![rows, heads, dim]);
    let product = b.multiply(&t.receptance, &t.key);
    let rk = b.multiply(&product, &r_k);
    let zero = b.const_f32(0.0);
    let rk = b.reduce_add(&rk, 2, &zero);
    let rk = b.broadcast(&rk, &[0, 1], vec![rows, heads, dim]);
    let contribution = b.multiply(&rk, &t.value);
    let out = b.add(&normed, &contribution);
    let out = b.reshape(&out, vec![rows, c.hidden]);
    let out = b.multiply(&out, &t.gate);
    b.linear_seq_proj(&out, &w.o_proj)
}

/// The channel mix: `value(relu(key(xx))^2)` over the token-shifted activations.
fn channel_mix(b: &mut Builder, w: &Rwkv7MixerW, x: &Val, previous: &Val, sequence: bool) -> Val {
    let [rows, hidden] = x.ty.shape.as_slice() else {
        panic!("RWKV7 channel mix takes a rank-2 activation");
    };
    let x = to_f32(b, x);
    let x_prev = token_shift(b, &x, previous, sequence);
    let scale = to_f32(b, &w.ffn_x_k);
    let scale = b.broadcast(&scale, &[1], vec![*rows, *hidden]);
    let diff = b.subtract(&x_prev, &x);
    let mixed = b.multiply(&diff, &scale);
    let xx = b.add(&x, &mixed);
    let projected = mixer_projection(b, &xx, &w.ffn_key);
    let key = relu(b, &projected);
    let key = b.multiply(&key, &key);
    mixer_projection(b, &key, &w.ffn_value)
}

/// One RWKV7 prefill block: `x + time_mix(norm(x))` then the channel mix. The
/// padded rows past `real_len` leave the returned state untouched.
#[allow(clippy::too_many_arguments)]
pub(super) fn prefill_block(
    b: &mut Builder,
    c: &Config,
    r: &Rwkv7Config,
    w: &Rwkv7MixerW,
    attn_norm: &Val,
    ffn_norm: &Val,
    x: &Val,
    previous: (&Val, &Val),
    state: &Val,
    real_len: &Val,
    v_first: Option<&Val>,
) -> (Val, Val, Val, Val, Val) {
    let x = match &w.pre_norm {
        Some(pre_norm) => rms_rows(b, x, pre_norm, r.norm_eps),
        None => x.clone(),
    };
    let hn = rms_rows(b, &x, attn_norm, r.norm_eps);
    let t = project_time_mix(b, r, w, &hn, previous.0, true, v_first);
    let (y, advanced) = wkv7_prefill(
        b,
        &t.r,
        &t.w,
        &t.k,
        &t.v,
        &t.a,
        &t.b,
        state,
        real_len,
        r.chunk_size,
    );
    let y = finish_time_mix(b, c, w, &t, &y);
    let x1 = b.add(&x, &y);
    let hf = rms_rows(b, &x1, ffn_norm, r.norm_eps);
    let mixed = channel_mix(b, w, &hf, previous.1, true);
    let out = b.add(&x1, &mixed);
    let (attn_shift, ffn_shift) = last_row_or_keep(b, &hn, &hf, previous, real_len, c.hidden);
    (out, advanced, attn_shift, ffn_shift, t.v_first)
}

/// The row at `real_len - 1` (or the unchanged input when `real_len == 0`).
fn last_row_or_keep(
    b: &mut Builder,
    attn_normed: &Val,
    ffn_normed: &Val,
    previous: (&Val, &Val),
    real_len: &Val,
    hidden: usize,
) -> (Val, Val) {
    let one = b.const_i32(1);
    let zero = b.const_i32(0);
    let last = b.subtract(real_len, &one);
    let index = b.maximum(&last, &zero);
    let live = b.compare("GT", real_len, &zero, "SIGNED");
    let mask = b.bit_mask(&live);
    let mask = b.broadcast(&mask, &[], vec![hidden]);
    let pick = |b: &mut Builder, x: &Val, kept: &Val| {
        let row = b.dynamic_slice(x, &[&index, &zero], vec![1, hidden]);
        let row = b.reshape(&row, vec![hidden]);
        let kept = b.reshape(kept, vec![hidden]);
        b.select_f32_bits(&mask, &row, Some(&kept))
    };
    (
        pick(b, attn_normed, previous.0),
        pick(b, ffn_normed, previous.1),
    )
}

/// One RWKV7 decode step over `[B,H]` rows. Each row advances its own state.
#[allow(clippy::too_many_arguments)]
pub(super) fn step_block(
    b: &mut Builder,
    c: &Config,
    r: &Rwkv7Config,
    w: &Rwkv7MixerW,
    attn_norm: &Val,
    ffn_norm: &Val,
    x: &Val,
    previous: (&Val, &Val),
    state: &Val,
    v_first: Option<&Val>,
) -> (Val, Val, Val, Val, Val) {
    let x = match &w.pre_norm {
        Some(pre_norm) => rms_rows(b, x, pre_norm, r.norm_eps),
        None => x.clone(),
    };
    let hn = rms_rows(b, &x, attn_norm, r.norm_eps);
    let t = project_time_mix(b, r, w, &hn, previous.0, false, v_first);
    let (y, advanced) = wkv7_step(b, &t.r, &t.w, &t.k, &t.v, &t.a, &t.b, state);
    let y = finish_time_mix(b, c, w, &t, &y);
    let x1 = b.add(&x, &y);
    let hf = rms_rows(b, &x1, ffn_norm, r.norm_eps);
    let mixed = channel_mix(b, w, &hf, previous.1, false);
    let out = b.add(&x1, &mixed);
    (out, advanced, hn, hf, t.v_first)
}
