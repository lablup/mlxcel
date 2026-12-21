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

//! Shared Mixture-of-Experts FFN graph primitive (issue #500).
//!
//! A MoE layer replaces the dense SwiGLU MLP with a router that selects the top-k
//! of N experts. [`moe_block`] emits the whole block over the already-normed `[N, H]`
//! hidden (no pre-norm, no residual: the transformer layer owns those), and
//! `emitter/model.rs` calls it from one FFN dispatch site (`emit_ffn_body`) that
//! reaches prefill, ragged / batched decode, and single-token decode (which reshapes
//! `[H]` to `[1, H]`), exactly as the shared attention core (issue #494) does for
//! attention. The primitive is parameterized by [`MoeConfig`] so #501 can add MoE
//! families (Mixtral, Qwen2-MoE, and, once their attention lands, Qwen3-MoE /
//! DeepSeek) by setting the routing knobs and wiring `weight_specs`, without
//! touching the routing math here.
//!
//! # Routing math (softmax-before-top-k)
//!
//! Matching HF Mixtral / Qwen2-MoE / DeepSeek (`scoring_func = "softmax"`):
//!
//! 1. `router_logits = hn @ Wr^T` over the `[N, H]` post-attention-norm hidden.
//! 2. `probs = softmax(router_logits)` over ALL experts.
//! 3. Select the `top_k` largest probs (iterative argmax, each pick masked to
//!    `-inf` so the next argmax skips it; this reproduces `torch.topk`'s
//!    lower-index tie-break exactly).
//! 4. Renormalize the selected probs to sum to one when `norm_topk_prob`, then
//!    scale by `routed_scaling_factor`.
//! 5. Combine the selected experts' SwiGLU outputs by those weights, and add the
//!    shared-expert branch when the family has one.
//!
//! # Masked-dense dispatch
//!
//! Step 4 yields a dense `[N, E]` combine matrix that is zero for unselected
//! experts, and step 5 computes EVERY expert (batched over the expert axis of the
//! mlx-lm stacked `switch_mlp` weights) and weights each by its combine entry.
//! This is numerically identical to gathering only the `top_k` selected experts
//! (`0 * y == 0` and `x + 0 == x` exactly in IEEE-754), so the primitive is
//! token-exact. The router itself lives in `moe_routing.rs`.
//!
//! # Packed selected-expert dispatch (issue #3585)
//!
//! An MLX affine-quantized expert bank can stay packed on device instead
//! ([`ExpertProj::Packed`], gated by `Config::packed_expert_bank`). The packed
//! dispatch (`moe_packed.rs`) dequantizes in the graph and, on the decode graphs,
//! gathers and computes only the `top_k` selected experts. The f32 bank keeps
//! the masked-dense dispatch here, byte-for-byte unchanged.

use super::builder::{Builder, Val};
use super::config::{Config, ExpertAct, MoeConfig};
use super::model::Consts;
use super::moe_packed::{self, PackedProj};
use super::moe_routing;

/// Which expert dispatch a graph uses for a packed bank (issue #3585). Chosen by
/// graph kind, never by row count, so the single-sequence and ragged decode
/// graphs sum the selected experts in the same order and stay reference-exact
/// with each other. The f32 bank ignores it (always masked-dense).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MoeDispatch {
    /// Decode graphs (single-token, ragged, uniform batched): gather and compute
    /// only the selected experts.
    Decode,
    /// Prefill graphs: masked-dense over expert chunks, each dequantized in turn.
    /// `chunk` fixes the experts per chunk; `None` takes the
    /// `MLXCEL_XLA_MOE_PREFILL_CHUNK` override or the transient budget.
    Prefill { chunk: Option<usize> },
}

/// One routed-bank or shared-expert projection operand.
pub(crate) enum ExpertProj {
    /// The f32 weight the loader dequantized or widened: `[E, out, in]` for a
    /// routed bank, `[out, in]` for a shared-expert projection.
    Dense(Val),
    /// The MLX affine-quantized weight kept packed (issue #3585).
    Packed(PackedProj),
}

impl ExpertProj {
    /// The f32 operand of a [`ExpertProj::Dense`] projection.
    pub(crate) fn dense(&self) -> &Val {
        match self {
            Self::Dense(w) => w,
            Self::Packed(_) => unreachable!("the masked-dense dispatch takes an f32 expert bank"),
        }
    }

    /// The `[out, in]` f32 weight of a shared-expert projection: the arg itself,
    /// or its in-graph dequant when packed. Emits no op for the f32 arg.
    pub(crate) fn weight(&self, b: &mut Builder) -> Val {
        match self {
            Self::Dense(w) => w.clone(),
            Self::Packed(p) => p.dequant_matrix(b),
        }
    }
}

/// One MoE layer's shared-expert weight handles (Qwen2-MoE / DeepSeek), taken in
/// `emitter/model.rs` (which owns the arg schema) and consumed here.
pub(crate) struct MoeSharedW {
    /// Shared-expert gate projection `[Is, H]`.
    pub gate: Option<ExpertProj>,
    /// Shared-expert up projection `[Is, H]`.
    pub up: ExpertProj,
    /// Shared-expert down projection `[H, Is]`.
    pub down: ExpertProj,
    /// The sigmoid gate weight `[1, H]` (Qwen2-MoE `shared_expert_gate`); `None`
    /// for an ungated shared expert (DeepSeek).
    pub expert_gate: Option<Val>,
}

/// One MoE layer's routed + shared weight handles. The routed projections are the
/// mlx-lm stacked `switch_mlp` tensors (one `[E, out, in]` per projection), so the
/// whole expert bank is a single arg per projection and the compute is batched
/// over the leading expert axis.
pub(crate) struct MoeLayerW {
    /// Router (gate) projection `[E, H]`.
    pub router: Val,
    /// Selection-only score correction `[E]` for biased sigmoid routing.
    pub correction_bias: Option<Val>,
    /// Stacked expert gate projection `[E, I, H]`.
    pub w_gate: Option<ExpertProj>,
    /// Stacked expert up projection `[E, I, H]`.
    pub w_up: ExpertProj,
    /// Stacked expert down projection `[E, H, I]`.
    pub w_down: ExpertProj,
    /// The shared-expert branch, when the family has one.
    pub shared: Option<MoeSharedW>,
}

/// SiLU(x) = x * sigmoid(x), elementwise over any-shape `x` (sigmoid via
/// `1 / (1 + e^-x)`), the SwiGLU activation the experts use.
pub(crate) fn silu(b: &mut Builder, k: &Consts, x: &Val) -> Val {
    let one_b = b.broadcast(&k.one, &[], x.ty.shape.clone());
    let neg = b.negate(x);
    let ex = b.exponential(&neg);
    let denom = b.add(&one_b, &ex);
    let sig = b.divide(&one_b, &denom);
    b.multiply(x, &sig)
}

/// sigmoid(x) = 1 / (1 + e^-x), elementwise, for the Qwen2-MoE shared-expert gate.
pub(crate) fn sigmoid(b: &mut Builder, k: &Consts, x: &Val) -> Val {
    let one_b = b.broadcast(&k.one, &[], x.ty.shape.clone());
    let neg = b.negate(x);
    let ex = b.exponential(&neg);
    let denom = b.add(&one_b, &ex);
    b.divide(&one_b, &denom)
}

/// The routed experts' masked-dense combine: compute every expert's SwiGLU over
/// the shared normed hidden `hn` (batched over the expert axis of the stacked
/// weights), then combine by the `[N, E]` top-k weights, giving `[N, H]`.
#[allow(clippy::too_many_arguments)]
fn routed_experts(
    b: &mut Builder,
    moe: &MoeConfig,
    mw: &MoeLayerW,
    k: &Consts,
    hn: &Val,
    combine: &Val,
    n: usize,
    h: usize,
) -> Val {
    let e = moe.n_experts;
    let i = moe.intermediate;
    // broadcast hn[N,H] to [E,N,H] so every expert sees the same tokens.
    let hn_e = b.broadcast(hn, &[1, 2], vec![e, n, h]); // [E, N, H]
    let act = match moe.expert_act {
        ExpertAct::SwiGlu => {
            let gate = b.dot_general(
                &hn_e,
                mw.w_gate
                    .as_ref()
                    .expect("SwiGLU experts require the gate projection")
                    .dense(),
                &[0],
                &[0],
                &[2],
                &[2],
                vec![e, n, i],
            );
            let up = b.dot_general(
                &hn_e,
                mw.w_up.dense(),
                &[0],
                &[0],
                &[2],
                &[2],
                vec![e, n, i],
            );
            let act = silu(b, k, &gate);
            b.multiply(&act, &up)
        }
        ExpertAct::Relu2 => {
            let up = b.dot_general(
                &hn_e,
                mw.w_up.dense(),
                &[0],
                &[0],
                &[2],
                &[2],
                vec![e, n, i],
            );
            let zeros = b.broadcast(&k.zero, &[], vec![e, n, i]);
            let relu = b.maximum(&up, &zeros);
            b.multiply(&relu, &relu)
        }
    };
    // down: [E,N,H] = sum_i act[e,n,i] * w_down[e,h,i]  (batch e, contract i)
    let down = b.dot_general(
        &act,
        mw.w_down.dense(),
        &[0],
        &[0],
        &[2],
        &[2],
        vec![e, n, h],
    );
    // combine: out[N,H] = sum_e combine[n,e] * down[e,n,h]  (batch n, contract e)
    b.dot_general(combine, &down, &[0], &[1], &[1], &[0], vec![n, h])
}

/// The shared-expert branch output `[N, H]` (a SwiGLU of `shared.intermediate`),
/// gated by `sigmoid(hn @ Wg^T)` when the family gates it (Qwen2-MoE).
fn shared_expert(
    b: &mut Builder,
    moe: &MoeConfig,
    k: &Consts,
    sh: &MoeSharedW,
    hn: &Val,
    n: usize,
    h: usize,
) -> Val {
    let act = match moe.expert_act {
        ExpertAct::SwiGlu => {
            let wg = sh
                .gate
                .as_ref()
                .expect("SwiGLU shared experts require the gate projection")
                .weight(b);
            let sg = b.linear_seq(hn, &wg);
            let wu = sh.up.weight(b);
            let su = b.linear_seq(hn, &wu); // [N, Is]
            let act = silu(b, k, &sg);
            b.multiply(&act, &su)
        }
        ExpertAct::Relu2 => {
            let wu = sh.up.weight(b);
            let su = b.linear_seq(hn, &wu); // [N, Is]
            let zeros = b.broadcast(&k.zero, &[], su.ty.shape.clone());
            let relu = b.maximum(&su, &zeros);
            b.multiply(&relu, &relu)
        }
    };
    let wd = sh.down.weight(b);
    let down = b.linear_seq(&act, &wd); // [N, H]
    match &sh.expert_gate {
        Some(wg) => {
            let g = b.linear_seq(hn, wg); // [N, 1]
            let g = b.reshape(&g, vec![n]); // [N]
            let gs = sigmoid(b, k, &g); // [N]
            let gsb = b.broadcast(&gs, &[0], vec![n, h]); // [N, H]
            b.multiply(&down, &gsb)
        }
        None => down,
    }
}

/// The MoE block output `[N, H]` over the ALREADY-normed hidden `hn`: router
/// softmax + top-k combine of the routed experts, plus the shared-expert branch.
/// No pre-norm and no residual (the decoder layer owns those), matching an HF MoE
/// block's forward, so it is the unit the standalone execution probe compares.
/// `dispatch` selects the packed bank's expert dispatch for this graph kind; the
/// f32 bank always takes the masked-dense dispatch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_block(
    b: &mut Builder,
    c: &Config,
    moe: &MoeConfig,
    mw: &MoeLayerW,
    k: &Consts,
    hn: &Val,
    n: usize,
    dispatch: MoeDispatch,
) -> Val {
    let h = c.hidden;
    // Demote the hidden for every contraction once, here, so each dot (router,
    // routed experts, shared expert, shared-expert gate) and each broadcast of
    // it into the expert batch reads the same narrow value (issue #4189: a
    // per-dot convert after the single-token `[1, H]` reshape and the expert
    // broadcast fails IREE legalization). Every use of `hn` below is a dot
    // operand or a broadcast feeding one, so no f32 copy is needed. No-op under
    // `Precision::F32`, so the f32 graphs are byte-unchanged; router numerics
    // are unchanged too, since `dot_general` already demoted its inputs.
    let hn = &b.dot_operand(hn);
    let logits = b.linear_seq(hn, &mw.router); // [N, E]
    let route = moe_routing::route(b, moe, mw, k, &logits, n);
    let routed = if matches!(mw.w_up, ExpertProj::Packed(_)) {
        moe_packed::routed_experts(b, moe, mw, k, hn, &route, n, h, dispatch)
    } else {
        let combine = moe_routing::combine_matrix(b, k, &route, n, moe.n_experts);
        routed_experts(b, moe, mw, k, hn, &combine, n, h) // [N, H]
    };
    match &mw.shared {
        Some(sh) => {
            let s = shared_expert(b, moe, k, sh, hn, n, h);
            b.add(&routed, &s)
        }
        None => routed,
    }
}
