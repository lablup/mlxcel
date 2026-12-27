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
//! An MLX affine or block-float expert bank can stay packed on device instead
//! ([`StoredWeight::Packed`], gated by `Config::packed_expert_bank`). The packed
//! dispatch (`moe_packed.rs`) dequantizes in the graph and, on the decode graphs,
//! gathers and computes only the `top_k` selected experts. The f32 bank keeps
//! the masked-dense dispatch here, byte-for-byte unchanged.

use super::builder::{Builder, Val};
use super::config::{Config, ExpertAct, MoeConfig};
use super::model::{Consts, gelu_tanh, last_axis_rms_norm};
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

/// A weight operand in the form the loader left it: a routed-bank or
/// shared-expert projection, or the per-layer token embedding table.
pub(crate) enum StoredWeight {
    /// The f32 weight the loader dequantized or widened: `[E, out, in]` for a
    /// routed bank, `[out, in]` for a plain matrix.
    Dense(Val),
    /// The MLX affine or block-float weight kept packed (issues #3585, #4249).
    Packed(PackedProj),
}

impl StoredWeight {
    /// The f32 operand of a [`StoredWeight::Dense`] projection.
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

    /// The rows `idx` (`[M, 1]` i32) of a plain matrix as f32. Only the
    /// gathered rows of a packed matrix are dequantized (issue #4250).
    pub(crate) fn gather_rows(&self, b: &mut Builder, idx: &Val) -> Val {
        match self {
            Self::Dense(table) => b.gather(table, idx),
            Self::Packed(table) => table.gather_matrix_rows(b, idx),
        }
    }
}

/// One MoE layer's shared-expert weight handles (Qwen2-MoE / DeepSeek), taken in
/// `emitter/model.rs` (which owns the arg schema) and consumed here.
pub(crate) struct MoeSharedW {
    /// Shared-expert gate projection `[Is, H]`.
    pub gate: Option<StoredWeight>,
    /// Shared-expert up projection `[Is, H]`.
    pub up: StoredWeight,
    /// Shared-expert down projection `[H, Is]`.
    pub down: StoredWeight,
    /// The sigmoid gate weight `[1, H]` (Qwen2-MoE `shared_expert_gate`); `None`
    /// for an ungated shared expert (DeepSeek).
    pub expert_gate: Option<Val>,
}

/// One MoE layer's router and routed-expert biases (gpt-oss, issue #4198;
/// [`MoeConfig::expert_bias`]). Always f32 args, also beside a packed bank.
pub(crate) struct MoeBiasW {
    /// Router logit bias `[E]`.
    pub router: Val,
    /// Stacked expert gate bias `[E, I]`; `None` for an ungated activation.
    pub gate: Option<Val>,
    /// Stacked expert up bias `[E, I]`.
    pub up: Val,
    /// Stacked expert down bias `[E, H]`.
    pub down: Val,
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
    pub w_gate: Option<StoredWeight>,
    /// Stacked expert up projection `[E, I, H]`.
    pub w_up: StoredWeight,
    /// Stacked expert down projection `[E, H, I]`.
    pub w_down: StoredWeight,
    /// The shared-expert branch, when the family has one.
    pub shared: Option<MoeSharedW>,
    /// The router and expert biases, when the family has them.
    pub bias: Option<MoeBiasW>,
    /// The router's `[H]` input scale ([`MoeScoring::TopKSoftmax`]
    /// `scaled_input`, Gemma 4): the router projects
    /// `rms_norm(x) * scale * H^-0.5` of its input.
    ///
    /// [`MoeScoring::TopKSoftmax`]: super::config::MoeScoring::TopKSoftmax
    pub router_scale: Option<Val>,
    /// The router's `[E]` per-expert weight scale
    /// ([`MoeScoring::TopKSoftmax`] `per_expert_scale`, Gemma 4).
    ///
    /// [`MoeScoring::TopKSoftmax`]: super::config::MoeScoring::TopKSoftmax
    pub per_expert_scale: Option<Val>,
    /// A parallel dense block's raw norm weights (`[H]` each,
    /// [`MoeConfig::parallel_dense`], Gemma 4): the dense MLP's output norm,
    /// then the experts' input and output norms. The decoder layer applies
    /// them around this block.
    pub parallel_norms: Option<[Val; 3]>,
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

/// The experts' activation over their gate / up projection outputs (any
/// shape, elementwise): SwiGLU `silu(gate) * up`, Nemotron-H's `relu(up)^2`,
/// gpt-oss's clamped SwiGLU ([`ExpertAct::ClampedSwiGlu`]), or Gemma 4's
/// GeGLU `gelu_tanh(gate) * up` ([`ExpertAct::GeGlu`]). The one
/// activation every dispatch (masked-dense, packed decode and packed prefill)
/// and the shared expert emit.
pub(crate) fn expert_activation(
    b: &mut Builder,
    act: ExpertAct,
    k: &Consts,
    gate: Option<Val>,
    up: Val,
) -> Val {
    match act {
        ExpertAct::SwiGlu => {
            let gate = gate.expect("SwiGLU experts require the gate projection");
            let act = silu(b, k, &gate);
            b.multiply(&act, &up)
        }
        ExpertAct::Relu2 => {
            let zeros = b.broadcast(&k.zero, &[], up.ty.shape.clone());
            let relu = b.maximum(&up, &zeros);
            b.multiply(&relu, &relu)
        }
        ExpertAct::ClampedSwiGlu { limit, alpha } => {
            let gate = gate.expect("clamped SwiGLU experts require the gate projection");
            clamped_swiglu(b, k, &gate, &up, limit, alpha)
        }
        ExpertAct::GeGlu => {
            let gate = gate.expect("GeGLU experts require the gate projection");
            // The dense Gemma GeGLU MLP's activation (`mlp_geglu`).
            let act = gelu_tanh(b, &gate);
            b.multiply(&act, &up)
        }
    }
}

/// gpt-oss's clamped SwiGLU (issue #4198), in the reference operation order
/// (`mlxcel_model_spec::gpt_oss::clamped_swiglu`): `g = min(gate, limit)`,
/// `u = clamp(up, -limit, limit)`, then `(g * sigmoid(alpha * g)) * (u + 1)`.
pub(crate) fn clamped_swiglu(
    b: &mut Builder,
    k: &Consts,
    gate: &Val,
    up: &Val,
    limit: f32,
    alpha: f32,
) -> Val {
    let shape = gate.ty.shape.clone();
    let hi = b.const_f32(limit);
    let lo = b.const_f32(-limit);
    let alpha = b.const_f32(alpha);
    let hi_b = b.broadcast(&hi, &[], shape.clone());
    let lo_b = b.broadcast(&lo, &[], shape.clone());
    let alpha_b = b.broadcast(&alpha, &[], shape.clone());
    let one_b = b.broadcast(&k.one, &[], shape);
    let g = b.minimum(gate, &hi_b);
    let u = b.maximum(up, &lo_b);
    let u = b.minimum(&u, &hi_b);
    let scaled = b.multiply(&alpha_b, &g);
    let sig = sigmoid(b, k, &scaled);
    let glu = b.multiply(&g, &sig);
    let u1 = b.add(&u, &one_b);
    b.multiply(&glu, &u1)
}

/// Add a stacked per-expert bias (`[E, W]`, or `[C, W]` for a chunk) to a
/// projection output whose expert and width axes are `dims` (issue #4198).
/// No op without a bias.
pub(crate) fn add_bank_bias(b: &mut Builder, x: Val, bias: Option<&Val>, dims: &[usize]) -> Val {
    match bias {
        Some(bias) => {
            let bb = b.broadcast(bias, dims, x.ty.shape.clone());
            b.add(&x, &bb)
        }
        None => x,
    }
}

/// The routed experts' masked-dense combine: compute every expert's SwiGLU over
/// the shared normed hidden `hn` (batched over the expert axis of the stacked
/// weights), then combine by the `[N, E]` top-k weights, giving `[N, H]`.
/// With `input_scale` (`[N, E]`, Llama 4) each expert's input row is scaled
/// by its weight first, and `combine` is the 0/1 selection matrix.
#[allow(clippy::too_many_arguments)]
fn routed_experts(
    b: &mut Builder,
    moe: &MoeConfig,
    mw: &MoeLayerW,
    k: &Consts,
    hn: &Val,
    combine: &Val,
    input_scale: Option<&Val>,
    n: usize,
    h: usize,
) -> Val {
    let e = moe.n_experts;
    let i = moe.intermediate;
    // broadcast hn[N,H] to [E,N,H] so every expert sees the same tokens.
    let hn_e = b.broadcast(hn, &[1, 2], vec![e, n, h]); // [E, N, H]
    // Llama 4 (issue #4201): the routing weights scale each expert's input;
    // the caller then combines the outputs with the 0/1 selection matrix.
    let hn_e = match input_scale {
        Some(scale) => {
            let scale = b.transpose(scale, &[1, 0]); // [E, N]
            let scale = b.dot_operand(&scale);
            let scale = b.broadcast(&scale, &[0, 1], vec![e, n, h]);
            b.multiply(&hn_e, &scale)
        }
        None => hn_e,
    };
    let bias = mw.bias.as_ref();
    // [E,N,H] x [E,I,H] (batch e, contract h) -> [E,N,I], plus the expert bias.
    let gate = mw.w_gate.as_ref().map(|w| {
        let g = b.dot_general(&hn_e, w.dense(), &[0], &[0], &[2], &[2], vec![e, n, i]);
        add_bank_bias(b, g, bias.and_then(|x| x.gate.as_ref()), &[0, 2])
    });
    let up = b.dot_general(
        &hn_e,
        mw.w_up.dense(),
        &[0],
        &[0],
        &[2],
        &[2],
        vec![e, n, i],
    );
    let up = add_bank_bias(b, up, bias.map(|x| &x.up), &[0, 2]);
    let act = expert_activation(b, moe.expert_act, k, gate, up);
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
    let down = add_bank_bias(b, down, bias.map(|x| &x.down), &[0, 2]);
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
    let gate = sh.gate.as_ref().map(|g| {
        let wg = g.weight(b);
        b.linear_seq(hn, &wg)
    });
    let wu = sh.up.weight(b);
    let su = b.linear_seq(hn, &wu); // [N, Is]
    let act = expert_activation(b, moe.expert_act, k, gate, su);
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

/// The router's input from its own `[N, H]` input `x`: Gemma 4's
/// `rms_norm(x) * scale * H^-0.5` (a weightless RMS norm over the hidden axis,
/// then the learned `[H]` scale folded with `H^-0.5`, as MLX folds them into
/// one `fast_rms_norm` weight) when the layer has a router scale, else `x`.
fn router_input(b: &mut Builder, c: &Config, mw: &MoeLayerW, k: &Consts, x: &Val) -> Val {
    match &mw.router_scale {
        Some(scale) => {
            let root = b.const_f32((c.hidden as f32).powf(-0.5));
            let root = b.broadcast(&root, &[], vec![c.hidden]);
            let w = b.multiply(scale, &root);
            last_axis_rms_norm(b, x, &w, k, false)
        }
        None => x.clone(),
    }
}

/// The MoE block output `[N, H]` over the ALREADY-normed hidden `hn`: router
/// softmax + top-k combine of the routed experts, plus the shared-expert branch.
/// No pre-norm and no residual (the decoder layer owns those), matching an HF MoE
/// block's forward, so it is the unit the standalone execution probe compares.
/// `dispatch` selects the packed bank's expert dispatch for this graph kind; the
/// f32 bank always takes the masked-dense dispatch.
///
/// `router_in` is the router's `[N, H]` input when it differs from the
/// experts' (Gemma 4 routes on the raw residual, issue #4233); `None` routes
/// on `hn`, which every other family does, with the graph unchanged.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_block(
    b: &mut Builder,
    c: &Config,
    moe: &MoeConfig,
    mw: &MoeLayerW,
    k: &Consts,
    hn: &Val,
    router_in: Option<&Val>,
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
    let hn_f32 = hn;
    let hn = &b.dot_operand(hn);
    let logits = if router_in.is_none() && mw.router_scale.is_none() {
        b.linear_seq(hn, &mw.router) // [N, E]
    } else {
        let x = router_input(b, c, mw, k, router_in.unwrap_or(hn_f32));
        let x = b.dot_operand(&x);
        b.linear_seq(&x, &mw.router)
    };
    let logits = match &mw.bias {
        Some(bias) => {
            let rb = b.broadcast(&bias.router, &[1], vec![n, moe.n_experts]);
            b.add(&logits, &rb)
        }
        None => logits,
    };
    let route = moe_routing::route(b, moe, mw, k, &logits, n);
    let routed = if matches!(mw.w_up, StoredWeight::Packed(_)) {
        moe_packed::routed_experts(b, moe, mw, k, hn, &route, n, h, dispatch)
    } else if moe.scoring.scales_input() {
        // The `[N, E]` weights scale each expert's input; the outputs are
        // summed over the selected experts.
        let scale = moe_routing::combine_matrix(b, k, &route, n, moe.n_experts);
        let select = moe_routing::selection_matrix(b, k, &route, n, moe.n_experts);
        routed_experts(b, moe, mw, k, hn, &select, Some(&scale), n, h)
    } else {
        let combine = moe_routing::combine_matrix(b, k, &route, n, moe.n_experts);
        routed_experts(b, moe, mw, k, hn, &combine, None, n, h) // [N, H]
    };
    match &mw.shared {
        Some(sh) => {
            let s = shared_expert(b, moe, k, sh, hn, n, h);
            b.add(&routed, &s)
        }
        None => routed,
    }
}
