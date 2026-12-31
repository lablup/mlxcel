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

//! MoE router math (issues #500 / #3345), split out of `moe.rs` for issue #3585.
//!
//! Each router reduces the `[N, E]` logits to a [`Route`]: the per-pick expert
//! index, one-hot mask, and combine weight, in pick order. The masked-dense
//! expert dispatch turns a route into the dense `[N, E]` combine matrix
//! ([`combine_matrix`]); the packed selected-expert dispatch (`moe_packed.rs`)
//! gathers the picked experts by index instead. Splitting the route from the
//! combine matrix emits exactly the ops the fused functions did, in the same
//! order, so the committed MoE goldens are unchanged.

use super::builder::{Builder, Val};
use super::config::{MoeConfig, MoeScoring};
use super::model::{Consts, attn_softmax};
use super::moe::{MoeLayerW, sigmoid};

/// One router's top-k selection, in pick order.
pub(crate) struct Route {
    /// Per pick, the selected expert index per row, `[N]` i32.
    pub idx: Vec<Val>,
    /// Per pick, the `[N, E]` one-hot selection mask.
    pub onehots: Vec<Val>,
    /// Per pick, the (renormalized, scaled) combine weight per row, `[N]`.
    pub weights: Vec<Val>,
    /// The softmax router's `[N, E]` zeros, built before the picks; the sigmoid
    /// router builds its zeros with the combine matrix instead.
    pub zeros: Option<Val>,
}

/// The softmax router's top-k [`Route`]: for each pick, the selected expert and
/// its (renormalized, scaled) routing probability. See the `moe.rs` module docs
/// for the routing steps.
fn softmax_route(b: &mut Builder, moe: &MoeConfig, k: &Consts, logits: &Val, n: usize) -> Route {
    let probs = attn_softmax(b, k, logits, 1); // [N, E], softmax over all experts
    route_probabilities(b, moe, k, probs, n)
}

/// Pick from post-softmax scores, preserving their order and combine weights.
fn route_probabilities(
    b: &mut Builder,
    moe: &MoeConfig,
    k: &Consts,
    probs: Val,
    n: usize,
) -> Route {
    let e = moe.n_experts;

    // entry[n,e] = e, for the one-hot compare against the argmax index each pick.
    let iota_e = router_indices(b, k, e); // [E] i32
    let iota_ne = b.broadcast(&iota_e, &[1], vec![n, e]); // [N, E]
    let zeros = b.broadcast(&k.zero, &[], vec![n, e]);
    let neg_inf = b.broadcast(&k.neg_inf, &[], vec![n, e]);

    // iterative top-k: each pick is the per-row argmax of the remaining pool; mask
    // it to -inf so the next argmax skips it (torch.topk lower-index tie-break).
    let mut pool = probs;
    let mut onehots: Vec<Val> = Vec::with_capacity(moe.top_k);
    let mut picks: Vec<Val> = Vec::with_capacity(moe.top_k);
    let mut vals: Vec<Val> = Vec::with_capacity(moe.top_k);
    for _ in 0..moe.top_k {
        let idx = if k.router_indices.is_some() {
            // The tuple reduction would reintroduce an iota operand on Metal.
            routing_argmax_batched(b, k, &pool, n, e)
        } else {
            b.argmax_batched(&pool)
        };
        let idx_ne = b.broadcast(&idx, &[0], vec![n, e]); // [N, E]
        let oneh = b.compare("EQ", &iota_ne, &idx_ne, "SIGNED"); // [N, E] i1
        let picked = b.select(&oneh, &pool, &zeros); // [N, E] = pool at the pick, else 0
        let val = b.reduce_add(&picked, 1, &k.zero); // [N], the picked prob per row
        pool = b.select(&oneh, &neg_inf, &pool); // remove the pick from the pool
        onehots.push(oneh);
        picks.push(idx);
        vals.push(val);
    }

    // renormalize the selected probs to sum to one (norm_topk_prob).
    let weights: Vec<Val> = if moe.norm_topk_prob {
        let mut denom = vals[0].clone();
        for v in &vals[1..] {
            denom = b.add(&denom, v); // [N]
        }
        vals.iter().map(|v| b.divide(v, &denom)).collect()
    } else {
        vals.clone()
    };
    // optional routed scaling (1.0 for Mixtral / Qwen2-MoE, so usually no op).
    let weights: Vec<Val> = if moe.routed_scaling_factor != 1.0 {
        let s = b.const_f32(moe.routed_scaling_factor as f32);
        weights
            .iter()
            .map(|w| {
                let sb = b.broadcast(&s, &[], vec![n]);
                b.multiply(w, &sb)
            })
            .collect()
    } else {
        weights
    };
    Route {
        idx: picks,
        onehots,
        weights,
        zeros: Some(zeros),
    }
}

/// Scatter a route's per-pick weights into the dense `[N, E]` combine matrix that
/// drives the masked-dense expert combine: the routing weight of each selected
/// expert, 0 for unselected experts. Built with selects and adds only (no
/// scatter op), exactly as the fused softmax / sigmoid combines emitted it.
pub(crate) fn combine_matrix(
    b: &mut Builder,
    k: &Consts,
    route: &Route,
    n: usize,
    e: usize,
) -> Val {
    let (mut combine, zeros) = match &route.zeros {
        Some(zeros) => (b.broadcast(&k.zero, &[], vec![n, e]), zeros.clone()),
        None => {
            let zeros = b.broadcast(&k.zero, &[], vec![n, e]);
            (zeros.clone(), zeros)
        }
    };
    for (oneh, w) in route.onehots.iter().zip(route.weights.iter()) {
        let wb = b.broadcast(w, &[0], vec![n, e]); // [N] -> [N, E]
        let term = b.select(oneh, &wb, &zeros);
        combine = b.add(&combine, &term);
    }
    combine
}

/// The layer's router [`Route`] over `logits` (`[N, E]`): the softmax router
/// (Mixtral / Qwen2-MoE / Jamba), ERNIE-4.5's corrected softmax router, the
/// grouped sigmoid router (Nemotron-H / GLM-4.5 / dots.llm1), or Gemma 4's
/// top-k-then-softmax router.
pub(crate) fn route(
    b: &mut Builder,
    moe: &MoeConfig,
    mw: &MoeLayerW,
    k: &Consts,
    logits: &Val,
    n: usize,
) -> Route {
    match moe.scoring {
        MoeScoring::Softmax => softmax_route(b, moe, k, logits, n),
        MoeScoring::SoftmaxCorrected => corrected_softmax_route(b, moe, mw, k, logits, n),
        MoeScoring::Sigmoid { .. } => sigmoid_route(b, moe, mw, k, logits, n),
        MoeScoring::SigmoidInputScaled => input_scaled_route(b, moe, k, logits, n),
        MoeScoring::TopKSoftmax { .. } => topk_softmax_route(b, moe, mw, k, logits, n),
    }
}

/// Llama 4's router (issue #4201): the top-k experts by raw logit, each
/// weighted by the sigmoid of its logit. The selection reads the logits, not
/// the sigmoid scores, since the sigmoid saturates in f32 and would turn
/// distinct logits into ties. The weights scale the experts' input
/// ([`MoeScoring::scales_input`]); the dispatches apply them there.
fn input_scaled_route(
    b: &mut Builder,
    moe: &MoeConfig,
    k: &Consts,
    logits: &Val,
    n: usize,
) -> Route {
    let e = moe.n_experts;
    let (onehots, picks) = topk_onehots(b, k, logits, n, e, moe.top_k);
    let weights = selected_values(b, k, logits, &onehots, n, e)
        .iter()
        .map(|logit| sigmoid(b, k, logit))
        .collect();
    Route {
        idx: picks,
        onehots,
        weights,
        zeros: None,
    }
}

/// The `[N, E]` selection matrix of a route: 1 for each selected expert, 0
/// elsewhere. The input-scaled router combines its experts' outputs with it,
/// since its weights already scaled their inputs.
pub(crate) fn selection_matrix(
    b: &mut Builder,
    k: &Consts,
    route: &Route,
    n: usize,
    e: usize,
) -> Val {
    let zeros = b.broadcast(&k.zero, &[], vec![n, e]);
    let ones = b.broadcast(&k.one, &[], vec![n, e]);
    let mut out = zeros.clone();
    for oneh in &route.onehots {
        let term = b.select(oneh, &ones, &zeros);
        out = b.add(&out, &term);
    }
    out
}

/// IREE 3.14 can fuse an iota into a Metal reduction and try to allocate
/// `index` workgroup storage, which SPIR-V rejects (#4475). Read a constant
/// i32 vector instead. Grouped routers also select within each smaller group.
fn router_indices(b: &mut Builder, k: &Consts, e: usize) -> Val {
    match &k.router_indices {
        Some(indices) if indices.ty.shape[0] == e => indices.clone(),
        Some(indices) if e >= 64 => b.slice(indices, &[(0, e)]),
        _ => b.iota(e),
    }
}

/// Row-wise routing argmax over `[N, E]` using only single-result reductions.
///
/// The pinned IREE compiler cannot bufferize the tuple-reduction argmax when
/// aggressive fusion pulls the grouped sigmoid router into one CUDA dispatch.
/// Routing scores are therefore reduced separately: NaNs select the first NaN,
/// otherwise the row maximum selects its first occurrence. This is identical to
/// [`Builder::argmax_batched`], including its NaN precedence and lower-index tie
/// break, without changing the shared sampling argmax or legacy softmax routing.
///
/// The first index is found as the maximum of the reversed rank `E - i` (in
/// `1..=E`, 0 for "no candidate") rather than the minimum of `i` against an
/// `i32::MAX` sentinel. On CUDA the pinned compiler's warp reduction pads a
/// signed i32 `minimum` / `maximum` with the unsigned identity (`-1` / `0`) once
/// the row reaches 32 lanes, so a signed `minimum` returns `-1` for any router
/// with 32 or more experts (Nemotron-3-Nano has 128). A non-negative `maximum`
/// with init 0 is exact under either identity (issue #3585).
fn routing_argmax_batched(b: &mut Builder, k: &Consts, scores: &Val, n: usize, e: usize) -> Val {
    let iota_e = router_indices(b, k, e);
    let iota_ne = b.broadcast(&iota_e, &[1], vec![n, e]);
    let width = b.const_i32(i32::try_from(e).expect("expert count fits i32"));
    let width_ne = b.broadcast(&width, &[], vec![n, e]);
    let width_n = b.broadcast(&width, &[], vec![n]);
    let rank = b.subtract(&width_ne, &iota_ne);
    let none = b.const_i32(0);
    let none_ne = b.broadcast(&none, &[], vec![n, e]);
    let none_n = b.broadcast(&none, &[], vec![n]);

    let is_nan = b.compare("NE", scores, scores, "FLOAT");
    let nan_candidates = b.select(&is_nan, &rank, &none_ne);
    let first_nan = b.reduce_max(&nan_candidates, 1, &none);
    let has_nan = b.compare("GT", &first_nan, &none_n, "SIGNED");

    let neg_inf = b.broadcast(&k.neg_inf, &[], vec![n, e]);
    let finite_scores = b.select(&is_nan, &neg_inf, scores);
    let maximum = b.reduce_max(&finite_scores, 1, &k.neg_inf);
    let maximum = b.broadcast(&maximum, &[0], vec![n, e]);
    let is_max = b.compare("EQ", &finite_scores, &maximum, "FLOAT");
    let max_candidates = b.select(&is_max, &rank, &none_ne);
    let first_max = b.reduce_max(&max_candidates, 1, &none);
    let best = b.select(&has_nan, &first_nan, &first_max);
    b.subtract(&width_n, &best)
}

/// Select `count` distinct row-wise maxima from `[N, E]`, returning one `[N, E]`
/// one-hot and one `[N]` i32 index per pick. [`routing_argmax_batched`] resolves
/// exact ties to the lower index, matching MLX's stable expert and group ordering.
fn topk_onehots(
    b: &mut Builder,
    k: &Consts,
    selection: &Val,
    n: usize,
    e: usize,
    count: usize,
) -> (Vec<Val>, Vec<Val>) {
    let iota_e = router_indices(b, k, e);
    let iota_ne = b.broadcast(&iota_e, &[1], vec![n, e]);
    let neg_inf = b.broadcast(&k.neg_inf, &[], vec![n, e]);
    let mut pool = selection.clone();
    let mut onehots = Vec::with_capacity(count);
    let mut picks = Vec::with_capacity(count);
    for _ in 0..count {
        let idx = routing_argmax_batched(b, k, &pool, n, e);
        let idx_ne = b.broadcast(&idx, &[0], vec![n, e]);
        let oneh = b.compare("EQ", &iota_ne, &idx_ne, "SIGNED");
        pool = b.select(&oneh, &neg_inf, &pool);
        onehots.push(oneh);
        picks.push(idx);
    }
    (onehots, picks)
}

/// Gather one value per row from `scores` for each one-hot selection mask.
fn selected_values(
    b: &mut Builder,
    k: &Consts,
    scores: &Val,
    onehots: &[Val],
    n: usize,
    e: usize,
) -> Vec<Val> {
    let zeros = b.broadcast(&k.zero, &[], vec![n, e]);
    onehots
        .iter()
        .map(|oneh| {
            let picked = b.select(oneh, scores, &zeros);
            b.reduce_add(&picked, 1, &k.zero)
        })
        .collect()
}

/// Keep only experts in the `topk_group` groups. Each contiguous expert group is
/// scored by the sum of its top two corrected scores, exactly as Nemotron-H.
fn grouped_selection(
    b: &mut Builder,
    k: &Consts,
    corrected: &Val,
    n: usize,
    e: usize,
    n_group: usize,
    topk_group: usize,
) -> Val {
    if topk_group == n_group {
        return corrected.clone();
    }
    let per_group = e / n_group;
    let mut group_scores: Option<Val> = None;
    for group in 0..n_group {
        let start = group * per_group;
        let scores = b.slice(corrected, &[(0, n), (start, start + per_group)]);
        let (picks, _) = topk_onehots(b, k, &scores, n, per_group, 2);
        let vals = selected_values(b, k, &scores, &picks, n, per_group);
        let sum = b.add(&vals[0], &vals[1]);
        let sum = b.reshape(&sum, vec![n, 1]);
        group_scores = Some(match group_scores {
            Some(ref accumulated) => b.concatenate(accumulated, &sum, 1),
            None => sum,
        });
    }
    let group_scores = group_scores.expect("n_group is validated as positive");
    let (chosen_groups, _) = topk_onehots(b, k, &group_scores, n, n_group, topk_group);
    let neg_inf = b.broadcast(&k.neg_inf, &[], vec![n, e]);
    let mut masked = neg_inf;
    for chosen in chosen_groups {
        let mut expert_mask: Option<Val> = None;
        for group in 0..n_group {
            let selected = b.slice(&chosen, &[(0, n), (group, group + 1)]);
            let selected = b.reshape(&selected, vec![n]);
            let selected = b.broadcast(&selected, &[0], vec![n, per_group]);
            expert_mask = Some(match expert_mask {
                Some(ref accumulated) => b.concatenate(accumulated, &selected, 1),
                None => selected,
            });
        }
        masked = b.select(
            &expert_mask.expect("n_group is validated as positive"),
            corrected,
            &masked,
        );
    }
    masked
}

/// Nemotron-H's grouped sigmoid router. Corrected scores participate only in
/// selection; the route's weights are the uncorrected sigmoid scores.
fn sigmoid_route(
    b: &mut Builder,
    moe: &MoeConfig,
    mw: &MoeLayerW,
    k: &Consts,
    logits: &Val,
    n: usize,
) -> Route {
    let MoeScoring::Sigmoid {
        correction_bias,
        n_group,
        topk_group,
        routed_scaling_factor,
        norm_topk_prob,
        norm_eps,
    } = moe.scoring
    else {
        unreachable!("sigmoid_route called for a softmax router")
    };
    let e = moe.n_experts;
    let scores = sigmoid(b, k, logits);
    let corrected = if correction_bias {
        let bias = mw
            .correction_bias
            .as_ref()
            .expect("correction-bias routing requires the correction-bias weight");
        let bias = b.broadcast(bias, &[1], vec![n, e]);
        b.add(&scores, &bias)
    } else {
        scores.clone()
    };
    let selection = grouped_selection(b, k, &corrected, n, e, n_group, topk_group);
    let (onehots, picks) = topk_onehots(b, k, &selection, n, e, moe.top_k);
    let vals = selected_values(b, k, &scores, &onehots, n, e);
    let weights = if norm_topk_prob {
        let mut denom = vals[0].clone();
        for value in &vals[1..] {
            denom = b.add(&denom, value);
        }
        // HF/MLX add this guard before dividing, `1e-20` or LFM2-MoE's `1e-6`.
        // `1e-20` is normally invisible for sigmoid scores, but keeps the graph
        // defined when very negative f32 logits underflow every selected score
        // to zero.
        let epsilon = b.const_f32(norm_eps);
        let epsilon = b.broadcast(&epsilon, &[], vec![n]);
        denom = b.add(&denom, &epsilon);
        vals.iter()
            .map(|value| b.divide(value, &denom))
            .collect::<Vec<_>>()
    } else {
        vals
    };
    let weights = if routed_scaling_factor != 1.0 {
        let scale = b.const_f32(routed_scaling_factor);
        weights
            .iter()
            .map(|weight| {
                let scale = b.broadcast(&scale, &[], vec![n]);
                b.multiply(weight, &scale)
            })
            .collect::<Vec<_>>()
    } else {
        weights
    };
    Route {
        idx: picks,
        onehots,
        weights,
        zeros: None,
    }
}

/// ERNIE-4.5-MoE's corrected softmax router (issue #4196): the softmax scores
/// plus the `[1, E]` correction bias rank the experts, and the picks' weights
/// are their uncorrected softmax scores divided by `max(sum, 1e-12)` (HF
/// `Ernie4_5_MoeTopKRouter`, MLX `ernie4_5_moe`). The selection reuses the
/// sigmoid router's single-result top-k, so exact ties break to the lower
/// index as `torch.topk` does.
fn corrected_softmax_route(
    b: &mut Builder,
    moe: &MoeConfig,
    mw: &MoeLayerW,
    k: &Consts,
    logits: &Val,
    n: usize,
) -> Route {
    let e = moe.n_experts;
    let probs = attn_softmax(b, k, logits, 1); // [N, E]
    let bias = mw
        .correction_bias
        .as_ref()
        .expect("corrected softmax routing requires the correction-bias weight");
    let bias = b.reshape(bias, vec![e]);
    let bias = b.broadcast(&bias, &[1], vec![n, e]);
    let corrected = b.add(&probs, &bias);
    let (onehots, picks) = topk_onehots(b, k, &corrected, n, e, moe.top_k);
    let vals = selected_values(b, k, &probs, &onehots, n, e);
    let mut denom = vals[0].clone();
    for value in &vals[1..] {
        denom = b.add(&denom, value);
    }
    let floor = b.const_f32(1e-12);
    let floor = b.broadcast(&floor, &[], vec![n]);
    let denom = b.maximum(&denom, &floor);
    let weights = vals.iter().map(|value| b.divide(value, &denom)).collect();
    Route {
        idx: picks,
        onehots,
        weights,
        zeros: None,
    }
}

/// Gemma 4's router (issue #4233, [`MoeScoring::TopKSoftmax`]): the top-k is
/// taken on the raw `[N, E]` logits, and each pick's weight is the softmax over
/// the k picked logits only (MLX `Router::forward`: `argpartition`, then
/// `softmax(take_along_axis(...))`), times its expert's `[E]` per-expert scale
/// when the layer has one. The selection is the single-result top-k
/// ([`topk_onehots`]), which stays exact on CUDA with 32 or more experts and
/// breaks exact ties to the lower index. The first pick is the row maximum,
/// so it is the softmax's stabilizing shift.
fn topk_softmax_route(
    b: &mut Builder,
    moe: &MoeConfig,
    mw: &MoeLayerW,
    k: &Consts,
    logits: &Val,
    n: usize,
) -> Route {
    let MoeScoring::TopKSoftmax {
        per_expert_scale, ..
    } = moe.scoring
    else {
        unreachable!("topk_softmax_route called for another router")
    };
    let e = moe.n_experts;
    let (onehots, picks) = topk_onehots(b, k, logits, n, e, moe.top_k);
    let vals = selected_values(b, k, logits, &onehots, n, e);
    let max = vals[0].clone();
    let exps: Vec<Val> = vals
        .iter()
        .map(|value| {
            let shifted = b.subtract(value, &max);
            b.exponential(&shifted)
        })
        .collect();
    let mut denom = exps[0].clone();
    for value in &exps[1..] {
        denom = b.add(&denom, value);
    }
    let weights: Vec<Val> = exps.iter().map(|value| b.divide(value, &denom)).collect();
    let weights = if per_expert_scale {
        let scale = mw
            .per_expert_scale
            .as_ref()
            .expect("per-expert-scale routing requires the per-expert scale weight");
        let scale = b.broadcast(scale, &[1], vec![n, e]);
        let scales = selected_values(b, k, &scale, &onehots, n, e);
        weights
            .iter()
            .zip(&scales)
            .map(|(weight, scale)| b.multiply(weight, scale))
            .collect()
    } else {
        weights
    };
    Route {
        idx: picks,
        onehots,
        weights,
        zeros: None,
    }
}

#[cfg(test)]
#[path = "moe_metal_compile_tests.rs"]
mod moe_metal_compile_tests;
