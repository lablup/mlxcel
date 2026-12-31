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

//! DeepSeek-V4 MoE: hash-routed gating with `sqrtsoftplus` scoring and a
//! limited SwiGLU in both the routed experts and the shared expert.
//!
//! What is NOT V3 here, each silently wrong if done the V3 way:
//!
//! * **Scoring** is `sqrt(softplus(logits))` in float32 (`sqrtsoftplus`).
//!   `softmax` and `sigmoid` are also accepted; anything else is rejected at
//!   config validation. There is no V3 group-limited softmax and no
//!   `n_group` / `topk_group` machinery.
//! * **Hash routing**: layers with `layer_idx < num_hash_layers` (3 on the
//!   real checkpoint) pick expert INDICES from a `tid2eid` lookup table
//!   (`[vocab_size, top_k]`, indexed by the raw input token ids), not from
//!   the logits. The logits still supply the expert WEIGHTS, gathered at the
//!   hash-chosen indices. This is why `input_ids` threads through the whole
//!   block stack.
//! * **Selection vs weighting** on non-hash layers: `argpartition` runs over
//!   `scores + e_score_correction_bias` for selection ONLY; the returned
//!   weights are gathered from the UNBIASED scores. Same contract
//!   `bailing_moe` / `afmoe` / `klear` document; getting it wrong keeps the
//!   output finite and plausible.
//! * **`norm_topk_prob`** renormalises by `sum + 1e-20`, but only when the
//!   scoring function is not `softmax`; then `routed_scaling_factor` (1.5).
//! * **Limited SwiGLU**: `gate = min(gate, limit)`,
//!   `up = clip(up, -limit, limit)`, then `silu(gate) * up`, with
//!   `swiglu_limit = 10.0`, in the routed experts AND the shared expert. The
//!   shared expert's intermediate size is
//!   `moe_intermediate_size * n_shared_experts`.
//! * **Every layer is MoE**: there is no `first_k_dense_replace` dense
//!   prefix.
//!
//! The routed experts reuse the shared `switch_layers::SwitchLinear`
//! (per-path quantization: the real checkpoint ships them as mxfp4 at group
//! size 32 under an affine/64 top level) with the limited activation applied
//! between the projections; the shared `SwitchGLU` is not reused because its
//! activation is a plain SwiGLU. The fused MoE decode kernel
//! (`MLXCEL_FUSED_MOE`) is deliberately not wired: it has no clamp stage.

use mlxcel_core::layers::{QuantizedWeight, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::switch_layers::{
    SwitchLinear, gather_sort, moe_weighted_sum, prepare_gather_indices, scatter_unsort,
    validate_expert_quantization_params, validate_expert_quantization_shapes,
};

use super::{ModelArgs, ScoringFunc, get_weight_copy};

/// `silu(min(gate, limit)) * clip(up, -limit, limit)` (`_limited_swiglu`).
/// A non-positive limit disables clamping, as in the reference.
///
/// Used by: DeepSeekV4 (`LimitedSwitchGlu`, `SingleExpert` and `LimitedMlp` here),
/// DeepSeekV4.1 (`deepseek_v41_moe.rs`) and Glm5Next (`glm5_next.rs` dense
/// MLP and MoE, `vision/encoders/glm5_next.rs` block MLP and merger).
/// Ricursive takes the same clamp through [`limited_swiglu_f32_silu`].
pub(crate) fn limited_swiglu(gate: &MlxArray, up: &MlxArray, limit: f32) -> UniquePtr<MlxArray> {
    if let Some((gate, up)) = clamp_swiglu_inputs(gate, up, limit) {
        let gate = mlxcel_core::utils::silu(&gate);
        mlxcel_core::multiply(&gate, &up)
    } else {
        let gate = mlxcel_core::utils::silu(gate);
        mlxcel_core::multiply(&gate, up)
    }
}

/// [`limited_swiglu`] with the SiLU computed in FP32 and rounded once to the
/// gate's dtype before the multiplication by `up` (Ricursive's
/// `_clipped_swiglu`). The clamp and its non-positive-limit opt-out are the
/// same.
///
/// Used by: Ricursive.
pub(crate) fn limited_swiglu_f32_silu(
    gate: &MlxArray,
    up: &MlxArray,
    limit: f32,
) -> UniquePtr<MlxArray> {
    let silu_rounded = |gate: &MlxArray| {
        let silu =
            mlxcel_core::utils::silu(&mlxcel_core::astype(gate, mlxcel_core::dtype::FLOAT32));
        mlxcel_core::astype(&silu, mlxcel_core::array_dtype(gate))
    };
    if let Some((gate, up)) = clamp_swiglu_inputs(gate, up, limit) {
        mlxcel_core::multiply(&silu_rounded(&gate), &up)
    } else {
        mlxcel_core::multiply(&silu_rounded(gate), up)
    }
}

/// `(min(gate, limit), clip(up, -limit, limit))` in the gate's dtype, or
/// `None` for a non-positive limit (no clamp).
fn clamp_swiglu_inputs(
    gate: &MlxArray,
    up: &MlxArray,
    limit: f32,
) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
    (limit > 0.0).then(|| {
        let dtype = mlxcel_core::array_dtype(gate);
        let limit_arr = mlxcel_core::full_f32(&[1], limit, dtype);
        let neg_limit = mlxcel_core::full_f32(&[1], -limit, dtype);
        (
            mlxcel_core::minimum(gate, &limit_arr),
            mlxcel_core::clip(up, &neg_limit, &limit_arr),
        )
    })
}

/// Apply the configured scoring function to f32 logits.
fn score_logits(logits_f32: &MlxArray, func: ScoringFunc) -> UniquePtr<MlxArray> {
    match func {
        ScoringFunc::Softmax => mlxcel_core::softmax_precise(logits_f32, -1),
        ScoringFunc::Sigmoid => mlxcel_core::sigmoid(logits_f32),
        ScoringFunc::SqrtSoftplus => mlxcel_core::sqrt(&mlxcel_core::utils::softplus(logits_f32)),
    }
}

/// Router: hash lookup for the first `num_hash_layers` layers, biased
/// argpartition for the rest.
pub(crate) enum Routing {
    /// `tid2eid` `[vocab_size, top_k]` int32; indices come from the token
    /// ids, weights from the logits. Values are bounded to
    /// `0..n_routed_experts` at load, because nothing downstream bounds them.
    Hash { tid2eid: UniquePtr<MlxArray> },
    /// `e_score_correction_bias` `[n_routed_experts]` float32; biases the
    /// selection but never the weights.
    Biased { bias: UniquePtr<MlxArray> },
}

pub(crate) struct MoEGate {
    /// `[n_routed_experts, hidden_size]`.
    weight: UniquePtr<MlxArray>,
    routing: Routing,
    top_k: i32,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    scoring: ScoringFunc,
}

impl MoEGate {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        hash: bool,
    ) -> Result<Self, String> {
        let weight = get_weight_copy(weights, &format!("{prefix}.weight"))?;
        let w_shape = mlxcel_core::array_shape(&weight);
        let expected = [args.n_routed_experts as i32, args.hidden_size as i32];
        if w_shape != expected {
            return Err(format!(
                "{prefix}.weight: expected shape {expected:?}, checkpoint ships {w_shape:?}"
            ));
        }
        let routing = if hash {
            let tid2eid = get_weight_copy(weights, &format!("{prefix}.tid2eid"))?;
            let t_shape = mlxcel_core::array_shape(&tid2eid);
            let expected = [args.vocab_size as i32, args.num_experts_per_tok as i32];
            if t_shape != expected {
                return Err(format!(
                    "{prefix}.tid2eid: expected shape {expected:?}, checkpoint ships {t_shape:?}"
                ));
            }
            // The checkpoint ships the table as int64; index arithmetic and
            // take_along_axis want int32 (reference sanitize does the same
            // cast).
            let tid2eid = mlxcel_core::astype(&tid2eid, mlxcel_core::dtype::INT32);
            // The shape check above says nothing about the CONTENTS, and this
            // is the one routing path in the tree whose expert indices are
            // read out of a checkpoint tensor instead of produced by an
            // `argpartition` over the score row, so the "in range by
            // construction" argument that covers `bailing_moe` / `afmoe` /
            // `klear` does not apply. At forward time these entries feed
            // `take_along_axis` over a `[B, L, n_routed_experts]` score row
            // and `gather_qmm` over the stacked
            // `[n_routed_experts, out, packed_in]` expert planes. MLX gathers
            // only fold negative indices (`offset_neg_idx`) and never clamp,
            // so an out-of-range expert id from a hostile or corrupt
            // checkpoint is a straight out-of-bounds read: garbage logits at
            // best, a GPU fault or an in-process memory disclosure at worst.
            // Bound the values here, at load, where a bad table is still a
            // `Result` and not an MLX-side abort.
            //
            // `vocab_size` and `num_experts_per_tok` are both validated
            // positive, so the table is never empty and the two reductions
            // always yield a scalar. `min_all` / `max_all` cost one eval each,
            // once per hash layer at load.
            let n_experts = args.n_routed_experts as i32;
            let lo = mlxcel_core::item_i32(&mlxcel_core::min_all(&tid2eid));
            let hi = mlxcel_core::item_i32(&mlxcel_core::max_all(&tid2eid));
            if lo < 0 || hi >= n_experts {
                return Err(format!(
                    "{prefix}.tid2eid: every expert id must be in 0..{n_experts}, checkpoint \
                     ships values spanning {lo}..={hi}"
                ));
            }
            Routing::Hash { tid2eid }
        } else {
            let bias = get_weight_copy(weights, &format!("{prefix}.e_score_correction_bias"))?;
            let b_shape = mlxcel_core::array_shape(&bias);
            let expected = [args.n_routed_experts as i32];
            // `forward` adds this straight onto a `[B, L, n_routed_experts]`
            // score row. Any other length (barring a broadcastable 1, which
            // would silently bias every expert alike) makes MLX's `add` throw,
            // and a throw crossing the cxx bridge is an uncatchable
            // `std::terminate` at the FIRST forward pass rather than a load
            // error. Both sibling tensors in this constructor are shape
            // checked; so is this one.
            if b_shape != expected {
                return Err(format!(
                    "{prefix}.e_score_correction_bias: expected shape {expected:?}, checkpoint \
                     ships {b_shape:?}"
                ));
            }
            Routing::Biased { bias }
        };
        Ok(Self {
            weight,
            routing,
            top_k: args.num_experts_per_tok as i32,
            routed_scaling_factor: args.routed_scaling_factor,
            norm_topk_prob: args.norm_topk_prob,
            scoring: args.scoring_func_parsed().expect("validated at load"),
        })
    }

    /// Returns `(indices [B, L, K] int32, weights [B, L, K] f32)`.
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        input_ids: &MlxArray,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let w_t = mlxcel_core::transpose(&self.weight);
        let logits = mlxcel_core::matmul(x, &w_t);
        let logits = mlxcel_core::astype(&logits, mlxcel_core::dtype::FLOAT32);
        let scores = score_logits(&logits, self.scoring);

        let inds = match &self.routing {
            Routing::Hash { tid2eid } => {
                // Expert indices come from the token ids, not the logits.
                mlxcel_core::take(tid2eid, input_ids, 0)
            }
            Routing::Biased { bias } => {
                // Bias influences SELECTION only.
                let biased = mlxcel_core::add(&scores, bias);
                super::indexer::topk_indices(&biased, self.top_k)
            }
        };

        // Weights always come from the UNBIASED scores.
        let mut weights = mlxcel_core::take_along_axis(&scores, &inds, -1);
        if self.scoring != ScoringFunc::Softmax && self.norm_topk_prob {
            let sum = mlxcel_core::sum_axis(&weights, -1, true);
            let eps = mlxcel_core::full_f32(&[1], 1e-20, mlxcel_core::dtype::FLOAT32);
            weights = mlxcel_core::divide(&weights, &mlxcel_core::add(&sum, &eps));
        }
        let weights = mlxcel_core::multiply_scalar(&weights, self.routed_scaling_factor);
        (inds, weights)
    }
}

/// Routed experts: three `SwitchLinear`s with the limited SwiGLU between.
///
/// Used by: DeepSeekV4, DeepSeekV4.1 (`deepseek_v41_moe.rs`), Glm5Next
/// (`glm5_next.rs`)
pub(crate) struct LimitedSwitchGlu {
    pub(crate) gate_proj: SwitchLinear,
    pub(crate) up_proj: SwitchLinear,
    pub(crate) down_proj: SwitchLinear,
    pub(crate) limit: f32,
}

impl LimitedSwitchGlu {
    /// Check each stack's input width against the config. A group size and bit
    /// width whose product matches the packed plane can still describe another
    /// width, and `gather_qmm` would abort on it at the first forward.
    ///
    /// Used by: DeepSeekV4, DeepSeekV4.1 (`deepseek_v41_moe.rs`)
    pub(crate) fn check_input_widths(
        &self,
        prefix: &str,
        hidden: usize,
        intermediate: usize,
    ) -> Result<(), String> {
        for (name, proj, width) in [
            ("gate_proj", &self.gate_proj, hidden),
            ("up_proj", &self.up_proj, hidden),
            ("down_proj", &self.down_proj, intermediate),
        ] {
            proj.check_input_width(&format!("{prefix}.{name}"), width)?;
        }
        Ok(())
    }

    pub(crate) fn forward(&self, x: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
        // Share the `uint32` expert ids across all three projections and the
        // broadcast `lhs_indices` across gate/up (issues #1713, #1859).
        let x_exp = mlxcel_core::expand_dims_multi(x, &[-3, -2]);
        let _rows = mlxcel_core::fp4_runtime::routed_rows(mlxcel_core::array_shape(indices)[0]);
        if self.gate_proj.uses_grouped_mxfp4_w4a4()
            || self.up_proj.uses_grouped_mxfp4_w4a4()
            || self.down_proj.uses_grouped_mxfp4_w4a4()
        {
            let indices_shape = mlxcel_core::array_shape(indices);
            let (sorted_x, sorted_idx, inv_order) = gather_sort(&x_exp, indices);
            let rhs = mlxcel_core::astype(&sorted_idx, mlxcel_core::dtype::UINT32);
            let gate = self.gate_proj.forward(&sorted_x, &rhs, true);
            let up = self.up_proj.forward(&sorted_x, &rhs, true);
            let h = limited_swiglu(&gate, &up, self.limit);
            let out = self.down_proj.forward(&h, &rhs, true);
            return scatter_unsort(&out, &inv_order, &indices_shape);
        }
        let gi = prepare_gather_indices(&x_exp, indices);
        let lhs = gi.lhs.as_deref();
        let gate = self.gate_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
        let up = self.up_proj.forward_indexed(&x_exp, lhs, &gi.rhs, false);
        let h = limited_swiglu(&gate, &up, self.limit);
        let out = self.down_proj.forward_indexed(&h, None, &gi.rhs, false);
        // `[..., top_k, 1, hidden] -> [..., top_k, hidden]` so
        // `moe_weighted_sum` broadcasts against `[..., top_k, 1]` scores.
        mlxcel_core::squeeze_axis(&out, -2)
    }
}

/// Shared expert / dense MLP with the same limited SwiGLU.
pub(crate) struct LimitedMlp {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
    limit: f32,
}

impl LimitedMlp {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();
        Ok(Self {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.gate_proj"),
                group_size,
                bits,
            )?,
            up_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.up_proj"),
                group_size,
                bits,
            )?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.down_proj"),
                group_size,
                bits,
            )?,
            limit: args.swiglu_limit,
        })
    }

    pub(crate) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let h = limited_swiglu(&gate, &up, self.limit);
        self.down_proj.forward(&h)
    }
}

/// One projection of a [`SingleExpert`].
enum ExpertPlane {
    /// `[in, out]` transposed view.
    Dense(UniquePtr<MlxArray>),
    Quantized(UnifiedLinear),
}

impl ExpertPlane {
    /// The only plane of `proj`, or `None` if it has more or uses MLX's own
    /// NVFP4 tensor scale, which a dense layer cannot carry.
    fn new(proj: &SwitchLinear) -> Option<Self> {
        let only = |stack: &MlxArray| {
            matches!(mlxcel_core::array_shape(stack)[..], [1, _, _])
                .then(|| mlxcel_core::squeeze_axis(stack, 0))
        };
        match proj {
            SwitchLinear::Regular { weight } => {
                Some(Self::Dense(mlxcel_core::transpose(&*only(weight)?)))
            }
            SwitchLinear::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode,
                inv_global_scale,
                native_global_scale: None,
                ..
            } => {
                let biases = match biases {
                    Some(biases) => Some(only(biases)?),
                    None => None,
                };
                let mut plane = QuantizedWeight::new_with_mode(
                    only(weight)?,
                    only(scales)?,
                    biases,
                    *group_size,
                    *bits,
                    mode.clone(),
                )
                .ok()?;
                plane.global_scale = inv_global_scale.as_ref().map(|s| mlxcel_core::copy(s));
                Some(Self::Quantized(UnifiedLinear::new(plane, None)))
            }
            _ => None,
        }
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Dense(weight) => mlxcel_core::matmul(x, weight),
            Self::Quantized(linear) => linear.forward(x),
        }
    }
}

/// The routed branch of a checkpoint with exactly one routed expert, as plain
/// matrix products.
///
/// Every token selects expert 0, and a normalised weight over one expert is 1:
/// exactly so for `softmax`, and `s / (s + 1e-20)` otherwise, which rounds to 1
/// for any score above about 4e-13. MIR scores with `sqrtsoftplus`, which falls
/// below that at a gate logit under -57, and the norms of its gate and FFN-norm
/// weights keep every logit within 29 of zero whatever the input. The gate, the
/// gather and the weighted sum then only cost time, and a gather runs one
/// vector product per token where a matrix product serves the whole block.
///
/// Used by: MIR-11B (`n_routed_experts: 1`).
struct SingleExpert {
    /// The expert's gate, up and down projections.
    projs: [ExpertPlane; 3],
    scale: f32,
    limit: f32,
}

impl SingleExpert {
    /// `None` unless there is one expert with a normalised weight.
    fn new(gate: &MoEGate, experts: &LimitedSwitchGlu) -> Option<Self> {
        let normalised = gate.scoring == ScoringFunc::Softmax || gate.norm_topk_prob;
        if !normalised || mlxcel_core::array_shape(&gate.weight)[0] != 1 {
            return None;
        }
        Some(Self {
            projs: [
                ExpertPlane::new(&experts.gate_proj)?,
                ExpertPlane::new(&experts.up_proj)?,
                ExpertPlane::new(&experts.down_proj)?,
            ],
            scale: gate.routed_scaling_factor,
            limit: experts.limit,
        })
    }

    /// The scaled expert output in `x`'s dtype, as [`moe_weighted_sum`]
    /// returns it.
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let [gate, up, down] = &self.projs;
        let h = limited_swiglu(&gate.forward(x), &up.forward(x), self.limit);
        let mut out = down.forward(&h);
        if self.scale != 1.0 {
            out = mlxcel_core::multiply_scalar(&out, self.scale);
        }
        mlxcel_core::astype(&out, mlxcel_core::array_dtype(x))
    }
}

/// One V4 FFN block: hash/biased gate, routed limited-SwiGLU experts, plus
/// the always-on shared expert.
pub(crate) struct DeepseekV4MoE {
    gate: MoEGate,
    pub(crate) switch_mlp: LimitedSwitchGlu,
    shared_experts: LimitedMlp,
    /// Set when the routed branch is one dense expert.
    single: Option<SingleExpert>,
}

impl DeepseekV4MoE {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let hash = layer_idx < args.num_hash_layers;
        let gate = MoEGate::from_weights(weights, args, &format!("{prefix}.gate"), hash)?;

        let mut projs = Vec::with_capacity(3);
        for name in ["gate_proj", "up_proj", "down_proj"] {
            let proj_prefix = format!("{prefix}.switch_mlp.{name}");
            let (group_size, bits, mode) = args.expert_quantization(&proj_prefix);
            // Family-local expert wrapper: bound the declared pair before the
            // loader stores it (docs/adding-models.md, Quantization Parameter
            // Bounds), and cross-check it against the plane on disk when the
            // plane is quantized.
            validate_expert_quantization_params(&proj_prefix, group_size, bits)?;
            if let (Some(w), Some(s)) = (
                weights.get(&format!("{proj_prefix}.weight")),
                weights.get(&format!("{proj_prefix}.scales")),
            ) {
                validate_expert_quantization_shapes(
                    &proj_prefix,
                    &mlxcel_core::array_shape(w),
                    &mlxcel_core::array_shape(s),
                    group_size,
                    bits,
                )?;
            }
            projs.push(SwitchLinear::from_weights_with_mode(
                weights,
                &proj_prefix,
                group_size,
                bits,
                &mode,
            )?);
        }
        let down_proj = projs.pop().expect("three projections pushed");
        let up_proj = projs.pop().expect("three projections pushed");
        let gate_proj = projs.pop().expect("three projections pushed");

        let switch_mlp = LimitedSwitchGlu {
            gate_proj,
            up_proj,
            down_proj,
            limit: args.swiglu_limit,
        };
        switch_mlp.check_input_widths(
            &format!("{prefix}.switch_mlp"),
            args.hidden_size,
            args.moe_intermediate_size,
        )?;
        Ok(Self {
            single: SingleExpert::new(&gate, &switch_mlp),
            gate,
            switch_mlp,
            shared_experts: LimitedMlp::from_weights(
                weights,
                args,
                &format!("{prefix}.shared_experts"),
            )?,
        })
    }

    pub(crate) fn forward(&self, x: &MlxArray, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        let routed = match &self.single {
            Some(expert) => expert.forward(x),
            None => self.routed(x, input_ids),
        };
        mlxcel_core::add(&routed, &self.shared_experts.forward(x))
    }

    /// The routed branch through the gate and the expert gather.
    fn routed(&self, x: &MlxArray, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        let (inds, scores) = self.gate.forward(x, input_ids);
        let y = self.switch_mlp.forward(x, &inds);
        moe_weighted_sum(&y, &scores, mlxcel_core::array_dtype(x))
    }

    /// The routed branch by its shortcut, if this block has one, and by the
    /// general path.
    #[cfg(test)]
    pub(super) fn routed_both_ways(
        &self,
        x: &MlxArray,
        input_ids: &MlxArray,
    ) -> (Option<UniquePtr<MlxArray>>, UniquePtr<MlxArray>) {
        let shortcut = self.single.as_ref().map(|e| e.forward(x));
        (shortcut, self.routed(x, input_ids))
    }
}
