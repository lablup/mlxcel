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

//! DeepSeek-V4.1 MoE.
//!
//! Every layer is MoE. The differences from V4 that this module exists to
//! keep are:
//!
//! * **No hash routing.** Expert indices always come from the router logits.
//! * **`gate_temp`.** Router logits run in float32 and are divided by
//!   `gate_temp` before scoring.
//! * **Selection vs weighting.** `e_score_correction_bias` biases the
//!   `argpartition` for selection only; the returned weights are gathered
//!   from the unbiased scores.
//! * **Normalization condition.** Weights are renormalized when
//!   `norm_topk_prob` is set and `top_k > 1`, then multiplied by
//!   `routed_scaling_factor` (1.5). The reference does not special-case
//!   `softmax` here.
//! * **Limited SwiGLU** in the routed and shared experts, and the routed sum
//!   computed in float32.
//!
//! Native projection inputs take the FP8 activation round trip used in training.
//! Routed scores multiply the FP32 activation before the down projection.

use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::deepseek_v4::moe::{LimitedSwitchGlu, limited_swiglu};
use crate::models::switch_layers::{
    SwitchLinear, prepare_gather_indices, validate_expert_quantization_params,
    validate_expert_quantization_shapes,
};

use super::fakequant::linear_input_fp8;
use super::{ModelArgs, ScoringFunc, get_weight_copy};

fn scalar_f32(value: f32) -> UniquePtr<MlxArray> {
    mlxcel_core::full_f32(&[1], value, mlxcel_core::dtype::FLOAT32)
}

fn score_logits(logits: &MlxArray, func: ScoringFunc) -> UniquePtr<MlxArray> {
    match func {
        ScoringFunc::Softmax => mlxcel_core::softmax_precise(logits, -1),
        ScoringFunc::Sigmoid => mlxcel_core::sigmoid(logits),
        ScoringFunc::SqrtSoftplus => mlxcel_core::sqrt(&mlxcel_core::utils::softplus(logits)),
    }
}

struct Router {
    weight: UniquePtr<MlxArray>,
    bias: UniquePtr<MlxArray>,
    /// Image-position selection bias. Present only on the VLM path; the
    /// published text exports carry no `bias_vl`.
    bias_vl: Option<UniquePtr<MlxArray>>,
    top_k: i32,
    scoring: ScoringFunc,
    gate_temp: f32,
    norm_topk_prob: bool,
    route_scale: f32,
}

impl Router {
    fn from_weights(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<Self, String> {
        let weight = get_weight_copy(weights, &format!("{prefix}.weight"))?;
        let expected = [args.n_routed_experts as i32, args.hidden_size as i32];
        let shape = mlxcel_core::array_shape(&weight);
        if shape != expected {
            return Err(format!(
                "{prefix}.weight: expected {expected:?}, checkpoint ships {shape:?}"
            ));
        }
        let bias = get_weight_copy(weights, &format!("{prefix}.e_score_correction_bias"))?;
        let bias_shape = mlxcel_core::array_shape(&bias);
        if bias_shape != [args.n_routed_experts as i32] {
            return Err(format!(
                "{prefix}.e_score_correction_bias: expected [{}], got {bias_shape:?}",
                args.n_routed_experts
            ));
        }
        let bias_vl = match weights.get(&format!("{prefix}.e_score_correction_bias_vl")) {
            Some(value) => {
                let shape = mlxcel_core::array_shape(value);
                if shape != [args.n_routed_experts as i32] {
                    return Err(format!(
                        "{prefix}.e_score_correction_bias_vl: expected [{}], got {shape:?}",
                        args.n_routed_experts
                    ));
                }
                Some(mlxcel_core::copy(value))
            }
            None => None,
        };
        Ok(Self {
            weight: mlxcel_core::astype(&weight, mlxcel_core::dtype::FLOAT32),
            bias,
            bias_vl,
            top_k: args.num_experts_per_tok as i32,
            scoring: args.scoring_func_parsed()?,
            gate_temp: args.gate_temp,
            norm_topk_prob: args.norm_topk_prob,
            route_scale: args.routed_scaling_factor,
        })
    }

    fn forward(
        &self,
        x: &MlxArray,
        image_mask: Option<&MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let weight_t = mlxcel_core::transpose(&self.weight);
        let x = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let logits = mlxcel_core::matmul(&x, &weight_t);
        let logits = mlxcel_core::divide(&logits, &scalar_f32(self.gate_temp));
        let scores = score_logits(&logits, self.scoring);
        // Selection bias only: the routing weights come from the unbiased
        // scores below. Image-span positions use `bias_vl` instead of `bias`.
        let biased = match (&self.bias_vl, image_mask) {
            (Some(bias_vl), Some(mask)) => {
                let mask = mlxcel_core::reshape(mask, &[-1, 1]);
                let selected = mlxcel_core::where_cond(&mask, bias_vl, &self.bias);
                mlxcel_core::add(&scores, &selected)
            }
            _ => mlxcel_core::add(&scores, &self.bias),
        };
        let order = mlxcel_core::argpartition(&mlxcel_core::negative(&biased), self.top_k - 1, -1);
        let indices = mlxcel_core::utils::slice_axis(&order, -1, 0, self.top_k);
        let mut weights = mlxcel_core::take_along_axis(&scores, &indices, -1);
        if self.norm_topk_prob && self.top_k > 1 {
            let sum = mlxcel_core::sum_axis(&weights, -1, true);
            let eps = scalar_f32(1e-20);
            weights = mlxcel_core::divide(&weights, &mlxcel_core::add(&sum, &eps));
        }
        let weights = mlxcel_core::multiply_scalar(&weights, self.route_scale);
        (indices, weights)
    }
}

/// Shared expert with the limited SwiGLU.
struct SharedMlp {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
    limit: f32,
}

impl SharedMlp {
    fn from_weights(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<Self, String> {
        Ok(Self {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.gate_proj"),
                args.group_size(),
                args.bits(),
            )?,
            up_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.up_proj"),
                args.group_size(),
                args.bits(),
            )?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.down_proj"),
                args.group_size(),
                args.bits(),
            )?,
            limit: args.swiglu_limit,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let h = expert_activation(&gate, &up, self.limit, None);
        self.down_proj.forward(&h)
    }
}

// Route weights are part of the FP32 activation, before its dtype cast
// and the FP8 rounding on the way into each expert's down projection.
fn expert_activation(
    gate: &MlxArray,
    up: &MlxArray,
    limit: f32,
    weights: Option<&MlxArray>,
) -> UniquePtr<MlxArray> {
    let dtype = mlxcel_core::array_dtype(up);
    let gate = mlxcel_core::astype(gate, mlxcel_core::dtype::FLOAT32);
    let up = mlxcel_core::astype(up, mlxcel_core::dtype::FLOAT32);
    let mut h = limited_swiglu(&gate, &up, limit);
    if let Some(weights) = weights {
        h = mlxcel_core::multiply(&h, &mlxcel_core::expand_dims_multi(weights, &[-2, -1]));
    }
    linear_input_fp8(&mlxcel_core::astype(&h, dtype))
}

pub(crate) struct V41Moe {
    router: Router,
    switch_mlp: LimitedSwitchGlu,
    shared: SharedMlp,
    dim: i32,
}

impl V41Moe {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let experts =
            if weights.contains_key(&format!("{prefix}.experts.switch_mlp.gate_proj.weight")) {
                format!("{prefix}.experts.switch_mlp")
            } else {
                format!("{prefix}.switch_mlp")
            };
        let mut projs = Vec::with_capacity(3);
        for name in ["gate_proj", "up_proj", "down_proj"] {
            let proj_prefix = format!("{experts}.{name}");
            let (group_size, bits, mode) = args.expert_quantization(&proj_prefix);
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
        let down_proj = projs.pop().expect("three projections");
        let up_proj = projs.pop().expect("three projections");
        let gate_proj = projs.pop().expect("three projections");
        let switch_mlp = LimitedSwitchGlu {
            gate_proj,
            up_proj,
            down_proj,
            limit: args.swiglu_limit,
        };
        switch_mlp.check_input_widths(&experts, args.hidden_size, args.moe_intermediate_size)?;
        Ok(Self {
            router: Router::from_weights(weights, args, &format!("{prefix}.gate"))?,
            switch_mlp,
            shared: SharedMlp::from_weights(weights, args, &format!("{prefix}.shared_experts"))?,
            dim: args.hidden_size as i32,
        })
    }

    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        image_mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let dtype = mlxcel_core::array_dtype(x);
        let flat = mlxcel_core::reshape(x, &[-1, self.dim]);
        let (indices, weights) = self.router.forward(&flat, image_mask);
        let flat = linear_input_fp8(&flat);
        let experts = &self.switch_mlp;
        let inputs = mlxcel_core::expand_dims_multi(&flat, &[-3, -2]);
        let gather = prepare_gather_indices(&inputs, &indices);
        let gate =
            experts
                .gate_proj
                .forward_indexed(&inputs, gather.lhs.as_deref(), &gather.rhs, false);
        let up =
            experts
                .up_proj
                .forward_indexed(&inputs, gather.lhs.as_deref(), &gather.rhs, false);
        let activated = expert_activation(&gate, &up, experts.limit, Some(&weights));
        let routed = experts
            .down_proj
            .forward_indexed(&activated, None, &gather.rhs, false);
        let routed = mlxcel_core::squeeze_axis(&routed, -2);
        let routed = mlxcel_core::sum_axis(
            &mlxcel_core::astype(&routed, mlxcel_core::dtype::FLOAT32),
            -2,
            false,
        );
        let shared = mlxcel_core::astype(&self.shared.forward(&flat), mlxcel_core::dtype::FLOAT32);
        let out = mlxcel_core::add(&routed, &shared);
        mlxcel_core::astype(&mlxcel_core::reshape(&out, &shape), dtype)
    }
}

#[cfg(test)]
#[path = "deepseek_v41_moe_tests.rs"]
mod deepseek_v41_moe_tests;
