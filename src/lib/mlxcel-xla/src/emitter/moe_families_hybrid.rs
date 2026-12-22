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

//! MoE readers of the LFM2-MoE and GraniteMoeHybrid hybrids (issue #4200), on
//! the shared MoE FFN and routing primitives and the field reader of
//! [`moe_families`](super::moe_families).
//!
//! | family | routing | bank |
//! |---|---|---|
//! | LFM2-MoE (`lfm2_moe`) | sigmoid, `expert_bias` selection-only | stacked `switch_mlp`, leading dense layers |
//! | GraniteMoeHybrid (`granitemoehybrid`) | softmax top-k, renormalized | stacked `switch_mlp`, fused `shared_mlp` |

use serde_json::Value;

use super::config::{ExpertAct, MoeConfig, MoeScoring, SharedExpertConfig};
use super::moe_families::{ExpertBank, Fields, MoeTensorNames, SharedExpertLayout, check_counts};

/// LFM2-MoE (`lfm2_moe`): `sigmoid(gate(x))` scores; with `use_expert_bias`
/// the `expert_bias` shifts only the top-k selection, and the combine weights
/// are the unbiased scores, renormalized when `norm_topk_prob` and scaled by
/// `routed_scaling_factor` (`Lfm2MoeSparseMoeBlock`, ml-explore/mlx-lm#1354).
/// The first `num_dense_layers` layers keep a dense SwiGLU; there is no shared
/// expert.
///
/// The selection is the ungrouped case of the shared sigmoid router
/// (`n_group = topk_group = 1`). Its renormalization guards the sum with
/// `1e-20` where the reference adds `1e-6`; with `num_experts_per_tok` sigmoid
/// scores the sum is far above both, so the weights differ by a relative
/// `1e-6 / sum`.
pub(super) fn lfm2_moe(v: &Value, n_layers: usize) -> Result<MoeConfig, String> {
    let f = Fields {
        v,
        family: "lfm2_moe",
    };
    let n_experts = f.usize("num_experts")?;
    let top_k = f.usize("num_experts_per_tok")?;
    let inter = f.usize("moe_intermediate_size")?;
    check_counts("lfm2_moe", n_experts, top_k, inter)?;
    // The MLX model treats a missing count as "every layer dense".
    let first_k_dense = f.opt_usize("num_dense_layers")?.unwrap_or(n_layers);
    if first_k_dense >= n_layers {
        return Err(format!(
            "lfm2_moe num_dense_layers = {first_k_dense} leaves no MoE layer among {n_layers}"
        ));
    }
    let norm_topk_prob = f.bool_or("norm_topk_prob", false)?;
    let routed_scaling_factor = f.f64_or("routed_scaling_factor", 1.0)?;
    if !routed_scaling_factor.is_finite() {
        return Err(format!(
            "lfm2_moe routed_scaling_factor {routed_scaling_factor} must be finite"
        ));
    }
    Ok(MoeConfig {
        n_experts,
        top_k,
        intermediate: inter,
        norm_topk_prob,
        routed_scaling_factor: 1.0,
        scoring: MoeScoring::Sigmoid {
            correction_bias: f.bool_or("use_expert_bias", true)?,
            n_group: 1,
            topk_group: 1,
            routed_scaling_factor: routed_scaling_factor as f32,
            norm_topk_prob,
        },
        expert_act: ExpertAct::SwiGlu,
        shared: None,
        first_k_dense,
        layer_mask: None,
        weight_prefix: "feed_forward",
        expert_bias: false,
        parallel_dense: false,
        names: MoeTensorNames {
            router: Some("gate"),
            bank: ExpertBank::Stacked("switch_mlp"),
            shared: None,
            correction_bias: "expert_bias",
            shared_layout: SharedExpertLayout::Split,
            ..MoeTensorNames::SWITCH_MLP
        },
    })
}

/// GraniteMoeHybrid (`granitemoehybrid`) with `num_local_experts > 0`: the
/// GraniteMoE router (the top `num_experts_per_tok` logits softmaxed among
/// themselves, i.e. the renormalized softmax) over the stacked `switch_mlp`
/// bank of an `mlx_lm.convert` export, plus the always-on `shared_mlp`, a
/// fused gate/up SwiGLU of `shared_intermediate_size` added to the routed
/// output. `None` for a dense config (`num_local_experts` 0), whose FFN is the
/// split `mlp` the MLX sanitize writes.
pub(super) fn granite_hybrid_moe(v: &Value) -> Result<Option<MoeConfig>, String> {
    let f = Fields {
        v,
        family: "granitemoehybrid",
    };
    let n_experts = f.opt_usize("num_local_experts")?.unwrap_or(0);
    if n_experts == 0 {
        return Ok(None);
    }
    let top_k = f.usize("num_experts_per_tok")?;
    let inter = f.usize("intermediate_size")?;
    check_counts("granitemoehybrid", n_experts, top_k, inter)?;
    let shared = f.opt_usize("shared_intermediate_size")?.unwrap_or(0);
    if shared.checked_mul(2).is_none() {
        return Err(format!(
            "granitemoehybrid shared_intermediate_size {shared} overflows the fused gate/up"
        ));
    }
    Ok(Some(MoeConfig {
        n_experts,
        top_k,
        intermediate: inter,
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
        scoring: MoeScoring::Softmax,
        expert_act: ExpertAct::SwiGlu,
        shared: (shared > 0).then_some(SharedExpertConfig {
            intermediate: shared,
            gated: false,
        }),
        first_k_dense: 0,
        layer_mask: None,
        weight_prefix: "block_sparse_moe",
        expert_bias: false,
        parallel_dense: false,
        names: MoeTensorNames {
            router: Some("router.layer"),
            bank: ExpertBank::Stacked("switch_mlp"),
            shared: None,
            correction_bias: "gate.e_score_correction_bias",
            shared_layout: SharedExpertLayout::LayerFusedGateUp {
                gate_up: "shared_mlp.input_linear",
                down: "shared_mlp.output_linear",
            },
            ..MoeTensorNames::SWITCH_MLP
        },
    }))
}
