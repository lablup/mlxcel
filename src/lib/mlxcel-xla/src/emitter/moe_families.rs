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

//! MoE family readers on the shared MoE FFN and routing primitives (issue #4196).
//!
//! Each reader turns one family's `config.json` fields into a [`MoeConfig`]
//! the shared primitive already emits; none adds routing math of its own.
//! The attention side of each family is set by `Config::from_json_str`'s
//! family arm. The tensor names a family's expert bank uses are recorded in
//! [`MoeTensorNames`], which the loader (`weights::weight_specs`) reads.
//!
//! | family | routing | bank |
//! |---|---|---|
//! | GLM-4.5 (`glm4_moe`), dots.llm1 (`dots1`), DeepSeek-V3 (`deepseek_v3`), GLM-4.7-Flash (`glm4_moe_lite`) | grouped sigmoid with a correction bias | stacked, leading dense layers |
//! | DeepSeek-V2 (`deepseek_v2`) | softmax top-k (`greedy`) | stacked, leading dense layers |
//! | ERNIE-4.5-MoE (`ernie4_5_moe`) | softmax, corrected selection | stacked, a dense/MoE layer schedule |
//! | GraniteMoE (`granitemoe`) | softmax top-k, renormalized | fused gate/up (`input_linear`), or stacked `switch_mlp` in an `mlx_lm.convert` export |
//! | gpt-oss (`gpt_oss`) | softmax top-k, renormalized, router bias | stacked `experts`, clamped SwiGLU with biases |
//! | Gemma 4 26B-A4B (`gemma4_text`, `enable_moe_block`) | top-k on scaled-input logits, softmax over the picks, per-expert scale | stacked `experts.switch_glu` GeGLU beside the dense MLP |
//! | Llama 4 (`llama4_text`) | top-k by raw logit, sigmoid scales the expert input | stacked `experts`, ungated shared expert, a dense/MoE layer schedule |

use mlxcel_model_spec::expert_layout::{SWITCH_MLP_BANK, stacked_bank_stem};
use mlxcel_model_spec::fused_gate_up::{
    GRANITEMOE_DOWN, GRANITEMOE_GATE_UP, GRANITEMOE_SWITCH_MLP, GraniteMoeBank, granitemoe_bank,
};
use mlxcel_model_spec::gemma4_moe;
use mlxcel_model_spec::moe_router::{self, DeepSeekV2Router, ExpertSelection, TopKWeights};
use serde_json::Value;

use super::config::{Config, ExpertAct, MoeConfig, MoeScoring, SharedExpertConfig};
use super::layer_attn::{AttnKind, LayerAttn, RopeTableId};

/// Where a family's routed bank lives under the layer's MoE prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertBank {
    /// One stacked `[E, out, in]` tensor per projection under this stem:
    /// mlx-lm's `switch_mlp` or dots.llm1's `experts`.
    Stacked(&'static str),
    /// GraniteMoE's fused `[E, 2I, H]` gate/up bank and its `[E, H, I]` down
    /// bank ([`mlxcel_model_spec::fused_gate_up`]).
    FusedGateUp {
        gate_up: &'static str,
        down: &'static str,
    },
}

/// A family's MoE tensor names under the layer's `weight_prefix`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeTensorNames {
    /// The router stem; `None` takes the weight scheme's default (`gate`,
    /// Jamba's `router`).
    pub router: Option<&'static str>,
    /// The routed expert bank.
    pub bank: ExpertBank,
    /// The shared-expert stem; `None` takes the activation's default
    /// (`shared_expert` for SwiGLU, `shared_experts` for relu2).
    pub shared: Option<&'static str>,
    /// The selection-only correction bias.
    pub correction_bias: &'static str,
    /// Where the shared expert's projections live.
    pub shared_layout: SharedExpertLayout,
    /// The router's `[H]` input scale, read when the router scales its input
    /// ([`MoeScoring::TopKSoftmax`] `scaled_input`, Gemma 4).
    pub router_input_scale: &'static str,
    /// The router's `[E]` per-expert weight scale, read when
    /// [`MoeScoring::TopKSoftmax`] has `per_expert_scale` (Gemma 4).
    pub per_expert_scale: &'static str,
    /// A parallel dense block's three extra norm stems
    /// ([`MoeConfig::parallel_dense`], Gemma 4): the dense MLP's output norm,
    /// then the experts' input and output norms.
    pub parallel_norms: [&'static str; 3],
}

/// The tensor layout of a family's always-on shared expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedExpertLayout {
    /// `gate_proj` / `up_proj` / `down_proj` under the shared stem, under the
    /// layer's MoE prefix (Qwen2-MoE, DeepSeek-style families).
    Split,
    /// GraniteMoeHybrid's `shared_mlp` beside the MoE block (issue #4200): a
    /// fused `[2 * I, H]` gate/up projection split by
    /// [`mlxcel_model_spec::fused_gate_up::fused_gate_up_rows`], and its down
    /// projection, both directly under the layer prefix.
    LayerFusedGateUp {
        gate_up: &'static str,
        down: &'static str,
    },
}

impl MoeTensorNames {
    /// The mlx-lm `switch_mlp` layout every family before #4196 uses. It has
    /// no router scales and no parallel-block norms: a family whose config
    /// asks for them names them itself, as Gemma 4 does.
    pub const SWITCH_MLP: Self = Self {
        router: None,
        bank: ExpertBank::Stacked(SWITCH_MLP_BANK),
        shared: None,
        correction_bias: "gate.e_score_correction_bias",
        shared_layout: SharedExpertLayout::Split,
        router_input_scale: "",
        per_expert_scale: "",
        parallel_norms: ["", "", ""],
    };
}

/// A typed field reader over one family's `config.json` object.
pub(super) struct Fields<'a> {
    pub(super) v: &'a Value,
    pub(super) family: &'static str,
}

impl Fields<'_> {
    pub(super) fn opt_usize(&self, key: &str) -> Result<Option<usize>, String> {
        match self.v.get(key).filter(|x| !x.is_null()) {
            None => Ok(None),
            Some(x) => x
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .map(Some)
                .ok_or_else(|| format!("{} `{key}` must be a non-negative integer", self.family)),
        }
    }

    pub(super) fn usize(&self, key: &str) -> Result<usize, String> {
        self.opt_usize(key)?
            .ok_or_else(|| format!("{} config.json missing integer `{key}`", self.family))
    }

    pub(super) fn bool_or(&self, key: &str, default: bool) -> Result<bool, String> {
        match self.v.get(key).filter(|x| !x.is_null()) {
            None => Ok(default),
            Some(x) => x
                .as_bool()
                .ok_or_else(|| format!("{} `{key}` must be a boolean", self.family)),
        }
    }

    pub(super) fn f64_or(&self, key: &str, default: f64) -> Result<f64, String> {
        match self.v.get(key).filter(|x| !x.is_null()) {
            None => Ok(default),
            Some(x) => x
                .as_f64()
                .ok_or_else(|| format!("{} `{key}` must be a number", self.family)),
        }
    }

    pub(super) fn str_or<'s>(&'s self, key: &str, default: &'s str) -> Result<&'s str, String> {
        Ok(self.opt_str(key)?.unwrap_or(default))
    }

    pub(super) fn opt_str(&self, key: &str) -> Result<Option<&str>, String> {
        match self.v.get(key).filter(|x| !x.is_null()) {
            None => Ok(None),
            Some(x) => x
                .as_str()
                .map(Some)
                .ok_or_else(|| format!("{} `{key}` must be a string", self.family)),
        }
    }
}

/// The most routed experts a config may declare (issue #4244); the largest
/// shipping bank has 384. The emitter unrolls the bank in chunks, so an
/// unbounded count is an unbounded graph.
pub(super) const MAX_EXPERTS: usize = 1 << 12;

/// The most experts per token a config may declare. The emitter unrolls the
/// top-k selection, one step per pick.
pub(super) const MAX_TOP_K: usize = 64;

/// A family's config keys for its expert count, experts per token and shared
/// expert count, for the errors of the shared checks.
fn count_keys(family: &str) -> [&'static str; 3] {
    let per_tok = "num_experts_per_tok";
    match family {
        "gpt_oss" | "granitemoe" | "granitemoehybrid" | "llama4" => {
            ["num_local_experts", per_tok, "n_shared_experts"]
        }
        "ernie4_5_moe" => ["moe_num_experts", "moe_k", "moe_num_shared_experts"],
        "kimi_linear" => ["num_experts", "num_experts_per_token", "num_shared_experts"],
        "Gemma 4" => ["num_experts", "top_k_experts", "n_shared_experts"],
        "jamba" | "qwen3_next" | "lfm2_moe" => ["num_experts", per_tok, "n_shared_experts"],
        // The Mixtral, Qwen-MoE and OLMoE readers have no call of their own.
        "config.json" => [
            "num_experts or num_local_experts",
            per_tok,
            "n_shared_experts",
        ],
        _ => ["n_routed_experts", per_tok, "n_shared_experts"],
    }
}

/// The most expert groups a grouped sigmoid router may declare. The emitter
/// unrolls `topk_group * n_group` selection steps; shipping configs use at
/// most 8 groups.
pub(super) const MAX_EXPERT_GROUPS: usize = 64;

/// Check the routed-expert counts every reader shares.
pub(super) fn check_counts(
    family: &str,
    n_experts: usize,
    top_k: usize,
    inter: usize,
) -> Result<(), String> {
    let [experts_key, top_k_key, _] = count_keys(family);
    if n_experts == 0 || top_k == 0 || top_k > n_experts || inter == 0 {
        return Err(format!(
            "{family} MoE requires 0 < experts-per-token ({top_k_key}) <= experts \
             ({experts_key}) and a positive expert width; got experts={n_experts}, \
             top_k={top_k}, intermediate={inter}"
        ));
    }
    if n_experts > MAX_EXPERTS {
        return Err(format!(
            "{family} MoE {experts_key} {n_experts} is above the supported {MAX_EXPERTS}"
        ));
    }
    if top_k > MAX_TOP_K {
        return Err(format!(
            "{family} MoE {top_k_key} {top_k} is above the supported {MAX_TOP_K}"
        ));
    }
    Ok(())
}

/// The concatenated shared-expert width `n_shared * inter`, refused by name
/// when the config's product does not fit a `usize`.
pub(super) fn shared_width(family: &str, n_shared: usize, inter: usize) -> Result<usize, String> {
    n_shared.checked_mul(inter).ok_or_else(|| {
        let [_, _, shared_key] = count_keys(family);
        format!("{family} {shared_key} {n_shared} * moe_intermediate_size {inter} overflows")
    })
}

/// GLM-4.5 (`glm4_moe`) and dots.llm1 (`dots1`): the DeepSeek-V3 router. The
/// sigmoid scores plus `e_score_correction_bias` select the experts within the
/// best `topk_group` of `n_group` groups; the combine weights are the
/// uncorrected scores, renormalized (`norm_topk_prob`) and scaled
/// (`routed_scaling_factor`). The first `first_k_dense_replace` layers are
/// dense, and `n_shared_experts` always-on experts are one ungated SwiGLU of
/// `n_shared_experts * moe_intermediate_size`.
pub(super) fn deepseek_sigmoid_moe(v: &Value, family: &'static str) -> Result<MoeConfig, String> {
    let f = Fields { v, family };
    let scoring = f.str_or("scoring_func", "sigmoid")?;
    if scoring != "sigmoid" {
        return Err(format!(
            "{family} scoring_func {scoring:?} is not supported (the router is sigmoid)"
        ));
    }
    let topk_method = f.str_or("topk_method", "noaux_tc")?;
    if topk_method != "noaux_tc" {
        return Err(format!(
            "{family} topk_method {topk_method:?} is not supported (the router is the \
             correction-bias noaux_tc selection)"
        ));
    }
    if family != "glm4_moe" && f.opt_usize("moe_layer_freq")?.unwrap_or(1) != 1 {
        return Err(format!(
            "{family} moe_layer_freq other than 1 is not supported (every layer past \
             first_k_dense_replace is MoE)"
        ));
    }
    let n_experts = f.usize("n_routed_experts")?;
    let top_k = f.usize("num_experts_per_tok")?;
    let inter = f.usize("moe_intermediate_size")?;
    check_counts(family, n_experts, top_k, inter)?;
    let n_group = f.opt_usize("n_group")?.unwrap_or(1);
    let topk_group = f.opt_usize("topk_group")?.unwrap_or(1);
    if n_group == 0 || topk_group == 0 || topk_group > n_group || !n_experts.is_multiple_of(n_group)
    {
        return Err(format!(
            "{family} grouped routing needs 0 < topk_group <= n_group dividing the {n_experts} \
             experts; got n_group={n_group}, topk_group={topk_group}"
        ));
    }
    if topk_group < n_group && n_experts / n_group < 2 {
        return Err(format!(
            "{family} grouped routing scores each group by its two best experts, so a group \
             needs at least 2 experts; got {n_experts} experts in {n_group} groups"
        ));
    }
    let norm_topk_prob = f.bool_or("norm_topk_prob", false)?;
    let routed_scaling_factor = f.f64_or("routed_scaling_factor", 1.0)?;
    if !routed_scaling_factor.is_finite() {
        return Err(format!(
            "{family} routed_scaling_factor {routed_scaling_factor} must be finite"
        ));
    }
    let n_shared = f.opt_usize("n_shared_experts")?.unwrap_or(0);
    let first_k_dense = f.opt_usize("first_k_dense_replace")?.unwrap_or(0);
    Ok(MoeConfig {
        n_experts,
        top_k,
        intermediate: inter,
        norm_topk_prob,
        routed_scaling_factor: 1.0,
        scoring: MoeScoring::Sigmoid {
            correction_bias: true,
            n_group,
            topk_group,
            routed_scaling_factor: routed_scaling_factor as f32,
            // HF renormalizes only when asked; with one expert per token the
            // renormalized weight is exactly 1 either way.
            norm_topk_prob,
            norm_eps: mlxcel_model_spec::moe_router::SIGMOID_RENORM_EPS,
        },
        expert_act: ExpertAct::SwiGlu,
        shared: (n_shared > 0).then_some(SharedExpertConfig {
            intermediate: shared_width(family, n_shared, inter)?,
            gated: false,
        }),
        first_k_dense,
        layer_mask: None,
        weight_prefix: "mlp",
        names: MoeTensorNames {
            router: Some("gate"),
            bank: ExpertBank::Stacked(stacked_bank_stem(family)),
            shared: Some("shared_experts"),
            correction_bias: "gate.e_score_correction_bias",
            shared_layout: SharedExpertLayout::Split,
            ..MoeTensorNames::SWITCH_MLP
        },
        expert_bias: false,
        parallel_dense: false,
    })
}

/// DeepSeek-V2 (`deepseek_v2`, issue #4197): softmax scores over every
/// expert, then the `greedy` top-k (`topk_method`). The reference
/// (`modeling_deepseek.py` `MoEGate`) renormalizes the picks only when
/// `norm_topk_prob` and `top_k > 1`, and otherwise scales them by
/// `routed_scaling_factor`, never both. The first `first_k_dense_replace`
/// layers are dense, and `n_shared_experts` always-on experts are one ungated
/// SwiGLU of `n_shared_experts * moe_intermediate_size`.
///
/// `scoring_func` and `topk_method` resolve through the rule the MLX model
/// uses ([`DeepSeekV2Router::resolve`]). Two routers MLX runs are refused: a
/// `group_limited_greedy` that drops groups (full DeepSeek-V2), because the
/// shared softmax router has no per-group mask, and the corrected sigmoid
/// router (DeepSeek-VL2 27B).
pub(super) fn deepseek_v2_moe(v: &Value) -> Result<MoeConfig, String> {
    let family = "deepseek_v2";
    let f = Fields { v, family };
    if f.opt_usize("moe_layer_freq")?.unwrap_or(1) != 1 {
        return Err(format!(
            "{family} moe_layer_freq other than 1 is not supported (every layer past \
             first_k_dense_replace is MoE)"
        ));
    }
    let n_experts = f.usize("n_routed_experts")?;
    let top_k = f.usize("num_experts_per_tok")?;
    let inter = f.usize("moe_intermediate_size")?;
    check_counts(family, n_experts, top_k, inter)?;
    let router = DeepSeekV2Router::resolve(
        f.opt_str("scoring_func")?,
        f.opt_str("topk_method")?,
        f.opt_usize("n_group")?.unwrap_or(1),
        f.opt_usize("topk_group")?.unwrap_or(1),
        n_experts,
        top_k,
    )?;
    match router {
        DeepSeekV2Router::Softmax(ExpertSelection::Greedy) => {}
        DeepSeekV2Router::Softmax(ExpertSelection::GroupLimited {
            n_group,
            topk_group,
        }) => {
            return Err(format!(
                "{family} topk_method \"group_limited_greedy\" with topk_group {topk_group} < \
                 n_group {n_group} is not supported (the shared softmax router has no per-group \
                 expert mask)"
            ));
        }
        DeepSeekV2Router::CorrectedSigmoid { .. } => {
            return Err(format!(
                "{family} scoring_func \"sigmoid\" with topk_method \"noaux_tc\" is not \
                 supported on OpenXLA (the router is softmax)"
            ));
        }
    }
    let routed_scaling_factor = f.f64_or("routed_scaling_factor", 1.0)?;
    if !routed_scaling_factor.is_finite() {
        return Err(format!(
            "{family} routed_scaling_factor {routed_scaling_factor} must be finite"
        ));
    }
    let (renormalize, scale) = match TopKWeights::deepseek_v2(
        f.bool_or("norm_topk_prob", false)?,
        top_k,
        routed_scaling_factor,
    ) {
        TopKWeights::Renormalize => (true, 1.0),
        TopKWeights::Scale(factor) => (false, factor),
    };
    let n_shared = f.opt_usize("n_shared_experts")?.unwrap_or(0);
    Ok(MoeConfig {
        n_experts,
        top_k,
        intermediate: inter,
        norm_topk_prob: renormalize,
        routed_scaling_factor: scale,
        scoring: MoeScoring::Softmax,
        expert_act: ExpertAct::SwiGlu,
        shared: (n_shared > 0).then_some(SharedExpertConfig {
            intermediate: shared_width(family, n_shared, inter)?,
            gated: false,
        }),
        first_k_dense: f.opt_usize("first_k_dense_replace")?.unwrap_or(0),
        layer_mask: None,
        weight_prefix: "mlp",
        names: MoeTensorNames {
            router: Some("gate"),
            bank: ExpertBank::Stacked(SWITCH_MLP_BANK),
            shared: Some("shared_experts"),
            correction_bias: "gate.e_score_correction_bias",
            shared_layout: SharedExpertLayout::Split,
            ..MoeTensorNames::SWITCH_MLP
        },
        expert_bias: false,
        parallel_dense: false,
    })
}

/// HF's `moe_norm_min` default: the floor of the corrected router's
/// renormalization sum ([`MoeScoring::SoftmaxCorrected`]).
const ERNIE_NORM_MIN: f64 = 1e-12;

/// ERNIE-4.5-MoE (`ernie4_5_moe`): softmax gate scores; `moe_statics`'
/// correction bias ranks the experts and the uncorrected scores, renormalized,
/// weight them ([`MoeScoring::SoftmaxCorrected`]). The MoE layers are those
/// with `(i + 1) % moe_layer_interval == 0` inside
/// `[moe_layer_start_index, moe_layer_end_index]`; the shared experts are one
/// ungated SwiGLU of `moe_num_shared_experts * moe_intermediate_size`.
///
/// The reader selects the corrected router, as HF `Ernie4_5_MoeTopKRouter`
/// always does (with a zero bias when a checkpoint has none). The checkpoint
/// decides, not the config: the shipped modeling code creates `moe_statics`
/// only with `moe_use_aux_free`, but the mlx-community conversions drop the
/// bias and keep that flag. Without a bias the plain scores route, which a zero
/// bias reproduces exactly; `Config::from_json` adopts that. The renormalization floor is fixed at HF's
/// default `moe_norm_min = 1e-12`, and any other value is refused.
pub(super) fn ernie4_5_moe(v: &Value, n_layers: usize) -> Result<MoeConfig, String> {
    let f = Fields {
        v,
        family: "ernie4_5_moe",
    };
    let gate_act = f.str_or("moe_gate_act", "softmax")?;
    if gate_act != "softmax" {
        return Err(format!(
            "ernie4_5_moe moe_gate_act {gate_act:?} is not supported (the router is softmax)"
        ));
    }
    let n_experts = f.usize("moe_num_experts")?;
    let top_k = f.opt_usize("moe_k")?.unwrap_or(1);
    let inter = f
        .opt_usize("moe_intermediate_size")?
        .map_or_else(|| f.usize("intermediate_size"), Ok)?;
    check_counts("ernie4_5_moe", n_experts, top_k, inter)?;
    let start = f.opt_usize("moe_layer_start_index")?.unwrap_or(0);
    let interval = f.opt_usize("moe_layer_interval")?.unwrap_or(1);
    let end = f
        .opt_usize("moe_layer_end_index")?
        .unwrap_or(n_layers.saturating_sub(1));
    if interval == 0 {
        return Err("ernie4_5_moe moe_layer_interval must be positive".to_string());
    }
    let mask: Vec<bool> = (0..n_layers)
        .map(|i| (i + 1).is_multiple_of(interval) && i >= start && i <= end)
        .collect();
    if !mask.contains(&true) {
        return Err("ernie4_5_moe config declares no MoE layer".to_string());
    }
    // A leading-dense schedule is the `first_k_dense` prefix; anything else
    // keeps the exact per-layer mask.
    let first_moe = mask.iter().position(|&m| m).unwrap_or(0);
    let prefix = mask.iter().enumerate().all(|(i, &m)| m == (i >= first_moe));
    let n_shared = f.opt_usize("moe_num_shared_experts")?.unwrap_or(0);
    let norm_min = f.f64_or("moe_norm_min", ERNIE_NORM_MIN)?;
    if norm_min != ERNIE_NORM_MIN {
        return Err(format!(
            "ernie4_5_moe moe_norm_min {norm_min} is not supported (the corrected router \
             floors the renormalization at {ERNIE_NORM_MIN})"
        ));
    }
    Ok(MoeConfig {
        n_experts,
        top_k,
        intermediate: inter,
        // Both routers renormalize the selected scores.
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
        scoring: MoeScoring::SoftmaxCorrected,
        expert_act: ExpertAct::SwiGlu,
        shared: (n_shared > 0).then_some(SharedExpertConfig {
            intermediate: shared_width("ernie4_5_moe", n_shared, inter)?,
            gated: false,
        }),
        first_k_dense: if prefix { first_moe } else { 0 },
        layer_mask: (!prefix).then_some(mask),
        weight_prefix: "mlp",
        names: MoeTensorNames {
            router: Some("gate"),
            bank: ExpertBank::Stacked(SWITCH_MLP_BANK),
            shared: Some("shared_experts"),
            correction_bias: ERNIE_PUBLISHED_BIAS,
            shared_layout: SharedExpertLayout::Split,
            ..MoeTensorNames::SWITCH_MLP
        },
        expert_bias: false,
        parallel_dense: false,
    })
}

/// The published name of ERNIE-4.5-MoE's correction bias, which a config
/// read without its checkpoint assumes ([`adopt_ernie_correction_bias`]).
const ERNIE_PUBLISHED_BIAS: &str = moe_router::ERNIE_CORRECTION_BIAS_NAMES[1];

/// The router fields GraniteMoE and GraniteMoeHybrid share: `(n_experts,
/// top_k, intermediate)` from `num_local_experts`, `num_experts_per_tok` and
/// `intermediate_size`, checked by [`check_counts`]. Both route with the
/// renormalized softmax top-k.
pub(super) fn granite_router(f: &Fields) -> Result<(usize, usize, usize), String> {
    let n_experts = f.usize("num_local_experts")?;
    let top_k = f.usize("num_experts_per_tok")?;
    let inter = f.usize("intermediate_size")?;
    check_counts(f.family, n_experts, top_k, inter)?;
    Ok((n_experts, top_k, inter))
}

/// GraniteMoE (`granitemoe`): the top `num_experts_per_tok` router logits,
/// softmaxed among themselves. That is the softmax over all experts
/// renormalized over the selected ones, which the softmax router emits with
/// `norm_topk_prob`. No shared expert. The bank is the original release's fused
/// `input_linear` / `output_linear` pair until [`adopt_granitemoe_bank`] finds
/// the stacked `switch_mlp` layout of an `mlx_lm.convert` export in the
/// checkpoint.
pub(super) fn granitemoe(v: &Value) -> Result<MoeConfig, String> {
    let f = Fields {
        v,
        family: "granitemoe",
    };
    let (n_experts, top_k, inter) = granite_router(&f)?;
    if inter.checked_mul(2).is_none() {
        return Err(format!(
            "granitemoe intermediate_size {inter} overflows the fused gate/up bank"
        ));
    }
    Ok(MoeConfig {
        n_experts,
        top_k,
        intermediate: inter,
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
        scoring: MoeScoring::Softmax,
        expert_act: ExpertAct::SwiGlu,
        shared: None,
        first_k_dense: 0,
        layer_mask: None,
        weight_prefix: "block_sparse_moe",
        names: MoeTensorNames {
            router: Some("router.layer"),
            bank: ExpertBank::FusedGateUp {
                gate_up: GRANITEMOE_GATE_UP,
                down: GRANITEMOE_DOWN,
            },
            shared: None,
            correction_bias: "gate.e_score_correction_bias",
            shared_layout: SharedExpertLayout::Split,
            ..MoeTensorNames::SWITCH_MLP
        },
        expert_bias: false,
        parallel_dense: false,
    })
}

/// Adopt the GraniteMoE checkpoint's expert bank layout
/// ([`mlxcel_model_spec::fused_gate_up::granitemoe_bank`], shared with the MLX
/// loader): the stacked `switch_mlp` bank when every layer ships it, the fused
/// gate/up bank when every layer ships that. A checkpoint with a layer that
/// has neither, or with a mix, is refused by name. No-op for any other config,
/// and for a directory without weights.
pub(super) fn adopt_granitemoe_bank(
    config: &mut Config,
    model_dir: &std::path::Path,
) -> Result<(), String> {
    let (n_layers, scheme) = (config.n_layers, config.weight_scheme);
    let Some(moe) = config.moe.as_mut() else {
        return Ok(());
    };
    if !matches!(moe.names.bank, ExpertBank::FusedGateUp { .. }) {
        return Ok(());
    }
    let Some(probe) = super::quant_plan::HeaderProbe::open(model_dir, scheme)? else {
        return Ok(());
    };
    let experts = Some(moe.n_experts);
    let mut adopted: Option<GraniteMoeBank> = None;
    for li in 0..n_layers {
        let prefix = format!("model.layers.{li}.{}", moe.weight_prefix);
        let bank = probe.apply(experts, |has| granitemoe_bank(&prefix, has))?;
        let bank = bank.ok_or_else(|| {
            format!(
                "{}: GraniteMoE layer {li} ships neither the \
                 `{prefix}.{GRANITEMOE_SWITCH_MLP}.{{gate,up,down}}_proj.weight` bank nor \
                 `{prefix}.{GRANITEMOE_GATE_UP}.weight`",
                model_dir.display()
            )
        })?;
        let down = format!("{prefix}.{GRANITEMOE_DOWN}.weight");
        if bank == GraniteMoeBank::FusedGateUp && !probe.has(&down, None)? {
            return Err(format!(
                "{}: GraniteMoE layer {li} ships `{prefix}.{GRANITEMOE_GATE_UP}.weight` \
                 without its `{down}`",
                model_dir.display()
            ));
        }
        if adopted.is_some_and(|first| first != bank) {
            return Err(format!(
                "{}: GraniteMoE layers mix the fused {GRANITEMOE_GATE_UP} and the stacked \
                 {GRANITEMOE_SWITCH_MLP} expert banks; expected one layout for every layer",
                model_dir.display()
            ));
        }
        adopted = Some(bank);
    }
    if adopted == Some(GraniteMoeBank::SwitchMlp) {
        moe.names.bank = ExpertBank::Stacked(GRANITEMOE_SWITCH_MLP);
    }
    Ok(())
}

/// Refuse a quantized config whose expert bank is read as the fused gate/up
/// tensor, which cannot be split into gate and up once packed. Runs once the
/// bank layout is final, so for a model directory after
/// [`adopt_granitemoe_bank`].
pub(super) fn refuse_quantized_fused_bank(config: &Config) -> Result<(), String> {
    match config.moe.as_ref().map(|moe| moe.names.bank) {
        Some(ExpertBank::FusedGateUp { gate_up, .. }) if config.quantization.is_some() => {
            Err(format!(
                "granitemoe: a quantized checkpoint is supported only as an mlx_lm.convert \
                 export, whose stacked {GRANITEMOE_SWITCH_MLP} expert bank was not found; a \
                 quantized fused {gate_up} gate/up bank cannot be split into gate and up"
            ))
        }
        _ => Ok(()),
    }
}

/// Adopt the ERNIE-4.5-MoE checkpoint's router: the corrected router when
/// every MoE layer ships its bias, the plain softmax router when none does (the
/// MLX loader then uses a zero bias, which selects and weights exactly as the
/// plain router). [`moe_router::ernie_correction_bias`] is the rule both
/// backends share: it names the bias tensors and refuses a checkpoint with the
/// bias on some MoE layers only. No-op for any other config, and for a
/// directory without weights.
pub(super) fn adopt_ernie_correction_bias(
    config: &mut Config,
    model_dir: &std::path::Path,
) -> Result<(), String> {
    let (n_layers, scheme) = (config.n_layers, config.weight_scheme);
    let Some(moe) = config.moe.as_mut() else {
        return Ok(());
    };
    if moe.scoring != MoeScoring::SoftmaxCorrected {
        return Ok(());
    }
    let Some(probe) = super::quant_plan::HeaderProbe::open(model_dir, scheme)? else {
        return Ok(());
    };
    let moe_layers: Vec<usize> = (0..n_layers)
        .filter(|&li| {
            moe.layer_mask
                .as_ref()
                .and_then(|mask| mask.get(li).copied())
                .unwrap_or(li >= moe.first_k_dense)
        })
        .collect();
    let bias = probe
        .apply(None, |has| {
            moe_router::ernie_correction_bias(moe_layers.iter().copied(), has)
        })?
        .map_err(|e| format!("{}: {e}", model_dir.display()))?;
    let Some(bias) = bias else {
        moe.scoring = MoeScoring::Softmax;
        return Ok(());
    };
    for li in moe_layers {
        let name = format!("model.layers.{li}.mlp.{bias}");
        let shape = probe
            .tensor(&name, None)?
            .map_or_else(Vec::new, |(_, (_, shape))| shape);
        if shape != [moe.n_experts] && shape != [1, moe.n_experts] {
            return Err(format!(
                "{}: {name} has shape {shape:?}; expected [{e}] or [1, {e}]",
                model_dir.display(),
                e = moe.n_experts
            ));
        }
    }
    moe.names.correction_bias = bias;
    Ok(())
}

/// gpt-oss (`gpt_oss`, issue #4198): the top `num_experts_per_tok` biased
/// router logits softmaxed among themselves, which is the softmax router with
/// `norm_topk_prob`, as for GraniteMoE. The experts are the clamped SwiGLU of
/// [`mlxcel_model_spec::gpt_oss`] with `swiglu_limit` (default 7.0), and the
/// router and every expert projection carry a bias. No shared expert, every
/// layer MoE. The MLX conversion keeps the stacked bank under `mlp.experts`
/// and the router under `mlp.router`.
pub(super) fn gpt_oss(v: &Value) -> Result<MoeConfig, String> {
    use mlxcel_model_spec::gpt_oss::{DEFAULT_SWIGLU_LIMIT, EXPERTS, ROUTER, SWIGLU_ALPHA};
    let f = Fields {
        v,
        family: "gpt_oss",
    };
    let n_experts = f.usize("num_local_experts")?;
    // Released configs carry both names; HF reads `num_experts_per_tok`.
    let top_k = match f.opt_usize("num_experts_per_tok")? {
        Some(k) => k,
        None => f.usize("experts_per_token")?,
    };
    let inter = f.usize("intermediate_size")?;
    check_counts("gpt_oss", n_experts, top_k, inter)?;
    let limit = f.f64_or("swiglu_limit", f64::from(DEFAULT_SWIGLU_LIMIT))?;
    // Checked as the f32 the graph embeds, so a huge f64 cannot become inf and
    // a tiny one cannot underflow to 0 (which would zero every expert).
    let limit_f32 = limit as f32;
    if !(limit_f32.is_finite() && limit_f32 > 0.0) {
        return Err(format!(
            "gpt_oss swiglu_limit {limit} must be a positive finite number"
        ));
    }
    Ok(MoeConfig {
        n_experts,
        top_k,
        intermediate: inter,
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
        scoring: MoeScoring::Softmax,
        expert_act: ExpertAct::ClampedSwiGlu {
            limit: limit_f32,
            alpha: SWIGLU_ALPHA,
        },
        shared: None,
        first_k_dense: 0,
        layer_mask: None,
        weight_prefix: "mlp",
        names: MoeTensorNames {
            router: Some(ROUTER),
            bank: ExpertBank::Stacked(EXPERTS),
            shared: None,
            correction_bias: "gate.e_score_correction_bias",
            shared_layout: SharedExpertLayout::Split,
            ..MoeTensorNames::SWITCH_MLP
        },
        expert_bias: true,
        parallel_dense: false,
    })
}

/// Gemma 4 26B-A4B (`enable_moe_block`, issue #4233): every layer keeps its
/// dense GeGLU MLP and adds a routed GeGLU bank beside it
/// ([`MoeConfig::parallel_dense`]). The router picks the top
/// `top_k_experts` raw logits of `proj(rms_norm(x) * scale * hidden^-0.5)`
/// and weights them by their softmax times `per_expert_scale`
/// ([`MoeScoring::TopKSoftmax`]). The field reading and tensor names are
/// [`mlxcel_model_spec::gemma4_moe`], the copy the MLX model reads; `None`
/// for a dense Gemma 4.
pub(super) fn gemma4_parallel_moe(text_config: &Value) -> Result<Option<MoeConfig>, String> {
    let Some(facts) = gemma4_moe::Gemma4Moe::from_text_config(text_config)? else {
        return Ok(None);
    };
    check_counts(
        "Gemma 4",
        facts.num_experts,
        facts.top_k_experts,
        facts.moe_intermediate_size,
    )?;
    Ok(Some(MoeConfig {
        n_experts: facts.num_experts,
        top_k: facts.top_k_experts,
        intermediate: facts.moe_intermediate_size,
        // The softmax over the picks already sums to one.
        norm_topk_prob: false,
        routed_scaling_factor: 1.0,
        scoring: MoeScoring::TopKSoftmax {
            scaled_input: true,
            per_expert_scale: true,
        },
        expert_act: ExpertAct::GeGlu,
        shared: None,
        first_k_dense: 0,
        layer_mask: None,
        // The router and the bank sit directly under the layer prefix.
        weight_prefix: "",
        names: MoeTensorNames {
            router: Some(gemma4_moe::ROUTER_PROJ),
            bank: ExpertBank::Stacked(gemma4_moe::EXPERT_BANK),
            router_input_scale: gemma4_moe::ROUTER_SCALE,
            per_expert_scale: gemma4_moe::ROUTER_PER_EXPERT_SCALE,
            parallel_norms: [
                gemma4_moe::POST_FEEDFORWARD_LAYERNORM_1,
                gemma4_moe::PRE_FEEDFORWARD_LAYERNORM_2,
                gemma4_moe::POST_FEEDFORWARD_LAYERNORM_2,
            ],
            ..MoeTensorNames::SWITCH_MLP
        },
        expert_bias: false,
        parallel_dense: true,
    }))
}

/// gpt-oss's attention schedule in the emitter's terms.
pub(super) struct GptOssAttention {
    pub(super) sliding_window: Option<usize>,
    pub(super) sliding_pattern: usize,
    /// One row per layer for a schedule the period-2 pattern cannot express.
    pub(super) table: Option<Vec<LayerAttn>>,
}

/// gpt-oss's attention schedule (issue #4198) from its `layer_types` kinds
/// ([`mlxcel_model_spec::gpt_oss::layer_types`]). The released alternation
/// (even layers sliding, odd layers full) is the period-2 schedule and an
/// all-full list needs no window. Any other schedule is stored as a
/// per-layer attention table whose rows differ only in their kind: every layer
/// keeps the global `[n_kv, head_dim]` shape and RoPE table.
pub(super) fn gpt_oss_attention_schedule(
    v: &Value,
    n_layers: usize,
    n_kv: usize,
    head_dim: usize,
) -> Result<GptOssAttention, String> {
    use mlxcel_model_spec::gpt_oss::{AttentionKind, layer_types};
    let declared: Option<Vec<&str>> = match v.get("layer_types").filter(|x| !x.is_null()) {
        None => None,
        Some(list) => Some(
            list.as_array()
                .ok_or("gpt_oss `layer_types` must be an array of strings")?
                .iter()
                .map(|x| {
                    x.as_str()
                        .ok_or("gpt_oss `layer_types` must be an array of strings")
                })
                .collect::<Result<_, _>>()?,
        ),
    };
    let kinds = layer_types(declared.as_deref(), n_layers)?;
    if kinds.iter().all(|&k| k == AttentionKind::Full) {
        return Ok(GptOssAttention {
            sliding_window: None,
            sliding_pattern: 2,
            table: None,
        });
    }
    let alternating = kinds
        .iter()
        .enumerate()
        .all(|(i, &k)| (k == AttentionKind::Full) == (i + 1).is_multiple_of(2));
    let window = Fields {
        v,
        family: "gpt_oss",
    }
    .usize("sliding_window")?;
    mlxcel_core::cache::cache_window("gpt-oss", window, true)?;
    let row = |kind: AttentionKind| {
        let sliding = kind == AttentionKind::Sliding;
        LayerAttn {
            kind: if sliding {
                AttnKind::Sliding
            } else {
                AttnKind::Full
            },
            window: sliding.then_some(window),
            head_dim,
            n_kv,
            k_eq_v: false,
            rope: Some(RopeTableId::Global),
            rotary_width: head_dim,
            kv_source: None,
        }
    };
    Ok(GptOssAttention {
        sliding_window: Some(window),
        sliding_pattern: 2,
        table: (!alternating).then(|| kinds.iter().map(|&kind| row(kind)).collect()),
    })
}

/// Llama 4 (`llama4_text`, issue #4201): `Llama4TextMoe`. The router picks
/// the top `num_experts_per_tok` raw logits, and each pick's
/// `sigmoid(logit)` scales that expert's input, not its output
/// ([`MoeScoring::SigmoidInputScaled`]); an ungated shared SwiGLU of the same
/// `intermediate_size` is added. The MoE layers are `moe_layers`, else every
/// `interleave_moe_layer_step`-th layer ([`mlxcel_model_spec::llama4`]); the
/// other layers are dense `feed_forward` MLPs of `intermediate_size_mlp`.
pub(super) fn llama4(v: &Value, n_layers: usize) -> Result<MoeConfig, String> {
    use mlxcel_model_spec::llama4::{EXPERTS, FEED_FORWARD, ROUTER, SHARED_EXPERT, moe_layer_mask};
    let f = Fields {
        v,
        family: "llama4",
    };
    let n_experts = f.usize("num_local_experts")?;
    let top_k = f.opt_usize("num_experts_per_tok")?.unwrap_or(1);
    let inter = f.usize("intermediate_size")?;
    check_counts("llama4", n_experts, top_k, inter)?;
    let step = f.opt_usize("interleave_moe_layer_step")?.unwrap_or(1);
    let declared = match v.get("moe_layers").filter(|x| !x.is_null()) {
        None => None,
        Some(list) => Some(
            list.as_array()
                .ok_or("llama4 `moe_layers` must be an integer array")?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .ok_or("llama4 `moe_layers` must hold non-negative integers")
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),
    };
    let mask = moe_layer_mask(declared.as_deref(), step, n_layers)?;
    Ok(MoeConfig {
        n_experts,
        top_k,
        intermediate: inter,
        norm_topk_prob: false,
        routed_scaling_factor: 1.0,
        scoring: MoeScoring::SigmoidInputScaled,
        expert_act: ExpertAct::SwiGlu,
        shared: Some(SharedExpertConfig {
            intermediate: inter,
            gated: false,
        }),
        first_k_dense: 0,
        layer_mask: Some(mask),
        weight_prefix: FEED_FORWARD,
        names: MoeTensorNames {
            router: Some(ROUTER),
            bank: ExpertBank::Stacked(EXPERTS),
            shared: Some(SHARED_EXPERT),
            ..MoeTensorNames::SWITCH_MLP
        },
        expert_bias: false,
        parallel_dense: false,
    })
}
