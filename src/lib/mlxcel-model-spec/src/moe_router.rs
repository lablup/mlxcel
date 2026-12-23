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

//! MoE router facts the MLX models and the OpenXLA emitter must agree on
//! (issue #4245): how the scores of the selected experts become combine
//! weights, and where a checkpoint keeps ERNIE-4.5-MoE's correction bias.
//!
//! - [`TopKWeights`]: DeepSeek-V2's renormalize-or-scale rule.
//! - [`SIGMOID_RENORM_EPS`] and [`LFM2_MOE_RENORM_EPS`]: what the
//!   sigmoid-routed families add to the sum they renormalize by.
//! - [`ernie_correction_bias`]: ERNIE-4.5-MoE's bias names and the
//!   all-or-none rule over the MoE layers.

/// What the DeepSeek-V3 router adds to the sum of the selected scores before
/// dividing by it (`topk_weight.sum() + 1e-20`). GLM-4.5, GLM-4.7-Flash,
/// dots.llm1, Nemotron-H and Kimi-Linear follow it.
pub const SIGMOID_RENORM_EPS: f32 = 1e-20;

/// What LFM2-MoE adds to that sum: `Lfm2MoeSparseMoeBlock` in transformers
/// (the LFM2-8B-A1B repository ships no modeling code of its own) and mlx-lm
/// `lfm2_moe.py` both divide by `sum + 1e-6`.
pub const LFM2_MOE_RENORM_EPS: f32 = 1e-6;

/// How a softmax router turns the scores of its picks into combine weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TopKWeights {
    /// Divide each pick by the sum of the picks.
    Renormalize,
    /// Multiply each pick by the routed scaling factor.
    Scale(f64),
}

impl TopKWeights {
    /// The DeepSeek-V2 rule. `MoEGate.forward` in the `modeling_deepseek.py`
    /// that DeepSeek-V2 and V2-Lite ship:
    ///
    /// ```python
    /// if self.top_k > 1 and self.norm_topk_prob:
    ///     denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
    ///     topk_weight = topk_weight / denominator
    /// else:
    ///     topk_weight = topk_weight * self.routed_scaling_factor
    /// ```
    ///
    /// The two are exclusive, unlike DeepSeek-V3, which renormalizes and then
    /// scales. transformers and mlx-lm always scale and never read
    /// `norm_topk_prob`; the shipped code wins. The `1e-20` is left out: the
    /// `top_k` largest of `n` softmax scores sum to at least `top_k / n`, so
    /// adding it changes no f32 sum.
    #[must_use]
    pub fn deepseek_v2(norm_topk_prob: bool, top_k: usize, routed_scaling_factor: f64) -> Self {
        if norm_topk_prob && top_k > 1 {
            Self::Renormalize
        } else {
            Self::Scale(routed_scaling_factor)
        }
    }
}

/// How a DeepSeek-V2 softmax router selects its `top_k` experts.
///
/// The shipped `modeling_deepseek.py` `MoEGate` reads `topk_method`:
/// `greedy` takes the global top-k, `group_limited_greedy` keeps the best
/// `topk_group` groups (ranked by each group's **highest** softmax score),
/// zeroes the other groups, and then takes the top-k. transformers and
/// mlx-lm follow the same rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertSelection {
    /// Global top-k over the softmax scores.
    Greedy,
    /// Keep the best `topk_group` of `n_group` groups, ranked by maximum
    /// score, and take the top-k inside them.
    GroupLimited { n_group: usize, topk_group: usize },
}

impl ExpertSelection {
    /// Resolve the DeepSeek-V2 router from the checkpoint's `topk_method`,
    /// `n_group` and `topk_group` (absent or null means `greedy`, 1, 1).
    ///
    /// `group_limited_greedy` with `topk_group >= n_group` keeps every group
    /// and is therefore `Greedy`. `topk_group == 0`, a group count that does
    /// not divide `n_experts`, or kept groups holding fewer than `top_k`
    /// experts are errors naming the field.
    ///
    /// # Errors
    /// When the method is unknown, or the group counts cannot yield a
    /// well-defined mask.
    pub fn deepseek_v2(
        topk_method: &str,
        n_group: usize,
        topk_group: usize,
        n_experts: usize,
        top_k: usize,
    ) -> Result<Self, String> {
        match topk_method {
            "greedy" => Ok(Self::Greedy),
            "group_limited_greedy" if topk_group >= n_group => Ok(Self::Greedy),
            "group_limited_greedy" => {
                if topk_group == 0 {
                    return Err("topk_group must be at least 1".to_string());
                }
                if n_group == 0 || !n_experts.is_multiple_of(n_group) {
                    return Err(format!(
                        "n_group {n_group} must divide n_routed_experts {n_experts}"
                    ));
                }
                if topk_group * (n_experts / n_group) < top_k {
                    return Err(format!(
                        "topk_group {topk_group} keeps {} experts, fewer than top_k {top_k}",
                        topk_group * (n_experts / n_group)
                    ));
                }
                Ok(Self::GroupLimited {
                    n_group,
                    topk_group,
                })
            }
            other => Err(format!(
                "topk_method {other:?} is not supported (greedy or group_limited_greedy)"
            )),
        }
    }

    /// The `(n_group, topk_group)` pair as the router kernels take it, or
    /// `None` for [`Greedy`](Self::Greedy). Called at load so an oversized
    /// count fails there instead of at the first forward pass.
    ///
    /// # Errors
    /// When a count does not fit `i32`.
    pub fn group_mask_i32(self) -> Result<Option<(i32, i32)>, String> {
        match self {
            Self::Greedy => Ok(None),
            Self::GroupLimited {
                n_group,
                topk_group,
            } => Ok(Some((
                i32::try_from(n_group).map_err(|_| format!("n_group {n_group} exceeds i32"))?,
                i32::try_from(topk_group)
                    .map_err(|_| format!("topk_group {topk_group} exceeds i32"))?,
            ))),
        }
    }
}

/// The names ERNIE-4.5-MoE's correction bias has under a layer's `mlp`
/// prefix, in the order they are looked up: a conversion that flattened
/// `moe_statics` first, then the published name.
pub const ERNIE_CORRECTION_BIAS_NAMES: [&str; 2] = [
    "e_score_correction_bias",
    "moe_statics.e_score_correction_bias",
];

/// The [`ERNIE_CORRECTION_BIAS_NAMES`] entry the MoE block at `mlp_prefix`
/// (for example `model.layers.3.mlp`) ships, from the tensor names `has`
/// reports.
#[must_use]
pub fn ernie_correction_bias_name(
    mlp_prefix: &str,
    has: impl Fn(&str) -> bool,
) -> Option<&'static str> {
    ERNIE_CORRECTION_BIAS_NAMES
        .into_iter()
        .find(|name| has(&format!("{mlp_prefix}.{name}")))
}

/// Which name ERNIE-4.5-MoE's correction bias has in a checkpoint: `Some`
/// when every one of `moe_layers` ships it, `None` when none does.
///
/// The bias ranks the experts and never weights them. The shipped
/// `modeling_ernie4_5_moe.py` declares `moe_statics` on every MoE layer or on
/// none (`moe_use_aux_free`), and transformers declares it on every one. The
/// mlx-community conversions drop it, and those route on the plain scores, as
/// a zero bias does.
///
/// # Errors
/// When only some layers ship the bias, or the layers disagree on its name:
/// such a checkpoint is damaged, and routing the rest of its layers on a zero
/// bias would select other experts without a sign of it.
pub fn ernie_correction_bias(
    moe_layers: impl IntoIterator<Item = usize>,
    has: impl Fn(&str) -> bool,
) -> Result<Option<&'static str>, String> {
    let names: Vec<(usize, Option<&'static str>)> = moe_layers
        .into_iter()
        .map(|li| {
            let prefix = format!("model.layers.{li}.mlp");
            (li, ernie_correction_bias_name(&prefix, &has))
        })
        .collect();
    let with_bias = names.iter().filter(|(_, name)| name.is_some()).count();
    if with_bias == 0 {
        return Ok(None);
    }
    if with_bias != names.len() {
        return Err(format!(
            "ERNIE-4.5-MoE checkpoint ships e_score_correction_bias on {with_bias} of its {} MoE \
             layers; expected all or none",
            names.len()
        ));
    }
    let (_, first) = names[0];
    if let Some((li, other)) = names.iter().find(|(_, name)| *name != first) {
        return Err(format!(
            "ERNIE-4.5-MoE checkpoint names its correction bias {:?} on layer {} and {:?} on \
             layer {li}; expected one name",
            first.unwrap_or_default(),
            names[0].0,
            other.unwrap_or_default()
        ));
    }
    Ok(first)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `MoEGate.forward` in DeepSeek-V2-Lite's `modeling_deepseek.py`: the
    /// picks are renormalized or scaled, never both, and a single pick is
    /// scaled.
    #[test]
    fn deepseek_v2_renormalizes_or_scales() {
        assert_eq!(
            TopKWeights::deepseek_v2(true, 6, 16.0),
            TopKWeights::Renormalize
        );
        assert_eq!(
            TopKWeights::deepseek_v2(false, 6, 16.0),
            TopKWeights::Scale(16.0)
        );
        assert_eq!(
            TopKWeights::deepseek_v2(true, 1, 16.0),
            TopKWeights::Scale(16.0)
        );
    }

    #[test]
    fn deepseek_v2_selection_resolves_greedy_and_group_limited() {
        assert_eq!(
            ExpertSelection::deepseek_v2("greedy", 1, 1, 64, 6),
            Ok(ExpertSelection::Greedy)
        );
        assert_eq!(
            ExpertSelection::deepseek_v2("group_limited_greedy", 8, 8, 64, 6),
            Ok(ExpertSelection::Greedy),
            "keeping every group is greedy"
        );
        assert_eq!(
            ExpertSelection::deepseek_v2("group_limited_greedy", 8, 3, 64, 6),
            Ok(ExpertSelection::GroupLimited {
                n_group: 8,
                topk_group: 3
            })
        );
    }

    #[test]
    fn deepseek_v2_selection_refuses_bad_group_counts() {
        for (n_group, topk_group, n_experts, top_k, needle) in [
            (8, 0, 64, 6, "topk_group"),
            (5, 2, 64, 3, "n_group"),
            (8, 1, 16, 6, "top_k"),
        ] {
            let err = ExpertSelection::deepseek_v2(
                "group_limited_greedy",
                n_group,
                topk_group,
                n_experts,
                top_k,
            )
            .unwrap_err();
            assert!(err.contains(needle), "{n_group}/{topk_group}: {err}");
        }
        let err = ExpertSelection::deepseek_v2("noaux_tc", 8, 3, 64, 6).unwrap_err();
        assert!(err.contains("noaux_tc"), "{err}");
    }

    #[test]
    fn ernie_bias_is_on_every_moe_layer_or_on_none() {
        let probe = |names: &[&str]| ernie_correction_bias(1..3, |name| names.contains(&name));
        let published = "moe_statics.e_score_correction_bias";
        let (l1, l2) = (
            "model.layers.1.mlp.moe_statics.e_score_correction_bias",
            "model.layers.2.mlp.moe_statics.e_score_correction_bias",
        );
        assert_eq!(probe(&[l1, l2]), Ok(Some(published)));
        assert_eq!(probe(&["model.embed_tokens.weight"]), Ok(None));
        let err = probe(&[l2]).unwrap_err();
        assert!(err.contains("on 1 of its 2 MoE layers"), "{err}");

        let (f1, f2) = (
            "model.layers.1.mlp.e_score_correction_bias",
            "model.layers.2.mlp.e_score_correction_bias",
        );
        assert_eq!(probe(&[f1, f2]), Ok(Some("e_score_correction_bias")));
        assert_eq!(
            probe(&[f1, f2, l1, l2]),
            Ok(Some("e_score_correction_bias")),
            "the flattened name wins"
        );
        let err = probe(&[f1, l2]).unwrap_err();
        assert!(err.contains("expected one name"), "{err}");
    }
}
