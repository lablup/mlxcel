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
//! (issue #4245): which experts a router may pick, how the scores of the
//! selected experts become combine weights, and where a checkpoint keeps
//! ERNIE-4.5-MoE's correction bias.
//!
//! - [`DeepSeekV2Router`]: which router a DeepSeek-V2 decoder declares, from
//!   `scoring_func` and `topk_method`.
//! - [`ExpertSelection`]: DeepSeek-V2's plain or group-limited top-k.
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

/// Which experts a softmax router's top-k may pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertSelection {
    /// The `top_k` best scores over all experts.
    Greedy,
    /// The `top_k` best scores within the `topk_group` best of `n_group`
    /// equal expert groups, where a group ranks by its largest score.
    GroupLimited { n_group: usize, topk_group: usize },
}

impl ExpertSelection {
    /// The DeepSeek-V2 rule (issue #4302). `MoEGate.forward` in the
    /// `modeling_deepseek.py` that DeepSeek-V2 and V2.5-1210 ship:
    ///
    /// ```python
    /// if self.topk_method == "greedy":
    ///     topk_weight, topk_idx = torch.topk(scores, k=self.top_k, ...)
    /// elif self.topk_method == "group_limited_greedy":
    ///     group_scores = scores.view(bsz * seq_len, self.n_group, -1).max(dim=-1).values
    ///     group_idx = torch.topk(group_scores, k=self.topk_group, ...)[1]
    ///     ...
    ///     tmp_scores = scores.masked_fill(~score_mask.bool(), 0.0)
    ///     topk_weight, topk_idx = torch.topk(tmp_scores, k=self.top_k, ...)
    /// ```
    ///
    /// DeepSeek-V3 ranks a group by the sum of its two largest scores
    /// instead. A limit that keeps every group is `Greedy`.
    ///
    /// # Errors
    /// When `topk_method` is neither `greedy` nor `group_limited_greedy`, or a
    /// group limit has a `topk_group` of 0, an `n_group` that does not divide
    /// `n_experts`, or fewer than `top_k` experts in the groups it keeps.
    pub fn deepseek_v2(
        topk_method: &str,
        n_group: usize,
        topk_group: usize,
        n_experts: usize,
        top_k: usize,
    ) -> Result<Self, String> {
        match topk_method {
            "greedy" => return Ok(Self::Greedy),
            "group_limited_greedy" if topk_group >= n_group => return Ok(Self::Greedy),
            "group_limited_greedy" => {}
            other => {
                return Err(format!(
                    "deepseek_v2 topk_method {other:?} is not supported (the router is the \
                     softmax greedy or group_limited_greedy top-k)"
                ));
            }
        }
        if topk_group == 0 {
            return Err("deepseek_v2 topk_group must be at least 1".to_string());
        }
        check_deepseek_v2_groups(n_group, topk_group, n_experts, top_k)?;
        Ok(Self::GroupLimited {
            n_group,
            topk_group,
        })
    }
}

/// `n_group` equal groups of `n_experts`, with at least `top_k` experts in
/// `topk_group` of them. Callers pass a positive `n_group`.
fn check_deepseek_v2_groups(
    n_group: usize,
    topk_group: usize,
    n_experts: usize,
    top_k: usize,
) -> Result<(), String> {
    if !n_experts.is_multiple_of(n_group) {
        return Err(format!(
            "deepseek_v2 n_group {n_group} does not divide n_routed_experts {n_experts}"
        ));
    }
    let kept = topk_group * (n_experts / n_group);
    if kept < top_k {
        return Err(format!(
            "deepseek_v2 topk_group {topk_group} of n_group {n_group} keeps {kept} experts, \
             fewer than num_experts_per_tok {top_k}"
        ));
    }
    Ok(())
}

/// The router the MoE layers of a DeepSeek-V2 decoder declare (issue #4303).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepSeekV2Router {
    /// Softmax scores, picked by [`ExpertSelection`] and weighted by
    /// [`TopKWeights::deepseek_v2`].
    Softmax(ExpertSelection),
    /// The DeepSeek-V3 router, which DeepSeek-VL2 27B declares: sigmoid
    /// scores plus `gate.e_score_correction_bias` pick the experts within the
    /// `topk_group` of `n_group` groups with the largest top-two sum, and the
    /// uncorrected scores weight them, renormalized (`norm_topk_prob`) and
    /// then scaled (`routed_scaling_factor`).
    CorrectedSigmoid { n_group: usize, topk_group: usize },
}

impl DeepSeekV2Router {
    /// The router `scoring_func` and `topk_method` name together. An absent
    /// `scoring_func` is `softmax` (DeepSeek-VL2-Small and Tiny omit it) and
    /// an absent `topk_method` is `greedy`.
    ///
    /// `MoEGate.forward` in DeepSeek-VL2's `modeling_deepseek.py` would also
    /// run the other pairs, but none of the three published configs declares one.
    ///
    /// # Errors
    /// When the pair is neither `softmax` with `greedy` or
    /// `group_limited_greedy` nor `sigmoid` with `noaux_tc`, or its groups do
    /// not hold: see [`ExpertSelection::deepseek_v2`] for softmax. The
    /// sigmoid router needs `0 < topk_group <= n_group`, an `n_group` that
    /// divides `n_experts`, two experts per group when it drops groups, and
    /// `top_k` experts in the groups it keeps.
    pub fn resolve(
        scoring_func: Option<&str>,
        topk_method: Option<&str>,
        n_group: usize,
        topk_group: usize,
        n_experts: usize,
        top_k: usize,
    ) -> Result<Self, String> {
        let scoring_func = scoring_func.unwrap_or("softmax");
        let topk_method = topk_method.unwrap_or("greedy");
        match (scoring_func, topk_method) {
            ("softmax", "greedy" | "group_limited_greedy") => {
                ExpertSelection::deepseek_v2(topk_method, n_group, topk_group, n_experts, top_k)
                    .map(Self::Softmax)
            }
            ("sigmoid", "noaux_tc") => {
                if !(1..=n_group).contains(&topk_group) {
                    return Err(format!(
                        "deepseek_v2 topk_group {topk_group} must be between 1 and n_group \
                         {n_group}"
                    ));
                }
                check_deepseek_v2_groups(n_group, topk_group, n_experts, top_k)?;
                if topk_group < n_group && n_experts / n_group < 2 {
                    return Err(format!(
                        "deepseek_v2 noaux_tc ranks a group by its two best experts; n_group \
                         {n_group} leaves {} of the {n_experts} experts in each",
                        n_experts / n_group
                    ));
                }
                Ok(Self::CorrectedSigmoid {
                    n_group,
                    topk_group,
                })
            }
            _ => Err(format!(
                "deepseek_v2 scoring_func {scoring_func:?} with topk_method {topk_method:?} is \
                 not supported (softmax goes with greedy or group_limited_greedy, sigmoid with \
                 noaux_tc)"
            )),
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

    /// The published full-size V2 routing (`n_group` 8, `topk_group` 3, 160
    /// experts, 6 per token), and the limits that keep every group.
    #[test]
    fn deepseek_v2_selection_follows_topk_method() {
        let select = ExpertSelection::deepseek_v2;
        assert_eq!(select("greedy", 1, 1, 64, 6), Ok(ExpertSelection::Greedy));
        assert_eq!(
            select("greedy", 8, 3, 160, 6),
            Ok(ExpertSelection::Greedy),
            "greedy ignores the groups"
        );
        assert_eq!(
            select("group_limited_greedy", 8, 3, 160, 6),
            Ok(ExpertSelection::GroupLimited {
                n_group: 8,
                topk_group: 3
            })
        );
        for topk_group in [8, 9] {
            assert_eq!(
                select("group_limited_greedy", 8, topk_group, 160, 6),
                Ok(ExpertSelection::Greedy)
            );
        }
    }

    #[test]
    fn deepseek_v2_selection_errors_name_the_field() {
        for (method, n_group, topk_group, n_experts, top_k, needle) in [
            ("group_limited_greedy", 8, 0, 160, 6, "topk_group"),
            ("group_limited_greedy", 7, 3, 160, 6, "n_group 7"),
            (
                "group_limited_greedy",
                80,
                2,
                160,
                6,
                "num_experts_per_tok 6",
            ),
            ("noaux_tc", 1, 1, 64, 6, "noaux_tc"),
        ] {
            let err = ExpertSelection::deepseek_v2(method, n_group, topk_group, n_experts, top_k)
                .unwrap_err();
            assert!(err.contains(needle), "{needle}: {err}");
        }
    }

    /// The routers of the published configs, then the pairs none declares.
    #[test]
    fn deepseek_v2_router_follows_scoring_func_and_topk_method() {
        let resolve = |scoring, method| DeepSeekV2Router::resolve(scoring, method, 8, 3, 160, 6);
        let greedy = Ok(DeepSeekV2Router::Softmax(ExpertSelection::Greedy));
        assert_eq!(resolve(None, None), greedy);
        assert_eq!(resolve(None, Some("greedy")), greedy);
        assert_eq!(resolve(Some("softmax"), Some("greedy")), greedy);
        assert_eq!(
            resolve(Some("softmax"), Some("group_limited_greedy")),
            Ok(DeepSeekV2Router::Softmax(ExpertSelection::GroupLimited {
                n_group: 8,
                topk_group: 3
            }))
        );
        // DeepSeek-VL2 27B, then DeepSeek-V3's groups.
        for (n_group, topk_group, n_experts, top_k) in [(1, 1, 72, 6), (8, 4, 256, 8)] {
            assert_eq!(
                DeepSeekV2Router::resolve(
                    Some("sigmoid"),
                    Some("noaux_tc"),
                    n_group,
                    topk_group,
                    n_experts,
                    top_k
                ),
                Ok(DeepSeekV2Router::CorrectedSigmoid {
                    n_group,
                    topk_group
                })
            );
        }
        for (scoring, method, needles) in [
            (Some("sigmoid"), Some("greedy"), ["sigmoid", "greedy"]),
            (Some("sigmoid"), None, ["sigmoid", "greedy"]),
            (
                Some("sigmoid"),
                Some("group_limited_greedy"),
                ["sigmoid", "group_limited_greedy"],
            ),
            (Some("softmax"), Some("noaux_tc"), ["softmax", "noaux_tc"]),
            (None, Some("noaux_tc"), ["softmax", "noaux_tc"]),
            (Some("tanh"), Some("greedy"), ["tanh", "greedy"]),
        ] {
            let err = resolve(scoring, method).unwrap_err();
            for needle in needles {
                assert!(err.contains(&format!("{needle:?}")), "{needle}: {err}");
            }
        }
    }

    #[test]
    fn deepseek_v2_sigmoid_router_checks_its_groups() {
        for (n_group, topk_group, n_experts, top_k, needle) in [
            (0, 0, 72, 6, "topk_group 0"),
            (8, 0, 72, 6, "topk_group 0"),
            (0, 1, 72, 6, "n_group 0"),
            (2, 3, 72, 6, "topk_group 3"),
            (5, 1, 72, 6, "n_group 5"),
            (72, 6, 72, 6, "two best experts"),
            (24, 1, 72, 6, "num_experts_per_tok 6"),
        ] {
            let err = DeepSeekV2Router::resolve(
                Some("sigmoid"),
                Some("noaux_tc"),
                n_group,
                topk_group,
                n_experts,
                top_k,
            )
            .unwrap_err();
            assert!(err.contains(needle), "{needle}: {err}");
        }
        assert!(
            DeepSeekV2Router::resolve(Some("sigmoid"), Some("noaux_tc"), 72, 72, 72, 6).is_ok(),
            "a limit that keeps every group never ranks them"
        );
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
