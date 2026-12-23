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

//! The per-expert MoE tensor layout and its stacked `switch_mlp` name
//! (issue #4191).
//!
//! mlx-lm stacks MoE experts into one `[num_experts, ...]` tensor per
//! projection, `{root}.switch_mlp.{proj}.{part}`. Stock conversions of some
//! families still ship one tensor per expert:
//!
//! - Qwen1.5-MoE / Qwen2-MoE: `{root}.experts.{e}.{gate,up,down}_proj.{part}`;
//! - Mixtral: `{root}.experts.{e}.{w1,w3,w2}.{part}` (gate = `w1`, up = `w3`,
//!   down = `w2`).
//!
//! The MLX `SwitchLinear` loader stacks them at load; the OpenXLA loader
//! synthesizes the stacked tensor at upload. Both name the sources with the
//! rules here. `part` is `weight`, `scales`, or `biases`.
//!
//! Some families' conversions keep the stacked bank under another stem;
//! [`stacked_bank_stem`] names it per family.

/// The stem mlx-lm gives a stacked expert bank under the layer's MoE prefix.
pub const SWITCH_MLP_BANK: &str = "switch_mlp";

/// The stem of the conversions that keep the stacked bank under the original
/// module name.
pub const EXPERTS_BANK: &str = "experts";

/// The stacked expert bank stem of a `config.json` `model_type`: `experts` for
/// dots.llm1, gpt-oss and Llama 4, `switch_mlp` for every other family. Gemma
/// 4 nests its bank deeper ([`crate::gemma4_moe::EXPERT_BANK`]) and does not
/// use this rule.
///
/// Used by: the `mlxcel-xla` DeepSeek-style MoE reader and the MLX dots.llm1
/// model (`src/models/dots1.rs`).
#[must_use]
pub fn stacked_bank_stem(model_type: &str) -> &'static str {
    match model_type {
        "dots1" | "gpt_oss" | "llama4" | "llama4_text" => EXPERTS_BANK,
        _ => SWITCH_MLP_BANK,
    }
}

/// Mixtral's per-expert leaf names for the stacked `[gate, up, down]`
/// projections.
pub const MIXTRAL_EXPERT_LEAVES: [&str; 3] = ["w1", "w3", "w2"];

/// A stacked expert tensor name split into its parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackedExpertName<'a> {
    /// Everything before `.switch_mlp.` (`model.layers.0.mlp`).
    pub root: &'a str,
    /// The stacked projection (`gate_proj`, `up_proj`, `down_proj`, ...).
    pub proj: &'a str,
    /// The tensor part (`weight`, `scales`, `biases`, ...).
    pub part: &'a str,
}

/// Split a stacked-style projection prefix `{root}.switch_mlp.{proj}` into
/// `(root, proj)`; `None` for any other form.
#[must_use]
pub fn split_switch_mlp_prefix(prefix: &str) -> Option<(&str, &str)> {
    let (root, proj) = prefix.rsplit_once(".switch_mlp.")?;
    (!root.is_empty() && !proj.is_empty() && !proj.contains('.')).then_some((root, proj))
}

/// Split `{root}.switch_mlp.{proj}.{part}`; `None` for any other form.
#[must_use]
pub fn split_stacked_expert_name(name: &str) -> Option<StackedExpertName<'_>> {
    let (prefix, part) = name.rsplit_once('.')?;
    let (root, proj) = split_switch_mlp_prefix(prefix)?;
    Some(StackedExpertName { root, proj, part })
}

/// The per-expert tensor `{root}.experts.{expert}.{leaf}.{part}`.
#[must_use]
pub fn per_expert_name(root: &str, expert: usize, leaf: &str, part: &str) -> String {
    format!("{root}.experts.{expert}.{leaf}.{part}")
}

/// The per-expert leaf names a checkpoint may use for one stacked projection,
/// in lookup order: the stacked name itself, then Mixtral's alias.
#[must_use]
pub fn expert_leaf_aliases(proj: &str) -> Vec<&str> {
    let mixtral = match proj {
        "gate_proj" => Some(MIXTRAL_EXPERT_LEAVES[0]),
        "up_proj" => Some(MIXTRAL_EXPERT_LEAVES[1]),
        "down_proj" => Some(MIXTRAL_EXPERT_LEAVES[2]),
        _ => None,
    };
    std::iter::once(proj).chain(mixtral).collect()
}

/// The per-expert sources of a stacked expert tensor, in stacking order
/// (expert 0 first), or `None` when `stacked` is not a stacked name or the
/// checkpoint has no expert 0 under any leaf alias. Experts are gathered
/// contiguously from 0 until the first gap, as mlx-lm and the MLX loader do;
/// `expected` (the config's expert count) turns a shortfall or a surplus into
/// an error that names the first missing tensor.
pub fn per_expert_sources(
    stacked: &str,
    expected: Option<usize>,
    has_tensor: &dyn Fn(&str) -> bool,
) -> Result<Option<Vec<String>>, String> {
    let Some(StackedExpertName { root, proj, part }) = split_stacked_expert_name(stacked) else {
        return Ok(None);
    };
    let Some(leaf) = expert_leaf_aliases(proj)
        .into_iter()
        .find(|leaf| has_tensor(&per_expert_name(root, 0, leaf, part)))
    else {
        return Ok(None);
    };
    let sources: Vec<String> = (0..)
        .map(|expert| per_expert_name(root, expert, leaf, part))
        .take_while(|name| has_tensor(name))
        .collect();
    if let Some(expected) = expected
        && sources.len() != expected
    {
        return Err(format!(
            "{stacked}: the checkpoint stores experts one tensor each, and has {} contiguous \
             expert(s) where the config declares {expected} (missing {})",
            sources.len(),
            per_expert_name(root, sources.len().min(expected), leaf, part)
        ));
    }
    Ok(Some(sources))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn has(names: Vec<String>) -> impl Fn(&str) -> bool {
        let set: HashSet<String> = names.into_iter().collect();
        move |name| set.contains(name)
    }

    #[test]
    fn the_bank_stem_follows_the_family() {
        assert_eq!(stacked_bank_stem("dots1"), "experts");
        assert_eq!(stacked_bank_stem("glm4_moe"), "switch_mlp");
        assert_eq!(stacked_bank_stem("gpt_oss"), crate::gpt_oss::EXPERTS);
        assert_eq!(stacked_bank_stem("llama4"), crate::llama4::EXPERTS);
        assert_eq!(
            stacked_bank_stem("granitemoe"),
            crate::fused_gate_up::GRANITEMOE_SWITCH_MLP
        );
    }

    #[test]
    fn stacked_names_split_and_reject_other_forms() {
        assert_eq!(
            split_stacked_expert_name("model.layers.0.mlp.switch_mlp.gate_proj.scales"),
            Some(StackedExpertName {
                root: "model.layers.0.mlp",
                proj: "gate_proj",
                part: "scales"
            })
        );
        assert_eq!(
            split_switch_mlp_prefix("model.layers.3.block_sparse_moe.switch_mlp.w1"),
            Some(("model.layers.3.block_sparse_moe", "w1"))
        );
        assert_eq!(
            split_stacked_expert_name("model.layers.0.mlp.gate.weight"),
            None
        );
        assert_eq!(split_switch_mlp_prefix("switch_mlp.gate_proj"), None);
    }

    /// Qwen1.5-MoE keeps the stacked leaf name per expert.
    #[test]
    fn qwen_moe_experts_restack_in_index_order() {
        let root = "model.layers.0.mlp";
        let names = (0..4)
            .map(|e| per_expert_name(root, e, "up_proj", "weight"))
            .collect::<Vec<_>>();
        let sources = per_expert_sources(
            "model.layers.0.mlp.switch_mlp.up_proj.weight",
            Some(4),
            &has(names.clone()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(sources, names);
        assert_eq!(sources[0], "model.layers.0.mlp.experts.0.up_proj.weight");
    }

    /// Mixtral maps gate to `w1`, up to `w3`, and down to `w2`.
    #[test]
    fn mixtral_experts_map_w1_w3_w2() {
        let root = "model.layers.1.block_sparse_moe";
        for (proj, leaf) in [("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")] {
            let names = (0..8)
                .map(|e| per_expert_name(root, e, leaf, "biases"))
                .collect::<Vec<_>>();
            let stacked = format!("{root}.switch_mlp.{proj}.biases");
            let sources = per_expert_sources(&stacked, Some(8), &has(names.clone()))
                .unwrap()
                .unwrap();
            assert_eq!(sources, names, "{proj}");
        }
    }

    #[test]
    fn expert_count_mismatch_names_the_missing_tensor() {
        let root = "model.layers.0.mlp";
        let names = (0..3)
            .map(|e| per_expert_name(root, e, "down_proj", "weight"))
            .collect::<Vec<_>>();
        let error = per_expert_sources(
            "model.layers.0.mlp.switch_mlp.down_proj.weight",
            Some(4),
            &has(names),
        )
        .unwrap_err();
        assert!(
            error.contains("model.layers.0.mlp.experts.3.down_proj.weight"),
            "{error}"
        );
    }

    #[test]
    fn a_stacked_checkpoint_has_no_per_expert_sources() {
        let sources = per_expert_sources(
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            Some(4),
            &has(vec![
                "model.layers.0.mlp.switch_mlp.gate_proj.weight".into(),
            ]),
        )
        .unwrap();
        assert_eq!(sources, None);
        assert_eq!(
            per_expert_sources("model.norm.weight", None, &has(vec![])).unwrap(),
            None
        );
    }

    #[test]
    fn leaf_aliases_and_prefix_split_follow_the_projection() {
        assert_eq!(expert_leaf_aliases("gate_proj"), vec!["gate_proj", "w1"]);
        assert_eq!(expert_leaf_aliases("up_proj"), vec!["up_proj", "w3"]);
        assert_eq!(expert_leaf_aliases("down_proj"), vec!["down_proj", "w2"]);
        assert_eq!(expert_leaf_aliases("fc1"), vec!["fc1"]);
        assert_eq!(
            split_switch_mlp_prefix("model.layers.0.mlp.switch_mlp.up_proj"),
            Some(("model.layers.0.mlp", "up_proj"))
        );
        assert_eq!(split_switch_mlp_prefix(".switch_mlp.up_proj"), None);
        assert_eq!(split_switch_mlp_prefix("a.switch_mlp."), None);
        assert_eq!(split_switch_mlp_prefix("a.switch_mlp.up.proj"), None);
        assert_eq!(
            per_expert_name("m.mlp", 5, "w2", "scales"),
            "m.mlp.experts.5.w2.scales"
        );
    }

    #[test]
    fn surplus_experts_are_refused_and_no_count_accepts_any() {
        let root = "model.layers.0.mlp";
        let names = (0..3)
            .map(|e| per_expert_name(root, e, "w1", "weight"))
            .collect::<Vec<_>>();
        let stacked = "model.layers.0.mlp.switch_mlp.gate_proj.weight";
        let error = per_expert_sources(stacked, Some(2), &has(names.clone())).unwrap_err();
        assert!(error.contains("3 contiguous"), "{error}");
        let sources = per_expert_sources(stacked, None, &has(names))
            .unwrap()
            .unwrap();
        assert_eq!(sources.len(), 3);
    }

    /// Experts are gathered only up to the first gap.
    #[test]
    fn a_gap_in_the_expert_indices_ends_the_stack() {
        let root = "model.layers.0.mlp";
        let names = [0, 1, 3]
            .map(|e| per_expert_name(root, e, "up_proj", "weight"))
            .to_vec();
        let sources = per_expert_sources(
            "model.layers.0.mlp.switch_mlp.up_proj.weight",
            None,
            &has(names),
        )
        .unwrap()
        .unwrap();
        assert_eq!(sources.len(), 2);
    }
}
