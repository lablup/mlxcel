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

//! Checkpoint policy for Gemma 4's fused NVFP4 routed experts.

use super::switch_layers::FusedMoeNvfp4Mode;
use mlxcel_core::MlxArray;
use serde_json::Value;

/// NVFP4 triplets can also represent W4A16. Require a uniform static FP4
/// Linear declaration. A conflicting nested declaration or an unsupported
/// exclusion pattern leaves auto on the existing path.
///
/// Used by: ModelArgs::text_args and the ModelOpt repack in sanitize.rs.
pub(super) fn static_fp4_exclusions<'a>(
    root: Option<&'a Value>,
    text: Option<&'a Value>,
) -> Option<Vec<&'a str>> {
    let q = text.or(root)?;
    if root.is_some_and(|other| other != q)
        || !q["quant_algo"]
            .as_str()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("nvfp4"))
        || !super::gemma4::is_modelopt_nvfp4(q)
    {
        return None;
    }
    for group in q["config_groups"].as_object()?.values() {
        let a = &group["input_activations"];
        if !matches!(group["targets"].as_array()?.as_slice(), [t] if t == "Linear")
            || a["dynamic"] != false
            || a["num_bits"] != 4
            || a["group_size"] != 16
            || !a["type"].as_str()?.trim().eq_ignore_ascii_case("float")
        {
            return None;
        }
    }
    // ModelOpt writes literal names and prefix* exclusions. Avoid interpreting
    // arbitrary checkpoint strings as regular expressions.
    let mut excluded = Vec::new();
    for key in ["ignore", "exclude_modules"] {
        if let Some(entries) = q.get(key) {
            for entry in entries.as_array()? {
                let pattern = entry.as_str()?;
                let stem = pattern.strip_suffix('*').unwrap_or(pattern);
                if !stem
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.'))
                {
                    return None;
                }
                excluded.push(pattern);
            }
        }
    }
    Some(excluded)
}

/// Used by: sanitize::repack_nvfp4_weights_with_route.
pub(super) fn expert_scale_policy(
    config: Option<&Value>,
    mode: FusedMoeNvfp4Mode,
) -> Option<Vec<&str>> {
    match mode {
        FusedMoeNvfp4Mode::Off => None,
        FusedMoeNvfp4Mode::W4a4 => Some(Vec::new()),
        FusedMoeNvfp4Mode::Auto => {
            let config = config?;
            static_fp4_exclusions(
                config.get("quantization_config"),
                config
                    .get("text_config")
                    .and_then(|t| t.get("quantization_config")),
            )
        }
    }
}

/// Match exclusions in the original ModelOpt namespace as well as the
/// normalized MLX namespace. Used by: sanitize::repack_nvfp4_weights_with_route.
pub(super) fn keep_expert_input_scale(prefix: &str, excluded: &[&str]) -> bool {
    if !super::sanitize::is_numbered_expert_projection(prefix) {
        return false;
    }
    let original = prefix.replacen("language_model.model.", "model.language_model.", 1);
    !excluded
        .iter()
        .any(|&pattern| match pattern.strip_suffix('*') {
            Some(stem) => original.starts_with(stem) || prefix.starts_with(stem),
            None => original == pattern || prefix == pattern,
        })
}

/// ModelOpt weight_scale_2 becomes one output multiplier per expert.
/// Used by: gemma4::FusedNvfp4Experts::from_weights, only at load time.
pub(super) fn valid_expert_scales(weight: &MlxArray, scales: &MlxArray) -> bool {
    let shape = mlxcel_core::array_shape(weight);
    let [experts, _, _] = shape[..] else {
        return false;
    };
    experts > 0
        && mlxcel_core::array_shape(scales) == [experts]
        && mlxcel_core::utils::array_to_vec_f32(scales)
            .iter()
            .all(|s| s.is_finite() && *s > 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use FusedMoeNvfp4Mode::{Auto, Off, W4a4};
    use serde_json::json;

    fn checkpoint() -> Value {
        let fp4 = json!({"dynamic":false,"num_bits":4,"type":"float","group_size":16});
        json!({"model_type":"gemma4","quantization_config":{
            "quant_method":"modelopt","quant_algo":"NVFP4",
            "config_groups":{"group_0":{"weights":fp4,"input_activations":fp4,"targets":["Linear"]}},
            "ignore":["lm_head","model.language_model.layers.0.mlp*"]
        }})
    }

    #[test]
    fn auto_requires_static_fp4_activations_for_the_same_linear_group() {
        let config = checkpoint();
        let q = &config["quantization_config"];
        let nested = json!({"text_config":{"quantization_config":q}});
        assert!(expert_scale_policy(Some(&nested), Auto).is_some());
        assert!(expert_scale_policy(None, Auto).is_none());
        assert!(expert_scale_policy(Some(&config), Off).is_none());
        for (key, value) in [
            ("dynamic", json!(true)),
            ("type", json!("int")),
            ("group_size", json!(32)),
            ("num_bits", json!(8)),
            ("dynamic", Value::Null),
        ] {
            let mut bad = config.clone();
            bad["quantization_config"]["config_groups"]["group_0"]["input_activations"][key] =
                value;
            assert!(expert_scale_policy(Some(&bad), Auto).is_none(), "{key}");
        }
        let mut bad = config.clone();
        let group = &mut bad["quantization_config"]["config_groups"]["group_0"];
        group.as_object_mut().unwrap().remove("input_activations");
        assert!(expert_scale_policy(Some(&bad), Auto).is_none());
        assert!(expert_scale_policy(Some(&bad), W4a4).is_some());
        assert!(static_fp4_exclusions(Some(q), bad.get("quantization_config")).is_none());
        bad["quantization_config"]["config_groups"]["other"] =
            q["config_groups"]["group_0"].clone();
        assert!(expert_scale_policy(Some(&bad), Auto).is_none());
        let mut weight_only = config.clone();
        weight_only["quantization_config"]["quant_algo"] = json!("W4A16_NVFP4");
        assert!(expert_scale_policy(Some(&weight_only), Auto).is_none());
        assert!(expert_scale_policy(Some(&config), Auto).is_some());
    }

    #[test]
    fn exclusions_follow_the_original_expert_names() {
        let mut config = checkpoint();
        let name = "language_model.model.layers.0.experts.1.up_proj";
        let keep =
            |c: &Value| keep_expert_input_scale(name, &expert_scale_policy(Some(c), Auto).unwrap());
        assert!(keep(&config));
        config["quantization_config"]["ignore"] = json!(["model.language_model.layers.0.experts*"]);
        assert!(!keep(&config));
        config["quantization_config"]["ignore"] = json!([name]);
        assert!(!keep(&config));
        config["quantization_config"]["ignore"] = json!(["re:.*experts.*"]);
        assert!(expert_scale_policy(Some(&config), Auto).is_none());
    }

    #[test]
    fn weight_scale_must_be_positive_finite_and_per_expert() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let w = mlxcel_core::zeros(&[2, 4, 8], mlxcel_core::dtype::UINT32);
        let valid =
            |s: &[f32]| valid_expert_scales(&w, &mlxcel_core::from_slice_f32(s, &[s.len() as i32]));
        assert!(valid(&[0.1, 0.2]));
        assert!(!valid(&[0.1]));
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(!valid(&[0.1, bad]));
        }
    }
}
