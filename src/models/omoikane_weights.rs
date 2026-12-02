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

use super::ModelArgs;
use mlxcel_core as mx;
use mx::utils::slice_axis;
use mx::weights::WeightMap;

const FLOAT32_SUFFIXES: [&str; 4] = [
    "mlp.gate.weight",
    "e_score_correction_bias",
    "A_log",
    "dt_bias",
];

fn is_mtp_weight(name: &str, num_layers: usize) -> bool {
    let Some(index) = name
        .strip_prefix("model.layers.")
        .and_then(|s| s.split('.').next())
    else {
        return false;
    };
    !index.is_empty()
        && index.bytes().all(|b| b.is_ascii_digit())
        && index.parse::<usize>().map_or(true, |i| i >= num_layers)
}

/// Convert HF expert and depthwise-convolution layouts to their MLX equivalents.
/// Leave the raw MLA kv_b_proj and its quantization sidecars for the attention loader.
pub fn sanitize_weights(mut weights: WeightMap, args: &ModelArgs) -> Result<WeightMap, String> {
    if args.tie_word_embeddings {
        weights.remove("lm_head.weight");
    }
    weights.retain(|k, _| !is_mtp_weight(k, args.num_hidden_layers));

    for layer in 0..args.num_hidden_layers {
        let prefix = format!("model.layers.{layer}.mlp");
        for projection in ["gate_up_proj", "down_proj"] {
            let key = format!("{prefix}.experts.{projection}");
            let Some(weight) = weights.remove(&key) else {
                continue;
            };
            let moe = args
                .moe_config
                .as_ref()
                .ok_or_else(|| format!("{key}: model has no routed experts"))?;
            let intermediate = moe.moe_intermediate_size;
            let expected = if projection == "gate_up_proj" {
                let rows = intermediate
                    .checked_mul(2)
                    .ok_or_else(|| format!("{key}: gate/up width overflows"))?;
                [moe.n_routed_experts, rows, args.hidden_size]
            } else {
                [moe.n_routed_experts, args.hidden_size, intermediate]
            };
            let shape = mx::array_shape(&weight);
            if !shape.iter().map(|&d| d as usize).eq(expected) {
                return Err(format!("{key}: expected shape {expected:?}, got {shape:?}"));
            }
            let switch = format!("{prefix}.switch_mlp");
            if projection == "gate_up_proj" {
                let mid = shape[1] / 2;
                weights.insert(
                    format!("{switch}.gate_proj.weight"),
                    slice_axis(&weight, 1, 0, mid),
                );
                weights.insert(
                    format!("{switch}.up_proj.weight"),
                    slice_axis(&weight, 1, mid, shape[1]),
                );
            } else {
                weights.insert(format!("{switch}.down_proj.weight"), weight);
            }
        }
    }

    for (name, value) in &mut weights {
        if name.ends_with("conv1d.weight") {
            let shape = mx::array_shape(value);
            match shape.as_slice() {
                [_, _, 1] => {}
                [_, 1, _] => *value = mx::transpose_axes(value, &[0, 2, 1]),
                _ => {
                    return Err(format!(
                        "{name}: expected depthwise [channels, 1, kernel] or [channels, kernel, 1], got {shape:?}"
                    ));
                }
            }
        }
        // Don't reinterpret a quantized router's packed integer weight.
        if FLOAT32_SUFFIXES.iter().any(|s| name.ends_with(s))
            && matches!(
                mx::array_dtype(value),
                mx::dtype::FLOAT16 | mx::dtype::BFLOAT16 | mx::dtype::FLOAT64
            )
        {
            *value = mx::astype(value, mx::dtype::FLOAT32);
        }
    }
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mx::utils::array_to_vec_f32;

    fn args() -> ModelArgs {
        serde_json::from_value(serde_json::json!({
            "model_type": "omoikane", "hidden_size": 1, "num_hidden_layers": 1,
            "dense_layer_indices": [], "mla_layer_indices": [], "tie_word_embeddings": true,
            "moe_config": {"n_routed_experts": 2, "moe_intermediate_size": 2, "num_experts_per_tok": 1}
        })).unwrap()
    }

    #[test]
    fn layouts_values_and_pruning_are_idempotent() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let mut w = WeightMap::new();
        let rows = mx::from_slice_f32(&[0., 1., 2., 3., 4., 5., 6., 7.], &[2, 4, 1]);
        let down = mx::from_slice_f32(&[0., 1., 2., 3.], &[2, 1, 2]);
        let mlp = "model.layers.0.mlp";
        let conv = "model.layers.0.self_attn.q_conv1d.weight";
        w.insert(format!("{mlp}.experts.gate_up_proj"), rows);
        w.insert(format!("{mlp}.experts.down_proj"), mx::copy(&down));
        w.insert(conv.into(), down);
        let suffixes = [
            "mlp.gate.weight",
            "mlp.gate.e_score_correction_bias",
            "self_attn.A_log",
            "self_attn.dt_bias",
        ];
        for key in suffixes.into_iter().chain([
            "lm_head.weight",
            "model.layers.1.mtp_proj",
            "model.layers.12.foo",
        ]) {
            w.insert(
                key.into(),
                mx::astype(&mx::from_slice_f32(&[1.], &[1]), mx::dtype::BFLOAT16),
            );
        }

        let cfg = args();
        let result = sanitize_weights(sanitize_weights(w, &cfg).unwrap(), &cfg).unwrap();
        assert_eq!(result.len(), 8);
        assert_eq!(mx::array_shape(&result[conv]), [2, 2, 1]);
        assert_eq!(array_to_vec_f32(&result[conv]), [0., 1., 2., 3.]);
        for (proj, expected) in [
            ("gate", [0., 1., 4., 5.]),
            ("up", [2., 3., 6., 7.]),
            ("down", [0., 1., 2., 3.]),
        ] {
            let weight = &result[&format!("{mlp}.switch_mlp.{proj}_proj.weight")];
            assert_eq!(array_to_vec_f32(&mx::copy(weight)), expected);
        }
        for key in suffixes {
            assert_eq!(mx::array_dtype(&result[key]), mx::dtype::FLOAT32);
        }
    }

    #[test]
    fn keeps_untied_head_raw_kv_b_and_non_layer_names() {
        let mut cfg = args();
        cfg.tie_word_embeddings = false;
        let retained = [
            "lm_head.weight",
            "model.layers.0.self_attn.kv_b_proj.weight",
            "model.layers.0.self_attn.kv_b_proj.scales",
            "model.layers.foo.weight",
            "other.model.layers.12.weight",
        ];
        let weights = retained
            .iter()
            .map(|key| ((*key).into(), mx::from_slice_f32(&[1.], &[1])))
            .collect();
        let result = sanitize_weights(weights, &cfg).unwrap();
        assert!(retained.iter().all(|key| result.contains_key(*key)));
    }

    #[test]
    fn malformed_experts_and_conv_are_rejected_before_tensor_ops() {
        for key in [
            "model.layers.0.mlp.experts.gate_up_proj",
            "model.layers.0.mlp.experts.down_proj",
            "model.layers.0.self_attn.k_conv1d.weight",
        ] {
            let w = WeightMap::from([(key.to_owned(), mx::from_slice_f32(&[0.], &[1]))]);
            assert!(sanitize_weights(w, &args()).err().unwrap().contains(key));
        }
    }
}
