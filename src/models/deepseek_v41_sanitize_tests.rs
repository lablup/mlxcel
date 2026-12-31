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

use super::sanitize_weights;
use super::sanitize_weights_with_mode;
use crate::models::deepseek_v41::ModelArgs;
use mlxcel_core::utils::array_to_vec_f32;
use mlxcel_core::weights::WeightMap;

fn toy_args() -> ModelArgs {
    ModelArgs {
        num_hidden_layers: 1,
        n_routed_experts: 2,
        o_groups: 2,
        ..ModelArgs::default()
    }
}

fn put(map: &mut WeightMap, name: &str, values: &[f32], shape: &[i32]) {
    map.insert(name.to_string(), mlxcel_core::from_slice_f32(values, shape));
}

fn ones(map: &mut WeightMap, name: &str, shape: &[i32]) {
    let count: i32 = shape.iter().product();
    put(map, name, &vec![1.0; count as usize], shape);
}

fn canonical_map() -> WeightMap {
    let mut m = WeightMap::new();
    ones(&mut m, "model.embed_tokens.weight", &[4, 4]);
    ones(&mut m, "lm_head.weight", &[4, 4]);
    ones(&mut m, "model.norm.weight", &[4]);
    ones(&mut m, "model.layers.0.input_layernorm.weight", &[4]);
    ones(
        &mut m,
        "model.layers.0.post_attention_layernorm.weight",
        &[4],
    );
    ones(&mut m, "model.layers.0.self_attn.q_a_proj.weight", &[4, 4]);
    ones(&mut m, "model.layers.0.self_attn.q_a_norm.weight", &[4]);
    ones(&mut m, "model.layers.0.self_attn.q_b_proj.weight", &[4, 4]);
    ones(&mut m, "model.layers.0.self_attn.kv_proj.weight", &[4, 4]);
    ones(&mut m, "model.layers.0.self_attn.kv_norm.weight", &[4]);
    // Grouped `wo_a`, o_groups 2 x o_lora 2 x in 4.
    put(
        &mut m,
        "model.layers.0.self_attn.o_a_proj.weight",
        &(0..16).map(|v| v as f32).collect::<Vec<_>>(),
        &[2, 2, 4],
    );
    ones(&mut m, "model.layers.0.self_attn.o_b_proj.weight", &[4, 4]);
    ones(&mut m, "model.layers.0.self_attn.sinks", &[4]);
    ones(&mut m, "model.layers.0.mlp.gate.weight", &[2, 4]);
    ones(
        &mut m,
        "model.layers.0.mlp.gate.e_score_correction_bias",
        &[2],
    );
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        // Two experts stacked in config order. Expert 1's plane is distinct
        // from expert 0's so the value comparison below cannot pass on a
        // shape-only match.
        let stacked: Vec<f32> = (0..32)
            .map(|index| if index < 16 { 1.0 } else { 2.0 })
            .collect();
        put(
            &mut m,
            &format!("model.layers.0.mlp.experts.switch_mlp.{proj}.weight"),
            &stacked,
            &[2, 4, 4],
        );
        ones(
            &mut m,
            &format!("model.layers.0.mlp.shared_experts.{proj}.weight"),
            &[4, 4],
        );
    }
    for hc in ["attn_hc", "ffn_hc"] {
        ones(&mut m, &format!("model.layers.0.{hc}.fn"), &[8, 8]);
        ones(&mut m, &format!("model.layers.0.{hc}.base"), &[8]);
        ones(&mut m, &format!("model.layers.0.{hc}.scale"), &[3]);
    }
    m
}

fn native_map() -> WeightMap {
    let mut m = WeightMap::new();
    ones(&mut m, "embed.weight", &[4, 4]);
    ones(&mut m, "head.weight", &[4, 4]);
    ones(&mut m, "norm.weight", &[4]);
    ones(&mut m, "layers.0.attn_norm.weight", &[4]);
    ones(&mut m, "layers.0.ffn_norm.weight", &[4]);
    ones(&mut m, "layers.0.attn.wq_a.weight", &[4, 4]);
    ones(&mut m, "layers.0.attn.q_norm.weight", &[4]);
    ones(&mut m, "layers.0.attn.wq_b.weight", &[4, 4]);
    ones(&mut m, "layers.0.attn.wkv.weight", &[4, 4]);
    ones(&mut m, "layers.0.attn.kv_norm.weight", &[4]);
    // Native `wo_a` is the flattened [o_groups * o_lora, in] plane.
    put(
        &mut m,
        "layers.0.attn.wo_a.weight",
        &(0..16).map(|v| v as f32).collect::<Vec<_>>(),
        &[4, 4],
    );
    ones(&mut m, "layers.0.attn.wo_b.weight", &[4, 4]);
    ones(&mut m, "layers.0.attn.attn_sink", &[4]);
    ones(&mut m, "layers.0.ffn.gate.weight", &[2, 4]);
    ones(&mut m, "layers.0.ffn.gate.bias", &[2]);
    for (expert, value) in [(0, 1.0_f32), (1, 2.0)] {
        for proj in ["w1", "w2", "w3"] {
            put(
                &mut m,
                &format!("layers.0.ffn.experts.{expert}.{proj}.weight"),
                &[value; 16],
                &[4, 4],
            );
        }
    }
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        let native = match proj {
            "gate_proj" => "w1",
            "down_proj" => "w2",
            _ => "w3",
        };
        ones(
            &mut m,
            &format!("layers.0.ffn.shared_experts.{native}.weight"),
            &[4, 4],
        );
    }
    for hc in ["attn", "ffn"] {
        ones(&mut m, &format!("layers.0.hc_{hc}_fn"), &[8, 8]);
        ones(&mut m, &format!("layers.0.hc_{hc}_base"), &[8]);
        ones(&mut m, &format!("layers.0.hc_{hc}_scale"), &[3]);
    }
    m
}

fn vlm_map() -> WeightMap {
    let mut m = WeightMap::new();
    for (key, value) in canonical_map() {
        m.insert(format!("language_model.{key}"), value);
    }
    ones(&mut m, "vision.tower.weight", &[2]);
    ones(&mut m, "aligner.proj.weight", &[2]);
    ones(&mut m, "image_newline", &[2]);
    ones(&mut m, "mtp.layers.0.weight", &[2]);
    m
}

/// Keys, shapes and values, sorted by key. A shape-only match would let a
/// layout that rewrote a value normalize "equivalently", so the three-layout
/// test compares the arrays themselves.
fn detailed(map: &WeightMap) -> Vec<(String, Vec<i32>, Vec<f32>)> {
    let mut out: Vec<(String, Vec<i32>, Vec<f32>)> = map
        .iter()
        .map(|(k, v)| (k.clone(), mlxcel_core::array_shape(v), array_to_vec_f32(v)))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

#[test]
fn three_key_layouts_normalize_to_the_same_weight_map() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = toy_args();
    let canonical = sanitize_weights(&canonical_map(), &args).expect("canonical");
    let native = sanitize_weights(&native_map(), &args).expect("native");
    let vlm = sanitize_weights(&vlm_map(), &args).expect("vlm");

    let expected = detailed(&canonical);
    assert_eq!(detailed(&native), expected, "native layout diverged");
    assert_eq!(detailed(&vlm), expected, "mlx-vlm layout diverged");
    assert_eq!(expected.len(), canonical.len());
}

/// Two names can become one at any step of the renaming. The order of a hash
/// map would then decide which tensor is served.
#[test]
fn two_tensors_for_one_name_are_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = toy_args();
    for extra in [
        // Equal without the prefix, and after the renames.
        "language_model.norm.weight",
        "model.norm.weight",
        "language_model.model.norm.weight",
        "language_model.lm_head.weight",
        // Equal as one expert's plane, and once the experts are stacked.
        "language_model.layers.0.ffn.experts.0.w1.weight",
        "layers.0.ffn.experts.00.w1.weight",
        "language_model.model.layers.0.mlp.experts.switch_mlp.gate_proj.weight",
    ] {
        let mut map = native_map();
        ones(&mut map, extra, &[4]);
        let err = sanitize_weights(&map, &args)
            .err()
            .unwrap_or_else(|| panic!("{extra} loaded"));
        assert!(err.contains(" two "), "{extra}: {err}");
    }
    // Equal once `.scale` is spelled `.scales`.
    let mut map = native_map();
    ones(&mut map, "layers.0.attn.wq_a.scale", &[4, 1]);
    sanitize_weights(&map, &args).expect("one scale plane");
    ones(&mut map, "layers.0.attn.wq_a.scales", &[4, 1]);
    let err = sanitize_weights(&map, &args).err().expect("refused");
    assert!(err.contains("two tensors for"), "{err}");
}

#[test]
fn native_wo_a_is_split_into_groups() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = toy_args();
    let native = sanitize_weights(&native_map(), &args).expect("native");
    let weight = native
        .get("model.layers.0.self_attn.o_a_proj.weight")
        .expect("split wo_a");
    assert_eq!(mlxcel_core::array_shape(weight), vec![2, 2, 4]);
    let groups: Vec<f32> = array_to_vec_f32(weight);
    assert_eq!(groups, (0..16).map(|v| v as f32).collect::<Vec<_>>());
}

#[test]
fn native_experts_stack_in_config_order() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = toy_args();
    let native = sanitize_weights(&native_map(), &args).expect("native");
    let stacked = native
        .get("model.layers.0.mlp.experts.switch_mlp.gate_proj.weight")
        .expect("stacked experts");
    assert_eq!(mlxcel_core::array_shape(stacked), vec![2, 4, 4]);
    let values = array_to_vec_f32(stacked);
    assert!(values[..16].iter().all(|&v| v == 1.0));
    assert!(values[16..].iter().all(|&v| v == 2.0));
}

#[test]
fn dropped_vision_and_mtp_keys_never_reach_the_text_model() {
    let args = toy_args();
    let vlm = sanitize_weights(&vlm_map(), &args).expect("vlm");
    for key in vlm.keys() {
        assert!(!key.starts_with("vision."), "{key}");
        assert!(!key.starts_with("aligner."), "{key}");
        assert!(!key.starts_with("image_"), "{key}");
        assert!(!key.starts_with("mtp."), "{key}");
        assert!(!key.starts_with("language_model."), "{key}");
    }
}

/// The VLM path keeps the tower, aligner and span markers, and renames the
/// image-only router bias to the canonical gate name. MTP still never loads.
#[test]
fn vision_mode_keeps_the_tower_aligner_markers_and_image_router_bias() {
    let args = toy_args();
    let mut map = vlm_map();
    ones(&mut map, "language_model.layers.0.ffn.gate.bias_vl", &[2]);
    let sanitized = sanitize_weights_with_mode(&map, &args, true).expect("vision sanitize");
    assert!(sanitized.contains_key("vision.tower.weight"));
    assert!(sanitized.contains_key("aligner.proj.weight"));
    assert!(sanitized.contains_key("image_newline"));
    assert!(
        sanitized.contains_key("model.layers.0.mlp.gate.e_score_correction_bias_vl"),
        "image router bias must reach the gate"
    );
    assert!(!sanitized.keys().any(|key| key.starts_with("mtp.")));
    // Text-only sanitization still drops the same keys it always did.
    let text = sanitize_weights(&map, &args).expect("text sanitize");
    assert!(!text.contains_key("vision.tower.weight"));
    assert!(!text.contains_key("model.layers.0.mlp.gate.e_score_correction_bias_vl"));
}

#[test]
fn a_wo_a_plane_that_does_not_split_evenly_is_rejected() {
    let args = toy_args();
    let mut map = native_map();
    // 3 rows cannot split into `o_groups == 2` groups.
    put(
        &mut map,
        "layers.0.attn.wo_a.weight",
        &(0..12).map(|v| v as f32).collect::<Vec<_>>(),
        &[3, 4],
    );
    let err = sanitize_weights(&map, &args)
        .err()
        .expect("uneven split must fail");
    assert!(err.contains("cannot split"), "{err}");
}

#[test]
fn affine_checkpoint_keeps_engram_projection_and_groups_quantized_planes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut map = native_map();
    for suffix in ["scales", "biases"] {
        for expert in 0..2 {
            put(
                &mut map,
                &format!("layers.0.ffn.experts.{expert}.w1.{suffix}"),
                &[expert as f32; 4],
                &[4, 1],
            );
        }
        ones(&mut map, &format!("layers.0.attn.wo_a.{suffix}"), &[4, 1]);
    }
    ones(
        &mut map,
        "language_model.layers.0.engram.wkv.weight",
        &[4, 4],
    );
    let clean = sanitize_weights(&map, &toy_args()).unwrap();
    assert!(clean.contains_key("model.layers.0.engram.wkv.weight"));
    for suffix in ["scales", "biases"] {
        let experts = &clean[&format!("model.layers.0.mlp.experts.switch_mlp.gate_proj.{suffix}")];
        assert_eq!(mlxcel_core::array_shape(experts), [2, 4, 1]);
        assert_eq!(array_to_vec_f32(experts), [0., 0., 0., 0., 1., 1., 1., 1.]);
        assert_eq!(
            mlxcel_core::array_shape(
                &clean[&format!("model.layers.0.self_attn.o_a_proj.{suffix}")]
            ),
            [2, 2, 1]
        );
    }
}
