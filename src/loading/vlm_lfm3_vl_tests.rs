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

// `expect_err` requires Debug on the Ok payload, which MLX arrays do not
// implement; these are all error-path assertions.
#![allow(clippy::err_expect)]

use mlxcel_core::weights::WeightMap;
use serde_json::json;

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;

fn tensor(shape: &[i32]) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let count = shape.iter().product::<i32>().max(1) as usize;
    mlxcel_core::from_slice_f32(&vec![0.5; count], shape)
}

fn shape_of(weights: &WeightMap, key: &str) -> Vec<i32> {
    mlxcel_core::array_shape(weights.get(key).unwrap_or_else(|| panic!("missing {key}")))
}

#[test]
fn hf_layout_is_renamed_and_both_conv_weights_transposed() {
    let _guard = mlx_test_guard();
    let mut weights = WeightMap::new();
    weights.insert(
        "model.language_model.layers.0.conv.conv.weight".into(),
        tensor(&[8, 1, 3]),
    );
    weights.insert(
        "model.vision_tower.layers.0.conv.spatial_conv.weight".into(),
        tensor(&[8, 1, 3, 3]),
    );
    weights.insert(
        "model.vision_tower.patchifier.weight".into(),
        tensor(&[1024, 1536]),
    );
    weights.insert(
        "model.multi_modal_projector.linear_1.weight".into(),
        tensor(&[4096, 4096]),
    );
    weights.insert("lm_head.weight".into(), tensor(&[128000, 2048]));

    let out = sanitize_lfm3_vl_weights(weights, true).unwrap();
    assert_eq!(
        shape_of(&out, "language_model.model.layers.0.conv.conv.weight"),
        vec![8, 3, 1]
    );
    assert_eq!(
        shape_of(&out, "vision_tower.layers.0.conv.spatial_conv.weight"),
        vec![8, 3, 3, 1]
    );
    assert!(out.contains_key("vision_tower.patchifier.weight"));
    assert!(out.contains_key("multi_modal_projector.linear_1.weight"));
    assert!(!out.contains_key("language_model.lm_head.weight"));
    assert!(!out.contains_key("model.vision_tower.patchifier.weight"));
}

#[test]
fn sanitize_is_idempotent_on_an_mlx_layout() {
    let _guard = mlx_test_guard();
    let mut weights = WeightMap::new();
    weights.insert(
        "language_model.model.layers.0.conv.conv.weight".into(),
        tensor(&[8, 3, 1]),
    );
    weights.insert(
        "vision_tower.layers.1.conv.spatial_conv.weight".into(),
        tensor(&[8, 3, 3, 1]),
    );
    weights.insert(
        "language_model.model.embed_tokens.weight".into(),
        tensor(&[128000, 512]),
    );
    let once = sanitize_lfm3_vl_weights(weights, true).unwrap();
    assert_eq!(
        shape_of(&once, "language_model.model.layers.0.conv.conv.weight"),
        vec![8, 3, 1]
    );
    assert_eq!(
        shape_of(&once, "vision_tower.layers.1.conv.spatial_conv.weight"),
        vec![8, 3, 3, 1]
    );
    let twice = sanitize_lfm3_vl_weights(once, true).unwrap();
    assert_eq!(
        shape_of(&twice, "language_model.model.layers.0.conv.conv.weight"),
        vec![8, 3, 1]
    );
    assert_eq!(
        shape_of(&twice, "vision_tower.layers.1.conv.spatial_conv.weight"),
        vec![8, 3, 3, 1]
    );
    assert!(twice.contains_key("language_model.model.embed_tokens.weight"));
}

#[test]
fn untied_lm_head_is_kept_under_the_language_model_prefix() {
    let _guard = mlx_test_guard();
    let mut weights = WeightMap::new();
    weights.insert("lm_head.weight".into(), tensor(&[16, 8]));
    let out = sanitize_lfm3_vl_weights(weights, false).unwrap();
    assert_eq!(shape_of(&out, "language_model.lm_head.weight"), vec![16, 8]);
}

#[test]
fn duplicate_keys_after_renaming_are_rejected() {
    let _guard = mlx_test_guard();
    let mut weights = WeightMap::new();
    weights.insert("lm_head.weight".into(), tensor(&[16, 8]));
    weights.insert("language_model.lm_head.weight".into(), tensor(&[16, 8]));
    let err = sanitize_lfm3_vl_weights(weights, false)
        .err()
        .expect("expected an error");
    assert!(err.contains("duplicate"), "{err}");
}

#[test]
fn fp8_and_nvfp4_quantization_fail_with_a_named_error() {
    let fp8 = json!({"quantization_config": {"quant_method": "fp8"}});
    let err = validate_lfm3_vl_quantization(&fp8)
        .err()
        .expect("expected an error");
    assert!(err.contains("fp8"), "{err}");
    let nvfp4 = json!({"quantization": {"mode": "nvfp4"}});
    let err = validate_lfm3_vl_quantization(&nvfp4)
        .err()
        .expect("expected an error");
    assert!(err.contains("nvfp4"), "{err}");
    let affine = json!({"quantization": {"group_size": 64, "bits": 8, "mode": "affine"}});
    validate_lfm3_vl_quantization(&affine).unwrap();
    validate_lfm3_vl_quantization(&json!({})).unwrap();
}

#[test]
fn d1_architectures_and_auto_map_are_detected() {
    let by_arch = json!({
        "model_type": "lfm3_vl",
        "architectures": ["D1Model"]
    });
    assert!(is_lfm3_d1_config(&by_arch));
    let by_auto_map = json!({
        "model_type": "lfm3_vl",
        "auto_map": {"AutoModel": "modeling_d1_lfm3_vl.D1Model"}
    });
    assert!(is_lfm3_d1_config(&by_auto_map));
    let generator = json!({
        "model_type": "lfm3_vl",
        "architectures": ["Lfm3VlForConditionalGeneration"],
        "auto_map": {"AutoModel": "modeling_lfm3_vl.Lfm3VlModel"}
    });
    assert!(!is_lfm3_d1_config(&generator));
}
