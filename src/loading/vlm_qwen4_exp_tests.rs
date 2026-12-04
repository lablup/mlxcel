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

use mlxcel_core::weights::WeightMap;
use serde_json::json;

use super::{check_merger_width, reject_deepstack};

#[test]
fn deepstack_indexes_are_refused_by_name() {
    let error = reject_deepstack(&json!({"vision_config": {"deepstack_visual_indexes": [8, 16]}}))
        .expect_err("a non-empty deepstack list must not load");
    assert!(
        error.to_string().contains("deepstack_visual_indexes"),
        "{error}"
    );
}

#[test]
fn absent_or_empty_deepstack_indexes_load() {
    for config in [
        json!({"vision_config": {}}),
        json!({"vision_config": {"deepstack_visual_indexes": []}}),
        json!({"vision_config": {"deepstack_visual_indexes": null}}),
    ] {
        reject_deepstack(&config).unwrap_or_else(|error| panic!("{config}: {error}"));
    }
}

#[test]
fn vision_features_must_match_the_text_width() {
    let merger = |rows: i32| {
        let mut vision = WeightMap::new();
        vision.insert(
            "vision_tower.merger.linear_fc2.weight".to_string(),
            mlxcel_core::zeros(&[rows, 8], mlxcel_core::dtype::FLOAT32),
        );
        vision
    };
    check_merger_width(&merger(32), 32).expect("a 32-wide merger feeds a 32-wide text model");
    let error = check_merger_width(&merger(16), 32)
        .expect_err("a 16-wide merger must not load against a 32-wide text model");
    assert!(
        error
            .to_string()
            .contains("linear_fc2.weight has shape [16, 8]"),
        "{error}"
    );
}

/// The `optiq_vision` block still marks an OptiQ conversion as folded
/// through the production sanitize, whatever its key prefix says.
#[test]
fn the_optiq_marker_reaches_the_sanitize_as_a_folded_layout() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use crate::models::qwen4_exp::{NormStorage, layout};
    let keys = ["language_model.model.layers.0.attn_hyper_connection.hc_norm.weight"];
    for (config, expected) in [
        (json!({}), NormStorage::ZeroCentered),
        (
            json!({"optiq_vision": {"sidecar": "optiq/vision.safetensors"}}),
            NormStorage::Folded,
        ),
    ] {
        let marker = config.get("optiq_vision").is_some_and(|v| v.is_object());
        assert_eq!(
            layout::detect_norm_storage(keys.iter().copied(), marker).unwrap(),
            Some(expected)
        );
    }
}

fn vision_weights() -> WeightMap {
    let mut vision = WeightMap::new();
    vision.insert(
        "vision_tower.merger.linear_fc2.weight".to_string(),
        mlxcel_core::zeros(&[32, 8], mlxcel_core::dtype::FLOAT32),
    );
    vision
}

/// `mlx-community/Qwen4-35B-A3B-4bit-text` keeps `model_type: qwen4_moe` and
/// `language_model_only: false` and simply has no `vision_config`.
#[test]
fn a_checkpoint_without_vision_config_loads_text_only() {
    let text_only: serde_json::Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/qwen4_moe/Qwen4-35B-A3B-4bit-text.config.json"
    ))
    .unwrap();
    assert_eq!(text_only["model_type"], "qwen4_moe");
    assert!(text_only.get("vision_config").is_none());
    assert!(!super::has_vision_tower(&text_only, &WeightMap::new()).unwrap());

    let official: serde_json::Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/qwen4_moe/Qwen4-35B-A3B.config.json"
    ))
    .unwrap();
    assert!(super::has_vision_tower(&official, &vision_weights()).unwrap());

    // An explicit switch wins over a vision_config that is still present.
    let mut language_only = official.clone();
    language_only["language_model_only"] = json!(true);
    assert!(!super::has_vision_tower(&language_only, &vision_weights()).unwrap());
}

/// A config that still describes a tower whose tensors are gone would
/// otherwise load as a model that silently ignores images.
#[test]
fn a_vision_config_without_vision_tensors_is_refused() {
    let config = json!({"vision_config": {"depth": 27}});
    let error = super::has_vision_tower(&config, &WeightMap::new()).unwrap_err();
    assert!(
        error.to_string().contains("no vision_tower.* tensors"),
        "{error}"
    );
}

/// mlx-lm's 2-D patch embedding comes back as the MLX Conv3d layout the
/// tower loader reads, i.e. the same tensor a PyTorch-order Conv3d weight
/// normalizes to.
#[test]
fn the_mlx_lm_linear_patch_embed_becomes_the_conv3d_layout() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use crate::vision::encoders::qwen2_5_vl::normalize_patch_embed_layout;
    use crate::vision::encoders::qwen3_vl::Qwen3VLVisionConfig;
    use mlxcel_core::utils::array_to_vec_f32;

    let config: Qwen3VLVisionConfig = serde_json::from_value(json!({
        "depth": 1, "hidden_size": 8, "intermediate_size": 16, "num_heads": 2,
        "out_hidden_size": 16, "patch_size": 2, "spatial_merge_size": 2,
        "temporal_patch_size": 2, "in_channels": 3, "num_position_embeddings": 16
    }))
    .unwrap();
    const KEY: &str = "vision_tower.patch_embed.proj.weight";
    let count = 8 * 3 * 2 * 2 * 2;
    let values: Vec<f32> = (0..count).map(|v| v as f32).collect();

    // PyTorch order (O, C, T, H, W), as the Hugging Face checkpoint has it.
    let mut torch = WeightMap::new();
    torch.insert(
        KEY.into(),
        mlxcel_core::from_slice_f32(&values, &[8, 3, 2, 2, 2]),
    );
    assert!(normalize_patch_embed_layout(&mut torch, "vision_tower", 3));

    // mlx-lm flattens exactly that tensor into a Linear weight.
    let mut linear = WeightMap::new();
    linear.insert(KEY.into(), mlxcel_core::from_slice_f32(&values, &[8, 24]));
    super::restore_mlx_lm_patch_embed(&mut linear, &config).unwrap();

    assert_eq!(mlxcel_core::array_shape(&linear[KEY]), [8, 2, 2, 2, 3]);
    assert_eq!(
        mlxcel_core::array_shape(&linear[KEY]),
        mlxcel_core::array_shape(&torch[KEY])
    );
    assert_eq!(
        array_to_vec_f32(&linear[KEY]),
        array_to_vec_f32(&torch[KEY])
    );

    // A width the vision config does not imply is refused, not reshaped.
    let mut wrong = WeightMap::new();
    wrong.insert(
        KEY.into(),
        mlxcel_core::zeros(&[8, 20], mlxcel_core::dtype::FLOAT32),
    );
    let error = super::restore_mlx_lm_patch_embed(&mut wrong, &config).unwrap_err();
    assert!(error.to_string().contains("input columns"), "{error}");

    // Config dimensions whose product overflows i32 are a named error, not a
    // wrapped (or debug-panicking) multiplication.
    let mut huge: Qwen3VLVisionConfig = config.clone();
    huge.patch_size = 50_000;
    huge.in_channels = 3;
    let mut weights = WeightMap::new();
    weights.insert(
        KEY.into(),
        mlxcel_core::zeros(&[8, 24], mlxcel_core::dtype::FLOAT32),
    );
    let error = super::restore_mlx_lm_patch_embed(&mut weights, &huge).unwrap_err();
    assert!(error.to_string().contains("overflows"), "{error}");
}

#[test]
fn the_norm_storage_override_parses_and_refuses_typos() {
    use crate::models::qwen4_exp::NormStorage;
    assert_eq!(super::norm_storage_override(None).unwrap(), None);
    assert_eq!(super::norm_storage_override(Some(" ")).unwrap(), None);
    assert_eq!(
        super::norm_storage_override(Some("zero_centered")).unwrap(),
        Some(NormStorage::ZeroCentered)
    );
    assert_eq!(
        super::norm_storage_override(Some("folded")).unwrap(),
        Some(NormStorage::Folded)
    );
    let error = super::norm_storage_override(Some("raw")).unwrap_err();
    assert!(
        error.to_string().contains("MLXCEL_QWEN4_NORM_STORAGE"),
        "{error}"
    );
}
