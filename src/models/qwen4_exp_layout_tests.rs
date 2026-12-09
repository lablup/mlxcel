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

use mlxcel_core::dtype;
use mlxcel_core::utils::array_to_vec_f32;
use mlxcel_core::weights::WeightMap;
use serde_json::json;

use super::super::config::{Qwen4ExpConfig, ResolvedQwen4ExpConfig};
use super::*;

/// Key samples from the four public layouts, as their safetensors indexes
/// list them (Qwen/Qwen4-35B-A3B, mlx-community/Qwen4-35B-A3B-oQ4e-mtp,
/// mlx-community/Qwen4-35B-A3B-4bit and -4bit-text).
const HUGGING_FACE: &[&str] = &[
    "lm_head.weight",
    "model.language_model.embed_tokens.weight",
    "model.language_model.hyper_connection_mixer.hc_norm.weight",
    "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
    "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
    "model.language_model.layers.0.mlp.experts.gate_up_proj",
    "model.language_model.layers.1.ple.norm_key.weight",
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
    "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
    "model.language_model.layers.3.self_attn.q_norm.weight",
    "model.visual.merger.norm.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight",
];
const MLX_VLM: &[&str] = &[
    "language_model.lm_head.weight",
    "language_model.model.hyper_connection_mixer.hc_norm.weight",
    "language_model.model.layers.0.attn_hyper_connection.block_inject_weight.weight",
    "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
    "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
    "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
    "language_model.model.layers.3.self_attn.indexer.k_layernorm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "vision_tower.merger.norm.weight",
];
const MLX_LM_TEXT: &[&str] = &[
    "lm_head.weight",
    "model.embed_tokens.weight",
    "model.hyper_connection_mixer.hc_norm.weight",
    "model.layers.0.attn_hyper_connection.hc_norm.weight",
    "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    "model.layers.1.ple.norm_conv.weight",
    "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight",
    "model.layers.3.self_attn.indexer.q_layernorm.weight",
];
const MLX_LM_VISION: &[&str] = &[
    "model.vision_tower.merger.norm.weight",
    "model.vision_tower.patch_embed.proj.weight",
];

fn detect(keys: &[&str], optiq: bool) -> Result<Option<NormStorage>, Qwen4ExpLayoutError> {
    detect_norm_storage(keys.iter().copied(), optiq)
}

#[test]
fn each_public_layout_resolves_to_its_norm_storage() {
    assert_eq!(
        detect(HUGGING_FACE, false),
        Ok(Some(NormStorage::ZeroCentered))
    );
    assert_eq!(detect(MLX_VLM, false), Ok(Some(NormStorage::ZeroCentered)));
    assert_eq!(detect(MLX_LM_TEXT, false), Ok(Some(NormStorage::Folded)));
    let vlm: Vec<&str> = MLX_LM_TEXT.iter().chain(MLX_LM_VISION).copied().collect();
    assert_eq!(detect(&vlm, false), Ok(Some(NormStorage::Folded)));
}

/// The bug this replaces: mlx-lm conversions fold the norms and carry no
/// `optiq_vision` marker, so a marker-only rule read them as `w`.
#[test]
fn a_folded_layout_needs_no_metadata_marker() {
    assert_eq!(detect(MLX_LM_TEXT, false), detect(MLX_LM_TEXT, true));
    assert_eq!(detect(MLX_LM_TEXT, false), Ok(Some(NormStorage::Folded)));
}

/// OptiQ's `optiq_vision` block is its converter's own statement that the
/// norms are folded, and it keeps deciding.
#[test]
fn the_optiq_marker_stays_authoritative() {
    assert_eq!(detect(MLX_VLM, true), Ok(Some(NormStorage::Folded)));
}

#[test]
fn norms_under_two_prefixes_are_a_named_error() {
    let mixed: Vec<&str> = HUGGING_FACE.iter().chain(MLX_LM_TEXT).copied().collect();
    let error = detect(&mixed, false).expect_err("two prefixes cannot be decided");
    assert!(
        matches!(error, Qwen4ExpLayoutError::AmbiguousNormLayout { .. }),
        "{error:?}"
    );
    let text = error.to_string();
    assert!(text.contains("layout is ambiguous"), "{text}");
    assert!(text.contains("model.language_model."), "{text}");
    assert!(text.contains("w or 1 + w"), "{text}");

    let mixed: Vec<&str> = MLX_VLM.iter().chain(MLX_LM_TEXT).copied().collect();
    assert!(matches!(
        detect(&mixed, true),
        Err(Qwen4ExpLayoutError::AmbiguousNormLayout { .. })
    ));
}

/// A text-only Hugging Face export has bare `model.*` keys, like an mlx-lm
/// conversion, but keeps tensors no mlx-lm save contains. mlx-vlm's text-only
/// sanitize reads it as `w`; mlx-lm's prefix rule would read it as `1 + w`.
/// It is refused by name instead of silently unfolded.
#[test]
fn bare_keys_with_hugging_face_only_tensors_are_a_named_error() {
    for artifact in [
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.3.gate_proj.weight",
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
    ] {
        let keys = [
            "model.embed_tokens.weight",
            "model.layers.0.attn_hyper_connection.hc_norm.weight",
            artifact,
        ];
        let error = detect(&keys, false).expect_err(artifact);
        assert!(
            matches!(
                &error,
                Qwen4ExpLayoutError::ConflictingNormLayout { artifact: named, .. } if named == artifact
            ),
            "{artifact}: {error:?}"
        );
        let text = error.to_string();
        assert!(text.contains("layout is ambiguous"), "{text}");
        assert!(text.contains("MLXCEL_QWEN4_NORM_STORAGE"), "{text}");
        // OptiQ's marker is its converter's own statement and still decides.
        assert_eq!(detect(&keys, true), Ok(Some(NormStorage::Folded)));
    }
    // The n-gram hash state is not Hugging Face evidence: the OptiQ
    // Qwen3.8-Flash-Next checkpoint stores it under bare `model.*`, so a
    // text-only OptiQ build without the vision marker is still mlx-lm layout.
    let optiq_text_only = [
        "model.embed_tokens.weight",
        "model.layers.0.attn_hyper_connection.hc_norm.weight",
        "model.layers.1.ple.ple_embedding.layer_multipliers",
        "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
        "model.layers.1.ple.ple_embedding.ngram_heads_offsets",
    ];
    assert_eq!(
        detect(&optiq_text_only, false),
        Ok(Some(NormStorage::Folded))
    );
    assert_eq!(
        detect(&optiq_text_only, true),
        Ok(Some(NormStorage::Folded))
    );
    // What an mlx-lm save does contain is not a conflict: stacked experts,
    // `shards.K` row shards and a separate block inject (the layout mlx-lm's
    // released converter and OptiQ write), or per-head tables.
    let mlx_lm_main = [
        "model.layers.0.attn_hyper_connection.hc_norm.weight",
        "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "model.layers.0.mlp.switch_mlp.gate_proj.weight",
        "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
    ];
    assert_eq!(detect(&mlx_lm_main, false), Ok(Some(NormStorage::Folded)));
    // The same tensors under the Hugging Face prefix are simply Hugging Face.
    assert_eq!(
        detect(HUGGING_FACE, false),
        Ok(Some(NormStorage::ZeroCentered))
    );
}

/// `language_model.*` beside per-head n-gram tables is where mlx-lm's rule
/// (`w` only beside `shards.K`) and mlx-vlm's (`language_model.*` is `w`)
/// part ways, so it is refused by name. Row shards, or no table at all, stay
/// the mlx-vlm layout.
#[test]
fn per_head_tables_under_the_mlx_vlm_prefix_are_a_named_error() {
    let keys = [
        "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.3.weight",
    ];
    let error = detect(&keys, false).expect_err("per-head tables under language_model.*");
    assert!(
        matches!(
            &error,
            Qwen4ExpLayoutError::PerHeadTablesUnderMlxVlmPrefix { artifact, .. }
                if artifact == keys[1]
        ),
        "{error:?}"
    );
    assert!(error.to_string().contains("MLXCEL_QWEN4_NORM_STORAGE"));
    assert_eq!(
        detect(&keys[..1], false),
        Ok(Some(NormStorage::ZeroCentered))
    );
    assert_eq!(detect(MLX_VLM, false), Ok(Some(NormStorage::ZeroCentered)));
    // A sidecar such as `scales` or a `weight_scale` is not a per-head table.
    assert!(!is_per_head_ngram_table(
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
    ));
    assert!(!is_per_head_ngram_table(
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight"
    ));
    assert!(is_per_head_ngram_table(
        "model.layers.1.ple.ple_embedding.ngram_embedding.15.weight"
    ));
}

/// Vision towers and the MTP head carry norms too, under prefixes that say
/// nothing about how the text stack's are stored.
#[test]
fn only_text_norms_take_part_in_the_decision() {
    assert_eq!(
        detect(
            &[
                "vision_tower.merger.norm.weight",
                "model.vision_tower.blocks.0.norm1.weight",
                "mtp.layers.0.self_attn.q_norm.weight",
                "model.layers.0.linear_attn.norm.weight",
                "model.embed_tokens.weight",
            ],
            false
        ),
        Ok(None)
    );
    // A Hugging Face checkpoint's `mtp.*` norms do not make it ambiguous.
    assert_eq!(
        detect(HUGGING_FACE, false),
        Ok(Some(NormStorage::ZeroCentered))
    );
}

#[test]
fn unfold_restores_exact_scales_without_touching_gated_norms() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = WeightMap::new();
    let norms = [
        "model.layers.0.attn_hyper_connection.hc_norm.weight",
        "model.layers.3.self_attn.q_norm.weight",
        "model.layers.3.self_attn.indexer.k_layernorm.weight",
        "model.layers.1.ple.norm_key.weight",
        "model.layers.0.linear_attn.norm.weight",
    ];
    for name in norms {
        weights.insert(
            name.into(),
            mlxcel_core::astype(
                &mlxcel_core::from_slice_f32(&[0.125, 1.0078125, 2.5], &[3]),
                dtype::BFLOAT16,
            ),
        );
    }
    unfold_zero_centered_norms(&mut weights);
    for name in norms {
        let expected = if name.ends_with("linear_attn.norm.weight") {
            vec![0.125, 1.0078125, 2.5]
        } else {
            vec![-0.875, 0.0078125, 1.5]
        };
        assert_eq!(array_to_vec_f32(&weights[name]), expected, "{name}");
    }
}

fn tiny_config(patch: serde_json::Value) -> ResolvedQwen4ExpConfig {
    let mut raw = json!({
        "model_type": "qwen4_moe_text",
        "hidden_size": 2,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "linear_num_value_heads": 2,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "num_experts": 3,
        "num_experts_per_tok": 1,
        "shared_expert_intermediate_size": 4,
        "moe_intermediate_size": 4,
        "rms_norm_eps": 1e-6,
        "vocab_size": 16,
        "max_position_embeddings": 64,
        "hc_count": 2,
        "hc_lowrank": 3,
        "ple_embed_dim": 16,
        "heads_per_ngram": 1,
        "eos_token_id": 1,
        "rope_parameters": {
            "rope_type": "default",
            "mrope_section": [1, 1, 0],
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25
        }
    });
    for (key, value) in patch.as_object().expect("patch is an object") {
        raw[key] = value.clone();
    }
    let config: Qwen4ExpConfig = serde_json::from_value(raw).unwrap();
    config.resolve().unwrap()
}

fn ramp(shape: &[i32]) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let count: i32 = shape.iter().product();
    let values: Vec<f32> = (0..count).map(|i| i as f32).collect();
    mlxcel_core::from_slice_f32(&values, shape)
}

#[test]
fn a_merged_mix_down_splits_into_mix_down_and_block_inject() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = tiny_config(json!({}));
    // hc_lowrank 3 + hc_count 2 rows over hc_count * hidden = 4 columns.
    let prefix = "model.layers.0.attn_hyper_connection";
    let mut weights = WeightMap::new();
    weights.insert(
        format!("{prefix}.input_mix_weight_down.weight"),
        ramp(&[5, 4]),
    );
    weights.insert(
        format!("{prefix}.input_mix_weight_down.scales"),
        ramp(&[5, 1]),
    );
    weights.insert(
        format!("{prefix}.input_mix_weight_down.biases"),
        ramp(&[5, 1]),
    );
    // The mixer has no inject: its three rows are the whole projection.
    weights.insert(
        "model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
        ramp(&[3, 4]),
    );

    let split = split_merged_block_inject(&mut weights, &config).unwrap();
    assert_eq!(
        split,
        vec![(
            format!("{prefix}.block_inject_weight"),
            format!("{prefix}.input_mix_weight_down")
        )]
    );
    let down = &weights[&format!("{prefix}.input_mix_weight_down.weight")];
    let inject = &weights[&format!("{prefix}.block_inject_weight.weight")];
    assert_eq!(mlxcel_core::array_shape(down), [3, 4]);
    assert_eq!(mlxcel_core::array_shape(inject), [2, 4]);
    assert_eq!(
        array_to_vec_f32(down),
        (0..12).map(|v| v as f32).collect::<Vec<_>>()
    );
    assert_eq!(
        array_to_vec_f32(inject),
        (12..20).map(|v| v as f32).collect::<Vec<_>>()
    );
    for part in ["scales", "biases"] {
        assert_eq!(
            array_to_vec_f32(&weights[&format!("{prefix}.input_mix_weight_down.{part}")]),
            [0.0, 1.0, 2.0]
        );
        assert_eq!(
            array_to_vec_f32(&weights[&format!("{prefix}.block_inject_weight.{part}")]),
            [3.0, 4.0]
        );
    }
    assert_eq!(
        mlxcel_core::array_shape(
            &weights["model.hyper_connection_mixer.input_mix_weight_down.weight"]
        ),
        [3, 4]
    );
}

#[test]
fn a_separate_inject_layout_is_left_alone_and_odd_row_counts_are_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = tiny_config(json!({}));
    let prefix = "model.layers.0.mlp_hyper_connection";
    let mut weights = WeightMap::new();
    weights.insert(
        format!("{prefix}.input_mix_weight_down.weight"),
        ramp(&[3, 4]),
    );
    weights.insert(
        format!("{prefix}.block_inject_weight.weight"),
        ramp(&[2, 4]),
    );
    assert!(
        split_merged_block_inject(&mut weights, &config)
            .unwrap()
            .is_empty()
    );
    assert_eq!(weights.len(), 2);

    let mut weights = WeightMap::new();
    weights.insert(
        format!("{prefix}.input_mix_weight_down.weight"),
        ramp(&[4, 4]),
    );
    let error = split_merged_block_inject(&mut weights, &config).unwrap_err();
    assert!(
        matches!(error, Qwen4ExpLayoutError::MixDownRows { rows: 4, .. }),
        "{error:?}"
    );

    let mut weights = WeightMap::new();
    weights.insert(
        format!("{prefix}.input_mix_weight_down.weight"),
        ramp(&[5, 4]),
    );
    weights.insert(
        format!("{prefix}.block_inject_weight.weight"),
        ramp(&[2, 4]),
    );
    let error = split_merged_block_inject(&mut weights, &config).unwrap_err();
    assert!(
        matches!(error, Qwen4ExpLayoutError::MergedAndSeparateInject { .. }),
        "{error:?}"
    );
}

/// A per-module override on the merged mix-down is the pair the split inject
/// was packed at.
#[test]
fn a_split_inject_inherits_the_mix_down_quantization() {
    let mut config = tiny_config(json!({
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "model.layers.0.attn_hyper_connection.input_mix_weight_down": {"group_size": 32, "bits": 8},
        }
    }));
    let inject = "model.layers.0.attn_hyper_connection.block_inject_weight";
    assert_eq!(config.quantization.for_module(inject), (64, 4));
    config.quantization.inherit(
        inject,
        "model.layers.0.attn_hyper_connection.input_mix_weight_down",
    );
    assert_eq!(config.quantization.for_module(inject), (32, 8));
    // Nothing to inherit: the default pair keeps applying.
    let other = "model.layers.1.attn_hyper_connection.block_inject_weight";
    config.quantization.inherit(
        other,
        "model.layers.1.attn_hyper_connection.input_mix_weight_down",
    );
    assert_eq!(config.quantization.for_module(other), (64, 4));
}

fn table(scale: Option<f32>, quantized: bool) -> WeightMap {
    let prefix = "model.layers.1.ple.ple_embedding.ngram_embedding";
    let mut weights = WeightMap::new();
    if quantized {
        weights.insert(
            format!("{prefix}.shards.0.weight"),
            mlxcel_core::astype(&ramp(&[2, 1]), dtype::UINT32),
        );
        weights.insert(format!("{prefix}.shards.0.scales"), ramp(&[2, 2]));
        weights.insert(format!("{prefix}.shards.0.biases"), ramp(&[2, 2]));
    } else {
        weights.insert(format!("{prefix}.shards.0.weight"), ramp(&[2, 4]));
        weights.insert(
            format!("{prefix}.shards.1.weight"),
            mlxcel_core::astype(&ramp(&[2, 4]), dtype::BFLOAT16),
        );
    }
    if let Some(scale) = scale {
        weights.insert(
            format!("{prefix}.weight_scale"),
            mlxcel_core::astype(
                &mlxcel_core::from_slice_f32(&[scale], &[1]),
                dtype::BFLOAT16,
            ),
        );
    }
    // A neighbour outside the table must not be scaled.
    weights.insert("model.layers.1.ple.key_proj.weight".into(), ramp(&[2, 2]));
    weights
}

#[test]
fn weight_scale_multiplies_the_table_and_nothing_else() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prefix = "model.layers.1.ple.ple_embedding.ngram_embedding";
    let ramp8: Vec<f32> = (0..8).map(|v| v as f32).collect();

    let mut dense = table(Some(2.5), false);
    apply_ngram_weight_scale(&mut dense, false).unwrap();
    assert!(!dense.contains_key(&format!("{prefix}.weight_scale")));
    let scaled: Vec<f32> = ramp8.iter().map(|v| v * 2.5).collect();
    for shard in 0..2 {
        let weight = &dense[&format!("{prefix}.shards.{shard}.weight")];
        assert_eq!(array_to_vec_f32(weight), scaled, "shard {shard}");
    }
    // The stored dtype is kept.
    assert_eq!(
        mlxcel_core::array_dtype(&dense[&format!("{prefix}.shards.1.weight")]),
        dtype::BFLOAT16
    );
    assert_eq!(
        array_to_vec_f32(&dense["model.layers.1.ple.key_proj.weight"]),
        [0.0, 1.0, 2.0, 3.0]
    );

    // Quantized rows are `scales * q + biases`: both sidecars scale, the
    // packed words do not.
    let mut packed = table(Some(2.5), true);
    apply_ngram_weight_scale(&mut packed, false).unwrap();
    assert_eq!(
        mlxcel_core::array_dtype(&packed[&format!("{prefix}.shards.0.weight")]),
        dtype::UINT32
    );
    for part in ["scales", "biases"] {
        assert_eq!(
            array_to_vec_f32(&packed[&format!("{prefix}.shards.0.{part}")]),
            [0.0, 2.5, 5.0, 7.5],
            "{part}"
        );
    }
}

#[test]
fn a_unit_weight_scale_is_dropped_and_changes_nothing() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prefix = "model.layers.1.ple.ple_embedding.ngram_embedding";
    for external in [false, true] {
        let mut weights = table(Some(1.0), false);
        apply_ngram_weight_scale(&mut weights, external).unwrap();
        assert!(!weights.contains_key(&format!("{prefix}.weight_scale")));
        assert_eq!(
            array_to_vec_f32(&weights[&format!("{prefix}.shards.0.weight")]),
            (0..8).map(|v| v as f32).collect::<Vec<_>>()
        );
    }
}

#[test]
fn a_non_unit_weight_scale_over_an_external_table_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = table(Some(0.5), false);
    let error = apply_ngram_weight_scale(&mut weights, true).unwrap_err();
    assert!(
        matches!(error, Qwen4ExpLayoutError::WeightScaleWithExternalTable { scale, .. } if scale == 0.5),
        "{error:?}"
    );
}

#[test]
fn a_non_finite_or_zero_weight_scale_is_a_named_error() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0] {
        for external in [false, true] {
            let mut weights = table(Some(bad), false);
            let error = apply_ngram_weight_scale(&mut weights, external).unwrap_err();
            assert!(
                // The scale is stored in bf16, so compare the class, not the bits.
                matches!(&error, Qwen4ExpLayoutError::WeightScaleInvalid { scale, .. }
                    if scale.is_nan() == bad.is_nan() && (bad.is_nan() || *scale == bad)),
                "{bad}: {error:?}"
            );
            assert!(error.to_string().contains("finite and non-zero"), "{error}");
        }
    }
}

#[test]
fn a_malformed_merged_mix_down_sidecar_is_refused_without_panicking() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = tiny_config(json!({}));
    let prefix = "model.layers.0.attn_hyper_connection";
    // A rank-0 scale, and a scale whose leading axis is not the row axis.
    for (scales, label) in [
        (mlxcel_core::from_slice_f32(&[1.0], &[]), "rank 0"),
        (ramp(&[4, 1]), "wrong first dimension"),
    ] {
        let mut weights = WeightMap::new();
        weights.insert(
            format!("{prefix}.input_mix_weight_down.weight"),
            ramp(&[5, 4]),
        );
        weights.insert(format!("{prefix}.input_mix_weight_down.scales"), scales);
        let error = split_merged_block_inject(&mut weights, &config).unwrap_err();
        assert!(
            matches!(
                &error,
                Qwen4ExpLayoutError::MixDownSidecarShape { rows: 5, .. }
            ),
            "{label}: {error:?}"
        );
        // Nothing was split before the refusal.
        assert!(!weights.contains_key(&format!("{prefix}.block_inject_weight.weight")));
        assert_eq!(
            mlxcel_core::array_shape(&weights[&format!("{prefix}.input_mix_weight_down.weight")]),
            [5, 4]
        );
    }
}
