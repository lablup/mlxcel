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

use super::*;
use mlxcel_core::weights::WeightMap;

pub(crate) fn test_config() -> MuseGlimmerTextConfig {
    serde_json::from_value(serde_json::json!({
        "model_type": "muse_glimmer_text",
        "hidden_size": 4,
        "intermediate_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "vocab_size": 8,
        "tie_word_embeddings": false,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 4,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.19611613513818404,
        "final_logit_softcapping": 20.0,
        "layer_rope_theta": [500000.0, null]
    }))
    .unwrap()
}

fn full_config_value() -> serde_json::Value {
    let vision_layers = (0..50)
        .map(|idx| MuseGlimmerVisionConfig::expected_layer_type(idx, 50))
        .collect::<Vec<_>>();
    serde_json::json!({
        "model_type": "muse_glimmer",
        "image_token_id": 200092,
        "video_token_id": 200091,
        "out_hidden_size": 6144,
        "projector_hidden_size": 4096,
        "projector_hidden_act": "gelu",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": 4,
            "intermediate_size": 8,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "vocab_size": 8,
            "tie_word_embeddings": false,
            "layer_types": ["sliding_attention", "full_attention"]
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_act": "gelu",
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "layer_norm_eps": 1e-5,
            "layer_types": vision_layers,
            "max_position_embeddings": 1024,
            "merge_size": 2,
            "num_attention_heads": 16,
            "num_hidden_layers": 50,
            "patch_size": 14,
            "patch_temporal": 2,
            "pos_emb_height": 32,
            "pos_emb_width": 32,
            "rope_parameters": {"rope_theta": 10000.0}
        }
    })
}

fn tensor(shape: &[i32], value: f32) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let len = shape.iter().product::<i32>() as usize;
    mlxcel_core::from_slice_f32(&vec![value; len], shape)
}

fn add_weight(weights: &mut WeightMap, key: impl Into<String>, shape: &[i32], value: f32) {
    weights.insert(key.into(), tensor(shape, value));
}

fn to_vec_f32(a: &mlxcel_core::MlxArray) -> Vec<f32> {
    let f = mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&f);
    mlxcel_core::array_to_raw_bytes(&f)
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

pub(crate) fn synthetic_weights(config: &MuseGlimmerTextConfig) -> WeightMap {
    let mut weights = WeightMap::new();
    let root = "model.language_model";
    add_weight(
        &mut weights,
        format!("{root}.embed_tokens.weight"),
        &[config.vocab_size as i32, config.hidden_size as i32],
        0.01,
    );
    add_weight(
        &mut weights,
        "lm_head.weight",
        &[config.vocab_size as i32, config.hidden_size as i32],
        0.01,
    );
    add_weight(
        &mut weights,
        format!("{root}.norm.weight"),
        &[config.hidden_size as i32],
        1.0,
    );

    for layer in 0..config.num_hidden_layers {
        let prefix = format!("{root}.layers.{layer}");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            add_weight(
                &mut weights,
                format!("{prefix}.{norm}.weight"),
                &[config.hidden_size as i32],
                1.0,
            );
        }
        for (proj, out_dim) in [
            ("q_proj", config.num_attention_heads * config.head_dim),
            ("gate_proj", config.num_attention_heads * config.head_dim),
            ("o_proj", config.hidden_size),
            ("k_proj", config.num_key_value_heads * config.head_dim),
            ("v_proj", config.num_key_value_heads * config.head_dim),
        ] {
            add_weight(
                &mut weights,
                format!("{prefix}.self_attn.{proj}.weight"),
                &[out_dim as i32, config.hidden_size as i32],
                0.01,
            );
        }
        add_weight(
            &mut weights,
            format!("{prefix}.mlp.gate_proj.weight"),
            &[config.intermediate_size as i32, config.hidden_size as i32],
            0.01,
        );
        add_weight(
            &mut weights,
            format!("{prefix}.mlp.up_proj.weight"),
            &[config.intermediate_size as i32, config.hidden_size as i32],
            0.01,
        );
        add_weight(
            &mut weights,
            format!("{prefix}.mlp.down_proj.weight"),
            &[config.hidden_size as i32, config.intermediate_size as i32],
            0.01,
        );
    }
    weights
}

#[test]
fn full_config_parses_pinned_vision_and_projector_fields() {
    let config: MuseGlimmerConfig = serde_json::from_value(full_config_value()).unwrap();
    config.validate().unwrap();
    assert_eq!(config.image_token_id, Some(DEFAULT_IMAGE_TOKEN_ID));
    assert_eq!(config.video_token_id, Some(DEFAULT_VIDEO_TOKEN_ID));
    assert_eq!(config.out_hidden_size, 6144);
    assert_eq!(config.projector_hidden_size, 4096);
    assert_eq!(config.projector_hidden_act, "gelu");

    let vision = &config.vision_config;
    assert_eq!(vision.hidden_size, 1536);
    assert_eq!(vision.intermediate_size, 8960);
    assert_eq!(vision.num_hidden_layers, 50);
    assert_eq!(vision.num_attention_heads, 16);
    assert_eq!(vision.patch_size, 14);
    assert_eq!(vision.patch_temporal, 2);
    assert_eq!(vision.merge_size, 2);
    assert_eq!(vision.pos_emb_height, 32);
    assert_eq!(vision.pos_emb_width, 32);
    assert_eq!(vision.max_position_embeddings, 1024);
    assert_eq!(vision.rope_theta(), 10000.0);
    assert!(vision.is_window_layer(0));
    assert!(!vision.is_window_layer(3));
    assert!(vision.is_window_layer(48));
    assert!(!vision.is_window_layer(49));
}

#[test]
fn vision_config_rejects_non_pinned_schedule_or_missing_final_full_layer() {
    let mut config: MuseGlimmerConfig = serde_json::from_value(full_config_value()).unwrap();
    config.vision_config.layer_types[0] = "full_attention".to_string();
    let err = config.validate().unwrap_err();
    assert!(err.contains("layer 0"));

    let mut config: MuseGlimmerConfig = serde_json::from_value(full_config_value()).unwrap();
    config.vision_config.layer_types[49] = "window_attention".to_string();
    let err = config.validate().unwrap_err();
    assert!(err.contains("layer 49"));
}

#[test]
fn config_validates_layer_pattern_and_rope_selection() {
    let config = test_config();
    config.validate().unwrap();
    assert!(config.is_sliding_layer(0));
    assert!(!config.is_sliding_layer(1));
    assert_eq!(config.rope_theta_for_layer(0), Some(500000.0));
    assert_eq!(config.rope_theta_for_layer(1), None);
}

#[test]
fn config_rejects_unknown_layer_type() {
    let mut config = test_config();
    config.layer_types[1] = "linear_attention".to_string();
    let err = config.validate().unwrap_err();
    assert!(err.contains("unsupported layer_type"));
}

#[test]
fn text_model_builds_from_published_vlm_roots_and_uses_mixed_caches() {
    let config = test_config();
    let weights = synthetic_weights(&config);
    let model = MuseGlimmerTextModel::from_weights(
        &weights,
        &config,
        "model.language_model",
        "lm_head",
        vec![200001, 200008],
        vec![200092, 200091, 200018],
    )
    .unwrap();

    let caches = model.make_muse_caches();
    assert!(matches!(caches[0], MuseCache::Rotating(_, _)));
    assert!(matches!(caches[1], MuseCache::Standard(_, _)));
}

#[test]
fn token_embeddings_apply_the_reference_weightless_rms_norm() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = test_config();
    let weights = synthetic_weights(&config);
    let model = MuseGlimmerTextModel::from_weights(
        &weights,
        &config,
        "model.language_model",
        "lm_head",
        vec![200001, 200008],
        vec![200092, 200091, 200018],
    )
    .unwrap();

    let input_ids = mlxcel_core::from_slice_i32(&[1], &[1, 1]);
    let embeddings = model.get_embed_tokens(&input_ids);
    let values = to_vec_f32(&embeddings);
    assert_eq!(values.len(), config.hidden_size);
    assert!(
        values.iter().all(|value| (0.95..=1.05).contains(value)),
        "weightless embedding norm was not applied: {values:?}"
    );
}

#[test]
fn reduced_decoder_forward_runs_and_softcaps_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = test_config();
    let weights = synthetic_weights(&config);
    let model = MuseGlimmerTextModel::from_weights(
        &weights,
        &config,
        "model.language_model",
        "lm_head",
        vec![200001, 200008],
        vec![200092, 200091, 200018],
    )
    .unwrap();
    let mut caches = model.make_muse_caches();
    let input_ids = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let logits = model.forward_with_muse_caches(&input_ids, None, &mut caches, None);
    mlxcel_core::eval(&logits);
    assert_eq!(mlxcel_core::array_shape(&logits), vec![1, 2, 8]);

    let raw = mlxcel_core::from_slice_f32(&[0.0, 100.0, -100.0], &[1, 3]);
    let capped = MuseGlimmerTextModel::softcap_logits(&raw, 0.2, Some(20.0));
    mlxcel_core::eval(&capped);
    let values = to_vec_f32(&capped);
    assert!(values[1] < 20.0);
    assert!(values[2] > -20.0);
}

/// An mlx-lm text-only conversion saves the decoder fields at the config root
/// (ml-explore/mlx-lm#1710). It must parse to the same text config as its
/// nested twin (#2384).
#[test]
fn flat_text_only_config_parses_like_its_nested_twin() {
    let mut nested = full_config_value();
    nested["quantization"] = serde_json::json!({"group_size": 64, "bits": 4, "mode": "affine"});
    nested["text_config"]["rope_parameters"] =
        serde_json::json!({"rope_theta": 500000.0, "rope_type": "default"});
    let mut flat = nested["text_config"].clone();
    flat["model_type"] = serde_json::json!("muse_glimmer");
    flat["quantization"] = nested["quantization"].clone();
    flat["image_token_id"] = nested["image_token_id"].clone();
    nested["text_config"]["model_type"] = serde_json::json!("muse_glimmer");

    for config in [&mut nested, &mut flat] {
        crate::models::muse_glimmer_config::inherit_muse_text_quantization(config).unwrap();
    }
    let nested: MuseGlimmerConfig = serde_json::from_value(nested).unwrap();
    let flat: MuseGlimmerConfig = serde_json::from_value(flat).unwrap();
    flat.text_config.validate().unwrap();
    assert_eq!(
        format!("{:?}", flat.text_config),
        format!("{:?}", nested.text_config)
    );
    assert_eq!(flat.text_config.group_size(), 64);
    assert_eq!(flat.image_token_id, Some(DEFAULT_IMAGE_TOKEN_ID));
}

/// A flat config that also omits `layer_types` and nests no
/// `rope_parameters` takes mlx-lm's defaults: `[sliding x3, full]` repeating
/// and the flat `rope_theta` as the sliding base.
#[test]
fn flat_config_without_layer_types_takes_the_upstream_defaults() {
    let mut flat = serde_json::json!({
        "model_type": "muse_glimmer",
        "hidden_size": 4,
        "intermediate_size": 8,
        "num_hidden_layers": 5,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "rms_norm_eps": 1e-5,
        "vocab_size": 8,
        "rope_theta": 250000.0
    });
    crate::models::muse_glimmer_config::inherit_muse_text_quantization(&mut flat).unwrap();
    let config: MuseGlimmerConfig = serde_json::from_value(flat).unwrap();
    let text = &config.text_config;
    text.validate().unwrap();
    assert_eq!(
        text.layer_types,
        [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention"
        ]
    );
    assert_eq!(text.rope_theta_for_layer(0), Some(250000.0));
    assert_eq!(text.rope_theta_for_layer(3), None);
}

/// A config that ships no `layer_types` gets a default list as long as its
/// `num_hidden_layers`, so an absurd count is refused before the list is built.
#[test]
fn an_absurd_layer_count_is_refused_before_the_default_layer_types() {
    for layers in [1025, u64::MAX] {
        let dir = tempfile::tempdir().unwrap();
        let flat = serde_json::json!({"model_type": "muse_glimmer", "num_hidden_layers": layers});
        std::fs::write(dir.path().join("config.json"), flat.to_string()).unwrap();
        let err = MuseGlimmerTextModel::load(dir.path())
            .err()
            .expect("a refused load");
        assert!(
            err.contains(&format!("num_hidden_layers ({layers})")),
            "{err}"
        );
    }

    let mut config: MuseGlimmerConfig = serde_json::from_value(full_config_value()).unwrap();
    config.vision_config.layer_types.clear();
    config.validate().unwrap();
    config.vision_config.num_hidden_layers = 1025;
    let err = config.validate().unwrap_err();
    assert!(err.contains("num_hidden_layers (1025)"), "{err}");
}

/// An explicit `rope_parameters` scheme resolves through the shared RoPE
/// resolver instead of being dropped (#2384, Blaizzy/mlx-vlm#2494), and the
/// full-attention layers stay NoPE.
#[test]
fn explicit_linear_rope_parameters_resolve_to_linear_scaling() {
    let mut config = test_config();
    config.rope_parameters = serde_json::from_value(serde_json::json!({
        "rope_type": "linear",
        "factor": 2.0,
        "rope_theta": 500000
    }))
    .unwrap();
    config.layer_rope_theta.clear();
    match config.rope_scaling_kind_for_layer(0) {
        Some(crate::models::rope_utils::RopeScalingKind::Linear { scale }) => {
            assert_eq!(scale, 0.5)
        }
        other => panic!(
            "expected linear scaling, got {:?}",
            other.map(|k| k.scale())
        ),
    }
    assert_eq!(config.rope_theta_for_layer(0), Some(500000.0));
    assert!(config.rope_scaling_kind_for_layer(1).is_none());
}

/// The published checkpoints' `{"rope_theta": 500000.0, "rope_type":
/// "default"}` and an absent block both resolve to plain RoPE at unit scale,
/// so their rotation is unchanged.
#[test]
fn default_rope_parameters_still_resolve_to_plain_rope() {
    let mut config = test_config();
    for block in [
        None,
        Some(serde_json::json!({"rope_theta": 500000.0, "rope_type": "default"})),
        Some(serde_json::json!({"rope_theta": 500000.0})),
    ] {
        config.rope_parameters = block.map(|b| serde_json::from_value(b).unwrap());
        let kind = config
            .rope_scaling_kind_for_layer(0)
            .expect("sliding layer rotates");
        assert!(
            matches!(kind, crate::models::rope_utils::RopeScalingKind::Default),
            "default block must stay plain RoPE"
        );
        assert_eq!(kind.scale(), 1.0);
        assert_eq!(config.rope_theta_for_layer(0), Some(500000.0));
    }
}

#[path = "muse_glimmer_batch_tests.rs"]
mod batch_tests;

// Issue #2798: the sliding window is validated at load, not cast or clamped.
#[test]
fn config_rejects_a_sliding_window_a_rotating_cache_cannot_take() {
    for window in [0usize, i32::MAX as usize + 1] {
        let mut config = test_config();
        config.sliding_window = window;
        let err = config
            .validate()
            .expect_err("an unusable sliding window must fail the load");
        assert!(err.contains("Muse Glimmer"), "{err}");
        assert!(err.contains(&format!("got {window}")), "{err}");
    }
    // A config with no sliding layer never builds a rotating cache.
    let mut config = test_config();
    config.sliding_window = 0;
    config.layer_types = vec!["full_attention".to_string(); config.num_hidden_layers];
    config
        .validate()
        .expect("an all-global config keeps its unused window");
}
