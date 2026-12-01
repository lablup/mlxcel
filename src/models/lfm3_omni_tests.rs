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

//! Unit tests for the LFM3-Omni canonical config parser and sanitize chain.
//!
//! These use hand-written fixtures derived from the released
//! `LiquidAI/LFM3-Omni-2B` `config.json`, not numeric model outputs.

use super::*;
use mlxcel_core::UniquePtr;

/// The published canonical layout, reduced to the fields the parser reads.
const CANONICAL: &str = r#"{
  "architectures": ["Lfm3OmniForConditionalGeneration"],
  "model_type": "lfm3_omni",
  "num_codebooks": 12,
  "codebook_size": 2017,
  "audio_eos_code": 2016,
  "maskgit_schedule": [4, 4, 4],
  "interleaved_n_text": 6,
  "interleaved_n_audio": 12,
  "audio_token_id": 125031,
  "audio_out_token_id": 125032,
  "audio_start_token_id": 125012,
  "text_end_token_id": 125014,
  "mixed_start_token_id": 125015,
  "image_token_id": 125030,
  "video_token_id": 125029,
  "eos_token_id": [124900, 125014],
  "tie_word_embeddings": true,
  "projector_hidden_size": 4096,
  "projector_hidden_act": "gelu",
  "projector_bias": true,
  "projector_layer_norm_eps": 1e-06,
  "downsample_factor": 2,
  "quantization": {"group_size": 64, "bits": 8, "mode": "affine"},
  "text_config": {
    "model_type": "lfm3",
    "vocab_size": 128000,
    "hidden_size": 2048,
    "num_hidden_layers": 24,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "intermediate_size": 7680,
    "conv_L_cache": 7,
    "conv_bias": false,
    "use_sandwich_norm": true,
    "norm_eps": 1e-05,
    "tie_word_embeddings": true
  },
  "audio_encoder_config": {
    "model_type": "lfm3_omni_encoder",
    "conv_channels": 256,
    "hidden_size": 768,
    "num_mel_bins": 128,
    "sliding_window": 32,
    "text_config": {
      "model_type": "lfm2",
      "vocab_size": 2,
      "hidden_size": 768,
      "num_hidden_layers": 17,
      "num_attention_heads": 8,
      "num_key_value_heads": 4,
      "norm_eps": 1e-05,
      "conv_bias": false,
      "conv_L_cache": 3
    }
  },
  "depth_config": {
    "model_type": "lfm3",
    "vocab_size": 1,
    "hidden_size": 1024,
    "intermediate_size": 2816,
    "num_hidden_layers": 3,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 32,
    "conv_L_cache": 7,
    "conv_bias": false,
    "use_sandwich_norm": false,
    "norm_eps": 1e-05,
    "layer_types": ["full_attention", "full_attention", "full_attention"]
  },
  "vision_config": {
    "model_type": "lfm3_vl_vision",
    "hidden_size": 1024,
    "intermediate_size": 2560,
    "num_hidden_layers": 14,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "in_channels": 3,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "conv_kernel_size": 3,
    "norm_eps": 1e-05,
    "layer_types": ["conv", "conv", "full_attention", "conv", "full_attention", "conv", "full_attention", "conv", "full_attention", "conv", "full_attention", "conv", "full_attention", "conv"],
    "rope_parameters": {"rope_type": "axial", "rope_theta": 1000000.0}
  }
}"#;

fn parsed() -> Lfm3OmniConfig {
    Lfm3OmniConfig::parse(CANONICAL).expect("the canonical config parses")
}

fn mutated(key: &str, value: serde_json::Value) -> String {
    let mut root: serde_json::Value = serde_json::from_str(CANONICAL).unwrap();
    root[key] = value;
    serde_json::to_string(&root).unwrap()
}

fn weight(shape: &[i32]) -> UniquePtr<MlxArray> {
    let len = shape
        .iter()
        .map(|&dim| dim.max(0) as usize)
        .product::<usize>();
    let values: Vec<f32> = (0..len).map(|index| index as f32).collect();
    mlxcel_core::from_slice_f32(&values, shape)
}

fn shape_of(map: &mlxcel_core::weights::WeightMap, key: &str) -> Vec<i32> {
    mlxcel_core::array_shape(map.get(key).expect("key present"))
}

#[test]
fn parses_the_published_canonical_layout() {
    let config = parsed();
    assert_eq!(config.audio.encoder.dim_in, 128);
    assert_eq!(config.audio.encoder.dim_conv, 256);
    assert_eq!(config.audio.encoder.dim_out, 768);
    assert_eq!(config.audio.encoder.sliding_window, 32);
    assert_eq!(config.audio.codebooks, 12);
    assert_eq!(config.audio.codebook_size, 2017);
    assert_eq!(config.audio.audio_eos_code, 2016);
    assert_eq!(config.audio.maskgit_schedule, vec![4, 4, 4]);
    assert_eq!(config.audio.interleaved_n_text, 6);
    assert_eq!(config.audio.interleaved_n_audio, 12);
    assert_eq!(config.audio.audio_token_id, 125_031);
    assert_eq!(config.audio.audio_out_token_id, 125_032);
    assert_eq!(config.audio.audio_start_token_id, 125_012);
    assert_eq!(config.audio.text_end_token_id, 125_014);
    assert_eq!(config.audio.mixed_start_token_id, 125_015);
    assert_eq!(config.audio.eos_token_ids, vec![124_900, 125_014]);
    assert_eq!(config.vision.hidden_size, 1024);
    assert_eq!(config.vision.patch_size, 16);
    assert_eq!(config.vision.temporal_patch_size, 2);
    assert_eq!(config.vision.spatial_merge_size, 2);
    assert_eq!(config.projector_hidden_size, 4096);
    assert_eq!(config.downsample_factor, 2);
    assert_eq!(config.image_token_id, 125_030);
    assert_eq!(config.video_token_id, 125_029);
    assert_eq!(config.group_bits(), (64, 8));
    assert!(config.tie_word_embeddings);
}

#[test]
fn rejects_a_maskgit_schedule_that_does_not_cover_the_codebooks() {
    let json = mutated("maskgit_schedule", serde_json::json!([4, 4, 3]));
    let error = Lfm3OmniConfig::parse(&json).expect_err("sum 11 must fail");
    assert!(error.contains("maskgit_schedule"), "{error}");
    assert!(error.contains("num_codebooks"), "{error}");
}

#[test]
fn rejects_a_zero_maskgit_count() {
    let json = mutated("maskgit_schedule", serde_json::json!([12, 0]));
    assert!(Lfm3OmniConfig::parse(&json).is_err());
}

#[test]
fn requires_the_audio_encoder_config() {
    let mut root: serde_json::Value = serde_json::from_str(CANONICAL).unwrap();
    root.as_object_mut().unwrap().remove("audio_encoder_config");
    let json = serde_json::to_string(&root).unwrap();
    let error = Lfm3OmniConfig::parse(&json).expect_err("audio_encoder_config is required");
    assert!(error.contains("audio_encoder_config"), "{error}");
}

#[test]
fn requires_the_depth_config() {
    let mut root: serde_json::Value = serde_json::from_str(CANONICAL).unwrap();
    root.as_object_mut().unwrap().remove("depth_config");
    let json = serde_json::to_string(&root).unwrap();
    let error = Lfm3OmniConfig::parse(&json).expect_err("depth_config is required");
    assert!(error.contains("depth_config"), "{error}");
}

#[test]
fn rejects_the_training_export_layout() {
    let mut root: serde_json::Value = serde_json::from_str(CANONICAL).unwrap();
    root["lfm"] = serde_json::json!({});
    let json = serde_json::to_string(&root).unwrap();
    let error = Lfm3OmniConfig::parse(&json).expect_err("training export refused");
    assert!(error.contains("canonical"), "{error}");
}

#[test]
fn rejected_configs_name_the_offending_key() {
    let json = mutated("downsample_factor", serde_json::json!(4));
    let error = Lfm3OmniConfig::parse(&json).expect_err("downsample mismatch refused");
    assert!(error.contains("downsampling"), "{error}");

    let json = mutated("projector_hidden_act", serde_json::json!("silu"));
    let error = Lfm3OmniConfig::parse(&json).expect_err("non-GELU projector refused");
    assert!(error.contains("projector_hidden_act"), "{error}");

    let json = mutated("audio_eos_code", serde_json::json!(2017));
    let error = Lfm3OmniConfig::parse(&json).expect_err("out-of-range eos code refused");
    assert!(error.contains("audio_eos_code"), "{error}");
}

#[test]
fn suppresses_the_four_media_placeholders() {
    let config = parsed();
    assert_eq!(
        suppressed_token_ids(&config),
        vec![125_031, 125_032, 125_030, 125_029]
    );
}

#[test]
fn sanitize_chain_maps_the_hf_layout() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = mlxcel_core::weights::WeightMap::new();
    weights.insert(
        "model.language_model.embed_tokens.weight".into(),
        weight(&[4, 4]),
    );
    weights.insert(
        "model.audio_encoder.lfm.layers.0.conv.conv.weight".into(),
        weight(&[4, 1, 3]),
    );
    weights.insert(
        "model.vision_tower.layers.0.spatial_conv.weight".into(),
        weight(&[4, 1, 3, 3]),
    );
    weights.insert(
        "model.multi_modal_projector.linear_1.weight".into(),
        weight(&[4, 4]),
    );
    let tuned = sanitize_lfm3_omni_weights(weights, false).expect("HF layout sanitizes");

    assert!(tuned.contains_key("language_model.model.embed_tokens.weight"));
    assert!(tuned.contains_key("audio_tower.lfm.layers.0.conv.conv.weight"));
    assert_eq!(
        shape_of(&tuned, "audio_tower.lfm.layers.0.conv.conv.weight"),
        vec![4, 3, 1]
    );
    assert_eq!(
        shape_of(&tuned, "vision_tower.layers.0.spatial_conv.weight"),
        vec![4, 3, 3, 1]
    );
    assert!(tuned.contains_key("multi_modal_projector.linear_1.weight"));
    assert!(!tuned.keys().any(|key| key.starts_with("model.")));
}

#[test]
fn sanitize_chain_passes_the_mlx_layout_through_unchanged() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = mlxcel_core::weights::WeightMap::new();
    weights.insert(
        "language_model.model.embed_tokens.weight".into(),
        weight(&[4, 4]),
    );
    weights.insert(
        "audio_tower.lfm.layers.0.conv.conv.weight".into(),
        weight(&[4, 3, 1]),
    );
    weights.insert(
        "vision_tower.layers.0.spatial_conv.weight".into(),
        weight(&[4, 3, 3, 1]),
    );
    let once = sanitize_lfm3_omni_weights(weights, true).expect("MLX layout sanitizes");
    let mut once_keys: Vec<String> = once.keys().cloned().collect();
    once_keys.sort();
    let audio_shape = shape_of(&once, "audio_tower.lfm.layers.0.conv.conv.weight");
    assert_eq!(audio_shape, vec![4, 3, 1]);
    assert_eq!(
        shape_of(&once, "vision_tower.layers.0.spatial_conv.weight"),
        vec![4, 3, 3, 1]
    );

    // Idempotent: a second pass changes neither key nor shape.
    let twice = sanitize_lfm3_omni_weights(once, true).expect("second pass");
    let mut twice_keys: Vec<String> = twice.keys().cloned().collect();
    twice_keys.sort();
    assert_eq!(once_keys, twice_keys);
    assert_eq!(
        shape_of(&twice, "audio_tower.lfm.layers.0.conv.conv.weight"),
        audio_shape
    );
}
