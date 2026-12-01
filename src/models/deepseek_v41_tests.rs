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
use crate::models::{ModelType, get_model_type};

fn detect(config: &str) -> ModelType {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), config).expect("write config");
    get_model_type(dir.path()).expect("detect")
}

#[test]
fn a_top_level_vlm_config_routes_to_the_vlm() {
    // The VLM checkpoint names the decoder under `text_config` and carries a
    // `vision_config`. With no weight source to contradict it, the config
    // decision stands and detection returns the VLM family.
    let detected = detect(
        r#"{
            "model_type": "deepseek_v41",
            "text_config": {
                "model_type": "deepseek_v41_text",
                "hidden_size": 5120,
                "num_hidden_layers": 40
            },
            "vision_config": {"model_type": "deepseek_v41_vision"}
        }"#,
    );
    assert_eq!(detected, ModelType::DeepSeekV41VLM);
}

/// A `deepseek_v41` VLM config whose checkpoint ships vision tensors loads as
/// the VLM (#2389), and one whose weight map carries only decoder tensors is
/// demoted to the text decoder, the same rule every VLM family uses.
#[test]
fn vision_weights_decide_between_the_vlm_and_the_text_decoder() {
    let config = r#"{
        "model_type": "deepseek_v41",
        "text_config": {"model_type": "deepseek_v41_text"},
        "vision_config": {"hidden_size": 1024}
    }"#;
    assert_eq!(
        detect_with_weight_map(config, "vision.blocks.0.attn.wqkv.weight"),
        ModelType::DeepSeekV41VLM
    );
    assert_eq!(
        detect_with_weight_map(config, "language_model.model.embed_tokens.weight"),
        ModelType::DeepSeekV41
    );
    // A vision-stripped `deepseek_v41` export is the text decoder.
    assert_eq!(
        detect(r#"{"model_type": "deepseek_v41"}"#),
        ModelType::DeepSeekV41
    );
}

fn detect_with_weight_map(config: &str, weight_name: &str) -> ModelType {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), config).expect("write config");
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        format!(r#"{{"weight_map": {{"{weight_name}": "model-00001-of-00001.safetensors"}}}}"#),
    )
    .expect("write index");
    get_model_type(dir.path()).expect("detect")
}

#[test]
fn a_text_only_export_routes_to_the_same_family() {
    let detected = detect(r#"{"model_type": "deepseek_v41_text"}"#);
    assert_eq!(detected, ModelType::DeepSeekV41);
}

#[test]
fn the_nested_text_config_is_merged_before_validation() {
    let raw = r#"{
        "model_type": "deepseek_v41",
        "text_config": {
            "hidden_size": 5120,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "head_dim": 512,
            "q_lora_rank": 1280,
            "o_groups": 8,
            "o_lora_rank": 1024,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "candidate_source_layer_id": 20,
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384006168, 384016682]
        },
        "vision_config": {"hidden_size": 1024}
    }"#;
    let args: ModelArgs = serde_json::from_str(raw).expect("parse");
    assert_eq!(args.hidden_size, 5120);
    assert_eq!(args.engram_layer_ids, vec![1, 14]);
    // `vision_config` is flattened to `vision_*`, as the reference `from_dict`
    // does; the remaining vision keys keep their defaults.
    assert_eq!(args.vision_hidden_size, 1024);
    assert_eq!(args.vision_patch_size, 14);
    assert_eq!(args.image_token_id, 129_264);
    let normalized = args.normalized().expect("valid");
    // 40 layers: [0,0] + eighteen 2s + twenty 1s.
    assert_eq!(normalized.compress_ratios.len(), 40);
    assert_eq!(normalized.compress_ratios[0], 0);
    assert_eq!(normalized.compress_ratios[2], 2);
    assert_eq!(normalized.compress_ratios[39], 1);
}

#[test]
fn an_mtp_tail_in_compress_ratios_is_truncated() {
    let args = ModelArgs {
        num_hidden_layers: 3,
        compress_ratios: vec![0, 2, 2, 2, 2],
        ..ModelArgs::default()
    };
    let normalized = args.normalized().expect("valid");
    assert_eq!(normalized.compress_ratios, vec![0, 2, 2]);
}

#[test]
fn a_source_layer_with_a_zero_ratio_is_refused() {
    let args = ModelArgs {
        num_hidden_layers: 4,
        compress_ratios: vec![0, 0, 0, 0],
        kv_source_layer_ids: vec![2],
        ..ModelArgs::default()
    };
    assert!(args.normalized().is_err());
}

#[test]
fn arch_registry_lists_deepseek_v41_and_its_text_alias() {
    let registry = crate::models::registry::build_architecture_registry("test");
    let family = registry
        .families
        .iter()
        .find(|family| family.id == "deepseek_v41")
        .expect("deepseek_v41 family");
    assert!(family.model_types.contains(&"deepseek_v41"));
    assert!(family.model_types.contains(&"deepseek_v41_text"));
}

#[test]
fn a_candidate_source_below_the_sentinel_is_refused() {
    let args = ModelArgs {
        candidate_source_layer_id: -2,
        ..ModelArgs::default()
    };
    assert!(args.normalized().is_err());
}

#[test]
fn validate_does_not_index_a_short_ratio_table() {
    // `validate` is only reached through `normalized` at load, but it must not
    // panic if called directly on an un-normalized table either.
    let args = ModelArgs {
        num_hidden_layers: 3,
        compress_ratios: vec![2],
        kv_source_layer_ids: vec![2],
        ..ModelArgs::default()
    };
    assert!(args.validate().is_err());
}
