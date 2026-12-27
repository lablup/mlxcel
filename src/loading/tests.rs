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

use super::{
    Qwen35VlmKind, context_window_from_config, conv1d_weight_is_channel_last,
    conv2d_weight_is_channel_last, cuda_graph_hazard_cleared_on, model_path_str,
    parse_eos_token_ids, qwen35_vlm_kind, read_eos_token_ids, read_hidden_size,
    read_model_context_window, read_vocab_size, require_qwen35_vlm_kind, resolve_model_dir,
};
use crate::model_metadata::{
    DirectoryLoadRoute, ModelCapabilities, ModelKind, ModelLoadPolicy, WeightLoadRoute,
    directory_load_route, is_ministral3_config, is_mistral4_config, is_vlm_model_type,
    model_capabilities, model_load_policy, static_model_descriptor, weight_load_route,
};
use crate::models::ModelType;
use serde_json::json;
#[cfg(unix)]
use std::ffi::OsString;
use std::fs;
#[cfg(unix)]
use std::os::unix::ffi::OsStringExt;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_path(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("mlxcel_loader_test_{name}_{nanos}"))
}

#[test]
fn parse_eos_token_ids_supports_single_number() {
    let config = json!({ "eos_token_id": 42 });
    assert_eq!(parse_eos_token_ids(&config), vec![42]);
}

#[test]
fn parse_eos_token_ids_supports_number_arrays() {
    let config = json!({ "eos_token_id": [1, 2, 3] });
    assert_eq!(parse_eos_token_ids(&config), vec![1, 2, 3]);
}

#[test]
fn parse_eos_token_ids_ignores_invalid_entries() {
    let config = json!({ "eos_token_id": [7, "bad", null, 9] });
    assert_eq!(parse_eos_token_ids(&config), vec![7, 9]);
}

#[test]
fn context_window_reads_top_level_max_position_embeddings() {
    let config = json!({ "max_position_embeddings": 32768 });
    assert_eq!(context_window_from_config(&config), Some(32768));
}

#[test]
fn context_window_prefers_nested_text_config_for_vlm() {
    // VLM layout: the language-model context length lives under `text_config`.
    let config = json!({
        "text_config": { "max_position_embeddings": 131072 },
        "max_position_embeddings": 4096
    });
    assert_eq!(context_window_from_config(&config), Some(131072));
}

#[test]
fn context_window_falls_back_to_top_level_when_text_config_lacks_key() {
    let config = json!({
        "text_config": { "hidden_size": 2048 },
        "max_position_embeddings": 8192
    });
    assert_eq!(context_window_from_config(&config), Some(8192));
}

#[test]
fn context_window_supports_alternate_keys() {
    assert_eq!(
        context_window_from_config(&json!({ "n_positions": 2048 })),
        Some(2048)
    );
    assert_eq!(
        context_window_from_config(&json!({ "max_sequence_length": 16384 })),
        Some(16384)
    );
}

#[test]
fn context_window_is_none_when_absent_or_zero() {
    assert_eq!(
        context_window_from_config(&json!({ "hidden_size": 4096 })),
        None
    );
    assert_eq!(
        context_window_from_config(&json!({ "max_position_embeddings": 0 })),
        None
    );
}

#[test]
fn context_window_reads_block_size_for_lille_130m_only() {
    // Lille 130M names its context length `block_size` (512 on the published
    // checkpoints), in either `model_type` spelling.
    for model_type in ["lille-130m", "lille_130m", "Lille-130M"] {
        assert_eq!(
            context_window_from_config(&json!({ "model_type": model_type, "block_size": 512 })),
            Some(512),
            "{model_type}"
        );
    }
    // The key name is generic: any other config keeps ignoring it.
    assert_eq!(
        context_window_from_config(&json!({ "model_type": "llama", "block_size": 512 })),
        None
    );
    assert_eq!(
        context_window_from_config(&json!({ "block_size": 512 })),
        None
    );
    // An explicit standard key still wins, and a zero block_size is no limit.
    assert_eq!(
        context_window_from_config(&json!({
            "model_type": "lille-130m", "block_size": 512, "max_position_embeddings": 1024
        })),
        Some(1024)
    );
    assert_eq!(
        context_window_from_config(&json!({ "model_type": "lille-130m", "block_size": 0 })),
        None
    );
}

#[test]
fn read_model_context_window_tolerates_non_standard_json_tokens() {
    // Nemotron Nano's config carries `time_step_limit: [0.0, Infinity]`, which
    // strict JSON rejects. The reader must still report the declared context
    // length instead of falling back to the 4096-token default (#4207).
    let model_dir = temp_path("context_window_non_standard_json");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{ "max_position_embeddings": 262144, "time_step_limit": [0.0, Infinity] }"#,
    )
    .unwrap();

    assert_eq!(read_model_context_window(&model_dir), Some(262144));

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn read_model_context_window_returns_none_for_missing_file() {
    let missing_dir = temp_path("missing_config_json");
    assert_eq!(read_model_context_window(&missing_dir), None);
}

#[test]
fn read_model_context_window_reads_config_json() {
    let model_dir = temp_path("context_window_config");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{ "max_position_embeddings": 40960 }"#,
    )
    .unwrap();

    assert_eq!(read_model_context_window(&model_dir), Some(40960));

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn read_vocab_size_reads_top_level_then_text_config() {
    let model_dir = temp_path("vocab_size_top_level");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{ "model_type": "qwen3", "vocab_size": 151936 }"#,
    )
    .unwrap();
    assert_eq!(read_vocab_size(&model_dir), Some(151936));
    fs::write(
        model_dir.join("config.json"),
        r#"{ "model_type": "gemma3", "text_config": { "vocab_size": 262208 } }"#,
    )
    .unwrap();
    assert_eq!(read_vocab_size(&model_dir), Some(262208));
    fs::write(model_dir.join("config.json"), r#"{ "model_type": "x" }"#).unwrap();
    assert_eq!(read_vocab_size(&model_dir), None);
    fs::remove_dir_all(&model_dir).unwrap();
    assert_eq!(read_vocab_size(&model_dir), None);
}

/// `text_config` wins over the top level (a VLM's top-level `hidden_size`
/// may describe another tower); a missing or zero size is `None` (#2716).
#[test]
fn read_hidden_size_reads_text_config_then_top_level() {
    let model_dir = temp_path("hidden_size_precedence");
    fs::create_dir_all(&model_dir).unwrap();
    for (config, want) in [
        (r#"{ "hidden_size": 2048 }"#, Some(2048)),
        (
            r#"{ "hidden_size": 1152, "text_config": { "hidden_size": 2560 } }"#,
            Some(2560),
        ),
        (r#"{ "hidden_size": 4096, "text_config": {} }"#, Some(4096)),
        (r#"{ "hidden_size": 0, "clamp": Infinity }"#, None),
        (r#"{ "model_type": "x" }"#, None),
    ] {
        fs::write(model_dir.join("config.json"), config).unwrap();
        assert_eq!(read_hidden_size(&model_dir), want, "{config}");
    }
    fs::remove_dir_all(&model_dir).unwrap();
    assert_eq!(read_hidden_size(&model_dir), None);
}

#[test]
fn read_vocab_size_tolerates_non_standard_json_tokens() {
    // Several published configs carry `Infinity` / `NaN` (for example a
    // soft-cap or a clamp value). The other config.json readers sanitize
    // them; without that this reader returned `None` and the remote
    // pipeline coordinator silently skipped the logits vocab check.
    let model_dir = temp_path("vocab_size_non_standard_json");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{ "model_type": "qwen3", "vocab_size": 151936, "clamp": Infinity, "eps": NaN }"#,
    )
    .unwrap();
    assert_eq!(read_vocab_size(&model_dir), Some(151936));
    fs::remove_dir_all(&model_dir).unwrap();
}

#[test]
fn read_eos_token_ids_returns_empty_for_missing_file() {
    let missing_dir = temp_path("missing_generation_config");
    assert!(read_eos_token_ids(&missing_dir).is_empty());
}

#[test]
fn read_eos_token_ids_reads_generation_config() {
    let model_dir = temp_path("generation_config");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("generation_config.json"),
        r#"{ "eos_token_id": [10, 11] }"#,
    )
    .unwrap();

    assert_eq!(read_eos_token_ids(&model_dir), vec![10, 11]);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn read_eos_token_ids_falls_back_to_tokenizer_config_ids() {
    let model_dir = temp_path("tokenizer_config_eos_id");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("tokenizer_config.json"),
        r#"{ "eos_token_id": [20, 21] }"#,
    )
    .unwrap();

    assert_eq!(read_eos_token_ids(&model_dir), vec![20, 21]);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn read_eos_token_ids_resolves_tokenizer_config_eos_token_content() {
    let model_dir = temp_path("tokenizer_config_eos_token");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("tokenizer_config.json"),
        r#"{
            "eos_token": { "content": "<|end|>" },
            "added_tokens_decoder": {
                "30": { "content": "<|pad|>" },
                "31": { "content": "<|end|>" }
            }
        }"#,
    )
    .unwrap();

    assert_eq!(read_eos_token_ids(&model_dir), vec![31]);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn read_eos_token_ids_lists_generation_config_ids_before_tokenizer_config_ids() {
    let model_dir = temp_path("generation_precedence");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("generation_config.json"),
        r#"{ "eos_token_id": [10, 11] }"#,
    )
    .unwrap();
    fs::write(
        model_dir.join("tokenizer_config.json"),
        r#"{ "eos_token_id": [20, 21] }"#,
    )
    .unwrap();

    // Union in priority order since #2384, not the first non-empty source.
    assert_eq!(read_eos_token_ids(&model_dir), vec![10, 11, 20, 21]);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn read_eos_token_ids_falls_back_to_model_config() {
    let model_dir = temp_path("config_json_eos");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), r#"{ "eos_token_id": 40 }"#).unwrap();

    assert_eq!(read_eos_token_ids(&model_dir), vec![40]);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn resolve_model_dir_uses_parent_for_model_files() {
    let model_dir = temp_path("model_dir");
    fs::create_dir_all(&model_dir).unwrap();
    let model_file = model_dir.join("model.safetensors");
    fs::write(&model_file, b"").unwrap();

    assert_eq!(resolve_model_dir(&model_file), model_dir);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn resolve_model_dir_keeps_directory_paths() {
    let model_dir = temp_path("directory_passthrough");
    fs::create_dir_all(&model_dir).unwrap();

    assert_eq!(resolve_model_dir(&model_dir), model_dir);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn model_path_str_accepts_utf8_paths() {
    let model_dir = temp_path("utf8_path");
    fs::create_dir_all(&model_dir).unwrap();

    assert_eq!(
        model_path_str(&model_dir).unwrap(),
        model_dir.to_str().unwrap()
    );

    fs::remove_dir_all(model_dir).unwrap();
}

#[cfg(unix)]
#[test]
fn model_path_str_rejects_non_utf8_paths() {
    let path = PathBuf::from(OsString::from_vec(vec![0xff, b'm', b'o', b'd', b'e', b'l']));
    let err = model_path_str(&path).unwrap_err().to_string();
    assert!(err.contains("invalid UTF-8"));
}

#[test]
fn is_ministral3_config_detects_nested_model_type() {
    let config = json!({
        "text_config": {
            "model_type": "ministral3"
        }
    });

    assert!(is_ministral3_config(&config));
}

#[test]
fn is_ministral3_config_returns_false_without_matching_text_model() {
    let config = json!({
        "text_config": {
            "model_type": "llama"
        }
    });

    assert!(!is_ministral3_config(&config));
}

#[test]
fn qwen35_vlm_kind_matches_supported_model_types() {
    assert_eq!(
        qwen35_vlm_kind(ModelType::Qwen35VLM),
        Some(Qwen35VlmKind::Dense)
    );
    assert_eq!(
        qwen35_vlm_kind(ModelType::Qwen35MoeVLM),
        Some(Qwen35VlmKind::Moe)
    );
    assert_eq!(qwen35_vlm_kind(ModelType::Qwen35), None);
}

#[test]
fn require_qwen35_vlm_kind_rejects_non_vlm_variants() {
    let err = require_qwen35_vlm_kind(ModelType::Qwen35)
        .unwrap_err()
        .to_string();
    assert!(err.contains("Expected a Qwen3.5 VLM variant"));
}

#[test]
fn is_vlm_model_type_distinguishes_multimodal_variants() {
    assert!(is_vlm_model_type(ModelType::Qwen3VL));
    assert!(is_vlm_model_type(ModelType::LlavaVLM));
    assert!(is_vlm_model_type(ModelType::Gemma4VLM));
    assert!(!is_vlm_model_type(ModelType::Qwen35));
    assert!(!is_vlm_model_type(ModelType::Llama));
}

#[test]
fn model_capabilities_distinguish_kind_and_adapter_support() {
    assert_eq!(
        model_capabilities(ModelType::Llama),
        ModelCapabilities {
            kind: ModelKind::Text,
            adapter_unsupported_message: None,
        }
    );

    let qwen_vl = model_capabilities(ModelType::Qwen3VL);
    assert_eq!(qwen_vl.kind, ModelKind::Vlm);
    assert!(qwen_vl.adapter_unsupported_message.is_some());

    let gemma4 = model_capabilities(ModelType::Gemma4);
    assert_eq!(gemma4.kind, ModelKind::Text);
    assert_eq!(gemma4.adapter_unsupported_message, None);

    let gemma4_vlm = model_capabilities(ModelType::Gemma4VLM);
    assert_eq!(gemma4_vlm.kind, ModelKind::Vlm);
    assert!(gemma4_vlm.adapter_unsupported_message.is_some());
}

#[test]
fn directory_load_route_handles_mistral3_text_subtype() {
    let config = json!({
        "text_config": {
            "model_type": "ministral3"
        }
    });

    assert_eq!(
        directory_load_route(ModelType::Mistral3, Some(&config)).unwrap(),
        DirectoryLoadRoute::Mistral3TextWrapper
    );
}

#[test]
fn directory_load_route_handles_mistral3_llama_fallback() {
    let config = json!({
        "text_config": {
            "model_type": "llama"
        }
    });

    assert_eq!(
        directory_load_route(ModelType::Mistral3, Some(&config)).unwrap(),
        DirectoryLoadRoute::Mistral3LlamaFallback
    );
}

#[test]
fn directory_load_route_distinguishes_vlm_nonstandard_and_config_backed() {
    assert_eq!(
        directory_load_route(ModelType::Qwen3VL, None).unwrap(),
        DirectoryLoadRoute::Vlm
    );
    assert_eq!(
        directory_load_route(ModelType::Qwen35, None).unwrap(),
        DirectoryLoadRoute::Nonstandard
    );
    assert_eq!(
        directory_load_route(ModelType::Llama, None).unwrap(),
        DirectoryLoadRoute::ConfigBacked
    );
}

#[test]
fn weight_load_route_distinguishes_loader_strategies() {
    assert_eq!(
        weight_load_route(ModelType::Mistral3).unwrap(),
        WeightLoadRoute::LlamaFamily
    );
    assert_eq!(
        weight_load_route(ModelType::Gemma3n).unwrap(),
        WeightLoadRoute::Special
    );
    assert_eq!(
        weight_load_route(ModelType::Qwen3).unwrap(),
        WeightLoadRoute::ConfigBacked
    );
}

#[test]
fn model_load_policy_combines_routes_and_capabilities() {
    let text_policy = model_load_policy(ModelType::Qwen35, None).unwrap();
    assert_eq!(
        text_policy,
        ModelLoadPolicy {
            descriptor: static_model_descriptor(ModelType::Qwen35),
            capabilities: ModelCapabilities {
                kind: ModelKind::Text,
                adapter_unsupported_message: None,
            },
            directory_route: DirectoryLoadRoute::Nonstandard,
            weight_route: Some(WeightLoadRoute::Special),
        }
    );

    let vlm_policy = model_load_policy(ModelType::Qwen3VL, None).unwrap();
    assert_eq!(vlm_policy.capabilities.kind, ModelKind::Vlm);
    assert_eq!(vlm_policy.directory_route, DirectoryLoadRoute::Vlm);
    assert_eq!(vlm_policy.weight_route, None);
}

#[test]
fn model_load_policy_handles_mistral3_text_wrapper_config() {
    let config = json!({
        "text_config": {
            "model_type": "ministral3"
        }
    });

    let policy = model_load_policy(ModelType::Mistral3, Some(&config)).unwrap();
    assert_eq!(policy.capabilities.kind, ModelKind::Text);
    assert_eq!(
        policy.directory_route,
        DirectoryLoadRoute::Mistral3TextWrapper
    );
    assert_eq!(policy.weight_route, Some(WeightLoadRoute::LlamaFamily));
}

#[test]
fn is_mistral4_config_detects_nested_model_type() {
    let config = json!({
        "text_config": {
            "model_type": "mistral4"
        }
    });

    assert!(is_mistral4_config(&config));
}

#[test]
fn is_mistral4_config_returns_false_without_matching_text_model() {
    let config = json!({
        "text_config": {
            "model_type": "llama"
        }
    });

    assert!(!is_mistral4_config(&config));
}

#[test]
fn directory_load_route_handles_mistral3_mistral4_subtype() {
    let config = json!({
        "text_config": {
            "model_type": "mistral4"
        }
    });

    assert_eq!(
        directory_load_route(ModelType::Mistral3, Some(&config)).unwrap(),
        DirectoryLoadRoute::Mistral3Mistral4Wrapper
    );
}

#[test]
fn model_load_policy_handles_mistral3_mistral4_wrapper_config() {
    let config = json!({
        "text_config": {
            "model_type": "mistral4"
        }
    });

    let policy = model_load_policy(ModelType::Mistral3, Some(&config)).unwrap();
    assert_eq!(policy.capabilities.kind, ModelKind::Text);
    assert_eq!(
        policy.directory_route,
        DirectoryLoadRoute::Mistral3Mistral4Wrapper
    );
    assert_eq!(policy.weight_route, Some(WeightLoadRoute::LlamaFamily));
}

#[test]
fn conv2d_weight_is_channel_last_detects_mlx_layout() {
    // MLX channel-last [out, kH, kW, in]: out dominates and kernels are square.
    assert!(conv2d_weight_is_channel_last(&[128, 3, 3, 1]));
    assert!(conv2d_weight_is_channel_last(&[32, 3, 3, 128]));
    // PyTorch [out, in, kH, kW]: in breaks dim1 == dim2 (or out >= dim1).
    assert!(!conv2d_weight_is_channel_last(&[128, 1, 3, 3]));
    assert!(!conv2d_weight_is_channel_last(&[32, 128, 3, 3]));
    // Non-4D shapes are never treated as conv2d channel-last.
    assert!(!conv2d_weight_is_channel_last(&[128, 3, 3]));
    assert!(!conv2d_weight_is_channel_last(&[4, 4]));
}

#[test]
fn conv1d_weight_is_channel_last_detects_depthwise_mlx_layout() {
    // MLX depthwise [out, kW, in=1]: trailing in dim is 1.
    assert!(conv1d_weight_is_channel_last(&[1024, 5, 1]));
    // PyTorch depthwise [out, in=1, kW]: middle in dim is 1, kW > 1.
    assert!(!conv1d_weight_is_channel_last(&[1024, 1, 5]));
    // A regular conv1d [out, in, kW] with in, kW > 1 is treated as PyTorch.
    assert!(!conv1d_weight_is_channel_last(&[4, 8, 3]));
    // Non-3D shapes are never treated as depthwise conv1d channel-last.
    assert!(!conv1d_weight_is_channel_last(&[1024, 5, 1, 1]));
    assert!(!conv1d_weight_is_channel_last(&[4, 4]));
}

#[test]
fn oxr_context_window_uses_decoder_limit_for_both_config_spellings() {
    for key in ["llm_config", "text_config"] {
        let config = json!({"model_type":"oxr", "max_position_embeddings":40960,
                            key: {"max_position_embeddings":32768}});
        assert_eq!(context_window_from_config(&config), Some(32768));
    }
}

#[test]
fn gemma4_cuda_graph_hazard_is_cleared_only_on_compute_capability_10() {
    // B200 (10.0) and B300 (10.3) keep capture on.
    assert!(cuda_graph_hazard_cleared_on(Some((10, 0))));
    assert!(cuda_graph_hazard_cleared_on(Some((10, 3))));
    // GB10 (12.1), where #688 was observed, and everything else stays off.
    assert!(!cuda_graph_hazard_cleared_on(Some((12, 1))));
    assert!(!cuda_graph_hazard_cleared_on(Some((12, 0))));
    assert!(!cuda_graph_hazard_cleared_on(Some((9, 0))));
    assert!(!cuda_graph_hazard_cleared_on(Some((8, 0))));
    // Metal, ROCm and CPU builds report no CUDA capability.
    assert!(!cuda_graph_hazard_cleared_on(None));
}

#[cfg(feature = "cuda")]
#[test]
fn mistral3_adapter_releases_stacks_on_missing_attention() {
    use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
    use mlxcel_core::memory::{active_memory, cache_memory, peak_memory, reset_peak_memory};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !mlxcel_core::default_device_is_gpu() || gpu_backend_kind() != GpuBackendKind::Cuda {
        eprintln!("skipping: needs a CUDA GPU");
        return;
    }
    let config = json!({"model_type":"mistral3","text_config":{
        "model_type":"mistral4","vocab_size":32,"hidden_size":64,
        "intermediate_size":32,"moe_intermediate_size":32,"first_k_dense_replace":0,
        "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,
        "rms_norm_eps":1e-5,"kv_lora_rank":4,"qk_rope_head_dim":2,
        "qk_nope_head_dim":2,"v_head_dim":4,"n_routed_experts":2,"num_experts_per_tok":1
    }});
    let mut weights = mlxcel_core::weights::WeightMap::new();
    let prefix = "language_model.model";
    weights.insert(
        format!("{prefix}.embed_tokens.weight"),
        mlxcel_core::full_f32(&[32, 64], 1.0, mlxcel_core::dtype::BFLOAT16),
    );
    for e in 0..2 {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let shape = if proj == "down_proj" {
                [64, 32]
            } else {
                [32, 64]
            };
            weights.insert(
                format!("{prefix}.layers.0.mlp.experts.{e}.{proj}.weight"),
                mlxcel_core::full_f32(&shape, 1.0, mlxcel_core::dtype::BFLOAT16),
            );
        }
    }
    mlxcel_core::synchronize_default();
    mlxcel_core::clear_memory_cache();
    let base = active_memory();
    reset_peak_memory();
    let err = super::load_llama_family_from_weights(
        ModelType::Mistral3,
        std::path::Path::new("."),
        &config.to_string(),
        &config,
        &mut weights,
    )
    .err()
    .expect("incomplete layer");
    assert!(format!("{err:#}").contains("layers.0"), "{err:#}");
    mlxcel_core::synchronize_default();
    assert!(peak_memory() >= base + 3 * 2 * 64 * 32 * 2);
    assert!(weights.is_empty());
    assert_eq!(cache_memory(), 0);
}
