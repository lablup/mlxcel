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

use super::{ModelArgs, V41LayerCache};
use crate::models::{ModelType, get_model_type};

fn detect(config: &str) -> ModelType {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), config).expect("write config");
    get_model_type(dir.path()).expect("detect")
}

#[test]
fn flattened_flash_exports_recover_only_missing_yarn_settings() {
    use serde_json::{Value, json};
    let config = json!({
        "model_type": "deepseek_v41", "hidden_size": 5120, "num_hidden_layers": 40,
        "vision_num_layers": 32, "max_position_embeddings": 1048576,
        "compress_rope_theta": 160000.0, "quantization": {"bits": 4, "group_size": 64}
    });
    let parse = |v| serde_json::from_value::<ModelArgs>(v).unwrap().rope_scaling;
    let yarn = parse(config.clone()).unwrap();
    assert_eq!(yarn.scaling_type.as_deref(), Some("yarn"));
    assert_eq!(yarn.factor, Some(16.0));
    assert_eq!(yarn.original_max_position_embeddings, Some(65536));
    assert_eq!((yarn.beta_fast, yarn.beta_slow), (Some(32.0), Some(1.0)));
    for (key, value) in [
        ("rope_scaling", Value::Null),
        ("rope_parameters", json!({"rope_type": "default"})),
        ("max_position_embeddings", json!(4096)),
        ("text_config", json!({})),
    ] {
        let mut other = config.clone();
        other[key] = value;
        assert!(parse(other).is_none(), "{key}");
    }
    let mut explicit = config;
    explicit["rope_scaling"] = json!({"rope_type":"yarn", "factor": 8});
    assert_eq!(parse(explicit).unwrap().factor, Some(8.0));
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

/// A `rope_parameters` block under `text_config` is lifted too, and its bases
/// win over flat ones (issue #4245).
#[test]
fn nested_text_config_rope_parameters_are_lifted() {
    let args: ModelArgs = serde_json::from_value(serde_json::json!({
        "model_type": "deepseek_v41",
        "text_config": {
            "rope_theta": 500000.0,
            "rope_parameters": {
                "main": {"rope_type": "default", "rope_theta": 20000.0},
                "compress": {"rope_type": "yarn", "rope_theta": 80000.0, "factor": 16.0}
            }
        }
    }))
    .expect("parse");
    assert_eq!(args.rope_theta, 20000.0);
    assert_eq!(args.compress_rope_theta, 80000.0);
    assert_eq!(args.rope_scaling.and_then(|s| s.factor), Some(16.0));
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

/// The lookup and the agreement check are DeepSeek-V4's.
#[test]
fn mlx_vlm_quantization_paths_reach_their_modules() {
    let path = "model.layers.0.mlp.switch_mlp.up_proj";
    let args = |plain: serde_json::Value| {
        let block = serde_json::json!({
            "group_size": 64, "bits": 4,
            path: plain,
            format!("language_model.{path}"): {"group_size": 32, "bits": 8}
        });
        ModelArgs {
            quantization: Some(serde_json::from_value(block).unwrap()),
            ..ModelArgs::default()
        }
    };
    let valid = args(true.into()).normalized().expect("valid");
    assert_eq!(valid.expert_quantization(path), (32, 8, "affine".into()));
    let other = serde_json::json!({"group_size": 64, "bits": 8});
    let err = args(other).normalized().expect_err("refused");
    assert!(err.contains("different parameters"), "{err}");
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

/// A toy V4.1 config with compression and engram (issue #3262). Only the
/// fields the cache transaction cares about are read by the simulated forward
/// below; the geometry is minimal but valid.
fn toy_speculation_config() -> ModelArgs {
    ModelArgs {
        num_hidden_layers: 2,
        compress_ratios: vec![0, 2],
        kv_source_layer_ids: vec![1],
        index_source_layer_ids: vec![1],
        engram_layer_ids: vec![0],
        engram_num_embeddings: vec![512],
        engram_vocab_size: 32,
        sliding_window: 8,
        hc_mult: 2,
        o_groups: 2,
        num_attention_heads: 2,
        head_dim: 32,
        q_lora_rank: 32,
        qk_rope_head_dim: 8,
        o_lora_rank: 4,
        hidden_size: 32,
        moe_intermediate_size: 8,
        n_routed_experts: 2,
        num_experts_per_tok: 1,
        ..ModelArgs::default()
    }
}

/// Advance one cache by a token the way a forward would: append the window
/// row, close a compressed group on the layer's ratio boundary, and extend the
/// engram history.
fn advance_cache(cache: &mut V41LayerCache, args: &ModelArgs, step: i32) {
    let dimension = args.head_dim as i32;
    let row: Vec<f32> = (0..dimension)
        .map(|i| ((i + step * 3) % 17) as f32 * 0.01)
        .collect();
    cache.update_window(&mlxcel_core::from_slice_f32(&row, &[1, 1, dimension]));
    let ratio = args.compress_ratios[1] as i32;
    if ratio > 0 && step % ratio == 0 {
        let compressed = mlxcel_core::from_slice_f32(&row, &[1, 1, dimension]);
        cache.compress_kv = Some(match cache.compress_kv.take() {
            Some(previous) => mlxcel_core::concatenate(&previous, &compressed, 1),
            None => compressed,
        });
        let pending = mlxcel_core::from_slice_f32(&row, &[1, 1, dimension]);
        cache.pending_kv = Some(pending);
        let gate = mlxcel_core::from_slice_f32(&[step as f32 * 0.01], &[1, 1, 1]);
        cache.pending_gate = Some(gate);
        cache.index_k = Some(mlxcel_core::from_slice_f32(&row, &[1, 1, dimension]));
    }
    cache.engram_history.push_tokens(&[i64::from(step) + 1]);
}

/// Committing a 4-token speculation transaction must leave the cache exactly
/// where a plain forward over the same number of tokens would (issue #3262).
/// The toy config has a compression ratio and an engram layer, so every field
/// the snapshot restores is exercised.
#[test]
fn speculation_commit_equals_shorter_forward() {
    let args = toy_speculation_config();
    let window = args.sliding_window as i32;
    for accepted in 0..=4 {
        let mut speculative = V41LayerCache::new(window);
        speculative
            .start_speculation(4)
            .expect("open the transaction");
        for step in 0..4 {
            advance_cache(&mut speculative, &args, step);
            speculative
                .record_speculation_step()
                .expect("record the step");
        }
        speculative
            .commit_speculation(accepted)
            .expect("commit the accepted prefix");

        let mut plain = V41LayerCache::new(window);
        for step in 0..accepted as i32 {
            advance_cache(&mut plain, &args, step);
        }
        assert!(
            speculative.state_matches(&plain),
            "committing {accepted} of 4 tokens must equal a plain forward over {accepted}"
        );
        assert_eq!(speculative.offset, accepted as i32);
    }
}

#[test]
fn speculation_rejects_a_nested_start_and_an_out_of_range_commit() {
    let args = toy_speculation_config();
    let mut cache = V41LayerCache::new(args.sliding_window as i32);
    cache.start_speculation(4).expect("open");
    let err = cache.start_speculation(4).expect_err("nested start");
    assert!(err.contains("already active"), "{err}");
    for step in 0..4 {
        advance_cache(&mut cache, &args, step);
        cache.record_speculation_step().expect("record");
    }
    let err = cache.commit_speculation(5).expect_err("out of range");
    assert!(err.contains("outside 0..=4"), "{err}");
    // The failed commit must not consume the transaction: a valid commit still
    // works and lands on the accepted prefix.
    cache.commit_speculation(2).expect("commit 2");
    let mut plain = V41LayerCache::new(args.sliding_window as i32);
    for step in 0..2 {
        advance_cache(&mut plain, &args, step);
    }
    assert!(cache.state_matches(&plain));

    // Aborting a fresh transaction restores the pre-transaction state.
    let mut aborted = V41LayerCache::new(args.sliding_window as i32);
    aborted.start_speculation(3).expect("open");
    advance_cache(&mut aborted, &args, 0);
    aborted.record_speculation_step().expect("record");
    aborted.abort_speculation().expect("abort");
    assert!(aborted.state_matches(&V41LayerCache::new(args.sliding_window as i32)));
}

#[test]
fn bounded_prefill_uses_the_same_window_after_each_chunk_boundary() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dtype = mlxcel_core::dtype::FLOAT32;
    let q = mlxcel_core::zeros(&[1, 5, 1, 32], dtype);
    let keys = mlxcel_core::from_slice_f32(&[1., 2., 3., 4., 5., 6., 7.], &[1, 7, 1]);
    let keys = mlxcel_core::broadcast_to(&keys, &[1, 7, 32]);
    let sinks = mlxcel_core::zeros(&[1], dtype);
    let pool = mlxcel_core::full_f32(&[1, 1, 32], 9., dtype);
    let selected = mlxcel_core::from_slice_i32(&[-1, 0, -1, 0, -1], &[1, 5, 1]);
    for compressed in [false, true] {
        let selected_pool = compressed.then_some((&*pool, &*selected));
        let out = super::attention::attend_window(&q, &keys, 2, selected_pool, &sinks, 1.);
        let values = mlxcel_core::utils::array_to_vec_f32(&out);
        for (row, lanes) in values.chunks_exact(32).enumerate() {
            // With zero queries each visible row and the zero-valued sink
            // get equal probability. The two window rows start at 2 and 3.
            let expected = if compressed && row % 2 == 1 {
                (5. + 2. * row as f32 + 9.) / 4.
            } else {
                (5. + 2. * row as f32) / 3.
            };
            assert!(lanes.iter().all(|&v| (v - expected).abs() < 1e-5));
        }
    }
}

#[test]
fn attention_rounds_the_input_of_the_grouped_output_projection() {
    use super::attention::{SharedState, V41Attention};
    use mlxcel_core::weights::WeightMap;

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = ModelArgs {
        num_attention_heads: 1,
        head_dim: 32,
        qk_rope_head_dim: 2,
        o_groups: 1,
        o_lora_rank: 1,
        compress_ratios: vec![0],
        kv_source_layer_ids: vec![],
        index_source_layer_ids: vec![],
        ..Default::default()
    };
    let mut weights = WeightMap::new();
    let mut put = |key: &str, shape: &[i32], values: &[f32]| {
        weights.insert(
            format!("attn.{key}"),
            mlxcel_core::from_slice_f32(values, shape),
        );
    };
    put("q_a_proj.weight", &[1, 1], &[0.0]);
    put("q_a_norm.weight", &[1], &[1.0]);
    put("q_b_proj.weight", &[32, 1], &[0.0; 32]);
    put("kv_proj.weight", &[32, 1], &[1.0; 32]);
    put("kv_norm.weight", &[32], &[1.0; 32]);
    put("sinks", &[1], &[2.0_f32.ln()]);
    let mut first_lane = [0.0; 32];
    first_lane[0] = 3.125;
    put("o_a_proj.weight", &[1, 1, 32], &first_lane);
    put("o_b_proj.weight", &[1, 1], &[1.0]);

    let attention = V41Attention::from_weights(&weights, &args, "attn", 0).unwrap();
    let x = mlxcel_core::from_slice_f32(&[1.0], &[1, 1, 1]);
    let out = attention.forward(
        &x,
        0,
        &mut V41LayerCache::new(8),
        &mut SharedState::default(),
    );
    // The sink leaves 1/3 in each lane. Rounding before wo_a gives
    // 0.34375 * 3.125, which rounds to 1.125 at wo_b. Skipping it gives 1.0.
    assert_eq!(mlxcel_core::utils::array_to_vec_f32(&out), [1.125]);
}
