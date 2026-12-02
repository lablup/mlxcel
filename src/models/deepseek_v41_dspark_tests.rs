// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! DeepSeek-V4.1 DSpark drafter tests (issue #3262).

use std::path::Path;

use mlxcel_core::drafter::dflash::markov::VanillaMarkovHead;
use mlxcel_core::drafter::{
    DrafterError, DrafterKind, is_deepseek_v41_dspark_dir, load_drafter, resolve_drafter_kind,
};
use mlxcel_core::weights::WeightMap;

use super::{DeepseekV41DsparkConfig, sanitize_dspark_weights};

/// The published `mlx-community/DeepSeek-V4.1-Flash-MLX-2bit` values the
/// issue pins.
fn published_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 129280,
            "hidden_size": 5120,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "head_dim": 512,
            "q_lora_rank": 1280,
            "qk_rope_head_dim": 64,
            "o_groups": 8,
            "o_lora_rank": 1024,
            "moe_intermediate_size": 2304,
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
            "sliding_window": 128,
            "num_nextn_predict_layers": 3,
            "dspark_block_size": 5,
            "dspark_noise_token_id": 128799,
            "dspark_target_layer_ids": [37, 38, 39],
            "dspark_markov_rank": 256,
            "dspark_n_routed_experts": 128,
            "dspark_num_experts_per_tok": 3
        }
    })
}

#[test]
fn config_derives_block_and_runtime_width() {
    let config = DeepseekV41DsparkConfig::from_json(&published_config()).expect("config");
    assert_eq!(config.stages, 3);
    // The trained width is `dspark_block_size + 1` (one anchor plus five
    // proposals); the runtime default narrows that to two rows.
    assert_eq!(config.verify_block, 6);
    assert_eq!(config.runtime_block, 2);
    assert_eq!(config.mask_token_id, 128799);
    assert_eq!(config.target_layer_ids, vec![37, 38, 39]);
    assert_eq!(config.markov_rank, 256);
    // The one-layer draft copy overrides the expert counts and drops every
    // compression/engram source.
    assert_eq!(config.draft.num_hidden_layers, 1);
    assert_eq!(config.draft.compress_ratios, vec![0]);
    assert_eq!(config.draft.n_routed_experts, 128);
    assert_eq!(config.draft.num_experts_per_tok, 3);
    assert!(config.draft.kv_source_layer_ids.is_empty());
    assert!(config.draft.index_source_layer_ids.is_empty());
    assert!(config.draft.engram_layer_ids.is_empty());

    // An explicit runtime width wins over the `min(2, block)` default.
    let mut overridden = published_config();
    overridden["text_config"]["runtime_block_size"] = serde_json::json!(4);
    let config = DeepseekV41DsparkConfig::from_json(&overridden).expect("config");
    assert_eq!(config.runtime_block, 4);
}

/// A small but valid V4.1 geometry for the sanitize and Markov tests.
fn toy_config(stages: usize) -> serde_json::Value {
    serde_json::json!({
        "model_type": "deepseek_v41_text",
        "vocab_size": 16,
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "head_dim": 32,
        "q_lora_rank": 32,
        "qk_rope_head_dim": 8,
        "o_groups": 2,
        "o_lora_rank": 4,
        "moe_intermediate_size": 8,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "sliding_window": 8,
        "hc_mult": 2,
        "num_nextn_predict_layers": stages,
        "dspark_block_size": 3,
        "dspark_noise_token_id": 15,
        "dspark_target_layer_ids": [1, 2],
        "dspark_markov_rank": 4,
        "dspark_n_routed_experts": 2,
        "dspark_num_experts_per_tok": 1
    })
}

fn f32_tensor(shape: &[i32], salt: usize) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let n: i32 = shape.iter().product();
    let values: Vec<f32> = (0..n)
        .map(|i| (((i + salt as i32 * 7) % 13) as f32 - 6.0) * 0.01)
        .collect();
    mlxcel_core::from_slice_f32(&values, shape)
}

#[test]
fn sanitize_maps_stages_and_drops_confidence_head() {
    let config = DeepseekV41DsparkConfig::from_json(&toy_config(2)).expect("config");
    let (hidden, moe, q_lora, wo_rows, wo_cols) = (32, 8, 32, 8, 32);
    let mut raw: WeightMap = WeightMap::new();
    let mut salt = 1;
    for stage in 0..2 {
        raw.insert(
            format!("mtp.{stage}.attn.wq_a.weight"),
            f32_tensor(&[q_lora, hidden], salt),
        );
        salt += 1;
        raw.insert(
            format!("mtp.{stage}.attn.wo_a.weight"),
            f32_tensor(&[wo_rows, wo_cols], salt),
        );
        salt += 1;
        raw.insert(
            format!("mtp.{stage}.ffn.gate.weight"),
            mlxcel_core::astype(&f32_tensor(&[2, hidden], salt), mlxcel_core::dtype::FLOAT16),
        );
        salt += 1;
        for expert in 0..2 {
            for name in ["w1", "w2", "w3"] {
                raw.insert(
                    format!("mtp.{stage}.ffn.experts.{expert}.{name}.weight"),
                    f32_tensor(&[moe, hidden], salt),
                );
                salt += 1;
            }
        }
        raw.insert(
            format!("mtp.{stage}.confidence_head.proj.weight"),
            f32_tensor(&[1, hidden], salt),
        );
        salt += 1;
    }
    // The Markov head is global in the drafter; it lives under the last stage
    // on the published pack.
    raw.insert(
        "mtp.1.markov_head.embed.weight".to_string(),
        f32_tensor(&[16, 4], salt),
    );
    raw.insert(
        "mtp.1.markov_head.head.weight".to_string(),
        f32_tensor(&[16, 4], salt),
    );

    raw.insert(format!("mtp.{}.unused", usize::MAX), f32_tensor(&[1], salt));
    let out = sanitize_dspark_weights(&raw, &config).expect("sanitize");

    assert!(out.contains_key("stages.0.self_attn.q_a_proj.weight"));
    assert!(out.contains_key("stages.1.self_attn.q_a_proj.weight"));
    assert!(
        !out.keys().any(|key| key.contains("confidence_head")),
        "the unused confidence head must be dropped"
    );
    // The flattened 2-D `wo_a` plane becomes one plane per output group.
    let wo = out
        .get("stages.0.self_attn.o_a_proj.weight")
        .expect("grouped wo_a");
    assert_eq!(mlxcel_core::array_shape(wo), vec![2, 4, 32]);
    // Per-expert planes are stacked over the 2 experts.
    let stacked = out
        .get("stages.0.mlp.switch_mlp.gate_proj.weight")
        .expect("stacked gate");
    assert_eq!(mlxcel_core::array_shape(stacked), vec![2, 8, 32]);
    // The router is promoted to f32 exactly once.
    assert_eq!(
        mlxcel_core::array_dtype(out.get("stages.0.mlp.gate.weight").expect("router")),
        mlxcel_core::dtype::FLOAT32
    );
    // The Markov head is unprefixed and renamed to the two factors.
    assert!(out.contains_key("markov_head.markov_w1.weight"));
    assert!(out.contains_key("markov_head.markov_w2.weight"));
    assert!(!out.keys().any(|key| key.starts_with("mtp.")));
}

#[test]
fn quantized_markov_head_loads_without_cast() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = DeepseekV41DsparkConfig::from_json(&toy_config(1)).expect("config");
    let (vocab, rank) = (16, 32);
    let w1 = f32_tensor(&[vocab as i32, rank as i32], 3);
    let w2 = f32_tensor(&[vocab as i32, rank as i32], 5);
    let group_size = 32;
    let bits = 8;

    let quantized = |weight: &mlxcel_core::MlxArray| {
        let packed = mlxcel_core::quantize_weights(weight, group_size, bits);
        (
            mlxcel_core::quantized_weights_w(&packed),
            mlxcel_core::quantized_weights_scales(&packed),
            mlxcel_core::quantized_weights_biases(&packed),
        )
    };
    let (w1_q, w1_s, w1_b) = quantized(&w1);
    let (w2_q, w2_s, w2_b) = quantized(&w2);
    let mut raw: WeightMap = WeightMap::new();
    for (factor, weight, scales, biases) in
        [("embed", w1_q, w1_s, w1_b), ("head", w2_q, w2_s, w2_b)]
    {
        raw.insert(format!("mtp.0.markov_head.{factor}.weight"), weight);
        raw.insert(format!("mtp.0.markov_head.{factor}.scales"), scales);
        raw.insert(format!("mtp.0.markov_head.{factor}.biases"), biases);
    }

    let out = sanitize_dspark_weights(&raw, &config).expect("sanitize");
    assert_ne!(
        mlxcel_core::array_dtype(out.get("markov_head.markov_w1.weight").expect("w1")),
        mlxcel_core::dtype::FLOAT32,
        "a quantized Markov factor must stay packed, not be cast to f32"
    );
    let head = VanillaMarkovHead::from_weights(&out, "markov_head", vocab, rank, group_size, bits)
        .expect("load quantized head");

    // Compare one transition against the dense factors the quantization was
    // computed from.
    let previous = 7_i32;
    let row = mlxcel_core::slice(&w1, &[previous, 0], &[previous + 1, rank as i32]);
    let reference = mlxcel_core::matmul(&row, &mlxcel_core::transpose(&w2));
    let got = head.transition_logits(&mlxcel_core::from_slice_i32(&[previous], &[1]));
    let got = mlxcel_core::reshape(&got, &[1, vocab as i32]);
    let got = mlxcel_core::astype(&got, mlxcel_core::dtype::FLOAT32);
    let close = mlxcel_core::allclose(&got, &reference, 1e-3, 1e-4);
    assert!(
        mlxcel_core::item_bool(&close),
        "the quantized Markov transition must match the dense reference within 1e-3"
    );
}

/// Write one f32 scalar as a safetensors file and an index that maps `name` to
/// it. The presence probe reads headers only, so one tensor is enough.
fn write_tensor_checkpoint(dir: &Path, name: &str) {
    let header =
        format!("{{\"{name}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}}}");
    let mut header = header;
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&0.0_f32.to_le_bytes());
    std::fs::write(dir.join("model-00001-of-00001.safetensors"), file).expect("weights");
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!("{{\"weight_map\":{{\"{name}\":\"model-00001-of-00001.safetensors\"}}}}"),
    )
    .expect("index");
}

#[test]
fn a_v41_checkpoint_with_markov_tensors_resolves_to_dflash_before_generic_mtp() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({
            "model_type": "deepseek_v41_text",
            "num_nextn_predict_layers": 3,
            "hidden_size": 5120
        })
        .to_string(),
    )
    .expect("config");
    write_tensor_checkpoint(dir.path(), "mtp.2.markov_head.markov_w1.weight");

    assert!(is_deepseek_v41_dspark_dir(dir.path()));
    assert_eq!(
        resolve_drafter_kind(dir.path(), None).expect("resolve"),
        DrafterKind::Dflash,
        "the V4.1 DSpark arm must run before the generic num_nextn_predict_layers rule"
    );
    let err = load_drafter(dir.path(), None).expect_err("core cannot build the V4.1 stages");
    assert!(
        matches!(err, DrafterError::BinaryCrateDrafter { .. }),
        "core must refuse with BinaryCrateDrafter, got {err}"
    );
}

#[test]
fn without_markov_tensors_the_generic_mtp_rule_still_captures_a_v41_declaration() {
    // The control that makes the ordering meaningful: the config declares
    // three MTP layers, and with no `markov_head.*` tensor the generic issue
    // #2400 rule resolves it to Mtp. The dedicated arm must not fire on a
    // declaration alone.
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({
            "model_type": "deepseek_v41_text",
            "num_nextn_predict_layers": 3,
            "hidden_size": 5120
        })
        .to_string(),
    )
    .expect("config");
    assert!(!is_deepseek_v41_dspark_dir(dir.path()));
    assert_eq!(
        resolve_drafter_kind(dir.path(), None).expect("resolve"),
        DrafterKind::Mtp
    );
}

#[test]
fn attention_applies_each_sink_to_its_own_head_at_each_position() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let keys = mlxcel_core::from_slice_f32(&[4.0], &[1, 1, 1, 1]);
    let sinks = mlxcel_core::from_slice_f32(&[0.0, 3.0_f32.ln()], &[2]);
    for positions in [1, 3] {
        let query = mlxcel_core::zeros(&[1, 2, positions, 1], mlxcel_core::dtype::FLOAT32);
        let out = super::attention_with_sinks(&query, &keys, &sinks, 1.0);
        assert_eq!(mlxcel_core::array_shape(&out), [1, 2, positions, 1]);
        let values = mlxcel_core::utils::array_to_vec_f32(&out);
        for (head, rows) in values.chunks(positions as usize).enumerate() {
            let expected = [2.0, 1.0][head];
            assert!(rows.iter().all(|value| (value - expected).abs() < 1e-5));
        }
    }
}
