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
use serde_json::json;

#[test]
fn build_profile_for_llama_style_config() {
    let config = json!({
        "model_type": "llama",
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 2048,
        "tie_word_embeddings": false,
    });
    let profile = build_profile_from_json(&config, 4);
    assert_eq!(profile.num_layers, 4);
    let layer_bytes = profile.layer_bytes.unwrap();
    // Every layer has the same byte cost in dense llama.
    assert!(layer_bytes.iter().all(|&b| b == layer_bytes[0]));
    assert!(profile.embedding_param_bytes > 0);
    assert!(profile.adjacency.is_empty());
}

#[test]
fn build_profile_marks_moe_layers_heavier() {
    // Mixtral-style: every layer is MoE. Expect MoE layers to dwarf the
    // pure-dense footprint.
    let config = json!({
        "model_type": "mixtral",
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 2048,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    });
    let moe_profile = build_profile_from_json(&config, 4);
    let moe_layer_bytes = moe_profile.layer_bytes.unwrap();

    let dense_config = json!({
        "model_type": "llama",
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 2048,
    });
    let dense_profile = build_profile_from_json(&dense_config, 4);
    let dense_layer_bytes = dense_profile.layer_bytes.unwrap();

    // 8 experts should produce a noticeably bigger layer.
    assert!(moe_layer_bytes[0] > dense_layer_bytes[0] * 4);
}

#[test]
fn build_profile_separates_dense_and_moe_in_deepseek() {
    // DeepSeek V3: first few layers are dense, the rest are MoE. Expect
    // the byte vector to show the boundary.
    let config = json!({
        "model_type": "deepseek_v3",
        "num_hidden_layers": 6,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "moe_intermediate_size": 512,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 2048,
        "first_k_dense_replace": 2,
        "moe_layer_freq": 1,
        "n_routed_experts": 8,
    });
    let profile = build_profile_from_json(&config, 6);
    // All `num_hidden_layers` entries are real decoder layers (the MTP
    // trailer, when present, lives at the out-of-range index
    // `num_hidden_layers` and is stripped by `sanitize_weights`), so the
    // profile carries all 6 (issue #525 round 3).
    assert_eq!(profile.num_layers, 6);
    let layers = profile.layer_bytes.unwrap();
    assert_eq!(layers.len(), 6);
    // First two layers are dense, third onward is MoE.
    let dense = layers[0];
    let moe = layers[2];
    assert_eq!(layers[1], dense);
    assert!(moe > dense);
}

#[test]
fn build_profile_prices_deepseek_v32_like_deepseek_v3() {
    // DeepSeek-V3.2 shares V3's dense/MoE layout keys (#2404).
    let config = |model_type: &str| {
        json!({
            "model_type": model_type,
            "num_hidden_layers": 6,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "moe_intermediate_size": 512,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "vocab_size": 2048,
            "first_k_dense_replace": 2,
            "moe_layer_freq": 1,
            "n_routed_experts": 8,
        })
    };
    let v32 = build_profile_from_json(&config("deepseek_v32"), 6)
        .layer_bytes
        .unwrap();
    let v3 = build_profile_from_json(&config("deepseek_v3"), 6)
        .layer_bytes
        .unwrap();
    assert_eq!(v32, v3);
    assert!(v32[2] > v32[1]);
}

#[test]
fn build_profile_follows_qwen3_moe_sparse_step_and_mlp_only_layers() {
    // Qwen3 MoE (#2404): with `decoder_sparse_step` 2 the MoE layers are the
    // odd indices, and `mlp_only_layers` turns layer 3 back to dense, so only
    // layer 1 carries the experts.
    let config = json!({
        "model_type": "qwen3_moe",
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "moe_intermediate_size": 256,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "vocab_size": 2048,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "decoder_sparse_step": 2,
        "mlp_only_layers": [3],
    });
    let layers = build_profile_from_json(&config, 4).layer_bytes.unwrap();
    assert!(layers[1] > layers[0] * 2, "{layers:?}");
    assert_eq!(layers[0], layers[2]);
    assert_eq!(layers[0], layers[3]);

    // No experts (or the default step with no exclusions) prices every
    // layer the same.
    let mut dense = config.clone();
    dense["num_experts"] = json!(0);
    let dense = build_profile_from_json(&dense, 4).layer_bytes.unwrap();
    assert!(dense.iter().all(|&b| b == layers[0]), "{dense:?}");
    // Step 0 makes no layer MoE in the model, so none is priced as one.
    let mut no_step = config.clone();
    no_step["decoder_sparse_step"] = json!(0);
    let no_step = build_profile_from_json(&no_step, 4).layer_bytes.unwrap();
    assert!(no_step.iter().all(|&b| b == layers[0]), "{no_step:?}");
    let mut all_moe = config;
    all_moe["decoder_sparse_step"] = json!(1);
    all_moe["mlp_only_layers"] = json!([]);
    let all_moe = build_profile_from_json(&all_moe, 4).layer_bytes.unwrap();
    assert!(all_moe.iter().all(|&b| b == layers[1]), "{all_moe:?}");
}

#[test]
fn build_profile_kimi_k3_distinguishes_kda_mla_and_moe_layers() {
    // Kimi K3: layer 0 dense KDA, layers 1..3 MoE, layer 3 (1-based 4) MLA.
    // The text geometry sits under `text_config`; the routed experts are
    // counted at 4 bits plus E8M0 scales regardless of the dense width.
    let config = json!({
        "model_type": "kimi_k3",
        "text_config": {
            "model_type": "kimi_linear",
            "num_hidden_layers": 4,
            "hidden_size": 256,
            "intermediate_size": 1024,
            "moe_intermediate_size": 128,
            "routed_expert_hidden_size": 128,
            "num_experts": 16,
            "num_shared_experts": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "q_lora_rank": 64,
            "kv_lora_rank": 32,
            "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 16,
            "v_head_dim": 32,
            "mla_use_output_gate": true,
            "vocab_size": 2048,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "linear_attn_config": {
                "kda_layers": [1, 2, 3],
                "num_heads": 4,
                "head_dim": 32,
                "short_conv_kernel_size": 4,
                "use_full_rank_gate": true
            }
        }
    });
    let profile = build_profile_from_json(&config, 4);
    assert_eq!(profile.num_layers, 4);
    let layers = profile.layer_bytes.unwrap();
    assert_eq!(layers.len(), 4);
    // Layers 1 and 2 are both KDA + MoE and must agree; layer 3 swaps KDA
    // for the (smaller, at this geometry) q-LoRA MLA block; layer 0 is the
    // dense layer.
    assert_eq!(layers[1], layers[2]);
    assert_ne!(layers[3], layers[1]);
    assert_ne!(layers[0], layers[1]);
    // The experts dominate: 16 * 3 * 128 * 128 weights at 4 bits plus scales
    // is 393216 bytes, and every MoE layer must carry at least that.
    let expert_bytes = 16u64 * 3 * 128 * 128 / 2 + 16 * 3 * 128 * 128 / 32;
    assert!(layers[1] > expert_bytes);
    assert!(layers[3] > expert_bytes);
}

#[test]
fn build_profile_emits_gemma4_kv_shared_adjacency() {
    let config = json!({
        "model_type": "gemma4",
        "num_hidden_layers": 6,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 2048,
        "num_kv_shared_layers": 2,
        "use_double_wide_mlp": true,
        "layer_types": [
            "full_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
        ],
    });
    let profile = build_profile_from_json(&config, 6);
    assert!(!profile.adjacency.is_empty());
    // Shared consumers are layers 4, 5; sources are layers 2, 3 by type.
    let ranges: Vec<_> = profile.adjacency.iter().map(|g| g.layers.clone()).collect();
    // Consumer layer 4 (full_attention) pairs with last full_attention in
    // pre-shared region (layer 2).
    assert!(ranges.iter().any(|r| r.start == 2 && r.end == 5));
    // Consumer layer 5 (sliding_attention) pairs with layer 3.
    assert!(ranges.iter().any(|r| r.start == 3 && r.end == 6));
    // KV-shared consumers should also be heavier because of double-wide
    // MLP — assert the per-layer byte vector reflects that.
    let layers = profile.layer_bytes.unwrap();
    assert!(layers[4] > layers[0]);
    assert!(layers[5] > layers[1]);
}

#[test]
fn build_profile_handles_tied_word_embeddings() {
    let config_untied = json!({
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 4096,
        "tie_word_embeddings": false,
    });
    let config_tied = json!({
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 4096,
        "tie_word_embeddings": true,
    });
    let untied = build_profile_from_json(&config_untied, 2);
    let tied = build_profile_from_json(&config_tied, 2);
    assert_eq!(untied.embedding_param_bytes, tied.embedding_param_bytes);
    // Tied lm_head collapses to a tiny cost; untied matches the embedding.
    assert!(tied.lm_head_param_bytes < untied.lm_head_param_bytes);
}

#[test]
fn quantized_profile_reports_smaller_bytes_than_full_precision() {
    let q_config = json!({
        "model_type": "llama",
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 2048,
        "quantization": {"group_size": 64, "bits": 4},
    });
    let f_config = json!({
        "model_type": "llama",
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 2048,
    });
    let q = build_profile_from_json(&q_config, 4);
    let f = build_profile_from_json(&f_config, 4);
    let q_layers = q.layer_bytes.unwrap();
    let f_layers = f.layer_bytes.unwrap();
    assert!(
        q_layers[0] * 3 < f_layers[0],
        "quantised layer ({}) should be much smaller than full-precision ({})",
        q_layers[0],
        f_layers[0]
    );
}

fn glm_moe_dsa_fixture(name: &str) -> serde_json::Value {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/glm_moe_dsa_indexshare")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("read glm_moe_dsa fixture");
    serde_json::from_str(&text).expect("parse glm_moe_dsa fixture")
}

/// The tiny fixture's schedule is F F F S S S F S, so layers 3, 4, 5 reuse
/// layer 2's top-k selection and layer 7 reuses layer 6's.
fn glm_moe_dsa_fixture_config() -> serde_json::Value {
    glm_moe_dsa_fixture("config.json")
}

#[test]
fn build_profile_emits_glm_moe_dsa_shared_indexer_adjacency() {
    let profile = build_profile_from_json(&glm_moe_dsa_fixture_config(), 8);
    let ranges: Vec<_> = profile.adjacency.iter().map(|g| g.layers.clone()).collect();
    assert_eq!(
        ranges,
        vec![2..4, 2..5, 2..6, 6..8],
        "shared layers 3, 4, 5 must each pair with producer layer 2, and layer 7 with layer 6"
    );
    assert_eq!(
        profile.forbidden_boundaries(),
        vec![3, 4, 5, 7],
        "forbidden boundaries are exactly the shared layer indices"
    );
    assert!(
        profile
            .adjacency
            .iter()
            .all(|g| g.reason.contains("glm_moe_dsa shared DSA indexer layer")),
        "reasons name the invariant: {:?}",
        profile.adjacency
    );
}

#[test]
fn glm_moe_dsa_explicit_indexer_types_win_over_the_derived_schedule() {
    // The fixture's derived schedule is F F F S S S F S; this explicit list
    // disagrees on purpose so the test proves the list is what is read.
    let mut config = glm_moe_dsa_fixture_config();
    config["indexer_types"] = json!([
        "full", "full", "shared", "full", "shared", "shared", "full", "full"
    ]);
    let profile = build_profile_from_json(&config, 8);
    let ranges: Vec<_> = profile.adjacency.iter().map(|g| g.layers.clone()).collect();
    assert_eq!(ranges, vec![1..3, 3..5, 3..6]);
    assert_eq!(profile.forbidden_boundaries(), vec![2, 4, 5]);
}

#[test]
fn glm_moe_dsa_released_config_forbids_every_shared_layer() {
    let config = glm_moe_dsa_fixture("glm52_4bit_config.json");
    let num_layers = 78usize;
    let schedule = crate::models::glm_moe_dsa::indexshare::indexer_schedule(&config, num_layers)
        .expect("the released config resolves");
    let shared: Vec<usize> = schedule
        .iter()
        .enumerate()
        .filter(|(_, k)| **k == crate::models::deepseek_v32::IndexerType::Shared)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        shared.len(),
        57,
        "the released config shares 57 of its 78 layers"
    );
    let profile = build_profile_from_json(&config, num_layers);
    assert_eq!(profile.forbidden_boundaries(), shared);
}

#[test]
fn glm_moe_dsa_without_indexshare_keys_emits_no_adjacency() {
    // GLM-5 keeps the same model type but has no IndexShare keys: every layer
    // owns its indexer, so nothing constrains the partitioner.
    let glm5 = json!({
        "model_type": "glm_moe_dsa",
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "vocab_size": 2048,
    });
    assert!(build_profile_from_json(&glm5, 4).adjacency.is_empty());

    // Another model type never reads the keys, even when they are present.
    let mut deepseek = glm5.clone();
    deepseek["model_type"] = json!("deepseek_v32");
    assert!(build_profile_from_json(&deepseek, 4).adjacency.is_empty());

    // A list of the wrong length does not resolve, so the model refuses the
    // config; the partitioner must not invent constraints for it.
    let mut bad = glm_moe_dsa_fixture_config();
    bad["indexer_types"] = json!(["full", "shared"]);
    assert!(build_profile_from_json(&bad, 8).adjacency.is_empty());
}

/// Llama 4's MoE layers follow `moe_layers` when declared (Hugging Face
/// `Llama4TextConfig`), else `interleave_moe_layer_step`; a zero step with no
/// list leaves every layer dense instead of dividing by zero.
#[test]
fn llama4_partition_profile_follows_moe_layers_and_a_zero_step() {
    let config = |extra: serde_json::Value| {
        let mut c = json!({
            "model_type": "llama4",
            "num_hidden_layers": 4,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "intermediate_size_mlp": 1024,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "vocab_size": 2048,
            "num_local_experts": 8,
            "num_experts_per_tok": 1,
        });
        for (k, v) in extra.as_object().expect("object") {
            c[k] = v.clone();
        }
        c
    };

    let listed = build_profile_from_json(&config(json!({"moe_layers": [0, 2]})), 4);
    let layers = listed.layer_bytes.expect("layer bytes");
    assert_eq!(layers.len(), 4);
    assert_eq!(layers[0], layers[2], "the listed MoE layers match");
    assert_eq!(layers[1], layers[3], "the listed dense layers match");
    assert!(
        layers[0] > layers[1],
        "a MoE layer is heavier than a dense one"
    );

    let zero = build_profile_from_json(&config(json!({"interleave_moe_layer_step": 0})), 4);
    let zero_layers = zero.layer_bytes.expect("layer bytes");
    assert!(
        zero_layers.iter().all(|&b| b == zero_layers[0]),
        "a zero step with no list makes every layer dense: {zero_layers:?}"
    );

    let zero_listed = build_profile_from_json(
        &config(json!({"interleave_moe_layer_step": 0, "moe_layers": [1, 3]})),
        4,
    );
    let zl = zero_listed.layer_bytes.expect("layer bytes");
    assert!(zl[1] > zl[0], "the declared list still wins: {zl:?}");
    assert_eq!(zl[1], zl[3]);

    let stepped = build_profile_from_json(&config(json!({"interleave_moe_layer_step": 4})), 4);
    let stepped_layers = stepped.layer_bytes.expect("layer bytes");
    assert!(
        stepped_layers[3] > stepped_layers[0],
        "step 4 marks layer 3 as the only MoE layer: {stepped_layers:?}"
    );
}
