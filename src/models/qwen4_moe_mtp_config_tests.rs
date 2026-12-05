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

//! The embedded MTP head of a `qwen4_moe` (Qwen4-35B-A3B) target, derived
//! from the released config (issue #3769).
//!
//! Starts from the committed `Qwen/Qwen4-35B-A3B` `config.json`
//! (`tests/fixtures/qwen4_moe/Qwen4-35B-A3B.config.json`, whose `text_config`
//! is byte-for-byte the FP8 build's) and splices in the two quantization
//! shapes the public builds carry: the FP8 build's vendor
//! `quantization_config` and the `oQ4e-mtp` build's per-module `mtp.*`
//! overrides. Every head dimension is checked against the target's own
//! resolution of the same JSON and then perturbed, so a constant that
//! happened to equal the released value fails.

use serde_json::{Value, json};

use super::Qwen4ExpMtpConfig;
use crate::models::qwen4_exp::config::{QWEN_SPARSE_ATTENTION, text_config_from_full};

fn released_config() -> Value {
    let path = format!(
        "{}/tests/fixtures/qwen4_moe/Qwen4-35B-A3B.config.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}")))
        .expect("config.json parses")
}

/// The FP8 build's `quantization_config` (`Qwen4-35B-A3B-FP8`), with its
/// `modules_to_not_convert` cut to the head's own entries.
fn fp8_quantization_config() -> Value {
    json!({
        "quant_method": "fp8",
        "weight_per_tensor": false,
        "act_per_tensor": false,
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": [
            "lm_head",
            "mtp.fc_embedding",
            "mtp.fc_hidden",
            "mtp.layers.0.mlp.gate",
            "mtp.layers.0.mlp.shared_expert.gate_proj",
            "mtp.layers.0.self_attn.q_proj",
        ],
        "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
    })
}

/// The `oQ4e-mtp` build's `quantization` block shape: an affine 4-bit
/// group-64 default and 8-bit `mtp.*` overrides carrying `mode`, group 128
/// on the shared expert, plus one target override the head must not see.
fn oq_quantization() -> Value {
    json!({
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
        "mtp.fc_embedding": {"bits": 8, "group_size": 64, "mode": "affine"},
        "mtp.fc_hidden": {"bits": 8, "group_size": 64, "mode": "affine"},
        "mtp.layers.0.self_attn.q_proj": {"bits": 8, "group_size": 64, "mode": "affine"},
        "mtp.layers.0.attn_hyper_connection.block_inject_weight":
            {"bits": 8, "group_size": 64, "mode": "affine"},
        "mtp.layers.0.mlp.shared_expert.gate_proj": {"bits": 8, "group_size": 128, "mode": "affine"},
        "mtp.layers.0.mlp.shared_expert.down_proj": {"bits": 8, "group_size": 128, "mode": "affine"},
        "language_model.model.layers.0.mlp.shared_expert.gate_proj":
            {"bits": 2, "group_size": 32, "mode": "affine"},
    })
}

/// The head's geometry comes from the `qwen4_moe` text config: 256 experts
/// top-8, `hc_lowrank` 256, a 4-head 128-wide indexer, the target's absent
/// `norm_topk_prob` resolved the way the target resolves it, one QSA layer
/// (the `mtp` sub-object's `full_attention` spelling), no PLE, and the
/// target's embeddings (`mtp_use_dedicated_embeddings: false`).
#[test]
fn qwen4_moe_head_takes_its_geometry_from_the_target_text_config() {
    let full = released_config();
    let text = &full["text_config"];
    assert_eq!(text["model_type"], "qwen4_moe_text");
    assert!(text.get("norm_topk_prob").is_none());
    assert_eq!(text["mtp"]["layer_types"], json!(["full_attention"]));
    assert_eq!(text["mtp_use_dedicated_embeddings"], json!(false));

    let head = Qwen4ExpMtpConfig::from_target_json(&full).expect("qwen4_moe head config");
    let target = text_config_from_full(&full).expect("qwen4_moe target config");
    let (h, t) = (&head.layer.raw, &target.raw);
    assert_eq!((h.num_experts, h.num_experts_per_tok), (256, 8));
    assert_eq!(h.hc_lowrank, 256);
    assert_eq!((h.indexer_n_heads, h.indexer_head_dim), (4, 128));
    for (name, head_value, target_value) in [
        ("num_experts", h.num_experts, t.num_experts),
        (
            "num_experts_per_tok",
            h.num_experts_per_tok,
            t.num_experts_per_tok,
        ),
        ("hc_count", h.hc_count, t.hc_count),
        ("hc_lowrank", h.hc_lowrank, t.hc_lowrank),
        ("indexer_n_heads", h.indexer_n_heads, t.indexer_n_heads),
        ("indexer_kv_heads", h.indexer_kv_heads, t.indexer_kv_heads),
        ("indexer_head_dim", h.indexer_head_dim, t.indexer_head_dim),
        ("indexer_budget", h.indexer_budget, t.indexer_budget),
        (
            "moe_intermediate_size",
            h.moe_intermediate_size,
            t.moe_intermediate_size,
        ),
        (
            "shared_expert_intermediate_size",
            h.shared_expert_intermediate_size,
            t.shared_expert_intermediate_size,
        ),
        ("hidden_size", h.hidden_size, t.hidden_size),
        ("vocab_size", h.vocab_size, t.vocab_size),
    ] {
        assert_eq!(head_value, target_value, "{name}");
    }
    assert_eq!(h.norm_topk_prob, t.norm_topk_prob, "norm_topk_prob");
    assert_eq!(head.layer.output_gate, target.output_gate);
    assert_eq!(head.layer.rope.mrope_section, target.rope.mrope_section);
    assert_eq!(head.layer.rope.rope_theta, target.rope.rope_theta);
    assert_eq!(
        head.layer.rope.partial_rotary_factor,
        target.rope.partial_rotary_factor
    );

    // One QSA layer whatever the target interleaves, no PLE, block size 4.
    assert_eq!(h.num_hidden_layers, 1);
    assert_eq!(
        head.layer.layer_types.as_deref(),
        Some(&[QWEN_SPARSE_ATTENTION.to_string()][..])
    );
    assert!(!head.layer.is_linear_layer(0));
    assert!(head.layer.ple_layer_ids.is_empty());
    assert_eq!(head.block_size, 4);
    assert!(!head.tie_word_embeddings);
    assert_eq!(head.fp8_block, None);
    assert_eq!(head.stream_width(), 4 * 2048);
}

/// Moving each field in the target config moves the head with it.
#[test]
fn qwen4_moe_head_geometry_follows_a_perturbed_config() {
    let mut full = released_config();
    let text = &mut full["text_config"];
    text["num_experts"] = json!(128);
    text["num_experts_per_tok"] = json!(6);
    text["hc_lowrank"] = json!(128);
    text["indexer_n_heads"] = json!(2);
    text["indexer_head_dim"] = json!(64);
    text["norm_topk_prob"] = json!(false);
    let head = Qwen4ExpMtpConfig::from_target_json(&full).expect("perturbed head config");
    let h = &head.layer.raw;
    assert_eq!((h.num_experts, h.num_experts_per_tok), (128, 6));
    assert_eq!(h.hc_lowrank, 128);
    assert_eq!((h.indexer_n_heads, h.indexer_head_dim), (2, 64));
    assert!(!h.norm_topk_prob);
}

/// The FP8 build: the vendor block size is derived from
/// `quantization_config.weight_block_size`, and the head's routed experts
/// load as `mxfp8` (group 32, 8-bit) after the requantize.
#[test]
fn qwen4_moe_fp8_head_derives_the_block_from_quantization_config() {
    let mut full = released_config();
    full["quantization_config"] = fp8_quantization_config();
    let head = Qwen4ExpMtpConfig::from_target_json(&full).expect("FP8 head config");
    assert_eq!(head.fp8_block, Some(128));
    assert_eq!(
        head.layer
            .quantization
            .for_module("layers.0.mlp.switch_mlp.gate_proj"),
        (32, 8)
    );

    let mut moved = released_config();
    let mut config = fp8_quantization_config();
    config["weight_block_size"] = json!([64, 64]);
    moved["quantization_config"] = config;
    // The block is read, not assumed: one the requantize cannot pair with
    // its scales is refused by name instead of loading as 128.
    let err = Qwen4ExpMtpConfig::from_target_json(&moved).expect_err("64x64 FP8 blocks");
    assert!(err.contains("weight_block_size"), "{err}");

    // Without `quant_method: fp8` the experts stay on the default path.
    let mut not_fp8 = released_config();
    let mut config = fp8_quantization_config();
    config["quant_method"] = json!("awq");
    not_fp8["quantization_config"] = config;
    let head = Qwen4ExpMtpConfig::from_target_json(&not_fp8).expect("non-FP8 config");
    assert_eq!(head.fp8_block, None);
}

/// The `oQ4e-mtp` build: only the default pair and the `mtp.*` overrides
/// reach the head, under their stripped names, with the `mode` key accepted
/// and group 128 kept on the shared expert. Its top-level
/// `quantization_config` (a copy of `quantization`, not FP8) leaves the FP8
/// path off.
#[test]
fn qwen4_moe_oq_head_keeps_its_stripped_mtp_overrides() {
    let mut full = released_config();
    full["quantization"] = oq_quantization();
    full["quantization_config"] = oq_quantization();
    let head = Qwen4ExpMtpConfig::from_target_json(&full).expect("oQ head config");
    let quantization = &head.layer.quantization;
    assert_eq!(quantization.for_module("fc_embedding"), (64, 8));
    assert_eq!(quantization.for_module("fc_hidden"), (64, 8));
    assert_eq!(
        quantization.for_module("layers.0.self_attn.q_proj"),
        (64, 8)
    );
    assert_eq!(
        quantization.for_module("layers.0.attn_hyper_connection.block_inject_weight"),
        (64, 8)
    );
    assert_eq!(
        quantization.for_module("layers.0.mlp.shared_expert.gate_proj"),
        (128, 8)
    );
    assert_eq!(
        quantization.for_module("layers.0.mlp.shared_expert.down_proj"),
        (128, 8)
    );
    // No entry: the default pair, never the target's 2-bit override.
    assert_eq!(
        quantization.for_module("layers.0.mlp.switch_mlp.gate_proj"),
        (64, 4)
    );
    assert_eq!(
        quantization.for_module("layers.0.mlp.shared_expert.up_proj"),
        (64, 4)
    );
    assert_eq!(head.fp8_block, None);
}

/// The two wiring switches the drafter does not implement are refused by
/// name; the released `false` / `null` and an absent key are accepted.
#[test]
fn qwen4_moe_head_refuses_dedicated_embeddings_and_an_intermediate_hidden() {
    let mut dedicated = released_config();
    dedicated["text_config"]["mtp_use_dedicated_embeddings"] = json!(true);
    let err = Qwen4ExpMtpConfig::from_target_json(&dedicated).expect_err("dedicated embeddings");
    assert!(err.contains("mtp_use_dedicated_embeddings"), "{err}");

    let mut intermediate = released_config();
    intermediate["text_config"]["mtp"]["mtp_use_hidden_state_from_layer"] = json!(20);
    let err = Qwen4ExpMtpConfig::from_target_json(&intermediate).expect_err("layer 20 hidden");
    assert!(err.contains("mtp_use_hidden_state_from_layer"), "{err}");

    let mut absent = released_config();
    let text = absent["text_config"].as_object_mut().unwrap();
    text.remove("mtp_use_dedicated_embeddings");
    text.remove("mtp");
    Qwen4ExpMtpConfig::from_target_json(&absent).expect("absent keys are accepted");
}
