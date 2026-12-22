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

//! The shared dimension checks, and that every family reader reaches them
//! (issue #4244).

use serde_json::{Value, json};

use super::*;

const LLAMA: &str = r#"{"model_type":"llama","hidden_size":24,"num_attention_heads":6,
    "num_key_value_heads":2,"intermediate_size":16,"num_hidden_layers":2,
    "rms_norm_eps":1e-6,"rope_theta":10000.0,"vocab_size":10}"#;

/// The fixture config of each family with attention heads.
const FAMILIES: &[(&str, &str)] = &[
    ("llama", LLAMA),
    ("jamba", include_str!("../../assets/jamba/config.json")),
    (
        "nemotron_h",
        include_str!("../../assets/nemotron_h/config.json"),
    ),
    (
        "granitemoehybrid",
        include_str!("../../assets/granitemoehybrid-tiny/config.json"),
    ),
    (
        "falcon_h1",
        include_str!("../../assets/falcon_h1/config.json"),
    ),
    ("lfm2", include_str!("../../assets/lfm2-tiny/config.json")),
    (
        "recurrent_gemma",
        include_str!("../../assets/recurrent_gemma/config.json"),
    ),
    (
        "kimi_linear",
        include_str!("../../assets/kimi_linear/config.json"),
    ),
    (
        "deepseek_v3",
        include_str!("../../assets/deepseek-v3-tiny/config.json"),
    ),
    (
        "gpt_oss",
        include_str!("../../assets/gpt-oss-tiny/config.json"),
    ),
];

/// Each MoE family's fixture, its expert-count key and its top-k key.
const MOE_FAMILIES: &[(&str, &str, &str)] = &[
    (
        include_str!("../../assets/qwen2-moe-tiny/config.json"),
        "num_experts",
        "num_experts_per_tok",
    ),
    (
        include_str!("../../assets/qwen3-moe-tiny/config.json"),
        "num_experts",
        "num_experts_per_tok",
    ),
    (
        include_str!("../../assets/olmoe-tiny/config.json"),
        "num_experts",
        "num_experts_per_tok",
    ),
    (
        include_str!("../../assets/jamba/config.json"),
        "num_experts",
        "num_experts_per_tok",
    ),
    (
        include_str!("../../assets/kimi_linear/config.json"),
        "num_experts",
        "num_experts_per_token",
    ),
    (
        include_str!("../../assets/nemotron-h-packed-tiny/config.json"),
        "n_routed_experts",
        "num_experts_per_tok",
    ),
    (
        include_str!("../../assets/gpt-oss-tiny/config.json"),
        "num_local_experts",
        "num_experts_per_tok",
    ),
    (
        include_str!("../../assets/dots1-tiny/config.json"),
        "n_routed_experts",
        "num_experts_per_tok",
    ),
    (
        include_str!("../../assets/lfm2-moe-tiny/config.json"),
        "num_experts",
        "num_experts_per_tok",
    ),
];

fn parse_with(json: &str, edits: &[(&str, Value)]) -> Result<Config, String> {
    let mut v: Value = serde_json::from_str(json).expect("fixture json");
    for (key, value) in edits {
        v[*key] = value.clone();
    }
    Config::from_json_str(&v.to_string())
}

#[test]
fn dense_heads_must_group_over_kv_heads() {
    for (n_kv, group) in [(1, 6), (2, 3), (3, 2), (6, 1)] {
        let c = parse_with(LLAMA, &[("num_key_value_heads", json!(n_kv))]).expect("GQA parses");
        assert_eq!(c.group(), group);
    }
    for n_kv in [0, 4, 12] {
        let error = parse_with(LLAMA, &[("num_key_value_heads", json!(n_kv))]).unwrap_err();
        assert!(
            error.contains(&format!("num_key_value_heads {n_kv}"))
                && error.contains("num_attention_heads 6"),
            "{error}"
        );
    }
    let error = parse_with(LLAMA, &[("num_attention_heads", json!(0))]).unwrap_err();
    assert!(error.contains("num_attention_heads 0"), "{error}");
}

#[test]
fn a_head_size_out_of_range_is_refused() {
    for head_dim in [0, MAX_LAYER_HEAD_DIM + 2, usize::MAX / 2 + 1] {
        let error = parse_with(LLAMA, &[("head_dim", json!(head_dim))]).unwrap_err();
        assert!(error.contains(&format!("head size {head_dim}")), "{error}");
    }
    // The head size is small, but the projection width would wrap.
    let error = check_attention_dims("x", usize::MAX / 8, 1, 16).unwrap_err();
    assert!(error.contains("out of range"), "{error}");
}

/// Every reader refuses heads that do not group and never panics on zero.
#[test]
fn every_family_reader_checks_its_heads() {
    for (family, json) in FAMILIES {
        parse_with(json, &[]).unwrap_or_else(|e| panic!("{family} parses: {e}"));
        let v: Value = serde_json::from_str(json).expect("fixture json");
        let n_q = v["num_attention_heads"].as_u64().expect("heads");
        for (key, value) in [
            ("num_key_value_heads", 0),
            ("num_key_value_heads", n_q + 1),
            ("num_attention_heads", 0),
        ] {
            let error = parse_with(json, &[(key, json!(value))]).expect_err(family);
            assert!(error.contains(key), "{family} {key}={value}: {error}");
        }
    }
}

/// The families whose readers build their `MoeConfig` inline are bounded too.
#[test]
fn every_moe_reader_bounds_its_expert_counts() {
    for (json, experts, top_k) in MOE_FAMILIES {
        parse_with(json, &[]).expect("fixture parses");
        let error = parse_with(json, &[(experts, json!(1 << 20))]).expect_err(experts);
        assert!(error.contains("expert count 1048576"), "{error}");
        let error =
            parse_with(json, &[(experts, json!(128)), (top_k, json!(65))]).expect_err(top_k);
        assert!(error.contains("experts-per-token count 65"), "{error}");
    }
}
