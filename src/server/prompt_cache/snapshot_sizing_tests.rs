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

//! Unit tests for [`super`] (`snapshot_sizing.rs`).

use super::*;
use crate::server::prompt_cache::PromptCacheConfig;
use mlxcel_core::cache::KVCacheMode;
use serde_json::json;

#[test]
fn lfm3_snapshot_counts_conv_tails_at_the_stream_dtype() {
    let mut cfg: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/lfm3/config.json")).unwrap();
    for (dtype, expected) in [("bfloat16", 319_488), ("float32", 638_976)] {
        cfg["dtype"] = json!(dtype);
        let rec = recommend_model_snapshot_capacity_from_config(
            &cfg,
            8192,
            PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
            None,
            KVCacheMode::Fp16,
        )
        .unwrap();
        // 13 conv layers, 6 history rows and 2048 hidden elements per row.
        assert_eq!(rec.fixed_state_bytes, expected, "{dtype}");
        assert_eq!(
            rec.entry_bytes,
            rec.kv_bytes_at_representative_tokens + expected
        );
    }
}

#[test]
fn qwen38_27b_default_holds_multiple_representative_snapshots() {
    let cfg = json!({
        "model_type": "qwen3_next",
        "num_hidden_layers": 64,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4
    });

    let rec = recommend_model_snapshot_capacity_from_config(
        &cfg,
        131_072,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        Some(64 * 1024 * 1024 * 1024),
        KVCacheMode::Fp16,
    )
    .expect("qwen3-next recommendation");

    assert_eq!(
        rec.representative_tokens,
        MODEL_AWARE_SNAPSHOT_CONTEXT_TOKENS
    );
    assert_eq!(rec.kv_bytes_at_representative_tokens, 536_870_912);
    assert_eq!(rec.fixed_state_bytes, 78_446_592);
    assert_eq!(rec.entry_bytes, 615_317_504);
    assert_eq!(rec.capacity_bytes, 3_691_905_024);
    assert!(rec.capacity_bytes > PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES);
}

#[test]
fn available_memory_clamps_implicit_raise_but_not_below_fallback() {
    let cfg = json!({
        "model_type": "qwen3_next",
        "num_hidden_layers": 64,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4
    });

    let rec = recommend_model_snapshot_capacity_from_config(
        &cfg,
        8192,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        Some(8 * 1024 * 1024 * 1024),
        KVCacheMode::Fp16,
    )
    .expect("qwen3-next recommendation");

    assert_eq!(rec.available_ceiling_bytes, Some(2 * 1024 * 1024 * 1024));
    assert_eq!(rec.capacity_bytes, 2 * 1024 * 1024 * 1024);
}

/// `config.json` of `gemma-4-31b-it-qat-4bit`, reduced to the fields the
/// estimator reads. The decoder type sits in `text_config` as
/// `gemma4_text`, which the old single-spelling lookup never matched.
fn gemma4_31b_vlm_config() -> Value {
    let layer_types: Vec<&str> = (0..60)
        .map(|i| {
            if (i + 1) % 6 == 0 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    json!({
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "num_hidden_layers": 60,
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
            "num_global_key_value_heads": 4,
            "head_dim": 256,
            "global_head_dim": 512,
            "sliding_window": 1024,
            "layer_types": layer_types,
            "hidden_size": 5376
        }
    })
}

#[test]
fn gemma4_vlm_checkpoint_gets_a_boundary_snapshot_sized_default() {
    let rec = recommend_model_snapshot_capacity_from_config(
        &gemma4_31b_vlm_config(),
        262_144,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        Some(100 * 1024 * 1024 * 1024),
        KVCacheMode::Fp16,
    )
    .expect("gemma4 VLM checkpoints must get the model-aware default");

    // Unwrapped boundary snapshot at 8192 tokens: 901_120 bytes/token,
    // the figure measured on the real checkpoint (2_966_980_240 bytes
    // for 3289 tokens) to within 2%.
    assert_eq!(rec.entry_bytes, 901_120 * 8192);
    let measured_per_token = 2_966_980_240f64 / 3289.0;
    let estimated_per_token = rec.entry_bytes as f64 / 8192.0;
    assert!((measured_per_token / estimated_per_token - 1.0).abs() < 0.02);
    // Six entries would be 44 GB; the quarter-of-available ceiling wins.
    assert_eq!(rec.capacity_bytes, 25 * 1024 * 1024 * 1024);
    assert!(rec.capacity_bytes >= rec.entry_bytes);
}

#[test]
fn a_tight_ceiling_still_holds_one_entry_when_memory_allows() {
    // 24 GiB free: the quarter ceiling (6 GiB) is below one 7.4 GB entry,
    // which would reject every snapshot. One entry fits in half of it.
    let rec = recommend_model_snapshot_capacity_from_config(
        &gemma4_31b_vlm_config(),
        8192,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        Some(24 * 1024 * 1024 * 1024),
        KVCacheMode::Fp16,
    )
    .expect("recommendation");
    assert_eq!(rec.capacity_bytes, rec.entry_bytes);

    // 12 GiB free: one entry would take more than half, keep the ceiling.
    let rec = recommend_model_snapshot_capacity_from_config(
        &gemma4_31b_vlm_config(),
        8192,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        Some(12 * 1024 * 1024 * 1024),
        KVCacheMode::Fp16,
    )
    .expect("recommendation");
    assert_eq!(rec.capacity_bytes, 3 * 1024 * 1024 * 1024);
}

#[test]
fn a_model_that_exhausts_memory_keeps_the_fallback() {
    // Known budget, nothing left after the weights: no raise at all.
    let rec = recommend_model_snapshot_capacity_from_config(
        &gemma4_31b_vlm_config(),
        8192,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        Some(0),
        KVCacheMode::Fp16,
    )
    .expect("recommendation");
    assert_eq!(rec.available_ceiling_bytes, Some(0));
    assert_eq!(
        rec.capacity_bytes,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES
    );
}

#[test]
fn qwen35_vlm_checkpoint_counts_its_recurrent_state() {
    // `qwen3.5-*` checkpoints spell the decoder `qwen3_5_text`.
    let cfg = json!({
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 64,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4
        }
    });
    let rec = recommend_model_snapshot_capacity_from_config(
        &cfg,
        131_072,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        Some(64 * 1024 * 1024 * 1024),
        KVCacheMode::Fp16,
    )
    .expect("qwen3.5 VLM recommendation");
    assert_eq!(rec.fixed_state_bytes, 78_446_592);
}

/// SenseNova-Loop (#3217) holds one state per execution visit: the 9B
/// release runs 56 visits over 32 layers, 42 of them gated-delta and 14
/// full-attention, so a snapshot carries 42 recurrent states and 14 KV slots
/// where the same layers without the loop carry 24 and 8.
#[test]
fn sensenova_loop_sizes_snapshots_by_visit() {
    let text = json!({
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 32,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "hidden_size": 4096,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4
    });
    let plain = json!({"model_type": "qwen3_5", "text_config": text});
    let looped = json!({
        "model_type": "sensenova_loop",
        "text_config": text,
        "vision_config": {"depth": 27},
        "loop_settings": {"start": 4, "end": 28, "eval_count": 2, "counts": [2]},
    });
    let recommend = |cfg: &serde_json::Value| {
        recommend_model_snapshot_capacity_from_config(
            cfg,
            8192,
            PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
            Some(64 * 1024 * 1024 * 1024),
            KVCacheMode::Fp16,
        )
        .expect("recommendation")
    };
    let (plain, looped_rec) = (recommend(&plain), recommend(&looped));
    assert_eq!(plain.fixed_state_bytes % 24, 0);
    assert_eq!(
        looped_rec.fixed_state_bytes,
        plain.fixed_state_bytes / 24 * 42
    );
    assert_eq!(
        looped_rec.kv_bytes_at_representative_tokens,
        plain.kv_bytes_at_representative_tokens / 8 * 14
    );
    let plain_checkpoint =
        state_checkpoint_bytes(&json!({"model_type": "qwen3_5", "text_config": text}));
    assert_eq!(state_checkpoint_bytes(&looped), plain_checkpoint / 24 * 42);
}

/// A family that keeps the GatedDeltaNet state in float32 says so through
/// `linear_state_dtype`; only the recurrent state doubles, not the convolution
/// windows, and a config without the key keeps the two-byte estimate.
#[test]
fn a_float32_state_marker_widens_only_the_recurrent_state() {
    let text = |dtype: Option<&str>| {
        let mut text = json!({
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "full_attention_interval": 4,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4
        });
        if let Some(dtype) = dtype {
            text[LINEAR_STATE_DTYPE_KEY] = json!(dtype);
        }
        json!({"model_type": "qwen3_5", "text_config": text})
    };
    // Three linear layers. State: 2 * 8 * 8 elements. Window: 3 rows of
    // (2 * 1 * 8 + 2 * 8) values at two bytes.
    let (state, window) = (2 * 8 * 8, 3 * (2 * 8 + 2 * 8) * 2);
    assert_eq!(
        qwen3_next_fixed_state_bytes(&text(None)),
        3 * (state * 2 + window)
    );
    assert_eq!(
        qwen3_next_fixed_state_bytes(&text(Some("float32"))),
        3 * (state * 4 + window)
    );
    assert_eq!(
        qwen3_next_fixed_state_bytes(&text(Some("bfloat16"))),
        qwen3_next_fixed_state_bytes(&text(None))
    );
}

/// A visit view spells every visit out in `hybrid_override_pattern`; the
/// linear count is its `M` characters, whatever the layer count says.
#[test]
fn a_spelled_visit_pattern_sets_the_linear_state_count() {
    let mut config = json!({
        "model_type": "qwen3_5",
        "text_config": {"hybrid_override_pattern": "MMM*MMM*MMM*"}
    });
    assert_eq!(linear_state_count(&config, 4, 4), 9);
    config["text_config"]["hybrid_override_pattern"] = json!("*");
    assert_eq!(linear_state_count(&config, 4, 4), 0);
    config["text_config"]
        .as_object_mut()
        .expect("object")
        .remove("hybrid_override_pattern");
    assert_eq!(linear_state_count(&config, 4, 4), 3);
}

/// Sizing reads the untrusted `config.json` at startup: a SenseNova-Loop
/// config with a hostile loop count or layer count must size promptly (the
/// plan is refused and the closed-form linear count applies), not loop over
/// the declared count.
#[test]
fn sensenova_loop_sizing_returns_promptly_on_hostile_counts() {
    let text = json!({
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 32,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "hidden_size": 4096,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4
    });
    let mut huge_loop = json!({
        "model_type": "sensenova_loop",
        "text_config": text,
        "vision_config": {"depth": 27},
        "loop_settings": {"start": 4, "end": 28, "eval_count": 1u64 << 62, "counts": [1u64 << 62]},
    });
    let mut huge_layers = huge_loop.clone();
    huge_layers["loop_settings"] = json!({"start": 4, "end": 28, "eval_count": 2, "counts": [2]});
    huge_layers["text_config"]["num_hidden_layers"] = json!(1u64 << 40);
    for config in [&mut huge_loop, &mut huge_layers] {
        // Only returning matters; the values themselves are not asserted.
        let _ = recommend_model_snapshot_capacity_from_config(
            config,
            8192,
            PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
            Some(64 * 1024 * 1024 * 1024),
            KVCacheMode::Fp16,
        );
        let _ = state_checkpoint_bytes(config);
    }
}

#[test]
fn the_closed_form_linear_count_matches_the_layer_walk() {
    let config = json!({"model_type": "qwen3_5"});
    for (layers, interval) in [(0u64, 1u64), (1, 1), (32, 4), (33, 4), (48, 3), (7, 8)] {
        let walked = (0..layers)
            .filter(|layer| !(layer + 1).is_multiple_of(interval))
            .count() as u64;
        assert_eq!(
            linear_state_count(&config, layers, interval),
            walked,
            "{layers}/{interval}"
        );
    }
}

#[test]
fn an_unset_context_size_sizes_for_the_representative_window() {
    // `context_size == 0` is the default launch (no `--ctx-size`).
    assert_eq!(
        representative_tokens(0),
        MODEL_AWARE_SNAPSHOT_CONTEXT_TOKENS
    );
    assert_eq!(representative_tokens(4096), 4096);
    assert_eq!(
        representative_tokens(131_072),
        MODEL_AWARE_SNAPSHOT_CONTEXT_TOKENS
    );
    let rec = recommend_model_snapshot_capacity_from_config(
        &gemma4_31b_vlm_config(),
        0,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        Some(100 * 1024 * 1024 * 1024),
        KVCacheMode::Fp16,
    )
    .expect("recommendation");
    assert_eq!(
        rec.representative_tokens,
        MODEL_AWARE_SNAPSHOT_CONTEXT_TOKENS
    );
}

#[test]
fn dense_kv_store_default_holds_a_long_conversation() {
    // Llama 3.1 8B: 32 layers x 8 KV heads x 128 x K/V x bf16 = 128 KiB
    // per token. The fixed 2 GiB store rejected a 17k-token entry
    // (measured 2.24 GB); six 8192-token entries is 6 GiB.
    let cfg = json!({
        "model_type": "llama",
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128
    });
    let rec = recommend_model_kv_store_capacity_from_config(
        &cfg,
        0,
        PromptCacheConfig::DEFAULT_CAPACITY_BYTES,
        Some(100 * 1024 * 1024 * 1024),
        KVCacheMode::Fp16,
    )
    .expect("dense models get a KV-store recommendation");
    assert_eq!(rec.entry_bytes, 128 * 1024 * 8192);
    assert_eq!(rec.capacity_bytes, 6 * 1024 * 1024 * 1024);
    assert!(rec.capacity_bytes > 2_243_952_640);
}

#[test]
fn kv_store_default_skips_snapshot_only_families() {
    assert!(
        recommend_model_kv_store_capacity_from_config(
            &gemma4_31b_vlm_config(),
            0,
            PromptCacheConfig::DEFAULT_CAPACITY_BYTES,
            Some(100 * 1024 * 1024 * 1024),
            KVCacheMode::Fp16,
        )
        .is_none()
    );
}

#[test]
fn standard_attention_keeps_legacy_default() {
    let cfg = json!({
        "model_type": "llama",
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128
    });

    assert!(
        recommend_model_snapshot_capacity_from_config(
            &cfg,
            8192,
            PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
            Some(64 * 1024 * 1024 * 1024),
            KVCacheMode::Fp16,
        )
        .is_none()
    );
}

// Real-checkpoint geometry for the attention-cache snapshot families (#1761).
// Each config is the on-disk `config.json` reduced to the fields the estimator
// reads, keeping the wrapper / `text_config` split and the `_text` spellings
// the checkpoints under `/home/inureyes/models/mlx` actually carry.

/// `gemma-3-4b-it-4bit`: the text config omits the head fields, so the
/// Gemma 3 defaults (4 KV heads x 256) are what is being sized.
fn gemma3_4b_vlm_config() -> Value {
    json!({
        "model_type": "gemma3",
        "text_config": {
            "model_type": "gemma3_text",
            "hidden_size": 2560,
            "num_hidden_layers": 34,
            "sliding_window": 1024
        }
    })
}

/// `llama-4-scout-17b-16e-instruct-4bit`: 48 layers x 8 KV heads x 128,
/// chunked attention with no `sliding_window`, so it classifies Standard.
fn llama4_scout_config() -> Value {
    json!({
        "model_type": "llama4",
        "text_config": {
            "model_type": "llama4_text",
            "num_hidden_layers": 48,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hidden_size": 5120,
            "attention_chunk_size": 8192
        }
    })
}

/// `gemma-4-12b-it-4bit`: 40 sliding layers (8 x 256) and 8 global layers
/// with their own geometry (1 x 512).
fn gemma4_unified_12b_config() -> Value {
    let layer_types: Vec<&str> = (0..48)
        .map(|i| {
            if (i + 1) % 6 == 0 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    json!({
        "model_type": "gemma4_unified",
        "text_config": {
            "model_type": "gemma4_unified_text",
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 3840,
            "sliding_window": 1024,
            "attention_k_eq_v": true,
            "layer_types": layer_types
        }
    })
}

/// `muse-glimmer-30b-4bit`: 52 layers x 2 KV heads x 128, 13 of them global.
fn muse_glimmer_30b_config() -> Value {
    let layer_types: Vec<&str> = (0..52)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "hidden_size": 6656,
            "sliding_window": 2048,
            "layer_types": layer_types
        }
    })
}

/// AFMoE (Trinity) carries no `text_config`; its `model_type` is top-level.
fn afmoe_config() -> Value {
    json!({
        "model_type": "afmoe",
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "hidden_size": 2048,
        "sliding_window": 2048,
        "global_attn_every_n_layers": 4
    })
}

/// Per-token bytes of an unwindowed bf16 snapshot, K and V.
const fn kv_bytes_per_token(layers: usize, kv_heads: usize, head_dim: usize) -> usize {
    layers * kv_heads * head_dim * 2 * 2
}

#[test]
fn attention_cache_families_take_the_model_aware_path() {
    let tokens = MODEL_AWARE_SNAPSHOT_CONTEXT_TOKENS as usize;
    let cases = [
        (
            "gemma3_text",
            gemma3_4b_vlm_config(),
            kv_bytes_per_token(34, 4, 256),
        ),
        (
            "llama4_text",
            llama4_scout_config(),
            kv_bytes_per_token(48, 8, 128),
        ),
        (
            "gemma4_unified_text",
            gemma4_unified_12b_config(),
            kv_bytes_per_token(40, 8, 256) + kv_bytes_per_token(8, 1, 512),
        ),
        (
            "muse_glimmer_text",
            muse_glimmer_30b_config(),
            kv_bytes_per_token(52, 2, 128),
        ),
        ("afmoe", afmoe_config(), kv_bytes_per_token(32, 4, 128)),
    ];
    for (spelling, cfg, per_token) in cases {
        let rec = recommend_model_snapshot_capacity_from_config(
            &cfg,
            0,
            PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
            Some(100 * 1024 * 1024 * 1024),
            KVCacheMode::Fp16,
        )
        .unwrap_or_else(|| panic!("{spelling} must get the model-aware snapshot default"));
        // Unwindowed: a boundary snapshot holds every layer at full length.
        assert_eq!(rec.entry_bytes, per_token * tokens, "{spelling}");
        // Six representative entries fit under the quarter-of-75-GiB ceiling.
        assert_eq!(rec.capacity_bytes, rec.entry_bytes * 6, "{spelling}");
        assert!(
            rec.capacity_bytes > PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
            "{spelling}"
        );
        // Snapshot-only families never donate into the dense KV store.
        assert!(
            recommend_model_kv_store_capacity_from_config(
                &cfg,
                0,
                PromptCacheConfig::DEFAULT_CAPACITY_BYTES,
                Some(100 * 1024 * 1024 * 1024),
                KVCacheMode::Fp16,
            )
            .is_none(),
            "{spelling}"
        );
    }
}

#[test]
fn llama4_scout_entry_matches_the_measured_per_token_footprint() {
    // #1752 validation run: a 2352-token Scout completion entry stored
    // 503_317_008 bytes, a 2560-token step-aligned buffer at 192 KiB/token.
    let rec = recommend_model_snapshot_capacity_from_config(
        &llama4_scout_config(),
        0,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        Some(100 * 1024 * 1024 * 1024),
        KVCacheMode::Fp16,
    )
    .expect("recommendation");
    let estimated_per_token = rec.entry_bytes as f64 / rec.representative_tokens as f64;
    let measured_per_token = 503_317_008f64 / 2560.0;
    assert!((measured_per_token / estimated_per_token - 1.0).abs() < 0.01);
    // The old fixed 512 MiB bucket could not hold one 8192-token entry.
    assert!(rec.entry_bytes > PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES);
}

#[test]
fn text_suffix_spellings_match_their_wrapper_spellings() {
    for (wrapper, text) in [
        ("gemma3", "gemma3_text"),
        ("gemma4", "gemma4_text"),
        ("gemma4_unified", "gemma4_unified_text"),
        ("llama4", "llama4_text"),
        ("muse_glimmer", "muse_glimmer_text"),
    ] {
        // Decoder spelling alone (no wrapper `model_type`), as a text-only
        // conversion of the checkpoint would carry it.
        let text_only = json!({
            "text_config": {
                "model_type": text,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 64
            }
        });
        assert_eq!(model_types(&text_only), vec![wrapper.to_string()]);
        assert!(
            snapshot_family_is_model_aware(&text_only, KvArchKind::Standard, 0),
            "{text}"
        );
        // Mixed-case spelling normalizes the same way.
        let upper = json!({ "model_type": text.to_ascii_uppercase() });
        assert_eq!(model_types(&upper), vec![wrapper.to_string()]);
    }
}

#[test]
fn per_token_estimates_match_real_checkpoint_boundary_snapshots() {
    // First-turn `Boundary` entries (prefill from token 0, no sliding layer
    // wrapped yet) logged by `mlxcel-server` on GB10 for #1761, as
    // (config, token_len, entry_bytes).
    let measured = [
        (
            "gemma3_text",
            gemma3_4b_vlm_config(),
            2614u64,
            368_174_024u64,
        ),
        (
            "gemma4_unified_text",
            gemma4_unified_12b_config(),
            2614,
            902_694_208,
        ),
        (
            "muse_glimmer_text",
            muse_glimmer_30b_config(),
            2771,
            148_150_600,
        ),
    ];
    for (spelling, cfg, tokens, bytes) in measured {
        let rec = recommend_model_snapshot_capacity_from_config(
            &cfg,
            0,
            PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
            Some(100 * 1024 * 1024 * 1024),
            KVCacheMode::Fp16,
        )
        .expect("recommendation");
        let estimated_per_token = rec.entry_bytes as f64 / rec.representative_tokens as f64;
        let measured_per_token = bytes as f64 / tokens as f64;
        assert!(
            (measured_per_token / estimated_per_token - 1.0).abs() < 0.02,
            "{spelling}: measured {measured_per_token} vs estimated {estimated_per_token}"
        );
    }
}

/// `qwen4_exp` (issue #2885): the recommendation counts the KV on the 12
/// attention layers plus the state that does not live in the KV cache, per
/// the layout in `src/models/qwen4_exp_snapshot.rs`.
#[test]
fn qwen4_exp_counts_recurrent_state_and_qsa_index() {
    let cfg = json!({
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "hidden_size": 2560,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "ple_layer_ids": [2],
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "layer_types": ["linear_attention"]
        }
    });
    let rec = recommend_model_snapshot_capacity_from_config(
        &cfg,
        8192,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        Some(256 * 1024 * 1024 * 1024),
        KVCacheMode::Fp16,
    )
    .expect("qwen4_exp gets a model-aware default");

    assert_eq!(
        rec.kv_bytes_at_representative_tokens,
        12 * 2 * 2 * 256 * 2 * 8192
    );
    let linear = 36;
    let state = 48 * 128 * 128 * 4;
    let window = 3 * (2 * 16 * 128 + 48 * 128) * 2;
    let ple = 9 * 2560 * 2;
    let per_token = 128 * 2 + (128 * 2usize).div_ceil(4) + 12;
    let expected = linear * (state + window) + ple + 12 * per_token * 8192;
    assert_eq!(rec.fixed_state_bytes, expected);
    assert_eq!(
        rec.entry_bytes,
        rec.kv_bytes_at_representative_tokens + expected
    );
    assert!(
        rec.capacity_bytes >= 6 * rec.entry_bytes,
        "six representative snapshots fit on a roomy host"
    );
}

#[test]
fn keep_previous_turn_raises_the_implicit_target_by_half() {
    let cfg = json!({
        "model_type": "qwen3_next",
        "num_hidden_layers": 64,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4
    });
    let memory = Some(64 * 1024 * 1024 * 1024);
    let base = recommend_model_snapshot_capacity_from_config(
        &cfg,
        131_072,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        memory,
        KVCacheMode::Fp16,
    )
    .expect("default recommendation");
    let kept = recommend_model_snapshot_capacity_from_config_with_entries(
        &cfg,
        131_072,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        memory,
        model_aware_snapshot_target_entries(true),
        KVCacheMode::Fp16,
    )
    .expect("keep-previous-turn recommendation");

    assert_eq!(model_aware_snapshot_target_entries(false), 6);
    assert_eq!(kept.target_entries, 9);
    assert_eq!(kept.entry_bytes, base.entry_bytes);
    assert_eq!(kept.capacity_bytes, base.entry_bytes * 9);
    assert_eq!(base.capacity_bytes, base.entry_bytes * 6);

    // The quarter-of-free-memory ceiling still binds.
    let tight = recommend_model_snapshot_capacity_from_config_with_entries(
        &cfg,
        131_072,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        Some(16 * 1024 * 1024 * 1024),
        9,
        KVCacheMode::Fp16,
    )
    .expect("tight recommendation");
    assert_eq!(tight.capacity_bytes, 4 * 1024 * 1024 * 1024);
}

#[test]
fn state_checkpoint_default_counts_float32_recurrent_state_only() {
    // qwen3.8-27b: 48 GatedDeltaNet layers of a 48x128x128 float32 state and
    // a 3-row bf16 convolution window; no attention KV.
    let cfg = json!({
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 64,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4
        }
    });
    let rec = recommend_state_checkpoint_capacity_from_config(&cfg, Some(64 << 30))
        .expect("a hybrid family gets a checkpoint budget");
    let per_layer = 48 * 128 * 128 * 4 + 3 * (2 * 16 * 128 + 48 * 128) * 2;
    assert_eq!(rec.entry_bytes, 48 * per_layer);
    assert_eq!(
        rec.capacity_bytes,
        rec.entry_bytes * MODEL_AWARE_STATE_CHECKPOINT_TARGET_ENTRIES as usize
    );

    // A small host clamps the budget to an eighth of what is left.
    let tight =
        recommend_state_checkpoint_capacity_from_config(&cfg, Some(4 << 30)).expect("still sized");
    assert_eq!(tight.capacity_bytes, (4usize << 30) / 8);
}

#[test]
fn state_checkpoint_default_leaves_out_the_qwen4_exp_index() {
    let cfg = json!({
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "num_hidden_layers": 48,
            "hidden_size": 2560,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "ple_layer_ids": [2],
            "ple_conv_kernel_size": 4,
            "ngram_size": 3
        }
    });
    let rec = recommend_state_checkpoint_capacity_from_config(&cfg, None).expect("sized");
    let state = 48 * 128 * 128 * 4;
    let window = 3 * (2 * 16 * 128 + 48 * 128) * 2;
    assert_eq!(rec.entry_bytes, 36 * (state + window) + 9 * 2560 * 2);
}

#[test]
fn attention_only_families_get_no_state_checkpoint_budget() {
    assert!(
        recommend_state_checkpoint_capacity_from_config(&gemma4_31b_vlm_config(), None).is_none()
    );
    assert!(
        recommend_state_checkpoint_capacity_from_config(&llama4_scout_config(), None).is_none()
    );
}

/// DeepSeek V2-Lite reduced to the fields the estimator reads: 27 layers,
/// 1152 latent bytes per token per layer against 10240 decompressed.
fn deepseek_v2_lite_config() -> Value {
    json!({
        "model_type": "deepseek_v2",
        "num_hidden_layers": 27,
        "num_attention_heads": 16,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 128,
        "v_head_dim": 128,
    })
}

/// #3153: a Turbo KV mode declines the absorbed latent at runtime, so a KV
/// store entry is the decompressed per-head K/V. Sizing it as the latent left
/// the store about 8.9x short of what the scheduler parks.
#[test]
fn deepseek_v2_kv_store_entry_follows_the_kv_cache_mode() {
    let cfg = deepseek_v2_lite_config();
    let budget = Some(100 * 1024 * 1024 * 1024);
    let rec = |mode| {
        recommend_model_kv_store_capacity_from_config(
            &cfg,
            0,
            PromptCacheConfig::DEFAULT_CAPACITY_BYTES,
            budget,
            mode,
        )
        .expect("deepseek_v2 donates into the KV store")
    };
    let tokens = MODEL_AWARE_SNAPSHOT_CONTEXT_TOKENS as usize;
    let decompressed = 27 * 10240 * tokens;
    let latent = 27 * 1152 * tokens;

    let turbo = rec(KVCacheMode::Turbo4Asym);
    assert_eq!(turbo.entry_bytes, decompressed);
    assert_eq!(turbo.capacity_bytes, 6 * decompressed);

    let fp16 = rec(KVCacheMode::Fp16);
    if mlxcel_core::mla::absorbed_enabled() {
        assert_eq!(fp16.entry_bytes, latent);
        assert!(turbo.entry_bytes > fp16.entry_bytes);
    } else {
        assert_eq!(fp16.entry_bytes, turbo.entry_bytes);
    }

    // INT8 stores the latent affine-quantized under absorbed decode (672
    // bytes per token per layer, #3155) and per-head rows at half the element
    // width without it.
    let int8 = rec(KVCacheMode::Int8);
    if mlxcel_core::mla::absorbed_enabled() {
        assert_eq!(int8.entry_bytes, 27 * 672 * tokens);
        assert!(int8.entry_bytes < fp16.entry_bytes);
    } else {
        assert_eq!(int8.entry_bytes, decompressed / 2);
    }
}

/// Issue #3767: a `qwen4_moe` config (Qwen4-35B-A3B) is sized exactly like
/// the `qwen4_exp` config with the same geometry. A literal `"qwen4_exp"`
/// compare in the state sizing returned zero fixed state for it, i.e. a
/// budget that ignored the GatedDeltaNet state and the QSA index.
#[test]
fn every_qwen4_exp_family_model_type_is_sized_as_qwen4_exp() {
    let text = json!({
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "hidden_size": 2048,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "ple_layer_ids": [2],
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4
    });
    let recommend = |model_type: &str, text_type: Option<&str>| {
        let mut text = text.clone();
        if let Some(text_type) = text_type {
            text["model_type"] = json!(text_type);
        }
        recommend_model_snapshot_capacity_from_config(
            &json!({"model_type": model_type, "text_config": text}),
            8192,
            PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
            Some(256 * 1024 * 1024 * 1024),
            KVCacheMode::Fp16,
        )
        .unwrap_or_else(|| panic!("{model_type} gets a model-aware default"))
    };
    let reference = recommend("qwen4_exp", Some("qwen4_exp_text"));
    assert!(reference.fixed_state_bytes > 0);
    for (model_type, text_type) in [
        ("qwen4_moe", Some("qwen4_moe_text")),
        ("qwen4_moe", None),
        ("qwen4_moe_text", None),
    ] {
        let rec = recommend(model_type, text_type);
        assert_eq!(
            rec.fixed_state_bytes, reference.fixed_state_bytes,
            "{model_type}"
        );
        assert_eq!(rec.entry_bytes, reference.entry_bytes, "{model_type}");
    }
    for model_type in mlxcel_core::drafter::QWEN4_EXP_FAMILY_MODEL_TYPES {
        assert_eq!(
            recommend(model_type, None).fixed_state_bytes,
            reference.fixed_state_bytes,
            "{model_type}"
        );
    }
}

/// A Nemotron Omni wrapper config (Nemotron 3.5 Super VL ships
/// `nemotron_h_omni`, Nano Omni `NemotronH_Nano_Omni_Reasoning_V3`): the
/// decoder lives under `llm_config`, not `text_config` (issue #3898).
fn nemotron_omni_config(model_type: &str) -> Value {
    json!({
        "model_type": model_type,
        "architectures": ["NemotronH_Omni_Reasoning_V3"],
        "llm_config": {
            "model_type": "nemotron_h",
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "mamba_num_heads": 128,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "n_groups": 8,
            "conv_kernel": 4,
            "expand": 2,
            "max_position_embeddings": 1_048_576,
            "mamba_ssm_cache_dtype": "float32",
            "layers_block_type": super_vl_block_types()
        },
        "vision_config": {"model_type": "radio"}
    })
}

/// Nemotron 3.5 Super VL's 88 decoder blocks: 40 Mamba-2, 8 attention and
/// 40 MoE (their order does not change the sizing).
fn super_vl_block_types() -> Vec<&'static str> {
    let mut types = vec!["mamba"; 40];
    types.extend(["attention"; 8]);
    types.extend(["moe"; 40]);
    types
}

#[test]
fn nemotron_h_snapshot_counts_its_mamba_state() {
    let decoder = nemotron_omni_config("nemotron_h_omni")["llm_config"].clone();
    let rec = recommend_model_snapshot_capacity_from_config(
        &decoder,
        0,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        None,
        KVCacheMode::Fp16,
    )
    .unwrap();
    // 40 Mamba layers x (float32 SSM 128 x 64 x 128 + bf16 conv
    // (8192 + 2 x 8 x 128) x 3). On GB10 the Super VL pack's entries measured
    // 173.7 MB on average at 489 to 609 tokens: this state plus about 8 KiB
    // of attention KV per token.
    assert_eq!(rec.fixed_state_bytes, 40 * (4_194_304 + 61_440));
    assert_eq!(
        rec.entry_bytes,
        rec.kv_bytes_at_representative_tokens + rec.fixed_state_bytes
    );
    assert!(rec.capacity_bytes > PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES);
}

#[test]
fn nemotron_omni_wrapper_is_sized_from_its_llm_config() {
    for model_type in [
        "nemotron_h_omni",
        "NemotronH_Nano_Omni_Reasoning_V3",
        "nemotron_h_nano_omni",
    ] {
        let wrapper = nemotron_omni_config(model_type);
        let rec = recommend_model_snapshot_capacity_from_config(
            &wrapper,
            0,
            PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
            None,
            KVCacheMode::Fp16,
        )
        .unwrap_or_else(|| panic!("{model_type}: the wrapper got no model-aware snapshot raise"));
        let decoder = recommend_model_snapshot_capacity_from_config(
            &wrapper["llm_config"],
            0,
            PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
            None,
            KVCacheMode::Fp16,
        )
        .expect("the bare decoder is model-aware");
        assert_eq!(rec.entry_bytes, decoder.entry_bytes, "{model_type}");
        assert_eq!(rec.capacity_bytes, decoder.capacity_bytes, "{model_type}");
        assert_eq!(rec.architecture, decoder.architecture, "{model_type}");
        assert!(rec.capacity_bytes > PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES);
    }
}

#[test]
fn llm_config_is_not_unwrapped_for_other_families() {
    // `llm_config` means something else elsewhere; only the Nemotron Omni
    // wrapper (and OXR, through the shared helper) is read through it.
    let mut other = nemotron_omni_config("nemotron_h_omni");
    other["model_type"] = json!("some_other_vlm");
    assert!(
        recommend_model_snapshot_capacity_from_config(
            &other,
            0,
            PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
            None,
            KVCacheMode::Fp16,
        )
        .is_none()
    );
}

#[test]
fn mellum_snapshot_store_is_sized_for_a_full_kv_entry() {
    // Mellum keeps a scheduler-owned KV state and reuses it only through
    // snapshots, like the other attention-only snapshot families (#3898).
    let mut layer_types = Vec::new();
    for _ in 0..7 {
        layer_types.extend([
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ]);
    }
    let cfg = json!({
        "model_type": "mellum",
        "hidden_size": 2304,
        "num_hidden_layers": 28,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "sliding_window": 1024,
        "layer_types": layer_types,
        "max_position_embeddings": 131_072
    });
    let rec = recommend_model_snapshot_capacity_from_config(
        &cfg,
        0,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
        None,
        KVCacheMode::Fp16,
    )
    .expect("Mellum gets a model-aware snapshot raise");
    // Unwindowed: 28 layers x 8192 tokens x 4 KV heads x 128 x (K + V) x fp16.
    assert_eq!(rec.entry_bytes, 28 * 8192 * 4 * 128 * 2 * 2);
    assert!(rec.capacity_bytes > PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES);
}
