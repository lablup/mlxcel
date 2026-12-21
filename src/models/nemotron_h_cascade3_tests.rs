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

//! NVIDIA Nemotron-Labs-Cascade-3-30B-A3B on the `nemotron_h` path (#4161).
//!
//! The fixture is the checkpoint's own `config.json`. Against the Nano 3
//! 30B-A3B reference it drops `time_step_limit` and `mamba_ssm_cache_dtype`,
//! adds an unused `dtype: "float32"` key, and raises
//! `max_position_embeddings` from 262144 to 1048576; everything that shapes
//! the network is identical.

use super::NemotronHConfig;
use crate::models::{ModelType, get_model_type};

const CONFIG: &str = include_str!("../../tests/fixtures/nemotron_cascade3/config.json");
const FIXTURE_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/nemotron_cascade3"
);

fn config() -> NemotronHConfig {
    let mut cfg: NemotronHConfig = serde_json::from_str(CONFIG).expect("deserialize Cascade-3");
    cfg.post_init().expect("post_init Cascade-3");
    cfg
}

#[test]
fn cascade3_config_routes_to_nemotron_h() {
    let detected = get_model_type(std::path::Path::new(FIXTURE_DIR)).expect("detect Cascade-3");
    assert_eq!(detected, ModelType::NemotronH);
}

/// The absent `time_step_limit` defaults to `(0.0, +inf)`, the value Nano's
/// config spells out as `[0.0, Infinity]`, so the dt clamp is unchanged.
#[test]
fn cascade3_config_defaults_time_step_limit_to_zero_inf() {
    let raw: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
    assert!(raw.get("time_step_limit").is_none());
    assert!(raw.get("mamba_ssm_cache_dtype").is_none());

    let cfg = config();
    assert_eq!(cfg.effective_time_step_limit(), (0.0, f32::INFINITY));
    // time_step_min / time_step_max are initialisation bounds, not the clamp.
    assert_eq!(cfg.time_step_min, Some(0.001));
    assert_eq!(cfg.time_step_max, Some(0.1));
}

/// The layer stack and shapes match Nano 3 30B-A3B, so no new architecture
/// path is involved; the 1M `max_position_embeddings` is carried only as
/// metadata (the attention layers are NoPE).
#[test]
fn cascade3_config_matches_the_nano_layer_stack() {
    let cfg = config();
    assert_eq!(cfg.num_hidden_layers, 52);
    let pattern = cfg.hybrid_override_pattern.as_ref().unwrap();
    let count = |code: &str| pattern.iter().filter(|c| c.as_str() == code).count();
    assert_eq!((count("M"), count("E"), count("*")), (23, 23, 6));
    assert_eq!(cfg.hidden_size, 2688);
    assert_eq!(cfg.num_attention_heads, 32);
    assert_eq!(cfg.num_key_value_heads, 2);
    assert_eq!(cfg.get_head_dim(), 128);
    assert_eq!(cfg.mamba_num_heads, 64);
    assert_eq!(cfg.mamba_head_dim, 64);
    assert_eq!(cfg.n_groups, 8);
    assert_eq!(cfg.ssm_state_size, 128);
    assert_eq!(cfg.vocab_size, 131072);
    assert_eq!(cfg.max_position_embeddings, Some(1_048_576));
}

/// `generation_config.json` lists both `</s>` (2) and `<|im_end|>` (11) as
/// EOS, while `config.json` names only 11; both must stop generation.
#[test]
fn cascade3_eos_ids_include_both_two_and_eleven() {
    let ids = crate::loading::read_eos_token_ids(std::path::Path::new(FIXTURE_DIR));
    assert!(ids.contains(&2), "{ids:?}");
    assert!(ids.contains(&11), "{ids:?}");
}

/// The prompt-cache snapshot sizing reads the model's shapes and the
/// operator's context, never `max_position_embeddings`: the Cascade-3 config
/// and the same config at Nano's 262144 size identically.
#[test]
fn cascade3_snapshot_sizing_ignores_max_position_embeddings() {
    use crate::server::prompt_cache::PromptCacheConfig;
    use crate::server::prompt_cache::snapshot_sizing::recommend_model_snapshot_capacity_from_config;
    use mlxcel_core::cache::KVCacheMode;

    let cascade: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
    let mut nano_sized = cascade.clone();
    nano_sized["max_position_embeddings"] = serde_json::json!(262_144);
    let recommend = |config: &serde_json::Value| {
        recommend_model_snapshot_capacity_from_config(
            config,
            0,
            PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES,
            None,
            KVCacheMode::Fp16,
        )
        .unwrap()
    };
    let (a, b) = (recommend(&cascade), recommend(&nano_sized));
    assert_eq!(a.entry_bytes, b.entry_bytes);
    assert_eq!(a.fixed_state_bytes, b.fixed_state_bytes);
    assert_eq!(a.representative_tokens, b.representative_tokens);
}
