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
fn cascade3_rejects_a_gap_in_numbered_experts() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut cfg = config();
    cfg.n_routed_experts = Some(8);
    let mut weights = mlxcel_core::weights::WeightMap::new();
    let root = "backbone.layers.0.mixer.experts";
    for e in (0..8).filter(|&e| e != 3) {
        weights.insert(
            format!("{root}.{e}.up_proj.weight"),
            mlxcel_core::ones(&[2, 2], mlxcel_core::dtype::FLOAT32),
        );
    }
    let err = super::NemotronHModel::sanitize_weights(weights, &cfg)
        .err()
        .expect("a missing expert must not truncate the bank");
    assert!(err.contains(&format!("{root}.3.up_proj.weight")), "{err}");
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

/// A three-layer bf16 Nemotron-H (Mamba, MoE, attention) shaped like the
/// Hugging Face Cascade-3 export: per-expert `experts.E.*` planes, and `A_log`
/// stored in bf16 as Cascade-3 ships it.
fn tiny_bf16_model() -> super::NemotronHModel {
    use mlxcel_core::weights::WeightMap;
    use mlxcel_core::{MlxArray, UniquePtr, dtype};

    let mut config: NemotronHConfig = serde_json::from_value(serde_json::json!({
        "model_type": "nemotron_h",
        "vocab_size": 32,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "mamba_num_heads": 2,
        "mamba_head_dim": 4,
        "ssm_state_size": 4,
        "conv_kernel": 4,
        "n_groups": 1,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "moe_shared_expert_intermediate_size": 16,
        "n_shared_experts": 1,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.5,
        "hybrid_override_pattern": "ME*",
    }))
    .expect("tiny bf16 Nemotron-H config parses");
    config.post_init().expect("tiny config is valid");
    let block_types: Vec<super::BlockType> = config
        .hybrid_override_pattern
        .clone()
        .unwrap()
        .iter()
        .map(|name| super::BlockType::from_str(name))
        .collect();

    let bf16 = |shape: &[i32], scale: f32| -> UniquePtr<MlxArray> {
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((i * 7 % 13) as f32 - 6.0) * scale)
            .collect();
        mlxcel_core::astype(&mlxcel_core::from_slice_f32(&data, shape), dtype::BFLOAT16)
    };
    let mut w = WeightMap::new();
    let mut put = |k: String, v: UniquePtr<MlxArray>| {
        w.insert(k, v);
    };
    put("backbone.embeddings.weight".into(), bf16(&[32, 8], 0.1));
    put("lm_head.weight".into(), bf16(&[32, 8], 0.05));
    put("backbone.norm_f.weight".into(), bf16(&[8], 0.1));
    for layer in 0..3 {
        put(
            format!("backbone.layers.{layer}.norm.weight"),
            bf16(&[8], 0.1),
        );
    }
    // Mamba: intermediate 8, conv_dim 8 + 2 * 4 = 16, in_proj 8 + 16 + 2.
    let m = "backbone.layers.0.mixer";
    put(format!("{m}.in_proj.weight"), bf16(&[26, 8], 0.05));
    put(format!("{m}.conv1d.weight"), bf16(&[16, 1, 4], 0.1));
    put(format!("{m}.conv1d.bias"), bf16(&[16], 0.01));
    put(format!("{m}.dt_bias"), bf16(&[2], 0.1));
    put(format!("{m}.A_log"), bf16(&[2], 0.1));
    put(format!("{m}.D"), bf16(&[2], 0.1));
    put(format!("{m}.norm.weight"), bf16(&[8], 0.1));
    put(format!("{m}.out_proj.weight"), bf16(&[8, 8], 0.05));
    // MoE: four experts, top-2, one shared expert.
    let e = "backbone.layers.1.mixer";
    put(format!("{e}.gate.weight"), bf16(&[4, 8], 0.1));
    put(
        format!("{e}.gate.e_score_correction_bias"),
        mlxcel_core::zeros(&[4], dtype::FLOAT32),
    );
    for expert in 0..4 {
        put(
            format!("{e}.experts.{expert}.up_proj.weight"),
            bf16(&[16, 8], 0.02 * (expert as f32 + 1.0)),
        );
        put(
            format!("{e}.experts.{expert}.down_proj.weight"),
            bf16(&[8, 16], 0.02),
        );
    }
    put(
        format!("{e}.shared_experts.up_proj.weight"),
        bf16(&[16, 8], 0.02),
    );
    put(
        format!("{e}.shared_experts.down_proj.weight"),
        bf16(&[8, 16], 0.02),
    );
    // Attention.
    let a = "backbone.layers.2.mixer";
    put(format!("{a}.q_proj.weight"), bf16(&[8, 8], 0.03));
    put(format!("{a}.k_proj.weight"), bf16(&[8, 8], 0.03));
    put(format!("{a}.v_proj.weight"), bf16(&[8, 8], 0.03));
    put(format!("{a}.o_proj.weight"), bf16(&[8, 8], 0.03));

    let w = super::NemotronHModel::sanitize_weights(w, &config).expect("sanitize");
    super::NemotronHModel::from_weights(config, w, block_types).expect("tiny bf16 model builds")
}

/// A bf16 checkpoint keeps its residual stream in bf16 through every mixer.
///
/// A guard, not the #4161 regression (that is
/// `cascade3_bf16_expert_stacks_are_materialized_at_load`): Cascade-3 ships
/// `A_log` in bf16 and the SSM carries its state in float32, and a mixer that
/// handed float32 back would make every later bf16 `matmul` / `gather_mm`
/// promote its weight to float32, a full copy of each expert bank.
#[test]
fn cascade3_bf16_residual_stream_stays_bf16() {
    use mlxcel_core::dtype;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_bf16_model();
    // 40 tokens x top-2 = 80 pairs: the MoE takes its sorted prefill path.
    for len in [40usize, 1] {
        let ids: Vec<i32> = (0..len as i32).map(|i| i % 32).collect();
        let mut caches = model.make_caches();
        let input = mlxcel_core::from_slice_i32(&ids, &[1, len as i32]);
        let mut h = model.embeddings.forward(&input);
        assert_eq!(mlxcel_core::array_dtype(&h), dtype::BFLOAT16);
        for (i, (layer, cache)) in model.layers.iter().zip(caches.iter_mut()).enumerate() {
            h = match cache {
                super::NemotronLayerCache::Mamba(c) => layer.forward(&h, None, Some(c), None),
                super::NemotronLayerCache::Attention(kv) => layer.forward(&h, None, None, Some(kv)),
            };
            mlxcel_core::eval(&h);
            assert_eq!(
                mlxcel_core::array_dtype(&h),
                dtype::BFLOAT16,
                "layer {i} ({:?}) output dtype at {len} tokens",
                layer.block_type()
            );
        }
        let logits = model.forward_with_caches(&input, &mut model.make_caches());
        assert_eq!(mlxcel_core::array_dtype(&logits), dtype::BFLOAT16);
    }
}

/// A Hugging Face export's per-expert planes are stacked and evaluated at
/// load, so the first forward allocates no stacked plane of its own (#4161).
///
/// Left lazy, each `switch_mlp` stack ran inside the first forward: a fresh
/// plane was allocated per projection while the per-expert sources, resident
/// since load, were freed into MLX's buffer cache. On the 63 GB bf16
/// Cascade-3 that is a second copy of the expert weights at the first token,
/// and the host ran out of memory. The test reads the allocator's peak over
/// the first forward: a lazy stack shows up as one whole plane above the
/// resident weights, the forward's own activations are a few KiB.
///
/// CUDA only: on Metal `from_weights` evaluates every weight itself, so the
/// lazy control arm is stacked before its first forward, and the peak is
/// process-wide, which only the single-threaded CUDA suite keeps to this test.
/// A CUDA build whose default device is the CPU has no `gather_mm` for bf16 and
/// skips.
#[cfg(feature = "cuda")]
#[test]
fn cascade3_bf16_expert_stacks_are_materialized_at_load() {
    use mlxcel_core::memory::{active_memory, peak_memory, reset_peak_memory};
    use mlxcel_core::weights::WeightMap;
    use mlxcel_core::{MlxArray, UniquePtr, dtype};
    if !mlxcel_core::default_device_is_gpu() {
        eprintln!("skipping: MLX's default device is not a CUDA GPU");
        return;
    }
    let _guard = crate::models::embedding_test_support::mlx_test_guard();

    let (hidden, experts, ffn) = (64i32, 8i32, 2048i32);
    let mut config: NemotronHConfig = serde_json::from_value(serde_json::json!({
        "model_type": "nemotron_h",
        "vocab_size": 32,
        "hidden_size": hidden,
        "intermediate_size": ffn,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "mamba_num_heads": 2,
        "mamba_head_dim": 4,
        "ssm_state_size": 4,
        "conv_kernel": 4,
        "n_groups": 1,
        "n_routed_experts": experts,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": ffn,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.5,
        "hybrid_override_pattern": "EE",
    }))
    .expect("config parses");
    config.post_init().expect("config is valid");
    let block_types = vec![super::BlockType::MoE, super::BlockType::MoE];

    let bf16 = |shape: &[i32], scale: f32| -> UniquePtr<MlxArray> {
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((i * 7 % 13) as f32 - 6.0) * scale)
            .collect();
        let a = mlxcel_core::astype(&mlxcel_core::from_slice_f32(&data, shape), dtype::BFLOAT16);
        mlxcel_core::eval(&a);
        a
    };
    let mut w = WeightMap::new();
    w.insert(
        "backbone.embeddings.weight".into(),
        bf16(&[32, hidden], 0.1),
    );
    w.insert("lm_head.weight".into(), bf16(&[32, hidden], 0.05));
    w.insert("backbone.norm_f.weight".into(), bf16(&[hidden], 0.1));
    for layer in 0..2 {
        let m = format!("backbone.layers.{layer}.mixer");
        w.insert(
            format!("backbone.layers.{layer}.norm.weight"),
            bf16(&[hidden], 0.1),
        );
        w.insert(format!("{m}.gate.weight"), bf16(&[experts, hidden], 0.1));
        w.insert(
            format!("{m}.gate.e_score_correction_bias"),
            mlxcel_core::zeros(&[experts], dtype::FLOAT32),
        );
        for e in 0..experts {
            w.insert(
                format!("{m}.experts.{e}.up_proj.weight"),
                bf16(&[ffn, hidden], 0.01),
            );
            w.insert(
                format!("{m}.experts.{e}.down_proj.weight"),
                bf16(&[hidden, ffn], 0.01),
            );
        }
    }
    let plane_bytes = (experts * ffn * hidden * 2) as u64;
    let first_forward_extra = |model: &super::NemotronHModel| -> (u64, u64) {
        mlxcel_core::clear_memory_cache();
        let before = active_memory();
        reset_peak_memory();
        let ids: Vec<i32> = (0..5).collect();
        let input = mlxcel_core::from_slice_i32(&ids, &[1, 5]);
        let out = model.forward_with_caches(&input, &mut model.make_caches());
        mlxcel_core::eval(&out);
        (peak_memory().saturating_sub(before), before)
    };

    // Control arm: the same planes stacked lazily, as `sanitize_weights` did
    // before #4161. Built by hand, since the shared drain evaluates its stacks
    // on CUDA (#4211). Its first forward allocates at least one stacked plane,
    // which shows the measurement sees the failure.
    let mut lazy = WeightMap::new();
    for (k, v) in w.iter() {
        // A materialized copy, so the only lazy work left is the stacking.
        let copied = mlxcel_core::copy(v);
        mlxcel_core::eval(&copied);
        lazy.insert(k.clone(), copied);
    }
    for layer in 0..2 {
        let mixer = format!("backbone.layers.{layer}.mixer");
        for (proj, fc) in [("up_proj", "fc1"), ("down_proj", "fc2")] {
            let sources: Vec<UniquePtr<MlxArray>> = (0..experts)
                .map(|e| {
                    lazy.remove(&format!("{mixer}.experts.{e}.{proj}.weight"))
                        .expect("every expert has the plane")
                })
                .collect();
            lazy.insert(
                format!("{mixer}.switch_mlp.{fc}.weight"),
                mlxcel_core::stack_owned(&sources, 0),
            );
        }
    }
    let lazy_model = super::NemotronHModel::from_weights(config.clone(), lazy, block_types.clone())
        .expect("lazy model builds");
    let (lazy_extra, _) = first_forward_extra(&lazy_model);
    drop(lazy_model);
    assert!(
        lazy_extra >= plane_bytes,
        "control: a lazily stacked model allocated only {lazy_extra} bytes in its first \
         forward, under one {plane_bytes}-byte plane; the measurement cannot see the bug"
    );

    // A malformed second projection must not leave the first one cached.
    let mut bad = WeightMap::new();
    let root = "backbone.layers.0.mixer.experts";
    for e in 0..experts {
        bad.insert(
            format!("{root}.{e}.up_proj.weight"),
            bf16(&[ffn, hidden], 0.01),
        );
        let width = if e == 3 { ffn / 2 } else { ffn };
        bad.insert(
            format!("{root}.{e}.down_proj.weight"),
            bf16(&[hidden, width], 0.01),
        );
    }
    mlxcel_core::clear_memory_cache();
    let error = super::NemotronHModel::sanitize_weights(bad, &config)
        .err()
        .expect("mismatched second projection");
    assert!(error.contains("experts.3.down_proj.weight"), "{error}");
    mlxcel_core::synchronize_default();
    assert!(mlxcel_core::memory::cache_memory() < plane_bytes);

    let w = super::NemotronHModel::sanitize_weights(w, &config).expect("sanitize");
    let model = super::NemotronHModel::from_weights(config, w, block_types).expect("model builds");
    let (extra, before) = first_forward_extra(&model);
    assert!(
        extra < plane_bytes / 2,
        "the first forward allocated {extra} bytes above the {before} resident; \
         a {plane_bytes}-byte switch_mlp plane was stacked lazily at the first token"
    );
}
