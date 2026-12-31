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

//! Muse Glimmer under `--kv-cache-mode q4` (issue #4134) on a synthetic
//! two-layer decoder (one sliding, one global layer) whose head dim is a Q4
//! group: which caches store Q4, the DFlash rollback over a Q4 global layer,
//! and the prompt-cache snapshot of the scheduler-owned state.

use mlxcel_core::cache::{KVCacheMode, LayerState, LayerStateForward};
use mlxcel_core::drafter::dflash::{RowSpeculativeTarget, SpeculativeTarget};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::muse_glimmer::{
    MuseCache, MuseGlimmerTextConfig, MuseGlimmerTextModel, MuseGlimmerTextWrapper,
    speculative_buffer_size,
};
use crate::server::prompt_cache::state_snapshot::StatePolicy;

const HIDDEN: i32 = 16;
const VOCAB: i32 = 8;
const HEAD_DIM: i32 = 32;

fn config() -> MuseGlimmerTextConfig {
    serde_json::from_value(serde_json::json!({
        "model_type": "muse_glimmer_text",
        "hidden_size": HIDDEN,
        "intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "vocab_size": VOCAB,
        "tie_word_embeddings": false,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 16,
        "qk_scale_factor": 1.0,
        "output_multiplier": 0.2,
        "final_logit_softcapping": 20.0,
        "layer_rope_theta": [500000.0, null]
    }))
    .unwrap()
}

/// Deterministic, non-constant fill so positions and tokens are told apart.
fn varied(shape: &[i32], seed: usize, scale: f32) -> UniquePtr<MlxArray> {
    let len = shape.iter().product::<i32>() as usize;
    let values: Vec<f32> = (0..len)
        .map(|i| (((i * 7919 + seed * 104_729) % 211) as f32 / 211.0 - 0.5) * scale)
        .collect();
    mlxcel_core::from_slice_f32(&values, shape)
}

fn weights(config: &MuseGlimmerTextConfig) -> WeightMap {
    let q_out = (config.num_attention_heads * config.head_dim) as i32;
    let kv_out = (config.num_key_value_heads * config.head_dim) as i32;
    let inter = config.intermediate_size as i32;
    let root = "model.language_model";
    let mut w = WeightMap::new();
    w.insert(
        format!("{root}.embed_tokens.weight"),
        varied(&[VOCAB, HIDDEN], 1, 1.0),
    );
    w.insert(
        "lm_head.weight".to_string(),
        varied(&[VOCAB, HIDDEN], 2, 1.0),
    );
    w.insert(format!("{root}.norm.weight"), varied(&[HIDDEN], 3, 0.2));
    for layer in 0..config.num_hidden_layers {
        let p = format!("{root}.layers.{layer}");
        for (i, norm) in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ]
        .iter()
        .enumerate()
        {
            w.insert(
                format!("{p}.{norm}.weight"),
                varied(&[HIDDEN], 10 + i + layer, 0.2),
            );
        }
        let mut put = |name: &str, shape: &[i32], seed: usize| {
            w.insert(
                format!("{p}.{name}.weight"),
                varied(shape, seed + layer, 0.6),
            );
        };
        put("self_attn.q_proj", &[q_out, HIDDEN], 20);
        put("self_attn.gate_proj", &[q_out, HIDDEN], 25);
        put("self_attn.o_proj", &[HIDDEN, q_out], 30);
        put("self_attn.k_proj", &[kv_out, HIDDEN], 35);
        put("self_attn.v_proj", &[kv_out, HIDDEN], 40);
        put("mlp.gate_proj", &[inter, HIDDEN], 45);
        put("mlp.up_proj", &[inter, HIDDEN], 50);
        put("mlp.down_proj", &[HIDDEN, inter], 55);
    }
    w
}

fn model() -> MuseGlimmerTextModel {
    let config = config();
    MuseGlimmerTextModel::from_weights(
        &weights(&config),
        &config,
        "model.language_model",
        "lm_head",
        vec![200_001],
        vec![],
    )
    .unwrap()
}

fn q4_wrapper() -> MuseGlimmerTextWrapper {
    let wrapper = MuseGlimmerTextWrapper::new(model());
    wrapper.set_kv_cache_layer_modes(vec![KVCacheMode::Q4; 2]);
    wrapper
}

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    let diff = mlxcel_core::subtract(a, b);
    mlxcel_core::item_f32(&mlxcel_core::max_all(&mlxcel_core::abs(&diff)))
}

fn standard_mode(cache: &MuseCache) -> Option<KVCacheMode> {
    match cache {
        MuseCache::Standard(kv, _) => Some(kv.mode),
        MuseCache::Rotating(_, _) => None,
    }
}

/// A `q4` table stores the global layer in Q4 and keeps the sliding ring
/// FP16 in every cache builder, and the storage report says so.
#[test]
fn q4_table_reaches_every_cache_builder_on_global_layers_only() {
    let _guard = mlx_test_guard();
    let wrapper = q4_wrapper();
    assert_eq!(
        wrapper.kv_cache_storage_modes(),
        Some(vec![Some(KVCacheMode::Fp16), Some(KVCacheMode::Q4)])
    );
    assert_eq!(
        wrapper.kv_cache_layer_modes(),
        Some(vec![KVCacheMode::Q4; 2])
    );

    let state = wrapper.make_layer_state().expect("scheduler-owned state");
    assert!(matches!(&state[0], LayerState::Rotating(ring) if ring.mode == KVCacheMode::Fp16));
    assert!(matches!(&state[1], LayerState::Kv(kv) if kv.mode == KVCacheMode::Q4));

    let caches = wrapper.make_speculative_caches();
    assert_eq!(standard_mode(&caches[0]), None);
    assert_eq!(standard_mode(&caches[1]), Some(KVCacheMode::Q4));

    // Back to fp16: the default layout returns.
    wrapper.set_kv_cache_layer_modes(vec![KVCacheMode::Fp16; 2]);
    assert_eq!(wrapper.kv_cache_layer_modes(), None);
    let caches = wrapper.make_speculative_caches();
    assert_eq!(standard_mode(&caches[1]), Some(KVCacheMode::Fp16));
}

/// The DFlash rollback over a Q4 global layer: after a partial accept the
/// next verify block reads the same logits as caches that only ever saw the
/// committed tokens.
#[test]
fn q4_drafter_rollback_matches_a_cache_without_the_rejected_rows() {
    let _guard = mlx_test_guard();
    let wrapper = q4_wrapper();
    let prompt: Vec<i32> = (0..24).map(|i| (i * 3 + 1) % VOCAB).collect();
    let run =
        |caches: &mut Vec<MuseCache>, tokens: &[i32]| wrapper.verify_forward(&ids(tokens), caches);

    let mut caches = wrapper.make_speculative_caches();
    wrapper.enable_speculative_buffers(&mut caches, speculative_buffer_size(4));
    let _ = run(&mut caches, &prompt);
    let block = run(&mut caches, &[4, 5, 6, 7]);
    wrapper.rollback_partial(&mut caches, &block, 1, 4);
    assert!(caches.iter().all(|cache| cache.offset() == 26));
    let rolled = run(&mut caches, &[0, 1, 2, 3]);

    let mut clean = wrapper.make_speculative_caches();
    wrapper.enable_speculative_buffers(&mut clean, speculative_buffer_size(4));
    let _ = run(&mut clean, &prompt);
    let _ = run(&mut clean, &[4, 5]);
    let reference = run(&mut clean, &[0, 1, 2, 3]);

    let diff = max_abs_diff(&rolled.logits, &reference.logits);
    assert!(diff < 1e-4, "rolled-back Q4 caches diverge by {diff}");
}

/// A prompt-cache snapshot of the scheduler-owned state carries the Q4 global
/// layer: restored whole or truncated, it decodes the next token exactly as
/// the state it was taken from.
#[test]
fn q4_layer_state_snapshot_restores_whole_and_truncated() {
    let _guard = mlx_test_guard();
    let wrapper = q4_wrapper();
    let policy = StatePolicy::new(
        wrapper.layer_state_snapshot_spec().expect("snapshot spec"),
        wrapper.layer_state_kinds().expect("layer kinds"),
    );
    let prompt: Vec<i32> = (0..12).map(|i| (i * 5 + 2) % VOCAB).collect();
    let forward = |state: &mut Vec<LayerState>, tokens: &[i32]| {
        let input = ids(tokens);
        wrapper
            .forward_layer_state(
                &LayerStateForward::tokens(&input),
                &mut [state.as_mut_slice()],
            )
            .expect("forward")
    };

    let mut live = wrapper.make_layer_state().unwrap();
    let _ = forward(&mut live, &prompt);
    let snapshot = policy
        .snapshot(&live, prompt.len())
        .expect("snapshot")
        .expect("non-empty snapshot");
    assert!(snapshot.tensor("layer1.full.key_scales").is_some());

    let mut restored = policy
        .restore(wrapper.make_layer_state().unwrap(), &snapshot)
        .expect("restore");
    assert!(matches!(&restored[1], LayerState::Kv(kv) if kv.mode == KVCacheMode::Q4));
    let want = forward(&mut live, &[3]);
    let got = forward(&mut restored, &[3]);
    assert_eq!(max_abs_diff(&want, &got), 0.0);

    // Truncated to the first 8 tokens, then the remaining 4 re-prefilled.
    assert!(policy.truncatable_to(&snapshot, 8));
    let mut truncated = policy
        .restore_truncated(wrapper.make_layer_state().unwrap(), &snapshot, 8)
        .expect("truncated restore");
    let _ = forward(&mut truncated, &prompt[8..]);
    let got = forward(&mut truncated, &[3]);
    let mut cold = wrapper.make_layer_state().unwrap();
    let _ = forward(&mut cold, &prompt);
    let want = forward(&mut cold, &[3]);
    assert!(max_abs_diff(&want, &got) < 1e-5);

    // An FP16 state refuses a Q4 snapshot rather than misreading it.
    let fp16 = MuseGlimmerTextWrapper::new(model());
    assert!(
        policy
            .restore(fp16.make_layer_state().unwrap(), &snapshot)
            .is_err()
    );
}

/// Glimmer 1.5's trained K/V round trip is what a Q4 layer stores: V read
/// back from the cache equals `fractional_q4_qdq`, and K stored in the
/// reference's interleaved grouping equals `fractional_q4_qdq_rotary_halves`
/// in that grouping.
#[test]
fn q4_storage_reproduces_the_glimmer_1_5_round_trip() {
    use crate::models::muse_glimmer_kv_modes::rotary_groups_contiguous;
    use crate::models::muse_glimmer_numerics::{
        fractional_q4_qdq, fractional_q4_qdq_rotary_halves,
    };
    use mlxcel_core::layers::KVCache;

    let _guard = mlx_test_guard();
    let shape = [1, 2, 9, 128];
    let k = varied(&shape, 11, 3.0);
    let v = varied(&shape, 12, 3.0);
    let mut cache = KVCache::new_with_mode(KVCacheMode::Q4);
    let (got_k, got_v) =
        cache.update_and_fetch(rotary_groups_contiguous(&k, 32), mlxcel_core::copy(&v));
    let want_v = fractional_q4_qdq(&v, 32);
    let want_k = rotary_groups_contiguous(&fractional_q4_qdq_rotary_halves(&k, 32), 32);
    assert!(max_abs_diff(&got_v, &want_v) < 1e-5);
    assert!(max_abs_diff(&got_k, &want_k) < 1e-5);
}

/// Two rows of different lengths with Q4 global layers verify one block in one
/// forward, each on its own cache, and read what their own B = 1 caches read.
#[test]
fn q4_rows_verify_in_one_window_forward() {
    let _guard = mlx_test_guard();
    let wrapper = q4_wrapper();
    let prompts: Vec<Vec<i32>> = (0..2)
        .map(|r| {
            (0..24 - 5 * r)
                .map(|i| (i * 3 + r * 5 + 1) % VOCAB)
                .collect()
        })
        .collect();
    let blocks: [&[i32]; 2] = [&[4, 5, 6, 7], &[1, 0, 3, 2]];

    let mut caches: Vec<Vec<MuseCache>> = prompts
        .iter()
        .map(|prompt| {
            let mut row = wrapper.make_speculative_caches();
            wrapper.enable_speculative_buffers(&mut row, speculative_buffer_size(4));
            let _ = wrapper.verify_forward(&ids(prompt), &mut row);
            row
        })
        .collect();
    assert_eq!(standard_mode(&caches[1][1]), Some(KVCacheMode::Q4));
    let flat: Vec<i32> = blocks.iter().flat_map(|b| b.iter().copied()).collect();
    let mut rows: Vec<&mut [MuseCache]> = caches.iter_mut().map(Vec::as_mut_slice).collect();
    let batched =
        wrapper.verify_forward_rows(&mlxcel_core::from_slice_i32(&flat, &[2, 4]), &mut rows, &[]);

    for (r, prompt) in prompts.iter().enumerate() {
        let mut solo = wrapper.make_speculative_caches();
        wrapper.enable_speculative_buffers(&mut solo, speculative_buffer_size(4));
        let _ = wrapper.verify_forward(&ids(prompt), &mut solo);
        let single = wrapper.verify_forward(&ids(blocks[r]), &mut solo);
        let row = mlxcel_core::slice(
            &batched.logits,
            &[r as i32, 0, 0],
            &[r as i32 + 1, 4, VOCAB],
        );
        let diff = max_abs_diff(&row, &single.logits);
        assert!(diff < 1e-4, "row {r} diverges from its own burst by {diff}");
    }
}

/// The same round trip on BF16 rows, the dtype Glimmer 1.5's projections
/// return: a prefill fetch reads back exactly the reference's BF16 values.
/// Dequantizing with BF16 affine parameters moved 37% of them by one ulp.
#[test]
fn q4_bf16_fetch_is_bit_exact_to_the_glimmer_1_5_round_trip() {
    use crate::models::muse_glimmer_kv_modes::rotary_groups_contiguous;
    use crate::models::muse_glimmer_numerics::{
        fractional_q4_qdq, fractional_q4_qdq_rotary_halves,
    };
    use mlxcel_core::dtype::BFLOAT16;
    use mlxcel_core::layers::KVCache;

    let _guard = mlx_test_guard();
    let shape = [1, 2, 64, 128];
    let k = mlxcel_core::astype(&varied(&shape, 11, 3.0), BFLOAT16);
    let v = mlxcel_core::astype(&varied(&shape, 12, 3.0), BFLOAT16);
    let mut cache = KVCache::new_with_mode(KVCacheMode::Q4);
    let (got_k, got_v) =
        cache.update_and_fetch(rotary_groups_contiguous(&k, 32), mlxcel_core::copy(&v));
    let want_v = fractional_q4_qdq(&v, 32);
    let want_k = rotary_groups_contiguous(&fractional_q4_qdq_rotary_halves(&k, 32), 32);
    assert_eq!(mlxcel_core::array_dtype(&got_v), BFLOAT16);
    let bytes = |a: &MlxArray| {
        let a = mlxcel_core::contiguous(a, false);
        mlxcel_core::eval(&a);
        mlxcel_core::array_to_raw_bytes(&a)
    };
    assert!(
        bytes(&got_v) == bytes(&want_v),
        "V differs from the round trip"
    );
    assert!(
        bytes(&got_k) == bytes(&want_k),
        "K differs from the round trip"
    );
}
