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

//! Unit tests for the Qwen 3.5 DFlash speculative-decoding hooks.
//!
//! These tests cover the *standalone* helpers (the per-row attention-cache
//! compaction of the ragged batched rollback, and `sanitize_weights`'s
//! MTP-stripping path) without requiring a real model checkpoint, plus a
//! one-layer synthetic model for the batched `rollback_speculative_cache`
//! contract. The end-to-end real-checkpoint `forward_speculative` +
//! `rollback_speculative_cache` round trip is exercised by integration tests
//! gated behind hardware availability.

use super::pooled_model::Pooled;
use super::qwen3_5::{
    MRopePositionSource, Qwen35AttentionVariant, Qwen35Config, Qwen35Model,
    Qwen35UnsupportedConfig, compact_attention_rows, eos_token_ids_from_config,
    mrope_position_source, restore_text_model_prefix, sanitize_weights,
    validate_qwen35_wrapper_config, yarn_inv_freq,
};
use super::qwen3_next::{Qwen3NextAttention, Qwen3NextCache};
use mlxcel_core::cache::SequenceId;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;

fn assert_allclose(actual: &mlxcel_core::MlxArray, expected: &mlxcel_core::MlxArray) {
    let close = mlxcel_core::allclose(actual, expected, 1e-3, 1e-3);
    mlxcel_core::eval(&close);
    assert!(
        mlxcel_core::item_bool(&close),
        "tensors differ beyond tolerance"
    );
}

/// Build a synthetic Qwen 3.5 config with the smallest valid shape so we
/// can exercise the weight-sanitizer's MTP-stripping path without loading
/// a real checkpoint.
fn make_tiny_config() -> Qwen35Config {
    Qwen35Config {
        model_type: "qwen3_5".to_string(),
        hidden_size: 8,
        num_hidden_layers: 2,
        intermediate_size: 16,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: Some(4),
        linear_num_value_heads: 2,
        linear_num_key_heads: 2,
        linear_key_head_dim: 4,
        linear_value_head_dim: 4,
        linear_conv_kernel_dim: 4,
        num_experts: 0,
        num_experts_per_tok: 0,
        decoder_sparse_step: 1,
        moe_intermediate_size: 0,
        shared_expert_intermediate_size: 0,
        norm_topk_prob: true,
        rope_parameters: None,
        max_position_embeddings: None,
        full_attention_interval: 4,
        rms_norm_eps: 1e-6,
        tie_word_embeddings: false,
        attention_bias: false,
        vocab_size: 32,
        quantization: None,
        mlp_only_layers: vec![],
        output_gate_type: None,
        eos_token_id: None,
        layer_types: None,
    }
}

// ---------------------------------------------------------------------------
// Ragged batched rollback (issue #2442). The uniform clamp of #2353 is no
// longer the only accept policy: the per-row rollback compacts each row's
// accepted verify block back to that row's own logical end, so the rectangular
// attention cache again holds a contiguous prefix per row.
// ---------------------------------------------------------------------------

/// One `[B=2, H=1, bs=4, D=2]` attention cache whose row `r` holds the value
/// `10 * r + position`, so a moved block is identifiable per row.
fn synthetic_attention_cache() -> mlxcel_core::cache::KVCache {
    use mlxcel_core::cache::KVCache;
    let mut cache = KVCache::new();
    // Two prefill positions, then a 4-token verify block.
    let mut data = Vec::new();
    for r in 0..2 {
        for pos in 0..6 {
            for d in 0..2 {
                data.push((10 * r + pos) as f32 * 10.0 + d as f32);
            }
        }
    }
    let all = mlxcel_core::from_slice_f32(&data, &[2, 1, 6, 2]);
    let prefill = mlxcel_core::slice(&all, &[0, 0, 0, 0], &[2, 1, 2, 2]);
    let block = mlxcel_core::slice(&all, &[0, 0, 2, 0], &[2, 1, 6, 2]);
    let prefill_v = mlxcel_core::copy(&prefill);
    let _ = cache.update_and_fetch(prefill, prefill_v);
    let block_v = mlxcel_core::copy(&block);
    let _ = cache.update_and_fetch(block, block_v);
    cache
}

#[test]
fn compact_attention_rows_moves_each_row_block_to_its_own_valid_end() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut cache = synthetic_attention_cache();
    // Before: physical offset 6, block at [2, 6).
    // Row 0 accepted 3 of the 4 block tokens; row 1 accepted all 4.
    // Both rows' pre-round valid end was the prefill offset 2.
    compact_attention_rows(&mut cache, &[2, 2], &[2, 3], 2, 6);
    let keys = cache.keys.as_ref().expect("keys");
    let shape = mlxcel_core::array_shape(keys);
    // The Fp16 buffer is allocated in 256-slot steps, so read each row by its
    // own buffer stride.
    let stride = (shape[1] * shape[2] * shape[3]) as usize;
    let bytes = mlxcel_core::array_to_raw_bytes(keys);
    let vals: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // Row 0: positions 0..5 = prefill 0,10 then block 20,30,40; the stale
    // tail (position 5) is zeroed.
    let row0: Vec<f32> = vals[0..12].iter().step_by(2).copied().collect();
    assert_eq!(row0, vec![0.0, 10.0, 20.0, 30.0, 40.0, 0.0]);
    // Row 1: positions 0..6 = prefill 100,110 then block 120,130,140,150.
    let row1: Vec<f32> = vals[stride..stride + 12]
        .iter()
        .step_by(2)
        .copied()
        .collect();
    assert_eq!(row1, vec![100.0, 110.0, 120.0, 130.0, 140.0, 150.0]);
}

#[test]
fn compact_attention_rows_is_a_no_op_when_every_row_ends_at_the_offset() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut cache = synthetic_attention_cache();
    compact_attention_rows(&mut cache, &[2, 2], &[3, 3], 2, 6);
    let keys = cache.keys.as_ref().expect("keys");
    let shape = mlxcel_core::array_shape(keys);
    let stride = (shape[1] * shape[2] * shape[3]) as usize;
    let bytes = mlxcel_core::array_to_raw_bytes(keys);
    let vals: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // Every position keeps its original value: no row lagged the offset.
    let row0: Vec<f32> = vals[0..12].iter().step_by(2).copied().collect();
    let row1: Vec<f32> = vals[stride..stride + 12]
        .iter()
        .step_by(2)
        .copied()
        .collect();
    assert_eq!(row0, vec![0.0, 10.0, 20.0, 30.0, 40.0, 50.0]);
    assert_eq!(row1, vec![100.0, 110.0, 120.0, 130.0, 140.0, 150.0]);
}

/// A gated-delta layer followed by a full-attention layer, the smallest shape
/// `Qwen35Model::from_weights` accepts that has both cache kinds.
fn two_layer_config_with_vocab(vocab_size: usize) -> Qwen35Config {
    Qwen35Config {
        num_hidden_layers: 2,
        intermediate_size: 8,
        linear_key_head_dim: 2,
        linear_value_head_dim: 2,
        full_attention_interval: 2,
        vocab_size,
        rope_parameters: Some(serde_json::json!({ "partial_rotary_factor": 0.5 })),
        ..make_tiny_config()
    }
}

/// The two-layer synthetic model of [`two_layer_config_with_vocab`], vocab 8.
///
/// Also used by the server DFlash burst and scheduler routing tests (#2442),
/// which need a real `LoadedModel::Qwen35` without a checkpoint.
pub(crate) fn two_layer_model() -> Qwen35Model {
    two_layer_model_with_vocab(8)
}

/// [`two_layer_model`] behind a pool, for tests that drive scheduler
/// sequences by id: Qwen 3.5 keeps no per-sequence state in the model
/// (issue #3254).
pub(crate) fn pooled_two_layer_model() -> Pooled<Qwen35Model> {
    Pooled::new(two_layer_model())
}

/// [`two_layer_model_with_vocab`] behind a pool.
pub(crate) fn pooled_two_layer_model_with_vocab(vocab: usize) -> Pooled<Qwen35Model> {
    Pooled::new(two_layer_model_with_vocab(vocab))
}

/// [`two_layer_model`] with a `vocab`-entry embedding table and LM head, for
/// tests that need the logits to dominate memory (#3045).
pub(crate) fn two_layer_model_with_vocab(vocab: usize) -> Qwen35Model {
    let (weights, config) = two_layer_weights_and_config(vocab);
    Qwen35Model::from_weights(&weights, &config).expect("two-layer synthetic Qwen 3.5 must build")
}

/// The synthetic weights and config behind [`two_layer_model_with_vocab`], for
/// stage-model tests that load the same tensors through a layer filter.
pub(crate) fn two_layer_weights_and_config(vocab: usize) -> (WeightMap, Qwen35Config) {
    let vocab = vocab as i32;
    let mut weights = WeightMap::new();
    let mut put = |name: &str, shape: &[i32]| {
        let len: i32 = shape.iter().product();
        let values: Vec<f32> = (0..len).map(|i| 0.01 + (i % 17) as f32 * 0.003).collect();
        weights.insert(
            name.to_string(),
            mlxcel_core::from_slice_f32(&values, shape),
        );
    };
    put("model.embed_tokens.weight", &[vocab, 8]);
    put("model.layers.0.linear_attn.in_proj_qkv.weight", &[12, 8]);
    put("model.layers.0.linear_attn.in_proj_z.weight", &[4, 8]);
    put("model.layers.0.linear_attn.in_proj_b.weight", &[2, 8]);
    put("model.layers.0.linear_attn.in_proj_a.weight", &[2, 8]);
    put("model.layers.0.linear_attn.conv1d.weight", &[12, 4, 1]);
    put("model.layers.0.linear_attn.dt_bias", &[2]);
    put("model.layers.0.linear_attn.A_log", &[2]);
    put("model.layers.0.linear_attn.norm.weight", &[2]);
    put("model.layers.0.linear_attn.out_proj.weight", &[8, 4]);
    // q_proj carries the query and its output gate: 2 heads * 4 dims * 2.
    put("model.layers.1.self_attn.q_proj.weight", &[16, 8]);
    put("model.layers.1.self_attn.k_proj.weight", &[8, 8]);
    put("model.layers.1.self_attn.v_proj.weight", &[8, 8]);
    put("model.layers.1.self_attn.o_proj.weight", &[8, 8]);
    put("model.layers.1.self_attn.q_norm.weight", &[4]);
    put("model.layers.1.self_attn.k_norm.weight", &[4]);
    for layer in 0..2 {
        put(
            &format!("model.layers.{layer}.mlp.gate_proj.weight"),
            &[8, 8],
        );
        put(&format!("model.layers.{layer}.mlp.up_proj.weight"), &[8, 8]);
        put(
            &format!("model.layers.{layer}.mlp.down_proj.weight"),
            &[8, 8],
        );
        put(
            &format!("model.layers.{layer}.input_layernorm.weight"),
            &[8],
        );
        put(
            &format!("model.layers.{layer}.post_attention_layernorm.weight"),
            &[8],
        );
    }
    put("model.norm.weight", &[8]);
    put("lm_head.weight", &[vocab, 8]);
    (weights, two_layer_config_with_vocab(vocab as usize))
}

#[test]
fn issue_2572_qwen35_native_batched_decode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::batched_decode_harness::assert_model_owned_multistep_allowing_no_ids(
        pooled_two_layer_model,
        &[0, 3],
    );
    crate::models::batched_decode_harness::assert_model_owned_fresh_and_mixed(
        pooled_two_layer_model,
    );
}

fn mrope_positions(len: usize) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let mut positions = Vec::with_capacity(3 * len);
    for axis in 1..=3 {
        positions.extend((0..len).map(|position| (axis * position) as i32));
    }
    mlxcel_core::from_slice_i32(&positions, &[3, 1, len as i32])
}

fn assert_decode_row_close(
    actual: &mlxcel_core::MlxArray,
    row: usize,
    expected: &mlxcel_core::MlxArray,
    context: &str,
) {
    let shape = mlxcel_core::array_shape(actual);
    let actual = mlxcel_core::slice(actual, &[row as i32, 0, 0], &[row as i32 + 1, 1, shape[2]]);
    let delta = mlxcel_core::max_all(&mlxcel_core::abs(&mlxcel_core::subtract(&actual, expected)));
    mlxcel_core::eval(&delta);
    let max_abs = mlxcel_core::item_f32(&delta);
    assert!(
        max_abs <= 1e-5,
        "{context}, row {row} max abs error {max_abs}"
    );
}

#[test]
fn issue_2572_qwen35_mixed_mrope_and_text_rows_match_solo_decode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut model = pooled_two_layer_model();
    model.set_mrope(vec![1, 0, 0], 10_000.0, 2);

    let actual_ids = [SequenceId::from_raw(257_200), SequenceId::from_raw(257_201)];
    let reference_ids = [SequenceId::from_raw(257_202), SequenceId::from_raw(257_203)];
    let prompts: [&[i32]; 2] = [&[1, 2, 3], &[4, 5, 6, 7, 0]];
    model.set_mrope_state_for_sequence(actual_ids[0], mrope_positions(prompts[0].len()), 2);
    model.set_mrope_state_for_sequence(reference_ids[0], mrope_positions(prompts[0].len()), 2);

    let mut actual_caches = [model.make_caches(), model.make_caches()];
    let mut reference_caches = [model.make_caches(), model.make_caches()];
    for row in 0..2 {
        model.prepare_sequence_state(actual_ids[row]);
        model.prepare_sequence_state(reference_ids[row]);
        let input = mlxcel_core::from_slice_i32(prompts[row], &[1, prompts[row].len() as i32]);
        let actual_prefill = model.forward_with_sequence_id(
            &input,
            Some(actual_ids[row]),
            &mut actual_caches[row],
            None,
        );
        mlxcel_core::eval(&actual_prefill);
        let reference_prefill = model.forward_with_sequence_id(
            &input,
            Some(reference_ids[row]),
            &mut reference_caches[row],
            None,
        );
        mlxcel_core::eval(&reference_prefill);
    }

    for step in 0..4 {
        let tokens = [(step + 1) % 7, (step + 4) % 7];
        let expected: Vec<_> = (0..2)
            .map(|row| {
                let input = mlxcel_core::from_slice_i32(&[tokens[row]], &[1, 1]);
                let logits = model.forward_with_sequence_id(
                    &input,
                    Some(reference_ids[row]),
                    &mut reference_caches[row],
                    None,
                );
                mlxcel_core::eval(&logits);
                logits
            })
            .collect();
        let input = mlxcel_core::from_slice_i32(&tokens, &[2, 1]);
        let mut rows: Vec<_> = actual_caches.iter_mut().map(Vec::as_mut_slice).collect();
        let actual = model.forward_batched_with_ids(&input, Some(&actual_ids), &mut rows, None);
        mlxcel_core::eval(&actual);
        for (row, expected) in expected.iter().enumerate() {
            assert_decode_row_close(&actual, row, expected, &format!("decode step {step}"));
        }
    }
}

/// Verify `tokens` (`[B, 4]`) on fresh caches and roll back to `accepted`.
fn verify_and_rollback(
    model: &Qwen35Model,
    tokens: &[i32],
    accepted: &[i32],
) -> Vec<Qwen3NextCache> {
    let batch = accepted.len() as i32;
    let mut caches = model.make_speculative_caches_for_test();
    let input = mlxcel_core::from_slice_i32(tokens, &[batch, 4]);
    let out = model.forward_speculative(&input, &mut caches, &[]);
    let kept = model.rollback_speculative_cache(&mut caches, &out.gdn_states, accepted, 4);
    assert_eq!(kept, *accepted.iter().max().expect("at least one row"));
    caches
}

fn row(tensor: &mlxcel_core::MlxArray, r: i32) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let mut start = vec![0; mlxcel_core::array_shape(tensor).len()];
    let mut stop = mlxcel_core::array_shape(tensor);
    start[0] = r;
    stop[0] = r + 1;
    mlxcel_core::slice(tensor, &start, &stop)
}

/// A ragged batched accept (issue #2442) compacts each row to its own
/// logical end instead of panicking: every row's gated-delta state and conv
/// window match a B = 1 verify of that row rolled back to that row's accept,
/// and the shared attention offset lands at `max(accepted) + 1`.
#[test]
#[ignore = "requires serial MLX execution"]
fn rollback_speculative_cache_compacts_ragged_batched_accepts() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = two_layer_model();
    let rows = [[1, 2, 3, 4], [5, 6, 7, 0]];
    let accepted = [3, 1];
    let batched = verify_and_rollback(&model, rows.as_flattened(), &accepted);

    let Qwen3NextCache::Attention(kv) = &batched[1] else {
        panic!("layer 1 of the synthetic model is a full-attention layer");
    };
    assert_eq!(kv.offset, 4, "attention offset is max(accepted) + 1");
    let Qwen3NextCache::Linear(linear) = &batched[0] else {
        panic!("layer 0 of the synthetic model is a gated-delta layer");
    };
    let conv = linear.conv_state.as_ref().expect("conv state");
    assert_eq!(mlxcel_core::array_shape(conv)[0], 2);
    let state = linear.state_cache.as_ref().expect("gated-delta state");

    for (r, tokens) in rows.iter().enumerate() {
        let single = verify_and_rollback(&model, tokens, &[accepted[r]]);
        let Qwen3NextCache::Linear(want) = &single[0] else {
            unreachable!()
        };
        assert_allclose(
            &row(conv, r as i32),
            want.conv_state.as_ref().expect("B = 1 conv state"),
        );
        assert_allclose(
            &row(state, r as i32),
            want.state_cache.as_ref().expect("B = 1 gated-delta state"),
        );
    }
}

/// A uniform batched accept rolls every row back to the same position, and
/// each row ends up with the caches a B = 1 verify of that row rolled back to
/// the same accept holds: the attention KV keeps `accepted + 1` of the four
/// verify positions, and the gated-delta state and conv window match.
#[test]
#[ignore = "requires serial MLX execution"]
fn rollback_speculative_cache_rewinds_uniform_batched_accepts() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = two_layer_model();
    let rows = [[1, 2, 3, 4], [5, 6, 7, 0]];
    let batched = verify_and_rollback(&model, rows.as_flattened(), &[1, 1]);

    let Qwen3NextCache::Attention(kv) = &batched[1] else {
        panic!("layer 1 of the synthetic model is a full-attention layer");
    };
    assert_eq!(kv.offset, 2);
    let Qwen3NextCache::Linear(linear) = &batched[0] else {
        panic!("layer 0 of the synthetic model is a gated-delta layer");
    };
    assert_eq!(linear.offset, 2);
    let conv = linear.conv_state.as_ref().expect("conv state");
    assert_eq!(mlxcel_core::array_shape(conv), vec![2, 3, 12]);
    let state = linear.state_cache.as_ref().expect("gated-delta state");

    for (r, tokens) in rows.iter().enumerate() {
        let single = verify_and_rollback(&model, tokens, &[1]);
        let Qwen3NextCache::Linear(want) = &single[0] else {
            unreachable!()
        };
        assert_allclose(
            &row(conv, r as i32),
            want.conv_state.as_ref().expect("B = 1 conv state"),
        );
        assert_allclose(
            &row(state, r as i32),
            want.state_cache.as_ref().expect("B = 1 gated-delta state"),
        );
        let Qwen3NextCache::Attention(want_kv) = &single[1] else {
            unreachable!()
        };
        assert_eq!(want_kv.offset, 2);
    }
}

// ---------------------------------------------------------------------------
// `sanitize_weights` MTP stripping — the acceptance criterion that Qwen 3.5
// checkpoints' `mtp.*` weights are dropped without breaking the existing
// load path. mirrors the mlx-lm / mlx-vlm behavior.
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires serial MLX execution"]
fn sanitize_weights_drops_mtp_keys() {
    let mut weights = WeightMap::new();
    // Insert a few legitimate keys and several mtp.* keys that must be stripped.
    weights.insert(
        "model.embed_tokens.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 8], &[2, 4]),
    );
    weights.insert(
        "model.norm.weight".to_string(),
        mlxcel_core::from_slice_f32(&[1.0_f32; 4], &[4]),
    );
    weights.insert(
        "mtp.layers.0.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 16], &[4, 4]),
    );
    weights.insert(
        "mtp.embed_tokens.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 8], &[2, 4]),
    );
    weights.insert(
        "lm_head.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 8], &[2, 4]),
    );

    let config = make_tiny_config();
    let sanitized = sanitize_weights(weights, &config).unwrap();

    // mtp.* must be absent; legitimate keys must remain.
    assert!(
        sanitized.keys().all(|k| !k.starts_with("mtp.")),
        "mtp.* keys should have been removed; found: {:?}",
        sanitized.keys().collect::<Vec<_>>()
    );
    assert!(sanitized.contains_key("model.embed_tokens.weight"));
    assert!(sanitized.contains_key("model.norm.weight"));
    // tie_word_embeddings is false in the tiny config, so lm_head stays.
    assert!(sanitized.contains_key("lm_head.weight"));
}

#[test]
#[ignore = "requires serial MLX execution"]
fn sanitize_weights_drops_lm_head_when_tied_embeddings() {
    let mut weights = WeightMap::new();
    weights.insert(
        "model.embed_tokens.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 8], &[2, 4]),
    );
    weights.insert(
        "model.norm.weight".to_string(),
        mlxcel_core::from_slice_f32(&[1.0_f32; 4], &[4]),
    );
    weights.insert(
        "lm_head.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 8], &[2, 4]),
    );

    let mut config = make_tiny_config();
    config.tie_word_embeddings = true;
    let sanitized = sanitize_weights(weights, &config).unwrap();

    assert!(
        !sanitized.contains_key("lm_head.weight"),
        "lm_head.weight should have been dropped when tie_word_embeddings is true"
    );
    assert!(sanitized.contains_key("model.embed_tokens.weight"));
}

// ---------------------------------------------------------------------------
// `sanitize_weights` idempotency (issue #776): the norm `+1.0` shift must be
// layout-gated on the conv1d weight shape alone. A bundled `mtp.*` tensor
// must never force a second shift on an already-converted checkpoint, and a
// genuinely raw checkpoint must still shift exactly once.
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires serial MLX execution"]
fn sanitize_weights_is_idempotent_on_already_converted_checkpoint_with_stray_mtp_key() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = WeightMap::new();
    // Already-converted conv1d layout: `[out, kW, 1]` (last dim == 1).
    weights.insert(
        "model.layers.0.linear_attn.conv1d.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 16], &[4, 4, 1]),
    );
    // Already-shifted norm gammas (a raw gamma of 0.5 becomes 1.5 after a
    // single +1.0 shift; a second shift would produce 2.5).
    weights.insert(
        "model.norm.weight".to_string(),
        mlxcel_core::from_slice_f32(&[1.5_f32; 4], &[4]),
    );
    weights.insert(
        "model.layers.0.input_layernorm.weight".to_string(),
        mlxcel_core::from_slice_f32(&[1.5_f32; 8], &[8]),
    );
    weights.insert(
        "model.embed_tokens.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 8], &[2, 4]),
    );
    // A bundled MTP tensor, mirroring a future converted repo that ships the
    // MTP head alongside an already-sanitized main checkpoint.
    weights.insert(
        "mtp.layers.0.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 16], &[4, 4]),
    );

    let config = make_tiny_config();
    let sanitized = sanitize_weights(weights, &config).unwrap();

    // mtp.* must still be stripped.
    assert!(sanitized.keys().all(|k| !k.starts_with("mtp.")));

    // The norm gammas must be UNCHANGED (no second shift), not 2.5.
    assert_allclose(
        sanitized.get("model.norm.weight").unwrap(),
        &mlxcel_core::from_slice_f32(&[1.5_f32; 4], &[4]),
    );
    assert_allclose(
        sanitized
            .get("model.layers.0.input_layernorm.weight")
            .unwrap(),
        &mlxcel_core::from_slice_f32(&[1.5_f32; 8], &[8]),
    );

    // The already-converted conv1d weight must not be re-transposed: shape
    // stays `[out, kW, 1]`.
    let conv1d_shape = mlxcel_core::array_shape(
        sanitized
            .get("model.layers.0.linear_attn.conv1d.weight")
            .unwrap(),
    );
    assert_eq!(conv1d_shape, vec![4, 4, 1]);
}

#[test]
#[ignore = "requires serial MLX execution"]
fn sanitize_weights_shifts_norms_exactly_once_on_raw_layout() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = WeightMap::new();
    // Raw torch/HF conv1d layout: `[out, in, kW]` (last dim = kernel size != 1).
    weights.insert(
        "model.layers.0.linear_attn.conv1d.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 16], &[4, 1, 4]),
    );
    weights.insert(
        "model.norm.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.5_f32; 4], &[4]),
    );
    weights.insert(
        "model.layers.0.input_layernorm.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.5_f32; 8], &[8]),
    );
    weights.insert(
        "model.embed_tokens.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 8], &[2, 4]),
    );
    // A raw checkpoint that bundles the MTP head. This is the direction in which
    // dropping the `has_mtp` term could have lost coverage, so pin it: the raw
    // conv1d layout alone must still drive the shift.
    weights.insert(
        "mtp.layers.0.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 16], &[4, 4]),
    );

    let config = make_tiny_config();
    let sanitized = sanitize_weights(weights, &config).unwrap();

    assert!(sanitized.keys().all(|k| !k.contains("mtp.")));

    // The norm gammas must be shifted exactly once: 0.5 + 1.0 = 1.5.
    assert_allclose(
        sanitized.get("model.norm.weight").unwrap(),
        &mlxcel_core::from_slice_f32(&[1.5_f32; 4], &[4]),
    );
    assert_allclose(
        sanitized
            .get("model.layers.0.input_layernorm.weight")
            .unwrap(),
        &mlxcel_core::from_slice_f32(&[1.5_f32; 8], &[8]),
    );

    // The raw conv1d weight must be transposed to `[out, kW, 1]`.
    let conv1d_shape = mlxcel_core::array_shape(
        sanitized
            .get("model.layers.0.linear_attn.conv1d.weight")
            .unwrap(),
    );
    assert_eq!(conv1d_shape, vec![4, 4, 1]);
}

#[test]
#[ignore = "requires serial MLX execution"]
fn sanitize_weights_does_not_shift_norms_on_a_degenerate_conv1d_shape() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // A conv1d tensor of rank < 3 carries no layout information. The gate and the
    // transpose share `is_raw_conv1d_layout`, so such a tensor must read as
    // converted: nothing is transposed, and therefore nothing may be shifted.
    // Gating on `shape.last() != Some(&1)` instead would shift every norm here
    // while transposing no conv1d at all, which is the corruption issue #776 is
    // about.
    let mut weights = WeightMap::new();
    weights.insert(
        "model.layers.0.linear_attn.conv1d.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 16], &[4, 4]),
    );
    weights.insert(
        "model.norm.weight".to_string(),
        mlxcel_core::from_slice_f32(&[1.5_f32; 4], &[4]),
    );
    weights.insert(
        "model.embed_tokens.weight".to_string(),
        mlxcel_core::from_slice_f32(&[0.0_f32; 8], &[2, 4]),
    );

    let config = make_tiny_config();
    let sanitized = sanitize_weights(weights, &config).unwrap();

    assert_allclose(
        sanitized.get("model.norm.weight").unwrap(),
        &mlxcel_core::from_slice_f32(&[1.5_f32; 4], &[4]),
    );
    let conv1d_shape = mlxcel_core::array_shape(
        sanitized
            .get("model.layers.0.linear_attn.conv1d.weight")
            .unwrap(),
    );
    assert_eq!(conv1d_shape, vec![4, 4]);
}

// ---------------------------------------------------------------------------
// Config shape, pinned to the published Qwen3.8-27B checkpoint (#1163).
// ---------------------------------------------------------------------------

/// The `text_config` object of `mlx-community/Qwen3.8-27B-4bit`
/// (revision `3e6447f0`), reproduced inline so the test runs without the
/// 16 GB checkpoint. Trimmed only of the 64-entry `layer_types` array, which
/// mlxcel ignores in favour of the positional
/// `!(i + 1).is_multiple_of(full_attention_interval)` rule.
pub(crate) fn qwen3_8_27b_text_config() -> serde_json::Value {
    serde_json::json!({
        "attention_bias": false,
        "attention_dropout": 0.0,
        "attn_output_gate": true,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "initializer_range": 0.02,
        "intermediate_size": 17408,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": false,
        "num_attention_heads": 24,
        "num_hidden_layers": 64,
        "num_key_value_heads": 4,
        "output_gate_type": "swish",
        "pad_token_id": null,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": true,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default"
        },
        "tie_word_embeddings": false,
        "use_cache": true,
        "vocab_size": 248320
    })
}

/// The published `config.json` of `mlx-community/Qwen3.8-27B-4bit` minus the
/// `vision_config` and `quantization_config` objects, which are parsed by
/// other types.
fn qwen3_8_27b_wrapper_config() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "do_sample": true,
        "eos_token_id": [248046, 248044],
        "generation_config": {
            "bos_token_id": 248044,
            "do_sample": true,
            "eos_token_id": [248046, 248044],
            "pad_token_id": 248044,
            "temperature": 1.0,
            "top_k": 20,
            "top_p": 0.95
        },
        "image_token_id": 248056,
        "language_model_only": false,
        "model_type": "qwen3_5",
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        "temperature": 1.0,
        "text_config": qwen3_8_27b_text_config(),
        "tie_word_embeddings": false,
        "top_k": 20,
        "top_p": 0.95,
        "transformers_version": "5.8.0.dev0",
        "video_token_id": 248057,
        "vision_end_token_id": 248054,
        "vision_start_token_id": 248053
    })
}

/// Qwen3.8-27B loads on the `qwen3_5` path only because `Qwen35Config` has no
/// `deny_unknown_fields`: every key the generation added is dropped rather
/// than rejected. That is load-bearing and undocumented, so pin it. If a
/// future serde change starts rejecting `attn_output_gate`, `layer_types`,
/// `mamba_ssm_dtype`, `mtp_num_hidden_layers`, the top-level
/// `partial_rotary_factor`, or the nested `generation_config`, this test fails
/// instead of a user's load.
#[test]
fn qwen3_8_27b_text_config_parses_and_ignores_the_new_keys() {
    let config: Qwen35Config = serde_json::from_value(qwen3_8_27b_text_config())
        .expect("the published Qwen3.8-27B text_config must deserialize as Qwen35Config");

    assert_eq!(config.model_type, "qwen3_5_text");
    assert_eq!(config.hidden_size, 5120);
    assert_eq!(config.num_hidden_layers, 64);
    assert_eq!(config.num_attention_heads, 24);
    assert_eq!(config.num_key_value_heads, 4);
    assert_eq!(config.head_dim, Some(256));
    assert_eq!(config.vocab_size, 248320);
    assert_eq!(config.full_attention_interval, 4);
    assert_eq!(config.linear_num_value_heads, 48);
    assert_eq!(config.linear_num_key_heads, 16);
    assert!(!config.tie_word_embeddings);

    // `mlp_only_layers` is absent in Qwen3.8 (Qwen3.5 ships `[]`). The serde
    // default must keep it empty, and `is_moe_layer` must stay unreachable
    // because the checkpoint is dense (`num_experts` absent).
    assert!(config.mlp_only_layers.is_empty());
    assert_eq!(config.num_experts, 0);
    assert!(
        (0..config.num_hidden_layers).all(|i| !config.is_moe_layer(i)),
        "a dense checkpoint must not route any layer through the MoE branch"
    );

    // The generation added `output_gate_type`; mlxcel now reads it.
    assert_eq!(config.output_gate_type.as_deref(), Some("swish"));
    assert_eq!(config.mrope_interleaved(), Some(true));

    // `partial_rotary_factor` is duplicated at the text_config top level and
    // inside `rope_parameters`. mlxcel reads the nested one; both agree here,
    // and the top-level copy stays ignored.
    assert_eq!(config.rope_dims(), 64);

    // `rope_theta` is 1e7 for this family, not the 1e5 fallback.
    assert_eq!(
        config
            .rope_parameters
            .as_ref()
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(serde_json::Value::as_f64),
        Some(10_000_000.0)
    );

    // The positional linear/full schedule must reproduce the checkpoint's own
    // `layer_types` array: 16 full-attention layers out of 64, every fourth.
    assert_eq!(
        (0..config.num_hidden_layers)
            .filter(|&i| !config.is_linear_layer(i))
            .count(),
        16
    );

    config
        .validate_supported()
        .expect("the published checkpoint must pass validation");
}

/// The whole `config.json`, including keys nested outside `text_config`, must
/// keep parsing on the wrapper side too.
#[test]
fn qwen3_8_27b_wrapper_config_is_accepted() {
    let wrapper = qwen3_8_27b_wrapper_config();

    // `generation_config` nested inside config.json is new in Qwen3.8 and is
    // ignored by the loader (the sampler reads generation_config.json).
    assert!(wrapper.get("generation_config").is_some());
    // `language_model_only: false` is the only value with a code path.
    assert_eq!(
        wrapper.get("language_model_only").and_then(|v| v.as_bool()),
        Some(false)
    );
    validate_qwen35_wrapper_config(&wrapper).expect("language_model_only=false must load");

    // Qwen3.5 omits the key entirely; that must stay valid.
    let mut without = wrapper.clone();
    without
        .as_object_mut()
        .expect("wrapper config is an object")
        .remove("language_model_only");
    validate_qwen35_wrapper_config(&without).expect("an absent language_model_only must load");
}

// ---------------------------------------------------------------------------
// `validate_supported` — silently ignored keys are now named errors (#1163).
// ---------------------------------------------------------------------------

fn config_with(text_overrides: serde_json::Value) -> Qwen35Config {
    let mut value = qwen3_8_27b_text_config();
    let object = value.as_object_mut().expect("text config is an object");
    for (key, override_value) in text_overrides
        .as_object()
        .expect("overrides must be an object")
    {
        if override_value.is_null() {
            object.remove(key);
        } else {
            object.insert(key.clone(), override_value.clone());
        }
    }
    serde_json::from_value(value).expect("overridden config must still deserialize")
}

#[test]
fn output_gate_type_accepts_silu_swish_and_absent() {
    for gate in ["swish", "silu"] {
        config_with(serde_json::json!({ "output_gate_type": gate }))
            .validate_supported()
            .unwrap_or_else(|e| panic!("output_gate_type={gate:?} must load: {e}"));
    }
    // Every Qwen3.5 checkpoint omits the key; absent must remain valid.
    let absent = config_with(serde_json::json!({ "output_gate_type": null }));
    assert_eq!(absent.output_gate_type, None);
    absent
        .validate_supported()
        .expect("an absent output_gate_type must load");
}

#[test]
fn output_gate_type_sigmoid_is_a_named_error() {
    let err = config_with(serde_json::json!({ "output_gate_type": "sigmoid" }))
        .validate_supported()
        .expect_err("sigmoid has no code path and must not load");
    assert_eq!(
        err,
        Qwen35UnsupportedConfig::OutputGateType("sigmoid".to_string())
    );
    let message = err.to_string();
    assert!(
        message.contains("output_gate_type") && message.contains("sigmoid"),
        "error must name the key and the offending value, got: {message}"
    );
}

/// vLLM's `qwen_gdn_linear_attn.py` treats `swish` as an alias for `silu` and
/// does not lowercase either before comparing. A checkpoint spelling either
/// alias differently (`"SiLU"`) selects the exact math mlxcel already
/// implements and must not hard-fail.
#[test]
fn output_gate_type_matching_is_case_insensitive() {
    for gate in ["SiLU", "SILU", "Swish", "SWISH", "sIlU"] {
        config_with(serde_json::json!({ "output_gate_type": gate }))
            .validate_supported()
            .unwrap_or_else(|e| panic!("output_gate_type={gate:?} must load: {e}"));
    }

    // Case-insensitivity is scoped to the two implemented aliases; a
    // differently-cased spelling of the rejected value is still rejected.
    let err = config_with(serde_json::json!({ "output_gate_type": "SIGMOID" }))
        .validate_supported()
        .expect_err("SIGMOID has no code path regardless of casing and must not load");
    assert_eq!(
        err,
        Qwen35UnsupportedConfig::OutputGateType("SIGMOID".to_string())
    );
}

/// A 1,002,990-byte `output_gate_type` used to reproduce as 1,000,568 bytes
/// of process output. The error must cap the echoed value instead.
#[test]
fn output_gate_type_error_truncates_an_oversized_value() {
    let huge = "x".repeat(1_000_000);
    let err = config_with(serde_json::json!({ "output_gate_type": huge.clone() }))
        .validate_supported()
        .expect_err("an unrecognized output_gate_type must not load");
    let message = err.to_string();
    assert!(
        message.len() < 1_000,
        "error text must not echo the full oversized value, got {} bytes",
        message.len()
    );
    assert!(
        message.contains("..."),
        "a truncated value must be marked with an ellipsis, got: {message}"
    );
    assert!(
        !message.contains(&huge),
        "error text must not contain the full untruncated value"
    );
}

#[test]
fn mrope_interleaved_accepts_true_and_absent() {
    config_with(serde_json::json!({
        "rope_parameters": {
            "mrope_interleaved": true,
            "mrope_section": [11, 11, 10],
            "rope_theta": 10000000
        }
    }))
    .validate_supported()
    .expect("mrope_interleaved=true is the implemented layout");

    // Qwen3.5 omits the key.
    let absent = config_with(serde_json::json!({
        "rope_parameters": {
            "mrope_section": [11, 11, 10],
            "rope_theta": 10000000
        }
    }));
    assert_eq!(absent.mrope_interleaved(), None);
    absent
        .validate_supported()
        .expect("an absent mrope_interleaved must load");
}

#[test]
fn mrope_interleaved_false_is_a_named_error() {
    let err = config_with(serde_json::json!({
        "rope_parameters": {
            "mrope_interleaved": false,
            "mrope_section": [11, 11, 10],
            "rope_theta": 10000000
        }
    }))
    .validate_supported()
    .expect_err("InterleavedMRoPE is hardcoded, so a non-interleaved config must not load");
    assert_eq!(err, Qwen35UnsupportedConfig::MropeInterleavedDisabled);
}

/// Verified on a release binary before this fix: `mrope_interleaved: "false"`
/// and `mrope_interleaved: 0` both passed validation and loaded, because the
/// plain `.as_bool()` read treats a present-but-wrong-typed value the same as
/// an absent one. `mrope_interleaved: "false"` is precisely the
/// silently-wrong case `MropeInterleavedDisabled` exists to catch.
#[test]
fn mrope_interleaved_wrong_type_is_a_named_error_not_absent() {
    for bad_value in [serde_json::json!("false"), serde_json::json!(0)] {
        let config = config_with(serde_json::json!({
            "rope_parameters": {
                "mrope_interleaved": bad_value,
                "mrope_section": [11, 11, 10],
                "rope_theta": 10000000
            }
        }));
        // The permissive accessor reads a wrong-typed value as absent; that
        // is documented behavior for call sites that only need the
        // true/absent common case.
        assert_eq!(config.mrope_interleaved(), None);
        // validate_supported must not treat it as if the key were absent.
        let err = config
            .validate_supported()
            .expect_err("a wrong-typed mrope_interleaved must not load as if it were absent");
        assert!(
            matches!(err, Qwen35UnsupportedConfig::MropeInterleavedWrongType(_)),
            "expected MropeInterleavedWrongType, got: {err:?}"
        );
    }
}

#[test]
fn language_model_only_true_is_accepted() {
    let mut wrapper = qwen3_8_27b_wrapper_config();
    wrapper
        .as_object_mut()
        .expect("wrapper config is an object")
        .insert("language_model_only".to_string(), serde_json::json!(true));
    validate_qwen35_wrapper_config(&wrapper)
        .expect("a vision-stripped build is supported and must not be rejected (#1367)");
}

/// Verified on a release binary before this fix: `language_model_only:
/// "true"`, `1`, and `{}` all passed validation and loaded, because the plain
/// `.as_bool()` read treats a present-but-wrong-typed value the same as an
/// absent one.
#[test]
fn language_model_only_wrong_type_is_a_named_error_not_absent() {
    for bad_value in [
        serde_json::json!("true"),
        serde_json::json!(1),
        serde_json::json!({}),
    ] {
        let mut wrapper = qwen3_8_27b_wrapper_config();
        wrapper
            .as_object_mut()
            .expect("wrapper config is an object")
            .insert("language_model_only".to_string(), bad_value.clone());
        let err = validate_qwen35_wrapper_config(&wrapper).expect_err(&format!(
            "language_model_only={bad_value:?} must not load as if the key were absent"
        ));
        assert!(
            matches!(err, Qwen35UnsupportedConfig::LanguageModelOnlyWrongType(_)),
            "expected LanguageModelOnlyWrongType for {bad_value:?}, got: {err:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// MiniCPM-V 4.6's `text_config` reuses `Qwen35Config` as its language
// backbone (`load_minicpmv4_6_vlm` in `src/loading/vlm_special.rs`). The
// gated-delta / MRoPE invariants `validate_supported` enforces belong to
// `Qwen35Model`, not to the `qwen3_5` model_type string, so this path must
// reject the same unimplementable values the other five Qwen3.5-family sites
// do (S-M1).
// ---------------------------------------------------------------------------

/// Pinned to the published `text_config` of `mlx-community/MiniCPM-V-4_6`'s
/// Qwen3.5-Text backbone (verified against a local checkpoint's
/// `config.json`). `output_gate_type` and `rope_parameters.mrope_interleaved`
/// are both absent, matching every currently published checkpoint.
fn minicpmv4_6_text_config() -> serde_json::Value {
    serde_json::json!({
        "attention_bias": false,
        "attention_dropout": 0.0,
        "attn_output_gate": true,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 1024,
        "initializer_range": 0.02,
        "intermediate_size": 3584,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "mlp_only_layers": [],
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": false,
        "num_attention_heads": 8,
        "num_hidden_layers": 24,
        "num_key_value_heads": 2,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default"
        },
        "tie_word_embeddings": true,
        "vocab_size": 248094
    })
}

/// The published MiniCPM-V 4.6 checkpoint must still load: it declares no
/// value `validate_supported` rejects. This is the check S-M1 asked for
/// before wiring the call in, so a working load does not turn into a
/// startup failure.
#[test]
fn minicpmv4_6_text_config_passes_validate_supported() {
    let config: Qwen35Config = serde_json::from_value(minicpmv4_6_text_config())
        .expect("the published MiniCPM-V 4.6 text_config must deserialize as Qwen35Config");
    assert_eq!(config.output_gate_type, None);
    assert_eq!(config.mrope_interleaved(), None);
    config
        .validate_supported()
        .expect("the published MiniCPM-V 4.6 checkpoint must pass validation");
}

/// Before S-M1, `load_minicpmv4_6_vlm` parsed this exact shape and handed it
/// straight to `Qwen35Model::from_weights` without calling
/// `validate_supported`, so a MiniCPM-V 4.6 checkpoint declaring
/// `output_gate_type: "sigmoid"` would load and silently produce wrong
/// output instead of failing. This test fails without the call this fix
/// adds.
#[test]
fn minicpmv4_6_text_config_output_gate_type_sigmoid_is_a_named_error() {
    let mut value = minicpmv4_6_text_config();
    value
        .as_object_mut()
        .expect("text config is an object")
        .insert("output_gate_type".to_string(), serde_json::json!("sigmoid"));
    let config: Qwen35Config =
        serde_json::from_value(value).expect("overridden config must still deserialize");
    let err = config
        .validate_supported()
        .expect_err("sigmoid has no code path and must not load, even via the MiniCPM-V shape");
    assert_eq!(
        err,
        Qwen35UnsupportedConfig::OutputGateType("sigmoid".to_string())
    );
}

/// Same as above for the other implemented guard: `mrope_interleaved: false`
/// on the MiniCPM-V shape must be a named error, not a silent load.
#[test]
fn minicpmv4_6_text_config_mrope_interleaved_false_is_a_named_error() {
    let mut value = minicpmv4_6_text_config();
    value
        .as_object_mut()
        .expect("text config is an object")
        .get_mut("rope_parameters")
        .and_then(|rp| rp.as_object_mut())
        .expect("rope_parameters is an object")
        .insert("mrope_interleaved".to_string(), serde_json::json!(false));
    let config: Qwen35Config =
        serde_json::from_value(value).expect("overridden config must still deserialize");
    let err = config.validate_supported().expect_err(
        "InterleavedMRoPE is hardcoded, so a non-interleaved MiniCPM-V config must not load",
    );
    assert_eq!(err, Qwen35UnsupportedConfig::MropeInterleavedDisabled);
}

// ---------------------------------------------------------------------------
// `mrope_position_source` — chunked-prefill position_ids reuse (#1163).
// ---------------------------------------------------------------------------

/// Chunked prefill calls forward repeatedly with a growing `cache_offset`
/// while the stored `position_ids` covers the whole prompt. Each call must
/// slice its own window instead of reusing the head of the tensor or
/// recomputing. Mirrors Blaizzy/mlx-vlm#1741.
#[test]
fn mrope_position_source_slices_each_chunk_of_a_chunked_prefill() {
    // A 1024-token prompt whose MRoPE ids were computed once, then consumed
    // in 256-token chunks.
    let stored = [3, 1, 1024];
    let mut offset = 0;
    while offset < 1024 {
        assert_eq!(
            mrope_position_source(Some(&stored), 1, 256, offset),
            MRopePositionSource::SliceStored {
                start: offset,
                end: offset + 256,
            },
            "chunk at offset {offset} must slice its own window"
        );
        offset += 256;
    }

    // Decode step immediately after the prefill: the stored tensor is exactly
    // long enough for the last position, so it is still reusable.
    assert_eq!(
        mrope_position_source(Some(&stored), 1, 1, 1023),
        MRopePositionSource::SliceStored {
            start: 1023,
            end: 1024
        }
    );
}

#[test]
fn mrope_position_source_recomputes_when_the_window_runs_past_the_stored_ids() {
    let stored = [3, 1, 1024];
    // First decode step past the prompt: 1024 + 1 > 1024.
    assert_eq!(
        mrope_position_source(Some(&stored), 1, 1, 1024),
        MRopePositionSource::Recompute
    );
    // A chunk that starts inside the stored range but overruns it.
    assert_eq!(
        mrope_position_source(Some(&stored), 1, 256, 900),
        MRopePositionSource::Recompute
    );
}

/// Blaizzy/mlx-vlm#1040: a following request with a different batch size must
/// not reuse the stored ids, or the broadcast downstream is silently wrong.
#[test]
fn mrope_position_source_rejects_a_batch_mismatch_and_a_wrong_rank() {
    let stored = [3, 4, 1024];
    assert_eq!(
        mrope_position_source(Some(&stored), 1, 8, 0),
        MRopePositionSource::Recompute
    );
    assert_eq!(
        mrope_position_source(Some(&stored), 4, 8, 0),
        MRopePositionSource::SliceStored { start: 0, end: 8 }
    );

    // A 2-D tensor is not a `[3, batch, len]` MRoPE array.
    assert_eq!(
        mrope_position_source(Some(&[1, 1024]), 1, 8, 0),
        MRopePositionSource::Recompute
    );
}

#[test]
fn mrope_position_source_recomputes_when_nothing_is_stored() {
    assert_eq!(
        mrope_position_source(None, 1, 8, 0),
        MRopePositionSource::Recompute
    );
}

#[test]
fn eos_ids_come_from_the_config_when_declared() {
    // IndicOCR's Qwen3.5 fine-tune declares 262146, not the stock pair.
    let config = config_with(serde_json::json!({ "eos_token_id": 262146 }));
    assert_eq!(eos_token_ids_from_config(&config), vec![262146]);
    let config = config_with(serde_json::json!({ "eos_token_id": [248046, 248044] }));
    assert_eq!(eos_token_ids_from_config(&config), vec![248046, 248044]);
    // An absent or unusable value keeps the stock pair.
    let config = config_with(serde_json::json!({ "eos_token_id": null }));
    assert_eq!(eos_token_ids_from_config(&config), vec![248046, 248044]);
}

#[test]
fn a_normal_checkpoint_without_lm_head_still_fails_to_load() {
    // PR #3107 lets the MOSS-Image conditioner load head-free; the ordinary
    // text path must keep refusing a checkpoint that lost its head.
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut weights, config) = two_layer_weights_and_config(8);
    assert!(!config.tie_word_embeddings);
    weights.remove("lm_head.weight");
    assert!(Qwen35Model::from_weights(&weights, &config).is_err());
    assert!(Qwen35Model::from_weights_impl(&weights, &config, true, None).is_ok());
}

#[test]
fn the_bare_text_backbone_layout_gets_its_model_prefix_back() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tensor = || mlxcel_core::from_slice_f32(&[0.0], &[1]);
    let mut bare = WeightMap::new();
    for key in [
        "embed_tokens.weight",
        "layers.0.mlp.up_proj.weight",
        "norm.weight",
        "lm_head.weight",
    ] {
        bare.insert(key.to_string(), tensor());
    }
    let restored = restore_text_model_prefix(bare);
    let mut keys: Vec<_> = restored.keys().cloned().collect();
    keys.sort();
    assert_eq!(
        keys,
        [
            "lm_head.weight",
            "model.embed_tokens.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.norm.weight",
        ]
    );

    // An already wrapped checkpoint is left alone.
    let mut wrapped = WeightMap::new();
    wrapped.insert("model.norm.weight".to_string(), tensor());
    wrapped.insert("layers.extra".to_string(), tensor());
    let kept = restore_text_model_prefix(wrapped);
    assert!(kept.contains_key("layers.extra"));
    assert!(kept.contains_key("model.norm.weight"));
}

#[test]
fn prefill_hidden_encodes_every_prompt_from_a_fresh_state() {
    // The MOSS-Image conditioner encodes the positive and then the negative
    // prompt with one model; the second encode must not see the first's
    // tokens through a persistent cache.
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = two_layer_model();
    let first = mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]);
    let other = mlxcel_core::from_slice_i32(&[4, 5], &[1, 2]);
    let alone = model.forward_prefill_hidden(&first);
    mlxcel_core::eval(&alone);
    let _ = model.forward_prefill_hidden(&other);
    let again = model.forward_prefill_hidden(&first);
    assert_eq!(mlxcel_core::array_shape(&again), vec![1, 3, 8]);
    assert_allclose(&again, &alone);
}

// ---------------------------------------------------------------------------
// YaRN from `rope_parameters` (#3215, Blaizzy/mlx-vlm#2649).
// ---------------------------------------------------------------------------

/// `rope_parameters` of the `sensenova/SenseNova-6.8-Code2Video` text config
/// (Qwen3.5-27B: head_dim 256, partial rotary 0.25, so 64 rotary dims),
/// upstream's `QWEN3_5_YARN_PARAMETERS`.
pub(crate) fn sensenova_yarn_parameters() -> serde_json::Value {
    serde_json::json!({
        "type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": 262144,
        "rope_theta": 10000000,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25
    })
}

/// transformers 5.22.1 `ROPE_INIT_FUNCTIONS["yarn"]` on that config:
/// upstream's `QWEN3_5_YARN_HF_INV_FREQ`, digit for digit (hence `f64`).
const QWEN3_5_YARN_HF_INV_FREQ: [f64; 32] = [
    1.0,
    0.604296386,
    0.365174145,
    0.220673397,
    0.133352146,
    0.0805842131,
    0.0486967526,
    0.0294272732,
    0.0177827943,
    0.0107460786,
    0.00649381662,
    0.0039241896,
    0.00237137382,
    0.00143301266,
    0.000865964335,
    0.000490592909,
    0.000276699313,
    0.000155264934,
    8.66086484e-05,
    4.79758528e-05,
    2.63560341e-05,
    1.43341686e-05,
    7.69963208e-06,
    4.6528603e-06,
    2.81170674e-06,
    1.69910413e-06,
    1.02676245e-06,
    6.20468882e-07,
    3.7494712e-07,
    2.26579189e-07,
    1.36920988e-07,
    8.27408542e-08,
];

/// Upstream's `QWEN3_5_YARN_HF_ATTENTION_FACTOR`.
const QWEN3_5_YARN_HF_ATTENTION_FACTOR: f64 = 1.0693147180559945;

/// The Qwen3.5-27B text geometry with `rope_parameters` replaced.
pub(crate) fn yarn_config(rope_parameters: serde_json::Value) -> Qwen35Config {
    config_with(serde_json::json!({ "rope_parameters": rope_parameters }))
}

/// [`sensenova_yarn_parameters`] with keys overridden, or removed by `null`.
pub(crate) fn yarn_parameters_with(overrides: serde_json::Value) -> serde_json::Value {
    let mut parameters = sensenova_yarn_parameters();
    let object = parameters.as_object_mut().expect("object");
    for (key, value) in overrides.as_object().expect("overrides object") {
        if value.is_null() {
            object.remove(key);
        } else {
            object.insert(key.clone(), value.clone());
        }
    }
    parameters
}

pub(crate) fn assert_matches_hf_inv_freq(inv_freq: &[f32]) {
    assert_eq!(inv_freq.len(), QWEN3_5_YARN_HF_INV_FREQ.len());
    for (pair, (actual, expected)) in inv_freq.iter().zip(QWEN3_5_YARN_HF_INV_FREQ).enumerate() {
        assert!(
            (f64::from(*actual) - expected).abs() <= 1e-5 * expected.abs(),
            "inv_freq[{pair}] = {actual}, transformers has {expected}"
        );
    }
}

#[test]
fn yarn_matches_transformers_inv_freq() {
    let yarn = yarn_config(sensenova_yarn_parameters())
        .yarn()
        .expect("the block is valid")
        .expect("the block names yarn");
    assert_matches_hf_inv_freq(&yarn_inv_freq(&yarn.freqs));
    assert!(
        (f64::from(yarn.attention_factor) - QWEN3_5_YARN_HF_ATTENTION_FACTOR).abs() < 1e-6,
        "attention factor {}",
        yarn.attention_factor
    );

    // `rope_type` is read as well as `type`.
    let rope_type = yarn_parameters_with(serde_json::json!({"type": null, "rope_type": "yarn"}));
    let yarn = yarn_config(rope_type).yarn().expect("valid").expect("yarn");
    assert_matches_hf_inv_freq(&yarn_inv_freq(&yarn.freqs));
}

#[test]
fn yarn_original_context_defaults_to_max_position_embeddings() {
    // The fixture's `max_position_embeddings` is 262144, the value the block
    // would have named.
    let omitted =
        yarn_parameters_with(serde_json::json!({"original_max_position_embeddings": null}));
    let config = yarn_config(omitted.clone());
    assert_eq!(config.max_position_embeddings, Some(262144));
    let yarn = config.yarn().expect("valid").expect("yarn");
    assert_matches_hf_inv_freq(&yarn_inv_freq(&yarn.freqs));

    // A different training context moves the correction band, so the default
    // is read from that field and not from a constant.
    let shorter = config_with(serde_json::json!({
        "rope_parameters": omitted,
        "max_position_embeddings": 4096
    }));
    let shorter = yarn_inv_freq(&shorter.yarn().expect("valid").expect("yarn").freqs);
    let longest_wavelength_moved = shorter
        .iter()
        .zip(QWEN3_5_YARN_HF_INV_FREQ)
        .any(|(short, long)| (f64::from(*short) - long).abs() > 1e-3 * long.abs());
    assert!(longest_wavelength_moved);
}

#[test]
fn yarn_attention_factor_rules() {
    let factor_of = |overrides: serde_json::Value| {
        f64::from(
            yarn_config(yarn_parameters_with(overrides))
                .yarn()
                .expect("valid")
                .expect("yarn")
                .attention_factor,
        )
    };
    let default = QWEN3_5_YARN_HF_ATTENTION_FACTOR;

    // A declared `attention_factor` wins, over the derivation and over the
    // mscale keys.
    assert!((factor_of(serde_json::json!({"attention_factor": 1.25})) - 1.25).abs() < 1e-6);
    assert!(
        (factor_of(serde_json::json!({
            "attention_factor": 1.25, "mscale": 0.707, "mscale_all_dim": 0.707
        })) - 1.25)
            .abs()
            < 1e-6
    );
    // A lone `mscale` is ignored (mlx-lm's `YarnRoPE` would apply it).
    assert!((factor_of(serde_json::json!({"mscale": 0.707})) - default).abs() < 1e-6);
    assert!((factor_of(serde_json::json!({"mscale_all_dim": 0.707})) - default).abs() < 1e-6);
    assert!(
        (factor_of(serde_json::json!({"mscale": 0.707, "mscale_all_dim": 0.0})) - default).abs()
            < 1e-6
    );
    // Both: the ratio of the two `get_mscale` values.
    let ln2 = 2.0f64.ln();
    let ratio = (0.1 * 1.0 * ln2 + 1.0) / (0.1 * 0.5 * ln2 + 1.0);
    assert!(
        (factor_of(serde_json::json!({"mscale": 1.0, "mscale_all_dim": 0.5})) - ratio).abs() < 1e-6
    );
    // At or below unit factor there is no magnitude correction.
    assert!((factor_of(serde_json::json!({"factor": 1.0})) - 1.0).abs() < 1e-6);
}

#[test]
fn yarn_block_that_cannot_build_a_table_is_a_named_load_error() {
    let error_of =
        |overrides: serde_json::Value| match yarn_config(yarn_parameters_with(overrides)).yarn() {
            Ok(_) => panic!("an invalid YaRN block must not resolve"),
            Err(error) => error,
        };
    for (overrides, field) in [
        (serde_json::json!({"factor": "2.0"}), "`factor`"),
        (serde_json::json!({"factor": null}), "`factor`"),
        (serde_json::json!({"factor": 0.0}), "factor"),
        (serde_json::json!({"beta_fast": "32"}), "`beta_fast`"),
        (serde_json::json!({"beta_slow": -1.0}), "beta_slow"),
        (
            serde_json::json!({"original_max_position_embeddings": [262144]}),
            "`original_max_position_embeddings`",
        ),
        (
            serde_json::json!({"attention_factor": "1.0"}),
            "`attention_factor`",
        ),
        (
            serde_json::json!({"attention_factor": 0.0}),
            "`attention_factor`",
        ),
        (serde_json::json!({"truncate": "false"}), "`truncate`"),
    ] {
        let error = error_of(overrides);
        assert!(
            error.starts_with("Qwen3.5 rope_parameters declares YaRN, but ")
                && error.contains(field),
            "{error}"
        );
    }

    // The error reaches the loader instead of a silent unscaled rotation.
    let (weights, mut config) = two_layer_weights_and_config(8);
    config.rope_parameters = Some(serde_json::json!({
        "type": "yarn", "partial_rotary_factor": 0.5
    }));
    let error = match Qwen35Model::from_weights(&weights, &config) {
        Ok(_) => panic!("a YaRN block with no factor must not load"),
        Err(error) => error,
    };
    assert!(error.contains("`factor` is missing"), "{error}");
}

/// A gated-delta layer and a full-attention layer with the Qwen3.5-27B
/// rotary geometry: `head_dim` 256 and a partial rotary factor of 0.25, so
/// 64 rotary lanes and 192 pass-through lanes.
fn rotary_geometry_model(rope_parameters: serde_json::Value) -> Qwen35Model {
    let (mut weights, mut config) = two_layer_weights_and_config(8);
    config.head_dim = Some(256);
    config.rope_parameters = Some(rope_parameters);
    config.max_position_embeddings = Some(262144);
    let mut put = |name: &str, shape: &[i32]| {
        let len: i32 = shape.iter().product();
        let values: Vec<f32> = (0..len).map(|i| 0.01 + (i % 17) as f32 * 0.003).collect();
        weights.insert(
            format!("model.layers.1.self_attn.{name}"),
            mlxcel_core::from_slice_f32(&values, shape),
        );
    };
    // Two heads of 256 dims; q_proj also carries the output gate.
    put("q_proj.weight", &[2 * 2 * 256, 8]);
    put("k_proj.weight", &[2 * 256, 8]);
    put("v_proj.weight", &[2 * 256, 8]);
    put("o_proj.weight", &[8, 2 * 256]);
    put("q_norm.weight", &[256]);
    put("k_norm.weight", &[256]);
    Qwen35Model::from_weights(&weights, &config).expect("rotary-geometry model must build")
}

fn full_attention(model: &Qwen35Model) -> &Qwen3NextAttention {
    match &model.layers[1].attention {
        Qwen35AttentionVariant::FullAttention(attention) => attention,
        Qwen35AttentionVariant::Linear(_) => panic!("layer 1 is the full-attention layer"),
    }
}

/// A `[batch, 2, len, 256]` block with no zero and no repeated lane value.
fn rotary_block(batch: i32, len: i32, seed: f32) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let count = batch * 2 * len * 256;
    let values: Vec<f32> = (0..count)
        .map(|i| seed + 0.25 + (i % 251) as f32 * 0.0078125)
        .collect();
    mlxcel_core::from_slice_f32(&values, &[batch, 2, len, 256])
}

fn flat(array: &mlxcel_core::MlxArray) -> Vec<f32> {
    mlxcel_core::eval(array);
    mlxcel_core::utils::array_to_vec_f32(array)
}

/// Lanes `0..64` of every row are `input * factor`; lanes `64..256` are the
/// input, bit for bit.
fn assert_only_rotary_lanes_scaled(
    path: &str,
    input: &mlxcel_core::MlxArray,
    output: &mlxcel_core::MlxArray,
    factor: f32,
) {
    assert_eq!(
        mlxcel_core::array_shape(output),
        mlxcel_core::array_shape(input),
        "{path}"
    );
    let (input, output) = (flat(input), flat(output));
    for (index, (before, after)) in input.iter().zip(&output).enumerate() {
        let lane = index % 256;
        if lane < 64 {
            let expected = before * factor;
            assert!(
                (after - expected).abs() <= 1e-6 * expected.abs(),
                "{path}: rotary lane {lane} is {after}, expected {expected}"
            );
        } else {
            assert_eq!(
                after.to_bits(),
                before.to_bits(),
                "{path}: pass-through lane {lane} changed"
            );
        }
    }
}

#[test]
fn yarn_scales_only_rotary_lanes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::batched_decode::SplitAttention;

    let mut model = rotary_geometry_model(sensenova_yarn_parameters());
    let factor = QWEN3_5_YARN_HF_ATTENTION_FACTOR as f32;
    {
        let attention = full_attention(&model);
        let (freqs, attention_factor) = attention.yarn_rope().expect("YaRN reached the layer");
        assert_matches_hf_inv_freq(&yarn_inv_freq(freqs));
        assert!((attention_factor - factor).abs() < 1e-6);

        // Position 0 is a zero rotation, so what is left is the factor.
        let q = rotary_block(1, 1, 0.0);
        assert_only_rotary_lanes_scaled("standard", &q, &attention.rope(&q, 0), factor);
        assert_only_rotary_lanes_scaled(
            "verify rows",
            &q,
            &attention.rope_rows_like_decode(&q, 0),
            factor,
        );

        let (q, k) = (rotary_block(2, 1, 0.0), rotary_block(2, 1, 1.0));
        let (q_rotated, k_rotated) = attention.rope_batched(&q, &k, &[0, 0]);
        assert_only_rotary_lanes_scaled("batched q", &q, &q_rotated, factor);
        assert_only_rotary_lanes_scaled("batched k", &k, &k_rotated, factor);
    }

    model.set_mrope(vec![11, 11, 10], 10_000_000.0, 64);
    let attention = full_attention(&model);
    let mrope = attention.mrope.as_ref().expect("MRoPE attached");
    let positions = mlxcel_core::from_slice_i32(&[0, 0, 0], &[3, 1, 1]);
    let (q, k) = (rotary_block(1, 1, 0.0), rotary_block(1, 1, 1.0));
    let (q_rotated, k_rotated) = attention.apply_mrope(mrope, &positions, &q, &k);
    assert_only_rotary_lanes_scaled("mrope q", &q, &q_rotated, factor);
    assert_only_rotary_lanes_scaled("mrope k", &k, &k_rotated, factor);
}

fn assert_bit_identical(
    path: &str,
    actual: &mlxcel_core::MlxArray,
    expected: &mlxcel_core::MlxArray,
) {
    let (actual, expected) = (flat(actual), flat(expected));
    assert_eq!(actual.len(), expected.len(), "{path}");
    for (index, (a, e)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{path}: element {index}");
    }
}

#[test]
fn default_rope_unchanged() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::batched_decode::SplitAttention;

    // A block that is not YaRN resolves to nothing, whatever else it carries.
    let default_parameters = yarn_parameters_with(serde_json::json!({"type": "default"}));
    assert!(
        yarn_config(default_parameters.clone())
            .yarn()
            .expect("valid")
            .is_none()
    );
    assert!(
        config_with(serde_json::json!({"rope_parameters": null}))
            .yarn()
            .expect("valid")
            .is_none()
    );

    // The rotation is the plain `rope_theta` one, call for call what this
    // attention ran before YaRN was read.
    let mut model = rotary_geometry_model(default_parameters);
    let (dims, base) = (64, 10_000_000.0);
    {
        let attention = full_attention(&model);
        assert!(attention.yarn_rope().is_none());

        for offset in [0, 1, 4097] {
            let q = rotary_block(1, 3, 0.5);
            assert_bit_identical(
                "standard",
                &attention.rope(&q, offset),
                &mlxcel_core::fast_rope(&q, dims, false, base, 1.0, offset),
            );
            assert_bit_identical(
                "verify rows",
                &attention.rope_rows_like_decode(&q, offset),
                &super::qwen3_next::verify_rope::fast_rope_rows_like_decode(&q, dims, base, offset),
            );
        }

        let (q, k) = (rotary_block(2, 1, 0.5), rotary_block(2, 1, 1.5));
        let offsets = [7, 4099];
        let (q_rotated, k_rotated) = attention.rope_batched(&q, &k, &offsets);
        assert_bit_identical(
            "batched q",
            &q_rotated,
            &mlxcel_core::fast_rope_batched(&q, dims, false, base, 1.0, &offsets),
        );
        assert_bit_identical(
            "batched k",
            &k_rotated,
            &mlxcel_core::fast_rope_batched(&k, dims, false, base, 1.0, &offsets),
        );
    }

    // MRoPE: the same cos and sin as the plain constructor, applied to the
    // rotary slice only.
    model.set_mrope(vec![11, 11, 10], base, 64);
    let attention = full_attention(&model);
    let mrope = attention.mrope.as_ref().expect("MRoPE attached");
    let positions = mlxcel_core::from_slice_i32(&[5, 6, 2, 2, 3, 3], &[3, 1, 2]);
    let (q, k) = (rotary_block(1, 2, 0.5), rotary_block(1, 2, 1.5));
    let (q_rotated, k_rotated) = attention.apply_mrope(mrope, &positions, &q, &k);

    let plain = super::qwen3_vl::InterleavedMRoPE::new(64, base, vec![11, 11, 10]);
    let (cos, sin) = plain.forward(&positions);
    let rotary = |x: &mlxcel_core::MlxArray| mlxcel_core::slice(x, &[0, 0, 0, 0], &[1, 2, 2, 64]);
    let pass = |x: &mlxcel_core::MlxArray| mlxcel_core::slice(x, &[0, 0, 0, 64], &[1, 2, 2, 256]);
    let (q_embed, k_embed) =
        super::qwen3_vl::apply_multimodal_rotary_pos_emb(&rotary(&q), &rotary(&k), &cos, &sin);
    assert_bit_identical(
        "mrope q",
        &q_rotated,
        &mlxcel_core::concatenate(&q_embed, &pass(&q), -1),
    );
    assert_bit_identical(
        "mrope k",
        &k_rotated,
        &mlxcel_core::concatenate(&k_embed, &pass(&k), -1),
    );
}

/// [`two_layer_model`] with matrices of mixed sign: the ramps of the plain
/// fixture give every prompt nearly the same logits, which would hide a
/// selection of the wrong row.
fn varied_two_layer_model() -> Qwen35Model {
    let (mut weights, config) = two_layer_weights_and_config(8);
    for (name, weight) in weights.iter_mut() {
        let shape = mlxcel_core::array_shape(weight);
        if shape.len() >= 2 {
            let phase: u32 = name.bytes().map(u32::from).sum();
            let len: i32 = shape.iter().product();
            let values: Vec<f32> = (0..len)
                .map(|i| ((i as f32 + phase as f32) * 1.7).sin() * 0.5)
                .collect();
            *weight = mlxcel_core::from_slice_f32(&values, &shape);
        }
    }
    Qwen35Model::from_weights(&weights, &config).expect("varied synthetic Qwen 3.5 must build")
}

/// Qwen 3.5 batches rows of one length only, so its cohort has no pads. The
/// masked cohort and the quantized KV mode run row by row, where each row must
/// still take its own position.
#[test]
fn qwen35_cohort_last_row() {
    use crate::models::cohort_last_row_harness as harness;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let one_forward = harness::Cohort::UNPADDED;
    harness::assert_cohort_matches_single_rows(varied_two_layer_model, &one_forward);
    harness::assert_cohort_samples_each_position(varied_two_layer_model, &one_forward);

    let masked = harness::Cohort {
        masked: true,
        projections: &[1, 1, 1],
        ..harness::Cohort::UNPADDED
    };
    harness::assert_cohort_matches_single_rows(varied_two_layer_model, &masked);
    harness::assert_cohort_samples_each_position(varied_two_layer_model, &masked);

    let quantized = || {
        let model = varied_two_layer_model();
        model.set_kv_cache_layer_modes(vec![mlxcel_core::cache::KVCacheMode::Int8; 2]);
        model
    };
    let row_by_row = harness::Cohort {
        projections: &[1, 1, 1],
        ..harness::Cohort::UNPADDED
    };
    harness::assert_cohort_matches_single_rows(quantized, &row_by_row);
    harness::assert_cohort_samples_each_position(quantized, &row_by_row);
}
