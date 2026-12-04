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

//! Unit tests for the DeepSeek Sparse Attention (DSA) lightning indexer and for
//! the bound on declared quantization params that `load_switch_linear` applies
//! before it stacks a quantized expert plane (issue #958).

use super::indexer::{Indexer, indexer_top_indices};
use super::{ModelArgs, load_switch_linear};
use crate::models::switch_layers::HOSTILE_QUANT_PARAMS;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

/// Minimal deepseek_v32 config that exercises the indexer with tiny dims.
/// Everything not listed falls back to the serde default, so
/// `indexer_rope_interleave` is `false` here (the deepseek_v32 default).
fn tiny_deepseek_config() -> ModelArgs {
    let json = r#"{
        "model_type": "deepseek_v32",
        "vocab_size": 16,
        "hidden_size": 6,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "q_lora_rank": 8,
        "qk_rope_head_dim": 2,
        "index_topk": 2,
        "index_n_heads": 2,
        "index_head_dim": 4
    }"#;
    serde_json::from_str(json).expect("parse tiny deepseek config")
}

pub(super) fn f32_weight(shape: &[i32]) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|i| 0.01 * (i as f32 + 1.0)).collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

/// Build synthetic (non-quantized) indexer weights for `{attn_prefix}.indexer.*`.
fn synthetic_indexer_weights(args: &ModelArgs, attn_prefix: &str) -> WeightMap {
    let hidden = args.hidden_size as i32;
    let q_lora = args.q_lora_rank as i32;
    let n_heads = args.index_n_heads as i32;
    let head_dim = args.index_head_dim as i32;

    let mut weights: WeightMap = WeightMap::new();
    let prefix = format!("{}.indexer", attn_prefix);
    // Linear weights are stored [out, in].
    weights.insert(
        format!("{}.wk.weight", prefix),
        f32_weight(&[head_dim, hidden]),
    );
    weights.insert(
        format!("{}.wq_b.weight", prefix),
        f32_weight(&[n_heads * head_dim, q_lora]),
    );
    weights.insert(
        format!("{}.weights_proj.weight", prefix),
        f32_weight(&[n_heads, hidden]),
    );
    weights.insert(format!("{}.k_norm.weight", prefix), f32_weight(&[head_dim]));
    weights.insert(format!("{}.k_norm.bias", prefix), f32_weight(&[head_dim]));
    weights
}

fn index_values(indices: &MlxArray, count: i32) -> Vec<i32> {
    let f = mlxcel_core::astype(indices, mlxcel_core::dtype::FLOAT32);
    (0..count)
        .map(|i| {
            let elem = mlxcel_core::slice(&f, &[0, 0, 0, i], &[1, 1, 1, i + 1]);
            mlxcel_core::item_f32(&elem).round() as i32
        })
        .collect()
}

#[test]
fn deepseek_v32_indexer_rope_defaults_to_non_interleaved() {
    // deepseek_v32: indexer RoPE is non-interleaved (traditional = false).
    let args = tiny_deepseek_config();
    assert!(
        !args.indexer_rope_interleave,
        "deepseek_v32 default indexer_rope_interleave must be false"
    );
}

#[test]
fn deepseek_v32_indexer_config_defaults() {
    // Absent explicit index_* fields, the indexer defaults match upstream.
    let json = r#"{
        "model_type": "deepseek_v32",
        "vocab_size": 16,
        "hidden_size": 6,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2
    }"#;
    let args: ModelArgs = serde_json::from_str(json).expect("parse defaults config");
    assert_eq!(args.index_topk, 2048);
    assert_eq!(args.index_n_heads, 64);
    assert_eq!(args.index_head_dim, 128);
    assert!(!args.indexer_rope_interleave);
}

#[test]
fn indexer_load_threads_rope_flag_per_model() {
    // The RoPE `traditional` flag must be threaded from config into the loaded
    // Indexer: false for deepseek_v32, true for the glm_moe_dsa mapping. Wrong
    // value silently corrupts key selection, so pin it directly on the module.
    let _runtime = crate::initialize_runtime();

    let mut args = tiny_deepseek_config();
    let weights = synthetic_indexer_weights(&args, "block.self_attn");

    let ds = Indexer::load(&weights, &args, "block.self_attn")
        .expect("load ok")
        .expect("indexer present");
    assert!(
        !ds.rope_traditional,
        "deepseek_v32 indexer must be non-interleaved"
    );

    // Same weights, glm-style interleave flag.
    args.indexer_rope_interleave = true;
    let glm = Indexer::load(&weights, &args, "block.self_attn")
        .expect("load ok")
        .expect("indexer present");
    assert!(
        glm.rope_traditional,
        "glm_moe_dsa indexer must be interleaved"
    );
}

#[test]
fn indexer_load_absent_weights_is_dense_fallback() {
    // No indexer weights in the checkpoint -> dense fallback (Ok(None)), which
    // keeps the pre-#509 full-attention behavior for such models.
    let _runtime = crate::initialize_runtime();
    let args = tiny_deepseek_config();
    let empty: WeightMap = WeightMap::new();
    let loaded = Indexer::load(&empty, &args, "block.self_attn").expect("load ok");
    assert!(loaded.is_none(), "absent indexer weights must yield None");
}

#[test]
fn indexer_top_indices_none_at_short_context() {
    // Short-context parity: when kv_len <= index_topk the indexer selects
    // nothing and the caller reduces to dense attention (bit-for-bit with the
    // pre-#509 full-attention path).
    let _runtime = crate::initialize_runtime();

    // b=1, n_heads=1, s=1, head_dim=2, kv_len=3, index_topk=8.
    let q = mlxcel_core::from_slice_f32(&[1.0, 0.0], &[1, 1, 1, 2]);
    let k = mlxcel_core::from_slice_f32(&[1.0, 0.0, 5.0, 0.0, 2.0, 0.0], &[1, 1, 3, 2]);
    let w = mlxcel_core::from_slice_f32(&[1.0], &[1, 1, 1]);

    let out = indexer_top_indices(&q, &k, &w, None, 1, 2.0_f32.powf(-0.5), 8);
    assert!(out.is_none(), "kv_len <= index_topk must return None");
}

#[test]
fn indexer_top_indices_selects_highest_scoring_keys() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Constructed long-context case: with q=[1,0] the score of key j reduces to
    // relu(k_j[0]); n_heads=1 and a positive weight preserve that ordering.
    // Keys' first component: [1, 5, 2, 4, 3] -> the two largest are at
    // positions 1 (=5) and 3 (=4). Pin that the top-2 index set is {1, 3}.
    let _runtime = crate::initialize_runtime();

    let q = mlxcel_core::from_slice_f32(&[1.0, 0.0], &[1, 1, 1, 2]);
    let k = mlxcel_core::from_slice_f32(
        &[1.0, 0.0, 5.0, 0.0, 2.0, 0.0, 4.0, 0.0, 3.0, 0.0],
        &[1, 1, 5, 2],
    );
    let w = mlxcel_core::from_slice_f32(&[1.0], &[1, 1, 1]);

    let indices = indexer_top_indices(&q, &k, &w, None, 1, 2.0_f32.powf(-0.5), 2)
        .expect("kv_len > index_topk selects top-k");
    let shape = mlxcel_core::array_shape(&indices);
    assert_eq!(shape, vec![1, 1, 1, 2], "top-k indices shape [b,1,s,topk]");

    let mut got = index_values(&indices, 2);
    got.sort_unstable();
    assert_eq!(got, vec![1, 3], "top-2 keys must be positions 1 and 3");
}

#[test]
fn indexer_top_indices_respects_causal_mask() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // The additive causal mask must push masked positions out of the top-k.
    // Same key ordering as above, but mask out position 1 (the top score) with
    // -inf; the top-2 set then becomes {3, 4} (values 4 and 3).
    let _runtime = crate::initialize_runtime();

    let q = mlxcel_core::from_slice_f32(&[1.0, 0.0], &[1, 1, 1, 2]);
    let k = mlxcel_core::from_slice_f32(
        &[1.0, 0.0, 5.0, 0.0, 2.0, 0.0, 4.0, 0.0, 3.0, 0.0],
        &[1, 1, 5, 2],
    );
    let w = mlxcel_core::from_slice_f32(&[1.0], &[1, 1, 1]);
    let neg_inf = f32::NEG_INFINITY;
    let mask = mlxcel_core::from_slice_f32(&[0.0, neg_inf, 0.0, 0.0, 0.0], &[1, 1, 1, 5]);

    let indices = indexer_top_indices(&q, &k, &w, Some(&mask), 1, 2.0_f32.powf(-0.5), 2)
        .expect("kv_len > index_topk selects top-k");
    let mut got = index_values(&indices, 2);
    got.sort_unstable();
    assert_eq!(
        got,
        vec![3, 4],
        "masking position 1 shifts top-2 to {{3,4}}"
    );
}

/// Tiny config with every MLA dimension shrunk so a synthetic attention block
/// is buildable in-test (hidden 6, 2 heads, q_head_dim 4 = nope 2 + rope 2,
/// kv_lora_rank 4, v_head_dim 2).
fn tiny_mla_config(index_topk: i32) -> ModelArgs {
    let json = format!(
        r#"{{
        "model_type": "deepseek_v32",
        "vocab_size": 16,
        "hidden_size": 6,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "q_lora_rank": 8,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 2,
        "qk_rope_head_dim": 2,
        "v_head_dim": 2,
        "index_topk": {index_topk},
        "index_n_heads": 2,
        "index_head_dim": 4
    }}"#
    );
    serde_json::from_str(&json).expect("parse tiny MLA config")
}

/// Synthetic (non-quantized) MLA attention weights for `{prefix}.*`, with
/// `kv_b_proj` in checkpoint form (sanitize decomposes it into
/// `embed_q` / `unembed_out`).
pub(super) fn synthetic_mla_weights(
    args: &ModelArgs,
    prefix: &str,
    with_indexer: bool,
) -> WeightMap {
    let hidden = args.hidden_size as i32;
    let q_lora = args.q_lora_rank as i32;
    let kv_lora = args.kv_lora_rank as i32;
    let heads = args.num_attention_heads as i32;
    let q_head_dim = args.q_head_dim() as i32;
    let rope = args.qk_rope_head_dim as i32;
    let nope = args.qk_nope_head_dim as i32;
    let v = args.v_head_dim as i32;

    let mut weights = WeightMap::new();
    let w = |shape: &[i32]| f32_weight(shape);
    weights.insert(format!("{prefix}.q_a_proj.weight"), w(&[q_lora, hidden]));
    weights.insert(format!("{prefix}.q_a_layernorm.weight"), w(&[q_lora]));
    weights.insert(
        format!("{prefix}.q_b_proj.weight"),
        w(&[heads * q_head_dim, q_lora]),
    );
    weights.insert(
        format!("{prefix}.kv_a_proj_with_mqa.weight"),
        w(&[kv_lora + rope, hidden]),
    );
    weights.insert(format!("{prefix}.kv_a_layernorm.weight"), w(&[kv_lora]));
    weights.insert(
        format!("{prefix}.kv_b_proj.weight"),
        w(&[heads * (nope + v), kv_lora]),
    );
    weights.insert(format!("{prefix}.o_proj.weight"), w(&[hidden, heads * v]));
    if with_indexer {
        for (k, v) in synthetic_indexer_weights(args, prefix) {
            weights.insert(k, v);
        }
    }
    weights
}

fn tiny_mla_attention(args: &ModelArgs, with_indexer: bool) -> super::MLAAttention {
    let prefix = "model.layers.0.self_attn";
    let weights = synthetic_mla_weights(args, prefix, with_indexer);
    let weights =
        super::DeepSeekV32Model::sanitize_weights(weights, args).expect("sanitize must succeed");
    super::load_mla_attention(&weights, args, prefix).expect("tiny MLA attention must load")
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    let diff = mlxcel_core::max_all(&mlxcel_core::abs(&mlxcel_core::subtract(a, b)));
    mlxcel_core::eval(&diff);
    mlxcel_core::item_f32(&diff)
}

fn mla_hidden(len: usize, hidden: usize, seed: f32) -> UniquePtr<MlxArray> {
    let values: Vec<f32> = (0..len * hidden)
        .map(|i| seed + (i as f32 + 1.0) * 0.013)
        .collect();
    mlxcel_core::from_slice_f32(&values, &[1, len as i32, hidden as i32])
}

/// One serving batch may straddle the DSA threshold. The short row must keep
/// dense attention while the longer row independently selects top-k entries.
/// The longer row is front-trimmed first, pinning that selection uses the
/// physical live cache length while RoPE keeps the monotonic absolute offset.
#[test]
fn batched_dsa_mixes_dense_and_sparse_rows_after_live_cache_trim() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let args = tiny_mla_config(2);
    let attn = tiny_mla_attention(&args, true);
    let hidden = args.hidden_size;

    let mut expected_short = mlxcel_core::layers::KVCache::new();
    let mut expected_long = mlxcel_core::layers::KVCache::new();
    let mut actual_short = mlxcel_core::layers::KVCache::new();
    let mut actual_long = mlxcel_core::layers::KVCache::new();
    let short_history = mla_hidden(1, hidden, -0.2);
    let long_history = mla_hidden(4, hidden, 0.1);
    for cache in [&mut expected_short, &mut actual_short] {
        let out = attn.forward(&short_history, None, cache);
        mlxcel_core::eval(&out);
    }
    for cache in [&mut expected_long, &mut actual_long] {
        let out = attn.forward(&long_history, None, cache);
        mlxcel_core::eval(&out);
        assert_eq!(cache.trim_front(1), 1);
        assert_eq!(cache.offset, 4, "front trim must preserve absolute offset");
        assert_eq!(
            cache.live_len(),
            3,
            "front trim must shorten the live DSA row"
        );
    }

    let next_short = mla_hidden(1, hidden, 0.7);
    let next_long = mla_hidden(1, hidden, -0.8);
    let want_short = attn.forward(&next_short, None, &mut expected_short);
    let want_long = attn.forward(&next_long, None, &mut expected_long);
    let want = mlxcel_core::concatenate(&want_short, &want_long, 0);

    let next = mlxcel_core::concatenate(&next_short, &next_long, 0);
    let got = {
        let mut caches = [&mut actual_short, &mut actual_long];
        attn.forward_batched_decode(&next, &mut caches)
    };
    mlxcel_core::eval(&got);
    assert!(
        mlxcel_core::item_bool(&mlxcel_core::allclose(&got, &want, 1e-5, 1e-5)),
        "mixed dense/sparse DSA rows must match independent decode"
    );
    assert_eq!(
        actual_short.live_len(),
        2,
        "short row remains dense at top-k"
    );
    assert_eq!(actual_long.live_len(), 4, "trimmed long row remains sparse");
}

/// Sanitized weights and config of a one-layer DSA model, shared by the
/// whole-model harness test below and the pipeline stage-executor tests.
pub(crate) fn tiny_dsa_weights_and_args() -> (WeightMap, ModelArgs) {
    let args = tiny_mla_config(2);
    let mut weights = synthetic_mla_weights(&args, "model.layers.0.self_attn", true);
    let mut put = |key: &str, shape: &[i32]| {
        weights.insert(key.to_string(), f32_weight(shape));
    };
    put("model.embed_tokens.weight", &[16, 6]);
    put("model.norm.weight", &[6]);
    put("lm_head.weight", &[16, 6]);
    put("model.layers.0.input_layernorm.weight", &[6]);
    put("model.layers.0.post_attention_layernorm.weight", &[6]);
    put("model.layers.0.mlp.gate_proj.weight", &[16, 6]);
    put("model.layers.0.mlp.up_proj.weight", &[16, 6]);
    put("model.layers.0.mlp.down_proj.weight", &[6, 16]);
    let weights =
        super::DeepSeekV32Model::sanitize_weights(weights, &args).expect("sanitize tiny DSA model");
    (weights, args)
}

/// One DSA layer (top-k 2) over a 16-token vocabulary.
fn tiny_dsa_model() -> super::DeepSeekV32Model {
    let (weights, args) = tiny_dsa_weights_and_args();
    super::DeepSeekV32Model::from_weights(&weights, &args).expect("tiny DSA model loads")
}

#[test]
fn deepseek_v32_batched_decode_harness_covers_mixed_threshold_single_and_empty() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let model = tiny_dsa_model();

    // Length 1 remains dense after the decode token (kv_len == top-k), while
    // lengths 3 and 5 select sparse top-k entries in the same server batch.
    crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
        &model,
        &[&[1], &[2, 3, 4], &[5, 6, 7, 8, 9]],
        &[10, 11, 12],
        1e-5,
    );
    crate::models::batched_decode_harness::assert_single_row_batch_is_single_sequence_forward(
        &model,
        &[1, 2, 3],
        4,
    );
    crate::models::batched_decode_harness::assert_empty_batch_returns_empty_logits(&model);
}

/// Regression for issue #619 (dense path): a maskless multi-token prefill must
/// be causal. Position 0 of an N-token prefill must equal a single-token
/// forward of that token (the deepseek_v3 `prefill_is_causal_without_caller_mask`
/// assertion, post-#618).
#[test]
fn prefill_is_causal_without_caller_mask_dense() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    // index_topk large -> indexer returns None -> dense path.
    let args = tiny_mla_config(2048);
    let attn = tiny_mla_attention(&args, false);

    let hidden = args.hidden_size as i32;
    // Strongly position-asymmetric inputs (sign flip + growth) so a
    // bidirectional prefill visibly contaminates position 0.
    let x_data: Vec<f32> = (0..2 * args.hidden_size)
        .map(|i| if i < args.hidden_size { 1.0 } else { -3.0 } * (0.4 * (i as f32 % 6.0 + 1.0)))
        .collect();
    let x_two = mlxcel_core::from_slice_f32(&x_data, &[1, 2, hidden]);
    let x_first = mlxcel_core::from_slice_f32(&x_data[..args.hidden_size], &[1, 1, hidden]);

    let mut cache_prefill = mlxcel_core::layers::KVCache::new();
    let out_two = attn.forward(&x_two, None, &mut cache_prefill);
    let pos0_of_two = mlxcel_core::slice(&out_two, &[0, 0, 0], &[1, 1, hidden]);

    let mut cache_single = mlxcel_core::layers::KVCache::new();
    let out_one = attn.forward(&x_first, None, &mut cache_single);

    let diff = max_abs_diff(&pos0_of_two, &out_one);
    assert!(
        diff < 1e-4,
        "dense prefill: position 0 must not attend to position 1 (max diff {diff})"
    );
}

/// Regression for issue #619 (sparse-indexer path): with `kv_len > index_topk`
/// the lightning indexer's top-k selection and the sparse prefill mask must
/// both be causal when the caller passes no mask.
#[test]
fn prefill_is_causal_without_caller_mask_sparse() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    // index_topk 2 with a 4-token prefill -> kv_len 4 > 2 -> sparse path.
    let args = tiny_mla_config(2);
    let attn = tiny_mla_attention(&args, true);

    let hidden = args.hidden_size as i32;
    let x_data: Vec<f32> = (0..4 * args.hidden_size)
        .map(|i| {
            let sign = if (i / args.hidden_size).is_multiple_of(2) {
                1.0
            } else {
                -3.0
            };
            sign * (0.4 * (i as f32 % 6.0 + 1.0))
        })
        .collect();
    let x_four = mlxcel_core::from_slice_f32(&x_data, &[1, 4, hidden]);
    let x_first = mlxcel_core::from_slice_f32(&x_data[..args.hidden_size], &[1, 1, hidden]);

    let mut cache_prefill = mlxcel_core::layers::KVCache::new();
    let out_four = attn.forward(&x_four, None, &mut cache_prefill);
    let pos0_of_four = mlxcel_core::slice(&out_four, &[0, 0, 0], &[1, 1, hidden]);

    let mut cache_single = mlxcel_core::layers::KVCache::new();
    let out_one = attn.forward(&x_first, None, &mut cache_single);

    let diff = max_abs_diff(&pos0_of_four, &out_one);
    assert!(
        diff < 1e-4,
        "sparse prefill: position 0 must not attend to future keys (max diff {diff})"
    );
}

/// Decode (`l == 1`) must NOT get the causal fallback: with cached history,
/// every position is causally valid and a fallback mask of the wrong shape
/// would corrupt (or crash) the step. Pin that a prefill-then-decode run
/// produces finite output.
#[test]
fn decode_step_stays_maskless_after_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let args = tiny_mla_config(2048);
    let attn = tiny_mla_attention(&args, false);

    let hidden = args.hidden_size as i32;
    let x_data: Vec<f32> = (0..3 * args.hidden_size)
        .map(|i| 0.05 * (i as f32 + 1.0))
        .collect();
    let x_two = mlxcel_core::from_slice_f32(&x_data[..2 * args.hidden_size], &[1, 2, hidden]);
    let x_next = mlxcel_core::from_slice_f32(&x_data[2 * args.hidden_size..], &[1, 1, hidden]);

    let mut cache = mlxcel_core::layers::KVCache::new();
    let _ = attn.forward(&x_two, None, &mut cache);
    let out = attn.forward(&x_next, None, &mut cache);
    let m = mlxcel_core::max_all(&mlxcel_core::abs(&out));
    mlxcel_core::eval(&m);
    assert!(
        mlxcel_core::item_f32(&m).is_finite(),
        "decode step after prefill must stay finite"
    );
}

/// Regression for the #618-class off-by-one: `sanitize_weights` must strip
/// ONLY the MTP trailer at `layer_idx == num_hidden_layers` and keep every
/// real decoder layer below it (a stripped real layer would make
/// `from_weights` fail with a missing weight, dropping the last layer's
/// computation as in deepseek_v3 pre-#618).
#[test]
fn sanitize_strips_only_the_mtp_trailer_layer() {
    let args = tiny_mla_config(2048); // num_hidden_layers = 1
    let mut weights = WeightMap::new();
    weights.insert(
        "model.layers.0.input_layernorm.weight".to_string(),
        f32_weight(&[6]),
    );
    weights.insert(
        "model.layers.1.input_layernorm.weight".to_string(), // MTP trailer
        f32_weight(&[6]),
    );
    weights.insert("model.norm.weight".to_string(), f32_weight(&[6]));

    let sanitized =
        super::DeepSeekV32Model::sanitize_weights(weights, &args).expect("sanitize must succeed");
    assert!(
        sanitized.contains_key("model.layers.0.input_layernorm.weight"),
        "real decoder layer 0 must be kept"
    );
    assert!(
        !sanitized.contains_key("model.layers.1.input_layernorm.weight"),
        "MTP trailer at index num_hidden_layers must be stripped"
    );
    assert!(
        sanitized.contains_key("model.norm.weight"),
        "non-layer keys must pass through"
    );
}

/// Honest 4-bit expert geometry: `packed_in * 32 == bits * num_groups *
/// group_size` (8 * 32 == 4 * 1 * 64), so the positive control below is a plane
/// MLX can actually describe.
const QUANT_EXPERTS: usize = 3;
const QUANT_OUT: i32 = 4;
const QUANT_PACKED_IN: i32 = 8;
const QUANT_NUM_GROUPS: i32 = 1;
const QUANT_GROUP_SIZE: i32 = 64;
const QUANT_BITS: i32 = 4;

const QUANT_PREFIX: &str = "model.layers.0.mlp.experts";
const QUANT_WEIGHT_NAME: &str = "gate_proj";

/// The per-expert checkpoint layout (`{prefix}.{i}.{weight_name}.*`, stacked at
/// load), built expert by expert; the pre-stacked `switch_mlp` plane is covered
/// by its own test below. Pass
/// `quantized = false` to drop the `.scales` / `.biases` tensors and take the
/// dense `gather_mm` path.
fn deepseek_v32_expert_weights(quantized: bool) -> WeightMap {
    let mut weights = WeightMap::new();
    for expert_idx in 0..QUANT_EXPERTS {
        let base = format!("{QUANT_PREFIX}.{expert_idx}.{QUANT_WEIGHT_NAME}");
        weights.insert(
            format!("{base}.weight"),
            f32_weight(&[QUANT_OUT, QUANT_PACKED_IN]),
        );
        if quantized {
            weights.insert(
                format!("{base}.scales"),
                f32_weight(&[QUANT_OUT, QUANT_NUM_GROUPS]),
            );
            weights.insert(
                format!("{base}.biases"),
                f32_weight(&[QUANT_OUT, QUANT_NUM_GROUPS]),
            );
        }
    }
    weights
}

/// The pair this loader stores is handed straight to `gather_qmm`, which crosses
/// the cxx bridge as `UniquePtr<MlxArray>` rather than `Result`. A C++ throw
/// there is an uncatchable `std::terminate`,
/// so losing the bound turns a rejected load into an uncatchable abort at the
/// first routed forward pass in production. This test asserts on the load
/// result rather than running a forward pass, so a regression fails cleanly
/// here instead of aborting the test binary.
#[test]
fn deepseek_v32_switch_linear_rejects_quantization_params_that_would_abort_gather_qmm() {
    let weights = deepseek_v32_expert_weights(true);
    let plane_prefix = format!("{QUANT_PREFIX}.{QUANT_WEIGHT_NAME}");

    // Positive control first, so a guard that rejected every quantized plane
    // could not pass this test.
    let control = load_switch_linear(
        &weights,
        QUANT_EXPERTS,
        QUANT_PREFIX,
        QUANT_WEIGHT_NAME,
        QUANT_GROUP_SIZE,
        QUANT_BITS,
    );
    match control {
        Ok(_) => {}
        Err(e) => panic!("honest 4-bit expert plane must load: {e}"),
    }

    for (group_size, bits, field) in HOSTILE_QUANT_PARAMS {
        let result = load_switch_linear(
            &weights,
            QUANT_EXPERTS,
            QUANT_PREFIX,
            QUANT_WEIGHT_NAME,
            group_size,
            bits,
        );
        let err = match result {
            Ok(_) => panic!(
                "(group_size {group_size}, bits {bits}) must be refused at load, \
                 not stored for gather_qmm"
            ),
            Err(e) => e,
        };
        assert!(
            err.contains(field),
            "(group_size {group_size}, bits {bits}) must be blamed on {field}, got: {err}"
        );
        assert!(
            err.contains(&plane_prefix),
            "the load error must name the offending tensor {plane_prefix}, got: {err}"
        );
    }

    // A bf16 expert plane carries no packing and no `.scales`, so the declared
    // pair is inert on the `gather_mm` path and must not gate the load.
    let dense = deepseek_v32_expert_weights(false);
    match load_switch_linear(&dense, QUANT_EXPERTS, QUANT_PREFIX, QUANT_WEIGHT_NAME, 0, 0) {
        Ok(_) => {}
        Err(e) => panic!("a non-quantized expert plane must load with an unset pair: {e}"),
    }
}

/// The mlx-community conversions ship the expert plane already stacked, as
/// `{mlp}.switch_mlp.{proj}.*` with a leading expert axis (issue #3163:
/// DeepSeek-V3.2-4bit failed to load with `Weight not found:
/// ...mlp.experts.0.gate_proj.weight`). It must load to the same plane the
/// per-expert layout stacks to, and a plane with the wrong expert count is
/// refused by name.
#[test]
fn deepseek_v32_switch_linear_loads_the_pre_stacked_switch_mlp_plane() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let values = |a: &MlxArray| mlxcel_core::utils::array_to_vec_f32(a);
    for quantized in [true, false] {
        let per_expert = deepseek_v32_expert_weights(quantized);
        let mut stacked = WeightMap::new();
        for part in ["weight", "scales", "biases"] {
            let planes: Vec<UniquePtr<MlxArray>> = (0..QUANT_EXPERTS)
                .filter_map(|e| {
                    per_expert.get(&format!("{QUANT_PREFIX}.{e}.{QUANT_WEIGHT_NAME}.{part}"))
                })
                .map(|w| mlxcel_core::copy(w))
                .collect();
            if !planes.is_empty() {
                stacked.insert(
                    format!("model.layers.0.mlp.switch_mlp.{QUANT_WEIGHT_NAME}.{part}"),
                    mlxcel_core::utils::stack_arrays(&planes, 0),
                );
            }
        }
        let load = |weights: &WeightMap, experts: usize| {
            load_switch_linear(
                weights,
                experts,
                QUANT_PREFIX,
                QUANT_WEIGHT_NAME,
                QUANT_GROUP_SIZE,
                QUANT_BITS,
            )
        };
        let want = load(&per_expert, QUANT_EXPERTS).unwrap_or_else(|e| panic!("per-expert: {e}"));
        let got = load(&stacked, QUANT_EXPERTS).unwrap_or_else(|e| panic!("stacked: {e}"));
        match (got, want) {
            (
                super::SwitchLinear::Quantized {
                    weight,
                    scales,
                    biases,
                    ..
                },
                super::SwitchLinear::Quantized {
                    weight: w,
                    scales: s,
                    biases: b,
                    ..
                },
            ) => {
                assert!(quantized);
                assert_eq!(
                    mlxcel_core::array_shape(&weight),
                    mlxcel_core::array_shape(&w)
                );
                assert_eq!(values(&weight), values(&w));
                assert_eq!(values(&scales), values(&s));
                assert_eq!(values(&biases), values(&b));
            }
            (
                super::SwitchLinear::Regular { weight },
                super::SwitchLinear::Regular { weight: w },
            ) => {
                assert!(!quantized);
                assert_eq!(values(&weight), values(&w));
            }
            _ => panic!("the stacked plane loaded as a different kind"),
        }
        let err = match load(&stacked, QUANT_EXPERTS + 1) {
            Ok(_) => panic!("a plane with the wrong expert count must be refused"),
            Err(e) => e,
        };
        assert!(err.contains("switch_mlp.gate_proj.weight"), "{err}");
        if quantized {
            // A scales plane with fewer experts than the weight plane is
            // refused at load, naming the tensor.
            let key = format!("model.layers.0.mlp.switch_mlp.{QUANT_WEIGHT_NAME}.scales");
            let short = mlxcel_core::utils::slice_axis(&stacked[&key], 0, 0, 1);
            let mut bad = WeightMap::new();
            for (name, array) in stacked.iter() {
                bad.insert(name.clone(), mlxcel_core::copy(array));
            }
            bad.insert(key.clone(), short);
            let err = match load(&bad, QUANT_EXPERTS) {
                Ok(_) => panic!("a scales plane with the wrong expert count must be refused"),
                Err(e) => e,
            };
            assert!(err.contains(&key), "{err}");
        }
    }
}

/// A routed MoE block on a `[B, L, hidden]` input, the shape every forward
/// hands it (issue #3163; before it, DeepSeek-V3.2-4bit aborted in the first
/// MoE layer). Two things are pinned:
///
/// - grouped routing is applied: with two groups of two experts and one group
///   kept, both selected experts come from the group with the larger top-two
///   sum, `{0, 1}`, where ungrouped top-2 would take `{0, 3}`;
/// - the expert output is `[B, L, k, hidden]` before the weighted sum, so the
///   block returns `[B, L, hidden]` instead of failing to broadcast.
#[test]
fn moe_block_applies_grouped_routing_and_returns_the_hidden_shape() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let json = r#"{
        "model_type": "deepseek_v32",
        "vocab_size": 16,
        "hidden_size": 6,
        "intermediate_size": 16,
        "moe_intermediate_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_group": 2,
        "topk_group": 1
    }"#;
    let args: ModelArgs = serde_json::from_str(json).expect("parse tiny MoE config");
    let prefix = "model.layers.0.mlp";
    let mut weights = WeightMap::new();
    // Router logits per expert on an all-ones input: 2.0, 0.0, -2.0, 1.5.
    let gate: Vec<f32> = [2.0f32, 0.0, -2.0, 1.5]
        .iter()
        .flat_map(|logit| std::iter::repeat_n(logit / 6.0, 6))
        .collect();
    weights.insert(
        format!("{prefix}.gate.weight"),
        mlxcel_core::from_slice_f32(&gate, &[4, 6]),
    );
    weights.insert(
        format!("{prefix}.gate.e_score_correction_bias"),
        mlxcel_core::zeros(&[4], mlxcel_core::dtype::FLOAT32),
    );
    for (proj, shape) in [
        ("gate_proj", [4, 8, 6]),
        ("up_proj", [4, 8, 6]),
        ("down_proj", [4, 6, 8]),
    ] {
        weights.insert(
            format!("{prefix}.switch_mlp.{proj}.weight"),
            f32_weight(&shape),
        );
    }
    let block = super::load_moe_block(&weights, &args, prefix).expect("tiny MoE block loads");

    let x = mlxcel_core::ones(&[1, 3, 6], mlxcel_core::dtype::FLOAT32);
    let (indices, scores) = block.gate.forward(&x);
    assert_eq!(mlxcel_core::array_shape(&indices), vec![1, 3, 2]);
    assert_eq!(mlxcel_core::array_shape(&scores), vec![1, 3, 2]);
    let picked = mlxcel_core::utils::array_to_vec_f32(&mlxcel_core::astype(
        &indices,
        mlxcel_core::dtype::FLOAT32,
    ));
    for token in picked.chunks(2) {
        let mut pair = [token[0] as i32, token[1] as i32];
        pair.sort_unstable();
        assert_eq!(pair, [0, 1], "grouped routing must keep one group");
    }

    let out = block.forward(&x);
    assert_eq!(mlxcel_core::array_shape(&out), vec![1, 3, 6]);
    assert!(
        mlxcel_core::utils::array_to_vec_f32(&out)
            .iter()
            .all(|v| v.is_finite())
    );
}

/// An affine 4-bit `kv_b_proj` for every layer in `args`.
///
/// Honest geometry at `kv_lora_rank` 16: packed_in * 32 == bits * num_groups *
/// group_size (2 * 32 == 4 * 1 * 16).
///
/// The packed plane is UINT32, not a float weight: `dequantize` rejects any
/// other packed dtype by throwing, and that throw is the uncatchable abort
/// these guards exist to keep out of the forward path.
fn affine_kv_b_proj_weights(args: &ModelArgs) -> WeightMap {
    let num_heads = args.num_attention_heads as i32;
    let head_dim = (args.qk_nope_head_dim + args.v_head_dim) as i32;
    let rows = num_heads * head_dim;
    let mut weights = WeightMap::new();
    for l in 0..args.num_hidden_layers {
        let prefix = format!("model.layers.{l}.self_attn.kv_b_proj");
        weights.insert(
            format!("{prefix}.weight"),
            mlxcel_core::zeros(&[rows, 2], mlxcel_core::dtype::UINT32),
        );
        weights.insert(format!("{prefix}.scales"), f32_weight(&[rows, 1]));
        weights.insert(format!("{prefix}.biases"), f32_weight(&[rows, 1]));
    }
    weights
}

/// The same plane an mxfp4 / nvfp4 / mxfp8 export ships: `.scales` present,
/// `.biases` absent, because the block-float modes carry no zero points.
fn block_float_kv_b_proj_weights(args: &ModelArgs) -> WeightMap {
    let mut weights = affine_kv_b_proj_weights(args);
    for l in 0..args.num_hidden_layers {
        weights.remove(&format!("model.layers.{l}.self_attn.kv_b_proj.biases"));
    }
    weights
}

/// The MLA `kv_b_proj` pair `DeepSeekV32Model::sanitize_weights` decomposes is
/// solved from `kv_lora_rank` and two tensor axes rather than declared, and
/// every input is untrusted: `kv_lora_rank` comes from `config.json` and the
/// axes from the checkpoint. Before issue #958 the naive arithmetic divided by
/// both without checking them, so a `kv_lora_rank` of 0 panicked on integer
/// division and a solved pair outside anything MLX can describe reached
/// `dequantize`, which crosses the cxx bridge as `UniquePtr<MlxArray>` rather
/// than `Result` and therefore aborts during weight sanitization rather than
/// failing the load.
///
/// This drives the real `DeepSeekV32Model::sanitize_weights` rather than the
/// shared helper directly, so the guard is exercised where a checkpoint
/// reaches it. The assertions are on the returned `Result`, so a regression
/// fails cleanly here instead of aborting the test binary.
#[test]
fn quantized_kv_b_proj_rejects_a_kv_lora_rank_no_packing_can_describe() {
    // Positive control first, so a guard that rejected every quantized
    // kv_b_proj could not pass this test.
    let mut honest = tiny_mla_config(2048);
    honest.kv_lora_rank = 16;
    let sanitized =
        super::DeepSeekV32Model::sanitize_weights(affine_kv_b_proj_weights(&honest), &honest)
            .expect("an honest quantized kv_b_proj must still sanitize");
    assert!(sanitized.contains_key("model.layers.0.self_attn.embed_q.weight"));

    // A zero `kv_lora_rank` is Rust integer division by zero on the very
    // first solve, so it has to be refused before the division rather than
    // after.
    let mut zero_rank = honest.clone();
    zero_rank.kv_lora_rank = 0;
    let err =
        super::DeepSeekV32Model::sanitize_weights(affine_kv_b_proj_weights(&zero_rank), &zero_rank)
            .err()
            .unwrap_or_else(|| panic!("kv_lora_rank 0 must be refused, not divided by"));
    assert!(err.contains("kv_lora_rank"), "unhelpful error: {err}");

    // A large `kv_lora_rank` truncates the solved bit width to 0, which is
    // the divisor MLX would then divide by.
    let mut wide_rank = honest.clone();
    wide_rank.kv_lora_rank = 4096;
    let err =
        super::DeepSeekV32Model::sanitize_weights(affine_kv_b_proj_weights(&wide_rank), &wide_rank)
            .err()
            .unwrap_or_else(|| panic!("a solved bit width of 0 must be refused"));
    assert!(err.contains("bits"), "unhelpful error: {err}");

    // A non-quantized kv_b_proj carries no packing, so the pair is never
    // solved and a `kv_lora_rank` that no packing could describe must not gate
    // it. The tensor is built at `wide_rank`'s own width so it still satisfies
    // the separate shape cross-check below the solve, which would otherwise
    // reject this for an unrelated reason.
    let mut float_only = WeightMap::new();
    let rows = wide_rank.num_attention_heads as i32
        * (wide_rank.qk_nope_head_dim + wide_rank.v_head_dim) as i32;
    float_only.insert(
        "model.layers.0.self_attn.kv_b_proj.weight".to_string(),
        f32_weight(&[rows, wide_rank.kv_lora_rank as i32]),
    );
    super::DeepSeekV32Model::sanitize_weights(float_only, &wide_rank)
        .expect("a float kv_b_proj must not be gated on quantization params");
}

/// Issue #1026: `sanitize_weights` decides `kv_b_proj` is quantized on
/// `.scales` alone, then used to take `.biases` with `.unwrap()`.
///
/// Affine stores zero points; the block-float modes (mxfp4 / nvfp4 / mxfp8) do
/// not, which is exactly what `infer_quantization_mode` keys on. A block-float
/// `kv_b_proj` therefore satisfies the `.scales` gate and arrives at the
/// `.biases` removal with nothing to take, and the `.unwrap()` made that a
/// panic during weight sanitization. In the server that takes the process down
/// rather than rejecting one model load, which is strictly worse than the load
/// error it should be.
///
/// The decomposition below still dequantizes as `"affine"`, so a genuine
/// block-float `kv_b_proj` is not supported either way: what this pins is that
/// it is refused by name instead of unwinding. The assertion is on the returned
/// `Result` and no forward pass runs, so a regression fails cleanly here.
#[test]
fn quantized_kv_b_proj_rejects_scales_with_no_biases() {
    let mut args = tiny_mla_config(2048);
    args.kv_lora_rank = 16;

    // Positive control first, so a check that rejected every quantized
    // kv_b_proj could not pass this test.
    let sanitized =
        super::DeepSeekV32Model::sanitize_weights(affine_kv_b_proj_weights(&args), &args)
            .expect("a kv_b_proj carrying both planes must still sanitize");
    assert!(sanitized.contains_key("model.layers.0.self_attn.embed_q.weight"));

    let err =
        super::DeepSeekV32Model::sanitize_weights(block_float_kv_b_proj_weights(&args), &args)
            .err()
            .expect("scales with no biases must be refused at load, not unwrapped");
    assert!(
        err.contains("model.layers.0.self_attn.kv_b_proj.biases"),
        "the error must name the key that is missing, got: {err}"
    );
    assert!(
        err.contains("scales but no biases"),
        "the wording must match the other four MLA sanitizers, got: {err}"
    );
}

#[test]
fn deepseek_v32_last_row_logits_match_the_full_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::last_row_logits_harness::assert_last_row_logits(
        tiny_dsa_model,
        crate::models::last_row_logits_harness::TOKENS,
    );
}

/// Issue #3783 item 2: `sanitize_weights` stacked `mlp.experts.{e}.{proj}.{k}`
/// back under `mlp.experts.{proj}.{k}`, but `load_switch_linear` only reads the
/// pre-stacked `{mlp}.switch_mlp.{proj}` plane or the per-expert keys — which
/// the stack removes. The stored plane must land where the loader looks, or a
/// per-expert checkpoint fails with "Weight not found:
/// model.layers.1.mlp.experts.0.gate_proj.weight".
#[test]
fn sanitize_writes_the_stacked_expert_plane_where_the_loader_reads_it() {
    use super::DeepSeekV32Model;

    let values = |a: &MlxArray| mlxcel_core::utils::array_to_vec_f32(a);

    for quantized in [false, true] {
        // One decoder layer holding the routed experts in per-expert form.
        let mut weights = WeightMap::new();
        for e in 0..QUANT_EXPERTS {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let base = format!("model.layers.0.mlp.experts.{e}.{proj}");
                weights.insert(
                    format!("{base}.weight"),
                    f32_weight(&[QUANT_OUT, QUANT_PACKED_IN]),
                );
                if quantized {
                    weights.insert(
                        format!("{base}.scales"),
                        f32_weight(&[QUANT_OUT, QUANT_NUM_GROUPS]),
                    );
                    weights.insert(
                        format!("{base}.biases"),
                        f32_weight(&[QUANT_OUT, QUANT_NUM_GROUPS]),
                    );
                }
            }
        }

        let mut args = tiny_mla_config(2048);
        args.n_routed_experts = Some(QUANT_EXPERTS);
        let sanitized =
            DeepSeekV32Model::sanitize_weights(weights, &args).expect("experts sanitize");

        // The stack is visible where `load_stacked_switch_linear` reads it...
        let stacked_key = "model.layers.0.mlp.switch_mlp.gate_proj.weight";
        assert!(
            sanitized.contains_key(stacked_key),
            "quantized={quantized}: the stacked plane must be stored at {stacked_key}"
        );
        // ...and the per-expert keys it replaced are gone.
        assert!(
            !sanitized.contains_key("model.layers.0.mlp.experts.0.gate_proj.weight"),
            "quantized={quantized}: the per-expert keys must be consumed"
        );
        if quantized {
            assert!(sanitized.contains_key("model.layers.0.mlp.switch_mlp.gate_proj.scales"));
            assert!(sanitized.contains_key("model.layers.0.mlp.switch_mlp.gate_proj.biases"));
        }

        // The loader reads that plane instead of the removed per-expert keys.
        let stacked = match super::load_switch_linear(
            &sanitized,
            QUANT_EXPERTS,
            "model.layers.0.mlp.experts",
            "gate_proj",
            QUANT_GROUP_SIZE,
            QUANT_BITS,
        )
        .expect("the sanitized plane loads")
        {
            super::SwitchLinear::Regular { weight } => weight,
            super::SwitchLinear::Quantized { weight, .. } => weight,
        };

        // Every expert was seeded with the same `f32_weight`, so the plane must
        // be that vector repeated once per expert in order: the sanitizer
        // changes the layout, not the values.
        let one = values(&f32_weight(&[QUANT_OUT, QUANT_PACKED_IN]));
        let mut expected = Vec::with_capacity(one.len() * QUANT_EXPERTS);
        for _ in 0..QUANT_EXPERTS {
            expected.extend_from_slice(&one);
        }
        assert_eq!(
            values(&stacked),
            expected,
            "quantized={quantized}: the plane must concatenate the experts in order"
        );
    }
}
