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

//! Cross-layer DSA selection sharing on the paths the GLM-5.2 parity fixture
//! cannot reach (#2964): the int8 latent window, which needs a latent rank
//! that is a whole number of 64-wide groups, and the row-invariant verify
//! block. The model is `F S F S` with `index_topk` 4; the shared layers ship
//! no indexer weights.

use mlxcel_core::cache::{DecodeLookaheadAppendScope, KVCacheMode};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::KVCache;
use mlxcel_core::mla::{LatentWindow, MlaDecodePath, MlaLatentCache};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::deepseek_v32_tests::synthetic_mla_weights;
use super::share::{DsaHandoff, RowSelection};
use super::{DeepSeekV32Model, IndexerType, ModelArgs};
use crate::models::mla_batched::RowInvariantTestMode;

const VOCAB: i32 = 32;
const HIDDEN: i32 = 16;
const RANK: i32 = 64;
const ROPE: i32 = 8;
const LAYERS: usize = 4;
const TOPK: i32 = 4;

fn args() -> ModelArgs {
    let json = format!(
        r#"{{
        "model_type": "glm_moe_dsa",
        "vocab_size": {VOCAB},
        "hidden_size": {HIDDEN},
        "intermediate_size": 32,
        "num_hidden_layers": {LAYERS},
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "q_lora_rank": 8,
        "kv_lora_rank": {RANK},
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": {ROPE},
        "v_head_dim": 8,
        "index_topk": {TOPK},
        "index_n_heads": 2,
        "index_head_dim": 64,
        "indexer_rope_interleave": true
    }}"#
    );
    let mut args: ModelArgs = serde_json::from_str(&json).expect("parse tiny shared DSA config");
    args.indexer_types = (0..LAYERS)
        .map(|l| {
            if l % 2 == 0 {
                IndexerType::Full
            } else {
                IndexerType::Shared
            }
        })
        .collect();
    args
}

/// A varied, bounded fill, salted per tensor so no two weights repeat.
fn fill(shape: &[i32], salt: usize) -> UniquePtr<MlxArray> {
    let n: usize = shape.iter().product::<i32>() as usize;
    let data: Vec<f32> = (0..n)
        .map(|i| ((((i + salt * 131) * 37 + 11) % 97) as f32 - 48.0) * 0.02)
        .collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

fn model() -> DeepSeekV32Model {
    let args = args();
    let mut weights = WeightMap::new();
    for l in 0..LAYERS {
        weights.extend(synthetic_mla_weights(
            &args,
            &format!("model.layers.{l}.self_attn"),
            !args.shares_indexer(l),
        ));
    }
    let mut shapes: Vec<(String, Vec<i32>)> = weights
        .iter()
        .map(|(k, v)| (k.clone(), mlxcel_core::array_shape(v)))
        .collect();
    let mut put = |key: String, shape: &[i32]| shapes.push((key, shape.to_vec()));
    put("model.embed_tokens.weight".into(), &[VOCAB, HIDDEN]);
    put("model.norm.weight".into(), &[HIDDEN]);
    put("lm_head.weight".into(), &[VOCAB, HIDDEN]);
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        put(format!("{p}.input_layernorm.weight"), &[HIDDEN]);
        put(format!("{p}.post_attention_layernorm.weight"), &[HIDDEN]);
        put(format!("{p}.mlp.gate_proj.weight"), &[32, HIDDEN]);
        put(format!("{p}.mlp.up_proj.weight"), &[32, HIDDEN]);
        put(format!("{p}.mlp.down_proj.weight"), &[HIDDEN, 32]);
    }
    shapes.sort();
    let weights: WeightMap = shapes
        .iter()
        .enumerate()
        .map(|(salt, (key, shape))| (key.clone(), fill(shape, salt)))
        .collect();
    let weights = DeepSeekV32Model::sanitize_weights(weights, &args).expect("sanitize");
    DeepSeekV32Model::from_weights(&weights, &args).expect("tiny shared DSA model loads")
}

fn caches(model: &DeepSeekV32Model, mode: KVCacheMode) -> Vec<KVCache> {
    (0..model.num_layers())
        .map(|_| KVCache::new_with_mode(mode))
        .collect()
}

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

fn values(a: &MlxArray) -> Vec<f32> {
    mlxcel_core::eval(a);
    mlxcel_core::utils::array_to_vec_f32(&mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32))
}

fn max_rel_error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1e-6);
    got.iter()
        .zip(want)
        .fold(0.0f32, |a, (g, w)| a.max((g - w).abs() / scale))
}

const PROMPT: [i32; 6] = [3, 17, 5, 29, 11, 2];
const NEXT: [i32; 4] = [23, 8, 14, 31];

/// Prefill and decode logits, one vector per step.
fn run(model: &DeepSeekV32Model, mode: KVCacheMode) -> Vec<Vec<f32>> {
    let mut caches = caches(model, mode);
    let mut out = vec![values(&model.forward(&ids(&PROMPT), &mut caches, None))];
    for token in NEXT {
        out.push(values(&model.forward(&ids(&[token]), &mut caches, None)));
    }
    out
}

#[test]
fn shared_layers_cache_the_latent_alone_and_own_no_indexer() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = model();
    for (l, layer) in model.layers.iter().enumerate() {
        let attn = &layer.self_attn;
        assert_eq!(attn.shares_indexer, l % 2 == 1, "layer {l}");
        assert_eq!(attn.indexer.is_some(), l % 2 == 0, "layer {l}");
    }
}

/// The int8 latent window: a shared layer's slot is the latent alone, and a
/// decode step gathers the producer's rows from the packed triple. The int8
/// run stays within the codec bound of the fp16 run over the same schedule.
#[test]
fn int8_shared_decode_tracks_the_fp16_run() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = model();
    let fp16 = run(&model, KVCacheMode::Fp16);
    let mut int8_caches = caches(&model, KVCacheMode::Int8);
    let mut int8 = vec![values(&model.forward(
        &ids(&PROMPT),
        &mut int8_caches,
        None,
    ))];
    for token in NEXT {
        int8.push(values(&model.forward(
            &ids(&[token]),
            &mut int8_caches,
            None,
        )));
    }
    assert!(int8_caches.iter().all(KVCache::holds_quantized_latent));
    for (step, (got, want)) in int8.iter().zip(&fp16).enumerate() {
        assert!(got.iter().all(|v| v.is_finite()), "step {step}");
        let err = max_rel_error(got, want);
        assert!(err < 0.1, "step {step}: int8 vs fp16 relative error {err}");
    }
}

/// Batched decode rows straddle the top-k: the short row stays dense on every
/// layer (its producer selects nothing), the long ones share a selection.
#[test]
fn batched_decode_over_shared_layers_matches_sequential_decode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let model = model();
    crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
        &model,
        &[&[1, 2], &[2, 3, 4, 5, 6], &[5, 6, 7, 8, 9, 10, 11]],
        &[12, 13, 14],
        1e-4,
    );
    // The same over int8 latent rows.
    {
        let mode = KVCacheMode::Int8;
        let prompts: [&[i32]; 2] = [&[1, 2], &[5, 6, 7, 8, 9, 10, 11]];
        let prefill = || -> Vec<Vec<KVCache>> {
            prompts
                .iter()
                .map(|p| {
                    let mut c = caches(&model, mode);
                    mlxcel_core::eval(&model.forward(&ids(p), &mut c, None));
                    c
                })
                .collect()
        };
        let mut rows = prefill();
        let batched = {
            let mut refs: Vec<&mut [KVCache]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            values(&model.forward_batched(
                &mlxcel_core::from_slice_i32(&[12, 13], &[2, 1]),
                &mut refs,
                None,
            ))
        };
        let mut rows = prefill();
        let sequential: Vec<f32> = rows
            .iter_mut()
            .zip([12, 13])
            .flat_map(|(c, t)| values(&model.forward(&ids(&[t]), c, None)))
            .collect();
        let err = max_rel_error(&batched, &sequential);
        assert!(err < 1e-4, "int8: batched vs sequential {err}");
    }
}

/// A verify block in the row-invariant scope runs each row as its own decode
/// step; a shared layer takes its producer's selection for that row. Rows
/// straddle the top-k (the first see four keys or fewer).
#[test]
fn a_verify_block_over_shared_layers_matches_the_decode_chain() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let model = model();
    let prompt = [3, 17];
    let block = [5, 29, 11, 2, 23, 8];

    let mut chain_caches = caches(&model, KVCacheMode::Fp16);
    mlxcel_core::eval(&model.forward(&ids(&prompt), &mut chain_caches, None));
    let chain: Vec<Vec<f32>> = block
        .iter()
        .map(|&t| values(&model.forward(&ids(&[t]), &mut chain_caches, None)))
        .collect();

    let _mode = RowInvariantTestMode::set(Some(false));
    let mut block_caches = caches(&model, KVCacheMode::Fp16);
    mlxcel_core::eval(&model.forward(&ids(&prompt), &mut block_caches, None));
    let (logits, stats) = mlxcel_core::mla::stats::scoped(|| {
        let _speculative = DecodeLookaheadAppendScope::enter();
        let logits = model.forward(&ids(&block), &mut block_caches, None);
        mlxcel_core::eval(&logits);
        logits
    });
    assert_eq!(
        stats.get(MlaDecodePath::AbsorbedComposed),
        LAYERS as u64,
        "every layer must take the verify path: {stats:?}"
    );
    for (row, want) in chain.iter().enumerate() {
        let got = values(&mlxcel_core::utils::slice_axis(
            &logits,
            1,
            row as i32,
            row as i32 + 1,
        ));
        let err = max_rel_error(&got, want);
        assert!(err < 1e-3, "verify row {row}: relative error {err}");
    }
}

/// A shared selection over an int8 window gathers exactly the given rows of
/// the latent-only slot and never reads indexer columns; with no selection
/// the whole window is attended.
#[test]
fn a_shared_selection_gathers_the_producers_rows_from_a_quantized_window() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = model();
    let attn = &model.layers[1].self_attn;
    let window = || -> LatentWindow {
        let latent = fill(&[1, 1, 6, RANK], 3);
        let k_pe = fill(&[1, 1, 6, ROPE], 5);
        let mut cache = KVCache::new_with_mode(KVCacheMode::Int8);
        MlaLatentCache::wrap_with_key_width(&mut cache, attn.geometry(), RANK as usize)
            .expect("a 64-wide slot is one group")
            .update_and_fetch(latent, k_pe)
    };
    let indices = mlxcel_core::from_slice_i32(&[5, 0, 3, 2], &[1, 1, 1, 4]);
    let (selected, sparse, own) =
        attn.select_quantized_window(window(), None, None, RowSelection::Shared(Some(&indices)));
    assert!(sparse && own.is_none());
    assert!(selected.is_quantized());
    let want = window().gather_rows(&indices);
    assert_eq!(
        values(&selected.into_dense().0),
        values(&want.into_dense().0)
    );

    let (whole, sparse, _) =
        attn.select_quantized_window(window(), None, None, RowSelection::Shared(None));
    assert!(!sparse);
    assert_eq!(whole.seq_len(), 6);
}

/// A shared layer never attends densely on its own: with no producer earlier
/// in the forward it refuses.
#[test]
#[should_panic(expected = "ran before any `full` indexer layer")]
fn a_shared_layer_without_a_producer_refuses() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = model();
    let x = fill(&[1, 6, HIDDEN], 9);
    let mut cache = KVCache::new();
    let _ = model.layers[1].self_attn.forward_with_handoff(
        &x,
        None,
        &mut cache,
        &mut DsaHandoff::default(),
    );
}
