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

//! Verify blocks that cross the LongRoPE threshold against the single-token
//! chain (issue #4371), on Phi-3 (composed and fused Q/K/V) and PhiMoE. Each
//! row must rotate with the table its own decode step picks, in the logits
//! and in the keys the block leaves in the cache.

use mlxcel_core::cache::DecodeLookaheadAppendScope;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::KVCache;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::phi3::tests::{quantize_projections, tiny_longrope_model_with};
use super::phimoe::PhiMoeModel;

/// `original_max_position_embeddings` of every model here.
pub(super) const L: usize = 3;
const TOKENS: [i32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

/// PhiMoE counterpart of the tiny Phi-3: one layer, four experts, `L = 3`.
fn tiny_phimoe(quantized: bool) -> PhiMoeModel {
    let mut config = serde_json::json!({
        "model_type": "phimoe",
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 16,
        "original_max_position_embeddings": L,
        "rope_scaling": {
            "type": "longrope",
            "short_factor": [1.0, 1.0, 1.0, 1.0],
            "long_factor": [2.0, 4.0, 8.0, 16.0],
            "short_mscale": 1.0,
            "long_mscale": 1.25
        }
    });
    if quantized {
        config["quantization"] = serde_json::json!({ "group_size": 32, "bits": 4 });
    }
    let args = serde_json::from_value(config).expect("phimoe config");

    let mut weights = WeightMap::new();
    let layer = "model.layers.0";
    for (salt, (name, shape)) in [
        ("model.embed_tokens".to_owned(), vec![32, 32]),
        ("lm_head".to_owned(), vec![32, 32]),
        (format!("{layer}.self_attn.q_proj"), vec![32, 32]),
        (format!("{layer}.self_attn.k_proj"), vec![16, 32]),
        (format!("{layer}.self_attn.v_proj"), vec![16, 32]),
        (format!("{layer}.self_attn.o_proj"), vec![32, 32]),
        (format!("{layer}.block_sparse_moe.gate"), vec![4, 32]),
        (
            format!("{layer}.block_sparse_moe.switch_mlp.gate_proj"),
            vec![4, 64, 32],
        ),
        (
            format!("{layer}.block_sparse_moe.switch_mlp.up_proj"),
            vec![4, 64, 32],
        ),
        (
            format!("{layer}.block_sparse_moe.switch_mlp.down_proj"),
            vec![4, 32, 64],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((i + 5 * salt as i32) as f32).sin() * 0.2)
            .collect();
        weights.insert(
            format!("{name}.weight"),
            mlxcel_core::from_slice_f32(&data, &shape),
        );
    }
    for norm in [
        "model.norm".to_owned(),
        format!("{layer}.input_layernorm"),
        format!("{layer}.post_attention_layernorm"),
    ] {
        weights.insert(
            format!("{norm}.weight"),
            mlxcel_core::from_slice_f32(&[1.0; 32], &[32]),
        );
    }
    if quantized {
        quantize_projections(&mut weights, 32, 4);
    }
    PhiMoeModel::from_weights(&weights, &args).expect("tiny phimoe builds")
}

pub(super) fn models() -> Vec<(&'static str, Box<dyn LanguageModel>)> {
    vec![
        ("phi3", Box::new(tiny_longrope_model_with(false))),
        ("phi3 4-bit", Box::new(tiny_longrope_model_with(true))),
        ("phimoe", Box::new(tiny_phimoe(false))),
        ("phimoe 4-bit", Box::new(tiny_phimoe(true))),
    ]
}

pub(super) fn input(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

pub(super) fn floats(array: &MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::array_to_raw_bytes(&array)
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("four bytes")))
        .collect()
}

/// Keys of the first layer over the positions written so far.
fn cached_keys(caches: &[KVCache]) -> Vec<f32> {
    let keys = caches[0].keys.as_ref().expect("keys were cached");
    floats(&mlxcel_core::utils::slice_axis(
        keys,
        2,
        0,
        caches[0].offset,
    ))
}

/// Largest absolute difference. `f32::max` drops NaN, so non-finite values
/// are refused first.
pub(super) fn gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().chain(b).all(|v| v.is_finite()));
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// `(logits gap, cached-key gap)` between a `width`-token verify block after
/// `prompt` tokens and the single-token steps over the same tokens.
fn block_against_steps(model: &dyn LanguageModel, prompt: usize, width: usize) -> (f32, f32) {
    let (prompt, block) = TOKENS[..prompt + width].split_at(prompt);
    let prefilled = || {
        let mut caches = model.make_caches();
        mlxcel_core::eval(&model.forward(&input(prompt), &mut caches, None));
        caches
    };

    let mut step_caches = prefilled();
    let steps: Vec<f32> = block
        .iter()
        .flat_map(|&token| floats(&model.forward(&input(&[token]), &mut step_caches, None)))
        .collect();

    let mut block_caches = prefilled();
    let logits = {
        let _speculative = DecodeLookaheadAppendScope::enter();
        floats(&model.forward(&input(block), &mut block_caches, None))
    };
    (
        gap(&logits, &steps),
        gap(&cached_keys(&block_caches), &cached_keys(&step_caches)),
    )
}

/// Every model whose block parts from the steps at one of `(prompt, width)`.
fn differing(cases: &[(usize, usize)]) -> Vec<String> {
    let mut differing = Vec::new();
    for (name, model) in models() {
        for &(prompt, width) in cases {
            let (logits, keys) = block_against_steps(model.as_ref(), prompt, width);
            if logits >= 1e-4 || keys >= 1e-4 {
                differing.push(format!(
                    "{name}, prompt {prompt}, width {width}: logits by {logits}, keys by {keys}"
                ));
            }
        }
    }
    differing
}

#[test]
fn a_verify_block_across_the_threshold_matches_single_token_steps() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    assert_eq!(differing(&[(L - 1, 3), (L - 2, 3)]), Vec::<String>::new());
}

#[test]
fn a_verify_block_on_one_side_of_the_threshold_matches_single_token_steps() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    assert_eq!(
        differing(&[(L - 2, 2), (L, 3), (L + 1, 3)]),
        Vec::<String>::new()
    );
}

/// A prompt longer than `L` keeps the long table from its first position,
/// whether one pass runs it unannounced or chunks announce its length, and an
/// announced span wins over the speculative scope.
#[test]
fn a_prefill_across_the_threshold_keeps_one_table() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let prompt = &TOKENS[..L + 2];
    for (name, model) in models() {
        let run = |chunks: &[&[i32]]| {
            let mut caches = model.make_caches();
            for chunk in chunks {
                mlxcel_core::eval(&model.forward(&input(chunk), &mut caches, None));
            }
            cached_keys(&caches)
        };
        let single_pass = run(&[prompt]);
        let (head, tail) = prompt.split_at(1);
        let (announced, in_scope) = {
            let _span = mlxcel_core::prefill_span::announce(prompt.len() as i32);
            let announced = run(&[head, tail]);
            let _speculative = DecodeLookaheadAppendScope::enter();
            (announced, run(&[head, tail]))
        };
        assert!(
            gap(&announced, &single_pass) < 1e-4,
            "{name}: chunks and a single pass cached different keys"
        );
        assert_eq!(announced, in_scope, "{name}: the scope split a prefill");

        // The comparison is only worth something if the tables differ here.
        let split = run(&[head, &tail[..L - 1], &tail[L - 1..]]);
        assert!(
            gap(&split, &single_pass) > 1e-2,
            "{name}: both tables cache the same keys"
        );
    }
}
