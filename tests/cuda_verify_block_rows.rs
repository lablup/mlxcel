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

//! With `MLXCEL_SDPA_DETERMINISTIC=1`, a verify block of the engine's
//! token-only round (`Engine::verify`) gives the logits of the single-token
//! decode steps it stands for, bit for bit, on CUDA (issue #4324).
//!
//! Without the row split in `mlxcel_core::row_invariant`, a block of 4 or
//! more rows takes another attention kernel than a decode step, and one of 8
//! or more rows another quantized-product kernel, so temperature-0 text with
//! a full-model drafter could leave plain decode at a near-tie.
//!
//! The synthetic test needs no checkpoint. The ERNIE test runs the prompts of
//! the issue and skips when `ernie-4.5-0.3b-4bit` is absent, unless
//! `MLXCEL_REQUIRE_MODELS=1` makes that a failure.
//!
//! ```sh
//! cargo test --profile test-fast --features cuda --test cuda_verify_block_rows -- --test-threads=1
//! ```
//!
//! This binary turns the switch on before `main` unless the environment
//! already sets it: with `MLXCEL_SDPA_DETERMINISTIC=0` both tests fail, which
//! is the behavior the switch changes.

#![cfg(feature = "cuda")]

mod common;

use std::sync::Mutex;

use mlxcel::generate::{LanguageModel, SamplingConfig};
use mlxcel::models::Ernie45Model;
use mlxcel_core::engine::{DirectEngine, DirectRequest, Engine, SequenceSpec};
use mlxcel_core::speculative::full_model_drafter::{DraftModelState, FullModelDrafter};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

/// The widths of the issue's survey.
const WIDTHS: [usize; 7] = [2, 3, 4, 7, 8, 9, 16];

/// Prompt lengths that put a block below, across and past the 256 positions
/// where default decode attention changes kernel, and across the 1024 where
/// the vector kernel becomes a two-pass one.
const PROMPTS: [usize; 4] = [8, 250, 600, 1020];

#[ctor::ctor(unsafe)]
fn enable_deterministic_sdpa() {
    if std::env::var_os("MLXCEL_SDPA_DETERMINISTIC").is_none() {
        // SAFETY: ctor runs before main, on one thread, before anything else
        // can read the environment.
        unsafe { std::env::set_var("MLXCEL_SDPA_DETERMINISTIC", "1") };
    }
}

/// MLX's CUDA graph capture is not safe against concurrent test threads.
static GPU: Mutex<()> = Mutex::new(());

fn gpu_guard() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn input(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

fn row_bytes(logits: &MlxArray, row: usize) -> Vec<u8> {
    let row = row as i32;
    mlxcel_core::array_to_raw_bytes(&mlxcel_core::utils::slice_axis(logits, 1, row, row + 1))
}

/// Rows of a `width`-token [`Engine::verify`] that differ from the decode
/// steps over the same tokens, each on a fresh sequence holding `prompt`.
fn differing_rows<M: LanguageModel>(
    engine: &mut Engine<M>,
    prompt: &[i32],
    block: &[i32],
) -> Vec<usize> {
    let prefilled = |engine: &mut Engine<M>| {
        let id = engine.open(SequenceSpec::default()).expect("open");
        let (model, pool) = engine.parts_mut();
        let caches = pool.get_caches_mut(id).expect("caches");
        mlxcel_core::eval(&model.forward(&input(prompt), caches, None));
        id
    };

    let chain_id = prefilled(engine);
    let chain: Vec<Vec<u8>> = {
        let (model, pool) = engine.parts_mut();
        let caches = pool.get_caches_mut(chain_id).expect("caches");
        block
            .iter()
            .map(|&token| row_bytes(&model.forward(&input(&[token]), caches, None), 0))
            .collect()
    };
    engine.close(chain_id);

    let block_id = prefilled(engine);
    let logits = engine.verify(block_id, &input(block)).expect("verify");
    let differing = (0..block.len())
        .filter(|&row| row_bytes(&logits, row) != chain[row])
        .collect();
    engine.close(block_id);
    differing
}

fn assert_blocks_match_the_chain<M: LanguageModel>(name: &str, model: M, vocab: i32) {
    let mut engine = Engine::with_capacity(model, 1);
    let mut failures = Vec::new();
    for prompt_len in PROMPTS {
        let prompt: Vec<i32> = (0..prompt_len as i32)
            .map(|i| (i * 37 + 11) % vocab)
            .collect();
        for width in WIDTHS {
            let block: Vec<i32> = (0..width as i32).map(|i| (i * 53 + 7) % vocab).collect();
            let rows = differing_rows(&mut engine, &prompt, &block);
            if !rows.is_empty() {
                failures.push(format!("prompt {prompt_len}, width {width}: rows {rows:?}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{name}: verify-block logits differ from single-token decode with \
         MLXCEL_SDPA_DETERMINISTIC={:?} (issue #4324):\n{}",
        std::env::var("MLXCEL_SDPA_DETERMINISTIC").ok(),
        failures.join("\n")
    );
}

/// A two-layer bf16 ERNIE 4.5 with 4-bit projections and a tied 4-bit head.
/// Every output width is a multiple of 128 and head_dim is 64, so the
/// products and the attention reach the kernels real checkpoints use.
fn tiny_ernie(vocab: i32) -> Ernie45Model {
    const HIDDEN: i32 = 128;
    const FF: i32 = 256;
    const HEADS: i32 = 4;
    const KV_HEADS: i32 = 2;
    const HEAD_DIM: i32 = 64;
    let args = serde_json::from_str(&format!(
        r#"{{"model_type": "ernie4_5", "vocab_size": {vocab}, "hidden_size": {HIDDEN},
        "intermediate_size": {FF}, "num_hidden_layers": 2, "num_attention_heads": {HEADS},
        "num_key_value_heads": {KV_HEADS}, "head_dim": {HEAD_DIM}, "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0, "tie_word_embeddings": true,
        "quantization": {{"group_size": 64, "bits": 4}}}}"#
    ))
    .expect("config");

    let mut state = 1u64;
    let mut noise = |shape: &[i32], center: f32, spread: f32| {
        let n: i32 = shape.iter().product();
        let values: Vec<f32> = (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                center + spread * (((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
            })
            .collect();
        let values = mlxcel_core::from_slice_f32(&values, shape);
        mlxcel_core::astype(&values, dtype::BFLOAT16)
    };
    let mut weights = WeightMap::new();
    let mut plane = |weights: &mut WeightMap, name: String, rows: i32, cols: i32| {
        let w = noise(&[rows, cols], 0.0, 0.3);
        weights.insert(
            format!("{name}.scales"),
            mlxcel_core::quantize_weights_scales(&w, 64, 4),
        );
        weights.insert(
            format!("{name}.biases"),
            mlxcel_core::quantize_weights_biases(&w, 64, 4),
        );
        weights.insert(
            format!("{name}.weight"),
            mlxcel_core::quantize_weights_w(&w, 64, 4),
        );
    };
    plane(&mut weights, "model.embed_tokens".into(), vocab, HIDDEN);
    for layer in 0..2 {
        let p = format!("model.layers.{layer}");
        let (q, kv) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
        plane(&mut weights, format!("{p}.self_attn.q_proj"), q, HIDDEN);
        plane(&mut weights, format!("{p}.self_attn.k_proj"), kv, HIDDEN);
        plane(&mut weights, format!("{p}.self_attn.v_proj"), kv, HIDDEN);
        plane(&mut weights, format!("{p}.self_attn.o_proj"), HIDDEN, q);
        plane(&mut weights, format!("{p}.mlp.gate_proj"), FF, HIDDEN);
        plane(&mut weights, format!("{p}.mlp.up_proj"), FF, HIDDEN);
        plane(&mut weights, format!("{p}.mlp.down_proj"), HIDDEN, FF);
    }
    for name in [
        "model.norm",
        "model.layers.0.input_layernorm",
        "model.layers.0.post_attention_layernorm",
        "model.layers.1.input_layernorm",
        "model.layers.1.post_attention_layernorm",
    ] {
        weights.insert(format!("{name}.weight"), noise(&[HIDDEN], 1.0, 0.3));
    }
    Ernie45Model::from_weights(&weights, &args).expect("tiny ernie")
}

#[test]
fn a_verify_block_matches_single_token_decode_on_synthetic_weights() {
    let _guard = gpu_guard();
    assert_blocks_match_the_chain("tiny ernie4_5", tiny_ernie(256), 256);
}

/// The checkpoint and prompts of the issue: the block logits at every width,
/// then the greedy text with and without the model drafting for itself.
#[test]
fn ernie_drafting_for_itself_gives_the_plain_greedy_text() {
    let _guard = gpu_guard();
    let dir = common::repo_model_dir("ernie-4.5-0.3b-4bit");
    if !dir.join("config.json").exists() {
        eprintln!("skipping: {} not present", dir.display());
        return;
    }
    let (model, tokenizer) = mlxcel::load_model(&dir).expect("load model");
    assert_blocks_match_the_chain("ernie-4.5-0.3b-4bit", &model, 100_000);

    let sampling = SamplingConfig {
        temperature: 0.0,
        ..SamplingConfig::default()
    };
    for text in ["Say hello.", "Write a short story about a cat."] {
        // The turn markup the checkpoint's chat template renders.
        let prompt = format!("<|begin_of_sentence|>User: {text}\nAssistant: ");
        let prompt: Vec<i32> = tokenizer
            .encode(&prompt, false)
            .expect("encode")
            .into_iter()
            .map(|id| id as i32)
            .collect();
        let request = DirectRequest::text(&prompt, 64, &sampling);
        let plain = DirectEngine::with_default_chunk(&model)
            .generate(&request, |_| true)
            .expect("plain decode")
            .tokens;
        let mut state = DraftModelState::new(&model).expect("draft state");
        let mut drafter = FullModelDrafter::new(&model, &mut state);
        let drafted = DirectEngine::with_default_chunk(&model)
            .generate_with_drafter(&request, &mut drafter, 8, |_| true)
            .expect("drafted decode");
        assert!(
            drafted.rounds.drafted_rounds > 0,
            "{text:?}: no verify round"
        );
        assert_eq!(
            drafted.run.tokens, plain,
            "{text:?}: drafted greedy tokens differ from plain decode (issue #4324)"
        );
    }
}
