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

//! Nanbeige4.2 loop, cache surface and config contract (issue #2373).

use super::{ModelArgs, NanbeigeModel, UNSUPPORTED_FLAGS, sanitize_weights};
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::llama3::{self, Llama3Model};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::{Value, json};

const HIDDEN: i32 = 32;
const FF: i32 = 64;
const VOCAB: i32 = 48;
const HEADS: i32 = 4;
const KV_HEADS: i32 = 2;
const HEAD_DIM: i32 = 8;

fn base_config() -> Value {
    json!({
        "model_type": "nanbeige",
        "architectures": ["NanbeigeForCausalLM"],
        "hidden_size": HIDDEN,
        "num_hidden_layers": 2,
        "intermediate_size": FF,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-5,
        "rope_theta": 70000000.0,
        "vocab_size": VOCAB,
        "tie_word_embeddings": false,
        "num_loops": 2,
        "loop_loss_weights": [],
        "skip_loop_final_norm": false,
        "enable_double_loop_split": null,
        "loop_share_kv": null,
        "enable_depth_attention": null
    })
}

fn with(mut config: Value, key: &str, value: Value) -> Value {
    config[key] = value;
    config
}

fn parse(config: Value) -> Result<ModelArgs, String> {
    serde_json::from_value(config).map_err(|e| e.to_string())
}

fn filled(shape: &[i32], seed: u32) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let mut state = 0x9E37_79B9u32 ^ seed.wrapping_mul(0x85EB_CA6B);
    let data: Vec<f32> = (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5
        })
        .collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

/// Float weights for `layers` decoder layers; `source(i)` picks which seed
/// layer `i` copies, so a Llama stack can repeat the Nanbeige layers.
fn weights_with(layers: usize, source: impl Fn(usize) -> usize) -> WeightMap {
    let q_out = HEADS * HEAD_DIM;
    let kv_out = KV_HEADS * HEAD_DIM;
    let mut w = WeightMap::new();
    w.insert(
        "model.embed_tokens.weight".into(),
        filled(&[VOCAB, HIDDEN], 1),
    );
    w.insert("model.norm.weight".into(), filled(&[HIDDEN], 2));
    w.insert("lm_head.weight".into(), filled(&[VOCAB, HIDDEN], 3));
    for layer in 0..layers {
        let s = 100 * (source(layer) as u32 + 1);
        let p = format!("model.layers.{layer}");
        let mut put = |name: &str, shape: &[i32], seed: u32| {
            w.insert(format!("{p}.{name}"), filled(shape, s + seed));
        };
        put("input_layernorm.weight", &[HIDDEN], 1);
        put("post_attention_layernorm.weight", &[HIDDEN], 2);
        put("self_attn.q_proj.weight", &[q_out, HIDDEN], 3);
        put("self_attn.k_proj.weight", &[kv_out, HIDDEN], 4);
        put("self_attn.v_proj.weight", &[kv_out, HIDDEN], 5);
        put("self_attn.o_proj.weight", &[HIDDEN, q_out], 6);
        put("mlp.gate_proj.weight", &[FF, HIDDEN], 7);
        put("mlp.up_proj.weight", &[FF, HIDDEN], 8);
        put("mlp.down_proj.weight", &[HIDDEN, FF], 9);
    }
    w
}

fn model(config: Value) -> NanbeigeModel {
    let args = parse(config).expect("config parses");
    NanbeigeModel::from_weights(&weights_with(2, |i| i), &args).expect("model loads")
}

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    let d = mlxcel_core::abs(&mlxcel_core::subtract(a, b));
    mlxcel_core::item_f32(&mlxcel_core::max_all(&d))
}

/// A plain Llama stack of `loops * 2` layers, loop `i` repeating layers 0 and
/// 1. With `skip_loop_final_norm` the looped model must equal it exactly.
fn unrolled_llama(loops: usize) -> Llama3Model {
    let mut config = base_config();
    config["model_type"] = json!("llama");
    config["num_hidden_layers"] = json!(loops * 2);
    let args: llama3::ModelArgs = serde_json::from_value(config).unwrap();
    Llama3Model::from_weights(&weights_with(loops * 2, |i| i % 2), &args).unwrap()
}

const PROMPT: [i32; 6] = [3, 17, 5, 29, 11, 40];

// Cache surface.

#[test]
fn two_layers_two_loops_make_four_caches_each_holding_the_prompt() {
    let _guard = mlx_test_guard();
    let m = model(base_config());
    assert_eq!(m.num_loops(), 2);
    let mut caches = LanguageModel::make_caches(&m);
    assert_eq!(caches.len(), 4);
    assert_eq!(
        LanguageModel::num_layers(&m),
        4,
        "num_layers reports the cache count"
    );
    let logits = LanguageModel::forward(&m, &ids(&PROMPT), &mut caches, None);
    mlxcel_core::eval(&logits);
    for (slot, cache) in caches.iter().enumerate() {
        assert_eq!(cache.seq_len(), PROMPT.len() as i32, "slot {slot}");
    }
}

#[test]
fn the_real_checkpoint_shape_needs_44_caches() {
    let config = with(base_config(), "num_hidden_layers", json!(22));
    let args = parse(config).unwrap();
    assert_eq!(args.cache_slots().unwrap(), 44);
}

#[test]
fn looped_stack_without_inner_norms_equals_the_unrolled_llama_stack() {
    // Pins the slot mapping and that both loops see the same offsets: loop i
    // must run with caches [i*n, (i+1)*n), also across a decode step.
    let _guard = mlx_test_guard();
    let looped = model(with(base_config(), "skip_loop_final_norm", json!(true)));
    let llama = unrolled_llama(2);
    let mut a = LanguageModel::make_caches(&looped);
    let mut b = llama.make_caches();
    let la = LanguageModel::forward(&looped, &ids(&PROMPT), &mut a, None);
    let lb = Llama3Model::forward(&llama, &ids(&PROMPT), &mut b, None);
    assert!(max_abs_diff(&la, &lb) < 1e-4, "prefill logits differ");
    let da = LanguageModel::forward(&looped, &ids(&[7]), &mut a, None);
    let db = Llama3Model::forward(&llama, &ids(&[7]), &mut b, None);
    assert!(max_abs_diff(&da, &db) < 1e-4, "decode logits differ");
}

#[test]
fn incremental_decode_matches_the_full_forward() {
    let _guard = mlx_test_guard();
    let m = model(base_config());
    let mut full_caches = LanguageModel::make_caches(&m);
    let full = LanguageModel::forward(&m, &ids(&PROMPT), &mut full_caches, None);
    let last = mlxcel_core::generate::logits_at_position(&full, PROMPT.len() - 1);

    let mut caches = LanguageModel::make_caches(&m);
    let head = LanguageModel::forward(&m, &ids(&PROMPT[..4]), &mut caches, None);
    mlxcel_core::eval(&head);
    let _ = LanguageModel::forward(&m, &ids(&PROMPT[4..5]), &mut caches, None);
    let step = LanguageModel::forward(&m, &ids(&PROMPT[5..]), &mut caches, None);
    assert!(max_abs_diff(&step, &last) < 1e-4);
}

#[test]
fn skip_loop_final_norm_changes_the_hidden_states() {
    let _guard = mlx_test_guard();
    let every = model(base_config());
    let once = model(with(base_config(), "skip_loop_final_norm", json!(true)));
    let ha = every.hidden_states(&ids(&PROMPT), None, &mut every.make_caches(), None);
    let hb = once.hidden_states(&ids(&PROMPT), None, &mut once.make_caches(), None);
    assert!(
        max_abs_diff(&ha, &hb) > 1e-3,
        "the inter-loop norm must matter"
    );
}

#[test]
fn norm_runs_exactly_once_after_every_loop_when_not_skipped() {
    // The reference is an explicit unroll: a two-layer Llama whose
    // `hidden_states` ends in the shared norm, run once per loop on the
    // previous loop's output, then the LM head. A missing norm after the last
    // loop, an extra one at the end, or a missing inter-loop norm all move the
    // result far past the tolerance.
    let _guard = mlx_test_guard();
    let looped = model(base_config());
    let stack = unrolled_llama(1);
    let mut a = LanguageModel::make_caches(&looped);
    let (mut c1, mut c2) = (stack.make_caches(), stack.make_caches());
    let ids = ids(&PROMPT);
    let h1 = stack.hidden_states(&ids, None, &mut c1, None);
    let h2 = stack.hidden_states(&ids, Some(&h1), &mut c2, None);
    let want = stack.logits_from_hidden(&h2);
    let got = LanguageModel::forward(&looped, &ids, &mut a, None);
    assert!(max_abs_diff(&got, &want) < 1e-4, "norm placement differs");
    let hidden = looped.hidden_states(&ids, None, &mut looped.make_caches(), None);
    assert!(max_abs_diff(&hidden, &h2) < 1e-4, "hidden states differ");
}

#[test]
fn one_loop_with_the_norm_every_loop_equals_a_plain_llama_stack() {
    // One loop: the only norm is the final one, whichever flag is set.
    let _guard = mlx_test_guard();
    let llama = unrolled_llama(1);
    let mut want_caches = llama.make_caches();
    let want = Llama3Model::forward(&llama, &ids(&PROMPT), &mut want_caches, None);
    for skip in [false, true] {
        let config = with(base_config(), "num_loops", json!(1));
        let m = model(with(config, "skip_loop_final_norm", json!(skip)));
        let mut caches = LanguageModel::make_caches(&m);
        let got = LanguageModel::forward(&m, &ids(&PROMPT), &mut caches, None);
        assert!(max_abs_diff(&got, &want) < 1e-4, "skip={skip}");
    }
}

// Config.

#[test]
fn an_empty_loss_weight_list_means_num_loops() {
    let args = parse(with(base_config(), "num_loops", json!(3))).unwrap();
    assert_eq!(args.effective_num_loops(), 3);
    let args = parse(with(base_config(), "loop_loss_weights", Value::Null)).unwrap();
    assert_eq!(args.effective_num_loops(), 2);
}

#[test]
fn loss_weights_give_one_loop_per_weight_plus_one() {
    let args = parse(with(base_config(), "loop_loss_weights", json!([0.5]))).unwrap();
    assert_eq!(args.effective_num_loops(), 2);
    let config = with(base_config(), "num_loops", json!(7));
    let args = parse(with(config, "loop_loss_weights", json!([0.2, 0.3]))).unwrap();
    assert_eq!(args.effective_num_loops(), 3);
}

#[test]
fn each_unsupported_flag_is_rejected_by_name() {
    for flag in UNSUPPORTED_FLAGS {
        let err = parse(with(base_config(), flag, json!(true))).unwrap_err();
        assert!(err.contains(flag), "{flag}: {err}");
        for off in [Value::Null, json!(false)] {
            parse(with(base_config(), flag, off)).unwrap();
        }
        let mut absent = base_config();
        absent.as_object_mut().unwrap().remove(flag);
        parse(absent).unwrap();
    }
}

#[test]
fn zero_loops_and_overflowing_cache_counts_are_rejected() {
    let err = parse(with(base_config(), "num_loops", json!(0))).unwrap_err();
    assert!(err.contains("effective_num_loops"), "{err}");
    let err = parse(with(base_config(), "num_loops", json!(u64::MAX))).unwrap_err();
    assert!(err.contains("KV cache limit"), "{err}");
    let err = parse(with(base_config(), "num_loops", json!(1 << 20))).unwrap_err();
    assert!(err.contains("KV cache limit"), "{err}");
}

#[test]
fn zero_layer_configs_are_rejected_whatever_the_loop_count() {
    let zero_layers = || with(base_config(), "num_hidden_layers", json!(0));
    let err = parse(with(zero_layers(), "num_loops", json!(1u64 << 40))).unwrap_err();
    assert!(err.contains("num_hidden_layers is 0"), "{err}");
    let err = parse(with(zero_layers(), "num_loops", json!(1))).unwrap_err();
    assert!(err.contains("num_hidden_layers is 0"), "{err}");
    let weights = json!(vec![1.0; 1 << 20]);
    let err = parse(with(zero_layers(), "loop_loss_weights", weights)).unwrap_err();
    assert!(err.contains("num_hidden_layers is 0"), "{err}");
}

#[test]
fn the_llama_fields_parse_through_the_shared_reader() {
    let args = parse(base_config()).unwrap();
    assert_eq!(args.base.num_hidden_layers, 2);
    assert_eq!(args.base.num_kv_heads(), KV_HEADS as usize);
    assert_eq!(args.base.rope_theta, 70_000_000.0);
}

#[test]
fn sanitize_drops_the_rotary_inverse_frequencies() {
    let _guard = mlx_test_guard();
    let mut w = weights_with(2, |i| i);
    w.insert(
        "model.layers.0.self_attn.rotary_emb.inv_freq".into(),
        filled(&[HEAD_DIM / 2], 9),
    );
    let clean = sanitize_weights(&w);
    assert!(!clean.keys().any(|k| k.contains("inv_freq")));
    assert_eq!(clean.len(), w.len() - 1);
    let args = parse(base_config()).unwrap();
    NanbeigeModel::from_weights(&w, &args).expect("a map with inv_freq loads");
}

// Shared engine contracts.

#[test]
fn nanbeige_shared_batched_decode_harness_contract() {
    let _guard = mlx_test_guard();
    let m = model(base_config());
    crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
        &m,
        &[&[1, 2, 3], &[4, 5]],
        &[6, 7],
        1e-4,
    );
    crate::models::batched_decode_harness::assert_single_row_batch_is_single_sequence_forward(
        &m,
        &[1, 3, 5],
        7,
    );
    crate::models::batched_decode_harness::assert_empty_batch_returns_empty_logits(&m);
}

crate::models::last_row_logits_harness::last_row_case!(
    nanbeige_last_row_logits,
    || model(base_config()),
    embeddings
);

/// A table or head that does not fit the config is a load error (issue #4451).
#[test]
fn a_module_that_does_not_fit_the_config_is_refused() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = parse(base_config()).expect("config parses");
    let weights = || weights_with(2, |i| i);
    let build = |w: &WeightMap| NanbeigeModel::from_weights(w, &args).map(|_| ());
    build(&weights()).expect("the exact shapes load");
    for (name, shape) in [
        ("model.embed_tokens.weight", [VOCAB - 1, HIDDEN]),
        ("lm_head.weight", [VOCAB, HIDDEN / 2]),
    ] {
        let mut weights = weights();
        let zeros = mlxcel_core::zeros(&shape, mlxcel_core::dtype::FLOAT32);
        assert!(weights.insert(name.to_string(), zeros).is_some(), "{name}");
        let err = build(&weights).expect_err(name);
        assert!(err.contains(name), "{err}");
    }
}
