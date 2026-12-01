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

//! Unit tests for the Gear decoder port (issue #2376).
//!
//! **No public Gear checkpoint exists.** Every fixture here is synthetic.

use std::io::Write;
use std::path::Path;

use serde_json::json;

use super::embedding_test_support::{Rng, ids_array, max_abs_diff, mlx_test_guard};
use super::gear::{
    GearActivation, GearAttention, GearConvMixer, GearLayerCache, GearModel, GearRope, ModelArgs,
    load_conv_weight,
};
use super::last_row_logits_harness::last_row_case;
use crate::LoadedModel;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::{GemmaRMSNorm, KVCache};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

// Fixture geometry: hidden 8, two query heads and one KV head of width 4,
// MLP 16, vocabulary 32. Three layers, one of each kind.

const HIDDEN: i32 = 8;
const HEADS: i32 = 2;
const KV_HEADS: i32 = 1;
const HEAD_DIM: i32 = 4;
const KV_DIM: i32 = KV_HEADS * HEAD_DIM;
const INTERMEDIATE: i32 = 16;
const VOCAB: i32 = 32;
const LAYERS: usize = 3;

fn tiny_args_json() -> serde_json::Value {
    json!({
        "model_type": "gear",
        "architectures": ["GearForCausalLM"],
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-5,
        "layer_types": ["conv_mixer", "sliding_attention", "full_attention"],
        "sliding_window": 4,
        "conv_L_cache": 3,
        "attention_bias": true,
        "tie_word_embeddings": true,
        "attn_logit_softcapping": 30.0,
        "final_logit_softcapping": 30.0,
        "hidden_activation": "gelu_pytorch_tanh"
    })
}

fn tiny_args() -> ModelArgs {
    serde_json::from_value(tiny_args_json()).expect("tiny Gear args parse")
}

fn norm_vec(n: i32, value: f32) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_f32(&vec![value; n as usize], &[n])
}

fn fill_attention(rng: &mut Rng, weights: &mut WeightMap, prefix: &str) {
    rng.insert(
        weights,
        &format!("{prefix}.q_proj.weight"),
        &[HIDDEN, HIDDEN],
        0.12,
    );
    rng.insert(weights, &format!("{prefix}.q_proj.bias"), &[HIDDEN], 0.05);
    rng.insert(
        weights,
        &format!("{prefix}.k_proj.weight"),
        &[KV_DIM, HIDDEN],
        0.12,
    );
    rng.insert(weights, &format!("{prefix}.k_proj.bias"), &[KV_DIM], 0.05);
    rng.insert(
        weights,
        &format!("{prefix}.v_proj.weight"),
        &[KV_DIM, HIDDEN],
        0.12,
    );
    rng.insert(weights, &format!("{prefix}.v_proj.bias"), &[KV_DIM], 0.05);
    rng.insert(
        weights,
        &format!("{prefix}.o_proj.weight"),
        &[HIDDEN, HIDDEN],
        0.12,
    );
    rng.insert(weights, &format!("{prefix}.o_proj.bias"), &[HIDDEN], 0.05);
    weights.insert(format!("{prefix}.q_norm.weight"), norm_vec(HEAD_DIM, 0.05));
    weights.insert(format!("{prefix}.k_norm.weight"), norm_vec(HEAD_DIM, 0.05));
}

fn fill_conv_mixer(rng: &mut Rng, weights: &mut WeightMap, prefix: &str, conv_shape: &[i32]) {
    fill_attention(rng, weights, prefix);
    rng.insert(
        weights,
        &format!("{prefix}.key_conv.weight"),
        conv_shape,
        0.2,
    );
    rng.insert(weights, &format!("{prefix}.key_conv.bias"), &[KV_DIM], 0.05);
    rng.insert(
        weights,
        &format!("{prefix}.value_conv.weight"),
        conv_shape,
        0.2,
    );
    rng.insert(
        weights,
        &format!("{prefix}.value_conv.bias"),
        &[KV_DIM],
        0.05,
    );
}

fn fill_layer(rng: &mut Rng, weights: &mut WeightMap, layer: usize) {
    let prefix = format!("model.layers.{layer}");
    for norm in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ] {
        weights.insert(format!("{prefix}.{norm}.weight"), norm_vec(HIDDEN, 0.02));
    }
    rng.insert(
        weights,
        &format!("{prefix}.mlp.gate_proj.weight"),
        &[INTERMEDIATE, HIDDEN],
        0.12,
    );
    rng.insert(
        weights,
        &format!("{prefix}.mlp.up_proj.weight"),
        &[INTERMEDIATE, HIDDEN],
        0.12,
    );
    rng.insert(
        weights,
        &format!("{prefix}.mlp.down_proj.weight"),
        &[HIDDEN, INTERMEDIATE],
        0.12,
    );
    if layer == 0 {
        fill_conv_mixer(
            rng,
            weights,
            &format!("{prefix}.local_mixer"),
            &[KV_DIM, 3, 1],
        );
    } else {
        fill_attention(rng, weights, &format!("{prefix}.self_attn"));
    }
}

fn tiny_weights() -> WeightMap {
    let mut rng = Rng::new(2376);
    let mut weights = WeightMap::new();
    rng.insert(
        &mut weights,
        "model.embed_tokens.weight",
        &[VOCAB, HIDDEN],
        0.3,
    );
    weights.insert("model.norm.weight".to_string(), norm_vec(HIDDEN, 0.05));
    for layer in 0..LAYERS {
        fill_layer(&mut rng, &mut weights, layer);
    }
    weights
}

pub(crate) fn tiny_model() -> GearModel {
    GearModel::from_weights(&tiny_weights(), &tiny_args()).expect("tiny Gear model builds")
}

fn assert_finite(values: &MlxArray) {
    let finite = mlxcel_core::isfinite(values);
    let all = mlxcel_core::all_all(&finite);
    mlxcel_core::eval(&all);
    assert!(
        mlxcel_core::item_bool(&all),
        "logits contain non-finite values"
    );
}

fn assert_close(actual: &MlxArray, expected: &MlxArray, tol: f64, what: &str) {
    mlxcel_core::eval(actual);
    mlxcel_core::eval(expected);
    let close = mlxcel_core::allclose(actual, expected, tol, tol);
    mlxcel_core::eval(&close);
    assert!(mlxcel_core::item_bool(&close), "{what} differs");
}

fn assert_arrays_differ(a: &MlxArray, b: &MlxArray, tolerance: f32, what: &str) {
    let difference = mlxcel_core::abs(&mlxcel_core::subtract(a, b));
    let maximum = mlxcel_core::max_all(&difference);
    mlxcel_core::eval(&maximum);
    let error = mlxcel_core::item_f32(&maximum);
    assert!(error > tolerance, "{what} should differ, max diff {error}");
}

// Shared reference helpers, written with plain core ops.

fn reference_expand_kv(
    x: &MlxArray,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let (b, l) = (shape[0], shape[1]);
    let groups = num_heads / num_kv_heads;
    if groups == 1 {
        return mlxcel_core::copy(x);
    }
    let x = mlxcel_core::reshape(x, &[b, l, num_kv_heads, 1, head_dim]);
    let x = mlxcel_core::broadcast_to(&x, &[b, l, num_kv_heads, groups, head_dim]);
    mlxcel_core::reshape(&x, &[b, l, num_heads * head_dim])
}

fn reference_depthwise_conv(
    x: &MlxArray,
    weight: &MlxArray,
    bias: Option<&MlxArray>,
    channels: i32,
    l_cache: i32,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let b = shape[0];
    let n_keep = l_cache - 1;
    let padded = if n_keep > 0 {
        let zeros = mlxcel_core::zeros(&[b, n_keep, channels], mlxcel_core::array_dtype(x));
        mlxcel_core::concatenate(&zeros, x, 1)
    } else {
        mlxcel_core::copy(x)
    };
    let conv = mlxcel_core::conv1d(&padded, weight, 1, 0, 1, channels);
    match bias {
        Some(bias) => {
            let bias = mlxcel_core::reshape(bias, &[1, 1, -1]);
            mlxcel_core::add(&conv, &bias)
        }
        None => conv,
    }
}

fn reference_softcap_attention(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    softcap: f32,
    mask: &MlxArray,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(q);
    let (b, l) = (shape[0], shape[2]);
    let k = reference_expand_4d(k, num_heads, num_kv_heads, head_dim);
    let v = reference_expand_4d(v, num_heads, num_kv_heads, head_dim);

    let q_scaled = mlxcel_core::multiply_scalar(q, scale);
    let k_t = mlxcel_core::transpose_axes(&k, &[0, 1, 3, 2]);
    let scores = mlxcel_core::matmul(&q_scaled, &k_t);
    let capped = mlxcel_core::multiply_scalar(
        &mlxcel_core::tanh(&mlxcel_core::multiply_scalar(&scores, 1.0 / softcap)),
        softcap,
    );
    let masked = mlxcel_core::add(&capped, mask);
    let probs = mlxcel_core::softmax_precise(&masked, -1);
    let out = mlxcel_core::matmul(&probs, &v);
    let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]);
    mlxcel_core::reshape(&out, &[b, l, num_heads * head_dim])
}

fn reference_expand_4d(
    x: &MlxArray,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let (b, l) = (shape[0], shape[2]);
    let groups = num_heads / num_kv_heads;
    if groups == 1 {
        return mlxcel_core::copy(x);
    }
    let x = mlxcel_core::reshape(x, &[b, num_kv_heads, 1, l, head_dim]);
    let x = mlxcel_core::broadcast_to(&x, &[b, num_kv_heads, groups, l, head_dim]);
    mlxcel_core::reshape(&x, &[b, num_heads, l, head_dim])
}

// On-disk checkpoint writer for the real-loader test.

fn write_safetensors_f32(path: &Path, tensors: &[(String, Vec<i64>)]) {
    let mut data: Vec<u8> = Vec::new();
    let mut header = serde_json::Map::new();
    for (index, (name, shape)) in tensors.iter().enumerate() {
        let start = data.len();
        let count: i64 = shape.iter().product();
        for i in 0..count {
            let seed = (i as u64)
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add((index as u64).wrapping_mul(1_442_695_040_888_963_407));
            let unit = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            data.extend_from_slice(&((unit * 2.0 - 1.0) * 0.2).to_le_bytes());
        }
        header.insert(
            name.clone(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut header = serde_json::to_string(&header).expect("serialize header");
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut file = std::fs::File::create(path).expect("create safetensors");
    file.write_all(&(header.len() as u64).to_le_bytes())
        .expect("write header length");
    file.write_all(header.as_bytes()).expect("write header");
    file.write_all(&data).expect("write tensor data");
}

fn checkpoint_tensors() -> Vec<(String, Vec<i64>)> {
    let mut tensors: Vec<(String, Vec<i64>)> = vec![
        (
            "model.embed_tokens.weight".to_string(),
            vec![VOCAB as i64, HIDDEN as i64],
        ),
        ("model.norm.weight".to_string(), vec![HIDDEN as i64]),
        // The reference `sanitize` drops these; the loader must ignore them.
        (
            "model.rotary_emb.inv_freq".to_string(),
            vec![(HEAD_DIM / 2) as i64],
        ),
        ("model.embed_scale".to_string(), vec![1]),
        // Tied embeddings: the reference drops a stored `lm_head`.
        (
            "lm_head.weight".to_string(),
            vec![VOCAB as i64, HIDDEN as i64],
        ),
    ];
    for layer in 0..LAYERS {
        let prefix = format!("model.layers.{layer}");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            tensors.push((format!("{prefix}.{norm}.weight"), vec![HIDDEN as i64]));
        }
        tensors.push((
            format!("{prefix}.mlp.gate_proj.weight"),
            vec![INTERMEDIATE as i64, HIDDEN as i64],
        ));
        tensors.push((
            format!("{prefix}.mlp.up_proj.weight"),
            vec![INTERMEDIATE as i64, HIDDEN as i64],
        ));
        tensors.push((
            format!("{prefix}.mlp.down_proj.weight"),
            vec![HIDDEN as i64, INTERMEDIATE as i64],
        ));
        let mixer = if layer == 0 {
            format!("{prefix}.local_mixer")
        } else {
            format!("{prefix}.self_attn")
        };
        for (name, shape) in [
            ("q_proj.weight", vec![HIDDEN as i64, HIDDEN as i64]),
            ("q_proj.bias", vec![HIDDEN as i64]),
            ("k_proj.weight", vec![KV_DIM as i64, HIDDEN as i64]),
            ("k_proj.bias", vec![KV_DIM as i64]),
            ("v_proj.weight", vec![KV_DIM as i64, HIDDEN as i64]),
            ("v_proj.bias", vec![KV_DIM as i64]),
            ("o_proj.weight", vec![HIDDEN as i64, HIDDEN as i64]),
            ("o_proj.bias", vec![HIDDEN as i64]),
            ("q_norm.weight", vec![HEAD_DIM as i64]),
            ("k_norm.weight", vec![HEAD_DIM as i64]),
        ] {
            tensors.push((format!("{mixer}.{name}"), shape));
        }
        if layer == 0 {
            for (name, shape) in [
                ("key_conv.weight", vec![KV_DIM as i64, 3, 1]),
                ("key_conv.bias", vec![KV_DIM as i64]),
                ("value_conv.weight", vec![KV_DIM as i64, 3, 1]),
                ("value_conv.bias", vec![KV_DIM as i64]),
            ] {
                tensors.push((format!("{mixer}.{name}"), shape));
            }
        }
    }
    tensors
}

fn write_tiny_checkpoint(dir: &Path) {
    std::fs::create_dir_all(dir).expect("create model dir");
    std::fs::write(dir.join("config.json"), tiny_args_json().to_string()).expect("write config");
    crate::lora::test_support::write_tiny_tokenizer(dir);
    write_safetensors_f32(&dir.join("model.safetensors"), &checkpoint_tensors());
}

// Tests.

#[test]
fn loads_through_the_real_loader_and_generates() {
    let _guard = mlx_test_guard();
    let dir = crate::lora::test_support::temp_dir("gear_loader");
    write_tiny_checkpoint(&dir);

    let (loaded, _tokenizer) = crate::load_model(&dir).expect("Gear loads through load_model");
    let LoadedModel::Gear(model) = &loaded else {
        panic!("a gear checkpoint must load as LoadedModel::Gear");
    };

    // A prefill longer than `sliding_window` exercises the rotating caches.
    let tokens: Vec<i32> = (0..12).map(|i| (i * 5 + 1) % VOCAB).collect();
    let mut caches = LanguageModel::make_caches(model);
    let mut logits = model.forward(
        &ids_array(&tokens, 1, tokens.len() as i32),
        &mut caches,
        None,
    );
    mlxcel_core::eval(&logits);
    assert_eq!(
        mlxcel_core::array_shape(&logits),
        vec![1, tokens.len() as i32, VOCAB]
    );
    assert_finite(&logits);

    // Three greedy steps, feeding the argmax back through the model.
    for _ in 0..3 {
        let rows = mlxcel_core::array_shape(&logits)[1] as usize;
        let last = mlxcel_core::generate::logits_at_position(&logits, rows - 1);
        let next = mlxcel_core::argmax(&last, -1, true);
        mlxcel_core::eval(&next);
        let id = mlxcel_core::item_i32(&next);
        assert!(
            (0..VOCAB).contains(&id),
            "argmax outside the vocabulary: {id}"
        );
        logits = model.forward(&ids_array(&[id], 1, 1), &mut caches, None);
        mlxcel_core::eval(&logits);
        assert_eq!(mlxcel_core::array_shape(&logits), vec![1, 1, VOCAB]);
        assert_finite(&logits);
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn conv_mixer_matches_gated_convolution_reference() {
    let _guard = mlx_test_guard();
    let args = tiny_args();
    let weights = tiny_weights();
    let prefix = "model.layers.0.local_mixer";
    let mixer = GearConvMixer::from_weights(&weights, &args, prefix).expect("conv mixer builds");

    let mut rng = Rng::new(99);
    let x = rng.tensor(&[1, 5, HIDDEN], 0.5);

    let (query, key, value) = mixer.project_qkv(&x);
    let key = reference_depthwise_conv(
        &key,
        &mixer.key_conv_weight,
        mixer.key_conv_bias.as_deref(),
        mixer.kv_dim,
        mixer.l_cache,
    );
    let value = reference_depthwise_conv(
        &value,
        &mixer.value_conv_weight,
        mixer.value_conv_bias.as_deref(),
        mixer.kv_dim,
        mixer.l_cache,
    );
    let key = reference_expand_kv(&key, mixer.num_heads, mixer.num_kv_heads, mixer.head_dim);
    let value = reference_expand_kv(&value, mixer.num_heads, mixer.num_kv_heads, mixer.head_dim);
    let gate = mlxcel_core::sigmoid(&mlxcel_core::multiply(&query, &key));
    let expected = mixer.o_proj.forward(&mlxcel_core::multiply(&gate, &value));

    let mut key_state = None;
    let mut value_state = None;
    let actual = mixer.forward(&x, &mut key_state, &mut value_state);
    assert_close(&actual, &expected, 1e-5, "conv mixer output");

    assert!(key_state.is_some(), "the conv key tail must be cached");
    assert!(value_state.is_some(), "the conv value tail must be cached");
}

#[test]
fn unit_kernel_conv_mixer_needs_no_pad_or_state() {
    let _guard = mlx_test_guard();
    // `conv_L_cache == 1` keeps `n_keep == 0`: no left pad, no carried tail,
    // and the mixer must not form a zero-length concat or cache a state.
    let mut args = tiny_args();
    args.conv_l_cache = 1;
    let prefix = "model.layers.0.local_mixer";
    let mut rng = Rng::new(31);
    let mut weights = WeightMap::new();
    fill_conv_mixer(&mut rng, &mut weights, prefix, &[KV_DIM, 1, 1]);
    let mixer =
        GearConvMixer::from_weights(&weights, &args, prefix).expect("unit-kernel mixer builds");
    assert_eq!(mixer.l_cache, 1);

    let mut key_state = None;
    let mut value_state = None;
    for step in 0..2 {
        let x = rng.tensor(&[1, 4, HIDDEN], 0.5);
        let (query, key, value) = mixer.project_qkv(&x);
        let key = reference_depthwise_conv(
            &key,
            &mixer.key_conv_weight,
            mixer.key_conv_bias.as_deref(),
            mixer.kv_dim,
            mixer.l_cache,
        );
        let value = reference_depthwise_conv(
            &value,
            &mixer.value_conv_weight,
            mixer.value_conv_bias.as_deref(),
            mixer.kv_dim,
            mixer.l_cache,
        );
        let key = reference_expand_kv(&key, mixer.num_heads, mixer.num_kv_heads, mixer.head_dim);
        let value =
            reference_expand_kv(&value, mixer.num_heads, mixer.num_kv_heads, mixer.head_dim);
        let gate = mlxcel_core::sigmoid(&mlxcel_core::multiply(&query, &key));
        let expected = mixer.o_proj.forward(&mlxcel_core::multiply(&gate, &value));

        let actual = mixer.forward(&x, &mut key_state, &mut value_state);
        assert_close(&actual, &expected, 1e-5, "unit-kernel conv mixer output");
        assert!(
            key_state.is_none() && value_state.is_none(),
            "conv_L_cache 1 must not cache a state at step {step}"
        );
    }
}

#[test]
fn chunked_prefill_matches_one_shot_and_carries_conv_state() {
    let _guard = mlx_test_guard();
    let tokens: Vec<i32> = (0..11).map(|i| (i * 3 + 1) % VOCAB).collect();

    let one_shot = tiny_model();
    let mut one_caches = LanguageModel::make_caches(&one_shot);
    let full = one_shot.forward(
        &ids_array(&tokens, 1, tokens.len() as i32),
        &mut one_caches,
        None,
    );
    mlxcel_core::eval(&full);
    let one_conv = one_shot.conv_state_values();

    let chunked = tiny_model();
    let mut chunk_caches = LanguageModel::make_caches(&chunked);
    let split = 5;
    let head = chunked.forward(
        &ids_array(&tokens[..split], 1, split as i32),
        &mut chunk_caches,
        None,
    );
    mlxcel_core::eval(&head);
    let tail = chunked.forward(
        &ids_array(&tokens[split..], 1, (tokens.len() - split) as i32),
        &mut chunk_caches,
        None,
    );
    mlxcel_core::eval(&tail);
    let chunked_conv = chunked.conv_state_values();

    let one_last = mlxcel_core::generate::logits_at_position(&full, tokens.len() - 1);
    let chunked_last = mlxcel_core::generate::logits_at_position(&tail, tokens.len() - split - 1);
    assert_close(&chunked_last, &one_last, 1e-5, "last-position logits");

    assert_eq!(one_conv.len(), chunked_conv.len());
    for (index, (one, chunked)) in one_conv.iter().zip(chunked_conv.iter()).enumerate() {
        match (one, chunked) {
            (None, None) => {}
            (Some((one_key, one_value)), Some((chunked_key, chunked_value))) => {
                assert!(
                    max_abs_diff(one_key, chunked_key) <= 1e-5,
                    "conv key tail differs at layer {index}"
                );
                assert!(
                    max_abs_diff(one_value, chunked_value) <= 1e-5,
                    "conv value tail differs at layer {index}"
                );
            }
            _ => panic!("conv state presence differs at layer {index}"),
        }
    }

    // One more decode step on both paths must agree too: it reads the tails.
    let next = ids_array(&[7], 1, 1);
    let one_next = one_shot.forward(&next, &mut one_caches, None);
    let chunked_next = chunked.forward(&next, &mut chunk_caches, None);
    assert_close(&one_next, &chunked_next, 1e-5, "post-chunk decode step");
}

#[test]
fn hf_conv_weights_are_transposed_to_mlx_layout() {
    let _guard = mlx_test_guard();
    let name = "model.layers.0.local_mixer.key_conv.weight";
    let mut rng = Rng::new(7);

    // HF `[channels, 1, taps]` -> MLX `[channels, taps, 1]`.
    let hf = rng.tensor(&[KV_DIM, 1, 3], 0.3);
    let mut hf_map = WeightMap::new();
    hf_map.insert(name.to_string(), mlxcel_core::copy(&hf));
    let sanitized = load_conv_weight(&hf_map, name).expect("transpose HF conv weight");
    assert_eq!(mlxcel_core::array_shape(&sanitized), vec![KV_DIM, 3, 1]);
    let expected = mlxcel_core::transpose_axes(&hf, &[0, 2, 1]);
    assert_close(&sanitized, &expected, 0.0, "transposed conv weight");

    // An already-MLX `[channels, taps, 1]` tensor is untouched.
    let mlx = rng.tensor(&[KV_DIM, 3, 1], 0.3);
    let mut mlx_map = WeightMap::new();
    mlx_map.insert(name.to_string(), mlxcel_core::copy(&mlx));
    let kept = load_conv_weight(&mlx_map, name).expect("keep MLX conv weight");
    assert_eq!(mlxcel_core::array_shape(&kept), vec![KV_DIM, 3, 1]);
    assert_close(&kept, &mlx, 0.0, "already-MLX conv weight");
}

#[test]
fn gemma_rms_norm_applies_one_plus_weight() {
    let _guard = mlx_test_guard();
    let values = [0.3_f32, -0.2, 0.1, 0.4, 0.0, 0.5, -0.5, 0.2];
    let weight = mlxcel_core::from_slice_f32(&values, &[HIDDEN]);
    let eps = 1e-5;
    let norm = GemmaRMSNorm::new(mlxcel_core::copy(&weight), eps);

    let x_values: Vec<f32> = (0..16).map(|i| (i as f32 * 0.17) - 1.2).collect();
    let x = mlxcel_core::from_slice_f32(&x_values, &[2, HIDDEN]);
    let actual = norm.forward(&x);

    let ones = mlxcel_core::ones(&[HIDDEN], mlxcel_core::dtype::FLOAT32);
    let adjusted = mlxcel_core::add(&ones, &weight);
    let mean_square = mlxcel_core::mean_axis(&mlxcel_core::multiply(&x, &x), -1, true);
    let eps_array = mlxcel_core::full_f32(&[1], eps, mlxcel_core::dtype::FLOAT32);
    let denom = mlxcel_core::sqrt(&mlxcel_core::add(&mean_square, &eps_array));
    let normalized = mlxcel_core::divide(&x, &denom);
    let expected = mlxcel_core::multiply(&normalized, &adjusted);
    assert_close(&actual, &expected, 1e-5, "(1 + weight) RMS norm");

    // A zero weight reduces to plain RMS norm semantics.
    let zero_weight = mlxcel_core::zeros(&[HIDDEN], mlxcel_core::dtype::FLOAT32);
    let plain_norm = GemmaRMSNorm::new(zero_weight, eps);
    let plain = plain_norm.forward(&x);
    let reference = mlxcel_core::rms_norm(&x, &ones, eps);
    assert_close(&plain, &reference, 1e-5, "zero-weight RMS norm");
}

#[test]
fn softcapped_attention_matches_a_plain_ops_reference() {
    let _guard = mlx_test_guard();
    let prefix = "model.layers.2.self_attn";
    let weights = tiny_weights();
    let cap = 1.0;

    let mut capped_args = tiny_args();
    capped_args.attn_logit_softcapping = Some(cap);
    let capped = GearAttention::from_weights(
        &weights,
        &capped_args,
        prefix,
        0,
        GearRope::new(
            super::rope_utils::RopeScalingKind::Default,
            HEAD_DIM,
            10_000.0,
        ),
    )
    .expect("capped attention builds");

    let mut rng = Rng::new(1234);
    let x = rng.tensor(&[1, 3, HIDDEN], 1.5);
    let mask = mlxcel_core::utils::create_causal_mask(3, 0);

    let (q, k, v) = capped.project_and_rope(&x, 0);
    let reference = reference_softcap_attention(
        &q,
        &k,
        &v,
        capped.scale,
        cap,
        &mask,
        capped.num_heads,
        capped.num_kv_heads,
        capped.head_dim,
    );
    let expected = capped.o_proj.forward(&reference);

    let mut cache = GearLayerCache::Full(KVCache::new());
    let actual = capped.forward(&x, &mut cache, Some(&mask));
    assert_close(&actual, &expected, 1e-4, "softcapped attention output");

    // The uncapped path must differ, which proves the cap is actually applied.
    let mut plain_args = tiny_args();
    plain_args.attn_logit_softcapping = None;
    let uncapped = GearAttention::from_weights(
        &weights,
        &plain_args,
        prefix,
        0,
        GearRope::new(
            super::rope_utils::RopeScalingKind::Default,
            HEAD_DIM,
            10_000.0,
        ),
    )
    .expect("uncapped attention builds");
    let mut plain_cache = GearLayerCache::Full(KVCache::new());
    let plain = uncapped.forward(&x, &mut plain_cache, Some(&mask));
    assert_arrays_differ(&actual, &plain, 1e-4, "softcapped vs uncapped attention");
}

#[test]
fn layer_rope_bases_follow_the_reference_split() {
    let _guard = mlx_test_guard();
    // Distinct values, so swapping the two config fields cannot pass.
    let mut config = tiny_args_json();
    config["rope_theta"] = json!(500_000.0);
    config["rope_local_base_freq"] = json!(10_000.0);
    let args: ModelArgs = serde_json::from_value(config).expect("tiny Gear args parse");
    let model = GearModel::from_weights(&tiny_weights(), &args).expect("tiny Gear model builds");

    let bases = model.layer_rope_bases();
    assert_eq!(bases.len(), LAYERS);
    // Layer 0 is the conv_mixer: no rotation at all.
    assert_eq!(bases[0], None, "the conv mixer must not carry a RoPE base");
    // Layer 1 is sliding_attention: the checkpoint's local base, deliberately
    // not the operator-overridable `rope_theta`.
    assert_eq!(
        bases[1],
        Some(args.rope_local_base_freq),
        "a sliding layer must rotate at rope_local_base_freq"
    );
    // Layer 2 is full_attention: `rope_theta` after any `--rope-freq-base` /
    // `--rope-scaling` override, through the same seam every family on the
    // shared RoPE path uses.
    assert_eq!(
        bases[2],
        Some(crate::models::rope_overrides::resolve_base(args.rope_theta)),
        "a full layer must rotate at the resolved rope_theta"
    );
    assert_ne!(
        bases[1], bases[2],
        "the fixture must distinguish the two configured bases"
    );
}

#[test]
fn validates_layer_configuration_at_load() {
    let weights = tiny_weights();

    let check = |label: &str, mutate: &dyn Fn(&mut serde_json::Value)| {
        let mut config = tiny_args_json();
        mutate(&mut config);
        let args: ModelArgs =
            serde_json::from_value(config).unwrap_or_else(|err| panic!("{label}: {err}"));
        assert!(
            GearModel::from_weights(&weights, &args).is_err(),
            "{label} must be a load error"
        );
    };

    check("wrong layer_types length", &|config| {
        config["layer_types"] = json!(["full_attention", "conv_mixer"]);
    });
    check("unknown layer type", &|config| {
        config["layer_types"] = json!(["full_attention", "sparse_attention", "conv_mixer"]);
    });
    check("bidirectional attention", &|config| {
        config["use_bidirectional_attention"] = json!(true);
    });
    check("non-positive sliding window", &|config| {
        config["sliding_window"] = json!(0);
    });
    check("indivisible KV heads", &|config| {
        config["num_key_value_heads"] = json!(3);
    });

    // The default layer_types list is all full attention and is valid.
    let mut defaults = tiny_args_json();
    defaults.as_object_mut().unwrap().remove("layer_types");
    let args: ModelArgs = serde_json::from_value(defaults).unwrap();
    assert_eq!(
        args.resolved_layer_types().unwrap(),
        vec!["full_attention".to_string(); LAYERS]
    );
    assert!(GearModel::from_weights(&tiny_full_weights(), &args).is_ok());
}

#[test]
fn stacks_without_a_layer_kind_skip_that_mask() {
    let _guard = mlx_test_guard();
    let tokens: Vec<i32> = (0..6).map(|i| (i + 1) % VOCAB).collect();
    let ids = ids_array(&tokens, 1, tokens.len() as i32);

    // All full attention: no sliding layer exists, so a prefill longer than one
    // token must skip the sliding mask instead of indexing a missing cache.
    let mut full_config = tiny_args_json();
    full_config.as_object_mut().unwrap().remove("layer_types");
    let full_args: ModelArgs = serde_json::from_value(full_config).expect("all-full args parse");
    let full_model =
        GearModel::from_weights(&tiny_full_weights(), &full_args).expect("all-full model builds");
    let mut full_caches = LanguageModel::make_caches(&full_model);
    let full_logits = full_model.forward(&ids, &mut full_caches, None);
    mlxcel_core::eval(&full_logits);
    assert_eq!(
        mlxcel_core::array_shape(&full_logits),
        vec![1, tokens.len() as i32, VOCAB]
    );
    assert_finite(&full_logits);

    // All conv_mixer: neither attention kind exists, so both masks are skipped
    // and every layer runs the conv path with `None`.
    let mut conv_config = tiny_args_json();
    conv_config["layer_types"] = json!(vec!["conv_mixer"; LAYERS]);
    let conv_args: ModelArgs = serde_json::from_value(conv_config).expect("all-conv args parse");
    let conv_model = GearModel::from_weights(&tiny_all_conv_weights(), &conv_args)
        .expect("all-conv model builds");
    let mut conv_caches = LanguageModel::make_caches(&conv_model);
    let conv_logits = conv_model.forward(&ids, &mut conv_caches, None);
    mlxcel_core::eval(&conv_logits);
    assert_eq!(
        mlxcel_core::array_shape(&conv_logits),
        vec![1, tokens.len() as i32, VOCAB]
    );
    assert_finite(&conv_logits);
}

/// Weights for an all-full-attention model (the default `layer_types`).
fn tiny_full_weights() -> WeightMap {
    let mut rng = Rng::new(4242);
    let mut weights = WeightMap::new();
    rng.insert(
        &mut weights,
        "model.embed_tokens.weight",
        &[VOCAB, HIDDEN],
        0.3,
    );
    weights.insert("model.norm.weight".to_string(), norm_vec(HIDDEN, 0.05));
    for layer in 0..LAYERS {
        let prefix = format!("model.layers.{layer}");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            weights.insert(format!("{prefix}.{norm}.weight"), norm_vec(HIDDEN, 0.02));
        }
        rng.insert(
            &mut weights,
            &format!("{prefix}.mlp.gate_proj.weight"),
            &[INTERMEDIATE, HIDDEN],
            0.12,
        );
        rng.insert(
            &mut weights,
            &format!("{prefix}.mlp.up_proj.weight"),
            &[INTERMEDIATE, HIDDEN],
            0.12,
        );
        rng.insert(
            &mut weights,
            &format!("{prefix}.mlp.down_proj.weight"),
            &[HIDDEN, INTERMEDIATE],
            0.12,
        );
        fill_attention(&mut rng, &mut weights, &format!("{prefix}.self_attn"));
    }
    weights
}

/// Weights for a stack where every layer is a `conv_mixer`.
fn tiny_all_conv_weights() -> WeightMap {
    let mut rng = Rng::new(9091);
    let mut weights = WeightMap::new();
    rng.insert(
        &mut weights,
        "model.embed_tokens.weight",
        &[VOCAB, HIDDEN],
        0.3,
    );
    weights.insert("model.norm.weight".to_string(), norm_vec(HIDDEN, 0.05));
    for layer in 0..LAYERS {
        let prefix = format!("model.layers.{layer}");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            weights.insert(format!("{prefix}.{norm}.weight"), norm_vec(HIDDEN, 0.02));
        }
        rng.insert(
            &mut weights,
            &format!("{prefix}.mlp.gate_proj.weight"),
            &[INTERMEDIATE, HIDDEN],
            0.12,
        );
        rng.insert(
            &mut weights,
            &format!("{prefix}.mlp.up_proj.weight"),
            &[INTERMEDIATE, HIDDEN],
            0.12,
        );
        rng.insert(
            &mut weights,
            &format!("{prefix}.mlp.down_proj.weight"),
            &[HIDDEN, INTERMEDIATE],
            0.12,
        );
        fill_conv_mixer(
            &mut rng,
            &mut weights,
            &format!("{prefix}.local_mixer"),
            &[KV_DIM, 3, 1],
        );
    }
    weights
}

#[test]
fn activation_names_resolve_to_the_reference_functions() {
    assert_eq!(
        GearActivation::resolve("gelu_pytorch_tanh").unwrap(),
        GearActivation::TanhGelu
    );
    assert_eq!(
        GearActivation::resolve("gelu_new").unwrap(),
        GearActivation::TanhGelu
    );
    assert_eq!(
        GearActivation::resolve("gelu").unwrap(),
        GearActivation::ErfGelu
    );
    assert_eq!(
        GearActivation::resolve("silu").unwrap(),
        GearActivation::Silu
    );
    assert!(GearActivation::resolve("relu").is_err());
}

#[test]
fn conv_state_values_reads_the_fallback_tails() {
    let _guard = mlx_test_guard();
    let model = tiny_model();
    let mut caches = LanguageModel::make_caches(&model);
    let tokens: Vec<i32> = (0..6).map(|i| (i + 1) % VOCAB).collect();
    let logits = model.forward(
        &ids_array(&tokens, 1, tokens.len() as i32),
        &mut caches,
        None,
    );
    mlxcel_core::eval(&logits);

    let states = model.conv_state_values();
    let conv_layers = states.iter().filter(|state| state.is_some()).count();
    assert_eq!(
        conv_layers, 1,
        "the fixture has exactly one conv_mixer layer"
    );
    let (key, value) = states
        .into_iter()
        .flatten()
        .next()
        .expect("conv tails present");
    // `[1, conv_L_cache - 1 = 2, kv_dim = 4]`.
    assert_eq!(key.len(), 2 * KV_DIM as usize);
    assert_eq!(value.len(), 2 * KV_DIM as usize);
}

last_row_case!(gear_last_row_logits, tiny_model, embeddings);

// Hostile `config.json` and checkpoint-shape guards. `config.json` and the
// tensor shapes both arrive with a downloaded repository, and a throw inside
// MLX at the first forward is an uncatchable abort rather than a load error.

fn reject(args: &ModelArgs, expected: &str) {
    let err = match args.validate() {
        Ok(()) => panic!("hostile config was accepted: {args:?}"),
        Err(err) => err,
    };
    assert!(err.contains(expected), "unhelpful error: {err}");
}

#[test]
fn config_validation_rejects_hostile_scalars() {
    let check = |label: &str, mutate: &dyn Fn(&mut serde_json::Value), expected: &str| {
        let mut config = tiny_args_json();
        mutate(&mut config);
        let args: ModelArgs =
            serde_json::from_value(config).unwrap_or_else(|err| panic!("{label}: {err}"));
        let err = match args.validate() {
            Ok(()) => panic!("{label} must be a load error"),
            Err(err) => err,
        };
        assert!(err.contains(expected), "{label}: unhelpful error: {err}");
    };

    check(
        "zero layers",
        &|c| c["num_hidden_layers"] = json!(0),
        "num_hidden_layers",
    );
    check(
        "huge layer count",
        &|c| c["num_hidden_layers"] = json!(1025),
        "num_hidden_layers",
    );
    check(
        "zero hidden",
        &|c| c["hidden_size"] = json!(0),
        "hidden_size",
    );
    check(
        "huge hidden",
        &|c| c["hidden_size"] = json!(65_537),
        "hidden_size",
    );
    check(
        "zero intermediate",
        &|c| c["intermediate_size"] = json!(0),
        "intermediate_size",
    );
    check("zero vocab", &|c| c["vocab_size"] = json!(0), "vocab_size");
    check(
        "zero max positions",
        &|c| c["max_position_embeddings"] = json!(0),
        "max_position_embeddings",
    );
    check(
        "zero heads",
        &|c| c["num_attention_heads"] = json!(0),
        "num_attention_heads",
    );
    check("zero head_dim", &|c| c["head_dim"] = json!(0), "head_dim");
    check("odd head_dim", &|c| c["head_dim"] = json!(5), "head_dim");
    check(
        "zero kv heads",
        &|c| c["num_key_value_heads"] = json!(0),
        "num_key_value_heads",
    );
    check(
        "indivisible kv heads",
        &|c| c["num_key_value_heads"] = json!(3),
        "num_key_value_heads",
    );
    check(
        "zero conv kernel",
        &|c| c["conv_L_cache"] = json!(0),
        "conv_L_cache",
    );
    check(
        "conv kernel past i32",
        &|c| c["conv_L_cache"] = json!(4_000_000_000_u64),
        "conv_L_cache",
    );
    check(
        "zero sliding window",
        &|c| c["sliding_window"] = json!(0),
        "sliding_window",
    );
    check(
        "negative sliding window",
        &|c| c["sliding_window"] = json!(-4),
        "sliding_window",
    );

    // Values JSON cannot spell, and the ones serde casts to infinity.
    let mut args = tiny_args();
    for eps in [0.0_f32, -1e-5, f32::INFINITY, f32::NAN] {
        args.rms_norm_eps = eps;
        reject(&args, "rms_norm_eps");
    }
    args = tiny_args();
    for scalar in [0.0_f32, -4.0, f32::INFINITY, f32::NAN] {
        args.query_pre_attn_scalar = Some(scalar);
        reject(&args, "query_pre_attn_scalar");
    }
    args = tiny_args();
    for base in [0.0_f32, -1.0, f32::INFINITY, f32::NAN] {
        args.rope_theta = base;
        reject(&args, "rope_theta");
    }
    args = tiny_args();
    for base in [0.0_f32, -1.0, f32::NAN] {
        args.rope_local_base_freq = base;
        reject(&args, "rope_local_base_freq");
    }
    args = tiny_args();
    for cap in [-1.0_f32, f32::INFINITY, f32::NAN] {
        args.attn_logit_softcapping = Some(cap);
        reject(&args, "attn_logit_softcapping");
        args.attn_logit_softcapping = None;
        args.final_logit_softcapping = Some(cap);
        reject(&args, "final_logit_softcapping");
        args.final_logit_softcapping = Some(30.0);
    }

    // Positive controls: the fixture and ordinary values stay accepted, and an
    // unused `sliding_window` may be zero when no sliding layer exists.
    assert!(tiny_args().validate().is_ok());
    let mut ordinary = tiny_args();
    ordinary.rms_norm_eps = 1e-6;
    ordinary.query_pre_attn_scalar = Some(256.0);
    ordinary.rope_theta = 1_000_000.0;
    assert!(ordinary.validate().is_ok());
    let mut defaults = tiny_args();
    defaults.layer_types = None;
    defaults.sliding_window = 0;
    assert!(
        defaults.validate().is_ok(),
        "an unused sliding_window may be zero"
    );
}

#[test]
fn from_weights_rejects_hostile_checkpoint_shapes() {
    let _guard = mlx_test_guard();
    let expect_err =
        |label: &str, weights: &WeightMap, args: &ModelArgs| match GearModel::from_weights(
            weights, args,
        ) {
            Ok(_) => panic!("{label} must be a load error"),
            Err(err) => err,
        };

    // `conv_L_cache` no longer matches the tap count the checkpoint ships.
    let mut args = tiny_args();
    args.conv_l_cache = 4;
    let err = expect_err("conv_L_cache 4 vs a 3-tap kernel", &tiny_weights(), &args);
    assert!(err.contains("key_conv.weight"), "{err}");

    let mut rng = Rng::new(11);

    // The kernel taps match but the channel count (kv_dim) does not.
    let mut weights = tiny_weights();
    rng.insert(
        &mut weights,
        "model.layers.0.local_mixer.key_conv.weight",
        &[KV_DIM + 1, 3, 1],
        0.2,
    );
    let err = expect_err("conv channels vs kv_dim", &weights, &tiny_args());
    assert!(err.contains("key_conv.weight"), "{err}");

    // A conv bias whose length disagrees with the channel count.
    let mut weights = tiny_weights();
    rng.insert(
        &mut weights,
        "model.layers.0.local_mixer.value_conv.bias",
        &[KV_DIM - 1],
        0.2,
    );
    let err = expect_err("conv bias length", &weights, &tiny_args());
    assert!(err.contains("value_conv.bias"), "{err}");

    // A projection whose input width disagrees with `hidden_size`.
    let mut weights = tiny_weights();
    rng.insert(
        &mut weights,
        "model.layers.2.self_attn.o_proj.weight",
        &[HIDDEN, HIDDEN + 4],
        0.2,
    );
    let err = expect_err("projection input width", &weights, &tiny_args());
    assert!(err.contains("o_proj.weight"), "{err}");

    // A projection whose output width disagrees with the head geometry.
    let mut weights = tiny_weights();
    rng.insert(
        &mut weights,
        "model.layers.1.self_attn.q_proj.weight",
        &[HIDDEN + 4, HIDDEN],
        0.2,
    );
    let err = expect_err("projection output width", &weights, &tiny_args());
    assert!(err.contains("q_proj.weight"), "{err}");

    // An embedding table narrower than the declared vocabulary: an ordinary
    // prompt would gather past its rows.
    let mut weights = tiny_weights();
    rng.insert(
        &mut weights,
        "model.embed_tokens.weight",
        &[VOCAB - 1, HIDDEN],
        0.3,
    );
    let err = expect_err("embedding rows vs vocab_size", &weights, &tiny_args());
    assert!(err.contains("vocab_size"), "{err}");

    // A norm of the wrong length would make `GemmaRMSNorm::new` index past the
    // shape and the forward broadcast-fail; reject it at load.
    let mut weights = tiny_weights();
    weights.insert(
        "model.layers.2.input_layernorm.weight".to_string(),
        norm_vec(HIDDEN - 1, 0.02),
    );
    let err = expect_err("norm width", &weights, &tiny_args());
    assert!(err.contains("input_layernorm.weight"), "{err}");

    // A projection bias whose length disagrees with the config-derived output
    // width (`attention_bias` is true in the fixture, so it must exist).
    let mut weights = tiny_weights();
    rng.insert(
        &mut weights,
        "model.layers.1.self_attn.q_proj.bias",
        &[KV_DIM],
        0.05,
    );
    let err = expect_err("projection bias length", &weights, &tiny_args());
    assert!(err.contains("q_proj.bias"), "{err}");

    // Positive control: the unmodified fixture still loads.
    assert!(GearModel::from_weights(&tiny_weights(), &tiny_args()).is_ok());
}
