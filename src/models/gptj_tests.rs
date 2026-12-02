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

use super::{GptJModel, ModelArgs};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, from_slice_f32, from_slice_i32};

const WIDTH: usize = 8;
const EPS: f32 = 1e-5;

fn config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "gptj", "vocab_size": WIDTH, "n_embd": WIDTH,
        "n_head": 1, "n_layer": 1, "n_positions": 32, "rotary_dim": 4,
        "layer_norm_epsilon": EPS
    })
}

fn args() -> ModelArgs {
    serde_json::from_value(config()).unwrap()
}

fn diagonal(rows: usize, cols: usize) -> UniquePtr<MlxArray> {
    let mut values = vec![0.0; rows * cols];
    for i in 0..rows.min(cols) {
        values[i * cols + i] = 1.0;
    }
    from_slice_f32(&values, &[rows as i32, cols as i32])
}

fn vector(values: &[f32]) -> UniquePtr<MlxArray> {
    from_slice_f32(values, &[values.len() as i32])
}

fn weights() -> WeightMap {
    let mut weights = WeightMap::new();
    for key in [
        "model.wte.weight",
        "model.h.0.attn.q_proj.weight",
        "model.h.0.attn.k_proj.weight",
        "model.h.0.attn.v_proj.weight",
        "model.h.0.attn.out_proj.weight",
    ] {
        weights.insert(key.into(), diagonal(WIDTH, WIDTH));
    }
    weights.insert("model.h.0.ln_1.weight".into(), vector(&[1.0; WIDTH]));
    let bias: Vec<_> = (0..WIDTH).map(|i| i as f32 * 0.25).collect();
    weights.insert("model.h.0.ln_1.bias".into(), vector(&bias));
    weights.insert(
        "model.h.0.mlp.fc_in.weight".into(),
        diagonal(WIDTH * 4, WIDTH),
    );
    weights.insert(
        "model.h.0.mlp.fc_in.bias".into(),
        vector(&[0.25; WIDTH * 4]),
    );
    weights.insert(
        "model.h.0.mlp.fc_out.weight".into(),
        diagonal(WIDTH, WIDTH * 4),
    );
    weights.insert("model.h.0.mlp.fc_out.bias".into(), vector(&bias));
    weights.insert("model.ln_f.weight".into(), vector(&[1.0; WIDTH]));
    weights.insert("model.ln_f.bias".into(), vector(&[0.0; WIDTH]));
    // Reverse the channel order in the untied head; reusing the token table
    // as the output projection must not accidentally pass the logit check.
    let mut head = [0.0; WIDTH * WIDTH];
    for row in 0..WIDTH {
        head[row * WIDTH + WIDTH - 1 - row] = 1.0;
    }
    weights.insert(
        "lm_head.weight".into(),
        from_slice_f32(&head, &[WIDTH as i32, WIDTH as i32]),
    );
    weights.insert("lm_head.bias".into(), vector(&bias));
    weights
}

fn element(array: &MlxArray, index: &[i32]) -> f32 {
    let stops: Vec<_> = index.iter().map(|&i| i + 1).collect();
    mlxcel_core::item_f32(&mlxcel_core::slice(array, index, &stops))
}

fn normalize(input: &[f32]) -> Vec<f32> {
    let mean = input.iter().sum::<f32>() / input.len() as f32;
    let variance = input.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / input.len() as f32;
    input
        .iter()
        .map(|x| (x - mean) / (variance + EPS).sqrt())
        .collect()
}

#[test]
fn bf16_embeddings_promote_to_fp32_for_fp32_affine_norm() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut mixed = weights();
    let key = "model.wte.weight";
    let bf16 = mlxcel_core::astype(&mixed[key], mlxcel_core::dtype::BFLOAT16);
    mixed.insert(key.into(), bf16);
    let model = GptJModel::from_weights(&mixed, &args()).unwrap();
    let ids = from_slice_i32(&[2], &[1, 1]);
    let logits = model.forward(&ids, &mut model.make_caches(), None);
    let control = GptJModel::from_weights(&weights(), &args()).unwrap();
    let expected = control.forward(&ids, &mut control.make_caches(), None);
    assert_eq!(
        mlxcel_core::array_dtype(&logits),
        mlxcel_core::dtype::FLOAT32
    );
    for i in 0..WIDTH as i32 {
        assert_eq!(element(&logits, &[0, 0, i]), element(&expected, &[0, 0, i]));
    }
}

#[test]
fn both_branches_read_the_affine_output_of_the_only_layer_norm() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = GptJModel::from_weights(&weights(), &args()).unwrap();
    let ids = from_slice_i32(&[2], &[1, 1]);
    let mut caches = model.make_caches();
    let logits = model.forward(&ids, &mut caches, None);

    // With one token and identity V/out, attention returns ln_1(x). The MLP
    // reads that same vector, not x, a second normalization, or x + attention.
    let mut x = [0.0; WIDTH];
    x[2] = 1.0;
    let mut residual = Vec::new();
    for (i, normalized) in normalize(&x).into_iter().enumerate() {
        let bias = i as f32 * 0.25;
        let shared = normalized + bias;
        let z = shared + 0.25;
        let gelu = 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044715 * z.powi(3))).tanh());
        residual.push(x[i] + shared + gelu + bias);
    }
    for (i, normalized) in normalize(&residual).into_iter().rev().enumerate() {
        let expected = normalized + i as f32 * 0.25;
        let actual = element(&logits, &[0, 0, i as i32]);
        assert!(
            (expected - actual).abs() < 1e-4,
            "logit {i}: {expected} vs {actual}"
        );
    }
}

#[test]
fn cached_keys_rotate_adjacent_pairs_only_inside_rotary_dim() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = GptJModel::from_weights(&weights(), &args()).unwrap();
    let mut caches = model.make_caches();
    let ids = from_slice_i32(&[3], &[1, 1]);
    let _ = model.forward(&ids, &mut caches, None);
    let _ = model.forward(&ids, &mut caches, None);
    assert_eq!(caches[0].offset, 2);
    let keys = caches[0].keys.as_ref().unwrap();
    let values = caches[0].values.as_ref().unwrap();
    // K and V have identical identity projections. At position one, V is
    // therefore an unrotated reference for checking K on the real cache path.
    let k = |i| element(keys, &[0, 0, 1, i]);
    let v = |i| element(values, &[0, 0, 1, i]);
    for (pair, angle) in [(0, 1_f32), (2, 0.01_f32)] {
        let (sin, cos) = angle.sin_cos();
        assert!((k(pair) - (v(pair) * cos - v(pair + 1) * sin)).abs() < 1e-5);
        assert!((k(pair + 1) - (v(pair) * sin + v(pair + 1) * cos)).abs() < 1e-5);
    }
    let split_half_channel_zero = v(0) * 1_f32.cos() - v(2) * 1_f32.sin();
    assert!((k(0) - split_half_channel_zero).abs() > 0.1);
    for i in 4..WIDTH as i32 {
        assert_eq!(k(i), v(i));
    }
}

#[test]
fn invalid_rotary_width_and_head_split_name_the_field() {
    for (field, value) in [
        ("rotary_dim", 3),
        ("rotary_dim", 0),
        ("rotary_dim", 10),
        ("n_head", 3),
    ] {
        let mut cfg = config();
        cfg[field] = value.into();
        let args: ModelArgs = serde_json::from_value(cfg).unwrap();
        let error = args.validate().unwrap_err();
        let expected = if field == "n_head" { "n_embd" } else { field };
        assert!(error.contains(expected), "{field}={value}: {error}");
    }
}

#[test]
fn missing_output_bias_is_a_load_error() {
    let mut weights = weights();
    weights.remove("lm_head.bias");
    let error = GptJModel::from_weights(&weights, &args())
        .err()
        .expect("missing bias accepted");
    assert!(error.contains("lm_head.bias"), "{error}");
}

#[test]
fn omitted_rotary_dim_defaults_to_64() {
    let mut implicit = config();
    implicit.as_object_mut().unwrap().remove("rotary_dim");
    implicit["n_embd"] = 256.into();
    let args: ModelArgs = serde_json::from_value(implicit).unwrap();
    assert_eq!(args.rotary_dim, Some(64));
    args.validate().unwrap();
}

#[test]
fn null_rotary_dim_rotates_the_full_head() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut null = config();
    null["rotary_dim"] = serde_json::Value::Null;
    let args: ModelArgs = serde_json::from_value(null).unwrap();
    let model = GptJModel::from_weights(&weights(), &args).unwrap();
    let mut caches = model.make_caches();
    let ids = from_slice_i32(&[3, 3], &[1, 2]);
    let _ = model.forward(&ids, &mut caches, None);
    let keys = caches[0].keys.as_ref().unwrap();
    let values = caches[0].values.as_ref().unwrap();
    let k6 = element(keys, &[0, 0, 1, 6]);
    let v6 = element(values, &[0, 0, 1, 6]);
    let v7 = element(values, &[0, 0, 1, 7]);
    let (sin, cos) = 0.001_f32.sin_cos();
    assert!((k6 - (v6 * cos - v7 * sin)).abs() < 1e-5);
}

#[test]
fn sanitize_renames_only_root_transformer_and_strips_only_attention_buffers() {
    let raw = weights().into_iter().map(|(key, value)| {
        let key = key.replacen("model.", "transformer.", 1);
        (key, value)
    });
    let mut raw = WeightMap::from_iter(raw);
    for key in [
        "transformer.h.0.attn.bias",
        "model.h.0.attn.masked_bias",
        "nested.transformer.example",
    ] {
        raw.insert(key.into(), vector(&[1.0]));
    }
    let mut expected: Vec<_> = weights().into_keys().collect();
    expected.push("nested.transformer.example".into());
    expected.sort();

    super::sanitize_weights(&mut raw);
    let mut actual: Vec<_> = raw.keys().cloned().collect();
    actual.sort();
    assert_eq!(actual, expected);
    super::sanitize_weights(&mut raw);
    GptJModel::from_weights(&raw, &args()).expect("sanitized keys load unchanged");
}

#[test]
fn native_decode_matches_sequential_at_different_offsets() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = GptJModel::from_weights(&weights(), &args()).unwrap();
    crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
        &model,
        &[&[1], &[2, 3], &[4, 5, 6]],
        &[7, 0, 2],
        1e-4,
    );
}

#[test]
fn last_row_logits_match_full_and_chunked_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::last_row_logits_harness::assert_last_row_logits(
        || GptJModel::from_weights(&weights(), &args()).unwrap(),
        &[3, 1, 4, 1, 5, 2, 6],
    );
}

#[test]
fn n_inner_sets_the_mlp_width_and_null_keeps_four_times_n_embd() {
    let mut narrow = weights();
    let inner = WIDTH * 2;
    narrow.insert("model.h.0.mlp.fc_in.weight".into(), diagonal(inner, WIDTH));
    narrow.insert(
        "model.h.0.mlp.fc_in.bias".into(),
        vector(&vec![0.25; inner]),
    );
    narrow.insert("model.h.0.mlp.fc_out.weight".into(), diagonal(WIDTH, inner));
    assert!(GptJModel::from_weights(&narrow, &args()).is_err());

    let mut config = config();
    config["n_inner"] = serde_json::json!(inner);
    let sized: ModelArgs = serde_json::from_value(config.clone()).unwrap();
    assert_eq!(sized.inner_dim(), inner);
    GptJModel::from_weights(&narrow, &sized).unwrap();

    config["n_inner"] = serde_json::Value::Null;
    let null: ModelArgs = serde_json::from_value(config.clone()).unwrap();
    assert_eq!(null.inner_dim(), 4 * WIDTH);

    config["n_inner"] = serde_json::json!(0);
    let zero: ModelArgs = serde_json::from_value(config).unwrap();
    assert!(zero.validate().unwrap_err().contains("n_inner"));
}
