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

//! Unit tests for the Lille 130M model. Everything is checkpoint-free: the
//! numeric guards use CPU references, and the tiny-model tests use
//! deterministic synthetic weights.

use super::{Attention, Block, Lille130mModel, ModelArgs, sanitize_weights};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::{FusedQKVLinear, KVCache};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

fn to_vec(arr: &MlxArray) -> Vec<f32> {
    let a = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&a);
    mlxcel_core::array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Deterministic pseudo-random values in `[-scale, scale)`.
fn lcg(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn args_from(json: &str) -> ModelArgs {
    serde_json::from_str(json).unwrap()
}

// Config.

#[test]
fn mlp_hidden_formula() {
    let width = |n_embd: usize| {
        let mut a = args_from(r#"{"model_type": "lille-130m"}"#);
        a.n_embd = n_embd;
        a.mlp_hidden()
    };
    // The published size and the base size.
    assert_eq!(width(640), 1792);
    assert_eq!(width(768), 2048);
    // Ties round to even like Python's `round`: int(8 * 144 / 3) = 384 is 1.5
    // steps and rounds up to 2 (512), int(8 * 240 / 3) = 640 is 2.5 steps and
    // rounds down to 2 (512). A half-away-from-zero rounding gives 768.
    assert_eq!(width(144), 512);
    assert_eq!(width(240), 512);
}

#[test]
fn config_defaults() {
    let args = args_from(r#"{"model_type": "lille-130m"}"#);
    assert_eq!(args.n_embd, 768);
    assert_eq!(args.n_head, 12);
    assert_eq!(args.n_kv_heads, 12);
    assert_eq!(args.n_layer, 12);
    assert_eq!(args.vocab_size, 50304);
    assert_eq!(args.block_size, 2048);
    assert_eq!(args.layer_norm_eps, 1e-5);
    assert_eq!(args.rope_theta, 10000.0);
    assert!(args.tie_word_embeddings);
    assert_eq!(args.head_dim(), 64);
    assert!(args.eos_token_ids().is_empty());
    args.validate().unwrap();
}

#[test]
fn published_config_parses() {
    let args = args_from(
        r#"{"architectures": ["LilleForCausalLM"], "block_size": 512, "dropout": 0.0,
            "layer_norm_eps": 1e-05, "model_type": "lille-130m", "n_embd": 640,
            "n_head": 10, "n_kv_heads": 2, "n_layer": 24, "rope_theta": 10000.0,
            "torch_dtype": "float32", "vocab_size": 32768,
            "quantization": {"group_size": 64, "bits": 8, "mode": "affine"}}"#,
    );
    args.validate().unwrap();
    assert_eq!((args.n_embd, args.n_head, args.n_kv_heads), (640, 10, 2));
    assert_eq!(args.head_dim(), 64);
    assert_eq!(args.mlp_hidden(), 1792);
    assert_eq!((args.group_size(), args.bits()), (64, 8));
}

#[test]
fn config_validation_rejects_hostile_scalars() {
    for bad in [
        r#"{"n_embd": 0}"#,
        r#"{"n_head": 0}"#,
        r#"{"n_kv_heads": 0}"#,
        r#"{"n_head": 7}"#,
        r#"{"n_head": 12, "n_kv_heads": 5}"#,
        r#"{"n_embd": 700, "n_head": 100}"#,
        r#"{"vocab_size": 999999999}"#,
        r#"{"rope_theta": -1.0}"#,
        r#"{"layer_norm_eps": 0.0}"#,
        r#"{"tie_word_embeddings": false}"#,
        r#"{"quantization": {"group_size": 64, "bits": 0}}"#,
        r#"{"quantization": {"group_size": 0, "bits": 8}}"#,
    ] {
        assert!(args_from(bad).validate().is_err(), "{bad} must be rejected");
    }
}

// Sanitize.

#[test]
fn sanitize_drops_rotary_and_lm_head_and_is_idempotent() {
    let t = || mlxcel_core::from_slice_f32(&[1.0], &[1]);
    let mut w = WeightMap::new();
    for k in [
        "transformer.tok_embeddings.weight",
        "transformer.rotary_emb.cos_cached",
        "transformer.rotary_emb.sin_cached",
        "transformer.rotary_emb.inv_freq",
        "transformer.layers.0.attention.rotary_emb.inv_freq",
        "lm_head.weight",
        "lm_head.scales",
        "transformer.layers.0.attention.qkv_proj.weight",
        "transformer.norm.weight",
    ] {
        w.insert(k.into(), t());
    }
    let s = sanitize_weights(&w);
    let mut keys: Vec<_> = s.keys().cloned().collect();
    keys.sort();
    assert_eq!(
        keys,
        [
            "transformer.layers.0.attention.qkv_proj.weight",
            "transformer.norm.weight",
            "transformer.tok_embeddings.weight",
        ]
    );
    let mut again: Vec<_> = sanitize_weights(&s).keys().cloned().collect();
    again.sort();
    assert_eq!(again, keys);
}

// Fused QKV with grouped-query attention.

#[test]
fn qkv_split_respects_gqa() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // The published geometry: 10 query heads and 2 KV heads of width 64.
    let (n_embd, n_head, n_kv, hd) = (640usize, 10usize, 2usize, 64usize);
    let rows = (n_head + 2 * n_kv) * hd;
    assert_eq!(rows, 896);
    let wv = lcg(rows * n_embd, 31, 0.1);
    let mut w = WeightMap::new();
    w.insert(
        "a.qkv_proj.weight".into(),
        mlxcel_core::from_slice_f32(&wv, &[rows as i32, n_embd as i32]),
    );
    let qkv =
        FusedQKVLinear::from_weights_fused(&w, "a", 64, 4, n_head as i32, n_kv as i32, hd as i32)
            .unwrap();
    let xv = lcg(2 * n_embd, 32, 1.0);
    let x = mlxcel_core::from_slice_f32(&xv, &[1, 2, n_embd as i32]);
    let (q, k, v) = qkv.forward(&x);
    assert_eq!(mlxcel_core::array_shape(&q), [1, 2, (n_head * hd) as i32]);
    assert_eq!(mlxcel_core::array_shape(&k), [1, 2, (n_kv * hd) as i32]);
    assert_eq!(mlxcel_core::array_shape(&v), [1, 2, (n_kv * hd) as i32]);

    // Each output is the matching row block of the fused weight.
    let project = |start: usize, count: usize| -> Vec<f32> {
        let mut out = Vec::new();
        for t in 0..2 {
            for r in start..start + count {
                let dot: f32 = (0..n_embd)
                    .map(|c| xv[t * n_embd + c] * wv[r * n_embd + c])
                    .sum();
                out.push(dot);
            }
        }
        out
    };
    let (qd, kd) = (n_head * hd, n_kv * hd);
    assert!(max_diff(&to_vec(&q), &project(0, qd)) < 1e-3);
    assert!(max_diff(&to_vec(&k), &project(qd, kd)) < 1e-3);
    assert!(max_diff(&to_vec(&v), &project(qd + kd, kd)) < 1e-3);

    // The head reshape gives 10 query heads and 2 KV heads.
    let heads = |t: &MlxArray, n: usize| {
        mlxcel_core::array_shape(&Attention::to_heads(t, 1, 2, n as i32, hd as i32))
    };
    assert_eq!(heads(&q, n_head), [1, 10, 2, 64]);
    assert_eq!(heads(&k, n_kv), [1, 2, 2, 64]);
}

// Traditional RoPE.

/// Interleaved-pair rotation: channels `(2i, 2i + 1)` rotate by
/// `pos / base^(2i / d)`.
fn traditional_rope_ref(x: &[f32], pos: f32, base: f32) -> Vec<f32> {
    let d = x.len();
    let mut out = vec![0.0; d];
    for i in 0..d / 2 {
        let a = pos / base.powf((2 * i) as f32 / d as f32);
        let (c, s) = (a.cos(), a.sin());
        out[2 * i] = x[2 * i] * c - x[2 * i + 1] * s;
        out[2 * i + 1] = x[2 * i] * s + x[2 * i + 1] * c;
    }
    out
}

#[test]
fn rope_is_traditional_interleaved() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args(1);
    let w = body_weights(1);
    let attn = Attention::from_weights(&w, &args, "transformer.layers.0.attention").unwrap();
    let hd = attn.head_dim as usize;
    let xv = lcg(hd, 21, 1.0);
    let x = mlxcel_core::from_slice_f32(&xv, &[1, 1, 1, hd as i32]);
    let offset = 5;
    let got = to_vec(&attn.rope(&x, offset));
    let want = traditional_rope_ref(&xv, offset as f32, attn.rope_base);
    assert!(max_diff(&got, &want) < 1e-5, "{got:?} vs {want:?}");

    // The split-half convention rotates different channel pairs.
    let split_half = to_vec(&mlxcel_core::fast_rope(
        &x,
        hd as i32,
        false,
        attn.rope_base,
        1.0,
        offset,
    ));
    assert!(max_diff(&split_half, &got) > 0.1);
}

// Tiny model: 64-wide, 4 heads over 2 KV heads, MLP width 256 (derived).

const N_EMBD: usize = 64;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = N_EMBD / N_HEAD;
const MLP: usize = 256;
const VOCAB: usize = 32;

fn tiny_args(layers: usize) -> ModelArgs {
    args_from(&format!(
        r#"{{"model_type": "lille-130m", "n_embd": {N_EMBD}, "n_head": {N_HEAD},
            "n_kv_heads": {N_KV}, "n_layer": {layers}, "vocab_size": {VOCAB},
            "block_size": 128}}"#
    ))
}

fn mat(rows: usize, cols: usize, seed: u64, scale: f32) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_f32(&lcg(rows * cols, seed, scale), &[rows as i32, cols as i32])
}

fn norm_weight(seed: u64) -> UniquePtr<MlxArray> {
    let v: Vec<f32> = lcg(N_EMBD, seed, 0.3).iter().map(|x| 1.0 + x).collect();
    mlxcel_core::from_slice_f32(&v, &[N_EMBD as i32])
}

fn body_weights(layers: usize) -> WeightMap {
    let mut w = WeightMap::new();
    let mut seed = 100u64;
    let mut next = || {
        seed += 1;
        seed
    };
    w.insert(
        "transformer.tok_embeddings.weight".into(),
        mat(VOCAB, N_EMBD, next(), 1.0),
    );
    w.insert("transformer.norm.weight".into(), norm_weight(next()));
    for l in 0..layers {
        let p = format!("transformer.layers.{l}");
        let qkv_rows = (N_HEAD + 2 * N_KV) * HD;
        let mut put = |name: &str, rows: usize, cols: usize, s: u64| {
            w.insert(format!("{p}.{name}.weight"), mat(rows, cols, s, 0.2));
        };
        put("attention.qkv_proj", qkv_rows, N_EMBD, next());
        put("attention.out_proj", N_EMBD, N_HEAD * HD, next());
        put("feed_forward.gate_proj", MLP, N_EMBD, next());
        put("feed_forward.up_proj", MLP, N_EMBD, next());
        put("feed_forward.down_proj", N_EMBD, MLP, next());
        w.insert(format!("{p}.attention.norm.weight"), norm_weight(next()));
        w.insert(format!("{p}.feed_forward.norm.weight"), norm_weight(next()));
    }
    w
}

fn tiny_model_with(layers: usize, w: &WeightMap) -> Lille130mModel {
    Lille130mModel::from_weights(w, &tiny_args(layers)).unwrap()
}

fn tiny_model() -> Lille130mModel {
    tiny_model_with(2, &body_weights(2))
}

fn prefill(model: &Lille130mModel, ids: &[i32]) -> Vec<f32> {
    let mut caches = LanguageModel::make_caches(model);
    let x = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
    to_vec(&LanguageModel::forward(model, &x, &mut caches, None))
}

#[test]
fn tiny_model_prefill_is_causal() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let ids: Vec<i32> = (0..96).map(|i| (i * 7 + 3) % VOCAB as i32).collect();
    // `mask == None` on a 96-token prefill: the model builds its own causal
    // mask, so the first 48 rows equal a 48-token prefill.
    let full = prefill(&model, &ids);
    let short = prefill(&model, &ids[..48]);
    assert_eq!(full.len(), 96 * VOCAB);
    assert!(full.iter().all(|v| v.is_finite()));
    assert!(max_diff(&full[..48 * VOCAB], &short) < 1e-4);

    // Decode against the cache matches the last row of the full prefill.
    let mut caches = LanguageModel::make_caches(&model);
    let head = mlxcel_core::from_slice_i32(&ids[..95], &[1, 95]);
    LanguageModel::forward(&model, &head, &mut caches, None);
    let tok = mlxcel_core::from_slice_i32(&ids[95..], &[1, 1]);
    let step = to_vec(&LanguageModel::forward(&model, &tok, &mut caches, None));
    assert!(max_diff(&full[95 * VOCAB..], &step) < 1e-3);
    assert_eq!(LanguageModel::num_layers(&model), 2);
}

#[test]
fn norms_live_inside_the_sub_modules() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = tiny_args(1);
    let mut w = body_weights(1);
    let xv = lcg(3 * N_EMBD, 5, 4.0);
    let x = mlxcel_core::from_slice_f32(&xv, &[1, 3, N_EMBD as i32]);

    // Zero output projections: each sub-module contributes nothing, so the
    // block returns its input unchanged. A block-level norm would rescale it.
    for name in ["attention.out_proj", "feed_forward.down_proj"] {
        let (rows, cols) = if name.starts_with("attention") {
            (N_EMBD, N_HEAD * HD)
        } else {
            (N_EMBD, MLP)
        };
        w.insert(
            format!("transformer.layers.0.{name}.weight"),
            mlxcel_core::from_slice_f32(&vec![0.0; rows * cols], &[rows as i32, cols as i32]),
        );
    }
    let block = Block::from_weights(&w, &args, 0).unwrap();
    let mut cache = KVCache::new();
    let got = to_vec(&block.forward(&x, &mut cache, None));
    assert!(max_diff(&got, &xv) < 1e-6);

    // Each sub-module normalizes its own input: scaling the input by a
    // positive constant leaves its output unchanged (up to eps).
    let w = body_weights(1);
    let block = Block::from_weights(&w, &args, 0).unwrap();
    let scaled = mlxcel_core::multiply(&x, &mlxcel_core::from_slice_f32(&[3.0], &[1]));
    let mut c1 = KVCache::new();
    let mut c2 = KVCache::new();
    let a1 = to_vec(&block.attention.forward(&x, &mut c1, None));
    let a2 = to_vec(&block.attention.forward(&scaled, &mut c2, None));
    assert!(max_diff(&a1, &a2) < 1e-3);
    let f1 = to_vec(&block.feed_forward.forward(&x));
    let f2 = to_vec(&block.feed_forward.forward(&scaled));
    assert!(max_diff(&f1, &f2) < 1e-3);
}

#[test]
fn logits_use_the_tied_embedding_table() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let ids = [3, 1, 4, 1, 5, 9];
    let base = prefill(&tiny_model(), &ids);
    assert_eq!(base.len(), ids.len() * VOCAB);

    // The hidden state projects through `tok_embeddings`: a stray `lm_head`
    // tensor is dropped by sanitize and changes nothing.
    let mut w = body_weights(2);
    w.insert("lm_head.weight".into(), mat(VOCAB, N_EMBD, 77, 0.3));
    let with_head = prefill(&tiny_model_with(2, &w), &ids);
    assert!(max_diff(&base, &with_head) < 1e-6);

    // Row t of the logits is `h_t @ embedding.T`.
    let model = tiny_model();
    let mut caches = LanguageModel::make_caches(&model);
    let x = mlxcel_core::from_slice_i32(&ids, &[1, ids.len() as i32]);
    let h = model.hidden_states(&x, &mut caches, None, None);
    let table = to_vec(&mlxcel_core::astype(
        &model.tok_embeddings.forward(&mlxcel_core::from_slice_i32(
            &(0..VOCAB as i32).collect::<Vec<_>>(),
            &[1, VOCAB as i32],
        )),
        mlxcel_core::dtype::FLOAT32,
    ));
    let hv = to_vec(&h);
    let mut want = Vec::new();
    for t in 0..ids.len() {
        for v in 0..VOCAB {
            want.push(
                (0..N_EMBD)
                    .map(|c| hv[t * N_EMBD + c] * table[v * N_EMBD + c])
                    .sum::<f32>(),
            );
        }
    }
    assert!(max_diff(&base, &want) < 1e-3);
}

#[test]
fn native_batched_decode_matches_three_unequal_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model();
    let prompts: &[&[i32]] = &[&[1], &[2, 3], &[4, 5, 6]];
    crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
        &model,
        prompts,
        &[7, 8, 9],
        1e-4,
    );
    crate::models::batched_decode_harness::assert_single_row_batch_is_single_sequence_forward(
        &model,
        &[1, 2],
        3,
    );
    crate::models::batched_decode_harness::assert_empty_batch_returns_empty_logits(&model);
}

crate::models::last_row_logits_harness::last_row_case!(lille_130m_last_row_logits, tiny_model);

// Load-time contracts.

fn load_err(weights: &WeightMap) -> String {
    Lille130mModel::from_weights(weights, &tiny_args(2))
        .err()
        .expect("a checkpoint that breaks the shape contract must not load")
}

#[test]
fn mlp_width_mismatch_is_a_clear_load_error() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // 128 is a plausible width, but the derivation gives 256 for n_embd 64.
    for (key, rows, cols) in [
        (
            "transformer.layers.1.feed_forward.gate_proj.weight",
            128,
            N_EMBD,
        ),
        (
            "transformer.layers.0.feed_forward.up_proj.weight",
            128,
            N_EMBD,
        ),
        (
            "transformer.layers.1.feed_forward.down_proj.weight",
            N_EMBD,
            128,
        ),
    ] {
        let mut w = body_weights(2);
        w.insert(key.into(), mat(rows, cols, 9, 0.2));
        let err = load_err(&w);
        let want = key.strip_suffix(".weight").unwrap();
        assert!(err.contains(want), "{key}: {err}");
        assert!(err.contains("derived from n_embd 64 as 256"), "{err}");
    }
}

#[test]
fn shape_contract_rejects_other_mismatches() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut w = body_weights(2);
    w.insert(
        "transformer.tok_embeddings.weight".into(),
        mat(VOCAB - 1, N_EMBD, 5, 0.5),
    );
    assert!(load_err(&w).contains("tok_embeddings"));

    for (key, rows, cols) in [
        ("transformer.layers.1.attention.qkv_proj.weight", 96, N_EMBD),
        ("transformer.layers.0.attention.out_proj.weight", N_EMBD, 32),
    ] {
        let mut w = body_weights(2);
        w.insert(key.into(), mat(rows, cols, 9, 0.2));
        let want = key.strip_suffix(".weight").unwrap();
        assert!(load_err(&w).contains(want), "{key}");
    }

    let mut w = body_weights(2);
    w.insert(
        "transformer.layers.1.feed_forward.norm.weight".into(),
        mlxcel_core::from_slice_f32(&[1.0; 3], &[3]),
    );
    assert!(load_err(&w).contains("feed_forward.norm"));

    let mut w = body_weights(2);
    w.remove("transformer.layers.1.attention.norm.weight");
    assert!(load_err(&w).contains("missing tensor"));
}

/// Quantize every matrix of `w` at 8 bits / group 64, as an mlx-lm conversion
/// does, and keep the norms dense.
fn quantized(w: &WeightMap) -> WeightMap {
    let mut out = WeightMap::new();
    for (k, v) in w.iter() {
        if let Some(base) = k.strip_suffix(".weight").filter(|_| !k.contains("norm")) {
            let q = mlxcel_core::quantize_weights(v, 64, 8);
            out.insert(k.clone(), mlxcel_core::quantized_weights_w(&q));
            out.insert(
                format!("{base}.scales"),
                mlxcel_core::quantized_weights_scales(&q),
            );
            out.insert(
                format!("{base}.biases"),
                mlxcel_core::quantized_weights_biases(&q),
            );
        } else {
            out.insert(k.clone(), mlxcel_core::copy(v));
        }
    }
    out
}

#[test]
fn quantized_checkpoint_loads_and_tracks_the_dense_model() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args: ModelArgs = args_from(&format!(
        r#"{{"model_type": "lille-130m", "n_embd": {N_EMBD}, "n_head": {N_HEAD},
            "n_kv_heads": {N_KV}, "n_layer": 2, "vocab_size": {VOCAB},
            "quantization": {{"group_size": 64, "bits": 8}}}}"#
    ));
    let dense = tiny_model();
    let q = Lille130mModel::from_weights(&quantized(&body_weights(2)), &args).unwrap();
    let ids = [3, 1, 4, 1, 5, 9];
    let (a, b) = (prefill(&dense, &ids), prefill(&q, &ids));
    assert!(b.iter().all(|v| v.is_finite()));
    assert!(
        max_diff(&a, &b) < 0.05 * a.iter().fold(0.0f32, |m, v| m.max(v.abs())),
        "8-bit logits drifted: {}",
        max_diff(&a, &b)
    );

    // The width check works on the packed layout: an 8-bit gate_proj of the
    // wrong width fails at load, not at the first forward.
    let mut w = quantized(&body_weights(2));
    let bad = mlxcel_core::quantize_weights(&mat(128, N_EMBD, 9, 0.2), 64, 8);
    let key = "transformer.layers.0.feed_forward.gate_proj";
    w.insert(
        format!("{key}.weight"),
        mlxcel_core::quantized_weights_w(&bad),
    );
    w.insert(
        format!("{key}.scales"),
        mlxcel_core::quantized_weights_scales(&bad),
    );
    w.insert(
        format!("{key}.biases"),
        mlxcel_core::quantized_weights_biases(&bad),
    );
    let err = Lille130mModel::from_weights(&w, &args).err().unwrap();
    assert!(err.contains(key), "{err}");
}

/// A quantized embedding whose `scales` / `biases` have fewer rows than its
/// `weight` must fail at load: the gather and the tied head index `scales` by
/// row without a bounds check, so it would read past the buffer on the GPU.
#[test]
fn quantized_embedding_with_short_scales_is_a_load_error() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args: ModelArgs = args_from(&format!(
        r#"{{"model_type": "lille-130m", "n_embd": {N_EMBD}, "n_head": {N_HEAD},
            "n_kv_heads": {N_KV}, "n_layer": 2, "vocab_size": {VOCAB},
            "quantization": {{"group_size": 64, "bits": 8}}}}"#
    ));
    let mut w = quantized(&body_weights(2));
    let short = mlxcel_core::quantize_weights(&mat(VOCAB / 2, N_EMBD, 9, 0.2), 64, 8);
    let key = "transformer.tok_embeddings";
    w.insert(
        format!("{key}.scales"),
        mlxcel_core::quantized_weights_scales(&short),
    );
    w.insert(
        format!("{key}.biases"),
        mlxcel_core::quantized_weights_biases(&short),
    );
    let err = Lille130mModel::from_weights(&w, &args).err().unwrap();
    assert!(err.contains("tok_embeddings.scales"), "{err}");
}

#[test]
fn eos_ids_come_from_the_config() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    assert!(LanguageModel::eos_token_ids(&tiny_model()).is_empty());
    let mut args = tiny_args(1);
    args.eos_token_id = Some(super::EosTokenId::Single(2));
    let model = Lille130mModel::from_weights(&body_weights(1), &args).unwrap();
    assert_eq!(LanguageModel::eos_token_ids(&model), vec![2]);
}
