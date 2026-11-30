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

//! Checkpoint-free Raon-1 nano tests (#3438): the release config and its
//! refusals, both per-layer embedding levels against hand computations, the
//! tied head, and a tiny random nano in the release's own layout (bare PLE
//! parameters, `[C, K]` convs, `kv_b_proj`, a materialized head copy)
//! through sanitize, dense and affine-quantized, across prefill, chunked
//! prefill, decode, left padding, batched decode and snapshot restore.

use super::tests::{
    DECAY_RANK, Fixture, HIDDEN, KERNEL, MLA_HEADS, RDA_DIM, RDA_HEADS, STREAMS, VOCAB,
    assert_close, ids, noise, rows_of, values,
};
use super::{Ffn, Raon1MiniConfig, Raon1MiniLayerCache, Raon1MiniModel, RaonFamily};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, dtype};
use serde_json::{Value, json};

const RELEASE_CONFIG: &str = include_str!("raon1_nano_config_fixture.json");
const LAYERS: usize = 4;
const INTER: usize = 64;
const EPS: f32 = 1e-6;

/// Layers 0, 1, 3 are RDA (1-based 1, 2, 4), layer 2 is MLA, as in the mini
/// tiny model; `ple` is the per-layer embedding width.
fn tiny_json(ple: usize) -> Value {
    json!({
        "model_type": "raon1_nano", "vocab_size": VOCAB, "hidden_size": HIDDEN,
        "intermediate_size": INTER, "num_hidden_layers": LAYERS,
        "num_attention_heads": MLA_HEADS, "head_dim": RDA_DIM, "q_lora_rank": 16,
        "kv_lora_rank": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 8,
        "rda_decay_rank": DECAY_RANK, "raon_mhc_streams": STREAMS, "rms_norm_eps": EPS,
        "per_layer_embedding_dim": ple, "eos_token_id": [31],
        "rda_config": {"num_heads": RDA_HEADS, "head_dim": RDA_DIM, "conv_kernel_size": KERNEL,
            "full_rank_gate": true, "gate_lower_bound": -5.0, "rda_layers": [1, 2, 4],
            "mla_layers": [3]}
    })
}

fn parse(json: &Value) -> Result<Raon1MiniConfig, String> {
    Raon1MiniConfig::from_json_str(&json.to_string())
}

fn tiny_config(ple: usize) -> Raon1MiniConfig {
    parse(&tiny_json(ple)).expect("tiny nano config parses")
}

/// The tiny nano in the release layout: bare PLE parameters, `[C, K]` RDA
/// convs (layer 3 in the `[C, 1, K]` PyTorch layout), `kv_b_proj`, and a
/// materialized `lm_head.weight` that differs from `embed_tokens`.
fn raw_weights(ple: usize) -> WeightMap {
    let config = tiny_config(ple);
    let mut f = Fixture::new(23);
    f.f32("model.embed_tokens.weight", &[VOCAB, HIDDEN], 1.0, 0.0);
    if ple > 0 {
        f.f32(
            "model.per_layer_inputs.table",
            &[VOCAB, LAYERS * ple],
            1.0,
            0.0,
        );
        f.f32(
            "model.per_layer_inputs.embedding_projection",
            &[LAYERS * ple, HIDDEN],
            0.6,
            0.0,
        );
        f.f32(
            "model.per_layer_inputs.projection_norm.weight",
            &[ple],
            0.2,
            1.0,
        );
    }
    for layer in 0..LAYERS {
        let p = format!("model.layers.{layer}");
        f.f32(&format!("{p}.input_layernorm.weight"), &[HIDDEN], 0.2, 1.0);
        f.f32(
            &format!("{p}.post_attention_layernorm.weight"),
            &[HIDDEN],
            0.2,
            1.0,
        );
        f.site(&format!("{p}.self_attn_raon_mhc"));
        f.site(&format!("{p}.mlp_raon_mhc"));
        if config.is_rda_layer(layer) {
            f.rda(&format!("{p}.self_attn"), layer == 3);
        } else {
            f.mla(&format!("{p}.self_attn"));
        }
        f.mlp(&format!("{p}.mlp"), INTER);
        if ple > 0 {
            let g = format!("{p}.per_layer_input_gate");
            f.f32(&format!("{g}.gate"), &[ple, HIDDEN], 0.8, 0.0);
            f.f32(&format!("{g}.projection"), &[HIDDEN, ple], 0.8, 0.0);
            f.f32(&format!("{g}.output_norm.weight"), &[HIDDEN], 0.2, 1.0);
        }
    }
    f.f32("model.norm.weight", &[HIDDEN], 0.2, 1.0);
    // Not the embedding: a tied model must ignore it.
    f.f32("lm_head.weight", &[VOCAB, HIDDEN], 1.0, 0.25);
    f.into_weights()
}

fn load(weights: WeightMap, config: &Raon1MiniConfig) -> Result<Raon1MiniModel, String> {
    let weights = Raon1MiniModel::sanitize_weights(weights, config)?;
    Raon1MiniModel::from_weights(&weights, config)
}

fn tiny_nano() -> Raon1MiniModel {
    load(raw_weights(8), &tiny_config(8)).expect("tiny nano loads")
}

fn host(a: &MlxArray) -> Vec<f32> {
    values(a)
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

/// `w [out, in] @ x [in]`.
fn matvec(w: &[f32], x: &[f32], out: usize) -> Vec<f32> {
    let n = x.len();
    (0..out)
        .map(|r| (0..n).map(|c| w[r * n + c] * x[c]).sum())
        .collect()
}

fn gelu_tanh(x: f32) -> f32 {
    let c = (2.0 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(worst <= tol, "{what}: max |diff| {worst} > {tol}");
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

#[test]
fn the_release_config_parses_as_raon1_nano() {
    let config = Raon1MiniConfig::from_json_str(RELEASE_CONFIG).expect("release config");
    assert_eq!(config.family(), RaonFamily::Nano);
    assert_eq!((config.hidden_size, config.num_hidden_layers), (1536, 24));
    assert_eq!(config.mla_layer_indices(), vec![3, 7, 11, 15, 19, 23]);
    assert_eq!((config.rda_num_heads(), config.rda_head_dim()), (16, 128));
    assert_eq!(config.rda_projection_dim(), 2048);
    assert_eq!((config.q_lora_rank, config.kv_lora_rank), (512, 512));
    assert_eq!(config.per_layer_embedding_dim, 256);
    assert_eq!(config.intermediate_size, 6144);
    assert_eq!(config.rms_norm_eps, 1e-6);
    assert!(config.tie_word_embeddings);
    assert_eq!(config.num_experts, 0);
    assert!((0..24).all(|l| !config.is_moe_layer(l)));
    assert!(config.reasoning_effort_steering.is_none());
    assert_eq!(config.eos_token_ids(), vec![259202, 259200]);
}

/// `{"model_type": "raon1_nano"}` alone is the released model, as
/// `Raon1NanoConfig()` is: the nano defaults, not mini's, fill the gaps.
#[test]
fn an_omitted_key_takes_the_nano_default() {
    let release = Raon1MiniConfig::from_json_str(RELEASE_CONFIG).unwrap();
    let bare = parse(&json!({"model_type": "raon1_nano"})).expect("defaults parse");
    assert_eq!(bare.head_dim(), 128);
    assert_eq!(bare.rms_norm_eps, release.rms_norm_eps);
    assert_eq!(bare.hidden_act, "silu");
    assert!(bare.tie_word_embeddings);
    assert_eq!(bare.per_layer_embedding_dim, 256);
    assert_eq!(bare.rda_config.rda_layers, release.rda_config.rda_layers);
    assert_eq!(bare.rda_config.mla_layers, release.rda_config.mla_layers);
    assert_eq!(bare.rda_head_dim(), 128);
    assert_eq!(bare.vocab_size, release.vocab_size);
    // `null` takes the default where the reference maps None to it.
    let nulls = parse(
        &json!({"model_type": "raon1_nano", "raon_mhc_streams": null,
        "rda_config": null, "eos_token_id": null}),
    )
    .expect("nulls parse");
    assert_eq!(nulls.raon_mhc_streams, 4);
    assert_eq!(nulls.mla_layer_indices(), vec![3, 7, 11, 15, 19, 23]);
    assert_eq!(nulls.eos_token_ids(), vec![259202, 259200]);
}

/// The MLX export's block: affine 4-bit g64 linears and 4-bit embeddings.
#[test]
fn the_mlx_export_config_reads_its_affine_layout() {
    let mut json: Value = serde_json::from_str(RELEASE_CONFIG).unwrap();
    json["raon_weight_format"] = json!("mlx");
    json["model_file"] = json!("raon_mlx_model.py");
    json["quantization"] =
        json!({"bits": 4, "embedding_bits": 4, "group_size": 64, "mode": "affine", "gptq": true});
    let config = parse(&json).expect("MLX export config");
    assert_eq!(config.dense_quant(), (64, 4));
    assert_eq!(config.embedding_quant(), (64, 4));
    json["quantization"]["embedding_bits"] = json!(8);
    assert_eq!(parse(&json).unwrap().embedding_quant(), (64, 8));
    // mlx-lm repeats the block as `quantization_config`.
    json["quantization_config"] = json["quantization"].clone();
    assert!(parse(&json).is_ok());
}

#[test]
fn configs_the_reference_rejects_fail_by_name() {
    let refused = |edit: &dyn Fn(&mut Value), needle: &str| {
        let mut json = tiny_json(8);
        edit(&mut json);
        let err = parse(&json).expect_err(needle);
        assert!(err.starts_with("raon1_nano"), "{err}");
        assert!(err.contains(needle), "{needle}: {err}");
    };
    refused(&|j| j["hidden_act"] = json!("situ"), "hidden_act");
    refused(&|j| j["num_experts"] = json!(8), "num_experts");
    refused(
        &|j| j["per_layer_embedding_layout_version"] = json!(1),
        "layout",
    );
    refused(
        &|j| j["per_layer_embedding_layout_version"] = json!(null),
        "layout",
    );
    // Boundary: num_hidden_layers * per_layer_embedding_dim past i32.
    refused(
        &|j| j["per_layer_embedding_dim"] = json!(1u64 << 30),
        "num_hidden_layers * per_layer_embedding_dim",
    );
    refused(&|j| j["rda_config"]["mla_layers"] = json!([]), "layer 3");
    refused(
        &|j| j["quantization"] = json!({"group_size": 16, "bits": 4, "mode": "nvfp4"}),
        "affine",
    );
    refused(
        &|j| j["quantization"] = json!({"group_size": 64, "bits": 7}),
        "bits",
    );
    refused(
        &|j| j["quantization"] = json!({"group_size": 64, "bits": 4, "embedding_bits": 7}),
        "embedding_bits",
    );
    refused(
        &|j| {
            j["quantization"] = json!({"group_size": 64, "bits": 4,
                "model.layers.0.mlp.down_proj": {"group_size": 64, "bits": 8}})
        },
        "model.layers.0.mlp.down_proj",
    );
    refused(
        &|j| j["quantization_config"] = json!({"quant_method": "mxfp8"}),
        "quantization_config",
    );
    // A per-module entry that repeats the default, or disables a module, loads.
    let mut json = tiny_json(8);
    json["quantization"] = json!({"group_size": 32, "bits": 4,
        "model.layers.0.mlp.gate_proj": {"group_size": 32, "bits": 4},
        "model.layers.0.self_attn.f_b_proj": false});
    assert!(parse(&json).is_ok());
}

/// Mini carries no per-layer embeddings; a mini config that sets them is
/// refused rather than run without them.
#[test]
fn a_mini_config_with_per_layer_embeddings_is_refused() {
    let mut json: Value =
        serde_json::from_str(include_str!("raon1_mini_config_fixture.json")).unwrap();
    assert!(parse(&json).is_ok());
    json["per_layer_embedding_dim"] = json!(256);
    let err = parse(&json).unwrap_err();
    assert!(err.starts_with("raon1_mini"), "{err}");
    assert!(err.contains("per_layer_embedding_dim"), "{err}");
}

// ---------------------------------------------------------------------------
// Blocks against hand computations
// ---------------------------------------------------------------------------

/// The model-level PLE of every layer for token ids at both vocabulary
/// edges, against `(norm(W_p e) + sqrt(d) T[id]) / sqrt(2)` on the host.
#[test]
fn model_level_ple_matches_a_hand_computation_at_the_vocabulary_edges() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let d = 8;
    let raw = raw_weights(d);
    let embed = host(&raw["model.embed_tokens.weight"]);
    let table = host(&raw["model.per_layer_inputs.table"]);
    let proj = host(&raw["model.per_layer_inputs.embedding_projection"]);
    let norm_w = host(&raw["model.per_layer_inputs.projection_norm.weight"]);
    let model = load(raw, &tiny_config(d)).unwrap();

    let tokens = [0, VOCAB as i32 - 1, 17];
    let (h, per_layer) = model.embed(&ids(&[&tokens]));
    let per_layer = per_layer.expect("nano embeds its per-layer inputs");
    assert_eq!(
        mlxcel_core::array_shape(&per_layer),
        vec![1, tokens.len() as i32, LAYERS as i32, d as i32]
    );
    assert_eq!(mlxcel_core::array_shape(&h), vec![1, 3, HIDDEN as i32]);
    let got = host(&per_layer);
    let mut want = Vec::new();
    for &t in &tokens {
        let t = t as usize;
        let e = &embed[t * HIDDEN..(t + 1) * HIDDEN];
        let projected = matvec(&proj, e, LAYERS * d);
        for l in 0..LAYERS {
            let normed = rms_norm(&projected[l * d..(l + 1) * d], &norm_w, EPS);
            let row = &table[t * LAYERS * d + l * d..t * LAYERS * d + (l + 1) * d];
            want.extend(
                normed
                    .iter()
                    .zip(row)
                    .map(|(n, r)| (n + r * (d as f32).sqrt()) / 2f32.sqrt()),
            );
        }
    }
    close(&got, &want, 2e-5, "model-level PLE");
}

/// The layer-level PLE adds one delta, from the stream mean, to all four
/// streams: `norm_o((gelu_tanh(gate @ mean) * p_i) @ projection)`.
#[test]
fn layer_level_ple_adds_the_same_delta_to_every_stream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let d = 8;
    let layer = 1;
    let raw = raw_weights(d);
    let g = format!("model.layers.{layer}.per_layer_input_gate");
    let gate_w = host(&raw[&format!("{g}.gate")]);
    let proj_w = host(&raw[&format!("{g}.projection")]);
    let norm_w = host(&raw[&format!("{g}.output_norm.weight")]);
    let model = load(raw, &tiny_config(d)).unwrap();

    let (l, n) = (3usize, STREAMS);
    let streams_host = noise(l * n * HIDDEN, 91);
    let streams =
        mlxcel_core::from_slice_f32(&streams_host, &[1, l as i32, n as i32, HIDDEN as i32]);
    let p_host = noise(l * LAYERS * d, 92);
    let per_layer = mlxcel_core::from_slice_f32(&p_host, &[1, l as i32, LAYERS as i32, d as i32]);
    let gate = model.layers[layer]
        .ple_gate
        .as_ref()
        .expect("nano layer gate");
    let out = host(&gate.forward(&streams, &per_layer));

    for t in 0..l {
        let base = t * n * HIDDEN;
        let mean: Vec<f32> = (0..HIDDEN)
            .map(|c| {
                (0..n)
                    .map(|s| streams_host[base + s * HIDDEN + c])
                    .sum::<f32>()
                    / n as f32
            })
            .collect();
        let p_i = &p_host[t * LAYERS * d + layer * d..t * LAYERS * d + (layer + 1) * d];
        let gated: Vec<f32> = matvec(&gate_w, &mean, d)
            .iter()
            .zip(p_i)
            .map(|(x, p)| gelu_tanh(*x) * p)
            .collect();
        let delta = rms_norm(&matvec(&proj_w, &gated, HIDDEN), &norm_w, EPS);
        for s in 0..n {
            let off = base + s * HIDDEN;
            let got: Vec<f32> = (0..HIDDEN)
                .map(|c| out[off + c] - streams_host[off + c])
                .collect();
            close(
                &got,
                &delta,
                2e-5,
                &format!("delta of stream {s} at position {t}"),
            );
        }
    }
}

/// The head is `embed_tokens`: the release's materialized copy (here made
/// different on purpose) is dropped, and the logits are the tied ones.
#[test]
fn the_tied_head_is_embed_tokens_and_the_copy_is_dropped() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = tiny_config(8);
    let sanitized = Raon1MiniModel::sanitize_weights(raw_weights(8), &config).unwrap();
    assert!(!sanitized.contains_key("lm_head.weight"));
    assert!(sanitized.contains_key("model.per_layer_inputs.table.weight"));
    assert!(sanitized.contains_key("model.layers.0.per_layer_input_gate.gate.weight"));
    assert!(sanitized.contains_key("model.layers.0.self_attn.qkv_conv1d.weight"));
    assert!(sanitized.contains_key("model.layers.2.self_attn.embed_q.weight"));
    // Sanitize is idempotent.
    let twice = Raon1MiniModel::sanitize_weights(
        sanitized
            .iter()
            .map(|(k, v)| (k.clone(), mlxcel_core::copy(v)))
            .collect(),
        &config,
    )
    .unwrap();
    let mut a: Vec<_> = sanitized.keys().collect();
    let mut b: Vec<_> = twice.keys().collect();
    a.sort();
    b.sort();
    assert_eq!(a, b);

    let model = Raon1MiniModel::from_weights(&sanitized, &config).unwrap();
    assert!(model.lm_head.is_none());
    let mut caches = model.make_layer_caches();
    let x = ids(&[&[3, 9, 27]]);
    let logits = model.forward_with_caches(&x, &mut caches, None);
    // Recompute the head by hand from the final hidden state.
    let mut caches = model.make_layer_caches();
    let (h, per_layer) = model.embed(&x);
    let mut streams = super::raon_mhc::expand_streams(&h, STREAMS);
    for (layer, cache) in model.layers.iter().zip(caches.iter_mut()) {
        streams = layer.forward(
            &streams,
            cache,
            &Default::default(),
            None,
            per_layer.as_deref(),
        );
    }
    let hidden = model
        .norm
        .forward(&super::raon_mhc::reduce_streams(&streams, dtype::FLOAT32));
    let embed = &sanitized["model.embed_tokens.weight"];
    let tied = mlxcel_core::matmul(&hidden, &mlxcel_core::transpose(embed));
    close(&host(&logits), &host(&tied), 1e-4, "tied head");

    // Untied, the head must come with the checkpoint.
    let mut json = tiny_json(8);
    json["tie_word_embeddings"] = json!(false);
    let untied = parse(&json).unwrap();
    let mut weights = raw_weights(8);
    weights.remove("lm_head.weight");
    let err = load(weights, &untied)
        .err()
        .expect("an untied nano needs lm_head");
    assert!(err.contains("lm_head"), "{err}");
}

/// Every layer of nano runs the SiLU MLP, rounded once after the float32
/// activation.
#[test]
fn every_nano_layer_runs_the_silu_mlp() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let raw = raw_weights(8);
    let gate_w = host(&raw["model.layers.0.mlp.gate_proj.weight"]);
    let up_w = host(&raw["model.layers.0.mlp.up_proj.weight"]);
    let down_w = host(&raw["model.layers.0.mlp.down_proj.weight"]);
    let model = load(raw, &tiny_config(8)).unwrap();
    assert!(model.layers.iter().all(|l| matches!(l.ffn, Ffn::Silu(_))));
    let x_host = noise(HIDDEN, 77);
    let x = mlxcel_core::from_slice_f32(&x_host, &[1, 1, HIDDEN as i32]);
    let got = host(&model.layers[0].ffn.forward(&x, None));
    let act: Vec<f32> = matvec(&gate_w, &x_host, INTER)
        .iter()
        .zip(matvec(&up_w, &x_host, INTER))
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    close(&got, &matvec(&down_w, &act, HIDDEN), 2e-5, "SiLU MLP");
}

// ---------------------------------------------------------------------------
// The tiny model
// ---------------------------------------------------------------------------

/// Full prefill equals chunked prefill plus decode, from a one-token first
/// chunk up, and a left-padded row equals its unpadded run.
#[test]
fn full_prefill_equals_chunked_prefill_plus_decode_including_a_padded_row() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_nano();
    let a: Vec<i32> = (0..12).map(|i| (i * 7 + 3) % VOCAB as i32).collect();
    let tol = 2e-3;
    let mut caches = model.make_layer_caches();
    let want = rows_of(
        &model.forward_with_caches(&ids(&[&a]), &mut caches, None),
        0,
        0,
        12,
    );

    // A one-token prefill, a chunk past the conv window, then decode steps.
    let mut caches = model.make_layer_caches();
    let mut got = Vec::new();
    for (from, to) in [(0, 1), (1, 9), (9, 10), (10, 11), (11, 12)] {
        let out = model.forward_with_caches(&ids(&[&a[from..to]]), &mut caches, None);
        got.extend(rows_of(&out, 0, 0, to - from));
    }
    assert_close(&got, &want, tol, "chunked prefill + decode");
    assert!(caches.iter().all(|c| c.offset() == 12));
    assert!(matches!(&caches[2], Raon1MiniLayerCache::Attn(_)));

    // Row 0 is `a[..9]` behind three pad tokens, row 1 a full prompt.
    let b: Vec<i32> = (0..12).map(|i| (i * 5 + 1) % VOCAB as i32).collect();
    let row0: Vec<i32> = [0, 0, 0].iter().chain(&a[..9]).copied().collect();
    let mut caches = model.make_layer_caches();
    let pre = model.forward_with_caches(&ids(&[&row0, &b]), &mut caches, Some(&[3, 0]));
    let step = model.forward_with_caches(&ids(&[&a[9..10], &b[..1]]), &mut caches, Some(&[3, 0]));
    let mut row0_got = rows_of(&pre, 0, 3, 12);
    row0_got.extend(rows_of(&step, 0, 0, 1));
    assert_close(&row0_got, &want[..10 * VOCAB], tol, "left-padded row");

    let mut solo = model.make_layer_caches();
    let mut b_want = rows_of(
        &model.forward_with_caches(&ids(&[&b]), &mut solo, None),
        0,
        0,
        12,
    );
    b_want.extend(rows_of(
        &model.forward_with_caches(&ids(&[&b[..1]]), &mut solo, None),
        0,
        0,
        1,
    ));
    let mut b_got = rows_of(&pre, 1, 0, 12);
    b_got.extend(rows_of(&step, 1, 0, 1));
    assert_close(&b_got, &b_want, tol, "unpadded neighbour row");
}

/// A prompt longer than 512 tokens: one full prefill against two chunks and
/// two decode steps.
#[test]
fn a_prompt_past_512_tokens_prefills_like_its_chunks() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_nano();
    let n = 530;
    let a: Vec<i32> = (0..n).map(|i| ((i * 13 + 5) % VOCAB) as i32).collect();
    let mut caches = model.make_layer_caches();
    let full = model.forward_with_caches(&ids(&[&a]), &mut caches, None);
    let want = rows_of(&full, 0, 500, n);
    let mut caches = model.make_layer_caches();
    let mut got = Vec::new();
    for (from, to) in [(0, 300), (300, 528), (528, 529), (529, 530)] {
        let out = model.forward_with_caches(&ids(&[&a[from..to]]), &mut caches, None);
        if to > 500 {
            got.extend(rows_of(&out, 0, from.max(500) - from, to - from));
        }
    }
    assert_close(&got, &want, 5e-3, "530-token prompt");
}

#[test]
fn native_batched_decode_matches_per_sequence_decode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::batched_decode_harness::assert_model_owned_multistep_with_paged_lengths_prepared_b1(
        tiny_nano,
        &[0, 0, 3, 0],
    );
    crate::models::batched_decode_harness::assert_model_owned_fresh_and_mixed(tiny_nano);
}

crate::models::last_row_logits_harness::last_row_case!(raon1_nano_last_row_logits, tiny_nano);

/// A snapshot restores bit for bit, carries the nano tag (a mini snapshot
/// is refused), and an empty (zero-token) snapshot restores a fresh state.
#[test]
fn snapshots_restore_including_an_empty_one_and_carry_the_nano_tag() {
    use mlxcel_core::cache::SequenceId;
    use mlxcel_core::generate::{LanguageModel, ModelStateSnapshot};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_nano();
    let prompt: Vec<i32> = (0..11).map(|i| (i * 5 + 2) % VOCAB as i32).collect();
    let forward = |id: SequenceId, tokens: &[i32]| {
        let out = model.forward_with_sequence_id(
            &ids(&[tokens]),
            Some(id),
            &mut model.make_caches(),
            None,
        );
        mlxcel_core::eval(&out);
        mlxcel_core::array_to_raw_bytes(&out)
    };
    let (original, restored, empty, fresh) = (
        SequenceId::from_raw(34_380),
        SequenceId::from_raw(34_381),
        SequenceId::from_raw(34_382),
        SequenceId::from_raw(34_383),
    );
    assert!(model.supports_snapshot_reuse());

    model.prepare_sequence_state(empty);
    let zero = model
        .snapshot_sequence_state(empty, 0)
        .expect("a fresh state donates");
    assert_eq!((zero.family(), zero.token_len()), ("raon1_nano", 0));
    model
        .restore_sequence_state(empty, &zero)
        .expect("an empty snapshot restores");
    model.prepare_sequence_state(fresh);
    assert_eq!(forward(empty, &prompt), forward(fresh, &prompt));

    model.prepare_sequence_state(original);
    let _ = forward(original, &prompt);
    let snapshot = model
        .snapshot_sequence_state(original, prompt.len())
        .expect("snapshot");
    assert_eq!(snapshot.family(), "raon1_nano");
    model.prepare_sequence_state(restored);
    model
        .restore_sequence_state(restored, &snapshot)
        .expect("restore");
    for token in [4, 30, 31, 0] {
        assert_eq!(
            forward(restored, &[token]),
            forward(original, &[token]),
            "token {token}"
        );
    }
    let mini = ModelStateSnapshot::new("raon1_mini", prompt.len());
    let err = model.restore_sequence_state(restored, &mini).unwrap_err();
    assert!(
        err.contains("raon1_mini") && err.contains("Raon-1 nano"),
        "{err}"
    );
    for id in [original, restored, empty, fresh] {
        model.release_sequence_state_by_id(id);
    }
}

/// `per_layer_embedding_dim: 0` (the reference allows it) builds a nano
/// without per-layer embeddings, which loads without the PLE tensors.
#[test]
fn a_nano_without_per_layer_embeddings_runs_without_them() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = load(raw_weights(0), &tiny_config(0)).expect("PLE-free nano loads");
    assert!(model.per_layer_inputs.is_none());
    assert!(model.layers.iter().all(|l| l.ple_gate.is_none()));
    let mut caches = model.make_layer_caches();
    let out = model.forward_with_caches(&ids(&[&[1, 2, 3]]), &mut caches, None);
    assert!(host(&out).iter().all(|v| v.is_finite()));
}

/// A PLE tensor of the wrong shape fails the load by name, before any
/// forward reaches a reshape or a norm.
#[test]
fn a_misshapen_per_layer_tensor_fails_the_load_by_name() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = tiny_config(8);
    let cases: [(&str, &[usize]); 4] = [
        ("model.per_layer_inputs.table", &[VOCAB - 1, LAYERS * 8]),
        ("model.per_layer_inputs.table", &[VOCAB, LAYERS * 8 + 8]),
        (
            "model.per_layer_inputs.embedding_projection",
            &[LAYERS * 8, HIDDEN + 1],
        ),
        (
            "model.layers.1.per_layer_input_gate.projection",
            &[HIDDEN, 9],
        ),
    ];
    for (key, shape) in cases {
        let mut weights = raw_weights(8);
        let n = shape.iter().product();
        let dims: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
        weights.insert(
            key.into(),
            mlxcel_core::from_slice_f32(&vec![0.1; n], &dims),
        );
        let err = load(weights, &config)
            .err()
            .unwrap_or_else(|| panic!("{key} {shape:?} loads"));
        assert!(err.contains(key), "{key}: {err}");
    }
    let mut weights = raw_weights(8);
    weights.remove("model.layers.3.per_layer_input_gate.gate");
    let err = load(weights, &config).err().expect("a missing gate fails");
    assert!(
        err.contains("model.layers.3.per_layer_input_gate.gate"),
        "{err}"
    );
}

/// The MLX export's layout: every eligible linear and both embedding tables
/// affine-quantized (4-bit linears, 8-bit embeddings, group 32), loaded as a
/// quantized checkpoint, against the same model built from the dequantized
/// weights.
#[test]
fn an_affine_quantized_checkpoint_matches_its_dequantized_weights() {
    check_affine_checkpoint(true);
}

#[test]
fn untied_affine_head_uses_the_dense_group_size_and_bits() {
    check_affine_checkpoint(false);
}

fn check_affine_checkpoint(tied: bool) {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let d = 32;
    let (group, bits, embedding_bits) = (32, 4, 8);
    let mut json = tiny_json(d);
    json["tie_word_embeddings"] = json!(tied);
    let dense_config = parse(&json).unwrap();
    let sanitized = Raon1MiniModel::sanitize_weights(raw_weights(d), &dense_config).unwrap();
    let mut quantized = WeightMap::new();
    let mut dequantized = WeightMap::new();
    let mut packed = 0;
    for (key, w) in &sanitized {
        let shape = mlxcel_core::array_shape(w);
        let embedding =
            key == "model.embed_tokens.weight" || key == "model.per_layer_inputs.table.weight";
        let linear = key.ends_with("_proj.weight")
            || key.ends_with("_mqa.weight")
            || key.ends_with("per_layer_input_gate.gate.weight")
            || key.ends_with("per_layer_input_gate.projection.weight")
            || key == "model.per_layer_inputs.embedding_projection.weight"
            || key == "lm_head.weight";
        if shape.len() != 2 || !(embedding || linear) || shape[1] % group != 0 {
            quantized.insert(key.clone(), mlxcel_core::copy(w));
            dequantized.insert(key.clone(), mlxcel_core::copy(w));
            continue;
        }
        let b = if embedding { embedding_bits } else { bits };
        let q = mlxcel_core::quantize_weights(w, group, b);
        let (qw, qs, qb) = (
            mlxcel_core::quantized_weights_w(&q),
            mlxcel_core::quantized_weights_scales(&q),
            mlxcel_core::quantized_weights_biases(&q),
        );
        let deq = unsafe { mlxcel_core::dequantize(&qw, &qs, &*qb, group, b, "affine") };
        let prefix = key.strip_suffix(".weight").unwrap();
        quantized.insert(key.clone(), qw);
        quantized.insert(format!("{prefix}.scales"), qs);
        quantized.insert(format!("{prefix}.biases"), qb);
        dequantized.insert(key.clone(), deq);
        packed += 1;
    }
    assert!(packed >= 20, "only {packed} planes quantized");
    assert_eq!(quantized.contains_key("lm_head.scales"), !tied);
    json["quantization"] = json!({"group_size": group, "bits": bits,
        "embedding_bits": embedding_bits, "mode": "affine"});
    let q_config = parse(&json).unwrap();
    let q_model = Raon1MiniModel::from_weights(&quantized, &q_config).expect("quantized nano");
    assert!(q_model.embed_tokens.is_quantized());
    let d_model = Raon1MiniModel::from_weights(&dequantized, &dense_config).expect("dense nano");
    let x: Vec<i32> = (0..10).map(|i| (i * 11 + 4) % VOCAB as i32).collect();
    let run = |m: &Raon1MiniModel| {
        let mut caches = m.make_layer_caches();
        let mut out = rows_of(
            &m.forward_with_caches(&ids(&[&x]), &mut caches, None),
            0,
            0,
            10,
        );
        out.extend(rows_of(
            &m.forward_with_caches(&ids(&[&[VOCAB as i32 - 1]]), &mut caches, None),
            0,
            0,
            1,
        ));
        out
    };
    assert_close(
        &run(&q_model),
        &run(&d_model),
        2e-3,
        "quantized vs dequantized",
    );
}
