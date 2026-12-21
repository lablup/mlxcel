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

//! GLM-5 Next parity against the pinned mlx-vlm reference (issue #2403).
//!
//! `tests/fixtures/glm5_next/` is a tiny random-weight `glm5_next` VLM in
//! the published Hugging Face layout, written by
//! `tests/fixtures/generate_glm5_next_fixture.py` from Blaizzy/mlx-vlm
//! `466069f5`. Its four text layers are KDA, sparse (own indexer), KDA,
//! sparse (`shared`); `index_topk` 8 over `index_kpool` 4 keeps two pools,
//! and every prompt is long enough that the indexer selects.

use std::path::PathBuf;

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::{Value, json};

use super::attention::{SparseCache, TopkSelection, pool_step};
use super::sanitize::sanitize_weights;
use super::{
    Glm5NextModel, Glm5NextTextConfig, KdaSpec, KimiK3DeltaAttention, KimiK3DeltaCache, Mixer,
};

/// Agreement with the float32 reference.
const TOLERANCE: f32 = 2e-3;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glm5_next")
}

pub(crate) fn runtime() -> (impl Sized, impl Sized) {
    let guard = crate::models::embedding_test_support::mlx_test_guard();
    (guard, crate::initialize_runtime())
}

pub(crate) fn fixture_config() -> Value {
    let text = std::fs::read_to_string(fixture_dir().join("config.json")).expect("config.json");
    serde_json::from_str(&text).expect("parse config.json")
}

pub(crate) fn text_config() -> Glm5NextTextConfig {
    Glm5NextTextConfig::from_value(fixture_config()["text_config"].clone()).expect("text_config")
}

pub(crate) fn sanitized_fixture_weights() -> WeightMap {
    let raw = mlxcel_core::weights::load_safetensors(fixture_dir().join("model.safetensors"))
        .expect("load model.safetensors");
    sanitize_weights(raw, &text_config(), 3).expect("sanitize")
}

pub(crate) fn expected() -> WeightMap {
    mlxcel_core::weights::load_safetensors(fixture_dir().join("expected.safetensors"))
        .expect("load expected.safetensors")
}

fn expected_json() -> Value {
    let text = std::fs::read_to_string(fixture_dir().join("expected.json")).expect("expected.json");
    serde_json::from_str(&text).expect("parse expected.json")
}

pub(crate) fn load_model() -> Glm5NextModel {
    Glm5NextModel::from_weights(&sanitized_fixture_weights(), &text_config()).expect("load model")
}

pub(crate) fn to_f32(x: &MlxArray) -> Vec<f32> {
    let x = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&x);
    mlxcel_core::utils::array_to_vec_f32(&x)
}

fn to_i32(x: &MlxArray) -> Vec<i32> {
    // Indices are small integers, exact in float32.
    to_f32(x).into_iter().map(|v| v as i32).collect()
}

pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "element count");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn get<'a>(map: &'a WeightMap, key: &str) -> &'a MlxArray {
    map.get(key)
        .unwrap_or_else(|| panic!("fixture has no `{key}`"))
}

fn slice_seq(x: &MlxArray, start: i32, end: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::utils::slice_axis(x, 1, start, end)
}

// Config validation (no MLX needed).

fn base_text_config() -> Value {
    fixture_config()["text_config"].clone()
}

fn resolve_err(mutate: impl FnOnce(&mut Value)) -> String {
    let mut value = base_text_config();
    mutate(&mut value);
    Glm5NextTextConfig::from_value(value).expect_err("config must be refused")
}

#[test]
fn fixture_config_resolves() {
    let config = text_config();
    assert_eq!(config.linear_num_heads, 2);
    assert_eq!(config.linear_head_dim, 32);
    assert_eq!(config.linear_lower_bound, Some(-5.0));
    assert_eq!(
        (0..4).map(|i| config.mixer(i)).collect::<Vec<_>>(),
        vec![
            super::Glm5NextMixer::Linear,
            super::Glm5NextMixer::SparseFull,
            super::Glm5NextMixer::Linear,
            super::Glm5NextMixer::SparseShared,
        ]
    );
    assert!(!config.is_moe(0) && config.is_moe(1));
}

#[test]
fn config_defaults_follow_upstream_post_init() {
    let config = Glm5NextTextConfig::from_value(json!({"num_hidden_layers": 8})).expect("defaults");
    assert_eq!(
        config.layer_types.as_deref().unwrap()[3],
        "deepseek_sparse_attention"
    );
    assert_eq!(
        config.layer_types.as_deref().unwrap()[2],
        "linear_attention"
    );
    // index_topk_freq 1: every layer runs a full indexer.
    assert!(
        config
            .indexer_types
            .as_deref()
            .unwrap()
            .iter()
            .all(|t| t == "full")
    );
    assert_eq!(config.mlp_layer_types.as_deref().unwrap()[2], "dense");
    assert_eq!(config.mlp_layer_types.as_deref().unwrap()[3], "sparse");

    let pattern = Glm5NextTextConfig::from_value(json!({
        "num_hidden_layers": 4,
        "index_topk_pattern": "FFFS",
        "layer_types": ["full_attention", "full_attention", "linear_attention", "full_attention"],
    }))
    .expect("pattern");
    assert_eq!(pattern.indexer_types.as_deref().unwrap()[3], "shared");
    assert_eq!(
        pattern.layer_types.as_deref().unwrap()[0],
        "deepseek_sparse_attention"
    );

    let lower = Glm5NextTextConfig::from_value(json!({
        "num_hidden_layers": 4,
        "linear_attn_config": {"gate_lower_bound": null},
    }))
    .expect("safe_gate default");
    assert_eq!(lower.linear_lower_bound, Some(-5.0));
}

#[test]
fn config_refuses_mismatched_kv_heads() {
    let err = resolve_err(|v| v["num_key_value_heads"] = json!(1));
    assert!(err.contains("num_key_value_heads"), "{err}");
}

#[test]
fn config_refuses_short_layer_lists() {
    for field in ["layer_types", "mlp_layer_types", "indexer_types"] {
        let err = resolve_err(|v| {
            v["mlp_layer_types"] = json!(["dense", "sparse", "sparse", "sparse"]);
            v[field].as_array_mut().unwrap().pop();
        });
        assert!(err.contains(field), "{field}: {err}");
    }
}

#[test]
fn config_refuses_rope_attention() {
    let err = resolve_err(|v| v["qk_rope_head_dim"] = json!(64));
    assert!(err.contains("qk_rope_head_dim"), "{err}");
    let err = resolve_err(|v| v["mla_use_nope"] = json!(false));
    assert!(err.contains("mla_use_nope"), "{err}");
}

#[test]
fn config_refuses_indivisible_index_pool() {
    let err = resolve_err(|v| v["index_kpool"] = json!(3));
    assert!(
        err.contains("index_topk") && err.contains("index_kpool"),
        "{err}"
    );
    let err = resolve_err(|v| v["index_kpool"] = json!(0));
    assert!(err.contains("index_kpool"), "{err}");
}

#[test]
fn config_refuses_an_empty_or_oversized_index_topk() {
    // 0 is divisible by every pool size but would reach `argpartition` with
    // kth = -1 on the first sparse step.
    let err = resolve_err(|v| v["index_topk"] = json!(0));
    assert!(err.contains("index_topk"), "{err}");
    let err = resolve_err(|v| v["index_topk"] = json!(1u64 << 33));
    assert!(err.contains("index_topk"), "{err}");
    let err = resolve_err(|v| v["index_kpool"] = json!(1u64 << 33));
    assert!(err.contains("index_kpool"), "{err}");
}

#[test]
fn split_gate_up_halves_read_the_fused_quantization_entry() {
    let mut config = text_config();
    config.quantization = Some(json!({
        "group_size": 64,
        "bits": 4,
        "model.layers.0.mlp.gate_up_proj": {"group_size": 32, "bits": 6},
        "model.layers.1.mlp.gate_proj": {"group_size": 64, "bits": 5},
    }));
    let fused = "model.layers.0.mlp.gate_up_proj";
    assert_eq!(
        config.quantization_for_first(&["model.layers.0.mlp.gate_proj", fused]),
        (32, 6)
    );
    // A per-half entry wins over the fused one; no entry keeps the default.
    assert_eq!(
        config.quantization_for_first(&[
            "model.layers.1.mlp.gate_proj",
            "model.layers.1.mlp.gate_up_proj"
        ]),
        (64, 5)
    );
    assert_eq!(
        config.quantization_for_first(&[
            "model.layers.2.mlp.up_proj",
            "model.layers.2.mlp.gate_up_proj"
        ]),
        (64, 4)
    );
}

#[test]
fn config_refuses_a_leading_shared_layer() {
    let err = resolve_err(|v| v["indexer_types"] = json!(["full", "shared", "full", "full"]));
    assert!(err.contains("indexer_types[1]"), "{err}");
}

#[test]
fn config_refuses_unknown_layer_kinds_and_grouped_routing() {
    let err = resolve_err(|v| v["layer_types"][0] = json!("sliding_attention"));
    assert!(err.contains("layer_types[0]"), "{err}");
    let err = resolve_err(|v| v["mlp_layer_types"] = json!(["moe", "sparse", "sparse", "sparse"]));
    assert!(err.contains("mlp_layer_types[0]"), "{err}");
    let err = resolve_err(|v| {
        v["n_group"] = json!(2);
        v["topk_group"] = json!(1);
    });
    assert!(err.contains("n_group"), "{err}");
    let err = resolve_err(|v| {
        v.as_object_mut().unwrap().remove("indexer_types");
        v["index_topk_pattern"] = json!("FFXS");
    });
    assert!(
        err.contains("index_topk_pattern") || err.contains("indexer_types"),
        "{err}"
    );
}

// Sanitize.

#[test]
fn sanitize_maps_the_hf_layout_and_drops_mtp() {
    let _rt = runtime();
    let weights = sanitized_fixture_weights();
    assert!(
        weights.keys().all(|k| !k.starts_with("model.layers.4.")),
        "MTP layer kept"
    );
    assert!(weights.contains_key("model.layers.0.self_attn.qkv_proj.weight"));
    assert!(weights.contains_key("model.layers.0.self_attn.qkv_conv.conv.weight"));
    assert!(weights.contains_key("model.layers.1.self_attn.embed_q.weight"));
    assert!(weights.contains_key("model.layers.1.attn_hc.fn"));
    assert!(weights.contains_key("visual.patch_embed.proj.weight"));
    assert!(!weights.keys().any(|k| k.contains("hc_head")));
    let conv = get(&weights, "model.layers.0.self_attn.qkv_conv.conv.weight");
    assert_eq!(mlxcel_core::array_shape(conv), vec![3 * 64, 4, 1]);
    let patch = get(&weights, "visual.patch_embed.proj.weight");
    assert_eq!(mlxcel_core::array_shape(patch), vec![32, 2, 14, 14, 3]);
    let down = get(&weights, "visual.downsample.weight");
    assert_eq!(mlxcel_core::array_shape(down), vec![32, 2, 2, 32]);
}

// (a) One KDA layer.

fn kda_layer(model: &Glm5NextModel) -> &KimiK3DeltaAttention {
    match &model.layers[0].mixer {
        Mixer::Linear(kda) => kda,
        Mixer::Sparse(_) => panic!("layer 0 is KDA"),
    }
}

#[test]
fn kda_prefill_and_decode_match_the_reference() {
    let _rt = runtime();
    let exp = expected();
    let model = load_model();
    let kda = kda_layer(&model);
    let x = get(&exp, "kda.x");

    let prefill = kda.forward(x, &mut KimiK3DeltaCache::new());
    let want = to_f32(get(&exp, "kda.prefill"));
    let diff = max_abs_diff(&to_f32(&prefill), &want);
    assert!(diff < TOLERANCE, "KDA prefill: max diff {diff}");

    let mut cache = KimiK3DeltaCache::new();
    let len = mlxcel_core::array_shape(x)[1];
    let steps: Vec<_> = (0..len)
        .map(|t| kda.forward(&slice_seq(x, t, t + 1), &mut cache))
        .collect();
    let refs: Vec<&MlxArray> = steps.iter().map(|s| &**s).collect();
    let decode = mlxcel_core::concatenate_many(&refs, 1);
    let decode = to_f32(&decode);
    let diff = max_abs_diff(&decode, &to_f32(get(&exp, "kda.decode")));
    assert!(
        diff < TOLERANCE,
        "KDA step decode vs reference: max diff {diff}"
    );
    let diff = max_abs_diff(&decode, &to_f32(&prefill));
    assert!(
        diff < TOLERANCE,
        "KDA step decode vs prefill: max diff {diff}"
    );
    assert_eq!(cache.offset, len);
}

/// The arm that drops the KDA gate lower bound must disagree with the
/// reference (and agree with the reference's own unbounded run).
#[test]
fn kda_without_the_lower_bound_fails_the_reference() {
    let _rt = runtime();
    let exp = expected();
    let weights = sanitized_fixture_weights();
    let config = text_config();
    let (gs, bits) = config.group_size_and_bits();
    let spec = KdaSpec {
        hidden_size: config.hidden_size,
        num_heads: config.linear_num_heads,
        head_dim: config.linear_head_dim,
        kernel_size: config.linear_conv_kernel_dim,
        gate_lower_bound: None,
        use_full_rank_gate: false,
        rms_norm_eps: config.rms_norm_eps,
        group_size: gs,
        bits,
    };
    let act = mlxcel_core::dtype::FLOAT32;
    let unbounded =
        KimiK3DeltaAttention::from_spec(&weights, &spec, "model.layers.0.self_attn", act)
            .expect("unbounded KDA");
    let x = get(&exp, "kda.x");
    let got = to_f32(&unbounded.forward(x, &mut KimiK3DeltaCache::new()));
    let gap = max_abs_diff(&got, &to_f32(get(&exp, "kda.prefill")));
    assert!(
        gap > 0.1,
        "the unbounded gate is within {gap} of the bounded reference"
    );
    let diff = max_abs_diff(&got, &to_f32(get(&exp, "kda.prefill_unbounded")));
    assert!(
        diff < TOLERANCE,
        "unbounded KDA vs reference's unbounded run: {diff}"
    );
}

// (b) The pooled indexer.

/// An empty sparse-layer state with its own indexer.
fn fresh_sparse() -> SparseCache {
    SparseCache::new(true, pool_step(text_config().index_kpool as i32))
}

fn indexer_selection(
    model: &Glm5NextModel,
    x: &MlxArray,
    q_resid: &MlxArray,
    cache: &mut SparseCache,
    offset: i32,
) -> Vec<i32> {
    let Mixer::Sparse(attn) = &model.layers[1].mixer else {
        panic!("layer 1 is sparse")
    };
    let indexer = attn.indexer().expect("layer 1 runs its own indexer");
    match indexer.select(x, q_resid, cache, offset) {
        TopkSelection::Indices(idx) => to_i32(&idx),
        TopkSelection::Dense => panic!("the fixture prompt outgrows the pool budget"),
    }
}

#[test]
fn indexer_selects_the_reference_pools_and_tail() {
    let _rt = runtime();
    let exp = expected();
    let model = load_model();
    let x = get(&exp, "idx.x");
    let q = get(&exp, "idx.q_resid");

    let got = indexer_selection(&model, x, q, &mut fresh_sparse(), 0);
    let want = to_i32(get(&exp, "idx.topk"));
    assert_eq!(got, want, "uncached top-k");
    // The last query (position 22) keeps its partial tail 20, 21, 22.
    let width = mlxcel_core::array_shape(get(&exp, "idx.topk"))[2] as usize;
    assert_eq!(&got[22 * width + width - 3..23 * width], &[20, 21, 22]);

    // Cached: an 18-token prefill, then one token at a time.
    let mut cache = fresh_sparse();
    let mut rows = indexer_selection(
        &model,
        &slice_seq(x, 0, 18),
        &slice_seq(q, 0, 18),
        &mut cache,
        0,
    );
    for t in 18..23 {
        rows.extend(indexer_selection(
            &model,
            &slice_seq(x, t, t + 1),
            &slice_seq(q, t, t + 1),
            &mut cache,
            t,
        ));
    }
    assert_eq!(rows, to_i32(get(&exp, "idx.topk_cached")), "cached top-k");
}

#[test]
fn indexer_reports_dense_while_every_pool_fits() {
    let _rt = runtime();
    let exp = expected();
    let model = load_model();
    let Mixer::Sparse(attn) = &model.layers[1].mixer else {
        panic!("layer 1 is sparse")
    };
    let indexer = attn.indexer().expect("indexer");
    let x = slice_seq(get(&exp, "idx.x"), 0, 11);
    let q = slice_seq(get(&exp, "idx.q_resid"), 0, 11);
    let mut cache = fresh_sparse();
    // 11 tokens: two complete pools, within the two-pool budget.
    assert!(matches!(
        indexer.select(&x, &q, &mut cache, 0),
        TopkSelection::Dense
    ));
    // The pools still accumulate (two complete, three tokens pending) in
    // one step of the pooled buffer.
    assert_eq!(
        cache.pooled.capacity(),
        pool_step(text_config().index_kpool as i32)
    );
    assert_eq!(
        mlxcel_core::array_shape(cache.pool_key.as_ref().unwrap())[1],
        3
    );
}

// (c) + (d) The four-layer model.

pub(crate) fn prompt_tokens() -> (Vec<i32>, Vec<i32>) {
    let tokens: Vec<i32> = expected_json()["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|v| v.as_i64().expect("token") as i32)
        .collect();
    let prompt = tokens[..23].to_vec();
    let decode = tokens[23..].to_vec();
    (prompt, decode)
}

#[test]
fn model_prefill_matches_the_reference_and_reuses_the_shared_selection() {
    let _rt = runtime();
    let exp = expected();
    let model = load_model();
    let (prompt, _) = prompt_tokens();
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
    let mut caches = model.fresh_caches();
    let got = to_f32(&model.forward_row(&ids, None, &mut caches, None));
    let diff = max_abs_diff(&got, &to_f32(get(&exp, "model.prefill")));
    assert!(diff < TOLERANCE, "4-layer prefill logits: max diff {diff}");
    // (c) A shared layer attending densely instead of reusing layer 1's
    // selection lands far from these logits.
    let gap = max_abs_diff(&got, &to_f32(get(&exp, "model.prefill_dense_shared")));
    assert!(
        gap > 0.3,
        "output is within {gap} of the dense-shared logits"
    );
}

#[test]
fn model_decode_matches_the_reference() {
    let _rt = runtime();
    let exp = expected();
    let model = load_model();
    let (prompt, decode) = prompt_tokens();
    let mut caches = model.fresh_caches();
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
    let mut rows = to_f32(&model.forward_row(&ids, None, &mut caches, Some(prompt.len() - 1)));
    for &tok in &decode {
        let ids = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        rows.extend(to_f32(&model.forward_row(&ids, None, &mut caches, None)));
    }
    let want = to_f32(get(&exp, "model.decode"));
    // Row 0 is the prompt's last position, then one row per decode token.
    let diff = max_abs_diff(&rows, &want);
    assert!(diff < TOLERANCE, "decode logits: max diff {diff}");
}

#[test]
fn model_chunked_prefill_matches_the_full_prefill() {
    let _rt = runtime();
    let exp = expected();
    let model = load_model();
    let (prompt, _) = prompt_tokens();
    let want = to_f32(get(&exp, "model.prefill"));
    let vocab = 64;
    let mut caches = model.fresh_caches();
    let mut start = 0;
    for len in [9, 7, 7] {
        let ids = mlxcel_core::from_slice_i32(&prompt[start..start + len], &[1, len as i32]);
        let got = to_f32(&model.forward_row(&ids, None, &mut caches, None));
        let diff = max_abs_diff(&got, &want[start * vocab..(start + len) * vocab]);
        assert!(
            diff < TOLERANCE,
            "chunk {start}..{}: max diff {diff}",
            start + len
        );
        start += len;
    }
}

#[test]
fn layer_state_forward_matches_the_direct_forward() {
    use mlxcel_core::generate::LanguageModel;
    let _rt = runtime();
    let exp = expected();
    let model = load_model();
    let (prompt, decode) = prompt_tokens();
    let mut state = model.make_layer_state().expect("layer state");
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
    let request =
        mlxcel_core::cache::LayerStateForward::tokens(&ids).with_last_pos(Some(prompt.len() - 1));
    let mut rows = to_f32(
        &model
            .forward_layer_state(&request, &mut [&mut state])
            .expect("prefill"),
    );
    for &tok in &decode {
        let ids = mlxcel_core::from_slice_i32(&[tok], &[1, 1]);
        let request = mlxcel_core::cache::LayerStateForward::tokens(&ids);
        rows.extend(to_f32(
            &model
                .forward_layer_state(&request, &mut [&mut state])
                .expect("decode"),
        ));
    }
    let diff = max_abs_diff(&rows, &to_f32(get(&exp, "model.decode")));
    assert!(diff < TOLERANCE, "layer-state decode: max diff {diff}");
    assert_eq!(state[1].offset(), (prompt.len() + decode.len()) as i32);
    assert_eq!(state[0].offset(), (prompt.len() + decode.len()) as i32);
}

// Final collapse.

/// The last hidden state is `norm(mean over the hyper-connection streams)`,
/// not DeepSeek V4's learned `HyperHead`: there is no `hc_head` weight to
/// load, and any learned or per-stream collapse misses the reference.
#[test]
fn final_collapse_is_the_mean_over_the_streams() {
    let _rt = runtime();
    let weights = sanitized_fixture_weights();
    assert!(
        weights.keys().all(|k| !k.contains("hc_head")),
        "the checkpoint ships no HyperHead"
    );
    assert!(
        super::super::deepseek_v4::hyper::HyperHead::from_weights(
            &weights,
            "model.hc_head",
            32,
            4,
            1e-6,
            1e-5,
        )
        .is_err(),
        "a HyperHead cannot be built from this checkpoint"
    );
    let exp = expected();
    let model = load_model();
    let (prompt, _) = prompt_tokens();
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
    let want = to_f32(get(&exp, "model.prefill"));

    // Run the stack by hand, then collapse two ways.
    let h = model.embed_tokens.forward(&ids);
    let h = mlxcel_core::expand_dims(&h, 2);
    let h = mlxcel_core::broadcast_to(&h, &[1, 23, 4, 32]);
    let mut h = mlxcel_core::contiguous(&h, false);
    let mut caches = model.fresh_caches();
    let mut topk = None;
    for (layer, cache) in model.layers.iter().zip(caches.iter_mut()) {
        h = layer.forward(&h, cache, &mut topk);
    }
    let head = |collapsed: &MlxArray| {
        let n = model.norm.forward(collapsed);
        to_f32(&model.lm_head.as_ref().expect("untied").forward(&n))
    };
    let mean = mlxcel_core::mean_axis_native_dtype(&h, 2, false);
    let diff = max_abs_diff(&head(&mean), &want);
    assert!(diff < TOLERANCE, "mean collapse vs reference: {diff}");
    let first_stream = mlxcel_core::squeeze_axis(&mlxcel_core::utils::slice_axis(&h, 2, 0, 1), 2);
    let gap = max_abs_diff(&head(&first_stream), &want);
    assert!(
        gap > 0.1,
        "a single-stream collapse is within {gap} of the reference"
    );
}

#[test]
fn config_refuses_an_unbounded_num_hidden_layers() {
    let err = resolve_err(|v| v["num_hidden_layers"] = json!(1025));
    assert!(err.contains("num_hidden_layers"), "{err}");
    assert!(err.contains("1024"), "{err}");
    let err = resolve_err(|v| v["num_hidden_layers"] = json!(0));
    assert!(err.contains("num_hidden_layers"), "{err}");
}
