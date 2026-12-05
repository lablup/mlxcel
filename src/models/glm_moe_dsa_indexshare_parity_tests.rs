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

//! GLM-5.2 IndexShare parity against the pinned mlx-lm reference (#2964).
//!
//! `tests/fixtures/glm_moe_dsa_indexshare/` is a tiny random-weight
//! `glm_moe_dsa` checkpoint whose eight layers follow GLM-5.2's own schedule
//! (`index_topk_freq` 4, `index_skip_topk_offset` 3): `F F F S S S F S`. The
//! shared layers ship no indexer weights, as in the released checkpoint. The
//! expected logits come from ml-explore/mlx-lm `glm_moe_dsa` at
//! `3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca`
//! (`tests/fixtures/generate_glm_moe_dsa_indexshare_fixture.py`, recorded in
//! `expected.json`). `index_topk` is 4 and every prompt is longer, so the
//! producers select and the consumers must reuse that selection.
//!
//! `expected.json` also carries the logits the same weights give when every
//! shared layer attends densely, which is what a loader that treats a shared
//! layer's missing indexer as the dense fallback computes. Each test checks
//! that the output is far from those as well as close to the reference.

use std::path::PathBuf;

use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::Value;

use super::GlmMoeDsaModel;

/// Reference agreement. The reference ran with TF32 off; a CUDA run of this
/// test keeps MLX's TF32 default, whose logit error on this model stays well
/// under this bound.
const TOLERANCE: f32 = 2e-2;

/// The smallest distance the dense-consumer logits must keep from the
/// output. The fixture's sharing-versus-dense gap is about 1.7.
const DENSE_SEPARATION: f32 = 0.5;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glm_moe_dsa_indexshare")
}

fn expected() -> Value {
    let text = std::fs::read_to_string(fixture_dir().join("expected.json"))
        .expect("read the IndexShare fixture's expected.json");
    serde_json::from_str(&text).expect("parse expected.json")
}

fn tokens(expected: &Value, key: &str) -> Vec<i32> {
    expected[key]
        .as_array()
        .unwrap_or_else(|| panic!("expected.json has no `{key}`"))
        .iter()
        .map(|v| v.as_i64().expect("token id") as i32)
        .collect()
}

fn rows(expected: &Value, key: &str) -> Vec<Vec<f32>> {
    expected[key]
        .as_array()
        .unwrap_or_else(|| panic!("expected.json has no `{key}`"))
        .iter()
        .map(|row| {
            row.as_array()
                .expect("logit row")
                .iter()
                .map(|v| v.as_f64().expect("logit") as f32)
                .collect()
        })
        .collect()
}

fn load() -> GlmMoeDsaModel {
    let (model, _) = GlmMoeDsaModel::load(fixture_dir()).expect("load the IndexShare fixture");
    model
}

/// `[1, L, V]` (or `[B, 1, V]`) logits as `L` (or `B`) rows.
fn logit_rows(logits: &MlxArray) -> Vec<Vec<f32>> {
    mlxcel_core::eval(logits);
    let shape = mlxcel_core::array_shape(logits);
    let vocab = *shape.last().expect("logits rank") as usize;
    let flat = mlxcel_core::astype(logits, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::utils::array_to_vec_f32(&flat)
        .chunks(vocab)
        .map(<[f32]>::to_vec)
        .collect()
}

fn max_abs_diff(got: &[Vec<f32>], want: &[Vec<f32>]) -> f32 {
    assert_eq!(got.len(), want.len(), "row count");
    got.iter()
        .zip(want)
        .flat_map(|(g, w)| {
            assert_eq!(g.len(), w.len(), "vocab width");
            g.iter().zip(w).map(|(a, b)| (a - b).abs())
        })
        .fold(0.0, f32::max)
}

/// Agreement with the reference rows and separation from the dense-consumer
/// rows, when the fixture has them.
fn assert_matches(what: &str, got: &[Vec<f32>], want: &[Vec<f32>], dense: Option<&[Vec<f32>]>) {
    let diff = max_abs_diff(got, want);
    assert!(
        diff < TOLERANCE,
        "{what}: max |logit - reference| = {diff} (tolerance {TOLERANCE})"
    );
    if let Some(dense) = dense {
        let gap = max_abs_diff(got, dense);
        assert!(
            gap > DENSE_SEPARATION,
            "{what}: output is within {gap} of the dense-consumer logits; the shared layers \
             did not reuse their producer's selection"
        );
    }
}

fn forward(model: &GlmMoeDsaModel, ids: &[i32], caches: &mut [KVCache]) -> Vec<Vec<f32>> {
    let input = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
    logit_rows(&model.forward(&input, caches, None))
}

fn decode(model: &GlmMoeDsaModel, ids: &[i32], caches: &mut [KVCache]) -> Vec<Vec<f32>> {
    ids.iter()
        .map(|&id| forward(model, &[id], caches).remove(0))
        .collect()
}

fn runtime() -> (impl Sized, impl Sized) {
    let guard = crate::models::embedding_test_support::mlx_test_guard();
    (guard, crate::initialize_runtime())
}

#[test]
fn indexshare_prefill_and_decode_match_the_reference() {
    let _rt = runtime();
    let exp = expected();
    let model = load();
    let mut caches = model.make_caches();

    let prefill = forward(&model, &tokens(&exp, "prompt_a"), &mut caches);
    assert_matches(
        "full prefill",
        &prefill,
        &rows(&exp, "a_prefill_logits"),
        Some(&rows(&exp, "a_dense_consumer_prefill_logits")),
    );
    let steps = decode(&model, &tokens(&exp, "decode_a"), &mut caches);
    assert_matches(
        "decode",
        &steps,
        &rows(&exp, "a_decode_logits"),
        Some(&rows(&exp, "a_dense_consumer_decode_logits")),
    );
}

#[test]
fn indexshare_chunked_prefill_matches_the_full_prefill_reference() {
    let _rt = runtime();
    let exp = expected();
    let model = load();
    let prompt = tokens(&exp, "prompt_a");
    let want = rows(&exp, "a_prefill_logits");

    // Chunks of 5, 4 and 3: the first already exceeds `index_topk` (4), and
    // the later ones select over the cached prefix.
    let mut caches = model.make_caches();
    let mut start = 0;
    for len in [5, 4, 3] {
        let got = forward(&model, &prompt[start..start + len], &mut caches);
        assert_matches(
            &format!("prefill chunk {start}..{}", start + len),
            &got,
            &want[start..start + len],
            None,
        );
        start += len;
    }
    let steps = decode(&model, &tokens(&exp, "decode_a"), &mut caches);
    assert_matches(
        "decode after a chunked prefill",
        &steps,
        &rows(&exp, "a_decode_logits"),
        Some(&rows(&exp, "a_dense_consumer_decode_logits")),
    );
}

#[test]
fn indexshare_cache_reuse_reset_and_distinct_requests_stay_isolated() {
    let _rt = runtime();
    let exp = expected();
    let model = load();
    let prompt_a = tokens(&exp, "prompt_a");
    let want_a = rows(&exp, "a_prefill_logits");

    // Reuse: rewind four positions of a finished prefill and feed them again.
    let mut caches = model.make_caches();
    forward(&model, &prompt_a, &mut caches);
    for cache in caches.iter_mut() {
        assert_eq!(cache.trim(4), 4, "every layer rewinds four positions");
    }
    let n = prompt_a.len();
    let again = forward(&model, &prompt_a[n - 4..], &mut caches);
    assert_matches(
        "re-fed suffix after a cache rewind",
        &again,
        &want_a[n - 4..],
        Some(&rows(&exp, "a_dense_consumer_prefill_logits")[n - 4..]),
    );

    // A distinct request on fresh caches right after: nothing of request A's
    // selection may leak into it.
    let mut fresh = model.make_caches();
    let prefill_b = forward(&model, &tokens(&exp, "prompt_b"), &mut fresh);
    assert_matches(
        "second request prefill",
        &prefill_b,
        &rows(&exp, "b_prefill_logits"),
        None,
    );
    let steps_b = decode(&model, &tokens(&exp, "decode_b"), &mut fresh);
    assert_matches(
        "second request decode",
        &steps_b,
        &rows(&exp, "b_decode_logits"),
        None,
    );

    // And request A's caches still decode as A after B ran.
    let steps_a = decode(&model, &tokens(&exp, "decode_a"), &mut caches);
    assert_matches(
        "first request decode after the second ran",
        &steps_a,
        &rows(&exp, "a_decode_logits"),
        None,
    );
}

#[test]
fn indexshare_batched_decode_rows_match_their_own_reference() {
    let _rt = runtime();
    let exp = expected();
    let model = load();
    let mut caches_a = model.make_caches();
    let mut caches_b = model.make_caches();
    forward(&model, &tokens(&exp, "prompt_a"), &mut caches_a);
    forward(&model, &tokens(&exp, "prompt_b"), &mut caches_b);

    let decode_a = tokens(&exp, "decode_a");
    let decode_b = tokens(&exp, "decode_b");
    let want_a = rows(&exp, "a_decode_logits");
    let want_b = rows(&exp, "b_decode_logits");
    let dense_a = rows(&exp, "a_dense_consumer_decode_logits");
    let mut got_a = Vec::new();
    let mut got_b = Vec::new();
    for (&ta, &tb) in decode_a.iter().zip(&decode_b) {
        let input = mlxcel_core::from_slice_i32(&[ta, tb], &[2, 1]);
        let logits: UniquePtr<MlxArray> = {
            let mut batch: Vec<&mut [KVCache]> =
                vec![caches_a.as_mut_slice(), caches_b.as_mut_slice()];
            model.forward_batched(&input, &mut batch, None)
        };
        let mut step = logit_rows(&logits);
        got_b.push(step.pop().expect("row b"));
        got_a.push(step.pop().expect("row a"));
    }
    assert_matches("batched decode row A", &got_a, &want_a, Some(&dense_a));
    assert_matches("batched decode row B", &got_b, &want_b, None);
}

/// Prefill, decode and batched decode logits over the A/B prompts.
fn run_requests(model: &GlmMoeDsaModel, exp: &Value) -> Vec<Vec<f32>> {
    let mut caches_a = model.make_caches();
    let mut caches_b = model.make_caches();
    let mut out = forward(model, &tokens(exp, "prompt_a"), &mut caches_a);
    out.extend(forward(model, &tokens(exp, "prompt_b"), &mut caches_b));
    out.extend(decode(model, &tokens(exp, "decode_a")[..2], &mut caches_a));
    for (&ta, &tb) in tokens(exp, "decode_a")[2..]
        .iter()
        .zip(&tokens(exp, "decode_b")[2..])
    {
        out.extend(decode(model, &[tb], &mut caches_b));
        let input = mlxcel_core::from_slice_i32(&[ta, tb], &[2, 1]);
        let mut batch: Vec<&mut [KVCache]> = vec![caches_a.as_mut_slice(), caches_b.as_mut_slice()];
        out.extend(logit_rows(&model.forward_batched(&input, &mut batch, None)));
    }
    out
}

/// `MLXCEL_DSA_DENSE` drops every producer's indexer at load. The consumers
/// then follow their dense producers instead of refusing for want of a
/// selection, and the model runs exactly as one with no indexers at all.
#[test]
fn indexshare_under_the_dense_diagnostic_runs_fully_dense() {
    let _rt = runtime();
    let exp = expected();
    let config: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_dir().join("config.json")).expect("read config"),
    )
    .expect("parse config");
    let weights = crate::models::load_text_weights(fixture_dir(), None).expect("fixture weights");

    let forced = {
        let _env = crate::test_support::env_lock::env_lock();
        let saved = std::env::var_os("MLXCEL_DSA_DENSE");
        // SAFETY: the env lock serializes environment access in tests.
        unsafe { std::env::set_var("MLXCEL_DSA_DENSE", "1") };
        let args: super::ModelArgs = serde_json::from_value(config.clone()).unwrap();
        let model = GlmMoeDsaModel::from_weights(&weights, &args);
        // SAFETY: as above.
        unsafe {
            match saved {
                Some(v) => std::env::set_var("MLXCEL_DSA_DENSE", v),
                None => std::env::remove_var("MLXCEL_DSA_DENSE"),
            }
        }
        model.expect("the dense diagnostic loads a shared schedule")
    };

    let mut legacy_config = config;
    legacy_config["indexer_types"] = serde_json::json!(vec!["full"; 8]);
    let legacy_args: super::ModelArgs = serde_json::from_value(legacy_config).unwrap();
    let mut legacy_weights = crate::models::load_text_weights(fixture_dir(), None).unwrap();
    legacy_weights.retain(|k, _| !k.contains(".self_attn.indexer."));
    let dense = GlmMoeDsaModel::from_weights(&legacy_weights, &legacy_args)
        .expect("indexer-free legacy model");

    let got = run_requests(&forced, &exp);
    let want = run_requests(&dense, &exp);
    let diff = max_abs_diff(&got, &want);
    assert!(
        diff < 1e-5,
        "dense diagnostic vs indexer-free model: {diff}"
    );
    // And it is not the sharing result.
    let sharing = run_requests(&load(), &exp);
    assert!(max_abs_diff(&got, &sharing) > DENSE_SEPARATION);
}
