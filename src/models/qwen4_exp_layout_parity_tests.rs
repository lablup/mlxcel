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

//! One tiny `qwen4_moe` model in the two tensor layouts the public
//! Qwen4-35B-A3B checkpoints use, against mlx-vlm's logits (issue #3767).
//!
//! `tests/fixtures/qwen4_moe/generate_fixtures.py` writes the same float32
//! model as `hf_layout.safetensors` (checked through mlx-vlm's own sanitize)
//! and as `mlx_lm_layout.safetensors` (the output of the
//! ml-explore/mlx-lm#2141 converter: merged block inject, one n-gram table
//! per head, norms folded to `1 + w`), and records mlx-vlm's logits for a
//! 40-token prefill and eight decode steps. Both files go through the
//! production sanitize here and must reproduce those logits.

use mlxcel_core::weights::{WeightMap, load_safetensors};
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde_json::Value;

use super::config::text_config_from_full;
use super::ple::{NgramHasher, ShardedEmbedding};
use super::sanitize::{SanitizeOptions, SanitizedWeights, sanitize_weights_with};
use super::{NormStorage, Qwen4ExpModel, ResolvedQwen4ExpConfig};

/// The whole-model tolerance of `qwen4_exp_parity_tests.rs`: float32 on both
/// sides, relative to the largest upstream magnitude.
const RTOL: f32 = 1e-5;

const HF_LAYOUT: &str = "hf_layout.safetensors";
const MLX_LM_LAYOUT: &str = "mlx_lm_layout.safetensors";

fn fixture_path(name: &str) -> String {
    format!(
        "{}/tests/fixtures/qwen4_moe/{name}",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn reference() -> Value {
    let path = fixture_path("reference.json");
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}")))
        .expect("reference.json parses")
}

fn layout(name: &str) -> WeightMap {
    load_safetensors(fixture_path(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn config(reference: &Value) -> ResolvedQwen4ExpConfig {
    text_config_from_full(&reference["config"]).expect("fixture config resolves")
}

fn sanitized(name: &str, reference: &Value, options: SanitizeOptions) -> SanitizedWeights {
    sanitize_weights_with(layout(name), &config(reference), options)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn model(name: &str, reference: &Value, options: SanitizeOptions) -> Qwen4ExpModel {
    let mut config = config(reference);
    let weights = sanitize_weights_with(layout(name), &config, options)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    for (inject, source) in &weights.split_injects {
        config.quantization.inherit(inject, source);
    }
    Qwen4ExpModel::from_weights(&weights.text, &config).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn values(array: &MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, dtype::FLOAT32);
    mlxcel_core::eval(&array);
    mlxcel_core::array_to_raw_bytes(&array)
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4-byte chunk")))
        .collect()
}

fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("float list")
        .iter()
        .map(|v| v.as_f64().expect("float") as f32)
        .collect()
}

fn tokens(value: &Value) -> Vec<i32> {
    value
        .as_array()
        .expect("int list")
        .iter()
        .map(|v| v.as_i64().expect("int") as i32)
        .collect()
}

/// `max |actual - upstream| / max |upstream|` for one logits tensor.
fn relative_error(actual: &MlxArray, expected: &[f32]) -> f32 {
    let actual = values(actual);
    assert_eq!(actual.len(), expected.len(), "logit count");
    let diff = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0, f32::max);
    let scale = expected.iter().fold(0.0f32, |max, v| max.max(v.abs()));
    diff / scale
}

/// The worst relative logit error over the prefill and the eight
/// teacher-forced decode steps.
fn worst_error(model: &Qwen4ExpModel, reference: &Value) -> f32 {
    let prompt = tokens(&reference["prompt"]);
    let mut caches = model.make_internal_caches();
    let ids = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
    let hidden = model.forward_hidden(&ids, None, &mut caches, None);
    let mut worst = relative_error(
        &model.logits(&hidden),
        &floats(&reference["prefill_logits"]),
    );
    let steps = tokens(&reference["decode_tokens"]);
    assert_eq!(steps.len(), 8, "the fixture records eight decode steps");
    for (token, logits) in steps
        .iter()
        .zip(reference["decode_logits"].as_array().unwrap())
    {
        let token = mlxcel_core::from_slice_i32(&[*token], &[1, 1]);
        let hidden = model.forward_hidden(&token, None, &mut caches, None);
        worst = worst.max(relative_error(&model.logits(&hidden), &floats(logits)));
    }
    worst
}

/// The fixture files really are the two layouts, so a regenerated fixture
/// that drifted to another layout cannot keep these tests green.
#[test]
fn the_fixtures_are_the_two_public_layouts() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let hf = layout(HF_LAYOUT);
    assert!(hf.contains_key("model.language_model.layers.0.mlp.experts.gate_up_proj"));
    assert!(hf.contains_key(
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"
    ));
    assert!(hf.contains_key(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    ));
    assert!(hf.contains_key("model.language_model.layers.1.ple.ple_embedding.layer_multipliers"));
    assert!(hf.contains_key("model.visual.patch_embed.proj.weight"));
    assert!(hf.contains_key("mtp.fc_hidden.weight"));

    let lm = layout(MLX_LM_LAYOUT);
    assert!(
        lm.keys()
            .all(|key| key.starts_with("model.") || key.starts_with("lm_head."))
    );
    assert!(!lm.keys().any(|key| key.contains("block_inject_weight")));
    assert!(
        !lm.keys()
            .any(|key| key.contains(".shards.") || key.contains("layer_multipliers"))
    );
    // hc_lowrank 6 + hc_count 4 rows.
    let merged = &lm["model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"];
    assert_eq!(mlxcel_core::array_shape(merged), [10, 64]);
    for head in 0..4 {
        assert!(lm.contains_key(&format!(
            "model.layers.1.ple.ple_embedding.ngram_embedding.{head}.weight"
        )));
    }
    assert_eq!(
        mlxcel_core::array_shape(&lm["model.vision_tower.patch_embed.proj.weight"]).len(),
        2
    );

    // Folded: the same norm is `w` in one file and `1 + w` in the other.
    let key = "layers.0.attn_hyper_connection.hc_norm.weight";
    let raw = values(&hf[&format!("model.language_model.{key}")]);
    let folded = values(&lm[&format!("model.{key}")]);
    for (w, one_plus_w) in raw.iter().zip(&folded) {
        assert_eq!(1.0 + w, *one_plus_w);
    }
}

#[test]
fn the_hugging_face_layout_matches_mlx_vlm_for_prefill_and_eight_decode_steps() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let reference = reference();
    let weights = sanitized(HF_LAYOUT, &reference, SanitizeOptions::default());
    assert_eq!(weights.norm_storage, Some(NormStorage::ZeroCentered));
    assert!(weights.split_injects.is_empty());
    assert!(!weights.mlx_lm_vision);
    assert!(!weights.text.keys().any(|key| key.contains("mtp.")));

    let model = model(HF_LAYOUT, &reference, SanitizeOptions::default());
    let error = worst_error(&model, &reference);
    assert!(
        error <= RTOL,
        "Hugging Face layout: relative logit error {error:e}"
    );
}

#[test]
fn the_mlx_lm_layout_matches_mlx_vlm_for_prefill_and_eight_decode_steps() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let reference = reference();
    let weights = sanitized(MLX_LM_LAYOUT, &reference, SanitizeOptions::default());
    assert_eq!(weights.norm_storage, Some(NormStorage::Folded));
    // Two hyper-connections on each of the four layers.
    assert_eq!(weights.split_injects.len(), 8);
    assert!(weights.mlx_lm_vision);

    let model = model(MLX_LM_LAYOUT, &reference, SanitizeOptions::default());
    let error = worst_error(&model, &reference);
    assert!(
        error <= RTOL,
        "mlx-lm layout: relative logit error {error:e}"
    );
}

/// Negative control: the same production path with the layout detection
/// skipped, in both directions. A folded checkpoint read as `w` (what a
/// marker-only rule did to mlx-lm conversions) and a `w` checkpoint read as
/// folded both load without error and both miss the reference by orders of
/// magnitude more than the tolerance. Without the detection the two tests
/// above cannot pass.
#[test]
fn skipping_the_norm_fold_detection_breaks_parity_in_both_directions() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let reference = reference();
    for (name, wrong) in [
        (MLX_LM_LAYOUT, NormStorage::ZeroCentered),
        (HF_LAYOUT, NormStorage::Folded),
    ] {
        let model = model(
            name,
            &reference,
            SanitizeOptions {
                optiq_marker: false,
                norm_storage_override: Some(wrong),
                ..SanitizeOptions::default()
            },
        );
        let error = worst_error(&model, &reference);
        assert!(
            error > 1000.0 * RTOL,
            "{name} read as {wrong:?} stays within {error:e} of the reference: the negative \
             control no longer shows that the fold matters"
        );
    }
}

/// Both layouts sanitize to the same text tensors, so everything downstream
/// of the loader sees one model.
#[test]
fn both_layouts_sanitize_to_the_same_text_tensors() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let reference = reference();
    let hf = sanitized(HF_LAYOUT, &reference, SanitizeOptions::default());
    let lm = sanitized(MLX_LM_LAYOUT, &reference, SanitizeOptions::default());
    let is_table = |key: &str| key.contains(".ple_embedding.");
    let mut compared = 0;
    for (key, value) in &hf.text {
        if is_table(key) {
            continue;
        }
        let other = lm
            .text
            .get(key)
            .unwrap_or_else(|| panic!("the mlx-lm layout has no {key}"));
        assert_eq!(
            mlxcel_core::array_shape(value),
            mlxcel_core::array_shape(other),
            "{key}"
        );
        let (a, b) = (values(value), values(other));
        let diff = a
            .iter()
            .zip(&b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        // `(1 + w) - 1` rounds once in float32; everything else is a copy.
        assert!(diff <= 1.2e-7, "{key}: {diff:e}");
        compared += 1;
    }
    assert_eq!(
        compared,
        lm.text.keys().filter(|key| !is_table(key)).count(),
        "the mlx-lm layout has text tensors the Hugging Face layout lacks"
    );
}

/// The per-head tables are the same logical table as the row shards: every
/// id a head can hash to reads the same row from either.
#[test]
fn per_head_tables_read_the_same_rows_as_the_row_shards() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let reference = reference();
    let config = config(&reference);
    let prefix = "model.layers.1.ple.ple_embedding.ngram_embedding";
    let hf = sanitized(HF_LAYOUT, &reference, SanitizeOptions::default());
    let lm = sanitized(MLX_LM_LAYOUT, &reference, SanitizeOptions::default());
    assert!(!ShardedEmbedding::is_per_head(&hf.text, prefix));
    assert!(ShardedEmbedding::is_per_head(&lm.text, prefix));

    let shard_rows =
        ShardedEmbedding::stored_rows(&hf.text, prefix, config.raw.split_ngram_parts).unwrap();
    let hasher = NgramHasher::new(&config, 0, shard_rows).unwrap();
    let width = config.ple_embed_dim / hasher.ngram_heads();
    let shards =
        ShardedEmbedding::from_weights(&hf.text, &config, prefix, hasher.padded_vocab_size, width)
            .unwrap();

    let head_rows =
        ShardedEmbedding::stored_head_rows(&lm.text, prefix, config.ngram_heads()).unwrap();
    // The hash state the mlx-lm layout dropped is derived from the config.
    assert_eq!(NgramHasher::new(&config, 0, head_rows).unwrap(), {
        let mut same = hasher.clone();
        same.padded_vocab_size = hasher.padded_vocab_size;
        same
    });
    let heads = ShardedEmbedding::from_head_tables(
        &lm.text,
        &config,
        prefix,
        &hasher.head_vocab_sizes,
        width,
    )
    .unwrap();
    assert_eq!(heads.row_count(), head_rows);
    assert_eq!(
        head_rows,
        hasher.head_vocab_sizes.iter().sum::<i64>() as u64
    );

    let ids: Vec<i64> = (0..head_rows as i64).collect();
    assert_eq!(values(&shards.lookup(&ids)), values(&heads.lookup(&ids)));
}

/// `ngram_embedding.weight_scale` scales what the PLE embedding returns by
/// exactly that factor.
#[test]
fn a_non_unit_weight_scale_scales_the_ple_embedding_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let reference = reference();
    let config = config(&reference);
    let prefix = "model.layers.1.ple.ple_embedding.ngram_embedding";
    const SCALE: f32 = 2.5;

    let rows = |scale: Option<f32>| -> Vec<f32> {
        let mut raw = layout(HF_LAYOUT);
        if let Some(scale) = scale {
            raw.insert(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
                    .to_string(),
                mlxcel_core::from_slice_f32(&[scale], &[]),
            );
        }
        let weights = sanitize_weights_with(raw, &config, SanitizeOptions::default()).unwrap();
        assert!(!weights.text.keys().any(|key| key.ends_with("weight_scale")));
        let stored =
            ShardedEmbedding::stored_rows(&weights.text, prefix, config.raw.split_ngram_parts)
                .unwrap();
        let hasher = NgramHasher::new(&config, 0, stored).unwrap();
        let table = ShardedEmbedding::from_weights(
            &weights.text,
            &config,
            prefix,
            hasher.padded_vocab_size,
            config.ple_embed_dim / hasher.ngram_heads(),
        )
        .unwrap();
        // The ids a real prompt hashes to, through the model's own hasher.
        let prompt: Vec<i64> = tokens(&reference["prompt"])
            .iter()
            .map(|&t| t as i64)
            .collect();
        let (ids, _) = hasher.ids(&hasher.initial_context(), &prompt);
        values(&table.lookup(&ids))
    };

    let plain = rows(None);
    assert_eq!(plain, rows(Some(1.0)));
    let scaled = rows(Some(SCALE));
    assert!(plain.iter().any(|v| *v != 0.0));
    for (row, base) in scaled.iter().zip(&plain) {
        assert_eq!(*row, base * SCALE);
    }
}

fn mlx_patch_embed(weights: &UniquePtr<MlxArray>) -> Vec<f32> {
    values(weights)
}

/// The mlx-lm tower's 2-D patch embedding, restored to the Conv3d layout,
/// is the tensor the Hugging Face layout holds once that is normalized.
#[test]
fn the_mlx_lm_vision_tower_maps_onto_the_same_tensors() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let reference = reference();
    let hf = sanitized(HF_LAYOUT, &reference, SanitizeOptions::default());
    let lm = sanitized(MLX_LM_LAYOUT, &reference, SanitizeOptions::default());
    let mut hf_keys: Vec<&String> = hf.vision.keys().collect();
    let mut lm_keys: Vec<&String> = lm.vision.keys().collect();
    hf_keys.sort();
    lm_keys.sort();
    assert_eq!(hf_keys, lm_keys);
    assert!(hf_keys.iter().all(|key| key.starts_with("vision_tower.")));
    assert!(!lm.text.keys().any(|key| key.contains("vision_tower")));
    for key in hf_keys {
        if key.ends_with("patch_embed.proj.weight") {
            continue;
        }
        assert_eq!(values(&hf.vision[key]), values(&lm.vision[key]), "{key}");
    }
    // Torch (O, C, T, H, W) flattened is exactly mlx-lm's Linear weight.
    let key = "vision_tower.patch_embed.proj.weight";
    assert_eq!(mlxcel_core::array_shape(&hf.vision[key]), [8, 3, 2, 2, 2]);
    assert_eq!(mlxcel_core::array_shape(&lm.vision[key]), [8, 24]);
    assert_eq!(
        mlx_patch_embed(&hf.vision[key]),
        mlx_patch_embed(&lm.vision[key])
    );
}
