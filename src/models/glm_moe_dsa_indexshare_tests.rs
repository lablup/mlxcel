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

//! GLM-5.2 IndexShare schedule parsing, validation and loading (#2964).

use std::path::PathBuf;

use serde_json::{Value, json};

use super::indexshare::{IndexShareConfig, full_indexer_layers};
use super::{GlmMoeDsaModel, ModelArgs};
use crate::distributed::pipeline::LayerFilter;
use crate::models::deepseek_v32::{DeepSeekV32StageModel, IndexerType};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glm_moe_dsa_indexshare")
}

fn read_json(name: &str) -> Value {
    let text = std::fs::read_to_string(fixture_dir().join(name)).expect("read fixture");
    serde_json::from_str(&text).expect("parse fixture")
}

fn letters(types: &[IndexerType]) -> String {
    types
        .iter()
        .map(|t| match t {
            IndexerType::Full => 'F',
            IndexerType::Shared => 'S',
        })
        .collect()
}

fn share(value: Value) -> IndexShareConfig {
    serde_json::from_value(value).expect("parse IndexShare fields")
}

/// The tiny fixture's config with `edit` applied.
fn tiny_args(edit: impl FnOnce(&mut Value)) -> ModelArgs {
    let mut cfg = read_json("config.json");
    edit(&mut cfg);
    serde_json::from_value(cfg).expect("parse the tiny GLM config")
}

/// The layers of mlx-community/GLM-5.2-4bit (rev `6832ff4c`) whose
/// `model.safetensors.index.json` lists `self_attn.indexer.wk.weight`.
const GLM52_INDEXER_LAYERS: [usize; 21] = [
    0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74,
];

#[test]
fn the_resolution_matches_the_reference_for_every_schedule_source() {
    // `expected.json` records mlx-lm's own `indexer_types` derivation for
    // explicit lists, `F`/`S` strings, lists, freq/offset schedules and the
    // defaults, including an explicit list that disagrees with its fields.
    let expected = read_json("expected.json");
    let cases = expected["schedule_cases"]
        .as_array()
        .expect("schedule cases");
    assert!(cases.len() >= 8);
    for case in cases {
        let cfg = &case["config"];
        let layers = cfg["num_hidden_layers"].as_u64().unwrap() as usize;
        let want: Vec<IndexerType> = case["indexer_types"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| match v.as_str() {
                Some("full") => IndexerType::Full,
                Some("shared") => IndexerType::Shared,
                other => panic!("reference entry {other:?}"),
            })
            .collect();
        let got = share(cfg.clone())
            .resolve_unchecked(layers)
            .expect("resolves");
        assert_eq!(letters(&got), letters(&want), "case {cfg}");
    }
}

#[test]
fn the_released_glm52_config_maps_its_schedule_onto_the_shipped_indexers() {
    let cfg = read_json("glm52_4bit_config.json");
    let args: ModelArgs = serde_json::from_value(cfg.clone()).expect("parse GLM-5.2 config");
    assert_eq!(args.index_share.index_share_for_mtp_iteration, Some(true));
    let mapped = args.to_dsv32_args().expect("GLM-5.2 schedule validates");
    assert_eq!(mapped.indexer_types.len(), 78);
    let full: Vec<usize> = (0..78).filter(|&l| !mapped.shares_indexer(l)).collect();
    assert_eq!(full, GLM52_INDEXER_LAYERS);
    assert!(mapped.declares_shared_indexers());

    // The explicit list and the scheduling fields it ships agree.
    assert!(args.index_share.explicit_list_disagreement(78).is_empty());
    let derived = IndexShareConfig {
        indexer_types: None,
        ..args.index_share.clone()
    };
    assert_eq!(derived.resolve(78).unwrap(), mapped.indexer_types);

    // The KV estimate caches the indexer key on those 21 layers only.
    assert_eq!(full_indexer_layers(&cfg, 78), Some(21));
}

#[test]
fn a_config_without_the_fields_keeps_every_layer_full() {
    let args = tiny_args(|cfg| {
        let obj = cfg.as_object_mut().unwrap();
        for key in [
            "index_topk_freq",
            "index_skip_topk_offset",
            "index_topk_pattern",
            "index_share_for_mtp_iteration",
        ] {
            obj.remove(key);
        }
    });
    let mapped = args.to_dsv32_args().expect("legacy config maps");
    assert_eq!(mapped.indexer_types, vec![IndexerType::Full; 8]);
    assert!(!mapped.declares_shared_indexers());
    assert!((0..8).all(|l| !mapped.shares_indexer(l)));
    assert_eq!(full_indexer_layers(&json!({}), 8), Some(8));
    // A raw DeepSeek-V3.2 config never reads the field, even when present.
    let dsv32: crate::models::deepseek_v32::ModelArgs = serde_json::from_value(json!({
        "model_type": "deepseek_v32", "vocab_size": 8, "hidden_size": 4,
        "intermediate_size": 8, "num_hidden_layers": 2, "num_attention_heads": 1,
        "num_key_value_heads": 1, "indexer_types": ["full", "shared"]
    }))
    .unwrap();
    assert!(dsv32.indexer_types.is_empty());
}

#[test]
fn malformed_schedules_are_refused_naming_the_field_and_layer() {
    let cases: [(Value, &str); 8] = [
        (
            json!({ "indexer_types": ["full", "shared", "full"] }),
            "`indexer_types` has 3 entries for 8 hidden layers",
        ),
        (
            json!({ "indexer_types": ["full", "full", "dense", "full", "full", "full", "full", "full"] }),
            "unsupported indexer type `dense` at indexer_types[2]",
        ),
        (
            json!({ "indexer_types": ["shared", "full", "full", "full", "full", "full", "full", "full"] }),
            "layer 0 resolves to a `shared` DSA indexer layer",
        ),
        (
            json!({ "index_topk_pattern": "FFSX" }),
            "unsupported character `X` at index_topk_pattern[3]",
        ),
        (
            json!({ "index_topk_pattern": ["full", 3] }),
            "index_topk_pattern[1] is 3, not a string",
        ),
        (
            json!({ "index_topk_pattern": 7 }),
            "`index_topk_pattern` must be a string or a list",
        ),
        (
            json!({ "index_topk_freq": 0 }),
            "`index_topk_freq` must be at least 1, got 0",
        ),
        (
            // The reference derives `S F S F ...` here and would run layer 0
            // dense; refused instead.
            json!({ "index_topk_freq": 2, "index_skip_topk_offset": 0 }),
            "layer 0 resolves to a `shared` DSA indexer layer",
        ),
    ];
    for (fields, want) in cases {
        let err = share(fields.clone())
            .resolve(8)
            .expect_err("must be refused");
        assert!(err.contains(want), "{fields}: got `{err}`, want `{want}`");
    }
    // The same refusal reaches model construction.
    let args = tiny_args(|cfg| cfg["index_topk_freq"] = json!(0));
    let err = args.to_dsv32_args().expect_err("bad schedule refused");
    assert!(err.contains("index_topk_freq"), "{err}");
}

#[test]
fn an_explicit_list_wins_over_disagreeing_fields_as_in_the_reference() {
    let cfg = share(json!({
        "indexer_types": ["full", "shared", "full", "full", "shared", "shared"],
        "index_topk_freq": 4,
        "index_skip_topk_offset": 3
    }));
    assert_eq!(letters(&cfg.resolve(6).unwrap()), "FSFFSS");
    assert_eq!(cfg.explicit_list_disagreement(6), vec![1, 3]);
}

#[test]
fn the_loader_requires_indexers_on_exactly_the_full_layers() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let args = tiny_args(|_| {});
    let weights = crate::models::load_text_weights(fixture_dir(), None).expect("fixture weights");
    assert!(GlmMoeDsaModel::from_weights(&weights, &args).is_ok());

    // A producer without its indexer.
    let mut missing = crate::models::load_text_weights(fixture_dir(), None).unwrap();
    missing.retain(|k, _| !k.starts_with("model.layers.6.self_attn.indexer."));
    let err = GlmMoeDsaModel::from_weights(&missing, &args)
        .err()
        .expect("a full layer without an indexer is refused");
    assert!(
        err.contains("indexer_types[6] is `full`") && err.contains("no indexer weights"),
        "{err}"
    );

    // A consumer that ships one: the schedule does not describe the
    // checkpoint.
    let mut stray = crate::models::load_text_weights(fixture_dir(), None).unwrap();
    let copies: Vec<(String, _)> = stray
        .iter()
        .filter(|(k, _)| k.starts_with("model.layers.6.self_attn.indexer."))
        .map(|(k, v)| (k.replace("layers.6.", "layers.4."), mlxcel_core::copy(v)))
        .collect();
    stray.extend(copies);
    let err = GlmMoeDsaModel::from_weights(&stray, &args)
        .err()
        .expect("a shared layer with an indexer is refused");
    assert!(err.contains("indexer_types[4] is `shared`"), "{err}");

    // Without a schedule naming shared layers, an absent indexer stays the
    // dense fallback it always was.
    let all_full = tiny_args(|cfg| {
        cfg["indexer_types"] = json!(vec!["full"; 8]);
    });
    let mut legacy = crate::models::load_text_weights(fixture_dir(), None).unwrap();
    legacy.retain(|k, _| !k.contains(".self_attn.indexer."));
    assert!(GlmMoeDsaModel::from_weights(&legacy, &all_full).is_ok());
}

#[test]
fn a_pipeline_stage_may_not_start_on_a_shared_layer() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let args = tiny_args(|_| {}).to_dsv32_args().unwrap();
    let weights = crate::models::load_text_weights(fixture_dir(), None).unwrap();
    let filter = |range: std::ops::Range<usize>| LayerFilter {
        has_embedding: range.start == 0,
        has_lm_head: range.end == 8,
        layer_range: range,
    };
    let err = DeepSeekV32StageModel::from_filtered_weights(&weights, &args, &filter(4..8), 1)
        .err()
        .expect("a stage starting on a shared layer is refused");
    assert!(
        err.contains("starts at layer 4") && err.contains("its producer layer 2"),
        "{err}"
    );
    // Boundaries at full layers load.
    for range in [0..6, 6..8] {
        assert!(
            DeepSeekV32StageModel::from_filtered_weights(&weights, &args, &filter(range), 0)
                .is_ok()
        );
    }
}

#[test]
fn the_released_glm52_config_reports_its_own_stop_ids() {
    let args: ModelArgs = serde_json::from_value(read_json("glm52_4bit_config.json"))
        .expect("the released config parses");
    assert_eq!(args.eos_token_ids(), vec![154820, 154827, 154829]);

    let single = tiny_args(|cfg| cfg["eos_token_id"] = json!(7));
    assert_eq!(single.eos_token_ids(), vec![7]);
    let absent = tiny_args(|cfg| {
        cfg.as_object_mut().unwrap().remove("eos_token_id");
    });
    assert_eq!(absent.eos_token_ids(), vec![151329, 151336, 151338]);
}
