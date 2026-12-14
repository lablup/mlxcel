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

use super::{WeightKeyFacts, WeightMap, parse_index};
use crate::server::webui::catalog::catalog_types::MAX_DISK_FILES;

fn parse(json: &str) -> Option<WeightMap> {
    parse_index(json.as_bytes()).expect("valid JSON")
}

fn shards(map: &WeightMap) -> Vec<&str> {
    map.shards.iter().map(String::as_str).collect()
}

#[test]
fn distinct_shard_names_are_kept_and_everything_else_is_skipped() {
    let zeros = vec!["0"; 100_000].join(",");
    let map = parse(&format!(
        r#"{{"metadata": {{"total_size": 1, "x": [{zeros}]}},
            "weight_map": {{"a": "two", "b": "one", "c": "two", "d": 1, "e": -1, "f": 1.5,
                "g": true, "h": null, "i": [{zeros}], "j": {{"weight_map": {{"k": "no"}}}},
                "l": "two"}},
            "extra": [{{"weight_map": {{"m": "no"}}}}]}}"#
    ))
    .unwrap();
    assert_eq!(shards(&map), ["one", "two"]);
    assert!(!map.is_empty);
    assert!(!map.shards_overflow);
}

#[test]
fn documents_without_a_weight_map_object_have_none() {
    for json in [
        "{}",
        "[]",
        "1",
        "null",
        r#""weight_map""#,
        r#"{"weight_map": null}"#,
        r#"{"weight_map": ["a"]}"#,
        r#"{"weight_map": "a"}"#,
        // The last of two equal keys counts, as in a parsed map.
        r#"{"weight_map": {"a": "b"}, "weight_map": 1}"#,
    ] {
        assert_eq!(parse(json), None, "{json}");
    }
    assert!(parse(r#"{"weight_map": {}}"#).unwrap().is_empty);
    assert!(!parse(r#"{"weight_map": {"a": 1}}"#).unwrap().is_empty);
}

#[test]
fn malformed_documents_are_errors() {
    for json in [
        "",
        "{",
        r#"{"weight_map": {"a": "b"}"#,
        r#"{"weight_map": {"a" "b"}}"#,
        r#"{"weight_map": {"a": "b"}} trailing"#,
        r#"{"metadata": NaN, "weight_map": {}}"#,
    ] {
        assert!(parse_index(json.as_bytes()).is_err(), "{json}");
    }
}

#[test]
fn shard_names_are_bounded_and_later_keys_still_count() {
    let index = |names: usize| {
        let entries: Vec<String> = (0..names)
            .map(|idx| format!(r#""t{idx}":"s{idx}""#))
            .collect();
        parse(&format!(
            r#"{{"weight_map":{{{},"vision_tower.a":"s0"}}}}"#,
            entries.join(",")
        ))
        .unwrap()
    };
    let exact = index(MAX_DISK_FILES);
    assert_eq!(exact.shards.len(), MAX_DISK_FILES);
    assert!(!exact.shards_overflow);

    let over = index(MAX_DISK_FILES + 1);
    assert_eq!(over.shards.len(), MAX_DISK_FILES);
    assert!(over.shards_overflow);
    assert!(over.keys.kimi_k3_vision);
}

#[test]
fn tensor_names_answer_the_detection_questions() {
    let facts = |key: &str| {
        parse(&format!(r#"{{"weight_map": {{"{key}": "s"}}}}"#))
            .unwrap()
            .keys
    };
    let none = WeightKeyFacts::default();
    assert_eq!(facts("lm_head.weight"), none);
    assert_eq!(
        facts("vision_tower.blocks.0"),
        WeightKeyFacts {
            gemma4_vision: true,
            kimi_k3_vision: true,
            vlm_vision: true,
            ..Default::default()
        }
    );
    assert_eq!(
        facts("model.vision_tower.blocks.0"),
        WeightKeyFacts {
            gemma4_vision: true,
            vlm_vision: true,
            ..Default::default()
        }
    );
    for key in ["embed_vision.a", "model.embed_vision.a"] {
        assert_eq!(
            facts(key),
            WeightKeyFacts {
                gemma4_vision: true,
                ..Default::default()
            },
            "{key}"
        );
    }
    assert_eq!(
        facts("model.visual.a"),
        WeightKeyFacts {
            inkling_vision: true,
            vlm_vision: true,
            ..Default::default()
        }
    );
    for key in ["mtp.layers.0.a", "model.mtp.layers.0.a"] {
        assert_eq!(
            facts(key),
            WeightKeyFacts {
                inkling_mtp: true,
                ..Default::default()
            },
            "{key}"
        );
    }
    assert_eq!(
        facts("model.llm.layers.0.a"),
        WeightKeyFacts {
            inkling_target: true,
            inkling2_target: true,
            ..Default::default()
        }
    );
    for key in [
        "model.language_model.layers.0.a",
        "language_model.model.layers.0.a",
    ] {
        assert_eq!(
            facts(key),
            WeightKeyFacts {
                inkling2_target: true,
                ..Default::default()
            },
            "{key}"
        );
    }
    for key in [
        "model.llm.embed.weight",
        "model.embed_tokens.weight",
        "model.layers.0.a",
    ] {
        assert_eq!(
            facts(key),
            WeightKeyFacts {
                inkling_target: true,
                ..Default::default()
            },
            "{key}"
        );
    }
}
