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
//! What the drafter's loader accepts and what it refuses by name.

use serde_json::{Value, json};

use super::super::drafter_test_support::Drafter;
use super::*;

const VOCABULARY: i32 = 32_832;

fn ids() -> TokenIds {
    TokenIds {
        first_music: 64,
        end_of_text: 50,
        stops: [50, 52],
    }
}

fn options(plan: usize, score: usize, music: usize) -> DraftOptions {
    DraftOptions {
        plan,
        score,
        music,
        ..DraftOptions::default()
    }
}

fn lm(depth: usize) -> LmShape {
    let shape = LmShape::new(16 + 8 * depth, 16, VOCABULARY as usize);
    assert_eq!(shape.depth, depth);
    shape
}

fn load(drafter: &Drafter, options: &DraftOptions, lm: LmShape) -> Result<LmDrafter, String> {
    LmDrafter::load(drafter.write().path(), options, lm, &ids())
}

fn refusal(change: impl FnOnce(&mut Value)) -> String {
    let mut drafter = Drafter::new(VOCABULARY, 1);
    change(&mut drafter.config);
    // The config suffices.
    check(drafter.write().path(), &options(7, 7, 4), lm(2)).expect_err("refused")
}

#[test]
fn the_taps_follow_the_loop_depth() {
    let drafter = Drafter::new(VOCABULARY, 1);
    for (depth, taps) in [
        (1, [1, 6, 15, 18, 21]),
        (2, [1, 6, 23, 26, 29]),
        (3, [1, 6, 31, 34, 37]),
    ] {
        let loaded = load(&drafter, &options(0, 3, 4), lm(depth)).expect("load");
        assert_eq!(loaded.taps(), taps);
        let stages: Vec<SongStage> = loaded.heads.iter().map(|(stage, _)| *stage).collect();
        assert_eq!(stages, [SongStage::Score, SongStage::Music]);
        assert_eq!(loaded.length(SongStage::Plan), 0);
    }
}

#[test]
fn a_drafter_for_something_else_is_refused_by_name() {
    let by_depth = "target_layer_ids_by_depth";
    for (key, value, expected) in [
        (
            by_depth,
            json!({"1": [1, 2], "3": [1, 2]}),
            "loop depth 2, only for 1, 3",
        ),
        (
            by_depth,
            json!({"2": [1, 6, 6, 26, 29]}),
            "not strictly increasing",
        ),
        (
            by_depth,
            json!({"2": [1, 6, 23, 26, 32]}),
            "past the language model's 32",
        ),
        (
            by_depth,
            json!({"2": [1, 6, 23]}),
            "lists 3 visits for depth 2",
        ),
        (by_depth, json!([1]), "target_layer_ids_by_depth"),
        ("vocab_size", json!(99), "vocab_size is 99"),
        ("hidden_size", json!(32), "hidden_size is 32"),
        ("mask_token_id", json!(VOCABULARY), "mask_token_id"),
        ("block_size", json!(6), "at most 6 tokens a round, not 7"),
        ("markov_rank", json!(0), "markov_rank"),
    ] {
        let error = refusal(|config| config[key] = value);
        assert!(error.contains(expected), "{key}: {error}");
        assert!(error.starts_with("drafter: "), "{error}");
    }
    let error = refusal(|config| {
        config.as_object_mut().expect("object").remove(by_depth);
    });
    assert!(error.contains("no target_layer_ids_by_depth"), "{error}");
}

#[test]
fn missing_files_and_tensors_are_refused() {
    let empty = tempfile::tempdir().expect("temp dir");
    let error = LmDrafter::load(empty.path(), &options(1, 0, 0), lm(2), &ids())
        .err()
        .expect("refused");
    assert!(error.contains("config.json"), "{error}");
    for name in ["fc", "lm_head", "markov_head.markov_w2", "embed_tokens"] {
        let mut drafter = Drafter::new(VOCABULARY, 1);
        drafter.weights.remove(&format!("{name}.weight"));
        assert!(load(&drafter, &options(1, 0, 0), lm(2)).is_err(), "{name}");
    }
}

/// MLX would throw on any of these while it builds a round, which ends the
/// process.
#[test]
fn tensors_that_do_not_fit_the_config_are_refused() {
    let names: Vec<String> = Drafter::new(VOCABULARY, 1).weights.into_keys().collect();
    for name in names {
        let mut drafter = Drafter::new(VOCABULARY, 1);
        let mut shape = mlxcel_core::array_shape(&drafter.weights[&name]);
        *shape.last_mut().expect("an axis") += 1;
        let wrong = mlxcel_core::zeros(&shape, mlxcel_core::dtype::BFLOAT16);
        drafter.weights.insert(name.clone(), wrong);
        let error = load(&drafter, &options(1, 0, 0), lm(2))
            .err()
            .expect("refused");
        assert!(error.contains(&name), "{error}");
    }
}
