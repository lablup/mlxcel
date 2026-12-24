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

//! The DFlash burst stages on a real Qwen4-35B-A3B checkpoint (issue #4291).
//!
//! For each verify width the test records, stage by stage, whether the burst
//! keeps classic decode's bytes on this backend: the verify forward (the
//! block-versus-chain probe the server gate runs), the tap captures of a
//! verify block against the same tokens as chained single-row steps, and a
//! rollback followed by the next verify block against the chain that never
//! saw the rejected rows. A width the probe admits must pass every stage.
//! The drafter forward is not part of this test: its output only moves
//! acceptance, which the server burst measures.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use mlxcel_core::prefill_plan::PrefillSplits;
use mlxcel_core::{MlxArray, UniquePtr};

use super::super::Qwen4ExpModel;
use super::Qwen4ExpDFlashCache;

const TARGET_DIR: &str = "qwen4-35b-a3b-oq4e-mtp";
const DRAFTER_DIR: &str = "qwen4-35b-a3b-dflash2";
const PROMPT: &str = "Write a Python function that returns the n-th Fibonacci number \
                      iteratively, and explain why the iterative version is faster than \
                      the naive recursive one.";

fn repo_model_dir(name: &str) -> PathBuf {
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
    let nested = models.join("mlx").join(name);
    if nested.exists() {
        nested
    } else {
        models.join(name)
    }
}

/// The checkpoint directory, or `None` (after a skip note) when it is not
/// fetched. `MLXCEL_REQUIRE_MODELS` turns the skip into a failure.
fn checkpoint(name: &str) -> Option<PathBuf> {
    let dir = repo_model_dir(name);
    if dir.exists() {
        return Some(dir);
    }
    let reason = format!("{name}: model directory not found at {}", dir.display());
    if std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0") {
        panic!("MLXCEL_REQUIRE_MODELS is set: {reason}");
    }
    eprintln!("Skipping {reason}");
    None
}

/// The drafter's `dflash_config.target_layer_ids`, the taps the server burst
/// captures for it.
fn drafter_taps(dir: &std::path::Path) -> Vec<usize> {
    let config: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("config.json")).expect("drafter config.json"),
    )
    .expect("drafter config.json parses");
    config["dflash_config"]["target_layer_ids"]
        .as_array()
        .expect("dflash_config.target_layer_ids")
        .iter()
        .map(|id| id.as_u64().expect("layer id") as usize)
        .collect()
}

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

fn row_bytes(array: &MlxArray, row: i32) -> Vec<u8> {
    let s = mlxcel_core::array_shape(array);
    let row = mlxcel_core::slice(array, &[0, row, 0], &[s[0], row + 1, s[2]]);
    let row = mlxcel_core::contiguous(&row, false);
    mlxcel_core::eval(&row);
    mlxcel_core::array_to_raw_bytes(&row)
}

/// Logits and tap rows of one position, as raw bytes.
struct Position {
    logits: Vec<u8>,
    taps: Vec<Vec<u8>>,
}

fn prefill(model: &Qwen4ExpModel, prompt: &[i32], taps: &[usize]) -> Vec<Qwen4ExpDFlashCache> {
    let mut caches = model.make_dflash_caches();
    let out = model
        .dflash_prefill(
            &ids(prompt),
            &mut caches,
            taps,
            0,
            PrefillSplits::NONE,
            &AtomicBool::new(false),
        )
        .expect("not cancelled");
    mlxcel_core::eval(&out.logits);
    caches
}

/// `tokens` decoded one at a time after `prompt`: classic decode's bytes.
/// The first `skip` positions are decoded but not returned.
fn chain(
    model: &Qwen4ExpModel,
    prompt: &[i32],
    tokens: &[i32],
    skip: usize,
    taps: &[usize],
) -> Vec<Position> {
    let mut caches = prefill(model, prompt, taps);
    let mut positions: Vec<Position> = tokens
        .iter()
        .map(|&token| {
            let out = model
                .dflash_prefill(
                    &ids(&[token]),
                    &mut caches,
                    taps,
                    0,
                    PrefillSplits::NONE,
                    &AtomicBool::new(false),
                )
                .expect("not cancelled");
            Position {
                logits: row_bytes(&out.logits, 0),
                taps: out.hidden_states.iter().map(|h| row_bytes(h, 0)).collect(),
            }
        })
        .collect();
    positions.drain(..skip);
    positions
}

/// Rows of `out` (a verify block) that differ from `expected`, split into
/// logits rows and tap rows.
fn differing(out: &super::Qwen4ExpDFlashOutput, expected: &[Position]) -> (Vec<usize>, Vec<usize>) {
    let mut logits = Vec::new();
    let mut taps = Vec::new();
    for (row, position) in expected.iter().enumerate() {
        if row_bytes(&out.logits, row as i32) != position.logits {
            logits.push(row);
        }
        let got: Vec<Vec<u8>> = out
            .hidden_states
            .iter()
            .map(|h| row_bytes(h, row as i32))
            .collect();
        if got != position.taps {
            taps.push(row);
        }
    }
    (logits, taps)
}

#[test]
#[ignore = "loads qwen4-35b-a3b-oq4e-mtp (33 GB) and runs real GPU forwards; run with --ignored"]
fn dflash_burst_stages_on_the_real_checkpoint() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let (Some(target_dir), Some(drafter_dir)) = (checkpoint(TARGET_DIR), checkpoint(DRAFTER_DIR))
    else {
        return;
    };
    let taps = drafter_taps(&drafter_dir);
    let (loaded, tokenizer) =
        crate::load_model(&target_dir).unwrap_or_else(|e| panic!("load {TARGET_DIR}: {e:?}"));
    let crate::loaded_model::LoadedModel::Qwen4ExpVLM(vlm) = loaded else {
        panic!("{TARGET_DIR} must load as the Qwen4-Exp VLM wrapper");
    };
    let model = &vlm.text_model;
    let prompt: Vec<i32> = tokenizer
        .encode(PROMPT, false)
        .expect("encode")
        .into_iter()
        .map(|t| t as i32)
        .collect();
    // Continuation tokens from the prompt itself, so the rows are real text;
    // the second block stands for the next round after a rollback.
    let head = prompt.len() - 12;
    let (context, rest) = prompt.split_at(head);
    let mut failures = Vec::new();
    for width in [2usize, 3, 4, 8] {
        let verdict = model.probe_block_chain_exactness(width);
        let first = &rest[..width];
        let second = &rest[2..2 + width];

        let mut caches = prefill(model, context, &taps);
        let verify = model.dflash_verify(&ids(first), &mut caches, &taps);
        let (logit_rows, tap_rows) = differing(&verify, &chain(model, context, first, 0, &taps));

        // Keep the bonus and one draft, then verify the next block.
        model.dflash_rollback(&mut caches, &verify, 1);
        let next = model.dflash_verify(&ids(second), &mut caches, &taps);
        // Classic decode stepped through the two kept tokens, then the block.
        let mut decoded = first[..2].to_vec();
        decoded.extend_from_slice(second);
        let (rollback_logits, rollback_taps) =
            differing(&next, &chain(model, context, &decoded, 2, &taps));

        eprintln!(
            "width {width}: verify forward (probe) {}; verify logits rows differing {logit_rows:?}; \
             tap capture rows differing {tap_rows:?}; after rollback logits rows differing \
             {rollback_logits:?}, tap rows differing {rollback_taps:?}",
            verdict.reason()
        );
        let exact = logit_rows.is_empty()
            && tap_rows.is_empty()
            && rollback_logits.is_empty()
            && rollback_taps.is_empty();
        if verdict.is_equal() && !exact {
            failures.push(width);
        }
        mlxcel_core::clear_memory_cache();
    }
    assert!(
        failures.is_empty(),
        "widths {failures:?}: the probe admits them but a burst stage differs from the chain"
    );
}
