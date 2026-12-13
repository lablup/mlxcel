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

//! Outputs of the ACE-Music language model against ACE-Music's own
//! `flash_loop.py`, and of its forward paths against each other.

use mlxcel_core::cache::{LayerState, LayerStateForward, SequenceId};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::{WeightMap, load_safetensors};
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::test_support::{Checkpoint, VOCAB, fixture, max_error, values};
use super::*;
use crate::models::embedding_test_support::mlx_test_guard;

/// How the fixture's decoder weights are held, and the largest errors allowed.
///
/// float32 shows structural differences. bf16 is what the release uses; there
/// the Qwen 3.5 layers round differently in the two runtimes, already before
/// the loop, by steps of 1/16 at this fixture's logit range.
struct Precision {
    kind: i32,
    /// Prefix of this precision's tensors in `expected.safetensors`.
    prefix: &'static str,
    /// Against the reference.
    reference: f32,
    /// Between two ways of running the same tokens.
    paths: f32,
}

const PRECISIONS: [Precision; 2] = [
    Precision {
        kind: dtype::FLOAT32,
        prefix: "f32_",
        reference: 2e-5,
        paths: 2e-5,
    },
    Precision {
        kind: dtype::BFLOAT16,
        prefix: "",
        reference: 0.75,
        paths: 0.75,
    },
];

fn load_fixture(precision: &Precision, depth: usize) -> Qwen35Model {
    load(
        Checkpoint::new().cast(precision.kind).write().path(),
        Some(depth),
    )
    .expect("load")
    .0
}

/// Fail when `error` is above `limit`, printing it either way.
fn check(what: &str, precision: &Precision, error: f32, limit: f32) {
    println!("{}{what}: max error {error}", precision.prefix);
    assert!(
        error <= limit,
        "{}{what}: {error} > {limit}",
        precision.prefix
    );
}

fn expected() -> WeightMap {
    load_safetensors(fixture("expected.safetensors")).expect("expected")
}

fn token_ids(expected: &WeightMap) -> Vec<i32> {
    mlxcel_core::array_to_raw_bytes(&expected["tokens"])
        .chunks_exact(4)
        .map(|bytes| i32::from_le_bytes(bytes.try_into().expect("4 bytes")))
        .collect()
}

fn input(tokens: &[i32], rows: usize) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[rows as i32, (tokens.len() / rows) as i32])
}

/// One forward through the server's layer-state entry: every position's logits.
fn step(model: &Qwen35Model, rows: &mut [&mut [LayerState]], tokens: &[i32]) -> Vec<f32> {
    let ids: Vec<SequenceId> = (0..rows.len() as u64)
        .map(|row| SequenceId::from_raw(39_380 + row))
        .collect();
    let input = input(tokens, rows.len());
    let request = LayerStateForward::tokens(&input).with_seq_ids(Some(&ids));
    values(&model.forward_layer_state(&request, rows).expect("forward"))
}

#[test]
fn every_visit_and_the_logits_match_the_reference_at_each_depth() {
    let _guard = mlx_test_guard();
    let expected = expected();
    let tokens = token_ids(&expected);
    for precision in &PRECISIONS {
        let reference = |name: String| values(&expected[&format!("{}{name}", precision.prefix)]);
        for depth in 1..=MAX_DEPTH {
            let model = load_fixture(precision, depth);
            let states = model.visit_states(&input(&tokens, 1));
            assert_eq!(states.len(), 16 + 8 * depth);
            let visits = reference(format!("visits_{depth}"));
            let per_visit = visits.len() / states.len();
            let mut errors = Vec::new();
            for (state, expected) in states.iter().zip(visits.chunks_exact(per_visit)) {
                assert_eq!(mlxcel_core::array_dtype(state), precision.kind);
                errors.push(max_error(&values(state), expected));
            }
            // The first eight visits run before the loop.
            println!("before the loop: {:?}", &errors[..8]);
            let worst = errors.iter().copied().fold(0.0, f32::max);
            let what = format!("depth {depth} hidden states");
            check(&what, precision, worst, precision.reference);
            let mut state = model.make_layer_state().expect("state");
            let logits = step(&model, &mut [&mut state], &tokens);
            let error = max_error(&logits, &reference(format!("logits_{depth}")));
            check(
                &format!("depth {depth} logits"),
                precision,
                error,
                precision.reference,
            );
        }
    }
}

/// The comparison above is sensitive to the injection: additive injection,
/// which a missing `injection` field selects, is far outside its limit.
#[test]
fn additive_injection_does_not_match_the_orthogonal_reference() {
    let _guard = mlx_test_guard();
    let expected = expected();
    let mut checkpoint = Checkpoint::new().cast(dtype::FLOAT32);
    checkpoint.loop_config = Some(serde_json::json!({"depth": 2}));
    let (model, _) = load(checkpoint.write().path(), None).expect("load");
    let mut state = model.make_layer_state().expect("state");
    let logits = step(&model, &mut [&mut state], &token_ids(&expected));
    let error = max_error(&logits, &values(&expected["f32_logits_2"]));
    println!("additive injection: max error {error}");
    assert!(error > 100.0 * PRECISIONS[0].reference, "{error}");
}

#[test]
fn the_raw_weight_layout_loads_to_the_same_model() {
    let _guard = mlx_test_guard();
    let tokens = token_ids(&expected());
    let run = |checkpoint: Checkpoint| {
        let (model, _) = load(checkpoint.write().path(), None).expect("load");
        let mut state = model.make_layer_state().expect("state");
        step(&model, &mut [&mut state], &tokens)
    };
    assert_eq!(run(Checkpoint::new().raw_layout()), run(Checkpoint::new()));
}

#[test]
fn single_token_decode_matches_the_reference_and_the_prefill() {
    let _guard = mlx_test_guard();
    let expected = expected();
    let tokens = token_ids(&expected);
    for precision in &PRECISIONS {
        let model = load_fixture(precision, 2);
        // The given prefill pieces, then one token at a time.
        let run = |pieces: &[usize]| {
            let mut state = model.make_layer_state().expect("state");
            let mut logits = Vec::new();
            let mut start = 0;
            for &length in pieces {
                logits.extend(step(
                    &model,
                    &mut [&mut state],
                    &tokens[start..start + length],
                ));
                start += length;
            }
            for token in &tokens[start..] {
                logits.extend(step(&model, &mut [&mut state], &[*token]));
            }
            logits
        };
        let whole = run(&[12]);
        for pieces in [&[8][..], &[3, 5], &[1], &[7, 1, 4]] {
            let error = max_error(&run(pieces), &whole);
            check(
                &format!("pieces {pieces:?}"),
                precision,
                error,
                precision.paths,
            );
        }
        let reference = values(&expected[&format!("{}decode_logits_2", precision.prefix)]);
        let error = max_error(&run(&[8])[8 * VOCAB..], &reference);
        check("decode", precision, error, precision.reference);
    }
}

#[test]
fn rows_at_different_positions_decode_together_as_they_do_alone() {
    let _guard = mlx_test_guard();
    let prompts: [&[i32]; 2] = [&[3, 7, 1, 12, 5], &[9, 2, 14, 6, 4, 11, 0, 13, 8]];
    let steps = [[8, 11], [2, 6], [15, 1]];
    for precision in &PRECISIONS {
        let model = load_fixture(precision, 2);
        let prefilled = || {
            prompts.map(|prompt| {
                let mut state = model.make_layer_state().expect("state");
                let _ = step(&model, &mut [&mut state], prompt);
                state
            })
        };
        let [mut first, mut second] = prefilled();
        let mut alone = prefilled();
        for tokens in steps {
            let together = step(&model, &mut [&mut first, &mut second], &tokens);
            for (row, state) in alone.iter_mut().enumerate() {
                let expected = step(&model, &mut [state], &[tokens[row]]);
                let error = max_error(&together[row * VOCAB..(row + 1) * VOCAB], &expected);
                check(
                    &format!("batched row {row}"),
                    precision,
                    error,
                    precision.paths,
                );
            }
        }
    }
}

#[test]
fn a_batched_prefill_matches_the_rows_run_alone() {
    let _guard = mlx_test_guard();
    let prompts = [[3, 7, 1, 12, 5], [9, 2, 14, 6, 4]];
    for precision in &PRECISIONS {
        let model = load_fixture(precision, 3);
        let mut states = [(); 2].map(|()| model.make_layer_state().expect("state"));
        let [first, second] = &mut states;
        let together = step(&model, &mut [first, second], &prompts.concat());
        for (row, prompt) in prompts.iter().enumerate() {
            let mut state = model.make_layer_state().expect("state");
            let alone = step(&model, &mut [&mut state], prompt);
            let error = max_error(
                &together[row * alone.len()..(row + 1) * alone.len()],
                &alone,
            );
            check(
                &format!("prefill row {row}"),
                precision,
                error,
                precision.paths,
            );
        }
    }
}

/// The boundary reads the position before the first visit, so a forward whose
/// span leaves the table is refused before any cache moves.
#[test]
fn positions_past_the_table_are_an_error() {
    let _guard = mlx_test_guard();
    let model = load_fixture(&PRECISIONS[1], 1);
    assert_eq!(model.position_limit(), Some(CONTEXT_POSITIONS));
    let mut state = model.make_layer_state().expect("state");
    let tokens = input(&vec![1; CONTEXT_POSITIONS + 1], 1);
    let error = model
        .forward_layer_state(&LayerStateForward::tokens(&tokens), &mut [&mut state])
        .err()
        .expect("refused");
    assert!(error.contains("24576 tokens"), "{error}");
}

/// Limits of the real-checkpoint comparison: the mean absolute logit error, the
/// share of positions with the same best token, and how far apart the reference
/// may score the two tokens where they differ (8 bf16 steps at |x| < 16).
const REAL_MEAN_ERROR: f64 = 0.05;
const REAL_ARGMAX_SHARE: f64 = 0.9;
const REAL_ARGMAX_GAP: f32 = 0.5;

/// The released 8-bit checkpoint, teacher-forced over a prompt, a plan and
/// music tokens. Write the reference with
/// `generate_ace_music_loop_fixture.py --checkpoint <dir> --output <file>`, then
/// set `MLXCEL_ACE_MUSIC_LM_DIR` and `MLXCEL_ACE_MUSIC_LM_REFERENCE`.
#[test]
#[ignore = "needs the ACE-Music checkpoint and MLXCEL_ACE_MUSIC_LM_DIR / _REFERENCE"]
fn real_checkpoint_logits_match_the_reference() {
    let _guard = mlx_test_guard();
    let path = |name: &str| std::path::PathBuf::from(std::env::var(name).expect(name));
    let expected = load_safetensors(path("MLXCEL_ACE_MUSIC_LM_REFERENCE")).expect("reference");
    let dir = path("MLXCEL_ACE_MUSIC_LM_DIR");
    let tokens = token_ids(&expected);
    for depth in [2, 1, 3] {
        let (model, _) = load(&dir, Some(depth)).expect("load");
        let reference = &expected[&format!("logits_{depth}")];
        let shape = mlxcel_core::array_shape(reference);
        let (positions, vocab) = (shape[0] as usize, shape[1] as usize);
        let mut state = model.make_layer_state().expect("state");
        let logits = step(&model, &mut [&mut state], &tokens);
        let logits = &logits[(tokens.len() - positions) * vocab..];
        let reference = values(reference);

        // Where the two disagree, how far below its own best token the
        // reference scores ours.
        let argmax = |row: &[f32]| {
            (0..vocab)
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .expect("a vocabulary")
        };
        let gaps: Vec<f32> = logits
            .chunks_exact(vocab)
            .zip(reference.chunks_exact(vocab))
            .map(|(ours, theirs)| (argmax(ours), argmax(theirs), theirs))
            .filter(|(ours, best, _)| ours != best)
            .map(|(ours, best, row)| row[best] - row[ours])
            .collect();
        let agree = positions - gaps.len();
        let gap = gaps.iter().copied().fold(0.0, f32::max);
        let worst = max_error(logits, &reference);
        let total: f64 = logits
            .iter()
            .zip(&reference)
            .map(|(a, b)| f64::from((a - b).abs()))
            .sum();
        let mean = total / logits.len() as f64;
        println!(
            "depth {depth}: {positions} positions, max error {worst}, mean error {mean:.6}, \
             argmax agreement {agree}/{positions}, largest gap at a disagreement {gap}"
        );
        assert!(gap <= REAL_ARGMAX_GAP, "depth {depth}: gap {gap}");
        assert!(mean <= REAL_MEAN_ERROR, "depth {depth}: mean error {mean}");
        assert!(
            agree as f64 >= REAL_ARGMAX_SHARE * positions as f64,
            "depth {depth}: argmax agreement {agree}/{positions}"
        );
    }
}
