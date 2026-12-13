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

use mlxcel_core::cache::{KVCacheMode, LayerState, LayerStateForward, SequenceId};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::{WeightMap, load_safetensors};
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::test_support::{Checkpoint, VOCAB, fixture, max_error, values};
use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::server::prompt_cache::recommend_model_snapshot_capacity;
use crate::server::prompt_cache::state_snapshot::StatePolicy;

/// How the fixture's decoder weights are held, and the largest error allowed
/// against the reference and between two ways of running the same tokens.
///
/// float32 shows structural differences. bf16 is what the release uses, and
/// there the Metal runs reproduce the reference exactly (0 on an M3 Ultra).
/// One bf16 step at this fixture's logit range is allowed, because another GPU
/// generation may pick other matmul kernels. It still catches a decay gate or
/// recurrent state rounded to bf16, which moves the logits by 3 to 7 steps.
struct Precision {
    kind: i32,
    /// Prefix of this precision's tensors in `expected.safetensors`.
    prefix: &'static str,
    limit: f32,
    /// [`Self::limit`] without the Metal gated-delta kernel: the ops fallback
    /// orders the same arithmetic differently.
    fallback_limit: f32,
}

const PRECISIONS: [Precision; 2] = [
    Precision {
        kind: dtype::FLOAT32,
        prefix: "f32_",
        limit: 2e-5,
        fallback_limit: 2e-5,
    },
    Precision {
        kind: dtype::BFLOAT16,
        prefix: "",
        limit: 0.0625,
        fallback_limit: 0.75,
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

/// Fail when `error` is above the limit, printing it either way.
fn check(what: &str, precision: &Precision, error: f32) {
    let limit = if mlxcel_core::gated_delta_kernel_available() {
        precision.limit
    } else {
        precision.fallback_limit
    };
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

pub(super) fn int_values(tensor: &MlxArray) -> Vec<i32> {
    mlxcel_core::array_to_raw_bytes(tensor)
        .chunks_exact(4)
        .map(|bytes| i32::from_le_bytes(bytes.try_into().expect("4 bytes")))
        .collect()
}

pub(super) fn token_ids(expected: &WeightMap) -> Vec<i32> {
    int_values(&expected["tokens"])
}

fn input(tokens: &[i32], rows: usize) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[rows as i32, (tokens.len() / rows) as i32])
}

/// One forward through the server's layer-state entry.
pub(super) fn forward(
    model: &Qwen35Model,
    rows: &mut [&mut [LayerState]],
    tokens: &[i32],
) -> UniquePtr<MlxArray> {
    let ids: Vec<SequenceId> = (0..rows.len() as u64)
        .map(|row| SequenceId::from_raw(39_380 + row))
        .collect();
    let input = input(tokens, rows.len());
    let request = LayerStateForward::tokens(&input).with_seq_ids(Some(&ids));
    model.forward_layer_state(&request, rows).expect("forward")
}

/// [`forward`], read back: every position's logits.
pub(super) fn step(
    model: &Qwen35Model,
    rows: &mut [&mut [LayerState]],
    tokens: &[i32],
) -> Vec<f32> {
    values(&forward(model, rows, tokens))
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
            check(&what, precision, worst);
            let mut state = model.make_layer_state().expect("state");
            let logits = step(&model, &mut [&mut state], &tokens);
            let error = max_error(&logits, &reference(format!("logits_{depth}")));
            check(&format!("depth {depth} logits"), precision, error);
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
    assert!(error > 100.0 * PRECISIONS[0].limit, "{error}");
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
            check(&format!("pieces {pieces:?}"), precision, error);
        }
        let reference = values(&expected[&format!("{}decode_logits_2", precision.prefix)]);
        let error = max_error(&run(&[8])[8 * VOCAB..], &reference);
        check("decode", precision, error);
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
                check(&format!("batched row {row}"), precision, error);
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
            check(&format!("prefill row {row}"), precision, error);
        }
    }
}

/// The recurrent state of every linear visit stays float32 while activations
/// are bf16, as in the reference, on every path that writes or moves it: a
/// bf16 state loses a little per token and drifts over a song.
#[test]
fn the_recurrent_state_stays_float32_on_every_path() {
    let _guard = mlx_test_guard();
    let model = load_fixture(&PRECISIONS[1], 2);
    let check_state = |path: &str, state: &[LayerState]| {
        let kinds: Vec<i32> = state
            .iter()
            .filter_map(|layer| match layer {
                LayerState::Recurrent(state) => state.get("state_cache"),
                _ => None,
            })
            .map(mlxcel_core::array_dtype)
            .collect();
        assert_eq!(kinds, vec![dtype::FLOAT32; 24], "{path}");
    };
    let fresh = || model.make_layer_state().expect("state");
    let prompt = [3, 7, 1, 12, 5];

    let [mut first, mut second] = [fresh(), fresh()];
    step(&model, &mut [&mut first], &prompt);
    check_state("prefill", &first);
    step(&model, &mut [&mut first], &[9, 2, 14]);
    check_state("chunked prefill", &first);
    step(&model, &mut [&mut first], &[6]);
    check_state("decode", &first);
    step(&model, &mut [&mut second], &prompt);
    step(&model, &mut [&mut first, &mut second], &[8, 11]);
    check_state("batched decode, row 0", &first);
    check_state("batched decode, row 1", &second);
    let [mut row_0, mut row_1] = [fresh(), fresh()];
    step(
        &model,
        &mut [&mut row_0, &mut row_1],
        &[prompt, prompt].concat(),
    );
    check_state("batched prefill, row 0", &row_0);
    check_state("batched prefill, row 1", &row_1);

    let policy = StatePolicy::new(
        model.layer_state_snapshot_spec().expect("spec"),
        model.layer_state_kinds().expect("kinds"),
    );
    let snapshot = policy
        .snapshot(&second, prompt.len() + 1)
        .expect("snapshot")
        .expect("donated");
    let mut restored = policy.restore(fresh(), &snapshot).expect("restore");
    check_state("restored snapshot", &restored);
    for token in [2, 15, 4] {
        assert_eq!(
            step(&model, &mut [&mut restored], &[token]),
            step(&model, &mut [&mut second], &[token]),
            "a restored sequence continues as the original"
        );
    }

    // The snapshot sizing counts the bytes a sequence really holds.
    let held: usize = second
        .iter()
        .filter_map(|layer| match layer {
            LayerState::Recurrent(state) => Some(state),
            _ => None,
        })
        .flat_map(|state| ["conv_state", "state_cache"].map(|slot| state.get(slot)))
        .map(|tensor| mlxcel_core::array_nbytes(tensor.expect("a filled slot")))
        .sum();
    let sized = recommend_model_snapshot_capacity(
        Checkpoint::new().write().path(),
        1024,
        1,
        1,
        KVCacheMode::Fp16,
    )
    .expect("estimate");
    assert_eq!(sized.fixed_state_bytes, held);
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
