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

//! Capture, verify and rollback on a looped model, against its own single-token
//! decode.

use mlxcel_core::cache::LayerState;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::ace_music_loop::load;
use crate::models::ace_music_loop::test_support::{Checkpoint, max_error, values};
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::qwen3_5::Qwen35Model;

const PROMPT: [i32; 7] = [3, 7, 1, 12, 5, 40, 9];
const BLOCK: [i32; 8] = [22, 4, 61, 17, 8, 33, 2, 50];

/// Largest error against single-token decode. An M3 Ultra measures 0 with the
/// Metal gated-delta kernel. One bf16 step at the logit range is allowed for
/// other GPU generations, and more for the ops fallback, as in
/// `ace_music_loop_parity_tests`.
fn limit() -> f32 {
    if mlxcel_core::gated_delta_kernel_available() {
        0.0625
    } else {
        0.75
    }
}

fn input(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

/// The tiny checkpoint's precisions, by name, and the depths to run each at.
fn checkpoints() -> Vec<(&'static str, Checkpoint, Vec<usize>)> {
    vec![
        ("bf16", Checkpoint::new(), vec![1, 2, 3]),
        ("8-bit", Checkpoint::new().quantized(8), vec![2]),
        ("4-bit", Checkpoint::new().quantized(4), vec![2]),
    ]
}

/// One tap in each part of the plan: before, inside and after the core.
fn taps(depth: usize) -> Vec<usize> {
    vec![
        1,
        6,
        8 * (depth + 1) - 1,
        8 * (depth + 1) + 2,
        8 * (depth + 2) - 3,
    ]
}

fn load_at(checkpoint: &Checkpoint, depth: usize) -> Qwen35Model {
    load(checkpoint.write().path(), Some(depth))
        .expect("load")
        .0
}

fn prefilled(model: &Qwen35Model) -> Vec<LayerState> {
    let mut state = model.make_layer_state().expect("state");
    model
        .forward_layer_state_hidden(&input(&PROMPT), &mut state, None)
        .expect("prefill");
    state
}

/// Everything a visit holds, as numbers: its recurrent slots, or its keys and
/// values up to the offset.
fn contents(state: &[LayerState]) -> Vec<Vec<f32>> {
    state
        .iter()
        .flat_map(|layer| match layer {
            LayerState::Recurrent(held) => ["conv_state", "state_cache"]
                .map(|slot| values(held.get(slot).expect("a filled slot")))
                .to_vec(),
            _ => {
                let kv = layer.as_kv().expect("a key and value cache");
                [&kv.keys, &kv.values]
                    .map(|held| {
                        let held = held.as_deref().expect("a filled cache");
                        let mut stops = mlxcel_core::array_shape(held);
                        stops[2] = kv.offset;
                        values(&mlxcel_core::slice(held, &[0; 4], &stops))
                    })
                    .to_vec()
            }
        })
        .collect()
}

fn assert_close(what: &str, actual: &MlxArray, expected: &MlxArray, worst: &mut f32) {
    let error = max_error(&values(actual), &values(expected));
    *worst = worst.max(error);
    assert!(error <= limit(), "{what}: {error}");
}

/// A verified block computes what single-token decode computes, position by
/// position, and records the same taps.
#[test]
fn a_block_matches_single_token_decode_at_every_depth() {
    let _guard = mlx_test_guard();
    for (name, checkpoint, depths) in checkpoints() {
        for depth in depths {
            let model = load_at(&checkpoint, depth);
            let taps = taps(depth);
            let mut chain = prefilled(&model);
            let singles: Vec<_> = BLOCK
                .iter()
                .map(|&token| {
                    model
                        .forward_layer_state_captured(&input(&[token]), &mut chain, None, &taps)
                        .expect("decode")
                })
                .collect();
            let mut worst = 0.0;
            for length in [1, 2, 5, BLOCK.len()] {
                let mut state = prefilled(&model);
                let block = model
                    .verify_layer_state(&input(&BLOCK[..length]), &mut state, &taps)
                    .expect("verify");
                for (at, (hidden, tapped)) in singles[..length].iter().enumerate() {
                    let what = format!("{name} depth {depth} block {length} position {at}");
                    let row = |tensor: &MlxArray| {
                        let width = mlxcel_core::array_shape(tensor)[2];
                        let at = at as i32;
                        mlxcel_core::slice(tensor, &[0, at, 0], &[1, at + 1, width])
                    };
                    assert_close(&what, &row(&block.hidden), hidden, &mut worst);
                    for (ours, theirs) in block.taps.iter().zip(tapped) {
                        assert_close(&format!("{what} tap"), &row(ours), theirs, &mut worst);
                    }
                }
            }
            println!("{name} depth {depth}: max error {worst}");
        }
    }
}

/// After a rollback to any length the model is where single-token decode of
/// the kept tokens leaves it: the same keys, values, convolution and recurrent
/// state and offset in every visit, and the same next outputs.
#[test]
fn every_rollback_length_leaves_the_decode_state() {
    let _guard = mlx_test_guard();
    const NEXT: [i32; 3] = [11, 45, 6];
    for (name, checkpoint, depths) in checkpoints() {
        for depth in depths {
            let model = load_at(&checkpoint, depth);
            let mut worst = 0.0f32;
            for kept in 1..=BLOCK.len() {
                let what = format!("{name} depth {depth} kept {kept}");
                let mut plain = prefilled(&model);
                for token in &BLOCK[..kept] {
                    model
                        .forward_layer_state_hidden(&input(&[*token]), &mut plain, None)
                        .expect("decode");
                }
                let mut state = prefilled(&model);
                let block = model
                    .verify_layer_state(&input(&BLOCK), &mut state, &[])
                    .expect("verify");
                model
                    .rollback_layer_state(&mut state, &block, kept)
                    .expect("rollback");

                let offsets =
                    |state: &[LayerState]| state.iter().map(LayerState::offset).collect::<Vec<_>>();
                assert_eq!(offsets(&state), offsets(&plain), "{what}");
                assert_eq!(
                    offsets(&state),
                    [(PROMPT.len() + kept) as i32].repeat(state.len())
                );
                for (ours, theirs) in contents(&state).iter().zip(&contents(&plain)) {
                    let error = max_error(ours, theirs);
                    worst = worst.max(error);
                    assert!(error <= limit(), "{what} state: {error}");
                }
                for token in NEXT {
                    let [ours, theirs] = [&mut state, &mut plain].map(|state| {
                        model
                            .forward_layer_state_hidden(&input(&[token]), state, None)
                            .expect("decode")
                    });
                    assert_close(&what, &ours, &theirs, &mut worst);
                }
            }
            println!("{name} depth {depth}: max error {worst}");
        }
    }
}

/// The recurrent state stays float32 through verify and rollback, as it does
/// through decode.
#[test]
fn the_recurrent_state_stays_float32_through_a_rollback() {
    let _guard = mlx_test_guard();
    let model = load_at(&Checkpoint::new(), 2);
    let mut state = prefilled(&model);
    let check = |state: &[LayerState]| {
        for layer in state.iter().filter_map(LayerState::as_recurrent) {
            let held = layer.get("state_cache").expect("a filled slot");
            assert_eq!(mlxcel_core::array_dtype(held), mlxcel_core::dtype::FLOAT32);
        }
    };
    let block = model
        .verify_layer_state(&input(&BLOCK), &mut state, &[])
        .expect("verify");
    check(&state);
    model
        .rollback_layer_state(&mut state, &block, 3)
        .expect("rollback");
    check(&state);
}

/// Captured states are the visits' own, however the prompt is cut, and the
/// capture changes neither the output nor the state.
#[test]
fn captured_prefill_matches_the_visits_and_the_plain_prefill() {
    let _guard = mlx_test_guard();
    for depth in 1..=3 {
        let model = load_at(&Checkpoint::new(), depth);
        let taps = taps(depth);
        let visits = model.visit_states(&input(&PROMPT));
        let mut plain = model.make_layer_state().expect("state");
        let expected = model
            .forward_layer_state_hidden(&input(&PROMPT), &mut plain, Some(PROMPT.len() - 1))
            .expect("prefill");

        let mut state = model.make_layer_state().expect("state");
        let (hidden, whole) = model
            .forward_layer_state_captured(
                &input(&PROMPT),
                &mut state,
                Some(PROMPT.len() - 1),
                &taps,
            )
            .expect("prefill");
        assert_eq!(values(&hidden), values(&expected), "depth {depth}");
        assert_eq!(contents(&state), contents(&plain), "depth {depth}");
        for (tap, ours) in taps.iter().zip(&whole) {
            assert_eq!(
                values(ours),
                values(&visits[*tap]),
                "depth {depth} tap {tap}"
            );
        }

        let mut state = model.make_layer_state().expect("state");
        let mut worst = 0.0;
        let mut start = 0;
        for piece in [&PROMPT[..3], &PROMPT[3..4], &PROMPT[4..]] {
            let (_, pieces) = model
                .forward_layer_state_captured(&input(piece), &mut state, None, &taps)
                .expect("prefill");
            let end = start + piece.len() as i32;
            for (ours, theirs) in pieces.iter().zip(&whole) {
                let width = mlxcel_core::array_shape(theirs)[2];
                let theirs = mlxcel_core::slice(theirs, &[0, start, 0], &[1, end, width]);
                assert_close(&format!("depth {depth} pieces"), ours, &theirs, &mut worst);
            }
            start = end;
        }
        println!("depth {depth}: pieces differ by at most {worst}");
    }
}

/// The entries MTP and DFlash use run the same visits: the block's taps and the
/// prefill's taps are those of the layer-state entries.
#[test]
fn the_shared_speculative_entries_run_the_loop() {
    let _guard = mlx_test_guard();
    let model = load_at(&Checkpoint::new(), 2);
    let taps = taps(2);
    let table = model.tied_head_table().expect("a tied head");

    let mut state = model.make_layer_state().expect("state");
    let (hidden, tapped) = model
        .forward_layer_state_captured(&input(&PROMPT), &mut state, None, &taps)
        .expect("prefill");
    let mut caches = model.make_speculative_caches();
    let prefill = model.forward_prefill_with_capture_layers(&input(&PROMPT), &mut caches, &taps);
    assert_eq!(values(&prefill.logits), values(&table.as_linear(&hidden)));
    for (ours, theirs) in prefill.hidden_states.iter().zip(&tapped) {
        assert_eq!(values(ours), values(theirs));
    }

    let block = model
        .verify_layer_state(&input(&BLOCK), &mut state, &taps)
        .expect("verify");
    let verify = model.forward_speculative(&input(&BLOCK), &mut caches, &taps);
    assert_eq!(
        values(&verify.logits),
        values(&table.as_linear(&block.hidden))
    );
    for (ours, theirs) in verify.hidden_states.iter().zip(&block.taps) {
        assert_eq!(values(ours), values(theirs));
    }
}

/// Every refusal comes before a cache moves.
#[test]
fn bad_requests_are_refused_before_any_cache_moves() {
    let _guard = mlx_test_guard();
    let model = load_at(&Checkpoint::new(), 1);
    let mut state = prefilled(&model);
    let offsets = |state: &[LayerState]| state.iter().map(LayerState::offset).collect::<Vec<_>>();
    let before = offsets(&state);
    let taps_of_depth_2 = taps(2);
    let error = model
        .verify_layer_state(&input(&BLOCK), &mut state, &taps_of_depth_2)
        .err()
        .expect("refused");
    assert!(error.contains("outside the model's 24 visits"), "{error}");
    let error = model
        .forward_layer_state_captured(&input(&BLOCK), &mut state, None, &taps_of_depth_2)
        .err()
        .expect("refused");
    assert!(error.contains("outside the model's 24 visits"), "{error}");
    let two_rows = mlxcel_core::from_slice_i32(&[1, 2], &[2, 1]);
    let error = model
        .verify_layer_state(&two_rows, &mut state, &[1])
        .err()
        .expect("refused");
    assert!(error.contains("not one row"), "{error}");
    assert_eq!(offsets(&state), before);

    let block = model
        .verify_layer_state(&input(&BLOCK), &mut state, &[])
        .expect("verify");
    for kept in [0, BLOCK.len() + 1] {
        let error = model
            .rollback_layer_state(&mut state, &block, kept)
            .expect_err("refused");
        assert!(error.contains("cannot keep"), "{error}");
    }
}
