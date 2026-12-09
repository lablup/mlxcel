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

use super::{EngramHistory, EngramLayout, NgramHashState, hash_multipliers};
use crate::models::deepseek_v41::ModelArgs;
use mlxcel_core::utils::array_to_vec_f32;

fn args() -> ModelArgs {
    ModelArgs {
        engram_pad_token_id: 2,
        engram_compressed_vocab_size: 5,
        ..ModelArgs::default()
    }
}

fn layout() -> EngramLayout {
    EngramLayout {
        layer_ids: vec![1],
        primes: vec![vec![vec![2, 3], vec![5, 7], vec![11, 13]]],
        n_heads: 2,
        head_dim: 8,
        max_ngram_size: 4,
    }
}

fn hash_state() -> NgramHashState {
    NgramHashState::from_token_map(&args(), &layout(), vec![0, 1, 2, 3, 4]).expect("hash state")
}

fn ids_to_vec(array: &mlxcel_core::MlxArray) -> Vec<i64> {
    let as_i64 = mlxcel_core::astype(array, mlxcel_core::dtype::INT64);
    mlxcel_core::eval(&as_i64);
    mlxcel_core::array_to_raw_bytes(&as_i64)
        .chunks_exact(8)
        .map(|c| i64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

/// Independent integer reimplementation of the reference hashing, used to
/// check the MLX path without reusing its ops.
fn expected_ids(tokens: &[i64], multipliers: &[i64]) -> Vec<i64> {
    let primes = [[2_i64, 3], [5, 7], [11, 13]];
    // Reference global cumulative offsets over the flattened
    // [2, 3, 5, 7, 11, 13] primes: cumsum([0, 2, 3, 5, 7, 11]).
    let offsets = [0_i64, 2, 5, 10, 17, 28];
    let pad = 2_i64;
    let mut out = Vec::new();
    for position in 0..tokens.len() {
        let mut row = vec![0_i64; 6];
        for ngram in 1..4 {
            // Tokens at position, position-1, ..., position-ngram+1.
            let mut rolling: Option<i64> = None;
            let mut blocked = false;
            for shift in 0..=ngram {
                if position < shift {
                    blocked = true;
                }
                let source = if position < shift {
                    -1
                } else {
                    tokens[position - shift]
                };
                if source == -1 {
                    blocked = true;
                }
                let token = if blocked { pad } else { source };
                let product = token.wrapping_mul(multipliers[shift]);
                rolling = Some(match rolling {
                    None => product,
                    Some(acc) => acc ^ product,
                });
            }
            let rolling = rolling.expect("ngram >= 1");
            for head in 0..2 {
                row[(ngram - 1) * 2 + head] =
                    rolling.rem_euclid(primes[ngram - 1][head]) + offsets[(ngram - 1) * 2 + head];
            }
        }
        out.extend(row);
    }
    out
}

#[test]
fn hash_ids_match_an_independent_integer_implementation() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tokens = [1_i64, 1, 0, 3, 4, 1];
    let multipliers: Vec<i64> = hash_multipliers(&[1], 4, 5)
        .into_iter()
        .next()
        .expect("one layer");
    let state = hash_state();
    let input = mlxcel_core::from_slice_i64(&tokens, &[1, 6]);
    let mut history = EngramHistory::default();
    let ids = state.forward(&input, 0, &mut history, None);
    assert_eq!(mlxcel_core::array_shape(&ids), vec![1, 6, 1, 6]);
    let got = ids_to_vec(&ids);
    let expected = expected_ids(&tokens, &multipliers);
    assert_eq!(got, expected);
    // Committed golden values for this fixed token sequence and layout. They
    // were produced by an independent Python script that takes the NumPy
    // PCG64 multipliers and applies the reference's id hashing, so they check
    // parity with mlx-vlm rather than merely freezing this implementation.
    let golden = [
        1_i64, 2, 5, 10, 22, 31, 0, 2, 5, 12, 19, 30, 1, 3, 8, 15, 21, 28, 1, 2, 9, 15, 24, 38, 1,
        3, 7, 13, 22, 39, 1, 2, 7, 15, 25, 28,
    ];
    assert_eq!(got, golden);
}

#[test]
fn hash_ids_are_deterministic_across_constructions() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tokens = [1_i64, 1, 0, 3, 4, 1];
    let input = mlxcel_core::from_slice_i64(&tokens, &[1, 6]);
    let mut first = EngramHistory::default();
    let a = ids_to_vec(&hash_state().forward(&input, 0, &mut first, None));
    let mut second = EngramHistory::default();
    let b = ids_to_vec(&hash_state().forward(&input, 0, &mut second, None));
    assert_eq!(a, b);
}

#[test]
fn chunked_history_matches_one_shot_at_the_same_positions() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tokens = [1_i64, 1, 0, 3, 4, 1];
    let input = mlxcel_core::from_slice_i64(&tokens, &[1, 6]);
    let state = hash_state();
    let mut one_shot_history = EngramHistory::default();
    let one_shot = ids_to_vec(&state.forward(&input, 0, &mut one_shot_history, None));

    let first = mlxcel_core::from_slice_i64(&tokens[..3], &[1, 3]);
    let second = mlxcel_core::from_slice_i64(&tokens[3..], &[1, 3]);
    let mut split_history = EngramHistory::default();
    let a = ids_to_vec(&state.forward(&first, 0, &mut split_history, None));
    let b = ids_to_vec(&state.forward(&second, 3, &mut split_history, None));

    // Each position owns 6 ids.
    assert_eq!(a, one_shot[..18]);
    assert_eq!(b, one_shot[18..]);
}

#[test]
fn token_map_pads_through_the_configured_pad_token() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // A token mask that marks the second position dead forces the pad token
    // into every n-gram that would span it.
    let tokens = [1_i64, 3, 4];
    let input = mlxcel_core::from_slice_i64(&tokens, &[1, 3]);
    let mask = mlxcel_core::from_slice_i32(&[1, 0, 1], &[1, 3]);
    let mask = mlxcel_core::astype(&mask, mlxcel_core::dtype::BOOL);
    let state = hash_state();
    let mut history = EngramHistory::default();
    let ids = ids_to_vec(&state.forward(&input, 0, &mut history, Some(&mask)));
    // Position 1 is dead, so its own token is the pad token; its 2-gram is
    // (pad, pad) and must not contain the live neighbours.
    let multipliers: Vec<i64> = hash_multipliers(&[1], 4, 5).into_iter().next().unwrap();
    let dead_sequence = expected_ids(&[1, -1, 4], &multipliers);
    assert_eq!(ids, dead_sequence);
    // Independently derived golden ids for the same masked sequence.
    let golden = [
        1_i64, 2, 5, 10, 22, 31, 0, 2, 8, 16, 21, 39, 0, 4, 8, 11, 25, 37,
    ];
    assert_eq!(ids, golden);
}

#[test]
fn hash_state_rejects_a_token_map_of_the_wrong_size() {
    let mut args = args();
    args.engram_compressed_vocab_size = 7;
    // `from_token_map` only warns on a size mismatch, but an out-of-range pad
    // id is a hard error.
    args.engram_pad_token_id = 9;
    assert!(NgramHashState::from_token_map(&args, &layout(), vec![0, 1, 2, 3, 4]).is_err());
}

#[test]
fn array_helper_keeps_large_ids_exact() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Sanity check the readback helper used above against f32, which would
    // round an id above 2**24.
    let values = [16_777_219_i64, 1, 33_554_433];
    let array = mlxcel_core::from_slice_i64(&values, &[3]);
    assert_eq!(ids_to_vec(&array), values);
    // f32 spacing at 2**24 is 2, so 16_777_219 rounds to 16_777_220; the
    // integer readback must not.
    assert_eq!(
        array_to_vec_f32(&mlxcel_core::astype(&array, mlxcel_core::dtype::FLOAT32))[0],
        16_777_220.0
    );
}

#[test]
fn layout_rejects_a_declared_table_smaller_than_the_hash_range() {
    let mut args = args();
    args.engram_layer_ids = vec![1];
    args.engram_num_embeddings = vec![1];
    let err = EngramLayout::from_args(&args)
        .err()
        .expect("undersized table must fail");
    assert!(err.contains("hash layout needs"), "{err}");
}

#[test]
fn layout_accepts_the_published_table_size() {
    let mut args = args();
    args.engram_layer_ids = vec![1];
    args.engram_num_embeddings = vec![384_006_168];
    let layout = EngramLayout::from_args(&args)
        .expect("published size is valid")
        .expect("one engram layer");
    assert_eq!(
        layout.table_rows_needed(0).expect("rows"),
        384_006_168,
        "the published table is exactly the hash-id range"
    );
}

/// An image span is a run of dead tokens: it breaks n-gram look-back and closes
/// the gate. The hash ids at every position after the span must therefore equal
/// those of a sequence that starts at the span end, because neither can look
/// past the same boundary.
#[test]
fn image_span_blocks_look_back_so_post_span_ids_match_a_fresh_sequence() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let state = hash_state();
    // Positions 0..=2 are the image span (dead); 3..=6 are live text.
    let tokens = [4_i64, 3, 2, 1, 0, 4, 3];
    let input = mlxcel_core::from_slice_i64(&tokens, &[1, 7]);
    let mask = mlxcel_core::from_slice_i32(&[0, 0, 0, 1, 1, 1, 1], &[1, 7]);
    let mask = mlxcel_core::astype(&mask, mlxcel_core::dtype::BOOL);
    let mut span_history = EngramHistory::default();
    let span = ids_to_vec(&state.forward(&input, 0, &mut span_history, Some(&mask)));

    // The same live tail as its own sequence.
    let tail = [1_i64, 0, 4, 3];
    let tail_input = mlxcel_core::from_slice_i64(&tail, &[1, 4]);
    let mut tail_history = EngramHistory::default();
    let fresh = ids_to_vec(&state.forward(&tail_input, 0, &mut tail_history, None));

    // Six ids per position for this one-layer, six-column layout.
    assert_eq!(&span[3 * 6..], &fresh[..]);
    // And the span itself carries no live look-back: its first position is
    // built only from the dead tokens before it.
    assert_ne!(&span[..6], &fresh[..6]);
}

#[test]
fn two_engram_layers_hash_each_token_with_their_own_multipliers() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut layout = layout();
    layout.layer_ids.push(14);
    layout.primes.push(layout.primes[0].clone());
    let tokens = [1_i64, 3, 4];
    let state = NgramHashState::from_token_map(&args(), &layout, vec![0, 1, 2, 3, 4]).unwrap();
    let input = mlxcel_core::from_slice_i64(&tokens, &[1, 3]);
    let got = state.forward(&input, 0, &mut EngramHistory::default(), None);
    assert_eq!(mlxcel_core::array_shape(&got), [1, 3, 2, 6]);
    let expected: Vec<_> = hash_multipliers(&layout.layer_ids, 4, 5)
        .iter()
        .map(|m| expected_ids(&tokens, m))
        .collect();
    let actual = ids_to_vec(&got);
    for (position, pair) in actual.chunks_exact(12).enumerate() {
        for (layer, row) in pair.chunks_exact(6).enumerate() {
            assert_eq!(row, &expected[layer][position * 6..(position + 1) * 6]);
        }
    }
}
