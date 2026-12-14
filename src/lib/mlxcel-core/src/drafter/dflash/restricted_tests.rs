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

//! A restricted head against the same drafter's full head, dense and
//! quantized.

use std::slice::from_ref;

use super::*;
use crate::drafter::dflash::model::DFlashDraftModel;
use crate::dtype;
use crate::weights::quantize_matrices_in_place;

/// Wide enough for the quantized group size.
const WIDTH: i32 = 64;
const VOCAB: i32 = 100;
const MASK: i32 = 99;

fn config() -> DFlashConfig {
    DFlashConfig {
        hidden_size: WIDTH as usize,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 32,
        vocab_size: VOCAB as usize,
        mask_token_id: MASK,
        block_size: 8,
        markov_rank: WIDTH as usize,
        tie_word_embeddings: false,
        num_target_layers: None,
        target_layer_ids: vec![0, 1],
        ..DFlashConfig::default()
    }
}

/// A whole drafter of random weights.
fn drafter_weights(kind: i32) -> WeightMap {
    let mut weights = WeightMap::new();
    let mut seed = 0;
    let mut matrix = |name: &str, rows: i32, columns: i32| {
        seed += 1;
        let key = ffi::random_key(seed);
        let scale = 1.0 / (columns as f32).sqrt();
        // SAFETY: `key` is a live array for the whole call.
        let values = unsafe { ffi::random_normal(&[rows, columns], dtype::FLOAT32, &*key) };
        let values = crate::multiply_scalar(&values, scale);
        weights.insert(format!("{name}.weight"), ffi::astype(&values, kind));
    };
    matrix("embed_tokens", VOCAB, WIDTH);
    matrix("lm_head", VOCAB, WIDTH);
    matrix("markov_head.markov_w1", VOCAB, WIDTH);
    matrix("markov_head.markov_w2", VOCAB, WIDTH);
    matrix("confidence_head.proj", 1, 2 * WIDTH);
    matrix("fc", WIDTH, 2 * WIDTH);
    for layer in 0..2 {
        for (name, rows, columns) in [
            ("self_attn.q_proj", 128, WIDTH),
            ("self_attn.k_proj", 64, WIDTH),
            ("self_attn.v_proj", 64, WIDTH),
            ("self_attn.o_proj", WIDTH, 128),
            ("mlp.gate_proj", 128, WIDTH),
            ("mlp.up_proj", 128, WIDTH),
            ("mlp.down_proj", WIDTH, 128),
        ] {
            matrix(&format!("layers.{layer}.{name}"), rows, columns);
        }
    }
    let mut norm = |name: String, width| {
        weights.insert(format!("{name}.weight"), ffi::ones(&[width], kind));
    };
    norm("hidden_norm".to_string(), WIDTH);
    norm("norm".to_string(), WIDTH);
    for layer in 0..2 {
        for name in ["input_layernorm", "post_attention_layernorm"] {
            norm(format!("layers.{layer}.{name}"), WIDTH);
        }
        for name in ["self_attn.q_norm", "self_attn.k_norm"] {
            norm(format!("layers.{layer}.{name}"), 32);
        }
    }
    weights
}

/// The checkpoint dense and at both quantized widths, all from bf16.
fn precisions() -> Vec<(&'static str, WeightMap)> {
    let packed = |bits| {
        let mut weights = drafter_weights(dtype::BFLOAT16);
        quantize_matrices_in_place(&mut weights, DRAFTER_GROUP_SIZE, bits).expect("quantize");
        weights
    };
    vec![
        ("bf16", drafter_weights(dtype::BFLOAT16)),
        ("8-bit", packed(8)),
        ("4-bit", packed(4)),
    ]
}

fn target_hidden(rows: i32, kind: i32) -> UniquePtr<MlxArray> {
    let key = ffi::random_key(77);
    // SAFETY: `key` is a live array for the whole call.
    let values = unsafe { ffi::random_normal(&[1, rows, 2 * WIDTH], dtype::FLOAT32, &*key) };
    ffi::astype(&values, kind)
}

fn block(anchor: i32, length: usize) -> UniquePtr<MlxArray> {
    let mut tokens = vec![MASK; length];
    tokens[0] = anchor;
    ffi::from_slice_i32(&tokens, &[1, length as i32])
}

fn floats(array: &MlxArray) -> Vec<f32> {
    ffi::array_to_raw_bytes(&ffi::astype(array, dtype::FLOAT32))
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("4 bytes")))
        .collect()
}

fn ints(array: &MlxArray) -> Vec<i32> {
    crate::drafter::dflash::materialize_argmax_i32_vec(
        array,
        ffi::array_shape(array).iter().product::<i32>() as usize,
    )
}

fn greedy(_: usize, scores: &MlxArray) -> UniquePtr<MlxArray> {
    ffi::astype(&ffi::argmax(scores, -1, true), dtype::INT32)
}

/// Every step scores the allowed tokens as the full heads do, proposes the best
/// of them, and feeds the target id, not the position, to the next step.
#[test]
fn the_chain_is_the_full_chain_over_the_allowed_tokens() {
    let subsets: [&[Range<i32>]; 3] = [
        from_ref(&(0..60)),
        &[3..4, 9..10, 40..90],
        from_ref(&(70..100)),
    ];
    for (name, weights) in precisions() {
        let model = DFlashDraftModel::from_weights(&weights, config()).expect("load");
        let markov = model.markov_head().expect("a Markov head");
        let target = target_hidden(5, dtype::BFLOAT16);
        let hidden = model.hidden(
            &block(12, 6),
            &model.project_context(&target),
            &mut model.make_cache(),
        );
        let logits = model.forward(&block(12, 6), &target, &mut model.make_cache());
        let (mut worst, mut largest) = (0.0f32, 0.0f32);
        for ranges in subsets {
            let head = RestrictedHead::from_weights(&weights, &config(), ranges).expect("head");
            let mut rows = Vec::new();
            let draft = head.chain(markov, &hidden, 12, |step, scores| {
                rows.push(floats(scores));
                greedy(step, scores)
            });
            let mut previous = 12;
            let mut expected = Vec::new();
            for step in 0..6 {
                let row = ffi::slice(&logits, &[0, step, 0], &[1, step + 1, VOCAB]);
                let bias = markov.transition_logits(&ffi::from_slice_i32(&[previous], &[1, 1]));
                let scores = floats(&ffi::add(&row, &bias));
                let allowed = ranges.iter().cloned().flatten();
                assert_eq!(rows[step as usize].len(), head.len());
                for (token, ours) in allowed.zip(&rows[step as usize]) {
                    worst = worst.max((ours - scores[token as usize]).abs());
                    largest = largest.max(ours.abs());
                }
                // The first of equal scores, as argmax takes.
                previous = ranges
                    .iter()
                    .cloned()
                    .flatten()
                    .reduce(|best, token| {
                        let better = scores[token as usize] > scores[best as usize];
                        if better { token } else { best }
                    })
                    .expect("a token");
                expected.push(previous);
            }
            assert_eq!(ints(&draft.tokens), expected, "{name} {ranges:?}");
            let allowed: Vec<i32> = ranges.iter().cloned().flatten().collect();
            let positions = ints(&draft.positions);
            assert_eq!(head.len(), allowed.len());
            assert!(
                positions
                    .iter()
                    .zip(&expected)
                    .all(|(&position, token)| allowed[position as usize] == *token)
            );
        }
        // 0 on an M3 Ultra. One bf16 step is allowed for other backends.
        println!("{name}: max error {worst} of {largest}");
        assert!(worst <= largest / 128.0, "{name}: {worst} of {largest}");
    }
}

/// Every matrix of a quantized drafter is read as quantized, `fc`, `lm_head`
/// and the confidence head included: at 8 bits the logits are the dense ones
/// but for rounding.
#[test]
fn a_quantized_drafter_scores_as_the_dense_one() {
    let [dense, packed, _] = precisions().try_into().ok().expect("three precisions");
    let run = |weights: &WeightMap| {
        let model = DFlashDraftModel::from_weights(weights, config()).expect("load");
        assert!(model.has_confidence_head());
        assert_eq!(model.context_features(), 2 * WIDTH as usize);
        let target = target_hidden(5, dtype::BFLOAT16);
        floats(&model.forward(&block(12, 6), &target, &mut model.make_cache()))
    };
    let (dense, packed) = (run(&dense.1), run(&packed.1));
    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    let cosine = dot(&dense, &packed) / (dot(&dense, &dense) * dot(&packed, &packed)).sqrt();
    assert!(cosine > 0.999, "{cosine}");
}

#[test]
fn a_drafter_without_its_own_head_is_refused() {
    let mut weights = drafter_weights(dtype::BFLOAT16);
    let error = RestrictedHead::from_weights(&weights, &config(), from_ref(&(50..101)))
        .err()
        .expect("refused");
    assert!(
        error.contains("lm_head") && error.contains("100"),
        "{error}"
    );
    weights.remove("lm_head.weight");
    let error = RestrictedHead::from_weights(&weights, &config(), from_ref(&(0..50)))
        .err()
        .expect("refused");
    assert!(error.contains("own full-vocabulary"), "{error}");
}
