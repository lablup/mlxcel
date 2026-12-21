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

//! Batch, pipeline and draft-count invariance of a seeded row (#4135).
//!
//! The model returns the same logits at every position, so a seeded,
//! unfiltered row's tokens are a function of its seed and positions alone:
//! the synchronous B = 1 step (per-row chain), a mixed fused batch, the
//! pipelined submit with a step in flight, and verify rounds of any draft
//! count must all emit the same stream.

use std::collections::HashSet;

use super::direct_decode::DecodeState;
use super::*;
use crate::generate::{LanguageModel, SamplingConfig};
use crate::layers::KVCache;
use crate::{MlxArray, UniquePtr, ffi};

const VOCAB: usize = 16;
const EOS: i32 = 15;
const PROMPT: [i32; 3] = [1, 2, 3];
const STEPS: usize = 12;

/// Every position of every row gets the same logits: a spread over tokens
/// `0..15` and EOS masked out.
struct FixedLogits;

impl FixedLogits {
    fn logits(rows: i32, len: i32) -> UniquePtr<MlxArray> {
        let row: Vec<f32> = (0..VOCAB)
            .map(|t| {
                if t as i32 == EOS {
                    -1.0e9
                } else {
                    ((t * 7) % 5) as f32 * 0.35
                }
            })
            .collect();
        let data: Vec<f32> = (0..rows * len).flat_map(|_| row.iter().copied()).collect();
        ffi::from_slice_f32(&data, &[rows, len, VOCAB as i32])
    }

    fn append(caches: &mut [KVCache], n: i32) {
        for cache in caches.iter_mut() {
            let k = ffi::zeros(&[1, 1, n, 4], crate::dtype::FLOAT32);
            let v = ffi::zeros(&[1, 1, n, 4], crate::dtype::FLOAT32);
            cache.update(k, v);
        }
    }
}

impl LanguageModel for FixedLogits {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = ffi::array_shape(input_ids);
        Self::append(caches, shape[1]);
        Self::logits(shape[0], shape[1])
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = ffi::array_shape(input_ids);
        for caches in batch_caches.iter_mut() {
            Self::append(caches, shape[1]);
        }
        Self::logits(shape[0], shape[1])
    }

    fn make_caches(&self) -> Vec<KVCache> {
        vec![KVCache::new()]
    }

    fn num_layers(&self) -> usize {
        1
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        vec![EOS]
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        true
    }
}

fn seeded(seed: u64) -> SamplingConfig {
    SamplingConfig {
        seed: Some(seed),
        ..SamplingConfig::with_temperature(1.0)
    }
}

/// An open sequence whose prompt is in the state and whose last emitted
/// token, `first`, is already in its stream (not yet in the state).
fn open<'s>(
    engine: &mut Engine<&FixedLogits>,
    sampling: &'s SamplingConfig,
    first: i32,
) -> DecodeState<'s> {
    let id = engine.open(SequenceSpec::default()).unwrap();
    let input = ffi::from_slice_i32(&PROMPT, &[1, PROMPT.len() as i32]);
    ffi::eval(&engine.verify(id, &input).unwrap());
    engine.commit_appends(id, PROMPT.len() as i32);
    let mut state = DecodeState::new(id, &PROMPT, sampling, vec![EOS], 4 * STEPS);
    state.generated.push(first);
    state
}

/// `STEPS` synchronous steps of the given sequences, as one batch.
fn decode_together(engine: &mut Engine<&FixedLogits>, states: &mut [DecodeState<'_>]) {
    let ids: Vec<_> = states.iter().map(|s| s.id).collect();
    for _ in 0..STEPS {
        let last: Vec<i32> = states.iter().map(|s| s.last_token().unwrap()).collect();
        let input = ffi::from_slice_i32(&last, &[states.len() as i32, 1]);
        let batch = StepBatch {
            seq_ids: &ids,
            input: &input,
        };
        let mut rows: Vec<_> = states.iter_mut().map(DecodeState::row).collect();
        let out = engine.step(&batch, &mut rows).unwrap();
        assert!(
            out.rows
                .iter()
                .all(|o| o.error.is_none() && o.finish.is_none())
        );
    }
}

/// The seeded row's stream decoded alone (B = 1, the per-row chain).
fn alone(seed: u64) -> Vec<i32> {
    let model = FixedLogits;
    let mut engine = Engine::with_capacity(&model, 1);
    let sampling = seeded(seed);
    let mut state = open(&mut engine, &sampling, 4);
    decode_together(&mut engine, std::slice::from_mut(&mut state));
    state.generated
}

#[test]
fn a_seeded_row_draws_the_same_tokens_alone_and_in_a_mixed_batch() {
    let reference = alone(7);
    assert!(
        reference.iter().skip(1).collect::<HashSet<_>>().len() > 3,
        "the fixed logits must leave the draw stochastic: {reference:?}"
    );

    let model = FixedLogits;
    let mut engine = Engine::with_capacity(&model, 3);
    let (a, b, c) = (seeded(7), seeded(99), SamplingConfig::with_temperature(1.0));
    let mut states = vec![
        open(&mut engine, &b, 4),
        open(&mut engine, &a, 4),
        open(&mut engine, &c, 4),
    ];
    // One shared fused draw: the batch is the mixed keyed/unkeyed case.
    assert!(fused_params(&states.iter_mut().map(DecodeState::row).collect::<Vec<_>>()).is_some());
    decode_together(&mut engine, &mut states);
    assert_eq!(states[1].generated, reference, "seed 7 inside the batch");
    assert_eq!(states[0].generated, alone(99), "seed 99 inside the batch");
    assert_ne!(states[0].generated, states[1].generated);
}

#[test]
fn a_pipelined_submit_draws_the_keyed_token_of_its_position() {
    let reference = alone(11);
    let model = FixedLogits;
    let mut engine = Engine::with_capacity(&model, 1);
    let sampling = seeded(11);
    let mut state = open(&mut engine, &sampling, 4);
    let params = FusedSampleParams::from_config(&sampling);
    let id = state.id;
    let bias = [&sampling.token_bias];

    // Step n from the committed stream, then step n + 1 fed by step n's
    // device tokens before they are committed.
    let input = ffi::from_slice_i32(&[state.last_token().unwrap()], &[1, 1]);
    let batch = StepBatch {
        seq_ids: std::slice::from_ref(&id),
        input: &input,
    };
    let mut pending = engine
        .submit(&batch, &params, &bias, &state.keyed_draws(0))
        .unwrap();
    while state.generated.len() <= STEPS {
        let input = lookahead_feedback_input(&pending);
        let batch = StepBatch {
            seq_ids: std::slice::from_ref(&id),
            input: &input,
        };
        let next = engine
            .submit(&batch, &params, &bias, &state.keyed_draws(1))
            .unwrap();
        let host = try_tokens_to_host(&pending).unwrap();
        let out = engine.finish_rows(&host, &mut [state.row()]);
        assert!(out[0].error.is_none() && out[0].finish.is_none());
        pending = next;
    }
    assert_eq!(state.generated, reference);
}

#[test]
fn verify_rounds_of_any_draft_count_emit_the_plain_decode_stream() {
    let reference = alone(23);
    let model = FixedLogits;
    let sampling = seeded(23);
    for draft_len in 0..=4usize {
        for wrong in [false, true] {
            let mut engine = Engine::with_capacity(&model, 1);
            let mut state = open(&mut engine, &sampling, 4);
            while state.generated.len() <= STEPS {
                let done = state.generated.len();
                // Proposals are the true continuation, or a wrong token at the
                // second position, so acceptance and rejection both happen.
                let draft: Vec<i32> = reference
                    .iter()
                    .skip(done)
                    .take(draft_len)
                    .enumerate()
                    .map(|(i, &t)| if wrong && i == 1 { (t + 1) % EOS } else { t })
                    .collect();
                let current = state.last_token().unwrap();
                let round = engine
                    .verify_round(&mut state.row(), current, &draft, |_| true)
                    .unwrap();
                assert!(round.error().is_none(), "draft_len {draft_len}");
            }
            let n = reference.len().min(state.generated.len());
            assert_eq!(
                state.generated[..n],
                reference[..n],
                "draft_len {draft_len} wrong {wrong}"
            );
        }
    }
}
