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

//! Rows that reach the LongRoPE threshold while the server decodes (issue
//! #4381), over the tiny Phi-3 of `models::longrope_reencode_tests`, whose
//! threshold is three positions. A row's reply is compared with one in which
//! every token comes from a fresh prefill.

use std::sync::{Arc, mpsc};

use mlxcel_core::speculative::prompt_lookup::PromptLookupConfig;

use super::pad_trim::set_alignment_override_for_test;
use super::scheduler_model_owned_cache_tests::test_store;
use super::scheduler_prompt_cache_plan_tests::run_turn;
use super::scheduler_prompt_lookup_tests::enqueue;
use super::*;
use crate::models::longrope_reencode_tests::{fresh_greedy, telling_prompt};
use crate::models::phi3::tests::tiny_longrope_model_with;
use crate::server::config::{DecodeStorageBackend, PreemptionPolicy};
use crate::server::state::BatchMetrics;
use crate::tokenizer::MlxcelTokenizer;

/// The tiny model's `original_max_position_embeddings`.
const L: usize = 3;
const STEPS: usize = 7;
/// A reply long enough to outlast another row's prefill and re-encode.
const LONG: usize = 40;

fn scheduler(storage: DecodeStorageBackend, chunk: usize, lookup: bool) -> BatchScheduler {
    let (_tx, rx) = mpsc::channel();
    let mut sched = BatchScheduler::with_config(
        LoadedModel::Phi3(tiny_longrope_model_with(false)),
        MlxcelTokenizer::stub_all_byte_fallback(),
        Vec::new(),
        rx,
        4,
        8,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
        chunk,
        false,
        PreemptionPolicy::default(),
        4,
        storage,
    );
    if lookup {
        sched = sched.with_speculative_dispatch(crate::server::SpeculativeDispatch::PromptLookup {
            config: PromptLookupConfig::default(),
            max_batch: 4,
        });
    }
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    sched
}

/// Run every queued request to its end. Returns each `(prompt, reply)` and,
/// per decode tick with a re-encode running, how many tokens the other rows
/// gained in it.
fn drain(sched: &mut BatchScheduler) -> (Vec<(Vec<i32>, Vec<i32>)>, Vec<usize>) {
    let mut done = Vec::new();
    let mut gained = Vec::new();
    for _ in 0..200 {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.discard_lookahead();
                sched.execute_prefill(id);
            }
            BatchSchedulerAction::Decode(ids) => {
                let count = |sched: &BatchScheduler| -> usize {
                    sched
                        .active_batch
                        .iter_sequences()
                        .map(|seq| seq.generated_tokens.len())
                        .sum()
                };
                let before = count(sched);
                sched.execute_decode_step(&ids);
                let running = sched
                    .rope_reencodes
                    .values()
                    .any(|state| *state != rope_reencode::RopeReencode::Done);
                if running {
                    gained.push(count(sched) - before);
                }
            }
            BatchSchedulerAction::Idle => return (done, gained),
            other => panic!("unexpected scheduler action {other:?}"),
        }
        for seq in sched.active_batch.iter_sequences() {
            if seq.state.is_finished() {
                done.push((seq.prompt_tokens.clone(), seq.generated_tokens.clone()));
            }
        }
        sched.finalize_completed();
    }
    panic!("the scheduler never went idle");
}

fn reply(done: &[(Vec<i32>, Vec<i32>)], prompt: &[i32]) -> Vec<i32> {
    done.iter()
        .find(|(p, _)| p == prompt)
        .map(|(_, reply)| reply.clone())
        .expect("the row finished")
}

#[test]
fn a_single_row_re_encodes_at_the_threshold() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_longrope_model_with(false);
    let below = telling_prompt(&model, L - 1, STEPS);
    let full = telling_prompt(&model, L, STEPS);
    for storage in [DecodeStorageBackend::Dense, DecodeStorageBackend::Paged] {
        for (chunk, lookup) in [(0, false), (2, false), (0, true)] {
            for prompt in [&below, &full] {
                let mut sched = scheduler(storage, chunk, lookup);
                let _rx = enqueue(&mut sched, prompt, STEPS);
                let (done, _) = drain(&mut sched);
                assert_eq!(
                    reply(&done, prompt),
                    fresh_greedy(&model, prompt, STEPS),
                    "{storage:?}, chunk {chunk}, lookup {lookup}, {prompt:?}"
                );
                assert!(sched.rope_reencodes.is_empty(), "state left behind");
            }
        }
    }
}

/// Tile padding is not part of the sequence: a prompt below the threshold keeps
/// the short table when its last piece is padded past it, whether that piece
/// starts the prompt or follows another one.
#[test]
fn a_padded_prefill_keeps_the_table_of_the_real_length() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_longrope_model_with(false);
    for aligned in [true, false] {
        set_alignment_override_for_test(Some(aligned));
        for (len, chunk) in [(L - 1, 0), (L, 0), (L, 2), (L + 2, 0), (L + 2, 2)] {
            let prompt = telling_or_any_prompt(&model, len);
            let mut sched = scheduler(DecodeStorageBackend::Dense, chunk, false);
            let _rx = enqueue(&mut sched, &prompt, STEPS);
            let (done, _) = drain(&mut sched);
            assert_eq!(
                reply(&done, &prompt),
                fresh_greedy(&model, &prompt, STEPS),
                "aligned {aligned}, chunk {chunk}, {prompt:?}"
            );
        }
    }
    set_alignment_override_for_test(None);
}

/// A prompt past the threshold never crosses it, so none separates a re-encode
/// from the in-place switch there.
fn telling_or_any_prompt(model: &crate::models::Phi3Model, len: usize) -> Vec<i32> {
    if len <= L {
        telling_prompt(model, len, STEPS)
    } else {
        (0..len as i32).map(|i| (7 + 5 * i) % 32).collect()
    }
}

/// One row crosses while a row already past the threshold decodes on: both
/// replies are the fresh ones, and the second row gains a token in every tick
/// the re-encode takes.
#[test]
fn one_row_of_a_batch_re_encodes_while_the_other_decodes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_longrope_model_with(false);
    let crossing = telling_prompt(&model, L - 1, STEPS);
    let long: Vec<i32> = (0..L as i32 + 2).map(|i| (7 + 5 * i) % 32).collect();
    for storage in [DecodeStorageBackend::Dense, DecodeStorageBackend::Paged] {
        let mut sched = scheduler(storage, 1, false);
        let _long_rx = enqueue(&mut sched, &long, LONG);
        let _crossing_rx = enqueue(&mut sched, &crossing, STEPS);
        let (done, gained) = drain(&mut sched);
        for (prompt, steps) in [(&crossing, STEPS), (&long, LONG)] {
            assert_eq!(
                reply(&done, prompt),
                fresh_greedy(&model, prompt, steps),
                "{storage:?}, {prompt:?}"
            );
        }
        assert_eq!(gained, vec![1; L - 1], "{storage:?}: one chunk per tick");
    }
}

/// Two rows that reach the threshold in the same tick take turns.
#[test]
fn rows_that_cross_together_all_re_encode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_longrope_model_with(false);
    let first = telling_prompt(&model, L - 1, STEPS);
    let second: Vec<i32> = first.iter().map(|t| (t + 11) % 32).collect();
    let mut sched = scheduler(DecodeStorageBackend::Paged, 0, false);
    let _a = enqueue(&mut sched, &first, STEPS);
    let _b = enqueue(&mut sched, &second, STEPS);
    let (done, _) = drain(&mut sched);
    for prompt in [&first, &second] {
        assert_eq!(reply(&done, prompt), fresh_greedy(&model, prompt, STEPS));
    }
}

/// A prefill cohort whose rows select different tables is prefilled row by
/// row, so the short row does not start on the long table.
#[test]
fn a_cohort_across_the_threshold_prefills_each_row_with_its_own_table() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_longrope_model_with(false);
    let short = telling_prompt(&model, L - 1, STEPS);
    let long: Vec<i32> = (0..L as i32 + 2).map(|i| (7 + 5 * i) % 32).collect();
    let mut sched = scheduler(DecodeStorageBackend::Dense, 0, false);
    let _a = enqueue(&mut sched, &short, STEPS);
    let _b = enqueue(&mut sched, &long, STEPS);
    sched.execute_batched_prefill();
    let (done, _) = drain(&mut sched);
    for prompt in [&short, &long] {
        assert_eq!(reply(&done, prompt), fresh_greedy(&model, prompt, STEPS));
    }
}

/// A finished row that crossed is stored under the long table, and the next
/// turn that adopts it replies as a cold run does.
#[test]
fn a_crossing_reply_is_reused_by_the_next_turn() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_longrope_model_with(false);
    let prompt = telling_prompt(&model, L - 1, STEPS);
    let mut sched =
        scheduler(DecodeStorageBackend::Paged, 0, false).with_prompt_cache(Some(test_store()));
    let (first, _, _) = run_turn(&mut sched, &prompt, None, STEPS);
    assert_eq!(
        first.generated_token_ids,
        fresh_greedy(&model, &prompt, STEPS)
    );
    let mut next = prompt.clone();
    next.extend_from_slice(&first.generated_token_ids[..STEPS - 1]);
    next.extend([4, 9]);
    let (second, _, _) = run_turn(&mut sched, &next, None, STEPS);
    assert!(second.cached_tokens > L, "adopted {}", second.cached_tokens);
    assert_eq!(
        second.generated_token_ids,
        fresh_greedy(&model, &next, STEPS)
    );
}
