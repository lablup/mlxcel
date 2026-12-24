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

//! Planned Gemma 4 slabs that are the whole KV budget (issue #4314).
//!
//! A forward that needs one slab more panics, so each test here fails with
//! that panic when the scheduler does not see slab rows. The block budget is
//! far away in all of them: only the slabs are short.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use super::block_reclaim::PagedBlockReclaimer;
use super::scheduler_burst_cancel_tests::{Leaving, TickSlice, WrongDrafter};
use super::scheduler_burst_snapshot_tests::force_mtp;
use super::scheduler_model_owned_cache_tests::{EOS_ID, cache_ctx, options};
use super::*;
use crate::LoadedModel;
use crate::models::gemma4_tests::build_synthetic_kv_shared_wrapper_with_window;
use crate::server::config::{DecodeStorageBackend, PreemptionPolicy};
use crate::server::model_provider::GenerateEvent;
use crate::server::prompt_cache::{PromptCacheConfig, PromptCacheStore};
use crate::server::state::BatchMetrics;
use crate::tokenizer::MlxcelTokenizer;
use mlxcel_core::cache::{PagedLayerKind, PagedSlabBudget};

const WINDOW: usize = 32;
const BLOCK: usize = 16;
/// Slab rows of the full layer: 128 positions over all sequences.
const FULL_ROWS: usize = 8;

struct Setup {
    chunk: usize,
    batch_prefill: usize,
    sliding_rows: usize,
    cache: bool,
}

const PLAIN: Setup = Setup {
    chunk: 32,
    batch_prefill: 1,
    sliding_rows: 32,
    cache: false,
};

fn scheduler(setup: &Setup) -> (BatchScheduler, u64) {
    let model = LoadedModel::Gemma4(build_synthetic_kv_shared_wrapper_with_window(WINDOW));
    let geometry = model.paged_layer_geometry().expect("Gemma 4 geometry");
    let slabs: Vec<usize> = geometry
        .iter()
        .map(|layer| match layer.kind {
            PagedLayerKind::Full => FULL_ROWS,
            _ => setup.sliding_rows,
        })
        .collect();
    let costs = crate::memory_estimate::paged_layer_block_bytes(&geometry, BLOCK, false);
    // The fixture stores FP32, twice the FP16 the geometry assumes.
    let costs: Vec<u64> = costs.iter().map(|bytes| bytes * 2).collect();
    let max_bytes = costs.iter().zip(&slabs).map(|(c, n)| c * *n as u64).sum();
    let store = setup.cache.then(|| {
        Arc::new(PromptCacheStore::with_config(PromptCacheConfig::new(
            true,
            4 << 20,
            32,
            Duration::from_secs(600),
            BLOCK,
        )))
    });
    let (_tx, rx) = mpsc::channel();
    let mut sched = BatchScheduler::with_config(
        model,
        MlxcelTokenizer::stub_all_byte_fallback(),
        vec![EOS_ID],
        rx,
        4,
        16,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
        setup.chunk,
        false,
        PreemptionPolicy::default(),
        setup.batch_prefill,
        DecodeStorageBackend::Paged,
    )
    .with_paged_block_budget(Some(100_000))
    .with_paged_slab_blocks(Some(slabs))
    .with_paged_slab_budget(Some(PagedSlabBudget {
        layer_block_bytes: costs,
        max_bytes,
    }))
    .with_prompt_cache(store);
    sched.paged_block_size_override = Some(BLOCK);
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    (sched, max_bytes)
}

fn prompt(start: i32, len: usize) -> Vec<i32> {
    (0..len as i32)
        .map(|i| (start + i).rem_euclid(7) + 1)
        .collect()
}

fn enqueue(
    sched: &mut BatchScheduler,
    tokens: Vec<i32>,
    max_tokens: usize,
    cached: bool,
) -> mpsc::Receiver<GenerateEvent> {
    let (tx, rx) = mpsc::channel();
    let mut opts = options();
    opts.ignore_eos = true;
    opts.max_tokens = max_tokens;
    opts.prompt_cache_ctx = cached.then(cache_ctx);
    sched.enqueue_request(
        "prompt".to_string(),
        Some(tokens),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    rx
}

/// Drive the scheduler until it is idle, checking the slab bytes each tick.
fn drain(sched: &mut BatchScheduler, max_bytes: u64) {
    for _ in 0..5000 {
        if !tick(sched, max_bytes) {
            return;
        }
    }
    panic!("the scheduler never went idle");
}

/// One scheduler tick, `false` when there was nothing to do.
fn tick(sched: &mut BatchScheduler, max_bytes: u64) -> bool {
    let action = sched.decide_action();
    // As the run loop does.
    sched.speculative_slice_yielded = matches!(action, BatchSchedulerAction::SpeculativeRound);
    match action {
        BatchSchedulerAction::Prefill(id) => {
            sched.discard_lookahead();
            sched.execute_prefill_action(id);
        }
        BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
        BatchSchedulerAction::SpeculativeRound => sched.execute_speculative_slice_round(),
        BatchSchedulerAction::Idle => return false,
        other => panic!("unexpected scheduler action {other:?}"),
    }
    sched.finalize_completed();
    let stats = sched.engine.pool().paged_stats().unwrap_or_default();
    assert!(stats.bytes_reserved as u64 <= max_bytes, "{stats:?}");
    true
}

/// The generated tokens, or the error the client got.
fn outcome(rx: &mpsc::Receiver<GenerateEvent>) -> Result<Vec<i32>, String> {
    rx.try_iter()
        .find_map(|event| match event {
            GenerateEvent::Done(result) => Some(Ok(result.generated_token_ids)),
            GenerateEvent::Error(err) => Some(Err(err)),
            _ => None,
        })
        .expect("every request is answered")
}

fn alone(tokens: Vec<i32>, max_tokens: usize) -> Vec<i32> {
    let (mut sched, max_bytes) = scheduler(&PLAIN);
    let rx = enqueue(&mut sched, tokens, max_tokens, false);
    drain(&mut sched, max_bytes);
    outcome(&rx).expect("a request alone fits")
}

/// Four prompts of which the full layer holds one at a time: each waits for
/// the slab and completes.
#[test]
fn prompts_wait_for_slab_rows_and_all_complete() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for batch_prefill in [1, 4] {
        let (mut sched, max_bytes) = scheduler(&Setup {
            batch_prefill,
            ..PLAIN
        });
        let rxs: Vec<_> = (0..4)
            .map(|i| enqueue(&mut sched, prompt(i, 80), 12, false))
            .collect();
        drain(&mut sched, max_bytes);
        for rx in &rxs {
            assert_eq!(outcome(rx).map(|tokens| tokens.len()), Ok(12));
        }
    }
}

/// Slabs that come out equal on every layer are a plan too, held to the same
/// bytes.
#[test]
fn equal_slab_sizes_are_held_to_the_budget() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut sched, max_bytes) = scheduler(&Setup {
        sliding_rows: FULL_ROWS,
        ..PLAIN
    });
    let rxs = [60, 90, 40, 70].map(|len| enqueue(&mut sched, prompt(len, len as usize), 20, false));
    drain(&mut sched, max_bytes);
    for rx in &rxs {
        assert_eq!(outcome(rx).map(|tokens| tokens.len()), Ok(20));
    }
}

/// Three rows that fit together at first and outgrow the slab while they
/// decode: rows are preempted and resumed, no two of them trade places
/// forever, and every one ends with the tokens it has when run alone.
#[test]
fn rows_that_outgrow_the_slab_are_preempted_and_finish() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut sched, max_bytes) = scheduler(&PLAIN);
    let rxs: Vec<_> = (0..3)
        .map(|i| enqueue(&mut sched, prompt(i, 24), 60, false))
        .collect();
    drain(&mut sched, max_bytes);
    for (i, rx) in rxs.iter().enumerate() {
        let tokens = outcome(rx).expect("a preempted row resumes");
        assert_eq!(tokens, alone(prompt(i as i32, 24), 60), "row {i}");
    }
}

/// A prompt the slab can never hold is rejected at once; a row that outgrows
/// the slab alone ends with an error; the others are served.
#[test]
fn a_request_that_can_never_fit_is_rejected_and_the_others_finish() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut sched, max_bytes) = scheduler(&PLAIN);
    let before = enqueue(&mut sched, prompt(0, 40), 10, false);
    let never = enqueue(&mut sched, prompt(1, FULL_ROWS * BLOCK + 1), 10, false);
    let grows = enqueue(&mut sched, prompt(2, 100), 60, false);
    let after = enqueue(&mut sched, prompt(3, 40), 10, false);
    drain(&mut sched, max_bytes);
    assert_eq!(outcome(&before).map(|t| t.len()), Ok(10));
    assert_eq!(outcome(&after).map(|t| t.len()), Ok(10));
    let err = outcome(&never).unwrap_err();
    assert!(err.contains("exceeds the KV cache budget"), "{err}");
    let err = outcome(&grows).unwrap_err();
    assert!(err.contains("KV cache budget"), "{err}");
}

/// With the prompt cache on, sliding layers pin the blocks behind their
/// window. Those and the cached prefixes give way before a request fails.
#[test]
fn cached_prefixes_and_window_history_give_way_to_requests() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut sched, max_bytes) = scheduler(&Setup {
        cache: true,
        sliding_rows: 7,
        ..PLAIN
    });
    for round in 0..3 {
        let rxs: Vec<_> = (0..3)
            .map(|i| enqueue(&mut sched, prompt(round * 3 + i, 90), 10, true))
            .collect();
        drain(&mut sched, max_bytes);
        for rx in &rxs {
            assert_eq!(outcome(rx).map(|tokens| tokens.len()), Ok(10));
        }
    }
}

/// Two queued requests pin different cached prefixes that fill the slab
/// together, and nothing is running that could free it. One gives its prefix
/// back instead of both waiting forever.
#[test]
fn queued_prefixes_that_fill_the_slab_do_not_wait_on_each_other() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut sched, max_bytes) = scheduler(&Setup {
        cache: true,
        ..PLAIN
    });
    let bases = [vec![1; 48], vec![2; 48]];
    for base in &bases {
        let rx = enqueue(&mut sched, base.clone(), 1, true);
        drain(&mut sched, max_bytes);
        outcome(&rx).expect("the first turn runs");
    }
    let rxs: Vec<_> = bases
        .iter()
        .map(|base| {
            let mut turn = base.clone();
            turn.extend(prompt(0, 50));
            enqueue(&mut sched, turn, 4, true)
        })
        .collect();
    let adopted = |s: &SequenceInfo| s.already_cached_tokens > 0;
    assert_eq!(sched.prefill_queue.iter().filter(|s| adopted(s)).count(), 2);
    drain(&mut sched, max_bytes);
    for rx in &rxs {
        assert_eq!(outcome(rx).map(|tokens| tokens.len()), Ok(4));
    }
}

/// A scheduler with MTP at `block_size` and a drafter that is always wrong. A
/// drafter lost on the way cannot be loaded again.
fn mtp_scheduler(setup: &Setup, block_size: u32) -> (BatchScheduler, u64) {
    let (sched, max_bytes) = scheduler(setup);
    let mut sched = sched.with_speculative_dispatch(crate::server::SpeculativeDispatch::Mtp {
        draft_model_path: "/nonexistent/mlxcel-4314/must-not-load-drafter".into(),
        block_size,
        block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
        user_requested_explicit_kind: true,
    });
    crate::models::speculative_exactness::seed_decision_for_test(
        crate::models::speculative_exactness::ProbeKey {
            family: crate::models::speculative_exactness::ProbeFamily::Gemma4,
            block_size,
            hidden_size: 4,
            num_hidden_layers: 4,
        },
        true,
    );
    force_mtp(&mut sched, block_size);
    let drafter = Box::new(WrongDrafter(Leaving::new(0, Vec::new())));
    sched.speculative_drafter_slot.restore_unused(drafter);
    (sched, max_bytes)
}

/// The length of the answer and whether MTP served it.
fn served(rx: &mpsc::Receiver<GenerateEvent>) -> Result<(usize, bool), String> {
    rx.try_iter()
        .find_map(|event| match event {
            GenerateEvent::Done(result) => Some(Ok((
                result.generated_token_ids.len(),
                result.speculative.is_some(),
            ))),
            GenerateEvent::Error(err) => Some(Err(err)),
            _ => None,
        })
        .expect("every request is answered")
}

/// Speculative sessions write the pool from inside their own prefill and
/// verify rounds. One that has room runs; one that outgrows the slab ends with
/// an error, as a tick-cooperative slice, or is not started, as a
/// run-to-completion burst; and a prompt beside it is served with the same
/// drafter.
#[test]
fn speculative_rounds_reserve_their_slab_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for slice in ["1", "0"] {
        let _env = TickSlice::set(slice);
        let (mut sched, max_bytes) = mtp_scheduler(&PLAIN, 29);
        let fits = enqueue(&mut sched, prompt(0, 40), 10, false);
        drain(&mut sched, max_bytes);
        assert_eq!(served(&fits), Ok((10, true)), "slice {slice}");

        let outgrows = enqueue(&mut sched, prompt(1, 60), 100, false);
        let beside = enqueue(&mut sched, prompt(2, 40), 10, false);
        drain(&mut sched, max_bytes);
        let err = served(&outgrows).unwrap_err();
        assert!(err.contains("KV cache budget"), "slice {slice}: {err}");
        assert_eq!(served(&beside).map(|(n, _)| n), Ok(10), "slice {slice}");
        assert!(sched.speculative_drafter_slot.drafter_ref().is_some());

        let after = enqueue(&mut sched, prompt(3, 40), 10, false);
        drain(&mut sched, max_bytes);
        assert_eq!(served(&after), Ok((10, true)), "slice {slice}");
    }
}

/// A verify round is wider than a decode step, so a sliding layer may hold
/// classic decode and not a session. Such a request decodes classic from the
/// start instead of failing partway.
#[test]
fn a_session_only_classic_decode_can_finish_is_not_started() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _env = TickSlice::set("1");
    let (mut sched, max_bytes) = mtp_scheduler(
        &Setup {
            sliding_rows: 5,
            ..PLAIN
        },
        29,
    );
    let rx = enqueue(&mut sched, prompt(0, 30), 40, false);
    drain(&mut sched, max_bytes);
    assert_eq!(served(&rx), Ok((40, false)));
}

/// Two sessions that outgrow the slab together would both be short of a row,
/// and neither can be preempted. The second request decodes classic instead,
/// and both finish.
#[test]
fn a_second_session_starts_only_if_both_can_finish() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _env = TickSlice::set("1");
    for (prompts, max_tokens, sessions) in [([40, 41], 30, 1), ([20, 21], 60, 1), ([10, 11], 30, 2)]
    {
        for block_size in [5, 13] {
            let (mut sched, max_bytes) = mtp_scheduler(&PLAIN, block_size);
            let rxs = [0, 1].map(|i| {
                let tokens = prompt(i as i32, prompts[i]);
                enqueue(&mut sched, tokens, max_tokens, false)
            });
            let mut most = 0;
            while tick(&mut sched, max_bytes) {
                most = most.max(sched.speculative_slice_jobs().count());
            }
            for rx in &rxs {
                let got = served(rx).map(|(n, _)| n);
                assert_eq!(got, Ok(max_tokens), "{prompts:?} block {block_size}");
            }
            assert_eq!(most, sessions, "{prompts:?} block {block_size}");
        }
    }
}

/// A round without room waits for the session that holds it to end, instead of
/// failing its request. Here the block budget is what runs short.
#[test]
fn a_short_round_waits_for_the_other_session() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _env = TickSlice::set("1");
    for (budget, prompts, tokens) in [
        (10, [14, 10], [40, 14]),
        (12, [10, 20], [40, 20]),
        (13, [30, 10], [30, 14]),
    ] {
        let (sched, max_bytes) = mtp_scheduler(&PLAIN, 5);
        let mut sched = sched.with_paged_block_budget(Some(budget));
        let rxs = [0, 1].map(|i| {
            let tokens_in = prompt(i as i32, prompts[i]);
            enqueue(&mut sched, tokens_in, tokens[i], false)
        });
        let mut waited = 0;
        while tick(&mut sched, max_bytes) {
            waited = waited.max(sched.speculative_short_rounds);
        }
        for (rx, tokens) in rxs.iter().zip(tokens) {
            assert_eq!(served(rx), Ok((tokens, true)), "budget {budget}");
        }
        assert!(waited > 0, "budget {budget}: no round was short");
    }
}

/// An MTP session that cannot fit beside what is running evicts nothing
/// before it goes to classic decode.
#[test]
fn a_session_that_cannot_start_keeps_the_prompt_cache() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _env = TickSlice::set("1");
    let (mut sched, max_bytes) = mtp_scheduler(
        &Setup {
            cache: true,
            ..PLAIN
        },
        29,
    );
    for i in 0..2 {
        let rx = enqueue(&mut sched, vec![i + 1; 33], 1, true);
        drain(&mut sched, max_bytes);
        outcome(&rx).expect("the prefix is cached");
    }
    let entries = sched.prompt_cache.as_ref().map(|store| store.len());
    assert!(entries >= Some(2), "{entries:?}");
    let _rx = enqueue(&mut sched, prompt(0, 100), 4, false);
    let long = sched.prefill_queue.dequeue().unwrap();
    // 100 + 30 positions take nine rows of eight.
    assert!(!sched.speculative_start_fits(&long, 30, false));
    let kept = sched.prompt_cache.as_ref().map(|store| store.len());
    assert_eq!(kept, entries);
    // One it can make room for still evicts.
    let _rx = enqueue(&mut sched, prompt(0, 80), 4, false);
    let short = sched.prefill_queue.dequeue().unwrap();
    assert!(sched.speculative_start_fits(&short, 30, false));
    let kept = sched.prompt_cache.as_ref().map(|store| store.len());
    assert!(kept < entries, "{kept:?}");
}

/// Reclaim may release the blocks an append would have released itself. The
/// append then needs as many more rows, and the answer must say so.
#[test]
fn a_reservation_is_checked_against_the_need_after_reclaim() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut sched, _) = scheduler(&Setup {
        sliding_rows: 7,
        ..PLAIN
    });
    let ids = [0, 1].map(|_| sched.allocate_sequence_state().unwrap());
    let pool = sched.engine.pool_mut();
    let layers = pool.get_paged_state(ids[0]).unwrap().layers.len();
    let sliding: Vec<bool> = (0..layers)
        .map(|layer| {
            let state = pool.get_paged_state(ids[0]).unwrap();
            state.layers[layer].window.is_some()
        })
        .collect();
    // One row holds two pieces, the other one block of each sliding layer.
    for (layer, sliding) in sliding.into_iter().enumerate() {
        pool.append_paged_tokens(ids[0], layer, 64).unwrap();
        if sliding {
            pool.append_paged_tokens(ids[1], layer, BLOCK).unwrap();
        }
    }
    let need = sched.blocks_to_append(ids[0], 64);
    assert!(!sched.rows_fit(&need), "reclaim has to run");
    let reserved = sched.reserve_prefill_chunk_blocks(ids[0], 64);
    let need = sched.blocks_to_append(ids[0], 64);
    assert_eq!(reserved, sched.rows_fit(&need));
    assert!(!reserved);
}

/// A running row that is preempted while the queue is full goes back to it:
/// its client is already being served.
#[test]
fn a_preempted_row_returns_to_a_full_queue() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut sched, max_bytes) = scheduler(&PLAIN);
    let mut rxs: Vec<_> = (0..3)
        .map(|i| enqueue(&mut sched, prompt(i, 24), 60, false))
        .collect();
    while sched.active_batch.len() < 3 {
        assert!(tick(&mut sched, max_bytes));
    }
    sched.prefill_queue = PrefillQueue::with_capacity(1);
    rxs.push(enqueue(&mut sched, prompt(3, 60), 10, false));
    assert_eq!(sched.prefill_queue.len(), 1);
    drain(&mut sched, max_bytes);
    for (i, rx) in rxs.iter().enumerate() {
        let tokens = if i < 3 { 60 } else { 10 };
        assert_eq!(outcome(rx).map(|t| t.len()), Ok(tokens), "row {i}");
    }
}

/// With nothing in flight, a request without room fails unless a queued one
/// gives a prefix back. A cached prefix that turns out not to be droppable
/// must not keep it in the queue forever.
#[test]
fn a_request_whose_prefix_cannot_be_dropped_does_not_wait_forever() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (sched, max_bytes) = scheduler(&PLAIN);
    let mut sched = sched.with_paged_block_budget(Some(40));
    let holder = sched.allocate_sequence_state().unwrap();
    let pool = sched.engine.pool_mut();
    for layer in 0..4 {
        pool.append_paged_tokens(holder, layer, 100).unwrap();
    }
    let rx = enqueue(&mut sched, prompt(0, 60), 4, false);
    let mut seq = sched.prefill_queue.dequeue().unwrap();
    seq.already_cached_tokens = BLOCK;
    // Without paged state there is no adoption to drop.
    sched.release_sequence_caches(seq.seq_id);
    sched.prefill_queue.enqueue(seq).unwrap();
    drain(&mut sched, max_bytes);
    let err = outcome(&rx).unwrap_err();
    assert!(err.contains("KV cache budget"), "{err}");
}

/// A cold request waits for a queued one ahead of it whose cached prefix holds
/// the slab and cannot be dropped, as a multimodal one's cannot.
#[test]
fn a_cold_request_waits_for_a_queued_prefix_it_cannot_take() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (mut sched, max_bytes) = scheduler(&Setup {
        cache: true,
        ..PLAIN
    });
    let base = vec![1; 65];
    let rx = enqueue(&mut sched, base.clone(), 1, true);
    drain(&mut sched, max_bytes);
    outcome(&rx).expect("the first turn runs");

    let cold = enqueue(&mut sched, prompt(0, 100), 4, false);
    let cold_id = sched.prefill_queue.iter().next().unwrap().seq_id;
    let warm = enqueue(&mut sched, [base, prompt(0, 10)].concat(), 4, true);
    let warm_id = sched.prefill_queue.iter().last().unwrap().seq_id;
    let queued = sched.prefill_queue.get_mut(warm_id).unwrap();
    assert!(queued.already_cached_tokens > 0);
    queued.audio = vec![Vec::new()];

    let seq = sched.prefill_queue.remove(cold_id).unwrap();
    assert!(sched.admit_paged_prefill(seq).is_none());
    assert!(cold.try_recv().is_err(), "no answer yet");
    // The fixture has no audio path to run the marked request through.
    sched.prefill_queue.get_mut(warm_id).unwrap().audio.clear();
    drain(&mut sched, max_bytes);
    for rx in [&cold, &warm] {
        assert_eq!(outcome(rx).map(|tokens| tokens.len()), Ok(4));
    }
}

/// Admission leaves a session the slab rows of its next round, as it leaves a
/// decoding row its next block.
#[test]
fn admission_leaves_a_session_its_next_round() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _env = TickSlice::set("1");
    let (mut sched, max_bytes) = mtp_scheduler(&PLAIN, 29);
    let rx = enqueue(&mut sched, prompt(0, 20), 40, false);
    while sched.speculative_slice_jobs().next().is_none() {
        assert!(tick(&mut sched, max_bytes));
    }
    let job = sched.speculative_slice_jobs().next().unwrap();
    let round = sched.blocks_to_append(job.seq.seq_id, 30);
    assert!(round.needs_rows());
    assert_eq!(
        sched.paged_admission_reserve().rows_only(),
        round.rows_only()
    );
    drain(&mut sched, max_bytes);
    assert_eq!(served(&rx), Ok((40, true)));
}
