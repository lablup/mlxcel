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
        // A failed session drops its drafter, and there is none to load.
        if matches!(
            sched.speculative_dispatch,
            crate::server::SpeculativeDispatch::Mtp { .. }
        ) && sched.speculative_drafter_slot.drafter_ref().is_none()
        {
            let drafter = Box::new(WrongDrafter(Leaving::new(0, Vec::new())));
            sched.speculative_drafter_slot.restore_unused(drafter);
        }
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.discard_lookahead();
                sched.execute_prefill_action(id);
            }
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::SpeculativeRound => sched.execute_speculative_slice_round(),
            BatchSchedulerAction::Idle => return,
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
        let stats = sched.engine.pool().paged_stats().unwrap_or_default();
        assert!(stats.bytes_reserved as u64 <= max_bytes, "{stats:?}");
    }
    panic!("the scheduler never went idle");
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

/// Speculative sessions write the pool from inside their own prefill and
/// verify rounds. One that has room runs; one that outgrows the slab ends with
/// an error, as a tick-cooperative slice and as a run-to-completion burst; and
/// a prompt decoded beside it is served.
#[test]
fn speculative_rounds_reserve_their_slab_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let block_size = 29;
    for slice in ["1", "0"] {
        let _env = TickSlice::set(slice);
        let (sched, max_bytes) = scheduler(&PLAIN);
        let mut sched = sched.with_speculative_dispatch(crate::server::SpeculativeDispatch::Mtp {
            draft_model_path: "/nonexistent/mlxcel-4314/must-not-load-drafter".into(),
            block_size,
            block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
            user_requested_explicit_kind: true,
        });
        crate::models::speculative_exactness::seed_decision_for_test(
            crate::models::speculative_exactness::ProbeKey {
                block_size,
                hidden_size: 4,
                num_hidden_layers: 4,
            },
            true,
        );
        force_mtp(&mut sched, block_size);

        let fits = enqueue(&mut sched, prompt(0, 40), 10, false);
        drain(&mut sched, max_bytes);
        let done = fits.try_iter().find_map(|event| match event {
            GenerateEvent::Done(result) => Some(result),
            _ => None,
        });
        let done = done.expect("the session fits");
        assert_eq!(done.generated_token_ids.len(), 10, "slice {slice}");
        assert!(done.speculative.is_some(), "slice {slice}: MTP served it");

        let outgrows = enqueue(&mut sched, prompt(1, 60), 100, false);
        let beside = enqueue(&mut sched, prompt(2, 40), 10, false);
        drain(&mut sched, max_bytes);
        let err = outcome(&outgrows).unwrap_err();
        assert!(err.contains("KV cache budget"), "slice {slice}: {err}");
        assert_eq!(outcome(&beside).map(|t| t.len()), Ok(10), "slice {slice}");
    }
}
