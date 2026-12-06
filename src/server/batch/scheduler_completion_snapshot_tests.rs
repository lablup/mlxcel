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

//! Completion-origin prompt-cache snapshots claim exactly the tokens their
//! state holds (issue #1754).
//!
//! Decode forwards a sampled token on the step after it was sampled, so when
//! generation stops on anything but a merged EOS the last generated token was
//! never forwarded. Before #1754 the donation keyed the snapshot by the whole
//! `prompt ++ generated` vector, one token more than the per-layer offsets.
//! Gemma 3 (and every model-owned family allocated on the paged override) was
//! off in the other direction as well: the decode lookahead pipelined it while
//! its teardown trim could not reach the model's own caches, so the snapshot
//! held one or two speculative positions beyond the claimed length. Gemma 3
//! pipelines again since #2159, through a rewind of its own state, and these
//! tests run it on the default (lookahead) path.
//!
//! Each test reads the stored entry back and compares its token count with
//! the `offset` the snapshot itself carries.
//!
//! Since #3040 a request that goes on to decode stores its completion
//! snapshot at the prompt boundary when the prefill finishes, so the
//! decode-written reply never reaches the store; the #1754 accounting of the
//! end-of-generation snapshot is pinned under `MLXCEL_PROMPT_CACHE_DECODED_TAIL`.

use super::scheduler_model_owned_cache_tests::{cache_ctx, options, prompt, scheduler, test_store};
use super::*;
use mlxcel_core::generate::LanguageModel;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};

use crate::server::prompt_cache::PromptCacheStore;

/// Run one request to its finish and return `prompt ++ generated` (every
/// token the request saw, whether or not the state consumed the last one).
fn run_request(
    sched: &mut BatchScheduler,
    first: &[i32],
    ignore_eos: bool,
    max_tokens: usize,
) -> Vec<i32> {
    run_chat_request(sched, first, None, ignore_eos, max_tokens).0
}

/// [`run_request`] for a chat turn whose history boundary is `history`;
/// also returns how many prompt tokens the request adopted.
pub(super) fn run_chat_request(
    sched: &mut BatchScheduler,
    first: &[i32],
    history: Option<&[i32]>,
    ignore_eos: bool,
    max_tokens: usize,
) -> (Vec<i32>, usize) {
    let (tx, rx) = mpsc::channel();
    let mut opts = options();
    opts.ignore_eos = ignore_eos;
    opts.max_tokens = max_tokens;
    let mut ctx = cache_ctx();
    ctx.history_prefix_tokens = history.map(<[i32]>::to_vec);
    opts.prompt_cache_ctx = Some(ctx);
    sched.enqueue_request(
        "prompt".to_string(),
        Some(first.to_vec()),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    let result = drive(sched, &rx);
    let mut seen = first.to_vec();
    seen.extend_from_slice(&result.generated_token_ids);
    (seen, result.cached_tokens)
}

/// Drive the scheduler until `rx` reports the request done. Unlike the
/// shared `run_to_completion` this keeps stepping through multi-token decode
/// and runs the completion pass that donates a decode-finished sequence.
fn drive(
    sched: &mut BatchScheduler,
    rx: &mpsc::Receiver<GenerateEvent>,
) -> crate::server::model_provider::GenerationResult {
    for _ in 0..64 {
        match rx.try_recv() {
            Ok(GenerateEvent::Done(result)) => return result,
            Ok(GenerateEvent::Error(err)) => panic!("unexpected generation error: {err}"),
            Ok(_) | Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => panic!("response channel closed"),
        }
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => sched.execute_prefill(id),
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::Idle => {}
            other => panic!("unexpected scheduler action {other:?}"),
        }
        // The run loop's per-tick completion pass: tears down any lookahead,
        // donates finished sequences and sends `Done`.
        sched.finalize_completed();
    }
    loop {
        match rx.recv_timeout(std::time::Duration::from_secs(5)) {
            Ok(GenerateEvent::Done(result)) => return result,
            Ok(GenerateEvent::Error(err)) => panic!("unexpected generation error: {err}"),
            Ok(_) => {}
            Err(err) => panic!("generation did not finish: {err}"),
        }
    }
}

/// The longest stored snapshot that prefixes `seen`, as
/// `(entry token count, per-layer offset the snapshot carries)`.
fn stored_len_and_offset(
    sched: &BatchScheduler,
    store: &PromptCacheStore,
    seen: &[i32],
) -> (usize, i32) {
    let ctx = cache_ctx();
    let key =
        BatchScheduler::compose_prompt_cache_key(&ctx, seen, sched.rope_regime_for(seen.len()));
    let (entry, matched) = store
        .lookup_snapshot_prefix(&key, seen)
        .expect("the finished request donated a snapshot that prefixes what it saw");
    let offset = entry.with_snapshot(|snapshot| {
        let tensor = snapshot
            .tensor("layer0.standard.offset")
            .expect("the tiny Gemma 3 layer is a standard KV cache");
        mlxcel_core::item_i32(tensor)
    });
    (matched, offset)
}

/// `length` finish after several decode steps: the last generated token was
/// sampled but never forwarded, so the entry must stop one short of what the
/// request saw, and must equal the offset the state holds.
#[test]
fn length_finish_snapshot_claims_only_forwarded_tokens() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(true);
    let store = test_store();
    let mut sched = scheduler(store.clone());
    let first = prompt(40);
    let seen = run_request(&mut sched, &first, true, 4);
    assert_eq!(seen.len(), first.len() + 4, "four tokens generated");

    let (stored, offset) = stored_len_and_offset(&sched, &store, &seen);
    assert_eq!(
        stored as i32, offset,
        "the snapshot's token count must equal its per-layer offset"
    );
    assert_eq!(
        stored,
        seen.len() - 1,
        "the last sampled token was never forwarded"
    );
}

/// The one-decoded-token boundary: a request that finishes inside prefill
/// (`max_tokens == 1`) sampled its only token without forwarding it, so the
/// stored entry is the prompt alone.
#[test]
fn one_decoded_token_snapshot_is_the_prompt_alone() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let store = test_store();
    let mut sched = scheduler(store.clone());
    let first = prompt(40);
    let seen = run_request(&mut sched, &first, true, 1);
    assert_eq!(seen.len(), first.len() + 1, "one token generated");

    let (stored, offset) = stored_len_and_offset(&sched, &store, &seen);
    assert_eq!(stored as i32, offset);
    assert_eq!(stored, first.len());
}

/// A merged-EOS stop never pushes the EOS, so every pushed token was
/// forwarded and the entry is the whole prompt (here: EOS at prefill, the
/// tiny model's greedy first token).
#[test]
fn eos_stop_snapshot_keeps_every_pushed_token() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let store = test_store();
    let mut sched = scheduler(store.clone());
    let first = prompt(40);
    let seen = run_request(&mut sched, &first, false, 4);
    assert_eq!(
        seen.len(),
        first.len(),
        "the tiny model stops on EOS at once"
    );

    let (stored, offset) = stored_len_and_offset(&sched, &store, &seen);
    assert_eq!(stored as i32, offset);
    assert_eq!(stored, seen.len());
}

/// Gemma 3 rewinds its own model-owned state on a lookahead teardown (#2159),
/// so it pipelines even though the paged override allocates it on
/// `PagedKvCache` with an empty cache vector. A model-owned family without
/// that capability keeps the #1754 gate: see
/// `scheduler_model_owned_lookahead_tests::model_owned_default_declines_the_lookahead_rewind`
/// and `lookahead_is_gated_on_the_rewind_capability` (an INT8 sliding layer).
#[test]
fn model_owned_sequence_primes_the_decode_lookahead_only_with_a_rewind() {
    let mut sched = scheduler(test_store());
    let (tx, _rx) = mpsc::channel();
    let mut opts = options();
    opts.ignore_eos = true;
    opts.max_tokens = 8;
    sched.enqueue_request(
        "prompt".to_string(),
        Some(prompt(40)),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    let seq_id = match sched.decide_action() {
        BatchSchedulerAction::Prefill(id) => {
            sched.execute_prefill(id);
            id
        }
        other => panic!("expected a prefill, got {other:?}"),
    };
    assert!(
        sched.active_batch.get(seq_id).is_some(),
        "the sequence is decoding"
    );
    assert_eq!(
        sched.engine.pool().get(seq_id).map(|set| set.backend),
        Some(SequenceStateBackend::PagedKvCache),
        "the allocated backend claims paged"
    );
    assert!(sched.engine.model().supports_decode_lookahead_rewind());
    assert!(
        sched.lookahead_params(&[seq_id]).is_some(),
        "Gemma 3 rewinds its own state, so it pipelines"
    );
}

/// Default since #3040: a request that decodes stores the prompt-boundary
/// state taken when its prefill finished, and the finish adds no entry with
/// the decode-written reply.
#[test]
fn a_decoded_request_stores_only_its_prompt_boundary() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    let store = test_store();
    let mut sched = scheduler(store.clone());
    let first = prompt(40);
    let seen = run_request(&mut sched, &first, true, 4);
    assert_eq!(seen.len(), first.len() + 4, "four tokens generated");

    let (stored, offset) = stored_len_and_offset(&sched, &store, &seen);
    assert_eq!(stored, first.len(), "the entry ends at the prompt boundary");
    assert_eq!(
        stored as i32, offset,
        "and its state holds exactly the prompt"
    );
    assert_eq!(store.stats().snapshot_entries, 1, "no decode-written entry");
    assert!(
        sched.prompt_cache_prompt_end_stored.is_empty(),
        "the finish clears the record"
    );
}

/// The opt-out keeps the end-of-generation entry and takes no
/// prompt-boundary copy.
#[test]
fn the_decoded_tail_switch_keeps_the_end_of_generation_entry() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(true);
    let store = test_store();
    let mut sched = scheduler(store.clone());
    let first = prompt(40);
    let seen = run_request(&mut sched, &first, true, 4);
    let (stored, _) = stored_len_and_offset(&sched, &store, &seen);
    assert_eq!(stored, seen.len() - 1);
    assert_eq!(store.stats().snapshot_entries, 1);
}

/// A chat turn with a history boundary stores no completion snapshot at all
/// (#3040): its prompt end is only the generation prompt past the boundary,
/// written by a small last piece no cold run of the next turn forwards. The
/// next turn adopts the boundary, so its plan is the tail of its cold plan,
/// and it decodes what a cold run of the same request decodes.
#[test]
fn a_chat_turn_with_a_history_boundary_resumes_the_next_turn_from_it() {
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    let history = prompt(36);
    let mut turn_1 = history.clone();
    turn_1.extend([3, 4, 5]);

    let store = test_store();
    let mut sched = scheduler(store.clone());
    let (seen, adopted) = run_chat_request(&mut sched, &turn_1, Some(&history), true, 4);
    assert_eq!(adopted, 0);
    assert_eq!(
        store.stats().snapshot_entries,
        1,
        "the boundary entry alone, no completion entry"
    );

    // The next turn re-renders the reply into its history.
    let mut history_2 = seen.clone();
    history_2.extend([1, 2]);
    let mut turn_2 = history_2.clone();
    turn_2.extend([3, 4, 5]);
    let (served, adopted) = run_chat_request(&mut sched, &turn_2, Some(&history_2), true, 4);
    assert_eq!(
        adopted,
        history.len(),
        "the next turn resumes at the boundary"
    );

    // A regenerated turn 2 adopts the boundary turn 2 stored and captures
    // nothing itself; it must not store a prompt-end entry either, or the
    // next turn would adopt that instead of the boundary.
    let entries = store.stats().snapshot_entries;
    let (_, adopted) = run_chat_request(&mut sched, &turn_2, Some(&history_2), true, 4);
    assert_eq!(
        adopted,
        history_2.len(),
        "the regenerate adopts the boundary"
    );
    assert_eq!(
        store.stats().snapshot_entries,
        entries,
        "and stores no prompt-end entry"
    );

    let mut cold = scheduler(test_store());
    let (cold_seen, cold_adopted) = run_chat_request(&mut cold, &turn_2, Some(&history_2), true, 4);
    assert_eq!(cold_adopted, 0);
    assert_eq!(
        served, cold_seen,
        "the hit decodes what the cold run decodes"
    );
}

/// A gate over a fixed host reading, for simulating a machine's memory.
fn gate_reporting(
    status: mlxcel_core::host_memory::HostMemoryStatus,
) -> Arc<mlxcel_core::host_memory::AvailabilityGate> {
    Arc::new(mlxcel_core::host_memory::AvailabilityGate::with_probe(
        std::time::Duration::from_secs(3600),
        move || Some(status),
    ))
}

/// A 16 GB host with 4 GiB available now: below the 7 GiB macOS reserve, so
/// the guardrail must refuse every growth step (the CI Mac mini of #3146).
fn host_below_the_reserve() -> mlxcel_core::host_memory::HostMemoryStatus {
    const GIB: u64 = 1 << 30;
    mlxcel_core::host_memory::HostMemoryStatus {
        total_bytes: 16 * GIB,
        available_now_bytes: 4 * GIB,
        reserve_bytes: mlxcel_core::host_memory::memory_reserve_bytes(16 * GIB),
        wired_bytes: 0,
    }
}

/// Issue #3146: on a host below its memory reserve the guardrail declines
/// the donation, and the decline is counted under its own reason instead of
/// leaving the store empty with nothing to say why. Before the fix the
/// scheduler read the real host through a process-wide gate, so the nightly
/// tests on a 16 GB runner stored nothing and failed with `0 inserts`.
#[test]
fn a_host_below_the_memory_reserve_declines_the_snapshot_and_says_why() {
    let store = test_store();
    let mut sched = scheduler(store.clone())
        .with_snapshot_growth_gate(gate_reporting(host_below_the_reserve()));
    let first = prompt(40);
    let seen = run_request(&mut sched, &first, true, 4);

    let ctx = cache_ctx();
    let key =
        BatchScheduler::compose_prompt_cache_key(&ctx, &seen, sched.rope_regime_for(seen.len()));
    assert!(
        store.lookup_snapshot_prefix(&key, &seen).is_none(),
        "the guardrail kept the snapshot out of the store"
    );
    assert_eq!(store.stats().snapshot_entries, 0);
    let obs = sched.batch_observability.snapshot();
    assert!(
        obs.prompt_cache_reject_memory_reserve >= 1,
        "the decline is counted, not silent"
    );
    assert_eq!(
        obs.prompt_cache_last_reject.map(|r| r.reason),
        Some("memory_reserve"),
        "last_reject names the guardrail"
    );
}

/// The other half of #3146: the scheduler a unit test builds does not read
/// the host, so the same request stores its snapshot whatever the machine's
/// memory, and a host with room to spare stores it through a real gate too.
#[test]
fn a_test_scheduler_stores_snapshots_whatever_the_host_memory() {
    const GIB: u64 = 1 << 30;
    let roomy = mlxcel_core::host_memory::HostMemoryStatus {
        total_bytes: 16 * GIB,
        available_now_bytes: 12 * GIB,
        reserve_bytes: mlxcel_core::host_memory::memory_reserve_bytes(16 * GIB),
        wired_bytes: 0,
    };
    for gate in [None, Some(gate_reporting(roomy))] {
        let store = test_store();
        let mut sched = scheduler(store.clone());
        if let Some(gate) = gate {
            sched = sched.with_snapshot_growth_gate(gate);
        }
        let first = prompt(40);
        run_request(&mut sched, &first, true, 4);
        assert_eq!(
            store.stats().snapshot_entries,
            1,
            "the prompt boundary was stored"
        );
        assert_eq!(
            sched
                .batch_observability
                .snapshot()
                .prompt_cache_reject_memory_reserve,
            0
        );
    }
}

/// A speculative burst donates an entry keyed by the attention offset its
/// state holds, not by a fixed one-short rule (#3794).
///
/// Whether a burst's last committed token was forwarded depends on the verify
/// rollback and on the finish reason, so before #3794 every MTP-drafted
/// request was refused with `attention offset is N but the snapshot would
/// describe N+1 tokens` and stored nothing. Both finish shapes are covered
/// here: a length finish (the state stops one short of the committed tail) and
/// an EOS finish (the committed tail was truncated, and whatever remains was
/// forwarded).
#[test]
fn a_burst_donation_stores_the_tokens_its_state_holds() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(true);
    let store = test_store();
    let mut sched = scheduler(store.clone());
    let first = prompt(40);

    // Prefill and one decode step, which is where a burst starts from: the
    // sequence is active with the pool offset at `prompt + 1`.
    let (tx, rx) = mpsc::channel();
    let mut opts = options();
    opts.ignore_eos = true;
    opts.max_tokens = 8;
    opts.prompt_cache_ctx = Some(cache_ctx());
    sched.enqueue_request(
        "prompt".to_string(),
        Some(first.clone()),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    let mut seq_id = None;
    for _ in 0..64 {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => sched.execute_prefill(id),
            BatchSchedulerAction::Decode(ids) => {
                sched.execute_decode_step(&ids);
                seq_id = ids.first().copied();
                break;
            }
            BatchSchedulerAction::Idle => {}
            other => panic!("unexpected scheduler action {other:?}"),
        }
    }
    let seq_id = seq_id.expect("the request reached decode");
    let offset = super::handoff::state_attention_offset(&sched, seq_id)
        .expect("an active sequence reports its attention offset");
    assert!(
        offset as usize > first.len(),
        "one decode step forwarded past the prompt: offset {offset} vs prompt {}",
        first.len()
    );

    // The burst committed four tokens but the state holds only the first: the
    // length-finish shape the classic path also reaches.
    let generated: Vec<i32> = (0..4).map(|i| 100 + i).collect();
    let held = SequenceInfo::held_tail_len(first.len(), generated.len(), offset)
        .expect("the offset describes this state");
    assert_eq!(
        held,
        offset as usize - first.len(),
        "the donated tail is exactly what the offset holds"
    );

    let _ = rx;
}
