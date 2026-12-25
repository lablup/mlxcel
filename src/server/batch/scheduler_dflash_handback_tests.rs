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

//! The Qwen4-35B-A3B DFlash burst over scheduler-owned layer state (issue
//! #4421), on the tiny `qwen4_exp` fixture behind a scheduler.
//!
//! Three things are held to a scheduler with no drafter serving the same
//! requests, token for token:
//!
//! - the classic run a burst hands back is decoded by the scheduler's own
//!   decode tick, and the request finishes there;
//! - a chat turn that adopts a prompt-cache prefix drafts from it, whether a
//!   classic request or an earlier burst stored the prefix;
//! - a request that arrives while a burst is parked on a row of the decode
//!   batch decodes beside it.
//!
//! The tests drive the scheduler through its public tick only and read
//! counters every build has, so they also compile against the burst that
//! kept caches of its own, where the first two fail: it ran every classic
//! step inside the round loop, stored no snapshot, and declined an adopted
//! prefix to classic decode.
//!
//! Off Metal only: a Metal worker keeps the burst-owned caches. The verify
//! widths are gated by the fixture's own block-versus-chain probe; a host
//! that declines one skips the test, as production declines the burst.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use mlxcel_core::MlxArray;
use mlxcel_core::drafter::{Drafter, DrafterError, DrafterKind, SharedKv};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};

use super::scheduler_burst_cancel_tests::{result, tick};
use super::scheduler_dflash_routing_tests::scheduler_over;
use super::scheduler_model_owned_cache_tests::{cache_ctx, options, prompt};
use super::*;
use crate::models::qwen4_exp::parity_tests::{fixture, tiny_model};
use crate::server::batch::speculative_burst_tests::text_only_qwen4;
use crate::server::model_provider::{GenerateEvent, GenerationResult};
use crate::server::prompt_cache::{PromptCacheConfig, PromptCacheStore};

/// The tap layers the scripted drafter asks the target to capture.
const TAPS: [usize; 2] = [1, 2];
/// Where every chat prompt of these tests ends its history.
const HISTORY: usize = 10;

/// A DFlash2-family drafter for the tiny fixture. It proposes the tokens
/// after the bonus in `reference` when it has one (the first place the bonus
/// occurs at or after the last one it answered), and `wrong` otherwise.
struct ScriptedDrafter {
    calls: Arc<AtomicUsize>,
    reference: Option<Vec<i32>>,
    cursor: usize,
    wrong: i32,
}

impl Drafter for ScriptedDrafter {
    fn bind(&mut self, _: &dyn LanguageModel) -> Result<(), DrafterError> {
        Ok(())
    }
    fn reset(&mut self, _: &dyn LanguageModel) -> Result<(), DrafterError> {
        self.cursor = 0;
        Ok(())
    }
    fn set_shared_kv(
        &mut self,
        _: SharedKv<'_>,
        _: usize,
        _: usize,
        _: usize,
    ) -> Result<(), DrafterError> {
        Ok(())
    }
    fn dflash_target_layer_ids(&self) -> Option<&[usize]> {
        Some(&TAPS)
    }
    fn is_mixed_hidden_dflash2(&self) -> bool {
        true
    }
    fn prefer_requested_block_size(&self) -> bool {
        true
    }
    fn draft_block(
        &mut self,
        bonus: i32,
        hidden: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        assert!(hidden.is_some(), "a draft reads captured tap rows");
        self.calls.fetch_add(1, Ordering::Relaxed);
        let mut draft = vec![self.wrong; width - 1];
        if let Some(reference) = &self.reference
            && let Some(at) = reference[self.cursor..].iter().position(|&t| t == bonus)
        {
            self.cursor += at;
            for (slot, &token) in draft.iter_mut().zip(&reference[self.cursor + 1..]) {
                *slot = token;
            }
        }
        Ok(draft)
    }
    fn sanitize(&mut self, _: &mut mlxcel_core::weights::WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }
}

fn dflash(block_size: u32) -> crate::server::SpeculativeDispatch {
    crate::server::SpeculativeDispatch::DFlash {
        draft_model_path: "/nonexistent/mlxcel-4421/must-not-load-drafter".into(),
        block_size,
        block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
        user_requested_explicit_kind: true,
    }
}

fn store() -> Arc<PromptCacheStore> {
    // Large enough for this model's snapshots.
    Arc::new(PromptCacheStore::with_config(PromptCacheConfig::new(
        true,
        1 << 28,
        32,
        Duration::from_secs(600),
        4,
    )))
}

fn scheduler(
    dispatch: Option<crate::server::SpeculativeDispatch>,
    store: &Arc<PromptCacheStore>,
) -> BatchScheduler {
    scheduler_over(text_only_qwen4(tiny_model(&fixture("model"))), dispatch)
        .with_prompt_cache(Some(store.clone()))
        .with_prefill_chunk_policy(mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(
            Some(5),
        ))
}

/// Whether this host runs the pooled burst at `block_size`: off Metal, with
/// the fixture's own exactness probe passing. Says why when it does not.
fn host_runs(block_size: usize) -> bool {
    if mlxcel_core::metal_is_available() {
        eprintln!("skipped: a Metal worker keeps the burst-owned caches");
        return false;
    }
    if !tiny_model(&fixture("model")).mtp_exactness_allows(block_size) {
        eprintln!("skipped: the exactness probe declines width {block_size} on this host");
        return false;
    }
    true
}

fn install(
    sched: &mut BatchScheduler,
    reference: Option<Vec<i32>>,
    wrong: i32,
) -> Arc<AtomicUsize> {
    let calls = Arc::new(AtomicUsize::new(0));
    sched
        .speculative_drafter_slot
        .restore_unused(Box::new(ScriptedDrafter {
            calls: calls.clone(),
            reference,
            cursor: 0,
            wrong,
        }));
    calls
}

/// A token of the fixture's vocabulary that `tokens` does not contain.
fn absent_from(tokens: &[i32]) -> i32 {
    (0..).find(|t| !tokens.contains(t)).expect("a free token")
}

fn enqueue(
    sched: &mut BatchScheduler,
    tokens: &[i32],
    max_tokens: usize,
    sampling: SamplingConfig,
) -> mpsc::Receiver<GenerateEvent> {
    let (tx, rx) = mpsc::channel();
    let mut opts = options();
    opts.ignore_eos = true;
    opts.max_tokens = max_tokens;
    opts.sampling = sampling;
    let mut ctx = cache_ctx();
    ctx.history_prefix_tokens = Some(tokens[..HISTORY].to_vec());
    opts.prompt_cache_ctx = Some(ctx);
    sched.enqueue_request(
        "prompt".to_string(),
        Some(tokens.to_vec()),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
        true,
    );
    rx
}

fn drain(sched: &mut BatchScheduler) {
    for _ in 0..400 {
        // A prompt prefilled a chunk per tick is in neither the queue nor the
        // batch between its chunks.
        if sched.prefill_queue.is_empty()
            && sched.active_batch.is_empty()
            && sched.chunked_prefill_seq.is_none()
        {
            return;
        }
        tick(sched);
    }
    panic!("the scheduler did not finish its requests");
}

fn decode_steps(sched: &BatchScheduler) -> u64 {
    sched
        .batch_observability
        .decode_steps_processed
        .load(Ordering::Relaxed)
}

/// One greedy chat request, run to its end.
fn chat(sched: &mut BatchScheduler, tokens: &[i32], max_tokens: usize) -> GenerationResult {
    let rx = enqueue(sched, tokens, max_tokens, SamplingConfig::greedy());
    drain(sched);
    result(&rx)
}

/// Sets `MLXCEL_DFLASH_ADAPTIVE_WIDTH=0` while it lives: every round keeps
/// the requested width, so where the burst takes its classic steps does not
/// depend on measured times.
struct FixedWidth(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl FixedWidth {
    fn set() -> Self {
        let lock = crate::test_support::env_lock::env_lock();
        // SAFETY: the crate-wide env lock is held until the variable is
        // removed again.
        unsafe { mlxcel_core::native_env::set_native_var("MLXCEL_DFLASH_ADAPTIVE_WIDTH", "0") };
        Self(lock)
    }
}

impl Drop for FixedWidth {
    fn drop(&mut self) {
        // SAFETY: as in `set`; the lock is released after this.
        unsafe { mlxcel_core::native_env::remove_native_var("MLXCEL_DFLASH_ADAPTIVE_WIDTH") };
    }
}

/// The budget narrows the last block of a burst to a width the gate never
/// probed, so the rest of the request is classic steps. The burst hands them
/// to the scheduler: the decode tick runs one step per remaining token, the
/// request finishes in the decode batch with classic decode's tokens and the
/// burst's drafter counters, and the drafter is back in its slot.
#[test]
fn the_classic_tail_of_a_burst_decodes_in_the_scheduler_batch() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let block = 7usize;
    if !host_runs(block) {
        return;
    }
    let _fixed = FixedWidth::set();
    let turn = prompt(16);
    let max_tokens = 20;
    let expected = chat(&mut scheduler(None, &store()), &turn, max_tokens);
    assert_eq!(expected.generated_token_ids.len(), max_tokens);

    let mut sched = scheduler(Some(dflash(block as u32)), &store());
    // Never right, so each round emits one token: fourteen rounds leave five
    // tokens, whose block of six rows the gate did not probe.
    let calls = install(&mut sched, None, absent_from(&expected.generated_token_ids));
    let before = decode_steps(&sched);
    let rx = enqueue(&mut sched, &turn, max_tokens, SamplingConfig::greedy());
    tick(&mut sched);
    let rounds = calls.load(Ordering::Relaxed);
    assert_eq!(
        rounds,
        max_tokens - block + 1,
        "drafted rounds before the tail"
    );
    assert_eq!(
        sched.active_batch.len(),
        1,
        "the burst hands its sequence to the decode batch"
    );
    drain(&mut sched);
    let served = result(&rx);
    assert_eq!(served.generated_token_ids, expected.generated_token_ids);
    assert_eq!(served.text, expected.text);
    assert_eq!(served.finish_reason, expected.finish_reason);
    assert_eq!(
        decode_steps(&sched) - before,
        (block - 2) as u64,
        "the scheduler's decode tick runs the classic tail"
    );
    assert_eq!(
        calls.load(Ordering::Relaxed),
        rounds,
        "no draft after the handback"
    );
    let drafted = served.speculative.expect("the burst's drafter counters");
    assert_eq!(drafted.draft_n, rounds * (block - 1));
    assert_eq!(drafted.draft_n_accepted, 0);
    assert!(
        sched.speculative_drafter_slot.take().is_some(),
        "the drafter is back for the next burst"
    );
    assert_eq!(
        sched
            .batch_observability
            .sequences_completed
            .load(Ordering::Relaxed),
        1
    );
    assert!(
        sched.engine.pool().active_count() == 0,
        "the slot is released"
    );
}

/// A chat turn whose prompt-cache prefix a classic request stored (a
/// Mirostat request, which no burst serves): the greedy second turn adopts
/// the prefix and still drafts, forwarding only the suffix, and its tokens
/// are those of a scheduler with no drafter replaying the same two turns.
#[test]
fn a_turn_that_adopts_a_classic_prefix_still_drafts() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let block = 3usize;
    if !host_runs(block) {
        return;
    }
    let first = prompt(16);
    let mut second = first[..HISTORY].to_vec();
    second.extend([5, 1, 4, 2, 3, 0, 1]);
    let mirostat = || SamplingConfig {
        mirostat: 2,
        seed: Some(4421),
        ..SamplingConfig::greedy()
    };
    let two_turns = |sched: &mut BatchScheduler| {
        let rx = enqueue(sched, &first, 4, mirostat());
        drain(sched);
        let _ = result(&rx);
        chat(sched, &second, 24)
    };
    let expected = two_turns(&mut scheduler(None, &store()));
    assert_eq!(
        expected.cached_tokens, HISTORY,
        "the classic turn adopts too"
    );

    for oracle in [false, true] {
        let mut sched = scheduler(Some(dflash(block as u32)), &store());
        let reference = oracle.then(|| expected.generated_token_ids.clone());
        let calls = install(
            &mut sched,
            reference,
            absent_from(&expected.generated_token_ids),
        );
        let served = two_turns(&mut sched);
        assert_eq!(served.cached_tokens, HISTORY, "oracle {oracle}: adopted");
        assert!(
            calls.load(Ordering::Relaxed) > 0,
            "oracle {oracle}: the turn with an adopted prefix drafts"
        );
        assert_eq!(
            served.generated_token_ids, expected.generated_token_ids,
            "oracle {oracle}"
        );
        assert_eq!(served.text, expected.text, "oracle {oracle}");
        let drafted = served.speculative.expect("the burst's drafter counters");
        assert_eq!(drafted.draft_n_accepted > 0, oracle, "oracle {oracle}");
        assert!(sched.speculative_drafter_slot.take().is_some());
    }
}

/// A burst prefills the sequence's own state, so it stores the history
/// snapshot classic prefill stores, and the next turn resumes from it and
/// drafts: both turns go through the drafter and both reproduce a scheduler
/// with no drafter.
#[test]
fn a_burst_stores_the_history_snapshot_the_next_burst_resumes_from() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let block = 3usize;
    if !host_runs(block) {
        return;
    }
    let first = prompt(16);
    let mut second = first[..HISTORY].to_vec();
    second.extend([2, 2, 5, 0, 3, 1, 4, 4]);

    let classic_store = store();
    let mut classic = scheduler(None, &classic_store);
    let expected_first = chat(&mut classic, &first, 12);
    let expected_second = chat(&mut classic, &second, 20);
    assert_eq!(expected_second.cached_tokens, HISTORY);

    let burst_store = store();
    let mut sched = scheduler(Some(dflash(block as u32)), &burst_store);
    let wrong = absent_from(
        &[
            expected_first.generated_token_ids.clone(),
            expected_second.generated_token_ids.clone(),
        ]
        .concat(),
    );
    let calls = install(&mut sched, None, wrong);
    let served_first = chat(&mut sched, &first, 12);
    let first_calls = calls.load(Ordering::Relaxed);
    assert!(first_calls > 0, "the first turn drafts");
    assert_eq!(
        served_first.generated_token_ids,
        expected_first.generated_token_ids
    );
    assert_eq!(
        burst_store.stats().snapshot_inserts,
        1,
        "the burst stores the history snapshot"
    );
    assert!(classic_store.stats().snapshot_inserts >= 1);

    let served_second = chat(&mut sched, &second, 20);
    assert_eq!(
        served_second.cached_tokens, HISTORY,
        "resumed from the snapshot"
    );
    assert!(
        calls.load(Ordering::Relaxed) > first_calls,
        "the second turn drafts from its adopted prefix"
    );
    assert_eq!(
        served_second.generated_token_ids,
        expected_second.generated_token_ids
    );
    assert_eq!(served_second.text, expected_second.text);
}

/// A drafter that is always right and one that never is both reproduce
/// classic decode, whatever the width policy decides from its timings: every
/// drafted round, classic step in the loop, handback and resume leaves the
/// state classic decode leaves.
#[test]
fn every_path_of_a_pooled_burst_reproduces_classic_decode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let block = 3usize;
    if !host_runs(block) {
        return;
    }
    let turn = prompt(18);
    let max_tokens = 72;
    let expected = chat(&mut scheduler(None, &store()), &turn, max_tokens);
    for oracle in [true, false] {
        let mut sched = scheduler(Some(dflash(block as u32)), &store());
        let reference = oracle.then(|| expected.generated_token_ids.clone());
        let calls = install(
            &mut sched,
            reference,
            absent_from(&expected.generated_token_ids),
        );
        let served = chat(&mut sched, &turn, max_tokens);
        assert_eq!(
            served.generated_token_ids, expected.generated_token_ids,
            "oracle {oracle}"
        );
        assert_eq!(served.text, expected.text, "oracle {oracle}");
        assert!(calls.load(Ordering::Relaxed) > 0);
        assert!(sched.speculative_drafter_slot.take().is_some());
        assert!(sched.engine.pool().active_count() == 0, "oracle {oracle}");
    }
}

/// A request that arrives while a burst is parked on a row of the decode
/// batch does not wait for it and does not take its drafter: it prefills and
/// decodes beside that row, and both get classic decode's tokens.
#[test]
fn a_request_arriving_during_a_handback_decodes_beside_it() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let block = 7usize;
    if !host_runs(block) {
        return;
    }
    let _fixed = FixedWidth::set();
    let (first, max_tokens) = (prompt(16), 20);
    let mut other = prompt(14);
    other.reverse();
    let expected_first = chat(&mut scheduler(None, &store()), &first, max_tokens);
    let expected_other = chat(&mut scheduler(None, &store()), &other, 9);

    let mut sched = scheduler(Some(dflash(block as u32)), &store());
    let wrong = absent_from(&expected_first.generated_token_ids);
    let calls = install(&mut sched, None, wrong);
    let rx_first = enqueue(&mut sched, &first, max_tokens, SamplingConfig::greedy());
    tick(&mut sched);
    assert_eq!(
        sched.active_batch.len(),
        1,
        "the first request is handed back"
    );
    let drafted = calls.load(Ordering::Relaxed);
    let rx_other = enqueue(&mut sched, &other, 9, SamplingConfig::greedy());
    drain(&mut sched);
    assert_eq!(
        result(&rx_first).generated_token_ids,
        expected_first.generated_token_ids
    );
    assert_eq!(
        result(&rx_other).generated_token_ids,
        expected_other.generated_token_ids
    );
    assert_eq!(
        calls.load(Ordering::Relaxed),
        drafted,
        "the second request decodes classically"
    );
    assert!(sched.speculative_drafter_slot.take().is_some());
}
