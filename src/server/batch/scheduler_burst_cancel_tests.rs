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

//! A client leaving mid-burst, through the scheduler (#4307): its row ends
//! early and is released once, and the rows that shared its burst are
//! answered as if it had stayed.
//!
//! The drafters only propose wrong tokens, so a round commits one token and
//! every burst takes many rounds.
//!
//! The second half covers a client that leaves during an MTP prefill (#4377).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use mlxcel_core::MlxArray;
use mlxcel_core::drafter::{Drafter, DrafterError, DrafterKind, SharedKv};
use mlxcel_core::generate::SamplingConfig;

use super::scheduler_burst_snapshot_tests::{
    force_mtp, mellum_burst_scheduler, peek_origin, run_mellum_chat,
};
use super::scheduler_dflash_routing_tests::{enqueue_for, scheduler_over};
use super::scheduler_model_owned_cache_tests::{cache_ctx, options, prompt, test_store};
use super::*;
use crate::models::prefill_test_support::{cancel_during_prefill_forward, take_prefill_forwards};
use crate::server::batch::speculative_burst_tests::{
    make_test_sequence, missing_drafter_dflash_dispatch, seed_qwen35_exactness_verdict,
    text_only_qwen4,
};
use crate::server::model_provider::{GenerateEvent, GenerationResult};
use crate::server::prompt_cache::{PromptCacheConfig, PromptCacheStore};

const BUDGET: usize = 40;

/// Counts draft calls and sets every flag in `leaving` during call `at`.
pub(super) struct Leaving {
    calls: Arc<AtomicUsize>,
    at: usize,
    leaving: Vec<Arc<AtomicBool>>,
    /// The token proposed at every draft position.
    proposal: i32,
}

impl Leaving {
    pub(super) fn new(at: usize, leaving: Vec<Arc<AtomicBool>>) -> Self {
        Self {
            calls: Arc::default(),
            at,
            leaving,
            proposal: 0,
        }
    }

    pub(super) fn proposing(mut self, token: i32) -> Self {
        self.proposal = token;
        self
    }

    /// The draft calls so far, readable once the drafter owns this.
    pub(super) fn calls(&self) -> Arc<AtomicUsize> {
        self.calls.clone()
    }

    fn drafted(&self) {
        if self.calls.fetch_add(1, Ordering::Relaxed) + 1 == self.at {
            for flag in &self.leaving {
                flag.store(true, Ordering::Release);
            }
        }
    }
}

/// A batched drafter for the Qwen 3.5 fixture.
pub(super) struct WrongDrafter(pub(super) Leaving);

impl Drafter for WrongDrafter {
    fn bind(&mut self, _: &dyn LanguageModel) -> Result<(), DrafterError> {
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
    fn prefer_requested_block_size(&self) -> bool {
        true
    }
    fn draft_block(
        &mut self,
        _: i32,
        _: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        self.0.drafted();
        Ok(vec![self.0.proposal; width - 1])
    }
    fn draft_block_batched(
        &mut self,
        bonuses: &[i32],
        _: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<Vec<i32>>, DrafterError> {
        self.0.drafted();
        Ok(vec![vec![self.0.proposal; width - 1]; bonuses.len()])
    }
    fn sanitize(&mut self, _: &mut mlxcel_core::weights::WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }
}

pub(super) fn glimmer() -> BatchScheduler {
    let block_size = 7;
    let model = super::scheduler_muse_glimmer_support::tiny_muse_model();
    model.text.seed_window_verdicts(4, block_size);
    scheduler_over(
        LoadedModel::MuseGlimmerVLM(model),
        Some(missing_drafter_dflash_dispatch(block_size as u32)),
    )
}

pub(super) fn glimmer_drafter(leaving: Leaving) -> Box<dyn Drafter> {
    Box::new(
        crate::models::muse_glimmer::drafter_backoff_tests::ScriptedDrafter {
            propose: Box::new(move |_, i| {
                if i == 1 {
                    leaving.drafted();
                }
                leaving.proposal
            }),
            cost: Duration::ZERO,
            window: None,
            seen: Default::default(),
        },
    )
}

pub(super) fn qwen() -> BatchScheduler {
    let block_size = 5;
    let model = crate::models::qwen3_5_tests::two_layer_model();
    seed_qwen35_exactness_verdict(&model, block_size, true);
    scheduler_over(
        LoadedModel::Qwen35(model),
        Some(missing_drafter_dflash_dispatch(block_size)),
    )
}

pub(super) fn result(rx: &mpsc::Receiver<GenerateEvent>) -> GenerationResult {
    let mut results = rx.try_iter().filter_map(|event| match event {
        GenerateEvent::Done(result) => Some(result),
        GenerateEvent::Error(error) => panic!("burst failed: {error}"),
        _ => None,
    });
    let result = results.next().expect("the burst answers the request");
    assert!(results.next().is_none(), "a request is answered once");
    result
}

/// Run `prompts` as one burst in which `leaves`, if any, cancels during draft
/// call `at`, and check every request was released once.
fn run(
    mut sched: BatchScheduler,
    drafter: impl FnOnce(Leaving) -> Box<dyn Drafter>,
    prompts: &[&[i32]],
    leaves: Option<usize>,
    at: usize,
) -> Vec<GenerationResult> {
    let answers: Vec<_> = prompts
        .iter()
        .map(|prompt| enqueue_for(&mut sched, prompt, SamplingConfig::greedy(), BUDGET))
        .collect();
    let (ids, flags): (Vec<_>, Vec<_>) = sched
        .prefill_queue
        .iter()
        .map(|seq| (seq.seq_id, seq.cancelled.clone()))
        .unzip();
    let leaving = leaves.map(|row| flags[row].clone()).into_iter().collect();
    sched
        .speculative_drafter_slot
        .restore_unused(drafter(Leaving::new(at, leaving)));
    let BatchSchedulerAction::Prefill(id) = sched.decide_action() else {
        panic!("queued requests must schedule a prefill");
    };
    sched.execute_prefill_action(id);
    assert!(sched.prefill_queue.is_empty(), "one burst served them all");
    assert!(sched.active_batch.is_empty(), "none decodes classically");
    assert_eq!(
        sched
            .batch_observability
            .sequences_completed
            .load(Ordering::Relaxed),
        prompts.len() as u64,
        "each request completes once"
    );
    for id in ids {
        assert!(sched.engine.pool().get(id).is_none(), "{id} holds a slot");
    }
    assert!(
        sched.speculative_drafter_slot.take().is_some(),
        "the drafter is back for the next burst"
    );
    answers.iter().map(result).collect()
}

fn assert_only_the_cancelled_row_changes(
    sched: fn() -> BatchScheduler,
    drafter: fn(Leaving) -> Box<dyn Drafter>,
    prompts: &[&[i32]],
    at: usize,
) {
    let whole = run(sched(), drafter, prompts, None, at);
    for row in &whole {
        assert_eq!(row.generated_token_ids.len(), BUDGET);
        assert!(row.ran_to_end);
    }
    for leaves in 0..prompts.len() {
        let rows = run(sched(), drafter, prompts, Some(leaves), at);
        for (row, (got, want)) in rows.iter().zip(&whole).enumerate() {
            let (got_ids, want_ids) = (&got.generated_token_ids, &want.generated_token_ids);
            if row == leaves {
                assert!(
                    got_ids.len() < BUDGET,
                    "row {row} ran on: {}",
                    got_ids.len()
                );
                assert_eq!(got_ids[..], want_ids[..got_ids.len()]);
                assert!(!got.ran_to_end);
            } else {
                assert_eq!(got_ids, want_ids, "row {row} without row {leaves}");
                assert_eq!(got.text, want.text);
                assert!(got.ran_to_end);
            }
        }
    }
}

#[test]
fn a_row_leaving_a_glimmer_window_leaves_the_others_unchanged() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    // The window drafts row by row, so a call here is one row's.
    assert_only_the_cancelled_row_changes(
        glimmer,
        glimmer_drafter,
        &[&[1, 2, 3], &[3, 2, 1, 2, 3], &[2, 2]],
        4,
    );
}

#[test]
fn a_row_leaving_an_equal_length_batch_leaves_the_others_unchanged() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    assert_only_the_cancelled_row_changes(
        qwen,
        |leaving| Box::new(WrongDrafter(leaving)),
        &[&[1, 2, 3], &[3, 2, 1], &[2, 2, 1]],
        2,
    );
}

#[test]
fn a_client_leaving_a_single_request_burst_ends_it() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let whole = run(glimmer(), glimmer_drafter, &[&[1, 2, 3]], None, 2);
    let cut = run(glimmer(), glimmer_drafter, &[&[1, 2, 3]], Some(0), 2);
    let ids = &cut[0].generated_token_ids;
    assert!(ids.len() < BUDGET, "ran on: {}", ids.len());
    assert_eq!(ids[..], whole[0].generated_token_ids[..ids.len()]);
    assert!(whole[0].ran_to_end && !cut[0].ran_to_end);
}

const CANCELLED: &str = "Request cancelled: client disconnected";

/// Sets `MLXCEL_MTP_TICK_SLICE` while it lives.
pub(super) struct TickSlice(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl TickSlice {
    pub(super) fn set(value: &str) -> Self {
        let lock = crate::test_support::env_lock::env_lock();
        // SAFETY: the crate-wide env lock is held until the variable is
        // removed again.
        unsafe { mlxcel_core::native_env::set_native_var("MLXCEL_MTP_TICK_SLICE", value) };
        Self(lock)
    }
}

impl Drop for TickSlice {
    fn drop(&mut self) {
        // SAFETY: as in `set`; the lock is released after this.
        unsafe { mlxcel_core::native_env::remove_native_var("MLXCEL_MTP_TICK_SLICE") };
    }
}

/// The tiny Mellum MTP pair behind a prompt cache, prefilling 5 tokens at a
/// time.
fn mellum(
    store: &Arc<crate::server::prompt_cache::PromptCacheStore>,
    drafter: &std::path::Path,
) -> BatchScheduler {
    crate::models::mellum_mtp_drafter::tests::write_target_checkpoint(drafter, 1);
    mellum_burst_scheduler(store.clone(), drafter).with_prefill_chunk_policy(
        mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(Some(5)),
    )
}

/// Queue a chat turn over `tokens` whose history is the first 10.
pub(super) fn enqueue_chat(
    sched: &mut BatchScheduler,
    tokens: &[i32],
    max_tokens: usize,
) -> (mpsc::Receiver<GenerateEvent>, Arc<AtomicBool>) {
    let (tx, rx) = mpsc::channel();
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut opts = options();
    opts.ignore_eos = true;
    opts.max_tokens = max_tokens;
    let mut ctx = cache_ctx();
    ctx.history_prefix_tokens = Some(tokens[..10].to_vec());
    opts.prompt_cache_ctx = Some(ctx);
    sched.enqueue_request(
        "prompt".to_string(),
        Some(tokens.to_vec()),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        cancelled.clone(),
        true,
    );
    (rx, cancelled)
}

pub(super) fn tick(sched: &mut BatchScheduler) {
    match sched.decide_action() {
        BatchSchedulerAction::Prefill(id) => sched.execute_prefill(id),
        BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
        BatchSchedulerAction::SpeculativeRound => sched.execute_speculative_slice_round(),
        BatchSchedulerAction::Idle => {}
        other => panic!("unexpected scheduler action {other:?}"),
    }
    sched.finalize_completed();
}

fn assert_only_a_cancellation_error(rx: &mpsc::Receiver<GenerateEvent>) {
    let events: Vec<_> = rx.try_iter().collect();
    match &events[..] {
        [GenerateEvent::Error(error)] => assert_eq!(error, CANCELLED),
        _ => panic!("expected one error event, got {} events", events.len()),
    }
}

fn completed(sched: &BatchScheduler) -> u64 {
    sched
        .batch_observability
        .sequences_completed
        .load(Ordering::Relaxed)
}

/// The prompt is prefilled as 5, 5 (the history ends here), 5 and 1 tokens,
/// and the client leaves during the third piece: after the history snapshot
/// was copied and before the prefill ended. Once with the tick-cooperative
/// slice, once with the run-to-completion burst.
#[test]
fn a_client_leaving_an_mtp_prefill_stops_it_and_leaves_nothing_behind() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let turn = prompt(16);
    for slice in ["1", "0"] {
        let _env = TickSlice::set(slice);
        let store = test_store();
        let dir = tempfile::tempdir().expect("tempdir");
        let mut sched = mellum(&store, dir.path());

        let (rx, cancelled) = enqueue_chat(&mut sched, &turn, 8);
        let id = sched.prefill_queue.iter().next().expect("queued").seq_id;
        take_prefill_forwards();
        cancel_during_prefill_forward(3, cancelled);
        tick(&mut sched);

        assert_eq!(take_prefill_forwards(), [5, 5, 5], "slice {slice}");
        assert_only_a_cancellation_error(&rx);
        assert!(sched.speculative_slice.is_none());
        assert!(sched.prefill_queue.is_empty() && sched.active_batch.is_empty());
        assert_eq!(completed(&sched), 1, "slice {slice}: released once");
        assert!(
            sched.engine.pool().get(id).is_none(),
            "{id} holds its state"
        );
        assert!(sched.prompt_cache_seq_ctx.is_empty());
        assert_eq!(store.stats().snapshot_inserts, 0, "slice {slice}");
        assert_eq!(peek_origin(&sched, &store, &turn), None);

        // The next request finds the same drafter: its files are gone.
        drop(dir);
        let next = run_mellum_chat(&mut sched, &turn, Some(&turn[..10]), 8);
        assert!(next.speculative.is_some(), "slice {slice}: MTP serves it");
        assert_eq!(next.cached_tokens, 0);
        assert_eq!(
            peek_origin(&sched, &store, &turn),
            Some((SnapshotOrigin::Boundary, 10)),
            "slice {slice}"
        );
        assert_eq!(completed(&sched), 2);

        let dir = tempfile::tempdir().expect("tempdir");
        let mut fresh = mellum(&test_store(), dir.path());
        let expected = run_mellum_chat(&mut fresh, &turn, Some(&turn[..10]), 8);
        assert_eq!(next.generated_token_ids, expected.generated_token_ids);
    }
}

/// The same on Qwen4-exp, whose model cuts its prefill pieces and takes the
/// capture itself: the history snapshot it copied before the client
/// left is not stored; the same request run to its end stores it.
#[test]
fn a_burst_stopped_in_its_prefill_stores_no_captured_history() {
    use crate::models::qwen4_exp::parity_tests::{fixture, tiny_model};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let _env = TickSlice::set("0");
    // A width no other test seeds: the verdict cache is process-wide.
    let block_size = 27;
    for leaves in [false, true] {
        let text = tiny_model(&fixture("model"));
        crate::models::speculative_exactness::seed_decision_for_test(
            crate::models::speculative_exactness::ProbeKey {
                family: crate::models::speculative_exactness::ProbeFamily::Qwen4Exp,
                block_size,
                hidden_size: text.config().raw.hidden_size as u32,
                num_hidden_layers: text.config().raw.num_hidden_layers as u32,
            },
            true,
        );
        let dispatch = crate::server::SpeculativeDispatch::Mtp {
            draft_model_path: "/nonexistent/mlxcel-4377/must-not-load-drafter".into(),
            block_size,
            block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
            user_requested_explicit_kind: true,
        };
        // `test_store` is too small for this model's snapshot.
        let store = Arc::new(PromptCacheStore::with_config(PromptCacheConfig::new(
            true,
            1 << 28,
            32,
            std::time::Duration::from_secs(600),
            4,
        )));
        let mut sched = scheduler_over(text_only_qwen4(text), Some(dispatch))
            .with_prompt_cache(Some(store.clone()))
            .with_prefill_chunk_policy(mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(
                Some(5),
            ));
        force_mtp(&mut sched, block_size);
        sched
            .speculative_drafter_slot
            .restore_unused(Box::new(WrongDrafter(Leaving::new(0, Vec::new()))));
        let (rx, cancelled) = enqueue_chat(&mut sched, &prompt(16), 1);
        take_prefill_forwards();
        if leaves {
            cancel_during_prefill_forward(3, cancelled);
        }
        tick(&mut sched);
        let pieces: &[usize] = if leaves { &[5, 5, 5] } else { &[5, 5, 5, 1] };
        assert_eq!(take_prefill_forwards(), pieces, "leaves {leaves}");
        assert_eq!(store.stats().snapshot_inserts, u64::from(!leaves));
        assert!(sched.prompt_cache_prompt_end_stored.is_empty());
        assert_eq!(completed(&sched), 1);
        assert!(sched.speculative_drafter_slot.take().is_some());
        if leaves {
            assert_only_a_cancellation_error(&rx);
        } else {
            assert_eq!(result(&rx).generated_token_ids.len(), 1);
        }
    }
}

/// A client that leaves while the request it parked as a slot waiter
/// prefills: the slot goes back to the job that holds the other grant, whose
/// tokens do not change.
#[test]
fn a_waiter_leaving_its_mtp_prefill_leaves_the_running_job_unchanged() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let _env = TickSlice::set("1");
    let turn = prompt(16);
    let run = |with_waiter: bool| {
        let store = test_store();
        let dir = tempfile::tempdir().expect("tempdir");
        let mut sched = mellum(&store, dir.path());
        let (first, _) = enqueue_chat(&mut sched, &turn, 30);
        tick(&mut sched);
        assert!(
            sched.speculative_slice.is_some(),
            "the first job is running"
        );
        let waiter = with_waiter.then(|| {
            let mut other = turn.clone();
            other[..10].reverse();
            let (rx, cancelled) = enqueue_chat(&mut sched, &other, 8);
            take_prefill_forwards();
            cancel_during_prefill_forward(2, cancelled);
            rx
        });
        for _ in 0..80 {
            tick(&mut sched);
        }
        if let Some(rx) = waiter {
            assert_eq!(take_prefill_forwards(), [5, 5], "the waiter's pieces");
            assert_only_a_cancellation_error(&rx);
        }
        assert_eq!(completed(&sched), 1 + u64::from(with_waiter));
        result(&first).generated_token_ids
    };
    let alone = run(false);
    assert_eq!(alone.len(), 30);
    assert_eq!(run(true), alone);
}

/// A batched MTP window: a row that left before the prefill gets the
/// cancellation error and nothing else, the others are answered, and a window
/// every row left runs no forward and keeps its drafter.
#[test]
fn rows_leaving_a_batched_mtp_prefill_get_the_cancellation_error() {
    use crate::server::batch::speculative_burst::{BurstContext, try_run_burst_batched};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let model = LoadedModel::Gemma4(
        crate::models::gemma4_tests::build_synthetic_wrapper_with_layer("sliding_attention"),
    );
    let tokenizer = crate::tokenizer::MlxcelTokenizer::stub();
    let dispatch = crate::server::SpeculativeDispatch::Mtp {
        draft_model_path: "/nonexistent/mlxcel-4377/must-not-load-drafter".into(),
        block_size: 3,
        block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
        user_requested_explicit_kind: true,
    };
    for left in [vec![], vec![1], vec![0, 1, 2]] {
        let (rows, answers): (Vec<_>, Vec<_>) = (0..3)
            .map(|row| {
                let (mut seq, rx) = make_test_sequence();
                seq.seq_id = SequenceId::from_raw(4377 + row);
                seq.max_tokens = 4;
                (seq, rx)
            })
            .unzip();
        for &row in &left {
            rows[row].cancelled.store(true, Ordering::Relaxed);
        }
        let mut slot =
            crate::server::batch::speculative_burst::WorkerDrafterSlot::from_dispatch(&dispatch);
        slot.restore_unused(Box::new(WrongDrafter(Leaving::new(0, Vec::new()))));
        take_prefill_forwards();
        let ctx = BurstContext {
            layer_state: None,
            classic_handoff: false,
            model: &model,
            tokenizer: &tokenizer,
            drafter_slot: &mut slot,
            dispatch: &dispatch,
            profile_probe_rounds: 0,
            prefill_chunk_size: 512.into(),
            prefill_boundary: mlxcel_core::prefill_plan::PrefillSplits::NONE,
            context_bound: Default::default(),
            prefill_boundaries: Vec::new(),
            prefill_capture: None,
        };
        let Ok(finalized) = try_run_burst_batched(ctx, rows) else {
            panic!("{left:?}: the window must not go back to classic decode");
        };
        assert_eq!(take_prefill_forwards().is_empty(), left.len() == 3);
        assert_eq!(finalized.rows.len(), 3);
        for (row, (end, rx)) in finalized.rows.iter().zip(&answers).enumerate() {
            if left.contains(&row) {
                assert_only_a_cancellation_error(rx);
                assert_eq!(end.tokens_generated, 0);
                assert!(end.prompt_tokens.is_empty() && !end.healthy_finish);
            } else {
                assert_eq!(result(rx).generated_token_ids.len(), 4, "row {row}");
                assert!(end.healthy_finish);
            }
        }
        assert!(slot.take().is_some(), "{left:?}: the drafter is back");
    }
}
