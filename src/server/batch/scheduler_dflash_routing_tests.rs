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

//! Prefill routing of queued speculative-eligible requests (#2442).
//!
//! With the default `--max-batch-prefill`, two or more queued requests used
//! to take the classic batched prefill, which never reaches the speculative
//! burst. These tests drive one prefill tick of a scheduler over the
//! two-layer synthetic Qwen 3.5 model with two equal-length queued requests.
//! The DFlash dispatch points at a drafter that does not exist, so a burst
//! that reaches the drafter load fails its rows with that load error: a
//! batched window fails both rows in the tick, a B = 1 burst only the head.
//! That is how the tests see which burst ran without a real drafter. The
//! block-versus-chain verdict is seeded per test (each at its own block
//! width, the verdict cache being process-wide).

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use mlxcel_core::generate::SamplingConfig;

use super::*;
use crate::server::batch::speculative_burst_tests::{
    missing_drafter_dflash_dispatch, seed_qwen35_exactness_verdict,
};
use crate::server::config::{
    DecodeStorageBackend, PreemptionPolicy, ReasoningBudgetOverride, ServerConfig,
};
use crate::server::model_provider::GenerateEvent;
use crate::server::state::BatchMetrics;
use crate::tokenizer::MlxcelTokenizer;

/// A scheduler with the server's default `--max-batch-prefill` (4) and room
/// for a four-row active batch.
fn scheduler(
    model: crate::models::Qwen35Model,
    dispatch: Option<crate::server::SpeculativeDispatch>,
) -> BatchScheduler {
    scheduler_over(LoadedModel::Qwen35(model), dispatch)
}

pub(super) fn scheduler_over(
    model: LoadedModel,
    dispatch: Option<crate::server::SpeculativeDispatch>,
) -> BatchScheduler {
    let max_batch_prefill = ServerConfig::default().max_batch_prefill;
    assert!(
        max_batch_prefill > 1,
        "the default must allow batched prefill"
    );
    let (_tx, rx) = mpsc::channel();
    let mut sched = BatchScheduler::with_config(
        model,
        MlxcelTokenizer::stub(),
        Vec::new(),
        rx,
        4,
        8,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
        0,
        false,
        PreemptionPolicy::default(),
        max_batch_prefill,
        DecodeStorageBackend::Dense,
    );
    if let Some(dispatch) = dispatch {
        sched = sched.with_speculative_dispatch(dispatch);
    }
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    sched
}

fn enqueue(sched: &mut BatchScheduler, prompt: &[i32]) -> mpsc::Receiver<GenerateEvent> {
    enqueue_with(sched, prompt, SamplingConfig::greedy())
}

fn enqueue_with(
    sched: &mut BatchScheduler,
    prompt: &[i32],
    sampling: SamplingConfig,
) -> mpsc::Receiver<GenerateEvent> {
    enqueue_for(sched, prompt, sampling, 4)
}

pub(super) fn enqueue_for(
    sched: &mut BatchScheduler,
    prompt: &[i32],
    sampling: SamplingConfig,
    max_tokens: usize,
) -> mpsc::Receiver<GenerateEvent> {
    let options = ServerGenerateOptions {
        diffusion: Default::default(),
        n_indent: 0,
        t_max_predict_ms: None,
        reasoning_budget_message: None,
        retention: Default::default(),
        dry_breaker_strings: None,
        logit_bias: Vec::new(),
        logit_bias_texts: Vec::new(),
        post_sampling_probs: false,
        max_tokens,
        sampling,
        stop_sequences: None,
        ignore_eos: false,
        priority: RequestPriority::Normal,
        lora_scales: None,
        logprobs: Default::default(),
        reasoning_budget: ReasoningBudgetOverride::InheritServerDefault,
        thinking_enter_block_on_start: false,
        thinking_primed_close: None,
        reasoning_control: None,
        prompt_cache_ctx: None,
        structured: None,
        grammar: None,
        image_soft_tokens: None,
        cache_salt_seed: None,
        video_num_frames: None,
        video_min_frames: None,
        pre_rendered_prompt_tokens: None,
        admission_notification: None,
        count_prompt_only: false,
        model_reasoning_effort: None,
    };
    let (tx, rx) = mpsc::channel();
    sched.enqueue_request(
        "prompt".to_string(),
        Some(prompt.to_vec()),
        options,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    rx
}

/// Enqueue two equal-length requests and run the one prefill tick the run
/// loop would run for them.
fn prefill_two_queued(sched: &mut BatchScheduler) -> [mpsc::Receiver<GenerateEvent>; 2] {
    let first = enqueue(sched, &[1, 2, 3]);
    let second = enqueue(sched, &[3, 2, 1]);
    assert_eq!(sched.prefill_queue.len(), 2);
    let BatchSchedulerAction::Prefill(id) = sched.decide_action() else {
        panic!("two queued requests must schedule a prefill");
    };
    sched.execute_prefill_action(id);
    [first, second]
}

fn receive_error(rx: &mpsc::Receiver<GenerateEvent>) -> String {
    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok(GenerateEvent::Error(error)) => error,
        Ok(GenerateEvent::Token(text, _)) => panic!("unexpected token event: {text:?}"),
        Ok(GenerateEvent::TokenWithLogprobs(text, _, _)) => {
            panic!("unexpected token+logprobs event: {text:?}")
        }
        Ok(GenerateEvent::Done(_)) => panic!("unexpected done event"),
        Ok(GenerateEvent::Prefill(_)) => panic!("unexpected prefill event"),
        Ok(GenerateEvent::Admitted | GenerateEvent::Preview(_)) => panic!("unexpected event"),
        Ok(GenerateEvent::RequestMemoryRejected(error)) => {
            panic!("unexpected memory rejection: {error}")
        }
        Err(err) => panic!("the burst did not finalize the row: {err}"),
    }
}

/// The issue's acceptance test: DFlash dispatch, default
/// `--max-batch-prefill`, two equal-length queued requests. Both rows reach the batched burst as one window in one
/// tick (its drafter load is what fails them), instead of the classic
/// batched prefill admitting both into the active batch with no speculative
/// decoding.
#[test]
fn queued_equal_length_dflash_requests_reach_the_batched_burst_as_one_window() {
    let _runtime = crate::initialize_runtime();
    let block_size = 11;
    let qwen = crate::models::qwen3_5_tests::two_layer_model();
    seed_qwen35_exactness_verdict(&qwen, block_size, true);
    let mut sched = scheduler(qwen, Some(missing_drafter_dflash_dispatch(block_size)));

    let rows = prefill_two_queued(&mut sched);

    assert!(
        sched.active_batch.is_empty(),
        "no row may take the classic prefill: {} active",
        sched.active_batch.len()
    );
    assert!(
        sched.prefill_queue.is_empty(),
        "both rows must ride one window, not a B = 1 burst for the head"
    );
    for rx in &rows {
        let error = receive_error(rx);
        assert!(
            error.contains("Drafter load failed"),
            "the batched burst's drafter load must be what ends the row: {error}"
        );
    }
}

/// A head the burst would only decline keeps the batched prefill: with a
/// failing exactness verdict both rows are admitted to the active batch in
/// one tick, exactly as without a drafter, and the drafter is never touched.
#[test]
fn queued_dflash_requests_keep_batched_prefill_when_the_burst_would_decline() {
    let _runtime = crate::initialize_runtime();
    let block_size = 9;
    let qwen = crate::models::qwen3_5_tests::two_layer_model();
    seed_qwen35_exactness_verdict(&qwen, block_size, false);
    let mut sched = scheduler(qwen, Some(missing_drafter_dflash_dispatch(block_size)));

    let rows = prefill_two_queued(&mut sched);

    assert!(sched.prefill_queue.is_empty());
    assert_eq!(sched.active_batch.len(), 2);
    for rx in &rows {
        assert!(
            !matches!(rx.try_recv(), Ok(GenerateEvent::Error(_))),
            "a declined burst must not fail the row"
        );
    }
}

/// A server without a drafter is unchanged: two queued requests take the
/// batched prefill into the active batch in one tick.
#[test]
fn queued_requests_without_speculative_dispatch_keep_batched_prefill() {
    let _runtime = crate::initialize_runtime();
    let qwen = crate::models::qwen3_5_tests::two_layer_model();
    let mut sched = scheduler(qwen, None);

    let rows = prefill_two_queued(&mut sched);

    assert!(sched.prefill_queue.is_empty());
    assert_eq!(sched.active_batch.len(), 2);
    for rx in &rows {
        assert!(!matches!(rx.try_recv(), Ok(GenerateEvent::Error(_))));
    }
}

/// While classic rows are decoding, queued burst-eligible requests keep the
/// batched prefill: a run-to-completion burst per tick would hold the active
/// rows' decode off for as long as the queue stays non-empty.
#[test]
fn queued_dflash_requests_keep_batched_prefill_while_classic_rows_decode() {
    let _runtime = crate::initialize_runtime();
    let block_size = 5;
    let qwen = crate::models::qwen3_5_tests::two_layer_model();
    seed_qwen35_exactness_verdict(&qwen, block_size, true);
    let mut sched = scheduler(qwen, Some(missing_drafter_dflash_dispatch(block_size)));

    // Mirostat is a hard burst decline, so this request decodes classically.
    let classic = enqueue_with(
        &mut sched,
        &[2, 4, 6],
        SamplingConfig {
            mirostat: 2,
            ..SamplingConfig::greedy()
        },
    );
    let BatchSchedulerAction::Prefill(id) = sched.decide_action() else {
        panic!("one queued request must schedule a prefill");
    };
    sched.execute_prefill_action(id);
    assert_eq!(
        sched.active_batch.len(),
        1,
        "the mirostat row decodes classically"
    );

    let rows = prefill_two_queued(&mut sched);

    assert!(sched.prefill_queue.is_empty());
    assert_eq!(sched.active_batch.len(), 3);
    for rx in rows.iter().chain(std::iter::once(&classic)) {
        assert!(!matches!(rx.try_recv(), Ok(GenerateEvent::Error(_))));
    }
}

/// Two queued requests with different prompt lengths and token budgets.
fn prefill_two_mixed(sched: &mut BatchScheduler) -> [mpsc::Receiver<GenerateEvent>; 2] {
    let first = enqueue_for(sched, &[1, 2, 3], SamplingConfig::greedy(), 4);
    let second = enqueue_for(sched, &[3, 2, 1, 2, 3], SamplingConfig::greedy(), 7);
    let BatchSchedulerAction::Prefill(id) = sched.decide_action() else {
        panic!("two queued requests must schedule a prefill");
    };
    sched.execute_prefill_action(id);
    [first, second]
}

/// Issue #4260 item 2: Muse Glimmer rows keep their own caches and budgets, so
/// requests that differ in both share one window. Both reach the window's
/// drafter load in one tick.
#[test]
fn mixed_length_glimmer_requests_share_one_window() {
    let _runtime = crate::initialize_runtime();
    let block_size = 7;
    let model = super::scheduler_muse_glimmer_support::tiny_muse_model();
    model.text.seed_window_verdicts(4, block_size);
    let mut sched = scheduler_over(
        LoadedModel::MuseGlimmerVLM(model),
        Some(missing_drafter_dflash_dispatch(block_size as u32)),
    );
    let rows = prefill_two_mixed(&mut sched);
    assert!(sched.active_batch.is_empty());
    assert!(
        sched.prefill_queue.is_empty(),
        "both rows must ride one window, not a B = 1 burst for the head"
    );
    for rx in &rows {
        let error = receive_error(rx);
        assert!(error.contains("Drafter load failed"), "{error}");
    }
}

/// The head of a row window waits for every prompt that joins it, so a long
/// prompt behind a short one waits for the next burst; a head that is as long
/// itself takes it.
#[test]
fn a_long_prompt_does_not_join_a_short_requests_window() {
    let _runtime = crate::initialize_runtime();
    let block_size = 7;
    let long = vec![1; 4097];
    for (head, left_queued) in [(vec![1, 2, 3], true), (vec![2; 4097], false)] {
        let model = super::scheduler_muse_glimmer_support::tiny_muse_model();
        model.text.seed_window_verdicts(4, block_size);
        let mut sched = scheduler_over(
            LoadedModel::MuseGlimmerVLM(model),
            Some(missing_drafter_dflash_dispatch(block_size as u32)),
        );
        let first = enqueue_for(&mut sched, &head, SamplingConfig::greedy(), 4);
        let _second = enqueue_for(&mut sched, &long, SamplingConfig::greedy(), 4);
        let _third = enqueue_for(&mut sched, &[3, 2], SamplingConfig::greedy(), 4);
        let BatchSchedulerAction::Prefill(id) = sched.decide_action() else {
            panic!("queued requests must schedule a prefill");
        };
        sched.execute_prefill_action(id);
        assert!(receive_error(&first).contains("Drafter load failed"));
        // The short request behind the long one does not jump ahead of it.
        let queued: Vec<usize> = sched
            .prefill_queue
            .iter()
            .map(|seq| seq.prompt_tokens.len())
            .collect();
        let expected = if left_queued { vec![4097, 2] } else { vec![] };
        assert_eq!(queued, expected, "{}", head.len());
    }
}

/// A window with a resident drafter answers each request with its own budget,
/// and a request cancelled before its prefill ends without an error.
#[test]
fn a_glimmer_window_answers_each_row_and_drops_a_cancelled_one() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let block_size = 7;
    let model = super::scheduler_muse_glimmer_support::tiny_muse_model();
    model.text.seed_window_verdicts(4, block_size);
    let mut sched = scheduler_over(
        LoadedModel::MuseGlimmerVLM(model),
        Some(missing_drafter_dflash_dispatch(block_size as u32)),
    );
    sched.speculative_drafter_slot.restore_unused(Box::new(
        crate::models::muse_glimmer::drafter_backoff_tests::ScriptedDrafter {
            propose: Box::new(|_, _| 0),
            cost: Duration::ZERO,
            window: None,
            seen: Default::default(),
        },
    ));
    let answered = [
        (
            enqueue_for(&mut sched, &[1, 2, 3], SamplingConfig::greedy(), 4),
            4,
        ),
        (
            enqueue_for(&mut sched, &[3, 2, 1, 2, 3], SamplingConfig::greedy(), 7),
            7,
        ),
    ];
    let cancelled = enqueue_for(&mut sched, &[2, 2], SamplingConfig::greedy(), 5);
    sched
        .prefill_queue
        .iter()
        .nth(2)
        .expect("three queued")
        .cancelled
        .store(true, std::sync::atomic::Ordering::Relaxed);
    let BatchSchedulerAction::Prefill(id) = sched.decide_action() else {
        panic!("queued requests must schedule a prefill");
    };
    sched.execute_prefill_action(id);
    assert!(sched.prefill_queue.is_empty(), "all three rode one window");
    for (rx, budget) in answered {
        let done = loop {
            match rx.recv_timeout(Duration::from_secs(2)) {
                Ok(GenerateEvent::Done(result)) => break result,
                Ok(GenerateEvent::Error(error)) => panic!("window failed: {error}"),
                Ok(_) => {}
                Err(err) => panic!("the window did not answer the row: {err}"),
            }
        };
        assert_eq!(done.completion_tokens, budget);
    }
    assert!(
        !cancelled
            .try_iter()
            .any(|event| matches!(event, GenerateEvent::Error(_) | GenerateEvent::Done(_))),
        "a cancelled row is dropped quietly"
    );
}

/// Issue #4308: what a Muse Glimmer request forwards behind a drafter is the
/// scheduler's own classic plan for it, chunk size and history-boundary split
/// included, as a B = 1 burst and as each row of a window.
#[test]
fn glimmer_bursts_forward_each_requests_classic_plan() {
    use super::scheduler_model_owned_cache_tests::{cache_ctx, prompt, test_store};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let block_size = 7;
    // (prompt length, history boundary): the rows of a window split differently.
    let requests = [(23, None), (40, Some(36)), (25, Some(12))];
    for served in [&requests[1..2], &requests[..]] {
        let model = super::scheduler_muse_glimmer_support::tiny_muse_model();
        model.text.seed_window_verdicts(4, block_size);
        let mut sched = scheduler_over(
            LoadedModel::MuseGlimmerVLM(model),
            Some(missing_drafter_dflash_dispatch(block_size as u32)),
        )
        .with_prefill_chunk_policy(mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(
            Some(10),
        ))
        .with_prompt_cache(Some(test_store()));
        sched.speculative_drafter_slot.restore_unused(Box::new(
            crate::models::muse_glimmer::drafter_backoff_tests::ScriptedDrafter {
                propose: Box::new(|_, _| 0),
                cost: Duration::ZERO,
                window: Some(6),
                seen: Default::default(),
            },
        ));
        let mut answers = Vec::new();
        let mut planned = Vec::new();
        for &(len, history) in served {
            let tokens = prompt(len);
            answers.push(enqueue_for(
                &mut sched,
                &tokens,
                SamplingConfig::greedy(),
                3,
            ));
            let id = sched.prefill_queue.iter().last().expect("queued").seq_id;
            let mut ctx = cache_ctx();
            ctx.history_prefix_tokens = history.map(|end| tokens[..end].to_vec());
            sched.prompt_cache_seq_ctx.insert(id, ctx);
            let seq = sched.prefill_queue.iter().last().expect("queued");
            let plan = sched.prefill_plan_for(seq).ranges();
            assert!(plan.len() > 2, "{plan:?}");
            assert!(history.is_none_or(|end| plan.iter().any(|piece| piece.end == end)));
            planned.extend(plan.iter().map(ExactSizeIterator::len));
        }
        crate::models::muse_glimmer::take_prefill_forwards();
        let BatchSchedulerAction::Prefill(id) = sched.decide_action() else {
            panic!("queued requests must schedule a prefill");
        };
        sched.execute_prefill_action(id);
        assert_eq!(
            crate::models::muse_glimmer::take_prefill_forwards(),
            planned,
            "{} requests",
            served.len()
        );
        assert!(sched.prefill_queue.is_empty());
        for rx in answers {
            assert!(
                rx.try_iter()
                    .any(|event| matches!(event, GenerateEvent::Done(_))),
                "the burst answers every request"
            );
        }
    }
}

/// A Muse Glimmer request cancelled between two pieces of its prefill ends as
/// a classic one does (issue #4308): no token and no result, its slot released,
/// nothing of it in the prompt cache, and the drafter kept for the next burst.
/// A window answers its other rows. The same request left to finish is the
/// control: it reaches the prompt-cache donation.
#[test]
fn a_glimmer_request_cancelled_during_its_prefill_leaves_nothing_behind() {
    use super::scheduler_model_owned_cache_tests::{cache_ctx, prompt, test_store};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let block_size = 7;
    for (rows, leaves) in [(1, false), (1, true), (3, true)] {
        let model = super::scheduler_muse_glimmer_support::tiny_muse_model();
        model.text.seed_window_verdicts(4, block_size);
        let store = test_store();
        let mut sched = scheduler_over(
            LoadedModel::MuseGlimmerVLM(model),
            Some(missing_drafter_dflash_dispatch(block_size as u32)),
        )
        .with_prefill_chunk_policy(mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(
            Some(10),
        ))
        .with_prompt_cache(Some(store.clone()));
        sched.speculative_drafter_slot.restore_unused(Box::new(
            crate::models::muse_glimmer::drafter_backoff_tests::ScriptedDrafter {
                propose: Box::new(|_, _| 0),
                cost: Duration::ZERO,
                window: Some(6),
                seen: Default::default(),
            },
        ));
        let answers: Vec<_> = (0..rows)
            .map(|row| enqueue_for(&mut sched, &prompt(40 + row), SamplingConfig::greedy(), 3))
            .collect();
        let (ids, flags): (Vec<_>, Vec<_>) = sched
            .prefill_queue
            .iter()
            .map(|seq| (seq.seq_id, seq.cancelled.clone()))
            .unzip();
        // Only the leaving request may use the prompt cache, so the store
        // shows what it donates.
        sched.prompt_cache_seq_ctx.insert(ids[0], cache_ctx());
        crate::models::muse_glimmer::take_prefill_forwards();
        if leaves {
            crate::models::muse_glimmer::cancel_during_prefill_forward(2, flags[0].clone());
        }
        let BatchSchedulerAction::Prefill(id) = sched.decide_action() else {
            panic!("queued requests must schedule a prefill");
        };
        sched.execute_prefill_action(id);
        let forwards = crate::models::muse_glimmer::take_prefill_forwards();
        assert_eq!(forwards[..2], [10, 10]);
        if rows == 1 {
            let pieces = if leaves { 2 } else { 4 };
            assert_eq!(forwards.len(), pieces, "no piece after the cancel");
        }
        assert!(sched.prefill_queue.is_empty());
        assert!(sched.active_batch.is_empty());
        let stats = store.stats();
        assert_eq!((stats.entries, stats.snapshot_entries), (0, 0));
        // A burst's own caches are not the sequence's, so a finished one
        // stores no entry either: the donation declines it and counts that.
        // A cancelled request never gets that far.
        let obs = sched.batch_observability.snapshot();
        assert_eq!(
            obs.prompt_cache_reject_state_offset_mismatch,
            u64::from(!leaves),
            "rows {rows}, leaves {leaves}"
        );
        assert!(sched.prompt_cache_seq_ctx.is_empty());
        for id in ids {
            assert!(sched.engine.pool().get(id).is_none(), "{id} holds a slot");
        }
        assert_eq!(
            sched
                .batch_observability
                .sequences_completed
                .load(std::sync::atomic::Ordering::Relaxed),
            rows as u64
        );
        assert!(sched.speculative_drafter_slot.take().is_some());
        for (row, rx) in answers.iter().enumerate() {
            let events: Vec<_> = rx.try_iter().collect();
            let done = events
                .iter()
                .any(|event| matches!(event, GenerateEvent::Done(_)));
            let cancelled = leaves && row == 0;
            assert_eq!(done, !cancelled, "row {row} of {rows}");
            if cancelled {
                assert!(
                    events
                        .iter()
                        .all(|event| matches!(event, GenerateEvent::Error(_))),
                    "a cancelled request emits no token"
                );
            }
        }
    }
}

/// The rule stays off for every other DFlash target: a rectangular batched
/// cache needs one prompt length and one budget.
#[test]
fn mixed_length_qwen35_requests_keep_separate_bursts() {
    let _runtime = crate::initialize_runtime();
    let block_size = 15;
    let qwen = crate::models::qwen3_5_tests::two_layer_model();
    seed_qwen35_exactness_verdict(&qwen, block_size, true);
    let mut sched = scheduler(qwen, Some(missing_drafter_dflash_dispatch(block_size)));
    let [first, second] = prefill_two_mixed(&mut sched);
    assert!(receive_error(&first).contains("Drafter load failed"));
    assert_eq!(
        sched.prefill_queue.len(),
        1,
        "the second row waits its turn"
    );
    assert!(second.try_recv().is_err());
}
