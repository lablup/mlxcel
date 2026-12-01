//! `ignore_eos` reaching the scheduler (#3386).
//!
//! The tiny Gemma 3 fixture samples its EOS on the very first decode step, so
//! a request that does NOT ignore EOS finishes after one token with
//! `finish_reason == "stop"`, while the same request with `ignore_eos` decodes
//! the whole `max_tokens` budget and reports `"length"`. That contrast is the
//! whole point of the flag, and it is what a benchmark relies on when it sets
//! `ignore_eos` to fix its decode length.
//!
//! Before #3386 the OpenAI-compatible routes dropped the request field, so the
//! only way to reach this state was the server-wide `--ignore-eos`. These tests
//! pin the scheduler half of the contract; the route half (the field surviving
//! deserialization and reaching the built options) is pinned in
//! `src/server/routes/completions.rs`.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use super::*;
use crate::server::model_provider::{GenerateEvent, GenerationResult};

/// Enough steps for the fixture to hit EOS and for an ignoring request to
/// exhaust its budget; both stay well under the driver's iteration cap.
const MAX_TOKENS: usize = 4;

fn enqueue(sched: &mut BatchScheduler, ignore_eos: bool) -> mpsc::Receiver<GenerateEvent> {
    let mut opts = super::scheduler_model_owned_cache_tests::options();
    opts.prompt_cache_ctx = None;
    opts.max_tokens = MAX_TOKENS;
    opts.ignore_eos = ignore_eos;
    let (tx, rx) = mpsc::channel();
    sched.enqueue_request(
        "prompt".to_string(),
        Some(super::scheduler_model_owned_cache_tests::prompt(4)),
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

/// Drive the scheduler to quiescence and return the one request's result.
fn run_one(sched: &mut BatchScheduler, rx: &mpsc::Receiver<GenerateEvent>) -> GenerationResult {
    for _ in 0..64 {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.discard_lookahead();
                sched.execute_prefill(id);
            }
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::Idle => break,
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
        if sched.active_batch.is_empty() && sched.prefill_queue.is_empty() {
            break;
        }
    }
    loop {
        match rx.recv_timeout(Duration::from_secs(5)) {
            Ok(GenerateEvent::Done(result)) => return result,
            Ok(GenerateEvent::Error(err)) => panic!("unexpected generation error: {err}"),
            Ok(_) => {}
            Err(err) => panic!("generation did not finish: {err}"),
        }
    }
}

#[test]
fn a_request_that_does_not_ignore_eos_stops_at_the_first_end_of_sequence() {
    let store = super::scheduler_model_owned_cache_tests::test_store();
    let mut sched = super::scheduler_model_owned_cache_tests::scheduler(store);

    let rx = enqueue(&mut sched, false);
    let result = run_one(&mut sched, &rx);

    assert_eq!(
        result.finish_reason, "stop",
        "the fixture emits EOS immediately, so a non-ignoring request stops"
    );
    assert!(
        result.generated_token_ids.len() < MAX_TOKENS,
        "stopping on EOS must cut the budget short, got {:?}",
        result.generated_token_ids
    );
}

#[test]
fn ignore_eos_runs_to_the_token_budget_and_reports_length() {
    let store = super::scheduler_model_owned_cache_tests::test_store();
    let mut sched = super::scheduler_model_owned_cache_tests::scheduler(store);

    let rx = enqueue(&mut sched, true);
    let result = run_one(&mut sched, &rx);

    assert_eq!(
        result.generated_token_ids.len(),
        MAX_TOKENS,
        "ignore_eos must suppress the EOS the fixture emits on step one, got {:?}",
        result.generated_token_ids
    );
    assert_eq!(
        result.finish_reason, "length",
        "a request that exhausts its budget reports length, not stop"
    );
}
