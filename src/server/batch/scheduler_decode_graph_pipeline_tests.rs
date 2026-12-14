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

//! Pipelined decode graphs on a real checkpoint (issue #3669).
//!
//! A pipelined replay launches step n+1's graph, fed step n's tokens on the
//! device, before it reads step n's tokens. Rows that stop while step n+1 is
//! in flight (a length limit, a stop string, a cancellation) must leave the
//! same tokens, text and finish reason as the synchronous paths, and a row's
//! KV length must always be its committed tokens plus the one speculative
//! append the stored lookahead holds.
//!
//! Three arms run the same requests: pipelined replay (the default),
//! synchronous replay (`MLXCEL_DECODE_GRAPH_PIPELINE=0` with
//! `MLXCEL_DECODE_GRAPHS=always`, #3668) and the evaluated replayable
//! structure (`MLXCEL_DECODE_GRAPHS=eager`). All three build the same step
//! structure, so they must agree token for token.
//!
//! `#[ignore]`: needs the GPU and a checkpoint, as the parent module. Run with
//! `cargo test --profile test-fast --features cuda --lib decode_graphs_tests::pipeline -- --ignored --nocapture --test-threads=1`.

use super::*;

/// What a request ended with.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Finished {
    tokens: Vec<i32>,
    text: String,
    finish_reason: String,
    /// The streamed text pieces, in order.
    pieces: Vec<String>,
}

/// The pieces a request streamed and how it finished. Waits a bounded time
/// for a request streamed by an output thread.
fn collect_finished(rx: &mpsc::Receiver<GenerateEvent>) -> Finished {
    let mut pieces = Vec::new();
    loop {
        match rx.recv_timeout(std::time::Duration::from_secs(30)) {
            Ok(GenerateEvent::Token(text, _) | GenerateEvent::TokenWithLogprobs(text, _, _)) => {
                pieces.push(text);
            }
            Ok(GenerateEvent::Done(result)) => {
                return Finished {
                    tokens: result.generated_token_ids,
                    text: result.text,
                    finish_reason: result.finish_reason,
                    pieces,
                };
            }
            Ok(GenerateEvent::Error(err)) => panic!("generation error: {err}"),
            Ok(_) => {}
            Err(err) => panic!("request did not finish: {err}"),
        }
    }
}

struct Run {
    finished: Vec<Finished>,
    stats: Option<DecodeGraphStats>,
    /// Ticks after which a live row's KV length broke the invariant.
    kv_violations: Vec<String>,
    /// Row KV lengths checked, and how many of them held a speculative
    /// append (a stored lookahead covered the row).
    kv_checks: usize,
    kv_speculative: usize,
    /// Requests routed to the output thread, when the arm ran one.
    routed: Option<u64>,
}

#[derive(Default)]
struct KvCheck {
    violations: Vec<String>,
    checks: usize,
    speculative: usize,
}

/// Layer-0 KV length of `id`, from its layer state or its pool caches.
fn kv_len(sched: &mut BatchScheduler, id: SequenceId) -> Option<i32> {
    if let Some(layers) = sched.engine.pool().layer_state(id) {
        return layers.first().map(mlxcel_core::cache::LayerState::offset);
    }
    sched
        .engine
        .pool_mut()
        .get_caches_mut(id)
        .and_then(|caches| caches.first().map(|cache| cache.offset))
}

/// Every live row's KV holds its prompt and all but its last committed
/// token (the synchronous invariant), plus one speculative append when the
/// stored lookahead covers it.
fn check_kv(sched: &mut BatchScheduler, tick: usize, kv: &mut KvCheck) {
    let lookahead: Vec<SequenceId> = sched
        .decode_lookahead
        .as_ref()
        .map(|la| la.ids.clone())
        .unwrap_or_default();
    let rows: Vec<(SequenceId, usize)> = sched
        .active_batch
        .iter_sequences()
        .filter(|seq| !seq.state.is_finished() && !seq.generated_tokens.is_empty())
        .map(|seq| {
            (
                seq.seq_id,
                seq.prompt_tokens.len() + seq.generated_tokens.len() - 1,
            )
        })
        .collect();
    for (id, committed) in rows {
        let speculative = usize::from(lookahead.contains(&id));
        let len = kv_len(sched, id).expect("a live row has KV");
        kv.checks += 1;
        kv.speculative += speculative;
        if len as usize != committed + speculative {
            kv.violations.push(format!(
                "tick {tick}: row {id} holds {len} KV positions, expected {committed} + \
                 {speculative}"
            ));
        }
    }
}

/// Run one request per entry of `per_row` (its options), cancelling request
/// `cancel.0` after tick `cancel.1` when given.
fn run_rows(
    path: &std::path::Path,
    arm: &Arm,
    per_row: &[ServerGenerateOptions],
    cancel: Option<(usize, usize)>,
) -> Run {
    run_rows_with(path, arm, per_row, cancel, None)
}

/// [`run_rows`] with the given prompts instead of the generated ones.
fn run_rows_with(
    path: &std::path::Path,
    arm: &Arm,
    per_row: &[ServerGenerateOptions],
    cancel: Option<(usize, usize)>,
    given: Option<&[Vec<i32>]>,
) -> Run {
    let mut sched = scheduler(path, arm);
    let prompts = match given {
        Some(given) => given.to_vec(),
        None => prompts(&sched.tokenizer, per_row.len(), arm.filler_words),
    };
    let mut flags = Vec::new();
    let rxs: Vec<_> = prompts
        .iter()
        .zip(per_row)
        .map(|(prompt, options)| {
            let (tx, rx) = mpsc::channel();
            let flag = Arc::new(AtomicBool::new(false));
            flags.push(Arc::clone(&flag));
            sched.enqueue_request(
                "prompt".to_string(),
                Some(prompt.clone()),
                options.clone(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                tx,
                flag,
                true,
            );
            rx
        })
        .collect();
    let mut kv = KvCheck::default();
    let max_tokens = per_row.iter().map(|o| o.max_tokens).max().unwrap_or(0);
    for tick in 0..(max_tokens * 8 + 64 * per_row.len()) {
        if let Some((row, at)) = cancel
            && tick == at
        {
            flags[row].store(true, Ordering::Relaxed);
        }
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.prepare_admission();
                sched.execute_prefill(id);
            }
            BatchSchedulerAction::Decode(ids) => {
                sched.execute_decode_step(&ids);
                check_kv(&mut sched, tick, &mut kv);
            }
            BatchSchedulerAction::Idle => break,
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
    }
    let stats = sched.decode_graph_stats();
    let routed = sched.routed_requests();
    // Dropping the scheduler joins its output thread, if any, after every
    // record it was handed.
    drop(sched);
    let finished = rxs.iter().map(collect_finished).collect();
    Run {
        finished,
        routed,
        stats,
        kv_violations: kv.violations,
        kv_checks: kv.checks,
        kv_speculative: kv.speculative,
    }
}

/// The three arms of the module docs.
fn arms(capacity: usize) -> [(&'static str, Arm); 3] {
    let pipelined = Arm::new(DecodeGraphMode::Replay, capacity);
    let mut sync = Arm::new(DecodeGraphMode::ReplayAlways, capacity);
    sync.pipeline = false;
    let eager = Arm::new(DecodeGraphMode::Structure, capacity);
    [("pipelined", pipelined), ("sync", sync), ("eager", eager)]
}

/// Run `per_row` through every arm and require identical outcomes, no KV
/// invariant violation, and pipelined replays in the pipelined arm.
fn arms_agree(per_row: &[ServerGenerateOptions], cancel: Option<(usize, usize)>) {
    arms_agree_with(
        per_row,
        cancel,
        Arm::new(DecodeGraphMode::Replay, 4).filler_words,
    );
}

/// [`arms_agree`] with `filler_words` of filler in the shortest prompt.
fn arms_agree_with(
    per_row: &[ServerGenerateOptions],
    cancel: Option<(usize, usize)>,
    filler_words: usize,
) {
    let Some(path) = checkpoint() else {
        return;
    };
    // A power of two at least four, so three and five rows run padded.
    let capacity = per_row.len().next_power_of_two().max(4);
    let mut reference: Option<Vec<Finished>> = None;
    for (name, mut arm) in arms(capacity) {
        arm.filler_words = filler_words;
        let run = run_rows(&path, &arm, per_row, cancel);
        eprintln!("{name}: {:?}", run.stats);
        for (row, done) in run.finished.iter().enumerate() {
            eprintln!(
                "{name} row {row}: {} tokens, finish {}",
                done.tokens.len(),
                done.finish_reason
            );
        }
        assert!(
            run.kv_violations.is_empty(),
            "{name}: KV length broke the invariant: {:?}",
            &run.kv_violations[..run.kv_violations.len().min(8)]
        );
        if name == "pipelined" {
            let stats = run.stats.expect("decode graphs are on");
            assert!(
                stats.pipelined_replays > 0,
                "the pipelined arm pipelined replays ({stats:?})"
            );
            assert!(
                run.kv_speculative > 0 && run.kv_checks > run.kv_speculative,
                "the invariant was checked with and without a step in flight ({} checks, {} \
                 speculative)",
                run.kv_checks,
                run.kv_speculative
            );
        }
        match &reference {
            None => reference = Some(run.finished),
            Some(expected) => {
                for (row, (got, want)) in run.finished.iter().zip(expected).enumerate() {
                    assert_eq!(got, want, "{name} row {row} differs from the pipelined arm");
                }
            }
        }
    }
}

fn row_options(max_tokens: usize) -> ServerGenerateOptions {
    options(max_tokens)
}

/// Rows reach their length limit on different steps, so each one stops while
/// the next step of the others is in flight, and the batch shrinks to one
/// row and then to none.
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn rows_that_stop_with_the_next_step_in_flight_match_the_synchronous_path() {
    let per_row: Vec<_> = [17, 30, 44, 64].into_iter().map(row_options).collect();
    arms_agree(&per_row, None);
}

/// A stop string is matched on the host after the token is committed, with
/// the row's next step already launched. One row also honours the end of
/// sequence (it does not set `ignore_eos`), so its draw carries no EOS bias.
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_stop_string_with_the_next_step_in_flight_matches_the_synchronous_path() {
    let mut per_row: Vec<_> = [48, 48, 48, 48].into_iter().map(row_options).collect();
    per_row[1].stop_sequences = Some(vec![" and".to_string()]);
    per_row[2].stop_sequences = Some(vec![".".to_string()]);
    per_row[3].ignore_eos = false;
    arms_agree(&per_row, None);
}

/// A client that disconnects mid-decode is finished while the next step of
/// every row is in flight; the others continue.
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_cancellation_with_the_next_step_in_flight_matches_the_synchronous_path() {
    let per_row: Vec<_> = [40, 40, 40].into_iter().map(row_options).collect();
    arms_agree(&per_row, Some((1, 20)));
}

/// A single row runs the pipeline too, including its terminal length step.
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_single_row_pipelines_to_its_length_limit() {
    arms_agree(&[row_options(37)], None);
}

/// Eight rows (bucket 8) and five rows padded to eight.
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn eight_and_padded_rows_pipeline_what_they_evaluate() {
    let per_row: Vec<_> = (0..8).map(|i| row_options(40 + 3 * i)).collect();
    arms_agree(&per_row, None);
    let per_row: Vec<_> = (0..5).map(|_| row_options(48)).collect();
    arms_agree(&per_row, None);
}

/// Prompts of about a thousand tokens whose rows stop on different steps
/// past 1024 tokens: on Gemma 4 with paged sliding state the sliding
/// windows have retired head blocks when a row's teardown unwinds two
/// speculative appends, which must bring the window start back exactly
/// (`MLXCEL_DECODE_GRAPHS_MODEL` selects the checkpoint).
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn rows_that_stop_after_the_window_slid_match_the_synchronous_path() {
    let per_row: Vec<_> = [120, 150, 180].into_iter().map(row_options).collect();
    arms_agree_with(&per_row, None, 900);
}

/// A stored lookahead whose pipelined replay is still in flight is waited
/// for when it is torn down unread (an admission, a preemption, a
/// completion), so a failure of that launch is counted against the step that
/// caused it instead of surfacing in an unrelated evaluation later. The
/// injected failure stands in for a CUDA error on the readback event.
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_discarded_in_flight_replay_is_waited_for_and_its_failure_counted() {
    let Some(path) = checkpoint() else {
        return;
    };
    let arm = Arm::new(DecodeGraphMode::Replay, 4);
    let mut sched = scheduler(&path, &arm);
    let prompts = prompts(&sched.tokenizer, 2, arm.filler_words);
    let _rxs: Vec<_> = prompts
        .iter()
        .map(|prompt| enqueue(&mut sched, prompt, options(64)))
        .collect();
    let mut in_flight = false;
    for tick in 0..256 {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.discard_lookahead();
                sched.execute_prefill(id);
            }
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            other => panic!("unexpected scheduler action {other:?} at tick {tick}"),
        }
        sched.finalize_completed();
        in_flight = sched.decode_lookahead.as_ref().is_some_and(|la| {
            matches!(
                la.read,
                super::super::graph_pipeline::LookaheadRead::Graph(
                    mlxcel_core::engine::StepTokens::Pending(_)
                )
            )
        });
        if in_flight
            && sched
                .decode_graph_stats()
                .is_some_and(|s| s.pipelined_replays > 4)
        {
            break;
        }
    }
    assert!(in_flight, "a pipelined replay was left in flight");
    assert_eq!(sched.consecutive_decode_eval_failures, 0);
    let _failure =
        super::super::decode_tick::inject_lookahead_read_failure("injected readback failure");
    sched.discard_lookahead();
    assert!(sched.decode_lookahead.is_none());
    assert_eq!(
        sched.consecutive_decode_eval_failures, 1,
        "the discard waited for the in-flight replay and counted its failure"
    );
    // The speculative append was unwound: every row is back at the
    // synchronous invariant.
    let mut kv = KvCheck::default();
    check_kv(&mut sched, 0, &mut kv);
    assert!(
        kv.checks > 0 && kv.violations.is_empty(),
        "{:?}",
        kv.violations
    );
}

/// A row that joins the pipeline only on a graph tick (pool-backed layer
/// state, Gemma 4) is never primed eagerly: when an armed tick's step turns
/// out not to be a graph step (here the bucket is over a cap set after the
/// tick was routed, as a capture over the byte cap does), no lookahead is
/// stored for it. A row the eager pipeline accepts (Llama) still primes the
/// ordinary way. Run with `MLXCEL_DECODE_GRAPHS_MODEL` on a Gemma 4
/// checkpoint to exercise the refusal.
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn an_armed_tick_that_is_not_a_graph_step_does_not_prime_a_graph_only_row_eagerly() {
    let Some(path) = checkpoint() else {
        return;
    };
    let arm = Arm::new(DecodeGraphMode::Replay, 4);
    let mut sched = scheduler(&path, &arm);
    let prompts = prompts(&sched.tokenizer, 2, arm.filler_words);
    let _rxs: Vec<_> = prompts
        .iter()
        .map(|prompt| enqueue(&mut sched, prompt, options(64)))
        .collect();
    let mut ids = Vec::new();
    for tick in 0..64 {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.discard_lookahead();
                sched.execute_prefill(id);
            }
            BatchSchedulerAction::Decode(decode) => {
                sched.execute_decode_step(&decode);
                if decode.len() == 2 {
                    ids = decode;
                    break;
                }
            }
            other => panic!("unexpected scheduler action {other:?} at tick {tick}"),
        }
        sched.finalize_completed();
    }
    assert_eq!(ids.len(), 2, "both rows decode");
    sched.discard_lookahead();
    // Graphs that no longer accept a two-row bucket.
    sched
        .engine
        .enable_decode_graphs(DecodeGraphMode::Replay, Some(1));
    let graph_only = ids.iter().any(|&id| !sched.engine.can_unwind_lookahead(id));
    sched.arm_decode_graphs(true);
    sched.maybe_prime_lookahead(&ids);
    sched.arm_decode_graphs(false);
    if graph_only {
        assert!(
            sched.decode_lookahead.is_none(),
            "a graph-only row was primed on the eager structure"
        );
    } else {
        assert!(
            sched.decode_lookahead.as_ref().is_some_and(|la| matches!(
                la.read,
                super::super::graph_pipeline::LookaheadRead::Lazy
            )),
            "an eager-eligible row primes the ordinary way"
        );
    }
    let mut kv = KvCheck::default();
    check_kv(&mut sched, 0, &mut kv);
    assert!(kv.violations.is_empty(), "{:?}", kv.violations);
}

/// What a staggered-arrival run left.
struct ArrivalRun {
    finished: Vec<Finished>,
    joins: usize,
    admission_teardowns: u64,
    kv: KvCheck,
    /// Pool slab addresses when the first late row arrived, and at the end.
    slabs: (Vec<usize>, Vec<usize>),
    budgeted_steps: u64,
}

/// Run one request per entry of `per_row`, enqueuing row `i` before tick
/// `arrivals[i]`, through the run loop's arms: the Prefill arm prepares the
/// stored lookahead for the admission (`prepare_admission`), and with
/// `budget` set the budgeted planner's steps run as the run loop runs them.
fn run_arrivals(
    path: &std::path::Path,
    arm: &Arm,
    join: bool,
    budget: Option<usize>,
    per_row: &[ServerGenerateOptions],
    arrivals: &[usize],
) -> ArrivalRun {
    let mut sched = scheduler(path, arm);
    sched.admission_join = join;
    sched.max_num_batched_tokens = budget;
    let prompts = prompts(&sched.tokenizer, per_row.len(), arm.filler_words);
    let mut rxs: Vec<Option<mpsc::Receiver<GenerateEvent>>> =
        (0..per_row.len()).map(|_| None).collect();
    let mut kv = KvCheck::default();
    let mut slabs_before = Vec::new();
    let first_late = arrivals.iter().copied().filter(|&a| a > 0).min();
    let max_tokens = per_row.iter().map(|o| o.max_tokens).max().unwrap_or(0);
    let last_arrival = arrivals.iter().copied().max().unwrap_or(0);
    for tick in 0..(last_arrival + max_tokens * 8 + 64 * per_row.len()) {
        for (row, &at) in arrivals.iter().enumerate() {
            if at == tick {
                if Some(at) == first_late {
                    slabs_before = slab_addresses(&sched);
                }
                rxs[row] = Some(enqueue(&mut sched, &prompts[row], per_row[row].clone()));
            }
        }
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.prepare_admission();
                sched.execute_prefill_action(id);
            }
            BatchSchedulerAction::Decode(ids) => {
                sched.execute_decode_step(&ids);
                check_kv(&mut sched, tick, &mut kv);
            }
            BatchSchedulerAction::BudgetedStep(ids) => {
                sched.execute_budgeted_step(&ids);
                check_kv(&mut sched, tick, &mut kv);
            }
            BatchSchedulerAction::Idle if tick < last_arrival => {}
            BatchSchedulerAction::Idle => break,
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
    }
    let slabs_after = slab_addresses(&sched);
    let snapshot = sched.batch_observability.snapshot();
    let joins = sched.admission_joins;
    drop(sched);
    let finished = rxs
        .iter()
        .map(|rx| collect_finished(rx.as_ref().expect("every row arrived")))
        .collect();
    ArrivalRun {
        finished,
        joins,
        admission_teardowns: snapshot.decode_lookahead_admission_teardowns,
        kv,
        slabs: (slabs_before, slabs_after),
        budgeted_steps: snapshot.budgeted_steps_processed,
    }
}

/// Rows arrive while the others decode on the pipeline: each admission
/// keeps the in-flight step, which runs with the old membership, and the
/// new row joins at the step after next. Nothing is torn down, every row's
/// KV stays at its committed tokens plus the stored lookahead's append, the
/// pool slabs stay in place, and the tokens are those of the run that tears
/// the pipeline down at each admission. Run with and without a per-step
/// token budget (`--max-num-batched-tokens`, #3670).
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn an_admission_during_the_pipeline_joins_at_the_step_after_next() {
    let Some(path) = checkpoint() else {
        return;
    };
    let per_row: Vec<_> = [48, 48, 40, 32].into_iter().map(row_options).collect();
    let arrivals = [0, 0, 14, 27];
    for budget in [None, Some(256)] {
        let arm = Arm::new(DecodeGraphMode::Replay, 4);
        let joined = run_arrivals(&path, &arm, true, budget, &per_row, &arrivals);
        let torn = run_arrivals(&path, &arm, false, budget, &per_row, &arrivals);
        eprintln!(
            "budget {budget:?}: joined {} joins, {} admission teardowns, {} budgeted steps; \
             teardown arm {} joins, {} admission teardowns",
            joined.joins,
            joined.admission_teardowns,
            joined.budgeted_steps,
            torn.joins,
            torn.admission_teardowns
        );
        assert!(
            joined.joins >= 2,
            "both late rows joined ({} joins, budget {budget:?})",
            joined.joins
        );
        assert_eq!(
            joined.admission_teardowns, 0,
            "no admission tore the pipeline down (budget {budget:?})"
        );
        assert_eq!(torn.joins, 0, "the teardown arm joined nothing");
        // Without a budget the queued prompt reaches the Prefill arm with the
        // lookahead stored, which tears it down. With one, the queued prompt
        // makes the step's decode unsafe for the lookahead first, so the
        // decode tick unwinds it before any admission sees it.
        if budget.is_none() {
            assert!(
                torn.admission_teardowns > 0,
                "the teardown arm tore down at admissions"
            );
        }
        if budget.is_some() {
            assert!(joined.budgeted_steps > 0, "the budget engaged");
        }
        for (name, run) in [("joined", &joined), ("teardown", &torn)] {
            assert!(
                run.kv.violations.is_empty(),
                "{name}: KV length broke the invariant: {:?}",
                &run.kv.violations[..run.kv.violations.len().min(8)]
            );
        }
        assert!(
            joined.kv.speculative > 0,
            "the invariant was checked with a step in flight"
        );
        assert!(joined.slabs.0.iter().all(|&a| a != 0));
        assert_eq!(
            joined.slabs.0, joined.slabs.1,
            "a pool slab moved across the admissions"
        );
        for (row, (got, want)) in joined.finished.iter().zip(&torn.finished).enumerate() {
            assert_eq!(
                got, want,
                "row {row} differs between the join and the teardown (budget {budget:?})"
            );
        }
    }
}

/// Rows that end on their own end-of-sequence token, with the next step in
/// flight, match the synchronous paths. The prompts are chat turns that
/// ask for a one-line answer, so the model ends its turn well within the
/// budget.
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_natural_end_of_sequence_with_the_next_step_in_flight_matches_the_synchronous_path() {
    let Some(path) = checkpoint() else {
        return;
    };
    // One-sentence answers: long enough for the step graphs to be captured
    // and replayed, short enough to end well within the budget.
    let questions = [
        "In one short sentence, why is the sky blue?",
        "In one short sentence, what does a bee do?",
        "In one short sentence, what is a prime number?",
    ];
    let per_row: Vec<_> = questions
        .iter()
        .map(|_| {
            let mut o = row_options(96);
            o.ignore_eos = false;
            o
        })
        .collect();
    let capacity = 4;
    let mut reference: Option<Vec<Finished>> = None;
    for (name, arm) in arms(capacity) {
        let sched = scheduler(&path, &arm);
        let prompts: Vec<Vec<i32>> = questions
            .iter()
            .map(|q| chat_prompt(&sched.tokenizer, q))
            .collect();
        drop(sched);
        let run = run_rows_with(&path, &arm, &per_row, None, Some(&prompts));
        assert!(
            run.kv_violations.is_empty(),
            "{name}: {:?}",
            run.kv_violations
        );
        for (row, done) in run.finished.iter().enumerate() {
            eprintln!(
                "{name} row {row}: {} tokens, finish {}: {:?}",
                done.tokens.len(),
                done.finish_reason,
                done.text
            );
        }
        if name == "pipelined" {
            assert!(
                run.finished
                    .iter()
                    .any(|d| d.finish_reason == "stop" && d.tokens.len() < 96),
                "a row ended on its end of sequence"
            );
            assert!(run.stats.is_some_and(|s| s.pipelined_replays > 0));
        }
        match &reference {
            None => reference = Some(run.finished),
            Some(expected) => assert_eq!(&run.finished, expected, "{name} differs"),
        }
    }
}

/// Whether the checkpoint's tokenizer speaks the Llama 3 chat format that
/// [`chat_prompt`] renders.
fn llama3_chat(tokenizer: &MlxcelTokenizer) -> bool {
    tokenizer
        .encode_with_special("<|start_header_id|>", false, true)
        .is_ok_and(|ids| ids.len() == 1)
}

/// A Llama 3 chat turn for `question`.
fn chat_prompt(tokenizer: &MlxcelTokenizer, question: &str) -> Vec<i32> {
    let text = format!(
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{question}<|eot_id|>\
         <|start_header_id|>assistant<|end_header_id|>\n\n"
    );
    tokenizer
        .encode_with_special(&text, false, true)
        .expect("tokenize")
        .into_iter()
        .map(|t| t as i32)
        .collect()
}

/// Four concurrent requests whose replies carry multi-byte UTF-8 stream the
/// same pieces, text and finish whether the scheduler thread or the output
/// thread detokenizes them (#3669 item 3).
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn four_concurrent_multibyte_requests_stream_the_same_on_the_output_thread() {
    let Some(path) = checkpoint() else {
        return;
    };
    let questions = [
        "한국어로 바다에 대한 짧은 시를 써 주세요.",
        "日本語で富士山について二文で説明してください。",
        "Écris deux phrases en français sur le café, avec des emoji.",
        "Напиши два предложения по-русски о зиме и добавь эмодзи.",
    ];
    let per_row: Vec<_> = questions.iter().map(|_| row_options(40)).collect();
    let mut runs = Vec::new();
    for output_thread in [false, true] {
        let mut arm = Arm::new(DecodeGraphMode::Replay, 4);
        arm.output_thread = output_thread;
        let sched = scheduler(&path, &arm);
        if !llama3_chat(&sched.tokenizer) {
            eprintln!("skipped: the prompts use the Llama 3 chat format");
            return;
        }
        let prompts: Vec<Vec<i32>> = questions
            .iter()
            .map(|q| chat_prompt(&sched.tokenizer, q))
            .collect();
        drop(sched);
        runs.push(run_rows_with(&path, &arm, &per_row, None, Some(&prompts)));
    }
    let (scheduler_thread, output_thread) = (&runs[0], &runs[1]);
    assert_eq!(output_thread.routed, Some(4), "every request was routed");
    let multibyte = scheduler_thread
        .finished
        .iter()
        .filter(|d| d.pieces.iter().any(|p| !p.is_ascii()))
        .count();
    assert!(multibyte >= 2, "replies carry multi-byte text");
    for (row, (got, want)) in output_thread
        .finished
        .iter()
        .zip(&scheduler_thread.finished)
        .enumerate()
    {
        assert_eq!(got.pieces.concat(), got.text, "row {row} streamed its text");
        assert_eq!(got, want, "row {row} differs on the output thread");
    }
}

/// Warm a real two-row graph first. A fresh capture does not replay, so
/// injecting before warm-up would not identify which prime consumed it.
#[cfg(feature = "test-utils")]
fn check_prime_failure(steady: bool) {
    let Some(path) = checkpoint() else {
        return;
    };
    let arm = Arm::new(DecodeGraphMode::Replay, 4);
    let mut sched = scheduler(&path, &arm);
    sched.engine.pool_mut().set_paged_block_budget(Some(4096));
    let prompts = prompts(&sched.tokenizer, 2, arm.filler_words);
    let enqueue_pair = |sched: &mut BatchScheduler, limit| {
        prompts
            .iter()
            .map(|prompt| enqueue(sched, prompt, options(limit)))
            .collect::<Vec<_>>()
    };
    // Finish a separate pair so the first decode of the next pair can
    // replay the same bucket. Do not synthesize a prime by discarding an
    // in-flight step: that bypasses the scheduler's bootstrap path.
    let warm = enqueue_pair(&mut sched, 16);
    for _ in 0..64 {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.prepare_admission();
                sched.execute_prefill(id);
            }
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::Idle => break,
            other => panic!("unexpected warm-up action {other:?}"),
        }
        sched.finalize_completed();
    }
    for rx in warm {
        assert_eq!(collect_finished(&rx).tokens.len(), 16);
    }
    assert!(sched.decode_graph_stats().unwrap().pipelined_replays > 0);
    assert!(sched.decode_lookahead.is_none());
    // The lazy pool reports blocks usable across all layers, rounded down
    // to a layer multiple. Measure the empty pool before the pair under test.
    let empty_budget = |sched: &BatchScheduler| {
        let pool = sched.engine.pool();
        assert_eq!(pool.paged_pool_ref().unwrap().live_block_count(), 0);
        pool.free_paged_block_budget().unwrap()
    };
    let free = empty_budget(&sched);

    let rxs = enqueue_pair(&mut sched, 64);
    for _ in 0..2 {
        let BatchSchedulerAction::Prefill(id) = sched.decide_action() else {
            panic!("expected a fresh prefill");
        };
        sched.prepare_admission();
        sched.execute_prefill(id);
        sched.finalize_completed();
    }
    let BatchSchedulerAction::Decode(ids) = sched.decide_action() else {
        panic!("expected the first decode after prefill");
    };
    assert_eq!(ids.len(), 2);
    assert!(sched.decode_lookahead.is_none());
    if steady {
        sched.execute_decode_step(&ids);
        sched.finalize_completed();
        let pending = sched.decode_lookahead.as_ref().expect("pending prime");
        assert_eq!(pending.ids, ids);
        assert!(matches!(
            pending.read,
            super::super::graph_pipeline::LookaheadRead::Graph(
                mlxcel_core::engine::StepTokens::Pending(_)
            )
        ));
    }
    sched
        .engine
        .decode_graphs_mut()
        .unwrap()
        .fail_next_launch_for_test();
    sched.execute_decode_step(&ids);
    assert!(!sched.engine.decode_graphs().unwrap().replaying());
    assert!(sched.decode_lookahead.is_none());
    for id in ids {
        if let Some(seq) = sched.active_batch.get(id) {
            let committed = seq.prompt_tokens.len() + seq.generated_tokens.len() - 1;
            assert_eq!(kv_len(&mut sched, id), Some(committed as i32));
        }
    }
    sched.finalize_completed();
    assert_eq!(empty_budget(&sched), free);
    for rx in rxs {
        assert!(rx.try_iter().any(
            |event| matches!(event, GenerateEvent::Error(msg) if msg.contains("inference backend"))
        ));
    }
}

#[cfg(feature = "test-utils")]
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_graph_failure_in_the_steady_prime_fails_the_rows_and_unwinds() {
    check_prime_failure(true);
}

#[cfg(feature = "test-utils")]
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_graph_failure_in_the_post_prefill_prime_fails_the_rows_and_unwinds() {
    check_prime_failure(false);
}
