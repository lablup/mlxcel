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
    let mut sched = scheduler(path, arm);
    let prompts = prompts(&sched.tokenizer, per_row.len(), arm.filler_words);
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
                sched.discard_lookahead();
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
    let finished = rxs
        .iter()
        .map(|rx| {
            rx.try_iter()
                .find_map(|event| match event {
                    GenerateEvent::Done(result) => Some(Finished {
                        tokens: result.generated_token_ids,
                        text: result.text,
                        finish_reason: result.finish_reason,
                    }),
                    GenerateEvent::Error(err) => panic!("generation error: {err}"),
                    _ => None,
                })
                .expect("request finished")
        })
        .collect();
    Run {
        finished,
        stats: sched.decode_graph_stats(),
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
