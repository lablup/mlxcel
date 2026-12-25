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

//! A speculative burst ends a row as soon as its request does (#4403): the
//! finish step runs after every round, so a stop string, a bound or a loop
//! costs no round past the one that completed it, a window every client left
//! runs no prefill, and a request that draws nothing from the global key
//! sequence leaves it to the rows that do. A stopped row of a window is
//! answered in that round too, and a burst that fails counts the tokens it had
//! sent (#4453).
//!
//! The drafters propose one fixed token, so a round commits one token unless a
//! test asks for the token the fixture repeats.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, mpsc};

use mlxcel_core::MlxArray;
use mlxcel_core::drafter::{Drafter, DrafterError, DrafterKind, SharedKv};
use mlxcel_core::generate::SamplingConfig;
use mlxcel_core::loop_detection::LoopDetectionConfig;

use super::scheduler_burst_cancel_tests::{
    Leaving, TickSlice, WrongDrafter, enqueue_chat, glimmer, glimmer_drafter, qwen, result, tick,
};
use super::scheduler_burst_prompt_end_tests::{mellum, serve, stored};
use super::scheduler_dflash_routing_tests::{enqueue_for, scheduler_over};
use super::scheduler_model_owned_cache_tests::prompt;
use super::*;
use crate::models::prefill_test_support::{cancel_during_prefill_forward, take_prefill_forwards};
use crate::server::batch::speculative_burst::{BurstContext, try_run_burst_batched};
use crate::server::batch::speculative_burst_tests::make_test_sequence;
use crate::server::model_provider::{GenerateEvent, GenerationResult, StopKind};

const BUDGET: usize = 40;
const CANCELLED: &str = "Request cancelled: client disconnected";

fn wrong(leaving: Leaving) -> Box<dyn Drafter> {
    Box::new(WrongDrafter(leaving))
}

/// A drafter that fails once the prefill is over: at its bind, or at its first
/// draft.
struct Broken {
    muse: bool,
    at_bind: bool,
}

impl Drafter for Broken {
    fn bind(&mut self, _: &dyn LanguageModel) -> Result<(), DrafterError> {
        if self.at_bind {
            return Err(DrafterError::BindFailed {
                reason: "scripted".to_string(),
            });
        }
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
        self.muse.then_some(&[0, 1])
    }
    fn draft_block(
        &mut self,
        _: i32,
        _: Option<&MlxArray>,
        _: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        Err(DrafterError::DraftFailed {
            reason: "scripted".to_string(),
        })
    }
    fn is_muse_assistant(&self) -> bool {
        self.muse
    }
    fn drafts_rows(&self) -> bool {
        self.muse
    }
    fn sanitize(&mut self, _: &mut mlxcel_core::weights::WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }
}

/// One request of a test burst.
#[derive(Clone)]
struct Request {
    prompt: Vec<i32>,
    stop: Option<String>,
    max_tokens: usize,
    eos: Vec<i32>,
    logprobs: bool,
    loop_detection: LoopDetectionConfig,
    /// The server's `--max-kv-size`, for the single-request bursts.
    max_kv_size: Option<usize>,
}

impl Request {
    fn sampling(&self) -> SamplingConfig {
        SamplingConfig {
            stop_token_ids: self.eos.clone(),
            loop_detection: self.loop_detection,
            ..SamplingConfig::greedy()
        }
    }
}

fn request(prompt: &[i32]) -> Request {
    Request {
        prompt: prompt.to_vec(),
        stop: None,
        max_tokens: BUDGET,
        eos: Vec::new(),
        logprobs: false,
        loop_detection: LoopDetectionConfig::disabled(),
        max_kv_size: None,
    }
}

/// What a client saw: every token event, then the result.
struct Answer {
    /// `(text, token id, tokens so far, logprob)` of each token event.
    events: Vec<(String, Option<i32>, Option<usize>, Option<f32>)>,
    result: GenerationResult,
}

fn answer(rx: &mpsc::Receiver<GenerateEvent>) -> Answer {
    let mut events = Vec::new();
    for event in rx.try_iter() {
        match event {
            GenerateEvent::Token(text, meta) => {
                events.push((text, meta.token_id, meta.decoded, None));
            }
            GenerateEvent::TokenWithLogprobs(text, meta, lp) => {
                events.push((text, meta.token_id, meta.decoded, Some(lp.logprob)));
            }
            GenerateEvent::Done(result) => {
                assert_eq!(rx.try_iter().count(), 0, "nothing follows the result");
                return Answer { events, result };
            }
            GenerateEvent::Error(error) => panic!("burst failed: {error}"),
            _ => {}
        }
    }
    panic!("the burst did not answer the request");
}

/// The bursts whose rounds all run in one scheduler tick, one request each.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Single {
    QwenDflash,
    GlimmerDflash,
    MellumMtp,
}

/// The same for windows of requests.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Window {
    GlimmerRows,
    QwenEqualLength,
    GemmaMtp,
}

/// Serve `req` as one burst of the scheduler. Returns the answer and the draft
/// calls made.
fn serve_single(path: Single, req: &Request, leaving: Leaving) -> (Answer, usize) {
    let calls = leaving.calls();
    let _env = (path == Single::MellumMtp).then(|| TickSlice::set("0"));
    let mut sched = match path {
        Single::QwenDflash => qwen(),
        Single::GlimmerDflash => glimmer(),
        Single::MellumMtp => serve(mellum(), true, 512).0,
    };
    sched.max_kv_size = req.max_kv_size;
    let _ = sched.speculative_drafter_slot.take();
    let drafter = match path {
        Single::GlimmerDflash => glimmer_drafter(leaving),
        _ => wrong(leaving),
    };
    sched.speculative_drafter_slot.restore_unused(drafter);
    sched.tokenizer = Arc::new(crate::tokenizer::MlxcelTokenizer::stub_all_byte_fallback());
    let rx = enqueue_for(&mut sched, &req.prompt, req.sampling(), req.max_tokens);
    let id = sched.prefill_queue.iter().next().expect("queued").seq_id;
    let seq = sched.prefill_queue.get_mut(id).expect("queued");
    seq.stop_matcher = StopMatcher::new(req.stop.clone());
    seq.logprobs_config.enabled = req.logprobs;
    tick(&mut sched);
    assert!(sched.active_batch.is_empty(), "{path:?}: a burst served it");
    assert!(sched.engine.pool().get(id).is_none(), "{id} holds a slot");
    assert!(
        sched.speculative_drafter_slot.take().is_some(),
        "{path:?}: the drafter is back for the next burst"
    );
    (answer(&rx), calls.load(Ordering::Relaxed))
}

/// The queued sequence of `req`, its channel and its cancel flag.
fn sequence(row: usize, req: &Request) -> (SequenceInfo, mpsc::Receiver<GenerateEvent>) {
    let (mut seq, rx) = make_test_sequence();
    seq.seq_id = SequenceId::from_raw(4403 + row as u64);
    seq.prompt_tokens = req.prompt.clone();
    seq.max_tokens = req.max_tokens;
    seq.sampling = req.sampling();
    seq.stop_matcher = StopMatcher::new(req.stop.clone());
    (seq, rx)
}

/// The drafter of a window's fixture.
fn window_drafter(path: Window, leaving: Leaving) -> Box<dyn Drafter> {
    match path {
        Window::GlimmerRows => glimmer_drafter(leaving),
        _ => wrong(leaving),
    }
}

/// Run `rows` as one window of `path` with `drafter`.
fn run_window(
    path: Window,
    rows: Vec<SequenceInfo>,
    drafter: Box<dyn Drafter>,
) -> Vec<crate::server::batch::speculative_burst::BatchedBurstRow> {
    let (ended, kept) = run_window_with(path, rows, drafter);
    assert!(kept, "{path:?}: the drafter is back for the next burst");
    ended
}

/// [`run_window`] that also says whether the drafter came back.
fn run_window_with(
    path: Window,
    rows: Vec<SequenceInfo>,
    drafter: Box<dyn Drafter>,
) -> (
    Vec<crate::server::batch::speculative_burst::BatchedBurstRow>,
    bool,
) {
    let mut sched = match path {
        Window::GlimmerRows => glimmer(),
        Window::QwenEqualLength => qwen(),
        Window::GemmaMtp => scheduler_over(
            LoadedModel::Gemma4(
                crate::models::gemma4_tests::build_synthetic_wrapper_with_distinct_replies(),
            ),
            Some(crate::server::SpeculativeDispatch::Mtp {
                draft_model_path: "/nonexistent/mlxcel-4403/must-not-load-drafter".into(),
                block_size: 3,
                block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
                user_requested_explicit_kind: true,
            }),
        ),
    };
    sched.speculative_drafter_slot.restore_unused(drafter);
    let tokenizer = crate::tokenizer::MlxcelTokenizer::stub_all_byte_fallback();
    let dispatch = sched.speculative_dispatch.clone();
    let Ok(ended) = try_run_burst_batched(
        BurstContext {
            layer_state: None,
            classic_handoff: false,
            model: sched.engine.model(),
            tokenizer: &tokenizer,
            drafter_slot: &mut sched.speculative_drafter_slot,
            dispatch: &dispatch,
            profile_probe_rounds: 0,
            prefill_chunk_size: 512.into(),
            prefill_boundary: PrefillSplits::NONE,
            context_bound: Default::default(),
            prefill_boundaries: Vec::new(),
            prefill_capture: None,
        },
        rows,
    ) else {
        panic!("{path:?}: the window must not go back to classic decode");
    };
    let kept = sched.speculative_drafter_slot.take().is_some();
    (ended.rows, kept)
}

fn serve_window(path: Window, requests: &[Request], leaving: Leaving) -> (Vec<Answer>, usize) {
    let calls = leaving.calls();
    let (rows, answers): (Vec<_>, Vec<_>) = requests
        .iter()
        .enumerate()
        .map(|(row, req)| sequence(row, req))
        .unzip();
    let ended = run_window(path, rows, window_drafter(path, leaving));
    let answers: Vec<Answer> = answers.iter().map(answer).collect();
    for end in &ended {
        // A row window reports its rows in the order they end.
        let row = (0..answers.len())
            .find(|&row| end.seq_id == SequenceId::from_raw(4403 + row as u64))
            .expect("a row of the window");
        let ids = &answers[row].result.generated_token_ids;
        assert_eq!(&end.generated_tokens, ids);
        assert_eq!(end.tokens_generated, ids.len());
    }
    (answers, calls.load(Ordering::Relaxed))
}

fn text_of(ids: &[i32]) -> String {
    ids.iter()
        .map(|&id| char::from(u8::try_from(id).expect("the fixtures speak ASCII")))
        .collect()
}

/// Where a request for `stop` ends in the stream `ids`: the tokens it keeps
/// and the text before the match.
fn cut(ids: &[i32], stop: &str) -> (usize, String) {
    let text = text_of(ids);
    let at = text.find(stop).expect("the stop string occurs");
    (at + stop.len(), text[..at].to_string())
}

/// The verify rounds a request took part in, where its burst counts them.
fn rounds(answer: &Answer) -> Option<usize> {
    answer.result.speculative.as_ref().map(|s| s.draft_rounds)
}

fn assert_stopped(name: &str, got: &Answer, whole: &Answer, stop: &str) {
    let ids = &whole.result.generated_token_ids;
    let (kept, text) = cut(ids, stop);
    assert_eq!(got.result.generated_token_ids, ids[..kept], "{name}");
    assert_eq!(got.result.completion_tokens, kept, "{name}");
    assert_eq!(got.result.text, text, "{name}");
    assert_eq!(got.result.stop_kind, StopKind::Word(stop.to_string()));
    let streamed: String = got.events.iter().map(|event| event.0.as_str()).collect();
    assert_eq!(streamed, text, "{name}: a stream carries the same text");
    let counts: Vec<_> = got.events.iter().map(|event| event.2).collect();
    assert_eq!(counts, (1..=kept).map(Some).collect::<Vec<_>>(), "{name}");
    let sent: Vec<_> = got.events.iter().map(|event| event.1).collect();
    assert_eq!(
        sent,
        ids[..kept].iter().map(|&t| Some(t)).collect::<Vec<_>>()
    );
}

/// A stop string that spans several rounds ends the burst in the round that
/// completed it, on every path that serves one request in one tick.
#[test]
fn a_completed_stop_string_ends_a_single_request_burst() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    for path in [Single::QwenDflash, Single::GlimmerDflash, Single::MellumMtp] {
        let turn = request(&prompt(16));
        let (whole, all_rounds) = serve_single(path, &turn, Leaving::new(0, Vec::new()));
        let ids = whole.result.generated_token_ids.clone();
        assert_eq!(ids.len(), BUDGET, "{path:?}");
        // The first ends on token 5 whatever the stream is, the second keeps
        // the text before it, the third ends on the very first token.
        for range in [0..5, 3..6, 0..1] {
            let name = format!("{path:?} {range:?}");
            let stop = text_of(&ids[range]);
            let req = Request {
                stop: Some(stop.clone()),
                ..turn.clone()
            };
            let (got, drafted) = serve_single(path, &req, Leaving::new(0, Vec::new()));
            assert_stopped(&name, &got, &whole, &stop);
            let kept = got.result.generated_token_ids.len();
            // The first token comes from the prefill.
            assert!(drafted < kept, "{name}: {drafted} drafts for {kept} tokens");
            assert!(
                rounds(&got).unwrap_or(0) < kept,
                "{name}: {:?}",
                rounds(&got)
            );
        }
        let ran = rounds(&whole).unwrap_or(all_rounds);
        assert!(ran > 6, "{path:?}: the whole burst takes {ran} rounds");
    }
}

/// A row that completes its stop string leaves its window: the others print
/// what they print without it, and the window ends once every row has.
#[test]
fn a_completed_stop_string_ends_a_row_and_leaves_the_others_unchanged() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    for path in [
        Window::GlimmerRows,
        Window::QwenEqualLength,
        Window::GemmaMtp,
    ] {
        let requests = [&[1, 2, 3], &[3, 2, 1], &[2, 2, 1]].map(|p| request(p));
        let still = || Leaving::new(0, Vec::new());
        let (whole, _) = serve_window(path, &requests, still());
        let stops: Vec<String> = whole
            .iter()
            .enumerate()
            .map(|(row, answer)| text_of(&answer.result.generated_token_ids[..3 + row]))
            .collect();
        for row in 0..requests.len() {
            let mut one = requests.clone();
            one[row].stop = Some(stops[row].clone());
            let (got, _) = serve_window(path, &one, still());
            for (other, (got, want)) in got.iter().zip(&whole).enumerate() {
                if other == row {
                    assert_stopped(&format!("{path:?} row {row}"), got, want, &stops[row]);
                    if path == Window::GlimmerRows {
                        assert!(rounds(got) < Some(3 + row), "row {row}: {:?}", rounds(got));
                    }
                } else {
                    assert_eq!(got.events, want.events, "{path:?}: {other} beside {row}");
                    assert_eq!(got.result.stop_kind, StopKind::Limit);
                }
            }
        }
        let mut all = requests.clone();
        for (req, stop) in all.iter_mut().zip(&stops) {
            req.stop = Some(stop.clone());
        }
        let (got, drafted) = serve_window(path, &all, still());
        for (row, (got, want)) in got.iter().zip(&whole).enumerate() {
            assert_stopped(&format!("{path:?} all {row}"), got, want, &stops[row]);
        }
        // The Glimmer script counts a draft per row.
        let rows = if path == Window::GlimmerRows { 3 } else { 1 };
        assert!(drafted <= 4 * rows, "{path:?}: {drafted} draft calls");
    }
}

/// The finish step sees a round's tokens one by one in the classic order,
/// whichever of a stop string, an EOS token, the budget and a leaving client
/// share the round.
#[test]
fn one_round_that_holds_several_ends_takes_the_first() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let turn = request(&[1, 2, 3]);
    let still = || Leaving::new(0, Vec::new());
    let (whole, _) = serve_single(Single::QwenDflash, &turn, still());
    let ids = whole.result.generated_token_ids.clone();
    let repeated = ids[1];
    assert!(ids.iter().all(|&id| id == repeated), "{ids:?}");
    // Every proposal is right: round 1 commits tokens 2 to 6.
    let right = || still().proposing(repeated);
    let (_, rounds) = serve_single(Single::QwenDflash, &turn, right());
    assert!(rounds <= BUDGET / 5 + 1, "{rounds} rounds");

    let stop = text_of(&ids[..4]);
    let stopping = Request {
        stop: Some(stop.clone()),
        ..turn.clone()
    };
    let budget = |max_tokens| Request {
        max_tokens,
        ..stopping.clone()
    };
    for (name, req) in [
        ("stop", stopping.clone()),
        ("stop on the last token of the budget", budget(4)),
        ("stop before the budget", budget(5)),
    ] {
        let (got, rounds) = serve_single(Single::QwenDflash, &req, right());
        assert_stopped(name, &got, &whole, &stop);
        assert_eq!(rounds, 1, "{name}");
    }
    let (got, rounds) = serve_single(Single::QwenDflash, &budget(3), right());
    assert_eq!(got.result.generated_token_ids, ids[..3]);
    assert_eq!((got.result.stop_kind, rounds), (StopKind::Limit, 1));
    // An EOS token wins over the stop string it would complete.
    let eos = Request {
        eos: vec![repeated],
        ..stopping.clone()
    };
    let (got, rounds) = serve_single(Single::QwenDflash, &eos, right());
    assert!(got.result.generated_token_ids.is_empty());
    assert_eq!((got.result.stop_kind, rounds), (StopKind::Eos, 0));

    // The client leaves while round 1 drafts; the round's stop still counts.
    let (seq, rx) = sequence(0, &stopping);
    let (other, other_rx) = sequence(1, &turn);
    let leaving = Leaving::new(1, vec![seq.cancelled.clone()]).proposing(repeated);
    run_window(Window::QwenEqualLength, vec![seq, other], wrong(leaving));
    assert_stopped("stop and cancel", &answer(&rx), &whole, &stop);
    assert_eq!(answer(&other_rx).result.generated_token_ids.len(), BUDGET);
}

/// The finish step's other reasons to stop end a burst in the same way: the
/// fixture repeats one token, which loop detection ends at its fourth.
#[test]
fn a_detected_loop_ends_a_burst_with_its_round() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let still = || Leaving::new(0, Vec::new());
    let turn = request(&[1, 2, 3]);
    let looping = Request {
        loop_detection: LoopDetectionConfig::new(1, 1, 4),
        ..turn.clone()
    };
    let (whole, _) = serve_single(Single::QwenDflash, &turn, still());
    let ids = &whole.result.generated_token_ids;
    let (got, drafted) = serve_single(Single::QwenDflash, &looping, still());
    assert_eq!(got.result.generated_token_ids, ids[..4]);
    assert_eq!(drafted, 3, "the first token comes from the prefill");
    let (got, drafted) = serve_window(
        Window::QwenEqualLength,
        &[looping.clone(), looping],
        still(),
    );
    for got in &got {
        assert_eq!(got.result.generated_token_ids, ids[..4]);
    }
    assert_eq!(drafted, 3);
}

/// The context bound (#1472) is another of them: a burst whose token budget
/// reaches past the KV window ends with the round that filled it.
#[test]
fn the_context_bound_ends_a_burst_with_its_round() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    for path in [Single::QwenDflash, Single::MellumMtp] {
        let turn = request(&prompt(16));
        let (whole, _) = serve_single(path, &turn, Leaving::new(0, Vec::new()));
        // Room for the prompt and five more positions: the row stops at its
        // fourth token.
        let bounded = Request {
            max_kv_size: Some(turn.prompt.len() + 5),
            ..turn
        };
        let (got, drafted) = serve_single(path, &bounded, Leaving::new(0, Vec::new()));
        let ids = &got.result.generated_token_ids;
        assert_eq!(ids[..], whole.result.generated_token_ids[..4], "{path:?}");
        assert_eq!(got.result.stop_kind, StopKind::ContextExhausted, "{path:?}");
        assert!(drafted < ids.len(), "{path:?}: {drafted} draft calls");
    }
}

/// A burst that fails after its first tokens: a request that had ended by then
/// keeps its answer, the others get the error after what they were sent.
#[test]
fn a_failing_burst_keeps_the_answer_of_a_request_that_had_ended() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let failed = |name: &str, rx: &mpsc::Receiver<GenerateEvent>, first: i32| {
        let events: Vec<_> = rx
            .try_iter()
            .filter(|event| !matches!(event, GenerateEvent::Prefill(_)))
            .collect();
        assert!(
            matches!(
                &events[..],
                [GenerateEvent::Token(_, meta), GenerateEvent::Error(_)]
                    if meta.token_id == Some(first)
            ),
            "{name}: {} events",
            events.len()
        );
    };
    let requests = [&[1, 2, 3], &[3, 2, 1], &[2, 2, 1]].map(|p| request(p));
    for path in [Window::GlimmerRows, Window::QwenEqualLength] {
        let (whole, _) = serve_window(path, &requests, Leaving::new(0, Vec::new()));
        let first = |row: usize| whole[row].result.generated_token_ids[0];
        for at_bind in [true, false] {
            let name = format!("{path:?}, at_bind {at_bind}");
            let muse = path == Window::GlimmerRows;
            // With one request or all of them ending on the first token.
            for stopping in [1, 3] {
                let mut requests = requests.clone();
                for (row, req) in requests.iter_mut().enumerate().take(stopping) {
                    req.stop = Some(text_of(&[first(row)]));
                }
                let (rows, answers): (Vec<_>, Vec<_>) = requests
                    .iter()
                    .enumerate()
                    .map(|(row, req)| sequence(row, req))
                    .unzip();
                let ended = run_window(path, rows, Box::new(Broken { muse, at_bind }));
                assert_eq!(ended.len(), 3, "{name}");
                for (row, (req, rx)) in requests.iter().zip(&answers).enumerate() {
                    let name = format!("{name}, {stopping} stopping, row {row}");
                    match &req.stop {
                        Some(stop) => assert_stopped(&name, &answer(rx), &whole[row], stop),
                        None => failed(&name, rx, first(row)),
                    }
                }
            }
        }
    }

    let turn = &requests[0];
    let (whole, _) = serve_single(Single::QwenDflash, turn, Leaving::new(0, Vec::new()));
    let mut sched = qwen();
    let _ = sched.speculative_drafter_slot.take();
    sched
        .speculative_drafter_slot
        .restore_unused(Box::new(Broken {
            muse: false,
            at_bind: false,
        }));
    sched.tokenizer = Arc::new(crate::tokenizer::MlxcelTokenizer::stub_all_byte_fallback());
    let rx = enqueue_for(&mut sched, &turn.prompt, turn.sampling(), turn.max_tokens);
    tick(&mut sched);
    failed("B = 1", &rx, whole.result.generated_token_ids[0]);
}

/// The events of a burst that stopped early, log-probabilities included, are
/// the first events of the burst that did not.
#[test]
fn an_early_stop_keeps_the_event_stream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    for path in [Single::QwenDflash, Single::MellumMtp] {
        let turn = Request {
            logprobs: true,
            ..request(&prompt(16))
        };
        let still = || Leaving::new(0, Vec::new());
        let (whole, _) = serve_single(path, &turn, still());
        let ids = &whole.result.generated_token_ids;
        let stop = Request {
            stop: Some(text_of(&ids[..5])),
            ..turn.clone()
        };
        let (got, _) = serve_single(path, &stop, still());
        assert_eq!(got.events.len(), 5);
        for (got, want) in got.events.iter().zip(&whole.events) {
            assert_eq!((got.1, got.2, got.3), (want.1, want.2, want.3), "{path:?}");
            assert!(got.3.is_some(), "{path:?}: a logprob per token");
        }
    }
}

/// What an early stop leaves in the prompt cache matches the tokens it
/// returned: the run-to-completion MTP burst stores what the tick-cooperative
/// slice stores for the same request.
#[test]
fn an_early_stop_stores_the_prompt_cache_entry_of_its_tokens() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let turn = prompt(16);
    let run = |slice: &str, kept: usize, whole: &[i32]| {
        let _env = TickSlice::set(slice);
        let (mut sched, store) = serve(mellum(), true, 512);
        sched.tokenizer = Arc::new(crate::tokenizer::MlxcelTokenizer::stub_all_byte_fallback());
        let (rx, _) = enqueue_chat(&mut sched, &turn, 20);
        if kept > 0 {
            let id = sched.prefill_queue.iter().next().expect("queued").seq_id;
            let seq = sched.prefill_queue.get_mut(id).expect("queued");
            seq.stop_matcher = StopMatcher::new(vec![text_of(&whole[..kept])]);
        }
        for _ in 0..40 {
            tick(&mut sched);
        }
        let ids = result(&rx).generated_token_ids;
        let next = [&turn[..], &ids, &[1]].concat();
        let entry = stored(&sched, &store, &next);
        (ids, entry)
    };
    let (whole, _) = run("1", 0, &[]);
    assert_eq!(whole.len(), 20);
    for kept in [2, 3, 5] {
        let (ids, entry) = run("0", kept, &whole);
        assert_eq!(ids, whole[..kept]);
        let entry = entry.expect("the turn is stored");
        assert_eq!(Some(entry), run("1", kept, &whole).1, "{kept} tokens");
    }
}

/// Issue #4403 item 1: a window every client left before it started runs no
/// prefill, one they all left during the prefill ends right after it, and one
/// row leaving changes nothing for the others.
#[test]
fn a_dflash_window_every_client_left_runs_no_round() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let requests = [&[1, 2, 3], &[3, 2, 1], &[2, 2, 1]].map(|p| request(p));
    let (whole, _) = serve_window(
        Window::QwenEqualLength,
        &requests,
        Leaving::new(0, Vec::new()),
    );
    // Rows gone before the window starts, a row leaving during its prefill,
    // and the forwards that costs.
    for (before, during, forwards) in [
        (vec![0, 1, 2], None, 0),
        (vec![0, 1], Some(2), 1),
        (vec![1], None, 1),
        (vec![], Some(1), 1),
    ] {
        let name = format!("{before:?} before, {during:?} during");
        let (rows, answers): (Vec<_>, Vec<_>) = requests
            .iter()
            .enumerate()
            .map(|(row, req)| sequence(row, req))
            .unzip();
        for &row in &before {
            rows[row].cancelled.store(true, Ordering::Relaxed);
        }
        take_prefill_forwards();
        if let Some(row) = during {
            cancel_during_prefill_forward(1, rows[row].cancelled.clone());
        }
        let leaving = Leaving::new(0, Vec::new());
        let drafted = leaving.calls();
        let ended = run_window(Window::QwenEqualLength, rows, wrong(leaving));
        assert_eq!(take_prefill_forwards().len(), forwards, "{name}");
        assert_eq!(ended.len(), 3, "{name}: each row is released once");
        let left = |row: usize| before.contains(&row) || during == Some(row);
        let none_left = (0..3).all(left);
        assert_eq!(drafted.load(Ordering::Relaxed) == 0, none_left, "{name}");
        for (row, (end, rx)) in ended.iter().zip(&answers).enumerate() {
            if !left(row) {
                assert_eq!(answer(rx).events, whole[row].events, "{name}: {row}");
                continue;
            }
            assert_eq!(end.tokens_generated, 0, "{name}: {row}");
            // Nothing to store in the prompt cache.
            assert!(end.prompt_tokens.is_empty() && !end.healthy_finish);
            let events: Vec<_> = rx.try_iter().collect();
            assert!(
                matches!(&events[..], [GenerateEvent::Error(e)] if e == CANCELLED),
                "{name}: {row}: {} events",
                events.len()
            );
        }
    }
}

/// The next four draws of an unseeded request from the global key sequence.
fn next_draws() -> Vec<i32> {
    let logits = mlxcel_core::zeros(&[1, 4096], mlxcel_core::dtype::FLOAT32);
    let sampling = SamplingConfig {
        temperature: 1.0,
        ..SamplingConfig::default()
    };
    (0..4)
        .map(|_| {
            let (token, _) = mlxcel_core::sampling::sample_token_optimized(&logits, &sampling, &[]);
            mlxcel_core::eval(&token);
            mlxcel_core::item_i32(&token)
        })
        .collect()
}

/// Issue #4403 item 3: a seeded request that reads nothing from the global key
/// sequence leaves it to the unseeded rows that share it, on the classic path,
/// the B = 1 DFlash burst and the row window. One that reads it still restarts
/// it from its seed.
#[test]
fn a_request_that_draws_nothing_leaves_the_key_sequence_alone() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let greedy = SamplingConfig {
        seed: Some(7),
        ..SamplingConfig::greedy()
    };
    let keyed = SamplingConfig {
        temperature: 0.8,
        seed: Some(7),
        ..SamplingConfig::default()
    };
    let filtered = SamplingConfig {
        top_k: 3,
        ..keyed.clone()
    };
    for (path, rows) in [("classic", 1), ("B = 1 DFlash", 1), ("row window", 2)] {
        let after = |sampling: &SamplingConfig, start: u64| {
            let mut sched = match path {
                "classic" => scheduler_over(
                    LoadedModel::Qwen35(crate::models::qwen3_5_tests::two_layer_model()),
                    None,
                ),
                _ => glimmer(),
            };
            let drafted = Leaving::new(0, Vec::new());
            let calls = drafted.calls();
            if path != "classic" {
                sched
                    .speculative_drafter_slot
                    .restore_unused(glimmer_drafter(drafted));
            }
            let answers: Vec<_> = (0..rows)
                .map(|_| enqueue_for(&mut sched, &[1, 2, 3], sampling.clone(), 6))
                .collect();
            mlxcel_core::random_seed(start);
            for _ in 0..8 {
                tick(&mut sched);
            }
            assert_eq!(calls.load(Ordering::Relaxed) > 0, path != "classic");
            let texts: Vec<_> = answers
                .iter()
                .map(|rx| result(rx).generated_token_ids)
                .collect();
            (texts, next_draws())
        };
        mlxcel_core::random_seed(0);
        let other = next_draws();
        mlxcel_core::random_seed(1);
        assert_ne!(next_draws(), other, "the draws tell sequences apart");
        for start in 0..3 {
            mlxcel_core::random_seed(start);
            let expected = next_draws();
            for (name, sampling) in [("greedy", &greedy), ("keyed", &keyed)] {
                let (_, draws) = after(sampling, start);
                assert_eq!(draws, expected, "{path}, {name}, sequence {start}");
            }
        }
        // The control: the filtered request starts from its seed, so where the
        // sequence stood before does not matter.
        assert_eq!(after(&filtered, 0), after(&filtered, 1), "{path}");
    }
}

/// Every event the clients of a window got, and the draft call before which
/// each got its final one.
struct Clients {
    channels: Vec<mpsc::Receiver<GenerateEvent>>,
    events: Vec<Vec<GenerateEvent>>,
    answered_at: Vec<Option<usize>>,
}

impl Clients {
    fn read(&mut self, draft: usize) {
        for (row, rx) in self.channels.iter().enumerate() {
            for event in rx.try_iter() {
                if matches!(event, GenerateEvent::Done(_)) {
                    let before = self.answered_at[row].replace(draft);
                    assert_eq!(before, None, "row {row} is answered once");
                }
                self.events[row].push(event);
            }
        }
    }
}

/// A drafter that is always wrong, so a round commits one token per row. It
/// reads what the clients have before every draft and fails at `fails_at`.
struct Watching {
    clients: Arc<Mutex<Clients>>,
    drafts: usize,
    fails_at: usize,
}

impl Drafter for Watching {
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
        _: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError> {
        unreachable!("these windows draft all rows at once")
    }
    fn draft_block_batched(
        &mut self,
        bonuses: &[i32],
        _: Option<&MlxArray>,
        width: usize,
        _: &SamplingConfig,
    ) -> Result<Vec<Vec<i32>>, DrafterError> {
        self.drafts += 1;
        self.clients.lock().unwrap().read(self.drafts);
        if self.drafts == self.fails_at {
            return Err(DrafterError::DraftFailed {
                reason: "scripted".to_string(),
            });
        }
        Ok(vec![vec![0; width - 1]; bonuses.len()])
    }
    fn sanitize(&mut self, _: &mut mlxcel_core::weights::WeightMap) -> Result<(), DrafterError> {
        Ok(())
    }
    fn kind(&self) -> DrafterKind {
        DrafterKind::Dflash
    }
}

/// Issue #4453: a row of an equal-length DFlash or batched MTP window that
/// stops gets its final event before the next round of the others, and only
/// once. Its events are the ones it gets in a window it ends with, the others'
/// do not change, and a window that fails later takes nothing back.
#[test]
fn a_stopped_row_is_answered_before_the_next_round_of_its_window() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    for path in [Window::QwenEqualLength, Window::GemmaMtp] {
        let requests = [&[1, 2, 3], &[3, 2, 1], &[2, 2, 1]].map(|p| request(p));
        let (whole, _) = serve_window(path, &requests, Leaving::new(0, Vec::new()));
        // Two rows stop, in rounds of their own; the last one runs on.
        let stops: Vec<String> = whole[..2]
            .iter()
            .enumerate()
            .map(|(row, answer)| text_of(&answer.result.generated_token_ids[..5 - 2 * row]))
            .collect();
        for fails_at in [0, 9] {
            let name = format!("{path:?}, failing at draft {fails_at}");
            let (mut rows, channels): (Vec<_>, Vec<_>) = requests
                .iter()
                .enumerate()
                .map(|(row, req)| sequence(row, req))
                .unzip();
            for (seq, stop) in rows.iter_mut().zip(&stops) {
                seq.stop_matcher = StopMatcher::new(Some(stop.clone()));
            }
            let clients = Arc::new(Mutex::new(Clients {
                channels,
                events: (0..3).map(|_| Vec::new()).collect(),
                answered_at: vec![None; 3],
            }));
            let (ended, _) = run_window_with(
                path,
                rows,
                Box::new(Watching {
                    clients: clients.clone(),
                    drafts: 0,
                    fails_at,
                }),
            );
            let mut clients = clients.lock().unwrap();
            clients.read(usize::MAX);
            let ids: Vec<_> = ended.iter().map(|end| end.seq_id.as_u64()).collect();
            assert_eq!(ids, [4403, 4404, 4405], "{name}: each row once, in order");
            for (row, events) in std::mem::take(&mut clients.events).into_iter().enumerate() {
                let name = format!("{name}, row {row}");
                let (tx, rx) = mpsc::channel();
                events.into_iter().for_each(|event| tx.send(event).unwrap());
                if let Some(stop) = stops.get(row) {
                    let got = answer(&rx);
                    assert_stopped(&name, &got, &whole[row], stop);
                    let kept = got.result.generated_token_ids.len();
                    // The prefill commits the first token and draft `n` the
                    // token after `n`, so the next draft is number `kept`.
                    assert_eq!(clients.answered_at[row], Some(kept), "{name}");
                    assert_eq!(ended[row].tokens_generated, kept, "{name}");
                    assert_eq!(ended[row].healthy_finish, fails_at == 0, "{name}");
                } else if fails_at == 0 {
                    assert_eq!(answer(&rx).events, whole[row].events, "{name}");
                } else {
                    let events: Vec<_> = rx.try_iter().collect();
                    let sent = events
                        .iter()
                        .filter(|event| matches!(event, GenerateEvent::Token(..)))
                        .count();
                    assert_eq!(sent, fails_at, "{name}");
                    assert!(matches!(events.last(), Some(GenerateEvent::Error(_))));
                    assert_eq!(ended[row].tokens_generated, sent, "{name}");
                    assert!(!ended[row].healthy_finish, "{name}");
                }
            }
        }
    }
}

/// Issue #4453: a tick-cooperative slice that fails counts the tokens its
/// client got, as a failed burst does.
#[test]
fn a_failed_slice_counts_the_tokens_it_sent() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let _env = TickSlice::set("1");
    let (mut sched, _store) = serve(mellum(), true, 512);
    // The default stub decodes to no text, so its tokens send no event.
    sched.tokenizer = Arc::new(crate::tokenizer::MlxcelTokenizer::stub_all_byte_fallback());
    let (rx, _) = enqueue_chat(&mut sched, &prompt(16), 20);
    for _ in 0..4 {
        tick(&mut sched);
    }
    let job = sched
        .speculative_slice
        .take()
        .expect("the slice is running");
    sched.fail_inflight_slice_job(*job, "scripted");
    let events: Vec<_> = rx.try_iter().collect();
    assert!(matches!(events.last(), Some(GenerateEvent::Error(_))));
    let sent = events
        .iter()
        .filter(|event| matches!(event, GenerateEvent::Token(..)))
        .count() as u64;
    assert!(sent > 1, "{sent} tokens before the failure");
    let metrics = &sched.batch_metrics;
    let load = |counter: &std::sync::atomic::AtomicU64| counter.load(Ordering::Relaxed);
    assert_eq!(load(&metrics.total_tokens_generated), sent);
    assert_eq!(load(&metrics.total_sequences_processed), 1);
}

/// Issue #4453: a batched MTP window ends a row also on a stop token that is the
/// row's first one, which the finish step does not see if the thinking budget
/// replaced it. The row is answered before the next round, and a later failure
/// takes nothing back. An equal-length DFlash window goes on from such a token.
#[test]
fn a_replaced_first_stop_token_answers_the_row_if_its_round_loop_ends() {
    use crate::server::thinking_budget::{ThinkingBudget, ThinkingState, ThinkingTokenIds};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let requests = [&[1, 2, 3], &[3, 1, 2]].map(|p| request(p));
    for (path, fails_at) in [
        (Window::GemmaMtp, 0),
        (Window::GemmaMtp, 2),
        (Window::QwenEqualLength, 0),
    ] {
        let name = format!("{path:?}, failing at draft {fails_at}");
        let (whole, _) = serve_window(path, &requests, Leaving::new(0, Vec::new()));
        let stop = whole[0].result.generated_token_ids[0];
        let close = (2..8).find(|&id| id != stop).expect("another token");
        let (mut rows, channels): (Vec<_>, Vec<_>) = requests
            .iter()
            .enumerate()
            .map(|(row, req)| sequence(row, req))
            .unzip();
        for seq in &mut rows {
            seq.sampling.stop_token_ids = vec![stop];
        }
        let budget = ThinkingBudget::from_raw_i32(0).expect("a valid budget");
        let pair = ThinkingTokenIds::new(1000, close);
        rows[0].thinking = ThinkingState::new(Some(pair), budget, true);
        let clients = Arc::new(Mutex::new(Clients {
            channels,
            events: vec![Vec::new(), Vec::new()],
            answered_at: vec![None; 2],
        }));
        let drafter = Watching {
            clients: clients.clone(),
            drafts: 0,
            fails_at,
        };
        run_window_with(path, rows, Box::new(drafter));
        let mut clients = clients.lock().unwrap();
        clients.read(usize::MAX);
        let (tx, rx) = mpsc::channel();
        let events = clients.events[0].drain(..);
        events.for_each(|event| tx.send(event).unwrap());
        let got = answer(&rx).result.generated_token_ids;
        assert_eq!(got[0], close, "{name}");
        if path == Window::GemmaMtp {
            assert_eq!(got.len(), 1, "{name}");
            assert_eq!(clients.answered_at[0], Some(1), "{name}");
        } else {
            assert!(clients.answered_at[0] > Some(1), "{name}");
        }
    }
}
