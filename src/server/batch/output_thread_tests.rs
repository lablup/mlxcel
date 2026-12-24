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

//! The output thread against the scheduler-thread stream (issue #3669).
//!
//! Each test drives the same token streams through the production finish
//! entry point (`finish_decode_token`, the engine's finish step over the
//! sequence's hooks) twice: once streamed on the calling thread, once routed
//! to an [`OutputWorker`]. The client must see the same events either way.
//! The tokenizer is Llama 3.2's byte-level BPE, so multi-byte UTF-8
//! characters split across tokens and the detokenizer holds partial pieces
//! back. Skipped when the checkpoint's tokenizer is not on disk.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use mlxcel_core::cache::SequenceId;
use mlxcel_core::generate::SamplingConfig;

use super::*;
use crate::server::batch::RequestPriority;
use crate::server::batch::finish::{ContextBound, finish_decode_token};
use crate::server::batch::generation_bounds::GenerationBounds;
use crate::server::batch::sequence::{SequenceInfo, SequenceState};
use crate::server::batch::stop_matcher::StopMatcher;

const TOKENIZER_DIR: &str = "models/llama-3.2-1b-instruct-4bit";

fn tokenizer() -> Option<Arc<MlxcelTokenizer>> {
    let dir = Path::new(TOKENIZER_DIR);
    if !dir.join("tokenizer.json").exists() {
        if std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0") {
            panic!("MLXCEL_REQUIRE_MODELS is set: no tokenizer at {TOKENIZER_DIR}");
        }
        eprintln!("SKIPPED output_thread tests: no tokenizer at {TOKENIZER_DIR}");
        return None;
    }
    Some(Arc::new(
        crate::tokenizer::load_tokenizer(dir).expect("load tokenizer"),
    ))
}

fn encode(tokenizer: &MlxcelTokenizer, text: &str) -> Vec<i32> {
    tokenizer
        .encode(text, false)
        .expect("tokenize")
        .into_iter()
        .map(|t| t as i32)
        .collect()
}

/// Four replies, each with characters of two to four UTF-8 bytes.
const REPLIES: [&str; 4] = [
    "안녕하세요, 세계! 오늘은 바다가 잔잔합니다. 🌊🌊",
    "Café crème, naïve façade, Größe, Ærøskøbing — ok.",
    "日本語のテキストと絵文字 🍣🍜 を混ぜた返事です。",
    "Ελληνικά και русский текст 🚀 with emoji 👩‍🚀 and ∑∫√.",
];

fn sequence(
    tokenizer: &MlxcelTokenizer,
    prompt: &[i32],
    max_tokens: usize,
) -> (SequenceInfo, mpsc::Receiver<GenerateEvent>) {
    let (tx, rx) = mpsc::channel();
    let seq = SequenceInfo {
        bounds: GenerationBounds::default(),
        retention: Default::default(),
        seq_id: SequenceId::from_raw(3669),
        state: SequenceState::Decoding,
        prompt_tokens: prompt.to_vec(),
        sampling: SamplingConfig::greedy(),
        max_tokens,
        eos_token_ids: Vec::new(),
        priority: RequestPriority::Normal,
        lora_scales: None,
        logprobs_config: Default::default(),
        vlm_embeddings: None,
        images: Vec::new(),
        audio: Vec::new(),
        generated_tokens: Vec::new(),
        generated_text: String::new(),
        decode_state: StreamingDecodeState::new(tokenizer, prompt),
        stop_matcher: StopMatcher::default(),
        prefill_offset: prompt.len(),
        prefill_start_offset: 0,
        already_cached_tokens: 0,
        eos_terminated: false,
        response_tx: tx,
        cancelled: Arc::new(AtomicBool::new(false)),
        created_at: Instant::now(),
        prefill_start: Some(Instant::now()),
        first_token_time: Some(Instant::now()),
        token_only: None,
        token_history: Vec::new(),
        sampler: Default::default(),
        merged_eos: vec![-1],
        thinking: crate::server::thinking_budget::ThinkingState::disabled(),
        structured: None,
        routed: None,
    };
    (seq, rx)
}

/// A streamed event without its timings.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Seen {
    Token(String, TokenMeta),
    Done {
        text: String,
        tokens: Vec<i32>,
        completion_tokens: usize,
        finish_reason: String,
    },
    Error(String),
}

fn seen(rx: &mpsc::Receiver<GenerateEvent>, until_done: bool) -> Vec<Seen> {
    let mut out = Vec::new();
    loop {
        let event = if until_done {
            match rx.recv_timeout(Duration::from_secs(10)) {
                Ok(event) => event,
                Err(_) => break,
            }
        } else {
            match rx.try_recv() {
                Ok(event) => event,
                Err(_) => break,
            }
        };
        let item = match event {
            GenerateEvent::Token(text, meta) => Seen::Token(text, meta),
            GenerateEvent::TokenWithLogprobs(text, meta, _) => Seen::Token(text, meta),
            GenerateEvent::Done(result) => Seen::Done {
                text: result.text,
                tokens: result.generated_token_ids,
                completion_tokens: result.completion_tokens,
                finish_reason: result.finish_reason,
            },
            GenerateEvent::Error(err) => Seen::Error(err),
            _ => continue,
        };
        let terminal = matches!(item, Seen::Done { .. } | Seen::Error(_));
        out.push(item);
        if terminal && until_done {
            break;
        }
    }
    out
}

/// Finish `seq` the way `finalize_completed` does: the held tail, then
/// `Done`, on this thread or through its routed output.
fn finalize(seq: &mut SequenceInfo, tokenizer: &MlxcelTokenizer) {
    if let Some(routed) = seq.routed.take() {
        routed.finish(seq.result_template(0, None));
    } else {
        let tail = seq.decode_state.flush(tokenizer);
        seq.close_text_stream(tail);
        let result = seq.take_generation_result(tokenizer, 0, None);
        let _ = seq.response_tx.send(GenerateEvent::Done(result));
    }
}

/// Run the four replies interleaved one token per request per round, routed
/// through `worker` when given. Returns each request's events.
fn run(tokenizer: &Arc<MlxcelTokenizer>, worker: Option<&mut OutputWorker>) -> Vec<Vec<Seen>> {
    let prompt = encode(tokenizer, "Reply in several scripts:");
    let streams: Vec<Vec<i32>> = REPLIES.iter().map(|r| encode(tokenizer, r)).collect();
    let mut rows: Vec<_> = streams
        .iter()
        .map(|s| sequence(tokenizer, &prompt, s.len()))
        .collect();
    if let Some(worker) = worker {
        for (seq, _) in &mut rows {
            assert!(worker.attach(seq, tokenizer), "a plain request routes");
        }
    }
    let longest = streams.iter().map(Vec::len).max().unwrap_or(0);
    for step in 0..longest {
        for ((seq, _), stream) in rows.iter_mut().zip(&streams) {
            let Some(&token) = stream.get(step) else {
                continue;
            };
            let cause =
                finish_decode_token(seq, tokenizer, token, None, false, ContextBound::default());
            if cause.is_some() {
                finalize(seq, tokenizer);
            }
        }
    }
    rows.iter()
        .map(|(_, rx)| seen(rx, true))
        .collect::<Vec<_>>()
}

#[test]
fn the_output_thread_streams_what_the_scheduler_thread_streams() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let expected = run(&tokenizer, None);
    let mut worker = OutputWorker::spawn(Arc::clone(&tokenizer), None).expect("spawn");
    let routed = run(&tokenizer, Some(&mut worker));
    for (row, (got, want)) in routed.iter().zip(&expected).enumerate() {
        let Some(Seen::Done { text, .. }) = want.last() else {
            panic!("request {row} finished on the scheduler thread: {want:?}");
        };
        assert_eq!(text, REPLIES[row], "request {row} round-trips its text");
        assert!(
            want.len() < REPLIES[row].chars().count() + 2,
            "multi-byte pieces were held back and merged in request {row}"
        );
        assert_eq!(got, want, "request {row} differs on the output thread");
    }
    assert_eq!(worker.stats().attached.load(Ordering::Relaxed), 4);
    assert_eq!(
        worker.stats().tokens.load(Ordering::Relaxed) as usize,
        REPLIES
            .iter()
            .map(|r| encode(&tokenizer, r).len())
            .sum::<usize>()
    );
}

#[test]
fn a_detokenization_failure_fails_only_its_request() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let expected = run(&tokenizer, None);
    // A token only the second reply contains.
    let others: Vec<i32> = [0, 2, 3]
        .iter()
        .flat_map(|&i| encode(&tokenizer, REPLIES[i]))
        .collect();
    let poison = *encode(&tokenizer, REPLIES[1])
        .iter()
        .find(|t| !others.contains(t))
        .expect("a token unique to the second reply");
    let mut worker =
        OutputWorker::spawn_with(Arc::clone(&tokenizer), None, Some(poison)).expect("spawn");
    let prompt = encode(&tokenizer, "Reply in several scripts:");
    let (mut seq, rx) = sequence(&tokenizer, &prompt, 64);
    assert!(worker.attach(&mut seq, &tokenizer));
    let cancelled = Arc::clone(&seq.cancelled);
    let routed = run(&tokenizer, Some(&mut worker));
    for row in [0, 2, 3] {
        assert_eq!(routed[row], expected[row], "request {row} is unaffected");
    }
    assert!(
        matches!(routed[1].last(), Some(Seen::Error(_))),
        "the failed request is answered with an error: {:?}",
        routed[1]
    );
    assert_eq!(worker.stats().failed.load(Ordering::Relaxed), 1);
    // An unrelated routed request attached before the failure still streams.
    finish_decode_token(
        &mut seq,
        &tokenizer,
        encode(&tokenizer, "ok")[0],
        None,
        false,
        ContextBound::default(),
    );
    finalize(&mut seq, &tokenizer);
    assert!(matches!(seen(&rx, true).last(), Some(Seen::Done { .. })));
    assert!(!cancelled.load(Ordering::Relaxed));
}

#[test]
fn the_failed_request_is_cancelled_for_the_scheduler() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let token = encode(&tokenizer, "boom")[0];
    let mut worker =
        OutputWorker::spawn_with(Arc::clone(&tokenizer), None, Some(token)).expect("spawn");
    let prompt = encode(&tokenizer, "Say boom:");
    let (mut seq, rx) = sequence(&tokenizer, &prompt, 8);
    assert!(worker.attach(&mut seq, &tokenizer));
    finish_decode_token(
        &mut seq,
        &tokenizer,
        token,
        None,
        false,
        ContextBound::default(),
    );
    let events = seen(&rx, true);
    assert_eq!(
        events.last(),
        Some(&Seen::Error(
            "streaming output failed: the output step failed".to_string()
        ))
    );
    assert!(seq.cancelled.load(Ordering::Relaxed));
    // Its later records are dropped, and its finish sends nothing more.
    finalize(&mut seq, &tokenizer);
    drop(worker);
    assert!(rx.try_recv().is_err());
}

#[test]
fn scheduler_events_keep_their_order_with_routed_tokens() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let mut worker = OutputWorker::spawn(Arc::clone(&tokenizer), None).expect("spawn");
    let prompt = encode(&tokenizer, "Count:");
    let (mut seq, rx) = sequence(&tokenizer, &prompt, 64);
    assert!(worker.attach(&mut seq, &tokenizer));
    for token in encode(&tokenizer, " one two") {
        finish_decode_token(
            &mut seq,
            &tokenizer,
            token,
            None,
            false,
            ContextBound::default(),
        );
    }
    // An error the scheduler sends through the sequence (a failed forward)
    // after two words, then the sequence is dropped without a finish.
    let _ = seq
        .response_tx
        .send(GenerateEvent::Error("forward failed".to_string()));
    drop(seq);
    let events = seen(&rx, true);
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            Seen::Token(t, _) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, " one two");
    assert_eq!(
        events.last(),
        Some(&Seen::Error("forward failed".to_string()))
    );
    drop(worker);
    assert!(
        matches!(
            rx.recv_timeout(Duration::from_secs(5)),
            Err(mpsc::RecvTimeoutError::Disconnected)
        ),
        "the client stream ends once the dropped sequence is closed"
    );
}

#[test]
fn a_client_that_never_reads_does_not_stall_the_scheduler() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let mut worker = OutputWorker::spawn(Arc::clone(&tokenizer), None).expect("spawn");
    let prompt = encode(&tokenizer, "Repeat:");
    let (mut seq, rx) = sequence(&tokenizer, &prompt, usize::MAX);
    assert!(worker.attach(&mut seq, &tokenizer));
    let token = encode(&tokenizer, " la")[0];
    // Several times the queue capacity, with the client never reading.
    let pushes = QUEUE_CAPACITY * 4;
    let start = Instant::now();
    for _ in 0..pushes {
        finish_decode_token(
            &mut seq,
            &tokenizer,
            token,
            None,
            false,
            ContextBound::default(),
        );
    }
    assert!(
        start.elapsed() < Duration::from_secs(60),
        "pushing {pushes} tokens took {:?}",
        start.elapsed()
    );
    finalize(&mut seq, &tokenizer);
    let events = seen(&rx, true);
    assert_eq!(events.len(), pushes + 1, "every piece and the Done arrived");
}

#[test]
fn a_detached_request_gets_its_client_back_after_its_queued_pieces() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let mut worker = OutputWorker::spawn(Arc::clone(&tokenizer), None).expect("spawn");
    let prompt = encode(&tokenizer, "Hello:");
    let (mut seq, rx) = sequence(&tokenizer, &prompt, 64);
    assert!(worker.attach(&mut seq, &tokenizer));
    for token in encode(&tokenizer, " hi there") {
        finish_decode_token(
            &mut seq,
            &tokenizer,
            token,
            None,
            false,
            ContextBound::default(),
        );
    }
    let routed = seq.routed.take().expect("routed");
    let client = routed.detach().expect("the client sender comes back");
    let before: String = seen(&rx, false)
        .iter()
        .filter_map(|e| match e {
            Seen::Token(t, _) => Some(t.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(before, " hi there");
    let _ = client.send(GenerateEvent::Error("preempted".to_string()));
    assert_eq!(seen(&rx, false), vec![Seen::Error("preempted".to_string())]);
}

#[test]
fn a_busy_output_thread_records_a_detach_timeout() {
    let obs = Arc::new(BatchObservability::new());
    let (_events_tx, events) = mpsc::channel();
    let (tx, records) = mpsc::sync_channel(QUEUE_CAPACITY);
    let (release, busy) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        // Hold the consumer before it can handle the queued detach.
        busy.recv().unwrap();
        assert!(matches!(
            records.recv().unwrap(),
            OutputRecord::Detach { .. }
        ));
    });
    let routed = RoutedOutput {
        key: 0,
        events,
        tx,
        closed: false,
        observability: Some(Arc::clone(&obs)),
    };

    let sender = routed.detach_with_timeout(Duration::from_millis(5));
    release.send(()).unwrap();
    worker.join().unwrap();
    assert!(sender.is_none());
    assert_eq!(obs.snapshot().output_thread_detach_timeouts, 1);
}

#[test]
fn requests_whose_text_decides_the_next_step_are_not_routed() {
    let Some(tokenizer) = tokenizer() else {
        return;
    };
    let mut worker = OutputWorker::spawn(Arc::clone(&tokenizer), None).expect("spawn");
    let prompt = encode(&tokenizer, "Hi:");
    let (mut stop, _rx) = sequence(&tokenizer, &prompt, 8);
    stop.stop_matcher = StopMatcher::new(["\n".to_string()]);
    assert!(!worker.attach(&mut stop, &tokenizer), "stop strings");
    let (mut bounded, _rx) = sequence(&tokenizer, &prompt, 8);
    bounded.bounds = GenerationBounds::new(2, None);
    assert!(
        !worker.attach(&mut bounded, &tokenizer),
        "generation bounds"
    );
    let (mut plain, _rx) = sequence(&tokenizer, &prompt, 8);
    assert!(worker.attach(&mut plain, &tokenizer));
    assert!(
        !worker.attach(&mut plain, &tokenizer),
        "a routed request is not routed twice"
    );
}

#[test]
fn the_output_thread_is_cuda_only_and_has_a_kill_switch() {
    for backend in [
        GpuBackendKind::Metal,
        GpuBackendKind::Rocm,
        GpuBackendKind::None,
    ] {
        for env in [None, Some("1"), Some("on")] {
            assert!(!output_thread_from(env, backend), "{backend:?} {env:?}");
        }
    }
    assert!(output_thread_from(None, GpuBackendKind::Cuda));
    for off in ["0", "false", " Off ", "no"] {
        assert!(
            !output_thread_from(Some(off), GpuBackendKind::Cuda),
            "{off}"
        );
    }
}

/// Issue #3801: a token whose bytes do not complete a UTF-8 character is held
/// back by the detokenizer, so the output thread emits no text for it. That
/// token was still sampled, and when it carries logprobs they must leave on an
/// empty-text piece instead of being dropped: clients pair `tokens` with
/// `token_logprobs`, so a dropped entry makes the arrays shorter than
/// `usage.completion_tokens` for CJK/emoji output.
///
/// Runs off the all-byte-fallback stub tokenizer, so no checkpoint is needed:
/// "한" is `<0xED><0x95><0x9C>`, where the first two ids each decode to an
/// incomplete sequence and only the third completes the character.
#[test]
fn a_held_back_token_keeps_its_logprobs_on_an_empty_piece() {
    held_back_tokens_keep_their_logprobs(true);
}

/// The same contract on the scheduler thread (`SequenceFinishHooks::stop_text`),
/// which every Metal, ROCm and CPU request and every CUDA request's first
/// token (streamed by the prefill, before routing) goes through (#3801).
#[test]
fn a_held_back_token_keeps_its_logprobs_on_the_scheduler_thread() {
    held_back_tokens_keep_their_logprobs(false);
}

fn held_back_tokens_keep_their_logprobs(routed: bool) {
    let tokenizer = Arc::new(MlxcelTokenizer::stub_all_byte_fallback());
    let prompt = tokenizer.encode("go", false).expect("tokenize prompt");
    let prompt: Vec<i32> = prompt.into_iter().map(|t| t as i32).collect();
    // The three byte-fallback ids of "한", plus an ASCII token to close.
    let tokens: Vec<i32> = vec![0xED, 0x95, 0x9C, 0x61];

    let mut worker = OutputWorker::spawn(Arc::clone(&tokenizer), None).expect("spawn");
    let (mut seq, rx) = sequence(&tokenizer, &prompt, tokens.len());
    if routed {
        assert!(worker.attach(&mut seq, &tokenizer));
    }

    for (idx, &token) in tokens.iter().enumerate() {
        let lp = TokenLogprobData {
            token_id: token,
            logprob: -0.1 * (idx as f32 + 1.0),
            top_alternatives: Vec::new(),
        };
        finish_decode_token(
            &mut seq,
            &tokenizer,
            token,
            Some(lp),
            false,
            ContextBound::default(),
        );
    }
    finalize(&mut seq, &tokenizer);

    let mut texts: Vec<String> = Vec::new();
    let mut lp_ids: Vec<i32> = Vec::new();
    let mut done_tokens = 0;
    while let Ok(event) = rx.recv_timeout(Duration::from_secs(10)) {
        match event {
            GenerateEvent::TokenWithLogprobs(text, _, lp) => {
                texts.push(text);
                lp_ids.push(lp.token_id);
            }
            GenerateEvent::Token(text, _) => texts.push(text),
            GenerateEvent::Done(result) => {
                done_tokens = result.completion_tokens;
                break;
            }
            GenerateEvent::Error(err) => panic!("unexpected error: {err}"),
            _ => {}
        }
    }

    assert_eq!(
        done_tokens,
        tokens.len(),
        "every sampled token is counted: {texts:?}"
    );
    assert_eq!(
        lp_ids.len(),
        done_tokens,
        "one logprob entry per sampled token, held-back ones included: {texts:?}"
    );
    // Same ids, in the sampled order.
    assert_eq!(lp_ids, tokens, "entries keep the sampled order");
    // The held-back ids carry empty text; the completing token carries "한".
    assert_eq!(texts[0], "", "the first byte of 한 is held back");
    assert_eq!(texts[1], "", "the second byte is held back");
    assert!(
        texts[2].ends_with('한'),
        "the third byte completes the character: {texts:?}"
    );
    assert_eq!(
        texts.iter().map(String::len).sum::<usize>(),
        "한".len() + "a".len(),
        "no text is duplicated or lost: {texts:?}"
    );
}
