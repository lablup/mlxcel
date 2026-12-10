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

//! Off-thread detokenization and streaming (issue #3669, item 3).
//!
//! The scheduler thread used to detokenize every committed token and send
//! the piece to the client itself (`SequenceFinishHooks::stop_text`). With
//! the decode step pipelined on CUDA, that host work runs while the next
//! step is on the GPU, but it still sits on the thread that launches the
//! step after that. This module moves it to one output thread per worker.
//!
//! A request is routed when its text cannot decide whether the next step
//! runs: no stop strings, no b10621 generation bound (`n_indent`,
//! `t_max_predict_ms`), and no token-only drafter. Its finish then depends on
//! token ids only (EOS, `max_tokens`, the context bound), which stay on the
//! scheduler thread. Requests with stop strings keep the synchronous path.
//!
//! Routing happens when the prompt joins the decode batch, after its first
//! token was streamed by the prefill. The request's detokenizer state and
//! its client sender move to the output thread ([`OutputRecord::Attach`]);
//! the sequence keeps a sender into a private channel instead, so every
//! event the scheduler still sends for it (an error, a preemption notice)
//! lands in that channel in program order. The scheduler forwards those
//! events onto the output thread's queue before each token it pushes and
//! before the request's finish, so the client sees them in exactly the order
//! the scheduler produced them.
//!
//! The output thread's queue is bounded ([`QUEUE_CAPACITY`] records). A slow
//! client cannot fill it: the client channel is unbounded, so the output
//! thread never blocks on a client. Only a detokenizer that falls behind the
//! decode loop by the whole queue makes the scheduler wait, which is the
//! back-pressure that keeps memory bounded.
//!
//! A panic while handling one request's record fails that request alone: it
//! is answered with an error, its cancellation flag is set so the scheduler
//! finishes it, and its later records are dropped.
//!
//! CUDA only, behind [`OUTPUT_THREAD_ENV`]: the worker spawns the thread
//! only where [`output_thread_requested`] is true, and a scheduler without
//! one routes nothing, so Metal, ROCm and CPU keep the synchronous path.

use std::collections::{HashMap, HashSet};
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use mlxcel_core::hardware::GpuBackendKind;
use mlxcel_core::sampling::TokenLogprobData;

use super::observability::BatchObservability;
use super::sequence::{ResultTemplate, SequenceInfo};
use crate::server::model_provider::model_worker::StreamingDecodeState;
use crate::server::model_provider::{GenerateEvent, TokenMeta};
use crate::tokenizer::MlxcelTokenizer;

/// Environment switch for the output thread: `0`/`false`/`off`/`no` keeps
/// detokenization and streaming on the scheduler thread. Unset means on for
/// CUDA and off elsewhere.
pub(crate) const OUTPUT_THREAD_ENV: &str = "MLXCEL_OUTPUT_THREAD";

/// Records the output thread's queue holds before the scheduler waits.
pub(crate) const QUEUE_CAPACITY: usize = 4096;

/// How long a preemption waits for the output thread to hand a request's
/// client sender back before the request is failed instead.
const DETACH_TIMEOUT: Duration = Duration::from_secs(10);

/// Whether the worker runs an output thread: [`OUTPUT_THREAD_ENV`] read once,
/// else on CUDA only.
///
/// Used by: `BatchScheduler::enable_output_thread`
pub(crate) fn output_thread_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        output_thread_from(
            std::env::var(OUTPUT_THREAD_ENV).ok().as_deref(),
            mlxcel_core::hardware::gpu_backend_kind(),
        )
    })
}

/// Pure resolution behind [`output_thread_requested`]. The environment can
/// turn the thread off on CUDA; it cannot turn it on anywhere else.
#[must_use]
pub(crate) fn output_thread_from(env: Option<&str>, backend: GpuBackendKind) -> bool {
    backend == GpuBackendKind::Cuda
        && !matches!(
            env.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "false" | "off" | "no")
        )
}

/// Whether `seq`'s text can never decide its next step, so its
/// detokenization may run behind the scheduler.
pub(crate) fn routable(seq: &SequenceInfo) -> bool {
    !seq.stop_matcher.is_active()
        && !seq.bounds.is_active()
        && seq.token_only.is_none()
        && !seq.state.is_finished()
}

/// One unit of work for the output thread. Records of one request are
/// handled in the order they were queued.
enum OutputRecord {
    /// The request's client sender and detokenizer state move here.
    Attach {
        key: u64,
        client: mpsc::Sender<GenerateEvent>,
        state: Box<StreamingDecodeState>,
        cancelled: Arc<AtomicBool>,
    },
    /// One committed token: detokenize it and stream the piece.
    Token {
        key: u64,
        token: i32,
        decoded: usize,
        logprobs: Option<TokenLogprobData>,
    },
    /// An event the scheduler sent for the request, forwarded as it is.
    Event { key: u64, event: GenerateEvent },
    /// The request finished: stream the detokenizer's held tail, build the
    /// result and send `Done`.
    Finish {
        key: u64,
        template: Box<ResultTemplate>,
    },
    /// Hand the client sender back (a preemption re-queues the request).
    Detach {
        key: u64,
        reply: mpsc::Sender<Option<mpsc::Sender<GenerateEvent>>>,
    },
    /// The sequence was dropped without a finish: drop its client sender.
    Close { key: u64 },
}

impl OutputRecord {
    fn key(&self) -> u64 {
        match self {
            Self::Attach { key, .. }
            | Self::Token { key, .. }
            | Self::Event { key, .. }
            | Self::Finish { key, .. }
            | Self::Detach { key, .. }
            | Self::Close { key } => *key,
        }
    }
}

/// What the output thread has done, for tests and logs.
#[derive(Debug, Default)]
pub(crate) struct OutputStats {
    /// Requests routed to the thread.
    pub(crate) attached: AtomicU64,
    /// Tokens detokenized on the thread.
    pub(crate) tokens: AtomicU64,
    /// Requests the thread failed (a panic while handling one of them).
    pub(crate) failed: AtomicU64,
}

/// The output thread of one worker and the scheduler's handle on it.
pub(crate) struct OutputWorker {
    tx: Option<mpsc::SyncSender<OutputRecord>>,
    handle: Option<JoinHandle<()>>,
    next_key: u64,
    observability: Option<Arc<BatchObservability>>,
    stats: Arc<OutputStats>,
}

impl OutputWorker {
    /// Spawn the thread. `observability` receives each routed request's
    /// completion telemetry, which the scheduler records itself for the
    /// requests it streams.
    pub(crate) fn spawn(
        tokenizer: Arc<MlxcelTokenizer>,
        observability: Option<Arc<BatchObservability>>,
    ) -> std::io::Result<Self> {
        Self::spawn_with(tokenizer, observability, None)
    }

    /// [`Self::spawn`], where `fail_on_token` makes the thread panic while
    /// handling that token id (tests only).
    fn spawn_with(
        tokenizer: Arc<MlxcelTokenizer>,
        observability: Option<Arc<BatchObservability>>,
        fail_on_token: Option<i32>,
    ) -> std::io::Result<Self> {
        let (tx, rx) = mpsc::sync_channel(QUEUE_CAPACITY);
        let stats = Arc::new(OutputStats::default());
        let thread_stats = Arc::clone(&stats);
        let thread_observability = observability.clone();
        let handle = std::thread::Builder::new()
            .name("mlxcel-output".to_string())
            .spawn(move || {
                OutputThread {
                    tokenizer,
                    observability: thread_observability,
                    stats: thread_stats,
                    rows: HashMap::new(),
                    failed: HashSet::new(),
                    fail_on_token,
                }
                .run(&rx);
            })?;
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
            next_key: 0,
            observability,
            stats,
        })
    }

    /// Counters for tests and logs.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn stats(&self) -> &OutputStats {
        &self.stats
    }

    /// Route `seq` to the output thread when [`routable`] allows it: its
    /// client sender and detokenizer state move to the thread, and
    /// `seq.routed` takes their place. Returns whether it was routed.
    pub(crate) fn attach(&mut self, seq: &mut SequenceInfo, tokenizer: &MlxcelTokenizer) -> bool {
        if seq.routed.is_some() || !routable(seq) {
            return false;
        }
        let Some(tx) = self.tx.clone() else {
            return false;
        };
        let key = self.next_key;
        self.next_key += 1;
        let (events_tx, events_rx) = mpsc::channel();
        let client = std::mem::replace(&mut seq.response_tx, events_tx);
        let state = std::mem::replace(
            &mut seq.decode_state,
            StreamingDecodeState::new(tokenizer, &[]),
        );
        let record = OutputRecord::Attach {
            key,
            client,
            state: Box::new(state),
            cancelled: Arc::clone(&seq.cancelled),
        };
        match tx.send(record) {
            Ok(()) => {
                seq.routed = Some(RoutedOutput {
                    key,
                    events: events_rx,
                    tx,
                    closed: false,
                    observability: self.observability.clone(),
                });
                true
            }
            Err(mpsc::SendError(OutputRecord::Attach { client, state, .. })) => {
                // The thread is gone: keep streaming on the scheduler.
                seq.response_tx = client;
                seq.decode_state = *state;
                false
            }
            Err(_) => false,
        }
    }
}

impl Drop for OutputWorker {
    fn drop(&mut self) {
        // Closing the queue ends the thread once it has handled every record
        // already queued, so no routed request loses its tail or `Done`.
        drop(self.tx.take());
        tracing::debug!(
            attached = self.stats.attached.load(Ordering::Relaxed),
            tokens = self.stats.tokens.load(Ordering::Relaxed),
            failed = self.stats.failed.load(Ordering::Relaxed),
            "output thread stopping"
        );
        if let Some(handle) = self.handle.take()
            && handle.join().is_err()
        {
            tracing::error!("output thread panicked outside a request");
        }
    }
}

/// A routed sequence's link to the output thread, held in
/// [`SequenceInfo::routed`].
pub(crate) struct RoutedOutput {
    key: u64,
    /// What the scheduler sent through the sequence's `response_tx` since the
    /// last forward, in the order it sent it.
    events: mpsc::Receiver<GenerateEvent>,
    tx: mpsc::SyncSender<OutputRecord>,
    /// A finish or detach has been queued; nothing more is sent.
    closed: bool,
    observability: Option<Arc<BatchObservability>>,
}

impl RoutedOutput {
    fn push(&self, record: OutputRecord) {
        // A closed queue means the thread is gone, and with it the client
        // sender: the client has already seen its stream end.
        let _ = self.tx.send(record);
    }

    /// Forward the events the scheduler sent since the last forward.
    fn forward_events(&self) {
        while let Ok(event) = self.events.try_recv() {
            self.push(OutputRecord::Event {
                key: self.key,
                event,
            });
        }
    }

    /// Queue one committed token, after any event the scheduler sent before
    /// it.
    pub(crate) fn token(&self, token: i32, decoded: usize, logprobs: Option<TokenLogprobData>) {
        self.forward_events();
        self.push(OutputRecord::Token {
            key: self.key,
            token,
            decoded,
            logprobs,
        });
    }

    /// Queue the request's finish: the thread streams the held tail, builds
    /// the result from `template` and its detokenizer state, and sends `Done`.
    pub(crate) fn finish(mut self, template: ResultTemplate) {
        self.forward_events();
        self.push(OutputRecord::Finish {
            key: self.key,
            template: Box::new(template),
        });
        self.closed = true;
    }

    /// Take the client sender back from the thread, after every record
    /// queued before (a preemption re-queues the request and re-prefills it
    /// on the scheduler). `None` when the thread failed the request or did
    /// not answer within [`DETACH_TIMEOUT`].
    pub(crate) fn detach(self) -> Option<mpsc::Sender<GenerateEvent>> {
        self.detach_with_timeout(DETACH_TIMEOUT)
    }

    fn detach_with_timeout(mut self, timeout: Duration) -> Option<mpsc::Sender<GenerateEvent>> {
        let started = Instant::now();
        self.forward_events();
        let (reply, answer) = mpsc::channel();
        self.push(OutputRecord::Detach {
            key: self.key,
            reply,
        });
        self.closed = true;
        let result = answer.recv_timeout(timeout);
        let elapsed = started.elapsed();
        if elapsed > Duration::from_millis(100) {
            tracing::warn!(key = self.key, ?elapsed, "slow output thread detach");
        }
        if matches!(result, Err(mpsc::RecvTimeoutError::Timeout))
            && let Some(obs) = &self.observability
        {
            obs.output_thread_detach_timeouts
                .fetch_add(1, Ordering::Relaxed);
        }
        result.ok().flatten()
    }
}

impl Drop for RoutedOutput {
    fn drop(&mut self) {
        if !self.closed {
            // The sequence left without a finish (an abort, a shutdown drain):
            // deliver what it was sent, then let the client stream end.
            self.forward_events();
            self.push(OutputRecord::Close { key: self.key });
        }
    }
}

struct Row {
    client: mpsc::Sender<GenerateEvent>,
    state: StreamingDecodeState,
    cancelled: Arc<AtomicBool>,
}

struct OutputThread {
    tokenizer: Arc<MlxcelTokenizer>,
    observability: Option<Arc<BatchObservability>>,
    stats: Arc<OutputStats>,
    rows: HashMap<u64, Row>,
    /// Requests failed by a panic; their later records are dropped.
    failed: HashSet<u64>,
    fail_on_token: Option<i32>,
}

impl OutputThread {
    fn run(mut self, rx: &mpsc::Receiver<OutputRecord>) {
        while let Ok(record) = rx.recv() {
            let key = record.key();
            if self.failed.contains(&key) {
                match record {
                    OutputRecord::Detach { reply, .. } => {
                        let _ = reply.send(None);
                        self.failed.remove(&key);
                    }
                    OutputRecord::Finish { .. } | OutputRecord::Close { .. } => {
                        self.failed.remove(&key);
                    }
                    _ => {}
                }
                continue;
            }
            // No record follows a finish, a detach or a close, so a request
            // failed on one of those is not remembered as failed.
            let last = matches!(
                record,
                OutputRecord::Finish { .. }
                    | OutputRecord::Detach { .. }
                    | OutputRecord::Close { .. }
            );
            let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| self.handle(record)));
            if let Err(panic) = outcome {
                self.fail(key, &panic_message(panic.as_ref()));
                if last {
                    self.failed.remove(&key);
                }
            }
        }
    }

    fn handle(&mut self, record: OutputRecord) {
        match record {
            OutputRecord::Attach {
                key,
                client,
                state,
                cancelled,
            } => {
                self.stats.attached.fetch_add(1, Ordering::Relaxed);
                self.rows.insert(
                    key,
                    Row {
                        client,
                        state: *state,
                        cancelled,
                    },
                );
            }
            OutputRecord::Token {
                key,
                token,
                decoded,
                logprobs,
            } => {
                if self.fail_on_token == Some(token) {
                    panic!("injected detokenization failure on token {token}");
                }
                let Some(row) = self.rows.get_mut(&key) else {
                    return;
                };
                self.stats.tokens.fetch_add(1, Ordering::Relaxed);
                // Exactly the scheduler's `stop_text` with an inactive stop
                // matcher: a piece only when the detokenizer emits one.
                //
                // A token whose bytes do not complete a UTF-8 character is
                // held back by the detokenizer (`on_token` returns `None`) and
                // emits no text now, but its logprobs must still reach the
                // client: clients pair `tokens`/`token_logprobs` with the
                // generated token list, so dropping the entry makes the arrays
                // shorter than `usage.completion_tokens` for CJK/emoji output
                // (#3801). Send an empty piece carrying the logprobs instead;
                // the following token supplies the withheld text. Without
                // logprobs the empty piece carries nothing and is skipped, as
                // before.
                let Some(logprobs) = logprobs else {
                    if let Some(text) = row.state.on_token(token, &self.tokenizer) {
                        let meta = TokenMeta {
                            token_id: Some(token),
                            decoded: Some(decoded),
                            ..TokenMeta::default()
                        };
                        let _ = row.client.send(GenerateEvent::Token(text, meta));
                    }
                    return;
                };
                let held = row
                    .state
                    .on_token(token, &self.tokenizer)
                    .unwrap_or_default();
                let meta = TokenMeta {
                    token_id: Some(token),
                    decoded: Some(decoded),
                    ..TokenMeta::default()
                };
                let _ = row
                    .client
                    .send(GenerateEvent::TokenWithLogprobs(held, meta, logprobs));
            }
            OutputRecord::Event { key, event } => {
                if let Some(row) = self.rows.get(&key) {
                    let _ = row.client.send(event);
                }
            }
            OutputRecord::Finish { key, template } => {
                // The row stays registered until `Done` is sent, so a panic
                // while finishing still answers the client with an error.
                let Some(row) = self.rows.get_mut(&key) else {
                    return;
                };
                // `close_text_stream` with an inactive stop matcher: the held
                // tail goes out as one more token event, counted like the
                // scheduler counts it.
                if let Some(tail) = row.state.flush(&self.tokenizer) {
                    let meta = TokenMeta {
                        token_id: None,
                        decoded: Some(template.generated_len()),
                        ..TokenMeta::default()
                    };
                    let _ = row.client.send(GenerateEvent::Token(tail, meta));
                }
                let state = std::mem::replace(
                    &mut row.state,
                    StreamingDecodeState::new(&self.tokenizer, &[]),
                );
                let result = template.build(state);
                if let Some(obs) = &self.observability {
                    obs.record_request_completion(
                        result.prompt_tokens,
                        result.cached_tokens,
                        result.prompt_eval_ms,
                        result.generation_only_ms,
                        result.completion_tokens,
                        result.decode_window_tokens,
                    );
                }
                tracing::info!(
                    prompt_tokens = result.prompt_tokens,
                    cached_tokens = result.cached_tokens,
                    generation_time_ms = result.generation_time_ms,
                    "prompt-cache: request completed: cached={}/{} prompt tokens, total {}ms",
                    result.cached_tokens,
                    result.prompt_tokens,
                    result.generation_time_ms,
                );
                if let Some(row) = self.rows.remove(&key) {
                    let _ = row.client.send(GenerateEvent::Done(result));
                }
            }
            OutputRecord::Detach { key, reply } => {
                let _ = reply.send(self.rows.remove(&key).map(|row| row.client));
            }
            OutputRecord::Close { key } => {
                self.rows.remove(&key);
            }
        }
    }

    /// Fail `key` alone: answer its client with an error, ask the scheduler
    /// to finish it, and drop its later records.
    fn fail(&mut self, key: u64, message: &str) {
        tracing::error!(
            request = key,
            error = message,
            "output thread failed a request"
        );
        self.stats.failed.fetch_add(1, Ordering::Relaxed);
        if let Some(row) = self.rows.remove(&key) {
            row.cancelled.store(true, Ordering::Relaxed);
            let _ = row.client.send(GenerateEvent::Error(format!(
                "streaming output failed: {message}"
            )));
        }
        self.failed.insert(key);
    }
}

fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = panic.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = panic.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic".to_string()
    }
}

#[cfg(test)]
#[path = "output_thread_tests.rs"]
mod tests;
