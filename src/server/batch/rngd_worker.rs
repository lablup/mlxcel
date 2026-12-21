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

//! FuriosaAI RNGD serve worker.
//!
//! [`RngdServeWorker`] serves requests on RNGD chips through the plugin that
//! `mlxcel-rngd` loads at run time, under the server's
//! [`BatchEngine`](super::BatchEngine) contract, so `ModelProvider` drives it
//! through the same request and event seam as the MLX
//! [`BatchScheduler`](super::BatchScheduler) and the OpenXLA worker. Nothing
//! of the vendor's is linked here: the plugin is a shared library named by
//! `MLXCEL_RNGD_PLUGIN`.
//!
//! [`RngdEngine`] is the host's part of a call. The plugin stores the KV
//! cache and runs calls; the engine assigns each sequence its cache blocks,
//! fills every call with one row for each decoding sequence and then prompt
//! chunks up to the model's row limit, and reads the kept rows back.
//!
//! The plugin returns each kept row's greedy token and no scores, so this
//! path decodes greedily. A request that asks for anything else (a
//! temperature above zero, penalties, logit bias, logprobs, constrained
//! output, media) is refused with the reason instead of being served with
//! other arithmetic than it asked for. Stop strings, `max_tokens`, the
//! model's EOS ids and `ignore_eos` are honoured.
//!
//! Compiled only under `rngd-backend`. The MLX serving path is untouched.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use mlxcel_rngd::{
    Cache, Call, Device, GroupKind, Keep, LoadOptions, Model, Output, Placement, Plugin, Request,
    Tokens,
};

use super::BatchEngine;
use super::observability::BatchObservability;
use super::stop_matcher::StopMatcher;
use crate::server::ServerGenerateOptions;
use crate::server::model_provider::model_worker::StreamingDecodeState;
use crate::server::model_provider::{GenerateEvent, ModelRequest, PrefillStats, TokenMeta};
use crate::server::state::BatchMetrics;
use crate::tokenizer::MlxcelTokenizer;

/// The plugin library to load.
pub(crate) const PLUGIN_ENV: &str = "MLXCEL_RNGD_PLUGIN";
/// The chip to open, as the driver numbers it. Defaults to 0.
pub(crate) const CHIP_ENV: &str = "MLXCEL_RNGD_CHIP";
/// Cache blocks to allocate. Defaults to what the batch needs, within what
/// the chip's free memory holds.
pub(crate) const CACHE_BLOCKS_ENV: &str = "MLXCEL_RNGD_CACHE_BLOCKS";
/// `1` loads a model whose rows do not depend on what else is in their call.
pub(crate) const BATCH_INVARIANT_ENV: &str = "MLXCEL_RNGD_BATCH_INVARIANT";

/// The overload answer a queue-depth refusal sends. Byte-identical to the MLX
/// scheduler's prefill-queue rejection so one client contract covers every
/// backend.
const QUEUE_FULL_MESSAGE: &str = "Server busy: prefill queue full";

/// Why a sequence ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Finish {
    /// It generated an end-of-sequence token.
    Stop,
    /// It generated its budget.
    Length,
}

/// What one engine step did for a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Event {
    Token { req_id: u64, token: i32 },
    Finished { req_id: u64, reason: Finish },
    Failed { req_id: u64, error: String },
}

/// A request not yet given cache blocks.
struct Queued {
    req_id: u64,
    prompt: Vec<i32>,
    max_new_tokens: usize,
    ignore_eos: bool,
}

/// A request in the batch.
struct Running {
    req_id: u64,
    prompt: Vec<i32>,
    max_new_tokens: usize,
    ignore_eos: bool,
    /// The sequence's cache blocks, in position order.
    blocks: Vec<u32>,
    /// Positions its blocks hold.
    cached: usize,
    /// Once the prompt is cached: the row of the previous call that holds the
    /// sequence's last token, and that token.
    last: Option<(u64, i32)>,
    generated: usize,
}

/// Block assignment and call planning over a loaded plugin model.
pub(crate) struct RngdEngine {
    model: Model,
    cache: Cache,
    /// Opened chips; kept for the engine's lifetime.
    _device: Device,
    /// Whether a request may take its tokens from the previous call's rows.
    device_tokens: bool,
    free: Vec<u32>,
    /// Blocks the cache holds, free or assigned.
    cache_blocks: usize,
    block_tokens: usize,
    rows: usize,
    prompt_slots: usize,
    window: usize,
    max_active: usize,
    eos: Vec<i32>,
    queue: VecDeque<Queued>,
    running: Vec<Running>,
    /// The last call, whose rows the next call's decoding sequences read.
    previous: Option<Call>,
    next_id: u64,
}

impl RngdEngine {
    /// Loads the plugin at `plugin`, opens `chip`, loads the checkpoint in
    /// `model_path` and allocates the cache.
    pub(crate) fn load(
        plugin: &Path,
        model_path: &Path,
        chip: u32,
        max_active: usize,
        cache_blocks: Option<u64>,
        batch_invariant: bool,
        eos: Vec<i32>,
    ) -> Result<Self, String> {
        let text = |error: mlxcel_rngd::Error| error.to_string();
        let plugin = Plugin::load(plugin).map_err(text)?;
        let checkpoint = model_path
            .to_str()
            .ok_or_else(|| "the model path is not UTF-8".to_string())?;
        let options = LoadOptions {
            batch_invariant,
            ..LoadOptions::new(checkpoint)
        };
        let summary = plugin.inspect(&options).map_err(text)?;
        if summary.chips != 1 {
            return Err(format!(
                "the model needs {} chips; this backend opens one",
                summary.chips
            ));
        }
        let device = plugin.open(&Placement::chips([chip])).map_err(text)?;
        let model = device.load(&options).map_err(text)?;
        let limits = model.limits().clone();
        if limits.output != Output::Tokens {
            return Err("the plugin's model returns no greedy tokens".into());
        }
        let [group] = model.groups() else {
            return Err("this backend serves models of one cache group".into());
        };
        if group.kind != GroupKind::Paged {
            return Err("this backend serves paged cache groups only".into());
        }
        let block_tokens = model.pools()[group.pool as usize].block_tokens as usize;
        let window = limits.window as usize;
        let max_active = max_active.max(1);
        // Every sequence of a full batch at the whole window, within what the
        // chip holds; a tenth of that stays free for the calls' own buffers.
        let capacity = model.cache_capacity().map_err(text)?;
        let wanted = (max_active * window.div_ceil(block_tokens)) as u64;
        let blocks = cache_blocks.unwrap_or_else(|| wanted.min(capacity - capacity / 10));
        if blocks == 0 || blocks > capacity {
            return Err(format!(
                "{blocks} cache blocks; the chip's free memory holds 1 to {capacity}"
            ));
        }
        let cache = model.cache(blocks).map_err(text)?;
        tracing::info!(
            plugin = plugin.name(),
            version = plugin.version(),
            chip,
            window,
            rows = limits.rows,
            block_tokens,
            cache_blocks = blocks,
            batch_invariant,
            "RNGD model loaded"
        );
        Ok(Self {
            device_tokens: plugin.capabilities().device_tokens(),
            free: (0..blocks as u32).rev().collect(),
            cache_blocks: blocks as usize,
            block_tokens,
            rows: limits.rows as usize,
            prompt_slots: limits
                .prompt_slots
                .map_or(usize::MAX, |slots| slots as usize),
            window,
            max_active,
            eos,
            queue: VecDeque::new(),
            running: Vec::new(),
            previous: None,
            next_id: 0,
            model,
            cache,
            _device: device,
        })
    }

    /// Positions a sequence may hold: its prompt and what it generates.
    pub(crate) fn context_capacity(&self) -> usize {
        // A sequence also has to fit the cache when it is alone in it.
        self.window.min(self.cache_blocks * self.block_tokens)
    }

    pub(crate) fn max_active(&self) -> usize {
        self.max_active
    }

    pub(crate) fn is_idle(&self) -> bool {
        self.queue.is_empty() && self.running.is_empty()
    }

    pub(crate) fn pending_len(&self) -> usize {
        self.queue.len()
    }

    pub(crate) fn active_len(&self) -> usize {
        self.running.len()
    }

    /// Queues a request and returns its id. The caller has checked that the
    /// prompt and the budget fit [`Self::context_capacity`].
    pub(crate) fn submit(
        &mut self,
        prompt: &[i32],
        max_new_tokens: usize,
        ignore_eos: bool,
    ) -> Result<u64, String> {
        if prompt.is_empty() || max_new_tokens == 0 {
            return Err("a request has a prompt and a token budget".into());
        }
        if prompt.len() + max_new_tokens > self.context_capacity() {
            return Err(format!(
                "{} prompt tokens and {max_new_tokens} generated exceed the {} positions a sequence holds",
                prompt.len(),
                self.context_capacity()
            ));
        }
        let req_id = self.next_id;
        self.next_id += 1;
        self.queue.push_back(Queued {
            req_id,
            prompt: prompt.to_vec(),
            max_new_tokens,
            ignore_eos,
        });
        Ok(req_id)
    }

    /// Drops a request, queued or running, and frees its blocks. Returns
    /// whether it was there.
    pub(crate) fn cancel(&mut self, req_id: u64) -> bool {
        if let Some(index) = self.queue.iter().position(|queued| queued.req_id == req_id) {
            self.queue.remove(index);
            return true;
        }
        let Some(index) = (self.running.iter()).position(|running| running.req_id == req_id) else {
            return false;
        };
        let running = self.running.swap_remove(index);
        self.free.extend(running.blocks);
        true
    }

    /// Moves queued requests into the batch while it has room and the cache
    /// has their blocks, in arrival order.
    fn admit(&mut self) {
        while self.running.len() < self.max_active
            && let Some(queued) = self.queue.front()
        {
            let needed = (queued.prompt.len() + queued.max_new_tokens).div_ceil(self.block_tokens);
            if needed > self.free.len() {
                break;
            }
            let Some(queued) = self.queue.pop_front() else {
                break;
            };
            let blocks = self.free.split_off(self.free.len() - needed);
            self.running.push(Running {
                req_id: queued.req_id,
                prompt: queued.prompt,
                max_new_tokens: queued.max_new_tokens,
                ignore_eos: queued.ignore_eos,
                blocks,
                cached: 0,
                last: None,
                generated: 0,
            });
        }
    }

    /// Runs one call: a row for every decoding sequence, then prompt chunks
    /// up to the row limit. A failure here is the device's, and ends the
    /// engine.
    pub(crate) fn pump(&mut self) -> Result<Vec<Event>, String> {
        self.admit();
        // (sequence, rows it appends), decode rows first.
        let mut plan: Vec<(usize, usize)> = Vec::new();
        let mut budget = self.rows;
        for (index, running) in self.running.iter().enumerate() {
            if running.last.is_some() && budget > 0 {
                plan.push((index, 1));
                budget -= 1;
            }
        }
        let mut prompts = 0;
        for (index, running) in self.running.iter().enumerate() {
            if running.last.is_none() && budget > 0 && prompts < self.prompt_slots {
                let chunk = (running.prompt.len() - running.cached).min(budget);
                plan.push((index, chunk));
                budget -= chunk;
                prompts += 1;
            }
        }
        if plan.is_empty() {
            return Ok(Vec::new());
        }

        let kept = {
            let lists: Vec<[&[u32]; 1]> = plan
                .iter()
                .map(|&(index, _)| [self.running[index].blocks.as_slice()])
                .collect();
            let lasts: Vec<[i32; 1]> = plan
                .iter()
                .map(|&(index, _)| [self.running[index].last.map_or(0, |(_, token)| token)])
                .collect();
            let requests: Vec<Request<'_>> = plan
                .iter()
                .zip(lists.iter().zip(&lasts))
                .map(|(&(index, chunk), (blocks, last))| {
                    let running = &self.running[index];
                    let (tokens, keep) = match (running.last, &self.previous) {
                        (Some((row, _)), Some(source)) if self.device_tokens => (
                            Tokens::Call {
                                source,
                                offset: row,
                                rows: 1,
                            },
                            Keep::Last,
                        ),
                        (Some(_), _) => (Tokens::Host(last), Keep::Last),
                        (None, _) => {
                            let end = running.cached + chunk;
                            let keep = if end == running.prompt.len() {
                                Keep::Last
                            } else {
                                Keep::None
                            };
                            (Tokens::Host(&running.prompt[running.cached..end]), keep)
                        }
                    };
                    Request {
                        blocks,
                        cached: running.cached as u64,
                        tokens,
                        keep,
                        adapter: None,
                    }
                })
                .collect();
            let call = (self.model.forward(&self.cache, &requests, &[]))
                .map_err(|error| error.to_string())?;
            drop(requests);
            let kept = call.tokens().map_err(|error| error.to_string())?;
            self.previous = Some(call);
            kept
        };

        // Give each kept row to its sequence; a sequence that ended leaves.
        let mut events = Vec::new();
        let mut ended = Vec::new();
        let mut row = 0u64;
        for &(index, chunk) in &plan {
            let running = &mut self.running[index];
            let decoding = running.last.is_some();
            running.cached += chunk;
            if !decoding && running.cached < running.prompt.len() {
                continue;
            }
            let Some(&token) = kept.get(row as usize) else {
                return Err("the plugin kept fewer rows than the call asked for".into());
            };
            running.last = Some((row, token));
            row += 1;
            let req_id = running.req_id;
            if !running.ignore_eos && self.eos.contains(&token) {
                events.push(Event::Finished {
                    req_id,
                    reason: Finish::Stop,
                });
                ended.push(index);
                continue;
            }
            running.generated += 1;
            events.push(Event::Token { req_id, token });
            if running.generated == running.max_new_tokens {
                events.push(Event::Finished {
                    req_id,
                    reason: Finish::Length,
                });
                ended.push(index);
            }
        }
        ended.sort_unstable();
        for index in ended.into_iter().rev() {
            let running = self.running.swap_remove(index);
            self.free.extend(running.blocks);
        }
        Ok(events)
    }

    /// Ends every request the engine holds, as the events of a failed device.
    fn fail(&mut self, error: &str) -> Vec<Event> {
        let ids = (self.queue.drain(..).map(|queued| queued.req_id))
            .chain(self.running.drain(..).map(|running| running.req_id));
        ids.map(|req_id| Event::Failed {
            req_id,
            error: error.to_string(),
        })
        .collect()
    }
}

/// Why this backend refuses a request, if it does: it has the greedy token of
/// each row and nothing else to sample or constrain with.
pub(crate) fn refusal(
    options: &ServerGenerateOptions,
    images: usize,
    audio: usize,
    videos: usize,
) -> Option<String> {
    let sampling = &options.sampling;
    let reason = if images + audio + videos > 0 {
        "takes text only"
    } else if options.logprobs.enabled {
        "does not support logprobs (the chip returns tokens, not scores)"
    } else if options.structured.is_some() {
        "does not support constrained decoding (JSON-schema or GBNF grammar output)"
    } else if !options.logit_bias.is_empty() || !options.logit_bias_texts.is_empty() {
        "does not support logit_bias"
    } else if sampling.temperature > 0.0 && sampling.top_k != 1 {
        "decodes greedily; send temperature 0"
    } else if sampling.repetition_penalty != 1.0
        || sampling.frequency_penalty != 0.0
        || sampling.presence_penalty != 0.0
        || sampling.dry_multiplier > 0.0
    {
        "does not support repetition, frequency, presence or DRY penalties"
    } else if sampling.effective_mirostat() != 0 || sampling.needs_extended_chain() {
        "does not support mirostat, dynamic temperature, adaptive-p or min_keep"
    } else {
        return None;
    };
    Some(format!("the RNGD backend {reason}"))
}

/// Per-active-request state, keyed by the engine's request id.
struct ServeState {
    response_tx: mpsc::Sender<GenerateEvent>,
    cancelled: Arc<AtomicBool>,
    detok: StreamingDecodeState,
    /// Withholds any decoded tail that could begin a stop string. A
    /// pass-through when the request set none.
    stop: StopMatcher,
    start: Instant,
    prompt_len: usize,
    /// Whether the request's single `Prefill` report has been sent. It goes
    /// out before the first `Token` or the terminal `Done`.
    prefill_reported: bool,
    max_tokens: usize,
    generated_tokens: usize,
}

impl ServeState {
    fn report_prefill(&mut self, at: Instant) {
        if self.prefill_reported {
            return;
        }
        self.prefill_reported = true;
        self.detok.stamp_first_token(at);
        let _ = self.response_tx.send(GenerateEvent::Prefill(PrefillStats {
            prompt_tokens: self.prompt_len,
            cached_tokens: 0,
            prompt_ms: at.saturating_duration_since(self.start).as_millis() as u64,
            processed: self.prompt_len,
            first_token: true,
        }));
    }
}

/// The RNGD serve worker. Built and run on a single worker thread (see
/// `model_worker::spawn_rngd_model_worker`).
pub(crate) struct RngdServeWorker {
    engine: RngdEngine,
    tokenizer: MlxcelTokenizer,
    request_rx: mpsc::Receiver<ModelRequest>,
    states: HashMap<u64, ServeState>,
    batch_metrics: Arc<BatchMetrics>,
    batch_observability: Arc<BatchObservability>,
    /// `--max-queue-depth`: the most requests queued and not yet in the batch.
    queue_depth_limit: usize,
    shutdown: bool,
}

impl RngdServeWorker {
    pub(crate) fn new(
        engine: RngdEngine,
        tokenizer: MlxcelTokenizer,
        queue_depth_limit: usize,
        request_rx: mpsc::Receiver<ModelRequest>,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Self {
        Self {
            engine,
            tokenizer,
            request_rx,
            states: HashMap::new(),
            batch_metrics,
            batch_observability,
            queue_depth_limit,
            shutdown: false,
        }
    }

    fn update_gauges(&self) {
        self.batch_metrics
            .set_active_count(self.engine.active_len());
        self.batch_metrics
            .set_queue_depth(self.engine.pending_len());
    }

    /// Validates, tokenizes and submits one request.
    fn admit(
        &mut self,
        prompt: String,
        prompt_token_ids: Option<Vec<i32>>,
        options: ServerGenerateOptions,
        media: (usize, usize, usize),
        response_tx: mpsc::Sender<GenerateEvent>,
        cancelled: Arc<AtomicBool>,
    ) {
        self.batch_observability.scheduler_has_work();
        let refuse = |error: String| {
            let _ = response_tx.send(GenerateEvent::Error(error));
        };
        if let Some(error) = refusal(&options, media.0, media.1, media.2) {
            return refuse(error);
        }
        let prompt_tokens = match prompt_token_ids {
            Some(tokens) => tokens,
            None => {
                let add_special = !self.tokenizer.prompt_carries_bos(&prompt);
                match self.tokenizer.encode(&prompt, add_special) {
                    Ok(ids) => ids.into_iter().map(|token| token as i32).collect(),
                    Err(error) => return refuse(format!("Tokenization error: {error}")),
                }
            }
        };
        let start = Instant::now();
        let prompt_len = prompt_tokens.len();
        if options.max_tokens == 0 {
            let detok = StreamingDecodeState::new(&self.tokenizer, &prompt_tokens);
            let _ = response_tx.send(GenerateEvent::Done(detok.finish(start, prompt_len, 0)));
            return;
        }
        if prompt_len == 0 {
            return refuse("the RNGD backend needs a prompt of a token or more".into());
        }
        if self.engine.pending_len() >= self.queue_depth_limit {
            return refuse(QUEUE_FULL_MESSAGE.to_string());
        }
        // An omitted budget arrives as the checkpoint's whole window; clamp it
        // to the room the prompt leaves, as the MLX path does.
        let room = self.engine.context_capacity().saturating_sub(prompt_len);
        let max_tokens = options.max_tokens.min(room);
        if max_tokens == 0 {
            return refuse(format!(
                "the prompt's {prompt_len} tokens leave no room to generate within the {} positions a sequence holds",
                self.engine.context_capacity()
            ));
        }
        match self
            .engine
            .submit(&prompt_tokens, max_tokens, options.ignore_eos)
        {
            Ok(req_id) => {
                self.batch_observability.record_prefill_start(prompt_len);
                self.states.insert(
                    req_id,
                    ServeState {
                        response_tx,
                        cancelled,
                        detok: StreamingDecodeState::new(&self.tokenizer, &prompt_tokens),
                        stop: StopMatcher::new(options.stop_sequences.unwrap_or_default()),
                        start,
                        prompt_len,
                        prefill_reported: false,
                        max_tokens,
                        generated_tokens: 0,
                    },
                );
            }
            Err(error) => refuse(format!("RNGD submit failed: {error}")),
        }
    }

    fn handle(&mut self, request: ModelRequest) {
        match request {
            ModelRequest::Generate {
                prompt,
                prompt_token_ids,
                options,
                runtime: _,
                images,
                audio,
                videos,
                media: _,
                queue_reservation: _,
                response_tx,
                cancelled,
            } => self.admit(
                prompt,
                prompt_token_ids,
                options,
                (images.len(), audio.len(), videos.len()),
                response_tx,
                cancelled,
            ),
            // Only the MLX scheduler owns a prompt cache to warm.
            ModelRequest::PromptCacheWarmup { .. } => {}
            ModelRequest::Shutdown => self.shutdown = true,
        }
    }

    /// Takes the requests that arrived; with `block`, waits for one first.
    fn drain_incoming(&mut self, block: bool) {
        if block {
            match self.request_rx.recv() {
                Ok(request) => self.handle(request),
                Err(_) => {
                    self.shutdown = true;
                    return;
                }
            }
        }
        loop {
            match self.request_rx.try_recv() {
                Ok(request) => self.handle(request),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.shutdown = true;
                    break;
                }
            }
        }
    }

    /// Drops the requests whose client cancelled, freeing their blocks.
    fn evict_cancelled(&mut self) {
        let ids: Vec<u64> = (self.states.iter())
            .filter(|(_, state)| state.cancelled.load(Ordering::Relaxed))
            .map(|(&id, _)| id)
            .collect();
        for id in ids {
            self.engine.cancel(id);
            self.states.remove(&id);
        }
    }

    /// Maps one engine step's events onto the per-request channels.
    fn dispatch(&mut self, events: Vec<Event>) {
        for event in events {
            match event {
                Event::Token { req_id, token } => {
                    // `Some(keep)`: a stop string matched, and the request
                    // ends keeping the `keep` bytes already streamed.
                    let stop_keep = {
                        let Some(state) = self.states.get_mut(&req_id) else {
                            continue;
                        };
                        state.report_prefill(Instant::now());
                        state.generated_tokens += 1;
                        let Some(piece) = state.detok.on_token(token, &self.tokenizer) else {
                            continue;
                        };
                        if state.stop.is_active() {
                            let chunk = state.stop.push(&piece);
                            if !chunk.emit.is_empty() {
                                let _ = state
                                    .response_tx
                                    .send(GenerateEvent::Token(chunk.emit, TokenMeta::default()));
                            }
                            chunk.matched.is_some().then(|| state.stop.emitted_len())
                        } else {
                            let _ = state
                                .response_tx
                                .send(GenerateEvent::Token(piece, TokenMeta::default()));
                            None
                        }
                    };
                    if let Some(keep) = stop_keep {
                        self.finalize_stop(req_id, keep);
                    }
                }
                Event::Failed { req_id, error } => {
                    if let Some(state) = self.states.remove(&req_id) {
                        tracing::warn!(req_id, %error, "RNGD request failed");
                        if !state.cancelled.load(Ordering::Relaxed) {
                            let _ = state.response_tx.send(GenerateEvent::Error(format!(
                                "RNGD request failed: {error}"
                            )));
                        }
                    }
                }
                Event::Finished { req_id, reason } => {
                    let Some(mut state) = self.states.remove(&req_id) else {
                        continue;
                    };
                    // A sequence that ends on its first token (EOS, which the
                    // engine withholds) has sent no `Token` yet.
                    state.report_prefill(Instant::now());
                    let ServeState {
                        response_tx,
                        mut detok,
                        mut stop,
                        start,
                        prompt_len,
                        max_tokens,
                        generated_tokens,
                        ..
                    } = state;
                    self.batch_metrics
                        .record_sequence_completed(generated_tokens);
                    self.batch_observability.record_sequence_completed();
                    // A tail held back as a possible stop-string prefix never
                    // completed one, so it is output; then the detokenizer's.
                    let tail = stop.flush();
                    if !tail.is_empty() {
                        let _ = response_tx.send(GenerateEvent::Token(tail, TokenMeta::default()));
                    }
                    if let Some(tail) = detok.flush(&self.tokenizer) {
                        let _ = response_tx.send(GenerateEvent::Token(tail, TokenMeta::default()));
                    }
                    let mut result = detok.finish(start, prompt_len, max_tokens);
                    result.finish_reason = match reason {
                        Finish::Stop => "stop",
                        Finish::Length => "length",
                    }
                    .to_string();
                    let _ = response_tx.send(GenerateEvent::Done(result));
                }
            }
        }
    }

    /// Ends a request that matched a stop string, keeping the `keep_bytes`
    /// already streamed: everything before the stop string.
    fn finalize_stop(&mut self, req_id: u64, keep_bytes: usize) {
        self.engine.cancel(req_id);
        let Some(mut state) = self.states.remove(&req_id) else {
            return;
        };
        state.report_prefill(Instant::now());
        self.batch_metrics
            .record_sequence_completed(state.generated_tokens);
        self.batch_observability.record_sequence_completed();
        let mut result = state.detok.finish_truncated(
            keep_bytes,
            state.start,
            state.prompt_len,
            state.max_tokens,
        );
        result.finish_reason = "stop".to_string();
        let _ = state.response_tx.send(GenerateEvent::Done(result));
    }

    /// Answers every request, in flight or still in the channel, with `error`.
    fn fail_all(&mut self, error: &str) {
        let events = self.engine.fail(error);
        self.dispatch(events);
        for (_, state) in self.states.drain() {
            let _ = state
                .response_tx
                .send(GenerateEvent::Error(error.to_string()));
        }
        for request in self.request_rx.try_iter() {
            if let ModelRequest::Generate { response_tx, .. } = request {
                let _ = response_tx.send(GenerateEvent::Error(error.to_string()));
            }
        }
        self.batch_metrics.set_active_count(0);
        self.batch_metrics.set_queue_depth(0);
    }
}

impl BatchEngine for RngdServeWorker {
    fn serve(&mut self) {
        tracing::info!(
            "RNGD serve worker starting (continuous batching, up to {} sequences, greedy, stop strings)",
            self.engine.max_active()
        );
        loop {
            self.evict_cancelled();
            // With no work, block for the next request so the thread does not
            // spin; otherwise take what arrived and run a call.
            let idle = self.engine.is_idle();
            if idle {
                self.batch_observability.scheduler_idle();
            }
            self.drain_incoming(idle && !self.shutdown);
            self.evict_cancelled();
            self.update_gauges();
            if self.engine.is_idle() {
                if self.shutdown {
                    break;
                }
                continue;
            }
            match self.engine.pump() {
                Ok(events) => {
                    self.batch_observability.record_scheduler_step();
                    let decoded = (events.iter())
                        .filter(|event| matches!(event, Event::Token { .. }))
                        .count();
                    if decoded > 0 {
                        self.batch_observability.record_decode_step(decoded);
                    }
                    self.dispatch(events);
                    self.update_gauges();
                }
                Err(error) => {
                    // A failed call leaves the device unusable: answer every
                    // request and stop, as the plugin's contract requires.
                    tracing::error!("RNGD call failed: {error}");
                    self.fail_all(&format!("RNGD call failed: {error}"));
                    break;
                }
            }
        }
        self.batch_observability.scheduler_idle();
        tracing::info!("RNGD serve worker stopped");
    }
}
