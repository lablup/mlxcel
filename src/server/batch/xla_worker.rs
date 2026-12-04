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

//! OpenXLA / IREE serve worker (issue #449 M3 Stage 2c).
//!
//! [`XlaServeWorker`] adapts the `mlxcel-xla` continuous-batching engine
//! ([`XlaBatchEngine`]) to the server's [`BatchEngine`](super::BatchEngine)
//! contract, so `ModelProvider` drives the OpenXLA backend through the same
//! request/event seam as the MLX [`BatchScheduler`](super::BatchScheduler). The
//! serve loop drains [`ModelRequest`]s, tokenizes each prompt, submits it to the
//! engine, pumps the engine one step at a time, and maps each per-request
//! [`EngineEvent`] back to a [`GenerateEvent`] on that request's channel, reusing
//! the server's [`StreamingDecodeState`] for byte-fallback-safe detokenization.
//!
//! Text and qualified LLaVA image requests share this path. Image decoding and
//! host vision execution run through a bounded preprocessing stage, then enter
//! the same engine as an owned prepared prefill. This path honors `max_tokens`,
//! the model's EOS ids,
//! sampling (temperature / top-k / top-p / min-p / seed, #449 M3 Stage 2d), the
//! history-based penalties (repetition / frequency / presence / DRY, #449 M3
//! Stage 2d, applied host-side in the engine's sampler with the same math and
//! order as the MLX path), and stop strings (#449 M3 Stage 2d): a
//! [`StopMatcher`] withholds any decoded tail that could begin a stop string and
//! ends the request at the earliest full match, excluding the stop string and
//! everything after it from the output (the same rule as
//! [`apply_stop_sequences`](crate::server::anthropic_translator::apply_stop_sequences),
//! applied incrementally so it is safe across token boundaries). Requests that
//! need features the engine cannot provide are rejected with a clear error rather
//! than served wrong: logprobs (no logit readback), structured / JSON-schema
//! output (no constraint masking), video, and modalities not qualified by the
//! loaded bundle. Gemma3n audio uses a bounded worker-owned split IREE runtime.
//!
//! Compiled only under `xla-iree` (real IREE execution). The MLX serving path is
//! untouched.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use mlxcel_core::session::PreparedPrefill;
use mlxcel_xla::{
    ContextCapacityError, DeepStackPreparedPrefill, EngineEvent, FinishReason as XlaFinishReason,
    Gemma3nPreparedPrefill, SampleParams, XlaBatchEngine,
};

use super::BatchEngine;
use super::observability::BatchObservability;
use super::stop_matcher::StopMatcher;
use super::xla_audio_preprocess::{AudioPreprocessLimits, AudioPreprocessStage};
use super::xla_gemma3n_audio::Gemma3nAudioStageConfig;
use super::xla_preprocess::ImagePreprocessStage;
use crate::audio::AudioFamilyPolicy;
use crate::server::ServerGenerateOptions;
use crate::server::media::MediaRequestMetadata;
use crate::server::model_provider::model_worker::StreamingDecodeState;
use crate::server::model_provider::{GenerateEvent, ModelRequest, PrefillStats, TokenMeta};
use crate::server::state::BatchMetrics;
use crate::tokenizer::MlxcelTokenizer;

/// The overload answer a queue-depth refusal sends. Byte-identical to the MLX
/// scheduler's prefill-queue rejection so one client contract covers both
/// backends.
const QUEUE_FULL_MESSAGE: &str = "Server busy: prefill queue full";

#[path = "xla_worker_admission.rs"]
mod admission;
#[cfg(test)]
#[path = "xla_worker_tests.rs"]
mod tests;

pub(crate) trait XlaServingEngine {
    fn b_max(&self) -> usize;
    /// The largest static shape this engine can admit into. With capacity
    /// buckets that is the largest bucket, because it bounds every request the
    /// engine will accept.
    fn context_capacity(&self) -> usize;
    fn compatibility_fingerprint(&self) -> u64 {
        0
    }
    fn is_idle(&self) -> bool;
    fn pending_len(&self) -> usize;
    fn active_len(&self) -> usize;
    fn submit(
        &mut self,
        prompt: &[i32],
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String>;
    fn submit_prepared(
        &mut self,
        prepared: PreparedPrefill,
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String>;
    fn submit_gemma3n_prepared(
        &mut self,
        prepared: Gemma3nPreparedPrefill,
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String>;
    fn submit_deepstack_prepared(
        &mut self,
        request: DeepStackPreparedPrefill,
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String>;
    fn cancel(&mut self, req_id: u64) -> bool;
    fn pump(&mut self) -> Result<Vec<EngineEvent>, String>;
}

/// A bucket set serves exactly like a single engine from the worker's side.
///
/// The worker keys its request state by the id `submit` returned and never
/// inspects which shape ran a request, so routing stays entirely inside the
/// set. Ids are unique across buckets by construction, which is what makes that
/// safe: without it two buckets would hand out the same id and the worker would
/// complete or cancel the wrong request.
impl XlaServingEngine for mlxcel_xla::XlaBucketSet {
    fn b_max(&self) -> usize {
        // Slots are per bucket, so the worker's admission ceiling is the total
        // it could run at once rather than any one bucket's.
        self.b_max_total()
    }

    fn context_capacity(&self) -> usize {
        self.largest_capacity()
    }

    fn compatibility_fingerprint(&self) -> u64 {
        mlxcel_xla::XlaBucketSet::compatibility_fingerprint(self)
    }

    fn is_idle(&self) -> bool {
        mlxcel_xla::XlaBucketSet::is_idle(self)
    }

    fn pending_len(&self) -> usize {
        mlxcel_xla::XlaBucketSet::pending_len(self)
    }

    fn active_len(&self) -> usize {
        mlxcel_xla::XlaBucketSet::active_len(self)
    }

    fn submit(
        &mut self,
        prompt: &[i32],
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String> {
        mlxcel_xla::XlaBucketSet::submit(self, prompt, max_new_tokens, params)
            .map_err(|error| error.to_string())
    }

    fn submit_prepared(
        &mut self,
        prepared: PreparedPrefill,
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String> {
        mlxcel_xla::XlaBucketSet::submit_prepared(self, prepared, max_new_tokens, params)
            .map_err(|error| error.to_string())
    }

    fn submit_gemma3n_prepared(
        &mut self,
        prepared: Gemma3nPreparedPrefill,
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String> {
        mlxcel_xla::XlaBucketSet::submit_gemma3n_prepared(self, prepared, max_new_tokens, params)
            .map_err(|error| error.to_string())
    }

    fn submit_deepstack_prepared(
        &mut self,
        request: DeepStackPreparedPrefill,
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String> {
        mlxcel_xla::XlaBucketSet::submit_deepstack_prepared(self, request, max_new_tokens, params)
            .map_err(|error| error.to_string())
    }

    fn cancel(&mut self, req_id: u64) -> bool {
        mlxcel_xla::XlaBucketSet::cancel(self, req_id)
    }

    fn pump(&mut self) -> Result<Vec<EngineEvent>, String> {
        mlxcel_xla::XlaBucketSet::pump(self)
    }
}

impl XlaServingEngine for XlaBatchEngine {
    fn b_max(&self) -> usize {
        XlaBatchEngine::b_max(self)
    }

    fn context_capacity(&self) -> usize {
        XlaBatchEngine::context_capacity(self)
    }

    fn compatibility_fingerprint(&self) -> u64 {
        XlaBatchEngine::compatibility_fingerprint(self)
    }

    fn is_idle(&self) -> bool {
        XlaBatchEngine::is_idle(self)
    }

    fn pending_len(&self) -> usize {
        XlaBatchEngine::pending_len(self)
    }

    fn active_len(&self) -> usize {
        XlaBatchEngine::active_len(self)
    }

    fn submit(
        &mut self,
        prompt: &[i32],
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String> {
        XlaBatchEngine::submit(self, prompt, max_new_tokens, params)
            .map_err(|error| error.to_string())
    }

    fn submit_prepared(
        &mut self,
        prepared: PreparedPrefill,
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String> {
        XlaBatchEngine::submit_prepared(self, prepared, max_new_tokens, params)
            .map_err(|error| error.to_string())
    }

    fn submit_gemma3n_prepared(
        &mut self,
        prepared: Gemma3nPreparedPrefill,
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String> {
        XlaBatchEngine::submit_gemma3n_prepared(self, prepared, max_new_tokens, params)
            .map_err(|error| error.to_string())
    }

    fn submit_deepstack_prepared(
        &mut self,
        request: DeepStackPreparedPrefill,
        max_new_tokens: usize,
        params: SampleParams,
    ) -> Result<u64, String> {
        XlaBatchEngine::submit_deepstack_prepared(self, request, max_new_tokens, params)
            .map_err(|error| error.to_string())
    }

    fn cancel(&mut self, req_id: u64) -> bool {
        XlaBatchEngine::cancel(self, req_id)
    }

    fn pump(&mut self) -> Result<Vec<EngineEvent>, String> {
        XlaBatchEngine::pump(self)
    }
}

/// Per-active-request state, keyed by the engine's request id.
struct ServeState {
    response_tx: mpsc::Sender<GenerateEvent>,
    cancelled: Arc<AtomicBool>,
    detok: StreamingDecodeState,
    /// Streaming-safe stop-string matcher. Inactive (a pass-through) when the
    /// request set no stop strings, so those requests stream exactly as before.
    stop: StopMatcher,
    start: Instant,
    /// The length this request is prefilled with: the prompt length for text,
    /// and the expanded prepared length (media soft tokens included) for an
    /// image or audio request. It is the one count this loop reports, on the
    /// prefill event, in `usage` and through the count routes, as the batch
    /// scheduler does (issue #2420).
    effective_prefill_len: usize,
    /// Whether the request's single `Prefill` report has been sent. It goes
    /// out before the first `Token` or the terminal `Done`, whichever comes
    /// first, so a streaming route that waits for it (the Anthropic
    /// `message_start`, issue #2337) sees the expanded length.
    prefill_reported: bool,
    max_tokens: usize,
    /// Tokens the engine has generated for this request (one per `Token` event,
    /// counted even when detok withholds the piece), reported to `BatchMetrics`
    /// when the sequence completes.
    generated_tokens: usize,
}

impl ServeState {
    /// Send this request's prefill report once, stamping the first-token
    /// instant the same way the batch scheduler's `stamp_first_token` does.
    /// The engine admits and prefills inside `pump`, so the first event the
    /// worker sees for a request is also the moment its prefill is known to
    /// be done. A later call is a no-op.
    fn report_prefill(&mut self, at: Instant) {
        if self.prefill_reported {
            return;
        }
        self.prefill_reported = true;
        self.detok.stamp_first_token(at);
        let _ = self.response_tx.send(GenerateEvent::Prefill(PrefillStats {
            prompt_tokens: self.effective_prefill_len,
            cached_tokens: 0,
            prompt_ms: at.saturating_duration_since(self.start).as_millis() as u64,
            processed: self.effective_prefill_len,
            first_token: true,
        }));
    }
}

struct PendingImageState {
    response_tx: mpsc::Sender<GenerateEvent>,
    cancelled: Arc<AtomicBool>,
    prompt_tokens: Vec<i32>,
    params: SampleParams,
    stop_sequences: Vec<String>,
    max_tokens: usize,
    start: Instant,
}

struct PendingAudioState {
    response_tx: mpsc::Sender<GenerateEvent>,
    cancelled: Arc<AtomicBool>,
    prompt_tokens: Vec<i32>,
    params: SampleParams,
    stop_sequences: Vec<String>,
    max_tokens: usize,
    start: Instant,
}

/// How many tokens one engine step actually sampled, which is the step's decode
/// width for `/metrics`.
///
/// This is not simply the number of `Token` events: a sequence that ends on EOS
/// still sampled a token, but the engine withholds that id because it is a
/// control token rather than output (issue #963). Each `Finished` with
/// [`XlaFinishReason::Stop`] therefore stands for exactly one sampled-but-
/// withheld token, while a `Length` finish always accompanies its emitted
/// `Token`. Counting both keeps the throughput metric measuring device work.
fn sampled_token_count(events: &[EngineEvent]) -> usize {
    events
        .iter()
        .filter(|event| {
            matches!(
                event,
                EngineEvent::Token { .. }
                    | EngineEvent::Finished {
                        reason: XlaFinishReason::Stop,
                        ..
                    }
            )
        })
        .count()
}

/// Server-side worker that serves requests through the OpenXLA continuous-batching
/// engine. Built and run on a single worker thread (see
/// `model_worker::spawn_xla_model_worker`).
pub(crate) struct XlaServeWorker<E = XlaBatchEngine> {
    engine: E,
    tokenizer: MlxcelTokenizer,
    request_rx: mpsc::Receiver<ModelRequest>,
    /// Active requests, keyed by the engine req id `submit` returned.
    states: HashMap<u64, ServeState>,
    /// Batch metrics surfaced by the `/metrics` endpoint, populated the same way
    /// the MLX `BatchScheduler` populates them (active count + queue depth gauges,
    /// per-sequence completion), so the OpenXLA serve path is observable too.
    batch_metrics: Arc<BatchMetrics>,
    /// Cumulative serve counters (`/metrics`): sequences started/completed and
    /// prefill/decode token throughput. The cache-pool / paged gauges are
    /// MLX-specific and stay zero for this path (it has neither).
    batch_observability: Arc<BatchObservability>,
    image_preprocessor: Option<ImagePreprocessStage>,
    pending_images: HashMap<u64, PendingImageState>,
    next_image_job_id: u64,
    audio_preprocessor: Option<AudioPreprocessStage>,
    /// The audio stage is the unified Phi4MM image/audio producer rather than
    /// an audio-only family producer.
    phi4mm_media_preprocessor: bool,
    audio_policy: Option<AudioFamilyPolicy>,
    pending_audio: HashMap<u64, PendingAudioState>,
    next_audio_job_id: u64,
    context_capacity: usize,
    /// `--max-queue-depth`: the most requests the engine may hold queued and not
    /// yet admitted. The MLX `BatchScheduler` bounds its own prefill queue the
    /// same way and answers `Server busy` past it; the OpenXLA path has no second
    /// admission point, so without this the queue is unbounded and every queued
    /// multimodal request keeps its whole static-shape embeddings payload alive.
    queue_depth_limit: usize,
    shutdown: bool,
}

impl<E: XlaServingEngine> XlaServeWorker<E> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        engine: E,
        tokenizer: MlxcelTokenizer,
        model_path: std::path::PathBuf,
        device: String,
        queue_depth_limit: usize,
        request_rx: mpsc::Receiver<ModelRequest>,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Result<Self, String> {
        let context_capacity = engine.context_capacity();
        let image_preprocessor =
            ImagePreprocessStage::spawn_for_model(model_path.clone(), engine.b_max())?;
        let phi4mm_media_preprocessor = crate::models::get_model_type(&model_path)
            .map_err(|error| error.to_string())?
            == crate::models::ModelType::Phi4MMVLM;
        let (audio_preprocessor, audio_policy) = if phi4mm_media_preprocessor {
            let policy =
                crate::multimodal::phi4mm_xla_audio::load_phi4mm_audio_policy(&model_path)?;
            let producer_path = model_path.clone();
            let stage = AudioPreprocessStage::spawn_with_loader(
                AudioPreprocessLimits::default(),
                batch_observability.clone(),
                move || {
                    crate::multimodal::phi4mm_xla_audio::Phi4MmXlaAudioProducer::load_multimodal(
                        &producer_path,
                        &device,
                        context_capacity,
                    )
                },
            )?;
            (Some(stage), Some(policy))
        } else {
            let audio_config = Gemma3nAudioStageConfig::from_model(
                &model_path,
                &device,
                context_capacity,
                engine.compatibility_fingerprint(),
                &tokenizer,
            )?;
            let audio_policy = audio_config.as_ref().map(Gemma3nAudioStageConfig::policy);
            let audio_preprocessor = audio_config
                .map(|config| {
                    config.spawn(
                        AudioPreprocessLimits::default(),
                        batch_observability.clone(),
                    )
                })
                .transpose()?;
            (audio_preprocessor, audio_policy)
        };
        Ok(Self {
            engine,
            tokenizer,
            request_rx,
            states: HashMap::new(),
            batch_metrics,
            batch_observability,
            image_preprocessor,
            pending_images: HashMap::new(),
            next_image_job_id: 0,
            audio_preprocessor,
            phi4mm_media_preprocessor,
            audio_policy,
            pending_audio: HashMap::new(),
            next_audio_job_id: 0,
            context_capacity,
            queue_depth_limit,
            shutdown: false,
        })
    }
}

impl<E: XlaServingEngine> XlaServeWorker<E> {
    /// Refresh the active-count and queue-depth gauges from the engine. Cheap
    /// (two atomic stores), called each serve iteration so `/metrics` tracks the
    /// live batch.
    fn update_gauges(&self) {
        self.batch_metrics
            .set_active_count(self.engine.active_len());
        self.batch_metrics
            .set_queue_depth(self.engine.pending_len());
    }

    /// Whether the engine already holds `queue_depth_limit` requests that are
    /// queued and not yet admitted, i.e. whether `--max-queue-depth` refuses
    /// this one.
    ///
    /// This is the OpenXLA path's only admission bound: the HTTP layer has no
    /// concurrency limit, the request channel is unbounded, and the engine's
    /// queue is a plain `VecDeque`. Counting queued-but-not-admitted (not the
    /// active batch) is what the MLX scheduler's own bound counts, so the two
    /// backends refuse the same request under the same setting.
    fn queue_full(&self) -> bool {
        self.engine.pending_len() >= self.queue_depth_limit
    }

    /// Answer a request the queue-depth bound refuses.
    fn reject_queue_full(response_tx: mpsc::Sender<GenerateEvent>) {
        let _ = response_tx.send(GenerateEvent::Error(QUEUE_FULL_MESSAGE.to_string()));
    }

    /// The generation budget a request may carry, clamped to the room the widest
    /// loaded shape leaves after its prefill, or `None` when the prompt alone
    /// already fills the capacity.
    ///
    /// The engine admits on `effective_prompt_len + max_new_tokens <=
    /// context_capacity` (there is no KV migration between shapes), while the
    /// server's budget for an omitted `max_tokens` is the checkpoint's context
    /// window: `--n-predict -1` is the default, and `resolve_default_max_tokens`
    /// turns it into the model's `max_position_embeddings`, which is thousands
    /// of tokens wide and larger than any OpenXLA graph. Without this clamp the
    /// backend rejects every request that omits the budget, which is the common
    /// client behaviour. Clamping matches the MLX path, which silently clamps an
    /// explicit budget to the effective per-slot window for the same reason.
    ///
    /// The clamp uses the largest capacity, so it only ever rescues requests the
    /// engine would have refused; a budget that fits any bucket is left alone and
    /// still routes by its own size.
    ///
    /// The capacity comes from the engine rather than the worker's cached copy:
    /// they are the same value in production (`new` takes it from the engine),
    /// and asking the engine keeps the check honest in tests that build a worker
    /// directly.
    fn admitted_max_tokens(&self, prefill_len: usize, requested: usize) -> Option<usize> {
        let room = self.engine.context_capacity().saturating_sub(prefill_len);
        let budget = requested.min(room);
        (budget > 0).then_some(budget)
    }

    /// Answer a request whose prompt leaves no room for even one generated token.
    fn reject_no_generation_room(
        &self,
        response_tx: mpsc::Sender<GenerateEvent>,
        prefill_len: usize,
        requested: usize,
    ) {
        let error = ContextCapacityError {
            effective_prompt_len: prefill_len,
            max_new_tokens: requested,
            context_capacity: self.engine.context_capacity(),
        };
        let _ = response_tx.send(GenerateEvent::Error(error.to_string()));
    }

    /// Drop any requests whose client cancelled, freeing their engine slots. A
    /// cancelled request emits no further events (the caller initiated it).
    fn evict_cancelled(&mut self) {
        let ids: Vec<u64> = self
            .states
            .iter()
            .filter(|(_, s)| s.cancelled.load(Ordering::Relaxed))
            .map(|(&id, _)| id)
            .collect();
        for id in ids {
            self.engine.cancel(id);
            self.states.remove(&id);
        }
        let jobs: Vec<u64> = self
            .pending_images
            .iter()
            .filter(|(_, state)| state.cancelled.load(Ordering::Relaxed))
            .map(|(&job_id, _)| job_id)
            .collect();
        for job_id in jobs {
            self.pending_images.remove(&job_id);
        }
        let audio_jobs: Vec<u64> = self
            .pending_audio
            .iter()
            .filter(|(_, state)| state.cancelled.load(Ordering::Relaxed))
            .map(|(&job_id, _)| job_id)
            .collect();
        for job_id in audio_jobs {
            self.pending_audio.remove(&job_id);
        }
    }

    /// Map one engine step's events onto the per-request channels.
    fn dispatch(&mut self, events: Vec<EngineEvent>) {
        for ev in events {
            match ev {
                EngineEvent::Token { req_id, token } => {
                    // Decode the token, run it through the request's stop matcher,
                    // and emit only what is safe to stream. `Some(keep)` means a
                    // stop string matched: finalize the request keeping `keep`
                    // bytes (everything already streamed, before the stop string).
                    let stop_keep = {
                        let Some(state) = self.states.get_mut(&req_id) else {
                            continue;
                        };
                        state.report_prefill(Instant::now());
                        // Count the generated token even if detok withholds the
                        // piece (a mid-multibyte token), so the completion metric
                        // reflects what the engine produced.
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
                EngineEvent::Failed { req_id, error } => {
                    if let Some(state) = self.states.remove(&req_id) {
                        tracing::warn!(req_id, %error, "OpenXLA request failed");
                        if !state.cancelled.load(Ordering::Relaxed) {
                            let _ = state.response_tx.send(GenerateEvent::Error(format!(
                                "OpenXLA request failed: {error}"
                            )));
                        }
                    }
                }
                EngineEvent::Finished { req_id, reason } => {
                    if let Some(mut state) = self.states.remove(&req_id) {
                        // A sequence that ends on its first sampled token (EOS,
                        // withheld by the engine) reaches here with no `Token`,
                        // so its prefill report goes out now, ahead of `Done`.
                        state.report_prefill(Instant::now());
                        let ServeState {
                            response_tx,
                            mut detok,
                            mut stop,
                            start,
                            effective_prefill_len,
                            max_tokens,
                            generated_tokens,
                            ..
                        } = state;
                        self.batch_metrics
                            .record_sequence_completed(generated_tokens);
                        self.batch_observability.record_sequence_completed();
                        // Release any tail held back as a potential stop-string
                        // prefix; ending on EOS/length means it never completed
                        // one, so it is real output and must be streamed first.
                        let tail = stop.flush();
                        if !tail.is_empty() {
                            let _ =
                                response_tx.send(GenerateEvent::Token(tail, TokenMeta::default()));
                        }
                        // Then release any tail the incremental detokenizer held
                        // back (a final token carrying complete text plus a
                        // trailing incomplete UTF-8 byte). It is the last output,
                        // so it follows the stop-matcher tail (issue #633).
                        if let Some(detok_tail) = detok.flush(&self.tokenizer) {
                            let _ = response_tx
                                .send(GenerateEvent::Token(detok_tail, TokenMeta::default()));
                        }
                        let mut result = detok.finish(start, effective_prefill_len, max_tokens);
                        // The engine knows the authoritative reason; prefer it over
                        // the count-based inference in `finish`.
                        result.finish_reason = match reason {
                            XlaFinishReason::Stop => "stop",
                            XlaFinishReason::Length => "length",
                        }
                        .to_string();
                        let _ = response_tx.send(GenerateEvent::Done(result));
                    }
                }
            }
        }
    }

    /// Finalize a request that matched a stop string: free its engine slot and
    /// send a terminal `Done` whose text is truncated to `keep_bytes` (the bytes
    /// already streamed, i.e. everything before the stop string). The matcher
    /// withheld the stop string and everything after it, so the non-streaming
    /// result matches what was streamed; the finish reason is `stop`.
    fn finalize_stop(&mut self, req_id: u64, keep_bytes: usize) {
        self.engine.cancel(req_id);
        if let Some(mut state) = self.states.remove(&req_id) {
            // A stop match always follows a `Token`, which already reported
            // prefill; the call keeps the order guaranteed regardless.
            state.report_prefill(Instant::now());
            let ServeState {
                response_tx,
                detok,
                start,
                effective_prefill_len,
                max_tokens,
                generated_tokens,
                ..
            } = state;
            self.batch_metrics
                .record_sequence_completed(generated_tokens);
            self.batch_observability.record_sequence_completed();
            let mut result =
                detok.finish_truncated(keep_bytes, start, effective_prefill_len, max_tokens);
            result.finish_reason = "stop".to_string();
            let _ = response_tx.send(GenerateEvent::Done(result));
        }
    }

    /// Send a terminal `Error` to every in-flight request (used when the engine
    /// fails fatally) and clear them.
    fn fail_all(&mut self, msg: &str) {
        for (_, state) in self.states.drain() {
            let _ = state
                .response_tx
                .send(GenerateEvent::Error(msg.to_string()));
        }
        for (_, state) in self.pending_images.drain() {
            let _ = state
                .response_tx
                .send(GenerateEvent::Error(msg.to_string()));
        }
        for (_, state) in self.pending_audio.drain() {
            let _ = state
                .response_tx
                .send(GenerateEvent::Error(msg.to_string()));
        }
        for request in self.request_rx.try_iter() {
            if let ModelRequest::Generate { response_tx, .. } = request {
                let _ = response_tx.send(GenerateEvent::Error(msg.to_string()));
            }
        }
        self.batch_metrics.set_active_count(0);
        self.batch_metrics.set_queue_depth(0);
    }
}

impl<E: XlaServingEngine> BatchEngine for XlaServeWorker<E> {
    fn serve(&mut self) {
        tracing::info!(
            "OpenXLA serve worker starting (continuous batching, B_max={}, sampling, stop strings)",
            self.engine.b_max()
        );
        loop {
            self.drain_preprocessed();
            self.evict_cancelled();

            // If the engine has no work, block for the next request so the thread
            // does not spin; otherwise pick up any newly queued requests and pump.
            let block = self.engine.is_idle() && !self.shutdown;
            if self.engine.is_idle()
                && self.pending_images.is_empty()
                && self.pending_audio.is_empty()
            {
                self.batch_observability.scheduler_idle();
            }
            self.drain_incoming(block);
            self.drain_preprocessed();
            self.evict_cancelled();
            // Reflect admits/cancels (and a drained-to-idle batch) in the gauges.
            self.update_gauges();

            if self.engine.is_idle() {
                if self.shutdown {
                    break;
                }
                // Idle but not shutdown (e.g. everything drained was cancelled or a
                // zero-budget request): loop and block again.
                continue;
            }

            match self.engine.pump() {
                Ok(events) => {
                    self.batch_observability.record_scheduler_step();
                    // Each `Token` event is one token produced this step across the
                    // active batch, so the count is the step's decode width.
                    let decoded = sampled_token_count(&events);
                    if decoded > 0 {
                        self.batch_observability.record_decode_step(decoded);
                    }
                    self.dispatch(events);
                    // Reflect any sequences that completed this step.
                    self.update_gauges();
                }
                Err(err) => {
                    tracing::error!("OpenXLA engine step failed: {err}");
                    self.fail_all(&format!("OpenXLA engine step failed: {err}"));
                    break;
                }
            }
        }
        self.batch_observability.scheduler_idle();
        tracing::info!("OpenXLA serve worker stopped");
    }
}
