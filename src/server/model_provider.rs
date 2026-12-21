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

//! Model provider with dedicated generation thread
//!
//! Since MLX operations are not thread-safe, we run the model on a dedicated
//! thread and communicate via channels.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;
use mlxcel_core::drafter::DrafterKind;
use mlxcel_core::sampling::TokenLogprobData;

use crate::server::ServerGenerateOptions;
use crate::server::batch::BatchObservability;
use crate::server::media::{MediaRequestMetadata, ResolvedVideo};
use crate::server::state::BatchMetrics;

/// Request-scoped runtime values that cannot live in the public generation
/// options without breaking its construction API.
#[derive(Debug, Clone)]
pub(crate) struct RequestRuntimeDefaults {
    pub decode_timeout: Duration,
    pub diffusion: crate::server::diffusion_worker::DiffusionServeDefaults,
}

impl RequestRuntimeDefaults {
    #[must_use]
    pub fn from_live(live: &crate::server::LiveSettings) -> Self {
        let sampler =
            crate::server::diffusion_worker::parse_diffusion_sampler(&live.diffusion_sampler)
                .unwrap_or_else(|_| {
                    crate::server::diffusion_worker::DiffusionServeDefaults::default().sampler
                });
        Self {
            decode_timeout: Duration::from_secs(live.timeout_seconds),
            diffusion: crate::server::diffusion_worker::DiffusionServeDefaults::from_flags(
                sampler,
                live.diffusion_threshold,
                live.max_denoising_steps,
                live.diffusing_interval,
            ),
        }
    }
}

/// Request to the model thread
pub(crate) enum ModelRequest {
    Generate {
        prompt: String,
        /// Pre-tokenized prompt ids, produced on the request-dispatch thread via
        /// [`tokenize_prompt_for_generation`] (issue #633). When `Some`, the
        /// scheduler uses these directly instead of tokenizing `prompt` on its
        /// own thread; `None` falls back to scheduler-side tokenization. The
        /// `prompt` string is still carried for VLM prompt formatting (e.g.
        /// Moondream3) and diagnostics.
        prompt_token_ids: Option<Vec<i32>>,
        options: ServerGenerateOptions,
        /// Present for HTTP requests that captured a live-settings snapshot.
        /// `None` preserves the legacy worker-owned defaults for existing
        /// programmatic callers.
        runtime: Option<RequestRuntimeDefaults>,
        /// Raw image bytes for VLM (empty for text-only)
        images: Vec<Vec<u8>>,
        /// Raw audio bytes for audio-language models (empty for text/vision-only)
        audio: Vec<Vec<u8>>,
        /// Resolved video items with optional per-video FPS overrides
        /// (hardened). Each entry carries a
        /// [`crate::multimodal::video::VideoSource`] handle the worker
        /// passes to [`crate::multimodal::video::load_video_source`]. On
        /// Unix the handle is fd-backed: the resolver opened the file
        /// after canonicalising and matching against
        /// `MLXCEL_VIDEO_DIR_ALLOWLIST`, and ffmpeg consumes that open
        /// file description (via `/dev/fd/N`) rather than re-opening the
        /// path — closing the canonicalise → ffmpeg-open TOCTOU window.
        /// Empty for non-video requests.
        videos: Vec<ResolvedVideo>,
        /// Declared and resolved media counts retained from the HTTP boundary.
        ///
        /// HTTP request preparation already rejects image declaration/resolution
        /// mismatches. The provider repeats that shared validation for internal
        /// callers, and XLA also uses the metadata for backend capability checks.
        #[cfg_attr(not(feature = "xla-iree"), allow(dead_code))]
        media: MediaRequestMetadata,
        /// Pending-depth reservation for dedicated single-stream workers.
        ///
        /// `None` for BatchScheduler and XLA paths, which own the same gauge
        /// internally. Dedicated DiffusionGemma, LLaDA-2, and Florence-2 paths
        /// drop this as soon as the request is dequeued.
        queue_reservation: Option<SingleStreamQueueReservation>,
        response_tx: mpsc::Sender<GenerateEvent>,
        /// Cancellation flag set by the SSE sender when the client disconnects.
        /// The `BatchScheduler` polls this to abort orphaned sequences.
        cancelled: Arc<AtomicBool>,
    },
    /// Background prompt-cache warm-up for the next turn's history prefix
    /// (issue #1144).
    ///
    /// Carries no `response_tx` and no queue reservation: nothing waits on it
    /// and no client is billed for it. The scheduler runs it only when it has
    /// nothing else to do, and drops it silently under any pressure, because a
    /// skipped warm-up degrades to the #1143 boundary-snapshot hit rather than
    /// to an error.
    PromptCacheWarmup {
        /// The next turn's expected history prefix, already tokenized: the
        /// conversation including the reply that just finished, re-rendered
        /// with `add_generation_prompt = false`.
        tokens: Vec<i32>,
        /// Cache-key metadata, so the warm-up lands in the same bucket the
        /// next turn will look in.
        ctx: crate::server::config::PromptCacheRequestContext,
    },
    Shutdown,
}

pub(crate) struct SingleStreamQueueReservation {
    batch_metrics: Arc<BatchMetrics>,
}

enum QueueReservationMode {
    Auto,
    PreReserved(Option<SingleStreamQueueReservation>),
}

#[derive(Debug, thiserror::Error)]
#[error("Queue depth limit reached: max_queue_depth={max_queue_depth}")]
pub(crate) struct QueueFullError {
    pub(crate) max_queue_depth: usize,
}

#[derive(Debug, thiserror::Error)]
#[error("the chat worker has exited; check the server log")]
pub(crate) struct ChatWorkerGoneError;

impl SingleStreamQueueReservation {
    fn try_new(batch_metrics: Arc<BatchMetrics>, max_queue_depth: usize) -> Result<Self> {
        if batch_metrics.try_reserve_queue_slot(max_queue_depth) {
            Ok(Self { batch_metrics })
        } else {
            Err(anyhow::Error::new(QueueFullError { max_queue_depth }))
        }
    }
}

impl Drop for SingleStreamQueueReservation {
    fn drop(&mut self) {
        self.batch_metrics.release_queue_slot();
    }
}

/// Whether the model at `model_path` is served one request at a time, so the
/// provider admits requests against the single-stream queue.
///
/// Nemotron-Labs-Diffusion is single-stream only in a model-owned decode
/// mode: `nld_generation_mode` is the server's `--generation-mode`, and
/// without it the checkpoint's `default_generation_mode` decides. `ar` keeps
/// the batched scheduler. The argument does not affect other families.
pub(crate) fn uses_single_stream_queue_admission(
    model_path: &std::path::Path,
    nld_generation_mode: Option<&str>,
) -> bool {
    crate::models::get_model_type(model_path).is_ok_and(|model_type| match model_type {
        crate::models::ModelType::DiffusionGemma
        | crate::models::ModelType::Llada2Moe
        | crate::models::ModelType::Florence2VLM
        | crate::models::ModelType::NemotronParseVLM
        | crate::models::ModelType::NemotronVoiceChat => true,
        crate::models::ModelType::NemotronLabsDiffusion => {
            crate::server::nld_serve::resolve_serve_mode(model_path, nld_generation_mode)
                .is_some_and(|mode| {
                    mode != crate::models::nemotron_labs_diffusion::NldGenerationMode::Ar
                })
        }
        _ => false,
    })
}

/// Whether the configured worker uses the local non-speculative scheduler
/// path covered by request-memory admission. Check runtime/model eligibility
/// separately: a checkpoint architecture does not identify its serving engine.
// Used by: NemotronH provider admission and model-worker scheduler policy setup.
pub(crate) fn request_memory_worker_path_supported(
    has_pipeline: bool,
    tp_size: usize,
    serving_mode: crate::distributed::disaggregated::ServingMode,
    has_speculation: bool,
) -> bool {
    use crate::distributed::disaggregated::ServingMode;
    !has_pipeline
        && tp_size == 1
        && matches!(serving_mode, ServingMode::Hybrid | ServingMode::Router)
        && !has_speculation
}

// Used by: NemotronH scheduler-backed provider constructors; pure device input
// keeps CPU/non-Metal bypass tests independent of the process-global MLX device.
// `single_slot_scheduler` must match the scheduler's request-memory policy: native decode
// batches use normal paged admission and do not emit this one-shot handshake.
fn request_memory_provider_wait_enabled(
    worker_path_supported: bool,
    metal_gpu: bool,
    model_type: Option<crate::models::ModelType>,
    single_slot_scheduler: bool,
) -> bool {
    worker_path_supported
        && metal_gpu
        && single_slot_scheduler
        && matches!(model_type, Some(crate::models::ModelType::NemotronH))
}

// Used by: NemotronH legacy sequential provider. The legacy worker still uses
// BatchScheduler at width one; it forwards TP but not PP, serving roles, or
// speculation. Match its actual execution, not those ignored request settings.
fn legacy_request_memory_admission_enabled(
    tp_size: usize,
    metal_gpu: bool,
    model_type: Option<crate::models::ModelType>,
) -> bool {
    request_memory_provider_wait_enabled(
        request_memory_worker_path_supported(
            false,
            tp_size,
            crate::distributed::disaggregated::ServingMode::Hybrid,
            false,
        ),
        metal_gpu,
        model_type,
        true,
    )
}

// Used by: NemotronH scheduler-backed provider constructors.
fn uses_request_memory_admission(
    model_path: &std::path::Path,
    config: &model_worker::WorkerSchedulerConfig,
) -> bool {
    request_memory_provider_wait_enabled(
        request_memory_worker_path_supported(
            config.pipeline_parallel_runtime.is_some(),
            config.tensor_parallel.tp_size,
            config.serving_mode,
            !matches!(
                config.speculative_dispatch,
                crate::server::SpeculativeDispatch::Disabled
            ),
        ),
        cfg!(all(target_os = "macos", feature = "metal")) && mlxcel_core::default_device_is_gpu(),
        crate::models::get_model_type(model_path).ok(),
        config.max_batch_size == 1,
    )
}

/// The refusal for a prompt longer than the context, in upstream's wording
/// (b10621 `ERROR_TYPE_EXCEED_CONTEXT_SIZE`, #1472). The route layer classifies
/// the failure by this text.
pub(crate) fn context_exceeded_message(request_tokens: usize, max: usize) -> String {
    format!(
        "request ({request_tokens} tokens) exceeds the available context size ({max} tokens), \
         try increasing it"
    )
}

/// A request-local gate on the expanded media prompt. Once the scheduler
/// takes the check, leaving that scope acknowledges admission processing.
/// Worker errors remain on the generation channel.
#[derive(Debug, Clone)]
pub(crate) struct ExpandedPromptCheck {
    pub(crate) context: usize,
    trigger: usize,
    compaction_tokens: Arc<std::sync::atomic::AtomicUsize>,
    worker: Option<mpsc::Sender<Option<usize>>>,
}

impl ExpandedPromptCheck {
    pub(crate) fn new(context: usize, trigger: usize) -> Self {
        Self {
            context,
            trigger,
            compaction_tokens: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            worker: None,
        }
    }

    pub(crate) fn worker_channel(&mut self) -> mpsc::Receiver<Option<usize>> {
        let (sender, receiver) = mpsc::channel();
        self.worker = Some(sender);
        receiver
    }

    pub(crate) fn message(&self, tokens: usize) -> String {
        if tokens >= self.context {
            context_exceeded_message(tokens, self.context)
        } else {
            format!(
                "request ({tokens} tokens) reached the compaction threshold ({})",
                self.trigger
            )
        }
    }

    pub(crate) fn compaction_tokens(&self) -> Option<usize> {
        let tokens = self.compaction_tokens.load(Ordering::Acquire);
        (tokens != 0).then_some(tokens)
    }
}

pub(crate) struct ExpandedPromptAdmission {
    check: ExpandedPromptCheck,
    overflow: Option<usize>,
}

impl ExpandedPromptAdmission {
    pub(crate) fn check(&mut self, tokens: usize) -> bool {
        if tokens < self.check.trigger {
            return true;
        }
        self.overflow = Some(tokens);
        false
    }

    pub(crate) fn message(&self, tokens: usize) -> String {
        self.check.message(tokens)
    }
}

impl Drop for ExpandedPromptAdmission {
    fn drop(&mut self) {
        if !thread::panicking()
            && let Some(worker) = self.check.worker.take()
        {
            let _ = worker.send(self.overflow);
        }
    }
}

type HttpAdmissionSender = Arc<Mutex<Option<tokio::sync::oneshot::Sender<Result<()>>>>>;

/// Provider-owned HTTP acknowledgement and optional scheduler context check.
#[derive(Debug, Clone)]
pub struct AdmissionNotification {
    http: Option<HttpAdmissionSender>,
    expanded: Option<ExpandedPromptCheck>,
}

impl AdmissionNotification {
    pub(crate) fn install_expanded_check(
        options: &mut ServerGenerateOptions,
        check: Option<ExpandedPromptCheck>,
    ) {
        if let Some(check) = check {
            options.admission_notification = Some(Self {
                http: None,
                expanded: Some(check),
            });
        }
    }

    /// The window of the installed expanded-prompt check, for route tests.
    #[cfg(test)]
    pub(crate) fn expanded_context(&self) -> Option<usize> {
        self.expanded.as_ref().map(|check| check.context)
    }

    pub(crate) fn take_expanded_check(
        options: &mut ServerGenerateOptions,
    ) -> Option<ExpandedPromptAdmission> {
        Some(ExpandedPromptAdmission {
            check: options.admission_notification.as_mut()?.expanded.take()?,
            overflow: None,
        })
    }

    fn complete<T>(self, result: &Result<T>) {
        let result = match result {
            Ok(_) => Ok(()),
            Err(error) => {
                if let Some(rejection) =
                    error.downcast_ref::<crate::execution::request_memory::RequestMemoryRejection>()
                {
                    Err(anyhow::Error::new(*rejection))
                } else if let Some(queue) = error.downcast_ref::<QueueFullError>() {
                    Err(anyhow::Error::new(QueueFullError {
                        max_queue_depth: queue.max_queue_depth,
                    }))
                } else if error.downcast_ref::<ChatWorkerGoneError>().is_some() {
                    Err(anyhow::Error::new(ChatWorkerGoneError))
                } else {
                    Err(anyhow::anyhow!(error.to_string()))
                }
            }
        };
        if let Some(http) = self.http
            && let Ok(mut sender) = http.lock()
            && let Some(sender) = sender.take()
        {
            let _ = sender.send(result);
        }
    }
}

/// Dropping an HTTP handler before admission must cancel its queued work even
/// though its blocking generation task cannot be aborted by Tokio.
pub(crate) struct AdmissionWaiter {
    receiver: Option<tokio::sync::oneshot::Receiver<Result<()>>>,
    cancelled: Arc<AtomicBool>,
    admitted: bool,
}

impl AdmissionWaiter {
    // Used by: NemotronH (guarded), all other serving models (immediate bypass).
    pub(crate) fn arm(options: &mut ServerGenerateOptions, cancelled: Arc<AtomicBool>) -> Self {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let notification = options
            .admission_notification
            .get_or_insert(AdmissionNotification {
                http: None,
                expanded: None,
            });
        notification.http = Some(Arc::new(Mutex::new(Some(sender))));
        Self {
            receiver: Some(receiver),
            cancelled,
            admitted: false,
        }
    }

    pub(crate) async fn wait(mut self) -> Result<()> {
        let result = match self.receiver.take() {
            Some(receiver) => receiver
                .await
                .unwrap_or_else(|_| Err(anyhow::Error::new(ChatWorkerGoneError))),
            None => Err(anyhow::Error::new(ChatWorkerGoneError)),
        };
        self.admitted = result.is_ok();
        result
    }
}

impl Drop for AdmissionWaiter {
    fn drop(&mut self) {
        if !self.admitted {
            self.cancelled.store(true, Ordering::Release);
        }
    }
}

/// Ties blocking worker work to the async caller that owns this guard.
#[derive(Default)]
pub(crate) struct CancelOnDrop(Arc<AtomicBool>);

impl CancelOnDrop {
    pub(crate) fn token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.0)
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn await_expanded_admission(
    receiver: &mpsc::Receiver<Option<usize>>,
    cancelled: &AtomicBool,
    timeout: Duration,
) -> Result<Option<usize>> {
    let started = Instant::now();
    loop {
        anyhow::ensure!(
            !cancelled.load(Ordering::Acquire),
            "request cancelled before media admission"
        );
        let remaining = timeout.saturating_sub(started.elapsed());
        match receiver.recv_timeout(remaining.min(Duration::from_millis(100))) {
            Ok(overflow) => {
                anyhow::ensure!(
                    !cancelled.load(Ordering::Acquire),
                    "request cancelled before media admission"
                );
                return Ok(overflow);
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(anyhow::Error::new(ChatWorkerGoneError));
            }
            Err(mpsc::RecvTimeoutError::Timeout) if started.elapsed() >= timeout => {
                cancelled.store(true, Ordering::Release);
                anyhow::bail!(
                    "model worker did not complete media admission within {}s",
                    timeout.as_secs()
                );
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}

// Used by: NemotronH scheduler-backed text serving, independent of HTTP dialect.
fn await_request_admission(
    receiver: &mpsc::Receiver<GenerateEvent>,
    cancelled: &AtomicBool,
) -> Result<()> {
    loop {
        if cancelled.load(Ordering::Acquire) {
            anyhow::bail!("request cancelled before memory admission");
        }
        match receiver.recv_timeout(Duration::from_millis(100)) {
            Ok(GenerateEvent::Admitted) => return Ok(()),
            Ok(GenerateEvent::RequestMemoryRejected(error)) => {
                return Err(anyhow::Error::new(error));
            }
            Ok(GenerateEvent::Error(error)) => return Err(anyhow::anyhow!(error)),
            Ok(_) => {
                anyhow::bail!("model worker emitted generation output before memory admission")
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(anyhow::Error::new(ChatWorkerGoneError));
            }
        }
    }
}

/// Events from generation
pub enum GenerateEvent {
    /// Admission completed before request cache or GPU work.
    Admitted,
    /// Predictable memory rejection, preserving its typed HTTP discriminator.
    RequestMemoryRejected(crate::execution::request_memory::RequestMemoryRejection),
    Token(String, TokenMeta),
    /// Token with associated log probability data (emitted when logprobs are enabled)
    TokenWithLogprobs(String, TokenMeta, TokenLogprobData),
    /// One-shot prefill snapshot, emitted when the first decoded token is
    /// stamped and therefore before the first [`GenerateEvent::Token`] of the
    /// same request (issue #1441).
    ///
    /// b10621 attaches the real prefill figures to every streaming frame under
    /// `timings_per_token`, and the streaming route cannot wait for
    /// [`GenerateEvent::Done`] to learn them. A consumer that does not care
    /// ignores the variant; nothing else in the stream changes.
    Prefill(PrefillStats),
    Done(GenerationResult),
    Error(String),
}

/// Per-frame token metadata carried alongside a decoded text piece (#1477).
///
/// b10621's native streaming frame reports `tokens` (the id of the token that
/// produced the frame) and `tokens_predicted` (the slot's generated-token count
/// after it), and the streaming route cannot re-derive either from the text: a
/// byte-level BPE piece is not a token boundary, and a piece held back by the
/// stop matcher spans several tokens. Both figures therefore ride with the
/// piece.
///
/// Every field is `None` from a backend that emits text spans with no 1:1
/// decoded token behind them (the diffusion worker's denoised spans, the
/// Florence-2 renderer, a detokenizer tail flush), which is why
/// [`Default`] is the "nothing to report" value rather than a zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenMeta {
    /// Full replacement text, not an append-only token.
    pub diffusion_snapshot: bool,
    /// The id of the token that produced this piece; b10621's per-frame
    /// `tokens` array is exactly `[token_id]`.
    pub token_id: Option<i32>,
    /// Generated tokens so far, including this one; b10621's `n_decoded`,
    /// reported on the frame as `tokens_predicted`. Counting emitted frames
    /// instead undercounts whenever the stop matcher or the incremental
    /// detokenizer held a piece back.
    pub decoded: Option<usize>,
}

/// What prefill produced, measured once per request when the first token is
/// stamped (issue #1441).
///
/// The three figures are the ones b10621's `timings` block reports before
/// decode has finished: `prompt_tokens` is the whole prompt, `cached_tokens`
/// the leading part of it the KV prefix cache supplied, and `prompt_ms` the
/// time to the first token, which is the same quantity
/// `GenerationResult::prompt_eval_ms` carries at the end of the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrefillStats {
    /// Whole prompt length in tokens; b10621's `tokens_evaluated`, and the
    /// `total` of its `prompt_progress` block.
    pub prompt_tokens: usize,
    /// Prompt tokens supplied by the KV prefix cache; b10621's `cache_n`, and
    /// the `cache` of its `prompt_progress` block.
    pub cached_tokens: usize,
    /// Milliseconds from request receipt: time to the first decoded token on
    /// the [`first_token`](Self::first_token) snapshot, elapsed-so-far on a
    /// progress one. b10621 reports the same quantity as `prompt_progress`'s
    /// `time_ms`.
    pub prompt_ms: u64,
    /// Prompt tokens the model has evaluated so far, cache-supplied ones
    /// included; b10621's `prompt_progress.processed` (#1477).
    pub processed: usize,
    /// Whether this is the one-shot snapshot taken when the first token is
    /// stamped, rather than a mid-prefill progress observation.
    ///
    /// The two ride one variant on purpose: they carry the same four figures
    /// and differ only in when they are taken, and a second `GenerateEvent`
    /// variant would have to be handled by every consumer (including the code
    /// behind `xla-iree`, which the local test gate never compiles).
    pub first_token: bool,
}

/// Why a generation ended, at the granularity the native `llama-server`
/// response needs (issue #1466).
///
/// [`GenerationResult::finish_reason`] is the OpenAI wire string and collapses
/// an end-of-sequence token and a string stop-sequence match into one `"stop"`.
/// That is correct for the OpenAI routes and insufficient for b10621's
/// `stop_type` / `stopping_word` pair, so the distinction (and the matched
/// string) lives here instead of being re-derived from the text, which is
/// impossible once the stop string has been excluded from it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum StopKind {
    /// Generation ended without reaching the budget: an EOS token, a structured
    /// -output completion, the repetition-loop guard, or an early bail. Maps to
    /// b10621's `stop_type: "eos"`.
    #[default]
    Eos,
    /// The `max_tokens` / `n_predict` budget was reached. Maps to
    /// b10621's `stop_type: "limit"`.
    Limit,
    /// A request-supplied string stop sequence matched. The payload is that
    /// string, which b10621 reports as `stopping_word` and which is excluded
    /// from the returned text. Maps to `stop_type: "word"`.
    Word(String),
    /// The sequence reached the per-slot context bound with context shifting
    /// disabled (#1472). b10621 stops such a slot with `truncated: true` and
    /// `STOP_TYPE_LIMIT`, so this maps to `stop_type: "limit"` and is the one
    /// stop that sets `truncated` on the native response. Distinct from
    /// [`Limit`](Self::Limit) because the token budget was NOT reached.
    ContextExhausted,
}

impl StopKind {
    /// The matched stop string, when a string stop sequence ended the request.
    pub fn word(&self) -> Option<&str> {
        match self {
            StopKind::Word(w) => Some(w.as_str()),
            _ => None,
        }
    }
}

/// Per-request speculative-decoding acceptance counters (issue #1314).
///
/// The scheduler already computes these for every drafted request and used to
/// discard them into a `tracing` line, which no client can read. Carrying them
/// on [`GenerationResult`] is what lets `/completion` and `/v1/chat/completions`
/// answer "did speculation help *this* request", the question an operator
/// tuning `--draft-max` / `--draft-block-size` and a client A/B-ing the two
/// decode paths both need.
///
/// `Copy` and allocation-free on purpose: the non-speculative path carries
/// [`None`] and pays nothing, and the speculative path pays four machine words
/// once per request rather than a `String` per finish.
///
/// The realized mean accepted length per round is
/// `(draft_n_accepted + draft_rounds) / draft_rounds`, because every round
/// emits its accepted drafts plus one bonus token. It is left to the client
/// rather than reported, so a client that wants a different aggregate is not
/// stuck with this one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeStats {
    /// Which drafter served the request. Mirrors
    /// [`crate::server::SpeculativeDispatch::drafter_kind`]; rendered on the
    /// wire through [`DrafterKind::as_str`].
    pub draft_kind: DrafterKind,
    /// Verify rounds this request executed.
    pub draft_rounds: usize,
    /// Draft tokens proposed across all rounds. b10621 spells this `draft_n`.
    pub draft_n: usize,
    /// Draft tokens the target accepted across all rounds. b10621 spells this
    /// `draft_n_accepted`.
    pub draft_n_accepted: usize,
}

impl SpeculativeStats {
    /// Build the counters for a finished speculative run, or [`None`] when the
    /// run drafted nothing.
    ///
    /// A zero-round run is a request that finished inside prefill (immediate
    /// EOS, or `max_tokens == 1`): speculation never got a chance to help or
    /// hurt it, so reporting zeros would tell a client a drafter ran and
    /// accepted nothing. Omitting the block instead keeps "no drafter" and
    /// "drafter accepted nothing" distinguishable, which is the whole point of
    /// reporting acceptance at all.
    ///
    /// Both counts are required to be non-zero rather than the round count
    /// alone. b10621 gates its own `draft_n` / `draft_n_accepted` pair on
    /// `draft_n > 0`, and mlxcel reproduces that gate rather than one that
    /// merely coincides with it: every round both drafters run today proposes
    /// at least one token, so the two conditions agree, and requiring both
    /// keeps them agreeing if a future drafter can propose an empty block.
    #[must_use]
    pub(crate) fn from_counts(
        draft_kind: DrafterKind,
        draft_rounds: usize,
        draft_n: usize,
        draft_n_accepted: usize,
    ) -> Option<Self> {
        (draft_rounds > 0 && draft_n > 0).then_some(Self {
            draft_kind,
            draft_rounds,
            draft_n,
            draft_n_accepted,
        })
    }
}

/// Result of a generation
#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub generation_time_ms: u64,
    pub prompt_eval_ms: u64,
    /// Duration of the timed decode window, in milliseconds.
    ///
    /// When [`decode_window_tokens`](Self::decode_window_tokens) is `Some`,
    /// this is the interval from the first token to the finish
    /// (`generation_time_ms - prompt_eval_ms`), the window that count
    /// describes. When it is `None`, the producer could not separate its
    /// prompt or encoder pass from the decode loop, and this is the request's
    /// whole wall time instead (Florence-2, Nemotron-Parse). The llama-server
    /// `predicted_ms` field and counters read this value either way.
    pub generation_only_ms: u64,
    /// Tokens produced inside the [`generation_only_ms`](Self::generation_only_ms)
    /// window, or `None` when the producer has no isolated decode window.
    ///
    /// This is the numerator of the per-request decode rate (issue #2938),
    /// following the rule in `docs/benchmarks.md` "How decode tok/s is
    /// counted": a producer whose first token comes out of prefill reports
    /// `completion_tokens - 1`, one that produces every token inside the
    /// window reports `completion_tokens`. `None` makes the `/metrics` decode
    /// histogram skip the request rather than record a wall-time rate.
    pub decode_window_tokens: Option<usize>,
    pub finish_reason: String,
    /// Why generation ended, distinguishing a string stop-sequence match from
    /// an EOS token and from the length limit (issue #1466). `finish_reason`
    /// stays the OpenAI string and cannot express that three-way split.
    pub stop_kind: StopKind,
    /// Per-token log probability data; `None` when logprobs were not requested
    pub logprobs: Option<Vec<TokenLogprobData>>,
    /// Number of prompt tokens that were satisfied by the KV prefix cache.
    ///
    /// Non-zero only when the prompt-prefix cache feature is active and the
    /// scheduler adopted a detached cache for this request. Exposed in the
    /// OpenAI response body as `usage.prompt_tokens_details.cached_tokens`.
    pub cached_tokens: usize,
    /// Every token id generated for this request, in order (#1477).
    ///
    /// b10621's native `/completion` returns them in the top-level `tokens`
    /// array under `return_tokens`, and they cannot be re-derived from `text`:
    /// a string stop sequence excludes its matched text from the response
    /// while its tokens still count, and re-tokenizing the answer is not
    /// guaranteed to reproduce the sampled ids. Empty from a backend that
    /// generates without per-token ids (diffusion, the Florence-2 renderer).
    pub generated_token_ids: Vec<i32>,
    /// Structured task output for families whose parsed answer carries
    /// coordinates (Florence-2 boxes / quad boxes / polygons / OCR regions,
    /// issue #1073). `None` for every other family, which keeps the wire
    /// shape unchanged. Surfaced on the non-streaming chat response as the
    /// assistant message's `florence2_result` extension field.
    pub structured_output: Option<serde_json::Value>,
    /// Speculative-decoding acceptance counters for this request (#1314).
    ///
    /// `Some` only when a drafter executed at least one verify round for it:
    /// the DFlash B=1 burst, the MTP B=1 burst, and the tick-cooperative MTP
    /// slice all populate it. `None` for classic decode, for a speculative
    /// request that finished inside prefill, and for the default-off B>1
    /// batched burst, whose round loops return per-row tokens without per-row
    /// acceptance counters.
    pub speculative: Option<SpeculativeStats>,
}

// `pub` (not `pub(crate)`) so the offline interactive chat REPL
// (`mlxcel::commands::chat`, epic #92 / issue #96) can reuse
// [`model_worker::StreamingDecodeState`] for incremental, byte-fallback-safe
// detokenization instead of forking a second detokenizer. The server's
// streaming path is the canonical owner of this logic; the REPL is a second
// consumer of the exact same code.
#[path = "model_worker.rs"]
pub mod model_worker;

#[path = "model_provider_prompt_count.rs"]
mod prompt_count;

/// Thread-safe model provider using channels
pub struct ModelProvider {
    request_tx: mpsc::Sender<ModelRequest>,
    model_id: String,
    created_at: i64,
    loaded: Arc<AtomicBool>,
    snapshot_reuse_capable: Arc<AtomicBool>,
    paged_sliding_capable: Arc<AtomicBool>,
    chat_unavailable: Arc<AtomicBool>,
    batch_metrics: Arc<BatchMetrics>,
    batch_observability: Arc<BatchObservability>,
    max_queue_depth: usize,
    single_stream_queue_admission: Arc<AtomicBool>,
    request_memory_admission: bool,
    /// b10621 `--sleep-idle-seconds` state (#1440): `true` while the serving
    /// worker has freed the model and is parked on the request channel. Only
    /// the batch worker ever sets it; every other worker leaves it `false`,
    /// which is the truthful answer for a path with no idle-sleep lifecycle.
    sleeping: Arc<AtomicBool>,
    /// Shared cross-request prompt-prefix KV cache.
    /// `None` when the feature is disabled by config.
    prompt_cache: Option<Arc<crate::server::prompt_cache::PromptCacheStore>>,
    /// Tokenizer used to encode prompts on the request-dispatch (HTTP-side)
    /// thread before enqueueing, so a long prompt no longer tokenizes on the
    /// scheduler thread and stalls concurrent decode ticks (issue #633). `None`
    /// on paths that do not pre-tokenize (legacy/XLA/tests); the scheduler then
    /// tokenizes as before. Its encoding is byte-identical to the scheduler's
    /// because both go through [`tokenize_prompt_for_generation`].
    prompt_tokenizer: Option<Arc<crate::tokenizer::MlxcelTokenizer>>,
    /// Bounded wait applied during the decode phase of `drain_generation_events*`
    /// to detect a hung model worker.
    ///
    /// Resolved at startup from the `--timeout` CLI flag via
    /// [`validated_decode_hang_timeout`]. Constructors that do not receive a
    /// `ServerConfig` initialise this to [`DECODE_HANG_TIMEOUT`].
    decode_hang_timeout: Duration,
    worker_exit: Arc<WorkerExitObserver>,
    _worker_handle: thread::JoinHandle<()>,
    /// Test-only: `Drop` waits (bounded by [`TEST_DROP_WATCHER_TIMEOUT`]) for
    /// the worker-exit watcher to finish, so a test provider does not leave a
    /// detached watcher clearing the MLX cache while the test binary exits
    /// (#3962). Production drop never blocks; see [`Self::shutdown_and_wait`].
    #[cfg(test)]
    wait_for_watcher_on_drop: bool,
}

/// Bound on the test-only wait in `Drop for ModelProvider` (#3962).
#[cfg(test)]
const TEST_DROP_WATCHER_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Default)]
struct WorkerExitState {
    observed: bool,
    panic_message: Option<String>,
}

#[derive(Debug, Default)]
pub struct WorkerExitObserver {
    state: Mutex<WorkerExitState>,
    condvar: Condvar,
}

impl WorkerExitObserver {
    pub fn observed(&self) -> bool {
        self.state
            .lock()
            .map(|state| state.observed)
            .unwrap_or(false)
    }

    pub fn panic_message(&self) -> Option<String> {
        self.state
            .lock()
            .ok()
            .and_then(|state| state.panic_message.clone())
    }

    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        let Ok(mut state) = self.state.lock() else {
            return false;
        };
        if state.observed {
            return true;
        }
        let Ok((state_after_wait, _)) = self
            .condvar
            .wait_timeout_while(state, timeout, |state| !state.observed)
        else {
            return false;
        };
        state = state_after_wait;
        state.observed
    }

    fn mark_observed(&self, panic_message: Option<String>) {
        if let Ok(mut state) = self.state.lock() {
            state.observed = true;
            state.panic_message = panic_message;
        }
        self.condvar.notify_all();
    }
}

/// Why a worker did not confirm a clean exit within its deadline.
///
/// Kept as a typed error so a caller that owns the process exit path can tell
/// a worker that is still running from one that panicked, and say the right
/// thing in its log and returned error (#2745).
#[derive(Debug, thiserror::Error)]
pub enum WorkerShutdownError {
    /// The worker had not exited when the caller's deadline expired. A worker
    /// that is still loading cannot be cancelled, and on a CPU build a free
    /// that reaches MLX after `main` returns aborts the process.
    #[error("server model worker did not exit within {timeout:?}")]
    Timeout {
        /// The deadline the caller allowed.
        timeout: Duration,
    },
    /// The worker thread panicked during teardown.
    #[error("server model worker panicked: {message}")]
    Panicked {
        /// The panic payload rendered as text.
        message: String,
    },
}

/// Watch a worker thread and report when it has exited.
///
/// Shared by every worker that must be joined before the process returns from
/// `main`: the chat model worker and the audio, embedding, image, rerank and
/// realtime side workers (#2738, #2745).
///
/// The watcher also releases the worker's MLX buffers once the join returns
/// (#2399). `join` only completes after the worker's stack frame — and with it
/// the loaded model and every array it owned — has been dropped, on the panic
/// path too, so the buffers are already free and sitting in MLX's allocator
/// cache. Clearing here reclaims them instead of leaving a whole model resident
/// for the next load in the same process. One clear covers every worker
/// constructor because every constructor goes through this function; the model
/// worker's idle-sleep clear (`model_worker`) is a separate, still-needed site.
pub(crate) fn observe_worker_exit(
    worker_handle: thread::JoinHandle<()>,
) -> (thread::JoinHandle<()>, Arc<WorkerExitObserver>) {
    let observer = Arc::new(WorkerExitObserver::default());
    let observer_for_thread = observer.clone();
    let watcher = thread::spawn(move || {
        let panic_message = worker_handle.join().err().map(worker_panic_message);
        let before = mlxcel_core::memory::snapshot().cache_bytes;
        mlxcel_core::memory::clear_cache();
        let after = mlxcel_core::memory::snapshot().cache_bytes;
        tracing::debug!(
            cache_bytes_before = before,
            cache_bytes_after = after,
            released_bytes = before.saturating_sub(after),
            "worker exited; cleared the MLX allocator cache"
        );
        observer_for_thread.mark_observed(panic_message);
    });
    (watcher, observer)
}

/// Enqueue a `Shutdown` command on a bounded worker channel, giving up after
/// `timeout`.
///
/// Worker command channels are bounded and use `try_send` for admission, so a
/// full queue means the worker is still busy. Retrying with a bounded backoff
/// keeps the exit join inside its deadline; a plain `send` could block past it
/// behind a long inference.
///
/// Returns `true` when the command was enqueued. `false` means the worker is
/// already gone (the channel disconnected) or no slot freed before the
/// deadline; the caller then waits on the exit observer with whatever time is
/// left.
pub(crate) fn enqueue_shutdown_command<T>(
    sender: &Mutex<mpsc::SyncSender<T>>,
    mut command: T,
    timeout: Duration,
) -> bool {
    let started = std::time::Instant::now();
    let mut backoff = Duration::from_millis(1);
    loop {
        let queued = match sender.lock() {
            Ok(sender) => sender.try_send(command),
            Err(_) => return false,
        };
        match queued {
            Ok(()) => return true,
            Err(mpsc::TrySendError::Disconnected(_)) => return false,
            Err(mpsc::TrySendError::Full(returned)) => command = returned,
        }
        let elapsed = started.elapsed();
        if elapsed >= timeout {
            return false;
        }
        std::thread::sleep(backoff.min(timeout - elapsed));
        backoff = (backoff * 2).min(Duration::from_millis(50));
    }
}

/// Wait for `observer` up to `timeout` and turn its state into a `Result`.
///
/// `what` names the worker in the error, so a side worker failure reads
/// distinctly from the chat model worker's.
pub(crate) fn wait_for_worker_exit(
    observer: &WorkerExitObserver,
    timeout: Duration,
    what: &str,
) -> Result<()> {
    if !observer.wait_timeout(timeout) {
        anyhow::bail!("{what} did not exit within {timeout:?}");
    }
    if let Some(message) = observer.panic_message() {
        anyhow::bail!("{what} panicked: {message}");
    }
    Ok(())
}

fn worker_panic_message(payload: Box<dyn std::any::Any + Send + 'static>) -> String {
    if let Some(message) = payload.downcast_ref::<&'static str>() {
        return (*message).to_string();
    }
    if let Some(message) = payload.downcast_ref::<String>() {
        return message.clone();
    }
    "model worker panicked with a non-string payload".to_string()
}

impl ModelProvider {
    /// Create and start a new model provider
    pub fn new(model_path: PathBuf) -> Result<Self> {
        Self::new_with_adapter(model_path, None)
    }

    /// Create and start a new model provider with an optional LoRA adapter.
    ///
    /// Uses default batch settings (max_batch_size=1, max_queue_depth=1024).
    pub fn new_with_adapter(model_path: PathBuf, adapter_path: Option<PathBuf>) -> Result<Self> {
        Self::new_with_batch_config(model_path, adapter_path, 1, 1024)
    }

    /// Create and start a new model provider with batch scheduling config.
    pub fn new_with_batch_config(
        model_path: PathBuf,
        adapter_path: Option<PathBuf>,
        max_batch_size: usize,
        max_queue_depth: usize,
    ) -> Result<Self> {
        let batch_metrics = Arc::new(BatchMetrics::new());
        Self::new_with_metrics(
            model_path,
            adapter_path,
            max_batch_size,
            max_queue_depth,
            batch_metrics,
        )
    }

    /// Create and start a new model provider with full server config.
    ///
    /// When `config.no_batch` is true, the legacy sequential worker is spawned
    /// instead of the batched worker, regardless of `max_batch_size`. Both
    /// decode through `BatchScheduler`; the legacy one runs it at
    /// `max_batch_size=1`.
    pub fn new_with_server_config(
        model_path: PathBuf,
        adapter_path: Option<PathBuf>,
        config: &crate::server::ServerConfig,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Result<Self> {
        Self::new_with_server_config_and_prompt_cache(
            model_path,
            adapter_path,
            config,
            None,
            batch_metrics,
            batch_observability,
        )
    }

    /// Same as [`Self::new_with_server_config`] but also wires the
    /// cross-request prompt-prefix KV cache store.
    /// The legacy (`config.no_batch`) worker ignores the store because its
    /// size-one scheduler does not attach cross-request prompt caching.
    pub fn new_with_server_config_and_prompt_cache(
        model_path: PathBuf,
        adapter_path: Option<PathBuf>,
        config: &crate::server::ServerConfig,
        prompt_cache_store: Option<Arc<crate::server::prompt_cache::PromptCacheStore>>,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Result<Self> {
        // Validate `--decode-timeout` once at construction time and stash it on the
        // provider so the same `Duration` is used by every drain loop. Issue
        // a value of 0 falls back to `DECODE_HANG_TIMEOUT` with a logged
        // warning so an operator typo never silently expires every request.
        let decode_hang_timeout = validated_decode_hang_timeout(config.decode_timeout_seconds);

        // resolve the speculative-decoding dispatch once
        // from the `ServerConfig::{draft_model_path, draft_kind,
        // draft_block_size}` fields. The resolution reads the drafter's
        // `config.json` and, since issue #1797, the target's as well (the
        // block-width default is keyed on the target's quantization), so it
        // must happen on the main thread before we hand the resolved value
        // to the worker thread. Failures are
        // surfaced as `anyhow::Error` here so the operator gets a clear
        // startup-time error rather than a per-request 5xx.
        let speculative_dispatch = crate::server::SpeculativeDispatch::resolve(config, &model_path)
            .map_err(|e| anyhow::anyhow!("Speculative decoding dispatch resolution failed: {e}"))?;

        // OpenXLA backend (issue #449 M3 Stage 2c): when `MLXCEL_BACKEND=xla` is
        // selected on an `xla-iree` build, serve through the continuous-batching
        // XLA engine instead of the MLX scheduler. The MLX path below is the
        // default and is unaffected. The XLA engine is greedy and owns its own
        // KV/scheduling, so most scheduler config (`no_batch`, preemption,
        // speculative dispatch, prompt cache) does not apply; `max_batch_size`
        // maps to the engine's bundled slot count.
        #[cfg(feature = "xla-iree")]
        if crate::server::xla_prompt_cache_guard::xla_serve_backend_selected() {
            if config.no_batch {
                tracing::warn!(
                    "--no-batch is ignored by the OpenXLA backend; it serves through the \
                     continuous-batching engine"
                );
            }
            let b_max = xla_serve_b_max(config.max_batch_size);
            // Recurrent models never get a store, so no prompt-cache or APC
            // hook can reach them (#3341). Startup already built none for
            // them; this covers any other caller that passes one.
            let prompt_cache_store =
                crate::server::xla_prompt_cache_guard::xla_provider_prompt_cache(
                    &model_path,
                    prompt_cache_store,
                );
            let mut provider = Self::new_with_xla_worker(
                model_path,
                b_max,
                config.max_queue_depth,
                batch_metrics,
                batch_observability,
            )?;
            provider.prompt_cache = prompt_cache_store;
            provider.decode_hang_timeout = decode_hang_timeout;
            return Ok(provider);
        }

        // RNGD backend: with `MLXCEL_BACKEND=rngd` on an `rngd-backend` build,
        // serve through the chip's plugin instead of the MLX scheduler. The
        // engine decodes greedily and owns its own KV and scheduling, so the
        // scheduler's config (`no_batch`, preemption, speculative dispatch,
        // prompt cache) does not apply; `max_batch_size` bounds the sequences
        // it decodes at once.
        #[cfg(feature = "rngd-backend")]
        if rngd_serve_backend_selected() {
            let mut provider = Self::new_with_rngd_worker(
                model_path,
                config.max_batch_size,
                config.max_queue_depth,
                batch_metrics,
                batch_observability,
                config.serving_mode,
            )?;
            provider.decode_hang_timeout = decode_hang_timeout;
            return Ok(provider);
        }

        // Pre-tokenizer for the request-dispatch thread (issue #633). Loaded
        // once here (borrowing `model_path` before it is moved into the worker
        // constructor) so `send_generate_request_with_cancellation` can encode a
        // prompt off the scheduler thread. A load failure leaves it `None` and
        // the scheduler tokenizes as before, so this is never fatal.
        let prompt_tokenizer = crate::tokenizer::load_tokenizer(&model_path)
            .ok()
            .map(std::sync::Arc::new);

        // `-m` and `--reranker-model` naming the same directory means the
        // operator is serving that one checkpoint as a reranker (#1356). The
        // rerank worker holds the only copy of those weights; starting the
        // chat worker as well would load a second full copy of a checkpoint
        // nothing is going to generate from.
        if config
            .reranker_model_path
            .as_deref()
            .is_some_and(|reranker| reranker == model_path.as_path())
        {
            let reason = format!(
                "Chat generation is disabled: {} is served as a reranker on /v1/rerank, so the \
                 chat worker did not load a second copy of its weights",
                model_path.display()
            );
            return Self::new_without_chat_model(
                model_path,
                "model-worker-rerank-only",
                reason,
                batch_metrics,
                batch_observability,
                decode_hang_timeout,
            );
        }

        // Nemotron VoiceChat (#1376) has no chat or completions surface; the
        // realtime engine thread (`server/realtime_engine.rs`) owns the only
        // copy of its weights and serves `/v1/realtime`. Starting the chat
        // worker would load the 11B checkpoint a second time for nothing.
        if matches!(
            crate::models::get_model_type(&model_path),
            Ok(crate::models::ModelType::NemotronVoiceChat)
        ) {
            let reason = format!(
                "Chat generation is disabled: {} is a Nemotron VoiceChat checkpoint served on the \
                 /v1/realtime WebSocket",
                model_path.display()
            );
            return Self::new_without_chat_model(
                model_path,
                "model-worker-realtime-only",
                reason,
                batch_metrics,
                batch_observability,
                decode_hang_timeout,
            );
        }

        if config.no_batch {
            // The legacy sequential worker predates multi-adapter and
            // runtime LoRA (#1439) and would silently serve base weights;
            // refuse rather than pretend. A single unscaled adapter still
            // loads here through `adapter_path`, as it always did.
            if adapter_path.is_none() && !config.lora_adapters.is_empty() {
                anyhow::bail!(
                    "--no-batch bypasses the batch scheduler, which owns --lora / --lora-scaled \
                     serving. Drop --no-batch, or fuse a single adapter through --adapter"
                );
            }
            let mut provider = Self::new_with_legacy_worker(
                model_path,
                adapter_path,
                config.tensor_parallel.clone(),
                config.reasoning_budget,
                config.max_queue_depth,
                batch_metrics,
                batch_observability,
            )?;
            // Keep the store visible on the provider even though the
            // legacy path won't exercise it yet — `AppState` should still
            // be able to observe it via the model provider handle.
            provider.prompt_cache = prompt_cache_store;
            provider.prompt_tokenizer = prompt_tokenizer;
            provider.decode_hang_timeout = decode_hang_timeout;
            // log a warning if the operator asked for
            // speculative decoding but selected `--no-batch`. The legacy
            // sequential worker does not attach speculative dispatch to its
            // size-one scheduler, so dispatch is inactive on this path.
            if !matches!(
                speculative_dispatch,
                crate::server::SpeculativeDispatch::Disabled
            ) {
                tracing::warn!(
                    "Speculative decoding requested ({}) but --no-batch \
                     is enabled; the legacy sequential worker does not \
                     run the speculative dispatch. Drop --no-batch to \
                     enable speculative decoding.",
                    speculative_dispatch.summary(),
                );
            }
            Ok(provider)
        } else {
            let mut provider = Self::new_with_full_config_and_diffusing_interval(
                model_path,
                adapter_path,
                config.lora_adapters.clone(),
                config.lora_runtime.clone(),
                config.max_batch_size,
                config.max_queue_depth,
                mlxcel_core::prefill_plan::PrefillChunkPolicy {
                    alone: config.prefill_chunk_size,
                    contended: config.prefill_chunk_size_contended,
                },
                config.enable_preemption,
                config.preemption_policy,
                config.max_batch_prefill,
                // forward the --max-batch-prefill-tokens cap to the worker (#715).
                config.max_batch_prefill_tokens,
                // forward the --prefill-grant-interval fairness dial (#1011).
                config.prefill_grant_interval,
                // forward the --max-num-batched-tokens step budget (#3670).
                config.max_num_batched_tokens,
                config.decode_storage_backend,
                config.pipeline_parallel_runtime.clone(),
                config.vision_cache_size,
                config.lang_bias_config.clone(),
                config.reasoning_budget,
                // b10621 `--sleep-idle-seconds` (#1440): the serving worker's
                // idle window, forwarded to the scheduler that owns the loop.
                config.sleep_idle_seconds,
                prompt_cache_store,
                config.kv_cache_mode,
                config.batch_kv_quant,
                // forward the --max-kv-size cap to the scheduler.
                config.max_kv_size,
                // forward unified-context metadata so the worker can enforce
                // the shared budget and repair post-load non-batching clamps.
                config.kv_unified,
                config.context_size_total,
                config.explicit_max_kv_size,
                // forward the b10621 context-retention policy (#1472).
                crate::server::batch::ContextRetentionPolicy {
                    context_shift: config.context_shift,
                    n_keep: config.n_keep,
                },
                // forward the opt-in full-size SWA policy (#3257).
                config.swa_full,
                // forward the --kv-cache-budget directive to the worker.
                config.kv_cache_budget,
                // forward the --kv-admission-watermark fraction (#2088).
                config.kv_admission_watermark,
                // experimental VLM prompt-prefix cache toggle (#124 step c).
                config.enable_vlm_prefix_cache,
                // disaggregated serving role from `--node-role` (#126 B2).
                config.serving_mode,
                // disaggregated serving-role network addresses (#126 B3b2a). The
                // worker uses `decode_peers` + `serving_bind`; `--prefill-peers`
                // stays in `ServerConfig` for the future dedicated router.
                config.decode_peers.clone(),
                config.serving_bind,
                // cluster authentication for the role transport (#2655).
                config.cluster_auth.clone(),
                speculative_dispatch,
                // serve-level diffusion knobs (#217 phase 3).
                config.max_denoising_steps,
                config.diffusing_interval,
                config.diffusion_sampler.clone(),
                config.diffusion_threshold,
                // Nemotron-Labs-Diffusion decode mode and sampler flags (#3792).
                config.nld_generation_mode.clone(),
                config.nld_diffusion.clone(),
                batch_metrics,
                batch_observability,
            )?;
            provider.prompt_tokenizer = prompt_tokenizer;
            provider.decode_hang_timeout = decode_hang_timeout;
            Ok(provider)
        }
    }

    /// Build a provider whose chat worker never loads a model.
    ///
    /// Used when `-m` names the checkpoint `--reranker-model` already owns
    /// (#1356), so the reranker worker keeps the only copy of those weights,
    /// and for a Nemotron VoiceChat checkpoint, whose realtime engine owns
    /// them (#1376). `reason` is logged once when the worker exits.
    /// The worker thread starts, logs why chat is unavailable and exits, which
    /// drops the request receiver and records a terminal no-chat state. Failed
    /// chat loads record the same state (`-m <embedding checkpoint>` reaches
    /// it too), so generation routes return a structured capability error while
    /// `/health` keeps its existing `loading model` behavior.
    fn new_without_chat_model(
        model_path: PathBuf,
        thread_name: &str,
        reason: String,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
        decode_hang_timeout: Duration,
    ) -> Result<Self> {
        let model_id = model_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "unknown".to_string());
        Self::new_without_chat_model_with_id(
            model_id,
            thread_name,
            reason,
            batch_metrics,
            batch_observability,
            decode_hang_timeout,
        )
    }

    /// The no-chat-model provider for a server whose only checkpoint is a side
    /// model (#2825, #3942).
    ///
    /// There is no chat checkpoint to take an id from, so the caller passes
    /// the served side-model id (the first `--alias`, else the checkpoint's
    /// directory name). Reporting it here makes
    /// [`AppState::display_model_id`](crate::server::AppState::display_model_id)
    /// and the side provider agree, which is what lets a `model` copied from
    /// `/v1/models` pass that route's model check.
    pub(crate) fn new_without_chat_model_for_side_model(
        model_id: String,
        reason: String,
        config: &crate::server::ServerConfig,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Result<Self> {
        Self::new_without_chat_model_with_id(
            model_id,
            "model-worker-no-chat",
            reason,
            batch_metrics,
            batch_observability,
            validated_decode_hang_timeout(config.decode_timeout_seconds),
        )
    }

    fn new_without_chat_model_with_id(
        model_id: String,
        thread_name: &str,
        reason: String,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
        decode_hang_timeout: Duration,
    ) -> Result<Self> {
        let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
        let chat_unavailable = Arc::new(AtomicBool::new(true));
        let worker_handle =
            thread::Builder::new()
                .name(thread_name.to_string())
                .spawn(move || {
                    drop(request_rx);
                    tracing::info!("{reason}");
                })?;
        let (worker_handle, worker_exit) = observe_worker_exit(worker_handle);
        Ok(Self {
            request_tx,
            model_id,
            created_at: crate::server::clock::unix_seconds_now(),
            loaded: Arc::new(AtomicBool::new(false)),
            snapshot_reuse_capable: Arc::new(AtomicBool::new(false)),
            paged_sliding_capable: Arc::new(AtomicBool::new(false)),
            chat_unavailable,
            batch_metrics,
            batch_observability,
            max_queue_depth: 1,
            single_stream_queue_admission: Arc::new(AtomicBool::new(false)),
            request_memory_admission: false,
            // This path has no idle-sleep lifecycle, so the flag is truthfully
            // never set (#1440).
            sleeping: Arc::new(AtomicBool::new(false)),
            prompt_cache: None,
            prompt_tokenizer: None,
            decode_hang_timeout,
            worker_exit,
            _worker_handle: worker_handle,
            #[cfg(test)]
            wait_for_watcher_on_drop: false,
        })
    }

    /// Create and start a new model provider using the legacy sequential worker.
    ///
    /// This is activated by `--no-batch`. The worker uses the `BatchScheduler`
    /// in size-1 mode (no interleaving, no chunked prefill) which is equivalent
    /// to the pre-scheduler sequential request loop.
    pub(crate) fn new_with_legacy_worker(
        model_path: PathBuf,
        adapter_path: Option<PathBuf>,
        tensor_parallel: crate::distributed::ShardConfig,
        reasoning_budget: Option<crate::server::thinking_budget::ThinkingBudget>,
        max_queue_depth: usize,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Result<Self> {
        let model_id = model_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "unknown".to_string());

        let created_at = crate::server::clock::unix_seconds_now();
        let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
        let loaded = Arc::new(AtomicBool::new(false));
        let loaded_clone = loaded.clone();
        let snapshot_reuse_capable = Arc::new(AtomicBool::new(false));
        let snapshot_reuse_capable_clone = snapshot_reuse_capable.clone();
        let paged_sliding_capable = Arc::new(AtomicBool::new(false));
        let paged_sliding_capable_clone = paged_sliding_capable.clone();
        let chat_unavailable = Arc::new(AtomicBool::new(false));
        let chat_unavailable_clone = chat_unavailable.clone();
        let single_stream_queue_admission = Arc::new(AtomicBool::new(
            uses_single_stream_queue_admission(&model_path, None),
        ));
        // b10621 `--sleep-idle-seconds` (#1440): shared with the worker, which
        // sets it while the model is freed.
        let sleeping = Arc::new(AtomicBool::new(false));
        let worker_model_id = model_id.clone();
        let metrics_clone = batch_metrics.clone();
        let obs_clone = batch_observability.clone();

        let request_memory_admission = legacy_request_memory_admission_enabled(
            tensor_parallel.tp_size,
            cfg!(all(target_os = "macos", feature = "metal"))
                && mlxcel_core::default_device_is_gpu(),
            crate::models::get_model_type(&model_path).ok(),
        );
        let worker_handle = model_worker::spawn_legacy_model_worker(
            model_path,
            adapter_path,
            tensor_parallel,
            reasoning_budget,
            request_rx,
            loaded_clone,
            snapshot_reuse_capable_clone,
            paged_sliding_capable_clone,
            chat_unavailable_clone,
            worker_model_id,
            metrics_clone,
            obs_clone,
            single_stream_queue_admission.clone(),
        );
        let (worker_handle, worker_exit) = observe_worker_exit(worker_handle);

        Ok(Self {
            request_tx,
            model_id,
            created_at,
            loaded,
            snapshot_reuse_capable,
            paged_sliding_capable,
            batch_metrics,
            batch_observability,
            chat_unavailable,
            max_queue_depth,
            single_stream_queue_admission,
            request_memory_admission,
            sleeping,
            prompt_cache: None,
            prompt_tokenizer: None,
            decode_hang_timeout: DECODE_HANG_TIMEOUT,
            worker_exit,
            _worker_handle: worker_handle,
            #[cfg(test)]
            wait_for_watcher_on_drop: false,
        })
    }

    /// Create and start a model provider backed by the OpenXLA / IREE
    /// continuous-batching engine (issue #449 M3 Stage 2c).
    ///
    /// Spawns [`spawn_xla_model_worker`](model_worker::spawn_xla_model_worker),
    /// which builds the engine + tokenizer on the worker thread and serves through
    /// the [`BatchEngine`](crate::server::batch::BatchEngine) contract. The shared
    /// `batch_metrics` handle is passed to the worker, which populates the active
    /// count, queue depth, and per-sequence completion the `/metrics` endpoint
    /// reports (the `batch_observability` handle is held for the provider API
    /// surface; the XLA path has no prompt cache or preemption to report there).
    ///
    /// `max_queue_depth` is the `--max-queue-depth` admission bound, enforced by
    /// the worker against the number of requests queued and not yet admitted,
    /// which is what the MLX scheduler's own bound counts. It has to reach the
    /// worker: unlike the MLX path, nothing else on the OpenXLA path refuses a
    /// request once the batch is full, and a queued multimodal request owns its
    /// whole static-shape embeddings payload.
    #[cfg(feature = "xla-iree")]
    pub(crate) fn new_with_xla_worker(
        model_path: PathBuf,
        b_max: usize,
        max_queue_depth: usize,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Result<Self> {
        let model_id = model_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "unknown".to_string());

        let created_at = crate::server::clock::unix_seconds_now();
        let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
        let loaded = Arc::new(AtomicBool::new(false));
        let snapshot_reuse_capable = Arc::new(AtomicBool::new(false));
        let paged_sliding_capable = Arc::new(AtomicBool::new(false));
        let single_stream_queue_admission = Arc::new(AtomicBool::new(false));

        let worker_handle = model_worker::spawn_xla_model_worker(
            model_path,
            b_max,
            max_queue_depth,
            request_rx,
            loaded.clone(),
            snapshot_reuse_capable.clone(),
            model_id.clone(),
            batch_metrics.clone(),
            batch_observability.clone(),
        );
        let (worker_handle, worker_exit) = observe_worker_exit(worker_handle);

        Ok(Self {
            request_tx,
            model_id,
            created_at,
            loaded,
            snapshot_reuse_capable,
            paged_sliding_capable,
            batch_metrics,
            batch_observability,
            chat_unavailable: Arc::new(AtomicBool::new(false)),
            max_queue_depth,
            single_stream_queue_admission,
            request_memory_admission: false,
            // The OpenXLA serve worker has no idle-sleep lifecycle, so the flag
            // is truthfully never set on this path (#1440).
            sleeping: Arc::new(AtomicBool::new(false)),
            prompt_cache: None,
            prompt_tokenizer: None,
            decode_hang_timeout: DECODE_HANG_TIMEOUT,
            worker_exit,
            _worker_handle: worker_handle,
            #[cfg(test)]
            wait_for_watcher_on_drop: false,
        })
    }

    /// Create and start a model provider backed by FuriosaAI RNGD chips.
    ///
    /// Spawns [`spawn_rngd_model_worker`](model_worker::spawn_rngd_model_worker),
    /// which loads the plugin, the checkpoint and the tokenizer on the worker
    /// thread and serves through the
    /// [`BatchEngine`](crate::server::batch::BatchEngine) contract.
    /// `max_batch_size` is the most sequences decoded at once, and
    /// `max_queue_depth` the most queued behind them.
    #[cfg(feature = "rngd-backend")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_rngd_worker(
        model_path: PathBuf,
        max_batch_size: usize,
        max_queue_depth: usize,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
        serving_mode: crate::distributed::disaggregated::ServingMode,
    ) -> Result<Self> {
        let model_id = model_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "unknown".to_string());

        let created_at = crate::server::clock::unix_seconds_now();
        let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
        let loaded = Arc::new(AtomicBool::new(false));
        let snapshot_reuse_capable = Arc::new(AtomicBool::new(false));
        let paged_sliding_capable = Arc::new(AtomicBool::new(false));
        let single_stream_queue_admission = Arc::new(AtomicBool::new(false));

        let worker_handle = model_worker::spawn_rngd_model_worker(
            model_path,
            max_batch_size,
            max_queue_depth,
            request_rx,
            loaded.clone(),
            model_id.clone(),
            batch_metrics.clone(),
            batch_observability.clone(),
            serving_mode,
        );
        let (worker_handle, worker_exit) = observe_worker_exit(worker_handle);

        Ok(Self {
            request_tx,
            model_id,
            created_at,
            loaded,
            snapshot_reuse_capable,
            paged_sliding_capable,
            batch_metrics,
            batch_observability,
            chat_unavailable: Arc::new(AtomicBool::new(false)),
            max_queue_depth,
            single_stream_queue_admission,
            request_memory_admission: false,
            // The RNGD serve worker has no idle-sleep lifecycle.
            sleeping: Arc::new(AtomicBool::new(false)),
            prompt_cache: None,
            prompt_tokenizer: None,
            decode_hang_timeout: DECODE_HANG_TIMEOUT,
            worker_exit,
            _worker_handle: worker_handle,
            #[cfg(test)]
            wait_for_watcher_on_drop: false,
        })
    }

    /// Create and start a new model provider with full scheduler config
    /// and shared batch metrics.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_full_config(
        model_path: PathBuf,
        adapter_path: Option<PathBuf>,
        max_batch_size: usize,
        max_queue_depth: usize,
        prefill_chunk_size: usize,
        enable_preemption: bool,
        preemption_policy: crate::server::config::PreemptionPolicy,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Result<Self> {
        Self::new_with_full_config_and_batch_prefill(
            model_path,
            adapter_path,
            max_batch_size,
            max_queue_depth,
            prefill_chunk_size,
            enable_preemption,
            preemption_policy,
            1,
            crate::server::DecodeStorageBackend::Dense,
            None,
            crate::vision::feature_cache::DEFAULT_VISION_CACHE_SIZE,
            None,
            None,
            batch_metrics,
            batch_observability,
        )
    }

    /// Create and start a new model provider with full scheduler config,
    /// shared batch metrics, and batched prefill support.
    ///
    /// `vision_cache_size` maps directly to the `--vision-cache-size` CLI
    /// flag. `0` disables per-image vision feature caching entirely.
    ///
    /// `lang_bias_config` is the Axis B / (B8) server-wide
    /// language-bias configuration. Pass `None` for the baseline bit-exact
    /// path (no sampling changes, no tokenizer-vocab scan).
    ///
    /// `reasoning_budget` is the server-wide default
    /// thinking-token budget for reasoning models. Pass `None` for
    /// unrestricted reasoning (bit-exact baseline); per-request
    /// `thinking_budget_tokens` still takes precedence.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_full_config_and_batch_prefill(
        model_path: PathBuf,
        adapter_path: Option<PathBuf>,
        max_batch_size: usize,
        max_queue_depth: usize,
        prefill_chunk_size: usize,
        enable_preemption: bool,
        preemption_policy: crate::server::config::PreemptionPolicy,
        max_batch_prefill: usize,
        decode_storage_backend: crate::server::DecodeStorageBackend,
        pipeline_parallel_runtime: Option<crate::server::PipelineParallelRuntimeConfig>,
        vision_cache_size: usize,
        lang_bias_config: Option<mlxcel_core::lang_analyzer::LangBiasConfig>,
        reasoning_budget: Option<crate::server::thinking_budget::ThinkingBudget>,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Result<Self> {
        Self::new_with_full_config_and_prompt_cache(
            model_path,
            adapter_path,
            max_batch_size,
            max_queue_depth,
            prefill_chunk_size,
            enable_preemption,
            preemption_policy,
            max_batch_prefill,
            decode_storage_backend,
            pipeline_parallel_runtime,
            vision_cache_size,
            lang_bias_config,
            reasoning_budget,
            // These convenience wrappers predate the b10621 lifecycle flags and
            // are used by minimal / legacy paths that never sleep (#1440).
            -1,
            None,
            mlxcel_core::cache::KVCacheMode::Fp16,
            mlxcel_core::cache::BatchKvQuantConfig::default(),
            None,  // max_kv_size: unbounded
            None,  // kv_cache_budget: unbounded
            false, // enable_vlm_prefix_cache: off
            // serving_mode: single-node Hybrid (this wrapper has no --node-role).
            crate::distributed::disaggregated::ServingMode::Hybrid,
            Vec::new(), // decode_peers: none (hybrid)
            None,       // serving_bind: none (hybrid)
            None,       // cluster_auth: none (hybrid binds no role transport)
            batch_metrics,
            batch_observability,
        )
    }

    /// Full constructor variant that also accepts a shared prompt-prefix
    /// KV cache store.
    ///
    /// Introduced. `prompt_cache_store` is `None` when
    /// [`crate::server::prompt_cache::PromptCacheConfig::enabled`] is
    /// `false`; in that case the feature is a total no-op.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_full_config_and_prompt_cache(
        model_path: PathBuf,
        adapter_path: Option<PathBuf>,
        max_batch_size: usize,
        max_queue_depth: usize,
        prefill_chunk_size: usize,
        enable_preemption: bool,
        preemption_policy: crate::server::config::PreemptionPolicy,
        max_batch_prefill: usize,
        decode_storage_backend: crate::server::DecodeStorageBackend,
        pipeline_parallel_runtime: Option<crate::server::PipelineParallelRuntimeConfig>,
        vision_cache_size: usize,
        lang_bias_config: Option<mlxcel_core::lang_analyzer::LangBiasConfig>,
        reasoning_budget: Option<crate::server::thinking_budget::ThinkingBudget>,
        // b10621 `--sleep-idle-seconds` (#1440); negative disables.
        sleep_idle_seconds: i64,
        prompt_cache_store: Option<Arc<crate::server::prompt_cache::PromptCacheStore>>,
        kv_cache_mode: mlxcel_core::cache::KVCacheMode,
        batch_kv_quant: mlxcel_core::cache::BatchKvQuantConfig,
        // maximum KV cache size for plain (non-sliding) caches.
        // `None` preserves the legacy unbounded behaviour.
        max_kv_size: Option<usize>,
        // paged KV pool block-budget directive (`--kv-cache-budget`).
        // `None` keeps the pool unbounded.
        kv_cache_budget: Option<crate::memory_estimate::PagedBudgetDirective>,
        enable_vlm_prefix_cache: bool,
        serving_mode: crate::distributed::disaggregated::ServingMode,
        decode_peers: Vec<std::net::SocketAddr>,
        serving_bind: Option<std::net::SocketAddr>,
        cluster_auth: Option<Arc<crate::distributed::ClusterAuth>>,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Result<Self> {
        // backward-compatible wrapper that defaults the
        // speculative dispatch to `Disabled`. Callers wiring `--draft-model`
        // / `--draft-kind` use the `_with_speculative_dispatch` variant
        // below.
        Self::new_with_full_config_and_speculative_dispatch_and_lora(
            model_path,
            adapter_path,
            Vec::new(),
            None,
            max_batch_size,
            max_queue_depth,
            mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(Some(prefill_chunk_size)),
            enable_preemption,
            preemption_policy,
            max_batch_prefill,
            // this wrapper predates --max-batch-prefill-tokens (#715); let the
            // scheduler use the env override or the derived default.
            None,
            // likewise for --prefill-grant-interval (#1011): the scheduler
            // resolves the env override or the shipped default.
            None,
            decode_storage_backend,
            pipeline_parallel_runtime,
            vision_cache_size,
            lang_bias_config,
            reasoning_budget,
            sleep_idle_seconds,
            prompt_cache_store,
            kv_cache_mode,
            batch_kv_quant,
            max_kv_size,
            false,
            0,
            None,
            // legacy wrapper: b10621 defaults (shift disabled, keep 0, swa_full off).
            Default::default(),
            false,
            kv_cache_budget,
            crate::server::DEFAULT_KV_ADMISSION_WATERMARK,
            enable_vlm_prefix_cache,
            serving_mode,
            decode_peers,
            serving_bind,
            cluster_auth,
            crate::server::SpeculativeDispatch::Disabled,
            // diffusion knobs default to the engine defaults in this
            // speculative-dispatch-agnostic wrapper.
            None,
            "entropy-bound".to_string(),
            0.9,
            batch_metrics,
            batch_observability,
        )
    }

    /// Constructs a provider with speculative dispatch and the default diffusion
    /// snapshot interval of one denoising step.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_full_config_and_speculative_dispatch_and_lora(
        model_path: PathBuf,
        adapter_path: Option<PathBuf>,
        // b10621 multi-adapter LoRA specification (#1439); empty keeps the
        // single `adapter_path` (or no-adapter) load byte-identical.
        lora_adapters: Vec<crate::lora::LoraAdapterSpec>,
        // Runtime (unfused) LoRA serving state (#1439); `None` fuses at load.
        lora_runtime: Option<Arc<crate::lora::RuntimeLoraSet>>,
        max_batch_size: usize,
        max_queue_depth: usize,
        prefill_chunk_policy: mlxcel_core::prefill_plan::PrefillChunkPolicy,
        enable_preemption: bool,
        preemption_policy: crate::server::config::PreemptionPolicy,
        max_batch_prefill: usize,
        max_batch_prefill_tokens: Option<usize>,
        prefill_grant_interval: Option<usize>,
        decode_storage_backend: crate::server::DecodeStorageBackend,
        pipeline_parallel_runtime: Option<crate::server::PipelineParallelRuntimeConfig>,
        vision_cache_size: usize,
        lang_bias_config: Option<mlxcel_core::lang_analyzer::LangBiasConfig>,
        reasoning_budget: Option<crate::server::thinking_budget::ThinkingBudget>,
        // b10621 `--sleep-idle-seconds` (#1440); negative disables.
        sleep_idle_seconds: i64,
        prompt_cache_store: Option<Arc<crate::server::prompt_cache::PromptCacheStore>>,
        kv_cache_mode: mlxcel_core::cache::KVCacheMode,
        batch_kv_quant: mlxcel_core::cache::BatchKvQuantConfig,
        max_kv_size: Option<usize>,
        kv_unified: bool,
        context_size_total: usize,
        explicit_max_kv_size: Option<usize>,
        // b10621 context-retention policy at the KV bound (#1472).
        context_retention: crate::server::batch::ContextRetentionPolicy,
        // opt-in full-size SWA policy (#3257).
        swa_full: bool,
        kv_cache_budget: Option<crate::memory_estimate::PagedBudgetDirective>,
        kv_admission_watermark: f64,
        enable_vlm_prefix_cache: bool,
        serving_mode: crate::distributed::disaggregated::ServingMode,
        decode_peers: Vec<std::net::SocketAddr>,
        serving_bind: Option<std::net::SocketAddr>,
        cluster_auth: Option<Arc<crate::distributed::ClusterAuth>>,
        speculative_dispatch: crate::server::SpeculativeDispatch,
        max_denoising_steps: Option<usize>,
        diffusion_sampler: String,
        diffusion_threshold: f32,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Result<Self> {
        Self::new_with_full_config_and_diffusing_interval(
            model_path,
            adapter_path,
            lora_adapters,
            lora_runtime,
            max_batch_size,
            max_queue_depth,
            prefill_chunk_policy,
            enable_preemption,
            preemption_policy,
            max_batch_prefill,
            max_batch_prefill_tokens,
            prefill_grant_interval,
            None,
            decode_storage_backend,
            pipeline_parallel_runtime,
            vision_cache_size,
            lang_bias_config,
            reasoning_budget,
            sleep_idle_seconds,
            prompt_cache_store,
            kv_cache_mode,
            batch_kv_quant,
            max_kv_size,
            kv_unified,
            context_size_total,
            explicit_max_kv_size,
            context_retention,
            swa_full,
            kv_cache_budget,
            kv_admission_watermark,
            enable_vlm_prefix_cache,
            serving_mode,
            decode_peers,
            serving_bind,
            cluster_auth,
            speculative_dispatch,
            max_denoising_steps,
            1,
            diffusion_sampler,
            Some(diffusion_threshold),
            // This entry point predates the Nemotron-Labs-Diffusion serve
            // flags: the checkpoint's default mode and sampler apply.
            None,
            crate::server::nld_serve::NldServeOptions::default(),
            batch_metrics,
            batch_observability,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_full_config_and_diffusing_interval(
        model_path: PathBuf,
        adapter_path: Option<PathBuf>,
        lora_adapters: Vec<crate::lora::LoraAdapterSpec>,
        lora_runtime: Option<Arc<crate::lora::RuntimeLoraSet>>,
        max_batch_size: usize,
        max_queue_depth: usize,
        prefill_chunk_policy: mlxcel_core::prefill_plan::PrefillChunkPolicy,
        enable_preemption: bool,
        preemption_policy: crate::server::config::PreemptionPolicy,
        max_batch_prefill: usize,
        max_batch_prefill_tokens: Option<usize>,
        prefill_grant_interval: Option<usize>,
        max_num_batched_tokens: Option<usize>,
        decode_storage_backend: crate::server::DecodeStorageBackend,
        pipeline_parallel_runtime: Option<crate::server::PipelineParallelRuntimeConfig>,
        vision_cache_size: usize,
        lang_bias_config: Option<mlxcel_core::lang_analyzer::LangBiasConfig>,
        reasoning_budget: Option<crate::server::thinking_budget::ThinkingBudget>,
        sleep_idle_seconds: i64,
        prompt_cache_store: Option<Arc<crate::server::prompt_cache::PromptCacheStore>>,
        kv_cache_mode: mlxcel_core::cache::KVCacheMode,
        batch_kv_quant: mlxcel_core::cache::BatchKvQuantConfig,
        max_kv_size: Option<usize>,
        kv_unified: bool,
        context_size_total: usize,
        explicit_max_kv_size: Option<usize>,
        context_retention: crate::server::batch::ContextRetentionPolicy,
        swa_full: bool,
        kv_cache_budget: Option<crate::memory_estimate::PagedBudgetDirective>,
        kv_admission_watermark: f64,
        enable_vlm_prefix_cache: bool,
        serving_mode: crate::distributed::disaggregated::ServingMode,
        decode_peers: Vec<std::net::SocketAddr>,
        serving_bind: Option<std::net::SocketAddr>,
        cluster_auth: Option<Arc<crate::distributed::ClusterAuth>>,
        speculative_dispatch: crate::server::SpeculativeDispatch,
        max_denoising_steps: Option<usize>,
        diffusing_interval: usize,
        diffusion_sampler: String,
        diffusion_threshold: Option<f32>,
        nld_generation_mode: Option<String>,
        nld_diffusion: crate::server::nld_serve::NldServeOptions,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Result<Self> {
        let model_id = model_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "unknown".to_string());

        let created_at = crate::server::clock::unix_seconds_now();
        let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
        let loaded = Arc::new(AtomicBool::new(false));
        let loaded_clone = loaded.clone();
        let snapshot_reuse_capable = Arc::new(AtomicBool::new(false));
        let snapshot_reuse_capable_clone = snapshot_reuse_capable.clone();
        let paged_sliding_capable = Arc::new(AtomicBool::new(false));
        let paged_sliding_capable_clone = paged_sliding_capable.clone();
        let single_stream_queue_admission = Arc::new(AtomicBool::new(
            uses_single_stream_queue_admission(&model_path, nld_generation_mode.as_deref()),
        ));
        // b10621 `--sleep-idle-seconds` (#1440): shared with the worker, which
        // sets it while the model is freed.
        let sleeping = Arc::new(AtomicBool::new(false));
        let chat_unavailable = Arc::new(AtomicBool::new(false));
        let chat_unavailable_clone = chat_unavailable.clone();
        let worker_model_id = model_id.clone();
        let metrics_clone = batch_metrics.clone();
        let obs_clone = batch_observability.clone();

        let sched_config = model_worker::WorkerSchedulerConfig {
            lora_adapters,
            lora_runtime,
            max_batch_size,
            max_queue_depth,
            prefill_chunk_policy,
            enable_preemption,
            preemption_policy,
            max_batch_prefill: max_batch_prefill.max(1),
            // #715: forward the explicit --max-batch-prefill-tokens value; the
            // scheduler resolves the env override / derived default otherwise.
            max_batch_prefill_tokens,
            // #1011: forward the explicit --prefill-grant-interval value; the
            // scheduler resolves the env override / shipped default otherwise.
            prefill_grant_interval,
            // #3670: the per-step token budget; `None` keeps the alternation.
            max_num_batched_tokens,
            decode_storage_backend,
            pipeline_parallel_runtime,
            tensor_parallel: crate::distributed::ShardConfig::default(),
            vision_cache_size,
            lang_bias_config,
            reasoning_budget,
            sleep_idle_seconds,
            prompt_cache: prompt_cache_store.clone(),
            kv_cache_mode,
            batch_kv_quant,
            // cap plain KVCache growth when configured.
            max_kv_size,
            kv_unified,
            context_size_total,
            explicit_max_kv_size,
            // b10621 context-retention policy (#1472).
            context_retention,
            swa_full,
            // paged KV pool block-budget directive; resolved to a block count
            // on the worker thread once the model geometry is known.
            kv_cache_budget,
            kv_admission_watermark,
            // experimental VLM prompt-prefix cache toggle (#124 step c).
            enable_vlm_prefix_cache,
            // disaggregated serving role from `--node-role` (#126 B2). The
            // worker carries it so the serving-role coordinator can be wired
            // onto the live scheduler later (B2b); `Hybrid` is the unchanged
            // single-node path.
            serving_mode,
            // disaggregated serving-role network addresses (#126 B3b2a): the
            // worker binds `serving_bind` and hands KV off to `decode_peers`
            // when `serving_mode` is non-hybrid.
            decode_peers,
            serving_bind,
            // cluster authentication for the role transport (#2655): the
            // worker never binds an unauthenticated role listener.
            cluster_auth,
            // forward the resolved speculative dispatch.
            speculative_dispatch,
            // serve-level diffusion knobs (#217 phase 3); consumed only by the
            // DiffusionGemma worker loop.
            max_denoising_steps,
            diffusing_interval,
            diffusion_sampler,
            diffusion_threshold,
            nld_generation_mode,
            nld_diffusion,
        };

        let request_memory_admission = uses_request_memory_admission(&model_path, &sched_config);
        let worker_handle = model_worker::spawn_model_worker_with_batch_config(
            model_path,
            adapter_path,
            request_rx,
            loaded_clone,
            snapshot_reuse_capable_clone,
            paged_sliding_capable_clone,
            chat_unavailable_clone,
            worker_model_id,
            sched_config,
            metrics_clone,
            obs_clone,
            single_stream_queue_admission.clone(),
            sleeping.clone(),
        );
        let (worker_handle, worker_exit) = observe_worker_exit(worker_handle);

        Ok(Self {
            request_tx,
            model_id,
            created_at,
            loaded,
            snapshot_reuse_capable,
            paged_sliding_capable,
            batch_metrics,
            batch_observability,
            max_queue_depth,
            chat_unavailable,
            single_stream_queue_admission,
            request_memory_admission,
            sleeping,
            prompt_cache: prompt_cache_store,
            prompt_tokenizer: None,
            decode_hang_timeout: DECODE_HANG_TIMEOUT,
            worker_exit,
            _worker_handle: worker_handle,
            #[cfg(test)]
            wait_for_watcher_on_drop: false,
        })
    }

    /// Create and start a new model provider with shared batch metrics.
    pub fn new_with_metrics(
        model_path: PathBuf,
        adapter_path: Option<PathBuf>,
        max_batch_size: usize,
        max_queue_depth: usize,
        batch_metrics: Arc<BatchMetrics>,
    ) -> Result<Self> {
        let model_id = model_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "unknown".to_string());

        let created_at = crate::server::clock::unix_seconds_now();

        // Create channel for requests
        let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();

        // Shared loaded flag
        let loaded = Arc::new(AtomicBool::new(false));
        let loaded_clone = loaded.clone();
        let snapshot_reuse_capable = Arc::new(AtomicBool::new(false));
        let snapshot_reuse_capable_clone = snapshot_reuse_capable.clone();
        let paged_sliding_capable = Arc::new(AtomicBool::new(false));
        let paged_sliding_capable_clone = paged_sliding_capable.clone();
        let single_stream_queue_admission = Arc::new(AtomicBool::new(
            uses_single_stream_queue_admission(&model_path, None),
        ));
        // b10621 `--sleep-idle-seconds` (#1440): shared with the worker, which
        // sets it while the model is freed.
        let sleeping = Arc::new(AtomicBool::new(false));
        let chat_unavailable = Arc::new(AtomicBool::new(false));
        let chat_unavailable_clone = chat_unavailable.clone();

        // Clone model_id for the worker thread
        let worker_model_id = model_id.clone();
        let metrics_clone = batch_metrics.clone();
        let batch_observability = Arc::new(BatchObservability::new());
        let obs_clone = batch_observability.clone();

        let sched_config = model_worker::WorkerSchedulerConfig {
            max_batch_size,
            max_queue_depth,
            prefill_chunk_policy: mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(Some(0)),
            // #1011: chunking is off on this path, so no prefill can ever park
            // and the fairness grant is unreachable; keep the default.
            lora_adapters: Vec::new(),
            lora_runtime: None,
            prefill_grant_interval: None,
            max_num_batched_tokens: None,
            enable_preemption: false,
            preemption_policy: crate::server::config::PreemptionPolicy::default(),
            max_batch_prefill: 1,
            // #715: minimal test path never batches prefill; keep the default.
            max_batch_prefill_tokens: None,
            decode_storage_backend: crate::server::DecodeStorageBackend::Dense,
            context_retention: Default::default(),
            swa_full: false,
            pipeline_parallel_runtime: None,
            tensor_parallel: crate::distributed::ShardConfig::default(),
            vision_cache_size: crate::vision::feature_cache::DEFAULT_VISION_CACHE_SIZE,
            lang_bias_config: None,
            reasoning_budget: None,
            // The minimal test path never sleeps.
            sleep_idle_seconds: -1,
            prompt_cache: None,
            kv_cache_mode: mlxcel_core::cache::KVCacheMode::Fp16,
            batch_kv_quant: mlxcel_core::cache::BatchKvQuantConfig::default(),
            max_kv_size: None,              // unbounded in minimal test path
            kv_unified: false,              // split/default in minimal test path
            context_size_total: 0,          // model default in minimal test path
            explicit_max_kv_size: None,     // unset in minimal test path
            kv_cache_budget: None,          // unbounded in minimal test path
            kv_admission_watermark: 0.0,    // inert without a budget
            enable_vlm_prefix_cache: false, // off in minimal test path
            // minimal test path is single-node.
            serving_mode: crate::distributed::disaggregated::ServingMode::Hybrid,
            decode_peers: Vec::new(), // single-node minimal test path
            serving_bind: None,       // single-node minimal test path
            cluster_auth: None,       // single-node minimal test path
            // minimal test path has no drafter; the dispatch
            // defaults to `Disabled` which short-circuits the scheduler
            // hot path to the classic decode loop.
            speculative_dispatch: crate::server::SpeculativeDispatch::Disabled,
            // minimal test path uses the engine diffusion defaults.
            max_denoising_steps: None,
            diffusing_interval: 1,
            diffusion_sampler: "entropy-bound".to_string(),
            diffusion_threshold: None,
            nld_generation_mode: None,
            nld_diffusion: crate::server::nld_serve::NldServeOptions::default(),
        };

        let request_memory_admission = uses_request_memory_admission(&model_path, &sched_config);
        let worker_handle = model_worker::spawn_model_worker_with_batch_config(
            model_path,
            adapter_path,
            request_rx,
            loaded_clone,
            snapshot_reuse_capable_clone,
            paged_sliding_capable_clone,
            chat_unavailable_clone,
            worker_model_id,
            sched_config,
            metrics_clone,
            obs_clone,
            single_stream_queue_admission.clone(),
            sleeping.clone(),
        );
        let (worker_handle, worker_exit) = observe_worker_exit(worker_handle);

        Ok(Self {
            request_tx,
            model_id,
            created_at,
            loaded,
            snapshot_reuse_capable,
            paged_sliding_capable,
            batch_metrics,
            batch_observability,
            max_queue_depth,
            chat_unavailable,
            single_stream_queue_admission,
            request_memory_admission,
            sleeping,
            prompt_cache: None,
            prompt_tokenizer: None,
            decode_hang_timeout: DECODE_HANG_TIMEOUT,
            worker_exit,
            _worker_handle: worker_handle,
            #[cfg(test)]
            wait_for_watcher_on_drop: false,
        })
    }

    /// Get a reference to the shared batch metrics.
    pub fn batch_metrics(&self) -> &Arc<BatchMetrics> {
        &self.batch_metrics
    }

    /// Get a reference to the shared batch observability counters.
    pub fn batch_observability(&self) -> &Arc<BatchObservability> {
        &self.batch_observability
    }

    /// Reserve a pending queue slot for dedicated single-stream workers.
    ///
    /// Streaming HTTP routes call this before constructing the SSE response so
    /// the final race-safe admission check can still surface as a route-level
    /// overload response. BatchScheduler and XLA paths return `None` because
    /// they maintain the same metric internally.
    pub(crate) fn reserve_single_stream_queue_slot(
        &self,
    ) -> Result<Option<SingleStreamQueueReservation>> {
        if self.single_stream_queue_admission.load(Ordering::Acquire) {
            Ok(Some(SingleStreamQueueReservation::try_new(
                self.batch_metrics.clone(),
                self.max_queue_depth,
            )?))
        } else {
            Ok(None)
        }
    }

    /// Shared cross-request prompt-prefix KV cache store, if configured.
    ///
    /// `None` when the feature is disabled via
    /// [`crate::server::prompt_cache::PromptCacheConfig::enabled`].
    pub fn prompt_cache(&self) -> Option<&Arc<crate::server::prompt_cache::PromptCacheStore>> {
        self.prompt_cache.as_ref()
    }

    /// Get model ID
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Get creation timestamp
    pub fn created_at(&self) -> i64 {
        self.created_at
    }

    /// CPU-only worker-family flag; single-stream workers do not publish batch
    /// active/decode counters even though their queue reservation gauge is valid.
    #[cfg(feature = "webui")]
    pub(crate) fn uses_single_stream_observation(&self) -> bool {
        self.single_stream_queue_admission.load(Ordering::Acquire)
    }

    /// Check if model is loaded and ready for inference
    pub fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Acquire)
    }

    /// Whether the loaded generation model supports model-owned snapshot reuse.
    pub fn supports_snapshot_reuse(&self) -> bool {
        self.snapshot_reuse_capable.load(Ordering::Acquire)
    }

    /// Whether the loaded generation model stores FP16 sliding layers in the
    /// paged pool and anchors history / system-root reuse points (issue #3256).
    pub fn supports_paged_sliding_state(&self) -> bool {
        self.paged_sliding_capable.load(Ordering::Acquire)
    }

    /// Whether the generation worker reached a terminal no-chat state.
    pub fn is_chat_unavailable(&self) -> bool {
        self.chat_unavailable.load(Ordering::Acquire)
    }

    /// Generate text and return the full result
    pub fn generate(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
    ) -> Result<GenerationResult> {
        self.generate_with_media(prompt, options, Vec::new(), Vec::new())
    }

    /// Generate using runtime defaults captured by the admitting HTTP request.
    #[allow(dead_code)]
    pub(crate) fn generate_with_live(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        live: &crate::server::LiveSettings,
    ) -> Result<GenerationResult> {
        self.generate_with_live_with_prefill(prompt, options, live, |_| {})
    }

    pub(crate) fn generate_with_live_with_prefill<P>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        live: &crate::server::LiveSettings,
        on_prefill: P,
    ) -> Result<GenerationResult>
    where
        P: FnMut(PrefillStats),
    {
        self.generate_with_media_and_videos_declared_runtime(
            prompt,
            options,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            MediaRequestMetadata::default(),
            Some(RequestRuntimeDefaults::from_live(live)),
            None,
            on_prefill,
        )
    }

    /// Generate text with optional images and return the full result
    pub fn generate_with_images(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
    ) -> Result<GenerationResult> {
        self.generate_with_media(prompt, options, images, Vec::new())
    }

    /// Generate text with optional images and audio, and return the full result
    pub fn generate_with_media(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
    ) -> Result<GenerationResult> {
        self.generate_with_media_and_videos(prompt, options, images, audio, Vec::new())
    }

    /// Generate text with optional images, audio, and videos, returning the
    /// full result.
    ///
    /// Server video routes pass `videos` through here once the path-traversal
    /// guard in
    /// [`crate::server::media::extract_chat_video_paths_with_allowlist`] has
    /// cleared each entry against `MLXCEL_VIDEO_DIR_ALLOWLIST`. Empty `videos`
    /// matches earlier behavior bit-for-bit.
    ///
    /// Restricted to `pub(crate)` because the input type [`ResolvedVideo`] is
    /// crate-internal — it carries an [`crate::multimodal::video::VideoSource`]
    /// owning an open fd whose lifecycle is managed by the request handler.
    /// Exposing it across the crate boundary would invite leaks.
    pub(crate) fn generate_with_media_and_videos(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
    ) -> Result<GenerationResult> {
        let media = MediaRequestMetadata::from_resolved(images.len(), audio.len(), videos.len());
        self.generate_with_media_and_videos_declared(prompt, options, images, audio, videos, media)
    }

    /// Generation entry used by prepared HTTP requests that retain declared
    /// media cardinality across tolerant resolution.
    pub(crate) fn generate_with_media_and_videos_declared(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
    ) -> Result<GenerationResult> {
        self.generate_with_media_and_videos_declared_runtime(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            None,
            None,
            |_| {},
        )
    }

    /// Prepared HTTP generation with one captured live-settings snapshot and
    /// a prefill-progress observer for `/slots` accounting.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_with_media_and_videos_declared_live_with_prefill<P>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        live: &crate::server::LiveSettings,
        on_prefill: P,
    ) -> Result<GenerationResult>
    where
        P: FnMut(PrefillStats),
    {
        self.generate_with_media_and_videos_declared_runtime(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            Some(RequestRuntimeDefaults::from_live(live)),
            None,
            on_prefill,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_with_media_and_videos_declared_live_cancellable<P>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        live: &crate::server::LiveSettings,
        cancelled: Arc<AtomicBool>,
        on_prefill: P,
    ) -> Result<GenerationResult>
    where
        P: FnMut(PrefillStats),
    {
        self.generate_with_media_and_videos_declared_runtime(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            Some(RequestRuntimeDefaults::from_live(live)),
            Some(cancelled),
            on_prefill,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_with_media_and_videos_declared_runtime<P>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        runtime: Option<RequestRuntimeDefaults>,
        cancelled: Option<Arc<AtomicBool>>,
        on_prefill: P,
    ) -> Result<GenerationResult>
    where
        P: FnMut(PrefillStats),
    {
        let timeout = runtime
            .as_ref()
            .map_or(self.decode_hang_timeout, |runtime| runtime.decode_timeout);
        let response_rx = self.send_generate_request_with_cancellation_and_metadata(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            cancelled.clone().unwrap_or_default(),
            runtime,
            QueueReservationMode::Auto,
        )?;
        drain_generation_events_observing_prefill(
            response_rx,
            timeout,
            cancelled.as_deref(),
            |_| {},
            on_prefill,
        )
    }

    /// Generate text with streaming callback
    pub fn generate_streaming<F>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        callback: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String),
    {
        self.generate_streaming_with_images(prompt, options, Vec::new(), callback)
    }

    /// Generate text with optional images and streaming callback
    pub fn generate_streaming_with_images<F>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        callback: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String),
    {
        let response_rx =
            self.send_generate_request(prompt, options, images, Vec::new(), Vec::new())?;
        drain_generation_events(response_rx, self.decode_hang_timeout, callback)
    }

    /// Generate text with optional images/audio and a logprobs-aware streaming callback.
    ///
    /// The callback receives the decoded token text plus optional `TokenLogprobData`.
    /// When `options.logprobs.enabled` is false the logprob argument will always
    /// be `None`, so this method is a strict superset of `generate_streaming_with_images`.
    pub fn generate_streaming_with_logprobs<F>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        callback: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String, Option<TokenLogprobData>),
    {
        let response_rx = self.send_generate_request(prompt, options, images, audio, Vec::new())?;
        drain_generation_events_with_logprobs(response_rx, self.decode_hang_timeout, callback)
    }

    /// Generate text with streaming callback and cancellation support.
    ///
    /// Like `generate_streaming` but accepts a `cancelled` token that the SSE
    /// sender sets when the client disconnects.
    ///
    /// Used by: chat.rs, completions.rs, native_completion.rs (streaming routes)
    pub fn generate_streaming_cancellable<F>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        cancelled: Arc<AtomicBool>,
        callback: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String),
    {
        let response_rx = self.send_generate_request_with_cancellation(
            prompt,
            options,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            cancelled,
        )?;
        drain_generation_events(response_rx, self.decode_hang_timeout, callback)
    }

    /// Generate text with logprobs-aware streaming callback and cancellation
    /// support.
    ///
    /// Like `generate_streaming_with_logprobs` but accepts a `cancelled` token
    /// that the SSE sender sets when the client disconnects.
    ///
    /// Used by: chat.rs, completions.rs (streaming routes)
    pub fn generate_streaming_with_logprobs_cancellable<F>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        cancelled: Arc<AtomicBool>,
        callback: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String, Option<TokenLogprobData>),
    {
        self.generate_streaming_with_logprobs_cancellable_videos(
            prompt,
            options,
            images,
            audio,
            Vec::new(),
            cancelled,
            callback,
        )
    }

    /// Like [`Self::generate_streaming_with_logprobs_cancellable`] but also
    /// forwards resolved video paths to the worker. Empty
    /// `videos` is bit-exact with the no-video variant.
    ///
    /// `pub(crate)` for the same reason as
    /// [`Self::generate_with_media_and_videos`] — the [`ResolvedVideo`]
    /// input type is crate-internal.
    pub(crate) fn generate_streaming_with_logprobs_cancellable_videos<F>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        cancelled: Arc<AtomicBool>,
        callback: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String, Option<TokenLogprobData>),
    {
        let media = MediaRequestMetadata::from_resolved(images.len(), audio.len(), videos.len());
        self.generate_streaming_with_logprobs_cancellable_videos_declared(
            prompt, options, images, audio, videos, media, cancelled, callback,
        )
    }

    /// Streaming entry used by prepared HTTP requests that retain declared
    /// media cardinality across tolerant resolution.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_streaming_with_logprobs_cancellable_videos_declared<F>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        cancelled: Arc<AtomicBool>,
        callback: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String, Option<TokenLogprobData>),
    {
        let response_rx = self.send_generate_request_with_cancellation_and_metadata(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            cancelled,
            None,
            QueueReservationMode::Auto,
        )?;
        drain_generation_events_with_logprobs(response_rx, self.decode_hang_timeout, callback)
    }

    /// Streaming entry that uses a route-level queue reservation acquired
    /// before the SSE response is opened.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn generate_streaming_with_logprobs_cancellable_videos_declared_reserved<F>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        queue_reservation: Option<SingleStreamQueueReservation>,
        cancelled: Arc<AtomicBool>,
        callback: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String, Option<TokenLogprobData>),
    {
        self.generate_streaming_with_logprobs_cancellable_videos_declared_reserved_runtime(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            queue_reservation,
            cancelled,
            None,
            |_| {},
            callback,
        )
    }

    /// Reserved streaming generation with a prefill-progress observer.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn generate_streaming_with_logprobs_cancellable_videos_declared_reserved_with_prefill<
        F,
        P,
    >(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        queue_reservation: Option<SingleStreamQueueReservation>,
        cancelled: Arc<AtomicBool>,
        callback: F,
        on_prefill: P,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String, Option<TokenLogprobData>),
        P: FnMut(PrefillStats),
    {
        self.generate_streaming_with_logprobs_cancellable_videos_declared_reserved_runtime(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            queue_reservation,
            cancelled,
            None,
            on_prefill,
            callback,
        )
    }

    /// Reserved streaming generation with one captured live-settings snapshot.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_streaming_with_logprobs_cancellable_videos_declared_reserved_live<F>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        queue_reservation: Option<SingleStreamQueueReservation>,
        cancelled: Arc<AtomicBool>,
        live: &crate::server::LiveSettings,
        callback: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String, Option<TokenLogprobData>),
    {
        self.generate_streaming_with_logprobs_cancellable_videos_declared_reserved_runtime(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            queue_reservation,
            cancelled,
            Some(RequestRuntimeDefaults::from_live(live)),
            |_| {},
            callback,
        )
    }

    /// Reserved streaming generation with a prefill-progress observer for
    /// `/slots` accounting.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_streaming_with_logprobs_cancellable_videos_declared_reserved_live_with_prefill<
        F,
        P,
    >(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        queue_reservation: Option<SingleStreamQueueReservation>,
        cancelled: Arc<AtomicBool>,
        live: &crate::server::LiveSettings,
        callback: F,
        on_prefill: P,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String, Option<TokenLogprobData>),
        P: FnMut(PrefillStats),
    {
        self.generate_streaming_with_logprobs_cancellable_videos_declared_reserved_runtime(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            queue_reservation,
            cancelled,
            Some(RequestRuntimeDefaults::from_live(live)),
            on_prefill,
            callback,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_streaming_with_logprobs_cancellable_videos_declared_reserved_runtime<F, P>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        queue_reservation: Option<SingleStreamQueueReservation>,
        cancelled: Arc<AtomicBool>,
        runtime: Option<RequestRuntimeDefaults>,
        on_prefill: P,
        callback: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String, Option<TokenLogprobData>),
        P: FnMut(PrefillStats),
    {
        let timeout = runtime
            .as_ref()
            .map_or(self.decode_hang_timeout, |runtime| runtime.decode_timeout);
        let response_rx = self.send_generate_request_with_cancellation_and_metadata(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            cancelled,
            runtime,
            QueueReservationMode::PreReserved(queue_reservation),
        )?;
        drain_generation_events_with_logprobs_observing_prefill(
            response_rx,
            timeout,
            callback,
            on_prefill,
        )
    }

    /// Streaming entry for the native `llama-server` `/completion` route
    /// (issue #1441).
    ///
    /// Identical to
    /// [`Self::generate_streaming_with_logprobs_cancellable_videos_declared_reserved`]
    /// except that it also forwards the one-shot [`PrefillStats`] snapshot, so
    /// the route can put the real `prompt_n` / `prompt_ms` / `cache_n` on every
    /// streaming frame the way b10621 does under `timings_per_token` instead of
    /// zeroing them until the final frame.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn generate_streaming_native_reserved<F, P>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        media: MediaRequestMetadata,
        queue_reservation: Option<SingleStreamQueueReservation>,
        cancelled: Arc<AtomicBool>,
        callback: F,
        on_prefill: P,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String, TokenMeta, Option<TokenLogprobData>),
        P: FnMut(PrefillStats),
    {
        self.generate_streaming_with_meta_reserved_runtime(
            prompt,
            options,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            media,
            queue_reservation,
            cancelled,
            None,
            callback,
            on_prefill,
        )
    }

    /// Media-aware streaming with token metadata and captured runtime defaults.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_streaming_with_meta_reserved_live<F, P>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        queue_reservation: Option<SingleStreamQueueReservation>,
        cancelled: Arc<AtomicBool>,
        live: &crate::server::LiveSettings,
        callback: F,
        on_prefill: P,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String, TokenMeta, Option<TokenLogprobData>),
        P: FnMut(PrefillStats),
    {
        self.generate_streaming_with_meta_reserved_runtime(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            queue_reservation,
            cancelled,
            Some(RequestRuntimeDefaults::from_live(live)),
            callback,
            on_prefill,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_streaming_with_meta_reserved_runtime<F, P>(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        queue_reservation: Option<SingleStreamQueueReservation>,
        cancelled: Arc<AtomicBool>,
        runtime: Option<RequestRuntimeDefaults>,
        callback: F,
        on_prefill: P,
    ) -> Result<GenerationResult>
    where
        F: FnMut(String, TokenMeta, Option<TokenLogprobData>),
        P: FnMut(PrefillStats),
    {
        let timeout = runtime
            .as_ref()
            .map_or(self.decode_hang_timeout, |runtime| runtime.decode_timeout);
        let response_rx = self.send_generate_request_with_cancellation_and_metadata(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            cancelled,
            runtime,
            QueueReservationMode::PreReserved(queue_reservation),
        )?;
        drain_generation_events_with_prefill(response_rx, timeout, callback, on_prefill)
    }

    /// Whether the serving worker has freed the model and is parked on the
    /// request channel, b10621's sleeping state (#1440).
    ///
    /// `GET /props` reports it as `is_sleeping`, and `/props`, `/models` and
    /// `/metrics` answer from their snapshots while it holds, which is what
    /// makes them reachable without waking the server. Every other route wakes
    /// it by the act of enqueueing, exactly as upstream's `wait_until_no_sleep`
    /// does.
    pub fn is_sleeping(&self) -> bool {
        self.sleeping.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The request-dispatch tokenizer, when one loaded (#1485): the native
    /// route's `n_probs` report detokenizes token ids into their piece text
    /// and bytes with it.
    pub(crate) fn prompt_tokenizer(&self) -> Option<&Arc<crate::tokenizer::MlxcelTokenizer>> {
        self.prompt_tokenizer.as_ref()
    }

    fn send_generate_request(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
    ) -> Result<mpsc::Receiver<GenerateEvent>> {
        let media = MediaRequestMetadata::from_resolved(images.len(), audio.len(), videos.len());
        self.send_generate_request_with_metadata(prompt, options, images, audio, videos, media)
    }

    fn send_generate_request_with_metadata(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
    ) -> Result<mpsc::Receiver<GenerateEvent>> {
        self.send_generate_request_with_cancellation_and_metadata(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            Arc::new(AtomicBool::new(false)),
            None,
            QueueReservationMode::Auto,
        )
    }

    /// Send a generation request with an explicit cancellation token.
    ///
    /// The cancellation token is an `Arc<AtomicBool>` shared with the SSE
    /// sender. When the client disconnects the token is set to `true`, and the
    /// `BatchScheduler` will abort the corresponding sequence.
    fn send_generate_request_with_cancellation(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        cancelled: Arc<AtomicBool>,
    ) -> Result<mpsc::Receiver<GenerateEvent>> {
        let media = MediaRequestMetadata::from_resolved(images.len(), audio.len(), videos.len());
        self.send_generate_request_with_cancellation_and_metadata(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            cancelled,
            None,
            QueueReservationMode::Auto,
        )
    }

    pub(crate) fn prompt_tokenizer_or<'a>(
        &'a self,
        fallback: &'a crate::tokenizer::MlxcelTokenizer,
    ) -> &'a crate::tokenizer::MlxcelTokenizer {
        self.prompt_tokenizer.as_deref().unwrap_or(fallback)
    }

    pub(crate) fn can_check_expanded_prompt(&self) -> bool {
        self.batch_metrics.scheduler_admission_is_ready()
    }

    // Used by: all serving models via every generation HTTP dialect and in-process callers.
    #[allow(clippy::too_many_arguments)]
    fn send_generate_request_with_cancellation_and_metadata(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        cancelled: Arc<AtomicBool>,
        runtime: Option<RequestRuntimeDefaults>,
        queue_reservation_mode: QueueReservationMode,
    ) -> Result<mpsc::Receiver<GenerateEvent>> {
        let mut options = options;
        let mut notification = options.admission_notification.take();
        let is_media = !images.is_empty() || !audio.is_empty() || !videos.is_empty();
        let expanded_check = notification
            .as_mut()
            .and_then(|admission| admission.expanded.take());
        AdmissionNotification::install_expanded_check(&mut options, expanded_check);
        let result = self.send_generate_request_with_cancellation_and_metadata_inner(
            prompt,
            options,
            images,
            audio,
            videos,
            media,
            cancelled,
            runtime,
            queue_reservation_mode,
        );
        if let Some(notification) = notification {
            if is_media
                && result.as_ref().err().is_some_and(|error| {
                    error
                        .downcast_ref::<crate::server::media::MediaCardinalityError>()
                        .is_some()
                })
            {
                // Resolved-media errors have historically been reported in the stream.
                notification.complete(&Ok(()));
            } else {
                notification.complete(&result);
            }
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn send_generate_request_with_cancellation_and_metadata_inner(
        &self,
        prompt: String,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<ResolvedVideo>,
        media: MediaRequestMetadata,
        cancelled: Arc<AtomicBool>,
        runtime: Option<RequestRuntimeDefaults>,
        queue_reservation_mode: QueueReservationMode,
    ) -> Result<mpsc::Receiver<GenerateEvent>> {
        let mut options = options;
        let wait_for_admission = self.request_memory_admission
            && images.is_empty()
            && audio.is_empty()
            && videos.is_empty();
        let (response_tx, response_rx) = mpsc::channel();
        media
            .validate_resolved_image_count()
            .map_err(anyhow::Error::from)?;

        // A native chat renderer already produced the exact ids for this
        // prompt (#1338), so there is nothing to tokenize: the prompt string
        // is the diagnostic rendering of those ids, and re-encoding it would
        // have to re-parse control-token spellings out of message text.
        // Taking the field also clears it, so the scheduler's own fallback
        // below cannot use it twice.
        let pre_rendered = options.pre_rendered_prompt_tokens.take();

        // Tokenize on this (request-dispatch / HTTP-side) thread when a
        // pre-tokenizer is available, so a long prompt no longer stalls the
        // scheduler thread's decode loop (issue #633). A tokenization failure
        // falls back to `None` so the scheduler encodes it and surfaces the
        // error through the normal response channel.
        let prompt_token_ids = pre_rendered.or_else(|| {
            self.prompt_tokenizer.as_ref().and_then(|tok| {
                let tokenized = if audio.is_empty() {
                    tokenize_prompt_for_generation(tok, &prompt)
                } else {
                    tokenize_prompt_for_generation_with_ordered_media(tok, &prompt, true)
                };
                tokenized
                    .map_err(|err| {
                        tracing::debug!(
                            "HTTP-side prompt tokenization failed ({err}); deferring to scheduler"
                        );
                        err
                    })
                    .ok()
            })
        });

        // A text prompt that cannot fit the per-slot KV bound is refused here,
        // before SSE headers, with the wording the scheduler's own guard uses
        // (#2877, #1472). `None` ids or an unpublished bound leave it to that
        // guard.
        if images.is_empty()
            && audio.is_empty()
            && videos.is_empty()
            && let (Some(ids), Some(max)) = (
                prompt_token_ids.as_ref(),
                self.batch_metrics.prompt_admission_bound(),
            )
            && ids.len() >= max
        {
            return Err(anyhow::anyhow!(context_exceeded_message(ids.len(), max)));
        }

        // Same treatment for the history-boundary render (issue #1143): it is
        // rendered by the route but must be tokenized with the exact
        // `tokenize_prompt_for_generation` convention the prompt itself uses,
        // or the two token vectors could not be compared. Doing it here keeps
        // the second encode off the scheduler thread alongside the first, and
        // drops the string so the per-sequence context the scheduler retains
        // carries ids only.
        if let Some(tok) = self.prompt_tokenizer.as_ref()
            && let Some(ctx) = options.prompt_cache_ctx.as_mut()
            && let Some(history_prompt) = ctx.history_prompt.take()
        {
            match tokenize_prompt_for_generation(tok, &history_prompt) {
                Ok(ids) => ctx.history_prefix_tokens = Some(ids),
                Err(err) => {
                    // Hand the string back so the scheduler's own encode still
                    // gets a chance, exactly as the prompt path above falls
                    // back to scheduler-side tokenization. Dropping it here
                    // would turn a transient encode failure into a permanent
                    // silent decline for this request.
                    tracing::debug!(
                        "HTTP-side history-boundary tokenization failed ({err}); \
                         deferring to the scheduler"
                    );
                    ctx.history_prompt = Some(history_prompt);
                }
            }
        }
        // The system-prompt root render (#2885 Part B) takes the same path.
        if let Some(tok) = self.prompt_tokenizer.as_ref()
            && let Some(ctx) = options.prompt_cache_ctx.as_mut()
            && let Some(root_prompt) = ctx.root_prompt.take()
        {
            match tokenize_prompt_for_generation(tok, &root_prompt) {
                Ok(ids) => ctx.root_prefix_tokens = Some(ids),
                Err(err) => {
                    tracing::debug!(
                        "HTTP-side system-root tokenization failed ({err}); deferring to the scheduler"
                    );
                    ctx.root_prompt = Some(root_prompt);
                }
            }
        }

        let queue_reservation = match queue_reservation_mode {
            QueueReservationMode::Auto => self.reserve_single_stream_queue_slot()?,
            QueueReservationMode::PreReserved(reservation) => reservation,
        };

        let expanded_admission = options
            .admission_notification
            .as_mut()
            .and_then(|admission| admission.expanded.as_mut())
            .map(|check| (check.clone(), check.worker_channel()));

        let admission_timeout = runtime
            .as_ref()
            .map_or(self.decode_hang_timeout, |runtime| runtime.decode_timeout);
        anyhow::ensure!(
            !cancelled.load(Ordering::Acquire),
            "request cancelled before dispatch"
        );

        if self
            .request_tx
            .send(ModelRequest::Generate {
                prompt,
                prompt_token_ids,
                options,
                runtime,
                images,
                audio,
                videos,
                media,
                queue_reservation,
                response_tx,
                cancelled: cancelled.clone(),
            })
            .is_err()
        {
            return Err(anyhow::Error::new(ChatWorkerGoneError));
        }

        if let Some((check, receiver)) = expanded_admission
            && let Some(tokens) =
                await_expanded_admission(&receiver, &cancelled, admission_timeout)?
        {
            check.compaction_tokens.store(tokens, Ordering::Release);
            anyhow::bail!(check.message(tokens));
        }
        let admission = if wait_for_admission {
            await_request_admission(&response_rx, &cancelled)
        } else {
            Ok(())
        };
        if admission.is_err() {
            cancelled.store(true, Ordering::Release);
        }
        admission?;
        Ok(response_rx)
    }
}

/// Tokenize a rendered prompt into `i32` ids using the same `add_special`
/// convention the scheduler applies (issue #633).
///
/// `add_special` is suppressed exactly when
/// [`crate::tokenizer::MlxcelTokenizer::prompt_carries_bos`] says the rendered
/// prompt already starts with a BOS, matching `BatchScheduler::enqueue_request`
/// so that pre-tokenizing on the dispatch thread is byte-identical to
/// tokenizing on the scheduler thread. This is the single source of truth for
/// both sites; the rule itself lives on the tokenizer so every caller shares
/// one definition.
pub(crate) fn tokenize_prompt_for_generation(
    tokenizer: &crate::tokenizer::MlxcelTokenizer,
    prompt: &str,
) -> Result<Vec<i32>> {
    tokenize_prompt_for_generation_with_ordered_media(tokenizer, prompt, false)
}

pub(crate) fn tokenize_prompt_for_generation_with_ordered_media(
    tokenizer: &crate::tokenizer::MlxcelTokenizer,
    prompt: &str,
    has_audio: bool,
) -> Result<Vec<i32>> {
    let plain_prompt = if has_audio {
        std::borrow::Cow::Owned(
            crate::server::types::request::strip_ordered_media_sentinels(prompt)
                .map_err(anyhow::Error::msg)?,
        )
    } else {
        std::borrow::Cow::Borrowed(prompt)
    };
    let add_special = !tokenizer.prompt_carries_bos(&plain_prompt);
    let ids = tokenizer.encode(&plain_prompt, add_special)?;
    Ok(ids.iter().map(|&x| x as i32).collect())
}

impl ModelProvider {
    /// Ask the worker to shut down without waiting for it to finish.
    ///
    /// Router-pool unload uses this before observing [`Self::worker_exit_observer`].
    /// Sending the signal is idempotent: a closed channel means the worker has
    /// already moved past the request loop or exited.
    pub fn shutdown_worker(&self) -> bool {
        send_shutdown_signal(&self.request_tx)
    }

    /// Observe actual worker-thread completion after worker-local model state is
    /// destroyed, including early returns and panics.
    pub fn worker_exit_observer(&self) -> Arc<WorkerExitObserver> {
        self.worker_exit.clone()
    }

    pub fn worker_exit_observed(&self) -> bool {
        self.worker_exit.observed()
    }

    /// Ask the worker to exit and wait until it has released the model.
    ///
    /// Every owner that lets the process return from `main` while a worker
    /// may still hold a model must call this first. The worker frees its MLX
    /// arrays on its own thread after the request loop ends; if `main` returns
    /// meanwhile, the C runtime runs static destructors concurrently, and a
    /// free that reaches an MLX singleton after its destructor (the CPU
    /// backend's `CommonAllocator` is a function-local static with virtual
    /// `free`) aborts with `pure virtual method called` (#2738).
    /// [`Drop`] deliberately stays non-blocking: it also runs on tokio runtime
    /// threads during router and `AppState` teardown.
    ///
    /// Idempotent: a worker that already exited returns `Ok` at once, a
    /// second call returns `Ok`, and a closed request channel is not an error
    /// (the worker is already past its request loop). Returns `Err` naming the
    /// timeout when the worker is still running after `timeout`, and `Err`
    /// carrying the panic message when the worker panicked.
    ///
    /// The error is a [`WorkerShutdownError`], so an exit-path caller can tell
    /// a timeout from a panic. A timeout means the worker is still running,
    /// and on a CPU build the process may abort with `pure virtual method
    /// called` at exit if it does not finish before `main` returns.
    pub fn shutdown_and_wait(&self, timeout: Duration) -> Result<()> {
        let _ = send_shutdown_signal(&self.request_tx);
        if !self.worker_exit.wait_timeout(timeout) {
            // `Debug` keeps whole seconds as "120s" and prints a sub-second
            // timeout as "500ms" instead of "0s".
            return Err(anyhow::Error::new(WorkerShutdownError::Timeout { timeout }));
        }
        if let Some(message) = self.worker_exit.panic_message() {
            return Err(anyhow::Error::new(WorkerShutdownError::Panicked {
                message,
            }));
        }
        Ok(())
    }

    /// Submit a background prompt-cache warm-up (issue #1144).
    ///
    /// Fire and forget by design. The caller has already answered the client,
    /// so a warm-up that cannot be delivered must not surface anywhere: a full
    /// or closed channel just means the next turn falls back to the #1143
    /// boundary snapshot, which is a hit, not an error.
    ///
    /// Used by: `server::routes::chat` (streaming and non-streaming)
    pub(crate) fn submit_prompt_cache_warmup(
        &self,
        tokens: Vec<i32>,
        ctx: crate::server::config::PromptCacheRequestContext,
    ) {
        if self
            .request_tx
            .send(ModelRequest::PromptCacheWarmup { tokens, ctx })
            .is_err()
        {
            tracing::debug!("prompt-cache warm-up not submitted: worker channel closed");
        }
    }
}

fn send_shutdown_signal(request_tx: &mpsc::Sender<ModelRequest>) -> bool {
    request_tx.send(ModelRequest::Shutdown).is_ok()
}

/// How long a process-owning caller of [`ModelProvider::shutdown_and_wait`]
/// (the in-process chat server, `start_server`, the pipeline smoke tests)
/// waits for the worker thread to release the model before giving up.
///
/// The wait is the only bound on exit: model load has no cancellation point,
/// so a worker that is still loading when this deadline expires keeps
/// running. `main` then returns while that worker may still free MLX arrays,
/// and a CPU build (the only backend whose allocator is a function-local
/// static) may abort with `pure virtual method called` at exit. The timeout
/// is logged with that warning rather than treated as a clean exit.
pub const WORKER_EXIT_TIMEOUT: Duration = Duration::from_secs(120);

/// Default timeout applied after the first generated token has been received
/// to detect a hung model worker.
///
/// Once the prefill is complete and decoding has begun, each subsequent decode
/// step should finish within a bounded wall-clock time. The model worker thread
/// emits events in a tight loop during decode; if no event arrives within this
/// window, the request is considered hung.
///
/// 300 seconds (5 minutes) is deliberately generous to handle large batch
/// sizes, slow hardware, and long decode chains without causing false-positive
/// timeouts during normal operation. Operators can configure this with
/// `--timeout SECONDS`. Setting `--timeout 0` falls back to this 300 s default
/// (with a logged warning at startup) because `0` would otherwise expire every
/// request instantly.
///
/// At runtime the per-provider `Duration` resolved by
/// [`validated_decode_hang_timeout`] is threaded through
/// [`drain_generation_events`] / [`drain_generation_events_with_logprobs`] /
/// [`drain_generation_events_impl`]; this constant is the fallback used by
/// [`validated_decode_hang_timeout`] and the constructors that do not see a
/// `ServerConfig`.
#[doc(hidden)] // pub(crate) for tests
pub(crate) const DECODE_HANG_TIMEOUT: Duration = Duration::from_secs(300);

/// Resolve the request-visible timeout without logging.
///
/// Startup validation owns the warning for a zero CLI value, while every
/// [`LiveSettings`](crate::server::LiveSettings) snapshot stores this effective
/// value so HTTP requests and router handoffs cannot bypass the fallback.
pub(crate) fn effective_decode_timeout_seconds(decode_timeout_seconds: u64) -> u64 {
    if decode_timeout_seconds == 0 {
        DECODE_HANG_TIMEOUT.as_secs()
    } else {
        decode_timeout_seconds
    }
}

/// Validate `decode_timeout_seconds` from the server config and convert it to
/// a `Duration`.
///
/// Returns the configured duration on success. Logs a warning and returns the
/// fallback ([`DECODE_HANG_TIMEOUT`]) when the value is `0`, which would cause
/// every request to time out instantly ("invalid timeout config values produce a clean log message").
///
/// Used by: `ModelProvider::new_with_server_config_and_prompt_cache` (the only
/// constructor that receives a `ServerConfig`); other constructors default to
/// [`DECODE_HANG_TIMEOUT`].
pub(crate) fn validated_decode_hang_timeout(decode_timeout_seconds: u64) -> Duration {
    if decode_timeout_seconds == 0 {
        tracing::warn!(
            "server decode_timeout_seconds is 0, which would expire immediately; \
             using built-in fallback of {}s. \
             Set --decode-timeout to a positive value to suppress this warning.",
            DECODE_HANG_TIMEOUT.as_secs()
        );
    }
    Duration::from_secs(effective_decode_timeout_seconds(decode_timeout_seconds))
}

/// Whether this process serves through RNGD chips: `MLXCEL_BACKEND=rngd`.
#[cfg(feature = "rngd-backend")]
pub(crate) fn rngd_serve_backend_selected() -> bool {
    std::env::var("MLXCEL_BACKEND").ok().as_deref() == Some("rngd")
}

/// Map the server's `--max-batch-size` to one of the OpenXLA engine's bundled
/// slot counts (issue #449 M3 Stage 2c): the largest bundled `B_max` that does
/// not exceed the request, defaulting to the smallest. The engine compiles one
/// ragged graph per slot count, so the server picks from the bundled set rather
/// than any value.
#[cfg(feature = "xla-iree")]
fn xla_serve_b_max(max_batch_size: usize) -> usize {
    if max_batch_size >= 8 { 8 } else { 4 }
}

/// Drain `response_rx`, forwarding decoded tokens to `on_token` and applying
/// the two-phase timeout policy described on
/// [`drain_generation_events_impl`].
///
/// `decode_hang_timeout` is the per-provider Phase-2 bound resolved at startup
/// via [`validated_decode_hang_timeout`]; pass [`DECODE_HANG_TIMEOUT`] when a
/// caller has no configured value.
pub(super) fn drain_generation_events<F>(
    response_rx: mpsc::Receiver<GenerateEvent>,
    decode_hang_timeout: Duration,
    mut on_token: F,
) -> Result<GenerationResult>
where
    F: FnMut(String),
{
    // Accumulate logprobs from TokenWithLogprobs events so the final
    // GenerationResult can carry them even in non-streaming mode.
    let mut accumulated_logprobs: Vec<TokenLogprobData> = Vec::new();

    let mut result =
        drain_generation_events_impl(&response_rx, decode_hang_timeout, |event| match event {
            // An empty piece is the per-token frame b10621 sends while a stop
            // string is being matched (#1477): it carries the token's id and
            // nothing to append, so a text-only consumer skips it.
            GenerateEvent::Token(token, _) => {
                if !token.is_empty() {
                    on_token(token);
                }
                Ok(None)
            }
            // Collect logprobs even when the streaming callback ignores them.
            GenerateEvent::TokenWithLogprobs(token, _, lp) => {
                accumulated_logprobs.push(lp);
                if !token.is_empty() {
                    on_token(token);
                }
                Ok(None)
            }
            // The prefill snapshot is only consumed by the native completion
            // route's streaming arm; every other consumer skips it.
            GenerateEvent::Prefill(_) => Ok(None),
            GenerateEvent::Done(result) => Ok(Some(result)),
            GenerateEvent::Error(err) => Err(anyhow::anyhow!(err)),
            GenerateEvent::Admitted => Ok(None),
            GenerateEvent::RequestMemoryRejected(err) => Err(anyhow::Error::new(err)),
        })?;

    if !accumulated_logprobs.is_empty() {
        result.logprobs = Some(accumulated_logprobs);
    }

    Ok(result)
}

/// Like [`drain_generation_events`] but also forwards every prefill progress
/// observation to `on_prefill`.
pub(super) fn drain_generation_events_observing_prefill<F, P>(
    response_rx: mpsc::Receiver<GenerateEvent>,
    decode_hang_timeout: Duration,
    cancelled: Option<&AtomicBool>,
    mut on_token: F,
    mut on_prefill: P,
) -> Result<GenerationResult>
where
    F: FnMut(String),
    P: FnMut(PrefillStats),
{
    let mut accumulated_logprobs: Vec<TokenLogprobData> = Vec::new();

    let mut result = drain_generation_events_until_cancelled(
        &response_rx,
        decode_hang_timeout,
        cancelled,
        |event| match event {
            GenerateEvent::Token(token, _) => {
                if !token.is_empty() {
                    on_token(token);
                }
                Ok(None)
            }
            GenerateEvent::TokenWithLogprobs(token, _, lp) => {
                accumulated_logprobs.push(lp);
                if !token.is_empty() {
                    on_token(token);
                }
                Ok(None)
            }
            GenerateEvent::Prefill(stats) => {
                on_prefill(stats);
                Ok(None)
            }
            GenerateEvent::Done(result) => Ok(Some(result)),
            GenerateEvent::Error(err) => Err(anyhow::anyhow!(err)),
            GenerateEvent::Admitted => Ok(None),
            GenerateEvent::RequestMemoryRejected(err) => Err(anyhow::Error::new(err)),
        },
    )?;

    if !accumulated_logprobs.is_empty() {
        result.logprobs = Some(accumulated_logprobs);
    }

    Ok(result)
}

/// Like [`drain_generation_events`] but exposes per-token logprob data to the
/// callback. `decode_hang_timeout` follows the same contract.
pub(super) fn drain_generation_events_with_logprobs<F>(
    response_rx: mpsc::Receiver<GenerateEvent>,
    decode_hang_timeout: Duration,
    mut on_token: F,
) -> Result<GenerationResult>
where
    F: FnMut(String, Option<TokenLogprobData>),
{
    drain_generation_events_impl(&response_rx, decode_hang_timeout, |event| match event {
        // Empty pieces are the stop-matcher hold-back frames (#1477); only the
        // native route has a frame to put one on.
        GenerateEvent::Token(token, _) => {
            if !token.is_empty() {
                on_token(token, None);
            }
            Ok(None)
        }
        // A held-back partial-UTF-8 token arrives with empty text and keeps its
        // logprobs (#3801): forward it so the caller can emit an empty-text
        // entry and the arrays stay one-per-sampled-token.
        GenerateEvent::TokenWithLogprobs(token, _, lp) => {
            on_token(token, Some(lp));
            Ok(None)
        }
        GenerateEvent::Prefill(_) => Ok(None),
        GenerateEvent::Done(result) => Ok(Some(result)),
        GenerateEvent::Error(err) => Err(anyhow::anyhow!(err)),
        GenerateEvent::Admitted => Ok(None),
        GenerateEvent::RequestMemoryRejected(err) => Err(anyhow::Error::new(err)),
    })
}

/// Like [`drain_generation_events_with_logprobs`] but also forwards every
/// prefill progress observation to `on_prefill`.
pub(super) fn drain_generation_events_with_logprobs_observing_prefill<F, P>(
    response_rx: mpsc::Receiver<GenerateEvent>,
    decode_hang_timeout: Duration,
    mut on_token: F,
    mut on_prefill: P,
) -> Result<GenerationResult>
where
    F: FnMut(String, Option<TokenLogprobData>),
    P: FnMut(PrefillStats),
{
    drain_generation_events_impl(&response_rx, decode_hang_timeout, |event| match event {
        GenerateEvent::Token(token, _) => {
            if !token.is_empty() {
                on_token(token, None);
            }
            Ok(None)
        }
        GenerateEvent::TokenWithLogprobs(token, _, lp) => {
            on_token(token, Some(lp));
            Ok(None)
        }
        GenerateEvent::Prefill(stats) => {
            on_prefill(stats);
            Ok(None)
        }
        GenerateEvent::Done(result) => Ok(Some(result)),
        GenerateEvent::Error(err) => Err(anyhow::anyhow!(err)),
        GenerateEvent::Admitted => Ok(None),
        GenerateEvent::RequestMemoryRejected(err) => Err(anyhow::Error::new(err)),
    })
}

/// Like [`drain_generation_events_with_logprobs`] but also forwards the
/// one-shot [`GenerateEvent::Prefill`] snapshot (issue #1441).
///
/// The native `/completion` streaming arm needs the prefill figures while the
/// stream is still open, because b10621 attaches them to every frame under
/// `timings_per_token`. `on_prefill` fires at most once, before the first
/// token; a request whose backend never emits the snapshot simply never calls
/// it.
pub(super) fn drain_generation_events_with_prefill<F, P>(
    response_rx: mpsc::Receiver<GenerateEvent>,
    decode_hang_timeout: Duration,
    mut on_token: F,
    mut on_prefill: P,
) -> Result<GenerationResult>
where
    F: FnMut(String, TokenMeta, Option<TokenLogprobData>),
    P: FnMut(PrefillStats),
{
    drain_generation_events_impl(&response_rx, decode_hang_timeout, |event| match event {
        // The native arm forwards EVERY piece, empty ones included: b10621
        // sends one partial frame per decoded token, and a piece the stop
        // matcher held back still carries that token's id and count (#1477).
        GenerateEvent::Token(token, meta) => {
            on_token(token, meta, None);
            Ok(None)
        }
        GenerateEvent::TokenWithLogprobs(token, meta, lp) => {
            on_token(token, meta, Some(lp));
            Ok(None)
        }
        GenerateEvent::Prefill(stats) => {
            on_prefill(stats);
            Ok(None)
        }
        GenerateEvent::Done(result) => Ok(Some(result)),
        GenerateEvent::Error(err) => Err(anyhow::anyhow!(err)),
        GenerateEvent::Admitted => Ok(None),
        GenerateEvent::RequestMemoryRejected(err) => Err(anyhow::Error::new(err)),
    })
}

/// Core receive loop that distinguishes "prefill still running" from "hung
/// model".
///
/// Two-phase timeout strategy:
///
/// **Phase 1 — prefill window** (`decode_phase_started == false`): block
/// indefinitely (`recv()`). Long prompts (32k+ tokens) may require minutes of
/// prefill computation before the first generated token appears. Any timeout
/// applied here would incorrectly abort valid in-progress requests.
///
/// **Phase 2 — decode window** (`decode_phase_started == true`): apply
/// `decode_hang_timeout`. Once decoding has started, each subsequent decode
/// step is a single forward pass that should complete in seconds even on slow
/// hardware, so a bounded window catches genuine worker deadlocks without
/// false-positives on legitimate long-running decode chains. The provider
/// resolves this duration at startup from the `--timeout SECONDS` CLI flag via
/// [`validated_decode_hang_timeout`]; `--timeout 0` falls back to the
/// [`DECODE_HANG_TIMEOUT`] (300 s) default with a logged warning.
///
/// `handler` maps a `GenerateEvent` to `Ok(Some(result))` (done),
/// `Ok(None)` (continue), or `Err(...)` (fatal).
pub(super) fn drain_generation_events_impl<H>(
    response_rx: &mpsc::Receiver<GenerateEvent>,
    decode_hang_timeout: Duration,
    handler: H,
) -> Result<GenerationResult>
where
    H: FnMut(GenerateEvent) -> Result<Option<GenerationResult>>,
{
    drain_generation_events_until_cancelled(response_rx, decode_hang_timeout, None, handler)
}

fn drain_generation_events_until_cancelled<H>(
    response_rx: &mpsc::Receiver<GenerateEvent>,
    decode_hang_timeout: Duration,
    cancelled: Option<&AtomicBool>,
    mut handler: H,
) -> Result<GenerationResult>
where
    H: FnMut(GenerateEvent) -> Result<Option<GenerationResult>>,
{
    let mut decode_phase_started = false;

    loop {
        let started = Instant::now();
        let event = loop {
            anyhow::ensure!(
                !cancelled.is_some_and(|token| token.load(Ordering::Acquire)),
                "request cancelled during generation"
            );
            let remaining =
                decode_phase_started.then(|| decode_hang_timeout.saturating_sub(started.elapsed()));
            let poll = Duration::from_millis(100);
            let received = match (remaining, cancelled) {
                (Some(remaining), Some(_)) => response_rx.recv_timeout(remaining.min(poll)),
                (Some(remaining), None) => response_rx.recv_timeout(remaining),
                (None, Some(_)) => response_rx.recv_timeout(poll),
                (None, None) => response_rx
                    .recv()
                    .map_err(|_| mpsc::RecvTimeoutError::Disconnected),
            };
            match received {
                Ok(event) => break event,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(anyhow::Error::new(ChatWorkerGoneError));
                }
                Err(mpsc::RecvTimeoutError::Timeout)
                    if decode_phase_started && started.elapsed() >= decode_hang_timeout =>
                {
                    anyhow::bail!(
                        "model worker did not produce a token within {}s after decode started; \
                         possible hang or crash. \
                         Increase --timeout if this model legitimately takes longer.",
                        decode_hang_timeout.as_secs()
                    );
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        };

        // Transition to decode phase on any token or result event.
        match &event {
            GenerateEvent::Token(_, _)
            | GenerateEvent::TokenWithLogprobs(_, _, _)
            | GenerateEvent::Done(_) => {
                decode_phase_started = true;
            }
            // The prefill snapshot arrives just before the first token, so it
            // must NOT open the bounded decode window: doing so would start
            // the hang timer while the first token is still being sampled.
            GenerateEvent::Prefill(_) => {}
            GenerateEvent::Error(_)
            | GenerateEvent::Admitted
            | GenerateEvent::RequestMemoryRejected(_) => {}
        }

        if let Some(result) = handler(event)? {
            return Ok(result);
        }
    }
}

impl Drop for ModelProvider {
    fn drop(&mut self) {
        let _ = send_shutdown_signal(&self.request_tx);
        #[cfg(test)]
        if self.wait_for_watcher_on_drop
            && !self.worker_exit.wait_timeout(TEST_DROP_WATCHER_TIMEOUT)
        {
            eprintln!(
                "test ModelProvider {:?} dropped before its worker-exit watcher finished within {TEST_DROP_WATCHER_TIMEOUT:?} (thread {:?})",
                self.model_id,
                thread::current().name()
            );
        }
    }
}

#[cfg(test)]
include!("model_provider_test_support.rs");

#[cfg(test)]
#[path = "model_provider_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "model_provider_drop_tests.rs"]
mod drop_tests;
