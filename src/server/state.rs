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

//! Shared server state and metrics containers.
//!
//! Route handlers only need these coordination structs; separating them from
//! startup/config policy keeps request handling focused on state access rather
//! than construction details.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use crate::distributed::pipeline::{PipelineObservability, PpTracer};
use crate::tokenizer::MlxcelTokenizer;

use super::audio_model::AudioModelProvider;
use super::batch::BatchObservability;
use super::conversation_store::ConversationStore;
use super::decision_model::DecisionModelProvider;
use super::embedding_model::EmbeddingModelProvider;
use super::image_model::ImageModelProvider;
use super::music_model::MusicModelProvider;
use super::prompt_cache::{PromptCacheStore, metrics::PromptCacheMetrics};
use super::rerank_model::RerankModelProvider;
use super::responses_store::ResponsesStore;
use super::serving_role::ServingRole;
use super::slots_state::SlotRegistry;
use super::{ChatTemplateProcessor, LiveSettings, ModelProvider, ServerConfig};

/// Server-wide metrics counters (atomic, lock-free).
pub struct Metrics {
    pub requests_total: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub completion_tokens_total: AtomicU64,
    pub generation_time_ms_total: AtomicU64,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            completion_tokens_total: AtomicU64::new(0),
            generation_time_ms_total: AtomicU64::new(0),
        }
    }

    pub fn record_request(
        &self,
        prompt_tokens: usize,
        completion_tokens: usize,
        generation_time_ms: u64,
    ) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens_total
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        self.completion_tokens_total
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
        self.generation_time_ms_total
            .fetch_add(generation_time_ms, Ordering::Relaxed);
    }
}

/// Batch-level metrics updated by the scheduler and single-stream worker paths.
///
/// All fields are atomic for lock-free reads from HTTP handlers and
/// writes from the single scheduler thread.
pub struct BatchMetrics {
    /// Number of sequences currently in the active decode batch.
    pub active_count: AtomicUsize,
    /// Number of requests waiting in the prefill queue.
    pub queue_depth: AtomicUsize,
    /// Cumulative number of sequences that have completed generation.
    pub total_sequences_processed: AtomicU64,
    /// Cumulative number of tokens generated across all sequences.
    pub total_tokens_generated: AtomicU64,
    /// Cumulative number of preemptive evictions.
    pub preemptions_total: AtomicU64,

    /// Post-load per-request context window published by the model worker.
    ///
    /// Zero means startup geometry remains authoritative. A non-zero value is
    /// published when a model that cannot batch clamps the configured decode
    /// width to one and therefore restores the whole server context to that
    /// request (#1815).
    runtime_context_size: AtomicUsize,
    /// Post-load KV cap paired with [`Self::runtime_context_size`]. The worker
    /// stores this first and then release-publishes the context size, allowing
    /// route readers to acquire a coherent geometry pair.
    runtime_max_kv_size: AtomicUsize,
    /// The per-slot KV bound the live scheduler refuses prompts against; `0`
    /// until a scheduler publishes one, or when the bound is unset (#2877).
    prompt_admission_bound: AtomicUsize,
    /// The disaggregated role whose loop owns the scheduler thread: `0` for
    /// none, otherwise the `ServingRole` discriminant plus one (#4263).
    serving_role: AtomicU8,

    // -- prompt-prefix cache Prometheus counters --
    /// Cumulative successful prompt-cache adoptions (hits). Incremented by the
    /// scheduler's `try_adopt_cached_prefix` when an entry is adopted.
    pub prompt_cache_hits_total: AtomicU64,
    /// Cumulative prompt-cache misses. Incremented in the scheduler when a
    /// dense KV lookup ran and no prefix was adopted (including a store hit
    /// the scheduler declined).
    pub prompt_cache_misses_total: AtomicU64,
    /// Cumulative prefix tokens reused across all hits. Σ matched-prefix
    /// lengths from `try_adopt_cached_prefix`.
    pub prompt_cache_prefix_tokens_reused_total: AtomicU64,
    /// Cumulative evictions labeled by reason: lru / ttl / capacity.
    ///
    /// Stored as three separate atomics and combined into labeled Prometheus
    /// output by the `/metrics` handler.
    pub prompt_cache_evictions_lru_total: AtomicU64,
    pub prompt_cache_evictions_ttl_total: AtomicU64,
    pub prompt_cache_evictions_capacity_total: AtomicU64,
    /// Cumulative exact-prefix snapshot hits.
    pub prompt_cache_snapshot_hits_total: AtomicU64,
    /// Cumulative exact-prefix snapshot misses.
    pub prompt_cache_snapshot_misses_total: AtomicU64,
    /// Cumulative tokens reused through exact-prefix snapshots.
    pub prompt_cache_snapshot_tokens_reused_total: AtomicU64,
    /// Cumulative snapshot evictions.
    pub prompt_cache_snapshot_evictions_lru_total: AtomicU64,
    pub prompt_cache_snapshot_evictions_ttl_total: AtomicU64,
    /// Current byte footprint of all live prompt-cache entries (gauge).
    pub prompt_cache_bytes: AtomicU64,
    /// Current number of live prompt-cache entries (gauge).
    pub prompt_cache_entries: AtomicU64,
    /// External prefix tier counters (issue #3699), shared with the tier's
    /// I/O worker. Reports nothing until the tier is configured.
    pub external_prefix: Arc<crate::distributed::external_prefix::metrics::ExternalPrefixMetrics>,
}

impl Default for BatchMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchMetrics {
    pub fn new() -> Self {
        Self {
            active_count: AtomicUsize::new(0),
            queue_depth: AtomicUsize::new(0),
            total_sequences_processed: AtomicU64::new(0),
            total_tokens_generated: AtomicU64::new(0),
            preemptions_total: AtomicU64::new(0),
            runtime_context_size: AtomicUsize::new(0),
            runtime_max_kv_size: AtomicUsize::new(0),
            prompt_admission_bound: AtomicUsize::new(0),
            serving_role: AtomicU8::new(0),
            prompt_cache_hits_total: AtomicU64::new(0),
            prompt_cache_misses_total: AtomicU64::new(0),
            prompt_cache_prefix_tokens_reused_total: AtomicU64::new(0),
            prompt_cache_evictions_lru_total: AtomicU64::new(0),
            prompt_cache_evictions_ttl_total: AtomicU64::new(0),
            prompt_cache_evictions_capacity_total: AtomicU64::new(0),
            prompt_cache_snapshot_hits_total: AtomicU64::new(0),
            prompt_cache_snapshot_misses_total: AtomicU64::new(0),
            prompt_cache_snapshot_tokens_reused_total: AtomicU64::new(0),
            prompt_cache_snapshot_evictions_lru_total: AtomicU64::new(0),
            prompt_cache_snapshot_evictions_ttl_total: AtomicU64::new(0),
            prompt_cache_bytes: AtomicU64::new(0),
            prompt_cache_entries: AtomicU64::new(0),
            external_prefix: Arc::default(),
        }
    }

    /// Record the role loop that owns the scheduler thread, or will once the
    /// model has loaded, or that none does.
    pub(crate) fn publish_serving_role(&self, role: Option<ServingRole>) {
        self.serving_role
            .store(role.map_or(0, |role| role as u8 + 1), Ordering::Release);
    }

    /// The role this node serves, or is about to serve once its model has
    /// loaded. HTTP generation is refused while it is set.
    pub(crate) fn serving_role(&self) -> Option<ServingRole> {
        match self.serving_role.load(Ordering::Acquire) {
            0 => None,
            1 => Some(ServingRole::Prefill),
            _ => Some(ServingRole::Decode),
        }
    }

    /// Current number of active decode sequences.
    pub fn active_count(&self) -> usize {
        self.active_count.load(Ordering::Relaxed)
    }

    /// Current prefill queue depth.
    pub fn queue_depth(&self) -> usize {
        self.queue_depth.load(Ordering::Relaxed)
    }

    /// Update active count (called by scheduler thread).
    pub fn set_active_count(&self, count: usize) {
        self.active_count.store(count, Ordering::Relaxed);
    }

    /// Update queue depth (called by scheduler thread).
    pub fn set_queue_depth(&self, depth: usize) {
        self.queue_depth.store(depth, Ordering::Relaxed);
    }

    /// Reserve one queued single-stream request before enqueueing it.
    ///
    /// The DiffusionGemma, LLaDA-2, and Florence-2 workers bypass
    /// `BatchScheduler`, so they publish their pending mpsc depth here to keep
    /// route admission and observability on the same gauge as batched serving.
    pub fn try_reserve_queue_slot(&self, max_queue_depth: usize) -> bool {
        self.queue_depth
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |depth| {
                (depth < max_queue_depth).then_some(depth + 1)
            })
            .is_ok()
    }

    /// Release one queued single-stream request after dequeue or failed send.
    pub fn release_queue_slot(&self) {
        loop {
            let depth = self.queue_depth.load(Ordering::Relaxed);
            assert!(
                depth > 0,
                "single-stream queue slot released without reservation"
            );
            if self
                .queue_depth
                .compare_exchange_weak(depth, depth - 1, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                break;
            }
        }
    }

    /// Record a completed sequence (called by scheduler thread).
    pub fn record_sequence_completed(&self, tokens_generated: usize) {
        self.total_sequences_processed
            .fetch_add(1, Ordering::Relaxed);
        self.total_tokens_generated
            .fetch_add(tokens_generated as u64, Ordering::Relaxed);
    }

    /// Record a preemptive eviction (called by scheduler thread).
    pub fn record_preemption(&self) {
        self.preemptions_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Publish the effective post-load context geometry for route metadata.
    pub fn publish_runtime_context_geometry(
        &self,
        context_size: usize,
        max_kv_size: Option<usize>,
    ) {
        self.runtime_max_kv_size
            .store(max_kv_size.unwrap_or(0), Ordering::Relaxed);
        self.runtime_context_size
            .store(context_size, Ordering::Release);
    }

    /// Publish the scheduler's admission capability and per-slot KV bound.
    /// Zero means unpublished, and a published unbounded scheduler uses MAX.
    pub fn publish_prompt_admission_bound(&self, max_kv_size: Option<usize>) {
        self.prompt_admission_bound.store(
            max_kv_size.filter(|&size| size != 0).unwrap_or(usize::MAX),
            Ordering::Release,
        );
    }

    /// Mark scheduler admission as not published, as on a dedicated worker.
    #[cfg(test)]
    pub(crate) fn withdraw_prompt_admission_for_tests(&self) {
        self.prompt_admission_bound.store(0, Ordering::Release);
    }

    pub(crate) fn scheduler_admission_is_ready(&self) -> bool {
        self.prompt_admission_bound.load(Ordering::Acquire) != 0
    }

    /// The per-slot KV bound a text prompt must fit, when one is in force.
    pub fn prompt_admission_bound(&self) -> Option<usize> {
        let value = self.prompt_admission_bound.load(Ordering::Acquire);
        (value != 0 && value != usize::MAX).then_some(value)
    }

    /// Return the post-load context override, when the worker published one.
    pub fn runtime_context_size(&self) -> Option<usize> {
        let value = self.runtime_context_size.load(Ordering::Acquire);
        (value > 0).then_some(value)
    }

    /// Return the post-load KV-cap override paired with the context override.
    pub fn runtime_max_kv_size(&self) -> Option<usize> {
        self.runtime_context_size()?;
        let value = self.runtime_max_kv_size.load(Ordering::Relaxed);
        (value > 0).then_some(value)
    }

    // -- Prompt-prefix cache helpers --

    /// Record a prompt-cache hit and the number of tokens that were reused.
    ///
    /// Called by the scheduler's `try_adopt_cached_prefix` on success.
    pub fn record_prompt_cache_hit(&self, matched_tokens: usize) {
        self.prompt_cache_hits_total.fetch_add(1, Ordering::Relaxed);
        self.prompt_cache_prefix_tokens_reused_total
            .fetch_add(matched_tokens as u64, Ordering::Relaxed);
    }

    /// Record a prompt-cache miss: a dense lookup ran and no prefix was adopted
    /// (including a declined hit).
    pub fn record_prompt_cache_miss(&self) {
        self.prompt_cache_misses_total
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record an LRU eviction from the prompt-cache store.
    pub fn record_prompt_cache_eviction_lru(&self) {
        self.prompt_cache_evictions_lru_total
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record a TTL eviction from the prompt-cache store.
    pub fn record_prompt_cache_eviction_ttl(&self) {
        self.prompt_cache_evictions_ttl_total
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record a capacity-pressure eviction from the prompt-cache store.
    ///
    /// A capacity eviction occurs when an insert triggers a byte-budget or
    /// entry-count cap enforcement that ejects one or more existing entries.
    pub fn record_prompt_cache_eviction_capacity(&self) {
        self.prompt_cache_evictions_capacity_total
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_prompt_cache_snapshot_hit(&self, matched_tokens: usize) {
        self.prompt_cache_snapshot_hits_total
            .fetch_add(1, Ordering::Relaxed);
        self.prompt_cache_snapshot_tokens_reused_total
            .fetch_add(matched_tokens as u64, Ordering::Relaxed);
    }

    pub fn record_prompt_cache_snapshot_miss(&self) {
        self.prompt_cache_snapshot_misses_total
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_prompt_cache_snapshot_eviction_lru(&self) {
        self.prompt_cache_snapshot_evictions_lru_total
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_prompt_cache_snapshot_eviction_ttl(&self) {
        self.prompt_cache_snapshot_evictions_ttl_total
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Overwrite the prompt-cache byte and entry gauges.
    ///
    /// Called after every insert or eviction so `/metrics` always reflects
    /// the current store size. Safe to call from the scheduler thread only.
    pub fn update_prompt_cache_gauges(&self, bytes: usize, entries: usize) {
        self.prompt_cache_bytes
            .store(bytes as u64, Ordering::Relaxed);
        self.prompt_cache_entries
            .store(entries as u64, Ordering::Relaxed);
    }
}

/// Bridges [`BatchMetrics`] into the [`PromptCacheMetrics`] callback surface
/// consumed by [`PromptCacheStore`].
///
/// Constructed once at server startup and shared via `Arc` between the store
/// and the metrics reader so the single `BatchMetrics` instance stays as the
/// source of truth for all Prometheus output.
///
/// Each counter has one writer. The adapter forwards evictions and snapshot
/// misses; dense hits, dense misses, snapshot hits, and both reused-token
/// totals are written by the scheduler, which knows whether a lookup was
/// actually adopted and how many tokens it reused (#3246).
///
/// Used by: startup.rs (PromptCacheStore::with_metrics call site)
pub struct BatchMetricsCacheAdapter {
    inner: Arc<BatchMetrics>,
}

impl BatchMetricsCacheAdapter {
    pub fn new(metrics: Arc<BatchMetrics>) -> Self {
        Self { inner: metrics }
    }
}

impl PromptCacheMetrics for BatchMetricsCacheAdapter {
    fn record_insert(&self, _bytes: usize) {
        // Gauge is updated via `update_prompt_cache_gauges`; no separate
        // counter is defined for raw inserts at the `BatchMetrics` level.
    }

    fn record_reject_oversized(&self, _bytes: usize) {
        // No dedicated counter in `BatchMetrics` for oversized rejects;
        // `BatchObservability::prompt_cache_insert_rejects` covers this.
    }

    fn record_lookup(&self, _hit: bool, _matched_len: usize) {
        // The scheduler is the only writer of the dense hit, miss, and
        // reused-token counters (#3246): `finish_prompt_cache_adopt` records a
        // hit with the adopted length that becomes `cached_tokens`, and
        // admission records a miss when a dense lookup ran and adopted no
        // prefix (`PrefixAdoptOutcome::DenseMiss`, #3294), so a family that
        // never runs a dense lookup records none. Forwarding the store's raw
        // lookup here as well counted every lookup twice.
    }

    fn record_evict_lru(&self, _bytes: usize) {
        self.inner.record_prompt_cache_eviction_lru();
    }

    fn record_evict_ttl(&self, _bytes: usize) {
        self.inner.record_prompt_cache_eviction_ttl();
    }

    fn record_snapshot_lookup(&self, hit: bool, _matched_len: usize) {
        // Snapshot hits and their token total come from the scheduler's
        // restore-success sites (`try_adopt_cached_prefix`, and
        // `adopt_state_checkpoint` for a rebuilt checkpoint), with the
        // restored length it reports as `cached_tokens` (#3246). The store is
        // the only place a snapshot miss is known, so only misses pass here.
        if !hit {
            self.inner.record_prompt_cache_snapshot_miss();
        }
    }

    fn record_snapshot_evict_lru(&self, _bytes: usize) {
        self.inner.record_prompt_cache_snapshot_eviction_lru();
    }

    fn record_snapshot_evict_ttl(&self, _bytes: usize) {
        self.inner.record_prompt_cache_snapshot_eviction_ttl();
    }
}

/// Static media-input capability flags resolved once at server startup
/// Used by HTTP handlers to short-circuit unsupported requests
/// with a clear 400 before reaching the model worker.
///
/// The flags reflect the model type detected from `config.json`, not the
/// request payload — they describe what the loaded model could in principle
/// process, not what any individual request asks for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelMediaSupport {
    /// `true` when the loaded checkpoint is a vision-language model, so
    /// `image_url` content blocks can reach a vision tower.
    ///
    /// Before issue #1451 a text-only checkpoint accepted an image part at the
    /// HTTP boundary, dropped it in `prepare_request_vlm_embeddings`, and
    /// answered from the text alone: a caller could not tell an ignored image
    /// from a described one. It is now refused with b10621's own
    /// `image input is not supported` wording.
    pub image: bool,
    /// This document parser accepts one user message containing one page.
    pub single_page_required: bool,
    /// `true` when the loaded checkpoint can consume `input_audio` content
    /// blocks. A checkpoint that is not multimodal at all refuses them here;
    /// a multimodal checkpoint without an audio tower still refuses later, on
    /// the worker, where the loaded family is known.
    pub audio: bool,
    /// `true` when the loaded model has a native video path: a temporal
    /// encoder (or a per-frame scatter) that consumes `video_url` content
    /// blocks as a clip. Gemma 4 VLM / Unified, Inkling, Kimi-VL and Qwen-VL
    /// qualify; expand the detection logic alongside any new one.
    pub video_native: bool,
    /// `true` when the loaded model has no native video path but does have a
    /// vision tower, so a `video_url` block is served by decoding the clip and
    /// sending the sampled frames as ordered images (issue #1322).
    ///
    /// Separate from [`Self::video_native`] because the two differ in what
    /// reaches the model, not only in whether the request is admitted: the
    /// fallback rewrites the request into `image_url` parts before rendering,
    /// so the worker sees images and `prepared.videos` is empty. Anything that
    /// only needs to know whether a `video_url` part is admitted at all should
    /// read [`Self::video`].
    pub video_frames_fallback: bool,
    /// `true` when the loaded model accepts `video_url` and `input_audio`
    /// content blocks in the *same* request (issue #1349).
    ///
    /// Strictly narrower than `audio && video`: a family can consume each
    /// modality alone and still have no merge path that scatters both into one
    /// token stream, which is why this is its own flag rather than a
    /// conjunction. Only the encoder-free Gemma 4 Unified model qualifies
    /// today. The check lives at the HTTP boundary because request preparation
    /// never sees the loaded model; `LoadedModel::supports_video_with_audio`
    /// is the worker-side sibling and the backstop for routes that skip the
    /// boundary.
    pub video_with_audio: bool,
    /// The refusal text for an `input_audio` part when this checkpoint is a
    /// multimodal family that is known to have no audio encoder at all
    /// (Inkling 2, issue #3376). `None` for every other checkpoint, which keeps
    /// the generic per-kind wording. Always paired with `audio: false`: the
    /// field only chooses what the refusal says, never whether audio is
    /// admitted.
    ///
    /// Carried here, rather than recovered from the model id string, so each
    /// route that reads `ModelMediaSupport` answers with the same sentence.
    pub audio_refusal: Option<&'static str>,
    /// The refusal text for an image or video part when the checkpoint ships
    /// an image tower that mlxcel cannot run yet (NemoChonk, issue #4663), for
    /// which the generic "has no image tower" would be false. Always paired
    /// with `image: false`.
    pub image_refusal: Option<&'static str>,
}

impl ModelMediaSupport {
    /// The all-refusing set, used when the operator passed b10621's
    /// `--no-mmproj` / `--no-mmproj-auto`.
    ///
    /// Upstream's `--no-mmproj` leaves the projector unloaded, and every media
    /// part in a request is then refused. mlxcel cannot leave the projector
    /// unloaded (it is inside the checkpoint) but declines the same requests,
    /// which is the observable half of the flag.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            image: false,
            audio: false,
            video_native: false,
            video_frames_fallback: false,
            video_with_audio: false,
            single_page_required: false,
            audio_refusal: None,
            image_refusal: None,
        }
    }

    /// `true` when a `video_url` content block is admitted at all, natively or
    /// through the frame fallback.
    ///
    /// This is what the HTTP boundary gate keys on, and it keeps the meaning
    /// the single `video` field carried before issue #1322 split it: "this
    /// checkpoint can answer a question about a clip".
    #[must_use]
    pub const fn video(&self) -> bool {
        self.video_native || self.video_frames_fallback
    }
}

/// Shared application state passed into route handlers.
#[derive(Clone)]
pub struct AppState {
    pub model_provider: Arc<ModelProvider>,
    pub config: Arc<ServerConfig>,
    /// Immutable startup defaults used as the base of PATCH `replace`.
    pub startup_live: Arc<LiveSettings>,
    /// Atomically published request-settings snapshot. Readers only hold the
    /// lock long enough to clone the Arc.
    pub(crate) current_live: Arc<RwLock<Arc<LiveSettings>>>,
    /// Serializes PATCH transactions while derived values are recomputed
    /// outside `current_live`'s short publication lock.
    pub(crate) settings_update_lock: Arc<std::sync::Mutex<()>>,
    pub chat_template: Arc<ChatTemplateProcessor>,
    /// Tokenizer for tokenize/detokenize endpoints (thread-safe).
    pub tokenizer: Arc<MlxcelTokenizer>,
    /// Reasoning markers resolved once from the tokenizer's vocab.
    ///
    /// Cached rather than re-inferred per request, and cached HERE rather than
    /// left to each call site, because the primed-open thinking check needs
    /// them on the request path (issue #1554). Before that check was
    /// marker-driven it matched a hardcoded table of prompt suffixes, which
    /// silently failed for any family whose open marker carries no trailing
    /// newline.
    pub thinking_markers: Arc<crate::tokenizer::ThinkingMarkers>,
    /// Model directory path (for props/info).
    pub model_path: PathBuf,
    /// Effective per-slot context window reported on b10621 metadata surfaces.
    effective_context_size: usize,
    /// Static media-input capability flags resolved once at startup.
    pub media_support: ModelMediaSupport,
    /// Whether this server answers `"diffusing": true` with replacement
    /// previews, resolved once from the model and `--generation-mode`.
    ///
    /// Used by: the WebUI catalog and the queue of a streaming response.
    pub denoising_previews: bool,
    /// `MLXCEL_VIDEO_DIR_ALLOWLIST`, canonicalized once at startup (issue
    /// #1766).
    ///
    /// Native-video resolution and the video-frames fallback both resolve
    /// local clips against this rather than re-reading the environment and
    /// calling `std::fs::canonicalize` on each entry per request. Empty by
    /// default, which is the same fail-closed answer an unset variable gives:
    /// no local path resolves until the startup pipeline installs the
    /// operator's list.
    pub(crate) video_dir_allowlist: Arc<Vec<PathBuf>>,
    /// Batch-level metrics (active sequences, queue depth) for admission
    /// control and status reporting.
    pub batch_metrics: Arc<BatchMetrics>,
    /// Detailed batch observability counters (prefill, decode, cache).
    pub batch_observability: Arc<BatchObservability>,
    /// Server metrics (request counts, token throughput).
    pub metrics: Arc<Metrics>,
    /// Pipeline-parallel observability aggregator. Always
    /// present even on non-PP deployments — counters stay at zero.
    pub pp_observability: Arc<PipelineObservability>,
    /// Optional chrome-tracing writer (`--debug-pp-trace`).
    /// `None` when tracing is disabled.
    pub pp_tracer: Option<Arc<PpTracer>>,
    /// Cross-request prompt-prefix KV cache. `None`
    /// when the feature is disabled via [`super::config::ServerConfig::prompt_cache`].
    /// The store is shared with [`ModelProvider`] so the worker thread can
    /// publish and adopt detached caches. HTTP handlers may only call
    /// read-only observation methods on this store.
    pub prompt_cache: Option<Arc<PromptCacheStore>>,
    /// Reasoning the server generated per chat turn, re-injected into a later
    /// request whose client echoed only `content` (issue #2110). Bounded and
    /// evicting; consulted only while `prompt_cache` is installed.
    pub(crate) reasoning_echo: Arc<super::reasoning_echo::ReasoningEchoStore>,
    /// in-memory store backing `POST /v1/responses` with
    /// `store=true`, `GET /v1/responses/:id`, and `previous_response_id`
    /// chaining. `None` when the operator passed
    /// `--responses-store-max-entries 0`.
    pub responses_store: Option<Arc<ResponsesStore>>,
    /// in-memory conversation transcripts referenced by the
    /// `conversation` field in Responses-API requests. `None` when the
    /// store is disabled.
    pub conversation_store: Option<Arc<ConversationStore>>,
    /// MCP servers behind the server-side tool loop on `/v1/responses`
    /// (issue #1457). `None` unless the operator passed `--mcp-tools`; while
    /// it is `None` an `mcp` tool in a request is refused.
    pub(crate) mcp: Option<Arc<super::mcp::McpRuntime>>,
    /// Audio-model provider serving the `/audio/*` endpoints. `None` until a
    /// speech-to-text or text-to-speech model is wired in; while it is `None`
    /// the audio routes return a structured `501 Not Implemented`.
    pub audio_model: Option<Arc<dyn AudioModelProvider>>,
    /// Embedding-model provider serving `POST /v1/embeddings`. `None` until
    /// an embedding checkpoint is loaded (`-m <embedding checkpoint>` or
    /// `--embedding-model`); while it is `None` the route returns a
    /// structured `501 Not Implemented`.
    pub embedding_model: Option<Arc<dyn EmbeddingModelProvider>>,
    /// Image-generation provider serving `POST /v1/images/generations` and
    /// `POST /v1/images/edits`. `None` until `--image-model` loads a checkpoint;
    /// while it is `None` both routes return a structured `501 Not Implemented`
    /// naming the flag.
    pub image_model: Option<Arc<dyn ImageModelProvider>>,
    /// The music model behind `POST /v1/audio/music`. `None` until
    /// `--music-model` loads a checkpoint; the route then returns a `501`
    /// naming the flag.
    pub music_model: Option<Arc<dyn MusicModelProvider>>,
    /// Reranker provider serving `POST /v1/rerank`. `None` until a reranker
    /// checkpoint is loaded (`-m <sequence-classifier checkpoint>` or
    /// `--reranker-model`); while it is `None` the route returns a structured
    /// `501 Not Implemented`.
    pub rerank_model: Option<Arc<dyn RerankModelProvider>>,
    /// Decision-model provider serving `POST /v1/decisions`. `None` until
    /// `--decision-model` loads a checkpoint; while it is `None` the route
    /// returns a structured `501 Not Implemented` naming the flag.
    pub decision_model: Option<Arc<dyn DecisionModelProvider>>,
    /// Realtime VoiceChat engine serving the `/v1/realtime` WebSocket
    /// (#1376). `Some` only when `-m` is a Nemotron VoiceChat checkpoint;
    /// the route is mounted only then.
    pub realtime_engine: Option<Arc<super::realtime_engine::RealtimeVoiceChatEngine>>,
    /// Resumable-stream sessions for the b10621 `/v1/stream` lifecycle
    /// (#1444): streaming requests carrying `X-Conversation-Id` buffer their
    /// SSE bytes here for replay, lookup, and deletion.
    pub(crate) stream_sessions: Arc<super::stream_session::StreamSessionManager>,
    /// Live completions addressable by `POST /v1/chat/completions/control`
    /// (#1444), keyed by their public completion id.
    pub(crate) completion_controls: Arc<super::completion_control::CompletionControlRegistry>,
    /// b10621-compatible slot registry backing `GET /slots`, the native
    /// `id_slot` field, and the `POST /slots/:id_slot` actions (issue #1440).
    pub slots: Arc<SlotRegistry>,
    /// Whether `LLAMA_SERVER_SLOTS_DEBUG` was set at startup: gates the
    /// `prompt` / `generated` fields of `GET /slots`, exactly b10621's
    /// `slots_debug` switch.
    pub slots_debug: bool,
    /// Baseline of the previous `GET /metrics` scrape, backing the
    /// between-scrapes throughput gauges b10621 averages per bucket.
    pub llama_scrape: Arc<std::sync::Mutex<LlamaScrapeBaseline>>,
    /// Unix timestamp of server start, reported as b10621's
    /// `Process-Start-Time-Unix` response header on `GET /metrics`.
    pub started_at_unix: i64,
    /// The composed router the socket serves, set by `create_app` when the
    /// Vertex AI predict adapter is enabled (#1456), so per-instance
    /// dispatch runs through the same middleware stack in-process.
    pub(crate) gcp_dispatch: Arc<std::sync::OnceLock<axum::Router>>,
    /// Per-app WebUI catalog projection cache. Static metadata is cached here;
    /// live provider/lifecycle fields are reprojected on every UI response.
    #[cfg(feature = "webui")]
    pub(crate) webui_catalog_cache: Arc<super::webui::catalog::CatalogProjectionCache>,
    /// Single-model WebUI operation/event coordinator.
    #[cfg(feature = "webui")]
    pub(crate) webui_lifecycle: Arc<super::router_lifecycle::LifecycleCoordinator>,
    /// Startup shape exposed by the WebUI bootstrap route.
    #[cfg(feature = "webui")]
    pub(crate) webui_startup: Arc<super::ServerStartupConfig>,
}

impl AppState {
    /// Effective per-slot context window reported on b10621 metadata surfaces.
    ///
    /// An explicit `--ctx-size` is divided across configured slots before it
    /// reaches `config.context_size`. If the model later clamps decode width to
    /// one, the worker publishes the restored whole-window value through
    /// `batch_metrics`. When startup context is zero, generation resolves the
    /// same model-default window from the checkpoint and falls back to 4096 if
    /// the checkpoint does not declare one.
    pub(crate) fn effective_context_size(&self) -> usize {
        self.batch_metrics
            .runtime_context_size()
            .unwrap_or(self.effective_context_size)
    }

    /// Effective post-load KV cap reported in the `/props` geometry block.
    pub(crate) fn effective_max_kv_size(&self) -> Option<usize> {
        self.batch_metrics
            .runtime_max_kv_size()
            .or(self.config.max_kv_size)
    }
}

fn resolve_effective_context_size(config: &ServerConfig, model_path: &Path) -> usize {
    if config.context_size > 0 {
        return config.context_size;
    }
    crate::read_model_context_window(model_path)
        .unwrap_or(crate::cli::max_tokens::DEFAULT_CONTEXT_WINDOW_FALLBACK)
}

/// Cumulative counter snapshot taken at the previous `/metrics` scrape.
///
/// b10621 accumulates prompt/predict token counts and processing time into a
/// bucket that each scrape drains, then reports the bucket's tokens/second as
/// the `prompt_tokens_seconds` / `predicted_tokens_seconds` gauges. Keeping
/// the previous scrape's cumulative values and differencing produces the same
/// averages without a second set of hot-path counters.
#[derive(Debug, Default, Clone, Copy)]
pub struct LlamaScrapeBaseline {
    pub prompt_tokens: u64,
    pub prompt_us: u64,
    pub predicted_tokens: u64,
    pub predicted_us: u64,
}

/// Whether `LLAMA_SERVER_SLOTS_DEBUG` enables the unredacted `/slots` fields.
fn slots_debug_from_env() -> bool {
    std::env::var("LLAMA_SERVER_SLOTS_DEBUG")
        .ok()
        .map(|v| {
            v.trim()
                .parse::<i64>()
                .map(|n| n != 0)
                .unwrap_or(!v.is_empty())
        })
        .unwrap_or(false)
}

/// Build the slot registry for a config: `--parallel` slots, retaining text
/// only when the debug switch or `--slot-save-path` needs it.
fn build_slot_registry(config: &ServerConfig, slots_debug: bool) -> Arc<SlotRegistry> {
    Arc::new(SlotRegistry::new(
        config.n_parallel,
        slots_debug || config.slot_save_path.is_some(),
    ))
}

/// Share the loaded tokenizer and attach any native (non-Jinja) chat renderer
/// it implies (#1338).
///
/// Kimi K3 ships no chat template, so `resolve_chat_template` hands back the
/// generic default processor and the real format lives in
/// `server::kimi_k3_chat`. Doing the attachment here rather than in
/// `server::startup` means every construction path (the server, the
/// disaggregated worker, and every route test that builds an `AppState`) gets
/// the same wiring from the same two values it already owns.
///
/// DeepSeek-V4 (#3205) does ship a template, but one that never reads tools,
/// tool history or `reasoning_effort`; its native encoder is attached here
/// too, from the model directory, and only over the checkpoint's own
/// template (see [`deepseek_v4_uses_native_encoder`]).
#[cfg(test)]
pub(crate) fn attach_native_chat_renderer(
    tokenizer: MlxcelTokenizer,
    chat_template: ChatTemplateProcessor,
) -> (Arc<MlxcelTokenizer>, ChatTemplateProcessor) {
    attach_native_chat_renderer_for_model(tokenizer, chat_template, None)
}

/// [`attach_native_chat_renderer`] that also reads the checkpoint's
/// `preprocessor_config.json`, so Kimi K3 image prompts are sized with the
/// navit parameters the worker's processor will use (#1342). A missing or
/// unreadable file keeps the published defaults, which are what the worker
/// falls back to as well.
pub(crate) fn attach_native_chat_renderer_for_model(
    tokenizer: MlxcelTokenizer,
    mut chat_template: ChatTemplateProcessor,
    model_dir: Option<&std::path::Path>,
) -> (Arc<MlxcelTokenizer>, ChatTemplateProcessor) {
    let tokenizer = Arc::new(tokenizer);
    // An operator template override (`--chat-template`) builds the processor
    // without the model directory; the steering block is the model's, so it
    // is attached from the directory either way (#3435).
    if let Some(dir) = model_dir {
        chat_template.attach_image_count_validator(dir);
        if chat_template.reasoning_effort_steering().is_none() {
            chat_template.attach_reasoning_effort_steering_from(dir);
        }
    }
    if let Some(renderer) = &mut chat_template.deepseek_vl2 {
        renderer.tokenizer = Some(Arc::clone(&tokenizer));
    }
    // Qwen4 (`qwen4_moe`): message text is data to the reference tokenizer
    // (issue #3767). The model directory decides, so an operator template
    // override does not switch the tokenization the checkpoint was trained on.
    // A Qwen4 tiktoken vocabulary (issue #3770) decides too, since it can be
    // detected from `tokenizer_class` alone. When either says the encoder is
    // needed and the tokenizer has none to offer, requests are refused rather
    // than tokenized flat.
    let qwen4_tiktoken = tokenizer
        .tiktoken()
        .is_some_and(|t| t.family() == crate::tokenizer::TiktokenFamily::Qwen4);
    if qwen4_tiktoken || model_dir.is_some_and(super::qwen4_chat_segments::model_uses_data_segments)
    {
        match super::qwen4_chat_segments::Qwen4SegmentEncoder::new(Arc::clone(&tokenizer)) {
            Some(encoder) => {
                // Operators and `tests/qwen4_reply_provenance_e2e.rs` read
                // this line to confirm the control-id reply path is active.
                tracing::info!(
                    "Qwen4 data-segment encoder attached; message text is encoded as data and \
                     only control ids delimit reasoning"
                );
                chat_template.attach_qwen4_segments(Arc::new(encoder));
            }
            // A `tokenizer.json` without added vocabulary has no control
            // token a typed spelling could become, so the flat path is the
            // reference's there; any other backend cannot keep text as data.
            None if tokenizer.hf_tokenizer().is_none() => {
                tracing::error!(
                    "Qwen4 checkpoint loaded with a tokenizer that cannot encode message text \
                     as data; refusing chat requests rather than tokenizing them flat"
                );
                chat_template.mark_qwen4_segments_unavailable();
            }
            None => {}
        }
    }
    if let Some(renderer) = super::kimi_k3_chat::KimiK3Renderer::new(Arc::clone(&tokenizer)) {
        tracing::info!("Kimi K3 tiktoken vocabulary detected; using the native XTML chat renderer");
        let renderer = match model_dir
            .map(crate::vision::processors::kimi_k3::KimiK3ImageProcessor::from_model_dir)
        {
            Some(Ok(processor)) => renderer.with_navit_config(processor.navit),
            Some(Err(err)) => {
                tracing::warn!(
                    "Kimi K3: preprocessor_config.json is unreadable ({err}); image prompts use \
                     the published navit parameters"
                );
                renderer
            }
            None => renderer,
        };
        chat_template.attach_kimi_k3(Arc::new(renderer));
    } else if tokenizer
        .tiktoken()
        .is_some_and(|t| t.family() == crate::tokenizer::TiktokenFamily::KimiK3)
    {
        // Same fail-open shape the disaggregated router was fixed for in
        // a6aac844 (#1743 security review): `KimiK3Renderer::new` requires
        // all six control-token spellings, and a checkpoint whose
        // `added_tokens_decoder` names only some of them still has a live
        // control block `MlxcelTokenizer::encode` recognizes with special
        // parsing on. Falling through here to the generic template would let
        // `prepare_chat_request_with_cache` render user text as a plain
        // string and hand it to that special-parsing encode, re-tokenizing
        // any `<|open|>` / `<|sep|>` spellings a message body wrote as the
        // real control ids. Gated the same way the router gates it, on the
        // vocabulary family rather than on `kimi_k3_control_ids()`, which is
        // all-or-nothing and would report `None` here regardless.
        tracing::error!(
            "Kimi K3 tiktoken vocabulary detected, but its control-token names are incomplete; \
             refusing to fall back to the generic chat template, which would let message text \
             re-tokenize as control ids"
        );
        chat_template.mark_kimi_k3_family_unrenderable();
    }
    if let Some(dir) = model_dir
        && deepseek_v4_uses_native_encoder(dir, &chat_template)
    {
        tracing::info!(
            "DeepSeek-V4 checkpoint template detected; using the native DeepSeek-V4 prompt \
             encoder (tools, tool history and reasoning_effort)"
        );
        chat_template.attach_deepseek_v4(Arc::new(
            super::deepseek_v4_chat::DeepSeekV4Renderer::new(Arc::clone(&tokenizer)),
        ));
    }
    (tokenizer, chat_template)
}

/// Whether a `deepseek_v4` checkpoint renders through the native encoder
/// (#3205) rather than its Jinja template.
///
/// Only the checkpoint's own template is replaced, as in mlx-vlm, where only
/// the built-in template uses the reference encoder and a custom template
/// keeps Jinja: an operator `--chat-template` / `--chat-template-file`
/// override keeps the Jinja path, and so does a checkpoint template that
/// already renders DSML itself (`｜DSML｜` in its source), which a future
/// release may ship. MIR shares the architecture but not the vocabulary, so
/// the encoder's role tokens are plain text to it.
fn deepseek_v4_uses_native_encoder(
    model_dir: &std::path::Path,
    chat_template: &ChatTemplateProcessor,
) -> bool {
    !chat_template.template_is_override()
        && !chat_template
            .template_source()
            .contains(super::deepseek_v4_chat::DSML_TOKEN)
        && matches!(
            crate::models::get_model_type(model_dir),
            Ok(crate::models::ModelType::DeepSeekV4)
        )
        && !crate::models::mir::is_mir_checkpoint(model_dir)
}

impl AppState {
    /// Create `AppState` with all required components.
    pub fn new(
        model_provider: Arc<ModelProvider>,
        config: ServerConfig,
        chat_template: ChatTemplateProcessor,
        tokenizer: MlxcelTokenizer,
        model_path: PathBuf,
        batch_metrics: Arc<BatchMetrics>,
    ) -> Self {
        let slots_debug = slots_debug_from_env();
        let slots = build_slot_registry(&config, slots_debug);
        let effective_context_size = resolve_effective_context_size(&config, &model_path);
        let denoising_previews =
            super::nld_serve::supports_previews(&model_path, config.nld_generation_mode.as_deref());
        let mut startup_settings = config.live_settings();
        startup_settings.resolved_token_bias =
            super::model_provider::model_worker::resolve_worker_token_bias(
                startup_settings.lang_bias_config.as_ref(),
                &tokenizer,
                &model_path,
            );
        let startup_live = Arc::new(startup_settings);
        let current_live = Arc::new(RwLock::new(startup_live.clone()));
        let (tokenizer, chat_template) =
            attach_native_chat_renderer_for_model(tokenizer, chat_template, Some(&model_path));
        let thinking_markers =
            tokenizer.infer_thinking_markers_with_template(Some(chat_template.template_source()));
        Self {
            model_provider,
            config: Arc::new(config),
            startup_live,
            current_live,
            settings_update_lock: Arc::new(std::sync::Mutex::new(())),
            chat_template: Arc::new(chat_template),
            thinking_markers: Arc::new(thinking_markers),
            tokenizer,
            model_path,
            effective_context_size,
            media_support: ModelMediaSupport::default(),
            denoising_previews,
            video_dir_allowlist: Arc::new(Vec::new()),
            batch_metrics,
            batch_observability: Arc::new(BatchObservability::new()),
            metrics: Arc::new(Metrics::new()),
            pp_observability: Arc::new(PipelineObservability::new()),
            pp_tracer: None,
            prompt_cache: None,
            reasoning_echo: Arc::new(super::reasoning_echo::ReasoningEchoStore::from_env()),
            responses_store: None,
            conversation_store: None,
            mcp: None,
            audio_model: None,
            embedding_model: None,
            image_model: None,
            music_model: None,
            rerank_model: None,
            decision_model: None,
            realtime_engine: None,
            stream_sessions: Arc::new(super::stream_session::StreamSessionManager::new()),
            completion_controls: Arc::new(
                super::completion_control::CompletionControlRegistry::new(),
            ),
            slots,
            slots_debug,
            llama_scrape: Arc::new(std::sync::Mutex::new(LlamaScrapeBaseline::default())),
            started_at_unix: crate::server::clock::unix_seconds_now(),
            gcp_dispatch: Arc::new(std::sync::OnceLock::new()),
            #[cfg(feature = "webui")]
            webui_catalog_cache: Arc::new(super::webui::catalog::CatalogProjectionCache::new()),
            #[cfg(feature = "webui")]
            webui_lifecycle: Arc::new(super::router_lifecycle::LifecycleCoordinator::new()),
            #[cfg(feature = "webui")]
            webui_startup: Arc::new(super::ServerStartupConfig::default()),
        }
    }

    /// Create `AppState` with a pre-existing `BatchObservability` instance.
    ///
    /// Use this when the scheduler owns the same `Arc<BatchObservability>`
    /// so that scheduler writes are visible to HTTP handlers.
    pub fn with_observability(
        model_provider: Arc<ModelProvider>,
        config: ServerConfig,
        chat_template: ChatTemplateProcessor,
        tokenizer: MlxcelTokenizer,
        model_path: PathBuf,
        batch_metrics: Arc<BatchMetrics>,
        batch_observability: Arc<BatchObservability>,
    ) -> Self {
        let slots_debug = slots_debug_from_env();
        let slots = build_slot_registry(&config, slots_debug);
        let effective_context_size = resolve_effective_context_size(&config, &model_path);
        let denoising_previews =
            super::nld_serve::supports_previews(&model_path, config.nld_generation_mode.as_deref());
        let mut startup_settings = config.live_settings();
        startup_settings.resolved_token_bias =
            super::model_provider::model_worker::resolve_worker_token_bias(
                startup_settings.lang_bias_config.as_ref(),
                &tokenizer,
                &model_path,
            );
        let startup_live = Arc::new(startup_settings);
        let current_live = Arc::new(RwLock::new(startup_live.clone()));
        let (tokenizer, chat_template) =
            attach_native_chat_renderer_for_model(tokenizer, chat_template, Some(&model_path));
        let thinking_markers =
            tokenizer.infer_thinking_markers_with_template(Some(chat_template.template_source()));
        Self {
            model_provider,
            config: Arc::new(config),
            startup_live,
            current_live,
            settings_update_lock: Arc::new(std::sync::Mutex::new(())),
            chat_template: Arc::new(chat_template),
            thinking_markers: Arc::new(thinking_markers),
            tokenizer,
            model_path,
            effective_context_size,
            media_support: ModelMediaSupport::default(),
            denoising_previews,
            video_dir_allowlist: Arc::new(Vec::new()),
            batch_metrics,
            batch_observability,
            metrics: Arc::new(Metrics::new()),
            pp_observability: Arc::new(PipelineObservability::new()),
            pp_tracer: None,
            prompt_cache: None,
            reasoning_echo: Arc::new(super::reasoning_echo::ReasoningEchoStore::from_env()),
            responses_store: None,
            conversation_store: None,
            mcp: None,
            audio_model: None,
            embedding_model: None,
            image_model: None,
            music_model: None,
            rerank_model: None,
            decision_model: None,
            realtime_engine: None,
            stream_sessions: Arc::new(super::stream_session::StreamSessionManager::new()),
            completion_controls: Arc::new(
                super::completion_control::CompletionControlRegistry::new(),
            ),
            slots,
            slots_debug,
            llama_scrape: Arc::new(std::sync::Mutex::new(LlamaScrapeBaseline::default())),
            started_at_unix: crate::server::clock::unix_seconds_now(),
            gcp_dispatch: Arc::new(std::sync::OnceLock::new()),
            #[cfg(feature = "webui")]
            webui_catalog_cache: Arc::new(super::webui::catalog::CatalogProjectionCache::new()),
            #[cfg(feature = "webui")]
            webui_lifecycle: Arc::new(super::router_lifecycle::LifecycleCoordinator::new()),
            #[cfg(feature = "webui")]
            webui_startup: Arc::new(super::ServerStartupConfig::default()),
        }
    }

    /// Override the static media-support flags resolved at startup. Used by
    /// the startup pipeline to record whether the loaded model supports
    /// `video_url` content blocks.
    #[must_use]
    pub fn with_media_support(mut self, support: ModelMediaSupport) -> Self {
        self.media_support = support;
        self
    }

    /// Install the video directory allowlist the startup pipeline resolved
    /// from `MLXCEL_VIDEO_DIR_ALLOWLIST` (issue #1766).
    #[must_use]
    pub(crate) fn with_video_dir_allowlist(mut self, allowlist: Arc<Vec<PathBuf>>) -> Self {
        self.video_dir_allowlist = allowlist;
        self
    }

    /// Attach the startup configuration snapshot exposed by WebUI bootstrap.
    #[cfg(feature = "webui")]
    #[must_use]
    pub(crate) fn with_webui_startup(mut self, startup: Arc<super::ServerStartupConfig>) -> Self {
        self.webui_startup = startup;
        self
    }

    /// Attach the shared prompt-prefix cache store. Pass `None` when the
    /// feature is disabled so downstream consumers can branch on
    /// `prompt_cache.is_some()`.
    #[must_use]
    pub fn with_prompt_cache(mut self, store: Option<Arc<PromptCacheStore>>) -> Self {
        self.prompt_cache = store;
        self
    }

    /// Attach the Responses-API in-memory response store.
    /// Pass `None` to disable response persistence (and reject any request
    /// that depends on it: `GET /v1/responses/:id`, `previous_response_id`).
    #[must_use]
    pub fn with_responses_store(mut self, store: Option<Arc<ResponsesStore>>) -> Self {
        self.responses_store = store;
        self
    }

    /// Attach the MCP runtime of the server-side tool loop (issue #1457).
    /// `None` keeps the loop off.
    #[must_use]
    pub fn with_mcp(mut self, mcp: Option<Arc<super::mcp::McpRuntime>>) -> Self {
        self.mcp = mcp;
        self
    }

    /// Attach the Responses-API conversation store. Pass
    /// `None` to disable; requests referencing `conversation` will still
    /// be accepted but will not be replayed against the missing transcript.
    #[must_use]
    pub fn with_conversation_store(mut self, store: Option<Arc<ConversationStore>>) -> Self {
        self.conversation_store = store;
        self
    }

    /// Override the default no-op pipeline observability aggregator. Used
    /// by the startup pipeline when the coordinator holds a shared `Arc`
    /// so that scheduler writes are visible to HTTP handlers.
    #[must_use]
    pub fn with_pp_observability(mut self, pp: Arc<PipelineObservability>) -> Self {
        self.pp_observability = pp;
        self
    }

    /// Attach a chrome-tracing writer. Used by `--debug-pp-trace`.
    #[must_use]
    pub fn with_pp_tracer(mut self, tracer: Option<Arc<PpTracer>>) -> Self {
        self.pp_tracer = tracer;
        self
    }

    /// Attach an audio-model provider serving the `/audio/*` endpoints. Pass
    /// `None` to leave the routes returning a structured `501 Not Implemented`.
    #[must_use]
    pub fn with_audio_model(mut self, provider: Option<Arc<dyn AudioModelProvider>>) -> Self {
        self.audio_model = provider;
        self
    }

    /// Attach an embedding-model provider serving `POST /v1/embeddings`.
    /// Pass `None` to leave the route returning a structured `501`.
    #[must_use]
    pub fn with_embedding_model(
        mut self,
        provider: Option<Arc<dyn EmbeddingModelProvider>>,
    ) -> Self {
        self.embedding_model = provider;
        self
    }

    /// Attach the music model behind `POST /v1/audio/music`.
    #[must_use]
    pub fn with_music_model(mut self, provider: Option<Arc<dyn MusicModelProvider>>) -> Self {
        self.music_model = provider;
        self
    }

    /// Attach an image-model provider serving `POST /v1/images/*`.
    /// Pass `None` to leave the routes returning a structured `501`.
    #[must_use]
    pub fn with_image_model(mut self, provider: Option<Arc<dyn ImageModelProvider>>) -> Self {
        self.image_model = provider;
        self
    }

    /// Attach the realtime VoiceChat engine; mounts `/v1/realtime`.
    #[must_use]
    pub fn with_realtime_engine(
        mut self,
        engine: Option<Arc<super::realtime_engine::RealtimeVoiceChatEngine>>,
    ) -> Self {
        self.realtime_engine = engine;
        self
    }

    /// Attach a reranker provider serving `POST /v1/rerank`.
    /// Pass `None` to leave the route returning a structured `501`.
    #[must_use]
    pub fn with_rerank_model(mut self, provider: Option<Arc<dyn RerankModelProvider>>) -> Self {
        self.rerank_model = provider;
        self
    }

    /// Attach a decision-model provider serving `POST /v1/decisions`.
    /// Pass `None` to leave the route returning a structured `501`.
    #[must_use]
    pub fn with_decision_model(mut self, provider: Option<Arc<dyn DecisionModelProvider>>) -> Self {
        self.decision_model = provider;
        self
    }

    /// Get the display model ID (alias if set, otherwise model provider ID).
    pub fn display_model_id(&self) -> &str {
        self.config
            .model_alias
            .as_deref()
            .unwrap_or_else(|| self.model_provider.model_id())
    }

    /// Clone the settings snapshot for one request without holding the lock
    /// across prompt rendering, dispatch, or streaming.
    #[must_use]
    pub fn live(&self) -> Arc<LiveSettings> {
        self.current_live
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Check whether the server can accept a new request based on queue depth.
    ///
    /// Returns `true` if the current queue depth is below `max_queue_depth`.
    pub fn can_accept_request(&self) -> bool {
        self.batch_metrics.queue_depth() < self.config.max_queue_depth
    }

    /// Whether HTTP request preparation should render a history-boundary
    /// prompt for snapshot reuse or sliding-window block anchoring.
    ///
    /// Before the worker publishes `loaded=true`, the exact capability is not
    /// observable yet. Fail open in that short window so a request queued during
    /// loading cannot miss the first boundary snapshot for a model that needs
    /// it; after readiness, use the worker-published trait results.
    pub fn should_render_history_boundary_snapshot(&self) -> bool {
        !self.model_provider.is_loaded()
            || self.model_provider.supports_snapshot_reuse()
            || self.model_provider.supports_paged_sliding_state()
    }

    /// History-boundary and system-root rendering mode for HTTP chat
    /// preparation.
    pub(crate) fn history_boundary_render(&self) -> super::chat_request::HistoryBoundaryRender {
        use super::chat_request::HistoryBoundaryRender;
        if self.model_provider.supports_paged_sliding_state() {
            HistoryBoundaryRender::SlidingAnchors
        } else if !self.model_provider.is_loaded() || self.model_provider.supports_snapshot_reuse()
        {
            HistoryBoundaryRender::Snapshot
        } else {
            HistoryBoundaryRender::Off
        }
    }

    /// b10621 `--prefill-assistant` / `LLAMA_ARG_PREFILL_ASSISTANT` (#1470).
    ///
    /// Upstream prefills by default: a trailing assistant message is a prefix
    /// the model continues. `--no-prefill-assistant` turns that off and makes
    /// it a completed turn the model answers instead.
    pub fn prefill_assistant(&self) -> bool {
        !self.config.no_prefill_assistant
    }
}

#[cfg(test)]
#[path = "state_tests.rs"]
mod tests;
