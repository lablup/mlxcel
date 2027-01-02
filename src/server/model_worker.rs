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

//! Server-side generation helpers and worker lifecycle for `ModelProvider`.
//!
//! `ModelProvider` owns the public channel API, while this module owns the
//! long-lived worker thread behavior plus the image/VLM preparation helpers.

use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Instant;

use anyhow::{Result, anyhow};
use image::{DynamicImage, ImageError, ImageReader};
use mlxcel_core::generate::LanguageModel;

use crate::LoadedModel;
use crate::SamplingConfig;
use crate::precision_startup::PARTIAL_MODEL;
use crate::server::full_model_drafter_load::load_full_model_drafter;
// The backend-neutral serve contract (#449 M3 Stage 2c). The MLX scheduler and the
// OpenXLA worker are both driven through `BatchEngine::serve`.
use crate::server::batch::BatchEngine;
use crate::server::batch::BatchObservability;
use crate::server::batch::{MtpPolicySnapshot, MtpPolicyUnavailableReason};
use crate::server::media::{ImageInputLimits, current_image_input_limits};
use crate::server::state::BatchMetrics;
use crate::tokenizer::MlxcelTokenizer;
use crate::vision::feature_cache::ModelVisionCaches;
use crate::vision::merge::InputEmbeddings;
use crate::vision::processors::ImageProcessor;
use crate::vlm_runtime::{prepare_vlm_embeddings_with_budget, prepare_vlm_embeddings_with_cache};
use crate::worker_failfast::run_core_thread_or_abort;

use super::{GenerationResult, ModelRequest, StopKind};

/// Configuration for the scheduler, passed from `ModelProvider` to the
/// worker thread.
pub(crate) struct WorkerSchedulerConfig {
    /// b10621 multi-adapter LoRA specification (#1439); when non-empty the
    /// worker loads through `load_model_with_adapter_specs` instead of the
    /// single `adapter_path`.
    pub lora_adapters: Vec<crate::lora::LoraAdapterSpec>,
    /// Runtime (unfused) LoRA serving state (#1439); the worker passes it to
    /// the load (staging the per-layer terms) and to the scheduler (per-batch
    /// scale application).
    pub lora_runtime: Option<Arc<crate::lora::RuntimeLoraSet>>,
    pub max_batch_size: usize,
    pub max_queue_depth: usize,
    pub prefill_chunk_policy: mlxcel_core::prefill_plan::PrefillChunkPolicy,
    /// #1011: explicit `--prefill-grant-interval` value bounding how long a
    /// parked chunked prefill yields to a live decode batch. `None` keeps the
    /// `MLXCEL_PREFILL_GRANT_INTERVAL` override or the shipped default;
    /// `Some(0)` disables the grant (pre-#1011 unbounded parked wait).
    pub prefill_grant_interval: Option<usize>,
    /// #3670: `--max-num-batched-tokens`, the per-step token budget. `None`
    /// keeps the tick alternation.
    pub max_num_batched_tokens: Option<usize>,
    pub enable_preemption: bool,
    pub preemption_policy: crate::server::config::PreemptionPolicy,
    /// Maximum number of requests to batch together for prefill (default: 4).
    pub max_batch_prefill: usize,
    /// #715: explicit `--max-batch-prefill-tokens` value bounding the padded
    /// batched-prefill transient. `None` keeps the env override or the derived
    /// default (`2 * max_batch_prefill * min(prefill_chunk_size, 512)`);
    /// `Some(0)` disables the cap (uncapped); `Some(n)` sets an explicit budget.
    pub max_batch_prefill_tokens: Option<usize>,
    /// Decode-time storage backend for server sequence state.
    pub decode_storage_backend: crate::server::DecodeStorageBackend,
    /// Optional pipeline runtime for in-process or remote coordinator execution.
    pub pipeline_parallel_runtime: Option<crate::server::PipelineParallelRuntimeConfig>,
    /// Tensor-parallel runtime configuration.
    pub tensor_parallel: crate::distributed::ShardConfig,
    /// Maximum number of cached post-projection image features per loaded
    /// VLM. `0` disables caching.
    pub vision_cache_size: usize,
    /// Axis B (B8): optional server-wide language-bias config.
    /// Resolved once on the worker thread into a `TokenBiasMap` after the
    /// tokenizer loads, and attached to the batch scheduler for the rest of
    /// the worker's lifetime.
    pub lang_bias_config: Option<mlxcel_core::lang_analyzer::LangBiasConfig>,
    /// server-wide default thinking-token budget.
    pub reasoning_budget: Option<crate::server::thinking_budget::ThinkingBudget>,
    /// b10621 `--sleep-idle-seconds` (#1440): idle seconds before the worker
    /// frees the model and parks until the next request. Negative disables,
    /// which is upstream's default and its own disabled sentinel.
    pub sleep_idle_seconds: i64,
    /// cross-request prompt-prefix KV cache store.
    ///
    /// `None` when the feature is disabled by
    /// [`crate::server::prompt_cache::PromptCacheConfig::enabled`]. When
    /// `Some`, the worker thread can publish detached caches and lookup /
    /// adopt them on later requests. The store is thread-safe, so the same
    /// `Arc` is also handed to `AppState` for observation-only use.
    ///
    /// Store handle passed to [`BatchScheduler::with_prompt_cache`] so the
    /// scheduler can adopt detached prefixes on cache hits and donate-back
    /// finished sequences.
    pub prompt_cache: Option<Arc<crate::server::prompt_cache::PromptCacheStore>>,
    /// Server-wide KV cache quantization mode.
    ///
    /// Defaults to [`mlxcel_core::cache::KVCacheMode::Fp16`] (bit-exact
    /// baseline). When a Turbo4 variant is configured, the scheduler
    /// applies it to each new sequence's per-layer cache and picks the
    /// Turbo4-aware paged layout.
    pub kv_cache_mode: mlxcel_core::cache::KVCacheMode,
    /// continuous-batching KV quantization configuration.
    ///
    /// When enabled (`bits > 0`), the scheduler resolves per-layer
    /// [`mlxcel_core::cache::KVCacheMode`] values from this config (with
    /// the last layer optionally forced to FP16) and overrides the
    /// nominal [`Self::kv_cache_mode`] for each newly-allocated sequence.
    /// Defaults to a disabled config so existing deployments stay
    /// bit-exact.
    pub batch_kv_quant: mlxcel_core::cache::BatchKvQuantConfig,
    /// maximum KV cache size for plain (non-sliding) caches.
    ///
    /// When `Some(N)`, the batch scheduler caps each per-sequence plain
    /// `KVCache` to `N` tokens by trimming the oldest entries once
    /// `offset > N`. Sliding-window models keep their model-specific
    /// window and bypass this cap. `None` (the default) preserves the
    /// legacy unbounded behaviour.
    pub max_kv_size: Option<usize>,
    /// Whether unified shared-budget context is active.
    pub kv_unified: bool,
    /// Original configured context budget before split-mode lowering.
    pub context_size_total: usize,
    /// Operator-supplied `--max-kv-size` before startup clamped it to the
    /// effective per-slot window.
    pub explicit_max_kv_size: Option<usize>,
    /// context-retention policy at the KV bound (#1472, b10621
    /// `--context-shift` / `--keep`). Default: shifting disabled, which makes
    /// the bound a hard stop rather than a silent trim.
    pub context_retention: crate::server::batch::ContextRetentionPolicy,
    /// Opt-in full-size sliding-window KV retention (`--swa-full`, issue
    /// #3257). Default `false`.
    pub swa_full: bool,
    /// paged KV pool block-budget directive (epic #116 #122 b3,
    /// `--kv-cache-budget`).
    ///
    /// `None` (the default) keeps the paged pool unbounded — the
    /// behaviour-preserving path. `Some(Bytes/Auto)` is resolved to a concrete
    /// block count on this worker thread (where `model_path` + the loaded
    /// model's geometry are both available) via
    /// [`crate::memory_estimate::resolve_paged_block_budget`] and installed on
    /// the scheduler's pool through
    /// [`crate::server::batch::BatchScheduler::with_paged_block_budget`].
    pub kv_cache_budget: Option<crate::memory_estimate::PagedBudgetDirective>,
    /// paged KV admission watermark (issue #2088, `--kv-admission-watermark`):
    /// the fraction of the block budget a prefill admission keeps free while
    /// rows decode. Installed through
    /// [`crate::server::batch::BatchScheduler::with_paged_admission_watermark`].
    pub kv_admission_watermark: f64,
    /// experimental VLM prompt-prefix cache toggle (#124 step c,
    /// `--enable-vlm-prefix-cache`).
    ///
    /// `false` (the default) preserves the legacy cold-prefill behavior for
    /// every multimodal request. When `true`, the scheduler permits VLM
    /// (image/audio) chat requests to adopt and donate KV prefixes for
    /// multi-turn same-image conversations. Text-only and non-VLM requests are
    /// unaffected either way.
    pub enable_vlm_prefix_cache: bool,
    /// disaggregated serving role for paged KV serving (#126 B2), derived from
    /// `--node-role`.
    ///
    /// [`ServingMode::Hybrid`](crate::distributed::disaggregated::ServingMode::Hybrid)
    /// (the default) is the single-node path: the worker runs the standard
    /// scheduler loop, byte-identical to a server with no distributed flags.
    /// `PrefillOnly` / `DecodeOnly` select a disaggregated serving role. The
    /// worker carries the mode so a serving-role coordinator
    /// ([`crate::distributed::disaggregated::ServingCoordinator`]) can drive the
    /// scheduler over the B1 handoff hooks in a later step (B2b); until then
    /// every mode runs the standard loop.
    pub serving_mode: crate::distributed::disaggregated::ServingMode,
    /// disaggregated serving-role network addresses (#126 B3b2a).
    ///
    /// `serving_bind` is this node's own role-transport listener; `decode_peers`
    /// holds the decode node a prefill worker hands KV off to (the first entry).
    /// Empty / `None` on a `Hybrid` node, where the worker runs the standard
    /// scheduler loop. (`--prefill-peers` is consumed by the future dedicated
    /// router via `ServerConfig`, not by the worker, so it is not threaded here.)
    pub decode_peers: Vec<std::net::SocketAddr>,
    pub serving_bind: Option<std::net::SocketAddr>,
    /// Cluster authentication for the role transport (#2655). Startup resolves
    /// it before the worker starts and fails closed, so a `PrefillOnly` or
    /// `DecodeOnly` worker always has `Some`; the worker refuses to bind an
    /// unauthenticated role transport if it ever sees `None`.
    pub cluster_auth: Option<Arc<crate::distributed::ClusterAuth>>,
    /// resolved speculative-decoding dispatch shape.
    ///
    /// Constructed once at worker construction (or
    /// [`crate::server::SpeculativeDispatch::Disabled`] when the operator
    /// did not pass `--draft-model`). The scheduler logs the summary at
    /// startup and consumes the variant per request to decide whether to
    /// run classic decode (the default and only currently-wired path
    /// inside the scheduler) or one of the kind-specific speculative
    /// round loops (MTP / DFlash) once the round-loop dispatch hook lands
    /// in [`crate::server::batch::BatchScheduler`]. For
    /// [`crate::server::SpeculativeDispatch::Disabled`] the hot path
    /// short-circuits in [`BatchScheduler::decode_single_step`] with no
    /// overhead.
    pub speculative_dispatch: crate::server::SpeculativeDispatch,
    /// serve-level `--max-denoising-steps` override (diffusion models only).
    ///
    /// `None` (the default) keeps the checkpoint's `generation_config` step
    /// cap. Only the DiffusionGemma worker loop reads it; autoregressive
    /// models ignore it.
    pub max_denoising_steps: Option<usize>,
    /// Number of denoising steps between streamed diffusion progress updates.
    pub diffusing_interval: usize,
    /// serve-level `--diffusion-sampler` selection (diffusion models only).
    ///
    /// `"entropy-bound"` (default) or `"confidence-threshold"`; parsed once on
    /// the worker thread. Ignored by non-diffusion models.
    pub diffusion_sampler: String,
    /// serve-level `--diffusion-threshold` for the confidence-threshold
    /// sampler (diffusion models only), `None` when the flag was not given.
    /// DiffusionGemma then uses 0.9; Nemotron-Labs-Diffusion its checkpoint's
    /// `default_diffusion_threshold`. Ignored by non-diffusion models.
    pub diffusion_threshold: Option<f32>,
    /// serve-level `--generation-mode` (Nemotron-Labs-Diffusion only). `None`
    /// takes the checkpoint's `default_generation_mode`; `ar` keeps the
    /// batched scheduler, the other modes serve on the single-stream loop.
    pub nld_generation_mode: Option<String>,
    /// serve-level block-diffusion sampler flags of Nemotron-Labs-Diffusion.
    pub nld_diffusion: crate::server::nld_serve::NldServeOptions,
}

pub(crate) fn resolve_worker_effective_max_kv_size(
    startup_max_kv_size: Option<usize>,
    context_size_total: usize,
    explicit_max_kv_size: Option<usize>,
    configured_max_batch_size: usize,
    effective_max_batch_size: usize,
    kv_unified: bool,
) -> Option<usize> {
    if kv_unified
        || effective_max_batch_size != 1
        || configured_max_batch_size <= 1
        || context_size_total == 0
    {
        return startup_max_kv_size;
    }

    Some(match explicit_max_kv_size {
        Some(max_kv_size) => max_kv_size.min(context_size_total),
        None => context_size_total,
    })
}

// The scheduler is rebuilt on every idle wake, but the checkpoint is
// fixed for this worker. Cache even a missing context window, without
// reading the config at all when no budget check is needed.
fn check_worker_budget(
    window: &std::cell::OnceCell<Option<usize>>,
    read_window: impl FnOnce() -> Option<usize>,
    warned: &AtomicBool,
    budget: Option<usize>,
    ctx_size: usize,
    parallel: usize,
) {
    if ctx_size == 0 && budget.is_some() && !warned.load(Ordering::Relaxed) {
        warn_budget_above_model_context_once(
            warned,
            budget,
            ctx_size,
            *window.get_or_init(read_window),
            parallel,
        );
    }
}

fn warn_budget_above_model_context_once(
    warned: &AtomicBool,
    budget: Option<usize>,
    ctx_size: usize,
    model_ctx: Option<usize>,
    parallel: usize,
) -> bool {
    if ctx_size == 0
        && let (Some(budget), Some(model_ctx)) = (budget, model_ctx)
        && budget > model_ctx.saturating_mul(parallel)
        && !warned.swap(true, Ordering::Relaxed)
    {
        tracing::warn!(
            "warning: --max-num-batched-tokens {budget} exceeds the model context window \
             ({model_ctx}) times --parallel ({parallel})"
        );
        return true;
    }
    false
}

fn log_precision_notice(notice: &crate::precision_startup::PrecisionNotice) {
    use crate::precision_startup::PrecisionNotice;
    match notice {
        PrecisionNotice::Applied(_) => tracing::info!("{notice}"),
        PrecisionNotice::NotApplied(_) => tracing::warn!("{notice}"),
    }
}

/// The adapters a load fuses into the weights, in load order: the single
/// `adapter_path`, or the specifications that are applied.
pub(crate) fn fused_adapters(
    adapter_path: Option<&std::path::Path>,
    specs: &[crate::lora::LoraAdapterSpec],
) -> Vec<mlxcel_core::autotune::precision::AdapterFiles> {
    use mlxcel_core::autotune::precision::AdapterFiles;
    match adapter_path {
        Some(path) => vec![AdapterFiles {
            path: path.to_path_buf(),
            scale: 1.0,
        }],
        None => specs
            .iter()
            .filter(|spec| spec.apply)
            .map(|spec| AdapterFiles {
                path: spec.path.clone(),
                scale: spec.scale,
            })
            .collect(),
    }
}

/// What the batched worker tells the precision lookup about itself (#4593).
fn precision_start<'a>(
    model_path: &'a std::path::Path,
    adapter_path: Option<&std::path::Path>,
    config: &WorkerSchedulerConfig,
) -> crate::precision_startup::PrecisionStart<'a> {
    crate::precision_startup::PrecisionStart {
        model_dir: model_path,
        adapters: fused_adapters(adapter_path, &config.lora_adapters),
        kv: mlxcel_core::autotune::precision::KvStorage::resolve(
            config.kv_cache_mode,
            &config.batch_kv_quant,
        ),
        blocker: precision_blocker(
            config.pipeline_parallel_runtime.is_some()
                || config.tensor_parallel.tp_size > 1
                || config.serving_mode != crate::distributed::disaggregated::ServingMode::Hybrid,
            config.lora_runtime.is_some(),
            &config.speculative_dispatch,
        ),
    }
}

/// Why this server cannot follow a precision entry all the time, if so.
/// `partial`: it holds only a part of the model. `runtime_lora`: a request can
/// change adapter scales, and with them what the entry was measured on.
fn precision_blocker(
    partial: bool,
    runtime_lora: bool,
    dispatch: &super::super::speculative_dispatch::SpeculativeDispatch,
) -> Option<&'static str> {
    use super::super::speculative_dispatch::SpeculativeDispatch;
    if partial {
        return Some(PARTIAL_MODEL);
    }
    if runtime_lora {
        return Some(
            "a request may change the adapters or their scales (--lora-fuse fixes them at load)",
        );
    }
    match dispatch {
        SpeculativeDispatch::Disabled | SpeculativeDispatch::PromptLookup { .. } => None,
        SpeculativeDispatch::Mtp { .. }
        | SpeculativeDispatch::DFlash { .. }
        | SpeculativeDispatch::FullModel { .. } => Some(crate::precision_startup::DRAFT_MODEL),
    }
}

/// Why the loaded model cannot keep the selection it was loaded under.
fn precision_unsuited(model: &LoadedModel, config: &WorkerSchedulerConfig) -> Option<String> {
    if fp8_kv_declined(
        config.kv_cache_mode,
        config.batch_kv_quant.is_enabled(),
        kv_in_pool(model, config.decode_storage_backend),
    ) {
        return Some("it was measured with fp8 KV and this model stores fp16 here".to_string());
    }
    crate::precision_startup::own_loop_reason(model, config.nld_generation_mode.as_deref())
}

/// Whether a start looked its entry up with fp8 KV and `decide_paged_fp8` will
/// not give it that. With batch quantization the lookup did not name fp8.
fn fp8_kv_declined(
    mode: mlxcel_core::cache::KVCacheMode,
    batch_kv_quant: bool,
    in_pool: bool,
) -> bool {
    mode.is_paged_fp8() && !batch_kv_quant && !in_pool
}

/// Whether the model's KV lives in the scheduler's paged pool, the only
/// storage that can hold fp8 (#3666).
fn kv_in_pool(model: &LoadedModel, storage: crate::server::DecodeStorageBackend) -> bool {
    use mlxcel_core::cache::SequenceStateBackend;
    model.supports_paged_sliding_state()
        || (model.sequence_state_layout().backend == SequenceStateBackend::DenseKvCache
            && storage != crate::server::DecodeStorageBackend::Dense)
}

pub(crate) fn spawn_model_worker_with_batch_config(
    model_path: PathBuf,
    adapter_path: Option<PathBuf>,
    request_rx: mpsc::Receiver<ModelRequest>,
    loaded: Arc<AtomicBool>,
    snapshot_reuse_capable: Arc<AtomicBool>,
    paged_sliding_capable: Arc<AtomicBool>,
    chat_unavailable: Arc<AtomicBool>,
    worker_model_id: String,
    sched_config: WorkerSchedulerConfig,
    batch_metrics: Arc<BatchMetrics>,
    batch_observability: Arc<BatchObservability>,
    single_stream_queue_admission: Arc<AtomicBool>,
    // b10621 `--sleep-idle-seconds` state (#1440): set while the model is freed
    // and the worker is parked on the request channel. `GET /props` reports it
    // as `is_sleeping`, and the cached-response routes read it to choose
    // between the live answer and their snapshot.
    sleeping: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        // Re-impose fail-fast on this core generation thread under release
        // `panic = "unwind"` (issue #375): an uncaught panic in the load,
        // scheduler, diffusion, or disaggregated-role path aborts the process
        // for a supervised restart instead of silently unwinding and leaving
        // the server unable to generate. The audio worker and pipeline stage
        // boundaries keep their own `catch_unwind` and are not wrapped.
        run_core_thread_or_abort("model-worker", move || {
            let _paged_trace = mlxcel_core::cache::PagedDecodeTrace::server();
            // b10621 `--sleep-idle-seconds` (#1440): one pass of this loop is
            // "load the model, serve until idle". With the flag disabled the
            // loop runs exactly once and the body is what it always was; with
            // it set, an expired idle window returns from `serve()`, the
            // scheduler is dropped (which frees the weights) and the worker
            // parks on the same channel until a request arrives, then loads
            // again. Upstream does the same thing with `destroy()` and
            // `load_model()` around its own task queue.
            let mut request_rx = request_rx;
            let mut pending_request: Option<ModelRequest> = None;
            // The CUDA startup memory plan (issue #3664) runs once per worker:
            // an idle-sleep wake reuses it, because the allocator limit it
            // installed would otherwise skew a second plan's free-memory read.
            let mut startup_memory_plan: Option<Option<crate::server::memory_plan::MemoryPlan>> =
                None;
            // The external prefix tier (issue #3699) is opened once per
            // worker: a scheduler rebuilt on an idle-sleep wake reuses its I/O
            // thread, staging budget and request-generation counter.
            let mut external_prefix_runtime: Option<(
                Arc<crate::server::batch::scheduler::external_prefix::ExternalPrefixRuntime>,
                Option<String>,
            )> = None;
            // One per worker (that is, per model): the scheduler rebuilt on
            // every wake shares it, so the context-shift fallback warning is
            // logged once per model, not once per process (issue #2783).
            let context_shift_fallback_warned =
                std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let budget_inactive_warned = Arc::new(AtomicBool::new(false));
            let budget_above_model_context_warned = AtomicBool::new(false);
            let model_context_window = std::cell::OnceCell::new();
            let swa_full_no_effect_warned =
                std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let swa_full_model_type = std::fs::read_to_string(model_path.join("config.json"))
                .ok()
                .and_then(|raw| {
                    let sanitized = crate::models::sanitize_config_json(&raw);
                    serde_json::from_str::<serde_json::Value>(&sanitized).ok()
                })
                .and_then(|cfg| crate::execution::config_fields::kv_decoder_model_type(&cfg));
            loop {
                tracing::info!("Model worker thread starting, loading model...");

                let load_start = Instant::now();
                // Route model loading through the compute-backend seam (issue
                // #338). Under default features this folds to the MLX backend with
                // no runtime dispatch. The pipeline-parallel branch below is its
                // own distributed loader and does not go through the seam.
                let backend = crate::backend::select_backend();
                let load_model = || {
                    if let Some(ref pipeline_runtime) = sched_config.pipeline_parallel_runtime {
                        match pipeline_runtime {
                crate::server::PipelineParallelRuntimeConfig::InProcess {
                    layers,
                    micro_batch_size,
                } => {
                    crate::distributed::pipeline::PipelineServerModel::load_in_process_with_adapter(
                        &model_path,
                        Some(layers.as_str()),
                        *micro_batch_size,
                        adapter_path.as_deref(),
                    )
                }
                crate::server::PipelineParallelRuntimeConfig::RemoteCoordinator(config) => {
                    crate::distributed::pipeline::PipelineServerModel::load_remote(
                        &model_path,
                        config.clone(),
                    )
                }
            }
            .and_then(|model| {
                let tokenizer = crate::tokenizer::load_tokenizer(&model_path)?;
                Ok((crate::LoadedModel::PipelineLlama(model), tokenizer))
            })
                    } else if sched_config.tensor_parallel.tp_size > 1 {
                        backend.load_model_with_tensor_parallel(
                            &model_path,
                            adapter_path.as_deref(),
                            &sched_config.tensor_parallel,
                        )
                    } else if let Some(adapter) = adapter_path.as_ref() {
                        // A single unscaled adapter fused at load keeps the
                        // pre-#1439 channel even though it now also appears in
                        // `lora_adapters`, which exists so the inventory route can
                        // report it (#1439).
                        tracing::info!("Loading LoRA adapter from {:?}", adapter);
                        backend.load_model_with_adapter(&model_path, adapter)
                    } else if !sched_config.lora_adapters.is_empty() {
                        tracing::info!(
                            "Loading {} LoRA adapter(s) from --lora/--lora-scaled",
                            sched_config.lora_adapters.len()
                        );
                        backend.load_model_with_adapter_specs(
                            &model_path,
                            &sched_config.lora_adapters,
                            sched_config.lora_runtime.as_deref(),
                        )
                    } else {
                        backend.load_model(&model_path)
                    }
                };
                // Issue #4593: a measured precision entry is in force on this
                // thread from before the weights load until this pass of the
                // loop ends. An idle-sleep wake loads the checkpoint again, so
                // it looks again.
                let (precision, result) = crate::precision_startup::load_with_precision(
                    &precision_start(&model_path, adapter_path.as_deref(), &sched_config),
                    log_precision_notice,
                    load_model,
                    |(model, _)| precision_unsuited(model, &sched_config),
                );
                let precision_key = precision.cache_key();

                let (model, tokenizer) = match result {
                    Ok((model, tokenizer)) => {
                        let load_elapsed = load_start.elapsed();
                        // Issue #55: log MLX-allocator resident memory after a
                        // successful weight load so operators see the actual
                        // working set the model occupies (not just the tensor
                        // sum). Useful for capacity planning and for the future
                        // preflight (#56) which will compare this against
                        // `MLXCEL_MEMORY_LIMIT` to fail fast.
                        let snap = mlxcel_core::memory::snapshot();
                        tracing::info!(
                            worker_model_id = %worker_model_id,
                            load_seconds = load_elapsed.as_secs_f64(),
                            active_bytes = snap.active_bytes,
                            peak_bytes = snap.peak_bytes,
                            cache_bytes = snap.cache_bytes,
                            limit_bytes = snap.limit_bytes,
                            host_shadow_bytes = snap.host_shadow_bytes,
                            "Model {worker_model_id} loaded in {:.3}s (resident after load: {:.2} GB)",
                            load_elapsed.as_secs_f64(),
                            snap.active_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        );
                        // Issue #2883: `None` off macOS.
                        if let Some(footprint) = mlxcel_core::host_memory::process_footprint() {
                            tracing::info!(
                                worker_model_id = %worker_model_id,
                                phys_footprint_bytes = footprint.phys_footprint_bytes,
                                compressed_bytes = footprint.compressed_bytes,
                                "Process footprint after load: {:.2} GB ({:.2} GB compressed)",
                                footprint.phys_footprint_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                                footprint.compressed_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                            );
                        }
                        // A `--rope-scaling` / `--rope-scale` / `--rope-freq-base`
                        // request that reached no RoPE code path is fatal to
                        // serving, not a warning: the server would answer every
                        // request with the checkpoint's own rotation, fluently, and
                        // nothing downstream would ever say otherwise (#1450).
                        if let Err(message) =
                            crate::models::rope_overrides::verify_applied(&worker_model_id)
                        {
                            chat_unavailable.store(true, Ordering::Release);
                            tracing::error!("{message}");
                            return;
                        }
                        // Same rule for a b10621 `--image-min-tokens` /
                        // `--image-max-tokens` budget that reached no image
                        // preprocessing path: the server would encode at the
                        // checkpoint's own resolution while the operator believed
                        // the budget applied (#1451).
                        if let Err(message) =
                            crate::vision::image_token_overrides::verify_applied(&worker_model_id)
                        {
                            chat_unavailable.store(true, Ordering::Release);
                            tracing::error!("{message}");
                            return;
                        }
                        snapshot_reuse_capable
                            .store(model.supports_snapshot_reuse(), Ordering::Release);
                        paged_sliding_capable
                            .store(model.supports_paged_sliding_state(), Ordering::Release);
                        (model, tokenizer)
                    }
                    Err(err) => {
                        chat_unavailable.store(true, Ordering::Release);
                        tracing::error!("Failed to load model: {err}");
                        return;
                    }
                };

                let config_eos = crate::read_eos_token_ids(&model_path);
                if !config_eos.is_empty() {
                    tracing::info!("EOS tokens from config: {:?}", config_eos);
                }

                // A full-model drafter (#2757) is an ordinary checkpoint and
                // loads through the same loader as the target, here on the
                // worker thread so its arrays share the target's stream.
                let full_model_drafter = match load_full_model_drafter(
                    &sched_config.speculative_dispatch,
                    &model,
                    |path| {
                        backend
                            .load_model(path)
                            .map(|(drafter, _tokenizer)| drafter)
                    },
                ) {
                    Ok(drafter) => drafter,
                    Err(message) => {
                        chat_unavailable.store(true, Ordering::Release);
                        tracing::error!("{message}");
                        return;
                    }
                };
                // `/health` turns ready only once the drafter is up too, so a
                // refused or failed drafter never reads as a healthy server.
                loaded.store(true, Ordering::Release);

                // DiffusionGemma (issue #217 phase 3): block-diffusion models are
                // model-owned single-stream generators (`supports_batching() == false`)
                // and cannot join the BatchScheduler. Serve them on a dedicated
                // batch-1 loop off the same request channel and return; all the
                // scheduler-specific setup below is skipped.
                let model = match model {
                    LoadedModel::DiffusionGemma(diffusion) => {
                        single_stream_queue_admission.store(true, Ordering::Release);
                        let sampler = crate::server::diffusion_worker::parse_diffusion_sampler(
                            &sched_config.diffusion_sampler,
                        )
                        .unwrap_or_else(|err| {
                            tracing::warn!("{err}; defaulting to entropy-bound");
                            crate::models::diffusion_gemma::DiffusionSamplerKind::EntropyBound
                        });
                        let defaults =
                            crate::server::diffusion_worker::DiffusionServeDefaults::from_flags(
                                sampler,
                                sched_config.diffusion_threshold,
                                sched_config.max_denoising_steps,
                                sched_config.diffusing_interval,
                            );
                        crate::server::diffusion_worker::run_diffusion_worker_loop(
                            &diffusion,
                            &tokenizer,
                            &model_path,
                            request_rx,
                            defaults,
                            &config_eos,
                        );
                        return;
                    }
                    // LLaDA-2 MoE (issue #546): masked-diffusion block generator,
                    // served on the shared single-stream diffusion worker loop. The
                    // serve-level `--max-denoising-steps` flag maps to the LLaDA-2
                    // per-block step count.
                    LoadedModel::Llada2Moe(llada2) => {
                        single_stream_queue_admission.store(true, Ordering::Release);
                        crate::server::diffusion_worker::run_llada2_worker_loop(
                            &llada2,
                            &tokenizer,
                            request_rx,
                            sched_config.max_denoising_steps,
                            &config_eos,
                        );
                        return;
                    }
                    // Nemotron-Labs-Diffusion (#3792): `ar`, the published
                    // checkpoints' default, falls through to the batched
                    // scheduler below. Block diffusion and self-speculative
                    // decoding are model-owned loops, served one request at
                    // a time. The mode is fixed here for the whole server.
                    LoadedModel::NemotronLabsDiffusion(nld)
                        if nld_serve_mode(&nld, sched_config.nld_generation_mode.as_deref())
                            != crate::models::nemotron_labs_diffusion::NldGenerationMode::Ar =>
                    {
                        single_stream_queue_admission.store(true, Ordering::Release);
                        let mode =
                            nld_serve_mode(&nld, sched_config.nld_generation_mode.as_deref());
                        let settings =
                            crate::server::diffusion_worker::NldServeSettings::from_options(
                                &sched_config.nld_diffusion,
                            )
                            .unwrap_or_else(|err| {
                                tracing::warn!("{err}; using the checkpoint's diffusion sampler");
                                crate::server::diffusion_worker::NldServeSettings::default()
                            });
                        let defaults =
                            crate::server::diffusion_worker::DiffusionServeDefaults::from_flags(
                                crate::models::diffusion_gemma::DiffusionSamplerKind::EntropyBound,
                                sched_config.diffusion_threshold,
                                sched_config.max_denoising_steps,
                                sched_config.diffusing_interval,
                            );
                        if let Err(err) =
                            crate::server::diffusion_worker::validate_nld_worker_startup(&nld, mode)
                        {
                            tracing::error!(
                                target: "mlxcel::worker",
                                "Nemotron-Labs-Diffusion worker cannot start: {err}"
                            );
                            std::process::exit(1);
                        }
                        crate::server::diffusion_worker::run_nld_worker_loop(
                            &nld,
                            &tokenizer,
                            request_rx,
                            mode,
                            defaults,
                            settings,
                            &config_eos,
                        );
                        return;
                    }
                    // MIR (#4601): a DeepSeek-V4 checkpoint that also decodes by
                    // block diffusion and self-speculation. Without
                    // `--generation-mode` it falls through to the batched
                    // scheduler like every other DeepSeek-V4.
                    LoadedModel::DeepSeekV4(mir)
                        if mir.is_mir()
                            && mir_serve_mode(sched_config.nld_generation_mode.as_deref())
                                != crate::models::nemotron_labs_diffusion::NldGenerationMode::Ar =>
                    {
                        single_stream_queue_admission.store(true, Ordering::Release);
                        let defaults =
                            crate::server::diffusion_worker::DiffusionServeDefaults::from_flags(
                                crate::models::diffusion_gemma::DiffusionSamplerKind::EntropyBound,
                                sched_config.diffusion_threshold,
                                sched_config.max_denoising_steps,
                                sched_config.diffusing_interval,
                            );
                        // One request at a time has the whole context, as when
                        // the scheduler clamps its width to 1 below.
                        let context = resolve_worker_effective_max_kv_size(
                            sched_config.max_kv_size,
                            sched_config.context_size_total,
                            sched_config.explicit_max_kv_size,
                            sched_config.max_batch_size,
                            1,
                            sched_config.kv_unified,
                        );
                        if sched_config.max_batch_size > 1
                            && !sched_config.kv_unified
                            && sched_config.context_size_total > 0
                        {
                            batch_metrics.publish_runtime_context_geometry(
                                sched_config.context_size_total,
                                context,
                            );
                        }
                        crate::server::diffusion_worker::run_mir_worker_loop(
                            &mir,
                            &tokenizer,
                            request_rx,
                            mir_serve_mode(sched_config.nld_generation_mode.as_deref()),
                            defaults,
                            sched_config.nld_diffusion.mir,
                            context,
                            &config_eos,
                        );
                        return;
                    }
                    // Florence-2 (issue #1073): encoder-decoder (seq2seq) VLM
                    // whose decode cross-attends to a per-request encoder pass;
                    // it cannot join the BatchScheduler (`supports_batching() ==
                    // false`) and is served on its dedicated batch-1 seq2seq
                    // loop off the same request channel. This branch (and its
                    // legacy-worker twin below) is what guarantees a Florence-2
                    // checkpoint never reaches a decoder-only worker loop.
                    LoadedModel::Florence2VLM(florence2) => {
                        single_stream_queue_admission.store(true, Ordering::Release);
                        crate::server::florence2_worker::run_florence2_worker_loop(
                            &florence2, request_rx,
                        );
                        return;
                    }
                    // Nemotron-Parse (issue #1369): the same seq2seq split as
                    // Florence-2, on its own batch-1 page-parsing loop.
                    LoadedModel::NemotronParseVLM(parse_model) => {
                        single_stream_queue_admission.store(true, Ordering::Release);
                        crate::server::nemotron_parse_worker::run_nemotron_parse_worker_loop(
                            &parse_model,
                            request_rx,
                        );
                        return;
                    }
                    other => other,
                };

                // Axis B (B8): resolve the server-wide LangBiasConfig once,
                // after the tokenizer is available. Empty bias set or an HF-less
                // tokenizer yields an empty map — bit-exact baseline preserved.
                let token_bias = resolve_worker_token_bias(
                    sched_config.lang_bias_config.as_ref(),
                    &tokenizer,
                    &model_path,
                );

                // B9 — emit structured debug trace once at generator construction time
                // (after resolve, before the scheduler is started).
                if let (true, Some(cfg)) = (
                    !token_bias.is_empty(),
                    sched_config.lang_bias_config.as_ref(),
                ) {
                    let langs: Vec<&str> = cfg
                        .bias_set
                        .ordered
                        .iter()
                        .map(|(code, _)| code.as_str())
                        .collect();
                    let languages_str = langs.join(",");
                    let policy_str = if cfg.policy == mlxcel_core::InclusionPolicy::Strict {
                        "strict"
                    } else {
                        "conservative"
                    };
                    // emit byte_fragment_entries only when non-zero so
                    // the existing B9 field shape is preserved for Phase 1 configs.
                    let byte_fragment_entries = token_bias.byte_fragment_len();
                    if byte_fragment_entries > 0 {
                        tracing::debug!(
                            entries = token_bias.len(),
                            byte_fragment_entries,
                            languages = %languages_str,
                            policy = %policy_str,
                            "lang_bias resolved"
                        );
                    } else {
                        tracing::debug!(
                            entries = token_bias.len(),
                            languages = %languages_str,
                            policy = %policy_str,
                            "lang_bias resolved"
                        );
                    }
                }

                let chunk_info = if sched_config.prefill_chunk_policy.alone > 0 {
                    format!(
                        ", prefill_chunk_size={}, prefill_chunk_size_contended={}",
                        sched_config.prefill_chunk_policy.alone,
                        sched_config.prefill_chunk_policy.contended
                    )
                } else {
                    String::new()
                };
                let batch_prefill_info = if sched_config.max_batch_prefill > 1 {
                    format!(", max_batch_prefill={}", sched_config.max_batch_prefill)
                } else {
                    String::new()
                };
                let decode_storage_info = match sched_config.decode_storage_backend {
                    crate::server::DecodeStorageBackend::Auto => {
                        ", decode_storage=auto".to_string()
                    }
                    crate::server::DecodeStorageBackend::Dense => String::new(),
                    crate::server::DecodeStorageBackend::Paged => {
                        ", decode_storage=paged".to_string()
                    }
                };
                let lang_bias_info = if !token_bias.is_empty() {
                    format!(", lang_bias_tokens={}", token_bias.len())
                } else {
                    String::new()
                };
                // log the resolved speculative dispatch once at
                // startup. This makes the operator-visible "which path is
                // active" explicit in the worker log without forcing the
                // scheduler to log per request.
                let spec_info = if !matches!(
                    sched_config.speculative_dispatch,
                    crate::server::SpeculativeDispatch::Disabled
                ) {
                    // What runs, so a gate decline reads as `speculative=off`.
                    let effective = sched_config.speculative_dispatch.gated_for(&model);
                    format!(", {}", effective.summary())
                } else {
                    String::new()
                };

                // Serving-throughput default gate (#628): the `--parallel` /
                // `--max-batch-size` default admits a concurrent decode batch, but
                // SSM / hybrid / mixed-cache families keep recurrent or shared
                // internal state that is not compatible with per-sequence batching.
                // Clamp the effective batch to 1 for those families now that the
                // model is loaded, so the shipped default is safe for every
                // architecture ("4 when supports_batching(), 1 otherwise"). Resolved
                // before the scheduler log so the log reports the effective value.
                let effective_max_batch_size = if model.supports_batching() {
                    sched_config.max_batch_size
                } else {
                    if sched_config.max_batch_size > 1 {
                        tracing::info!(
                            "Model {} does not support batched decode; clamping \
                         max_batch_size {} -> 1 (single-slot sequential serving)",
                            worker_model_id,
                            sched_config.max_batch_size,
                        );
                    }
                    1
                };
                if model.supports_batching() {
                    match model.batched_decode_kind() {
                        mlxcel_core::generate::BatchedDecodeKind::Native => tracing::info!(
                            "Model {} decode path: native batched forward",
                            worker_model_id
                        ),
                        mlxcel_core::generate::BatchedDecodeKind::PerRowFallback => tracing::info!(
                            "Model {} decode path: per-row fallback (aggregate decode throughput will not scale with --parallel)",
                            worker_model_id
                        ),
                    }
                }
                let effective_max_kv_size = resolve_worker_effective_max_kv_size(
                    sched_config.max_kv_size,
                    sched_config.context_size_total,
                    sched_config.explicit_max_kv_size,
                    sched_config.max_batch_size,
                    effective_max_batch_size,
                    sched_config.kv_unified,
                );
                if effective_max_kv_size != sched_config.max_kv_size {
                    tracing::info!(
                        max_kv_size = ?effective_max_kv_size,
                        "Model does not support batched decode; restored the per-request KV cap from the original context budget after clamping max_batch_size to 1"
                    );
                }
                if effective_max_batch_size == 1
                    && sched_config.max_batch_size > 1
                    && !sched_config.kv_unified
                    && sched_config.context_size_total > 0
                {
                    batch_metrics.publish_runtime_context_geometry(
                        sched_config.context_size_total,
                        effective_max_kv_size,
                    );
                    tracing::info!(
                        ctx_size = sched_config.context_size_total,
                        ctx_size_per_slot = sched_config.context_size_total,
                        context_slots = 1,
                        kv_unified = false,
                        configured_max_batch_size = sched_config.max_batch_size,
                        max_kv_size = ?effective_max_kv_size,
                        "resolved post-load context and batch geometry after the model clamped decode width"
                    );
                }

                // The dispatch thread refuses an over-long text prompt before
                // SSE headers against the bound this scheduler enforces (#2877).
                batch_metrics
                    .publish_prompt_admission_bound(model.bounded_context(effective_max_kv_size));

                tracing::info!(
                    "Starting BatchScheduler (max_batch_size={}, \
             max_queue_depth={}{chunk_info}{batch_prefill_info}{decode_storage_info}{lang_bias_info}{spec_info})",
                    effective_max_batch_size,
                    sched_config.max_queue_depth,
                );

                // speculative dispatch is wired end-to-end via
                // the burst path in `BatchScheduler::execute_prefill`. With
                // `max_batch_size > 1` the scheduler assembles an
                // equal-prompt-length window of concurrently-queued speculative
                // requests and drives them through the batched round-loop driver
                // (`MtpBatchedGenerator` / `DFlashBatchedGenerator`) in one tick
                // — true B>1 batched speculative decoding. A
                // speculative request whose prompt length, `max_tokens`, or
                // sampling config does not match the current window head, or
                // that arrives alone, runs on the B=1 arm. For MTP on the
                // Gemma 4 family that arm is tick-cooperative (issue #734):
                // the request is served one speculative round per scheduler
                // tick, alternating with the classic actions, so concurrent
                // classic-decode rows advance between rounds and the
                // head-of-line stall is bounded by about one round (see
                // `server::batch::speculative_slice`;
                // `MLXCEL_MTP_TICK_SLICE=0` restores the legacy
                // run-to-completion burst). The DFlash B=1 arm and every B>1
                // batched arm still run to completion inside one tick and
                // head-of-line-block concurrent rows for their full duration.
                //
                // Variable-length-prompt MTP bursts (different prompt lengths in one
                // B>1 window) are implemented behind the `MLXCEL_ENABLE_MTP_BATCH_RAGGED`
                // opt-in (subordinate to `MLXCEL_ENABLE_MTP_BATCH`): when enabled the
                // MTP adapter left-pads the window to `max_prompt_len` (eligible while
                // `max_prompt_len <= sliding_window`), preserving greedy parity via the
                // left-padding uniform per-row position shift.
                if sched_config.speculative_dispatch.is_kind_specific()
                    && sched_config.max_batch_size > 1
                {
                    tracing::info!(
                        "Speculative decoding active ({}) with max_batch_size={}: \
                 concurrently-queued speculative requests that share a \
                 prompt length, max_tokens, and sampling config are driven \
                 as a single B>1 batched burst. A speculative \
                 request that does not match the current window head, or \
                 that arrives alone, runs on the B=1 arm; MTP B=1 requests \
                 are served tick-cooperatively (one speculative round per \
                 scheduler tick, so concurrent classic-decode rows advance \
                 between rounds; MLXCEL_MTP_TICK_SLICE=0 restores the \
                 legacy run-to-completion burst), while DFlash B=1 and B>1 \
                 batched bursts run to completion inside one tick. \
                 Variable-length-prompt MTP batched bursts are \
                 available behind MLXCEL_ENABLE_MTP_BATCH_RAGGED=1 (with \
                 MLXCEL_ENABLE_MTP_BATCH=1).",
                        sched_config.speculative_dispatch.summary(),
                        sched_config.max_batch_size,
                    );
                }

                // resolve the thinking-token id pair once, after the
                // tokenizer is loaded. For models without `<think>`/`</think>` tokens
                // (non-thinking models) this returns `None` and the scheduler silently
                // ignores any budget parameter (logging once per model load).
                let thinking_ids =
                    crate::server::thinking_budget::resolve_thinking_token_ids(&tokenizer);
                if sched_config.reasoning_budget.is_some() && thinking_ids.is_none() {
                    tracing::warn!(
                        "--reasoning-budget / thinking_budget_tokens requested but this model's \
                 tokenizer has no <think> / </think> tokens; thinking-budget enforcement \
                 is disabled for this session"
                    );
                }

                // resolve the tokenizer's newline token id(s) once, for the
                // XTC (Exclude Top Choices) special-token allowlist. Combined
                // with each request's merged end-of-sequence set at enqueue time
                // (see `BatchScheduler::enqueue_request`).
                let xtc_newline_token_ids = resolve_xtc_newline_token_ids(&tokenizer);

                // #122 b3: resolve the `--kv-cache-budget` directive into a paged
                // block count now (the model's geometry is known) and install it on
                // the scheduler's pool below. A no-op (unbounded) when the flag is
                // unset. Computed before `model` is moved into `with_config`.
                // #3664: per-layer KV geometry (Gemma 4 today); `None` keeps the
                // uniform sizing every other family had before.
                let paged_geometry = model.paged_layer_geometry();
                let paged_block_size = crate::server::batch::scheduler::DEFAULT_PAGED_BLOCK_SIZE;
                // #3666: an FP8 pool stores one byte per element, so every
                // pool-side size (block cost, slabs, retained rows) halves.
                // Layers outside the pool keep f16.
                // Only a sequence whose KV lives in the paged pool stores fp8:
                // a dense `KVCache` family on a paged decode backend, or a
                // paged-sliding family. Model-owned state, scheduler-owned
                // state kept dense (Gemma 4 with `MLXCEL_PAGED_SLIDING=0`)
                // and the dense decode
                // backend stay f16, so they are planned at two bytes and the
                // pool is left native.
                let kv_in_pool = kv_in_pool(&model, sched_config.decode_storage_backend);
                // #3666: decide fp8 once, before the plan, so the halved plan,
                // the block budget and the pool dtype cannot disagree. A
                // disaggregated node (its handoff ships f16 blocks without
                // scales) and `--kv-bits` batch quantization (its int8/Turbo
                // layout is not pool-backed fp16) stay f16. Scales are read for
                // the pool's layer count (a paged-sliding pool is sized by the
                // layer-state kinds) and dropped with a warning when they do
                // not validate.
                let fp8_requested = sched_config.kv_cache_mode.is_paged_fp8();
                let pool_layers = model
                    .layer_state_kinds()
                    .filter(|_| model.supports_paged_sliding_state())
                    .map_or_else(|| model.num_layers(), |kinds| kinds.len());
                let fp8 = crate::cli::kv_fp8::decide_paged_fp8(
                    fp8_requested,
                    kv_in_pool,
                    sched_config.serving_mode
                        != crate::distributed::disaggregated::ServingMode::Hybrid,
                    sched_config.batch_kv_quant.is_enabled(),
                    if fp8_requested {
                        crate::cli::kv_fp8::read_checkpoint_kv_scales(&model_path, pool_layers)
                    } else {
                        None
                    },
                    pool_layers,
                );
                if let Some(warning) = fp8.warning.as_deref() {
                    tracing::warn!("{warning}");
                }
                let pool_one_byte = fp8.apply;
                let scheduler_kv_mode = if fp8_requested && !fp8.apply {
                    mlxcel_core::cache::KVCacheMode::Fp16
                } else {
                    sched_config.kv_cache_mode
                };
                let paged_kv_scales = fp8.scales;
                let retained_rows = match (
                    paged_geometry.as_deref(),
                    sched_config.prompt_cache.as_ref(),
                ) {
                    (Some(geometry), Some(store)) => {
                        crate::memory_estimate::prompt_cache_retained_rows(
                            geometry,
                            paged_block_size,
                            pool_one_byte,
                            store.capacity_bytes() as u64,
                        )
                    }
                    _ => 0,
                };
                // A model that prefills padded cohorts gets SGLang-sized prefill
                // caps unless the operator set them (Gemma 4 sm_100 report,
                // Step 81).
                let (max_batch_prefill, max_batch_prefill_tokens) = {
                    use mlxcel_core::generate::LanguageModel as _;
                    crate::server::batch::prefill_cohort::resolve_prefill_caps(
                        sched_config.max_batch_prefill,
                        sched_config.max_batch_prefill_tokens,
                        crate::server::config::DEFAULT_MAX_BATCH_PREFILL,
                        std::env::var_os("MLXCEL_MAX_BATCH_PREFILL_TOKENS").is_some(),
                        std::env::var("MLXCEL_PREFILL_COHORT_CAPS").ok().as_deref(),
                        model.supports_batched_prefill() && model.supports_padded_cohort_prefill(),
                    )
                };
                if (max_batch_prefill, max_batch_prefill_tokens)
                    != (
                        sched_config.max_batch_prefill,
                        sched_config.max_batch_prefill_tokens,
                    )
                {
                    tracing::info!(
                        max_batch_prefill,
                        max_batch_prefill_tokens,
                        "Model prefills padded cohorts: using cohort prefill caps \
                         (MLXCEL_PREFILL_COHORT_CAPS=0 keeps the defaults)"
                    );
                }
                // Rows a sliding layer needs beyond each sequence's window
                // and piece: the blocks live sequences keep pinned for
                // donation to the prompt cache (on top of what stored entries
                // keep, `retained_rows`), and what one padded-cohort prefill
                // step writes. A cohort writes whole prompts up to its token
                // cap, and a sequence's window trims those rows only at its
                // next append: three 4096-token prompts prefilled in one
                // cohort outgrew a slab planned per sequence on a B200.
                let cohort_step_rows = max_batch_prefill_tokens.map_or(0, |tokens| {
                    tokens.div_ceil(paged_block_size.max(1)) + effective_max_batch_size.max(1)
                });
                let sliding_extra_rows = match (
                    paged_geometry.as_deref(),
                    sched_config.prompt_cache.as_ref(),
                ) {
                    (Some(geometry), Some(store)) => {
                        crate::memory_estimate::prompt_cache_live_retired_rows(
                            geometry,
                            paged_block_size,
                            pool_one_byte,
                            store.capacity_bytes() as u64,
                        )
                    }
                    _ => 0,
                } + cohort_step_rows;

                // The per-sequence context the slabs are planned for. Unified
                // budgeting (`--kv-unified`, auto `--parallel`) shares one
                // context across the slots, so `batch` sequences hold at most
                // that total between them: planning each slot for the whole
                // window asked 64 slots x 131072 tokens (408 GiB) and refused
                // to start. Dividing it by the batch is exact for the full
                // layers and, since `sum min(window + piece, len_i)` over
                // sequences sharing `ctx` tokens peaks at
                // `min(batch * (window + piece), ctx)`, for the sliding ones.
                // A fixed position table also caps what one slot is sized for.
                // `effective_max_kv_size` keeps the configured value: under
                // --kv-unified it is the budget every slot shares, and one
                // sequence's limit must not shrink that.
                let plan_ctx = unified_plan_ctx(
                    sched_config.kv_unified,
                    effective_max_kv_size,
                    effective_max_batch_size,
                )
                .and_then(|ctx| model.bounded_context(Some(ctx)));

                // #3664: the CUDA server plans memory once at startup and turns
                // the `auto` KV budget into the measured byte budget.
                if startup_memory_plan.is_none() {
                    startup_memory_plan = Some(
                        match run_startup_memory_plan(
                            &model_path,
                            &model,
                            paged_geometry.as_deref(),
                            &sched_config,
                            effective_max_batch_size,
                            plan_ctx,
                            retained_rows,
                            sliding_extra_rows,
                            pool_one_byte,
                        ) {
                            Ok(plan) => plan,
                            Err(message) => {
                                chat_unavailable.store(true, Ordering::Release);
                                tracing::error!("{message}");
                                return;
                            }
                        },
                    );
                }
                let planned = startup_memory_plan.flatten();
                let kv_cache_budget = match planned {
                    Some(plan) => Some(crate::memory_estimate::PagedBudgetDirective::Bytes(
                        plan.pool_budget_bytes()
                            .saturating_add(plan.inputs.workspace_bytes),
                    )),
                    None => sched_config.kv_cache_budget,
                };

                let paged_block_budget = resolve_worker_paged_block_budget(
                    &model_path,
                    &model,
                    effective_max_batch_size,
                    kv_cache_budget,
                    paged_geometry.as_deref(),
                    pool_one_byte,
                );

                // #899: size the paged pool's slab so a layer's rows stay in one
                // contiguous buffer, which is what the fused decode kernels
                // require. Derived from the same configuration the KV budget was,
                // and clamped by it. `None` leaves the pool default alone. #3664:
                // one size per layer, a sliding layer sized for its window.
                // With no context bound (`--ctx-size 0`, the default) a slot
                // admits up to the checkpoint's trained context, but the
                // plan's need is computed at the 8192-token default so startup
                // never fails on it. Once the plan has measured the budget,
                // size the slabs for the trained context and let the budget
                // clamp them: a slab sized for 8192 tokens per slot spilled
                // into a second slab on longer contexts and decode left the
                // fused paged kernels, with most of the budget unused.
                let slab_ctx = plan_ctx.or_else(|| {
                    planned.and_then(|_| {
                        model
                            .bounded_context(None)
                            .or_else(|| crate::read_model_context_window(&model_path))
                    })
                });
                use crate::server::rocm_slabs;
                let rocm_plan = if kv_in_pool
                    && rocm_slabs::enabled(
                        mlxcel_core::hardware::gpu_backend_kind(),
                        kv_cache_budget,
                        std::env::var_os(crate::memory_estimate::PAGED_SLAB_BLOCKS_ENV).is_some(),
                        std::env::var("MLXCEL_ROCM_PAGED_SLAB_PLAN").ok().as_deref(),
                    )
                    && let Some(geometry) = paged_geometry
                        .as_deref()
                        .filter(|g| g.len() == model.num_layers())
                {
                    let batch = effective_max_batch_size.max(1);
                    let trained =
                        model.bounded_context(crate::read_model_context_window(&model_path));
                    tracing::info!(
                        configured_ctx = sched_config.context_size_total,
                        effective_ctx = ?effective_max_kv_size,
                        trained_ctx = ?trained,
                        unified = sched_config.kv_unified,
                        "ROCm paged context"
                    );
                    let per_slot =
                        rocm_slabs::context(plan_ctx, trained, sched_config.kv_unified, batch);
                    let piece = planned_prefill_piece(&sched_config);
                    let request = crate::server::memory_plan::WorkerPlanRequest {
                        model_path: &model_path,
                        geometry,
                        block_size: paged_block_size,
                        batch: batch as u64,
                        per_slot_ctx: per_slot as u64,
                        retained_rows,
                        prefill_piece: piece,
                        sliding_extra_rows,
                        profile_tokens: piece
                            .max(max_batch_prefill_tokens.unwrap_or(0).div_ceil(batch)),
                        pool_one_byte,
                        // The ROCm slab plan takes its budget separately.
                        kv_cache_budget_bytes: None,
                    };
                    match rocm_slabs::plan(request, paged_block_budget) {
                        Ok(plan) => plan,
                        Err(message) => {
                            chat_unavailable.store(true, Ordering::Release);
                            tracing::error!("{message}");
                            return;
                        }
                    }
                } else {
                    None
                };
                let (paged_block_budget, paged_slab_blocks) = if let Some(plan) = rocm_plan {
                    (Some(plan.blocks), Some(plan.slabs))
                } else {
                    (
                        paged_block_budget,
                        crate::memory_estimate::resolve_paged_layer_slab_blocks(
                            &model_path,
                            model.num_layers(),
                            paged_block_size,
                            effective_max_batch_size.max(1) as u64,
                            slab_ctx.unwrap_or(0) as u64,
                            pool_one_byte,
                            paged_block_budget,
                            paged_geometry.as_deref(),
                            retained_rows,
                            planned_prefill_piece(&sched_config),
                            sliding_extra_rows,
                        ),
                    )
                };
                // #4314: hold the slabs to the bytes that budget stands for.
                let paged_slab_budget = crate::memory_estimate::paged_slab_budget(
                    &model_path,
                    model.num_layers(),
                    paged_block_size,
                    pool_one_byte,
                    paged_block_budget,
                    paged_geometry.as_deref(),
                );
                if let Some(blocks) = paged_slab_blocks.as_deref() {
                    tracing::info!(
                        "Paged KV slabs: {} (fused decode serves a layer only while its rows \
                         fit one slab)",
                        crate::memory_estimate::describe_layer_slabs(
                            paged_geometry.as_deref(),
                            blocks
                        ),
                    );
                    if let (Some(plan), Some(geometry)) = (planned, paged_geometry.as_deref()) {
                        log_kv_capacity(
                            &plan,
                            geometry,
                            blocks,
                            paged_block_size,
                            effective_max_batch_size.max(1),
                            slab_ctx.unwrap_or(0),
                            retained_rows,
                            pool_one_byte,
                        );
                    }
                }

                check_worker_budget(
                    &model_context_window,
                    || crate::read_model_context_window(&model_path),
                    &budget_above_model_context_warned,
                    sched_config.max_num_batched_tokens,
                    sched_config.context_size_total,
                    sched_config.max_batch_size.max(1),
                );

                let mut scheduler = super::super::batch::BatchScheduler::with_config(
                    model,
                    tokenizer,
                    config_eos,
                    request_rx,
                    effective_max_batch_size,
                    sched_config.max_queue_depth,
                    batch_metrics.clone(),
                    batch_observability.clone(),
                    sched_config.prefill_chunk_policy.alone,
                    sched_config.enable_preemption,
                    sched_config.preemption_policy,
                    max_batch_prefill,
                    sched_config.decode_storage_backend,
                )
                .with_prefill_chunk_policy(sched_config.prefill_chunk_policy)
                .with_vision_cache_size(sched_config.vision_cache_size)
                // per-batch runtime-LoRA scale application (#1439).
                .with_lora_runtime(sched_config.lora_runtime.clone())
                // cap the batched-prefill transient to --max-batch-prefill-tokens (#715).
                .with_max_batch_prefill_tokens(max_batch_prefill_tokens)
                // bound a parked chunked prefill's wait behind a live decode batch
                // with --prefill-grant-interval (#1011).
                .with_prefill_grant_interval(sched_config.prefill_grant_interval)
                // plan each tick against --max-num-batched-tokens (#3670).
                .with_max_num_batched_tokens(sched_config.max_num_batched_tokens)
                .with_budget_inactive_warned(budget_inactive_warned.clone())
                .with_token_bias(token_bias)
                .with_xtc_newline_token_ids(xtc_newline_token_ids)
                .with_reasoning_budget(sched_config.reasoning_budget, thinking_ids)
                .with_prompt_cache(sched_config.prompt_cache.clone())
                // b10621 idle sleep (#1440): the worker rebuilds this scheduler on
                // every wake, so nothing may be moved out of `sched_config`.
                .with_sleep_idle_seconds(sched_config.sleep_idle_seconds)
                .with_paged_kv_scales(paged_kv_scales)
                .with_kv_cache_mode(scheduler_kv_mode)
                .with_batch_kv_quant(sched_config.batch_kv_quant)
                // cap plain KVCache growth to --max-kv-size when set.
                .with_max_kv_size(effective_max_kv_size)
                // enforce unified mode's shared live-token context budget.
                .with_shared_kv_budget(if sched_config.kv_unified {
                    effective_max_kv_size
                } else {
                    None
                })
                // b10621 context-retention policy (#1472).
                .with_context_retention(sched_config.context_retention)
                .with_context_shift_fallback_warned(context_shift_fallback_warned.clone())
                // opt-in full-size sliding-window retention (#3257).
                .with_swa_full(sched_config.swa_full)
                .with_swa_full_model_type(swa_full_model_type.clone())
                .with_swa_full_no_effect_warned(swa_full_no_effect_warned.clone())
                // install the resolved paged KV block budget (epic #116 #122 b3).
                .with_paged_block_budget(paged_block_budget)
                // keep decode headroom at admission under that budget (#2088).
                .with_paged_admission_watermark(sched_config.kv_admission_watermark)
                // install the resolved paged KV slab size (#899).
                .with_paged_slab_blocks(paged_slab_blocks)
                // and the bytes it may grow to (#4314).
                .with_paged_slab_budget(paged_slab_budget)
                // experimental VLM prompt-prefix cache sharing (#124 step c).
                .with_vlm_prefix_cache(sched_config.enable_vlm_prefix_cache)
                // attach the resolved speculative dispatch so the
                // scheduler can branch per-request once the round-loop dispatch
                // hook is wired in `decode_single_step`.
                .with_speculative_dispatch(sched_config.speculative_dispatch.clone())
                // the loaded draft model of a full-model dispatch (#2757).
                .with_full_model_drafter(full_model_drafter)
                // attach the adaptive MTP policy (issue #333). Keyed on the served
                // model's directory basename (the coarse, non-request-identifying
                // target identity) plus the drafter basename and hardware class. A
                // no-op for non-MTP dispatch or when MLXCEL_MTP_ADAPTIVE is off.
                .with_mtp_policy(
                    model_path
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned()),
                );
                scheduler.set_request_memory_worker_path(
                    crate::server::model_provider::request_memory_worker_path_supported(
                        sched_config.pipeline_parallel_runtime.is_some(),
                        sched_config.tensor_parallel.tp_size,
                        sched_config.serving_mode,
                        !matches!(
                            sched_config.speculative_dispatch,
                            crate::server::SpeculativeDispatch::Disabled
                        ),
                    ),
                );
                // #3670: say once when a configured token budget cannot apply.
                scheduler.warn_budget_inactive_once();

                // External prefix tier (issue #3699). An operator who named a
                // directory asked for the tier, so a model or configuration
                // the v1 codec cannot represent is fatal to serving rather
                // than a silent local-only server.
                if let Some(config) = sched_config
                    .prompt_cache
                    .as_ref()
                    .and_then(|store| store.external_prefix_config())
                {
                    // The disaggregated role loops drive the scheduler without
                    // its run loop, which is what polls restores.
                    if !matches!(
                        sched_config.serving_mode,
                        crate::distributed::disaggregated::ServingMode::Hybrid
                            | crate::distributed::disaggregated::ServingMode::Router
                    ) {
                        chat_unavailable.store(true, Ordering::Release);
                        tracing::error!(
                            "{} is not supported on a prefill-only or \
                             decode-only node (--node-role)",
                            config.directory_flag()
                        );
                        return;
                    }
                    // The tier's identity names the precision selection, which
                    // a wake may find changed (#4593).
                    external_prefix_runtime.take_if(|(_, key)| *key != precision_key);
                    let runtime = match external_prefix_runtime.as_ref() {
                        Some((runtime, _)) => Arc::clone(runtime),
                        None => match scheduler.open_external_prefix(
                            config,
                            &model_path,
                            &fused_adapters(adapter_path.as_deref(), &sched_config.lora_adapters),
                            precision_key.as_deref(),
                        ) {
                            Ok(runtime) => {
                                external_prefix_runtime =
                                    Some((Arc::clone(&runtime), precision_key.clone()));
                                runtime
                            }
                            Err(message) => {
                                chat_unavailable.store(true, Ordering::Release);
                                tracing::error!("{message}");
                                return;
                            }
                        },
                    };
                    scheduler = scheduler.with_external_prefix(Some(runtime));
                }

                // The request that woke this worker from idle sleep is prefilled by
                // the scheduler it just rebuilt, not answered separately (#1440):
                // waking IS that request's prefill, which is how upstream blocks it
                // too.
                if let Some(req) = pending_request.take()
                    && scheduler.admit_pending(req)
                {
                    break;
                }

                // #126 B3b2a: a non-hybrid `--node-role` runs the live disaggregated
                // serving role rather than the standard single-node loop. The role loop
                // binds this node's `--serving-bind` transport and drives prefill (or
                // decode) over the B1 handoff hooks, returning when the transport closes
                // or the process shuts down (#4263). A misconfigured role (no
                // `--serving-bind`, or a prefill node without `--decode-peers`) logs an
                // error and falls back to serving locally rather than hanging a
                // half-configured node. `Hybrid` (the default) and `Router` run the
                // standard loop, byte-identical to before
                // (the dedicated router front lands in a later step).
                use crate::distributed::disaggregated::ServingMode;
                match sched_config.serving_mode {
                    ServingMode::PrefillOnly | ServingMode::DecodeOnly => {
                        if !run_disaggregated_serving_role(
                            crate::distributed::disaggregated::Checkpoint {
                                model: &model_path,
                                adapter: adapter_path.as_deref(),
                                adapters: &sched_config.lora_adapters,
                            },
                            &mut scheduler,
                            &sched_config,
                            &batch_metrics,
                        ) {
                            scheduler.serve();
                        }
                    }
                    ServingMode::Hybrid | ServingMode::Router => {
                        // Detokenization and streaming off the scheduler
                        // thread (#3669, CUDA only).
                        scheduler.enable_output_thread();
                        scheduler.serve();
                    }
                }

                // The loop ends here unless the idle window expired. A serving
                // role, whose own loop returns only to exit, never sleeps.
                if !scheduler.idle_sleep_due() {
                    break;
                }
                // Clear the cross-request store and return paged KV pins while
                // the scheduler still owns the CachePool. Dropping a paged
                // detached set directly cannot update the pool refcounts.
                scheduler.prepare_idle_sleep();
                request_rx = scheduler.into_request_rx();
                // Consuming the scheduler above drops the model and all MLX
                // arrays it owned. Release those now-unused buffers from MLX's
                // allocator cache too; otherwise idle sleep retains almost the
                // entire model allocation and reload only reuses the cache.
                mlxcel_core::memory::clear_cache();
                let memory = mlxcel_core::memory::snapshot();
                sleeping.store(true, Ordering::Release);
                // `loaded` deliberately stays true: the server is up, just asleep,
                // and `/health` answers 200 through the sleep exactly as b10621's
                // does.
                tracing::info!(
                    active_bytes = memory.active_bytes,
                    cache_bytes = memory.cache_bytes,
                    "Server is entering sleeping state, model freed"
                );
                match request_rx.recv() {
                    Ok(ModelRequest::Shutdown) => {
                        // A shutdown is not a wake request: reload the model
                        // and a slow load reopens the #2738 exit race, and
                        // nothing waits on it anyway. Leave `sleeping` set so
                        // the observable state stays truthful until exit
                        // (#2745).
                        tracing::info!("Shutdown requested while sleeping, worker exiting");
                        break;
                    }
                    Ok(req) => {
                        sleeping.store(false, Ordering::Release);
                        tracing::info!("Server is exiting sleeping state, reloading model");
                        // Carried into the rebuilt scheduler below rather than
                        // answered here: waking IS this request's prefill, and
                        // upstream blocks it the same way.
                        pending_request = Some(req);
                    }
                    Err(_) => {
                        tracing::info!("Request channel closed while sleeping, worker exiting");
                        break;
                    }
                }
            }
        })
    })
}

/// Run the CUDA server startup memory plan when it applies (issue #3664).
///
/// `Ok(None)` when it does not: a non-CUDA backend (Metal and ROCm keep their
/// startup path), a model without per-layer geometry, dense decode storage, a
/// disabled `--kv-cache-budget`, or `MLXCEL_PAGED_SLAB_BLOCKS` set (a benchmark
/// override of the slab sizes the plan would account for). An explicit byte
/// budget runs the plan and caps its KV budget (issue #4313).
/// `Err` is a startup failure: the slabs for `--parallel` sequences at the
/// per-slot context do not fit.
/// The per-sequence context the startup plan sizes slabs for: the KV cap, or
/// under unified budgeting (one shared context) that total divided across the
/// `batch` slots, rounded up. `None` when there is no bound (`--ctx-size 0`).
fn unified_plan_ctx(kv_unified: bool, max_kv_size: Option<usize>, batch: usize) -> Option<usize> {
    if kv_unified {
        max_kv_size.map(|total| total.div_ceil(batch.max(1)))
    } else {
        max_kv_size
    }
}

/// The longest piece an idle tick forwards: the chunk, or just under one and a
/// half chunks where the policy folds a short tail (Metal, #3052).
fn planned_prefill_piece(sched_config: &WorkerSchedulerConfig) -> usize {
    sched_config
        .prefill_chunk_policy
        .planned_chunk(false, mlxcel_core::hardware::gpu_backend_kind())
        .max_piece_len()
        .max(1)
}

fn run_startup_memory_plan(
    model_path: &std::path::Path,
    model: &LoadedModel,
    geometry: Option<&[mlxcel_core::cache::PagedLayerGeometry]>,
    sched_config: &WorkerSchedulerConfig,
    batch: usize,
    per_slot_ctx: Option<usize>,
    retained_rows: usize,
    sliding_extra_rows: usize,
    pool_one_byte: bool,
) -> Result<Option<crate::server::memory_plan::MemoryPlan>, String> {
    use crate::server::memory_plan;
    if !memory_plan::startup_memory_plan_applies(mlxcel_core::hardware::gpu_backend_kind()) {
        return Ok(None);
    }
    let Some(geometry) = geometry.filter(|g| g.len() == model.num_layers()) else {
        return Ok(None);
    };
    let Some(kv_cache_budget_bytes) =
        memory_plan::startup_plan_kv_cap(sched_config.kv_cache_budget)
    else {
        return Ok(None);
    };
    if matches!(
        sched_config.decode_storage_backend,
        crate::server::DecodeStorageBackend::Dense
    ) || std::env::var_os(crate::memory_estimate::PAGED_SLAB_BLOCKS_ENV).is_some()
    {
        return Ok(None);
    }
    let chunk = planned_prefill_piece(sched_config);
    let profile_tokens = sched_config
        .max_batch_prefill_tokens
        .map_or(chunk, |cap| cap.clamp(1, chunk));
    // A chunk override can exceed the positions a model has.
    let profile_tokens = model
        .position_limit()
        .map_or(profile_tokens, |limit| profile_tokens.min(limit));
    let plan = memory_plan::plan_worker_memory(
        model,
        memory_plan::WorkerPlanRequest {
            model_path,
            geometry,
            block_size: crate::server::batch::scheduler::DEFAULT_PAGED_BLOCK_SIZE,
            batch: batch.max(1) as u64,
            per_slot_ctx: per_slot_ctx.unwrap_or(0) as u64,
            retained_rows,
            prefill_piece: chunk,
            sliding_extra_rows,
            profile_tokens,
            pool_one_byte,
            kv_cache_budget_bytes,
        },
    )?;
    tracing::info!(
        profile_tokens,
        "Startup memory plan (--gpu-memory-utilization {:.2}): {}",
        memory_plan::gpu_memory_utilization(),
        plan.summary()
    );
    Ok(Some(plan))
}

/// Log the planned KV capacity (issue #3664).
fn log_kv_capacity(
    plan: &crate::server::memory_plan::MemoryPlan,
    geometry: &[mlxcel_core::cache::PagedLayerGeometry],
    slabs: &[usize],
    block_size: usize,
    batch: usize,
    per_slot_ctx: usize,
    retained_rows: usize,
    pool_one_byte: bool,
) {
    use mlxcel_core::cache::PagedLayerKind;
    let full_rows = geometry
        .iter()
        .zip(slabs)
        .filter(|(g, _)| matches!(g.kind, PagedLayerKind::Full) && g.in_pool())
        .map(|(_, rows)| rows.saturating_sub(retained_rows))
        .min();
    let full_tokens = full_rows.map_or(0, |rows| rows.saturating_mul(block_size));
    let per_slot = if per_slot_ctx == 0 {
        crate::memory_estimate::DEFAULT_CTX_LEN as usize
    } else {
        per_slot_ctx
    };
    tracing::info!(
        kv_budget_bytes = plan.kv_budget_bytes,
        kv_need_bytes = plan.inputs.kv_need_bytes,
        prompt_cache_rows_per_layer = retained_rows,
        kv_pool_dtype = if pool_one_byte { "fp8_e4m3" } else { "f16" },
        "KV capacity: {full_tokens} full-attention tokens ({} sequences at {per_slot} tokens per \
         slot), sliding layers sized for {batch} sequences",
        full_tokens / per_slot.max(1),
    );
}

/// Drive the live disaggregated serving role for a non-hybrid worker (#126
/// B3b2a).
///
/// Binds this node's `serving_bind` role transport and runs the prefill or
/// decode role loop ([`serve_prefill_role_networked_blocking`] /
/// [`serve_decode_role_networked_blocking`]), which returns when the transport
/// closes or the process is asked to stop: by the first SIGTERM or SIGINT, or
/// by a `Shutdown` on the request channel (#4263). A [`RequestPump`] reads that
/// channel while the loop runs.
///
/// Returns `false` without starting a loop when the role is misconfigured (see
/// [`role_loop`]), so the caller falls back to the standard single-node
/// scheduler loop rather than hanging a half-configured node or binding an
/// unauthenticated role transport. A role-loop error is logged before the
/// worker exits.
///
/// The role transport always carries `cluster_auth` (#2655): every connection
/// to it runs the cluster handshake, so a raw TCP client that skips it never
/// gets a frame to the role loop.
///
/// [`serve_prefill_role_networked_blocking`]: crate::distributed::disaggregated::coordinator::serve_prefill_role_networked_blocking
/// [`serve_decode_role_networked_blocking`]: crate::distributed::disaggregated::coordinator::serve_decode_role_networked_blocking
/// [`RequestPump`]: crate::server::serving_role::RequestPump
/// [`role_loop`]: crate::server::serving_role::role_loop
fn run_disaggregated_serving_role(
    checkpoint: crate::distributed::disaggregated::Checkpoint<'_>,
    scheduler: &mut crate::server::batch::BatchScheduler,
    config: &WorkerSchedulerConfig,
    metrics: &Arc<BatchMetrics>,
) -> bool {
    use crate::distributed::disaggregated::coordinator::{
        RoleShutdown, disaggregated_role_transport_config, serve_decode_role_networked_blocking,
        serve_prefill_role_networked_blocking,
    };
    use crate::server::serving_role::{RequestPump, ServingRole, role_loop};

    let role_loop = match role_loop(
        config.serving_mode,
        config.serving_bind,
        &config.decode_peers,
        config.cluster_auth.as_ref(),
    ) {
        Ok(Some(role_loop)) => role_loop,
        Ok(None) => return false,
        Err(reason) => {
            tracing::error!(
                serving_mode = %config.serving_mode,
                "{reason}; falling back to the single-node scheduler loop"
            );
            return false;
        }
    };
    let bind = disaggregated_role_transport_config(role_loop.bind, role_loop.cluster_auth);
    let shutdown = RoleShutdown {
        stop: crate::server::shutdown::child_token(),
        drain: role_loop.role.drain(crate::server::shutdown::drain()),
    };
    let _pump = RequestPump::start(
        role_loop.role,
        scheduler.take_request_rx(),
        shutdown.stop.clone(),
        Arc::clone(metrics),
    );

    let result = match role_loop.role {
        ServingRole::Prefill => {
            tracing::info!(
                bind = %role_loop.bind, decode_peer = %config.decode_peers[0],
                "Starting the disaggregated prefill serving role"
            );
            // Pass the configured decode peers: the first entry is the static
            // handoff fallback used when the router omits `decode_target`. The
            // router-target allowlist is read separately from the dedicated
            // MLXCEL_DECODE_ALLOWLIST env input in the coordinator (issue #389).
            serve_prefill_role_networked_blocking(
                bind,
                config.decode_peers.clone(),
                scheduler,
                checkpoint,
                &shutdown,
                None,
            )
        }
        ServingRole::Decode => {
            tracing::info!(
                bind = %role_loop.bind,
                "Starting the disaggregated decode serving role"
            );
            serve_decode_role_networked_blocking(bind, scheduler, checkpoint, &shutdown, None)
        }
    };

    match result {
        Ok(()) => tracing::info!("Disaggregated {} role stopped", role_loop.role.name()),
        Err(e) => tracing::error!(
            serving_mode = %config.serving_mode,
            "Disaggregated serving role loop exited with an error: {e:#}"
        ),
    }
    true
}

/// Resolve the operator's `--kv-cache-budget` directive into a concrete paged
/// KV block count for this worker's scheduler pool (epic #116 #122 b3).
///
/// Returns `None` (leave the pool unbounded) when the flag is unset, the model
/// geometry is unavailable, or the budget rounds below one block — in the last
/// case a warning is logged rather than installing a zero budget that would
/// reject every request. `batch` is the configured active-sequence count (it
/// scales the activation reserve under [`PagedBudgetDirective::Auto`]).
///
/// [`PagedBudgetDirective::Auto`]: crate::memory_estimate::PagedBudgetDirective::Auto
fn resolve_worker_paged_block_budget(
    model_path: &std::path::Path,
    model: &LoadedModel,
    batch: usize,
    directive: Option<crate::memory_estimate::PagedBudgetDirective>,
    geometry: Option<&[mlxcel_core::cache::PagedLayerGeometry]>,
    pool_one_byte: bool,
) -> Option<usize> {
    let directive = directive?;
    // Explicit opt-out: leave the pool unbounded without the "geometry
    // unavailable" warning path (#628 default budget guard escape hatch).
    if matches!(
        directive,
        crate::memory_estimate::PagedBudgetDirective::Disabled
    ) {
        tracing::info!("--kv-cache-budget disabled; leaving the paged KV pool unbounded");
        return None;
    }
    let num_layers = model.num_layers();
    let block_size = crate::server::batch::scheduler::DEFAULT_PAGED_BLOCK_SIZE;
    // The paged pool stores Fp16, or FP8 E4M3 (one byte) under #3666;
    // Int8 / Turbo sequences keep dense caches and ignore the budget, so the
    // per-block cost is computed at the pool's own width.
    let blocks = crate::memory_estimate::resolve_paged_block_budget_with_geometry(
        model_path,
        num_layers,
        block_size,
        batch.max(1) as u64,
        pool_one_byte,
        directive,
        geometry,
    );
    match blocks {
        Some(n) if n > 0 => {
            tracing::info!(
                "Paged KV block budget: {n} blocks ({num_layers} layers, \
                 {block_size}-token blocks)"
            );
            Some(n)
        }
        Some(_) => {
            // #1091: the two directives reach zero blocks for different reasons
            // and only one of them is actionable per message, so they get
            // separate diagnoses. `Auto` lands here when the model leaves no
            // room for KV at all, which is a sizing problem measured in tens of
            // gigabytes; naming the workspace reserve there would point at a few
            // megabytes and send the operator after the wrong knob. An explicit
            // byte budget usually lands here because of the reserve itself,
            // which is charged to the budget before the remainder is divided
            // into blocks (#899) and is device-derived: roughly 16 MiB for a
            // typical geometry on every non-Metal host, so a
            // `--kv-cache-budget 8MiB` is swallowed whole regardless of how
            // large the model is.
            match directive {
                crate::memory_estimate::PagedBudgetDirective::Bytes(requested) => {
                    let reserve = crate::memory_estimate::paged_v2_workspace_reserve_bytes(
                        model_path,
                        num_layers,
                        batch.max(1) as u64,
                    );
                    let per_block = crate::memory_estimate::paged_block_bytes_with_geometry(
                        model_path, num_layers, block_size, false, geometry,
                    );
                    // Unreachable in practice: `resolve_paged_block_budget`
                    // returns `None`, not `Some(0)`, when the per-block cost is
                    // underivable, so reaching this arm means it was `Some`.
                    // Kept total rather than unwrapped so a future change to
                    // that contract degrades the message instead of panicking.
                    let threshold = match per_block {
                        Some(bytes) => {
                            crate::memory_estimate::format_bytes(reserve.saturating_add(bytes))
                        }
                        None => "an underivable amount".to_string(),
                    };
                    tracing::warn!(
                        "--kv-cache-budget {} resolves to 0 KV blocks: it does not cover the \
                         {} paged decode v2 workspace reserve plus one {block_size}-token \
                         block, which needs at least {threshold}; leaving the paged pool \
                         unbounded",
                        crate::memory_estimate::format_bytes(requested),
                        crate::memory_estimate::format_bytes(reserve),
                    );
                }
                // `Disabled` returned early above and never reaches this arm.
                crate::memory_estimate::PagedBudgetDirective::Auto
                | crate::memory_estimate::PagedBudgetDirective::Disabled => {
                    tracing::warn!(
                        "--kv-cache-budget resolves to 0 KV blocks at this configuration \
                         (model too large for a meaningful paged budget at this batch / \
                         available memory); leaving the paged pool unbounded"
                    );
                }
            }
            None
        }
        None => {
            tracing::warn!(
                "--kv-cache-budget was set but the model's KV geometry is \
                 unavailable; leaving the paged pool unbounded"
            );
            None
        }
    }
}

/// Resolve the worker-level Axis B `LangBiasConfig` into a concrete
/// `TokenBiasMap` using the loaded tokenizer (B8).
///
/// Returns an empty map (baseline no-op) in the following cases:
/// - No `lang_bias_config` was supplied.
/// - The bias set is empty.
/// - The tokenizer is not HuggingFace-backed (SentencePiece/Tiktoken are not
///   supported by the Phase 1 vocabulary scanner).
/// - `tokenizer.json` cannot be read from disk.
/// - The resolver itself fails (logged; generation continues without bias).
pub(crate) fn resolve_worker_token_bias(
    config: Option<&mlxcel_core::lang_analyzer::LangBiasConfig>,
    tokenizer: &crate::tokenizer::MlxcelTokenizer,
    model_path: &std::path::Path,
) -> mlxcel_core::sampling::TokenBiasMap {
    let Some(cfg) = config else {
        return mlxcel_core::sampling::TokenBiasMap::default();
    };
    if cfg.bias_set.ordered.is_empty() {
        return mlxcel_core::sampling::TokenBiasMap::default();
    }
    let Some(hf) = tokenizer.hf_tokenizer() else {
        tracing::warn!(
            "--lang-bias/LLAMA_ARG_LANG_BIAS requested but this model uses a \
             non-HuggingFace tokenizer (SentencePiece/Tiktoken); language \
             steering is disabled for this session"
        );
        return mlxcel_core::sampling::TokenBiasMap::default();
    };
    let json_path = crate::tokenizer::resolved_tokenizer_json_path(model_path);
    let json_bytes = match std::fs::read(&json_path) {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::warn!(
                "failed to read {json_path:?} for lang-bias vocab-hash cache key: \
                 {err}; language steering disabled for this session"
            );
            return mlxcel_core::sampling::TokenBiasMap::default();
        }
    };
    match cfg.resolve_token_bias(hf, &json_bytes) {
        Ok(map) => map,
        Err(err) => {
            tracing::warn!(
                "failed to resolve language bias (vocab scan): {err}; language \
                 steering disabled for this session"
            );
            mlxcel_core::sampling::TokenBiasMap::default()
        }
    }
}

/// Spawn the legacy sequential model worker.
///
/// This worker processes one request at a time using the `BatchScheduler` with
/// `max_batch_size=1` and no chunked prefill, which is functionally equivalent
/// to the pre-scheduler sequential `recv()` loop. It is activated when
/// `--no-batch` is passed on the CLI.
///
/// Choosing this path explicitly guarantees:
/// - No batch scheduling data structures are allocated beyond size-1.
/// - No prefill chunking interleaving occurs.
/// - Log output clearly indicates the sequential execution mode.
///
/// The CLI `generate` command runs the engine's raw-completion client
/// (`mlxcel_core::engine::DirectEngine`) on the same engine, with no scheduler.
pub(crate) fn spawn_legacy_model_worker(
    model_path: PathBuf,
    adapter_path: Option<PathBuf>,
    tensor_parallel: crate::distributed::ShardConfig,
    reasoning_budget: Option<crate::server::thinking_budget::ThinkingBudget>,
    request_rx: mpsc::Receiver<ModelRequest>,
    loaded: Arc<AtomicBool>,
    snapshot_reuse_capable: Arc<AtomicBool>,
    paged_sliding_capable: Arc<AtomicBool>,
    chat_unavailable: Arc<AtomicBool>,
    worker_model_id: String,
    batch_metrics: Arc<BatchMetrics>,
    batch_observability: Arc<BatchObservability>,
    single_stream_queue_admission: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        // Same fail-fast posture as the batched worker above (issue #375): the
        // legacy sequential generation thread aborts the process on an uncaught
        // panic under release `panic = "unwind"` rather than unwinding away.
        run_core_thread_or_abort("model-worker-legacy", move || {
            tracing::info!(
                "Model worker thread starting (legacy sequential mode, --no-batch), loading model..."
            );

            // The legacy single-sequence worker has no MTP dispatch path at
            // all: it never builds an adaptive `MtpPolicy` or attaches a
            // speculative dispatch, so `GET /v1/internal/mtp-policy` would
            // otherwise stay stuck on `worker_not_ready` for the process
            // lifetime (issue #1257 accuracy pass). Publish the honest answer
            // immediately, before model loading, rather than waiting on a
            // load that will never resolve it.
            batch_observability.set_mtp_policy(MtpPolicySnapshot::unavailable(
                MtpPolicyUnavailableReason::NoMtpDispatch,
                Some(false),
            ));

            let load_start = Instant::now();
            // Route model loading through the compute-backend seam (issue #338);
            // folds to the MLX backend under default features.
            let backend = crate::backend::select_backend();
            let load_model = || {
                if tensor_parallel.tp_size > 1 {
                    backend.load_model_with_tensor_parallel(
                        &model_path,
                        adapter_path.as_deref(),
                        &tensor_parallel,
                    )
                } else if let Some(adapter) = adapter_path.as_ref() {
                    tracing::info!("Loading LoRA adapter from {:?}", adapter);
                    backend.load_model_with_adapter(&model_path, adapter)
                } else {
                    backend.load_model(&model_path)
                }
            };
            // Issue #4593: in force until this thread is done with the model.
            // This worker stores fp16 KV and takes one fused adapter at most.
            let (_precision, result) = crate::precision_startup::load_with_precision(
                &crate::precision_startup::PrecisionStart {
                    model_dir: &model_path,
                    adapters: fused_adapters(adapter_path.as_deref(), &[]),
                    kv: mlxcel_core::autotune::precision::KvStorage::resolve(
                        mlxcel_core::cache::KVCacheMode::Fp16,
                        &Default::default(),
                    ),
                    blocker: (tensor_parallel.tp_size > 1).then_some(PARTIAL_MODEL),
                },
                log_precision_notice,
                load_model,
                |(model, _)| crate::precision_startup::own_loop_reason(model, None),
            );

            let (model, tokenizer) = match result {
                Ok((model, tokenizer)) => {
                    let load_elapsed = load_start.elapsed();
                    // Issue #55: log MLX-allocator resident memory after a
                    // successful weight load so operators see the actual
                    // working set the model occupies (not just the tensor
                    // sum). Useful for capacity planning and for the future
                    // preflight (#56) which will compare this against
                    // `MLXCEL_MEMORY_LIMIT` to fail fast.
                    let snap = mlxcel_core::memory::snapshot();
                    tracing::info!(
                        worker_model_id = %worker_model_id,
                        load_seconds = load_elapsed.as_secs_f64(),
                        active_bytes = snap.active_bytes,
                        peak_bytes = snap.peak_bytes,
                        cache_bytes = snap.cache_bytes,
                        limit_bytes = snap.limit_bytes,
                        host_shadow_bytes = snap.host_shadow_bytes,
                        "Model {worker_model_id} loaded in {:.3}s (resident after load: {:.2} GB)",
                        load_elapsed.as_secs_f64(),
                        snap.active_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    );
                    // A `--rope-scaling` / `--rope-scale` / `--rope-freq-base`
                    // request that reached no RoPE code path is fatal to
                    // serving, not a warning: the server would answer every
                    // request with the checkpoint's own rotation, fluently, and
                    // nothing downstream would ever say otherwise (#1450).
                    if let Err(message) =
                        crate::models::rope_overrides::verify_applied(&worker_model_id)
                    {
                        chat_unavailable.store(true, Ordering::Release);
                        tracing::error!("{message}");
                        return;
                    }
                    // Same rule for a b10621 `--image-min-tokens` /
                    // `--image-max-tokens` budget that reached no image
                    // preprocessing path: the server would encode at the
                    // checkpoint's own resolution while the operator believed
                    // the budget applied (#1451).
                    if let Err(message) =
                        crate::vision::image_token_overrides::verify_applied(&worker_model_id)
                    {
                        chat_unavailable.store(true, Ordering::Release);
                        tracing::error!("{message}");
                        return;
                    }
                    snapshot_reuse_capable
                        .store(model.supports_snapshot_reuse(), Ordering::Release);
                    paged_sliding_capable
                        .store(model.supports_paged_sliding_state(), Ordering::Release);
                    (model, tokenizer)
                }
                Err(err) => {
                    chat_unavailable.store(true, Ordering::Release);
                    tracing::error!("Failed to load model: {err}");
                    return;
                }
            };

            let config_eos = crate::read_eos_token_ids(&model_path);
            if !config_eos.is_empty() {
                tracing::info!("EOS tokens from config: {:?}", config_eos);
            }

            // DiffusionGemma (issue #217 phase 3): serve the block-diffusion model
            // on its dedicated batch-1 loop. The legacy worker has no serve-level
            // diffusion flags wired in (like `--vision-cache-size`), so it uses the
            // engine defaults; operators who need to tune the diffusion knobs use
            // the default batched worker.
            let model = match model {
                LoadedModel::DiffusionGemma(diffusion) => {
                    single_stream_queue_admission.store(true, Ordering::Release);
                    loaded.store(true, Ordering::Release);
                    crate::server::diffusion_worker::run_diffusion_worker_loop(
                        &diffusion,
                        &tokenizer,
                        &model_path,
                        request_rx,
                        crate::server::diffusion_worker::DiffusionServeDefaults::default(),
                        &config_eos,
                    );
                    return;
                }
                // LLaDA-2 MoE (issue #546): served on the shared single-stream
                // loop. The legacy worker has no serve-level diffusion flags, so
                // the engine step default applies (steps_override = None).
                LoadedModel::Llada2Moe(llada2) => {
                    single_stream_queue_admission.store(true, Ordering::Release);
                    loaded.store(true, Ordering::Release);
                    crate::server::diffusion_worker::run_llada2_worker_loop(
                        &llada2,
                        &tokenizer,
                        request_rx,
                        None,
                        &config_eos,
                    );
                    return;
                }
                // Nemotron-Labs-Diffusion (#3792): a checkpoint whose
                // `default_generation_mode` is not `ar` is served on the
                // single-stream loop with the engine defaults; the legacy
                // worker has no serve-level mode or sampler flags.
                LoadedModel::NemotronLabsDiffusion(nld)
                    if nld_serve_mode(&nld, None)
                        != crate::models::nemotron_labs_diffusion::NldGenerationMode::Ar =>
                {
                    single_stream_queue_admission.store(true, Ordering::Release);
                    loaded.store(true, Ordering::Release);
                    if let Err(err) = crate::server::diffusion_worker::validate_nld_worker_startup(
                        &nld,
                        nld_serve_mode(&nld, None),
                    ) {
                        tracing::error!(
                            target: "mlxcel::worker",
                            "Nemotron-Labs-Diffusion worker cannot start: {err}"
                        );
                        std::process::exit(1);
                    }
                    crate::server::diffusion_worker::run_nld_worker_loop(
                        &nld,
                        &tokenizer,
                        request_rx,
                        nld_serve_mode(&nld, None),
                        crate::server::diffusion_worker::DiffusionServeDefaults::default(),
                        crate::server::diffusion_worker::NldServeSettings::default(),
                        &config_eos,
                    );
                    return;
                }
                // Florence-2 (issue #1073): served on its dedicated batch-1
                // seq2seq loop; see the batched-worker branch above. The
                // seq2seq path has no serve-level flags to wire.
                LoadedModel::Florence2VLM(florence2) => {
                    single_stream_queue_admission.store(true, Ordering::Release);
                    loaded.store(true, Ordering::Release);
                    crate::server::florence2_worker::run_florence2_worker_loop(
                        &florence2, request_rx,
                    );
                    return;
                }
                LoadedModel::NemotronParseVLM(parse_model) => {
                    single_stream_queue_admission.store(true, Ordering::Release);
                    loaded.store(true, Ordering::Release);
                    crate::server::nemotron_parse_worker::run_nemotron_parse_worker_loop(
                        &parse_model,
                        request_rx,
                    );
                    return;
                }
                other => other,
            };

            tracing::info!(
                "Starting legacy sequential worker \
             (max_batch_size=1, prefill_chunk_size=disabled)"
            );

            // resolve the thinking-token id pair once, after the
            // tokenizer is loaded. Mirrors the batched-worker path in
            // `spawn_model_worker_with_batch_config`. For models without
            // `<think>`/`</think>` tokens the helper returns `None` and the
            // scheduler silently ignores any budget parameter (after the
            // warn-once log below).
            let thinking_ids =
                crate::server::thinking_budget::resolve_thinking_token_ids(&tokenizer);
            if reasoning_budget.is_some() && thinking_ids.is_none() {
                tracing::warn!(
                    "--reasoning-budget / thinking_budget_tokens requested but this model's \
                 tokenizer has no <think> / </think> tokens; thinking-budget enforcement \
                 is disabled for this session"
                );
            }

            // resolve the tokenizer's newline token id(s) once, mirroring
            // the batched-worker path above, for the XTC special-token
            // allowlist.
            let xtc_newline_token_ids = resolve_xtc_newline_token_ids(&tokenizer);

            // Reuse BatchScheduler with max_batch_size=1 and chunking disabled.
            // Per the scheduler docs, size-1 behavior is identical to the old
            // sequential recv() loop, with no extra overhead.
            //
            // The legacy worker uses the default vision cache size because it
            // currently does not receive the normalized server config; users who
            // need to tune `--vision-cache-size` should use the default batched
            // worker which wires the flag through `WorkerSchedulerConfig`.
            let mut scheduler = super::super::batch::BatchScheduler::with_config(
                model,
                tokenizer,
                config_eos,
                request_rx,
                1,          // max_batch_size = 1 → sequential, no interleaving
                usize::MAX, // max_queue_depth: unbounded (one at a time anyway)
                batch_metrics,
                batch_observability,
                0,     // prefill_chunk_size = 0 → chunking disabled
                false, // enable_preemption = false
                crate::server::config::PreemptionPolicy::default(),
                1, // max_batch_prefill = 1 → sequential prefill
                crate::server::DecodeStorageBackend::Dense,
            )
            .with_prefill_chunk_policy(mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(
                Some(0),
            ))
            .with_xtc_newline_token_ids(xtc_newline_token_ids)
            .with_reasoning_budget(reasoning_budget, thinking_ids);
            scheduler.set_request_memory_worker_path(
                crate::server::model_provider::request_memory_worker_path_supported(
                    false,
                    tensor_parallel.tp_size,
                    crate::distributed::disaggregated::ServingMode::Hybrid,
                    false,
                ),
            );
            scheduler.publish_prompt_admission();
            loaded.store(true, Ordering::Release);
            scheduler.serve();
        })
    })
}

/// Spawn the OpenXLA / IREE serve worker (issue #449 M3 Stage 2c).
///
/// Parallel to [`spawn_legacy_model_worker`], but for the OpenXLA backend: it
/// builds the `mlxcel-xla` continuous-batching engine and a standalone tokenizer
/// inside the worker thread (so loading does not block the server start, same as
/// the MLX path), marks the model loaded, then drives the
/// [`XlaServeWorker`](crate::server::batch::XlaServeWorker) through the
/// [`BatchEngine`](crate::server::batch::BatchEngine) contract. `b_max` is one of
/// the engine's bundled slot counts; the HAL device is read from
/// `MLXCEL_XLA_DEVICE` (default [`mlxcel_xla::default_device`]: `metal` on Apple
/// Silicon, `local-task` elsewhere), matching the single-sequence path.
/// `max_queue_depth` is the `--max-queue-depth` admission bound the serve worker
/// enforces against the engine's queued-request depth.
#[cfg(feature = "xla-iree")]
pub(crate) fn spawn_xla_model_worker(
    model_path: PathBuf,
    b_max: usize,
    max_queue_depth: usize,
    request_rx: mpsc::Receiver<ModelRequest>,
    loaded: Arc<AtomicBool>,
    snapshot_reuse_capable: Arc<AtomicBool>,
    worker_model_id: String,
    batch_metrics: Arc<BatchMetrics>,
    batch_observability: Arc<BatchObservability>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        // Same fail-fast posture as the MLX workers (issue #375): abort the
        // process on an uncaught panic rather than unwinding away a serve thread.
        run_core_thread_or_abort("model-worker-xla", move || {
            let device = std::env::var("MLXCEL_XLA_DEVICE")
                .unwrap_or_else(|_| mlxcel_xla::default_device().to_string());
            // Capacities are static graph shapes, so the set has to be decided
            // before any engine is built and cannot be revisited per request.
            // The worst-case image expansion is what makes an extra, larger
            // shape worth compiling, and it is derived from config alone; the
            // text shapes are bounded by the checkpoint window so no shape is
            // compiled that the model itself could never fill (#2855).
            let image_floor = crate::xla_image_context_floor(&model_path);
            let model_window = crate::read_model_context_window(&model_path);
            let capacities =
                match mlxcel_xla::context_capacity_buckets_from_env(image_floor, model_window) {
                    Ok(value) => value,
                    Err(err) => crate::worker_failfast::exit_on_worker_startup_failure(
                        "model-worker-xla",
                        &format!("failed to configure the OpenXLA engine: {err}"),
                    ),
                };
            let operator_pinned = std::env::var_os(mlxcel_xla::CONTEXT_CAPACITY_ENV).is_some();
            // The guard asks whether ANY shape can admit an image, so it takes
            // the largest. With a derived set that is the image floor itself, so
            // the guard passes by construction; it still fires for an operator
            // who pinned a single shape too small, which stays their decision.
            let largest_capacity = capacities.iter().copied().max().unwrap_or(0);
            if let Err(err) = crate::ensure_xla_image_context_capacity(
                &model_path,
                largest_capacity,
                operator_pinned,
            ) {
                crate::worker_failfast::exit_on_worker_startup_failure(
                    "model-worker-xla",
                    &err.to_string(),
                );
            }
            tracing::info!(
                capacities = ?capacities,
                capacity_pinned_by_operator = operator_pinned,
                image_floor = ?image_floor,
                "Model worker thread starting (OpenXLA continuous batching, B_max={b_max}, \
                 capacities={capacities:?}, device={device}), loading model..."
            );

            // The OpenXLA worker has no MTP dispatch path at all: `XlaServeWorker`
            // has no adaptive `MtpPolicy` and no speculative dispatch, so
            // `GET /v1/internal/mtp-policy` would otherwise stay stuck on
            // `worker_not_ready` for the process lifetime (issue #1257 accuracy
            // pass). Publish the honest answer immediately, before model
            // loading, rather than waiting on a load that will never resolve
            // it.
            batch_observability.set_mtp_policy(MtpPolicySnapshot::unavailable(
                MtpPolicyUnavailableReason::NoMtpDispatch,
                Some(false),
            ));

            let load_start = Instant::now();
            let tokenizer = match crate::tokenizer::load_tokenizer(&model_path) {
                Ok(t) => t,
                Err(err) => crate::worker_failfast::exit_on_worker_startup_failure(
                    "model-worker-xla",
                    &format!("failed to load the tokenizer for the OpenXLA backend: {err}"),
                ),
            };
            let engine =
                match mlxcel_xla::XlaBucketSet::load(&model_path, b_max, &device, &capacities) {
                    Ok((mut engine, dropped)) => {
                        // Stop on the eager backend's EOS set, which also
                        // covers the tokenizer's `eos_token` (#3292).
                        engine.set_eos_token_ids(&crate::backend::xla::xla_stop_token_ids(
                            &model_path,
                        ));
                        // A bucket after the first can fail to compile or to
                        // allocate its cache without costing the process: the
                        // remaining shapes still serve every request that fits
                        // them. Say so rather than starting quietly degraded.
                        for reason in &dropped {
                            tracing::warn!("{reason}");
                        }
                        // The pre-load guard above judged the REQUESTED set.
                        // Re-check the surviving set, because the shape that
                        // made the guard pass may be the one that was dropped;
                        // in that case image requests now fail at admission and
                        // the operator should hear about it at startup.
                        if let Some(warning) = crate::xla_image_surviving_bucket_warning(
                            &engine.capacities(),
                            &capacities,
                            image_floor,
                        ) {
                            tracing::warn!("{warning}");
                        }
                        tracing::info!(
                            capacities = ?engine.capacities(),
                            "OpenXLA capacity buckets compiled"
                        );
                        engine
                    }
                    Err(err) => crate::worker_failfast::exit_on_worker_startup_failure(
                        "model-worker-xla",
                        &format!("failed to load the OpenXLA engine: {err}"),
                    ),
                };
            let mut worker = match crate::server::batch::XlaServeWorker::new(
                engine,
                tokenizer,
                model_path,
                device.clone(),
                max_queue_depth,
                request_rx,
                batch_metrics,
                batch_observability,
            ) {
                Ok(worker) => worker,
                Err(err) => {
                    tracing::error!(
                        "Failed to load the OpenXLA image preprocessor/runtime bundle: {err}"
                    );
                    return;
                }
            };
            let load_elapsed = load_start.elapsed();
            tracing::info!(
                worker_model_id = %worker_model_id,
                load_seconds = load_elapsed.as_secs_f64(),
                "OpenXLA model {worker_model_id} loaded in {:.3}s (B_max={b_max}, capacities={capacities:?}, device={device})",
                load_elapsed.as_secs_f64(),
            );
            snapshot_reuse_capable.store(false, Ordering::Release);
            loaded.store(true, Ordering::Release);
            worker.serve();
        })
    })
}

pub(crate) fn merge_config_stop_tokens(
    mut sampling: SamplingConfig,
    config_eos: &[i32],
) -> SamplingConfig {
    for &id in config_eos {
        if !sampling.stop_token_ids.contains(&id) {
            sampling.stop_token_ids.push(id);
        }
    }
    sampling
}

pub(crate) fn decode_request_images(images: &[Vec<u8>]) -> Result<Vec<DynamicImage>> {
    decode_request_images_with_limits(images, current_image_input_limits())
}

pub(crate) fn decode_request_images_with_limits(
    images: &[Vec<u8>],
    limits: ImageInputLimits,
) -> Result<Vec<DynamicImage>> {
    let mut decoded_images: Vec<DynamicImage> = Vec::with_capacity(images.len());

    for bytes in images {
        match decode_request_image_with_limits(bytes, limits) {
            Ok(image) => decoded_images.push(image),
            Err(err) if is_image_limit_error(&err) => {
                return Err(anyhow!("Image decode rejected by configured limits: {err}"));
            }
            Err(err) => {
                tracing::warn!("Failed to decode image: {}", err);
            }
        }
    }

    if decoded_images.is_empty() {
        Err(anyhow!("Failed to decode any images"))
    } else {
        Ok(decoded_images)
    }
}

fn decode_request_image_with_limits(
    bytes: &[u8],
    limits: ImageInputLimits,
) -> image::ImageResult<DynamicImage> {
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    reader.limits(limits.image_decode_limits());
    let mut image = reader.decode()?;
    // Upright by the EXIF orientation: mlx-vlm's and transformers' `load_image`
    // hand these models the picture that way, and a phone stores a portrait
    // photo on its side.
    crate::multimodal::image_orientation::turn_upright(&mut image, bytes);
    Ok(image)
}

fn is_image_limit_error(err: &ImageError) -> bool {
    matches!(err, ImageError::Limits(_))
}

/// One vision feature cache key per request image, in request order.
///
/// The cached value is the vision tower's output, which for Gemma 4 depends on
/// the soft-token budget as well as the image bytes. Fold the budget into the
/// key so the same image requested at two budgets cannot serve one's features
/// for the other.
pub(crate) fn vision_cache_keys(
    images: &[Vec<u8>],
    image_soft_tokens: Option<usize>,
) -> Vec<Option<crate::vision::feature_cache::CacheKey>> {
    images
        .iter()
        .map(|bytes| {
            Some(crate::vision::feature_cache::CacheKey::from_hash(
                crate::vision::feature_cache::image_hash_from_bytes_with_soft_tokens(
                    bytes,
                    image_soft_tokens,
                ),
            ))
        })
        .collect()
}

/// `image_soft_tokens` is the request-scoped Gemma 4 image soft-token budget
/// (`None` = use the checkpoint's configured budget). It is already validated
/// against the supported ladder at the request boundary. Every non-Gemma-4
/// family ignores it.
///
/// `cache_salt_seed` is the request's `cache_salt` seed (issue #4155). It
/// partitions every vision feature cache lookup and insert of this request, so
/// a salted request neither reads nor feeds an entry another salt can reach;
/// `None` keeps the unsalted keys byte-identical.
///
/// `video_knobs` carries the server-wide `--video-num-frames` /
/// `--video-min-frames` knobs (issue #2399) into the native-video decode paths.
/// Only the families that decode frames natively consume them; Inkling keeps
/// its own fixed adjacent-pair sampling.
pub(crate) fn prepare_request_vlm_embeddings(
    model: &LoadedModel,
    visual_prefix_len: &mut usize,
    tokenizer: &MlxcelTokenizer,
    prompt: &str,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    audio: &[Vec<u8>],
    videos: &[crate::server::media::ResolvedVideo],
    vision_caches: Option<&ModelVisionCaches>,
    image_soft_tokens: Option<usize>,
    cache_salt_seed: Option<crate::server::prompt_cache::CacheSaltSeed>,
    video_knobs: crate::multimodal::video::VideoFrameKnobs,
    cancelled: &AtomicBool,
    observability: &BatchObservability,
) -> Result<Option<InputEmbeddings>> {
    if matches!(model, LoadedModel::NemotronParseV35VLM(_)) && images.len() != 1 {
        anyhow::bail!("Nemotron 3.5 Parse requires one page image");
    }
    let has_media = !images.is_empty() || !audio.is_empty() || !videos.is_empty();

    if !audio.is_empty() && !model.supports_audio_input() {
        observability.record_audio_feature_rejection();
        if matches!(model, LoadedModel::MiMoV2VLM(_)) {
            return Err(anyhow!(
                "MiMo-V2 audio input is not supported yet: the checkpoint's 20-channel codec \
                 tokenizer (audio_tokenizer/) and AudioEncoder have no mlxcel port. Send text, \
                 image or video input instead."
            ));
        }
        return Err(anyhow!("Audio input is not supported by the loaded model"));
    }
    // Images and videos used to fall through to the text-only branch below, so
    // a request that sent a picture to a text-only checkpoint was answered
    // fluently from the prompt alone and nothing said the picture was dropped
    // (issue #1451). The HTTP boundary refuses this first; this is the
    // defence-in-depth copy that covers any path that reaches the worker
    // without passing the route gate.
    if (!images.is_empty() || !videos.is_empty()) && !model.is_vlm() {
        if matches!(model, LoadedModel::Mistral5(_)) {
            anyhow::bail!(crate::models::mistral5::IMAGE_REFUSAL);
        }
        return Err(anyhow!(
            "Image and video input are not supported by the loaded non-VLM model"
        ));
    }
    if !has_media || !model.is_vlm() {
        if !has_media {
            model.validate_image_placeholders(prompt, 0)?;
            match model {
                LoadedModel::GraniteDoclingVLM(_) => {
                    crate::multimodal::granite_docling_prompt::check_placeholders(prompt, 0)?;
                }
                LoadedModel::MuseGlimmerVLM(muse) => {
                    crate::multimodal::muse_glimmer_runtime::reject_muse_glimmer_text_fallback(
                        muse,
                        prompt_tokens,
                        0,
                    )?;
                }
                LoadedModel::MuseGlimmer(muse) => {
                    crate::multimodal::muse_glimmer_runtime::reject_muse_glimmer_text_only_markers(
                        muse,
                        prompt_tokens,
                    )?;
                }
                _ => {}
            }
        }
        // Moondream3 needs special prompt formatting even for text-only
        if images.is_empty() && matches!(model, LoadedModel::Moondream3VLM(_)) {
            let prepared = crate::moondream3_prompt::prepare_moondream3_prompt_tokens(
                prompt,
                0,
                |text, add_special| {
                    tokenizer
                        .encode(text, add_special)
                        .unwrap_or_default()
                        .iter()
                        .map(|&t| t as i32)
                        .collect()
                },
            )
            .map_err(|e| anyhow!("{}", e))?;
            *prompt_tokens = prepared.tokens;
        } else if images.is_empty()
            && let LoadedModel::Moondream2VLM(moondream2) = model
        {
            // Moondream2 frames text-only prompts the same way (BOS + question).
            let prepared = crate::moondream2_prompt::prepare_moondream2_prompt_tokens(
                prompt,
                0,
                moondream2.prompt_style,
                |text, add_special| {
                    tokenizer
                        .encode(text, add_special)
                        .unwrap_or_default()
                        .iter()
                        .map(|&t| t as i32)
                        .collect()
                },
            )
            .map_err(|e| anyhow!("{}", e))?;
            *prompt_tokens = prepared.tokens;
        }
        return Ok(None);
    }

    // video inputs route to the Gemma 4 video embedding path,
    // the dispatch `mlxcel generate` also reaches through `local_media` (#2173).
    // A request that carries both video and audio is merged only by Gemma 4
    // Unified (issue #1349); for every other family this branch is the backstop
    // behind `media_capability_rejection`. It is a backstop and not the only
    // guard anywhere: every route that can carry a `video_url` runs the HTTP
    // boundary check first, and the two fronts that do not reach a worker at
    // all (`router_front`, which is text-only, and the prompt-inspection
    // routes, which render without generating) refuse for themselves before
    // any media byte is fetched.
    if !videos.is_empty() {
        if !audio.is_empty() {
            // LFM3-Omni scatters a separately supplied clip alongside the video
            // frames (issue #3216); Gemma 4 Unified merges both through its own
            // path. Every other family refuses the combination.
            if let LoadedModel::Lfm3Omni(omni) = model {
                return prepare_lfm3_omni_embeddings(
                    omni,
                    tokenizer,
                    prompt_tokens,
                    images,
                    videos,
                    audio,
                    video_knobs,
                );
            }
            let unified = match model {
                LoadedModel::Gemma4Unified(unified) if model.supports_video_with_audio() => unified,
                _ => {
                    return Err(anyhow!(crate::server::media::COMBINED_VIDEO_AUDIO_REFUSAL));
                }
            };
            // Resolved here rather than inside the audio-only branch below so
            // the combined path can place the audio block inside the last user
            // turn the same way (issue #437).
            let end_of_turn_token_id = resolve_end_of_turn_token_id(tokenizer);
            return prepare_gemma4_unified_video_and_audio_embeddings(
                unified,
                prompt_tokens,
                images,
                videos,
                audio,
                end_of_turn_token_id,
                image_soft_tokens,
                video_knobs,
            );
        }
        return prepare_request_video_embeddings(
            model,
            tokenizer,
            prompt_tokens,
            images,
            videos,
            image_soft_tokens,
            video_knobs,
        );
    }

    // Audio-only or audio+images for Gemma4 / Gemma4 Unified
    if !audio.is_empty() {
        if let Some(embeddings) = prepare_inkling_audio_embeddings(
            model,
            tokenizer,
            prompt,
            prompt_tokens,
            images,
            audio,
            None,
            cancelled,
            observability,
        )? {
            return Ok(Some(embeddings));
        }
        if let Some(embeddings) = prepare_phi4mm_audio_embeddings(
            model,
            tokenizer,
            prompt,
            prompt_tokens,
            images,
            audio,
            cancelled,
            observability,
        )? {
            return Ok(Some(embeddings));
        }

        // The server renders chat messages text-only, so the prompt carries no
        // `<|audio|>` marker (issue #437). Resolve the Gemma `<end_of_turn>`
        // id so the per-family audio expansion can place the audio block inside
        // the last user turn instead of the model turn (which forces an
        // immediate EOS / 0-token output).
        let end_of_turn_token_id = resolve_end_of_turn_token_id(tokenizer);
        if let Some(embeddings) = prepare_gemma3n_audio_embeddings(
            model,
            tokenizer,
            prompt_tokens,
            images,
            audio,
            end_of_turn_token_id,
            prompt,
            cancelled,
            observability,
        )? {
            return Ok(Some(embeddings));
        }
        if let Some(embeddings) = prepare_gemma4_unified_audio_embeddings(
            model,
            prompt_tokens,
            images,
            audio,
            end_of_turn_token_id,
            image_soft_tokens,
        )? {
            return Ok(Some(embeddings));
        }
        if let Some(embeddings) = prepare_gemma4_audio_embeddings(
            model,
            prompt_tokens,
            images,
            audio,
            end_of_turn_token_id,
            image_soft_tokens,
        )? {
            return Ok(Some(embeddings));
        }
        if let Some(embeddings) = prepare_qwen3_omni_audio_embeddings(
            model,
            prompt_tokens,
            images,
            audio,
            end_of_turn_token_id,
        )? {
            return Ok(Some(embeddings));
        }
        // LFM3-Omni: images, one clip and (through the video branch) clips in
        // one prompt. This arm covers audio-only and image+audio; the video
        // branches call the same preparation helper (issue #3216).
        if let LoadedModel::Lfm3Omni(omni) = model {
            return prepare_lfm3_omni_embeddings(
                omni,
                tokenizer,
                prompt_tokens,
                images,
                &[],
                audio,
                video_knobs,
            );
        }
        // LFM3-Audio: the clip is expanded into the `<|audio|>` run of the
        // rendered user turn and the projected encoder rows replace those
        // placeholder embeddings. One clip per prompt.
        if let LoadedModel::Lfm3Audio(audio_model) = model {
            if audio.len() != 1 {
                anyhow::bail!("LFM3-Audio accepts one audio clip per prompt");
            }
            let (samples, sample_rate) =
                crate::audio::feature_extractor::load_wav_from_bytes(&audio[0])
                    .map_err(|e| anyhow!("WAV decode failed: {e}"))?;
            let samples = crate::audio::whisper_mel::resample_to_16k(&samples, sample_rate);
            let (features, lengths, max_frames) =
                crate::audio::lfm3_audio::features::extract_features(&[samples]);
            let features = mlxcel_core::from_slice_f32(
                &features,
                &[
                    1,
                    crate::audio::lfm3_audio::config::NUM_MEL_BINS as i32,
                    max_frames as i32,
                ],
            );
            let media = crate::audio::lfm3_audio::SlotMedia {
                audio_features: Some(features),
                feature_lengths: lengths,
                audio_out_codes: None,
            };
            let (ids, embeds) = audio_model
                .prepare_inputs(prompt_tokens, &media)
                .map_err(|e| anyhow!("{e}"))?;
            *prompt_tokens = ids;
            return Ok(Some(InputEmbeddings {
                inputs_embeds: embeds,
                attention_mask_4d: None,
            }));
        }
        match prepare_nemotron_h_nano_omni_audio_embeddings(
            model,
            prompt_tokens,
            images,
            audio,
            end_of_turn_token_id,
        )? {
            Some(embeddings) => return Ok(Some(embeddings)),
            None => {
                observability.record_audio_feature_rejection();
                return Err(anyhow!(
                    "Audio input is not supported by the loaded VLM family"
                ));
            }
        }
    }

    // Standard image-only path. When a per-model vision cache is available and
    // enabled, the cache-aware variant is used so repeated images across
    // multi-turn conversations skip the vision tower. The hashing identity is
    // derived from the request-supplied image bytes so path-less (inline)
    // payloads still benefit from de-duplication.
    if !images.is_empty() {
        let decoded_images = decode_request_images(images)?;
        let prepared = if let Some(caches) = vision_caches.filter(|c| c.enabled()) {
            let image_cache_keys = vision_cache_keys(images, image_soft_tokens);
            prepare_vlm_embeddings_with_cache(
                model,
                prompt_tokens,
                prompt,
                &decoded_images,
                Some(&image_cache_keys),
                Some(caches),
                image_soft_tokens,
                cache_salt_seed,
                |text, add_special| {
                    tokenizer
                        .encode(text, add_special)
                        .unwrap_or_default()
                        .iter()
                        .map(|&t| t as i32)
                        .collect()
                },
            )?
        } else {
            prepare_vlm_embeddings_with_budget(
                model,
                prompt_tokens,
                prompt,
                &decoded_images,
                image_soft_tokens,
                |text, add_special| {
                    tokenizer
                        .encode(text, add_special)
                        .unwrap_or_default()
                        .iter()
                        .map(|&t| t as i32)
                        .collect()
                },
            )?
        };
        return Ok(prepared.map(|prepared| {
            if let Some(crate::vlm_runtime::VlmPreparationSummary::VisualPrefix { prefix_len }) =
                prepared.preparation
            {
                *visual_prefix_len = prefix_len;
            }
            prepared.embeddings
        }));
    }

    // If we reach here with no images (audio was present but unsupported),
    // apply model-specific text-only formatting if needed.
    if images.is_empty() && matches!(model, LoadedModel::Moondream3VLM(_)) {
        let prepared = crate::moondream3_prompt::prepare_moondream3_prompt_tokens(
            prompt,
            0,
            |text, add_special| {
                tokenizer
                    .encode(text, add_special)
                    .unwrap_or_default()
                    .iter()
                    .map(|&t| t as i32)
                    .collect()
            },
        )
        .map_err(|e| anyhow!("{}", e))?;
        *prompt_tokens = prepared.tokens;
    } else if images.is_empty()
        && let LoadedModel::Moondream2VLM(moondream2) = model
    {
        let prepared = crate::moondream2_prompt::prepare_moondream2_prompt_tokens(
            prompt,
            0,
            moondream2.prompt_style,
            |text, add_special| {
                tokenizer
                    .encode(text, add_special)
                    .unwrap_or_default()
                    .iter()
                    .map(|&t| t as i32)
                    .collect()
            },
        )
        .map_err(|e| anyhow!("{}", e))?;
        *prompt_tokens = prepared.tokens;
    }

    Ok(None)
}

/// Process every server `input_audio` clip through Inkling's bounded host WAV
/// pipeline, compact valid dMel rows, and optional image-first HMLP merge.
///
/// `cli_layout` is `None` for a server request: its prompt carries the
/// ordered media markers the chat route renders, so it is re-tokenized into
/// one placeholder per clip and merged with the `Ordered` layout. `mlxcel
/// generate` renders its own prompt without those markers and passes the
/// layout its prompt form needs instead (`Structured` after its chat
/// template, `Plain` under `--no-chat-template`); the prompt tokens are then
/// used as they are (issue #2173, the layouts the CLI used before).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_inkling_audio_embeddings(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    prompt: &str,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    audio_data: &[Vec<u8>],
    cli_layout: Option<crate::vlm_runtime::InklingAudioPromptLayout>,
    cancelled: &AtomicBool,
    observability: &BatchObservability,
) -> Result<Option<InputEmbeddings>> {
    let inkling = match model {
        LoadedModel::InklingVLM(model) => model,
        _ => return Ok(None),
    };
    if !inkling.supports_audio() {
        return Err(audio_feature_error(
            "This Inkling checkpoint was loaded without audio parameters".to_string(),
            cancelled,
            observability,
        ));
    }
    let waveform = preprocess_server_audio(
        audio_data,
        crate::audio::AudioFamilyPolicy::inkling(),
        cancelled,
        observability,
    )
    .map_err(|error| anyhow!("Failed to preprocess Inkling audio: {error}"))?;
    check_audio_feature_cancelled(cancelled, observability)?;
    let dmel = crate::multimodal::inkling_audio::prepare_inkling_dmel_input_cancellable(
        &waveform,
        &inkling.audio_processor,
        cancelled,
    )
    .map_err(|error| audio_feature_error(error, cancelled, observability))?;
    check_audio_feature_cancelled(cancelled, observability)?;
    let token_ids = crate::vlm_runtime::resolve_inkling_audio_token_ids(
        tokenizer,
        &inkling.audio_processor,
        inkling.audio_token_id(),
    )
    .map_err(|error| audio_feature_error(error.to_string(), cancelled, observability))?;
    let layout = match cli_layout {
        Some(layout) => layout,
        None => {
            let prompt_ids = crate::vlm_runtime::resolve_inkling_prompt_token_ids(tokenizer)
                .map_err(|error| {
                    audio_feature_error(error.to_string(), cancelled, observability)
                })?;
            *prompt_tokens = tokenize_inkling_ordered_media_prompt(
                prompt,
                tokenizer.prompt_carries_bos(prompt),
                prompt_ids,
                token_ids,
                inkling.image_token_id(),
                inkling.audio_token_id(),
                images.len(),
                audio_data.len(),
                |text, add_special| {
                    tokenizer
                        .encode(text, add_special)
                        .map(|tokens| tokens.into_iter().map(|token| token as i32).collect())
                        .map_err(|error| {
                            anyhow!("Failed to tokenize ordered Inkling prompt: {error}")
                        })
                },
            )
            .map_err(|error| audio_feature_error(error.to_string(), cancelled, observability))?;
            crate::vlm_runtime::InklingAudioPromptLayout::Ordered
        }
    };
    let decoded_images = if images.is_empty() {
        Vec::new()
    } else {
        decode_request_images(images)?
    };
    let (embeddings, stats) = crate::vlm_runtime::compute_inkling_audio_embeddings(
        inkling,
        prompt_tokens,
        &decoded_images,
        &dmel,
        token_ids,
        layout,
    )
    .map_err(|error| audio_feature_error(error.to_string(), cancelled, observability))?;
    tracing::info!(
        audio_clips = stats.audio_clips,
        audio_tokens = stats.total_audio_tokens,
        image_blocks = stats.image_blocks,
        image_tokens = stats.total_image_tokens,
        prompt_tokens = stats.total_tokens,
        "Prepared Inkling mixed-media embeddings"
    );
    observability.record_audio_effective_prefill(prompt_tokens.len());
    Ok(Some(embeddings))
}

/// Process every request audio clip (and optional images) through the pinned
/// Phi4MM SpeechLib/Conformer path. Unlike older single-audio handlers, this
/// preserves clip cardinality and prompt order exactly.
fn prepare_phi4mm_audio_embeddings(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    prompt: &str,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    audio_data: &[Vec<u8>],
    cancelled: &AtomicBool,
    observability: &BatchObservability,
) -> Result<Option<InputEmbeddings>> {
    let phi4mm = match model {
        LoadedModel::Phi4MMVLM(model) => model,
        _ => return Ok(None),
    };

    let decoded_images = if images.is_empty() {
        Vec::new()
    } else {
        decode_request_images(images)?
    };
    let processed_images = phi4mm.processor.preprocess(&decoded_images);
    let waveform = preprocess_server_audio(
        audio_data,
        phi4mm.audio_preprocess_policy,
        cancelled,
        observability,
    )
    .map_err(|error| anyhow!("Failed to preprocess Phi4MM audio: {error}"))?;
    let decoded_audio: Vec<(Vec<f32>, u32)> = waveform
        .clips
        .into_iter()
        .map(|clip| (clip.samples, clip.sample_rate))
        .collect();
    check_audio_feature_cancelled(cancelled, observability)?;
    let audio_batch = phi4mm
        .extract_audio_cancellable(&decoded_audio, cancelled)
        .map_err(|error| audio_feature_error(error, cancelled, observability))?;
    check_audio_feature_cancelled(cancelled, observability)?;

    let ordered_prompt =
        materialize_phi4mm_ordered_prompt(prompt, processed_images.len(), decoded_audio.len())
            .map_err(|error| audio_feature_error(error.to_string(), cancelled, observability))?;
    let prepared = crate::phi4mm_prompt::prepare_phi4mm_prompt_tokens(
        &ordered_prompt,
        processed_images.len(),
        decoded_audio.len(),
        |text, add_special| {
            tokenizer
                .encode(text, add_special)
                .unwrap_or_default()
                .into_iter()
                .map(|token| token as i32)
                .collect()
        },
    )
    .map_err(|error| audio_feature_error(error, cancelled, observability))?;
    let image_sizes: Vec<usize> = processed_images
        .iter()
        .map(|image| image.num_img_tokens)
        .collect();
    *prompt_tokens = crate::phi4mm_prompt::expand_phi4mm_placeholders(
        &prepared.tokens,
        &image_sizes,
        &audio_batch.embed_sizes,
    )
    .map_err(|error| audio_feature_error(error, cancelled, observability))?;

    let input_ids = mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let embeddings = phi4mm
        .get_input_embeddings_with_audio(&input_ids, &processed_images, &audio_batch)
        .map_err(|error| audio_feature_error(error, cancelled, observability))?;
    tracing::info!(
        images = processed_images.len(),
        audio_clips = decoded_audio.len(),
        prompt_tokens = prompt_tokens.len(),
        "Prepared Phi4MM mixed-media embeddings"
    );
    observability.record_audio_effective_prefill(prompt_tokens.len());
    Ok(Some(embeddings))
}

/// Process all Gemma 3n clips as one padded batch, preserving clip order and
/// merging exactly 188 projected rows for each prompt placeholder block.
fn prepare_gemma3n_audio_embeddings(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    audio_data: &[Vec<u8>],
    end_of_turn_token_id: Option<i32>,
    prompt: &str,
    cancelled: &AtomicBool,
    observability: &BatchObservability,
) -> Result<Option<InputEmbeddings>> {
    let gemma3n = match model {
        LoadedModel::Gemma3nVLM(model) => model,
        _ => return Ok(None),
    };
    if !gemma3n.supports_audio() {
        observability.record_audio_feature_rejection();
        return Err(anyhow!(
            "This Gemma3n checkpoint was loaded without audio parameters"
        ));
    }
    let has_template_placeholders = prompt_tokens
        .iter()
        .filter(|&&token| token == gemma3n.image_token_id)
        .count()
        == images.len()
        && prompt_tokens
            .iter()
            .filter(|&&token| token == gemma3n.audio_token_id)
            .count()
            == audio_data.len();
    if (prompt.contains(crate::server::types::request::ORDERED_MEDIA_PREFIX)
        || !has_template_placeholders)
        && let Some(ordered_tokens) = tokenize_ordered_media_prompt(
            prompt,
            tokenizer,
            gemma3n.image_token_id,
            gemma3n.audio_token_id,
            images.len(),
            audio_data.len(),
        )
        .map_err(|error| audio_feature_error(error.to_string(), cancelled, observability))?
    {
        *prompt_tokens = ordered_tokens;
    }
    if !images.is_empty()
        && let Some(info) = model.image_token_block_info()
    {
        let _ = crate::vlm_prompt::apply_image_token_blocks(prompt_tokens, info, images.len())
            .map_err(|error| audio_feature_error(error.to_string(), cancelled, observability))?;
    }

    let waveform = preprocess_server_audio(
        audio_data,
        gemma3n.audio_preprocess_policy,
        cancelled,
        observability,
    )
    .map_err(|error| anyhow!("Failed to preprocess Gemma3n audio: {error}"))?;
    let clips: Vec<Vec<f32>> = waveform
        .clips
        .into_iter()
        .map(|clip| clip.samples)
        .collect();

    check_audio_feature_cancelled(cancelled, observability)?;
    let batch = crate::audio::gemma3n::Gemma3nAudioFeatureExtractor::new()
        .extract_batch_cancellable(&clips, cancelled)
        .map_err(|error| audio_feature_error(error, cancelled, observability))?;
    check_audio_feature_cancelled(cancelled, observability)?;
    let wrapper_tokens: Vec<i32> = tokenizer
        .encode("\n\n", false)
        .map_err(|error| {
            audio_feature_error(
                format!("Failed to tokenize Gemma3n audio wrapper: {error}"),
                cancelled,
                observability,
            )
        })?
        .into_iter()
        .map(|token| token as i32)
        .collect();
    if wrapper_tokens.is_empty() {
        return Err(audio_feature_error(
            "Gemma3n audio wrapper tokenized to an empty sequence".to_string(),
            cancelled,
            observability,
        ));
    }
    crate::vlm_runtime::expand_gemma3n_audio_tokens(
        prompt_tokens,
        gemma3n.audio_token_id,
        gemma3n.boa_token_id,
        gemma3n.eoa_token_id,
        clips.len(),
        gemma3n.audio_soft_tokens_per_clip,
        &wrapper_tokens,
        end_of_turn_token_id,
    )
    .map_err(|error| audio_feature_error(error.to_string(), cancelled, observability))?;

    let features = mlxcel_core::from_slice_f32(
        &batch.features,
        &[batch.batch_size as i32, batch.frames as i32, 128],
    );
    let valid: Vec<i32> = batch
        .valid_mask
        .iter()
        .map(|valid| i32::from(*valid))
        .collect();
    let valid = mlxcel_core::astype(
        &mlxcel_core::from_slice_i32(&valid, &[batch.batch_size as i32, batch.frames as i32]),
        mlxcel_core::dtype::BOOL,
    );
    let invalid = mlxcel_core::logical_not(&valid);

    let decoded_images = if images.is_empty() {
        None
    } else {
        Some(decode_request_images(images)?)
    };
    let pixel_values = decoded_images
        .as_ref()
        .map(|images| gemma3n.processor.preprocess(images));
    let input_ids = mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let embeddings = gemma3n
        .get_input_embeddings_with_media(
            &input_ids,
            pixel_values.as_deref(),
            Some(&features),
            Some(&invalid),
        )
        .map_err(|error| audio_feature_error(error, cancelled, observability))?;
    observability.record_audio_effective_prefill(prompt_tokens.len());
    Ok(Some(embeddings))
}

fn preprocess_server_audio(
    audio_data: &[Vec<u8>],
    policy: crate::audio::AudioFamilyPolicy,
    cancelled: &AtomicBool,
    observability: &BatchObservability,
) -> std::result::Result<crate::audio::AudioWaveformBatch, crate::audio::AudioPreprocessError> {
    let started = Instant::now();
    let encoded: Vec<_> = audio_data
        .iter()
        .enumerate()
        .map(|(index, bytes)| crate::audio::AudioEncodedClipRef {
            bytes,
            source: crate::audio::AudioSourceKind::ServerInline,
            placeholder_ordinal: index + 1,
        })
        .collect();
    let result = crate::audio::preprocess_wav_refs(&encoded, policy, cancelled);
    let elapsed_micros = (started.elapsed().as_micros().min(u64::MAX as u128) as u64).max(1);
    observability.record_audio_preprocess_latency(elapsed_micros);
    match &result {
        Ok(waveforms) => observability.record_audio_waveforms(waveforms),
        Err(crate::audio::AudioPreprocessError::Cancelled { .. }) => {
            observability.record_audio_cancelled();
        }
        Err(_) => observability.record_audio_waveform_rejection(),
    }
    result
}

fn check_audio_feature_cancelled(
    cancelled: &AtomicBool,
    observability: &BatchObservability,
) -> Result<()> {
    if cancelled.load(Ordering::Acquire) {
        observability.record_audio_cancelled();
        Err(anyhow!(
            "Audio preprocessing cancelled during feature extraction"
        ))
    } else {
        Ok(())
    }
}

fn audio_feature_error(
    error: String,
    cancelled: &AtomicBool,
    observability: &BatchObservability,
) -> anyhow::Error {
    if cancelled.load(Ordering::Acquire) {
        observability.record_audio_cancelled();
    } else {
        observability.record_audio_feature_rejection();
    }
    anyhow::Error::msg(error)
}

#[allow(clippy::too_many_arguments)]
fn tokenize_inkling_ordered_media_prompt<E>(
    prompt: &str,
    prompt_carries_bos: bool,
    prompt_ids: crate::vlm_runtime::InklingPromptTokenIds,
    audio_ids: crate::vlm_runtime::InklingAudioTokenIds,
    image_token_id: i32,
    audio_token_id: i32,
    expected_images: usize,
    expected_audio: usize,
    mut encode: E,
) -> Result<Vec<i32>>
where
    E: FnMut(&str, bool) -> Result<Vec<i32>>,
{
    use crate::server::types::request::{
        ORDERED_MEDIA_PREFIX, OrderedMediaSegment, parse_ordered_media_segments,
    };

    if !prompt.contains(ORDERED_MEDIA_PREFIX) {
        return Err(anyhow!(
            "rendered Inkling prompt lost ordered media markers for {expected_images} image/{expected_audio} audio inputs"
        ));
    }
    let mut flat_tokens = Vec::new();
    let mut images = 0usize;
    let mut audio = 0usize;
    let mut first_text = true;
    for segment in parse_ordered_media_segments(prompt).map_err(anyhow::Error::msg)? {
        match segment {
            OrderedMediaSegment::Text(text) => {
                let add_special = first_text && !prompt_carries_bos;
                let encoded = encode(text, add_special)?;
                if encoded
                    .iter()
                    .any(|&token| token == image_token_id || token == audio_token_id)
                {
                    return Err(anyhow!(
                        "Inkling prompt text contains a reserved image/audio placeholder token"
                    ));
                }
                flat_tokens.extend(encoded);
                first_text = false;
            }
            OrderedMediaSegment::Image(_) => {
                images += 1;
                flat_tokens.push(image_token_id);
            }
            OrderedMediaSegment::Audio(_) => {
                audio += 1;
                flat_tokens.push(audio_token_id);
            }
        }
    }
    if (images, audio) != (expected_images, expected_audio) {
        return Err(anyhow!(
            "ordered media cardinality mismatch: prompt has {images} image/{audio} audio markers, request has {expected_images}/{expected_audio}"
        ));
    }

    materialize_inkling_media_parts(
        &flat_tokens,
        prompt_ids,
        audio_ids,
        image_token_id,
        audio_token_id,
    )
}

fn materialize_inkling_media_parts(
    flat_tokens: &[i32],
    prompt_ids: crate::vlm_runtime::InklingPromptTokenIds,
    audio_ids: crate::vlm_runtime::InklingAudioTokenIds,
    image_token_id: i32,
    audio_token_id: i32,
) -> Result<Vec<i32>> {
    let mut materialized = Vec::with_capacity(flat_tokens.len());
    let mut index = 0usize;
    while index < flat_tokens.len() {
        let starts_user_text = flat_tokens[index] == prompt_ids.message_user
            && flat_tokens.get(index + 1) == Some(&prompt_ids.content_text);
        if !starts_user_text {
            let token = flat_tokens[index];
            if token == image_token_id || token == audio_token_id {
                return Err(anyhow!(
                    "ordered Inkling media marker appeared outside a user text content part"
                ));
            }
            materialized.push(token);
            index += 1;
            continue;
        }

        let content_start = index + 2;
        let end_offset = flat_tokens[content_start..]
            .iter()
            .position(|&token| token == prompt_ids.end_message)
            .ok_or_else(|| anyhow!("Inkling user text content part has no end marker"))?;
        let content_end = content_start + end_offset;
        if flat_tokens[content_start..content_end].contains(&prompt_ids.message_user) {
            return Err(anyhow!(
                "Inkling user text content part crosses another user boundary"
            ));
        }
        let content = &flat_tokens[content_start..content_end];
        let has_media = content
            .iter()
            .any(|&token| token == image_token_id || token == audio_token_id);
        if !has_media {
            materialized.extend_from_slice(&flat_tokens[index..=content_end]);
            index = content_end + 1;
            continue;
        }

        let mut text_start = 0usize;
        for (position, &token) in content.iter().enumerate() {
            if token != image_token_id && token != audio_token_id {
                continue;
            }
            if position > text_start {
                materialized.extend([prompt_ids.message_user, prompt_ids.content_text]);
                materialized.extend_from_slice(&content[text_start..position]);
                materialized.push(prompt_ids.end_message);
            }
            materialized.push(prompt_ids.message_user);
            if token == image_token_id {
                materialized.extend([
                    prompt_ids.content_image,
                    image_token_id,
                    prompt_ids.end_message,
                ]);
            } else {
                materialized.extend([
                    audio_ids.audio_bos,
                    audio_token_id,
                    audio_ids.audio_end,
                    prompt_ids.end_message,
                ]);
            }
            text_start = position + 1;
        }
        if text_start < content.len() {
            materialized.extend([prompt_ids.message_user, prompt_ids.content_text]);
            materialized.extend_from_slice(&content[text_start..]);
            materialized.push(prompt_ids.end_message);
        }
        index = content_end + 1;
    }
    Ok(materialized)
}

fn materialize_phi4mm_ordered_prompt(
    prompt: &str,
    expected_images: usize,
    expected_audio: usize,
) -> Result<String> {
    use crate::server::types::request::{
        ORDERED_MEDIA_PREFIX, OrderedMediaSegment, parse_ordered_media_segments,
    };

    // A prompt without ordered markers did not come from the server's ordered
    // content renderer: the CLI renders the user turn through the checkpoint
    // template, which has no media branch, so `mlxcel generate --audio` reaches
    // here with plain text (issue #3362). Pass it through unchanged, as the
    // Gemma3n path keeps its pre-rendered prompt (#922):
    // `prepare_phi4mm_prompt_tokens` keeps explicit `<|audio_N|>` /
    // `<|image_N|>` tags, inserts missing ones at the start of the user turn
    // (the same normalization the OpenXLA CLI applies), and still rejects any
    // placeholder count that disagrees with the request.
    if !prompt.contains(ORDERED_MEDIA_PREFIX) {
        return Ok(prompt.to_string());
    }
    let mut materialized = String::with_capacity(prompt.len());
    let mut images = 0usize;
    let mut audio = 0usize;
    for segment in parse_ordered_media_segments(prompt).map_err(anyhow::Error::msg)? {
        match segment {
            OrderedMediaSegment::Text(text) => materialized.push_str(text),
            OrderedMediaSegment::Image(ordinal) => {
                images += 1;
                materialized.push_str(&format!("<|image_{ordinal}|>"));
            }
            OrderedMediaSegment::Audio(ordinal) => {
                audio += 1;
                materialized.push_str(&format!("<|audio_{ordinal}|>"));
            }
        }
    }
    if (images, audio) != (expected_images, expected_audio) {
        return Err(anyhow!(
            "ordered media cardinality mismatch: prompt has {images} image/{audio} audio markers, request has {expected_images}/{expected_audio}"
        ));
    }
    Ok(materialized)
}

fn tokenize_ordered_media_prompt(
    prompt: &str,
    tokenizer: &MlxcelTokenizer,
    image_token_id: i32,
    audio_token_id: i32,
    expected_images: usize,
    expected_audio: usize,
) -> Result<Option<Vec<i32>>> {
    encode_ordered_media_prompt(
        prompt,
        tokenizer.prompt_carries_bos(prompt),
        image_token_id,
        audio_token_id,
        expected_images,
        expected_audio,
        |text, add_special| {
            tokenizer
                .encode(text, add_special)
                .map(|tokens| tokens.into_iter().map(|token| token as i32).collect())
                .map_err(|error| anyhow!("Failed to tokenize ordered media prompt: {error}"))
        },
    )
}

fn encode_ordered_media_prompt<E>(
    prompt: &str,
    prompt_carries_bos: bool,
    image_token_id: i32,
    audio_token_id: i32,
    expected_images: usize,
    expected_audio: usize,
    mut encode: E,
) -> Result<Option<Vec<i32>>>
where
    E: FnMut(&str, bool) -> Result<Vec<i32>>,
{
    use crate::server::types::request::{
        ORDERED_MEDIA_PREFIX, OrderedMediaSegment, parse_ordered_media_segments,
    };

    if !prompt.contains(ORDERED_MEDIA_PREFIX) {
        return if expected_images == 0 && expected_audio == 0 {
            Ok(None)
        } else {
            Err(anyhow!(
                "rendered Gemma3n prompt lost ordered media markers for {expected_images} image/{expected_audio} audio inputs"
            ))
        };
    }
    let mut tokens = Vec::new();
    let mut images = 0usize;
    let mut audio = 0usize;
    let mut first_text = true;
    for segment in parse_ordered_media_segments(prompt).map_err(anyhow::Error::msg)? {
        match segment {
            OrderedMediaSegment::Text(text) => {
                let add_special = first_text && !prompt_carries_bos;
                tokens.extend(encode(text, add_special)?);
                first_text = false;
            }
            OrderedMediaSegment::Image(_) => {
                if first_text {
                    let add_special = !prompt_carries_bos;
                    tokens.extend(encode("", add_special)?);
                    first_text = false;
                }
                images += 1;
                tokens.push(image_token_id);
            }
            OrderedMediaSegment::Audio(_) => {
                if first_text {
                    let add_special = !prompt_carries_bos;
                    tokens.extend(encode("", add_special)?);
                    first_text = false;
                }
                audio += 1;
                tokens.push(audio_token_id);
            }
        }
    }
    if (images, audio) != (expected_images, expected_audio) {
        return Err(anyhow!(
            "ordered media cardinality mismatch: prompt has {images} image/{audio} audio markers, request has {expected_images}/{expected_audio}"
        ));
    }
    Ok(Some(tokens))
}

/// Resolve the per-family end-of-turn token id from the tokenizer.
///
/// The server flattens chat messages to text-only, so an `input_audio` request
/// produces a prompt with no audio placeholder marker. Knowing the end-of-turn
/// id lets the per-family server audio expanders
/// ([`crate::vlm_runtime::expand_gemma4_audio_tokens_for_server`] and
/// [`crate::vlm_runtime::expand_nemotron_h_nano_omni_audio_tokens_for_server`])
/// place the audio block inside the last user turn instead of the assistant
/// turn (issue #437). Returns `None` when no known marker is a single token in
/// this tokenizer, in which case the caller keeps the legacy "before the final
/// token" insertion.
fn resolve_end_of_turn_token_id(tokenizer: &MlxcelTokenizer) -> Option<i32> {
    // The end-of-turn marker differs across families: Gemma 2/3 use
    // "<end_of_turn>", Gemma 4 renamed it to "<turn|>" (id 106, with "<|turn>"
    // for start-of-turn), and the Nemotron H Nano Omni ChatML template closes
    // every turn with "<|im_end|>". Try them in order so the audio block lands
    // inside the last user turn on every supported checkpoint; the Gemma
    // markers are tried first so the Gemma audio path keeps resolving to its
    // own marker even on a tokenizer that also defines "<|im_end|>".
    const EOT_CANDIDATES: &[&str] = &["<end_of_turn>", "<turn|>", "<|im_end|>"];
    if let Some(hf) = tokenizer.hf_tokenizer() {
        for candidate in EOT_CANDIDATES {
            if let Some(id) = hf.token_to_id(candidate) {
                return Some(id as i32);
            }
        }
    }
    // SentencePiece / Tiktoken fallback: accept only when the literal marker
    // encodes to exactly one token, so a tokenizer that splits it into pieces
    // does not yield a bogus mid-vocabulary id.
    for candidate in EOT_CANDIDATES {
        if let Ok(ids) = tokenizer.encode(candidate, false)
            && ids.len() == 1
        {
            return Some(ids[0] as i32);
        }
    }
    None
}

/// Resolve the tokenizer's newline token id(s), once per model load.
///
/// XTC (Exclude Top Choices) sampling must never remove a token needed to end
/// a line, so these ids are folded into the per-request special-token
/// allowlist alongside the merged end-of-sequence set (see
/// `BatchScheduler::enqueue_request`). Encoding the bare `"\n"` character
/// (no special tokens) covers both a single-token byte-level newline piece
/// (e.g. the GPT-2/Llama-style `Ċ`) and any tokenizer that splits it into
/// more than one id. An encode failure (not expected for a model's own
/// tokenizer) yields an empty allowlist contribution rather than aborting
/// startup.
fn resolve_xtc_newline_token_ids(tokenizer: &MlxcelTokenizer) -> Vec<i32> {
    tokenizer
        .encode("\n", false)
        .map(|ids| ids.into_iter().map(|id| id as i32).collect())
        .unwrap_or_default()
}

fn require_single_server_audio_clip<'a>(
    family: &str,
    audio_data: &'a [Vec<u8>],
) -> Result<&'a [u8]> {
    match audio_data {
        [clip] => Ok(clip),
        clips => Err(anyhow!(
            "{family} server audio path requires exactly one audio clip per request; received {}",
            clips.len()
        )),
    }
}

/// Process audio (and optionally images) for Gemma4 VLM models.
///
/// Returns `Ok(None)` if the model is not a Gemma4 VLM with audio support.
fn prepare_gemma4_audio_embeddings(
    model: &LoadedModel,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    audio_data: &[Vec<u8>],
    end_of_turn_token_id: Option<i32>,
    image_soft_tokens: Option<usize>,
) -> Result<Option<InputEmbeddings>> {
    use crate::audio;

    let gemma4_vl = match model {
        LoadedModel::Gemma4VLM(vl) => vl,
        _ => return Ok(None),
    };

    if gemma4_vl.audio_tower.is_none() {
        tracing::warn!("Gemma4 model has no audio encoder; ignoring audio input");
        return Ok(None);
    }

    let audio_bytes = require_single_server_audio_clip("Gemma4", audio_data)?;
    let (samples, sample_rate) = audio::load_wav_from_bytes(audio_bytes)
        .map_err(|e| anyhow!("Failed to decode audio: {}", e))?;

    tracing::info!(
        "Audio input: {} samples at {} Hz ({:.1}s)",
        samples.len(),
        sample_rate,
        samples.len() as f64 / sample_rate as f64
    );

    let num_audio_tokens = audio::compute_audio_num_tokens(samples.len(), sample_rate, 40, 750);

    // Expand audio tokens: BOA + AUDIO*N + EOA, placed inside the last user
    // turn (issue #437).
    crate::vlm_runtime::expand_gemma4_audio_tokens_for_server(
        prompt_tokens,
        gemma4_vl.audio_token_id,
        gemma4_vl.boa_token_id,
        gemma4_vl.eoa_token_id,
        num_audio_tokens,
        end_of_turn_token_id,
    );

    // `AudioFeatureExtractor::extract` assumes a 16 kHz waveform (160-sample
    // hop = 10 ms). `load_wav_from_bytes` returns native-rate samples, so
    // without resampling the Conformer encoder emits the wrong frame count and
    // desyncs from the duration-based placeholder count above, garbling the
    // audio embeddings (issue #436). Resample to 16 kHz before mel extraction;
    // duration (and thus `num_audio_tokens`) is rate-invariant.
    let samples = if sample_rate != 16_000 {
        audio::whisper_mel::resample_to_16k(&samples, sample_rate)
    } else {
        samples
    };

    // Extract mel spectrogram features with the checkpoint's
    // feature-extractor config (reference defaults when absent).
    let extractor = audio::AudioFeatureExtractor::new(gemma4_vl.audio_extractor_config.clone());
    let (features, mask) = extractor.extract(&samples, None);
    let num_frames = mask.len();

    let audio_features = mlxcel_core::from_slice_f32(
        &features,
        &[1, num_frames as i32, extractor.feature_size() as i32],
    );
    let mask_i32: Vec<i32> = mask.iter().map(|&b| if b { 1 } else { 0 }).collect();
    let audio_mask = mlxcel_core::from_slice_i32(&mask_i32, &[1, num_frames as i32]);
    let audio_mask = mlxcel_core::astype(&audio_mask, mlxcel_core::dtype::BOOL);

    // Process images if present alongside audio. The placeholder expansion is
    // driven by the `num_soft_tokens` this exact preprocess call produced, so
    // the image-token run in the prompt matches the feature rows one-for-one at
    // whatever budget the request asked for.
    let processed_images = if !images.is_empty() {
        let decoded_images = decode_request_images(images)?;
        let processed = gemma4_vl
            .processor
            .preprocess_with_budget(&decoded_images, image_soft_tokens);
        let num_soft_tokens: Vec<usize> = processed.iter().map(|img| img.num_soft_tokens).collect();
        crate::vlm_runtime::expand_gemma4_image_tokens_pub(
            prompt_tokens,
            gemma4_vl.image_token_id,
            gemma4_vl.boi_token_id,
            gemma4_vl.eoi_token_id,
            &num_soft_tokens,
        )?;
        processed
    } else {
        Vec::new()
    };

    let input_ids_arr =
        mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let embeddings = gemma4_vl
        .get_input_embeddings_with_audio(
            &input_ids_arr,
            &processed_images,
            Some(&audio_features),
            Some(&audio_mask),
        )
        .map_err(|e| anyhow::anyhow!(e))?;

    Ok(Some(embeddings))
}

/// Process audio (and optionally images) for Gemma 4 Unified models.
///
/// Encoder-free: the raw waveform is chunked into `audio_samples_per_token`
/// frames (no mel spectrogram, no Conformer) and projected by `embed_audio`.
/// Returns `Ok(None)` when the model is not a Gemma 4 Unified model with audio.
fn prepare_gemma4_unified_audio_embeddings(
    model: &LoadedModel,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    audio_data: &[Vec<u8>],
    end_of_turn_token_id: Option<i32>,
    image_soft_tokens: Option<usize>,
) -> Result<Option<InputEmbeddings>> {
    let unified = match model {
        LoadedModel::Gemma4Unified(m) => m,
        _ => return Ok(None),
    };

    if unified.embed_audio.is_none() {
        tracing::warn!("Gemma4 Unified model has no audio embedder; ignoring audio input");
        return Ok(None);
    }

    let audio_input = gemma4_unified_server_audio_features(unified, audio_data)?;
    gemma4_unified_server_expand_audio_run(
        unified,
        prompt_tokens,
        audio_input.num_frames,
        end_of_turn_token_id,
    );

    // Process images alongside audio (encoder-free patch projector).
    let processed_images =
        gemma4_unified_server_images(unified, prompt_tokens, images, image_soft_tokens)?;

    let input_ids_arr =
        mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let embeddings = unified.get_input_embeddings_with_audio(
        &input_ids_arr,
        &processed_images,
        Some(&audio_input.features),
        Some(&audio_input.mask),
    );

    Ok(Some(embeddings))
}

/// Decode the request's single audio clip and chunk the raw waveform into
/// `audio_samples_per_token` frames. Does not touch the prompt.
///
/// Kept separate from [`gemma4_unified_server_expand_audio_run`] so a caller
/// can run it before the expensive half of a combined request. Both failures
/// reachable here, a clip count other than one and a waveform the WAV reader
/// rejects, are decided by bytes the client already sent, so a combined
/// video+audio request must not discover them only after ffmpeg has decoded
/// every clip and the patch projector has run over every sampled frame
/// (issue #1349).
///
/// Shared by the Gemma 4 Unified audio-only and video+audio worker paths.
fn gemma4_unified_server_audio_features(
    unified: &crate::vision::Gemma4UnifiedModel,
    audio_data: &[Vec<u8>],
) -> Result<crate::vision::processors::gemma4_unified::Gemma4UnifiedAudioInput> {
    let audio_bytes = require_single_server_audio_clip("Gemma4 Unified", audio_data)?;
    let (samples, sample_rate) = crate::audio::load_wav_from_bytes(audio_bytes)
        .map_err(|e| anyhow!("Failed to decode audio: {}", e))?;
    tracing::info!(
        "Gemma4 Unified audio input: {} samples at {} Hz ({:.1}s)",
        samples.len(),
        sample_rate,
        samples.len() as f64 / sample_rate.max(1) as f64
    );

    Ok(unified.processor.process_audio(&samples))
}

/// Expand the prompt's audio run for an already-decoded clip.
///
/// Split from [`gemma4_unified_server_audio_features`] because the two halves
/// belong at different points of a combined request: the decode is validation
/// and runs first, the expansion has to run after the image and video
/// expansions so the three placeholder runs land in the order the scatter
/// expects.
fn gemma4_unified_server_expand_audio_run(
    unified: &crate::vision::Gemma4UnifiedModel,
    prompt_tokens: &mut Vec<i32>,
    num_audio_frames: usize,
    end_of_turn_token_id: Option<i32>,
) {
    crate::vlm_runtime::expand_gemma4_audio_tokens_for_server(
        prompt_tokens,
        unified.audio_token_id,
        unified.boa_token_id,
        unified.eoa_token_id,
        num_audio_frames,
        end_of_turn_token_id,
    );
}

/// Decode and patchify the request's companion still images and expand their
/// prompt placeholders. Shared by the Gemma 4 Unified audio, video and
/// video+audio worker paths.
fn gemma4_unified_server_images(
    unified: &crate::vision::Gemma4UnifiedModel,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    image_soft_tokens: Option<usize>,
) -> Result<Vec<crate::vision::processors::gemma4_unified::Gemma4UnifiedImageInput>> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    let decoded_images = decode_request_images(images)?;
    let processed = unified
        .processor
        .preprocess_with_budget(&decoded_images, image_soft_tokens);
    let num_soft_tokens: Vec<usize> = processed.iter().map(|img| img.num_soft_tokens).collect();
    crate::vlm_runtime::expand_gemma4_image_tokens_pub(
        prompt_tokens,
        unified.image_token_id,
        unified.boi_token_id,
        unified.eoi_token_id,
        &num_soft_tokens,
    )?;
    Ok(processed)
}

/// Process audio (and optionally images) for the Nemotron H Nano Omni VLM.
///
/// Mirrors the CLI builder `compute_nemotron_h_nano_omni_audio_embeddings` in
/// `src/commands/generate_vlm.rs`: it runs the Parakeet feature extractor,
/// derives the post-subsampling audio token count, places the sound-context
/// block inside the last user turn, runs the encoder + projector via
/// `extract_audio_features`, and scatters the audio rows through
/// `get_input_embeddings_full`. The encoder forward is the model method, not a
/// duplicate.
///
/// Returns `Ok(None)` when the model is not a Nemotron H Nano Omni VLM, or it
/// was loaded without an audio bundle or `sound_context_token_id`, so the
/// dispatch in [`prepare_request_vlm_embeddings`] falls through to the next
/// audio handler / the "model does not support audio" warning.
/// Resolve `input_audio` (optionally with images) into Qwen3-Omni thinker
/// embeddings. Mirrors the CLI's `compute_qwen3_omni_audio_embeddings` in
/// `src/commands/generate_vlm.rs`.
fn prepare_qwen3_omni_audio_embeddings(
    model: &LoadedModel,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    audio_data: &[Vec<u8>],
    end_of_turn_token_id: Option<i32>,
) -> Result<Option<InputEmbeddings>> {
    use crate::audio;
    use crate::audio::qwen3_omni_moe::audio_out_len;
    use crate::audio::whisper_mel::{log_mel_spectrogram, resample_to_16k};

    let omni_vl = match model {
        LoadedModel::Qwen3OmniMoe(vl) => vl,
        _ => return Ok(None),
    };

    let audio_bytes = require_single_server_audio_clip("Qwen3-Omni", audio_data)?;
    let (samples, sample_rate) = audio::load_wav_from_bytes(audio_bytes)
        .map_err(|e| anyhow!("Failed to decode audio: {}", e))?;
    tracing::info!(
        "Audio input: {} samples at {} Hz ({:.1}s)",
        samples.len(),
        sample_rate,
        samples.len() as f64 / sample_rate.max(1) as f64
    );
    let samples = if sample_rate != 16_000 {
        resample_to_16k(&samples, sample_rate)
    } else {
        samples
    };
    let (mel, num_frames) = log_mel_spectrogram(&samples, 128);
    if num_frames == 0 {
        return Err(anyhow!("Audio clip too short to produce mel frames"));
    }
    let num_audio_tokens = audio_out_len(num_frames).max(1);

    crate::vlm_runtime::expand_qwen3_omni_audio_tokens_for_server(
        prompt_tokens,
        omni_vl.audio_token_id,
        omni_vl.audio_start_token_id,
        omni_vl.audio_end_token_id,
        num_audio_tokens,
        end_of_turn_token_id,
    );

    // Optional image branch: same preprocessing + placeholder insertion the
    // image-only runtime path performs.
    let images_data = if !images.is_empty() {
        let decoded_images = decode_request_images(images)?;
        let (pixel_values, grid_thw) = omni_vl.processor.preprocess_with_grid(&decoded_images);
        crate::qwen_vl::insert_qwen3_omni_image_tokens(
            prompt_tokens,
            &grid_thw,
            omni_vl.spatial_merge_size,
            omni_vl.vision_start_token_id,
            omni_vl.image_token_id,
            omni_vl.im_end_token_id,
        );
        Some((pixel_values, grid_thw))
    } else {
        None
    };

    let input_ids_arr =
        mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let audio_features = omni_vl.extract_audio_features(&mel, num_frames);
    let embeddings = omni_vl.input_embeddings_multimodal(
        &input_ids_arr,
        images_data
            .as_ref()
            .map(|(pv, grid)| (pv.as_ref().unwrap() as &mlxcel_core::MlxArray, &grid[..])),
        Some(&audio_features),
    );

    Ok(Some(embeddings))
}

fn prepare_nemotron_h_nano_omni_audio_embeddings(
    model: &LoadedModel,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    audio_data: &[Vec<u8>],
    end_of_turn_token_id: Option<i32>,
) -> Result<Option<InputEmbeddings>> {
    use crate::audio;
    use crate::audio::nemotron_h_nano_omni::NemotronOmniFeatureExtractor;

    let nemotron_vl = match model {
        LoadedModel::NemotronHNanoOmniVLM(vl) => vl,
        _ => return Ok(None),
    };

    let bundle = match nemotron_vl.audio() {
        Some(bundle) => bundle,
        None => {
            tracing::warn!(
                "Nemotron H Nano Omni model was loaded without audio support; ignoring audio input"
            );
            return Ok(None);
        }
    };

    let sound_context_token_id = match nemotron_vl.config.sound_context_token_id {
        Some(id) => id,
        None => {
            tracing::warn!(
                "Nemotron H Nano Omni model has no sound_context_token_id; ignoring audio input"
            );
            return Ok(None);
        }
    };

    let audio_bytes = require_single_server_audio_clip("Nemotron H Nano Omni", audio_data)?;
    let (samples, sample_rate) = audio::load_wav_from_bytes(audio_bytes)
        .map_err(|e| anyhow!("Failed to decode audio: {}", e))?;
    tracing::info!(
        "Audio input: {} samples at {} Hz ({:.1}s)",
        samples.len(),
        sample_rate,
        samples.len() as f64 / sample_rate.max(1) as f64
    );

    // The Parakeet feature extractor is tied to the configured sampling rate
    // (16 kHz for the released checkpoint). The CLI path hard-errors on a rate
    // mismatch; `load_wav_from_bytes` returns native-rate samples, so resample
    // to the expected rate before mel extraction so the encoder frame count
    // matches the duration-derived placeholder count. The only resampler in
    // core targets 16 kHz, so a checkpoint expecting a different rate is
    // rejected with a clear error (preserving the CLI's hard-error contract).
    let expected_rate = bundle.config.sampling_rate;
    let samples = if sample_rate != expected_rate {
        if expected_rate == 16_000 {
            audio::whisper_mel::resample_to_16k(&samples, sample_rate)
        } else {
            return Err(anyhow!(
                "Audio sample rate {} Hz does not match the model's expected {} Hz; \
                 resample the audio before sending it.",
                sample_rate,
                expected_rate
            ));
        }
    } else {
        samples
    };

    // Run the feature extractor and derive the post-subsampling token count,
    // mirroring the CLI builder. Single server clip, so `feature_lengths` has
    // length 1.
    let extractor = NemotronOmniFeatureExtractor::new(&bundle.config);
    let extracted = extractor.extract_batch(&[&samples[..]]);
    let num_frames = extracted.features_shape[1] as usize;
    let total_frames = extracted
        .feature_lengths
        .first()
        .copied()
        .unwrap_or(num_frames as i32) as usize;
    let num_audio_tokens = bundle.config.subsampling_output_length(total_frames).max(1);

    // Place the sound-context block inside the last user turn (issue #437): the
    // server prompt is text-only with no `<so_embedding>` marker, so the block
    // is spliced before the user turn's closing `<|im_end|>`.
    crate::vlm_runtime::expand_nemotron_h_nano_omni_audio_tokens_for_server(
        prompt_tokens,
        sound_context_token_id,
        nemotron_vl.config.sound_start_token_id,
        nemotron_vl.config.sound_end_token_id,
        num_audio_tokens,
        end_of_turn_token_id,
    );

    // Optional image branch (combined image + audio): preprocess and expand
    // image tokens the same way the image-only runtime path does, so the merged
    // stream matches an image-only request.
    let processed_images = if !images.is_empty() {
        let decoded_images = decode_request_images(images)?;
        let processed = nemotron_vl.processor.preprocess_batch(&decoded_images);
        crate::vlm_runtime::expand_nemotron_h_nano_omni_image_tokens_for_server(
            prompt_tokens,
            nemotron_vl.config.img_context_token_id,
            nemotron_vl.config.image_start_token_id,
            nemotron_vl.config.image_end_token_id,
            &processed,
        );
        processed
    } else {
        Vec::new()
    };

    // Build encoder inputs: row-major f32 features, int32 attention mask and
    // per-clip lengths (the encoder broadcasts the mask via `less`).
    let audio_features_in = mlxcel_core::from_slice_f32(
        &extracted.features,
        &[
            extracted.features_shape[0],
            extracted.features_shape[1],
            extracted.features_shape[2],
        ],
    );
    let audio_attention_mask = mlxcel_core::from_slice_i32(
        &extracted.attention_mask,
        &[
            extracted.attention_mask_shape[0],
            extracted.attention_mask_shape[1],
        ],
    );
    let feature_lengths = mlxcel_core::from_slice_i32(
        &extracted.feature_lengths,
        &[extracted.feature_lengths.len() as i32],
    );

    let audio_features = nemotron_vl
        .extract_audio_features(
            &audio_features_in,
            Some(&audio_attention_mask),
            Some(&feature_lengths),
        )
        .map_err(|e| anyhow!("Audio feature extraction failed: {}", e))?;

    let input_ids_arr =
        mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let embeddings = nemotron_vl.get_input_embeddings_full(
        &input_ids_arr,
        &processed_images,
        Some(&audio_features),
    );

    Ok(Some(embeddings))
}

/// Resolve `videos` into Gemma 4 video embeddings.
///
/// Mirrors the CLI's `compute_gemma4_video_embeddings` in
/// `src/commands/generate_vlm.rs`: probes for ffmpeg, decodes each video into
/// a frame sequence, runs the Gemma 4 video processor, expands `<|video|>`
/// placeholders in the prompt token stream, and dispatches the combined
/// (images + video frames) tensor through the same vision tower path that
/// powers static image inputs.
///
/// Routing-side guarantees (the route layer in `chat.rs` admits only models
/// whose startup media support advertises video):
/// * The model is one of the video-capable VLM families below.
/// * The video paths have already been canonicalised and validated against
///   `MLXCEL_VIDEO_DIR_ALLOWLIST` by
///   [`crate::server::media::extract_chat_video_paths_with_allowlist`].
///
/// Defence-in-depth: this function still rejects non-video models with a clean
/// error so a future caller that bypasses the route guard cannot silently
/// corrupt a non-VLM run.
fn prepare_request_video_embeddings(
    model: &LoadedModel,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    videos: &[crate::server::media::ResolvedVideo],
    image_soft_tokens: Option<usize>,
    video_knobs: crate::multimodal::video::VideoFrameKnobs,
) -> Result<Option<InputEmbeddings>> {
    use crate::multimodal::video;

    if let LoadedModel::InklingVLM(inkling) = model {
        // Inkling samples adjacent timestamped pairs rather than independent
        // frames, and caps a request at sixteen pairs. A frame-count knob
        // would fight that pairing, so `video_knobs` deliberately stops here.
        let prompt_layout = crate::vlm_runtime::InklingVideoPromptLayout::Structured(
            crate::vlm_runtime::resolve_inkling_prompt_token_ids(tokenizer)?,
        );
        return prepare_inkling_video_embeddings(
            inkling,
            tokenizer,
            prompt_tokens,
            images,
            videos,
            prompt_layout,
        );
    }

    // Encoder-free Gemma 4 Unified routes to its own video path (issue #164):
    // per-frame patches scatter into video_token_id placeholders rather than
    // through the ViT image tower.
    if let LoadedModel::Gemma4Unified(unified) = model {
        return prepare_gemma4_unified_video_embeddings(
            unified,
            prompt_tokens,
            images,
            videos,
            image_soft_tokens,
            video_knobs,
        );
    }

    if let LoadedModel::LlavaOnevisionVLM(onevision) = model {
        let clips = crate::server::video_decode::decode_request_videos(
            videos,
            video_knobs,
            &crate::server::media::request_video_decode_budget(),
            video::FramePixelTarget::NONE,
        )?;
        let stills = if images.is_empty() {
            Vec::new()
        } else {
            decode_request_images(images)?
        };
        return crate::multimodal::llava_onevision::prepare_media(
            onevision,
            prompt_tokens,
            &stills,
            &clips,
        )
        .map(Some);
    }

    // Muse Glimmer (issue #4131): timestamped frame pairs through the
    // two-plane patch kernel, mixed with images in prompt order.
    if let LoadedModel::MuseGlimmerVLM(glimmer) = model {
        if video_knobs != video::VideoFrameKnobs::default()
            || videos.iter().any(|resolved| resolved.fps.is_some())
        {
            tracing::warn!(
                "Muse Glimmer samples video with the fps and frame limit of the checkpoint's \
                 video processor; per-video fps and the frame-count options are ignored"
            );
        }
        return crate::server::muse_glimmer_video::prepare_muse_glimmer_video_embeddings(
            glimmer,
            tokenizer,
            prompt_tokens,
            images,
            videos,
        );
    }

    // GLM-5 Next (issue #2403): per-temporal-group image blocks with the
    // group's source timestamp, sharing the image placeholder id.
    if let LoadedModel::Glm5NextVLM(glm) = model {
        return prepare_glm5_next_video_embeddings(
            glm,
            tokenizer,
            prompt_tokens,
            images,
            videos,
            video_knobs,
        );
    }

    // Kimi-VL / Kimi-VL 2.5 (kimi_k25) MoonViT 3D video path (issue #551).
    if let LoadedModel::KimiVL(kimi) = model {
        return prepare_kimi_vl_video_embeddings(kimi, prompt_tokens, images, videos, video_knobs);
    }

    // LFM3-Omni: the same collection of the LFM3-VL video path plus optional
    // image frames and speech, and the Omni index-sum timestamps (issue #3216).
    if let LoadedModel::Lfm3Omni(omni) = model {
        return prepare_lfm3_omni_embeddings(
            omni,
            tokenizer,
            prompt_tokens,
            images,
            videos,
            &[],
            video_knobs,
        );
    }

    // LFM3-VL: pre-sampled frames with the reference's own count rule and
    // per-temporal-group timestamp markers (issue #3208).
    if let LoadedModel::Lfm3VL(lfm3) = model {
        return prepare_lfm3_vl_video_embeddings(
            lfm3,
            tokenizer,
            prompt_tokens,
            images,
            videos,
            video_knobs,
        );
    }

    // Qwen-VL video path (issue #1166): shared image/video patchifier,
    // prompt-order placeholder expansion, and exact scatter cardinality.
    if let Some(qwen) = crate::vlm_runtime::qwen_video_runtime(model) {
        return prepare_qwen_vl_video_embeddings(
            qwen,
            tokenizer,
            prompt_tokens,
            images,
            videos,
            video_knobs,
        );
    }

    let gemma4_vl = match model {
        LoadedModel::Gemma4VLM(model) => model,
        _ => {
            // Backstop, not the refusal a caller normally meets. An
            // image-capable checkpoint without a native video path has its
            // clip rewritten into ordered frame images at the HTTP boundary
            // (issue #1322), so its request arrives here with no videos at
            // all. Reaching this arm means a route skipped
            // `expand_video_parts_to_frames`, which is a wiring bug rather
            // than a client error.
            return Err(anyhow!(
                "native video input is only supported by Inkling, Gemma 4, Kimi-VL, and Qwen-VL \
                 VLM models in this build; every other vision model is served by the \
                 video-to-frames fallback, which did not run for this request"
            ));
        }
    };

    // Decode each video honoring the per-video FPS override when supplied;
    // otherwise fall back to `multimodal::video::DEFAULT_FPS`.
    //
    // every `ResolvedVideo` carries a [`VideoSource`] handle
    // on Unix this is fd-backed, so the call to `load_video_source` reads
    // from the open file description the resolver already validated. ffmpeg
    // never re-opens the canonical path, so an attacker cannot win the
    // canonicalise → ffmpeg-open swap race even with write access to an
    // allowlist directory.
    // `process_videos` takes no target count: it samples each clip down to the
    // processor's own `video_num_frames` (32 for the shipped checkpoint). A
    // `--video-num-frames` larger than that cap therefore cannot be honored on
    // this arm, so clamp it before decoding instead of decoding frames the
    // sampler is about to drop, and report the clamp rather than truncating
    // silently (issue #2399).
    let processor_frame_cap = gemma4_vl.processor.video_num_frames;
    let clamped_knobs = video_knobs.clamped_to_processor_cap(processor_frame_cap);
    if clamped_knobs.num_frames != video_knobs.num_frames {
        tracing::warn!(
            requested_frames = video_knobs.num_frames,
            processor_frame_cap,
            effective_frames = clamped_knobs.num_frames,
            "--video-num-frames exceeds the Gemma 4 processor frame cap for this \
             checkpoint; the request is clamped to processor_frame_cap frames per clip"
        );
    }
    let effective_knobs = clamped_knobs;

    // The Gemma 4 processor resizes every frame to its own fixed soft-token
    // budget, so frames decode at source size; the request budget still bounds
    // the total (#3879).
    let decoded_videos = crate::server::video_decode::decode_request_videos(
        videos,
        effective_knobs,
        &crate::server::media::request_video_decode_budget(),
        video::FramePixelTarget::NONE,
    )?;
    let fps_per_video: Vec<f64> = videos
        .iter()
        .map(|resolved| resolved.fps.unwrap_or(video::DEFAULT_FPS))
        .collect();

    // Optional companion images (e.g. user passes both image_url and video_url).
    let decoded_images: Vec<image::DynamicImage> = if images.is_empty() {
        Vec::new()
    } else {
        decode_request_images(images)?
    };

    // Companion still images honor the per-request budget; the video frames keep
    // their own (smaller) per-frame budget, which `--image-soft-tokens` and the
    // `image_url` fields deliberately do not touch.
    let processed_images = gemma4_vl
        .processor
        .preprocess_with_budget(&decoded_images, image_soft_tokens);
    let image_soft_token_counts: Vec<usize> = processed_images
        .iter()
        .map(|img| img.num_soft_tokens)
        .collect();

    let processed_videos = gemma4_vl
        .processor
        .process_videos(&decoded_videos, Some(&fps_per_video));

    // Per-video soft-token-per-frame matrix, matching
    // `commands/generate_vlm::compute_gemma4_video_embeddings`.
    let video_frame_tokens: Vec<Vec<usize>> = processed_videos
        .iter()
        .map(|v| vec![v.num_soft_tokens_per_frame; v.num_frames()])
        .collect();

    // The CLI path uses `i32::MIN` as a sentinel that cannot appear in a
    // tokenised prompt so the placeholder-replace branch of
    // `expand_gemma4_video_tokens` is bypassed and the function takes its
    // "splice after BOS" fallback. Server callers behave the same way today
    // because chat templates do not yet emit a real video token id; future
    // template upgrades that introduce one can pass the proper value via
    // `vlm_runtime::expand_gemma4_video_tokens` directly.
    let video_token_sentinel = i32::MIN;

    if decoded_images.is_empty() {
        crate::vlm_runtime::expand_gemma4_video_tokens(
            prompt_tokens,
            video_token_sentinel,
            gemma4_vl.image_token_id,
            gemma4_vl.boi_token_id,
            gemma4_vl.eoi_token_id,
            &video_frame_tokens,
        )?;
    } else {
        crate::vlm_runtime::expand_gemma4_image_tokens_pub(
            prompt_tokens,
            gemma4_vl.image_token_id,
            gemma4_vl.boi_token_id,
            gemma4_vl.eoi_token_id,
            &image_soft_token_counts,
        )?;
        crate::vlm_runtime::expand_gemma4_video_tokens(
            prompt_tokens,
            video_token_sentinel,
            gemma4_vl.image_token_id,
            gemma4_vl.boi_token_id,
            gemma4_vl.eoi_token_id,
            &video_frame_tokens,
        )?;
    }

    let input_ids_arr =
        mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let embeddings = gemma4_vl.get_input_embeddings_with_videos(
        &input_ids_arr,
        &processed_images,
        &processed_videos,
    );

    Ok(Some(embeddings))
}

/// Resolve server `video_url` inputs into Inkling's adjacent-frame temporal
/// slots. The fd-backed decode boundary is identical to the other server video
/// families, so canonical-path validation cannot be raced after admission.
///
/// `prompt_layout` is `Structured` for every chat-rendered prompt (the server
/// and `mlxcel generate`'s template render) and `Plain` for `mlxcel generate
/// --no-chat-template`, whose prompt has no message parts (issue #2173).
pub(crate) fn prepare_inkling_video_embeddings(
    inkling: &crate::vision::InklingVlModel,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    videos: &[crate::server::media::ResolvedVideo],
    prompt_layout: crate::vlm_runtime::InklingVideoPromptLayout,
) -> Result<Option<InputEmbeddings>> {
    use crate::multimodal::video;

    if !video::ffmpeg_available() {
        return Err(anyhow!(
            "Video input requires `ffmpeg` on PATH. Install ffmpeg (e.g. `brew install ffmpeg` \
             on macOS or `apt install ffmpeg` on Linux) and retry."
        ));
    }

    let inputs = videos
        .iter()
        .map(|resolved| video::InklingVideoInput {
            source: &resolved.source,
            target_fps: resolved.fps.unwrap_or(video::DEFAULT_FPS),
        })
        .collect::<Vec<_>>();
    let decoded_videos = video::load_inkling_video_pairs(
        &inputs,
        video::INKLING_MAX_VIDEO_PAIRS,
        &video::VideoLimits::from_env(),
    )
    .map_err(|error| anyhow!("Failed to load Inkling video request: {error}"))?;
    let sampled_frame_count = decoded_videos
        .iter()
        .map(|clip| clip.sampled_frame_count)
        .sum::<usize>();
    let decoded_frame_count = decoded_videos
        .iter()
        .map(|clip| clip.frames.len())
        .sum::<usize>();
    tracing::info!(
        "Inkling video request: planned {} sampled frame(s) and decoded {} unique selected frame(s) across {} clip(s)",
        sampled_frame_count,
        decoded_frame_count,
        videos.len(),
    );
    for (clip, decoded) in decoded_videos.iter().enumerate() {
        tracing::debug!(
            clip,
            sampled_frames = decoded.sampled_frame_count,
            pairs = ?decoded.pairs,
            timestamps_s = ?decoded.timestamps,
            "Inkling video clip plan"
        );
    }
    let decoded_images = if images.is_empty() {
        Vec::new()
    } else {
        decode_request_images(images)?
    };
    let (embeddings, stats) = crate::vlm_runtime::compute_inkling_video_embeddings(
        inkling,
        prompt_tokens,
        &decoded_images,
        &decoded_videos,
        prompt_layout,
        |text, add_special| {
            tokenizer.encode(text, add_special).map(|tokens| {
                tokens
                    .into_iter()
                    .map(|token| token as i32)
                    .collect::<Vec<_>>()
            })
        },
    )?;
    tracing::info!(
        video_pairs = stats.video_pairs,
        media_blocks = stats.image_blocks,
        image_tokens = stats.total_image_tokens,
        "Inkling video request prepared"
    );
    Ok(Some(embeddings))
}

/// Decode `videos` with the GLM-5 Next reference frame picker
/// ([`crate::vision::processors::glm5_next::Glm5NextProcessor::sample_video_frame_indices`])
/// and build the merged image + video embeddings (issue #2403).
fn prepare_glm5_next_video_embeddings(
    glm: &crate::vision::Glm5NextVLModel,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    videos: &[crate::server::media::ResolvedVideo],
    video_knobs: crate::multimodal::video::VideoFrameKnobs,
) -> Result<Option<InputEmbeddings>> {
    use crate::multimodal::glm5_next_prompt::compute_glm5_next_media_embeddings;

    let clips = crate::server::video_decode::decode_glm5_next_clips(
        &glm.processor,
        videos,
        video_knobs,
        &crate::server::media::request_video_decode_budget(),
    )?;
    tracing::info!(
        "GLM-5 Next video request: decoded {} video(s) ({} total frames after sampling)",
        clips.len(),
        clips.iter().map(|c| c.frames.len()).sum::<usize>()
    );
    let decoded_images = if images.is_empty() {
        Vec::new()
    } else {
        decode_request_images(images)?
    };
    // A tokenizer failure on a timestamp would silently drop its tokens and
    // shift the prompt away from the reference, so it fails the request.
    let mut encode_error: Option<String> = None;
    let prepared =
        compute_glm5_next_media_embeddings(glm, prompt_tokens, &decoded_images, &clips, |text| {
            match tokenizer.encode(text, false) {
                Ok(ids) => ids.into_iter().map(|id| id as i32).collect(),
                Err(err) => {
                    encode_error.get_or_insert_with(|| format!("{text:?}: {err}"));
                    Vec::new()
                }
            }
        });
    if let Some(err) = encode_error {
        return Err(anyhow!(
            "GLM-5 Next video request: failed to tokenize prompt text {err}"
        ));
    }
    let (embeddings, stats) = prepared?;
    tracing::info!(
        image_tokens = stats.total_image_tokens,
        video_tokens = stats.total_video_tokens,
        "GLM-5 Next video request prepared"
    );
    Ok(Some(embeddings))
}

/// Resolve `videos` into Kimi-VL / Kimi-VL 2.5 (`kimi_k25`) MoonViT video
/// embeddings (issue #551).
///
/// Mirrors [`prepare_request_video_embeddings`]'s decode/ffmpeg handling: probes
/// for ffmpeg, decodes each video through its fd-backed [`VideoSource`] (no
/// canonicalize -> ffmpeg-open TOCTOU window), decodes any companion images,
/// then routes both through the shared
/// [`crate::vlm_runtime::compute_kimi_vl_media_embeddings`] helper. That helper
/// patchifies per frame, builds the mixed `(t, h, w)` / `(h, w)` media-grid
/// list, expands `<|media_pad|>` placeholders in media order, and runs the
/// MoonViT tower with the temporal position embedding + temporal pooling.
fn prepare_kimi_vl_video_embeddings(
    kimi: &crate::vision::KimiVLModel,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    videos: &[crate::server::media::ResolvedVideo],
    video_knobs: crate::multimodal::video::VideoFrameKnobs,
) -> Result<Option<InputEmbeddings>> {
    // Decode each video honouring the per-video FPS override when supplied;
    // otherwise fall back to `multimodal::video::DEFAULT_FPS` (2.0 fps). The
    // fd-backed source means ffmpeg reads the open file description the resolver
    // already validated. Frames larger than MoonViT's token budget downscale
    // while they decode (#3879).
    let decoded_videos = crate::server::video_decode::decode_kimi_vl_videos(
        &kimi.processor,
        videos,
        video_knobs,
        &crate::server::media::request_video_decode_budget(),
    )?;

    // Optional companion images (e.g. user passes both image_url and video_url).
    let decoded_images: Vec<image::DynamicImage> = if images.is_empty() {
        Vec::new()
    } else {
        decode_request_images(images)?
    };

    let (embeddings, _stats) = crate::vlm_runtime::compute_kimi_vl_media_embeddings(
        kimi,
        prompt_tokens,
        &decoded_images,
        &decoded_videos,
    )?;

    Ok(Some(embeddings))
}

/// Resolve `videos` into Qwen-VL video embeddings (issue #1166).
///
/// Uses the same fd-backed decode path as Gemma/Kimi and the same shared Qwen
/// media helper as the CLI. The Qwen processor's `processor_config.json`
/// controls default FPS and frame bounds; requests that would exceed
/// `max_frames` are rejected before generation instead of silently clamped.
fn prepare_qwen_vl_video_embeddings(
    qwen: &dyn crate::qwen_vl::QwenVlRuntime,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    videos: &[crate::server::media::ResolvedVideo],
    video_knobs: crate::multimodal::video::VideoFrameKnobs,
) -> Result<Option<InputEmbeddings>> {
    let info = qwen.prompt_info();
    let sampled_videos = crate::server::video_decode::decode_qwen_vl_videos(
        info.processor,
        videos,
        video_knobs,
        &crate::server::media::request_video_decode_budget(),
    )?;

    let total_frames: usize = sampled_videos
        .iter()
        .map(|sampled| sampled.frames.len())
        .sum();
    tracing::info!(
        "Qwen-VL video request: decoded {} video(s) ({} total frames after sampling)",
        sampled_videos.len(),
        total_frames
    );

    let decoded_images: Vec<image::DynamicImage> = if images.is_empty() {
        Vec::new()
    } else {
        decode_request_images(images)?
    };

    qwen_vl_embeddings_from_sampled_videos(
        qwen,
        tokenizer,
        prompt_tokens,
        &decoded_images,
        sampled_videos,
    )
    .map(Some)
}

/// Seconds of source video per temporal grid of each sampled clip, in clip
/// order: `temporal_patch_size / sampled fps`, the Qwen2.5-VL reference
/// processor's `second_per_grid_ts` (Blaizzy/mlx-vlm#2760).
///
/// The rate is the one the sampler achieved ([`SampledVideo::sampled_fps`]),
/// not the one the request asked for: frame rounding, the policy bounds and
/// the `num_frames` knob (#3204) all encode a frame count other than
/// `duration * requested fps`, and the encoded frames are what the positions
/// describe.
///
/// `None` for a family that renders per-group `<t seconds>` markers
/// (`video_timestamps`, the Qwen3-VL family): its real time is in the text,
/// and each temporal group is positioned on its own.
///
/// [`SampledVideo::sampled_fps`]: crate::multimodal::video::SampledVideo::sampled_fps
fn qwen_vl_video_second_per_grid(
    video_timestamps: bool,
    temporal_patch_size: usize,
    sampled_videos: &[crate::multimodal::video::SampledVideo],
) -> Result<Option<Vec<f32>>> {
    if video_timestamps {
        return Ok(None);
    }
    sampled_videos
        .iter()
        .enumerate()
        .map(|(idx, sampled)| {
            let sampled_fps = sampled
                .sampled_fps()
                .map_err(|err| anyhow!("Qwen-VL video {idx}: {err}"))?;
            let second_per_grid =
                crate::qwen_vl::qwen_video_second_per_grid(sampled_fps, temporal_patch_size)
                    .map_err(|err| anyhow!("Qwen-VL video {idx}: {err}"))?;
            tracing::info!(
                "Qwen-VL video {idx}: {} of {} frame(s) at {} fps, sampled fps {sampled_fps}, \
                 second_per_grid {second_per_grid}",
                sampled.frame_indices.len(),
                sampled.total_frames,
                sampled.source_fps
            );
            Ok(second_per_grid)
        })
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

/// Everything [`prepare_qwen_vl_video_embeddings`] does once the clips are
/// sampled: derive the per-clip timing the family needs and compute the
/// embeddings. Split out so the timing hand-off is testable without ffmpeg.
fn qwen_vl_embeddings_from_sampled_videos(
    qwen: &dyn crate::qwen_vl::QwenVlRuntime,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &mut Vec<i32>,
    decoded_images: &[image::DynamicImage],
    sampled_videos: Vec<crate::multimodal::video::SampledVideo>,
) -> Result<InputEmbeddings> {
    let info = qwen.prompt_info();

    // Qwen2.5-VL spaces a video's temporal positions by real time; the flat
    // families that do not simply ignore this in the runtime.
    let second_per_grid = qwen_vl_video_second_per_grid(
        info.video_timestamps,
        info.processor.temporal_patch_size,
        &sampled_videos,
    )?;

    let mut decoded_videos: Vec<Vec<image::DynamicImage>> =
        Vec::with_capacity(sampled_videos.len());
    let mut sampled_timing: Vec<(Vec<usize>, f64)> = Vec::with_capacity(sampled_videos.len());
    for sampled in sampled_videos {
        sampled_timing.push((sampled.frame_indices, sampled.source_fps));
        decoded_videos.push(sampled.frames);
    }

    // Qwen3-VL renders a `<t seconds>` marker before each temporal group; the
    // times come from the frames the sampler actually kept (#2402).
    let group_seconds: Vec<Vec<f64>> = if info.video_timestamps {
        let temporal_patch_size = info.processor.temporal_patch_size;
        sampled_timing
            .iter()
            .zip(&decoded_videos)
            .map(|((indices, source_fps), frames)| {
                let grid_t = frames.len().div_ceil(temporal_patch_size.max(1));
                crate::qwen_vl::qwen_video_group_timestamps(
                    indices,
                    *source_fps,
                    temporal_patch_size,
                    grid_t,
                )
            })
            .collect::<Result<_>>()?
    } else {
        Vec::new()
    };
    let encode_text = |text: &str| -> Result<Vec<i32>> {
        let ids = tokenizer
            .encode(text, false)
            .map_err(|err| anyhow!("Failed to tokenize Qwen-VL video timestamp: {err}"))?;
        Ok(ids.into_iter().map(|id| id as i32).collect())
    };
    let timestamps = info
        .video_timestamps
        .then_some(crate::vlm_runtime::QwenVideoTimestamps {
            group_seconds: &group_seconds,
            encode_text: &encode_text,
        });

    let (embeddings, _stats) = crate::vlm_runtime::compute_qwen_vl_media_embeddings(
        qwen,
        prompt_tokens,
        decoded_images,
        &decoded_videos,
        timestamps.as_ref(),
        second_per_grid.as_deref(),
        None,
        None,
        None,
    )?;

    Ok(embeddings)
}

/// Decode and prepare an LFM3-VL request that carries one or more `video_url`
/// clips (issue #3208).
///
/// Each clip is sampled with the reference's own rule
/// ([`crate::vision::processors::lfm3_vl::sample_frame_indices`]), resized and
/// patchified in the LFM3 order, and its `<|video|>` placeholder is expanded
/// into one timestamped block per temporal group. Companion images, when
/// present, are processed and merged first, matching the reference model's
/// `get_input_embeddings` order.
#[allow(clippy::too_many_arguments)]
fn prepare_lfm3_vl_video_embeddings(
    model: &crate::vision::Lfm3VlModel,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    videos: &[crate::server::media::ResolvedVideo],
    video_knobs: crate::multimodal::video::VideoFrameKnobs,
) -> Result<Option<InputEmbeddings>> {
    use crate::vision::processors::lfm3_vl::group_seconds;

    let sampled = crate::server::video_decode::decode_lfm3_clips(
        &model.processor,
        videos,
        video_knobs,
        &crate::server::media::request_video_decode_budget(),
        "LFM3-VL",
    )?;

    // Images first, then videos, exactly like the reference merge order.
    let image_pixels = if images.is_empty() {
        None
    } else {
        let decoded = decode_request_images(images)?;
        let (pixel_values, grid_thw) = model
            .processor
            .preprocess_images(&decoded)
            .map_err(anyhow::Error::msg)?;
        crate::multimodal::lfm3_vl_prompt::expand_lfm3_vl_image_tokens(
            prompt_tokens,
            model.image_token_id,
            &grid_thw,
            model.spatial_merge_size,
        )?;
        Some(crate::vision::lfm3_vl::Lfm3VlPixels {
            pixel_values,
            grid_thw,
        })
    };

    let temporal_patch_size = model.processor.temporal_patch_size();
    let timing: Vec<(Vec<usize>, f64)> = sampled
        .iter()
        .map(|clip| (clip.frame_indices.clone(), clip.source_fps))
        .collect();
    let frame_groups: Vec<Vec<image::DynamicImage>> =
        sampled.into_iter().map(|clip| clip.frames).collect();
    let (video_pixels, video_grids) = model
        .processor
        .preprocess_videos(&frame_groups)
        .map_err(anyhow::Error::msg)?;
    let seconds: Vec<Vec<f64>> = timing
        .iter()
        .map(|(indices, fps)| group_seconds(indices, *fps, temporal_patch_size))
        .collect();
    let encode_text = |text: &str| -> Result<Vec<i32>> {
        let ids = tokenizer
            .encode(text, false)
            .map_err(|err| anyhow!("Failed to tokenize LFM3-VL video timestamp: {err}"))?;
        Ok(ids.into_iter().map(|id| id as i32).collect())
    };
    crate::multimodal::lfm3_vl_prompt::expand_lfm3_vl_video_tokens(
        prompt_tokens,
        model.video_token_id,
        model.vision_start_token_id,
        model.vision_end_token_id,
        model.spatial_merge_size,
        &video_grids,
        &seconds,
        encode_text,
    )?;
    let video_pixels = crate::vision::lfm3_vl::Lfm3VlPixels {
        pixel_values: video_pixels,
        grid_thw: video_grids,
    };

    let input_ids = mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let embeddings = model
        .get_input_embeddings(&input_ids, image_pixels.as_ref(), Some(&video_pixels))
        .map_err(anyhow::Error::msg)?;
    Ok(Some(embeddings))
}

/// Prepare an LFM3-Omni request that may carry images, `video_url` clips and one
/// `input_audio` clip in the same prompt (issue #3216).
///
/// Every placeholder gets exactly one vision span pair first
/// ([`wrap_media_tokens`]), then the image runs expand, then the video runs (one
/// timestamped block per temporal group with the Omni index-sum rule), then the
/// speech placeholders expand. The single embedding pass scatters images, videos
/// and projected speech in that order, matching the reference model's
/// `get_input_embeddings`.
///
/// [`wrap_media_tokens`]: crate::vision::processors::lfm3_omni::wrap_media_tokens
#[allow(clippy::too_many_arguments)]
fn prepare_lfm3_omni_embeddings(
    omni: &crate::models::Lfm3OmniModel,
    tokenizer: &MlxcelTokenizer,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    videos: &[crate::server::media::ResolvedVideo],
    audio_data: &[Vec<u8>],
    video_knobs: crate::multimodal::video::VideoFrameKnobs,
) -> Result<Option<InputEmbeddings>> {
    use crate::vision::processors::lfm3_omni as omni_processor;

    if audio_data.len() > 1 {
        anyhow::bail!("LFM3-Omni accepts one audio clip per prompt");
    }

    // Every placeholder inside exactly one span pair. The chat template already
    // wraps, so this is normally a no-op; a raw prompt gains the pair here.
    *prompt_tokens = omni_processor::wrap_media_tokens(
        std::mem::take(prompt_tokens),
        omni.vision_start_token_id(),
        omni.vision_end_token_id(),
        &[
            omni.image_token_id(),
            omni.video_token_id(),
            omni.config.audio.audio_token_id,
        ],
    );

    // Images first, then videos, exactly like the reference merge order.
    let image_pixels = if images.is_empty() {
        None
    } else {
        let decoded = decode_request_images(images)?;
        let (pixel_values, grid_thw) = omni
            .processor
            .preprocess_images(&decoded)
            .map_err(anyhow::Error::msg)?;
        crate::multimodal::lfm3_vl_prompt::expand_lfm3_vl_image_tokens(
            prompt_tokens,
            omni.image_token_id(),
            &grid_thw,
            omni.spatial_merge_size(),
        )?;
        Some(crate::vision::lfm3_vl::Lfm3VlPixels {
            pixel_values,
            grid_thw,
        })
    };

    let video_pixels = if videos.is_empty() {
        None
    } else {
        let sampled = crate::server::video_decode::decode_lfm3_clips(
            omni.processor.vl(),
            videos,
            video_knobs,
            &crate::server::media::request_video_decode_budget(),
            "LFM3-Omni",
        )?;
        let temporal_patch_size = omni.processor.temporal_patch_size();
        let timing: Vec<(Vec<usize>, f64)> = sampled
            .iter()
            .map(|clip| (clip.frame_indices.clone(), clip.source_fps))
            .collect();
        let frame_groups: Vec<Vec<image::DynamicImage>> =
            sampled.into_iter().map(|clip| clip.frames).collect();
        let (pixel_values, video_grids) = omni
            .processor
            .preprocess_videos(&frame_groups)
            .map_err(anyhow::Error::msg)?;
        let seconds: Vec<Vec<f64>> = timing
            .iter()
            .map(|(indices, fps)| omni_processor::group_seconds(indices, *fps, temporal_patch_size))
            .collect();
        let encode_text = |text: &str| -> Result<Vec<i32>> {
            let ids = tokenizer.encode(text, false).map_err(|error| {
                anyhow!("Failed to tokenize LFM3-Omni video timestamp: {error}")
            })?;
            Ok(ids.into_iter().map(|id| id as i32).collect())
        };
        crate::multimodal::lfm3_vl_prompt::expand_lfm3_vl_video_tokens(
            prompt_tokens,
            omni.video_token_id(),
            omni.vision_start_token_id(),
            omni.vision_end_token_id(),
            omni.spatial_merge_size(),
            &video_grids,
            &seconds,
            encode_text,
        )?;
        Some(crate::vision::lfm3_vl::Lfm3VlPixels {
            pixel_values,
            grid_thw: video_grids,
        })
    };

    // One audio clip: log-mel features plus the `<|audio|>` run.
    let media = if audio_data.is_empty() {
        crate::audio::lfm3_audio::SlotMedia::default()
    } else {
        let (samples, sample_rate) =
            crate::audio::feature_extractor::load_wav_from_bytes(&audio_data[0])
                .map_err(|error| anyhow!("WAV decode failed: {error}"))?;
        let samples = crate::audio::whisper_mel::resample_to_16k(&samples, sample_rate);
        let (features, lengths, max_frames) =
            crate::audio::lfm3_audio::features::extract_features(&[samples]);
        let counts: Vec<usize> = lengths
            .iter()
            .map(|&frames| crate::audio::lfm3_audio::features::num_encoder_tokens(frames))
            .collect();
        *prompt_tokens = crate::audio::lfm3_audio::prompt::expand_audio(
            prompt_tokens,
            omni.config.audio.audio_token_id,
            &counts,
        )
        .map_err(anyhow::Error::msg)?;
        let features = mlxcel_core::from_slice_f32(
            &features,
            &[
                1,
                crate::audio::lfm3_audio::config::NUM_MEL_BINS as i32,
                max_frames as i32,
            ],
        );
        crate::audio::lfm3_audio::SlotMedia {
            audio_features: Some(features),
            feature_lengths: lengths,
            audio_out_codes: None,
        }
    };

    let input_ids = mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let embeddings = omni
        .get_input_embeddings(
            &input_ids,
            image_pixels.as_ref(),
            video_pixels.as_ref(),
            &media,
        )
        .map_err(anyhow::Error::msg)?;
    Ok(Some(embeddings))
}

/// Resolve `videos` into Gemma 4 Unified (encoder-free) video embeddings.
///
/// Mirrors [`prepare_request_video_embeddings`]'s decode/ffmpeg handling and
/// the CLI's `compute_gemma4_unified_video_embeddings`, but routes through the
/// unified model's `video_token_id` scatter: each decoded frame is patchified
/// at the per-frame `vision_soft_tokens_per_video_frame` budget, the prompt is
/// expanded into per-frame `<boi> video_token*N <eoi>` runs, and the per-frame
/// soft tokens scatter into `video_token_id` placeholders (issue #164).
///
/// `videos` carry [`crate::multimodal::video::VideoSource`] handles that are
/// fd-backed on Unix, so `load_video_source` reads from the open file
/// description the resolver already validated (no canonicalize → ffmpeg-open
/// TOCTOU window).
fn prepare_gemma4_unified_video_embeddings(
    unified: &crate::vision::Gemma4UnifiedModel,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    videos: &[crate::server::media::ResolvedVideo],
    image_soft_tokens: Option<usize>,
    video_knobs: crate::multimodal::video::VideoFrameKnobs,
) -> Result<Option<InputEmbeddings>> {
    let decoded_videos = crate::server::video_decode::decode_request_videos(
        videos,
        video_knobs,
        &crate::server::media::request_video_decode_budget(),
        crate::multimodal::video::FramePixelTarget::NONE,
    )?;
    // Optional companion images (e.g. user passes both image_url and video_url).
    let processed_images =
        gemma4_unified_server_images(unified, prompt_tokens, images, image_soft_tokens)?;
    let video_frames = gemma4_unified_server_video_frames(unified, prompt_tokens, &decoded_videos)?;

    let input_ids_arr =
        mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let embeddings =
        unified.get_input_embeddings_with_video(&input_ids_arr, &processed_images, &video_frames);

    Ok(Some(embeddings))
}

/// Patchify every decoded frame and expand the prompt's video placeholders.
///
/// Frames stay flat in (video, frame) order so the scatter sees them in the
/// same order as the expanded `video_token_id` placeholders. Shared by the
/// video-only and video+audio worker paths (issue #1349).
fn gemma4_unified_server_video_frames(
    unified: &crate::vision::Gemma4UnifiedModel,
    prompt_tokens: &mut Vec<i32>,
    decoded_videos: &[Vec<image::DynamicImage>],
) -> Result<Vec<crate::vision::processors::gemma4_unified::Gemma4UnifiedImageInput>> {
    let total_decoded_frames: usize = decoded_videos.iter().map(Vec::len).sum();
    let mut video_frames: Vec<crate::vision::processors::gemma4_unified::Gemma4UnifiedImageInput> =
        Vec::with_capacity(total_decoded_frames);
    let mut video_frame_tokens: Vec<Vec<usize>> = Vec::with_capacity(decoded_videos.len());
    for frames in decoded_videos {
        let processed = unified.processor.preprocess_video_frames(frames);
        video_frame_tokens.push(processed.iter().map(|f| f.num_soft_tokens).collect());
        video_frames.extend(processed);
    }

    crate::vlm_runtime::expand_gemma4_unified_video_tokens(
        prompt_tokens,
        unified.video_token_id,
        unified.boi_token_id,
        unified.eoi_token_id,
        &video_frame_tokens,
    )?;
    Ok(video_frames)
}

/// Resolve a Gemma 4 Unified request that carries `video_url` and
/// `input_audio` in the same turn (issue #1349).
///
/// Runs the same per-modality helpers as the single-modality paths and
/// scatters all three through `merge_multimodal`. The video runs splice in
/// after BOS and the audio run lands before the last `<end_of_turn>`, so the
/// two expansions address disjoint placeholder ids and neither clobbers the
/// other.
///
/// **Images must expand before the video frames, and the order is not
/// cosmetic.** `expand_gemma4_image_tokens` counts a placeholder as
/// `image_token_id` *or* `boi_token_id`, and
/// `expand_gemma4_unified_video_tokens` frames every emitted frame with its own
/// `boi_token_id`. Expanding images second would therefore count each video
/// frame as an image placeholder, and the prompt would either fail the image
/// cardinality check with a count the caller cannot explain or, when the counts
/// happen to line up, be expanded against the wrong runs.
fn prepare_gemma4_unified_video_and_audio_embeddings(
    unified: &crate::vision::Gemma4UnifiedModel,
    prompt_tokens: &mut Vec<i32>,
    images: &[Vec<u8>],
    videos: &[crate::server::media::ResolvedVideo],
    audio_data: &[Vec<u8>],
    end_of_turn_token_id: Option<i32>,
    image_soft_tokens: Option<usize>,
    video_knobs: crate::multimodal::video::VideoFrameKnobs,
) -> Result<Option<InputEmbeddings>> {
    // Strict where the audio-only path (`prepare_gemma4_unified_audio_embeddings`)
    // is lenient: that one warns and drops the audio, this one refuses. The
    // difference is what a silent drop would leave behind. By the time this
    // check could fire the prompt's video runs are already the caller's whole
    // question, so answering it from video alone would answer a question the
    // caller did not ask, and nothing in a 200 tells them half their input
    // vanished. `ModelMediaSupport` and `LoadedModel::supports_video_with_audio`
    // key on the model type rather than on which weights loaded, so the HTTP
    // boundary admitted this request and here is the first place that knows.
    if unified.embed_audio.is_none() {
        return Err(anyhow!(
            crate::vision::gemma4_unified::MISSING_AUDIO_EMBEDDER_REFUSAL
        ));
    }

    // Decoded before the videos rather than after them. Everything this call can
    // refuse (a clip count other than one, a waveform the WAV reader rejects) is
    // decided by bytes the client already sent, so running it last would let a
    // few kilobytes of malformed audio spend a full ffmpeg decode of every clip
    // plus a patch projection over every sampled frame before the request is
    // refused. The audio-only path already validates first; this keeps the
    // combined path from being the cheaper way to buy that work.
    let audio_input = gemma4_unified_server_audio_features(unified, audio_data)?;

    let decoded_videos = crate::server::video_decode::decode_request_videos(
        videos,
        video_knobs,
        &crate::server::media::request_video_decode_budget(),
        crate::multimodal::video::FramePixelTarget::NONE,
    )?;
    let processed_images =
        gemma4_unified_server_images(unified, prompt_tokens, images, image_soft_tokens)?;
    let video_frames = gemma4_unified_server_video_frames(unified, prompt_tokens, &decoded_videos)?;
    // Expanded last: the audio run has to follow the image and video runs so
    // the three placeholder streams land in the order `merge_multimodal`
    // scatters them.
    gemma4_unified_server_expand_audio_run(
        unified,
        prompt_tokens,
        audio_input.num_frames,
        end_of_turn_token_id,
    );

    let input_ids_arr =
        mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);
    let embeddings = unified.get_input_embeddings_with_video_and_audio(
        &input_ids_arr,
        &processed_images,
        &video_frames,
        Some(&audio_input.features),
        Some(&audio_input.mask),
    );

    Ok(Some(embeddings))
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_generation_result(
    text: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    elapsed_ms: u64,
    prompt_eval_ms: u64,
    max_tokens: usize,
) -> GenerationResult {
    build_generation_result_with_cache(
        text,
        prompt_tokens,
        completion_tokens,
        elapsed_ms,
        prompt_eval_ms,
        max_tokens,
        0,
    )
}

/// Build a `GenerationResult` with prompt-prefix cache information.
///
/// `cached_tokens` is the number of leading prompt tokens that were satisfied
/// by the KV prefix cache. Pass `0` for non-cached requests.
pub(crate) fn build_generation_result_with_cache(
    text: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    elapsed_ms: u64,
    prompt_eval_ms: u64,
    max_tokens: usize,
    cached_tokens: usize,
) -> GenerationResult {
    let hit_limit = completion_tokens >= max_tokens;
    let finish_reason = if hit_limit { "length" } else { "stop" };

    GenerationResult {
        text,
        prompt_tokens,
        completion_tokens,
        generation_time_ms: elapsed_ms,
        prompt_eval_ms,
        // The decode window: from the first-token instant (`prompt_eval_ms`,
        // stamped when the prefill-sampled token reaches the decode state, or
        // the target prefill's end on a drafted request) to the finish.
        generation_only_ms: elapsed_ms.saturating_sub(prompt_eval_ms),
        // The window opens at the first emitted token, so the remaining N-1
        // tokens are the ones emitted inside it (issue #2938). Every producer
        // of this builder stamps that instant through `StreamingDecodeState`:
        // the batch scheduler (whose first token comes out of prefill, the
        // only producer the `/metrics` histogram records) and the XLA worker
        // decode one token per step after it. The diffusion worker commits a
        // whole block at once, so the rest of its first block was computed
        // before the window opened; its count is a bound on the window's
        // work, not an exact one, and it does not reach the histogram.
        decode_window_tokens: Some(completion_tokens.saturating_sub(1)),
        finish_reason: finish_reason.to_string(),
        // The scheduler and the XLA worker build a result only for a request
        // that ended on its own, except where the scheduler's template says
        // otherwise. The diffusion worker overrides this for a cut-off run.
        ran_to_end: true,
        // The EOS-or-length split this function has always made. A string
        // stop-sequence match cannot be seen from the token counts, so the
        // scheduler overrides this through `finish_stopped_by_word`
        // (issue #1466); every other producer keeps the derived value.
        stop_kind: if hit_limit {
            StopKind::Limit
        } else {
            StopKind::Eos
        },
        logprobs: None,
        cached_tokens,
        // Filled in by the scheduler's `take_generation_result` (#1477); every
        // other producer generates without per-token ids.
        generated_token_ids: Vec::new(),
        // Structured coordinate output is produced only by the Florence-2
        // seq2seq worker, which builds its result directly (issue #1073).
        structured_output: None,
        // Filled in by the scheduler's `take_generation_result` on the three
        // speculative paths (#1314); every other producer decodes classically
        // and has no drafter to report.
        speculative: None,
    }
}

/// Maximum number of unemitted trailing tokens the incremental detokenizer will
/// hold while an incomplete UTF-8 sequence is still forming before it force-emits
/// them (rendering any still-incomplete bytes as U+FFFD replacement characters).
///
/// A legitimate incomplete UTF-8 character is at most four bytes, i.e. at most
/// four byte-fallback `<0xXX>` tokens (or a handful of split byte-level BPE
/// pieces), so this bound is only ever reached on degenerate output that emits
/// an unbounded run of invalid bytes. Capping the held window keeps the
/// per-token decode cost O(window) instead of letting it grow to O(sequence
/// length) on such input.
const MAX_HELD_TOKENS: usize = 32;

/// Incremental, byte-fallback-safe detokenizer for streaming generation.
///
/// Emits only the newly-resolved UTF-8 suffix as each token arrives, holding
/// back incomplete multi-byte sequences (byte-fallback `<0xXX>` tokens and split
/// byte-level BPE pieces) until they form valid UTF-8. This is the canonical
/// detokenizer for the server's streaming responses and is also reused by the
/// offline interactive chat REPL (epic #92 / issue #96) so the two surfaces
/// never diverge.
///
/// ## Incremental windowing (issue #633)
///
/// Rather than re-decoding the entire token history on every token (which is
/// O(N) per token and therefore O(N^2) over a full generation), only a bounded
/// suffix *window* of the history is re-decoded. Two decodes are taken per
/// token, both anchored at the same left boundary `prefix_offset`:
///
/// * `prefix_text = decode(all_ids[prefix_offset..read_offset])` — the text
///   already emitted for the current window.
/// * `new_text = decode(all_ids[prefix_offset..])` — that same text plus the
///   newest, not-yet-emitted tokens.
///
/// Because both decodes share the `prefix_offset` left context, the shared
/// prefix renders identically in each and cancels out, so the emitted delta
/// `new_text[prefix_text.len()..]` is byte-identical to slicing a whole-history
/// decode. This mirrors the mlx-lm `NaiveStreamingDetokenizer`
/// (<https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tokenizer_utils.py>)
/// and the llama.cpp / vLLM incremental detokenizers. `read_offset` only ever
/// advances to a position whose decoded text ends on a complete UTF-8 boundary,
/// so `prefix_text` is always a genuine prefix of `new_text` and the byte slice
/// never splits a multi-byte character.
///
/// This assumes the tokenizer's `decode` does not apply context-sensitive
/// `clean_up_tokenization_spaces` rewriting across the window boundary, which
/// holds for every tokenizer in the supported set (Llama, Qwen, Gemma,
/// DeepSeek, Mixtral, ... all ship `clean_up_tokenization_spaces=false`); it is
/// the same assumption the mlx-lm naive detokenizer makes.
pub struct StreamingDecodeState {
    /// Full running token-id history (prompt followed by generated tokens).
    /// Retained for the window slices and for `finish_truncated`, but never
    /// decoded in full on the hot path.
    all_ids: Vec<u32>,
    /// Left anchor of the re-decode window (token index into `all_ids`). See the
    /// struct-level docs for how the shared-prefix cancellation keeps the
    /// emitted delta byte-identical to a whole-history decode.
    prefix_offset: usize,
    /// Boundary between already-emitted tokens and the newest unemitted tokens
    /// (token index into `all_ids`). Always advanced to a UTF-8-complete
    /// position so it never splits a multi-byte character.
    read_offset: usize,
    generated_text: String,
    completion_tokens: usize,
    first_token_time: Option<Instant>,
}

impl StreamingDecodeState {
    pub fn new(_tokenizer: &MlxcelTokenizer, prompt_tokens: &[i32]) -> Self {
        let all_ids: Vec<u32> = prompt_tokens.iter().map(|&x| x as u32).collect();
        let read_offset = all_ids.len();

        Self {
            all_ids,
            // Anchor the window at the very start so the first generated token's
            // delta carries the full prompt as left context. This makes the
            // first emitted byte identical to slicing a whole-history decode at
            // the prompt boundary (the previous implementation's behaviour),
            // including any leading-space handling at the prompt/generation seam.
            prefix_offset: 0,
            read_offset,
            generated_text: String::new(),
            completion_tokens: 0,
            first_token_time: None,
        }
    }

    /// Decode the token-id window `all_ids[start..end]` to text, tolerating
    /// decode errors by yielding an empty string (matching the previous
    /// `unwrap_or_default` behaviour on the full-history decode).
    fn decode_window(&self, tokenizer: &MlxcelTokenizer, start: usize, end: usize) -> String {
        tokenizer
            .decode(&self.all_ids[start..end], false)
            .unwrap_or_default()
    }

    /// The text newly emittable from the current window: the suffix of
    /// `new_text` past the already-emitted `prefix_text`.
    ///
    /// Normally `prefix_text` is a genuine prefix of `new_text` (the window's
    /// `read_offset` only advances to a UTF-8-complete boundary), so this is a
    /// plain suffix. The fallback covers a decoder that retroactively rewrites
    /// already-emitted text: the `tokenizers` `ByteFallback` decoder renders an
    /// entire consecutive byte-token run as U+FFFD once it holds an incomplete
    /// byte, which can change how an earlier byte in the same run rendered. In
    /// that rare case `strip_prefix` fails; decoding only the un-emitted tail
    /// tokens keeps streaming causal and never panics on a non-char-boundary
    /// slice.
    fn window_delta(
        &self,
        tokenizer: &MlxcelTokenizer,
        prefix_text: &str,
        new_text: &str,
    ) -> String {
        match new_text.strip_prefix(prefix_text) {
            Some(rest) => rest.to_string(),
            None => self.decode_window(tokenizer, self.read_offset, self.all_ids.len()),
        }
    }

    /// Record when the first token existed, if not already stamped. The
    /// classic path stamps through [`on_token`](Self::on_token); the
    /// speculative burst supplies its prefill end instead (issue #1592).
    pub(crate) fn stamp_first_token(&mut self, at: Instant) {
        if self.first_token_time.is_none() {
            self.first_token_time = Some(at);
        }
    }

    pub fn on_token(&mut self, token_id: i32, tokenizer: &MlxcelTokenizer) -> Option<String> {
        if self.first_token_time.is_none() {
            self.first_token_time = Some(Instant::now());
        }
        self.completion_tokens += 1;
        self.all_ids.push(token_id as u32);

        // Re-decode only the bounded suffix window (see struct docs). Both
        // decodes share the `prefix_offset` left context so the shared prefix
        // cancels out and the delta is byte-identical to a whole-history decode.
        let prefix_text = self.decode_window(tokenizer, self.prefix_offset, self.read_offset);
        let new_text = self.decode_window(tokenizer, self.prefix_offset, self.all_ids.len());

        // Hold back an incomplete trailing UTF-8 sequence: a byte-fallback or
        // byte-level piece that only decodes to U+FFFD until the completing
        // token arrives. Emitting it now would corrupt the stream because the
        // byte offset shifts when the replacement character resolves into a
        // shorter real character. The window is re-decoded on the next token, so
        // nothing is lost by waiting.
        //
        // `MAX_HELD_TOKENS` force-emits on degenerate output that never
        // completes a sequence, bounding the held window (and thus the per-token
        // decode cost). A legitimate incomplete character never spans that many
        // tokens.
        let force = self.all_ids.len().saturating_sub(self.read_offset) >= MAX_HELD_TOKENS;
        if new_text.len() <= prefix_text.len() || (!force && new_text.ends_with('\u{FFFD}')) {
            return None;
        }

        let delta = self.window_delta(tokenizer, &prefix_text, &new_text);
        self.prefix_offset = self.read_offset;
        self.read_offset = self.all_ids.len();
        if delta.is_empty() {
            return None;
        }
        self.generated_text.push_str(&delta);
        Some(delta)
    }

    /// The text so far as it would read with `provisional` after the committed
    /// tokens. Changes nothing; only the open window is decoded, so a preview
    /// does not cost more as the committed text grows.
    ///
    /// Used by: the replacement previews of `diffusion_worker_stream`, and
    /// [`Self::provisional_text`].
    pub(crate) fn preview(&mut self, provisional: &[i32], tokenizer: &MlxcelTokenizer) -> String {
        let committed = self.all_ids.len();
        self.all_ids.extend(provisional.iter().map(|&id| id as u32));
        let prefix_text = self.decode_window(tokenizer, self.prefix_offset, self.read_offset);
        let new_text = self.decode_window(tokenizer, self.prefix_offset, self.all_ids.len());
        let delta = self.window_delta(tokenizer, &prefix_text, &new_text);
        self.all_ids.truncate(committed);
        format!("{}{delta}", self.generated_text)
    }

    /// The text a block-decoding engine's `snapshot` (the committed ids, then
    /// the ones still being decoded) adds to what [`Self::on_token`] returned
    /// so far, without an incomplete last character.
    ///
    /// Used by: `--diffusing` of `mlxcel generate`.
    pub fn provisional_text(&mut self, snapshot: &[i32], tokenizer: &MlxcelTokenizer) -> String {
        let provisional = snapshot.get(self.completion_tokens..).unwrap_or_default();
        let text = self.preview(provisional, tokenizer);
        text[self.generated_text.len()..]
            .trim_end_matches('\u{FFFD}')
            .to_owned()
    }

    /// Tokens committed through [`Self::on_token`].
    pub(crate) fn committed_tokens(&self) -> usize {
        self.completion_tokens
    }

    /// Flush any remaining windowed text (including an unresolved trailing
    /// incomplete sequence) at the end of generation, returning the flushed
    /// delta so streaming callers can emit it as one final token event.
    ///
    /// This return value is load-bearing: `on_token` holds back the WHOLE window
    /// while its tail is an incomplete UTF-8 sequence (a single token can carry
    /// complete text plus a trailing incomplete byte), so if generation stops on
    /// such a token the complete text is still buffered here. A streaming caller
    /// that ignores the return would append it to `generated_text` (seen by the
    /// non-streaming `result.text`) but never send it to the client. Every
    /// streaming finish site must forward this delta before its `Done`/end event.
    ///
    /// Unlike [`Self::on_token`], the trailing-U+FFFD guard is not applied: any
    /// bytes that never completed a UTF-8 sequence are emitted here as U+FFFD
    /// replacement characters so that the streamed output matches a
    /// whole-history decode. The window prefix ended on a complete boundary, so
    /// `prefix_text` is a genuine prefix of `new_text` and the slice is safe.
    #[must_use = "the flushed tail must be streamed to the client, not dropped"]
    pub fn flush(&mut self, tokenizer: &MlxcelTokenizer) -> Option<String> {
        let prefix_text = self.decode_window(tokenizer, self.prefix_offset, self.read_offset);
        let new_text = self.decode_window(tokenizer, self.prefix_offset, self.all_ids.len());
        let flushed = if new_text.len() > prefix_text.len() {
            let delta = self.window_delta(tokenizer, &prefix_text, &new_text);
            self.generated_text.push_str(&delta);
            (!delta.is_empty()).then_some(delta)
        } else {
            None
        };
        self.prefix_offset = self.all_ids.len();
        self.read_offset = self.all_ids.len();
        flushed
    }

    #[allow(dead_code)]
    pub(crate) fn finish(
        self,
        start: Instant,
        prompt_token_count: usize,
        max_tokens: usize,
    ) -> GenerationResult {
        self.finish_with_cache(start, prompt_token_count, max_tokens, 0)
    }

    /// Like [`finish`] but records how many prompt tokens were served from
    /// the KV prefix cache.
    pub(crate) fn finish_with_cache(
        self,
        start: Instant,
        prompt_token_count: usize,
        max_tokens: usize,
        cached_tokens: usize,
    ) -> GenerationResult {
        let elapsed_ms = start.elapsed().as_millis() as u64;
        let prompt_eval_ms = self
            .first_token_time
            .map(|t| (t - start).as_millis() as u64)
            .unwrap_or(elapsed_ms);

        build_generation_result_with_cache(
            self.generated_text,
            prompt_token_count,
            self.completion_tokens,
            elapsed_ms,
            prompt_eval_ms,
            max_tokens,
            cached_tokens,
        )
    }

    /// Like [`finish`](Self::finish) but truncates the accumulated text to
    /// `keep_bytes` first.
    ///
    /// The OpenXLA serve worker (issue #449 M3 Stage 2d) uses this when a stop
    /// string matches: streaming already stopped at `keep_bytes` (the stop
    /// string and everything after it were withheld), so truncating here keeps
    /// the non-streaming `result.text` consistent with what was streamed.
    /// `keep_bytes` counts whole emitted pieces and so lands on a char boundary;
    /// it is floored to the nearest boundary defensively rather than panicking.
    #[cfg(feature = "xla-iree")]
    pub(crate) fn finish_truncated(
        self,
        keep_bytes: usize,
        start: Instant,
        prompt_token_count: usize,
        max_tokens: usize,
    ) -> GenerationResult {
        self.finish_truncated_with_cache(keep_bytes, start, prompt_token_count, max_tokens, 0)
    }

    /// [`finish_truncated`](Self::finish_truncated) with the prompt-prefix cache
    /// count, for the MLX scheduler (issue #1466), which reports
    /// `usage.cached_tokens` on every finish.
    pub(crate) fn finish_truncated_with_cache(
        mut self,
        keep_bytes: usize,
        start: Instant,
        prompt_token_count: usize,
        max_tokens: usize,
        cached_tokens: usize,
    ) -> GenerationResult {
        if keep_bytes < self.generated_text.len() {
            let mut cut = keep_bytes;
            while cut > 0 && !self.generated_text.is_char_boundary(cut) {
                cut -= 1;
            }
            self.generated_text.truncate(cut);
        }
        self.finish_with_cache(start, prompt_token_count, max_tokens, cached_tokens)
    }

    /// Finish a request that a string stop sequence ended (issue #1466):
    /// truncate the accumulated text to the bytes that actually reached the
    /// client, then stamp the finish as a stop-word match.
    ///
    /// The wire `finish_reason` is forced to `"stop"` even when the stop string
    /// completed on the last budgeted token, because the request did not run out
    /// of budget: it was ended by the caller's own stop string, and reporting
    /// `"length"` would tell an OpenAI client to continue.
    pub(crate) fn finish_stopped_by_word(
        self,
        word: String,
        keep_bytes: usize,
        start: Instant,
        prompt_token_count: usize,
        max_tokens: usize,
        cached_tokens: usize,
    ) -> GenerationResult {
        let mut result = self.finish_truncated_with_cache(
            keep_bytes,
            start,
            prompt_token_count,
            max_tokens,
            cached_tokens,
        );
        result.finish_reason = "stop".to_string();
        result.stop_kind = StopKind::Word(word);
        result
    }
}

#[cfg(test)]
#[path = "model_worker_tests.rs"]
mod tests;

/// The mode a server decodes a loaded Nemotron-Labs-Diffusion model in: the
/// `--generation-mode` flag, else the checkpoint's `default_generation_mode`.
/// Startup validated the flag, so an unparsable one cannot reach here; it
/// falls back to the checkpoint default.
fn nld_serve_mode(
    model: &crate::models::NemotronLabsDiffusionModel,
    generation_mode: Option<&str>,
) -> crate::models::nemotron_labs_diffusion::NldGenerationMode {
    generation_mode
        .and_then(|mode| {
            crate::models::nemotron_labs_diffusion::NldGenerationMode::parse(mode).ok()
        })
        .unwrap_or_else(|| model.default_generation_mode())
}

/// The mode a server decodes a loaded MIR model in: the `--generation-mode`
/// flag, which startup validated, else `ar`.
fn mir_serve_mode(
    generation_mode: Option<&str>,
) -> crate::models::nemotron_labs_diffusion::NldGenerationMode {
    use crate::models::nemotron_labs_diffusion::NldGenerationMode;
    generation_mode
        .and_then(|mode| NldGenerationMode::parse(mode).ok())
        .unwrap_or(NldGenerationMode::Ar)
}
