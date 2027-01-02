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

//! Server startup pipeline shared by `mlxcel serve` and `mlxcel-server`.
//!
//! This module keeps process-level side effects such as tracing initialization,
//! chat-template resolution, model warmup, and socket binding out of
//! `server/mod.rs` so the server root can focus on shared types and state.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};

use crate::SamplingConfig;
use crate::distributed::pipeline::{
    ElasticPpConfig, RemoteStageServiceConfig, RemoteStageServiceHandle,
    resolve_in_process_pipeline_num_layers,
};
use crate::distributed::{
    ClusterAuth, ClusterConfig, ClusterDiscoveryMode, ClusterInitPlan, ClusterInitRequest,
    ClusterSecretSources, NodeRegistry, NodeRole, TransportBackend, plan_cluster,
    resolve_model_shard_plan, shard_config_from_cli, validate_supported_runtime, write_plan_toml,
};

#[cfg(feature = "webui")]
use super::app::create_app_with_secured_ui;
use super::batch::BatchObservability;
use super::state::ModelMediaSupport;
use super::{
    AppState, BatchMetrics, ChatTemplateProcessor, ModelProvider, PipelineParallelRuntimeConfig,
    ServerConfig, ServerGenerateOptions, create_app,
};

#[cfg(feature = "webui")]
use std::io::IsTerminal;

#[cfg(feature = "webui")]
#[derive(Clone)]
pub(crate) struct WebUiTerminalSecret(String);

#[cfg(feature = "webui")]
impl std::fmt::Debug for WebUiTerminalSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WebUiTerminalSecret(<redacted>)")
    }
}

#[cfg(feature = "webui")]
impl WebUiTerminalSecret {
    fn new(secret: String) -> Self {
        Self(secret)
    }

    fn expose_once(&self) {
        #[cfg(unix)]
        {
            use std::io::Write;
            if let Ok(mut tty) = std::fs::OpenOptions::new().write(true).open("/dev/tty") {
                let _ = writeln!(tty, "mlxcel WebUI session key (shown once): {}", self.0);
                return;
            }
        }
        if std::io::stderr().is_terminal() {
            eprintln!("mlxcel WebUI session key (shown once): {}", self.0);
            return;
        }
        tracing::warn!(
            "WebUI session key was generated but no controlling terminal was available after bind"
        );
    }
}

struct ResolvedDistributedStartup {
    _node_registry: Option<NodeRegistry>,
    pipeline_runtime: Option<PipelineParallelRuntimeConfig>,
    remote_stage_service: Option<RemoteStageServiceConfig>,
}

/// Minimum effective context window accepted for each request slot.
///
/// `llama-server` treats `--ctx-size` as a total context budget shared by
/// parallel slots. Below this floor, a process can start successfully but
/// become unusable for normal chat/completion traffic, so fail early with a
/// clear operator-facing error.
pub const MIN_PARALLEL_CONTEXT_SIZE: usize = 512;

/// Startup configuration for the server (shared between `mlxcel serve` and `mlxcel-server`).
///
/// `Clone` exists for router mode (#1438): the pool clones this per model,
/// swaps in the model's own path and preset overlay, and re-runs
/// [`build_server_config`] so per-model presets resolve exactly like CLI
/// flags.
#[derive(Debug, Clone)]
pub struct ServerStartupConfig {
    // llama-server b10621 chat-template / reasoning / parsing settings
    // (issue #1447).
    /// Where a model's thoughts are reported (`--reasoning-format`).
    pub reasoning_format: crate::server::ReasoningFormat,
    /// Optional Chat Completions alias emitted next to `reasoning_content`.
    pub reasoning_alias_field: crate::server::ReasoningAliasField,
    /// `--skip-chat-parsing`: every parser off, everything in `content`.
    pub skip_chat_parsing: bool,
    /// `--no-prefill-assistant`: a trailing assistant message is complete.
    pub no_prefill_assistant: bool,
    /// `--reasoning-budget-message`, injected before the end-of-thinking tag
    /// when the budget is exhausted.
    pub reasoning_budget_message: Option<String>,

    // Model
    pub model_path: PathBuf,
    pub adapter_path: Option<PathBuf>,
    /// b10621 multi-adapter LoRA specification (#1439); empty when
    /// `adapter_path` (the trivial single-adapter case) serves instead.
    pub lora_adapters: Vec<crate::lora::LoraAdapterSpec>,
    /// Runtime (unfused) LoRA serving state (#1439): `Some` when the
    /// adapters serve unfused with live scale handles, `None` when they fuse
    /// at load (`--lora-fuse`, tensor/pipeline parallelism, or no adapters).
    pub lora_runtime: Option<std::sync::Arc<crate::lora::RuntimeLoraSet>>,
    /// Served model id: the first `--alias` entry, or `None`.
    pub model_alias: Option<String>,
    /// Every `--alias` entry, primary first (issue #1434). Empty when the flag
    /// was not given.
    pub model_aliases: Vec<String>,

    // Network
    pub host: String,
    pub port: u16,

    // Auth (#1437). b10621 accepts a set of keys: every `--api-key`
    // occurrence contributes a comma-separated list and every
    // `--api-key-file` occurrence contributes one key per line, with the
    // environment bindings appending to the same set rather than replacing it.
    pub api_keys: Vec<String>,
    pub api_key_files: Vec<PathBuf>,

    // Limits
    pub n_parallel: usize,
    /// b10621 `--kv-unified`: every slot sees the whole context window while
    /// the scheduler enforces one shared live-token budget across all slots.
    pub kv_unified: bool,
    pub ctx_size: usize,
    pub n_predict: i32, // -1 = unlimited

    // HTTP transport (#1432). `http_timeout` is b10621's `--timeout`
    // (socket read/write budget); `decode_timeout` is the mlxcel-native
    // decode watchdog that spelling used to carry.
    pub http_timeout: u64,
    /// `--shutdown-timeout` (#3483): seconds live connections get to finish
    /// after SIGTERM or SIGINT before they are aborted; `0` aborts at once.
    pub shutdown_timeout: u64,
    pub decode_timeout: u64,
    /// Scheduler stall threshold in seconds (zero disables).
    pub stall_timeout: u64,
    /// b10621 `--sleep-idle-seconds` (#1440); negative disables.
    pub sleep_idle_seconds: i64,
    /// `--api-prefix`, already validated by
    /// [`crate::server::transport::resolve_api_prefix`]. Empty = no prefix.
    pub api_prefix: String,
    /// `--sse-ping-interval`; `None` = pings disabled (`-1` upstream).
    pub sse_ping_interval: Option<std::time::Duration>,
    /// Serve the bundled local WebUI and authenticated `/ui-api/v1` adapter routes.
    pub webui_enabled: bool,
    /// Server-side MCP tool loop on `/v1/responses` (#1457): the stdio
    /// servers to start and the loop's bounds. `None` (the default) leaves the
    /// feature off and starts no process.
    pub mcp: Option<super::mcp::McpStartupConfig>,
    /// Restart-local WebUI key generated before bind and printed after bind.
    #[cfg(feature = "webui")]
    pub(crate) webui_terminal_secret: Option<WebUiTerminalSecret>,
    /// Shared policy clone updated with the exact bound authority after bind.
    #[cfg(feature = "webui")]
    pub(crate) webui_security_policy: Option<super::webui::security::WebUiSecurityPolicy>,
    /// `--threads-http`, already resolved to a concrete worker count by
    /// [`crate::server::transport::resolve_http_threads`].
    pub threads_http: usize,
    /// `--reuse-port`: also set `SO_REUSEPORT` on the listener.
    pub reuse_port: bool,
    /// `--ssl-cert-file` / `--ssl-key-file`, paired and validated by
    /// [`crate::server::tls::resolve_tls_paths`].
    pub tls: Option<crate::server::tls::TlsPaths>,

    // Speculative decoding
    pub draft_model_path: Option<PathBuf>,
    pub draft_max: usize,
    /// raw `--draft-kind` value. `None` means
    /// "auto-detect from the drafter `config.json::model_type`" when
    /// `draft_model_path` is also supplied. Parsing into
    /// [`mlxcel_core::drafter::DrafterKind`] and reconciliation against
    /// the drafter config happens at the dispatch site via
    /// [`mlxcel_core::drafter::resolve_drafter_kind`].
    pub draft_kind: Option<String>,
    /// explicit `--draft-block-size` override. `None` means
    /// "use the per-kind default" — `4` for MTP, `16` for DFlash. See
    /// [`crate::cli::speculative_args::default_block_size_for_kind`].
    pub draft_block_size: Option<u32>,
    /// `--prompt-lookup-max-batch` (#2255).
    pub prompt_lookup_max_batch: usize,

    // Chat template
    pub chat_template: Option<String>,
    pub chat_template_file: Option<PathBuf>,

    // Endpoint toggles
    pub enable_slots: bool,
    pub enable_props: bool,
    pub enable_metrics: bool,
    /// `--settings`: expose the authenticated live-settings management API.
    pub enable_settings: bool,

    /// `--slot-save-path`: storage root for slot save/restore files (#1440).
    pub slot_save_path: Option<PathBuf>,

    /// `--models-dir`: b10621 router-mode model discovery root (#1438).
    /// `Some` with an empty `model_path` starts the router server.
    pub router_models_dir: Option<PathBuf>,
    /// `--models-max`: concurrently loaded model cap in router mode
    /// (0 = unlimited), b10621 default 4 (#1438).
    pub models_max: usize,
    /// `--models-autoload` / `--no-models-autoload` (#1438).
    pub models_autoload: bool,
    /// `--models-preset`: b10621 INI preset file; accepted but refused at
    /// startup until preset translation exists (#1438).
    pub models_preset: Option<PathBuf>,
    /// `--tags`: comma-separated informational model tags (#1438).
    pub tags: Option<String>,
    /// `--model-store-root`: mlxcel model-store root override (#1438's
    /// replacement spelling for the pre-router `--models-dir` meaning). In
    /// router mode this store is the b10621 cache source: its snapshots are
    /// listed as removable models and `POST /models` downloads into it.
    pub model_store_root: Option<PathBuf>,

    /// `--spm-infill`: the Suffix/Prefix/Middle ordering for `POST /infill`
    /// (#1442). Forwarded to [`super::config::ServerConfig::spm_infill`].
    pub spm_infill: bool,

    /// `--embd-normalize` (#1452), `None` when unset.
    pub embd_normalize: Option<crate::embeddings::EmbdNormalize>,
    /// `--embeddings` / `--reranking` (#1452).
    pub embedding_serving_mode: crate::server::config::EmbeddingServingMode,
    /// `--pooling` (#1452), `None` when unset or when it named `rank`.
    pub pooling: Option<crate::embeddings::PoolingMode>,

    // Batch scheduling
    pub max_batch_size: Option<usize>,
    pub max_queue_depth: usize,
    /// Bound on the audio worker command queue (admission control). Forwarded to
    /// [`super::config::ServerConfig::audio_queue_depth`].
    pub audio_queue_depth: usize,
    /// Per-request reply timeout for the audio worker, in seconds. Forwarded to
    /// [`super::config::ServerConfig::audio_request_timeout_secs`].
    pub audio_request_timeout_secs: u64,
    /// `--embedding-model`: embedding checkpoint served on `/v1/embeddings`
    /// next to the chat model. Forwarded to
    /// [`super::config::ServerConfig::embedding_model_path`].
    pub embedding_model_path: Option<PathBuf>,
    /// `--image-model`: image-generation checkpoint served on
    /// `/v1/images/generations` and `/v1/images/edits` next to the chat model.
    /// Read only at startup, so it is not mirrored into `ServerConfig` (and
    /// stays out of the runtime-settings schema).
    pub image_model_path: Option<PathBuf>,
    /// `--music-model`: music checkpoint served on `/v1/audio/music`. Like the
    /// two fields after it, read only at startup and not mirrored into
    /// `ServerConfig`.
    pub music_model_path: Option<PathBuf>,
    /// `--music-lm-variant` and `--music-loop-depth`.
    pub music_load_options: crate::musicgen::MusicLoadOptions,
    /// `--music-request-timeout-secs`; 0 means the default.
    pub music_request_timeout_secs: u64,
    /// `--embedding-batch-size`. Forwarded to
    /// [`super::config::ServerConfig::embedding_batch_size`].
    pub embedding_batch_size: usize,
    /// `--embedding-max-length`. Forwarded to
    /// [`super::config::ServerConfig::embedding_max_length`].
    pub embedding_max_length: Option<usize>,
    /// `--embedding-queue-depth`. Forwarded to
    /// [`super::config::ServerConfig::embedding_queue_depth`].
    pub embedding_queue_depth: usize,
    /// `--embedding-request-timeout-secs`. Forwarded to
    /// [`super::config::ServerConfig::embedding_request_timeout_secs`].
    pub embedding_request_timeout_secs: u64,
    /// `--reranker-model`: reranker checkpoint served on `/v1/rerank` next to
    /// the chat model. Forwarded to
    /// [`super::config::ServerConfig::reranker_model_path`].
    pub reranker_model_path: Option<PathBuf>,
    /// `--rerank-batch-size`. Forwarded to
    /// [`super::config::ServerConfig::rerank_batch_size`].
    pub rerank_batch_size: usize,
    /// `--decision-model`: decision checkpoint served on `/v1/decisions` next
    /// to the chat model. Read only at startup, so it is not mirrored into
    /// `ServerConfig` (and stays out of the runtime-settings schema).
    pub decision_model_path: Option<PathBuf>,
    /// Prefill chunk size when no other sequence is decoding (0 = disabled).
    pub prefill_chunk_size: usize,
    /// Prefill chunk size while at least one other sequence is decoding.
    pub prefill_chunk_size_contended: usize,
    /// Set when `--batch-size` and `--prefill-chunk-size` conflict; triggers a startup warning.
    pub batch_size_conflict: bool,
    /// Set when `--ubatch-size` was provided; triggers a startup info notice.
    pub ubatch_size_provided: bool,
    /// Enable preemptive eviction when batch is full.
    pub enable_preemption: bool,
    /// Enable experimental VLM prompt-prefix cache sharing (#124 step c,
    /// `--enable-vlm-prefix-cache`). Default off; forwarded to the scheduler.
    pub enable_vlm_prefix_cache: bool,
    /// Resolved CORS policy (#244 allow-list, b10621 flags in #1432). Built
    /// in [`super::ServerStartupInput::into_startup_config`] and forwarded to
    /// [`super::config::ServerConfig`].
    pub cors_policy: crate::server::CorsPolicy,
    /// #1011: `--prefill-grant-interval`. `None` keeps the env override /
    /// shipped default; `Some(0)` disables the fairness grant.
    pub prefill_grant_interval: Option<usize>,
    /// #3670: `--max-num-batched-tokens`, the per-step token budget (`None`
    /// keeps the tick alternation).
    pub max_num_batched_tokens: Option<usize>,
    /// Preemption policy string from CLI (parsed into enum at build_server_config).
    pub preemption_policy: String,
    /// Force the legacy sequential worker, bypassing the batch scheduler.
    pub no_batch: bool,
    /// Maximum number of pending requests to batch together for prefill (default: 4).
    pub max_batch_prefill: usize,
    /// #715: `--max-batch-prefill-tokens` cap on the batched-prefill transient.
    /// `None` keeps the env override / derived default; `Some(0)` = uncapped.
    pub max_batch_prefill_tokens: Option<usize>,
    /// Decode-time storage backend requested by the CLI. `None` preserves the
    /// legacy `MLXCEL_SERVER_DECODE_STORAGE` env-var fallback.
    pub decode_storage_backend: Option<crate::server::DecodeStorageBackend>,

    // Warmup
    pub warmup: bool,

    // Default sampling
    pub temperature: f32,
    pub temperature_was_set: bool,
    pub top_k: i32,
    pub top_k_was_set: bool,
    pub top_p: f32,
    pub top_p_was_set: bool,
    pub min_p: f32,
    /// `--min-p` was passed (or a router preset set it); otherwise
    /// `generation_config.json` decides, see
    /// `resolve_generation_sampling_defaults`.
    pub min_p_was_set: bool,
    pub typical_p: f32,
    pub top_n_sigma: f32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub ignore_eos: bool,
    pub reverse_prompt: Vec<String>,
    pub samplers: Option<String>,
    pub sampler_seq: Option<String>,
    pub seed: Option<u64>,
    pub repeat_last_n: usize,
    pub repeat_penalty: f32,
    pub repeat_penalty_was_set: bool,
    pub repeat_last_n_was_set: bool,
    pub presence_penalty: f32,
    /// `--presence-penalty` was passed; otherwise `generation_config.json`'s
    /// value, when present, is the server default (issue #3457).
    pub presence_penalty_was_set: bool,
    pub frequency_penalty: f32,

    // DRY
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_penalty_last_n: i32, // -1 = use full context
    pub dry_sequence_breakers: Vec<String>,

    /// Server-wide constrained-decoding default resolved from `--grammar`,
    /// `--grammar-file`, `--json-schema` or `--json-schema-file` (#1485).
    pub grammar: Option<crate::server::grammar::GrammarSpec>,

    // #1485 sampling remainder
    pub mirostat: i32,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
    pub dynatemp_range: f32,
    pub dynatemp_exponent: f32,
    pub adaptive_target: f32,
    pub adaptive_decay: f32,
    /// Parsed `-l` / `--logit-bias` pairs (already validated by
    /// `cli_input::parse_logit_bias_flags`).
    pub logit_bias: Vec<(i32, f32)>,

    // Logging
    pub verbose: bool,
    pub log_disable: bool,
    pub log_file: Option<PathBuf>,
    /// b10621 log format and verbosity state (#1448). See
    /// [`crate::server::logging`] for the destination and verbosity
    /// precedence this participates in.
    pub log_format: crate::server::logging::LogFormatOptions,

    // Distributed inference
    /// Path to a TOML cluster configuration file.
    pub distributed_config: Option<PathBuf>,
    /// Node role (CLI shorthand, parsed into `NodeRole` at startup).
    pub node_role: Option<String>,
    /// Unique node identifier (CLI shorthand).
    pub node_id: Option<String>,
    /// Static peer addresses (CLI shorthand).
    pub peers: Vec<SocketAddr>,
    /// Prefill-node peers a decode node receives handoffs from (disaggregated
    /// serving, #126).
    pub prefill_peers: Vec<SocketAddr>,
    /// Decode-node peers a prefill node hands off to (disaggregated serving,
    /// #126).
    pub decode_peers: Vec<SocketAddr>,
    /// This node's own serving-role transport bind address (disaggregated
    /// serving, #126). `Some` enables the live prefill/decode role loop on a
    /// non-hybrid node.
    pub serving_bind: Option<SocketAddr>,
    /// Manual pipeline-parallel layer partition spec (e.g. "0-15,16-31").
    /// When `None`, auto-partition mode is used.
    pub pp_layers: Option<String>,
    /// Micro-batch size for in-process pipeline execution.
    pub pp_micro_batch_size: usize,

    // Zero-config multi-machine pipeline bring-up.
    /// Zero-config coordinator intent: pipeline depth for `mlxcel-server --pp-auto N`.
    pub pp_auto: Option<u32>,
    /// Zero-config peer intent: `mlxcel-server --pp-peer` joins a running cluster.
    pub pp_peer: bool,
    /// Cluster discovery mode string (parsed into `ClusterDiscoveryMode` at startup).
    pub cluster_discovery: String,
    /// Optional override for the zero-config cluster name.
    pub cluster_name: Option<String>,
    /// Static seed peers for the zero-config bring-up.
    pub cluster_peers: Vec<SocketAddr>,
    /// Optional UDP port for the discovery beacon.
    pub cluster_discovery_port: Option<u16>,
    /// Where a `--pp-peer` process sends its discovery beacons in mdns mode
    /// (`--cluster-discovery-target`): the limited broadcast by default, a
    /// directed subnet broadcast, or the coordinator's unicast IP.
    pub cluster_discovery_target: IpAddr,
    /// Control-plane address: the coordinator's control bind address on
    /// `--pp-auto`, the stage listen address on `--pp-peer`.
    pub cluster_control_addr: Option<SocketAddr>,
    /// Optional output path for the emitted cluster TOML (coordinator and
    /// peer each write their own copy).
    pub cluster_config_out: Option<PathBuf>,
    /// Path to the pre-shared cluster secret file (`--cluster-secret-file`),
    /// the highest-precedence secret source (#2637). Every pipeline role
    /// refuses to start without a secret from this flag,
    /// `MLXCEL_CLUSTER_SECRET_FILE`, `MLXCEL_CLUSTER_SECRET`, or the cluster
    /// TOML's `secret_file`.
    pub cluster_secret_file: Option<PathBuf>,
    /// When `true`, plan the cluster and exit before starting workers.
    pub dry_run: bool,

    /// Number of tensor-parallel ranks (1 = disabled).
    pub tp_size: usize,
    /// MoE expert sharding mode string (parsed into `MoeShardMode` at plan generation).
    pub tp_moe_mode: String,
    /// Embedding sharding mode string (parsed into `EmbeddingMode` at plan generation).
    pub tp_embedding_mode: String,
    /// LM head sharding mode string (parsed into `EmbeddingMode` at plan generation).
    pub tp_lm_head_mode: String,

    // Vision feature cache.
    /// Maximum number of cached post-projection image features per loaded model.
    ///
    /// `0` disables the cache. Default matches
    /// [`DEFAULT_VISION_CACHE_SIZE`](crate::vision::feature_cache::DEFAULT_VISION_CACHE_SIZE).
    pub vision_cache_size: usize,

    /// Cap on the frames kept when a `video_url` block is served as ordered
    /// images because the checkpoint has no native video path (issue #1322).
    /// Clamped to at least
    /// [`MIN_FALLBACK_MAX_FRAMES`](crate::multimodal::video::MIN_FALLBACK_MAX_FRAMES).
    pub video_max_frames: usize,
    /// Sampling rate the video frame fallback decodes at when the request
    /// carries no `video_url.fps` of its own.
    pub video_fps: f64,
    /// Exact frame count that replaces fps sampling (issue #2399). `None`
    /// keeps fps sampling.
    pub video_num_frames: Option<usize>,
    /// Sampling floor applied before the frame cap (issue #2399). `None` keeps
    /// the built-in floor.
    pub video_min_frames: Option<usize>,

    /// Maximum encoded image payload bytes accepted per image content block.
    pub max_image_payload_size: usize,
    /// Maximum number of image content blocks accepted in one request.
    pub max_images_per_request: usize,
    /// Maximum decoded image width passed to `image::Limits`.
    pub max_image_width: u32,
    /// Maximum decoded image height passed to `image::Limits`.
    pub max_image_height: u32,
    /// Maximum decoder allocation budget passed to `image::Limits`.
    pub max_image_decode_alloc_bytes: u64,
    /// Per-request decoded-video budget in bytes (`--max-video-decode-bytes`,
    /// issue #3879), summed over every clip of one request.
    pub max_video_decode_bytes: u64,

    // Elastic pipeline-parallel repartitioning.
    /// When `true`, the runtime constructs the elastic repartition coordinator
    /// described in `docs_internal/architecture/elastic-pipeline-repartition-
    /// 20260418.md`. Off by default so existing deployments are unaffected.
    pub enable_elastic_pp: bool,
    /// Drain timeout (seconds). Only consulted when `enable_elastic_pp` is set.
    pub elastic_pp_drain_timeout: u64,
    /// Memory-pressure trigger fraction. Clamped to `(0.0, 1.0]` at consumption
    /// time.
    pub elastic_pp_pressure_fraction: f64,
    /// Cool-down (seconds) between successive memory-pressure triggers on the
    /// same stage.
    pub elastic_pp_cool_down: u64,

    // Observability.
    /// Port operators requested for `/metrics`. Currently informational —
    /// the endpoint is multiplexed onto `port` because the server has a
    /// single HTTP listener.
    pub metrics_port: Option<u16>,
    /// Optional chrome-tracing JSON output path for pipeline scheduler
    /// actions. `Some(path)` constructs a `PpTracer`.
    pub debug_pp_trace: Option<PathBuf>,

    /// Axis B (B8): server-wide language-bias configuration
    /// already resolved from CLI flags (B6) or the `LLAMA_ARG_LANG_BIAS`
    /// env-var path (B7). `None` preserves the bit-exact baseline path.
    pub lang_bias_config: Option<mlxcel_core::lang_analyzer::LangBiasConfig>,

    /// server-wide default for the thinking-token budget.
    ///
    /// Normalized from the raw `i32` on [`super::ServerStartupInput`] via
    /// [`super::thinking_budget::ThinkingBudget::from_raw_i32`]. `None` means
    /// "unrestricted reasoning" (llama.cpp `-1` semantics); per-request body
    /// fields may still impose or lift a cap on a per-request basis. Applies
    /// to reasoning models whose delimiter pair
    /// [`super::thinking_budget::resolve_thinking_token_ids`] recognizes, which
    /// today is `<think>` / `</think>`, `<|content_thinking|>` /
    /// `<|end_message|>`, and Gemma 4's `<|channel>` / `<channel|>`. For a
    /// tokenizer carrying none of those the pair resolves to `None` and the
    /// budget is silently ignored, and note that a checkpoint can carry the
    /// tokens without emitting a block for a given prompt, in which case the
    /// budget is a no-op rather than a failure.
    pub reasoning_budget: Option<super::thinking_budget::ThinkingBudget>,

    /// server-wide default chat-template kwargs.
    ///
    /// Parsed from the raw JSON string on [`super::ServerStartupInput`] via
    /// [`super::chat_template_kwargs::ChatTemplateKwargs::from_json_str`].
    /// `None` means no server defaults; per-request kwargs may still apply.
    pub chat_template_kwargs: Option<super::chat_template_kwargs::ChatTemplateKwargs>,

    /// resolved prompt-prefix KV cache policy.
    ///
    /// Built from CLI flags and env vars via
    /// [`super::cli_input::build_prompt_cache_config`] inside
    /// [`super::ServerStartupInput::into_startup_config`].
    /// The default is [`super::prompt_cache::PromptCacheConfig::default`]
    /// (enabled, 2 GiB cap, 1024 entries, 3600 s TTL, 32 token min).
    pub prompt_cache: super::prompt_cache::PromptCacheConfig,

    /// Resolved KV cache mode for per-sequence cache
    /// construction.
    ///
    /// Resolved from `--cache-type-k`/`--cache-type-v` (split flags,
    /// `LLAMA_ARG_CACHE_TYPE_K`/`LLAMA_ARG_CACHE_TYPE_V` env vars) or the
    /// legacy `--kv-cache-mode` shorthand.  Defaults to `KVCacheMode::Fp16`
    /// (bit-exact baseline, no quantization).
    ///
    /// The split flags take precedence over the legacy shorthand. When only
    /// one of K or V is specified, the unspecified side defaults to `fp16`.
    /// Unsupported K/V combinations are rejected at startup.
    pub kv_cache_mode: mlxcel_core::cache::KVCacheMode,

    /// The MLA latent precision option in force (`--mla-latent-quant`,
    /// `MLXCEL_MLA_LATENT_QUANT`; issue #3179). `auto` is the default gate.
    /// An explicit value has already been applied to [`Self::kv_cache_mode`]
    /// for a model that holds an MLA latent: that mode is `int8` storage when
    /// the latent is quantized (at 8 or 4 bits) and fp16 otherwise.
    pub mla_latent_quant: mlxcel_core::mla::MlaLatentQuant,

    /// Operator-facing lines raised before [`initialize_server_logging`]
    /// installs a tracing subscriber (#2697, #2722), so a `tracing::` macro at
    /// the point they arise is written to nothing. They come from the
    /// binaries' `build_startup_input` and `env_fallback_*` helpers (an
    /// invalid or ignored environment variable, such as an unparseable
    /// `LLAMA_ARG_KV_BITS` or a CORS origin variable a flag overrode, #2664,
    /// and the INFO line saying a CLI flag took precedence over a variable)
    /// and from `ServerStartupInput::into_startup_config` (for example the
    /// KV cache mode substituted for this model family, #1350).
    /// [`start_server`] logs every entry at its own level through
    /// [`log_startup_notices`] right after the subscriber exists, ahead of the
    /// router-mode branch. Empty when nothing needed reporting.
    pub startup_notices: Vec<super::StartupNotice>,

    /// resolved batch KV cache quantization configuration
    /// (uniform `mx.quantize` or TurboQuant variant) for the
    /// continuous-batching path.
    ///
    /// Built from the `--kv-bits`, `--kv-group-size`, `--kv-quant-scheme`,
    /// and `--kv-skip-last-layer` CLI flags. When `bits == 0`
    /// ([`mlxcel_core::cache::BatchKvQuantConfig::is_enabled`] returns
    /// `false`) the batched scheduler keeps the legacy
    /// `kv_cache_mode`-driven path bit-exactly. Otherwise the scheduler
    /// reuses `BatchKvQuantConfig::resolve_layer_modes` so the last layer
    /// stays at FP16 even when the nominal mode is quantized — preserving
    /// quality on deep models such as gemma-4-31b.
    pub batch_kv_quant: mlxcel_core::cache::BatchKvQuantConfig,

    /// maximum KV cache size for plain (non-sliding) KVCache
    /// instances. `None` preserves the legacy unbounded behaviour.
    ///
    /// Resolved from `--max-kv-size` / `LLAMA_ARG_MAX_KV_SIZE`. See the
    /// corresponding field on [`crate::server::ServerConfig`] for full
    /// semantics.
    pub max_kv_size: Option<usize>,

    /// Whether the scheduler may shift (front-discard) a sequence's context
    /// to make room at the KV bound (#1472). b10621's default is off: an
    /// over-long request fails and a generation that reaches the bound stops
    /// with `truncated: true` instead of silently discarding old tokens.
    pub context_shift: bool,

    /// Server-wide default for the retained leading tokens on a context
    /// shift (`--keep`; `-1` = the whole initial prompt). Overridable per
    /// request as `n_keep` on the native `/completion` route.
    pub n_keep: i64,

    /// Opt-in full-size sliding-window KV retention (`--swa-full`, issue
    /// #3257). Default `false`.
    pub swa_full: bool,

    /// Paged KV pool block-budget directive (`--kv-cache-budget`). See the
    /// corresponding field on [`crate::server::ServerConfig`] for full
    /// semantics. `None` (the default) keeps the pool unbounded.
    pub kv_cache_budget: Option<crate::memory_estimate::PagedBudgetDirective>,

    /// Paged KV admission watermark (`--kv-admission-watermark`, issue
    /// #2088). `None` keeps [`crate::server::DEFAULT_KV_ADMISSION_WATERMARK`].
    pub kv_admission_watermark: Option<f64>,

    /// CUDA startup memory plan utilization (`--gpu-memory-utilization`,
    /// issue #3664). `None` keeps
    /// [`crate::server::memory_plan::DEFAULT_GPU_MEMORY_UTILIZATION`].
    pub gpu_memory_utilization: Option<f64>,

    /// maximum number of responses kept in the
    /// [`crate::server::responses_store::ResponsesStore`]. `0` disables
    /// response persistence entirely, in which case `GET /v1/responses/:id`
    /// and `previous_response_id` return 400. Resolved from
    /// `--responses-store-max-entries` / `LLAMA_ARG_RESPONSES_STORE_MAX_ENTRIES`.
    pub responses_store_max_entries: usize,
    /// Approximate byte budget for the in-memory response store.
    /// `0` keeps the store enabled but makes every stored response immediately
    /// evict itself after insertion. Resolved from
    /// `--responses-store-max-bytes` / `MLXCEL_RESPONSES_STORE_MAX_BYTES`.
    pub responses_store_max_bytes: usize,
    /// TTL (seconds) for in-memory response store entries.
    /// `0` disables TTL (entries are evicted only by capacity pressure).
    /// Resolved from `--responses-store-ttl-secs` / `LLAMA_ARG_RESPONSES_STORE_TTL_SECS`.
    pub responses_store_ttl_secs: u64,
    /// Cap on concurrently active `background: true` responses. `0`
    /// disables background mode. Resolved from
    /// `--responses-background-max-jobs` / `MLXCEL_RESPONSES_BACKGROUND_MAX_JOBS`.
    pub responses_background_max_jobs: usize,
    /// Retention (seconds) of the terminal object of a `store: false`
    /// background response. Resolved from
    /// `--responses-background-ephemeral-ttl-secs` /
    /// `MLXCEL_RESPONSES_BACKGROUND_EPHEMERAL_TTL_SECS`; the CLI rejects `0`
    /// and the store build clamps a programmatic `0` to 1.
    pub responses_background_ephemeral_ttl_secs: u64,
    /// Byte budget of the event log of one streamed background response.
    /// `0` refuses `stream: true` on background responses. Resolved from
    /// `--responses-background-event-log-bytes` /
    /// `MLXCEL_RESPONSES_BACKGROUND_EVENT_LOG_BYTES`.
    pub responses_background_event_log_bytes: usize,
    /// capacity cap for the conversation transcript store.
    /// `0` disables the store; requests referencing `conversation` still
    /// succeed but operate as if the transcript is empty.
    pub conversation_store_max_entries: usize,
    /// Approximate byte budget for the in-memory conversation store.
    /// `0` keeps the store enabled but makes every transcript immediately
    /// evict itself after append. Resolved from
    /// `--conversation-store-max-bytes` / `MLXCEL_CONVERSATION_STORE_MAX_BYTES`.
    pub conversation_store_max_bytes: usize,
    /// TTL (seconds) for conversation transcripts. `0`
    /// disables TTL.
    pub conversation_store_ttl_secs: u64,

    /// Resolved path to a YAML weight-load surgery
    /// configuration. `None` keeps the bit-exact baseline load path.
    ///
    /// The path is parsed into a [`mlxcel_surgery::SurgeryPipeline`]
    /// inside [`start_server`] and installed via
    /// [`crate::surgery::set_active_pipeline`] before the model worker
    /// thread is spawned. The string is propagated through the startup
    /// config (rather than constructing the pipeline at
    /// [`super::cli_input::ServerStartupInput::into_startup_config`]
    /// time) so the `serde::Debug`-friendly shape of this struct is
    /// preserved and so tests that drive `start_server` without
    /// passing a real YAML file (the common case in `tests/`) remain
    /// trivial to construct.
    #[cfg(feature = "surgery")]
    pub surgery_config_path: Option<PathBuf>,

    /// `--max-denoising-steps` (issue #217 phase 3). Serve-level diffusion
    /// step-cap override; `None` keeps the checkpoint default.
    pub max_denoising_steps: Option<usize>,
    /// Number of denoising steps between streamed diffusion progress updates.
    pub diffusing_interval: usize,
    /// `--diffusion-sampler` (issue #217 phase 3).
    pub diffusion_sampler: String,
    /// `--diffusion-threshold` (issue #217 phase 3), `None` when not given.
    pub diffusion_threshold: Option<f32>,
    /// `--generation-mode` (#3792): the decode mode of a
    /// Nemotron-Labs-Diffusion checkpoint, `None` for the checkpoint default.
    pub nld_generation_mode: Option<String>,
    /// The block-diffusion sampler flags of Nemotron-Labs-Diffusion (#3792).
    pub nld_diffusion: crate::server::nld_serve::NldServeOptions,

    /// Resolved llama-server b10621 RoPE override (`--rope-scaling`,
    /// `--rope-scale`, `--rope-freq-base`, `--rope-freq-scale`), or `None` when
    /// the operator asked for the checkpoint's own rotation.
    ///
    /// Installed process-wide by [`start_server`] before the model worker
    /// loads anything, because every model family reads its own `config.json`
    /// inside its own loader and there is no argument to thread. See
    /// [`crate::models::rope_overrides`] for why that installation is verified
    /// afterwards rather than trusted.
    pub rope_override: Option<crate::models::rope_overrides::RopeRuntimeOverride>,
}

impl Default for ServerStartupConfig {
    fn default() -> Self {
        let prefill_chunk_policy = mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(
            mlxcel_core::prefill_plan::prefill_chunk_override(),
        );
        Self {
            reasoning_format: crate::server::ReasoningFormat::default(),
            reasoning_alias_field: crate::server::ReasoningAliasField::default(),
            skip_chat_parsing: false,
            no_prefill_assistant: false,
            reasoning_budget_message: None,
            model_path: PathBuf::new(),
            adapter_path: None,
            lora_adapters: Vec::new(),
            lora_runtime: None,
            model_alias: None,
            model_aliases: Vec::new(),
            host: "127.0.0.1".to_string(),
            port: 8080,
            api_keys: Vec::new(),
            api_key_files: Vec::new(),
            // Serving-throughput default: 4 concurrent decode slots (#628).
            n_parallel: 4,
            kv_unified: false,
            ctx_size: 0,
            n_predict: -1,
            http_timeout: crate::server::transport::DEFAULT_HTTP_TIMEOUT_SECS,
            shutdown_timeout: crate::server::transport::DEFAULT_SHUTDOWN_TIMEOUT_SECS,
            decode_timeout: crate::server::transport::DEFAULT_DECODE_TIMEOUT_SECS,
            stall_timeout: 0,
            sleep_idle_seconds: -1,
            api_prefix: String::new(),
            sse_ping_interval: Some(std::time::Duration::from_secs(
                crate::server::transport::DEFAULT_SSE_PING_INTERVAL_SECS as u64,
            )),
            webui_enabled: false,
            mcp: None,
            #[cfg(feature = "webui")]
            webui_terminal_secret: None,
            #[cfg(feature = "webui")]
            webui_security_policy: None,
            threads_http: crate::server::transport::resolve_http_threads(
                crate::server::transport::DEFAULT_THREADS_HTTP,
                4,
            ),
            reuse_port: false,
            tls: None,
            draft_model_path: None,
            draft_max: 16,
            // speculative-decoding selector defaults.
            // `draft_kind = None` means "auto-detect when a drafter is
            // supplied, otherwise inert"; `draft_block_size = None`
            // means "fall back to the per-kind default once the kind
            // has been resolved".
            draft_kind: None,
            draft_block_size: None,
            prompt_lookup_max_batch:
                crate::server::speculative_dispatch::DEFAULT_PROMPT_LOOKUP_MAX_BATCH,
            max_batch_size: None,
            max_queue_depth: 32,
            audio_queue_depth: crate::server::config::DEFAULT_AUDIO_QUEUE_DEPTH,
            audio_request_timeout_secs: crate::server::config::DEFAULT_AUDIO_REQUEST_TIMEOUT_SECS,
            embedding_model_path: None,
            image_model_path: None,
            music_model_path: None,
            music_load_options: crate::musicgen::MusicLoadOptions::default(),
            music_request_timeout_secs: crate::server::config::DEFAULT_MUSIC_REQUEST_TIMEOUT_SECS,
            embedding_batch_size: crate::server::config::DEFAULT_EMBEDDING_BATCH_SIZE,
            embedding_max_length: None,
            embedding_queue_depth: crate::server::config::DEFAULT_EMBEDDING_QUEUE_DEPTH,
            embedding_request_timeout_secs:
                crate::server::config::DEFAULT_EMBEDDING_REQUEST_TIMEOUT_SECS,
            reranker_model_path: None,
            rerank_batch_size: crate::server::config::DEFAULT_RERANK_BATCH_SIZE,
            decision_model_path: None,
            prefill_chunk_size: prefill_chunk_policy.alone,
            prefill_chunk_size_contended: prefill_chunk_policy.contended,
            batch_size_conflict: false,
            ubatch_size_provided: false,
            enable_preemption: false,
            enable_vlm_prefix_cache: false,
            cors_policy: crate::server::CorsPolicy::default(),
            // #1011: unset -> scheduler resolves the env override / default.
            prefill_grant_interval: None,
            max_num_batched_tokens: None,
            preemption_policy: "longest-first".to_string(),
            no_batch: false,
            // Serving-throughput default: batched prefill up to 4 requests (#628).
            max_batch_prefill: 4,
            // #715: unset -> scheduler derives the token budget.
            max_batch_prefill_tokens: None,
            decode_storage_backend: None,
            chat_template: None,
            chat_template_file: None,
            enable_slots: true,
            enable_props: false,
            slot_save_path: None,
            router_models_dir: None,
            models_max: 4,
            models_autoload: true,
            models_preset: None,
            tags: None,
            model_store_root: None,
            spm_infill: false,
            embd_normalize: None,
            embedding_serving_mode: crate::server::config::EmbeddingServingMode::Any,
            pooling: None,
            enable_metrics: false,
            enable_settings: false,
            warmup: true,
            temperature: 0.8,
            temperature_was_set: false,
            top_k: 40,
            top_k_was_set: false,
            top_p: 0.95,
            top_p_was_set: false,
            min_p: 0.05,
            min_p_was_set: false,
            typical_p: 1.0,
            top_n_sigma: -1.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            ignore_eos: false,
            reverse_prompt: Vec::new(),
            samplers: None,
            sampler_seq: None,
            seed: None,
            repeat_last_n: 64,
            repeat_penalty: 1.0,
            repeat_last_n_was_set: false,
            repeat_penalty_was_set: false,
            presence_penalty: 0.0,
            presence_penalty_was_set: false,
            frequency_penalty: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: 64,
            dry_sequence_breakers: Vec::new(),
            grammar: None,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            dynatemp_range: 0.0,
            dynatemp_exponent: 1.0,
            adaptive_target: -1.0,
            adaptive_decay: 0.9,
            logit_bias: Vec::new(),
            verbose: false,
            log_disable: false,
            log_file: None,
            log_format: crate::server::logging::LogFormatOptions::default(),
            distributed_config: None,
            node_role: None,
            node_id: None,
            peers: Vec::new(),
            prefill_peers: Vec::new(),
            decode_peers: Vec::new(),
            serving_bind: None,
            pp_layers: None,
            pp_micro_batch_size: 1,
            pp_auto: None,
            pp_peer: false,
            cluster_discovery: "static".to_string(),
            cluster_name: None,
            cluster_peers: Vec::new(),
            cluster_discovery_port: None,
            cluster_discovery_target: IpAddr::V4(Ipv4Addr::BROADCAST),
            cluster_control_addr: None,
            cluster_config_out: None,
            cluster_secret_file: None,
            dry_run: false,
            tp_size: 1,
            tp_moe_mode: "expert_parallel".to_string(),
            tp_embedding_mode: "replicated".to_string(),
            tp_lm_head_mode: "replicated".to_string(),
            vision_cache_size: crate::vision::feature_cache::DEFAULT_VISION_CACHE_SIZE,
            video_max_frames: crate::multimodal::video::DEFAULT_FALLBACK_MAX_FRAMES,
            video_fps: crate::multimodal::video::DEFAULT_FPS,
            video_num_frames: None,
            video_min_frames: None,
            max_image_payload_size: crate::server::DEFAULT_MAX_IMAGE_PAYLOAD_SIZE,
            max_images_per_request: crate::server::DEFAULT_MAX_IMAGES_PER_REQUEST,
            max_image_width: crate::server::DEFAULT_MAX_IMAGE_WIDTH,
            max_image_height: crate::server::DEFAULT_MAX_IMAGE_HEIGHT,
            max_image_decode_alloc_bytes: crate::server::DEFAULT_MAX_IMAGE_DECODE_ALLOC_BYTES,
            max_video_decode_bytes: crate::server::DEFAULT_MAX_VIDEO_DECODE_BYTES,
            enable_elastic_pp: false,
            elastic_pp_drain_timeout: 120,
            elastic_pp_pressure_fraction: 0.92,
            elastic_pp_cool_down: 30,
            metrics_port: None,
            debug_pp_trace: None,
            lang_bias_config: None,
            reasoning_budget: None,
            chat_template_kwargs: None,
            prompt_cache: super::prompt_cache::PromptCacheConfig::default(),
            kv_cache_mode: mlxcel_core::cache::KVCacheMode::Fp16,
            mla_latent_quant: mlxcel_core::mla::MlaLatentQuant::Auto,
            startup_notices: Vec::new(),
            batch_kv_quant: mlxcel_core::cache::BatchKvQuantConfig::default(),
            max_kv_size: None,
            context_shift: false,
            n_keep: 0,
            swa_full: false,
            // Serving-throughput default guard (#628): `auto` paged KV budget
            // pairs with the batched-decode default. Disable with
            // `--kv-cache-budget none`.
            kv_cache_budget: Some(crate::memory_estimate::PagedBudgetDirective::Auto),
            kv_admission_watermark: None,
            gpu_memory_utilization: None,
            responses_store_max_entries: 1024,
            responses_store_max_bytes: super::responses_store::DEFAULT_RESPONSES_STORE_MAX_BYTES,
            responses_store_ttl_secs: 3600,
            responses_background_max_jobs:
                super::responses_store::DEFAULT_RESPONSES_BACKGROUND_MAX_JOBS,
            responses_background_ephemeral_ttl_secs:
                super::responses_store::DEFAULT_RESPONSES_BACKGROUND_EPHEMERAL_TTL_SECS,
            responses_background_event_log_bytes:
                super::responses_store::DEFAULT_RESPONSES_BACKGROUND_EVENT_LOG_BYTES,
            conversation_store_max_entries: 256,
            conversation_store_max_bytes:
                super::conversation_store::DEFAULT_CONVERSATION_STORE_MAX_BYTES,
            conversation_store_ttl_secs: 3600,
            #[cfg(feature = "surgery")]
            surgery_config_path: None,
            max_denoising_steps: None,
            diffusing_interval: 1,
            diffusion_sampler: "entropy-bound".to_string(),
            diffusion_threshold: None,
            nld_generation_mode: None,
            nld_diffusion: crate::server::nld_serve::NldServeOptions::default(),
            rope_override: None,
        }
    }
}

/// Return the number of slots that share the total context budget.
///
/// Continuous batching can admit `--max-batch-size` concurrent decode
/// sequences, so an explicit override becomes the sizing divisor. The legacy
/// sequential worker processes one request at a time and therefore keeps the
/// full context budget for that single active slot.
pub fn effective_parallel_context_slots(
    n_parallel: usize,
    max_batch_size: Option<usize>,
    no_batch: bool,
    kv_unified: bool,
) -> usize {
    if no_batch || kv_unified {
        1
    } else {
        max_batch_size.unwrap_or(n_parallel).max(1)
    }
}

/// Resolve the effective per-slot context window from a total context budget.
pub fn resolve_parallel_context_size(
    ctx_size: usize,
    n_parallel: usize,
    max_batch_size: Option<usize>,
    no_batch: bool,
    kv_unified: bool,
) -> usize {
    if ctx_size == 0 {
        return 0;
    }

    let slots = effective_parallel_context_slots(n_parallel, max_batch_size, no_batch, kv_unified);
    ctx_size / slots
}

fn resolve_context_kv_cap(
    per_slot_context_size: usize,
    explicit_max_kv_size: Option<usize>,
) -> Option<usize> {
    if per_slot_context_size == 0 {
        return explicit_max_kv_size;
    }

    Some(match explicit_max_kv_size {
        Some(max_kv_size) => max_kv_size.min(per_slot_context_size),
        None => per_slot_context_size,
    })
}

// Used by: server startup, WebUI next-load profile admission.
pub(super) fn validate_parallel_context_startup(startup: &ServerStartupConfig) -> Result<()> {
    if startup.ctx_size == 0 {
        return Ok(());
    }

    let slots = effective_parallel_context_slots(
        startup.n_parallel,
        startup.max_batch_size,
        startup.no_batch,
        startup.kv_unified,
    );
    let per_slot_context_size = resolve_parallel_context_size(
        startup.ctx_size,
        startup.n_parallel,
        startup.max_batch_size,
        startup.no_batch,
        startup.kv_unified,
    );

    anyhow::ensure!(
        per_slot_context_size >= MIN_PARALLEL_CONTEXT_SIZE,
        "--ctx-size {} divided across {} active slot(s) gives {} tokens per slot, below the minimum supported per-slot context size of {}; increase --ctx-size, reduce --parallel/--max-batch-size, or use --no-batch for single-slot serving",
        startup.ctx_size,
        slots,
        per_slot_context_size,
        MIN_PARALLEL_CONTEXT_SIZE
    );

    Ok(())
}

/// Resolve the elastic repartition configuration from CLI flags.
///
/// Returns `None` when `--enable-elastic-pp` is not set, which is the
/// default. Callers that construct a
/// [`super::super::distributed::pipeline::RepartitionCoordinator`] should
/// skip construction when this helper returns `None`.
pub(super) fn resolve_elastic_pp_config(startup: &ServerStartupConfig) -> Option<ElasticPpConfig> {
    if !startup.enable_elastic_pp {
        return None;
    }
    let cfg = ElasticPpConfig::enabled()
        .with_drain_timeout(std::time::Duration::from_secs(
            startup.elastic_pp_drain_timeout,
        ))
        .with_cool_down(std::time::Duration::from_secs(startup.elastic_pp_cool_down))
        .with_trigger_memory_fraction(startup.elastic_pp_pressure_fraction);
    Some(cfg)
}

/// Sanitize the server-wide `--dry-base` default: b10621's CLI silently
/// keeps its 1.75 default for a value below 1.0 (its sampler additionally
/// disables DRY outright below 1.0), so a sub-1.0 flag value folds back to
/// the default with a warning instead of running DRY at a shrinking base no
/// upstream deployment can produce.
fn sanitize_dry_base_default(value: f32) -> f32 {
    if value >= 1.0 {
        value
    } else {
        tracing::warn!(
            "--dry-base {value} is below 1.0; b10621 ignores such values, keeping the 1.75 default"
        );
        1.75
    }
}

/// Sanitize the server-wide `--top-nsigma` default: b10621's flag default is
/// `-1.0` and its sampler treats every non-positive value as disabled, so
/// those (and non-finite input) fold to mlxcel's `0.0` disabled form without
/// a warning; they are the documented off state, not an operator mistake.
fn sanitize_top_n_sigma_default(value: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

/// b10621's default sampler chain, the only order mlxcel can honor: its
/// filter chain position is fixed (#1375/#1377 pin it to exactly this
/// order), so `--samplers` accepts precisely this list, optionally extended
/// with the `adaptive_p` stage (#1485; upstream appends that stage after
/// the chain wherever the list names it, so its position carries no
/// ordering information), and rejects anything else at startup with the
/// accepted form in the diagnostic.
pub(super) const B10621_DEFAULT_SAMPLERS: &str =
    "penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature";

/// The stage names of [`B10621_DEFAULT_SAMPLERS`], for the `generation_settings`
/// report (#1477). Splitting the same constant is what keeps the reported chain
/// and the accepted chain from drifting apart.
pub(crate) fn b10621_default_sampler_names() -> impl Iterator<Item = &'static str> {
    B10621_DEFAULT_SAMPLERS.split(';')
}

/// b10621's single-character spelling of the same default chain
/// (`--sampler-seq`). The `adaptive_p` stage is the character `a` (#1485).
pub(super) const B10621_DEFAULT_SAMPLER_SEQ: &str = "edskypmxt";

/// Validate one b10621 sampler-name list against mlxcel's fixed chain
/// (#1436, #1485): the `adaptive_p` entries are lifted out (upstream runs
/// that stage after the chain wherever the list names it), and what remains
/// must be exactly the fixed default order. Returns whether `adaptive_p`
/// was named; `Err(())` means the list asks for an order mlxcel cannot
/// honor.
pub(crate) fn validate_sampler_names<S: AsRef<str>>(names: &[S]) -> Result<bool, ()> {
    let mut adaptive = false;
    let rest: Vec<&str> = names
        .iter()
        .map(|s| s.as_ref().trim())
        .filter(|s| !s.is_empty())
        .filter(|s| {
            if *s == "adaptive_p" {
                adaptive = true;
                false
            } else {
                true
            }
        })
        .collect();
    let expected: Vec<&str> = B10621_DEFAULT_SAMPLERS.split(';').collect();
    if rest == expected {
        Ok(adaptive)
    } else {
        Err(())
    }
}

/// The single-character form of [`validate_sampler_names`] (#1436, #1485).
pub(crate) fn validate_sampler_seq(seq: &str) -> Result<bool, ()> {
    let mut adaptive = false;
    let rest: String = seq
        .trim()
        .chars()
        .filter(|&c| {
            if c == 'a' {
                adaptive = true;
                false
            } else {
                true
            }
        })
        .collect();
    if rest == B10621_DEFAULT_SAMPLER_SEQ {
        Ok(adaptive)
    } else {
        Err(())
    }
}

/// Validate `--samplers` / `--sampler-seq` (#1436): mlxcel's sampler chain
/// order is fixed to b10621's default, so the flags are accepted only with
/// exactly that order, optionally extended with the `adaptive_p` stage
/// (#1485), and any other order fails startup with an actionable diagnostic
/// instead of silently sampling in a different order than requested.
/// Returns whether either flag named `adaptive_p`.
pub(super) fn check_sampler_order(
    samplers: Option<&str>,
    sampler_seq: Option<&str>,
) -> anyhow::Result<bool> {
    let mut adaptive = false;
    if let Some(order) = samplers {
        let names: Vec<&str> = order.split(';').collect();
        match validate_sampler_names(&names) {
            Ok(named) => adaptive |= named,
            Err(()) => anyhow::bail!(
                "--samplers {order:?} is not supported: mlxcel's sampler chain order is fixed to the b10621 default {B10621_DEFAULT_SAMPLERS:?}, optionally extended with adaptive_p (#1485); pass that order (or omit the flag) to proceed"
            ),
        }
    }
    if let Some(seq) = sampler_seq {
        match validate_sampler_seq(seq) {
            Ok(named) => adaptive |= named,
            Err(()) => anyhow::bail!(
                "--sampler-seq {seq:?} is not supported: mlxcel's sampler chain order is fixed to the b10621 default {B10621_DEFAULT_SAMPLER_SEQ:?}, optionally extended with the a (adaptive_p) stage (#1485); pass that sequence (or omit the flag) to proceed"
            ),
        }
    }
    Ok(adaptive)
}

/// Sanitize the server-wide `--typical` / `--typical-p` default: values
/// outside the enabled range `(0.0, 1.0)` other than the explicit disabled
/// form `1.0` (zero, negative, above one, non-finite) fold to `1.0` with a
/// startup warning, so the operator learns the flag is inert instead of the
/// sampler silently ignoring it and `/props` echoing a value that never
/// applies. b10621 starts with such values too (its sampler treats them as
/// disabled), so startup does not reject them.
fn sanitize_typical_p_default(value: f32) -> f32 {
    if value.is_finite() && value > 0.0 && value <= 1.0 {
        value
    } else {
        tracing::warn!(
            "--typical {value} is outside the enabled range (0.0, 1.0]; \
             locally typical sampling stays disabled (1.0)"
        );
        1.0
    }
}

/// Resolve the per-request default token budget applied when a request omits
/// `max_tokens` / `n_predict`.
///
/// llama-server parity (issue #476): a negative `--n-predict` (`-1`, the
/// default) means "generate until the context window is full". It resolves to
/// the effective per-slot context window — an explicit `--ctx-size` (already
/// divided across slots into `per_slot_context_size`) when set, otherwise the
/// model's `max_position_embeddings` read from `config.json`, with the
/// historical 4096 used only when neither is available. A non-negative
/// `--n-predict N` is taken verbatim.
pub(super) fn resolve_default_max_tokens(
    n_predict: i32,
    per_slot_context_size: usize,
    model_path: &Path,
) -> usize {
    if n_predict >= 0 {
        return n_predict as usize;
    }
    if per_slot_context_size > 0 {
        return per_slot_context_size;
    }
    crate::read_model_context_window(model_path)
        .unwrap_or(crate::cli::max_tokens::DEFAULT_CONTEXT_WINDOW_FALLBACK)
}

pub(super) fn resolve_dry_penalty_last_n(value: i32) -> usize {
    // b10621 sentinels (#1436): the flag's documented -1 means "full
    // context", which is now the explicit DRY_FULL_HISTORY form; 0 disables
    // DRY (upstream's own sentinel) instead of the pre-#1436 full scan.
    if value < 0 {
        mlxcel_core::generate::DRY_FULL_HISTORY
    } else {
        value as usize
    }
}

/// Resolve, once per model load and off the request path, the two video inputs
/// a request used to resolve for itself on a Tokio worker (issue #1766).
///
/// Returns the `MLXCEL_VIDEO_DIR_ALLOWLIST` directories, canonicalized, for
/// [`AppState::with_video_dir_allowlist`]. For a checkpoint that takes video at
/// all, it also runs the ffmpeg/ffprobe probe, whose `OnceLock` is then warm
/// when the first clip arrives, and says so now when ffmpeg is missing rather
/// than leaving the operator to find out from a refused request.
///
/// A directory that does not exist yet when the server starts is dropped with
/// a warning and stays dropped: the list is resolved here and not per request.
/// The list is also scanned for group- or world-writable directories
/// ([`warn_on_insecure_video_allowlist`]) here rather than in [`start_server`]
/// alone, so a model the router loads warns the same way.
///
/// Used by: [`start_server`] (single-model server) and
/// `router_models::build_model_app` (one call per model the router loads).
pub(crate) fn resolve_video_request_inputs(support: ModelMediaSupport) -> Arc<Vec<PathBuf>> {
    if support.video() && !crate::multimodal::video::ffmpeg_available() {
        tracing::warn!(
            "The loaded model accepts video input, but `ffmpeg` and `ffprobe` are not both on \
             PATH, so every video request will be refused. The check is cached for the life of \
             the process: restart the server after installing ffmpeg."
        );
    }
    let allowlist = super::media::video_dir_allowlist_from_env();
    // A loose-mode allowlist directory is an operator-policy red flag even
    // though the fd-passing resolver closes the canonicalize-to-open race:
    // anyone with shell access can drop files into it.
    warn_on_insecure_video_allowlist(&allowlist);
    Arc::new(allowlist)
}

/// Walk the directories named in `MLXCEL_VIDEO_DIR_ALLOWLIST` once per model
/// load (server startup, or each model the router loads) and emit a
/// `tracing::warn!` for any entry whose group or world write bits are set
/// (hardening / follow-up).
///
/// Called from [`resolve_video_request_inputs`] with the list it resolved, so
/// each model load reads the env var once, and delegates the actual
/// permission check to
/// [`super::media::scan_insecure_allowlist_dirs`]. An empty list (the env var
/// empty or unset) makes this a no-op for operators who haven't opted into
/// the feature.
///
/// closed the dominant canonicalise → ffmpeg-open TOCTOU window
/// at the kernel level: every file open now uses `O_NOFOLLOW` (so a symlink
/// swap in the metadata→open gap returns `ELOOP` instead of silently
/// following the link), and subprocesses receive `/dev/fd/N` rather than a
/// path, so they cannot be redirected post-open regardless. Any residual
/// window is limited to the kernel-internal `namei` compare-and-swap race,
/// which is not practical to exploit. The startup warning is preserved as
/// defence-in-depth and operator-policy guidance: a writable upload
/// directory remains a policy red flag (anyone with shell access on the
/// host can drop arbitrary files into the sandbox), and restricting to
/// mode 0750 or stricter is the recommended posture.
///
/// On non-Unix targets this function emits a single warning when
/// `MLXCEL_VIDEO_DIR_ALLOWLIST` is set, because the `O_NOFOLLOW` +
/// fd-passing security layer is unavailable on those platforms. The
/// video-allowlist feature is a Linux/macOS capability; non-Unix operators
/// should leave the env var unset.
///
/// We log instead of refusing to start so that operators can still bring
/// the server up with a loose-mode directory while they fix the
/// permissions; the resolver itself is safe against the static path
/// checks (canonicalise + allowlist prefix + regular-file + extension)
/// and the fd-passing + `O_NOFOLLOW` guarantee.
fn warn_on_insecure_video_allowlist(allowlist: &[PathBuf]) {
    if allowlist.is_empty() {
        return;
    }
    #[cfg(not(unix))]
    {
        tracing::warn!(
            "{} is set but the O_NOFOLLOW + fd-passing security layer \
 is only available on Unix (Linux, macOS). \
             On this platform the video resolver falls back to path-only \
             mode, which retains a residual TOCTOU window. Leave \
             MLXCEL_VIDEO_DIR_ALLOWLIST unset on non-Unix deployments.",
            super::media::VIDEO_DIR_ALLOWLIST_ENV
        );
    }
    #[cfg(unix)]
    {
        let insecure = super::media::scan_insecure_allowlist_dirs(allowlist);
        for dir in insecure {
            tracing::warn!(
                "Allowlist directory '{}' is world/group-writable. The dominant \
                 TOCTOU race against video resolution is closed at the kernel level \
                 by the O_NOFOLLOW + fd-passing fix, but a writable \
                 upload directory remains a policy red flag. Restrict permissions \
                 to 0750 or stricter.",
                dir.display()
            );
        }
    }
}

/// Inspect the model's `config.json` and decide which media inputs the chat
/// handler should accept.
///
/// Failure modes are intentionally tolerant: if `config.json` is missing or
/// the type cannot be determined, the loaded model would have failed earlier
/// in startup; falling back to "no media support" here just means video
/// requests get a 400, which is the safe default.
pub(crate) fn detect_model_media_support(model_path: &Path) -> ModelMediaSupport {
    use crate::models::ModelType;

    // Image-only serving (empty path, #2825) has no chat checkpoint, and an
    // empty path would resolve to the working directory. No media support.
    if model_path.as_os_str().is_empty() {
        return ModelMediaSupport::none();
    }

    // b10621's `--no-mmproj` / `--no-mmproj-auto` refuses every media part,
    // whatever the checkpoint could do (issue #1451).
    if crate::server::media_admission_disabled() {
        tracing::info!("--no-mmproj: refusing image, audio and video content blocks");
        return ModelMediaSupport::none();
    }

    let model_type = match crate::models::get_model_type(model_path) {
        Ok(t) => t,
        Err(err) => {
            tracing::debug!(
                "Could not determine model type from {:?} for media-support detection: {err}; \
                 disabling media support",
                model_path
            );
            return ModelMediaSupport::default();
        }
    };

    // The ViT-backed Gemma 4 VLM and the encoder-free Gemma 4 Unified model
    // both consume `video_url` content blocks (issue #164). Kimi-VL / Kimi-VL
    // 2.5 (MoonViT 3D) also consume video via the shared Kimi media path
    // (issue #551). Inkling encodes evenly spaced adjacent frame pairs in its
    // HMLP temporal planes (#1323). Qwen-VL video follows the same Qwen runtime
    // used by CLI prompt expansion (#1166). The list itself lives next to
    // `get_model_type` so the CLI's `--video` handling reads the same one
    // (issue #1322).
    // Muse Glimmer takes video natively when the checkpoint declares a video
    // processor, as the original 1.0 and 1.5 releases do (issues #4131,
    // #4323); MLX conversions without one share the model type.
    let video_native = crate::models::model_has_native_video(model_type, model_path);
    if video_native {
        tracing::info!(
            "model_type={:?}: enabling native video_url content block support",
            model_type
        );
    }

    // Image and audio parts need a checkpoint with a vision/audio tower at all.
    // `is_vlm_model_type` is the same config.json-only predicate the model
    // registry uses, so a family that lands as `ModelKind::Vlm` is admitted
    // with no list here to update (issue #1451). A multimodal checkpoint whose
    // towers cannot take audio still refuses on the worker, where the loaded
    // family is known; this boundary only separates "could in principle" from
    // "text-only".
    let multimodal = crate::model_metadata::is_vlm_model_type(model_type);

    // Video *and* audio in one request needs a merge path that scatters both
    // into a single token stream, which today is only the encoder-free Gemma 4
    // Unified model (issue #1349). Mirror `LoadedModel::supports_video_with_audio`
    // when another family gains it.
    let video_with_audio = matches!(model_type, ModelType::Gemma4Unified | ModelType::Lfm3Omni);

    // Every other checkpoint with a vision tower answers a `video_url` block by
    // decoding the clip and sending the sampled frames as ordered images
    // (issue #1322). Keyed on `multimodal` rather than on a family list so a
    // new VLM gains the fallback the day it lands, and gated on
    // `!video_native` so a family that grows a real temporal path silently
    // stops using the substitute rather than doing both.
    // Muse Glimmer is excluded: a checkpoint with a video processor takes video
    // natively (above), and the CLI refuses `--video` on a conversion without
    // one (`validate_muse_glimmer_cli_unsupported_options`), so the HTTP
    // boundary refuses it there too rather than sending frames.
    let video_frames_fallback = multimodal
        && !video_native
        && !matches!(
            model_type,
            ModelType::MuseGlimmerVLM | ModelType::NemotronParseV35VLM
        );
    if video_frames_fallback {
        tracing::info!(
            "model_type={:?}: no native video path; video_url content blocks will be served as \
             ordered sampled frames",
            model_type
        );
    }

    // Inkling 2 is a multimodal family with no audio encoder: its checkpoints
    // hold only text and vision weights and its chat template raises on audio
    // parts (issue #3376). Refuse audio here, with the family's own reason,
    // before any clip is fetched. Inkling 1 (`InklingVLM`) has a real audio
    // tower and keeps `audio: multimodal`.
    let no_audio_encoder = matches!(model_type, ModelType::Inkling2VLM);

    ModelMediaSupport {
        image: multimodal,
        single_page_required: model_type == ModelType::NemotronParseV35VLM,
        audio: multimodal && !no_audio_encoder && model_type != ModelType::NemotronParseV35VLM,
        video_native,
        video_frames_fallback,
        video_with_audio,
        audio_refusal: no_audio_encoder.then_some(crate::server::media::INKLING2_AUDIO_REFUSAL),
        image_refusal: (model_type == ModelType::Mistral5)
            .then_some(crate::models::mistral5::IMAGE_REFUSAL),
    }
}

fn is_muse_glimmer_model_path(model_path: &Path) -> bool {
    matches!(
        crate::models::get_model_type(model_path),
        Ok(crate::models::ModelType::MuseGlimmerVLM | crate::models::ModelType::MuseGlimmer)
    )
}

/// Whether the OpenXLA engine serves this process's requests: an `xla-iree`
/// build with `MLXCEL_BACKEND=xla`, the provider's own test.
fn xla_serve_backend_active() -> bool {
    #[cfg(feature = "xla-iree")]
    {
        crate::server::xla_prompt_cache_guard::xla_serve_backend_selected()
    }
    #[cfg(not(feature = "xla-iree"))]
    {
        false
    }
}

fn xla_backend_requested_from_env() -> bool {
    std::env::var("MLXCEL_BACKEND")
        .ok()
        .is_some_and(|backend| backend.eq_ignore_ascii_case("xla"))
}

/// Which distributed flags a server launch sets (native Windows gate, #58).
///
/// Both server CLIs fill this from their arguments before resolving the model,
/// so a repo id is not downloaded only to be refused; `start_server` checks the
/// built [`ServerStartupConfig`] again for programmatic callers.
#[derive(Debug, Default, Clone, Copy)]
pub struct ServerDistributedFlags {
    pub pp_auto: bool,
    pub pp_peer: bool,
    pub distributed_config: bool,
    pub node_role: bool,
    pub peers: bool,
    pub prefill_peers: bool,
    pub decode_peers: bool,
    pub serving_bind: bool,
    pub pp_layers: bool,
    pub tp_size: usize,
}

impl ServerDistributedFlags {
    /// The first requested distributed flag, by its CLI name, or `None` for a
    /// single-node server.
    pub fn first_requested(&self) -> Option<&'static str> {
        [
            (self.pp_auto, "--pp-auto"),
            (self.pp_peer, "--pp-peer"),
            (self.distributed_config, "--distributed-config"),
            (self.node_role, "--node-role"),
            (self.peers, "--peers"),
            (self.prefill_peers, "--prefill-peers"),
            (self.decode_peers, "--decode-peers"),
            (self.serving_bind, "--serving-bind"),
            (self.pp_layers, "--pp-layers"),
            (self.tp_size > 1, "--tp-size"),
        ]
        .into_iter()
        .find_map(|(requested, flag)| requested.then_some(flag))
    }

    /// Fail when a distributed flag is set on a platform without distributed
    /// inference (native Windows).
    pub fn ensure_supported(&self) -> Result<()> {
        match self.first_requested() {
            Some(flag) => crate::distributed::ensure_distributed_supported(flag),
            None => Ok(()),
        }
    }
}

impl From<&ServerStartupConfig> for ServerDistributedFlags {
    fn from(startup: &ServerStartupConfig) -> Self {
        Self {
            pp_auto: startup.pp_auto.is_some(),
            pp_peer: startup.pp_peer,
            distributed_config: startup.distributed_config.is_some(),
            node_role: startup.node_role.is_some(),
            peers: !startup.peers.is_empty(),
            prefill_peers: !startup.prefill_peers.is_empty(),
            decode_peers: !startup.decode_peers.is_empty(),
            serving_bind: startup.serving_bind.is_some(),
            pp_layers: startup.pp_layers.is_some(),
            tp_size: startup.tp_size,
        }
    }
}

/// The first distributed flag this startup requests, by its CLI name.
#[cfg(test)]
fn server_distributed_request(startup: &ServerStartupConfig) -> Option<&'static str> {
    ServerDistributedFlags::from(startup).first_requested()
}

fn muse_glimmer_distributed_requested(startup: &ServerStartupConfig) -> bool {
    startup.distributed_config.is_some()
        || startup.node_role.is_some()
        || !startup.peers.is_empty()
        || !startup.prefill_peers.is_empty()
        || !startup.decode_peers.is_empty()
        || startup.serving_bind.is_some()
}

/// Refuse `--generation-mode` and its flags before loading when the server
/// cannot honor them (#3792, #4601). See
/// [`crate::server::nld_serve::validate_startup`] for the rules.
pub(super) fn validate_nld_generation_mode_startup(startup: &ServerStartupConfig) -> Result<()> {
    crate::server::nld_serve::validate_startup(&crate::server::nld_serve::NldServeStartup {
        model_path: &startup.model_path,
        generation_mode: startup.nld_generation_mode.as_deref(),
        options: &startup.nld_diffusion,
        parallel: startup.tp_size > 1
            || startup.pp_layers.is_some()
            || startup.pp_auto.is_some()
            || startup.pp_peer
            || startup.distributed_config.is_some(),
        draft_model: startup.draft_model_path.is_some(),
        no_batch: startup.no_batch,
        serving_mode: resolve_serving_mode(startup),
        max_batch_size: startup.max_batch_size,
        temperature: startup.temperature_was_set.then_some(startup.temperature),
    })
}

// Used by: server startup, WebUI next-load profile admission.
pub(super) fn validate_muse_glimmer_unsupported_startup(
    startup: &ServerStartupConfig,
) -> Result<()> {
    if !is_muse_glimmer_model_path(&startup.model_path) {
        return Ok(());
    }

    anyhow::ensure!(
        startup.adapter_path.is_none(),
        "Muse Glimmer VLM does not support LoRA/adapters; remove --adapter/--lora"
    );
    // The 1.0 v1 assistant was trained against the 1.0 target; a Glimmer 1.5
    // target (#4130) drafts with its own DFlash2 assistant (issue #4133).
    if let Some(draft_model_path) = &startup.draft_model_path
        && crate::loading::muse_glimmer_fractional_q4::is_glimmer_15_dir(&startup.model_path)
    {
        anyhow::ensure!(
            !mlxcel_core::drafter::dflash::is_muse_assistant_dir(draft_model_path),
            "the Muse Glimmer assistant ({}) was trained against Muse Glimmer 1.0; a Muse \
             Glimmer 1.5 target drafts with a DFlash2 drafter such as \
             meta-models/Muse-Glimmer-1.5-30B-INT4-assistant",
            draft_model_path.display()
        );
    }
    // Speculative decoding on Muse Glimmer is the DFlash round loop with the
    // Muse Glimmer assistant drafter (issue #1343) or a `DFlash2DraftModel`
    // drafter (issue #4133: z-lab/Muse-Glimmer-30B-DFlash2, the Glimmer 1.5
    // assistants), on the VLM wrapper and the text-only model alike. No MTP
    // drafter exists for the family, and any other DFlash-family drafter
    // reads residual streams of a width this target does not produce.
    match &startup.draft_model_path {
        None => anyhow::ensure!(
            startup.draft_kind.is_none() && startup.draft_block_size.is_none(),
            "Muse Glimmer takes --draft-kind and --draft-block-size only together with \
             --draft-model/--model-draft pointing at the Muse Glimmer assistant drafter \
             (model_type muse_glimmer_assistant) or a Muse Glimmer DFlash2 drafter \
             (architectures DFlash2DraftModel); remove them or add the drafter"
        ),
        Some(draft_model_path) => {
            anyhow::ensure!(
                mlxcel_core::drafter::dflash::is_muse_assistant_dir(draft_model_path)
                    || mlxcel_core::drafter::raon_dflash2::RaonDFlash2Config::is_raon_dflash2_dir(
                        draft_model_path
                    ),
                "Muse Glimmer supports speculative decoding only with the Muse Glimmer \
                 assistant drafter (model_type muse_glimmer_assistant, for example \
                 meta-models/Muse-Glimmer-30B-assistant) or a DFlash2 drafter (architectures \
                 DFlash2DraftModel, for example z-lab/Muse-Glimmer-30B-DFlash2 or \
                 meta-models/Muse-Glimmer-1.5-30B-INT4-assistant); {} declares neither. Point \
                 --draft-model/--model-draft at one of those or remove it",
                draft_model_path.display()
            );
            anyhow::ensure!(
                startup
                    .draft_kind
                    .as_deref()
                    .is_none_or(|kind| kind.eq_ignore_ascii_case("dflash")),
                "Muse Glimmer runs its drafters on the DFlash round loop only; --draft-kind \
                 {:?} is not a Muse Glimmer pairing, pass --draft-kind dflash or leave it unset",
                startup.draft_kind.as_deref().unwrap_or_default()
            );
        }
    }
    // `q4` stores the global layers as 4-bit and keeps the sliding
    // layers FP16 (issue #4134); the other quantized modes are not wired.
    anyhow::ensure!(
        matches!(
            startup.kv_cache_mode,
            mlxcel_core::cache::KVCacheMode::Fp16 | mlxcel_core::cache::KVCacheMode::Q4
        ) && !startup.batch_kv_quant.is_enabled(),
        "Muse Glimmer VLM does not support INT8/Turbo KV cache modes or batch KV \
         quantization because it owns mixed sliding/full caches; use --kv-cache-mode \
         fp16 or q4 and leave --kv-bits 0"
    );
    anyhow::ensure!(
        startup.tp_size == 1,
        "Muse Glimmer VLM does not support tensor-parallel inference yet; use --tp-size 1"
    );
    anyhow::ensure!(
        startup.pp_layers.is_none()
            && startup.pp_auto.is_none()
            && !startup.pp_peer
            && !startup.enable_elastic_pp,
        "Muse Glimmer VLM does not support pipeline-parallel inference yet; remove \
         --pp-* and elastic-PP flags"
    );
    anyhow::ensure!(
        !muse_glimmer_distributed_requested(startup),
        "Muse Glimmer VLM does not support distributed or disaggregated serving yet; \
         run a single-process MLX server"
    );
    anyhow::ensure!(
        !xla_backend_requested_from_env(),
        "Muse Glimmer VLM does not support XLA/IREE/OpenXLA execution yet; unset \
         MLXCEL_BACKEND=xla"
    );

    Ok(())
}

/// The 54 names b10621 accepts on `--chat-template` in place of a Jinja template.
///
/// Its `--chat-template` takes either template *text* or one of these built-in
/// identifiers, and the help lists them. mlxcel has no built-in template
/// library: an MLX checkpoint ships its own template in `tokenizer_config.json`
/// and mlxcel renders that. Passing a bare name here would be taken as the
/// template itself, so every prompt would render to the literal string
/// `chatml`, which is why it is detected and refused rather than accepted
/// (issue #1447). Verbatim from the b10621 `--help` text.
const B10621_BUILTIN_CHAT_TEMPLATES: &[&str] = &[
    "bailing",
    "bailing-think",
    "bailing2",
    "chatglm3",
    "chatglm4",
    "chatml",
    "command-r",
    "deepseek",
    "deepseek-ocr",
    "deepseek2",
    "deepseek3",
    "exaone-moe",
    "exaone3",
    "exaone4",
    "falcon3",
    "gemma",
    "gigachat",
    "glmedge",
    "gpt-oss",
    "granite",
    "granite-4.0",
    "granite-4.1",
    "grok-2",
    "hunyuan-dense",
    "hunyuan-moe",
    "hunyuan-vl",
    "kimi-k2",
    "llama2",
    "llama2-sys",
    "llama2-sys-bos",
    "llama2-sys-strip",
    "llama3",
    "llama4",
    "megrez",
    "minicpm",
    "mistral-v1",
    "mistral-v3",
    "mistral-v3-tekken",
    "mistral-v7",
    "mistral-v7-tekken",
    "monarch",
    "openchat",
    "orion",
    "pangu-embedded",
    "phi3",
    "phi4",
    "rwkv-world",
    "seed_oss",
    "smolvlm",
    "solar-open",
    "vicuna",
    "vicuna-orca",
    "yandex",
    "zephyr",
];

/// True when `value` is one of b10621's built-in chat-template names rather
/// than a Jinja template.
#[must_use]
pub fn is_b10621_builtin_chat_template(value: &str) -> bool {
    B10621_BUILTIN_CHAT_TEMPLATES.contains(&value.trim())
}

/// Refuse a `--chat-template` value that names a b10621 built-in template.
///
/// Called from both binaries before the model reference resolves, so the
/// mistake is reported immediately rather than after a load; the same guard
/// sits inside [`resolve_chat_template`] as the backstop for any other caller.
///
/// # Errors
///
/// Returns the diagnostic when `value` is a built-in name.
pub fn ensure_chat_template_is_not_a_builtin_name(value: &str) -> Result<()> {
    if is_b10621_builtin_chat_template(value) {
        anyhow::bail!(
            "--chat-template {} names one of llama-server's built-in chat templates. \
             mlxcel has no built-in template library: an MLX checkpoint carries its own \
             template in tokenizer_config.json, which is what mlxcel renders by default, and \
             this flag takes Jinja template text. Drop the flag to use the checkpoint's own \
             template, or pass the template itself with --chat-template-file <PATH>.",
            value.trim()
        );
    }
    Ok(())
}

/// Resolve chat template from override string, file, or model's tokenizer metadata.
///
/// `--chat-template` and `--chat-template-file` write the same field upstream,
/// so whichever appears last on the command line wins there. clap gives no
/// order, so the inline template wins here and a collision is logged rather
/// than resolved in silence; the manifest records the ordering difference
/// (issue #1447).
pub(super) fn resolve_chat_template(
    template_override: Option<&str>,
    template_file: Option<&Path>,
    model_path: &Path,
) -> Result<ChatTemplateProcessor> {
    if let Some(template) = template_override {
        // A bare built-in name is not a template. Taken literally it would
        // render every prompt to the name itself, so it is refused with the
        // two ways to supply the real thing.
        ensure_chat_template_is_not_a_builtin_name(template)?;
        if template_file.is_some() {
            tracing::warn!(
                "--chat-template and --chat-template-file are both set; the inline template \
                 wins (llama-server applies whichever came last on the command line)"
            );
        }
        return Ok(ChatTemplateProcessor::with_override_template(
            template.to_string(),
        ));
    }
    if let Some(path) = template_file {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read chat template file: {:?}", path))?;
        return Ok(ChatTemplateProcessor::with_override_template(content));
    }
    Ok(ChatTemplateProcessor::from_model_path(model_path)?.unwrap_or_default())
}

/// Whether `start_server` serves without the chat tokenizer and chat template,
/// so it can skip [`load_chat_front`].
///
/// A server only qualifies when it is known never to read them. Everything
/// else must keep loading them, because the missing-tokenizer error in
/// [`load_chat_front`] is the only startup check that stops a checkpoint
/// without a tokenizer: a failed side-model load (embedding, Whisper) only
/// logs and leaves its routes answering 501.
///
/// - A sole side model (#2825, #3942): there is no chat checkpoint at all, and
///   every route that would read the tokenizer refuses in this mode.
/// - Kokoro: a phoneme-input TTS model that ships no tokenizer file. It reads
///   its phoneme vocab from `config.json` and serves `/v1/audio/speech`
///   only, so loading the chat front would stop the server with "No tokenizer
///   found" before the TTS wiring runs. Only a plain single-node server
///   qualifies: the disaggregated roles front a chat model and have no TTS
///   wiring at all. A config that names another architecture does not qualify
///   either, because Kokoro detection is a heuristic (see
///   [`is_genuine_kokoro_checkpoint`]).
///
/// This is deliberately a list of verified cases rather than a rule such as
/// "every non-chat model": an embedding or Whisper checkpoint without a
/// tokenizer would then start and serve nothing instead of failing at startup.
fn chat_front_unused(
    model_path: &Path,
    no_chat: bool,
    serving_mode: crate::distributed::disaggregated::ServingMode,
) -> bool {
    // The model path is empty then, so it never reaches detection.
    no_chat
        || (serving_mode == crate::distributed::disaggregated::ServingMode::Hybrid
            && is_genuine_kokoro_checkpoint(model_path))
}

/// Whether `model_path` is a Kokoro checkpoint and not merely detected as one.
///
/// Detection accepts an `istftnet` config block or a `kokoro-v1_0.safetensors`
/// file, and runs before the `model_type` dispatch, so a chat checkpoint with
/// a stray file of that name also detects as Kokoro. Published Kokoro configs
/// carry no `model_type`, so one naming another architecture is not Kokoro and
/// must keep the missing-tokenizer failure.
fn is_genuine_kokoro_checkpoint(model_path: &Path) -> bool {
    if !matches!(
        crate::models::get_model_type(model_path),
        Ok(crate::models::ModelType::Kokoro)
    ) {
        return false;
    }
    let Ok(config) = std::fs::read_to_string(model_path.join("config.json")) else {
        return false;
    };
    let Ok(config) =
        serde_json::from_str::<serde_json::Value>(&crate::models::sanitize_config_json(&config))
    else {
        return false;
    };
    match config.get("model_type").and_then(serde_json::Value::as_str) {
        None => true,
        Some(model_type) => model_type.eq_ignore_ascii_case("kokoro"),
    }
}

/// Load the Kokoro TTS provider for a primary `-m` Kokoro checkpoint.
///
/// A failure is fatal, like a failed realtime engine load. The audio slot is
/// the only thing this checkpoint can serve, and [`chat_front_unused`] has
/// already skipped the tokenizer check that used to stop such a server, so
/// logging and continuing would leave a process that answers 501 forever.
fn load_primary_kokoro_tts(
    model_path: &Path,
    queue_depth: usize,
    request_timeout: std::time::Duration,
) -> Result<Arc<dyn crate::server::audio_model::AudioModelProvider>> {
    let provider = crate::server::kokoro_tts::KokoroTtsProvider::load(
        model_path,
        queue_depth,
        request_timeout,
    )
    .with_context(|| format!("Failed to load Kokoro text-to-speech model from {model_path:?}"))?;
    Ok(Arc::new(provider))
}

/// Load the tokenizer and the chat template the way `start_server` does,
/// including the `enable_thinking` default for checkpoints whose tokenizer
/// recognizes a think marker pair. Shared with the in-process server
/// ([`crate::server::in_process`]) so `mlxcel run` renders prompts exactly as
/// `/v1/chat/completions` does (issue #2173).
pub(crate) fn load_chat_front(
    startup: &ServerStartupConfig,
) -> Result<(crate::tokenizer::MlxcelTokenizer, ChatTemplateProcessor)> {
    let mut chat_template = resolve_chat_template(
        startup.chat_template.as_deref(),
        startup.chat_template_file.as_deref(),
        &startup.model_path,
    )?;
    let tokenizer = crate::tokenizer::load_tokenizer(&startup.model_path)?;

    // The one `enable_thinking` default every front applies
    // (`server::chat_front`, #2176): on when the tokenizer recognizes a think
    // marker pair, except for a template that wants thinking off (issue
    // #686). Per-request kwargs and `--chat-template-kwargs` still win via
    // `merge_server_and_request`.
    if crate::server::chat_front::apply_thinking_default(&mut chat_template, &tokenizer) {
        let thinking_markers =
            tokenizer.infer_thinking_markers_with_template(Some(chat_template.template_source()));
        // mlx-lm#1974: a template that writes `<think>` as text turns the
        // default on even without a vocabulary token, so say which one did.
        let marker_source = if tokenizer.infer_thinking_markers().has_thinking() {
            "vocab"
        } else {
            "template"
        };
        tracing::info!(
            marker_source,
            think_start = ?thinking_markers.think_start,
            think_end = ?thinking_markers.think_end,
            think_start_tokens_len = thinking_markers
                .think_start_tokens
                .as_ref()
                .map(Vec::len)
                .unwrap_or(0),
            think_end_tokens_len = thinking_markers
                .think_end_tokens
                .as_ref()
                .map(Vec::len)
                .unwrap_or(0),
            "Tokenizer recognizes a think marker pair; defaulting \
             chat_template kwarg `enable_thinking=true` (\
             upstream PR #1114)"
        );
    }
    Ok((tokenizer, chat_template))
}

/// Parse a preemption policy string from CLI into the enum.
///
/// Accepts "longest-first" (default) and "lowest-priority" (case-insensitive).
fn parse_preemption_policy(s: &str) -> crate::server::PreemptionPolicy {
    match s.trim().to_ascii_lowercase().as_str() {
        "lowest-priority" | "lowestpriority" => crate::server::PreemptionPolicy::LowestPriority,
        _ => crate::server::PreemptionPolicy::LongestFirst,
    }
}

fn resolve_decode_storage_backend() -> crate::server::DecodeStorageBackend {
    match std::env::var("MLXCEL_SERVER_DECODE_STORAGE") {
        Ok(raw) => match raw.parse::<crate::server::DecodeStorageBackend>() {
            Ok(backend) => backend,
            Err(err) => {
                tracing::warn!(
                    "{err}; falling back to automatic decode storage selection (set MLXCEL_SERVER_DECODE_STORAGE=auto|dense|paged)"
                );
                crate::server::DecodeStorageBackend::Auto
            }
        },
        Err(_) => crate::server::DecodeStorageBackend::Auto,
    }
}

/// Derive the disaggregated serving role from `--node-role` (#126 B2). The
/// role string is validated in `resolve_distributed_startup`, so a parse
/// failure here falls back to the single-node `Hybrid` default rather than
/// erroring a second time. Absent `--node-role` is `Hybrid` (the
/// byte-identical single-node path). "router" is special-cased before the
/// `NodeRole` parse: the router has no `NodeRole` variant but does have a
/// `ServingMode` variant.
fn resolve_serving_mode(
    startup: &ServerStartupConfig,
) -> crate::distributed::disaggregated::ServingMode {
    use crate::distributed::disaggregated::ServingMode;
    if startup
        .node_role
        .as_deref()
        .map(|r| r.eq_ignore_ascii_case("router"))
        .unwrap_or(false)
    {
        return ServingMode::Router;
    }
    startup
        .node_role
        .as_deref()
        .and_then(|role| role.parse::<NodeRole>().ok())
        .map(ServingMode::from_node_role)
        .unwrap_or(ServingMode::Hybrid)
}

pub(super) fn build_server_config(
    startup: &ServerStartupConfig,
    api_keys: crate::server::ApiKeys,
) -> ServerConfig {
    let tensor_parallel = shard_config_from_cli(
        startup.tp_size,
        &startup.tp_moe_mode,
        &startup.tp_embedding_mode,
        &startup.tp_lm_head_mode,
    )
    .expect("tensor parallel config was already validated during startup");
    let max_batch_size = startup.max_batch_size.unwrap_or(startup.n_parallel).max(1);
    let context_size = resolve_parallel_context_size(
        startup.ctx_size,
        startup.n_parallel,
        startup.max_batch_size,
        startup.no_batch,
        startup.kv_unified,
    );
    let max_kv_size = resolve_context_kv_cap(context_size, startup.max_kv_size);
    let sampling_defaults = resolve_generation_sampling_defaults(startup);
    let serving_mode = resolve_serving_mode(startup);

    ServerConfig {
        // Populated by `start_server` after the AIP_* environment variables
        // resolve (#1456); the builder itself never reads the environment.
        gcp: None,
        reasoning_format: startup.reasoning_format,
        reasoning_alias_field: startup.reasoning_alias_field,
        skip_chat_parsing: startup.skip_chat_parsing,
        no_prefill_assistant: startup.no_prefill_assistant,
        reasoning_budget_message: startup.reasoning_budget_message.clone(),
        api_keys,
        decode_timeout_seconds: startup.decode_timeout,
        stall_timeout_seconds: startup.stall_timeout,
        sleep_idle_seconds: startup.sleep_idle_seconds,
        api_prefix: startup.api_prefix.clone(),
        sse_ping_interval: startup.sse_ping_interval,
        model_alias: startup.model_alias.clone(),
        model_aliases: startup.model_aliases.clone(),
        context_size,
        context_size_total: startup.ctx_size,
        explicit_max_kv_size: startup.max_kv_size,
        kv_unified: startup.kv_unified,
        n_parallel: startup.n_parallel,
        enable_slots_endpoint: startup.enable_slots,
        enable_props_endpoint: startup.enable_props,
        enable_settings_endpoint: startup.enable_settings,
        slot_save_path: startup.slot_save_path.clone(),
        model_tags: startup
            .tags
            .as_deref()
            .map(crate::server::model_source::parse_model_aliases)
            .unwrap_or_default(),
        lora_adapters: startup.lora_adapters.clone(),
        lora_runtime: startup.lora_runtime.clone(),
        spm_infill: startup.spm_infill,
        embd_normalize: startup.embd_normalize,
        embedding_serving_mode: startup.embedding_serving_mode,
        enable_metrics_endpoint: startup.enable_metrics,
        default_temperature: sampling_defaults.temperature,
        default_top_p: sampling_defaults.top_p,
        default_top_k: sampling_defaults.top_k,
        default_min_p: sampling_defaults.min_p,
        default_typical_p: sanitize_typical_p_default(startup.typical_p),
        default_top_n_sigma: sanitize_top_n_sigma_default(startup.top_n_sigma),
        default_xtc_probability: startup.xtc_probability,
        default_xtc_threshold: startup.xtc_threshold,
        default_ignore_eos: startup.ignore_eos,
        default_stop_sequences: startup.reverse_prompt.clone(),
        default_repetition_penalty: sampling_defaults.repeat_penalty,
        default_repetition_context_size: sampling_defaults.repeat_last_n,
        default_max_tokens: sampling_defaults.max_new_tokens.unwrap_or_else(|| {
            resolve_default_max_tokens(startup.n_predict, context_size, &startup.model_path)
        }),
        default_seed: startup.seed,
        default_frequency_penalty: startup.frequency_penalty,
        default_presence_penalty: sampling_defaults.presence_penalty,
        default_dry_multiplier: startup.dry_multiplier,
        default_dry_base: sanitize_dry_base_default(startup.dry_base),
        default_dry_allowed_length: startup.dry_allowed_length,
        default_dry_penalty_last_n: resolve_dry_penalty_last_n(startup.dry_penalty_last_n),
        // b10621 value domain (#1485): breaker STRINGS, with the upstream
        // default set applied when the flag is absent and the `none`
        // sentinel clearing it. Breaker token data is derived from these
        // strings against the vocabulary at enqueue time, where the
        // tokenizer lives.
        default_dry_sequence_breakers: crate::server::dry_breakers::resolve_breaker_strings(
            &startup.dry_sequence_breakers,
        ),
        default_grammar: startup.grammar.clone(),
        default_mirostat: startup.mirostat,
        default_mirostat_tau: startup.mirostat_tau,
        default_mirostat_eta: startup.mirostat_eta,
        default_dynatemp_range: startup.dynatemp_range,
        default_dynatemp_exponent: startup.dynatemp_exponent,
        default_adaptive_target: startup.adaptive_target,
        default_adaptive_decay: startup.adaptive_decay,
        default_adaptive_p_named: check_sampler_order(
            startup.samplers.as_deref(),
            startup.sampler_seq.as_deref(),
        )
        .unwrap_or(false),
        default_logit_bias: startup.logit_bias.clone(),
        draft_model_path: startup.draft_model_path.clone(),
        num_draft_tokens: startup.draft_max,
        // forward the speculative-decoding selector flags
        // verbatim. Reconciliation against the drafter `config.json`
        // and dispatch into `MtpGenerator` / `DFlashGenerator` / plain
        // decode happens later inside the continuous-batching worker,
        // when both the drafter path and the resolved kind are known.
        draft_kind: startup.draft_kind.clone(),
        draft_block_size: startup.draft_block_size,
        prompt_lookup_max_batch: startup.prompt_lookup_max_batch,
        max_batch_size,
        max_queue_depth: startup.max_queue_depth,
        audio_queue_depth: startup.audio_queue_depth,
        audio_request_timeout_secs: startup.audio_request_timeout_secs,
        embedding_model_path: startup.embedding_model_path.clone(),
        embedding_batch_size: startup.embedding_batch_size,
        embedding_max_length: startup.embedding_max_length,
        embedding_queue_depth: startup.embedding_queue_depth,
        embedding_request_timeout_secs: startup.embedding_request_timeout_secs,
        reranker_model_path: startup.reranker_model_path.clone(),
        rerank_batch_size: startup.rerank_batch_size,
        prefill_chunk_size: startup.prefill_chunk_size,
        prefill_chunk_size_contended: startup.prefill_chunk_size_contended,
        // #1011: pass the explicit --prefill-grant-interval through untouched
        // (the scheduler resolves env / shipped default when this is None).
        prefill_grant_interval: startup.prefill_grant_interval,
        max_num_batched_tokens: startup.max_num_batched_tokens,
        enable_preemption: startup.enable_preemption,
        preemption_policy: parse_preemption_policy(&startup.preemption_policy),
        no_batch: startup.no_batch,
        max_batch_prefill: startup.max_batch_prefill.max(1),
        // #715: pass the explicit --max-batch-prefill-tokens through untouched
        // (the scheduler resolves env / derived default when this is None).
        max_batch_prefill_tokens: startup.max_batch_prefill_tokens,
        decode_storage_backend: startup
            .decode_storage_backend
            .unwrap_or_else(resolve_decode_storage_backend),
        pipeline_parallel_runtime: startup.pp_layers.as_ref().map(|layers| {
            PipelineParallelRuntimeConfig::InProcess {
                layers: layers.clone(),
                micro_batch_size: startup.pp_micro_batch_size.max(1),
            }
        }),
        remote_pipeline_stage: None,
        tensor_parallel,
        vision_cache_size: startup.vision_cache_size,
        // Clamped here rather than at the flag so every front (mlxcel serve,
        // mlxcel-server, the router's per-model configs) gets the same floor
        // without each one repeating the check.
        video_max_frames: startup
            .video_max_frames
            .max(crate::multimodal::video::MIN_FALLBACK_MAX_FRAMES),
        video_fps: if startup.video_fps > 0.0 {
            startup.video_fps
        } else {
            crate::multimodal::video::DEFAULT_FPS
        },
        video_num_frames: startup.video_num_frames,
        video_min_frames: startup.video_min_frames,
        lang_bias_config: startup.lang_bias_config.clone(),
        reasoning_budget: startup.reasoning_budget,
        chat_template_kwargs: startup.chat_template_kwargs.clone(),
        // wire the CLI/env-resolved policy through instead of
        // always using the compiled-in default.
        prompt_cache: startup.prompt_cache.clone(),
        // Wire the resolved KV cache mode through so the
        // model worker can apply it when constructing per-sequence generators.
        kv_cache_mode: startup.kv_cache_mode,
        // wire the resolved batch KV quant config through so
        // the continuous-batching scheduler can apply per-layer modes
        // (with the last-layer skip) at sequence allocation time.
        batch_kv_quant: startup.batch_kv_quant,
        // Issue #57: forward the resolved per-slot context cap (optionally
        // tightened by `--max-kv-size`) so the scheduler can apply a head-trim
        // policy to plain `KVCache` instances. `None` means no explicit
        // context or max-KV bound was configured.
        max_kv_size,
        // b10621 context-retention policy (#1472): whether the bound above is
        // enforced by shifting or by stopping, and the default retained
        // prefix when it shifts.
        context_shift: startup.context_shift,
        n_keep: startup.n_keep,
        swa_full: startup.swa_full,
        // forward the paged KV block-budget directive verbatim; the worker
        // resolves it to a concrete block count once the model is loaded.
        kv_cache_budget: startup.kv_cache_budget,
        // issue #2088: resolve the admission watermark to its default here.
        kv_admission_watermark: crate::server::clamp_kv_admission_watermark(
            startup
                .kv_admission_watermark
                .unwrap_or(crate::server::DEFAULT_KV_ADMISSION_WATERMARK),
        ),
        // forward the experimental VLM prefix-cache toggle (#124 step c).
        enable_vlm_prefix_cache: startup.enable_vlm_prefix_cache,
        // forward the validated CORS allow-list (#244); `None` keeps permissive.
        cors_policy: startup.cors_policy.clone(),
        // disaggregated serving role derived from `--node-role` (#126 B2).
        serving_mode,
        // disaggregated serving-role network addresses (#126 B3b2a): the
        // worker uses these to bind its role transport and reach its handoff
        // peer when `serving_mode` is non-hybrid.
        prefill_peers: startup.prefill_peers.clone(),
        decode_peers: startup.decode_peers.clone(),
        serving_bind: startup.serving_bind,
        // Resolved by `start_server` from the cluster secret sources before
        // any bind or load (#2655); the builder itself reads no secret.
        cluster_auth: None,
        // serve-level diffusion knobs (#217 phase 3); consumed only by the
        // DiffusionGemma worker loop.
        max_denoising_steps: startup.max_denoising_steps,
        diffusing_interval: startup.diffusing_interval,
        diffusion_sampler: startup.diffusion_sampler.clone(),
        diffusion_threshold: startup.diffusion_threshold,
        nld_generation_mode: startup.nld_generation_mode.clone(),
        nld_diffusion: startup.nld_diffusion.clone(),
        // Global loop-detection override (issue #432) from `MLXCEL_LOOP_DETECTION`.
        // `None` means the per-family auto-enable policy applies.
        loop_detection: resolve_loop_detection_env(),
        // Whether the loaded model is in the Gemma 4 family. Combined with the
        // per-request tool-shaped prompt flag (issues #967 and #977), this turns
        // on the loop-detection default for protected traffic; plain and
        // grammar-only requests stay disabled.
        model_is_gemma4_family: detect_gemma4_family(&startup.model_path),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ResolvedGenerationSamplingDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub max_new_tokens: Option<usize>,
}

/// The server's default sampler when a request names none of its own.
///
/// A flag that was passed always wins. Otherwise a checkpoint whose
/// `generation_config.json` names any of `temperature`, `top_p`, `top_k` or
/// `min_p` decides all four, the way SGLang's default
/// (`--sampling-defaults model`) and vLLM's (`--generation-config auto`) do:
/// a field it names is used, a field it leaves out is off (`top_p` 1.0,
/// `top_k` 0, `min_p` 0.0, `temperature` 1.0), rather than llama-server's
/// 0.95 / 40 / 0.05 / 0.8 filling the gaps. Gemma 4 names temperature, top_k
/// and top_p, so its requests sample with min-p off, as they do on SGLang
/// and vLLM. A checkpoint without those fields keeps the llama-server
/// defaults.
pub(super) fn resolve_generation_sampling_defaults(
    startup: &ServerStartupConfig,
) -> ResolvedGenerationSamplingDefaults {
    let config_defaults = crate::read_generation_config_defaults(&startup.model_path);
    let model_sampler = config_defaults.temperature.is_some()
        || config_defaults.top_p.is_some()
        || config_defaults.top_k.is_some()
        || config_defaults.min_p.is_some();
    let from_model = |value: Option<f32>, off: f32, flag: f32| {
        if model_sampler {
            value.unwrap_or(off)
        } else {
            flag
        }
    };
    ResolvedGenerationSamplingDefaults {
        temperature: if startup.temperature_was_set {
            startup.temperature
        } else {
            from_model(config_defaults.temperature, 1.0, startup.temperature)
        },
        top_p: if startup.top_p_was_set {
            startup.top_p
        } else {
            from_model(config_defaults.top_p, 1.0, startup.top_p)
        },
        top_k: if startup.top_k_was_set {
            startup.top_k
        } else if model_sampler {
            config_defaults.top_k.unwrap_or(0)
        } else {
            startup.top_k
        },
        min_p: if startup.min_p_was_set {
            startup.min_p
        } else {
            from_model(config_defaults.min_p, 0.0, startup.min_p)
        },
        repeat_penalty: if startup.repeat_penalty_was_set {
            startup.repeat_penalty
        } else {
            config_defaults
                .repetition_penalty
                .unwrap_or(startup.repeat_penalty)
        },
        repeat_last_n: if config_defaults.full_repetition_history && !startup.repeat_last_n_was_set
        {
            i32::MAX as usize
        } else {
            startup.repeat_last_n
        },
        max_new_tokens: config_defaults
            .max_new_tokens
            .filter(|_| startup.n_predict < 0),
        presence_penalty: resolve_presence_penalty_default(
            startup,
            config_defaults.presence_penalty,
        ),
    }
}

/// The server's default presence penalty: `--presence-penalty` when passed,
/// else `generation_config.json`'s (Transformers applies it on every
/// `generate` step), else the flag's 0.0 default. A request's own
/// `presence_penalty` still overrides it (issue #3457).
fn resolve_presence_penalty_default(startup: &ServerStartupConfig, config: Option<f32>) -> f32 {
    match config {
        Some(value) if !startup.presence_penalty_was_set => {
            tracing::info!(
                "Default presence_penalty {value} from {}/generation_config.json \
                 (pass --presence-penalty to override)",
                startup.model_path.display()
            );
            value
        }
        _ => startup.presence_penalty,
    }
}

/// Whether `model_path` loads a Gemma 4 family model (`Gemma4`, `Gemma4VLM`, or
/// `Gemma4Unified`). Used to gate the issue #432 loop-detection auto-enable. A
/// detection error (unreadable config) returns `false`, preserving the baseline.
fn detect_gemma4_family(model_path: &Path) -> bool {
    use crate::models::ModelType;

    // Image-only serving has no chat checkpoint (#2825), and an empty path
    // would resolve to the working directory.
    if model_path.as_os_str().is_empty() {
        return false;
    }
    matches!(
        crate::models::get_model_type(model_path),
        Ok(ModelType::Gemma4 | ModelType::Gemma4VLM | ModelType::Gemma4Unified)
    )
}

/// Parse the `MLXCEL_LOOP_DETECTION` global override (issue #432).
///
/// Accepted values (case-insensitive):
/// - unset / empty: `None` (the per-family auto-enable policy applies).
/// - `off` / `0` / `none` / `false` / `disabled`: force-disable for every
///   request (`Some(disabled)`), still overridable per request.
/// - `on` / `default` / `true` / `enabled`: force the recommended threshold
///   (`min=1, max=20, count=12`).
/// - `MIN,MAX,COUNT` or `MIN:MAX:COUNT`: an explicit triple, e.g. `1,20,12`.
///
/// A malformed value warns and returns `None` so a typo does not silently
/// change generation behavior.
pub fn resolve_loop_detection_env() -> Option<mlxcel_core::LoopDetectionConfig> {
    let raw = std::env::var("MLXCEL_LOOP_DETECTION").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "off" | "0" | "none" | "false" | "disabled" => {
            return Some(mlxcel_core::LoopDetectionConfig::disabled());
        }
        "on" | "default" | "true" | "enabled" => {
            return Some(crate::server::request_options::LOOP_DETECTION_RECOMMENDED);
        }
        _ => {}
    }
    let parts: Vec<&str> = trimmed.split([',', ':']).map(str::trim).collect();
    if parts.len() == 3
        && let (Ok(min), Ok(max), Ok(count)) = (
            parts[0].parse::<usize>(),
            parts[1].parse::<usize>(),
            parts[2].parse::<usize>(),
        )
    {
        return Some(mlxcel_core::LoopDetectionConfig::new(min, max, count));
    }
    tracing::warn!(
        "MLXCEL_LOOP_DETECTION=\"{raw}\" is not valid; expected off/on or MIN,MAX,COUNT \
         (e.g. 1,20,12). Ignoring."
    );
    None
}

/// Install the tracing subscriber for a server run.
///
/// `--log-disable` wins over every other logging option and installs nothing,
/// exactly as b10621's `common_log_pause` does. Otherwise the destination,
/// format, verbosity precedence, log-file permissions, and secret redaction
/// all live in [`crate::server::logging`]; this function only decides whether
/// to call it and reports the resolved configuration once a subscriber
/// exists to report it into (#1448).
fn initialize_server_logging(startup: &ServerStartupConfig) -> Result<()> {
    if startup.log_disable {
        return Ok(());
    }
    let summary = crate::server::logging::install(
        &startup.log_format,
        startup.log_file.as_deref(),
        startup.verbose,
    )?;
    tracing::debug!("{summary}");
    Ok(())
}

/// Why the startup text warmup does not run for a model of `model_type`, or
/// `None` when it runs. Shared by `start_server` and the in-process server
/// (issue #2173) so both skip the same families.
pub(crate) fn startup_warmup_skip_reason(
    model_type: Option<crate::models::ModelType>,
) -> Option<&'static str> {
    use crate::models::ModelType;
    match model_type? {
        // Nemotron VoiceChat (issues #1374, #1376) has no chat worker to warm;
        // its `/v1/realtime` engine thread warms EAR-TTS when a session opens.
        ModelType::NemotronVoiceChat => {
            Some("Skipping text warmup for Nemotron VoiceChat (served on /v1/realtime)")
        }
        // These tasks need an image, so their first page request warms the model.
        ModelType::Florence2VLM | ModelType::NemotronParseVLM | ModelType::NemotronParseV35VLM => {
            Some("Skipping text warmup for an image-task model that requires a page or image")
        }
        _ => None,
    }
}

/// Run the startup one-token warmup for the chat model at `model_path`,
/// unless [`startup_warmup_skip_reason`] says its family cannot take it or the
/// node runs a disaggregated role loop, which generates nothing over the
/// request channel the warmup uses (#4263). A failed warmup is logged and never
/// fatal: the first real request pays the cost instead.
pub(crate) fn run_startup_warmup(model_path: &Path, model_provider: &ModelProvider) {
    if let Some(role) = model_provider.serving_role() {
        tracing::info!(
            "Skipping text warmup on a disaggregated {} node; its first request warms the model",
            role.name()
        );
        return;
    }
    let model_type = crate::models::get_model_type(model_path).ok();
    if let Some(reason) = startup_warmup_skip_reason(model_type) {
        tracing::info!("{reason}");
        return;
    }
    tracing::info!("Warming up model...");
    match warmup_model(model_provider) {
        Ok(()) => tracing::info!("Warmup complete"),
        Err(err) => tracing::warn!("Warmup failed (non-fatal): {}", err),
    }
}

pub(crate) fn warmup_model(model_provider: &ModelProvider) -> Result<()> {
    model_provider.generate(
        "Hello".to_string(),
        ServerGenerateOptions {
            diffusion: Default::default(),
            admission_notification: None,
            count_prompt_only: false,
            // Inert: the generation bounds are native-route fields (#1477).
            n_indent: 0,
            t_max_predict_ms: None,
            reasoning_budget_message: None,
            retention: Default::default(),
            max_tokens: 1,
            sampling: SamplingConfig::greedy(),
            stop_sequences: None,
            ignore_eos: false,
            priority: crate::server::batch::RequestPriority::Normal,
            lora_scales: None,
            logprobs: Default::default(),
            dry_breaker_strings: None,
            logit_bias: Vec::new(),
            logit_bias_texts: Vec::new(),
            post_sampling_probs: false,
            reasoning_budget: Default::default(),
            // warmup prompt is the raw literal "Hello", not a
            // chat-templated prompt with `<think>\n` priming, so treat the
            // first token as not-yet-in-block.
            thinking_enter_block_on_start: false,
            thinking_primed_close: None,
            // Warmup is not a client request; nothing can control it.
            reasoning_control: None,
            // Warmup bypasses the prompt cache entirely — a single literal
            // "Hello" is not worth donating back.
            prompt_cache_ctx: None,
            // Warmup never asks for structured output.
            structured: None,
            grammar: None,
            // Warmup is text-only; no image budget to override.
            image_soft_tokens: None,
            cache_salt_seed: None,
            // Warmup carries no media, so the frame knobs never apply.
            video_num_frames: None,
            video_min_frames: None,
            pre_rendered_prompt_tokens: None,
            model_reasoning_effort: None,
        },
    )?;
    Ok(())
}

#[cfg_attr(not(test), allow(dead_code))]
fn validate_tensor_parallel_startup(startup: &ServerStartupConfig) -> Result<()> {
    resolve_tensor_parallel_runtime_support(startup).map(|_| ())
}

fn resolve_tensor_parallel_runtime_support(
    startup: &ServerStartupConfig,
) -> Result<crate::distributed::TensorParallelRuntimeSupport> {
    let shard_config = shard_config_from_cli(
        startup.tp_size,
        &startup.tp_moe_mode,
        &startup.tp_embedding_mode,
        &startup.tp_lm_head_mode,
    )?;
    let summary = resolve_model_shard_plan(&startup.model_path, shard_config)?;
    if summary.shard_config.tp_size > 1 {
        tracing::info!("Tensor parallel request: {}", summary.summary_line());
    }
    validate_supported_runtime(
        &startup.model_path,
        summary.shard_config.clone(),
        startup.adapter_path.as_deref(),
    )
}

/// Folds what the resolved tensor-parallel runtime needs into the server
/// config: the legacy worker when the runtime cannot batch, and the MoE shard
/// mode the runtime actually uses, so the settings endpoint reports the
/// effective mode rather than the requested default (#3781).
fn apply_tensor_parallel_runtime_support(
    config: &mut ServerConfig,
    support: &crate::distributed::TensorParallelRuntimeSupport,
) {
    config.no_batch |= support.force_no_batch;
    if config.tensor_parallel.tp_size > 1 {
        config.tensor_parallel.moe_mode = support.effective_moe_mode();
    }
}

fn validate_pipeline_parallel_startup(startup: &ServerStartupConfig) -> Result<()> {
    anyhow::ensure!(
        startup.pp_micro_batch_size > 0,
        "--pp-micro-batch-size must be greater than 0"
    );
    let Some(pp_layers) = startup.pp_layers.as_deref() else {
        return Ok(());
    };

    anyhow::ensure!(
        !pp_layers.trim().is_empty(),
        "--pp-layers must not be empty when provided"
    );
    // LoRA adapter composition with PP is supported for in-process stages.
    // Single-adapter only; multi-adapter stacking and runtime hot-swap are
    // out of scope for v1.
    anyhow::ensure!(
        startup.draft_model_path.is_none(),
        "Server pipeline parallelism does not support speculative decoding yet"
    );
    anyhow::ensure!(
        startup.tp_size == 1,
        "Server pipeline parallelism does not support tensor parallelism yet"
    );
    anyhow::ensure!(
        !startup.no_batch,
        "Server pipeline parallelism requires the batch scheduler; remove --no-batch"
    );
    // Announce stage-executor family capabilities for operator visibility
    // and to document the exact set a cluster handshake would advertise.
    // Emitting this as a single comma-separated line keeps log parsers happy
    // and makes cross-version mismatches trivially greppable.
    let family_names: Vec<&'static str> = crate::distributed::pipeline::supported_families()
        .iter()
        .map(|f| f.name())
        .collect();
    tracing::info!(
        "Pipeline-parallel stage-executor families advertised: {}",
        family_names.join(",")
    );

    crate::distributed::pipeline::resolve_in_process_pipeline_num_layers(&startup.model_path)
        .map(|_| ())
}

fn prefixed_path(prefix: &str, path: &str) -> String {
    if prefix.is_empty() {
        path.to_string()
    } else {
        format!("{prefix}{path}")
    }
}

#[cfg(feature = "webui")]
fn webui_api_prefix(prefix: &str) -> String {
    if prefix.is_empty() {
        "/".to_string()
    } else {
        prefix.to_string()
    }
}

#[cfg(feature = "webui")]
fn webui_authority(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

#[cfg(feature = "webui")]
fn webui_origin(scheme: &str, authority: &str) -> Result<axum::http::HeaderValue> {
    format!("{scheme}://{authority}")
        .parse()
        .context("failed to build WebUI allowed Origin")
}

#[cfg(feature = "webui")]
fn is_loopback_webui_host(host: &str) -> bool {
    is_loopback_bind_host(host)
}

#[cfg(feature = "webui")]
fn webui_listen_kind(
    resolutions: &[crate::server::transport::ListenResolution],
) -> super::webui::security::startup::WebUiListenKind {
    use super::webui::security::startup::WebUiListenKind;
    if resolutions.iter().any(|entry| {
        matches!(
            entry.target,
            crate::server::transport::ListenTarget::Unix(_)
        )
    }) {
        WebUiListenKind::UnixSocket
    } else if resolutions.iter().all(|entry| is_local_only(&entry.target)) {
        WebUiListenKind::LoopbackTcp
    } else {
        WebUiListenKind::NonLoopbackTcp
    }
}

#[cfg(feature = "webui")]
fn webui_allowed_hosts(host: &str, port: u16) -> Vec<String> {
    let mut hosts = vec![webui_authority(host, port)];
    if is_loopback_webui_host(host) {
        hosts.extend([
            webui_authority("127.0.0.1", port),
            webui_authority("localhost", port),
            webui_authority("::1", port),
        ]);
    }
    hosts.sort();
    hosts.dedup();
    hosts
}

#[cfg(feature = "webui")]
fn webui_can_show_secret() -> bool {
    #[cfg(unix)]
    {
        if std::fs::OpenOptions::new()
            .write(true)
            .open("/dev/tty")
            .is_ok()
        {
            return true;
        }
    }
    std::io::stderr().is_terminal()
}

#[cfg(feature = "webui")]
fn resolve_webui_startup(
    startup: &mut ServerStartupConfig,
    mut api_keys: crate::server::ApiKeys,
) -> Result<(
    crate::server::ApiKeys,
    Option<super::webui::security::WebUiSecurityPolicy>,
)> {
    if !startup.webui_enabled {
        return Ok((api_keys, None));
    }
    let resolutions =
        crate::server::transport::resolve_listen_targets(&startup.host, startup.port)?;
    let scheme = if startup.tls.is_some() {
        "https"
    } else {
        "http"
    };
    let mut allowed_hosts: Vec<String> = resolutions
        .iter()
        .flat_map(|entry| match &entry.target {
            crate::server::transport::ListenTarget::Tcp { host, port } => {
                webui_allowed_hosts(host, *port)
            }
            crate::server::transport::ListenTarget::Unix(_) => {
                webui_allowed_hosts("localhost", startup.port)
            }
        })
        .collect();
    allowed_hosts.sort();
    allowed_hosts.dedup();
    let allowed_origins = allowed_hosts
        .iter()
        .map(|host| webui_origin(scheme, host))
        .collect::<Result<Vec<_>>>()?;
    let security = super::webui::security::startup::resolve_webui_security(
        super::webui::security::startup::WebUiSecurityConfig {
            enabled: true,
            listen: webui_listen_kind(&resolutions),
            tls_enabled: startup.tls.is_some(),
            configured_key_present: !api_keys.is_empty(),
            interactive_terminal: webui_can_show_secret(),
            allowed_hosts,
            allowed_origins,
            public_webui_prefix: prefixed_path(&startup.api_prefix, "/webui"),
            api_prefix: webui_api_prefix(&startup.api_prefix),
        },
    )?;
    let Some(security) = security else {
        return Ok((api_keys, None));
    };
    if let Some(credential) = security.generated_credential {
        let secret = credential.into_terminal_secret();
        startup.webui_terminal_secret = Some(WebUiTerminalSecret::new(secret.clone()));
        api_keys = api_keys.with_extra_key(secret);
        tracing::info!("WebUI startup generated a restart-local session key");
    }
    startup.webui_security_policy = Some(security.policy.clone());
    Ok((api_keys, Some(security.policy)))
}

#[cfg(not(feature = "webui"))]
fn resolve_webui_startup(
    startup: &mut ServerStartupConfig,
    api_keys: crate::server::ApiKeys,
) -> Result<(crate::server::ApiKeys, Option<()>)> {
    if startup.webui_enabled {
        anyhow::bail!(
            "--webui requires a binary built with the Cargo `webui` feature; rebuild mlxcel with bundled WebUI support"
        );
    }
    Ok((api_keys, None))
}

fn log_endpoints(startup: &ServerStartupConfig, addr: &str) {
    tracing::info!("Starting mlxcel server on {}", addr);
    // Surface the backend's GPU count at startup (epic #486, sub-issue #487).
    // On Metal this is always 1; on a CUDA multi-GPU host it reports the real
    // adapter count that `--tp-size` can target.
    tracing::info!("Detected {} GPU(s)", mlxcel_core::gpu_device_count());
    // Same architecture line the CLI prints next to the GPU count (#1537):
    // running compute capability, the architectures this binary was compiled
    // for, and whether the device is served by a cubin or by JIT-compiled PTX.
    // Silent on Metal and CPU-only builds.
    if let Some(summary) = mlxcel_core::hardware::cuda_arch_startup_summary() {
        tracing::info!("{summary}");
    }
    let prefix = startup.api_prefix.as_str();
    tracing::info!("Endpoints:");
    tracing::info!("  POST {prefix}/v1/chat/completions  - OpenAI chat completions");
    tracing::info!("  POST {prefix}/v1/completions       - OpenAI text completions");
    tracing::info!("  GET  {prefix}/v1/models            - List models");
    tracing::info!("  POST {prefix}/completion           - llama-server native completion");
    tracing::info!("  POST {prefix}/tokenize             - Tokenize text");
    tracing::info!("  POST {prefix}/detokenize           - Detokenize tokens");
    tracing::info!("  GET  {prefix}/props                - Server properties");
    if startup.enable_props {
        tracing::info!("  POST {prefix}/props                - Update server properties");
    }
    if startup.enable_slots {
        tracing::info!("  GET  {prefix}/slots                - Slot status");
    }
    if startup.slot_save_path.is_some() {
        tracing::info!("  POST {prefix}/slots/{{id_slot}}       - Slot save/restore/erase");
    }
    tracing::info!("  GET  {prefix}/health               - Health check");
    if startup.webui_enabled {
        let webui_path = prefixed_path(prefix, "/webui");
        #[cfg(feature = "webui")]
        if let Some(policy) = startup.webui_security_policy.as_ref() {
            match axum::http::HeaderValue::from_str(addr)
                .map_err(anyhow::Error::from)
                .and_then(|origin| policy.update_exact_origin(origin))
            {
                Ok(()) => {}
                Err(err) => tracing::error!(
                    error = %err,
                    "failed to install exact bound WebUI origin; browser requests may be rejected"
                ),
            }
        }
        tracing::info!("  GET  {webui_path}/                         - Bundled WebUI");
        tracing::info!("Bundled WebUI: {addr}{webui_path}/");
        #[cfg(feature = "webui")]
        if let Some(secret) = startup.webui_terminal_secret.as_ref() {
            secret.expose_once();
        }
    }
}

/// Bind and serve, applying the b10621 transport options (#1432).
///
/// The listen target comes from `--host` / `--port`
/// ([`crate::server::transport::resolve_listen_target`]), the socket
/// read/write budget from `--timeout`, and TLS from
/// `--ssl-cert-file` / `--ssl-key-file`. The accept loop itself lives in
/// [`crate::server::listen`] so all three transports enforce the timeout the
/// same way.
///
/// Returns `Ok(())` after a SIGTERM or SIGINT (#3483), once live connections
/// drained or `--shutdown-timeout` expired; the caller then joins its workers
/// as on any other exit.
pub(crate) async fn serve_http(startup: &ServerStartupConfig, app: axum::Router) -> Result<()> {
    let resolved = crate::server::transport::resolve_listen_targets(&startup.host, startup.port)?;
    let mut targets = Vec::with_capacity(resolved.len());
    for entry in resolved {
        if let Some(warning) = &entry.legacy_socket_warning {
            tracing::warn!("{warning}");
        }
        targets.push(entry.target);
    }

    let tls = match startup.tls.as_ref() {
        Some(paths) => Some(crate::server::tls::build_server_config(paths)?),
        None => None,
    };

    crate::server::listen::serve(
        &targets,
        app,
        crate::server::listen::ServeOptions {
            timeouts: crate::server::transport::HttpTimeouts::from_secs(startup.http_timeout),
            reuse_port: startup.reuse_port,
            tls,
            shutdown: crate::server::shutdown::install(),
            drain: std::time::Duration::from_secs(startup.shutdown_timeout),
        },
        |addr| log_endpoints(startup, addr),
    )
    .await
}

fn parse_startup_listen_addr(startup: &ServerStartupConfig) -> Result<SocketAddr> {
    format!("{}:{}", startup.host, startup.port)
        .parse()
        .context("failed to parse local listen address for distributed config")
}

/// Resolve the cluster secret a disaggregated role needs, or `None` for the
/// single-node `Hybrid` mode, which binds no role transport. Fails closed:
/// a `PrefillOnly`, `DecodeOnly` or `Router` node with no secret from any
/// source is a startup error naming the role and every source (#2655). Runs
/// before any listener is bound or weights are loaded.
pub(super) fn resolve_disaggregated_cluster_auth(
    sources: &ClusterSecretSources,
    mode: crate::distributed::disaggregated::ServingMode,
) -> Result<Option<Arc<ClusterAuth>>> {
    use crate::distributed::disaggregated::ServingMode;
    let role_flag = match mode {
        ServingMode::Hybrid => return Ok(None),
        ServingMode::PrefillOnly => "prefill",
        ServingMode::DecodeOnly => "decode",
        ServingMode::Router => "router",
    };
    match sources.resolve()? {
        Some(secret) => Ok(Some(Arc::new(ClusterAuth::new(&secret)))),
        None => anyhow::bail!(
            "the disaggregated {role_flag} role (--node-role {role_flag}) requires a cluster \
             secret so the router, prefill and decode role transports can authenticate each \
             other, and none was configured: {}",
            crate::distributed::CLUSTER_SECRET_SOURCES_HELP
        ),
    }
}

/// The `[cluster] secret_file` of the cluster TOML named by
/// `--distributed-config`, if any, so a disaggregated role launched with a
/// TOML shares the pipeline roles' lowest-precedence secret source.
fn toml_cluster_secret_file(startup: &ServerStartupConfig) -> Result<Option<PathBuf>> {
    match startup.distributed_config.as_deref() {
        Some(path) => Ok(ClusterConfig::from_file(path)?.cluster.secret_file),
        None => Ok(None),
    }
}

/// Resolve the cluster secret a pipeline role needs, or `None` when the
/// cluster config describes no pipeline (single-node and non-PP topologies
/// need no secret). Fails closed: a pipeline depth of 2 or more with no
/// secret from any source is a startup error naming every source (#2637).
fn resolve_pipeline_cluster_auth(
    sources: &ClusterSecretSources,
    cluster_config: &ClusterConfig,
) -> Result<Option<Arc<ClusterAuth>>> {
    if cluster_config.cluster.pipeline_parallel_size <= 1 {
        return Ok(None);
    }
    match sources.resolve()? {
        Some(secret) => Ok(Some(Arc::new(ClusterAuth::new(&secret)))),
        None => anyhow::bail!(
            "distributed pipeline roles (pipeline_parallel_size = {}) require a cluster secret so \
             stage connections and discovery beacons can be authenticated, and none was \
             configured: {}",
            cluster_config.cluster.pipeline_parallel_size,
            crate::distributed::CLUSTER_SECRET_SOURCES_HELP
        ),
    }
}

/// The coordinator node of a pipeline cluster: the first node that is not a
/// pipeline stage. Remote stages accept commands only from its address.
fn pipeline_coordinator_address(cluster_config: &ClusterConfig) -> Result<String> {
    cluster_config
        .nodes
        .iter()
        .find(|node| !node.role.is_pipeline())
        .map(|node| node.address.to_string())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "cluster config defines pipeline_stage nodes but no coordinator node (a node \
                 whose role is not a pipeline stage, for example `hybrid`)"
            )
        })
}

fn resolve_remote_pipeline_topology(
    startup: &ServerStartupConfig,
    cluster_config: &ClusterConfig,
    local_id: &str,
    auth: Option<&Arc<ClusterAuth>>,
) -> Result<(
    Option<PipelineParallelRuntimeConfig>,
    Option<RemoteStageServiceConfig>,
)> {
    let pipeline_depth = cluster_config.cluster.pipeline_parallel_size;
    if pipeline_depth <= 1 {
        return Ok((None, None));
    }
    let auth = auth.ok_or_else(|| {
        anyhow::anyhow!(
            "internal: remote pipeline topology resolved without a cluster secret; {}",
            crate::distributed::CLUSTER_SECRET_SOURCES_HELP
        )
    })?;
    anyhow::ensure!(
        startup.pp_layers.is_none(),
        "remote pipeline startup is configured via cluster topology; remove --pp-layers"
    );
    anyhow::ensure!(
        startup.adapter_path.is_none(),
        "remote pipeline startup does not support adapter loading yet"
    );
    anyhow::ensure!(
        startup.draft_model_path.is_none(),
        "remote pipeline startup does not support speculative decoding yet"
    );
    anyhow::ensure!(
        startup.tp_size == 1,
        "remote pipeline startup does not support tensor parallelism yet"
    );
    anyhow::ensure!(
        !startup.no_batch,
        "remote pipeline startup requires the batch scheduler; remove --no-batch"
    );
    anyhow::ensure!(
        startup.node_id.is_some(),
        "remote pipeline startup requires --node-id so the local cluster node can be identified"
    );

    let local_node = cluster_config.find_node(local_id).ok_or_else(|| {
        anyhow::anyhow!("local node '{local_id}' was not found in cluster config")
    })?;
    let pipeline_nodes = cluster_config.pipeline_stage_nodes();
    anyhow::ensure!(
        !pipeline_nodes.is_empty(),
        "cluster config must define pipeline_stage nodes when pipeline_parallel_size > 1"
    );

    if local_node.role == NodeRole::PipelineStage {
        let stage_index = local_node.stage.ok_or_else(|| {
            anyhow::anyhow!(
                "pipeline stage node '{}' is missing required 'stage' index",
                local_node.id
            )
        })?;
        let num_layers = resolve_in_process_pipeline_num_layers(&startup.model_path)?;
        let (assignments, report) =
            crate::distributed::pipeline::resolve_in_process_stage_assignments_for_model(
                &startup.model_path,
                num_layers,
                Some(pipeline_depth as usize),
                None,
            )?;
        crate::distributed::pipeline::log_partition_quality(&report);
        let stage_assignment = assignments
            .into_iter()
            .find(|assignment| assignment.stage_index == stage_index as usize)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "failed to resolve stage assignment for stage {} of {}",
                    stage_index,
                    pipeline_depth
                )
            })?;
        let upstream_peer = stage_index
            .checked_sub(1)
            .and_then(|idx| cluster_config.pipeline_stage_node(idx))
            .map(|node| node.address.to_string());
        let downstream_peer = cluster_config
            .pipeline_stage_node(stage_index + 1)
            .map(|node| node.address.to_string());
        return Ok((
            None,
            Some(RemoteStageServiceConfig {
                model_dir: startup.model_path.clone(),
                bind_address: local_node.address.to_string(),
                transport_backend: cluster_config.cluster.transport_backend,
                stage_assignment,
                num_stages: pipeline_depth,
                coordinator_peer: pipeline_coordinator_address(cluster_config)?,
                upstream_peer,
                downstream_peer,
                auth: Arc::clone(auth),
            }),
        ));
    }

    anyhow::ensure!(
        local_node.address != parse_startup_listen_addr(startup)?,
        "remote pipeline coordinator control address {} conflicts with HTTP listen address {}; assign a distinct cluster node address/port for control traffic",
        local_node.address,
        parse_startup_listen_addr(startup)?
    );
    let stage_peers = pipeline_nodes
        .into_iter()
        .map(|node| node.address.to_string())
        .collect::<Vec<_>>();
    Ok((
        Some(PipelineParallelRuntimeConfig::RemoteCoordinator(
            crate::distributed::pipeline::RemotePipelineRuntimeConfig {
                stage_peers,
                transport_backend: cluster_config.cluster.transport_backend,
                bind_address: local_node.address.to_string(),
                stage_timeout: std::time::Duration::from_secs(30),
                auth: Arc::clone(auth),
                vocab_size: crate::read_vocab_size(&startup.model_path),
            },
        )),
        None,
    ))
}

/// Parse the discovery mode string, falling back to an actionable error so the
/// operator sees what was accepted.
fn parse_discovery_mode(raw: &str) -> Result<ClusterDiscoveryMode> {
    raw.parse::<ClusterDiscoveryMode>()
        .with_context(|| format!("failed to parse --cluster-discovery={raw}"))
}

/// Derive the default output path for the emitted cluster TOML.
fn default_cluster_config_path() -> PathBuf {
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(".mlxcel")
        .join("cluster.toml")
}

/// Build a [`ClusterInitRequest`] from the coordinator-side CLI inputs.
fn build_cluster_init_request(startup: &ServerStartupConfig) -> Result<ClusterInitRequest> {
    let pp_stages = startup.pp_auto.ok_or_else(|| {
        anyhow::anyhow!("internal: build_cluster_init_request called without --pp-auto")
    })?;
    anyhow::ensure!(
        pp_stages >= 2,
        "--pp-auto requires N >= 2; pass N={pp_stages} instead of a single-node run"
    );
    anyhow::ensure!(
        startup.distributed_config.is_none(),
        "--pp-auto and --distributed-config are mutually exclusive; remove one or the other"
    );
    anyhow::ensure!(
        startup.pp_layers.is_none(),
        "--pp-auto replaces --pp-layers; remove --pp-layers when using --pp-auto"
    );
    anyhow::ensure!(
        !startup.pp_peer,
        "--pp-auto (coordinator) and --pp-peer are mutually exclusive"
    );

    let discovery = parse_discovery_mode(&startup.cluster_discovery)?;
    let http_addr = parse_startup_listen_addr(startup)?;
    let control_addr = startup.cluster_control_addr.unwrap_or_else(|| {
        SocketAddr::new(
            http_addr.ip(),
            crate::distributed::DEFAULT_CONTROL_BASE_PORT,
        )
    });
    let discovery_port = startup
        .cluster_discovery_port
        .unwrap_or(crate::distributed::DEFAULT_DISCOVERY_PORT);
    let data_port_base = control_addr.port().saturating_add(1).max(1);
    let cluster_name = startup
        .cluster_name
        .clone()
        .unwrap_or_else(|| "mlxcel-cluster".to_string());

    Ok(ClusterInitRequest {
        pp_stages,
        cluster_name,
        transport_backend: TransportBackend::Tcp,
        discovery,
        discovery_timeout: None,
        discovery_port,
        coordinator_http_addr: http_addr,
        coordinator_control_addr: control_addr,
        static_peers: startup.cluster_peers.clone(),
        data_port_base,
        output_toml_path: startup.cluster_config_out.clone(),
        secret_file: pp_auto_secret_file_reference(&ClusterSecretSources::from_env(
            startup.cluster_secret_file.as_deref(),
            None,
        ))?,
    })
}

/// The `[cluster] secret_file` the `--pp-auto` coordinator records in the
/// generated TOML: the secret's file path made absolute against the current
/// directory. `ClusterConfig::from_file` resolves a relative `secret_file`
/// against the TOML's own directory (by default `./.mlxcel/`), so recording
/// the path as typed on the command line (relative to the CWD) would send
/// every reader of the TOML to the wrong file. `None` when the secret came
/// from `MLXCEL_CLUSTER_SECRET` (no file to reference).
fn pp_auto_secret_file_reference(sources: &ClusterSecretSources) -> Result<Option<PathBuf>> {
    sources
        .file_path()
        .map(|path| {
            std::path::absolute(path).with_context(|| {
                format!(
                    "failed to make the cluster secret file path {} absolute",
                    path.display()
                )
            })
        })
        .transpose()
}

/// Resolve the secret the `--pp-auto` coordinator needs, or fail closed with
/// an error naming every source. Called before any discovery socket is
/// bound, so a coordinator without a secret never touches the network.
fn resolve_pp_auto_cluster_auth(sources: &ClusterSecretSources) -> Result<ClusterAuth> {
    let secret = sources.resolve()?.ok_or_else(|| {
        anyhow::anyhow!(
            "--pp-auto requires a cluster secret so peers can be authenticated, and none was \
             configured: {}",
            crate::distributed::CLUSTER_SECRET_SOURCES_HELP
        )
    })?;
    Ok(ClusterAuth::new(&secret))
}

/// Resolve the secret a `--pp-peer` process needs, or fail closed naming
/// every source. Called before the assignment listener or the beacon socket
/// is bound.
fn resolve_pp_peer_cluster_auth(sources: &ClusterSecretSources) -> Result<ClusterAuth> {
    let secret = sources.resolve()?.ok_or_else(|| {
        anyhow::anyhow!(
            "--pp-peer requires a cluster secret so the coordinator's stage assignment can be \
             authenticated, and none was configured: {}",
            crate::distributed::CLUSTER_SECRET_SOURCES_HELP
        )
    })?;
    Ok(ClusterAuth::new(&secret))
}

/// Stages reply to the coordinator's control address, so a loopback control
/// address cannot serve a peer on another host. Checked right after
/// discovery, before any assignment is pushed.
fn ensure_peers_can_reach_control_addr(
    control_addr: SocketAddr,
    peers: &[SocketAddr],
) -> Result<()> {
    if !control_addr.ip().is_loopback() {
        return Ok(());
    }
    let remote: Vec<String> = peers
        .iter()
        .filter(|peer| !peer.ip().is_loopback())
        .map(ToString::to_string)
        .collect();
    anyhow::ensure!(
        remote.is_empty(),
        "coordinator control address {control_addr} is a loopback address but peer(s) {} are \
         not; stages reply to the control address, so pass --cluster-control-addr \
         <LAN-IP:PORT> or --host 0.0.0.0 (the control address defaults to the --host IP)",
        remote.join(", ")
    );
    Ok(())
}

/// `--dry-run` plans a cluster and exits, which only a `--pp-auto`
/// coordinator can do. A `--pp-peer` waiting for an assignment would commit
/// one and then hit the dry-run bail, leaving the coordinator with a dead
/// stage, so refuse the combination before any socket is bound.
fn ensure_pp_peer_not_dry_run(startup: &ServerStartupConfig) -> Result<()> {
    anyhow::ensure!(
        !startup.dry_run,
        "--dry-run cannot be combined with --pp-peer: a peer commits the stage assignment it \
         receives and then exits, which would leave the coordinator with a dead stage; run \
         --dry-run on the --pp-auto coordinator instead"
    );
    Ok(())
}

/// The listen address of a `--pp-peer` process: `--cluster-control-addr`,
/// required with a concrete port in static mode (it must equal the
/// coordinator's `--cluster-peers` entry), defaulting to `0.0.0.0:0` in mdns
/// mode where the beacon advertises whatever port the OS assigns.
fn resolve_pp_peer_listen_addr(
    startup: &ServerStartupConfig,
    discovery: ClusterDiscoveryMode,
) -> Result<SocketAddr> {
    match discovery {
        ClusterDiscoveryMode::Static => startup
            .cluster_control_addr
            .filter(|addr| addr.port() != 0)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "--pp-peer with --cluster-discovery=static requires --cluster-control-addr \
                     <IP:PORT> with a concrete port: the coordinator's --cluster-peers entry for \
                     this host must name the same address"
                )
            }),
        _ => Ok(startup.cluster_control_addr.unwrap_or_else(|| {
            SocketAddr::new(
                crate::distributed::stage_assignment::unspecified_for(
                    startup.cluster_discovery_target,
                ),
                0,
            )
        })),
    }
}

/// Default output path for the cluster TOML a peer writes after its
/// assignment: `.mlxcel/cluster-<node_id>.toml` under the current directory,
/// so two peers on one host do not overwrite each other.
fn default_peer_cluster_config_path(node_id: &str) -> PathBuf {
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(".mlxcel")
        .join(format!("cluster-{node_id}.toml"))
}

/// Run the zero-config bring-up path and rewrite the startup config so the
/// downstream distributed resolution path sees a normal
/// `distributed_config` + `node_id` tuple.
///
/// Coordinator (`--pp-auto N`): resolve N peers (static list or discovery
/// beacons), plan the cluster, push and commit a stage assignment to every
/// peer over the authenticated channel, then write the TOML. Peer
/// (`--pp-peer`): listen on `--cluster-control-addr` (beaconing in mdns
/// mode) until the coordinator commits an assignment, then write the
/// received cluster to `--cluster-config-out`. `--distributed-config` with
/// `--pp-peer` keeps the manual path: no assignment wait.
///
/// Returns `Some(plan)` on the coordinator so the caller can honour
/// `--dry-run`; `None` otherwise.
async fn run_zero_config_bring_up(
    startup: &mut ServerStartupConfig,
) -> Result<Option<ClusterInitPlan>> {
    if startup.pp_auto.is_some() {
        let request = build_cluster_init_request(startup)?;
        // Fail closed before touching the network: the coordinator needs the
        // secret for discovery beacons now and for stage connections later.
        let auth = resolve_pp_auto_cluster_auth(&ClusterSecretSources::from_env(
            startup.cluster_secret_file.as_deref(),
            None,
        ))?;
        // Bind the receiver to the unspecified address: a UDP socket bound to
        // a unicast IP does not receive datagrams sent to a broadcast
        // address on Linux or macOS.
        let resolved_peers = crate::distributed::discover_peers(
            request.discovery,
            &request.cluster_name,
            crate::distributed::stage_assignment::unspecified_for(
                request.coordinator_control_addr.ip(),
            ),
            request.discovery_port,
            &request.static_peers,
            request.pp_stages as usize,
            request
                .discovery_timeout
                .unwrap_or(crate::distributed::DEFAULT_DISCOVERY_TIMEOUT),
            Some(&auth),
        )
        .await?;
        ensure_peers_can_reach_control_addr(request.coordinator_control_addr, &resolved_peers)?;
        let mut planned_request = request;
        planned_request.static_peers = resolved_peers;
        let plan = plan_cluster(&planned_request)?;

        if startup.dry_run {
            tracing::info!("--dry-run: planned the cluster without assigning stages to the peers");
        } else {
            crate::distributed::push_stage_assignments(
                &plan,
                planned_request.coordinator_control_addr,
                &startup.model_path,
                &auth,
                crate::distributed::ASSIGNMENT_ACK_TIMEOUT,
            )
            .await?;
        }

        let output_path = startup
            .cluster_config_out
            .clone()
            .unwrap_or_else(default_cluster_config_path);
        write_plan_toml(&plan, &output_path)?;
        tracing::info!(
            "Zero-config pipeline cluster ready: wrote {} ({} stage(s))",
            output_path.display(),
            plan.cluster.cluster.pipeline_parallel_size,
        );
        for line in plan.summary.lines() {
            tracing::info!("cluster> {line}");
        }

        startup.distributed_config = Some(output_path);
        if startup.node_id.is_none() {
            startup.node_id = Some("coordinator".to_string());
        }
        return Ok(Some(plan));
    }

    if startup.pp_peer {
        if startup.distributed_config.is_some() {
            // Manual override: the operator copied the coordinator's TOML.
            anyhow::ensure!(
                startup.node_id.is_some(),
                "--pp-peer with --distributed-config requires --node-id naming this host's \
                 pipeline_stage node in the TOML; drop --distributed-config to receive the \
                 assignment from the coordinator instead"
            );
            return Ok(None);
        }
        ensure_pp_peer_not_dry_run(startup)?;
        let discovery = parse_discovery_mode(&startup.cluster_discovery)?;
        let listen_addr = resolve_pp_peer_listen_addr(startup, discovery)?;
        // Fail closed before any socket is bound.
        let auth = resolve_pp_peer_cluster_auth(&ClusterSecretSources::from_env(
            startup.cluster_secret_file.as_deref(),
            None,
        ))?;
        let committed =
            crate::distributed::await_stage_assignment(crate::distributed::PeerJoinConfig {
                listen_addr,
                discovery,
                discovery_port: startup
                    .cluster_discovery_port
                    .unwrap_or(crate::distributed::DEFAULT_DISCOVERY_PORT),
                discovery_target: startup.cluster_discovery_target,
                cluster_name: startup
                    .cluster_name
                    .clone()
                    .unwrap_or_else(|| "mlxcel-cluster".to_string()),
                node_id_hint: startup.node_id.clone(),
                model_dir: startup.model_path.clone(),
                auth: Arc::new(auth),
                assignment_timeout: crate::distributed::PEER_ASSIGNMENT_TIMEOUT,
                commit_timeout: crate::distributed::ASSIGNMENT_COMMIT_TIMEOUT,
            })
            .await?;

        // The assignment channel only commits `stage-<i>` ids; re-check here
        // because the id becomes part of a file name on this host.
        anyhow::ensure!(
            !committed.node_id.is_empty()
                && committed
                    .node_id
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'),
            "coordinator assigned node id {:?}, which is not a plain identifier",
            committed.node_id
        );
        let output_path = startup
            .cluster_config_out
            .clone()
            .unwrap_or_else(|| default_peer_cluster_config_path(&committed.node_id));
        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create directory for cluster TOML: {parent:?}")
            })?;
        }
        // Not `render_deterministic_toml`: its header promises a byte-identical
        // file on rerunning the bring-up command, which is the coordinator's
        // command, not this peer's (#2694).
        let toml = crate::distributed::render_peer_assignment_toml(&committed.cluster);
        std::fs::write(&output_path, toml)
            .with_context(|| format!("failed to write received cluster TOML: {output_path:?}"))?;
        if let Some(requested) = startup.node_id.as_deref()
            && requested != committed.node_id
        {
            tracing::info!(
                "--node-id {requested} overridden by the coordinator's assignment {}",
                committed.node_id
            );
        }
        tracing::info!(
            "Stage assignment {} (stage {}) from coordinator {} written to {}",
            committed.node_id,
            committed.stage_index,
            committed.coordinator_identity,
            output_path.display()
        );
        startup.distributed_config = Some(output_path);
        startup.node_id = Some(committed.node_id);
    }

    Ok(None)
}

/// Resolve distributed cluster configuration and any remote pipeline startup mode.
async fn resolve_distributed_startup(
    startup: &ServerStartupConfig,
) -> Result<ResolvedDistributedStartup> {
    if let Some(ref config_path) = startup.distributed_config {
        let cluster_config = ClusterConfig::from_file(config_path)?;
        let local_id = startup
            .node_id
            .as_deref()
            .or_else(|| cluster_config.nodes.first().map(|n| n.id.as_str()))
            .unwrap_or("node-0");
        let sources = ClusterSecretSources::from_env(
            startup.cluster_secret_file.as_deref(),
            cluster_config.cluster.secret_file.as_deref(),
        );
        let auth = resolve_pipeline_cluster_auth(&sources, &cluster_config)?;
        let (pipeline_runtime, remote_stage_service) =
            resolve_remote_pipeline_topology(startup, &cluster_config, local_id, auth.as_ref())?;
        let registry = crate::distributed::initialize_distributed(
            &cluster_config,
            local_id,
            std::time::Duration::from_secs(5),
        )
        .await?;
        return Ok(ResolvedDistributedStartup {
            _node_registry: Some(registry),
            pipeline_runtime,
            remote_stage_service,
        });
    }

    // CLI shorthand remains non-PP-only; remote PP requires an explicit cluster config.
    if let Some(ref role_str) = startup.node_role {
        // The "router" role is not a cluster inference role; skip distributed
        // cluster init and let the router startup path handle it.
        if role_str.eq_ignore_ascii_case("router") {
            return Ok(ResolvedDistributedStartup {
                _node_registry: None,
                pipeline_runtime: None,
                remote_stage_service: None,
            });
        }
        let role: NodeRole = role_str.parse()?;
        let node_id = startup
            .node_id
            .clone()
            .unwrap_or_else(|| "node-0".to_string());
        let listen_addr = parse_startup_listen_addr(startup)?;
        let cluster_config =
            ClusterConfig::from_cli(node_id.clone(), listen_addr, role, startup.peers.clone());
        let registry = crate::distributed::initialize_distributed(
            &cluster_config,
            &node_id,
            std::time::Duration::from_secs(5),
        )
        .await?;
        return Ok(ResolvedDistributedStartup {
            _node_registry: Some(registry),
            pipeline_runtime: None,
            remote_stage_service: None,
        });
    }

    Ok(ResolvedDistributedStartup {
        _node_registry: None,
        pipeline_runtime: None,
        remote_stage_service: None,
    })
}

/// A stage service that runs on its own thread and must be joined before the
/// process returns from `main`.
///
/// `exited` borrows the handle so the same value can be shut down after the
/// select completes; `shutdown` consumes it because the join is the end of
/// the service's life.
trait StageServiceHandle: Send + 'static {
    fn local_addr(&self) -> &str;
    fn exited(&mut self) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + '_>>;
    fn shutdown(self) -> Result<()>;
}

impl StageServiceHandle for RemoteStageServiceHandle {
    fn local_addr(&self) -> &str {
        RemoteStageServiceHandle::local_addr(self)
    }

    fn exited(&mut self) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + '_>> {
        Box::pin(RemoteStageServiceHandle::exited(self))
    }

    fn shutdown(self) -> Result<()> {
        RemoteStageServiceHandle::shutdown(self)
    }
}

/// Wait for the first of a shutdown signal or the stage service exiting on
/// its own, then shut the service down and return the signal error if there
/// was one.
///
/// The shutdown always runs, so a signal handler that cannot be installed
/// does not leave the stage thread unjoined (`pure virtual method called` at
/// exit on a CPU build, #2738). `RemoteStageServiceHandle::shutdown` joins
/// that thread, so it runs on the blocking pool rather than on a tokio worker
/// (#2745).
async fn wait_for_stage_shutdown<H, S>(mut handle: H, signal: S) -> Result<()>
where
    H: StageServiceHandle,
    S: std::future::Future<Output = std::io::Result<()>>,
{
    let local_addr = handle.local_addr().to_string();
    let signal_result = tokio::select! {
        signal = signal => {
            match &signal {
                Ok(()) => tracing::info!(
                    "Shutting down remote pipeline stage service on {local_addr}"
                ),
                Err(err) => tracing::error!(
                    "failed to wait for the shutdown signal on {local_addr}: {err}; shutting down"
                ),
            }
            signal.context("failed to wait for shutdown signal")
        }
        _ = handle.exited() => {
            tracing::error!(
                "Remote pipeline stage service on {local_addr} exited on its own; shutting down"
            );
            Ok(())
        }
    };
    let shutdown = tokio::task::spawn_blocking(move || handle.shutdown())
        .await
        .unwrap_or_else(|join_err| {
            Err(anyhow::anyhow!(
                "remote stage shutdown task failed: {join_err}"
            ))
        });
    match signal_result {
        Err(err) => Err(err),
        Ok(()) => shutdown,
    }
}

async fn serve_remote_pipeline_stage(service_config: RemoteStageServiceConfig) -> Result<()> {
    let bind_address = service_config.bind_address.clone();
    let stage_index = service_config.stage_assignment.stage_index;
    let num_stages = service_config.num_stages;
    let upstream = service_config.upstream_peer.clone();
    let downstream = service_config.downstream_peer.clone();
    let handle = RemoteStageServiceHandle::spawn(service_config)?;
    tracing::info!(
        "Starting remote pipeline stage service on {} (stage={}/{}, upstream={:?}, downstream={:?})",
        bind_address,
        stage_index,
        num_stages,
        upstream,
        downstream
    );
    // A service that dies on its own (a neighbour rejected the cluster
    // handshake, the model failed to load, the transport closed) must take
    // the process down with its error instead of parking here as a zombie a
    // supervisor would never restart (#2637).
    wait_for_stage_shutdown(handle, crate::server::shutdown::shutdown_signal_io()).await
}

/// Install the configured `--surgery <FILE>` YAML pipeline into the
/// process-wide active-pipeline slot, returning early with a friendly
/// `anyhow::Error` on malformed input.
///
/// Called once during [`start_server`] before any model worker thread
/// is spawned. When `surgery_config_path` is `None`, this is a no-op
/// and the server runs on the bit-exact baseline load path.
#[cfg(feature = "surgery")]
fn install_surgery_pipeline_for_server(startup: &ServerStartupConfig) -> Result<()> {
    let Some(ref path) = startup.surgery_config_path else {
        return Ok(());
    };
    if !path.exists() {
        anyhow::bail!("--surgery: config file does not exist: {}", path.display());
    }
    let pipeline = crate::surgery::load_pipeline_from_file(path)
        .map_err(|e| anyhow::anyhow!("--surgery: {e}"))?;
    tracing::info!(
        path = %path.display(),
        ops = pipeline.len(),
        "Surgery: installed weight-load pipeline"
    );
    crate::surgery::set_active_pipeline(Some(std::sync::Arc::new(pipeline)));
    Ok(())
}

fn is_loopback_bind_host(host: &str) -> bool {
    let host = host
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
        .unwrap_or(host);
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_loopback())
}

fn is_local_only(target: &crate::server::transport::ListenTarget) -> bool {
    match target {
        crate::server::transport::ListenTarget::Unix(_) => true,
        crate::server::transport::ListenTarget::Tcp { host, .. } => is_loopback_bind_host(host),
    }
}

/// Whether every address in `--host` is reachable from this machine only. One
/// network address in the list is enough to expose the server.
fn listens_locally_only(hosts: &str, port: u16) -> Result<bool> {
    let resolved = crate::server::transport::resolve_listen_targets(hosts, port)?;
    Ok(resolved.iter().all(|entry| is_local_only(&entry.target)))
}

/// Gate the server-side MCP tool loop (#1457). MCP children run with the
/// server's privileges, so the loop needs a listener that is local-only or
/// authenticated, and a single loaded chat model to run beside.
fn validate_mcp_startup(
    startup: &ServerStartupConfig,
    api_keys: &crate::server::ApiKeys,
    no_chat: bool,
) -> Result<()> {
    if startup.mcp.is_none() {
        return Ok(());
    }
    // The tensor-parallel, pipeline-stage, and router paths do not carry the
    // MCP runtime: refuse instead of accepting the flag and ignoring it.
    super::mcp::validate_mcp_single_node(ServerDistributedFlags::from(startup).first_requested())
        .map_err(|message| anyhow::anyhow!(message))?;
    let scope = if listens_locally_only(&startup.host, startup.port)? {
        super::mcp::ListenerScope::LocalOnly
    } else {
        super::mcp::ListenerScope::Network
    };
    super::mcp::validate_mcp_exposure(scope, &startup.host, !api_keys.is_empty())
        .map_err(|message| anyhow::anyhow!(message))?;
    let router_mode = startup.model_path.as_os_str().is_empty()
        && (startup.router_models_dir.is_some()
            || startup.models_preset.is_some()
            || startup.webui_enabled);
    anyhow::ensure!(
        !router_mode && !no_chat,
        "--mcp-tools is served by a single-model server only: the server-side MCP tool loop \
         runs beside one loaded chat model. Start mlxcel-server with a model argument, or \
         remove --mcp-tools and the MCP server configuration"
    );
    Ok(())
}

fn validate_settings_endpoint_exposure(
    enabled: bool,
    host: &str,
    port: u16,
    api_keys: &crate::server::ApiKeys,
) -> Result<()> {
    if !enabled || !api_keys.is_empty() {
        return Ok(());
    }

    if listens_locally_only(host, port)? {
        return Ok(());
    }

    anyhow::bail!(
        "--settings exposes live server configuration and requires at least one resolved API key \
         when --host {host:?} is not loopback. Configure --api-key or --api-key-file, bind to \
         127.0.0.1, ::1, or localhost, or use a Unix domain socket"
    )
}

/// The KV cache the scheduler builds each sequence in, which is what the
/// prompt-cache stores receive: the `--kv-bits` / `--kv-quant-scheme` base mode
/// when batch KV quantization is on, the `--kv-cache-mode` / `--cache-type-*`
/// mode otherwise. With `--kv-skip-last-layer` the last layer stays FP16, which
/// the returned sizing carries so INT8 is not undercounted (#3153).
fn prompt_cache_sizing_kv_mode(config: &ServerConfig) -> crate::execution::kv_arch::KvSizing {
    crate::server::kv_mode_for_batch(config.kv_cache_mode, &config.batch_kv_quant)
        .with_swa_full(config.swa_full)
}

/// Resolve `--ctx-checkpoints` / `--checkpoint-min-step` against the
/// prompt-cache environment switches and the model's family (issue #3255),
/// copy the result into `config.prompt_cache`, and log what the resolution
/// asks for.
fn resolve_ctx_checkpoints(
    config: &mut ServerConfig,
    model_path: &Path,
) -> crate::server::prompt_cache::CtxCheckpointPolicy {
    use crate::server::prompt_cache::{
        CtxCheckpointEnv, CtxCheckpointNotice, boundary_snapshot_disabled,
        checkpoint_interval_tokens, ctx_checkpoints::family_default_ctx_checkpoints,
        keep_previous_turn_enabled, resolve_ctx_checkpoint_policy,
    };
    let env = CtxCheckpointEnv {
        boundary_disabled: boundary_snapshot_disabled(),
        keep_previous_turn: keep_previous_turn_enabled(),
        checkpoint_interval: checkpoint_interval_tokens(),
    };
    let (policy, notices) = resolve_ctx_checkpoint_policy(
        config.prompt_cache.ctx_checkpoint_flags,
        env,
        family_default_ctx_checkpoints(model_path),
    );
    for notice in notices {
        match notice {
            CtxCheckpointNotice::Info(message) => tracing::info!("{message}"),
            CtxCheckpointNotice::Warn(message) => tracing::warn!("{message}"),
        }
    }
    let cache = &mut config.prompt_cache;
    // A caller-built config that already keeps the previous turn keeps it
    // unless `--ctx-checkpoints` says otherwise.
    cache.keep_previous_turn = policy.keep_previous_turn
        || (cache.ctx_checkpoint_flags.ctx_checkpoints.is_none() && cache.keep_previous_turn);
    cache.checkpoint_interval_tokens = policy.checkpoint_interval;
    cache.state_checkpoints_per_conversation = policy.per_conversation;
    cache.state_checkpoint_min_spacing_tokens = policy.min_spacing_tokens;
    policy
}

/// Size the cross-request prompt-prefix cache for this model and build its
/// store, or `None` when the policy disables it.
///
/// Applies the model-aware capacity defaults and the hybrid-SSM APC rule to
/// `config.prompt_cache` before building the store, so every caller serves
/// with the same cache policy `start_server` does.
///
/// Used by: `start_server`, `engine_probe::ServerEngine::start`
pub(super) fn resolve_prompt_cache_store(
    config: &mut ServerConfig,
    model_path: &Path,
    batch_metrics: &Arc<BatchMetrics>,
) -> Option<Arc<crate::server::prompt_cache::PromptCacheStore>> {
    // A recurrent model on the OpenXLA backend never shares prefixes (#3341):
    // no store is built, so neither the provider nor `AppState` holds one.
    #[cfg(feature = "xla-iree")]
    if crate::server::xla_prompt_cache_guard::xla_serve_backend_selected()
        && crate::server::xla_prompt_cache_guard::disable_prompt_cache_for_xla_recurrent(
            &mut config.prompt_cache,
            model_path,
        )
        .is_some()
    {
        return None;
    }
    // `--ctx-checkpoints` / `--checkpoint-min-step` over the environment
    // switches (#3255). Resolved before sizing so the default budget can make
    // room for the extra snapshot per conversation keep-previous-turn holds
    // (#3035).
    let checkpoints = resolve_ctx_checkpoints(config, model_path);
    let kv_mode = prompt_cache_sizing_kv_mode(config);
    if config.prompt_cache.is_enabled()
        && !config.prompt_cache.snapshot_capacity_bytes_explicit
        && let Some(rec) = crate::server::prompt_cache::recommend_model_snapshot_capacity(
            model_path,
            config.context_size,
            config.prompt_cache.snapshot_capacity_bytes,
            crate::server::prompt_cache::model_aware_snapshot_target_entries(
                config.prompt_cache.keep_previous_turn,
            ),
            kv_mode,
        )
        && rec.capacity_bytes > config.prompt_cache.snapshot_capacity_bytes
    {
        tracing::info!(
            previous_snapshot_capacity_bytes = config.prompt_cache.snapshot_capacity_bytes,
            recommended_snapshot_capacity_bytes = rec.capacity_bytes,
            representative_snapshot_bytes = rec.entry_bytes,
            representative_tokens = rec.representative_tokens,
            target_entries = rec.target_entries,
            kv_bytes_at_representative_tokens = rec.kv_bytes_at_representative_tokens,
            fixed_state_bytes = rec.fixed_state_bytes,
            available_ceiling_bytes = rec.available_ceiling_bytes,
            architecture = %rec.architecture,
            "Applied model-aware prompt-cache snapshot capacity default"
        );
        config.prompt_cache.snapshot_capacity_bytes = rec.capacity_bytes;
    }

    // Turn-boundary state checkpoints (#3047): `--ctx-checkpoints 0` turns
    // them off, an operator byte count wins otherwise, and otherwise the
    // hybrid families get a budget sized from their recurrent state, and the
    // sliding-window families one sized from their rings when the flag (or
    // their default) asks for them (#3255). Other families store none.
    if config.prompt_cache.is_enabled() && checkpoints.state_checkpoints_off {
        config.prompt_cache.state_checkpoint_capacity_bytes = 0;
    } else if config.prompt_cache.is_enabled() {
        match crate::server::prompt_cache::state_checkpoint_capacity_override() {
            Some(bytes) => config.prompt_cache.state_checkpoint_capacity_bytes = bytes,
            None => {
                if let Some(rec) = crate::server::prompt_cache::recommend_state_checkpoint_capacity(
                    model_path,
                    config.context_size,
                    kv_mode,
                    checkpoints.ring_checkpoints,
                    config.prefill_chunk_size,
                ) {
                    tracing::info!(
                        state_checkpoint_capacity_bytes = rec.capacity_bytes,
                        representative_checkpoint_bytes = rec.entry_bytes,
                        target_entries = rec.target_entries,
                        available_ceiling_bytes = rec.available_ceiling_bytes,
                        architecture = %rec.architecture,
                        "Applied model-aware prompt-cache state checkpoint capacity default"
                    );
                    config.prompt_cache.state_checkpoint_capacity_bytes = rec.capacity_bytes;
                }
            }
        }
    }

    if config.prompt_cache.is_enabled()
        && !config.prompt_cache.capacity_bytes_explicit
        && let Some(rec) = crate::server::prompt_cache::recommend_model_kv_store_capacity(
            model_path,
            config.context_size,
            config.prompt_cache.capacity_bytes,
            kv_mode,
        )
        && rec.capacity_bytes > config.prompt_cache.capacity_bytes
    {
        tracing::info!(
            previous_capacity_bytes = config.prompt_cache.capacity_bytes,
            recommended_capacity_bytes = rec.capacity_bytes,
            representative_entry_bytes = rec.entry_bytes,
            representative_tokens = rec.representative_tokens,
            target_entries = rec.target_entries,
            available_ceiling_bytes = rec.available_ceiling_bytes,
            kv_cache_mode = %kv_mode.mode,
            kv_fp16_last_layer = kv_mode.fp16_last_layer,
            architecture = %rec.architecture,
            "Applied model-aware prompt-cache KV store capacity default"
        );
        config.prompt_cache.capacity_bytes = rec.capacity_bytes;
    }

    // hybrid SSM / linear-attention models cannot use APC because
    // their recurrent state cannot be reconstructed from a token-prefix hash.
    // Detect by reading model_type / architectures from config.json and
    // force-disable APC at runtime (the whole-prefix prompt cache is still
    // safe and stays enabled).
    crate::server::prompt_cache::disable_apc_for_hybrid_ssm(&mut config.prompt_cache, model_path);

    // Cross-request prompt-prefix KV cache store.
    // Gated on the config flag so a disabled policy reserves zero memory.
    // wire BatchMetrics into the store so evictions and snapshot misses are
    // counted and exposed via /metrics. Hits, dense misses, and reused tokens
    // are recorded by the scheduler, not through this adapter (#3246).
    if config.prompt_cache.is_enabled() {
        let cache_metrics = Arc::new(crate::server::state::BatchMetricsCacheAdapter::new(
            batch_metrics.clone(),
        ));
        let store = Arc::new(crate::server::prompt_cache::PromptCacheStore::with_metrics(
            config.prompt_cache.clone(),
            cache_metrics,
        ));
        tracing::info!(
            capacity_bytes = config.prompt_cache.capacity_bytes,
            max_entries = config.prompt_cache.max_entries,
            ttl_seconds = config.prompt_cache.ttl.as_secs(),
            snapshot_capacity_bytes = config.prompt_cache.snapshot_capacity_bytes,
            snapshot_max_entries = config.prompt_cache.snapshot_max_entries,
            snapshot_ttl_seconds = config.prompt_cache.snapshot_ttl.as_secs(),
            state_checkpoint_capacity_bytes = config.prompt_cache.state_checkpoint_capacity_bytes,
            min_prefix_tokens = config.prompt_cache.min_prefix_tokens,
            apc_enabled = config.prompt_cache.apc.enabled,
            apc_block_size = config.prompt_cache.apc.block_size,
            apc_hash = %config.prompt_cache.apc.hash,
            "Prompt-prefix cache store enabled (+ APC, snapshots)"
        );
        Some(store)
    } else {
        tracing::debug!("Prompt-prefix KV cache store disabled by config");
        None
    }
}

/// Log the lines that were collected before a subscriber existed
/// ([`ServerStartupConfig::startup_notices`], #2697), each at its own level
/// (#2722). Called by [`start_server`] right after
/// [`initialize_server_logging`], ahead of the router-mode branch, so both
/// router and single-model servers report an invalid or overridden
/// environment variable.
pub(crate) fn log_startup_notices(startup: &ServerStartupConfig) {
    for notice in &startup.startup_notices {
        match notice.level {
            super::StartupNoticeLevel::Info => tracing::info!("{}", notice.message),
            super::StartupNoticeLevel::Warn => tracing::warn!("{}", notice.message),
            super::StartupNoticeLevel::Error => tracing::error!("{}", notice.message),
        }
    }
}

/// Start the server with the given startup configuration.
///
/// Shared entry point used by both `mlxcel serve` and `mlxcel-server`.
pub async fn start_server(mut startup: ServerStartupConfig) -> Result<()> {
    initialize_server_logging(&startup)?;
    // Before any model loads (#3483): a SIGTERM during the load is latched,
    // and the listener returns at once instead of the process dying on the
    // default action or, as a container's PID 1, ignoring the signal.
    let _ = crate::server::shutdown::install();
    crate::server::shutdown::set_drain(std::time::Duration::from_secs(startup.shutdown_timeout));
    log_startup_notices(&startup);
    // The model worker reads it when it plans CUDA memory (#3664).
    crate::server::memory_plan::install_gpu_memory_utilization(startup.gpu_memory_utilization);

    // `--image-model` or `--music-model` with no `-m` (#2825, #3942): no chat
    // checkpoint exists, so
    // `model_path` is empty. Every consumer of it below is either skipped or
    // guarded so the router branch, model facts and media detection cannot
    // read the working directory in place of a checkpoint.
    let sole_model_routes = startup.embedding_serving_mode.sole_model_routes();
    let no_chat = sole_model_routes.is_some();
    if let Some(routes) = sole_model_routes {
        // The tensor- and pipeline-parallel planners read the chat checkpoint
        // to derive a shard plan, and there is none here. Refuse rather than
        // silently start a single-rank server.
        anyhow::ensure!(
            startup.tp_size == 1 && startup.pp_layers.is_none() && startup.pp_auto.is_none(),
            "tensor and pipeline parallelism require a chat model loaded with -m; without it \
             this server serves only {routes}"
        );
    }

    // Vertex AI (GCP) custom-container compat (b10621, #1456): resolved
    // purely from the AIP_* environment variables, before anything binds or
    // loads. With AIP_MODE=PREDICTION, AIP_HTTP_PORT (default 8080)
    // overrides --port, with upstream's warning when the two differ.
    let gcp = crate::server::gcp_compat::resolve_from_env()?;
    if let Some(resolution) = &gcp {
        if startup.port != resolution.port {
            tracing::warn!(
                "Google Cloud Platform compat: overriding server port {} with AIP_HTTP_PORT {}",
                startup.port,
                resolution.port
            );
        }
        startup.port = resolution.port;
        tracing::info!(
            health_route = %resolution.routes.path_health.as_deref().unwrap_or("(default /health)"),
            predict_route = %resolution.routes.path_predict,
            port = resolution.port,
            "Google Cloud Platform (Vertex AI) compat enabled"
        );
    }

    // Resolve credentials before either router-mode early return. Security
    // checks must use the actual parsed keys: a configured key file may contain
    // only comments and blank lines, which is still an unauthenticated server.
    let api_keys = crate::server::resolve_api_keys(&startup.api_keys, &startup.api_key_files)?;
    let (api_keys, webui_policy) = resolve_webui_startup(&mut startup, api_keys)?;
    validate_settings_endpoint_exposure(
        startup.enable_settings,
        &startup.host,
        startup.port,
        &api_keys,
    )?;
    // Server-side MCP tool loop (#1457): refused before any child process
    // starts and before the model loads.
    validate_mcp_startup(&startup, &api_keys, no_chat)?;
    if !api_keys.is_empty() {
        // Never the key material itself: a count is all an operator needs to
        // confirm the file was read, and it is all a log should ever carry.
        tracing::info!("API-key authentication enabled ({} keys)", api_keys.len());
    } else if matches!(
        startup.cors_policy.origins,
        crate::server::OriginPolicy::Wildcard
    ) {
        // Upstream emits the same warning at startup: an origin policy of `*`
        // with no API key is reachable by any page in the browser.
        tracing::warn!(
            "CORS is set to allow all origins ('*') and no API key is set; this can be a \
             security risk (cross-origin attacks). Set --api-key, or narrow --cors-origins / \
             --allowed-origins"
        );
    }

    // b10621 router mode: no model argument plus `--models-dir` or
    // `--models-preset` serves the model-management surface instead of
    // loading one checkpoint (#1438). Preset files are parsed and applied
    // per model inside the router startup; a parse error or untranslatable
    // key fails startup there.
    if startup.model_path.as_os_str().is_empty()
        && (startup.router_models_dir.is_some()
            || startup.models_preset.is_some()
            || startup.webui_enabled)
    {
        return crate::server::router_server::run_router_server(startup, api_keys, webui_policy)
            .await;
    }

    // Outside router mode `--models-preset` steers nothing; accepting and
    // ignoring it would be the silent-ignore failure epic #1431 exists to
    // remove, so it fails loudly (#1438).
    if let Some(preset) = startup.models_preset.as_ref() {
        anyhow::bail!(
            "--models-preset {} applies to the b10621 router server and cannot be combined \
             with a model argument. Drop the model argument to start the router (optionally \
             with --models-dir), or remove --models-preset",
            preset.display()
        );
    }

    // A sampler-order flag that asks for anything but the fixed b10621
    // default chain would silently sample in a different order than the
    // operator requested; fail here, before the multi-GB model load, since
    // the check depends only on the two flag strings (#1436).
    let _adaptive_p_named =
        check_sampler_order(startup.samplers.as_deref(), startup.sampler_seq.as_deref())?;

    // issue #1350: the KV cache mode was resolved against the model family in
    // `into_startup_config`, which runs before the subscriber exists; any
    // substitution was already reported by `log_startup_notices`, so this
    // line states the mode the caches are really built with.
    tracing::info!(
        kv_cache_mode = %startup.kv_cache_mode,
        kv_bits = startup.batch_kv_quant.bits,
        mla_latent_quant = %startup.mla_latent_quant,
        "effective KV cache mode"
    );

    // Nemotron VoiceChat (issues #1374, #1376) is a full-duplex speech model
    // with no chat or completions surface. It is served on the `/v1/realtime`
    // WebSocket by a dedicated engine thread (spawned below, next to the audio
    // wiring); the chat provider skips its worker for this model type, the
    // text warmup is skipped, and the chat routes answer 501 naming the
    // socket.
    let is_voicechat = !no_chat
        && matches!(
            crate::models::get_model_type(&startup.model_path),
            Ok(crate::models::ModelType::NemotronVoiceChat)
        );

    // Issue #688 (M1/M2 hardening): disable CUDA graph capture for hazard-family
    // models (Gemma 4) here, on the main startup thread, before any generation or
    // pipeline worker is spawned and before the first GPU eval latches MLX's
    // process-wide `use_cuda_graphs` static. (DeepSeek-V2 was on this lever from
    // #829 to #831; its collapse turned out to be the broken RMSNorm overlay, not
    // graph capture, so the family was removed.) Performing the env write on this
    // thread (rather than only at the per-load-site calls, which run inside the
    // spawned worker) keeps it sound under Rust 2024's concurrent-getenv rule. This
    // single chokepoint covers every serve path that flows through `start_server`:
    // the batched, legacy, tensor-parallel and XLA workers, the in-process
    // pipeline-parallel worker, and the remote pipeline stage worker (the
    // `serve_remote_pipeline_stage` branch below) all load `startup.model_path`.
    // Unaffected model families and an explicit `MLX_USE_CUDA_GRAPHS` operator
    // override are left untouched.
    if !no_chat {
        crate::loading::maybe_disable_cuda_graphs_for_model_for_path(&startup.model_path);
        validate_muse_glimmer_unsupported_startup(&startup)?;
        validate_sensenova_loop_unsupported_startup(&startup)?;
        validate_nld_generation_mode_startup(&startup)?;
    }

    super::media::configure_image_input_limits(super::media::ImageInputLimits {
        max_payload_bytes: startup.max_image_payload_size,
        max_images_per_request: startup.max_images_per_request,
        max_width: startup.max_image_width,
        max_height: startup.max_image_height,
        max_decode_alloc_bytes: startup.max_image_decode_alloc_bytes,
    });
    super::media::configure_max_video_decode_bytes(startup.max_video_decode_bytes);

    // Axis A weight-load surgery. Install the
    // pipeline *before* worker startup so the spawned model loader
    // thread observes it through the active-pipeline snapshot. When
    // `--surgery` is absent this is a no-op and the load path stays
    // bit-exact with the earlier baseline.
    #[cfg(feature = "surgery")]
    install_surgery_pipeline_for_server(&startup)?;

    // Zero-config multi-machine pipeline bring-up. Runs before
    // the tensor-parallel / pipeline-parallel validators so the emitted TOML
    // passes through the existing distributed resolution path unchanged.
    ServerDistributedFlags::from(&startup).ensure_supported()?;
    // The bring-up waits on the network (discovery, the assignment push, a
    // `--pp-peer` waiting up to `PEER_ASSIGNMENT_TIMEOUT` for its stage) with
    // no model loaded, so a shutdown signal ends it at once (#3483) instead of
    // being latched and ignored until the wait times out on its own.
    let Some(zero_config_plan) =
        crate::server::shutdown::unless_shutdown(run_zero_config_bring_up(&mut startup)).await
    else {
        tracing::info!(
            "shutdown requested during the pipeline bring-up; exiting before any model loads"
        );
        return Ok(());
    };
    let zero_config_plan = zero_config_plan?;
    if startup.dry_run {
        if let Some(plan) = zero_config_plan.as_ref() {
            // Print the topology summary to stdout so CI gates and operators
            // can consume it without scraping logs.
            println!("{}", plan.summary);
            println!(
                "Emitted cluster TOML at: {}",
                startup
                    .distributed_config
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "<not persisted>".to_string())
            );
            return Ok(());
        }
        anyhow::bail!("--dry-run was requested but --pp-auto was not provided; nothing to plan");
    }

    // Install the b10621 RoPE override before anything can load a checkpoint.
    // It is process-wide because each model family reads its own `config.json`
    // inside its own loader, so there is no argument to thread; the worker
    // confirms it actually reached the model once the load returns
    // (`rope_overrides::verify_applied`).
    crate::models::rope_overrides::install(startup.rope_override)
        .map_err(|message| anyhow::anyhow!("{message}"))?;
    if let Some(over) = startup.rope_override.as_ref() {
        tracing::info!(
            "RoPE runtime override: {} (applied to the checkpoint's rope_scaling block and \
             rope_theta before the model is built)",
            over.describe()
        );
    }

    validate_parallel_context_startup(&startup)?;
    validate_pipeline_parallel_startup(&startup)?;
    let tp_support = if no_chat {
        None
    } else {
        Some(resolve_tensor_parallel_runtime_support(&startup)?)
    };

    // One line naming what the context and batch flags actually resolved to.
    // Until #1450 none of these was logged anywhere: `--ctx-size` reached a
    // per-slot divisor and a KV cap and the operator had no way to see either
    // number, so an aggregate that silently became 512 per slot looked exactly
    // like one that stayed at 8192. The per-slot value is the one a single
    // request is bounded by, so it is reported next to the total rather than
    // instead of it.
    {
        let slots = effective_parallel_context_slots(
            startup.n_parallel,
            startup.max_batch_size,
            startup.no_batch,
            startup.kv_unified,
        );
        let per_slot = resolve_parallel_context_size(
            startup.ctx_size,
            startup.n_parallel,
            startup.max_batch_size,
            startup.no_batch,
            startup.kv_unified,
        );
        tracing::info!(
            ctx_size = startup.ctx_size,
            ctx_size_per_slot = per_slot,
            context_slots = slots,
            kv_unified = startup.kv_unified,
            n_parallel = startup.n_parallel,
            prefill_chunk_size = startup.prefill_chunk_size,
            prefill_chunk_size_contended = startup.prefill_chunk_size_contended,
            max_kv_size = ?startup.max_kv_size,
            swa_full = startup.swa_full,
            "resolved context and batch geometry (0 = the checkpoint's own trained context)"
        );
        // Issue #3257: when `--swa-full` is enabled, log both the windowed and
        // full-size sliding KV estimates at the resolved context length.
        if startup.swa_full && !startup.model_path.as_os_str().is_empty() {
            let mut ctx_len = if per_slot > 0 {
                per_slot as u64
            } else {
                crate::execution::memory_estimate::DEFAULT_CTX_LEN
            };
            if let Some(max_kv) = startup.max_kv_size.filter(|&n| n > 0) {
                ctx_len = ctx_len.min(max_kv as u64);
            }
            let kv_sizing =
                crate::server::kv_mode_for_batch(startup.kv_cache_mode, &startup.batch_kv_quant);
            if let Some(est) = crate::execution::kv_arch::estimate_sliding_kv_from_model_dir(
                &startup.model_path,
                ctx_len.max(1),
                kv_sizing,
                1,
            ) {
                tracing::info!(
                    ctx_len = ctx_len.max(1),
                    sliding_windowed_bytes = est.windowed_bytes,
                    sliding_full_bytes = est.full_bytes,
                    total_kv_windowed_bytes = est.total_windowed_bytes,
                    total_kv_full_bytes = est.total_full_bytes,
                    "{}",
                    crate::execution::kv_arch::format_swa_full_startup_log(ctx_len.max(1), &est),
                );
            }
        }
    }

    if startup.ubatch_size_provided {
        tracing::info!("--ubatch-size is not applicable on Apple Silicon unified memory; ignored");
    }
    if startup.batch_size_conflict {
        tracing::warn!(
            "--batch-size and --prefill-chunk-size both provided; \
             --prefill-chunk-size takes precedence"
        );
    }

    // Log hardware capabilities (detection is cached; subsequent calls are free).
    {
        let hw = mlxcel_core::hardware::get_hardware();
        tracing::debug!(
            vendor = ?hw.vendor,
            device_name = hw.device_name,
            device_architecture = hw.device_architecture.as_deref().unwrap_or(""),
            device_memory_bytes = hw.device_memory_bytes,
            silicon_gen = %hw.silicon_gen,
            gpu_cores = hw.gpu_core_count,
            memory_gb = hw.unified_memory_gb,
            bandwidth_gbps = hw.memory_bandwidth_gbps,
            neural_accelerator = hw.has_neural_accelerator,
            metal_version = hw.metal_version,
            macos_supports_na = hw.macos_supports_na,
            "Hardware capabilities detected"
        );
        // The CUDA half of the same report (#1537). It is kept out of
        // `HardwareCapabilities` on purpose: that struct is built at the top of
        // `main`, before the environment defaults MLX reads are applied, and
        // probing a CUDA device there would move device initialisation ahead of
        // them. Emitted as structured fields alongside so a log consumer sees
        // one hardware record either way.
        tracing::debug!(
            compute_capability = ?mlxcel_core::hardware::cuda_compute_capability(),
            compiled_cuda_architectures = mlxcel_core::hardware::compiled_cuda_architectures(),
            "CUDA architecture capabilities detected"
        );
        // The ROCm half (#1805), recorded the same way. `gfx_target` is None
        // on every backend but ROCm, so this record is empty rather than
        // misleading off AMD.
        tracing::debug!(
            gfx_target = mlxcel_core::rocm_arch::device_gfx_target().unwrap_or(""),
            compiled_rocm_architectures = mlxcel_core::rocm_arch::compiled_rocm_architectures(),
            "HIP architecture capabilities detected"
        );
        // The graph capture budget `main` applied for this checkpoint's
        // family before any MLX op (#1798). Info, not debug: it changes
        // decode throughput and peak memory, so an operator reading a log
        // should see it without raising verbosity.
        if let Some(summary) = mlxcel_core::hardware::cuda_graph_budget_startup_summary() {
            tracing::info!(
                budget = ?mlxcel_core::hardware::applied_cuda_graph_budget(),
                "{summary}"
            );
        }
        // What MLX reads for the variables written at startup, including the
        // graph capture switch `start_server` wrote above (#2803).
        mlxcel_core::native_env::log_effective_native_env();
    }

    // Invalid explicit request caps fail startup, rather than silently disabling admission.
    crate::execution::request_memory::budget_override()?;
    let runtime = crate::initialize_runtime_checked()?;
    if let Some(invalid) = runtime.invalid_device_override.as_deref() {
        tracing::warn!(
            value = invalid,
            "Ignoring invalid MLXCEL_DEVICE override; using gpu"
        );
    }
    tracing::info!("Runtime device: {}", runtime.device);
    if runtime.cpu_override {
        // Say why the CPU is in use, so a CPU line on a GPU host is not read
        // as a missing backend (issue #1421).
        tracing::info!(
            gpu_backend_available = mlxcel_core::gpu_backend_available(),
            "Running on the CPU because MLXCEL_DEVICE=cpu asked for it"
        );
    }
    // Report the effective CUDA graph-cache LRU capacity now that a tracing
    // subscriber is installed (initialize_server_logging, above) and the runtime
    // device is known to be CUDA. `apply_cuda_graph_cache_default` sets the env var
    // at the top of `main()`, before any subscriber exists, so this is the first
    // point on the server path where the choice can actually be logged (issue #818).
    #[cfg(feature = "cuda")]
    if runtime.device == crate::RuntimeDevice::Gpu {
        let cache_size =
            std::env::var("MLX_CUDA_GRAPH_CACHE_SIZE").unwrap_or_else(|_| "unset".to_string());
        tracing::info!(
            "CUDA graph-cache LRU capacity: MLX_CUDA_GRAPH_CACHE_SIZE={cache_size} (mlxcel raises MLX's default of 400 to 2000 so long-lived, shape-diverse decode does not hit the cache-thrashing abort from issue #818, unless an operator override is set)"
        );
    }
    if let Some(max_memory) = runtime.wired_limit_bytes {
        tracing::info!(
            "Wired memory limit: {:.1} GB",
            max_memory as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    } else if runtime.device == crate::RuntimeDevice::Gpu {
        let max_memory = mlxcel_core::gpu_max_memory_size();
        tracing::info!(
            "GPU memory: {:.1} GB (no wired limit)",
            max_memory as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    // Disaggregated roles fail closed without a cluster secret (#2655),
    // before any peer probe, listener bind, or weight load. `Hybrid` (the
    // single-node default) resolves to `None` without reading any source.
    let serving_mode = resolve_serving_mode(&startup);
    let toml_secret_file = match serving_mode {
        crate::distributed::disaggregated::ServingMode::Hybrid => None,
        _ => toml_cluster_secret_file(&startup)?,
    };
    let cluster_auth = resolve_disaggregated_cluster_auth(
        &ClusterSecretSources::from_env(
            startup.cluster_secret_file.as_deref(),
            toml_secret_file.as_deref(),
        ),
        serving_mode,
    )?;

    // -- Distributed mode initialization --
    let distributed = resolve_distributed_startup(&startup).await?;

    let mut config = build_server_config(&startup, api_keys);
    config.cluster_auth = cluster_auth;

    // Vertex AI compat routes (#1456): recorded on the config so the router
    // mounts them, and the predict path is refused now, before the model
    // load, when it collides with a registered route (upstream exits on the
    // same condition in `register_gcp_compat`).
    config.gcp = gcp.map(|resolution| resolution.routes);
    crate::server::gcp_compat::check_predict_collision(&config)?;

    if config.pipeline_parallel_runtime.is_some() && distributed.pipeline_runtime.is_some() {
        anyhow::bail!(
            "server startup resolved both in-process and remote pipeline runtimes; remove either --pp-layers or the remote pipeline cluster topology"
        );
    }
    config.pipeline_parallel_runtime = distributed
        .pipeline_runtime
        .or(config.pipeline_parallel_runtime.take());
    if let Some(tp_support) = tp_support.as_ref() {
        apply_tensor_parallel_runtime_support(&mut config, tp_support);
    }
    if config.tensor_parallel.tp_size > 1 {
        if config.no_batch {
            tracing::info!(
                "Tensor parallel runtime enabled; using legacy sequential worker for this runtime"
            );
        } else {
            tracing::info!("Tensor parallel runtime enabled; batch scheduler remains active");
        }
    }
    if let Some(ref pipeline_runtime) = config.pipeline_parallel_runtime {
        tracing::info!(
            "Server pipeline runtime enabled ({})",
            pipeline_runtime.describe()
        );
    }
    if let Some(elastic_cfg) = resolve_elastic_pp_config(&startup) {
        if config.pipeline_parallel_runtime.is_none() {
            tracing::warn!(
                "--enable-elastic-pp was set but no pipeline-parallel runtime is active; \
                 elastic repartitioning requires PP (ignore if launching as a peer)"
            );
        } else {
            tracing::info!(
                drain_timeout_s = elastic_cfg.drain_timeout.as_secs(),
                cool_down_s = elastic_cfg.cool_down.as_secs(),
                pressure_fraction = elastic_cfg.trigger_memory_fraction,
                "Elastic pipeline repartitioning enabled (experimental, see \
                 docs_internal/architecture/elastic-pipeline-repartition-20260418.md)"
            );
        }
    }
    // A reasoning-effort steering model needs the per-request level, which
    // only the batch scheduler carries (issue #3457).
    super::reasoning_steering_startup_guard::refuse_reasoning_effort_steering_on_unsteered_paths(
        &startup.model_path,
        super::reasoning_steering_startup_guard::ServePaths {
            pipeline_parallel: config.pipeline_parallel_runtime.is_some()
                || distributed.remote_stage_service.is_some()
                || startup.pp_peer,
            serving_mode: config.serving_mode,
            xla: xla_serve_backend_active(),
        },
    )?;
    if let Some(service_config) = distributed.remote_stage_service {
        return serve_remote_pipeline_stage(service_config).await;
    }
    // The router branch below is unreachable for image-only serving because a
    // router selector is a startup error alongside `--image-model` without `-m`.
    let (tokenizer, chat_template) =
        if chat_front_unused(&startup.model_path, no_chat, config.serving_mode) {
            (
                crate::tokenizer::MlxcelTokenizer::empty(),
                ChatTemplateProcessor::default(),
            )
        } else {
            load_chat_front(&startup)?
        };

    // `--dry-sequence-breaker` carries b10621's string value domain since
    // #1485; the effective set (default set, replacement values, or the
    // `none` sentinel) was resolved into the config by
    // `build_server_config`, and breaker token data is derived against the
    // vocabulary at enqueue time. Log the effective set once so an operator
    // can see which policy the server runs.
    if !config.default_dry_sequence_breakers.is_empty() {
        tracing::info!(
            breakers = ?config.default_dry_sequence_breakers,
            "DRY sequence breakers active (b10621 semantics: breaker token data derived from the vocabulary per request)"
        );
    }

    // If the serving role is "router", start the lightweight HTTP router front-end
    // and return without loading model weights.
    if config.serving_mode == crate::distributed::disaggregated::ServingMode::Router {
        let addr = config.serving_bind.ok_or_else(|| {
            anyhow::anyhow!("the router (--node-role router) requires --serving-bind <host:port>")
        })?;
        // The router's role transport authenticates every connection with
        // the cluster secret (#2655); `cluster_auth` is `Some` here because
        // the resolver above fails closed for the router role, and
        // `RouterState::build` enforces it again by refusing a transport bound
        // without the secret. The pool's router profile keeps a refused
        // connect to a dead prefill node from delaying failover by the
        // default backoff (#2712).
        let transport = std::sync::Arc::new(
            crate::distributed::tcp_transport::TcpTransport::bind(
                crate::distributed::tcp_transport::TcpTransportConfig {
                    bind_address: addr.to_string(),
                    auth: config.cluster_auth.clone(),
                    pool_config: crate::distributed::connection_pool::PoolConfig::router(),
                    ..Default::default()
                },
            )
            .await?,
        );
        let reply_to = crate::distributed::transport::Transport::local_addr(transport.as_ref())?;
        let config_arc = std::sync::Arc::new(config.clone());
        // Attach the native chat renderer here too (#1338). `AppState` does
        // this for every other construction path, and the router's own refusal
        // of the Kimi K3 format keys off the renderer having produced token
        // ids; without the attachment that refusal never fires and the request
        // falls through to the generic template, whose rendered text is then
        // re-tokenized with control-token spellings recognized.
        let (tokenizer_arc, chat_template) =
            crate::server::state::attach_native_chat_renderer_for_model(
                tokenizer,
                chat_template,
                Some(&startup.model_path),
            );
        let chat_template_arc = std::sync::Arc::new(chat_template);
        let state = std::sync::Arc::new(crate::server::router_front::RouterState::build(
            config_arc,
            transport,
            reply_to,
            chat_template_arc,
            tokenizer_arc,
            startup.model_path.clone(),
        )?);
        crate::server::router_front::spawn_result_demux(state.clone());
        crate::server::router_front::spawn_health_monitor(state.clone());
        let app = crate::server::router_front::create_router_app(state);
        tracing::info!(
            host = %startup.host,
            port = startup.port,
            "Starting disaggregated router front-end"
        );
        return serve_http(&startup, app).await;
    }

    // Create shared batch metrics and observability that both ModelProvider
    // and AppState read/write.
    let batch_metrics = Arc::new(BatchMetrics::new());
    let batch_observability = Arc::new(BatchObservability::new());

    // The id a server without a chat model answers to: the first `--alias`
    // entry, else the side checkpoint's directory name. The chat provider,
    // `AppState`'s display id and the side provider all report this one value
    // (#2825).
    let sole_model_id = startup.model_alias.clone().unwrap_or_else(|| {
        startup
            .image_model_path
            .as_deref()
            .or(startup.music_model_path.as_deref())
            .map(side_model_id_for_path)
            .unwrap_or_default()
    });

    let prompt_cache_store = if no_chat {
        // No chat worker exists to donate or adopt a prefix (#2825).
        None
    } else {
        resolve_prompt_cache_store(&mut config, &startup.model_path, &batch_metrics)
    };

    // `--timeout` is validated inside `new_with_server_config_and_prompt_cache` and
    // the resolved `Duration` is stashed on `ModelProvider`, where it flows into the drain loops.
    // A zero value triggers a logged warning and falls back to the 300 s default.
    let model_provider = Arc::new(if let Some(routes) = sole_model_routes {
        ModelProvider::new_without_chat_model_for_side_model(
            sole_model_id,
            format!(
                "Chat generation is disabled: this server was started without -m and serves only \
                 {routes}"
            ),
            &config,
            batch_metrics.clone(),
            batch_observability.clone(),
        )?
    } else {
        ModelProvider::new_with_server_config_and_prompt_cache(
            startup.model_path.clone(),
            startup.adapter_path.clone(),
            &config,
            prompt_cache_store.clone(),
            batch_metrics.clone(),
            batch_observability.clone(),
        )?
    });

    // From here on the worker owns a model (or is loading one). Every exit
    // below, the side-model resolution errors included, goes through the join
    // inside `serve_with_model_provider`, which shuts down the side workers
    // first and then this chat worker, so the process never returns from
    // `main` while a worker still frees MLX state (#2738, #2745).
    serve_with_model_provider(
        startup,
        ChatServeInputs {
            config,
            is_voicechat,
            chat_template,
            tokenizer,
            batch_metrics,
            batch_observability,
            prompt_cache_store,
            webui_policy,
            model_provider,
        },
    )
    .await
}

/// What `start_server` has resolved by the time the chat model worker exists,
/// handed to [`serve_with_model_provider`] as one value.
struct ChatServeInputs {
    config: ServerConfig,
    is_voicechat: bool,
    chat_template: ChatTemplateProcessor,
    tokenizer: crate::tokenizer::MlxcelTokenizer,
    batch_metrics: Arc<BatchMetrics>,
    batch_observability: Arc<BatchObservability>,
    prompt_cache_store: Option<Arc<crate::server::prompt_cache::PromptCacheStore>>,
    #[cfg(feature = "webui")]
    webui_policy: Option<super::webui::security::WebUiSecurityPolicy>,
    #[cfg(not(feature = "webui"))]
    webui_policy: Option<()>,
    model_provider: Arc<ModelProvider>,
}

/// The second half of `start_server`: warmup, side models, `AppState` and the
/// listener.
///
/// Every return, the `?` early exits included, reaches the exit join below.
/// The side models are registered in `side_workers` as they are created, so a
/// resolution error after an earlier side worker loaded still shuts that
/// worker down before the chat worker (#2745).
async fn serve_with_model_provider(
    startup: ServerStartupConfig,
    inputs: ChatServeInputs,
) -> Result<()> {
    let model_provider_for_exit = Arc::clone(&inputs.model_provider);
    let mut side_workers = Vec::new();
    let served = serve_with_side_model_workers(startup, inputs, &mut side_workers).await;
    join_model_workers_before_exit(
        side_workers,
        model_provider_for_exit,
        served,
        super::WORKER_EXIT_TIMEOUT,
    )
    .await
}

/// A side worker whose thread must be joined before the process exits.
///
/// The closure owns one `Arc` clone of the provider, so the worker outlives
/// the `AppState` that also holds it and `shutdown_and_wait` can run after
/// the HTTP server has stopped.
struct SideWorkerExit {
    name: &'static str,
    shutdown: Box<dyn FnOnce(std::time::Duration) -> Result<()> + Send>,
}

impl SideWorkerExit {
    fn new<P>(name: &'static str, provider: P) -> Self
    where
        P: SideWorkerProvider,
    {
        Self {
            name,
            shutdown: Box::new(move |timeout| provider.shutdown_and_wait(timeout)),
        }
    }
}

/// The one operation the exit path needs from a side provider, so audio,
/// embedding, image, rerank and realtime providers share one collector.
trait SideWorkerProvider: Send + 'static {
    fn shutdown_and_wait(self, timeout: std::time::Duration) -> Result<()>;
}

impl SideWorkerProvider for Arc<dyn crate::server::audio_model::AudioModelProvider> {
    fn shutdown_and_wait(self, timeout: std::time::Duration) -> Result<()> {
        self.as_ref().shutdown_and_wait(timeout)
    }
}

impl SideWorkerProvider for Arc<dyn crate::server::embedding_model::EmbeddingModelProvider> {
    fn shutdown_and_wait(self, timeout: std::time::Duration) -> Result<()> {
        self.as_ref().shutdown_and_wait(timeout)
    }
}

impl SideWorkerProvider for Arc<dyn crate::server::image_model::ImageModelProvider> {
    fn shutdown_and_wait(self, timeout: std::time::Duration) -> Result<()> {
        self.as_ref().shutdown_and_wait(timeout)
    }
}

impl SideWorkerProvider for Arc<dyn crate::server::music_model::MusicModelProvider> {
    fn shutdown_and_wait(self, timeout: std::time::Duration) -> Result<()> {
        self.as_ref().shutdown_and_wait(timeout)
    }
}

impl SideWorkerProvider for Arc<dyn crate::server::rerank_model::RerankModelProvider> {
    fn shutdown_and_wait(self, timeout: std::time::Duration) -> Result<()> {
        self.as_ref().shutdown_and_wait(timeout)
    }
}

impl SideWorkerProvider for Arc<dyn crate::server::decision_model::DecisionModelProvider> {
    fn shutdown_and_wait(self, timeout: std::time::Duration) -> Result<()> {
        self.as_ref().shutdown_and_wait(timeout)
    }
}

impl SideWorkerProvider for Arc<crate::server::realtime_engine::RealtimeVoiceChatEngine> {
    fn shutdown_and_wait(self, timeout: std::time::Duration) -> Result<()> {
        self.as_ref().shutdown_and_wait(timeout)
    }
}

/// Build the Responses-API store from the resolved limits, shared by the
/// single-model server and by every model a router pool loads (issue #2901).
///
/// `--responses-store-max-entries 0` disables the store. A TTL of `0` means
/// "no TTL", mapped to a very large duration so the sweep is a no-op.
pub(crate) fn build_responses_store(
    startup: &ServerStartupConfig,
) -> Option<Arc<super::responses_store::ResponsesStore>> {
    if startup.responses_store_max_entries == 0 {
        return None;
    }
    let ttl = if startup.responses_store_ttl_secs == 0 {
        std::time::Duration::from_secs(u64::MAX / 2)
    } else {
        std::time::Duration::from_secs(startup.responses_store_ttl_secs)
    };
    Some(Arc::new(super::responses_store::ResponsesStore::new(
        super::responses_store::ResponsesStoreConfig {
            max_entries: startup.responses_store_max_entries,
            max_bytes: startup.responses_store_max_bytes,
            ttl,
            background_max_jobs: startup.responses_background_max_jobs,
            background_ephemeral_ttl: std::time::Duration::from_secs(
                startup.responses_background_ephemeral_ttl_secs.max(1),
            ),
            background_event_log_bytes: startup.responses_background_event_log_bytes,
        },
    )))
}

async fn serve_with_side_model_workers(
    startup: ServerStartupConfig,
    inputs: ChatServeInputs,
    side_workers: &mut Vec<SideWorkerExit>,
) -> Result<()> {
    let ChatServeInputs {
        config,
        is_voicechat,
        chat_template,
        tokenizer,
        batch_metrics,
        batch_observability,
        prompt_cache_store,
        webui_policy,
        model_provider,
    } = inputs;
    let no_chat = config.embedding_serving_mode.sole_model_routes().is_some();
    // Warmup generates a chat token, and image-only has no chat worker to run
    // it on (#2825).
    if startup.warmup && !no_chat {
        run_startup_warmup(&startup.model_path, model_provider.as_ref());
    }

    // Warn if operator requested a distinct /metrics port — not yet wired.
    if let Some(requested) = startup.metrics_port
        && requested != startup.port
    {
        tracing::warn!(
            "--metrics-port {} requested, but the /metrics endpoint is \
             multiplexed onto the main HTTP port ({}). A separate metrics \
             listener is deferred to a follow-up rollout.",
            requested,
            startup.port
        );
    }

    // Construct the chrome-tracing writer when --debug-pp-trace is set.
    let pp_tracer = startup.debug_pp_trace.as_ref().map(|path| {
        tracing::info!(
            path = %path.display(),
            "Enabling pipeline scheduler chrome-tracing (--debug-pp-trace)"
        );
        Arc::new(crate::distributed::pipeline::PpTracer::new(path.clone()))
    });

    // detect static media-input capabilities once at startup so
    // the chat handler can short-circuit unsupported requests with a 400.
    let media_support = detect_model_media_support(&startup.model_path);
    // Resolved here, before the listener is bound, so the video-frames
    // fallback neither canonicalizes the allowlist nor spawns the ffmpeg probe
    // on a request's Tokio worker (issue #1766).
    // It also runs the writable-allowlist-directory warning.
    let video_dir_allowlist = resolve_video_request_inputs(media_support);

    // Build the Responses-API stores from the resolved limits.
    let responses_store = build_responses_store(&startup);
    let conversation_store = if startup.conversation_store_max_entries == 0 {
        None
    } else {
        let ttl = if startup.conversation_store_ttl_secs == 0 {
            std::time::Duration::from_secs(u64::MAX / 2)
        } else {
            std::time::Duration::from_secs(startup.conversation_store_ttl_secs)
        };
        Some(Arc::new(super::conversation_store::ConversationStore::new(
            super::conversation_store::ConversationStoreConfig {
                max_entries: startup.conversation_store_max_entries,
                max_bytes: startup.conversation_store_max_bytes,
                ttl,
            },
        )))
    };

    // Speech-to-text wiring: when the loaded checkpoint is a Whisper-style ASR
    // model, populate the audio slot so `/v1/audio/transcriptions` and
    // `/v1/audio/translations` are served. `WhisperSttProvider::load` hands the
    // checkpoint path to its own dedicated worker thread, which loads the
    // weights and evaluates every transcription on that one stream-initialized
    // thread (MLX work is thread-affine); the load happens off this startup
    // thread. The chat ModelProvider load above is a no-op for this checkpoint
    // (the worker logs and returns), matching the single-model "speech-to-text
    // only" deployment; serving chat and STT simultaneously is out of scope.
    // Audio admission bounds (#373). Read from the in-scope `config` before it is
    // moved into `AppState`: a bounded command queue (queue depth) plus a
    // per-request reply timeout, shared by the STT and TTS workers. A `0` timeout
    // falls back to the default rather than timing out instantly; a `0` queue
    // depth is clamped at the channel boundary inside `AudioWorker::spawn`.
    let audio_queue_depth = config.audio_queue_depth;
    let audio_request_timeout =
        std::time::Duration::from_secs(if config.audio_request_timeout_secs == 0 {
            crate::server::config::DEFAULT_AUDIO_REQUEST_TIMEOUT_SECS
        } else {
            config.audio_request_timeout_secs
        });
    let audio_model: Option<Arc<dyn crate::server::audio_model::AudioModelProvider>> = if no_chat {
        // Empty model path: no checkpoint to classify (#2825).
        None
    } else {
        match crate::models::get_model_type(&startup.model_path) {
            Ok(crate::models::ModelType::Whisper) => {
                tracing::info!(
                    "Detected Whisper speech-to-text checkpoint; loading audio model for \
                     /v1/audio/transcriptions and /v1/audio/translations"
                );
                match crate::server::whisper_stt::WhisperSttProvider::load(
                    &startup.model_path,
                    audio_queue_depth,
                    audio_request_timeout,
                ) {
                    Ok(provider) => Some(Arc::new(provider)),
                    Err(err) => {
                        tracing::error!("Failed to load Whisper speech-to-text model: {err}");
                        None
                    }
                }
            }
            Ok(crate::models::ModelType::Lfm3Audio) | Ok(crate::models::ModelType::Lfm3Omni) => {
                tracing::info!(
                    "Detected LFM3-Audio/Omni checkpoint; loading audio model for \
                     /v1/audio/transcriptions and /v1/audio/speech"
                );
                match crate::server::lfm3_audio_provider::Lfm3AudioProvider::load(
                    &startup.model_path,
                    audio_queue_depth,
                    audio_request_timeout,
                ) {
                    Ok(provider) => Some(Arc::new(provider)),
                    Err(err) => {
                        tracing::error!("Failed to load LFM3 speech model: {err}");
                        None
                    }
                }
            }
            Ok(crate::models::ModelType::Kokoro) => {
                tracing::info!(
                    "Detected Kokoro text-to-speech checkpoint; loading audio model for \
                     /v1/audio/speech"
                );
                Some(load_primary_kokoro_tts(
                    &startup.model_path,
                    audio_queue_depth,
                    audio_request_timeout,
                )?)
            }
            _ => None,
        }
    };
    if let Some(provider) = &audio_model {
        side_workers.push(SideWorkerExit::new("audio", Arc::clone(provider)));
    }

    // Realtime VoiceChat wiring (#1376): load the checkpoint on the engine's
    // own thread and block until it is ready, so `/health` is truthful once
    // the listener binds. A failed load is fatal: the operator asked to serve
    // this checkpoint and it has no other route to fall back to.
    let realtime_engine = if is_voicechat {
        let model_id = config
            .model_alias
            .clone()
            .unwrap_or_else(|| model_provider.model_id().to_string());
        tracing::info!(
            "Detected Nemotron VoiceChat checkpoint; loading it on the realtime engine thread \
             for /v1/realtime"
        );
        let engine = crate::server::realtime_engine::RealtimeVoiceChatEngine::spawn(
            &startup.model_path,
            model_id,
        )
        .map_err(|err| anyhow::anyhow!("failed to load Nemotron VoiceChat: {err:#}"))?;
        tracing::info!("Nemotron VoiceChat ready; serving the /v1/realtime WebSocket");
        Some(Arc::new(engine))
    } else {
        None
    };
    if let Some(engine) = &realtime_engine {
        side_workers.push(SideWorkerExit::new("realtime", Arc::clone(engine)));
    }

    // Embedding wiring (#1353): `--embedding-model` loads a second checkpoint
    // on its own worker thread; without it, an `-m` that detects as an
    // embedding kind is served on `/v1/embeddings` instead of chat (the chat
    // worker's `load_model` bails and logs, exactly like the Whisper path).
    // Naming both is a configuration error, reported before the listener
    // binds. A failing `--embedding-model` load is fatal for the same reason;
    // a failing `-m` embedding load logs and leaves the slot empty so the
    // server still answers with structured 501s.
    // b10621 options this build parses but does not yet act on (issue #1447).
    // Said once at startup rather than left silent: the manifest records them
    // as deferred with a linked issue, and an operator who passed one needs to
    // know the request path does not honour it yet.
    if config.no_prefill_assistant {
        tracing::info!(
            "--no-prefill-assistant: a trailing assistant message is answered with a fresh turn \
             rather than continued. Assistant prefill is on by default since #1470, matching \
             llama-server"
        );
    }

    let served_chat_id = config
        .model_alias
        .clone()
        .unwrap_or_else(|| model_provider.model_id().to_string());
    // b10621 keeps every `--alias a,b,c` entry as an API-visible name; mlxcel
    // serves the first and does not yet report the rest on `/v1/models`
    // (#1438 owns the model-object `aliases` array). Say so once at startup so
    // an operator who passed a list is not left guessing which name the server
    // answers to (issue #1434).
    if config.model_aliases.len() > 1 {
        tracing::info!(
            "serving model id '{served_chat_id}'; the additional --alias entries [{}] are \
             reported in the /v1/models model object's aliases array (#1438)",
            config.model_aliases[1..].join(", ")
        );
    }
    // `--pooling` is installed before any embedding checkpoint is loaded,
    // because every family resolves its mode inside its own constructor
    // (#1452). The cell is cleared when the flag was not given so a previous
    // in-process server (the test harness runs several) cannot leak its
    // choice into this one.
    crate::embeddings::set_pooling_override(startup.pooling);
    let embedding_model = resolve_embedding_provider(&startup, &config, &served_chat_id)?;
    if let Some(provider) = &embedding_model {
        side_workers.push(SideWorkerExit::new("embedding", Arc::clone(provider)));
    }
    // `--image-model` is an explicit side model: failing to load it is fatal,
    // so a command line that asked for image routes never serves 501 for them.
    let image_model = resolve_image_provider(&startup)?;
    if let Some(provider) = &image_model {
        side_workers.push(SideWorkerExit::new("image", Arc::clone(provider)));
    }
    let music_model = resolve_music_provider(&startup, config.audio_queue_depth)?;
    if let Some(provider) = &music_model {
        side_workers.push(SideWorkerExit::new("music", Arc::clone(provider)));
    }
    // Rerank wiring (#1356) follows the same rule, with one addition: a
    // generative reranker's checkpoint is indistinguishable from a chat
    // model's, so `--reranker-model` is the only way to reach it and naming
    // the same path in `-m` and `--reranker-model` loads it once on the rerank
    // worker instead of being an error.
    let rerank_model = resolve_rerank_provider(&startup, &config, &served_chat_id)?;
    if let Some(provider) = &rerank_model {
        side_workers.push(SideWorkerExit::new("rerank", Arc::clone(provider)));
    }
    // A multi-vector embedder also serves `/v1/rerank` by MaxSim when no
    // reranker was configured (#1426). The provider shares the embedding
    // worker, so it is not pushed as a second side worker.
    let reranker_configured = config.reranker_model_path.is_some()
        || resolve_rerank_source(&startup.model_path, None)
            .is_ok_and(|source| source != RerankSource::None);
    let rerank_model = crate::server::rerank_maxsim::resolve_late_interaction_reranker(
        rerank_model,
        reranker_configured,
        embedding_model.as_ref(),
        config.embd_normalize,
    );
    // `--decision-model` (#2343) is always an explicit side model, so a load
    // failure is fatal like `--image-model`. Its id is the directory name.
    let decision_model = crate::server::decision_worker::resolve_decision_provider(
        startup.decision_model_path.as_deref(),
        startup
            .decision_model_path
            .as_deref()
            .map(side_model_id_for_path)
            .unwrap_or_default(),
        config.embedding_queue_depth,
        config.embedding_request_timeout_secs,
    )?;
    if let Some(provider) = &decision_model {
        side_workers.push(SideWorkerExit::new("decision", Arc::clone(provider)));
    }
    // A mode flag that resolved no worker is a command line that cannot do
    // what it asked for, so it fails here rather than answering 501 to every
    // request for the life of the process (#1452).
    check_serving_mode(
        &config,
        embedding_model.is_some(),
        rerank_model.is_some(),
        image_model.is_some(),
        music_model.is_some(),
    )?;

    // The MCP servers start last (#1457), once the model is loaded and the
    // exposure gate has passed: discovery lists each server's tools, and a
    // server that fails is logged and left unavailable.
    let mcp_runtime = match startup.mcp.clone() {
        Some(mcp) => Some(super::mcp::McpRuntime::start(mcp).await),
        None => None,
    };

    let state = AppState::with_observability(
        model_provider,
        config,
        chat_template,
        tokenizer,
        startup.model_path.clone(),
        batch_metrics,
        batch_observability,
    )
    .with_media_support(media_support)
    .with_video_dir_allowlist(video_dir_allowlist)
    .with_pp_tracer(pp_tracer)
    .with_prompt_cache(prompt_cache_store)
    .with_responses_store(responses_store)
    .with_conversation_store(conversation_store)
    .with_mcp(mcp_runtime)
    .with_audio_model(audio_model)
    .with_embedding_model(embedding_model)
    .with_image_model(image_model)
    .with_music_model(music_model)
    .with_rerank_model(rerank_model)
    .with_decision_model(decision_model)
    .with_realtime_engine(realtime_engine);
    #[cfg(feature = "webui")]
    let state = state.with_webui_startup(Arc::new(startup.clone()));
    let app = match webui_policy {
        #[cfg(feature = "webui")]
        Some(policy) => create_app_with_secured_ui(state, policy),
        _ => create_app(state),
    };

    serve_http(&startup, app).await
}

/// Join the side workers and then the chat model worker before
/// `start_server` returns (#2738, #2745).
///
/// The side workers run first, each with whatever remains of `timeout`, so
/// one deadline covers the whole teardown. A side-worker shutdown failure is
/// logged with `warn!` and never replaces the error that ended serving: a
/// side model was optional, and reporting it instead of the real failure
/// (a bind error, an unloadable `--image-model`) would hide why the process
/// is exiting. The chat worker is joined next by
/// [`join_model_worker_before_exit`], which owns the error precedence.
async fn join_model_workers_before_exit(
    side_workers: Vec<SideWorkerExit>,
    model_provider: Arc<ModelProvider>,
    served: Result<()>,
    timeout: std::time::Duration,
) -> Result<()> {
    let started = std::time::Instant::now();
    if !side_workers.is_empty() {
        let side_join = tokio::task::spawn_blocking(move || {
            let mut all_exited = true;
            for worker in side_workers {
                let remaining = timeout.saturating_sub(started.elapsed());
                match (worker.shutdown)(remaining) {
                    Ok(()) => {}
                    Err(ref err) => {
                        all_exited = false;
                        tracing::warn!(
                            worker = worker.name,
                            "side model worker did not exit cleanly before process exit: {err:#}"
                        );
                    }
                }
            }
            all_exited
        })
        .await;
        match side_join {
            Ok(true) => tracing::info!("side model workers exited before process exit"),
            Ok(false) => {}
            Err(join_err) => {
                tracing::warn!("side model worker shutdown task failed: {join_err}");
            }
        }
    }
    let remaining = timeout.saturating_sub(started.elapsed());
    join_model_worker_before_exit(model_provider, served, remaining).await
}

/// Join the chat model worker before `start_server` returns (#2738).
///
/// `serve_http` returns only once the listener is gone (a bind or TLS error,
/// or the accept loop ending), and the side-model resolution steps can fail
/// while the chat worker is still loading. Either way the worker may still
/// hold the model, and returning from `main` would run the C runtime's static
/// destructors while the worker frees MLX arrays on its own thread, which
/// aborts with `pure virtual method called` on the CPU backend. The wait runs
/// on the blocking pool so it does not stall the HTTP runtime's workers. The
/// error that ended serving is logged before the wait starts, so a bind or
/// TLS failure during a long model load reads as a failure in the log rather
/// than a silent wait; it is still returned unchanged for `main` to print. A
/// shutdown failure is logged and never replaces that error.
///
/// `timeout` is the whole budget for this join; callers pass
/// [`super::WORKER_EXIT_TIMEOUT`]. Model load has no cancellation point, so a
/// timeout means the worker is still running: the `warn!` and the returned
/// error say so, and that a CPU build may abort with `pure virtual method
/// called` at exit if the worker does not finish first.
async fn join_model_worker_before_exit(
    model_provider: Arc<ModelProvider>,
    served: Result<()>,
    timeout: std::time::Duration,
) -> Result<()> {
    if let Err(ref err) = served {
        tracing::error!("server stopped: {err:#}; waiting for the model worker to exit");
    }
    let shutdown = tokio::task::spawn_blocking(move || model_provider.shutdown_and_wait(timeout))
        .await
        .unwrap_or_else(|join_err| {
            Err(anyhow::anyhow!(
                "model worker shutdown task failed: {join_err}"
            ))
        });
    let timed_out = shutdown
        .as_ref()
        .err()
        .and_then(|err| err.downcast_ref::<super::model_provider::WorkerShutdownError>())
        .is_some_and(|err| {
            matches!(
                err,
                super::model_provider::WorkerShutdownError::Timeout { .. }
            )
        });
    let shutdown = if timed_out {
        let err = shutdown
            .err()
            .unwrap_or_else(|| unreachable!("checked above"));
        Err(anyhow::anyhow!(
            "{err:#}; the model worker is still running, and a CPU build may abort with `pure virtual method called` at exit"
        ))
    } else {
        shutdown
    };
    match shutdown {
        Ok(()) => tracing::info!("model worker exited before process exit"),
        Err(ref err) => {
            tracing::warn!("model worker did not exit cleanly before process exit: {err:#}")
        }
    }
    match (served, shutdown) {
        (Ok(()), shutdown) => shutdown,
        (Err(err), _) => Err(err),
    }
}

/// Refuse a `--embeddings` / `--reranking` command line that resolved no
/// worker able to serve that mode (#1452).
///
/// b10621 restricts an existing model; mlxcel selects a dedicated worker, so
/// the flag additionally asserts that one exists. Without this check the flag
/// would parse, generation would be off, and the only route left would answer
/// 501 forever, which is the accepted-and-ignored failure epic #1431 exists to
/// remove.
pub(crate) fn check_serving_mode(
    config: &ServerConfig,
    has_embedding: bool,
    has_rerank: bool,
    has_image: bool,
    has_music: bool,
) -> Result<()> {
    use crate::server::config::EmbeddingServingMode;
    match config.embedding_serving_mode {
        EmbeddingServingMode::Any => Ok(()),
        EmbeddingServingMode::EmbeddingOnly if has_embedding => Ok(()),
        EmbeddingServingMode::RerankOnly if has_rerank => Ok(()),
        EmbeddingServingMode::ImageOnly if has_image => Ok(()),
        EmbeddingServingMode::MusicOnly if has_music => Ok(()),
        EmbeddingServingMode::EmbeddingOnly => anyhow::bail!(
            "--embeddings restricts this server to embedding requests, but no embedding \
             checkpoint was loaded: pass an embedding checkpoint to -m, or name one with \
             --embedding-model <path>. `mlxcel list` reports which architectures load as \
             embedders."
        ),
        EmbeddingServingMode::RerankOnly => anyhow::bail!(
            "--reranking restricts this server to rerank requests, but no reranker was loaded: \
             pass a sequence-classifier checkpoint or a multi-vector (late-interaction) \
             embedder to -m, or name a reranker with --reranker-model <path>. The Qwen3 and Qwen3-VL \
             generative rerankers are only reachable through --reranker-model."
        ),
        EmbeddingServingMode::ImageOnly => anyhow::bail!(
            "--image-model without -m restricts this server to image generation, but no image \
             checkpoint was loaded: pass --image-model <path> (or set MLXCEL_IMAGE_MODEL)."
        ),
        EmbeddingServingMode::MusicOnly => anyhow::bail!(
            "--music-model without -m restricts this server to music generation, but no music \
             checkpoint was loaded: pass --music-model <path> (or set MLXCEL_MUSIC_MODEL)."
        ),
    }
}

/// Where the embedding checkpoint comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EmbeddingSource {
    /// `--embedding-model <path>`: a second checkpoint next to the chat model.
    Explicit(PathBuf),
    /// `-m` itself detected as an embedding kind.
    Primary(PathBuf),
    /// No embedding model to serve.
    None,
}

/// Pick the embedding checkpoint from `--embedding-model` and the `-m`
/// detection, rejecting the combination of both.
pub(crate) fn resolve_embedding_source(
    model_path: &Path,
    embedding_model_path: Option<&Path>,
) -> Result<EmbeddingSource> {
    // An empty model path (image-only serving, #2825) names no primary
    // checkpoint, and `get_model_type` would otherwise read the working
    // directory.
    let primary_is_embedding = !model_path.as_os_str().is_empty()
        && crate::models::get_model_type(model_path)
            .is_ok_and(crate::model_metadata::is_embedding_model_type);
    match (embedding_model_path, primary_is_embedding) {
        (Some(explicit), true) => anyhow::bail!(
            "two embedding models: -m {} is an embedding checkpoint and --embedding-model {} \
             was also given. Pass a chat model to -m and the embedding checkpoint to \
             --embedding-model, or pass the embedding checkpoint to -m alone.",
            model_path.display(),
            explicit.display()
        ),
        (Some(explicit), false) => Ok(EmbeddingSource::Explicit(explicit.to_path_buf())),
        (None, true) => Ok(EmbeddingSource::Primary(model_path.to_path_buf())),
        (None, false) => Ok(EmbeddingSource::None),
    }
}

/// Served id of an explicitly named side checkpoint: its directory name.
///
/// Used by `--embedding-model`, `--reranker-model` and `--decision-model`,
/// which each get their own id next to the chat model's.
fn side_model_id_for_path(path: &Path) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| path.display().to_string())
}

/// Served id of an `--image-model` or `--music-model` checkpoint: the first
/// `--alias` entry when it is the server's only model, its directory name next
/// to a chat model (#2825).
fn generation_side_model_id(startup: &ServerStartupConfig, path: &Path) -> String {
    startup
        .embedding_serving_mode
        .sole_model_routes()
        .and_then(|_| startup.model_alias.clone())
        .unwrap_or_else(|| side_model_id_for_path(path))
}

/// Spawn the music worker for `--music-model`, if given. Like `--image-model`
/// it is an explicit side model, so a checkpoint that does not load is a
/// startup error.
fn resolve_music_provider(
    startup: &ServerStartupConfig,
    queue_depth: usize,
) -> Result<Option<Arc<dyn crate::server::music_model::MusicModelProvider>>> {
    let Some(path) = startup.music_model_path.as_deref() else {
        return Ok(None);
    };
    let model_id = generation_side_model_id(startup, path);
    tracing::info!(
        path = %path.display(),
        model_id = %model_id,
        "Loading music model for /v1/audio/music"
    );
    let timeout = match startup.music_request_timeout_secs {
        0 => crate::server::config::DEFAULT_MUSIC_REQUEST_TIMEOUT_SECS,
        seconds => seconds,
    };
    let provider = crate::server::music_model::MusicWorkerProvider::load(
        path,
        startup.music_load_options.clone(),
        model_id,
        queue_depth,
        std::time::Duration::from_secs(timeout),
    )
    .with_context(|| format!("failed to load --music-model {}", path.display()))?;
    tracing::info!(
        family = provider.family(),
        "Music model ready on /v1/audio/music"
    );
    Ok(Some(Arc::new(provider)))
}

/// Spawn the image worker for `--image-model`, if given.
///
/// The checkpoint is classified from its JSON metadata and built on the worker
/// thread. An unrecognized directory, a family this build cannot run, and a load
/// failure are all startup errors.
fn resolve_image_provider(
    startup: &ServerStartupConfig,
) -> Result<Option<Arc<dyn crate::server::image_model::ImageModelProvider>>> {
    let Some(path) = startup.image_model_path.as_deref() else {
        return Ok(None);
    };
    let model_id = generation_side_model_id(startup, path);
    tracing::info!(
        path = %path.display(),
        model_id = %model_id,
        "Loading image model for /v1/images/generations and /v1/images/edits"
    );
    let provider = crate::server::image_worker::ImageWorkerProvider::load(
        path,
        model_id,
        crate::server::image_worker::DEFAULT_IMAGE_QUEUE_DEPTH,
        std::time::Duration::from_secs(
            crate::server::image_worker::DEFAULT_IMAGE_REQUEST_TIMEOUT_SECS,
        ),
    )
    .with_context(|| format!("failed to load --image-model {}", path.display()))?;
    let info = provider.info();
    tracing::info!(
        family = info.family,
        supports_edit = info.supports_edit,
        size_multiple = info.size_multiple,
        "Image model ready on /v1/images/generations"
    );
    Ok(Some(Arc::new(provider)))
}

/// Spawn the embedding worker for the resolved source, if any.
fn resolve_embedding_provider(
    startup: &ServerStartupConfig,
    config: &ServerConfig,
    served_chat_id: &str,
) -> Result<Option<Arc<dyn crate::server::embedding_model::EmbeddingModelProvider>>> {
    let source =
        resolve_embedding_source(&startup.model_path, config.embedding_model_path.as_deref())?;
    let (path, model_id, fatal) = match source {
        EmbeddingSource::None => return Ok(None),
        EmbeddingSource::Explicit(path) => {
            let id = side_model_id_for_path(&path);
            (path, id, true)
        }
        EmbeddingSource::Primary(path) => (path, served_chat_id.to_string(), false),
    };

    let request_timeout =
        std::time::Duration::from_secs(if config.embedding_request_timeout_secs == 0 {
            crate::server::config::DEFAULT_EMBEDDING_REQUEST_TIMEOUT_SECS
        } else {
            config.embedding_request_timeout_secs
        });
    let load_options = crate::embeddings::EmbeddingLoadOptions {
        max_length: config.embedding_max_length,
    };
    tracing::info!(
        path = %path.display(),
        model_id = %model_id,
        batch_size = config.embedding_batch_size,
        "Loading embedding model for /v1/embeddings"
    );
    match crate::server::embedding_worker::EmbeddingWorkerProvider::load(
        &path,
        model_id,
        config.embedding_batch_size,
        config.embedding_queue_depth,
        request_timeout,
        load_options,
    ) {
        Ok(provider) => {
            let info = provider.info();
            tracing::info!(
                model_type = ?info.model_type,
                dim = info.dim,
                max_length = info.max_length,
                multi_vector = info.multi_vector,
                supports_images = info.supports_images,
                batch_size = info.batch_size,
                "Embedding model ready on /v1/embeddings"
            );
            Ok(Some(Arc::new(provider)))
        }
        Err(err) if fatal => Err(err.context(format!(
            "failed to load --embedding-model {}",
            path.display()
        ))),
        Err(err) => {
            tracing::error!(
                "Failed to load embedding model {}: {err:#}; /v1/embeddings will return 501",
                path.display()
            );
            Ok(None)
        }
    }
}

/// Where the reranker checkpoint comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RerankSource {
    /// `--reranker-model <path>`: a checkpoint next to the chat model.
    Explicit(PathBuf),
    /// `-m` itself detected as a sequence-classifier reranker.
    Primary(PathBuf),
    /// No reranker to serve.
    None,
}

/// Pick the reranker checkpoint from `--reranker-model` and the `-m`
/// detection.
///
/// Passing the same path to both is allowed and resolves to
/// [`RerankSource::Primary`]: the checkpoint is then loaded once, on the
/// rerank worker, which is what "when `--reranker-model` names the same path
/// as `-m`, the checkpoint is loaded once and chat stays unloaded" means. Two
/// different reranker checkpoints are a configuration error.
pub(crate) fn resolve_rerank_source(
    model_path: &Path,
    reranker_model_path: Option<&Path>,
) -> Result<RerankSource> {
    // An empty model path (image-only serving, #2825) names no primary
    // checkpoint, and `get_model_type` would otherwise read the working
    // directory.
    let primary_is_reranker = !model_path.as_os_str().is_empty()
        && crate::models::get_model_type(model_path)
            .is_ok_and(crate::model_metadata::is_reranker_model_type);
    match (reranker_model_path, primary_is_reranker) {
        // The same directory in both flags is the rerank-only shape: `-m` is
        // required, and a generative reranker is only reachable through
        // `--reranker-model`, so this is how an operator asks for a server
        // that only reranks. `ModelProvider` recognizes it too and leaves the
        // chat worker without a model.
        (Some(explicit), _) if explicit == model_path => {
            Ok(RerankSource::Primary(model_path.to_path_buf()))
        }
        (Some(explicit), true) => anyhow::bail!(
            "two rerankers: -m {} is a reranker checkpoint and --reranker-model {} was also \
             given. Pass a chat model to -m and the reranker to --reranker-model, or pass the \
             reranker to -m alone.",
            model_path.display(),
            explicit.display()
        ),
        (Some(explicit), false) => Ok(RerankSource::Explicit(explicit.to_path_buf())),
        (None, true) => Ok(RerankSource::Primary(model_path.to_path_buf())),
        (None, false) => Ok(RerankSource::None),
    }
}

/// Spawn the rerank worker for the resolved source, if any.
fn resolve_rerank_provider(
    startup: &ServerStartupConfig,
    config: &ServerConfig,
    served_chat_id: &str,
) -> Result<Option<Arc<dyn crate::server::rerank_model::RerankModelProvider>>> {
    let source = resolve_rerank_source(&startup.model_path, config.reranker_model_path.as_deref())?;
    let (path, model_id, fatal) = match source {
        RerankSource::None => return Ok(None),
        RerankSource::Explicit(path) => {
            let id = side_model_id_for_path(&path);
            (path, id, true)
        }
        RerankSource::Primary(path) => (path, served_chat_id.to_string(), false),
    };

    let request_timeout =
        std::time::Duration::from_secs(if config.embedding_request_timeout_secs == 0 {
            crate::server::config::DEFAULT_EMBEDDING_REQUEST_TIMEOUT_SECS
        } else {
            config.embedding_request_timeout_secs
        });
    let load_options = crate::rerank::RerankLoadOptions {
        batch_size: (config.rerank_batch_size > 0).then_some(config.rerank_batch_size),
        max_length: None,
    };
    tracing::info!(
        path = %path.display(),
        model_id = %model_id,
        batch_size = config.rerank_batch_size,
        "Loading reranker for /v1/rerank"
    );
    match crate::server::rerank_worker::RerankWorkerProvider::load(
        &path,
        model_id,
        config.embedding_queue_depth,
        request_timeout,
        load_options,
    ) {
        Ok(provider) => {
            let info = provider.info();
            tracing::info!(
                kind = info.kind.as_str(),
                model_type = %info.model_type,
                max_length = info.max_length,
                batch_size = info.batch_size,
                supports_images = info.supports_images,
                "Reranker ready on /v1/rerank"
            );
            Ok(Some(Arc::new(provider)))
        }
        Err(err) if fatal => Err(err.context(format!(
            "failed to load --reranker-model {}",
            path.display()
        ))),
        Err(err) => {
            tracing::error!(
                "Failed to load reranker {}: {err:#}; /v1/rerank will return 501",
                path.display()
            );
            Ok(None)
        }
    }
}

#[cfg(test)]
#[path = "startup_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "muse_glimmer_startup_guard_tests.rs"]
mod muse_glimmer_startup_guard_tests;

#[path = "sensenova_startup_guard.rs"]
mod sensenova_startup_guard;
pub(crate) use sensenova_startup_guard::validate_sensenova_loop_unsupported_startup;
