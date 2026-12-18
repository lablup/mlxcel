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

//! Edge-only server startup inputs from CLI compatibility surfaces.
//!
//! `ServerStartupConfig` is the normalized runtime-facing policy object.
//! This module keeps raw CLI concerns such as `--no-slots` overrides and
//! negative seed sentinels at the edge so server startup and request handling do
//! not need to remember llama-server compatibility rules.

use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};

use mlxcel_core::cache::{BatchKvQuantConfig, DEFAULT_KV_GROUP_SIZE, KvQuantScheme};
use mlxcel_core::lang_analyzer::LangBiasConfig;

use super::chat_template_kwargs::resolve_server_default_kwargs;
use super::thinking_budget::{
    ThinkingBudget, ThinkingBudgetError, resolve_server_default_reasoning_budget,
};
use super::{DecodeStorageBackend, ServerStartupConfig, StartupNotice};
use crate::lang_bias::LangBiasCliArgs;

/// Raw server startup input captured from CLI/front-end binaries.
///
/// These fields intentionally preserve edge-specific conventions such as
/// negative seed sentinels and `--no-*` compatibility flags. Normalize them
/// exactly once with [`ServerStartupInput::into_startup_config`].
#[derive(Debug)]
pub struct ServerStartupInput {
    pub model_path: PathBuf,
    pub adapter_path: Option<PathBuf>,
    /// Raw b10621 `--lora` value: comma-separated adapter paths (#1439).
    /// Parsed in [`Self::into_startup_config`]; `adapter_path` above stays
    /// the programmatic single-adapter channel.
    pub lora: Option<String>,
    /// Raw b10621 `--lora-scaled` value: comma-separated `FNAME:SCALE`
    /// pairs (#1439).
    pub lora_scaled: Option<String>,
    /// b10621 `--lora-init-without-apply` (#1439).
    pub lora_init_without_apply: bool,
    /// mlxcel-native `--lora-fuse` (#1439): fuse adapters into the base
    /// weights at load (the pre-runtime behavior, zero decode overhead).
    /// Runtime scale changes are then refused, as they were before the
    /// unfused path existed.
    pub lora_fuse: bool,
    /// Raw `-a/--alias` value, still in b10621's comma-separated list form.
    /// [`ServerStartupInput::into_startup_config`] splits it (issue #1434).
    pub model_alias: Option<String>,
    /// Resolved b10621 chat-template / reasoning / parsing settings
    /// (issue #1447). `Default` is b10621's own default for every one of them,
    /// so a caller that does not set this behaves exactly as before.
    pub chat_compat: crate::cli::chat_compat_args::ChatCompatResolution,
    /// Optional Chat Completions alias emitted next to `reasoning_content`.
    pub reasoning_alias_field: crate::server::ReasoningAliasField,
    pub host: String,
    pub port: u16,
    /// `--api-key` occurrences, raw. Each is split with b10621's CSV rules in
    /// [`crate::server::resolve_api_keys`]; the `LLAMA_API_KEY` value is
    /// prepended by [`env_fallback_api_keys`] because upstream applies the
    /// environment before the command line and both append (#1437).
    pub api_keys: Vec<String>,
    /// `--api-key-file` occurrences, raw, with `LLAMA_ARG_API_KEY_FILE`
    /// prepended by [`env_fallback_api_key_files`] for the same reason.
    pub api_key_files: Vec<PathBuf>,
    pub n_parallel: usize,
    /// Whether the raw `--parallel`/`-np` value used llama-server's auto
    /// sentinel (`-1`). The resolved `n_parallel` is already concrete; this
    /// source bit is needed because b10621's auto also enables `kv_unified`
    /// by default.
    pub parallel_auto: bool,
    pub ctx_size: usize,
    pub n_predict: i32,

    // HTTP transport (#1432). `timeout` is b10621's `--timeout` (the socket
    // read/write budget); `decode_timeout` is the mlxcel-native watchdog that
    // spelling used to carry.
    pub timeout: u64,
    pub timeout_was_set: bool,
    pub decode_timeout: u64,
    /// Scheduler stall threshold in seconds (zero disables).
    pub stall_timeout: u64,
    pub decode_timeout_was_set: bool,
    /// `--shutdown-timeout` / `MLXCEL_SHUTDOWN_TIMEOUT` (#3483): the HTTP
    /// drain bound after SIGTERM or SIGINT, in seconds.
    pub shutdown_timeout: u64,
    /// b10621 `--sleep-idle-seconds` (#1440): idle seconds before the server
    /// frees the model and sleeps. `-1` (and any negative) disables, which is
    /// upstream's default and its own disabled sentinel.
    pub sleep_idle_seconds: i64,
    /// Raw `--api-prefix`; validated in [`Self::into_startup_config`].
    pub api_prefix: String,
    /// `--webui` / `--ui`: serve the bundled local WebUI and typed UI API.
    pub webui_enabled: bool,
    /// `--mcp-tools` with its server set and bounds, already resolved by
    /// [`crate::server::mcp::resolve_mcp_startup`] (#1457). `None` = off.
    pub mcp: Option<crate::server::mcp::McpStartupConfig>,
    /// Raw `--sse-ping-interval`; `-1` disables the pings.
    pub sse_ping_interval: i64,
    /// Raw `--threads-http`; any value below 1 selects the automatic sizing.
    pub threads_http: i64,
    /// `--reuse-port`.
    pub reuse_port: bool,
    /// `--ssl-cert-file` / `--ssl-key-file`; paired in
    /// [`Self::into_startup_config`].
    pub ssl_cert_file: Option<PathBuf>,
    pub ssl_key_file: Option<PathBuf>,
    /// b10621 CORS flags, raw. `--cors-origins` accepts `*`, the special
    /// value `localhost`, or a literal origin string.
    pub cors_origins: String,
    /// Operator-facing lines collected before a tracing subscriber exists
    /// (#2697, #2722): an invalid or ignored environment variable reported
    /// by an `env_fallback_*` helper (for example an unparseable
    /// `LLAMA_ARG_KV_BITS`, or a CORS origin variable that a command-line
    /// flag overrode, #2664), and the INFO line those helpers raise when a
    /// command-line flag takes precedence over a variable. The binaries run
    /// those helpers before `start_server` installs logging, so a `tracing::`
    /// macro there is written to nothing. [`Self::into_startup_config`]
    /// appends its own warnings and carries the list into
    /// [`super::ServerStartupConfig::startup_notices`], which `start_server`
    /// logs at each notice's level once the subscriber exists.
    pub startup_notices: Vec<StartupNotice>,
    pub cors_methods: String,
    pub cors_headers: String,
    pub cors_credentials: bool,
    /// `--no-cors-credentials`, resolved against `cors_credentials` in
    /// [`Self::into_startup_config`] the same way `--slots` / `--no-slots` is.
    pub no_cors_credentials: bool,
    pub draft_model_path: Option<PathBuf>,
    pub draft_max: usize,
    /// explicit drafter-kind override from `--draft-kind`.
    /// `None` means "auto-detect from the drafter's `config.json`" when
    /// `draft_model_path` is supplied; otherwise the field is inert and
    /// plain decode runs.
    pub draft_kind: Option<String>,
    /// explicit draft-block-size override from
    /// `--draft-block-size`. `None` means "use the per-kind default"
    /// ([`crate::cli::speculative_args::default_block_size_for_kind`])
    /// once the kind has been resolved.
    pub draft_block_size: Option<u32>,
    /// `--prompt-lookup-max-batch` (#2255).
    pub prompt_lookup_max_batch: usize,
    pub max_batch_size: Option<usize>,
    /// `--max-queue-depth`; `None` resolves to [`default_max_queue_depth`].
    pub max_queue_depth: Option<usize>,
    /// Bound on the audio worker command queue (admission control), forwarded to
    /// the audio providers via [`super::config::ServerConfig`].
    pub audio_queue_depth: usize,
    /// Per-request reply timeout (seconds) for the audio worker, forwarded to the
    /// audio providers via [`super::config::ServerConfig`].
    pub audio_request_timeout_secs: u64,
    /// `--embedding-model`: resolved embedding checkpoint directory served on
    /// `/v1/embeddings` next to the chat model.
    pub embedding_model_path: Option<PathBuf>,
    /// `--image-model`: resolved image-generation checkpoint directory served on
    /// `/v1/images/*` next to the chat model.
    pub image_model_path: Option<PathBuf>,
    /// `--music-model`: resolved music checkpoint directory served on
    /// `/v1/audio/music`.
    pub music_model_path: Option<PathBuf>,
    /// `--music-lm-variant` and `--music-loop-depth`.
    pub music_load_options: crate::musicgen::MusicLoadOptions,
    /// `--music-request-timeout-secs`.
    pub music_request_timeout_secs: u64,
    /// `--embedding-batch-size`: texts per embedding forward pass.
    pub embedding_batch_size: usize,
    /// `--embedding-max-length`: token cap override for embedding inputs.
    pub embedding_max_length: Option<usize>,
    /// `--embedding-queue-depth`: bound on the embedding worker queue.
    pub embedding_queue_depth: usize,
    /// `--embedding-request-timeout-secs`: embedding worker reply timeout.
    pub embedding_request_timeout_secs: u64,
    /// `--reranker-model`: resolved reranker checkpoint directory served on
    /// `/v1/rerank` next to the chat model.
    pub reranker_model_path: Option<PathBuf>,
    /// `--rerank-batch-size`: query/document pairs per rerank forward pass.
    pub rerank_batch_size: usize,
    /// `--decision-model`: resolved decision checkpoint directory served on
    /// `/v1/decisions` next to the chat model.
    pub decision_model_path: Option<PathBuf>,
    /// Explicit `--prefill-chunk-size`, or `None` to use the adaptive policy.
    pub prefill_chunk_size: Option<usize>,
    /// #1011: `--prefill-grant-interval`, the decode ticks a parked chunked
    /// prefill yields before the scheduler grants it one. `None` = env override
    /// / shipped default; `Some(0)` = grant disabled (pre-#1011 starvation).
    pub prefill_grant_interval: Option<usize>,
    /// #3670: `--max-num-batched-tokens`, the per-step token budget. `None`
    /// keeps the tick alternation; validated in
    /// [`resolve_max_num_batched_tokens`].
    pub max_num_batched_tokens: Option<usize>,
    /// llama-server alias for `--prefill-chunk-size` (`--batch-size` / `-b`).
    ///
    /// When set, maps to `prefill_chunk_size`. If both are present and differ,
    /// `prefill_chunk_size` takes precedence with a warning.
    pub batch_size: Option<usize>,
    /// llama-server `--ubatch-size`. Accepted but ignored on Apple Silicon.
    pub ubatch_size: Option<usize>,
    pub enable_preemption: bool,
    pub preemption_policy: String,
    /// Disable continuous batching; force the legacy sequential worker.
    pub no_batch: bool,
    /// Maximum number of pending requests to batch together for prefill (default: 1).
    pub max_batch_prefill: usize,
    /// #715: `--max-batch-prefill-tokens` cap on the batched-prefill transient.
    /// `None` = env override / derived default; `Some(0)` = uncapped.
    pub max_batch_prefill_tokens: Option<usize>,
    /// Decode storage backend requested by the CLI. `None` means the startup
    /// layer should use `MLXCEL_SERVER_DECODE_STORAGE` or automatic selection.
    pub decode_storage_backend: Option<DecodeStorageBackend>,
    pub chat_template: Option<String>,
    pub chat_template_file: Option<PathBuf>,
    pub slots: bool,
    pub no_slots: bool,
    pub props: bool,
    pub metrics: bool,
    pub settings: bool,
    /// `--slot-save-path`: storage root for the `POST /slots/:id_slot`
    /// save/restore actions (#1440). `None` keeps them disabled, b10621's
    /// default.
    pub slot_save_path: Option<PathBuf>,
    /// `--models-dir`: b10621 router-mode model discovery root (#1438).
    pub router_models_dir: Option<PathBuf>,
    /// `--models-max` (#1438).
    pub models_max: usize,
    /// Resolved `--models-autoload` / `--no-models-autoload` (#1438).
    pub models_autoload: bool,
    /// `--models-preset` (#1438).
    pub models_preset: Option<PathBuf>,
    /// `--tags` (#1438).
    pub tags: Option<String>,
    /// `--model-store-root`: the mlxcel model-store root override (#1438's
    /// replacement for the pre-router `--models-dir` meaning). In router
    /// mode this is also the model cache `POST /models` downloads into.
    pub model_store_root: Option<PathBuf>,
    pub warmup: bool,
    pub no_warmup: bool,
    pub temperature: f32,
    pub temperature_was_set: bool,
    pub top_k: i32,
    pub top_k_was_set: bool,
    pub top_p: f32,
    pub top_p_was_set: bool,
    pub min_p: f32,
    pub min_p_was_set: bool,
    pub typical_p: f32,
    pub top_n_sigma: f32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub ignore_eos: bool,
    pub reverse_prompt: Vec<String>,
    pub samplers: Option<String>,
    pub sampler_seq: Option<String>,
    pub seed: i128,
    pub repeat_last_n: usize,
    pub repeat_penalty: f32,
    pub repeat_penalty_was_set: bool,
    pub repeat_last_n_was_set: bool,
    pub presence_penalty: f32,
    pub presence_penalty_was_set: bool,
    pub frequency_penalty: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_penalty_last_n: i32,
    pub dry_sequence_breakers: Vec<String>,
    /// b10621 `--grammar` / `--grammar-file` / `--json-schema` /
    /// `--json-schema-file` (#1485), already reduced to the one flag that
    /// appeared last on the command line by
    /// [`crate::cli::grammar_args::resolve_grammar_source`]. Read and
    /// validated in [`ServerStartupInput::into_startup_config`], so a bad
    /// grammar fails startup instead of the first constrained request.
    pub grammar_source: Option<crate::cli::grammar_args::GrammarSourceArg>,
    pub mirostat: i32,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
    pub dynatemp_range: f32,
    pub dynatemp_exponent: f32,
    pub adaptive_target: f32,
    pub adaptive_decay: f32,
    pub logit_bias: Vec<String>,
    pub verbose: bool,
    pub log_disable: bool,
    pub log_file: Option<PathBuf>,
    /// b10621 log format and verbosity state (`--log-colors`, `--log-prefix`,
    /// `--log-timestamps`, `--verbosity`), resolved by
    /// `crate::cli::logging_compat_args::LoggingCompatArgs::resolve_format`
    /// and applied in `crate::server::logging::install` (#1448).
    pub log_format: crate::server::logging::LogFormatOptions,

    // Distributed inference.
    /// Path to a TOML cluster configuration file.
    pub distributed_config: Option<PathBuf>,
    /// Role this node plays in the cluster (CLI shorthand).
    pub node_role: Option<String>,
    /// Unique identifier for this node (CLI shorthand).
    pub node_id: Option<String>,
    /// Comma-separated list of peer addresses (CLI shorthand).
    pub peers: Vec<SocketAddr>,
    /// Prefill-node peers a decode node receives handoffs from (disaggregated
    /// serving, #126).
    pub prefill_peers: Vec<SocketAddr>,
    /// Decode-node peers a prefill node hands off to (disaggregated serving,
    /// #126).
    pub decode_peers: Vec<SocketAddr>,
    /// This node's own serving-role transport bind address (disaggregated
    /// serving, #126). `Some` enables the live prefill/decode role loop on a
    /// non-hybrid node; `None` keeps the standard single-node scheduler loop.
    pub serving_bind: Option<SocketAddr>,
    /// Manual pipeline-parallel layer partition spec (e.g. "0-15,16-31").
    pub pp_layers: Option<String>,
    /// Micro-batch size for in-process pipeline execution.
    pub pp_micro_batch_size: usize,

    // Zero-config multi-machine pipeline bring-up.
    /// When set (>= 2), run the zero-config coordinator bring-up and populate
    /// `distributed_config` with a freshly emitted TOML.
    pub pp_auto: Option<u32>,
    /// When `true`, run as a pipeline-stage peer for zero-config bring-up.
    pub pp_peer: bool,
    /// Discovery mode string (parsed into `ClusterDiscoveryMode` at startup).
    pub cluster_discovery: String,
    /// Optional override for the zero-config cluster name.
    pub cluster_name: Option<String>,
    /// Static seed peers for the zero-config bring-up.
    pub cluster_peers: Vec<SocketAddr>,
    /// Optional UDP port for the discovery beacon.
    pub cluster_discovery_port: Option<u16>,
    /// Where a `--pp-peer` sends its discovery beacons in mdns mode
    /// (`--cluster-discovery-target`, default `255.255.255.255`).
    pub cluster_discovery_target: IpAddr,
    /// Control address: the coordinator's control bind address on
    /// `--pp-auto`, the stage listen address on `--pp-peer`.
    pub cluster_control_addr: Option<SocketAddr>,
    /// Optional output path for the emitted cluster TOML.
    pub cluster_config_out: Option<PathBuf>,
    /// Path to the pre-shared cluster secret file (`--cluster-secret-file`).
    pub cluster_secret_file: Option<PathBuf>,
    /// When `true`, plan the cluster and exit without starting workers.
    pub dry_run: bool,

    /// Number of tensor-parallel ranks.
    pub tp_size: usize,
    /// MoE expert sharding mode string (parsed at startup).
    pub tp_moe_mode: String,
    /// Embedding sharding mode string (parsed at startup).
    pub tp_embedding_mode: String,
    /// LM head sharding mode string (parsed at startup).
    pub tp_lm_head_mode: String,

    /// Maximum number of cached post-projection image features per loaded model.
    /// `0` disables the cache entirely.
    pub vision_cache_size: usize,
    /// Frame cap for the no-native-video-path fallback (`--video-max-frames`).
    pub video_max_frames: usize,
    /// Sampling rate for the no-native-video-path fallback (`--video-fps`).
    pub video_fps: f64,
    /// Exact frame count replacing fps sampling (`--video-num-frames`, issue
    /// #2399). `None` keeps fps sampling.
    pub video_num_frames: Option<usize>,
    /// Sampling floor applied before the frame cap (`--video-min-frames`, issue
    /// #2399). `None` keeps the built-in floor.
    pub video_min_frames: Option<usize>,
    pub max_image_payload_size: usize,
    pub max_images_per_request: usize,
    pub max_image_width: u32,
    pub max_image_height: u32,
    pub max_image_decode_alloc_bytes: u64,
    /// Per-request decoded-video budget (`--max-video-decode-bytes`, #3879).
    pub max_video_decode_bytes: u64,

    // Elastic pipeline-parallel repartitioning.
    /// Enable `--enable-elastic-pp`. Off by default.
    pub enable_elastic_pp: bool,
    /// Drain timeout seconds for elastic repartitioning.
    pub elastic_pp_drain_timeout: u64,
    /// Memory-pressure trigger fraction for elastic repartitioning.
    pub elastic_pp_pressure_fraction: f64,
    /// Cool-down seconds between memory-pressure triggers.
    pub elastic_pp_cool_down: u64,

    // Observability.
    /// Requested port for the Prometheus `/metrics` endpoint. `Some(p)`
    /// enables the endpoint; `p` is informational only in v1 because the
    /// endpoint is multiplexed onto the main HTTP port.
    pub metrics_port: Option<u16>,
    /// Chrome-tracing JSON output path for the pipeline scheduler.
    pub debug_pp_trace: Option<PathBuf>,

    /// Axis B (B8): already-resolved server-wide language-bias
    /// configuration, if the CLI provided `--lang-bias` / `--lang-bias-config`.
    ///
    /// The binary's `serve` command calls `LangBiasCliArgs::resolve()` before
    /// constructing this input. `None` here means "no language steering",
    /// which preserves the bit-exact baseline generation path. B7
    /// (`LLAMA_ARG_LANG_BIAS`) plugs into this same field by calling
    /// [`env_fallback_lang_bias`] on the raw CLI args before `resolve()`, so
    /// the env-var and CLI paths share a single normalization point.
    pub lang_bias_config: Option<LangBiasConfig>,

    /// server-wide thinking-token budget for reasoning models.
    ///
    /// Raw `i32` value preserving llama.cpp semantics:
    /// - `-1` (default) — unrestricted reasoning (bit-exact baseline).
    /// - `0` — immediate `</think>` on the first reasoning token.
    /// - `N > 0` — cap reasoning at `N` tokens.
    ///
    /// Resolved at [`ServerStartupInput::into_startup_config`] time into a
    /// typed `Option<ThinkingBudget>` on `ServerStartupConfig`. Per-request
    /// overrides on `/v1/chat/completions` and `/completion` take precedence.
    /// Canonical `LLAMA_ARG_THINK_BUDGET` and legacy
    /// `LLAMA_ARG_REASONING_BUDGET` are applied by
    /// [`env_fallback_reasoning_budget`] before this struct is constructed.
    pub reasoning_budget: i32,

    /// raw JSON string for the default chat-template kwargs.
    ///
    /// Mirrors llama.cpp's `--chat-template-kwargs` flag and the
    /// `LLAMA_ARG_CHAT_TEMPLATE_KWARGS` env var. `None` or an empty string
    /// means "no server defaults." Invalid JSON is rejected at
    /// [`ServerStartupInput::into_startup_config`] time with an
    /// `anyhow::bail!`-equivalent error propagated back to the binary entry
    /// point, so the server refuses to start on a clearly malformed flag.
    ///
    /// The env-var fallback is applied by
    /// [`env_fallback_chat_template_kwargs`] in each binary before this
    /// struct is constructed, so the precedence CLI > env is enforced
    /// consistently.
    pub chat_template_kwargs: Option<String>,

    // llama-server-compatible K/V cache type split flags.
    //
    // These hold the raw CLI strings from `--cache-type-k` / `--cache-type-v`
    // (and their env var aliases `LLAMA_ARG_CACHE_TYPE_K` /
    // `LLAMA_ARG_CACHE_TYPE_V`) before resolution into a `KVCacheMode`.
    //
    // The legacy `--kv-cache-mode` shorthand is stored separately as
    // `kv_cache_mode_legacy`. Resolution priority at
    // `into_startup_config` time:
    //
    //   1. `--cache-type-k` + `--cache-type-v` (split flags) — highest priority.
    //      A warning is emitted when both the split flags and the legacy flag
    //      are present; split flags win.
    //   2. `--kv-cache-mode` (legacy shorthand) — still honored for backward
    //      compatibility.
    //   3. Default: `KVCacheMode::Fp16`.
    //
    // `None` means "not provided by the CLI or env var for this field".
    /// Raw string from `--cache-type-k` or `LLAMA_ARG_CACHE_TYPE_K`.
    /// `None` means the flag was not provided.
    pub cache_type_k: Option<String>,
    /// Raw string from `--cache-type-v` or `LLAMA_ARG_CACHE_TYPE_V`.
    /// `None` means the flag was not provided.
    pub cache_type_v: Option<String>,
    /// Raw string from `--kv-cache-mode` (legacy shorthand).
    /// `None` means the flag was not provided (= default FP16).
    pub kv_cache_mode_legacy: Option<String>,
    /// `--mla-latent-quant` as parsed (issue #3179). `None` means the flag
    /// was not given; the value in force then comes from
    /// `MLXCEL_MLA_LATENT_QUANT`. The binary fixes the option for the process
    /// before this input is resolved (`cli::mla_latent_option`).
    pub mla_latent_quant: Option<mlxcel_core::mla::MlaLatentQuant>,

    // prompt-prefix KV cache knobs.
    // Each field stores the raw CLI/env value before normalization into
    // `PromptCacheConfig`. `None` on the `Option`-typed fields means "not
    // provided by the CLI flag"; defaults come from `PromptCacheConfig::default()`.
    /// Whether the prompt-prefix KV cache is enabled. Defaults to `true`.
    /// Also accepts `MLXCEL_PROMPT_CACHE_ENABLED`. `LLAMA_ARG_CACHE_REUSE` is
    /// validated separately as an integer tuning knob and never changes this
    /// boolean.
    pub prompt_cache_enabled: bool,

    /// Maximum byte budget for the prompt cache.
    /// `None` means "use the compiled-in default (2 GiB)".
    /// Also accepts `MLXCEL_PROMPT_CACHE_CAPACITY_BYTES`.
    pub prompt_cache_capacity_bytes: Option<usize>,

    /// Maximum number of live cache entries.
    /// `None` means "use the compiled-in default (1024)".
    /// Also accepts `MLXCEL_PROMPT_CACHE_MAX_ENTRIES`.
    pub prompt_cache_max_entries: Option<usize>,

    /// Time-to-live for a cache entry in seconds.
    /// `None` means "use the compiled-in default (3600 s)".
    /// Also accepts `MLXCEL_PROMPT_CACHE_TTL`.
    pub prompt_cache_ttl_seconds: Option<u64>,

    /// Minimum prompt-prefix length (in tokens) before an entry is eligible
    /// for caching. `None` means "use the compiled-in default (32)".
    /// Also accepts `MLXCEL_PROMPT_CACHE_MIN_PREFIX`.
    pub prompt_cache_min_prefix: Option<usize>,

    // exact-prefix snapshot store knobs. Snapshots hold whole recurrent
    // model states for SSM / linear-attention families and are budgeted
    // separately from detached KV entries, because their per-entry size
    // scales with model width rather than with prompt length. One
    // conversation's snapshot ranges from a few MiB on a small model to
    // several hundred MiB on a 30B-class one, so startup may raise the
    // compiled-in fallback from model metadata when this capacity is left
    // unset. These three knobs remain the authoritative operator override.
    /// Byte budget for the exact-prefix snapshot store.
    /// `None` means "derive a model-aware default when possible, otherwise
    /// use the compiled-in fallback (512 MiB)".
    /// Also accepts `MLXCEL_PROMPT_CACHE_SNAPSHOT_CAPACITY_BYTES`.
    pub prompt_cache_snapshot_capacity_bytes: Option<usize>,

    /// Maximum number of live snapshot entries.
    /// `None` means "use the compiled-in default (4096)".
    /// Also accepts `MLXCEL_PROMPT_CACHE_SNAPSHOT_MAX_ENTRIES`.
    pub prompt_cache_snapshot_max_entries: Option<usize>,

    /// Time-to-live for a snapshot entry in seconds.
    /// `None` means "use the compiled-in default (7200 s)".
    /// Also accepts `MLXCEL_PROMPT_CACHE_SNAPSHOT_TTL`.
    pub prompt_cache_snapshot_ttl_seconds: Option<u64>,

    // Automatic Prefix Caching (APC) knobs.
    //
    // APC layers block-granularity hash chains on top of the existing
    // prompt-prefix cache so finer-grained reuse becomes possible. The
    // raw fields here are normalised into [`super::prompt_cache::ApcConfig`]
    // by [`build_prompt_cache_config`].
    /// `--apc-enabled`: master switch for APC. The serve binaries default
    /// it to `true` (disable with `--apc-enabled=false`); this raw field just
    /// carries whatever clap resolved. Also accepts `APC_ENABLED` (parity
    /// with upstream `mlx-vlm`).
    pub apc_enabled: bool,

    /// `--apc-block-size`: tokens per APC block. `None` means "use the
    /// compiled-in default (16)". Also accepts `APC_BLOCK_SIZE`.
    pub apc_block_size: Option<usize>,

    /// `--apc-num-blocks`: optional hard cap on the number of APC block
    /// entries. `None` falls back to the heuristic derived from
    /// `prompt_cache_max_entries`. Also accepts `APC_NUM_BLOCKS`.
    pub apc_num_blocks: Option<usize>,

    /// `--apc-hash`: hash algorithm name. `None` means "use the
    /// compiled-in default (sha256)". Also accepts `APC_HASH`.
    pub apc_hash: Option<String>,

    // continuous-batching KV quantization knobs.
    //
    // These mirror the upstream `mlx-vlm` PR #1030 server CLI flags. The
    // raw fields are kept here in [`ServerStartupInput`] form so binaries
    // can wire any of: clap argument, llama-server compat env var, or
    // direct programmatic construction. They are normalised into a
    // [`mlxcel_core::cache::BatchKvQuantConfig`] inside
    // [`ServerStartupInput::into_startup_config`] so the rest of the
    // server (scheduler, model worker, regression tests) sees a single
    // resolved object.
    /// `--kv-bits` value. `0` (default) disables KV cache quantization
    /// in the continuous-batching path. Valid values for the
    /// `--kv-quant-scheme uniform` scheme are `4` and `8`; for
    /// `--kv-quant-scheme turboquant`, `4` is the only accepted value.
    pub kv_bits: i32,
    /// `--kv-group-size` value (channel-group size for the `uniform`
    /// scheme). Defaults to
    /// [`mlxcel_core::cache::DEFAULT_KV_GROUP_SIZE`] (`64`). Ignored when
    /// `--kv-quant-scheme turboquant` is in effect.
    pub kv_group_size: i32,
    /// `--kv-quant-scheme` value. `None` means "use the default scheme"
    /// ([`mlxcel_core::cache::KvQuantScheme::Uniform`]); supplying this
    /// flag without `--kv-bits` does not enable quantization on its own —
    /// `kv_bits` is the master switch.
    pub kv_quant_scheme: Option<String>,
    /// `--kv-skip-last-layer` value. Defaults to `true` (the gemma-4-31b-style last-layer skip is on by default per the acceptance criterion). Set to `false` to opt out
    /// for benchmarking.
    pub kv_skip_last_layer: bool,

    // maximum KV cache size for plain (non-sliding) caches.
    //
    // Mirrors upstream mlx-lm's `--max-kv-size` flag on `BatchGenerator`.
    // `0` (the default) preserves the legacy unbounded behaviour. Any
    // value `> 0` causes the scheduler to cap each plain `KVCache`
    // sequence's **live window** (`offset - live_start`) to that many
    // tokens — the scheduler advances `KVCache::live_start` rather than
    // decrementing `cache.offset`, so RoPE relative positions stay
    // correct after the cap engages (see [`KVCache::trim_front`] for the
    // position invariant). Sliding-window models that build their own
    // `RotatingKVCache(window)` are unaffected. Also accepts
    // `LLAMA_ARG_MAX_KV_SIZE`.
    //
    // H1 fix: values are validated by [`resolve_max_kv_size`] before
    // being lowered into the semantic `Option<usize>` that downstream
    // code consumes. Accepted range: `0` (disabled) or
    // `[MAX_KV_SIZE_MIN, i32::MAX]`.
    /// `--max-kv-size` value (`0` = disabled, the default).
    pub max_kv_size: usize,

    /// `--kv-cache-budget` directive (epic #116 #122 b3). `None` = unset
    /// (unbounded paged pool, the default). Parsed at the clap layer into a
    /// [`crate::memory_estimate::PagedBudgetDirective`] (`Bytes(n)` / `Auto`);
    /// resolved to a concrete block count on the worker thread.
    pub kv_cache_budget: Option<crate::memory_estimate::PagedBudgetDirective>,

    /// `--kv-admission-watermark` (issue #2088): fraction of the paged block
    /// budget kept free at admission while rows decode. `None` = the default.
    pub kv_admission_watermark: Option<f64>,

    /// `--gpu-memory-utilization` (issue #3664): share of device memory the
    /// CUDA server startup plan sizes against. `None` = the default.
    pub gpu_memory_utilization: Option<f64>,

    /// `--enable-vlm-prefix-cache` (#124 step c). Default off. Enables
    /// experimental VLM prompt-prefix cache sharing for multi-turn same-image
    /// conversations; forwarded verbatim to the scheduler.
    pub enable_vlm_prefix_cache: bool,

    /// `--external-prefix-*` (issue #3699). All unset leaves the external
    /// prefix KV tier off; resolved into
    /// [`crate::server::prompt_cache::PromptCacheConfig::external_prefix`].
    pub external_prefix: crate::distributed::external_prefix::config::ExternalPrefixArgs,

    /// `--allowed-origins` / `MLXCEL_ALLOWED_ORIGINS` (#244). Raw, comma-split
    /// origin strings captured at the CLI edge. Empty == unset == permissive.
    /// Validated into header values in [`Self::into_startup_config`], the
    /// fallible startup boundary, so a malformed origin fails startup with a
    /// clear message instead of being silently dropped.
    pub allowed_origins: Vec<String>,

    /// `--responses-store-max-entries` value (`0` disables
    /// the OpenAI Responses API response store entirely).
    pub responses_store_max_entries: usize,
    /// `--responses-store-max-bytes` value (`0` immediately evicts stored
    /// responses while leaving the route surface enabled).
    pub responses_store_max_bytes: usize,
    /// `--responses-store-ttl-secs` value (`0` disables TTL).
    pub responses_store_ttl_secs: u64,
    /// `--responses-background-max-jobs` value (`0` disables background
    /// mode).
    pub responses_background_max_jobs: usize,
    /// `--responses-background-ephemeral-ttl-secs` value (at least 1; clap
    /// rejects `0`).
    pub responses_background_ephemeral_ttl_secs: u64,
    /// `--responses-background-event-log-bytes` value (`0` refuses
    /// `stream: true` on background responses).
    pub responses_background_event_log_bytes: usize,
    /// `--conversation-store-max-entries` value (`0` disables
    /// the OpenAI Responses API conversation transcript store entirely).
    pub conversation_store_max_entries: usize,
    /// `--conversation-store-max-bytes` value (`0` immediately evicts
    /// transcripts while leaving the route surface enabled).
    pub conversation_store_max_bytes: usize,
    /// `--conversation-store-ttl-secs` value (`0` disables TTL).
    pub conversation_store_ttl_secs: u64,

    /// Path to a YAML weight-load surgery configuration.
    ///
    /// `None` (the default) keeps the server on the bit-exact baseline
    /// weight-load path — no surgery crate work, no observable
    /// difference in generated tokens. `Some(path)` installs the
    /// parsed [`mlxcel_surgery::SurgeryPipeline`] as the process-wide
    /// active pipeline via [`crate::surgery::set_active_pipeline`]
    /// before the model worker thread is spawned, so every subsequent
    /// load picks it up through the consolidated loaders'
    /// active-pipeline fallback (see `crate::models::load_text_weights`
    /// and `crate::loading::vlm::load_vlm_weights_common`).
    ///
    /// Path existence and YAML validity are checked at startup time
    /// inside [`crate::server::startup::start_server`]; malformed
    /// configurations cause the server to refuse to start with a clear
    /// error before any model load begins.
    #[cfg(feature = "surgery")]
    pub surgery_config_path: Option<PathBuf>,

    /// `--max-denoising-steps` (issue #217 phase 3). Diffusion models only.
    pub max_denoising_steps: Option<usize>,
    /// Number of denoising steps between streamed diffusion progress updates.
    pub diffusing_interval: usize,
    /// `--diffusion-sampler` (issue #217 phase 3). Diffusion models only.
    pub diffusion_sampler: String,
    /// `--diffusion-threshold` (issue #217 phase 3). Diffusion models only;
    /// `None` when the flag was not given.
    pub diffusion_threshold: Option<f32>,
    /// `--generation-mode` (#3792). Nemotron-Labs-Diffusion only.
    pub nld_generation_mode: Option<String>,
    /// The Nemotron-Labs-Diffusion block-diffusion sampler flags (#3792).
    pub nld_diffusion: crate::server::nld_serve::NldServeOptions,
    /// llama-server b10621 prompt-cache and continuous-batching flags,
    /// straight off the shared clap group. Folded into `prompt_cache_enabled`,
    /// `prompt_cache_capacity_bytes` and `max_batch_size` by
    /// [`ServerStartupInput::into_startup_config`], which is also where an
    /// unserveable `--cache-reuse` is refused.
    pub cache_compat: crate::cli::cache_args::CacheCompatArgs,
    /// llama-server b10621 context-retention flags (`--context-shift`,
    /// `--keep`, `--swa-full`), straight off the shared clap group (#1472,
    /// #3257). Resolved by [`ServerStartupInput::into_startup_config`].
    pub context_compat: crate::cli::context_args::ContextCompatArgs,
    /// llama-server b10621 slot-state, unified-KV and context-checkpoint flags
    /// (`--cache-idle-slots`, `--slot-prompt-similarity`, `--kv-unified`,
    /// `--ctx-checkpoints`, `--checkpoint-min-step`), straight off the shared
    /// clap group. `--kv-unified` participates in startup context resolution;
    /// the remaining slot/checkpoint flags keep the #1473 diagnostic path where
    /// inert values are accepted and behavior requests are refused by
    /// [`ServerStartupInput::into_startup_config`].
    pub slot_compat: crate::cli::slot_args::SlotCompatArgs,
    /// llama-server b10621 RoPE / YaRN runtime overrides, straight off the
    /// shared clap group. Resolved (and refused, when unserveable) by
    /// [`ServerStartupInput::into_startup_config`] so both server binaries
    /// reject the same command lines with the same message.
    pub rope: crate::cli::rope_args::RopeOverrideArgs,
    /// llama-server b10621 fill-in-the-middle flags, straight off the shared
    /// clap group. `--spm-infill` selects the Suffix/Prefix/Middle ordering
    /// `POST /infill` assembles its prompt in (#1442).
    pub infill: crate::cli::infill_args::InfillArgs,
    /// llama-server b10621 embedding and reranking mode flags, straight off the
    /// shared clap group. Resolved (and refused, when unserveable) by
    /// [`ServerStartupInput::into_startup_config`] (#1452).
    pub embedding_compat: crate::cli::embedding_compat_args::EmbeddingCompatArgs,
}

/// Which serving restriction the resolved mode flags select.
fn embedding_serving_mode(
    resolved: &crate::cli::embedding_compat_args::EmbeddingCompatResolution,
) -> crate::server::config::EmbeddingServingMode {
    use crate::server::config::EmbeddingServingMode;
    if resolved.rerank_only {
        EmbeddingServingMode::RerankOnly
    } else if resolved.embedding_only {
        EmbeddingServingMode::EmbeddingOnly
    } else {
        EmbeddingServingMode::Any
    }
}

impl ServerStartupInput {
    /// Normalize edge-only CLI conventions into runtime startup policy.
    ///
    /// Returns an error when any edge input has a malformed shape that we
    /// cannot reasonably paper over at runtime. Today the only hard-fail
    /// input is `--chat-template-kwargs` because a malformed
    /// JSON object cannot be silently "ignored" without degrading into a
    /// confusing state where the operator thinks they configured kwargs but
    /// didn't.
    pub fn into_startup_config(mut self) -> anyhow::Result<ServerStartupConfig> {
        // Every warning raised while resolving the input is collected here
        // rather than logged: this runs before `initialize_server_logging`
        // installs a tracing subscriber, so a `tracing::warn!` would be
        // written to nothing. `start_server` logs the list once logging
        // exists (#1350, #2664, #2697).
        let mut startup_notices = std::mem::take(&mut self.startup_notices);
        // b10621 multi-adapter LoRA surface (#1439): parse `--lora` /
        // `--lora-scaled` / `--lora-init-without-apply` into an ordered
        // specification, validate every adapter directory up front, and
        // reduce the trivial single-adapter case onto the pre-#1439
        // `adapter_path` channel so that path stays byte-identical.
        let parsed_lora = crate::lora::multi::parse_lora_flags(
            self.lora.as_deref(),
            self.lora_scaled.as_deref(),
            self.lora_init_without_apply,
        )?;
        crate::lora::multi::validate_adapter_paths(&parsed_lora)?;
        // The tensor-parallel and pipeline loaders shard or partition the
        // base weights, which the unfused runtime terms do not follow yet;
        // adapters there stay on the fused single-adapter channel.
        let parallel_load = self.tp_size > 1 || self.pp_layers.is_some() || self.pp_auto.is_some();
        // b10621 keeps adapters as runtime-swappable layers, so the unfused
        // runtime path is the default whenever the b10621 spellings are used
        // (#1439). `--lora-fuse` opts back into fusing at load (zero decode
        // overhead, runtime scale changes refused), and the parallel loaders
        // imply it.
        let runtime_lora_mode = !parsed_lora.is_empty()
            && self.adapter_path.is_none()
            && !self.lora_fuse
            && !parallel_load;
        // The trivial single-adapter fused case still loads through the
        // pre-#1439 `adapter_path` channel, so that load stays byte-identical
        // and stays available to the tensor-parallel and legacy sequential
        // workers, which have no spec-list entry point.
        let legacy_single = if runtime_lora_mode || self.adapter_path.is_some() {
            None
        } else {
            crate::lora::multi::is_legacy_single(&parsed_lora).map(Path::to_path_buf)
        };
        let (adapter_path, lora_adapters) = if self.adapter_path.is_some() {
            // Programmatic callers that set adapter_path directly keep it.
            (self.adapter_path.clone(), Vec::new())
        } else {
            // `lora_adapters` is the specification the inventory route and
            // the per-request `lora` field are resolved against, so it holds
            // every operator-named adapter whichever channel loads it. A
            // legacy single adapter used to leave it empty, which made
            // `GET /lora-adapters` report `[]` for a server started with
            // `--lora <path>`.
            (legacy_single.clone(), parsed_lora)
        };
        // Multi-adapter fusion runs on the standard MLX load path only; the
        // tensor-parallel and pipeline loaders take the single-adapter
        // channel. Refusing here beats fusing nothing silently.
        if legacy_single.is_none() && !lora_adapters.is_empty() && parallel_load {
            anyhow::bail!(
                "--lora-scaled / multiple --lora adapters are not supported together with \
                 tensor or pipeline parallelism yet; use a single unscaled --lora adapter"
            );
        }
        let lora_runtime = if runtime_lora_mode {
            Some(std::sync::Arc::new(
                crate::lora::RuntimeLoraSet::from_specs(&lora_adapters)?,
            ))
        } else {
            None
        };

        // Migration guard for the #1438 semantic change: `--models-dir` used
        // to be the mlxcel model-store root and now selects b10621 router
        // mode. Combining it with a model argument is exactly the old store
        // root use, and honouring either meaning silently would change
        // behavior under an operator's feet, so it fails with the map to the
        // new spelling instead.
        if self.router_models_dir.is_some() && !self.model_path.as_os_str().is_empty() {
            anyhow::bail!(
                "--models-dir now selects llama-server b10621 router-mode model discovery and cannot \
                 be combined with a model argument. To set the mlxcel model-store root (its old \
                 meaning), use --model-store-root <PATH> or the MLXCEL_MODELS_DIR environment \
                 variable; to start the router, drop the model argument"
            );
        }
        // Resolved before anything else so an unserveable rotation request
        // fails the command line rather than the first token. The two failure
        // modes are a YaRN request (no arm on the shared RoPE path) and a
        // self-contradictory RoPE request; both are startup errors by epic
        // #1431's rule that a value-bearing option is never silently ignored.
        let rope_override = self
            .rope
            .resolve()
            .map_err(|message| anyhow::anyhow!("{message}"))?;
        // b10621's embedding and reranking mode flags. Resolved here so a
        // `--pooling none` mlxcel cannot serve, or an out-of-domain
        // `--embd-normalize`, fails the command line rather than the first
        // request (#1452).
        let embedding_compat = self
            .embedding_compat
            .resolve()
            .map_err(|message| anyhow::anyhow!(message))?;

        // `--image-model` or `--music-model` with no model source is served alone
        // (#2825, #3942). The binaries leave `model_path` empty in that mode, so its
        // emptiness is the model-source signal here; a router selector and the
        // embedding/reranking modes are refused because either would leave the
        // side worker unreachable behind another surface.
        let sole_model = crate::server::model_source::resolve_sole_model_mode(
            self.image_model_path.is_some(),
            self.music_model_path.is_some(),
            !self.model_path.as_os_str().is_empty(),
            &[
                ("--models-dir", self.router_models_dir.is_some()),
                ("--models-preset", self.models_preset.is_some()),
                ("--webui", self.webui_enabled),
                ("--embedding-model", self.embedding_model_path.is_some()),
                ("--reranker-model", self.reranker_model_path.is_some()),
                ("--decision-model", self.decision_model_path.is_some()),
                ("--reranking", embedding_compat.rerank_only),
                (
                    "--embeddings",
                    embedding_compat.embedding_only && !embedding_compat.rerank_only,
                ),
            ],
        )?;

        // b10621's prompt-cache and batching spellings, folded onto mlxcel's
        // own settings below. Resolved here for the same reason: a
        // `--cache-reuse` mlxcel cannot serve must fail the command line, not
        // the first request that would have reused a chunk.
        let cache_compat = self
            .cache_compat
            .resolve()
            .map_err(|message| anyhow::anyhow!("{message}"))?;
        // b10621's context-retention spellings (#1472, #3257).
        let context_compat = self
            .context_compat
            .resolve()
            .map_err(|message| anyhow::anyhow!("{message}"))?;
        // b10621's slot-state and checkpoint spellings (#1473). Resolved here
        // so a request for per-slot prompt retention or slot-similarity
        // selection, or an invalid checkpoint count or spacing, fails the
        // command line on both binaries with one message. The checkpoint
        // flags ride the prompt-cache config to startup (#3255).
        let ctx_checkpoint_flags = self
            .slot_compat
            .resolve()
            .map_err(|message| anyhow::anyhow!("{message}"))?;
        // `--no-cache-prompt` and mlxcel's `--no-prompt-cache` are two
        // spellings of one intent, so either disables. `--cache-prompt` cannot
        // re-enable over an explicit mlxcel disable: both directions of "off"
        // are explicit operator statements and the safe reading of a
        // contradiction is the one that caches nothing.
        let prompt_cache_enabled = match cache_compat.prompt_cache_enabled {
            Some(false) => false,
            _ => self.prompt_cache_enabled,
        };
        // `--cache-ram` states the same budget as
        // `--prompt-cache-capacity-bytes`, in MiB. mlxcel's own flag wins when
        // both are given, matching how `--prefill-chunk-size` wins over
        // `--batch-size`: the native spelling is the more specific request.
        let prompt_cache_capacity_bytes = self
            .prompt_cache_capacity_bytes
            .or(cache_compat.capacity_bytes);
        if self.prompt_cache_capacity_bytes.is_some() && cache_compat.capacity_bytes.is_some() {
            startup_notices.push(StartupNotice::warn(
                "--cache-ram and --prompt-cache-capacity-bytes both provided; \
                 --prompt-cache-capacity-bytes takes precedence"
                    .to_string(),
            ));
        }
        // `--no-cont-batching` pins the decode width to one sequence. It is
        // deliberately NOT mlxcel's `--no-batch`, which swaps the scheduler for
        // a sequential worker and takes the prompt cache and speculative
        // decoding out with it; upstream's `-nocb` keeps the slots and stops
        // them interleaving, which is what `--max-batch-size 1` means here.
        let max_batch_size = if cache_compat.single_sequence_decode {
            Some(1)
        } else {
            self.max_batch_size
        };
        let kv_unified = self
            .slot_compat
            .resolve_kv_unified(self.parallel_auto, self.max_batch_size.is_some());
        // Only auto parallelism can consume an explicitly promoted measurement.
        // Resolve unified KV first so this changes neither CLI intent nor context.
        if self.parallel_auto
            && max_batch_size.is_none()
            && !self.no_batch
            && !parallel_load
            && self.draft_model_path.is_none()
            && let Some(result) =
                super::rocm_slots::profile_slots(&self.model_path, self.ctx_size, kv_unified)
        {
            match result {
                Ok(slots) => {
                    self.n_parallel = slots;
                    startup_notices.push(StartupNotice::info(format!(
                        "ROCm tuning profile selected {slots} automatic slots"
                    )));
                }
                Err(reason) => startup_notices.push(StartupNotice::warn(format!(
                    "ROCm automatic slots unchanged ({reason})"
                ))),
            }
        }
        let resolution =
            resolve_prefill_chunk_size(self.prefill_chunk_size, self.batch_size, self.ubatch_size);
        // #3670: refuse a budget that can never be right, and say that the
        // grant interval stops applying once a budget is set.
        let max_num_batched_tokens = resolve_max_num_batched_tokens(
            self.max_num_batched_tokens,
            self.ctx_size,
            max_batch_size.unwrap_or(self.n_parallel).max(1),
        )
        .map_err(|e| anyhow::anyhow!("--max-num-batched-tokens: {e}"))?;
        if max_num_batched_tokens.is_some()
            && (self.prefill_grant_interval.is_some()
                || std::env::var_os(crate::server::batch::PREFILL_GRANT_INTERVAL_ENV).is_some())
        {
            startup_notices.push(StartupNotice::warn(
                "warning: --prefill-grant-interval (or MLXCEL_PREFILL_GRANT_INTERVAL) is ignored \
                 while --max-num-batched-tokens is set: every budgeted step advances the parked \
                 prefill, so there is no grant to space out"
                    .to_string(),
            ));
        }
        if let Some(n) = max_num_batched_tokens {
            if self.no_batch {
                startup_notices.push(StartupNotice::warn(
                    "warning: --max-num-batched-tokens is ignored with --no-batch: there is no batch scheduler to budget"
                        .to_string(),
                ));
            }
            let parallel = max_batch_size.unwrap_or(self.n_parallel).max(1);
            if n < parallel {
                startup_notices.push(StartupNotice::warn(format!(
                    "warning: --max-num-batched-tokens {n} is below --parallel {parallel}: a step \
                     with more decoding rows than the budget runs decode only and admits nothing \
                     until rows finish"
                )));
            }
            if std::env::var("MLXCEL_MIXED_STEP").is_ok_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            }) {
                startup_notices.push(StartupNotice::warn(
                    "warning: MLXCEL_MIXED_STEP is ignored while --max-num-batched-tokens is set: \
                     every budgeted step already mixes decode and prefill"
                        .to_string(),
                ));
            }
        }
        let prefill_chunk_policy =
            mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(resolution.explicit);
        // resolve the server-wide thinking budget once, up-front.
        // Invalid values are logged and treated as unbounded so the server
        // still starts (per-request errors are surfaced as 400s at the route).
        let reasoning_budget = match ThinkingBudget::from_raw_i32(self.reasoning_budget) {
            Ok(budget) => budget,
            Err(ThinkingBudgetError::InvalidNegative(v)) => {
                startup_notices.push(StartupNotice::warn(format!(
                    "--reasoning-budget {v} is invalid (must be >= -1); ignoring (treating as unbounded)"
                )));
                None
            }
            Err(err) => {
                startup_notices.push(StartupNotice::warn(format!(
                    "--reasoning-budget validation error: {err}; treating as unbounded"
                )));
                None
            }
        };
        // resolve the server-wide chat-template kwargs. Invalid
        // JSON is a hard failure (see doc comment above) — return early with
        // a clear error that the binary will surface as an exit code.
        let chat_template_kwargs =
            resolve_server_default_kwargs(self.chat_template_kwargs.as_deref())
                .map_err(|e| anyhow::anyhow!("--chat-template-kwargs: {e}"))?;
        // b10621 implements `--reasoning`, `--reasoning-effort` and
        // `--reasoning-preserve` by writing `enable_thinking`,
        // `reasoning_effort` and `preserve_reasoning` into the same
        // `default_template_kwargs` map `--chat-template-kwargs` fills, so
        // they are layered onto it here rather than carried separately.
        // Upstream applies whichever handler ran last and explicitly
        // deprecates setting `enable_thinking` through the kwargs, so the
        // dedicated flags win and a collision is logged instead of being
        // silently resolved.
        let chat_template_kwargs = apply_reasoning_template_kwargs(
            chat_template_kwargs,
            &self.chat_compat.template_kwargs,
            &mut startup_notices,
        );
        // build PromptCacheConfig from raw CLI/env-resolved values.
        // Any field left at `None` picks up the compiled-in default.
        // layer APC config on top.
        let prompt_cache = build_prompt_cache_config(
            prompt_cache_enabled,
            prompt_cache_capacity_bytes,
            self.prompt_cache_max_entries,
            self.prompt_cache_ttl_seconds,
            self.prompt_cache_min_prefix,
            self.apc_enabled,
            self.apc_block_size,
            self.apc_num_blocks,
            self.apc_hash.as_deref(),
            self.prompt_cache_snapshot_capacity_bytes,
            self.prompt_cache_snapshot_max_entries,
            self.prompt_cache_snapshot_ttl_seconds,
        )
        .map_err(|e| anyhow::anyhow!("--apc-hash: {e}"))?;
        let mut prompt_cache = prompt_cache;
        prompt_cache.ctx_checkpoint_flags = ctx_checkpoint_flags;
        prompt_cache.external_prefix =
            resolve_external_prefix(&self.external_prefix, prompt_cache_enabled)?;

        // Resolve the effective KV cache mode from split flags,
        // legacy shorthand, or the default (FP16).
        let kv_cache_mode = resolve_kv_cache_mode(
            self.cache_type_k.as_deref(),
            self.cache_type_v.as_deref(),
            self.kv_cache_mode_legacy.as_deref(),
        )
        .map_err(|e| anyhow::anyhow!("KV cache mode error: {e}"))?;
        // FP8 E4M3 paged pool storage (issue #3666): an explicit `fp8` needs
        // CUDA sm_89+, and with no KV flag a checkpoint that declares an FP8
        // KV cache (`kv_cache_quant_algo: FP8`) selects it on such a device.
        // Resolved here, after the environment defaults, so the device probe
        // never runs before MLX's startup configuration.
        let kv_flags_given = self.cache_type_k.is_some()
            || self.cache_type_v.is_some()
            || self.kv_cache_mode_legacy.is_some()
            || self.kv_bits != 0;
        let checkpoint_fp8 =
            !kv_flags_given && crate::cli::kv_fp8::checkpoint_declares_fp8_kv(&self.model_path);
        let (kv_cache_mode, fp8_line) = if kv_cache_mode == mlxcel_core::cache::KVCacheMode::Fp8E4m3
            || checkpoint_fp8
        {
            crate::cli::kv_fp8::resolve_server_fp8_kv(
                kv_cache_mode,
                kv_flags_given,
                checkpoint_fp8,
                crate::cli::kv_fp8::fp8_kv_support(mlxcel_core::hardware::cuda_compute_capability()),
            )
            .map_err(|e| anyhow::anyhow!("KV cache mode error: {e}"))?
        } else {
            (kv_cache_mode, None)
        };
        startup_notices.extend(fp8_line.map(StartupNotice::info));
        startup_notices.extend(
            crate::cli::turbo_args::kv_cache_mode_precedence_notice(
                self.cache_type_k.as_deref(),
                self.cache_type_v.as_deref(),
                self.kv_cache_mode_legacy.as_deref(),
            )
            .map(StartupNotice::warn),
        );

        // resolve the batch KV quantization config from the
        // new `--kv-bits` / `--kv-group-size` / `--kv-quant-scheme` /
        // `--kv-skip-last-layer` flags. When `kv_bits == 0` this falls
        // through to the disabled default which is bit-exact equivalent
        // to the legacy `kv_cache_mode`-only path.
        let mut batch_kv_quant = resolve_batch_kv_quant_config(
            self.kv_bits,
            self.kv_group_size,
            self.kv_quant_scheme.as_deref(),
            self.kv_skip_last_layer,
        )
        .map_err(|e| anyhow::anyhow!("batch KV cache quant error: {e}"))?;
        // #3666: `--kv-bits` builds its own int8/Turbo cache layout, which the
        // fp8 pool cannot back, so the two would leave the plan halved over an
        // unquantized-to-fp8 layout. Refuse the combination outright.
        crate::cli::kv_fp8::reject_fp8_with_batch_kv_quant(
            kv_cache_mode,
            batch_kv_quant.is_enabled(),
        )
        .map_err(|e| anyhow::anyhow!("KV cache mode error: {e}"))?;

        // issue #1350: substitute the KV cache mode this model family can
        // really run. Done here, at the single fallible startup boundary, so
        // `ServerStartupConfig::kv_cache_mode` is already the effective mode by
        // the time the scheduler, the paged layout and `/props` read it, and
        // the server cannot log one mode while allocating another.
        //
        // `--kv-bits` is a second, independent route to a quantized cache
        // (`BatchKvQuantConfig::base_mode` maps `--kv-quant-scheme turboquant`
        // to Turbo4Asym and `--kv-bits 8` to Int8, and the scheduler prefers
        // that table over `kv_cache_mode`), so a family that cannot hold a
        // quantized cache has to be taken off both. On an absorbing DeepSeek
        // V2 `--kv-bits 8` is held: its Int8 caches store the MLA latent
        // quantized (issue #3155), while `--kv-quant-scheme turboquant` is
        // still taken off there.
        //
        // `--mla-latent-quant` (issue #3179) is resolved in the same call: the
        // process-wide option, which the binary fixed from this flag or its
        // environment variable, decides the mode of a model that holds an MLA
        // latent. A flag value that is not the one in force means the binary
        // skipped that step, and the caches would not follow the flag.
        let mla_latent_quant = mlxcel_core::mla::mla_latent_quant();
        if let Some(flag) = self.mla_latent_quant
            && flag != mla_latent_quant
        {
            anyhow::bail!(
                "--mla-latent-quant {flag} was not applied at process start (the value in \
                 force is {mla_latent_quant}); call cli::mla_latent_option::init_mla_latent_quant \
                 before resolving the server configuration"
            );
        }
        // The lines an explicit value prints are phrased against the mode the
        // operator's flags select, which is the `--kv-bits` table's when it is
        // on.
        let latent_notice_mode = if batch_kv_quant.is_enabled() {
            batch_kv_quant.base_mode()
        } else {
            kv_cache_mode
        };
        startup_notices.extend(
            crate::cli::mla_latent_option::mla_latent_option_notices(
                latent_notice_mode,
                &self.model_path,
            )
            .into_iter()
            .map(StartupNotice::warn),
        );
        let (kv_cache_mode, kv_mode_warning) =
            crate::cli::turbo_args::resolve_effective_kv_cache_mode(
                kv_cache_mode,
                &self.model_path,
            );
        startup_notices.extend(kv_mode_warning.map(StartupNotice::warn));
        // The resolver's own warning is deliberately discarded inside the
        // helper. It is phrased for `--kv-cache-mode`, so an operator who passed
        // `--kv-bits 4 --kv-quant-scheme turboquant` would be told that
        // `--kv-cache-mode fp16+turbo4` was refused: a flag they never
        // passed, on a line nearly identical to the one below. The line
        // below names the flag that was actually set.
        if let Some(requested_batch_mode) =
            disable_batch_kv_quant_for_family(&mut batch_kv_quant, &self.model_path)
        {
            if crate::cli::mla_latent_option::option_decides_model(&self.model_path) {
                // Not a refusal: every KV cache of this model is an MLA latent
                // cache, and the explicit option has already set their storage
                // through `kv_cache_mode`.
                startup_notices.push(StartupNotice::info(format!(
                    "--kv-bits {} is not applied to this model: --mla-latent-quant \
                     {mla_latent_quant} decides its MLA latent caches, which are all of its KV \
                     caches (including the last layer)",
                    self.kv_bits
                )));
            } else {
                startup_notices.push(StartupNotice::warn(format!(
                    "warning: disabling batched KV quantization (--kv-bits {}) for this model \
                 family; it selects a {requested_batch_mode} KV cache, which this family \
                 cannot hold. Serving its KV caches at fp16",
                    self.kv_bits
                )));
            }
        }
        // An absorbed MLA latent is grouped in 64s only (issue #3155). A
        // different `--kv-group-size` would be ignored by the latent codec, so
        // it is refused here rather than accepted and not applied.
        if batch_kv_quant.is_enabled()
            && batch_kv_quant.group_size
                != mlxcel_core::cache::latent_quant::LATENT_QUANT_GROUP_SIZE
            && crate::cli::turbo_args::model_stores_quantized_latent(
                batch_kv_quant.base_mode(),
                &self.model_path,
            )
        {
            anyhow::bail!(
                "--kv-group-size {} is not supported for this model: --kv-bits {} stores its \
                 absorbed MLA latent in affine groups of {}. Drop --kv-group-size or set it to {}",
                batch_kv_quant.group_size,
                batch_kv_quant.bits,
                mlxcel_core::cache::latent_quant::LATENT_QUANT_GROUP_SIZE,
                mlxcel_core::cache::latent_quant::LATENT_QUANT_GROUP_SIZE,
            );
        }

        // H1: validate `--max-kv-size` bounds before we lower
        // the raw `usize` into the semantic `Option<usize>` downstream.
        //
        // The scheduler casts this value to `i32` when computing
        // `cache.offset - max_kv_size as i32` (per-layer trim arithmetic),
        // and the underlying MLX FFI uses `i32` shapes for every cache
        // slice. A value that does not round-trip through `i32` would
        // silently overflow into a negative slice bound and corrupt the
        // KV cache on every decode step.
        let resolved_max_kv_size = resolve_max_kv_size(self.max_kv_size)
            .map_err(|e| anyhow::anyhow!("--max-kv-size: {e}"))?;

        // (#244) Validate the CORS allow-list at the fallible startup boundary
        // so a malformed origin fails fast with a clear message. An empty list
        // (the flag/env unset) leaves the b10621 `--cors-origins` rule in
        // force; a non-empty validated list selects the mlxcel-native
        // allow-list policy instead. The CLI makes the two mutually exclusive,
        // so exactly one origin rule is ever active.
        let cors_allow_list = {
            let parsed = super::cors::parse_allowed_origins(&self.allowed_origins)?;
            if parsed.is_empty() {
                None
            } else {
                Some(parsed)
            }
        };
        let cors_policy = super::CorsPolicy::resolve(
            &self.cors_origins,
            &self.cors_methods,
            &self.cors_headers,
            resolve_compat_toggle(self.cors_credentials, self.no_cors_credentials),
            cors_allow_list,
        )?;

        // (#1432) HTTP transport resolution. Every one of these is a startup
        // failure rather than a silently ignored value.
        let api_prefix = super::transport::resolve_api_prefix(&self.api_prefix)?;
        let sse_ping_interval =
            super::transport::resolve_sse_ping_interval(self.sse_ping_interval)?;
        let threads_http =
            super::transport::resolve_http_threads(self.threads_http, self.n_parallel);
        let tls = super::tls::resolve_tls_paths(self.ssl_cert_file, self.ssl_key_file)?;
        if let Some(warning) = super::transport::timeout_migration_warning(
            self.timeout_was_set,
            self.decode_timeout_was_set,
        ) {
            startup_notices.push(StartupNotice::warn(warning));
        }
        if !api_prefix.is_empty() && !(self.api_keys.is_empty() && self.api_key_files.is_empty()) {
            startup_notices.push(StartupNotice::warn(format!(
                "--api-prefix {api_prefix} is set together with an API key. llama-server b10621 \
                 compares its public-endpoint list against the unprefixed paths, so \
                 {api_prefix}/health and {api_prefix}/v1/health require authentication while \
                 /health does not. mlxcel matches that behavior"
            )));
        }

        // `-a/--alias` is a comma-separated list in b10621; mlxcel serves the
        // first entry and carries the rest for the `/v1/models` aliases array
        // (#1438). Splitting here rather than at each binary keeps both entry
        // points on one rule, and stops `--alias a,b` from serving a model
        // literally named "a,b" (issue #1434).
        let model_aliases = self
            .model_alias
            .as_deref()
            .map(crate::server::model_source::parse_model_aliases)
            .unwrap_or_default();

        // External prefix tier (issue #3699): refuse here, as a command-line
        // error, every unsupported combination that is known before the
        // model loads. The model-family check runs in the worker after load.
        if let Some(config) = &prompt_cache.external_prefix {
            let flag = config.directory_flag();
            anyhow::ensure!(
                kv_cache_mode == mlxcel_core::cache::KVCacheMode::Fp16
                    && !batch_kv_quant.is_enabled(),
                "{flag} requires the FP16 KV cache mode; remove the KV cache \
                 quantization flags (resolved mode: {kv_cache_mode})"
            );
            anyhow::ensure!(
                self.decode_storage_backend != Some(DecodeStorageBackend::Dense),
                "{flag} requires the paged decode storage backend; remove \
                 --decode-storage-backend dense"
            );
        }
        Ok(ServerStartupConfig {
            reasoning_format: self.chat_compat.reasoning_format,
            reasoning_alias_field: self.reasoning_alias_field,
            skip_chat_parsing: self.chat_compat.skip_chat_parsing,
            no_prefill_assistant: self.chat_compat.no_prefill_assistant,
            reasoning_budget_message: self.chat_compat.reasoning_budget_message.clone(),
            model_path: self.model_path,
            adapter_path,
            lora_adapters,
            model_alias: model_aliases.first().cloned(),
            model_aliases,
            host: self.host,
            port: self.port,
            api_keys: self.api_keys,
            api_key_files: self.api_key_files,
            n_parallel: self.n_parallel,
            kv_unified,
            ctx_size: self.ctx_size,
            n_predict: self.n_predict,
            http_timeout: self.timeout,
            shutdown_timeout: self.shutdown_timeout,
            decode_timeout: self.decode_timeout,
            stall_timeout: self.stall_timeout,
            sleep_idle_seconds: self.sleep_idle_seconds,
            api_prefix,
            webui_enabled: self.webui_enabled,
            mcp: self.mcp,
            #[cfg(feature = "webui")]
            webui_terminal_secret: None,
            #[cfg(feature = "webui")]
            webui_security_policy: None,
            sse_ping_interval,
            threads_http,
            reuse_port: self.reuse_port,
            tls,
            draft_model_path: self.draft_model_path,
            draft_max: self.draft_max,
            // forward the new speculative-decoding selector
            // flags through the normalization step verbatim. Parsing the
            // raw `draft_kind` string into a `DrafterKind` and resolving
            // it against the drafter's `config.json` happens later, at
            // the dispatch site, because that is the only place that
            // owns both the drafter path AND the resolved kind.
            draft_kind: self.draft_kind,
            draft_block_size: self.draft_block_size,
            prompt_lookup_max_batch: self.prompt_lookup_max_batch,
            max_batch_size,
            max_queue_depth: self.max_queue_depth.unwrap_or_else(|| {
                default_max_queue_depth(max_batch_size.unwrap_or(self.n_parallel))
            }),
            audio_queue_depth: self.audio_queue_depth,
            audio_request_timeout_secs: self.audio_request_timeout_secs,
            embedding_model_path: self.embedding_model_path,
            image_model_path: self.image_model_path,
            music_model_path: self.music_model_path,
            music_load_options: self.music_load_options,
            music_request_timeout_secs: self.music_request_timeout_secs,
            embedding_batch_size: self.embedding_batch_size,
            embedding_max_length: self.embedding_max_length,
            embedding_queue_depth: self.embedding_queue_depth,
            embedding_request_timeout_secs: self.embedding_request_timeout_secs,
            reranker_model_path: self.reranker_model_path,
            rerank_batch_size: self.rerank_batch_size,
            decision_model_path: self.decision_model_path,
            prefill_chunk_size: prefill_chunk_policy.alone,
            prefill_chunk_size_contended: prefill_chunk_policy.contended,
            prefill_grant_interval: self.prefill_grant_interval,
            max_num_batched_tokens,
            batch_size_conflict: resolution.batch_size_conflict,
            ubatch_size_provided: resolution.ubatch_size_provided,
            enable_preemption: self.enable_preemption,
            preemption_policy: self.preemption_policy,
            no_batch: self.no_batch,
            max_batch_prefill: self.max_batch_prefill,
            max_batch_prefill_tokens: self.max_batch_prefill_tokens,
            decode_storage_backend: self.decode_storage_backend,
            chat_template: self.chat_template,
            chat_template_file: self.chat_template_file,
            enable_slots: resolve_compat_toggle(self.slots, self.no_slots),
            enable_props: self.props,
            slot_save_path: self.slot_save_path,
            lora_runtime,
            router_models_dir: self.router_models_dir,
            models_max: self.models_max,
            models_autoload: self.models_autoload,
            models_preset: self.models_preset,
            tags: self.tags,
            model_store_root: self.model_store_root,
            spm_infill: self.infill.spm_infill,
            embd_normalize: embedding_compat.embd_normalize,
            embedding_serving_mode: if sole_model.sole_model_routes().is_some() {
                sole_model
            } else {
                embedding_serving_mode(&embedding_compat)
            },
            pooling: embedding_compat.pooling,
            enable_metrics: self.metrics || self.metrics_port.is_some(),
            enable_settings: self.settings,
            warmup: resolve_compat_toggle(self.warmup, self.no_warmup),
            temperature: self.temperature,
            temperature_was_set: self.temperature_was_set,
            top_k: self.top_k,
            top_k_was_set: self.top_k_was_set,
            top_p: self.top_p,
            top_p_was_set: self.top_p_was_set,
            min_p: self.min_p,
            min_p_was_set: self.min_p_was_set,
            typical_p: self.typical_p,
            top_n_sigma: self.top_n_sigma,
            xtc_probability: self.xtc_probability,
            xtc_threshold: self.xtc_threshold,
            ignore_eos: self.ignore_eos,
            reverse_prompt: self.reverse_prompt,
            samplers: self.samplers,
            sampler_seq: self.sampler_seq,
            seed: resolve_seed(self.seed),
            repeat_last_n: self.repeat_last_n,
            repeat_penalty: self.repeat_penalty,
            repeat_penalty_was_set: self.repeat_penalty_was_set,
            repeat_last_n_was_set: self.repeat_last_n_was_set,
            presence_penalty: self.presence_penalty,
            presence_penalty_was_set: self.presence_penalty_was_set,
            frequency_penalty: self.frequency_penalty,
            dry_multiplier: self.dry_multiplier,
            dry_base: self.dry_base,
            dry_allowed_length: self.dry_allowed_length,
            dry_penalty_last_n: self.dry_penalty_last_n,
            dry_sequence_breakers: self.dry_sequence_breakers,
            grammar: self
                .grammar_source
                .as_ref()
                .map(|s| s.load(&mut startup_notices))
                .transpose()?,
            mirostat: resolve_mirostat(self.mirostat)?,
            mirostat_tau: self.mirostat_tau,
            mirostat_eta: self.mirostat_eta,
            dynatemp_range: self.dynatemp_range,
            dynatemp_exponent: self.dynatemp_exponent,
            adaptive_target: self.adaptive_target,
            adaptive_decay: sanitize_adaptive_decay(self.adaptive_decay, &mut startup_notices),
            logit_bias: parse_logit_bias_flags(&self.logit_bias)?,
            verbose: self.verbose,
            log_disable: self.log_disable,
            log_file: self.log_file,
            log_format: self.log_format,
            distributed_config: self.distributed_config,
            node_role: self.node_role,
            node_id: self.node_id,
            peers: self.peers,
            prefill_peers: self.prefill_peers,
            decode_peers: self.decode_peers,
            serving_bind: self.serving_bind,
            pp_layers: self.pp_layers,
            pp_micro_batch_size: self.pp_micro_batch_size,
            pp_auto: self.pp_auto,
            pp_peer: self.pp_peer,
            cluster_discovery: self.cluster_discovery,
            cluster_name: self.cluster_name,
            cluster_peers: self.cluster_peers,
            cluster_discovery_port: self.cluster_discovery_port,
            cluster_discovery_target: self.cluster_discovery_target,
            cluster_control_addr: self.cluster_control_addr,
            cluster_config_out: self.cluster_config_out,
            cluster_secret_file: self.cluster_secret_file,
            dry_run: self.dry_run,
            tp_size: self.tp_size,
            tp_moe_mode: self.tp_moe_mode,
            tp_embedding_mode: self.tp_embedding_mode,
            tp_lm_head_mode: self.tp_lm_head_mode,
            vision_cache_size: self.vision_cache_size,
            video_max_frames: self.video_max_frames,
            video_fps: self.video_fps,
            video_num_frames: self.video_num_frames,
            video_min_frames: self.video_min_frames,
            max_image_payload_size: self.max_image_payload_size,
            max_images_per_request: self.max_images_per_request,
            max_image_width: self.max_image_width,
            max_image_height: self.max_image_height,
            max_image_decode_alloc_bytes: self.max_image_decode_alloc_bytes,
            max_video_decode_bytes: self.max_video_decode_bytes,
            enable_elastic_pp: self.enable_elastic_pp,
            elastic_pp_drain_timeout: self.elastic_pp_drain_timeout,
            elastic_pp_pressure_fraction: self.elastic_pp_pressure_fraction,
            elastic_pp_cool_down: self.elastic_pp_cool_down,
            metrics_port: self.metrics_port,
            debug_pp_trace: self.debug_pp_trace,
            lang_bias_config: self.lang_bias_config,
            reasoning_budget,
            chat_template_kwargs,
            prompt_cache,
            kv_cache_mode,
            mla_latent_quant,
            startup_notices,
            batch_kv_quant,
            // lower the raw `usize` (0 = disabled) into a
            // semantic `Option<usize>` after `resolve_max_kv_size` has
            // validated upper and lower bounds (H1 fix).
            max_kv_size: resolved_max_kv_size,
            // b10621 context-retention policy (#1472): shift disabled by
            // default, so an over-long request fails and a generation stops at
            // the bound instead of silently front-trimming.
            context_shift: context_compat.context_shift,
            n_keep: context_compat.n_keep,
            swa_full: context_compat.swa_full,
            // forward the paged KV block-budget directive verbatim (resolved
            // to a block count on the worker thread).
            kv_cache_budget: self.kv_cache_budget,
            kv_admission_watermark: self.kv_admission_watermark,
            gpu_memory_utilization: self.gpu_memory_utilization,
            // forward the experimental VLM prefix-cache toggle (#124 step c).
            enable_vlm_prefix_cache: self.enable_vlm_prefix_cache,
            // forward the resolved CORS policy: the b10621 flags, or the
            // mlxcel-native allow-list when --allowed-origins is set (#244, #1432).
            cors_policy,
            // forward the Responses-API store limits.
            responses_store_max_entries: self.responses_store_max_entries,
            responses_store_max_bytes: self.responses_store_max_bytes,
            responses_store_ttl_secs: self.responses_store_ttl_secs,
            responses_background_max_jobs: self.responses_background_max_jobs,
            responses_background_ephemeral_ttl_secs: self.responses_background_ephemeral_ttl_secs,
            responses_background_event_log_bytes: self.responses_background_event_log_bytes,
            conversation_store_max_entries: self.conversation_store_max_entries,
            conversation_store_max_bytes: self.conversation_store_max_bytes,
            conversation_store_ttl_secs: self.conversation_store_ttl_secs,
            // Forward the surgery YAML path verbatim.
            // start_server() parses the YAML and installs the pipeline
            // exactly once before spawning the model worker.
            #[cfg(feature = "surgery")]
            surgery_config_path: self.surgery_config_path,
            // serve-level diffusion knobs (#217 phase 3).
            max_denoising_steps: self.max_denoising_steps,
            diffusing_interval: self.diffusing_interval,
            diffusion_sampler: self.diffusion_sampler,
            diffusion_threshold: self.diffusion_threshold,
            nld_generation_mode: self.nld_generation_mode,
            nld_diffusion: self.nld_diffusion,
            rope_override,
        })
    }
}

/// Validate `--max-num-batched-tokens` (issue #3670).
///
/// `0` is refused (a step that may forward no token never makes progress),
/// and so is a budget above `ctx_size * parallel`, which no step can ever use.
/// `ctx_size == 0` means the model's own context length, which is not known
/// here, so only the zero check applies then.
pub fn resolve_max_num_batched_tokens(
    raw: Option<usize>,
    ctx_size: usize,
    parallel: usize,
) -> Result<Option<usize>, String> {
    let Some(budget) = raw else {
        return Ok(None);
    };
    if budget == 0 {
        return Err("must be at least 1 (unset it to keep the tick alternation)".to_string());
    }
    let ceiling = ctx_size.saturating_mul(parallel.max(1));
    if ctx_size > 0 && budget > ceiling {
        return Err(format!(
            "{budget} exceeds --ctx-size ({ctx_size}) times --parallel ({parallel}) = {ceiling} tokens"
        ));
    }
    Ok(Some(budget))
}

/// Prefill-queue bound when `--max-queue-depth` is not given: 1024, or the
/// slot count when that is larger. SGLang and llama-server let requests beyond
/// the slots wait for one instead of refusing them, and a queued request holds
/// little more than its prompt. A bound near the slot count refused the
/// overflow with 503 while the server was working through it: at 16 slots
/// (`--gpu-memory-utilization 0.5`) and c=64, a bound of 32 refused 216 of 256
/// requests.
pub fn default_max_queue_depth(slots: usize) -> usize {
    1024usize.max(slots)
}

/// Resolve b10621's `--parallel` value domain (#1472), without the model.
///
/// `-1`, the upstream default, means "let the server choose"; b10621's auto
/// resolves it to 4 slots (`server.cpp`: "n_parallel is set to auto, using
/// n_parallel = 4 and kv_unified = true"), and so does this. The server
/// resolves auto with [`resolve_n_parallel_for_model`], which picks more slots
/// on a discrete CUDA device that has the memory for them. The `kv_unified`
/// half of upstream's auto is resolved from the raw auto bit and the slot
/// compatibility flags during startup (#1815). Zero and values below `-1` are
/// refused: upstream would fail to allocate a zero-slot context, and refusing
/// at the flag names the domain.
pub fn resolve_n_parallel(raw: i64) -> Result<usize, String> {
    match raw {
        -1 => Ok(4),
        n if n >= 1 => usize::try_from(n)
            .map_err(|_| format!("--parallel {n} does not fit in this platform's address space")),
        n => Err(format!(
            "--parallel {n} is not a slot count: pass a positive number of server slots, or \
             -1 to let the server choose (4 slots, matching llama-server b10621's auto)"
        )),
    }
}

/// Slot counts auto `--parallel` tries on a discrete CUDA device, largest
/// first. 64 is the concurrency the serving comparison runs at.
pub const AUTO_PARALLEL_CANDIDATES: [usize; 5] = [64, 48, 32, 16, 8];

/// The slot count auto `--parallel` resolves to, given whether the device is a
/// discrete CUDA GPU and whether `n` slots fit its memory.
///
/// Upstream's auto is 4 slots, sized for a desktop GPU or a laptop. On a
/// discrete data-center GPU that caps serving far below what the memory
/// holds: Gemma 4 31B NVFP4 on a B200 with no flags plateaued at 490 tok/s
/// from 8 concurrent requests up, and rejected requests at 64, against 2895
/// tok/s with 64 slots. So a discrete CUDA device takes the largest of
/// [`AUTO_PARALLEL_CANDIDATES`] that fits; Apple Silicon and unified-memory
/// CUDA devices (Jetson, GB10), where the memory is shared with the host,
/// keep upstream's 4.
#[must_use]
pub fn auto_parallel_slots(discrete_cuda: bool, fits: impl Fn(usize) -> bool) -> usize {
    if !discrete_cuda {
        return 4;
    }
    AUTO_PARALLEL_CANDIDATES
        .into_iter()
        .find(|&slots| fits(slots))
        .unwrap_or(4)
}

/// Whether an estimate of `total_bytes` fits `device_bytes` at
/// `utilization`, the share of the device `--gpu-memory-utilization` gives the
/// server. An unknown device size (0) fits nothing.
#[must_use]
pub fn auto_slots_fit(total_bytes: u64, device_bytes: u64, utilization: f64) -> bool {
    device_bytes > 0 && (total_bytes as f64) <= device_bytes as f64 * utilization.clamp(0.0, 1.0)
}

/// [`resolve_n_parallel`], with auto (`-1`) resolved for `model_dir` on this
/// device by [`auto_parallel_slots`]: `n` slots fit when the startup memory
/// estimate at the default 8192-token context per slot fits the device's
/// memory at `--gpu-memory-utilization` (`utilization`, `None` for the
/// default), and the weights were read from the checkpoint (an analytical
/// guess never raises the count). A modelless server (empty path) keeps 4.
///
/// The estimate is held against the device, not the estimate's own
/// `available_bytes`: on Linux that is the host's available RAM, which on a
/// B200 host is larger than the GPU, so every candidate fitted and
/// `--gpu-memory-utilization 0.5` with no other flags picked 64 slots that the
/// startup plan then refused (65 GiB of slabs against a 40 GiB budget).
pub fn resolve_n_parallel_for_model(
    raw: i64,
    model_dir: &std::path::Path,
    utilization: Option<f64>,
) -> Result<usize, String> {
    let slots = resolve_n_parallel(raw)?;
    if raw != -1 || model_dir.as_os_str().is_empty() {
        return Ok(slots);
    }
    let backend = mlxcel_core::hardware::gpu_backend_kind();
    let discrete_cuda = backend == mlxcel_core::hardware::GpuBackendKind::Cuda
        && !crate::server::memory_plan::is_unified_memory_cuda_device(
            mlxcel_core::gpu_compute_capability(0),
        );
    let device_bytes = mlxcel_core::memory::device_total_memory();
    let utilization =
        utilization.unwrap_or(crate::server::memory_plan::DEFAULT_GPU_MEMORY_UTILIZATION);
    let slots = auto_parallel_slots(discrete_cuda, |n| {
        use crate::memory_estimate as est;
        let estimate = est::estimate_total_memory(
            model_dir,
            est::DEFAULT_CTX_LEN,
            n as u64,
            est::QuantHint::Default,
            mlxcel_core::cache::KVCacheMode::default(),
        );
        estimate.weights_source == est::WeightsSource::ExactSafetensors
            && estimate.host_shadow_fits
            && auto_slots_fit(estimate.total_bytes, device_bytes, utilization)
    });
    if slots != 4 {
        tracing::info!(
            slots,
            "--parallel auto: {slots} slots fit this discrete CUDA device's memory (llama-server's \
             auto is 4; pass --parallel N to choose)"
        );
    }
    Ok(slots)
}

/// H1: validate `--max-kv-size` (and `LLAMA_ARG_MAX_KV_SIZE`)
/// against the operational limits enforced by the scheduler.
///
/// Returns:
/// - `Ok(None)` when the input is `0` (the documented "disabled" sentinel).
/// - `Ok(Some(n))` when `MAX_KV_SIZE_MIN <= n <= i32::MAX as usize`.
/// - `Err(...)` otherwise. The error string carries the offending value
///   and the violated bound; `into_startup_config` wraps it in an
///   `anyhow::Error` that the binary surfaces as an exit code rather than
///   silently coercing into a degenerate config.
///
/// Why the bounds:
/// - **Upper bound (`i32::MAX as usize`)**: the scheduler computes
///   `cache.offset - max_kv_size as i32` and the MLX FFI uses `i32` for
///   every shape, slice, and slot index. A value above `i32::MAX` would
///   wrap into a negative slice bound and corrupt every subsequent cache
///   write.
/// - **Lower bound (`MAX_KV_SIZE_MIN`, 64)**: caps below the prefill
///   step granularity (`KVCache::step` = 256) cause the cache to trim
///   every decode step, which both wastes Metal kernel launches and is
///   never what the operator wanted. 64 is the smallest size that
///   meaningfully isolates the live window without thrashing.
pub fn resolve_max_kv_size(raw: usize) -> Result<Option<usize>, String> {
    if raw == 0 {
        return Ok(None);
    }
    if raw < MAX_KV_SIZE_MIN {
        return Err(format!(
            "value {raw} is below the minimum supported size ({MAX_KV_SIZE_MIN}); \
             use `--max-kv-size 0` to disable the cap or pick a value \
             that gives the scheduler a usable live window"
        ));
    }
    if i32::try_from(raw).is_err() {
        return Err(format!(
            "value {raw} exceeds i32::MAX ({}); the MLX FFI uses i32 for \
             cache slice shapes so larger values would silently overflow",
            i32::MAX
        ));
    }
    Ok(Some(raw))
}

/// Minimum accepted `--max-kv-size`. See [`resolve_max_kv_size`] for the
/// rationale. Exposed publicly so unit tests / downstream callers can
/// reference the canonical threshold instead of hard-coding `64`.
pub const MAX_KV_SIZE_MIN: usize = 64;

// ── KV cache type split flags ────────────────────────────────────────────────
//
// The canonical implementations of `resolve_kv_cache_mode` and the
// `--cache-type-k`/`--cache-type-v` env-var fallbacks live in
// `crate::cli::turbo_args` so the resolution logic is shared with `mlxcel
// generate` (which does not go through `ServerStartupInput`). The re-exports
// below preserve the historical `mlxcel::server::*` public surface for
// existing callers (binary entry points, downstream tests).
pub use crate::cli::turbo_args::{
    env_fallback_cache_type_k, env_fallback_cache_type_v, resolve_kv_cache_mode,
};

// ── — batched KV-cache quantization knobs ─────────────────────────

/// Take batch KV quantization off a model family that cannot hold the cache
/// mode it selects (issue #1350).
///
/// Returns the batch base mode that was refused when the table was disabled
/// (`bits` reset to 0), `None` when it was already off or the family can hold
/// it. The condition is `!=` rather than `== Fp16`: Fp16 is the only landing
/// place a `--kv-bits` request can have today (rule 3 of
/// `resolve_kv_cache_mode_for_model` fires only on a `Turbo4` request and
/// `base_mode` never returns one), but what matters is "the batch table asked
/// for a mode this family cannot hold", so a future rule that substitutes
/// something other than Fp16 still disables the table.
///
/// `--kv-bits 8` on an absorbing DeepSeek V2 is held (`Int8` stores the MLA
/// latent quantized, issue #3155), so the table stays on there.
///
/// Used by: [`ServerStartupInput::into_startup_config`] and
/// [`effective_serve_kv_cache_mode`].
pub fn disable_batch_kv_quant_for_family(
    batch_kv_quant: &mut BatchKvQuantConfig,
    model_path: &Path,
) -> Option<mlxcel_core::cache::KVCacheMode> {
    if !batch_kv_quant.is_enabled() {
        return None;
    }
    let requested = batch_kv_quant.base_mode();
    // An explicit `--mla-latent-quant` decides every KV cache of a model that
    // holds an MLA latent (issue #3179), through `kv_cache_mode`. The table
    // would otherwise keep its own last layer at fp16, or disagree on the
    // storage, so it steps aside whatever it asked for.
    if crate::cli::mla_latent_option::option_decides_model(model_path) {
        batch_kv_quant.bits = 0;
        return Some(requested);
    }
    let (effective, _) =
        crate::cli::turbo_args::resolve_effective_kv_cache_mode(requested, model_path);
    if effective != requested {
        batch_kv_quant.bits = 0;
        return Some(requested);
    }
    None
}

/// The KV cache the scheduler builds each sequence in, as the estimators size
/// it: the batch table's base mode when it is enabled, `kv_cache_mode`
/// otherwise.
///
/// A quantized base mode with `--kv-skip-last-layer` keeps the last layer at
/// FP16 (`BatchKvQuantConfig::resolve_layer_modes`), which the returned
/// [`KvSizing`] carries so INT8 is not sized below what is built. Turbo modes
/// stay at the FP16 width in the estimator, which overestimates them.
///
/// Used by: `server::startup::prompt_cache_sizing_kv_mode` and
/// [`effective_serve_kv_cache_mode`].
#[must_use]
pub fn kv_mode_for_batch(
    kv_cache_mode: mlxcel_core::cache::KVCacheMode,
    batch_kv_quant: &BatchKvQuantConfig,
) -> crate::execution::kv_arch::KvSizing {
    if batch_kv_quant.is_enabled() {
        let mode = batch_kv_quant.base_mode();
        crate::execution::kv_arch::KvSizing {
            mode,
            fp16_last_layer: batch_kv_quant.skip_last_layer
                && mode != mlxcel_core::cache::KVCacheMode::Fp16,
            swa_full: false,
        }
    } else {
        kv_cache_mode.into()
    }
}

/// The KV cache `serve` will really build for a model, given the requested
/// `--kv-cache-mode` and the resolved batch table. Applies the same family
/// resolution and "disable if the family cannot hold it" rule as startup, so
/// `--estimate-memory` sizes what the server allocates.
///
/// Used by: `commands::serve::serve_preflight_kv_mode`.
#[must_use]
pub fn effective_serve_kv_cache_mode(
    requested: mlxcel_core::cache::KVCacheMode,
    batch_kv_quant: BatchKvQuantConfig,
    model_path: &Path,
) -> crate::execution::kv_arch::KvSizing {
    let (kv_cache_mode, _) =
        crate::cli::turbo_args::resolve_effective_kv_cache_mode(requested, model_path);
    let mut batch = batch_kv_quant;
    let _ = disable_batch_kv_quant_for_family(&mut batch, model_path);
    kv_mode_for_batch(kv_cache_mode, &batch)
}

/// Resolve the [`BatchKvQuantConfig`] from the raw CLI string fields.
///
/// `bits == 0` (the default) returns [`BatchKvQuantConfig::default`] which
/// is a no-op disabled config — this preserves bit-exact behavior when the
/// operator does not pass any of the new flags. Validation errors are
/// surfaced verbatim so `into_startup_config` can wrap them in a server
/// startup error message.
///
/// Used by: [`ServerStartupInput::into_startup_config`] and the unit tests
/// in `cli_input_tests.rs`.
pub fn resolve_batch_kv_quant_config(
    bits: i32,
    group_size: i32,
    quant_scheme: Option<&str>,
    skip_last_layer: bool,
) -> Result<BatchKvQuantConfig, String> {
    if bits <= 0 {
        // Disabled. Honour the operator-provided group_size / scheme /
        // skip_last_layer fields anyway so reading-back the resolved
        // config still reflects what they typed (this is convenient for
        // operator-facing diagnostics like `/props`).
        let scheme = match quant_scheme {
            Some(s) => s.parse::<KvQuantScheme>()?,
            None => KvQuantScheme::Uniform,
        };
        let group = if group_size > 0 {
            group_size
        } else {
            DEFAULT_KV_GROUP_SIZE
        };
        return Ok(BatchKvQuantConfig {
            scheme,
            bits: 0,
            group_size: group,
            skip_last_layer,
        });
    }
    let scheme = match quant_scheme {
        Some(s) => s.parse::<KvQuantScheme>()?,
        None => KvQuantScheme::Uniform,
    };
    let group = if group_size > 0 {
        group_size
    } else {
        DEFAULT_KV_GROUP_SIZE
    };
    BatchKvQuantConfig::new(scheme, bits, group, skip_last_layer)
}

/// Apply `LLAMA_ARG_KV_BITS` env var fallback to the raw `--kv-bits` CLI
/// value.
///
/// Precedence rule: CLI flag beats env var.
///
/// - When the CLI value is the off-sentinel (`0`) and the env var is a
///   parseable integer, the env value takes effect.
/// - When the CLI value is non-zero and the env var is also set, the CLI
///   value wins and an INFO startup notice is collected.
/// - Unparseable env values are logged and ignored (the CLI default `0`
///   is kept so the server still starts).
pub fn env_fallback_kv_bits(value: &mut i32, notices: &mut Vec<StartupNotice>) {
    let cli_default = *value == 0;
    if !cli_default {
        // The CLI was set to a non-default value. Only warn if the env var
        // differs from the current value — if they match, clap already
        // injected the env value as the CLI value so no conflict exists.
        if let Ok(raw) = std::env::var("LLAMA_ARG_KV_BITS")
            && raw.trim().parse::<i32>().ok().as_ref() != Some(value)
        {
            notices.push(StartupNotice::info(
                "LLAMA_ARG_KV_BITS env var is set but --kv-bits CLI flag takes precedence; ignoring LLAMA_ARG_KV_BITS",
            ));
        }
        return;
    }
    if let Ok(raw) = std::env::var("LLAMA_ARG_KV_BITS") {
        match raw.trim().parse::<i32>() {
            Ok(parsed) => *value = parsed,
            Err(err) => notices.push(StartupNotice::warn(format!(
                "LLAMA_ARG_KV_BITS={raw:?} is not a valid integer ({err}); keeping --kv-bits=0"
            ))),
        }
    }
}

/// Apply `LLAMA_ARG_KV_GROUP_SIZE` env var fallback to the raw
/// `--kv-group-size` CLI value.
///
/// Same precedence rule as [`env_fallback_kv_bits`]. The CLI default is
/// [`DEFAULT_KV_GROUP_SIZE`] (`64`); the env var only takes effect when
/// the CLI value matches that default.
pub fn env_fallback_kv_group_size(value: &mut i32, notices: &mut Vec<StartupNotice>) {
    let cli_default = *value == DEFAULT_KV_GROUP_SIZE;
    if !cli_default {
        // Only log a conflict when the env var differs from the current
        // value. When clap injected the env var as the CLI value they are
        // equal and logging would be misleading.
        if let Ok(raw) = std::env::var("LLAMA_ARG_KV_GROUP_SIZE")
            && raw.trim().parse::<i32>().ok().as_ref() != Some(value)
        {
            notices.push(StartupNotice::info(
                "LLAMA_ARG_KV_GROUP_SIZE env var is set but --kv-group-size CLI flag takes precedence; ignoring LLAMA_ARG_KV_GROUP_SIZE",
            ));
        }
        return;
    }
    if let Ok(raw) = std::env::var("LLAMA_ARG_KV_GROUP_SIZE") {
        match raw.trim().parse::<i32>() {
            Ok(parsed) if parsed > 0 => *value = parsed,
            Ok(parsed) => notices.push(StartupNotice::warn(format!(
                "LLAMA_ARG_KV_GROUP_SIZE={parsed} is non-positive; keeping --kv-group-size={DEFAULT_KV_GROUP_SIZE}"
            ))),
            Err(err) => notices.push(StartupNotice::warn(format!(
                "LLAMA_ARG_KV_GROUP_SIZE={raw:?} is not a valid integer ({err}); keeping --kv-group-size={DEFAULT_KV_GROUP_SIZE}"
            ))),
        }
    }
}

/// Apply `LLAMA_ARG_KV_QUANT_SCHEME` env var fallback to the raw
/// `--kv-quant-scheme` CLI value.
///
/// Same precedence rule as [`env_fallback_cache_type_k`].
pub fn env_fallback_kv_quant_scheme(value: &mut Option<String>, notices: &mut Vec<StartupNotice>) {
    apply_optional_string_env_fallback(
        value,
        "LLAMA_ARG_KV_QUANT_SCHEME",
        "kv-quant-scheme",
        notices,
    );
}

/// Apply `LLAMA_ARG_KV_SKIP_LAST_LAYER` / `MLXCEL_KV_SKIP_LAST_LAYER` env
/// var fallbacks to the raw `--kv-skip-last-layer` value.
///
/// The CLI default is `true`. The env var only takes effect when the CLI
/// value matches that default. Acceptable env values are
/// `1`/`0`/`true`/`false`/`on`/`off` (case-insensitive). Any unparseable
/// value is logged and ignored.
pub fn env_fallback_kv_skip_last_layer(value: &mut bool, notices: &mut Vec<StartupNotice>) {
    let cli_default = *value;
    for var in ["LLAMA_ARG_KV_SKIP_LAST_LAYER", "MLXCEL_KV_SKIP_LAST_LAYER"] {
        let env_val = std::env::var_os(var);
        if env_val.is_none() {
            continue;
        }
        if !cli_default {
            // Only log a conflict when the env value genuinely differs from
            // the current CLI value. When clap injected the env var as the
            // CLI value they agree and logging would be misleading.
            let env_parsed = std::env::var(var).ok().and_then(|raw| {
                match raw.trim().to_ascii_lowercase().as_str() {
                    "1" | "true" | "on" | "yes" => Some(true),
                    "0" | "false" | "off" | "no" => Some(false),
                    _ => None,
                }
            });
            if env_parsed.is_none_or(|v| v != *value) {
                notices.push(StartupNotice::info(format!(
                    "{var} env var is set but --kv-skip-last-layer CLI flag takes precedence; ignoring {var}"
                )));
            }
            return;
        }
        if let Ok(raw) = std::env::var(var) {
            match raw.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => {
                    *value = true;
                    return;
                }
                "0" | "false" | "off" | "no" => {
                    *value = false;
                    return;
                }
                other => {
                    // Unparseable value: log and fall through to try the
                    // next env var (MLXCEL_KV_SKIP_LAST_LAYER) before giving up.
                    notices.push(StartupNotice::warn(format!(
                        "{var}={other:?} is not a valid boolean; trying next fallback env var"
                    )));
                }
            }
        }
    }
}

/// Shared helper: if `value` is `None` and the named env var is set, fill
/// `value` from the env var. If `value` is `Some` (CLI was set) and the env
/// var is also present and differs, collect an INFO startup notice and keep
/// the CLI value.
/// When `value` already equals the env var string (because clap's `env = "..."`
/// injected it), no conflict log is emitted since there is no real conflict.
///
/// Used locally by [`env_fallback_kv_quant_scheme`]. The cache-type-K/V
/// helpers re-exported above use the equivalent helper that lives next to
/// their canonical definitions in `crate::cli::turbo_args`.
fn apply_optional_string_env_fallback(
    value: &mut Option<String>,
    key: &str,
    flag_name: &str,
    notices: &mut Vec<StartupNotice>,
) {
    if value.is_some() {
        if let Ok(raw) = std::env::var(key) {
            let trimmed = raw.trim();
            // Only log a conflict when the values genuinely differ. When
            // clap injected the env var as the CLI value they are equal
            // and logging would be misleading.
            if value.as_deref() != Some(trimmed) {
                notices.push(StartupNotice::info(format!(
                    "{key} env var is set but --{flag_name} CLI flag takes precedence; ignoring {key}"
                )));
            }
        }
        return;
    }
    if let Ok(raw) = std::env::var(key) {
        let trimmed = raw.trim().to_string();
        if !trimmed.is_empty() {
            *value = Some(trimmed);
        }
    }
}

fn apply_optional_path_env_fallback(
    value: &mut Option<PathBuf>,
    key: &str,
    flag_name: &str,
    notices: &mut Vec<StartupNotice>,
) {
    if value.is_some() {
        if let Ok(raw) = std::env::var(key) {
            let trimmed = raw.trim();
            if value.as_deref() != Some(std::path::Path::new(trimmed)) {
                notices.push(StartupNotice::info(format!(
                    "{key} env var is set but --{flag_name} CLI flag takes precedence; ignoring {key}"
                )));
            }
        }
        return;
    }
    if let Ok(raw) = std::env::var(key) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            *value = Some(PathBuf::from(trimmed));
        }
    }
}

/// Apply the canonical `LLAMA_ARG_THINK_BUDGET` env-var fallback and the
/// legacy `LLAMA_ARG_REASONING_BUDGET` alias to the raw CLI
/// `--reasoning-budget` value.
///
/// Precedence rule (matches existing `LLAMA_ARG_*` precedence helpers):
/// - CLI flag wins over env var.
/// - When CLI is left at the default (`-1`) and the env var is set to a parseable
///   integer, the env value takes effect.
/// - Unparseable env values are logged and ignored (default `-1` is kept).
///
/// This helper mutates the raw `i32` on `Args` / `ServeArgs` before
/// `ServerStartupInput` is constructed so the CLI flag, env var, and
/// request-body paths all converge on the same [`ThinkingBudget::from_raw_i32`]
/// validation point.
pub fn env_fallback_reasoning_budget(
    cli_value: &mut i32,
    cli_was_set: bool,
    notices: &mut Vec<StartupNotice>,
) {
    *cli_value = resolve_server_default_reasoning_budget(*cli_value, cli_was_set, notices);
}

/// Apply the legacy `LLAMA_ARG_BATCH_SIZE` alias after clap has resolved the
/// canonical `LLAMA_ARG_BATCH` binding.
pub fn env_fallback_batch_size(value: &mut Option<usize>, notices: &mut Vec<StartupNotice>) {
    apply_optional_usize_env_fallback(value, "LLAMA_ARG_BATCH_SIZE", "batch-size", notices);
}

/// Apply the legacy `LLAMA_ARG_UBATCH_SIZE` alias after clap has resolved the
/// canonical `LLAMA_ARG_UBATCH` binding.
pub fn env_fallback_ubatch_size(value: &mut Option<usize>, notices: &mut Vec<StartupNotice>) {
    apply_optional_usize_env_fallback(value, "LLAMA_ARG_UBATCH_SIZE", "ubatch-size", notices);
}

/// Apply the legacy `LLAMA_ARG_MODEL_DRAFT` alias after clap has resolved the
/// canonical `LLAMA_ARG_SPEC_DRAFT_MODEL` binding.
pub fn env_fallback_draft_model(value: &mut Option<PathBuf>, notices: &mut Vec<StartupNotice>) {
    apply_optional_path_env_fallback(value, "LLAMA_ARG_MODEL_DRAFT", "draft-model", notices);
}

/// Apply the legacy `LLAMA_LOG_FILE` alias after clap has resolved the
/// canonical `LLAMA_ARG_LOG_FILE` binding.
pub fn env_fallback_log_file(value: &mut Option<PathBuf>, notices: &mut Vec<StartupNotice>) {
    apply_optional_path_env_fallback(value, "LLAMA_LOG_FILE", "log-file", notices);
}

/// Apply `LLAMA_ARG_ENDPOINT_SLOTS` without making clap treat its env value as
/// an explicit `--slots` occurrence that conflicts with `--no-slots`.
pub fn env_fallback_endpoint_slots(
    value: &mut bool,
    slots_was_set: bool,
    no_slots_was_set: bool,
    notices: &mut Vec<StartupNotice>,
) {
    const KEY: &str = "LLAMA_ARG_ENDPOINT_SLOTS";
    if slots_was_set || no_slots_was_set {
        return;
    }
    if let Ok(raw) = std::env::var(KEY) {
        match parse_env_bool(&raw) {
            Some(parsed) => *value = parsed,
            None => notices.push(StartupNotice::warn(format!(
                "{KEY} has unparseable value {raw:?}; ignoring (expected on/off/true/false/1/0)"
            ))),
        }
    }
}

/// Environment variable b10621 binds to the value-less `--metrics` flag.
pub const LLAMA_ARG_ENDPOINT_METRICS: &str = "LLAMA_ARG_ENDPOINT_METRICS";
/// Environment variable b10621 binds to the value-less `--props` flag.
pub const LLAMA_ARG_ENDPOINT_PROPS: &str = "LLAMA_ARG_ENDPOINT_PROPS";
/// Environment variable b10621 binds to the value-less `--reuse-port` flag.
pub const LLAMA_ARG_REUSE_PORT: &str = "LLAMA_ARG_REUSE_PORT";

/// Apply `LLAMA_ARG_ENDPOINT_METRICS`, `LLAMA_ARG_ENDPOINT_PROPS` and
/// `LLAMA_ARG_REUSE_PORT` to the already-parsed `--metrics`, `--props` and
/// `--reuse-port` flags.
///
/// Not clap `env = ...` bindings: b10621 turns a value-less option on from the
/// environment only for `on`, `enabled`, `true` or `1` and ignores any other
/// value, while clap's `bool` parser accepts only `true` / `false` and stops
/// startup on the rest (so `LLAMA_ARG_ENDPOINT_METRICS=1` failed). The
/// environment can only turn a flag on, like the command line.
pub fn env_fallback_value_less_server_flags(
    metrics: &mut bool,
    props: &mut bool,
    reuse_port: &mut bool,
) {
    use crate::cli::ggml_compat_args::env_flag;
    *metrics |= env_flag(LLAMA_ARG_ENDPOINT_METRICS);
    *props |= env_flag(LLAMA_ARG_ENDPOINT_PROPS);
    *reuse_port |= env_flag(LLAMA_ARG_REUSE_PORT);
}

/// Apply `MLXCEL_ENABLE_SETTINGS_ENDPOINT` after clap parsing so deployments
/// may use the common `1` / `0` spellings as well as `true` / `false`.
pub fn env_fallback_settings_endpoint(
    value: &mut bool,
    cli_was_set: bool,
    notices: &mut Vec<StartupNotice>,
) {
    const KEY: &str = "MLXCEL_ENABLE_SETTINGS_ENDPOINT";
    if cli_was_set {
        return;
    }
    if let Ok(raw) = std::env::var(KEY) {
        match parse_env_bool(&raw) {
            Some(parsed) => *value = parsed,
            None => notices.push(StartupNotice::warn(format!(
                "{KEY} has unparseable value {raw:?}; ignoring (expected on/off/true/false/1/0)"
            ))),
        }
    }
}

/// Prepend `LLAMA_API_KEY` to the `--api-key` occurrences (#1437).
///
/// b10621 applies every environment variable before the command line and both
/// call the same appending handler, so the environment value ADDS a key rather
/// than being shadowed by a CLI one. clap's `env` attribute cannot express
/// that (it uses the environment only when the flag is absent), so the
/// variable is read here and the values are placed ahead of the CLI ones to
/// match upstream's ordering.
pub fn env_fallback_api_keys(values: &mut Vec<String>) {
    const KEY: &str = "LLAMA_API_KEY";
    if let Ok(raw) = std::env::var(KEY) {
        values.insert(0, raw);
    }
}

/// Prepend `LLAMA_ARG_API_KEY_FILE` to the `--api-key-file` occurrences.
///
/// Same additive rule as [`env_fallback_api_keys`]; see there for why clap's
/// `env` attribute cannot express it.
pub fn env_fallback_api_key_files(values: &mut Vec<PathBuf>) {
    const KEY: &str = "LLAMA_ARG_API_KEY_FILE";
    if let Ok(raw) = std::env::var(KEY) {
        values.insert(0, PathBuf::from(raw));
    }
}

/// Apply `LLAMA_ARG_CORS_CREDENTIALS` without making clap treat its env value
/// as an explicit `--cors-credentials` occurrence.
///
/// The flag defaults to enabled (b10621's default), and clap resolves a
/// `SetTrue` argument's env binding by treating a truthy value as an
/// occurrence and a falsey one as no occurrence at all. With a `true` default
/// that makes `LLAMA_ARG_CORS_CREDENTIALS=0` a silent no-op, so the variable
/// is read here instead, exactly as `--slots` does
/// ([`env_fallback_endpoint_slots`]). An explicit `--cors-credentials` or
/// `--no-cors-credentials` on the command line still wins.
pub fn env_fallback_cors_credentials(
    value: &mut bool,
    enable_was_set: bool,
    disable_was_set: bool,
    notices: &mut Vec<StartupNotice>,
) {
    const KEY: &str = "LLAMA_ARG_CORS_CREDENTIALS";
    if enable_was_set || disable_was_set {
        return;
    }
    if let Ok(raw) = std::env::var(KEY) {
        match parse_env_bool(&raw) {
            Some(parsed) => *value = parsed,
            None => notices.push(StartupNotice::warn(format!(
                "{KEY} has unparseable value {raw:?}; ignoring (expected on/off/true/false/1/0)"
            ))),
        }
    }
}

/// The b10621 CORS origin variable, read by [`env_fallback_cors_origins`].
const CORS_ORIGINS_ENV: &str = "LLAMA_ARG_CORS_ORIGINS";
/// The mlxcel-native allow-list variable, read by
/// [`env_fallback_allowed_origins`].
const ALLOWED_ORIGINS_ENV: &str = "MLXCEL_ALLOWED_ORIGINS";

/// Read one of the two CORS origin variables, treating an unset variable as
/// absent and a value that is not UTF-8 as a startup error (clap's `env`
/// binding refused it the same way).
fn cors_origin_env(key: &'static str) -> anyhow::Result<Option<String>> {
    match std::env::var(key) {
        Ok(raw) => Ok(Some(raw)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => anyhow::bail!("{key} is not valid UTF-8"),
    }
}

/// Refuse a start where both CORS origin variables are set and neither flag
/// picked a side, because the two rules are mutually exclusive and nothing
/// says which one the operator meant.
fn ensure_single_cors_origin_env() -> anyhow::Result<()> {
    if std::env::var_os(CORS_ORIGINS_ENV).is_some()
        && std::env::var_os(ALLOWED_ORIGINS_ENV).is_some()
    {
        anyhow::bail!(
            "{CORS_ORIGINS_ENV} and {ALLOWED_ORIGINS_ENV} are both set, but the b10621 \
             --cors-origins rule and the --allowed-origins allow-list are mutually exclusive; \
             unset one of them"
        );
    }
    Ok(())
}

/// Apply `LLAMA_ARG_CORS_ORIGINS` without making clap treat its env value as
/// an explicit `--cors-origins` occurrence.
///
/// `--cors-origins` conflicts with `--allowed-origins`, and clap counts an
/// env-sourced value as present when it checks conflicts, so a clap `env`
/// binding turned `LLAMA_ARG_CORS_ORIGINS=... --allowed-origins ...` into a
/// parse error for a combination the operator never typed (#2664). The
/// variable is read here instead:
///
/// - `--cors-origins` on the command line wins and the variable is unused.
/// - `--allowed-origins` on the command line wins over the variable, which is
///   ignored; the returned notice names it.
/// - With neither flag, the variable sets the origin rule, and a start that
///   also sets `MLXCEL_ALLOWED_ORIGINS` fails naming both variables.
///
/// `cors_origins_was_set` and `allowed_origins_was_set` report whether each
/// flag was on the command line ([`long_cli_flag_was_set`]).
///
/// Returns the warning to show when the variable was ignored. It is returned
/// rather than logged because this runs before `start_server` installs the
/// tracing subscriber, so a `tracing::warn!` here is written to nothing; the
/// caller carries it in [`ServerStartupInput::startup_notices`] and
/// `start_server` logs it once logging exists.
///
/// # Errors
///
/// Fails when both variables are set without either flag, or when the
/// variable is not valid UTF-8.
pub fn env_fallback_cors_origins(
    value: &mut String,
    cors_origins_was_set: bool,
    allowed_origins_was_set: bool,
) -> anyhow::Result<Option<StartupNotice>> {
    if cors_origins_was_set {
        return Ok(None);
    }
    if allowed_origins_was_set {
        return Ok(ignored_cors_origin_env_notice(
            CORS_ORIGINS_ENV,
            "--allowed-origins",
        ));
    }
    ensure_single_cors_origin_env()?;
    if let Some(raw) = cors_origin_env(CORS_ORIGINS_ENV)? {
        *value = raw;
    }
    Ok(None)
}

/// Apply `MLXCEL_ALLOWED_ORIGINS` without making clap treat its env value as
/// an explicit `--allowed-origins` occurrence.
///
/// The mirror of [`env_fallback_cors_origins`] (#2664): `--allowed-origins`
/// on the command line wins and the variable is unused, `--cors-origins` on
/// the command line wins over the variable (ignored, with the returned notice
/// naming it), and with neither flag the variable is split on `,` exactly as clap's
/// `value_delimiter` split it, then validated at startup like the flag. A
/// start that also sets `LLAMA_ARG_CORS_ORIGINS` fails naming both variables.
///
/// # Errors
///
/// Fails when both variables are set without either flag, or when the
/// variable is not valid UTF-8.
pub fn env_fallback_allowed_origins(
    values: &mut Vec<String>,
    allowed_origins_was_set: bool,
    cors_origins_was_set: bool,
) -> anyhow::Result<Option<StartupNotice>> {
    if allowed_origins_was_set {
        return Ok(None);
    }
    if cors_origins_was_set {
        return Ok(ignored_cors_origin_env_notice(
            ALLOWED_ORIGINS_ENV,
            "--cors-origins",
        ));
    }
    ensure_single_cors_origin_env()?;
    if let Some(raw) = cors_origin_env(ALLOWED_ORIGINS_ENV)? {
        *values = raw.split(',').map(str::to_string).collect();
    }
    Ok(None)
}

/// The startup warning for a CORS origin variable that lost to the other
/// rule's flag, or `None` when the variable is unset.
fn ignored_cors_origin_env_notice(key: &str, winning_flag: &str) -> Option<StartupNotice> {
    std::env::var_os(key).map(|_| {
        StartupNotice::warn(format!(
            "{key} is ignored because {winning_flag} was given on the command line; the two \
             CORS origin rules are mutually exclusive"
        ))
    })
}

/// Apply `LLAMA_ARG_MODELS_AUTOLOAD` without making clap treat its env value
/// as an explicit `--models-autoload` occurrence.
///
/// clap registers an `overrides_with` partner as a direct conflict and counts
/// an env-sourced value as present, while only a command-line occurrence
/// removes the overridden half. With the variable bound through clap's `env`
/// attribute, `LLAMA_ARG_MODELS_AUTOLOAD=<anything> --no-models-autoload`
/// therefore failed to parse instead of letting the flag win. The variable is
/// read here instead, through the same [`crate::cli::apply_boolish_pair_env`]
/// as the other b10621 pairs ([`apply_bool_pair_env_bindings`]), and only when
/// neither `--models-autoload` nor `--no-models-autoload` was on the command
/// line.
///
/// # Errors
///
/// Names the variable and its value when the value is not one of clap's
/// boolish spellings, as b10621 rejects an invalid pair value at startup
/// (#2618).
pub fn env_fallback_models_autoload(
    value: &mut bool,
    enable_was_set: bool,
    disable_was_set: bool,
) -> anyhow::Result<()> {
    let mut resolved = enable_was_set.then_some(*value);
    crate::cli::apply_boolish_pair_env("LLAMA_ARG_MODELS_AUTOLOAD", &mut resolved, disable_was_set)
        .map_err(invalid_bool_pair_env)?;
    if let Some(parsed) = resolved {
        *value = parsed;
    }
    Ok(())
}

/// The startup error for a b10621 pair variable whose value is not boolish.
fn invalid_bool_pair_env((var, raw): (&'static str, String)) -> anyhow::Error {
    anyhow::anyhow!("{var} has an invalid boolean value {raw:?}")
}

/// Apply the `LLAMA_ARG_*` variables of the b10621 `--x` / `--no-x` pairs in
/// the cache, context and slot groups (#2609).
///
/// `--cache-prompt`, `--cont-batching`, `--context-shift`,
/// `--cache-idle-slots` and `--kv-unified` used to bind their variables through
/// clap's `env` attribute. clap counts an env-sourced value as present and
/// treats every `overrides_with` partner as a direct conflict, so
/// `LLAMA_ARG_CONT_BATCHING=1 --no-cont-batching` failed to parse instead of
/// letting the command line win. Each group now reads its variables here, only
/// for a pair neither half of which was on the command line; see
/// [`crate::cli::apply_boolish_pair_env`].
///
/// # Errors
///
/// Names the variable and its value when the value is not one of clap's
/// boolish spellings, which is the value domain the clap binding accepted.
pub fn apply_bool_pair_env_bindings(
    cache: &mut crate::cli::cache_args::CacheCompatArgs,
    context: &mut crate::cli::context_args::ContextCompatArgs,
    slot: &mut crate::cli::slot_args::SlotCompatArgs,
) -> anyhow::Result<()> {
    cache
        .apply_env_bindings()
        .and_then(|()| context.apply_env_bindings())
        .and_then(|()| slot.apply_env_bindings())
        .map_err(invalid_bool_pair_env)
}

/// Apply the `MLXCEL_EMBEDDING_MODEL` env var fallback to `--embedding-model`.
///
/// `clap` already reads `LLAMA_ARG_EMBEDDING_MODEL` through the flag's `env`
/// attribute; this layers the mlxcel-native alias on top with the same
/// precedence rule as the other pairs: the CLI flag (or the `LLAMA_ARG_*`
/// value clap resolved) wins, and a conflicting alias is logged and ignored.
pub fn env_fallback_embedding_model(
    cli_value: &mut Option<String>,
    notices: &mut Vec<StartupNotice>,
) {
    const ALIAS: &str = "MLXCEL_EMBEDDING_MODEL";
    match std::env::var(ALIAS) {
        Ok(value) if !value.trim().is_empty() => {
            if cli_value.is_none() {
                *cli_value = Some(value);
            } else {
                notices.push(StartupNotice::info(format!(
                    "{ALIAS} env var is set but --embedding-model (or LLAMA_ARG_EMBEDDING_MODEL) \
                     takes precedence; ignoring {ALIAS}"
                )));
            }
        }
        _ => {}
    }
}

/// Apply the `MLXCEL_RERANKER_MODEL` env var fallback to `--reranker-model`.
///
/// Same precedence rule as [`env_fallback_embedding_model`]: `clap` reads
/// `LLAMA_ARG_RERANKER_MODEL` through the flag's `env` attribute, the CLI flag
/// (or that value) wins, and a conflicting alias is logged and ignored.
pub fn env_fallback_reranker_model(
    cli_value: &mut Option<String>,
    notices: &mut Vec<StartupNotice>,
) {
    const ALIAS: &str = "MLXCEL_RERANKER_MODEL";
    match std::env::var(ALIAS) {
        Ok(value) if !value.trim().is_empty() => {
            if cli_value.is_none() {
                *cli_value = Some(value);
            } else {
                notices.push(StartupNotice::info(format!(
                    "{ALIAS} env var is set but --reranker-model (or LLAMA_ARG_RERANKER_MODEL) \
                     takes precedence; ignoring {ALIAS}"
                )));
            }
        }
        _ => {}
    }
}

/// Apply `LLAMA_ARG_LANG_BIAS` env var fallback to the `lang_bias` field (plan §6.4).
///
/// Precedence rule: CLI flag beats env var.
///
/// - If `args.lang_bias` is `None` and `LLAMA_ARG_LANG_BIAS` is set → fill from env.
/// - If `args.lang_bias` is `Some` (CLI was used) and `LLAMA_ARG_LANG_BIAS` is also set →
///   keep CLI value and collect an INFO startup notice acknowledging the override.
///
/// Only `LLAMA_ARG_LANG_BIAS` is handled here. Companion env vars
/// (`LLAMA_ARG_LANG_BIAS_POLICY`, `LLAMA_ARG_LANG_BIAS_CONFIG`, etc.) are NOT
/// added because the repo does not yet use `LLAMA_ARG_*` for any of those
/// sibling flags. They are reserved for a follow-up when the convention is
/// established.
pub fn env_fallback_lang_bias(args: &mut LangBiasCliArgs, notices: &mut Vec<StartupNotice>) {
    if args.lang_bias.is_none() {
        if let Ok(v) = std::env::var("LLAMA_ARG_LANG_BIAS") {
            args.lang_bias = Some(v);
        }
    } else if std::env::var_os("LLAMA_ARG_LANG_BIAS").is_some() {
        notices.push(StartupNotice::info(
            "LLAMA_ARG_LANG_BIAS env var is set but --lang-bias CLI flag takes precedence; \
             ignoring LLAMA_ARG_LANG_BIAS",
        ));
    }
}

/// Apply `LLAMA_ARG_LANG_BIAS_INCLUDE_BYTE_FRAGMENTS` env var fallback to the
/// `include_byte_fragments` field.
///
/// Precedence rule: CLI flag beats env var, mirroring the B7 pattern for
/// [`env_fallback_lang_bias`]. The env value is parsed permissively and
/// accepts `true`/`false`/`1`/`0` (case-insensitive). Unparseable values are
/// ignored with a warning so an operator typo does not crash the server.
///
/// - If `args.include_byte_fragments == false` (CLI unset) and the env var is
///   set to a truthy value → flip the field to `true`.
/// - If `args.include_byte_fragments == true` (CLI set) and the env var is
///   also set → keep the CLI value and collect an INFO startup notice.
pub fn env_fallback_lang_bias_include_byte_fragments(
    args: &mut LangBiasCliArgs,
    notices: &mut Vec<StartupNotice>,
) {
    const KEY: &str = "LLAMA_ARG_LANG_BIAS_INCLUDE_BYTE_FRAGMENTS";
    if !args.include_byte_fragments {
        if let Ok(v) = std::env::var(KEY) {
            match parse_env_bool(&v) {
                Some(true) => {
                    args.include_byte_fragments = true;
                }
                Some(false) => {
                    // Explicitly false — no-op.
                }
                None => notices.push(StartupNotice::warn(format!(
                    "{KEY} env var has unparseable value {v:?}; ignoring (expected true/false/1/0)"
                ))),
            }
        }
    } else if std::env::var_os(KEY).is_some() {
        notices.push(StartupNotice::info(format!(
            "{KEY} env var is set but --lang-bias-include-byte-fragments CLI flag takes precedence; \
             ignoring {KEY}"
        )));
    }
}

/// Parse an env-var bool: `true`/`false`/`1`/`0`, case-insensitive.
///
/// Returns `None` for any other value so the caller can warn once instead of
/// treating garbage as `false`.
fn parse_env_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Resolve a llama-server style `--flag` / `--no-flag` pair into a policy bool.
pub fn resolve_compat_toggle(enabled: bool, disabled: bool) -> bool {
    enabled && !disabled
}

/// Layer the reasoning flags' template kwargs onto the server-wide default.
///
/// b10621 writes `--reasoning`, `--reasoning-effort` and
/// `--reasoning-preserve` into the same `default_template_kwargs` map that
/// `--chat-template-kwargs` fills, applying whichever handler ran last. clap
/// gives no command-line order, so the dedicated flags win here: upstream
/// itself warns that setting `enable_thinking` through the kwargs is
/// deprecated in favour of `--reasoning`. A collision is logged rather than
/// resolved in silence, and the ordering difference is recorded in
/// `compat/llama-server/b10621/chat-templates.json`.
///
/// Returns `None` only when both sides are empty, matching
/// [`resolve_server_default_kwargs`]'s "no server-default kwargs" case.
fn apply_reasoning_template_kwargs(
    base: Option<crate::server::chat_template_kwargs::ChatTemplateKwargs>,
    from_flags: &[(String, Option<serde_json::Value>)],
    notices: &mut Vec<StartupNotice>,
) -> Option<crate::server::chat_template_kwargs::ChatTemplateKwargs> {
    if from_flags.is_empty() {
        return base;
    }
    let mut merged = base.unwrap_or_default();
    for (key, value) in from_flags {
        let existing = merged.get(key).cloned();
        match value {
            Some(value) => {
                if let Some(existing) = existing.as_ref()
                    && existing != value
                {
                    notices.push(StartupNotice::warn(format!(
                        "--chat-template-kwargs sets {key}={existing} but a dedicated reasoning \
                         flag sets {key}={value}; the flag wins (llama-server deprecates setting \
                         {key} through --chat-template-kwargs)"
                    )));
                }
                merged.set(key, value.clone());
            }
            None => {
                // `--reasoning-effort default` ERASES the key, as upstream's
                // own handler does, so an earlier `--chat-template-kwargs`
                // entry for it does not survive. A template testing
                // `reasoning_effort is defined` must see it undefined.
                if let Some(existing) = existing.as_ref() {
                    notices.push(StartupNotice::warn(format!(
                        "--chat-template-kwargs sets {key}={existing} but --reasoning-effort \
                         default asks for the template's own default; the key is removed"
                    )));
                }
                merged.remove(key);
            }
        }
    }
    Some(merged)
}

/// Convert the CLI seed into the runtime representation, folding it into
/// b10621's uint32 seed space (#1485).
///
/// b10621 parses `--seed` with `std::stoul` and assigns to a `uint32_t`, so
/// every value wraps modulo 2^32 and only the sentinel `0xFFFF_FFFF`
/// (`LLAMA_DEFAULT_SEED`, spelled `-1`) draws a random seed: `--seed -2` is
/// the DETERMINISTIC seed `4294967294`, and `--seed 4294967295` is random.
/// The pre-#1485 mlxcel mapping sent every negative value to the random
/// sentinel instead; this fold restores upstream's arithmetic exactly (an
/// `as u32` cast wraps modulo 2^32, congruent with `stoul`'s modulo-2^64
/// wrap for every value an `i64` can spell).
pub fn resolve_seed(seed: i128) -> Option<u64> {
    let folded = seed as u32;
    if folded == u32::MAX {
        None
    } else {
        Some(u64::from(folded))
    }
}

/// Parse `--seed` over b10621's whole accepted domain (#1485).
///
/// b10621 parses with `std::stoul`, which accepts any integer whose
/// magnitude fits an unsigned 64-bit value, including negatives (they wrap
/// in unsigned arithmetic); everything then truncates into uint32 seed
/// space. An `i128` carries that whole domain, so no value b10621 accepts
/// is refused here, and anything outside it fails the parse exactly as
/// `stoul` throws.
pub fn parse_seed_arg(value: &str) -> Result<i128, String> {
    let parsed: i128 = value
        .trim()
        .parse()
        .map_err(|_| format!("{value:?} is not an integer seed"))?;
    let bound = u64::MAX as i128;
    if (-bound..=bound).contains(&parsed) {
        Ok(parsed)
    } else {
        Err(format!("{value:?} is outside the accepted seed range"))
    }
}

/// Validate `--mirostat` against b10621's declared domain (#1485).
///
/// The help text declares `0 = disabled, 1 = Mirostat, 2 = Mirostat 2.0`;
/// any other value aborts b10621 inside `common_sampler_init`'s
/// `GGML_ASSERT`, so failing startup with a diagnostic is the actionable
/// form of the same refusal.
pub(super) fn resolve_mirostat(value: i32) -> anyhow::Result<i32> {
    if (0..=2).contains(&value) {
        Ok(value)
    } else {
        anyhow::bail!(
            "--mirostat {value} is not supported: valid values are 0 (disabled), 1 (Mirostat) and 2 (Mirostat 2.0)"
        )
    }
}

/// Clamp `--adaptive-decay` into b10621's `0.0..=0.99` domain (#1485), the
/// clamp upstream's `llama_sampler_init_adaptive_p` applies at sampler init,
/// with a startup warning when the operator's value was out of range.
pub(super) fn sanitize_adaptive_decay(value: f32, notices: &mut Vec<StartupNotice>) -> f32 {
    let clamped = if value.is_finite() {
        value.clamp(0.0, 0.99)
    } else {
        0.9
    };
    if clamped != value {
        notices.push(StartupNotice::warn(format!(
            "--adaptive-decay {value} is outside the valid range 0.0..=0.99; using {clamped}"
        )));
    }
    clamped
}

/// Parse the repeated `-l` / `--logit-bias` TOKEN_ID(+/-)BIAS values
/// (#1485), b10621's CLI form: a token id, a `+` or `-` sign, and the bias
/// magnitude, e.g. `15043+1` or `15043-1`.
pub(super) fn parse_logit_bias_flags(values: &[String]) -> anyhow::Result<Vec<(i32, f32)>> {
    let mut out = Vec::with_capacity(values.len());
    for value in values {
        out.push(parse_one_logit_bias(value).ok_or_else(|| {
            anyhow::anyhow!(
                "--logit-bias {value:?} is not in the TOKEN_ID(+/-)BIAS form, e.g. 15043+1 to raise token 15043 or 15043-1 to lower it"
            )
        })?);
    }
    Ok(out)
}

fn parse_one_logit_bias(value: &str) -> Option<(i32, f32)> {
    let trimmed = value.trim();
    // The token id may itself be signed, so the separating sign is the first
    // `+`/`-` after position 0.
    let sep = trimmed
        .char_indices()
        .skip(1)
        .find(|&(_, c)| c == '+' || c == '-')?;
    let (token_str, rest) = trimmed.split_at(sep.0);
    let token: i32 = token_str.trim().parse().ok()?;
    let magnitude: f32 = rest[1..].trim().parse().ok()?;
    let bias = if sep.1 == '-' { -magnitude } else { magnitude };
    Some((token, bias))
}

// ── — prompt cache config resolution ──────────────────────────────

/// Build a [`crate::server::prompt_cache::PromptCacheConfig`] from the raw
/// values captured from CLI flags and env vars.
///
/// `None` for any numeric field falls back to the compiled-in default from
/// [`crate::server::prompt_cache::PromptCacheConfig::default`].
///
/// also accepts the APC knobs (`apc_enabled`, `apc_block_size`,
/// `apc_num_blocks`, `apc_hash`) and assembles them into the
/// [`crate::server::prompt_cache::ApcConfig`] sub-struct. Returns an error
/// when `apc_hash` is supplied but cannot be parsed.
///
/// The three `snapshot_*` parameters size the separate exact-prefix snapshot
/// store. They are resolved here rather than after the model loads: this runs
/// during CLI parsing, before any weights are read, so the operator (or the
/// launch script that knows which model is being served) owns the sizing.
pub(super) fn build_prompt_cache_config(
    enabled: bool,
    capacity_bytes: Option<usize>,
    max_entries: Option<usize>,
    ttl_seconds: Option<u64>,
    min_prefix: Option<usize>,
    apc_enabled: bool,
    apc_block_size: Option<usize>,
    apc_num_blocks: Option<usize>,
    apc_hash: Option<&str>,
    snapshot_capacity_bytes: Option<usize>,
    snapshot_max_entries: Option<usize>,
    snapshot_ttl_seconds: Option<u64>,
) -> Result<crate::server::prompt_cache::PromptCacheConfig, String> {
    use crate::server::prompt_cache::{ApcConfig, ApcHashAlgo, PromptCacheConfig};
    let defaults = PromptCacheConfig::default();
    let apc_defaults = ApcConfig::default();

    let hash = match apc_hash {
        Some(s) => s.parse::<ApcHashAlgo>().map_err(|e| e.to_string())?,
        None => apc_defaults.hash,
    };

    let apc = ApcConfig {
        enabled: apc_enabled,
        block_size: apc_block_size.unwrap_or(apc_defaults.block_size),
        num_blocks: apc_num_blocks,
        hash,
    };

    let mut cfg = PromptCacheConfig::new(
        enabled,
        capacity_bytes.unwrap_or(defaults.capacity_bytes),
        max_entries.unwrap_or(defaults.max_entries),
        std::time::Duration::from_secs(ttl_seconds.unwrap_or(defaults.ttl.as_secs())),
        min_prefix.unwrap_or(defaults.min_prefix_tokens),
    )
    .with_apc(apc);
    cfg.capacity_bytes_explicit = capacity_bytes.is_some();
    if let Some(capacity_bytes) = snapshot_capacity_bytes {
        cfg = cfg.with_snapshot_capacity_bytes(capacity_bytes);
    }
    if let Some(max_entries) = snapshot_max_entries {
        cfg.snapshot_max_entries = max_entries;
    }
    if let Some(ttl_seconds) = snapshot_ttl_seconds {
        cfg.snapshot_ttl = std::time::Duration::from_secs(ttl_seconds);
    }

    Ok(cfg)
}

/// Resolve the `--external-prefix-*` flags (issue #3699) and refuse the
/// configurations that are wrong whatever model loads: the tier extends the
/// prompt cache, and a chunk must be a whole number of paged KV blocks. The
/// model-dependent requirements are checked by the worker once it has loaded.
fn resolve_external_prefix(
    args: &crate::distributed::external_prefix::config::ExternalPrefixArgs,
    prompt_cache_enabled: bool,
) -> anyhow::Result<Option<crate::distributed::external_prefix::config::ExternalPrefixConfig>> {
    let Some(config) = args.resolve().map_err(|e| anyhow::anyhow!(e))? else {
        return Ok(None);
    };
    anyhow::ensure!(
        prompt_cache_enabled,
        "{} requires the prompt cache to be enabled",
        config.directory_flag()
    );
    let block = crate::server::batch::scheduler::DEFAULT_PAGED_BLOCK_SIZE;
    anyhow::ensure!(
        config.chunk_tokens.is_multiple_of(block),
        "--external-prefix-chunk-tokens {} is not a multiple of the paged KV block size {block}",
        config.chunk_tokens
    );
    Ok(Some(config))
}

/// Return true when the current process argv explicitly contains a long flag.
///
/// This is used for boolean flags whose compiled-in default can also be
/// overridden by environment variables. Clap stores the default and the
/// explicit value in the same `bool`, so startup code needs this lightweight
/// argv check to preserve CLI-over-env precedence.
pub fn long_cli_flag_was_set(name: &str) -> bool {
    long_cli_flag_in(std::env::args_os(), name)
}

/// The matching rule behind [`long_cli_flag_was_set`], over an explicit
/// argument list: `--name` on its own or the `--name=value` form. Exposed so
/// tests that build their own argv apply exactly the rule the binaries use
/// (#2697).
pub fn long_cli_flag_in<I, S>(args: I, name: &str) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<std::ffi::OsStr>,
{
    let flag = format!("--{name}");
    let with_value = format!("--{name}=");
    args.into_iter().any(|arg| {
        let arg = arg.as_ref().to_string_lossy();
        arg == flag || arg.starts_with(&with_value)
    })
}

/// Apply `MLXCEL_PROMPT_CACHE_ENABLED` to the raw CLI bool.
///
/// Precedence:
/// 1. CLI flag — always wins.
/// 2. `MLXCEL_PROMPT_CACHE_ENABLED` env var.
/// 3. Compiled-in default (`true`).
///
/// `LLAMA_ARG_CACHE_REUSE` used to be validated here, because #1430 needed
/// somewhere to say that it is an integer chunk size rather than a boolean
/// cache switch. Since #1453 it is a real clap option
/// ([`crate::cli::cache_args::CacheCompatArgs::cache_reuse`]) with that
/// environment binding, so the value is read and refused in one place instead
/// of two, and a command-line `--cache-reuse` now beats the environment the
/// way every other option does. The b10621 spelling of *this* setting,
/// `--cache-prompt` / `--no-cache-prompt`, lives in the same group and is
/// folded in by `ServerStartupInput::into_startup_config`.
///
/// The `cli_was_set` parameter must be `true` when the binary's clap arg was
/// explicitly provided (not the default), so that a default `true` from clap
/// doesn't shadow an env var that says `false`.
pub fn env_fallback_prompt_cache_enabled(
    enabled: &mut bool,
    cli_was_set: bool,
    notices: &mut Vec<StartupNotice>,
) {
    const MLXCEL_KEY: &str = "MLXCEL_PROMPT_CACHE_ENABLED";

    if cli_was_set {
        if std::env::var_os(MLXCEL_KEY).is_some() {
            notices.push(StartupNotice::info(format!(
                "{MLXCEL_KEY} is set but --prompt-cache-enabled takes precedence"
            )));
        }
    } else if let Ok(raw) = std::env::var(MLXCEL_KEY) {
        match parse_env_bool(&raw) {
            Some(v) => {
                *enabled = v;
            }
            None => notices.push(StartupNotice::warn(format!(
                "{MLXCEL_KEY} has unparseable value {raw:?}; ignoring (expected true/false/1/0)"
            ))),
        }
    }
}

/// Apply `MLXCEL_PROMPT_CACHE_CAPACITY_BYTES` env var fallback.
///
/// CLI flag beats env var. Unparseable env values are warn-logged and ignored.
pub fn env_fallback_prompt_cache_capacity_bytes(
    value: &mut Option<usize>,
    notices: &mut Vec<StartupNotice>,
) {
    apply_optional_usize_env_fallback(
        value,
        "MLXCEL_PROMPT_CACHE_CAPACITY_BYTES",
        "prompt-cache-capacity-bytes",
        notices,
    );
}

/// Apply `MLXCEL_PROMPT_CACHE_MAX_ENTRIES` env var fallback.
///
/// CLI flag beats env var. Unparseable env values are warn-logged and ignored.
pub fn env_fallback_prompt_cache_max_entries(
    value: &mut Option<usize>,
    notices: &mut Vec<StartupNotice>,
) {
    apply_optional_usize_env_fallback(
        value,
        "MLXCEL_PROMPT_CACHE_MAX_ENTRIES",
        "prompt-cache-max-entries",
        notices,
    );
}

/// Apply `MLXCEL_PROMPT_CACHE_TTL` env var fallback (value in seconds).
///
/// CLI flag beats env var. Unparseable env values are warn-logged and ignored.
pub fn env_fallback_prompt_cache_ttl(value: &mut Option<u64>, notices: &mut Vec<StartupNotice>) {
    const KEY: &str = "MLXCEL_PROMPT_CACHE_TTL";
    if value.is_some() {
        if std::env::var_os(KEY).is_some() {
            notices.push(StartupNotice::info(format!(
                "{KEY} env var is set but --prompt-cache-ttl CLI flag takes precedence"
            )));
        }
        return;
    }
    if let Ok(raw) = std::env::var(KEY) {
        match raw.trim().parse::<u64>() {
            Ok(v) => *value = Some(v),
            Err(_) => notices.push(StartupNotice::warn(format!(
                "{KEY} has unparseable value {raw:?}; ignoring (expected unsigned integer seconds)"
            ))),
        }
    }
}

/// Apply `MLXCEL_PROMPT_CACHE_MIN_PREFIX` env var fallback.
///
/// CLI flag beats env var. Unparseable env values are warn-logged and ignored.
pub fn env_fallback_prompt_cache_min_prefix(
    value: &mut Option<usize>,
    notices: &mut Vec<StartupNotice>,
) {
    apply_optional_usize_env_fallback(
        value,
        "MLXCEL_PROMPT_CACHE_MIN_PREFIX",
        "prompt-cache-min-prefix",
        notices,
    );
}

/// Apply `MLXCEL_PROMPT_CACHE_SNAPSHOT_CAPACITY_BYTES` env var fallback.
///
/// CLI flag beats env var. Unparseable env values are warn-logged and ignored.
pub fn env_fallback_prompt_cache_snapshot_capacity_bytes(
    value: &mut Option<usize>,
    notices: &mut Vec<StartupNotice>,
) {
    apply_optional_usize_env_fallback(
        value,
        "MLXCEL_PROMPT_CACHE_SNAPSHOT_CAPACITY_BYTES",
        "prompt-cache-snapshot-capacity-bytes",
        notices,
    );
}

/// Apply `MLXCEL_PROMPT_CACHE_SNAPSHOT_MAX_ENTRIES` env var fallback.
///
/// CLI flag beats env var. Unparseable env values are warn-logged and ignored.
pub fn env_fallback_prompt_cache_snapshot_max_entries(
    value: &mut Option<usize>,
    notices: &mut Vec<StartupNotice>,
) {
    apply_optional_usize_env_fallback(
        value,
        "MLXCEL_PROMPT_CACHE_SNAPSHOT_MAX_ENTRIES",
        "prompt-cache-snapshot-max-entries",
        notices,
    );
}

/// Apply `MLXCEL_PROMPT_CACHE_SNAPSHOT_TTL` env var fallback (value in seconds).
///
/// CLI flag beats env var. Unparseable env values are warn-logged and ignored.
pub fn env_fallback_prompt_cache_snapshot_ttl(
    value: &mut Option<u64>,
    notices: &mut Vec<StartupNotice>,
) {
    const KEY: &str = "MLXCEL_PROMPT_CACHE_SNAPSHOT_TTL";
    if value.is_some() {
        if std::env::var_os(KEY).is_some() {
            notices.push(StartupNotice::info(format!(
                "{KEY} env var is set but --prompt-cache-snapshot-ttl CLI flag takes precedence"
            )));
        }
        return;
    }
    if let Ok(raw) = std::env::var(KEY) {
        match raw.trim().parse::<u64>() {
            Ok(v) => *value = Some(v),
            Err(_) => notices.push(StartupNotice::warn(format!(
                "{KEY} has unparseable value {raw:?}; ignoring (expected unsigned integer seconds)"
            ))),
        }
    }
}

// ── — Automatic Prefix Caching env-var fallbacks ─────────────────
//
// Mirrors the upstream `mlx-vlm` env-var surface (`APC_ENABLED`,
// `APC_BLOCK_SIZE`, `APC_NUM_BLOCKS`, `APC_HASH`) so operators migrating from
// upstream can keep their existing env files. Each helper follows the same
// CLI-beats-env precedence as the prompt-cache fallbacks: the CLI flag is
// authoritative when set, the env var is consulted only when the CLI is at
// its default. Unparseable values are warn-logged and ignored.

/// Apply `APC_ENABLED` env var fallback to the raw `--apc-enabled` value.
///
/// `cli_was_set` must be `true` when clap explicitly received the flag (i.e.
/// the operator typed `--apc-enabled` or `--apc-enabled=...`); a value that
/// merely came from the compiled-in default must be reported as
/// `cli_was_set = false` so the env var can still override it in either
/// direction (the detection scans argv, not the default).
pub fn env_fallback_apc_enabled(
    enabled: &mut bool,
    cli_was_set: bool,
    notices: &mut Vec<StartupNotice>,
) {
    const KEY: &str = "APC_ENABLED";
    if cli_was_set {
        if std::env::var_os(KEY).is_some() {
            notices.push(StartupNotice::info(format!(
                "{KEY} env var is set but --apc-enabled CLI flag takes precedence"
            )));
        }
        return;
    }
    if let Ok(raw) = std::env::var(KEY) {
        match parse_env_bool(&raw) {
            Some(v) => *enabled = v,
            None => notices.push(StartupNotice::warn(format!(
                "{KEY} has unparseable value {raw:?}; ignoring (expected true/false/1/0)"
            ))),
        }
    }
}

/// Apply `APC_BLOCK_SIZE` env var fallback to the raw `--apc-block-size` value.
///
/// CLI flag beats env var. Unparseable env values are warn-logged and ignored.
pub fn env_fallback_apc_block_size(value: &mut Option<usize>, notices: &mut Vec<StartupNotice>) {
    apply_optional_usize_env_fallback(value, "APC_BLOCK_SIZE", "apc-block-size", notices);
}

/// Apply `APC_NUM_BLOCKS` env var fallback to the raw `--apc-num-blocks` value.
///
/// CLI flag beats env var. Unparseable env values are warn-logged and ignored.
pub fn env_fallback_apc_num_blocks(value: &mut Option<usize>, notices: &mut Vec<StartupNotice>) {
    apply_optional_usize_env_fallback(value, "APC_NUM_BLOCKS", "apc-num-blocks", notices);
}

/// Apply `APC_HASH` env var fallback to the raw `--apc-hash` value.
///
/// CLI flag beats env var. Empty / whitespace-only env values are skipped.
pub fn env_fallback_apc_hash(value: &mut Option<String>, notices: &mut Vec<StartupNotice>) {
    apply_optional_string_env_fallback(value, "APC_HASH", "apc-hash", notices);
}

/// Shared helper for `Option<usize>` env-var fallbacks.
///
/// If `value` is `Some` (CLI was explicitly set) and the env var is present, an
/// INFO startup notice is collected. If `value` is `None`, the env var is parsed
/// and applied.
fn apply_optional_usize_env_fallback(
    value: &mut Option<usize>,
    key: &str,
    flag_name: &str,
    notices: &mut Vec<StartupNotice>,
) {
    if value.is_some() {
        if std::env::var_os(key).is_some() {
            notices.push(StartupNotice::info(format!(
                "{key} env var is set but --{flag_name} CLI flag takes precedence"
            )));
        }
        return;
    }
    if let Ok(raw) = std::env::var(key) {
        match raw.trim().parse::<usize>() {
            Ok(v) => *value = Some(v),
            Err(_) => notices.push(StartupNotice::warn(format!(
                "{key} has unparseable value {raw:?}; ignoring (expected unsigned integer)"
            ))),
        }
    }
}

/// Result of resolving the prefill chunk size from the explicit flag and llama-server aliases.
pub struct PrefillChunkResolution {
    /// Explicit chunk override from the native flag, llama alias, or env.
    /// `None` selects the adaptive server defaults.
    pub explicit: Option<usize>,
    /// True when `--ubatch-size` was provided (always ignored; caller should log a notice).
    pub ubatch_size_provided: bool,
    /// True when both `--batch-size` and an explicit `--prefill-chunk-size` were supplied
    /// with different values (caller should log a warning that `--prefill-chunk-size` wins).
    pub batch_size_conflict: bool,
}

/// Resolve the effective prefill chunk size from the explicit flag and llama-server aliases.
///
/// Resolution rules:
/// - `--ubatch-size` is always ignored on Apple Silicon unified memory (logged at info level).
/// - `--batch-size` is an alias for `--prefill-chunk-size`. If both are provided with
///   different values, `--prefill-chunk-size` takes precedence with a warning.
/// - `MLXCEL_PREFILL_CHUNK` is the final fallback and pins both scheduler states.
pub fn resolve_prefill_chunk_size(
    prefill_chunk_size: Option<usize>,
    batch_size: Option<usize>,
    ubatch_size: Option<usize>,
) -> PrefillChunkResolution {
    let ubatch_size_provided = ubatch_size.is_some();
    let batch_size_conflict = prefill_chunk_size
        .zip(batch_size)
        .is_some_and(|(prefill, batch)| prefill != batch);
    let explicit = prefill_chunk_size
        .or(batch_size)
        .or_else(mlxcel_core::prefill_plan::prefill_chunk_override);
    PrefillChunkResolution {
        explicit,
        ubatch_size_provided,
        batch_size_conflict,
    }
}

#[cfg(test)]
#[path = "cli_input_tests.rs"]
mod tests;
