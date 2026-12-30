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

//! OpenAI/llama-server compatible HTTP server for mlxcel

pub mod anthropic_billing_stamp;
pub mod anthropic_translator;
pub mod app;
pub(crate) mod assistant_prefill;
pub mod audio_model;
pub mod audio_reply;
pub(crate) mod audio_worker;
pub mod auth;
pub mod batch;
pub mod chat_front;
mod chat_request;
pub mod chat_template;
pub mod chat_template_json;
pub mod chat_template_kwargs;
pub mod chat_template_type;
pub mod cli_input;
pub(crate) mod clock;
pub(crate) mod completion_control;
mod config;
pub mod conversation_store;
mod cors;
pub mod decision_model;
pub mod decision_worker;
pub mod deepseek_v32_chat;
pub mod deepseek_v4_chat;
mod deepseek_vl2_chat;
pub(crate) mod diffusion_worker;
pub(crate) mod dry_breakers;
pub mod embedding_model;
pub mod embedding_worker;
pub mod engine_probe;
pub(crate) mod florence2_worker;
mod full_model_drafter_load;
pub mod gbnf;
pub mod gcp_compat;
pub mod grammar;
mod http_timeout;
pub mod image_model;
pub mod image_worker;
pub mod in_process;
pub mod infill;
pub mod kimi_k3_chat;
pub mod kokoro_tts;
pub mod lfm3_audio_provider;
mod listen;
pub mod local_media;
pub mod logging;
pub mod mcp;
/// CUDA server startup memory plan (issue #3664).
pub mod memory_plan;
pub mod music_model;
pub mod nld_serve;
pub(crate) mod qwen4_bundled_template;
pub(crate) mod qwen4_chat_segments;
pub(crate) mod qwen4_output_markers;
#[cfg(test)]
mod qwen4_route_tests;
mod rocm_slabs;
mod rocm_slots;
pub use rocm_slots::rocm_serving_budget;
// `pub(crate)` so `crate::decision::media` reuses the guarded fetchers.
pub(crate) mod media;
mod media_net;
pub mod media_root;
pub mod model_meta;
pub mod model_provider;
pub mod model_source;
pub(crate) mod muse_glimmer_video;
pub(crate) mod nemotron_parse_worker;
pub(crate) mod panic_report;
pub mod prompt_cache;
mod read_budget;
pub mod realtime_engine;
pub mod realtime_protocol;
mod realtime_session;
pub(crate) mod reasoning_echo;
pub mod reasoning_format;
pub(crate) mod reasoning_steering;
mod reasoning_steering_startup_guard;
mod request_options;
pub mod rerank_maxsim;
pub mod rerank_model;
pub mod rerank_worker;
pub mod responses_background_events;
pub(crate) mod responses_compaction;
pub(crate) mod responses_mcp_lowering;
pub mod responses_store;
pub mod responses_translator;
pub mod router_cache;
pub mod router_front;
pub mod router_lifecycle;
mod router_lifecycle_dto;
mod router_lifecycle_ops;
pub mod router_models;
pub mod router_presets;
pub mod router_server;
pub mod routes;
pub mod runtime_settings;
pub(crate) mod serving_role;
pub(crate) mod shutdown;
pub mod slot_persist;
pub mod slots_state;
pub mod speculative_dispatch;
mod startup;
pub mod startup_notice;
mod state;
pub mod stop_signals;
mod store_budget;
pub(crate) mod stream_session;
mod streaming;
pub mod streaming_anthropic;
mod streaming_disconnect;
pub mod streaming_responses;
pub mod structured;
pub mod thinking_budget;
pub mod tls;
pub mod tool_calls;
pub mod transport;
pub mod types;
pub(crate) mod video_decode;
#[cfg(feature = "webui")]
pub mod webui;
pub mod whisper_stt;
#[cfg(feature = "xla-iree")]
pub(crate) mod xla_prompt_cache_guard;

pub use app::create_app;
pub use audio_model::{
    AudioModelError, AudioModelKind, AudioModelProvider, AudioSynthesizeInput,
    AudioSynthesizeOutput, AudioTranscribeInput, AudioTranscribeOutput,
};
pub use auth::{ApiKeys, resolve_api_keys};
pub use chat_template::ChatTemplateProcessor;
pub use chat_template_kwargs::{
    ChatTemplateKwargs, ChatTemplateKwargsError, LLAMA_ARG_CHAT_TEMPLATE_KWARGS,
    env_fallback_chat_template_kwargs,
};
pub use cli_input::{
    ServerStartupInput, apply_bool_pair_env_bindings, effective_serve_kv_cache_mode,
    env_fallback_allowed_origins, env_fallback_apc_block_size, env_fallback_apc_enabled,
    env_fallback_apc_hash, env_fallback_apc_num_blocks, env_fallback_api_key_files,
    env_fallback_api_keys, env_fallback_batch_size, env_fallback_cache_type_k,
    env_fallback_cache_type_v, env_fallback_cors_credentials, env_fallback_cors_origins,
    env_fallback_draft_model, env_fallback_embedding_model, env_fallback_endpoint_slots,
    env_fallback_kv_bits, env_fallback_kv_group_size, env_fallback_kv_quant_scheme,
    env_fallback_kv_skip_last_layer, env_fallback_lang_bias,
    env_fallback_lang_bias_include_byte_fragments, env_fallback_log_file,
    env_fallback_models_autoload, env_fallback_prompt_cache_capacity_bytes,
    env_fallback_prompt_cache_enabled, env_fallback_prompt_cache_max_entries,
    env_fallback_prompt_cache_min_prefix, env_fallback_prompt_cache_snapshot_capacity_bytes,
    env_fallback_prompt_cache_snapshot_max_entries, env_fallback_prompt_cache_snapshot_ttl,
    env_fallback_prompt_cache_ttl, env_fallback_reasoning_budget, env_fallback_reranker_model,
    env_fallback_settings_endpoint, env_fallback_ubatch_size, env_fallback_value_less_server_flags,
    kv_mode_for_batch, long_cli_flag_in, long_cli_flag_was_set, resolve_batch_kv_quant_config,
    resolve_compat_toggle, resolve_kv_cache_mode, resolve_n_parallel, resolve_n_parallel_for_model,
};
pub use config::{
    DEFAULT_KV_ADMISSION_WATERMARK, MAX_KV_ADMISSION_WATERMARK, clamp_kv_admission_watermark,
    parse_kv_admission_watermark,
};
pub use config::{
    DecodeStorageBackend, LiveSettings, PipelineParallelRuntimeConfig, PreemptionPolicy,
    ReasoningAliasField, RemotePipelineStageConfig, ServerConfig, ServerGenerateOptions,
};
pub use cors::{CorsPolicy, OriginPolicy};
pub use media::{
    DEFAULT_MAX_IMAGE_DECODE_ALLOC_BYTES, DEFAULT_MAX_IMAGE_HEIGHT, DEFAULT_MAX_IMAGE_PAYLOAD_SIZE,
    DEFAULT_MAX_IMAGE_WIDTH, DEFAULT_MAX_IMAGES_PER_REQUEST, DEFAULT_MAX_VIDEO_DECODE_BYTES,
    INKLING2_AUDIO_REFUSAL, ImageInputLimits, configure_media_admission, media_admission_disabled,
};
pub(crate) use media::{
    current_image_input_limits, is_combined_video_audio_rejection, media_capability_rejection,
};
pub use media_net::{
    configure_media_nat64_prefixes_from_env, configure_private_media_urls,
    private_media_urls_allowed_from_env,
};
pub use model_provider::{GenerationResult, ModelProvider, WORKER_EXIT_TIMEOUT};
pub use model_source::{
    LLAMA_ARG_OFFLINE, LlamaModelSourceArgs, ResolvedModelSource, env_fallback_offline,
    parse_hf_repo, parse_model_aliases, resolve_llama_model_source, resolve_sole_model_mode,
    superseded_model_notice,
};
pub use prompt_cache::{
    ApcBlockHash, ApcConfig, ApcHashAlgo, BlockHashChain, CacheEntry, DEFAULT_APC_BLOCK_SIZE,
    HYBRID_SSM_MODEL_TYPES, InsertError as PromptCacheInsertError, MultimodalDigest,
    PromptCacheConfig, PromptCacheKey, PromptCacheStats, PromptCacheStore, detect_hybrid_ssm,
    detect_hybrid_ssm_from_path, is_hybrid_ssm_model_type, multimodal_digest,
    multimodal_digest_from_vecs,
};
pub use reasoning_format::{ReasoningFormat, ShapedResponse, shape_response};
pub use speculative_dispatch::{SpeculativeDispatch, SpeculativeDispatchError};
pub use startup::{
    MIN_PARALLEL_CONTEXT_SIZE, ServerDistributedFlags, ServerStartupConfig,
    effective_parallel_context_slots, ensure_chat_template_is_not_a_builtin_name,
    is_b10621_builtin_chat_template, resolve_loop_detection_env, resolve_parallel_context_size,
    start_server,
};
pub use startup_notice::{StartupNotice, StartupNoticeLevel};
pub use state::{AppState, BatchMetrics, Metrics, ModelMediaSupport};

#[cfg(test)]
mod cache_salt_debug_tests;

#[cfg(test)]
mod cache_salt_request_tests;

#[cfg(test)]
mod got_chat_template_tests;

#[cfg(test)]
mod plamo2_vl_chat_template_tests;

#[cfg(test)]
mod unlimited_ocr_chat_template_tests;

#[cfg(test)]
mod minicpm_chat_template_tests;

#[cfg(test)]
mod image_geometry_route_tests;

#[cfg(test)]
mod llama_compat_tests;

#[cfg(test)]
mod llmjp_chat_template_tests;

#[cfg(test)]
mod max_tokens_route_tests;

#[cfg(test)]
mod muse_glimmer_15_template_tests;
#[cfg(test)]
mod muse_glimmer_template_tests;

#[cfg(test)]
mod nemotron_cascade3_template_tests;

#[cfg(test)]
mod qwen4_moe_chat_tests;

#[cfg(test)]
mod reasoning_effort_tests;

#[cfg(test)]
mod k2_horizon_reasoning_tests;

#[cfg(test)]
mod hy_v4_reasoning_tests;

#[cfg(test)]
mod store_budget_tests;

#[cfg(test)]
mod responses_input_parts_tests;

#[cfg(test)]
mod responses_compaction_tests;

#[cfg(test)]
mod muse_atem_roundtrip_tests;

#[cfg(test)]
mod muse_atem_stream_support;

#[cfg(test)]
mod muse_atem_stream_chat_tests;

#[cfg(test)]
mod muse_atem_stream_responses_tests;

#[cfg(test)]
mod muse_atem_stream_anthropic_tests;
