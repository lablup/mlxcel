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

use std::path::PathBuf;

use super::{
    DecodeStorageBackend, MAX_KV_SIZE_MIN, ServerStartupInput, env_fallback_cache_type_k,
    env_fallback_cache_type_v, env_fallback_kv_bits, env_fallback_kv_group_size,
    env_fallback_kv_quant_scheme, env_fallback_kv_skip_last_layer, env_fallback_settings_endpoint,
    resolve_compat_toggle, resolve_kv_cache_mode, resolve_max_kv_size,
    resolve_max_num_batched_tokens, resolve_prefill_chunk_size, resolve_seed,
};
use crate::lang_bias::LangBiasCliArgs;
// Tests that mutate env vars (via `EnvGuard` or directly) must acquire the
// crate-wide `ENV_LOCK` *before* the guard so the lock outlives the
// guard's `Drop` (which calls `remove_var`). — a per-module
// lock would race with env mutations in unrelated modules of the same
// test binary.
use crate::test_support::env_lock::env_lock;

fn sample_input() -> ServerStartupInput {
    ServerStartupInput {
        sleep_idle_seconds: -1,
        context_compat: Default::default(),
        slot_compat: Default::default(),
        chat_compat: Default::default(),
        reasoning_alias_field: Default::default(),
        model_path: PathBuf::from("models/foo"),
        model_store_root: None,
        adapter_path: Some(PathBuf::from("adapters/bar")),
        lora: None,
        lora_scaled: None,
        lora_init_without_apply: false,
        lora_fuse: false,
        model_alias: Some("alias".to_string()),
        host: "127.0.0.1".to_string(),
        port: 8080,
        api_keys: vec!["secret".to_string()],
        api_key_files: vec![PathBuf::from("api.key")],
        n_parallel: 2,
        parallel_auto: false,
        ctx_size: 4096,
        n_predict: 256,
        timeout: 3600,
        timeout_was_set: false,
        decode_timeout: 600,
        stall_timeout: 0,
        decode_timeout_was_set: false,
        shutdown_timeout: 30,
        api_prefix: String::new(),
        webui_enabled: false,
        mcp: None,
        sse_ping_interval: 30,
        threads_http: -1,
        reuse_port: false,
        ssl_cert_file: None,
        ssl_key_file: None,
        cors_origins: "*".to_string(),
        startup_notices: Vec::new(),
        cors_methods: "GET, POST, DELETE, OPTIONS".to_string(),
        cors_headers: "*".to_string(),
        cors_credentials: true,
        no_cors_credentials: false,
        draft_model_path: Some(PathBuf::from("models/draft")),
        draft_max: 8,
        // speculative-decoding selector flags default off
        // (None = auto-detect at dispatch time when a drafter is set).
        draft_kind: None,
        draft_block_size: None,
        prompt_lookup_max_batch:
            crate::server::speculative_dispatch::DEFAULT_PROMPT_LOOKUP_MAX_BATCH,
        max_batch_size: Some(4),
        max_queue_depth: Some(32),
        audio_queue_depth: 8,
        audio_request_timeout_secs: 120,
        embedding_model_path: None,
        image_model_path: None,
        music_model_path: None,
        music_load_options: crate::musicgen::MusicLoadOptions::default(),
        music_request_timeout_secs: 1800,
        embedding_batch_size: 16,
        embedding_max_length: None,
        embedding_queue_depth: 8,
        embedding_request_timeout_secs: 120,
        reranker_model_path: None,
        rerank_batch_size: 0,
        decision_model_path: None,
        prefill_chunk_size: None,
        prefill_grant_interval: None,
        max_num_batched_tokens: None,
        batch_size: None,
        ubatch_size: None,
        enable_preemption: false,
        preemption_policy: "longest-first".to_string(),
        no_batch: false,
        max_batch_prefill: 1,
        max_batch_prefill_tokens: None,
        decode_storage_backend: None,
        chat_template: Some("{{ prompt }}".to_string()),
        chat_template_file: Some(PathBuf::from("chat.jinja")),
        slots: true,
        no_slots: false,
        props: true,
        metrics: true,
        settings: false,
        slot_save_path: None,
        router_models_dir: None,
        models_max: 4,
        models_autoload: true,
        models_preset: None,
        tags: None,
        warmup: true,
        no_warmup: false,
        temperature: 0.8,
        temperature_was_set: false,
        top_k: 40,
        top_k_was_set: false,
        top_p: 0.9,
        top_p_was_set: false,
        min_p_was_set: false,
        min_p: 0.1,
        typical_p: 1.0,
        top_n_sigma: -1.0,
        xtc_probability: 0.0,
        xtc_threshold: 0.1,
        ignore_eos: false,
        reverse_prompt: Vec::new(),
        samplers: None,
        sampler_seq: None,
        seed: 42,
        repeat_last_n: 64,
        repeat_penalty: 1.1,
        repeat_penalty_was_set: true,
        repeat_last_n_was_set: true,
        presence_penalty: 0.2,
        presence_penalty_was_set: true,
        frequency_penalty: 0.3,
        dry_multiplier: 0.4,
        dry_base: 1.75,
        dry_allowed_length: 2,
        dry_penalty_last_n: -1,
        dry_sequence_breakers: vec!["\n".to_string()],
        grammar_source: None,
        mirostat: 0,
        mirostat_tau: 5.0,
        mirostat_eta: 0.1,
        dynatemp_range: 0.0,
        dynatemp_exponent: 1.0,
        adaptive_target: -1.0,
        adaptive_decay: 0.9,
        logit_bias: Vec::new(),
        verbose: true,
        log_disable: false,
        log_file: Some(PathBuf::from("server.log")),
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
        cluster_discovery_target: std::net::IpAddr::V4(std::net::Ipv4Addr::BROADCAST),
        cluster_control_addr: None,
        cluster_config_out: None,
        cluster_secret_file: None,
        dry_run: false,
        tp_size: 1,
        tp_moe_mode: "expert_parallel".to_string(),
        tp_embedding_mode: "replicated".to_string(),
        tp_lm_head_mode: "replicated".to_string(),
        vision_cache_size: 20,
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
        reasoning_budget: -1,
        chat_template_kwargs: None,
        // prompt-cache knobs — use defaults for the helper.
        prompt_cache_enabled: true,
        prompt_cache_capacity_bytes: None,
        prompt_cache_max_entries: None,
        prompt_cache_ttl_seconds: None,
        prompt_cache_min_prefix: None,
        prompt_cache_snapshot_capacity_bytes: None,
        prompt_cache_snapshot_max_entries: None,
        prompt_cache_snapshot_ttl_seconds: None,
        // APC knobs — the fixture keeps APC off so existing whole-prefix
        // expectations stay exact (the serve binaries default it ON).
        apc_enabled: false,
        apc_block_size: None,
        apc_num_blocks: None,
        apc_hash: None,
        // KV cache type split flags — default to None (FP16).
        cache_type_k: None,
        cache_type_v: None,
        kv_cache_mode_legacy: None,
        mla_latent_quant: None,
        // continuous-batching KV quantization knobs (off by default).
        kv_bits: 0,
        kv_group_size: mlxcel_core::cache::DEFAULT_KV_GROUP_SIZE,
        kv_quant_scheme: None,
        kv_skip_last_layer: true,
        // max KV cache size (0 = unbounded, the default).
        max_kv_size: 0,
        // paged KV pool block-budget directive (None = unbounded, the default).
        kv_cache_budget: None,
        kv_admission_watermark: None,
        gpu_memory_utilization: None,
        // experimental VLM prefix-cache toggle off in tests (#124 step c).
        enable_vlm_prefix_cache: false,
        // external prefix tier off in tests (#3699).
        external_prefix: Default::default(),
        // CORS allow-list unset in tests (#244): permissive default.
        allowed_origins: Vec::new(),
        // Responses API store defaults.
        responses_store_max_entries: 1024,
        responses_store_max_bytes:
            crate::server::responses_store::DEFAULT_RESPONSES_STORE_MAX_BYTES,
        responses_store_ttl_secs: 3600,
        responses_background_max_jobs:
            crate::server::responses_store::DEFAULT_RESPONSES_BACKGROUND_MAX_JOBS,
        responses_background_ephemeral_ttl_secs:
            crate::server::responses_store::DEFAULT_RESPONSES_BACKGROUND_EPHEMERAL_TTL_SECS,
        responses_background_event_log_bytes:
            crate::server::responses_store::DEFAULT_RESPONSES_BACKGROUND_EVENT_LOG_BYTES,
        conversation_store_max_entries: 256,
        conversation_store_max_bytes:
            crate::server::conversation_store::DEFAULT_CONVERSATION_STORE_MAX_BYTES,
        conversation_store_ttl_secs: 3600,
        // Surgery config path defaults to None for baseline-path tests.
        #[cfg(feature = "surgery")]
        surgery_config_path: None,
        // serve-level diffusion knobs (#217 phase 3): engine defaults in tests.
        max_denoising_steps: None,
        diffusing_interval: 1,
        diffusion_sampler: "entropy-bound".to_string(),
        diffusion_threshold: None,
        nld_generation_mode: None,
        nld_diffusion: crate::server::nld_serve::NldServeOptions::default(),
        rope: crate::cli::rope_args::RopeOverrideArgs::default(),
        cache_compat: crate::cli::cache_args::CacheCompatArgs::default(),
        infill: crate::cli::infill_args::InfillArgs::default(),
        embedding_compat: crate::cli::embedding_compat_args::EmbeddingCompatArgs::default(),
    }
}

#[test]
fn resolve_compat_toggle_honors_disable_override() {
    assert!(resolve_compat_toggle(true, false));
    assert!(!resolve_compat_toggle(true, true));
    assert!(!resolve_compat_toggle(false, false));
}

#[test]
fn resolve_seed_folds_into_b10621s_uint32_seed_space() {
    use super::parse_seed_arg;
    assert_eq!(
        parse_seed_arg("18446744073709551615").unwrap(),
        u64::MAX as i128
    );
    assert!(
        parse_seed_arg("18446744073709551616").is_err(),
        "beyond stoul's domain"
    );
    assert_eq!(
        resolve_seed(parse_seed_arg("-2").unwrap()),
        Some(4_294_967_294)
    );
    // #1485: b10621 parses --seed with std::stoul into a uint32, so every
    // value wraps modulo 2^32 and only the folded sentinel 0xFFFF_FFFF
    // (spelled -1, or 4294967295 outright) draws a random seed; -2 is the
    // DETERMINISTIC seed 4294967294.
    assert_eq!(resolve_seed(-1), None);
    assert_eq!(resolve_seed(7), Some(7));
    assert_eq!(resolve_seed(-2), Some(4_294_967_294));
    assert_eq!(resolve_seed(4_294_967_295), None);
    assert_eq!(resolve_seed(4_294_967_296), Some(0));
}

#[test]
fn mirostat_flag_is_validated_to_the_declared_domain() {
    use super::resolve_mirostat;
    assert_eq!(resolve_mirostat(0).unwrap(), 0);
    assert_eq!(resolve_mirostat(2).unwrap(), 2);
    let err = resolve_mirostat(3).expect_err("b10621 aborts on 3; mlxcel refuses at startup");
    assert!(err.to_string().contains("--mirostat 3"), "{err}");
}

#[test]
fn adaptive_decay_flag_clamps_to_upstreams_domain() {
    use super::sanitize_adaptive_decay;
    assert_eq!(sanitize_adaptive_decay(0.5, &mut Vec::new()), 0.5);
    assert_eq!(sanitize_adaptive_decay(1.5, &mut Vec::new()), 0.99);
    assert_eq!(sanitize_adaptive_decay(-0.5, &mut Vec::new()), 0.0);
    assert_eq!(sanitize_adaptive_decay(f32::NAN, &mut Vec::new()), 0.9);
}

#[test]
fn logit_bias_flag_parses_the_token_sign_bias_form() {
    use super::parse_logit_bias_flags;
    let parsed = parse_logit_bias_flags(&[
        "15043+1".to_string(),
        "15043-1.5".to_string(),
        "-5+2".to_string(),
    ])
    .expect("the documented forms parse");
    assert_eq!(parsed, vec![(15043, 1.0), (15043, -1.5), (-5, 2.0)]);
    let err = parse_logit_bias_flags(&["nonsense".to_string()])
        .expect_err("a malformed value fails startup by name");
    assert!(err.to_string().contains("nonsense"), "{err}");
}

#[test]
fn settings_cli_startup_config_defaults_off_and_propagates_enablement() {
    let default = sample_input()
        .into_startup_config()
        .expect("default startup config");
    assert!(
        !default.enable_settings,
        "the settings endpoint must default off"
    );

    let mut input = sample_input();
    input.settings = true;
    let enabled = input.into_startup_config().expect("enabled startup config");
    assert!(
        enabled.enable_settings,
        "the startup config must retain settings enablement"
    );
}

#[test]
fn kv_unified_defaults_on_only_for_auto_parallel_without_explicit_batch_size() {
    let mut input = sample_input();
    input.parallel_auto = true;
    input.max_batch_size = None;
    let startup = input.into_startup_config().expect("auto startup config");
    assert!(startup.kv_unified);

    let mut explicit_parallel = sample_input();
    explicit_parallel.parallel_auto = false;
    explicit_parallel.max_batch_size = None;
    let startup = explicit_parallel
        .into_startup_config()
        .expect("explicit parallel startup config");
    assert!(!startup.kv_unified);

    let mut explicit_batch = sample_input();
    explicit_batch.parallel_auto = true;
    explicit_batch.max_batch_size = Some(4);
    let startup = explicit_batch
        .into_startup_config()
        .expect("explicit max batch startup config");
    assert!(!startup.kv_unified);
}

#[test]
fn kv_unified_startup_flags_override_the_auto_default() {
    let mut explicit_on = sample_input();
    explicit_on.parallel_auto = false;
    explicit_on.max_batch_size = Some(4);
    explicit_on.slot_compat.kv_unified = Some(true);
    let startup = explicit_on
        .into_startup_config()
        .expect("explicit unified startup config");
    assert!(startup.kv_unified);

    let mut explicit_off = sample_input();
    explicit_off.parallel_auto = true;
    explicit_off.max_batch_size = None;
    explicit_off.slot_compat.no_kv_unified = true;
    let startup = explicit_off
        .into_startup_config()
        .expect("explicit split startup config");
    assert!(!startup.kv_unified);
}

/// The #1438 migration guard, recorded as a `by_design` divergence on the
/// manifest's `--models-dir` entry: the flag now selects b10621 router-mode
/// model discovery and can no longer double as the mlxcel model-store root,
/// so combining it with a model argument fails startup with the map to
/// `--model-store-root`, where b10621 accepts the flag as inert outside
/// router mode. Honoring either meaning silently would change behavior under
/// an operator's feet.
#[test]
fn models_dir_with_a_model_argument_fails_startup_with_the_migration_map() {
    let mut input = sample_input();
    input.router_models_dir = Some(PathBuf::from("models"));
    let err = input
        .into_startup_config()
        .expect_err("--models-dir plus a model argument must fail startup");
    let message = err.to_string();
    assert!(message.contains("--models-dir"), "{message}");
    assert!(message.contains("--model-store-root"), "{message}");
    assert!(message.contains("MLXCEL_MODELS_DIR"), "{message}");
}

#[test]
fn into_startup_config_normalizes_edge_only_flags() {
    let mut input = sample_input();
    input.no_slots = true;
    input.no_warmup = true;
    input.seed = -1;

    let startup = input.into_startup_config().expect("valid startup input");

    assert!(!startup.enable_slots);
    assert!(!startup.warmup);
    assert_eq!(startup.seed, None);
    assert_eq!(startup.adapter_path, Some(PathBuf::from("adapters/bar")));
    assert_eq!(
        startup.draft_model_path,
        Some(PathBuf::from("models/draft"))
    );
    assert_eq!(startup.log_file, Some(PathBuf::from("server.log")));
}

#[test]
fn into_startup_config_propagates_reasoning_alias_field() {
    let mut input = sample_input();
    input.reasoning_alias_field = crate::server::ReasoningAliasField::None;

    let startup = input.into_startup_config().expect("valid startup input");
    assert_eq!(
        startup.reasoning_alias_field,
        crate::server::ReasoningAliasField::None
    );
}

#[test]
fn into_startup_config_propagates_image_limits() {
    let mut input = sample_input();
    input.max_image_payload_size = 8192;
    input.max_images_per_request = 4;
    input.max_image_width = 4096;
    input.max_image_height = 2048;
    input.max_image_decode_alloc_bytes = 64 * 1024 * 1024;

    let startup = input.into_startup_config().expect("valid startup input");
    assert_eq!(startup.max_image_payload_size, 8192);
    assert_eq!(startup.max_images_per_request, 4);
    assert_eq!(startup.max_image_width, 4096);
    assert_eq!(startup.max_image_height, 2048);
    assert_eq!(startup.max_image_decode_alloc_bytes, 64 * 1024 * 1024);
}

#[test]
fn into_startup_config_propagates_max_video_decode_bytes() {
    // Issue #3879: the budget must reach `start_server`, which installs it.
    let mut input = sample_input();
    input.max_video_decode_bytes = 512 * 1024 * 1024;
    let startup = input.into_startup_config().expect("valid startup input");
    assert_eq!(startup.max_video_decode_bytes, 512 * 1024 * 1024);
    let startup = sample_input()
        .into_startup_config()
        .expect("valid startup input");
    assert_eq!(
        startup.max_video_decode_bytes,
        crate::server::DEFAULT_MAX_VIDEO_DECODE_BYTES
    );
}

#[test]
fn into_startup_config_propagates_video_frame_knobs() {
    // Issue #2399: both knobs must survive the `ServerStartupInput` ->
    // `ServerStartupConfig` hop, or the worker-side video decode helpers would
    // only ever see the defaults.
    let mut input = sample_input();
    input.video_num_frames = Some(24);
    input.video_min_frames = Some(12);

    let startup = input.into_startup_config().expect("valid startup input");
    assert_eq!(startup.video_num_frames, Some(24));
    assert_eq!(startup.video_min_frames, Some(12));

    // An unflagged front stays a no-op rather than resolving to a count.
    let startup = sample_input()
        .into_startup_config()
        .expect("valid startup input");
    assert_eq!(startup.video_num_frames, None);
    assert_eq!(startup.video_min_frames, None);
}

#[test]
fn resolve_prefill_chunk_size_batch_size_alias_takes_effect() {
    let r = resolve_prefill_chunk_size(None, Some(1024), None);
    assert_eq!(r.explicit, Some(1024));
    assert!(!r.batch_size_conflict);
    assert!(!r.ubatch_size_provided);
}

#[test]
fn resolve_prefill_chunk_size_explicit_prefill_wins_with_conflict() {
    let r = resolve_prefill_chunk_size(Some(2048), Some(1024), None);
    assert_eq!(r.explicit, Some(2048));
    assert!(r.batch_size_conflict);
}

#[test]
fn resolve_prefill_chunk_size_no_batch_size_returns_prefill() {
    let r = resolve_prefill_chunk_size(Some(768), None, None);
    assert_eq!(r.explicit, Some(768));
    assert!(!r.batch_size_conflict);
}

#[test]
fn resolve_prefill_chunk_size_ubatch_sets_provided_flag() {
    let r = resolve_prefill_chunk_size(None, None, Some(256));
    assert!(r.ubatch_size_provided);
    assert_eq!(
        r.explicit,
        mlxcel_core::prefill_plan::prefill_chunk_override()
    );
}

#[test]
fn resolve_prefill_chunk_size_both_same_value_no_conflict() {
    let r = resolve_prefill_chunk_size(Some(1024), Some(1024), None);
    assert_eq!(r.explicit, Some(1024));
    assert!(!r.batch_size_conflict);
}

#[test]
fn into_startup_config_propagates_no_batch_flag() {
    let mut input = sample_input();
    input.no_batch = true;

    let startup = input.into_startup_config().expect("valid startup input");
    assert!(startup.no_batch);

    let mut input2 = sample_input();
    input2.no_batch = false;
    let startup2 = input2.into_startup_config().expect("valid startup input");
    assert!(!startup2.no_batch);
}

#[test]
fn into_startup_config_resolves_batch_size_alias() {
    let mut input = sample_input();
    input.batch_size = Some(1024);
    let startup = input.into_startup_config().expect("valid startup input");
    assert_eq!(startup.prefill_chunk_size, 1024);
    assert_eq!(startup.prefill_chunk_size_contended, 1024);
    assert!(!startup.batch_size_conflict);
    assert!(!startup.ubatch_size_provided);
}

#[test]
fn into_startup_config_detects_batch_size_conflict() {
    let mut input = sample_input();
    input.prefill_chunk_size = Some(2048);
    input.batch_size = Some(1024);
    input.ubatch_size = Some(64);
    let startup = input.into_startup_config().expect("valid startup input");
    assert_eq!(startup.prefill_chunk_size, 2048);
    assert_eq!(startup.prefill_chunk_size_contended, 2048);
    assert!(startup.batch_size_conflict);
    assert!(startup.ubatch_size_provided);
}

#[test]
fn into_startup_config_uses_adaptive_defaults_without_an_override() {
    const CHILD: &str = "MLXCEL_CLI_ADAPTIVE_PREFILL_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let startup = sample_input()
            .into_startup_config()
            .expect("valid startup input");
        assert_eq!(startup.prefill_chunk_size, 2048);
        assert_eq!(startup.prefill_chunk_size_contended, 512);
        return;
    }

    let output = std::process::Command::new(std::env::current_exe().expect("current test binary"))
        .args([
            "--exact",
            "server::cli_input::tests::into_startup_config_uses_adaptive_defaults_without_an_override",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .env_remove("MLXCEL_PREFILL_CHUNK")
        .env_remove("LLAMA_ARG_BATCH")
        .output()
        .expect("spawn isolated adaptive prefill test");
    assert!(
        output.status.success(),
        "isolated test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "isolated test did not run the exact case:\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[test]
fn into_startup_config_uses_env_prefill_override_in_a_fresh_process() {
    const CHILD: &str = "MLXCEL_CLI_PREFILL_CHUNK_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let startup = sample_input()
            .into_startup_config()
            .expect("valid startup input");
        assert_eq!(startup.prefill_chunk_size, 768);
        assert_eq!(startup.prefill_chunk_size_contended, 768);
        return;
    }

    let output = std::process::Command::new(std::env::current_exe().expect("current test binary"))
        .args([
            "--exact",
            "server::cli_input::tests::into_startup_config_uses_env_prefill_override_in_a_fresh_process",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .env("MLXCEL_PREFILL_CHUNK", "768")
        .output()
        .expect("spawn isolated CLI prefill override test");
    assert!(
        output.status.success(),
        "isolated test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "isolated test did not run the exact case:\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[test]
fn into_startup_config_propagates_pp_layers() {
    let mut input = sample_input();
    input.pp_layers = Some("0-15,16-31".to_string());
    let startup = input.into_startup_config().expect("valid startup input");
    assert_eq!(startup.pp_layers, Some("0-15,16-31".to_string()));
}

#[test]
fn into_startup_config_pp_layers_none_by_default() {
    let startup = sample_input()
        .into_startup_config()
        .expect("valid startup input");
    assert_eq!(startup.pp_layers, None);
}

#[test]
fn into_startup_config_propagates_pp_micro_batch_size() {
    let mut input = sample_input();
    input.pp_micro_batch_size = 4;
    let startup = input.into_startup_config().expect("valid startup input");
    assert_eq!(startup.pp_micro_batch_size, 4);
}

// -------------------------------------------------------------------------
// chat_template_kwargs normalization
// -------------------------------------------------------------------------

#[test]
fn into_startup_config_accepts_valid_chat_template_kwargs_json() {
    let mut input = sample_input();
    input.chat_template_kwargs = Some(r#"{"preserve_thinking": true}"#.to_string());
    let startup = input
        .into_startup_config()
        .expect("valid JSON object should succeed");
    let kwargs = startup
        .chat_template_kwargs
        .expect("non-empty kwargs should materialize");
    assert!(kwargs.preserve_thinking());
}

#[test]
fn into_startup_config_rejects_malformed_chat_template_kwargs_json() {
    let mut input = sample_input();
    input.chat_template_kwargs = Some("{not-json".to_string());
    let err = input
        .into_startup_config()
        .expect_err("malformed JSON must error at startup");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("chat-template-kwargs"),
        "error should reference the flag, got: {msg}"
    );
}

#[test]
fn into_startup_config_rejects_non_object_chat_template_kwargs_json() {
    let mut input = sample_input();
    input.chat_template_kwargs = Some("[true]".to_string());
    let err = input
        .into_startup_config()
        .expect_err("arrays must be rejected at startup");
    let msg = format!("{err:#}");
    assert!(msg.contains("chat-template-kwargs"));
    assert!(
        msg.contains("object"),
        "error should mention object, got: {msg}"
    );
}

#[test]
fn into_startup_config_empty_chat_template_kwargs_leaves_only_the_default() {
    // `--reasoning-preserve` is on by default (#4562).
    let default_kwargs = serde_json::Map::from_iter([(
        "preserve_reasoning".to_string(),
        serde_json::Value::Bool(true),
    )]);
    let mut input = sample_input();
    input.chat_template_kwargs = Some("".to_string());
    let startup = input
        .into_startup_config()
        .expect("empty string is a valid no-op");
    assert_eq!(
        startup.chat_template_kwargs.expect("resolved").as_map(),
        &default_kwargs
    );

    let mut input = sample_input();
    input.chat_template_kwargs = Some("{}".to_string());
    let startup = input
        .into_startup_config()
        .expect("empty JSON object is a valid no-op");
    assert_eq!(
        startup.chat_template_kwargs.expect("resolved").as_map(),
        &default_kwargs
    );
}

// -------------------------------------------------------------------------
// B7 — LLAMA_ARG_LANG_BIAS env-var fallback tests (plan §6.4)
//
// Each test manages the env var explicitly (set + cleanup) and delegates to a
// helper that calls `env_fallback_lang_bias` directly, keeping the env
// mutation inside each test's stack frame for clarity.
//
// NOTE: Rust test threads share a process, so env-var mutations must be
// cleaned up regardless of test outcome. These tests run in-process and are
// intentionally structured to be self-contained.
// -------------------------------------------------------------------------

/// Helper that cleans up `LLAMA_ARG_LANG_BIAS` at drop time.
struct EnvGuard(&'static str);

impl EnvGuard {
    fn set(key: &'static str, value: &str) -> Self {
        // SAFETY: callers acquire `env_lock()` before constructing this guard
        // (see the `let _env_guard = env_lock();` lines in each test), so only
        // one thread mutates the process environment at a time.
        #[allow(unsafe_code)]
        unsafe {
            std::env::set_var(key, value);
        }
        EnvGuard(key)
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: same env_lock serialization as in `set`; the lock guard is
        // dropped after this guard, so the lock still covers `remove_var`.
        #[allow(unsafe_code)]
        unsafe {
            std::env::remove_var(self.0);
        }
    }
}

#[test]
fn settings_cli_env_fallback_accepts_numeric_one() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_ENABLE_SETTINGS_ENDPOINT", "1");

    let mut enabled = false;
    env_fallback_settings_endpoint(&mut enabled, false, &mut Vec::new());
    assert!(
        enabled,
        "MLXCEL_ENABLE_SETTINGS_ENDPOINT=1 must enable the endpoint"
    );
}

#[test]
fn settings_cli_explicit_cli_value_wins_over_env() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_ENABLE_SETTINGS_ENDPOINT", "0");

    let mut enabled = true;
    env_fallback_settings_endpoint(&mut enabled, true, &mut Vec::new());
    assert!(
        enabled,
        "an explicit --settings must win over the env value"
    );
}

/// B7 acceptance test: only `LLAMA_ARG_LANG_BIAS` is set (no CLI flag) →
/// the env value flows into `LangBiasCliArgs.lang_bias` and resolves to the
/// expected `LangBiasConfig`.
#[test]
fn env_var_feeds_parser() {
    use super::env_fallback_lang_bias;
    use crate::lang_bias::parse_lang_bias_entries;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_LANG_BIAS", "ja=-inf,zh=-5");

    let mut args = LangBiasCliArgs::default(); // lang_bias = None (no CLI flag)
    env_fallback_lang_bias(&mut args, &mut Vec::new());

    // The env var value should now be in args.lang_bias.
    assert_eq!(
        args.lang_bias.as_deref(),
        Some("ja=-inf,zh=-5"),
        "env var value should be copied into lang_bias when CLI flag is absent"
    );

    // Resolve to a LangBiasConfig and verify the bias_set matches the expected pairs.
    let config = args.resolve().unwrap().unwrap();
    let expected = parse_lang_bias_entries("ja=-inf,zh=-5").unwrap();
    assert_eq!(
        config.bias_set.ordered.len(),
        expected.ordered.len(),
        "resolved bias_set should have the same number of entries as the env var"
    );
    for (i, ((got_lang, got_bias), (exp_lang, exp_bias))) in config
        .bias_set
        .ordered
        .iter()
        .zip(expected.ordered.iter())
        .enumerate()
    {
        assert_eq!(
            got_lang, exp_lang,
            "entry {i}: language code mismatch (got {got_lang:?}, expected {exp_lang:?})"
        );
        // Use exact equality for f32 since both come from the same parse path.
        assert_eq!(
            got_bias, exp_bias,
            "entry {i}: bias mismatch (got {got_bias}, expected {exp_bias})"
        );
    }
}

/// B7 acceptance test: `LLAMA_ARG_LANG_BIAS` is set without any CLI flag →
/// resolves to the env-var config.
#[test]
fn env_without_cli_parses() {
    use super::env_fallback_lang_bias;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_LANG_BIAS", "ko=+5");

    let mut args = LangBiasCliArgs::default();
    env_fallback_lang_bias(&mut args, &mut Vec::new());

    assert_eq!(
        args.lang_bias.as_deref(),
        Some("ko=+5"),
        "env var value should be present when CLI flag is absent"
    );

    let config = args.resolve().unwrap().unwrap();
    assert_eq!(config.bias_set.ordered.len(), 1);
    use mlxcel_core::lang_analyzer::LanguageCode;
    assert_eq!(config.bias_set.ordered[0].0, LanguageCode::Ko);
    assert_eq!(config.bias_set.ordered[0].1, 5.0_f32);
}

/// B7 acceptance test: both CLI `--lang-bias ja=-inf` and env
/// `LLAMA_ARG_LANG_BIAS=ko=+5` are set → CLI wins (env is ignored) and an
/// INFO-level log message is emitted.
///
/// The log message is emitted via `tracing::info!` which writes to the
/// subscriber registered for the current thread; we verify that the CLI value
/// is kept without attempting to capture the log output (subscriber setup is
/// out of scope for a unit test).
#[test]
fn cli_overrides_env() {
    use super::env_fallback_lang_bias;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_LANG_BIAS", "ko=+5");

    // Simulate CLI providing `--lang-bias ja=-inf`.
    let mut args = LangBiasCliArgs {
        lang_bias: Some("ja=-inf".to_owned()),
        ..Default::default()
    };

    env_fallback_lang_bias(&mut args, &mut Vec::new());

    // CLI value must be preserved; env var must NOT overwrite it.
    assert_eq!(
        args.lang_bias.as_deref(),
        Some("ja=-inf"),
        "CLI --lang-bias should take precedence over LLAMA_ARG_LANG_BIAS env var"
    );

    let config = args.resolve().unwrap().unwrap();
    assert_eq!(config.bias_set.ordered.len(), 1);
    use mlxcel_core::lang_analyzer::LanguageCode;
    assert_eq!(config.bias_set.ordered[0].0, LanguageCode::Ja);
    assert_eq!(config.bias_set.ordered[0].1, f32::NEG_INFINITY);
}

// -------------------------------------------------------------------------
// LLAMA_ARG_LANG_BIAS_INCLUDE_BYTE_FRAGMENTS env-var fallback
//
// Mirrors the B7 tests above. The env-var fallback for the byte-fragment
// opt-in is permissive about truthiness (accepts `true`/`false`/`1`/`0`) and
// respects CLI precedence.
// -------------------------------------------------------------------------

/// Env var set without CLI flag → `include_byte_fragments` is flipped to `true`.
#[test]
fn byte_fragments_env_var_feeds_flag_true() {
    use super::env_fallback_lang_bias_include_byte_fragments;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_LANG_BIAS_INCLUDE_BYTE_FRAGMENTS", "true");

    let mut args = LangBiasCliArgs::default();
    assert!(
        !args.include_byte_fragments,
        "default must be false before fallback runs"
    );
    env_fallback_lang_bias_include_byte_fragments(&mut args, &mut Vec::new());
    assert!(
        args.include_byte_fragments,
        "truthy env var must flip include_byte_fragments to true"
    );
}

/// Env var supports `1` / `0` forms too.
#[test]
fn byte_fragments_env_var_accepts_numeric_forms() {
    use super::env_fallback_lang_bias_include_byte_fragments;

    let _env_guard = env_lock();
    // `1` → true
    {
        let _guard = EnvGuard::set("LLAMA_ARG_LANG_BIAS_INCLUDE_BYTE_FRAGMENTS", "1");
        let mut args = LangBiasCliArgs::default();
        env_fallback_lang_bias_include_byte_fragments(&mut args, &mut Vec::new());
        assert!(args.include_byte_fragments, "`1` must parse as true");
    }
    // `0` → false → no flip when CLI was already false.
    {
        let _guard = EnvGuard::set("LLAMA_ARG_LANG_BIAS_INCLUDE_BYTE_FRAGMENTS", "0");
        let mut args = LangBiasCliArgs::default();
        env_fallback_lang_bias_include_byte_fragments(&mut args, &mut Vec::new());
        assert!(
            !args.include_byte_fragments,
            "`0` must keep include_byte_fragments=false"
        );
    }
}

/// CLI `--lang-bias-include-byte-fragments` beats the env var.
#[test]
fn byte_fragments_cli_overrides_env() {
    use super::env_fallback_lang_bias_include_byte_fragments;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_LANG_BIAS_INCLUDE_BYTE_FRAGMENTS", "false");

    // CLI already set include_byte_fragments=true.
    let mut args = LangBiasCliArgs {
        include_byte_fragments: true,
        ..Default::default()
    };
    env_fallback_lang_bias_include_byte_fragments(&mut args, &mut Vec::new());
    assert!(
        args.include_byte_fragments,
        "CLI --lang-bias-include-byte-fragments must win against env 'false'"
    );
}

/// Unparseable env var is ignored (warn-and-drop), leaving CLI default.
#[test]
fn byte_fragments_env_var_unparseable_is_ignored() {
    use super::env_fallback_lang_bias_include_byte_fragments;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_LANG_BIAS_INCLUDE_BYTE_FRAGMENTS", "maybe");

    let mut args = LangBiasCliArgs::default();
    env_fallback_lang_bias_include_byte_fragments(&mut args, &mut Vec::new());
    assert!(
        !args.include_byte_fragments,
        "unparseable env var must leave the CLI default (false) in place"
    );
}

// -------------------------------------------------------------------------
// prompt-cache CLI/env config tests
// -------------------------------------------------------------------------

/// Default construction of `ServerStartupInput` with prompt-cache defaults
/// produces `PromptCacheConfig::default()` after normalization.
#[test]
fn prompt_cache_defaults_round_trip_through_into_startup_config() {
    use crate::server::prompt_cache::PromptCacheConfig;

    let input = sample_input();
    let startup = input.into_startup_config().expect("valid input");

    let expected = PromptCacheConfig::default();
    assert_eq!(startup.prompt_cache.enabled, expected.enabled);
    assert_eq!(startup.prompt_cache.capacity_bytes, expected.capacity_bytes);
    assert_eq!(startup.prompt_cache.max_entries, expected.max_entries);
    assert_eq!(startup.prompt_cache.ttl, expected.ttl);
    assert_eq!(
        startup.prompt_cache.min_prefix_tokens,
        expected.min_prefix_tokens
    );
}

#[test]
fn store_byte_budgets_round_trip_through_into_startup_config() {
    let mut input = sample_input();
    input.responses_store_max_bytes = 12_345;
    input.conversation_store_max_bytes = 67_890;

    let startup = input.into_startup_config().expect("valid input");

    assert_eq!(startup.responses_store_max_bytes, 12_345);
    assert_eq!(startup.conversation_store_max_bytes, 67_890);
}

/// CLI-supplied capacity is propagated.
#[test]
fn prompt_cache_capacity_cli_overrides_default() {
    let mut input = sample_input();
    input.prompt_cache_capacity_bytes = Some(1024 * 1024 * 512); // 512 MiB

    let startup = input.into_startup_config().expect("valid input");
    assert_eq!(startup.prompt_cache.capacity_bytes, 1024 * 1024 * 512);
}

/// CLI-supplied max_entries is propagated.
#[test]
fn prompt_cache_max_entries_cli_overrides_default() {
    let mut input = sample_input();
    input.prompt_cache_max_entries = Some(256);

    let startup = input.into_startup_config().expect("valid input");
    assert_eq!(startup.prompt_cache.max_entries, 256);
}

/// CLI-supplied TTL is propagated.
#[test]
fn prompt_cache_ttl_cli_overrides_default() {
    let mut input = sample_input();
    input.prompt_cache_ttl_seconds = Some(600);

    let startup = input.into_startup_config().expect("valid input");
    assert_eq!(startup.prompt_cache.ttl.as_secs(), 600);
}

/// CLI-supplied min_prefix is propagated.
#[test]
fn prompt_cache_min_prefix_cli_overrides_default() {
    let mut input = sample_input();
    input.prompt_cache_min_prefix = Some(64);

    let startup = input.into_startup_config().expect("valid input");
    assert_eq!(startup.prompt_cache.min_prefix_tokens, 64);
}

/// The three snapshot-store knobs reach `PromptCacheConfig` from the CLI
/// fields, and each one is independent of the others (issue #1146).
#[test]
fn prompt_cache_snapshot_limits_cli_override_defaults() {
    let mut input = sample_input();
    input.prompt_cache_snapshot_capacity_bytes = Some(3 * 1024 * 1024 * 1024);
    input.prompt_cache_snapshot_max_entries = Some(64);
    input.prompt_cache_snapshot_ttl_seconds = Some(900);

    let startup = input.into_startup_config().expect("valid input");
    assert_eq!(
        startup.prompt_cache.snapshot_capacity_bytes,
        3 * 1024 * 1024 * 1024
    );
    assert!(
        startup.prompt_cache.snapshot_capacity_bytes_explicit,
        "CLI snapshot capacity must remain authoritative over model-aware startup defaults"
    );
    assert_eq!(startup.prompt_cache.snapshot_max_entries, 64);
    assert_eq!(startup.prompt_cache.snapshot_ttl.as_secs(), 900);
}

/// Leaving the snapshot knobs unset keeps the compiled-in defaults, and does
/// not disturb the sibling KV-cache budget.
#[test]
fn prompt_cache_snapshot_limits_default_when_unset() {
    use crate::server::prompt_cache::PromptCacheConfig;

    let startup = sample_input().into_startup_config().expect("valid input");
    assert_eq!(
        startup.prompt_cache.snapshot_capacity_bytes,
        PromptCacheConfig::DEFAULT_SNAPSHOT_CAPACITY_BYTES
    );
    assert!(
        !startup.prompt_cache.snapshot_capacity_bytes_explicit,
        "unset snapshot capacity is eligible for model-aware startup sizing"
    );
    assert_eq!(
        startup.prompt_cache.snapshot_max_entries,
        PromptCacheConfig::DEFAULT_SNAPSHOT_MAX_ENTRIES
    );
    assert_eq!(
        startup.prompt_cache.snapshot_ttl.as_secs(),
        PromptCacheConfig::DEFAULT_SNAPSHOT_TTL_SECONDS
    );
    assert_eq!(
        startup.prompt_cache.capacity_bytes,
        PromptCacheConfig::DEFAULT_CAPACITY_BYTES,
        "the snapshot budget is separate from the KV budget"
    );
}

/// Disabling via CLI produces `enabled = false` in the config.
#[test]
fn prompt_cache_disabled_cli_propagates_through() {
    let mut input = sample_input();
    input.prompt_cache_enabled = false;

    let startup = input.into_startup_config().expect("valid input");
    assert!(!startup.prompt_cache.enabled);
    assert!(!startup.prompt_cache.is_enabled());
}

/// `MLXCEL_PROMPT_CACHE_ENABLED=false` disables the cache.
#[test]
fn prompt_cache_enabled_env_var_sets_false() {
    use super::env_fallback_prompt_cache_enabled;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_ENABLED", "false");

    let mut enabled = true; // default
    env_fallback_prompt_cache_enabled(&mut enabled, false, &mut Vec::new());
    assert!(
        !enabled,
        "MLXCEL_PROMPT_CACHE_ENABLED=false must set enabled=false"
    );
}

/// `MLXCEL_PROMPT_CACHE_ENABLED=1` enables the cache.
#[test]
fn prompt_cache_enabled_env_var_accepts_numeric_one() {
    use super::env_fallback_prompt_cache_enabled;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_ENABLED", "1");

    let mut enabled = false;
    env_fallback_prompt_cache_enabled(&mut enabled, false, &mut Vec::new());
    assert!(
        enabled,
        "MLXCEL_PROMPT_CACHE_ENABLED=1 must set enabled=true"
    );
}

/// `LLAMA_ARG_CACHE_REUSE` is an integer, not a boolean cache-enable alias.
///
/// Since #1453 the variable is bound to the real `--cache-reuse` option rather
/// than validated inside the prompt-cache enable fallback, so the coverage
/// moved with it; what is asserted has not changed.
#[test]
fn prompt_cache_llama_arg_cache_reuse_boolean_is_rejected() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CACHE_REUSE", "on");

    let error = crate::cli::cache_args::from_env().expect_err("boolean cache-reuse must fail");
    assert!(error.contains("cache-reuse"), "{error}");
}

/// Positive minimum reuse chunk sizes are not implemented and fail clearly.
#[test]
fn prompt_cache_llama_arg_cache_reuse_positive_is_rejected() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CACHE_REUSE", "256");

    let error =
        crate::cli::cache_args::from_env().expect_err("positive cache-reuse must fail until #1453");
    assert!(error.contains("--cache-reuse 256"), "{error}");
    assert!(error.contains("--cache-reuse 0"), "{error}");
}

/// Cache enablement and cache-reuse tuning stay independent settings: an
/// invalid reuse value must not be masked by a valid enable value, and it must
/// not disable the cache either.
#[test]
fn prompt_cache_mlxcel_env_does_not_hide_invalid_cache_reuse() {
    let _env_guard = env_lock();
    let _mlxcel = EnvGuard::set("MLXCEL_PROMPT_CACHE_ENABLED", "true");
    let _llama = EnvGuard::set("LLAMA_ARG_CACHE_REUSE", "on");

    let mut enabled = false;
    super::env_fallback_prompt_cache_enabled(&mut enabled, false, &mut Vec::new());
    assert!(enabled, "the actual enable setting must still be applied");
    assert!(
        crate::cli::cache_args::from_env().is_err(),
        "and the invalid reuse value must still be reported"
    );
}

/// `LLAMA_ARG_CACHE_PROMPT` is the b10621 spelling of the same setting, and a
/// falsy value has to reach the config as a disable rather than as an absence.
#[test]
fn llama_arg_cache_prompt_disables_the_prompt_cache() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CACHE_PROMPT", "0");

    let resolved = crate::cli::cache_args::from_env().expect("0 is a valid boolean");
    assert_eq!(resolved.prompt_cache_enabled, Some(false));
}

/// `LLAMA_ARG_CONT_BATCHING=0` pins the decode width to one sequence.
#[test]
fn llama_arg_cont_batching_zero_pins_the_decode_width() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CONT_BATCHING", "0");

    let resolved = crate::cli::cache_args::from_env().expect("0 is a valid boolean");
    assert!(resolved.single_sequence_decode);
}

/// `LLAMA_ARG_CACHE_RAM` is stated in MiB, not bytes.
#[test]
fn llama_arg_cache_ram_is_read_in_mebibytes() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CACHE_RAM", "64");

    let resolved = crate::cli::cache_args::from_env().expect("64 MiB is valid");
    assert_eq!(resolved.capacity_bytes, Some(64 * 1024 * 1024));
}

/// CLI-set `enabled=false` wins over any env var.
#[test]
fn prompt_cache_cli_wins_over_env_for_enabled() {
    use super::env_fallback_prompt_cache_enabled;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_ENABLED", "true");

    let mut enabled = false; // CLI said false
    env_fallback_prompt_cache_enabled(&mut enabled, true /* cli_was_set */, &mut Vec::new());
    assert!(!enabled, "CLI value must win when cli_was_set=true");
}

/// `MLXCEL_PROMPT_CACHE_CAPACITY_BYTES` is applied when CLI flag is absent.
#[test]
fn prompt_cache_capacity_env_var_applied_when_cli_absent() {
    use super::env_fallback_prompt_cache_capacity_bytes;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_CAPACITY_BYTES", "1073741824"); // 1 GiB

    let mut value: Option<usize> = None;
    env_fallback_prompt_cache_capacity_bytes(&mut value, &mut Vec::new());
    assert_eq!(value, Some(1_073_741_824));
}

/// CLI-set `capacity_bytes` wins over env var.
#[test]
fn prompt_cache_capacity_cli_wins_over_env() {
    use super::env_fallback_prompt_cache_capacity_bytes;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_CAPACITY_BYTES", "1073741824");

    let mut value: Option<usize> = Some(536_870_912); // CLI set 512 MiB
    env_fallback_prompt_cache_capacity_bytes(&mut value, &mut Vec::new());
    assert_eq!(value, Some(536_870_912), "CLI value must be preserved");
}

/// `MLXCEL_PROMPT_CACHE_MAX_ENTRIES` is applied when CLI flag is absent.
#[test]
fn prompt_cache_max_entries_env_var_applied() {
    use super::env_fallback_prompt_cache_max_entries;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_MAX_ENTRIES", "512");

    let mut value: Option<usize> = None;
    env_fallback_prompt_cache_max_entries(&mut value, &mut Vec::new());
    assert_eq!(value, Some(512));
}

/// `MLXCEL_PROMPT_CACHE_TTL` is applied when CLI flag is absent.
#[test]
fn prompt_cache_ttl_env_var_applied() {
    use super::env_fallback_prompt_cache_ttl;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_TTL", "1800");

    let mut value: Option<u64> = None;
    env_fallback_prompt_cache_ttl(&mut value, &mut Vec::new());
    assert_eq!(value, Some(1800));
}

/// `MLXCEL_PROMPT_CACHE_MIN_PREFIX` is applied when CLI flag is absent.
#[test]
fn prompt_cache_min_prefix_env_var_applied() {
    use super::env_fallback_prompt_cache_min_prefix;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_MIN_PREFIX", "16");

    let mut value: Option<usize> = None;
    env_fallback_prompt_cache_min_prefix(&mut value, &mut Vec::new());
    assert_eq!(value, Some(16));
}

/// `MLXCEL_PROMPT_CACHE_SNAPSHOT_CAPACITY_BYTES` is applied when the CLI flag
/// is absent, and the CLI flag wins when both are present.
#[test]
fn prompt_cache_snapshot_capacity_bytes_env_var_applied() {
    use super::env_fallback_prompt_cache_snapshot_capacity_bytes;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_SNAPSHOT_CAPACITY_BYTES", "1048576");

    let mut value: Option<usize> = None;
    env_fallback_prompt_cache_snapshot_capacity_bytes(&mut value, &mut Vec::new());
    assert_eq!(value, Some(1_048_576));

    let mut from_cli = Some(4096);
    env_fallback_prompt_cache_snapshot_capacity_bytes(&mut from_cli, &mut Vec::new());
    assert_eq!(from_cli, Some(4096), "CLI flag beats env var");
}

/// `MLXCEL_PROMPT_CACHE_SNAPSHOT_MAX_ENTRIES` is applied when the CLI flag is
/// absent.
#[test]
fn prompt_cache_snapshot_max_entries_env_var_applied() {
    use super::env_fallback_prompt_cache_snapshot_max_entries;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_SNAPSHOT_MAX_ENTRIES", "12");

    let mut value: Option<usize> = None;
    env_fallback_prompt_cache_snapshot_max_entries(&mut value, &mut Vec::new());
    assert_eq!(value, Some(12));
}

/// `MLXCEL_PROMPT_CACHE_SNAPSHOT_TTL` is applied when the CLI flag is absent,
/// and an unparseable value is ignored rather than failing startup.
#[test]
fn prompt_cache_snapshot_ttl_env_var_applied() {
    use super::env_fallback_prompt_cache_snapshot_ttl;

    let _env_guard = env_lock();
    {
        let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_SNAPSHOT_TTL", "5400");
        let mut value: Option<u64> = None;
        env_fallback_prompt_cache_snapshot_ttl(&mut value, &mut Vec::new());
        assert_eq!(value, Some(5400));
    }

    let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_SNAPSHOT_TTL", "forever");
    let mut value: Option<u64> = None;
    env_fallback_prompt_cache_snapshot_ttl(&mut value, &mut Vec::new());
    assert_eq!(value, None, "unparseable TTL is ignored");
}

/// Unparseable `MLXCEL_PROMPT_CACHE_ENABLED` is ignored and the original value
/// (default `true`) is preserved.
#[test]
fn prompt_cache_enabled_unparseable_env_var_ignored() {
    use super::env_fallback_prompt_cache_enabled;

    let _env_guard = env_lock();
    let _guard = EnvGuard::set("MLXCEL_PROMPT_CACHE_ENABLED", "maybe-yes");

    let mut enabled = true;
    env_fallback_prompt_cache_enabled(&mut enabled, false, &mut Vec::new());
    assert!(
        enabled,
        "unparseable MLXCEL_PROMPT_CACHE_ENABLED must leave original value in place"
    );
}

/// `LLAMA_ARG_CACHE_REUSE=0` is a no-op and leaves prompt caching enabled.
#[test]
fn prompt_cache_llama_arg_cache_reuse_zero_leaves_cache_enabled() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CACHE_REUSE", "0");

    let resolved = crate::cli::cache_args::from_env().expect("zero is supported");
    assert_eq!(
        resolved.prompt_cache_enabled, None,
        "LLAMA_ARG_CACHE_REUSE=0 must not say anything about whether the cache is enabled"
    );
}

/// Integration: `into_startup_config` with `enabled=false` produces a
/// `ServerStartupConfig` whose `prompt_cache.is_enabled()` returns `false`.
#[test]
fn b10621_no_cache_prompt_disables_the_store() {
    let mut input = sample_input();
    input.cache_compat.no_cache_prompt = true;

    let startup = input.into_startup_config().expect("valid input");
    assert!(
        !startup.prompt_cache.is_enabled(),
        "--no-cache-prompt must reach PromptCacheConfig, not just parse"
    );
}

/// `--cache-prompt` asserts the default and cannot outvote mlxcel's own
/// disable. Between two explicit operator statements the safe reading is the
/// one that caches nothing.
#[test]
fn b10621_cache_prompt_cannot_reenable_over_the_native_disable() {
    let mut input = sample_input();
    input.prompt_cache_enabled = false;
    input.cache_compat.cache_prompt = Some(true);

    let startup = input.into_startup_config().expect("valid input");
    assert!(!startup.prompt_cache.is_enabled());
}

/// `--cache-ram` is the same budget as `--prompt-cache-capacity-bytes`, stated
/// in MiB, and it has to reach the config in bytes.
#[test]
fn b10621_cache_ram_sets_the_prompt_cache_budget_in_bytes() {
    let mut input = sample_input();
    input.prompt_cache_capacity_bytes = None;
    input.cache_compat.cache_ram = Some(64);

    let startup = input.into_startup_config().expect("valid input");
    assert_eq!(startup.prompt_cache.capacity_bytes, 64 * 1024 * 1024);
}

/// The native spelling is the more specific request and wins, the way
/// `--prefill-chunk-size` wins over `--batch-size`.
#[test]
fn the_native_capacity_flag_wins_over_cache_ram() {
    let mut input = sample_input();
    input.prompt_cache_capacity_bytes = Some(7 * 1024 * 1024);
    input.cache_compat.cache_ram = Some(64);

    let startup = input.into_startup_config().expect("valid input");
    assert_eq!(startup.prompt_cache.capacity_bytes, 7 * 1024 * 1024);
}

/// `--cache-ram 0` is upstream's disable sentinel, and it has to disable
/// rather than fall through to the compiled-in default: `is_enabled()` reads
/// `capacity_bytes > 0`, so a zero that arrived as "unset" would silently
/// leave a 2 GiB cache running.
#[test]
fn b10621_cache_ram_zero_disables_the_store() {
    let mut input = sample_input();
    input.prompt_cache_capacity_bytes = None;
    input.cache_compat.cache_ram = Some(0);

    let startup = input.into_startup_config().expect("valid input");
    assert_eq!(startup.prompt_cache.capacity_bytes, 0);
    assert!(!startup.prompt_cache.is_enabled());
}

/// `--no-cont-batching` pins the decode width to one sequence. It is not
/// mlxcel's `--no-batch`, which would also take the scheduler out.
#[test]
fn b10621_no_cont_batching_pins_the_decode_width_without_removing_the_scheduler() {
    let mut input = sample_input();
    input.max_batch_size = None;
    input.cache_compat.no_cont_batching = true;

    let startup = input.into_startup_config().expect("valid input");
    assert_eq!(startup.max_batch_size, Some(1));
    assert!(
        !startup.no_batch,
        "--no-cont-batching must not fall through to the legacy sequential worker"
    );
}

/// A positive `--cache-reuse` fails the command line rather than the first
/// request that would have reused a chunk.
#[test]
fn b10621_positive_cache_reuse_fails_startup_configuration() {
    let mut input = sample_input();
    input.cache_compat.cache_reuse = Some(256);

    let error = input
        .into_startup_config()
        .expect_err("KV-shift chunk reuse is not implemented");
    assert!(error.to_string().contains("--cache-reuse 256"), "{error}");
}

/// Integration: `into_startup_config` with `enabled=false` produces a
/// `ServerStartupConfig` whose `prompt_cache.is_enabled()` returns `false`.
#[test]
fn startup_config_prompt_cache_disabled_produces_false_is_enabled() {
    let mut input = sample_input();
    input.prompt_cache_enabled = false;

    let startup = input.into_startup_config().expect("valid input");
    assert!(
        !startup.prompt_cache.is_enabled(),
        "disabled prompt cache must not satisfy is_enabled()"
    );
}

/// Integration: `into_startup_config` with the default produces a
/// `ServerStartupConfig` whose `prompt_cache.is_enabled()` returns `true`.
#[test]
fn startup_config_prompt_cache_default_is_enabled() {
    let startup = sample_input().into_startup_config().expect("valid input");
    assert!(
        startup.prompt_cache.is_enabled(),
        "default prompt cache must satisfy is_enabled()"
    );
}

/// Integration: `into_startup_config` with `capacity_bytes` overridden
/// propagates the correct value to `ServerStartupConfig.prompt_cache`.
#[test]
fn prompt_cache_e2e_cli_capacity_bytes_flows_to_startup_config() {
    let mut input = sample_input();
    input.prompt_cache_capacity_bytes = Some(134_217_728); // 128 MiB

    let startup = input.into_startup_config().expect("valid input");
    assert_eq!(startup.prompt_cache.capacity_bytes, 134_217_728);
}

// ─────────────────────────────────────────────────────────────────────────────
// resolve_kv_cache_mode tests
//
// These tests cover the K/V-to-KVCacheMode mapping logic: all supported pairs,
// unsupported combinations, and legacy/split flag interaction.
// ─────────────────────────────────────────────────────────────────────────────

use mlxcel_core::cache::KVCacheMode;

/// Default (no flags) → FP16.
#[test]
fn kv_cache_mode_default_is_fp16() {
    let mode = resolve_kv_cache_mode(None, None, None).expect("default must succeed");
    assert_eq!(mode, KVCacheMode::Fp16);
}

/// Both sides fp16 → Fp16.
#[test]
fn kv_cache_mode_fp16_fp16_maps_to_fp16() {
    let mode = resolve_kv_cache_mode(Some("fp16"), Some("fp16"), None).unwrap();
    assert_eq!(mode, KVCacheMode::Fp16);
}

/// Both sides int8 → Int8.
#[test]
fn kv_cache_mode_int8_int8_maps_to_int8() {
    let mode = resolve_kv_cache_mode(Some("int8"), Some("int8"), None).unwrap();
    assert_eq!(mode, KVCacheMode::Int8);
}

/// K=fp16, V=turbo4 → Turbo4Asym.
#[test]
fn kv_cache_mode_fp16_turbo4_maps_to_turbo4asym() {
    let mode = resolve_kv_cache_mode(Some("fp16"), Some("turbo4"), None).unwrap();
    assert_eq!(mode, KVCacheMode::Turbo4Asym);
}

/// K=fp16, V=turbo4-asym (explicit alias) → Turbo4Asym.
#[test]
fn kv_cache_mode_fp16_turbo4_asym_maps_to_turbo4asym() {
    let mode = resolve_kv_cache_mode(Some("fp16"), Some("turbo4-asym"), None).unwrap();
    assert_eq!(mode, KVCacheMode::Turbo4Asym);
}

/// K=turbo4, V=turbo4 → Turbo4 (symmetric, allowlist-gated at runtime).
#[test]
fn kv_cache_mode_turbo4_turbo4_maps_to_turbo4() {
    let mode = resolve_kv_cache_mode(Some("turbo4"), Some("turbo4"), None).unwrap();
    assert_eq!(mode, KVCacheMode::Turbo4);
}

/// K=fp16, V=turbo4-delegated → Turbo4Delegated.
#[test]
fn kv_cache_mode_fp16_turbo4_delegated_maps_to_delegated() {
    let mode = resolve_kv_cache_mode(Some("fp16"), Some("turbo4-delegated"), None).unwrap();
    assert_eq!(mode, KVCacheMode::Turbo4Delegated);
}

/// Unspecified K defaults to fp16 — K=None + V=turbo4 → Turbo4Asym.
#[test]
fn kv_cache_mode_k_defaults_to_fp16_when_unset() {
    let mode = resolve_kv_cache_mode(None, Some("turbo4"), None).unwrap();
    assert_eq!(mode, KVCacheMode::Turbo4Asym);
}

/// Unspecified V defaults to fp16 — K=None + V=None → Fp16.
#[test]
fn kv_cache_mode_v_defaults_to_fp16_when_unset() {
    let mode = resolve_kv_cache_mode(Some("fp16"), None, None).unwrap();
    assert_eq!(mode, KVCacheMode::Fp16);
}

/// Unsupported combination — K=int8, V=turbo4 → error.
#[test]
fn kv_cache_mode_int8_turbo4_is_unsupported() {
    let err = resolve_kv_cache_mode(Some("int8"), Some("turbo4"), None)
        .expect_err("int8/turbo4 must be rejected");
    assert!(
        err.contains("unsupported"),
        "error must mention 'unsupported', got: {err}"
    );
    assert!(
        err.contains("supported pairs"),
        "error must list supported pairs, got: {err}"
    );
}

/// Unsupported combination — K=turbo4, V=fp16 → error.
#[test]
fn kv_cache_mode_turbo4_fp16_is_unsupported() {
    let err = resolve_kv_cache_mode(Some("turbo4"), Some("fp16"), None)
        .expect_err("turbo4/fp16 must be rejected");
    assert!(err.contains("unsupported"));
}

/// Unknown K string → error mentioning the bad value.
#[test]
fn kv_cache_mode_unknown_k_string_errors() {
    let err = resolve_kv_cache_mode(Some("bfloat16"), Some("fp16"), None)
        .expect_err("unrecognised K must be rejected");
    assert!(
        err.contains("bfloat16"),
        "error must name the bad value, got: {err}"
    );
}

/// Unknown V string → error mentioning the bad value.
#[test]
fn kv_cache_mode_unknown_v_string_errors() {
    let err = resolve_kv_cache_mode(Some("fp16"), Some("bf16"), None)
        .expect_err("unrecognised V must be rejected");
    assert!(
        err.contains("bf16"),
        "error must name the bad value, got: {err}"
    );
}

/// Legacy --kv-cache-mode shorthand sets the mode when split flags are absent.
#[test]
fn kv_cache_mode_legacy_flag_sets_mode() {
    let mode =
        resolve_kv_cache_mode(None, None, Some("fp16+turbo4")).expect("legacy flag must work");
    assert_eq!(mode, KVCacheMode::Turbo4Asym);
}

/// Legacy --kv-cache-mode=int8 shorthand sets Int8.
#[test]
fn kv_cache_mode_legacy_int8_sets_int8() {
    let mode = resolve_kv_cache_mode(None, None, Some("int8")).expect("legacy int8 must work");
    assert_eq!(mode, KVCacheMode::Int8);
}

/// Split flags win over legacy when both are provided.
#[test]
fn kv_cache_mode_split_flags_take_precedence_over_legacy() {
    // split says fp16/fp16 (Fp16), legacy says int8 — split wins
    let mode = resolve_kv_cache_mode(Some("fp16"), Some("fp16"), Some("int8")).unwrap();
    assert_eq!(
        mode,
        KVCacheMode::Fp16,
        "split flags must win over legacy --kv-cache-mode"
    );
}

/// Unknown legacy value → clear error.
#[test]
fn kv_cache_mode_legacy_unknown_value_errors() {
    let err = resolve_kv_cache_mode(None, None, Some("unknown-mode"))
        .expect_err("unknown legacy mode must fail");
    assert!(
        err.contains("unknown-mode"),
        "error must name the bad value, got: {err}"
    );
}

/// Integration: split flags flow through `into_startup_config` to
/// `ServerStartupConfig.kv_cache_mode`.
#[test]
fn into_startup_config_kv_cache_mode_from_split_flags() {
    let mut input = sample_input();
    input.cache_type_k = Some("fp16".to_string());
    input.cache_type_v = Some("turbo4".to_string());

    let startup = input
        .into_startup_config()
        .expect("fp16+turbo4 is a supported pair");
    assert_eq!(startup.kv_cache_mode, KVCacheMode::Turbo4Asym);
}

/// Integration: legacy flag flows through `into_startup_config`.
#[test]
fn into_startup_config_kv_cache_mode_from_legacy_flag() {
    let mut input = sample_input();
    input.kv_cache_mode_legacy = Some("int8".to_string());

    let startup = input.into_startup_config().expect("int8 legacy mode valid");
    assert_eq!(startup.kv_cache_mode, KVCacheMode::Int8);
}

/// Integration: default (no flags) → FP16 in the startup config.
#[test]
fn into_startup_config_kv_cache_mode_default_is_fp16() {
    let startup = sample_input()
        .into_startup_config()
        .expect("default input is valid");
    assert_eq!(startup.kv_cache_mode, KVCacheMode::Fp16);
}

#[test]
fn into_startup_config_propagates_decode_storage_backend() {
    let mut input = sample_input();
    input.decode_storage_backend = Some(DecodeStorageBackend::Paged);

    let startup = input.into_startup_config().expect("paged backend is valid");
    assert_eq!(
        startup.decode_storage_backend,
        Some(DecodeStorageBackend::Paged)
    );
}

/// Integration: unsupported pair propagated as an error.
#[test]
fn into_startup_config_kv_cache_mode_unsupported_pair_errors() {
    let mut input = sample_input();
    input.cache_type_k = Some("int8".to_string());
    input.cache_type_v = Some("turbo4".to_string());

    let err = input
        .into_startup_config()
        .expect_err("int8/turbo4 must fail");
    let msg = format!("{err:#}");
    assert!(msg.contains("KV cache mode error") || msg.contains("unsupported"));
}

// ─────────────────────────────────────────────────────────────────────────────
// env-var fallback tests for LLAMA_ARG_CACHE_TYPE_K/V
// ─────────────────────────────────────────────────────────────────────────────

/// `LLAMA_ARG_CACHE_TYPE_K` is applied when the CLI flag is absent.
#[test]
fn cache_type_k_env_var_applied_when_cli_absent() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CACHE_TYPE_K", "int8");

    let mut value: Option<String> = None;
    env_fallback_cache_type_k(&mut value, &mut Vec::new());
    assert_eq!(value.as_deref(), Some("int8"));
}

/// CLI `--cache-type-k` wins over `LLAMA_ARG_CACHE_TYPE_K`.
#[test]
fn cache_type_k_cli_wins_over_env() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CACHE_TYPE_K", "int8");

    let mut value: Option<String> = Some("fp16".to_string());
    env_fallback_cache_type_k(&mut value, &mut Vec::new());
    assert_eq!(value.as_deref(), Some("fp16"), "CLI must win");
}

/// `LLAMA_ARG_CACHE_TYPE_V` is applied when the CLI flag is absent.
#[test]
fn cache_type_v_env_var_applied_when_cli_absent() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CACHE_TYPE_V", "turbo4");

    let mut value: Option<String> = None;
    env_fallback_cache_type_v(&mut value, &mut Vec::new());
    assert_eq!(value.as_deref(), Some("turbo4"));
}

/// CLI `--cache-type-v` wins over `LLAMA_ARG_CACHE_TYPE_V`.
#[test]
fn cache_type_v_cli_wins_over_env() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CACHE_TYPE_V", "turbo4");

    let mut value: Option<String> = Some("fp16".to_string());
    env_fallback_cache_type_v(&mut value, &mut Vec::new());
    assert_eq!(value.as_deref(), Some("fp16"), "CLI must win");
}

/// Empty env var string is not applied (treated as absent).
#[test]
fn cache_type_k_empty_env_var_is_ignored() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CACHE_TYPE_K", "   ");

    let mut value: Option<String> = None;
    env_fallback_cache_type_k(&mut value, &mut Vec::new());
    assert!(
        value.is_none(),
        "whitespace-only env var must not be applied"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// env-var fallback tests for kv-bits / kv-group-size /
// kv-quant-scheme / kv-skip-last-layer (Fix 1, Fix 2)
// ─────────────────────────────────────────────────────────────────────────────

/// Fix 1: when LLAMA_ARG_KV_BITS and --kv-bits agree (clap injected the env
/// value as the CLI value), the helper must NOT emit the misleading "env
/// ignored" conflict. We test indirectly: the function must not panic and the
/// value must be preserved.
#[test]
fn kv_bits_no_conflict_when_env_and_cli_agree() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_KV_BITS", "8");

    // Simulate clap having already injected LLAMA_ARG_KV_BITS=8 into the
    // CLI value.
    let mut value: i32 = 8;
    env_fallback_kv_bits(&mut value, &mut Vec::new());
    assert_eq!(value, 8, "value must be preserved when env and CLI agree");
}

/// Fix 1: when LLAMA_ARG_KV_BITS differs from --kv-bits, the CLI value must
/// still win (backward compat).
#[test]
fn kv_bits_cli_wins_when_env_differs() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_KV_BITS", "4");

    let mut value: i32 = 8; // explicit --kv-bits 8
    env_fallback_kv_bits(&mut value, &mut Vec::new());
    assert_eq!(value, 8, "CLI --kv-bits must win over differing env var");
}

/// Fix 1: LLAMA_ARG_KV_BITS is applied when no CLI flag was given (value == 0
/// is the sentinel meaning "not set").
#[test]
fn kv_bits_env_applied_when_cli_absent() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_KV_BITS", "8");

    let mut value: i32 = 0;
    env_fallback_kv_bits(&mut value, &mut Vec::new());
    assert_eq!(value, 8, "env var must apply when CLI flag was not given");
}

/// Fix 1: kv-group-size — env and CLI agree (clap injected), no spurious conflict.
#[test]
fn kv_group_size_no_conflict_when_env_and_cli_agree() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_KV_GROUP_SIZE", "32");

    // Simulate clap injecting the env value as the CLI value.
    let mut value: i32 = 32;
    env_fallback_kv_group_size(&mut value, &mut Vec::new());
    assert_eq!(value, 32, "value must be preserved when env and CLI agree");
}

/// Fix 1: kv-quant-scheme — env and CLI agree (clap injected), no conflict.
#[test]
fn kv_quant_scheme_no_conflict_when_env_and_cli_agree() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_KV_QUANT_SCHEME", "turboquant");

    let mut value: Option<String> = Some("turboquant".to_string());
    env_fallback_kv_quant_scheme(&mut value, &mut Vec::new());
    assert_eq!(
        value.as_deref(),
        Some("turboquant"),
        "value must be preserved when env and CLI agree"
    );
}

/// Fix 1: kv-skip-last-layer — env and CLI agree (clap injected `false`),
/// no spurious conflict log and the value is preserved.
#[test]
fn kv_skip_last_layer_no_conflict_when_env_and_cli_agree() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_KV_SKIP_LAST_LAYER", "false");

    // Simulate clap injecting the env value `false` as the CLI value.
    let mut value: bool = false;
    env_fallback_kv_skip_last_layer(&mut value, &mut Vec::new());
    assert!(!value, "value must remain false when env and CLI agree");
}

/// Fix 2: when LLAMA_ARG_KV_SKIP_LAST_LAYER is unparseable, the function must
/// fall through to MLXCEL_KV_SKIP_LAST_LAYER and apply the valid fallback.
#[test]
fn kv_skip_last_layer_unparseable_llama_falls_through_to_mlxcel() {
    let _env_guard = env_lock();
    let _guard1 = EnvGuard::set("LLAMA_ARG_KV_SKIP_LAST_LAYER", "garbage");
    let _guard2 = EnvGuard::set("MLXCEL_KV_SKIP_LAST_LAYER", "false");

    // CLI default is `true` (the sentinel meaning "not overridden").
    let mut value: bool = true;
    env_fallback_kv_skip_last_layer(&mut value, &mut Vec::new());
    assert!(
        !value,
        "MLXCEL_KV_SKIP_LAST_LAYER=false must apply when LLAMA_ARG_KV_SKIP_LAST_LAYER is unparseable"
    );
}

/// Fix 2: a parseable LLAMA_ARG_KV_SKIP_LAST_LAYER must still take effect
/// (regression guard — the fall-through fix must not break the happy path).
#[test]
fn kv_skip_last_layer_parseable_llama_applies() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_KV_SKIP_LAST_LAYER", "false");

    let mut value: bool = true;
    env_fallback_kv_skip_last_layer(&mut value, &mut Vec::new());
    assert!(!value, "LLAMA_ARG_KV_SKIP_LAST_LAYER=false must be applied");
}

/// Fix 2: when both LLAMA and MLXCEL env vars are unparseable, value stays at
/// the CLI default (true).
#[test]
fn kv_skip_last_layer_both_unparseable_keeps_cli_default() {
    let _env_guard = env_lock();
    let _guard1 = EnvGuard::set("LLAMA_ARG_KV_SKIP_LAST_LAYER", "garbage");
    let _guard2 = EnvGuard::set("MLXCEL_KV_SKIP_LAST_LAYER", "also-garbage");

    let mut value: bool = true;
    env_fallback_kv_skip_last_layer(&mut value, &mut Vec::new());
    assert!(
        value,
        "value must remain at CLI default when all env vars are unparseable"
    );
}

// ── H1: `--max-kv-size` validation ───────────────────────────────

#[test]
fn resolve_max_kv_size_zero_is_disabled() {
    assert_eq!(resolve_max_kv_size(0), Ok(None));
}

#[test]
fn resolve_max_kv_size_accepts_default_min() {
    assert_eq!(
        resolve_max_kv_size(MAX_KV_SIZE_MIN),
        Ok(Some(MAX_KV_SIZE_MIN))
    );
}

#[test]
fn resolve_max_kv_size_accepts_typical_value() {
    assert_eq!(resolve_max_kv_size(4096), Ok(Some(4096)));
}

#[test]
fn resolve_max_kv_size_accepts_i32_max() {
    let max = i32::MAX as usize;
    assert_eq!(resolve_max_kv_size(max), Ok(Some(max)));
}

#[test]
fn resolve_max_kv_size_rejects_below_min() {
    let err = resolve_max_kv_size(MAX_KV_SIZE_MIN - 1).expect_err("must reject");
    assert!(
        err.contains("below the minimum"),
        "error must mention the minimum bound: got {err:?}"
    );
    // The smallest valid non-zero value is exactly `MAX_KV_SIZE_MIN`.
    let err = resolve_max_kv_size(1).expect_err("must reject");
    assert!(err.contains("below the minimum"));
}

#[test]
fn resolve_max_kv_size_rejects_above_i32_max() {
    let too_big = (i32::MAX as usize) + 1;
    let err = resolve_max_kv_size(too_big).expect_err("must reject");
    assert!(
        err.contains("i32::MAX"),
        "error must mention the i32 overflow: got {err:?}"
    );
}

#[test]
fn into_startup_config_rejects_overflowing_max_kv_size() {
    let mut input = sample_input();
    input.max_kv_size = (i32::MAX as usize) + 1;
    let err = input
        .into_startup_config()
        .expect_err("overflowing --max-kv-size must be rejected at startup");
    let msg = format!("{err}");
    assert!(
        msg.contains("--max-kv-size"),
        "error must mention the flag name: got {msg:?}"
    );
}

#[test]
fn into_startup_config_rejects_below_min_max_kv_size() {
    let mut input = sample_input();
    // A non-zero value below the minimum is rejected (`0` is the documented
    // disabled sentinel and must keep being accepted).
    input.max_kv_size = 32;
    let err = input
        .into_startup_config()
        .expect_err("--max-kv-size below the minimum must be rejected at startup");
    let msg = format!("{err}");
    assert!(
        msg.contains("--max-kv-size") && msg.contains("minimum"),
        "error must explain the floor: got {msg:?}"
    );
}

#[test]
fn into_startup_config_accepts_zero_and_typical_max_kv_size() {
    // `0` lowers to `None` (disabled) and must not produce an error.
    let mut input = sample_input();
    input.max_kv_size = 0;
    let cfg = input.into_startup_config().expect("zero must be accepted");
    assert!(cfg.max_kv_size.is_none());

    // A typical non-zero value round-trips through `Option<usize>`.
    let mut input = sample_input();
    input.max_kv_size = 4096;
    let cfg = input
        .into_startup_config()
        .expect("typical value must be accepted");
    assert_eq!(cfg.max_kv_size, Some(4096));
}

// ---------------------------------------------------------------------------
// b10621 HTTP transport resolution (#1432)
// ---------------------------------------------------------------------------

#[test]
fn cors_credentials_env_can_disable_the_enabled_by_default_flag() {
    // clap resolves a flag's env binding by treating only a truthy value as an
    // occurrence, so a falsey `LLAMA_ARG_CORS_CREDENTIALS` would silently lose
    // to the `true` default. The runtime fallback is what makes it work.
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CORS_CREDENTIALS", "0");

    let mut value = true;
    super::env_fallback_cors_credentials(&mut value, false, false, &mut Vec::new());
    assert!(
        !value,
        "LLAMA_ARG_CORS_CREDENTIALS=0 must disable credentials"
    );
}

#[test]
fn cors_credentials_env_is_overridden_by_an_explicit_flag() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CORS_CREDENTIALS", "0");

    let mut explicit = true;
    super::env_fallback_cors_credentials(&mut explicit, true, false, &mut Vec::new());
    assert!(explicit, "--cors-credentials outranks the environment");

    let mut explicit_off = false;
    super::env_fallback_cors_credentials(&mut explicit_off, false, true, &mut Vec::new());
    assert!(
        !explicit_off,
        "--no-cors-credentials outranks the environment"
    );
}

#[test]
fn cors_credentials_env_can_enable_the_flag() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_CORS_CREDENTIALS", "true");

    let mut value = false;
    super::env_fallback_cors_credentials(&mut value, false, false, &mut Vec::new());
    assert!(value);
}

// ---------------------------------------------------------------------------
// CORS origin variables read at runtime instead of through clap (#2664)
// ---------------------------------------------------------------------------

/// Run both CORS origin fallbacks as the binaries do and return the result.
fn apply_cors_origin_envs(
    cors_set: bool,
    allowed_set: bool,
) -> anyhow::Result<(String, Vec<String>)> {
    let mut cors = "*".to_string();
    let mut allowed = Vec::new();
    super::env_fallback_cors_origins(&mut cors, cors_set, allowed_set)?;
    super::env_fallback_allowed_origins(&mut allowed, allowed_set, cors_set)?;
    Ok((cors, allowed))
}

#[test]
fn cors_origin_envs_apply_without_a_flag() {
    let _env_guard = env_lock();
    {
        let _guard = EnvGuard::set("LLAMA_ARG_CORS_ORIGINS", "localhost");
        let (cors, allowed) = apply_cors_origin_envs(false, false).expect("one variable");
        assert_eq!(cors, "localhost");
        assert!(allowed.is_empty());
    }
    {
        let _guard = EnvGuard::set(
            "MLXCEL_ALLOWED_ORIGINS",
            "http://a.example,http://b.example",
        );
        let (cors, allowed) = apply_cors_origin_envs(false, false).expect("one variable");
        assert_eq!(cors, "*");
        assert_eq!(allowed, vec!["http://a.example", "http://b.example"]);
    }
}

#[test]
fn cors_origin_envs_yield_to_either_flag() {
    let _env_guard = env_lock();
    let _cors = EnvGuard::set("LLAMA_ARG_CORS_ORIGINS", "http://a.example");
    let _allowed = EnvGuard::set("MLXCEL_ALLOWED_ORIGINS", "http://b.example");

    // An explicit flag picks a side, so both variables set is not an error:
    // the flag's own variable is shadowed and the other side's is ignored.
    let (cors, allowed) = apply_cors_origin_envs(true, false).expect("--cors-origins wins");
    assert_eq!(cors, "*", "the parsed --cors-origins value is kept");
    assert!(allowed.is_empty(), "MLXCEL_ALLOWED_ORIGINS is ignored");

    let (cors, allowed) = apply_cors_origin_envs(false, true).expect("--allowed-origins wins");
    assert_eq!(cors, "*", "LLAMA_ARG_CORS_ORIGINS is ignored");
    assert!(
        allowed.is_empty(),
        "the parsed --allowed-origins value is kept"
    );
}

/// #2664: the warning for a variable that the other rule's flag overrode is
/// returned to the caller instead of logged, because no subscriber exists
/// yet; the caller carries it to `start_server`.
#[test]
fn cors_origin_env_overridden_by_the_other_flag_returns_a_notice() {
    let _env_guard = env_lock();
    {
        let _allowed = EnvGuard::set("MLXCEL_ALLOWED_ORIGINS", "http://b.example");
        let mut allowed = Vec::new();
        let notice = super::env_fallback_allowed_origins(&mut allowed, false, true)
            .expect("--cors-origins wins")
            .expect("the dropped allow-list must be reported");
        assert!(
            notice.contains("MLXCEL_ALLOWED_ORIGINS") && notice.contains("--cors-origins"),
            "{notice}"
        );
        assert!(allowed.is_empty());
    }
    {
        let _cors = EnvGuard::set("LLAMA_ARG_CORS_ORIGINS", "http://a.example");
        let mut cors = "*".to_string();
        let notice = super::env_fallback_cors_origins(&mut cors, false, true)
            .expect("--allowed-origins wins")
            .expect("the ignored variable must be reported");
        assert!(
            notice.contains("LLAMA_ARG_CORS_ORIGINS") && notice.contains("--allowed-origins"),
            "{notice}"
        );
        assert_eq!(cors, "*");

        // No notice when the variable's own flag was given, or when it applies.
        assert_eq!(
            super::env_fallback_cors_origins(&mut cors, true, false).expect("own flag"),
            None
        );
        assert_eq!(
            super::env_fallback_cors_origins(&mut cors, false, false).expect("applies"),
            None
        );
    }
    let mut allowed = Vec::new();
    assert_eq!(
        super::env_fallback_allowed_origins(&mut allowed, false, true).expect("unset variable"),
        None,
        "an unset variable is not reported"
    );
}

#[test]
fn startup_notices_reach_the_startup_config() {
    let mut input = sample_input();
    input.startup_notices = vec![
        crate::server::StartupNotice::warn("LLAMA_ARG_CORS_ORIGINS is ignored"),
        crate::server::StartupNotice::info("LLAMA_ARG_KV_BITS env var is set but --kv-bits"),
    ];
    let startup = input.into_startup_config().expect("valid input");
    assert_eq!(
        startup.startup_notices,
        vec![
            crate::server::StartupNotice::warn("LLAMA_ARG_CORS_ORIGINS is ignored"),
            crate::server::StartupNotice::info("LLAMA_ARG_KV_BITS env var is set but --kv-bits"),
        ],
        "notices reach the config in order and keep their level"
    );
}

/// Run `log` under a subscriber that writes into a buffer, and return what
/// it wrote.
fn capture_log_output(log: impl FnOnce()) -> String {
    use std::sync::{Arc, Mutex};

    struct SharedBuf(Arc<Mutex<Vec<u8>>>);
    struct BufWriter(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for BufWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().expect("log buffer").extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for SharedBuf {
        type Writer = BufWriter;
        fn make_writer(&'a self) -> BufWriter {
            BufWriter(Arc::clone(&self.0))
        }
    }

    let buf = Arc::new(Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::fmt()
        .with_writer(SharedBuf(Arc::clone(&buf)))
        .with_ansi(false)
        .finish();
    tracing::subscriber::with_default(subscriber, log);
    let bytes = buf.lock().expect("log buffer").clone();
    String::from_utf8(bytes).expect("UTF-8 log")
}

/// #2697: the binaries run the `env_fallback_*` helpers, and
/// `into_startup_config`, before `start_server` installs the tracing
/// subscriber, so a warning logged at that point was written to nothing.
/// Drive every warning path the way the binaries do, with no subscriber
/// installed, then run the post-subscriber logging step and assert each
/// warning reaches the log.
#[test]
fn env_fallback_warnings_are_logged_once_a_subscriber_exists() {
    let _env_guard = env_lock();
    let _vars = [
        EnvGuard::set("LLAMA_ARG_KV_BITS", "eight"),
        EnvGuard::set("LLAMA_ARG_KV_GROUP_SIZE", "-4"),
        EnvGuard::set("LLAMA_ARG_KV_SKIP_LAST_LAYER", "sometimes"),
        EnvGuard::set("LLAMA_ARG_ENDPOINT_SLOTS", "maybe"),
        EnvGuard::set("MLXCEL_ENABLE_SETTINGS_ENDPOINT", "perhaps"),
        EnvGuard::set("LLAMA_ARG_CORS_CREDENTIALS", "kinda"),
        EnvGuard::set("LLAMA_ARG_LANG_BIAS_INCLUDE_BYTE_FRAGMENTS", "nah"),
        EnvGuard::set("MLXCEL_PROMPT_CACHE_ENABLED", "enable-ish"),
        EnvGuard::set("MLXCEL_PROMPT_CACHE_CAPACITY_BYTES", "lots"),
        EnvGuard::set("MLXCEL_PROMPT_CACHE_TTL", "forever"),
        EnvGuard::set("MLXCEL_PROMPT_CACHE_SNAPSHOT_TTL", "-5"),
        EnvGuard::set("APC_ENABLED", "sure"),
        EnvGuard::set("APC_BLOCK_SIZE", "big"),
        EnvGuard::set("LLAMA_ARG_BATCH_SIZE", "many"),
        EnvGuard::set("LLAMA_ARG_THINK_BUDGET", "deep"),
        EnvGuard::set("MLXCEL_DRAFT_BLOCK_SIZE", "wide"),
        EnvGuard::set("LLAMA_ARG_DRAFT_MAX", "several"),
        EnvGuard::set("LLAMA_ARG_CORS_ORIGINS", "http://a.example"),
    ];

    let mut notices = Vec::new();
    let mut kv_bits = 0;
    env_fallback_kv_bits(&mut kv_bits, &mut notices);
    let mut kv_group_size = mlxcel_core::cache::DEFAULT_KV_GROUP_SIZE;
    env_fallback_kv_group_size(&mut kv_group_size, &mut notices);
    let mut kv_skip_last_layer = true;
    env_fallback_kv_skip_last_layer(&mut kv_skip_last_layer, &mut notices);
    let mut slots = true;
    super::env_fallback_endpoint_slots(&mut slots, false, false, &mut notices);
    let mut settings = false;
    env_fallback_settings_endpoint(&mut settings, false, &mut notices);
    let mut cors_credentials = true;
    super::env_fallback_cors_credentials(&mut cors_credentials, false, false, &mut notices);
    let mut lang_bias = LangBiasCliArgs::default();
    super::env_fallback_lang_bias_include_byte_fragments(&mut lang_bias, &mut notices);
    let mut prompt_cache_enabled = true;
    super::env_fallback_prompt_cache_enabled(&mut prompt_cache_enabled, false, &mut notices);
    let mut capacity = None;
    super::env_fallback_prompt_cache_capacity_bytes(&mut capacity, &mut notices);
    let mut ttl = None;
    super::env_fallback_prompt_cache_ttl(&mut ttl, &mut notices);
    let mut snapshot_ttl = None;
    super::env_fallback_prompt_cache_snapshot_ttl(&mut snapshot_ttl, &mut notices);
    let mut apc_enabled = false;
    super::env_fallback_apc_enabled(&mut apc_enabled, false, &mut notices);
    let mut apc_block_size = None;
    super::env_fallback_apc_block_size(&mut apc_block_size, &mut notices);
    let mut batch_size = None;
    super::env_fallback_batch_size(&mut batch_size, &mut notices);
    let mut reasoning_budget = -1;
    super::env_fallback_reasoning_budget(&mut reasoning_budget, false, &mut notices);
    let mut draft_block_size = None;
    crate::cli::speculative_args::env_fallback_draft_block_size(
        &mut draft_block_size,
        &mut notices,
    );
    let mut draft_max = 16;
    crate::cli::speculative_args::env_fallback_draft_max(&mut draft_max, false, &mut notices);
    let mut cors_origins = "*".to_string();
    notices.extend(
        super::env_fallback_cors_origins(&mut cors_origins, false, true)
            .expect("the flag picks the allow-list side"),
    );

    let mut input = sample_input();
    input.startup_notices = notices;
    // `into_startup_config` appends its own pre-subscriber warnings.
    input.adaptive_decay = 1.5;
    input.cache_type_k = Some("fp16".to_string());
    input.kv_cache_mode_legacy = Some("fp16".to_string());
    let startup = input.into_startup_config().expect("valid input");
    let output = capture_log_output(|| crate::server::startup::log_startup_notices(&startup));

    let expected = [
        "LLAMA_ARG_KV_BITS=\"eight\" is not a valid integer",
        "LLAMA_ARG_KV_GROUP_SIZE=-4 is non-positive",
        "LLAMA_ARG_KV_SKIP_LAST_LAYER=\"sometimes\" is not a valid boolean",
        "LLAMA_ARG_ENDPOINT_SLOTS has unparseable value \"maybe\"",
        "MLXCEL_ENABLE_SETTINGS_ENDPOINT has unparseable value \"perhaps\"",
        "LLAMA_ARG_CORS_CREDENTIALS has unparseable value \"kinda\"",
        "LLAMA_ARG_LANG_BIAS_INCLUDE_BYTE_FRAGMENTS env var has unparseable value \"nah\"",
        "MLXCEL_PROMPT_CACHE_ENABLED has unparseable value \"enable-ish\"",
        "MLXCEL_PROMPT_CACHE_CAPACITY_BYTES has unparseable value \"lots\"",
        "MLXCEL_PROMPT_CACHE_TTL has unparseable value \"forever\"",
        "MLXCEL_PROMPT_CACHE_SNAPSHOT_TTL has unparseable value \"-5\"",
        "APC_ENABLED has unparseable value \"sure\"",
        "APC_BLOCK_SIZE has unparseable value \"big\"",
        "LLAMA_ARG_BATCH_SIZE has unparseable value \"many\"",
        "LLAMA_ARG_THINK_BUDGET env var has unparseable value \"deep\"",
        "MLXCEL_DRAFT_BLOCK_SIZE=\"wide\" is not a valid u32",
        "LLAMA_ARG_DRAFT_MAX=\"several\" is not a valid count",
        "LLAMA_ARG_CORS_ORIGINS is ignored",
        "--adaptive-decay 1.5 is outside the valid range",
        "--cache-type-k/--cache-type-v and --kv-cache-mode are both set",
    ];
    let warn_lines: Vec<&str> = output
        .lines()
        .filter(|line| line.contains("WARN"))
        .collect();
    for message in expected {
        assert!(
            warn_lines.iter().any(|line| line.contains(message)),
            "missing warning {message:?} in the startup log:\n{output}"
        );
    }
    assert_eq!(
        warn_lines.len(),
        expected.len(),
        "each warning is logged exactly once:\n{output}"
    );
}

#[test]
fn both_cors_origin_envs_without_a_flag_fail_naming_both() {
    let _env_guard = env_lock();
    let _cors = EnvGuard::set("LLAMA_ARG_CORS_ORIGINS", "http://a.example");
    let _allowed = EnvGuard::set("MLXCEL_ALLOWED_ORIGINS", "http://b.example");

    let message = apply_cors_origin_envs(false, false)
        .expect_err("both variables must fail")
        .to_string();
    assert!(
        message.contains("LLAMA_ARG_CORS_ORIGINS") && message.contains("MLXCEL_ALLOWED_ORIGINS"),
        "{message}"
    );
    // Either helper alone reports it, so the call order does not matter.
    let mut allowed = Vec::new();
    assert!(super::env_fallback_allowed_origins(&mut allowed, false, false).is_err());
}

// ---------------------------------------------------------------------------
// b10621 `--x` / `--no-x` pairs whose env binding is read at runtime (#2609)
// ---------------------------------------------------------------------------

#[test]
fn models_autoload_env_applies_only_when_neither_flag_was_given() {
    let _env_guard = env_lock();

    let _off = EnvGuard::set("LLAMA_ARG_MODELS_AUTOLOAD", "false");
    let mut value = true;
    super::env_fallback_models_autoload(&mut value, false, false)
        .expect("valid LLAMA_ARG_MODELS_AUTOLOAD");
    assert!(!value, "LLAMA_ARG_MODELS_AUTOLOAD=false alone must disable");

    // `--models-autoload` beats a falsey environment value.
    let mut explicit_on = true;
    super::env_fallback_models_autoload(&mut explicit_on, true, false)
        .expect("valid LLAMA_ARG_MODELS_AUTOLOAD");
    assert!(explicit_on, "--models-autoload outranks the environment");
    drop(_off);

    let _on = EnvGuard::set("LLAMA_ARG_MODELS_AUTOLOAD", "1");
    let mut value = false;
    super::env_fallback_models_autoload(&mut value, false, false)
        .expect("valid LLAMA_ARG_MODELS_AUTOLOAD");
    assert!(value, "LLAMA_ARG_MODELS_AUTOLOAD=1 alone must enable");

    // `--no-models-autoload` leaves the positive half at its `true` default;
    // the fallback must not touch it, and the pair still resolves to off.
    let mut positive = true;
    super::env_fallback_models_autoload(&mut positive, false, true)
        .expect("valid LLAMA_ARG_MODELS_AUTOLOAD");
    assert!(!super::resolve_compat_toggle(positive, true));
}

/// b10621 rejects an invalid pair value at startup, and so do the other five
/// pairs ([`super::apply_bool_pair_env_bindings`]); autoload used to warn and
/// keep its default instead (#2618).
#[test]
fn models_autoload_env_rejects_an_unparseable_value() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_MODELS_AUTOLOAD", "maybe");

    let mut value = true;
    let err = super::env_fallback_models_autoload(&mut value, false, false)
        .expect_err("an unparseable value is a startup error");
    assert_eq!(
        err.to_string(),
        "LLAMA_ARG_MODELS_AUTOLOAD has an invalid boolean value \"maybe\""
    );
    assert!(value, "a rejected value leaves the default in place");

    // Either flag on the command line means the variable is never read.
    super::env_fallback_models_autoload(&mut value, true, false)
        .expect("--models-autoload outranks an invalid variable");
    super::env_fallback_models_autoload(&mut value, false, true)
        .expect("--no-models-autoload outranks an invalid variable");
}

/// The value domain is clap's `BoolishValueParser`, so the single-letter
/// spellings the old `parse_env_bool` rejected are accepted (#2618).
#[test]
fn models_autoload_env_accepts_boolish_spellings() {
    let _env_guard = env_lock();
    for (raw, expected) in [
        ("y", true),
        ("t", true),
        ("YES", true),
        ("n", false),
        ("f", false),
        ("Off", false),
    ] {
        let _guard = EnvGuard::set("LLAMA_ARG_MODELS_AUTOLOAD", raw);
        let mut value = !expected;
        super::env_fallback_models_autoload(&mut value, false, false)
            .unwrap_or_else(|err| panic!("LLAMA_ARG_MODELS_AUTOLOAD={raw}: {err}"));
        assert_eq!(value, expected, "LLAMA_ARG_MODELS_AUTOLOAD={raw}");
    }
}

/// The three flag groups flattened together, as both server binaries do.
#[derive(clap::Parser)]
struct BoolPairProbe {
    #[command(flatten)]
    cache: crate::cli::cache_args::CacheCompatArgs,
    #[command(flatten)]
    context: crate::cli::context_args::ContextCompatArgs,
    #[command(flatten)]
    slot: crate::cli::slot_args::SlotCompatArgs,
}

impl BoolPairProbe {
    /// Parse `argv`, then apply the runtime env bindings the binaries apply.
    fn resolve(argv: &[&str]) -> anyhow::Result<Self> {
        use clap::Parser;
        let mut full = vec!["probe"];
        full.extend_from_slice(argv);
        let mut probe = Self::try_parse_from(full).map_err(|e| anyhow::anyhow!("{e}"))?;
        super::apply_bool_pair_env_bindings(&mut probe.cache, &mut probe.context, &mut probe.slot)?;
        Ok(probe)
    }
}

const BOOL_PAIR_VARS: [&str; 5] = [
    "LLAMA_ARG_CACHE_PROMPT",
    "LLAMA_ARG_CONT_BATCHING",
    "LLAMA_ARG_CONTEXT_SHIFT",
    "LLAMA_ARG_CACHE_IDLE_SLOTS",
    "LLAMA_ARG_KV_UNIFIED",
];

/// clap used to read these variables itself and count them as present, which
/// made every `--no-*` flag a parse error while its variable was set.
#[test]
fn a_set_bool_pair_variable_no_longer_conflicts_with_the_negative_flag() {
    let _env_guard = env_lock();
    let _guards: Vec<EnvGuard> = BOOL_PAIR_VARS
        .iter()
        .map(|var| EnvGuard::set(var, "true"))
        .collect();

    let probe = BoolPairProbe::resolve(&[
        "--no-cache-prompt",
        "--no-cont-batching",
        "--no-context-shift",
        "--no-cache-idle-slots",
        "--no-kv-unified",
    ])
    .expect("an env value must not conflict with the --no-* flag");

    let cache = probe.cache.resolve().expect("cache group");
    assert_eq!(cache.prompt_cache_enabled, Some(false));
    assert!(cache.single_sequence_decode);
    assert!(
        !probe
            .context
            .resolve()
            .expect("context group")
            .context_shift
    );
    assert!(probe.slot.resolve().is_ok(), "--no-cache-idle-slots wins");
    assert!(!probe.slot.resolve_kv_unified(true, false));
}

#[test]
fn a_falsey_bool_pair_variable_loses_to_the_positive_flag() {
    let _env_guard = env_lock();
    let _guards: Vec<EnvGuard> = BOOL_PAIR_VARS
        .iter()
        .map(|var| EnvGuard::set(var, "0"))
        .collect();

    let probe = BoolPairProbe::resolve(&[
        "--cache-prompt",
        "--cont-batching",
        "--context-shift",
        "--kv-unified",
    ])
    .expect("positive flags parse");

    let cache = probe.cache.resolve().expect("cache group");
    assert_eq!(cache.prompt_cache_enabled, Some(true));
    assert!(!cache.single_sequence_decode);
    assert!(
        probe
            .context
            .resolve()
            .expect("context group")
            .context_shift
    );
    assert!(probe.slot.resolve_kv_unified(false, true));
}

#[test]
fn bool_pair_variables_alone_still_apply() {
    let _env_guard = env_lock();
    let _guards: Vec<EnvGuard> = [
        ("LLAMA_ARG_CACHE_PROMPT", "off"),
        ("LLAMA_ARG_CONT_BATCHING", "No"),
        ("LLAMA_ARG_CONTEXT_SHIFT", "yes"),
        ("LLAMA_ARG_CACHE_IDLE_SLOTS", "f"),
        ("LLAMA_ARG_KV_UNIFIED", "ON"),
    ]
    .iter()
    .map(|(var, value)| EnvGuard::set(var, value))
    .collect();

    let probe = BoolPairProbe::resolve(&[]).expect("env alone resolves");
    assert_eq!(probe.cache.cache_prompt, Some(false));
    assert_eq!(probe.cache.cont_batching, Some(false));
    assert_eq!(probe.context.context_shift, Some(true));
    assert_eq!(probe.slot.cache_idle_slots, Some(false));
    assert_eq!(probe.slot.kv_unified, Some(true));
}

#[test]
fn an_invalid_bool_pair_variable_names_itself() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_KV_UNIFIED", "sometimes");

    let err = BoolPairProbe::resolve(&[])
        .err()
        .expect("a non-boolish value is refused");
    let message = err.to_string();
    assert!(message.contains("LLAMA_ARG_KV_UNIFIED"), "{message}");
    assert!(message.contains("sometimes"), "{message}");

    // An explicit flag means the variable is never read.
    let probe = BoolPairProbe::resolve(&["--no-kv-unified"]).expect("flag wins");
    assert!(probe.slot.no_kv_unified);
}

#[test]
fn into_startup_config_splits_the_socket_and_decode_timeouts() {
    let mut input = sample_input();
    input.timeout = 7;
    input.decode_timeout = 900;
    let cfg = input.into_startup_config().expect("valid");
    assert_eq!(cfg.http_timeout, 7, "--timeout is the socket budget");
    assert_eq!(
        cfg.decode_timeout, 900,
        "--decode-timeout is the decode watchdog"
    );
}

#[test]
fn into_startup_config_rejects_an_unusable_api_prefix() {
    let mut input = sample_input();
    input.api_prefix = "llama".to_string();
    let err = input
        .into_startup_config()
        .expect_err("a prefix without a leading slash must fail startup");
    assert!(format!("{err}").contains("--api-prefix"), "{err}");
}

#[test]
fn into_startup_config_rejects_half_a_tls_configuration() {
    let mut input = sample_input();
    input.ssl_cert_file = Some(PathBuf::from("cert.pem"));
    let err = input
        .into_startup_config()
        .expect_err("a certificate without a key must fail startup");
    assert!(format!("{err}").contains("--ssl-key-file"), "{err}");
}

#[test]
fn into_startup_config_builds_the_b10621_cors_policy() {
    let mut input = sample_input();
    input.cors_origins = "localhost".to_string();
    let cfg = input.into_startup_config().expect("valid");
    assert_eq!(
        cfg.cors_policy.origins,
        crate::server::OriginPolicy::Localhost
    );
}

#[test]
fn into_startup_config_prefers_the_mlxcel_allow_list_when_it_is_set() {
    let mut input = sample_input();
    input.allowed_origins = vec!["https://app.example.com".to_string()];
    let cfg = input.into_startup_config().expect("valid");
    assert!(matches!(
        cfg.cors_policy.origins,
        crate::server::OriginPolicy::AllowList(_)
    ));
}

// ---------------------------------------------------------------------------
// b10621 API-key environment bindings (#1437)
// ---------------------------------------------------------------------------

#[test]
fn llama_api_key_env_adds_to_the_cli_keys_rather_than_shadowing_them() {
    // b10621 applies every environment variable before the command line and
    // both call the same appending handler, so a server started with
    // `LLAMA_API_KEY=env --api-key cli` accepts BOTH. clap's own `env`
    // attribute cannot express that, which is why the fallback exists.
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_API_KEY", "env-key");

    let mut values = vec!["cli-key".to_string()];
    super::env_fallback_api_keys(&mut values);
    assert_eq!(values, vec!["env-key".to_string(), "cli-key".to_string()]);

    let resolved = crate::server::resolve_api_keys(&values, &[]).expect("valid");
    assert!(resolved.accepts("env-key"));
    assert!(resolved.accepts("cli-key"));
}

#[test]
fn llama_api_key_env_alone_configures_a_key() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_API_KEY", "solo-key,second");

    let mut values = Vec::new();
    super::env_fallback_api_keys(&mut values);
    let resolved = crate::server::resolve_api_keys(&values, &[]).expect("valid");
    assert_eq!(resolved.len(), 2);
    assert!(resolved.accepts("solo-key") && resolved.accepts("second"));
}

#[test]
fn llama_arg_api_key_file_env_adds_to_the_cli_files() {
    let _env_guard = env_lock();
    let _guard = EnvGuard::set("LLAMA_ARG_API_KEY_FILE", "/etc/mlxcel/env-keys");

    let mut values = vec![PathBuf::from("/etc/mlxcel/cli-keys")];
    super::env_fallback_api_key_files(&mut values);
    assert_eq!(
        values,
        vec![
            PathBuf::from("/etc/mlxcel/env-keys"),
            PathBuf::from("/etc/mlxcel/cli-keys"),
        ]
    );
}

#[test]
fn into_startup_config_carries_every_api_key_source() {
    let mut input = sample_input();
    input.api_keys = vec!["a,b".to_string()];
    input.api_key_files = Vec::new();
    let cfg = input.into_startup_config().expect("valid");
    assert_eq!(cfg.api_keys, vec!["a,b".to_string()]);
    assert!(cfg.api_key_files.is_empty());
}

// ── b10621 reasoning template kwargs (issue #1447) ──────────────────────────

mod reasoning_template_kwargs {
    use super::super::apply_reasoning_template_kwargs;
    use crate::server::chat_template_kwargs::ChatTemplateKwargs;
    use serde_json::{Value, json};

    fn base(pairs: &[(&str, Value)]) -> Option<ChatTemplateKwargs> {
        if pairs.is_empty() {
            return None;
        }
        let mut kwargs = ChatTemplateKwargs::new();
        for (key, value) in pairs {
            kwargs.set(key, value.clone());
        }
        Some(kwargs)
    }

    fn apply(
        start: &[(&str, Value)],
        flags: &[(&str, Option<Value>)],
    ) -> Option<ChatTemplateKwargs> {
        let flags: Vec<(String, Option<Value>)> = flags
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect();
        apply_reasoning_template_kwargs(base(start), &flags, &mut Vec::new())
    }

    #[test]
    fn no_flags_leaves_the_base_untouched() {
        assert!(apply(&[], &[]).is_none());
        let kept = apply(&[("a", json!(1))], &[]).expect("base survives");
        assert_eq!(kept.get("a"), Some(&json!(1)));
    }

    #[test]
    fn a_flag_writes_its_key_onto_an_absent_base() {
        let merged = apply(&[], &[("enable_thinking", Some(json!(true)))]).expect("some");
        assert_eq!(merged.get("enable_thinking"), Some(&json!(true)));
    }

    #[test]
    fn a_flag_wins_over_the_same_key_from_chat_template_kwargs() {
        // b10621 applies whichever handler ran last and deprecates setting
        // `enable_thinking` through the kwargs, so the dedicated flag wins.
        let merged = apply(
            &[("enable_thinking", json!(true)), ("other", json!("keep"))],
            &[("enable_thinking", Some(json!(false)))],
        )
        .expect("some");
        assert_eq!(merged.get("enable_thinking"), Some(&json!(false)));
        assert_eq!(
            merged.get("other"),
            Some(&json!("keep")),
            "unrelated kwargs must survive"
        );
    }

    #[test]
    fn an_erase_removes_the_key_rather_than_setting_a_sentinel() {
        // `--reasoning-effort default` calls
        // `default_template_kwargs.erase("reasoning_effort")` upstream. A
        // template testing `reasoning_effort is defined` must see it undefined,
        // so a null sentinel would not do.
        let merged = apply(
            &[("reasoning_effort", json!("high")), ("other", json!(1))],
            &[("reasoning_effort", None)],
        )
        .expect("some");
        assert_eq!(merged.get("reasoning_effort"), None);
        assert_eq!(merged.get("other"), Some(&json!(1)));
    }

    #[test]
    fn erasing_a_key_that_was_never_set_is_a_no_op() {
        let merged = apply(&[("other", json!(1))], &[("reasoning_effort", None)]).expect("some");
        assert_eq!(merged.get("reasoning_effort"), None);
        assert_eq!(merged.get("other"), Some(&json!(1)));
    }

    #[test]
    fn a_per_request_kwarg_still_wins_over_both() {
        // The layering here is the SERVER default; the request map is applied
        // over it by `merge_server_and_request`, which is the precedence the
        // whole chain depends on.
        let server = apply(&[], &[("enable_thinking", Some(json!(false)))]);
        let mut per_request = ChatTemplateKwargs::new();
        per_request.set("enable_thinking", json!(true));
        let merged = crate::server::chat_template_kwargs::merge_server_and_request(
            server.as_ref(),
            &per_request,
        );
        assert_eq!(
            merged.get("enable_thinking"),
            Some(&json!(true)),
            "a per-request kwarg outranks both the flag and --chat-template-kwargs"
        );
    }
}

// ── Runtime vs fused LoRA channel selection (#1439) ─────────────────────────

/// A temporary adapter directory that parses as a LoRA adapter. The startup
/// path reads `adapter_config.json` (the runtime set needs each adapter's
/// `alpha / rank`) and validates the directory exists, so a bare path will not
/// do.
fn stub_adapter_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mlxcel-lora-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("adapter dir");
    std::fs::write(
        dir.join("adapter_config.json"),
        r#"{"fine_tune_type":"lora","lora_parameters":{"rank":8,"scale":2.0}}"#,
    )
    .expect("adapter config");
    dir
}

/// The b10621 spellings serve unfused by default: the specification reaches
/// the inventory route, the shared scale handles exist, and no adapter is
/// baked into the weights.
#[test]
fn b10621_lora_spellings_select_the_runtime_channel() {
    let dir = stub_adapter_dir("runtime");
    let mut input = sample_input();
    input.adapter_path = None;
    input.lora = Some(dir.to_string_lossy().into_owned());
    let startup = input.into_startup_config().expect("valid startup input");
    assert!(
        startup.lora_runtime.is_some(),
        "the default b10621 path serves adapters unfused"
    );
    assert_eq!(startup.lora_adapters.len(), 1);
    assert!(
        startup.adapter_path.is_none(),
        "the runtime channel never takes the fused single-adapter path"
    );
}

/// `--lora-fuse` opts back into fusing, and the single unscaled adapter keeps
/// the pre-#1439 `adapter_path` load. The specification still reaches
/// `lora_adapters`, which is what `GET /lora-adapters` reports: leaving it
/// empty made the inventory answer `[]` for a server started with `--lora`.
#[test]
fn lora_fuse_keeps_the_legacy_load_and_still_reports_the_adapter() {
    let dir = stub_adapter_dir("fused");
    let mut input = sample_input();
    input.adapter_path = None;
    input.lora = Some(dir.to_string_lossy().into_owned());
    input.lora_fuse = true;
    let startup = input.into_startup_config().expect("valid startup input");
    assert!(
        startup.lora_runtime.is_none(),
        "--lora-fuse has no runtime scale handles"
    );
    assert_eq!(
        startup.adapter_path.as_deref(),
        Some(dir.as_path()),
        "the trivial single-adapter case keeps the pre-#1439 load channel"
    );
    assert_eq!(
        startup.lora_adapters.len(),
        1,
        "the inventory route must still see the adapter"
    );
}

/// A scaled fused adapter does not travel as `adapter_path`, so the external
/// prefix key must take it from the specifications (issue #4620).
#[test]
fn a_scaled_fused_adapter_reaches_the_external_prefix_key() {
    use crate::distributed::external_prefix::identity::ModelIdentity;
    let dir = stub_adapter_dir("fusedscaled");
    let revision = |scale: &str| {
        let mut input = sample_input();
        input.adapter_path = None;
        input.lora_scaled = Some(format!("{}:{scale}", dir.to_string_lossy()));
        input.lora_fuse = true;
        let startup = input.into_startup_config().expect("valid startup input");
        let adapters = crate::server::model_provider::model_worker::fused_adapters(
            startup.adapter_path.as_deref(),
            &startup.lora_adapters,
        );
        ModelIdentity::fused_adapters_revision(&adapters).unwrap()
    };
    assert_eq!(
        revision("1.0"),
        ModelIdentity::adapter_digest(Some(&dir)).unwrap()
    );
    assert_ne!(
        revision("0.5"),
        ModelIdentity::adapter_digest(None).unwrap()
    );
    assert_ne!(revision("0.5"), revision("0.25"));
}

/// `--lora-init-without-apply` starts every adapter at 0.0 on the runtime
/// channel, which is exactly upstream's initial state and the only state from
/// which a later `POST /lora-adapters` can raise them.
#[test]
fn init_without_apply_loads_at_zero_on_the_runtime_channel() {
    let dir = stub_adapter_dir("initzero");
    let mut input = sample_input();
    input.adapter_path = None;
    input.lora = Some(dir.to_string_lossy().into_owned());
    input.lora_init_without_apply = true;
    let startup = input.into_startup_config().expect("valid startup input");
    let runtime = startup.lora_runtime.expect("runtime set");
    assert_eq!(runtime.server_scales(), vec![0.0]);
    assert_eq!(runtime.adapters[0].handle.get(), 0.0);
}

/// A single unscaled adapter still loads under tensor parallelism, on the
/// fused channel the parallel loaders require. Reporting it must not turn
/// that into the multi-adapter refusal.
#[test]
fn a_single_adapter_under_tensor_parallelism_is_still_accepted() {
    let dir = stub_adapter_dir("tp");
    let mut input = sample_input();
    input.adapter_path = None;
    input.lora = Some(dir.to_string_lossy().into_owned());
    input.tp_size = 2;
    let startup = input.into_startup_config().expect("valid startup input");
    assert!(startup.lora_runtime.is_none());
    assert_eq!(startup.adapter_path.as_deref(), Some(dir.as_path()));
}

/// A scaled adapter under tensor parallelism is still refused: the parallel
/// loaders take the single-adapter channel only.
#[test]
fn a_scaled_adapter_under_tensor_parallelism_is_refused() {
    let dir = stub_adapter_dir("tpscaled");
    let mut input = sample_input();
    input.adapter_path = None;
    input.lora_scaled = Some(format!("{}:0.5", dir.to_string_lossy()));
    input.tp_size = 2;
    let err = input
        .into_startup_config()
        .expect_err("a scaled adapter cannot fuse under tensor parallelism");
    assert!(
        err.to_string().contains("tensor or pipeline parallelism"),
        "unexpected error: {err}"
    );
}

/// `--grammar` / `--grammar-file` / `--json-schema` / `--json-schema-file`
/// reach `ServerConfig.default_grammar` (#1485).
mod grammar_flags {
    use super::*;
    use crate::cli::grammar_args::GrammarSourceArg;

    fn config_for(source: GrammarSourceArg) -> crate::server::ServerConfig {
        let mut input = sample_input();
        input.grammar_source = Some(source);
        let startup = input
            .into_startup_config()
            .expect("a valid grammar source resolves");
        crate::server::startup::build_server_config(&startup, Default::default())
    }

    #[test]
    fn the_grammar_flag_becomes_the_server_default_grammar() {
        let config = config_for(GrammarSourceArg::Gbnf("root ::= \"a\"\n".to_string()));
        let grammar = config
            .default_grammar
            .as_ref()
            .expect("the flag sets a server-wide default");
        assert_eq!(grammar.gbnf.as_deref(), Some("root ::= \"a\"\n"));
        assert!(grammar.schema.is_none());
        assert!(!grammar.lazy);
    }

    #[test]
    fn the_json_schema_flag_becomes_the_server_default_grammar() {
        let config = config_for(GrammarSourceArg::Schema(
            "{\"type\":\"object\"}".to_string(),
        ));
        let grammar = config
            .default_grammar
            .as_ref()
            .expect("the flag sets a server-wide default");
        assert!(grammar.gbnf.is_none());
        assert_eq!(
            grammar.schema.as_ref().and_then(|s| s.get("type")),
            Some(&serde_json::json!("object"))
        );
    }

    #[test]
    fn no_flag_leaves_the_server_default_unset() {
        let startup = sample_input()
            .into_startup_config()
            .expect("the sample input resolves");
        let config = crate::server::startup::build_server_config(&startup, Default::default());
        assert!(config.default_grammar.is_none());
    }

    #[test]
    fn a_malformed_json_schema_flag_fails_startup() {
        let mut input = sample_input();
        input.grammar_source = Some(GrammarSourceArg::Schema("{not json".to_string()));
        assert!(
            input.into_startup_config().is_err(),
            "b10621 converts a schema inside its argument handler, so a bad one aborts startup"
        );
    }
}

// ── image-only serving (#2825) ─────────────────────────────────────────────

/// The startup input both binaries build for `--image-model <dir>` with no
/// model source: an empty chat path and the resolved image checkpoint.
fn image_only_input() -> ServerStartupInput {
    let mut input = sample_input();
    input.model_path = PathBuf::new();
    input.model_alias = None;
    input.image_model_path = Some(PathBuf::from("models/flux-checkpoint"));
    input
}

#[test]
fn image_model_without_a_model_source_selects_image_only_serving() {
    let startup = image_only_input()
        .into_startup_config()
        .expect("image-only input resolves");
    assert_eq!(
        startup.embedding_serving_mode,
        crate::server::config::EmbeddingServingMode::ImageOnly
    );
    assert!(
        startup.model_path.as_os_str().is_empty(),
        "image-only has no chat checkpoint"
    );
}

#[test]
fn a_model_source_keeps_the_two_model_shape() {
    // `-m --image-model` must stay exactly as it was: no mode restriction.
    let mut input = sample_input();
    input.image_model_path = Some(PathBuf::from("models/flux-checkpoint"));
    let startup = input
        .into_startup_config()
        .expect("two-model input resolves");
    assert_eq!(
        startup.embedding_serving_mode,
        crate::server::config::EmbeddingServingMode::Any
    );
    assert_eq!(startup.model_path, PathBuf::from("models/foo"));
}

#[test]
fn music_model_without_a_model_source_selects_music_only_serving() {
    let mut input = image_only_input();
    input.image_model_path = None;
    input.music_model_path = Some(PathBuf::from("models/a-song-model"));
    input.music_request_timeout_secs = 7;
    let startup = input.into_startup_config().expect("resolves");
    assert_eq!(
        startup.embedding_serving_mode,
        crate::server::config::EmbeddingServingMode::MusicOnly
    );
    assert_eq!(startup.music_request_timeout_secs, 7);
    assert!(startup.music_model_path.is_some());

    let mut input = image_only_input();
    input.music_model_path = Some(PathBuf::from("models/a-song-model"));
    let Err(error) = input.into_startup_config() else {
        panic!("two side models need a chat model");
    };
    let message = error.to_string();
    assert!(message.contains("--image-model"), "{message}");
    assert!(message.contains("--music-model"), "{message}");
}

#[test]
fn image_only_names_each_conflicting_flag() {
    type Mutator = fn(&mut ServerStartupInput);
    let cases: [(&str, Mutator); 7] = [
        ("--models-dir", |input| {
            input.router_models_dir = Some(PathBuf::from("models"));
        }),
        ("--models-preset", |input| {
            input.models_preset = Some(PathBuf::from("presets.ini"));
        }),
        ("--webui", |input| input.webui_enabled = true),
        ("--embedding-model", |input| {
            input.embedding_model_path = Some(PathBuf::from("models/embed"));
        }),
        ("--reranker-model", |input| {
            input.reranker_model_path = Some(PathBuf::from("models/rerank"));
        }),
        ("--embeddings", |input| {
            input.embedding_compat.embedding = true;
        }),
        ("--reranking", |input| {
            input.embedding_compat.rerank = true;
        }),
    ];

    for (flag, mutate) in cases {
        let mut input = image_only_input();
        mutate(&mut input);
        let err = input
            .into_startup_config()
            .expect_err("image-only must refuse this combination");
        let message = err.to_string();
        assert!(message.contains("--image-model"), "{flag}: {message}");
        assert!(message.contains(flag), "{flag}: {message}");
    }
}

/// Bytes the scheduler's per-layer modes hold for `groups` of
/// `(layers, elems_per_token, window)` at `ctx`, batch 1: FP16 layers 2 bytes
/// per element, INT8 layers 1. The last layer is the last group's.
fn runtime_kv_bytes(
    modes: &[mlxcel_core::cache::KVCacheMode],
    layers: &[(u64, Option<u64>)],
    ctx: u64,
) -> u64 {
    assert_eq!(modes.len(), layers.len());
    modes
        .iter()
        .zip(layers)
        .map(|(mode, (elems, window))| {
            let eb = if *mode == mlxcel_core::cache::KVCacheMode::Int8 {
                1
            } else {
                2
            };
            elems * window.map_or(ctx, |w| ctx.min(w)) * eb
        })
        .sum()
}

/// `--kv-bits 8` keeps the last layer FP16 under `--kv-skip-last-layer`, so
/// the serve preflight and prompt-cache sizing must charge that layer at FP16
/// width: at least what the runtime layer modes hold, below the all-FP16
/// figure, and all INT8 when the skip is off (#3153).
#[test]
fn int8_sizing_charges_the_fp16_last_layer() {
    use crate::execution::kv_arch::estimate_kv_arch_from_config;
    use mlxcel_core::cache::{BatchKvQuantConfig, KVCacheMode, KvQuantScheme};

    let ctx = 8192;
    let size = |cfg: &serde_json::Value, skip: bool| {
        let batch = BatchKvQuantConfig::new(KvQuantScheme::Uniform, 8, 64, skip).unwrap();
        let sizing = super::kv_mode_for_batch(KVCacheMode::Fp16, &batch);
        assert_eq!(sizing.mode, KVCacheMode::Int8);
        assert_eq!(sizing.fp16_last_layer, skip);
        estimate_kv_arch_from_config(cfg, ctx, sizing, 1)
            .unwrap()
            .total_bytes
    };
    let fp16 = |cfg: &serde_json::Value| {
        estimate_kv_arch_from_config(cfg, ctx, KVCacheMode::Fp16, 1)
            .unwrap()
            .total_bytes
    };
    let modes = |skip: bool, n: usize| {
        BatchKvQuantConfig::new(KvQuantScheme::Uniform, 8, 64, skip)
            .unwrap()
            .resolve_layer_modes(n)
    };

    // Dense llama: 8 layers, 2 kv heads x 128 head_dim.
    let llama = serde_json::json!({
        "model_type": "llama",
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
    });
    let dense_layers = vec![(2 * 2 * 128, None); 8];
    let skip = size(&llama, true);
    assert!(skip >= runtime_kv_bytes(&modes(true, 8), &dense_layers, ctx));
    assert!(skip < fp16(&llama));
    assert_eq!(skip, runtime_kv_bytes(&modes(true, 8), &dense_layers, ctx));
    let all_int8 = size(&llama, false);
    assert_eq!(
        all_int8,
        runtime_kv_bytes(&modes(false, 8), &dense_layers, ctx)
    );
    assert_eq!(all_int8 * 2, fp16(&llama));
    assert!(all_int8 < skip);

    // Gemma 4 style stack: 5 sliding layers (window 1024) then a global one,
    // which is the last layer the runtime keeps at FP16.
    let gemma = serde_json::json!({
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "num_hidden_layers": 6,
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
            "num_global_key_value_heads": 4,
            "head_dim": 256,
            "global_head_dim": 512,
            "sliding_window": 1024,
            "layer_types": [
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention"
            ],
        },
    });
    let mut gemma_layers = vec![(2 * 16 * 256, Some(1024)); 5];
    gemma_layers.push((2 * 4 * 512, None));
    let skip = size(&gemma, true);
    assert!(skip >= runtime_kv_bytes(&modes(true, 6), &gemma_layers, ctx));
    assert!(skip < fp16(&gemma));
    let all_int8 = size(&gemma, false);
    assert_eq!(
        all_int8,
        runtime_kv_bytes(&modes(false, 6), &gemma_layers, ctx)
    );
    assert!(all_int8 < skip);

    // Skipping has nothing to skip when the table is off or a Turbo mode.
    let off = BatchKvQuantConfig::default();
    let sizing = super::kv_mode_for_batch(KVCacheMode::Fp16, &off);
    assert!(!sizing.fp16_last_layer);
}

/// A model directory whose `config.json` carries only `model_type`.
fn kv_quant_model_dir(model_type: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        format!("{{\"model_type\": \"{model_type}\"}}"),
    )
    .expect("write config.json");
    dir
}

/// `--kv-bits 8` is held on DeepSeek V2 in both absorption states (the affine
/// MLA latent under absorbed decode, per-head int8 without it, issue #3155),
/// and the serve preflight sizes that mode. It is also held on `deepseek_v3`,
/// whose int8 cache stores the affine latent (issue #3160). A latent-pair
/// family outside that list still has it taken off, and `--kv-quant-scheme turboquant` is still taken off V2 while
/// it absorbs. `--kv-bits 4` uniform stays a startup error: 4-bit failed the
/// quality gate, so no mode backs it.
#[test]
fn kv_bits_8_is_held_on_deepseek_v2() {
    use mlxcel_core::cache::{BatchKvQuantConfig, KVCacheMode, KvQuantScheme};

    let uniform8 = || BatchKvQuantConfig::new(KvQuantScheme::Uniform, 8, 64, true).unwrap();
    let absorbed = mlxcel_core::mla::absorbed_enabled();

    let v2 = kv_quant_model_dir("deepseek_v2");
    let mut batch = uniform8();
    assert_eq!(
        super::disable_batch_kv_quant_for_family(&mut batch, v2.path()),
        None
    );
    assert_eq!(batch.base_mode(), KVCacheMode::Int8);
    let sizing = super::effective_serve_kv_cache_mode(KVCacheMode::Fp16, uniform8(), v2.path());
    assert_eq!(sizing.mode, KVCacheMode::Int8);
    assert!(sizing.fp16_last_layer);

    let v3 = kv_quant_model_dir("deepseek_v3");
    let mut batch = uniform8();
    assert_eq!(
        super::disable_batch_kv_quant_for_family(&mut batch, v3.path()),
        None
    );
    assert_eq!(batch.base_mode(), KVCacheMode::Int8);

    // Every family in `mla::QUANTIZED_LATENT_FAMILIES` holds it too; the
    // other latent-pair families, GLM-4.7-Flash among them (issue #3161),
    // still have it taken off.
    for &family in mlxcel_core::mla::MLA_LATENT_CACHE_FAMILIES {
        let dir = kv_quant_model_dir(family);
        let mut batch = uniform8();
        let refused = super::disable_batch_kv_quant_for_family(&mut batch, dir.path());
        if mlxcel_core::mla::stores_quantized_latent_pair(family) {
            assert_eq!(refused, None, "{family}");
            assert_eq!(batch.base_mode(), KVCacheMode::Int8, "{family}");
        } else {
            assert_eq!(refused, Some(KVCacheMode::Int8), "{family}");
            assert!(!batch.is_enabled(), "{family}");
        }
    }

    let mut turbo = BatchKvQuantConfig::new(KvQuantScheme::TurboQuant, 4, 64, true).unwrap();
    let refused = super::disable_batch_kv_quant_for_family(&mut turbo, v2.path());
    assert_eq!(refused.is_some(), absorbed);
    assert_eq!(turbo.is_enabled(), !absorbed);

    let err = BatchKvQuantConfig::new(KvQuantScheme::Uniform, 4, 64, true).unwrap_err();
    assert!(err.contains("--kv-bits 4"), "{err}");
}

/// An absorbed MLA latent is grouped in 64s only, so a different
/// `--kv-group-size` fails startup for such a model rather than being accepted
/// and ignored. Models that do not store a quantized latent are unaffected.
#[test]
fn kv_group_size_other_than_64_is_rejected_for_a_quantized_latent() {
    let v2 = kv_quant_model_dir("deepseek_v2");
    let mut input = sample_input();
    input.model_path = v2.path().to_path_buf();
    input.kv_bits = 8;
    input.kv_group_size = 32;
    let result = input.into_startup_config();
    if mlxcel_core::mla::absorbed_enabled() {
        let err = result.expect_err("group size 32 must fail startup");
        let text = err.to_string();
        assert!(text.contains("--kv-group-size 32"), "{text}");
        assert!(text.contains("groups of 64"), "{text}");
    } else {
        result.expect("per-head int8 does not read the group size");
    }

    let mut input = sample_input();
    input.model_path = v2.path().to_path_buf();
    input.kv_bits = 8;
    input.kv_group_size = 64;
    input
        .into_startup_config()
        .expect("group size 64 is the latent's own");

    let llama = kv_quant_model_dir("llama");
    let mut input = sample_input();
    input.model_path = llama.path().to_path_buf();
    input.kv_bits = 8;
    input.kv_group_size = 32;
    input
        .into_startup_config()
        .expect("per-head int8 does not read the group size");
}

/// `--mla-latent-quant` at server startup (issue #3179): the option in force
/// is carried in the startup config, decides the KV cache mode of a model
/// that holds an MLA latent, takes the `--kv-bits` table off such a model,
/// and raises its warnings once as startup notices.
#[test]
fn mla_latent_quant_reaches_the_startup_config_and_decides_an_mla_model() {
    use mlxcel_core::mla::MlaLatentQuant::{Auto, Fp16, Int4, Int8};
    use mlxcel_core::mla::with_mla_latent_quant;

    let glm = kv_quant_model_dir("glm4_moe_lite");
    let startup = |option, flag, kv_bits: i32, legacy: Option<&str>| {
        with_mla_latent_quant(option, || {
            let mut input = sample_input();
            input.model_path = glm.path().to_path_buf();
            input.mla_latent_quant = flag;
            input.kv_bits = kv_bits;
            input.kv_cache_mode_legacy = legacy.map(str::to_string);
            input.into_startup_config()
        })
    };
    let count = |startup: &crate::server::ServerStartupConfig, needle: &str| {
        startup
            .startup_notices
            .iter()
            .filter(|notice| notice.message.contains(needle))
            .count()
    };

    // Unset: GLM keeps fp16 and nothing is said about the option.
    let auto = startup(Auto, None, 0, None).expect("auto");
    assert_eq!(auto.mla_latent_quant, Auto);
    assert_eq!(auto.kv_cache_mode, KVCacheMode::Fp16);
    assert_eq!(count(&auto, "mla-latent-quant"), 0);

    // int4, from the flag or from the environment variable (flag absent).
    for flag in [Some(Int4), None] {
        let int4 = startup(Int4, flag, 0, None).expect("int4");
        assert_eq!(int4.mla_latent_quant, Int4);
        assert_eq!(int4.kv_cache_mode, KVCacheMode::Int8);
        assert_eq!(count(&int4, "is experimental"), 1);
        assert_eq!(count(&int4, "disagree on the MLA latent precision"), 0);
    }

    // `--kv-bits 8` under int4: the table steps aside, so the last layer is
    // not left fp16, and the disagreement is named once.
    let int4 = startup(Int4, Some(Int4), 8, None).expect("int4 with --kv-bits 8");
    assert_eq!(int4.kv_cache_mode, KVCacheMode::Int8);
    assert!(!int4.batch_kv_quant.is_enabled());
    assert_eq!(count(&int4, "disagree on the MLA latent precision"), 1);
    assert_eq!(count(&int4, "is experimental"), 1);
    assert_eq!(count(&int4, "--kv-bits 8 is not applied"), 1);
    assert_eq!(count(&int4, "cannot hold"), 0);

    // fp16 under `--kv-cache-mode int8`: fp16 caches and one line naming both.
    let fp16 = startup(Fp16, Some(Fp16), 0, Some("int8")).expect("fp16");
    assert_eq!(fp16.kv_cache_mode, KVCacheMode::Fp16);
    assert_eq!(count(&fp16, "disagree on the MLA latent precision"), 1);
    assert_eq!(count(&fp16, "is experimental"), 0);

    // A flag the process did not apply is a startup error, not a silent no-op.
    let err = startup(Int8, Some(Int4), 0, None).expect_err("flag and process disagree");
    assert!(err.to_string().contains("was not applied"), "{err}");

    // A model with no MLA latent keeps its table and gets the ignored line.
    let llama = kv_quant_model_dir("llama");
    let ignored = with_mla_latent_quant(Fp16, || {
        let mut input = sample_input();
        input.model_path = llama.path().to_path_buf();
        input.mla_latent_quant = Some(Fp16);
        input.kv_bits = 8;
        input.into_startup_config()
    })
    .expect("llama");
    assert!(ignored.batch_kv_quant.is_enabled());
    assert_eq!(count(&ignored, "is ignored"), 1);

    // The serve preflight sizes what startup builds.
    with_mla_latent_quant(Int4, || {
        let sizing = super::effective_serve_kv_cache_mode(
            KVCacheMode::Fp16,
            mlxcel_core::cache::BatchKvQuantConfig::new(
                mlxcel_core::cache::KvQuantScheme::Uniform,
                8,
                64,
                true,
            )
            .unwrap(),
            glm.path(),
        );
        assert_eq!(sizing.mode, KVCacheMode::Int8);
        assert!(!sizing.fp16_last_layer);
    });
}

#[test]
fn value_less_server_flag_envs_follow_b10621s_truthy_set() {
    let _env_guard = env_lock();
    // b10621 turns the flag on for exactly these four spellings and ignores
    // every other value without an error (`TRUE` and `yes` included).
    for (value, expected) in [
        ("1", true),
        ("on", true),
        ("enabled", true),
        ("true", true),
        ("0", false),
        ("false", false),
        ("", false),
        ("yes", false),
        ("TRUE", false),
    ] {
        let _metrics = EnvGuard::set(super::LLAMA_ARG_ENDPOINT_METRICS, value);
        let _props = EnvGuard::set(super::LLAMA_ARG_ENDPOINT_PROPS, value);
        let _reuse_port = EnvGuard::set(super::LLAMA_ARG_REUSE_PORT, value);
        let mut flags = (false, false, false);
        super::env_fallback_value_less_server_flags(&mut flags.0, &mut flags.1, &mut flags.2);
        assert_eq!(flags, (expected, expected, expected), "value {value:?}");
    }
    // Each variable drives only its own flag.
    let _metrics = EnvGuard::set(super::LLAMA_ARG_ENDPOINT_METRICS, "1");
    let mut flags = (false, false, false);
    super::env_fallback_value_less_server_flags(&mut flags.0, &mut flags.1, &mut flags.2);
    assert_eq!(flags, (true, false, false));
    // The environment can only turn a flag on, never off a command-line one.
    let _metrics = EnvGuard::set(super::LLAMA_ARG_ENDPOINT_METRICS, "0");
    let mut flags = (true, true, true);
    super::env_fallback_value_less_server_flags(&mut flags.0, &mut flags.1, &mut flags.2);
    assert_eq!(flags, (true, true, true));
}

#[test]
fn max_num_batched_tokens_unset_stays_unset() {
    assert_eq!(resolve_max_num_batched_tokens(None, 0, 4), Ok(None));
    assert_eq!(resolve_max_num_batched_tokens(None, 4096, 32), Ok(None));
}

#[test]
fn max_num_batched_tokens_rejects_zero() {
    assert!(resolve_max_num_batched_tokens(Some(0), 4096, 4).is_err());
    assert!(resolve_max_num_batched_tokens(Some(0), 0, 4).is_err());
}

#[test]
fn max_num_batched_tokens_rejects_more_than_ctx_times_parallel() {
    assert_eq!(
        resolve_max_num_batched_tokens(Some(16384), 4096, 4),
        Ok(Some(16384))
    );
    assert!(resolve_max_num_batched_tokens(Some(16385), 4096, 4).is_err());
    // `--ctx-size 0` is the model's own context, unknown here: only the zero
    // check applies.
    assert_eq!(
        resolve_max_num_batched_tokens(Some(1 << 20), 0, 4),
        Ok(Some(1 << 20))
    );
}

/// Without `--max-queue-depth` the prefill queue holds at least one wave of
/// `--parallel` requests; an explicit value is kept as given, smaller or not.
#[test]
fn max_queue_depth_defaults_to_the_slot_count_when_that_is_larger() {
    let mut wide = sample_input();
    wide.max_batch_size = None;
    wide.n_parallel = 64;
    wide.max_queue_depth = None;
    let startup = wide.into_startup_config().expect("valid input");
    assert_eq!(startup.max_queue_depth, 64);

    let mut narrow = sample_input();
    narrow.max_batch_size = None;
    narrow.n_parallel = 8;
    narrow.max_queue_depth = None;
    let startup = narrow.into_startup_config().expect("valid input");
    assert_eq!(startup.max_queue_depth, 32);

    let mut batch = sample_input();
    batch.max_batch_size = Some(48);
    batch.n_parallel = 4;
    batch.max_queue_depth = None;
    let startup = batch.into_startup_config().expect("valid input");
    assert_eq!(startup.max_queue_depth, 48);

    let mut explicit = sample_input();
    explicit.max_batch_size = None;
    explicit.n_parallel = 64;
    explicit.max_queue_depth = Some(16);
    let startup = explicit.into_startup_config().expect("valid input");
    assert_eq!(startup.max_queue_depth, 16);
}

#[test]
fn budget_with_no_batch_warns_only_when_both_are_set() {
    for (budget, no_batch, expected) in [
        (Some(16), true, true),
        (Some(16), false, false),
        (None, true, false),
    ] {
        let mut input = sample_input();
        input.max_num_batched_tokens = budget;
        input.no_batch = no_batch;
        let startup = input.into_startup_config().expect("valid startup flags");
        assert_eq!(
            startup.startup_notices.iter().any(|notice| notice.message ==
                "warning: --max-num-batched-tokens is ignored with --no-batch: there is no batch scheduler to budget"),
            expected
        );
    }
}

#[test]
fn budget_below_parallel_is_accepted_with_a_warning() {
    let mut input = sample_input();
    input.max_batch_size = Some(4);
    input.max_num_batched_tokens = Some(3);
    let startup = input
        .into_startup_config()
        .expect("valid budget below parallel");
    assert_eq!(startup.max_num_batched_tokens, Some(3));
    assert!(startup.startup_notices.iter().any(|notice| {
        notice
            .message
            .contains("--max-num-batched-tokens 3 is below --parallel 4")
            && notice.message.contains("runs decode only")
    }));
}

/// Auto `--parallel` keeps upstream's 4 slots except on a discrete CUDA
/// device, which takes the largest candidate that fits its memory. With no
/// flags, Gemma 4 31B on a B200 served 490 tok/s from c=8 up on 4 slots and
/// rejected requests at c=64.
#[test]
fn auto_parallel_sizes_slots_from_memory_only_on_discrete_cuda() {
    use super::{AUTO_PARALLEL_CANDIDATES, auto_parallel_slots, resolve_n_parallel};
    // Apple Silicon and unified-memory CUDA keep upstream's auto.
    assert_eq!(auto_parallel_slots(false, |_| true), 4);
    // A discrete device takes the largest candidate that fits.
    assert_eq!(
        auto_parallel_slots(true, |_| true),
        AUTO_PARALLEL_CANDIDATES[0]
    );
    assert_eq!(auto_parallel_slots(true, |n| n <= 40), 32);
    assert_eq!(auto_parallel_slots(true, |n| n <= 8), 8);
    // Nothing above 4 fits: upstream's 4, never fewer.
    assert_eq!(auto_parallel_slots(true, |_| false), 4);
    // The model-free resolution stays upstream's.
    assert_eq!(resolve_n_parallel(-1), Ok(4));
}

/// An explicit `--parallel N`, and a modelless server, never consult memory.
#[test]
fn explicit_parallel_and_modelless_auto_keep_their_slot_count() {
    use super::resolve_n_parallel_for_model;
    let tmp = tempfile::tempdir().unwrap();
    assert_eq!(resolve_n_parallel_for_model(7, tmp.path()), Ok(7));
    assert_eq!(
        resolve_n_parallel_for_model(-1, std::path::Path::new("")),
        Ok(4)
    );
    // A directory with no checkpoint gives no exact weight figure: 4.
    assert_eq!(resolve_n_parallel_for_model(-1, tmp.path()), Ok(4));
    assert!(resolve_n_parallel_for_model(0, tmp.path()).is_err());
}

#[test]
fn reasoning_is_preserved_by_default_and_every_explicit_choice_wins() {
    let resolved = |kwargs: Option<&str>, flag: Option<bool>| {
        let mut input = sample_input();
        input.chat_template_kwargs = kwargs.map(str::to_string);
        if let Some(value) = flag {
            input.chat_compat.template_kwargs = vec![(
                "preserve_reasoning".to_string(),
                Some(serde_json::Value::Bool(value)),
            )];
        }
        let config = input.into_startup_config().expect("valid");
        let kwargs = config.chat_template_kwargs.expect("always resolved");
        kwargs
            .get("preserve_reasoning")
            .and_then(serde_json::Value::as_bool)
    };
    assert_eq!(resolved(None, None), Some(true));
    assert_eq!(resolved(Some(r#"{"custom": 1}"#), None), Some(true));
    assert_eq!(resolved(None, Some(false)), Some(false));
    let off = Some(r#"{"preserve_reasoning": false}"#);
    assert_eq!(resolved(off, None), Some(false));
    assert_eq!(resolved(off, Some(true)), Some(true));
}
