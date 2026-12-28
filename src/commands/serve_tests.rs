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
    build_startup_input, run_music_memory_preflight, serve_preflight_batch, serve_preflight_ctx_len,
};

fn sample_args() -> crate::ServeArgs {
    crate::ServeArgs {
        sleep_idle_seconds: -1,
        context_compat: Default::default(),
        slot_compat: Default::default(),
        // `--help` / `--usage` is a clap `ArgAction::Help` argument declared by
        // hand on `ServeArgs` (#1448); it never carries a parsed value.
        help: None,
        model: Some(PathBuf::from("models/foo")),
        hf_repo: None,
        hf_token: None,
        offline: false,
        hf_file: None,
        model_url: None,
        docker_repo: None,
        revision: None,
        adapter: Some("adapters/bar".to_string()),
        lora_scaled: None,
        lora_init_without_apply: false,
        lora_fuse: false,
        alias: Some("alias".to_string()),
        host: "127.0.0.1".to_string(),
        port: 9000,
        api_key: vec!["secret".to_string()],
        api_key_file: vec![PathBuf::from("api.key")],
        n_parallel: 3,
        ctx_size: 8192,
        max_kv_size: 0,
        kv_cache_budget: None,
        kv_admission_watermark: None,
        gpu_memory_utilization: None,
        enable_vlm_prefix_cache: false,
        external_prefix: Default::default(),
        allowed_origins: Vec::new(),
        startup_notices: Vec::new(),
        n_predict: 128,
        // An existing path: `--draft-model` resolves like `-m`, and a value that
        // does not exist would be fetched as a repo id.
        draft_model: Some(std::env::temp_dir()),
        draft_max: 4,
        prompt_lookup_max_batch:
            mlxcel::server::speculative_dispatch::DEFAULT_PROMPT_LOOKUP_MAX_BATCH,
        max_batch_size: Some(4),
        no_batch: false,
        max_queue_depth: Some(32),
        audio_queue_depth: 8,
        audio_request_timeout_secs: 120,
        embedding_model: None,
        image_model: None,
        music_model: None,
        music_lm_variant: None,
        music_loop_depth: None,
        music_draft: None,
        music_request_timeout_secs: 1800,
        embedding_batch_size: 16,
        embedding_max_length: None,
        embedding_queue_depth: 8,
        embedding_request_timeout_secs: 120,
        reranker_model: None,
        rerank_batch_size: 0,
        decision_model: None,
        prefill_chunk_size: Some(512),
        prefill_grant_interval: None,
        max_num_batched_tokens: None,
        batch_size: None,
        ubatch_size: None,
        enable_preemption: false,
        preemption_policy: "longest-first".to_string(),
        max_batch_prefill: 1,
        max_batch_prefill_tokens: None,
        timeout: 30,
        decode_timeout: 600,
        stall_timeout: 0,
        shutdown_timeout: 30,
        api_prefix: String::new(),
        sse_ping_interval: 30,
        threads_http: -1,
        reuse_port: false,
        ssl_cert_file: None,
        ssl_key_file: None,
        cors_origins: "*".to_string(),
        cors_methods: "GET, POST, DELETE, OPTIONS".to_string(),
        cors_headers: "*".to_string(),
        cors_credentials: true,
        _no_cors_credentials: false,
        chat_template: Some("{{ prompt }}".to_string()),
        chat_template_file: Some(PathBuf::from("chat.jinja")),
        reasoning_alias_field: Default::default(),
        slots: true,
        _no_slots: true,
        props: true,
        metrics: false,
        settings: false,
        slot_save_path: None,
        model_store_root: None,
        models_dir: None,
        models_max: 4,
        models_autoload: true,
        _no_models_autoload: false,
        models_preset: None,
        tags: None,
        warmup: true,
        _no_warmup: true,
        temp: 0.7,
        top_k: 50,
        top_p: 0.95,
        min_p: 0.2,
        typical_p: 1.0,
        top_n_sigma: -1.0,
        xtc_probability: 0.0,
        xtc_threshold: 0.1,
        ignore_eos: false,
        reverse_prompt: Vec::new(),
        samplers: None,
        sampler_seq: None,
        seed: -1,
        repeat_last_n: 32,
        repeat_penalty: 1.2,
        presence_penalty: 0.3,
        frequency_penalty: 0.4,
        dry_multiplier: 0.5,
        dry_base: 1.9,
        dry_allowed_length: 3,
        dry_penalty_last_n: -1,
        dry_sequence_breakers: vec!["\n".to_string(), "\t".to_string()],
        grammar: None,
        grammar_file: None,
        json_schema: None,
        json_schema_file: None,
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
        distributed_config: None,
        node_role: None,
        node_id: None,
        peers: vec![],
        prefill_peers: vec![],
        decode_peers: vec![],
        serving_bind: None,
        pp_layers: None,
        pp_micro_batch_size: 1,
        pp_auto: None,
        pp_peer: false,
        cluster_discovery: "static".to_string(),
        cluster_name: None,
        cluster_peers: vec![],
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
        ggml_compat: Default::default(),
        spec_compat: mlxcel::cli::spec_compat_args::SpecCompatArgs::default(),
        chat_compat: Default::default(),
        multimodal_compat: Default::default(),
        ui_compat: Default::default(),
        cache_compat: mlxcel::cli::cache_args::CacheCompatArgs::default(),
        infill: mlxcel::cli::infill_args::InfillArgs::default(),
        embedding_compat: mlxcel::cli::embedding_compat_args::EmbeddingCompatArgs::default(),
        logging_compat: mlxcel::cli::logging_compat_args::LoggingCompatArgs::default(),
        estimate_memory: false,
        force_memory: false,
        turbo: mlxcel::cli::turbo_args::TurboKvCacheArgs::default(),
        batch_quant: mlxcel::cli::batch_quant_args::BatchKvQuantArgs::default(),
        speculative: mlxcel::cli::speculative_args::SpeculativeArgs::default(),
        rope: mlxcel::cli::rope_args::RopeOverrideArgs::default(),
        decode_storage_backend: None,
        vision_cache_size: 20,
        video_max_frames: mlxcel::video::DEFAULT_FALLBACK_MAX_FRAMES,
        video_fps: mlxcel::video::DEFAULT_FPS,
        video_num_frames: None,
        video_min_frames: None,
        max_image_payload_size: mlxcel::server::DEFAULT_MAX_IMAGE_PAYLOAD_SIZE,
        max_images_per_request: mlxcel::server::DEFAULT_MAX_IMAGES_PER_REQUEST,
        max_image_width: mlxcel::server::DEFAULT_MAX_IMAGE_WIDTH,
        max_image_height: mlxcel::server::DEFAULT_MAX_IMAGE_HEIGHT,
        max_image_decode_alloc_bytes: mlxcel::server::DEFAULT_MAX_IMAGE_DECODE_ALLOC_BYTES,
        max_video_decode_bytes: mlxcel::server::DEFAULT_MAX_VIDEO_DECODE_BYTES,
        enable_elastic_pp: false,
        elastic_pp_drain_timeout: 120,
        elastic_pp_pressure_fraction: 0.92,
        elastic_pp_cool_down: 30,
        metrics_port: None,
        debug_pp_trace: None,
        lang_bias: mlxcel::lang_bias::LangBiasCliArgs::default(),
        reasoning_budget: -1,
        chat_template_kwargs: None,
        prompt_cache_enabled: true,
        no_prompt_cache: false,
        prompt_cache_capacity_bytes: None,
        prompt_cache_max_entries: None,
        prompt_cache_ttl: None,
        prompt_cache_min_prefix: None,
        prompt_cache_snapshot_capacity_bytes: None,
        prompt_cache_snapshot_max_entries: None,
        prompt_cache_snapshot_ttl: None,
        apc_enabled: false,
        apc_block_size: None,
        apc_num_blocks: None,
        apc_hash: None,
        responses_store_max_entries: 1024,
        responses_store_max_bytes:
            mlxcel::server::responses_store::DEFAULT_RESPONSES_STORE_MAX_BYTES,
        responses_store_ttl_secs: 3600,
        responses_background_max_jobs:
            mlxcel::server::responses_store::DEFAULT_RESPONSES_BACKGROUND_MAX_JOBS,
        responses_background_ephemeral_ttl_secs:
            mlxcel::server::responses_store::DEFAULT_RESPONSES_BACKGROUND_EPHEMERAL_TTL_SECS,
        responses_background_event_log_bytes:
            mlxcel::server::responses_store::DEFAULT_RESPONSES_BACKGROUND_EVENT_LOG_BYTES,
        conversation_store_max_entries: 256,
        conversation_store_max_bytes:
            mlxcel::server::conversation_store::DEFAULT_CONVERSATION_STORE_MAX_BYTES,
        conversation_store_ttl_secs: 3600,
        // Keep tests on the baseline path by default.
        #[cfg(feature = "surgery")]
        surgery: None,
        // serve-level diffusion knobs (#217 phase 3): engine defaults in tests.
        diffusion: crate::DiffusionServeOptions::default(),
    }
}

#[test]
fn build_startup_input_preserves_edge_flags_for_normalization() {
    let input = build_startup_input(sample_args()).expect("resolve");

    assert_eq!(input.model_path, PathBuf::from("models/foo"));
    // #1439: `--adapter` now flows through the raw `lora` field; the parsed
    // specification reduces the trivial single-adapter case back onto
    // `adapter_path` inside `into_startup_config`.
    assert_eq!(input.adapter_path, None);
    assert_eq!(input.lora.as_deref(), Some("adapters/bar"));
    assert_eq!(input.draft_model_path, Some(std::env::temp_dir()));
    assert!(input.slots);
    assert!(input.no_slots);
    assert!(input.warmup);
    assert!(input.no_warmup);
    assert_eq!(input.seed, -1);
    assert_eq!(
        input.dry_sequence_breakers,
        vec!["\n".to_string(), "\t".to_string()]
    );
    assert_eq!(input.decode_storage_backend, None);
}

#[test]
fn no_models_autoload_disables_router_autoload() {
    // clap reports both fields as true for `--no-models-autoload`.
    let mut args = sample_args();
    args._no_models_autoload = true;
    let input = build_startup_input(args).expect("startup input");
    assert!(
        !input.models_autoload,
        "--no-models-autoload must disable router autoload"
    );
}

#[test]
fn settings_cli_build_startup_input_defaults_off_and_propagates_enablement() {
    let default = build_startup_input(sample_args()).expect("default startup input");
    assert!(!default.settings, "the settings endpoint must default off");

    let mut args = sample_args();
    args.settings = true;
    let enabled = build_startup_input(args).expect("enabled startup input");
    assert!(enabled.settings, "--settings must reach startup input");
}

#[test]
fn serve_preflight_batch_uses_max_batch_size_when_batching_enabled() {
    let args = sample_args();
    assert_eq!(serve_preflight_batch(&args), 4);
}

#[test]
fn serve_preflight_batch_falls_back_to_parallelism_and_honors_no_batch() {
    let mut args = sample_args();
    args.max_batch_size = None;
    assert_eq!(serve_preflight_batch(&args), 3);

    args.no_batch = true;
    assert_eq!(serve_preflight_batch(&args), 1);
}

#[test]
fn serve_preflight_ctx_len_uses_default_and_max_kv_cap() {
    let mut args = sample_args();
    args.ctx_size = 0;
    assert_eq!(
        serve_preflight_ctx_len(&args),
        mlxcel::memory_estimate::DEFAULT_CTX_LEN
    );

    args.ctx_size = 8192;
    assert_eq!(serve_preflight_ctx_len(&args), 2048);

    args.ctx_size = 8192;
    args.max_kv_size = 2048;
    assert_eq!(serve_preflight_ctx_len(&args), 2048);
}

#[test]
fn serve_preflight_ctx_len_uses_parallel_context_semantics() {
    let mut args = sample_args();
    args.ctx_size = 4096;
    args.max_batch_size = None;
    args.n_parallel = 4;
    assert_eq!(serve_preflight_ctx_len(&args), 1024);

    args.max_batch_size = Some(2);
    assert_eq!(serve_preflight_ctx_len(&args), 2048);

    args.no_batch = true;
    assert_eq!(serve_preflight_ctx_len(&args), 4096);
}

#[test]
fn build_startup_input_propagates_decode_storage_backend() {
    let mut args = sample_args();
    args.decode_storage_backend = Some(mlxcel::server::DecodeStorageBackend::Paged);

    let input = build_startup_input(args).expect("resolve");
    assert_eq!(
        input.decode_storage_backend,
        Some(mlxcel::server::DecodeStorageBackend::Paged)
    );
}

#[test]
fn build_startup_input_propagates_image_limits() {
    let mut args = sample_args();
    args.max_image_payload_size = 1234;
    args.max_images_per_request = 3;
    args.max_image_width = 2048;
    args.max_image_height = 1024;
    args.max_image_decode_alloc_bytes = 16 * 1024 * 1024;

    let input = build_startup_input(args).expect("resolve");
    assert_eq!(input.max_image_payload_size, 1234);
    assert_eq!(input.max_images_per_request, 3);
    assert_eq!(input.max_image_width, 2048);
    assert_eq!(input.max_image_height, 1024);
    assert_eq!(input.max_image_decode_alloc_bytes, 16 * 1024 * 1024);
}

#[test]
fn build_startup_input_propagates_max_video_decode_bytes() {
    // Issue #3879: the serve front forwards the decoded-video budget.
    let mut args = sample_args();
    args.max_video_decode_bytes = 256 * 1024 * 1024;
    let input = build_startup_input(args).expect("resolve");
    assert_eq!(input.max_video_decode_bytes, 256 * 1024 * 1024);
}

#[test]
fn build_startup_input_propagates_pp_layers() {
    let mut args = sample_args();
    args.pp_layers = Some("0-15,16-31".to_string());
    let input = build_startup_input(args).expect("resolve");
    assert_eq!(input.pp_layers, Some("0-15,16-31".to_string()));
}

#[test]
fn build_startup_input_pp_layers_none_by_default() {
    let input = build_startup_input(sample_args()).expect("resolve");
    assert_eq!(input.pp_layers, None);
}

// Axis B B8: default lang_bias args produce None config (baseline no-op).
#[test]
fn build_startup_input_lang_bias_defaults_to_none() {
    let input = build_startup_input(sample_args()).expect("resolve");
    assert!(
        input.lang_bias_config.is_none(),
        "no --lang-bias flag should yield None (baseline bit-exact)"
    );
}

// Axis B B8: a populated --lang-bias is resolved and threaded through.
#[test]
fn build_startup_input_lang_bias_propagates_when_active() {
    let mut args = sample_args();
    args.lang_bias = mlxcel::lang_bias::LangBiasCliArgs {
        lang_bias: Some("ja=-inf".to_string()),
        ..Default::default()
    };
    let input = build_startup_input(args).expect("resolve");
    let cfg = input.lang_bias_config.expect("resolved config");
    assert_eq!(cfg.bias_set.ordered.len(), 1);
}

// ── image-only serving (#2825) ─────────────────────────────────────────────

#[test]
fn image_model_without_model_leaves_the_chat_path_empty() {
    let mut args = sample_args();
    args.model = None;
    args.image_model = Some(std::env::temp_dir().to_string_lossy().into_owned());
    let input = build_startup_input(args).expect("image-only input resolves");
    assert!(
        input.model_path.as_os_str().is_empty(),
        "image-only leaves the chat path empty"
    );
    assert!(input.image_model_path.is_some());
}

#[test]
fn no_model_and_no_image_model_names_both_ways_to_start() {
    let mut args = sample_args();
    args.model = None;
    args.image_model = None;
    let err = build_startup_input(args).expect_err("no model source at all");
    let message = err.to_string();
    assert!(message.contains("--model/-m is required"), "{message}");
    assert!(message.contains("--image-model"), "{message}");
}

#[test]
fn image_only_refuses_embeddings_naming_both_flags() {
    let mut args = sample_args();
    args.model = None;
    args.image_model = Some(std::env::temp_dir().to_string_lossy().into_owned());
    args.embedding_compat.embedding = true;
    let err = build_startup_input(args).expect_err("image-only cannot serve embeddings");
    let message = err.to_string();
    assert!(message.contains("--image-model"), "{message}");
    assert!(message.contains("--embeddings"), "{message}");
}

fn model_dir_with_type(model_type: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        format!("{{\"model_type\": \"{model_type}\"}}"),
    )
    .expect("write config.json");
    dir
}

/// `--estimate-memory` must size the mode the server builds. The scheduler
/// prefers the `--kv-bits` / `--kv-quant-scheme` table over `--kv-cache-mode`,
/// so the preflight has to see Int8 / Turbo4Asym from it rather than the
/// requested `--kv-cache-mode` (#3153).
#[test]
fn serve_preflight_kv_mode_follows_batch_kv_quant() {
    use mlxcel_core::cache::KVCacheMode;
    let dir = model_dir_with_type("llama");

    let mut args = sample_args();
    assert_eq!(
        super::serve_preflight_kv_mode(&args, dir.path())
            .unwrap()
            .mode,
        KVCacheMode::Fp16
    );

    args.batch_quant.kv_bits = 8;
    assert_eq!(
        super::serve_preflight_kv_mode(&args, dir.path())
            .unwrap()
            .mode,
        KVCacheMode::Int8
    );
    // `--kv-skip-last-layer` defaults on, so the last layer is sized FP16.
    assert!(
        super::serve_preflight_kv_mode(&args, dir.path())
            .unwrap()
            .fp16_last_layer
    );

    args.batch_quant.kv_bits = 4;
    args.batch_quant.kv_quant_scheme = Some("turboquant".to_string());
    assert_eq!(
        super::serve_preflight_kv_mode(&args, dir.path())
            .unwrap()
            .mode,
        KVCacheMode::Turbo4Asym
    );

    // With kv-bits off the resolved kv-cache-mode is used unchanged.
    let mut args = sample_args();
    args.turbo.kv_cache_mode = Some("int8".to_string());
    assert_eq!(
        super::serve_preflight_kv_mode(&args, dir.path())
            .unwrap()
            .mode,
        KVCacheMode::Int8
    );
}

/// On `deepseek_v2` the batch table is a route to the decompressed cache, which
/// is what the preflight must size when absorbed decode is off (Int8 /
/// Turbo4Asym). When it is on, `--kv-bits 8` keeps Int8 because the absorbed
/// cache stores its latent as affine int8 (#3168), and the Turbo table is
/// taken off (fp16 latent), the same as startup.
#[test]
fn serve_preflight_kv_mode_on_deepseek_v2_follows_the_absorption_decision() {
    use mlxcel_core::cache::KVCacheMode;
    let dir = model_dir_with_type("deepseek_v2");
    let absorbed = mlxcel_core::mla::absorbed_enabled();

    let mut args = sample_args();
    args.batch_quant.kv_bits = 8;
    assert_eq!(
        super::serve_preflight_kv_mode(&args, dir.path())
            .unwrap()
            .mode,
        KVCacheMode::Int8
    );

    args.batch_quant.kv_bits = 4;
    args.batch_quant.kv_quant_scheme = Some("turboquant".to_string());
    let expected = if absorbed {
        KVCacheMode::Fp16
    } else {
        KVCacheMode::Turbo4Asym
    };
    assert_eq!(
        super::serve_preflight_kv_mode(&args, dir.path())
            .unwrap()
            .mode,
        expected
    );
}

/// A latent family that cannot hold the batch table's mode has it disabled at
/// startup and serves fp16; the preflight must agree. Every latent family
/// refuses the Turbo table, and only the families outside
/// `mla::QUANTIZED_LATENT_FAMILIES` refuse `--kv-bits 8`.
#[test]
fn serve_preflight_kv_mode_disables_batch_table_for_latent_families() {
    use mlxcel_core::cache::KVCacheMode;
    for &family in mlxcel_core::mla::MLA_LATENT_CACHE_FAMILIES {
        let dir = model_dir_with_type(family);

        let mut args = sample_args();
        args.batch_quant.kv_bits = 8;
        let expected = if mlxcel_core::mla::stores_quantized_latent_pair(family) {
            KVCacheMode::Int8
        } else {
            KVCacheMode::Fp16
        };
        assert_eq!(
            super::serve_preflight_kv_mode(&args, dir.path())
                .unwrap()
                .mode,
            expected,
            "{family}"
        );

        args.batch_quant.kv_bits = 4;
        args.batch_quant.kv_quant_scheme = Some("turboquant".to_string());
        assert_eq!(
            super::serve_preflight_kv_mode(&args, dir.path())
                .unwrap()
                .mode,
            KVCacheMode::Fp16,
            "{family}"
        );
    }
}

fn parse_serve(flags: &[&str]) -> Result<crate::ServeArgs, String> {
    let mut argv: Vec<String> = ["mlxcel", "serve", "-m", "models/foo"]
        .map(String::from)
        .to_vec();
    argv.extend(flags.iter().map(|flag| flag.to_string()));
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            use clap::Parser;
            match crate::Cli::try_parse_from(argv) {
                Ok(cli) => match cli.command {
                    crate::Commands::Serve(args) => Ok(args),
                    _ => panic!("expected the serve command"),
                },
                Err(err) => Err(err.to_string()),
            }
        })
        .expect("spawn CLI parser thread")
        .join()
        .expect("CLI parser thread panicked")
}

#[test]
fn serve_takes_the_nemotron_labs_diffusion_mode_and_sampler_flags() {
    // #3792: `--generation-mode` and the six sampler flags parse on `serve`
    // and reach the startup input.
    for mode in ["ar", "diffusion", "linear_speculative"] {
        let args = parse_serve(&["--generation-mode", mode]).expect("parses");
        let input = build_startup_input(args).expect("resolve");
        assert_eq!(input.nld_generation_mode.as_deref(), Some(mode));
    }
    assert!(parse_serve(&["--generation-mode", "speculative"]).is_err());

    let args = parse_serve(&[
        "--generation-mode",
        "diffusion",
        "--diffusion-transfer-sampler",
        "cumulative_error",
        "--diffusion-min-threshold",
        "0.3",
        "--diffusion-scaling-factor",
        "1.5",
        "--diffusion-num-to-transfer",
        "4",
        "--diffusion-max-transfer-per-step",
        "8",
        "--ar-weight",
        "0.5",
        "--diffusion-block-length",
        "32",
        "--diffusion-edit-threshold",
        "0.95",
        "--diffusion-threshold",
        "0.8",
    ])
    .expect("parses");
    let input = build_startup_input(args).expect("resolve");
    assert_eq!(input.diffusion_threshold, Some(0.8));
    assert_eq!(
        input.nld_diffusion,
        mlxcel::server::nld_serve::NldServeOptions {
            sampler: Some("cumulative_error".to_string()),
            min_threshold: Some(0.3),
            scaling_factor: Some(1.5),
            num_to_transfer: Some(4),
            max_transfer_per_step: Some(8),
            ar_weight: Some(0.5),
            mir: mlxcel::server::nld_serve::MirServeOptions {
                block_length: Some(32),
                edit_threshold: Some(0.95),
            },
        }
    );
    assert!(parse_serve(&["--diffusion-block-length", "12"]).is_err());
    assert!(parse_serve(&["--diffusion-transfer-sampler", "entropy-bound"]).is_err());
    assert!(parse_serve(&["--ar-weight", "2"]).is_err());

    // Unset: no mode, no flags, and no threshold (DiffusionGemma then uses
    // 0.9, Nemotron-Labs-Diffusion its checkpoint's default).
    let input = build_startup_input(parse_serve(&[]).expect("parses")).expect("resolve");
    assert_eq!(input.nld_generation_mode, None);
    assert_eq!(input.diffusion_threshold, None);
    assert_eq!(input.nld_diffusion.first_set(), None);
}

// ── music-only serving (#3942) ─────────────────────────────────────────────

#[test]
fn music_flags_reach_the_startup_input() {
    let mut args = sample_args();
    args.model = None;
    args.music_model = Some(std::env::temp_dir().to_string_lossy().into_owned());
    args.music_lm_variant = Some("small".to_string());
    args.music_loop_depth = Some(1);
    args.music_draft = Some("music=4".to_string());
    args.music_request_timeout_secs = 7;
    let input = build_startup_input(args).expect("music-only input resolves");
    assert!(input.model_path.as_os_str().is_empty());
    assert!(input.music_model_path.is_some());
    assert_eq!(
        input.music_load_options.lm_variant.as_deref(),
        Some("small")
    );
    assert_eq!(input.music_load_options.loop_depth, Some(1));
    assert_eq!(input.music_load_options.draft.as_deref(), Some("music=4"));
    assert_eq!(input.music_request_timeout_secs, 7);
}

#[test]
fn the_memory_preflight_checks_the_music_checkpoint() {
    let dir = tempfile::tempdir().expect("a directory");
    let mut args = sample_args();
    args.music_model = Some(dir.path().to_string_lossy().into_owned());
    let input = build_startup_input(args).expect("resolve");
    run_music_memory_preflight(None, &input, 0).expect("off by default");
    let error = run_music_memory_preflight(Some(true), &input, 0).expect_err("no checkpoint");
    assert!(
        error.to_string().contains("no music generation family"),
        "{error:#}"
    );
}
