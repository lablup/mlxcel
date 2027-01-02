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

//! CLI `serve` command wiring.
//!
//! This module owns the binary-only translation from clap-facing arguments to
//! the normalized server startup input. The actual llama-server compatibility
//! rules live in `mlxcel::server::ServerStartupInput` so `main.rs` stays focused
//! on schema and routing.

use anyhow::Context;
use mlxcel::cli::ggml_compat_args::read_model_layer_count;
use mlxcel::cli::speculative_args::{env_fallback_draft_block_size, env_fallback_draft_kind};
use mlxcel::cli::turbo_args::resolve_kv_cache_mode;
use mlxcel::downloader::{
    ModelSourceOptions, resolve_draft_model_source, resolve_model_source_with_options,
    set_offline_mode,
};
use mlxcel::memory_estimate::{
    QuantHint, SERVE_PREFLIGHT_REMEDIATION, enforce_preflight, estimate_total_memory, format_bytes,
    format_estimate, format_pipeline_estimate,
};
use mlxcel::server::{
    LlamaModelSourceArgs, StartupNotice, resolve_llama_model_source, superseded_model_notice,
};
use mlxcel::server::{
    ServerStartupInput, env_fallback_allowed_origins, env_fallback_apc_block_size,
    env_fallback_apc_enabled, env_fallback_apc_hash, env_fallback_apc_num_blocks,
    env_fallback_api_key_files, env_fallback_api_keys, env_fallback_batch_size,
    env_fallback_cache_type_k, env_fallback_cache_type_v, env_fallback_chat_template_kwargs,
    env_fallback_cors_credentials, env_fallback_cors_origins, env_fallback_draft_model,
    env_fallback_embedding_model, env_fallback_endpoint_slots, env_fallback_kv_bits,
    env_fallback_kv_group_size, env_fallback_kv_quant_scheme, env_fallback_kv_skip_last_layer,
    env_fallback_lang_bias, env_fallback_lang_bias_include_byte_fragments, env_fallback_log_file,
    env_fallback_models_autoload, env_fallback_offline, env_fallback_prompt_cache_capacity_bytes,
    env_fallback_prompt_cache_enabled, env_fallback_prompt_cache_max_entries,
    env_fallback_prompt_cache_min_prefix, env_fallback_prompt_cache_snapshot_capacity_bytes,
    env_fallback_prompt_cache_snapshot_max_entries, env_fallback_prompt_cache_snapshot_ttl,
    env_fallback_prompt_cache_ttl, env_fallback_reasoning_budget, env_fallback_reranker_model,
    env_fallback_settings_endpoint, env_fallback_ubatch_size, env_fallback_value_less_server_flags,
    long_cli_flag_was_set, resolve_parallel_context_size, start_server,
};

/// Run the `mlxcel serve` subcommand.
///
/// The Tokio runtime is built here rather than by `#[tokio::main]` so
/// `--threads-http` can size its worker pool (#1432); llama-server b10621
/// sizes its own HTTP thread pool from the same flag. Everything below runs
/// inside that runtime, so the process has exactly one.
pub(crate) fn run_serve(args: crate::ServeArgs) -> anyhow::Result<()> {
    let workers = mlxcel::server::transport::resolve_http_threads(
        args.threads_http,
        mlxcel::server::resolve_n_parallel(args.n_parallel).unwrap_or(4),
    );
    let runtime = mlxcel::server::transport::build_http_runtime(workers)
        .context("failed to build the HTTP runtime; check --threads-http")?;
    runtime.block_on(run_serve_async(args))
}

async fn run_serve_async(mut args: crate::ServeArgs) -> anyhow::Result<()> {
    // Native Windows is single-node only (#58): refuse distributed flags
    // before the model reference is resolved (and possibly downloaded).
    let distributed_flags = mlxcel::server::ServerDistributedFlags {
        pp_auto: args.pp_auto.is_some(),
        pp_peer: args.pp_peer,
        distributed_config: args.distributed_config.is_some(),
        node_role: args.node_role.is_some(),
        peers: !args.peers.is_empty(),
        prefill_peers: !args.prefill_peers.is_empty(),
        decode_peers: !args.decode_peers.is_empty(),
        serving_bind: args.serving_bind.is_some(),
        pp_layers: args.pp_layers.is_some(),
        tp_size: args.tp_size,
    };
    distributed_flags.ensure_supported()?;
    env_fallback_settings_endpoint(
        &mut args.settings,
        long_cli_flag_was_set("settings"),
        &mut args.startup_notices,
    );
    // `--cors-origins` and `--allowed-origins` conflict, so their variables
    // are read after parsing rather than through clap's `env` attribute,
    // which counted an env value as a conflicting occurrence (#2664).
    // Applied before the model reference is resolved so a conflicting pair of
    // variables fails in under a second.
    let cors_origins_was_set = long_cli_flag_was_set("cors-origins");
    let allowed_origins_was_set = long_cli_flag_was_set("allowed-origins");
    // The notice for an overridden variable is logged by `start_server`
    // once the subscriber exists; a warning here would reach nothing.
    args.startup_notices.extend(env_fallback_cors_origins(
        &mut args.cors_origins,
        cors_origins_was_set,
        allowed_origins_was_set,
    )?);
    args.startup_notices.extend(env_fallback_allowed_origins(
        &mut args.allowed_origins,
        allowed_origins_was_set,
        cors_origins_was_set,
    )?);
    // The b10621 on/off flag pairs whose `LLAMA_ARG_*` variables are read
    // at runtime rather than through clap's `env` attribute (#2609). Applied
    // here, ahead of the memory preflight (which reads `--kv-unified`) and the
    // Web UI router override of `--models-autoload`, so both see the
    // environment exactly as clap's binding used to deliver it.
    env_fallback_models_autoload(
        &mut args.models_autoload,
        long_cli_flag_was_set("models-autoload"),
        long_cli_flag_was_set("no-models-autoload"),
    )?;
    mlxcel::server::apply_bool_pair_env_bindings(
        &mut args.cache_compat,
        &mut args.context_compat,
        &mut args.slot_compat,
    )?;
    // Resolve the model reference into a concrete directory (epic #92, issue
    // #94) before the memory preflight or the server reads it. An existing
    // path is used verbatim (byte-identical to the pre-#94 local-path
    // behavior); an `owner/name` HuggingFace repo-id is reused from the legacy
    // CWD / HF cache / mlxcel store, or auto-downloaded into the mlxcel store
    // on a miss. Done here (not in `build_startup_input`) so the preflight
    // estimate also sees the resolved path.
    //
    // Which reference that is comes from the llama-server model-source
    // translation (issue #1434): `--hf-repo` may supply it instead of `-m`,
    // and `--docker-repo`, `--model-url` and `--hf-file` are refused here
    // rather than accepted and silently resolved to something else.
    // `--offline` / `--hf-token` then shape how the reference resolves.
    // b10621 GGML runtime / placement / memory options (issue #1445): every
    // value is classified before the model reference is even resolved, so
    // `--numa distribute` or `--rpc host:1` is reported immediately rather
    // than after a multi-gigabyte download. Inert values are accepted
    // silently; a value whose upstream meaning mlxcel cannot reproduce stops
    // startup with a diagnostic naming the option, the value, the limitation,
    // and the mlxcel alternative.
    args.ggml_compat
        .apply_env_bindings()
        .map_err(|(var, raw)| anyhow::anyhow!("{var} has an invalid boolean value {raw:?}"))?;
    args.ggml_compat
        .ensure_inert_before_model()
        .map_err(|rejection| anyhow::anyhow!("{rejection}"))?;

    // b10621 logging and preset options (issue #1448): `--log-prompts-dir` and
    // the twelve GGUF presets are refused here, before the model reference is
    // resolved, so a copied llama-server command line fails in under a second
    // with the mlxcel equivalent rather than after a multi-gigabyte download.
    args.logging_compat
        .ensure_supported()
        .map_err(|rejection| anyhow::anyhow!("{rejection}"))?;
    // Register credentials before the subscriber exists so no log sink can
    // ever hold an API key or a repository token (#1448).
    mlxcel::cli::logging_compat_args::register_credentials_for_redaction(
        &args.api_key,
        &args.api_key_file,
        args.hf_token.as_deref(),
    );
    // The subscriber itself is installed inside `start_server`, which is
    // reached only after the model reference resolves. Validate and create the
    // destination here instead, so an unwritable `--log-file` is reported
    // before a multi-gigabyte download rather than after it (#1448).
    mlxcel::server::logging::precheck_log_destination(args.log_disable, args.log_file.as_deref())?;

    // b10621 speculative compatibility options (#1433): classified before the
    // model load like the GGML group above. n-gram / lookup speculation, GGML
    // draft-side process placement, and draft-sampler thresholds mlxcel's
    // MTP / DFlash verification does not use are rejected with a diagnostic;
    // the inert forms (and the n-gram tuning knobs, inert while --spec-type
    // stays none) are accepted.
    args.spec_compat
        .apply_env_bindings()
        .map_err(|(var, raw)| anyhow::anyhow!("{var} has an invalid boolean value {raw:?}"))?;
    args.spec_compat
        .ensure_inert()
        .map_err(|rejection| anyhow::anyhow!("{rejection}"))?;
    // --spec-type translation (#1433): `none` disables speculation exactly
    // as b10621 does (the explicit selector stops the draft-sidecar type
    // inference), and draft-mtp / draft-dflash translate onto --draft-kind,
    // erroring deterministically when they conflict with an explicit one.
    let spec_type = args
        .spec_compat
        .resolved_spec_type()
        .map_err(|rejection| anyhow::anyhow!("{rejection}"))?;
    if spec_type.disable_speculation && args.draft_model.is_some() {
        // Collected rather than logged: no subscriber exists yet (#2697).
        args.startup_notices.push(StartupNotice::warn(
            "--spec-type none disables speculative decoding (b10621 semantics); ignoring the \
             configured draft model"
                .to_string(),
        ));
        args.draft_model = None;
    }
    // `none` disables prompt lookup as well (#2255): it needs no draft model,
    // so the draft-model drop above does not reach it.
    if spec_type.disable_speculation
        && args.speculative.draft_kind.as_deref() == Some("prompt-lookup")
    {
        args.startup_notices.push(StartupNotice::warn(
            "--spec-type none disables speculative decoding (b10621 semantics); ignoring \
             --draft-kind prompt-lookup"
                .to_string(),
        ));
        args.speculative.draft_kind = None;
    }
    if let Some(kind) = spec_type.draft_kind {
        match args.speculative.draft_kind.as_deref() {
            None => args.speculative.draft_kind = Some(kind.to_string()),
            Some(existing) if existing == kind => {}
            Some(existing) => {
                anyhow::bail!(
                    "--spec-type draft-{kind} conflicts with --draft-kind {existing}: pick one"
                );
            }
        }
    }

    // b10621 multimodal projector / media options (issue #1451): classified
    // before the model reference resolves, like the GGML and chat-template
    // groups, so `--mmproj projector.gguf` is reported immediately rather than
    // after a multi-gigabyte download. The requested image-token budget and the
    // `--media-path` root are installed process-wide here, before the first
    // load and before the server accepts a request that could name a local
    // file.
    args.multimodal_compat
        .apply_env_bindings()
        .map_err(|(var, raw)| anyhow::anyhow!("{var} has an invalid boolean value {raw:?}"))?;
    args.multimodal_compat
        .ensure_inert()
        .map_err(|rejection| anyhow::anyhow!("{rejection}"))?;

    // b10621 Web UI / tools / MCP / CORS-proxy / agent surface (issue
    // #1435): the inert forms are accepted, every enabling form fails here,
    // before the model reference resolves.
    args.ui_compat
        .apply_env_bindings()
        .map_err(|(var, raw)| anyhow::anyhow!("{var} has an invalid boolean value {raw:?}"))?;
    let webui_enabled = args
        .ui_compat
        .webui_enabled()
        .map_err(|rejection| anyhow::anyhow!("{rejection}"))?;
    // Server-side MCP tool loop (#1457): the server set parses here, before
    // the model reference resolves, so a bad document fails in milliseconds.
    let mcp = mlxcel::server::mcp::resolve_mcp_startup(&args.ui_compat)
        .map_err(|rejection| anyhow::anyhow!("{rejection}"))?;
    if mcp.is_some() {
        mlxcel::server::mcp::validate_mcp_single_node(distributed_flags.first_requested())
            .map_err(|rejection| anyhow::anyhow!("{rejection}"))?;
    }
    let image_token_bounds = args
        .multimodal_compat
        .image_token_bounds()
        .map_err(|rejection| anyhow::anyhow!("{rejection}"))?;
    mlxcel::vision::image_token_overrides::install(
        mlxcel::vision::image_token_overrides::ImageTokenOverride::from_bounds(
            image_token_bounds.min_tokens,
            image_token_bounds.max_tokens,
        ),
    )
    .map_err(|message| anyhow::anyhow!("{message}"))?;
    mlxcel::server::media_root::install_media_root(
        args.multimodal_compat
            .resolve_media_root()
            .map_err(|message| anyhow::anyhow!("{message}"))?,
    )
    .map_err(|message| anyhow::anyhow!("{message}"))?;
    mlxcel::server::configure_media_admission(
        args.multimodal_compat.media_admission().is_disabled(),
    );
    mlxcel::server::configure_private_media_urls(
        args.multimodal_compat.allows_private_media_urls()
            || mlxcel::server::private_media_urls_allowed_from_env(),
    );
    mlxcel::server::configure_media_nat64_prefixes_from_env()
        .map_err(|message| anyhow::anyhow!("{message}"))?;

    // b10621 chat-template / reasoning / parsing options (issue #1447):
    // classified before the model reference resolves, like the GGML group, so
    // `--reasoning-format legacy` is reported immediately.
    args.chat_compat
        .apply_env_bindings()
        .map_err(|(var, raw)| anyhow::anyhow!("{var} has an invalid boolean value {raw:?}"))?;
    // Resolved here only to fail fast; `build_startup_input` resolves the same
    // (pure) function again to build the startup input, after
    // `apply_env_bindings` has already folded the environment into `args`.
    args.chat_compat
        .resolve()
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    // b10621's `--chat-template` takes either template text or one of its
    // built-in identifiers; mlxcel has no built-in library, so a bare name
    // would become the template itself. Checked before the model resolves so
    // the mistake is reported immediately (issue #1447).
    if let Some(template) = args.chat_template.as_deref() {
        mlxcel::server::ensure_chat_template_is_not_a_builtin_name(template)?;
    }

    // The KV cache type is model-independent too, so validate it here rather
    // than leaving `--cache-type-k q8_0` to be reported after a multi-gigabyte
    // download (issue #1445). The resolved mode is recomputed later against the
    // loaded model's family, which can only substitute a supported mode for
    // another supported one; this pass exists to reject the value outright.
    resolve_kv_cache_mode(
        args.turbo.cache_type_k.as_deref(),
        args.turbo.cache_type_v.as_deref(),
        args.turbo.kv_cache_mode.as_deref(),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;

    env_fallback_offline(&mut args.offline);
    // One process-wide flag, as in b10621, so the fetch sites reached from
    // inside a loader (the moondream starmie tokenizer, request-path media
    // URLs) honour --offline too, not just the `-m` resolver.
    set_offline_mode(args.offline);
    // b10621 router mode (#1438): `--models-dir` with no model argument
    // serves the router surface and never resolves a checkpoint here.
    let has_model_source = args.model.is_some()
        || args.hf_repo.is_some()
        || args.model_url.is_some()
        || args.docker_repo.is_some()
        || args.hf_file.is_some();
    let router_mode = (args.models_dir.is_some() || args.models_preset.is_some() || webui_enabled)
        && !has_model_source;
    if webui_enabled && router_mode {
        args.models_autoload = false;
    }
    if mcp.is_some() && router_mode {
        anyhow::bail!(
            "--mcp-tools is served by a single-model server only: the server-side MCP tool loop \
             runs beside one loaded chat model. Start mlxcel-server with a model argument, or \
             remove --mcp-tools and the MCP server configuration"
        );
    }
    // #2825, #3942: `--image-model` or `--music-model` with no model source is
    // served alone. `build_startup_input` names any conflicting flag after folding in
    // the environment aliases; here the decision only needs to skip the chat
    // checkpoint resolution and the memory preflight below.
    let sole_model =
        (args.image_model.is_some() || args.music_model.is_some()) && !has_model_source;
    // The #1438 migration guard, raised BEFORE model resolution so the old
    // store-root combination fails in milliseconds instead of after a
    // multi-gigabyte download. `into_startup_config` re-checks it for
    // programmatic callers.
    if args.models_dir.is_some() && !router_mode {
        anyhow::bail!(
            "--models-dir now selects llama-server b10621 router-mode model discovery and cannot \
             be combined with a model argument. To set the mlxcel model-store root (its old \
             meaning), use --model-store-root <PATH> or the MLXCEL_MODELS_DIR environment \
             variable; to start the router, drop the model argument"
        );
    }
    if sole_model {
        let preflight = args.estimate_memory.then_some(args.force_memory);
        let input = build_startup_input(args)?;
        run_music_memory_preflight(preflight, &input, 0)?;
        return start_server(input.into_startup_config()?).await;
    }
    if router_mode {
        return start_server(build_startup_input(args)?.into_startup_config()?).await;
    }
    let source = resolve_llama_model_source(&LlamaModelSourceArgs {
        model: args.model.clone(),
        hf_repo: args.hf_repo.clone(),
        hf_file: args.hf_file.clone(),
        model_url: args.model_url.clone(),
        docker_repo: args.docker_repo.clone(),
    })?;
    if let Some(superseded) = source.superseded_model.as_deref() {
        // Collected rather than logged: no subscriber exists yet (#2722).
        args.startup_notices
            .push(StartupNotice::info(superseded_model_notice(
                &source.reference,
                superseded,
            )));
    }
    let model_path = resolve_model_source_with_options(
        &source.reference,
        ModelSourceOptions {
            models_dir: args.model_store_root.as_deref(),
            revision: args.revision.as_deref(),
            token: args.hf_token.as_deref(),
            offline: args.offline,
            cwd_models_dir: None,
        },
    )
    // Name the flag the operator actually typed. Without this a failure to
    // resolve an `--hf-repo` value reports it as a `-m` problem.
    .with_context(|| format!("resolving {} {}", source.origin, source.reference.display()))?;

    // The `--gpu-layers` half of the b10621 GGML classification, deferred
    // until the checkpoint is known: only its layer count distinguishes a full
    // offload (inert, since mlxcel always runs every layer on the accelerator)
    // from a partial one (issue #1445).
    args.ggml_compat
        .ensure_inert(read_model_layer_count(&model_path))
        .map_err(|rejection| anyhow::anyhow!("{rejection}"))?;
    args.model = Some(model_path.clone());

    // Issue #56: preflight memory check before the server begins
    // accepting connections. Refuses to start when total > available
    // unless --force was passed. Skipped when --estimate-memory is
    // off.
    let chat_bytes = run_serve_memory_preflight(&args, &model_path)?;
    let preflight = args.estimate_memory.then_some(args.force_memory);
    let input = build_startup_input(args)?;
    run_music_memory_preflight(preflight, &input, chat_bytes)?;

    start_server(input.into_startup_config()?).await
}

/// What to try when `--music-model` does not fit.
const MUSIC_PREFLIGHT_REMEDIATION: &str =
    "a smaller --music-loop-depth, a smaller --music-lm-variant or a smaller model.";

/// The `--estimate-memory` preflight of `--music-model`, next to a chat model
/// that takes `chat_bytes`. `preflight` is the value of `--force`, or `None`
/// without `--estimate-memory`.
fn run_music_memory_preflight(
    preflight: Option<bool>,
    input: &ServerStartupInput,
    chat_bytes: u64,
) -> anyhow::Result<()> {
    let (Some(force), Some(path)) = (preflight, input.music_model_path.as_deref()) else {
        return Ok(());
    };
    let options = &input.music_load_options;
    let family = mlxcel::musicgen::resolve_family(path, options, mlxcel::musicgen::FAMILIES)?;
    // A request may ask for the longest song.
    let mut estimate = (family.estimate_memory)(path, options, None)?;
    println!(
        "{}",
        format_pipeline_estimate(&path.display().to_string(), &estimate)
    );
    if chat_bytes > 0 {
        estimate.total_bytes = estimate.total_bytes.saturating_add(chat_bytes);
        estimate.fits = estimate.total_bytes <= estimate.available_bytes;
        println!(
            "  With the chat model: {}\n",
            format_bytes(estimate.total_bytes)
        );
    }
    enforce_preflight(&estimate, force, MUSIC_PREFLIGHT_REMEDIATION)
}

/// Run the `--estimate-memory` preflight for `mlxcel serve`.
///
/// Mirrors `commands::generate::run_memory_preflight` but routed off
/// `ServeArgs`. Uses the configured `ctx_size` when nonzero, falling
/// back to the estimator's default 8192 sizing otherwise (matching
/// what `--recommend-quant` historically used). When `total >
/// available` and `--force` was not set, returns `Err` so the server
/// aborts before any worker thread is spawned. Returns the estimated total, 0
/// when the preflight is off.
fn run_serve_memory_preflight(
    args: &crate::ServeArgs,
    model_path: &std::path::Path,
) -> anyhow::Result<u64> {
    if !args.estimate_memory {
        return Ok(0);
    }

    // Estimate against the mode the caches will really be built with (issue
    // #1350, #3153), not the one requested. See `serve_preflight_kv_mode`.
    let kv_cache_mode = serve_preflight_kv_mode(args, model_path)?;
    let ctx_len = serve_preflight_ctx_len(args);
    let batch = serve_preflight_batch(args);

    let estimate = estimate_total_memory(
        model_path,
        ctx_len,
        batch,
        QuantHint::Default,
        kv_cache_mode,
    );

    let banner = format_estimate(model_path, &estimate);
    mlxcel::cli_status!("{banner}");

    enforce_preflight(&estimate, args.force_memory, SERVE_PREFLIGHT_REMEDIATION)?;
    Ok(estimate.total_bytes)
}

/// The KV cache mode the server will build for this run, for sizing.
///
/// `--kv-bits` / `--kv-quant-scheme` are a second route to a quantized cache
/// and the scheduler prefers that table over `--kv-cache-mode`, so it is
/// resolved here too, with the startup family rules (`run_serve` resolved
/// `-m` to a concrete directory, so the `model_type` lookup is a file read).
/// Resolving quietly: `into_startup_config` reports substitutions once
/// logging exists.
fn serve_preflight_kv_mode(
    args: &crate::ServeArgs,
    model_path: &std::path::Path,
) -> anyhow::Result<mlxcel::execution::kv_arch::KvSizing> {
    let requested = resolve_kv_cache_mode(
        args.turbo.cache_type_k.as_deref(),
        args.turbo.cache_type_v.as_deref(),
        args.turbo.kv_cache_mode.as_deref(),
    )
    .map_err(|e| anyhow::anyhow!("{}", e))?;
    let batch = mlxcel::server::cli_input::resolve_batch_kv_quant_config(
        args.batch_quant.kv_bits,
        args.batch_quant.kv_group_size,
        args.batch_quant.kv_quant_scheme.as_deref(),
        args.batch_quant.kv_skip_last_layer,
    )
    .map_err(|e| anyhow::anyhow!("batch KV cache quant error: {e}"))?;
    let swa_full = args.context_compat.swa_full.unwrap_or(false);
    Ok(
        mlxcel::server::effective_serve_kv_cache_mode(requested, batch, model_path)
            .with_swa_full(swa_full),
    )
}

fn serve_preflight_ctx_len(args: &crate::ServeArgs) -> u64 {
    // `--ctx-size 0` is the "use model default" sentinel; in that case we
    // fall back to 8192 to match the historical sizing used by
    // `--recommend-quant`. Explicit `--ctx-size` is a total budget shared by
    // active slots, matching llama.cpp server semantics. `--max-kv-size`
    // caps the plain KV cache length after the per-slot window is resolved.
    let mut ctx_len = if args.ctx_size > 0 {
        resolve_parallel_context_size(
            args.ctx_size,
            // Preflight sizing only; an out-of-domain value is refused for
            // real at `build_startup_input`.
            mlxcel::server::resolve_n_parallel(args.n_parallel).unwrap_or(4),
            args.max_batch_size,
            args.no_batch,
            args.slot_compat
                .resolve_kv_unified(args.n_parallel == -1, args.max_batch_size.is_some()),
        ) as u64
    } else {
        mlxcel::memory_estimate::DEFAULT_CTX_LEN
    };
    if args.max_kv_size > 0 {
        ctx_len = ctx_len.min(args.max_kv_size as u64);
    }
    ctx_len.max(1)
}

fn serve_preflight_batch(args: &crate::ServeArgs) -> u64 {
    if args.no_batch {
        return 1;
    }
    let active_sequences = args
        .max_batch_size
        .unwrap_or_else(|| mlxcel::server::resolve_n_parallel(args.n_parallel).unwrap_or(4))
        .max(1);
    u64::try_from(active_sequences).unwrap_or(u64::MAX)
}

fn build_startup_input(mut args: crate::ServeArgs) -> anyhow::Result<ServerStartupInput> {
    // Translate `--turbo-boundary-v` into the `MLXCEL_KV_BOUNDARY_V_LAYERS`
    // env var before any caller of `mlxcel-core` constructs a cache.
    // mlxcel-core reads this env var on first cache instantiation, and the
    // write site must be upstream of any code that spawns tasks reading the
    // process environment. The tokio worker threads spawned by
    // `#[tokio::main]` are still parked at this point (no task has been
    // scheduled yet), so the only env reader is this thread. See the
    // function-level SAFETY note on `TurboKvCacheArgs::apply_to_environment`
    // for the full precondition.
    args.turbo.apply_to_environment();

    // Axis B (B7): apply `LLAMA_ARG_LANG_BIAS` env-var fallback
    // before resolving, so env-supplied values flow through the same
    // validation path as CLI flags. CLI flag wins on conflict.
    env_fallback_lang_bias(&mut args.lang_bias, &mut args.startup_notices);
    // env-var fallback for the byte-fragment opt-in flag.
    env_fallback_lang_bias_include_byte_fragments(&mut args.lang_bias, &mut args.startup_notices);
    // env-var fallback for the thinking-budget default.
    env_fallback_reasoning_budget(
        &mut args.reasoning_budget,
        long_cli_flag_was_set("reasoning-budget"),
        &mut args.startup_notices,
    );
    // env-var fallback for the chat-template kwargs default.
    env_fallback_chat_template_kwargs(&mut args.chat_template_kwargs, &mut args.startup_notices);
    // env-var fallbacks for prompt-cache knobs.
    env_fallback_prompt_cache_enabled(
        &mut args.prompt_cache_enabled,
        long_cli_flag_was_set("prompt-cache-enabled"),
        &mut args.startup_notices,
    );
    env_fallback_prompt_cache_capacity_bytes(
        &mut args.prompt_cache_capacity_bytes,
        &mut args.startup_notices,
    );
    env_fallback_prompt_cache_max_entries(
        &mut args.prompt_cache_max_entries,
        &mut args.startup_notices,
    );
    env_fallback_prompt_cache_ttl(&mut args.prompt_cache_ttl, &mut args.startup_notices);
    env_fallback_prompt_cache_min_prefix(
        &mut args.prompt_cache_min_prefix,
        &mut args.startup_notices,
    );
    env_fallback_prompt_cache_snapshot_capacity_bytes(
        &mut args.prompt_cache_snapshot_capacity_bytes,
        &mut args.startup_notices,
    );
    env_fallback_prompt_cache_snapshot_max_entries(
        &mut args.prompt_cache_snapshot_max_entries,
        &mut args.startup_notices,
    );
    env_fallback_prompt_cache_snapshot_ttl(
        &mut args.prompt_cache_snapshot_ttl,
        &mut args.startup_notices,
    );
    // env-var fallbacks for the APC knobs.
    env_fallback_apc_enabled(
        &mut args.apc_enabled,
        long_cli_flag_was_set("apc-enabled"),
        &mut args.startup_notices,
    );
    env_fallback_apc_block_size(&mut args.apc_block_size, &mut args.startup_notices);
    env_fallback_apc_num_blocks(&mut args.apc_num_blocks, &mut args.startup_notices);
    env_fallback_apc_hash(&mut args.apc_hash, &mut args.startup_notices);
    // Env-var fallbacks for KV cache type split flags.
    // The clap `env = "..."` attribute already reads these env vars; the
    // explicit calls below maintain the warn-on-conflict pattern used by
    // other LLAMA_ARG_* pairs.
    env_fallback_cache_type_k(&mut args.turbo.cache_type_k, &mut args.startup_notices);
    env_fallback_cache_type_v(&mut args.turbo.cache_type_v, &mut args.startup_notices);
    // env-var fallbacks for the continuous-batching KV
    // quantization knobs. The flags themselves live in
    // `mlxcel::cli::batch_quant_args::BatchKvQuantArgs` (flattened on
    // `ServeArgs`); these helpers honor the warn-on-CLI-conflict pattern
    // shared with the other LLAMA_ARG_* env vars.
    env_fallback_kv_bits(&mut args.batch_quant.kv_bits, &mut args.startup_notices);
    env_fallback_kv_group_size(
        &mut args.batch_quant.kv_group_size,
        &mut args.startup_notices,
    );
    env_fallback_kv_quant_scheme(
        &mut args.batch_quant.kv_quant_scheme,
        &mut args.startup_notices,
    );
    env_fallback_kv_skip_last_layer(
        &mut args.batch_quant.kv_skip_last_layer,
        &mut args.startup_notices,
    );

    // env-var fallbacks for the speculative-decoding selector
    // flags. `clap` already reads `LLAMA_ARG_DRAFT_KIND` /
    // `LLAMA_ARG_DRAFT_BLOCK_SIZE` via the `env = "..."` attr on each flag;
    // the helpers below layer the mlxcel-native `MLXCEL_DRAFT_KIND` /
    // `MLXCEL_DRAFT_BLOCK_SIZE` aliases on top with the same warn-on-conflict
    // pattern shared with the other `MLXCEL_*` / `LLAMA_ARG_*` pairs.
    env_fallback_draft_kind(&mut args.speculative.draft_kind, &mut args.startup_notices);
    env_fallback_draft_block_size(
        &mut args.speculative.draft_block_size,
        &mut args.startup_notices,
    );
    mlxcel::cli::speculative_args::env_fallback_draft_max(
        &mut args.draft_max,
        mlxcel::server::long_cli_flag_was_set("draft-max")
            || mlxcel::server::long_cli_flag_was_set("draft")
            || mlxcel::server::long_cli_flag_was_set("spec-draft-n-max")
            || mlxcel::server::long_cli_flag_was_set("draft-n"),
        &mut args.startup_notices,
    );
    env_fallback_draft_model(&mut args.draft_model, &mut args.startup_notices);
    env_fallback_batch_size(&mut args.batch_size, &mut args.startup_notices);
    env_fallback_ubatch_size(&mut args.ubatch_size, &mut args.startup_notices);
    env_fallback_log_file(&mut args.log_file, &mut args.startup_notices);
    env_fallback_endpoint_slots(
        &mut args.slots,
        long_cli_flag_was_set("slots"),
        long_cli_flag_was_set("no-slots"),
        &mut args.startup_notices,
    );
    env_fallback_value_less_server_flags(&mut args.metrics, &mut args.props, &mut args.reuse_port);
    env_fallback_api_keys(&mut args.api_key);
    env_fallback_api_key_files(&mut args.api_key_file);
    env_fallback_cors_credentials(
        &mut args.cors_credentials,
        long_cli_flag_was_set("cors-credentials"),
        long_cli_flag_was_set("no-cors-credentials"),
        &mut args.startup_notices,
    );
    args.ui_compat
        .apply_env_bindings()
        .map_err(|(var, raw)| anyhow::anyhow!("{var} has an invalid boolean value {raw:?}"))?;
    let webui_enabled = args
        .ui_compat
        .webui_enabled()
        .map_err(|rejection| anyhow::anyhow!("{rejection}"))?;
    // Server-side MCP tool loop (#1457): the server set parses here, before
    // the model reference resolves, so a bad document fails in milliseconds.
    let mcp = mlxcel::server::mcp::resolve_mcp_startup(&args.ui_compat)
        .map_err(|rejection| anyhow::anyhow!("{rejection}"))?;

    // Axis B (B8): resolve --lang-bias / --lang-bias-config early so
    // errors surface before the server starts. Empty resolution = None =
    // baseline bit-exact path.
    let lang_bias_config = args
        .lang_bias
        .resolve()
        .map_err(|e| anyhow::anyhow!("--lang-bias: {e}"))?;

    // `--embedding-model` accepts the same path-or-repo-id shapes as `-m`
    // and resolves through the same store lookup / auto-download.
    env_fallback_embedding_model(&mut args.embedding_model, &mut args.startup_notices);
    // `--reranker-model` accepts the same path-or-repo-id shapes as `-m`.
    // Both aliases are folded in before the image-only decision below so the
    // environment forms conflict with `--image-model` exactly as the flags do.
    env_fallback_reranker_model(&mut args.reranker_model, &mut args.startup_notices);

    // #2825, #3942: `--image-model` or `--music-model` with no model source is
    // served alone, so a router selector or a flag naming another workload fails here,
    // before that checkpoint is resolved (and possibly downloaded).
    let has_model_source = args.model.is_some()
        || args.hf_repo.is_some()
        || args.model_url.is_some()
        || args.docker_repo.is_some()
        || args.hf_file.is_some();
    let side_model = args.image_model.is_some() || args.music_model.is_some();
    let sole_model = {
        let (embeddings, reranking) = if side_model && !has_model_source {
            let resolved = args
                .embedding_compat
                .resolve()
                .map_err(|message| anyhow::anyhow!(message))?;
            (
                resolved.embedding_only && !resolved.rerank_only,
                resolved.rerank_only,
            )
        } else {
            (false, false)
        };
        mlxcel::server::resolve_sole_model_mode(
            args.image_model.is_some(),
            args.music_model.is_some(),
            has_model_source,
            &[
                ("--models-dir", args.models_dir.is_some()),
                ("--models-preset", args.models_preset.is_some()),
                ("--webui", webui_enabled),
                ("--embedding-model", args.embedding_model.is_some()),
                ("--reranker-model", args.reranker_model.is_some()),
                ("--decision-model", args.decision_model.is_some()),
                ("--embeddings", embeddings),
                ("--reranking", reranking),
            ],
        )?
        .sole_model_routes()
        .is_some()
    };

    let embedding_model_path = args
        .embedding_model
        .as_deref()
        .map(|value| {
            resolve_model_source_with_options(
                std::path::Path::new(value),
                ModelSourceOptions {
                    models_dir: args.model_store_root.as_deref(),
                    revision: args.revision.as_deref(),
                    token: args.hf_token.as_deref(),
                    offline: args.offline,
                    cwd_models_dir: None,
                },
            )
        })
        .transpose()?;

    // `--image-model` accepts the same path-or-repo-id shapes as `-m`.
    let image_model_path = args
        .image_model
        .as_deref()
        .map(|value| {
            resolve_model_source_with_options(
                std::path::Path::new(value),
                ModelSourceOptions {
                    models_dir: args.model_store_root.as_deref(),
                    revision: args.revision.as_deref(),
                    token: args.hf_token.as_deref(),
                    offline: args.offline,
                    cwd_models_dir: None,
                },
            )
        })
        .transpose()?;

    // `--music-model` accepts the same path-or-repo-id shapes as `-m`.
    let music_model_path = args
        .music_model
        .as_deref()
        .map(|value| {
            resolve_model_source_with_options(
                std::path::Path::new(value),
                ModelSourceOptions {
                    models_dir: args.model_store_root.as_deref(),
                    revision: args.revision.as_deref(),
                    token: args.hf_token.as_deref(),
                    offline: args.offline,
                    cwd_models_dir: None,
                },
            )
        })
        .transpose()?;

    let reranker_model_path = args
        .reranker_model
        .as_deref()
        .map(|value| {
            resolve_model_source_with_options(
                std::path::Path::new(value),
                ModelSourceOptions {
                    models_dir: args.model_store_root.as_deref(),
                    revision: args.revision.as_deref(),
                    token: args.hf_token.as_deref(),
                    offline: args.offline,
                    cwd_models_dir: None,
                },
            )
        })
        .transpose()?;

    // `--decision-model` accepts the same path-or-repo-id shapes as `-m`.
    let decision_model_path = args
        .decision_model
        .as_deref()
        .map(|value| {
            resolve_model_source_with_options(
                std::path::Path::new(value),
                ModelSourceOptions {
                    models_dir: args.model_store_root.as_deref(),
                    revision: args.revision.as_deref(),
                    token: args.hf_token.as_deref(),
                    offline: args.offline,
                    cwd_models_dir: None,
                },
            )
        })
        .transpose()?;

    // `--draft-model` accepts the same path-or-repo-id shapes as `-m`. The
    // target's `--revision` is not applied to it.
    let draft_model_path = args
        .draft_model
        .as_deref()
        .map(|value| {
            resolve_draft_model_source(
                value,
                ModelSourceOptions {
                    models_dir: args.model_store_root.as_deref(),
                    revision: None,
                    token: args.hf_token.as_deref(),
                    offline: args.offline,
                    cwd_models_dir: None,
                },
            )
            .with_context(|| format!("resolving --draft-model {}", value.display()))
        })
        .transpose()?;

    Ok(ServerStartupInput {
        chat_compat: args
            .chat_compat
            .resolve()
            .map_err(|e| anyhow::anyhow!("{e}"))?,
        reasoning_alias_field: args.reasoning_alias_field,
        model_path: match args.model.clone() {
            Some(path) => path,
            // Router/WebUI model-free mode and a sole side model (#2825)
            // have no startup chat checkpoint.
            None if sole_model
                || args.models_dir.is_some()
                || args.models_preset.is_some()
                || webui_enabled =>
            {
                std::path::PathBuf::new()
            }
            None => anyhow::bail!(
                "--model/-m is required to start the server (set the \
                 LLAMA_ARG_MODEL environment variable, pass -m \
                 <PATH_OR_REPO_ID>, pass --hf-repo <owner>/<name>, or pass \
                 --image-model or --music-model <PATH_OR_REPO_ID> to serve image or \
                 music generation only)"
            ),
        },
        adapter_path: None,
        lora: args.adapter.clone(),
        lora_scaled: args.lora_scaled.clone(),
        lora_init_without_apply: args.lora_init_without_apply,
        lora_fuse: args.lora_fuse,
        model_alias: args.alias,
        host: args.host,
        port: args.port,
        api_keys: args.api_key,
        api_key_files: args.api_key_file,
        n_parallel: mlxcel::server::resolve_n_parallel_for_model(
            args.n_parallel,
            args.model.as_deref().unwrap_or(std::path::Path::new("")),
        )
        .map_err(|message| anyhow::anyhow!("{message}"))?,
        parallel_auto: args.n_parallel == -1,
        ctx_size: args.ctx_size,
        n_predict: args.n_predict,
        // HTTP transport (#1432). `timeout` is now the socket read/write
        // budget; the decode watchdog moved to `--decode-timeout`. Both
        // "was set" flags include the environment binding, because a
        // deployment that only ever set `LLAMA_ARG_TIMEOUT` is exactly the one
        // whose meaning changed.
        timeout: args.timeout,
        timeout_was_set: long_cli_flag_was_set("timeout")
            || std::env::var_os("LLAMA_ARG_TIMEOUT").is_some(),
        decode_timeout: args.decode_timeout,
        stall_timeout: args.stall_timeout,
        shutdown_timeout: args.shutdown_timeout,
        sleep_idle_seconds: args.sleep_idle_seconds,
        decode_timeout_was_set: long_cli_flag_was_set("decode-timeout")
            || std::env::var_os("MLXCEL_DECODE_TIMEOUT").is_some(),
        api_prefix: args.api_prefix,
        webui_enabled,
        mcp,
        sse_ping_interval: args.sse_ping_interval,
        threads_http: args.threads_http,
        reuse_port: args.reuse_port,
        ssl_cert_file: args.ssl_cert_file,
        ssl_key_file: args.ssl_key_file,
        cors_origins: args.cors_origins,
        startup_notices: args.startup_notices,
        cors_methods: args.cors_methods,
        cors_headers: args.cors_headers,
        cors_credentials: args.cors_credentials,
        no_cors_credentials: args._no_cors_credentials,
        draft_model_path,
        draft_max: args.draft_max,
        // forward the speculative-decoding selector flags
        // resolved above via env-var fallbacks. Reconciliation into a
        // typed `DrafterKind` happens later, at the dispatch site.
        draft_kind: args.speculative.draft_kind,
        draft_block_size: args.speculative.draft_block_size,
        prompt_lookup_max_batch: args.prompt_lookup_max_batch,
        max_batch_size: args.max_batch_size,
        no_batch: args.no_batch,
        max_queue_depth: args.max_queue_depth,
        audio_queue_depth: args.audio_queue_depth,
        audio_request_timeout_secs: args.audio_request_timeout_secs,
        embedding_model_path,
        image_model_path,
        music_model_path,
        music_load_options: mlxcel::musicgen::MusicLoadOptions {
            lm_variant: args.music_lm_variant.clone(),
            loop_depth: args.music_loop_depth,
            draft: args.music_draft.clone(),
        },
        music_request_timeout_secs: args.music_request_timeout_secs,
        embedding_batch_size: args.embedding_batch_size,
        embedding_max_length: args.embedding_max_length,
        embedding_queue_depth: args.embedding_queue_depth,
        embedding_request_timeout_secs: args.embedding_request_timeout_secs,
        reranker_model_path,
        rerank_batch_size: args.rerank_batch_size,
        decision_model_path,
        prefill_chunk_size: args.prefill_chunk_size,
        prefill_grant_interval: args.prefill_grant_interval,
        max_num_batched_tokens: args.max_num_batched_tokens,
        batch_size: args.batch_size,
        ubatch_size: args.ubatch_size,
        enable_preemption: args.enable_preemption,
        preemption_policy: args.preemption_policy,
        max_batch_prefill: args.max_batch_prefill,
        max_batch_prefill_tokens: args.max_batch_prefill_tokens,
        decode_storage_backend: args.decode_storage_backend,
        chat_template: args.chat_template,
        chat_template_file: args.chat_template_file,
        slots: args.slots,
        no_slots: args._no_slots,
        props: args.props,
        settings: args.settings,
        slot_save_path: args.slot_save_path,
        router_models_dir: args.models_dir.clone(),
        models_max: args.models_max,
        models_autoload: mlxcel::server::resolve_compat_toggle(
            args.models_autoload,
            args._no_models_autoload,
        ),
        models_preset: args.models_preset.clone(),
        tags: args.tags.clone(),
        model_store_root: args.model_store_root.clone(),
        metrics: args.metrics,
        warmup: args.warmup,
        no_warmup: args._no_warmup,
        temperature: args.temp,
        temperature_was_set: long_cli_flag_was_set("temp")
            || long_cli_flag_was_set("temperature")
            || std::env::var_os("LLAMA_ARG_TEMPERATURE").is_some(),
        top_k: args.top_k,
        top_k_was_set: long_cli_flag_was_set("top-k")
            || std::env::var_os("LLAMA_ARG_TOP_K").is_some(),
        top_p: args.top_p,
        top_p_was_set: long_cli_flag_was_set("top-p")
            || std::env::var_os("LLAMA_ARG_TOP_P").is_some(),
        min_p: args.min_p,
        min_p_was_set: long_cli_flag_was_set("min-p")
            || std::env::var_os("LLAMA_ARG_MIN_P").is_some(),
        typical_p: args.typical_p,
        top_n_sigma: args.top_n_sigma,
        xtc_probability: args.xtc_probability,
        xtc_threshold: args.xtc_threshold,
        ignore_eos: args.ignore_eos,
        reverse_prompt: args.reverse_prompt.clone(),
        samplers: args.samplers.clone(),
        sampler_seq: args.sampler_seq.clone(),
        seed: args.seed,
        repeat_last_n: args.repeat_last_n,
        repeat_penalty: args.repeat_penalty,
        repeat_penalty_was_set: long_cli_flag_was_set("repeat-penalty")
            || std::env::var_os("LLAMA_ARG_REPEAT_PENALTY").is_some(),
        repeat_last_n_was_set: long_cli_flag_was_set("repeat-last-n"),
        presence_penalty: args.presence_penalty,
        presence_penalty_was_set: long_cli_flag_was_set("presence-penalty")
            || std::env::var_os("LLAMA_ARG_PRESENCE_PENALTY").is_some(),
        frequency_penalty: args.frequency_penalty,
        dry_multiplier: args.dry_multiplier,
        dry_base: args.dry_base,
        dry_allowed_length: args.dry_allowed_length,
        dry_penalty_last_n: args.dry_penalty_last_n,
        dry_sequence_breakers: args.dry_sequence_breakers,
        grammar_source: {
            // `mlxcel serve` shares the resolution with the standalone server
            // binary; only the argv offset differs (#1485).
            use clap::CommandFactory;
            let mut cmd = crate::Cli::command();
            mlxcel::cli::grammar_args::resolve_grammar_source(
                &mut cmd,
                &std::env::args_os().collect::<Vec<_>>(),
                2,
                args.grammar,
                args.grammar_file,
                args.json_schema,
                args.json_schema_file,
            )
        },
        mirostat: args.mirostat,
        mirostat_tau: args.mirostat_tau,
        mirostat_eta: args.mirostat_eta,
        dynatemp_range: args.dynatemp_range,
        dynatemp_exponent: args.dynatemp_exponent,
        adaptive_target: args.adaptive_target,
        adaptive_decay: args.adaptive_decay,
        logit_bias: args.logit_bias,
        verbose: args.verbose,
        log_disable: args.log_disable,
        log_file: args.log_file,
        log_format: args
            .logging_compat
            .resolve_format(mlxcel::cli::logging_compat_args::verbosity_was_set_on_cli())
            .map_err(|rejection| anyhow::anyhow!("{rejection}"))?,
        distributed_config: args.distributed_config,
        node_role: args.node_role,
        node_id: args.node_id,
        peers: args.peers,
        prefill_peers: args.prefill_peers,
        decode_peers: args.decode_peers,
        serving_bind: args.serving_bind,
        pp_layers: args.pp_layers,
        pp_micro_batch_size: args.pp_micro_batch_size,
        pp_auto: args.pp_auto,
        pp_peer: args.pp_peer,
        cluster_discovery: args.cluster_discovery,
        cluster_name: args.cluster_name,
        cluster_peers: args.cluster_peers,
        cluster_discovery_port: args.cluster_discovery_port,
        cluster_discovery_target: args.cluster_discovery_target,
        cluster_control_addr: args.cluster_control_addr,
        cluster_config_out: args.cluster_config_out,
        cluster_secret_file: args.cluster_secret_file,
        dry_run: args.dry_run,
        tp_size: args.tp_size,
        tp_moe_mode: args.tp_moe_mode,
        tp_embedding_mode: args.tp_embedding_mode,
        tp_lm_head_mode: args.tp_lm_head_mode,
        vision_cache_size: args.vision_cache_size,
        video_max_frames: args.video_max_frames,
        video_fps: args.video_fps,
        video_num_frames: args.video_num_frames,
        video_min_frames: args.video_min_frames,
        max_image_payload_size: args.max_image_payload_size,
        max_images_per_request: args.max_images_per_request,
        max_image_width: args.max_image_width,
        max_image_height: args.max_image_height,
        max_image_decode_alloc_bytes: args.max_image_decode_alloc_bytes,
        max_video_decode_bytes: args.max_video_decode_bytes,
        enable_elastic_pp: args.enable_elastic_pp,
        elastic_pp_drain_timeout: args.elastic_pp_drain_timeout,
        elastic_pp_pressure_fraction: args.elastic_pp_pressure_fraction,
        elastic_pp_cool_down: args.elastic_pp_cool_down,
        metrics_port: args.metrics_port,
        debug_pp_trace: args.debug_pp_trace,
        lang_bias_config,
        reasoning_budget: args.reasoning_budget,
        chat_template_kwargs: args.chat_template_kwargs,
        // prompt-cache knobs already resolved via env-var fallbacks above.
        // `--no-prompt-cache` is the highest-precedence opt-out: it wins over
        // both `--prompt-cache-enabled` and the env-var fallbacks.
        prompt_cache_enabled: args.prompt_cache_enabled && !args.no_prompt_cache,
        prompt_cache_capacity_bytes: args.prompt_cache_capacity_bytes,
        prompt_cache_max_entries: args.prompt_cache_max_entries,
        prompt_cache_ttl_seconds: args.prompt_cache_ttl,
        prompt_cache_min_prefix: args.prompt_cache_min_prefix,
        prompt_cache_snapshot_capacity_bytes: args.prompt_cache_snapshot_capacity_bytes,
        prompt_cache_snapshot_max_entries: args.prompt_cache_snapshot_max_entries,
        prompt_cache_snapshot_ttl_seconds: args.prompt_cache_snapshot_ttl,
        // APC knobs already resolved via env-var fallbacks above.
        apc_enabled: args.apc_enabled,
        apc_block_size: args.apc_block_size,
        apc_num_blocks: args.apc_num_blocks,
        apc_hash: args.apc_hash,
        // KV cache type split flags already resolved via
        // env-var fallbacks (and clap `env = "..."`) above.
        cache_type_k: args.turbo.cache_type_k,
        cache_type_v: args.turbo.cache_type_v,
        kv_cache_mode_legacy: args.turbo.kv_cache_mode,
        mla_latent_quant: args.turbo.mla_latent_quant,
        // continuous-batching KV quantization knobs (flattened
        // from `BatchKvQuantArgs`).
        kv_bits: args.batch_quant.kv_bits,
        kv_group_size: args.batch_quant.kv_group_size,
        kv_quant_scheme: args.batch_quant.kv_quant_scheme,
        kv_skip_last_layer: args.batch_quant.kv_skip_last_layer,
        // maximum KV cache size for plain (non-sliding) caches.
        // clap reads `LLAMA_ARG_MAX_KV_SIZE` directly via the `env = ...`
        // attribute on the flag, so no separate env-fallback helper is needed.
        max_kv_size: args.max_kv_size,
        // paged KV pool block-budget directive (#122 b3). Already parsed by
        // clap into a `PagedBudgetDirective` (`Bytes`/`Auto`); resolved to a
        // block count on the worker thread.
        kv_cache_budget: args.kv_cache_budget,
        // paged KV admission watermark (#2088).
        kv_admission_watermark: args.kv_admission_watermark,
        // CUDA startup memory plan utilization (#3664).
        gpu_memory_utilization: args.gpu_memory_utilization,
        // experimental VLM prompt-prefix cache toggle (#124 step c).
        enable_vlm_prefix_cache: args.enable_vlm_prefix_cache,
        // external prefix KV tier (#3699); resolved in into_startup_config.
        external_prefix: args.external_prefix,
        // CORS allow-list origins (#244); validated in into_startup_config.
        allowed_origins: args.allowed_origins,
        // Responses API in-memory store limits. clap reads the matching env
        // vars directly via the `env = ...` attributes on the flags.
        responses_store_max_entries: args.responses_store_max_entries,
        responses_store_max_bytes: args.responses_store_max_bytes,
        responses_store_ttl_secs: args.responses_store_ttl_secs,
        responses_background_max_jobs: args.responses_background_max_jobs,
        responses_background_ephemeral_ttl_secs: args.responses_background_ephemeral_ttl_secs,
        responses_background_event_log_bytes: args.responses_background_event_log_bytes,
        conversation_store_max_entries: args.conversation_store_max_entries,
        conversation_store_max_bytes: args.conversation_store_max_bytes,
        conversation_store_ttl_secs: args.conversation_store_ttl_secs,
        // Forward the surgery YAML path. clap reads
        // `MLXCEL_SURGERY` directly via the `env = ...` attribute on
        // the flag, so no separate env-fallback helper is needed.
        #[cfg(feature = "surgery")]
        surgery_config_path: args.surgery,
        // serve-level block-diffusion knobs (#217 phase 3). Only diffusion
        // models read them; autoregressive models ignore them.
        max_denoising_steps: args.diffusion.max_denoising_steps,
        diffusing_interval: args.diffusion.diffusing_interval.get(),
        diffusion_sampler: args.diffusion.diffusion_sampler,
        diffusion_threshold: args.diffusion.diffusion_threshold,
        // Nemotron-Labs-Diffusion decode mode and sampler flags (#3792).
        nld_generation_mode: args.diffusion.generation_mode,
        nld_diffusion: mlxcel::server::nld_serve::NldServeOptions {
            sampler: args.diffusion.nld.diffusion_transfer_sampler,
            min_threshold: args.diffusion.nld.diffusion_min_threshold,
            scaling_factor: args.diffusion.nld.diffusion_scaling_factor,
            num_to_transfer: args.diffusion.nld.diffusion_num_to_transfer,
            max_transfer_per_step: args.diffusion.nld.diffusion_max_transfer_per_step,
            ar_weight: args.diffusion.nld.ar_weight,
            mir: mlxcel::server::nld_serve::MirServeOptions {
                block_length: args.diffusion.nld.diffusion_block_length,
                edit_threshold: args.diffusion.nld.diffusion_edit_threshold,
            },
        },
        rope: args.rope.clone(),
        cache_compat: args.cache_compat.clone(),
        context_compat: args.context_compat.clone(),
        slot_compat: args.slot_compat.clone(),
        infill: args.infill.clone(),
        embedding_compat: args.embedding_compat.clone(),
    })
}

#[cfg(test)]
#[path = "serve_tests.rs"]
mod tests;
