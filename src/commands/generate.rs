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

//! CLI text-generation command handler.
//!
//! This module keeps the user-facing `generate` flow readable by separating
//! prompt preparation, generation-mode selection, and terminal output helpers.

use anyhow::{Context, Result, anyhow, ensure};
#[cfg(feature = "xla-backend")]
use std::io::Read;
use std::io::{self, IsTerminal, Write as IoWrite};
use std::path::Path;
use std::time::{Duration, Instant};

use mlxcel::{
    GenerationStats, LanguageModel, RuntimeSetup, SamplingConfig,
    distributed::{
        PipelineWorkerInput, RequestId,
        pipeline::{
            load_in_process_stage_worker_with_adapter, resolve_in_process_pipeline_num_layers,
        },
        resolve_model_shard_plan, shard_config_from_cli, validate_supported_runtime,
    },
    downloader::resolve_model_source_with_override,
    initialize_runtime_checked,
    memory_estimate::{
        GENERATE_PREFLIGHT_REMEDIATION, MemoryEstimate, QuantHint, enforce_preflight,
        estimate_total_memory, format_bytes, format_estimate,
    },
    quant_advisor::{advise_quantization, print_quant_advice},
    sampling::{ResolvedSamplingParams, build_sampling_config},
    select_backend,
    server::chat_template::{
        ChatMessage, ChatTemplateProcessor, flatten_template_text, template_rejection_message,
    },
    server::chat_template_kwargs::ChatTemplateKwargs,
    tokenizer::load_tokenizer,
    vision::merge::InputEmbeddings,
    vlm_runtime::prepared_embedding_refs,
};
use mlxcel_core::cache::KVCacheMode;
use mlxcel_core::engine::{DirectEngine, DirectRequest};
use mlxcel_core::generation_policy::{
    initial_token_history, merged_eos_token_ids, seed_rng_if_needed,
};
use mlxcel_core::lang_analyzer::LangBiasConfig;
use mlxcel_core::sampling::{TokenBiasMap, sample_token_optimized_at};
use mlxcel_core::sampling_token_bias::compose_token_bias;

use mlxcel::cli::speculative_args::{
    full_model_block_size_problem, resolve_draft_block_size_for_target,
};
use mlxcel::cli::turbo_args::{resolve_and_announce_kv_cache_mode, resolve_kv_cache_mode};
use mlxcel::models::drafter_loader::load_drafter;
use mlxcel::models::qwen4_exp_token_only_gate::{
    TokenOnlyExactness, token_only_declined_width, token_only_refusal,
};
use mlxcel_core::drafter::{
    DrafterKind, auto_detected_full_model_dir, checkpoint_vocab_size, drafter_config_problem,
    full_model_vocab_problem, resolve_drafter_kind,
};
use mlxcel_core::speculative::full_model_drafter::{DraftModelState, FullModelDrafter};

use super::generate_vlm;
use crate::GenerateArgs;

fn generation_stats_from_duration(
    prompt_tokens: usize,
    generated_tokens: usize,
    total_time: Duration,
) -> GenerationStats {
    let decode_time_ms = total_time.as_secs_f64() * 1000.0;
    let decode_tok_per_sec = if total_time.as_secs_f64() > 0.0 {
        generated_tokens as f64 / total_time.as_secs_f64()
    } else {
        0.0
    };

    GenerationStats {
        prompt_tokens,
        generated_tokens,
        prefill_time_ms: 0.0,
        decode_time_ms,
        prefill_tok_per_sec: 0.0,
        decode_tok_per_sec,
    }
}

pub(super) fn print_runtime_setup(runtime: &RuntimeSetup) {
    if let Some(invalid) = runtime.invalid_device_override.as_deref() {
        eprintln!(
            "Ignoring invalid MLXCEL_DEVICE value {:?}; using gpu.",
            invalid
        );
    }
    mlxcel::cli_status!("Runtime device: {}", runtime.device);
    if runtime.cpu_override {
        // Say why the CPU is in use, so a CPU line on a GPU host is not read
        // as a missing backend (issue #1421).
        mlxcel::cli_status!(
            "Running on the CPU because MLXCEL_DEVICE=cpu asked for it (GPU backend available: {}).",
            mlxcel_core::gpu_backend_available()
        );
    }
    if let Some(max_memory) = runtime.wired_limit_bytes {
        mlxcel::cli_status!(
            "Wired memory limit: {:.1} GB",
            max_memory as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    } else if runtime.device == mlxcel::RuntimeDevice::Gpu {
        let max_memory = mlxcel_core::gpu_max_memory_size();
        mlxcel::cli_status!(
            "GPU memory: {:.1} GB (no wired limit)",
            max_memory as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    // Issue #55: surface the soft allocator cap when the operator set one
    // via MLXCEL_MEMORY_LIMIT, so the preflight intent is visible at boot.
    if let Some(memory_limit) = runtime.memory_limit_bytes {
        mlxcel::cli_status!(
            "MLX allocator memory limit: {:.1} GB (MLXCEL_MEMORY_LIMIT)",
            memory_limit as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
}

/// Load the model of a run, under the measured precision entry that fits it
/// (issue #4593). The caller keeps the returned scope while it generates.
fn load_generation_model(
    args: &GenerateArgs,
    preflight: Option<&MemoryEstimate>,
    kv_cache_mode: KVCacheMode,
) -> Result<(
    mlxcel::precision_startup::PrecisionScope,
    mlxcel::LoadedModel,
    mlxcel::tokenizer::MlxcelTokenizer,
)> {
    mlxcel::cli_status!("Loading model from {:?}...", args.model.model);
    // Surface the backend's GPU count (epic #486, sub-issue #487). Always 1 on
    // Metal; reports the real adapter count on a CUDA multi-GPU host, which is
    // what `--tp-size` shards across.
    mlxcel::cli_status!("Detected {} GPU(s).", mlxcel_core::gpu_device_count());
    // Alongside the count, say what architecture that GPU is and which
    // architectures this binary carries code for (#1537). On a CUDA host this
    // is the line that makes "why is the first launch slow" (PTX JIT) and "why
    // does this archive not run here" answerable from a log alone; it prints
    // nothing on Metal and CPU-only builds, where there is no capability.
    if let Some(summary) = mlxcel_core::hardware::cuda_arch_startup_summary() {
        mlxcel::cli_status!("{summary}");
    }
    // The ROCm counterpart (#1805). Prints the running `gfx` target and the
    // compiled HIP list; silent on every other backend. Before this, an AMD
    // device reported nothing here except a CUDA compute capability derived
    // from its `gfx` number, which named the wrong vendor entirely.
    if let Some(summary) = mlxcel_core::rocm_arch::rocm_arch_startup_summary() {
        mlxcel::cli_status!("{summary}");
    }
    // Name the device itself, which no backend reported before: on ROCm the
    // `device_info()` name and the carve-out size are the only way a log says
    // which AMD GPU ran and how much memory it had.
    let hw = mlxcel_core::hardware::get_hardware();
    if !hw.device_name.is_empty() {
        let memory = if hw.device_memory_bytes > 0 {
            format!(
                ", {:.2} GiB device memory",
                hw.device_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            )
        } else {
            String::new()
        };
        mlxcel::cli_status!("GPU: {} ({:?}){memory}.", hw.device_name, hw.vendor);
    }
    // And whether this process raised MLX's CUDA graph capture budgets for
    // this checkpoint's family (#1798); silent when it applied nothing.
    if let Some(summary) = mlxcel_core::hardware::cuda_graph_budget_startup_summary() {
        mlxcel::cli_status!("{summary}");
    }
    let load_start = Instant::now();
    let shard_config = shard_config_from_cli(
        args.tensor_parallel.tp_size,
        &args.tensor_parallel.tp_moe_mode,
        &args.tensor_parallel.tp_embedding_mode,
        &args.tensor_parallel.tp_lm_head_mode,
    )?;
    // Route model loading through the compute-backend seam (issue #338). Under
    // default features `select_backend()` folds to the MLX backend with no
    // runtime dispatch.
    let backend = select_backend();
    let load = || {
        if shard_config.tp_size > 1 {
            backend.load_model_with_tensor_parallel(
                &args.model.model,
                args.model.adapter.as_deref(),
                &shard_config,
            )
        } else if let Some(ref adapter_path) = args.model.adapter {
            mlxcel::cli_status!("Loading LoRA adapter from {:?}...", adapter_path);
            backend.load_model_with_adapter(&args.model.model, adapter_path)
        } else {
            backend.load_model(&args.model.model)
        }
    };
    let (precision, result) = mlxcel::precision_startup::load_with_precision(
        &precision_start(args, kv_cache_mode),
        |notice| mlxcel::cli_status!("{notice}"),
        load,
        |(model, _)| {
            let mode = args.generation.diffusion.generation_mode.as_deref();
            mlxcel::precision_startup::own_loop_reason(model, mode)
        },
    );
    let (model, tokenizer) = result?;
    let load_elapsed = load_start.elapsed();
    // Issue #55: surface "resident after load" so operators (and the
    // capstone preflight #56) can see how much MLX-allocator memory the
    // model actually consumed once weight realisation finished. On
    // Apple Silicon (Metal) this reads from the Metal allocator; on
    // Linux/CUDA from the CUDA allocator; on CPU-only it reads from the
    // no-gpu common allocator. Each backend may use a different
    // definition of "active", but the number is always whatever MLX
    // itself will compare against `memory_limit()` next.
    let snap = mlxcel_core::memory::snapshot();
    // On Windows ROCm the allocator also holds pinned host copies of the GPU
    // buffers the CPU touched (issue #2643); they come from host RAM, not from
    // the device memory `resident` counts, so they are shown beside it.
    let host_shadows = if snap.host_shadow_bytes > 0 {
        format!(
            ", host shadows: {:.1} MB",
            snap.host_shadow_bytes as f64 / (1024.0 * 1024.0)
        )
    } else {
        String::new()
    };
    mlxcel::cli_status!(
        "Model loaded in {:.3}s (resident: {:.2} GB, peak: {:.2} GB{host_shadows}).",
        load_elapsed.as_secs_f64(),
        snap.active_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        snap.peak_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    tracing::info!(
        active_bytes = snap.active_bytes,
        peak_bytes = snap.peak_bytes,
        cache_bytes = snap.cache_bytes,
        limit_bytes = snap.limit_bytes,
        host_shadow_bytes = snap.host_shadow_bytes,
        load_seconds = load_elapsed.as_secs_f64(),
        "Model resident after load",
    );

    // Issue #56: compare the pre-load estimate against MLX's
    // observed active memory once loading is complete. The delta
    // feeds future headroom-factor calibration (see the recipe on
    // `memory_estimate::DEFAULT_HEADROOM_FACTOR`).
    //
    // On Linux/CPU MLX returns zero for most memory metrics, so we
    // skip the delta when `snap.active_bytes == 0`, it would just
    // print misleading "100% under-estimate" lines. The structural
    // wiring is verified by the call site and the unit tests; the
    // numerical delta is meaningful only on Apple Silicon (Metal) /
    // CUDA backends that populate the active counter.
    if let Some(est) = preflight {
        log_estimate_vs_actual_delta(est, &snap);
    }
    Ok((precision, model, tokenizer))
}

/// What `mlxcel generate` tells the precision lookup about itself (#4593).
/// Pipeline parallelism and the OpenXLA backend never load a model here.
fn precision_start(
    args: &GenerateArgs,
    kv_cache_mode: KVCacheMode,
) -> mlxcel::precision_startup::PrecisionStart<'_> {
    use mlxcel_core::autotune::precision::{AdapterFiles, KvStorage};
    mlxcel::precision_startup::PrecisionStart {
        model_dir: &args.model.model,
        adapters: args
            .model
            .adapter
            .iter()
            .map(|path| AdapterFiles {
                path: path.clone(),
                scale: 1.0,
            })
            .collect(),
        kv: KvStorage::resolve(kv_cache_mode, &Default::default()),
        blocker: if args.tensor_parallel.tp_size > 1 {
            Some(mlxcel::precision_startup::PARTIAL_MODEL)
        } else if args.model.draft_model.is_some() {
            Some(mlxcel::precision_startup::DRAFT_MODEL)
        } else if args.generation.output_audio.is_some() {
            Some(mlxcel::precision_startup::SPEECH_OUTPUT)
        } else {
            None
        },
    }
}

/// Log the delta between a pre-load `MemoryEstimate` and the
/// post-load MLX allocator snapshot.
///
/// Skips when MLX reports zero active bytes (Linux/CPU has no
/// per-process allocator counter on the no-gpu backend). When active
/// bytes are nonzero, prints a `delta` line and emits a tracing
/// event so an off-line collector can chart preflight accuracy
/// across loads, feeding the manual recalibration recipe on
/// `DEFAULT_HEADROOM_FACTOR`.
fn log_estimate_vs_actual_delta(est: &MemoryEstimate, snap: &mlxcel_core::memory::MemorySnapshot) {
    if snap.active_bytes == 0 {
        // No allocator counter to compare against (no-gpu CPU
        // backend). Surface the no-op so operators reading the log
        // know the preflight estimate is structurally wired but
        // can't be validated numerically on this host.
        mlxcel::cli_status!(
            "Memory estimate vs actual: skipped (MLX active_memory() is 0, \
             non-Metal/CUDA backend; estimate was {} and is structurally valid \
             but cannot be verified without a populated allocator counter)",
            format_bytes(est.total_bytes),
        );
        tracing::info!(
            estimate_total = est.total_bytes,
            actual_active = snap.active_bytes,
            skipped = true,
            reason = "active_memory zero on this backend",
            "Memory estimate vs actual delta",
        );
        return;
    }

    let est_bytes = est.total_bytes;
    let actual = snap.active_bytes;
    let (delta_label, delta_bytes) = estimate_delta_label_and_bytes(est_bytes, actual);
    let ratio = if est_bytes > 0 {
        actual as f64 / est_bytes as f64
    } else {
        0.0
    };
    mlxcel::cli_status!(
        "Memory estimate vs actual: estimate {} | actual {} | {} {} (ratio {:.3})",
        format_bytes(est_bytes),
        format_bytes(actual),
        delta_label,
        format_bytes(delta_bytes),
        ratio,
    );
    tracing::info!(
        estimate_total = est_bytes,
        actual_active = actual,
        delta_bytes,
        ratio,
        headroom_factor = est.headroom_factor,
        weights_bytes = est.weights_bytes,
        kv_cache_bytes = est.kv_cache_bytes,
        runtime_headroom_bytes = est.runtime_headroom_bytes,
        backend_inflight_bytes = est.backend_inflight_bytes,
        "Memory estimate vs actual delta",
    );
}

fn estimate_delta_label_and_bytes(estimate: u64, actual: u64) -> (&'static str, u64) {
    if actual >= estimate {
        ("under-estimated by", actual.saturating_sub(estimate))
    } else {
        ("over-estimated by", estimate.saturating_sub(actual))
    }
}

fn memory_preflight_ctx_len(prompt_tokens: usize, max_tokens: usize) -> u64 {
    let total = prompt_tokens.saturating_add(max_tokens).max(1);
    u64::try_from(total).unwrap_or(u64::MAX)
}

/// Resolve a possibly-unlimited `-n/--max-tokens` value against the model's
/// context window (issue #476, llama.cpp parity).
///
/// The unlimited sentinel (`-n -1`) becomes `context_window - prompt_len` (read
/// from the checkpoint `config.json`, falling back to the shared default when
/// the model exposes no context length). An explicit `-n N` is returned
/// unchanged. A one-line note is printed when the unlimited default resolves so
/// the effective cap stays visible to the operator.
fn resolve_cli_max_tokens(requested: usize, model_dir: &Path, prompt_len: usize) -> usize {
    use mlxcel::cli::max_tokens::{
        DEFAULT_CONTEXT_WINDOW_FALLBACK, UNLIMITED_MAX_TOKENS, resolve_unlimited_max_tokens,
    };
    if requested != UNLIMITED_MAX_TOKENS {
        return requested;
    }
    let window =
        mlxcel::read_model_context_window(model_dir).unwrap_or(DEFAULT_CONTEXT_WINDOW_FALLBACK);
    let resolved = resolve_unlimited_max_tokens(requested, window, prompt_len);
    mlxcel::cli_status!(
        "Max tokens: unlimited (-1) -> {resolved} (model context window {window}, prompt {prompt_len})"
    );
    resolved
}

/// Run the `--estimate-memory` preflight for `mlxcel generate`.
///
/// Returns `Some(estimate)` when the user passed `--estimate-memory`
/// (so the caller can later log the estimate-vs-actual delta), and
/// `None` when the preflight was not requested. The function never
/// allocates on MLX and never touches the model.
///
/// When `total > available` and `--force` was not set, returns
/// `Err(...)` with an actionable message that names the over-budget
/// figure and the override flags. Always prints the formatted
/// breakdown before aborting so operators can see the same byte
/// table `mlxcel inspect` would have shown.
fn run_memory_preflight(
    args: &GenerateArgs,
    prompt_token_count: usize,
) -> Result<Option<MemoryEstimate>> {
    if !args.generation.estimate_memory {
        return Ok(None);
    }

    let requested = resolve_kv_cache_mode(
        args.generation.turbo.cache_type_k.as_deref(),
        args.generation.turbo.cache_type_v.as_deref(),
        args.generation.turbo.kv_cache_mode.as_deref(),
    )
    .map_err(|e| anyhow::anyhow!("{}", e))?;
    // Estimate against the mode that will really be built (issue #1350), not
    // the one requested, or the preflight would size an int8 cache for a model
    // whose caches resolve back to fp16. The substitution has already been
    // announced by `run_generate`, so resolve quietly here.
    let (kv_cache_mode, _) =
        mlxcel::cli::turbo_args::resolve_effective_kv_cache_mode(requested, &args.model.model);
    // Size the KV cache for the tokens that can actually enter the cache:
    // rendered prompt tokens plus the requested decode budget. This still runs
    // before model load, but after tokenizer/template processing has made the
    // prompt length knowable.
    let ctx_len = memory_preflight_ctx_len(prompt_token_count, args.generation.max_tokens);

    let estimate = estimate_total_memory(
        &args.model.model,
        ctx_len,
        1,
        QuantHint::Default,
        kv_cache_mode,
    );

    let banner = format_estimate(&args.model.model, &estimate);
    mlxcel::cli_status!("{banner}");

    enforce_preflight(
        &estimate,
        args.generation.force_memory,
        GENERATE_PREFLIGHT_REMEDIATION,
    )?;

    Ok(Some(estimate))
}

fn cli_pipeline_requested(args: &GenerateArgs) -> bool {
    args.pipeline_parallel.pp_size > 1 || args.pipeline_parallel.pp_layers.is_some()
}

fn validate_pipeline_parallel_args(args: &GenerateArgs) -> Result<()> {
    let pp = &args.pipeline_parallel;
    ensure!(
        pp.pp_micro_batch_size > 0,
        "--pp-micro-batch-size must be greater than 0"
    );
    // Pipeline parallelism is off: nothing to validate here. This includes
    // TP-only runs (`--tp-size > 1` with the default `--pp-size 1`), which are
    // a supported, shipped path and are dispatched on `tp_size` elsewhere.
    // Past this point `pp_layers.is_some() || pp_size >= 2` always holds.
    if pp.pp_layers.is_none() && pp.pp_size <= 1 {
        return Ok(());
    }

    // 2D (PP x TP) composition is now supported. The per-axis operator manual
    // pages are `distributed/tensor-parallelism.md` and
    // `distributed/pipeline-parallelism.md` under the `docs/en` tree that
    // `mkdocs.yml` builds from. Those sources live in the separate
    // documentation tree rather than here, which is deliberate and not drift
    // (see `docs/README.md`). The in-checkout summary is
    // `docs/distributed.md`; it covers the PP and TP knobs in separate sections
    // and does not write up the 2D composition yet.
    let tp_size = args.tensor_parallel.tp_size;
    if tp_size > 1 {
        // Soft guard against an inconsistent topology. It is reachable only
        // with `--pp-size 0` plus an explicit `--pp-layers` spec (which gets
        // past the early return) alongside `--tp-size > 1`. The full
        // `pp_size * tp_size == nodes` check is performed at the cluster-TOML
        // validator layer for remote topologies; here we only guard the local
        // single-process 2D case.
        ensure!(
            pp.pp_size > 0,
            "inconsistent 2D topology: pp_size={} tp_size={}",
            pp.pp_size,
            tp_size
        );
    }
    // LoRA adapter composition with PP is supported, adapters are loaded at
    // stage initialization via `load_in_process_stage_worker_with_adapter`.
    // Single-adapter only; multi-adapter stacking and runtime hot-swap
    // remain out of scope for v1.
    ensure!(
        args.model.draft_model.is_none() && !args.prompt_lookup.prompt_lookup,
        "CLI pipeline parallelism does not support speculative decoding yet"
    );
    ensure!(
        args.generation.image.is_empty()
            && args.generation.audio.is_none()
            && args.generation.video.is_empty(),
        "CLI pipeline parallelism currently supports text-only generation"
    );
    if let Some(spec) = pp.pp_layers.as_deref() {
        ensure!(
            !spec.trim().is_empty(),
            "--pp-layers must not be empty when provided"
        );
    }
    Ok(())
}

fn resolve_cli_pipeline_assignments(
    model_dir: &Path,
    num_layers: usize,
    args: &GenerateArgs,
) -> Result<Vec<mlxcel::distributed::StageAssignment>> {
    // Use the model-aware profile builder so MoE expert variation and
    // Gemma 4 KV-shared adjacency are honoured by default. This drops the
    // earlier requirement for manual `--pp-layers` on those models.
    let (assignments, report) =
        mlxcel::distributed::pipeline::resolve_in_process_stage_assignments_for_model(
            model_dir,
            num_layers,
            Some(args.pipeline_parallel.pp_size),
            args.pipeline_parallel.pp_layers.as_deref(),
        )?;
    mlxcel::distributed::pipeline::log_partition_quality(&report);
    Ok(assignments)
}

fn resolve_cli_pipeline_num_layers(model_dir: &Path) -> Result<usize> {
    resolve_in_process_pipeline_num_layers(model_dir).map_err(|err| anyhow!("{err}"))
}

/// What the KV banner counts layers over: the layer count and, for a loaded
/// model that reports it, what each cache really stores (issue #3378).
#[derive(Debug, Clone, Copy)]
struct BannerLayers<'a> {
    num_layers: usize,
    storage_modes: Option<&'a [Option<KVCacheMode>]>,
}

/// Print the `KV cache mode:` line (and its `applied to N of M layers` suffix).
fn print_kv_cache_mode_banner(
    args: &GenerateArgs,
    requested_kv_cache_mode: KVCacheMode,
    kv_cache_mode: KVCacheMode,
    layers: BannerLayers<'_>,
) {
    let kv_cache_mode_suffix =
        kv_cache_mode_banner_suffix(requested_kv_cache_mode, kv_cache_mode, layers);

    match kv_cache_mode {
        KVCacheMode::Int8 => {
            // The same flag selects two codecs: the affine group-64 latent on
            // an absorbed MLA cache (issue #3155), per-token absmax elsewhere.
            let codec = match mlxcel::cli::mla_latent_option::model_latent_bits(
                kv_cache_mode,
                std::path::Path::new(&args.model.model),
            ) {
                Some(bits) => mlxcel::cli::mla_latent_option::latent_codec_label(bits),
                None => "per-token absmax quantization".to_string(),
            };
            mlxcel::cli_status!("KV cache mode: int8 ({codec}){kv_cache_mode_suffix}");
        }
        KVCacheMode::Q4 => {
            mlxcel::cli_status!(
                "KV cache mode: q4 (4-bit K/V, group 32, global layers only){kv_cache_mode_suffix}"
            );
        }
        KVCacheMode::Turbo4Asym => {
            mlxcel::cli_status!(
                "KV cache mode: fp16+turbo4 (asymmetric Fp16-K + Turbo4-V, ~26% KV savings){kv_cache_mode_suffix}"
            );
        }
        KVCacheMode::Turbo4 => {
            // Reached only when the family is on
            // `ALLOWED_SYMMETRIC_TURBO_FAMILIES`: a non-allowlisted request was
            // already resolved to Turbo4Asym above, which is why this line no
            // longer describes a fallback that had never been performed.
            mlxcel::cli_status!(
                "KV cache mode: turbo4 (symmetric Turbo4-K + Turbo4-V, ~73% KV savings; \
                 this family is on the symmetric-Turbo4 allowlist){kv_cache_mode_suffix}"
            );
        }
        KVCacheMode::Turbo4Delegated => {
            mlxcel::cli_status!(
                "KV cache mode: turbo4-delegated (Fp16-K + Turbo4-V with hot/cold split, \
                 ~26% KV savings + 97-100% FP16 decode speed at long context){kv_cache_mode_suffix}"
            );
        }
        KVCacheMode::Turbo3Asym => {
            mlxcel::cli_status!(
                "KV cache mode: fp16+turbo3 (asymmetric Fp16-K + Turbo3-V, \
                 ~5.1x total KV savings){kv_cache_mode_suffix}"
            );
        }
        KVCacheMode::Fp16 | KVCacheMode::Fp8E4m3 => {
            // Fp16 is the default and normally announces nothing. When it is
            // the *result* of a substitution the operator asked for something
            // else, so name the mode actually in force (issue #1350). The
            // reason was printed to stderr by
            // `resolve_and_announce_kv_cache_mode`.
            mlxcel::cli_status!("KV cache mode: fp16{kv_cache_mode_suffix}");
        }
    }
}

fn kv_cache_mode_banner_suffix(
    requested: KVCacheMode,
    effective: KVCacheMode,
    layers: BannerLayers<'_>,
) -> String {
    // A model that reports what each cache stores is counted by that table, one
    // entry per cache it keeps (Inkling 2 keeps one per layer visit, 48 for
    // Mini, not the 24 physical layers in `config.json`), and a cache that
    // stores FP16 under a quantized request does not count as applied.
    let (applied, total) = match layers.storage_modes {
        Some(stored) => (
            stored
                .iter()
                .filter(|mode| **mode == Some(effective))
                .count(),
            stored.len(),
        ),
        None => {
            let boundary = mlxcel_core::cache::turbo::boundary_v_layers_from_env();
            let modes = mlxcel_core::cache::turbo::resolve_layer_modes(
                effective,
                layers.num_layers,
                boundary,
            );
            (
                modes.iter().filter(|mode| **mode == effective).count(),
                modes.len(),
            )
        }
    };
    if requested != effective {
        format!(
            " (requested {requested}; effective {effective}; applied to {applied} of {total} layers)"
        )
    } else {
        format!(" (applied to {applied} of {total} layers)")
    }
}

/// Collects up to `max_tokens` sampled tokens. `next_token` receives the
/// previously accepted token (`None` for the first sample, which reads the
/// prefill logits) and returns the next sample. An EOS sample ends generation
/// without being appended, matching the single-process loop, so the caller
/// neither prints nor counts it (#3781). The model is advanced only when one
/// more token is needed.
fn collect_tokens_until_eos(
    max_tokens: usize,
    eos_token_ids: &[i32],
    mut next_token: impl FnMut(Option<i32>) -> Result<i32>,
) -> Result<Vec<i32>> {
    let mut tokens = Vec::with_capacity(max_tokens);
    let mut previous = None;
    while tokens.len() < max_tokens {
        let token = next_token(previous)?;
        if eos_token_ids.contains(&token) {
            break;
        }
        tokens.push(token);
        previous = Some(token);
    }
    Ok(tokens)
}

fn generate_pipeline_text(
    model_dir: &Path,
    num_layers: usize,
    prompt_tokens: &[i32],
    max_tokens: usize,
    sampling_config: &SamplingConfig,
    args: &GenerateArgs,
) -> Result<(Vec<i32>, GenerationStats)> {
    let assignments = resolve_cli_pipeline_assignments(model_dir, num_layers, args)?;
    ensure!(
        assignments.len() >= 2,
        "pipeline execution requires at least 2 stages"
    );

    if let Some(ref adapter_path) = args.model.adapter {
        mlxcel::cli_status!(
            "Loading LoRA adapter from {:?} across {} pipeline stages...",
            adapter_path,
            assignments.len(),
        );
    }
    let mut worker_loop = load_in_process_stage_worker_with_adapter(
        model_dir,
        &assignments,
        args.pipeline_parallel.pp_micro_batch_size,
        args.model.adapter.as_deref(),
    )?;

    let request_id = RequestId::new();
    let prompt_ids = mlxcel_core::from_slice_i32(prompt_tokens, &[1, prompt_tokens.len() as i32]);

    let prefill_start = Instant::now();
    let mut current_logits = worker_loop
        .run_to_completion(vec![PipelineWorkerInput::new(
            request_id.clone(),
            prompt_ids,
        )])?
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("Pipeline worker loop did not return a prefill output"))?
        .logits;
    let prefill_elapsed = prefill_start.elapsed();

    seed_rng_if_needed(sampling_config);
    let eos_token_ids = merged_eos_token_ids(
        mlxcel::read_eos_token_ids(model_dir),
        &sampling_config.stop_token_ids,
    );
    let mut token_history =
        initial_token_history(prompt_tokens, sampling_config.needs_token_history());
    let decode_start = Instant::now();
    // The absolute position of the next draw, which keys a seeded row (#4135).
    let mut position = prompt_tokens.len();

    let generated_tokens = collect_tokens_until_eos(max_tokens, &eos_token_ids, |previous| {
        if let Some(previous) = previous {
            if sampling_config.needs_token_history() {
                token_history.push(previous);
            }
            let next_input = mlxcel_core::from_slice_i32(&[previous], &[1, 1]);
            current_logits = worker_loop
                .run_to_completion(vec![PipelineWorkerInput::new(
                    request_id.clone(),
                    next_input,
                )])?
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("Pipeline worker loop did not return a decode output"))?
                .logits;
        }
        let logits = current_logits
            .as_ref()
            .ok_or_else(|| anyhow!("Pipeline worker loop returned no logits"))?;
        let (token_arr, _processed_logits) =
            sample_token_optimized_at(logits, sampling_config, &token_history, position);
        position += 1;
        mlxcel_core::eval(&token_arr);
        Ok(mlxcel_core::item_i32(&token_arr))
    })?;

    let decode_elapsed = decode_start.elapsed();
    let stats = GenerationStats {
        prompt_tokens: prompt_tokens.len(),
        generated_tokens: generated_tokens.len(),
        prefill_time_ms: prefill_elapsed.as_secs_f64() * 1000.0,
        decode_time_ms: decode_elapsed.as_secs_f64() * 1000.0,
        prefill_tok_per_sec: if prefill_elapsed.as_secs_f64() > 0.0 {
            prompt_tokens.len() as f64 / prefill_elapsed.as_secs_f64()
        } else {
            0.0
        },
        decode_tok_per_sec: if decode_elapsed.as_secs_f64() > 0.0 {
            generated_tokens.len() as f64 / decode_elapsed.as_secs_f64()
        } else {
            0.0
        },
    };

    Ok((generated_tokens, stats))
}

fn validate_tensor_parallel_args(args: &GenerateArgs) -> Result<()> {
    let shard_config = shard_config_from_cli(
        args.tensor_parallel.tp_size,
        &args.tensor_parallel.tp_moe_mode,
        &args.tensor_parallel.tp_embedding_mode,
        &args.tensor_parallel.tp_lm_head_mode,
    )?;
    let summary = resolve_model_shard_plan(&args.model.model, shard_config)?;
    if summary.shard_config.tp_size > 1 {
        mlxcel::cli_status!("Tensor parallel request: {}", summary.summary_line());
    }
    validate_supported_runtime(
        &args.model.model,
        summary.shard_config.clone(),
        args.model.adapter.as_deref(),
    )
    .map(|_| ())
}

/// A looped Qwen 3.5 family (SenseNova-Loop #3217, ACE-Music #3938) runs only
/// on the classic single-device decode path: every speculative round loop
/// (MTP, DFlash, a draft model, prompt lookup) and the tensor- and
/// pipeline-parallel runtimes run the decoder over its physical layers,
/// without the loop. Refused by name before the model loads, so no drafter or
/// peer is ever contacted.
fn validate_looped_cli_unsupported_options(args: &GenerateArgs) -> Result<()> {
    // An unreadable checkpoint is reported by the loader.
    let Ok(model_type) = mlxcel::models::get_model_type(&args.model.model) else {
        return Ok(());
    };
    let speculative = args.model.draft_model.is_some()
        || args.speculative.draft_kind.is_some()
        || args.speculative.draft_block_size.is_some()
        || args.prompt_lookup.prompt_lookup;
    match mlxcel::models::looped_runtime::unsupported_runtime_reason(
        model_type,
        speculative,
        args.tensor_parallel.tp_size > 1,
        cli_pipeline_requested(args),
    ) {
        Some(reason) => Err(anyhow!(reason)),
        None => Ok(()),
    }
}

fn muse_glimmer_cli_target(model_path: &Path) -> bool {
    matches!(
        mlxcel::models::get_model_type(model_path),
        Ok(mlxcel::models::ModelType::MuseGlimmerVLM | mlxcel::models::ModelType::MuseGlimmer)
    )
}

fn xla_backend_requested_from_env() -> bool {
    std::env::var("MLXCEL_BACKEND")
        .ok()
        .is_some_and(|backend| backend.eq_ignore_ascii_case("xla"))
}

pub(super) fn validate_muse_glimmer_cli_unsupported_options(
    args: &GenerateArgs,
    kv_cache_mode: KVCacheMode,
) -> Result<()> {
    if !muse_glimmer_cli_target(&args.model.model) {
        return Ok(());
    }

    ensure!(
        args.model.adapter.is_none(),
        "Muse Glimmer VLM does not support LoRA/adapters; remove --adapter"
    );
    // Offline drafting on Muse Glimmer is a DFlash2 drafter on the DFlash
    // round loop (issue #4133); the Muse Glimmer assistant runs through
    // mlxcel-server only.
    match &args.model.draft_model {
        None => ensure!(
            args.speculative.draft_kind.is_none() && args.speculative.draft_block_size.is_none(),
            "Muse Glimmer takes --draft-kind and --draft-block-size only together with \
             --draft-model pointing at a Muse Glimmer DFlash2 drafter (architectures \
             DFlash2DraftModel); remove them or add the drafter"
        ),
        Some(draft_model) => {
            ensure!(
                mlxcel_core::drafter::raon_dflash2::RaonDFlash2Config::is_raon_dflash2_dir(
                    draft_model
                ),
                "`mlxcel generate` drafts Muse Glimmer only with a DFlash2 drafter \
                 (architectures DFlash2DraftModel, for example z-lab/Muse-Glimmer-30B-DFlash2 \
                 or meta-models/Muse-Glimmer-1.5-30B-INT4-assistant); {} is not one. The Muse \
                 Glimmer assistant runs through mlxcel-server",
                draft_model.display()
            );
            ensure!(
                args.speculative
                    .draft_kind
                    .as_deref()
                    .is_none_or(|kind| kind.eq_ignore_ascii_case("dflash")),
                "Muse Glimmer runs its DFlash2 drafter on the DFlash round loop only; pass \
                 --draft-kind dflash or leave it unset"
            );
        }
    }
    // The original 1.0 and 1.5 releases declare a video processor; some MLX
    // conversions do not, and a malformed one is refused with its reason
    // (issues #4131, #4323).
    if !args.generation.video.is_empty()
        && let Some(reason) =
            mlxcel::vision::processors::muse_glimmer_video::muse_glimmer_video_refusal(
                &args.model.model,
            )
    {
        return Err(anyhow!(reason));
    }
    // `q4` stores the global layers as 4-bit and keeps the sliding
    // layers FP16 (issue #4134); the other quantized modes are not wired.
    ensure!(
        matches!(kv_cache_mode, KVCacheMode::Fp16 | KVCacheMode::Q4),
        "Muse Glimmer VLM does not support INT8/Turbo KV cache modes because it owns \
         mixed sliding/full caches; use --kv-cache-mode fp16 or q4"
    );
    ensure!(
        !cli_pipeline_requested(args),
        "Muse Glimmer VLM does not support pipeline-parallel inference yet"
    );
    ensure!(
        !xla_backend_requested_from_env(),
        "Muse Glimmer VLM does not support XLA/IREE/OpenXLA execution yet; unset \
         MLXCEL_BACKEND=xla"
    );

    Ok(())
}

fn template_rejection_cli_error(err: &anyhow::Error) -> Option<anyhow::Error> {
    template_rejection_message(err)
        .map(|message| anyhow!("Chat template rejected the request: {message}"))
}

/// The template kwargs the CLI sets for one render: `--reasoning-effort`, run
/// through the server's own request-to-kwargs resolution (issue #3378). Empty
/// when the flag is absent, which keeps every render byte-identical.
fn cli_template_kwargs(
    processor: &ChatTemplateProcessor,
    media: &CliPromptMedia,
) -> Result<ChatTemplateKwargs> {
    match media.reasoning_effort.as_deref() {
        Some(level) => {
            mlxcel::server::in_process::reasoning_effort::cli_template_kwargs(processor, level)
        }
        None => Ok(ChatTemplateKwargs::new()),
    }
}

#[allow(dead_code)]
fn apply_user_chat_template(
    processor: &ChatTemplateProcessor,
    user_prompt: &str,
    kwargs: &ChatTemplateKwargs,
) -> Result<String> {
    apply_user_chat_template_with_system(processor, user_prompt, kwargs, None)
}

fn apply_user_chat_template_with_system(
    processor: &ChatTemplateProcessor,
    user_prompt: &str,
    kwargs: &ChatTemplateKwargs,
    system: Option<&str>,
) -> Result<String> {
    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: system.to_string(),
        });
    }
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: user_prompt.to_string(),
    });

    processor
        .apply_with_kwargs(&messages, None, kwargs)
        .or_else(|err| {
            if let Some(rejection) = template_rejection_cli_error(&err) {
                Err(rejection)
            } else {
                Ok(user_prompt.to_string())
            }
        })
}

/// The system message for the CLI turn: the user's `--system-prompt`, else the
/// LFM3-Audio transcription default when the turn carries audio and does not
/// ask for speech output.
fn cli_system_prompt(args: &GenerateArgs) -> Option<String> {
    if let Some(system) = &args.generation.system_prompt {
        return Some(system.clone());
    }
    if args.generation.output_audio.is_some() || args.generation.audio.is_none() {
        return None;
    }
    let is_lfm3_audio = matches!(
        mlxcel::models::get_model_type(Path::new(&args.model.model)).ok(),
        Some(mlxcel::models::ModelType::Lfm3Audio) | Some(mlxcel::models::ModelType::Lfm3Omni)
    );
    is_lfm3_audio.then(|| "Perform ASR in English.".to_string())
}

/// Where one clip the video-frames fallback turned into stills sits in the
/// rendered CLI user turn: its lead sentence, then one image placeholder per
/// frame (issue #1766).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CliVideoFrameGroup {
    /// [`mlxcel::video::video_frames_lead_text`] for this clip's own frame
    /// count.
    pub(crate) lead_text: String,
    /// Frames of this clip, which is how many image placeholders follow the
    /// sentence.
    pub(crate) frames: usize,
}

/// The non-text inputs of the CLI user turn, in the order the chat template
/// renders them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct CliPromptMedia {
    /// The caller's own `--image` inputs, rendered first.
    pub(crate) images: usize,
    /// Clips the video-frames fallback replaced with stills, in `--video`
    /// order. Each renders as its lead sentence followed by its frames, after
    /// `images`, which is the order [`CliVideoFrames::splice_into`] appends the
    /// frame files to `--image` in. It is also the layout the server's
    /// `apply_video_frame_expansion` gives a body that lists the same clips
    /// ahead of its question, so for such a body both fronts render the same
    /// prompt, with or without image items in the template.
    pub(crate) video_frame_groups: Vec<CliVideoFrameGroup>,
    /// `<|video|>` content parts, for a family that consumes the clip
    /// natively (see [`cli_video_content_part_count`]).
    pub(crate) videos: usize,
    /// `--audio` inputs.
    pub(crate) audios: usize,
    /// `--reasoning-effort`, normalized (issue #3378). Rendered through the
    /// template's `reasoning_effort` kwarg; `None` keeps the template default.
    pub(crate) reasoning_effort: Option<String>,
}

impl CliPromptMedia {
    /// Image placeholders in total: the caller's own images plus every
    /// fallback frame.
    fn image_placeholders(&self) -> usize {
        self.images
            + self
                .video_frame_groups
                .iter()
                .map(|group| group.frames)
                .sum::<usize>()
    }

    /// The user text for a render with no content list to place the lead
    /// sentences in (no chat template, a template without image items, or one
    /// that failed on the list): the turn's text items, each clip's lead
    /// sentence in clip order and then the question, flattened by
    /// [`flatten_template_text`].
    ///
    /// That is the helper the server's typed-message render flattens the same
    /// turn with, so a template without image items gets identical user text
    /// from both fronts: the sentences join each other and the question with
    /// no separator (issue #1766). Without fallback clips this is the question
    /// unchanged.
    fn flattened_text(&self, user_prompt: &str) -> String {
        let mut parts: Vec<serde_json::Value> = self
            .video_frame_groups
            .iter()
            .map(|group| serde_json::json!({"type": "text", "text": group.lead_text}))
            .collect();
        parts.push(serde_json::json!({"type": "text", "text": user_prompt}));
        flatten_template_text(&serde_json::Value::Array(parts))
    }
}

/// Apply chat template with image / video / audio placeholders for VLM models.
///
/// Creates multimodal content entries that Gemma3-style templates can
/// render into `<start_of_image>` / `<|video|>` / `<|audio|>` markers (which
/// are later expanded into full soft-token blocks by the per-family expansion
/// helpers).
///
/// Each modality is decided on its own (issue #1789): image items (and the
/// fallback frames) only when the template handles `type == 'image'`, video
/// items only when it handles `type == 'video'`, audio items only when it
/// handles `type == 'audio'`. A template with none of the three falls back to
/// text-only.
#[allow(dead_code)]
fn apply_vlm_chat_template(
    processor: &ChatTemplateProcessor,
    user_prompt: &str,
    media: &CliPromptMedia,
) -> Result<String> {
    apply_vlm_chat_template_with_system(processor, user_prompt, media, None)
}

fn apply_vlm_chat_template_with_system(
    processor: &ChatTemplateProcessor,
    user_prompt: &str,
    media: &CliPromptMedia,
    system: Option<&str>,
) -> Result<String> {
    // The list shape follows the template as a whole, the way the server's
    // raw-render choice does: a typed content list is built when the template
    // handles image, video or audio items. Templates that handle none of them
    // (e.g. Vicuna, ChatML) would render the raw JSON list as text, producing
    // garbled output. The items inside the list are decided per modality
    // (issue #1789), so a template with a `video` branch and no `image`
    // branch still gets the video item, as the server hands it.
    let emit_image = processor.supports_image_content();
    let emit_video = media.videos > 0 && processor.supports_video_content();
    let emit_audio = media.audios > 0 && processor.supports_audio_content();
    let kwargs = cli_template_kwargs(processor, media)?;
    if !(emit_image || processor.supports_video_content() || processor.supports_audio_content()) {
        return apply_user_chat_template_with_system(
            processor,
            &media.flattened_text(user_prompt),
            &kwargs,
            system,
        );
    }

    // Build a multimodal content list:
    // [{type: image}, ..., {type: video}, ..., {type: text, text: prompt},
    //  {type: audio}, ...].
    // Video and audio items are only included when the template renders them
    // (so the marker lands inside the user turn, alongside the question,
    // instead of before it). Placing the marker in the user turn matters: a
    // video spliced before the user turn yields no grounded answer (issue
    // #164), and an audio block placed in the model turn forces an immediate
    // EOS (issue #436).
    //
    // Ordering (issue #797): images and video precede the prompt text, but the
    // audio placeholder must follow it. Upstream mlx-vlm's Gemma 4 formatter
    // (`_format_list_with_image_type`, selected by `LIST_WITH_IMAGE_TYPE_TEXT`
    // for `gemma4` / `gemma3n`) builds the user content as
    // `[image]*n + [text] + [audio]*n`, i.e. audio AFTER the text, and the
    // server audio path lands the block in the same place (it splices the
    // BOA / AUDIO / EOA run right before the user turn's closing
    // `<end_of_turn>`, see `expand_gemma4_audio_tokens_for_server`). Rendering
    // audio BEFORE the text fed the 12B Unified checkpoint an out-of-distribution
    // frame that deterministically flipped it from transcription into answering
    // the perceived content on acoustically hard clips, and diverged from the
    // server. Keep audio last so the CLI and server render the identical audio
    // user turn.
    // https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/prompt_utils.py
    let mut content_parts: Vec<serde_json::Value> = Vec::new();
    if emit_image {
        for _ in 0..media.images {
            content_parts.push(serde_json::json!({"type": "image"}));
        }
    }
    // Clips the fallback turned into stills (issue #1766): each clip's own
    // lead sentence immediately ahead of that clip's frames, so two clips reach
    // the model as two announced runs of frames rather than one undivided run
    // under a sentence naming their sum.
    for group in &media.video_frame_groups {
        content_parts.push(serde_json::json!({"type": "text", "text": group.lead_text}));
        if emit_image {
            for _ in 0..group.frames {
                content_parts.push(serde_json::json!({"type": "image"}));
            }
        }
    }
    if emit_video {
        for _ in 0..media.videos {
            content_parts.push(serde_json::json!({"type": "video"}));
        }
    }
    content_parts.push(serde_json::json!({"type": "text", "text": user_prompt}));
    if emit_audio {
        for _ in 0..media.audios {
            content_parts.push(serde_json::json!({"type": "audio"}));
        }
    }

    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(serde_json::json!({"role": "system", "content": system}));
    }
    messages.push(serde_json::json!({
        "role": "user",
        "content": content_parts,
    }));
    let messages = serde_json::Value::Array(messages);

    processor
        .apply_raw_with_kwargs(&messages, None, &kwargs)
        .or_else(|err| {
            if let Some(rejection) = template_rejection_cli_error(&err) {
                Err(rejection)
            } else {
                // Fallback: text-only template
                apply_user_chat_template_with_system(
                    processor,
                    &media.flattened_text(user_prompt),
                    &kwargs,
                    system,
                )
            }
        })
}

#[allow(dead_code)]
fn resolve_cli_prompt(
    user_prompt: &str,
    no_chat_template: bool,
    processor: Option<&ChatTemplateProcessor>,
    media: &CliPromptMedia,
) -> Result<String> {
    resolve_cli_prompt_with_system(user_prompt, no_chat_template, processor, media, None)
}

fn resolve_cli_prompt_with_system(
    user_prompt: &str,
    no_chat_template: bool,
    processor: Option<&ChatTemplateProcessor>,
    media: &CliPromptMedia,
    system: Option<&str>,
) -> Result<String> {
    if no_chat_template {
        return Ok(media.flattened_text(user_prompt));
    }

    processor.map_or_else(
        || Ok(media.flattened_text(user_prompt)),
        |processor| {
            let kwargs = cli_template_kwargs(processor, media)?;
            // Route an audio-bearing request through the VLM template only when
            // the template actually renders audio content items. This keeps the
            // prompt byte-identical to the text-only path for every model whose
            // template does not handle `type == 'audio'` (no regression), while
            // letting Gemma 4 emit a `<|audio|>` marker in the user turn so the
            // per-family token expansion finds and expands it in place
            // (issue #436).
            let emit_audio = media.audios > 0 && processor.supports_audio_content();
            if media.image_placeholders() > 0 || media.videos > 0 || emit_audio {
                apply_vlm_chat_template_with_system(processor, user_prompt, media, system)
            } else {
                apply_user_chat_template_with_system(
                    processor,
                    &media.flattened_text(user_prompt),
                    &kwargs,
                    system,
                )
            }
        },
    )
}

pub(super) fn load_cli_prompt(
    model_path: &Path,
    tokenizer: &crate::MlxcelTokenizer,
    user_prompt: &str,
    no_chat_template: bool,
    media: &CliPromptMedia,
) -> Result<String> {
    load_cli_prompt_with_system(
        model_path,
        tokenizer,
        user_prompt,
        no_chat_template,
        media,
        None,
    )
}

pub(super) fn load_cli_prompt_with_system(
    model_path: &Path,
    tokenizer: &crate::MlxcelTokenizer,
    user_prompt: &str,
    no_chat_template: bool,
    media: &CliPromptMedia,
    system: Option<&str>,
) -> Result<String> {
    // The template front the server renders with (`server::chat_front`,
    // #2176): the checkpoint's template with the `enable_thinking` default a
    // think-marker tokenizer gets (mlx-lm PR #1114), except for a Gemma 4
    // template that wants thinking off (issue #686).
    let processor = if no_chat_template {
        None
    } else {
        mlxcel::server::chat_front::load_model_chat_template(model_path, tokenizer)
    };

    resolve_cli_prompt_with_system(
        user_prompt,
        no_chat_template,
        processor.as_ref(),
        media,
        system,
    )
}

/// Number of `<|video|>` content parts to render into the CLI chat prompt.
///
/// Encoder-free `gemma4_unified`, `lfm3_vl` and Qwen-VL families expand a real
/// `video_token_id` placeholder inside the user turn. Other families
/// (including the ViT-backed `gemma4` VLM, which splices video frames after BOS
/// via a sentinel) keep `0` so their prompt rendering stays byte-for-byte
/// unchanged. On any detection failure we conservatively return `0`.
fn cli_video_content_part_count(model_path: &Path, num_videos: usize) -> usize {
    if num_videos == 0 {
        return 0;
    }
    match mlxcel::models::get_model_type(model_path) {
        Ok(
            mlxcel::models::ModelType::Gemma4Unified
            | mlxcel::models::ModelType::LlavaOnevisionVLM
            | mlxcel::models::ModelType::Lfm3VL
            | mlxcel::models::ModelType::Lfm3Omni
            | mlxcel::models::ModelType::Qwen2VL
            | mlxcel::models::ModelType::Qwen25VL
            | mlxcel::models::ModelType::Qwen3VL
            | mlxcel::models::ModelType::Qwen3VLMoe
            | mlxcel::models::ModelType::Qwen35VLM
            | mlxcel::models::ModelType::Qwen35MoeVLM
            | mlxcel::models::ModelType::Qwen4ExpVLM
            | mlxcel::models::ModelType::Glm5NextVLM,
        ) => num_videos,
        // Muse Glimmer renders a `<|video|>` part per clip (issue #4131).
        Ok(model_type @ mlxcel::models::ModelType::MuseGlimmerVLM)
            if mlxcel::models::model_has_native_video(model_type, model_path) =>
        {
            num_videos
        }
        _ => 0,
    }
}

/// One `--video` clip the fallback replaced with stills (issue #1322).
pub(crate) struct CliVideoClipFrames {
    /// [`mlxcel::video::video_frames_lead_text`] for this clip's own frame
    /// count, so two clips get two sentences rather than one naming their sum
    /// (issue #1766).
    pub(crate) lead_text: String,
    /// The clip's frames as PNG files, in chronological order.
    pub(crate) frame_paths: Vec<std::path::PathBuf>,
}

/// Frames the `--video` clips were replaced with, one entry per clip in
/// `--video` order, plus the directory that holds them (issues #1322, #1766).
pub(crate) struct CliVideoFrames {
    pub(crate) clips: Vec<CliVideoClipFrames>,
    /// Private per-run directory holding every frame: mode 0700 on Unix, and
    /// each PNG in it 0600. Dropping it removes the directory and the frames,
    /// so it has to outlive the vision-tower read.
    dir: mlxcel::video::PrivateTempDir,
}

impl CliVideoFrames {
    /// Create the empty private directory the frames are written into.
    pub(crate) fn create() -> Result<Self> {
        let dir = mlxcel::video::PrivateTempDir::create("mlxcel-video-frames").map_err(|err| {
            anyhow!("Failed to create a private temporary directory for video frames: {err}")
        })?;
        Ok(Self {
            clips: Vec::new(),
            dir,
        })
    }

    /// Write one clip's PNG frames, in chronological order, and record the
    /// lead sentence naming this clip's own frame count.
    pub(crate) fn push_clip(&mut self, pngs: &[Vec<u8>]) -> Result<()> {
        let clip_index = self.clips.len();
        let mut frame_paths = Vec::with_capacity(pngs.len());
        for (frame_index, png) in pngs.iter().enumerate() {
            let name = format!("clip{clip_index:03}-frame{frame_index:04}.png");
            let path = self.dir.write_file(&name, png).map_err(|err| {
                anyhow!(
                    "Failed to write video frame {name} into {}: {err}",
                    self.dir.path().display()
                )
            })?;
            frame_paths.push(path);
        }
        self.clips.push(CliVideoClipFrames {
            lead_text: mlxcel::video::video_frames_lead_text(pngs.len()),
            frame_paths,
        });
        Ok(())
    }

    /// Hand the frames to the run. They join `images` after the caller's own
    /// `--image` inputs, clip by clip, and `videos` empties so
    /// `prepare_local_vlm_embeddings` never sees a clip. Returns the per-clip layout
    /// the prompt renderer needs, in the same order, and the directory guard,
    /// which the caller holds until the vision tower has read the files.
    pub(crate) fn splice_into(
        self,
        images: &mut Vec<std::path::PathBuf>,
        videos: &mut Vec<std::path::PathBuf>,
    ) -> (Vec<CliVideoFrameGroup>, mlxcel::video::PrivateTempDir) {
        let Self { clips, dir } = self;
        let mut groups = Vec::with_capacity(clips.len());
        for clip in clips {
            groups.push(CliVideoFrameGroup {
                lead_text: clip.lead_text,
                frames: clip.frame_paths.len(),
            });
            images.extend(clip.frame_paths);
        }
        videos.clear();
        (groups, dir)
    }
}

/// Decode `--video` into ordered still images when the checkpoint has no
/// native video path (issue #1322).
///
/// `Ok(None)` for a family that consumes the clip itself, and for a request
/// with no `--video` at all, so the native paths in
/// `server::local_media::prepare_local_vlm_embeddings` keep seeing their video list. A
/// checkpoint with no vision tower also returns `Ok(None)`: there is nowhere to
/// send frames, and the refusal it already produces names that.
///
/// Each clip is decoded at `target_fps`, evenly subsampled to `max_frames`
/// (first and last always kept), PNG-encoded, and written into one private
/// per-run directory (see [`CliVideoFrames`]). Server-side the equivalent
/// rewrite happens in `server::chat_request::expand_video_parts_to_frames`.
pub(crate) fn expand_cli_videos_to_frames(
    model_path: &Path,
    video_paths: &[std::path::PathBuf],
    target_fps: f64,
    max_frames: usize,
    target_nframes: Option<usize>,
    min_frames: Option<usize>,
) -> Result<Option<CliVideoFrames>> {
    if video_paths.is_empty() {
        return Ok(None);
    }
    let Ok(model_type) = mlxcel::models::get_model_type(model_path) else {
        return Ok(None);
    };
    if mlxcel::models::model_type_has_native_video(model_type)
        || !mlxcel::models::model_type_is_vision_capable(model_type)
        || matches!(model_type, mlxcel::models::ModelType::MuseGlimmerVLM)
    {
        return Ok(None);
    }
    ensure!(
        mlxcel::video::ffmpeg_available(),
        "--video requires `ffmpeg` on PATH. Install ffmpeg (e.g. `brew install ffmpeg` on macOS \
         or `apt install ffmpeg` on Linux) and retry."
    );

    let max_frames = max_frames.max(mlxcel::video::MIN_FALLBACK_MAX_FRAMES);
    let mut expansion = CliVideoFrames::create()?;
    for path in video_paths {
        // The bounded decode the server front uses: reading the clip at
        // `target_fps` alone would hold up to `FPS_MAX_FRAMES` full-resolution
        // frames to keep `max_frames` of them. Sharing the helper also keeps
        // the two fronts choosing the same frames out of the same clip.
        let source = mlxcel::video::VideoSource::from_path(path.clone());
        let (frames, sampled) = mlxcel::video::load_video_source_frames_fallback(
            &source,
            target_fps,
            max_frames,
            target_nframes,
            min_frames,
            mlxcel::video::DecodeControl::UNBOUNDED,
        )
        .map_err(|err| anyhow!("Failed to load video {}: {err}", path.display()))?;
        let kept = mlxcel::video::subsample_evenly(frames, max_frames);
        let encoded = mlxcel::video::frames_to_png(&kept)
            .map_err(|err| anyhow!("Failed to encode frames of {}: {err}", path.display()))?;
        mlxcel::cli_status!(
            "model_type={:?} has no native video path; sending {} of {} sampled frames from {} \
             as ordered images",
            model_type,
            encoded.len(),
            sampled,
            path.display()
        );
        expansion.push_clip(&encoded)?;
    }

    Ok(Some(expansion))
}

fn tokenize_prompt(
    tokenizer: &mlxcel::tokenizer::MlxcelTokenizer,
    prompt: &str,
) -> Result<Vec<i32>> {
    // If the prompt already starts with the BOS token string (e.g. from a chat
    // template that embeds <bos>), skip add_special_tokens to avoid double-BOS.
    // Matches mlx-lm generate.py behaviour; the rule lives on the tokenizer so
    // the server paths tokenize identically.
    let prompt_token_ids = tokenizer
        .encode_prompt(prompt)
        .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;
    Ok(prompt_token_ids.iter().map(|&x| x as i32).collect())
}

/// Resolve the parsed `LangBiasConfig` into a concrete [`TokenBiasMap`] for
/// the loaded tokenizer, or return an empty map when no language bias is
/// active.
///
/// The empty-map path is the **baseline bit-exact** contract
/// Axis B: no disk I/O, no vocab scan, no sampling-path changes.
///
/// # Errors
/// Returns an error when the tokenizer is not HuggingFace-compatible but the
/// user explicitly requested language bias. SentencePiece/Tiktoken tokenizers
/// are not supported by the lang_analyzer vocabulary scanner in Phase 1.
fn resolve_cli_token_bias(
    lang_bias_config: Option<&LangBiasConfig>,
    tokenizer: &mlxcel::tokenizer::MlxcelTokenizer,
    model_path: &Path,
) -> Result<TokenBiasMap> {
    let Some(cfg) = lang_bias_config else {
        return Ok(TokenBiasMap::default());
    };
    // Empty bias set is also a no-op: `resolve_token_bias` short-circuits,
    // but we short-circuit earlier here too to avoid any tokenizer I/O.
    if cfg.bias_set.ordered.is_empty() {
        return Ok(TokenBiasMap::default());
    }

    let hf = tokenizer.hf_tokenizer().ok_or_else(|| {
        anyhow::anyhow!(
            "--lang-bias requires a HuggingFace tokenizer.json; this model uses \
             a SentencePiece/Tiktoken tokenizer which is not supported by the \
             Axis B Phase 1 language analyzer"
        )
    })?;

    let json_path = model_path.join("tokenizer.json");
    let json_bytes = std::fs::read(&json_path).map_err(|e| {
        anyhow::anyhow!(
            "--lang-bias: failed to read tokenizer.json at {:?} for vocab-hash \
             cache key: {e}",
            json_path
        )
    })?;

    cfg.resolve_token_bias(hf, &json_bytes)
        .map_err(|e| anyhow::anyhow!("--lang-bias: resolve failed: {e}"))
}

#[derive(Debug, Clone, Copy, Default)]
struct CliSamplingFlagState {
    temperature: bool,
    top_p: bool,
    top_k: bool,
    repetition_penalty: bool,
}

fn current_cli_sampling_flags() -> CliSamplingFlagState {
    CliSamplingFlagState {
        temperature: mlxcel::server::long_cli_flag_was_set("temp") || short_cli_flag_was_set('t'),
        top_p: mlxcel::server::long_cli_flag_was_set("top-p"),
        top_k: mlxcel::server::long_cli_flag_was_set("top-k"),
        repetition_penalty: mlxcel::server::long_cli_flag_was_set("repetition-penalty"),
    }
}

fn short_cli_flag_was_set(name: char) -> bool {
    super::cli_server::short_numeric_flag_in(
        std::env::args_os().map(|arg| arg.to_string_lossy().into_owned()),
        name,
    )
}

fn resolved_cli_sampling_params(
    args: &GenerateArgs,
    stop_token_ids: Vec<i32>,
    flags: CliSamplingFlagState,
) -> ResolvedSamplingParams {
    let generation_defaults = mlxcel::read_generation_config_defaults(&args.model.model);
    ResolvedSamplingParams {
        temperature: if flags.temperature {
            args.sampling.temp
        } else {
            generation_defaults
                .temperature
                .unwrap_or(args.sampling.temp)
        },
        top_k: if flags.top_k {
            args.sampling.top_k
        } else {
            generation_defaults.top_k.unwrap_or(args.sampling.top_k)
        },
        top_p: if flags.top_p {
            args.sampling.top_p
        } else {
            generation_defaults.top_p.unwrap_or(args.sampling.top_p)
        },
        min_p: args.sampling.min_p,
        seed: args.sampling.seed,
        repetition_penalty: if flags.repetition_penalty {
            args.sampling.repetition_penalty
        } else {
            generation_defaults
                .repetition_penalty
                .unwrap_or(args.sampling.repetition_penalty)
        },
        dry_multiplier: args.sampling.dry_multiplier,
        // b10621's CLI silently keeps the default when dry_base < 1.0
        // (#1436), and so does this path.
        dry_base: if args.sampling.dry_base < 1.0 {
            crate::DEFAULT_DRY_BASE
        } else {
            args.sampling.dry_base
        },
        dry_allowed_length: args.sampling.dry_allowed_length,
        // b10621 sentinels (#1436): -1 = full history (the CLI default,
        // preserving pre-#1436 CLI output), 0 = DRY disabled, N = window.
        dry_penalty_last_n: if args.sampling.dry_penalty_last_n < 0 {
            mlxcel_core::generate::DRY_FULL_HISTORY
        } else {
            args.sampling.dry_penalty_last_n as usize
        },
        // The CLI runs DRY with no sequence breakers. This is a deliberate scope
        // decision, not an oversight, and it differs in kind from the four
        // "feature off" defaults below it. Those four are genuinely off because
        // the CLI has no flag that could turn them on; this one is not, because
        // the CLI does expose `--dry-multiplier`, so DRY can be switched on and
        // then the empty vector is an unchangeable configuration rather than a
        // disabled feature. With no breakers the backward match never stops at a
        // newline or punctuation boundary, so `match_len` keeps growing and the
        // penalty is stronger than the same nominal settings produce on the
        // server, whose `--dry-sequence-breaker` has no CLI equivalent.
        dry_sequence_breakers: Vec::new(),
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        // XTC is not yet exposed as a CLI flag; the CLI generation path
        // keeps it disabled.
        xtc_probability: 0.0,
        xtc_threshold: 0.1,
        top_n_sigma: args.sampling.top_n_sigma,
        typical_p: args.sampling.typical_p,
        p_less: args.sampling.p_less,
        penalty_last_n: args.sampling.repeat_last_n,
        stop_token_ids,
        mirostat: 0,
        mirostat_tau: 5.0,
        mirostat_eta: 0.1,
        dynatemp_range: 0.0,
        dynatemp_exponent: 1.0,
        adaptive_target: -1.0,
        adaptive_decay: 0.9,
        min_keep: 0,
    }
}

fn build_cli_sampling_config(args: &GenerateArgs, stop_token_ids: Vec<i32>) -> SamplingConfig {
    build_sampling_config(resolved_cli_sampling_params(
        args,
        stop_token_ids,
        current_cli_sampling_flags(),
    ))
}

#[allow(dead_code)]
fn build_cli_sampling_config_with_flags(
    args: &GenerateArgs,
    stop_token_ids: Vec<i32>,
    flags: CliSamplingFlagState,
) -> SamplingConfig {
    build_sampling_config(resolved_cli_sampling_params(args, stop_token_ids, flags))
}

/// Echo the prompt before the reply streams in.
///
/// With a chat template the reply is a new assistant turn, so the echoed prompt
/// ends with a newline and the reply starts on its own line. Without one (raw
/// completion, `--no-chat-template`, or a checkpoint without a template) the
/// reply continues the prompt text, so no newline is added and the prompt and
/// completion read as one passage. Returns the echo.
pub(super) fn print_generation_preamble(
    user_prompt: &str,
    reply_is_new_turn: bool,
) -> Result<String> {
    let echo = generation_preamble_echo(user_prompt, reply_is_new_turn);
    mlxcel::cli_status!("Generating...");
    print!("{echo}");
    io::stdout().flush()?;
    Ok(echo)
}

fn generation_preamble_echo(user_prompt: &str, reply_is_new_turn: bool) -> String {
    if reply_is_new_turn && !user_prompt.ends_with('\n') {
        format!("{user_prompt}\n")
    } else {
        user_prompt.to_string()
    }
}

fn generated_suffix<'a>(full_text: &'a str, prompt_text: &str) -> &'a str {
    full_text.strip_prefix(prompt_text).unwrap_or(full_text)
}

pub(super) fn decode_generated_text(
    tokenizer: &mlxcel::tokenizer::MlxcelTokenizer,
    prompt_tokens: &[i32],
    generated_tokens: &[i32],
) -> String {
    let all_tokens: Vec<u32> = prompt_tokens
        .iter()
        .map(|&x| x as u32)
        .chain(generated_tokens.iter().map(|&x| x as u32))
        .collect();
    let full_text = tokenizer.decode(&all_tokens, false).unwrap_or_default();
    let prompt_decoded = tokenizer
        .decode(
            &prompt_tokens.iter().map(|&x| x as u32).collect::<Vec<_>>(),
            false,
        )
        .unwrap_or_default();

    generated_suffix(&full_text, &prompt_decoded).to_string()
}

/// Split the reasoning channel out of a one-shot generation before display.
///
/// Reasoning-capable checkpoints (Gemma 4's `<|channel>thought` / `<channel|>`
/// pair, Qwen-style `<think>` / `</think>`) emit their chain-of-thought inline
/// with the answer, and `decode_generated_text` renders with special tokens so
/// those raw markers reach the terminal (issue #884). Route the whole decoded
/// reply through the server's `StreamFilter` (`mlxcel::reasoning_display`,
/// issue #2173) so the channel
/// is suppressed by default (only the final answer prints, no raw markers) and
/// surfaced dimmed when `--show-reasoning` is set. A non-thinking model has no
/// markers, so the filter is an inert passthrough and the returned string is
/// byte-identical to `generated_text`. When the rendered prompt primed an open
/// thinking marker the filter starts inside the channel so the primed reasoning
/// is suppressed too.
fn filter_reasoning_for_display(
    model_path: &Path,
    tokenizer: &mlxcel::tokenizer::MlxcelTokenizer,
    prompt: &str,
    generated_text: &str,
    show_reasoning: bool,
) -> String {
    let markers = mlxcel::server::chat_front::thinking_markers_for_model(model_path, tokenizer);
    // When the rendered prompt primed an open thinking marker (`<think>\n` for
    // Qwen-style, `<|channel>thought\n` for a thinking-on Gemma-4 channel) the
    // generated text starts already inside the channel with no open marker, so
    // start the filter in the reasoning state to keep the primed thought body
    // and its raw close marker off the terminal.
    let primed = mlxcel::reasoning_display::prompt_primed_open_thinking(&markers, prompt);
    render_reply_for_display(
        generated_text,
        primed,
        show_reasoning,
        io::stdout().is_terminal(),
    )
}

/// Render a complete decoded reply for the terminal. Muse envelopes keep their
/// own renderer (it puts a newline between shown reasoning and content); every
/// other reply, Harmony included, goes through the shared `StreamFilter`.
fn render_reply_for_display(
    generated_text: &str,
    primed: bool,
    show_reasoning: bool,
    dim: bool,
) -> String {
    mlxcel::server::tool_calls::render_muse_channels_for_display(
        generated_text,
        show_reasoning,
        dim,
    )
    .unwrap_or_else(|| {
        mlxcel::reasoning_display::render_full(generated_text, primed, show_reasoning, dim)
    })
}

/// Print the generation and its timing line.
///
/// `reasoning_only` comes from [`mlxcel::reasoning_display::is_reasoning_only`]:
/// the model generated normally but every token landed in the suppressed
/// reasoning channel, so `generated_text` is empty here. Saying so is the whole
/// point of the flag. A silent blank has twice been read as a broken model or a
/// broken patch, once while it was the safety half of an A/B measurement.
fn print_generation_result(
    generated_text: &str,
    stats: &GenerationStats,
    profile: bool,
    reasoning_only: bool,
) -> Result<()> {
    print!("{}", generated_text);
    io::stdout().flush()?;

    println!();
    println!();

    if reasoning_only {
        mlxcel::cli_status!(
            "[All {} generated tokens went to the reasoning channel; the content channel is empty. Re-run with --show-reasoning to see them.]",
            stats.generated_tokens
        );
    }

    if profile {
        mlxcel::cli_status!("[Profile Results]");
        stats.print();
    } else {
        let total_time_sec = stats.decode_time_ms / 1000.0;
        mlxcel::cli_status!(
            "[Generated {} tokens in {:.2}s = {:.2} tok/s]",
            stats.generated_tokens,
            total_time_sec,
            stats.decode_tok_per_sec
        );
    }
    if let Some(line) = mlxcel::models::qwen4_exp::ple_stats::ple_stats_line() {
        mlxcel::cli_status!("{line}");
    }
    if let Some(line) = mlxcel::models::qwen4_exp::stream::expert_stream_stats_line() {
        mlxcel::cli_status!("{line}");
    }

    Ok(())
}

/// The raw-completion client `mlxcel generate` decodes on (ADR 0007, #2176):
/// an `Engine` over the borrowed model, one sequence, the request's KV mode and
/// token bias. The one chunk policy (`MLXCEL_PREFILL_CHUNK`) sizes its prefill
/// pieces, as it does for the server.
fn raw_completion_client<M: LanguageModel>(
    model: &M,
    kv_cache_mode: KVCacheMode,
    token_bias: TokenBiasMap,
) -> DirectEngine<&M> {
    DirectEngine::with_default_chunk(model)
        .with_kv_cache_mode(kv_cache_mode)
        .with_token_bias(token_bias)
}

/// One raw completion on the engine, timed the way `--profile` reports it.
fn run_raw_completion<M: LanguageModel>(
    client: &mut DirectEngine<&M>,
    request: &DirectRequest<'_>,
) -> Result<(Vec<i32>, GenerationStats)> {
    let run = client
        .generate(request, |_| true)
        .map_err(|err| anyhow!("generation failed: {err}"))?;
    Ok((run.tokens, run.stats))
}

/// The plain (non-`--profile`) path: a one-token warmup so the reported rate
/// does not pay for kernel compilation, then the completion timed as a whole,
/// prefill included, which is what the `[Generated N tokens ...]` line has
/// always reported.
fn run_raw_completion_warm<M: LanguageModel>(
    client: &mut DirectEngine<&M>,
    request: &DirectRequest<'_>,
) -> Result<(Vec<i32>, GenerationStats)> {
    let warmup = DirectRequest {
        max_tokens: 1,
        ..*request
    };
    client
        .generate(&warmup, |_| true)
        .map_err(|err| anyhow!("warmup generation failed: {err}"))?;

    let capture_path = std::env::var("MLXCEL_METAL_CAPTURE_PATH").ok();
    if let Some(ref path) = capture_path {
        // Requires the mlxcel binary to be launched with
        // `MTL_CAPTURE_ENABLED=1`; otherwise Metal drops the capture.
        // Warmup above already primed MLX compile caches so the capture
        // covers steady-state decode work only.
        mlxcel_core::metal_start_capture(path);
    }

    let start_time = Instant::now();
    let run = client.generate(request, |_| true);
    let total_time = start_time.elapsed();

    if capture_path.is_some() {
        mlxcel_core::metal_stop_capture();
    }

    let run = run.map_err(|err| anyhow!("generation failed: {err}"))?;
    let generated_len = run.tokens.len();
    Ok((
        run.tokens,
        generation_stats_from_duration(request.prompt_tokens.len(), generated_len, total_time),
    ))
}

fn generate_standard<M: LanguageModel>(
    model: &M,
    prompt_tokens: &[i32],
    max_tokens: usize,
    sampling_config: &SamplingConfig,
    profile: bool,
    kv_cache_mode: KVCacheMode,
    token_bias: TokenBiasMap,
) -> Result<(Vec<i32>, GenerationStats)> {
    let mut client =
        raw_completion_client(model, kv_cache_mode, token_bias).with_ttft_report(profile);
    let request = DirectRequest::text(prompt_tokens, max_tokens, sampling_config);
    if profile {
        run_raw_completion(&mut client, &request)
    } else {
        run_raw_completion_warm(&mut client, &request)
    }
}

fn generate_with_embeddings<M: LanguageModel>(
    model: &M,
    prompt_tokens: &[i32],
    embeddings: &InputEmbeddings,
    max_tokens: usize,
    sampling_config: &SamplingConfig,
    profile: bool,
    kv_cache_mode: KVCacheMode,
    token_bias: TokenBiasMap,
) -> Result<(Vec<i32>, GenerationStats)> {
    let mut client =
        raw_completion_client(model, kv_cache_mode, token_bias).with_ttft_report(profile);
    let (input_embeds, mask_ref) = prepared_embedding_refs(embeddings)?;
    let request = DirectRequest {
        prompt_tokens,
        embeddings: Some(input_embeds),
        mask: mask_ref,
        max_tokens,
        sampling: sampling_config,
    };
    if profile {
        return run_raw_completion(&mut client, &request);
    }
    // The embedding path never warmed up: the vision tower's single-use state
    // would not survive a second prefill, and the reported rate covers the
    // whole call, prefill included, as before.
    let start_time = Instant::now();
    let (tokens, _) = run_raw_completion(&mut client, &request)?;
    let total_time = start_time.elapsed();
    let generated_len = tokens.len();
    Ok((
        tokens,
        generation_stats_from_duration(prompt_tokens.len(), generated_len, total_time),
    ))
}

/// Whether the OpenXLA backend runs this model without a KV cache. Only
/// `mamba2` qualifies today (attention-free, state threaded instead); a hybrid
/// would need its own check. Always false off the XLA backend.
#[cfg(feature = "xla-backend")]
fn xla_model_has_no_kv_cache(model_dir: &Path) -> bool {
    select_backend().name() == "xla"
        && std::fs::read_to_string(model_dir.join("config.json"))
            .ok()
            .and_then(|s| mlxcel_xla::parse_hf_config_json(&s).ok())
            .is_some_and(|v| {
                v.get("model_type").and_then(serde_json::Value::as_str) == Some("mamba2")
            })
}

#[cfg(not(feature = "xla-backend"))]
fn xla_model_has_no_kv_cache(_model_dir: &Path) -> bool {
    false
}

/// Read `num_hidden_layers` from a model directory's `config.json` (0 if absent
/// or unparsable). The OpenXLA session stores it as metadata; the bundled graph
/// fixes the architecture, so a best-effort value is sufficient. The parse
/// accepts HF's bare `Infinity` (a Mamba2 `time_step_limit`), and the count
/// needs no attention-head fields, so an attention-free model reads its layer
/// count like any other (issue #3339).
#[cfg(feature = "xla-backend")]
fn xla_num_layers(model_dir: &Path) -> usize {
    std::fs::read_to_string(model_dir.join("config.json"))
        .ok()
        .and_then(|s| mlxcel_xla::parse_hf_config_json(&s).ok())
        .and_then(|v| {
            v.get("num_hidden_layers")
                .and_then(serde_json::Value::as_u64)
                .or_else(|| {
                    v.get("text_config")
                        .and_then(|text| text.get("num_hidden_layers"))
                        .and_then(serde_json::Value::as_u64)
                })
        })
        .map_or(0, |n| n as usize)
}

#[cfg(any(feature = "xla-backend", test))]
fn validate_xla_output_audio(output_audio: Option<&Path>) -> Result<()> {
    ensure!(
        output_audio.is_none(),
        "--output-audio is not supported by the OpenXLA backend"
    );
    Ok(())
}

#[cfg(any(feature = "xla-backend", test))]
fn validate_xla_cli_image_cardinality(declared: usize, decoded: usize) -> Result<()> {
    ensure!(
        declared == decoded,
        "OpenXLA image decode cardinality mismatch: {declared} image path(s) provided, \
         {decoded} decoded; refusing partial image execution"
    );
    Ok(())
}

#[cfg(feature = "xla-backend")]
fn decode_xla_cli_images(paths: &[std::path::PathBuf]) -> Result<Vec<image::DynamicImage>> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let limits = mlxcel::current_image_input_limits();
    ensure!(
        paths.len() <= limits.max_images_per_request,
        "OpenXLA image request contains {} image(s), exceeding the configured maximum of {}",
        paths.len(),
        limits.max_images_per_request
    );
    let read_limit = limits
        .max_payload_bytes
        .checked_add(1)
        .ok_or_else(|| anyhow!("Configured image payload limit overflowed"))?;
    let mut payloads = Vec::with_capacity(paths.len());
    for path in paths {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .map_err(|error| anyhow!("Failed to open image {path:?}: {error}"))?
            .take(read_limit as u64)
            .read_to_end(&mut bytes)
            .map_err(|error| anyhow!("Failed to read image {path:?}: {error}"))?;
        ensure!(
            bytes.len() <= limits.max_payload_bytes,
            "Image payload {path:?} is {} bytes, exceeding the configured maximum of {}",
            bytes.len(),
            limits.max_payload_bytes
        );
        payloads.push(bytes);
    }
    let images = mlxcel::decode_image_payloads_with_limits(&payloads, limits)?;
    validate_xla_cli_image_cardinality(paths.len(), images.len())?;
    Ok(images)
}

/// Self-contained generation for the OpenXLA backend (issue #449 Phase 3).
///
/// The OpenXLA engine drives generation from its own session and has no MLX
/// `LoadedModel`, so this path skips `load_model` (which the XLA backend rejects)
/// and the generic model-threaded loop: it creates the session straight from the
/// model directory and runs the session's own greedy loop. Image requests use
/// the same decoded-image security limits and owned `PreparedPrefill` contract
/// as serving. Gemma3n audio uses the same bounded host front-end and split
/// IREE prepared-prefill contract as serving; mixed image+audio remains
/// fail-closed until a joint runtime is qualified.
/// The budget an OpenXLA session should size its static shape against.
///
/// The unlimited `-n` default resolves to the whole checkpoint window, which no
/// static graph can compile; [`mlxcel_xla::DEFAULT_XLA_GENERATION_BUDGET`]
/// bounds it. An explicit `-n N` sizes with `N` (issue #2855).
#[cfg(feature = "xla-backend")]
fn xla_sizing_budget(max_tokens: usize, budget_was_unlimited: bool) -> usize {
    if budget_was_unlimited && max_tokens > mlxcel_xla::DEFAULT_XLA_GENERATION_BUDGET {
        mlxcel_xla::DEFAULT_XLA_GENERATION_BUDGET
    } else {
        max_tokens
    }
}

/// One `MLXCEL_PRINT_TOKEN_IDS` line: `[<label> (<count>): <id> <id> ...]`.
fn token_ids_line(label: &str, ids: &[i32]) -> String {
    format!(
        "[{label} ({}): {}]",
        ids.len(),
        ids.iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(" ")
    )
}

/// `MLXCEL_PRINT_TOKEN_IDS`: dump the prompt and generated ids to stderr so two
/// runs (classic versus `--draft-model`, fused MoE on versus off, one OpenXLA
/// weight path versus another) can be compared on ids rather than on decoded
/// text, which can round-trip two different id sequences to the same string.
///
/// Used by: the MLX tail of `run_generate` and its OpenXLA branch, which
/// returns before that tail, and the Nemotron-Labs-Diffusion block-diffusion
/// driver (`generate_nld.rs`), which also returns before it.
pub(super) fn print_token_ids_if_requested(prompt_tokens: &[i32], generated_tokens: &[i32]) {
    if std::env::var_os("MLXCEL_PRINT_TOKEN_IDS").is_some() {
        eprintln!("{}", token_ids_line("prompt ids", prompt_tokens));
        eprintln!("{}", token_ids_line("token ids", generated_tokens));
    }
}

#[cfg(feature = "xla-backend")]
#[allow(clippy::too_many_arguments)]
fn generate_xla(
    model_path: &Path,
    num_layers: usize,
    prompt: &str,
    prompt_tokens: &[i32],
    tokenizer: &mlxcel::tokenizer::MlxcelTokenizer,
    image_paths: &[std::path::PathBuf],
    audio_path: Option<&Path>,
    has_video: bool,
    max_tokens: usize,
    sizing_budget: usize,
    kv_cache_mode: KVCacheMode,
    token_bias: TokenBiasMap,
) -> Result<(Vec<i32>, GenerationStats)> {
    ensure!(
        !has_video,
        "the OpenXLA backend does not support video input yet"
    );
    // Media is prepared before the shape is compiled, so the shape and the
    // admission check use the prompt the preprocessor actually produced rather
    // than a per-family worst case (issue #3361). The serve worker routes on
    // the same length. Its time still counts toward the run.
    let preparation_start = Instant::now();
    let images = decode_xla_cli_images(image_paths)?;
    let mut media = super::generate_xla_media::prepare_xla_cli_media(
        model_path,
        prompt,
        prompt_tokens,
        tokenizer,
        &images,
        audio_path,
    )?;
    // The vision weight load and compile used to sit in untimed session
    // creation, so keep them out of the reported preparation time.
    let preparation_time = preparation_start
        .elapsed()
        .saturating_sub(media.untimed_load());
    let effective_prompt_len = media.effective_prompt_len(prompt_tokens.len());
    let required_positions = mlxcel::xla_request_positions(effective_prompt_len, sizing_budget);
    let mut session = match media.take_preprocessor() {
        Some(preprocessor) => mlxcel::backend::xla::create_prepared_xla_session(
            model_path,
            num_layers,
            required_positions,
            Some(preprocessor),
        )?,
        None => select_backend().create_session_for_request(
            model_path,
            num_layers,
            kv_cache_mode,
            token_bias,
            Some(required_positions),
        )?,
    };
    let start_time = Instant::now();
    // The plain text path reports its two phases from the session's own
    // windows. Every other XLA path keeps the whole-run accounting, which
    // folds prefill into decode, so this stays optional.
    let mut xla_timing: Option<mlxcel_xla::GreedyTiming> = None;
    let tokens = match &mut session {
        mlxcel::Session::Xla(s) => {
            let capacity = s.context_capacity();
            let requested_budget = max_tokens;
            // The shape is static, so an unlimited (or over-wide) budget has to
            // be clamped to the room it leaves after the expanded prompt. The
            // work the request asks for is unchanged: generation still stops at
            // EOS.
            let admitted = requested_budget.min(capacity.saturating_sub(effective_prompt_len));
            if std::env::var_os(mlxcel_xla::CONTEXT_CAPACITY_ENV).is_none() {
                mlxcel::cli_status!(
                    "OpenXLA context capacity: {capacity} for {effective_prompt_len} prompt + up to \
                     {admitted} generated tokens (request-sized; MLXCEL_XLA_CONTEXT_CAPACITY pins \
                     one shape)"
                );
            }
            let max_tokens = admitted;
            if max_tokens == 0 {
                anyhow::bail!(
                    "{}",
                    mlxcel_xla::ContextCapacityError {
                        effective_prompt_len,
                        max_new_tokens: requested_budget,
                        context_capacity: capacity,
                    }
                );
            }
            let eos = s.eos_token_ids().to_vec();
            match &media {
                #[cfg(feature = "xla-iree")]
                super::generate_xla_media::XlaCliMedia::Phi4mm(prepared) => s
                    .generate_prepared_greedy(prepared, max_tokens, &eos)
                    .map_err(|error| anyhow!("OpenXLA Phi4MM media generation failed: {error}"))?,
                super::generate_xla_media::XlaCliMedia::Gemma3nAudio => {
                    let audio_path = audio_path
                        .ok_or_else(|| anyhow!("OpenXLA audio request lost its audio path"))?;
                    super::generate_xla_media::generate_xla_gemma3n_audio(
                        s,
                        model_path,
                        prompt_tokens,
                        tokenizer,
                        audio_path,
                        max_tokens,
                        &eos,
                    )?
                }
                super::generate_xla_media::XlaCliMedia::Text => {
                    let (tokens, timing) = s
                        .generate_streaming_greedy_timed(prompt_tokens, max_tokens, &eos, |_| true)
                        .map_err(|e| anyhow!("OpenXLA generation failed: {e}"))?;
                    xla_timing = Some(timing);
                    tokens
                }
                super::generate_xla_media::XlaCliMedia::Image { request, .. } => {
                    ensure!(
                        s.supports_images(),
                        "the loaded OpenXLA model/runtime bundle does not support image input"
                    );
                    s.generate_prepared_image_greedy(request, max_tokens)
                        .map_err(|error| anyhow!("OpenXLA image generation failed: {error}"))?
                }
            }
        }
        // `select_backend()` returned the XLA backend, so its `create_session`
        // yields an XLA session; any other variant would be a wiring bug.
        _ => anyhow::bail!("the OpenXLA backend did not produce an XLA session"),
    };
    let total_time = start_time.elapsed() + preparation_time;
    let generated_len = tokens.len();
    if let Some(timing) = xla_timing {
        // The OpenXLA session's decode window already contains the first
        // generated token (it comes out of `decode_step` on the last prompt
        // token), so all generated tokens belong to the decode numerator. Its
        // prefill window seeds the prompt prefix, one token short of the
        // prompt.
        let prefill_tokens = prompt_tokens.len().saturating_sub(1);
        return Ok((
            tokens,
            GenerationStats {
                prompt_tokens: prompt_tokens.len(),
                generated_tokens: generated_len,
                prefill_time_ms: timing.prefill_ms,
                decode_time_ms: timing.decode_ms,
                prefill_tok_per_sec: if timing.prefill_ms > 0.0 {
                    prefill_tokens as f64 / (timing.prefill_ms / 1000.0)
                } else {
                    0.0
                },
                decode_tok_per_sec: mlxcel_core::generate::decode_tok_per_sec(
                    generated_len,
                    timing.decode_ms,
                ),
            },
        ));
    }
    Ok((
        tokens,
        generation_stats_from_duration(prompt_tokens.len(), generated_len, total_time),
    ))
}

// Takes a concrete `&LoadedModel` (rather than a generic `M: LanguageModel`)
// so the `--draft-kind mtp` branch can match the target's family and select the
// matching per-target `MtpTarget` adapter (issue #166). Every inner call
// (`generate_standard`, `generate_with_embeddings`)
// stays generic over `LanguageModel`; `LoadedModel` implements that trait, so
// the monomorphized code for the non-MTP paths is identical to the prior generic
// form. The sole caller already passes `&LoadedModel`.
pub(super) fn run_generation_mode(
    model: &mlxcel::LoadedModel,
    args: &GenerateArgs,
    prompt_tokens: &[i32],
    max_tokens: usize,
    sampling_config: &SamplingConfig,
    vlm_embeddings: Option<&InputEmbeddings>,
    kv_cache_mode: KVCacheMode,
    language_bias: TokenBiasMap,
) -> Result<(Vec<i32>, GenerationStats)> {
    model.validate_generation_length(prompt_tokens.len(), max_tokens)?;
    let max_tokens = match model.position_limit() {
        Some(limit) if max_tokens > limit - prompt_tokens.len() => {
            let room = limit - prompt_tokens.len();
            mlxcel::cli_status!(
                "Max tokens: {max_tokens} -> {room} (this model runs at most {limit} tokens)"
            );
            room
        }
        _ => max_tokens,
    };
    // The request's effective token bias, composed once by the rule the server
    // uses too (#2169, `compose_token_bias`): `mlxcel generate` has no
    // per-request `logit_bias`, so the `--lang-bias` map applies, and the
    // model's reserved multimodal placeholder tokens (issue #350: audio /
    // image / video span markers) are forced to -inf on top so they can never
    // leak into generated text. Composed here, before any generator is built,
    // so it reaches every sub-path below (speculative, VLM-embedding, and
    // standard). An empty map for a non-multimodal model without
    // `--lang-bias`.
    let token_bias = compose_token_bias(
        TokenBiasMap::new(),
        &language_bias,
        &model.output_suppressed_token_ids(),
    );

    let output = if args.prompt_lookup.prompt_lookup {
        run_prompt_lookup(
            model,
            args,
            prompt_tokens,
            sampling_config,
            vlm_embeddings.is_some(),
            kv_cache_mode,
            token_bias,
        )?
    } else if let Some(ref draft_model_path) = args.model.draft_model {
        // Resolve the DrafterKind from the explicit `--draft-kind` flag or the
        // drafter's `config.json::model_type`, then pick the round loop. A
        // drafter with no offline round loop on this target stops here, before
        // the block-size peek and before any drafter load.
        let explicit_kind = args
            .speculative
            .parse_kind()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let resolved_kind = resolve_drafter_kind(draft_model_path, explicit_kind)
            .map_err(|e| anyhow::anyhow!("--draft-kind / drafter config: {e}"))?;
        let route = resolve_offline_draft_route(
            draft_model_path,
            explicit_kind,
            resolved_kind,
            super::generate_dflash::offline_dflash_target_supported(model),
        )?;
        let resolved_kind = match route {
            OfflineDraftRoute::FullModel => DrafterKind::FullModel,
            OfflineDraftRoute::Mtp | OfflineDraftRoute::Dflash => resolved_kind,
        };
        // Keyed on the TARGET checkpoint's quantization as well as the
        // drafter, because the verify block runs through the target's
        // quantized projections; see `mlxcel::cli::draft_block_policy`
        // (issue #1797). `args.model.model` is already a local directory here:
        // `run_generate_once` rewrites it through
        // `resolve_model_source_with_override` before any generation runs, so
        // a `owner/name` repo id never reaches the peek. Logged here because
        // the offline path has no worker-startup summary line of its own.
        let resolved_block_size = resolve_draft_block_size_for_target(
            args.speculative.draft_block_size,
            resolved_kind,
            draft_model_path,
            &args.model.model,
        );
        tracing::info!(
            "speculative draft block size: {}",
            resolved_block_size.describe()
        );
        let block_size = resolved_block_size.width;

        match route {
            // issue #166 / #1165: the kind-specific `MtpGenerator` round loop,
            // reusing the per-target `MtpTarget` adapters the server burst path
            // uses (`src/models/gemma4_mtp_target.rs`,
            // `src/models/qwen3_5_mtp_target.rs`).
            OfflineDraftRoute::Mtp => {
                if vlm_embeddings.is_some() {
                    return Err(anyhow!(
                        "--draft-kind mtp does not support multimodal (image / audio / \
                         video) input in the offline `mlxcel generate` path; rerun with \
                         a text-only prompt, or omit --draft-model for multimodal \
                         generation"
                    ));
                }
                return run_offline_mtp(
                    model,
                    draft_model_path,
                    prompt_tokens,
                    max_tokens,
                    sampling_config,
                    block_size as usize,
                    kv_cache_mode,
                    token_bias,
                );
            }
            // issue #1351: a DFlash drafter paired with a target that has an
            // offline DFlash arm (Laguna, Inkling 2), explicit or auto-detected
            // alike.
            // The multimodal refusal is per target there: Inkling 2 (#3374)
            // prefills an image prompt from its merged embeddings.
            OfflineDraftRoute::Dflash => {
                return super::generate_dflash::run_offline_dflash(
                    model,
                    draft_model_path,
                    prompt_tokens,
                    max_tokens,
                    sampling_config,
                    block_size as usize,
                    token_bias,
                    vlm_embeddings,
                );
            }
            // #2757: an ordinary full model drafting on the engine's
            // token-only round loop, the loop `--prompt-lookup` runs.
            OfflineDraftRoute::FullModel => run_offline_full_model(
                model,
                draft_model_path,
                args,
                prompt_tokens,
                sampling_config,
                vlm_embeddings.is_some(),
                block_size as usize,
                kv_cache_mode,
                token_bias,
            )?,
        }
    } else if let Some(embeddings) = vlm_embeddings {
        generate_with_embeddings(
            model,
            prompt_tokens,
            embeddings,
            max_tokens,
            sampling_config,
            args.generation.profile,
            kv_cache_mode,
            token_bias,
        )?
    } else {
        generate_standard(
            model,
            prompt_tokens,
            max_tokens,
            sampling_config,
            args.generation.profile,
            kv_cache_mode,
            token_bias,
        )?
    };

    Ok(output)
}

/// Refuse a `--prompt-lookup` run that cannot start, before the checkpoint is
/// resolved or loaded: an invalid lookup configuration, or multimodal input,
/// whose embeddings the generator cannot take. A no-op without the flag.
pub(super) fn validate_prompt_lookup_args(args: &GenerateArgs) -> Result<()> {
    if !args.prompt_lookup.prompt_lookup {
        return Ok(());
    }
    args.prompt_lookup
        .config()
        .validate()
        .map_err(|err| anyhow!("--prompt-lookup: {err}"))?;
    ensure!(
        args.generation.image.is_empty()
            && args.generation.audio.is_none()
            && args.generation.video.is_empty(),
        "--prompt-lookup supports text-only prompts; drop --image/--audio/--video"
    );
    Ok(())
}

/// Refuse an out-of-range `--draft-block-size` for a full-model drafter before
/// any checkpoint is loaded (#4426). Every other drafter kind, and a drafter
/// whose kind cannot be told yet, is left to the later checks.
pub(super) fn validate_full_model_block_size(args: &GenerateArgs) -> Result<()> {
    let (Some(path), Some(width)) = (&args.model.draft_model, args.speculative.draft_block_size)
    else {
        return Ok(());
    };
    let Ok(explicit) = args.speculative.parse_kind() else {
        return Ok(());
    };
    let full_model = explicit == Some(DrafterKind::FullModel)
        || resolve_drafter_kind(path, explicit).is_ok_and(|kind| {
            kind == DrafterKind::FullModel || auto_detected_full_model_dir(path, explicit, kind)
        });
    if full_model && let Some(problem) = full_model_block_size_problem(width as usize) {
        anyhow::bail!(problem);
    }
    Ok(())
}

/// Offline prompt-lookup speculative decoding (`--prompt-lookup`), on the
/// engine's token-only speculative loop with the prompt-lookup drafter.
///
/// Refuses the model families whose state cannot be rewound after a rejected
/// block, and multimodal prompts, whose embeddings the loop does not take.
/// Runs one short warmup generation first, as `generate_standard` does, so the
/// timed run does not pay for kernel compilation, then one forward at every
/// verify width so the widths the warmup's own proposals missed are compiled
/// too.
///
/// The returned stats time the whole call, prefill included, exactly as
/// `generate_standard` does, so the printed tok/s compares like for like.
fn run_prompt_lookup(
    model: &mlxcel::LoadedModel,
    args: &GenerateArgs,
    prompt_tokens: &[i32],
    sampling_config: &SamplingConfig,
    has_multimodal_input: bool,
    kv_cache_mode: KVCacheMode,
    token_bias: TokenBiasMap,
) -> Result<(Vec<i32>, GenerationStats)> {
    ensure!(
        !has_multimodal_input,
        "--prompt-lookup supports text-only prompts; drop --image/--audio/--video"
    );
    if let Some(reason) = mlxcel::prompt_lookup_unsupported_reason(model) {
        anyhow::bail!("--prompt-lookup cannot run on this model: {reason}");
    }
    let config = args.prompt_lookup.config();
    config
        .validate()
        .map_err(|err| anyhow!("--prompt-lookup: {err}"))?;
    // Qwen4-Exp rewinds its own state, so its verify block must be exact.
    if let Some(width) = token_only_declined_width(model, config.max_draft) {
        anyhow::bail!(token_only_refusal(
            "--prompt-lookup",
            "--prompt-lookup-max-draft",
            width
        ));
    }

    // The engine's token-only speculative loop driving the prompt-lookup
    // drafter (#2176): the same client plain `generate` runs, with the
    // request's KV mode and token bias.
    let mut client = raw_completion_client(model, kv_cache_mode, token_bias);
    let mut drafter = mlxcel::PromptLookupDrafter::new(config);
    let warmup_tokens = args.generation.max_tokens.min(16);
    let warmup = DirectRequest::text(prompt_tokens, warmup_tokens, sampling_config);
    client
        .generate_with_drafter(&warmup, &mut drafter, config.max_draft, |_| true)
        .map_err(|err| anyhow!("--prompt-lookup warmup failed: {err}"))?;
    // The warmup generation compiles only the verify widths its own proposals
    // used; a reply with nothing to copy uses none, and the timed run would
    // then pay each width's first-use cost mid-decode.
    client
        .warm_up_verify_widths(prompt_tokens, config.max_draft)
        .map_err(|err| anyhow!("--prompt-lookup verify-width warmup failed: {err}"))?;
    let request = DirectRequest::text(prompt_tokens, args.generation.max_tokens, sampling_config);
    let start_time = Instant::now();
    let run = client
        .generate_with_drafter(&request, &mut drafter, config.max_draft, |_| true)
        .map_err(|err| anyhow!("--prompt-lookup generation failed: {err}"))?;
    let total_time = start_time.elapsed();
    let tokens = run.run.tokens;
    // Diagnostics go to stderr on their own line: stdout still holds the
    // echoed prompt without a trailing newline, and the reply follows it.
    eprintln!();
    eprintln!("{}", drafter.stats().summary_line(tokens.len()));
    // `--profile` prints the prefill / decode split the loop measured, as
    // the plain path does; otherwise the one-line rate covers the whole
    // call, prefill included, like `generate_standard`.
    let stats = if args.generation.profile {
        run.run.stats
    } else {
        generation_stats_from_duration(prompt_tokens.len(), tokens.len(), total_time)
    };
    Ok((tokens, stats))
}

/// Routing gate for the offline MTP speculative path (issue #166).
///
/// Routes on the RESOLVED kind, explicit or auto-detected (#1165 acceptance: a
/// `qwen3_5_mtp` drafter auto-resolves to MTP with no `--draft-kind`). Extracted
/// as a pure function so the loop-construction decision is unit-testable
/// without loading a model.
fn should_route_offline_mtp(resolved_kind: DrafterKind) -> bool {
    resolved_kind == DrafterKind::Mtp
}

/// The offline round loop a `--draft-model` run takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OfflineDraftRoute {
    Mtp,
    Dflash,
    /// An ordinary full model on the engine's token-only round loop (#2757).
    FullModel,
}

/// Pick the offline round loop for `--draft-model`, or refuse the pair.
///
/// The DFlash arm keys on [`mlxcel_core::drafter::dflash::is_dflash_drafter_dir`],
/// a **structural** probe of the drafter's `config.json`, as well as on the
/// resolved kind: `DEFAULT_DRAFTER_KIND` is `Dflash`, so an ordinary full model
/// also resolves to `Dflash` and only the probe tells the two apart
/// ([`auto_detected_full_model_dir`], the rule `mlxcel-server` applies too).
/// An explicit `--draft-kind full-model` is honored on any readable model
/// directory that is not a DFlash drafter.
///
/// This reads only the drafter's `config.json`, so a refused pair fails before
/// any drafter load.
fn resolve_offline_draft_route(
    draft_model_path: &Path,
    explicit_kind: Option<DrafterKind>,
    resolved_kind: DrafterKind,
    target_has_dflash_arm: bool,
) -> Result<OfflineDraftRoute> {
    if should_route_offline_mtp(resolved_kind) {
        return Ok(OfflineDraftRoute::Mtp);
    }
    let is_dflash_dir = mlxcel_core::drafter::dflash::is_dflash_drafter_dir(draft_model_path);
    if resolved_kind == DrafterKind::Dflash && is_dflash_dir && target_has_dflash_arm {
        return Ok(OfflineDraftRoute::Dflash);
    }
    if auto_detected_full_model_dir(draft_model_path, explicit_kind, resolved_kind) {
        return Ok(OfflineDraftRoute::FullModel);
    }
    let path = draft_model_path.display();
    let alternatives = "Use a drafter this target has a round loop for with --draft-kind mtp or \
                        --draft-kind dflash, an ordinary smaller checkpoint that shares the \
                        target's tokenizer with --draft-kind full-model, or --prompt-lookup for \
                        speculation without a drafter checkpoint";
    if is_dflash_dir && resolved_kind == DrafterKind::FullModel {
        return Err(anyhow!(
            "--draft-kind full-model: {path} is a DFlash-family drafter checkpoint, not an \
             ordinary full model. {alternatives}."
        ));
    }
    if is_dflash_dir {
        // These checkpoints borrow embed_tokens and lm_head from the target when
        // they bind, and `mlxcel-server` drives the round loop for more targets.
        return Err(anyhow!(
            "--draft-model {path} is a DFlash-family drafter and this target has no offline \
             DFlash round loop. {alternatives}, or run `mlxcel-server` with the same -m target \
             and --draft-model {path}."
        ));
    }
    // No loader runs after this refusal, so an unreadable config must be reported here.
    if let Some(problem) = drafter_config_problem(draft_model_path) {
        return Err(anyhow!("--draft-model {path}: {problem}. {alternatives}."));
    }
    if resolved_kind == DrafterKind::FullModel {
        return Ok(OfflineDraftRoute::FullModel);
    }
    Err(anyhow!(
        "--draft-model {path} is not a DFlash drafter, so --draft-kind {resolved_kind} does not \
         apply to it. {alternatives}."
    ))
}

/// The loaded drafter of an offline full-model run and the block size the
/// checks passed, which is the one the round loop runs.
struct OfflineFullModelDrafter {
    model: mlxcel::LoadedModel,
    block_size: usize,
}

/// The drafter of an offline full-model run, loaded after every check that
/// needs only the target and the two configs: a block size outside the
/// limit, a target whose state cannot be
/// rewound, a drafter vocabulary the target cannot index, and a target whose
/// exactness gate declines a `block_size + 1` wide verify block (#4426).
fn load_offline_full_model_drafter<M>(
    target: &M,
    draft_model_path: &Path,
    target_model_path: &Path,
    block_size: usize,
) -> Result<OfflineFullModelDrafter>
where
    M: mlxcel::LanguageModel + TokenOnlyExactness,
{
    if let Some(problem) = full_model_block_size_problem(block_size) {
        anyhow::bail!(problem);
    }
    if let Some(reason) = mlxcel::prompt_lookup_unsupported_reason(target) {
        anyhow::bail!("--draft-model cannot draft for this target: {reason}");
    }
    if let Some(problem) = full_model_vocab_problem(draft_model_path, target_model_path) {
        anyhow::bail!("--draft-model {}: {problem}", draft_model_path.display());
    }

    if let Some(width) = token_only_declined_width(target, block_size) {
        anyhow::bail!(token_only_refusal(
            "--draft-kind full-model",
            "--draft-block-size",
            width
        ));
    }

    // Both lines go to stderr: stdout holds the echoed prompt without a
    // trailing newline at this point, and the reply follows it.
    eprintln!("Loading full-model drafter from {draft_model_path:?}...");
    let before = mlxcel_core::memory::snapshot().active_bytes;
    let load_start = Instant::now();
    let (draft_model, _draft_tokenizer) = select_backend()
        .load_model(draft_model_path)
        .map_err(|err| anyhow!("--draft-model {}: {err}", draft_model_path.display()))?;
    let after = mlxcel_core::memory::snapshot().active_bytes;
    eprintln!(
        "Drafter loaded in {:.2}s (+{:.2} GB resident)",
        load_start.elapsed().as_secs_f64(),
        after.saturating_sub(before) as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(OfflineFullModelDrafter {
        model: draft_model,
        block_size,
    })
}

/// Offline speculative decoding with an ordinary full model as the drafter
/// (#2757), on the engine's token-only loop with [`FullModelDrafter`]: the
/// loop `--prompt-lookup` runs, with the drafter's own KV caches rolled back
/// alongside the target's. Refuses multimodal prompts and, through
/// [`load_offline_full_model_drafter`], an unusable pairing before the drafter
/// loads; the drafter itself is refused after the load when its state cannot
/// be rewound (the same rule, #2495). Warms up
/// as `run_prompt_lookup` does. The returned stats time the whole call,
/// prefill included, as `generate_standard` does.
#[allow(clippy::too_many_arguments)]
fn run_offline_full_model(
    model: &mlxcel::LoadedModel,
    draft_model_path: &Path,
    args: &GenerateArgs,
    prompt_tokens: &[i32],
    sampling_config: &SamplingConfig,
    has_multimodal_input: bool,
    block_size: usize,
    kv_cache_mode: KVCacheMode,
    token_bias: TokenBiasMap,
) -> Result<(Vec<i32>, GenerationStats)> {
    ensure!(
        !has_multimodal_input,
        "--draft-kind full-model supports text-only prompts; drop --image/--audio/--video"
    );
    let OfflineFullModelDrafter {
        model: draft_model,
        block_size,
    } = load_offline_full_model_drafter(model, draft_model_path, &args.model.model, block_size)?;
    let mut state = DraftModelState::new(&draft_model)
        .map_err(|err| anyhow!("--draft-model {}: {err}", draft_model_path.display()))?
        .with_input_vocab(checkpoint_vocab_size(draft_model_path));
    let mut drafter = FullModelDrafter::new(&draft_model, &mut state);

    let mut client = raw_completion_client(model, kv_cache_mode, token_bias);
    let warmup_tokens = args.generation.max_tokens.min(16);
    let warmup = DirectRequest::text(prompt_tokens, warmup_tokens, sampling_config);
    client
        .generate_with_drafter(&warmup, &mut drafter, block_size, |_| true)
        .map_err(|err| anyhow!("--draft-model warmup failed: {err}"))?;
    // A reply the drafter gets right at every round uses one verify width;
    // the timed run would then pay each other width's first-use cost
    // mid-decode.
    client
        .warm_up_verify_widths(prompt_tokens, block_size)
        .map_err(|err| anyhow!("--draft-model verify-width warmup failed: {err}"))?;
    let request = DirectRequest::text(prompt_tokens, args.generation.max_tokens, sampling_config);
    let start_time = Instant::now();
    let run = client
        .generate_with_drafter(&request, &mut drafter, block_size, |_| true)
        .map_err(|err| anyhow!("--draft-model generation failed: {err}"))?;
    let total_time = start_time.elapsed();
    let tokens = run.run.tokens;
    // Diagnostics go to stderr on their own line, as `--prompt-lookup` does.
    eprintln!();
    eprintln!("{}", drafter.stats().summary_line(tokens.len()));
    let stats = if args.generation.profile {
        run.run.stats
    } else {
        generation_stats_from_duration(prompt_tokens.len(), tokens.len(), total_time)
    };
    Ok((tokens, stats))
}

/// Drive a constructed [`mlxcel_core::speculative::mtp::target::MtpTarget`]
/// adapter through the [`mlxcel_core::speculative::mtp::MtpGenerator`] round
/// loop and return the emitted tokens plus timing stats.
///
/// Mirrors the server burst driver
/// (`src/server/batch/speculative_burst.rs::drive_mtp_generator`) minus the
/// drafter-recovery / adaptive-policy bookkeeping the offline single-shot path
/// does not need. The cooperative-cancel flag is always clear offline (there is
/// no client to disconnect mid-generation) and logprob capture is disabled (the
/// CLI prints decoded text, not per-token logprobs).
fn drive_offline_mtp<T>(
    adapter: T,
    drafter: Box<dyn mlxcel_core::drafter::Drafter>,
    prompt_tokens: &[i32],
    max_tokens: usize,
    sampling: &SamplingConfig,
    token_history: &[i32],
    block_size: usize,
) -> (Vec<i32>, GenerationStats)
where
    T: mlxcel_core::speculative::mtp::target::MtpTarget,
{
    use std::sync::atomic::AtomicBool;

    use mlxcel_core::sampling::LogprobsConfig;
    use mlxcel_core::speculative::mtp::MtpGenerator;

    let logprobs = LogprobsConfig::default();
    let cancel = AtomicBool::new(false);
    let mut generator = MtpGenerator::new(adapter, drafter, block_size);
    let (tokens, _logprobs, stats) = generator
        .generate(
            prompt_tokens,
            max_tokens,
            sampling,
            token_history,
            &cancel,
            &logprobs,
        )
        .expect("the offline flag is never set");
    // The CLI installs no tracing subscriber, so the acceptance facts an A/B
    // needs (rounds, proposed and accepted draft tokens, the realized tokens
    // per round including the bonus) are printed here.
    if let Some(acceptance) = generator.last_acceptance() {
        mlxcel::cli_status!("{}", mtp_acceptance_line(&acceptance));
    }
    (tokens, stats)
}

/// One-line acceptance summary of an offline MTP run.
///
/// `mean accepted length` is the realized tokens per speculative round
/// (accepted draft tokens plus the bonus), so a value above 1.0 means the
/// drafter contributed; `rate` is accepted / proposed.
fn mtp_acceptance_line(a: &mlxcel_core::speculative::mtp::MtpAcceptanceSummary) -> String {
    let per_round = if a.rounds == 0 {
        0.0
    } else {
        (a.accepted_draft_tokens + a.rounds) as f64 / a.rounds as f64
    };
    format!(
        "[MTP acceptance: rounds={} proposed={} accepted={} mean accepted length={per_round:.3} \
         rate={:.3} block={}..{} probe_rounds={}]",
        a.rounds,
        a.proposed_tokens,
        a.accepted_draft_tokens,
        a.acceptance_rate(),
        a.effective_block_min,
        a.effective_block_max,
        a.probe_rounds,
    )
}

/// Construct and drive the MTP speculative round loop for the offline
/// `mlxcel generate` path (issue #166).
///
/// Reuses the exact per-target adapters the server burst path selects
/// (`src/models/gemma4_mtp_target.rs`) and the same `MtpGenerator` round-loop
/// driver, so the offline path is byte-identical to the server's speculative
/// output at temperature 0 and identical to the non-speculative offline path
/// for the same target / prompt / `-n` (the MTP greedy-parity invariant: the
/// loop accepts exactly the tokens the target would have produced greedily).
///
/// The drafter is loaded through [`load_drafter`] (an MTP assistant is a
/// `Drafter`, not a full `LoadedModel`), compatibility-checked, then bound to
/// the SAME concrete target the adapter wraps BEFORE the generator runs.
/// [`MtpGenerator::generate`] does not bind internally, so the bind here is
/// load-bearing: without it the first `draft_block` returns
/// `DrafterError::BindNotCalled` and the loop emits only the seed bonus.
///
/// A target that is not MTP-capable returns a clear error instead of silently
/// falling back, matching the issue's contract.
/// Decline message for a Gemma 4 target whose exactness probe failed even
/// with the `qmv_wide` retry (issue #1188). Mirrors the Qwen 3.5 message.
fn gemma4_mtp_declined(block_size: usize) -> anyhow::Error {
    anyhow!(
        "Gemma 4 MTP speculative decoding declined: at --draft-block-size \
         {block_size} this GPU's multi-token verify block is not byte-identical \
         to the single-token decode chain, so temperature-0 output would \
         silently differ from `mlxcel generate` without --draft-model. Try a \
         smaller --draft-block-size, or set MLXCEL_MTP_ALLOW_INEXACT=1 to \
         engage anyway and forfeit the byte-identity contract."
    )
}

/// Decline an empty prompt before any drafter IO. Every MTP target adapter
/// prefills the whole prompt and samples the first bonus token from the last
/// position's logits, so a prompt with no tokens has no position to read
/// (the qwen4_exp prefill would hit its "a prefill has at least one piece"
/// expectation, #2880). Classic decode never reaches this path.
fn ensure_mtp_prompt_not_empty(prompt_tokens: &[i32]) -> Result<()> {
    if prompt_tokens.is_empty() {
        return Err(anyhow!(
            "--draft-model (MTP speculative decoding) needs a non-empty prompt: \
             the first token is sampled from the last prompt position, and an \
             empty prompt has none. Pass a non-empty -p/--prompt, or omit \
             --draft-model to run classic decode."
        ));
    }
    Ok(())
}

fn run_offline_mtp(
    model: &mlxcel::LoadedModel,
    draft_model_path: &Path,
    prompt_tokens: &[i32],
    max_tokens: usize,
    sampling_config: &SamplingConfig,
    block_size: usize,
    kv_cache_mode: KVCacheMode,
    token_bias: TokenBiasMap,
) -> Result<(Vec<i32>, GenerationStats)> {
    use mlxcel::LoadedModel;
    use mlxcel::models::gemma4_mtp_target::{
        Gemma4MtpTargetAdapter, Gemma4UnifiedMtpTargetAdapter, Gemma4VLMtpTargetAdapter,
    };

    if block_size < 2 {
        return Err(anyhow!(
            "--draft-kind mtp with block_size={block_size} produces no draft \
             proposals (need >= 2); pass --draft-block-size with a value >= 2"
        ));
    }
    ensure_mtp_prompt_not_empty(prompt_tokens)?;

    // Qwen 3.5 exactness gate: the same single call the server's
    // `mtp_capable_target` makes, so the two paths cannot drift on the
    // condition they check (before this, the offline path checked only
    // Metal availability and skipped the gated-delta geometry entirely).
    // Beyond those static checks it measures, on this checkpoint at this
    // block width, whether the multi-token verify block is byte-identical
    // to the single-token chain; that depends on which MLX kernel each
    // quantized projection dispatches to at `M = K` versus `M = 1` and
    // cannot be predicted from the checkpoint (see
    // `models::speculative_exactness`). Runs before any drafter IO and
    // fails closed. The Metal guard keeps the non-Metal case on the
    // dedicated error arm below, which names the real reason.
    if let LoadedModel::Qwen35(qwen)
    | LoadedModel::Qwen35Moe(qwen)
    | LoadedModel::Qwen35VLM(mlxcel::vision::Qwen35VLModel {
        text_model: qwen, ..
    })
    | LoadedModel::Qwen35MoeVLM(mlxcel::vision::Qwen35VLModel {
        text_model: qwen, ..
    }) = model
        && mlxcel_core::metal_is_available()
        && !qwen.mtp_exactness_allows(block_size)
    {
        return Err(anyhow!(
            "Qwen 3.5 MTP speculative decoding declined: at --draft-block-size \
             {block_size} this GPU's multi-token verify block is not byte-identical \
             to the single-token decode chain, so temperature-0 output would \
             silently differ from `mlxcel generate` without --draft-model. Try a \
             smaller --draft-block-size, or set MLXCEL_MTP_ALLOW_INEXACT=1 to \
             engage anyway and forfeit the byte-identity contract."
        ));
    }

    // Qwen3.8-Flash-Next (`qwen4_exp`, #2880): the same single call the
    // server's `mtp_capable_target` makes. The measured block-vs-chain probe
    // decides on every backend (#4228).
    if let LoadedModel::Qwen4ExpVLM(vlm) = model
        && !vlm.text_model.mtp_exactness_allows(block_size)
    {
        return Err(anyhow!(
            "Qwen4-Exp MTP speculative decoding declined: at --draft-block-size \
             {block_size} this GPU's multi-token verify block is not byte-identical \
             to the single-token decode chain, so temperature-0 output would \
             silently differ from `mlxcel generate` without --draft-model. Try a \
             smaller --draft-block-size, or set MLXCEL_MTP_ALLOW_INEXACT=1 to \
             engage anyway and forfeit the byte-identity contract."
        ));
    }
    // A Qwen4-Exp target whose verify block is known to cost more than the
    // tokens it adds (issue #4336): offline MTP still drafts, as asked, but
    // says that classic decode is faster here. The server declines the same
    // pairing.
    if let LoadedModel::Qwen4ExpVLM(vlm) = model
        && let Some(warning) =
            mlxcel::models::qwen4_exp::mtp_slower_than_decode_warning(&vlm.text_model)
    {
        mlxcel::cli_notice!("{warning}");
    }

    // Gemma 4 exactness gate: same call as the server's `mtp_capable_target`,
    // for the same reason as the Qwen block above. These arms used to admit
    // MTP unconditionally, which on Apple GPU generation 15+ advertised a
    // temperature-0 byte-identity the default kernel selection does not
    // provide (issue #1188). The gate's own retry drops `qmv_wide` when that
    // restores exactness, so on those hosts this typically engages MTP at the
    // exact-kernel cost rather than declining outright.
    if let LoadedModel::Gemma4(wrapper) = model
        && !wrapper.mtp_exactness_allows(block_size)
    {
        return Err(gemma4_mtp_declined(block_size));
    }
    if let LoadedModel::Gemma4VLM(vlm) = model
        && !vlm.text_model.mtp_exactness_allows(block_size)
    {
        return Err(gemma4_mtp_declined(block_size));
    }
    if let LoadedModel::Gemma4Unified(unified) = model
        && !unified.text_model.mtp_exactness_allows(block_size)
    {
        return Err(gemma4_mtp_declined(block_size));
    }
    // GLM-4.7-Flash exactness gate (#1326): the same single call the server's
    // `mtp_capable_target` makes. There is no static kernel prerequisite for
    // this family, so the measured block-vs-chain probe is the whole condition.
    if let LoadedModel::Glm4MoeLite(glm) = model
        && !glm.mtp_exactness_allows(block_size)
    {
        return Err(anyhow!(
            "GLM-4.7-Flash MTP speculative decoding declined: at --draft-block-size \
             {block_size} this GPU's multi-token verify block is not byte-identical \
             to the single-token decode chain, so temperature-0 output would \
             silently differ from `mlxcel generate` without --draft-model. Try a \
             smaller --draft-block-size, or set MLXCEL_MTP_ALLOW_INEXACT=1 to \
             engage anyway and forfeit the byte-identity contract."
        ));
    }

    // Nemotron-H exactness gate (#3260): the same single call the server's
    // `mtp_capable_target` makes. The verify forward is the single-token
    // decode chain, so the probe is expected to pass on every backend; a
    // divergence still declines.
    let nemotron_text = match model {
        LoadedModel::NemotronH(nemotron) => Some(nemotron),
        LoadedModel::NemotronHNanoOmniVLM(vlm) => Some(&vlm.text_model),
        _ => None,
    };
    if let Some(nemotron) = nemotron_text
        && !nemotron.mtp_exactness_allows(block_size)
    {
        return Err(anyhow!(
            "Nemotron-H MTP speculative decoding declined: at --draft-block-size \
             {block_size} the verify block is not byte-identical to the single-token \
             decode chain, so temperature-0 output would silently differ from \
             `mlxcel generate` without --draft-model. Set MLXCEL_MTP_ALLOW_INEXACT=1 to \
             engage anyway and forfeit the byte-identity contract."
        ));
    }

    // Inkling exactness gate (#1549): the same single call the server's
    // `mtp_capable_target` makes. No static kernel prerequisite; the measured
    // block-vs-chain probe is the whole condition. Before #3409 it declined
    // on an M3 Ultra even after the `qmv_wide` retry; with the row-invariant
    // verify block it passes on the bf16 0.6B checkpoint there.
    let inkling_text = match model {
        LoadedModel::Inkling(inkling) => Some(inkling),
        LoadedModel::InklingVLM(vlm) => Some(&vlm.text),
        _ => None,
    };
    if let Some(inkling) = inkling_text
        && !inkling.mtp_exactness_allows(block_size)
    {
        return Err(anyhow!(
            "Inkling MTP speculative decoding declined: at --draft-block-size \
             {block_size} this GPU's multi-token verify block is not byte-identical \
             to the single-token decode chain, so temperature-0 output would \
             silently differ from `mlxcel generate` without --draft-model. Try a \
             smaller --draft-block-size, or set MLXCEL_MTP_ALLOW_INEXACT=1 to \
             engage anyway and forfeit the byte-identity contract."
        ));
    }

    // Mellum (#3263): the same single call the server's `mtp_capable_target`
    // makes. The verify replays decode steps, so only the rollback's FP16
    // rotating-storage requirement can decline.
    if let LoadedModel::Mellum(mellum) = model {
        mlxcel::models::mellum_mtp_drafter::check_mellum_mtp_allowed(mellum, block_size)
            .map_err(|reason| anyhow!(reason))?;
    }

    // Resolve the concrete target reference the drafter binds to, and reject any
    // non-MTP-capable target. Mirrors the server burst dispatch
    // (`run_mtp_burst`): bind to the same concrete Gemma 4 model the adapter
    // wraps below. VLM / Unified wrappers expose their text backbone through the
    // `LanguageModel` impl, so the compat check / bind see the text hidden size
    // and vocab the assistant was trained against.
    let target_lm: &dyn LanguageModel = match model {
        LoadedModel::Gemma4(wrapper) => wrapper as &dyn LanguageModel,
        LoadedModel::Gemma4VLM(vlm) => vlm as &dyn LanguageModel,
        LoadedModel::Gemma4Unified(unified) => unified as &dyn LanguageModel,
        // Metal-only for the Qwen 3.5 family: the temperature-0 exactness
        // contract rests on the Metal chain-parity gated-delta kernel
        // (issue #1165); on other backends the verify block is not
        // bit-identical to classic decode, so fail closed with the reason.
        LoadedModel::Qwen35(_)
        | LoadedModel::Qwen35Moe(_)
        | LoadedModel::Qwen35VLM(_)
        | LoadedModel::Qwen35MoeVLM(_)
            if !mlxcel_core::metal_is_available() =>
        {
            return Err(anyhow!(
                "Qwen 3.5 MTP speculative decoding requires the Metal backend: its \
                 temperature-0 exactness guarantee rests on the Metal chain-parity \
                 gated-delta kernel, which has no CUDA/CPU port yet. Omit \
                 --draft-model to run classic decode."
            ));
        }
        LoadedModel::Qwen35(qwen) | LoadedModel::Qwen35Moe(qwen) => qwen as &dyn LanguageModel,
        LoadedModel::Qwen35VLM(vlm) | LoadedModel::Qwen35MoeVLM(vlm) => vlm as &dyn LanguageModel,
        // Qwen3.8-Flash-Next (#2880): every backend; the block-vs-chain probe
        // in `run_offline_mtp` gates it per block width (#4228).
        LoadedModel::Qwen4ExpVLM(vlm) => vlm as &dyn LanguageModel,
        LoadedModel::Inkling(inkling) => inkling as &dyn LanguageModel,
        LoadedModel::InklingVLM(vlm) => &vlm.text as &dyn LanguageModel,
        LoadedModel::Glm4MoeLite(glm) => glm as &dyn LanguageModel,
        LoadedModel::Mellum(mellum) => mellum as &dyn LanguageModel,
        // Nemotron-H (#3260): text model, or the Omni wrapper Nemotron 3.5
        // Super VL loads as.
        LoadedModel::NemotronH(nemotron) => nemotron as &dyn LanguageModel,
        LoadedModel::NemotronHNanoOmniVLM(vlm) => vlm as &dyn LanguageModel,
        _ => {
            return Err(anyhow!(
                "--draft-kind mtp is only supported for Gemma 4 (text, VLM, or \
                 Unified), Qwen 3.5 (text or VLM), Qwen3.8-Flash-Next (qwen4_exp), \
                 Inkling (text or VLM), GLM-4.7-Flash (glm4_moe_lite), Mellum, and Nemotron-H \
                 (text or Omni VLM) targets; the \
                 loaded target is not MTP-capable. Use --prompt-lookup for speculation \
                 without a drafter checkpoint, or omit --draft-model."
            ));
        }
    };

    mlxcel::cli_status!("Loading MTP drafter from {:?}...", draft_model_path);
    let (mut drafter, kind) = load_drafter(draft_model_path, Some(DrafterKind::Mtp))
        .map_err(|e| anyhow!("MTP drafter load failed: {e}"))?;
    if kind != DrafterKind::Mtp {
        return Err(anyhow!(
            "drafter at {draft_model_path:?} did not resolve to an MTP drafter \
             (got {kind})"
        ));
    }

    // Compatibility gate BEFORE binding (rejects a mismatched
    // backbone-hidden-size / vocab pairing), then bind.
    drafter
        .validate_target_compat(target_lm)
        .map_err(|e| anyhow!("MTP drafter incompatible with target: {e}"))?;
    drafter
        .bind(target_lm)
        .map_err(|e| anyhow!("MTP drafter bind failed: {e}"))?;
    mlxcel::cli_status!("MTP drafter loaded and bound (block_size = {block_size}).");

    // Inject the resolved token bias (CLI `--lang-bias` plus the model's
    // reserved multimodal placeholder suppression from issue #350) into the
    // sampling config so the adapter applies the SAME bias the non-speculative
    // engine client applies via `with_token_bias`. This is what keeps the
    // temp-0 output byte-identical to the non-speculative path: the adapter's
    // `prefill_and_seed` / `verify_forward` read `sampler.token_bias`.
    let mut sampling = sampling_config.clone();
    sampling.token_bias = token_bias;

    // History-dependent-penalty context for the first-bonus sample (mirrors the
    // server burst path and the classic decode path's first-token seed). Empty
    // when no repetition / frequency / presence / DRY penalty is configured.
    let token_history = initial_token_history(prompt_tokens, sampling.needs_token_history());

    // `--kv-cache-mode` reaches a model-owned cache slot only through
    // `LanguageModel::set_kv_cache_layer_modes`, and this path never builds a
    // `GenerationConfig`, so nothing else on it would carry the announced mode
    // to the slot the round loop actually runs on. The server injects the same
    // resolved table from `inject_model_owned_kv_cache_modes`. Scoped to
    // `glm4_moe_lite` (issue #1326): the other MTP families have the same gap
    // on this path, but correcting theirs changes what their offline runs
    // measure and belongs with a real-checkpoint validation of its own.
    if let LoadedModel::Glm4MoeLite(glm) = model {
        let modes = mlxcel_core::cache::turbo::resolve_layer_modes(
            kv_cache_mode,
            LanguageModel::num_layers(glm),
            mlxcel_core::cache::turbo::boundary_v_layers_from_env(),
        );
        LanguageModel::set_kv_cache_layer_modes(glm, modes);
    }

    // Select the per-target adapter exactly as the server does, then drive the
    // round loop. `seq_id = None` selects the wrapper's internal single-sequence
    // fallback slot, the documented offline / single-row CLI usage.
    let (mut tokens, mut stats) = match model {
        LoadedModel::Gemma4(wrapper) => drive_offline_mtp(
            Gemma4MtpTargetAdapter::fallback_with_block_size(wrapper, block_size),
            drafter,
            prompt_tokens,
            max_tokens,
            &sampling,
            &token_history,
            block_size,
        ),
        LoadedModel::Gemma4VLM(vlm) => drive_offline_mtp(
            Gemma4VLMtpTargetAdapter::fallback_with_block_size(vlm, block_size),
            drafter,
            prompt_tokens,
            max_tokens,
            &sampling,
            &token_history,
            block_size,
        ),
        LoadedModel::Gemma4Unified(unified) => drive_offline_mtp(
            Gemma4UnifiedMtpTargetAdapter::fallback_with_block_size(unified, block_size),
            drafter,
            prompt_tokens,
            max_tokens,
            &sampling,
            &token_history,
            block_size,
        ),
        // Qwen 3.5 family (#1165): `seq_id = None` selects the model's
        // internal fallback cache slot, the documented offline / single-row
        // CLI shape.
        LoadedModel::Qwen35(qwen) | LoadedModel::Qwen35Moe(qwen) => drive_offline_mtp(
            mlxcel::models::qwen3_5_mtp_target::Qwen35MtpTargetAdapter::fallback(qwen),
            drafter,
            prompt_tokens,
            max_tokens,
            &sampling,
            &token_history,
            block_size,
        ),
        LoadedModel::Qwen35VLM(vlm) | LoadedModel::Qwen35MoeVLM(vlm) => drive_offline_mtp(
            mlxcel::models::qwen3_5_mtp_target::Qwen35VLMtpTargetAdapter::fallback(vlm),
            drafter,
            prompt_tokens,
            max_tokens,
            &sampling,
            &token_history,
            block_size,
        ),
        // Qwen3.8-Flash-Next (#2880, #3327): the adapter runs on the text
        // backbone's internal fallback slot, the offline / single-row CLI shape.
        LoadedModel::Qwen4ExpVLM(vlm) => drive_offline_mtp(
            mlxcel::models::qwen4_exp_mtp_target::Qwen4ExpMtpTargetAdapter::fallback(
                &vlm.text_model,
            ),
            drafter,
            prompt_tokens,
            max_tokens,
            &sampling,
            &token_history,
            block_size,
        ),
        // Nemotron-H (#3260): the adapter runs on the text model's fallback
        // slot, the one classic CLI decode uses.
        LoadedModel::NemotronH(nemotron) => drive_offline_mtp(
            mlxcel::models::nemotron_h_mtp_target::NemotronHMtpTargetAdapter::fallback(nemotron),
            drafter,
            prompt_tokens,
            max_tokens,
            &sampling,
            &token_history,
            block_size,
        ),
        LoadedModel::NemotronHNanoOmniVLM(vlm) => drive_offline_mtp(
            mlxcel::models::nemotron_h_mtp_target::NemotronHMtpTargetAdapter::fallback_vl(vlm),
            drafter,
            prompt_tokens,
            max_tokens,
            &sampling,
            &token_history,
            block_size,
        ),
        LoadedModel::Inkling(inkling) => drive_offline_mtp(
            mlxcel::models::inkling_mtp_target::InklingMtpTargetAdapter::new(inkling, None),
            drafter,
            prompt_tokens,
            max_tokens,
            &sampling,
            &token_history,
            block_size,
        ),
        LoadedModel::InklingVLM(vlm) => drive_offline_mtp(
            mlxcel::models::inkling_mtp_target::InklingVLMtpTargetAdapter::new(vlm, None),
            drafter,
            prompt_tokens,
            max_tokens,
            &sampling,
            &token_history,
            block_size,
        ),
        // GLM-4.7-Flash (#1326): `seq_id = None` selects the model's internal
        // MTP fallback slot, the offline / single-row CLI shape.
        LoadedModel::Glm4MoeLite(glm) => drive_offline_mtp(
            mlxcel::models::glm4_moe_lite_mtp_target::Glm4MoeLiteMtpTargetAdapter::new(glm, None),
            drafter,
            prompt_tokens,
            max_tokens,
            &sampling,
            &token_history,
            block_size,
        ),
        // Mellum (#3263): the wrapper's fallback slot, the slot classic
        // `mlxcel generate` decodes on.
        LoadedModel::Mellum(mellum) => drive_offline_mtp(
            mlxcel::models::mellum_mtp_target::MellumMtpTargetAdapter::fallback(mellum),
            drafter,
            prompt_tokens,
            max_tokens,
            &sampling,
            &token_history,
            block_size,
        ),
        // Unreachable: the variant gate above already returned an error for any
        // non-MTP-capable target. Kept for match exhaustiveness.
        _ => unreachable!("non-MTP-capable target rejected by the variant gate above"),
    };

    // issue #166: strip the terminal EOS / stop token so the offline MTP output
    // is byte-identical to the non-speculative `mlxcel generate` path. The
    // `MtpGenerator` pushes a token onto its `emitted` vec and THEN checks EOS,
    // so its returned vector includes the terminal stop token. Both reference
    // paths exclude it: the engine's finish step never stores an EOS,
    // and the server burst `stream_burst_tokens` does the same. Without this,
    // `decode_generated_text` (which decodes with skip_special_tokens = false)
    // would render the leaked stop token (e.g. `<end_of_turn>`) and inflate the
    // printed generated-token count by one. Use the SAME merged EOS set the
    // generator used: the target's eos ids plus the sampling `stop_token_ids`.
    let eos_tokens = merged_eos_token_ids(target_lm.eos_token_ids(), &sampling.stop_token_ids);
    tokens = strip_trailing_eos(tokens, &eos_tokens);

    // Realign the stats with the stripped output so the printed
    // "[Generated N tokens ...]" line and tok/s match the non-speculative path,
    // which counts EOS-excluded tokens.
    stats.generated_tokens = tokens.len();
    // The first bonus came out of prefill, outside the decode window.
    stats.decode_tok_per_sec = mlxcel_core::generate::decode_tok_per_sec(
        tokens.len().saturating_sub(1),
        stats.decode_time_ms,
    );

    Ok((tokens, stats))
}

/// Truncate `tokens` at the first EOS / stop token so the returned vector
/// excludes the terminal stop token, matching the engine client's `generate` and the
/// server burst `stream_burst_tokens` (issue #166). The `MtpGenerator` never
/// emits tokens after an EOS, so truncating at the first occurrence is
/// equivalent to (and more robust than) dropping only a trailing one. An empty
/// `eos_tokens` set is a no-op.
pub(super) fn strip_trailing_eos(mut tokens: Vec<i32>, eos_tokens: &[i32]) -> Vec<i32> {
    if let Some(pos) = tokens.iter().position(|t| eos_tokens.contains(t)) {
        tokens.truncate(pos);
    }
    tokens
}

/// Parse the `--surgery <FILE>` YAML configuration when supplied and
/// install the resulting [`crate::surgery::SurgeryPipeline`] as the
/// process-wide active pipeline.
///
/// Returns early with a friendly `anyhow::Error` if the YAML cannot be
/// parsed, the file is missing, or any referenced donor checkpoint
/// (`source*` field) cannot be located. Surfacing these errors *before*
/// any model weights are touched mirrors the contract called out in
/// acceptance criterion (a).
///
/// When the flag is absent, this is a no-op: the active-pipeline slot
/// stays at `None` and the load path follows the bit-exact baseline.
///
/// Used by: `run_generate`
#[cfg(feature = "surgery")]
fn install_surgery_pipeline_from_cli(args: &GenerateArgs) -> Result<()> {
    let Some(ref path) = args.surgery else {
        return Ok(());
    };
    if !path.exists() {
        return Err(anyhow::anyhow!(
            "--surgery: config file does not exist: {}",
            path.display()
        ));
    }
    let pipeline = mlxcel::surgery::load_pipeline_from_file(path)
        .map_err(|e| anyhow::anyhow!("--surgery: {e}"))?;
    mlxcel::cli_status!(
        "Surgery: loaded {} operation(s) from {}",
        pipeline.len(),
        path.display()
    );
    mlxcel::surgery::set_active_pipeline(Some(std::sync::Arc::new(pipeline)));
    Ok(())
}

/// Build [`ChatOptions`] for the interactive REPL from the parsed generate
/// args. The REPL is a client of the in-process server (issue #2173), so the
/// sampling flags become that server's options through the same mapping
/// `mlxcel run` uses; the server-only sampling flags stay at their defaults
/// because `generate` does not expose them.
///
/// [`ChatOptions`]: crate::commands::ChatOptions
fn chat_options_from_args(args: &GenerateArgs) -> Result<crate::commands::ChatOptions> {
    let kv_cache_mode = super::cli_server::resolve_cli_kv_cache_mode(
        &args.generation.turbo,
        "the mlxcel generate chat REPL",
    )?;
    let mut server = super::cli_server::settings_from_flags(
        &args.sampling,
        mlxcel::cli::in_process_client::ServerSamplingOptions::default(),
        args.generation.max_tokens,
        kv_cache_mode,
        &super::cli_server::cli_flag_was_set,
    );
    server.adapter = args.model.adapter.clone();
    server.reasoning_effort = args.generation.reasoning_effort.clone();
    if let Some((draft_model, draft_kind)) = repl_drafter(args) {
        server.draft_model = Some(draft_model);
        server.draft_kind = draft_kind;
        server.draft_block_size = args.speculative.draft_block_size;
    }
    Ok(crate::commands::ChatOptions {
        model: args.model.model.clone(),
        models_dir: args.model.models_dir.clone(),
        revision: args.model.revision.clone(),
        server,
        no_chat_template: args.generation.no_chat_template,
        show_reasoning: args.generation.show_reasoning,
        images: args.generation.image.clone(),
        image_soft_tokens: args.generation.image_soft_tokens,
    })
}

/// The drafter the chat REPL hands to the in-process server, if any:
/// `--draft-model` as is, with `--draft-kind` when one was given, exactly as
/// `mlxcel run` passes them. Until #2757 the REPL took a drafter only under an
/// explicit `--draft-kind dflash|mtp`, because an ordinary full model had no
/// server round loop; the server now resolves every kind, auto-detected or
/// explicit, and refuses what it cannot serve at startup.
fn repl_drafter(args: &GenerateArgs) -> Option<(std::path::PathBuf, Option<String>)> {
    let draft_model = args.model.draft_model.clone()?;
    Some((draft_model, args.speculative.draft_kind.clone()))
}

/// Refuse `--audio` for a checkpoint that has no audio encoder (Inkling 2),
/// before its weights load.
///
/// Without this the run rendered the chat template, which raises its own
/// `Inkling 2 does not accept audio input`, and surfaced that as a template
/// error. The text is the one the server answers with
/// ([`mlxcel::server::INKLING2_AUDIO_REFUSAL`]), so both fronts agree.
/// `model_path` is a resolved local directory; a path whose type cannot be
/// read is left to the later load to report (issue #3376).
fn refuse_audio_without_encoder(model_path: &Path, has_audio: bool) -> Result<()> {
    if has_audio
        && matches!(
            mlxcel::models::get_model_type(model_path),
            Ok(mlxcel::models::ModelType::Inkling2VLM)
        )
    {
        anyhow::bail!("{}", mlxcel::server::INKLING2_AUDIO_REFUSAL);
    }
    Ok(())
}

pub(crate) fn run_generate(mut args: GenerateArgs) -> Result<()> {
    // Epic #92 / issue #96: no `-p/--prompt` means "interactive chat". Route to
    // the reusable REPL entry point before any one-shot-only setup. The REPL
    // initializes its own runtime, resolves `-m` (repo-id auto-download), loads
    // the model + tokenizer, and reuses the same chat-template / SamplingConfig
    // / streaming-generation path as the one-shot flow below. Advanced
    // parallelism / speculative / surgery flags are not applied in the
    // interactive scope (per #96: "scoped to the CLI run/generate path only").
    // Nemotron VoiceChat (issue #1374): `-p` is an optional system prompt
    // and the `--audio` timeline is the whole input, so a run without `-p`
    // is a one-shot run with no system prompt, not interactive chat.
    // `-m` may still be a repo id here, so resolve it (the REPL would resolve
    // it too) before asking whether it is a VoiceChat checkpoint, and refuse
    // a VoiceChat run without `--audio` before the REPL loads the weights.
    if args.generation.prompt.is_none() && args.generation.layout_detections.is_none() {
        let resolved = resolve_model_source_with_override(
            &args.model.model,
            args.model.models_dir.as_deref(),
            args.model.revision.as_deref(),
        )?;
        refuse_audio_without_encoder(&resolved, args.generation.audio.is_some())?;
        if super::generate_voicechat::is_voicechat_checkpoint(&resolved) {
            ensure!(
                args.generation.audio.is_some(),
                "Nemotron VoiceChat has no interactive chat surface; run a turn with: mlxcel \
                 generate -m <model> --audio question.wav --output-audio answer.wav \
                 [-p '<system prompt>']"
            );
            args.model.model = resolved;
            args.generation.prompt = Some(String::new());
        } else if super::generate_indic_ocr::is_indic_ocr_root(&resolved) {
            // The page pipeline needs no `-p`; every region's instruction comes
            // from its layout class, so an absent prompt is a one-shot run, not
            // the interactive REPL.
            args.model.model = resolved;
            args.generation.prompt = Some(String::new());
        }
    }
    if args.generation.prompt.is_none() {
        ensure!(
            args.generation.output_audio.is_none(),
            "--output-audio requires a one-shot -p/--prompt run (not interactive chat)"
        );
        // `--layout-detections` builds every region's prompt from its layout
        // class (issue #848), so it is the one one-shot mode with nothing for
        // `-p` to carry. Give it an empty prompt rather than dropping the run
        // into the interactive REPL, which would ignore the flag entirely.
        if args.generation.layout_detections.is_some() {
            args.generation.prompt = Some(String::new());
        } else {
            ensure!(
                !args.prompt_lookup.prompt_lookup,
                "--prompt-lookup requires a one-shot -p/--prompt run (not interactive chat)"
            );
            if args.generation.diffusion.diffusing {
                super::denoising_output::note_diffusing_ignored();
            }
            let opts = chat_options_from_args(&args)?;
            return crate::commands::run_chat(opts);
        }
    }

    let result = run_generate_once(args);
    // `MLXCEL_TRACE_MLA_STATS=1`: which MLA attention path each step took.
    mlxcel_core::mla::stats::report_if_requested();
    result
}

/// One-shot (`-p`-supplied) text generation: the historical `generate` flow.
/// Refuse a `--reasoning-effort` level that the checkpoint's
/// `reasoning_effort_steering` block does not accept, before the model loads.
/// A model without that block (its template decides) and an absent flag pass.
fn validate_cli_reasoning_effort(model_path: &Path, level: Option<&str>) -> Result<()> {
    let Some(level) = level else {
        return Ok(());
    };
    let steering =
        mlxcel::models::reasoning_effort_steering::ReasoningEffortSteering::from_model_dir(
            model_path,
        )
        .map_err(|err| anyhow!("--reasoning-effort: {err}"))?;
    if let Some(steering) = steering {
        steering
            .normalize_level(level)
            .map_err(|err| anyhow!("--reasoning-effort: {err}"))?;
    }
    Ok(())
}

fn run_generate_once(mut args: GenerateArgs) -> Result<()> {
    // Safe: the only caller (`run_generate`) guarantees `prompt` is `Some`.
    let user_prompt = args
        .generation
        .prompt
        .clone()
        .expect("run_generate_once requires a prompt");

    let runtime = initialize_runtime_checked()?;
    print_runtime_setup(&runtime);

    // Axis A weight-load surgery. Parse the
    // YAML and install the pipeline *before* any heavier validation
    // so a malformed / missing surgery config fails fast with a clear
    // error rather than being masked by an unrelated tensor-parallel
    // or pipeline-parallel diagnostic. When `--surgery` is absent this
    // is a no-op and the load path remains bit-exact identical to the
    // earlier baseline. This reads only the `--surgery` YAML path, never
    // the model directory, so it must stay ahead of the `-m` resolver below,
    // a malformed surgery config never triggers an auto-download.
    #[cfg(feature = "surgery")]
    install_surgery_pipeline_from_cli(&args)?;

    // Model-independent too, so a bad `--prompt-lookup` combination fails
    // before the resolver below can auto-download the checkpoint.
    validate_prompt_lookup_args(&args)?;
    validate_full_model_block_size(&args)?;

    // Native Windows is single-node only (#58). Refused before the model is
    // resolved, so a repo id is not downloaded only to be turned away.
    if args.tensor_parallel.tp_size > 1 {
        mlxcel::distributed::ensure_distributed_supported("--tp-size")?;
    }
    if cli_pipeline_requested(&args) {
        mlxcel::distributed::ensure_distributed_supported("--pp-size / --pp-layers")?;
    }

    // Resolve `-m` into a concrete model directory (epic #92, issue #94)
    // before any consumer reads it. An existing path is used verbatim
    // (byte-identical to the pre-#94 local-path behavior); an `owner/name`
    // HuggingFace repo-id is reused from the legacy CWD / HF cache / mlxcel
    // store, or auto-downloaded into the mlxcel store on a miss. Placed after
    // the (model-independent) surgery YAML validation but before the
    // tensor/pipeline-parallel validators and the quantization-advice,
    // tokenizer, memory-preflight, and model-load steps, all of which read
    // the model directory and therefore need the resolved path.
    args.model.model = resolve_model_source_with_override(
        &args.model.model,
        args.model.models_dir.as_deref(),
        args.model.revision.as_deref(),
    )?;
    // Before the drafter is resolved and before any tensor- or
    // pipeline-parallel setup reads the checkpoint (#3217).
    validate_looped_cli_unsupported_options(&args)?;
    // `--draft-model` takes the same path-or-repo-id shapes as `-m`, resolved
    // before the drafter kind is sniffed from its directory. `--revision`
    // belongs to the target and is not applied to it.
    if let Some(draft) = args.model.draft_model.take() {
        args.model.draft_model = Some(
            mlxcel::downloader::resolve_draft_model_source(
                &draft,
                mlxcel::downloader::ModelSourceOptions {
                    models_dir: args.model.models_dir.as_deref(),
                    ..Default::default()
                },
            )
            .with_context(|| format!("resolving --draft-model {}", draft.display()))?,
        );
    }

    // `--audio` for a family with no audio encoder is refused before anything
    // loads, with the message the server gives (issue #3376).
    refuse_audio_without_encoder(&args.model.model, args.generation.audio.is_some())?;

    // A level the model's steering block does not accept is refused here,
    // from `config.json`, rather than after the weights load (#3435).
    validate_cli_reasoning_effort(
        &args.model.model,
        args.generation.reasoning_effort.as_deref(),
    )?;

    super::denoising_output::note_without_denoising(&args.model.model, &args.generation.diffusion);

    // Nemotron VoiceChat (issue #1374) is a full-duplex speech model with
    // its own timeline loop: `-p` is its system prompt and the output length
    // follows the `--audio` input, so none of the text-generation setup below
    // applies. Route it before any of that runs.
    if super::generate_voicechat::is_voicechat_checkpoint(&args.model.model) {
        return super::generate_voicechat::run_voicechat_generation(&args);
    }
    // IndicOCR is a two-stage page pipeline whose root config is not a loadable
    // VLM. Route it before any text-generation setup, including the layout
    // validation below (the pipeline parses `--layout-detections` itself).
    if super::generate_indic_ocr::is_indic_ocr_root(&args.model.model) {
        return super::generate_indic_ocr::run_indic_ocr_pipeline(&args);
    }

    validate_tensor_parallel_args(&args)?;
    validate_pipeline_parallel_args(&args)?;
    super::generate_nld::validate_generation_mode(&args)?;
    let requested_kv_cache_mode = resolve_kv_cache_mode(
        args.generation.turbo.cache_type_k.as_deref(),
        args.generation.turbo.cache_type_v.as_deref(),
        args.generation.turbo.kv_cache_mode.as_deref(),
    )
    .and_then(|mode| mlxcel::cli::kv_fp8::reject_fp8_without_pool(mode, "mlxcel generate"))
    .map_err(|e| anyhow::anyhow!("{}", e))?;
    mlxcel::cli::turbo_args::log_kv_cache_mode_precedence_notice(
        args.generation.turbo.cache_type_k.as_deref(),
        args.generation.turbo.cache_type_v.as_deref(),
        args.generation.turbo.kv_cache_mode.as_deref(),
    );
    // issue #1350: substitute the mode this model can actually run before
    // anything reads it. `-m` was resolved to a local directory just above, so
    // the model_type lookup is a plain file read. Everything downstream (the
    // banner, the generator, the memory preflight) sees the effective mode, so
    // what is printed and what is built cannot disagree.
    let kv_cache_mode =
        resolve_and_announce_kv_cache_mode(requested_kv_cache_mode, &args.model.model);
    validate_muse_glimmer_cli_unsupported_options(&args, kv_cache_mode)?;

    // Parse and validate language bias arguments early (before model load).
    // Empty/absent CLI flags resolve to `None`, which keeps the generation
    // path bit-exact identical to the pre-B8 baseline (acceptance).
    let lang_bias_config: Option<LangBiasConfig> = args
        .lang_bias
        .resolve()
        .map_err(|e| anyhow::anyhow!("--lang-bias: {e}"))?;

    // Quantization recommendation and BF16 warning (before loading the model).
    let hw = mlxcel_core::hardware::get_hardware();
    if args.generation.recommend_quant {
        let advice = advise_quantization(&args.model.model, hw, None, kv_cache_mode);
        print_quant_advice(&advice, hw);
        return Ok(());
    }

    // BF16 warning on M5 hardware (even without --recommend-quant).
    if hw.has_neural_accelerator {
        let advice = advise_quantization(&args.model.model, hw, None, kv_cache_mode);
        if advice.model_uses_bfloat16 {
            mlxcel::cli_notice!(
                "WARNING: This model uses BFloat16 weights, which are not supported by \
                 the M5 Neural Accelerator. For best performance, use an INT8 or FP16 \
                 quantized variant of this model (--recommend-quant for guidance)."
            );
        }
    }

    let pipeline_requested = cli_pipeline_requested(&args);

    // --output-audio (issue #665): validate the speech-output request before
    // any heavy work. The Qwen3-Omni talker conditions on the chat-templated
    // <|im_start|> role segments, and multimodal-conditioned speech (which
    // needs the thinker hidden-state tap) is not wired yet.
    if args.generation.output_audio.is_some() {
        ensure!(
            !pipeline_requested,
            "--output-audio is not supported with pipeline parallelism"
        );
        ensure!(
            !args.generation.no_chat_template,
            "--output-audio requires the chat template; do not combine it with --no-chat-template"
        );
        // LFM3-Audio and LFM3-Omni speak about the clip they heard, so their
        // interleaved and speech-chat modes take one `--audio`; every other
        // speech-output family is still text-only.
        let lfm3_speech = matches!(
            mlxcel::models::get_model_type(Path::new(&args.model.model)).ok(),
            Some(mlxcel::models::ModelType::Lfm3Audio) | Some(mlxcel::models::ModelType::Lfm3Omni)
        );
        ensure!(
            args.generation.image.is_empty()
                && args.generation.video.is_empty()
                && (args.generation.audio.is_none() || lfm3_speech),
            "--output-audio currently supports text-only prompts (no --image/--audio/--video), \
             except LFM3-Audio and LFM3-Omni, which accept --audio"
        );
    }

    // Layout-aware Falcon-OCR (issue #848): validate the request and parse the
    // detections file here, before the tokenizer and the model weights are
    // touched, so a malformed or missing file costs nothing. The per-region
    // prompts are derived from the layout classes, so the flag combinations
    // that would silently do nothing are rejected rather than ignored.
    let layout_detections = match args.generation.layout_detections.as_deref() {
        Some(path) => {
            ensure!(
                !pipeline_requested,
                "--layout-detections is not supported with pipeline parallelism"
            );
            ensure!(
                args.model.draft_model.is_none(),
                "--layout-detections does not support speculative decoding; drop --draft-model"
            );
            ensure!(
                args.generation.audio.is_none() && args.generation.video.is_empty(),
                "--layout-detections is an image-only path; drop --audio / --video"
            );
            ensure!(
                args.generation.image.len() == 1,
                "--layout-detections OCRs the regions of one page: pass exactly one --image, \
                 got {}",
                args.generation.image.len()
            );
            if args
                .generation
                .prompt
                .as_deref()
                .is_some_and(|p| !p.is_empty())
            {
                mlxcel::cli_notice!(
                    "NOTE: --layout-detections derives each region's instruction from its \
                     layout class, so -p/--prompt is not used."
                );
            }
            Some(super::generate_falcon_ocr::load_layout_detections(path)?)
        }
        None => None,
    };

    // Video-to-frames fallback (issue #1322). Runs after every validator that
    // reads `--video` (pipeline parallelism, `--output-audio`,
    // `--layout-detections`, the Muse Glimmer guard) so none of them changes
    // meaning, and before the prompt is rendered so the template emits one
    // image placeholder per frame. On the fallback path
    // `prepare_local_vlm_embeddings` never sees a video: the clip is already an
    // ordered run of `--image` inputs by then. Each clip's lead sentence is
    // rendered immediately ahead of that clip's own frames, as the server does
    // (issue #1766). The frame directory lives until this function returns,
    // which is after the vision tower has read the PNGs.
    let explicit_images = args.generation.image.len();
    let (video_frame_groups, _video_frame_dir) = match expand_cli_videos_to_frames(
        &args.model.model,
        &args.generation.video,
        args.generation.fps,
        args.generation.video_max_frames,
        args.generation.video_num_frames,
        args.generation.video_min_frames,
    )? {
        Some(expansion) => {
            let (groups, dir) =
                expansion.splice_into(&mut args.generation.image, &mut args.generation.video);
            (groups, Some(dir))
        }
        None => (Vec::new(), None),
    };

    let tokenizer = load_tokenizer(&args.model.model)?;
    let system_prompt = cli_system_prompt(&args);
    let prompt = load_cli_prompt_with_system(
        &args.model.model,
        &tokenizer,
        &user_prompt,
        args.generation.no_chat_template,
        &CliPromptMedia {
            images: explicit_images,
            video_frame_groups,
            videos: cli_video_content_part_count(&args.model.model, args.generation.video.len()),
            audios: usize::from(args.generation.audio.is_some()),
            reasoning_effort: args.generation.reasoning_effort.clone(),
        },
        system_prompt.as_deref(),
    )?;
    let mut prompt_tokens = tokenize_prompt(&tokenizer, &prompt)?;

    // The OpenXLA static shape has to be sized before the graph compiles, and
    // the unlimited sentinel would otherwise size it against the whole window
    // (issue #2855). Capture the sentinel before `resolve_cli_max_tokens`
    // rewrites it; the XLA branch uses it to pick a bounded sizing budget.
    #[cfg(feature = "xla-backend")]
    let budget_was_unlimited =
        args.generation.max_tokens == mlxcel::cli::max_tokens::UNLIMITED_MAX_TOKENS;

    // llama.cpp parity (issue #476): resolve an unlimited `-n -1` into a
    // concrete budget (model context window minus the rendered prompt) now, so
    // every downstream consumer (the memory preflight below, plus the standard /
    // VLM / speculative / XLA / pipeline generators) reads a plain usize. An
    // explicit `-n N` passes through unchanged.
    if args.generation.max_tokens == mlxcel::cli::max_tokens::UNLIMITED_MAX_TOKENS
        && !mlxcel::server::long_cli_flag_was_set("max-tokens")
        && !short_cli_flag_was_set('n')
        && let Some(n) = mlxcel::read_generation_config_defaults(&args.model.model).max_new_tokens
    {
        args.generation.max_tokens = n;
    }
    // Keep the requested budget: preflight sees only the rendered text, while
    // Parse 3.5 inserts a variable-length page prefix after the model loads.
    let requested_max_tokens = args.generation.max_tokens;
    args.generation.max_tokens =
        resolve_cli_max_tokens(requested_max_tokens, &args.model.model, prompt_tokens.len());

    // Memory preflight (issue #56). Runs after prompt rendering/tokenization so
    // long prompts are included in the KV-cache budget, but still before the
    // model weights are loaded.
    let preflight_estimate = run_memory_preflight(&args, prompt_tokens.len())?;

    let mut sampling_config =
        build_cli_sampling_config(&args, mlxcel::read_eos_token_ids(&args.model.model));

    // Axis B (B8): resolve the parsed LangBiasConfig into a concrete
    // TokenBiasMap once per command invocation. Empty map = baseline bit-exact
    // path (no tokenizer.json read, no vocab scan, no sampling-path changes).
    let token_bias =
        resolve_cli_token_bias(lang_bias_config.as_ref(), &tokenizer, &args.model.model)?;
    if !token_bias.is_empty() {
        mlxcel::cli_status!(
            "Language bias active: {} token entr{} biased",
            token_bias.len(),
            if token_bias.len() == 1 { "y" } else { "ies" }
        );
        // B9: emit structured debug trace once per generator construction.
        let (languages_str, policy_str) = if let Some(cfg) = &lang_bias_config {
            let langs: Vec<&str> = cfg
                .bias_set
                .ordered
                .iter()
                .map(|(code, _)| code.as_str())
                .collect();
            let langs_joined = langs.join(",");
            let policy = match cfg.policy {
                mlxcel_core::InclusionPolicy::Conservative => "conservative",
                mlxcel_core::InclusionPolicy::Strict => "strict",
            };
            (langs_joined, policy)
        } else {
            (String::new(), "conservative")
        };
        // emit byte_fragment_entries only when non-zero so the
        // existing B9 field shape is preserved for Phase 1 configs.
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

    // SAFETY: translate `--turbo-boundary-v` into the `MLXCEL_KV_BOUNDARY_V_LAYERS`
    // env var BEFORE any generator or worker thread is spawned. mlxcel-core
    // reads the env var on first cache instantiation (see
    // `cache::turbo::boundary::boundary_v_layers_from_env`), so the write
    // must happen on the single-threaded CLI startup path. When the flag
    // is absent, this is a no-op and any caller-set
    // `MLXCEL_KV_BOUNDARY_V_LAYERS` survives untouched.
    args.generation.turbo.apply_to_environment();
    if let Some(boundary) = args.generation.turbo.turbo_boundary_v
        && matches!(
            kv_cache_mode,
            KVCacheMode::Turbo4Asym
                | KVCacheMode::Turbo4
                | KVCacheMode::Turbo4Delegated
                | KVCacheMode::Turbo3Asym
        )
    {
        mlxcel::cli_status!("Boundary-V: protecting {boundary} layer(s) on each end at Fp16");
    }
    // An attention-free model on the OpenXLA backend has no KV cache, so the
    // banner would claim a mode for layers that do not exist (issue #3339).
    // The pipeline and OpenXLA paths load no `LoadedModel`, so they print now
    // with the config's layer count; every other path prints after the load,
    // from the model's own per-cache storage (issue #3378).
    let banner_before_load = pipeline_requested || select_backend().name() == "xla";
    let print_banner = !xla_model_has_no_kv_cache(&args.model.model);
    if print_banner && banner_before_load {
        print_kv_cache_mode_banner(
            &args,
            requested_kv_cache_mode,
            kv_cache_mode,
            BannerLayers {
                num_layers: resolve_cli_pipeline_num_layers(&args.model.model).unwrap_or(0),
                storage_modes: None,
            },
        );
    }

    // OpenXLA backend (issue #449): the engine drives generation from its own
    // session and has no MLX `LoadedModel`, so route around `load_model` (which
    // the XLA backend rejects) and the model-threaded loop entirely, then fall
    // back into the shared decode / print path. Compiled only under
    // `xla-backend`; taken at runtime only when `MLXCEL_BACKEND=xla` is selected,
    // so the default flow below is unchanged. (The conditional move of
    // `token_bias` is sound because this branch diverges with `return`.)
    #[cfg(feature = "xla-backend")]
    if select_backend().name() == "xla" {
        validate_xla_output_audio(args.generation.output_audio.as_deref())?;
        let num_layers = xla_num_layers(&args.model.model);
        print_generation_preamble(&user_prompt, prompt != user_prompt)?;
        let (generated_tokens, stats) = generate_xla(
            &args.model.model,
            num_layers,
            &prompt,
            &prompt_tokens,
            &tokenizer,
            &args.generation.image,
            args.generation.audio.as_deref(),
            !args.generation.video.is_empty(),
            args.generation.max_tokens,
            xla_sizing_budget(args.generation.max_tokens, budget_was_unlimited),
            kv_cache_mode,
            token_bias,
        )?;
        // This branch returns before the shared tail below, so it prints the
        // ids itself; without this the diagnostic was silently ignored on the
        // OpenXLA backend.
        print_token_ids_if_requested(&prompt_tokens, &generated_tokens);
        let generated_text = decode_generated_text(&tokenizer, &prompt_tokens, &generated_tokens);
        let visible = filter_reasoning_for_display(
            Path::new(&args.model.model),
            &tokenizer,
            &prompt,
            &generated_text,
            args.generation.show_reasoning,
        );
        let reasoning_only = mlxcel::reasoning_display::is_reasoning_only(
            &generated_text,
            !visible.trim().is_empty(),
            args.generation.show_reasoning,
        );
        print_generation_result(&visible, &stats, args.generation.profile, reasoning_only)?;
        mlxcel_core::clear_memory_cache();
        return Ok(());
    }

    let (generated_tokens, stats) = if pipeline_requested {
        // Axis B (B8): pipeline-parallel text generation samples via
        // `sample_token_optimized` directly and does not go through the
        // engine client or the speculative generators. We inject the token-bias
        // on the composed `SamplingConfig` before the pipeline is started.
        // The shared composition (#2169): the config's own bias (none on the
        // CLI) wins, else the `--lang-bias` map. No output suppression here:
        // the pipeline path loads no `LoadedModel` to ask for its reserved ids.
        let mut pipeline_sampling = sampling_config.clone();
        pipeline_sampling.token_bias = compose_token_bias(
            std::mem::take(&mut pipeline_sampling.token_bias),
            &token_bias,
            &[],
        );
        let num_layers = resolve_cli_pipeline_num_layers(&args.model.model)?;
        print_generation_preamble(&user_prompt, prompt != user_prompt)?;
        generate_pipeline_text(
            &args.model.model,
            num_layers,
            &prompt_tokens,
            args.generation.max_tokens,
            &pipeline_sampling,
            &args,
        )?
    } else {
        let (_precision, model, _loaded_tokenizer) =
            load_generation_model(&args, preflight_estimate.as_ref(), kv_cache_mode)?;
        // A model that steers by reasoning effort (Raon-1 mini, #3435) takes
        // the level in its forward as well as in the rendered prompt; every
        // other model ignores it here.
        LanguageModel::set_sequence_reasoning_effort(
            &model,
            None,
            args.generation.reasoning_effort.as_deref(),
        )
        .map_err(|err| anyhow!("--reasoning-effort: {err}"))?;
        if print_banner && !banner_before_load {
            // A per-layer family (Muse Glimmer, issue #4134) reports Q4 only
            // on the layers that store it once it holds the table the engine
            // injects at the first sequence; hand it the same uniform table
            // now so the banner counts those layers.
            if kv_cache_mode == KVCacheMode::Q4 {
                let n_layers = LanguageModel::num_layers(&model);
                LanguageModel::set_kv_cache_layer_modes(&model, vec![KVCacheMode::Q4; n_layers]);
            }
            let storage_modes = LanguageModel::kv_cache_storage_modes(&model);
            print_kv_cache_mode_banner(
                &args,
                requested_kv_cache_mode,
                kv_cache_mode,
                BannerLayers {
                    num_layers: LanguageModel::num_layers(&model),
                    storage_modes: storage_modes.as_deref(),
                },
            );
        }
        // --output-audio (issue #665): fail before generation when the loaded
        // model carries no speech-output stack.
        if args.generation.output_audio.is_some()
            && !matches!(
                model,
                mlxcel::LoadedModel::Qwen3OmniMoe(_)
                    | mlxcel::LoadedModel::Lfm3Audio(_)
                    | mlxcel::LoadedModel::Lfm3Omni(_)
            )
        {
            anyhow::bail!(
                "--output-audio is only supported for Qwen3-Omni, LFM3-Audio and LFM3-Omni models \
                 (this model has no speech-output stack)"
            );
        }
        // LFM3-Audio and LFM3-Omni generate text and speech in one interleaved
        // slot loop, so --output-audio runs the loop here instead of after text
        // generation.
        if args.generation.output_audio.is_some()
            && matches!(
                model,
                mlxcel::LoadedModel::Lfm3Audio(_) | mlxcel::LoadedModel::Lfm3Omni(_)
            )
        {
            super::generate_lfm3_audio::run_speech_generation(
                &model,
                &args,
                &tokenizer,
                &prompt_tokens,
            )?;
            return Ok(());
        }
        // Block-diffusion models generate by canvas denoising, not
        // autoregressive decoding: route them to the diffusion engine BEFORE
        // the raw-completion engine client (issue #217, phase 1).
        if let mlxcel::LoadedModel::DiffusionGemma(diffusion_model) = &model {
            return super::generate_diffusion::run_diffusion_generation(
                diffusion_model,
                &args,
                &tokenizer,
                &prompt_tokens,
                &user_prompt,
            );
        }
        // LLaDA-2 MoE generates by block-wise unmasking, not autoregressive
        // decode: route it to its own driver before the engine client.
        if let mlxcel::LoadedModel::Llada2Moe(llada2_model) = &model {
            return super::generate_llada2::run_llada2_generation(
                llada2_model,
                &args,
                &tokenizer,
                &prompt_tokens,
                &user_prompt,
            );
        }
        // Nemotron-Labs-Diffusion decodes autoregressively through the engine
        // below unless the run (or the checkpoint default) asks for block
        // diffusion or self-speculative decoding, which its own driver runs.
        if let mlxcel::LoadedModel::NemotronLabsDiffusion(nld_model) = &model {
            use mlxcel::models::nemotron_labs_diffusion::NldGenerationMode;
            let mode = super::generate_nld::resolve_generation_mode(nld_model, &args)?;
            if mode != NldGenerationMode::Ar {
                return super::generate_nld::run_nld_generation(
                    nld_model,
                    mode,
                    &args,
                    &tokenizer,
                    &prompt_tokens,
                    &user_prompt,
                );
            }
        }
        // MIR (a DeepSeek-V4 checkpoint) likewise runs its own driver for the
        // two modes the flag selects.
        if let mlxcel::LoadedModel::DeepSeekV4(mir_model) = &model
            && let Some(mode) = super::generate_mir::requested_mode(&args)?
        {
            return super::generate_mir::run_mir_generation(
                mir_model,
                mode,
                &args,
                &tokenizer,
                &prompt_tokens,
                &user_prompt,
            );
        }
        // Florence-2 is an encoder-decoder (seq2seq) VLM: the decoder
        // cross-attends to cached encoder output over the fused image+prompt
        // sequence, so route it to its task pipeline before the
        // autoregressive loop (issue #856). The raw `-p` string is the task
        // prompt; the tokenized chat-template form above does not apply.
        if let mlxcel::LoadedModel::Florence2VLM(florence2_model) = &model {
            return super::generate_florence2::run_florence2_generation(
                florence2_model,
                &args,
                &user_prompt,
            );
        }
        // Nemotron-Parse (issue #1369) is encoder-decoder too: the page is
        // encoded once and the decoder, seeded with the raw `-p` task prompt,
        // cross-attends to it. Same early exit as Florence-2.
        if let mlxcel::LoadedModel::NemotronParseVLM(parse_model) = &model {
            return super::generate_nemotron_parse::run_nemotron_parse_generation(
                parse_model,
                &args,
                &user_prompt,
            );
        }
        // Layout-aware Falcon-OCR (issue #848): one page becomes a sequence of
        // per-region OCR runs, each with its own crop and category prompt, so
        // it cannot share the single-prompt loop below. Detections were parsed
        // before the model load; the driver plans them into regions and prints
        // each one in file order.
        if let Some(detections) = layout_detections {
            return super::generate_falcon_ocr::run_falcon_ocr_layout_generation(
                &model,
                &args,
                &tokenizer,
                &sampling_config,
                kv_cache_mode,
                &token_bias,
                &detections,
            );
        }
        // Reject an off-ladder `--image-soft-tokens` before loading any image:
        // the budget drives the resize target, so an unsupported value is a
        // user error, not something to clamp silently.
        let image_soft_tokens = args
            .generation
            .image_soft_tokens
            .map(mlxcel::vision::processors::gemma4::validate_image_soft_tokens)
            .transpose()
            .map_err(|err| anyhow::anyhow!("--image-soft-tokens: {err}"))?;
        // The server's media preparation (issue #2173): the same per-family
        // dispatch the model worker runs for a chat request with these bytes,
        // with Inkling audio and video kept on the layouts this prompt form
        // used before (Plain under --no-chat-template).
        let vlm_embeddings = if matches!(model, mlxcel::LoadedModel::Lfm3Audio(_)) {
            super::generate_lfm3_audio::prepare_text_with_audio(&model, &args, &mut prompt_tokens)?
        } else {
            mlxcel::server::local_media::prepare_local_vlm_embeddings_with_prefix(
                &model,
                &tokenizer,
                &prompt,
                &mut prompt_tokens,
                mlxcel::server::local_media::LocalMedia {
                    images: &args.generation.image,
                    audio: args.generation.audio.as_deref(),
                    videos: &args.generation.video,
                    fps: args.generation.fps,
                    video_num_frames: args.generation.video_num_frames,
                    video_min_frames: args.generation.video_min_frames,
                    image_soft_tokens,
                    no_chat_template: args.generation.no_chat_template,
                },
                &mut sampling_config.visual_prefix_len,
            )?
        };
        if requested_max_tokens == mlxcel::cli::max_tokens::UNLIMITED_MAX_TOKENS
            && let mlxcel::LoadedModel::NemotronParseV35VLM(parse) = &model
        {
            args.generation.max_tokens = parse.remaining_generation_budget(prompt_tokens.len());
            mlxcel::cli_status!(
                "Max tokens with page prefix: {}",
                args.generation.max_tokens
            );
        }
        print_generation_preamble(&user_prompt, prompt != user_prompt)?;
        let generation = run_generation_mode(
            &model,
            &args,
            &prompt_tokens,
            args.generation.max_tokens,
            &sampling_config,
            vlm_embeddings.as_ref(),
            kv_cache_mode,
            token_bias,
        )?;
        // --output-audio (issue #665): the speech pass runs AFTER text
        // generation completes, re-conditioning the lazily-loaded talker on
        // [prompt + generated] and vocoding through code2wav.
        if let Some(wav_path) = args.generation.output_audio.clone() {
            generate_vlm::run_speech_synthesis(
                &model,
                &args,
                &wav_path,
                &prompt_tokens,
                &generation.0,
            )?;
        }
        generation
    };
    print_token_ids_if_requested(&prompt_tokens, &generated_tokens);
    let generated_text = decode_generated_text(&tokenizer, &prompt_tokens, &generated_tokens);
    let visible = filter_reasoning_for_display(
        Path::new(&args.model.model),
        &tokenizer,
        &prompt,
        &generated_text,
        args.generation.show_reasoning,
    );
    let reasoning_only = mlxcel::reasoning_display::is_reasoning_only(
        &generated_text,
        !visible.trim().is_empty(),
        args.generation.show_reasoning,
    );
    print_generation_result(&visible, &stats, args.generation.profile, reasoning_only)?;
    // Cleanup
    mlxcel_core::clear_memory_cache();

    Ok(())
}

#[cfg(test)]
#[path = "generate_tests.rs"]
mod tests;
