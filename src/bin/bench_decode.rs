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

//! Same-process decode benchmark harness.
//!
//! `scripts/bench_decode.sh` compares mlxcel against Python `mlx-lm` /
//! `mlx-vlm` baselines collected by `scripts/bench_mlxlm.py`.  The Python
//! harness loads the model once, performs warmup, and then measures
//! `stream_generate()` in the same process.  Shelling out to
//! `mlxcel generate` twice makes the measured prefill path cold again, which
//! disproportionately penalizes one-shot prefill timings while leaving the
//! multi-token decode loop mostly amortized.
//!
//! This binary keeps the CLI-facing prompt/VLM preparation semantics but runs
//! warmup and measured generation against one loaded model in one process,
//! on the engine's raw-completion client, the loop `mlxcel generate` and the
//! server's B=1 row run (ADR 0007, #2176).

use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Parser;
use mlxcel::cli::turbo_args::{
    TurboKvCacheArgs, kv_cache_mode_precedence_notice, resolve_and_announce_kv_cache_mode,
    resolve_kv_cache_mode,
};
use mlxcel::models::nemotron_labs_diffusion::NldGenerationMode;
use mlxcel::sampling::{ResolvedSamplingParams, build_sampling_config};
use mlxcel::server::chat_front::load_model_chat_template;
use mlxcel::server::chat_template::{ChatMessage, ChatTemplateProcessor};
// The long-prompt corpus is shared with `mlxcel-bench-engine`, so
// `--prompt-tokens N` is the same prompt in both benchmarks (issue #2167).
use mlxcel::server::engine_probe::prompt::{cap_prompt_len, synthesize_prompt_tokens};
use mlxcel::tokenizer::{MlxcelTokenizer, load_tokenizer};
use mlxcel::vision::merge::InputEmbeddings;
use mlxcel::{LoadedModel, SamplingConfig};
use mlxcel_core::cache::KVCacheMode;
use mlxcel_core::engine::{DirectEngine, DirectRequest};
use mlxcel_core::generate::LanguageModel;

#[path = "bench_decode/mir.rs"]
mod mir;
#[path = "bench_decode/phase_marks.rs"]
mod phase_marks;

/// Same-process benchmark for `scripts/bench_decode.sh`.
#[derive(Parser, Debug)]
#[command(name = "mlxcel-bench-decode")]
struct Args {
    /// Path to the model directory.
    #[arg(short = 'm', long)]
    model: PathBuf,

    /// Prompt text.
    #[arg(short = 'p', long)]
    prompt: String,

    /// Maximum generated tokens in the measured pass.
    #[arg(short = 'n', long, default_value_t = 100)]
    max_tokens: usize,

    /// Suppress every end-of-generation token so the measured pass always runs
    /// the full `--max-tokens` budget (b10621 `--ignore-eos`, the same
    /// mechanism the server uses: a `-inf` token bias rather than a
    /// cleared stop set, because the generator merges the model's own
    /// `eos_token_ids()` with `SamplingConfig::stop_token_ids` and emptying the
    /// latter would not reach the former).
    ///
    /// Without this, decode throughput is measured over a model-dependent
    /// number of tokens: on the 2026-09-04 M1 Ultra sweep only 25% of models
    /// reached a 100-token budget and 16% stopped under 20 tokens, which makes
    /// per-model decode tok/s incomparable across the table.
    // See #1436.
    #[arg(long)]
    ignore_eos: bool,

    /// MIR generation mode (ar, diffusion or linear_speculative).
    #[arg(long, value_parser = NldGenerationMode::parse)]
    generation_mode: Option<NldGenerationMode>,

    /// Override the MIR diffusion or self-speculation block length.
    #[arg(long)]
    diffusion_block_length: Option<usize>,

    /// Sampling temperature for both passes. The default 0 is greedy argmax,
    /// which is what the published sweeps measure; a positive value routes
    /// the draw through the categorical sampler (and its fused kernel where
    /// the backend has one), so a profile can see what sampling costs.
    // See #2061.
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,

    /// Nucleus (top-p) threshold for both passes. 1.0 disables it. Only has an
    /// effect with a positive `--temperature`.
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,

    /// Top-k cutoff for both passes. 0 disables it. Only has an effect with a
    /// positive `--temperature`; with `--top-p` it measures the joint filter,
    /// whose rejection-kernel routing is capped by vocabulary.
    // See #2157.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(i32).range(0..))]
    top_k: i32,

    /// Generated tokens in the warmup pass.
    #[arg(long, default_value_t = 20)]
    warmup_tokens: usize,

    /// Synthesize a deterministic prompt of exactly N tokens instead of using
    /// `--prompt`, for long-prompt prefill benchmarking. The
    /// prompt is built by repeating a fixed corpus paragraph, tokenizing with
    /// the model's tokenizer, and truncating to N tokens, so it reproduces
    /// across models. Capped at the model's context window (leaving room for
    /// `--max-tokens` generation); the actual length used is reported in the
    /// `Prompt tokens` profile field. When unset, the short-prompt `--prompt`
    /// path is used unchanged.
    // See #623, #624.
    #[arg(long, value_name = "N")]
    prompt_tokens: Option<usize>,

    /// Image path(s) for VLM benchmark mode.
    #[arg(long, value_name = "PATH", num_args = 1..)]
    image: Vec<PathBuf>,

    /// Disable automatic chat-template application.
    #[arg(long, default_value_t = false)]
    no_chat_template: bool,

    /// Shared KV-cache mode flags, matching `mlxcel generate`.
    #[command(flatten)]
    turbo: TurboKvCacheArgs,
}

struct PreparedPrompt {
    tokens: Vec<i32>,
    embeddings: Option<InputEmbeddings>,
}

fn apply_user_chat_template(processor: &ChatTemplateProcessor, user_prompt: &str) -> String {
    let messages = [ChatMessage {
        role: "user".to_string(),
        content: user_prompt.to_string(),
    }];
    processor
        .apply(&messages, None)
        .unwrap_or_else(|_| user_prompt.to_string())
}

fn apply_vlm_chat_template(
    processor: &ChatTemplateProcessor,
    user_prompt: &str,
    num_images: usize,
) -> String {
    if !processor.supports_image_content() {
        return apply_user_chat_template(processor, user_prompt);
    }

    let mut content_parts: Vec<serde_json::Value> = Vec::new();
    for _ in 0..num_images {
        content_parts.push(serde_json::json!({"type": "image"}));
    }
    content_parts.push(serde_json::json!({"type": "text", "text": user_prompt}));

    let messages = serde_json::json!([{
        "role": "user",
        "content": content_parts,
    }]);

    processor
        .apply_raw(&messages, None)
        .unwrap_or_else(|_| apply_user_chat_template(processor, user_prompt))
}

fn load_cli_prompt(
    model_path: &Path,
    tokenizer: &MlxcelTokenizer,
    user_prompt: &str,
    no_chat_template: bool,
    num_images: usize,
) -> String {
    if no_chat_template {
        return user_prompt.to_string();
    }

    // The template front `mlxcel generate` and the server share (#2176), so
    // the benchmark times the prompt they decode.
    let processor = load_model_chat_template(model_path, tokenizer);
    processor.map_or_else(
        || user_prompt.to_string(),
        |processor| {
            if num_images > 0 {
                apply_vlm_chat_template(&processor, user_prompt, num_images)
            } else {
                apply_user_chat_template(&processor, user_prompt)
            }
        },
    )
}

fn tokenize_prompt(tokenizer: &MlxcelTokenizer, prompt: &str) -> Result<Vec<i32>> {
    // Matches the CLI generate path: chat templates that render a BOS token
    // should not receive a duplicate special token from the tokenizer.
    let ids = tokenizer
        .encode_prompt(prompt)
        .map_err(|err| anyhow::anyhow!("tokenization failed: {err}"))?;
    Ok(ids.into_iter().map(|id| id as i32).collect())
}

/// Prepare a synthesized long prompt of `target_len` tokens, capped at the
/// model's context window minus a reservation for the tokens to be generated.
/// Returns the prepared prompt and the effective (post-cap) token length.
fn prepare_long_prompt(
    tokenizer: &MlxcelTokenizer,
    target_len: usize,
    max_context: Option<usize>,
    reserve_for_generation: usize,
) -> Result<(PreparedPrompt, usize)> {
    let effective = cap_prompt_len(target_len, max_context, reserve_for_generation);
    let tokens = synthesize_prompt_tokens(tokenizer, effective)?;
    let actual = tokens.len();
    Ok((
        PreparedPrompt {
            tokens,
            embeddings: None,
        },
        actual,
    ))
}

fn prepare_prompt(
    model: &LoadedModel,
    model_path: &Path,
    tokenizer: &MlxcelTokenizer,
    user_prompt: &str,
    no_chat_template: bool,
    image_paths: &[PathBuf],
) -> Result<PreparedPrompt> {
    let prompt = load_cli_prompt(
        model_path,
        tokenizer,
        user_prompt,
        no_chat_template,
        image_paths.len(),
    );
    let mut tokens = tokenize_prompt(tokenizer, &prompt)?;

    if image_paths.is_empty() {
        return Ok(PreparedPrompt {
            tokens,
            embeddings: None,
        });
    }

    // DiffusionGemma images do not go through the generic VLM runtime: its
    // block-diffusion loop builds the vision prefill itself from the image
    // paths (`prepare_image_prompt`), which also expands the placeholders in
    // these tokens. The generic path would reject the family for having no
    // `VlmRuntimeRef`.
    if matches!(model, LoadedModel::DiffusionGemma(_)) {
        return Ok(PreparedPrompt {
            tokens,
            embeddings: None,
        });
    }

    let images = image_paths
        .iter()
        .map(|path| {
            image::open(path).with_context(|| format!("failed to load image {}", path.display()))
        })
        .collect::<Result<Vec<_>>>()?;

    let prepared = mlxcel::vlm_runtime::prepare_vlm_embeddings(
        model,
        &mut tokens,
        &prompt,
        &images,
        |text, add_special| {
            tokenizer
                .encode(text, add_special)
                .unwrap_or_default()
                .into_iter()
                .map(|id| id as i32)
                .collect()
        },
    )?;

    Ok(PreparedPrompt {
        tokens,
        embeddings: prepared.map(|prepared| prepared.embeddings),
    })
}

/// Greedy sampling for the measured pass.
///
/// When `ignore_eos` is set, every end-of-generation token gets a `-inf` bias
/// so it can never be sampled and the run always spends the full token budget.
/// The set biased here is the union the generator itself stops on,
/// `merged_eos_token_ids(model.eos_token_ids(), &sampling.stop_token_ids)`, so
/// both the model's built-in ids and the ones read from the checkpoint config
/// are covered; biasing only one of the two leaves the other able to end the
/// run early.
fn sampling_config(
    model_path: &Path,
    model: &LoadedModel,
    ignore_eos: bool,
    temperature: f32,
    top_k: i32,
    top_p: f32,
) -> SamplingConfig {
    let mut config = build_sampling_config(ResolvedSamplingParams {
        temperature,
        top_k,
        top_p,
        min_p: 0.0,
        seed: None,
        repetition_penalty: 1.0,
        dry_multiplier: 0.0,
        dry_base: 1.75,
        dry_allowed_length: 2,
        dry_penalty_last_n: mlxcel_core::generate::DRY_FULL_HISTORY,
        dry_sequence_breakers: Vec::new(),
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        xtc_probability: 0.0,
        xtc_threshold: 0.1,
        top_n_sigma: 0.0,
        typical_p: 1.0,
        p_less: false,
        penalty_last_n: -1,
        stop_token_ids: mlxcel::read_eos_token_ids(model_path),
        mirostat: 0,
        mirostat_tau: 5.0,
        mirostat_eta: 0.1,
        dynatemp_range: 0.0,
        dynatemp_exponent: 1.0,
        adaptive_target: -1.0,
        adaptive_decay: 0.9,
        min_keep: 0,
    });
    if ignore_eos {
        for id in model
            .eos_token_ids()
            .into_iter()
            .chain(config.stop_token_ids.iter().copied())
            .collect::<std::collections::BTreeSet<_>>()
        {
            config.token_bias.insert(id, f32::NEG_INFINITY);
        }
    }
    config
}

/// The decode path this binary times, printed in `[Profile Results]` and
/// recorded by `scripts/bench_decode.sh` in the `decode_path` CSV column.
///
/// `engine` is the engine's raw-completion client, the loop `mlxcel generate`
/// and the server's B=1 row run (ADR 0007, #2176). `diffusion` is the
/// model-owned block-diffusion loop the DiffusionGemma server worker runs;
/// that family cannot join the engine because its generation is a canvas
/// denoiser rather than an autoregressive step, so timing it on the engine
/// path measured a pass the server never serves.
fn decode_path(model: &LoadedModel) -> &'static str {
    match model {
        LoadedModel::DiffusionGemma(_) => "diffusion",
        _ => "engine",
    }
}

/// One prepared diffusion prompt: the token ids and, for image input, the
/// vision prefill the model's own loop consumes.
struct DiffusionPrompt {
    tokens: Vec<i32>,
    vision: Option<mlxcel::models::diffusion_gemma::PreparedDiffusionImagePrompt>,
}

/// Build the diffusion prompt from the same prepared tokens the engine path
/// uses. Image input goes through the model's shared `prepare_image_prompt`,
/// which expands the placeholders and builds the vision prefill exactly as the
/// CLI and the server worker do.
fn prepare_diffusion_prompt(
    model: &mlxcel::models::DiffusionGemmaModel,
    args: &Args,
    prepared: &PreparedPrompt,
) -> Result<DiffusionPrompt> {
    if args.image.is_empty() {
        return Ok(DiffusionPrompt {
            tokens: prepared.tokens.clone(),
            vision: None,
        });
    }
    let images = args
        .image
        .iter()
        .map(|path| {
            image::open(path).with_context(|| format!("failed to load image {}", path.display()))
        })
        .collect::<Result<Vec<_>>>()?;
    let prepared = model
        .prepare_image_prompt(&args.model, &images, &prepared.tokens)
        .map_err(|err| anyhow::anyhow!("{err}"))?;
    Ok(DiffusionPrompt {
        tokens: prepared.expanded_ids.clone(),
        vision: Some(prepared),
    })
}

fn diffusion_stats_to_generation(
    stats: &mlxcel::models::diffusion_gemma::DiffusionGenerationStats,
) -> mlxcel::GenerationStats {
    mlxcel::GenerationStats {
        prompt_tokens: stats.prompt_tokens,
        generated_tokens: stats.generated_tokens,
        prefill_time_ms: stats.prompt_time_s * 1000.0,
        decode_time_ms: stats.generation_time_s * 1000.0,
        prefill_tok_per_sec: stats.prompt_tps,
        decode_tok_per_sec: stats.generation_tps,
    }
}

/// One model-owned block-diffusion pass. The checkpoint's own EOS set still
/// applies: unlike the engine loop there is no token-bias handle to suppress
/// it, so a diffusion row may generate fewer than `--max-tokens` tokens.
fn run_diffusion(
    model: &mlxcel::models::DiffusionGemmaModel,
    args: &Args,
    prepared: &PreparedPrompt,
    max_tokens: usize,
) -> Result<mlxcel::GenerationStats> {
    let prompt = prepare_diffusion_prompt(model, args, prepared)?;
    let options = mlxcel::models::diffusion_gemma::DiffusionGenerateOptions {
        max_new_tokens: max_tokens.max(1),
        temperature: args.temperature,
        extra_eos_token_ids: mlxcel::read_eos_token_ids(&args.model),
        ..Default::default()
    };
    let vision = prompt.vision.as_ref().map(|prepared| &prepared.prefill);
    let stats = model
        .generate_diffusion_streaming(&prompt.tokens, &options, vision, |_| true)
        .map_err(|err| anyhow::anyhow!("diffusion generation failed: {err}"))?;
    Ok(diffusion_stats_to_generation(&stats))
}

fn client(model: &LoadedModel, kv_cache_mode: KVCacheMode) -> DirectEngine<&LoadedModel> {
    DirectEngine::with_default_chunk(model).with_kv_cache_mode(kv_cache_mode)
}

fn request<'a>(
    prepared: &'a PreparedPrompt,
    max_tokens: usize,
    sampling: &'a SamplingConfig,
) -> Result<DirectRequest<'a>> {
    let (embeddings, mask) = match prepared.embeddings.as_ref() {
        Some(embeddings) => {
            let (input_embeds, mask) = mlxcel::vlm_runtime::prepared_embedding_refs(embeddings)?;
            (Some(input_embeds), mask)
        }
        None => (None, None),
    };
    Ok(DirectRequest {
        prompt_tokens: &prepared.tokens,
        embeddings,
        mask,
        max_tokens,
        sampling,
    })
}

fn warmup(
    model: &LoadedModel,
    args: &Args,
    prepared: &PreparedPrompt,
    max_tokens: usize,
    sampling: &SamplingConfig,
    kv_cache_mode: KVCacheMode,
) -> Result<()> {
    if max_tokens == 0 {
        return Ok(());
    }
    if args
        .generation_mode
        .is_some_and(|mode| mode != NldGenerationMode::Ar)
    {
        mir::run(model, args, &prepared.tokens, max_tokens, false)?;
        mlxcel_core::synchronize_default();
        return Ok(());
    }
    if let LoadedModel::DiffusionGemma(diffusion) = model {
        run_diffusion(diffusion, args, prepared, max_tokens)?;
        mlxcel_core::synchronize_default();
        return Ok(());
    }
    // The warmup's sequence is closed when the run returns, so the measured
    // pass starts from fresh model-owned state while the process keeps its
    // warm allocator and kernel caches.
    client(model, kv_cache_mode)
        .generate(&request(prepared, max_tokens, sampling)?, |_| true)
        .map_err(|err| anyhow::anyhow!("warmup generation failed: {err}"))?;
    mlxcel_core::synchronize_default();
    Ok(())
}

fn measured(
    model: &LoadedModel,
    args: &Args,
    prepared: &PreparedPrompt,
    max_tokens: usize,
    sampling: &SamplingConfig,
    kv_cache_mode: KVCacheMode,
) -> Result<(mlxcel::GenerationStats, phase_marks::Stamp)> {
    if args
        .generation_mode
        .is_some_and(|mode| mode != NldGenerationMode::Ar)
    {
        let result = mir::run(model, args, &prepared.tokens, max_tokens, true)?;
        mlxcel_core::synchronize_default();
        return Ok(result);
    }
    if let LoadedModel::DiffusionGemma(diffusion) = model {
        let stats = run_diffusion(diffusion, args, prepared, max_tokens)?;
        let end = phase_marks::Stamp::now();
        mlxcel_core::synchronize_default();
        return Ok((stats, end));
    }
    let mut client = client(model, kv_cache_mode).with_ttft_report(true);
    let request = request(prepared, max_tokens, sampling)?;
    // `MLXCEL_METAL_CAPTURE_PATH` (with `MTL_CAPTURE_ENABLED=1`) traces the
    // measured pass, its prefill included; the warmup already compiled the
    // kernels. `scripts/capture_moe_decode_trace.sh` drives it.
    let capture_path = std::env::var("MLXCEL_METAL_CAPTURE_PATH").ok();
    if let Some(path) = capture_path.as_deref() {
        mlxcel_core::metal_start_capture(path);
    }
    let run = client.generate(&request, |_| true);
    // Read the clocks before the trailing synchronize: the decode loop has
    // already waited on its last token, so this is where `decode_time_ms` ends.
    let end = phase_marks::Stamp::now();
    if capture_path.is_some() {
        mlxcel_core::metal_stop_capture();
    }
    let run = run.map_err(|err| anyhow::anyhow!("measured generation failed: {err}"))?;
    mlxcel_core::synchronize_default();
    print_ids(&run.tokens);
    Ok((run.stats, end))
}

/// Print the MLX allocator counters at a phase boundary (issue #2062).
///
/// `active` is live arrays, `cache` is freed buffers the allocator keeps for
/// reuse, and `phase peak` is the high-water mark of `active` since the last
/// reset. The allocator's peak counts live buffers only, never the cache, so
/// `active + cache` is the allocator's footprint and the peak alone is not.
fn print_memory_phase(phase: &str) -> Result<()> {
    mlxcel_core::synchronize_default();
    let snap = mlxcel_core::memory::snapshot();
    let gb = |b: u64| b as f64 / 1e9;
    println!(
        "[Memory] {phase}: active {:.2} GB, cache {:.2} GB, active+cache {:.2} GB, phase peak {:.2} GB",
        gb(snap.active_bytes),
        gb(snap.cache_bytes),
        gb(snap.active_bytes.saturating_add(snap.cache_bytes)),
        gb(snap.peak_bytes),
    );
    io::stdout().flush()?;
    Ok(())
}

fn describe_cache_limit(limit: Option<usize>) -> String {
    match limit {
        Some(bytes) => format!("{:.2} GB", bytes as f64 / 1e9),
        None => "none applied (allocator default)".to_string(),
    }
}

fn print_ids(ids: &[i32]) {
    if std::env::var_os("MLXCEL_PRINT_TOKEN_IDS").is_some() {
        let text = ids.iter().map(i32::to_string).collect::<Vec<_>>().join(" ");
        eprintln!("[token ids ({}): {text}]", ids.len());
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    mir::validate(&args)?;

    // `--prompt-tokens` synthesizes a text-only prompt, so the image arguments
    // below would be dropped on the floor. Refusing the combination is what
    // makes that visible: as a silent ignore it turned a whole `all --vlm`
    // sweep into a duplicate of the text sweep without a single warning line.
    if args.prompt_tokens.is_some() && !args.image.is_empty() {
        anyhow::bail!(
            "--prompt-tokens synthesizes a text-only prompt and cannot be combined \
             with --image; drop one of them"
        );
    }

    // Match the production binaries: apply the hardware-gated
    // MLX_MAX_OPS_PER_BUFFER default (#353) before any model/generator
    // construction so decode benchmarks reflect the shipped default. A
    // pre-set MLX_MAX_OPS_PER_BUFFER (manual sweep override) always wins.
    mlxcel_core::hardware::apply_metal_ops_per_buffer_default();

    // Also match the production binaries' CUDA graph-cache default (#818) so
    // long-lived shape-diverse benchmark runs do not abort on MLX's fatal
    // "Cache thrashing" throw. No-op off CUDA; an explicit
    // MLX_CUDA_GRAPH_CACHE_SIZE always wins.
    mlxcel_core::hardware::apply_cuda_graph_cache_default();
    // Same class of abort for the cuDNN SDPA plan cache, which prefill shape
    // diversity alone can cross (#1799). Same contract: CUDA only, env wins.
    mlxcel_core::hardware::apply_cuda_sdpa_cache_default();
    // Match the production binaries' GB10 graph budget default (#1798) so
    // decode benchmarks reflect the shipped default; an explicit
    // MLX_MAX_OPS_PER_BUFFER or MLX_MAX_MB_PER_BUFFER (manual sweep override)
    // always wins, per variable.
    mlxcel_core::hardware::apply_cuda_graph_budget_default(Some(&args.model));

    let kv_cache_mode = resolve_kv_cache_mode(
        args.turbo.cache_type_k.as_deref(),
        args.turbo.cache_type_v.as_deref(),
        args.turbo.kv_cache_mode.as_deref(),
    )
    .and_then(|mode| mlxcel::cli::kv_fp8::reject_fp8_without_pool(mode, "bench_decode"))
    .map_err(|err| anyhow::anyhow!("{err}"))?;
    // `resolve_kv_cache_mode` does not log the split-versus-legacy precedence
    // line (#2722), and this binary installs no tracing subscriber, so it goes
    // to stderr next to the mode-substitution line below.
    if let Some(notice) = kv_cache_mode_precedence_notice(
        args.turbo.cache_type_k.as_deref(),
        args.turbo.cache_type_v.as_deref(),
        args.turbo.kv_cache_mode.as_deref(),
    ) {
        eprintln!("{notice}");
    }
    // issue #1350: benchmark the mode the shipped binaries would actually
    // build for this model, so a number reported as `turbo4` is never really
    // an fp16 or fp16+turbo4 run.
    // `--mla-latent-quant` is fixed before the mode is resolved, so the mode
    // benchmarked is the one the shipped binaries build under it (#3179).
    mlxcel::cli::mla_latent_option::init_mla_latent_quant(args.turbo.mla_latent_quant)?;
    let kv_cache_mode = resolve_and_announce_kv_cache_mode(kv_cache_mode, &args.model);

    // Keep `--turbo-boundary-v` semantics identical to `mlxcel generate`.
    // This must happen before any generator/cache construction.
    args.turbo.apply_to_environment();

    let runtime = mlxcel::initialize_runtime();
    println!("Runtime device: {}", runtime.device);
    mlxcel_core::synchronize_default();
    mlxcel_core::clear_memory_cache();
    // Which buffer-cache bound this run measured under: the backend default
    // (ROCm, issue #2062), an explicit `MLXCEL_CACHE_LIMIT`, or none.
    println!(
        "[Memory] cache limit: {}",
        describe_cache_limit(runtime.cache_limit_bytes)
    );

    // Isolate the cold-load phase: reset the MLX high-water mark so the peak
    // reported right after load reflects weight loading and any repack
    // transients only (issue #693 compares direct transcode vs dense repack).
    mlxcel_core::reset_peak_memory();
    let load_start = std::time::Instant::now();
    let (model, loaded_tokenizer) =
        mlxcel::load_model(&args.model).context("failed to load model")?;
    mlxcel_core::synchronize_default();
    let load_wall = load_start.elapsed();
    let load_peak_gb = mlxcel_core::get_peak_memory() as f64 / 1e9;
    println!(
        "[Load] wall: {:.3} s  MLX peak: {load_peak_gb:.2} GB",
        load_wall.as_secs_f64()
    );
    let mut run_peak = mlxcel_core::get_peak_memory();
    print_memory_phase("after load")?;
    let tokenizer = load_tokenizer(&args.model).unwrap_or(loaded_tokenizer);
    let sampling = sampling_config(
        &args.model,
        &model,
        args.ignore_eos,
        args.temperature,
        args.top_k,
        args.top_p,
    );

    // `--prompt-tokens N` synthesizes a deterministic long prompt for prefill
    // benchmarking; otherwise the short-prompt `--prompt` path runs unchanged.
    // The closure regenerates the prepared prompt on demand so both the warmup
    // and measured passes see an identical input (long prompts are text-only;
    // any `--image` args are ignored in this mode).
    let max_context = mlxcel::read_model_context_window(&args.model);
    let make_prepared = || -> Result<PreparedPrompt> {
        if let Some(target) = args.prompt_tokens {
            let (prepared, actual) =
                prepare_long_prompt(&tokenizer, target, max_context, args.max_tokens)?;
            eprintln!(
                "[long-prompt] target={target} tokens -> using {actual} tokens \
                 (max_context={max_context:?}, reserved {} for generation)",
                args.max_tokens
            );
            Ok(prepared)
        } else {
            prepare_prompt(
                &model,
                &args.model,
                &tokenizer,
                &args.prompt,
                args.no_chat_template,
                &args.image,
            )
        }
    };

    let phase_marks = phase_marks::enabled();
    let prepared = make_prepared()?;
    // Per-phase peaks (issue #2062): reset the high-water mark at each phase
    // boundary and fold the phase peaks into `run_peak`, so the whole-run
    // figure printed at the end is unchanged while each phase is attributable.
    mlxcel_core::reset_peak_memory();
    if phase_marks {
        phase_marks::Stamp::now().print("warmup_start");
    }
    warmup(
        &model,
        &args,
        &prepared,
        args.warmup_tokens,
        &sampling,
        kv_cache_mode,
    )?;
    drop(prepared);
    run_peak = run_peak.max(mlxcel_core::get_peak_memory());
    print_memory_phase("after warmup (prefill + warmup tokens)")?;

    // Some VLM models store single-use state on the model during prepare_prompt
    // (e.g., Gemma 3n caches per_layer_inputs that the first prefill takes()
    // and Gemma 3 carries an attention-mask shape that only matches the first
    // call). The warmup pass consumes that state, so regenerate the prepared
    // prompt before the measured pass. For text-only models this is cheap; for
    // VLM it re-runs the vision encoder against now-warm MLX/Metal state.
    let prepared = make_prepared()?;
    mlxcel_core::reset_peak_memory();
    if phase_marks {
        phase_marks::Stamp::now().print("measured_start");
    }
    let (stats, measured_end) = measured(
        &model,
        &args,
        &prepared,
        args.max_tokens,
        &sampling,
        kv_cache_mode,
    )?;
    if phase_marks {
        // The generator times its decode loop itself; its start is that long
        // before the loop returned.
        let decode_ns = (stats.decode_time_ms * 1e6) as u128;
        measured_end.earlier_by(decode_ns).print("decode_start");
        measured_end.print("measured_end");
    }
    run_peak = run_peak.max(mlxcel_core::get_peak_memory());
    print_memory_phase("after measured pass")?;

    println!("[Profile Results]");
    stats.print();
    let path = match args.generation_mode {
        Some(NldGenerationMode::Diffusion) => "mir_diffusion",
        Some(NldGenerationMode::LinearSpeculative) => "mir_linear_speculative",
        _ => decode_path(&model),
    };
    println!("  Decode path:      {path}");
    // MLX allocator high-water mark for the whole run (model load + prefill +
    // decode). This is the number an OOM budget must fit, independent of how
    // much the cudaMallocAsync pool has returned to the OS (issue #672).
    println!("  MLX peak memory:  {:.2} GB", run_peak as f64 / 1e9);
    io::stdout().flush()?;

    mlxcel_core::clear_memory_cache();
    // `MLXCEL_TRACE_MLA_STATS=1`: which MLA attention path each step took.
    mlxcel_core::mla::stats::report_if_requested();
    Ok(())
}
