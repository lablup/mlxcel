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

//! Perf benchmark harness for the speculative drafter pairings shipped by
//! (sub-9).
//!
//! ## Scope today
//!
//! Captures **no-drafter baseline** throughput numbers for the four reachable
//! target models in `REACHABLE_PAIRINGS` (`models/qwen3.5-4b-4bit`,
//! `models/gemma-4-31b-it-4bit`, `models/gemma-4-12b-it-4bit`,
//! `models/qwen3.8-27b-4bit`). These numbers are the denominator of every
//! "speedup vs no-drafter" cell in
//! `docs/benchmark_results/model_tests.md::Speculative drafters` and can be
//! captured today against real on-disk checkpoints.
//!
//! ## MTP speculative path (Gemma 4 and Qwen 3.5 families)
//!
//! The `--kind mtp` path loads the target, binds the MTP drafter, drives
//! `MtpGenerator` through the target family's `MtpTarget` adapter, and
//! records the real decode tok/s + speedup vs the no-drafter baseline. Mean
//! acceptance length per verification round is emitted by the round loop's
//! tracing diagnostics (`MtpRoundDiagnostics`) during the run.
//!
//! Target selection mirrors the server burst path
//! (`src/server/batch/speculative_burst.rs`): the Gemma 4 text, VLM and
//! Unified wrappers pair with a `gemma4*_assistant` drafter (issue #154), and
//! the Qwen 3.5 text, MoE and VLM wrappers pair with a `qwen3_5_mtp` head
//! (issue #1165, Metal-only). Any other variant is reported as a row status
//! naming the loaded variant and the supported families, not as a sweep
//! abort.
//!
//! ## Scope still deferred
//!
//! The DFlash numerator (`--kind dflash`) remains deferred: it needs a public
//! way to construct the Qwen 3.5 `Qwen3NextCache` and the lazy-bind handling
//! for the published `z-lab/Qwen3.5-4B-DFlash` checkpoint (which omits
//! `embed_tokens.weight`). Until those land, the DFlash row prints a clear
//! `[DEFERRED]` note instead of a fake number.
//!
//! ## Invocation
//!
//! ```bash
//! # Baseline-only run (works today):
//! ./target/release/speculative_bench \
//!     --target models/qwen3.5-4b-4bit \
//!     --kind none \
//!     --batch 1 \
//!     --max-tokens 96 \
//!     --prompt "Explain Apple Silicon's unified memory in one short paragraph."
//!
//! # Full sweep across every pairing in `REACHABLE_PAIRINGS`. Every row runs
//! # at B=1 today; `--batch` is only recorded into the table:
//! ./target/release/speculative_bench --sweep
//! ```
//!
//! Streaming output is enabled via `eprintln!` for the progress lines, so
//! piping through `tee` (e.g. `2>&1 | tee /tmp/bench.log`) preserves the
//! per-row timings even if the harness is interrupted mid-sweep.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};

use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel::{LanguageModel, LoadedModel, SamplingConfig, initialize_runtime, load_model};
use mlxcel_core::engine::{DirectEngine, DirectRequest};
use mlxcel_core::generate::GenerationStats;
use mlxcel_core::speculative::mtp::MtpAcceptanceSummary;

/// Default 17-token prompt that matches the upstream MTP perf-table conditions
/// (https://github.com/Blaizzy/mlx-vlm/blob/main/README.md). Token count is approximate (depends on
/// the tokenizer), but the prompt structure is the same: a short instruction
/// + a moderately information-dense follow-on.
const DEFAULT_PROMPT: &str =
    "Explain Apple Silicon's unified memory architecture in one short paragraph.";

/// Default max-new-tokens cap. Matches the upstream perf-table conditions and
/// keeps each row's wall-clock under 3 minutes on M-class hardware.
const DEFAULT_MAX_TOKENS: usize = 96;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BenchKind {
    /// No-drafter baseline. The denominator of the speedup column. Always
    /// reachable today via `LanguageModel::forward`.
    None,
    /// MTP speculative path. Active for the Gemma 4 family +
    /// `gemma4*_assistant` drafter (issue #154) and the Qwen 3.5 family +
    /// `qwen3_5_mtp` head (issue #1165): records real decode tok/s + speedup
    /// vs the no-drafter baseline.
    Mtp,
    /// DFlash speculative path (Qwen 3.5 DFlash). DEFERRED: requires
    /// (a) public cache-construction API on `Qwen35Model` and (b) lazy-bind
    /// fix on `DFlashDrafter` (follow-up).
    Dflash,
}

impl std::fmt::Display for BenchKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BenchKind::None => f.write_str("none"),
            BenchKind::Mtp => f.write_str("mtp"),
            BenchKind::Dflash => f.write_str("dflash"),
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "speculative_bench",
    about = "Speculative drafter perf benchmark.",
    long_about = "Captures no-drafter baseline tok/s for the speculative \
                  target models and, with `--kind mtp`, the real MTP \
                  decode tok/s and speedup vs that baseline. Only the \
                  DFlash path (`--kind dflash`) is deferred to \
                  follow-up — see the module docs."
)]
struct Args {
    /// Path to the target model directory.
    #[arg(long, conflicts_with = "sweep")]
    target: Option<PathBuf>,

    /// Path to the drafter model directory (ignored when `--kind none`).
    #[arg(long)]
    draft: Option<PathBuf>,

    /// Speculative drafter kind. Default: `none` (baseline).
    #[arg(long, default_value = "none", value_enum)]
    kind: BenchKind,

    /// Batch size. The baseline path always runs B=1 today; this argument is
    /// recorded into the output table so a future B>1 run produces a
    /// consistent shape.
    #[arg(long, default_value_t = 1)]
    batch: usize,

    /// Max-new-tokens cap (per row).
    #[arg(long, default_value_t = DEFAULT_MAX_TOKENS)]
    max_tokens: usize,

    /// Prompt to feed the model. Defaults to a 17-token-ish instruction.
    #[arg(long, default_value = DEFAULT_PROMPT)]
    prompt: String,

    /// Block size for the speculative path (ignored when `--kind none`).
    /// Unset takes the per-pairing value in this file's own catalog, which
    /// mirrors the upstream constants: 4 for MTP, 16 for DFlash. This bench
    /// binary deliberately does NOT go through
    /// `mlxcel::cli::speculative_args::resolve_draft_block_size_for_target`,
    /// so the per-device policy of issue #1797 does not apply here and a
    /// sweep row is comparable across hosts.
    #[arg(long)]
    block_size: Option<u32>,

    /// Run the full sweep across reachable pairings and emit the Markdown
    /// table. Equivalent to `--target X --kind Y --batch B` over the
    /// catalog of pairings.
    #[arg(long, default_value_t = false)]
    sweep: bool,

    /// Comma-separated draft block sizes (K) to sweep for the speculative
    /// pairings in `--sweep` mode. Each MTP/DFlash pairing is benched once per
    /// K, overriding the pairing's default block size; baseline (no-drafter)
    /// rows are benched once (K does not apply). Default `2,4,8` matches the
    /// issue's CUDA pairing-matrix request.
    #[arg(long, default_value = "2,4,8", value_delimiter = ',')]
    k_values: Vec<u32>,
}

/// A single sweep row's result.
///
/// `decode_ms` and `generated_tokens` are recorded for diagnostic / future
/// downstream consumers (e.g. a JSON export that pairs the table cell with
/// raw timing) even though they don't appear in the rendered Markdown
/// table. Allow `dead_code` so a future refactor that adds a JSON export
/// surface doesn't need to first cleanup these fields.
#[allow(dead_code)]
struct Row {
    pairing: String,
    target_dir: PathBuf,
    kind: BenchKind,
    batch: usize,
    block_size: Option<u32>,
    /// Tok/s, or `None` when the run was deferred / skipped.
    tok_per_sec: Option<f64>,
    /// Decode wall-clock in milliseconds (excludes prefill).
    decode_ms: Option<f64>,
    /// Number of generated tokens actually emitted.
    generated_tokens: Option<usize>,
    /// Speedup vs no-drafter baseline for the same `(target, batch)`. Filled
    /// after all rows are collected.
    speedup_vs_baseline: Option<f64>,
    /// Coarse acceptance rate (accepted / proposed draft tokens) for a
    /// speculative row; `None` for baseline rows and deferred/failed runs.
    acceptance_rate: Option<f64>,
    /// Mean accepted draft tokens per speculative round; `None` for baseline
    /// rows and deferred/failed runs.
    accepted_len: Option<f64>,
    /// `None` when the row ran successfully; otherwise a short message.
    status_note: Option<String>,
}

impl Row {
    fn deferred(
        pairing: &str,
        target: &Path,
        kind: BenchKind,
        batch: usize,
        block_size: Option<u32>,
        note: &str,
    ) -> Self {
        Self {
            pairing: pairing.to_string(),
            target_dir: target.to_path_buf(),
            kind,
            batch,
            block_size,
            tok_per_sec: None,
            decode_ms: None,
            generated_tokens: None,
            speedup_vs_baseline: None,
            acceptance_rate: None,
            accepted_len: None,
            status_note: Some(note.to_string()),
        }
    }
}

/// Repository of reachable pairings, parallel to `tests/speculative_parity.rs`.
struct Pairing {
    /// Human-readable name shown in the table.
    name: &'static str,
    target_subdir: &'static str,
    /// `Some(...)` for speculative pairings; `None` for baseline-only rows.
    draft_subdir: Option<&'static str>,
    kind: BenchKind,
    /// Drafter's `block_size` config setting.
    block_size: Option<u32>,
}

const REACHABLE_PAIRINGS: &[Pairing] = &[
    // Qwen 3.5 4B family — baseline + DFlash drafter. The DFlash row is
    // reported as DEFERRED today (see `BenchKind::Dflash`); only the baseline
    // row records a number.
    Pairing {
        name: "Qwen 3.5 4B (no drafter)",
        target_subdir: "qwen3.5-4b-4bit",
        draft_subdir: None,
        kind: BenchKind::None,
        block_size: None,
    },
    Pairing {
        name: "Qwen 3.5 4B + DFlash",
        target_subdir: "qwen3.5-4b-4bit",
        draft_subdir: Some("Qwen3.5-4B-DFlash"),
        kind: BenchKind::Dflash,
        block_size: Some(16),
    },
    // Gemma 4 31B family — baseline + MTP assistant drafter.
    Pairing {
        name: "Gemma 4 31B (no drafter)",
        target_subdir: "gemma-4-31b-it-4bit",
        draft_subdir: None,
        kind: BenchKind::None,
        block_size: None,
    },
    Pairing {
        name: "Gemma 4 31B + MTP assistant",
        target_subdir: "gemma-4-31b-it-4bit",
        draft_subdir: Some("gemma-4-31b-it-assistant-bf16"),
        kind: BenchKind::Mtp,
        block_size: Some(4),
    },
    // Gemma 4 Unified 12B family — baseline + gemma4_unified_assistant drafter
    // (issue #154). This is the measured pair: the MTP row records real decode
    // tok/s + speedup vs the baseline row below.
    Pairing {
        name: "Gemma 4 Unified 12B (no drafter)",
        target_subdir: "gemma-4-12b-it-4bit",
        draft_subdir: None,
        kind: BenchKind::None,
        block_size: None,
    },
    Pairing {
        name: "Gemma 4 Unified 12B + MTP assistant",
        target_subdir: "gemma-4-12b-it-4bit",
        draft_subdir: Some("gemma-4-12b-it-assistant-4bit"),
        kind: BenchKind::Mtp,
        block_size: Some(4),
    },
    // Qwen 3.8 27B family: baseline + `qwen3_5_mtp` head (#1165). Reachable
    // since #1613 lifted the bench's Gemma-4-Unified-only target gate; the
    // target loads as a Qwen 3.5 variant and pairs with the MTP head split
    // from the same checkpoint family.
    Pairing {
        name: "Qwen 3.8 27B (no drafter)",
        target_subdir: "qwen3.8-27b-4bit",
        draft_subdir: None,
        kind: BenchKind::None,
        block_size: None,
    },
    Pairing {
        name: "Qwen 3.8 27B + MTP head",
        target_subdir: "qwen3.8-27b-4bit",
        draft_subdir: Some("qwen3.8-27b-mtp-4bit"),
        kind: BenchKind::Mtp,
        block_size: Some(4),
    },
];

/// Resolve a model directory against the canonical `models/` layout,
/// matching `tests/common::repo_model_dir`. Falls back to a sibling
/// `mlxcel-internal` checkout (`../mlxcel-internal/models/<name>`) so the
/// binary can be run from a `git worktree`-created secondary working tree
/// even though `target/` and `models/` live in the primary tree.
///
/// A third and fourth probe cover the `models/mlx/<name>` store layout
/// (#1613). Hosts that keep every checkpoint directly under `models/` are
/// unaffected because the flat probes still run first; hosts that group MLX
/// checkpoints under `models/mlx/` would otherwise resolve nothing and every
/// sweep row would fall through to the "checkpoint missing on disk" skip,
/// producing a sweep that measures nothing while reporting no error.
fn resolve_model_dir(name: &str) -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let primary = manifest_dir.join("models").join(name);
    let sibling_root = manifest_dir.parent().map(|p| p.join("mlxcel-internal"));
    let candidates = [
        Some(primary.clone()),
        sibling_root.as_ref().map(|p| p.join("models").join(name)),
        Some(manifest_dir.join("models").join("mlx").join(name)),
        sibling_root
            .as_ref()
            .map(|p| p.join("models").join("mlx").join(name)),
    ];
    for candidate in candidates.into_iter().flatten() {
        if candidate.exists() {
            return candidate;
        }
    }
    primary
}

/// Encode a prompt with a tokenizer, returning a diagnostic error instead of
/// panicking when the tokenizer rejects `--prompt`, mirroring `tokenize_prompt`
/// in `bench_decode.rs`.
fn encode_prompt(tokenizer: &MlxcelTokenizer, prompt: &str) -> Result<Vec<i32>> {
    let add_special = !tokenizer.prompt_carries_bos(prompt);
    let ids = tokenizer
        .encode(prompt, add_special)
        .map_err(|err| anyhow::anyhow!("--prompt failed to tokenize: {err}"))?;
    Ok(ids.into_iter().map(|t| t as i32).collect())
}

/// Run the no-drafter baseline against a real on-disk target. Returns the
/// decode wall-clock and the number of generated tokens so the caller can
/// fill in a `Row`.
///
/// Streaming progress is logged via `eprintln!` so the parent shell sees
/// the row finish even on long real-model runs (avoids the 600s stream
/// watchdog the orchestrator notes).
fn run_baseline(target_dir: &Path, prompt: &str, max_tokens: usize) -> Result<(f64, usize)> {
    eprintln!("[bench/baseline] Loading target from {:?}", target_dir);

    let _runtime = initialize_runtime();
    mlxcel_core::synchronize_default();
    mlxcel_core::clear_memory_cache();

    let (model, tokenizer) = load_model(target_dir).context("load_model failed")?;
    let prompt_tokens = encode_prompt(&tokenizer, prompt)?;
    eprintln!(
        "[bench/baseline] Prompt {} tokens, max_new {}",
        prompt_tokens.len(),
        max_tokens
    );

    // Warm-up: a single run to pull lazy MLX kernels onto the GPU before the
    // timed run. Upstream MLX defers Metal kernel compilation until the first
    // call; without the warm-up the first generation reports an inflated
    // decode time. Bound the warm-up to 4 new tokens so it adds negligible
    // total wall-clock.
    // The raw-completion client `mlxcel generate` runs (ADR 0007, #2176);
    // each run opens and closes its own engine sequence.
    let mut client = DirectEngine::with_default_chunk(&model);
    {
        eprintln!("[bench/baseline] Warm-up (4 tokens)...");
        client
            .run(&prompt_tokens, 4, &SamplingConfig::greedy())
            .context("baseline warm-up failed")?;
        mlxcel_core::synchronize_default();
    }

    eprintln!("[bench/baseline] Timed run starts");
    let started = Instant::now();
    let run = client
        .generate(
            &DirectRequest::text(&prompt_tokens, max_tokens, &SamplingConfig::greedy()),
            |_| true,
        )
        .context("baseline generation failed")?;
    let (tokens, stats): (Vec<i32>, GenerationStats) = (run.tokens, run.stats);
    mlxcel_core::synchronize_default();
    let elapsed = started.elapsed();
    // `DirectEngine::generate` returns only the generated tokens (not the
    // prompt prepended) in `tokens`, and `GenerationStats::generated_tokens`
    // carries the count internally. The wall-clock used for tok/s is the
    // `decode_time_ms` field of GenerationStats, which excludes the
    // prefill (matches upstream `_dflash_rounds` / `_mtp_rounds` perf
    // measurement).
    let _ = elapsed; // kept for diagnostic logging only; tok/s uses stats.decode_*
    // `gen` is a reserved Rust 2024 keyword, so we use `generated` here.
    let generated = tokens.len();
    eprintln!(
        "[bench/baseline] Done: prompt={} prefill_ms={:.1} decode_ms={:.1} \
         generated={} tok/s={:.1} (wall {:.1}s)",
        stats.prompt_tokens,
        stats.prefill_time_ms,
        stats.decode_time_ms,
        generated,
        stats.decode_tok_per_sec,
        elapsed.as_secs_f64(),
    );
    Ok((stats.decode_time_ms, generated))
}

/// MTP target families this bench can drive, named in the unsupported-variant
/// error so an operator sees which checkpoints the harness accepts instead of
/// an opaque discriminant. Kept in step with the server burst path's variant
/// gate in `src/server/batch/speculative_burst.rs`.
///
/// The variant name in that error comes from `mlxcel::model_variant_label`,
/// the same table the burst path uses. It covers the speculative-capable
/// variants and reports every other one as `other`, so the message also names
/// the target directory to identify the checkpoint.
const MTP_SUPPORTED_FAMILIES: &str = "Gemma 4 (Gemma4, Gemma4VLM, Gemma4Unified), \
     Qwen 3.5 (Qwen35, Qwen35Moe, Qwen35VLM, Qwen35MoeVLM), Qwen3.8-Flash-Next (Qwen4ExpVLM), \
     GLM-4.7-Flash (Glm4MoeLite), Mellum (Mellum) and Nemotron-H (NemotronH, NemotronHNanoOmniVLM)";

/// Whether [`run_mtp`] can build an `MtpTarget` adapter for this variant.
///
/// Checked before the drafter is loaded, the same ordering the server burst
/// path uses, and for the same reason: an unsupported target must report the
/// target problem rather than surface it later as a drafter message. Without
/// the hoist a `validate_target_compat` hidden-size mismatch fires first and
/// describes the drafter, which is not the actual fault. The match in
/// [`run_mtp`] repeats this list because it also binds the inner model; the
/// two must stay in step.
fn mtp_target_supported(model: &LoadedModel) -> bool {
    matches!(
        model,
        LoadedModel::Gemma4(_)
            | LoadedModel::Gemma4VLM(_)
            | LoadedModel::Gemma4Unified(_)
            | LoadedModel::Qwen35(_)
            | LoadedModel::Qwen35Moe(_)
            | LoadedModel::Qwen35VLM(_)
            | LoadedModel::Qwen35MoeVLM(_)
            | LoadedModel::Qwen4ExpVLM(_)
            | LoadedModel::Glm4MoeLite(_)
            | LoadedModel::Mellum(_)
            | LoadedModel::NemotronH(_)
            | LoadedModel::NemotronHNanoOmniVLM(_)
    )
}

/// Run the MTP speculative path against a real on-disk target + MTP drafter.
/// Returns the decode wall-clock (ms), the number of generated tokens and the
/// run's acceptance summary so the caller can fill in a `Row`.
///
/// Mirrors [`run_baseline`]: same runtime init, warm-up, and streaming
/// progress, but drives the MTP round loop through the target family's
/// `MtpTarget` adapter + `MtpGenerator` instead of the plain engine client.
///
/// Variant dispatch mirrors the server burst path
/// (`src/server/batch/speculative_burst.rs`): the Gemma 4 text, VLM and
/// Unified wrappers and the Qwen 3.5 text, MoE and VLM wrappers each select
/// their own adapter, and any other variant fails with a message naming the
/// loaded variant and the supported families (#1613). The drafter is bound
/// against the `LoadedModel` enum's own `LanguageModel` impl, which delegates
/// to the inner model, so only the adapter construction needs a match; the
/// timed run itself lives once in [`run_mtp_timed`].
///
/// `block_size` is the effective MTP block size (defaults to the drafter's
/// configured 4 when the caller passes `None`).
fn run_mtp(
    target_dir: &Path,
    draft_dir: &Path,
    prompt: &str,
    max_tokens: usize,
    block_size: Option<u32>,
) -> Result<(f64, usize, Option<MtpAcceptanceSummary>)> {
    use mlxcel::models::drafter_loader::load_drafter;
    use mlxcel::models::gemma4_mtp_target::{
        Gemma4MtpTargetAdapter, Gemma4UnifiedMtpTargetAdapter, Gemma4VLMtpTargetAdapter,
    };
    use mlxcel::models::glm4_moe_lite_mtp_target::Glm4MoeLiteMtpTargetAdapter;
    use mlxcel::models::mellum_mtp_target::MellumMtpTargetAdapter;
    use mlxcel::models::nemotron_h_mtp_target::NemotronHMtpTargetAdapter;
    use mlxcel::models::qwen3_5_mtp_target::{Qwen35MtpTargetAdapter, Qwen35VLMtpTargetAdapter};
    use mlxcel::models::qwen4_exp_mtp_target::Qwen4ExpMtpTargetAdapter;
    use mlxcel_core::drafter::DrafterKind;

    let block_size = block_size.unwrap_or(4) as usize;
    if block_size < 2 {
        anyhow::bail!("MTP bench: block_size={block_size} < 2 produces no draft proposals");
    }

    eprintln!(
        "[bench/mtp] Loading target from {:?} (block_size={block_size})",
        target_dir
    );

    let _runtime = initialize_runtime();
    mlxcel_core::synchronize_default();
    mlxcel_core::clear_memory_cache();

    let (model, tokenizer) = load_model(target_dir).context("load_model failed")?;

    // Qwen 3.5 MTP exactness rests on the Metal chain-parity gated-delta
    // kernel, so the server burst path declines the pairing when Metal is
    // unavailable. Mirror that here: a CUDA sweep records the reason as this
    // row's status instead of emitting a number the runtime cannot vouch for.
    if matches!(
        &model,
        LoadedModel::Qwen35(_)
            | LoadedModel::Qwen35Moe(_)
            | LoadedModel::Qwen35VLM(_)
            | LoadedModel::Qwen35MoeVLM(_)
            | LoadedModel::Qwen4ExpVLM(_)
    ) && !mlxcel_core::metal_is_available()
    {
        anyhow::bail!(
            "MTP bench: Qwen 3.5 and Qwen3.8-Flash-Next MTP require the Metal backend \
             (their temperature-0 exactness rests on the Metal gated-delta kernels); \
             target loaded as {}",
            mlxcel::model_variant_label(&model)
        );
    }

    // Reject an unsupported target before any drafter IO, so the operator sees
    // which variant loaded and which families the harness drives instead of a
    // drafter compat message about a hidden size.
    anyhow::ensure!(
        mtp_target_supported(&model),
        "MTP bench: target {} loaded as {}, which has no MTP target adapter; \
         supported families are {MTP_SUPPORTED_FAMILIES}",
        target_dir.display(),
        mlxcel::model_variant_label(&model)
    );

    // Mellum: the CLI and the server decline a pairing whose verify rollback
    // is not exact; refuse it here too, before any drafter IO, instead of
    // timing a configuration production will not run (#3900).
    if let LoadedModel::Mellum(mellum) = &model {
        mlxcel::models::mellum_mtp_drafter::check_mellum_mtp_allowed(mellum, block_size)
            .map_err(|reason| anyhow::anyhow!("MTP bench: {reason}"))?;
    }

    let prompt_tokens = encode_prompt(&tokenizer, prompt)?;
    eprintln!(
        "[bench/mtp] Prompt {} tokens, max_new {}",
        prompt_tokens.len(),
        max_tokens
    );

    // Bind against the enum's own `LanguageModel` impl, which delegates every
    // method to the inner model, so the compat guard, the bind and the
    // per-sequence release are all variant-agnostic.
    let target_lm: &dyn LanguageModel = &model;

    // Load + compat-check + bind the MTP drafter. The compat guard rejects a
    // mismatched backbone_hidden_size / vocab pairing before bind.
    eprintln!("[bench/mtp] Loading drafter from {:?}", draft_dir);
    let (mut drafter, kind) =
        load_drafter(draft_dir, Some(DrafterKind::Mtp)).context("MTP drafter load failed")?;
    anyhow::ensure!(
        kind == DrafterKind::Mtp,
        "drafter did not resolve to MTP (got {kind:?})"
    );
    drafter
        .validate_target_compat(target_lm)
        .context("MTP drafter incompatible with target")?;
    drafter.bind(target_lm).context("MTP drafter bind failed")?;

    // Only the `MtpTarget` construction is variant-specific. Gemma 4 adapters
    // take the block size because their rotating-cache buffer is armed from
    // it; the Qwen 3.5 attention caches are plain growing KVCaches, so their
    // adapters take none (same split as the burst path).
    match &model {
        LoadedModel::Gemma4(wrapper) => run_mtp_timed(
            |_seq| {
                mlxcel_core::generate::LanguageModel::reset_runtime_state(wrapper);
                Gemma4MtpTargetAdapter::fallback_with_block_size(wrapper, block_size)
            },
            drafter,
            target_lm,
            draft_dir,
            &prompt_tokens,
            max_tokens,
            block_size,
        ),
        LoadedModel::Gemma4VLM(vlm) => run_mtp_timed(
            |_seq| {
                mlxcel_core::generate::LanguageModel::reset_runtime_state(vlm);
                Gemma4VLMtpTargetAdapter::fallback_with_block_size(vlm, block_size)
            },
            drafter,
            target_lm,
            draft_dir,
            &prompt_tokens,
            max_tokens,
            block_size,
        ),
        LoadedModel::Gemma4Unified(unified) => run_mtp_timed(
            |_seq| {
                mlxcel_core::generate::LanguageModel::reset_runtime_state(unified);
                Gemma4UnifiedMtpTargetAdapter::fallback_with_block_size(unified, block_size)
            },
            drafter,
            target_lm,
            draft_dir,
            &prompt_tokens,
            max_tokens,
            block_size,
        ),
        LoadedModel::Qwen35(qwen) | LoadedModel::Qwen35Moe(qwen) => run_mtp_timed(
            // Qwen 3.5 keeps no per-sequence state in the model (its state is
            // scheduler-owned), so each timed run starts from a reset
            // fallback slot.
            |_seq| {
                mlxcel_core::generate::LanguageModel::reset_runtime_state(qwen);
                Qwen35MtpTargetAdapter::fallback(qwen)
            },
            drafter,
            target_lm,
            draft_dir,
            &prompt_tokens,
            max_tokens,
            block_size,
        ),
        LoadedModel::Qwen35VLM(vlm) | LoadedModel::Qwen35MoeVLM(vlm) => run_mtp_timed(
            |_seq| {
                mlxcel_core::generate::LanguageModel::reset_runtime_state(vlm);
                Qwen35VLMtpTargetAdapter::fallback(vlm)
            },
            drafter,
            target_lm,
            draft_dir,
            &prompt_tokens,
            max_tokens,
            block_size,
        ),
        // Qwen3.8-Flash-Next (#2880, #3327) paired with the native `qwen4_exp_mtp` head.
        LoadedModel::Qwen4ExpVLM(vlm) => run_mtp_timed(
            |_seq| {
                mlxcel_core::generate::LanguageModel::reset_runtime_state(vlm);
                Qwen4ExpMtpTargetAdapter::fallback(&vlm.text_model)
            },
            drafter,
            target_lm,
            draft_dir,
            &prompt_tokens,
            max_tokens,
            block_size,
        ),
        // GLM-4.7-Flash (#1326) paired with the `glm4_moe_lite_mtp` drafter.
        LoadedModel::Glm4MoeLite(glm) => run_mtp_timed(
            |seq| Glm4MoeLiteMtpTargetAdapter::new(glm, Some(seq)),
            drafter,
            target_lm,
            draft_dir,
            &prompt_tokens,
            max_tokens,
            block_size,
        ),
        // Mellum (#3263) paired with its bundled `mtp.*` head; each run
        // starts from a reset fallback slot (the state is scheduler-owned).
        LoadedModel::Mellum(mellum) => run_mtp_timed(
            |_seq| {
                mlxcel_core::generate::LanguageModel::reset_runtime_state(mellum);
                MellumMtpTargetAdapter::fallback(mellum)
            },
            drafter,
            target_lm,
            draft_dir,
            &prompt_tokens,
            max_tokens,
            block_size,
        ),
        // Nemotron-H (#3260) paired with its bundled `nemotron_h_mtp` head.
        LoadedModel::NemotronH(nemotron) => run_mtp_timed(
            |_seq| {
                mlxcel_core::generate::LanguageModel::reset_runtime_state(nemotron);
                NemotronHMtpTargetAdapter::fallback(nemotron)
            },
            drafter,
            target_lm,
            draft_dir,
            &prompt_tokens,
            max_tokens,
            block_size,
        ),
        LoadedModel::NemotronHNanoOmniVLM(vlm) => run_mtp_timed(
            |_seq| {
                mlxcel_core::generate::LanguageModel::reset_runtime_state(vlm);
                NemotronHMtpTargetAdapter::fallback_vl(vlm)
            },
            drafter,
            target_lm,
            draft_dir,
            &prompt_tokens,
            max_tokens,
            block_size,
        ),
        // Unreachable while `mtp_target_supported` above covers the same
        // list; kept so a variant added to one place and not the other fails
        // with the same operator-facing message rather than a panic.
        other => anyhow::bail!(
            "MTP bench: target {} loaded as {}, which has no MTP target adapter; \
             supported families are {MTP_SUPPORTED_FAMILIES}",
            target_dir.display(),
            mlxcel::model_variant_label(other)
        ),
    }
}

/// Warm-up burst + timed MTP run for one already-bound target adapter.
///
/// `MtpGenerator` is generic over `MtpTarget`, so the warm-up, the timed
/// generate, the acceptance capture and the per-sequence release live here
/// once and every `LoadedModel` arm in [`run_mtp`] calls it with its own
/// adapter constructor instead of carrying a copy of the body (#1613).
///
/// `make_adapter` is invoked twice with two distinct sequence ids, once for
/// the warm-up and once for the timed run, so the timed run never inherits
/// the warm-up's per-sequence cache state.
fn run_mtp_timed<T, F>(
    make_adapter: F,
    drafter: Box<dyn mlxcel_core::drafter::Drafter>,
    target_lm: &dyn LanguageModel,
    draft_dir: &Path,
    prompt_tokens: &[i32],
    max_tokens: usize,
    block_size: usize,
) -> Result<(f64, usize, Option<MtpAcceptanceSummary>)>
where
    T: mlxcel_core::speculative::mtp::MtpTarget,
    F: Fn(mlxcel_core::cache::SequenceId) -> T,
{
    use std::sync::atomic::AtomicBool;

    use mlxcel::models::drafter_loader::load_drafter;
    use mlxcel_core::drafter::DrafterKind;
    use mlxcel_core::sampling::LogprobsConfig;
    use mlxcel_core::speculative::mtp::MtpGenerator;

    let sampling = SamplingConfig::greedy();
    let logprobs = LogprobsConfig::default();
    let cancel = AtomicBool::new(false);

    // Warm-up: a single short MTP burst pulls lazy MLX kernels onto the GPU
    // before the timed run (same rationale as the baseline warm-up). A fresh
    // drafter + generator is used so the timed run starts from a clean state.
    {
        eprintln!("[bench/mtp] Warm-up (4 tokens)...");
        let (mut warm_drafter, _) =
            load_drafter(draft_dir, Some(DrafterKind::Mtp)).context("warm-up drafter load")?;
        warm_drafter
            .bind(target_lm)
            .context("warm-up drafter bind")?;
        let warm_seq = mlxcel_core::cache::SequenceId::from_raw(99_000);
        let mut warm_gen = MtpGenerator::new(make_adapter(warm_seq), warm_drafter, block_size);
        let _ = warm_gen.generate(prompt_tokens, 4, &sampling, &[], &cancel, &logprobs);
        target_lm.release_sequence_state_by_id(warm_seq);
        mlxcel_core::synchronize_default();
    }

    eprintln!("[bench/mtp] Timed run starts");
    let seq_id = mlxcel_core::cache::SequenceId::from_raw(99_001);
    let mut generator = MtpGenerator::new(make_adapter(seq_id), drafter, block_size);
    let started = Instant::now();
    let (tokens, _logprobs, stats) = generator.generate(
        prompt_tokens,
        max_tokens,
        &sampling,
        &[],
        &cancel,
        &logprobs,
    );
    mlxcel_core::synchronize_default();
    let elapsed = started.elapsed();
    // Capture the coarse acceptance + latency summary before the generator is
    // dropped. `None` when no speculative round ran (immediate EOS or
    // max_tokens == 1), in which case the pairing produced no acceptance
    // signal. The mean accepted length per round is
    // `accepted_draft_tokens / rounds`.
    let acceptance = generator.last_acceptance();
    target_lm.release_sequence_state_by_id(seq_id);

    let generated = tokens.len();
    let (acc_rate, acc_len, rounds) = acceptance
        .map(|s| (s.acceptance_rate(), summary_accepted_len(&s), s.rounds))
        .unwrap_or((0.0, 0.0, 0));
    eprintln!(
        "[bench/mtp] Done: prompt={} prefill_ms={:.1} decode_ms={:.1} \
         generated={} tok/s={:.1} (wall {:.1}s) rounds={} \
         acceptance_rate={:.3} mean_accepted_len={:.2}",
        stats.prompt_tokens,
        stats.prefill_time_ms,
        stats.decode_time_ms,
        generated,
        stats.decode_tok_per_sec,
        elapsed.as_secs_f64(),
        rounds,
        acc_rate,
        acc_len,
    );
    Ok((stats.decode_time_ms, generated, acceptance))
}

/// Mean accepted draft tokens per speculative round for a summary
/// (`accepted_draft_tokens / rounds`, 0 when no round ran).
fn summary_accepted_len(s: &MtpAcceptanceSummary) -> f64 {
    if s.rounds == 0 {
        0.0
    } else {
        s.accepted_draft_tokens as f64 / s.rounds as f64
    }
}

/// Render a Markdown perf table from the collected rows. Output goes to
/// stdout; the parent script captures this and pastes it into
/// `docs/benchmark_results/model_tests.md`.
fn print_markdown_table(rows: &[Row]) {
    println!();
    println!("### Speculative drafter perf table");
    println!();
    println!(
        "| Pairing | Kind | B | K (block_size) | tok/s | speedup vs no-drafter | acceptance rate | mean accepted len | status |"
    );
    println!(
        "|---------|------|---|----------------|-------|------------------------|-----------------|-------------------|--------|"
    );
    for row in rows {
        let tok_s_cell = match row.tok_per_sec {
            Some(t) => format!("{t:.1}"),
            None => "—".to_string(),
        };
        let speedup_cell = match row.speedup_vs_baseline {
            Some(s) => format!("{s:.2}×"),
            None => "—".to_string(),
        };
        let block_cell = match row.block_size {
            Some(b) => b.to_string(),
            None => "—".to_string(),
        };
        let acc_rate_cell = match row.acceptance_rate {
            Some(a) => format!("{:.1}%", a * 100.0),
            None => "—".to_string(),
        };
        let acc_len_cell = match row.accepted_len {
            Some(a) => format!("{a:.2}"),
            None => "—".to_string(),
        };
        let status_cell = row.status_note.as_deref().unwrap_or("ok").to_string();
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            row.pairing,
            row.kind,
            row.batch,
            block_cell,
            tok_s_cell,
            speedup_cell,
            acc_rate_cell,
            acc_len_cell,
            status_cell,
        );
    }
    println!();
    println!("Note: MTP rows (Gemma 4 + gemma4*_assistant, Qwen 3.5 + qwen3_5_mtp) are");
    println!("real decode numbers captured on the host this binary ran on; the speedup");
    println!("column is MTP tok/s ÷ the matching no-drafter baseline; acceptance rate");
    println!("and mean accepted length come from the run's MtpAcceptanceSummary. The");
    println!("DFlash row remains deferred, see `docs/benchmark_results/model_tests.md`.");
}

/// Fill in `speedup_vs_baseline` for every row against the matching
/// `(target, batch)` baseline row, when both numerator and denominator are
/// available.
fn compute_speedups(rows: &mut [Row]) {
    // Build an index of baseline tok/s by (target_dir, batch).
    let baseline: std::collections::HashMap<(PathBuf, usize), f64> = rows
        .iter()
        .filter_map(|r| {
            if matches!(r.kind, BenchKind::None) {
                r.tok_per_sec.map(|t| ((r.target_dir.clone(), r.batch), t))
            } else {
                None
            }
        })
        .collect();
    for row in rows.iter_mut() {
        if matches!(row.kind, BenchKind::None) {
            // Baseline rows have speedup 1.00× by definition; render that
            // explicitly so the table cell is never empty for a successful
            // baseline.
            if row.tok_per_sec.is_some() {
                row.speedup_vs_baseline = Some(1.0);
            }
            continue;
        }
        let key = (row.target_dir.clone(), row.batch);
        if let (Some(this), Some(&base)) = (row.tok_per_sec, baseline.get(&key))
            && base > 0.0
        {
            row.speedup_vs_baseline = Some(this / base);
        }
    }
}

/// Build a `Row` for a single pairing using the supplied prompt + max_tokens.
fn bench_one_pairing(p: &Pairing, prompt: &str, batch: usize, max_tokens: usize) -> Row {
    let target_path = resolve_model_dir(p.target_subdir);
    if !target_path.exists() {
        return Row::deferred(
            p.name,
            &target_path,
            p.kind,
            batch,
            p.block_size,
            "target checkpoint missing on disk",
        );
    }

    // Speculative pairings still need their drafter directory on disk for
    // the eventual end-to-end run; report missing drafter as DEFERRED with
    // the dedicated note so the table makes the limitation visible.
    if let Some(draft_sub) = p.draft_subdir {
        let draft_path = resolve_model_dir(draft_sub);
        if !draft_path.exists() {
            return Row::deferred(
                p.name,
                &target_path,
                p.kind,
                batch,
                p.block_size,
                "drafter checkpoint missing on disk",
            );
        }
    }

    match p.kind {
        BenchKind::None => match run_baseline(&target_path, prompt, max_tokens) {
            Ok((decode_ms, generated)) => Row {
                pairing: p.name.to_string(),
                target_dir: target_path,
                kind: p.kind,
                batch,
                block_size: p.block_size,
                tok_per_sec: if decode_ms > 0.0 {
                    Some(generated as f64 / (decode_ms / 1000.0))
                } else {
                    None
                },
                decode_ms: Some(decode_ms),
                generated_tokens: Some(generated),
                speedup_vs_baseline: None,
                acceptance_rate: None,
                accepted_len: None,
                status_note: None,
            },
            Err(e) => Row::deferred(
                p.name,
                &target_path,
                p.kind,
                batch,
                p.block_size,
                &format!("baseline run failed: {e}"),
            ),
        },
        BenchKind::Mtp => {
            // The MTP path needs the drafter directory; report missing
            // drafter as DEFERRED (already handled above, but a None
            // draft_subdir is a config error worth a clear note).
            let Some(draft_sub) = p.draft_subdir else {
                return Row::deferred(
                    p.name,
                    &target_path,
                    p.kind,
                    batch,
                    p.block_size,
                    "MTP pairing missing draft_subdir",
                );
            };
            let draft_path = resolve_model_dir(draft_sub);
            match run_mtp(&target_path, &draft_path, prompt, max_tokens, p.block_size) {
                Ok((decode_ms, generated, acceptance)) => Row {
                    pairing: p.name.to_string(),
                    target_dir: target_path,
                    kind: p.kind,
                    batch,
                    block_size: p.block_size,
                    tok_per_sec: if decode_ms > 0.0 {
                        Some(generated as f64 / (decode_ms / 1000.0))
                    } else {
                        None
                    },
                    decode_ms: Some(decode_ms),
                    generated_tokens: Some(generated),
                    speedup_vs_baseline: None,
                    acceptance_rate: acceptance.map(|s| s.acceptance_rate()),
                    accepted_len: acceptance.map(|s| summary_accepted_len(&s)),
                    status_note: None,
                },
                Err(e) => Row::deferred(
                    p.name,
                    &target_path,
                    p.kind,
                    batch,
                    p.block_size,
                    &format!("MTP run failed: {e}"),
                ),
            }
        }
        BenchKind::Dflash => Row::deferred(
            p.name,
            &target_path,
            p.kind,
            batch,
            p.block_size,
            "DEFERRED — DFlash loader + public Qwen3NextCache API",
        ),
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    // These binaries take no `--mla-latent-quant` flag but load MLA models,
    // so fix the option from `MLXCEL_MLA_LATENT_QUANT` before anything
    // resolves a KV cache mode; a bad value is a startup error (issue #3179).
    mlxcel::cli::mla_latent_option::init_mla_latent_quant(None)?;

    // On a CUDA build, raise MLX_CUDA_GRAPH_CACHE_SIZE before any model load
    // or MLX op so a long-lived speculative sweep (many distinct draft/verify
    // graph shapes across pairings and K values) does not abort on MLX's
    // fatal "Cache thrashing" throw at the default capacity (#818). This is
    // the canonical workload that surfaced the bug. No-op off CUDA; an
    // explicit MLX_CUDA_GRAPH_CACHE_SIZE always wins.
    mlxcel_core::hardware::apply_cuda_graph_cache_default();
    // Same class of abort for the cuDNN SDPA plan cache, which prefill shape
    // diversity alone can cross (#1799). Same contract: CUDA only, env wins.
    mlxcel_core::hardware::apply_cuda_sdpa_cache_default();
    // Match the production binaries' GB10 graph budget default (#1798).
    // Same contract: gated on the compute capability, per-variable env wins.
    mlxcel_core::hardware::apply_cuda_graph_budget_default(args.target.as_deref());

    let mut rows: Vec<Row> = Vec::new();
    if args.sweep {
        eprintln!(
            "[bench] Sweep mode: benching {} pairings at B=1 with max_tokens={}",
            REACHABLE_PAIRINGS.len(),
            args.max_tokens,
        );
        for p in REACHABLE_PAIRINGS {
            // Baseline (no-drafter) rows are benched once; K does not apply.
            // Speculative pairings are benched once per requested K so the
            // matrix carries the acceptance/speedup envelope across
            // K ∈ {2, 4, 8} (issue #638). The K override replaces the
            // pairing's default block size.
            if matches!(p.kind, BenchKind::None) {
                let row = bench_one_pairing(p, &args.prompt, args.batch, args.max_tokens);
                eprintln!(
                    "[bench] Finished pairing: {} -> tok/s={:?} status={:?}",
                    row.pairing, row.tok_per_sec, row.status_note,
                );
                rows.push(row);
                continue;
            }
            for &k in &args.k_values {
                let pairing_k = Pairing {
                    name: p.name,
                    target_subdir: p.target_subdir,
                    draft_subdir: p.draft_subdir,
                    kind: p.kind,
                    block_size: Some(k),
                };
                let mut row =
                    bench_one_pairing(&pairing_k, &args.prompt, args.batch, args.max_tokens);
                // Distinguish the per-K rows in the rendered table.
                row.pairing = format!("{} (K={k})", p.name);
                eprintln!(
                    "[bench] Finished pairing: {} -> tok/s={:?} status={:?}",
                    row.pairing, row.tok_per_sec, row.status_note,
                );
                rows.push(row);
            }
        }
    } else {
        let target = args
            .target
            .as_deref()
            .context("--target is required when --sweep is not set")?
            .to_path_buf();
        let target_file_name = target.file_name().with_context(|| {
            format!(
                "--target must name a model directory, got {}",
                target.display()
            )
        })?;
        let pairing_name = format!("{} ({})", target.display(), args.kind);
        let synthetic = Pairing {
            name: Box::leak(pairing_name.into_boxed_str()),
            target_subdir: Box::leak(
                target_file_name
                    .to_string_lossy()
                    .into_owned()
                    .into_boxed_str(),
            ),
            draft_subdir: args
                .draft
                .as_ref()
                .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()))
                .map(|s| -> &'static str { Box::leak(s.into_boxed_str()) }),
            kind: args.kind,
            block_size: args.block_size,
        };
        // The synthetic pairing references the canonical layout via
        // `resolve_model_dir`; pass the explicit `--target` directly so an
        // operator who points at a non-canonical path is honored.
        let row = if synthetic.target_subdir == target_file_name.to_string_lossy() {
            // Default canonical path; fall back to `bench_one_pairing` which
            // re-resolves via `resolve_model_dir`.
            bench_one_pairing(&synthetic, &args.prompt, args.batch, args.max_tokens)
        } else {
            // Operator passed an absolute path that does not match the
            // canonical `models/<name>` layout; honor it directly.
            match args.kind {
                BenchKind::None => match run_baseline(&target, &args.prompt, args.max_tokens) {
                    Ok((decode_ms, generated)) => Row {
                        pairing: synthetic.name.to_string(),
                        target_dir: target.clone(),
                        kind: args.kind,
                        batch: args.batch,
                        block_size: args.block_size,
                        tok_per_sec: if decode_ms > 0.0 {
                            Some(generated as f64 / (decode_ms / 1000.0))
                        } else {
                            None
                        },
                        decode_ms: Some(decode_ms),
                        generated_tokens: Some(generated),
                        speedup_vs_baseline: None,
                        acceptance_rate: None,
                        accepted_len: None,
                        status_note: None,
                    },
                    Err(e) => Row::deferred(
                        synthetic.name,
                        &target,
                        args.kind,
                        args.batch,
                        args.block_size,
                        &format!("baseline run failed: {e}"),
                    ),
                },
                BenchKind::Mtp => match args.draft.as_deref() {
                    Some(draft) => match run_mtp(
                        &target,
                        draft,
                        &args.prompt,
                        args.max_tokens,
                        args.block_size,
                    ) {
                        Ok((decode_ms, generated, acceptance)) => Row {
                            pairing: synthetic.name.to_string(),
                            target_dir: target.clone(),
                            kind: args.kind,
                            batch: args.batch,
                            block_size: args.block_size,
                            tok_per_sec: if decode_ms > 0.0 {
                                Some(generated as f64 / (decode_ms / 1000.0))
                            } else {
                                None
                            },
                            decode_ms: Some(decode_ms),
                            generated_tokens: Some(generated),
                            speedup_vs_baseline: None,
                            acceptance_rate: acceptance.map(|s| s.acceptance_rate()),
                            accepted_len: acceptance.map(|s| summary_accepted_len(&s)),
                            status_note: None,
                        },
                        Err(e) => Row::deferred(
                            synthetic.name,
                            &target,
                            args.kind,
                            args.batch,
                            args.block_size,
                            &format!("MTP run failed: {e}"),
                        ),
                    },
                    None => Row::deferred(
                        synthetic.name,
                        &target,
                        args.kind,
                        args.batch,
                        args.block_size,
                        "MTP run requires --draft <drafter-dir>",
                    ),
                },
                BenchKind::Dflash => Row::deferred(
                    synthetic.name,
                    &target,
                    args.kind,
                    args.batch,
                    args.block_size,
                    "DEFERRED — DFlash loader + public Qwen3NextCache API",
                ),
            }
        };
        rows.push(row);
    }

    compute_speedups(&mut rows);
    print_markdown_table(&rows);
    Ok(())
}
