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

//! TurboQuant KV-cache CLI flag group.
//!
//! This module owns the single canonical clap definition for all
//! TurboQuant-family KV-cache options. Every mlxcel binary that exposes a
//! generation surface flattens [`TurboKvCacheArgs`] via
//! `#[command(flatten)]`, which means:
//!
//! - The user-visible `--help` text is identical across `mlxcel generate`,
//!   `mlxcel serve`, and `mlxcel-server`.
//! - Adding, renaming, or extending a flag only requires editing this file.
//! - The shared resolution helpers ([`resolve_kv_cache_mode`],
//!   [`env_fallback_cache_type_k`], [`env_fallback_cache_type_v`]) live
//!   alongside the flag definitions, eliminating drift between the
//!   binary entry points.
//!
//! Used by: mlxcel generate, mlxcel serve, mlxcel-server.
//!
//! See `docs/turbo-kv-cache.md` for the operator-facing reference.

use std::path::Path;

use crate::server::StartupNotice;
use clap::Args;
use mlxcel_core::cache::KVCacheMode;
use mlxcel_core::cache::turbo::resolve_kv_cache_mode_for_model;

/// Shared TurboQuant KV-cache flag group.
///
/// Flattened into the clap `Args` struct of every binary that exposes a
/// generation surface. The four flags below MUST stay in sync across all
/// callers; see the integration test `tests/cli_help_consistency.rs`.
#[derive(Args, Debug, Clone, Default)]
#[command(next_help_heading = "KV Cache (TurboQuant) Options")]
pub struct TurboKvCacheArgs {
    /// K-side KV cache quantization type.
    ///
    /// Accepted values:
    ///   fp16 / f16         Standard half-precision storage (default, no overhead).
    ///   int8               Per-token INT8 absmax quantization. ~50% KV memory
    ///                      savings with small per-token quantization error.
    ///                      On DeepSeek V2 under absorbed MLA decode it stores
    ///                      the latent as affine group-64 8-bit instead (672
    ///                      against 1152 bytes per token per layer on V2-Lite).
    ///   fp16+turbo4        Asymmetric Fp16-K + Turbo4-V (alias: turbo4-asym).
    ///                      K side stays FP16; V side uses 4-bit PolarQuant
    ///                      with Walsh-Hadamard rotation. ~26% net KV savings
    ///                      at long context with negligible quality loss on
    ///                      Q4_K_M dense weights.
    ///   fp16+turbo3        Asymmetric Fp16-K + Turbo3-V (alias: turbo3-asym).
    ///                      V side uses a 3-bit codebook for ~5.1x total KV
    ///                      savings at slightly higher V reconstruction error.
    ///                      Symmetric Turbo3 is not offered.
    ///   turbo4             Symmetric Turbo4-K + Turbo4-V (alias: turbo4-sym).
    ///                      Allowlisted dense models only; non-allowlisted
    ///                      models fall back to turbo4-asym. ~73% net KV
    ///                      savings.
    ///   turbo4-delegated   Hot/cold split on top of fp16+turbo4. FP16 hot
    ///                      tail + packed turbo cold body. Targets >= 97% of
    ///                      FP16 decode speed at 4K and >= 95% at 16K on
    ///                      M5 Max.
    ///   q4                 4-bit K and V, groups of 32, fp16 scale
    ///                      and zero point (alias: q4_gs32). Pass it on both
    ///                      sides. Muse Glimmer global layers only; sliding
    ///                      layers stay fp16 and other families use fp16.
    ///
    /// When only one of --cache-type-k / --cache-type-v is specified, the
    /// other side defaults to fp16. Takes precedence over --kv-cache-mode
    /// when both are supplied (a warning is emitted). Unsupported K/V
    /// combinations are rejected at startup with a clear error.
    ///
    /// Also read from LLAMA_ARG_CACHE_TYPE_K.
    #[arg(
        long = "cache-type-k",
        env = "LLAMA_ARG_CACHE_TYPE_K",
        value_name = "TYPE",
        verbatim_doc_comment
    )]
    pub cache_type_k: Option<String>,

    /// V-side KV cache quantization type.
    ///
    /// Accepts the same value set as --cache-type-k. When only one of
    /// --cache-type-k / --cache-type-v is specified, the other side defaults
    /// to fp16. Takes precedence over --kv-cache-mode when both are supplied.
    ///
    /// Also read from LLAMA_ARG_CACHE_TYPE_V.
    #[arg(
        long = "cache-type-v",
        env = "LLAMA_ARG_CACHE_TYPE_V",
        value_name = "TYPE"
    )]
    pub cache_type_v: Option<String>,

    /// KV cache mode shorthand (legacy; prefer --cache-type-k / --cache-type-v).
    ///
    /// Sets both K and V to the same mode. Accepted values: fp16 (default),
    /// int8, fp16+turbo4 (alias turbo4-asym), fp16+turbo3 (alias
    /// turbo3-asym / turbo3), turbo4 (alias turbo4-sym), turbo4-delegated,
    /// q4 (alias q4_gs32).
    ///
    /// q4 stores K and V as 4 bits with groups of 32 and an fp16
    /// scale and zero point per group, about 31% of the fp16 bytes. Only Muse
    /// Glimmer takes it, on its global (full-attention) layers; its sliding
    /// layers stay fp16, and Glimmer 1.5 stores its global layers this way
    /// by default. Other families fall back to fp16 with a warning.
    ///
    /// When --cache-type-k or --cache-type-v are also supplied, the split
    /// flags win and this flag is ignored (with a warning).
    #[arg(long = "kv-cache-mode", value_name = "MODE")]
    pub kv_cache_mode: Option<String>,

    /// Experimental: precision of the MLA latent cache (DeepSeek V2/V3/V3.2,
    /// Kimi, Youtu, GLM-4.7-Flash, GLM-5, LongCat).
    ///
    /// Accepted values:
    ///   auto   Default. int8 stores the affine 8-bit latent on the families
    ///          that passed the quality gate; the others keep fp16.
    ///   fp16   Keep the latent fp16 even under --kv-cache-mode int8.
    ///   int8   Store the latent as affine group-64 8-bit on every MLA family,
    ///          including the ones the gate keeps at fp16 (GLM-4.7-Flash,
    ///          DeepSeek V3.2, GLM-5).
    ///   int4   Store the latent as affine group-64 4-bit (416 against 672
    ///          int8 and 1152 fp16 bytes per token per layer at rank 512). It
    ///          always decodes on the composed path, never the fused Metal
    ///          kernel. A DSA indexer key stays int8.
    ///
    /// An explicit value wins over the latent precision --kv-cache-mode or
    /// --kv-bits implies and prints the measured quality result at startup.
    /// It is ignored, with a warning, on a model with no MLA latent cache.
    ///
    /// Also read from MLXCEL_MLA_LATENT_QUANT; the CLI flag wins.
    #[arg(
        long = "mla-latent-quant",
        value_name = "PRECISION",
        value_parser = crate::cli::mla_latent_option::parse_mla_latent_quant_arg,
        verbatim_doc_comment
    )]
    pub mla_latent_quant: Option<mlxcel_core::mla::MlaLatentQuant>,

    /// Number of boundary transformer layers to keep at higher precision when
    /// a Turbo4* KV cache mode is active.
    ///
    /// The first N and last N V layers contribute disproportionately to
    /// quality loss under aggressive V quantization. Keeping them at FP16
    /// recovers a large fraction of the perplexity gap at zero speed cost.
    ///
    /// 0 disables the policy entirely. The count is clamped to
    /// min(value, n_layers / 2) so a too-large value on a shallow model
    /// degrades gracefully into "every layer FP16". Inert when the resolved
    /// KV cache mode is fp16 or int8.
    ///
    /// Equivalent to setting MLXCEL_KV_BOUNDARY_V_LAYERS in the environment;
    /// the CLI flag wins when both are present.
    #[arg(long = "turbo-boundary-v", value_name = "COUNT")]
    pub turbo_boundary_v: Option<i32>,
}

impl TurboKvCacheArgs {
    /// Wire the resolved boundary-V count into the process environment so
    /// `mlxcel-core` picks it up at first cache instantiation.
    ///
    /// `mlxcel-core` reads `MLXCEL_KV_BOUNDARY_V_LAYERS` (constant
    /// [`mlxcel_core::cache::turbo::BOUNDARY_V_ENV`]) inside
    /// `boundary_v_layers_from_env()` when constructing the per-layer KV
    /// cache table. The CLI flag is just a more discoverable spelling of
    /// that env var; this helper performs the translation. Clamping against
    /// `n_layers / 2` and the negative-input "treat as 0" rule are enforced
    /// downstream by `mlxcel_core::cache::turbo::resolve_boundary_count` and
    /// `parse_boundary_v_str`. The CLI surface forwards the raw integer
    /// verbatim and lets the runtime own the validation contract.
    ///
    /// Both `mlxcel serve` and `mlxcel-server` accept the flag indirectly
    /// through this helper; `mlxcel generate` already calls it in the
    /// startup path. When `turbo_boundary_v` is `None` this is a no-op (the
    /// process environment is left untouched, so any caller-set
    /// `MLXCEL_KV_BOUNDARY_V_LAYERS` continues to win).
    ///
    /// SAFETY: this function calls `set_native_var`, which is
    /// process-global and is not thread-safe with concurrent `getenv` from
    /// other threads (Rust 1.84 marks it `unsafe` for that reason). It MUST
    /// be invoked while:
    ///
    /// 1. No `mlxcel-core` generator, server worker, or MLX background
    ///    stream has been constructed yet   those read
    ///    `MLXCEL_KV_BOUNDARY_V_LAYERS` at first cache instantiation; AND
    /// 2. No other thread is concurrently reading the process environment.
    ///
    /// On the `mlxcel generate` path the caller is fully synchronous, so
    /// (2) is trivially satisfied. On the `mlxcel serve` / `mlxcel-server`
    /// paths the `#[tokio::main]` runtime has already been built (its
    /// worker threads are spawned but parked, with no tasks scheduled
    /// yet), and the only env reads that follow run on the same thread
    /// that called `set_var`. Future refactors that spawn tasks before
    /// this call site, or that read env from spawned tasks during
    /// pre-startup, must keep the write upstream of the runtime
    /// bring-up   or switch to a typed config rather than a process env
    /// var.
    pub fn apply_to_environment(&self) {
        if let Some(boundary) = self.turbo_boundary_v {
            // SAFETY: see the function-level SAFETY comment for the full
            // precondition. The env var name is a fixed compile-time
            // constant from mlxcel_core, eliminating any chance of
            // writing to the wrong key.
            unsafe {
                mlxcel_core::native_env::set_native_var(
                    mlxcel_core::cache::turbo::BOUNDARY_V_ENV,
                    boundary.to_string(),
                );
            }
        }
    }
}

// ── KV cache type split flags ────────────────────────────────────
// (Comment kept in non-doc form for code-archeology only; the user-facing
// help text intentionally omits closed-repo issue numbers.)

/// The warning for a start that sets both the split `--cache-type-k` /
/// `--cache-type-v` flags and the legacy `--kv-cache-mode`, where the split
/// flags win. `None` when at most one of the two spellings was used.
///
/// [`resolve_kv_cache_mode`] does not log it: the server resolves the mode
/// before a tracing subscriber exists and carries this line as a startup
/// notice (#2697, #2722), and the other callers log it themselves.
pub fn kv_cache_mode_precedence_notice(
    cache_type_k: Option<&str>,
    cache_type_v: Option<&str>,
    kv_cache_mode_legacy: Option<&str>,
) -> Option<String> {
    let have_split = cache_type_k.is_some() || cache_type_v.is_some();
    (have_split && kv_cache_mode_legacy.is_some()).then(|| {
        "--cache-type-k/--cache-type-v and --kv-cache-mode are both set; \
         --cache-type-k/--cache-type-v take precedence (use one or the other)"
            .to_string()
    })
}

/// Log [`kv_cache_mode_precedence_notice`] through `tracing` when it applies.
///
/// For the CLI entry points that resolve the KV cache mode after their
/// subscriber exists (`generate`, `inspect`, the in-process CLI server). The
/// server must not call this: it resolves the mode before a subscriber exists
/// and carries the line as a startup notice instead (#2722).
pub fn log_kv_cache_mode_precedence_notice(
    cache_type_k: Option<&str>,
    cache_type_v: Option<&str>,
    kv_cache_mode_legacy: Option<&str>,
) {
    if let Some(notice) =
        kv_cache_mode_precedence_notice(cache_type_k, cache_type_v, kv_cache_mode_legacy)
    {
        tracing::warn!("{notice}");
    }
}

/// Supported K/V combinations and their corresponding `KVCacheMode`.
///
/// | K      | V                    | Mode              |
/// |--------|----------------------|-------------------|
/// | fp16   | fp16                 | `Fp16`            |
/// | int8   | int8                 | `Int8`            |
/// | fp16   | turbo4 / turbo4-asym | `Turbo4Asym`      |
/// | turbo4 | turbo4               | `Turbo4`          |
/// | fp16   | turbo4-delegated     | `Turbo4Delegated` |
/// | fp16   | turbo3 / turbo3-asym | `Turbo3Asym`      |
/// | fp8    | fp8                  | `Fp8E4m3`         |
///
/// `fp8` (alias `fp8_e4m3`) stores the server's paged KV pool as FP8 E4M3
/// (issue #3666). K and V must both be fp8 or neither: a mixed pair is an
/// error naming both values.
///
/// Any other combination returns an error with a description of valid pairs.
pub fn resolve_kv_cache_mode(
    cache_type_k: Option<&str>,
    cache_type_v: Option<&str>,
    kv_cache_mode_legacy: Option<&str>,
) -> Result<KVCacheMode, String> {
    let have_split = cache_type_k.is_some() || cache_type_v.is_some();

    if have_split {
        // Resolve each side, defaulting the unspecified side to fp16.
        let k_str = cache_type_k.unwrap_or("fp16");
        let v_str = cache_type_v.unwrap_or("fp16");

        let k_mode =
            parse_split_cache_type(k_str).map_err(|_| cache_type_error("--cache-type-k", k_str))?;
        let v_mode =
            parse_split_cache_type(v_str).map_err(|_| cache_type_error("--cache-type-v", v_str))?;

        return map_kv_modes_to_cache_mode(k_mode, v_mode);
    }

    if let Some(legacy) = kv_cache_mode_legacy {
        return legacy
            .parse::<KVCacheMode>()
            .map_err(|_| format!("unrecognised --kv-cache-mode value \"{legacy}\""));
    }

    // Default: FP16 (bit-exact baseline).
    Ok(KVCacheMode::Fp16)
}

/// Parse one split cache type, including llama.cpp's exact `f16` spelling for
/// unquantized FP16 storage. GGML quantizer names are deliberately not
/// translated here: accepting `q8_0` or `q4_0` as a mathematically different
/// mlxcel mode would make a deployment appear compatible while changing its
/// cache arithmetic.
fn parse_split_cache_type(value: &str) -> Result<KVCacheMode, ()> {
    if value.eq_ignore_ascii_case("f16") {
        return Ok(KVCacheMode::Fp16);
    }
    value.parse::<KVCacheMode>().map_err(|_| ())
}

/// b10621's quantized KV cache types.
///
/// From its `kv_cache_types` table
/// (<https://github.com/ggml-org/llama.cpp/blob/c1d0e7a004015f23bc0233470b747b596f29b264/common/arg.cpp>).
/// `--cache-type-k`'s help advertises `f32, f16, bf16, q8_0, q4_0, q4_1,
/// iq4_nl, q5_0, q5_1`; these are the quantizers among them.
const GGML_KV_QUANTIZERS: [&str; 6] = ["q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"];

/// b10621's unquantized KV cache types other than `f16`.
///
/// `GGML_TYPE_F32` and `GGML_TYPE_BF16` are plain float types, not quantizers,
/// so they are refused for a different reason and get their own sentence.
const GGML_KV_FLOAT_TYPES: [&str; 2] = ["f32", "bf16"];

/// Build the rejection for an unrecognized `--cache-type-k` / `--cache-type-v`
/// value (issue #1445).
///
/// The two vocabularies overlap on exactly one spelling. `f16` names the same
/// thing on both sides, unquantized half-precision KV storage, so it is
/// aliased onto [`KVCacheMode::Fp16`]. Every other GGML name is a *different
/// quantizer*: `q8_0` is a block-wise 8-bit format with a per-block scale,
/// while mlxcel's `int8` is per-token absmax, and the Turbo modes are
/// PolarQuant with a Walsh-Hadamard rotation. Mapping one onto the other would
/// leave a deployment believing its cache arithmetic is something it is not,
/// which is why they are named here rather than translated.
///
/// A GGML name gets its own message so the operator learns *why* the spelling
/// they copied from a llama-server command line does not carry over; anything
/// else gets the plain list of what mlxcel accepts.
fn cache_type_error(option: &str, value: &str) -> String {
    const ALTERNATIVES: &str = "Use instead: f16 (identical storage), int8 (per-token absmax), \
                                fp16+turbo4, fp16+turbo3, turbo4, turbo4-delegated, or fp8 \
                                (CUDA paged pool). See \
                                docs/turbo-kv-cache.md for what each one costs and measures.";
    let lowered = value.to_ascii_lowercase();
    if GGML_KV_QUANTIZERS.contains(&lowered.as_str()) {
        return format!(
            "{option} {value} is not supported: `{lowered}` is a GGML KV cache quantizer, and \
             mlxcel stores its KV cache in MLX arrays with no numerically equivalent \
             representation. `f16` is the one spelling the two vocabularies share, and it is \
             accepted.\n{ALTERNATIVES}"
        );
    }
    if GGML_KV_FLOAT_TYPES.contains(&lowered.as_str()) {
        return format!(
            "{option} {value} is not supported: `{lowered}` is an unquantized GGML float type, \
             and mlxcel's KV cache stores f16 or one of its own quantized modes; there is no f32 \
             or bf16 KV storage to select. `f16` is the one spelling the two vocabularies share, \
             and it is accepted.\n{ALTERNATIVES}"
        );
    }
    format!(
        "{option} {value} is not a recognised KV cache type.\n\
         Use instead: f16 (alias fp16), int8, fp16+turbo4 (alias turbo4-asym), fp16+turbo3 \
         (alias turbo3-asym), turbo4 (alias turbo4-sym), turbo4-delegated, or fp8 (alias \
         fp8_e4m3, CUDA paged pool). See \
         docs/turbo-kv-cache.md."
    )
}

/// Map a (K-mode, V-mode) pair to the combined `KVCacheMode`.
///
/// Not all combinations are supported. Returns an error with a human-readable
/// message when the pair is unsupported.
fn map_kv_modes_to_cache_mode(k: KVCacheMode, v: KVCacheMode) -> Result<KVCacheMode, String> {
    use KVCacheMode::{Fp8E4m3, Fp16, Int8, Q4, Turbo3Asym, Turbo4, Turbo4Asym, Turbo4Delegated};
    match (k, v) {
        (Fp16, Fp16) => Ok(Fp16),
        (Fp8E4m3, Fp8E4m3) => Ok(Fp8E4m3),
        // FP8 is one storage dtype for the whole pool: K and V both or neither.
        (Fp8E4m3, other) | (other, Fp8E4m3) => Err(format!(
            "unsupported --cache-type-k={k} / --cache-type-v={v} combination: fp8 KV storage \
             applies to K and V together, so pass `--cache-type-k fp8 --cache-type-v fp8` \
             (got {other} on the other side)"
        )),
        (Int8, Int8) => Ok(Int8),
        // Affine 4-bit K and V (issue #4134): both sides or neither.
        (Q4, Q4) => Ok(Q4),
        // Asymmetric: FP16 K + Turbo4 V → Turbo4Asym (covers turbo4-asym input on V side)
        (Fp16, Turbo4Asym) | (Fp16, Turbo4) => Ok(Turbo4Asym),
        // Symmetric: Turbo4 K + Turbo4 V → Turbo4 (allowlist-gated inside mlxcel-core)
        (Turbo4, Turbo4) => Ok(Turbo4),
        // Delegated hot/cold: FP16 K + Turbo4Delegated V → Turbo4Delegated
        (Fp16, Turbo4Delegated) => Ok(Turbo4Delegated),
        // Asymmetric 3-bit: FP16 K + Turbo3 V → Turbo3Asym. Symmetric Turbo3
        // is intentionally not offered (see KVCacheMode::Turbo3Asym docs and
        // the help text for `--cache-type-v`). The legacy
        // `--kv-cache-mode fp16+turbo3` shorthand routed through
        // `KVCacheMode::from_str` already accepted this pair, so the split
        // flags must accept it too for parity.
        (Fp16, Turbo3Asym) => Ok(Turbo3Asym),
        // Anything else is unsupported.
        (k, v) => Err(format!(
            "unsupported --cache-type-k={k} / --cache-type-v={v} combination; \
             supported pairs:\n  \
             fp16   / fp16              -> fp16 (default)\n  \
             int8   / int8              -> int8\n  \
             q4     / q4                -> q4 (Muse Glimmer global layers)\n  \
             fp16   / turbo4            -> fp16+turbo4 (Turbo4Asym)\n  \
             fp16   / turbo4-asym       -> fp16+turbo4 (Turbo4Asym)\n  \
             turbo4 / turbo4            -> turbo4 (symmetric, allowlist-gated)\n  \
             fp16   / turbo4-delegated  -> turbo4-delegated\n  \
             fp16   / turbo3            -> fp16+turbo3 (Turbo3Asym)\n  \
             fp16   / turbo3-asym       -> fp16+turbo3 (Turbo3Asym)\n  \
             fp8    / fp8               -> fp8_e4m3 (paged pool, CUDA sm_89+)"
        )),
    }
}

/// Apply `LLAMA_ARG_CACHE_TYPE_K` env var fallback to the raw
/// `--cache-type-k` CLI value.
///
/// Precedence: CLI flag beats env var. When the CLI flag was not provided
/// (value is `None`) and the env var is set, the env var value is applied.
/// When both are present, the CLI value is kept and an INFO startup notice is
/// collected.
pub fn env_fallback_cache_type_k(value: &mut Option<String>, notices: &mut Vec<StartupNotice>) {
    apply_optional_string_env_fallback(value, "LLAMA_ARG_CACHE_TYPE_K", "cache-type-k", notices);
}

/// Apply `LLAMA_ARG_CACHE_TYPE_V` env var fallback to the raw
/// `--cache-type-v` CLI value.
///
/// Precedence: CLI flag beats env var. When the CLI flag was not provided
/// (value is `None`) and the env var is set, the env var value is applied.
/// When both are present, the CLI value is kept and an INFO startup notice is
/// collected.
pub fn env_fallback_cache_type_v(value: &mut Option<String>, notices: &mut Vec<StartupNotice>) {
    apply_optional_string_env_fallback(value, "LLAMA_ARG_CACHE_TYPE_V", "cache-type-v", notices);
}

/// Shared helper: if `value` is `None` and the named env var is set, fill
/// `value` from the env var. If `value` is `Some` (CLI was set) and the env
/// var is also present and differs, collect an INFO startup notice and keep
/// the CLI value.
/// When `value` already equals the env var string (because clap's `env = "..."`
/// injected it), no conflict log is emitted since there is no real conflict.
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

/// Second stage of KV-cache mode resolution: turn the mode the operator asked
/// for into the mode this particular model can actually run.
///
/// [`resolve_kv_cache_mode`] turns flags into a [`KVCacheMode`] without knowing
/// which model is being loaded. Two rules need the model, and both were
/// documented long before anything performed them (issue #1350):
///
/// * The MLA-latent families (`glm4_moe_lite`, `deepseek_v3`, `kimi_k2`,
///   `joyai_llm_flash`, `kimi_vl`, `kimi_k25`, `youtu`, `youtu_llm`,
///   `youtu_vl`, `deepseek_v32`, `deepseek_v3.2`, `glm_moe_dsa`, `hy_v4`,
///   `kimi_linear`, `kimi_k3`, `longcat_flash`, `longcat_flash_ngram`,
///   `longcat_flash_sparse`) pack a
///   `(kv_latent, k_pe)` pair into one cache, so no quantized mode is
///   calibrated for what they store. Symmetric `turbo4` made the K quantizer
///   read past its sign vectors and every generated token came out `!`; the
///   asymmetric modes quietly compressed the RoPE key stream
///   instead of a value. They resolve to `fp16`.
/// * `turbo4` on a family outside `ALLOWED_SYMMETRIC_TURBO_FAMILIES` resolves
///   to `fp16+turbo4`, which is the fallback the CLI banner has always
///   described.
///
/// Every generation entry point (CLI `generate`, the chat REPL, the memory
/// preflight, `mlxcel-server`, and `bench_decode`) calls this so the mode that
/// is announced is the mode the caches are built with. Returns the effective
/// mode plus, when it differs from the request, one line for the operator.
///
/// `model_path` is a resolved local model directory. A missing or unparsable
/// `config.json` yields `(requested, None)`: this stage must not invent a
/// downgrade from a model it could not identify, and the unconditional head-dim
/// assertions in `cache::turbo::quant` remain the backstop for that case.
///
/// Used by: `commands::generate`, `commands::chat`, `server::cli_input`,
/// `bin/bench_decode`.
#[must_use]
pub fn resolve_effective_kv_cache_mode(
    requested: KVCacheMode,
    model_path: &Path,
) -> (KVCacheMode, Option<String>) {
    // Q4 is opt-in per family (issue #4134): a model whose family cannot be
    // read is refused by the same rule an unknown family is.
    let unknown_family = || {
        if requested == KVCacheMode::Q4 {
            resolve_kv_cache_mode_for_model(requested, "")
        } else {
            (requested, None)
        }
    };
    let Some(config) = read_config(model_path) else {
        return unknown_family();
    };
    let Some(model_type) = kv_rules_model_type(&config) else {
        return unknown_family();
    };
    let (effective, warning) = resolve_kv_cache_mode_for_model(requested, &model_type);
    if let Some(reason) = dsa_key_slot_refusal(&config, &model_type, effective) {
        // Name the flag that asked for the quantized latent: an explicit
        // `--mla-latent-quant` does, whatever `--kv-cache-mode` says (#3179).
        let option = mlxcel_core::mla::mla_latent_quant();
        let asked = if option.is_explicit() {
            format!("{} {option}", mlxcel_core::mla::MLA_LATENT_QUANT_FLAG)
        } else {
            format!("--kv-cache-mode {requested}")
        };
        return (
            KVCacheMode::Fp16,
            Some(format!(
                "warning: {asked} is not supported on this model \
                 (model_type=\"{model_type}\"): {reason}.\n\tUsing fp16 for this model's KV caches."
            )),
        );
    }
    (effective, warning)
}

/// Why a model cannot store its latent key slot at `mode`, or `None` when it
/// can or the rule does not apply.
///
/// Under `auto` this is the DSA rule below and nothing else. An explicit
/// `--mla-latent-quant` (issue #3179) applies the same whole-groups check to
/// every latent-pair family and to an absorbing DeepSeek V2, so a forced
/// latent on a `kv_lora_rank` that is not a multiple of 64 keeps fp16 from
/// startup instead of reaching the per-token (or, on V2, decompressed)
/// fallback at the first cache write.
///
/// `deepseek_v32`, `deepseek_v3.2`, `glm_moe_dsa` and `hy_v4` (on its `full`
/// indexer layers) cache the
/// `index_head_dim`-wide indexer key beside the latent, and the affine `int8`
/// latent stores that whole slot in groups of 64 (issue #3163). A config whose
/// `kv_lora_rank` or `kv_lora_rank + index_head_dim` is not a multiple of 64
/// keeps fp16 from startup; the shipping geometry (512 + 128) passes. The DSA
/// types are not quantized-latent families today (the #3163 overlap gate), so
/// the resolver already returns fp16 for them and this rule only takes effect
/// once they are listed.
fn dsa_key_slot_refusal(
    config: &serde_json::Value,
    model_type: &str,
    mode: KVCacheMode,
) -> Option<String> {
    let dsa = mlxcel_core::mla::caches_dsa_indexer_key(model_type);
    let forced_pair = mlxcel_core::mla::option_decides_latent(
        model_type,
        mlxcel_core::mla::absorbed_enabled(),
        mlxcel_core::mla::mla_latent_quant(),
    );
    if mode.latent_affine_bits().is_none() || !(dsa || forced_pair) {
        return None;
    }
    let dim = |key: &str, default: usize| {
        config
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .map_or(default, |value| {
                usize::try_from(value).unwrap_or(usize::MAX)
            })
    };
    let rank = dim("kv_lora_rank", 512);
    let index_key = if dsa {
        dim(
            "index_head_dim",
            crate::models::deepseek_v32::default_index_head_dim(),
        )
    } else {
        0
    };
    mlxcel_core::mla::check_stored_key_width(rank, rank.saturating_add(index_key), mode).err()
}

/// Apply [`resolve_effective_kv_cache_mode`] and report the substitution once
/// on stderr.
///
/// stderr rather than stdout so a downgrade notice never lands in piped
/// generation output, and `tracing::warn!` as well so it is captured in the
/// server's structured log.
///
/// Used by: the CLI generation entry points; the server logs through
/// `tracing` alone and calls [`resolve_effective_kv_cache_mode`] directly.
#[must_use]
pub fn resolve_and_announce_kv_cache_mode(
    requested: KVCacheMode,
    model_path: &Path,
) -> KVCacheMode {
    let (effective, warning) = resolve_effective_kv_cache_mode(requested, model_path);
    crate::cli::mla_latent_option::announce_mla_latent_option(requested, model_path);
    if let Some(warning) = warning {
        crate::cli_notice!("{warning}");
        tracing::warn!(
            requested = %requested,
            effective = %effective,
            "KV cache mode substituted for this model family"
        );
    }
    effective
}

/// Whether a cache built in `mode` for the model at `model_path` stores an
/// affine-quantized MLA latent: `int8` on DeepSeek V2 (or a wrapper around
/// it) with absorbed decode on (issue #3155), or `int8` on a latent-pair
/// family that stores its latent through the quantizing view
/// (`mla::stores_quantized_latent_pair`: `mla::QUANTIZED_LATENT_FAMILIES`
/// under the default gate, every latent-pair family under an explicit
/// `--mla-latent-quant int8` / `int4`), which caches the latent in every
/// absorption state (issue #3160). The width is
/// `cli::mla_latent_option::model_latent_bits`.
///
/// Used by: `server::cli_input` (the `--kv-group-size` check) and the
/// `generate` KV cache banner.
#[must_use]
pub fn model_stores_quantized_latent(mode: KVCacheMode, model_path: &Path) -> bool {
    mode.latent_affine_bits().is_some()
        && read_config_model_type(model_path).is_some_and(|model_type| {
            mlxcel_core::mla::stores_quantized_latent_pair(&model_type)
                || (mlxcel_core::mla::absorbed_enabled()
                    && mlxcel_core::mla::stores_latent_through_view(&model_type))
        })
}

/// Read the `model_type` the KV cache mode rules key on from a model
/// directory's `config.json`.
///
/// Deliberately the raw string rather than `models::detection::get_model_type`:
/// the allowlist and the latent-family list are both keyed on the `config.json`
/// value, and detection maps several distinct `model_type` values onto one
/// enum variant.
///
/// The top-level value, except when the decoder
/// (`execution::config_fields::kv_decoder_model_type`) stores its latent
/// through `mla::MlaLatentCache`: that decision is made by the decoder at
/// runtime, so a wrapper around it (DeepSeek-VL2 around `deepseek_v2`) is
/// resolved as the decoder (issue #3155).
fn read_config_model_type(model_path: &Path) -> Option<String> {
    kv_rules_model_type(&read_config(model_path)?)
}

/// A model directory's parsed `config.json`, or `None` when it is missing or
/// unparsable.
fn read_config(model_path: &Path) -> Option<serde_json::Value> {
    let content = std::fs::read_to_string(model_path.join("config.json")).ok()?;
    let content = crate::models::sanitize_config_json(&content);
    serde_json::from_str(&content).ok()
}

/// [`read_config_model_type`] on a parsed config.
pub(crate) fn kv_rules_model_type(config: &serde_json::Value) -> Option<String> {
    if let Some(decoder) = crate::execution::config_fields::kv_decoder_model_type(config)
        && mlxcel_core::mla::stores_latent_through_view(&decoder)
    {
        return Some(decoder);
    }
    // A config without a top-level `model_type` (the original
    // LongCat-Flash-Lite-Sparse one, #2362) keys on the decoder's fallback.
    config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
        .or_else(|| crate::execution::config_fields::kv_decoder_model_type(config))
}

#[cfg(test)]
#[path = "turbo_args_tests.rs"]
mod tests;
