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
//
// Portions of this file are derived from turboquant_plus
// (https://github.com/TheTom/turboquant_plus), Copyright 2026 Tom Turney,
// licensed under the Apache License, Version 2.0. See the top-level NOTICE
// file for the attribution carried forward under Apache-2.0 Section 4(d).

//! Per-model allowlist for **symmetric** `KVCacheMode::Turbo4`
//!
//! # Why an allowlist?
//!
//! Symmetric Turbo4 (4-bit K + 4-bit V) is **catastrophic on dense Q4_K_M
//! weights**. The TurboQuant+ team measured PPL 218 on `Qwen2.5-7B-Q4_K_M`
//! with `turbo4-K + turbo4-V` versus a baseline PPL of 6.6 — a 33×
//! regression. The math is unforgiving: the softmax in attention
//! exponentially amplifies K-side quantization error, and Q4_K_M weights
//! already eat most of the precision budget.
//!
//! The asymmetric path (`KVCacheMode::Turbo4Asym`, FP16-K + Turbo4-V)
//! sidesteps this entirely because softmax never sees a quantized K. That
//! is the *recommended default* for any Q4_K_M model and is what
//! non-allowlisted models fall back to when the user requests
//! `--kv-cache-mode turbo4`.
//!
//! # When is symmetric Turbo4 safe?
//!
//! TurboQuant+ identified four model classes where symmetric Turbo4 stays
//! within the +2.0% PPL budget:
//!
//! 1. **Large dense models on Q4_K_M** (≥70B). The extra parameters absorb
//!    the K-side quantization noise. Llama-3.1-70B-Q4_K_M measured at
//!    +6.3% PPL (still over the +2% gate, but *not* catastrophic — the gate
//!    is per-model, see `tests/turbo_kv_e2e.rs`). Mistral-Small-24B and
//!    Command-R+ 104B were measured "healthy" by TurboQuant+.
//! 2. **Q8 weights regardless of size.** Higher-precision weights leave
//!    enough headroom for K-side compression. Any Q8 model is presumed
//!    safe; the allowlist marks the `model_type` keys without a
//!    `:q4_k_m` qualifier.
//! 3. **Hybrid MoE / delta-net models** (Qwen3.5 family, Qwen3-Next).
//!    Only some layers use a traditional KV cache — the rest use
//!    delta-net or linear attention paths that bypass the cache
//!    entirely — so the K-side error never accumulates to catastrophic
//!    levels.
//! 4. **Models explicitly validated** by extending the B3 quality gate
//!    in `tests/turbo_kv_e2e.rs` and demonstrating PPL within +2.0% of
//!    the FP16 baseline.
//!
//! # How to extend the allowlist
//!
//! Adding a new entry **requires** a B3 quality-gate pass for that model
//! family. The workflow is:
//!
//! 1. Run `cargo test --test turbo_kv_e2e --release -- --ignored
//!    test_<family>_symmetric_turbo4_quality_gate --nocapture` against the
//!    candidate model checkout.
//! 2. Confirm `(ppl_turbo4_sym - ppl_fp16) / ppl_fp16 ≤ 0.02`.
//! 3. Add the `model_type` (the value of the `model_type` field in
//!    `config.json`) to `ALLOWED_SYMMETRIC_TURBO_FAMILIES` below with a
//!    one-line comment citing the measured PPL delta and the date.
//!
//! # Lookup contract
//!
//! [`is_symmetric_turbo_allowed`] takes the `model_type` string read from
//! `config.json` (canonical lowercase, e.g. `"qwen3_5"` or `"llama"`) and
//! returns whether symmetric Turbo4 is on the allowlist. The check is a
//! straight string-prefix match so config variants like
//! `"qwen3_5_moe"` still match the `"qwen3_5"` family entry.
//!
//! Used by: [`resolve_kv_cache_mode_for_model`] (the one place a requested
//! mode becomes an effective mode), `src/execution/kv_cache_advisor.rs`
//! (`mlxcel recommend` advice), and `tests/turbo_kv_e2e.rs` (allowlist
//! regression tests).

use crate::cache::KVCacheMode;
use crate::mla::MlaLatentQuant;

/// Hard-coded list of `model_type` values where symmetric `KVCacheMode::Turbo4`
/// is known to stay within +2.0% PPL of the FP16 baseline.
///
/// Each entry is the `model_type` string read from `config.json`, stored
/// lowercase to match the canonical detection path (`models::detection::
/// get_model_type`). Adding entries requires a B3 quality-gate pass —
/// see the module documentation for the workflow.
///
/// **DO NOT** widen this list without running the quality gate first. The
/// PPL >200 regressions documented in the TurboQuant+ paper happen
/// silently — the model still produces fluent-looking text, it just
/// hallucinates aggressively. The gate is the only meaningful safety net.
pub static ALLOWED_SYMMETRIC_TURBO_FAMILIES: &[&str] = &[
    // Hybrid MoE / delta-net models — only a subset of layers use a
    // traditional KV cache, so K-side compression is partial by
    // construction. TurboQuant+ documented this as "accidentally safe"
    // (validation report, October 2025).
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_next",
    // The bare `model_type` strings used by future B4 follow-up work
    // (large dense models on Q4_K_M and Q8 weights) live here once their
    // per-model quality gates land. They are intentionally NOT in this
    // initial list because mlxcel does not yet read the weight quantization
    // tier from `config.json` — adding a `model_type` entry would also
    // greenlight Q4_K_M variants of the same family, which is exactly what
    // the safety story forbids. Re-evaluate when (B12 docs)
    // wires up a richer model-fingerprint lookup.
];

/// Check whether a model family is on the symmetric Turbo4 allowlist.
///
/// `model_type` is the lowercase string from `config.json`'s `model_type`
/// field (matches the canonical key used by `models::detection::
/// get_model_type`). Returns `true` if the family is allowlisted, `false`
/// otherwise.
///
/// The match is a string-prefix walk so config variants of an allowlisted
/// family still match: `"qwen3_5_moe"` matches the `"qwen3_5"` entry. This
/// keeps the allowlist short while staying safe — TurboQuant+ confirmed
/// the entire Qwen3.5 family (dense + MoE + VLM) shares the same
/// hybrid-cache property.
///
/// Used by: [`resolve_kv_cache_mode_for_model`], the KV-cache advisor in
/// `src/execution/kv_cache_advisor.rs`, and the allowlist regression tests in
/// `tests/turbo_kv_e2e.rs`.
pub fn is_symmetric_turbo_allowed(model_type: &str) -> bool {
    let needle = model_type.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return false;
    }
    ALLOWED_SYMMETRIC_TURBO_FAMILIES
        .iter()
        .any(|&family| needle == family || needle.starts_with(&format!("{family}_")))
}

/// Build the user-facing warning message for a non-allowlisted model.
///
/// The message is identical across CLI / server / library entry points so
/// users who hit the warning in one context can search it directly.
/// Includes the rejected `model_type` and the recommended fallback.
///
/// Used by: [`resolve_kv_cache_mode_for_model`].
pub fn symmetric_turbo_warning_message(model_type: &str) -> String {
    format!(
        "warning: symmetric turbo4 is risky on this model family \
         (model_type=\"{model_type}\"; Q4_K_M dense models can produce PPL 200+).\n\
         \tFalling back to --kv-cache-mode fp16+turbo4. To keep symmetric turbo4, add this \
         model_type to ALLOWED_SYMMETRIC_TURBO_FAMILIES after a quality-gate pass."
    )
}

/// Resolve the KV cache mode a model may actually run, from the mode the
/// operator requested.
///
/// This is the single place an entry point turns a requested
/// [`KVCacheMode`] into the mode the caches are really built with, so the CLI
/// banner, the server startup log and the allocated caches cannot disagree.
/// Returns the effective mode and, when it differs from the request, one
/// operator-facing line explaining the substitution.
///
/// Three rules apply, in this order:
///
/// 1. **MLA latent-pair families.** A family in
///    [`crate::mla::MLA_LATENT_CACHE_FAMILIES`] stores a `(kv_latent, k_pe)`
///    pair in one cache on every step, and every Turbo mode is mis-calibrated
///    for the pair (see [`crate::mla::latent_layout_supports_mode`]). A family
///    in [`crate::mla::QUANTIZED_LATENT_FAMILIES`] writes the pair through
///    `mla::MlaLatentCache`, so `int8` is kept and stores the affine latent
///    (issues #3160, #3162). The others still call `KVCache::update_and_fetch`
///    directly, where per-token `int8` would quantize the latent with one
///    scale per 512-wide row, so they hold FP16 only (#3161, #3163). A refused
///    request resolves to [`KVCacheMode::Fp16`]
///    ([`crate::mla::latent_pair_supports_mode`] states the rule).
/// 2. **DeepSeek V2 under absorbed decode.** See
///    [`resolve_kv_cache_mode_for_model_with`]: `int8` is kept and stores the
///    latent quantized, and a Turbo request resolves to fp16.
/// 3. **Symmetric Turbo4 allowlist.** [`KVCacheMode::Turbo4`] on a family that
///    is not in [`ALLOWED_SYMMETRIC_TURBO_FAMILIES`] resolves to
///    [`KVCacheMode::Turbo4Asym`], carrying
///    [`symmetric_turbo_warning_message`]. This is the fallback the CLI banner
///    has always described.
///
/// 4. **Q4 families.** [`KVCacheMode::Q4`] on a family that is not in
///    [`Q4_KV_FAMILIES`] resolves to [`KVCacheMode::Fp16`], carrying
///    [`q4_kv_warning_message`]. Q4 is wired per layer by the families that
///    opt in (Muse Glimmer's global layers, issue #4134); an empty or unknown
///    `model_type` is refused too, because nothing has measured Q4 there.
///
/// Rule 1 runs first because it is a correctness bound, not a quality one: for
/// a latent family the Turbo4Asym that rule 3 would pick still quantizes
/// `k_pe`. An empty or unknown `model_type` matches no rule and passes through
/// unchanged, which keeps a model whose `config.json` could not be read on
/// exactly its previous behaviour.
///
/// Used by: `mlxcel::cli::turbo_args::resolve_effective_kv_cache_mode`, which
/// is the shared entry point for the CLI, the chat REPL, the server and the
/// decode benchmark.
#[must_use]
pub fn resolve_kv_cache_mode_for_model(
    requested: KVCacheMode,
    model_type: &str,
) -> (KVCacheMode, Option<String>) {
    resolve_kv_cache_mode_for_model_with_option(
        requested,
        model_type,
        crate::mla::absorbed_enabled(),
        crate::mla::mla_latent_quant(),
    )
}

/// [`resolve_kv_cache_mode_for_model_with`] under an MLA latent option
/// (`--mla-latent-quant`, issue #3179).
///
/// [`MlaLatentQuant::Auto`] is the three rules of
/// [`resolve_kv_cache_mode_for_model`], unchanged. An explicit value decides
/// the caches of a model that holds an MLA latent (a latent-pair family, or
/// `deepseek_v2` with `absorbed`) on its own, before those rules:
/// [`crate::mla::effective_latent_bits`] returns a width and the caches are
/// built in [`KVCacheMode::Int8`] storage, which packs the latent at that
/// width, or it returns none and they are built fp16. Every KV cache of those
/// models is a latent cache, so the model-level mode is exact. No line is
/// returned for that substitution: the operator-facing lines for an explicit
/// value come from [`crate::mla::latent_option_notices`]. A model with no
/// latent cache ignores the option and falls through to the three rules.
///
/// Used by: [`resolve_kv_cache_mode_for_model`].
#[must_use]
pub fn resolve_kv_cache_mode_for_model_with_option(
    requested: KVCacheMode,
    model_type: &str,
    absorbed: bool,
    option: MlaLatentQuant,
) -> (KVCacheMode, Option<String>) {
    if crate::mla::option_decides_latent(model_type, absorbed, option) {
        let storage = match crate::mla::effective_latent_bits(model_type, requested, option) {
            Some(_) => KVCacheMode::Int8,
            None => KVCacheMode::Fp16,
        };
        return (storage, None);
    }
    resolve_kv_cache_mode_for_model_with(requested, model_type, absorbed)
}

/// [`resolve_kv_cache_mode_for_model`] with the absorbed-MLA decision passed in
/// rather than read from the process environment, so the conditional
/// `deepseek_v2` rule can be tested for both states, and with the MLA latent
/// option fixed at its `auto` default, so the result describes the default
/// gate whatever option the process runs under.
///
/// The `deepseek_v2` rule, when absorbed MLA decode is on:
///
/// * `int8` is kept. The cache stores the latent as an affine group-64 triple
///   (672 bytes per token per layer on V2-Lite against 1152 for the fp16
///   latent, issue #3155).
/// * A Turbo mode would make `MlaLatentCache::supports` decline every cache,
///   and the run would store the decompressed per-head K/V instead, which is
///   larger than the fp16 latent it replaces, slower to decode and lossy. The
///   request is substituted with fp16 so a memory-saving flag does not grow
///   the cache.
///
/// With absorption off the decompressed layout is the default, so a per-head
/// quantized mode is kept.
///
/// Used by: [`resolve_kv_cache_mode_for_model_with_option`], and
/// `mlxcel::execution::kv_cache_advisor`, which must describe the default
/// gate and never an explicit option value.
#[must_use]
pub fn resolve_kv_cache_mode_for_model_with(
    requested: KVCacheMode,
    model_type: &str,
    absorbed: bool,
) -> (KVCacheMode, Option<String>) {
    const AUTO: MlaLatentQuant = MlaLatentQuant::Auto;
    if crate::mla::caches_mla_latent_pair(model_type)
        && let Err(reason) = crate::mla::latent_pair_supports_mode_with(model_type, requested, AUTO)
    {
        // A family that stores its latent through the quantizing view refuses
        // only the Turbo modes, so the warning names the mode it does take
        // rather than implying every quantized mode is refused.
        let hint = if crate::mla::stores_quantized_latent_pair_with(model_type, AUTO) {
            "\n\tThis family stores its MLA latent as fp16 or int8; use --kv-cache-mode int8 \
             for a quantized latent."
        } else {
            ""
        };
        return (
            KVCacheMode::Fp16,
            Some(format!(
                "warning: --kv-cache-mode {requested} is not supported on this model family \
                 (model_type=\"{model_type}\"): {reason}.{hint}\n\tUsing fp16 for this model's \
                 KV caches."
            )),
        );
    }
    if model_type == "deepseek_v2"
        && absorbed
        && crate::mla::latent_layout_supports_mode(requested).is_err()
    {
        return (
            KVCacheMode::Fp16,
            Some(format!(
                "warning: --kv-cache-mode {requested} would disable absorbed MLA decode for this \
                 model (model_type=\"deepseek_v2\") and store the larger decompressed per-head \
                 KV cache instead of the latent, so the fp16 latent cache is used instead.\n\t\
                 Use --kv-cache-mode int8 for a quantized latent, or set MLXCEL_MLA_ABSORBED=0 \
                 to keep the decompressed quantized layout."
            )),
        );
    }
    if requested == KVCacheMode::Turbo4 && !is_symmetric_turbo_allowed(model_type) {
        return (
            KVCacheMode::Turbo4Asym,
            Some(symmetric_turbo_warning_message(model_type)),
        );
    }
    if requested == KVCacheMode::Q4 && !is_q4_kv_allowed(model_type) {
        return (KVCacheMode::Fp16, Some(q4_kv_warning_message(model_type)));
    }
    (requested, None)
}

/// Families whose model code places [`KVCacheMode::Q4`] storage on chosen
/// layers (issue #4134). Muse Glimmer stores its full-attention (global)
/// layers in Q4 and keeps its sliding layers FP16, as `muse-inference` does
/// on Metal.
///
/// Used by: [`resolve_kv_cache_mode_for_model_with`].
pub const Q4_KV_FAMILIES: &[&str] = &["muse_glimmer"];

/// Whether `model_type` places [`KVCacheMode::Q4`] storage on its layers.
#[must_use]
pub fn is_q4_kv_allowed(model_type: &str) -> bool {
    Q4_KV_FAMILIES.contains(&model_type)
}

/// The operator-facing line for a `q4` request on a family that does not
/// store it.
#[must_use]
pub fn q4_kv_warning_message(model_type: &str) -> String {
    format!(
        "warning: --kv-cache-mode q4 is only wired for Muse Glimmer's global layers \
         (model_type=\"{model_type}\").\n\tUsing fp16 for this model's KV caches."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_is_kept_on_muse_glimmer_and_refused_elsewhere() {
        assert_eq!(
            resolve_kv_cache_mode_for_model_with(KVCacheMode::Q4, "muse_glimmer", false),
            (KVCacheMode::Q4, None)
        );
        for other in ["llama", "gemma3", "qwen3_5", ""] {
            let (mode, warning) =
                resolve_kv_cache_mode_for_model_with(KVCacheMode::Q4, other, false);
            assert_eq!(mode, KVCacheMode::Fp16, "{other}");
            assert!(warning.is_some_and(|w| w.contains("q4")), "{other}");
        }
    }

    #[test]
    fn allowlisted_family_passes() {
        assert!(is_symmetric_turbo_allowed("qwen3_5"));
        assert!(is_symmetric_turbo_allowed("qwen3_5_moe"));
        assert!(is_symmetric_turbo_allowed("qwen3_next"));
    }

    #[test]
    fn case_insensitive_lookup() {
        assert!(is_symmetric_turbo_allowed("Qwen3_5"));
        assert!(is_symmetric_turbo_allowed("QWEN3_5"));
    }

    #[test]
    fn whitespace_is_trimmed() {
        assert!(is_symmetric_turbo_allowed("  qwen3_5  "));
    }

    #[test]
    fn non_allowlisted_family_rejected() {
        assert!(!is_symmetric_turbo_allowed("llama"));
        assert!(!is_symmetric_turbo_allowed("qwen2"));
        assert!(!is_symmetric_turbo_allowed("gemma3"));
        assert!(!is_symmetric_turbo_allowed("mistral"));
    }

    #[test]
    fn empty_string_rejected() {
        assert!(!is_symmetric_turbo_allowed(""));
        assert!(!is_symmetric_turbo_allowed("   "));
    }

    /// Prefix-matching must NOT accept an arbitrary substring — `qwen3_5`
    /// is allowed but `qwen3` (the parent dense family without the .5
    /// hybrid cache) must not be allowed by accident.
    #[test]
    fn parent_family_does_not_match_child_entry() {
        assert!(!is_symmetric_turbo_allowed("qwen3"));
        // And vice-versa: the prefix walk requires the entry to be a true
        // prefix terminated by `_` or end-of-string, not just any substring.
        assert!(!is_symmetric_turbo_allowed("qwen3_5xyz_unrelated"));
    }

    #[test]
    fn warning_message_includes_model_type_and_fallback() {
        let msg = symmetric_turbo_warning_message("llama");
        assert!(msg.contains("model_type=\"llama\""));
        assert!(msg.contains("fp16+turbo4"));
        assert!(msg.contains("ALLOWED_SYMMETRIC_TURBO_FAMILIES"));
        // The old text told operators to "Override with --force". No such
        // override exists: `--force` is the memory-preflight bypass. The
        // message never reached a user while the fallback was unimplemented;
        // now that it does, it must not name a flag that does something else.
        assert!(!msg.contains("--force"));
        // We want the text "warning:" so users grepping logs find it.
        assert!(msg.starts_with("warning:"));
    }

    /// Every Turbo mode is refused on a family that always caches an MLA
    /// latent pair, and so is `int8` on one that does not store its latent
    /// through the quantizing view. This is the rule that keeps `glm4-flash`
    /// off the K quantizer that reads past its 64-entry sign vectors.
    #[test]
    fn latent_family_resolves_every_refused_mode_to_fp16() {
        for &family in crate::mla::MLA_LATENT_CACHE_FAMILIES {
            let int8_refused = !crate::mla::stores_quantized_latent_pair(family);
            for requested in [
                KVCacheMode::Int8,
                KVCacheMode::Turbo4Asym,
                KVCacheMode::Turbo3Asym,
                KVCacheMode::Turbo4,
                KVCacheMode::Turbo4Delegated,
            ] {
                if requested == KVCacheMode::Int8 && !int8_refused {
                    continue;
                }
                let (effective, warning) = resolve_kv_cache_mode_for_model(requested, family);
                assert_eq!(
                    effective,
                    KVCacheMode::Fp16,
                    "{family} requested {requested} and got {effective}"
                );
                let warning = warning.expect("a substituted mode must explain itself");
                assert!(warning.contains(family), "{warning}");
                assert!(warning.contains(&requested.to_string()), "{warning}");
            }
        }
    }

    /// The eight `DeepSeekV3Attention` `model_type`s write their latent
    /// through `MlaLatentCache`, so `int8` is kept with no warning and every
    /// Turbo mode resolves to fp16 with a warning that names int8, whatever
    /// the absorbed-MLA state (#3160).
    #[test]
    fn deepseek_v3_attention_families_keep_int8_and_refuse_turbo() {
        let families = [
            "deepseek_v3",
            "kimi_k2",
            "joyai_llm_flash",
            "kimi_vl",
            "kimi_k25",
            "youtu",
            "youtu_llm",
            "youtu_vl",
        ];
        for family in families {
            for absorbed in [false, true] {
                for requested in [KVCacheMode::Fp16, KVCacheMode::Int8] {
                    let (effective, warning) =
                        resolve_kv_cache_mode_for_model_with(requested, family, absorbed);
                    assert_eq!(effective, requested, "{family} absorbed={absorbed}");
                    assert!(warning.is_none(), "{family}: {warning:?}");
                }
                for requested in [
                    KVCacheMode::Turbo4Asym,
                    KVCacheMode::Turbo3Asym,
                    KVCacheMode::Turbo4,
                    KVCacheMode::Turbo4Delegated,
                ] {
                    let (effective, warning) =
                        resolve_kv_cache_mode_for_model_with(requested, family, absorbed);
                    assert_eq!(effective, KVCacheMode::Fp16, "{family} {requested}");
                    let warning = warning.expect("a substituted mode must explain itself");
                    assert!(warning.contains(family), "{warning}");
                    assert!(warning.contains("--kv-cache-mode int8"), "{warning}");
                }
            }
        }
    }

    /// Rule 1 must beat rule 2: `Turbo4Asym` is not a safe landing place for a
    /// latent family, because its "V" slot is the RoPE key stream.
    #[test]
    fn latent_family_turbo4_lands_on_fp16_not_turbo4_asym() {
        let (effective, _) = resolve_kv_cache_mode_for_model(KVCacheMode::Turbo4, "glm4_moe_lite");
        assert_eq!(effective, KVCacheMode::Fp16);
    }

    /// FP16 is what a latent family already runs, so it is not a substitution
    /// and must not warn.
    #[test]
    fn latent_family_keeps_fp16_without_a_warning() {
        let (effective, warning) =
            resolve_kv_cache_mode_for_model(KVCacheMode::Fp16, "deepseek_v3");
        assert_eq!(effective, KVCacheMode::Fp16);
        assert!(warning.is_none());
    }

    /// `deepseek_v2` is not a latent family: with absorption off it keeps a
    /// quantized mode on the decompressed per-head layout, so the rule is
    /// conditional on absorbed decode and never a family-wide override.
    #[test]
    fn deepseek_v2_is_not_treated_as_a_latent_family() {
        assert!(!crate::mla::caches_mla_latent_pair("deepseek_v2"));
        let (effective, warning) =
            resolve_kv_cache_mode_for_model_with(KVCacheMode::Turbo4Asym, "deepseek_v2", false);
        assert_eq!(effective, KVCacheMode::Turbo4Asym);
        assert!(warning.is_none());
        let (effective, warning) =
            resolve_kv_cache_mode_for_model_with(KVCacheMode::Int8, "deepseek_v2", false);
        assert_eq!(effective, KVCacheMode::Int8);
        assert!(warning.is_none());
    }

    /// With absorbed decode on, `int8` stores the latent quantized and is kept
    /// without a warning (issue #3155).
    #[test]
    fn deepseek_v2_absorbed_keeps_the_quantized_latent_mode() {
        for requested in [KVCacheMode::Fp16, KVCacheMode::Int8] {
            let (effective, warning) =
                resolve_kv_cache_mode_for_model_with(requested, "deepseek_v2", true);
            assert_eq!(effective, requested);
            assert!(warning.is_none(), "{requested}: {warning:?}");
        }
    }

    /// With absorbed decode on, a Turbo request would swap the fp16 latent for
    /// the larger decompressed cache, so it resolves to fp16 with a warning
    /// that names the quantized latent mode.
    #[test]
    fn deepseek_v2_absorbed_resolves_turbo_modes_to_fp16() {
        for requested in [
            KVCacheMode::Turbo4Asym,
            KVCacheMode::Turbo4,
            KVCacheMode::Turbo3Asym,
            KVCacheMode::Turbo4Delegated,
        ] {
            let (effective, warning) =
                resolve_kv_cache_mode_for_model_with(requested, "deepseek_v2", true);
            assert_eq!(effective, KVCacheMode::Fp16, "{requested}");
            let warning = warning.expect("a substituted mode must explain itself");
            assert!(warning.contains("MLXCEL_MLA_ABSORBED=0"), "{warning}");
            assert!(warning.contains("decompressed"), "{warning}");
            assert!(warning.contains("--kv-cache-mode int8"), "{warning}");
        }
    }

    /// Both LongCat types write their latent through `MlaLatentCache`
    /// (#3161): `int8` is kept with no warning and every Turbo mode resolves
    /// to fp16 with a warning that names int8.
    #[test]
    fn longcat_keeps_int8_and_refuses_turbo() {
        for family in [
            "longcat_flash",
            "longcat_flash_ngram",
            "longcat_flash_sparse",
        ] {
            for absorbed in [false, true] {
                let (effective, warning) =
                    resolve_kv_cache_mode_for_model_with(KVCacheMode::Int8, family, absorbed);
                assert_eq!(effective, KVCacheMode::Int8, "{family} absorbed={absorbed}");
                assert!(warning.is_none(), "{family}: {warning:?}");
                let (effective, warning) =
                    resolve_kv_cache_mode_for_model_with(KVCacheMode::Turbo4Asym, family, absorbed);
                assert_eq!(effective, KVCacheMode::Fp16, "{family}");
                let warning = warning.expect("a substituted mode must explain itself");
                assert!(warning.contains("--kv-cache-mode int8"), "{warning}");
            }
        }
    }

    /// A latent-pair family that still writes `KVCache::update_and_fetch`
    /// directly keeps fp16 under `int8`, with a reason that says where the
    /// quantized latent is available and no int8 hint.
    #[test]
    fn other_latent_pair_families_still_resolve_int8_to_fp16() {
        let others = crate::mla::MLA_LATENT_CACHE_FAMILIES
            .iter()
            .filter(|family| !crate::mla::stores_quantized_latent_pair(family));
        for &family in others {
            for absorbed in [false, true] {
                let (effective, warning) =
                    resolve_kv_cache_mode_for_model_with(KVCacheMode::Int8, family, absorbed);
                assert_eq!(effective, KVCacheMode::Fp16, "{family}");
                let warning = warning.expect("must warn");
                assert!(warning.contains("deepseek_v2 and on"), "{warning}");
                assert!(!warning.contains("use --kv-cache-mode int8"), "{warning}");
            }
        }
    }

    /// Kimi Linear and Kimi K3 write their model-owned MLA latent through
    /// `MlaLatentCache` (#3162): `int8` is kept with no warning and every
    /// Turbo mode resolves to fp16 with a warning that names int8.
    #[test]
    fn kimi_hybrid_families_keep_int8_and_refuse_turbo() {
        for family in ["kimi_linear", "kimi_k3"] {
            for absorbed in [false, true] {
                for requested in [KVCacheMode::Fp16, KVCacheMode::Int8] {
                    let (effective, warning) =
                        resolve_kv_cache_mode_for_model_with(requested, family, absorbed);
                    assert_eq!(effective, requested, "{family} absorbed={absorbed}");
                    assert!(warning.is_none(), "{family}: {warning:?}");
                }
                for requested in [
                    KVCacheMode::Turbo4Asym,
                    KVCacheMode::Turbo3Asym,
                    KVCacheMode::Turbo4,
                    KVCacheMode::Turbo4Delegated,
                ] {
                    let (effective, warning) =
                        resolve_kv_cache_mode_for_model_with(requested, family, absorbed);
                    assert_eq!(effective, KVCacheMode::Fp16, "{family} {requested}");
                    let warning = warning.expect("a substituted mode must explain itself");
                    assert!(warning.contains("--kv-cache-mode int8"), "{warning}");
                }
            }
        }
    }

    /// The fallback the CLI banner has always promised, now performed.
    #[test]
    fn non_allowlisted_turbo4_falls_back_to_asym() {
        for family in ["llama", "qwen2", "gemma3", "deepseek_v2"] {
            let (effective, warning) =
                resolve_kv_cache_mode_for_model_with(KVCacheMode::Turbo4, family, false);
            assert_eq!(effective, KVCacheMode::Turbo4Asym, "{family}");
            assert!(warning.expect("must warn").contains(family));
        }
    }

    #[test]
    fn allowlisted_turbo4_keeps_symmetric() {
        for family in ["qwen3_5", "qwen3_5_moe", "qwen3_next"] {
            let (effective, warning) = resolve_kv_cache_mode_for_model(KVCacheMode::Turbo4, family);
            assert_eq!(effective, KVCacheMode::Turbo4, "{family}");
            assert!(warning.is_none(), "{family}");
        }
    }

    /// Only symmetric Turbo4 consults the allowlist. Every other mode on an
    /// ordinary family passes through untouched, so this change cannot alter
    /// what a non-MLA model has been running.
    #[test]
    fn other_modes_on_an_ordinary_family_pass_through() {
        for requested in [
            KVCacheMode::Fp16,
            KVCacheMode::Int8,
            KVCacheMode::Turbo4Asym,
            KVCacheMode::Turbo3Asym,
            KVCacheMode::Turbo4Delegated,
        ] {
            let (effective, warning) = resolve_kv_cache_mode_for_model(requested, "llama");
            assert_eq!(effective, requested);
            assert!(warning.is_none());
        }
    }

    /// An unreadable or absent `model_type` must not silently downgrade a
    /// mode the operator asked for; the unconditional dimension asserts in
    /// `quantize_into_packed` remain the backstop for that case.
    #[test]
    fn unknown_model_type_passes_non_turbo4_modes_through() {
        let (effective, warning) = resolve_kv_cache_mode_for_model(KVCacheMode::Int8, "");
        assert_eq!(effective, KVCacheMode::Int8);
        assert!(warning.is_none());
    }
}
