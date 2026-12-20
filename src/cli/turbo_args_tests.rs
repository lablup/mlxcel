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

//! Unit tests for the shared TurboQuant KV-cache CLI argument group.
//!
//! Resolution semantics for `resolve_kv_cache_mode` /
//! `env_fallback_cache_type_*` are covered by the larger suite in
//! `src/server/cli_input_tests.rs`, which exercises the same helpers via
//! the re-exports from `mlxcel::server`. The tests here pin down the
//! `apply_to_environment` translation that is unique to this module.

use mlxcel_core::cache::KVCacheMode;

use super::{TurboKvCacheArgs, resolve_effective_kv_cache_mode, resolve_kv_cache_mode};
// `std::env::set_var` / `remove_var` are not thread-safe. Tests that touch
// the process environment must serialize through the crate-wide
// `ENV_LOCK` — a per-module lock would race with the env
// mutations in unrelated modules of the same test binary.
use crate::test_support::env_lock::env_lock;

fn boundary_env_key() -> &'static str {
    mlxcel_core::cache::turbo::BOUNDARY_V_ENV
}

#[test]
fn apply_to_environment_translates_some_into_env_var() {
    let _guard = env_lock();
    // SAFETY: tests are serialized through `env_lock`.
    unsafe {
        std::env::remove_var(boundary_env_key());
    }

    let args = TurboKvCacheArgs {
        turbo_boundary_v: Some(4),
        ..TurboKvCacheArgs::default()
    };
    args.apply_to_environment();

    assert_eq!(
        std::env::var(boundary_env_key()).expect("env var must be set"),
        "4"
    );

    // SAFETY: tests are serialized through `env_lock`.
    unsafe {
        std::env::remove_var(boundary_env_key());
    }
}

#[test]
fn apply_to_environment_with_none_leaves_env_untouched() {
    let _guard = env_lock();
    // SAFETY: tests are serialized through `env_lock`.
    unsafe {
        std::env::set_var(boundary_env_key(), "preexisting");
    }

    let args = TurboKvCacheArgs::default();
    args.apply_to_environment();

    assert_eq!(
        std::env::var(boundary_env_key()).as_deref(),
        Ok("preexisting"),
        "None must be a no-op so caller-set env vars survive"
    );

    // SAFETY: tests are serialized through `env_lock`.
    unsafe {
        std::env::remove_var(boundary_env_key());
    }
}

#[test]
fn apply_to_environment_preserves_negative_inputs_for_runtime_clamping() {
    // The boundary-V parser inside mlxcel-core treats negative values as 0,
    // and the CLI surface forwards the integer verbatim. Pin that contract:
    // a negative `--turbo-boundary-v` must still set the env var so the
    // runtime is the single source of truth for clamping/validation.
    let _guard = env_lock();
    // SAFETY: tests are serialized through `env_lock`.
    unsafe {
        std::env::remove_var(boundary_env_key());
    }

    let args = TurboKvCacheArgs {
        turbo_boundary_v: Some(-1),
        ..TurboKvCacheArgs::default()
    };
    args.apply_to_environment();

    assert_eq!(
        std::env::var(boundary_env_key()).expect("env var must be set"),
        "-1"
    );

    // SAFETY: tests are serialized through `env_lock`.
    unsafe {
        std::env::remove_var(boundary_env_key());
    }
}

// Finding 1 — `--cache-type-k fp16 --cache-type-v turbo3` was
// rejected by the split-flag resolver even though the legacy
// `--kv-cache-mode fp16+turbo3` shorthand worked, and the help text on all
// three binaries advertises `fp16+turbo3` as a supported value. Pin the
// fixed arm so a regression on the split-flag path fails loudly.

/// K=fp16, V=turbo3 (canonical short form) → Turbo3Asym.
#[test]
fn resolve_split_flags_fp16_k_turbo3_v_returns_turbo3_asym() {
    let mode = resolve_kv_cache_mode(Some("fp16"), Some("turbo3"), None)
        .expect("fp16 + turbo3 split flags must resolve");
    assert_eq!(mode, KVCacheMode::Turbo3Asym);
}

#[test]
fn split_cache_flags_accept_exact_llama_f16_alias() {
    let mode = resolve_kv_cache_mode(Some("f16"), Some("f16"), None)
        .expect("llama.cpp f16 cache spelling must resolve");
    assert_eq!(mode, KVCacheMode::Fp16);
}

#[test]
fn split_cache_flags_do_not_translate_ggml_quantizers() {
    for unsupported in ["q8_0", "q4_0"] {
        let error = resolve_kv_cache_mode(Some(unsupported), Some("f16"), None)
            .expect_err("a GGML quantizer must not alias different cache math");
        assert!(error.contains(unsupported), "{error}");
    }
}

/// K=fp16, V=turbo3-asym (explicit alias) → Turbo3Asym.
#[test]
fn resolve_split_flags_fp16_k_turbo3_asym_v_returns_turbo3_asym() {
    let mode = resolve_kv_cache_mode(Some("fp16"), Some("turbo3-asym"), None)
        .expect("fp16 + turbo3-asym split flags must resolve");
    assert_eq!(mode, KVCacheMode::Turbo3Asym);
}

/// K=fp16, V=fp16+turbo3 (canonical long form, accepted by `KVCacheMode::from_str`).
#[test]
fn resolve_split_flags_fp16_k_fp16_plus_turbo3_v_returns_turbo3_asym() {
    let mode = resolve_kv_cache_mode(Some("fp16"), Some("fp16+turbo3"), None)
        .expect("fp16 + fp16+turbo3 split flags must resolve");
    assert_eq!(mode, KVCacheMode::Turbo3Asym);
}

/// Symmetric Turbo3 is intentionally not offered (see `KVCacheMode::Turbo3Asym`
/// docs). K=turbo3 + V=turbo3 must fail and the error message must list the
/// supported pairs, including the new `fp16 / turbo3` row.
#[test]
fn resolve_split_flags_symmetric_turbo3_is_rejected_with_helpful_error() {
    let err = resolve_kv_cache_mode(Some("turbo3"), Some("turbo3"), None)
        .expect_err("symmetric turbo3 must be rejected");
    assert!(
        err.contains("unsupported"),
        "error must explain that the pair is unsupported, got: {err}"
    );
    assert!(
        err.contains("fp16   / turbo3"),
        "error must list the supported `fp16 / turbo3` row, got: {err}"
    );
}

// ---------------------------------------------------------------------------
// Model-aware second stage (issue #1350)
// ---------------------------------------------------------------------------

/// Write a minimal model directory carrying just the `model_type` the
/// resolver reads.
fn model_dir_with_type(model_type: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        format!("{{\"model_type\": \"{model_type}\"}}"),
    )
    .expect("write config.json");
    dir
}

/// The reproduction from issue #1350: `--kv-cache-mode turbo4` on
/// `glm4-flash-4bit` produced 40 tokens of `!`. The mode never reaches the
/// cache now.
#[test]
fn turbo4_on_an_mla_latent_family_resolves_to_fp16_with_a_warning() {
    let dir = model_dir_with_type("glm4_moe_lite");
    let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Turbo4, dir.path());
    assert_eq!(mode, KVCacheMode::Fp16);
    let warning = warning.expect("a substitution must be explained");
    assert!(warning.contains("glm4_moe_lite"), "{warning}");
    assert!(warning.contains("turbo4"), "{warning}");
}

/// The quieter half of the same defect: the asymmetric modes quantize `k_pe`,
/// a key stream, on these families. They are refused too.
#[test]
fn asymmetric_modes_on_an_mla_latent_family_resolve_to_fp16() {
    let dir = model_dir_with_type("kimi_linear");
    for requested in [
        KVCacheMode::Turbo4Asym,
        KVCacheMode::Turbo3Asym,
        KVCacheMode::Turbo4Delegated,
    ] {
        let (mode, warning) = resolve_effective_kv_cache_mode(requested, dir.path());
        assert_eq!(mode, KVCacheMode::Fp16, "{requested}");
        assert!(warning.is_some(), "{requested}");
    }
}

/// The fallback the CLI banner has always described.
#[test]
fn turbo4_on_a_non_allowlisted_family_resolves_to_turbo4_asym() {
    let dir = model_dir_with_type("llama");
    let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Turbo4, dir.path());
    assert_eq!(mode, KVCacheMode::Turbo4Asym);
    assert!(warning.expect("must warn").contains("llama"));
}

#[test]
fn turbo4_on_an_allowlisted_family_is_left_alone() {
    let dir = model_dir_with_type("qwen3_5");
    let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Turbo4, dir.path());
    assert_eq!(mode, KVCacheMode::Turbo4);
    assert!(warning.is_none());
}

/// An ordinary family keeps every mode it could run before, so this stage
/// cannot change what an existing deployment serves.
#[test]
fn an_ordinary_family_keeps_every_other_mode() {
    let dir = model_dir_with_type("llama");
    for requested in [
        KVCacheMode::Fp16,
        KVCacheMode::Int8,
        KVCacheMode::Turbo4Asym,
        KVCacheMode::Turbo3Asym,
        KVCacheMode::Turbo4Delegated,
    ] {
        let (mode, warning) = resolve_effective_kv_cache_mode(requested, dir.path());
        assert_eq!(mode, requested);
        assert!(warning.is_none());
    }
}

/// A directory with no readable `config.json` must pass the request through
/// rather than invent a downgrade for a model it could not identify.
#[test]
fn an_unreadable_config_passes_the_requested_mode_through() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Turbo4Asym, dir.path());
    assert_eq!(mode, KVCacheMode::Turbo4Asym);
    assert!(warning.is_none());

    std::fs::write(dir.path().join("config.json"), "not json").expect("write");
    let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Turbo4Asym, dir.path());
    assert_eq!(mode, KVCacheMode::Turbo4Asym);
    assert!(warning.is_none());
}

// ── GGML KV cache type diagnostics (issue #1445) ────────────────────────────

#[test]
fn f16_is_the_one_ggml_kv_spelling_mlxcel_answers() {
    // The only value the two vocabularies share: b10621's `f16` and mlxcel's
    // FP16 KV storage are the same unquantized half-precision cache, so it is
    // aliased rather than rejected.
    for value in ["f16", "F16", "fp16"] {
        assert_eq!(
            resolve_kv_cache_mode(Some(value), Some(value), None),
            Ok(KVCacheMode::Fp16),
            "--cache-type-k {value} must resolve to FP16 storage"
        );
    }
}

#[test]
fn every_other_ggml_quantizer_is_rejected_with_its_own_explanation() {
    // Explicitly NOT mapped onto a TurboQuant mode: `q8_0` is block-wise with
    // a per-block scale, mlxcel's `int8` is per-token absmax, and the Turbo
    // modes are PolarQuant with a Walsh-Hadamard rotation. None of them is
    // numerically equivalent, and naming similarity is not evidence.
    for value in [
        "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1", "f32", "bf16",
    ] {
        // `f32` and `bf16` are unquantized GGML float types, not quantizers,
        // so they get their own sentence. Conflating the two would tell an
        // operator something untrue about b10621.
        let expected_reason = if matches!(value, "f32" | "bf16") {
            "unquantized GGML float type"
        } else {
            "GGML KV cache quantizer"
        };
        for (k, v) in [(Some(value), None), (None, Some(value))] {
            let err =
                resolve_kv_cache_mode(k, v, None).expect_err(&format!("{value} must be rejected"));
            assert!(
                err.contains(value),
                "the diagnostic must quote the requested value: {err}"
            );
            assert!(
                err.contains(expected_reason),
                "the diagnostic must name the platform limitation: {err}"
            );
            assert!(
                err.contains("Use instead: f16"),
                "the diagnostic must offer the mlxcel alternatives: {err}"
            );
            assert!(
                err.contains("docs/turbo-kv-cache.md"),
                "the diagnostic must point at the reference: {err}"
            );
        }
    }
}

#[test]
fn a_value_outside_both_vocabularies_lists_what_mlxcel_accepts() {
    let err = resolve_kv_cache_mode(Some("q3_k_m"), None, None).expect_err("unknown");
    assert!(err.contains("q3_k_m"), "{err}");
    assert!(err.contains("not a recognised KV cache type"), "{err}");
    assert!(err.contains("turbo4-delegated"), "{err}");
}

#[test]
fn no_kv_cache_diagnostic_carries_collapsed_indentation() {
    for value in ["q8_0", "q3_k_m"] {
        let err = resolve_kv_cache_mode(Some(value), None, None).expect_err("rejected");
        for line in err.lines() {
            assert!(
                !line.trim().contains("   "),
                "diagnostic line carries collapsed indentation: {line:?}"
            );
        }
    }
}

// ── Quantized MLA latent (issue #3155) ──────────────────────────────────────

/// A DeepSeek-VL2 checkpoint as shipped: the decoder under `language_config`
/// with no `model_type` of its own.
fn deepseek_vl2_model_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type": "deepseek_vl_v2", "language_config": {"kv_lora_rank": 512, "qk_rope_head_dim": 64, "num_attention_heads": 16, "num_hidden_layers": 4}}"#,
    )
    .expect("write config.json");
    dir
}

/// `int8` on DeepSeek V2 is kept in both absorption states: it stores the
/// affine latent under absorbed decode and per-head rows without it. The
/// DeepSeek-VL2 wrapper runs the same decoder and is resolved as it.
#[test]
fn int8_is_kept_on_deepseek_v2_and_stores_the_latent_when_absorbed() {
    let absorbed = mlxcel_core::mla::absorbed_enabled();
    for (family, dir) in [
        ("deepseek_v2", model_dir_with_type("deepseek_v2")),
        ("deepseek_vl_v2", deepseek_vl2_model_dir()),
    ] {
        let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Int8, dir.path());
        assert_eq!(mode, KVCacheMode::Int8, "{family}");
        assert!(warning.is_none(), "{family}: {warning:?}");
        assert_eq!(
            super::model_stores_quantized_latent(KVCacheMode::Int8, dir.path()),
            absorbed,
            "{family}"
        );
        assert!(!super::model_stores_quantized_latent(
            KVCacheMode::Fp16,
            dir.path()
        ));
    }
}

/// A Turbo request on DeepSeek-VL2 follows the `deepseek_v2` rule: under
/// absorbed decode it would push the decoder onto the decompressed cache, so
/// it resolves to the fp16 latent, and without absorption it is kept.
#[test]
fn turbo_on_deepseek_vl2_follows_its_deepseek_v2_decoder() {
    let absorbed = mlxcel_core::mla::absorbed_enabled();
    let vl2 = deepseek_vl2_model_dir();
    let v2 = model_dir_with_type("deepseek_v2");
    for requested in [KVCacheMode::Turbo4Asym, KVCacheMode::Turbo3Asym] {
        let (vl2_mode, vl2_warning) = resolve_effective_kv_cache_mode(requested, vl2.path());
        let (v2_mode, _) = resolve_effective_kv_cache_mode(requested, v2.path());
        assert_eq!(vl2_mode, v2_mode, "{requested}");
        let expected = if absorbed {
            KVCacheMode::Fp16
        } else {
            requested
        };
        assert_eq!(vl2_mode, expected, "{requested}");
        assert_eq!(
            vl2_warning.is_some(),
            absorbed,
            "{requested}: {vl2_warning:?}"
        );
    }
}

/// A non-MLA family keeps per-token int8, a `DeepSeekV3Attention` family keeps
/// int8 as the affine latent in every absorption state (#3160), as does
/// LongCat (#3161), and a latent-pair family that does not read its cache
/// through the latent view yet keeps fp16.
#[test]
fn only_latent_view_families_store_a_quantized_latent() {
    let llama = model_dir_with_type("llama");
    let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Int8, llama.path());
    assert_eq!(mode, KVCacheMode::Int8);
    assert!(warning.is_none());
    assert!(!super::model_stores_quantized_latent(
        KVCacheMode::Int8,
        llama.path()
    ));

    for family in [
        "deepseek_v3",
        "kimi_vl",
        "youtu_vl",
        "kimi_linear",
        "kimi_k3",
        "longcat_flash",
        "longcat_flash_ngram",
        "longcat_flash_sparse",
    ] {
        let dir = model_dir_with_type(family);
        let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Int8, dir.path());
        assert_eq!(mode, KVCacheMode::Int8, "{family}");
        assert!(warning.is_none(), "{family}: {warning:?}");
        assert!(
            super::model_stores_quantized_latent(KVCacheMode::Int8, dir.path()),
            "{family}"
        );
        assert!(!super::model_stores_quantized_latent(
            KVCacheMode::Fp16,
            dir.path()
        ));
    }

    // The original LongCat-Flash-Lite-Sparse config has no `model_type`
    // (#2362); its architecture alone picks the family's rules.
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["LongcatCausalLM"]}"#,
    )
    .expect("write config.json");
    let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Int8, dir.path());
    assert_eq!(mode, KVCacheMode::Int8);
    assert!(warning.is_none(), "{warning:?}");
    assert!(super::model_stores_quantized_latent(
        KVCacheMode::Int8,
        dir.path()
    ));

    let others = mlxcel_core::mla::MLA_LATENT_CACHE_FAMILIES
        .iter()
        .filter(|family| !mlxcel_core::mla::stores_quantized_latent_pair(family));
    for &family in others {
        let dir = model_dir_with_type(family);
        let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Int8, dir.path());
        assert_eq!(mode, KVCacheMode::Fp16, "{family}");
        assert!(warning.is_some(), "{family}");
        assert!(!super::model_stores_quantized_latent(
            KVCacheMode::Int8,
            dir.path()
        ));
    }
}

/// 4-bit failed the #3155 quality gate, so `int4` is not a KV cache mode on
/// either flag surface.
#[test]
fn int4_is_rejected_on_both_flag_surfaces() {
    assert!(resolve_kv_cache_mode(None, None, Some("int4")).is_err());
    assert!(resolve_kv_cache_mode(Some("int4"), Some("int4"), None).is_err());
}

/// A DSA config whose `[kv_latent | indexer key]` slot is not a whole number
/// of affine groups keeps fp16 from startup; the shipping 512 + 128 geometry
/// and the config defaults pass, and the rule reads nothing for fp16 or for a
/// family with no indexer key (#3163).
#[test]
fn a_dsa_key_slot_the_codec_cannot_group_is_refused_at_startup() {
    use serde_json::json;
    let cfg = |rank: u64, index: u64| json!({ "kv_lora_rank": rank, "index_head_dim": index });
    let int8 = KVCacheMode::Int8;
    for family in ["deepseek_v32", "deepseek_v3.2", "glm_moe_dsa", "hy_v4"] {
        assert!(super::dsa_key_slot_refusal(&cfg(512, 128), family, int8).is_none());
        assert!(super::dsa_key_slot_refusal(&json!({}), family, int8).is_none());
        let reason = super::dsa_key_slot_refusal(&cfg(512, 100), family, int8)
            .expect("a 612-wide slot is not a whole number of groups");
        assert!(reason.contains("612"), "{reason}");
        assert!(super::dsa_key_slot_refusal(&cfg(500, 140), family, int8).is_some());
        assert!(super::dsa_key_slot_refusal(&cfg(512, 100), family, KVCacheMode::Fp16).is_none());
    }
    assert!(super::dsa_key_slot_refusal(&cfg(512, 100), "deepseek_v3", int8).is_none());
}

/// End to end on a model directory: `int8` on a DSA model resolves to fp16
/// with a warning and stores no quantized latent, since the families missed
/// the top-k overlap gate of #3163 and are not quantized-latent families.
#[test]
fn int8_on_a_dsa_model_still_resolves_to_fp16() {
    for family in ["deepseek_v32", "deepseek_v3.2", "glm_moe_dsa", "hy_v4"] {
        let dir = model_dir_with_type(family);
        let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Int8, dir.path());
        assert_eq!(mode, KVCacheMode::Fp16, "{family}");
        let warning = warning.expect("the substitution must be explained");
        assert!(
            warning.contains(family) && warning.contains("Using fp16"),
            "{warning}"
        );
        assert!(!super::model_stores_quantized_latent(
            KVCacheMode::Int8,
            dir.path()
        ));
    }
}

/// `fp8` / `fp8_e4m3` select FP8 paged pool storage for K and V together
/// (issue #3666); a mixed pair names both values.
#[test]
fn fp8_cache_type_pair_resolves_and_mixed_pairs_are_rejected() {
    for (k, v) in [("fp8", "fp8"), ("fp8_e4m3", "fp8"), ("FP8", "fp8_e4m3")] {
        assert_eq!(
            resolve_kv_cache_mode(Some(k), Some(v), None).unwrap(),
            KVCacheMode::Fp8E4m3,
            "{k}/{v}"
        );
    }
    for (k, v) in [
        (Some("fp8"), Some("f16")),
        (Some("f16"), Some("fp8")),
        (Some("fp8"), None),
        (Some("int8"), Some("fp8")),
    ] {
        let err = resolve_kv_cache_mode(k, v, None).unwrap_err();
        assert!(err.contains("fp8_e4m3"), "{err}");
        assert!(
            err.contains("--cache-type-k") && err.contains("--cache-type-v"),
            "{err}"
        );
    }
    // The legacy shorthand spells it too.
    assert_eq!(
        resolve_kv_cache_mode(None, None, Some("fp8")).unwrap(),
        KVCacheMode::Fp8E4m3
    );
    // `f16` restores fp16.
    assert_eq!(
        resolve_kv_cache_mode(Some("f16"), Some("f16"), None).unwrap(),
        KVCacheMode::Fp16
    );
    // Display round-trips.
    assert_eq!(
        KVCacheMode::Fp8E4m3
            .to_string()
            .parse::<KVCacheMode>()
            .unwrap(),
        KVCacheMode::Fp8E4m3
    );
    assert_eq!(KVCacheMode::Fp8E4m3.dense_storage_mode(), KVCacheMode::Fp16);
}

/// `q4` (alias `q4_gs32`) selects the 4-bit group-32 store on both sides
/// together; a mixed pair or a single side names the rule (issue #4134).
#[test]
fn q4_cache_type_pair_resolves_and_mixed_pairs_are_rejected() {
    for (k, v) in [("q4", "q4"), ("q4_gs32", "q4"), ("Q4", "q4_gs32")] {
        assert_eq!(
            resolve_kv_cache_mode(Some(k), Some(v), None).unwrap(),
            KVCacheMode::Q4,
            "{k}/{v}"
        );
    }
    assert_eq!(
        resolve_kv_cache_mode(None, None, Some("q4")).unwrap(),
        KVCacheMode::Q4
    );
    for (k, v) in [
        (Some("q4"), Some("f16")),
        (Some("f16"), Some("q4")),
        (Some("q4"), None),
        (Some("int8"), Some("q4")),
    ] {
        let err = resolve_kv_cache_mode(k, v, None).unwrap_err();
        assert!(
            err.contains("--cache-type-k") && err.contains("--cache-type-v"),
            "{k:?}/{v:?}: {err}"
        );
    }
    assert_eq!(
        KVCacheMode::Q4.to_string().parse::<KVCacheMode>().unwrap(),
        KVCacheMode::Q4
    );
}

/// `q4` is kept on a Muse Glimmer directory and falls back to fp16 with a
/// warning on every other family, including one whose config has no readable
/// family (issue #4134).
#[test]
fn q4_resolves_per_family_from_the_model_directory() {
    let dir = model_dir_with_type("muse_glimmer");
    assert_eq!(
        resolve_effective_kv_cache_mode(KVCacheMode::Q4, dir.path()),
        (KVCacheMode::Q4, None)
    );
    let dir = model_dir_with_type("llama");
    let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Q4, dir.path());
    assert_eq!(mode, KVCacheMode::Fp16);
    assert!(warning.is_some_and(|w| w.contains("q4")));
    let empty = tempfile::tempdir().expect("tempdir");
    let (mode, warning) = resolve_effective_kv_cache_mode(KVCacheMode::Q4, empty.path());
    assert_eq!(mode, KVCacheMode::Fp16);
    assert!(warning.is_some());
}
