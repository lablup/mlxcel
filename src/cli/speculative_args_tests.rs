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

//! Unit tests for the `SpeculativeArgs` clap group and helpers.
//!
//! Env-var tests acquire [`crate::test_support::env_lock`] before any
//! `set_var` / `remove_var` call. The process environment is global, and
//! cargo's default test runner runs every `#[test]` in this binary across
//! a thread pool — see the module-level docs on `env_lock` for the full
//! rationale.

use super::{
    DEFAULT_DFLASH_BLOCK_SIZE, DEFAULT_MTP_BLOCK_SIZE, SpeculativeArgs,
    default_block_size_for_kind, env_fallback_draft_block_size, env_fallback_draft_kind,
    resolve_draft_block_size, user_selectable_kinds,
};
use crate::cli::draft_block_policy::TargetQuantization;
use crate::test_support::env_lock::env_lock;
use mlxcel_core::drafter::DrafterKind;

#[test]
fn parse_kind_accepts_dflash_and_mtp() {
    let args = SpeculativeArgs {
        draft_kind: Some("dflash".to_string()),
        draft_block_size: None,
    };
    assert_eq!(args.parse_kind().unwrap(), Some(DrafterKind::Dflash));

    let args = SpeculativeArgs {
        draft_kind: Some("mtp".to_string()),
        draft_block_size: None,
    };
    assert_eq!(args.parse_kind().unwrap(), Some(DrafterKind::Mtp));
}

#[test]
fn parse_kind_returns_none_when_unset() {
    let args = SpeculativeArgs::default();
    assert!(args.parse_kind().unwrap().is_none());
}

#[test]
fn parse_kind_rejects_internal_mtp_with_helpful_error() {
    // internal-mtp is intentionally NOT user-selectable on the CLI; it is
    // auto-detected from the target checkpoint. The error
    // message must explain this so an operator typing the flag gets a
    // hint instead of "unknown value".
    let args = SpeculativeArgs {
        draft_kind: Some("internal-mtp".to_string()),
        draft_block_size: None,
    };
    let err = args.parse_kind().expect_err("must reject internal-mtp");
    let msg = err.to_string();
    assert!(
        msg.contains("not user-selectable"),
        "error message should explain why: {msg}"
    );
}

#[test]
fn parse_kind_rejects_unknown_with_known_values_in_error() {
    let args = SpeculativeArgs {
        draft_kind: Some("bogus".to_string()),
        draft_block_size: None,
    };
    let err = args.parse_kind().expect_err("must reject bogus");
    let msg = err.to_string();
    assert!(msg.contains("dflash"), "should list dflash: {msg}");
    assert!(msg.contains("mtp"), "should list mtp: {msg}");
}

#[test]
fn user_selectable_kinds_excludes_internal_mtp() {
    let kinds = user_selectable_kinds();
    assert!(kinds.contains(&"dflash"));
    assert!(kinds.contains(&"mtp"));
    assert!(kinds.contains(&"full-model"), "#2757");
    assert!(
        !kinds.contains(&"internal-mtp"),
        "internal-mtp should not be user-selectable"
    );
    assert_eq!(kinds.len(), 3);
}

#[test]
fn default_block_size_for_mtp_is_4() {
    assert_eq!(default_block_size_for_kind(DrafterKind::Mtp), 4);
    assert_eq!(DEFAULT_MTP_BLOCK_SIZE, 4);
}

#[test]
fn default_block_size_for_dflash_is_16() {
    // Matches https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/qwen3_dflash/config.py#L31
    // and DEFAULT_BLOCK_SIZE in mlxcel_core::drafter::dflash::round_loop.
    assert_eq!(default_block_size_for_kind(DrafterKind::Dflash), 16);
    assert_eq!(DEFAULT_DFLASH_BLOCK_SIZE, 16);
}

#[test]
fn default_block_size_for_internal_mtp_shares_dflash_default() {
    // InternalMtp has no CLI surface of its own yet; for now it shares the
    // DFlash 16-token default so the helper stays exhaustive over every
    // variant.
    assert_eq!(
        default_block_size_for_kind(DrafterKind::InternalMtp),
        DEFAULT_DFLASH_BLOCK_SIZE
    );
}

#[test]
fn resolve_draft_block_size_uses_override_when_provided() {
    // An explicit override always wins, even against a drafter path whose
    // own config declares a different value.
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type": "qwen3_5_mtp", "block_size": 3}"#,
    )
    .expect("write config.json");
    assert_eq!(
        resolve_draft_block_size(
            Some(8),
            DrafterKind::Mtp,
            dir.path(),
            None,
            TargetQuantization::Unknown
        ),
        8
    );
    assert_eq!(
        resolve_draft_block_size(
            Some(32),
            DrafterKind::Dflash,
            dir.path(),
            None,
            TargetQuantization::Unknown
        ),
        32
    );
}

#[test]
fn resolve_draft_block_size_falls_back_to_per_kind_default_without_a_drafter_hint() {
    // No config.json at all (nonexistent path). DFlash never peeks, and
    // an MTP drafter with no discoverable config falls back to the flat
    // Gemma-4-derived constant.
    let missing = std::path::Path::new("/nonexistent/mlxcel-drafter-test-path");
    assert_eq!(
        resolve_draft_block_size(
            None,
            DrafterKind::Mtp,
            missing,
            None,
            TargetQuantization::Unknown
        ),
        4
    );
    assert_eq!(
        resolve_draft_block_size(
            None,
            DrafterKind::Dflash,
            missing,
            None,
            TargetQuantization::Unknown
        ),
        16
    );
}

#[test]
fn resolve_draft_block_size_honors_the_qwen35_mtp_drafters_own_configured_value() {
    // Issue #1165 hardening: a Qwen 3.5 MTP drafter's own `block_size`
    // (the published checkpoint declares 3) must win over the flat
    // Gemma-4-derived MTP constant (4) when the operator passes no
    // explicit `--draft-block-size` override.
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type": "qwen3_5_mtp", "block_size": 3}"#,
    )
    .expect("write config.json");
    assert_eq!(
        resolve_draft_block_size(
            None,
            DrafterKind::Mtp,
            dir.path(),
            None,
            TargetQuantization::Unknown
        ),
        3
    );
}

#[test]
fn resolve_draft_block_size_derives_inkling_default_from_the_mtp_layer_count() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{
            "text_config": {
                "hidden_size": 8,
                "vocab_size": 8,
                "num_mtp_layers": 8
            }
        }"#,
    )
    .expect("write config.json");
    assert_eq!(
        resolve_draft_block_size(
            None,
            DrafterKind::Mtp,
            dir.path(),
            None,
            TargetQuantization::Unknown
        ),
        10
    );
    assert_eq!(
        resolve_draft_block_size(
            Some(6),
            DrafterKind::Mtp,
            dir.path(),
            None,
            TargetQuantization::Unknown
        ),
        6,
        "an explicit CLI value must override Inkling's n + 2 default"
    );
}

/// The published `LiquidAI/LFM2.5-2.6B-DSpark` config, trimmed to the
/// fields the block-size peek reads (issue #1339).
const DSPARK_CONFIG: &str = r#"{
    "architectures": ["Lfm2DSparkDraftModel"],
    "model_type": "qwen3",
    "hidden_size": 2048,
    "block_size": 9,
    "dflash_config": {"mask_token_id": 125017, "target_layer_ids": [2, 9, 17, 21, 27], "num_target_layers": 30},
    "markov_rank": 256,
    "rope_is_neox_style": false
}"#;

#[test]
fn resolve_draft_block_size_defaults_a_dspark_drafter_to_its_runtime_verify_width() {
    // A DSpark `block_size` counts proposals (9); the verify width is one
    // more, and the runtime default is the eight-row width, so neither the
    // flat DFlash 16 nor the raw 9 may be used.
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), DSPARK_CONFIG).expect("write config.json");
    assert_eq!(
        resolve_draft_block_size(
            None,
            DrafterKind::Dflash,
            dir.path(),
            None,
            TargetQuantization::Unknown
        ),
        8
    );
    assert_eq!(
        resolve_draft_block_size(
            Some(10),
            DrafterKind::Dflash,
            dir.path(),
            None,
            TargetQuantization::Unknown
        ),
        10,
        "an explicit --draft-block-size restores the trained width"
    );
}

#[test]
fn resolve_draft_block_size_honors_a_dspark_runtime_block_size_up_to_the_trained_width() {
    let dir = tempfile::tempdir().expect("tempdir");
    let with_runtime = DSPARK_CONFIG.replace(
        "\"markov_rank\": 256,",
        "\"markov_rank\": 256, \"runtime_block_size\": 12,",
    );
    std::fs::write(dir.path().join("config.json"), with_runtime).expect("write config.json");
    // 12 requested rows exceed the trained 10, so the width caps at 10.
    assert_eq!(
        resolve_draft_block_size(
            None,
            DrafterKind::Dflash,
            dir.path(),
            None,
            TargetQuantization::Unknown
        ),
        10
    );
}

#[test]
fn resolve_draft_block_size_keeps_the_flat_default_for_a_plain_dflash_drafter() {
    // A Qwen 3.5 DFlash checkpoint (no `markov_rank`) keeps the flat 16: its
    // `block_size` already counts the bonus row and the round loop reads it
    // from the loaded config, not from this peek.
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["DFlashDraftModel"], "block_size": 16, "dflash_config": {"mask_token_id": 248070}}"#,
    )
    .expect("write config.json");
    assert_eq!(
        resolve_draft_block_size(
            None,
            DrafterKind::Dflash,
            dir.path(),
            None,
            TargetQuantization::Unknown
        ),
        DEFAULT_DFLASH_BLOCK_SIZE
    );
}

#[test]
fn resolve_draft_block_size_ignores_block_size_from_a_non_qwen35_mtp_drafter() {
    // A Gemma 4 assistant drafter (or any non-`qwen3_5_mtp` model_type)
    // must not have a same-named `block_size` field misread as the hint;
    // the flat per-kind default still applies.
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type": "gemma4_assistant", "block_size": 7}"#,
    )
    .expect("write config.json");
    assert_eq!(
        resolve_draft_block_size(
            None,
            DrafterKind::Mtp,
            dir.path(),
            None,
            TargetQuantization::Unknown
        ),
        4
    );
}

#[test]
fn env_fallback_draft_kind_keeps_cli_when_set() {
    // Acquire ENV_LOCK before any env mutation. Drop the guard at the
    // end of the test (after `remove_var`) so the next test only runs
    // against a clean env. SAFETY for set_var/remove_var: the lock
    // serializes all env-mutation tests in this crate's test binary.
    let _guard = env_lock();
    unsafe {
        std::env::set_var("MLXCEL_DRAFT_KIND", "dflash");
    }
    let mut value = Some("mtp".to_string());
    env_fallback_draft_kind(&mut value, &mut Vec::new());
    assert_eq!(value, Some("mtp".to_string()), "CLI must win on conflict");
    unsafe {
        std::env::remove_var("MLXCEL_DRAFT_KIND");
    }
}

#[test]
fn env_fallback_draft_kind_fills_from_env_when_cli_unset() {
    let _guard = env_lock();
    unsafe {
        std::env::set_var("MLXCEL_DRAFT_KIND", "mtp");
    }
    let mut value = None;
    env_fallback_draft_kind(&mut value, &mut Vec::new());
    assert_eq!(value, Some("mtp".to_string()));
    unsafe {
        std::env::remove_var("MLXCEL_DRAFT_KIND");
    }
}

#[test]
fn env_fallback_draft_block_size_keeps_cli_when_set() {
    let _guard = env_lock();
    unsafe {
        std::env::set_var("MLXCEL_DRAFT_BLOCK_SIZE", "8");
    }
    let mut value = Some(16);
    env_fallback_draft_block_size(&mut value, &mut Vec::new());
    assert_eq!(value, Some(16), "CLI must win on conflict");
    unsafe {
        std::env::remove_var("MLXCEL_DRAFT_BLOCK_SIZE");
    }
}

#[test]
fn env_fallback_draft_block_size_fills_from_env_when_cli_unset() {
    let _guard = env_lock();
    unsafe {
        std::env::set_var("MLXCEL_DRAFT_BLOCK_SIZE", "8");
    }
    let mut value = None;
    env_fallback_draft_block_size(&mut value, &mut Vec::new());
    assert_eq!(value, Some(8));
    unsafe {
        std::env::remove_var("MLXCEL_DRAFT_BLOCK_SIZE");
    }
}

#[test]
fn env_fallback_draft_block_size_ignores_unparseable_env() {
    let _guard = env_lock();
    unsafe {
        std::env::set_var("MLXCEL_DRAFT_BLOCK_SIZE", "not-a-number");
    }
    let mut value = None;
    env_fallback_draft_block_size(&mut value, &mut Vec::new());
    assert_eq!(
        value, None,
        "unparseable env must leave value unset (warn-and-ignore)"
    );
    unsafe {
        std::env::remove_var("MLXCEL_DRAFT_BLOCK_SIZE");
    }
}

#[test]
fn draft_max_fallback_precedence_table() {
    use super::resolve_draft_max_fallback;
    // Nothing set: the legacy LLAMA_ARG_DRAFT_MAX applies.
    assert_eq!(
        resolve_draft_max_fallback(16, false, None, Some("8"), &mut Vec::new()),
        8
    );
    // Any CLI spelling (--draft, --draft-n, --draft-max, --spec-draft-n-max;
    // the --draft-n omission was the #1488 review regression) beats it.
    assert_eq!(
        resolve_draft_max_fallback(24, true, None, Some("8"), &mut Vec::new()),
        24
    );
    // The canonical LLAMA_ARG_SPEC_DRAFT_N_MAX beats it (clap already
    // injected its value into `current`).
    assert_eq!(
        resolve_draft_max_fallback(12, false, Some("12"), Some("8"), &mut Vec::new()),
        12
    );
    // Unparseable legacy value is ignored, with a startup notice naming it
    // (#2697: reported once logging exists, not logged into nothing).
    let mut notices = Vec::new();
    assert_eq!(
        resolve_draft_max_fallback(16, false, None, Some("lots"), &mut notices),
        16
    );
    assert!(
        notices.len() == 1 && notices[0].contains("LLAMA_ARG_DRAFT_MAX=\"lots\""),
        "{notices:?}"
    );
    // No env at all: the default stands.
    assert_eq!(
        resolve_draft_max_fallback(16, false, None, None, &mut Vec::new()),
        16
    );
}

#[test]
fn resolve_draft_block_size_runs_the_raon_dflash2_drafter_at_its_measured_width() {
    // Issue #3436: the checkpoint trains 8-row blocks, but the default is the
    // measured width, 3 rows (two drafts) since #3458; the flat 16 is past its
    // trained block.
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["DFlash2DraftModel"], "block_size": 8, "dflash_config": {"block_size": 8}}"#,
    )
    .expect("write config.json");
    let resolve = |flag| {
        resolve_draft_block_size(
            flag,
            DrafterKind::Dflash,
            dir.path(),
            None,
            TargetQuantization::Unknown,
        )
    };
    assert_eq!(resolve(None), 3);
    assert_eq!(resolve(Some(7)), 7, "an explicit --draft-block-size wins");
}

/// Issue #3263: the Mellum checkpoint passed again as its own drafter runs at
/// its head's width (`num_nextn_predict_layers + 1` = 2), not the flat MTP
/// default, because its verify replays each row as a decode step.
#[test]
fn resolve_draft_block_size_runs_the_mellum_head_at_its_configured_width() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type": "mellum", "num_nextn_predict_layers": 1}"#,
    )
    .expect("write config.json");
    let resolve = |override_value| {
        resolve_draft_block_size(
            override_value,
            DrafterKind::Mtp,
            dir.path(),
            None,
            TargetQuantization::Unknown,
        )
    };
    assert_eq!(resolve(None), 2);
    assert_eq!(resolve(Some(4)), 4);
}
