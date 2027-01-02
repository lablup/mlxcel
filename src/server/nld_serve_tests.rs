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

//! Startup refusals for the Nemotron-Labs-Diffusion serve flags (#3792).

use std::path::Path;

use super::*;
use crate::server::diffusion_worker::tests::nld_config_dir;

fn other_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(dir.path().join("config.json"), r#"{"model_type": "llama"}"#).unwrap();
    dir
}

fn startup<'a>(
    model_path: &'a Path,
    generation_mode: Option<&'a str>,
    options: &'a NldServeOptions,
) -> NldServeStartup<'a> {
    NldServeStartup {
        model_path,
        generation_mode,
        options,
        parallel: false,
        draft_model: false,
        no_batch: false,
        serving_mode: ServingMode::Hybrid,
        max_batch_size: None,
        temperature: None,
    }
}

fn refusal(startup: &NldServeStartup<'_>) -> String {
    validate_startup(startup).expect_err("refused").to_string()
}

#[test]
fn a_non_ar_mode_is_refused_for_other_families_before_loading() {
    let none = NldServeOptions::default();
    let other = other_dir();
    for mode in ["diffusion", "linear_speculative"] {
        let err = refusal(&startup(other.path(), Some(mode), &none));
        assert!(
            err.contains(&format!("--generation-mode {mode} is only supported")),
            "{err}"
        );
    }
    validate_startup(&startup(other.path(), Some("ar"), &none)).unwrap();
    validate_startup(&startup(other.path(), None, &none)).unwrap();
    // A sampler flag is refused there too.
    let weighted = NldServeOptions {
        ar_weight: Some(0.5),
        ..NldServeOptions::default()
    };
    let err = refusal(&startup(other.path(), None, &weighted));
    assert!(err.contains("--ar-weight is only supported"), "{err}");
}

#[test]
fn a_non_ar_mode_is_refused_with_a_draft_model_parallelism_or_a_split_role() {
    let none = NldServeOptions::default();
    let nld = nld_config_dir("");
    for mode in ["diffusion", "linear_speculative"] {
        validate_startup(&startup(nld.path(), Some(mode), &none)).unwrap();
        let mut with_draft = startup(nld.path(), Some(mode), &none);
        with_draft.draft_model = true;
        assert!(refusal(&with_draft).contains("--draft-model"));
        let mut parallel = startup(nld.path(), Some(mode), &none);
        parallel.parallel = true;
        assert!(refusal(&parallel).contains("tensor or pipeline parallelism"));
        for role in [
            ServingMode::PrefillOnly,
            ServingMode::DecodeOnly,
            ServingMode::Router,
        ] {
            let mut split = startup(nld.path(), Some(mode), &none);
            split.serving_mode = role;
            assert!(refusal(&split).contains("hybrid serving role"), "{role:?}");
        }
    }
    // `ar` keeps all three.
    let mut ar = startup(nld.path(), Some("ar"), &none);
    ar.draft_model = true;
    ar.parallel = true;
    ar.serving_mode = ServingMode::DecodeOnly;
    validate_startup(&ar).unwrap();
    // The checkpoint's default mode counts.
    let diffusion = nld_config_dir(r#", "default_generation_mode": "diffusion""#);
    let mut with_draft = startup(diffusion.path(), None, &none);
    with_draft.draft_model = true;
    assert!(refusal(&with_draft).contains("--generation-mode diffusion"));
    with_draft.generation_mode = Some("ar");
    validate_startup(&with_draft).unwrap();
}

#[test]
fn the_sampler_flags_need_diffusion_mode() {
    let nld = nld_config_dir("");
    let flags = [
        NldServeOptions {
            sampler: Some("fixed".to_string()),
            ..NldServeOptions::default()
        },
        NldServeOptions {
            min_threshold: Some(0.3),
            ..NldServeOptions::default()
        },
        NldServeOptions {
            scaling_factor: Some(1.5),
            ..NldServeOptions::default()
        },
        NldServeOptions {
            num_to_transfer: Some(4),
            ..NldServeOptions::default()
        },
        NldServeOptions {
            max_transfer_per_step: Some(8),
            ..NldServeOptions::default()
        },
        NldServeOptions {
            ar_weight: Some(0.5),
            ..NldServeOptions::default()
        },
    ];
    for options in &flags {
        let flag = options.first_set().expect("one flag set");
        let want = format!("{flag} only applies with --generation-mode diffusion");
        for mode in [None, Some("ar"), Some("linear_speculative")] {
            assert!(refusal(&startup(nld.path(), mode, options)).contains(&want));
        }
        validate_startup(&startup(nld.path(), Some("diffusion"), options)).unwrap();
    }
    assert_eq!(NldServeOptions::default().first_set(), None);
}

#[test]
fn the_legacy_worker_refuses_flags_it_would_drop() {
    let none = NldServeOptions::default();
    let nld = nld_config_dir("");
    // `--no-batch` alone is fine: the legacy worker serves the checkpoint's
    // default mode.
    let mut legacy = startup(nld.path(), None, &none);
    legacy.no_batch = true;
    validate_startup(&legacy).unwrap();
    for mode in ["ar", "diffusion", "linear_speculative"] {
        let mut legacy = startup(nld.path(), Some(mode), &none);
        legacy.no_batch = true;
        let err = refusal(&legacy);
        assert!(
            err.contains("--generation-mode") && err.contains("--no-batch"),
            "{err}"
        );
    }
    let diffusion = nld_config_dir(r#", "default_generation_mode": "diffusion""#);
    let weighted = NldServeOptions {
        ar_weight: Some(0.5),
        ..NldServeOptions::default()
    };
    let mut legacy = startup(diffusion.path(), None, &weighted);
    legacy.no_batch = true;
    let err = refusal(&legacy);
    assert!(
        err.contains("--ar-weight") && err.contains("--no-batch"),
        "{err}"
    );
    // Other families keep `--generation-mode ar --no-batch`.
    let other = other_dir();
    let mut legacy = startup(other.path(), Some("ar"), &none);
    legacy.no_batch = true;
    validate_startup(&legacy).unwrap();
}

#[test]
fn the_serve_mode_is_the_flag_then_the_checkpoint_default() {
    let ar = nld_config_dir("");
    let diffusion = nld_config_dir(r#", "default_generation_mode": "diffusion""#);
    assert_eq!(
        resolve_serve_mode(ar.path(), None),
        Some(NldGenerationMode::Ar)
    );
    assert_eq!(
        resolve_serve_mode(ar.path(), Some("linear_speculative")),
        Some(NldGenerationMode::LinearSpeculative)
    );
    assert_eq!(
        resolve_serve_mode(diffusion.path(), None),
        Some(NldGenerationMode::Diffusion)
    );
    assert_eq!(
        resolve_serve_mode(diffusion.path(), Some("ar")),
        Some(NldGenerationMode::Ar)
    );
    assert_eq!(
        resolve_serve_mode(other_dir().path(), Some("diffusion")),
        None
    );
}

/// A MIR checkpoint directory with no weights.
pub(crate) fn mir_dir() -> tempfile::TempDir {
    use crate::models::mir::{MASK_TOKEN_ID, VOCAB_SIZE};
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("config.json"),
        format!(r#"{{"model_type": "deepseek_v4", "vocab_size": {VOCAB_SIZE}}}"#),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        format!(r#"{{"added_tokens": [{{"id": {MASK_TOKEN_ID}, "content": "[MASK]"}}]}}"#),
    )
    .unwrap();
    dir
}

#[test]
fn mir_modes_refuse_what_they_cannot_serve() {
    let none = NldServeOptions::default();
    let mir = mir_dir();
    for mode in ["diffusion", "linear_speculative"] {
        validate_startup(&startup(mir.path(), Some(mode), &none)).unwrap();
        for (want, change) in [
            (
                "--draft-model",
                (|s| s.draft_model = true) as fn(&mut NldServeStartup<'_>),
            ),
            ("tensor or pipeline parallelism", |s| s.parallel = true),
            ("--no-batch", |s| s.no_batch = true),
            ("hybrid serving role", |s| {
                s.serving_mode = ServingMode::DecodeOnly
            }),
            ("--max-batch-size 4", |s| s.max_batch_size = Some(4)),
            ("temperature 0.7", |s| s.temperature = Some(0.7)),
        ] {
            let mut bad = startup(mir.path(), Some(mode), &none);
            change(&mut bad);
            let err = refusal(&bad);
            assert!(err.contains(want), "{mode}: {err}");
            // Every one of them is fine for `ar`, with or without the flag.
            for ar in [None, Some("ar")] {
                bad.generation_mode = ar;
                validate_startup(&bad).unwrap();
            }
        }
        let mut fine = startup(mir.path(), Some(mode), &none);
        fine.max_batch_size = Some(1);
        fine.temperature = Some(0.0);
        validate_startup(&fine).unwrap();
    }

    // A block of 6 is for self-speculation only, and is refused before loading.
    let block = |length| NldServeOptions {
        mir: MirServeOptions {
            block_length: Some(length),
            ..MirServeOptions::default()
        },
        ..NldServeOptions::default()
    };
    let (six, eight) = (block(6), block(8));
    for (mode, options) in [
        ("linear_speculative", &six),
        ("linear_speculative", &eight),
        ("diffusion", &eight),
    ] {
        validate_startup(&startup(mir.path(), Some(mode), options)).unwrap();
    }
    let err = refusal(&startup(mir.path(), Some("diffusion"), &six));
    assert!(
        err.contains("diffusion must be 8, 16 or 32, got 6"),
        "{err}"
    );
    let err = refusal(&startup(mir.path(), None, &six));
    assert!(
        err.contains("--diffusion-block-length only applies"),
        "{err}"
    );

    let ordinary = tempfile::tempdir().unwrap();
    let config = r#"{"model_type": "deepseek_v4", "vocab_size": 129280}"#;
    std::fs::write(ordinary.path().join("config.json"), config).unwrap();
    for mode in ["diffusion", "linear_speculative"] {
        let err = refusal(&startup(ordinary.path(), Some(mode), &none));
        assert!(err.contains("other `deepseek_v4` checkpoints"), "{err}");
    }
    validate_startup(&startup(ordinary.path(), None, &none)).unwrap();
}

/// The router itself refuses, since it starts without a model to check. Were
/// it to go on, the missing models directory would end this test.
#[tokio::test]
async fn a_router_refuses_a_block_length_its_mode_does_not_take() {
    let block = |length| NldServeOptions {
        mir: MirServeOptions {
            block_length: length,
            ..MirServeOptions::default()
        },
        ..NldServeOptions::default()
    };
    for (mode, length) in [
        (Some("linear_speculative"), Some(6)),
        (Some("diffusion"), Some(8)),
        (Some("diffusion"), None),
        (Some("ar"), Some(6)),
        (None, Some(6)),
    ] {
        validate_router_block_length(mode, &block(length)).unwrap();
    }

    let missing = tempfile::tempdir().unwrap().path().join("missing");
    let startup = crate::server::ServerStartupConfig {
        router_models_dir: Some(missing),
        nld_generation_mode: Some("diffusion".to_string()),
        nld_diffusion: block(Some(6)),
        ..Default::default()
    };
    let started =
        crate::server::router_server::run_router_server(startup, Default::default(), None);
    let err = started.await.expect_err("refused").to_string();
    assert!(
        err.contains("diffusion must be 8, 16 or 32, got 6"),
        "{err}"
    );
}

#[test]
fn queueing_and_previews_follow_the_model_and_mode() {
    use crate::server::model_provider::uses_single_stream_queue_admission as single_stream;
    let mir = mir_dir();
    let nld = nld_config_dir("");
    let gemma = tempfile::tempdir().unwrap();
    let config = r#"{"model_type": "diffusion_gemma"}"#;
    std::fs::write(gemma.path().join("config.json"), config).unwrap();

    for (mode, canvas) in [
        (None, false),
        (Some("ar"), false),
        (Some("diffusion"), true),
        (Some("linear_speculative"), true),
    ] {
        assert_eq!(single_stream(mir.path(), mode), canvas, "{mode:?}");
        assert_eq!(supports_previews(mir.path(), mode), canvas, "{mode:?}");
        assert!(!supports_previews(nld.path(), mode));
        assert!(!supports_previews(other_dir().path(), mode));
    }
    assert!(supports_previews(gemma.path(), None));
}
