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

//! Tests for `mlxcel generate --generation-mode` on MIR checkpoints: the
//! refusals before loading, and the engine options the flags build.

use std::path::Path;

use mlxcel::models::mir::{MASK_TOKEN_ID, VOCAB_SIZE};
use mlxcel::models::nemotron_labs_diffusion::{NldFinishReason, NldGenerationMode};
use mlxcel_core::LoopDetectionConfig;

use super::super::generate_nld::tests::parse;
use super::super::generate_nld::validate_generation_mode;
use super::{NOTED_RUN, mir_options_from_args, repetition_note, requested_mode};

/// A `deepseek_v4` checkpoint directory with no weights, which is a MIR one
/// when its tokenizer has `[MASK]`.
fn checkpoint(mask: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("config.json"),
        format!(r#"{{"model_type": "deepseek_v4", "vocab_size": {VOCAB_SIZE}}}"#),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        format!(r#"{{"added_tokens": [{{"id": {MASK_TOKEN_ID}, "content": "{mask}"}}]}}"#),
    )
    .unwrap();
    dir
}

fn refusal(model: &Path, flags: &[&str]) -> String {
    validate_generation_mode(&parse(model, flags))
        .expect_err("refused")
        .to_string()
}

#[test]
fn only_a_mir_checkpoint_takes_the_modes() {
    let mir = checkpoint("[MASK]");
    let ordinary = checkpoint("<other>");
    for mode in ["diffusion", "linear_speculative"] {
        let flags = ["--generation-mode", mode];
        validate_generation_mode(&parse(mir.path(), &flags)).unwrap();
        let err = refusal(ordinary.path(), &flags);
        assert!(
            err.contains(&format!("--generation-mode {mode} is only")),
            "{err}"
        );
        assert!(err.contains("DeepSeek-V4"), "{err}");
    }
    for dir in [&mir, &ordinary] {
        validate_generation_mode(&parse(dir.path(), &[])).unwrap();
        validate_generation_mode(&parse(dir.path(), &["--generation-mode", "ar"])).unwrap();
        assert!(refusal(dir.path(), &["--ar-weight", "0.5"]).contains("Nemotron-Labs-Diffusion"));
    }
    assert!(
        refusal(ordinary.path(), &["--diffusion-block-length", "8"])
            .contains("only supported for MIR")
    );
}

#[test]
fn flags_and_sampling_are_refused_outside_their_mode() {
    let mir = checkpoint("[MASK]");
    let block = ["--diffusion-block-length", "8"];
    let edit = ["--diffusion-edit-threshold", "0.9"];
    assert!(refusal(mir.path(), &block).contains("--diffusion-block-length only applies"));
    let spec = ["--generation-mode", "linear_speculative"];
    validate_generation_mode(&parse(mir.path(), &[spec, block].concat())).unwrap();
    let six = ["--diffusion-block-length", "6"];
    validate_generation_mode(&parse(mir.path(), &[spec, six].concat())).unwrap();
    let err = refusal(
        mir.path(),
        &[["--generation-mode", "diffusion"], six].concat(),
    );
    assert!(
        err.contains("diffusion must be 8, 16 or 32, got 6"),
        "{err}"
    );
    assert!(
        refusal(mir.path(), &[spec, edit].concat())
            .contains("--diffusion-edit-threshold only applies with --generation-mode diffusion")
    );
    for mode in ["diffusion", "linear_speculative"] {
        let flags = ["--generation-mode", mode];
        let err = refusal(mir.path(), &[flags, ["--temp", "0.7"]].concat());
        assert!(err.contains("does not support temperature 0.7"), "{err}");
        validate_generation_mode(&parse(mir.path(), &[flags, ["--temp", "0"]].concat())).unwrap();
        let err = refusal(mir.path(), &[flags, ["--draft-model", "x"]].concat());
        assert!(err.contains("draft model"), "{err}");
    }
    validate_generation_mode(&parse(mir.path(), &["--temp", "0.7"])).unwrap();
}

#[test]
fn flags_reach_the_engine_options() {
    let off = LoopDetectionConfig::disabled();
    let mir = checkpoint("[MASK]");
    let args = parse(mir.path(), &["--generation-mode", "ar"]);
    assert_eq!(requested_mode(&args).unwrap(), None);
    let args = parse(mir.path(), &["--generation-mode", "diffusion"]);
    assert_eq!(
        requested_mode(&args).unwrap(),
        Some(NldGenerationMode::Diffusion)
    );
    let options = mir_options_from_args(&args, NldGenerationMode::Diffusion, true, off);
    assert_eq!((options.block_length, options.threshold), (16, 0.9));
    assert_eq!((options.edit_threshold, options.max_steps), (None, None));
    assert_eq!(options.loop_detection, off);
    let operator = LoopDetectionConfig::new(1, 20, 32);
    let options = mir_options_from_args(&args, NldGenerationMode::Diffusion, true, operator);
    assert_eq!(options.loop_detection, operator);

    // Self-speculation has a shorter default on Metal. A given length wins.
    let speculative = NldGenerationMode::LinearSpeculative;
    let metal = mlxcel_core::metal_is_available();
    for (quantized, short) in [(false, 8), (true, 6)] {
        let options = mir_options_from_args(&args, speculative, quantized, off);
        assert_eq!(options.block_length, if metal { short } else { 16 });
    }

    let args = parse(
        mir.path(),
        &[
            "--generation-mode",
            "diffusion",
            "--diffusion-block-length",
            "32",
            "--diffusion-edit-threshold",
            "0.95",
            "--diffusion-threshold",
            "0.8",
            "--max-denoising-steps",
            "7",
        ],
    );
    let options = mir_options_from_args(&args, NldGenerationMode::Diffusion, true, off);
    assert_eq!(
        mir_options_from_args(&args, speculative, true, off).block_length,
        32
    );
    assert_eq!((options.block_length, options.threshold), (32, 0.8));
    assert_eq!(
        (options.edit_threshold, options.max_steps),
        (Some(0.95), Some(7))
    );
}

#[test]
fn a_long_run_of_one_token_gets_a_note() {
    let diffusion = NldGenerationMode::Diffusion;
    let note = |mode, run| {
        let mut generated = vec![5, 9];
        generated.extend(vec![7; run]);
        generated.push(5);
        repetition_note(NldFinishReason::Length, mode, &generated)
    };
    assert_eq!(note(diffusion, NOTED_RUN - 1), None);
    let shown = note(diffusion, NOTED_RUN).expect("a note");
    assert!(shown.contains(&format!("{NOTED_RUN} times")), "{shown}");
    // Self-speculation writes the answer of `ar`, which gets no note either.
    assert_eq!(note(NldGenerationMode::LinearSpeculative, 200), None);
    assert_eq!(repetition_note(NldFinishReason::Stop, diffusion, &[]), None);

    // A stop the user asked for is always explained.
    let stopped = repetition_note(NldFinishReason::RepetitionLoop, diffusion, &[1, 1]);
    assert!(stopped.unwrap().contains("MLXCEL_LOOP_DETECTION"));
}
