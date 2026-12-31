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

//! Tests for the Nemotron-Labs-Diffusion `generate` flags (#3792): the
//! option mapping and the refusals that run before any weight is loaded.

use std::path::Path;

use mlxcel::models::nemotron_labs_diffusion::{
    NldGenerationMode, NldModeRequest, NldSampler, validate_mode_request,
};

use super::{nld_options_from_args, validate_generation_mode};

/// A config-only Nemotron-Labs-Diffusion checkpoint directory.
fn nld_dir(extra: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("temp dir");
    let config = format!(
        r#"{{"model_type": "nemotron_labs_diffusion", "hidden_size": 8, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
            "intermediate_size": 16, "vocab_size": 16, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64, "mask_token_id": 3{extra}}}"#
    );
    std::fs::write(dir.path().join("config.json"), config).unwrap();
    dir
}

fn other_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(dir.path().join("config.json"), r#"{"model_type": "llama"}"#).unwrap();
    dir
}

pub(crate) fn parse(model: &Path, flags: &[&str]) -> crate::GenerateArgs {
    let mut argv: Vec<String> = ["mlxcel", "generate", "-m"].map(String::from).to_vec();
    argv.push(model.display().to_string());
    argv.extend(["-p", "x"].map(String::from));
    argv.extend(flags.iter().map(|flag| flag.to_string()));
    try_parse(argv).expect("generate args parse")
}

pub(crate) fn try_parse(argv: Vec<String>) -> Result<crate::GenerateArgs, String> {
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            use clap::Parser;
            match crate::Cli::try_parse_from(argv) {
                Ok(cli) => match cli.command {
                    crate::Commands::Generate(args) => Ok(args),
                    _ => panic!("expected the generate command"),
                },
                Err(err) => Err(err.to_string()),
            }
        })
        .expect("spawn CLI parser thread")
        .join()
        .expect("CLI parser thread panicked")
}

fn refusal(model: &Path, flags: &[&str]) -> String {
    validate_generation_mode(&parse(model, flags))
        .expect_err("refused")
        .to_string()
}

/// One value for each block-diffusion sampler flag.
const SAMPLER_FLAGS: [(&str, &str); 6] = [
    ("--diffusion-transfer-sampler", "fixed"),
    ("--diffusion-min-threshold", "0.3"),
    ("--diffusion-scaling-factor", "1.5"),
    ("--diffusion-num-to-transfer", "4"),
    ("--diffusion-max-transfer-per-step", "8"),
    ("--ar-weight", "0.5"),
];

#[test]
fn an_unset_threshold_reaches_the_engine_as_none() {
    let dir = nld_dir("");
    let options = nld_options_from_args(&parse(dir.path(), &[])).unwrap();
    // `None` is what lets the checkpoint's `default_diffusion_threshold`
    // apply; the flag's old default sent `Some(0.9)` every time.
    assert_eq!(options.threshold, None);
    assert_eq!(options.steps, None);
    assert_eq!(options.sampler, None);
    assert_eq!(options.min_threshold, None);
    assert_eq!(options.sampling_scaling_factor, None);
    assert_eq!(options.num_to_transfer, 1);
    assert_eq!(options.max_transfer_per_step, None);
    assert_eq!(options.ar_weight, 0.0);

    let args = parse(
        dir.path(),
        &["--diffusion-threshold", "0.8", "--max-denoising-steps", "7"],
    );
    let options = nld_options_from_args(&args).unwrap();
    assert_eq!(options.threshold, Some(0.8));
    assert_eq!(options.steps, Some(7));
}

#[test]
fn the_sampler_flags_map_onto_the_engine_options() {
    let dir = nld_dir("");
    let mut flags = vec!["--generation-mode", "diffusion"];
    for (flag, value) in SAMPLER_FLAGS {
        flags.extend([flag, value]);
    }
    let args = parse(dir.path(), &flags);
    validate_generation_mode(&args).unwrap();
    let options = nld_options_from_args(&args).unwrap();
    assert_eq!(options.sampler, Some(NldSampler::Fixed));
    assert_eq!(options.min_threshold, Some(0.3));
    assert_eq!(options.sampling_scaling_factor, Some(1.5));
    assert_eq!(options.num_to_transfer, 4);
    assert_eq!(options.max_transfer_per_step, Some(8));
    assert_eq!(options.ar_weight, 0.5);

    // An alias parses, and `default` leaves the checkpoint's sampler.
    for (name, want) in [
        ("optimized", Some(NldSampler::ConfidenceThresholdBound)),
        ("default", None),
    ] {
        let args = parse(dir.path(), &["--diffusion-transfer-sampler", name]);
        assert_eq!(nld_options_from_args(&args).unwrap().sampler, want);
    }
}

#[test]
fn the_command_line_rejects_bad_values_at_parse_time() {
    let base = |flags: &[&str]| {
        let mut argv: Vec<String> = ["mlxcel", "generate", "-m", "m", "-p", "x"]
            .map(String::from)
            .to_vec();
        argv.extend(flags.iter().map(|flag| flag.to_string()));
        try_parse(argv)
    };
    assert!(base(&["--generation-mode", "linear_speculative"]).is_ok());
    assert!(base(&["--generation-mode", "speculative"]).is_err());
    let err = base(&["--diffusion-transfer-sampler", "entropy-bound"]).unwrap_err();
    assert!(err.contains("cumulative_error"), "{err}");
    assert!(base(&["--ar-weight", "1.5"]).is_err());
    assert!(base(&["--ar-weight", "-0.1"]).is_err());
    assert!(base(&["--diffusion-min-threshold", "2"]).is_err());
    assert!(base(&["--diffusion-threshold", "2"]).is_err());
}

#[test]
fn other_families_refuse_the_modes_and_the_sampler_flags_before_loading() {
    let dir = other_dir();
    for mode in ["diffusion", "linear_speculative"] {
        let err = refusal(dir.path(), &["--generation-mode", mode]);
        assert!(
            err.contains(&format!("--generation-mode {mode} is only supported")),
            "{err}"
        );
    }
    for (flag, value) in SAMPLER_FLAGS {
        let err = refusal(dir.path(), &[flag, value]);
        assert!(
            err.contains(&format!(
                "{flag} is only supported for Nemotron-Labs-Diffusion"
            )),
            "{err}"
        );
    }
    // `ar` and no flag at all are fine everywhere.
    validate_generation_mode(&parse(dir.path(), &["--generation-mode", "ar"])).unwrap();
    validate_generation_mode(&parse(dir.path(), &[])).unwrap();
}

#[test]
fn the_sampler_flags_only_apply_in_diffusion_mode() {
    let dir = nld_dir("");
    for (flag, value) in SAMPLER_FLAGS {
        let want = format!("{flag} only applies with --generation-mode diffusion");
        // The checkpoint default is `ar`.
        assert!(refusal(dir.path(), &[flag, value]).contains(&want));
        for mode in ["ar", "linear_speculative"] {
            let err = refusal(dir.path(), &["--generation-mode", mode, flag, value]);
            assert!(err.contains(&want), "{err}");
        }
        validate_generation_mode(&parse(
            dir.path(),
            &["--generation-mode", "diffusion", flag, value],
        ))
        .unwrap();
    }
    // A checkpoint that defaults to diffusion takes them without the flag.
    let diffusion = nld_dir(r#", "default_generation_mode": "diffusion""#);
    validate_generation_mode(&parse(diffusion.path(), &["--ar-weight", "0.5"])).unwrap();
}

#[test]
fn the_model_owned_modes_refuse_parallel_and_draft_runs() {
    let dir = nld_dir("");
    for mode in ["diffusion", "linear_speculative"] {
        let err = refusal(dir.path(), &["--generation-mode", mode, "--tp-size", "2"]);
        assert!(err.contains("tensor or pipeline parallelism"), "{err}");
        let err = refusal(
            dir.path(),
            &["--generation-mode", mode, "--draft-model", "d"],
        );
        assert!(err.contains("--draft-model"), "{err}");
        validate_generation_mode(&parse(dir.path(), &["--generation-mode", mode])).unwrap();
    }
    // `ar` keeps both.
    validate_generation_mode(&parse(
        dir.path(),
        &["--generation-mode", "ar", "--draft-model", "d"],
    ))
    .unwrap();
    // The checkpoint default counts as the mode.
    let spec = nld_dir(r#", "default_generation_mode": "linear_speculative""#);
    let err = refusal(spec.path(), &["--draft-model", "d"]);
    assert!(
        err.contains("--generation-mode linear_speculative"),
        "{err}"
    );
}

#[test]
fn the_resolved_mode_is_the_flag_then_the_checkpoint_default() {
    let request = |mode: Option<&'static str>| NldModeRequest {
        generation_mode: mode,
        ..NldModeRequest::default()
    };
    let ar = nld_dir("");
    let diffusion = nld_dir(r#", "default_generation_mode": "diffusion""#);
    let resolve = |dir: &tempfile::TempDir, mode| {
        validate_mode_request(dir.path(), &request(mode))
            .unwrap()
            .map(|(_, mode)| mode)
    };
    assert_eq!(resolve(&ar, None), Some(NldGenerationMode::Ar));
    assert_eq!(
        resolve(&diffusion, None),
        Some(NldGenerationMode::Diffusion)
    );
    assert_eq!(resolve(&diffusion, Some("ar")), Some(NldGenerationMode::Ar));
    assert_eq!(
        resolve(&ar, Some("linear_speculative")),
        Some(NldGenerationMode::LinearSpeculative)
    );
    assert_eq!(resolve(&other_dir(), None), None);
}

#[test]
fn diffusion_gemma_keeps_its_0_9_threshold_default() {
    let dir = other_dir();
    let options =
        crate::commands::generate_diffusion::diffusion_options_from_args(&parse(dir.path(), &[]))
            .unwrap();
    assert_eq!(options.confidence_threshold, 0.9);
    let args = parse(dir.path(), &["--diffusion-threshold", "0.7"]);
    let options = crate::commands::generate_diffusion::diffusion_options_from_args(&args).unwrap();
    assert_eq!(options.confidence_threshold, 0.7);
}
