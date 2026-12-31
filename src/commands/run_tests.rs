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

//! Argument-parsing and lowering tests for the `mlxcel run` verb (issue #95).
//!
//! These cover the clap surface and the `RunArgs -> GenerateArgs` lowering
//! only; they never load a model or run generation (the dispatch into
//! `run_generate` is exercised end-to-end by the real-model integration
//! suites). The point is to lock the three documented `run` behaviors:
//! one-shot (`-p`), no-prompt REPL, and default-model fallback, at the
//! arg-construction boundary.

use std::path::PathBuf;

use clap::Parser;

use super::{DEFAULT_MODEL, RunArgs};
use crate::{Cli, Commands};

/// Parse a `mlxcel run ...` command line into [`RunArgs`], panicking with the
/// clap error if it does not parse.
fn parse_run(argv: &[&str]) -> RunArgs {
    let cli = Cli::try_parse_from(argv).expect("run command line should parse");
    match cli.command {
        Commands::Run(args) => args,
        other => panic!("expected a Run command, got {other:?}"),
    }
}

#[test]
fn run_with_repo_id_and_prompt_is_one_shot() {
    // `mlxcel run <repo-id> -p "..."` → model + prompt populated, so the
    // shared `run_generate` dispatch takes the one-shot branch.
    let args = parse_run(&[
        "mlxcel",
        "run",
        "mlx-community/Qwen3-4B-4bit",
        "-p",
        "Hello, world!",
    ]);
    assert_eq!(
        args.model.as_deref(),
        Some(std::path::Path::new("mlx-community/Qwen3-4B-4bit"))
    );
    assert_eq!(args.generation.prompt.as_deref(), Some("Hello, world!"));

    // The lowered GenerateArgs must carry the same model + prompt verbatim.
    let gen_args = args.into_generate_args();
    assert_eq!(
        gen_args.model.model,
        PathBuf::from("mlx-community/Qwen3-4B-4bit")
    );
    assert_eq!(gen_args.generation.prompt.as_deref(), Some("Hello, world!"));
}

#[test]
fn run_with_repo_id_no_prompt_enters_repl() {
    // `mlxcel run <repo-id>` (no -p) → prompt is None, which `run_generate`
    // routes into the interactive chat REPL (issue #96).
    let args = parse_run(&["mlxcel", "run", "mlx-community/Qwen3-4B-4bit"]);
    assert!(
        args.generation.prompt.is_none(),
        "no -p must leave prompt None so dispatch enters the REPL"
    );

    let gen_args = args.into_generate_args();
    assert_eq!(
        gen_args.model.model,
        PathBuf::from("mlx-community/Qwen3-4B-4bit")
    );
    assert!(gen_args.generation.prompt.is_none());
}

#[test]
fn run_with_no_model_falls_back_to_default_model() {
    // `mlxcel run` (no model arg) → default-model fallback (mlx-lm style).
    let args = parse_run(&["mlxcel", "run"]);
    assert!(
        args.model.is_none(),
        "model is optional; omitting it must parse to None"
    );

    let gen_args = args.into_generate_args();
    assert_eq!(
        gen_args.model.model,
        PathBuf::from(DEFAULT_MODEL),
        "absent model must lower to the documented default repo-id"
    );
    // No prompt either → the default model is run interactively.
    assert!(gen_args.generation.prompt.is_none());
}

#[test]
fn run_no_model_with_prompt_uses_default_model_one_shot() {
    // `mlxcel run -p "..."` → default model, one-shot.
    let args = parse_run(&["mlxcel", "run", "-p", "Hi"]);
    assert!(args.model.is_none());
    assert_eq!(args.generation.prompt.as_deref(), Some("Hi"));

    let gen_args = args.into_generate_args();
    assert_eq!(gen_args.model.model, PathBuf::from(DEFAULT_MODEL));
    assert_eq!(gen_args.generation.prompt.as_deref(), Some("Hi"));
}

#[test]
fn default_model_is_pinned() {
    // Locks the documented default `DEFAULT_MODEL` value. If a future change
    // picks a different default, this test forces the README / help text to be
    // updated deliberately.
    assert_eq!(DEFAULT_MODEL, "mlx-community/gemma-4-e2b-it-4bit");
}

#[test]
fn run_shares_generate_sampling_and_generation_flags() {
    // The sampling/generation flags must be the *same* clap groups `generate`
    // uses, so a value provided to `run` round-trips into the lowered
    // GenerateArgs unchanged.
    let args = parse_run(&[
        "mlxcel",
        "run",
        "mlx-community/Qwen3-4B-4bit",
        "-p",
        "x",
        "-n",
        "42",
        "--temp",
        "0.7",
        "--top-p",
        "0.95",
        "--no-chat-template",
    ]);
    let gen_args = args.into_generate_args();
    assert_eq!(gen_args.generation.max_tokens, 42);
    assert!(gen_args.generation.no_chat_template);
    assert_eq!(gen_args.sampling.temp, 0.7);
    assert_eq!(gen_args.sampling.top_p, 0.95);
}

#[test]
fn run_default_max_tokens_is_unlimited_sentinel() {
    // llama.cpp parity (issue #476): omitting `-n` defaults to `-1` (unlimited),
    // which clap folds into the sentinel; the generation paths later resolve it
    // to the model context window. An explicit `-n N` stays verbatim.
    let args = parse_run(&["mlxcel", "run", "mlx-community/Qwen3-4B-4bit", "-p", "x"]);
    assert_eq!(
        args.into_generate_args().generation.max_tokens,
        mlxcel::cli::max_tokens::UNLIMITED_MAX_TOKENS
    );

    let explicit = parse_run(&[
        "mlxcel",
        "run",
        "mlx-community/Qwen3-4B-4bit",
        "-p",
        "x",
        "-n",
        "256",
    ]);
    assert_eq!(explicit.into_generate_args().generation.max_tokens, 256);
}

#[test]
fn run_accepts_adapter_flag() {
    let args = parse_run(&[
        "mlxcel",
        "run",
        "mlx-community/Qwen3-4B-4bit",
        "--adapter",
        "adapters/lora",
    ]);
    let gen_args = args.into_generate_args();
    assert_eq!(gen_args.model.adapter, Some(PathBuf::from("adapters/lora")));
}

#[test]
fn run_threads_models_dir_into_generate_args() {
    // Issue #107: `--models-dir` on `run` must lower onto the same
    // `ModelOptions.models_dir` the shared `-m` resolver reads, so the model
    // resolves under the override root via `run_generate`.
    let args = parse_run(&[
        "mlxcel",
        "run",
        "mlx-community/Qwen3-4B-4bit",
        "--models-dir",
        "/data/store",
    ]);
    assert_eq!(
        args.models_dir.as_deref(),
        Some(std::path::Path::new("/data/store"))
    );
    let gen_args = args.into_generate_args();
    assert_eq!(
        gen_args.model.models_dir,
        Some(PathBuf::from("/data/store"))
    );
}

#[test]
fn run_lowers_advanced_groups_to_inert_defaults() {
    // `run` does not expose tensor/pipeline parallelism or speculative
    // decoding; the lowered GenerateArgs must leave them at the same inert
    // single-device defaults `generate` uses when those flags are absent, so
    // the dispatched one-shot path behaves identically to a plain `generate`.
    let gen_args = parse_run(&["mlxcel", "run", "mlx-community/Qwen3-4B-4bit", "-p", "x"])
        .into_generate_args();
    assert_eq!(gen_args.tensor_parallel.tp_size, 1);
    assert_eq!(gen_args.pipeline_parallel.pp_size, 1);
    assert_eq!(gen_args.pipeline_parallel.pp_micro_batch_size, 1);
    assert!(gen_args.model.draft_model.is_none());
    assert!(gen_args.speculative.draft_kind.is_none());
}

#[test]
fn a_raw_prompt_with_images_stays_on_the_generate_flow() {
    // The raw completion path carries no media, so `--no-chat-template`
    // with `--image` keeps `generate`'s raw-prompt image handling instead of
    // dropping the image (issue #2173 review).
    let model = std::path::Path::new("/nonexistent/model");
    let raw_with_image = parse_run(&[
        "mlxcel",
        "run",
        "m",
        "-p",
        "x",
        "--no-chat-template",
        "--image",
        "a.png",
    ]);
    assert!(super::one_shot_stays_on_generate(
        &raw_with_image.generation,
        model
    ));
    let templated_with_image = parse_run(&["mlxcel", "run", "m", "-p", "x", "--image", "a.png"]);
    assert!(!super::one_shot_stays_on_generate(
        &templated_with_image.generation,
        model
    ));
    let raw_text = parse_run(&["mlxcel", "run", "m", "-p", "x", "--no-chat-template"]);
    assert!(!super::one_shot_stays_on_generate(
        &raw_text.generation,
        model
    ));
}

#[test]
fn block_diffusion_one_shot_stays_on_the_generate_flow() {
    // The server decodes Nemotron-Labs-Diffusion autoregressively, so
    // `--generation-mode diffusion` must reach `generate`'s block-diffusion
    // driver (which also refuses the mode for other families) instead of
    // being dropped by the in-process server.
    let model = std::path::Path::new("/nonexistent/model");
    let diffusion = parse_run(&[
        "mlxcel",
        "run",
        "m",
        "-p",
        "x",
        "--generation-mode",
        "diffusion",
    ]);
    assert!(super::one_shot_stays_on_generate(
        &diffusion.generation,
        model
    ));
    assert_eq!(
        diffusion
            .into_generate_args()
            .generation
            .diffusion
            .generation_mode
            .as_deref(),
        Some("diffusion")
    );
    let ar = parse_run(&["mlxcel", "run", "m", "-p", "x", "--generation-mode", "ar"]);
    assert!(!super::one_shot_stays_on_generate(&ar.generation, model));
}

#[test]
fn block_diffusion_without_a_prompt_is_refused_before_loading() {
    // The REPL would chat autoregressively and ignore the flag.
    let args = parse_run(&["mlxcel", "run", "m", "--generation-mode", "diffusion"]);
    let err = super::run_run(args).expect_err("diffusion REPL must be refused");
    assert!(
        err.to_string().contains("one-shot prompt"),
        "unexpected error: {err}"
    );
}

#[test]
fn self_speculative_and_sampler_flags_follow_the_block_diffusion_rules() {
    // `linear_speculative`, the block-diffusion sampler flags (#3792) and
    // MIR's flags (#4601) run in `generate`'s driver too: one-shot stays
    // there, the REPL refuses.
    let model = std::path::Path::new("/nonexistent/model");
    for flags in [
        &["--generation-mode", "linear_speculative"][..],
        &["--ar-weight", "0.5"][..],
        &["--diffusion-transfer-sampler", "fixed"][..],
        &["--diffusion-block-length", "8"][..],
        &["--diffusion-edit-threshold", "0.9"][..],
    ] {
        let mut argv = vec!["mlxcel", "run", "m", "-p", "x"];
        argv.extend_from_slice(flags);
        assert!(
            super::one_shot_stays_on_generate(&parse_run(&argv).generation, model),
            "{flags:?}"
        );
        let mut argv = vec!["mlxcel", "run", "m"];
        argv.extend_from_slice(flags);
        let err = super::run_run(parse_run(&argv)).expect_err("REPL must refuse");
        let message = err.to_string();
        assert!(message.contains("one-shot prompt"), "{message}");
        assert!(message.contains(flags[0]), "{message}");
    }
}

#[test]
fn the_denoising_view_reaches_the_generate_flow() {
    let mut argv = vec!["mlxcel", "run", "m", "-p", "x"];
    argv.extend(["--generation-mode", "diffusion"]);
    argv.extend(["--diffusing", "--diffusing-interval", "2"]);
    let args = parse_run(&argv);
    let model = std::path::Path::new("/nonexistent/model");
    assert!(super::one_shot_stays_on_generate(&args.generation, model));
    let diffusion = args.into_generate_args().generation.diffusion;
    assert!(diffusion.diffusing);
    assert_eq!(diffusion.diffusing_interval.get(), 2);
}
