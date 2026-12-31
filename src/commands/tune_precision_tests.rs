// Copyright 2026 Lablup Inc.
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
//! Tests of `mlxcel tune --precision` parsing and planning (issue #4587).

use clap::{CommandFactory, Parser};
use mlxcel_core::fp4_capability::{MX_DENSE_SM121, MX_DENSE_SYMBOL};
use serde_json::json;

use super::*;

#[derive(Parser, Debug)]
struct Cli {
    #[command(flatten)]
    tune: TuneArgs,
}

fn parse(args: &[&str]) -> Result<TuneArgs, clap::Error> {
    Cli::try_parse_from(std::iter::once("tune").chain(args.iter().copied())).map(|c| c.tune)
}

// ── Flags ────────────────────────────────────────────────────────────────────

#[test]
fn budgets_are_percentages_with_their_sign() {
    for (raw, fraction) in [
        ("2%", 0.02),
        (" 2% ", 0.02),
        ("0.5%", 0.005),
        ("1.8%", 0.018),
        ("0%", 0.0),
        ("100%", 1.0),
    ] {
        assert_eq!(
            parse_ppl_budget(raw).unwrap().max_ppl_increase(),
            fraction,
            "{raw}"
        );
    }
    for ambiguous in ["2", "0.02", "0"] {
        let e = parse_ppl_budget(ambiguous).unwrap_err();
        assert!(e.contains("ambiguous") && e.contains("2%"), "{e}");
    }
    for bad in [
        "",
        "%",
        "-2%",
        "-0%",
        "+2%",
        "nan%",
        "NaN",
        "inf",
        "inf%",
        "infinity%",
        "-inf",
        "1e1%",
        "2 %",
        "2%%",
        ".5%",
        "2.%",
        "2,5%",
        "100.1%",
        "1000%",
        "0.00001%",
        "two%",
        "-2",
    ] {
        let e = parse_ppl_budget(bad).unwrap_err();
        assert!(e.contains("for example 2%"), "{bad:?}: {e}");
    }
}

#[test]
fn budgets_print_as_they_were_typed() {
    for raw in ["2%", "0.5%", "1.8%", "0%", "100%", "0.0001%", "33.3333%"] {
        assert_eq!(
            percent(parse_ppl_budget(raw).unwrap().max_ppl_increase()),
            raw
        );
    }
}

#[test]
fn a_negative_budget_reaches_the_percentage_check() {
    let e = parse(&["--precision", "-m", "x", "--max-ppl-increase", "-2%"]).unwrap_err();
    assert!(e.to_string().contains("for example 2%"), "{e}");
}

#[test]
fn precision_is_its_own_consent_and_takes_the_shared_workload_flags() {
    let args = parse(&[
        "--precision",
        "-m",
        "x",
        "--dry-run",
        "--max-ppl-increase",
        "2%",
        "--eval-corpus",
        "c.txt",
        "--max-trials",
        "6",
        "--objective",
        "latency",
        "--clients",
        "1",
        "--input-len",
        "2048",
        "--output-len",
        "64",
        "--output",
        "p.json",
    ])
    .unwrap();
    assert!(args.precision && !args.include_numeric);
    assert_eq!(args.max_trials, Some(6));
    assert_eq!(args.concurrency(), 1);
    // Redundant, not contradictory.
    assert!(parse(&["--precision", "-m", "x", "--include-numeric"]).is_ok());
}

#[test]
fn precision_rejects_other_modes_and_its_flags_need_it() {
    for other in [
        &["--serving"][..],
        &["--kernels"],
        &["--kernels", "--rocm-qmm"],
        &["--op", "qmm-tile"],
        &["--show-profile"],
        &["--knob", "MLXCEL_PREFILL_CHUNK"],
        &["--serve-arg=--verbose"],
        &["--quick"],
        &["--context", "512"],
        &["--rocm-qmm-exact"],
    ] {
        let args = [&["--precision", "-m", "x"][..], other].concat();
        let e = parse(&args).unwrap_err();
        assert_eq!(
            e.kind(),
            clap::error::ErrorKind::ArgumentConflict,
            "{other:?}"
        );
        // Without `--precision` the quality flags must not be dropped either.
        for flag in [
            &["--max-ppl-increase", "2%"][..],
            &["--eval-corpus", "c.txt"],
            &["--max-trials", "4"],
            &["--objective", "latency"],
        ] {
            let args = [&["-m", "x"][..], other, flag].concat();
            assert!(parse(&args).is_err(), "{args:?}");
        }
    }
    for orphan in [
        &["--precision"][..],
        &["-m", "x", "--max-ppl-increase", "2%"],
        &["-m", "x", "--eval-corpus", "c.txt"],
        &["-m", "x", "--max-trials", "4"],
        &["-m", "x", "--objective", "latency"],
    ] {
        let e = parse(orphan).unwrap_err();
        assert_eq!(
            e.kind(),
            clap::error::ErrorKind::MissingRequiredArgument,
            "{orphan:?}"
        );
    }
    for trials in ["0", "257", "-1", "many"] {
        assert!(parse(&["--precision", "-m", "x", "--max-trials", trials]).is_err());
    }
}

#[test]
fn existing_invocations_still_parse() {
    Cli::command().debug_assert();
    for args in [
        &[][..],
        &["--dry-run"],
        &[
            "--op",
            "paged-decode-splits",
            "--op",
            "qmm-tile",
            "--dry-run",
        ],
        &[
            "--serving",
            "-m",
            "x",
            "--parallel",
            "64",
            "--ctx-size",
            "131072",
        ],
        &[
            "--serving",
            "-m",
            "x",
            "--include-numeric",
            "--knob",
            "MLXCEL_PREFILL_CHUNK",
        ],
        &[
            "--serving",
            "-m",
            "x",
            "--serve-arg=--cache-type-k",
            "--serve-arg=fp8",
        ],
        &[
            "--kernels",
            "-m",
            "x",
            "--parallel",
            "64",
            "--quick",
            "--context",
            "512",
        ],
        &["--kernels", "--rocm-qmm", "--rocm-qmm-exact", "-m", "x"],
        &["--show-profile", "-m", "x"],
    ] {
        let parsed = parse(args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        assert!(!parsed.precision);
        assert!(parsed.max_ppl_increase.is_none() && parsed.max_trials.is_none());
    }
}

// ── Plans ────────────────────────────────────────────────────────────────────

/// A header-only GPT-OSS style checkpoint: `layers` layers of MXFP4 experts.
fn checkpoint(layers: u32) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let mut header = serde_json::Map::new();
    for layer in 0..layers {
        let prefix = format!("model.layers.{layer}.mlp.experts.up_proj");
        header.insert(
            format!("{prefix}.weight"),
            json!({"dtype": "U32", "shape": [32, 2880, 360], "data_offsets": [0, 0]}),
        );
        header.insert(
            format!("{prefix}.scales"),
            json!({"dtype": "U8", "shape": [32, 2880, 90], "data_offsets": [0, 0]}),
        );
    }
    let header = Value::Object(header).to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({
            "model_type": "gpt_oss", "hidden_size": 2880, "num_hidden_layers": layers,
            "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(dir.path().join("corpus.txt"), "Some evaluation text.\n").unwrap();
    dir
}

const GB10_BUILD: Fp4BuildCapabilities = Fp4BuildCapabilities {
    compiled_targets: MX_DENSE_SM121,
    kernel_symbols: MX_DENSE_SYMBOL,
};
const GB10: Fp4DeviceCapabilities = Fp4DeviceCapabilities {
    index: 0,
    compute_capability: (12, 1),
};

fn plan_on(
    dir: &Path,
    extra: &[&str],
    device: Option<Fp4DeviceCapabilities>,
) -> Result<PrecisionPlan> {
    let model = dir.to_str().unwrap();
    let output = dir.join("profile.json");
    let args = [
        &["--precision", "--dry-run", "-m", model][..],
        &["--output", output.to_str().unwrap()],
        extra,
    ]
    .concat();
    PrecisionPlan::new(
        &parse(&args).unwrap(),
        DeviceSignature {
            name: "NVIDIA GB10".into(),
            arch: Some("sm_121".into()),
        },
        GB10_BUILD,
        device,
    )
}

#[test]
fn a_plan_lists_what_the_search_would_do_and_writes_nothing() {
    let dir = checkpoint(24);
    let entries = || {
        let mut names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        names.sort();
        names
    };
    let before = entries();
    let corpus = dir.path().join("corpus.txt");
    let plan = plan_on(
        dir.path(),
        &[
            "--max-ppl-increase",
            "2%",
            "--eval-corpus",
            corpus.to_str().unwrap(),
            "--clients",
            "1",
        ],
        Some(GB10),
    )
    .unwrap();
    let text = plan.render();
    for expected in [
        "formats:   mxfp4\n",
        "mxfp4 routed_moe x24 in 24 layers (0-23) can use mxfp4-grouped-moe-blackwell-cutlass",
        "objective: latency",
        "512 input + 128 output tokens, 1 concurrent, 2 requests a trial",
        "at most 2% perplexity increase over w4a16",
        "(22 bytes, sha256 ",
        "profile.json (not written by a dry run)",
        "prefill, chunked_prefill, decode, speculative_verify, mixed_batch",
        "2 baselines, then at most 16 candidates",
        "baseline: forced w4a16",
        "baseline: unchanged default",
        "candidate: mxfp4 w4a4 in prefill, chunked_prefill; w4a16 on layers 0-3, layers 20-23\n",
        "candidate: mxfp4 w4a4 in prefill, chunked_prefill\n",
        "up to 12 more",
        "excluded\n  nothing\n",
    ] {
        assert!(text.contains(expected), "missing {expected:?} in\n{text}");
    }
    assert!(!text.contains("Some evaluation text"));
    assert_eq!(entries(), before);
}

#[test]
fn a_plan_without_quality_inputs_says_what_a_run_needs() {
    let dir = checkpoint(24);
    let text = plan_on(dir.path(), &[], Some(GB10)).unwrap().render();
    assert!(text.contains("a run needs --max-ppl-increase"), "{text}");
    assert!(text.contains("a run needs --eval-corpus"), "{text}");
    assert!(text.contains("objective: throughput"), "{text}");
}

#[test]
fn the_trial_limit_excludes_starting_points_by_name() {
    let dir = checkpoint(24);
    let text = plan_on(dir.path(), &["--max-trials", "1"], Some(GB10))
        .unwrap()
        .render();
    assert_eq!(text.matches("candidate: ").count(), 1, "{text}");
    assert_eq!(text.matches(": over --max-trials 1").count(), 3, "{text}");
    assert!(!text.contains("more: refinements"), "{text}");
}

#[test]
fn an_unsupported_backend_leaves_nothing_to_search() {
    let dir = checkpoint(24);
    let plan = plan_on(dir.path(), &[], None).unwrap();
    assert!(plan.candidates.is_empty());
    let text = plan.render();
    for expected in [
        "formats:   none eligible",
        "none: there is nothing to search",
        "mxfp4 routed_moe x24 in 24 layers (0-23): not a CUDA device",
    ] {
        assert!(text.contains(expected), "missing {expected:?} in\n{text}");
    }
}

#[test]
fn starting_candidates_protect_outer_layers_only_in_deep_models() {
    let deep = starting_candidates(Fp4Format::MxFp4, 24).unwrap();
    assert_eq!(deep.len(), 4);
    assert_eq!(deep, starting_candidates(Fp4Format::MxFp4, 24).unwrap());
    assert!(deep.iter().all(|c| !c.is_w4a16()));
    let shallow = starting_candidates(Fp4Format::MxFp4, 16).unwrap();
    assert_eq!(shallow.len(), 2);
    assert!(shallow.iter().all(|c| c.protected().is_empty()));
}

#[test]
fn the_layer_count_falls_back_to_the_tensor_names() {
    let dir = checkpoint(24);
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"gpt\u001b_oss","quantization":{"group_size":32,"bits":4,"mode":"mxfp4"}}"#,
    )
    .unwrap();
    let text = plan_on(dir.path(), &[], Some(GB10)).unwrap().render();
    assert!(text.contains("24 layers"), "{text}");
    assert!(text.contains("layers 20-23"), "{text}");
    assert!(!text.contains('\u{1b}'), "{text}");
}

#[test]
fn invalid_configurations_are_errors() {
    let dir = checkpoint(24);
    let refused = |extra: &[&str]| {
        plan_on(dir.path(), extra, Some(GB10))
            .unwrap_err()
            .to_string()
    };
    assert!(refused(&["--input-len", "0"]).contains("must be positive"));
    let blank = dir.path().join("blank.txt");
    std::fs::write(&blank, " \n").unwrap();
    let binary = dir.path().join("binary.txt");
    std::fs::write(&binary, [0xff, 0xfe, 0x00]).unwrap();
    for (corpus, why) in [
        (blank.as_path(), "holds no text"),
        (binary.as_path(), "not UTF-8"),
        (dir.path(), "not a regular file"),
        (Path::new("/nonexistent/corpus"), "Failed to read"),
    ] {
        let e = refused(&["--eval-corpus", corpus.to_str().unwrap()]);
        assert!(e.contains(why), "{e}");
    }
    let config = dir.path().join("config.json");
    for text in ["", "{", "[]"] {
        std::fs::write(&config, text).unwrap();
        assert!(
            plan_on(dir.path(), &[], Some(GB10)).is_err(),
            "config {text:?}"
        );
    }
    std::fs::remove_file(&config).unwrap();
    assert!(plan_on(dir.path(), &[], Some(GB10)).is_err());
}

#[test]
fn a_run_asks_for_its_quality_inputs_before_anything_else() {
    let run = |extra: &[&str]| {
        let args = [&["--precision", "-m", "/nonexistent"][..], extra].concat();
        run_precision_tune(&parse(&args).unwrap())
            .unwrap_err()
            .to_string()
    };
    let e = run(&[]);
    assert!(
        e.contains("--max-ppl-increase") && e.contains("--eval-corpus") && e.contains("--dry-run"),
        "{e}"
    );
    let e = run(&["--max-ppl-increase", "2%"]);
    assert!(!e.contains("needs --max-ppl-increase"), "{e}");
    assert!(e.contains("needs --eval-corpus"), "{e}");
}

/// Whatever moves the baseline of a search must also be part of the identity
/// its result is stored under (issue #4588).
#[test]
fn every_fp4_switch_is_part_of_the_identity() {
    for name in FP4_SWITCHES {
        assert!(
            mlxcel_core::autotune::precision::PRECISION_SETTINGS.contains(&name),
            "{name}"
        );
    }
}
