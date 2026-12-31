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

//! Compose isolated tuning processes and publish only the measured combination.
use super::{
    tune::TuneArgs,
    tune_precision::{self, ObjectiveArg},
    tune_serving::profile_output,
};
use anyhow::{Context, Result, bail, ensure};
use mlxcel_core::autotune::{
    AUTOTUNE_ENV,
    catalog::{DeviceSignature, KNOBS, ModelSignature, TUNING_PROFILE_ENV, knob, knob_applies},
    precision::{PrecisionObjective, TimingMeasurement},
};
use std::{
    path::Path,
    process::Command,
    time::{Duration, Instant},
};

mod benchmark;
mod staging;

fn validate(args: &TuneArgs) -> Result<()> {
    ensure!(
        args.include_numeric
            || (args.max_trials.is_none()
                && args.max_ppl_increase.is_none()
                && args.eval_corpus.is_none()),
        "precision options with --all require --include-numeric"
    );
    if args.include_numeric && !args.dry_run {
        ensure!(
            args.max_ppl_increase.is_some() && args.eval_corpus.is_some(),
            "--all --include-numeric needs --max-ppl-increase and --eval-corpus"
        );
    }
    ensure!(
        (0.0..1.0).contains(&args.min_gain),
        "--min-gain must be a fraction below one"
    );
    ensure!(
        args.input_len > 0
            && args.output_len > 0
            && args.parallel > 0
            && args.clients != Some(0)
            && args.prompts != Some(0)
            && args.concurrency() <= args.parallel
            && args.concurrency() <= u32::MAX / 2
            && args.prompts() >= args.concurrency(),
        "invalid workload, require prompts >= clients and parallel >= clients"
    );
    let length = args
        .input_len
        .checked_add(args.output_len)
        .context("workload length overflow")?;
    ensure!(
        args.ctx_size == 0 || length <= args.ctx_size / args.parallel,
        "increase --ctx-size to fit the requested workload across all parallel slots"
    );
    ensure!(
        mlxcel::precision_startup::explicit_route().is_none(),
        "unset explicit FP4 overrides before --all"
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    Kernels,
    Serving,
    Precision,
}

fn child(args: &TuneArgs, step: Step, output: &Path) -> Result<Command> {
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.arg("tune")
        .arg(match step {
            Step::Kernels => "--kernels",
            Step::Serving => "--serving",
            Step::Precision => "--precision",
        })
        .arg("-m")
        .arg(args.model.as_ref().context("missing model")?)
        .arg("--output")
        .arg(output)
        .arg("--parallel")
        .arg(args.parallel.to_string())
        .arg("--clients")
        .arg(args.concurrency().to_string())
        .arg("--prompts")
        .arg(args.prompts().to_string())
        .arg("--input-len")
        .arg(args.input_len.to_string())
        .arg("--output-len")
        .arg(args.output_len.to_string())
        .arg("--min-gain")
        .arg(args.min_gain.to_string())
        .env_remove(AUTOTUNE_ENV)
        .env(TUNING_PROFILE_ENV, "off");
    for k in KNOBS {
        cmd.env_remove(k.name);
    }
    for name in [
        "MLXCEL_QMM_TILE_M",
        "MLXCEL_QMV_MULTIROW",
        "MLXCEL_QMV_MULTIROW_MAX_ROWS",
        "MLXCEL_FP4_TRACE",
    ] {
        cmd.env_remove(name);
    }
    // Keep arithmetic fixed in the two ordinary searches. Numeric consent
    // enables the quality-gated FP4 search, never unscored numeric knobs.
    if step != Step::Serving {
        cmd.arg("--warmup")
            .arg(args.warmup.to_string())
            .arg("--warmup-ms")
            .arg(args.warmup_ms.to_string())
            .arg("--sample-ms")
            .arg(args.sample_ms.to_string())
            .arg("--reps")
            .arg(args.reps.to_string())
            .arg("--max-reps")
            .arg(args.max_reps.to_string())
            .arg("--min-improvement")
            .arg(args.min_improvement.to_string());
    }
    match step {
        Step::Kernels => {
            if args.quick {
                cmd.arg("--quick");
            }
        }
        Step::Serving => {
            cmd.arg("--combined-serving")
                .arg("--port")
                .arg(args.port.to_string())
                .arg("--ctx-size")
                .arg(args.ctx_size.to_string());
            for k in &args.knobs {
                cmd.arg("--knob").arg(k);
            }
        }
        Step::Precision => {
            ensure!(args.include_numeric, "missing numeric consent");
            cmd.env(TUNING_PROFILE_ENV, output)
                .arg("--combined-profile")
                .arg("--eval-corpus")
                .arg(args.eval_corpus.as_ref().context("missing corpus")?)
                .arg("--max-ppl-increase")
                .arg(tune_precision::percent(
                    args.max_ppl_increase
                        .context("missing budget")?
                        .max_ppl_increase(),
                ));
            if let Some(n) = args.max_trials {
                cmd.arg("--max-trials").arg(n.to_string());
            }
            if let Some(objective) = args.objective {
                cmd.arg("--objective").arg(match objective {
                    ObjectiveArg::Latency => "latency",
                    ObjectiveArg::Throughput => "throughput",
                });
            }
        }
    }
    Ok(cmd)
}

fn execute(mut cmd: Command, timeout: Duration) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut process = cmd.spawn().context("starting tuning child")?;
    let started = Instant::now();
    loop {
        match process.try_wait() {
            Ok(Some(status)) => {
                ensure!(status.success(), "tuning child exited with {status}");
                return Ok(());
            }
            Ok(None) if started.elapsed() < timeout => {
                std::thread::sleep(Duration::from_millis(100))
            }
            result => {
                // The serving search and dispatch probe have children of their own.
                #[cfg(unix)]
                // SAFETY: this unreaped child leads a private process group.
                unsafe {
                    libc::killpg(process.id() as i32, libc::SIGKILL);
                }
                let _ = process.kill();
                let _ = process.wait();
                result?;
                bail!("tuning child timed out after {timeout:?}");
            }
        }
    }
}

fn print_arm(label: &str, t: &TimingMeasurement) {
    println!(
        "{label}: TTFT {:.2} ms, TPOT {:.2} ms, {:.2} output tok/s, total {:.2} ms, peak {} bytes, spread {:.2}% ({} repeats)",
        t.ttft_ms,
        t.tpot_ms,
        t.output_tok_s,
        t.total_ms,
        t.peak_memory_bytes.unwrap_or_default(),
        t.relative_spread * 100.,
        t.repeats
    );
}

pub(super) fn run(args: &TuneArgs) -> Result<()> {
    validate(args)?;
    let path = args.model.as_deref().context("--all needs -m")?;
    let model = ModelSignature::from_model_dir(path).context("missing model configuration")?;
    let device = DeviceSignature::current();
    let output = profile_output(args, &device, &model)?;
    for name in &args.knobs {
        ensure!(
            knob(name).is_some_and(|k| !k.changes_numerics && knob_applies(k, &device, &model)),
            "unsupported or numerics-changing serving knob {name}"
        );
    }
    let objective = args
        .objective
        .map(Into::into)
        .unwrap_or(if args.concurrency() == 1 {
            PrecisionObjective::Latency
        } else {
            PrecisionObjective::Throughput
        });
    println!(
        "Combined search: kernels, serving, {}, then default / W4A16 / combined serving comparison ({objective:?}, {}+{} tokens, {} clients). Output: {}",
        if args.include_numeric {
            "quality-gated FP4 precision"
        } else {
            "precision disabled"
        },
        args.input_len,
        args.output_len,
        args.concurrency(),
        output.display()
    );
    if args.include_numeric {
        tune_precision::preflight(args)?;
    }
    if args.dry_run {
        return Ok(());
    }
    let stage = staging::Stage::new(&output, &device, &model)?;
    ensure!(
        args.include_numeric || !stage.had_precision(),
        "output contains precision entries. Choose a separate --output or enable quality-gated precision"
    );
    let run_step = |step| {
        execute(child(args, step, stage.path())?, Duration::from_secs(7200))
            .with_context(|| format!("{step:?} tuning failed, output unchanged"))
    };
    run_step(Step::Kernels)?;
    run_step(Step::Serving)?;
    stage.merge_winners()?;
    if args.include_numeric {
        run_step(Step::Precision)?;
        if !stage.has_precision()? {
            println!("No validated precision winner. Existing profile unchanged.");
            return Ok(());
        }
    }
    let default = benchmark::measure(args, None, false, false)?;
    print_arm("Unchanged default", &default);
    let reference = benchmark::measure(args, None, true, false)?;
    print_arm("Forced W4A16", &reference);
    let combined = benchmark::measure(args, Some(stage.path()), false, args.include_numeric)?;
    print_arm("Combined", &combined);
    if !tune_precision::search::promotion(&combined, &default, objective, args.min_gain) {
        println!(
            "Combined improvement did not clear the minimum gain and timing spread. Existing profile unchanged."
        );
        return Ok(());
    }
    // Record the final server comparison, not the serving-only sweep.
    mlxcel_core::autotune::profile_file::update_profile(
        stage.path(),
        &device,
        &model,
        |profile| {
            profile.measured = Some(mlxcel_core::autotune::catalog::Measured {
                mlxcel_version: env!("CARGO_PKG_VERSION").into(),
                date: super::tune_serving::utc_date_today(),
                output_tok_s: combined.output_tok_s,
                baseline_tok_s: default.output_tok_s,
            });
            Ok(())
        },
    )?;
    stage.publish()?;
    println!("Published combined profile to {}", output.display());
    Ok(())
}

#[cfg(test)]
mod tests;
