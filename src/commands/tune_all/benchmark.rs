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

//! Compare end-to-end serving arms in fresh processes. Use identical input
//! tokens for the same round across arms, but new prompts on every round.
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use mlxcel::tokenizer::load_tokenizer;
use mlxcel_core::autotune::precision::{PrecisionWorkload, TimingMeasurement};
use mlxcel_core::autotune::profile::{median, median_absolute_deviation};

use crate::commands::tune::TuneArgs;
use crate::commands::tune_precision::ObjectiveArg;
use crate::commands::tune_serving::{
    ServingResult, drive, make_prompt, server_command, spawn_server, wait_healthy,
};

const REPEATS: u32 = 3;

fn arm_command(
    args: &TuneArgs,
    model: &Path,
    profile: Option<&Path>,
    force: bool,
) -> Result<Command> {
    let mut cmd = server_command(args, model, &Default::default(), args.port, profile)?;
    cmd.arg("--metrics").env("RUST_LOG", "info");
    for key in [
        mlxcel_core::autotune::AUTOTUNE_ENV,
        "MLXCEL_FP4_TRACE",
        "MLXCEL_QMM_TILE_M",
        "MLXCEL_QMV_MULTIROW",
        "MLXCEL_QMV_MULTIROW_MAX_ROWS",
    ] {
        cmd.env_remove(key);
    }
    for key in mlxcel::precision_startup::FP4_ROUTE_SETTINGS {
        cmd.env_remove(key);
    }
    if force {
        cmd.env(mlxcel_core::fp4_policy::FP4_MODE_ENV, "w4a16");
    }
    Ok(cmd)
}

fn check_startup(log: &str, profile: bool, require_precision: bool) -> Result<()> {
    if profile {
        ensure!(
            log.contains("tuning profile '")
                && !log.contains("tuning profile: skipped")
                && !log.contains("tuning profile: kept the operator")
                && !log.contains("tuning profile: ignored unreadable"),
            "server did not apply the complete trial profile"
        );
    }
    if require_precision {
        ensure!(
            log.contains("precision profile applied:")
                && !log.contains("precision profile not applied:"),
            "server did not apply the trial precision selection"
        );
    }
    Ok(())
}

fn parse_peak(metrics: &str) -> Result<u64> {
    metrics
        .lines()
        .find_map(|line| line.strip_prefix("mlxcel_mlx_peak_bytes "))
        .and_then(|value| value.parse().ok())
        .filter(|&bytes| bytes > 0)
        .context("no allocator peak reported by the serving child")
}

fn summarize(
    workload: PrecisionWorkload,
    throughput: bool,
    rounds: &[ServingResult],
    peak: u64,
) -> Result<TimingMeasurement> {
    ensure!(
        rounds.len() == REPEATS as usize && rounds.iter().all(|r| r.complete),
        "serving child returned a truncated or differently sized workload"
    );
    let values = |f: fn(&ServingResult) -> f64| -> Result<Vec<f64>> {
        let v: Vec<_> = rounds.iter().map(f).collect();
        ensure!(
            v.iter().all(|x| x.is_finite() && *x >= 0.),
            "invalid serving measurement"
        );
        Ok(v)
    };
    let totals = values(|r| r.mean_total_ms)?;
    let rates = values(|r| r.output_tok_s)?;
    let total_ms = median(&totals).context("missing latency")?;
    let output_tok_s = median(&rates).context("missing throughput")?;
    ensure!(
        total_ms > 0. && output_tok_s > 0. && peak > 0,
        "missing serving measurements"
    );
    let (samples, center) = if throughput {
        (&rates, output_tok_s)
    } else {
        (&totals, total_ms)
    };
    Ok(TimingMeasurement {
        workload,
        repeats: REPEATS,
        total_ms,
        output_tok_s,
        ttft_ms: median(&values(|r| r.mean_ttft_ms)?).context("missing TTFT")?,
        tpot_ms: median(&values(|r| r.mean_tpot_ms)?).context("missing TPOT")?,
        relative_spread: median_absolute_deviation(samples, center).context("missing spread")?
            / center,
        peak_memory_bytes: Some(peak),
    })
}

pub(super) fn measure(
    args: &TuneArgs,
    profile: Option<&Path>,
    force: bool,
    require_precision: bool,
) -> Result<TimingMeasurement> {
    let model = args.model.as_deref().context("--all requires -m")?;
    let workload = PrecisionWorkload {
        input_len: args.input_len,
        output_len: args.output_len,
        concurrency: args.concurrency(),
    };
    workload.validate()?;
    let throughput = args
        .objective
        .map_or(args.concurrency() > 1, |o| o == ObjectiveArg::Throughput);
    let tokenizer = load_tokenizer(model)?;
    let port = args.port;
    // Do not mistake an unrelated service for this arm during health polling.
    let addr = (std::net::Ipv4Addr::LOCALHOST, port);
    let listener = std::net::TcpListener::bind(addr).context("serving benchmark port in use")?;
    let dir = tempfile::tempdir()?;
    let log = dir.path().join("server.log");
    let cmd = arm_command(args, model, profile, force)?;
    drop(listener);
    let mut server = spawn_server(cmd, log.clone())?;
    let client = mlxcel::http_tls::client_builder()
        .no_proxy()
        .timeout(Duration::from_secs(3600))
        .build()?;
    let model_name = model.to_string_lossy();
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async {
        tokio::time::timeout(
            Duration::from_secs(1800),
            wait_healthy(&client, &mut server, port),
        )
        .await
        .context("serving child startup timed out")??;
        let mut rounds = Vec::new();
        for seed in 0..=REPEATS {
            let count = if seed == 0 {
                args.concurrency()
            } else {
                args.prompts()
            };
            let prompts = (0..count)
                .map(|i| {
                    make_prompt(
                        &tokenizer,
                        u64::from(seed),
                        u64::from(i),
                        args.input_len as usize,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let result = tokio::time::timeout(
                Duration::from_secs(3600),
                drive(
                    &client,
                    port,
                    &model_name,
                    args,
                    u64::from(seed),
                    count,
                    Some(prompts.into()),
                ),
            )
            .await
            .context("serving benchmark timed out")??;
            if seed == 0 {
                check_startup(
                    &std::fs::read_to_string(&log)?,
                    profile.is_some(),
                    require_precision,
                )?;
            } else {
                rounds.push(result);
            }
        }
        let metrics = client
            .get(format!("http://127.0.0.1:{port}/metrics"))
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?;
        summarize(workload, throughput, &rounds, parse_peak(&metrics)?)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use mlxcel_core::autotune::catalog::TUNING_PROFILE_ENV;
    use std::ffi::OsStr;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        tune: TuneArgs,
    }

    #[test]
    fn controls_and_finalist_have_explicit_process_inputs() {
        let args = Cli::parse_from(["tune", "--all", "-m", "model"]).tune;
        for (profile, force) in [
            (None, false),
            (None, true),
            (Some(Path::new("trial.json")), false),
        ] {
            let cmd = arm_command(&args, Path::new("model"), profile, force).unwrap();
            let env = cmd.get_envs().collect::<std::collections::BTreeMap<_, _>>();
            assert_eq!(
                env[OsStr::new(TUNING_PROFILE_ENV)],
                Some(profile.unwrap_or(Path::new("off")).as_os_str())
            );
            assert_eq!(
                env[OsStr::new("MLXCEL_FP4_MODE")],
                force.then_some(OsStr::new("w4a16"))
            );
            for name in [
                "MLXCEL_AUTOTUNE",
                "MLXCEL_FP4_TRACE",
                "MLXCEL_QMM_TILE_M",
                "MLXCEL_QMV_MULTIROW",
                "MLXCEL_QMV_MULTIROW_MAX_ROWS",
                "MLXCEL_NVFP4_W4A4_DECODE",
            ] {
                assert_eq!(env[OsStr::new(name)], None);
            }
            assert!(!env.contains_key(OsStr::new("MLX_ENABLE_TF32")));
        }
    }

    #[test]
    fn a_partial_profile_or_missing_peak_cannot_win() {
        let ready = "tuning profile 'trial' from file\nprecision profile applied: mx";
        check_startup(ready, true, true).unwrap();
        assert!(check_startup("tuning profile 'x' from file", true, true).is_err());
        for failure in [
            "tuning profile: skipped kernel tactic",
            "precision profile not applied: KV changed",
        ] {
            assert!(check_startup(&format!("{ready}\n{failure}"), true, true).is_err());
        }
        assert_eq!(
            parse_peak("# TYPE mlxcel_mlx_peak_bytes gauge\nmlxcel_mlx_peak_bytes 123\n").unwrap(),
            123
        );
        assert!(parse_peak("mlxcel_mlx_peak_bytes 0").is_err());
        assert!(parse_peak("mlxcel_mlx_active_bytes 42").is_err());
    }

    #[test]
    fn finalist_spread_follows_objective_and_requires_complete_rounds() {
        let workload = PrecisionWorkload {
            input_len: 42,
            output_len: 3,
            concurrency: 2,
        };
        let mut rounds = [(100., 31.), (120., 30.), (90., 10.)].map(|(ms, rate)| ServingResult {
            mean_total_ms: ms,
            output_tok_s: rate,
            mean_ttft_ms: 40.,
            mean_tpot_ms: 30.,
            complete: true,
            ..Default::default()
        });
        let latency = summarize(workload, false, &rounds, 50).unwrap();
        assert_eq!(latency.total_ms, 100.);
        assert_eq!(latency.relative_spread, 0.1);
        let throughput = summarize(workload, true, &rounds, 50).unwrap();
        assert_eq!(throughput.relative_spread, 1. / 30.);
        rounds[0].complete = false;
        assert!(summarize(workload, true, &rounds, 50).is_err());
    }
}
