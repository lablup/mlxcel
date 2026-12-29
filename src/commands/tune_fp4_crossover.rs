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

//! Offline only. A trace-enabled child records actual CUDA launches. The
//! parent times the identical matrix without diagnostic I/O. No TacticStore
//! or tuning profile is consulted or updated by this comparison.

use anyhow::{Context, Result, bail, ensure};
use mlxcel::models::fp4_inventory::{Fp4ProbeShape, fp4_probe_shapes};
use mlxcel_core::autotune::catalog::DeviceSignature;
use mlxcel_core::autotune::precision::{
    InferencePhase, PhaseModes, PrecisionCandidate, RowRange, RowRules,
};
use mlxcel_core::fp4_policy::{Fp4Format, Fp4Mode, Fp4Operation};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use super::TuneArgs;
#[path = "tune_fp4_bench.rs"]
mod bench;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Load {
    Dense,
    Balanced,
    Skewed,
}

#[derive(Clone, Copy, Debug, Serialize)]
struct Cell {
    shape: Fp4ProbeShape,
    layout: &'static str,
    phase: InferencePhase,
    batch: u32,
    rows: u32,
    load: Load,
}

fn in_bounds(s: Fp4ProbeShape, rows: u32) -> bool {
    let group = if s.format == Fp4Format::MxFp4 { 32 } else { 16 };
    let routed = s.operation == Fp4Operation::RoutedMoe;
    if !(1..=65535).contains(&rows)
        || !(1..=262144).contains(&s.n)
        || !(1..=262144).contains(&s.k)
        || !s.k.is_multiple_of(group)
        || (routed
            && (!s.n.is_multiple_of(group)
                || !(1..=1024).contains(&s.experts)
                || !(1..=s.experts.min(64)).contains(&s.top_k)))
    {
        return false;
    }
    // Bound both synthetic packed operands and expanded scratch. Reject
    // untrusted dimensions before narrowing any extent to an MLX i32.
    let planes = if routed { 3 * u64::from(s.experts) } else { 1 };
    let bytes = u64::from(s.n) * u64::from(s.k) * planes * 9 / 16;
    let expanded = u64::from(rows) * u64::from(s.top_k.max(1)) * u64::from(s.n + s.k) * 16;
    bytes + expanded <= 2 * 1024 * 1024 * 1024
}

fn matrix(shapes: &[Fp4ProbeShape], parallel: u32, prompt: u32) -> Result<Vec<Cell>> {
    use InferencePhase::*;
    ensure!(
        (1..=1024).contains(&parallel) && (1..=65535).contains(&prompt),
        "FP4 crossover requires --parallel 1..1024 and --input-len 1..65535"
    );
    let mut buckets: Vec<u32> = super::decode_buckets(parallel)
        .into_iter()
        .map(|n| (n as u32).min(parallel))
        .collect();
    buckets.dedup();
    let mut stages = vec![
        (Prefill, 1, prompt),
        (ChunkedPrefill, 1, prompt.div_ceil(2)),
    ];
    for b in buckets {
        stages.push((Decode, b, b));
        stages.push((SpeculativeVerify, b, b * 4));
        if b > 1 {
            stages.push((MixedBatch, b, b - 1 + prompt));
        }
    }
    let mut out = vec![];
    for &shape in shapes {
        let layout = if shape.format == Fp4Format::MxFp4 {
            "bf16_u32_g32_ue8m0"
        } else {
            "bf16_u32_g16_e4m3"
        };
        let loads: &[Load] = if shape.experts == 0 {
            &[Load::Dense]
        } else {
            &[Load::Balanced, Load::Skewed]
        };
        for &(phase, batch, rows) in &stages {
            for &load in loads {
                out.push(Cell {
                    shape,
                    layout,
                    phase,
                    batch,
                    rows,
                    load,
                });
            }
        }
    }
    Ok(out)
}

// The histogram comes from the exact host-side replay plan. Reading back
// counters from routing on the GPU would introduce a sync in the hot path.
fn route_ids(c: &Cell) -> Vec<i32> {
    let (e, k) = (c.shape.experts, c.shape.top_k);
    (0..c.rows * k)
        .map(|i| {
            let token = i / k;
            let base = if c.load == Load::Skewed && token % 8 != 7 {
                0
            } else {
                token * k
            };
            ((base + i % k) % e) as i32
        })
        .collect()
}

fn histogram(c: &Cell) -> Vec<u32> {
    let mut counts = vec![0; c.shape.experts as usize];
    for id in route_ids(c) {
        counts[id as usize] += 1;
    }
    counts
}

#[derive(Clone, Copy, Default, Debug, Serialize, Deserialize)]
struct Arm {
    mask: u64,
    resident_bytes: usize,
    extra_peak_bytes: usize,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Witness {
    arms: [Arm; 2],
}

// fp4_trace.h: each format owns a 32-bit bank. A mixed dispatch within a
// supposedly uniform arm is a refusal, including one projection falling back.
fn confirmed(s: Fp4ProbeShape, w: Witness) -> bool {
    let mx = s.format == Fp4Format::MxFp4;
    let routed = s.operation == Fp4Operation::RoutedMoe;
    let base = if routed {
        (0b11111 << 9) | (1 << 17)
    } else {
        (1 << 2) | (0b11111 << 4) | (1 << 16)
    };
    let candidate = match (mx, routed) {
        (true, true) => 1 << 19,
        (true, false) => 1 << 18,
        (false, true) => 1 << 14,
        (false, false) => 0b1011,
    };
    let allowed = [base as u64, candidate as u64];
    w.arms.iter().zip(allowed).all(|(arm, bits)| {
        let mask = if mx { bits << 32 } else { bits };
        arm.mask != 0 && arm.mask & !mask == 0
    })
}

fn worker(args: &TuneArgs) -> Result<Command> {
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.args(["tune", "--kernels", "--fp4-crossover", "-m"])
        .arg(args.model.as_ref().context("missing local model")?)
        .arg("--parallel")
        .arg(args.concurrency().to_string())
        .arg("--input-len")
        .arg(args.input_len.to_string())
        .arg("--min-improvement")
        .arg(args.min_improvement.to_string())
        .arg("--reps")
        .arg(args.reps.to_string())
        .arg("--max-reps")
        .arg(args.max_reps.to_string())
        .arg("--warmup")
        .arg(args.warmup.to_string())
        .arg("--warmup-ms")
        .arg(args.warmup_ms.to_string())
        .arg("--sample-ms")
        .arg(args.sample_ms.to_string());
    if args.quick {
        cmd.arg("--quick");
    }
    Ok(cmd)
}

// Delimit the synchronized probe in stderr. The native site mask does not
// distinguish every backend (notably CUTLASS and cuBLASLt prefill).
fn kernel_names(stderr: &[u8], cells: &[Cell]) -> Result<Vec<[Vec<String>; 2]>> {
    let mut names = vec![[vec![], vec![]]; cells.len()];
    let mut current = None;
    for line in String::from_utf8_lossy(stderr).lines() {
        if let Some(begin) = line.strip_prefix("fp4_crossover_begin ") {
            let (index, arm) = begin.split_once(' ').context("invalid FP4 probe")?;
            let (index, arm) = (index.parse::<usize>()?, arm.parse::<usize>()?);
            ensure!(
                current.is_none() && index < cells.len() && arm < 2,
                "unexpected FP4 probe index"
            );
            current = Some((index, arm));
        } else if line == "fp4_crossover_end" {
            current = None;
        } else if let Some((index, arm)) = current
            && let Ok(event) = serde_json::from_str::<Value>(line)
            && event["mlxcel_fp4_trace"] == 1
            && event["stage"] == "execution"
        {
            let cell = cells[index];
            if event["format"] == cell.shape.format.as_str()
                && event["phase"] == cell.phase.as_str()
                && event["op"] == cell.shape.operation.as_str()
                && event["effective_mode"] == ["w4a16", "w4a4"][arm]
                && let Some(name) = event["kernel"].as_str().filter(|s| !s.is_empty())
            {
                names[index][arm].push(name.to_owned());
            }
        }
    }
    ensure!(current.is_none(), "incomplete FP4 dispatch trace");
    Ok(names)
}

fn child(cmd: &mut Command) -> Result<(Value, Vec<u8>)> {
    let output = cmd.output().context("starting FP4 crossover worker")?;
    ensure!(
        output.status.success(),
        "FP4 crossover worker failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
            .lines()
            .last()
            .unwrap_or("no diagnostics")
    );
    Ok((
        serde_json::from_slice(&output.stdout).context("invalid FP4 crossover worker report")?,
        output.stderr,
    ))
}

pub(super) fn shortlist(args: &TuneArgs) -> Result<Vec<PrecisionCandidate>> {
    let mut cmd = worker(args)?;
    let (mut result, _) = child(cmd.env_remove("MLXCEL_FP4_TRACE"))?;
    Ok(serde_json::from_value(result["shortlist"].take())?)
}

/// Keep exact winning rows only. Merge neither across phases nor across
/// holes, and require agreement across all shapes and both routing loads
/// before proposing an operation-wide change at a particular row count.
fn candidates(results: &[(Cell, bool)]) -> Result<Vec<PrecisionCandidate>> {
    let mut out = Vec::new();
    for format in [Fp4Format::MxFp4, Fp4Format::NvFp4] {
        for phase in InferencePhase::ALL {
            if phase == InferencePhase::Unknown {
                continue;
            }
            let mut rules = RowRules::uniform(vec![]);
            for operation in [Fp4Operation::Dense, Fp4Operation::RoutedMoe] {
                let mut wins = BTreeMap::new();
                for &(cell, won) in results {
                    if cell.phase == phase
                        && cell.shape.format == format
                        && cell.shape.operation == operation
                    {
                        *wins.entry(cell.rows).or_insert(true) &= won;
                    }
                }
                let slots = if operation == Fp4Operation::Dense {
                    &mut rules.dense
                } else {
                    &mut rules.routed_moe
                };
                slots.extend(
                    wins.into_iter()
                        .filter(|(_, won)| *won)
                        .map(|(r, _)| RowRange {
                            min: r,
                            max: Some(r),
                        }),
                );
            }
            let mut phases = PhaseModes::uniform(Fp4Mode::W4a16);
            match phase {
                InferencePhase::Prefill => phases.prefill = Fp4Mode::W4a4,
                InferencePhase::ChunkedPrefill => phases.chunked_prefill = Fp4Mode::W4a4,
                InferencePhase::Decode => phases.decode = Fp4Mode::W4a4,
                InferencePhase::SpeculativeVerify => phases.speculative_verify = Fp4Mode::W4a4,
                InferencePhase::MixedBatch => phases.mixed_batch = Fp4Mode::W4a4,
                _ => continue,
            }
            let candidate = PrecisionCandidate::new(format, phases, rules, vec![])?;
            if !candidate.is_w4a16() {
                out.push(candidate);
            }
        }
    }
    Ok(out)
}

pub(super) fn run(args: &TuneArgs, model: &Path, config: &Value) -> Result<()> {
    let shapes = fp4_probe_shapes(model, config).map_err(anyhow::Error::msg)?;
    let cells = matrix(&shapes, args.concurrency(), args.input_len)?;
    let device = DeviceSignature::current();
    let plan = json!({"gpu":device,"cells":cells,"operands":"synthetic","writes_profile":false});
    if args.dry_run {
        println!("{plan}");
        return Ok(());
    }
    ensure!(
        !cells.is_empty(),
        "no eligible CUDA FP4 dense projection or complete routed bank"
    );
    let mut cfg = args.profile_config();
    cfg.warmup = cfg.warmup.max(1);
    if args.quick {
        cfg.sample_budget_us = cfg.sample_budget_us.min(60_000.);
        cfg.warmup_budget_us = cfg.warmup_budget_us.min(20_000.);
    }
    let mut kernels = Vec::new();
    let mut probes: Vec<Option<Witness>> = if args.fp4_probe {
        vec![]
    } else {
        if std::env::var("MLXCEL_FP4_TRACE").as_deref() == Ok("1") {
            bail!(
                "unset MLXCEL_FP4_TRACE for timing. The isolated dispatch probe enables it automatically"
            );
        }
        let (mut report, stderr) = child(
            worker(args)?
                .arg("--fp4-probe")
                .env("MLXCEL_FP4_TRACE", "1"),
        )?;
        ensure!(
            report["plan"] == plan,
            "FP4 witness device or geometry changed"
        );
        kernels = kernel_names(&stderr, &cells)?;
        let probes: Vec<Option<Witness>> = serde_json::from_value(report["witnesses"].take())?;
        ensure!(
            probes.len() == cells.len(),
            "missing FP4 dispatch witnesses"
        );
        probes
    };
    let mut results = vec![];
    let mut records = vec![];
    let mut layer = None;
    for (index, cell) in cells.iter().enumerate() {
        let s = cell.shape;
        let valid = in_bounds(s, cell.rows);
        if valid && layer.as_ref().is_none_or(|(key, _)| *key != s) {
            // Release a previous bank before allocating the next one.
            drop(layer.take());
            layer = Some((s, bench::Layer::new(s)?));
        }
        let trial = if valid {
            Some(bench::Trial::new(
                cell,
                &layer.as_ref().context("missing FP4 operands")?.1,
            )?)
        } else {
            None
        };
        if args.fp4_probe {
            probes.push(trial.map(|op| op.witness(index)).transpose()?);
            continue;
        }
        let witness = probes[index];
        let launches = if s.experts == 0 {
            [1, 1]
        } else if s.format == Fp4Format::MxFp4 {
            [3, 3]
        } else {
            [3, 1]
        };
        let accepted = witness.is_some_and(|w| confirmed(s, w))
            && kernels[index].each_ref().map(Vec::len) == launches;
        let mut row = json!({"key":{"gpu":device,"cell":cell,"kernels":kernels[index],"kernel_masks":witness.map(|w|w.arms.map(|a|format!("{:#018x}",a.mask)))},
            "witness":witness,"order":["w4a16","w4a4"]});
        let mut won = false;
        if valid {
            row["rows_per_expert"] = json!(histogram(cell));
        }
        if !valid {
            row["rejection"] = json!("shape_out_of_range");
        } else if !accepted {
            row["rejection"] = json!("missing_kernel_or_fallback");
        } else if let Some(op) = trial
            && let Some(profile) = mlxcel_core::autotune::profile(&op, cfg)
            && profile.measurements.len() == 2
        {
            row["required_improvement"] = json!(profile.required_improvement);
            row["measurements"]=json!(profile.measurements.iter().map(|m|json!({
                "mode":m.tactic.label,"median_us":m.median_us,"spread_us":m.spread_us,"reps":m.reps()
            })).collect::<Vec<_>>());
            won = profile.changed && profile.best.label == "w4a4";
            if !won {
                row["rejection"] = json!("no_measurable_win");
            }
        } else {
            row["rejection"] = json!("timing_failed");
        }
        row["shortlist_eligible"] = json!(won);
        results.push((*cell, won));
        records.push(row);
    }
    if args.fp4_probe {
        println!("{}", json!({"plan":plan,"witnesses":probes}));
    } else {
        println!(
            "{}",
            json!({"schema":1,"plan":plan,"comparisons":records,"shortlist":candidates(&results)?})
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "tune_fp4_crossover_tests.rs"]
mod tests;
