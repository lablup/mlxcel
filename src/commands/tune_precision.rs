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

//! `mlxcel tune --precision`: a bounded search for FP4 activation precision
//! within a quality budget (issue #4587, epic #4586).
//!
//! This module checks the request and prints the plan. Running it needs the
//! per-phase runtime (#4589), the quality gate (#4590) and the search
//! (#4592), so without `--dry-run` the command validates its inputs, says
//! what is missing and stops. Neither path starts a worker, loads weights or
//! writes a profile.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use mlxcel::models::fp4_inventory::{Fp4Group, fp4_inventory};
use mlxcel_core::autotune::catalog::{DeviceSignature, ModelSignature};
use mlxcel_core::autotune::precision::{
    CorpusFingerprint, InferencePhase, LayerRange, PhaseModes, PrecisionCandidate,
    PrecisionObjective, PrecisionWorkload, ProtectedRange, QualityBudget, RowRules,
};
use mlxcel_core::fp4_capability::{
    Fp4BuildCapabilities, Fp4DeviceCapabilities, current_cuda_device,
};
use mlxcel_core::fp4_policy::{Fp4Format, Fp4Mode};
use mlxcel_core::weights::{MAX_CONFIG_JSON_BYTES, read_regular_file_bounded};
use serde_json::Value;

use super::tune::TuneArgs;
use super::tune_serving::profile_output;

/// Candidates measured without `--max-trials`: the four starting points of
/// [`starting_candidates`] and room for a dozen refinements of the best one.
const DEFAULT_MAX_TRIALS: u32 = 16;

/// Layers protected at each end of the model in one of the starting points.
/// On GPT-OSS 20B this cut the perplexity increase from 8.45% to 1.80% on one
/// corpus (epic #4586). It seeds the search and is not a rule for any model.
const OUTER_LAYERS: u32 = 4;

/// Largest `--eval-corpus` accepted.
const MAX_CORPUS_BYTES: u64 = 64 * 1024 * 1024;

/// Variables that move the unchanged-default baseline.
const FP4_SWITCHES: [&str; 7] = [
    mlxcel_core::fp4_policy::FP4_MODE_ENV,
    "MLXCEL_NVFP4_W4A4_PREFILL",
    "MLXCEL_NVFP4_W4A4_DECODE",
    "MLXCEL_NVFP4_W4A4_MLP",
    "MLXCEL_FUSED_MOE_NVFP4",
    "MLXCEL_NVFP4_DEQUANT_GEMM_MIN_ROWS",
    "MLXCEL_DENSE_ATTN_QUANT",
];

/// `--objective`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum ObjectiveArg {
    /// Time from request to last token.
    Latency,
    /// Output tokens per second over all clients.
    Throughput,
}

impl From<ObjectiveArg> for PrecisionObjective {
    fn from(arg: ObjectiveArg) -> Self {
        match arg {
            ObjectiveArg::Latency => Self::Latency,
            ObjectiveArg::Throughput => Self::Throughput,
        }
    }
}

/// Parse `--max-ppl-increase`.
///
/// The percent sign is required. `2` could mean 2% or a factor and `0.02`
/// could mean 2% or 0.02%, so neither is guessed at.
pub(crate) fn parse_ppl_budget(raw: &str) -> Result<QualityBudget, String> {
    let text = raw.trim_ascii();
    let form = "write a percentage from 0% to 100% with its sign, for example 2% or 0.5%";
    let Some(number) = text.strip_suffix('%') else {
        return Err(match text.parse::<f64>() {
            Ok(v) if v.is_finite() && v >= 0.0 => {
                format!("{text:?} has no percent sign and is ambiguous; {form}")
            }
            _ => form.to_string(),
        });
    };
    let (whole, decimals) = number.split_once('.').unwrap_or((number, "0"));
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(whole) || !digits(decimals) || whole.len() > 3 || decimals.len() > 4 {
        return Err(format!("{form}, with at most four decimals"));
    }
    // Shift the decimal point in the text, so 2% is exactly the f64 0.02.
    let fraction: f64 = format!("{number}e-2")
        .parse()
        .map_err(|_| form.to_string())?;
    QualityBudget::new(fraction).map_err(|_| form.to_string())
}

/// A fraction as the percentage a user would type.
fn percent(fraction: f64) -> String {
    let text = format!("{:.4}", fraction * 100.0);
    format!("{}%", text.trim_end_matches('0').trim_end_matches('.'))
}

/// The candidates every search starts from, in measuring order: prefill-only
/// and full W4A4, each with and without the outer layers protected.
fn starting_candidates(format: Fp4Format, layers: u32) -> Result<Vec<PrecisionCandidate>> {
    let mut protections = Vec::new();
    // Protecting both ends of a short model would leave little to speed up.
    if layers > 4 * OUTER_LAYERS {
        let range = |first, last| ProtectedRange {
            projection: None,
            layers: LayerRange { first, last },
        };
        protections.push(vec![
            range(0, OUTER_LAYERS - 1),
            range(layers - OUTER_LAYERS, layers - 1),
        ]);
    }
    protections.push(Vec::new());
    let mut out = Vec::new();
    for phases in [
        PhaseModes::prefill_only(),
        PhaseModes::uniform(Fp4Mode::W4a4),
    ] {
        for protected in &protections {
            out.push(PrecisionCandidate::new(
                format,
                phases,
                RowRules::all(),
                protected.clone(),
            )?);
        }
    }
    Ok(out)
}

/// Everything a precision run would do, before any of it is done.
#[derive(Debug)]
pub(crate) struct PrecisionPlan {
    model_dir: PathBuf,
    model: ModelSignature,
    /// Decoder layers, from the config or else from the tensor names.
    layers: u32,
    device: DeviceSignature,
    groups: Vec<Fp4Group>,
    /// One entry per format with an eligible projection.
    candidates: Vec<(Fp4Format, Vec<PrecisionCandidate>)>,
    objective: PrecisionObjective,
    workload: PrecisionWorkload,
    requests: u32,
    budget: Option<QualityBudget>,
    corpus: Option<(PathBuf, CorpusFingerprint)>,
    max_trials: u32,
    output: PathBuf,
    /// FP4 variables set in this environment.
    switches: Vec<String>,
}

impl PrecisionPlan {
    /// Build the plan for a device. Reads the config, the safetensors headers
    /// and the evaluation text.
    pub(crate) fn new(
        args: &TuneArgs,
        device: DeviceSignature,
        build: Fp4BuildCapabilities,
        cuda: Option<Fp4DeviceCapabilities>,
    ) -> Result<Self> {
        let model_dir = args
            .model
            .clone()
            .context("--precision needs a local model directory (-m)")?;
        let workload = PrecisionWorkload {
            input_len: args.input_len,
            output_len: args.output_len,
            concurrency: args.concurrency(),
        };
        workload.validate()?;
        let config = read_config(&model_dir)?;
        let model = ModelSignature::from_config(&config);
        let groups = fp4_inventory(&model_dir, &config, build, cuda).map_err(|e| anyhow!(e))?;
        let layers = match model.num_hidden_layers {
            // Some configs give only a list of blocks.
            0 => groups
                .iter()
                .filter_map(|g| g.layers.last())
                .max()
                .map_or(0, |last| last.saturating_add(1)),
            n => u32::try_from(n).context("unusable num_hidden_layers")?,
        };
        let mut candidates = Vec::new();
        for format in [Fp4Format::NvFp4, Fp4Format::MxFp4] {
            if groups
                .iter()
                .any(|g| g.format == format && g.verdict.is_ok())
            {
                candidates.push((format, starting_candidates(format, layers)?));
            }
        }
        Ok(Self {
            corpus: args.eval_corpus.as_deref().map(read_corpus).transpose()?,
            output: profile_output(args, &device, &model)?,
            model_dir,
            model,
            layers,
            device,
            groups,
            candidates,
            objective: args.objective.map_or(
                if workload.concurrency == 1 {
                    PrecisionObjective::Latency
                } else {
                    PrecisionObjective::Throughput
                },
                Into::into,
            ),
            workload,
            requests: args.prompts(),
            budget: args.max_ppl_increase,
            max_trials: args.max_trials.unwrap_or(DEFAULT_MAX_TRIALS),
            switches: FP4_SWITCHES
                .iter()
                .filter(|name| std::env::var_os(name).is_some())
                .map(ToString::to_string)
                .collect(),
        })
    }

    /// The plan as `--dry-run` prints it.
    pub(crate) fn render(&self) -> String {
        let mut out = String::new();
        // Writing to a `String` cannot fail.
        let _ = self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) -> std::fmt::Result {
        writeln!(out, "precision plan (dry run)")?;
        writeln!(
            out,
            "  model:     {} ({} {}, {} layers)",
            self.model_dir.display(),
            // From the checkpoint, so without raw control characters.
            self.model.model_type.escape_debug(),
            self.model.quantization.escape_debug(),
            self.layers
        )?;
        writeln!(
            out,
            "  device:    {} ({})",
            self.device.name,
            self.device.arch.as_deref().unwrap_or("?")
        )?;
        let eligible: Vec<&str> = self.candidates.iter().map(|(f, _)| f.as_str()).collect();
        writeln!(
            out,
            "  formats:   {}",
            if eligible.is_empty() {
                "none eligible".to_string()
            } else {
                eligible.join(", ")
            }
        )?;
        for g in &self.groups {
            if let Ok(kernel) = &g.verdict {
                writeln!(out, "    {} can use {kernel}", describe_group(g))?;
            }
        }
        writeln!(
            out,
            "  objective: {}",
            match self.objective {
                PrecisionObjective::Latency => "latency",
                PrecisionObjective::Throughput => "throughput",
            }
        )?;
        writeln!(
            out,
            "  workload:  {} input + {} output tokens, {} concurrent, {} requests a trial",
            self.workload.input_len,
            self.workload.output_len,
            self.workload.concurrency,
            self.requests
        )?;
        match &self.budget {
            Some(b) => writeln!(
                out,
                "  quality:   at most {} perplexity increase over w4a16",
                percent(b.max_ppl_increase())
            )?,
            None => writeln!(
                out,
                "  quality:   no budget (a run needs --max-ppl-increase)"
            )?,
        }
        match &self.corpus {
            Some((path, f)) => writeln!(
                out,
                "  corpus:    {} ({} bytes, sha256 {})",
                path.display(),
                f.bytes,
                f.sha256
            )?,
            None => writeln!(out, "  corpus:    none (a run needs --eval-corpus)")?,
        }
        writeln!(
            out,
            "  output:    {} (not written by a dry run)",
            self.output.display()
        )?;

        writeln!(out, "phases")?;
        let known: Vec<&str> = InferencePhase::ALL
            .into_iter()
            .filter(|p| *p != InferencePhase::Unknown)
            .map(InferencePhase::as_str)
            .collect();
        writeln!(out, "  chosen per phase: {}", known.join(", "))?;
        writeln!(out, "  an unrecognized phase always runs w4a16")?;

        writeln!(out, "trials")?;
        let limit = self.max_trials as usize;
        for (format, candidates) in &self.candidates {
            writeln!(
                out,
                "  {}: 2 baselines, then at most {limit} candidates",
                format.as_str()
            )?;
            writeln!(out, "    baseline: forced w4a16 (quality reference)")?;
            writeln!(out, "    baseline: unchanged default")?;
            for c in candidates.iter().take(limit) {
                writeln!(out, "    candidate: {c}")?;
            }
            if let Some(more) = limit.checked_sub(candidates.len()).filter(|n| *n > 0) {
                writeln!(
                    out,
                    "    up to {more} more: refinements of the best candidates"
                )?;
            }
        }
        if self.candidates.is_empty() {
            writeln!(out, "  none: there is nothing to search")?;
        }

        writeln!(out, "excluded")?;
        let mut excluded = false;
        if self.groups.is_empty() {
            writeln!(out, "  the checkpoint stores no FP4 projection")?;
            excluded = true;
        }
        for g in &self.groups {
            if let Err(why) = &g.verdict {
                writeln!(out, "  {}: {why}", describe_group(g))?;
                excluded = true;
            }
        }
        for (_, candidates) in &self.candidates {
            for c in candidates.iter().skip(limit) {
                writeln!(out, "  {c}: over --max-trials {limit}")?;
                excluded = true;
            }
        }
        if !excluded {
            writeln!(out, "  nothing")?;
        }

        writeln!(out, "notes")?;
        writeln!(
            out,
            "  eligibility is judged from metadata; only an execution trace proves that w4a4 ran"
        )?;
        for name in &self.switches {
            writeln!(
                out,
                "  {name} is set and changes the unchanged-default baseline; unset it before a run"
            )?;
        }
        writeln!(
            out,
            "  this build can plan a precision search but not run one"
        )
    }
}

fn describe_group(g: &Fp4Group) -> String {
    let layers = match (g.layers.first(), g.layers.last()) {
        (Some(first), Some(last)) => {
            format!(" in {} layers ({first}-{last})", g.layers.len())
        }
        _ => String::new(),
    };
    format!(
        "{} {} x{}{layers}",
        g.format.as_str(),
        g.operation.as_str(),
        g.projections
    )
}

fn read_config(model_dir: &Path) -> Result<Value> {
    let path = model_dir.join("config.json");
    let text = read_regular_file_bounded(&path, MAX_CONFIG_JSON_BYTES).map_err(|e| anyhow!(e))?;
    let config: Value = serde_json::from_str(&mlxcel::models::sanitize_config_json(&text))
        .with_context(|| format!("parsing {}", path.display()))?;
    if !config.is_object() {
        bail!("{} is not a JSON object", path.display());
    }
    Ok(config)
}

fn read_corpus(path: &Path) -> Result<(PathBuf, CorpusFingerprint)> {
    let text = read_regular_file_bounded(path, MAX_CORPUS_BYTES)
        .map_err(|e| anyhow!("--eval-corpus: {e}"))?;
    if text.trim().is_empty() {
        bail!("--eval-corpus: {} holds no text", path.display());
    }
    Ok((path.to_path_buf(), CorpusFingerprint::of(text.as_bytes())))
}

/// `mlxcel tune --precision`.
pub(crate) fn run_precision_tune(args: &TuneArgs) -> Result<()> {
    if !args.dry_run {
        let missing: Vec<&str> = [
            (
                args.max_ppl_increase.is_none(),
                "--max-ppl-increase <PERCENT> (for example 2%)",
            ),
            (args.eval_corpus.is_none(), "--eval-corpus <FILE>"),
        ]
        .into_iter()
        .filter_map(|(absent, flag)| absent.then_some(flag))
        .collect();
        if !missing.is_empty() {
            bail!(
                "--precision needs {}: there is no default budget and no built-in evaluation text. Add --dry-run to see the plan without them",
                missing.join(" and ")
            );
        }
    }
    let plan = PrecisionPlan::new(
        args,
        DeviceSignature::current(),
        Fp4BuildCapabilities::current(),
        current_cuda_device(),
    )?;
    if args.dry_run {
        print!("{}", plan.render());
        return Ok(());
    }
    if plan.candidates.is_empty() {
        bail!(
            "--precision: no FP4 projection of {} can run as W4A4 on this device and build; --dry-run lists why",
            plan.model_dir.display()
        );
    }
    bail!(
        "--precision can plan a search but not run it yet: per-phase execution, the quality gate and the search itself are still being built (lablup/mlxcel#4586). Nothing was measured or written. Add --dry-run to see the plan"
    )
}

#[cfg(test)]
#[path = "tune_precision_tests.rs"]
mod tune_precision_tests;
