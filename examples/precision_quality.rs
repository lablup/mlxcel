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

//! Run one paired quality gate in an isolated process. See docs/tuning-profiles.md.

use anyhow::{Context, Result, ensure};
use mlxcel::precision_quality::{QualityEvaluator, QualityPlan};
use mlxcel_core::autotune::precision::{EvaluationSplit, PrecisionCandidate, QualityBudget};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        (5..=6).contains(&args.len()),
        "precision_quality MODEL CORPUS CANDIDATE.json MAX_PPL_FRACTION [tuning|held_out]"
    );
    let split = match args.get(5).map(String::as_str).unwrap_or("tuning") {
        "tuning" => EvaluationSplit::Tuning,
        "held_out" => EvaluationSplit::HeldOut,
        _ => anyhow::bail!("expected tuning or held_out"),
    };
    let budget = QualityBudget::new(args[4].parse()?)?;
    let candidate: PrecisionCandidate = serde_json::from_slice(&std::fs::read(&args[3])?)?;
    let corpus = std::fs::read_to_string(&args[2])?;
    mlxcel::initialize_runtime_checked().map_err(|err| anyhow::anyhow!("{err}"))?;
    let (model, tokenizer) = mlxcel_core::fp4_runtime::with_candidate(&candidate, || {
        mlxcel::load_model(std::path::Path::new(&args[1]))
    })
    .context("loading quality model")?;
    let mut evaluator =
        QualityEvaluator::new(&model, &tokenizer, &corpus, QualityPlan::default(), budget)?;
    let result = evaluator.evaluate(&candidate, split)?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    if let Some(rejection) = result.rejection {
        anyhow::bail!("{:?} {}", rejection.reason, rejection.detail);
    }
    Ok(())
}
