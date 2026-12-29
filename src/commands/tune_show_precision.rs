// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! The precision part of `mlxcel tune --show-profile` (issue #4593): the entry
//! a start of a model would follow, what it decides and what it rests on, or
//! why there is none.

use std::path::Path;

use mlxcel_core::autotune::precision::{
    DigestCache, EvaluationSplit, ExecutionIdentity, InferencePhase, KvStorage, PrecisionLookup,
    PrecisionSelection, PrecisionWorkload, ProcessSetup, RowRange, TrialArm, WeightHashing,
    lookup_precision,
};
use mlxcel_core::autotune::profile_file::printable;
use mlxcel_core::cache::{BatchKvQuantConfig, KVCacheMode};
use mlxcel_core::fp4_policy::{Fp4Mode, Fp4Operation};
use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};

/// The precision entry for a start of `model` with an fp16 KV cache, no
/// adapter and this environment, or why there is none. Reads the weights
/// when an entry fits the checkpoint and their digests are not cached, also
/// when it is for another KV cache, so that a start finds the digests.
pub(super) fn precision_lines(model: &Path) -> Vec<String> {
    let setup = ProcessSetup {
        kv: KvStorage::resolve(KVCacheMode::Fp16, &BatchKvQuantConfig::default()),
        changes_model_at_load: false,
    };
    let execution = match ExecutionIdentity::current(&setup) {
        Ok(execution) => execution,
        // Without a CUDA device there is no FP4 precision to choose.
        Err(_) if gpu_backend_kind() != GpuBackendKind::Cuda => return Vec::new(),
        Err(e) => return vec![format!("precision: none ({e})")],
    };
    const FOR: &str = "precision for fp16 KV without adapters";
    let (mut lines, findings) = match lookup_precision(&PrecisionLookup {
        model_dir: model,
        adapters: &[],
        execution: &execution,
        digests: &DigestCache::from_cache_root(),
        hashing: WeightHashing::HashMissing,
    }) {
        Ok(found) => {
            let verdict = match mlxcel::precision_startup::explicit_route() {
                Some(name) => format!("matches, but {name} is set and wins"),
                None => "applies".to_string(),
            };
            let mut lines = vec![format!("{FOR}: {verdict}, from {}", found.source)];
            lines.extend(selection_lines(&found));
            (lines, found.findings)
        }
        Err(refusal) => (vec![format!("{FOR}: none ({refusal})")], refusal.findings),
    };
    lines.extend(findings.iter().map(|f| format!("  not used: {f}")));
    lines.iter().map(|line| printable(line)).collect()
}

/// What a selection decides, and its evidence.
fn selection_lines(found: &PrecisionSelection) -> Vec<String> {
    let candidate = &found.candidate;
    let entry = &found.entry;
    let search = &entry.report.search;
    let mut lines = vec![format!("  format:    {}", candidate.format().as_str())];
    for (mode, label) in [(Fp4Mode::W4a4, "w4a4: "), (Fp4Mode::W4a16, "w4a16:")] {
        let phases: Vec<&str> = InferencePhase::ALL
            .into_iter()
            .filter(|phase| candidate.phases().mode(*phase) == mode)
            .map(InferencePhase::as_str)
            .collect();
        if !phases.is_empty() {
            lines.push(format!("  {label}    {}", phases.join(", ")));
        }
    }
    let ranges = |ranges: &[RowRange]| join(ranges).unwrap_or_else(|| "none".into());
    let rows = candidate.w4a4_rows();
    lines.push(format!(
        "  w4a4 rows: {}",
        [
            Fp4Operation::Dense,
            Fp4Operation::GatedMlp,
            Fp4Operation::RoutedMoe
        ]
        .map(|op| format!("{} {}", op.as_str(), ranges(rows.ranges(op))))
        .join("; ")
    ));
    lines.push(format!(
        "  protected: {}",
        join(candidate.protected()).unwrap_or_else(|| "none".into())
    ));
    lines.push(format!(
        "  workloads: {} (no speed or quality was measured outside them)",
        search
            .workloads
            .iter()
            .map(|w: &PrecisionWorkload| format!(
                "{} in / {} out x {}",
                w.input_len, w.output_len, w.concurrency
            ))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    lines.push(format!(
        "  quality:   perplexity {}, budget {}",
        quality(found),
        percent(search.budget.max_ppl_increase())
    ));
    lines.push(format!(
        "  measured:  {}, mlxcel {}, {} candidates, on {}",
        entry.provenance.date,
        entry.identity.execution.build.mlxcel_version,
        entry.provenance.candidates_measured,
        entry.identity.execution.device.name
    ));
    lines
}

/// The largest perplexity increase over forced W4A16 on each split.
fn quality(found: &PrecisionSelection) -> String {
    let trials = &found.entry.report.trials;
    let arm = |wanted: &TrialArm| {
        trials
            .iter()
            .find(|trial| trial.arm == *wanted)
            .map_or(&[][..], |trial| &trial.quality)
    };
    let winner = arm(&TrialArm::Candidate(found.candidate.clone()));
    let reference = arm(&TrialArm::ForcedW4a16);
    [
        (EvaluationSplit::HeldOut, "held out"),
        (EvaluationSplit::Tuning, "tuning"),
    ]
    .into_iter()
    .filter_map(|(split, label)| {
        winner
            .iter()
            .filter(|q| q.split == split)
            .filter_map(|q| reference.iter().find_map(|r| q.ppl_increase_over(r)))
            .max_by(f64::total_cmp)
            .map(|increase| format!("{} {label}", percent(increase)))
    })
    .collect::<Vec<_>>()
    .join(", ")
}

fn percent(fraction: f64) -> String {
    format!("{:+.2}%", fraction * 100.0)
}

fn join<T: ToString>(items: &[T]) -> Option<String> {
    (!items.is_empty()).then(|| {
        items
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    })
}

#[cfg(test)]
#[path = "tune_show_precision_tests.rs"]
mod tests;
