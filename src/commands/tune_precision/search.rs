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

//! Offline policy search. Only the provisional winner can open the second split.

use super::*;
use anyhow::ensure;
use mlxcel_core::autotune::precision::*;
use std::collections::VecDeque;

mod runner;
mod timing;
pub(super) use runner::run;

fn reject(reason: RejectionReason, detail: impl Into<String>) -> TrialOutcome {
    TrialOutcome::Rejected(Rejection {
        reason,
        detail: detail.into(),
    })
}

fn cost(t: &TimingMeasurement, objective: PrecisionObjective) -> f64 {
    match objective {
        PrecisionObjective::Latency => t.total_ms,
        PrecisionObjective::Throughput => 1.0 / t.output_tok_s,
    }
}

// Prefer the unchanged process when improvement falls inside either arm's
// measured noise. Memory breaks near ties between candidates.
pub(in crate::commands) fn promotion(
    trial: &TimingMeasurement,
    baseline: &TimingMeasurement,
    objective: PrecisionObjective,
    floor: f64,
) -> bool {
    let margin = floor
        .max(trial.relative_spread)
        .max(baseline.relative_spread);
    let (a, b) = (cost(trial, objective), cost(baseline, objective));
    b.is_finite()
        && a.is_finite()
        && a > 0.0
        && b.is_finite()
        && a < b * (1.0 - margin)
        && trial.peak_memory_bytes.is_some()
        && baseline.peak_memory_bytes.is_some()
}

fn best(report: &PrecisionReport) -> Option<usize> {
    let mut winner: Option<usize> = None;
    for (i, trial) in report.trials.iter().enumerate() {
        if trial.outcome != TrialOutcome::Accepted {
            continue;
        }
        let t = trial.timing.first()?;
        if winner.is_none_or(|prev| {
            let old = &report.trials[prev].timing[0];
            let a = cost(t, report.search.objective);
            let b = cost(old, report.search.objective);
            let band = old.relative_spread.max(t.relative_spread) * a.max(b);
            a + band < b || ((a - b).abs() <= band && t.peak_memory_bytes < old.peak_memory_bytes)
        }) {
            winner = Some(i);
        }
    }
    winner
}

fn proposals(
    report: &PrecisionReport,
    seeds: &[PrecisionCandidate],
    layers: u32,
) -> Result<VecDeque<PrecisionCandidate>> {
    let mut queue = VecDeque::new();
    let mut push = |c: PrecisionCandidate| {
        if !c.is_w4a16()
            && !queue.contains(&c)
            && !report
                .trials
                .iter()
                .any(|t| matches!(&t.arm,TrialArm::Candidate(other) if other==&c))
        {
            queue.push_back(c);
        }
    };
    for seed in seeds {
        push(seed.clone());
    }
    let format = report.search.format;
    // A shape-specific row rule is useful even when no microbenchmark
    // resolves a crossover. Never infer a faster interval across a gap.
    let rows = report.search.workloads[0].input_len;
    push(PrecisionCandidate::new(
        format,
        PhaseModes::prefill_only(),
        RowRules::uniform(vec![RowRange {
            min: rows,
            max: Some(rows),
        }]),
        vec![],
    )?);
    if layers > 1 {
        let middle = layers / 2;
        for (first, last) in [(0, middle - 1), (middle, layers - 1)] {
            push(PrecisionCandidate::new(
                format,
                PhaseModes::prefill_only(),
                RowRules::all(),
                vec![ProtectedRange {
                    layers: LayerRange { first, last },
                    projection: None,
                }],
            )?);
        }
        // Refine a promising protected block, never a held-out failure.
        if let Some(i) = best(report)
            && let TrialArm::Candidate(base) = &report.trials[i].arm
        {
            for (at, block) in base.protected().iter().enumerate() {
                let LayerRange { first, last } = block.layers;
                let mid = first + (last - first) / 2;
                let mut cuts = Vec::new();
                if first < last {
                    cuts.extend([
                        ProtectedRange {
                            layers: LayerRange { first, last: mid },
                            ..*block
                        },
                        ProtectedRange {
                            layers: LayerRange {
                                first: mid + 1,
                                last,
                            },
                            ..*block
                        },
                    ]);
                }
                if block.projection.is_none() {
                    for group in [
                        ProjectionGroup::Gate,
                        ProjectionGroup::Up,
                        ProjectionGroup::Down,
                    ] {
                        cuts.push(ProtectedRange {
                            projection: Some(group),
                            ..*block
                        });
                    }
                }
                for cut in cuts {
                    let mut protected = base.protected().to_vec();
                    protected[at] = cut;
                    push(PrecisionCandidate::new(
                        format,
                        *base.phases(),
                        base.w4a4_rows().clone(),
                        protected,
                    )?);
                }
            }
        }
    }
    Ok(queue)
}

fn next(
    report: &PrecisionReport,
    seeds: &[PrecisionCandidate],
    layers: u32,
) -> Result<Option<PrecisionCandidate>> {
    let count = report
        .trials
        .iter()
        .filter(|t| matches!(t.arm, TrialArm::Candidate(_)))
        .count();
    if count >= report.search.max_trials as usize {
        return Ok(None);
    }
    Ok(proposals(report, seeds, layers)?.pop_front())
}

fn finish(
    report: &mut PrecisionReport,
    checked: impl FnOnce(
        &PrecisionCandidate,
    ) -> Result<(
        Vec<QualityMeasurement>,
        Vec<QualityMeasurement>,
        Option<Rejection>,
    )>,
) -> Result<()> {
    let validated = report.trials.iter().any(|trial| {
        trial.quality.iter().any(|q| q.split == EvaluationSplit::HeldOut)
            || matches!(&trial.outcome, TrialOutcome::Rejected(r) if r.reason == RejectionReason::FailedHeldOut)
    });
    ensure!(
        report.selected.is_none() && !validated,
        "held-out split already consumed"
    );
    let Some(i) = best(report) else { return Ok(()) };
    let TrialArm::Candidate(winner) = report.trials[i].arm.clone() else {
        unreachable!()
    };
    let (reference, candidate, rejection) = checked(&winner)?;
    let control = report
        .trials
        .iter_mut()
        .find(|t| t.arm == TrialArm::ForcedW4a16)
        .context("missing W4A16 control")?;
    control.quality.extend(reference);
    report.trials[i].quality.extend(candidate);
    if let Some(r) = rejection {
        report.trials[i].outcome = reject(
            RejectionReason::FailedHeldOut,
            format!("{:?}: {}", r.reason, r.detail),
        );
    } else {
        report.selected = Some(winner);
    }
    report.validate()?;
    Ok(())
}

#[cfg(test)]
mod tests;
