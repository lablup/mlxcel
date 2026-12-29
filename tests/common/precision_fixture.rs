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

//! Precision entries for tests (issue #4593). Every measurement in them is
//! invented: they say nothing about any model.

use mlxcel_core::autotune::precision::{
    CorpusFingerprint, EvaluationSplit, PrecisionCandidate, PrecisionEntry, PrecisionIdentity,
    PrecisionObjective, PrecisionReport, PrecisionSearch, PrecisionWorkload, QualityBudget,
    QualityMeasurement, TimingMeasurement, Trial, TrialArm, TrialOutcome,
};

/// An entry that selects `candidate` where `identity` matches.
pub fn invented_entry(
    identity: PrecisionIdentity,
    candidate: &PrecisionCandidate,
) -> PrecisionEntry {
    let workload = PrecisionWorkload {
        input_len: 512,
        output_len: 64,
        concurrency: 1,
    };
    let quality = |split, nll_sum| QualityMeasurement {
        split,
        context_tokens: 512,
        forward_tokens: 1,
        scored_tokens: 1000,
        nll_sum,
        non_finite: 0,
        decided_margin: 2.0,
        decided_positions: 600,
        decided_flips: 0,
        max_flip_margin: 0.0,
        logit_error_p99: 0.1,
        logit_error_max: 0.2,
    };
    let trial = |arm, outcome, nll_sum| Trial {
        arm,
        outcome,
        quality: vec![
            quality(EvaluationSplit::Tuning, nll_sum),
            quality(EvaluationSplit::HeldOut, nll_sum),
        ],
        timing: vec![TimingMeasurement {
            workload,
            repeats: 1,
            total_ms: 1.0,
            ttft_ms: 1.0,
            tpot_ms: 1.0,
            output_tok_s: 1.0,
            relative_spread: 0.0,
            peak_memory_bytes: None,
        }],
        dispatch: Vec::new(),
    };
    let mut report = PrecisionReport::new(PrecisionSearch {
        format: candidate.format(),
        objective: PrecisionObjective::Latency,
        workloads: vec![workload],
        budget: QualityBudget::new(0.02).expect("a valid budget"),
        corpus: CorpusFingerprint::of(b"invented"),
        max_trials: 1,
    });
    report.trials = vec![
        trial(TrialArm::ForcedW4a16, TrialOutcome::Control, 2000.0),
        trial(
            TrialArm::Candidate(candidate.clone()),
            TrialOutcome::Accepted,
            2010.0,
        ),
    ];
    report.selected = Some(candidate.clone());
    PrecisionEntry::from_report(identity, &report, "2026-01-01").expect("a valid entry")
}
