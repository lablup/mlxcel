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

//! What a search was asked to do and what each trial found.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use super::{
    CorpusFingerprint, EvaluationSplit, InferencePhase, PrecisionCandidate, PrecisionError,
    QualityBudget, QualityMeasurement, decode_versioned, invalid, serialize_measured,
};
use crate::fp4_policy::{Fp4Format, Fp4Mode, Fp4Operation};

/// Schema of [`PrecisionReport`]. Raise it for any change that an older build
/// would misread, which includes every new field.
pub const PRECISION_REPORT_SCHEMA: u32 = 1;

/// What the search improves within the quality budget (#4592).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrecisionObjective {
    /// Time from request to last token.
    Latency,
    /// Output tokens per second over all clients.
    Throughput,
}

/// One load shape a candidate is timed under. A search over a mix holds
/// several (#4594).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrecisionWorkload {
    pub input_len: u32,
    pub output_len: u32,
    pub concurrency: u32,
}

impl PrecisionWorkload {
    pub fn validate(&self) -> Result<(), PrecisionError> {
        if self.input_len == 0 || self.output_len == 0 || self.concurrency == 0 {
            return invalid("workload sizes must be positive");
        }
        Ok(())
    }
}

/// The inputs of one search. Equal searches are necessary, and not sufficient,
/// to compare two reports or to resume a stopped one (#4592): neither the
/// checkpoint nor the device and build is named here, so the caller must also
/// match the identity stored next to the report (#4588).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrecisionSearch {
    pub format: Fp4Format,
    pub objective: PrecisionObjective,
    pub workloads: Vec<PrecisionWorkload>,
    pub budget: QualityBudget,
    pub corpus: CorpusFingerprint,
    /// Most candidates to measure. The two controls are not counted.
    pub max_trials: u32,
}

impl PrecisionSearch {
    pub fn validate(&self) -> Result<(), PrecisionError> {
        if self.workloads.is_empty() || self.max_trials == 0 {
            return invalid("a search needs a workload and at least one trial");
        }
        for workload in &self.workloads {
            workload.validate()?;
        }
        self.corpus.validate()
    }
}

/// What a trial ran.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialArm {
    /// Control: `MLXCEL_FP4_MODE=w4a16`. Quality is relative to it.
    ForcedW4a16,
    /// Control: the configuration a start without any precision profile has.
    UnchangedDefault,
    Candidate(PrecisionCandidate),
}

/// Timing of one trial under one workload (#4592, #4594).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimingMeasurement {
    pub workload: PrecisionWorkload,
    pub repeats: u32,
    /// Medians over the repeats.
    #[serde(serialize_with = "serialize_measured")]
    pub total_ms: f64,
    #[serde(serialize_with = "serialize_measured")]
    pub ttft_ms: f64,
    #[serde(serialize_with = "serialize_measured")]
    pub tpot_ms: f64,
    #[serde(serialize_with = "serialize_measured")]
    pub output_tok_s: f64,
    /// Relative spread of the value the objective ranks by.
    #[serde(serialize_with = "serialize_measured")]
    pub relative_spread: f64,
    #[serde(deserialize_with = "Option::deserialize")]
    pub peak_memory_bytes: Option<u64>,
}

/// One kernel launch as the runtime traced it (#4589). A candidate whose
/// requested W4A4 fell back measured something else (#4590).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DispatchRecord {
    pub operation: Fp4Operation,
    pub phase: InferencePhase,
    pub rows: u32,
    pub requested: Fp4Mode,
    pub effective: Fp4Mode,
    pub kernel: String,
    #[serde(deserialize_with = "Option::deserialize")]
    pub fallback_reason: Option<String>,
}

/// Why a candidate was not eligible to win (#4590, #4592).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RejectionReason {
    OverQualityBudget,
    NonFinite,
    InsufficientCoverage,
    UnexpectedFallback,
    NoSpeedup,
    FailedHeldOut,
    /// The worker crashed, timed out or was cancelled.
    TrialFailed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rejection {
    pub reason: RejectionReason,
    /// The numbers behind the reason, without corpus text.
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialOutcome {
    /// A control, which cannot win or lose.
    Control,
    Accepted,
    Rejected(Rejection),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trial {
    pub arm: TrialArm,
    pub outcome: TrialOutcome,
    pub quality: Vec<QualityMeasurement>,
    pub timing: Vec<TimingMeasurement>,
    pub dispatch: Vec<DispatchRecord>,
}

/// The result of one search.
///
/// A report is evidence, not permission: it names neither the checkpoint nor
/// the device, so nothing may apply [`Self::selected`] from it. #4588 stores
/// the selection with the identity that makes it applicable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrecisionReport {
    pub schema: u32,
    pub search: PrecisionSearch,
    pub trials: Vec<Trial>,
    /// The winner, always an accepted trial that was also measured on the
    /// held-out split, with a forced-W4A16 measurement to compare each of its
    /// own with. `null` keeps the unchanged default.
    #[serde(deserialize_with = "Option::deserialize")]
    pub selected: Option<PrecisionCandidate>,
}

impl PrecisionReport {
    /// A report of `search` with no trials yet.
    #[must_use]
    pub fn new(search: PrecisionSearch) -> Self {
        Self {
            schema: PRECISION_REPORT_SCHEMA,
            search,
            trials: Vec::new(),
            selected: None,
        }
    }

    /// Read a report; see the module documentation for what is refused.
    pub fn from_json(text: &str) -> Result<Self, PrecisionError> {
        let report: Self = decode_versioned(text, PRECISION_REPORT_SCHEMA)?;
        report.validate()?;
        Ok(report)
    }

    /// Pretty JSON with a final newline. Refuses an inconsistent report, so
    /// whatever this writes [`Self::from_json`] reads back.
    pub fn to_json(&self) -> Result<String, PrecisionError> {
        self.validate()?;
        serde_json::to_string_pretty(self)
            .map(|text| text + "\n")
            .map_err(|e| PrecisionError::Invalid(e.to_string()))
    }

    /// Check that the parts agree with each other. It does not judge quality:
    /// whether an accepted trial deserved it is the gate's decision (#4590).
    pub fn validate(&self) -> Result<(), PrecisionError> {
        if self.schema != PRECISION_REPORT_SCHEMA {
            return Err(PrecisionError::UnsupportedSchema {
                found: u64::from(self.schema),
                supported: PRECISION_REPORT_SCHEMA,
            });
        }
        self.search.validate()?;
        let mut seen = HashSet::new();
        let mut candidates = 0u32;
        for trial in &self.trials {
            if !seen.insert(&trial.arm) {
                return invalid("the same arm appears twice");
            }
            trial.validate(&self.search)?;
            if matches!(trial.arm, TrialArm::Candidate(_)) {
                candidates += 1;
            }
        }
        if candidates > self.search.max_trials {
            return invalid(format!(
                "{candidates} candidates exceed max_trials {}",
                self.search.max_trials
            ));
        }
        if let Some(selected) = &self.selected
            && !self.supports(selected)
        {
            return invalid(
                "the selected candidate is not an accepted trial with a held-out measurement and a forced W4A16 reference for each measurement",
            );
        }
        Ok(())
    }

    /// Whether the trials hold the evidence that a selection needs.
    fn supports(&self, selected: &PrecisionCandidate) -> bool {
        let arm = |wanted: &TrialArm| self.trials.iter().find(|t| t.arm == *wanted);
        let (Some(winner), Some(reference)) = (
            arm(&TrialArm::Candidate(selected.clone())),
            arm(&TrialArm::ForcedW4a16),
        ) else {
            return false;
        };
        winner.outcome == TrialOutcome::Accepted
            && winner
                .quality
                .iter()
                .any(|q| q.split == EvaluationSplit::HeldOut)
            && winner.quality.iter().all(|q| {
                reference
                    .quality
                    .iter()
                    .any(|r| q.ppl_increase_over(r).is_some())
            })
    }
}

impl Trial {
    fn validate(&self, search: &PrecisionSearch) -> Result<(), PrecisionError> {
        let is_control = !matches!(self.arm, TrialArm::Candidate(_));
        if is_control != (self.outcome == TrialOutcome::Control) {
            return invalid("controls, and only controls, have the control outcome");
        }
        if let TrialArm::Candidate(c) = &self.arm
            && (c.format() != search.format || c.is_w4a16())
        {
            return invalid("a candidate must use the searched format and ask for w4a4 somewhere");
        }
        for q in &self.quality {
            q.validate()?;
        }
        if self.outcome == TrialOutcome::Accepted
            && (!self
                .quality
                .iter()
                .any(|q| q.split == EvaluationSplit::Tuning)
                || self.quality.iter().any(|q| q.non_finite > 0)
                || !search
                    .workloads
                    .iter()
                    .all(|w| self.timing.iter().any(|t| t.workload == *w)))
        {
            return invalid(
                "an accepted trial needs finite tuning quality and a timing for every workload",
            );
        }
        if self
            .dispatch
            .iter()
            .any(|d| d.requested == Fp4Mode::Auto || d.effective == Fp4Mode::Auto)
        {
            return invalid("a dispatch record must name w4a4 or w4a16, not auto");
        }
        for t in &self.timing {
            let values = [
                t.total_ms,
                t.ttft_ms,
                t.tpot_ms,
                t.output_tok_s,
                t.relative_spread,
            ];
            if t.repeats == 0 || values.iter().any(|v| !v.is_finite() || *v < 0.0) {
                return invalid("timing values must be finite and not negative, with repeats");
            }
            if !search.workloads.contains(&t.workload) {
                return invalid("a timing names a workload outside the search");
            }
        }
        Ok(())
    }
}
