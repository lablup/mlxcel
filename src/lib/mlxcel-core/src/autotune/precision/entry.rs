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

//! The precision section of a tuning profile: a list of selections, each with
//! the identity it applies to and the evidence it rests on (issue #4588).
//!
//! The section is raw JSON inside [`TuningProfile`]. It is decoded here and
//! nowhere else, so a section that is corrupt or from another version cannot
//! make the ordinary knobs of the same file unreadable. Entries are decoded
//! one by one for the same reason.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    DispatchRecord, EvaluationSplit, PRECISION_REPORT_SCHEMA, PrecisionCandidate, PrecisionError,
    PrecisionIdentity, PrecisionReport, Trial, TrialArm, TrialOutcome, invalid,
};
use crate::autotune::catalog::{DeviceSignature, ModelSignature, TuningProfile};
use crate::autotune::profile_file::{
    ProfileFileError, check_profile_target, printable, read_profile, update_profile,
};

/// Schema of the section and its entries. Raise it for any change that an
/// older build would misread, which includes every new field.
pub const PRECISION_SECTION_SCHEMA: u32 = 1;

/// Most entries in one section.
pub const MAX_PRECISION_ENTRIES: usize = 32;
/// Longest string or field name in an entry. Everything in one is a digest,
/// a version, a name or an enum value.
const MAX_STRING_BYTES: usize = 256;
/// Longest list in an entry: protected ranges, or distinct dispatch records.
const MAX_LIST: usize = super::MAX_CANDIDATE_RANGES;

/// Where an entry came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrecisionProvenance {
    /// UTC date of the measurement, `YYYY-MM-DD`.
    pub date: String,
    /// Candidates the search measured, of which the entry keeps the winner.
    pub candidates_measured: u32,
}

/// One selection that a start may apply where the identity matches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrecisionEntry {
    pub identity: PrecisionIdentity,
    /// The search, with the controls and the winning trial only.
    pub report: PrecisionReport,
    pub provenance: PrecisionProvenance,
}

impl PrecisionEntry {
    /// The entry for the selection of `report`, measured under `identity` on
    /// `date`. Refuses a report without a selection.
    ///
    /// Losing trials and the reasons for a fallback are free text for a
    /// person reading the report. They are left out, so an entry holds no
    /// text a corpus or a path could have reached. Equal dispatch records are
    /// kept once. More than 1024 distinct ones in a trial are refused.
    pub fn from_report(
        identity: PrecisionIdentity,
        report: &PrecisionReport,
        date: &str,
    ) -> Result<Self, PrecisionError> {
        let Some(selected) = &report.selected else {
            return invalid("a report without a selection has nothing to store");
        };
        let is_candidate = |t: &&Trial| matches!(t.arm, TrialArm::Candidate(_));
        let measured = report.trials.iter().filter(is_candidate).count();
        let mut kept = PrecisionReport {
            schema: report.schema,
            search: report.search.clone(),
            trials: report
                .trials
                .iter()
                .filter(|t| match &t.arm {
                    TrialArm::Candidate(c) => c == selected,
                    _ => true,
                })
                .cloned()
                .collect(),
            selected: Some(selected.clone()),
        };
        for trial in &mut kept.trials {
            // One record for each distinct launch: a trace repeats them for
            // every layer and token.
            let mut seen: Vec<DispatchRecord> = Vec::new();
            for mut record in std::mem::take(&mut trial.dispatch) {
                record.fallback_reason = None;
                if !seen.contains(&record) {
                    seen.push(record);
                }
            }
            trial.dispatch = seen;
        }
        let entry = Self {
            identity,
            report: kept,
            provenance: PrecisionProvenance {
                date: date.to_string(),
                candidates_measured: u32::try_from(measured).unwrap_or(u32::MAX),
            },
        };
        entry.to_value()?;
        Ok(entry)
    }

    /// The candidate to apply. [`Self::validate`] guarantees there is one.
    pub(super) fn candidate(&self) -> Option<&PrecisionCandidate> {
        self.report.selected.as_ref()
    }

    /// Perplexity increase of the winner over forced W4A16 on `split`, over
    /// all its measurements together, as the budget is checked.
    #[must_use]
    pub fn ppl_increase(&self, split: EvaluationSplit) -> Option<f64> {
        let trial = |wanted: &dyn Fn(&TrialArm) -> bool| {
            self.report.trials.iter().find(|trial| wanted(&trial.arm))
        };
        pooled_ppl_increase(
            trial(&|arm| matches!(arm, TrialArm::Candidate(_)))?,
            trial(&|arm| matches!(arm, TrialArm::ForcedW4a16))?,
            split,
        )
    }

    /// Check the parts and that they agree. Every entry that is read or
    /// written passes through this.
    pub fn validate(&self) -> Result<(), PrecisionError> {
        self.identity.validate()?;
        self.report.validate()?;
        let Some(selected) = &self.report.selected else {
            return invalid("an entry without a selection");
        };
        let date = self.provenance.date.as_bytes();
        let is_date = date.len() == 10
            && date.iter().enumerate().all(|(i, b)| match i {
                4 | 7 => *b == b'-',
                _ => b.is_ascii_digit(),
            });
        if !is_date {
            return invalid("the date is not YYYY-MM-DD");
        }
        let mut winner = None;
        let mut reference = None;
        for trial in &self.report.trials {
            match (&trial.arm, &trial.outcome) {
                (TrialArm::Candidate(c), TrialOutcome::Accepted) if c == selected => {
                    winner = Some(trial);
                }
                (TrialArm::Candidate(_), _) => {
                    return invalid("an entry holds a trial other than the winner");
                }
                (TrialArm::ForcedW4a16, _) => reference = Some(trial),
                (TrialArm::UnchangedDefault, _) => {}
            }
            for record in &trial.dispatch {
                let is_name = !record.kernel.is_empty()
                    && record
                        .kernel
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"-_.:+".contains(&b));
                if !is_name || record.fallback_reason.is_some() {
                    return invalid("a dispatch record holds free text");
                }
            }
        }
        let (Some(winner), Some(reference)) = (winner, reference) else {
            return invalid("an entry without the winning and the reference trial");
        };
        if self.provenance.candidates_measured == 0 {
            return invalid("an entry whose search measured nothing");
        }
        for split in [EvaluationSplit::Tuning, EvaluationSplit::HeldOut] {
            let fits = pooled_ppl_increase(winner, reference, split)
                .is_some_and(|v| self.report.search.budget.admits_ppl_increase(v));
            if !fits {
                return invalid("the selection exceeds its own quality budget");
            }
        }
        Ok(())
    }

    fn to_value(&self) -> Result<Value, PrecisionError> {
        self.validate()?;
        let value =
            serde_json::to_value(self).map_err(|e| PrecisionError::Invalid(e.to_string()))?;
        check_bounds(&value)?;
        Ok(value)
    }

    fn from_value(value: &Value) -> Result<Self, PrecisionError> {
        check_bounds(value)?;
        // Nested, so the version would otherwise surface as an odd field.
        if let Some(found) = value.pointer("/report/schema").and_then(Value::as_u64)
            && found != u64::from(PRECISION_REPORT_SCHEMA)
        {
            return Err(PrecisionError::UnsupportedSchema {
                found,
                supported: PRECISION_REPORT_SCHEMA,
            });
        }
        let entry = Self::deserialize(value)
            .map_err(|e| PrecisionError::Malformed(printable(&e.to_string())))?;
        entry.validate()?;
        Ok(entry)
    }
}

/// Perplexity increase over all measurements of `split` together.
///
/// How the gate (#4590) judges single shapes is its own decision. If every
/// shape is within the budget then so is their token-weighted mean, so an
/// entry that fails here was accepted by no gate.
fn pooled_ppl_increase(winner: &Trial, reference: &Trial, split: EvaluationSplit) -> Option<f64> {
    let (mut delta, mut tokens) = (0.0, 0.0);
    // Different histories can reach the same decode shape. Pair repeated
    // shapes in observation order, consuming each control exactly once.
    let mut controls: Vec<_> = reference
        .quality
        .iter()
        .filter(|q| q.split == split)
        .collect();
    for q in winner.quality.iter().filter(|q| q.split == split) {
        let index = controls
            .iter()
            .position(|r| q.ppl_increase_over(r).is_some())?;
        let r = controls.remove(index);
        delta += q.nll_sum - r.nll_sum;
        tokens += q.scored_tokens as f64;
    }
    // Rounding in twelve stored digits must not reject a budget met exactly.
    (tokens > 0.0).then(|| super::measured_digits((delta / tokens).exp_m1()))
}

/// Refuse oversized or unprintable parts before anything interprets them.
fn check_bounds(value: &Value) -> Result<(), PrecisionError> {
    let text = |s: &str| {
        if s.len() > MAX_STRING_BYTES || s != printable(s) {
            return invalid("a string is too long or has control characters");
        }
        Ok(())
    };
    match value {
        Value::String(s) => text(s),
        Value::Array(items) => {
            if items.len() > MAX_LIST {
                return invalid(format!("a list has more than {MAX_LIST} items"));
            }
            items.iter().try_for_each(check_bounds)
        }
        Value::Object(fields) => {
            if fields.len() > MAX_LIST {
                return invalid(format!("an object has more than {MAX_LIST} fields"));
            }
            fields.iter().try_for_each(|(name, value)| {
                text(name)?;
                check_bounds(value)
            })
        }
        _ => Ok(()),
    }
}

/// The raw entries of a section.
fn raw_entries(section: &Value) -> Result<&Vec<Value>, PrecisionError> {
    let Some(found) = section.get("schema").and_then(Value::as_u64) else {
        return Err(PrecisionError::Malformed(
            "the section has no integer schema".into(),
        ));
    };
    if found != u64::from(PRECISION_SECTION_SCHEMA) {
        return Err(PrecisionError::UnsupportedSchema {
            found,
            supported: PRECISION_SECTION_SCHEMA,
        });
    }
    match (section.as_object().map(|o| o.len()), section.get("entries")) {
        (Some(2), Some(Value::Array(entries))) if entries.len() <= MAX_PRECISION_ENTRIES => {
            Ok(entries)
        }
        (Some(2), Some(Value::Array(_))) => {
            invalid(format!("more than {MAX_PRECISION_ENTRIES} entries"))
        }
        _ => Err(PrecisionError::Malformed(
            "the section is not a schema and a list of entries".into(),
        )),
    }
}

/// Decode a section: an error for the whole of it, or one result an entry.
pub fn decode_precision_section(
    section: &Value,
) -> Result<Vec<Result<PrecisionEntry, PrecisionError>>, PrecisionError> {
    Ok(raw_entries(section)?
        .iter()
        .map(PrecisionEntry::from_value)
        .collect())
}

/// The entries of `section` that stay when one for `identity` is added. Those
/// that differ from it in nothing but the build go, because a newer
/// measurement makes them useless. All others are kept as they are, readable
/// or not.
fn remaining(
    section: Option<&Value>,
    identity: &PrecisionIdentity,
) -> Result<Vec<Value>, PrecisionError> {
    let mut entries = match section {
        Some(section) => raw_entries(section)?.clone(),
        None => Vec::new(),
    };
    entries.retain(|old| {
        !PrecisionEntry::from_value(old).is_ok_and(|old| old.identity.same_except_build(identity))
    });
    if entries.len() >= MAX_PRECISION_ENTRIES {
        return invalid(format!(
            "it already holds {MAX_PRECISION_ENTRIES} entries; delete those no longer needed or \
             choose another output file"
        ));
    }
    Ok(entries)
}

/// Check that [`store_precision_entry`] would accept an entry for `identity`.
/// A search calls this before it spends hours measuring, in place of
/// [`check_profile_target`].
pub fn check_precision_target(
    path: &Path,
    device: &DeviceSignature,
    model: &ModelSignature,
    identity: &PrecisionIdentity,
) -> Result<(), ProfileFileError> {
    check_profile_target(path, device, model)?;
    let profile = read_profile(path, device, model)?;
    remaining(profile.and_then(|p| p.precision).as_ref(), identity)
        .map(|_| ())
        .map_err(refused)
}

fn refused(e: PrecisionError) -> ProfileFileError {
    ProfileFileError::Refused(format!("the precision section is left as it is: {e}"))
}

/// Add `entry` to the profile at `path`, creating the file when there is
/// none, and keep everything else in it: the knobs, the other tuners'
/// sections and the entries of other checkpoints that share the file.
///
/// A section this build cannot read is refused rather than replaced.
pub fn store_precision_entry(
    path: &Path,
    device: &DeviceSignature,
    model: &ModelSignature,
    entry: &PrecisionEntry,
) -> Result<TuningProfile, ProfileFileError> {
    update_profile(path, device, model, |profile| {
        let value = entry.to_value().map_err(refused)?;
        let mut entries =
            remaining(profile.precision.as_ref(), &entry.identity).map_err(refused)?;
        entries.push(value);
        profile.precision =
            Some(serde_json::json!({"schema": PRECISION_SECTION_SCHEMA, "entries": entries}));
        Ok(())
    })
}
