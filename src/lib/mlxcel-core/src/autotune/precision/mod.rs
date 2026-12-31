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

//! Precision search types shared by the tuner and the runtime (issue #4587,
//! epic #4586).
//!
//! These types say what a precision candidate is, what it was measured on and
//! what the measurement found. They do not measure, resolve or apply
//! anything:
//!
//! - #4588 stores a selection in a tuning profile as a [`PrecisionEntry`],
//!   bound to a checkpoint and device identity that a report deliberately does
//!   not carry, and finds it again with [`lookup_precision`].
//! - #4589 asks a candidate for a mode with
//!   [`PrecisionCandidate::requested_mode`] and passes the answer through the
//!   eligibility checks of [`crate::fp4_policy`].
//! - #4590 fills [`QualityMeasurement`], #4592 ranks trials and picks
//!   [`PrecisionReport::selected`].
//!
//! ## Reading
//!
//! A numerical decision is never guessed. [`decode_versioned`] refuses a
//! document whose schema is missing, older or newer, and the types refuse
//! unknown fields, unknown enum values, missing fields and out-of-range
//! values. There is no partial result: a caller that cannot read a document
//! keeps W4A16 or its unprofiled default.

use std::fmt;

use serde::Deserialize;
use serde::de::DeserializeOwned;

mod candidate;
mod digest_cache;
mod entry;
mod identity;
mod lookup;
mod quality;
mod report;

pub use candidate::{
    InferencePhase, LayerPosition, LayerRange, MAX_CANDIDATE_RANGES, PhaseModes,
    PrecisionCandidate, PrecisionQuery, ProjectionGroup, ProtectedRange, RowRange, RowRules,
};
pub use digest_cache::DigestCache;
pub use entry::{
    MAX_PRECISION_ENTRIES, PRECISION_SECTION_SCHEMA, PrecisionEntry, PrecisionProvenance,
    check_precision_target, decode_precision_section, store_precision_entry,
};
pub use identity::{
    AdapterFiles, AdapterIdentity, BuildIdentity, CheckpointIdentity, ExecutionIdentity,
    IdentityError, KvStorage, PRECISION_SETTINGS, PrecisionIdentity, ProcessSetup, WeightHashing,
    current_settings,
};
pub use lookup::{
    PrecisionFinding, PrecisionLookup, PrecisionRefusal, PrecisionSelection, RefusalReason,
    has_entry_for, lookup_precision,
};
pub use quality::{CorpusFingerprint, EvaluationSplit, QualityBudget, QualityMeasurement};
pub use report::{
    DispatchRecord, PRECISION_REPORT_SCHEMA, PrecisionObjective, PrecisionReport, PrecisionSearch,
    PrecisionWorkload, Rejection, RejectionReason, TimingMeasurement, Trial, TrialArm,
    TrialOutcome,
};

/// Why a precision document or value was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PrecisionError {
    /// The document's schema is not the one this build reads.
    UnsupportedSchema { found: u64, supported: u32 },
    /// Not JSON, or not the shape this schema defines.
    Malformed(String),
    /// Well formed, but the values contradict a rule of the type.
    Invalid(String),
}

impl fmt::Display for PrecisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchema { found, supported } => write!(
                f,
                "precision schema {found} is not supported (this build reads schema {supported})"
            ),
            Self::Malformed(why) => write!(f, "malformed precision document: {why}"),
            Self::Invalid(why) => write!(f, "invalid precision value: {why}"),
        }
    }
}

impl std::error::Error for PrecisionError {}

pub(crate) fn invalid<T>(why: impl Into<String>) -> Result<T, PrecisionError> {
    Err(PrecisionError::Invalid(why.into()))
}

/// Decode a JSON object that carries an integer `schema` field, checking the
/// schema before anything else so a newer document reports its version rather
/// than its first unfamiliar field.
///
/// `T` should use `deny_unknown_fields`. #4588 uses this for the precision
/// section of a tuning profile, with that section's own schema number.
pub fn decode_versioned<T: DeserializeOwned>(
    text: &str,
    supported: u32,
) -> Result<T, PrecisionError> {
    #[derive(Deserialize)]
    struct Head {
        schema: u64,
    }
    let malformed = |e: serde_json::Error| PrecisionError::Malformed(e.to_string());
    let head: Head = serde_json::from_str(text).map_err(malformed)?;
    if head.schema != u64::from(supported) {
        return Err(PrecisionError::UnsupportedSchema {
            found: head.schema,
            supported,
        });
    }
    serde_json::from_str(text).map_err(malformed)
}

/// Measured values are written with 12 significant digits, which `serde_json`
/// reads back exactly, so writing a report that was read back gives the same
/// text. A magnitude below `1e-11` is written as zero. A non-finite value is
/// an error, because JSON would turn it into `null`.
pub(crate) fn serialize_measured<S: serde::Serializer>(
    value: &f64,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if !value.is_finite() {
        return Err(serde::ser::Error::custom("non-finite measurement"));
    }
    serializer.serialize_f64(measured_digits(*value))
}

pub(crate) fn measured_digits(value: f64) -> f64 {
    if value.abs() < 1e-11 {
        return 0.0;
    }
    format!("{value:.11e}").parse().unwrap_or(value)
}

#[cfg(test)]
#[path = "../precision_tests.rs"]
mod precision_tests;

#[cfg(test)]
#[path = "../precision_profile_tests.rs"]
mod precision_profile_tests;
