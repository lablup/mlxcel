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

//! Finding the precision entry that applies to a start (issue #4588).
//!
//! [`catalog::select_profile`] picks one profile by architecture and is left
//! alone. An entry applies by its own identity, wherever its file ranks in
//! that contest, so this looks at every visible file.
//!
//! Sources are searched in the catalog's order, and the first with a match
//! decides. Only sources the operator controls may supply an entry: the file
//! named by `MLXCEL_TUNING_PROFILE`, the user's own tuning directory, and the
//! catalog in the binary. A shared directory and a model repository may be
//! written by others, and an entry changes what the model computes, so one
//! found there is reported and never selected. Copying the file into the
//! tuning directory, or naming it, adopts it.
//!
//! [`catalog::select_profile`]: crate::autotune::catalog::select_profile

use std::fmt;
use std::path::Path;

use super::digest_cache::DigestCache;
use super::entry::{MAX_PRECISION_ENTRIES, PrecisionEntry, decode_precision_section};
use super::identity::{
    AdapterFiles, CheckpointFiles, ExecutionIdentity, IdentityError, WeightHashing, read_adapters,
};
use super::{PrecisionCandidate, PrecisionError};
use crate::autotune::catalog::{
    ModelSignature, ProfileFileRead, ProfileSource, collect_profile_files, source_rank,
};
use crate::autotune::profile_file::printable;

/// What a start is about to load.
#[derive(Debug, Clone, Copy)]
pub struct PrecisionLookup<'a> {
    pub model_dir: &'a Path,
    /// The adapters in load order.
    pub adapters: &'a [AdapterFiles],
    pub execution: &'a ExecutionIdentity,
    pub digests: &'a DigestCache,
    pub hashing: WeightHashing,
}

/// Why an entry, or a whole lookup, gave no selection.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RefusalReason {
    /// No visible profile has a precision section with an entry in it.
    NoEntry,
    /// `MLXCEL_TUNING_PROFILE=off`.
    Disabled,
    /// It was measured on other weights, metadata or adapters.
    DifferentCheckpoint(Vec<&'static str>),
    /// The section or the entry cannot be read.
    Unreadable(PrecisionError),
    /// The whole file cannot be read. It need not be about precision or this
    /// model, so it never names a refusal and is only a finding.
    UnreadableProfile(String),
    /// It is for this checkpoint, from a source that may not supply one.
    Untrusted(&'static str),
    /// It was measured on another device or under other settings. Lists the
    /// fields, and each differing setting by name.
    IncompatibleExecution(Vec<&'static str>),
    /// Only the build differs: measure again after an upgrade.
    Stale(Vec<&'static str>),
    /// Two entries of one source match and ask for different things.
    Ambiguous,
    /// This checkpoint or an adapter has no identity, so nothing can match.
    Unidentified(IdentityError),
}

impl RefusalReason {
    /// How close to a match this is. The closest one names the refusal.
    fn closeness(&self) -> u8 {
        match self {
            Self::Disabled | Self::NoEntry | Self::UnreadableProfile(_) => 0,
            Self::DifferentCheckpoint(_) => 1,
            Self::Unreadable(_) => 2,
            Self::Untrusted(_) => 3,
            Self::IncompatibleExecution(_) => 4,
            Self::Stale(_) => 5,
            Self::Unidentified(_) => 6,
            Self::Ambiguous => 7,
        }
    }
}

impl fmt::Display for RefusalReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::NoEntry => "no precision entry was found".to_string(),
            Self::Disabled => "tuning profiles are off".to_string(),
            Self::DifferentCheckpoint(fields) => {
                format!("measured on another checkpoint ({})", fields.join(", "))
            }
            Self::Unreadable(e) => e.to_string(),
            Self::UnreadableProfile(e) => format!("unreadable: {e}"),
            Self::Untrusted(why) => format!("not trusted: {why}"),
            Self::IncompatibleExecution(fields) => format!(
                "measured on another device or under other settings ({})",
                fields.join(", ")
            ),
            Self::Stale(fields) => format!(
                "stale: measured with another build ({}), tune again",
                fields.join(", ")
            ),
            Self::Ambiguous => "two matching entries ask for different things".to_string(),
            Self::Unidentified(e) => format!("the checkpoint cannot be identified: {e}"),
        };
        f.write_str(&printable(&text))
    }
}

/// An entry or file that was looked at and not used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecisionFinding {
    pub source: ProfileSource,
    pub reason: RefusalReason,
}

impl fmt::Display for PrecisionFinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: {}",
            printable(&self.source.to_string()),
            self.reason
        )
    }
}

/// The entry that applies.
#[derive(Debug, Clone, PartialEq)]
pub struct PrecisionSelection {
    pub candidate: PrecisionCandidate,
    pub source: ProfileSource,
    /// The evidence: budget, workloads, corpus fingerprint and quality.
    pub entry: PrecisionEntry,
    /// What else was looked at.
    pub findings: Vec<PrecisionFinding>,
}

/// Nothing applies. The caller keeps its unprofiled default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecisionRefusal {
    /// The reason closest to a match.
    pub reason: RefusalReason,
    /// Every entry and file that was looked at, in search order.
    pub findings: Vec<PrecisionFinding>,
}

impl fmt::Display for PrecisionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.reason.fmt(f)
    }
}

impl std::error::Error for PrecisionRefusal {}

/// The precision selection that applies to this start, or why none does.
///
/// Reads the same files as the ordinary profile lookup. The checkpoint is
/// touched only when an entry exists, and its weights only when everything
/// else about a trusted entry matches. With [`WeightHashing::HashMissing`] the
/// weights are read for any trusted entry that fits the metadata, so that a
/// later start finds the digests. Adapters are small and always hashed.
///
/// Call it once a start, when the KV storage and the load options are known
/// and before the first forward, and not in a process that loads only a part
/// of the model. A selection holds only while the adapters and their scales
/// stay as they were looked up: a server that lets a request change them
/// must drop it.
pub fn lookup_precision(
    lookup: &PrecisionLookup<'_>,
) -> Result<PrecisionSelection, PrecisionRefusal> {
    match collect_profile_files(Some(lookup.model_dir)) {
        Some(files) => lookup_in(files, lookup),
        None => Err(PrecisionRefusal {
            reason: RefusalReason::Disabled,
            findings: Vec::new(),
        }),
    }
}

/// Whether a visible profile holds an entry measured on the checkpoint in
/// `model_dir`, going by its metadata files. For a start that cannot follow
/// any selection, so that it can say what it leaves out. Reads no weights.
#[must_use]
pub fn has_entry_for(model_dir: &Path) -> bool {
    holds_entry_for(
        collect_profile_files(Some(model_dir)).unwrap_or_default(),
        model_dir,
    )
}

/// [`has_entry_for`] over files already read.
pub(super) fn holds_entry_for(files: Vec<ProfileFileRead>, model_dir: &Path) -> bool {
    let sections: Vec<serde_json::Value> = files
        .into_iter()
        .filter_map(|file| file.profiles.ok())
        .flatten()
        .filter_map(|profile| profile.precision)
        .collect();
    if sections.is_empty() {
        return false;
    }
    let Ok(checkpoint) = CheckpointFiles::scan(model_dir) else {
        return false;
    };
    sections
        .iter()
        .filter_map(|section| decode_precision_section(section).ok())
        .flatten()
        .flatten()
        .any(|entry| entry.identity.checkpoint.metadata_sha256 == checkpoint.metadata_sha256)
}

/// Why `file` may not supply an entry, if so.
fn distrust(file: &ProfileFileRead) -> Option<&'static str> {
    match file.source {
        // The operator typed the path.
        ProfileSource::Explicit(_) | ProfileSource::BuiltIn(_) => None,
        ProfileSource::UserCache(_) => file.writable_by,
        ProfileSource::SharedCatalog(_) => Some("it is in a shared catalog directory"),
        ProfileSource::ModelDir(_) => Some("it came with the model"),
    }
}

/// [`lookup_precision`] over files already read.
pub(super) fn lookup_in(
    files: Vec<ProfileFileRead>,
    lookup: &PrecisionLookup<'_>,
) -> Result<PrecisionSelection, PrecisionRefusal> {
    let mut findings: Vec<PrecisionFinding> = Vec::new();
    let mut found: Vec<(ProfileSource, Option<&'static str>, PrecisionEntry)> = Vec::new();
    let has_sections = files.iter().any(|f| match &f.profiles {
        Ok(profiles) => profiles.iter().any(|p| p.precision.is_some()),
        Err(_) => false,
    });
    let model = has_sections
        .then(|| ModelSignature::from_model_dir(lookup.model_dir))
        .flatten();
    for file in files {
        let distrusted = distrust(&file);
        let source = &file.source;
        let mut note = |reason| {
            findings.push(PrecisionFinding {
                source: source.clone(),
                reason,
            });
        };
        let profiles = match file.profiles {
            Ok(profiles) => profiles,
            Err(e) => {
                note(RefusalReason::UnreadableProfile(printable(&e)));
                continue;
            }
        };
        // A file may list many profiles, so the limit of one section is also
        // the limit of the file.
        let mut left = MAX_PRECISION_ENTRIES;
        for profile in &profiles {
            let Some(section) = &profile.precision else {
                continue;
            };
            if left == 0 {
                note(RefusalReason::Unreadable(PrecisionError::Invalid(format!(
                    "the file has more than {MAX_PRECISION_ENTRIES} entries; the rest is ignored"
                ))));
                break;
            }
            left -= 1;
            if model.as_ref().is_some_and(|m| !profile.matches_model(m)) {
                note(RefusalReason::DifferentCheckpoint(vec!["model"]));
                continue;
            }
            match decode_precision_section(section) {
                Ok(entries) => {
                    left = left.saturating_sub(entries.len().saturating_sub(1));
                    for entry in entries {
                        match entry {
                            Ok(entry) => found.push((source.clone(), distrusted, entry)),
                            Err(e) => note(RefusalReason::Unreadable(e)),
                        }
                    }
                }
                Err(e) => note(RefusalReason::Unreadable(e)),
            }
        }
    }
    if found.is_empty() {
        return Err(refusal(RefusalReason::NoEntry, findings));
    }
    let stop = |e: IdentityError, findings| Err(refusal(RefusalReason::Unidentified(e), findings));
    let checkpoint = match CheckpointFiles::scan(lookup.model_dir) {
        Ok(files) => files,
        Err(e) => return stop(e, findings),
    };
    // Both are derived at most once, and only when an entry gets that far.
    let mut weights = None;
    let mut adapters = None;
    let mut matches: Vec<(ProfileSource, PrecisionEntry)> = Vec::new();
    for (source, distrusted, entry) in found {
        // A match in an earlier source decides.
        if matches
            .first()
            .is_some_and(|(first, _)| source_rank(first) != source_rank(&source))
        {
            break;
        }
        let wanted = &entry.identity;
        let mut differs = Vec::new();
        if wanted.checkpoint.metadata_sha256 != checkpoint.metadata_sha256 {
            differs.push("metadata");
        }
        if wanted.checkpoint.weight_files != checkpoint.weight_files()
            || wanted.checkpoint.weight_bytes != checkpoint.weight_bytes()
        {
            differs.push("weight files");
        }
        let execution = wanted.execution.differences(lookup.execution);
        let build = wanted.execution.build.differences(&lookup.execution.build);
        let reason = if !differs.is_empty() {
            Some(RefusalReason::DifferentCheckpoint(differs))
        } else if let Some(why) = distrusted {
            Some(RefusalReason::Untrusted(why))
        } else {
            let same_adapters = wanted.adapters.len() == lookup.adapters.len();
            let fits = same_adapters && execution.is_empty() && build.is_empty();
            if fits && adapters.is_none() {
                let hashing = WeightHashing::HashMissing;
                match read_adapters(lookup.adapters, lookup.digests, hashing) {
                    Ok(read) => adapters = Some(read),
                    Err(e) => return stop(e, findings),
                }
            }
            let fits = fits && adapters.as_ref() == Some(&wanted.adapters);
            let read_weights = fits || lookup.hashing == WeightHashing::HashMissing;
            if read_weights && weights.is_none() {
                match checkpoint.identity(lookup.digests, lookup.hashing) {
                    Ok(identity) => weights = Some(identity),
                    Err(e) => return stop(e, findings),
                }
            }
            if read_weights && weights.as_ref() != Some(&wanted.checkpoint) {
                Some(RefusalReason::DifferentCheckpoint(vec!["weights"]))
            } else if !execution.is_empty() {
                Some(RefusalReason::IncompatibleExecution(execution))
            } else if !same_adapters {
                Some(RefusalReason::DifferentCheckpoint(vec!["adapters"]))
            } else if !build.is_empty() {
                Some(RefusalReason::Stale(build))
            } else {
                (!fits).then(|| RefusalReason::DifferentCheckpoint(vec!["adapters"]))
            }
        };
        match reason {
            Some(reason) => findings.push(PrecisionFinding { source, reason }),
            None => matches.push((source, entry)),
        }
    }
    let mut matches = matches.into_iter();
    let Some((source, entry)) = matches.next() else {
        return Err(refusal(RefusalReason::NoEntry, findings));
    };
    if let Some((other, _)) = matches.find(|(_, other)| other.candidate() != entry.candidate()) {
        findings.push(PrecisionFinding {
            source: other,
            reason: RefusalReason::Ambiguous,
        });
        return Err(refusal(RefusalReason::Ambiguous, findings));
    }
    match entry.candidate().cloned() {
        Some(candidate) => Ok(PrecisionSelection {
            candidate,
            source,
            entry,
            findings,
        }),
        None => Err(refusal(RefusalReason::NoEntry, findings)),
    }
}

/// A refusal named by `floor` or by a finding that came closer to a match.
fn refusal(floor: RefusalReason, findings: Vec<PrecisionFinding>) -> PrecisionRefusal {
    let mut reason = &floor;
    for finding in &findings {
        if finding.reason.closeness() > reason.closeness() {
            reason = &finding.reason;
        }
    }
    PrecisionRefusal {
        reason: reason.clone(),
        findings,
    }
}
