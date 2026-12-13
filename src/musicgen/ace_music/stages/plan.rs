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

//! The plan the language model writes first: YAML fields between `<think>` and
//! `</think>`.
//!
//! Derived from `extract_cot`, `parse_cot_metadata`, `replace_cot_field` and
//! `inferred_duration_seconds` in ACE-Music's `acemusic/lm/contract.py` and
//! `given_plan_prefix` in `acemusic/lm/stages.py` (Apache License 2.0). Unlike
//! there, fields are read as text. See `NOTICE`.

use crate::musicgen::python_text::strip;
use crate::musicgen::yaml_fields::{self, Scalar};

const OPEN: &str = "<think>";
pub(super) const CLOSE: &str = "</think>";

/// The plan's fields in the order the model writes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum PlanField {
    Bpm,
    Caption,
    Duration,
    KeyScale,
    Language,
    TimeSignature,
}

impl PlanField {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Bpm => "bpm",
            Self::Caption => "caption",
            Self::Duration => "duration",
            Self::KeyScale => "keyscale",
            Self::Language => "language",
            Self::TimeSignature => "timesignature",
        }
    }

    fn named(name: &str) -> Option<Self> {
        [
            Self::Bpm,
            Self::Caption,
            Self::Duration,
            Self::KeyScale,
            Self::Language,
            Self::TimeSignature,
        ]
        .into_iter()
        .find(|field| field.name() == name)
    }
}

/// A value the plan must hold, in the order of [`PlanField`].
pub(super) type Given = (PlanField, String);

/// How a plan starts when its first field is given.
pub(super) fn opening(bpm: &str) -> String {
    format!("{OPEN}\nbpm: {bpm}\n")
}

/// Whether `text` holds a marker, which would end a plan early or be removed
/// from it.
pub(super) fn holds_marker(text: &str) -> bool {
    text.contains(OPEN) || text.contains(CLOSE)
}

/// The plan through its closing marker; `None` while it is open.
pub(super) fn closed(text: &str) -> Option<&str> {
    text.find(CLOSE).map(|at| &text[..at + CLOSE.len()])
}

/// The plan cut where it first departs from the given values, with that value
/// written as given, for the model to go on from. `None` when every given
/// field reads as given.
pub(super) fn given_prefix(plan: &str, given: &[Given]) -> Option<String> {
    let mut fields: Vec<(usize, PlanField, &str)> = Vec::new();
    let mut start = 0;
    for line in plan.split('\n') {
        if let Some((name, value)) = line.split_once(':')
            && let Some(field) = PlanField::named(name)
        {
            fields.push((start, field, strip(value)));
        }
        start += line.len() + 1;
    }
    for (field, value) in given {
        let written = fields.iter().find(|(_, written, _)| written == field);
        let cut = match written {
            Some((_, _, written)) if written == value => continue,
            Some((at, _, _)) => *at,
            // A missing field goes before the first one that follows it.
            None => fields
                .iter()
                .filter(|(_, later, _)| later > field)
                .map(|(at, _, _)| *at)
                .min()
                .or_else(|| plan.find(CLOSE))
                .unwrap_or(plan.len()),
        };
        return Some(format!("{}{}: {value}\n", &plan[..cut], field.name()));
    }
    None
}

/// What the plan says about the song, as text.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlanMetadata {
    pub bpm: Option<String>,
    pub caption: Option<String>,
    pub duration: Option<String>,
    pub key_scale: Option<String>,
    pub language: Option<String>,
    pub time_signature: Option<String>,
}

/// A closed plan that parsed.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Plan {
    /// From `<think>` through `</think>`.
    pub text: String,
    pub metadata: PlanMetadata,
    pub duration_seconds: f64,
}

impl Plan {
    /// Read a plan that [`closed`] returned.
    ///
    /// # Errors
    ///
    /// When it is not a YAML mapping, or its duration is missing or not a
    /// finite number.
    pub(super) fn parse(text: &str) -> Result<Self, String> {
        let body = text.replace(OPEN, "").replace(CLOSE, "");
        let fields = yaml_fields::parse(strip(&body))?;
        // As in a YAML loader, the last of several equal keys holds.
        let value = |field: PlanField| -> Option<&Scalar> {
            fields
                .iter()
                .rev()
                .find(|written| written.key == field.name())?
                .value
                .as_ref()
                .filter(|value| !value.is_null() && !matches!(value.text.as_str(), "" | "N/A"))
        };
        let written = |field| value(field).map(|value| value.text.clone());
        let duration_seconds = value(PlanField::Duration)
            .and_then(Scalar::number)
            .ok_or("the plan has no duration that is a finite number")?;
        Ok(Self {
            text: text.to_string(),
            metadata: PlanMetadata {
                bpm: written(PlanField::Bpm),
                caption: value(PlanField::Caption).and_then(|value| usable_caption(&value.text)),
                duration: written(PlanField::Duration),
                key_scale: written(PlanField::KeyScale),
                language: written(PlanField::Language),
                time_signature: written(PlanField::TimeSignature),
            },
            duration_seconds,
        })
    }
}

fn usable_caption(text: &str) -> Option<String> {
    let caption = strip(text);
    let absent = ["", "n/a", "none", "null"];
    (!absent.contains(&caption.to_lowercase().as_str())).then(|| caption.to_string())
}

/// The plan with another duration value and nothing else changed.
///
/// # Errors
///
/// When the text between the markers is not a YAML mapping with exactly one
/// duration.
pub(super) fn replace_duration(plan: &str, duration: &str) -> Result<String, String> {
    let start = plan.find(OPEN).ok_or("the plan has no <think>")? + OPEN.len();
    let length = plan[start..].find(CLOSE).ok_or("the plan is not closed")?;
    let fields = yaml_fields::parse(&plan[start..start + length])?;
    let mut durations = fields
        .iter()
        .filter(|field| field.key == PlanField::Duration.name());
    let (Some(field), None) = (durations.next(), durations.next()) else {
        return Err("the plan does not hold exactly one duration".to_string());
    };
    Ok(format!(
        "{}{duration}{}",
        &plan[..start + field.span.start],
        &plan[start + field.span.end..]
    ))
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
