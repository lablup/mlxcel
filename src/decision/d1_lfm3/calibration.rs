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

//! Temperature scaling of a d1 checkpoint's option scores.
//!
//! Ported from mlx-vlm's `d1_lfm3_vl/calibration.py`. `calibration.json`
//! beside the weights holds a global `default` and per-bucket `temperatures`.
//! An option score is divided by its bucket's temperature before the softmax.
//! The `tables` in the same file serve the typed answers, which are out of
//! scope here, so they are ignored. A missing file means temperature 1.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use super::super::{Question, QuestionKind};

/// The bucket a question's temperature is keyed by.
///
/// `bool` is `noul` (the reference's name for the type), a score is
/// `score:<levels>`, and a choice is `small` up to 3 options, `mid` up to 8,
/// `large` up to 26 and `inventory` above.
pub(crate) fn bucket(kind: QuestionKind, count: usize) -> String {
    match kind {
        QuestionKind::Bool => "noul".to_string(),
        QuestionKind::Score => format!("score:{count}"),
        QuestionKind::Choice => match count {
            0..=3 => "choice:small".to_string(),
            4..=8 => "choice:mid".to_string(),
            9..=26 => "choice:large".to_string(),
            _ => "choice:inventory".to_string(),
        },
        _ => format!("{}:{count}", kind.as_str()),
    }
}

fn question_bucket(question: &Question) -> String {
    let count = match question.kind {
        QuestionKind::Choice => question.labels().len(),
        QuestionKind::Score => question.levels().len(),
        QuestionKind::Bool => 2,
        _ => 0,
    };
    bucket(question.kind, count)
}

#[derive(Debug, Deserialize)]
struct RawCalibration {
    #[serde(default)]
    temperatures: HashMap<String, f64>,
    #[serde(default = "unit_temperature")]
    default: f64,
}

fn unit_temperature() -> f64 {
    1.0
}

/// The temperatures of one checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Calibration {
    temperatures: HashMap<String, f64>,
    default: f64,
}

impl Default for Calibration {
    fn default() -> Self {
        Self::unit()
    }
}

impl Calibration {
    /// Temperature 1: scores pass through.
    pub(crate) fn unit() -> Self {
        Self {
            temperatures: HashMap::new(),
            default: 1.0,
        }
    }

    /// A calibration from explicit values, for tests.
    #[cfg(test)]
    pub(crate) fn new(temperatures: &[(&str, f64)], default: f64) -> Self {
        Self {
            temperatures: temperatures
                .iter()
                .map(|(bucket, value)| ((*bucket).to_string(), *value))
                .collect(),
            default,
        }
    }

    /// Read `calibration.json` from the checkpoint directory. A missing file
    /// is temperature 1; a malformed one fails with the file and the error.
    pub(crate) fn load(model_dir: &Path) -> Result<Self, String> {
        let path = model_dir.join("calibration.json");
        let raw = match std::fs::read_to_string(&path) {
            Ok(raw) => raw,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Self::unit()),
            Err(error) => {
                return Err(format!("failed to read {}: {error}", path.display()));
            }
        };
        let parsed: RawCalibration = serde_json::from_str(&raw)
            .map_err(|error| format!("failed to parse {}: {error}", path.display()))?;
        if !parsed.default.is_finite() || parsed.default <= 0.0 {
            return Err(format!(
                "{}: `default` must be a positive number, got {}",
                path.display(),
                parsed.default
            ));
        }
        if let Some((bucket, value)) = parsed
            .temperatures
            .iter()
            .find(|(_, value)| !value.is_finite() || **value <= 0.0)
        {
            return Err(format!(
                "{}: temperature `{bucket}` must be a positive number, got {value}",
                path.display()
            ));
        }
        Ok(Self {
            temperatures: parsed.temperatures,
            default: parsed.default,
        })
    }

    /// The temperature that applies to `question`: its bucket's, else the
    /// file's default, else 1.
    pub(crate) fn temperature(&self, question: &Question) -> f64 {
        self.temperatures
            .get(&question_bucket(question))
            .copied()
            .unwrap_or(self.default)
    }

    /// `scores` divided by the question's temperature.
    pub(crate) fn apply(&self, question: &Question, scores: &[f64]) -> Vec<f64> {
        let temperature = self.temperature(question);
        if temperature == 1.0 {
            return scores.to_vec();
        }
        scores.iter().map(|score| score / temperature).collect()
    }
}

#[cfg(test)]
#[path = "calibration_tests.rs"]
mod tests;
