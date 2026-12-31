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

//! How much quality a search may give up, on which text, and what was
//! measured (#4590).

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{PrecisionError, invalid, serialize_measured};

/// The quality a candidate may give up against forced W4A16.
///
/// #4590 adds its coverage and decided-position tolerances here. It can do
/// that without a schema change, because no released build writes a report
/// before it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawBudget")]
pub struct QualityBudget {
    #[serde(serialize_with = "serialize_measured")]
    max_ppl_increase: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBudget {
    max_ppl_increase: f64,
}

impl TryFrom<RawBudget> for QualityBudget {
    type Error = PrecisionError;

    fn try_from(raw: RawBudget) -> Result<Self, Self::Error> {
        Self::new(raw.max_ppl_increase)
    }
}

impl QualityBudget {
    /// `max_ppl_increase` is a fraction: `0.02` allows perplexity to grow by
    /// 2%. Refuses anything outside `0.0..=1.0`, NaN included.
    pub fn new(max_ppl_increase: f64) -> Result<Self, PrecisionError> {
        if !(0.0..=1.0).contains(&max_ppl_increase) {
            return invalid(format!(
                "max_ppl_increase must be a fraction from 0 to 1, got {max_ppl_increase}"
            ));
        }
        Ok(Self {
            max_ppl_increase: max_ppl_increase.abs(),
        })
    }

    #[must_use]
    pub fn max_ppl_increase(&self) -> f64 {
        self.max_ppl_increase
    }

    /// Whether a measured relative perplexity increase fits. False for a
    /// non-finite increase.
    #[must_use]
    pub fn admits_ppl_increase(&self, increase: f64) -> bool {
        increase.is_finite() && increase <= self.max_ppl_increase
    }
}

/// The evaluation text's identity. It holds neither the text nor its path, so
/// a report or profile can be shared (#4588).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorpusFingerprint {
    /// Lowercase hex SHA-256 of the file's bytes.
    pub sha256: String,
    pub bytes: u64,
}

impl CorpusFingerprint {
    #[must_use]
    pub fn of(corpus: &[u8]) -> Self {
        let digest = Sha256::digest(corpus);
        Self {
            sha256: digest.iter().map(|b| format!("{b:02x}")).collect(),
            bytes: corpus.len() as u64,
        }
    }

    pub(super) fn validate(&self) -> Result<(), PrecisionError> {
        let hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
        if self.sha256.len() != 64 || !self.sha256.bytes().all(hex) || self.bytes == 0 {
            return invalid("corpus fingerprint needs a lowercase SHA-256 and a non-empty corpus");
        }
        Ok(())
    }
}

/// Which part of the corpus a measurement scored. Only [`Self::Tuning`] may
/// rank candidates (#4590, #4592).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationSplit {
    Tuning,
    HeldOut,
}

/// One teacher-forced quality measurement (#4590). Positions, margins and
/// flips are counted against the forced W4A16 trial on the same tokens.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualityMeasurement {
    pub split: EvaluationSplit,
    /// Tokens already in the KV cache before the first scored forward.
    pub context_tokens: u32,
    /// Tokens per scored forward: 1 for decode, the block for verification.
    pub forward_tokens: u32,
    pub scored_tokens: u64,
    /// Sum of the negative log likelihood, in nats, over finite positions.
    #[serde(serialize_with = "serialize_measured")]
    pub nll_sum: f64,
    /// Non-finite losses and logits. Any at all rejects the candidate.
    pub non_finite: u64,
    /// Top-two logit gap from which the reference counts as decided.
    #[serde(serialize_with = "serialize_measured")]
    pub decided_margin: f64,
    pub decided_positions: u64,
    /// Decided positions whose top token changed.
    pub decided_flips: u64,
    /// Largest reference margin among the flips; 0 without any.
    #[serde(serialize_with = "serialize_measured")]
    pub max_flip_margin: f64,
    #[serde(serialize_with = "serialize_measured")]
    pub logit_error_p99: f64,
    #[serde(serialize_with = "serialize_measured")]
    pub logit_error_max: f64,
}

impl QualityMeasurement {
    /// Relative perplexity increase over `reference`, as a fraction.
    ///
    /// `None` when the two did not score the same tokens in the same shape,
    /// or when either has nothing scored or a non-finite value.
    #[must_use]
    pub fn ppl_increase_over(&self, reference: &Self) -> Option<f64> {
        let paired = self.split == reference.split
            && self.context_tokens == reference.context_tokens
            && self.forward_tokens == reference.forward_tokens
            && self.scored_tokens == reference.scored_tokens;
        if !paired || self.scored_tokens == 0 || self.non_finite > 0 || reference.non_finite > 0 {
            return None;
        }
        let delta = (self.nll_sum - reference.nll_sum) / self.scored_tokens as f64;
        Some(delta.exp_m1()).filter(|v| v.is_finite())
    }

    pub(super) fn validate(&self) -> Result<(), PrecisionError> {
        let magnitudes = [
            self.nll_sum,
            self.decided_margin,
            self.max_flip_margin,
            self.logit_error_p99,
            self.logit_error_max,
        ];
        if magnitudes.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return invalid("quality values must be finite and not negative");
        }
        if self.forward_tokens == 0
            || self.scored_tokens == 0
            || self.decided_positions > self.scored_tokens
            || self.decided_flips > self.decided_positions
        {
            return invalid("quality token counts contradict each other");
        }
        Ok(())
    }
}
