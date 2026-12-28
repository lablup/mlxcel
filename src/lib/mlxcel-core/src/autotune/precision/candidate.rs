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

//! What a precision candidate is: which forwards, rows and projections of an
//! FP4 checkpoint ask for W4A4 activations.

use std::fmt;

use serde::{Deserialize, Serialize};

use super::{PrecisionError, invalid};
use crate::fp4_policy::{Fp4Format, Fp4Mode};

/// Most row ranges, and most protected ranges, one candidate may hold. It
/// bounds the per-forward lookup for a candidate read from a file.
pub const MAX_CANDIDATE_RANGES: usize = 1024;

/// The part of generation a forward belongs to (#4589).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InferencePhase {
    /// The whole prompt in one forward.
    Prefill,
    /// One of several forwards that together consume a prompt.
    ChunkedPrefill,
    /// One new token for every row.
    Decode,
    /// The target model scoring drafted tokens.
    SpeculativeVerify,
    /// One forward whose rows belong to more than one phase.
    MixedBatch,
    /// The caller could not tell. Always W4A16.
    Unknown,
}

impl InferencePhase {
    /// Every phase, in serialization order.
    pub const ALL: [Self; 6] = [
        Self::Prefill,
        Self::ChunkedPrefill,
        Self::Decode,
        Self::SpeculativeVerify,
        Self::MixedBatch,
        Self::Unknown,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::ChunkedPrefill => "chunked_prefill",
            Self::Decode => "decode",
            Self::SpeculativeVerify => "speculative_verify",
            Self::MixedBatch => "mixed_batch",
            Self::Unknown => "unknown",
        }
    }
}

/// The mode a candidate asks for in each phase. There is no entry for
/// [`InferencePhase::Unknown`], so no candidate can ask for W4A4 there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseModes {
    pub prefill: Fp4Mode,
    pub chunked_prefill: Fp4Mode,
    pub decode: Fp4Mode,
    pub speculative_verify: Fp4Mode,
    pub mixed_batch: Fp4Mode,
}

impl PhaseModes {
    /// `mode` in every known phase.
    #[must_use]
    pub const fn uniform(mode: Fp4Mode) -> Self {
        Self {
            prefill: mode,
            chunked_prefill: mode,
            decode: mode,
            speculative_verify: mode,
            mixed_batch: mode,
        }
    }

    /// W4A4 for whole and chunked prefill, W4A16 for everything else.
    #[must_use]
    pub const fn prefill_only() -> Self {
        Self {
            prefill: Fp4Mode::W4a4,
            chunked_prefill: Fp4Mode::W4a4,
            ..Self::uniform(Fp4Mode::W4a16)
        }
    }

    /// The mode for `phase`; W4A16 when the phase is unknown.
    #[must_use]
    pub const fn mode(&self, phase: InferencePhase) -> Fp4Mode {
        match phase {
            InferencePhase::Prefill => self.prefill,
            InferencePhase::ChunkedPrefill => self.chunked_prefill,
            InferencePhase::Decode => self.decode,
            InferencePhase::SpeculativeVerify => self.speculative_verify,
            InferencePhase::MixedBatch => self.mixed_batch,
            InferencePhase::Unknown => Fp4Mode::W4a16,
        }
    }
}

/// An inclusive range of row counts (#4589, #4592). Rows are the activation
/// rows entering a projection in one launch, batch times tokens, counted
/// before any expert routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RowRange {
    pub min: u32,
    /// `null` for no upper bound. The field is required: leaving it out must
    /// not widen where W4A4 applies.
    #[serde(deserialize_with = "Option::deserialize")]
    pub max: Option<u32>,
}

impl RowRange {
    /// Every row count.
    pub const ALL: Self = Self { min: 1, max: None };

    #[must_use]
    pub fn contains(&self, rows: u32) -> bool {
        rows >= self.min && self.max.is_none_or(|max| rows <= max)
    }
}

/// An inclusive range of zero-based decoder layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerRange {
    pub first: u32,
    pub last: u32,
}

/// Projections a candidate can protect separately (#4589, #4592).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ProjectionGroup {
    Attention,
    Gate,
    Up,
    Down,
}

impl ProjectionGroup {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Attention => "attention",
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
        }
    }
}

/// Layers whose projections stay on W4A16 in every phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtectedRange {
    /// The one protected group, or every projection of the layers when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection: Option<ProjectionGroup>,
    pub layers: LayerRange,
}

/// The facts one projection launch gives [`PrecisionCandidate::requested_mode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrecisionQuery {
    /// The projection's packed weight format.
    pub format: Fp4Format,
    pub phase: InferencePhase,
    /// See [`RowRange`]. Zero means unknown.
    pub rows: u32,
    /// `None` when the projection has no decoder layer or it is unknown.
    pub layer: Option<u32>,
    /// `None` for a projection outside every group, and for one launch that
    /// fuses several groups.
    pub projection: Option<ProjectionGroup>,
}

/// One precision assignment to try, store or run.
///
/// Every value of this type is valid: [`Self::new`] and deserialization check
/// and normalize, and the fields are private. Two candidates that ask for the
/// same thing through differently split or ordered ranges compare equal and
/// serialize to the same text.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "RawCandidate")]
pub struct PrecisionCandidate {
    format: Fp4Format,
    phases: PhaseModes,
    w4a4_rows: Vec<RowRange>,
    protected: Vec<ProtectedRange>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCandidate {
    format: Fp4Format,
    phases: PhaseModes,
    w4a4_rows: Vec<RowRange>,
    protected: Vec<ProtectedRange>,
}

impl TryFrom<RawCandidate> for PrecisionCandidate {
    type Error = PrecisionError;

    fn try_from(raw: RawCandidate) -> Result<Self, Self::Error> {
        Self::new(raw.format, raw.phases, raw.w4a4_rows, raw.protected)
    }
}

impl PrecisionCandidate {
    /// W4A4 in the phases that ask for it, at row counts inside `w4a4_rows`,
    /// except on `protected` projections.
    ///
    /// Refuses [`Fp4Mode::Auto`], because what it means depends on legacy
    /// switches of the process, and empty or inverted ranges.
    pub fn new(
        format: Fp4Format,
        phases: PhaseModes,
        mut w4a4_rows: Vec<RowRange>,
        mut protected: Vec<ProtectedRange>,
    ) -> Result<Self, PrecisionError> {
        for phase in InferencePhase::ALL {
            if phases.mode(phase) == Fp4Mode::Auto {
                return invalid(format!(
                    "phase {} must name w4a4 or w4a16, not auto",
                    phase.as_str()
                ));
            }
        }
        if w4a4_rows.is_empty() {
            return invalid("w4a4_rows must hold at least one range");
        }
        if w4a4_rows.len() > MAX_CANDIDATE_RANGES || protected.len() > MAX_CANDIDATE_RANGES {
            return invalid(format!("more than {MAX_CANDIDATE_RANGES} ranges"));
        }
        for r in &w4a4_rows {
            if r.min == 0 || r.max.is_some_and(|max| max < r.min) {
                return invalid(format!("row range {r} is empty or starts at zero"));
            }
        }
        for p in &protected {
            if p.layers.last < p.layers.first {
                return invalid(format!("protected range {p} is empty"));
            }
        }
        if phases == PhaseModes::uniform(Fp4Mode::W4a16) {
            return Ok(Self::w4a16(format));
        }
        w4a4_rows.sort_by_key(|r| r.min);
        w4a4_rows.dedup_by(|next, kept| match kept.max {
            None => true,
            Some(max) if next.min <= max.saturating_add(1) => {
                kept.max = next.max.map(|n| n.max(max));
                true
            }
            Some(_) => false,
        });
        protected.sort();
        protected.dedup_by(|next, kept| {
            let joins = next.projection == kept.projection
                && next.layers.first <= kept.layers.last.saturating_add(1);
            if joins {
                kept.layers.last = kept.layers.last.max(next.layers.last);
            }
            joins
        });
        Ok(Self {
            format,
            phases,
            w4a4_rows,
            protected,
        })
    }

    /// The control: W4A16 everywhere.
    #[must_use]
    pub fn w4a16(format: Fp4Format) -> Self {
        Self {
            format,
            phases: PhaseModes::uniform(Fp4Mode::W4a16),
            w4a4_rows: vec![RowRange::ALL],
            protected: Vec::new(),
        }
    }

    /// Whether this is the [`Self::w4a16`] control.
    #[must_use]
    pub fn is_w4a16(&self) -> bool {
        self.phases == PhaseModes::uniform(Fp4Mode::W4a16)
    }

    #[must_use]
    pub fn format(&self) -> Fp4Format {
        self.format
    }

    #[must_use]
    pub fn phases(&self) -> &PhaseModes {
        &self.phases
    }

    /// Row counts at which W4A4 may run: sorted, disjoint and never empty.
    #[must_use]
    pub fn w4a4_rows(&self) -> &[RowRange] {
        &self.w4a4_rows
    }

    /// Sorted; ranges of one projection group are disjoint.
    #[must_use]
    pub fn protected(&self) -> &[ProtectedRange] {
        &self.protected
    }

    /// Whether the candidate keeps this projection on W4A16 in every phase.
    ///
    /// An unidentified layer counts as protected as soon as the candidate
    /// protects anything, and a query without a projection group as soon as
    /// any group of that layer is protected.
    #[must_use]
    pub fn protects(&self, layer: Option<u32>, projection: Option<ProjectionGroup>) -> bool {
        self.protected.iter().any(|p| {
            layer.is_none_or(|l| (p.layers.first..=p.layers.last).contains(&l))
                && (p.projection.is_none() || projection.is_none() || p.projection == projection)
        })
    }

    /// The mode this candidate asks for, never [`Fp4Mode::Auto`]. Pure and
    /// allocation free, so it can run on every forward.
    ///
    /// The answer is a request. The caller still resolves it against the
    /// checkpoint and the live kernels with
    /// [`crate::fp4_policy::resolve_fp4_plan`]. W4A16 is the answer for an
    /// unknown phase, zero rows, a row count outside
    /// [`Self::w4a4_rows`], another weight format and a protected projection.
    #[must_use]
    pub fn requested_mode(&self, query: &PrecisionQuery) -> Fp4Mode {
        let w4a4 = query.format == self.format
            && self.phases.mode(query.phase) == Fp4Mode::W4a4
            && self.w4a4_rows.iter().any(|r| r.contains(query.rows))
            && !self.protects(query.layer, query.projection);
        if w4a4 { Fp4Mode::W4a4 } else { Fp4Mode::W4a16 }
    }
}

impl fmt::Display for RowRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.max {
            Some(max) => write!(f, "{}-{max}", self.min),
            None => write!(f, "{}+", self.min),
        }
    }
}

impl fmt::Display for ProtectedRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "layers {}-{}", self.layers.first, self.layers.last)?;
        match self.projection {
            Some(p) => write!(f, " {}", p.as_str()),
            None => Ok(()),
        }
    }
}

/// One line that names everything the candidate decides, so equal text means
/// equal candidates.
impl fmt::Display for PrecisionCandidate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.format.as_str())?;
        if self.is_w4a16() {
            return write!(f, " w4a16");
        }
        let w4a4: Vec<&str> = InferencePhase::ALL
            .into_iter()
            .filter(|p| self.phases.mode(*p) == Fp4Mode::W4a4)
            .map(InferencePhase::as_str)
            .collect();
        write!(f, " w4a4 in {}", w4a4.join(", "))?;
        if self.w4a4_rows != [RowRange::ALL] {
            let rows: Vec<String> = self.w4a4_rows.iter().map(ToString::to_string).collect();
            write!(f, "; rows {}", rows.join(", "))?;
        }
        if !self.protected.is_empty() {
            let kept: Vec<String> = self.protected.iter().map(ToString::to_string).collect();
            write!(f, "; w4a16 on {}", kept.join(", "))?;
        }
        Ok(())
    }
}
