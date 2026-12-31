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
use crate::fp4_policy::{Fp4Format, Fp4Mode, Fp4Operation};

/// Most row ranges of one operation, and most protected ranges, one candidate may hold. It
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

/// Row counts at which each operation may run as W4A4. An operation with no
/// range stays on W4A16. Kernels of different operations pay off from
/// different row counts (#4591), so one list for all of them is not enough.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RowRules {
    pub dense: Vec<RowRange>,
    pub gated_mlp: Vec<RowRange>,
    pub routed_moe: Vec<RowRange>,
}

impl RowRules {
    /// The same ranges for every operation.
    #[must_use]
    pub fn uniform(rows: Vec<RowRange>) -> Self {
        Self {
            dense: rows.clone(),
            gated_mlp: rows.clone(),
            routed_moe: rows,
        }
    }

    /// Every operation at every row count.
    #[must_use]
    pub fn all() -> Self {
        Self::uniform(vec![RowRange::ALL])
    }

    /// The ranges of `operation`.
    #[must_use]
    pub fn ranges(&self, operation: Fp4Operation) -> &[RowRange] {
        match operation {
            Fp4Operation::Dense => &self.dense,
            Fp4Operation::GatedMlp => &self.gated_mlp,
            Fp4Operation::RoutedMoe => &self.routed_moe,
        }
    }

    fn is_empty(&self) -> bool {
        self.dense.is_empty() && self.gated_mlp.is_empty() && self.routed_moe.is_empty()
    }

    /// Check every list, then sort it and join what touches.
    fn normalize(mut self) -> Result<Self, PrecisionError> {
        for ranges in [&mut self.dense, &mut self.gated_mlp, &mut self.routed_moe] {
            if ranges.len() > MAX_CANDIDATE_RANGES {
                return invalid(format!("more than {MAX_CANDIDATE_RANGES} row ranges"));
            }
            for r in ranges.iter_mut() {
                if r.min == 0 || r.max.is_some_and(|max| max < r.min) {
                    return invalid(format!("row range {r} is empty or starts at zero"));
                }
                r.max = r.max.filter(|max| *max != u32::MAX);
            }
            ranges.sort_by_key(|r| r.min);
            ranges.dedup_by(|next, kept| match kept.max {
                None => true,
                Some(max) if next.min <= max.saturating_add(1) => {
                    kept.max = next.max.map(|n| n.max(max));
                    true
                }
                Some(_) => false,
            });
        }
        Ok(self)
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

/// Where in the model a projection sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerPosition {
    /// A zero-based decoder layer.
    Decoder(u32),
    /// Known to be outside the decoder layers, such as the output head.
    /// Protected ranges name decoder layers, so they do not cover it.
    Outside,
    /// The caller could not tell. Protected as soon as anything is.
    Unknown,
}

/// The facts one projection launch gives [`PrecisionCandidate::requested_mode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrecisionQuery {
    /// The projection's packed weight format.
    pub format: Fp4Format,
    pub operation: Fp4Operation,
    pub phase: InferencePhase,
    /// See [`RowRange`]. Zero means unknown.
    pub rows: u32,
    pub layer: LayerPosition,
    /// `None` for a projection outside every group, and for one launch that
    /// fuses several groups.
    pub projection: Option<ProjectionGroup>,
}

/// One precision assignment to try, store or run.
///
/// Every value of this type is valid: [`Self::new`] and deserialization check
/// and normalize, and the fields are private. Candidates that differ only in
/// how their ranges are split, ordered or overlapped compare equal and
/// serialize to the same text.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "RawCandidate")]
pub struct PrecisionCandidate {
    format: Fp4Format,
    phases: PhaseModes,
    w4a4_rows: RowRules,
    protected: Vec<ProtectedRange>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCandidate {
    format: Fp4Format,
    phases: PhaseModes,
    w4a4_rows: RowRules,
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
    /// switches of the process, and empty or inverted ranges. A candidate that
    /// leaves nothing to run as W4A4 becomes the [`Self::w4a16`] control.
    pub fn new(
        format: Fp4Format,
        phases: PhaseModes,
        w4a4_rows: RowRules,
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
        if protected.len() > MAX_CANDIDATE_RANGES {
            return invalid(format!("more than {MAX_CANDIDATE_RANGES} protected ranges"));
        }
        for p in &protected {
            if p.layers.last < p.layers.first {
                return invalid(format!("protected range {p} is empty"));
            }
        }
        let w4a4_rows = w4a4_rows.normalize()?;
        if phases == PhaseModes::uniform(Fp4Mode::W4a16) || w4a4_rows.is_empty() {
            return Ok(Self::w4a16(format));
        }
        protected.sort();
        protected.dedup_by(|next, kept| {
            let joins = next.projection == kept.projection
                && next.layers.first <= kept.layers.last.saturating_add(1);
            if joins {
                kept.layers.last = kept.layers.last.max(next.layers.last);
            }
            joins
        });
        let protected = without_covered_groups(protected);
        // Cutting ranges can split them; what is written must also be readable.
        if protected.len() > MAX_CANDIDATE_RANGES {
            return invalid(format!("more than {MAX_CANDIDATE_RANGES} protected ranges"));
        }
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
            w4a4_rows: RowRules::all(),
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

    /// Row counts at which W4A4 may run: sorted and disjoint, and not empty
    /// for at least one operation.
    #[must_use]
    pub fn w4a4_rows(&self) -> &RowRules {
        &self.w4a4_rows
    }

    /// Sorted; ranges of one projection group are disjoint.
    #[must_use]
    pub fn protected(&self) -> &[ProtectedRange] {
        &self.protected
    }

    /// Whether the candidate keeps this projection on W4A16 in every phase.
    ///
    /// An unknown position counts as protected as soon as the candidate
    /// protects anything, and a query without a projection group as soon as
    /// any group of that layer is protected.
    #[must_use]
    pub fn protects(&self, layer: LayerPosition, projection: Option<ProjectionGroup>) -> bool {
        self.protected.iter().any(|p| {
            let layer = match layer {
                LayerPosition::Decoder(l) => (p.layers.first..=p.layers.last).contains(&l),
                LayerPosition::Outside => false,
                LayerPosition::Unknown => true,
            };
            layer && (p.projection.is_none() || projection.is_none() || p.projection == projection)
        })
    }

    /// The mode this candidate asks for, never [`Fp4Mode::Auto`]. Pure and
    /// allocation free, so it can run on every forward.
    ///
    /// The answer is a request. The caller still resolves it against the
    /// checkpoint and the live kernels with
    /// [`crate::fp4_policy::resolve_fp4_plan`]. W4A16 is the answer for an
    /// unknown phase, zero rows, a row count outside the operation's
    /// [`Self::w4a4_rows`], another weight format and a protected projection.
    #[must_use]
    pub fn requested_mode(&self, query: &PrecisionQuery) -> Fp4Mode {
        let w4a4 = query.format == self.format
            && self.phases.mode(query.phase) == Fp4Mode::W4a4
            && self
                .w4a4_rows
                .ranges(query.operation)
                .iter()
                .any(|r| r.contains(query.rows))
            && !self.protects(query.layer, query.projection);
        if w4a4 { Fp4Mode::W4a4 } else { Fp4Mode::W4a16 }
    }
}

/// Drop from each group's ranges the layers that are protected as a whole.
/// `sorted` holds the whole-layer ranges first, both kinds joined.
fn without_covered_groups(sorted: Vec<ProtectedRange>) -> Vec<ProtectedRange> {
    let whole_count = sorted.partition_point(|p| p.projection.is_none());
    let (whole, groups) = sorted.split_at(whole_count);
    let mut out = whole.to_vec();
    for group in groups {
        let last = group.layers.last;
        // The next layer to cover; `None` once past `last`.
        let mut next = Some(group.layers.first);
        for w in whole {
            let Some(first) = next else { break };
            if w.layers.last < first || w.layers.first > last {
                continue;
            }
            if w.layers.first > first {
                out.push(ProtectedRange {
                    layers: LayerRange {
                        first,
                        last: w.layers.first - 1,
                    },
                    ..*group
                });
            }
            next = w.layers.last.checked_add(1).filter(|n| *n <= last);
        }
        if let Some(first) = next {
            out.push(ProtectedRange {
                layers: LayerRange { first, last },
                ..*group
            });
        }
    }
    out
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
        let rows = &self.w4a4_rows;
        if *rows != RowRules::all() {
            let text = |ranges: &[RowRange]| match ranges {
                [] => "none".to_string(),
                _ => ranges
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", "),
            };
            if rows.dense == rows.gated_mlp && rows.dense == rows.routed_moe {
                write!(f, "; rows {}", text(&rows.dense))?;
            } else {
                for operation in [
                    Fp4Operation::Dense,
                    Fp4Operation::GatedMlp,
                    Fp4Operation::RoutedMoe,
                ] {
                    let ranges = text(rows.ranges(operation));
                    write!(f, "; {} rows {ranges}", operation.as_str())?;
                }
            }
        }
        if !self.protected.is_empty() {
            let kept: Vec<String> = self.protected.iter().map(ToString::to_string).collect();
            write!(f, "; w4a16 on {}", kept.join(", "))?;
        }
        Ok(())
    }
}
