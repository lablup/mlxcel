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

//! A tied output head that scores only part of the vocabulary.
//!
//! [`VocabSubsetHead`] keeps the rows of an embedding table that a decoding
//! phase may emit and multiplies by those alone, instead of scoring the whole
//! table and masking. One contiguous range shares the table's memory; several
//! ranges are gathered into a copy once, when the head is built.
//!
//! Scores are indexed by position in the subset. [`VocabSubsetHead::token`] and
//! [`VocabSubsetHead::index_of`] translate at the two ends, so penalties and
//! truncation run on the subset too.
//!
//! Used by: ACE-Music song stages, `drafter::dflash::restricted`

use std::ops::Range;

use crate::layers::{Embedding, UnifiedEmbedding};
use crate::{MlxArray, UniquePtr, ffi};

/// The output head over some rows of a tied embedding table.
pub struct VocabSubsetHead {
    rows: UnifiedEmbedding,
    /// Token ranges in ascending order, each with the subset index it starts at.
    ranges: Vec<(Range<i32>, usize)>,
    len: usize,
}

impl VocabSubsetHead {
    /// Keep the rows `ranges` of `table`.
    ///
    /// Works on a dense table and on every packed mode whose weight, scales and
    /// biases are stored per row, rotated tables included.
    ///
    /// # Errors
    ///
    /// When a range is empty, out of order, overlapping or outside the table,
    /// when the table has an active runtime LoRA (its terms are not stored per
    /// row), or when a packed plane does not have one row per token.
    pub fn new(table: &UnifiedEmbedding, ranges: &[Range<i32>]) -> Result<Self, String> {
        if table.has_active_runtime_lora() {
            return Err(
                "a vocabulary subset head does not support a table with a runtime LoRA".to_string(),
            );
        }
        let rows = ffi::array_shape(table.weight())
            .first()
            .copied()
            .unwrap_or(0);
        let mut indexed = Vec::with_capacity(ranges.len());
        let (mut len, mut end) = (0usize, 0);
        for range in ranges {
            if range.is_empty() || range.start < end || range.end > rows {
                return Err(format!(
                    "token ranges {ranges:?} are not ascending, disjoint ranges within a table of \
                     {rows} rows"
                ));
            }
            indexed.push((range.clone(), len));
            len += range.len();
            end = range.end;
        }
        if ranges.is_empty() {
            return Err("a vocabulary subset head needs at least one token".to_string());
        }
        let subset = |name: &str, plane: &MlxArray| {
            let shape = ffi::array_shape(plane);
            if shape.first() != Some(&rows) {
                return Err(format!(
                    "a vocabulary subset head does not support this table: its {name} have shape \
                     {shape:?}, not one row for each of {rows} tokens"
                ));
            }
            let part = select_rows(plane, ranges);
            ffi::try_eval(&part).map_err(|error| error.to_string())?;
            Ok(part)
        };
        let mut head = table.clone_shared();
        match &mut head {
            UnifiedEmbedding::Regular(dense) => {
                *dense = Embedding::new(subset("weights", &dense.weight)?);
            }
            UnifiedEmbedding::Quantized(packed)
            | UnifiedEmbedding::HadamardQuantized { table: packed, .. } => {
                let subset = |name, plane: &MlxArray| {
                    subset(name, plane).map_err(|error| format!("{error} (mode {})", packed.mode))
                };
                let weight = subset("weights", &packed.weight)?;
                let scales = subset("scales", &packed.scales)?;
                let biases = match &packed.biases {
                    Some(biases) => Some(subset("biases", biases)?),
                    None => None,
                };
                (packed.weight, packed.scales, packed.biases) = (weight, scales, biases);
            }
        }
        Ok(Self {
            rows: head,
            ranges: indexed,
            len,
        })
    }

    /// Scores of the subset, `[..., len]` for hidden states `[..., width]`:
    /// the full head's logits at the kept tokens, in ascending token order.
    ///
    /// Equal bit for bit in the tests for bf16 and every packed mode. A dense
    /// float32 table may differ in the last bits when the subset is tiny.
    #[must_use]
    pub fn scores(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        self.rows.as_linear(hidden)
    }

    /// How many tokens the head scores; never 0.
    #[allow(clippy::len_without_is_empty)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// The token at position `index` of the scores.
    #[must_use]
    pub fn token(&self, index: usize) -> Option<i32> {
        if index >= self.len {
            return None;
        }
        let at = self.ranges.partition_point(|(_, start)| *start <= index) - 1;
        let (range, start) = &self.ranges[at];
        Some(range.start + (index - start) as i32)
    }

    /// The position of `token` in the scores, when the subset holds it.
    #[must_use]
    pub fn index_of(&self, token: i32) -> Option<usize> {
        let (range, start) = self
            .ranges
            .iter()
            .find(|(range, _)| range.contains(&token))?;
        Some(start + (token - range.start) as usize)
    }
}

/// The rows `ranges` of `plane`: a shared slice of one range, a copy of several.
fn select_rows(plane: &MlxArray, ranges: &[Range<i32>]) -> UniquePtr<MlxArray> {
    if let [range] = ranges {
        let mut stops = ffi::array_shape(plane);
        let mut starts = vec![0; stops.len()];
        (starts[0], stops[0]) = (range.start, range.end);
        return ffi::slice(plane, &starts, &stops);
    }
    let ids: Vec<i32> = ranges.iter().cloned().flatten().collect();
    ffi::take(plane, &ffi::from_slice_i32(&ids, &[ids.len() as i32]), 0)
}

#[cfg(test)]
#[path = "vocab_subset_tests.rs"]
mod tests;
