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

//! A DSpark drafter's output side over part of the vocabulary.
//!
//! A decoding phase that may emit only some tokens has no use for drafts of
//! any other, and the two output matrices of a DSpark drafter (`lm_head` and
//! `markov_w2`) are most of what a draft step multiplies.
//! [`RestrictedHead`] keeps their rows for those tokens. The chain is
//! [`VanillaMarkovHead::sample_block_array`]'s, with the choice of each token
//! left to the caller.
//!
//! Used by: ACE-Music song stages

use std::ops::Range;

use cxx::UniquePtr;

use super::config::DFlashConfig;
use super::markov::{DraftToTarget, VanillaMarkovHead};
use super::model::DRAFTER_GROUP_SIZE;
use crate::ffi::{self, MlxArray};
use crate::layers::UnifiedEmbedding;
use crate::vocab_subset::VocabSubsetHead;
use crate::weights::WeightMap;

/// The rows of a DSpark drafter's output matrices for some tokens.
pub struct RestrictedHead {
    base: VocabSubsetHead,
    transition: VocabSubsetHead,
    /// `None` when the subset starts at token 0 and has no gap.
    to_target: Option<DraftToTarget>,
}

/// Drafted tokens, int32 `[1, length]` on the device.
pub struct RestrictedDraft {
    /// As positions in the subset's scores.
    pub positions: UniquePtr<MlxArray>,
    /// As target token ids.
    pub tokens: UniquePtr<MlxArray>,
}

impl RestrictedHead {
    /// Keep the rows `ranges` of the drafter in `weights`, which has to ship
    /// its own full-vocabulary `lm_head`.
    ///
    /// # Errors
    ///
    /// When the drafter has no such head, and as [`VocabSubsetHead::new`].
    pub fn from_weights(
        weights: &WeightMap,
        config: &DFlashConfig,
        ranges: &[Range<i32>],
    ) -> Result<Self, String> {
        if !config.is_dspark()
            || config.has_reduced_draft_vocab()
            || !weights.contains_key("lm_head.weight")
        {
            return Err(
                "a restricted draft head needs a DSpark drafter with its own full-vocabulary \
                 lm_head"
                    .to_string(),
            );
        }
        // Both matrices are stored one row per token, as an embedding table
        // is, and only their transposed product is used. The bit width is read
        // from the shapes.
        let subset = |name: &str| {
            let table = UnifiedEmbedding::from_weights(weights, name, DRAFTER_GROUP_SIZE, 4)?;
            VocabSubsetHead::new(&table, ranges).map_err(|error| format!("{name}: {error}"))
        };
        let base = subset("lm_head")?;
        let transition = subset("markov_head.markov_w2")?;
        let offsets: Vec<i32> = (0..base.len())
            .filter_map(|position| Some(base.token(position)? - position as i32))
            .collect();
        let to_target = DraftToTarget::from_offsets(&offsets, base.len(), config.vocab_size)?;
        Ok(Self {
            base,
            transition,
            to_target,
        })
    }

    /// How many tokens the head scores; never 0.
    #[allow(clippy::len_without_is_empty)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.base.len()
    }

    /// Draft one token per row of `hidden`, `[1, length, width]` from
    /// [`super::model::DFlashDraftModel::hidden`], starting after `anchor`.
    ///
    /// `choose` gets the step's number and its scores, `[1, len]`, and returns
    /// the chosen position, int32 `[1, 1]`. Nothing is evaluated here.
    ///
    /// # Panics
    ///
    /// When `hidden` is not one sequence of at least one row.
    pub fn chain(
        &self,
        markov: &VanillaMarkovHead,
        hidden: &MlxArray,
        anchor: i32,
        mut choose: impl FnMut(usize, &MlxArray) -> UniquePtr<MlxArray>,
    ) -> RestrictedDraft {
        let shape = ffi::array_shape(hidden);
        let length = match *shape.as_slice() {
            [1, length, _] if length > 0 => length,
            _ => panic!("a draft needs hidden states [1, length, width], got {shape:?}"),
        };
        let size = self.len() as i32;
        let base = self.base.scores(hidden);
        let mut previous = ffi::from_slice_i32(&[anchor], &[1, 1]);
        let (mut positions, mut tokens) = (Vec::new(), Vec::new());
        for step in 0..length {
            let row = ffi::slice(&base, &[0, step, 0], &[1, step + 1, size]);
            let bias = self.transition.scores(&markov.embed_previous(&previous));
            let scores = ffi::reshape(&ffi::add(&row, &bias), &[1, size]);
            let position = choose(step as usize, &scores);
            let token = match &self.to_target {
                Some(table) => table.to_target_ids(&position),
                None => ffi::copy(&position),
            };
            previous = ffi::copy(&token);
            positions.push(position);
            tokens.push(token);
        }
        RestrictedDraft {
            positions: join(&positions),
            tokens: join(&tokens),
        }
    }
}

fn join(steps: &[UniquePtr<MlxArray>]) -> UniquePtr<MlxArray> {
    let steps: Vec<&MlxArray> = steps.iter().filter_map(|step| step.as_ref()).collect();
    crate::ops::concatenate_many(&steps, 1)
}

#[cfg(test)]
#[path = "restricted_tests.rs"]
mod tests;
