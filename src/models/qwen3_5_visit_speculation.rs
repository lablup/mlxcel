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

//! The speculative forwards of [`Qwen35Model`] over its visit plan: capture
//! during a prefill, the verify block and its rollback.
//!
//! Caches, rollback snapshots and taps are indexed by visit, so a layer that a
//! loop runs twice has two of each. For the identity plan a visit is a layer,
//! and the walk adds no operation.
//!
//! The entries here serve a caller that owns one sequence's layer state and
//! has an output head of its own: they return final-norm hidden states and no
//! logits, and refuse bad input before any cache moves. MTP and DFlash enter
//! through [`Qwen35Model::forward_speculative`] and share the same walk.
//!
//! Used by: Qwen3.5 MTP and DFlash, ACE-Music (`musicgen::stage_draft`)

use mlxcel_core::cache::LayerState;
use mlxcel_core::utils::create_causal_mask;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{GdnRollbackSnapshot, Qwen35Model};
use crate::models::gated_delta::HybridLayerCache;

/// Records what chosen visits return, in the order they were asked for.
pub(super) struct VisitTaps<'a> {
    visits: &'a [usize],
    states: Vec<Option<UniquePtr<MlxArray>>>,
}

impl<'a> VisitTaps<'a> {
    pub(super) fn new(visits: &'a [usize]) -> Self {
        Self {
            visits,
            states: visits.iter().map(|_| None).collect(),
        }
    }

    pub(super) fn record(&mut self, visit: usize, hidden: &MlxArray) {
        for (wanted, state) in self.visits.iter().zip(&mut self.states) {
            if *wanted == visit {
                *state = Some(mlxcel_core::copy(hidden));
            }
        }
    }

    /// Every tap, after [`Qwen35Model::check_taps`] accepted the list.
    fn into_states(self) -> Result<Vec<UniquePtr<MlxArray>>, String> {
        let missing = || "a tapped visit did not run".to_string();
        self.states
            .into_iter()
            .map(|state| state.ok_or_else(missing))
            .collect()
    }
}

/// A verify block: what it returned and what its rollback needs.
pub(crate) struct VerifiedBlock {
    /// Final-norm hidden states, `[1, length, width]`.
    pub hidden: UniquePtr<MlxArray>,
    /// One `[1, length, width]` state per tap, before the final norm.
    pub taps: Vec<UniquePtr<MlxArray>>,
    snapshots: Vec<GdnRollbackSnapshot>,
    length: usize,
}

/// The number of tokens of a `[1, length]` input.
pub(super) fn one_row_length(input_ids: &MlxArray) -> Result<i32, String> {
    let shape = mlxcel_core::array_shape(input_ids);
    match *shape.as_slice() {
        [1, length] if length > 0 => Ok(length),
        _ => Err(format!(
            "Qwen 3.5 hidden states: input shape {shape:?} is not one row of tokens"
        )),
    }
}

impl Qwen35Model {
    /// [`Self::forward_layer_state_hidden`] that also returns the hidden state
    /// after each of `taps`, for every position. The hidden state it returns
    /// and the state it leaves are the plain forward's.
    ///
    /// # Errors
    ///
    /// As [`Self::forward_layer_state_hidden`], and when the loop refuses
    /// speculation or a tap is not a visit.
    pub(crate) fn forward_layer_state_captured(
        &self,
        input_ids: &MlxArray,
        state: &mut [LayerState],
        last_pos: Option<usize>,
        taps: &[usize],
    ) -> Result<(UniquePtr<MlxArray>, Vec<UniquePtr<MlxArray>>), String> {
        self.check_taps(taps)?;
        let length = one_row_length(input_ids)?;
        if let Some(pos) = last_pos.filter(|&pos| pos >= length as usize) {
            return Err(format!(
                "Qwen 3.5 hidden states: position {pos} of {length} tokens"
            ));
        }
        self.check_forward_row(0, state, length)?;
        let mut taps = VisitTaps::new(taps);
        let hidden =
            self.hidden_with_mrope_state(input_ids, None, state, None, last_pos, Some(&mut taps));
        Ok((hidden, taps.into_states()?))
    }

    /// Run a block of tokens so that every position computes what single-token
    /// decode would, and keep what [`Self::rollback_layer_state`] needs.
    ///
    /// # Errors
    ///
    /// As [`Self::forward_layer_state_captured`].
    pub(crate) fn verify_layer_state(
        &self,
        input_ids: &MlxArray,
        state: &mut [LayerState],
        taps: &[usize],
    ) -> Result<VerifiedBlock, String> {
        self.check_taps(taps)?;
        let length = one_row_length(input_ids)?;
        self.check_forward_row(0, state, length)?;
        let mut taps = VisitTaps::new(taps);
        let (hidden, snapshots) = self.verify_visits(input_ids, state, &mut taps, None);
        Ok(VerifiedBlock {
            hidden,
            taps: taps.into_states()?,
            snapshots,
            length: length as usize,
        })
    }

    /// Take the state back to the first `kept` tokens of `block`, the last one
    /// run over it. Keeping all of them changes nothing.
    ///
    /// # Errors
    ///
    /// When `kept` is 0 or more than the block holds.
    pub(crate) fn rollback_layer_state(
        &self,
        state: &mut [LayerState],
        block: &VerifiedBlock,
        kept: usize,
    ) -> Result<(), String> {
        if kept == 0 || kept > block.length {
            return Err(format!(
                "Qwen 3.5 rollback: cannot keep {kept} of {} tokens",
                block.length
            ));
        }
        if kept < block.length {
            let accepted = [kept as i32 - 1];
            self.rollback_speculative_cache(
                state,
                &block.snapshots,
                &accepted,
                block.length as i32,
            );
        }
        Ok(())
    }

    /// How many visits one token takes, which taps count in.
    pub(crate) fn visit_count(&self) -> usize {
        self.execution_plan.len()
    }

    /// `Ok` when this model can run the speculative forwards and every tap is
    /// one of its visits.
    pub(crate) fn check_taps(&self, taps: &[usize]) -> Result<(), String> {
        self.speculative_support()?;
        let visits = self.visit_count();
        match taps.iter().find(|&&tap| tap >= visits) {
            Some(tap) => Err(format!(
                "Qwen 3.5 speculation: tap {tap} is outside the model's {visits} visits"
            )),
            None => Ok(()),
        }
    }

    /// The verify walk: decode-exact attention, a rollback snapshot per
    /// linear-attention visit, and the final norm.
    pub(super) fn verify_visits<C: HybridLayerCache>(
        &self,
        input_ids: &MlxArray,
        caches: &mut [C],
        taps: &mut VisitTaps<'_>,
        row_valid_ends: Option<&[i32]>,
    ) -> (UniquePtr<MlxArray>, Vec<GdnRollbackSnapshot>) {
        let h = self.embed_tokens.forward(input_ids);
        let seq_len = mlxcel_core::array_shape(&h)[1];
        // Read before any visit advances its cache.
        let start = self.fa_offset(caches, HybridLayerCache::layer_offset);
        let fa_mask = (seq_len > 1).then(|| create_causal_mask(seq_len, start));
        let mut snapshots = Vec::new();
        let h = self.run_visits(
            h,
            caches.len(),
            || vec![start],
            |visit, layer, h| {
                let mask = if layer.is_linear {
                    None
                } else {
                    fa_mask.as_deref()
                };
                let out = layer.forward_with_capture(
                    visit,
                    h,
                    mask,
                    &mut caches[visit],
                    None,
                    &mut snapshots,
                    row_valid_ends,
                );
                taps.record(visit, &out);
                out
            },
        );
        (self.norm.forward(&h), snapshots)
    }

    /// The taps of an entry that returns no error. Out of a plain model's
    /// range they come back as zeros shaped like `hidden`, as they always did.
    ///
    /// # Panics
    ///
    /// When a looped model does not run a tapped visit: zeros would make a
    /// drafter for another depth look merely bad.
    pub(super) fn taps_or_zeros(
        &self,
        taps: VisitTaps<'_>,
        hidden: &MlxArray,
    ) -> Vec<UniquePtr<MlxArray>> {
        if self.is_looped()
            && let Err(reason) = self.check_taps(taps.visits)
        {
            panic!("{reason}");
        }
        let zeros = || {
            mlxcel_core::zeros(
                &mlxcel_core::array_shape(hidden),
                mlxcel_core::array_dtype(hidden),
            )
        };
        taps.states
            .into_iter()
            .map(|state| state.unwrap_or_else(zeros))
            .collect()
    }
}

#[cfg(test)]
#[path = "qwen3_5_visit_speculation_tests.rs"]
mod tests;
