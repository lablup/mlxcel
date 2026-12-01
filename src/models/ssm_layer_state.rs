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

//! Shared lending adapter for SSM and convolution hybrids running on
//! scheduler-owned [`LayerState`] (issue #3328, ADR 0010).
//!
//! Each migrated family keeps its typed per-layer cache struct for its forward
//! and batched-decode helpers. During `forward_layer_state`, [`LentStates`]
//! moves each layer's tensors out of the pool's `[LayerState]` slice into the
//! typed view and returns them when dropped. No tensor is copied, and between
//! forwards the state lives only in the pool.

use std::ops::{Deref, DerefMut};

use mlxcel_core::cache::{LayerState, SequenceId};

/// Conversion between one pool [`LayerState`] slot and a family's typed
/// per-layer cache.
pub(crate) trait LayerStateCodec: Sized {
    /// Validate `layer` before any layer in the slice is mutated.
    fn check_layer_state(layer: &LayerState, layer_idx: usize) -> Result<(), String>;

    /// Move the tensors out of `layer` into the typed cache.
    ///
    /// For `LayerState::Recurrent` and `LayerState::KvAndRecurrent`, leaving
    /// the declared slot table in place avoids re-allocating slot entries on
    /// return.
    fn take_from_layer_state(layer: &mut LayerState) -> Self;

    /// Move the tensors from `self` back into `layer`.
    fn return_to_layer_state(self, layer: &mut LayerState);
}

/// One sequence's layer state borrowed as a typed slice `&mut [C]`. Dropping
/// it returns every layer's cache to the pool's slice.
pub(crate) struct LentStates<'a, C: LayerStateCodec> {
    state: &'a mut [LayerState],
    caches: Vec<C>,
}

impl<'a, C: LayerStateCodec> LentStates<'a, C> {
    /// Validate every layer in `state` against `C` and borrow them. On `Err`,
    /// `state` is untouched.
    pub(crate) fn take(state: &'a mut [LayerState]) -> Result<Self, String> {
        for (layer_idx, layer) in state.iter().enumerate() {
            C::check_layer_state(layer, layer_idx)?;
        }
        let caches = state.iter_mut().map(C::take_from_layer_state).collect();
        Ok(Self { state, caches })
    }

    /// Move the typed vector out for batched-decode helpers that take
    /// `&mut [Vec<C>]`. [`Self::replace`] hands it back before drop.
    pub(crate) fn take_vec(&mut self) -> Vec<C> {
        std::mem::take(&mut self.caches)
    }

    /// Re-install the typed vector moved out by [`Self::take_vec`].
    pub(crate) fn replace(&mut self, caches: Vec<C>) {
        debug_assert_eq!(caches.len(), self.state.len());
        self.caches = caches;
    }
}

impl<C: LayerStateCodec> Deref for LentStates<'_, C> {
    type Target = [C];

    fn deref(&self) -> &[C] {
        &self.caches
    }
}

impl<C: LayerStateCodec> DerefMut for LentStates<'_, C> {
    fn deref_mut(&mut self) -> &mut [C] {
        &mut self.caches
    }
}

impl<C: LayerStateCodec> Drop for LentStates<'_, C> {
    fn drop(&mut self) {
        for (layer, cache) in self.state.iter_mut().zip(self.caches.drain(..)) {
            cache.return_to_layer_state(layer);
        }
    }
}

/// Panic when a caller invokes a legacy `KVCache`-slice forward with a
/// `SequenceId` on a scheduler-owned family (ADR 0010).
pub(crate) fn refuse_sequence_id(family: &str, seq_id: SequenceId) -> ! {
    panic!(
        "{family} sequence state is scheduler-owned (issue #3328): sequence {seq_id} must run \
         through forward_layer_state, not the KVCache-slice entry points"
    )
}

/// Validate a legacy `KVCache`-slice `forward_batched_with_ids` call on a
/// scheduler-owned family.
///
/// Refuses any non-empty `seq_ids` (identified sequences must run through
/// `forward_layer_state`) and refuses multi-row batches without `seq_ids`
/// (the single fallback slot cannot isolate concurrent sequences). Returns the
/// input sequence length `shape[1]`.
pub(crate) fn check_legacy_batched_with_ids(
    family: &str,
    input_ids: &mlxcel_core::MlxArray,
    seq_ids: Option<&[SequenceId]>,
    batch_caches_len: usize,
) -> i32 {
    let shape = mlxcel_core::array_shape(input_ids);
    assert_eq!(shape.len(), 2, "{family} batched input must have rank two");
    assert_eq!(
        shape[0] as usize, batch_caches_len,
        "{family} input/cache row mismatch"
    );
    if let Some(ids) = seq_ids {
        assert_eq!(
            ids.len(),
            batch_caches_len,
            "{family} input/sequence-id row mismatch"
        );
        if let Some(&seq_id) = ids.first() {
            refuse_sequence_id(family, seq_id);
        }
    } else if batch_caches_len > 1 {
        panic!(
            "{family} batched decode requires explicit sequence_ids (received {batch_caches_len} rows without ids)"
        );
    }
    shape[1]
}

/// Empty `[0, seq_len, 1]` placeholder logits for zero-row batched decode.
pub(crate) fn empty_batched_logits(seq_len: i32) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    mlxcel_core::zeros(&[0, seq_len, 1], mlxcel_core::dtype::FLOAT32)
}

/// Validate that a `LayerStateForward` input tensor is `[B, L]` with
/// `B == rows.len()` and every row has `expected_layers` entries.
pub(crate) fn check_forward_rows(
    family: &str,
    shape: &[i32],
    rows: &[&mut [LayerState]],
    expected_layers: usize,
) -> Result<(), String> {
    if shape.len() != 2 || shape[0] as usize != rows.len() {
        return Err(format!(
            "{family} forward: input shape {shape:?} does not match {} state rows",
            rows.len()
        ));
    }
    for (row_idx, row) in rows.iter().enumerate() {
        if row.len() != expected_layers {
            return Err(format!(
                "{family} forward row {row_idx}: {} layers of state, expected {expected_layers}",
                row.len()
            ));
        }
    }
    Ok(())
}
