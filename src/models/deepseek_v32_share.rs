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

//! Cross-layer DSA selection sharing (GLM-5.2 IndexShare, issue #2964).
//!
//! A `full` layer runs its own lightning indexer and hands its top-k
//! selection to the `shared` layers after it; a `shared` layer owns no
//! indexer, caches the latent alone, and attends to the positions the nearest
//! earlier `full` layer selected. That includes "no selection": when the
//! producer's window holds no more than `index_topk` keys it selects nothing
//! and every consumer attends densely, as the producer does. A consumer never
//! falls back to dense attention on its own.
//!
//! The selection lives in a [`DsaHandoff`] that the decoder creates for one
//! forward and drops at its end. It is never stored in the model or in a
//! `KVCache`, so requests, batch rows and cache resets cannot see each
//! other's selections: a selection is always the one computed over the very
//! cache contents the consumer attends to in the same forward. Every consumer
//! checks that its window has the length the producer selected over.
//!
//! Reference: ml-explore/mlx-lm `mlx_lm/models/glm_moe_dsa/{layers,model}.py`
//! at 3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca (`prev_topk_indices`).

use mlxcel_core::{MlxArray, UniquePtr};

/// Whether a layer owns a DSA indexer (`full`) or reuses the selection of the
/// nearest earlier `full` layer (`shared`), as `indexer_types` names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexerType {
    Full,
    Shared,
}

/// One producer selection and the window length it was made over.
pub(super) struct Selected {
    /// `[B, 1, L, index_topk]` positions, or `None` when the producer's window
    /// held no more than `index_topk` keys (dense).
    pub(super) indices: Option<UniquePtr<MlxArray>>,
    pub(super) kv_len: i32,
}

/// What the last producer of this forward selected.
enum Selection {
    /// One selection for the whole step (prefill, chunk or single decode).
    Step(Selected),
    /// One single-query selection per row: the rows of a verify block, or the
    /// sequences of a batched decode step.
    Rows(Vec<Selected>),
}

/// The selection handed from a `full` layer to the `shared` layers after it,
/// for one forward.
///
/// Used by: `DeepSeekV32Model` (single-sequence and batched forwards) and
/// `DeepSeekV32StageModel`, which create one per forward and pass it down
/// through `DecoderLayer` to `MLAAttention`.
#[derive(Default)]
pub(super) struct DsaHandoff {
    current: Option<Selection>,
}

impl DsaHandoff {
    /// Record a producer's whole-step selection.
    pub(super) fn produce_step(&mut self, indices: Option<UniquePtr<MlxArray>>, kv_len: i32) {
        self.current = Some(Selection::Step(Selected { indices, kv_len }));
    }

    /// Record a producer's per-row selections.
    pub(super) fn produce_rows(&mut self, rows: Vec<Selected>) {
        self.current = Some(Selection::Rows(rows));
    }

    /// The whole-step selection a consumer at `layer` attends with, over a
    /// window of `kv_len` keys.
    ///
    /// # Panics
    ///
    /// When no producer ran earlier in this forward, when it produced per-row
    /// selections, or when it selected over a window of another length. Each
    /// is a broken invariant (the config validation refuses a leading
    /// `shared` layer and the pipeline stage loader refuses a stage that
    /// starts on one), and attending densely instead would silently change
    /// the model.
    pub(super) fn consume_step(&self, layer: i32, kv_len: i32) -> Option<&MlxArray> {
        match &self.current {
            Some(Selection::Step(selected)) => checked(selected, layer, kv_len),
            Some(Selection::Rows(_)) => panic!(
                "DSA shared layer {layer}: the producer selected per row, but this layer runs a \
                 whole-step attention"
            ),
            None => no_producer(layer),
        }
    }

    /// The selection of row `row` a consumer at `layer` attends with, over a
    /// window of `kv_len` keys. Panics as [`Self::consume_step`] does, and
    /// when the producer had no such row.
    pub(super) fn consume_row(&self, layer: i32, row: usize, kv_len: i32) -> Option<&MlxArray> {
        match &self.current {
            Some(Selection::Rows(rows)) => {
                let selected = rows.get(row).unwrap_or_else(|| {
                    panic!(
                        "DSA shared layer {layer}: the producer selected {} rows, row {row} is \
                         missing",
                        rows.len()
                    )
                });
                checked(selected, layer, kv_len)
            }
            Some(Selection::Step(_)) => panic!(
                "DSA shared layer {layer}: the producer selected for the whole step, but this \
                 layer attends per row"
            ),
            None => no_producer(layer),
        }
    }
}

fn checked(selected: &Selected, layer: i32, kv_len: i32) -> Option<&MlxArray> {
    assert_eq!(
        selected.kv_len, kv_len,
        "DSA shared layer {layer}: the producer selected over {} keys but this layer's window \
         holds {kv_len}; the layer caches are out of step",
        selected.kv_len
    );
    selected.indices.as_deref()
}

fn no_producer(layer: i32) -> ! {
    panic!(
        "DSA shared layer {layer} ran before any `full` indexer layer in this forward; a shared \
         layer has no selection of its own"
    )
}

/// How a single-query attention picks its keys.
#[derive(Clone, Copy)]
pub(super) enum RowSelection<'a> {
    /// Run this layer's indexer (`full` layer, or no schedule).
    Own,
    /// Use the producer's selection (`shared` layer); `None` attends densely.
    Shared(Option<&'a MlxArray>),
}
