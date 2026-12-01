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

//! [`LanguageModel`] for Kolibri-1: scheduler-owned hybrid sliding/full state
//! (ADR 0010, issue #3325), native batched decode, last-row prefill logits,
//! padded prefill, and generic model-state snapshots.

use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, SequenceId,
};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::kolibri1::Kolibri1Model;
use crate::models::model_owned::{
    forward_scheduler_owned_anonymous_batch, refuse_scheduler_owned_sequence_id,
    trim_fallback_layer_state, validate_layer_state_forward,
};

pub(crate) const KOLIBRI1_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "kolibri1",
    label: "Kolibri-1",
    encoding: LayerStateEncoding::Windowed {
        standard: "standard",
        rotating: "rotating",
    },
};

impl LanguageModel for Kolibri1Model {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_fallback(input_ids, None)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Kolibri-1", seq_id);
        }
        self.forward_fallback(input_ids, None)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        _input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Kolibri-1", seq_id);
        }
        // Text-only family: there is no image-embedding prefill path.
        self.forward_fallback(input_ids, None)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        _input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Kolibri-1", seq_id);
        }
        Some(self.forward_fallback(input_ids, Some(last_pos)))
    }

    fn reset_runtime_state(&self) {
        self.reset_fallback();
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(self.layer_kinds())
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(self.build_layer_state())
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(KOLIBRI1_LAYER_STATE_SNAPSHOT)
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = validate_layer_state_forward("Kolibri-1", self.layers.len(), request, rows)?;
        if let [state] = rows {
            return Ok(self.forward_rows(request.input_ids, state, request.last_pos));
        }
        if shape[1] != 1 || request.mask.is_some() {
            if request.input_embeddings.is_some() || request.last_pos.is_some() {
                return Err(
                    "Kolibri-1 forward: a multi-row batch takes token ids and returns every position"
                        .to_string(),
                );
            }
            let mut result: Option<UniquePtr<MlxArray>> = None;
            for (row_idx, state) in rows.iter_mut().enumerate() {
                let input = mlxcel_core::slice(
                    request.input_ids,
                    &[row_idx as i32, 0],
                    &[row_idx as i32 + 1, shape[1]],
                );
                let logits = self.forward_rows(&input, state, None);
                result = Some(match result {
                    Some(acc) => mlxcel_core::concatenate(&acc, &logits, 0),
                    None => logits,
                });
            }
            return result.ok_or_else(|| "Kolibri-1 forward: empty batch".to_string());
        }
        Ok(self.forward_batched_decode_with_state(request.input_ids, rows))
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        self.reset_fallback();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// Sliding layers hold a `RotatingKVCache`, which stores FP16 for every
    /// mode but an aligned `Turbo4Asym`; the 513-token window is not aligned,
    /// so on this family they always store FP16 (issue #2783).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        self.kv_cache_layer_modes.storage_modes(|layer_idx| {
            self.layers
                .get(layer_idx)
                .is_some_and(|layer| layer.uses_sliding)
                .then_some(self.sliding_window)
                .map_or(LayerStateKind::Full, LayerStateKind::sliding)
        })
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.reset_fallback();
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        forward_scheduler_owned_anonymous_batch(self, "Kolibri-1", input_ids, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            refuse_scheduler_owned_sequence_id("Kolibri-1", seq_id);
        }
        self.forward_batched(input_ids, batch_caches, mask)
    }

    fn supports_padded_prefill(&self) -> bool {
        self.kv_cache_layer_modes
            .supports_padded_prefill(&self.layer_kinds())
    }

    fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
        trim_fallback_layer_state("Kolibri-1", &self.fallback, seq, excess)
    }

    /// An id-less multi-token forward starts an independent prompt by
    /// resetting the fallback caches, so token-ID chunking would lose state
    /// for callers that chunk without ids (the same contract as AFMoE).
    fn supports_chunked_prefill(&self) -> bool {
        false
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}
