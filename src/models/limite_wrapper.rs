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

//! `LanguageModel` wrapper for Limite: scheduler-owned mixed sliding and
//! global caches (ADR 0010, issue #3325), injected KV cache modes, per-layer
//! storage reporting, padded prefill, and native width-one batched decode.

use std::cell::RefCell;

use super::LimiteModel;
use crate::models::model_owned::{
    KvCacheLayerModes, forward_scheduler_owned_anonymous_batch, refuse_scheduler_owned_sequence_id,
    trim_fallback_layer_state, validate_layer_state_forward,
};
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, SequenceId,
};
use mlxcel_core::generate::BatchedDecodeKind;
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

pub(crate) const LIMITE_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "limite",
    label: "Limite",
    encoding: LayerStateEncoding::Windowed {
        standard: "standard",
        rotating: "rotating",
    },
};

pub struct LimiteWrapper {
    model: LimiteModel,
    fallback: RefCell<Vec<LayerState>>,
    kv_cache_layer_modes: KvCacheLayerModes,
}

impl LimiteWrapper {
    pub fn new(model: LimiteModel) -> Self {
        let fallback = RefCell::new(model.make_caches_with_modes(None));
        Self {
            model,
            fallback,
            kv_cache_layer_modes: KvCacheLayerModes::new(),
        }
    }

    /// Fresh state in the KV cache modes the server or CLI injected.
    fn fresh_state(&self) -> Vec<LayerState> {
        self.model
            .make_caches_with_modes(Some(&self.kv_cache_layer_modes))
    }

    pub fn reset_caches(&self) {
        *self.fallback.borrow_mut() = self.fresh_state();
    }
}

impl mlxcel_core::generate::LanguageModel for LimiteWrapper {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut state = self.fallback.borrow_mut();
        self.model.forward_rows(input_ids, &mut state, None)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.reset_caches();
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        self.model.num_layers()
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(self.model.layer_kinds())
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(self.fresh_state())
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(LIMITE_LAYER_STATE_SNAPSHOT)
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = validate_layer_state_forward("Limite", self.model.num_layers(), request, rows)?;
        if let [state] = rows {
            return Ok(self
                .model
                .forward_rows(request.input_ids, state, request.last_pos));
        }
        if shape[1] != 1 || request.mask.is_some() {
            if request.input_embeddings.is_some() || request.last_pos.is_some() {
                return Err(
                    "Limite forward: a multi-row batch takes token ids and returns every position"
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
                let logits = self.model.forward_rows(&input, state, None);
                result = Some(match result {
                    Some(acc) => mlxcel_core::concatenate(&acc, &logits, 0),
                    None => logits,
                });
            }
            return result.ok_or_else(|| "Limite forward: empty batch".to_string());
        }
        Ok(self.model.forward_batched_decode(request.input_ids, rows))
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        self.reset_caches();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// Sliding layers hold a `RotatingKVCache` of `sliding_window + 1` keys,
    /// which stores FP16 for every mode but an aligned `Turbo4Asym` (#2783).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        let window = self.model.sliding_keys;
        self.kv_cache_layer_modes.storage_modes(|layer_idx| {
            self.model
                .layers
                .get(layer_idx)
                .is_some_and(|layer| !layer.attn.is_global)
                .then_some(window)
                .map_or(LayerStateKind::Full, LayerStateKind::sliding)
        })
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        self.kv_cache_layer_modes
            .supports_padded_prefill(&self.model.layer_kinds())
    }

    fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
        trim_fallback_layer_state("Limite", &self.fallback, seq, excess)
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Limite", seq_id);
        }
        let mut state = self.fallback.borrow_mut();
        self.model.forward_rows(input_ids, &mut state, None)
    }

    /// The sigmoid softcap runs on the sampled row only (#3070).
    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Limite", seq_id);
        }
        // No embeddings path: decline so the default keeps its behavior.
        if input_embeddings.is_some() {
            return None;
        }
        let mut state = self.fallback.borrow_mut();
        Some(
            self.model
                .forward_rows(input_ids, &mut state, Some(last_pos)),
        )
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        forward_scheduler_owned_anonymous_batch(self, "Limite", input_ids, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            refuse_scheduler_owned_sequence_id("Limite", seq_id);
        }
        self.forward_batched(input_ids, batch_caches, mask)
    }

    fn reset_runtime_state(&self) {
        self.reset_caches();
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.model.eos_token_ids.clone()
    }
}
