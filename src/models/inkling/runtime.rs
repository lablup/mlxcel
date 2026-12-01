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

use mlxcel_core::cache::{
    LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind, LayerStateSnapshotSpec,
    RecurrentState, SequenceId,
};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

use super::InklingModel;
use crate::models::ssm_layer_state::{
    LayerStateCodec, LentStates, check_forward_rows, refuse_sequence_id,
};
pub(crate) use mlxcel_core::inkling_layer::InklingLayerCache;

const INKLING_CONV_SLOTS: [&str; 4] = ["conv0", "conv1", "conv2", "conv3"];
const INKLING_BLOCK_TAIL_SLOTS: [&str; 4] =
    ["block_tail0", "block_tail1", "block_tail2", "block_tail3"];

pub(crate) const INKLING_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "inkling",
    label: "Inkling",
    encoding: LayerStateEncoding::LiveWindowAndRecurrent,
};

impl LayerStateCodec for InklingLayerCache {
    fn check_layer_state(layer: &LayerState, layer_idx: usize) -> Result<(), String> {
        if matches!(layer, LayerState::KvAndRecurrent { .. }) {
            Ok(())
        } else {
            Err(format!(
                "Inkling forward over a {} layer {layer_idx}: expected full+recurrent state",
                layer.storage_name()
            ))
        }
    }

    fn take_from_layer_state(layer: &mut LayerState) -> Self {
        match layer {
            LayerState::KvAndRecurrent { kv, recurrent } => InklingLayerCache {
                kv: std::mem::replace(kv, KVCache::new()),
                conv: std::array::from_fn(|i| recurrent.take(INKLING_CONV_SLOTS[i])),
                block_tails: std::array::from_fn(|i| {
                    recurrent.take_transient(INKLING_BLOCK_TAIL_SLOTS[i])
                }),
            },
            _ => unreachable!("every layer was checked above"),
        }
    }

    fn return_to_layer_state(self, layer: &mut LayerState) {
        match layer {
            LayerState::KvAndRecurrent { kv, recurrent } => {
                recurrent.offset = self.kv.offset;
                *kv = self.kv;
                for (i, conv) in self.conv.into_iter().enumerate() {
                    recurrent.put(INKLING_CONV_SLOTS[i], conv);
                }
                for (i, tail) in self.block_tails.into_iter().enumerate() {
                    recurrent.put_transient(INKLING_BLOCK_TAIL_SLOTS[i], tail);
                }
            }
            _ => unreachable!("layer kind does not change while lent"),
        }
    }
}

impl LanguageModel for InklingModel {
    fn forward(
        &self,
        input: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input, &mut fallback)
    }

    fn forward_last_logits(
        &self,
        input: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let mut fallback = self.fallback.borrow_mut();
        let embeddings = self.embed_tokens.forward(input);
        self.forward_last_embeddings_with_caches(&embeddings, &mut fallback, last_pos)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        *self.fallback.borrow_mut() = self.make_internal_caches();
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(vec![LayerStateKind::FullAndRecurrent; self.layers.len()])
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(
            (0..self.layers.len())
                .map(|_| LayerState::KvAndRecurrent {
                    kv: KVCache::new(),
                    recurrent: RecurrentState::with_slots(&INKLING_CONV_SLOTS),
                })
                .collect(),
        )
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(INKLING_LAYER_STATE_SNAPSHOT)
    }

    /// No mode table: report the real storage so the server does not fall back to the configured
    /// table (issue #2790). Every layer keeps an FP16 `KVCache` beside its conv states.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        crate::models::model_owned::table_less_storage_modes(self.layers.len(), |_| {
            LayerStateKind::FullAndRecurrent
        })
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> mlxcel_core::generate::BatchedDecodeKind {
        mlxcel_core::generate::BatchedDecodeKind::Native
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() = self.make_internal_caches();
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        check_forward_rows("Inkling", &shape, rows, self.num_layers())?;
        if let [state] = rows {
            let _verify = (request.input_embeddings.is_none()
                && request.last_pos.is_none()
                && self.row_kernel_enabled()
                && mlxcel_core::row_invariant::is_verify_block(&shape))
            .then(|| self.verify_block_scope());
            let mut caches = LentStates::<InklingLayerCache>::take(state)?;
            return Ok(match (request.input_embeddings, request.last_pos) {
                (Some(embeddings), Some(last_pos)) => {
                    self.forward_last_embeddings_with_caches(embeddings, &mut caches, last_pos)
                }
                (Some(embeddings), None) => {
                    self.forward_embeddings_with_caches(embeddings, &mut caches)
                }
                (None, Some(last_pos)) => {
                    let embeddings = self.embed_tokens.forward(request.input_ids);
                    self.forward_last_embeddings_with_caches(&embeddings, &mut caches, last_pos)
                }
                (None, None) => self.forward_with_caches(request.input_ids, &mut caches),
            });
        }
        if request.input_embeddings.is_some() || request.last_pos.is_some() {
            return Err(
                "Inkling forward: a multi-row batch takes token ids and returns every position"
                    .to_string(),
            );
        }
        let mut lent: Vec<LentStates<'_, InklingLayerCache>> = rows
            .iter_mut()
            .map(|state| LentStates::<InklingLayerCache>::take(state))
            .collect::<Result<_, _>>()?;
        let mut typed: Vec<Vec<InklingLayerCache>> =
            lent.iter_mut().map(LentStates::take_vec).collect();
        let logits = if shape[1] != 1 || request.mask.is_some() {
            let outputs: Vec<_> = typed
                .iter_mut()
                .enumerate()
                .map(|(row, caches)| {
                    let input = mlxcel_core::utils::slice_axis(
                        request.input_ids,
                        0,
                        row as i32,
                        row as i32 + 1,
                    );
                    self.forward_with_caches(&input, caches)
                })
                .collect();
            let output_refs: Vec<_> = outputs.iter().map(|output| &**output).collect();
            mlxcel_core::concatenate_many(&output_refs, 0)
        } else {
            self.forward_batched_decode_with_caches(request.input_ids, &mut typed)
        };
        for (row, caches) in lent.iter_mut().zip(typed) {
            row.replace(caches);
        }
        Ok(logits)
    }

    fn rewind_layer_state_decode_appends(
        &self,
        layers: &mut [LayerState],
        n: i32,
    ) -> Result<(), String> {
        if n <= 0 {
            return Ok(());
        }
        let mut caches = LentStates::<InklingLayerCache>::take(layers)?;
        mlxcel_core::inkling_layer::drop_newest_verify_rows(&mut caches, n)
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        caches: &mut [&mut [mlxcel_core::layers::KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_with_ids(input_ids, None, caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [mlxcel_core::layers::KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let seq_len = crate::models::ssm_layer_state::check_legacy_batched_with_ids(
            "Inkling",
            input_ids,
            seq_ids,
            batch_caches.len(),
        );
        if batch_caches.is_empty() {
            return crate::models::ssm_layer_state::empty_batched_logits(seq_len);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input_ids, &mut fallback)
    }

    /// Pad positions are not verify rows: the prompt-lookup gate admits
    /// Inkling on [`Self::supports_speculative_verify_rewind`] instead.
    fn supports_padded_prefill(&self) -> bool {
        false
    }

    /// With the row-invariant products on, a verify block equals the
    /// single-token chain and records the convolution windows
    /// [`Self::rewind_layer_state_decode_appends`] drops its rejected tail from,
    /// so prompt-lookup verify rounds can run (issue #3422). Off, a block is
    /// neither recorded nor byte-exact, and the gate keeps refusing.
    fn supports_speculative_verify_rewind(&self) -> bool {
        self.row_kernel_enabled()
    }

    fn forward_with_sequence_id(
        &self,
        input: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("Inkling", id);
        }
        let _verify = (self.row_kernel_enabled()
            && mlxcel_core::row_invariant::is_verify_block(&mlxcel_core::array_shape(input)))
        .then(|| self.verify_block_scope());
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input, &mut fallback)
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("Inkling", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        let embeddings = self.embed_tokens.forward(input);
        self.forward_last_embeddings_with_caches(&embeddings, &mut fallback, last_pos)
    }

    fn forward_with_embeddings(
        &self,
        input: &MlxArray,
        embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut fallback = self.fallback.borrow_mut();
        match embeddings {
            Some(embeddings) => self.forward_embeddings_with_caches(embeddings, &mut fallback),
            None => self.forward_with_caches(input, &mut fallback),
        }
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input: &MlxArray,
        embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("Inkling", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        match embeddings {
            Some(embeddings) => self.forward_embeddings_with_caches(embeddings, &mut fallback),
            None => self.forward_with_caches(input, &mut fallback),
        }
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input: &MlxArray,
        embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("Inkling", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        match embeddings {
            Some(embeddings) => {
                self.forward_last_embeddings_with_caches(embeddings, &mut fallback, last_pos)
            }
            None => {
                let embeddings = self.embed_tokens.forward(input);
                self.forward_last_embeddings_with_caches(&embeddings, &mut fallback, last_pos)
            }
        }
    }

    fn embed_tokens(&self, input: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.embed_tokens.forward(input))
    }

    fn embed_tokens_module(&self) -> Option<mlxcel_core::layers::UnifiedEmbedding> {
        Some(self.embed_tokens.clone_shared())
    }

    fn lm_head_module(&self) -> Option<mlxcel_core::layers::UnifiedLinear> {
        self.lm_head.as_ref().map(|head| head.clone_shared())
    }

    fn final_norm_module(&self) -> Option<mlxcel_core::layers::RMSNorm> {
        Some(mlxcel_core::layers::RMSNorm::new(
            mlxcel_core::copy(&self.norm.weight),
            self.norm.eps,
        ))
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlxcel_core::dtype;
    use mlxcel_core::generate::ModelStateSnapshot;

    #[test]
    fn trimmed_sliding_cache_snapshot_restores_absolute_window() {
        let mut cache = InklingLayerCache::new();
        let keys = mlxcel_core::zeros(&[1, 1, 10, 2], dtype::FLOAT32);
        let values = mlxcel_core::ones(&[1, 1, 10, 2], dtype::FLOAT32);
        let _ = cache.kv.update_and_fetch(keys, values);
        assert_eq!(cache.kv.trim_front(6), 6);
        let next_k = mlxcel_core::zeros(&[1, 1, 1, 2], dtype::FLOAT32);
        let next_v = mlxcel_core::ones(&[1, 1, 1, 2], dtype::FLOAT32);
        let _ = cache.kv.update_and_fetch(next_k, next_v);
        cache.conv[0] = Some(mlxcel_core::ones(&[1, 3, 2], dtype::FLOAT32));

        let mut snapshot = ModelStateSnapshot::new("inkling", 11);
        cache.snapshot_into(&mut snapshot, "layer0");
        let mut restored = InklingLayerCache::new();
        restored.restore_from(&snapshot, "layer0").unwrap();
        assert_eq!(restored.kv.offset, 11);
        assert_eq!(
            mlxcel_core::array_shape(restored.kv.keys.as_deref().unwrap()),
            [1, 1, 5, 2]
        );
        assert_eq!(
            mlxcel_core::array_shape(restored.conv[0].as_deref().unwrap()),
            [1, 3, 2]
        );

        let next_k = mlxcel_core::zeros(&[1, 1, 1, 2], dtype::FLOAT32);
        let next_v = mlxcel_core::ones(&[1, 1, 1, 2], dtype::FLOAT32);
        let (visible_k, _) = restored.kv.update_and_fetch(next_k, next_v);
        assert_eq!(restored.kv.offset, 12);
        assert_eq!(mlxcel_core::array_shape(&visible_k), [1, 1, 6, 2]);
    }
}
