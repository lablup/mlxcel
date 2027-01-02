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

//! `LanguageModel` for [`Mistral5Model`]: scheduler-owned hybrid state.

use super::{Mistral5Model, Mixer};
use crate::models::ssm_layer_state::{check_forward_rows, refuse_sequence_id};
use mlxcel_core::cache::{
    LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind, LayerStateSnapshotSpec,
    SequenceId,
};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, RowSelection};
use mlxcel_core::layers::{KVCache, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::{MlxArray, UniquePtr, array_shape};

const FAMILY: &str = "NemoChonk";

impl Mistral5Model {
    fn run_fallback(&self, input_ids: &MlxArray, keep: RowSelection<'_>) -> UniquePtr<MlxArray> {
        let mut state = self.fallback.borrow_mut();
        self.run(input_ids, None, &mut [state.as_mut_slice()], keep)
    }

    fn kind(mixer: &Mixer) -> LayerStateKind {
        match mixer {
            Mixer::Gdp(_) => LayerStateKind::Recurrent,
            Mixer::Attention(_) => LayerStateKind::Full,
        }
    }
}

impl LanguageModel for Mistral5Model {
    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(self.blocks.iter().map(|b| Self::kind(&b.mixer)).collect())
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(self.fresh_state())
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(LayerStateSnapshotSpec {
            family: "mistral5",
            label: FAMILY,
            encoding: LayerStateEncoding::RecurrentHybrid {
                attention: Some("attention"),
                attention_modes: false,
                rotating: None,
                recurrent: Some("gdp"),
                skip_empty_index: false,
            },
        })
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = array_shape(request.input_ids);
        check_forward_rows(FAMILY, &shape, rows, self.num_layers())?;
        for row in rows.iter() {
            self.check_state(row)?;
        }
        let keep = request.row_selection(rows.len())?;
        if rows.len() == 1 {
            return Ok(self.run(request.input_ids, request.input_embeddings, rows, keep));
        }
        if request.input_embeddings.is_some() {
            return Err(format!(
                "{FAMILY} forward: a multi-row batch takes token ids"
            ));
        }
        // One decode token per row shares every weight read. A prompt, or rows
        // whose recurrent states do not stack, runs row by row.
        if shape[1] == 1 && request.mask.is_none() && self.rows_stack(rows) {
            return Ok(self.run(request.input_ids, None, rows, keep));
        }
        let out: Vec<_> = rows
            .iter_mut()
            .enumerate()
            .map(|(r, row)| {
                let i = r as i32;
                let ids = mlxcel_core::slice(request.input_ids, &[i, 0], &[i + 1, shape[1]]);
                self.run(
                    &ids,
                    None,
                    std::slice::from_mut(row),
                    keep.for_row(r).into(),
                )
            })
            .collect();
        Ok(mlxcel_core::concatenate_many(
            &out.iter().map(|o| &**o).collect::<Vec<_>>(),
            0,
        ))
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.run_fallback(input_ids, RowSelection::All)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id(FAMILY, id);
        }
        self.run_fallback(input_ids, RowSelection::All)
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.run_fallback(input_ids, RowSelection::Same(last_pos))
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id(FAMILY, id);
        }
        self.run_fallback(input_ids, RowSelection::Same(last_pos))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.reset_runtime_state();
        (0..self.blocks.len()).map(|_| KVCache::new()).collect()
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() = self.fresh_state();
    }

    fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    /// The attention blocks keep an FP16 `KVCache` under every configured
    /// mode: the indexer key shares the key tensor.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        crate::models::model_owned::table_less_storage_modes(self.blocks.len(), |i| {
            Self::kind(&self.blocks[i].mixer)
        })
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    /// A pad token would enter the GDP state.
    fn supports_padded_prefill(&self) -> bool {
        false
    }

    fn residual_stream_count(&self) -> Option<usize> {
        Some(self.streams)
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }

    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.embed_tokens.clone_shared())
    }

    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        Some(self.lm_head.clone_shared())
    }
}
