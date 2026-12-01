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
// Derived from mlx-vlm's LFM3-Omni (MIT project); see NOTICE.

//! LFM3-Omni (`lfm3_omni`): LFM3-Audio with the LFM3-VL vision tower.
//!
//! This is a composition, not a new neural module. The shared LFM3 text
//! backbone, log-mel encoder, MaskGIT depth decoder, codebook table, Liquid
//! codec and slot loop come from [`crate::audio::lfm3_audio`]; the linear
//! patchifier vision tower and LayerNorm/GELU projector come from
//! [`crate::vision::encoders::lfm3_vl`] and
//! [`crate::vision::connectors::lfm3_vl`]. The model scatters image, video and
//! speech features into the prompt token stream in that order, matching the
//! upstream `Model.get_input_embeddings`.
//!
//! The canonical checkpoint layout (`text_config`, `vision_config`,
//! `audio_encoder_config`, `depth_config`) is parsed into the two parents'
//! configs here; the training-export layout (`lfm` / `format_version`) is
//! refused. The speech defaults differ from LFM3-Audio: temperature 0.4,
//! repetition penalty 1.2, no top-k.
//!
//! Used by: `loading::load_lfm3_omni`, `server::lfm3_audio_provider`,
//! `server::model_worker`, `multimodal::vlm_runtime`, `commands::generate`.

use mlxcel_core::cache::{KVCacheMode, SequenceId, SequenceStateLayout};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{Lfm3OmniModel, suppressed_token_ids};

/// Forward the `LanguageModel` surface to the composed audio model, overriding
/// only the EOS and suppressed-id lists the Omni placeholders add.
macro_rules! delegate_audio_language_model {
    ($self:expr, $method:ident ( $($arg:expr),* $(,)? )) => {
        LanguageModel::$method(&$self.audio, $($arg),*)
    };
}

impl LanguageModel for Lfm3OmniModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        delegate_audio_language_model!(self, forward(input_ids, caches, mask))
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        delegate_audio_language_model!(
            self,
            forward_with_embeddings(input_ids, input_embeddings, caches, mask)
        )
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        delegate_audio_language_model!(
            self,
            forward_with_sequence_id(input_ids, seq_id, caches, mask)
        )
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        delegate_audio_language_model!(
            self,
            forward_with_embeddings_and_sequence_id(
                input_ids,
                input_embeddings,
                seq_id,
                caches,
                mask
            )
        )
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        Some(mlxcel_core::generate::last_row_logits_from(
            &self.audio,
            input_ids,
            input_embeddings,
            seq_id,
            caches,
            mask,
            last_pos,
        ))
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        delegate_audio_language_model!(self, forward_batched(input_ids, batch_caches, mask))
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        delegate_audio_language_model!(
            self,
            forward_batched_with_ids(input_ids, seq_ids, batch_caches, mask)
        )
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        delegate_audio_language_model!(self, embed_tokens(input_ids))
    }

    fn embed_tokens_module(&self) -> Option<mlxcel_core::layers::UnifiedEmbedding> {
        delegate_audio_language_model!(self, embed_tokens_module())
    }

    fn make_caches(&self) -> Vec<KVCache> {
        delegate_audio_language_model!(self, make_caches())
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        delegate_audio_language_model!(self, set_kv_cache_layer_modes(modes))
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        delegate_audio_language_model!(self, kv_cache_layer_modes())
    }

    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        delegate_audio_language_model!(self, kv_cache_storage_modes())
    }

    fn num_layers(&self) -> usize {
        delegate_audio_language_model!(self, num_layers())
    }

    /// A text answer stops where the model would start to speak.
    fn eos_token_ids(&self) -> Vec<i32> {
        self.audio.eos_token_ids()
    }

    /// `<|audio|>`, `<|audio_out|>`, `<|image|>` and `<|video|>` are prompt-only
    /// and never sampled.
    fn output_suppressed_token_ids(&self) -> Vec<i32> {
        suppressed_token_ids(&self.config)
    }

    fn supports_batching(&self) -> bool {
        delegate_audio_language_model!(self, supports_batching())
    }

    fn batched_decode_kind(&self) -> mlxcel_core::generate::BatchedDecodeKind {
        delegate_audio_language_model!(self, batched_decode_kind())
    }

    fn sequence_state_layout(&self) -> SequenceStateLayout {
        delegate_audio_language_model!(self, sequence_state_layout())
    }

    fn sync_sequence_storage(
        &self,
        seq_id: SequenceId,
        cache_pool: &mut mlxcel_core::cache::CachePool,
    ) -> Result<(), String> {
        delegate_audio_language_model!(self, sync_sequence_storage(seq_id, cache_pool))
    }

    fn supports_padded_prefill(&self) -> bool {
        delegate_audio_language_model!(self, supports_padded_prefill())
    }

    fn prepare_sequence_state(&self, seq_id: SequenceId) {
        delegate_audio_language_model!(self, prepare_sequence_state(seq_id))
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        delegate_audio_language_model!(self, release_sequence_state_by_id(seq_id))
    }

    fn reset_runtime_state(&self) {
        delegate_audio_language_model!(self, reset_runtime_state())
    }
}
