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
// Derived from mlx-vlm's LFM3-VL (MIT project), Copyright 2026 The
// HuggingFace Team. See NOTICE.

//! LFM3-VL (`lfm3_vl`) vision-language model.
//!
//! Composition: the LFM3 text backbone of `src/models/lfm3.rs`, the
//! [`Lfm3VlVisionTower`] (linear temporal patchifier, gated depthwise
//! convolutions, frame-local attention with axial RoPE), and the
//! [`Lfm3VlProjector`]. Image and video features are scattered into the
//! `<|image|>` / `<|video|>` token positions in prompt order; text positions
//! stay plain 1D, so no M-RoPE state is involved.
//!
//! Used by: `loading::load_lfm3_vl`, `multimodal::vlm_runtime`,
//! `server::model_worker`.

use mlxcel_core::cache::{CachePool, KVCacheMode, SequenceId, SequenceStateLayout};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, ModelStateSnapshot};
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::lfm3::Lfm3Model;
use crate::vision::connectors::lfm3_vl::Lfm3VlProjector;
use crate::vision::encoders::lfm3_vl::Lfm3VlVisionTower;
use crate::vision::merge::{self, InputEmbeddings};
use crate::vision::processors::lfm3_vl::Lfm3VlProcessor;

/// Preprocessed pixel patches plus their per-media `(t, h, w)` grids.
pub struct Lfm3VlPixels {
    pub pixel_values: UniquePtr<MlxArray>,
    pub grid_thw: Vec<(i32, i32, i32)>,
}

/// Top-level LFM3-VL runtime.
pub struct Lfm3VlModel {
    pub text_model: Lfm3Model,
    pub vision_tower: Lfm3VlVisionTower,
    pub projector: Lfm3VlProjector,
    pub processor: Lfm3VlProcessor,
    /// `<|image|>` id (125030 in the released checkpoints).
    pub image_token_id: i32,
    /// `<|video|>` id (125029).
    pub video_token_id: i32,
    /// `<|vision_start|>` id (125009), used by the prompt expansion.
    pub vision_start_token_id: i32,
    /// `<|vision_end|>` id (125010).
    pub vision_end_token_id: i32,
    /// Spatial merge size; one merged token per `merge_size^2` patches.
    pub spatial_merge_size: i32,
    /// `in_channels * temporal_patch_size * patch_size^2`.
    pub patch_dim: i32,
    pub eos_token_ids: Vec<i32>,
}

fn count_token_positions(input_ids: &MlxArray, token_id: i32) -> usize {
    mlxcel_core::eval(input_ids);
    mlxcel_core::array_to_raw_bytes(input_ids)
        .chunks_exact(4)
        .map(|bytes| i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .filter(|value| *value == token_id)
        .count()
}

impl Lfm3VlModel {
    /// Run the tower and projector over one media batch.
    fn encode_media(&self, pixels: &Lfm3VlPixels) -> Result<UniquePtr<MlxArray>, String> {
        let vision_out = self
            .vision_tower
            .forward(&pixels.pixel_values, &pixels.grid_thw)?;
        self.projector.forward(&vision_out)
    }

    /// Merge image and video features into the text embedding stream.
    ///
    /// Images are scattered first, then videos, each into its own token id in
    /// prompt order. A placeholder/feature count mismatch names both counts.
    pub fn get_input_embeddings(
        &self,
        input_ids: &MlxArray,
        images: Option<&Lfm3VlPixels>,
        videos: Option<&Lfm3VlPixels>,
    ) -> Result<InputEmbeddings, String> {
        let mut embeddings = self.text_model.input_embeddings(input_ids);
        for (label, token_id, pixels) in [
            ("image", self.image_token_id, images),
            ("video", self.video_token_id, videos),
        ] {
            let Some(pixels) = pixels else {
                continue;
            };
            if pixels.grid_thw.is_empty() {
                continue;
            }
            let features = self.encode_media(pixels)?;
            let feature_rows = mlxcel_core::array_shape(&features)
                .first()
                .copied()
                .unwrap_or(0) as usize;
            let placeholders = count_token_positions(input_ids, token_id);
            if placeholders != feature_rows {
                return Err(format!(
                    "LFM3-VL {label} tokens ({placeholders}) and features ({feature_rows}) do not match"
                ));
            }
            embeddings =
                merge::merge_llava(token_id, &features, &embeddings, input_ids).inputs_embeds;
        }
        Ok(InputEmbeddings {
            inputs_embeds: embeddings,
            attention_mask_4d: None,
        })
    }
}

// Delegate the full `LanguageModel` surface (including the model-owned
// sequence-state hooks) to the LFM3 backbone; override only the EOS ids.
impl LanguageModel for Lfm3VlModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model.forward(input_ids, caches, mask)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model
            .forward_with_embeddings(input_ids, input_embeddings, caches, mask)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model
            .forward_with_sequence_id(input_ids, seq_id, caches, mask)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model.forward_with_embeddings_and_sequence_id(
            input_ids,
            input_embeddings,
            seq_id,
            caches,
            mask,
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
            &self.text_model,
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
        self.text_model
            .forward_batched(input_ids, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model
            .forward_batched_with_ids(input_ids, seq_ids, batch_caches, mask)
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        self.text_model.embed_tokens(input_ids)
    }

    fn embed_tokens_module(&self) -> Option<mlxcel_core::layers::UnifiedEmbedding> {
        self.text_model.embed_tokens_module()
    }

    fn make_caches(&self) -> Vec<KVCache> {
        LanguageModel::make_caches(&self.text_model)
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.text_model.set_kv_cache_layer_modes(modes)
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.text_model.kv_cache_layer_modes()
    }

    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        self.text_model.kv_cache_storage_modes()
    }

    fn num_layers(&self) -> usize {
        self.text_model.num_layers()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }

    fn supports_batching(&self) -> bool {
        self.text_model.supports_batching()
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        self.text_model.batched_decode_kind()
    }

    fn sequence_state_layout(&self) -> SequenceStateLayout {
        self.text_model.sequence_state_layout()
    }

    fn sync_sequence_storage(
        &self,
        seq_id: SequenceId,
        cache_pool: &mut CachePool,
    ) -> Result<(), String> {
        self.text_model.sync_sequence_storage(seq_id, cache_pool)
    }

    fn supports_padded_prefill(&self) -> bool {
        self.text_model.supports_padded_prefill()
    }

    fn prepare_sequence_state(&self, seq_id: SequenceId) {
        self.text_model.prepare_sequence_state(seq_id);
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        self.text_model.release_sequence_state_by_id(seq_id);
    }

    fn supports_snapshot_reuse(&self) -> bool {
        self.text_model.supports_snapshot_reuse()
    }

    fn snapshot_sequence_state(
        &self,
        seq_id: SequenceId,
        token_len: usize,
    ) -> Option<ModelStateSnapshot> {
        self.text_model.snapshot_sequence_state(seq_id, token_len)
    }

    fn restore_sequence_state(
        &self,
        seq_id: SequenceId,
        snapshot: &ModelStateSnapshot,
    ) -> Result<(), String> {
        self.text_model.restore_sequence_state(seq_id, snapshot)
    }

    fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
        self.text_model.trim_state(seq, excess)
    }
}
