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

// Portions of this file are derived from mlx-vlm
// (https://github.com/Blaizzy/mlx-vlm), Copyright 2025 Prince Canuma,
// licensed under the MIT License. See the top-level NOTICE.

//! GLM-5 Next VLM runtime (issue #2403): the [`Glm5NextModel`] text stack
//! plus the [`Glm5NextVisionEncoder`] tower.
//!
//! Images and videos share one placeholder, `<|image|>`. A placeholder inside
//! a `<|begin_of_video|>` ... `<|end_of_video|>` span takes a video feature
//! row, any other one an image feature row; each stream is scattered in
//! prompt order, and a count that disagrees with the tower output is refused
//! with both numbers.

use mlxcel_core::cache::{CachePool, SequenceId, SequenceStateLayout};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::Glm5NextModel;
use crate::vision::encoders::glm5_next::Glm5NextVisionEncoder;
use crate::vision::merge::InputEmbeddings;
use crate::vision::processors::glm5_next::{Glm5NextPixels, Glm5NextProcessor};

/// The prompt-structure token ids of a `glm5_next` checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Glm5NextMediaTokenIds {
    /// `<|image|>`, the feature placeholder for images and video frames.
    pub image: i32,
    /// `<|video|>`, the chat template's per-clip marker the prompt expands.
    pub video: i32,
    /// `<|begin_of_image|>`
    pub image_start: i32,
    /// `<|end_of_image|>`
    pub image_end: i32,
    /// `<|begin_of_video|>`
    pub video_start: i32,
    /// `<|end_of_video|>`
    pub video_end: i32,
}

impl Default for Glm5NextMediaTokenIds {
    fn default() -> Self {
        Self {
            image: 154854,
            video: 154855,
            image_start: 154830,
            image_end: 154831,
            video_start: 154832,
            video_end: 154833,
        }
    }
}

/// Prompt positions of the image and video placeholders, in order.
pub fn media_positions(ids: &[i32], tokens: &Glm5NextMediaTokenIds) -> (Vec<usize>, Vec<usize>) {
    let mut depth = 0i64;
    let mut images = Vec::new();
    let mut videos = Vec::new();
    for (pos, &id) in ids.iter().enumerate() {
        if id == tokens.video_start {
            depth += 1;
        } else if id == tokens.video_end {
            depth -= 1;
        } else if id == tokens.image {
            if depth > 0 {
                videos.push(pos);
            } else {
                images.push(pos);
            }
        }
    }
    (images, videos)
}

/// Top-level GLM-5 Next VLM.
pub struct Glm5NextVLModel {
    pub text: Glm5NextModel,
    pub vision: Glm5NextVisionEncoder,
    pub processor: Glm5NextProcessor,
    pub tokens: Glm5NextMediaTokenIds,
}

impl Glm5NextVLModel {
    /// One `(1, h, w)` grid per temporal group (upstream `_video_grid`).
    pub fn video_grid(grid_thw: &[(i32, i32, i32)]) -> Vec<(i32, i32, i32)> {
        grid_thw
            .iter()
            .flat_map(|&(t, h, w)| std::iter::repeat_n((1, h, w), t.max(0) as usize))
            .collect()
    }

    /// Tower output for images (`video == false`) or clips.
    pub fn encode(
        &self,
        pixels: &Glm5NextPixels,
        video: bool,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let grids = if video {
            Self::video_grid(&pixels.grid_thw)
        } else {
            pixels.grid_thw.clone()
        };
        self.vision.check_grid(&pixels.pixel_values, &grids)?;
        let pv = mlxcel_core::astype(&pixels.pixel_values, self.vision.dtype());
        Ok(self.vision.forward_with_grid(&pv, &grids).hidden_states)
    }

    /// Text embeddings of `ids` with the image and video feature rows
    /// scattered over their placeholders.
    pub fn input_embeddings(
        &self,
        ids: &[i32],
        images: Option<&Glm5NextPixels>,
        videos: Option<&Glm5NextPixels>,
    ) -> Result<InputEmbeddings, String> {
        let image_features = images.map(|p| self.encode(p, false)).transpose()?;
        let video_features = videos.map(|p| self.encode(p, true)).transpose()?;
        self.merge_features(ids, image_features.as_deref(), video_features.as_deref())
    }

    /// Scatter precomputed feature rows (`[N, hidden]`) over the prompt.
    pub fn merge_features(
        &self,
        ids: &[i32],
        image_features: Option<&MlxArray>,
        video_features: Option<&MlxArray>,
    ) -> Result<InputEmbeddings, String> {
        let input_ids = mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32]);
        let embeds = self.text.embed_tokens.forward(&input_ids);
        let (image_pos, video_pos) = media_positions(ids, &self.tokens);
        let rows = |f: Option<&MlxArray>| f.map_or(0, |f| mlxcel_core::array_shape(f)[0] as usize);
        for (label, positions, features) in [
            ("image", &image_pos, image_features),
            ("video", &video_pos, video_features),
        ] {
            if positions.len() != rows(features) {
                return Err(format!(
                    "glm5_next: the prompt carries {} {label} placeholder token(s) but the \
                     vision tower produced {} {label} feature row(s)",
                    positions.len(),
                    rows(features)
                ));
            }
        }
        if image_pos.is_empty() && video_pos.is_empty() {
            return Ok(InputEmbeddings {
                inputs_embeds: embeds,
                attention_mask_4d: None,
            });
        }
        let dtype = mlxcel_core::array_dtype(&embeds);
        let mut parts: Vec<UniquePtr<MlxArray>> = Vec::new();
        parts.extend(image_features.map(|f| mlxcel_core::astype(f, dtype)));
        parts.extend(video_features.map(|f| mlxcel_core::astype(f, dtype)));
        let refs: Vec<&MlxArray> = parts.iter().map(|p| &**p).collect();
        let features = mlxcel_core::concatenate_many(&refs, 0);

        // Host-built row map: placeholder -> feature row, everything else 0.
        let mut index = vec![0i32; ids.len()];
        let mut is_media = vec![0i32; ids.len()];
        for (row, &pos) in image_pos.iter().chain(&video_pos).enumerate() {
            index[pos] = row as i32;
            is_media[pos] = 1;
        }
        let n = ids.len() as i32;
        let index = mlxcel_core::from_slice_i32(&index, &[n]);
        let gathered = mlxcel_core::expand_dims(&mlxcel_core::take(&features, &index, 0), 0);
        let mask = mlxcel_core::from_slice_i32(&is_media, &[1, n, 1]);
        let mask = mlxcel_core::astype(&mask, mlxcel_core::dtype::BOOL);
        Ok(InputEmbeddings {
            inputs_embeds: mlxcel_core::where_cond(&mask, &gathered, &embeds),
            attention_mask_4d: None,
        })
    }
}

impl LanguageModel for Glm5NextVLModel {
    fn num_layers(&self) -> usize {
        LanguageModel::num_layers(&self.text)
    }

    fn supports_padded_prefill(&self) -> bool {
        LanguageModel::supports_padded_prefill(&self.text)
    }

    fn supports_batching(&self) -> bool {
        LanguageModel::supports_batching(&self.text)
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        self.text.batched_decode_kind()
    }

    fn supports_chunked_prefill(&self) -> bool {
        LanguageModel::supports_chunked_prefill(&self.text)
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        LanguageModel::eos_token_ids(&self.text)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        LanguageModel::make_caches(&self.text)
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        LanguageModel::forward(&self.text, input_ids, caches, mask)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        LanguageModel::forward_with_embeddings(
            &self.text,
            input_ids,
            input_embeddings,
            caches,
            mask,
        )
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        LanguageModel::forward_with_sequence_id(&self.text, input_ids, seq_id, caches, mask)
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        LanguageModel::forward_batched(&self.text, input_ids, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        LanguageModel::forward_batched_with_ids(&self.text, input_ids, seq_ids, batch_caches, mask)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        LanguageModel::forward_with_embeddings_and_sequence_id(
            &self.text,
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
        LanguageModel::last_row_logits(
            &self.text,
            input_ids,
            input_embeddings,
            seq_id,
            caches,
            mask,
            last_pos,
        )
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        LanguageModel::embed_tokens(&self.text, input_ids)
    }

    fn sequence_state_layout(&self) -> SequenceStateLayout {
        LanguageModel::sequence_state_layout(&self.text)
    }

    fn layer_state_kinds(&self) -> Option<Vec<mlxcel_core::cache::LayerStateKind>> {
        LanguageModel::layer_state_kinds(&self.text)
    }

    fn make_layer_state(&self) -> Option<Vec<mlxcel_core::cache::LayerState>> {
        LanguageModel::make_layer_state(&self.text)
    }

    fn layer_state_snapshot_spec(&self) -> Option<mlxcel_core::cache::LayerStateSnapshotSpec> {
        LanguageModel::layer_state_snapshot_spec(&self.text)
    }

    fn layer_state_paged_lengths(&self, layers: &[mlxcel_core::cache::LayerState]) -> Vec<usize> {
        LanguageModel::layer_state_paged_lengths(&self.text, layers)
    }

    fn forward_layer_state(
        &self,
        request: &mlxcel_core::cache::LayerStateForward<'_>,
        rows: &mut [&mut [mlxcel_core::cache::LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        LanguageModel::forward_layer_state(&self.text, request, rows)
    }

    fn supports_snapshot_reuse(&self) -> bool {
        LanguageModel::supports_snapshot_reuse(&self.text)
    }

    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        LanguageModel::kv_cache_storage_modes(&self.text)
    }

    fn sync_sequence_storage(
        &self,
        seq_id: SequenceId,
        cache_pool: &mut CachePool,
    ) -> Result<(), String> {
        LanguageModel::sync_sequence_storage(&self.text, seq_id, cache_pool)
    }

    fn reset_runtime_state(&self) {
        LanguageModel::reset_runtime_state(&self.text);
    }

    fn prepare_sequence_state(&self, seq_id: SequenceId) {
        LanguageModel::prepare_sequence_state(&self.text, seq_id);
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        LanguageModel::release_sequence_state_by_id(&self.text, seq_id);
    }
}

#[cfg(test)]
#[path = "glm5_next_tests.rs"]
pub(crate) mod tests;
