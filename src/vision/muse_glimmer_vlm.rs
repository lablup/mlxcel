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

//! In-process Muse Glimmer VLM model object.
//!
//! This owns the text decoder, vision tower, post-tower fusion, and host image
//! processor as one canonical checkpoint object. Request-time placeholder
//! expansion and feature scatter are handled by the shared multimodal runtime.

use image::DynamicImage;
use mlxcel_core::cache::{CachePool, SequenceId, SequenceStateLayout};
use mlxcel_core::drafter::dflash::{RowSpeculativeTarget, SpeculativeTarget};
use mlxcel_core::generate::{LanguageModel, ModelStateSnapshot};
use mlxcel_core::layers::{KVCache, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::muse_glimmer_config::{
    DEFAULT_IMAGE_TOKEN_ID, DEFAULT_PAD_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID,
};
use crate::models::{MuseGlimmerConfig, MuseGlimmerTextWrapper};

use super::encoders::muse_glimmer::MuseGlimmerVisionTower;
use super::encoders::muse_glimmer_fusion::MuseGlimmerVisionFusion;
use super::processors::muse_glimmer::MuseGlimmerImageProcessor;
use super::processors::muse_glimmer_video::{MuseGlimmerVideoProcessor, NO_VIDEO_PROCESSOR};

pub struct MuseGlimmerVlmModel {
    pub text: MuseGlimmerTextWrapper,
    pub vision_tower: MuseGlimmerVisionTower,
    pub vision_fusion: MuseGlimmerVisionFusion,
    pub image_processor: MuseGlimmerImageProcessor,
    /// The checkpoint's video processor (Glimmer 1.0 or 1.5); `None` for
    /// conversions that ship none, which refuse video (issues #4131, #4323).
    pub video_processor: Option<MuseGlimmerVideoProcessor>,
    image_token_id: i32,
    video_token_id: i32,
    pad_token_id: i32,
}

impl MuseGlimmerVlmModel {
    pub fn new(
        text: MuseGlimmerTextWrapper,
        vision_tower: MuseGlimmerVisionTower,
        vision_fusion: MuseGlimmerVisionFusion,
        image_processor: MuseGlimmerImageProcessor,
        config: &MuseGlimmerConfig,
    ) -> Result<Self, String> {
        if config.vision_config.patch_temporal != 2 {
            return Err(format!(
                "Muse Glimmer VLM supports a temporal patch size of 2 only; got patch_temporal {}",
                config.vision_config.patch_temporal
            ));
        }
        if config.vision_config.merge_size != 2 {
            return Err(format!(
                "Muse Glimmer VLM supports 2x2 visual token merge only; got merge_size {}",
                config.vision_config.merge_size
            ));
        }

        Ok(Self {
            text,
            vision_tower,
            vision_fusion,
            image_processor,
            video_processor: None,
            image_token_id: config.image_token_id.unwrap_or(DEFAULT_IMAGE_TOKEN_ID),
            video_token_id: config.video_token_id.unwrap_or(DEFAULT_VIDEO_TOKEN_ID),
            pad_token_id: DEFAULT_PAD_TOKEN_ID,
        })
    }

    pub fn text_embeddings(&self, input_ids: &MlxArray) -> Result<UniquePtr<MlxArray>, String> {
        LanguageModel::embed_tokens(&self.text, input_ids)
            .ok_or_else(|| "Muse Glimmer text decoder does not expose token embeddings".to_string())
    }

    pub fn preprocess_images(
        &self,
        images: &[DynamicImage],
    ) -> (UniquePtr<MlxArray>, Vec<(i32, i32, i32)>) {
        self.image_processor.preprocess_with_grid(images)
    }

    pub fn encode_and_fuse_images(
        &self,
        pixel_values: &MlxArray,
        image_grid_thw: &[(i32, i32, i32)],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let tower_features = self.vision_tower.forward(pixel_values, image_grid_thw)?;
        let tower_features = tower_features
            .as_ref()
            .ok_or_else(|| "Muse Glimmer vision tower produced a null output".to_string())?;
        self.vision_fusion.forward(tower_features, image_grid_thw)
    }

    pub fn image_token_id(&self) -> i32 {
        self.image_token_id
    }

    pub fn video_token_id(&self) -> i32 {
        self.video_token_id
    }

    pub fn pad_token_id(&self) -> i32 {
        self.pad_token_id
    }

    /// Attach the checkpoint's video processor (issue #4131).
    pub fn with_video_processor(mut self, video: Option<MuseGlimmerVideoProcessor>) -> Self {
        self.video_processor = video;
        self
    }

    pub fn reject_video_inputs(&self) -> Result<(), String> {
        Err(format!(
            "{NO_VIDEO_PROCESSOR}; video token id {} is reserved for video input",
            self.video_token_id
        ))
    }

    pub fn text_sequence_state_layout(&self) -> SequenceStateLayout {
        LanguageModel::sequence_state_layout(&self.text)
    }

    pub fn prepare_text_sequence_state(&self, seq_id: SequenceId) {
        LanguageModel::prepare_sequence_state(&self.text, seq_id);
    }

    pub fn release_text_sequence_state(&self, seq_id: SequenceId) {
        LanguageModel::release_sequence_state_by_id(&self.text, seq_id);
    }

    pub fn reset_text_runtime_state(&self) {
        LanguageModel::reset_runtime_state(&self.text);
    }
}

impl LanguageModel for MuseGlimmerVlmModel {
    fn batched_decode_kind(&self) -> mlxcel_core::generate::BatchedDecodeKind {
        self.text.batched_decode_kind()
    }

    fn num_layers(&self) -> usize {
        LanguageModel::num_layers(&self.text)
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        LanguageModel::eos_token_ids(&self.text)
    }

    fn output_suppressed_token_ids(&self) -> Vec<i32> {
        LanguageModel::output_suppressed_token_ids(&self.text)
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

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        LanguageModel::embed_tokens(&self.text, input_ids)
    }

    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        LanguageModel::embed_tokens_module(&self.text)
    }

    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        LanguageModel::lm_head_module(&self.text)
    }

    fn feeds_dflash2_layer_outputs(&self) -> bool {
        LanguageModel::feeds_dflash2_layer_outputs(&self.text)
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

    fn forward_layer_state(
        &self,
        request: &mlxcel_core::cache::LayerStateForward<'_>,
        rows: &mut [&mut [mlxcel_core::cache::LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        LanguageModel::forward_layer_state(&self.text, request, rows)
    }

    fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
        LanguageModel::trim_state(&self.text, seq, excess)
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<mlxcel_core::cache::KVCacheMode>) {
        LanguageModel::set_kv_cache_layer_modes(&self.text, modes);
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<mlxcel_core::cache::KVCacheMode>> {
        LanguageModel::kv_cache_layer_modes(&self.text)
    }

    /// The text model owns the KV caches; forward what it stores (#2790).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        LanguageModel::kv_cache_storage_modes(&self.text)
    }

    fn supports_batching(&self) -> bool {
        LanguageModel::supports_batching(&self.text)
    }

    fn supports_padded_prefill(&self) -> bool {
        LanguageModel::supports_padded_prefill(&self.text)
    }

    fn supports_maskless_padded_prefill(&self) -> bool {
        LanguageModel::supports_maskless_padded_prefill(&self.text)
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
        // Both single-sequence forwards delegate to the text model unchanged.
        Some(mlxcel_core::generate::last_row_logits_from(
            &self.text,
            input_ids,
            input_embeddings,
            seq_id,
            caches,
            mask,
            last_pos,
        ))
    }

    fn release_sequence_state(&self, caches: &mut [KVCache]) {
        LanguageModel::release_sequence_state(&self.text, caches);
    }

    fn supports_snapshot_reuse(&self) -> bool {
        LanguageModel::supports_snapshot_reuse(&self.text)
    }

    fn snapshot_sequence_state(
        &self,
        seq_id: SequenceId,
        token_len: usize,
    ) -> Option<ModelStateSnapshot> {
        LanguageModel::snapshot_sequence_state(&self.text, seq_id, token_len)
    }

    fn restore_sequence_state(
        &self,
        seq_id: SequenceId,
        snapshot: &ModelStateSnapshot,
    ) -> Result<(), String> {
        LanguageModel::restore_sequence_state(&self.text, seq_id, snapshot)
    }

    fn sync_sequence_storage(
        &self,
        seq_id: SequenceId,
        cache_pool: &mut CachePool,
    ) -> Result<(), String> {
        LanguageModel::sync_sequence_storage(&self.text, seq_id, cache_pool)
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
}

/// DFlash target adapter for text-only requests on the Muse Glimmer VLM
/// checkpoint (issue #1343). Vision is fully prefilled before a verify
/// round could start and the burst declines multimodal requests, so every
/// hook delegates to the text decoder.
///
/// Used by: the server DFlash burst.
impl SpeculativeTarget for MuseGlimmerVlmModel {
    type Cache = crate::models::muse_glimmer::MuseCache;
    type VerifyOut = crate::models::muse_glimmer::VerifyOutput;

    fn capture_layer_ids(&self) -> &[usize] {
        SpeculativeTarget::capture_layer_ids(&self.text)
    }

    fn verify_forward(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
    ) -> Self::VerifyOut {
        SpeculativeTarget::verify_forward(&self.text, verify_input, caches)
    }

    fn verify_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        SpeculativeTarget::verify_forward_with_capture_layers(
            &self.text,
            verify_input,
            caches,
            capture_layer_ids,
        )
    }

    fn prefill_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        SpeculativeTarget::prefill_forward_with_capture_layers(
            &self.text,
            verify_input,
            caches,
            capture_layer_ids,
        )
    }

    fn adapts_over_probed_widths(&self) -> bool {
        SpeculativeTarget::adapts_over_probed_widths(&self.text)
    }

    fn classic_step_forward(
        &self,
        input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
        reproducible: bool,
    ) -> Self::VerifyOut {
        SpeculativeTarget::classic_step_forward(
            &self.text,
            input,
            caches,
            capture_layer_ids,
            reproducible,
        )
    }

    fn rollback_partial(
        &self,
        caches: &mut [Self::Cache],
        verify_out: &Self::VerifyOut,
        accepted: i32,
        block_size: i32,
    ) {
        SpeculativeTarget::rollback_partial(&self.text, caches, verify_out, accepted, block_size);
    }

    fn concat_hidden_for_drafter(&self, verify_out: &Self::VerifyOut) -> UniquePtr<MlxArray> {
        SpeculativeTarget::concat_hidden_for_drafter(&self.text, verify_out)
    }

    fn verify_logits<'a>(&self, verify_out: &'a Self::VerifyOut) -> &'a MlxArray {
        SpeculativeTarget::verify_logits(&self.text, verify_out)
    }
}

/// A window of text-only requests runs on the text wrapper (issue #4260).
impl RowSpeculativeTarget for MuseGlimmerVlmModel {
    fn verify_forward_rows(
        &self,
        input: &MlxArray,
        rows: &mut [&mut [Self::Cache]],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        self.text
            .verify_forward_rows(input, rows, capture_layer_ids)
    }

    fn classic_step_rows(
        &self,
        input: &MlxArray,
        rows: &mut [&mut [Self::Cache]],
        capture_layer_ids: &[usize],
        reproducible: bool,
    ) -> Self::VerifyOut {
        self.text
            .classic_step_rows(input, rows, capture_layer_ids, reproducible)
    }
}
