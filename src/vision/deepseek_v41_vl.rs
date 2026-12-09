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

//! DeepSeek-V4.1 vision-language wrapper.
//!
//! Composes the text decoder ([`DeepSeekV41Model`]), the ViT tower and Aligner
//! ([`super::encoders::deepseek_v41`]), the learned span markers
//! (`image_start`, `image_newline`, `image_end`), and the image processor.
//!
//! Prefill merges each image span in prompt order: the Aligner emits
//! `n_llm_h * n_llm_w` rows in reading order, each row is followed by an
//! `image_newline` row, and the whole run is framed by `image_start` /
//! `image_end`. Every span position carries `image_token_id` in the token
//! stream, so the merged rows are scattered into the positions the mask selects
//! (the shared `masked_scatter` contract).
//!
//! The text decoder reads the image mask from the input ids itself, steering
//! MoE selection to `bias_vl` and closing the engram gate inside image spans.

use mlxcel_core::cache::{CachePool, SequenceId, SequenceStateLayout};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::deepseek_v41::DeepSeekV41Model;
use crate::vision::encoders::deepseek_v41::{DeepSeekV41Aligner, DeepSeekV41Vit};
use crate::vision::merge::{InputEmbeddings, masked_scatter};
use crate::vision::processors::deepseek_v41::{DeepSeekV41Processor, PreparedImage};

/// Reason surfaced when a text-only DeepSeek-V4.1 checkpoint is handed images.
pub(crate) fn missing_vision_tower_message() -> String {
    "The DeepSeek-V4.1 checkpoint has no vision tower weights, so it cannot take an image. Load \
     a VLM pack that ships vision.* and aligner.* tensors (for example \
     mlx-community/DeepSeek-V4.1-Flash-MLX-2bit) or send a text-only prompt."
        .to_string()
}

/// Build the ordered feature rows of one image span: `image_start`, then each
/// Aligner row followed by `image_newline`, then `image_end`.
///
/// `aligner_rows` is `[n_llm_h * n_llm_w, dim]` in reading order. This is the
/// exact order the prompt reserves, so the caller can scatter the result into
/// the span positions.
pub(crate) fn build_span_rows(
    aligner_rows: &MlxArray,
    n_llm_h: i32,
    n_llm_w: i32,
    image_start: &MlxArray,
    image_newline: &MlxArray,
    image_end: &MlxArray,
    dim: i32,
) -> UniquePtr<MlxArray> {
    let (n_llm_h, n_llm_w) = (n_llm_h.max(0), n_llm_w.max(0));
    let capacity = usize::try_from(
        i64::from(n_llm_h)
            .saturating_mul(i64::from(n_llm_w).saturating_add(1))
            .saturating_add(2),
    )
    .unwrap_or(0);
    // A validated plan bounds the span, so this is a no-op for real configs; the
    // clamp keeps an out-of-contract grid from reserving an unbounded vector.
    let mut rows: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(capacity.min(1_048_576));
    rows.push(mlxcel_core::reshape(image_start, &[1, dim]));
    let newline = mlxcel_core::reshape(image_newline, &[1, dim]);
    for row in 0..n_llm_h {
        for col in 0..n_llm_w {
            let index = row * n_llm_w + col;
            rows.push(mlxcel_core::utils::slice_axis(
                aligner_rows,
                0,
                index,
                index + 1,
            ));
        }
        rows.push(mlxcel_core::copy(&newline));
    }
    rows.push(mlxcel_core::reshape(image_end, &[1, dim]));
    let refs: Vec<&MlxArray> = rows.iter().map(|row| row.as_ref().unwrap()).collect();
    mlxcel_core::concatenate_many(&refs, 0)
}

/// DeepSeek-V4.1 multimodal model.
pub struct DeepSeekV41VlModel {
    pub text_model: DeepSeekV41Model,
    pub vision: DeepSeekV41Vit,
    pub aligner: DeepSeekV41Aligner,
    pub image_start: UniquePtr<MlxArray>,
    pub image_end: UniquePtr<MlxArray>,
    pub image_newline: UniquePtr<MlxArray>,
    pub processor: DeepSeekV41Processor,
    pub image_token_id: i32,
    pub eos_token_id: i32,
    pub n_embed: i32,
}

impl DeepSeekV41VlModel {
    /// Merge each image's projected span into the text embeddings.
    ///
    /// `images` must be in prompt order and already carry the grid the
    /// processor planned; every span position in `input_ids` carries
    /// `image_token_id`.
    pub fn input_embeddings(
        &self,
        input_ids: &MlxArray,
        images: &[PreparedImage],
    ) -> Result<InputEmbeddings, String> {
        let d = self.n_embed;
        let base = self.text_model.embed_tokens_forward(input_ids);
        let base_shape = mlxcel_core::array_shape(&base);
        if base_shape[0] != 1 {
            return Err(format!(
                "DeepSeek-V4.1 image merge expects one prompt row, got batch {}",
                base_shape[0]
            ));
        }
        let expected: i64 = images.iter().map(|image| i64::from(image.span_len())).sum();

        let mut spans: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(images.len());
        for image in images {
            let rows = self
                .vision
                .forward(&image.patches, image.n_vit_h, image.n_vit_w);
            let rows = self.aligner.forward(&rows, image.n_vit_h, image.n_vit_w);
            spans.push(build_span_rows(
                &rows,
                image.n_llm_h,
                image.n_llm_w,
                &self.image_start,
                &self.image_newline,
                &self.image_end,
                d,
            ));
        }
        if spans.is_empty() {
            return Ok(InputEmbeddings {
                inputs_embeds: base,
                attention_mask_4d: None,
            });
        }
        let refs: Vec<&MlxArray> = spans.iter().map(|span| span.as_ref().unwrap()).collect();
        let features = mlxcel_core::concatenate_many(&refs, 0);
        let features = mlxcel_core::expand_dims(&features, 0);

        let token = mlxcel_core::from_slice_i32(&[self.image_token_id], &[1]);
        let mask = mlxcel_core::equal(input_ids, &token);
        let selected = mlxcel_core::sum_axis(
            &mlxcel_core::astype(&mask, mlxcel_core::dtype::FLOAT32),
            -1,
            false,
        );
        let selected = mlxcel_core::item_f32(&selected) as i64;
        if selected != expected {
            return Err(format!(
                "DeepSeek-V4.1 prompt has {selected} image-token position(s), but the processor \
                 planned {expected}. The image-token block expansion and the image count disagree."
            ));
        }
        let mask = mlxcel_core::expand_dims(&mask, -1);
        let mask = mlxcel_core::broadcast_to(&mask, &base_shape);
        let merged = masked_scatter(&base, &mask, &features);
        Ok(InputEmbeddings {
            inputs_embeds: merged,
            attention_mask_4d: None,
        })
    }
}

impl LanguageModel for DeepSeekV41VlModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        self.text_model.batched_decode_kind()
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model.forward(input_ids, caches, mask)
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
        self.text_model
            .last_row_logits(input_ids, input_embeddings, seq_id, caches, mask, last_pos)
    }

    fn reset_runtime_state(&self) {
        self.text_model.reset_runtime_state();
    }

    fn sequence_state_layout(&self) -> SequenceStateLayout {
        self.text_model.sequence_state_layout()
    }

    fn prepare_sequence_state(&self, seq_id: SequenceId) {
        self.text_model.prepare_sequence_state(seq_id);
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        self.text_model.release_sequence_state_by_id(seq_id);
    }

    fn sync_sequence_storage(
        &self,
        seq_id: SequenceId,
        cache_pool: &mut CachePool,
    ) -> Result<(), String> {
        self.text_model.sync_sequence_storage(seq_id, cache_pool)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.text_model.make_caches()
    }

    fn num_layers(&self) -> usize {
        self.text_model.num_layers()
    }

    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        self.text_model.kv_cache_storage_modes()
    }

    fn supports_padded_prefill(&self) -> bool {
        false
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        let mut ids = self.text_model.eos_token_ids();
        if !ids.contains(&self.eos_token_id) {
            ids.push(self.eos_token_id);
        }
        ids
    }

    fn output_suppressed_token_ids(&self) -> Vec<i32> {
        // The image span marker must never be sampled during decode.
        vec![self.image_token_id]
    }

    fn deepseek_v41_dspark_binding(
        &self,
    ) -> Option<mlxcel_core::drafter::DeepseekV41DsparkBinding> {
        Some(self.text_model.dspark_binding())
    }
}

/// Text-only DFlash bursts against a V4.1 VLM checkpoint delegate to its text
/// decoder; the image path keeps classic decode (issue #3262).
impl mlxcel_core::drafter::dflash::SpeculativeTarget for DeepSeekV41VlModel {
    type Cache = crate::models::deepseek_v41::V41LayerCache;
    type VerifyOut = crate::models::deepseek_v41::DeepSeekV41VerifyOutput;

    fn capture_layer_ids(&self) -> &[usize] {
        self.text_model.dspark_target_layer_ids()
    }

    fn verify_forward(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
    ) -> Self::VerifyOut {
        mlxcel_core::drafter::dflash::SpeculativeTarget::verify_forward(
            &self.text_model,
            verify_input,
            caches,
        )
    }

    fn verify_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        mlxcel_core::drafter::dflash::SpeculativeTarget::verify_forward_with_capture_layers(
            &self.text_model,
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
        mlxcel_core::drafter::dflash::SpeculativeTarget::prefill_forward_with_capture_layers(
            &self.text_model,
            verify_input,
            caches,
            capture_layer_ids,
        )
    }

    fn rollback_partial(
        &self,
        caches: &mut [Self::Cache],
        verify_out: &Self::VerifyOut,
        accepted: i32,
        block_size: i32,
    ) {
        mlxcel_core::drafter::dflash::SpeculativeTarget::rollback_partial(
            &self.text_model,
            caches,
            verify_out,
            accepted,
            block_size,
        );
    }

    fn exact_at_every_verify_width(&self) -> bool {
        true
    }

    fn concat_hidden_for_drafter(&self, verify_out: &Self::VerifyOut) -> UniquePtr<MlxArray> {
        mlxcel_core::drafter::dflash::SpeculativeTarget::concat_hidden_for_drafter(
            &self.text_model,
            verify_out,
        )
    }

    fn verify_logits<'a>(&self, verify_out: &'a Self::VerifyOut) -> &'a MlxArray {
        &verify_out.logits
    }
}

#[cfg(test)]
#[path = "deepseek_v41_vl_tests.rs"]
mod deepseek_v41_vl_tests;
