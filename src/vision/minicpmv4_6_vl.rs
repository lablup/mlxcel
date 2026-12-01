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

//! MiniCPM-V 4.6, MiniCPM-OCR and canvas-MRoPE MiniCPM-V 4.7 vision-language models.
//!
//! MiniCPM-V 4.6 uses Qwen3.5 (standard 1D RoPE, not Qwen3-VL / MRoPE) as
//! the text backbone.  The vision pipeline is:
//!   SigLIP ViT (27 layers) + VitMerger at layer 6 + post_layernorm + Merger
//!
//! The image embedding preparation reuses the MiniCPM-O prompt/processor
//! infrastructure (same token format: `<image><unk>...<unk></image>`).

use crate::LanguageModel;
use crate::vision::merge::InputEmbeddings;
use crate::vision::{encoders, processors};
use mlxcel_core::cache::SequenceId;
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

pub(crate) enum MiniCPMVProcessor {
    V46(processors::minicpmo::MiniCPMOProcessor),
    V47 {
        processor: processors::minicpm_ocr::MiniCPMOcrProcessor,
        markers: super::minicpmv4_7_rope::CanvasMarkers,
        image_token_id: i32,
        video_token_id: i32,
        merge_factor: usize,
    },
    Ocr(processors::minicpm_ocr::MiniCPMOcrProcessor),
}

pub(crate) struct ImageCrop {
    image_index: usize,
    input: processors::minicpmo::MiniCPMOImageInput,
}

pub struct MiniCPMV46VLModel {
    pub text_model: crate::models::Qwen35Model,
    pub vision_model: encoders::minicpmv4_6::MiniCPMV46VisionModel,
    /// Shared processor for image resizing and normalization.
    /// MiniCPM-V 4.6 uses the same patch-based resizing as MiniCPM-O.
    pub(crate) processor: MiniCPMVProcessor,
    pub eos_token_ids: Vec<i32>,
}

/// Match the floating token lookup result, never the embedding table's packed
/// storage dtype, for both the vision tower input and projected features.
fn cast_for_embedding_merge(value: &MlxArray, inputs_embeds: &MlxArray) -> UniquePtr<MlxArray> {
    mlxcel_core::astype(value, mlxcel_core::array_dtype(inputs_embeds))
}

impl MiniCPMV46VLModel {
    pub(crate) fn prepare_images<E: FnMut(&str, bool) -> Vec<i32>>(
        &self,
        images: &[image::DynamicImage],
        prompt: &str,
        encode: &mut E,
    ) -> anyhow::Result<(Vec<ImageCrop>, crate::minicpmo_prompt::MiniCPMOPromptTokens)> {
        use crate::multimodal::{minicpm_ocr_prompt, minicpmv46_prompt};
        match &self.processor {
            MiniCPMVProcessor::V46(processor) => {
                let crops = processor.preprocess(images);
                let sizes = crops
                    .iter()
                    .map(|crop| self.image_feature_size_for_processed(crop))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(anyhow::Error::msg)?;
                let tokens =
                    minicpmv46_prompt::prepare_minicpmv46_prompt_tokens(prompt, &sizes, encode)
                        .map_err(anyhow::Error::msg)?;
                let crops = crops
                    .into_iter()
                    .enumerate()
                    .map(|(image_index, input)| ImageCrop { image_index, input })
                    .collect();
                Ok((crops, tokens))
            }
            MiniCPMVProcessor::Ocr(processor) | MiniCPMVProcessor::V47 { processor, .. } => {
                let mut crops = Vec::new();
                let mut pages = Vec::new();
                for (image_index, image) in images.iter().enumerate() {
                    let page = processor.preprocess(image)?;
                    let counts = page
                        .crops
                        .iter()
                        .map(|crop| self.image_feature_size_for_processed(crop))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(anyhow::Error::msg)?;
                    pages.push(minicpm_ocr_prompt::PageLayout {
                        grid: page.grid,
                        counts,
                    });
                    crops.extend(
                        page.crops
                            .into_iter()
                            .map(|input| ImageCrop { image_index, input }),
                    );
                }
                let tokens = if let MiniCPMVProcessor::V47 {
                    markers,
                    image_token_id,
                    ..
                } = &self.processor
                {
                    minicpm_ocr_prompt::prepare_v47(
                        prompt,
                        &pages,
                        processor.use_image_id,
                        *image_token_id,
                        *markers,
                        encode,
                    )
                } else {
                    minicpm_ocr_prompt::prepare(prompt, &pages, processor.use_image_id, encode)
                }
                .map_err(anyhow::Error::msg)?;
                Ok((crops, tokens))
            }
        }
    }

    pub(crate) fn uses_canvas(&self) -> bool {
        matches!(self.processor, MiniCPMVProcessor::V47 { .. })
    }

    /// Media preparation precedes server admission. Stage positions in the
    /// same fallback slot as Qwen-VL; admission binds it to the sequence.
    pub(crate) fn prepare_canvas(&self, tokens: &[i32], crops: &[ImageCrop]) -> anyhow::Result<()> {
        if let MiniCPMVProcessor::V47 {
            markers,
            image_token_id,
            video_token_id,
            merge_factor,
            ..
        } = &self.processor
        {
            let modalities = tokens
                .iter()
                .map(|id| {
                    if id == image_token_id {
                        1
                    } else if id == video_token_id {
                        2
                    } else {
                        0
                    }
                })
                .collect::<Vec<_>>();
            let grids = crops
                .iter()
                .map(|crop| crop.input.spatial_shape)
                .collect::<Vec<_>>();
            let (positions, delta) = super::minicpmv4_7_rope::canvas_rope_index(
                tokens,
                &modalities,
                &grids,
                *merge_factor,
                *markers,
            )?;
            self.text_model.set_mrope_state(
                mlxcel_core::from_slice_i32(&positions, &[3, 1, i32::try_from(tokens.len())?]),
                delta,
            );
        }
        Ok(())
    }

    pub fn image_feature_size_for_processed(
        &self,
        processed: &processors::minicpmo::MiniCPMOImageInput,
    ) -> Result<usize, String> {
        self.vision_model
            .output_token_count_for_spatial_shape(processed.spatial_shape)
    }

    pub(crate) fn get_input_embeddings(
        &self,
        input_ids: &MlxArray,
        processed_images: &[ImageCrop],
        image_bounds: &[(usize, usize)],
    ) -> anyhow::Result<InputEmbeddings> {
        let inputs_embeds = self.text_model.get_embed_tokens(input_ids);

        if !matches!(self.processor, MiniCPMVProcessor::V46(_)) {
            anyhow::ensure!(
                processed_images.len() == image_bounds.len(),
                "MiniCPM has {} crops for {} placeholder spans",
                processed_images.len(),
                image_bounds.len()
            );
        }
        if processed_images.is_empty() || image_bounds.is_empty() {
            return Ok(InputEmbeddings {
                inputs_embeds,
                attention_mask_4d: None,
            });
        }

        let hidden_size = mlxcel_core::array_shape(&inputs_embeds)[2];
        let mut segments: Vec<UniquePtr<MlxArray>> = Vec::new();
        let mut previous_end = 0usize;

        for (image_idx, &(start, end)) in image_bounds.iter().enumerate() {
            if start > previous_end {
                let segment = mlxcel_core::slice(
                    &inputs_embeds,
                    &[0, previous_end as i32, 0],
                    &[1, start as i32, hidden_size],
                );
                segments.push(segment);
            }

            if let Some(crop) = processed_images.get(image_idx) {
                let processed = &crop.input;
                let pixel_values = mlxcel_core::from_slice_f32(
                    &processed.pixel_values,
                    &processed.pixel_values_shape,
                );
                let pixel_values = cast_for_embedding_merge(&pixel_values, &inputs_embeds);

                let spatial_shape = processed.spatial_shape;
                // Run the full vision pipeline.
                let vision_tokens = self.vision_model.forward(&pixel_values, spatial_shape);

                // vision_tokens shape: [num_tokens, hidden_size]
                // We need [1, num_tokens, hidden_size] to slice into the embedding.
                let num_tokens = mlxcel_core::array_shape(&vision_tokens)[0];
                let span_len = end.saturating_sub(start);

                // Upstream (minicpmv4_6.py:388-393) raises a ValueError when the
                // emitted vision-token count does not match the reserved
                // placeholder span. We log a warning and clip/zero-pad instead of
                // hard-erroring: the validated 448×448 path produces exactly
                // `span_len` tokens, and a soft fallback avoids aborting otherwise
                // working multi-image / odd-resolution generations. A mismatch
                // here means the processor's `image_feature_size` and the vision
                // pipeline's effective merge geometry disagree.
                if num_tokens != span_len as i32 {
                    anyhow::ensure!(
                        matches!(self.processor, MiniCPMVProcessor::V46(_)),
                        "MiniCPM image {} produced {num_tokens} tokens for a crop span of {span_len}",
                        crop.image_index
                    );
                    tracing::warn!(
                        image_index = image_idx,
                        emitted_vision_tokens = num_tokens,
                        reserved_placeholder_span = span_len,
                        "MiniCPM-V 4.6: vision-token count does not match image \
                         placeholder span; clipping/zero-padding to fit"
                    );
                }

                let use_tokens = num_tokens.min(span_len as i32) as i32;

                if use_tokens > 0 {
                    let clipped = if use_tokens < num_tokens {
                        mlxcel_core::slice(&vision_tokens, &[0, 0], &[use_tokens, hidden_size])
                    } else {
                        mlxcel_core::copy(&vision_tokens)
                    };
                    // Cast to embedding dtype.
                    let clipped = cast_for_embedding_merge(&clipped, &inputs_embeds);
                    // Expand batch dim.
                    let expanded = mlxcel_core::expand_dims(&clipped, 0);
                    segments.push(expanded);
                }

                // Fill any remaining placeholder slots with zeros so the total
                // sequence length stays consistent with what the tokenizer saw.
                let filled = use_tokens as usize;
                if filled < span_len {
                    let pad = mlxcel_core::zeros(
                        &[1, (span_len - filled) as i32, hidden_size],
                        mlxcel_core::array_dtype(&inputs_embeds),
                    );
                    segments.push(pad);
                }
            }

            previous_end = end;
        }

        let total_len = mlxcel_core::array_shape(input_ids)[1] as usize;
        if previous_end < total_len {
            let tail = mlxcel_core::slice(
                &inputs_embeds,
                &[0, previous_end as i32, 0],
                &[1, total_len as i32, hidden_size],
            );
            segments.push(tail);
        }

        let final_embeds = if segments.is_empty() {
            inputs_embeds
        } else {
            encoders::minicpmo::concat_arrays(&segments, 1)
        };

        Ok(InputEmbeddings {
            inputs_embeds: final_embeds,
            attention_mask_4d: None,
        })
    }
}

impl LanguageModel for MiniCPMV46VLModel {
    // The wrapper's single-sequence forwards add nothing to the text model's,
    // so the prefill takes the text model's last-row projection (#3070).
    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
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

    fn batched_decode_kind(&self) -> mlxcel_core::generate::BatchedDecodeKind {
        self.text_model.batched_decode_kind()
    }

    /// Delegated, not defaulted: the trait's default is `true` and the
    /// Qwen 3.5 backbone answers `false`, because it is a hybrid whose
    /// GatedDeltaNet layers carry a recurrent state. Tile-aligned padded
    /// prefill appends up to 31 pad positions, and while the causal mask and
    /// `trim_caches_to_actual_len` undo their effect on the KV caches, a
    /// recurrent state that has already absorbed them cannot be rewound. A
    /// wrapper that inherits the default silently re-enables an optimization
    /// its own backbone disabled for correctness, which is what this fixes
    /// (#1201): on Neural Accelerator hardware a text-only run through this
    /// wrapper produced different greedy output than the same prompt padded
    /// to a tile boundary.
    fn supports_padded_prefill(&self) -> bool {
        mlxcel_core::generate::LanguageModel::supports_padded_prefill(&self.text_model)
    }

    /// Delegated for the same reason as [`Self::supports_padded_prefill`]:
    /// the maskless variant is only consulted once padding is allowed, but
    /// leaving it defaulted would put the two predicates on different
    /// sources of truth.
    fn supports_maskless_padded_prefill(&self) -> bool {
        mlxcel_core::generate::LanguageModel::supports_maskless_padded_prefill(&self.text_model)
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model.forward_impl(input_ids, None, caches, mask)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model
            .forward_impl(input_ids, input_embeddings, caches, mask)
    }

    // ── Qwen3.5 model-owned sequence-state forwarding ───────────────────────
    //
    // Qwen3.5 is a hybrid model (GatedDelta linear + full attention) that
    // keeps per-sequence recurrent state INSIDE the text model and ignores
    // the external KVCache for the linear layers. Every one of these methods
    // must be forwarded to `self.text_model`; inheriting the `LanguageModel`
    // trait defaults would yield the wrong cache layout, collide concurrent
    // sequences, and leave stale recurrent state across `generate` calls.
    // Mirrors `Qwen35VLModel` (see `qwen3_5_vl.rs`). The vision embeddings are
    // injected via `forward_with_embeddings_and_sequence_id`'s
    // `input_embeddings` argument exactly as in the non-seq-id path.

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        mlxcel_core::generate::LanguageModel::forward_with_sequence_id(
            &self.text_model,
            input_ids,
            seq_id,
            caches,
            mask,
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
        mlxcel_core::generate::LanguageModel::forward_with_embeddings_and_sequence_id(
            &self.text_model,
            input_ids,
            input_embeddings,
            seq_id,
            caches,
            mask,
        )
    }

    fn prepare_sequence_state(&self, seq_id: SequenceId) {
        mlxcel_core::generate::LanguageModel::prepare_sequence_state(&self.text_model, seq_id);
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        mlxcel_core::generate::LanguageModel::release_sequence_state_by_id(
            &self.text_model,
            seq_id,
        );
    }

    fn reset_runtime_state(&self) {
        mlxcel_core::generate::LanguageModel::reset_runtime_state(&self.text_model);
    }

    fn sequence_state_layout(&self) -> mlxcel_core::cache::SequenceStateLayout {
        mlxcel_core::generate::LanguageModel::sequence_state_layout(&self.text_model)
    }

    // The text model's state is scheduler-owned (issue #3254), so the
    // wrapper forwards the whole surface: the table, the state builder, the
    // snapshot vocabulary and the forward.
    fn layer_state_kinds(&self) -> Option<Vec<mlxcel_core::cache::LayerStateKind>> {
        mlxcel_core::generate::LanguageModel::layer_state_kinds(&self.text_model)
    }

    fn make_layer_state(&self) -> Option<Vec<mlxcel_core::cache::LayerState>> {
        mlxcel_core::generate::LanguageModel::make_layer_state(&self.text_model)
    }

    fn layer_state_snapshot_spec(&self) -> Option<mlxcel_core::cache::LayerStateSnapshotSpec> {
        mlxcel_core::generate::LanguageModel::layer_state_snapshot_spec(&self.text_model)
    }

    fn forward_layer_state(
        &self,
        request: &mlxcel_core::cache::LayerStateForward<'_>,
        rows: &mut [&mut [mlxcel_core::cache::LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        mlxcel_core::generate::LanguageModel::forward_layer_state(&self.text_model, request, rows)
    }

    fn supports_batching(&self) -> bool {
        mlxcel_core::generate::LanguageModel::supports_batching(&self.text_model)
    }

    // The Qwen 3.5 backbone reuses prompts only through model-state
    // snapshots (its GatedDeltaNet state cannot come from the KV trie).
    // Without these three forwards the wrapper answered the trait defaults,
    // so the scheduler never stored a snapshot and every turn of a
    // conversation re-prefilled from zero. Mirrors `Qwen35VLModel`.
    fn supports_snapshot_reuse(&self) -> bool {
        mlxcel_core::generate::LanguageModel::supports_snapshot_reuse(&self.text_model)
    }

    fn snapshot_sequence_state(
        &self,
        seq_id: SequenceId,
        token_len: usize,
    ) -> Option<mlxcel_core::generate::ModelStateSnapshot> {
        mlxcel_core::generate::LanguageModel::snapshot_sequence_state(
            &self.text_model,
            seq_id,
            token_len,
        )
    }

    fn restore_sequence_state(
        &self,
        seq_id: SequenceId,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
    ) -> Result<(), String> {
        mlxcel_core::generate::LanguageModel::restore_sequence_state(
            &self.text_model,
            seq_id,
            snapshot,
        )
    }

    fn state_checkpoint_from_snapshot(
        &self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
    ) -> Option<mlxcel_core::generate::ModelStateSnapshot> {
        mlxcel_core::generate::LanguageModel::state_checkpoint_from_snapshot(
            &self.text_model,
            snapshot,
        )
    }

    fn restore_sequence_state_from_checkpoint(
        &self,
        seq_id: SequenceId,
        checkpoint: &mlxcel_core::generate::ModelStateSnapshot,
        donor: &mlxcel_core::generate::ModelStateSnapshot,
    ) -> Result<(), String> {
        mlxcel_core::generate::LanguageModel::restore_sequence_state_from_checkpoint(
            &self.text_model,
            seq_id,
            checkpoint,
            donor,
        )
    }

    fn supports_batched_prefill(&self) -> bool {
        mlxcel_core::generate::LanguageModel::supports_batched_prefill(&self.text_model)
    }

    fn supports_paged_decode_backend(&self) -> bool {
        mlxcel_core::generate::LanguageModel::supports_paged_decode_backend(&self.text_model)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        mlxcel_core::generate::LanguageModel::forward_batched_with_ids(
            &self.text_model,
            input_ids,
            seq_ids,
            batch_caches,
            mask,
        )
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.text_model.get_embed_tokens(input_ids))
    }

    /// Delegate to the inner text model so a DFlash drafter can lazy-bind the
    /// Qwen3.5 embedding table even when the target is the VLM-wrapped
    /// checkpoint. Token embedding always lives on the text model — the
    /// vision tower owns no token embedding. Mirrors `Qwen35VLModel`.
    fn embed_tokens_module(&self) -> Option<mlxcel_core::layers::UnifiedEmbedding> {
        mlxcel_core::generate::LanguageModel::embed_tokens_module(&self.text_model)
    }

    fn lm_head_module(&self) -> Option<mlxcel_core::layers::UnifiedLinear> {
        mlxcel_core::generate::LanguageModel::lm_head_module(&self.text_model)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.text_model.make_caches()
    }

    fn num_layers(&self) -> usize {
        self.text_model.num_layers()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}

#[cfg(test)]
#[path = "minicpmv4_7_vl_tests.rs"]
mod tests;
