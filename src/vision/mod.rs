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

//! Vision model support for mlxcel
//!
//! Provides modular vision functionality that layers on top of existing text
//! models. The vision stack is intentionally split into:
//!
//! - `processors`: image normalization / tiling / resizing
//! - `encoders`: vision towers
//! - `connectors`: projection into the text hidden space
//! - `merge`: text/vision embedding composition
//!
//! `VisionModule` composes those pieces into one runtime unit that can be
//! attached to any `LanguageModel` through `VisionLanguageModel`.

use anyhow::Result;

#[cfg(test)]
pub(crate) mod addmm_oracle_test_support;
pub mod config;
pub mod connectors;
pub mod dense;
pub mod detection;
pub mod encoders;
pub mod feature_cache;
pub mod image_token_overrides;
pub mod merge;
pub mod processors;
pub(crate) mod weights;

// VLM model implementations
pub mod cohere_compass;
pub mod deepseek_v41_vl;
pub mod deepseek_vl2;
pub mod deepseekocr;
pub mod deepseekocr_2;
pub mod dots_ocr;
pub mod ernie4_5_moe_vl;
pub mod falcon_ocr;
pub mod falcon_ocr_layout;
pub mod gemma3n_per_layer_inputs_state;
pub mod gemma3n_vl;
pub mod gemma4_multimodal_embedder;
pub mod gemma4_per_layer_inputs_state;
#[cfg(test)]
#[path = "gemma4_per_layer_merge_tests.rs"]
mod gemma4_per_layer_merge_tests;
pub mod gemma4_unified;
pub mod gemma4_unified_config;
pub mod gemma4_unified_mask;
pub mod gemma4_vl;
#[cfg(test)]
#[path = "gemma4_vl_bidirectional_tests.rs"]
mod gemma4_vl_bidirectional_tests;
pub mod glm4v;
pub mod glm4v_moe;
pub mod glm5_next;
pub mod glm_ocr;
pub mod got_ocr;
pub mod granite4_vision;
pub mod granite_docling;
pub mod granite_docling_tower;
pub mod granite_vision;
pub mod hunyuan_vl;
pub mod idefics2;
pub mod indic_ocr;
pub mod inkling2_vl;
pub mod inkling_vl;
pub mod internvl;
pub mod jina_vlm;
pub mod kimi_k3_vl;
pub mod kimi_vl;
#[cfg(test)]
mod last_row_logits_vlm2_tests;
#[cfg(test)]
mod last_row_logits_vlm_tests;
pub mod lfm2_vl;
pub mod lfm3_vl;
pub mod llava_onevision;
pub mod llmjp_vl;
#[cfg(test)]
pub(crate) mod llmjp_vl_test_support;
pub mod llmjp_vl_text;
pub mod locateanything;
pub mod mage_vl;
pub mod mage_vl_config;
pub mod mimo_v2_vl;
mod minicpmo_vl;
pub mod minicpmv4_6_vl;
pub(crate) mod minicpmv4_7_rope;
pub mod minimax_m3_vl;
pub mod mllama_image_state;
pub mod mllama_vl;
pub mod molmo2_vl;
pub mod molmo_point_vl;
pub mod molmo_vl;
pub mod moondream2_vl;
pub mod moondream3_vl;
pub mod muse_glimmer_vlm;
pub(crate) mod muse_glimmer_vlm_video;
pub mod nemotron_h_nano_omni_vl;
pub mod oxr_vl;
pub mod paddleocr_vl;
pub mod phi3_vl;
pub mod phi4_siglip_vl;
pub mod phi4mm_vl;
pub mod plamo2_vl;
pub mod plamo2_vl_config;
pub mod qwen2_5_vl;
pub mod qwen2_vl;
pub mod qwen3_5_vl;
pub mod qwen3_omni_moe;
pub mod qwen3_vl;
pub mod qwen3_vl_moe;
pub mod qwen4_exp_vl;
#[cfg(test)]
mod qwen_vl_batched_decode_tests;
pub mod smolvlm;
pub mod step3p7;
pub mod unlimited_ocr;
pub(crate) mod unlimited_ocr_dash;
pub(crate) mod unlimited_ocr_dash_attention;
#[cfg(test)]
pub(crate) mod vlm_family_batched_decode_tests;
#[cfg(test)]
mod wrapper_native_batched_decode_tests;
pub mod youtu_vl;

// Re-export VLM model types
pub use cohere_compass::CohereCompassModel;
pub use deepseek_v41_vl::DeepSeekV41VlModel;
pub use deepseek_vl2::DeepSeekVl2VlModel;
pub use deepseekocr::DeepSeekOcrVlModel;
pub use deepseekocr_2::DeepSeekOcr2VlModel;
pub use dots_ocr::DotsOcrVlModel;
pub use ernie4_5_moe_vl::Ernie45MoeVlModel;
pub use falcon_ocr::FalconOcrVlModel;
pub use gemma3n_vl::Gemma3nVLModel;
pub use gemma4_unified::Gemma4UnifiedModel;
pub use gemma4_vl::Gemma4VLModel;
pub use glm_ocr::GlmOcrModel;
pub use glm4v::Glm4vModel;
pub use glm4v_moe::Glm4vMoeModel;
pub use glm5_next::Glm5NextVLModel;
pub use got_ocr::GotOcrVlModel;
mod nemotron_parse_v35;
pub use granite_docling::GraniteDoclingVlModel;
pub use granite_vision::GraniteVisionVLModel;
pub use granite4_vision::Granite4VisionVLModel;
pub use hunyuan_vl::HunyuanVlModel;
pub use idefics2::Idefics2Model;
pub use inkling_vl::InklingVlModel;
pub use inkling2_vl::Inkling2VlModel;
pub use internvl::InternVLChatVLM;
pub use jina_vlm::JinaVlmModel;
pub use kimi_k3_vl::{KimiK3Projector, KimiK3VLModel};
pub use kimi_vl::{KimiVLModel, KimiVLMultiModalProjector};
pub use lfm2_vl::Lfm2VlModel;
pub use lfm3_vl::Lfm3VlModel;
pub use llava_onevision::LlavaOnevisionVLModel;
pub use llmjp_vl::LlmJpVlModel;
pub use llmjp_vl_text::LlmJpTextModel;
pub use locateanything::{LocateAnythingConnector, LocateAnythingVLM};
pub use mage_vl::MageVlModel;
pub use mimo_v2_vl::MimoV2VlModel;
pub use minicpmo_vl::MiniCPMOVLModel;
pub use minicpmv4_6_vl::MiniCPMV46VLModel;
pub use minimax_m3_vl::MiniMaxM3VlModel;
pub use mllama_vl::MllamaVLModel;
pub use molmo_point_vl::MolmoPointVLModel;
pub use molmo_vl::MolmoVLModel;
pub use molmo2_vl::Molmo2VLModel;
pub use moondream2_vl::Moondream2VLModel;
pub use moondream3_vl::Moondream3VLModel;
pub use muse_glimmer_vlm::MuseGlimmerVlmModel;
pub use nemotron_h_nano_omni_vl::NemotronHNanoOmniVlModel;
pub use nemotron_parse_v35::NemotronParseV35VlModel;
pub use oxr_vl::OxrVlModel;
pub use paddleocr_vl::PaddleOcrVlModel;
pub use phi3_vl::Phi3VLModel;
pub use phi4_siglip_vl::Phi4SigLipVLModel;
pub use phi4mm_vl::Phi4MMVLModel;
pub use plamo2_vl::Plamo2VlModel;
pub use qwen2_5_vl::Qwen25VLModel;
pub use qwen2_vl::Qwen2VLModel;
pub use qwen3_5_vl::Qwen35VLModel;
pub use qwen3_omni_moe::Qwen3OmniMoeModel;
pub use qwen3_vl::Qwen3VLModel;
pub use qwen3_vl_moe::Qwen3VLMoeModel;
pub use qwen4_exp_vl::Qwen4ExpVLModel;
pub use smolvlm::SmolVLMModel;
pub use step3p7::Step3p7VlModel;
pub use unlimited_ocr::UnlimitedOcrVlModel;
pub use youtu_vl::YoutuVLModel;

use crate::LanguageModel;
use connectors::MultiModalConnector;
use encoders::VisionEncoder;
use merge::InputEmbeddings;
use mlxcel_core::cache::KVCacheMode;
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};
use processors::ImageProcessor;

fn require_array_ref<'a>(array: &'a UniquePtr<MlxArray>, label: &str) -> Result<&'a MlxArray> {
    array
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Vision module produced a null {}", label))
}

/// Merge strategy for combining vision and text embeddings
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeStrategy {
    /// Used by: Gemma3 VLM (`loading::vlm_gemma::load_gemma3_vlm`)
    ///
    /// Scales and masked-scatters the image features and returns a 4D
    /// attention mask: causal, plus bidirectional attention inside each
    /// image block, as transformers builds it for Gemma3.
    Gemma3,
    /// Used by: PaliGemma (`loading::vlm_siglip::load_paligemma_vlm`)
    ///
    /// The same merge as `Gemma3`, with a prefix-LM mask: the whole prompt,
    /// image and text, attends bidirectionally at prefill.
    PaliGemma,
    /// Used by: LLaVA, Aya Vision, Pixtral, Mistral3, FastVLM, and the other
    /// `VisionModule` loaders that replace image tokens directly
    ///
    /// LLaVA-style routing replaces image-token positions directly and then
    /// relies on standard causal masking.
    LLaVA,
}

/// Vision module: encodes images and merges with text embeddings
pub struct VisionModule {
    /// Vision tower that produces image hidden states.
    pub encoder: Box<dyn VisionEncoder>,
    /// Projection layer from vision hidden size into text hidden size.
    pub connector: Box<dyn MultiModalConnector>,
    /// Preprocessing policy for raw images before the vision tower.
    pub processor: Box<dyn ImageProcessor>,
    /// Token ID that marks image placeholder positions in the text prompt.
    pub image_token_id: i32,
    /// Padding token used by merge helpers when prompts include image padding.
    pub pad_token_id: i32,
    /// Hidden size expected by the text tower.
    pub hidden_size: usize,
    /// Begin-of-image token ID (0 = no BOI/EOI framing)
    pub boi_token_id: i32,
    /// End-of-image token ID
    pub eoi_token_id: i32,
    /// Number of image tokens per image
    pub mm_tokens_per_image: usize,
    /// Strategy for merging vision and text embeddings
    pub merge_strategy: MergeStrategy,
    /// Whether the tokenizer adds a BOS token before text.
    /// When false (e.g., PaliGemma), image tokens are prepended without BOS.
    /// Used by: PaliGemma (false), all others (true)
    pub has_bos: bool,
    /// Token to insert between image tokens and text when `has_bos` is false.
    /// PaliGemma: BOS(2) between images and text despite add_bos_token=false.
    pub separator_token_id: Option<i32>,
    /// Tokens to append after text.
    /// PaliGemma: newline(108) appended after text prompt.
    pub suffix_tokens: Vec<i32>,
    /// Tokens to insert before each image block during expansion.
    /// Gemma3 VLM: `[108]` (\n\n token) to match Python processor behavior.
    pub block_prefix_tokens: Vec<i32>,
    /// Tokens to insert after each image block during expansion.
    /// Gemma3 VLM: `[108]` (\n\n token) to match Python processor behavior.
    pub block_suffix_tokens: Vec<i32>,
    /// Newline-run token table for fusing the block wrapper with template
    /// newlines (`multimodal::gemma3_vlm_prompt`), probed with the request
    /// tokenizer on the first image request and reused after (issue #2761).
    /// Every loader starts it empty with `OnceLock::new()`.
    pub newline_runs: std::sync::OnceLock<Vec<i32>>,
    /// Dynamic aspect-ratio row-structured layout for Pixtral / Mistral3.
    ///
    /// When `Some`, the model is routed to the Pixtral runtime path
    /// (`VlmRuntimeRef::Pixtral`) which preserves each image's aspect ratio and
    /// emits `[IMG] / [IMG_BREAK] / [IMG_END]` row structure instead of the
    /// fixed-square LLaVA merge. `None` for every other `VisionModule` family.
    pub pixtral_layout: Option<processors::pixtral::PixtralLayout>,
}

impl VisionModule {
    /// Process images and merge with text embeddings.
    ///
    /// Used by: Gemma3, Gemma3n, LLaVA, Aya Vision, PaliGemma, Pixtral,
    /// Mistral3, Qwen2/2.5/3-VL, Phi3V, Molmo2, Llama4
    ///
    /// 1. Get text embeddings from the text model
    /// 2. Encode images through vision encoder
    /// 3. Project vision features to text space
    /// 4. Merge vision and text embeddings at image token positions
    pub fn get_input_embeddings(
        &self,
        text_model: &dyn LanguageModel,
        input_ids: &MlxArray,
        pixel_values: Option<&MlxArray>,
        attention_mask: &MlxArray,
    ) -> Result<InputEmbeddings> {
        // Get text embeddings
        let inputs_embeds = text_model
            .embed_tokens(input_ids)
            .ok_or_else(|| anyhow::anyhow!("Text model must support embed_tokens for VLM"))?;
        let _ = require_array_ref(&inputs_embeds, "text embedding buffer")?;

        let Some(pixel_values) = pixel_values else {
            return Ok(InputEmbeddings {
                inputs_embeds,
                attention_mask_4d: None,
            });
        };

        // Get dtype of text embeddings for casting
        let embed_dtype = mlxcel_core::array_dtype(&inputs_embeds);

        // Vision encoders use channels-last tensors. Most image processors emit
        // channels-first `[B, C, H, W]`, so we normalize the layout here once.
        let pv_shape = mlxcel_core::array_shape(pixel_values);
        let pv = if pv_shape.len() == 4 && pv_shape[1] <= 4 {
            let transposed = mlxcel_core::transpose_axes(pixel_values, &[0, 2, 3, 1]);
            mlxcel_core::astype(&transposed, embed_dtype)
        } else {
            mlxcel_core::astype(pixel_values, embed_dtype)
        };

        // Encode images
        let encoder_output = self.encoder.forward(&pv);

        // Project to text embedding space
        let image_features = self.connector.forward(&encoder_output.hidden_states);

        // Different VLM families make different masking assumptions, so merge
        // strategy selection stays explicit instead of being inferred.
        Ok(match self.merge_strategy {
            MergeStrategy::Gemma3 => merge::prepare_inputs_for_multimodal(
                crate::models::gemma3::embedding_scale(self.hidden_size),
                self.pad_token_id,
                self.image_token_id,
                merge::MultimodalMask::Gemma3ImageBlocks,
                &image_features,
                &inputs_embeds,
                input_ids,
                attention_mask,
            ),
            MergeStrategy::PaliGemma => merge::prepare_inputs_for_multimodal(
                (self.hidden_size as f32).sqrt(),
                self.pad_token_id,
                self.image_token_id,
                merge::MultimodalMask::PrefixLm,
                &image_features,
                &inputs_embeds,
                input_ids,
                attention_mask,
            ),
            MergeStrategy::LLaVA => merge::merge_llava(
                self.image_token_id,
                &image_features,
                &inputs_embeds,
                input_ids,
            ),
        })
    }
}

/// Vision-language model: wraps a text model with a vision module
pub struct VisionLanguageModel {
    /// Underlying text model, already loaded through `LoadedModel`.
    pub text_model: Box<crate::LoadedModel>,
    /// Vision runtime components used to turn images into text-space embeddings.
    pub vision: VisionModule,
}

impl LanguageModel for VisionLanguageModel {
    fn batched_decode_kind(&self) -> mlxcel_core::generate::BatchedDecodeKind {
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

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        self.text_model.embed_tokens(input_ids)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.text_model.make_caches()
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
        self.text_model.eos_token_ids()
    }

    /// Delegated so a VLM whose text backbone selects a RoPE table by position
    /// keeps its prompt-cache reuse regime-aware (#1358).
    fn rope_table_regime(&self, total_prompt_len: usize) -> Option<u8> {
        self.text_model.rope_table_regime(total_prompt_len)
    }

    fn extend_prompt_embeddings(
        &self,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        prompt: &MlxArray,
        generated: &[i32],
    ) -> Option<UniquePtr<MlxArray>> {
        self.text_model
            .extend_prompt_embeddings(seq_id, prompt, generated)
    }

    fn rope_table_threshold(&self) -> Option<usize> {
        self.text_model.rope_table_threshold()
    }

    fn after_prefill(&self) {
        self.text_model.after_prefill()
    }

    fn reset_runtime_state(&self) {
        self.text_model.reset_runtime_state()
    }

    fn trim_state(
        &self,
        seq: Option<mlxcel_core::cache::SequenceId>,
        excess: i32,
    ) -> Result<(), String> {
        self.text_model.trim_state(seq, excess)
    }

    fn supports_decode_lookahead_rewind(&self) -> bool {
        self.text_model.supports_decode_lookahead_rewind()
    }

    fn supports_speculative_verify_rewind(&self) -> bool {
        self.text_model.supports_speculative_verify_rewind()
    }

    fn kv_cache_captures_sequence_state(&self) -> bool {
        self.text_model.kv_cache_captures_sequence_state()
    }

    fn rewind_decode_appends(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        n: i32,
    ) -> Result<(), String> {
        self.text_model.rewind_decode_appends(seq_id, n)
    }

    fn release_sequence_state(&self, caches: &mut [KVCache]) {
        self.text_model.release_sequence_state(caches)
    }

    fn prepare_sequence_state(&self, seq_id: mlxcel_core::cache::SequenceId) {
        self.text_model.prepare_sequence_state(seq_id)
    }

    fn release_sequence_state_by_id(&self, seq_id: mlxcel_core::cache::SequenceId) {
        self.text_model.release_sequence_state_by_id(seq_id)
    }

    /// Exact-prefix snapshot reuse is the text backbone's capability, so this
    /// wrapper answers with the text model's answer (issue #1335).
    ///
    /// The wrapper holds no per-sequence state of its own: [`VisionModule`] is
    /// an encoder, a connector and a processor, all stateless across requests,
    /// and image embeddings are recomputed into the prompt before every
    /// forward. A restored snapshot therefore reconstitutes the whole of what
    /// this model carries between requests.
    ///
    /// A media payload cannot leak across a restore either: the prompt-cache
    /// key folds in the request's multimodal digest, so a text-only turn and
    /// the same tokens with an image land in different buckets.
    ///
    /// Used by: the Gemma 3 and Llama 4 VLM checkpoints, whose text models opt
    /// in, plus any other family behind this wrapper that does.
    fn supports_snapshot_reuse(&self) -> bool {
        self.text_model.supports_snapshot_reuse()
    }

    fn snapshot_sequence_state(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        token_len: usize,
    ) -> Option<mlxcel_core::generate::ModelStateSnapshot> {
        self.text_model.snapshot_sequence_state(seq_id, token_len)
    }

    fn restore_sequence_state(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
    ) -> Result<(), String> {
        self.text_model.restore_sequence_state(seq_id, snapshot)
    }

    fn snapshot_truncatable_to(
        &self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        target_len: usize,
    ) -> bool {
        self.text_model
            .snapshot_truncatable_to(snapshot, target_len)
    }

    fn restore_sequence_state_truncated(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        target_len: usize,
    ) -> Result<(), String> {
        self.text_model
            .restore_sequence_state_truncated(seq_id, snapshot, target_len)
    }

    /// Turn-boundary state checkpoints are the text backbone's too (issues
    /// #3047, #3255), for the same reason.
    fn state_checkpoint_from_snapshot(
        &self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
    ) -> Option<mlxcel_core::generate::ModelStateSnapshot> {
        self.text_model.state_checkpoint_from_snapshot(snapshot)
    }

    fn restore_sequence_state_from_checkpoint(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        checkpoint: &mlxcel_core::generate::ModelStateSnapshot,
        donor: &mlxcel_core::generate::ModelStateSnapshot,
    ) -> Result<(), String> {
        self.text_model
            .restore_sequence_state_from_checkpoint(seq_id, checkpoint, donor)
    }

    fn sequence_state_layout(&self) -> mlxcel_core::cache::SequenceStateLayout {
        self.text_model.sequence_state_layout()
    }

    // A scheduler-owned text model keeps its state in the pool entry
    // (issue #3254), so the wrapper forwards the whole surface: the table,
    // the state builder, the snapshot vocabulary and the forward.
    fn layer_state_kinds(&self) -> Option<Vec<mlxcel_core::cache::LayerStateKind>> {
        self.text_model.layer_state_kinds()
    }

    fn supports_paged_sliding_state(&self) -> bool {
        self.text_model.supports_paged_sliding_state()
    }

    fn make_layer_state(&self) -> Option<Vec<mlxcel_core::cache::LayerState>> {
        self.text_model.make_layer_state()
    }

    fn layer_state_snapshot_spec(&self) -> Option<mlxcel_core::cache::LayerStateSnapshotSpec> {
        self.text_model.layer_state_snapshot_spec()
    }

    fn layer_state_paged_lengths(&self, layers: &[mlxcel_core::cache::LayerState]) -> Vec<usize> {
        self.text_model.layer_state_paged_lengths(layers)
    }

    fn forward_layer_state(
        &self,
        request: &mlxcel_core::cache::LayerStateForward<'_>,
        rows: &mut [&mut [mlxcel_core::cache::LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        self.text_model.forward_layer_state(request, rows)
    }

    fn can_snapshot_sequence(&self, seq_id: mlxcel_core::cache::SequenceId) -> bool {
        self.text_model.can_snapshot_sequence(seq_id)
    }

    fn on_layer_state_restored(&self, seq_id: mlxcel_core::cache::SequenceId) {
        self.text_model.on_layer_state_restored(seq_id)
    }

    fn rewind_layer_state(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        layers: &mut [mlxcel_core::cache::LayerState],
        n: i32,
    ) -> Result<(), String> {
        self.text_model.rewind_layer_state(seq_id, layers, n)
    }

    fn rewind_layer_state_decode_appends(
        &self,
        layers: &mut [mlxcel_core::cache::LayerState],
        n: i32,
    ) -> Result<(), String> {
        self.text_model.rewind_layer_state_decode_appends(layers, n)
    }

    fn supports_padded_prefill(&self) -> bool {
        self.text_model.supports_padded_prefill()
    }

    fn supports_maskless_padded_prefill(&self) -> bool {
        self.text_model.supports_maskless_padded_prefill()
    }

    fn supports_batching(&self) -> bool {
        self.text_model.supports_batching()
    }

    fn supports_paged_decode_backend(&self) -> bool {
        self.text_model.supports_paged_decode_backend()
    }

    fn supports_batched_prefill(&self) -> bool {
        self.text_model.supports_batched_prefill()
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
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
        seq_id: Option<mlxcel_core::cache::SequenceId>,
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

    // The three last-logits entry points go to the text model too, so a text
    // model that projects only the sampled row through its LM head (Llama 3,
    // cohere2, gemma4, ...) keeps that saving behind the vision wrapper
    // instead of falling back to the trait default's full-logits slice.
    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.text_model
            .forward_last_logits(input_ids, caches, mask, last_pos)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        self.text_model
            .last_row_logits(input_ids, input_embeddings, seq_id, caches, mask, last_pos)
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.text_model
            .forward_last_logits_with_sequence_id(input_ids, seq_id, caches, mask, last_pos)
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.text_model
            .forward_last_logits_with_embeddings_and_sequence_id(
                input_ids,
                input_embeddings,
                seq_id,
                caches,
                mask,
                last_pos,
            )
    }

    fn sync_sequence_storage(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        cache_pool: &mut mlxcel_core::cache::CachePool,
    ) -> Result<(), String> {
        self.text_model.sync_sequence_storage(seq_id, cache_pool)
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
        seq_ids: Option<&[mlxcel_core::cache::SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.text_model
            .forward_batched_with_ids(input_ids, seq_ids, batch_caches, mask)
    }

    fn forward_batched_last_rows(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[mlxcel_core::cache::SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
        positions: &[usize],
    ) -> Option<Result<UniquePtr<MlxArray>, String>> {
        self.text_model
            .forward_batched_last_rows(input_ids, seq_ids, batch_caches, mask, positions)
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "snapshot_forwarding_tests.rs"]
mod snapshot_forwarding_tests;

#[cfg(test)]
#[path = "moondream3_vl_tests.rs"]
mod moondream3_vl_tests;

#[cfg(test)]
#[path = "moondream2_vl_tests.rs"]
mod moondream2_vl_tests;

#[cfg(test)]
#[path = "deepseekocr_batched_tests.rs"]
mod deepseekocr_batched_tests;
#[cfg(test)]
mod dense_wrapper_batched_decode_tests;
