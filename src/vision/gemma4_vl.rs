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

//! Gemma4 Vision-Language Model (with optional audio support).
//!
//! Used by: Gemma4 VLM

use super::feature_cache::{CacheKey, SingleArrayFeatures, VisionFeatureCache};
use super::gemma4_multimodal_embedder::{Gemma4MultimodalEmbedder, masked_scatter};
use super::gemma4_per_layer_inputs_state::Gemma4PerLayerInputsState;
use super::{encoders, merge, processors};
use crate::LanguageModel;
use crate::audio;
use crate::multimodal::batched_dispatch::forward_batched_with_seq_ids_dispatch;
use mlxcel_core::cache::{KVCacheMode, SequenceId, SequenceStateLayout};
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

pub struct Gemma4VLModel {
    pub text_model: crate::models::Gemma4Wrapper,
    pub vision_tower: encoders::gemma4::Gemma4VisionModel,
    pub embed_vision: Gemma4MultimodalEmbedder,
    pub processor: processors::gemma4::Gemma4Processor,
    pub image_token_id: i32,
    pub boi_token_id: i32,
    pub eoi_token_id: i32,
    pub audio_tower: Option<audio::AudioEncoder>,
    pub embed_audio: Option<Gemma4MultimodalEmbedder>,
    pub audio_token_id: i32,
    pub boa_token_id: i32,
    pub eoa_token_id: i32,
    /// Mel front-end config for the Conformer audio tower. Populated from the
    /// checkpoint's `processor_config.json` `feature_extractor` block when
    /// present; reference defaults otherwise.
    pub audio_extractor_config: audio::AudioFeatureExtractorConfig,
    /// Per-`SequenceId` storage for projected `per_layer_inputs`
    /// Mirrors `MRopeState`.
    per_layer_inputs_state: Gemma4PerLayerInputsState,
    /// Whether the checkpoint declares `use_bidirectional_attention:
    /// "vision"` (31B, 26B-A4B): each image span then attends
    /// bidirectionally within itself during prefill (issue #4273).
    use_bidirectional_vision: bool,
    _weight_backing: crate::models::Gemma4WeightBacking,
}

impl Gemma4VLModel {
    pub fn new(
        text_model: crate::models::Gemma4Wrapper,
        vision_tower: encoders::gemma4::Gemma4VisionModel,
        embed_vision: Gemma4MultimodalEmbedder,
        processor: processors::gemma4::Gemma4Processor,
        image_token_id: i32,
        boi_token_id: i32,
        eoi_token_id: i32,
    ) -> Self {
        let use_bidirectional_vision = text_model
            .text_config()
            .uses_bidirectional_vision_attention();
        Self {
            text_model,
            vision_tower,
            embed_vision,
            processor,
            image_token_id,
            boi_token_id,
            eoi_token_id,
            audio_tower: None,
            embed_audio: None,
            audio_token_id: 258_881,
            boa_token_id: 256_000,
            eoa_token_id: 258_883,
            audio_extractor_config: audio::AudioFeatureExtractorConfig::default(),
            per_layer_inputs_state: Gemma4PerLayerInputsState::new(),
            use_bidirectional_vision,
            _weight_backing: crate::models::Gemma4WeightBacking::default(),
        }
    }

    /// Per-position image block ids for the bidirectional overlay during an
    /// embeddings-driven prefill, or `None` when the checkpoint is causal or
    /// the prompt holds no image token. Shares the Gemma 4 Unified derivation
    /// ([`super::gemma4_unified_mask::vision_block_ids_array`]). Video frames are
    /// merged through `image_token_id` placeholders on this path, so each
    /// frame is its own block.
    fn block_ids_array_for(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        if !self.use_bidirectional_vision {
            return None;
        }
        super::gemma4_unified_mask::vision_block_ids_array(
            input_ids,
            self.image_token_id,
            self.image_token_id,
        )
    }

    pub(crate) fn set_weight_backing(
        &mut self,
        weight_backing: crate::models::Gemma4WeightBacking,
    ) {
        self._weight_backing = weight_backing;
    }

    /// Set audio tower and embedder for audio-capable models.
    pub fn set_audio(
        &mut self,
        audio_tower: audio::AudioEncoder,
        embed_audio: Gemma4MultimodalEmbedder,
        audio_token_id: i32,
        boa_token_id: i32,
        eoa_token_id: i32,
    ) {
        self.audio_tower = Some(audio_tower);
        self.embed_audio = Some(embed_audio);
        self.audio_token_id = audio_token_id;
        self.boa_token_id = boa_token_id;
        self.eoa_token_id = eoa_token_id;
    }

    pub fn get_input_embeddings(
        &self,
        input_ids: &MlxArray,
        images: &[processors::gemma4::Gemma4ImageInput],
    ) -> merge::InputEmbeddings {
        // Vision-only path: no audio features, so the fallible audio-encoder
        // branch in `..._and_cache` is never reached and the result is always
        // `Ok` (vision patch-embed conv shapes are config-fixed, not in scope).
        self.get_input_embeddings_with_audio_and_cache(input_ids, images, None, None, None, None)
            .expect("Gemma4 vision-only embeddings are infallible (no audio path)")
    }

    /// Compute input embeddings from video features.
    ///
    /// Each [`processors::gemma4::Gemma4VideoFeatures`] supplies one
    /// `[1, 3, H, W]` tensor per sampled frame. We reuse the existing
    /// vision tower + multimodal projector by flattening every video's
    /// frames into a single sequence of [`processors::gemma4::Gemma4ImageInput`]s
    /// and dispatching to the per-image embedding path. Optional
    /// `images` are concatenated *before* video frames so callers that
    /// mix images and videos in the same prompt see image features
    /// merged first.
    ///
    /// The Gemma 4 chat template emits a sequence of
    /// `boi + image_token*N + eoi` blocks for each frame; the
    /// `image_token_id`-driven `merge::merge_llava` step then scatters
    /// per-frame features into those token slots.
    pub fn get_input_embeddings_with_videos(
        &self,
        input_ids: &MlxArray,
        images: &[processors::gemma4::Gemma4ImageInput],
        videos: &[processors::gemma4::Gemma4VideoFeatures],
    ) -> merge::InputEmbeddings {
        if videos.is_empty() {
            // No audio features here, so the fallible audio-encoder branch is
            // never reached and the result is always `Ok`.
            return self
                .get_input_embeddings_with_audio_and_cache(
                    input_ids, images, None, None, None, None,
                )
                .expect("Gemma4 video/vision embeddings are infallible (no audio path)");
        }

        // Lower videos to per-frame Gemma4ImageInput entries so the
        // existing per-image path handles them. Each frame becomes its
        // own (1, 3, H, W) tensor that the vision tower runs
        // independently — matches the per-frame execution in upstream
        // mlx-vlm.
        let total_frames: usize = videos.iter().map(|v| v.num_frames()).sum();
        let mut combined: Vec<processors::gemma4::Gemma4ImageInput> =
            Vec::with_capacity(images.len() + total_frames);
        for image in images {
            combined.push(processors::gemma4::Gemma4ImageInput {
                pixel_values: mlxcel_core::copy(image.pixel_values.as_ref().unwrap()),
                patch_grid: image.patch_grid,
                num_soft_tokens: image.num_soft_tokens,
            });
        }
        for video in videos {
            for frame in &video.frames {
                combined.push(processors::gemma4::Gemma4ImageInput {
                    pixel_values: mlxcel_core::copy(frame.pixel_values.as_ref().unwrap()),
                    patch_grid: frame.patch_grid,
                    num_soft_tokens: frame.num_soft_tokens,
                });
            }
        }
        // No audio features here, so the fallible audio-encoder branch is never
        // reached and the result is always `Ok`.
        self.get_input_embeddings_with_audio_and_cache(input_ids, &combined, None, None, None, None)
            .expect("Gemma4 video/vision embeddings are infallible (no audio path)")
    }

    /// Compute input embeddings with both vision and audio features.
    ///
    /// Returns `Err` when the Conformer audio encoder hits a data-dependent
    /// conv shape fault, so the caller can fail the one request instead of
    /// aborting the process.
    pub fn get_input_embeddings_with_audio(
        &self,
        input_ids: &MlxArray,
        images: &[processors::gemma4::Gemma4ImageInput],
        audio_features: Option<&MlxArray>,
        audio_mask: Option<&MlxArray>,
    ) -> Result<merge::InputEmbeddings, String> {
        self.get_input_embeddings_with_audio_and_cache(
            input_ids,
            images,
            audio_features,
            audio_mask,
            None,
            None,
        )
    }

    /// Compute input embeddings with an optional per-image vision feature cache.
    ///
    /// `image_keys` — when `Some(..)`, must have the same length as `images`.
    /// Each entry is the [`CacheKey`] to look up for that image. `None` entries
    /// skip the cache and always run the vision tower.
    ///
    /// `vision_cache` — when `Some(..)`, provides shared storage for post-
    /// projection image features. The cache is a no-op when disabled (its
    /// `max_size == 0`); see [`VisionFeatureCache`] for LRU semantics.
    ///
    /// Cache hits short-circuit both `self.vision_tower.forward(...)` and
    /// `self.embed_vision.forward(...)`. On miss, the freshly-computed features
    /// are inserted before merging.
    pub fn get_input_embeddings_with_audio_and_cache(
        &self,
        input_ids: &MlxArray,
        images: &[processors::gemma4::Gemma4ImageInput],
        audio_features: Option<&MlxArray>,
        audio_mask: Option<&MlxArray>,
        image_keys: Option<&[Option<CacheKey>]>,
        vision_cache: Option<&std::sync::Mutex<VisionFeatureCache<SingleArrayFeatures>>>,
    ) -> Result<merge::InputEmbeddings, String> {
        // Apply the `sqrt(hidden_size)` embed scale to the text embeddings
        // once, up front. Vision features (produced by `self.embed_vision`)
        // and audio features (produced by `self.embed_audio`) are already in
        // the language-model embedding space, so they must NOT be scaled
        // again. `Gemma4TextModel::forward` detects that we are passing
        // `input_embeddings` and skips its own embed scale to avoid
        // double-scaling the text tokens..
        let inputs_embeds = self.text_model.input_embeddings(input_ids);
        let inputs_embeds = mlxcel_core::multiply_scalar(
            &inputs_embeds,
            (self.text_model.hidden_size() as f32).sqrt(),
        );

        // Token part of the per-layer inputs: the id lookup masks out both
        // image and audio tokens (placeholder -> id 0). The context projection
        // is not applied here: the text model's forward projects the merged
        // embeddings it is handed and adds this tensor, like transformers and
        // mlx-vlm. Projecting here as well would count the projection twice.
        let image_token = mlxcel_core::from_slice_i32(&[self.image_token_id], &[1]);
        let is_image = mlxcel_core::equal(input_ids, &image_token);

        let is_multimodal = if self.audio_tower.is_some() {
            let audio_token = mlxcel_core::from_slice_i32(&[self.audio_token_id], &[1]);
            let is_audio = mlxcel_core::equal(input_ids, &audio_token);
            mlxcel_core::logical_or(&is_image, &is_audio)
        } else {
            is_image
        };

        let zero_ids = mlxcel_core::zeros_like(input_ids);
        let per_layer_token_ids = mlxcel_core::where_cond(&is_multimodal, &zero_ids, input_ids);
        let per_layer_inputs = self.text_model.get_per_layer_inputs(&per_layer_token_ids);

        // Vision features — consult the per-image cache first when enabled.
        //
        // Cache semantics: `image_keys[i] == Some(key)` plus a non-None
        // `vision_cache` triggers a lookup; on hit we skip the vision tower
        // and the multimodal embedder. On miss we run both, then insert the
        // result so the next turn that ships the same image can reuse it.
        let mut image_features = Vec::with_capacity(images.len());
        for (idx, image) in images.iter().enumerate() {
            let cache_key = image_keys
                .and_then(|keys| keys.get(idx))
                .and_then(|k| k.as_ref());

            // Try cache hit when both a key and a cache were provided.
            if let (Some(key), Some(cache)) = (cache_key, vision_cache)
                && let Ok(mut guard) = cache.lock()
                && let Some(cached) = guard.get(key)
            {
                image_features.push(cached.features);
                continue;
            }

            let features = self
                .vision_tower
                .forward(image.pixel_values.as_ref().unwrap(), image.patch_grid);
            let features = self.embed_vision.forward(&features);

            // Populate the cache on miss. We store a deep copy so the
            // returned `features` remains free for the merge path below.
            if let (Some(key), Some(cache)) = (cache_key, vision_cache) {
                // Materialize before hashing/storing; the cache must hold a
                // stable tensor rather than a deferred graph node.
                mlxcel_core::eval(&features);
                let snapshot =
                    SingleArrayFeatures::new(mlxcel_core::copy(features.as_ref().unwrap()));
                if let Ok(mut guard) = cache.lock() {
                    guard.put(key.clone(), &snapshot);
                }
            }

            image_features.push(features);
        }

        let mut result_embeds = if !image_features.is_empty() {
            let image_features_merged = if image_features.len() == 1 {
                mlxcel_core::astype(
                    image_features[0].as_ref().unwrap(),
                    mlxcel_core::array_dtype(&inputs_embeds),
                )
            } else {
                let merged = crate::vision::encoders::qwen2_vl::concat_many(&image_features, 1);
                mlxcel_core::astype(&merged, mlxcel_core::array_dtype(&inputs_embeds))
            };

            merge::merge_llava(
                self.image_token_id,
                &image_features_merged,
                &inputs_embeds,
                input_ids,
            )
        } else {
            merge::InputEmbeddings {
                inputs_embeds: mlxcel_core::copy(&inputs_embeds),
                attention_mask_4d: None,
            }
        };

        // Audio features
        if let (Some(audio_tower), Some(embed_audio), Some(audio_feat)) =
            (&self.audio_tower, &self.embed_audio, audio_features)
        {
            let audio_mel_mask = audio_mask.map_or_else(
                || {
                    let shape = mlxcel_core::array_shape(audio_feat);
                    mlxcel_core::zeros(&[shape[0], shape[1]], mlxcel_core::dtype::BOOL)
                },
                mlxcel_core::copy,
            );

            // The Conformer audio encoder runs data-dependent conv ops whose
            // shapes derive from the runtime audio length. A conv shape fault
            // there surfaces as a recoverable `Err` (rather than a process
            // abort) and is propagated to the caller as a per-request error.
            let (audio_encodings, _) = audio_tower.forward(audio_feat, &audio_mel_mask)?;
            let audio_encodings = embed_audio.forward(&audio_encodings);
            crate::audio::encoder_probe_dump("embed_audio_out", &audio_encodings);

            let current_embeds = &result_embeds.inputs_embeds;
            let audio_encodings =
                mlxcel_core::astype(&audio_encodings, mlxcel_core::array_dtype(current_embeds));

            // masked_scatter: replace audio token positions with audio encodings
            let audio_token_arr = mlxcel_core::from_slice_i32(&[self.audio_token_id], &[1]);
            let audio_token_mask = mlxcel_core::equal(input_ids, &audio_token_arr);
            let audio_mask_expanded = mlxcel_core::expand_dims(&audio_token_mask, -1);
            let audio_mask_expanded = mlxcel_core::broadcast_to(
                &audio_mask_expanded,
                &mlxcel_core::array_shape(current_embeds),
            );

            let scattered = masked_scatter(current_embeds, &audio_mask_expanded, &audio_encodings);
            result_embeds.inputs_embeds = scattered;
        }

        // park the token part of the per-layer inputs in the
        // container's fallback slot. The scheduler binds it to a
        // `SequenceId` right after `prepare_request_vlm_embeddings`
        // returns; legacy CLI/single-row callers consume it via
        // `take_fallback` on the next prefill.
        self.per_layer_inputs_state.set_fallback(per_layer_inputs);
        Ok(result_embeds)
    }

    // -- Per-sequence per_layer_inputs --------------------
    //
    // These thin wrappers route through `Gemma4PerLayerInputsState`. The
    // scheduler calls them via `LoadedModel::*` capability helpers (see
    // `loaded_model_capabilities.rs`) right after
    // `prepare_request_vlm_embeddings` so a burst of Gemma 4 VLM
    // requests cannot have one row's prefill consume another row's
    // tensor. Mirrors the Qwen MRoPE binding flow.

    /// Drain the container's fallback slot into the per-`SequenceId`
    /// map under `seq_id`. No-op when the slot is empty (E1B variant
    /// or text-only request).
    pub fn bind_per_layer_inputs_to_sequence(&self, seq_id: SequenceId) {
        self.per_layer_inputs_state
            .bind_fallback_to_sequence(seq_id);
    }

    /// Drop the fallback slot without binding it (admission abort after
    /// media preparation, issue #2625).
    pub fn clear_per_layer_inputs_fallback(&self) {
        self.per_layer_inputs_state.clear_fallback();
    }

    /// Drop a sequence's stored `per_layer_inputs`. Called from
    /// [`Self::release_sequence_state_by_id`] so the map drains in
    /// step with the scheduler's per-sequence cache cleanup.
    pub fn release_per_layer_inputs(&self, seq_id: SequenceId) {
        self.per_layer_inputs_state.release_sequence(seq_id);
    }

    /// Take a sequence's tensor out of the map without dropping the
    /// `UniquePtr`. Used by the scheduler's preemption path so the
    /// tensor can be carried across the eviction (which releases the
    /// old sequence id) and reinstalled under the freshly allocated
    /// id with [`Self::install_per_layer_inputs_for_sequence`].
    pub fn take_per_layer_inputs_for_sequence(
        &self,
        seq_id: SequenceId,
    ) -> Option<UniquePtr<MlxArray>> {
        self.per_layer_inputs_state.take_for_sequence(seq_id)
    }

    /// Re-install a previously taken tensor under `seq_id`. No-op
    /// when the snapshot is `None`.
    pub fn install_per_layer_inputs_for_sequence(
        &self,
        seq_id: SequenceId,
        snapshot: Option<UniquePtr<MlxArray>>,
    ) {
        if let Some(value) = snapshot {
            self.per_layer_inputs_state.bind_for_sequence(seq_id, value);
        }
    }

    // -- Gemma 4 MTP speculative-decoding hooks --------------
    //
    // These pass-through methods give the future MTP drafter /
    // generator the same opt-in sink + rollback surface on the
    // VLM-wrapped Gemma 4 path as on the text-only path. The multimodal
    // prefill (image / audio merge into the input embeddings) is unchanged —
    // speculative decoding kicks in only AFTER the prefill tail, at which
    // point the rotating + dense KV caches owned by the inner
    // `Gemma4Wrapper` are the sole state the MTP loop touches. The vision
    // tower and `per_layer_inputs_state` do not participate.

    /// Sink-aware forward for the VLM-wrapped Gemma 4 text model.
    ///
    /// Delegates to [`crate::models::Gemma4Wrapper::forward_with_speculative_sinks`]
    /// on the inner text model. The caller is responsible for routing the
    /// VLM prefill through the existing
    /// [`LanguageModel::forward_with_embeddings_and_sequence_id`] path
    /// FIRST (which merges vision / audio features into `inputs_embeds`);
    /// subsequent speculative decode steps consume `input_ids` only and
    /// must pass `input_embeddings = None` exactly like the text-only
    /// case. Mirrors the `gemma4_vl.py` __call__ → text_model.__call__
    /// flow in https://github.com/Blaizzy/mlx-vlm.
    ///
    /// Used by: future Gemma 4 VLM MTP consumer.
    ///
    /// `per_row_valid_end` (issue #163) is threaded into the inner text model's
    /// batched-verify tail exclusion; this seq-id delegation passes it through.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_speculative_sinks(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
        mask: Option<&MlxArray>,
        state: Option<&mut [mlxcel_core::cache::LayerState]>,
        capture_layer_ids: Option<&[usize]>,
        sinks: Option<&mut crate::models::Gemma4SpeculativeSinks>,
        per_row_valid_end: Option<&[i32]>,
    ) -> UniquePtr<MlxArray> {
        self.text_model.forward_with_speculative_sinks(
            input_ids,
            input_embeddings,
            per_layer_inputs,
            mask,
            state,
            capture_layer_ids,
            sinks,
            per_row_valid_end,
        )
    }

    /// Rewind the inner text model's per-sequence KV caches after a Gemma
    /// 4 MTP verify pass. Pure pass-through to
    /// [`crate::models::Gemma4Wrapper::rollback_speculative_cache`] — the
    /// VLM wrapper holds no additional speculative state to undo.
    pub fn rollback_speculative_cache(
        &self,
        state: Option<&mut [mlxcel_core::cache::LayerState]>,
        accepted: &[i32],
        block_size: i32,
    ) -> Result<(), String> {
        self.text_model
            .rollback_speculative_cache(state, accepted, block_size)
    }
}

impl LanguageModel for Gemma4VLModel {
    /// Text-only cold cohorts share the text model's batched prefill; a row
    /// carrying image or audio embeddings is never cold, so it prefills alone.
    /// On by default like the text model (`MLXCEL_GEMMA4_COHORT_PREFILL=0`
    /// turns it off).
    fn supports_batched_prefill(&self) -> bool {
        crate::models::gemma4::cohort_prefill_enabled()
    }

    fn supports_cohort_last_row(&self) -> bool {
        true
    }

    fn supports_padded_cohort_prefill(&self) -> bool {
        true
    }

    fn supports_maskless_padded_prefill(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> mlxcel_core::generate::BatchedDecodeKind {
        mlxcel_core::generate::BatchedDecodeKind::Native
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
        // No `seq_id` plumbed through (legacy CLI / direct VLM call).
        // Route to the text model's fallback `internal` cache slot.
        self.forward_with_embeddings_and_sequence_id(
            input_ids,
            input_embeddings,
            None,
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
        if let Some(embeds) = input_embeddings {
            // prefer the per-`SequenceId` slot so each
            // row of a burst-enqueued batch sees its own projection.
            // Fall back to the legacy fallback slot when there is no
            // `seq_id` (CLI/single-row) or the bind step did not run
            // before this consumer.
            let per_layer_inputs = match seq_id {
                Some(id) => self
                    .per_layer_inputs_state
                    .take_for_sequence(id)
                    .or_else(|| self.per_layer_inputs_state.take_fallback()),
                None => self.per_layer_inputs_state.take_fallback(),
            };
            let block_ids = if mask.is_none() {
                self.block_ids_array_for(input_ids)
            } else {
                None
            };
            self.text_model.forward_unified_with_inputs_and_sequence_id(
                input_ids,
                Some(embeds),
                per_layer_inputs.as_ref().and_then(|arr| arr.as_ref()),
                mask,
                seq_id,
                block_ids.as_ref().and_then(|arr| arr.as_ref()),
            )
        } else {
            self.text_model
                .forward_with_sequence_id(input_ids, seq_id, caches, mask)
        }
    }

    // The three last-logits entry points mirror the forward paths above but
    // project only the sampled row through the 262k-vocab LM head (#1972).
    // Without them the trait defaults computed full prompt logits.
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

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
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
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(embeds) = input_embeddings {
            // Same per-layer-input selection as `forward_with_embeddings_and_sequence_id`.
            let per_layer_inputs = match seq_id {
                Some(id) => self
                    .per_layer_inputs_state
                    .take_for_sequence(id)
                    .or_else(|| self.per_layer_inputs_state.take_fallback()),
                None => self.per_layer_inputs_state.take_fallback(),
            };
            let block_ids = if mask.is_none() {
                self.block_ids_array_for(input_ids)
            } else {
                None
            };
            self.text_model
                .unified_last_logits_with_inputs_and_sequence_id(
                    input_ids,
                    Some(embeds),
                    per_layer_inputs.as_ref().and_then(|arr| arr.as_ref()),
                    mask,
                    seq_id,
                    block_ids.as_ref().and_then(|arr| arr.as_ref()),
                    last_pos,
                )
        } else {
            self.text_model
                .forward_last_logits_with_sequence_id(input_ids, seq_id, caches, mask, last_pos)
        }
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.text_model.input_embeddings(input_ids))
    }

    /// Delegate the text backbone's embedding module for Gemma 4 MTP
    /// assistant binding. The vision wrapper owns no separate token
    /// embedding table.
    fn embed_tokens_module(&self) -> Option<mlxcel_core::layers::UnifiedEmbedding> {
        mlxcel_core::generate::LanguageModel::embed_tokens_module(&self.text_model)
    }

    /// Empty external caches: the text wrapper owns all cache state
    /// internally and resolves it per `SequenceId`. The matching layout
    /// descriptor is [`SequenceStateLayout::model_owned`] returned by
    /// [`Self::sequence_state_layout`].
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

    fn sequence_state_layout(&self) -> SequenceStateLayout {
        self.text_model.sequence_state_layout()
    }

    fn layer_state_kinds(&self) -> Option<Vec<mlxcel_core::cache::LayerStateKind>> {
        LanguageModel::layer_state_kinds(&self.text_model)
    }

    fn make_layer_state(&self) -> Option<Vec<mlxcel_core::cache::LayerState>> {
        LanguageModel::make_layer_state(&self.text_model)
    }

    fn layer_state_snapshot_spec(&self) -> Option<mlxcel_core::cache::LayerStateSnapshotSpec> {
        LanguageModel::layer_state_snapshot_spec(&self.text_model)
    }

    fn forward_layer_state(
        &self,
        request: &mlxcel_core::cache::LayerStateForward<'_>,
        rows: &mut [&mut [mlxcel_core::cache::LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let (per_layer_inputs, block_ids) = if request.input_embeddings.is_some() {
            let per_layer_inputs = match request.seq_ids.and_then(|ids| ids.first().copied()) {
                Some(id) => self
                    .per_layer_inputs_state
                    .take_for_sequence(id)
                    .or_else(|| self.per_layer_inputs_state.take_fallback()),
                None => self.per_layer_inputs_state.take_fallback(),
            };
            let block_ids = if request.mask.is_none() {
                self.block_ids_array_for(request.input_ids)
            } else {
                None
            };
            (per_layer_inputs, block_ids)
        } else {
            (None, None)
        };
        self.text_model.forward_layer_state_with_vlm_inputs(
            request,
            rows,
            per_layer_inputs.as_ref().and_then(|arr| arr.as_ref()),
            block_ids.as_ref().and_then(|arr| arr.as_ref()),
        )
    }

    fn prepare_sequence_state(&self, seq_id: SequenceId) {
        self.text_model.prepare_sequence_state(seq_id);
    }

    fn reset_runtime_state(&self) {
        // Used by: bare single-row runs outside an engine sequence (the engine
        // resets through prepare_sequence_state / release_sequence_state_by_id). Reset only the
        // text backbone's fallback cache slot; the VLM per-layer-inputs
        // fallback is populated by `get_input_embeddings*` immediately before
        // `forward_with_embeddings*` consumes it.
        self.text_model.reset_runtime_state();
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        // drop the per-sequence `per_layer_inputs`
        // alongside the text model's per-sequence cache release so
        // the map cannot grow without bound across long-running
        // server sessions.
        self.per_layer_inputs_state.release_sequence(seq_id);
        self.text_model.release_sequence_state_by_id(seq_id);
    }

    fn supports_snapshot_reuse(&self) -> bool {
        // The vision wrapper owns no recurrent/text cache state of its own;
        // the Gemma 4 text backbone carries the heterogeneous
        // KVCache/RotatingKVCache slots. Delegate snapshot capability so
        // VLM-wrapped checkpoints participate in the exact-prefix prompt
        // cache just like the text model.
        mlxcel_core::generate::LanguageModel::supports_snapshot_reuse(&self.text_model)
    }

    fn supports_paged_sliding_state(&self) -> bool {
        mlxcel_core::generate::LanguageModel::supports_paged_sliding_state(&self.text_model)
    }

    fn paged_layer_geometry(&self) -> Option<Vec<mlxcel_core::cache::PagedLayerGeometry>> {
        mlxcel_core::generate::LanguageModel::paged_layer_geometry(&self.text_model)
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

    fn snapshot_truncatable_to(
        &self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        target_len: usize,
    ) -> bool {
        mlxcel_core::generate::LanguageModel::snapshot_truncatable_to(
            &self.text_model,
            snapshot,
            target_len,
        )
    }

    fn restore_sequence_state_truncated(
        &self,
        seq_id: SequenceId,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        target_len: usize,
    ) -> Result<(), String> {
        mlxcel_core::generate::LanguageModel::restore_sequence_state_truncated(
            &self.text_model,
            seq_id,
            snapshot,
            target_len,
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

    fn num_layers(&self) -> usize {
        self.text_model.num_layers_value()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.text_model.eos_token_ids_value()
    }

    fn supports_padded_prefill(&self) -> bool {
        false
    }

    /// Gemma 4 delegates text-only identified decode to the inner native
    /// batched text path. Multimodal prefill and rows with pending per-layer
    /// inputs keep the wrapper's exact single-row embedding path below.
    fn supports_batching(&self) -> bool {
        true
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

    /// Delegate plain single-token rows to native text batching. Conditional
    /// multimodal state and all prefill shapes retain per-row dispatch.
    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let text_only_decode = shape.len() == 2
            && shape[1] == 1
            && mask.is_none()
            && seq_ids.is_some_and(|ids| {
                ids.len() == batch_caches.len()
                    && !ids
                        .iter()
                        .any(|&id| self.per_layer_inputs_state.has_pending_for_sequence(id))
            });
        if text_only_decode {
            return self.text_model.forward_batched_with_ids(
                input_ids,
                seq_ids,
                batch_caches,
                None,
            );
        }
        forward_batched_with_seq_ids_dispatch(self, input_ids, seq_ids, batch_caches, mask)
    }
}
