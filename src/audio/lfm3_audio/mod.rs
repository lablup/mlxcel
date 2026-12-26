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
// Derived from mlx-vlm's LFM3-Audio (MIT project); see NOTICE.

//! LFM3-Audio: an LFM3 backbone that listens and speaks.
//!
//! The audio encoder turns 16 kHz speech into backbone embeddings; the depth decoder
//! samples speech frames of 12 codebook codes; the Liquid codec decodes them.
//! Text and speech share one autoregressive state, so [`SlotStream`] drives the
//! whole turn, and the text-only path shares the backbone through
//! [`Lfm3AudioModel`].

pub mod codec;
pub mod config;
pub mod depth;
pub mod encoder;
pub mod features;
pub mod prompt;
pub mod sampler;
pub mod slots;

use std::path::PathBuf;
use std::sync::Mutex;

use mlxcel_core::cache::{KVCacheMode, SequenceId, SequenceStateLayout};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::{Embedding, KVCache};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

pub use config::Lfm3AudioConfig;
pub use slots::{
    Slot, SlotConfig, SlotMedia, SlotModel, SlotOptions, SlotStream, SpeechMode, stream_slots,
};

use crate::models::lfm3::Lfm3Model;

/// The LFM3-Audio model: an LFM3 text backbone plus the audio encoder,
/// depth decoder, codebook embedding and lazily-loaded Liquid codec.
pub struct Lfm3AudioModel {
    pub config: Lfm3AudioConfig,
    pub backbone: Lfm3Model,
    pub encoder: encoder::AudioEncoder,
    pub codebook_embedding: Embedding,
    pub depth: depth::DepthDecoder,
    pub model_path: PathBuf,
    codec: Mutex<Option<codec::LiquidCodec>>,
}

impl Lfm3AudioModel {
    /// Load a checkpoint directory.
    pub fn load(path: &str) -> Result<(Self, Lfm3AudioConfig), String> {
        let dir = std::path::Path::new(path);
        let config_str =
            std::fs::read_to_string(dir.join("config.json")).map_err(|e| e.to_string())?;
        let config = Lfm3AudioConfig::parse(&config_str)?;
        let weights = crate::models::load_text_weights(dir, None)?;
        let model = Self::from_weights(config.clone(), weights, PathBuf::from(path))?;
        Ok((model, config))
    }

    /// Build from the checkpoint weight map.
    pub fn from_weights(
        config: Lfm3AudioConfig,
        mut weights: WeightMap,
        model_path: PathBuf,
    ) -> Result<Self, String> {
        sanitize(&mut weights);
        let backbone_weights = take_prefixed(&mut weights, "language_model.");
        let backbone = Lfm3Model::from_weights(config.lm.clone(), backbone_weights)?;
        let encoder = encoder::AudioEncoder::from_weights(&weights, &config)?;
        let codebook_embedding = Embedding::from_weights(&weights, "codebook_embedding")?;
        let depth = depth::DepthDecoder::from_weights(&weights, &config, config.depth.clone())?;
        Ok(Self {
            config,
            backbone,
            encoder,
            codebook_embedding,
            depth,
            model_path,
            codec: Mutex::new(None),
        })
    }

    /// Split a collected frame list into a `[n_q, T]` code tensor, skipping
    /// end-of-speech frames, for [`Self::decode_frames`].
    pub fn codes_matrix(frames: &[[i32; 12]], eos_code: i32) -> Option<UniquePtr<MlxArray>> {
        let kept: Vec<&[i32; 12]> = frames.iter().filter(|f| f[0] != eos_code).collect();
        if kept.is_empty() {
            return None;
        }
        let t = kept.len() as i32;
        let mut flat = Vec::with_capacity((12 * t) as usize);
        for k in 0..12 {
            for frame in &kept {
                flat.push(frame[k]);
            }
        }
        Some(mlxcel_core::from_slice_i32(&flat, &[12, t]))
    }

    /// Decode speech frames to a 24 kHz mono waveform. An empty frame list (or
    /// one of end-of-speech frames only) yields an empty waveform. The codec
    /// loads on first use.
    pub fn decode_frames(&self, frames: &[[i32; 12]]) -> Result<(Vec<f32>, u32), String> {
        let Some(codes) = Self::codes_matrix(frames, self.config.audio_eos_code) else {
            return Ok((Vec::new(), codec::CodecConfig::default().sampling_rate));
        };
        let mut guard = self
            .codec
            .lock()
            .map_err(|_| "LFM3-Audio codec lock poisoned".to_string())?;
        if guard.is_none() {
            *guard = Some(codec::load_codec(&self.model_path)?);
        }
        let codec = guard.as_ref().expect("codec was just loaded");
        let audio = codec.decode(&codes)?;
        Ok((audio, codec.sample_rate()))
    }

    /// Expand the speech placeholders in `ids`, embed the result and scatter the
    /// projected encoder rows and any prior-speech code embeddings. Returns the
    /// expanded id list (matching the embedding rows) and the merged embeddings
    /// `[1, L, hidden]`.
    ///
    /// Used by: the slot loop and the CLI's text-only (ASR) embedding path.
    pub fn prepare_inputs(
        &self,
        ids: &[i32],
        media: &SlotMedia,
    ) -> Result<(Vec<i32>, UniquePtr<MlxArray>), String> {
        // The slot loop continues the backbone's model-owned caches from the
        // prefill, so each new prompt starts from empty caches.
        self.backbone.reset_runtime_state();
        let counts: Vec<usize> = media
            .feature_lengths
            .iter()
            .map(|&frames| features::num_encoder_tokens(frames))
            .collect();
        let mut expanded = prompt::expand_audio(ids, self.config.audio_token_id, &counts)?;
        let dtype = self.backbone.activation_dtype();
        let ids_tensor = mlxcel_core::from_slice_i32(&expanded, &[1, expanded.len() as i32]);
        let mut embeds = self.backbone.token_embeddings(&ids_tensor);
        if let Some(features) = &media.audio_features {
            let projected = self
                .encoder
                .forward(features, &media.feature_lengths, dtype)?;
            embeds = prompt::merge_speech(
                &embeds,
                &ids_tensor,
                Some(&projected),
                self.config.audio_token_id,
            )?;
        }
        if let Some(codes) = &media.audio_out_codes {
            let frames = mlxcel_core::array_shape(codes)[0] as usize;
            let codes =
                prompt::append_eos_frame(codes, self.config.audio_eos_code, self.config.codebooks)?;
            let projected = prompt::code_embeddings(&self.codebook_embedding, &self.config, &codes);
            // `(frames + 1)` placeholder copies, one per frame of prior speech.
            expanded =
                prompt::expand_audio_out(&expanded, self.config.audio_out_token_id, &[frames + 1])?;
            let ids_tensor = mlxcel_core::from_slice_i32(&expanded, &[1, expanded.len() as i32]);
            embeds = prompt::merge_speech(
                &embeds,
                &ids_tensor,
                Some(&projected),
                self.config.audio_out_token_id,
            )?;
        }
        Ok((expanded, embeds))
    }
}

impl SlotModel for Lfm3AudioModel {
    fn slot_config(&self) -> SlotConfig {
        SlotConfig::from(&self.config)
    }

    fn embed_prompt(
        &self,
        ids: &[i32],
        media: &SlotMedia,
    ) -> Result<(Vec<i32>, UniquePtr<MlxArray>), String> {
        self.prepare_inputs(ids, media)
    }

    fn forward_hidden(&self, embeds: &MlxArray) -> UniquePtr<MlxArray> {
        self.backbone.last_hidden_from_embeddings(embeds, None)
    }

    fn text_logits(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        let logits = self.backbone.logits_from_hidden(hidden);
        let shape = mlxcel_core::array_shape(&logits);
        mlxcel_core::reshape(&logits, &[shape[shape.len() - 1]])
    }

    fn frame_codes(
        &self,
        hidden: &MlxArray,
        audio: &sampler::AudioSampling,
        order: &[usize; 12],
        history: Option<&MlxArray>,
    ) -> [i32; 12] {
        sampler::sample_frame(
            &self.depth,
            hidden,
            &self.config.maskgit_schedule,
            audio,
            order,
            history,
        )
    }

    fn text_embed(&self, token: i32) -> UniquePtr<MlxArray> {
        let ids = mlxcel_core::from_slice_i32(&[token], &[1]);
        let embed = self.backbone.token_embeddings(&ids);
        // One decode step is `[1, 1, hidden]`, like the prefill embeddings.
        let shape = mlxcel_core::array_shape(&embed);
        mlxcel_core::reshape(&embed, &[shape[0], 1, shape[1]])
    }

    fn frame_embed(&self, codes: &[i32; 12]) -> UniquePtr<MlxArray> {
        let codes = mlxcel_core::from_slice_i32(codes, &[1, 12]);
        let embed = depth::embed_frames(&self.codebook_embedding, &codes);
        let shape = mlxcel_core::array_shape(&embed);
        mlxcel_core::reshape(&embed, &[shape[0], 1, shape[1]])
    }
}

/// Apply the LFM3-Audio sanitize chain to a weight map.
///
/// Exposed for LFM3-Omni, which composes this model and applies the same chain
/// after renaming its `audio_encoder.` keys (issue #3216). Idempotent on the
/// canonical MLX layout.
pub(crate) fn sanitize_weights(weights: &mut WeightMap) {
    sanitize(weights);
}

/// Either LFM3 speech model: plain LFM3-Audio or the LFM3-Omni composition.
///
/// Both drive the same slot loop, so the CLI's `--output-audio` path and the
/// server's `/v1/audio/*` provider take this one enum instead of duplicating the
/// dispatch. The Omni arm only changes the speech sampling defaults; vision
/// input is not part of the speech output path.
pub enum SpeechModel {
    Audio(Lfm3AudioModel),
    Omni(crate::models::Lfm3OmniModel),
}

impl SpeechModel {
    /// Load the checkpoint, choosing the composition by `model_type`.
    pub fn load(path: &str) -> Result<Self, String> {
        let model_type = crate::models::get_model_type(std::path::Path::new(path)).ok();
        if model_type == Some(crate::models::ModelType::Lfm3Omni) {
            let (model, _config) = crate::models::Lfm3OmniModel::load(path)?;
            Ok(Self::Omni(model))
        } else {
            let (model, _config) = Lfm3AudioModel::load(path)?;
            Ok(Self::Audio(model))
        }
    }

    #[must_use]
    pub fn config(&self) -> &Lfm3AudioConfig {
        match self {
            Self::Audio(model) => &model.config,
            Self::Omni(model) => &model.config.audio,
        }
    }

    #[must_use]
    pub fn audio_sampling(&self) -> sampler::AudioSampling {
        match self {
            Self::Audio(_) => sampler::AudioSampling::default(),
            Self::Omni(model) => model.audio_sampling(),
        }
    }

    /// Decode speech frames to a waveform, loading the codec on first use.
    pub fn decode_frames(&self, frames: &[[i32; 12]]) -> Result<(Vec<f32>, u32), String> {
        match self {
            Self::Audio(model) => model.decode_frames(frames),
            Self::Omni(model) => model.audio.decode_frames(frames),
        }
    }
}

impl SlotModel for SpeechModel {
    fn slot_config(&self) -> SlotConfig {
        match self {
            Self::Audio(model) => model.slot_config(),
            Self::Omni(model) => model.slot_config(),
        }
    }

    fn embed_prompt(
        &self,
        ids: &[i32],
        media: &SlotMedia,
    ) -> Result<(Vec<i32>, UniquePtr<MlxArray>), String> {
        match self {
            Self::Audio(model) => model.embed_prompt(ids, media),
            Self::Omni(model) => model.embed_prompt(ids, media),
        }
    }

    fn forward_hidden(&self, embeds: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Audio(model) => model.forward_hidden(embeds),
            Self::Omni(model) => model.forward_hidden(embeds),
        }
    }

    fn text_logits(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Audio(model) => model.text_logits(hidden),
            Self::Omni(model) => model.text_logits(hidden),
        }
    }

    fn frame_codes(
        &self,
        hidden: &MlxArray,
        audio: &sampler::AudioSampling,
        order: &[usize; 12],
        history: Option<&MlxArray>,
    ) -> [i32; 12] {
        match self {
            Self::Audio(model) => model.frame_codes(hidden, audio, order, history),
            Self::Omni(model) => model.frame_codes(hidden, audio, order, history),
        }
    }

    fn text_embed(&self, token: i32) -> UniquePtr<MlxArray> {
        match self {
            Self::Audio(model) => model.text_embed(token),
            Self::Omni(model) => model.text_embed(token),
        }
    }

    fn frame_embed(&self, codes: &[i32; 12]) -> UniquePtr<MlxArray> {
        match self {
            Self::Audio(model) => model.frame_embed(codes),
            Self::Omni(model) => model.frame_embed(codes),
        }
    }
}

/// Training-export key prefixes -> module paths. Idempotent on the MLX
/// conversions, whose keys are already canonical.
fn sanitize(weights: &mut WeightMap) {
    const LEGACY_PREFIXES: &[(&str, &str)] = &[
        ("lfm.model.", "language_model.model."),
        ("encoder.downsample.", "audio_tower.downsample."),
        ("encoder.lfm.lfm.", "audio_tower.lfm."),
        ("mlp.model.0.", "audio_projector.layer_norm."),
        ("mlp.model.1.", "audio_projector.linear_1."),
        ("mlp.model.3.", "audio_projector.linear_2."),
        ("depthformer.model.", "depth_decoder.model."),
        ("depth_linear.", "depth_decoder.depth_linear."),
        ("mask_embedding", "depth_decoder.mask_embedding"),
        ("depth_embeddings.", "depth_decoder.depth_embeddings."),
    ];
    // Rename any raw-HF export in place; the MLX conversions are untouched.
    for (old, new) in LEGACY_PREFIXES {
        if weights.contains_key(*new) {
            continue;
        }
        let moves: Vec<String> = weights
            .keys()
            .filter(|k| k.starts_with(old))
            .cloned()
            .collect();
        for key in moves {
            if let Some(value) = weights.remove(&key) {
                weights.insert(format!("{new}{}", &key[old.len()..]), value);
            }
        }
    }
    // Raw HF exports store the downsampler kernels channels-first; the MLX
    // conversions already hold the MLX layout.
    relayout_audio_convs(weights);
    // The speech modules stay bf16; `load_text_weights` can promote non-quantized
    // weights on some backends, so pin the four speech prefixes back to bf16 and leave the
    // quantized backbone (and the codec, loaded separately) unchanged.
    for (name, value) in weights.iter_mut() {
        if name.starts_with("audio_tower.")
            || name.starts_with("audio_projector.")
            || name.starts_with("depth_decoder.")
            || name.starts_with("codebook_embedding.")
        {
            *value = mlxcel_core::astype(value, mlxcel_core::dtype::BFLOAT16);
        }
    }
}

/// Raw HF exports store the downsampler kernels channels-first `(O, I, kh, kw)`;
/// MLX convolutions take `(O, kh, kw, I)`. `lin_out` is a 1x1 convolution in
/// those exports and becomes a two-dimensional `Linear`. The MLX conversions
/// already hold the MLX layout, so the rule leaves them alone and is idempotent.
fn relayout_audio_convs(weights: &mut WeightMap) {
    let names: Vec<String> = weights
        .keys()
        .filter(|name| name.starts_with("audio_tower.downsample.") && name.ends_with(".weight"))
        .cloned()
        .collect();
    for name in names {
        let Some(value) = weights.get(&name) else {
            continue;
        };
        let shape = mlxcel_core::array_shape(value);
        if name.ends_with(".lin_out.weight") {
            if shape.len() > 2
                && let Some(value) = weights.remove(&name)
            {
                weights.insert(name, mlxcel_core::reshape(&value, &shape[..2]));
            }
            continue;
        }
        if shape.len() != 4 {
            continue;
        }
        // Pointwise: OIHW is `(O, I, 1, 1)`, OHWI is `(O, 1, 1, I)`.
        // Depthwise and 1-channel-input: OIHW has `I == 1` with `kh > 1`.
        let channels_first = if shape[2] == 1 && shape[3] == 1 {
            shape[1] != 1
        } else {
            shape[1] == 1 && shape[2] != 1
        };
        if channels_first && let Some(value) = weights.remove(&name) {
            weights.insert(name, mlxcel_core::transpose_axes(&value, &[0, 2, 3, 1]));
        }
    }
}

/// Move every `prefix*` entry out into a map keyed by the full name, so the
/// shared LFM3 constructor can strip it.
fn take_prefixed(weights: &mut WeightMap, prefix: &str) -> WeightMap {
    let names: Vec<String> = weights
        .keys()
        .filter(|k| k.starts_with(prefix))
        .cloned()
        .collect();
    let mut out = WeightMap::new();
    for name in names {
        if let Some(value) = weights.remove(&name) {
            out.insert(name, value);
        }
    }
    out
}

/// The text backbone is the language model; the audio pieces are conditioning
/// and output stages the slot loop drives. The generic engine therefore drives
/// text-only generation (transcription, audio questions) through the backbone,
/// while speech generation uses [`stream_slots`].
impl LanguageModel for Lfm3AudioModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.backbone.forward(input_ids, caches, mask)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.backbone
            .forward_with_embeddings(input_ids, input_embeddings, caches, mask)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.backbone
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
        self.backbone.forward_with_embeddings_and_sequence_id(
            input_ids,
            input_embeddings,
            seq_id,
            caches,
            mask,
        )
    }

    /// Prefill samples one row, so only that row is projected (#3070).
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
            &self.backbone,
            input_ids,
            input_embeddings,
            seq_id,
            caches,
            mask,
            last_pos,
        ))
    }

    fn reset_runtime_state(&self) {
        self.backbone.reset_runtime_state();
    }

    fn sequence_state_layout(&self) -> SequenceStateLayout {
        self.backbone.sequence_state_layout()
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.backbone.set_kv_cache_layer_modes(modes);
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.backbone.kv_cache_layer_modes()
    }

    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        self.backbone.kv_cache_storage_modes()
    }

    fn prepare_sequence_state(&self, seq_id: SequenceId) {
        self.backbone.prepare_sequence_state(seq_id);
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        self.backbone.release_sequence_state_by_id(seq_id);
    }

    /// The model-owned conv and sliding caches cannot rewind a lookahead or a
    /// speculative block.
    fn supports_decode_lookahead_rewind(&self) -> bool {
        false
    }

    fn supports_speculative_verify_rewind(&self) -> bool {
        false
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.backbone.make_caches()
    }

    fn num_layers(&self) -> usize {
        self.backbone.num_layers()
    }

    /// A text-only request stops where the model would start to speak, as the
    /// reference `additional_eos_token_ids` does.
    fn eos_token_ids(&self) -> Vec<i32> {
        let mut ids = self.config.eos_token_ids.clone();
        ids.push(self.config.audio_start_token_id);
        ids.push(self.config.mixed_start_token_id);
        ids
    }

    fn output_suppressed_token_ids(&self) -> Vec<i32> {
        vec![self.config.audio_token_id, self.config.audio_out_token_id]
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        self.backbone.embed_tokens(input_ids)
    }
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod model_tests;
