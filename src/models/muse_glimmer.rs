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

//! Muse Glimmer text decoder (`text_config.model_type: "muse_glimmer_text"`).
//!
//! Per-sequence mixed sliding/full cache state is scheduler-owned (ADR 0010,
//! issue #3325): the pool holds one [`LayerState`] per layer and hands it to
//! [`LanguageModel::forward_layer_state`].

use crate::models::model_owned::{
    refuse_scheduler_owned_sequence_id, trim_fallback_layer_state, validate_layer_state_forward,
};
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, SequenceId,
};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::{KVCache, RotatingKVCache, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use std::cell::RefCell;
use std::path::Path;

pub(crate) use super::muse_glimmer_cache::{MuseCache, MuseLayerCache};
use super::muse_glimmer_config::inherit_muse_text_quantization;
pub use super::muse_glimmer_config::{
    DEFAULT_IMAGE_END_TOKEN_ID, DEFAULT_IMAGE_PLACEHOLDER_TOKEN_ID, DEFAULT_IMAGE_START_TOKEN_ID,
    DEFAULT_IMAGE_TOKEN_ID, DEFAULT_PAD_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID, MuseGlimmerConfig,
    MuseGlimmerTextConfig, MuseGlimmerVisionConfig,
};
use super::muse_glimmer_kv_modes::MuseKvModes;
pub(crate) use super::muse_glimmer_layers::{MuseGlimmerDecoderLayer, MuseRmsNorm};
use super::muse_glimmer_numerics::{MuseLinear, MuseNumerics};

/// DFlash speculative-decoding target hooks (issue #1343): the verify
/// forward with residual-stream capture, the trim rollback over the mixed
/// sliding / full caches, the block-versus-chain exactness probe and the
/// `SpeculativeTarget` impl. A child module so it can reach the private
/// model fields without widening their visibility.
#[path = "muse_glimmer_speculative.rs"]
mod speculative;
pub(crate) use speculative::probed_verify_widths;
pub use speculative::{VerifyOutput, speculative_buffer_size};

/// The burst's prompt prefill over classic decode's pieces (issue #4308).
#[path = "muse_glimmer_prefill.rs"]
mod prefill;
#[cfg(test)]
pub(crate) use super::prefill_test_support::{
    cancel_during_prefill_forward, take_prefill_forwards,
};

/// Window (B > 1) DFlash target hooks (issue #4260): one forward over rows
/// with separate caches, and its per-row exactness probe. A child module for
/// the same reason as `speculative`.
#[path = "muse_glimmer_batched_speculative.rs"]
mod batched_speculative;
pub use batched_speculative::{batched_dflash_enabled, batched_verify_widths};

pub struct MuseGlimmerTextModel {
    embed_tokens: UnifiedEmbedding,
    embed_norm: MuseRmsNorm,
    layers: Vec<MuseGlimmerDecoderLayer>,
    norm: MuseRmsNorm,
    lm_head: MuseLinear,
    sliding_cache_window: i32,
    hidden_size: usize,
    vocab_size: usize,
    eos_token_ids: Vec<i32>,
    suppressed_token_ids: Vec<i32>,
    output_multiplier: f32,
    final_logit_softcapping: Option<f32>,
    /// Injected per-layer KV modes: Q4 global layers under
    /// `--kv-cache-mode q4` (issue #4134).
    kv_modes: MuseKvModes,
    numerics: MuseNumerics,
    /// Whether the speculative forwards (verify blocks and the one-row steps
    /// of a burst and of the exactness probes) run the row-invariant
    /// quantized kernel (issue #4185). Armed by the DFlash exactness gate.
    /// Classic decode keeps MLX's one-row `qmv` unless
    /// `MLXCEL_GLIMMER_ROW_INVARIANT=always`, which arms the target at load
    /// and routes its classic forwards too.
    row_invariant_products: std::cell::Cell<bool>,
    /// Decode-chain logits the exactness probes already computed, shared by
    /// every width and window size the startup warm measures (issue #4185).
    probe_chains: speculative::ProbeChains,
    /// Prefilled caches of the row-window probe (issue #4260).
    probe_row_caches: batched_speculative::ProbeRowCaches,
}

impl MuseGlimmerTextModel {
    pub fn forward_with_muse_caches(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [MuseCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows_with_caches(input_ids, input_embeddings, caches, mask, None)
    }

    /// [`Self::forward_with_muse_caches`] projecting every position
    /// (`row == None`) or only position `row` (`[B, 1, vocab]`, the prefill's
    /// sampled row, #3070). The output multiplier and the final softcap apply
    /// to the projected rows only.
    fn forward_rows_with_caches<C: MuseLayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        // Classic decode keeps MLX's one-row `qmv` unless the operator asked
        // every forward to match the speculative ones (issue #4185).
        let _row_invariant = super::muse_glimmer_numerics::verify_rows::RowInvariantScope::enter(
            self.row_invariant_products.get()
                && speculative::RowInvariantMode::from_env()
                    == speculative::RowInvariantMode::Always,
        );
        let mut h = match input_embeddings {
            Some(embeds) => self.numerics.residual_input(mlxcel_core::copy(embeds)),
            None => self
                .numerics
                .residual_input(self.embed_input_ids(input_ids)),
        };
        for (idx, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &mut caches[idx], mask);
        }
        h = mlxcel_core::generate::select_row(h, row);
        h = self.norm.forward(&h);
        let logits = self.lm_head.forward(&h);
        Self::softcap_logits(
            &logits,
            self.output_multiplier,
            self.final_logit_softcapping,
        )
    }

    pub fn softcap_logits(
        logits: &MlxArray,
        output_multiplier: f32,
        final_logit_softcapping: Option<f32>,
    ) -> UniquePtr<MlxArray> {
        let scaled = mlxcel_core::multiply_scalar(logits, output_multiplier);
        match final_logit_softcapping {
            Some(cap) if cap > 0.0 => {
                let divided = mlxcel_core::multiply_scalar(&scaled, 1.0 / cap);
                let capped = mlxcel_core::tanh(&divided);
                mlxcel_core::multiply_scalar(&capped, cap)
            }
            _ => scaled,
        }
    }

    pub fn get_embed_tokens(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_input_ids(input_ids)
    }

    fn embed_input_ids(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        let embeddings = self.embed_tokens.forward(input_ids);
        self.embed_norm.forward(&embeddings)
    }

    pub fn make_muse_caches(&self) -> Vec<MuseCache> {
        self.layers
            .iter()
            .enumerate()
            .map(|(idx, layer)| {
                if layer.use_sliding {
                    MuseCache::Rotating(RotatingKVCache::new(self.sliding_cache_window))
                } else {
                    MuseCache::Standard(KVCache::new_with_mode(self.layer_kv_mode(idx)))
                }
            })
            .collect()
    }

    /// The KV mode layer `layer_idx` stores under the injected table.
    pub(crate) fn layer_kv_mode(&self, layer_idx: usize) -> KVCacheMode {
        self.kv_modes
            .layer_mode(layer_idx, self.layers[layer_idx].use_sliding)
    }

    pub fn from_weights(
        weights: &WeightMap,
        config: &MuseGlimmerTextConfig,
        model_prefix: &str,
        lm_head_prefix: &str,
        eos_token_ids: Vec<i32>,
        suppressed_token_ids: Vec<i32>,
    ) -> Result<Self, String> {
        config.validate()?;
        if config.tie_word_embeddings {
            return Err(
                "Muse Glimmer requires an untied lm_head in the published checkpoint".to_string(),
            );
        }

        let embed_tokens = UnifiedEmbedding::from_weights(
            weights,
            &format!("{model_prefix}.embed_tokens"),
            config.group_size(),
            config.bits(),
        )?;
        // 1.5 rounds the normed FP32 embedding lookup once to BF16, as the
        // reference's `embed_text` does even when the residual stream is FP32
        // (`residual_input` then upcasts it).
        let numerics = config.numerics;
        let embed_norm =
            MuseRmsNorm::no_weight_rounded(config.rms_norm_eps, numerics.pre_norm_dtype());
        let sliding_cache_window = config.validated_sliding_window()?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(MuseGlimmerDecoderLayer::from_weights(
                weights,
                config,
                i,
                model_prefix,
                get_weight_copy,
                sliding_cache_window,
            )?);
        }
        let norm = MuseRmsNorm::with_numerics(
            get_weight_copy(weights, &format!("{model_prefix}.norm.weight"))?,
            config.rms_norm_eps,
            false,
            numerics.pre_norm_dtype(),
        );
        let lm_head = MuseLinear::lm_head_from_weights(
            weights,
            lm_head_prefix,
            config.group_size(),
            config.bits(),
            numerics,
        )?;

        Ok(Self {
            embed_tokens,
            embed_norm,
            layers,
            norm,
            lm_head,
            sliding_cache_window,
            hidden_size: config.hidden_size,
            vocab_size: config.vocab_size,
            eos_token_ids,
            suppressed_token_ids,
            output_multiplier: config.output_multiplier,
            final_logit_softcapping: config.final_logit_softcapping,
            kv_modes: MuseKvModes::new(
                config.head_dim as i32,
                config.numerics.kv_fq4_group_for_layer(false),
            ),
            numerics,
            row_invariant_products: std::cell::Cell::new(
                speculative::RowInvariantMode::from_env() == speculative::RowInvariantMode::Always
                    && mlxcel_core::row_invariant::quantized_available(),
            ),
            probe_chains: Default::default(),
            probe_row_caches: Default::default(),
        })
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, MuseGlimmerTextConfig), String> {
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let mut config_value: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        let numerics = crate::loading::muse_glimmer_fractional_q4::prepare_glimmer_15_config(
            model_dir,
            &mut config_value,
        )
        .map_err(|err| err.to_string())?;
        inherit_muse_text_quantization(&mut config_value)?;
        let mut config: MuseGlimmerConfig = serde_json::from_value(config_value)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        let mut weights = crate::loading::normalize_muse_glimmer_weights(
            crate::models::load_text_weights(model_dir, None)?,
        )
        .map_err(|err| err.to_string())?;
        if let Some(numerics) = numerics {
            config.text_config.numerics = numerics;
            weights =
                crate::loading::muse_glimmer_fractional_q4::convert_fractional_q4_weights(weights)
                    .map_err(|err| err.to_string())?;
        }
        crate::loading::ensure_supported_muse_weight_map(&weights, &config)
            .map_err(|err| err.to_string())?;
        let eos_token_ids = crate::loading::read_eos_token_ids(model_dir);
        let model = Self::from_weights(
            &weights,
            &config.text_config,
            "model.language_model",
            "lm_head",
            if eos_token_ids.is_empty() {
                vec![200_001, 200_008]
            } else {
                eos_token_ids
            },
            vec![
                config.image_token_id.unwrap_or(DEFAULT_IMAGE_TOKEN_ID),
                config.video_token_id.unwrap_or(DEFAULT_VIDEO_TOKEN_ID),
                DEFAULT_PAD_TOKEN_ID,
            ],
        )?;
        Ok((model, config.text_config))
    }
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|weight| mlxcel_core::copy(weight))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

/// Snapshot vocabulary for Muse Glimmer: keeps the `full` / `sliding` segment
/// names written before scheduler-owned migration so stored snapshots restore
/// unchanged (issue #3325).
pub(crate) const MUSE_GLIMMER_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec =
    LayerStateSnapshotSpec {
        family: "muse_glimmer",
        label: "Muse Glimmer",
        encoding: LayerStateEncoding::Windowed {
            standard: "full",
            rotating: "sliding",
        },
    };

pub struct MuseGlimmerTextWrapper {
    model: MuseGlimmerTextModel,
    fallback: RefCell<Vec<LayerState>>,
    /// The checkpoint's image and video marker ids, kept so a text-only load
    /// can refuse a prompt that carries them (#2445).
    image_token_id: i32,
    video_token_id: i32,
}

impl MuseGlimmerTextWrapper {
    pub fn new(model: MuseGlimmerTextModel) -> Self {
        let fallback = RefCell::new(Self::build_layer_state(&model));
        Self {
            model,
            fallback,
            image_token_id: DEFAULT_IMAGE_TOKEN_ID,
            video_token_id: DEFAULT_VIDEO_TOKEN_ID,
        }
    }

    fn layer_kinds_for(model: &MuseGlimmerTextModel) -> Vec<LayerStateKind> {
        model
            .layers
            .iter()
            .map(|layer| {
                if layer.use_sliding {
                    LayerStateKind::sliding(model.sliding_cache_window)
                } else {
                    LayerStateKind::Full
                }
            })
            .collect()
    }

    fn build_layer_state(model: &MuseGlimmerTextModel) -> Vec<LayerState> {
        Self::layer_kinds_for(model)
            .into_iter()
            .enumerate()
            .map(|(idx, kind)| LayerState::new(&kind, model.layer_kv_mode(idx)))
            .collect()
    }

    fn reset_fallback(&self) {
        *self.fallback.borrow_mut() = Self::build_layer_state(&self.model);
    }

    /// Replace the default image and video marker ids with the checkpoint's
    /// `image_token_id` / `video_token_id`.
    #[must_use]
    pub fn with_media_token_ids(mut self, image_token_id: i32, video_token_id: i32) -> Self {
        self.image_token_id = image_token_id;
        self.video_token_id = video_token_id;
        self
    }

    pub fn image_token_id(&self) -> i32 {
        self.image_token_id
    }

    pub fn video_token_id(&self) -> i32 {
        self.video_token_id
    }

    fn forward_fallback(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut state = self.fallback.borrow_mut();
        self.model
            .forward_rows_with_caches(input_ids, input_embeddings, &mut state, mask, row)
    }

    fn forward_batched_without_sequence_ids(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let b = batch_caches.len();
        if b == 0 {
            return mlxcel_core::zeros(&[0, 1, 1], mlxcel_core::dtype::FLOAT32);
        }
        let shape = mlxcel_core::array_shape(input_ids);
        let row_len = if shape.len() >= 2 { shape[1] } else { 1 };
        if b == 1 {
            return self.forward_fallback(input_ids, None, mask, None);
        }

        let token_0 = mlxcel_core::slice(input_ids, &[0, 0], &[1, row_len]);
        let mut row_caches = Self::build_layer_state(&self.model);
        let mut result =
            self.model
                .forward_rows_with_caches(&token_0, None, &mut row_caches, None, None);
        for i in 1..b {
            let token_i = mlxcel_core::slice(input_ids, &[i as i32, 0], &[i as i32 + 1, row_len]);
            let mut row_caches = Self::build_layer_state(&self.model);
            let logits_i =
                self.model
                    .forward_rows_with_caches(&token_i, None, &mut row_caches, None, None);
            result = mlxcel_core::concatenate(&result, &logits_i, 0);
        }
        result
    }
}

impl LanguageModel for MuseGlimmerTextWrapper {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_fallback(input_ids, None, mask, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_fallback(input_ids, input_embeddings, mask, None)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Muse Glimmer", seq_id);
        }
        self.forward_fallback(input_ids, None, mask, None)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Muse Glimmer", seq_id);
        }
        self.forward_fallback(input_ids, input_embeddings, mask, None)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Muse Glimmer", seq_id);
        }
        Some(self.forward_fallback(input_ids, input_embeddings, mask, Some(last_pos)))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.reset_fallback();
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        self.model.layers.len()
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(Self::layer_kinds_for(&self.model))
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(Self::build_layer_state(&self.model))
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(MUSE_GLIMMER_LAYER_STATE_SNAPSHOT)
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape =
            validate_layer_state_forward("Muse Glimmer", self.model.layers.len(), request, rows)?;
        if let [state] = rows {
            return Ok(self.model.forward_rows_with_caches(
                request.input_ids,
                request.input_embeddings,
                state,
                request.mask,
                request.last_pos,
            ));
        }
        if request.input_embeddings.is_some() || request.last_pos.is_some() {
            return Err(
                "Muse Glimmer forward: a multi-row batch takes token ids and returns every position"
                    .to_string(),
            );
        }
        let mut result: Option<UniquePtr<MlxArray>> = None;
        for (row_idx, state) in rows.iter_mut().enumerate() {
            let input = mlxcel_core::slice(
                request.input_ids,
                &[row_idx as i32, 0],
                &[row_idx as i32 + 1, shape[1]],
            );
            let logits = self
                .model
                .forward_rows_with_caches(&input, None, state, None, None);
            result = Some(match result {
                Some(acc) => mlxcel_core::concatenate(&acc, &logits, 0),
                None => logits,
            });
        }
        result.ok_or_else(|| "Muse Glimmer forward: empty batch".to_string())
    }

    /// Global layers store Q4 under an injected `q4` table and FP16 otherwise;
    /// sliding layers always keep an FP16 ring (issue #4134).
    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.model.kv_modes.set(modes);
        self.reset_fallback();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.model.kv_modes.injected()
    }

    /// The real storage of every layer, so the server neither falls back to
    /// the configured table (issue #2790) nor counts a sliding layer as Q4.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        Some(
            (0..self.model.layers.len())
                .map(|idx| Some(self.model.layer_kv_mode(idx)))
                .collect(),
        )
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.model.eos_token_ids.clone()
    }

    fn output_suppressed_token_ids(&self) -> Vec<i32> {
        self.model.suppressed_token_ids.clone()
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.model.get_embed_tokens(input_ids))
    }

    /// The RAW embedding table, not the `embed_norm`-wrapped lookup that
    /// [`Self::embed_tokens`] applies: the Muse Glimmer assistant drafter
    /// (issue #1343) embeds its draft block through this and runs its own
    /// norms.
    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.model.embed_tokens.clone_shared())
    }

    /// The untied head, with no `output_multiplier` and no
    /// `final_logit_softcapping` behind it; those stay on the target's own
    /// verify logits.
    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        Some(self.model.lm_head.inner().clone_shared())
    }

    /// The `DFlash2DraftModel` drafters read each tap layer's residual output
    /// and run their whole trained block (issue #4133).
    fn feeds_dflash2_layer_outputs(&self) -> bool {
        true
    }

    fn reset_runtime_state(&self) {
        self.reset_fallback();
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        true
    }

    /// Every layer builds its own causal mask, windowed on the sliding layers,
    /// when no mask is passed; the padding sits after the real tokens and is
    /// trimmed. The explicit padded-prefill mask is sized for the full key axis,
    /// which a sliding layer's rotating cache does not return once a resumed
    /// prefill trims it to the window (#3797).
    fn supports_maskless_padded_prefill(&self) -> bool {
        true
    }

    fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
        trim_fallback_layer_state("Muse Glimmer", &self.fallback, seq, excess)
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_without_sequence_ids(input_ids, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            refuse_scheduler_owned_sequence_id("Muse Glimmer", seq_id);
        }
        self.forward_batched_without_sequence_ids(input_ids, batch_caches, mask)
    }
}

#[cfg(test)]
#[path = "muse_glimmer_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "muse_glimmer_speculative_tests.rs"]
pub(crate) mod speculative_tests;

#[cfg(test)]
#[path = "muse_glimmer_drafter_backoff_tests.rs"]
pub(crate) mod drafter_backoff_tests;

#[cfg(test)]
#[path = "muse_glimmer_verify_rows_tests.rs"]
mod verify_rows_tests;

#[cfg(test)]
#[path = "muse_glimmer_verify_profile_tests.rs"]
mod verify_profile_tests;
