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

//! DeepSeek-V4.1 text decoder (`deepseek_v41`, `deepseek_v41_text`).
//!
//! V4.1 is **not** a config variant of V4. Its compressor is non-overlapping
//! with pending rows, its indexer is decoupled from compression and shares
//! state across layers, and it adds an n-gram engram memory. Only the
//! HyperConnections, the limited SwiGLU, and the mHC coefficient math are
//! reused from [`crate::models::deepseek_v4`]. Ported from mlx-lm's
//! `deepseek_v41` (attention/compressor/indexer) and mlx-vlm's
//! `deepseek_v41` (engram), because mlx-lm raises on any non-empty
//! `engram_layer_ids`.
//!
//! Layout of the module:
//!
//! * [`compress`]: non-overlapping pooled KV with pending rows.
//! * [`indexer`]: sparse scoring, candidate blocks, cross-layer sharing.
//! * [`attention`]: window plus selected compressed rows, FP8/FP4
//!   fake-quant, grouped output projection.
//! * [`moe`]: no hash routing, `gate_temp`, corrected-bias selection.
//! * [`engram`] / [`engram_apply`] / [`engram_table`]: n-gram hash state,
//!   the gated residual write, and the row-offloaded table loader.
//! * [`sanitize`]: three checkpoint key layouts into one weight map.
//!
//! Heterogeneous per-layer state (window, compressed KV, index keys, open
//! rows) does not fit the trait's homogeneous `&mut [KVCache]`, so the model
//! owns it through [`ModelOwnedSequenceState`] like V4. `make_caches` returns
//! placeholders for trait compatibility.
//!
//! Out of scope: the vision tower, MTP/DSpark drafting, and tensor or
//! pipeline parallelism.

#[path = "deepseek_v41_config.rs"]
mod config;

#[path = "deepseek_v41_fakequant.rs"]
mod fakequant;

#[path = "deepseek_v41_rope.rs"]
mod rope;

#[path = "deepseek_v41_compress.rs"]
mod compress;

#[path = "deepseek_v41_indexer.rs"]
mod indexer;

#[path = "deepseek_v41_attention.rs"]
mod attention;

#[path = "deepseek_v41_moe.rs"]
mod moe;

#[path = "deepseek_v41_numpy_rng.rs"]
mod numpy_rng;

#[path = "deepseek_v41_engram.rs"]
mod engram;

#[path = "deepseek_v41_engram_apply.rs"]
mod engram_apply;

#[path = "deepseek_v41_engram_table.rs"]
mod engram_table;

#[path = "deepseek_v41_sanitize.rs"]
mod sanitize;

#[path = "deepseek_v41_block.rs"]
mod block;

#[cfg(test)]
#[path = "deepseek_v41_tests.rs"]
mod deepseek_v41_tests;

pub(crate) use config::{ModelArgs, ScoringFunc};

use std::path::Path;

use mlxcel_core::cache::{CachePool, SequenceId, SequenceStateLayout};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::model_owned::ModelOwnedSequenceState;

use attention::SharedState;
use block::{V41Block, V41LayerCache, hc_collapse, window_indices};
use engram::{NgramHashState, load_token_map};

pub(crate) use engram::load_token_map as load_engram_token_map;

// Shared helpers.

pub(crate) fn get_weight_copy(
    weights: &WeightMap,
    name: &str,
) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

/// `where(visible, scores, -inf)` for f32 scores.
pub(crate) fn masked_fill_inf(scores: &MlxArray, visible: &MlxArray) -> UniquePtr<MlxArray> {
    let neg_inf = mlxcel_core::full_f32(&[1], f32::NEG_INFINITY, mlxcel_core::array_dtype(scores));
    mlxcel_core::where_cond(visible, scores, &neg_inf)
}

pub struct DeepSeekV41Model {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<V41Block>,
    norm: RMSNorm,
    lm_head: Option<UnifiedLinear>,
    hc_mult: i32,
    sliding_window: i32,
    eos_token_ids: Vec<i32>,
    engram_hash: Option<NgramHashState>,
    sequence_state: ModelOwnedSequenceState<V41LayerCache>,
    /// Set only on the VLM path: every expanded image-span position keeps this
    /// id, so the router and the engram read the image mask straight from the
    /// input ids (decode steps carry no image ids, so the mask is empty there).
    image_token_id: Option<i32>,
}

/// `MLXCEL_ENGRAM_OFFLOAD` selects the row-offloaded engram table path.
pub(crate) fn engram_offload_enabled() -> bool {
    matches!(
        std::env::var("MLXCEL_ENGRAM_OFFLOAD").as_deref(),
        Ok("1") | Ok("true")
    )
}

impl DeepSeekV41Model {
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        let args = args.normalized()?;
        let token_map = load_token_map(model_dir)?;
        let offload = engram_offload_enabled() && !args.engram_layer_ids.is_empty();

        let weights = if offload {
            // Skip the engram table tensors entirely: they dominate the
            // checkpoint, so materializing them would defeat the offload.
            mlxcel_core::weights::load_weights_from_dir_index_filtered(model_dir, |key| {
                !key.contains(".engram.embed.")
            })?
        } else {
            crate::models::load_text_weights(model_dir, None)?
        };
        let model = Self::build(
            &weights,
            &args,
            token_map.as_deref(),
            offload.then_some(model_dir),
            false,
        )?;
        Ok((model, args))
    }

    /// Build from a weight map (the adapter / weight route). Engram
    /// offloading needs the checkpoint directory and is unavailable here; the
    /// engram tables must be resident.
    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        Self::build(weights, args, None, None, false)
    }

    /// Sanitize a checkpoint for the VLM path: text names plus the top-level
    /// `vision.*`, `aligner.*`, `image_*` tensors and `.gate.bias_vl`.
    pub(crate) fn sanitize_for_vision(
        weights: &WeightMap,
        args: &ModelArgs,
    ) -> Result<WeightMap, String> {
        sanitize::sanitize_weights_with_mode(weights, args, true)
    }

    /// Strict coverage check for the VLM path (vision tensors plus the
    /// image-only router bias).
    pub(crate) fn validate_vision_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        offload_engram: bool,
    ) -> Result<(), String> {
        sanitize::validate_weight_coverage(weights, args, offload_engram, true)
    }

    fn build(
        weights: &WeightMap,
        args: &ModelArgs,
        token_map: Option<&[i64]>,
        offload_dir: Option<&Path>,
        keep_vision: bool,
    ) -> Result<Self, String> {
        let args = args.clone().normalized()?;
        let weights = if keep_vision {
            sanitize::sanitize_weights_with_mode(weights, &args, true)?
        } else {
            sanitize::sanitize_weights(weights, &args)?
        };
        sanitize::validate_weight_coverage(&weights, &args, offload_dir.is_some(), keep_vision)?;
        let image_token_id = if keep_vision {
            Some(i32::try_from(args.image_token_id).map_err(|_| {
                format!(
                    "DeepSeek-V4.1 image_token_id {} does not fit in i32",
                    args.image_token_id
                )
            })?)
        } else {
            None
        };
        Self::build_from_sanitized(&weights, &args, token_map, offload_dir, image_token_id)
    }

    /// Build the text decoder from an already sanitized weight map.
    pub(crate) fn build_from_sanitized(
        weights: &WeightMap,
        args: &ModelArgs,
        token_map: Option<&[i64]>,
        offload_dir: Option<&Path>,
        image_token_id: Option<i32>,
    ) -> Result<Self, String> {
        let args = args.clone().normalized()?;

        let layout = engram::EngramLayout::from_args(&args)?;
        let engram_hash = match (&layout, token_map) {
            (Some(layout), Some(map)) => {
                Some(NgramHashState::from_token_map(&args, layout, map.to_vec())?)
            }
            (Some(_), None) => {
                return Err("DeepSeek-V4.1 config declares engram layers but neither \
                     engram_token_map.json nor tokenizer.json is available"
                    .into());
            }
            (None, _) => None,
        };

        let embed_tokens = UnifiedEmbedding::from_weights(
            weights,
            "model.embed_tokens",
            args.group_size(),
            args.bits(),
        )?;
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for layer_idx in 0..args.num_hidden_layers {
            layers.push(V41Block::from_weights(
                weights,
                &args,
                layer_idx,
                layout.as_ref(),
                offload_dir,
            )?);
        }
        let norm = RMSNorm::new(
            get_weight_copy(weights, "model.norm.weight")?,
            args.rms_norm_eps,
        );
        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(
                weights,
                "lm_head",
                args.group_size(),
                args.bits(),
            )?)
        };
        let model = Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            hc_mult: args.hc_mult as i32,
            sliding_window: args.validated_sliding_window()?,
            eos_token_ids: args.eos_token_ids(),
            engram_hash,
            sequence_state: ModelOwnedSequenceState::new(Vec::new()),
            image_token_id,
        };
        model
            .sequence_state
            .replace_internal(model.make_internal_caches());
        Ok(model)
    }

    fn make_internal_caches(&self) -> Vec<V41LayerCache> {
        (0..self.layers.len())
            .map(|_| V41LayerCache::new(self.sliding_window))
            .collect()
    }

    fn forward_with_caches(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [V41LayerCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let (b, l) = (shape[0], shape[1]);
        let start_pos = caches.first().map(|cache| cache.offset).unwrap_or(0);
        let previous = caches.first().map(|cache| cache.window_len()).unwrap_or(0);

        // Image spans keep `image_token_id` at every position, so the mask is
        // read from the ids. It is all-false on decode (no image ids there) and
        // absent entirely on the text-only route.
        let image_mask = self
            .image_token_id
            .map(|id| mlxcel_core::equal(input_ids, &mlxcel_core::from_slice_i32(&[id], &[1])));
        let engram_mask = image_mask
            .as_ref()
            .map(|mask| mlxcel_core::logical_not(mask));

        let h = match input_embeddings {
            Some(embeddings) => mlxcel_core::copy(embeddings),
            None => self.embed_tokens.forward(input_ids),
        };
        let dim = *mlxcel_core::array_shape(&h).last().expect("embed output");
        let h = mlxcel_core::expand_dims(&h, 2);
        let mut h = mlxcel_core::broadcast_to(&h, &[b, l, self.hc_mult, dim]);
        h = mlxcel_core::contiguous(&h, false);

        // Identity mix: the first copy collapses, the rest are zero.
        let zeros_tail = mlxcel_core::zeros(&[b, l, self.hc_mult - 1], mlxcel_core::dtype::FLOAT32);
        let ones = mlxcel_core::full_f32(&[b, l, 1], 1.0, mlxcel_core::dtype::FLOAT32);
        let mut pre_mix = mlxcel_core::concatenate(&ones, &zeros_tail, -1);

        let window_idx = window_indices(previous, l, self.sliding_window);
        let width = mlxcel_core::array_shape(&window_idx)[1];
        let window_idx = mlxcel_core::expand_dims(&window_idx, 0);
        let window_idx = mlxcel_core::broadcast_to(&window_idx, &[b, l, width]);

        let engram_hashes = match (&self.engram_hash, caches.first_mut()) {
            (Some(hash), Some(cache)) => Some(hash.forward(
                input_ids,
                start_pos,
                &mut cache.engram_history,
                engram_mask.as_deref(),
            )),
            _ => None,
        };

        let mut shared = SharedState::default();
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            if let (Some(engram), Some(hashes)) = (&layer.engram, &engram_hashes) {
                let index = engram.layer_hash_index() as i32;
                let slice = mlxcel_core::utils::slice_axis(hashes, 2, index, index + 1);
                let slice = mlxcel_core::squeeze_axis(&slice, 2);
                h = engram.forward(&h, &slice, engram_mask.as_deref());
            }
            let (next, next_pre) = layer.forward(
                &h,
                &pre_mix,
                start_pos,
                &window_idx,
                cache,
                &mut shared,
                image_mask.as_deref(),
            );
            h = next;
            pre_mix = next_pre;
        }
        for cache in caches.iter() {
            cache.eval_state();
        }

        let h = hc_collapse(&h, &pre_mix);
        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    fn forward_for_sequence(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
    ) -> UniquePtr<MlxArray> {
        self.sequence_state.with_or_create_sequence_state(
            seq_id,
            || self.make_internal_caches(),
            |caches| self.forward_with_caches(input_ids, input_embeddings, caches, None),
        )
    }

    /// Text-token embeddings for a prompt, exposed so the VLM wrapper can merge
    /// projected image rows into them before prefill.
    pub(crate) fn embed_tokens_forward(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.forward(input_ids)
    }
}

impl LanguageModel for DeepSeekV41Model {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, None, None)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, None, seq_id)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, input_embeddings, None)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, input_embeddings, seq_id)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        Some(self.sequence_state.with_or_create_sequence_state(
            seq_id,
            || self.make_internal_caches(),
            |caches| self.forward_with_caches(input_ids, input_embeddings, caches, Some(last_pos)),
        ))
    }

    fn reset_runtime_state(&self) {
        self.sequence_state
            .replace_internal(self.make_internal_caches());
    }

    fn sequence_state_layout(&self) -> SequenceStateLayout {
        SequenceStateLayout::model_owned(self.layers.len())
    }

    fn prepare_sequence_state(&self, seq_id: SequenceId) {
        self.sequence_state
            .prepare_sequence_state(seq_id, self.make_internal_caches());
    }

    fn sync_sequence_storage(
        &self,
        seq_id: SequenceId,
        cache_pool: &mut CachePool,
    ) -> Result<(), String> {
        self.sequence_state
            .with_sequence_state_ref(seq_id, |caches| {
                let accounted: Vec<usize> =
                    caches.iter().map(|c| c.offset.max(0) as usize).collect();
                cache_pool.sync_paged_state_with_lengths(seq_id, &accounted)
            })
            .unwrap_or_else(|| {
                Err(format!(
                    "missing DeepSeek V4.1 sequence state while synchronizing sequence {seq_id}"
                ))
            })
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        self.sequence_state.release_sequence_state(seq_id);
    }

    fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        crate::models::model_owned::table_less_storage_modes(self.layers.len(), |_| {
            mlxcel_core::cache::LayerStateKind::Full
        })
    }

    fn supports_padded_prefill(&self) -> bool {
        false
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}
