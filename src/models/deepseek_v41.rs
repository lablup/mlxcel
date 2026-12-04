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

pub use block::V41LayerCache;
pub(crate) use block::{hc_collapse, window_indices};
pub(crate) use config::{ModelArgs, ScoringFunc};
pub(crate) use fakequant::fake_quant_fp8_ue8m0;
pub(crate) use moe::V41Moe;
pub(crate) use rope::V41Rope;
pub(crate) use sanitize::{repack as repack_source_weight, split_o_a_groups};

use std::path::Path;

use mlxcel_core::cache::{CachePool, SequenceId, SequenceStateLayout};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::model_owned::ModelOwnedSequenceState;

use attention::SharedState;
use block::V41Block;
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
    /// Layers the bundled DSpark drafter taps (`dspark_target_layer_ids`,
    /// issue #3262); empty when the checkpoint bundles no head.
    dspark_target_layer_ids: Vec<usize>,
    vocab_size: usize,
    hidden_size: usize,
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
            dspark_target_layer_ids: args.dspark_target_layer_ids.clone(),
            vocab_size: args.vocab_size,
            hidden_size: args.hidden_size,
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

    /// Fresh caches for one speculative burst (issue #3262). They are
    /// independent of the scheduler-owned per-sequence slots, exactly like
    /// every other DFlash target's `make_dflash_caches`.
    pub fn make_speculative_caches(&self) -> Vec<V41LayerCache> {
        self.make_internal_caches()
    }

    /// The layers this checkpoint's bundled DSpark drafter taps.
    pub(crate) fn dspark_target_layer_ids(&self) -> &[usize] {
        &self.dspark_target_layer_ids
    }

    /// The token table and LM head a DSpark drafter binds to (issue #3262).
    pub(crate) fn dspark_binding(&self) -> mlxcel_core::drafter::DeepseekV41DsparkBinding {
        mlxcel_core::drafter::DeepseekV41DsparkBinding {
            embed_tokens: self.embed_tokens.clone_shared(),
            lm_head: self.lm_head.as_ref().map(UnifiedLinear::clone_shared),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            num_layers: self.layers.len(),
        }
    }

    /// Run a whole prompt (or a prefill chunk) through `caches`, returning
    /// every row's logits and the requested hidden taps.
    ///
    /// Used by: `SpeculativeTarget::prefill_forward_with_capture_layers`,
    /// the offline and server DFlash bursts (issue #3262).
    pub(crate) fn forward_capture(
        &self,
        input_ids: &MlxArray,
        caches: &mut [V41LayerCache],
        capture_layer_ids: &[usize],
    ) -> (UniquePtr<MlxArray>, Vec<UniquePtr<MlxArray>>) {
        self.forward_with_caches_capture(input_ids, None, caches, None, Some(capture_layer_ids))
    }

    /// Run one verified token through `caches`, returning its logits
    /// (`[1, 1, vocab]`) and the requested hidden taps (`[1, 1, hidden]`).
    ///
    /// The verify forward runs token by token (issue #3262), so each call is
    /// exactly the classic decode step it is compared against.
    pub(crate) fn forward_capture_token(
        &self,
        token: &MlxArray,
        caches: &mut [V41LayerCache],
        capture_layer_ids: &[usize],
    ) -> (UniquePtr<MlxArray>, Vec<UniquePtr<MlxArray>>) {
        self.forward_with_caches_capture(token, None, caches, None, Some(capture_layer_ids))
    }

    fn forward_with_caches(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [V41LayerCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_caches_capture(input_ids, input_embeddings, caches, row, None)
            .0
    }

    /// [`Self::forward_with_caches`] with an optional hidden tap.
    ///
    /// `capture_layer_ids` selects the layers whose HyperConnection-mean input
    /// (`h.mean(axis=2)`, `[B, L, hidden]`) is returned, in ascending layer
    /// order. The tap is the input the V4.1 DSpark drafter's `main_proj`
    /// consumes (issue #3262); it is taken after the engram write, exactly as
    /// upstream's `capture_layer_ids` branch does.
    fn forward_with_caches_capture(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [V41LayerCache],
        row: Option<usize>,
        capture_layer_ids: Option<&[usize]>,
    ) -> (UniquePtr<MlxArray>, Vec<UniquePtr<MlxArray>>) {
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

        let mut captured = Vec::new();
        let mut shared = SharedState::default();
        for (index, (layer, cache)) in self.layers.iter().zip(caches.iter_mut()).enumerate() {
            if let (Some(engram), Some(hashes)) = (&layer.engram, &engram_hashes) {
                let index = engram.layer_hash_index() as i32;
                let slice = mlxcel_core::utils::slice_axis(hashes, 2, index, index + 1);
                let slice = mlxcel_core::squeeze_axis(&slice, 2);
                h = engram.forward(&h, &slice, engram_mask.as_deref());
            }
            if capture_layer_ids.is_some_and(|ids| ids.contains(&index)) {
                captured.push(mlxcel_core::mean_axis(&h, 2, false));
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
        let logits = match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        };
        (logits, captured)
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

    fn deepseek_v41_dspark_binding(
        &self,
    ) -> Option<mlxcel_core::drafter::DeepseekV41DsparkBinding> {
        Some(self.dspark_binding())
    }
}

/// Verify output of the DeepSeek-V4.1 DFlash target (issue #3262): every verify
/// row's logits plus one captured hidden slab per tapped layer.
pub struct DeepSeekV41VerifyOutput {
    pub(crate) logits: UniquePtr<MlxArray>,
    pub(crate) hidden_states: Vec<UniquePtr<MlxArray>>,
}

/// Single-token verification over the V4.1 model-owned caches (issue #3262).
///
/// The block is replayed as `block_size` classic decode steps rather than one
/// batched forward. V4.1's window/compressed/indexer caches evict rows and its
/// engram history is positional, so a batched forward cannot be rewound to an
/// accepted prefix without reconstructing state; per-token snapshots plus the
/// cache's speculation transaction do that exactly. The trade is speed for the
/// byte-identity the DSpark round loop's contract asks for.
impl mlxcel_core::drafter::dflash::SpeculativeTarget for DeepSeekV41Model {
    type Cache = V41LayerCache;
    type VerifyOut = DeepSeekV41VerifyOutput;

    fn capture_layer_ids(&self) -> &[usize] {
        &self.dspark_target_layer_ids
    }

    fn verify_forward(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
    ) -> Self::VerifyOut {
        self.verify_forward_with_capture_layers(verify_input, caches, &self.dspark_target_layer_ids)
    }

    fn verify_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        let shape = mlxcel_core::array_shape(verify_input);
        let block = shape.get(1).copied().unwrap_or(0);
        // A previous full-accept round leaves its transaction open (the round
        // loop only commits on partial acceptance); close it, then open this
        // round's.
        for cache in caches.iter_mut() {
            cache.finish_speculation();
            cache
                .start_speculation(block.max(0) as usize)
                .expect("a finished speculation transaction cannot still be active");
        }
        let mut logits_rows: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(block.max(0) as usize);
        let mut captured: Vec<Vec<UniquePtr<MlxArray>>> = (0..capture_layer_ids.len())
            .map(|_| Vec::with_capacity(block.max(0) as usize))
            .collect();
        for position in 0..block {
            let token = mlxcel_core::slice(verify_input, &[0, position], &[shape[0], position + 1]);
            let (logits, hidden) = self.forward_capture_token(&token, caches, capture_layer_ids);
            logits_rows.push(logits);
            for (index, hidden) in hidden.into_iter().enumerate() {
                if let Some(rows) = captured.get_mut(index) {
                    rows.push(hidden);
                }
            }
            for cache in caches.iter_mut() {
                cache
                    .record_speculation_step()
                    .expect("the transaction was opened for exactly this block");
            }
        }
        let logits_refs: Vec<&MlxArray> = logits_rows.iter().map(|row| &**row).collect();
        let logits = if logits_refs.is_empty() {
            mlxcel_core::zeros(&[1, 0, self.vocab_size as i32], mlxcel_core::dtype::FLOAT32)
        } else {
            mlxcel_core::concatenate_many(&logits_refs, 1)
        };
        let hidden_states = captured
            .into_iter()
            .map(|rows| {
                let refs: Vec<&MlxArray> = rows.iter().map(|row| &**row).collect();
                mlxcel_core::concatenate_many(&refs, 1)
            })
            .collect();
        DeepSeekV41VerifyOutput {
            logits,
            hidden_states,
        }
    }

    fn prefill_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        let (logits, hidden_states) = self.forward_capture(verify_input, caches, capture_layer_ids);
        DeepSeekV41VerifyOutput {
            logits,
            hidden_states,
        }
    }

    fn rollback_partial(
        &self,
        caches: &mut [Self::Cache],
        _verify_out: &Self::VerifyOut,
        accepted: i32,
        _block_size: i32,
    ) {
        // `accepted` proposals plus the bonus: keep `accepted + 1` positions.
        let keep = accepted.max(0) as usize + 1;
        for cache in caches.iter_mut() {
            if let Err(reason) = cache.commit_speculation(keep) {
                tracing::warn!(
                    accepted,
                    reason,
                    "DeepSeek-V4.1 speculation rollback could not commit the accepted prefix"
                );
            }
        }
    }

    fn exact_at_every_verify_width(&self) -> bool {
        // Every verify row is literally one classic decode step.
        true
    }

    fn concat_hidden_for_drafter(&self, verify_out: &Self::VerifyOut) -> UniquePtr<MlxArray> {
        let refs: Vec<&MlxArray> = verify_out.hidden_states.iter().map(|row| &**row).collect();
        if refs.is_empty() {
            return mlxcel_core::zeros(
                &[1, 0, self.hidden_size as i32],
                mlxcel_core::dtype::FLOAT32,
            );
        }
        mlxcel_core::concatenate_many(&refs, -1)
    }

    fn verify_logits<'a>(&self, verify_out: &'a Self::VerifyOut) -> &'a MlxArray {
        &verify_out.logits
    }
}
