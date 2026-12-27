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

//! Qwen3-Next: Hybrid Transformer + Linear Attention (GatedDeltaNet) + MoE
//!
//! Key Features:
//! - Hybrid architecture alternating between full attention and linear attention (GatedDeltaNet)
//! - GatedDeltaNet for efficient linear attention with gated delta rule
//! - Sparse MoE layers with shared experts
//! - Conv1d preprocessing for linear attention layers
//! - Mixed cache types: KVCache for attention, MambaCache for linear attention
//! - Gated output in attention blocks (sigmoid gating)
//! - Q/K normalization
//!
//! Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_next.py

#[path = "qwen3_next_helpers.rs"]
mod helpers;
#[path = "qwen3_next_verify_rope.rs"]
pub(crate) mod verify_rope;

#[cfg(test)]
#[path = "qwen3_next_helpers_tests.rs"]
mod helper_tests;

use crate::distributed::pipeline::LayerFilter;
use crate::distributed::pipeline::StageExecutionOutput;
use crate::distributed::pipeline::partial_loading::{
    drop_experts_outside_stage, filter_weight_map,
};
use crate::models::gated_delta::{
    GatedDeltaCache, HybridLayerCache, QK_L2NORM_EPS, RMSNormGated, fresh_gated_delta_layer_state,
    gated_delta_update, normalize_qk,
};
use crate::models::model_owned::KvCacheLayerModes;
use crate::models::switch_layers::validate_expert_quantization_params;
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, SequenceId,
};
use mlxcel_core::dtype;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::{
    KVCache, LOADABLE_AFFINE_BITS, RMSNorm, SUPPORTED_AFFINE_GROUP_SIZES, UnifiedEmbedding,
    UnifiedLinear,
};
use mlxcel_core::utils::{PrefillAttention, prefill_causal_mask, silu};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, concatenate};
use serde::Deserialize;
use std::cell::RefCell;
use std::path::Path;

use self::helpers::{build_projection_layout, split_conv_output_ranges};

// Configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct Qwen3NextConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,

    // Linear attention parameters
    pub linear_num_value_heads: usize,
    pub linear_num_key_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,

    // MoE parameters
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub decoder_sparse_step: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,

    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,

    #[serde(default = "default_full_attention_interval")]
    pub full_attention_interval: usize,

    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,

    pub vocab_size: usize,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,

    #[serde(default)]
    pub max_position_embeddings: Option<usize>,

    #[serde(default)]
    pub norm_topk_prob: bool,

    #[serde(default)]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub attention_bias: bool,

    #[serde(default)]
    pub quantization: Option<Quantization>,
}

mlxcel_core::impl_rope_lifting_deserialize!(Qwen3NextConfig);

fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    10000.0
}
fn default_partial_rotary_factor() -> f32 {
    0.5
}
fn default_full_attention_interval() -> usize {
    4
}

impl Qwen3NextConfig {
    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    pub fn rope_dims(&self) -> i32 {
        (self.head_dim as f32 * self.partial_rotary_factor) as i32
    }

    pub fn is_linear_layer(&self, layer_idx: usize) -> bool {
        !(layer_idx + 1).is_multiple_of(self.full_attention_interval)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        !self.mlp_only_layers.contains(&layer_idx)
            && self.num_experts > 0
            && (layer_idx + 1).is_multiple_of(self.decoder_sparse_step)
    }
}

// Cache Types.
/// Mixed cache type for Qwen3Next layers
pub enum Qwen3NextCache {
    Attention(KVCache),
    Linear(GatedDeltaCache),
}

impl HybridLayerCache for Qwen3NextCache {
    fn layer_offset(&self) -> i32 {
        self.offset()
    }

    fn as_attention_mut(&mut self) -> Option<&mut KVCache> {
        match self {
            Qwen3NextCache::Attention(kv) => Some(kv),
            Qwen3NextCache::Linear(_) => None,
        }
    }

    fn with_gated_delta_mut<R>(&mut self, f: impl FnOnce(&mut GatedDeltaCache) -> R) -> Option<R> {
        match self {
            Qwen3NextCache::Linear(gd) => Some(f(gd)),
            Qwen3NextCache::Attention(_) => None,
        }
    }
}

impl Qwen3NextCache {
    pub fn offset(&self) -> i32 {
        match self {
            Qwen3NextCache::Attention(kv) => kv.offset,
            Qwen3NextCache::Linear(gd) => gd.offset,
        }
    }

    pub fn snapshot_into(
        &self,
        snapshot: &mut mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        match self {
            Qwen3NextCache::Attention(kv) => {
                super::hybrid_snapshot::snapshot_attention(kv, snapshot, prefix)
            }
            Qwen3NextCache::Linear(gd) => {
                gd.snapshot_into(snapshot, &format!("{prefix}.linear"));
                Ok(())
            }
        }
    }

    pub fn restore_from(
        &mut self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        match self {
            Qwen3NextCache::Attention(kv) => {
                super::hybrid_snapshot::restore_attention(kv, snapshot, prefix)
            }
            Qwen3NextCache::Linear(gd) => {
                gd.restore_from(snapshot, &format!("{prefix}.linear"));
                Ok(())
            }
        }
    }

    /// Whether a snapshot tensor belongs in a turn-boundary state checkpoint
    /// (issue #3047): the GatedDeltaNet layers' state and convolution window.
    /// The attention layers' rows are taken from a longer snapshot instead.
    ///
    /// Used by: Qwen3-Next `state_checkpoint_from_snapshot`.
    pub fn is_checkpoint_tensor(name: &str) -> bool {
        super::hybrid_snapshot::is_checkpoint_tensor(name)
    }

    /// Rebuild this layer for `checkpoint.token_len()` tokens from a state
    /// checkpoint and a longer whole snapshot of the same conversation (issue
    /// #3047).
    ///
    /// A GatedDeltaNet layer takes the checkpoint's state, which must be
    /// present. An attention layer restores the donor's rows and cuts them
    /// back with [`KVCache::trim`], the same trim a speculative rollback uses.
    ///
    /// Used by: Qwen3-Next `restore_sequence_state_from_checkpoint`.
    pub fn restore_from_checkpoint(
        &mut self,
        checkpoint: &mlxcel_core::generate::ModelStateSnapshot,
        donor: &mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        let (keep, have) = super::hybrid_snapshot::checkpoint_lengths(checkpoint, donor, prefix)?;
        match self {
            Qwen3NextCache::Linear(_) => {
                super::hybrid_snapshot::require_checkpoint_fields(
                    checkpoint,
                    prefix,
                    ["conv_state", "state_cache"],
                )?;
                self.restore_from(checkpoint, prefix)
            }
            Qwen3NextCache::Attention(kv) => {
                super::hybrid_snapshot::restore_attention_from_donor(kv, donor, prefix, keep, have)
            }
        }
    }
}

// GatedDeltaNet - Linear Attention Layer.
/// GatedDeltaNet layer
#[allow(dead_code)]
pub(crate) struct GatedDeltaNet {
    hidden_size: usize,
    num_v_heads: usize,
    num_k_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    key_dim: usize,
    value_dim: usize,
    conv_kernel_size: usize,
    conv_dim: usize,

    conv1d_weight: UniquePtr<MlxArray>,
    in_proj_qkvz: UnifiedLinear,
    in_proj_ba: UnifiedLinear,
    dt_bias: UniquePtr<MlxArray>,
    a_log: UniquePtr<MlxArray>,
    norm: RMSNormGated,
    out_proj: UnifiedLinear,
}

impl GatedDeltaNet {
    fn fix_query_key_value_ordering(
        &self,
        mixed_qkvz: &MlxArray,
        mixed_ba: &MlxArray,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let shape = mlxcel_core::array_shape(mixed_qkvz);
        let batch_dims = &shape[..shape.len() - 1];
        let layout = build_projection_layout(
            batch_dims,
            self.num_k_heads,
            self.head_k_dim,
            self.num_v_heads,
            self.head_v_dim,
        );

        let mixed_qkvz = mlxcel_core::reshape(mixed_qkvz, &layout.mixed_qkvz_shape);
        let mixed_ba = mlxcel_core::reshape(mixed_ba, &layout.mixed_ba_shape);

        // Split qkvz into q, k, v, z
        let mut starts = vec![0i32; layout.mixed_qkvz_shape.len()];
        let mut stops = layout.mixed_qkvz_shape.clone();
        let last_axis = layout.mixed_qkvz_shape.len() - 1;

        starts[last_axis] = layout.q_range.0;
        stops[last_axis] = layout.q_range.1;
        let q = mlxcel_core::slice(&mixed_qkvz, &starts, &stops);

        starts[last_axis] = layout.k_range.0;
        stops[last_axis] = layout.k_range.1;
        let k = mlxcel_core::slice(&mixed_qkvz, &starts, &stops);

        starts[last_axis] = layout.v_range.0;
        stops[last_axis] = layout.v_range.1;
        let v = mlxcel_core::slice(&mixed_qkvz, &starts, &stops);

        starts[last_axis] = layout.z_range.0;
        stops[last_axis] = layout.z_range.1;
        let z = mlxcel_core::slice(&mixed_qkvz, &starts, &stops);

        // Split ba into b, a
        let ba_last_axis = layout.mixed_ba_shape.len() - 1;
        let mut ba_starts = vec![0i32; layout.mixed_ba_shape.len()];
        let mut ba_stops = layout.mixed_ba_shape.clone();

        ba_starts[ba_last_axis] = layout.b_range.0;
        ba_stops[ba_last_axis] = layout.b_range.1;
        let b = mlxcel_core::slice(&mixed_ba, &ba_starts, &ba_stops);

        ba_starts[ba_last_axis] = layout.a_range.0;
        ba_stops[ba_last_axis] = layout.a_range.1;
        let a = mlxcel_core::slice(&mixed_ba, &ba_starts, &ba_stops);

        // Reshape v, z, b, a
        let v = mlxcel_core::reshape(&v, &layout.v_shape);
        let z = mlxcel_core::reshape(&z, &layout.v_shape);
        let b = mlxcel_core::reshape(&b, &layout.ba_final_shape);
        let a = mlxcel_core::reshape(&a, &layout.ba_final_shape);

        (q, k, v, z, b, a)
    }

    fn forward(
        &self,
        inputs: &MlxArray,
        mask: Option<&MlxArray>,
        mut cache: Option<&mut GatedDeltaCache>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(inputs);
        let b = shape[0];
        let s = shape[1];

        // Pre-compute projections
        let qkvz_proj = self.in_proj_qkvz.forward(inputs);
        let ba_proj = self.in_proj_ba.forward(inputs);
        let (q, k, v, z, b_proj, a) = self.fix_query_key_value_ordering(&qkvz_proj, &ba_proj);

        // Get conv state from cache
        let input_dtype = mlxcel_core::array_dtype(&q);
        let conv_state = if let Some(ref c) = cache {
            c.conv_state
                .as_ref()
                .map(|s| mlxcel_core::copy(s.as_ref().unwrap()))
                .unwrap_or_else(|| {
                    mlxcel_core::zeros(
                        &[b, (self.conv_kernel_size - 1) as i32, self.conv_dim as i32],
                        input_dtype,
                    )
                })
        } else {
            mlxcel_core::zeros(
                &[b, (self.conv_kernel_size - 1) as i32, self.conv_dim as i32],
                input_dtype,
            )
        };

        // Concatenate q, k, v for conv
        let q_flat = mlxcel_core::reshape(&q, &[b, s, -1]);
        let k_flat = mlxcel_core::reshape(&k, &[b, s, -1]);
        let v_flat = mlxcel_core::reshape(&v, &[b, s, -1]);
        let qk = concatenate(&q_flat, &k_flat, -1);
        let mixed_qkv = concatenate(&qk, &v_flat, -1);

        // Apply mask if present
        let mixed_qkv = if let Some(m) = mask {
            let m_exp = mlxcel_core::expand_dims(m, -1);
            let zero = mlxcel_core::full_f32(&[1], 0.0, input_dtype);
            mlxcel_core::where_cond(&m_exp, &mixed_qkv, &zero)
        } else {
            mixed_qkv
        };

        // Concatenate with conv state
        let conv_input = concatenate(&conv_state, &mixed_qkv, 1);

        // Update cache with new conv state: a fresh buffer, scheduled now on a
        // long prefill so this layer's full conv_input is not held until the
        // caches are evaluated after the forward (see the helper).
        if let Some(c) = cache.as_deref_mut() {
            let n_keep = (self.conv_kernel_size - 1) as i32;
            c.conv_state = Some(mlxcel_core::utils::materialized_state_tail(
                &conv_input,
                n_keep,
            ));
        }

        // Apply conv1d with SiLU activation
        let conv_out = mlxcel_core::conv1d(
            &conv_input,
            &self.conv1d_weight,
            1,
            0,
            1,
            self.conv_dim as i32,
        );
        let conv_out = silu(&conv_out);

        // Split back into q, k, v
        // Note: MLX slice with stop=-1 means dim_size-1 (excludes last), not "to end"
        // Use actual conv_out seq length for correct slicing
        let conv_out_shape = mlxcel_core::array_shape(&conv_out);
        let conv_seq = conv_out_shape[1];
        let [q_range, k_range, v_range] = split_conv_output_ranges(self.key_dim, self.conv_dim);
        let q_out = mlxcel_core::slice(&conv_out, &[0, 0, q_range.0], &[b, conv_seq, q_range.1]);
        let k_out = mlxcel_core::slice(&conv_out, &[0, 0, k_range.0], &[b, conv_seq, k_range.1]);
        let v_out = mlxcel_core::slice(&conv_out, &[0, 0, v_range.0], &[b, conv_seq, v_range.1]);

        // Reshape to heads
        let q = mlxcel_core::reshape(
            &q_out,
            &[b, s, self.num_k_heads as i32, self.head_k_dim as i32],
        );
        let k = mlxcel_core::reshape(
            &k_out,
            &[b, s, self.num_k_heads as i32, self.head_k_dim as i32],
        );
        let v = mlxcel_core::reshape(
            &v_out,
            &[b, s, self.num_v_heads as i32, self.head_v_dim as i32],
        );

        // Get recurrent state from cache
        let state = cache.as_ref().and_then(|c| {
            c.state_cache
                .as_ref()
                .map(|s| mlxcel_core::copy(s.as_ref().unwrap()))
        });

        // L2-normalize q/k on the fused rms_norm kernel, with the reference
        // l2norm eps (mlx-lm `normalize_qk`).
        let inv_scale = (self.head_k_dim as f32).powf(-0.5);
        let (q, k) = normalize_qk(&q, &k, inv_scale, QK_L2NORM_EPS);

        // Run gated delta update
        let (out, new_state) = gated_delta_update(
            &q,
            &k,
            &v,
            &a,
            &b_proj,
            &self.a_log,
            &self.dt_bias,
            state.as_deref(),
            mask,
        );

        // Update cache state
        if let Some(c) = cache {
            c.state_cache = Some(new_state);
            c.advance(s);
        }

        // Apply norm with gating
        let out = self.norm.forward(&out, Some(&z));
        let out = mlxcel_core::reshape(&out, &[b, s, -1]);

        self.out_proj.forward(&out)
    }

    fn from_weights(
        weights: &WeightMap,
        config: &Qwen3NextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let hidden_size = config.hidden_size;
        let num_v_heads = config.linear_num_value_heads;
        let num_k_heads = config.linear_num_key_heads;
        let head_k_dim = config.linear_key_head_dim;
        let head_v_dim = config.linear_value_head_dim;
        let key_dim = head_k_dim * num_k_heads;
        let value_dim = head_v_dim * num_v_heads;
        let conv_kernel_size = config.linear_conv_kernel_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let group_size = config.group_size();
        let bits = config.bits();

        let conv1d_weight = weights
            .get(&format!("{}.conv1d.weight", prefix))
            .map(|w| {
                let shape = mlxcel_core::array_shape(w);
                if shape.len() >= 3 && shape[shape.len() - 1] != 1 {
                    mlxcel_core::swap_axes(w, -1, -2)
                } else {
                    mlxcel_core::copy(w)
                }
            })
            .ok_or_else(|| format!("Missing conv1d weight: {}", prefix))?;

        let in_proj_qkvz = UnifiedLinear::from_weights(
            weights,
            &format!("{}.in_proj_qkvz", prefix),
            group_size,
            bits,
        )?;

        let in_proj_ba = UnifiedLinear::from_weights(
            weights,
            &format!("{}.in_proj_ba", prefix),
            group_size,
            bits,
        )?;

        let dt_bias = weights
            .get(&format!("{}.dt_bias", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing dt_bias: {}", prefix))?;

        let a_log = weights
            .get(&format!("{}.A_log", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing A_log: {}", prefix))?;

        let norm_weight = weights
            .get(&format!("{}.norm.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing norm weight: {}", prefix))?;

        let out_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.out_proj", prefix),
            group_size,
            bits,
        )?;

        Ok(Self {
            hidden_size,
            num_v_heads,
            num_k_heads,
            head_k_dim,
            head_v_dim,
            key_dim,
            value_dim,
            conv_kernel_size,
            conv_dim,
            conv1d_weight,
            in_proj_qkvz,
            in_proj_ba,
            dt_bias,
            a_log,
            norm: RMSNormGated::new(norm_weight, config.rms_norm_eps),
            out_proj,
        })
    }
}

// Attention with Gated Output.
pub(crate) struct Qwen3NextAttention {
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    o_proj: UnifiedLinear,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_dims: i32,
    rope_base: f32,
    /// YaRN frequency table (float32 `[rope_dims / 2]`, the divisors
    /// `fast_rope_with_freqs` takes), set by [`Self::set_yarn_rope`] for a
    /// Qwen 3.5 checkpoint whose `rope_parameters` declare `yarn` (#3215).
    /// `None` for every other user of this attention, which keeps the plain
    /// `rope_base` rotation.
    rope_freqs: Option<UniquePtr<MlxArray>>,
    /// The YaRN attention factor: multiplies the first `rope_dims` lanes of
    /// Q and K before the rotation, the pass-through lanes untouched, as
    /// transformers and mlx-vlm do. `1.0` when `rope_freqs` is `None`.
    rope_attention_factor: f32,
    /// Optional interleaved MRoPE for VLM (Qwen3.5 VLM)
    pub(crate) mrope: Option<super::qwen3_vl::InterleavedMRoPE>,
    /// Rotate a `B = 1` verify block's Q and K one row at a time, as classic
    /// decode does, instead of in one call. Set once at construction from
    /// `cuda_is_available()`: on CUDA, MLX rotates an `L = 1` row with its
    /// `rope_single` kernel and a wider block with the general `rope` kernel,
    /// and the two occasionally round a bf16 element differently (#2191).
    pub(crate) verify_rope_rows: bool,
}

impl Qwen3NextAttention {
    #[cfg(test)]
    pub(crate) fn qk_norms(&self) -> [&RMSNorm; 2] {
        [&self.q_norm, &self.k_norm]
    }

    pub(crate) fn preserve_norm_input_dtype(&mut self) {
        self.q_norm.preserve_input_dtype();
        self.k_norm.preserve_input_dtype();
    }

    /// Head counts and head dim for [`prefill_causal_mask`] (#3051).
    pub(crate) fn prefill_attention(&self) -> PrefillAttention {
        PrefillAttention {
            q_heads: self.num_heads,
            kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            value_dim: self.head_dim,
            sinks: false,
        }
    }

    /// Rotate with a YaRN frequency table and attention factor instead of
    /// the plain `rope_base` rotation (Blaizzy/mlx-vlm#2649).
    ///
    /// `freqs` is the float32 `[rope_dims / 2]` divisor table
    /// `rope_utils::yarn_rope_setup` builds. Every non-MRoPE path of this
    /// attention then rotates through it: the standard path, the per-row
    /// verify paths and native batched decode. The MRoPE path takes the same
    /// values through `InterleavedMRoPE::with_inv_freq`.
    ///
    /// Used by: Qwen 3.5 (`Qwen35DecoderLayer::from_weights`). Not used by
    /// Qwen3-Next, Qwen4-Exp or the Qwen3-Omni talker, which keep `None`.
    pub(crate) fn set_yarn_rope(&mut self, freqs: UniquePtr<MlxArray>, attention_factor: f32) {
        self.rope_freqs = Some(freqs);
        self.rope_attention_factor = attention_factor;
    }

    /// The YaRN table and attention factor, when [`Self::set_yarn_rope`] set
    /// them.
    pub(crate) fn yarn_rope(&self) -> Option<(&MlxArray, f32)> {
        self.rope_freqs
            .as_deref()
            .map(|freqs| (freqs, self.rope_attention_factor))
    }

    /// Multiply the first `rope_dims` lanes of a `[.., D]` Q or K block by
    /// the YaRN attention factor and leave the pass-through lanes as they
    /// are. The scalar is materialized in the block's own dtype. Shared with
    /// the Qwen 3.5 MTP drafter layer through
    /// [`mlxcel_core::rope_lanes::scale_rotary_lanes`] (issue #3479).
    fn scale_rotary_lanes(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        mlxcel_core::rope_lanes::scale_rotary_lanes(x, self.rope_dims, self.rope_attention_factor)
    }

    /// The standard rotation of a `[B, H, L, D]` block at `offset`: the
    /// YaRN table when one is set, the plain `rope_base` rotation otherwise.
    pub(crate) fn rope(&self, x: &MlxArray, offset: i32) -> UniquePtr<MlxArray> {
        match &self.rope_freqs {
            Some(freqs) => mlxcel_core::fast_rope_with_freqs(
                &self.scale_rotary_lanes(x),
                self.rope_dims,
                false,
                1.0,
                offset,
                freqs,
            ),
            None => mlxcel_core::fast_rope(x, self.rope_dims, false, self.rope_base, 1.0, offset),
        }
    }

    /// [`verify_rope::fast_rope_rows_like_decode`] through the same choice of
    /// table as [`Self::rope`].
    pub(crate) fn rope_rows_like_decode(&self, x: &MlxArray, offset: i32) -> UniquePtr<MlxArray> {
        match &self.rope_freqs {
            Some(freqs) => verify_rope::fast_rope_rows_like_decode_with_freqs(
                &self.scale_rotary_lanes(x),
                self.rope_dims,
                freqs,
                offset,
            ),
            None => {
                verify_rope::fast_rope_rows_like_decode(x, self.rope_dims, self.rope_base, offset)
            }
        }
    }

    /// The interleaved-MRoPE rotation of `[B, H, L, D]` queries and keys:
    /// only the first `rope_dims` lanes rotate. A YaRN attention factor
    /// arrives inside `mrope`'s cos and sin, so it scales exactly those
    /// lanes.
    pub(crate) fn apply_mrope(
        &self,
        mrope: &super::qwen3_vl::InterleavedMRoPE,
        position_ids: &MlxArray,
        queries: &MlxArray,
        keys: &MlxArray,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let q_shape = mlxcel_core::array_shape(queries);
        let (b, l) = (q_shape[0], q_shape[2]);
        let (cos, sin) = mrope.forward(position_ids);
        let embed_dtype = mlxcel_core::array_dtype(queries);
        let cos = mlxcel_core::astype(&cos, embed_dtype);
        let sin = mlxcel_core::astype(&sin, embed_dtype);
        // Partial rotary: only apply to first rope_dims dimensions
        let rotary_dim = self.rope_dims;
        let q_rot = mlxcel_core::slice(queries, &[0, 0, 0, 0], &[b, self.num_heads, l, rotary_dim]);
        let q_pass = mlxcel_core::slice(
            queries,
            &[0, 0, 0, rotary_dim],
            &[b, self.num_heads, l, self.head_dim],
        );
        let k_rot = mlxcel_core::slice(keys, &[0, 0, 0, 0], &[b, self.num_kv_heads, l, rotary_dim]);
        let k_pass = mlxcel_core::slice(
            keys,
            &[0, 0, 0, rotary_dim],
            &[b, self.num_kv_heads, l, self.head_dim],
        );
        let (q_embed, k_embed) =
            super::qwen3_vl::apply_multimodal_rotary_pos_emb(&q_rot, &k_rot, &cos, &sin);
        (
            mlxcel_core::concatenate(&q_embed, &q_pass, -1),
            mlxcel_core::concatenate(&k_embed, &k_pass, -1),
        )
    }

    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_position_ids(x, cache, mask, None)
    }

    /// Forward with optional MRoPE position_ids [3, batch, seq_len]
    /// Used by: Qwen3Next (text-only, position_ids=None), Qwen3.5 VLM (with MRoPE position_ids)
    pub(crate) fn forward_with_position_ids(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
        position_ids: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_position_ids_verify(x, cache, mask, position_ids, false, None)
    }

    /// Variant of [`Self::forward_with_position_ids`] that opts into the
    /// MTP target-verify attention path when `target_verify` is set.
    ///
    /// `target_verify == false` is byte-identical to
    /// [`Self::forward_with_position_ids`] (the standard decode / prefill
    /// path). `target_verify == true` with a multi-token verify block routes
    /// scaled-dot-product attention through the per-query-position causal
    /// loop in [`Self::forward_hidden_with_position_ids_verify`], mirroring
    /// upstream `Qwen3_5Attention.__call__`'s `target_verify and L > 1`
    /// branch (https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/qwen3_5/language.py). This eliminates
    /// the batched-SDPA-vs-decode logit drift that flips speculative
    /// accept/reject decisions away from the drafter-less greedy pass.
    ///
    /// `row_valid_ends` carries the per-row logical valid end for a ragged
    /// batched verify round (issue #2442): rows below the shared physical
    /// cache offset keep only a shorter contiguous prefix, and the block's
    /// queries rotate and attend at each row's own logical positions.
    ///
    /// Used by: `Qwen35DecoderLayer::forward_with_capture` (the Qwen 3.5 MTP
    /// verify pass), and the per-row DFlash verify round.
    pub(crate) fn forward_with_position_ids_verify(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
        position_ids: Option<&MlxArray>,
        target_verify: bool,
        row_valid_ends: Option<&[i32]>,
    ) -> UniquePtr<MlxArray> {
        let output = self.forward_hidden_with_position_ids_verify(
            x,
            cache,
            mask,
            position_ids,
            target_verify,
            row_valid_ends,
        );
        let out = self.o_proj.forward(&output);
        #[cfg(test)]
        verify_rope::capture::record("o_proj", &out);
        out
    }

    pub(crate) fn forward_hidden_with_position_ids(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
        position_ids: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_hidden_with_position_ids_verify(x, cache, mask, position_ids, false, None)
    }

    /// Native multi-sequence decode for the tensor-parallel Qwen 3.5 runtime.
    ///
    /// The query projection carries a sigmoid gate beside each attention
    /// head, so this prepares the split query and gate before routing the Q/K/V
    /// tensors through the shared batched attention primitive. Output
    /// projection remains with the TP runtime because its weight is gathered
    /// across ranks there.
    pub(crate) fn forward_hidden_batched(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        mask: Option<&MlxArray>,
        context: &str,
        layer_idx: usize,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let batch = shape[0];
        let seq_len = shape[1];
        let q_proj = self.q_proj.forward(x);
        let q_proj = mlxcel_core::reshape(&q_proj, &[batch, seq_len, self.num_heads, -1]);
        let q = mlxcel_core::slice(
            &q_proj,
            &[0, 0, 0, 0],
            &[batch, seq_len, self.num_heads, self.head_dim],
        );
        let projected_dim = mlxcel_core::array_shape(&q_proj)[3];
        let gate = mlxcel_core::slice(
            &q_proj,
            &[0, 0, 0, self.head_dim],
            &[batch, seq_len, self.num_heads, projected_dim],
        );
        let gate = mlxcel_core::reshape(&gate, &[batch, seq_len, -1]);
        let q = mlxcel_core::reshape(&q, &[batch, seq_len, self.num_heads * self.head_dim]);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);
        let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
            caches, seq_len, 0, context, layer_idx,
        );
        let output = mlxcel_core::batched_decode::forward_split_attention(
            self, &q, &k, &v, caches, &metadata, mask,
        );
        mlxcel_core::multiply(&output, &mlxcel_core::sigmoid(&gate))
    }

    pub(crate) fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        context: &str,
        layer_idx: usize,
    ) -> UniquePtr<MlxArray> {
        let hidden = self.forward_hidden_batched(x, caches, None, context, layer_idx);
        self.o_proj.forward(&hidden)
    }

    /// Treat the stored Q/K norm weights as offsets from one
    /// ([`RMSNorm::from_offset`]): for checkpoints saved without the `+ 1`
    /// shift, in place of a `sanitize_weights` pass over the weight map.
    ///
    /// Used by: `Qwen35SequenceTower`
    pub(crate) fn use_offset_qk_norms(&mut self) {
        for norm in [&mut self.q_norm, &mut self.k_norm] {
            *norm = RMSNorm::from_offset(&norm.weight, norm.eps);
        }
    }

    /// Attention over a complete sequence at positions `0..L`, without a
    /// cache. `mask` is an additive or boolean SDPA mask; `None` is causal.
    ///
    /// Returns the projected output and the normalized, rotated queries as
    /// `[B, L, num_heads, head_dim]`.
    ///
    /// Used by: `Qwen35SequenceTower`
    pub(crate) fn forward_sequence(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let (queries, keys, values, gate) = self.project_heads(x, b, l);
        let queries = self.rope(&queries, 0);
        let keys = self.rope(&keys, 0);
        let attended = match mask {
            Some(_) => {
                mlxcel_core::layers::attention(&queries, &keys, &values, self.scale, mask, 0.0, 0)
            }
            None => mlxcel_core::causal_attention(&queries, &keys, &values, self.scale, 0.0, 0),
        };
        let output = mlxcel_core::transpose_axes(&attended, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, l, -1]);
        let output = mlxcel_core::multiply(&output, &mlxcel_core::sigmoid(&gate));
        (
            self.o_proj.forward(&output),
            mlxcel_core::transpose_axes(&queries, &[0, 2, 1, 3]),
        )
    }

    /// Queries and keys (normalized, before RoPE) and values, each
    /// `[B, H, L, D]`, and the output gate `[B, L, H * D]` (before the
    /// sigmoid).
    #[allow(clippy::type_complexity)]
    fn project_heads(
        &self,
        x: &MlxArray,
        b: i32,
        l: i32,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        // Q projection with gating: [B, L, D] -> [B, L, 2 * num_heads * head_dim]
        let q_proj_output = self.q_proj.forward(x);
        let q_proj_reshaped = mlxcel_core::reshape(&q_proj_output, &[b, l, self.num_heads, -1]);

        // Split into queries and gate
        let queries = mlxcel_core::slice(
            &q_proj_reshaped,
            &[0, 0, 0, 0],
            &[b, l, self.num_heads, self.head_dim],
        );
        // Note: MLX slice stop=-1 means dim_size-1 (excludes last), not "to end"
        let q_last_dim = mlxcel_core::array_shape(&q_proj_reshaped)[3];
        let gate = mlxcel_core::slice(
            &q_proj_reshaped,
            &[0, 0, 0, self.head_dim],
            &[b, l, self.num_heads, q_last_dim],
        );
        let gate = mlxcel_core::reshape(&gate, &[b, l, -1]);

        let keys = self.k_proj.forward(x);
        let values = self.v_proj.forward(x);

        // Reshape and apply Q/K norms
        let queries = mlxcel_core::reshape(&queries, &[b, l, self.num_heads, self.head_dim]);
        let keys = mlxcel_core::reshape(&keys, &[b, l, self.num_kv_heads, self.head_dim]);
        let values = mlxcel_core::reshape(&values, &[b, l, self.num_kv_heads, self.head_dim]);

        let queries = self.q_norm.forward(&queries);
        let keys = self.k_norm.forward(&keys);

        // Transpose to [B, H, L, D]
        let queries = mlxcel_core::transpose_axes(&queries, &[0, 2, 1, 3]);
        let keys = mlxcel_core::transpose_axes(&keys, &[0, 2, 1, 3]);
        let values = mlxcel_core::transpose_axes(&values, &[0, 2, 1, 3]);
        (queries, keys, values, gate)
    }

    /// Hidden-state attention forward with an opt-in MTP target-verify path.
    ///
    /// When `target_verify` is `true` and the query block spans more than one
    /// position (`l > 1`), scaled-dot-product attention is computed **per
    /// query position**: query `i` attends only to keys/values
    /// `[.. prefix_len + i + 1]`, exactly as it would during single-token
    /// decode. This is a faithful port of upstream's
    /// `target_verify and L > 1` attention branch and guarantees the verify
    /// logits match the per-token decode logits bit-for-bit modulo the
    /// kernel's own reduction order, so the speculative walk's greedy argmax
    /// agrees with the drafter-less greedy decode.
    ///
    /// When `target_verify` is `false`, the body is byte-identical to the
    /// historical [`Self::forward_hidden_with_position_ids`] decode path.
    pub(crate) fn forward_hidden_with_position_ids_verify(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
        position_ids: Option<&MlxArray>,
        target_verify: bool,
        row_valid_ends: Option<&[i32]>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let (mut queries, mut keys, values, gate) = self.project_heads(x, b, l);

        let offset = cache.offset;

        // Per-row (ragged) batched verify round (issue #2442): rows whose
        // logical valid end lags the shared physical cache offset keep only a
        // shorter contiguous prefix, so the block's queries and keys rotate at
        // each row's own positions instead of the shared offset.
        let divergent_rows: Option<&[i32]> = row_valid_ends.filter(|ends| {
            target_verify
                && l > 1
                && ends.len() == b as usize
                && ends.iter().any(|&end| end != offset)
        });

        // Apply RoPE (standard or MRoPE with position_ids)
        if let (Some(mrope), Some(pos_ids)) = (&self.mrope, position_ids) {
            assert!(
                divergent_rows.is_none(),
                "per-row DFlash verify is not supported with MRoPE position ids"
            );
            // Interleaved MRoPE for VLM
            (queries, keys) = self.apply_mrope(mrope, pos_ids, &queries, &keys);
        } else if let Some(ends) = divergent_rows {
            // Each row rotates its window at its own logical positions, so the
            // relative RoPE distance to that row's valid history stays what a
            // B = 1 chain would see.
            queries = self.apply_rope_per_row(&queries, ends);
            keys = self.apply_rope_per_row(&keys, ends);
        } else if target_verify && l > 1 && b == 1 && self.verify_rope_rows {
            // Verify block on CUDA: rotate each row through the same `L = 1`
            // call classic decode makes for that token, so the block's
            // rotated K, which the KV cache keeps for every accepted token,
            // is byte-identical to the chain's (#2191). `B > 1` blocks keep
            // the block call: batched classic decode does not take the
            // single-row kernel either.
            queries = self.rope_rows_like_decode(&queries, offset);
            keys = self.rope_rows_like_decode(&keys, offset);
        } else {
            // Standard RoPE with offset
            queries = self.rope(&queries, offset);
            keys = self.rope(&keys, offset);
        }

        #[cfg(test)]
        {
            verify_rope::capture::record("q_rope", &queries);
            verify_rope::capture::record("k_rope", &keys);
        }

        // Update KV cache
        let (cache_k, cache_v) = cache.update_and_fetch(keys, values);

        // Scaled dot-product attention.
        //
        // MTP target-verify path: when verifying a multi-token
        // draft block, attention is computed per query position so each
        // position sees exactly the prefix it would see during single-token
        // decode. This mirrors upstream `Qwen3_5Attention.__call__`'s
        // `target_verify and L > 1` branch and keeps the verify logits from
        // drifting away from the drafter-less greedy decode.
        let attn_out = if let Some(ends) = divergent_rows {
            self.attend_per_position_rows(&queries, &cache_k, &cache_v, offset, ends)
        } else if target_verify && l > 1 {
            self.attend_per_position(&queries, &cache_k, &cache_v)
        } else if l > 1 && mask.is_none() {
            mlxcel_core::causal_attention(&queries, &cache_k, &cache_v, self.scale, 0.0, 0)
        } else {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &queries, &cache_k, &cache_v, self.scale, mask_ptr, 0.0, 0,
                )
            }
        };

        #[cfg(test)]
        verify_rope::capture::record("attn", &attn_out);

        // Transpose back and reshape
        let output = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, l, -1]);

        // Apply sigmoid gating to output
        let gate_sigmoid = mlxcel_core::sigmoid(&gate);
        mlxcel_core::multiply(&output, &gate_sigmoid)
    }

    /// Per-query-position causal attention for the MTP target-verify pass.
    ///
    /// `queries`/`keys`/`values` are `[B, H, L_q, D]` / `[B, H_kv, L_kv, D]`
    /// after the KV cache update, so `L_kv = prefix_len + L_q`. For each
    /// query position `i` we attend `queries[:, :, i:i+1, :]` to the
    /// causal prefix `keys[:, :, .. prefix_len + i + 1, :]` (and the matching
    /// `values` slice) with no mask — the slice itself enforces causality, so
    /// each position computes exactly the attention it would compute during
    /// single-token decode. Results are concatenated back along the query
    /// axis into `[B, H, L_q, D]`.
    ///
    /// Faithful port of upstream
    /// https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/qwen3_5/language.py (Qwen3_5Attention.__call__)
    /// (`target_verify and L > 1` branch). This is the load-bearing fix for
    /// Qwen 3.5 MTP verification drift / sampling parity.
    fn attend_per_position(
        &self,
        queries: &MlxArray,
        keys: &MlxArray,
        values: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let q_shape = mlxcel_core::array_shape(queries);
        let k_shape = mlxcel_core::array_shape(keys);
        let v_shape = mlxcel_core::array_shape(values);
        let b = q_shape[0];
        let n_q_heads = q_shape[1];
        let l_q = q_shape[2];
        let head_dim = q_shape[3];
        let n_kv_heads = k_shape[1];
        let l_kv = k_shape[2];
        let prefix_len = l_kv - l_q;

        let mut out: Option<UniquePtr<MlxArray>> = None;
        for i in 0..l_q {
            // queries[:, :, i:i+1, :]
            let q_i = mlxcel_core::slice(queries, &[0, 0, i, 0], &[b, n_q_heads, i + 1, head_dim]);
            // keys/values[:, :, : prefix_len + i + 1, :]
            let kv_len = prefix_len + i + 1;
            let k_i = mlxcel_core::slice(keys, &[0, 0, 0, 0], &[b, n_kv_heads, kv_len, head_dim]);
            let v_i =
                mlxcel_core::slice(values, &[0, 0, 0, 0], &[b, n_kv_heads, kv_len, v_shape[3]]);
            // Single-query attention, no mask: the K/V slice is already the
            // exact causal prefix, matching the single-token decode call.
            let attn_i = mlxcel_core::layers::attention(&q_i, &k_i, &v_i, self.scale, None, 0.0, 0);
            out = Some(match out {
                None => attn_i,
                Some(prev) => mlxcel_core::concatenate(&prev, &attn_i, 2),
            });
        }
        out.expect("attend_per_position requires l_q >= 1")
    }

    /// Rotate `[B, H, L, D]` query or key rows at per-row start offsets.
    ///
    /// Used by the per-row DFlash verify round (issue #2442): after a ragged
    /// accept, row `r`'s window starts at its own logical valid end
    /// `row_valid_ends[r]`, not at the shared physical cache offset.
    fn apply_rope_per_row(&self, x: &MlxArray, row_valid_ends: &[i32]) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        debug_assert_eq!(shape.len(), 4, "rope input must be [B, H, L, D]");
        let b = shape[0] as usize;
        debug_assert_eq!(
            b,
            row_valid_ends.len(),
            "apply_rope_per_row: one offset per batch row"
        );
        if b == 1 {
            return self.rope(x, row_valid_ends[0]);
        }
        let mut out: Option<UniquePtr<MlxArray>> = None;
        for (r, &offset) in row_valid_ends.iter().enumerate() {
            let row = mlxcel_core::slice(
                x,
                &[r as i32, 0, 0, 0],
                &[r as i32 + 1, shape[1], shape[2], shape[3]],
            );
            let rotated = self.rope(&row, offset);
            out = Some(match out {
                None => rotated,
                Some(prev) => mlxcel_core::concatenate(&prev, &rotated, 0),
            });
        }
        out.expect("apply_rope_per_row requires b >= 1")
    }

    /// Per-query-position causal attention for a ragged batched verify block
    /// (issue #2442).
    ///
    /// Row `r` keeps a contiguous valid history `[0, row_valid_ends[r])`, a
    /// stale gap up to the shared physical `offset`, and this block's keys at
    /// `[offset, offset + j]` for query `j`. One additive mask
    /// (`build_divergent_row_mask`) encodes all three, and query `j` slices the
    /// exact key width it would see in a B = 1 chain. Both blocks of
    /// [0, offset + j + 1) that a row must not see are `-inf`.
    fn attend_per_position_rows(
        &self,
        queries: &MlxArray,
        keys: &MlxArray,
        values: &MlxArray,
        offset: i32,
        row_valid_ends: &[i32],
    ) -> UniquePtr<MlxArray> {
        let q_shape = mlxcel_core::array_shape(queries);
        let k_shape = mlxcel_core::array_shape(keys);
        let v_shape = mlxcel_core::array_shape(values);
        let b = q_shape[0];
        let n_q_heads = q_shape[1];
        let l_q = q_shape[2];
        let head_dim = q_shape[3];
        let n_kv_heads = k_shape[1];
        debug_assert_eq!(
            row_valid_ends.len(),
            b as usize,
            "attend_per_position_rows: one valid end per batch row"
        );
        let no_padding = vec![0_i32; b as usize];
        let mask = mlxcel_core::utils::build_divergent_row_mask(
            l_q,
            offset,
            row_valid_ends,
            &no_padding,
            None,
        );

        let mut out: Option<UniquePtr<MlxArray>> = None;
        for j in 0..l_q {
            let q_j = mlxcel_core::slice(queries, &[0, 0, j, 0], &[b, n_q_heads, j + 1, head_dim]);
            let kv_len = offset + j + 1;
            let k_j = mlxcel_core::slice(keys, &[0, 0, 0, 0], &[b, n_kv_heads, kv_len, head_dim]);
            let v_j =
                mlxcel_core::slice(values, &[0, 0, 0, 0], &[b, n_kv_heads, kv_len, v_shape[3]]);
            let mask_j = mlxcel_core::slice(&mask, &[0, 0, j, 0], &[b, 1, j + 1, kv_len]);
            let attn_j =
                mlxcel_core::layers::attention(&q_j, &k_j, &v_j, self.scale, Some(&mask_j), 0.0, 0);
            out = Some(match out {
                None => attn_j,
                Some(prev) => mlxcel_core::concatenate(&prev, &attn_j, 2),
            });
        }
        out.expect("attend_per_position_rows requires l_q >= 1")
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &Qwen3NextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();

        let q_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.q_proj", prefix), group_size, bits)?;
        let k_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.k_proj", prefix), group_size, bits)?;
        let v_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.v_proj", prefix), group_size, bits)?;
        let o_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.o_proj", prefix), group_size, bits)?;

        let q_norm_weight = weights
            .get(&format!("{}.q_norm.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing q_norm weight: {}", prefix))?;
        let k_norm_weight = weights
            .get(&format!("{}.k_norm.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing k_norm weight: {}", prefix))?;

        let head_dim = config.head_dim as i32;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm: RMSNorm::new(q_norm_weight, config.rms_norm_eps),
            k_norm: RMSNorm::new(k_norm_weight, config.rms_norm_eps),
            num_heads: config.num_attention_heads as i32,
            num_kv_heads: config.num_key_value_heads as i32,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope_dims: config.rope_dims(),
            rope_base: config.rope_theta,
            rope_freqs: None,
            rope_attention_factor: 1.0,
            mrope: None,
            verify_rope_rows: mlxcel_core::cuda_is_available(),
        })
    }
}

impl mlxcel_core::batched_decode::SplitAttention for Qwen3NextAttention {
    fn split_shape(&self) -> mlxcel_core::batched_decode::SplitAttentionShape {
        mlxcel_core::batched_decode::SplitAttentionShape {
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
        }
    }

    fn qk_norm_heads(
        &self,
        q: UniquePtr<MlxArray>,
        k: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        (self.q_norm.forward(&q), self.k_norm.forward(&k))
    }

    fn rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        if let Some(freqs) = &self.rope_freqs {
            let rotate = |x: &MlxArray| {
                mlxcel_core::fast_rope_batched_with_freqs(
                    &self.scale_rotary_lanes(x),
                    self.rope_dims,
                    false,
                    1.0,
                    offsets,
                    freqs,
                )
            };
            return (rotate(q), rotate(k));
        }
        (
            mlxcel_core::fast_rope_batched(q, self.rope_dims, false, self.rope_base, 1.0, offsets),
            mlxcel_core::fast_rope_batched(k, self.rope_dims, false, self.rope_base, 1.0, offsets),
        )
    }
}

// MLP and MoE Layers.
/// Dense MLP layer
pub(crate) struct MLP {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl MLP {
    pub(crate) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gated = self.forward_hidden(x);
        self.down_proj.forward(&gated)
    }

    pub(crate) fn forward_hidden(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = silu(&self.gate_proj.forward(x));
        let up = self.up_proj.forward(x);
        mlxcel_core::multiply(&gate, &up)
    }

    /// [`Self::forward`] with each of the three projections formed by
    /// `project(linear, input)` instead of `linear.forward(input)`.
    ///
    /// Used by: the Qwen4-Exp MoE shared expert of a speculative verify block
    /// (`qwen4_exp_moe.rs`, issue #4336).
    pub(crate) fn forward_with(
        &self,
        x: &MlxArray,
        project: impl Fn(&UnifiedLinear, &MlxArray) -> UniquePtr<MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let gate = silu(&project(&self.gate_proj, x));
        let up = project(&self.up_proj, x);
        project(&self.down_proj, &mlxcel_core::multiply(&gate, &up))
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &Qwen3NextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();

        Ok(Self {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.gate_proj", prefix),
                group_size,
                bits,
            )?,
            up_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.up_proj", prefix),
                group_size,
                bits,
            )?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.down_proj", prefix),
                group_size,
                bits,
            )?,
        })
    }
}

/// SwitchLinear for MoE experts (falls back to gather_mm for non-quantized)
pub(crate) enum SwitchLinear {
    Quantized {
        weight: UniquePtr<MlxArray>,
        scales: UniquePtr<MlxArray>,
        biases: UniquePtr<MlxArray>,
        group_size: i32,
        bits: i32,
    },
    /// A block-float plane (mxfp4, nvfp4 or mxfp8: `uint8` scales and no
    /// `.biases`). The shared expert linear loads it: it infers the mode and
    /// group size from the shapes and carries the per-expert scales such a
    /// plane can come with.
    BlockFloat(crate::models::switch_layers::SwitchLinear),
    Regular {
        weight: UniquePtr<MlxArray>,
    },
}

impl SwitchLinear {
    /// The bit width of a quantized stack (affine or block-float), `None`
    /// for a dense one.
    ///
    /// Used by: [`SwitchGLU::widest_quantized_bits`].
    pub(crate) fn quantized_bits(&self) -> Option<i32> {
        match self {
            Self::Quantized { bits, .. } => Some(*bits),
            Self::BlockFloat(stack) => stack.quantized_bits(),
            Self::Regular { .. } => None,
        }
    }

    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        sorted: bool,
    ) -> UniquePtr<MlxArray> {
        match self {
            Self::BlockFloat(linear) => linear.forward(x, indices, sorted),
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => unsafe {
                mlxcel_core::gather_qmm(
                    x,
                    weight,
                    scales,
                    biases
                        .as_ref()
                        .map(|b| b as *const _)
                        .unwrap_or(std::ptr::null()),
                    std::ptr::null(),
                    indices as *const _,
                    true,
                    *group_size,
                    *bits,
                    sorted,
                    "affine",
                    std::ptr::null(),
                )
            },
            Self::Regular { weight } => {
                let wt = mlxcel_core::swap_axes(weight, -1, -2);
                unsafe {
                    mlxcel_core::gather_mm(x, &wt, std::ptr::null(), indices as *const _, sorted)
                }
            }
        }
    }

    /// (weight, scales, biases, group_size, bits) for the affine-quantized
    /// variant; `None` for `Regular` (the fused MoE kernel needs quantized
    /// parts). The variant carries no `mode`: it is always affine here.
    pub(crate) fn quantized_parts(&self) -> Option<(&MlxArray, &MlxArray, &MlxArray, i32, i32)> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => Some((weight, scales, biases, *group_size, *bits)),
            // The fused kernel reads affine planes only.
            Self::BlockFloat(_) | Self::Regular { .. } => None,
        }
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &Qwen3NextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let weight = weights
            .get(&format!("{}.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing weight: {}", prefix))?;
        let scales_key = format!("{}.scales", prefix);
        if weights.contains_key(&scales_key) {
            let (group_size, bits) = (config.group_size(), config.bits());
            // Bound the declared pair here, where it is stored: this type never
            // reaches `reconcile_quantization_layout` and hands the stored pair
            // to `gather_qmm` (issue #958). It is reached with four different
            // config sources (Qwen3Next, Qwen3.5 through
            // `to_qwen3next_config`, Qwen4-Exp through its per-module
            // `loader_config`, and the synthesized bridge config in
            // `audio/qwen3_omni_moe/talker.rs`), so bounding the producer would
            // not have covered it.
            validate_expert_quantization_params(prefix, group_size, bits)?;
            // A block-float export (mlx-lm `mxfp4` / `nvfp4` / `mxfp8`) has
            // `uint8` scales and no zero-point biases. This type's own
            // variant is affine; hand such a plane to the shared loader. An
            // affine plane that lost its biases has float scales and is still
            // refused below, as before.
            let scales_ref = weights.get(&scales_key).unwrap();
            if !weights.contains_key(&format!("{}.biases", prefix))
                && mlxcel_core::array_dtype(scales_ref) == dtype::UINT8
            {
                return crate::models::switch_layers::SwitchLinear::from_weights(
                    weights, prefix, group_size, bits,
                )
                .map(Self::BlockFloat);
            }
            let scales = mlxcel_core::copy(scales_ref);
            let biases = weights
                .get(&format!("{}.biases", prefix))
                .map(|w| mlxcel_core::copy(w))
                .ok_or_else(|| format!("Missing biases: {}", prefix))?;
            // gather_qmm throws on a non-uint32 packed plane (issue #4119).
            crate::models::switch_layers::check_expert_plane_dtypes(
                prefix, &weight, &scales, true,
            )?;
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            })
        } else {
            crate::models::switch_layers::refuse_cpu_half_expert_plane(prefix, &weight)?;
            Ok(Self::Regular { weight })
        }
    }
}

/// SwitchGLU: SwiGLU with stacked expert weights
pub(crate) struct SwitchGLU {
    gate_proj: SwitchLinear,
    up_proj: SwitchLinear,
    down_proj: SwitchLinear,
}

impl SwitchGLU {
    pub(crate) fn forward(&self, x: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
        self.forward_with_sort(x, indices, true)
    }

    /// The widest bit width among the quantized stacks, `None` when all
    /// three are dense. A stack too narrow to pack can stay dense next to
    /// quantized ones.
    ///
    /// Used by: Qwen4-Exp (`Qwen4ExpMoeBlock::routed_expert_bits`, issue #4336).
    pub(crate) fn widest_quantized_bits(&self) -> Option<i32> {
        [&self.gate_proj, &self.up_proj, &self.down_proj]
            .into_iter()
            .filter_map(SwitchLinear::quantized_bits)
            .max()
    }

    /// [`Self::forward`] with the expert-sorted gather under the caller's
    /// control. Sorting groups the rows of one expert into one gathered
    /// matmul, which reduces in a different order than the row-by-row gather
    /// a single token takes; a speculative verify block that must match
    /// single-token decode byte for byte passes `allow_sort = false`
    /// (`qwen4_exp`, issue #2880).
    ///
    /// Used by: Qwen3Next, Qwen3.5, Qwen4-Exp
    pub(crate) fn forward_with_sort(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        allow_sort: bool,
    ) -> UniquePtr<MlxArray> {
        let indices_shape = mlxcel_core::array_shape(indices);
        let n_tokens = indices_shape[0];
        let top_k = indices_shape[1];
        let total = n_tokens * top_k;
        let do_sort = allow_sort && total >= 64;

        // Expand x: [n_tokens, hidden] -> [n_tokens, 1, 1, hidden]
        let x_exp = mlxcel_core::expand_dims(x, -2);
        let x_exp = mlxcel_core::expand_dims(&x_exp, -3);

        if do_sort {
            // Sort for better memory access
            let (sorted_x, sorted_idx, inv_order) = self.gather_sort(&x_exp, indices);
            let x_gate = self.gate_proj.forward(&sorted_x, &sorted_idx, true);
            let x_up = self.up_proj.forward(&sorted_x, &sorted_idx, true);
            let activated = mlxcel_core::compiled_swiglu_activation(&x_gate, &x_up);
            let output = self.down_proj.forward(&activated, &sorted_idx, true);
            self.scatter_unsort(&output, &inv_order, &indices_shape)
        } else {
            let x_gate = self.gate_proj.forward(&x_exp, indices, false);
            let x_up = self.up_proj.forward(&x_exp, indices, false);
            let activated = mlxcel_core::compiled_swiglu_activation(&x_gate, &x_up);
            let output = self.down_proj.forward(&activated, indices, false);
            mlxcel_core::squeeze_axis(&output, -2)
        }
    }

    /// The sorted branch of [`Self::forward_with_sort`] for rows already in
    /// expert order: `sorted_x` is `[B, 1, hidden]`, `sorted_indices` `[B]`.
    /// `sorted` is the flag the matmuls receive; the expert arena (issue
    /// #2882) clears it when the resident path would not take the sorted
    /// kernel at this batch size.
    ///
    /// Used by: Qwen4-Exp expert streaming
    pub(crate) fn forward_presorted(
        &self,
        sorted_x: &MlxArray,
        sorted_indices: &MlxArray,
        sorted: bool,
    ) -> UniquePtr<MlxArray> {
        let x_gate = self.gate_proj.forward(sorted_x, sorted_indices, sorted);
        let x_up = self.up_proj.forward(sorted_x, sorted_indices, sorted);
        let activated = mlxcel_core::compiled_swiglu_activation(&x_gate, &x_up);
        self.down_proj.forward(&activated, sorted_indices, sorted)
    }

    /// Single-token decode via the fused MoE expert Metal kernel (#268).
    /// gate/up are 4/8-bit, down also handles 6-bit. Returns `None` (caller
    /// falls back to `forward` + `moe_weighted_sum`) for any unsupported config:
    /// gate/up not 4/8-bit or down not 4/6/8-bit, gate/up bits mismatch,
    /// group_size mismatch, the Regular variant, or a non-single-token `x`.
    pub(crate) fn forward_fused_kernel(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        scores: &MlxArray,
    ) -> Option<UniquePtr<MlxArray>> {
        let (gw, gs, gb, ggs, gbits) = self.gate_proj.quantized_parts()?;
        let (uw, us, ub, ugs, ubits) = self.up_proj.quantized_parts()?;
        let (dw, ds, db, dgs, dbits) = self.down_proj.quantized_parts()?;
        if gbits != 4 && gbits != 8 {
            return None;
        }
        if dbits != 4 && dbits != 8 && dbits != 6 {
            return None;
        }
        if gbits != ubits || ggs != ugs || ggs != dgs {
            return None;
        }
        let gw_shape = mlxcel_core::array_shape(gw);
        if gw_shape.len() != 3 {
            return None;
        }
        let dff = gw_shape[1];
        let din = gw_shape[2] * (32 / gbits);
        if dbits == 6 && dff % 16 != 0 {
            return None;
        }
        let k = *mlxcel_core::array_shape(indices).last()?;
        let x_elems: i32 = mlxcel_core::array_shape(x).iter().product();
        if x_elems != din {
            return None;
        }
        let x_flat = mlxcel_core::reshape(x, &[din]);
        let idx_flat = mlxcel_core::reshape(indices, &[k]);
        let sc_flat = mlxcel_core::reshape(scores, &[k]);
        // The launcher refuses on a backend with no kernel port (issue #1885),
        // and `None` is exactly this function's contract for "the fast path
        // does not apply", so the caller takes the graph path. Deliberately not
        // `expect`: a direct call on such a backend is legitimate.
        mlxcel_core::fused_moe_expert_kernel(
            &x_flat, &idx_flat, gw, gs, gb, uw, us, ub, dw, ds, db, &sc_flat, din, dff, k, gbits,
            dbits, ggs,
        )
        .ok()
    }

    pub(crate) fn gather_sort(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let indices_shape = mlxcel_core::array_shape(indices);
        let top_k = indices_shape[indices_shape.len() - 1];

        let flat_indices = mlxcel_core::reshape(indices, &[-1]);
        let order = mlxcel_core::argsort(&flat_indices, -1);
        let inv_order = mlxcel_core::argsort(&order, -1);

        let x_shape = mlxcel_core::array_shape(x);
        let x_flat = mlxcel_core::reshape(x, &[x_shape[0], 1, x_shape[3]]);

        let top_k_arr = mlxcel_core::from_slice_i32(&[top_k], &[1]);
        let token_indices = mlxcel_core::divide(&order, &top_k_arr);
        let token_indices = mlxcel_core::astype(&token_indices, dtype::INT32);

        let sorted_x = mlxcel_core::take(&x_flat, &token_indices, 0);
        let sorted_indices = mlxcel_core::take(&flat_indices, &order, 0);

        (sorted_x, sorted_indices, inv_order)
    }

    pub(crate) fn scatter_unsort(
        &self,
        x: &MlxArray,
        inv_order: &MlxArray,
        orig_shape: &[i32],
    ) -> UniquePtr<MlxArray> {
        let unsorted = mlxcel_core::take(x, inv_order, 0);
        let x_shape = mlxcel_core::array_shape(&unsorted);
        let n_tokens = orig_shape[0];
        let top_k = orig_shape[1];
        let reshaped = mlxcel_core::reshape(&unsorted, &[n_tokens, top_k, x_shape[1], x_shape[2]]);
        mlxcel_core::squeeze_axis(&reshaped, 2)
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &Qwen3NextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        Ok(Self {
            gate_proj: SwitchLinear::from_weights(
                weights,
                config,
                &format!("{}.gate_proj", prefix),
            )?,
            up_proj: SwitchLinear::from_weights(weights, config, &format!("{}.up_proj", prefix))?,
            down_proj: SwitchLinear::from_weights(
                weights,
                config,
                &format!("{}.down_proj", prefix),
            )?,
        })
    }
}

/// Load a MoE router or gate linear, whose plane can be quantized differently
/// from the checkpoint's default.
///
/// mlx-lm keeps these at 8-bit affine whatever the rest of the model uses, and
/// records that as a per-layer entry of `quantization`, which this family's
/// config reader does not keep. Under an affine default of the same group size
/// the loader's own reconciliation recovers the bits. Under a block-float
/// default (mxfp4 at group 32, nvfp4 at 16) the group size differs as well,
/// and the declared pair then fails the bits check.
///
/// An affine plane (one with `.biases`) says what it is once the input width
/// is known: `bits = packed_words * 32 / in_features` and `group_size =
/// in_features / groups`. When that pair is loadable and differs from the
/// declared one, the plane is loaded as affine with it. This also covers an
/// nvfp4 default (group 16, 4-bit), where the shared reconciliation would
/// otherwise read an 8-bit group-64 gate as 4-bit group 128 and route on
/// misdecoded logits. Everything else goes
/// to `UnifiedLinear::from_weights` unchanged.
///
/// Used by: [`SparseMoeBlock::from_weights`]
fn gate_linear_from_weights(
    weights: &WeightMap,
    prefix: &str,
    in_features: i32,
    group_size: i32,
    bits: i32,
) -> Result<UnifiedLinear, String> {
    let plane = |leaf: &str| weights.get(&format!("{prefix}.{leaf}"));
    if let (Some(weight), Some(scales), Some(_biases)) =
        (plane("weight"), plane("scales"), plane("biases"))
    {
        let packed_words = mlxcel_core::array_shape(weight)
            .last()
            .copied()
            .unwrap_or(0);
        let groups = mlxcel_core::array_shape(scales)
            .last()
            .copied()
            .unwrap_or(0);
        // `checked_mul`: the packed width comes from the checkpoint, and an
        // unchecked i32 multiply panics in an overflow-checked build.
        if let Some(packed_bits) = packed_words.checked_mul(32)
            && in_features > 0
            && packed_words > 0
            && groups > 0
            && packed_bits % in_features == 0
            && in_features % groups == 0
        {
            let shape_bits = packed_bits / in_features;
            let shape_group_size = in_features / groups;
            // The affine bounds the shared loader enforces: no affine group 16
            // (only NVFP4 uses it), and the loadable bit widths.
            if (shape_group_size, shape_bits) != (group_size, bits)
                && LOADABLE_AFFINE_BITS.contains(&shape_bits)
                && SUPPORTED_AFFINE_GROUP_SIZES.contains(&shape_group_size)
            {
                return UnifiedLinear::from_weights_with_mode(
                    weights,
                    prefix,
                    shape_group_size,
                    shape_bits,
                    "affine",
                );
            }
        }
    }
    UnifiedLinear::from_weights(weights, prefix, group_size, bits)
}

/// Sparse MoE Block with shared expert
pub(crate) struct SparseMoeBlock {
    router: UnifiedLinear,
    experts: SwitchGLU,
    shared_expert: MLP,
    shared_expert_gate: UnifiedLinear,
    num_experts_per_tok: usize,
    norm_topk_prob: bool,
}

impl SparseMoeBlock {
    pub(crate) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden_dim = orig_shape[orig_shape.len() - 1];

        // Flatten to [n_tokens, hidden]
        let x_flat = if orig_shape.len() > 2 {
            let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[n, hidden_dim])
        } else {
            mlxcel_core::copy(x)
        };

        // Router logits
        let logits = self.router.forward(&x_flat);
        let gates = mlxcel_core::softmax(&logits, -1);

        // Top-k selection
        let k = self.num_experts_per_tok as i32;
        let logits_shape = mlxcel_core::array_shape(&logits);
        let n_experts = logits_shape[1];
        let kth = n_experts - k;

        let indices = mlxcel_core::argpartition(&logits, kth, -1);
        let topk_indices = mlxcel_core::slice(&indices, &[0, kth], &[logits_shape[0], n_experts]);

        // Get scores for top-k
        let mut scores = mlxcel_core::take_along_axis(&gates, &topk_indices, -1);

        if self.norm_topk_prob {
            let sum = mlxcel_core::sum_axis(&scores, -1, true);
            scores = mlxcel_core::divide(&scores, &sum);
        }

        // Expert computation. Fused single-token decode kernel (#268) on by
        // default (MLXCEL_FUSED_MOE=0 disables); otherwise SwitchGLU +
        // moe_weighted_sum (also the kernel's fallback for unsupported configs).
        let y = {
            let fused = if mlxcel_core::array_shape(&x_flat)[0] == 1
                && crate::models::switch_layers::fused_moe_enabled()
            {
                self.experts
                    .forward_fused_kernel(&x_flat, &topk_indices, &scores)
                    .map(|out| mlxcel_core::reshape(&out, &[1, hidden_dim]))
            } else {
                None
            };
            match fused {
                Some(out) => out,
                None => {
                    let expert_out = self.experts.forward(&x_flat, &topk_indices);
                    crate::models::switch_layers::moe_weighted_sum(
                        &expert_out,
                        &scores,
                        mlxcel_core::array_dtype(&x_flat),
                    )
                }
            }
        };

        // Shared expert
        let shared_y = self.shared_expert.forward(&x_flat);
        let shared_gate = mlxcel_core::sigmoid(&self.shared_expert_gate.forward(&x_flat));
        let shared_y = mlxcel_core::multiply(&shared_y, &shared_gate);

        let result = mlxcel_core::add(&y, &shared_y);

        // Reshape back
        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&result, &orig_shape)
        } else {
            result
        }
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &Qwen3NextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();

        let hidden_size = config.hidden_size as i32;

        Ok(Self {
            router: gate_linear_from_weights(
                weights,
                &format!("{}.gate", prefix),
                hidden_size,
                group_size,
                bits,
            )?,
            experts: SwitchGLU::from_weights(weights, config, &format!("{}.switch_mlp", prefix))?,
            shared_expert: MLP::from_weights(
                weights,
                config,
                &format!("{}.shared_expert", prefix),
            )?,
            shared_expert_gate: gate_linear_from_weights(
                weights,
                &format!("{}.shared_expert_gate", prefix),
                hidden_size,
                group_size,
                bits,
            )?,
            num_experts_per_tok: config.num_experts_per_tok,
            norm_topk_prob: config.norm_topk_prob,
        })
    }
}

/// MLP variant enum
enum MLPVariant {
    Dense(MLP),
    MoE(SparseMoeBlock),
}

impl MLPVariant {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            MLPVariant::Dense(mlp) => mlp.forward(x),
            MLPVariant::MoE(moe) => moe.forward(x),
        }
    }
}

/// Attention variant enum
enum AttentionVariant {
    FullAttention(Qwen3NextAttention),
    LinearAttention(GatedDeltaNet),
}

// Decoder Layer.
pub(crate) struct DecoderLayer {
    is_linear: bool,
    attention: AttentionVariant,
    mlp: MLPVariant,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
}

/// The full-attention geometry of `layers`, for the prefill mask choice
/// (#3051); `None` when the slice holds no full-attention layer.
fn full_attention_geometry(layers: &[DecoderLayer]) -> Option<PrefillAttention> {
    layers.iter().find_map(|layer| match &layer.attention {
        AttentionVariant::FullAttention(attn) => Some(attn.prefill_attention()),
        AttentionVariant::LinearAttention(_) => None,
    })
}

impl DecoderLayer {
    fn forward<C: HybridLayerCache>(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut C,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);

        let r = match &self.attention {
            // Linear (gated-delta) layers must NOT receive the full-attention causal
            // mask: their causality comes from the sequential recurrence and the
            // causal conv, and the gated-delta path treats `mask` as a [b, s] padding
            // mask. Passing the [s, s] causal mask makes `where_cond` broadcast the
            // conv input to [s, s, conv_dim] and crashes the conv-state concatenate.
            // Single-sequence generation has no padding, so None is correct (this
            // mirrors the pipeline stage executor, which ignores the incoming mask).
            AttentionVariant::LinearAttention(attn) => cache
                .with_gated_delta_mut(|c| attn.forward(&normed, None, Some(c)))
                .unwrap_or_else(|| attn.forward(&normed, None, None)),
            AttentionVariant::FullAttention(attn) => {
                if let Some(c) = cache.as_attention_mut() {
                    attn.forward(&normed, c, mask)
                } else {
                    let mut temp_cache = KVCache::new();
                    attn.forward(&normed, &mut temp_cache, mask)
                }
            }
        };

        let h = mlxcel_core::add(x, &r);

        let mlp_out = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
        mlxcel_core::add(&h, &mlp_out)
    }

    fn from_weights(
        weights: &WeightMap,
        config: &Qwen3NextConfig,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);
        let is_linear = config.is_linear_layer(layer_idx);

        let attention = if is_linear {
            AttentionVariant::LinearAttention(GatedDeltaNet::from_weights(
                weights,
                config,
                &format!("{}.linear_attn", prefix),
            )?)
        } else {
            AttentionVariant::FullAttention(Qwen3NextAttention::from_weights(
                weights,
                config,
                &format!("{}.self_attn", prefix),
            )?)
        };

        let mlp = if config.is_moe_layer(layer_idx) {
            MLPVariant::MoE(SparseMoeBlock::from_weights(
                weights,
                config,
                &format!("{}.mlp", prefix),
            )?)
        } else {
            MLPVariant::Dense(MLP::from_weights(
                weights,
                config,
                &format!("{}.mlp", prefix),
            )?)
        };

        let input_norm_weight = weights
            .get(&format!("{}.input_layernorm.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing input_layernorm: {}", prefix))?;

        let post_norm_weight = weights
            .get(&format!("{}.post_attention_layernorm.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing post_attention_layernorm: {}", prefix))?;

        Ok(Self {
            is_linear,
            attention,
            mlp,
            input_layernorm: RMSNorm::new(input_norm_weight, config.rms_norm_eps),
            post_attention_layernorm: RMSNorm::new(post_norm_weight, config.rms_norm_eps),
        })
    }
}

// Qwen3Next Model.
pub struct Qwen3NextModel {
    pub embed_tokens: UnifiedEmbedding,
    layers: Vec<DecoderLayer>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    pub tie_word_embeddings: bool,
    pub full_attention_interval: usize,
    /// Mixed layer state of the id-less single-sequence run (bare `forward`,
    /// CLI and benchmarks). A scheduler sequence's state is the layer state its
    /// pool entry holds (issue #3327).
    fallback: RefCell<Vec<LayerState>>,
    kv_cache_layer_modes: KvCacheLayerModes,
}

impl Qwen3NextModel {
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [Qwen3NextCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_at(input_ids, caches, mask, None)
    }

    /// [`Self::forward`] that, with `last_pos`, projects only that position's
    /// hidden row through the final norm and the LM head and returns
    /// `[batch, 1, vocab]` logits, so a prefill never materializes the
    /// full-sequence logits it does not sample (#3045).
    fn forward_at<C: HybridLayerCache>(
        &self,
        input_ids: &MlxArray,
        caches: &mut [C],
        mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);

        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward(&h, mask, cache);
        }

        let h = match last_pos {
            Some(pos) => mlxcel_core::generate::logits_at_position(&h, pos),
            None => h,
        };
        let h = self.norm.forward(&h);

        if let Some(ref lm_head) = self.lm_head {
            lm_head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    fn layer_kind(is_linear: bool) -> LayerStateKind {
        if is_linear {
            LayerStateKind::Recurrent
        } else {
            LayerStateKind::Full
        }
    }

    fn make_layer_states(&self) -> Vec<LayerState> {
        self.layers
            .iter()
            .enumerate()
            .map(|(layer_idx, l)| {
                if l.is_linear {
                    fresh_gated_delta_layer_state()
                } else {
                    LayerState::Kv(KVCache::new_with_mode(
                        self.kv_cache_layer_modes.mode_for_layer(layer_idx),
                    ))
                }
            })
            .collect()
    }

    pub fn make_caches(&self) -> Vec<Qwen3NextCache> {
        self.make_internal_caches()
    }

    fn check_state_row(&self, row_idx: usize, row: &[LayerState]) -> Result<(), String> {
        if row.len() != self.layers.len() {
            return Err(format!(
                "Qwen3Next forward: row {row_idx} holds {} layers, model has {}",
                row.len(),
                self.layers.len()
            ));
        }
        for (layer_idx, (state, layer)) in row.iter().zip(&self.layers).enumerate() {
            let expected = Self::layer_kind(layer.is_linear);
            if !state.matches_kind(&expected) {
                return Err(format!(
                    "Qwen3Next forward: row {row_idx}, layer {layer_idx} holds {} storage, expected {expected:?}",
                    state.storage_name()
                ));
            }
        }
        Ok(())
    }

    fn batch_states_uniform(rows: &[&mut [LayerState]], layers: &[DecoderLayer]) -> bool {
        layers.iter().enumerate().all(|(layer_idx, layer)| {
            if layer.is_linear {
                let recurrent: Vec<_> = rows
                    .iter()
                    .map(|row| {
                        row[layer_idx]
                            .as_recurrent()
                            .expect("preflighted recurrent layer state")
                    })
                    .collect();
                super::recurrent_batch::recurrent_slots_uniform(
                    &recurrent,
                    &super::gated_delta::GATED_DELTA_SLOTS,
                )
            } else {
                true
            }
        })
    }

    fn forward_single_layer_state(
        &self,
        input: &MlxArray,
        caches: &mut [LayerState],
        mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let seq_len = mlxcel_core::array_shape(input)[1];
        let computed_mask = if mask.is_none() {
            match full_attention_geometry(&self.layers) {
                Some(attention) if seq_len > 1 => {
                    let fa_idx = self.full_attention_interval - 1;
                    let offset = caches.get(fa_idx).map(LayerState::offset).unwrap_or(0);
                    let batch = mlxcel_core::array_shape(input)[0];
                    let dtype = mlxcel_core::array_dtype(&self.norm.weight);
                    prefill_causal_mask(seq_len, offset, batch, attention, dtype)
                }
                _ => None,
            }
        } else {
            None
        };
        self.forward_at(input, caches, mask.or(computed_mask.as_deref()), last_pos)
    }

    fn forward_rows_with_states(
        &self,
        input_ids: &MlxArray,
        rows: &mut [&mut [LayerState]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let outputs: Vec<_> = rows
            .iter_mut()
            .enumerate()
            .map(|(row, state)| {
                let input =
                    mlxcel_core::slice(input_ids, &[row as i32, 0], &[row as i32 + 1, shape[1]]);
                self.forward_single_layer_state(&input, state, mask, None)
            })
            .collect();
        mlxcel_core::concatenate_many(
            &outputs.iter().map(|output| &**output).collect::<Vec<_>>(),
            0,
        )
    }

    fn forward_batched_decode_with_layer_states(
        &self,
        input_ids: &MlxArray,
        rows: &mut [&mut [LayerState]],
    ) -> UniquePtr<MlxArray> {
        if !Self::batch_states_uniform(rows, &self.layers) {
            return self.forward_rows_with_states(input_ids, rows, None);
        }

        let mut h = self.embed_tokens.forward(input_ids);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let normed = layer.input_layernorm.forward(&h);
            let attention = match &layer.attention {
                AttentionVariant::LinearAttention(attn) => {
                    let states: Vec<_> = rows
                        .iter()
                        .map(|row| {
                            row[layer_idx]
                                .as_recurrent()
                                .expect("preflighted recurrent layer state")
                        })
                        .collect();
                    let mut stacked =
                        super::recurrent_batch::stack_gated_delta_from_recurrent(&states)
                            .expect("preflighted gated-delta states");
                    let output = attn.forward(&normed, None, Some(&mut stacked));
                    let mut rec_rows: Vec<_> = rows
                        .iter_mut()
                        .map(|row| {
                            row[layer_idx]
                                .as_recurrent_mut()
                                .expect("preflighted recurrent layer state")
                        })
                        .collect();
                    super::recurrent_batch::split_gated_delta_into_recurrent(
                        &stacked,
                        &mut rec_rows,
                    );
                    output
                }
                AttentionVariant::FullAttention(attn) => {
                    let mut caches: Vec<_> = rows
                        .iter_mut()
                        .map(|row| {
                            row[layer_idx]
                                .as_kv_mut()
                                .expect("preflighted attention layer state")
                        })
                        .collect();
                    let hidden = attn.forward_hidden_batched(
                        &normed,
                        &mut caches,
                        None,
                        "Qwen3Next",
                        layer_idx,
                    );
                    attn.o_proj.forward(&hidden)
                }
            };
            h = mlxcel_core::add(&h, &attention);
            let mlp = layer
                .mlp
                .forward(&layer.post_attention_layernorm.forward(&h));
            h = mlxcel_core::add(&h, &mlp);
        }
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(lm_head) => lm_head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    fn make_internal_caches_with_modes(&self, modes: &KvCacheLayerModes) -> Vec<Qwen3NextCache> {
        self.layers
            .iter()
            .enumerate()
            .map(|(layer_idx, l)| {
                if l.is_linear {
                    Qwen3NextCache::Linear(GatedDeltaCache::new())
                } else {
                    Qwen3NextCache::Attention(KVCache::new_with_mode(
                        modes.mode_for_layer(layer_idx),
                    ))
                }
            })
            .collect()
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, Qwen3NextConfig), String> {
        let model_dir = model_dir.as_ref();

        // Load config
        tracing::info!("[Qwen3Next] Loading config...");
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let config: Qwen3NextConfig = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        tracing::info!(
            "[Qwen3Next] Config loaded: {} layers ({} full attention, {} linear attention, {} MoE)",
            config.num_hidden_layers,
            (0..config.num_hidden_layers)
                .filter(|&i| !config.is_linear_layer(i))
                .count(),
            (0..config.num_hidden_layers)
                .filter(|&i| config.is_linear_layer(i))
                .count(),
            (0..config.num_hidden_layers)
                .filter(|&i| config.is_moe_layer(i))
                .count()
        );

        // Load weights
        tracing::info!("[Qwen3Next] Loading weights...");
        let weights = crate::models::load_text_weights(model_dir, None)?;

        let model = Self::with_weights(weights, &config, |weights| {
            tracing::info!("[Qwen3Next] Building model...");
            Self::from_weights(weights, &config)
        })?;

        tracing::info!("[Qwen3Next] Model loaded successfully");
        Ok((model, config))
    }

    /// Returns `Err` when the per-expert MoE planes disagree in shape or
    /// dtype ([`crate::models::switch_layers::drain_numbered_expert_planes_tracked`]).
    #[cfg(test)]
    fn sanitize_weights(weights: WeightMap, config: &Qwen3NextConfig) -> Result<WeightMap, String> {
        Self::with_weights(weights, config, |weights| Ok(std::mem::take(weights)))
    }

    pub(crate) fn with_weights<T>(
        mut weights: WeightMap,
        config: &Qwen3NextConfig,
        build: impl FnOnce(&mut WeightMap) -> Result<T, String>,
    ) -> Result<T, String> {
        // Remove lm_head if tied
        if config.tie_word_embeddings {
            weights.remove("lm_head.weight");
        }

        // Handle MoE weight stacking
        crate::models::switch_layers::with_stack_cache(&mut weights, |weights, materialized| {
            for l in 0..config.num_hidden_layers {
                if !config.is_moe_layer(l) {
                    continue;
                }

                let base = format!("model.layers.{}.mlp.switch_mlp", l);
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    crate::models::switch_layers::drain_expert_bank(
                        weights,
                        &format!("model.layers.{l}.mlp.experts"),
                        proj,
                        &format!("{base}.{proj}"),
                        materialized,
                        Some(config.num_experts),
                    )?;
                }
            }
            build(weights)
        })
    }

    pub fn from_weights(weights: &WeightMap, config: &Qwen3NextConfig) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();

        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let layer = DecoderLayer::from_weights(weights, config, i)?;
            layers.push(layer);
        }

        let norm_weight = weights
            .get("model.norm.weight")
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| "Missing model.norm.weight".to_string())?;

        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        };

        let fallback: Vec<LayerState> = layers
            .iter()
            .map(|l| {
                if l.is_linear {
                    fresh_gated_delta_layer_state()
                } else {
                    LayerState::Kv(KVCache::new())
                }
            })
            .collect();

        Ok(Self {
            embed_tokens,
            layers,
            norm: RMSNorm::new(norm_weight, config.rms_norm_eps),
            lm_head,
            tie_word_embeddings: config.tie_word_embeddings,
            full_attention_interval: config.full_attention_interval,
            fallback: RefCell::new(fallback),
            kv_cache_layer_modes: KvCacheLayerModes::new(),
        })
    }

    fn make_internal_caches(&self) -> Vec<Qwen3NextCache> {
        self.make_internal_caches_with_modes(&self.kv_cache_layer_modes)
    }

    fn refuse_sequence_id(seq_id: SequenceId) -> ! {
        panic!(
            "Qwen3-Next state is scheduler-owned: sequence {seq_id} must be forwarded through \
             forward_layer_state with its pool layer state"
        )
    }

    fn forward_for_sequence(
        &self,
        input: &MlxArray,
        seq_id: Option<SequenceId>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence_at(input, seq_id, None)
    }

    /// [`Self::forward_for_sequence`] with the `last_pos` projection of
    /// [`Self::forward_at`]. Used by: the `forward_last_logits*` overrides.
    fn forward_for_sequence_at(
        &self,
        input: &MlxArray,
        seq_id: Option<SequenceId>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        let mut caches = self.fallback.borrow_mut();
        self.forward_single_layer_state(input, &mut caches, None, last_pos)
    }

    fn forward_batched_rows_sequential(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let input_0 = mlxcel_core::slice(input_ids, &[0, 0], &[1, shape[1]]);
        let mut result = self.forward_with_sequence_id(&input_0, None, batch_caches[0], None);
        for (i, caches) in batch_caches.iter_mut().enumerate().skip(1) {
            let input_i = mlxcel_core::slice(input_ids, &[i as i32, 0], &[i as i32 + 1, shape[1]]);
            let logits_i = self.forward_with_sequence_id(&input_i, None, caches, None);
            result = mlxcel_core::concatenate(&result, &logits_i, 0);
        }
        result
    }
}

/// The `qwen3_next` family tag and hybrid snapshot encoding (issue #3327).
pub(crate) const QWEN3_NEXT_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "qwen3_next",
    label: "Qwen3-Next",
    encoding: LayerStateEncoding::Hybrid,
};

// LanguageModel trait implementation.
impl LanguageModel for Qwen3NextModel {
    fn forward(
        &self,
        input: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input, None)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, seq_id)
    }

    fn forward_last_logits(
        &self,
        input: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence_at(input, None, Some(last_pos))
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence_at(input_ids, seq_id, Some(last_pos))
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        _input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence_at(input_ids, seq_id, Some(last_pos))
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        if shape.len() != 2 || shape[0] as usize != rows.len() {
            return Err(format!(
                "Qwen3-Next forward: input shape {shape:?} does not match {} state rows",
                rows.len()
            ));
        }
        for (row_idx, row) in rows.iter().enumerate() {
            self.check_state_row(row_idx, row)?;
        }
        if let [state] = rows {
            return Ok(self.forward_single_layer_state(
                request.input_ids,
                state,
                request.mask,
                request.last_pos,
            ));
        }
        if request.last_pos.is_some() {
            return Err("Qwen3-Next forward: a multi-row batch returns every position".to_string());
        }
        if shape[1] != 1 || request.mask.is_some() {
            return Ok(self.forward_rows_with_states(request.input_ids, rows, request.mask));
        }
        Ok(self.forward_batched_decode_with_layer_states(request.input_ids, rows))
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_with_ids(input_ids, None, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        assert_eq!(shape.len(), 2, "Qwen3Next batched input must be rank 2");
        assert_eq!(
            shape[0] as usize,
            batch_caches.len(),
            "Qwen3Next input/cache row mismatch"
        );
        if let Some(ids) = seq_ids {
            assert_eq!(
                ids.len(),
                batch_caches.len(),
                "Qwen3Next requires one sequence id per batch row"
            );
            let mut unique = std::collections::HashSet::with_capacity(ids.len());
            for &id in ids {
                assert!(
                    unique.insert(id),
                    "Qwen3Next batched decode: duplicate sequence {id}"
                );
            }
        }
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            Self::refuse_sequence_id(seq_id);
        }
        match batch_caches.len() {
            0 => mlxcel_core::zeros(&[0, 1, 1], dtype::FLOAT32),
            1 => self.forward_with_sequence_id(input_ids, None, batch_caches[0], None),
            _ => self.forward_batched_rows_sequential(input_ids, batch_caches),
        }
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        _input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, seq_id)
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() = self.make_layer_states();
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(
            self.layers
                .iter()
                .map(|layer| Self::layer_kind(layer.is_linear))
                .collect(),
        )
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(self.make_layer_states())
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(QWEN3_NEXT_LAYER_STATE_SNAPSHOT)
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        *self.fallback.borrow_mut() = self.make_layer_states();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// Gated-delta linear layers hold no KV (issue #2790).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        self.kv_cache_layer_modes
            .storage_modes(|layer_idx| match self.layers.get(layer_idx) {
                Some(layer) => Self::layer_kind(layer.is_linear),
                None => LayerStateKind::None,
            })
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn make_caches(&self) -> Vec<KVCache> {
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    /// Opt out of NA tile-aligned padded prefill (issue #1755).
    ///
    /// The `Qwen3NextCache::Linear` layers carry a `GatedDeltaCache`: a conv
    /// window plus a recurrent gated-delta state that has already absorbed
    /// every pad token by the time the forward returns. It has no trailing
    /// slots to drop, so no trim (sequence-aware or not) can restore it.
    fn supports_padded_prefill(&self) -> bool {
        false
    }

    // A multi-token forward without a sequence id continues the model-owned
    // GatedDelta/KV state (issue #2463), matching the Qwen3.5 model and the
    // trait's default `supports_chunked_prefill` contract, so this family
    // uses the trait default and no longer needs the no-ID chunked-prefill
    // opt-out #2295 added while the reset existed.
    fn eos_token_ids(&self) -> Vec<i32> {
        // The family stop table lives in the shared spec crate (#4190).
        mlxcel_model_spec::stop_tokens::canonical_stop_ids("qwen3_next")
    }
}

// Pipeline-parallel stage model.
//
// Stage-local counterpart of [`Qwen3NextModel`], modeled on the Qwen 3.5
// `Qwen35StageModel`. It loads only the layers in `filter.layer_range`,
// accepts token IDs on the entry stage (the stage that hosts the embedding
// table) and hidden states on intermediate / final stages, and emits hidden
// states on non-final stages or final logits on the last stage.
//
// The load-bearing detail is the hybrid cache. qwen3-next interleaves linear
// (GatedDeltaNet, `GatedDeltaCache`) and full-attention (`KVCache`) layers.
// Each stage builds and advances the cache variant that matches its LOCAL
// layer, derived from the GLOBAL layer index via `config.is_linear_layer`
// (carried on `DecoderLayer::is_linear`), so a stage that starts partway
// through the network still assigns the correct cache type per layer. The
// causal attention mask is derived from the first full-attention layer that
// is actually present in the stage, and linear layers receive no mask (an
// all-valid SSM step), exactly as the single-process `Qwen35Model`
// `forward_internal` path does.
pub(crate) struct Qwen3NextStageModel {
    filter: LayerFilter,
    embed_tokens: Option<UnifiedEmbedding>,
    layers: Vec<DecoderLayer>,
    norm: Option<RMSNorm>,
    lm_head: Option<UnifiedLinear>,
}

/// Select the causal-mask offset for a stage from the first full-attention
/// layer present in the stage. Linear (GatedDeltaNet) layers do not track a
/// KV offset, so the mask offset comes from the earliest attention cache in
/// the stage; a stage with no attention layer (all linear) uses offset 0.
///
/// `is_linear[i]` marks stage-local layer `i` as a linear (GatedDeltaNet)
/// layer. `caches` is the stage-local cache vector in the same order.
fn stage_attention_offset(is_linear: &[bool], caches: &[Qwen3NextCache]) -> i32 {
    is_linear
        .iter()
        .zip(caches.iter())
        .find_map(|(&linear, cache)| (!linear).then_some(cache.offset()))
        .unwrap_or(0)
}

impl Qwen3NextStageModel {
    pub(crate) fn load(
        model_dir: &Path,
        filter: &LayerFilter,
        stage_index: usize,
    ) -> Result<Self, String> {
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let config: Qwen3NextConfig = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        let mut weights = crate::models::load_text_weights(model_dir, None)?;
        drop_experts_outside_stage(&mut weights, filter);
        Qwen3NextModel::with_weights(weights, &config, |weights| {
            // When embeddings are tied, the final stage produces logits from the
            // embedding table, so it must keep `model.embed_tokens.weight` through
            // the layer-range filter even though `filter.has_embedding` is false.
            let mut effective_filter = filter.clone();
            if config.tie_word_embeddings && filter.has_lm_head {
                effective_filter.has_embedding = true;
            }
            filter_weight_map(weights, &effective_filter);
            Self::from_filtered_weights(weights, &config, filter, stage_index)
        })
    }

    pub(crate) fn from_filtered_weights(
        weights: &WeightMap,
        config: &Qwen3NextConfig,
        filter: &LayerFilter,
        stage_index: usize,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();

        let load_embeddings =
            filter.has_embedding || (config.tie_word_embeddings && filter.has_lm_head);
        let embed_tokens = if load_embeddings {
            Some(UnifiedEmbedding::from_weights(
                weights,
                "model.embed_tokens",
                group_size,
                bits,
            )?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(filter.num_layers());
        for layer_idx in filter.layer_range.clone() {
            layers.push(DecoderLayer::from_weights(weights, config, layer_idx)?);
        }

        if layers.is_empty() {
            return Err(format!(
                "stage {} did not load any layers from range {}..{}",
                stage_index, filter.layer_range.start, filter.layer_range.end
            ));
        }

        let norm = if filter.has_lm_head {
            Some(RMSNorm::new(
                weights
                    .get("model.norm.weight")
                    .map(|w| mlxcel_core::copy(w))
                    .ok_or_else(|| "Missing model.norm.weight".to_string())?,
                config.rms_norm_eps,
            ))
        } else {
            None
        };

        let lm_head = if filter.has_lm_head && !config.tie_word_embeddings {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        } else {
            None
        };

        Ok(Self {
            filter: filter.clone(),
            embed_tokens,
            layers,
            norm,
            lm_head,
        })
    }

    pub(crate) fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Build the stage-local hybrid cache vector: one entry per local layer,
    /// `Linear`/`Attention` chosen by that layer's `is_linear` flag (which is
    /// itself derived from the GLOBAL layer index at load time).
    pub(crate) fn make_caches(&self) -> Vec<Qwen3NextCache> {
        self.layers
            .iter()
            .map(|layer| {
                if layer.is_linear {
                    Qwen3NextCache::Linear(GatedDeltaCache::new())
                } else {
                    Qwen3NextCache::Attention(KVCache::new())
                }
            })
            .collect()
    }

    pub(crate) fn execute_from_token_ids(
        &self,
        input_ids: &MlxArray,
        caches: &mut [Qwen3NextCache],
        last_pos: Option<usize>,
    ) -> Result<StageExecutionOutput, String> {
        let hidden = self
            .embed_tokens
            .as_ref()
            .ok_or_else(|| {
                "stage does not host embeddings; hidden-state input required".to_string()
            })?
            .forward(input_ids);
        self.execute_hidden(hidden, caches, last_pos)
    }

    pub(crate) fn execute_from_hidden_states(
        &self,
        hidden_states: UniquePtr<MlxArray>,
        caches: &mut [Qwen3NextCache],
        last_pos: Option<usize>,
    ) -> Result<StageExecutionOutput, String> {
        if self.filter.has_embedding {
            return Err("entry stage expects token IDs, not hidden states".to_string());
        }
        self.execute_hidden(hidden_states, caches, last_pos)
    }

    /// `last_pos` asks the final stage to project only that hidden row through
    /// the norm and LM head (#3081); a non-final stage ignores it.
    fn execute_hidden(
        &self,
        mut hidden: UniquePtr<MlxArray>,
        caches: &mut [Qwen3NextCache],
        last_pos: Option<usize>,
    ) -> Result<StageExecutionOutput, String> {
        if caches.len() != self.layers.len() {
            return Err(format!(
                "stage cache count mismatch: expected {}, got {}",
                self.layers.len(),
                caches.len()
            ));
        }

        let shape = mlxcel_core::array_shape(hidden.as_ref().unwrap());
        let seq_len = shape[1];
        let fa_mask = match full_attention_geometry(&self.layers) {
            Some(attention) if seq_len > 1 => {
                let is_linear: Vec<bool> =
                    self.layers.iter().map(|layer| layer.is_linear).collect();
                let offset = stage_attention_offset(&is_linear, caches);
                let dtype = mlxcel_core::array_dtype(hidden.as_ref().unwrap());
                prefill_causal_mask(seq_len, offset, shape[0], attention, dtype)
            }
            _ => None,
        };

        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            let mask = if layer.is_linear {
                None
            } else {
                fa_mask.as_deref()
            };
            hidden = layer.forward(hidden.as_ref().unwrap(), mask, cache);
        }

        // Norm and head act per position, so slicing first yields the row the
        // full projection would have (#3081).
        let hidden = match (self.filter.has_lm_head, last_pos) {
            (true, Some(pos)) => {
                mlxcel_core::generate::logits_at_position(hidden.as_ref().unwrap(), pos)
            }
            _ => hidden,
        };
        let hidden = if let Some(norm) = &self.norm {
            norm.forward(hidden.as_ref().unwrap())
        } else {
            hidden
        };

        if self.filter.has_lm_head {
            let logits = if let Some(lm_head) = &self.lm_head {
                lm_head.forward(&hidden)
            } else {
                self.embed_tokens
                    .as_ref()
                    .ok_or_else(|| {
                        "final tied-word-embedding stage missing embeddings".to_string()
                    })?
                    .as_linear(&hidden)
            };
            Ok(StageExecutionOutput::Logits(logits))
        } else {
            Ok(StageExecutionOutput::HiddenStates(hidden))
        }
    }
}

#[cfg(test)]
mod stage_tests {
    use super::{Qwen3NextCache, Qwen3NextConfig, stage_attention_offset};
    use crate::models::gated_delta::GatedDeltaCache;
    use mlxcel_core::layers::KVCache;

    /// Minimal config that exercises `is_linear_layer` / stage layer typing.
    /// Field values are placeholders; only the layer-typing knobs matter.
    fn tiny_config(full_attention_interval: usize, num_hidden_layers: usize) -> Qwen3NextConfig {
        serde_json::from_value(serde_json::json!({
            "model_type": "qwen3_next",
            "hidden_size": 16,
            "num_hidden_layers": num_hidden_layers,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4,
            "num_experts": 0,
            "num_experts_per_tok": 0,
            "decoder_sparse_step": 1,
            "moe_intermediate_size": 0,
            "shared_expert_intermediate_size": 0,
            "full_attention_interval": full_attention_interval,
            "vocab_size": 100
        }))
        .expect("tiny qwen3-next config")
    }

    #[test]
    fn stage_layer_typing_uses_global_layer_indices() {
        let cfg = tiny_config(4, 8);
        // full_attention_interval == 4: layer i is full attention iff
        // (i + 1) % 4 == 0, i.e. layer 3 and 7. Everything else is linear.
        // A stage covering GLOBAL layers 2..6 must type its LOCAL layers as
        // [linear(2), attention(3), linear(4), linear(5)] — not renumbered
        // from zero, which would wrongly type local layer 3 as attention.
        let kinds: Vec<bool> = (2..6).map(|i| cfg.is_linear_layer(i)).collect();
        assert_eq!(kinds, vec![true, false, true, true]);
        // First stage 0..4 -> [linear, linear, linear, attention].
        let head: Vec<bool> = (0..4).map(|i| cfg.is_linear_layer(i)).collect();
        assert_eq!(head, vec![true, true, true, false]);
    }

    #[test]
    fn stage_attention_offset_uses_first_stage_local_attention_layer() {
        // Local layers: [linear, linear, linear, attention].
        let is_linear = [true, true, true, false];
        let mut kv = KVCache::new();
        kv.offset = 9;
        let caches = vec![
            Qwen3NextCache::Linear(GatedDeltaCache::new()),
            Qwen3NextCache::Linear(GatedDeltaCache::new()),
            Qwen3NextCache::Linear(GatedDeltaCache::new()),
            Qwen3NextCache::Attention(kv),
        ];
        assert_eq!(stage_attention_offset(&is_linear, &caches), 9);
    }

    #[test]
    fn stage_attention_offset_defaults_to_zero_for_all_linear_stage() {
        let is_linear = [true, true, true];
        let caches = vec![
            Qwen3NextCache::Linear(GatedDeltaCache::new()),
            Qwen3NextCache::Linear(GatedDeltaCache::new()),
            Qwen3NextCache::Linear(GatedDeltaCache::new()),
        ];
        assert_eq!(stage_attention_offset(&is_linear, &caches), 0);
    }
}

#[cfg(test)]
mod cache_tests {
    use super::Qwen3NextCache;
    use crate::models::gated_delta::GatedDeltaCache;
    use mlxcel_core::{dtype, generate::ModelStateSnapshot, layers::KVCache};

    #[test]
    fn qwen3_next_attention_cache_snapshot_restore_round_trips_kv_state() {
        let mut kv = KVCache::new();
        kv.keys = Some(mlxcel_core::zeros(&[1, 2, 23, 4], dtype::FLOAT32));
        kv.values = Some(mlxcel_core::zeros(&[1, 2, 23, 4], dtype::FLOAT32));
        kv.offset = 23;
        let cache = Qwen3NextCache::Attention(kv);

        let mut snapshot = ModelStateSnapshot::new("qwen3_5", 23);
        cache
            .snapshot_into(&mut snapshot, "layer0")
            .expect("fp16 attention snapshot should be supported");

        let mut restored = Qwen3NextCache::Attention(KVCache::new());
        restored
            .restore_from(&snapshot, "layer0")
            .expect("fp16 attention snapshot should restore");

        match restored {
            Qwen3NextCache::Attention(kv) => {
                let keys = kv
                    .keys
                    .as_ref()
                    .and_then(|a| a.as_ref())
                    .expect("keys restored");
                let values = kv
                    .values
                    .as_ref()
                    .and_then(|a| a.as_ref())
                    .expect("values restored");
                assert_eq!(kv.offset, 23);
                assert_eq!(mlxcel_core::array_shape(keys), vec![1, 2, 23, 4]);
                assert_eq!(mlxcel_core::array_shape(values), vec![1, 2, 23, 4]);
            }
            Qwen3NextCache::Linear(_) => panic!("restored wrong cache variant"),
        }
    }

    #[test]
    fn qwen3_next_linear_cache_snapshot_restore_round_trips_state() {
        let mut gd = GatedDeltaCache::new();
        gd.conv_state = Some(mlxcel_core::zeros(&[1, 3, 8], dtype::FLOAT32));
        gd.state_cache = Some(mlxcel_core::zeros(&[1, 2, 4, 8], dtype::FLOAT32));
        let cache = Qwen3NextCache::Linear(gd);

        let mut snapshot = ModelStateSnapshot::new("qwen3_5", 29);
        cache
            .snapshot_into(&mut snapshot, "layer1")
            .expect("linear snapshot should be supported");

        let mut restored = Qwen3NextCache::Linear(GatedDeltaCache::new());
        restored
            .restore_from(&snapshot, "layer1")
            .expect("linear snapshot should restore");

        match restored {
            Qwen3NextCache::Linear(gd) => {
                let conv = gd
                    .conv_state
                    .as_ref()
                    .and_then(|a| a.as_ref())
                    .expect("conv_state restored");
                let state = gd
                    .state_cache
                    .as_ref()
                    .and_then(|a| a.as_ref())
                    .expect("state_cache restored");
                assert_eq!(gd.offset, 29);
                assert_eq!(mlxcel_core::array_shape(conv), vec![1, 3, 8]);
                assert_eq!(mlxcel_core::array_shape(state), vec![1, 2, 4, 8]);
            }
            Qwen3NextCache::Attention(_) => panic!("restored wrong cache variant"),
        }
    }

    /// An Int8 attention layer is stored since issue #3250 (a layer that has
    /// seen no token stores its mode tag only; a populated one round-trips in
    /// `hybrid_snapshot_tests.rs`). The modes a snapshot does not carry are
    /// still refused, and the refusal names the mode.
    #[test]
    fn qwen3_next_attention_snapshot_stores_int8_and_refuses_what_it_cannot_carry() {
        let cache = Qwen3NextCache::Attention(KVCache::new_with_mode(
            mlxcel_core::cache::KVCacheMode::Int8,
        ));
        let mut snapshot = ModelStateSnapshot::new("qwen3_next", 0);
        cache
            .snapshot_into(&mut snapshot, "layer0")
            .expect("an Int8 attention layer is stored");
        assert!(snapshot.tensor("layer0.attention.mode").is_some());

        for (mode, name) in [
            (
                mlxcel_core::cache::KVCacheMode::Turbo4Delegated,
                "Turbo4Delegated",
            ),
            (mlxcel_core::cache::KVCacheMode::Turbo3Asym, "Turbo3Asym"),
        ] {
            let cache = Qwen3NextCache::Attention(KVCache::new_with_mode(mode));
            let mut snapshot = ModelStateSnapshot::new("qwen3_next", 1);
            let err = cache
                .snapshot_into(&mut snapshot, "layer0")
                .expect_err("a mode a snapshot does not carry must be refused");
            assert!(err.contains(name), "{err}");
            assert!(snapshot.is_empty(), "{name}: nothing is stored");
        }
    }

    #[test]
    fn qwen3_next_attention_restore_refuses_mode_mismatch() {
        let cache = Qwen3NextCache::Attention(KVCache::new());
        let mut snapshot = ModelStateSnapshot::new("qwen3_next", 1);
        cache
            .snapshot_into(&mut snapshot, "layer0")
            .expect("fp16 snapshot should be supported");

        let mut restored = Qwen3NextCache::Attention(KVCache::new_with_mode(
            mlxcel_core::cache::KVCacheMode::Int8,
        ));
        let err = restored
            .restore_from(&snapshot, "layer0")
            .expect_err("restoring fp16 snapshot into int8 cache must be refused");
        assert!(err.contains("does not match configured mode"));
    }
}

#[cfg(test)]
#[path = "qwen3_next_tests.rs"]
mod tests;
