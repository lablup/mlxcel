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

//! Llama 4 model implementation using mlxcel-core for maximum MoE performance
//!
//! This is a parallel implementation of Llama 4 using direct C++ bindings
//! to leverage kernel fusion for the MoE layers.

#[cfg(test)]
use crate::models::kv_snapshot::{self, KvSnapshotNames};
use crate::models::llama4_helpers::{
    Llama4Rope, create_chunked_attention_mask, get_weight_copy, load_quantized_linear,
};
use crate::models::model_owned::KvCacheLayerModes;
use crate::models::rope_utils::RopeScalingSpec;
use crate::models::switch_layers::validate_expert_quantization_params;
use mlxcel_core::cache::{
    KVCacheMode, KvAttention, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, SequenceId, attend_batched_rows,
};
use mlxcel_core::generate::LanguageModel;
#[cfg(test)]
use mlxcel_core::generate::ModelStateSnapshot;
use mlxcel_core::layers::{ChunkedKVCache, KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::cell::RefCell;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

// Llama4 Cache Types.
/// The `llama4` family tag and the tensor names Llama 4's layers are stored
/// under, as the scheduler's generic snapshot code reads them (issue #3326).
pub(crate) const LLAMA4_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "llama4",
    label: "Llama 4",
    encoding: LayerStateEncoding::Chunked {
        standard: "standard",
        chunked: "chunked",
    },
};

/// Tensor-name and error-message vocabulary Llama 4's legacy model-owned
/// encoder handed to [`crate::models::kv_snapshot`]. Retained for tests that
/// pin byte compatibility between the legacy and generic encoders.
#[cfg(test)]
const LLAMA4_KV_SNAPSHOT_NAMES: KvSnapshotNames =
    KvSnapshotNames::new("Llama 4", "standard", "rotating");

/// Cache enum for Llama4's iGQA (Interleaved GQA) pattern
/// RoPE layers use ChunkedKVCache, NoPE layers use regular KVCache, unless the
/// config's `layer_types` says otherwise (see `TransformerBlock::chunked`).
pub enum Llama4Cache {
    /// Cache of a chunked-attention layer (by default the RoPE layers)
    Chunked(ChunkedKVCache),
    /// Cache of a full-attention layer (by default every 4th: 3, 7, 11, ...)
    Regular(KVCache),
}

/// The attention entry for one Llama 4 layer row (ADR 0008, #2172):
/// `ChunkedKVCache::attend` for an iGQA chunked layer, `KVCache::attend` for
/// a dense one. Both are model-owned storage, never pool-backed, so the
/// kernel is the dense one for the layer's mode.
impl KvAttention for Llama4Cache {
    fn attend(
        &mut self,
        q: &MlxArray,
        keys: UniquePtr<MlxArray>,
        values: UniquePtr<MlxArray>,
        scale: f32,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        match self {
            // `ChunkedKVCache::attend` keeps every query inside its own
            // chunk: maskless per query chunk, decode included (#3100, #3105).
            Llama4Cache::Chunked(c) => ChunkedKVCache::attend(c, q, keys, values, scale, mask),
            Llama4Cache::Regular(c) => KVCache::attend(c, q, keys, values, scale, mask),
        }
    }
}

impl Llama4Cache {
    /// Get the current offset (total tokens processed).
    ///
    /// In Python mlx-vlm, `BatchKVCache` can return an `mx.array`-valued offset
    /// when doing batch inference, requiring a `.max().item()` guard before using
    /// it in `mx.arange`. In Rust, offset is always `i32` (scalar), so no such
    /// guard is needed. Batched decode now threads per-sequence offsets
    /// explicitly through vectorized metadata instead of exposing array-valued
    /// offsets from the cache type itself.
    pub fn offset(&self) -> i32 {
        match self {
            Llama4Cache::Chunked(c) => c.get_offset(),
            Llama4Cache::Regular(c) => c.offset,
        }
    }

    /// Get the start position (for chunked cache).
    ///
    /// Returns `0` for `Regular` variant. In Python, `getattr(cache[0],
    /// "start_position", 0)` is used defensively for caches that may not have
    /// this attribute (e.g. `BatchKVCache`). In Rust the enum always has a
    /// well-defined answer, so no fallback is needed.
    pub fn start_position(&self) -> i32 {
        match self {
            Llama4Cache::Chunked(c) => c.get_start_position(),
            Llama4Cache::Regular(_) => 0,
        }
    }

    /// Maybe trim the front of chunked caches.
    ///
    /// In Python, this is guarded with `hasattr(c, "maybe_trim_front")` because
    /// `BatchKVCache` does not implement that method. In Rust the enum handles
    /// both variants explicitly: `Chunked` delegates to the inner cache and
    /// `Regular` is a no-op, so no runtime guard is required.
    pub fn maybe_trim_front(&mut self) {
        if let Llama4Cache::Chunked(c) = self {
            c.maybe_trim_front();
        }
    }

    /// Update cache and fetch keys/values
    pub fn update_and_fetch(
        &mut self,
        keys: UniquePtr<MlxArray>,
        values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self {
            Llama4Cache::Chunked(c) => c.update_and_fetch(keys, values),
            Llama4Cache::Regular(c) => c.update_and_fetch(keys, values),
        }
    }

    pub fn visible_len(&self) -> usize {
        match self {
            Llama4Cache::Chunked(c) => c
                .keys
                .as_ref()
                .map(|keys| mlxcel_core::array_shape(keys)[2].max(0) as usize)
                .unwrap_or(0),
            Llama4Cache::Regular(c) => c.seq_len().max(0) as usize,
        }
    }

    /// Copy this layer's state into `snapshot` under `prefix` (issue #1335).
    ///
    /// Retained for tests that compare the legacy model-owned encoder with the
    /// scheduler-owned `state_snapshot` path (issue #3326).
    #[cfg(test)]
    pub(crate) fn snapshot_into(
        &self,
        snapshot: &mut ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        match self {
            Llama4Cache::Chunked(cache) => {
                kv_snapshot::snapshot_chunked(cache, snapshot, prefix, LLAMA4_KV_SNAPSHOT_NAMES)
            }
            Llama4Cache::Regular(cache) => {
                kv_snapshot::snapshot_standard(cache, snapshot, prefix, LLAMA4_KV_SNAPSHOT_NAMES)
            }
        }
    }

    /// Restore this layer's state from `snapshot` under `prefix` (issue #1335).
    #[cfg(test)]
    pub(crate) fn restore_from(
        &mut self,
        snapshot: &ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        match self {
            Llama4Cache::Chunked(cache) => {
                kv_snapshot::restore_chunked(cache, snapshot, prefix, LLAMA4_KV_SNAPSHOT_NAMES)
            }
            Llama4Cache::Regular(cache) => {
                kv_snapshot::restore_standard(cache, snapshot, prefix, LLAMA4_KV_SNAPSHOT_NAMES)
            }
        }
    }

    /// Whether the layer state stored under `prefix` can be restored covering
    /// only its first `target_len` tokens (issue #1335).
    #[cfg(test)]
    pub(crate) fn snapshot_truncatable_to(
        snapshot: &ModelStateSnapshot,
        prefix: &str,
        target_len: i32,
    ) -> bool {
        kv_snapshot::chunked_truncatable_to(snapshot, prefix, target_len, LLAMA4_KV_SNAPSHOT_NAMES)
            && kv_snapshot::standard_truncatable_to(
                snapshot,
                prefix,
                target_len,
                LLAMA4_KV_SNAPSHOT_NAMES,
            )
    }
}

/// The per-layer cache a Llama 4 forward runs over: the legacy [`Llama4Cache`]
/// enum and the scheduler-owned [`LayerState`] (issue #3326). Both hold a
/// `ChunkedKVCache` on an iGQA chunked layer and a `KVCache` on a dense one,
/// so the forward is written once.
pub(crate) trait Llama4LayerCache: KvAttention {
    fn layer_offset(&self) -> i32;
    fn start_position(&self) -> i32;
    fn maybe_trim_front(&mut self);
}

impl Llama4LayerCache for Llama4Cache {
    fn layer_offset(&self) -> i32 {
        self.offset()
    }

    fn start_position(&self) -> i32 {
        Llama4Cache::start_position(self)
    }

    fn maybe_trim_front(&mut self) {
        Llama4Cache::maybe_trim_front(self);
    }
}

impl Llama4LayerCache for LayerState {
    fn layer_offset(&self) -> i32 {
        self.offset()
    }

    fn start_position(&self) -> i32 {
        match self {
            LayerState::Chunked(c) => c.get_start_position(),
            LayerState::Kv(_) => 0,
            other => panic!(
                "Llama 4 forward over a {} layer: the layer state does not match layer_state_kinds()",
                other.storage_name()
            ),
        }
    }

    fn maybe_trim_front(&mut self) {
        if let LayerState::Chunked(c) = self {
            c.maybe_trim_front();
        }
    }
}

// Configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct TextArgs {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub intermediate_size_mlp: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub attention_chunk_size: usize,
    #[serde(default = "default_interleave_moe_layer_step")]
    pub interleave_moe_layer_step: usize,
    /// Explicit MoE-layer indices that override `interleave_moe_layer_step`
    /// (Hugging Face `Llama4TextConfig.moe_layers`).
    #[serde(default)]
    pub moe_layers: Option<Vec<u64>>,
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,

    #[serde(default)]
    pub attention_bias: bool,

    #[serde(default)]
    pub use_qk_norm: bool,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    /// The checkpoint's `rope_scaling` block (`llama3` on Scout and
    /// Maverick), applied by [`Llama4Rope`] (#3120).
    #[serde(default)]
    pub rope_scaling: Option<RopeScalingSpec>,

    #[serde(default = "default_attn_temperature_tuning")]
    pub attn_temperature_tuning: i32,

    #[serde(default = "default_floor_scale")]
    pub floor_scale: usize,

    #[serde(default = "default_attn_scale")]
    pub attn_scale: f32,

    /// Per layer, 1 when it rotates with RoPE and 0 when it is a NoPE layer.
    #[serde(default)]
    pub no_rope_layers: Option<Vec<u64>>,

    /// Without `no_rope_layers`, every this-many-th layer is NoPE.
    #[serde(default)]
    pub no_rope_layer_interval: Option<usize>,

    /// Per layer, `chunked_attention` or `full_attention`; the RoPE layers are
    /// the chunked ones when absent.
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,

    #[serde(default)]
    pub group_size: Option<i32>,

    #[serde(default)]
    pub bits: Option<i32>,
}

/// One layer's entry in the schedule of [`TextArgs::layer_schedule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LayerSchedule {
    pub(crate) uses_rope: bool,
    pub(crate) chunked: bool,
}

mlxcel_core::impl_rope_lifting_deserialize!(TextArgs);

fn default_rope_theta() -> f32 {
    500000.0
}

fn default_interleave_moe_layer_step() -> usize {
    1
}

fn default_attn_temperature_tuning() -> i32 {
    4
}

fn default_floor_scale() -> usize {
    mlxcel_model_spec::llama4::DEFAULT_FLOOR_SCALE
}

fn default_attn_scale() -> f32 {
    mlxcel_model_spec::llama4::DEFAULT_ATTN_SCALE
}

impl TextArgs {
    pub fn group_size(&self) -> i32 {
        self.group_size.unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.bits.unwrap_or(4)
    }

    /// Whether each layer is a MoE layer, by the rule the OpenXLA reader
    /// shares ([`mlxcel_model_spec::llama4::moe_layer_mask`]): the declared
    /// `moe_layers` indices when present, else the interleave schedule of
    /// `interleave_moe_layer_step` (a zero step has no MoE layer).
    pub(crate) fn moe_layer_mask(&self) -> Result<Vec<bool>, String> {
        mlxcel_model_spec::llama4::moe_layer_mask(
            self.moe_layers.as_deref(),
            self.interleave_moe_layer_step,
            self.num_hidden_layers,
        )
    }

    /// Whether layer `layer_idx` rotates with RoPE and attends in chunks, by
    /// the rules the OpenXLA reader shares ([`mlxcel_model_spec::llama4`]).
    pub(crate) fn layer_schedule(&self, layer_idx: usize) -> Result<LayerSchedule, String> {
        use mlxcel_model_spec::llama4::{chunked_layers, uses_rope_layers};
        let uses_rope = uses_rope_layers(
            self.no_rope_layers.as_deref(),
            self.no_rope_layer_interval,
            self.num_hidden_layers,
        )?;
        let layer_types: Option<Vec<&str>> = self
            .layer_types
            .as_ref()
            .map(|types| types.iter().map(String::as_str).collect());
        let chunked = chunked_layers(layer_types.as_deref(), &uses_rope)?;
        match (uses_rope.get(layer_idx), chunked.get(layer_idx)) {
            (Some(&uses_rope), Some(&chunked)) => Ok(LayerSchedule { uses_rope, chunked }),
            _ => Err(format!(
                "Llama 4 layer {layer_idx} is outside num_hidden_layers = {}",
                self.num_hidden_layers
            )),
        }
    }
}

// SwitchLinear: Stacked expert weights for MoE.
/// Stacked linear layers for MoE experts
/// Weights shape: [num_experts, output_dim, input_dim_packed]
/// Supports both quantized (gather_qmm) and non-quantized (gather_mm) forward paths.
pub enum SwitchLinear {
    Quantized {
        weight: UniquePtr<MlxArray>,
        scales: UniquePtr<MlxArray>,
        biases: UniquePtr<MlxArray>,
        group_size: i32,
        bits: i32,
        num_experts: usize,
    },
    Regular {
        weight: UniquePtr<MlxArray>,
        num_experts: usize,
    },
}

impl SwitchLinear {
    /// Return the number of experts this layer holds.
    pub fn num_experts(&self) -> usize {
        match self {
            Self::Quantized { num_experts, .. } => *num_experts,
            Self::Regular { num_experts, .. } => *num_experts,
        }
    }

    /// Forward pass: gather_qmm for quantized weights, gather_mm for regular weights.
    /// x: [n_tokens, 1, hidden] or [n_sorted, 1, hidden]
    /// indices: [n_tokens, top_k] or [n_sorted] (flattened when sorted)
    pub fn forward(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        sorted_indices: bool,
    ) -> UniquePtr<MlxArray> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                ..
            } => {
                // SAFETY: weight/scales/biases are valid UniquePtr-owned MlxArray values.
                unsafe {
                    mlxcel_core::gather_qmm(
                        x,
                        weight,
                        scales,
                        biases
                            .as_ref()
                            .map(|b| b as *const _)
                            .unwrap_or(std::ptr::null()),
                        std::ptr::null(), // lhs_indices
                        indices as *const _,
                        true, // transpose
                        *group_size,
                        *bits,
                        sorted_indices,
                        "affine",
                        std::ptr::null(),
                    )
                }
            }
            Self::Regular { weight, .. } => {
                let wt = mlxcel_core::swap_axes(weight, -1, -2);
                // SAFETY: wt and indices are valid MlxArray values in scope.
                unsafe {
                    mlxcel_core::gather_mm(
                        x,
                        &wt,
                        std::ptr::null(),
                        indices as *const _,
                        sorted_indices,
                    )
                }
            }
        }
    }
}

// SwitchGLU: SwiGLU with stacked expert weights.
/// SwitchGLU: SwiGLU activation with stacked expert weights for MoE
pub struct SwitchGLU {
    pub gate_proj: SwitchLinear,
    pub up_proj: SwitchLinear,
    pub down_proj: SwitchLinear,
}

impl SwitchGLU {
    /// Forward pass with kernel-fused SwiGLU activation
    /// x: [n_tokens, hidden]
    /// indices: [n_tokens, top_k]
    /// Returns: [n_tokens, top_k, hidden]
    pub fn forward(&self, x: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
        let indices_shape = mlxcel_core::array_shape(indices);
        let n_tokens = indices_shape[0];
        let top_k = indices_shape[1];

        // Check if we should use sorted_indices optimization (>= 64 tokens)
        let total_elements = n_tokens * top_k;
        let do_sort = total_elements >= 64;

        // Expand x for broadcasting: [n_tokens, hidden] -> [n_tokens, 1, 1, hidden]
        let x_expanded = mlxcel_core::expand_dims(x, -2);
        let x_expanded = mlxcel_core::expand_dims(&x_expanded, -3);

        if do_sort {
            // Sort tokens by expert for better memory access
            let (sorted_x, sorted_idx, inv_order) = self.gather_sort(&x_expanded, indices);

            // Apply projections with sorted_indices=true
            let x_gate = self.gate_proj.forward(&sorted_x, &sorted_idx, true);
            let x_up = self.up_proj.forward(&sorted_x, &sorted_idx, true);

            // Kernel-fused SwiGLU: silu(gate) * up
            let activated = mlxcel_core::compiled_swiglu_activation(&x_gate, &x_up);

            // Down projection
            let output = self.down_proj.forward(&activated, &sorted_idx, true);

            // Restore original order
            self.scatter_unsort(&output, &inv_order, &indices_shape)
        } else {
            // Direct path without sorting
            let x_gate = self.gate_proj.forward(&x_expanded, indices, false);
            let x_up = self.up_proj.forward(&x_expanded, indices, false);

            // Kernel-fused SwiGLU: silu(gate) * up
            let activated = mlxcel_core::compiled_swiglu_activation(&x_gate, &x_up);

            // Down projection
            let output = self.down_proj.forward(&activated, indices, false);

            // Squeeze: [n_tokens, top_k, 1, hidden] -> [n_tokens, top_k, hidden]
            mlxcel_core::squeeze_axis(&output, -2)
        }
    }

    /// Sort tokens by expert index for better memory access
    fn gather_sort(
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

        // Flatten indices: [n_tokens, top_k] -> [n_tokens * top_k]
        let flat_indices = mlxcel_core::reshape(indices, &[-1]);

        // Sort indices by expert
        let order = mlxcel_core::argsort(&flat_indices, -1);
        let inv_order = mlxcel_core::argsort(&order, -1);

        // x is [n_tokens, 1, 1, hidden]
        // Flatten: [n_tokens, 1, hidden]
        let x_shape = mlxcel_core::array_shape(x);
        let x_flat = mlxcel_core::reshape(x, &[x_shape[0], 1, x_shape[3]]);

        // Divide order by top_k to get token indices
        let top_k_arr = mlxcel_core::from_slice_i32(&[top_k], &[1]);
        let token_indices = mlxcel_core::divide(&order, &top_k_arr);
        let token_indices = mlxcel_core::astype(&token_indices, mlxcel_core::dtype::INT32);

        // Take x rows in sorted order
        let sorted_x = mlxcel_core::take(&x_flat, &token_indices, 0);

        // Get sorted expert indices
        let sorted_indices = mlxcel_core::take(&flat_indices, &order, 0);

        (sorted_x, sorted_indices, inv_order)
    }

    /// Restore original order after sorted expert computation
    fn scatter_unsort(
        &self,
        x: &MlxArray,
        inv_order: &MlxArray,
        orig_shape: &[i32],
    ) -> UniquePtr<MlxArray> {
        // x has shape [n_sorted, 1, hidden]
        // Reorder by inv_order
        let unsorted = mlxcel_core::take(x, inv_order, 0);

        // Unflatten and squeeze
        let x_shape = mlxcel_core::array_shape(&unsorted);
        let n_tokens = orig_shape[0];
        let top_k = orig_shape[1];

        let reshaped = mlxcel_core::reshape(&unsorted, &[n_tokens, top_k, x_shape[1], x_shape[2]]);
        mlxcel_core::squeeze_axis(&reshaped, 2)
    }
}

// MoE Layer.
/// Mixture of Experts layer with shared expert
pub struct MoE {
    pub router: UnifiedLinear,
    pub experts: SwitchGLU,
    pub shared_expert: MLP,
    pub num_experts: usize,
    pub top_k: usize,
}

impl MoE {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden_dim = orig_shape[orig_shape.len() - 1];

        // Flatten to [n_tokens, hidden]
        let x_flat = if orig_shape.len() > 2 {
            let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[n, hidden_dim])
        } else {
            mlxcel_core::copy(x)
        };

        // Get router logits
        let logits = self.router.forward(&x_flat);

        // Top-k selection
        let k = self.top_k as i32;

        // Get top-k expert indices using argpartition
        let neg_logits = mlxcel_core::negative(&logits);
        let indices = mlxcel_core::argpartition(&neg_logits, k - 1, -1);

        // Slice to get top-k: indices[..., :k]
        let indices_shape = mlxcel_core::array_shape(&indices);
        let topk_indices = mlxcel_core::slice(&indices, &[0, 0], &[indices_shape[0], k]);

        // Get corresponding logits and apply sigmoid for scores
        let topk_logits = mlxcel_core::take_along_axis(&logits, &topk_indices, -1);
        let scores = mlxcel_core::sigmoid(&topk_logits);

        // Pre-multiply input by scores (Llama 4 style)
        let x_weighted = mlxcel_core::multiply(&x_flat, &scores);

        // Apply experts
        let expert_out = self.experts.forward(&x_weighted, &topk_indices);

        // Squeeze out top_k dimension (since top_k=1)
        let expert_out = mlxcel_core::squeeze_axis(&expert_out, 1);

        // Add shared expert output
        let shared_out = self.shared_expert.forward(&x_flat);
        let result = mlxcel_core::add(&expert_out, &shared_out);

        // Reshape back to original shape
        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&result, &orig_shape)
        } else {
            result
        }
    }
}

// MLP for dense layers.
/// Standard MLP with SwiGLU activation
pub struct MLP {
    pub gate_proj: UnifiedLinear,
    pub up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
}

impl MLP {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);

        // SwiGLU: silu(gate) * up
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);

        self.down_proj.forward(&activated)
    }
}

// Attention.
/// Multi-head attention with RoPE and optional QK normalization
pub struct CxxAttention {
    pub q_proj: UnifiedLinear,
    pub k_proj: UnifiedLinear,
    pub v_proj: UnifiedLinear,
    pub o_proj: UnifiedLinear,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub use_rope: bool,
    pub use_qk_norm: bool,
    /// The eps of the weightless q/k norm: the config's `rms_norm_eps`.
    pub qk_norm_eps: f32,
    /// Traditional, `rope_scaling`-aware rotation (#3120).
    pub(crate) rope: Llama4Rope,
    pub attn_temperature_tuning: i32,
    pub floor_scale: usize,
    pub attn_scale: f32,
}

impl CxxAttention {
    /// Forward pass with a Llama 4 layer cache (supports both Chunked and Regular caches)
    pub(crate) fn forward_llama4<C: Llama4LayerCache>(
        &self,
        x: &MlxArray,
        cache: &mut C,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        // Project Q, K, V
        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        // Reshape to [batch, seq_len, n_heads, head_dim]
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        // Transpose to [batch, n_heads, seq_len, head_dim]
        let mut q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let mut k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.layer_offset();

        // Apply RoPE if enabled
        if self.use_rope {
            q = self.rope.apply(&q, offset);
            k = self.rope.apply(&k, offset);
        }

        // Apply QK normalization if enabled
        if self.use_qk_norm {
            let q_dtype = mlxcel_core::array_dtype(&q);
            let norm_weight = mlxcel_core::ones(&[self.head_dim], q_dtype);
            q = mlxcel_core::fast_rms_norm(&q, &norm_weight, self.qk_norm_eps);
            k = mlxcel_core::fast_rms_norm(&k, &norm_weight, self.qk_norm_eps);
        }

        // Temperature tuning for NoPE layers
        if self.attn_temperature_tuning != 0 && !self.use_rope {
            let q_dtype = mlxcel_core::array_dtype(&q);
            let positions =
                mlxcel_core::arange_f32((offset + 1) as f32, (offset + l + 1) as f32, 1.0);
            let floor_scale_arr =
                mlxcel_core::full_f32(&[1], self.floor_scale as f32, mlxcel_core::dtype::FLOAT32);
            let floored = mlxcel_core::floor_divide(&positions, &floor_scale_arr);
            let one = mlxcel_core::full_f32(&[1], 1.0, mlxcel_core::dtype::FLOAT32);
            let attn_scale_arr =
                mlxcel_core::full_f32(&[1], self.attn_scale, mlxcel_core::dtype::FLOAT32);
            let floored_plus_one = mlxcel_core::add(&floored, &one);
            let log_val = mlxcel_core::log(&floored_plus_one);
            let scaled = mlxcel_core::multiply(&log_val, &attn_scale_arr);
            let attn_scales = mlxcel_core::add(&scaled, &one);
            let attn_scales = mlxcel_core::reshape(&attn_scales, &[1, 1, l, 1]);
            let attn_scales = mlxcel_core::astype(&attn_scales, q_dtype);
            q = mlxcel_core::multiply(&q, &attn_scales);
        }

        // The cache appends K/V and runs the attention for its storage
        // (`Llama4Cache::attend`; ADR 0008, #2172): the causal helper for an
        // unmasked prefill, else the masked or unmasked SDPA.
        let attn_out = cache.attend(&q, k, v, self.scale, mask);

        // Transpose back and reshape
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        // Output projection
        self.o_proj.forward(&attn_out)
    }

    /// Batched single-token decode for a RoPE layer: one Q/K/V projection
    /// and one batched RoPE over the batch, then one attention per row
    /// through the row's own cache (`attend_batched_rows`; ADR 0008, #2172).
    ///
    /// A NoPE layer (`use_rope == false`) scales its queries per position
    /// through the temperature-tuning curve, which the batched projection
    /// does not carry, so it declines (`None`) and the caller runs the row
    /// loop. Before #2172 this route also required the scheduler's paged
    /// context, so on the dense backend every row projected on its own; the
    /// per-row attention is the same pair in both cases.
    fn forward_batched_decode_rows<C: Llama4LayerCache>(
        &self,
        x: &MlxArray,
        caches: &mut [&mut C],
    ) -> Option<UniquePtr<MlxArray>> {
        let shape = mlxcel_core::array_shape(x);
        if shape[1] != 1 || !self.use_rope {
            return None;
        }

        let batch = shape[0];
        let seq_len = shape[1];

        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        let q = mlxcel_core::reshape(&q, &[batch, seq_len, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[batch, seq_len, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[batch, seq_len, self.num_kv_heads, self.head_dim]);

        let mut q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let mut k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offsets: Vec<i32> = caches.iter().map(|cache| cache.layer_offset()).collect();
        q = self.rope.apply_batched(&q, &offsets);
        k = self.rope.apply_batched(&k, &offsets);

        if self.use_qk_norm {
            let q_dtype = mlxcel_core::array_dtype(&q);
            let norm_weight = mlxcel_core::ones(&[self.head_dim], q_dtype);
            q = mlxcel_core::fast_rms_norm(&q, &norm_weight, self.qk_norm_eps);
            k = mlxcel_core::fast_rms_norm(&k, &norm_weight, self.qk_norm_eps);
        }

        let attn_out = attend_batched_rows(&q, &k, &v, caches, self.scale, None);

        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out =
            mlxcel_core::reshape(&attn_out, &[batch, seq_len, self.num_heads * self.head_dim]);
        Some(self.o_proj.forward(&attn_out))
    }

    /// Legacy forward pass with regular KVCache (kept for compatibility)
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        let mut q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let mut k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset;

        if self.use_rope {
            q = self.rope.apply(&q, offset);
            k = self.rope.apply(&k, offset);
        }

        if self.use_qk_norm {
            let q_dtype = mlxcel_core::array_dtype(&q);
            let norm_weight = mlxcel_core::ones(&[self.head_dim], q_dtype);
            q = mlxcel_core::fast_rms_norm(&q, &norm_weight, self.qk_norm_eps);
            k = mlxcel_core::fast_rms_norm(&k, &norm_weight, self.qk_norm_eps);
        }

        if self.attn_temperature_tuning != 0 && !self.use_rope {
            let q_dtype = mlxcel_core::array_dtype(&q);
            let positions =
                mlxcel_core::arange_f32((offset + 1) as f32, (offset + l + 1) as f32, 1.0);
            let floor_scale_arr =
                mlxcel_core::full_f32(&[1], self.floor_scale as f32, mlxcel_core::dtype::FLOAT32);
            let floored = mlxcel_core::floor_divide(&positions, &floor_scale_arr);
            let one = mlxcel_core::full_f32(&[1], 1.0, mlxcel_core::dtype::FLOAT32);
            let attn_scale_arr =
                mlxcel_core::full_f32(&[1], self.attn_scale, mlxcel_core::dtype::FLOAT32);
            let floored_plus_one = mlxcel_core::add(&floored, &one);
            let log_val = mlxcel_core::log(&floored_plus_one);
            let scaled = mlxcel_core::multiply(&log_val, &attn_scale_arr);
            let attn_scales = mlxcel_core::add(&scaled, &one);
            let attn_scales = mlxcel_core::reshape(&attn_scales, &[1, 1, l, 1]);
            let attn_scales = mlxcel_core::astype(&attn_scales, q_dtype);
            q = mlxcel_core::multiply(&q, &attn_scales);
        }

        cache.update(mlxcel_core::copy(&k), mlxcel_core::copy(&v));

        let cache_k = cache
            .keys
            .as_ref()
            .expect("Cache keys should exist after update");
        let cache_v = cache
            .values
            .as_ref()
            .expect("Cache values should exist after update");

        let attn_out = if l > 1 && mask.is_none() {
            mlxcel_core::causal_attention(&q, cache_k, cache_v, self.scale, 0.0, 0)
        } else {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q, cache_k, cache_v, self.scale, mask_ptr, 0.0, 0,
                )
            }
        };

        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        self.o_proj.forward(&attn_out)
    }

    pub fn forward_debug(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        fn check_nan(name: &str, arr: &MlxArray) -> bool {
            mlxcel_core::eval(arr);
            let sum = mlxcel_core::sum_all(arr);
            mlxcel_core::eval(&sum);
            let val = mlxcel_core::item_f32(&sum);
            eprintln!("    {} sum: {}", name, val);
            val.is_nan()
        }

        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];
        eprintln!("    Input shape: {:?}", shape);

        // Project Q, K, V
        let q = self.q_proj.forward(x);
        if check_nan("q_proj", &q) {
            return q;
        }

        let k = self.k_proj.forward(x);
        if check_nan("k_proj", &k) {
            return k;
        }

        let v = self.v_proj.forward(x);
        if check_nan("v_proj", &v) {
            return v;
        }

        // Reshape to [batch, seq_len, n_heads, head_dim]
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        // Transpose to [batch, n_heads, seq_len, head_dim]
        let mut q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let mut k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset;
        eprintln!(
            "    use_rope: {}, use_qk_norm: {}, offset: {}",
            self.use_rope, self.use_qk_norm, offset
        );

        // Apply RoPE if enabled
        if self.use_rope {
            q = self.rope.apply(&q, offset);
            if check_nan("q_after_rope", &q) {
                return q;
            }

            k = self.rope.apply(&k, offset);
            if check_nan("k_after_rope", &k) {
                return k;
            }
        }

        // Apply QK normalization if enabled
        if self.use_qk_norm {
            let q_dtype = mlxcel_core::array_dtype(&q);
            let norm_weight = mlxcel_core::ones(&[self.head_dim], q_dtype);
            q = mlxcel_core::fast_rms_norm(&q, &norm_weight, self.qk_norm_eps);
            if check_nan("q_after_qknorm", &q) {
                return q;
            }

            k = mlxcel_core::fast_rms_norm(&k, &norm_weight, self.qk_norm_eps);
            if check_nan("k_after_qknorm", &k) {
                return k;
            }
        }

        // Skip temperature tuning for debug
        // Update KV cache
        cache.update(mlxcel_core::copy(&k), mlxcel_core::copy(&v));

        // Get full K, V from cache
        let cache_k = cache
            .keys
            .as_ref()
            .expect("Cache keys should exist after update");
        let cache_v = cache
            .values
            .as_ref()
            .expect("Cache values should exist after update");

        // SDPA with causal masking for prefill
        let attn_out = if l > 1 {
            mlxcel_core::causal_attention(&q, cache_k, cache_v, self.scale, 0.0, 0)
        } else {
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q,
                    cache_k,
                    cache_v,
                    self.scale,
                    std::ptr::null(),
                    0.0,
                    0,
                )
            }
        };
        if check_nan("sdpa_output", &attn_out) {
            return attn_out;
        }

        // Transpose back and reshape
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        // Output projection
        let out = self.o_proj.forward(&attn_out);
        check_nan("o_proj", &out);
        out
    }
}

// Transformer Block.
pub enum FeedForward {
    Dense(MLP),
    MoE(MoE),
}

impl FeedForward {
    /// Whether this block loaded a MoE (`feed_forward`) or a dense (`mlp`)
    /// feed-forward; the loader picks it from `TextArgs::moe_layer_mask`.
    pub fn is_moe(&self) -> bool {
        matches!(self, Self::MoE(_))
    }

    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            FeedForward::Dense(mlp) => mlp.forward(x),
            FeedForward::MoE(moe) => moe.forward(x),
        }
    }
}

/// Transformer block with attention and feed-forward
pub struct TransformerBlock {
    pub self_attn: CxxAttention,
    pub feed_forward: FeedForward,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
    pub layer_idx: usize,
    /// Whether the layer attends in `attention_chunk_size` blocks and keeps a
    /// `ChunkedKVCache`; the others attend to the whole context with a plain
    /// `KVCache`. The cache builder, the masks and the storage report all read
    /// this, so they cannot drift (issue #2790).
    pub chunked: bool,
}

impl TransformerBlock {
    /// Forward pass with a Llama 4 layer cache for iGQA support
    pub(crate) fn forward_llama4<C: Llama4LayerCache>(
        &self,
        x: &MlxArray,
        cache: &mut C,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Pre-norm attention
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward_llama4(&normed, cache, mask);
        let h = mlxcel_core::add(x, &attn_out);

        // Pre-norm feed-forward
        let normed = self.post_attention_layernorm.forward(&h);
        let ff_out = self.feed_forward.forward(&normed);
        mlxcel_core::add(&h, &ff_out)
    }

    fn forward_batched_decode_llama4<C: Llama4LayerCache>(
        &self,
        x: &MlxArray,
        caches: &mut [&mut C],
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        if let Some(attn_out) = self.self_attn.forward_batched_decode_rows(&normed, caches) {
            let h = mlxcel_core::add(x, &attn_out);
            let normed = self.post_attention_layernorm.forward(&h);
            let ff_out = self.feed_forward.forward(&normed);
            return mlxcel_core::add(&h, &ff_out);
        }

        let shape = mlxcel_core::array_shape(x);
        let mut outputs = Vec::with_capacity(caches.len());
        for (batch_idx, cache) in caches.iter_mut().enumerate() {
            let x_i = mlxcel_core::slice(
                x,
                &[batch_idx as i32, 0, 0],
                &[batch_idx as i32 + 1, shape[1], shape[2]],
            );
            outputs.push(self.forward_llama4(&x_i, *cache, None));
        }

        let mut out = outputs.remove(0);
        for output in outputs {
            out = mlxcel_core::concatenate(&out, &output, 0);
        }
        out
    }

    /// Legacy forward pass with regular KVCache
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward(&normed, cache, mask);
        let h = mlxcel_core::add(x, &attn_out);
        let normed = self.post_attention_layernorm.forward(&h);
        let ff_out = self.feed_forward.forward(&normed);
        mlxcel_core::add(&h, &ff_out)
    }

    pub fn forward_debug(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        fn check_nan(name: &str, arr: &MlxArray) -> bool {
            mlxcel_core::eval(arr);
            let sum = mlxcel_core::sum_all(arr);
            mlxcel_core::eval(&sum);
            let val = mlxcel_core::item_f32(&sum);
            eprintln!("  {} sum: {}", name, val);
            val.is_nan()
        }

        // Input layernorm
        let normed = self.input_layernorm.forward(x);
        if check_nan("input_layernorm", &normed) {
            return normed;
        }

        // Attention (debug version)
        eprintln!("  Attention debug:");
        let attn_out = self.self_attn.forward_debug(&normed, cache, mask);
        if check_nan("attention", &attn_out) {
            return attn_out;
        }

        // Residual
        let h = mlxcel_core::add(x, &attn_out);
        if check_nan("after_attn_residual", &h) {
            return h;
        }

        // Post-attention layernorm
        let normed = self.post_attention_layernorm.forward(&h);
        if check_nan("post_attn_layernorm", &normed) {
            return normed;
        }

        // Feed-forward
        let ff_out = self.feed_forward.forward(&normed);
        if check_nan("feed_forward", &ff_out) {
            return ff_out;
        }

        // Final residual
        let out = mlxcel_core::add(&h, &ff_out);
        check_nan("final_residual", &out);
        out
    }
}

// Full Model.
/// Llama 4 language model using mlx-cxx for MoE optimization
pub struct Llama4CxxModel {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<TransformerBlock>,
    pub norm: RMSNorm,
    pub lm_head: UnifiedLinear,
    pub attention_chunk_size: usize,
}

impl Llama4CxxModel {
    /// The full-attention layers' prefill mask: `None` for a decode row or
    /// where MLX's causal mode applies and fuses
    /// ([`mlxcel_core::utils::prefill_causal_mask`], #3072). Every layer
    /// shares one attention geometry.
    fn global_prefill_mask(
        &self,
        seq_len: i32,
        offset: i32,
        batch: i32,
        h: &MlxArray,
    ) -> Option<UniquePtr<MlxArray>> {
        let attn = &self.layers.first()?.self_attn;
        let attention = mlxcel_core::utils::PrefillAttention::new(
            attn.num_heads as usize,
            attn.num_kv_heads as usize,
            attn.head_dim as usize,
        );
        let dtype = mlxcel_core::array_dtype(h);
        mlxcel_core::utils::prefill_causal_mask(seq_len, offset, batch, attention, dtype)
    }

    /// The chunked layers' prefill mask. `None` for a decode row, and
    /// for a prefill where MLX's causal mode applies
    /// ([`mlxcel_core::utils::prefill_uses_causal_mode`]: one row, no
    /// speculative verify, `MLXCEL_PREFILL_CAUSAL_MODE` not `0`), where
    /// `Llama4Cache::attend` runs the chunked attention per query chunk in
    /// causal mode instead of over this dense `[L, S]` array (#3100).
    /// Otherwise the array mask, the earlier dispatch. Call it after the
    /// front trim: the mask spans the visible keys from `start_position`.
    fn chunked_prefill_mask<C: Llama4LayerCache>(
        &self,
        seq_len: i32,
        batch: i32,
        caches: &[C],
    ) -> Option<UniquePtr<MlxArray>> {
        if seq_len <= 1 || mlxcel_core::utils::prefill_uses_causal_mode(seq_len, batch, false) {
            return None;
        }
        // The first chunked layer's cache: layer 0 can be a full-attention one,
        // whose plain cache is never trimmed.
        let (cache, _) = caches
            .iter()
            .zip(&self.layers)
            .find(|(_, layer)| layer.chunked)?;
        Some(create_chunked_attention_mask(
            seq_len,
            cache.start_position(),
            cache.layer_offset(),
            self.attention_chunk_size,
        ))
    }

    /// Forward pass with iGQA (Interleaved GQA) pattern
    #[cfg(test)]
    pub(crate) fn forward_igqa<C: Llama4LayerCache>(
        &self,
        input_ids: &MlxArray,
        caches: &mut [C],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Embed tokens
        let mut h = self.embed_tokens.forward(input_ids);

        let shape = mlxcel_core::array_shape(&h);
        let seq_len = shape[1];

        // Trim chunked caches before processing (like Python's maybe_trim_front)
        for (idx, cache) in caches.iter_mut().enumerate() {
            if self.layers[idx].chunked {
                cache.maybe_trim_front();
            }
        }

        // The chunked layers usually take no mask: their cache runs
        // the chunked attention per query chunk in MLX's causal mode (#3100).
        let chunk_mask = self.chunked_prefill_mask(seq_len, shape[0], caches);
        let offset = caches[0].layer_offset();

        // The full-attention layers' mask. A single row leaves causality
        // to MLX's causal mode where MLX fuses it (#3072); `KVCache::attend`
        // runs the causal helper for a mask-less multi-token step.
        let global_mask = self.global_prefill_mask(seq_len, offset, shape[0], &h);

        // Pass through transformer layers with appropriate masks
        for (idx, layer) in self.layers.iter().enumerate() {
            let mask = if layer.chunked {
                chunk_mask.as_deref()
            } else {
                global_mask.as_deref()
            };
            h = layer.forward_llama4(&h, &mut caches[idx], mask);
        }

        // Final norm and LM head
        let h = self.norm.forward(&h);
        self.lm_head.forward(&h)
    }

    /// Forward pass with iGQA that accepts optional pre-computed embeddings
    /// (for VLM), projecting every position (`row == None`) or only position
    /// `row` (`[B, 1, vocab]`, the prefill's sampled row, #3070).
    fn forward_igqa_rows<C: Llama4LayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        // Use pre-computed embeddings if provided, otherwise embed tokens
        let mut h = match input_embeddings {
            Some(embeds) => mlxcel_core::copy(embeds),
            None => self.embed_tokens.forward(input_ids),
        };

        let shape = mlxcel_core::array_shape(&h);
        let seq_len = shape[1];

        // Trim chunked caches before processing
        for (idx, cache) in caches.iter_mut().enumerate() {
            if self.layers[idx].chunked {
                cache.maybe_trim_front();
            }
        }

        // Chunked layers usually take no mask (#3100), as in `forward_igqa`.
        let chunk_mask = self.chunked_prefill_mask(seq_len, shape[0], caches);
        let offset = caches[0].layer_offset();

        let global_mask = self.global_prefill_mask(seq_len, offset, shape[0], &h);

        for (idx, layer) in self.layers.iter().enumerate() {
            let mask = if layer.chunked {
                chunk_mask.as_deref()
            } else {
                global_mask.as_deref()
            };
            h = layer.forward_llama4(&h, &mut caches[idx], mask);
        }
        let h = mlxcel_core::generate::select_row(h, row);

        let h = self.norm.forward(&h);
        self.lm_head.forward(&h)
    }

    /// Legacy forward pass with regular KVCache (for LanguageModel trait compatibility)
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, caches, mask, None)
    }

    /// [`Self::forward`] projecting every position (`row == None`) or only
    /// position `row` (`[B, 1, vocab]`, the prefill's sampled row, #3070).
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);

        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &mut caches[i], None);
        }
        let h = mlxcel_core::generate::select_row(h, row);

        let h = self.norm.forward(&h);
        self.lm_head.forward(&h)
    }

    fn forward_batched_decode_with_caches<C: Llama4LayerCache>(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [C]],
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);

        for caches in batch_caches.iter_mut() {
            for (idx, cache) in caches.iter_mut().enumerate() {
                if self.layers[idx].chunked {
                    cache.maybe_trim_front();
                }
            }
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let mut layer_caches: Vec<&mut C> = batch_caches
                .iter_mut()
                .map(|caches| &mut caches[layer_idx])
                .collect();
            h = layer.forward_batched_decode_llama4(&h, &mut layer_caches);
        }

        let h = self.norm.forward(&h);
        self.lm_head.forward(&h)
    }

    /// Debug forward pass to identify where NaN appears
    pub fn forward_debug(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Embed tokens (quantized)
        let mut h = self.embed_tokens.forward(input_ids);
        mlxcel_core::eval(&h);

        // Check embedding output
        let h_shape = mlxcel_core::array_shape(&h);
        let h_dtype = mlxcel_core::array_dtype(&h);
        eprintln!("Embedding output shape: {:?}, dtype: {}", h_shape, h_dtype);

        // The f32 cast is no longer what keeps these statistics finite: the
        // bridge promotes a half-precision reduction to f32 internally and
        // restores the dtype, so `sum_all`, `max_all` and `min_all` accumulate
        // in f32 wherever they are called. Kept because reading the widened
        // array once is cheaper than three separate promotions.
        let h_f32 = mlxcel_core::astype(&h, mlxcel_core::dtype::FLOAT32);
        let h_sum = mlxcel_core::sum_all(&h_f32);
        mlxcel_core::eval(&h_sum);
        let sum_val = mlxcel_core::item_f32(&h_sum);
        let h_max = mlxcel_core::max_all(&h_f32);
        let h_min = mlxcel_core::min_all(&h_f32);
        mlxcel_core::eval(&h_max);
        mlxcel_core::eval(&h_min);
        eprintln!(
            "After embedding - sum: {}, max: {}, min: {}",
            sum_val,
            mlxcel_core::item_f32(&h_max),
            mlxcel_core::item_f32(&h_min)
        );
        if sum_val.is_nan() {
            eprintln!("NaN detected after embedding!");
            return h;
        }

        // Pass through first 1 transformer layer with detailed debug
        eprintln!("Layer 0 detailed debug:");
        h = self.layers[0].forward_debug(&h, &mut caches[0], None);
        mlxcel_core::eval(&h);

        h
    }

    /// Load model from a directory containing safetensors files and config.json
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, TextArgs), String> {
        let model_dir = model_dir.as_ref();

        // Load config
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let config: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        // Parse text_config or use root config
        let text_config = config.get("text_config").unwrap_or(&config);
        let args: TextArgs = serde_json::from_value(text_config.clone())
            .map_err(|e| format!("Failed to parse text config: {}", e))?;

        // Load weights
        let weights = crate::models::load_text_weights(model_dir, None)?;

        // Create model
        let model = Self::from_weights(&weights, &args)?;

        Ok((model, args))
    }

    /// Create model from loaded weights
    pub fn from_weights(weights: &WeightMap, args: &TextArgs) -> Result<Self, String> {
        // Load quantized embedding
        let embed_tokens = UnifiedEmbedding::from_weights(
            weights,
            "language_model.model.embed_tokens",
            args.group_size(),
            args.bits(),
        )?;

        // Load layers
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = TransformerBlock::from_weights(weights, args, i)?;
            layers.push(layer);
        }

        // Load final norm
        let norm_weight = get_weight_copy(weights, "language_model.model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        // Load LM head
        let lm_head = load_quantized_linear(weights, "language_model.lm_head", args)?;

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            attention_chunk_size: args.attention_chunk_size,
        })
    }

    /// Create KV caches for all layers
    /// Create KV caches for all layers (legacy, for LanguageModel trait)
    pub fn make_caches(&self) -> Vec<KVCache> {
        self.layers.iter().map(|_| KVCache::new()).collect()
    }

    /// Create Llama4 caches for iGQA pattern
    /// Chunked layers use ChunkedKVCache, full-attention layers use regular KVCache
    pub fn make_llama4_caches(&self) -> Vec<Llama4Cache> {
        self.make_llama4_caches_with_modes(None)
    }

    pub(crate) fn make_llama4_caches_with_modes(
        &self,
        modes: Option<&KvCacheLayerModes>,
    ) -> Vec<Llama4Cache> {
        let chunk_size = self.attention_chunk_size as i32;
        self.layers
            .iter()
            .enumerate()
            .map(|(idx, layer)| {
                let mode = modes
                    .map(|modes| modes.mode_for_layer(idx))
                    .unwrap_or(KVCacheMode::Fp16);
                if layer.chunked {
                    warn_llama4_chunked_kv_mode_ignored(mode);
                    Llama4Cache::Chunked(ChunkedKVCache::new(chunk_size))
                } else {
                    Llama4Cache::Regular(KVCache::new_with_mode(mode))
                }
            })
            .collect()
    }
}

fn warn_llama4_chunked_kv_mode_ignored(mode: KVCacheMode) {
    if mode == KVCacheMode::Fp16 {
        return;
    }
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            requested_mode = %mode,
            "Llama 4 ChunkedKVCache layers do not support quantized KV modes yet; keeping those layers at fp16"
        );
    }
}

impl TransformerBlock {
    /// Load transformer block from weights
    pub fn from_weights(
        weights: &WeightMap,
        args: &TextArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("language_model.model.layers.{}", layer_idx);

        // Load attention
        let self_attn = CxxAttention::from_weights(weights, args, &prefix, layer_idx)?;

        // Load feed-forward (MLP or MoE based on layer index)
        // Python: is_moe_layer = layer_idx in moe_layers, or
        // (layer_idx % step) == (step - 1) when no list is declared.
        let is_moe_layer = args
            .moe_layer_mask()?
            .get(layer_idx)
            .copied()
            .ok_or_else(|| {
                format!(
                    "Llama 4 layer {layer_idx} is outside num_hidden_layers = {}",
                    args.num_hidden_layers
                )
            })?;
        let feed_forward = if is_moe_layer {
            FeedForward::MoE(MoE::from_weights(weights, args, &prefix)?)
        } else {
            FeedForward::Dense(MLP::from_weights(weights, args, &prefix)?)
        };

        // Load norms
        let input_layernorm = RMSNorm::new(
            get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?,
            args.rms_norm_eps,
        );
        let post_attention_layernorm = RMSNorm::new(
            get_weight_copy(
                weights,
                &format!("{}.post_attention_layernorm.weight", prefix),
            )?,
            args.rms_norm_eps,
        );

        Ok(Self {
            self_attn,
            feed_forward,
            input_layernorm,
            post_attention_layernorm,
            layer_idx,
            chunked: args.layer_schedule(layer_idx)?.chunked,
        })
    }
}

impl CxxAttention {
    /// Load attention from weights
    pub fn from_weights(
        weights: &WeightMap,
        args: &TextArgs,
        prefix: &str,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let attn_prefix = format!("{}.self_attn", prefix);

        let q_proj = load_quantized_linear(weights, &format!("{}.q_proj", attn_prefix), args)?;
        let k_proj = load_quantized_linear(weights, &format!("{}.k_proj", attn_prefix), args)?;
        let v_proj = load_quantized_linear(weights, &format!("{}.v_proj", attn_prefix), args)?;
        let o_proj = load_quantized_linear(weights, &format!("{}.o_proj", attn_prefix), args)?;

        // A NoPE layer skips the rotation and the q/k norm.
        let use_rope = args.layer_schedule(layer_idx)?.uses_rope;
        let rope = Llama4Rope::from_args(args);

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_key_value_heads as i32,
            head_dim: args.head_dim as i32,
            scale: 1.0 / (args.head_dim as f32).sqrt(),
            use_rope,
            use_qk_norm: args.use_qk_norm && use_rope,
            qk_norm_eps: args.rms_norm_eps,
            rope,
            attn_temperature_tuning: args.attn_temperature_tuning,
            floor_scale: args.floor_scale,
            attn_scale: args.attn_scale,
        })
    }
}

impl MLP {
    /// Load MLP from weights
    pub fn from_weights(
        weights: &WeightMap,
        args: &TextArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let mlp_prefix = format!("{}.mlp", prefix);

        Ok(Self {
            gate_proj: load_quantized_linear(weights, &format!("{}.gate_proj", mlp_prefix), args)?,
            up_proj: load_quantized_linear(weights, &format!("{}.up_proj", mlp_prefix), args)?,
            down_proj: load_quantized_linear(weights, &format!("{}.down_proj", mlp_prefix), args)?,
        })
    }
}

impl MoE {
    /// Load MoE from weights
    pub fn from_weights(
        weights: &WeightMap,
        args: &TextArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let moe_prefix = format!("{}.feed_forward", prefix);

        let router = load_quantized_linear(weights, &format!("{}.router", moe_prefix), args)?;
        let experts = SwitchGLU::from_weights(weights, args, &format!("{}.experts", moe_prefix))?;

        // Load shared_expert directly (no .mlp suffix in Llama 4 weight names)
        let shared_prefix = format!("{}.shared_expert", moe_prefix);
        let shared_expert = MLP {
            gate_proj: load_quantized_linear(
                weights,
                &format!("{}.gate_proj", shared_prefix),
                args,
            )?,
            up_proj: load_quantized_linear(weights, &format!("{}.up_proj", shared_prefix), args)?,
            down_proj: load_quantized_linear(
                weights,
                &format!("{}.down_proj", shared_prefix),
                args,
            )?,
        };

        Ok(Self {
            router,
            experts,
            shared_expert,
            num_experts: args.num_local_experts,
            top_k: args.num_experts_per_tok,
        })
    }
}

impl SwitchGLU {
    /// Load SwitchGLU from weights
    pub fn from_weights(
        weights: &WeightMap,
        args: &TextArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        Ok(Self {
            gate_proj: SwitchLinear::from_weights(weights, args, &format!("{}.gate_proj", prefix))?,
            up_proj: SwitchLinear::from_weights(weights, args, &format!("{}.up_proj", prefix))?,
            down_proj: SwitchLinear::from_weights(weights, args, &format!("{}.down_proj", prefix))?,
        })
    }
}

impl SwitchLinear {
    /// Load SwitchLinear from weights, falling back to non-quantized when scales are absent.
    pub fn from_weights(
        weights: &WeightMap,
        args: &TextArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let weight = get_weight_copy(weights, &format!("{}.weight", prefix))?;
        let scales_key = format!("{}.scales", prefix);
        if weights.contains_key(&scales_key) {
            let (group_size, bits) = (args.group_size(), args.bits());
            // Bound the declared pair here, where it is stored: this type never
            // reaches `reconcile_quantization_layout` and hands the stored pair
            // to `gather_qmm` (issue #958). The pipeline stage executor builds
            // these planes without going through `Llama4CxxModel::from_weights`.
            validate_expert_quantization_params(prefix, group_size, bits)?;
            let scales = mlxcel_core::copy(weights.get(&scales_key).unwrap());
            let biases = get_weight_copy(weights, &format!("{}.biases", prefix))?;
            // gather_qmm throws on a non-uint32 packed plane (issue #4119).
            crate::models::switch_layers::check_expert_plane_dtypes(
                prefix, &weight, &scales, true,
            )?;
            let shape = mlxcel_core::array_shape(&weight);
            let num_experts = shape[0] as usize;
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                num_experts,
            })
        } else {
            crate::models::switch_layers::refuse_cpu_half_expert_plane(prefix, &weight)?;
            let shape = mlxcel_core::array_shape(&weight);
            let num_experts = shape[0] as usize;
            Ok(Self::Regular {
                weight,
                num_experts,
            })
        }
    }
}

// Helper functions for attention masks.
/// Create chunked attention mask for iGQA (interleaved GQA)
/// This mask limits attention to within chunk_size blocks while maintaining causality.
///
/// From Python mlx-lm llama4.py:
/// ```python
/// linds = mx.arange(start, end)           # Key positions (visible window)
/// rinds = mx.arange(offset, end)[:, None] # Query positions
/// block_pos = mx.abs((linds // chunk_size) - (rinds // chunk_size))
/// token_pos = linds <= rinds
/// chunk_mask = (block_pos == 0) & token_pos
/// ```
///
/// Args:
/// - seq_len: Current sequence length (h.shape[1])
/// - start_position: Start of visible window (from ChunkedKVCache)
/// - offset: Global position offset (total tokens processed before this batch)
/// - chunk_size: Size of each attention chunk
///
/// Returns: Boolean mask where True allows attention
// LanguageModel trait implementation.
impl LanguageModel for Llama4CxxModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        Llama4CxxModel::forward(self, input_ids, caches, mask)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        // No embeddings path: decline so the default keeps its behavior.
        if input_embeddings.is_some() {
            return None;
        }
        Some(self.forward_rows(input_ids, caches, mask, Some(last_pos)))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        Llama4CxxModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        // Llama 4 EOS tokens: <|end_of_text|>, <|eom_id|>, <|eot_id|>
        vec![200001, 200007, 200008]
    }
}

/// Wrapper for [`Llama4CxxModel`] that implements [`LanguageModel`].
///
/// Scheduler sequences keep their chunked and dense caches in the
/// [`LayerState`] vector their pool entry holds, built by
/// [`LanguageModel::make_layer_state`] and handed to
/// [`LanguageModel::forward_layer_state`] (issue #3326, ADR 0010). The wrapper
/// keeps only the id-less fallback slot a bare `forward` runs on.
pub struct Llama4Wrapper {
    model: Llama4CxxModel,
    /// State of the id-less single-sequence run (a bare `forward`, the CLI
    /// drafter and benchmarks), which no pool entry backs.
    fallback: RefCell<Vec<LayerState>>,
    kv_cache_layer_modes: KvCacheLayerModes,
}

impl Llama4Wrapper {
    pub fn new(model: Llama4CxxModel) -> Self {
        let kv_cache_layer_modes = KvCacheLayerModes::new();
        let fallback = RefCell::new(Self::build_layer_state(&model, &kv_cache_layer_modes));
        Self {
            model,
            fallback,
            kv_cache_layer_modes,
        }
    }

    /// What layer `layer_idx` keeps: a chunked cache on chunked-attention
    /// layers or a full cache on full-attention ones.
    fn layer_kind(model: &Llama4CxxModel, layer_idx: usize) -> LayerStateKind {
        if model.layers[layer_idx].chunked {
            LayerStateKind::Chunked {
                chunk: model.attention_chunk_size as i32,
            }
        } else {
            LayerStateKind::Full
        }
    }

    /// Fresh state for every layer under the injected modes. Chunked layers
    /// store FP16 whatever the table says, logging one warning when a
    /// non-FP16 mode is requested.
    fn build_layer_state(model: &Llama4CxxModel, modes: &KvCacheLayerModes) -> Vec<LayerState> {
        (0..model.layers.len())
            .map(|layer_idx| {
                let kind = Self::layer_kind(model, layer_idx);
                let mode = modes.mode_for_layer(layer_idx);
                if matches!(kind, LayerStateKind::Chunked { .. }) {
                    warn_llama4_chunked_kv_mode_ignored(mode);
                }
                LayerState::new(&kind, mode)
            })
            .collect()
    }

    pub fn reset_caches(&self) {
        *self.fallback.borrow_mut() =
            Self::build_layer_state(&self.model, &self.kv_cache_layer_modes);
    }

    /// One sequence's forward over its layer state.
    fn forward_row(
        &self,
        input_ids: &MlxArray,
        request: &LayerStateForward<'_>,
        state: &mut [LayerState],
    ) -> UniquePtr<MlxArray> {
        self.model
            .forward_igqa_rows(input_ids, request.input_embeddings, state, request.last_pos)
    }

    /// The id-less forward over the fallback slot.
    fn forward_fallback(&self, request: &LayerStateForward<'_>) -> UniquePtr<MlxArray> {
        let mut state = self.fallback.borrow_mut();
        self.forward_row(request.input_ids, request, &mut state)
    }

    /// A `KVCache`-slice entry reached with a scheduler sequence id. The
    /// engine forwards a scheduler-owned sequence through
    /// `forward_layer_state`, so this is a caller that bypassed the pool.
    fn refuse_sequence_id(seq_id: SequenceId) -> ! {
        panic!(
            "Llama 4 state is scheduler-owned: sequence {seq_id} must be forwarded through \
             forward_layer_state with its pool layer state"
        )
    }
}

impl LanguageModel for Llama4Wrapper {
    fn batched_decode_kind(&self) -> mlxcel_core::generate::BatchedDecodeKind {
        mlxcel_core::generate::BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_sequence_id(input_ids, None, caches, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_embeddings_and_sequence_id(
            input_ids,
            input_embeddings,
            None,
            caches,
            mask,
        )
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.model.embed_tokens.forward(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        Vec::new()
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        self.reset_caches();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// Chunked layers keep FP16 `ChunkedKVCache`s whatever the table says; only
    /// the full-attention layers store the injected mode (issue #2790).
    /// Derived from the same table the pool allocates from.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        self.kv_cache_layer_modes
            .storage_modes(|layer_idx| Self::layer_kind(&self.model, layer_idx))
    }

    fn num_layers(&self) -> usize {
        self.model.layers.len()
    }

    /// Chunked or full attention per layer, from the config's schedule
    /// (issue #3326). The default `sequence_state_layout()` reads this and
    /// answers scheduler-owned.
    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(
            (0..self.model.layers.len())
                .map(|layer_idx| Self::layer_kind(&self.model, layer_idx))
                .collect(),
        )
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(Self::build_layer_state(
            &self.model,
            &self.kv_cache_layer_modes,
        ))
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(LLAMA4_LAYER_STATE_SNAPSHOT)
    }

    fn supports_batching(&self) -> bool {
        true
    }

    /// Opt out of NA tile-aligned padded prefill: `LayerState::rewind_padded_prefill`
    /// still declines `LayerState::Chunked` because chunk-boundary rewind is not
    /// enabled (issue #1335, #1755, #3326).
    fn supports_padded_prefill(&self) -> bool {
        false
    }

    /// Retained after the 2026-10-11 GB10 paired/null storage sweep in
    /// `docs/benchmark_results/versions/v0.8.0.md#model-owned-storage-gb10-2026-10-11`.
    /// Across 512/4096-token prompts at concurrency 1/4/8, neither backend
    /// cleared the paged-repeat null spread in any Llama 4 cell.
    fn supports_paged_decode_backend(&self) -> bool {
        true
    }

    fn reset_runtime_state(&self) {
        // Used by: bare single-row runs outside an engine sequence. Reset the
        // fallback slot before each fresh CLI / benchmark generation.
        self.reset_caches();
    }

    /// Snapshots are taken, restored and truncated by the prompt cache's
    /// generic code over the sequence's layer state
    /// (`server::prompt_cache::state_snapshot`), under
    /// [`Self::layer_state_snapshot_spec`].
    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        if shape.len() != 2 || shape[0] as usize != rows.len() {
            return Err(format!(
                "Llama 4 forward: input shape {shape:?} does not match {} state rows",
                rows.len()
            ));
        }
        let n_layers = self.model.layers.len();
        if let Some(row) = rows.iter().position(|row| row.len() != n_layers) {
            return Err(format!(
                "Llama 4 forward: row {row} holds {} layers of state, the model has {n_layers}",
                rows[row].len()
            ));
        }
        if let [state] = rows {
            return Ok(self.forward_row(request.input_ids, request, state));
        }
        if shape[1] != 1 || request.mask.is_some() {
            // A multi-token batch runs row by row, each over its own state.
            if request.input_embeddings.is_some() || request.last_pos.is_some() {
                return Err(
                    "Llama 4 forward: a multi-row batch takes token ids and returns every position"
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
                let logits = self.forward_row(&input, request, state);
                result = Some(match result {
                    Some(acc) => mlxcel_core::concatenate(&acc, &logits, 0),
                    None => logits,
                });
            }
            return result.ok_or_else(|| "Llama 4 forward: empty batch".to_string());
        }

        tracing::debug!(
            batch_size = rows.len(),
            seq_len = shape[1],
            "Llama4 scheduler-owned batched decode dispatch"
        );
        Ok(self
            .model
            .forward_batched_decode_with_caches(request.input_ids, rows))
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        self.forward_fallback(&LayerStateForward::tokens(input_ids))
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        self.forward_fallback(
            &LayerStateForward::tokens(input_ids).with_embeddings(input_embeddings),
        )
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
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        Some(
            self.forward_fallback(
                &LayerStateForward::tokens(input_ids)
                    .with_embeddings(input_embeddings)
                    .with_last_pos(Some(last_pos)),
            ),
        )
    }

    /// Scheduler rows carry their state through `forward_layer_state`. The
    /// trait default would drop the ids and run every row on the shared
    /// fallback slot, so a caller with ids is refused like the single-row
    /// entries. Without ids the default's row-by-row fallback forward stays.
    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            Self::refuse_sequence_id(seq_id);
        }
        self.forward_batched(input_ids, batch_caches, mask)
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        // Llama 4 EOS tokens: <|end_of_text|>, <|eom_id|>, <|eot_id|>
        vec![200001, 200007, 200008]
    }
}

#[cfg(test)]
#[path = "llama4_tests.rs"]
mod tests;

#[cfg(test)]
pub(crate) use tests::synthetic_llama4_wrapper;
