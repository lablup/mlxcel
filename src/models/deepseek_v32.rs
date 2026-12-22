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

//! DeepSeek V3.2 model implementation using mlxcel-core
//!
//! Key features:
//! - MLA (Multi-head Latent Attention) with LoRA-style projections
//! - YaRN RoPE for extended context on both the MLA attention and the
//!   indexer (see [`rope`], #3178)
//! - MoE with group expert selection
//! - DeepSeek Sparse Attention (DSA) "lightning indexer": per layer, scores
//!   every cached key against the query and attends only to the top-`index_topk`
//!   positions (see [`indexer`]).
//!
//! Short-context parity: when the running `kv_len <= index_topk` the indexer
//! returns no selection and attention reduces to the dense fallback, which is
//! numerically identical to the pre-#509 behavior. The dense fallback can also
//! be forced for A/B via the `MLXCEL_DSA_DENSE` environment variable.
//!
//! The single-token decode path (`L == 1`) gathers the selected KV entries
//! directly with `take_along_axis` instead of materializing a per-step sparse
//! mask; longer prefills build a sparse additive mask (mirrors upstream).
//!
//! Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/deepseek_v32.py

#[path = "deepseek_v32_indexer.rs"]
mod indexer;

#[path = "deepseek_v32_latent.rs"]
mod latent;

#[path = "deepseek_v32_verify.rs"]
mod verify;

#[path = "deepseek_v32_share.rs"]
mod share;

// Hy4 is a DeepSeek-V3.2 derivative. It is a child module so it can reuse the
// private MLA, indexer and MoE pieces below without widening their visibility
// (issue #2354); nothing in this file's forward changes for it.
#[path = "hy_v4.rs"]
pub mod hy_v4;

#[path = "deepseek_v32_rope.rs"]
mod rope;

#[cfg(test)]
#[path = "deepseek_v32_rope_tests.rs"]
mod rope_tests;

#[cfg(test)]
#[path = "deepseek_v32_tests.rs"]
pub(crate) mod deepseek_v32_tests;

#[cfg(test)]
#[path = "deepseek_v32_latent_tests.rs"]
mod latent_tests;

#[cfg(test)]
#[path = "deepseek_v32_verify_tests.rs"]
mod verify_tests;

#[cfg(test)]
#[path = "deepseek_v32_share_tests.rs"]
mod share_tests;

use crate::distributed::pipeline::{LayerFilter, StageExecutionOutput};
use crate::models::rope_utils::RopeScalingSpec;
use crate::models::switch_layers::validate_expert_quantization_params;
use indexer::Indexer;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{
    KVCache, MlaPlaneDims, MultiLinear, RMSNorm, UnifiedEmbedding, UnifiedLinear,
};
use mlxcel_core::mla::LatentWindow;
use mlxcel_core::row_invariant::linear_whole_block as row_linear;
use mlxcel_core::utils::{silu, slice_axis, stack_arrays};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use rope::DsaRope;
use serde::Deserialize;
pub use share::IndexerType;
use share::{DsaHandoff, RowSelection, Selected};
use std::path::Path;

// Configuration.

#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,

    #[serde(default = "default_moe_intermediate_size")]
    pub moe_intermediate_size: usize,

    #[serde(default)]
    pub n_shared_experts: Option<usize>,

    #[serde(default)]
    pub n_routed_experts: Option<usize>,

    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,

    #[serde(default = "default_kv_lora_rank")]
    pub kv_lora_rank: usize,

    #[serde(default = "default_q_lora_rank")]
    pub q_lora_rank: usize,

    #[serde(default = "default_qk_rope_head_dim")]
    pub qk_rope_head_dim: usize,

    #[serde(default = "default_v_head_dim")]
    pub v_head_dim: usize,

    #[serde(default = "default_qk_nope_head_dim")]
    pub qk_nope_head_dim: usize,

    // DeepSeek Sparse Attention (DSA) lightning indexer.
    #[serde(default = "default_index_topk")]
    pub index_topk: usize,

    #[serde(default = "default_index_n_heads")]
    pub index_n_heads: usize,

    #[serde(default = "default_index_head_dim")]
    pub index_head_dim: usize,

    /// Indexer RoPE `traditional` flag. Per-model default: `false`
    /// (non-interleaved) for deepseek_v32, `true` (interleaved) for
    /// glm_moe_dsa. `#[serde(default)]` yields `false` for a raw
    /// deepseek_v32 config; glm_moe_dsa supplies `true` explicitly.
    #[serde(default)]
    pub indexer_rope_interleave: bool,

    #[serde(default = "default_topk_method")]
    pub topk_method: String,

    #[serde(default = "default_scoring_func")]
    pub scoring_func: String,

    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,

    #[serde(default = "default_n_group")]
    pub n_group: usize,

    #[serde(default = "default_topk_group")]
    pub topk_group: usize,

    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: usize,

    #[serde(default = "default_moe_layer_freq")]
    pub moe_layer_freq: usize,

    #[serde(default)]
    pub first_k_dense_replace: usize,

    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,

    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    /// The full `rope_scaling` block. Its `factor` and `mscale_all_dim` set
    /// the softmax-scale correction; the whole block selects the RoPE table
    /// the attention and the indexer rotate with ([`rope::DsaRope`]).
    #[serde(default)]
    pub rope_scaling: Option<RopeScalingSpec>,

    #[serde(default)]
    pub attention_bias: bool,

    #[serde(default)]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub quantization: Option<Quantization>,

    /// Per-layer DSA indexer ownership (GLM-5.2 IndexShare, #2964). Never read
    /// from `config.json` here: `glm_moe_dsa` resolves and validates its
    /// schedule and sets it through `to_dsv32_args`, so a DeepSeek-V3.2 or
    /// Hy4 config keeps its behavior. Empty means every layer owns its
    /// indexer.
    #[serde(skip)]
    pub indexer_types: Vec<IndexerType>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

fn default_moe_intermediate_size() -> usize {
    1407
}
fn default_routed_scaling_factor() -> f32 {
    1.0
}
fn default_kv_lora_rank() -> usize {
    512
}
fn default_q_lora_rank() -> usize {
    1536
}
fn default_qk_rope_head_dim() -> usize {
    64
}
fn default_v_head_dim() -> usize {
    128
}
fn default_qk_nope_head_dim() -> usize {
    128
}
pub(crate) fn default_index_topk() -> usize {
    2048
}
pub(crate) fn default_index_n_heads() -> usize {
    64
}
pub(crate) fn default_index_head_dim() -> usize {
    128
}
fn default_topk_method() -> String {
    "noaux_tc".to_string()
}
fn default_scoring_func() -> String {
    "sigmoid".to_string()
}
fn default_norm_topk_prob() -> bool {
    true
}
fn default_n_group() -> usize {
    1
}
fn default_topk_group() -> usize {
    1
}
fn default_num_experts_per_tok() -> usize {
    8
}
fn default_moe_layer_freq() -> usize {
    1
}
fn default_max_position_embeddings() -> usize {
    163840
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    10000.0
}

impl ModelArgs {
    /// Whether layer `layer` is a `shared` indexer layer, reusing the
    /// selection of the nearest earlier `full` layer.
    pub fn shares_indexer(&self, layer: usize) -> bool {
        self.indexer_types.get(layer) == Some(&IndexerType::Shared)
    }

    /// Whether the schedule names any `shared` layer. Only then does the
    /// loader require indexer weights on exactly the `full` layers; a config
    /// without one keeps the absent-weights dense fallback.
    pub fn declares_shared_indexers(&self) -> bool {
        self.indexer_types.contains(&IndexerType::Shared)
    }

    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.n_routed_experts.is_some()
            && layer_idx >= self.first_k_dense_replace
            && (layer_idx - self.first_k_dense_replace).is_multiple_of(self.moe_layer_freq)
    }

    pub fn mscale_all_dim(&self) -> f32 {
        self.rope_scaling
            .as_ref()
            .and_then(|s| s.mscale_all_dim)
            .unwrap_or(0.0)
    }

    pub fn scaling_factor(&self) -> f32 {
        self.rope_scaling
            .as_ref()
            .and_then(|s| s.factor)
            .unwrap_or(1.0)
    }
}

/// Whether `MLXCEL_DSA_DENSE` forces the dense fallback, in which case no
/// indexer is loaded and the cached key slot is the latent alone.
///
/// Used by: `execution::kv_arch` (the DSA key-slot width).
pub(crate) fn dsa_dense_fallback_forced() -> bool {
    std::env::var_os(indexer::DENSE_FALLBACK_ENV).is_some()
}

// MLA Attention (LoRA-style).
fn yarn_get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

struct MLAAttention {
    q_a_proj: UnifiedLinear,
    q_a_layernorm: RMSNorm,
    q_b_proj: UnifiedLinear,

    kv_a_proj_with_mqa: UnifiedLinear,
    kv_a_layernorm: RMSNorm,

    // MLA: embed_q and unembed_out replace kv_b_proj
    embed_q: MultiLinear,
    unembed_out: MultiLinear,

    o_proj: UnifiedLinear,

    // DSA lightning indexer. `None` when the checkpoint carries no indexer
    // weights or when forced dense via `MLXCEL_DSA_DENSE`; in that case the
    // forward pass is byte-identical to the pre-#509 full-attention path.
    // Always `None` on a `shared` layer, which attends with its producer's
    // selection instead ([`share`]).
    indexer: Option<Indexer>,
    /// `indexer_types[layer] == "shared"` (GLM-5.2 IndexShare, #2964).
    shares_indexer: bool,

    num_heads: i32,
    kv_lora_rank: i32,
    qk_nope_head_dim: i32,
    qk_rope_head_dim: i32,
    v_head_dim: i32,
    q_head_dim: i32,
    scale: f32,
    /// RoPE over `q_pe` / `k_pe` (`traditional = true`, as upstream).
    rope: DsaRope,
    /// Decoder layer index, read from the weight prefix. Labels the
    /// `MLXCEL_TRACE_DSA_TOPK` selection trace; `-1` when the prefix names no
    /// layer.
    layer: i32,
}

impl MLAAttention {
    /// One attention step of a model with no shared indexer layers.
    #[cfg(test)]
    fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut KVCache,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_handoff(x, mask, cache, &mut DsaHandoff::default())
    }

    /// One attention step. `handoff` carries the DSA selection between the
    /// layers of one forward ([`share`]): a `full` layer records the
    /// selection it attended with, a `shared` layer attends with the one
    /// recorded last.
    fn forward_with_handoff(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut KVCache,
        handoff: &mut DsaHandoff,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        // LoRA-style Q projection. `qr` (post-layernorm, pre-q_b_proj) is the
        // LoRA-reduced query hidden the indexer also consumes.
        // The projections go through `row_linear`, the layer's own forward
        // unless the model entered a row-invariant scope (#3421).
        let q_lora = row_linear(&self.q_a_proj, x);
        let qr = self.q_a_layernorm.forward(&q_lora);
        let q = row_linear(&self.q_b_proj, &qr);
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.q_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);

        // Split Q into nope and pe parts
        let q_nope = slice_axis(&q, -1, 0, self.qk_nope_head_dim);
        let q_pe = slice_axis(&q, -1, self.qk_nope_head_dim, -1);

        // Compressed KV with MQA
        let compressed_kv = row_linear(&self.kv_a_proj_with_mqa, x);
        let compressed = slice_axis(&compressed_kv, -1, 0, self.kv_lora_rank);
        let k_pe = slice_axis(&compressed_kv, -1, self.kv_lora_rank, -1);

        let k_pe = mlxcel_core::reshape(&k_pe, &[b, l, 1, self.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);

        // kv_latent = layernorm(compressed)
        let kv_latent = self.kv_a_layernorm.forward(&compressed);

        // Apply RoPE. `offset` is the monotonic rope position; `live_before`
        // is the number of K rows already in the cache BEFORE this call's
        // update_and_fetch, which the causal fallback below needs (mirrors
        // deepseek_v3's `live_before`, issue #619).
        let offset = cache.offset;
        let live_before = cache.live_len();
        let q_pe = self.rope.apply(&q_pe, true, offset);
        let k_pe = self.rope.apply(&k_pe, true, offset);

        // Indexer q/k/weights for the new tokens. The roped indexer key rides
        // alongside `kv_latent` in the KV cache (concatenated on the feature
        // axis) so a decode step can score against every cached position.
        let indexer_new = self.indexer.as_ref().map(|idx| {
            (
                idx.keys(x, offset),
                idx.queries(&qr, offset),
                idx.weights(x),
            )
        });

        // Expand kv_latent for caching: [B, L, kv_lora_rank] → [B, 1, L, kv_lora_rank]
        let kv_latent = mlxcel_core::expand_dims(&kv_latent, 1);

        // Cache stores (kv_latent [+ indexer key], k_pe) for memory efficiency.
        // An `int8` cache stores the whole key slot as the affine group-64
        // triple and hands back a quantized window; the fresh rows are
        // quantized before this step reads them, so a prefill reads what later
        // decode steps read (#3163).
        let cache_keys = match &indexer_new {
            Some((idx_key, _, _)) => mlxcel_core::concatenate(&kv_latent, idx_key, -1),
            None => kv_latent,
        };
        let window = crate::models::mla_batched::store_latent_step(
            cache,
            self.geometry(),
            cache_keys,
            k_pe,
            "deepseek_v32",
            true,
        );

        // One query is its own path: absorbed, over a dense or a quantized
        // window, with the indexer's top-k when it selects any.
        let index_query = indexer_new.as_ref().map(|(_, q, w)| (&**q, &**w));
        if l == 1 {
            let kv_len = window.seq_len();
            let selection = if self.shares_indexer {
                RowSelection::Shared(handoff.consume_step(self.layer, kv_len))
            } else {
                RowSelection::Own
            };
            let (output, selected) =
                self.single_query_attention(&q_nope, &q_pe, window, index_query, mask, selection);
            if !self.shares_indexer {
                handoff.produce_step(selected, kv_len);
            }
            return self.project_attention_output(&output, b, l);
        }

        // A verify block in the row-invariant scope (#3421) runs every row as
        // the single query its decode step would run, over the keys that step
        // would see, with that step's own top-k selection.
        if b == 1 && mask.is_none() && mlxcel_core::row_invariant::in_verify_block() {
            let output = self.verify_block_attention(&q_nope, &q_pe, &window, index_query, handoff);
            return self.project_attention_output(&output, b, l);
        }

        // Cost-model gate (issue #2408): a multi-token step behind a long
        // enough cache can be cheaper absorbed than up-projecting the whole
        // window. A cold prefill stays on the materializing side.
        let absorbed = mlxcel_core::mla::use_absorbed_mla(
            l as usize,
            cache.seq_len() as usize,
            self.kv_lora_rank as usize,
            self.qk_nope_head_dim as usize,
            self.v_head_dim as usize,
        );

        // A multi-token step over a quantized window dequantizes it once.
        let (cache_keys, k_pe) = window.into_dense();

        // Slice the cached indexer key back off the shared buffer.
        let (kv_latent, indexer_keys) = match &self.indexer {
            Some(_) => {
                let kvl = slice_axis(&cache_keys, -1, 0, self.kv_lora_rank);
                let ik = slice_axis(&cache_keys, -1, self.kv_lora_rank, -1);
                (kvl, Some(ik))
            }
            None => (cache_keys, None),
        };

        // Causal fallback (issue #619, same class as #618): both standard
        // generation paths pass `mask == None` for prefill, and the indexer
        // applies no implicit causality, so bake a causal mask in here for any
        // maskless multi-token forward. It must reach BOTH consumers: the
        // indexer top-k selection (or future keys get selected) and the sparse
        // attention mask (which `apply_sparse_prefill_mask` documents as
        // already-causal). Without a top-k selection the attention runs MLX's
        // causal mode instead (issue #3071). Decode (`l == 1`) returned above
        // and stays maskless: every cached position is causally valid.
        let causal_storage;
        let effective_mask: Option<&MlxArray> = if mask.is_some() {
            mask
        } else {
            causal_storage = mlxcel_core::utils::create_causal_mask(l, live_before);
            Some(causal_storage.as_ref().unwrap())
        };

        // Top-k key selection. `None` at short context (kv_len <= index_topk),
        // in which case attention falls through to the dense path unchanged.
        // A `shared` layer takes its producer's selection, made over the same
        // window with the same causal mask.
        let kv_len = mlxcel_core::array_shape(&kv_latent)[2];
        let own_topk = match (&self.indexer, &indexer_new, &indexer_keys) {
            (Some(idx), Some((_, idx_q, idx_w)), Some(idx_k)) => {
                idx.top_indices(idx_q, idx_k, idx_w, effective_mask)
            }
            _ => None,
        };
        let topk_indices: Option<&MlxArray> = if self.shares_indexer {
            handoff.consume_step(self.layer, kv_len)
        } else {
            own_topk.as_deref()
        };
        mlxcel_core::mla::stats::record(if absorbed {
            mlxcel_core::mla::MlaDecodePath::AbsorbedPrefill
        } else {
            mlxcel_core::mla::MlaDecodePath::Decompressed
        });

        // MLA attention: absorbed or materializing, chosen by the cost model
        // above rather than by the query count alone.
        let output = {
            // Multi-token step (issue #3071): fold the rope half into the SDPA
            // head dim, `[q_nope | q_pe] . [k | k_pe]`, instead of building the
            // dense `[B, H, L, S]` rope-score tensor as the additive mask. The
            // mask that remains is the causal (caller or fallback) mask with
            // the indexer's top-k selection folded in, mirroring upstream's
            // boolean `sparse_mask & causal`; it is `[B, 1, L, S]`, shared by
            // every head. A causal step with no top-k selection needs no mask
            // array at all and runs MLX's causal mode.
            let sparse_storage;
            let folded_mask = match (topk_indices, mask) {
                (Some(indices), _) => {
                    let m = effective_mask.expect("a multi-token step always has a mask");
                    sparse_storage = apply_sparse_prefill_mask(m, indices, kv_len);
                    mlxcel_core::mla::FoldedMask::Array(&sparse_storage)
                }
                (None, Some(m)) => mlxcel_core::mla::FoldedMask::Array(m),
                (None, None) => mlxcel_core::mla::FoldedMask::Causal,
            };
            if absorbed {
                // Absorbed: Q in latent space, the latent is K and V.
                let q_projected = self.embed_q.forward(&q_nope);
                let output = mlxcel_core::mla::rope_folded_attention(
                    &q_projected,
                    &q_pe,
                    &kv_latent,
                    &k_pe,
                    &kv_latent,
                    self.scale,
                    folded_mask,
                );
                self.unembed_out.forward(&output)
            } else {
                // Materialize: project kv_latent to per-head K and V.
                let k = self.embed_q.forward_no_transpose(&kv_latent);
                let v = self.unembed_out.forward(&kv_latent);
                mlxcel_core::mla::rope_folded_attention(
                    &q_nope,
                    &q_pe,
                    &k,
                    &k_pe,
                    &v,
                    self.scale,
                    folded_mask,
                )
            }
        };

        if !self.shares_indexer {
            handoff.produce_step(own_topk, kv_len);
        }
        self.project_attention_output(&output, b, l)
    }

    /// `[B, H, L, v_head_dim]` attention output to `[B, L, hidden]`.
    fn project_attention_output(&self, output: &MlxArray, b: i32, l: i32) -> UniquePtr<MlxArray> {
        let output = mlxcel_core::transpose_axes(output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, l, self.num_heads * self.v_head_dim]);
        row_linear(&self.o_proj, &output)
    }

    /// One decode token per sequence. `handoff` carries the per-row DSA
    /// selections between layers ([`share`]): a `full` layer records each
    /// row's selection, a `shared` layer attends each row with its own.
    /// [`Self::forward_batched_decode_with_handoff`] for a model with no
    /// shared indexer layers.
    #[cfg(test)]
    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_decode_with_handoff(x, caches, &mut DsaHandoff::default())
    }

    fn forward_batched_decode_with_handoff(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        handoff: &mut DsaHandoff,
    ) -> UniquePtr<MlxArray> {
        let batch = caches.len() as i32;
        let q_lora = self.q_a_proj.forward(x);
        let qr = self.q_a_layernorm.forward(&q_lora);
        let q = self.q_b_proj.forward(&qr);
        let q = mlxcel_core::reshape(&q, &[batch, 1, self.num_heads, self.q_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let q_nope = slice_axis(&q, -1, 0, self.qk_nope_head_dim);
        let q_pe = slice_axis(&q, -1, self.qk_nope_head_dim, -1);
        let compressed = self.kv_a_proj_with_mqa.forward(x);
        let latent = slice_axis(&compressed, -1, 0, self.kv_lora_rank);
        let k_pe = slice_axis(&compressed, -1, self.kv_lora_rank, -1);
        let latent = self.kv_a_layernorm.forward(&latent);
        let latent = mlxcel_core::expand_dims(&latent, 1);
        let k_pe = mlxcel_core::reshape(&k_pe, &[batch, 1, 1, self.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);
        let offsets: Vec<i32> = caches.iter().map(|cache| cache.offset).collect();
        let q_pe = self.rope.apply_batched(&q_pe, true, &offsets);
        let k_pe = self.rope.apply_batched(&k_pe, true, &offsets);

        let mut index_queries = Vec::with_capacity(caches.len());
        let mut index_weights = Vec::with_capacity(caches.len());
        let cache_input = if let Some(indexer) = &self.indexer {
            let mut index_keys = Vec::with_capacity(caches.len());
            for (row, &offset) in offsets.iter().enumerate() {
                let x_row = mla_row3(x, row);
                let qr_row = mla_row3(&qr, row);
                index_keys.push(indexer.keys(&x_row, offset));
                index_queries.push(indexer.queries(&qr_row, offset));
                index_weights.push(indexer.weights(&x_row));
            }
            let refs: Vec<&MlxArray> = index_keys.iter().filter_map(|v| v.as_ref()).collect();
            let keys = mlxcel_core::concatenate_many(&refs, 0);
            mlxcel_core::concatenate(&latent, &keys, -1)
        } else {
            mlxcel_core::copy(&latent)
        };

        // Each row's window is `[kv_latent | indexer key]` (the latent alone
        // on a `shared` layer). A dense window is sliced and gathered as
        // before; a quantized one keeps the latent packed and gathers the
        // packed rows (`latent.rs`, #3163). A `full` layer records every row's
        // selection for the `shared` layers after it; a `shared` layer reads
        // its row's.
        let produced: std::cell::RefCell<Vec<Selected>> =
            std::cell::RefCell::new(Vec::with_capacity(caches.len()));
        let consumed: &DsaHandoff = handoff;
        let selector = |row: usize, window: LatentWindow| -> LatentWindow {
            let kv_len = window.seq_len();
            let selection = if self.shares_indexer {
                RowSelection::Shared(consumed.consume_row(self.layer, row, kv_len))
            } else {
                RowSelection::Own
            };
            let (window, selected) = match window {
                LatentWindow::Dense { ckv, kpe } => {
                    self.select_dense_row(ckv, kpe, &index_queries, &index_weights, row, selection)
                }
                quantized => {
                    let index_query = self
                        .indexer
                        .as_ref()
                        .map(|_| (&*index_queries[row], &*index_weights[row]));
                    let (window, _, selected) =
                        self.select_quantized_window(quantized, index_query, None, selection);
                    (window, selected)
                }
            };
            if !self.shares_indexer {
                produced.borrow_mut().push(Selected {
                    indices: selected,
                    kv_len,
                });
            }
            window
        };
        let q_latent = self.embed_q.forward(&q_nope);
        let output = crate::models::mla_batched::mla_latent_decode_rows(
            "deepseek_v32",
            true,
            self.geometry(),
            &q_latent,
            &q_pe,
            &cache_input,
            &k_pe,
            caches,
            self.scale,
            Some(&selector),
        );
        if !self.shares_indexer {
            handoff.produce_rows(produced.into_inner());
        }
        let output = self.unembed_out.forward(&output);
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[batch, 1, self.num_heads * self.v_head_dim]);
        self.o_proj.forward(&output)
    }

    /// One batched-decode row's dense window narrowed to the latent, at its
    /// selected rows when there is a selection: this layer's own top-k
    /// (`RowSelection::Own`) or its producer's. Returns the window and the
    /// layer's own selection (`None` on a `shared` layer).
    fn select_dense_row(
        &self,
        cache_keys: UniquePtr<MlxArray>,
        cached_k_pe: UniquePtr<MlxArray>,
        index_queries: &[UniquePtr<MlxArray>],
        index_weights: &[UniquePtr<MlxArray>],
        row: usize,
        selection: RowSelection<'_>,
    ) -> (LatentWindow, Option<UniquePtr<MlxArray>>) {
        let latent = slice_axis(&cache_keys, -1, 0, self.kv_lora_rank);
        let own = match (selection, &self.indexer) {
            (RowSelection::Own, Some(indexer)) => {
                let index_keys = slice_axis(&cache_keys, -1, self.kv_lora_rank, -1);
                let indices = indexer.top_indices(
                    &index_queries[row],
                    &index_keys,
                    &index_weights[row],
                    None,
                );
                if let Some(indices) = &indices {
                    latent::trace_topk(
                        self.layer,
                        || mlxcel_core::array_shape(&latent)[2],
                        indices,
                    );
                }
                indices
            }
            _ => None,
        };
        let indices = match selection {
            RowSelection::Own => own.as_deref(),
            RowSelection::Shared(indices) => indices,
        };
        let window = match indices {
            Some(indices) => {
                let (ckv, kpe) = gather_topk_kv(
                    &latent,
                    &cached_k_pe,
                    indices,
                    self.kv_lora_rank,
                    self.qk_rope_head_dim,
                );
                LatentWindow::Dense { ckv, kpe }
            }
            None => LatentWindow::Dense {
                ckv: latent,
                kpe: cached_k_pe,
            },
        };
        (window, own)
    }
}

fn mla_row3(tensor: &MlxArray, row: usize) -> UniquePtr<MlxArray> {
    mlxcel_core::slice(
        tensor,
        &[row as i32, 0, 0],
        &[row as i32 + 1, i32::MAX, i32::MAX],
    )
}

/// Gather the top-`index_topk` cached `kv_latent`/`k_pe` entries for the single
/// decode query. `indices` is `[b, 1, 1, index_topk]`; the gathered tensors are
/// `[b, 1, index_topk, feat]`. Used by the `L == 1` sparse-decode fast path.
fn gather_topk_kv(
    kv_latent: &MlxArray,
    k_pe: &MlxArray,
    indices: &MlxArray,
    kv_lora_rank: i32,
    qk_rope_head_dim: i32,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let ishape = mlxcel_core::array_shape(indices);
    let b = ishape[0];
    let topk = ishape[3];
    // [b, 1, 1, topk] -> [b, 1, topk, 1] so the gather indexes the key axis (2).
    let idx = slice_axis(indices, 2, 0, 1);
    let idx = mlxcel_core::reshape(&idx, &[b, 1, topk, 1]);

    let kv_idx = mlxcel_core::broadcast_to(&idx, &[b, 1, topk, kv_lora_rank]);
    let kv_latent_g = mlxcel_core::take_along_axis(kv_latent, &kv_idx, 2);

    let pe_idx = mlxcel_core::broadcast_to(&idx, &[b, 1, topk, qk_rope_head_dim]);
    let k_pe_g = mlxcel_core::take_along_axis(k_pe, &pe_idx, 2);

    (kv_latent_g, k_pe_g)
}

/// Build a sparse additive mask for the multi-token prefill path: positions not
/// in the per-query top-k become `-inf`. `mask` is the additive causal (or
/// caller) mask, so keeping it where selected reproduces upstream's
/// `sparse_mask & mask`.
///
/// `indices` is `[b, 1, s, index_topk]`; `mask` broadcasts to `[b, 1, s, kv_len]`
/// and so does the result, one mask shared by every head (issue #3071: it used
/// to be applied to the per-head `[b, n_heads, s, kv_len]` rope scores).
fn apply_sparse_prefill_mask(
    mask: &MlxArray,
    indices: &MlxArray,
    kv_len: i32,
) -> UniquePtr<MlxArray> {
    let ishape = mlxcel_core::array_shape(indices);
    let b = ishape[0];
    let s = ishape[2];
    let topk = ishape[3];

    // Scatter 1.0 into the selected columns, then threshold to a bool keep-mask.
    // FP32 scatter avoids relying on boolean put_along_axis semantics; the
    // scatter values match the index shape so the binding needs no broadcast.
    let base = mlxcel_core::zeros(&[b, 1, s, kv_len], mlxcel_core::dtype::FLOAT32);
    let ones = mlxcel_core::ones(&[b, 1, s, topk], mlxcel_core::dtype::FLOAT32);
    let filled = mlxcel_core::put_along_axis(&base, indices, &ones, -1);
    let half = mlxcel_core::full_f32(&[1], 0.5, mlxcel_core::dtype::FLOAT32);
    let keep = mlxcel_core::greater(&filled, &half);

    let neg_inf = mlxcel_core::full_f32(&[1], f32::NEG_INFINITY, mlxcel_core::array_dtype(mask));
    mlxcel_core::where_cond(&keep, mask, &neg_inf)
}

// MLP (Dense and MoE - reusing from V2).
struct DenseMLP {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl DenseMLP {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = silu(&row_linear(&self.gate_proj, x));
        let up = row_linear(&self.up_proj, x);
        let h = mlxcel_core::multiply(&gate, &up);
        row_linear(&self.down_proj, &h)
    }
}

struct MoEGate {
    weight: UniquePtr<MlxArray>,
    e_score_correction_bias: UniquePtr<MlxArray>,
    top_k: usize,
    routed_scaling_factor: f32,
    n_group: usize,
    topk_group: usize,
    norm_topk_prob: bool,
}

impl MoEGate {
    fn forward(&self, x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        // gates = x @ weight.T (row-invariant inside the model's scope, #3421)
        let gates = mlxcel_core::row_invariant::dense(x, &self.weight);

        // Sigmoid scoring in native dtype (f16 sigmoid saturation at |x|>5.5
        // preserves relative ordering for top-k selection, safe for MoE gating)
        let scores = mlxcel_core::sigmoid(&gates);
        let orig_scores = mlxcel_core::copy(&scores);

        // Add correction bias
        let scores = mlxcel_core::add(&scores, &self.e_score_correction_bias);

        // Group-based expert masking (zero out non-selected groups)
        // `group_mask_scores` takes `[tokens, num_experts]`; the scores here
        // are `[B, L, num_experts]`, which it skipped with a warning, so every
        // token routed as if the model declared no groups (issue #3163).
        let scores = if self.n_group > 1 {
            let shape = mlxcel_core::array_shape(&scores);
            let n_experts = shape.last().copied().unwrap_or(1);
            let flat = mlxcel_core::reshape(&scores, &[-1, n_experts]);
            let masked = super::switch_layers::group_mask_scores(
                &flat,
                self.n_group as i32,
                self.topk_group as i32,
            );
            mlxcel_core::reshape(&masked, &shape)
        } else {
            scores
        };

        // Get top-k expert indices using argpartition
        let k = self.top_k as i32;
        let neg_scores = mlxcel_core::negative(&scores);
        let indices = mlxcel_core::argpartition(&neg_scores, k - 1, -1);
        let topk_indices = slice_axis(&indices, -1, 0, k);

        // Get scores from orig_scores (before bias addition)
        let topk_scores = mlxcel_core::take_along_axis(&orig_scores, &topk_indices, -1);

        // Normalize if needed
        let topk_scores = if self.top_k > 1 && self.norm_topk_prob {
            let sum = mlxcel_core::sum_axis(&topk_scores, -1, true);
            mlxcel_core::divide(&topk_scores, &sum)
        } else {
            topk_scores
        };

        // Scale scores
        let scale = mlxcel_core::full_f32(
            &[1],
            self.routed_scaling_factor,
            mlxcel_core::array_dtype(&topk_scores),
        );
        let topk_scores = mlxcel_core::multiply(&topk_scores, &scale);

        (topk_indices, topk_scores)
    }
}

// Kept local: forward() hardcodes sorted_indices=false, per-expert stacking in load
enum SwitchLinear {
    Quantized {
        weight: UniquePtr<MlxArray>,
        scales: UniquePtr<MlxArray>,
        biases: UniquePtr<MlxArray>,
        group_size: i32,
        bits: i32,
    },
    Regular {
        weight: UniquePtr<MlxArray>,
    },
}

impl SwitchLinear {
    fn forward(&self, x: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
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
                    false,
                    "affine",
                    std::ptr::null(),
                )
            },
            Self::Regular { weight } => {
                let wt = mlxcel_core::swap_axes(weight, -1, -2);
                unsafe {
                    mlxcel_core::gather_mm(x, &wt, std::ptr::null(), indices as *const _, false)
                }
            }
        }
    }
}

struct SwitchGLU {
    gate_proj: SwitchLinear,
    up_proj: SwitchLinear,
    down_proj: SwitchLinear,
}

impl SwitchGLU {
    fn forward(&self, x: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
        let x_expanded = mlxcel_core::expand_dims(x, -2);
        let x_expanded = mlxcel_core::expand_dims(&x_expanded, -3);

        let gate = self.gate_proj.forward(&x_expanded, indices);
        let gate = silu(&gate);
        let up = self.up_proj.forward(&x_expanded, indices);
        let h = mlxcel_core::multiply(&gate, &up);
        // `[.., k, 1, hidden]` to `[.., k, hidden]`, as mlx-lm's `SwitchGLU`
        // does: `moe_weighted_sum` broadcasts the `[.., k]` scores over it.
        mlxcel_core::squeeze_axis(&self.down_proj.forward(&h, indices), -2)
    }
}

struct MoEBlock {
    gate: MoEGate,
    experts: SwitchGLU,
    shared_experts: Option<DenseMLP>,
}

impl MoEBlock {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let (indices, scores) = self.gate.forward(x);
        // Float experts multiply through `gather_mm`, which takes one kernel
        // for a single token and another for several, so a verify block runs
        // them one position at a time (#3421). The quantized gather is left
        // whole, as in the DeepSeek V3 decoder.
        let shape = mlxcel_core::array_shape(x);
        let per_position = matches!(self.experts.gate_proj, SwitchLinear::Regular { .. })
            && shape.len() == 3
            && shape[1] > 1
            && mlxcel_core::row_invariant::in_verify_block();
        let y = if per_position {
            let parts: Vec<UniquePtr<MlxArray>> = (0..shape[1])
                .map(|i| {
                    self.experts.forward(
                        &slice_axis(x, 1, i, i + 1),
                        &slice_axis(&indices, 1, i, i + 1),
                    )
                })
                .collect();
            let refs: Vec<&MlxArray> = parts.iter().map(|part| &**part).collect();
            mlxcel_core::concatenate_many(&refs, 1)
        } else {
            self.experts.forward(x, &indices)
        };

        let mut result = crate::models::switch_layers::moe_weighted_sum(
            &y,
            &scores,
            mlxcel_core::array_dtype(x),
        );

        if let Some(ref shared) = self.shared_experts {
            let shared_out = shared.forward(x);
            result = mlxcel_core::add(&result, &shared_out);
        }

        result
    }
}

enum MLPType {
    Dense(DenseMLP),
    MoE(MoEBlock),
}

impl MLPType {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            MLPType::Dense(mlp) => mlp.forward(x),
            MLPType::MoE(moe) => moe.forward(x),
        }
    }
}

// Decoder Layer.
struct DecoderLayer {
    self_attn: MLAAttention,
    mlp: MLPType,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
}

impl DecoderLayer {
    /// `handoff` carries the DSA selection between layers ([`share`]).
    fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut KVCache,
        handoff: &mut DsaHandoff,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let r = self
            .self_attn
            .forward_with_handoff(&normed, mask, cache, handoff);
        let h = mlxcel_core::add(x, &r);

        let normed = self.post_attention_layernorm.forward(&h);
        let r = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &r)
    }

    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        handoff: &mut DsaHandoff,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn = self
            .self_attn
            .forward_batched_decode_with_handoff(&normed, caches, handoff);
        let h = mlxcel_core::add(x, &attn);
        let normed = self.post_attention_layernorm.forward(&h);
        let mlp = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &mlp)
    }
}

// DeepSeek V3.2 Model.
pub struct DeepSeekV32Model {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<DecoderLayer>,
    norm: RMSNorm,
    lm_head: Option<UnifiedLinear>,
}

impl DeepSeekV32Model {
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
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);

        let mask = mask.map(mlxcel_core::copy);

        // Row-invariant products for this forward when
        // `MLXCEL_MLA_ROW_INVARIANT` is on (#3421), as in the DeepSeek V3
        // decoder: a verify block of the token-only round then equals the
        // decode steps it stands for.
        let _row_invariant =
            super::mla_batched::row_invariant_scope(&mlxcel_core::array_shape(&h), mask.is_some());

        // The DSA selection a `full` layer hands to the `shared` layers after
        // it; it never outlives this forward.
        let mut handoff = DsaHandoff::default();
        for (i, (layer, cache)) in self.layers.iter().zip(caches.iter_mut()).enumerate() {
            h = layer.forward(&h, mask.as_deref(), cache, &mut handoff);
            // Recorded only under the block-versus-chain diagnostic (#3421).
            super::speculative_exactness_diag::capture(i, "dsa", "layer output", &h);
        }

        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);

        if let Some(ref head) = self.lm_head {
            row_linear(head, &h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    pub fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
    ) -> UniquePtr<MlxArray> {
        crate::models::mla_batched::validate_mla_decode_batch(
            "DeepSeekV32Model",
            input_ids,
            batch_caches,
            self.layers.len(),
        );
        let mut h = self.embed_tokens.forward(input_ids);
        // Per-row DSA selections, handed from each `full` layer to the
        // `shared` layers after it within this step.
        let mut handoff = DsaHandoff::default();
        for layer_idx in 0..self.layers.len() {
            let mut caches: Vec<&mut KVCache> = batch_caches
                .iter_mut()
                .map(|row| &mut row[layer_idx])
                .collect();
            h = self.layers[layer_idx].forward_batched_decode(&h, &mut caches, &mut handoff);
        }
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();

        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        let weights = crate::models::load_text_weights(model_dir, None)?;
        let weights = Self::sanitize_weights(weights, &args)?;
        let model = Self::from_weights(&weights, &args)?;

        Ok((model, args))
    }

    /// Public entry point for sanitizing weights with external args (used by GLM MoE DSA)
    ///
    /// Used by: the GLM-MoE-DSA and DeepSeek-V3.2 pipeline stage executors,
    /// which sanitize the whole map before trimming it to the stage range.
    pub fn sanitize_weights_with_args(
        weights: WeightMap,
        args: &ModelArgs,
    ) -> Result<WeightMap, String> {
        Self::sanitize_weights(weights, args)
    }

    /// Decompose kv_b_proj into embed_q and unembed_out for MLA, and stack expert weights
    fn sanitize_weights(mut weights: WeightMap, args: &ModelArgs) -> Result<WeightMap, String> {
        // Remove multi-token prediction (MTP) layers beyond num_hidden_layers
        let mtp_layer = args.num_hidden_layers;
        weights.retain(|k, _| {
            let parts: Vec<&str> = k.split('.').collect();
            if parts.len() >= 3
                && parts[1] == "layers"
                && let Ok(layer_idx) = parts[2].parse::<usize>()
            {
                return layer_idx < mtp_layer;
            }
            true
        });

        // Stack expert weights if needed (individual experts.N format → switch format)
        if let Some(n_routed) = args.n_routed_experts {
            for l in 0..args.num_hidden_layers {
                let prefix = format!("model.layers.{}", l);
                let first_key = format!("{}.mlp.experts.0.gate_proj.weight", prefix);
                if weights.contains_key(&first_key) {
                    for m in ["gate_proj", "down_proj", "up_proj"] {
                        for k in ["weight", "scales", "biases"] {
                            let check_key = format!("{}.mlp.experts.0.{}.{}", prefix, m, k);
                            if weights.contains_key(&check_key) {
                                let mut expert_arrays = Vec::new();
                                for e in 0..n_routed {
                                    let key = format!("{}.mlp.experts.{}.{}.{}", prefix, e, m, k);
                                    if let Some(w) = weights.get(&key) {
                                        expert_arrays.push(mlxcel_core::copy(w));
                                    }
                                }
                                if !expert_arrays.is_empty() {
                                    let stacked = stack_arrays(&expert_arrays, 0);
                                    let new_key = format!("{}.mlp.switch_mlp.{}.{}", prefix, m, k);
                                    weights.insert(new_key, stacked);
                                    for e in 0..n_routed {
                                        let key =
                                            format!("{}.mlp.experts.{}.{}.{}", prefix, e, m, k);
                                        weights.remove(&key);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Decompose kv_b_proj into embed_q and unembed_out
        let num_heads = args.num_attention_heads as i32;
        let head_dim = (args.qk_nope_head_dim + args.v_head_dim) as i32;
        let qk_nope_head_dim = args.qk_nope_head_dim as i32;

        for l in 0..args.num_hidden_layers {
            let prefix = format!("model.layers.{}.self_attn", l);
            let kv_b_key = format!("{}.kv_b_proj.weight", prefix);
            let embed_q_key = format!("{}.embed_q.weight", prefix);

            // Skip if already decomposed
            if weights.contains_key(&embed_q_key) || !weights.contains_key(&kv_b_key) {
                continue;
            }

            // Check if quantized
            let scales_key = format!("{}.kv_b_proj.scales", prefix);
            let is_quantized = weights.contains_key(&scales_key);

            let w = weights.remove(&kv_b_key).unwrap();

            let w_full = if is_quantized {
                let s = weights
                    .remove(&format!("{}.kv_b_proj.scales", prefix))
                    .unwrap();
                // `is_quantized` gates on `.scales` alone, and the block-float
                // modes (mxfp4 / nvfp4 / mxfp8) ship scales with no zero
                // points, so a block-float export satisfies that gate and
                // arrives here carrying no `.biases` plane. The `.unwrap()`
                // this replaces turned that into a panic during sanitization,
                // which in the server takes the process down rather than
                // rejecting one model load (issue #1026). `dequantize` below is
                // hardcoded `"affine"` and so could not decompose such a plane
                // in any case; what this buys is a load error naming the key
                // that is missing.
                let b_key = format!("{}.kv_b_proj.biases", prefix);
                let b = weights.remove(&b_key).ok_or_else(|| {
                    format!(
                        "layer {l}: kv_b_proj has scales but no biases at key `{b_key}`; \
                         the checkpoint may be corrupted or only partially converted"
                    )
                })?;
                // Solve the packed pair from the shapes and bound it before it
                // reaches `dequantize`. The shared helper checks each divisor
                // before dividing: `kv_lora_rank` is a config field and the
                // scales axis is checkpoint data, so the naive form panics on a
                // zero divisor and overflows i32 on a large packed axis, both
                // before the bound could fire (issue #958).
                let (inferred_gs, inferred_bits) =
                    mlxcel_core::layers::infer_mla_quantization_params(
                        &mlxcel_core::array_shape(&w),
                        &mlxcel_core::array_shape(&s),
                        args.kv_lora_rank as i32,
                        &format!("{prefix}.kv_b_proj"),
                    )?;
                // dequantize throws on a non-uint32 packed plane, an uncatchable
                // abort; refuse it as a load error instead (issue #4119).
                mlxcel_core::layers::check_packed_weight_dtype(
                    &format!("{prefix}.kv_b_proj.weight"),
                    mlxcel_core::array_dtype(&w),
                )?;
                unsafe {
                    mlxcel_core::dequantize(
                        &w,
                        &s,
                        &*b as *const _,
                        inferred_gs,
                        inferred_bits,
                        "affine",
                    )
                }
            } else {
                mlxcel_core::copy(&w)
            };

            // Reshape: [num_heads * head_dim, kv_lora_rank] → [num_heads, head_dim, kv_lora_rank]
            let w_3d = mlxcel_core::reshape(&w_full, &[num_heads, head_dim, -1]);

            // Split: wk = [:, :qk_nope_head_dim, :], wv = [:, qk_nope_head_dim:, :]
            let wk = slice_axis(&w_3d, 1, 0, qk_nope_head_dim);
            let wv = slice_axis(&w_3d, 1, qk_nope_head_dim, -1);

            // embed_q: wk.swapaxes(-1, -2) = [num_heads, kv_lora_rank, qk_nope_head_dim]
            let wk = mlxcel_core::transpose_axes(&wk, &[0, 2, 1]);
            let wk = mlxcel_core::copy(&wk);
            let wv = mlxcel_core::copy(&wv);

            weights.insert(format!("{}.embed_q.weight", prefix), wk);
            weights.insert(format!("{}.unembed_out.weight", prefix), wv);
        }

        // Remove rotary embedding frequencies
        let keys_to_remove: Vec<String> = weights
            .keys()
            .filter(|k| k.contains("rotary_emb.inv_freq"))
            .cloned()
            .collect();
        for key in keys_to_remove {
            weights.remove(&key);
        }

        Ok(weights)
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        let rope = DsaRope::from_args(args)?;
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = load_decoder_layer(weights, args, i, &rope)?;
            layers.push(layer);
        }

        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        let lm_head = if !args.tie_word_embeddings {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        } else {
            None
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
        })
    }
}

// Weight Loading Helpers.
fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", name))
}

fn load_decoder_layer(
    weights: &WeightMap,
    args: &ModelArgs,
    layer_idx: usize,
    rope: &DsaRope,
) -> Result<DecoderLayer, String> {
    let prefix = format!("model.layers.{}", layer_idx);
    let group_size = args.group_size();
    let bits = args.bits();

    let self_attn =
        load_mla_attention_with_rope(weights, args, &format!("{}.self_attn", prefix), rope)?;

    let mlp = if args.is_moe_layer(layer_idx) {
        MLPType::MoE(load_moe_block(weights, args, &format!("{}.mlp", prefix))?)
    } else {
        MLPType::Dense(load_dense_mlp(
            weights,
            &format!("{}.mlp", prefix),
            group_size,
            bits,
        )?)
    };

    let input_layernorm_weight =
        get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?;
    let post_attention_layernorm_weight = get_weight_copy(
        weights,
        &format!("{}.post_attention_layernorm.weight", prefix),
    )?;

    Ok(DecoderLayer {
        self_attn,
        mlp,
        input_layernorm: RMSNorm::new(input_layernorm_weight, args.rms_norm_eps),
        post_attention_layernorm: RMSNorm::new(post_attention_layernorm_weight, args.rms_norm_eps),
    })
}

/// [`load_mla_attention_with_rope`] with a RoPE resolved for this block alone.
#[cfg(test)]
fn load_mla_attention(
    weights: &WeightMap,
    args: &ModelArgs,
    prefix: &str,
) -> Result<MLAAttention, String> {
    load_mla_attention_with_rope(weights, args, prefix, &DsaRope::from_args(args)?)
}

/// Load one MLA block. `rope` is the model's resolved RoPE, built once per
/// model; the block and its indexer each take a duplicate handle.
fn load_mla_attention_with_rope(
    weights: &WeightMap,
    args: &ModelArgs,
    prefix: &str,
    rope: &DsaRope,
) -> Result<MLAAttention, String> {
    let group_size = args.group_size();
    let bits = args.bits();
    let q_head_dim = args.q_head_dim() as i32;

    // Compute scale with mscale adjustment
    let mut scale = (q_head_dim as f32).powf(-0.5);
    if args.mscale_all_dim() > 0.0 && args.scaling_factor() > 1.0 {
        let ms = yarn_get_mscale(args.scaling_factor(), args.mscale_all_dim());
        scale *= ms * ms;
    }

    // Indexer ownership (GLM-5.2 IndexShare, #2964). Under a schedule that
    // names `shared` layers the checkpoint must carry indexer weights on
    // exactly the `full` layers: a missing producer indexer would otherwise
    // turn the producer and every consumer after it dense, and stray weights
    // on a consumer mean the schedule does not describe the checkpoint.
    // Without such a schedule an absent indexer stays the dense fallback.
    let layer = layer_index_from_prefix(prefix);
    let shares_indexer = usize::try_from(layer).is_ok_and(|l| args.shares_indexer(l));
    if args.declares_shared_indexers() {
        let wk_key = format!("{prefix}.indexer.wk.weight");
        match (shares_indexer, weights.contains_key(&wk_key)) {
            (true, true) => {
                return Err(format!(
                    "{prefix}: indexer_types[{layer}] is `shared`, but the checkpoint ships \
                     indexer weights (`{wk_key}`) for this layer"
                ));
            }
            (false, false) => {
                return Err(format!(
                    "{prefix}: indexer_types[{layer}] is `full`, but the checkpoint ships no \
                     indexer weights (`{wk_key}`) for this layer"
                ));
            }
            _ => {}
        }
    }
    let indexer = if shares_indexer {
        None
    } else {
        Indexer::load_with_rope(weights, args, prefix, rope)?
    };

    // Load embed_q and unembed_out (decomposed from kv_b_proj by sanitize_weights)
    let (embed_q, unembed_out) = MultiLinear::load_mla_pair(
        weights,
        prefix,
        group_size,
        bits,
        MlaPlaneDims {
            heads: args.num_attention_heads,
            kv_lora_rank: args.kv_lora_rank,
            qk_nope: args.qk_nope_head_dim,
            v_head: args.v_head_dim,
        },
    )?;

    Ok(MLAAttention {
        q_a_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{}.q_a_proj", prefix),
            group_size,
            bits,
        )?,
        q_a_layernorm: RMSNorm::new(
            get_weight_copy(weights, &format!("{}.q_a_layernorm.weight", prefix))?,
            1e-6,
        ),
        q_b_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{}.q_b_proj", prefix),
            group_size,
            bits,
        )?,
        kv_a_proj_with_mqa: UnifiedLinear::from_weights(
            weights,
            &format!("{}.kv_a_proj_with_mqa", prefix),
            group_size,
            bits,
        )?,
        kv_a_layernorm: RMSNorm::new(
            get_weight_copy(weights, &format!("{}.kv_a_layernorm.weight", prefix))?,
            1e-6,
        ),
        embed_q,
        unembed_out,
        o_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{}.o_proj", prefix),
            group_size,
            bits,
        )?,
        indexer,
        shares_indexer,
        num_heads: args.num_attention_heads as i32,
        kv_lora_rank: args.kv_lora_rank as i32,
        qk_nope_head_dim: args.qk_nope_head_dim as i32,
        qk_rope_head_dim: args.qk_rope_head_dim as i32,
        v_head_dim: args.v_head_dim as i32,
        q_head_dim,
        scale,
        rope: rope.duplicate(),
        layer,
    })
}

/// The `N` of a `...layers.N...` weight prefix, or `-1`.
fn layer_index_from_prefix(prefix: &str) -> i32 {
    let mut parts = prefix.split('.');
    while let Some(part) = parts.next() {
        if part == "layers" {
            return parts.next().and_then(|n| n.parse().ok()).unwrap_or(-1);
        }
    }
    -1
}

fn load_dense_mlp(
    weights: &WeightMap,
    prefix: &str,
    group_size: i32,
    bits: i32,
) -> Result<DenseMLP, String> {
    Ok(DenseMLP {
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

fn load_moe_block(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<MoEBlock, String> {
    let group_size = args.group_size();
    let bits = args.bits();
    let n_routed = args.n_routed_experts.unwrap_or(1);

    let gate_weight = get_weight_copy(weights, &format!("{}.gate.weight", prefix))?;
    let e_score_correction_bias =
        get_weight_copy(weights, &format!("{}.gate.e_score_correction_bias", prefix))?;
    let gate = MoEGate {
        weight: gate_weight,
        e_score_correction_bias,
        top_k: args.num_experts_per_tok,
        routed_scaling_factor: args.routed_scaling_factor,
        n_group: args.n_group,
        topk_group: args.topk_group,
        norm_topk_prob: args.norm_topk_prob,
    };

    let experts = load_switch_glu(
        weights,
        &format!("{}.experts", prefix),
        n_routed,
        group_size,
        bits,
    )?;

    let shared_experts = if let Some(_n_shared) = args.n_shared_experts {
        Some(DenseMLP {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.shared_experts.gate_proj", prefix),
                group_size,
                bits,
            )?,
            up_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.shared_experts.up_proj", prefix),
                group_size,
                bits,
            )?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.shared_experts.down_proj", prefix),
                group_size,
                bits,
            )?,
        })
    } else {
        None
    };

    Ok(MoEBlock {
        gate,
        experts,
        shared_experts,
    })
}

fn load_switch_glu(
    weights: &WeightMap,
    prefix: &str,
    num_experts: usize,
    group_size: i32,
    bits: i32,
) -> Result<SwitchGLU, String> {
    Ok(SwitchGLU {
        gate_proj: load_switch_linear(weights, num_experts, prefix, "gate_proj", group_size, bits)?,
        up_proj: load_switch_linear(weights, num_experts, prefix, "up_proj", group_size, bits)?,
        down_proj: load_switch_linear(weights, num_experts, prefix, "down_proj", group_size, bits)?,
    })
}

/// The expert plane when the checkpoint stores it already stacked along the
/// expert axis, as mlx-lm's `sanitize` writes it and the mlx-community
/// conversions ship it: `{mlp}.switch_mlp.{proj}.{weight,scales,biases}` with
/// a leading `num_experts` dimension (issue #3163; DeepSeek-V3.2-4bit could
/// not be loaded without this). `prefix` is the per-expert `{mlp}.experts`
/// prefix; `None` when the checkpoint has no stacked plane there.
fn load_stacked_switch_linear(
    weights: &WeightMap,
    num_experts: usize,
    prefix: &str,
    weight_name: &str,
    group_size: i32,
    bits: i32,
) -> Result<Option<SwitchLinear>, String> {
    let Some(mlp) = prefix.strip_suffix(".experts") else {
        return Ok(None);
    };
    let stacked = format!("{mlp}.switch_mlp.{weight_name}");
    let weight_key = format!("{stacked}.weight");
    if !weights.contains_key(&weight_key) {
        return Ok(None);
    }
    let weight = get_weight_copy(weights, &weight_key)?;
    let planes = mlxcel_core::array_shape(&weight).first().copied();
    if planes != i32::try_from(num_experts).ok() {
        return Err(format!(
            "{weight_key}: stacked expert plane has leading dimension {planes:?}, expected \
             n_routed_experts {num_experts}"
        ));
    }
    if !weights.contains_key(&format!("{stacked}.scales")) {
        crate::models::switch_layers::refuse_cpu_half_expert_plane(&stacked, &weight)?;
        return Ok(Some(SwitchLinear::Regular { weight }));
    }
    validate_expert_quantization_params(&stacked, group_size, bits)?;
    // The scales and biases must be per-expert planes too: a mismatched
    // leading dimension would otherwise surface as an MLX error inside the
    // first `gather_qmm` instead of a load error naming the tensor.
    let plane = |suffix: &str| -> Result<UniquePtr<MlxArray>, String> {
        let key = format!("{stacked}.{suffix}");
        let array = get_weight_copy(weights, &key)?;
        let leading = mlxcel_core::array_shape(&array).first().copied();
        if leading != planes {
            return Err(format!(
                "{key}: stacked expert plane has leading dimension {leading:?}, expected \
                 n_routed_experts {num_experts}"
            ));
        }
        Ok(array)
    };
    let scales = plane("scales")?;
    let biases = plane("biases")?;
    // gather_qmm throws on a non-uint32 packed plane (issue #4119).
    crate::models::switch_layers::check_expert_plane_dtypes(&stacked, &weight, &scales, true)?;
    Ok(Some(SwitchLinear::Quantized {
        weight,
        scales,
        biases,
        group_size,
        bits,
    }))
}

fn load_switch_linear(
    weights: &WeightMap,
    num_experts: usize,
    prefix: &str,
    weight_name: &str,
    group_size: i32,
    bits: i32,
) -> Result<SwitchLinear, String> {
    if let Some(stacked) =
        load_stacked_switch_linear(weights, num_experts, prefix, weight_name, group_size, bits)?
    {
        return Ok(stacked);
    }

    let mut expert_weights = Vec::with_capacity(num_experts);

    // Check if first expert has scales (quantized vs non-quantized)
    let is_quantized = weights.contains_key(&format!("{}.0.{}.scales", prefix, weight_name));

    if is_quantized {
        // Bound the declared pair before any of the per-expert tensors are
        // stacked: this family-local expert type never reaches
        // `reconcile_quantization_layout` and hands the stored pair to
        // `gather_qmm` (issue #958). The pair can also arrive from a GLM
        // config, via `glm_moe_dsa::to_dsv32_args`, rather than a DeepSeek one.
        validate_expert_quantization_params(&format!("{prefix}.{weight_name}"), group_size, bits)?;

        let mut expert_scales = Vec::with_capacity(num_experts);
        let mut expert_biases = Vec::with_capacity(num_experts);

        for expert_idx in 0..num_experts {
            expert_weights.push(get_weight_copy(
                weights,
                &format!("{}.{}.{}.weight", prefix, expert_idx, weight_name),
            )?);
            expert_scales.push(get_weight_copy(
                weights,
                &format!("{}.{}.{}.scales", prefix, expert_idx, weight_name),
            )?);
            expert_biases.push(get_weight_copy(
                weights,
                &format!("{}.{}.{}.biases", prefix, expert_idx, weight_name),
            )?);
        }

        let weight = mlxcel_core::utils::stack_arrays(&expert_weights, 0);
        let scales = mlxcel_core::utils::stack_arrays(&expert_scales, 0);
        let biases = mlxcel_core::utils::stack_arrays(&expert_biases, 0);
        // Checked on the stacked plane that is stored: stacking promotes, so a
        // float expert shows up here (issue #4119).
        crate::models::switch_layers::check_expert_plane_dtypes(
            &format!("{prefix}.{weight_name}"),
            &weight,
            &scales,
            true,
        )?;
        Ok(SwitchLinear::Quantized {
            weight,
            scales,
            biases,
            group_size,
            bits,
        })
    } else {
        for expert_idx in 0..num_experts {
            expert_weights.push(get_weight_copy(
                weights,
                &format!("{}.{}.{}.weight", prefix, expert_idx, weight_name),
            )?);
        }
        let weight = mlxcel_core::utils::stack_arrays(&expert_weights, 0);
        crate::models::switch_layers::refuse_cpu_half_expert_plane(
            &format!("{prefix}.{weight_name}"),
            &weight,
        )?;
        Ok(SwitchLinear::Regular { weight })
    }
}

/// Stage-local slice of the DeepSeek-V3.2 decoder for pipeline parallelism:
/// the layers in a [`LayerFilter`] range, plus the embedding and the final norm
/// and head when the stage hosts them.
///
/// Used by: the GLM-MoE-DSA and DeepSeek-V3.2 pipeline stage executors
/// (`src/distributed/pipeline/stage_executor/{glm_moe_dsa,deepseek_v32}.rs`).
pub(crate) struct DeepSeekV32StageModel {
    filter: LayerFilter,
    embed_tokens: Option<UnifiedEmbedding>,
    layers: Vec<DecoderLayer>,
    norm: Option<RMSNorm>,
    lm_head: Option<UnifiedLinear>,
}

impl DeepSeekV32StageModel {
    pub(crate) fn from_filtered_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        filter: &LayerFilter,
        stage_index: usize,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();
        let load_embeddings =
            filter.has_embedding || (args.tie_word_embeddings && filter.has_lm_head);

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

        // A `shared` DSA layer attends with the selection of the nearest
        // earlier `full` layer, which a stage that starts on it never runs.
        let start = filter.layer_range.start;
        if args.shares_indexer(start) {
            let producer = (0..start).rev().find(|&l| !args.shares_indexer(l));
            return Err(format!(
                "stage {stage_index} starts at layer {start}, a `shared` DSA indexer layer \
                 (indexer_types[{start}]); its producer {} runs on an earlier stage and its \
                 top-k selection is not passed between stages. Split the stages at a `full` \
                 indexer layer",
                producer.map_or_else(|| "(none)".to_string(), |l| format!("layer {l}"))
            ));
        }
        let rope = DsaRope::from_args(args)?;
        let mut layers = Vec::with_capacity(filter.num_layers());
        for layer_idx in filter.layer_range.clone() {
            layers.push(load_decoder_layer(weights, args, layer_idx, &rope)?);
        }

        if layers.is_empty() {
            return Err(format!(
                "stage {} did not load any layers from range {}..{}",
                stage_index, filter.layer_range.start, filter.layer_range.end
            ));
        }

        let norm = if filter.has_lm_head {
            Some(RMSNorm::new(
                get_weight_copy(weights, "model.norm.weight")?,
                args.rms_norm_eps,
            ))
        } else {
            None
        };

        let lm_head = if filter.has_lm_head && !args.tie_word_embeddings {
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

    pub(crate) fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    pub(crate) fn execute_from_token_ids(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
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
        caches: &mut [KVCache],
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
        caches: &mut [KVCache],
        last_pos: Option<usize>,
    ) -> Result<StageExecutionOutput, String> {
        if caches.len() != self.layers.len() {
            return Err(format!(
                "stage cache count mismatch: expected {}, got {}",
                self.layers.len(),
                caches.len()
            ));
        }

        // A stage never starts on a `shared` layer (`from_filtered_weights`),
        // so every consumer here has its producer on this stage.
        let mut handoff = DsaHandoff::default();
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            hidden = layer.forward(&hidden, None, cache, &mut handoff);
        }

        // Norm and head act per position, so slicing first yields the row the
        // full projection would have (#3081).
        let hidden = match (self.filter.has_lm_head, last_pos) {
            (true, Some(pos)) => mlxcel_core::generate::logits_at_position(&hidden, pos),
            _ => hidden,
        };
        let hidden = if let Some(norm) = &self.norm {
            norm.forward(&hidden)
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

// LanguageModel trait implementation.
impl LanguageModel for DeepSeekV32Model {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        DeepSeekV32Model::forward(self, input_ids, caches, mask)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<mlxcel_core::cache::SequenceId>,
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
        DeepSeekV32Model::make_caches(self)
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        route_batched_decode(self, input_ids, batch_caches, |caches| {
            self.forward_batched_impl(input_ids, caches)
        })
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        vec![100001] // <|end▁of▁sentence|>
    }
}
