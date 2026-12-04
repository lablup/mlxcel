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

//! Ling-2.6-flash / `bailing_hybrid`: GLA linear attention interleaved with
//! absorbed MLA, feeding a sigmoid group-limited MoE.
//!
//! Ported from mlx-lm's
//! [`bailing_hybrid`](https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models/bailing_hybrid)
//! (ml-explore/mlx-lm#1227). This is the V2.5 stack: Ling-3.0 and Ling-3.1-flash
//! share the same `model_type` but declare `BailingMoeV3ForCausalLM`, a KDA plus
//! head-gated MLA stack that is not this model. Detection dispatches on
//! `architectures`; see [`crate::models::detection`].
//!
//! # Three layer kinds
//!
//! The stack interleaves two attention flavours and two FFN flavours:
//!
//! - Every `layer_group_size`-th layer (1:7 on the flash, so 7, 15, 23 and 31
//!   of 32) is **absorbed MLA**: DeepSeek-V3's latent attention, with the
//!   `kv_b_proj` pre-split into `embed_q` / `unembed_out`. See
//!   [`MultiLatentAttention`].
//! - Every other layer is **gated linear attention**: the same `recurrent_gla`
//!   recurrence as `bailing_moe_linear`, but with a different decay schedule, a
//!   float32 recurrent state, and a RoPE offset taken from the first MLA layer's
//!   cache. See [`HybridLinearAttention`].
//! - Layers below `first_k_dense_replace` use a dense SwiGLU MLP; the rest use
//!   the Bailing sparse block (group-limited sigmoid routing, one shared
//!   expert).
//!
//! The three deltas from `bailing_moe_linear` are correctness-critical and
//! invisible to a load:
//!
//! 1. **`layer_decay_unshifted`, not `layer_decay`.** The Ring schedule is
//!    `1 - max(0, layer_idx - 1) / (n - 1) + 1e-5`; this stack is
//!    `1 - layer_idx / (n - 1) + 1e-5`, with no clamp on the first layer. See
//!    [`crate::models::bailing_moe_linear::layer_decay_unshifted`].
//! 2. **The GLA state is float32.** Upstream `recurrent_gla` initializes `h` in
//!    `mx.float32` and casts the decay into its dtype, while
//!    `bailing_moe_linear` carries the state in the activation dtype.
//! 3. **Dropped groups are masked with `-inf`, not `0`.** The router correction
//!    bias can make a kept score negative, and a zero fill would then outrank
//!    it. See [`crate::models::switch_layers::GroupMaskFill::NegInf`].
//!
//! # Untrusted config
//!
//! `config.json` arrives from a third-party HuggingFace repo, so
//! [`ModelArgs::validate`] rejects every scalar that could size an allocation,
//! divide, or reach an MLX kernel outside its preconditions, and
//! [`validate_weights`] rejects a tensor whose shape disagrees with the config.
//! Both run at load time: an MLX C++ exception crossing the cxx bridge is an
//! uncatchable abort at the first forward pass.

use mlxcel_core::cache::{CachePool, KVCacheMode, SequenceId, SequenceStateLayout};
use mlxcel_core::generate::{LanguageModel, route_batched_decode_with_ids};
use mlxcel_core::layers::{
    KVCache, MultiLinear, RMSNorm, RegularMultiLinear, UnifiedEmbedding, UnifiedLinear,
};
use mlxcel_core::utils::{PrefillAttention, prefill_causal_mask, slice_axis};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

use crate::models::bailing_moe::{
    BailingMoeGate, BailingMoeMLP, BailingMoeSparseBlock, ScoreFunction, router_prefix,
};
use crate::models::bailing_moe_linear::{
    BailingLinearCache, GroupRMSNorm, LinearAttentionCache, gla_chunked, gla_sequential,
    layer_decay_unshifted,
};
use crate::models::gpt2::{dim_eq, validate_embedding_table};
use crate::models::mla_rope::MlaRope;
use crate::models::model_owned::{KvCacheLayerModes, ModelOwnedSequenceState};
use crate::models::switch_layers::{GroupMaskFill, SwitchGLU};

/// Chunk length for the chunked GLA prefill.
///
/// The same value `bailing_moe_linear` uses: 64 keeps the `[B, H, C, C]`
/// intra-chunk score matrix small relative to a decode-sized allocation while
/// keeping the number of sequential inter-chunk steps low.
const GLA_CHUNK: i32 = 64;

// Configuration.

/// `bailing_hybrid` `config.json`.
///
/// Field-for-field upstream's `ModelArgs`. It is a separate type from
/// `bailing_moe_linear::ModelArgs` because the MLA fields, the decay schedule,
/// the float32 GLA state and the `-inf` group mask all differ; widening the
/// linear family's config to carry them would make a Ring checkpoint parse
/// fields no Ring layer reads.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    #[serde(default = "default_model_type")]
    pub model_type: String,

    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,

    /// Declared by every published config and never read: the MLA layers use
    /// `num_attention_heads` and the GLA layers set their KV head count equal to
    /// it. Parsed so a config round-trips, ignored as upstream does.
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,

    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    pub n_group: usize,
    pub topk_group: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,

    /// Every `layer_group_size`-th layer is MLA; the tail beyond the last whole
    /// group is MLA too. See [`ModelArgs::is_global_layer`].
    pub layer_group_size: usize,
    /// Number of groups [`GroupRMSNorm`] splits the GLA output into.
    pub group_norm_size: usize,

    pub vocab_size: usize,

    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    pub routed_scaling_factor: f32,

    /// Head width for both attention flavours. Absent means
    /// `hidden_size / num_attention_heads`, which is what upstream's
    /// `__post_init__` computes.
    #[serde(default)]
    pub head_dim: Option<usize>,

    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub v_head_dim: usize,

    /// `null` selects a direct `q_proj` and no `q_a_*` chain.
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    #[serde(default)]
    pub moe_shared_expert_intermediate_size: Option<usize>,

    /// `true` rotates adjacent channel pairs (`fast_rope` traditional layout).
    #[serde(default = "default_true")]
    pub rope_interleave: bool,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    #[serde(default)]
    pub rope_scaling: Option<HashMap<String, serde_json::Value>>,

    #[serde(default)]
    pub use_qkv_bias: bool,
    #[serde(default)]
    pub use_bias: bool,
    #[serde(default = "default_true")]
    pub use_qk_norm: bool,
    #[serde(default = "default_score_function")]
    pub score_function: String,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_true")]
    pub moe_router_enable_expert_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,

    #[serde(default)]
    pub eos_token_id: Option<TokenIdField>,
    #[serde(default)]
    pub quantization: Option<Quantization>,
}

/// A `config.json` token-id field, which may be a single int or a list of ints.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum TokenIdField {
    Single(i32),
    Multiple(Vec<i32>),
}

impl TokenIdField {
    /// Used by: Bailing Hybrid, BailingMoeV3 (`ModelArgs::eos_token_ids`).
    pub(crate) fn ids(&self) -> Vec<i32> {
        match self {
            Self::Single(id) => vec![*id],
            Self::Multiple(ids) => ids.clone(),
        }
    }
}

/// The top-level `quantization` block. Per-tensor overrides are not parsed:
/// `UnifiedLinear`, `SwitchLinear` and `UnifiedEmbedding` reconcile bits and
/// group size from the tensors they load.
#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

fn default_model_type() -> String {
    "bailing_hybrid".to_string()
}
fn default_true() -> bool {
    true
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_max_position_embeddings() -> usize {
    32_768
}
fn default_partial_rotary_factor() -> f32 {
    0.5
}
fn default_score_function() -> String {
    "sigmoid".to_string()
}

/// Upper bounds on the architecture scalars a config may declare. Same
/// rationale as `bailing_moe_linear`'s: `config.json` is untrusted input, and
/// each ceiling sits orders of magnitude above Ling-2.6-flash (32 layers,
/// `hidden_size` 4096, 256 experts, `vocab_size` 157184).
const MAX_NUM_HIDDEN_LAYERS: usize = 1024;
const MAX_HIDDEN_SIZE: usize = 65_536;
const MAX_NUM_ATTENTION_HEADS: usize = 4096;
const MAX_HEAD_DIM: usize = 8192;
const MAX_INTERMEDIATE_SIZE: usize = 1 << 22;
const MAX_MAX_POSITION_EMBEDDINGS: usize = 1 << 22;
const MAX_VOCAB_SIZE: usize = 1 << 24;
const MAX_NUM_EXPERTS: usize = 4096;
const MAX_NUM_SHARED_EXPERTS: usize = 1024;

impl ModelArgs {
    /// Head width for both attention flavours: the explicit `head_dim` when the
    /// config declares one, `hidden_size / num_attention_heads` otherwise.
    ///
    /// Only valid after [`ModelArgs::validate`], which rejects
    /// `num_attention_heads == 0` and an indivisible pair when `head_dim` is
    /// absent.
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// `qk_nope_head_dim + qk_rope_head_dim`, the MLA query/key row width.
    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Channels per head the GLA layers rotate:
    /// `int(head_dim * partial_rotary_factor)`.
    pub fn gla_rope_dims(&self) -> i32 {
        (self.partial_rotary_factor * self.head_dim() as f32) as i32
    }

    /// Output width of a GLA layer's fused `query_key_value`:
    /// `3 * num_attention_heads * head_dim`, because the GLA path is
    /// multi-head (KV heads equal query heads).
    pub fn gla_qkv_out_features(&self) -> usize {
        3 * self.num_attention_heads * self.head_dim()
    }

    /// Width of the GLA output (`num_heads * head_dim`), which `g_norm`,
    /// `g_proj` and the sigmoid gate all match.
    pub fn gla_output_width(&self) -> usize {
        self.num_attention_heads * self.head_dim()
    }

    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    pub fn has_routed_experts(&self) -> bool {
        self.num_experts > 0
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.has_routed_experts() && layer_idx >= self.first_k_dense_replace
    }

    /// Width of the single shared MLP, matching upstream `bailing_hybrid`'s
    /// `moe_shared_expert_intermediate_size or moe_intermediate_size *
    /// num_shared_experts`.
    ///
    /// `or` is Python's falsy-or: a declared
    /// `moe_shared_expert_intermediate_size` is used **as-is**, not multiplied by
    /// the shared-expert count, and only an absent or zero value falls back to
    /// `moe_intermediate_size * num_shared_experts`. `bailing_moe_linear` places
    /// the multiplication outside the `or` instead, so copying its formula here
    /// would size the shared MLP `num_shared_experts` times too wide whenever both
    /// a shared width and a count above one are set.
    pub fn shared_expert_intermediate_size(&self) -> usize {
        match self.moe_shared_expert_intermediate_size {
            Some(dim) if dim > 0 => dim,
            _ => self
                .moe_intermediate_size
                .saturating_mul(self.num_shared_experts),
        }
    }

    pub fn has_shared_expert(&self) -> bool {
        self.num_shared_experts > 0
    }

    /// Whether layer `layer_idx` is an MLA (global) layer, upstream's
    /// `DecoderLayer.__init__`:
    ///
    /// ```text
    /// (layer_idx + 1) % layer_group_size == 0
    ///   or layer_idx >= num_hidden_layers // layer_group_size * layer_group_size
    /// ```
    ///
    /// The second clause is the tail: when the stack does not divide evenly,
    /// every leftover layer at the end is MLA. It never fires on the 32-layer
    /// flash (32 = 4 * 8), where the modulus selects 7, 15, 23 and 31.
    pub fn is_global_layer(&self, layer_idx: usize) -> bool {
        if self.layer_group_size == 0 {
            return true;
        }
        (layer_idx + 1).is_multiple_of(self.layer_group_size)
            || layer_idx >= self.num_hidden_layers / self.layer_group_size * self.layer_group_size
    }

    /// Index of the first MLA layer, whose KV cache carries the sequence offset
    /// every GLA layer's RoPE reads. Upstream hardcodes `layer_group_size - 1`;
    /// resolved by scan here so a stack shorter than one group still works.
    pub fn global_layer_index(&self) -> Option<usize> {
        (0..self.num_hidden_layers).find(|&i| self.is_global_layer(i))
    }

    pub fn score_function(&self) -> ScoreFunction {
        match self.score_function.as_str() {
            "sigmoid" => ScoreFunction::Sigmoid,
            _ => ScoreFunction::Softmax,
        }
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

    pub fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_id
            .as_ref()
            .map(TokenIdField::ids)
            .unwrap_or_default()
    }

    /// Reject a `config.json` that cannot describe a Ling hybrid, before any
    /// field sizes an allocation, divides, or reaches an MLX kernel.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_attention_heads == 0 || self.num_attention_heads > MAX_NUM_ATTENTION_HEADS {
            return Err(format!(
                "Bailing hybrid num_attention_heads ({}) must be between 1 and \
                 {MAX_NUM_ATTENTION_HEADS}",
                self.num_attention_heads
            ));
        }
        if self.hidden_size == 0 || self.hidden_size > MAX_HIDDEN_SIZE {
            return Err(format!(
                "Bailing hybrid hidden_size ({}) must be between 1 and {MAX_HIDDEN_SIZE}",
                self.hidden_size
            ));
        }
        if self.head_dim.is_none() && !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(format!(
                "Bailing hybrid hidden_size ({}) must be divisible by num_attention_heads ({}) \
                 when head_dim is absent; it is the divisor `__post_init__` uses to derive the \
                 head width",
                self.hidden_size, self.num_attention_heads
            ));
        }
        let head_dim = self.head_dim();
        if head_dim == 0 || head_dim > MAX_HEAD_DIM {
            return Err(format!(
                "Bailing hybrid head_dim ({head_dim}) must be between 1 and {MAX_HEAD_DIM}"
            ));
        }
        if self.num_hidden_layers == 0 || self.num_hidden_layers > MAX_NUM_HIDDEN_LAYERS {
            return Err(format!(
                "Bailing hybrid num_hidden_layers ({}) must be between 1 and \
                 {MAX_NUM_HIDDEN_LAYERS}",
                self.num_hidden_layers
            ));
        }
        if self.layer_group_size == 0 {
            return Err(
                "Bailing hybrid layer_group_size must be at least 1; it is the modulus that \
                 selects the MLA layers, and 0 would divide by zero"
                    .to_string(),
            );
        }
        if self.group_norm_size == 0 {
            return Err(
                "Bailing hybrid group_norm_size must be at least 1; the GLA output normalizer \
                 reshapes its last axis into that many groups"
                    .to_string(),
            );
        }
        let gla_width = self.gla_output_width();
        if !gla_width.is_multiple_of(self.group_norm_size) {
            return Err(format!(
                "Bailing hybrid group_norm_size ({}) must divide the GLA output width ({gla_width} \
                 = num_attention_heads {} * head_dim {head_dim}); GroupRMSNorm reshapes that axis \
                 into group_norm_size equal groups",
                self.group_norm_size, self.num_attention_heads
            ));
        }

        for (label, value, max) in [
            (
                "intermediate_size",
                self.intermediate_size,
                MAX_INTERMEDIATE_SIZE,
            ),
            (
                "moe_intermediate_size",
                self.moe_intermediate_size,
                MAX_INTERMEDIATE_SIZE,
            ),
        ] {
            if value == 0 || value > max {
                return Err(format!(
                    "Bailing hybrid {label} ({value}) must be between 1 and {max}"
                ));
            }
        }
        if self.vocab_size == 0 || self.vocab_size > MAX_VOCAB_SIZE {
            return Err(format!(
                "Bailing hybrid vocab_size ({}) must be between 1 and {MAX_VOCAB_SIZE}",
                self.vocab_size
            ));
        }
        if self.max_position_embeddings == 0
            || self.max_position_embeddings > MAX_MAX_POSITION_EMBEDDINGS
        {
            return Err(format!(
                "Bailing hybrid max_position_embeddings ({}) must be between 1 and \
                 {MAX_MAX_POSITION_EMBEDDINGS}",
                self.max_position_embeddings
            ));
        }
        if self.first_k_dense_replace > self.num_hidden_layers {
            return Err(format!(
                "Bailing hybrid first_k_dense_replace ({}) must not exceed num_hidden_layers ({})",
                self.first_k_dense_replace, self.num_hidden_layers
            ));
        }

        for (label, value) in [
            ("kv_lora_rank", self.kv_lora_rank),
            ("qk_rope_head_dim", self.qk_rope_head_dim),
            ("qk_nope_head_dim", self.qk_nope_head_dim),
            ("v_head_dim", self.v_head_dim),
        ] {
            if value == 0 || value > MAX_HEAD_DIM {
                return Err(format!(
                    "Bailing hybrid {label} ({value}) must be between 1 and {MAX_HEAD_DIM}"
                ));
            }
        }
        if let Some(rank) = self.q_lora_rank
            && (rank == 0 || rank > MAX_HIDDEN_SIZE)
        {
            return Err(format!(
                "Bailing hybrid q_lora_rank ({rank}) must be between 1 and {MAX_HIDDEN_SIZE}, or \
                 null for a direct q_proj"
            ));
        }

        self.validate_routing()?;
        self.validate_rope()?;
        self.validate_norm_eps()?;
        self.validate_quantization()
    }

    fn validate_routing(&self) -> Result<(), String> {
        if !self.has_routed_experts() {
            return Ok(());
        }
        if self.num_experts > MAX_NUM_EXPERTS {
            return Err(format!(
                "Bailing hybrid num_experts ({}) must not exceed {MAX_NUM_EXPERTS}",
                self.num_experts
            ));
        }
        if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.num_experts {
            return Err(format!(
                "Bailing hybrid num_experts_per_tok ({}) must be between 1 and num_experts ({})",
                self.num_experts_per_tok, self.num_experts
            ));
        }
        if !matches!(self.score_function.as_str(), "softmax" | "sigmoid") {
            return Err(format!(
                "Bailing hybrid score_function ({:?}) must be \"softmax\" or \"sigmoid\"; an \
                 unrecognized value is rejected rather than silently falling back because either \
                 fallback changes the routing distribution on every token",
                self.score_function
            ));
        }
        if self.n_group == 0 {
            return Err(
                "Bailing hybrid n_group must be at least 1 (1 disables grouped routing)"
                    .to_string(),
            );
        }
        if self.n_group > 1 {
            if !self.num_experts.is_multiple_of(self.n_group) {
                return Err(format!(
                    "Bailing hybrid num_experts ({}) must be divisible by n_group ({}); grouped \
                     routing reshapes the score row into n_group equal groups",
                    self.num_experts, self.n_group
                ));
            }
            if self.topk_group == 0 || self.topk_group > self.n_group {
                return Err(format!(
                    "Bailing hybrid topk_group ({}) must be between 1 and n_group ({})",
                    self.topk_group, self.n_group
                ));
            }
        }
        if !self.routed_scaling_factor.is_finite() {
            return Err(format!(
                "Bailing hybrid routed_scaling_factor ({}) must be finite; it multiplies every \
                 routed expert weight",
                self.routed_scaling_factor
            ));
        }
        if self.num_shared_experts > MAX_NUM_SHARED_EXPERTS {
            return Err(format!(
                "Bailing hybrid num_shared_experts ({}) must not exceed {MAX_NUM_SHARED_EXPERTS}",
                self.num_shared_experts
            ));
        }
        Ok(())
    }

    fn validate_rope(&self) -> Result<(), String> {
        if !self.partial_rotary_factor.is_finite() {
            return Err(format!(
                "Bailing hybrid partial_rotary_factor ({}) must be a finite number",
                self.partial_rotary_factor
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!(
                "Bailing hybrid rope_theta ({}) must be a finite positive number",
                self.rope_theta
            ));
        }
        let dims = usize::try_from(self.gla_rope_dims()).unwrap_or(0);
        let head_dim = self.head_dim();
        if dims == 0 || dims > head_dim || !dims.is_multiple_of(2) {
            return Err(format!(
                "Bailing hybrid GLA rotary width resolves to {} for a head of width {head_dim}; \
                 it must be an even number between 2 and {head_dim}. MLX throws on a rope `dims` \
                 outside that range, and an MLX C++ exception crossing the cxx bridge is an \
                 uncatchable abort at the first forward pass rather than a load error. Check \
                 partial_rotary_factor ({}).",
                self.gla_rope_dims(),
                self.partial_rotary_factor
            ));
        }
        // The MLA layers rotate exactly `qk_rope_head_dim` channels of a tensor
        // whose last axis is that width, so the upper-bound half of the check
        // above is already satisfied by `validate`'s per-field bound. Evenness
        // is not: MLX enforces it by throwing inside `fast_rope`, which crosses
        // the cxx bridge as an uncatchable abort at the first forward pass.
        if !self.qk_rope_head_dim.is_multiple_of(2) {
            return Err(format!(
                "Bailing hybrid qk_rope_head_dim ({}) must be even; the MLA layers rotate channel \
                 pairs over that width, and MLX throws on an odd rope `dims`",
                self.qk_rope_head_dim
            ));
        }
        Ok(())
    }

    fn validate_norm_eps(&self) -> Result<(), String> {
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(format!(
                "Bailing hybrid rms_norm_eps ({}) must be a finite positive number",
                self.rms_norm_eps
            ));
        }
        Ok(())
    }

    fn validate_quantization(&self) -> Result<(), String> {
        let Some(quantization) = self.quantization.as_ref() else {
            return Ok(());
        };
        mlxcel_core::layers::validate_quantization_params(
            quantization.group_size,
            quantization.bits,
        )
        .map_err(|e| format!("Bailing hybrid config.json: {e}"))
    }

    /// The MLA attention scale, upstream `qk_head_dim ** -0.5` with the YaRN
    /// magnitude folded in by `apply_yarn_mscale`.
    ///
    /// Mirrors mlx-lm's `apply_yarn_mscale`: no block, a `"default"` type, a
    /// zero `mscale_all_dim` or a `factor <= 1` leaves the scale untouched.
    pub fn attention_scale(&self) -> f32 {
        mla_attention_scale(self.q_head_dim(), self.rope_scaling.as_ref())
    }
}

/// `q_head_dim ** -0.5` with the YaRN magnitude folded in, mlx-lm's
/// `apply_yarn_mscale`: no block, a `"default"` type, a zero `mscale_all_dim`
/// or a `factor <= 1` leaves the scale untouched.
///
/// Used by: Bailing Hybrid (`ModelArgs::attention_scale`), BailingMoeV3.
pub(crate) fn mla_attention_scale(
    q_head_dim: usize,
    rope_scaling: Option<&HashMap<String, serde_json::Value>>,
) -> f32 {
    let scale = (q_head_dim as f32).powf(-0.5);
    let Some(block) = rope_scaling else {
        return scale;
    };
    let kind = block
        .get("rope_type")
        .or_else(|| block.get("type"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("default");
    let mscale_all_dim = block
        .get("mscale_all_dim")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    let factor = block
        .get("factor")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(1.0);
    if kind == "default" || mscale_all_dim == 0.0 || factor <= 1.0 {
        return scale;
    }
    let s = (0.1 * mscale_all_dim * factor.ln() + 1.0) as f32;
    scale * s * s
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

// Weights.

/// Upstream's `sanitize`, applied before the layers are built.
///
/// Three renames/splits and one drop:
///
/// - `mlp.gate.weight` becomes `mlp.gate.gate_proj.weight`. The raw and the
///   converted spelling both load anyway ([`router_prefix`] probes both), so
///   this is structural tidiness rather than a correctness requirement.
/// - `attention.kv_b_proj.weight` splits into `embed_q` and `unembed_out`.
///   Skipped when `embed_q` already exists, which is the mlx-community
///   `-mlx-*bit` layout: the converter runs this sanitizer and then quantizes
///   through the model's `quant_predicate`, which keeps `embed_q` /
///   `unembed_out` unquantized. The published
///   `mlx-community/Ling-2.6-flash-mlx-4bit` (revision `bd458afd`) nevertheless
///   ships both planes 4-bit quantized; `MultiLinear` loads either form.
/// - Every `model.layers.N.*` with `N >= num_hidden_layers` is dropped. The
///   checkpoint appends its MTP layer after the decoder stack. The check names
///   the layer index exactly, so the shared expert at `mlp.shared_experts` and
///   the router keys of a real layer survive.
///
/// The per-expert `mlp.experts.{e}.{proj}` tensors are not stacked here: the
/// shared `SwitchGLU` loader stacks them when it sees that layout.
pub fn sanitize_weights(mut weights: WeightMap, args: &ModelArgs) -> Result<WeightMap, String> {
    let n_layers = args.num_hidden_layers;
    if args.tie_word_embeddings {
        weights.remove("lm_head.weight");
    }

    for layer in 0..n_layers {
        let prefix = format!("model.layers.{layer}");

        if let Some(weight) = weights.remove(&format!("{prefix}.mlp.gate.weight")) {
            weights.insert(format!("{prefix}.mlp.gate.gate_proj.weight"), weight);
        }

        let attention = format!("{prefix}.attention");
        if weights.contains_key(&format!("{attention}.embed_q.weight"))
            || !weights.contains_key(&format!("{attention}.kv_b_proj.weight"))
        {
            continue;
        }
        if let Some((embed_q, unembed_out)) = split_kv_b_proj(&weights, &attention, args)? {
            weights.remove(&format!("{attention}.kv_b_proj.weight"));
            weights.remove(&format!("{attention}.kv_b_proj.scales"));
            weights.remove(&format!("{attention}.kv_b_proj.biases"));
            weights.insert(format!("{attention}.embed_q.weight"), embed_q);
            weights.insert(format!("{attention}.unembed_out.weight"), unembed_out);
        }
    }

    let tail: Vec<String> = weights
        .keys()
        .filter(|key| is_mtp_layer_key(key, n_layers))
        .cloned()
        .collect();
    for key in tail {
        weights.remove(&key);
    }
    Ok(weights)
}

/// Whether `key` belongs to a decoder layer at or past `n_layers` (the MTP
/// trailer). Anchored to `model.layers.<digits>.` so an unrelated key that
/// merely contains a large number is never dropped.
///
/// Used by: Bailing Hybrid, BailingMoeV3 (`sanitize_weights`).
pub(crate) fn is_mtp_layer_key(key: &str, n_layers: usize) -> bool {
    let Some(rest) = key.strip_prefix("model.layers.") else {
        return false;
    };
    let Some((index, _)) = rest.split_once('.') else {
        return false;
    };
    index
        .parse::<usize>()
        .is_ok_and(|parsed| parsed >= n_layers)
}

/// Split `kv_b_proj` into `embed_q` (`[H, kv_lora, nope]`) and `unembed_out`
/// (`[H, v, kv_lora]`), dequantizing first when the plane is quantized.
///
/// The shapes match `deepseek_v3::sanitize_weights_with_args`: reshape
/// `[H * (nope + v), kv_lora]` to `[H, nope + v, kv_lora]`, take
/// `v[:, :nope, :]` and swap its last two axes for `embed_q`, and take
/// `v[:, nope:, :]` for `unembed_out`.
fn split_kv_b_proj(
    weights: &WeightMap,
    attention: &str,
    args: &ModelArgs,
) -> Result<Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>, String> {
    let Some(weight) = weights.get(&format!("{attention}.kv_b_proj.weight")) else {
        return Ok(None);
    };
    let full = if weights.contains_key(&format!("{attention}.kv_b_proj.scales")) {
        let scales = weights
            .get(&format!("{attention}.kv_b_proj.scales"))
            .ok_or_else(|| format!("{attention}.kv_b_proj.scales disappeared mid-read"))?;
        let biases = weights
            .get(&format!("{attention}.kv_b_proj.biases"))
            .ok_or_else(|| {
                format!(
                    "{attention}.kv_b_proj has scales but no biases; only affine-quantized \
                     kv_b_proj planes can be split, and the block-float modes ship no zero points"
                )
            })?;
        let (group_size, bits) = mlxcel_core::layers::infer_mla_quantization_params(
            &mlxcel_core::array_shape(weight),
            &mlxcel_core::array_shape(scales),
            args.kv_lora_rank as i32,
            &format!("{attention}.kv_b_proj"),
        )?;
        // SAFETY: `scales` and `biases` outlive the call.
        unsafe {
            mlxcel_core::dequantize(
                weight,
                scales,
                &**biases as *const MlxArray,
                group_size,
                bits,
                "affine",
            )
        }
    } else {
        mlxcel_core::copy(weight)
    };

    let num_heads = args.num_attention_heads as i32;
    let head_dim = (args.qk_nope_head_dim + args.v_head_dim) as i32;
    let nope = args.qk_nope_head_dim as i32;
    let shape = mlxcel_core::array_shape(&full);
    let expected_rows = num_heads * head_dim;
    if shape.len() != 2 || shape[0] != expected_rows {
        return Err(format!(
            "{attention}.kv_b_proj.weight shape {shape:?}: expected [{expected_rows}, \
             kv_lora_rank]; the split reshapes it to [num_attention_heads, \
             qk_nope_head_dim + v_head_dim, kv_lora_rank]"
        ));
    }

    let w3d = mlxcel_core::reshape(&full, &[num_heads, head_dim, -1]);
    let wk = slice_axis(&w3d, 1, 0, nope);
    let wv = slice_axis(&w3d, 1, nope, -1);
    Ok(Some((
        mlxcel_core::copy(&mlxcel_core::transpose_axes(&wk, &[0, 2, 1])),
        mlxcel_core::copy(&wv),
    )))
}

// Weight-shape validation.

fn quant_mode(weights: &WeightMap, prefix: &str, group_size: i32, bits: i32) -> &'static str {
    let has_biases = weights.contains_key(&format!("{prefix}.biases"));
    mlxcel_core::layers::infer_quantization_mode(has_biases, group_size, bits)
}

/// Used by: Bailing Hybrid, BailingMoeV3 (`validate_weights`).
pub(crate) fn validate_quantized_packing(
    weights: &WeightMap,
    prefix: &str,
    in_features: usize,
    group_size: i32,
    bits: i32,
) -> Result<(), String> {
    let Some(scales) = weights.get(&format!("{prefix}.scales")) else {
        return Ok(());
    };
    let weight = weights
        .get(&format!("{prefix}.weight"))
        .ok_or_else(|| format!("Weight not found: {prefix}.weight (but {prefix}.scales exists)"))?;
    let w_shape = mlxcel_core::array_shape(weight);
    let s_shape = mlxcel_core::array_shape(scales);
    let bias_shape = weights
        .get(&format!("{prefix}.biases"))
        .map(|biases| mlxcel_core::array_shape(biases));

    mlxcel_core::layers::validate_quantized_packing(
        prefix,
        &mlxcel_core::layers::QuantizedTensorShapes {
            weight: &w_shape,
            scales: &s_shape,
            biases: bias_shape.as_deref(),
        },
        in_features,
        group_size,
        bits,
        quant_mode(weights, prefix, group_size, bits),
    )
}

/// Used by: Bailing Hybrid, BailingMoeV3 (`validate_weights`).
pub(crate) fn validate_projection(
    weights: &WeightMap,
    prefix: &str,
    out_features: usize,
    in_features: usize,
    group_size: i32,
    bits: i32,
) -> Result<(), String> {
    let weight_name = format!("{prefix}.weight");
    let weight = weights
        .get(&weight_name)
        .ok_or_else(|| format!("Weight not found: {weight_name}"))?;
    let shape = mlxcel_core::array_shape(weight);
    if shape.len() != 2 {
        return Err(format!(
            "unexpected {weight_name} shape {shape:?}: expected a 2-D [out, in] projection"
        ));
    }
    if !dim_eq(shape[0], out_features) {
        return Err(format!(
            "unexpected {weight_name} shape {shape:?}: expected {out_features} rows"
        ));
    }
    let quantized = weights.contains_key(&format!("{prefix}.scales"));
    if !quantized && !dim_eq(shape[1], in_features) {
        return Err(format!(
            "unexpected {weight_name} shape {shape:?}: expected [{out_features}, {in_features}]"
        ));
    }
    validate_quantized_packing(weights, prefix, in_features, group_size, bits)?;
    Ok(())
}

/// Used by: Bailing Hybrid, BailingMoeV3 (`validate_weights`).
pub(crate) fn validate_norm(weights: &WeightMap, key: &str, dim: usize) -> Result<(), String> {
    let weight = weights
        .get(key)
        .ok_or_else(|| format!("Weight not found: {key}"))?;
    let shape = mlxcel_core::array_shape(weight);
    if shape.len() != 1 || !dim_eq(shape[0], dim) {
        return Err(format!(
            "unexpected {key} shape {shape:?}: expected [{dim}]"
        ));
    }
    Ok(())
}

/// Validate one absorbed MLA plane (`embed_q` or `unembed_out`), a per-head
/// matrix `[num_heads, out_features, in_features]`.
///
/// [`MultiLinear`] forwards the plane into a matmul unmediated, so a wrong head,
/// output or input axis aborts inside MLX at the first forward pass rather than
/// returning a load error. The shipped `-mlx-*bit` layout carries these planes
/// pre-split, which puts them outside every other check in this module.
///
/// Used by: Bailing Hybrid, BailingMoeV3 (`validate_weights`).
pub(crate) fn validate_multi_linear(
    weights: &WeightMap,
    prefix: &str,
    num_heads: usize,
    out_features: usize,
    in_features: usize,
    group_size: i32,
    bits: i32,
) -> Result<(), String> {
    let name = format!("{prefix}.weight");
    let weight = weights
        .get(&name)
        .ok_or_else(|| format!("Weight not found: {name}"))?;
    let shape = mlxcel_core::array_shape(weight);
    if shape.len() != 3 || !dim_eq(shape[0], num_heads) || !dim_eq(shape[1], out_features) {
        return Err(format!(
            "unexpected {name} shape {shape:?}: expected [{num_heads}, {out_features}, \
             {in_features}] (per-head absorbed MLA plane)"
        ));
    }
    let quantized = weights.contains_key(&format!("{prefix}.scales"));
    if !quantized && !dim_eq(shape[2], in_features) {
        return Err(format!(
            "unexpected {name} shape {shape:?}: expected [{num_heads}, {out_features}, \
             {in_features}] (per-head absorbed MLA plane)"
        ));
    }
    // Reconciles the packed input width from the scales when the plane is
    // quantized, and is a no-op for a regular one.
    validate_quantized_packing(weights, prefix, in_features, group_size, bits)
}

/// Used by: Bailing Hybrid, BailingMoeV3 (`validate_weights`).
pub(crate) fn validate_mlp(
    weights: &WeightMap,
    prefix: &str,
    hidden: usize,
    intermediate: usize,
    group_size: i32,
    bits: i32,
) -> Result<(), String> {
    validate_projection(
        weights,
        &format!("{prefix}.gate_proj"),
        intermediate,
        hidden,
        group_size,
        bits,
    )?;
    validate_projection(
        weights,
        &format!("{prefix}.up_proj"),
        intermediate,
        hidden,
        group_size,
        bits,
    )?;
    validate_projection(
        weights,
        &format!("{prefix}.down_proj"),
        hidden,
        intermediate,
        group_size,
        bits,
    )
}

/// Reject a checkpoint whose tensor shapes disagree with `config.json` before
/// any of them reaches MLX.
pub fn validate_weights(weights: &WeightMap, args: &ModelArgs) -> Result<(), String> {
    let hidden = args.hidden_size;
    let group_size = args.group_size();
    let bits = args.bits();
    let head_dim = args.head_dim();

    validate_norm(weights, "model.norm.weight", hidden)?;
    validate_quantized_packing(weights, "model.word_embeddings", hidden, group_size, bits)?;
    if !args.tie_word_embeddings {
        validate_projection(
            weights,
            "lm_head",
            args.vocab_size,
            hidden,
            group_size,
            bits,
        )?;
    }

    for layer in 0..args.num_hidden_layers {
        let prefix = format!("model.layers.{layer}");
        let attention = format!("{prefix}.attention");
        if args.is_global_layer(layer) {
            if let Some(rank) = args.q_lora_rank {
                validate_projection(
                    weights,
                    &format!("{attention}.q_a_proj"),
                    rank,
                    hidden,
                    group_size,
                    bits,
                )?;
                validate_norm(weights, &format!("{attention}.q_a_layernorm.weight"), rank)?;
                validate_projection(
                    weights,
                    &format!("{attention}.q_b_proj"),
                    args.num_attention_heads * args.q_head_dim(),
                    rank,
                    group_size,
                    bits,
                )?;
            } else {
                validate_projection(
                    weights,
                    &format!("{attention}.q_proj"),
                    args.num_attention_heads * args.q_head_dim(),
                    hidden,
                    group_size,
                    bits,
                )?;
            }
            validate_projection(
                weights,
                &format!("{attention}.kv_a_proj_with_mqa"),
                args.kv_lora_rank + args.qk_rope_head_dim,
                hidden,
                group_size,
                bits,
            )?;
            validate_norm(
                weights,
                &format!("{attention}.kv_a_layernorm.weight"),
                args.kv_lora_rank,
            )?;
            validate_projection(
                weights,
                &format!("{attention}.dense"),
                hidden,
                args.num_attention_heads * args.v_head_dim,
                group_size,
                bits,
            )?;
            // The absorbed planes the MLA layers multiply against. A shipped
            // `-mlx-*bit` checkpoint carries them pre-split; `sanitize_weights`
            // produces them from `kv_b_proj` otherwise, and the registry's
            // direct `from_weights` path can still see the raw plane.
            let embed_q = format!("{attention}.embed_q");
            let unembed_out = format!("{attention}.unembed_out");
            if weights.contains_key(&format!("{embed_q}.weight"))
                || weights.contains_key(&format!("{unembed_out}.weight"))
            {
                // `embed_q` maps the `qk_nope_head_dim` query slice into the
                // latent, so it is `[H, kv_lora, nope]` (what `split_kv_b_proj`
                // and mlx-lm's `MultiLinear(nope, kv_lora, H)` produce), while
                // `unembed_out` maps the latent back out and is
                // `[H, v, kv_lora]`.
                validate_multi_linear(
                    weights,
                    &embed_q,
                    args.num_attention_heads,
                    args.kv_lora_rank,
                    args.qk_nope_head_dim,
                    group_size,
                    bits,
                )?;
                validate_multi_linear(
                    weights,
                    &unembed_out,
                    args.num_attention_heads,
                    args.v_head_dim,
                    args.kv_lora_rank,
                    group_size,
                    bits,
                )?;
            } else if let Some(kv_b_proj) = weights.get(&format!("{attention}.kv_b_proj.weight")) {
                // `split_kv_b_proj` reshapes with `-1`, so it cannot catch a
                // wrong latent width on its own; a quantized plane is checked
                // there by `infer_mla_quantization_params`.
                let shape = mlxcel_core::array_shape(kv_b_proj);
                let rows = args.num_attention_heads * (args.qk_nope_head_dim + args.v_head_dim);
                let quantized = weights.contains_key(&format!("{attention}.kv_b_proj.scales"));
                if shape.len() != 2
                    || !dim_eq(shape[0], rows)
                    || (!quantized && !dim_eq(shape[1], args.kv_lora_rank))
                {
                    return Err(format!(
                        "unexpected {attention}.kv_b_proj.weight shape {shape:?}: expected \
                         [{rows}, {}] before the `kv_b_proj` split",
                        args.kv_lora_rank
                    ));
                }
            }
        } else {
            validate_projection(
                weights,
                &format!("{attention}.query_key_value"),
                args.gla_qkv_out_features(),
                hidden,
                group_size,
                bits,
            )?;
            validate_projection(
                weights,
                &format!("{attention}.dense"),
                hidden,
                args.gla_output_width(),
                group_size,
                bits,
            )?;
            validate_projection(
                weights,
                &format!("{attention}.g_proj"),
                args.gla_output_width(),
                hidden,
                group_size,
                bits,
            )?;
            validate_norm(
                weights,
                &format!("{attention}.g_norm.weight"),
                args.gla_output_width(),
            )?;
            if args.use_qk_norm {
                validate_norm(
                    weights,
                    &format!("{attention}.query_layernorm.weight"),
                    head_dim,
                )?;
                validate_norm(
                    weights,
                    &format!("{attention}.key_layernorm.weight"),
                    head_dim,
                )?;
            }
        }
        validate_norm(weights, &format!("{prefix}.input_layernorm.weight"), hidden)?;
        validate_norm(
            weights,
            &format!("{prefix}.post_attention_layernorm.weight"),
            hidden,
        )?;

        let mlp = format!("{prefix}.mlp");
        if args.is_moe_layer(layer) {
            let router = router_prefix(weights, &mlp)?;
            validate_projection(weights, &router, args.num_experts, hidden, group_size, bits)?;
            if args.moe_router_enable_expert_bias {
                let key = format!("{mlp}.gate.expert_bias");
                if let Some(bias) = weights.get(&key) {
                    let shape = mlxcel_core::array_shape(bias);
                    if shape.len() != 1 || !dim_eq(shape[0], args.num_experts) {
                        return Err(format!(
                            "unexpected {key} shape {shape:?}: expected [{}]. The router adds it \
                             to the score row, so a different length either broadcasts silently \
                             and changes the selection on every token or aborts inside MLX on the \
                             first routed forward",
                            args.num_experts
                        ));
                    }
                }
            }
            if args.has_shared_expert() {
                validate_mlp(
                    weights,
                    &format!("{mlp}.shared_experts"),
                    hidden,
                    args.shared_expert_intermediate_size(),
                    group_size,
                    bits,
                )?;
            }
        } else {
            validate_mlp(
                weights,
                &mlp,
                hidden,
                args.intermediate_size,
                group_size,
                bits,
            )?;
        }
    }
    Ok(())
}

fn rms_norm_from_weights(weights: &WeightMap, key: &str, eps: f32) -> Result<RMSNorm, String> {
    let weight = weights
        .get(key)
        .ok_or_else(|| format!("Weight not found: {key}"))?;
    Ok(RMSNorm::new(mlxcel_core::copy(weight), eps))
}

// Attention layers.

/// Absorbed MLA, upstream's `MultiLatentAttention`.
///
/// DeepSeek-V3's latent attention with two differences: the output projection is
/// `dense` (bias gated by `use_qkv_bias`) rather than `o_proj`, and the cache is
/// a plain [`KVCache`] holding `(kv_latent [B, 1, L, kv_lora_rank], k_pe [B, 1,
/// L, rope])`. The absorbed math and the prefill/decode split are
/// [`crate::models::deepseek_v3::DeepSeekV3Attention`]'s.
///
/// Used by: [`DecoderLayer`] on every [`ModelArgs::is_global_layer`] layer.
struct MultiLatentAttention {
    q_proj: Option<UnifiedLinear>,
    q_a_proj: Option<UnifiedLinear>,
    q_a_layernorm: Option<RMSNorm>,
    q_b_proj: Option<UnifiedLinear>,
    kv_a_proj_with_mqa: UnifiedLinear,
    kv_a_layernorm: RMSNorm,
    embed_q: MultiLinear,
    unembed_out: MultiLinear,
    dense: UnifiedLinear,
    num_heads: i32,
    q_head_dim: i32,
    qk_rope_head_dim: i32,
    qk_nope_head_dim: i32,
    v_head_dim: i32,
    kv_lora_rank: i32,
    scale: f32,
    rope_traditional: bool,
    rope: MlaRope,
}

impl MultiLatentAttention {
    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let q = if let Some(q_proj) = self.q_proj.as_ref() {
            q_proj.forward(x)
        } else {
            let q_a = self
                .q_a_proj
                .as_ref()
                .expect("one query projection form is built")
                .forward(x);
            let q_a = self
                .q_a_layernorm
                .as_ref()
                .expect("one query projection form is built")
                .forward(&q_a);
            self.q_b_proj
                .as_ref()
                .expect("one query projection form is built")
                .forward(&q_a)
        };
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.q_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let q_nope = slice_axis(&q, -1, 0, self.qk_nope_head_dim);
        let q_pe = slice_axis(&q, -1, self.qk_nope_head_dim, -1);

        let compressed = self.kv_a_proj_with_mqa.forward(x);
        let latent = slice_axis(&compressed, -1, 0, self.kv_lora_rank);
        let k_pe = slice_axis(&compressed, -1, self.kv_lora_rank, -1);
        let k_pe = mlxcel_core::reshape(&k_pe, &[b, l, 1, self.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);
        let kv_latent = self.kv_a_layernorm.forward(&latent);

        let offset = cache.offset;
        let q_pe = self.rope.apply(&q_pe, self.rope_traditional, offset);
        let k_pe = self.rope.apply(&k_pe, self.rope_traditional, offset);

        let kv_latent = mlxcel_core::expand_dims(&kv_latent, 1);
        let (kv_latent, k_pe) = cache.update_and_fetch(kv_latent, k_pe);

        // A single query is absorbed: the query moves into latent space and the
        // latent is both K and V. A multi-token step materializes the per-head K
        // and V once, which is cheaper than absorbing every query row.
        let output = if l == 1 {
            let q_latent = self.embed_q.forward(&q_nope);
            let folded = mlxcel_core::mla::rope_folded_attention(
                &q_latent,
                &q_pe,
                &kv_latent,
                &k_pe,
                &kv_latent,
                self.scale,
                folded_mask(mask),
            );
            self.unembed_out.forward(&folded)
        } else {
            let k = self.embed_q.forward_no_transpose(&kv_latent);
            let v = self.unembed_out.forward(&kv_latent);
            mlxcel_core::mla::rope_folded_attention(
                &q_nope,
                &q_pe,
                &k,
                &k_pe,
                &v,
                self.scale,
                folded_mask(mask),
            )
        };

        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let width = self.num_heads * self.v_head_dim;
        let output = mlxcel_core::reshape(&output, &[b, l, width]);
        self.dense.forward(&output)
    }

    fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        rope: MlaRope,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let (q_proj, q_a_proj, q_a_layernorm, q_b_proj) = match args.q_lora_rank {
            None => (
                Some(UnifiedLinear::from_weights(
                    weights,
                    &format!("{prefix}.q_proj"),
                    group_size,
                    bits,
                )?),
                None,
                None,
                None,
            ),
            Some(rank) => (
                None,
                Some(UnifiedLinear::from_weights(
                    weights,
                    &format!("{prefix}.q_a_proj"),
                    group_size,
                    bits,
                )?),
                Some(rms_norm_from_weights(
                    weights,
                    &format!("{prefix}.q_a_layernorm.weight"),
                    args.rms_norm_eps,
                )?),
                {
                    let _ = rank;
                    Some(UnifiedLinear::from_weights(
                        weights,
                        &format!("{prefix}.q_b_proj"),
                        group_size,
                        bits,
                    )?)
                },
            ),
        };

        // The mlx-community conversion ships the pre-split `embed_q` /
        // `unembed_out` planes; a raw checkpoint (or the registry's direct
        // `from_weights` path) still carries `kv_b_proj`, which is split here
        // rather than silently skipped.
        let (embed_q, unembed_out) = if weights.contains_key(&format!("{prefix}.embed_q.weight")) {
            (
                MultiLinear::from_weights(weights, &format!("{prefix}.embed_q"), group_size, bits)?,
                MultiLinear::from_weights(
                    weights,
                    &format!("{prefix}.unembed_out"),
                    group_size,
                    bits,
                )?,
            )
        } else {
            let (wq, wv) = split_kv_b_proj(weights, prefix, args)?.ok_or_else(|| {
                format!(
                    "{prefix}: neither embed_q.weight nor kv_b_proj.weight is present; an MLA \
                         layer needs the split absorbed-multiplication pair"
                )
            })?;
            (
                MultiLinear::Regular(RegularMultiLinear { weight: wq }),
                MultiLinear::Regular(RegularMultiLinear { weight: wv }),
            )
        };

        let kv_a_proj_with_mqa = UnifiedLinear::from_weights(
            weights,
            &format!("{prefix}.kv_a_proj_with_mqa"),
            group_size,
            bits,
        )?;
        let kv_a_layernorm = rms_norm_from_weights(
            weights,
            &format!("{prefix}.kv_a_layernorm.weight"),
            args.rms_norm_eps,
        )?;
        let dense =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.dense"), group_size, bits)?;

        Ok(Self {
            q_proj,
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            embed_q,
            unembed_out,
            dense,
            num_heads: args.num_attention_heads as i32,
            q_head_dim: args.q_head_dim() as i32,
            qk_rope_head_dim: args.qk_rope_head_dim as i32,
            qk_nope_head_dim: args.qk_nope_head_dim as i32,
            v_head_dim: args.v_head_dim as i32,
            kv_lora_rank: args.kv_lora_rank as i32,
            scale: args.attention_scale(),
            rope_traditional: args.rope_interleave,
            rope,
        })
    }
}

/// The additive mask to hand the folded attention, or MLX's causal mode.
///
/// A caller mask is a `[L, offset + L]` additive 0/-inf array; without one the
/// layer is responsible for causality, which `FoldedMask::Causal` applies
/// bottom-right aligned over the live keys.
fn folded_mask(mask: Option<&MlxArray>) -> mlxcel_core::mla::FoldedMask<'_> {
    match mask {
        Some(mask) => mlxcel_core::mla::FoldedMask::Array(mask),
        None => mlxcel_core::mla::FoldedMask::Causal,
    }
}

/// Gated linear attention, upstream's `LinearAttention` for `bailing_hybrid`.
///
/// Same fused `query_key_value`, optional per-head QK norm, GLA recurrence,
/// [`GroupRMSNorm`] and sigmoid gate as `bailing_moe_linear`, with three
/// differences that only show up in the numbers:
///
/// - the decay is [`layer_decay_unshifted`], not `layer_decay`;
/// - the recurrent state and `exp(g)` are float32, so the carry keeps float32
///   even on a bf16 checkpoint (upstream `recurrent_gla`'s `h` is
///   `mx.float32`);
/// - RoPE uses `traditional = false` (upstream's `initialize_rope(...,
///   traditional=False)`), unlike the MLA layers.
///
/// Used by: [`DecoderLayer`] on every non-global layer.
struct HybridLinearAttention {
    query_key_value: UnifiedLinear,
    dense: UnifiedLinear,
    g_proj: UnifiedLinear,
    g_norm: GroupRMSNorm,
    query_layernorm: Option<RMSNorm>,
    key_layernorm: Option<RMSNorm>,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
    rope: MlaRope,
    /// `g`, the constant per-head decay exponent, `[num_heads]` in float32.
    decay: UniquePtr<MlxArray>,
    /// `exp(g)` reshaped to `[1, H, 1, 1]` in float32, cached for the decode
    /// step.
    exp_decay: UniquePtr<MlxArray>,
    chunked_prefill: bool,
}

impl HybridLinearAttention {
    /// `offset` is the sequence position of the first token in `x`, read from
    /// the first MLA layer's KV cache. The recurrence has no position of its
    /// own.
    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut LinearAttentionCache,
        offset: i32,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];
        let width = self.num_heads * self.head_dim;

        let qkv = self.query_key_value.forward(x);
        let q = mlxcel_core::slice_last_dim(&qkv, 0, width);
        let k = mlxcel_core::slice_last_dim(&qkv, width, 2 * width);
        let v = mlxcel_core::slice_last_dim(&qkv, 2 * width, 3 * width);

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_heads, self.head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let q = match &self.query_layernorm {
            Some(norm) => norm.forward(&q),
            None => q,
        };
        let k = match &self.key_layernorm {
            Some(norm) => norm.forward(&k),
            None => k,
        };

        let q = self.rope.apply(&q, false, offset);
        let k = self.rope.apply(&k, false, offset);

        // Upstream starts from a float32 zero state, so the first step's
        // `h * exp(g) + k^T v` promotes to float32 rather than settling in the
        // activation dtype. Built only when the cache holds none: after the
        // first token the carried state is the one to use, and constructing an
        // unused zero tensor here would add a node per layer on every decode
        // step.
        let initial;
        let state = match cache.state.as_deref() {
            Some(state) => state,
            None => {
                initial = mlxcel_core::zeros(
                    &[b, self.num_heads, self.head_dim, self.head_dim],
                    mlxcel_core::dtype::FLOAT32,
                );
                &initial
            }
        };
        let (out, new_state) = if l > 1 && self.chunked_prefill {
            gla_chunked(&q, &k, &v, &self.decay, self.scale, Some(state), GLA_CHUNK)
        } else {
            gla_sequential(&q, &k, &v, &self.exp_decay, self.scale, Some(state))
        };
        mlxcel_core::utils::schedule_prefill_state(&new_state, l);
        cache.state = Some(new_state);
        cache.offset += l;

        let out = mlxcel_core::astype(&out, mlxcel_core::array_dtype(&q));
        let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]);
        let out = mlxcel_core::reshape(&out, &[b, l, width]);
        let gate = mlxcel_core::sigmoid(&self.g_proj.forward(x));
        let gated = mlxcel_core::multiply(&self.g_norm.forward(&out), &gate);
        self.dense.forward(&gated)
    }

    fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        layer_idx: usize,
        rope: MlaRope,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();
        let head_dim = args.head_dim() as i32;

        let query_key_value = UnifiedLinear::from_weights(
            weights,
            &format!("{prefix}.query_key_value"),
            group_size,
            bits,
        )?;
        let dense =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.dense"), group_size, bits)?;
        let g_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.g_proj"), group_size, bits)?;

        let g_norm_weight = weights
            .get(&format!("{prefix}.g_norm.weight"))
            .ok_or_else(|| format!("Weight not found: {prefix}.g_norm.weight"))?;
        let g_norm = GroupRMSNorm::new(
            mlxcel_core::copy(g_norm_weight),
            args.group_norm_size as i32,
            args.rms_norm_eps,
        )?;

        let (query_layernorm, key_layernorm) = if args.use_qk_norm {
            (
                Some(rms_norm_from_weights(
                    weights,
                    &format!("{prefix}.query_layernorm.weight"),
                    args.rms_norm_eps,
                )?),
                Some(rms_norm_from_weights(
                    weights,
                    &format!("{prefix}.key_layernorm.weight"),
                    args.rms_norm_eps,
                )?),
            )
        } else {
            (None, None)
        };

        let decay_host =
            layer_decay_unshifted(args.num_attention_heads, layer_idx, args.num_hidden_layers);
        let decay = mlxcel_core::from_slice_f32(&decay_host, &[args.num_attention_heads as i32]);
        let exp_decay = mlxcel_core::exp(&mlxcel_core::reshape(
            &decay,
            &[1, args.num_attention_heads as i32, 1, 1],
        ));

        Ok(Self {
            query_key_value,
            dense,
            g_proj,
            g_norm,
            query_layernorm,
            key_layernorm,
            num_heads: args.num_attention_heads as i32,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rope,
            decay,
            exp_decay,
            chunked_prefill: chunked_prefill_enabled(),
        })
    }
}

/// Whether a multi-token GLA prefill takes the chunked closed form.
///
/// Default on, like `bailing_moe_linear`'s chunked prefill (issue #1040): the
/// intra-chunk sum lands in a matmul accumulator instead of a recurrent state
/// updated once per token. Set `MLXCEL_BAILING_HYBRID_CHUNKED_PREFILL=0` for the
/// per-token recurrence, which is the form closest to upstream's arithmetic on
/// a short prompt.
fn chunked_prefill_enabled() -> bool {
    chunked_prefill_enabled_from(
        std::env::var("MLXCEL_BAILING_HYBRID_CHUNKED_PREFILL")
            .ok()
            .as_deref(),
    )
}

fn chunked_prefill_enabled_from(value: Option<&str>) -> bool {
    match value {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

/// Either attention flavour, per layer.
enum AttentionKind {
    Global(Box<MultiLatentAttention>),
    Linear(Box<HybridLinearAttention>),
}

// Feed-forward.

enum FeedForward {
    Dense(BailingMoeMLP),
    Sparse(Box<BailingMoeSparseBlock>),
}

impl FeedForward {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::Sparse(block) => block.forward(x),
        }
    }
}

fn load_mlp(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<BailingMoeMLP, String> {
    let group_size = args.group_size();
    let bits = args.bits();
    Ok(BailingMoeMLP {
        gate_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{prefix}.gate_proj"),
            group_size,
            bits,
        )?,
        up_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{prefix}.up_proj"),
            group_size,
            bits,
        )?,
        down_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{prefix}.down_proj"),
            group_size,
            bits,
        )?,
    })
}

fn load_gate(
    weights: &WeightMap,
    args: &ModelArgs,
    mlp_prefix: &str,
) -> Result<BailingMoeGate, String> {
    let prefix = router_prefix(weights, mlp_prefix)?;
    let gate_proj = UnifiedLinear::from_weights(weights, &prefix, args.group_size(), args.bits())?;

    let expert_bias = if args.moe_router_enable_expert_bias {
        let key = format!("{mlp_prefix}.gate.expert_bias");
        Some(match weights.get(&key) {
            Some(bias) => mlxcel_core::astype(bias, mlxcel_core::dtype::FLOAT32),
            None => {
                mlxcel_core::full_f32(&[args.num_experts as i32], 0.0, mlxcel_core::dtype::FLOAT32)
            }
        })
    } else {
        None
    };

    Ok(BailingMoeGate {
        gate_proj,
        expert_bias,
        top_k: args.num_experts_per_tok as i32,
        n_group: args.n_group as i32,
        topk_group: i32::try_from(args.topk_group).unwrap_or(i32::MAX),
        routed_scaling_factor: args.routed_scaling_factor,
        norm_topk_prob: args.norm_topk_prob,
        normalize_top1: false,
        score_function: args.score_function(),
        // The one routing difference from the other Bailing families: a kept
        // score can be negative here because `expert_bias` is added before
        // selection. A zero fill would rank dropped experts above it.
        group_mask_fill: GroupMaskFill::NegInf,
    })
}

fn load_sparse_block(
    weights: &WeightMap,
    args: &ModelArgs,
    prefix: &str,
) -> Result<BailingMoeSparseBlock, String> {
    Ok(BailingMoeSparseBlock {
        gate: load_gate(weights, args, prefix)?,
        switch_mlp: SwitchGLU::from_weights(
            weights,
            &format!("{prefix}.switch_mlp"),
            args.group_size(),
            args.bits(),
        )?,
        shared_experts: if args.has_shared_expert() {
            Some(load_mlp(
                weights,
                args,
                &format!("{prefix}.shared_experts"),
            )?)
        } else {
            None
        },
    })
}

// Decoder layer and model.

struct DecoderLayer {
    attention: AttentionKind,
    mlp: FeedForward,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
}

impl DecoderLayer {
    fn is_global(&self) -> bool {
        matches!(self.attention, AttentionKind::Global(_))
    }

    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut BailingLinearCache,
        mask: Option<&MlxArray>,
        offset: i32,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn_out = match (&self.attention, cache) {
            (AttentionKind::Global(attn), BailingLinearCache::Attention(kv)) => {
                attn.forward(&normed, kv, mask)
            }
            (AttentionKind::Linear(attn), BailingLinearCache::Linear(state)) => {
                attn.forward(&normed, state, offset)
            }
            // Unreachable: the cache vector is built from the same predicate
            // that chose the attention, and a restore rebuilds it the same way.
            // The zero fallback would turn the layer into `h = x`, which stays
            // finite and decodes fluent text, so it is a debug assertion rather
            // than a silent answer.
            (attention, cache) => {
                debug_assert!(
                    false,
                    "cache flavour does not match the layer: attention is {}, cache is {}",
                    if matches!(attention, AttentionKind::Global(_)) {
                        "global"
                    } else {
                        "linear"
                    },
                    if matches!(cache, BailingLinearCache::Attention(_)) {
                        "attention"
                    } else {
                        "linear"
                    },
                );
                mlxcel_core::zeros_like(&normed)
            }
        };
        let h = mlxcel_core::add(x, &attn_out);
        let normed = self.post_attention_layernorm.forward(&h);
        let mlp_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &mlp_out)
    }

    fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
        mla_rope: &MlaRope,
        gla_rope: &MlaRope,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}");
        let attention_prefix = format!("{prefix}.attention");
        let attention = if args.is_global_layer(layer_idx) {
            AttentionKind::Global(Box::new(MultiLatentAttention::from_weights(
                weights,
                args,
                &attention_prefix,
                mla_rope.duplicate(),
            )?))
        } else {
            AttentionKind::Linear(Box::new(HybridLinearAttention::from_weights(
                weights,
                args,
                &attention_prefix,
                layer_idx,
                gla_rope.duplicate(),
            )?))
        };

        let mlp = if args.is_moe_layer(layer_idx) {
            FeedForward::Sparse(Box::new(load_sparse_block(
                weights,
                args,
                &format!("{prefix}.mlp"),
            )?))
        } else {
            FeedForward::Dense(load_mlp(weights, args, &format!("{prefix}.mlp"))?)
        };

        Ok(Self {
            attention,
            mlp,
            input_layernorm: rms_norm_from_weights(
                weights,
                &format!("{prefix}.input_layernorm.weight"),
                args.rms_norm_eps,
            )?,
            post_attention_layernorm: rms_norm_from_weights(
                weights,
                &format!("{prefix}.post_attention_layernorm.weight"),
                args.rms_norm_eps,
            )?,
        })
    }
}

/// Ling-2.6-flash / `bailing_hybrid`.
pub struct BailingHybridModel {
    /// Token table. Bailing names it `word_embeddings`, not `embed_tokens`.
    pub word_embeddings: UnifiedEmbedding,
    layers: Vec<DecoderLayer>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    /// Index of the first MLA layer, whose KV cache carries the sequence offset
    /// every GLA layer's RoPE reads.
    global_layer_index: Option<usize>,
    eos_token_ids: Vec<i32>,
    /// MLA layers hold a KV cache and GLA layers a recurrent state, which does
    /// not fit the trait's homogeneous `&mut [KVCache]`. The model owns the
    /// heterogeneous per-sequence state here.
    sequence_state: ModelOwnedSequenceState<BailingLinearCache>,
    kv_cache_layer_modes: KvCacheLayerModes,
}

impl BailingHybridModel {
    fn global_attention(&self) -> Option<PrefillAttention> {
        let layer = self.layers.get(self.global_layer_index?)?;
        match &layer.attention {
            AttentionKind::Global(attn) => Some(
                PrefillAttention::new(
                    attn.num_heads as usize,
                    1,
                    (attn.qk_nope_head_dim + attn.qk_rope_head_dim) as usize,
                )
                .with_value_dim(attn.kv_lora_rank as usize),
            ),
            AttentionKind::Linear(_) => None,
        }
    }

    fn forward_positions(
        &self,
        input_ids: &MlxArray,
        caches: &mut [BailingLinearCache],
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        // Upstream reads one offset from the first MLA layer's cache before any
        // layer runs and hands it to every GLA layer. The recurrence has no
        // position of its own, so this is the only source.
        let offset = self
            .global_layer_index
            .and_then(|idx| caches.get(idx))
            .map(BailingLinearCache::offset)
            .or_else(|| caches.first().map(BailingLinearCache::offset))
            .unwrap_or(0);

        let mut h = self.word_embeddings.forward(input_ids);
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward(&h, cache, mask, offset);
        }
        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.word_embeddings.as_linear(&h),
        }
    }

    fn forward_for_sequence(
        &self,
        input: &MlxArray,
        seq_id: Option<SequenceId>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let seq_len = mlxcel_core::array_shape(input)[1];
        if seq_id.is_none() && seq_len > 1 {
            self.sequence_state
                .replace_internal(self.make_internal_caches());
        }
        self.sequence_state.with_or_create_sequence_state(
            seq_id,
            || self.make_internal_caches(),
            |caches| {
                let mask = self.global_attention().and_then(|attention| {
                    let offset = self
                        .global_layer_index
                        .and_then(|idx| caches.get(idx))
                        .map(BailingLinearCache::offset)
                        .unwrap_or(0);
                    let batch = mlxcel_core::array_shape(input)[0];
                    let dtype = mlxcel_core::array_dtype(&self.norm.weight);
                    prefill_causal_mask(seq_len, offset, batch, attention, dtype)
                });
                self.forward_positions(input, caches, mask.as_deref(), row)
            },
        )
    }

    fn make_internal_caches(&self) -> Vec<BailingLinearCache> {
        self.layers
            .iter()
            .enumerate()
            .map(|(layer_idx, layer)| {
                if layer.is_global() {
                    BailingLinearCache::Attention(KVCache::new_with_mode(
                        self.kv_cache_layer_modes.mode_for_layer(layer_idx),
                    ))
                } else {
                    BailingLinearCache::Linear(LinearAttentionCache::new())
                }
            })
            .collect()
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        args.validate()?;

        let weights = crate::models::load_text_weights(model_dir, None)?;
        let weights = sanitize_weights(weights, &args)?;
        let model = Self::from_weights(&weights, &args)?;
        Ok((model, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        // `config.json` is untrusted, and this is also reached from the
        // registration table, so revalidate rather than trusting `load`.
        args.validate()?;
        validate_weights(weights, args)?;

        let group_size = args.group_size();
        let bits = args.bits();

        let word_embeddings =
            UnifiedEmbedding::from_weights(weights, "model.word_embeddings", group_size, bits)?;
        validate_embedding_table(
            &word_embeddings,
            "model.word_embeddings",
            args.vocab_size,
            "vocab_size",
            args.hidden_size,
            "hidden_size",
        )?;

        // One RoPE table per attention flavour, resolved once and duplicated
        // into every layer that needs it.
        let mla_rope = MlaRope::from_block(
            args.rope_scaling.as_ref(),
            args.qk_rope_head_dim,
            args.rope_theta,
            None,
            "bailing_hybrid",
        );
        let gla_rope = MlaRope::from_block(
            args.rope_scaling.as_ref(),
            args.gla_rope_dims() as usize,
            args.rope_theta,
            None,
            "bailing_hybrid",
        );

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            layers.push(DecoderLayer::from_weights(
                weights, args, i, &mla_rope, &gla_rope,
            )?);
        }

        let norm = rms_norm_from_weights(weights, "model.norm.weight", args.rms_norm_eps)?;
        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        };

        let model = Self {
            word_embeddings,
            layers,
            norm,
            lm_head,
            global_layer_index: args.global_layer_index(),
            eos_token_ids: args.eos_token_ids(),
            sequence_state: ModelOwnedSequenceState::new(Vec::new()),
            kv_cache_layer_modes: KvCacheLayerModes::new(),
        };
        let caches = model.make_internal_caches();
        model.sequence_state.replace_internal(caches);
        Ok(model)
    }

    fn validate_batch_cache_layout(&self, rows: &[Vec<BailingLinearCache>]) {
        for (row_idx, row) in rows.iter().enumerate() {
            assert_eq!(
                row.len(),
                self.layers.len(),
                "BailingHybrid batched decode cache count mismatch for row {row_idx}"
            );
            for (layer_idx, (cache, layer)) in row.iter().zip(&self.layers).enumerate() {
                assert!(
                    matches!(
                        (cache, layer.is_global()),
                        (BailingLinearCache::Attention(_), true)
                            | (BailingLinearCache::Linear(_), false)
                    ),
                    "BailingHybrid batched decode cache kind mismatch for row {row_idx}, layer \
                     {layer_idx}"
                );
            }
        }
    }

    /// Per-row batched decode over the model-owned per-sequence state.
    ///
    /// Rows stay isolated because each one runs against its own sequence id's
    /// cache vector. The MLA and GLA layers are not fused across rows; this is
    /// the per-row fallback, not a shared-weight batched kernel.
    fn forward_rows_with_states(
        &self,
        input_ids: &MlxArray,
        rows: &mut [Vec<BailingLinearCache>],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let outputs: Vec<_> = rows
            .iter_mut()
            .enumerate()
            .map(|(row, state)| {
                let input =
                    mlxcel_core::slice(input_ids, &[row as i32, 0], &[row as i32 + 1, shape[1]]);
                self.forward_positions(&input, state, mask, None)
            })
            .collect();
        mlxcel_core::concatenate_many(
            &outputs.iter().map(|output| &**output).collect::<Vec<_>>(),
            0,
        )
    }
}

// LanguageModel trait implementation.

impl LanguageModel for BailingHybridModel {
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
        self.forward_for_sequence(input_ids, seq_id, None)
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
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        assert_eq!(shape.len(), 2, "BailingHybrid batched input must be rank 2");
        assert_eq!(
            shape[0] as usize,
            batch_caches.len(),
            "BailingHybrid input/cache row mismatch"
        );
        if let Some(ids) = seq_ids {
            assert_eq!(
                ids.len(),
                batch_caches.len(),
                "BailingHybrid requires one sequence id per batch row"
            );
        }
        route_batched_decode_with_ids(self, input_ids, seq_ids, batch_caches, |_| {
            let ids =
                seq_ids.expect("BailingHybrid model-owned batched decode requires sequence ids");
            self.sequence_state
                .validate_sequence_states(ids)
                .unwrap_or_else(|err| panic!("BailingHybrid batched decode: {err}"));
            self.sequence_state
                .with_batched_sequence_states(ids, |rows| {
                    self.validate_batch_cache_layout(rows);
                    self.forward_rows_with_states(input_ids, rows, mask)
                })
                .unwrap_or_else(|err| panic!("BailingHybrid batched decode: {err}"))
        })
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        _input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Text-only family: there is no image-embedding prefill path.
        self.forward_for_sequence(input_ids, seq_id, None)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        _input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        Some(self.forward_for_sequence(input_ids, seq_id, Some(last_pos)))
    }

    fn reset_runtime_state(&self) {
        self.sequence_state
            .replace_internal(self.make_internal_caches());
    }

    fn sequence_state_layout(&self) -> SequenceStateLayout {
        SequenceStateLayout::model_owned(self.layers.len())
    }

    fn sync_sequence_storage(
        &self,
        seq_id: SequenceId,
        cache_pool: &mut CachePool,
    ) -> Result<(), String> {
        self.sequence_state
            .with_existing_sequence_state(seq_id, |caches| {
                let lengths: Vec<_> = caches
                    .iter()
                    .map(|cache| match cache {
                        BailingLinearCache::Attention(kv) => kv.live_len().max(0) as usize,
                        BailingLinearCache::Linear(_) => 0,
                    })
                    .collect();
                cache_pool.sync_paged_state_with_lengths(seq_id, &lengths)
            })?
    }

    fn prepare_sequence_state(&self, seq_id: SequenceId) {
        self.sequence_state
            .prepare_sequence_state(seq_id, self.make_internal_caches());
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        self.sequence_state
            .replace_internal(self.make_internal_caches());
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// GLA layers hold no KV (issue #2790).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        self.kv_cache_layer_modes
            .storage_modes(|layer_idx| match self.layers.get(layer_idx) {
                Some(layer) if layer.is_global() => mlxcel_core::cache::LayerStateKind::Full,
                _ => mlxcel_core::cache::LayerStateKind::None,
            })
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        self.sequence_state.release_sequence_state(seq_id);
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn snapshot_sequence_state(
        &self,
        seq_id: SequenceId,
        token_len: usize,
    ) -> Option<mlxcel_core::generate::ModelStateSnapshot> {
        self.sequence_state
            .with_sequence_state_ref(seq_id, |state| {
                let mut snapshot =
                    mlxcel_core::generate::ModelStateSnapshot::new("bailing_hybrid", token_len);
                for (idx, cache) in state.iter().enumerate() {
                    if let Err(err) = cache.snapshot_into(&mut snapshot, &format!("layer{idx}")) {
                        tracing::warn!("Bailing hybrid prompt-cache snapshot skipped: {err}");
                        return None;
                    }
                }
                Some(snapshot)
            })
            .flatten()
    }

    fn restore_sequence_state(
        &self,
        seq_id: SequenceId,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
    ) -> Result<(), String> {
        if snapshot.family() != "bailing_hybrid" {
            return Err(format!(
                "cannot restore {} snapshot into bailing_hybrid",
                snapshot.family()
            ));
        }
        let mut state = self.make_internal_caches();
        for (idx, cache) in state.iter_mut().enumerate() {
            cache.restore_from(snapshot, &format!("layer{idx}"))?;
        }
        self.sequence_state.replace_sequence_state(seq_id, state);
        Ok(())
    }

    fn make_caches(&self) -> Vec<KVCache> {
        // Compatibility only: the real state lives in `sequence_state`.
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    /// Prefill through the cache-less entry point runs in one pass for this
    /// family: a no-id multi-token forward resets the model-owned state, so a
    /// caller that split one prompt across forwards would discard earlier
    /// chunks. Opting out keeps every prefill-plan caller on one graph.
    fn supports_chunked_prefill(&self) -> bool {
        false
    }

    /// Opt out of tile-aligned padded prefill (issue #1755): the GLA layers
    /// absorb every pad token into a recurrent state that has no trailing slots
    /// to trim.
    fn supports_padded_prefill(&self) -> bool {
        false
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}

#[cfg(test)]
#[path = "bailing_hybrid_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "bailing_hybrid_mla_parity_tests.rs"]
mod mla_parity_tests;
