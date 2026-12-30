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

//! DeepSeek-V4 (`deepseek_v4`, DeepSeek-V4-Flash).
//!
//! Ported from the in-tree reference
//! `references/mlx-vlm/mlx_vlm/models/deepseek_v4/`. V4 is a genuinely new
//! architecture, NOT a V3 variant: an earlier attempt (PR #592) modelled it
//! as a thin wrapper over `DeepSeekV3Model` and could not load or run a real
//! V4 checkpoint. Five features distinguish it, and every one is load-bearing:
//!
//! * **HyperConnections replace plain residuals** ([`hyper`]): the state
//!   carried between blocks is rank-4 `[B, L, hc_mult, D]`, collapsed per
//!   sublayer through Sinkhorn-normalised learned gates and re-expanded.
//! * **Pooled-KV `Compressor`, not V3-style MLA** ([`compress`]): per layer,
//!   `compress_ratios[layer]` selects local (0), compressed (128), or
//!   sparse-compressed (4) attention over a single shared 512-wide KV head
//!   in a 128-token sliding window plus softmax-pooled global rows.
//! * **HiSA hierarchical sparse selection** ([`indexer`]): a per-layer
//!   `Indexer` with its own compressor scores pooled rows and returns the
//!   top-`index_topk` for a split-softmax sparse attention.
//! * **Hash-routed MoE with `sqrtsoftplus` gating** ([`moe`]): the first
//!   `num_hash_layers` layers route by a `tid2eid` token-id lookup, which is
//!   why `input_ids` threads through every block; every layer is MoE and
//!   both expert paths clamp their SwiGLU at `swiglu_limit`.
//! * **Grouped `MultiLinear` output projection**: `wo_a` is an
//!   `o_groups`-way grouped low-rank projection followed by `wo_b`.
//!
//! Heterogeneous per-layer state (rotating local KV plus one or two pooling
//! caches) is scheduler-owned via [`LayerState::Composite`] (issue #3329,
//! ADR 0010); the wrapper retains only a single id-less fallback slot for
//! bare `forward` callers (CLI / benchmarks).
//!
//! Untrusted config: [`ModelArgs::validate`] rejects every scalar that could
//! size an allocation, divide, or violate an MLX C++ precondition (an MLX
//! exception crossing the cxx bridge is an uncatchable `std::terminate`),
//! and `validate_weight_coverage` in [`sanitize`] rejects any checkpoint
//! whose tensor set does not exactly match what the config describes, so a
//! misnamed tensor fails the load instead of silently zero-initialising.
//!
//! Out of scope, deliberately: the reference's fused HC Metal kernel (the
//! ops path is the correctness baseline), MTP drafting
//! (`num_nextn_predict_layers`; `mtp.*` tensors are dropped), tensor/pipeline
//! sharding, and VLM wrapping.

#[path = "deepseek_v4_rope.rs"]
pub(crate) mod rope;

#[path = "deepseek_v4_hyper.rs"]
pub(crate) mod hyper;

#[path = "deepseek_v4_compress.rs"]
mod compress;

#[path = "deepseek_v4_indexer.rs"]
mod indexer;

#[path = "deepseek_v4_moe.rs"]
pub(crate) mod moe;

#[path = "deepseek_v4_attention.rs"]
mod attention;

#[path = "deepseek_v4_sanitize.rs"]
pub(crate) mod sanitize;

#[path = "deepseek_v4_export.rs"]
mod export;

#[path = "deepseek_v4_layer_state.rs"]
mod layer_state;

#[path = "deepseek_v4_canvas.rs"]
pub(crate) mod canvas;

#[cfg(test)]
#[path = "deepseek_v4_tests.rs"]
pub(crate) mod deepseek_v4_tests;

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

use mlxcel_core::cache::{LayerState, LayerStateForward, LayerStateKind, SequenceId};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::{KVCache, RMSNorm, RotatingKVCache, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{
    SlidingPrefillKeys, create_sliding_window_prefill_mask, prefill_sliding_window_mask,
};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;

use crate::models::bailing_moe::TokenIdField;
use crate::models::rope_utils::printable_label;

use attention::V4Attention;
pub(crate) use attention::{sparse_pooled_attention, window_bands};
use compress::PoolingCache;
use hyper::{HyperConnection, HyperHead, hc_expand};
use layer_state::LentV4Caches;
use moe::DeepseekV4MoE;

/// The compress ratio that switches the compressor into overlap mode and the
/// layer into sparse-compressed attention.
pub(crate) const OVERLAP_COMPRESS_RATIO: i32 = 4;

// Configuration.

#[derive(Debug, Clone, Deserialize)]
pub struct RopeScalingV4 {
    #[serde(alias = "type", alias = "rope_type")]
    pub scaling_type: Option<String>,
    pub factor: Option<f32>,
    pub original_max_position_embeddings: Option<u64>,
    pub beta_fast: Option<f32>,
    pub beta_slow: Option<f32>,
}

/// The `quantization` / `quantization_config` block: one top-level triple
/// plus per-module-path overrides (the real DeepSeek-V4-Flash-4bit ships its
/// routed experts as mxfp4 at group size 32 under an affine/64 top level).
#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationV4 {
    pub group_size: i32,
    pub bits: i32,
    #[serde(default)]
    pub mode: Option<String>,
    /// Remaining keys: `module.path -> {group_size, bits, mode}`. Kept as raw
    /// values so a stray non-object key (e.g. `quant_method`) cannot fail the
    /// parse; only object entries are treated as overrides.
    #[serde(flatten)]
    pub overrides: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuantOverride {
    pub group_size: i32,
    pub bits: i32,
    #[serde(default)]
    pub mode: Option<String>,
}

impl QuantOverride {
    /// `(group_size, bits, mode)`; an entry without a mode is affine.
    pub(crate) fn params(&self) -> (i32, i32, &str) {
        let mode = self.mode.as_deref().unwrap_or("affine");
        (self.group_size, self.bits, mode)
    }
}

impl QuantizationV4 {
    /// The parameters declared for the module `path`, whose entry mlx-vlm
    /// writes under [`sanitize::MLX_VLM_PREFIX`]. A `true` or `false` entry
    /// declares none.
    ///
    /// Used by: DeepSeek-V4, DeepSeek-V4.1
    pub(crate) fn override_for(&self, path: &str) -> Option<QuantOverride> {
        [path, &format!("{}{path}", sanitize::MLX_VLM_PREFIX)]
            .into_iter()
            .filter_map(|name| self.overrides.get(name))
            .find(|value| value.is_object())
            .and_then(|value| serde_json::from_value(value.clone()).ok())
    }

    /// Refuse a block that declares two different sets of parameters for one
    /// module, one of them under [`sanitize::MLX_VLM_PREFIX`].
    ///
    /// Used by: DeepSeek-V4, DeepSeek-V4.1
    pub(crate) fn check_override_names(&self) -> Result<(), String> {
        let declared = |name: &str| -> Option<QuantOverride> {
            serde_json::from_value(self.overrides.get(name)?.clone()).ok()
        };
        for name in self.overrides.keys() {
            if let Some(path) = name.strip_prefix(sanitize::MLX_VLM_PREFIX)
                && let (Some(plain), Some(prefixed)) = (declared(path), declared(name))
                && plain.params() != prefixed.params()
            {
                return Err(format!(
                    "`{}` has different parameters with and without `{}`",
                    printable_label(path).escape_debug(),
                    sanitize::MLX_VLM_PREFIX
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScoringFunc {
    Softmax,
    Sigmoid,
    SqrtSoftplus,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_q_lora_rank")]
    pub q_lora_rank: usize,
    #[serde(default = "default_qk_rope_head_dim")]
    pub qk_rope_head_dim: usize,
    #[serde(default = "default_o_groups")]
    pub o_groups: usize,
    #[serde(default = "default_o_lora_rank")]
    pub o_lora_rank: usize,

    #[serde(default = "default_moe_intermediate_size")]
    pub moe_intermediate_size: usize,
    #[serde(default = "default_n_routed_experts")]
    pub n_routed_experts: usize,
    #[serde(default = "default_n_shared_experts")]
    pub n_shared_experts: usize,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_num_hash_layers")]
    pub num_hash_layers: usize,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_scoring_func")]
    pub scoring_func: String,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f32,

    #[serde(default)]
    pub compress_ratios: Vec<i64>,
    #[serde(default = "default_compress_rope_theta")]
    pub compress_rope_theta: f32,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,

    #[serde(default = "default_hc_mult")]
    pub hc_mult: usize,
    #[serde(default = "default_hc_sinkhorn_iters")]
    pub hc_sinkhorn_iters: usize,
    #[serde(default = "default_hc_eps")]
    pub hc_eps: f32,

    #[serde(default = "default_index_n_heads")]
    pub index_n_heads: usize,
    #[serde(default = "default_index_head_dim")]
    pub index_head_dim: usize,
    #[serde(default = "default_index_topk")]
    pub index_topk: usize,
    /// HiSA block size. NOT in the real checkpoint's config.json; the
    /// reference dataclass default (64) applies.
    #[serde(default = "default_index_block")]
    pub index_block: usize,
    /// HiSA kept-block count. Also absent from the real config; default 16.
    #[serde(default = "default_index_keep")]
    pub index_keep: usize,

    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<RopeScalingV4>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub eos_token_id: Option<TokenIdField>,

    /// mlx-lm-style block. The real checkpoint ships BOTH `quantization`
    /// and `quantization_config` (identical), so these are two fields with a
    /// precedence accessor rather than a serde alias: an alias makes serde
    /// reject the pair as a duplicate field.
    #[serde(default)]
    pub quantization: Option<QuantizationV4>,
    #[serde(default, deserialize_with = "export::quantization_config")]
    pub quantization_config: Option<QuantizationV4>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

fn default_model_type() -> String {
    "deepseek_v4".to_string()
}
fn default_num_key_value_heads() -> usize {
    1
}
fn default_head_dim() -> usize {
    512
}
fn default_q_lora_rank() -> usize {
    1024
}
fn default_qk_rope_head_dim() -> usize {
    64
}
fn default_o_groups() -> usize {
    8
}
fn default_o_lora_rank() -> usize {
    1024
}
fn default_moe_intermediate_size() -> usize {
    2048
}
fn default_n_routed_experts() -> usize {
    256
}
fn default_n_shared_experts() -> usize {
    1
}
fn default_num_experts_per_tok() -> usize {
    6
}
fn default_num_hash_layers() -> usize {
    3
}
fn default_norm_topk_prob() -> bool {
    true
}
fn default_scoring_func() -> String {
    "sqrtsoftplus".to_string()
}
fn default_routed_scaling_factor() -> f32 {
    1.5
}
fn default_swiglu_limit() -> f32 {
    10.0
}
fn default_compress_rope_theta() -> f32 {
    160000.0
}
fn default_sliding_window() -> usize {
    128
}
fn default_hc_mult() -> usize {
    4
}
fn default_hc_sinkhorn_iters() -> usize {
    20
}
fn default_hc_eps() -> f32 {
    1e-6
}
fn default_index_n_heads() -> usize {
    64
}
fn default_index_head_dim() -> usize {
    128
}
fn default_index_topk() -> usize {
    512
}
fn default_index_block() -> usize {
    64
}
fn default_index_keep() -> usize {
    16
}
fn default_max_position_embeddings() -> usize {
    1048576
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    10000.0
}

const DEFAULT_EOS_TOKEN_ID: i32 = 1;

impl ModelArgs {
    /// The effective quantization block: `quantization` wins over
    /// `quantization_config` when both are present (they are identical on
    /// the real checkpoint).
    pub fn quantization_block(&self) -> Option<&QuantizationV4> {
        self.quantization
            .as_ref()
            .or(self.quantization_config.as_ref())
    }

    pub fn group_size(&self) -> i32 {
        self.quantization_block()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization_block().map(|q| q.bits).unwrap_or(4)
    }

    /// The explicit per-module-path quantization override for `path`, if the
    /// config declares one (object-valued entries only).
    pub fn quantization_override(&self, path: &str) -> Option<QuantOverride> {
        self.quantization_block()?.override_for(path)
    }

    /// `(group_size, bits, mode)` for one routed-expert projection: the
    /// per-path override when declared, otherwise the top-level pair with the
    /// mode inferred from the plane's bias presence at the call site.
    pub(crate) fn expert_quantization(&self, path: &str) -> (i32, i32, String) {
        if let Some(o) = self.quantization_override(path) {
            let (group_size, bits, mode) = o.params();
            return (group_size, bits, mode.to_string());
        }
        let mode = self
            .quantization_block()
            .and_then(|q| q.mode.clone())
            .unwrap_or_else(|| "affine".to_string());
        (self.group_size(), self.bits(), mode)
    }

    pub(crate) fn scoring_func_parsed(&self) -> Result<ScoringFunc, String> {
        match self.scoring_func.as_str() {
            "softmax" => Ok(ScoringFunc::Softmax),
            "sigmoid" => Ok(ScoringFunc::Sigmoid),
            "sqrtsoftplus" => Ok(ScoringFunc::SqrtSoftplus),
            other => Err(format!(
                "Unsupported DeepSeek-V4 scoring function: {other} (supported: softmax, sigmoid, \
                 sqrtsoftplus)"
            )),
        }
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        match &self.eos_token_id {
            Some(TokenIdField::Single(id)) => vec![*id],
            Some(TokenIdField::Multiple(ids)) if !ids.is_empty() => ids.clone(),
            _ => vec![DEFAULT_EOS_TOKEN_ID],
        }
    }

    /// Fill the reference `__post_init__` default `compress_ratios` when the
    /// config omits them, truncate to `num_hidden_layers`, then validate
    /// everything. Returns the normalized args ready for construction.
    pub fn normalized(mut self) -> Result<Self, String> {
        if self.compress_ratios.is_empty() {
            let n = self.num_hidden_layers;
            let mut ratios = Vec::with_capacity(n);
            if n >= 1 {
                ratios.push(0);
            }
            for i in 0..n.saturating_sub(2) {
                ratios.push(if i % 2 == 1 { 4 } else { 128 });
            }
            if n >= 2 {
                ratios.push(0);
            }
            self.compress_ratios = ratios;
        }
        self.compress_ratios.truncate(self.num_hidden_layers);
        self.validate()?;
        Ok(self)
    }

    /// The validated `RotatingKVCache` window every layer's local cache
    /// takes (issue #2798): each V4 layer owns a rotating local cache, so
    /// the window is always validated, and `0` or a value above `i32::MAX`
    /// would panic the ring arithmetic or narrow the window silently.
    pub(crate) fn validated_sliding_window(&self) -> Result<i32, String> {
        mlxcel_core::cache::cache_window(
            "DeepSeek-V4",
            self.sliding_window,
            self.num_hidden_layers > 0,
        )
    }

    /// Reject a config that cannot describe a real DeepSeek-V4 before any
    /// field sizes an allocation, divides, or reaches an MLX kernel.
    pub fn validate(&self) -> Result<(), String> {
        // Bounded BOTH ways. Every scalar this helper checks is later cast
        // `as i32` on its way into MLX: `DeepseekV4Block::from_weights` and
        // `DeepSeekV4Model::build` here, `V4Attention::from_weights` and its
        // output-projection reshapes, `Indexer::from_weights`, and the
        // `wo_a` reshape in `sanitize_weights`. A `usize` above `i32::MAX`
        // does not fail that cast: it truncates silently to zero or to a
        // negative dimension, which then reaches `reshape` / `broadcast_to` /
        // `zeros` / `from_slice_*` as an MLX precondition violation. An MLX
        // throw crossing the cxx bridge is an uncatchable `std::terminate`,
        // not a catchable Rust error, so the ceiling has to hold here at
        // config validation rather than at the dozens of cast sites
        // (docs/adding-models.md, Quantization Parameter Bounds, makes the
        // same argument for the quantization pair).
        fn positive(name: &str, v: usize) -> Result<(), String> {
            if v == 0 {
                return Err(format!("DeepSeek-V4 config: {name} must be > 0"));
            }
            if v > i32::MAX as usize {
                return Err(format!(
                    "DeepSeek-V4 config: {name} ({v}) exceeds i32::MAX; every architecture \
                     scalar is cast to i32 before it reaches an MLX kernel"
                ));
            }
            Ok(())
        }
        positive("vocab_size", self.vocab_size)?;
        positive("hidden_size", self.hidden_size)?;
        positive("num_hidden_layers", self.num_hidden_layers)?;
        positive("num_attention_heads", self.num_attention_heads)?;
        positive("head_dim", self.head_dim)?;
        positive("q_lora_rank", self.q_lora_rank)?;
        positive("o_lora_rank", self.o_lora_rank)?;
        positive("o_groups", self.o_groups)?;
        positive("moe_intermediate_size", self.moe_intermediate_size)?;
        positive("n_routed_experts", self.n_routed_experts)?;
        positive("n_shared_experts", self.n_shared_experts)?;
        self.validated_sliding_window()?;
        positive("index_n_heads", self.index_n_heads)?;
        positive("index_head_dim", self.index_head_dim)?;
        positive("index_topk", self.index_topk)?;
        // `index_block` / `index_keep` are config-readable and reach
        // `Indexer::from_weights` as `as i32` casts like the rest; they gate
        // the HiSA hierarchical path and divide `Np` inside it.
        positive("index_block", self.index_block)?;
        positive("index_keep", self.index_keep)?;
        positive("max_position_embeddings", self.max_position_embeddings)?;

        if self.num_key_value_heads != 1 {
            return Err(format!(
                "DeepSeek-V4 uses exactly one shared KV head; config declares \
                 num_key_value_heads = {}",
                self.num_key_value_heads
            ));
        }
        if !self.num_attention_heads.is_multiple_of(self.o_groups) {
            return Err(format!(
                "DeepSeek-V4 config: num_attention_heads ({}) must be divisible by o_groups ({})",
                self.num_attention_heads, self.o_groups
            ));
        }
        for (name, head_dim) in [
            ("head_dim", self.head_dim),
            ("index_head_dim", self.index_head_dim),
        ] {
            if head_dim < self.qk_rope_head_dim || !head_dim.is_multiple_of(2) {
                return Err(format!(
                    "DeepSeek-V4 config: {name} ({head_dim}) must be even and >= \
                     qk_rope_head_dim ({})",
                    self.qk_rope_head_dim
                ));
            }
        }
        if self.qk_rope_head_dim == 0 || !self.qk_rope_head_dim.is_multiple_of(2) {
            return Err(format!(
                "DeepSeek-V4 config: qk_rope_head_dim ({}) must be a positive even number",
                self.qk_rope_head_dim
            ));
        }
        if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.n_routed_experts {
            return Err(format!(
                "DeepSeek-V4 config: num_experts_per_tok ({}) must be in 1..={}",
                self.num_experts_per_tok, self.n_routed_experts
            ));
        }
        if self.num_hash_layers > self.num_hidden_layers {
            return Err(format!(
                "DeepSeek-V4 config: num_hash_layers ({}) exceeds num_hidden_layers ({})",
                self.num_hash_layers, self.num_hidden_layers
            ));
        }
        if self.hc_mult == 0 || self.hc_mult > 64 {
            return Err(format!(
                "DeepSeek-V4 config: hc_mult ({}) must be in 1..=64",
                self.hc_mult
            ));
        }
        // `deepseek_v4_hyper.rs` builds the `fn` plane's expected shape as
        // `hc_mult * hidden_size` in i32. Both factors are individually
        // bounded now, but their PRODUCT still has to fit: an i32 overflow
        // wraps in release and panics in debug, and a wrapped width turns the
        // shape check into a comparison against a nonsense number.
        if self.hidden_size.saturating_mul(self.hc_mult) > i32::MAX as usize {
            return Err(format!(
                "DeepSeek-V4 config: hidden_size ({}) * hc_mult ({}) exceeds i32::MAX",
                self.hidden_size, self.hc_mult
            ));
        }
        if self.hc_sinkhorn_iters > hyper::MAX_SINKHORN_ITERS {
            return Err(format!(
                "DeepSeek-V4 config: hc_sinkhorn_iters ({}) is not a plausible iteration count",
                self.hc_sinkhorn_iters
            ));
        }
        for (name, eps) in [("hc_eps", self.hc_eps), ("rms_norm_eps", self.rms_norm_eps)] {
            if !(eps.is_finite() && eps > 0.0) {
                return Err(format!(
                    "DeepSeek-V4 config: {name} must be a positive finite number, got {eps}"
                ));
            }
        }
        for (name, theta) in [
            ("rope_theta", self.rope_theta),
            ("compress_rope_theta", self.compress_rope_theta),
        ] {
            if !(theta.is_finite() && theta > 1.0) {
                return Err(format!(
                    "DeepSeek-V4 config: {name} must be > 1, got {theta}"
                ));
            }
        }
        if !(self.routed_scaling_factor.is_finite() && self.routed_scaling_factor > 0.0) {
            return Err(format!(
                "DeepSeek-V4 config: routed_scaling_factor must be positive and finite, got {}",
                self.routed_scaling_factor
            ));
        }
        if !self.swiglu_limit.is_finite() || self.swiglu_limit < 0.0 {
            return Err(format!(
                "DeepSeek-V4 config: swiglu_limit must be finite and >= 0, got {}",
                self.swiglu_limit
            ));
        }
        self.scoring_func_parsed()?;

        if self.compress_ratios.len() != self.num_hidden_layers {
            return Err(format!(
                "DeepSeek-V4 config: compress_ratios must have one entry per hidden layer, got \
                 {} for {} layers",
                self.compress_ratios.len(),
                self.num_hidden_layers
            ));
        }
        let bad: Vec<i64> = self
            .compress_ratios
            .iter()
            .copied()
            .filter(|r| !matches!(r, 0 | 4 | 128))
            .collect();
        if !bad.is_empty() {
            return Err(format!(
                "Unsupported DeepSeek-V4 compress ratios: {bad:?} (supported: 0, 4, 128)"
            ));
        }

        // Rope scaling: reject unknown types now rather than at table build.
        rope::v4_rope_base_freqs(
            self.qk_rope_head_dim as i32,
            self.compress_rope_theta,
            self.rope_scaling.as_ref(),
        )?;

        // Quantization: bound the top-level pair, the mode, and EVERY
        // per-path override (a bound on the defaults says nothing about an
        // individual override; docs/adding-models.md, Quantization Parameter
        // Bounds).
        if let Some(q) = self.quantization_block() {
            mlxcel_core::layers::validate_quantization_params(q.group_size, q.bits)
                .map_err(|e| format!("DeepSeek-V4 quantization: {e}"))?;
            if let Some(mode) = &q.mode {
                mlxcel_core::layers::validate_quantization_mode(mode)
                    .map_err(|e| format!("DeepSeek-V4 quantization: {e}"))?;
            }
            for (path, value) in &q.overrides {
                if !value.is_object() {
                    continue;
                }
                let o: QuantOverride = serde_json::from_value(value.clone()).map_err(|e| {
                    format!("DeepSeek-V4 quantization override `{path}` is malformed: {e}")
                })?;
                mlxcel_core::layers::validate_quantization_params(o.group_size, o.bits)
                    .map_err(|e| format!("DeepSeek-V4 quantization override `{path}`: {e}"))?;
                if let Some(mode) = &o.mode {
                    mlxcel_core::layers::validate_quantization_mode(mode)
                        .map_err(|e| format!("DeepSeek-V4 quantization override `{path}`: {e}"))?;
                }
            }
            q.check_override_names()
                .map_err(|e| format!("DeepSeek-V4 quantization: {e}"))?;
        }
        Ok(())
    }
}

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

/// `where(visible, scores, f32::MIN)`, the reference's
/// `mx.finfo(scores.dtype).min` masking for f32 scores.
pub(crate) fn masked_fill_min(scores: &MlxArray, visible: &MlxArray) -> UniquePtr<MlxArray> {
    let min = mlxcel_core::full_f32(&[1], f32::MIN, mlxcel_core::array_dtype(scores));
    mlxcel_core::where_cond(visible, scores, &min)
}

/// Per-layer heterogeneous state: the rotating local window plus the
/// attention and indexer pooling caches (present per [`AttnKind`]).
pub(crate) struct V4LayerCache {
    pub(crate) local: RotatingKVCache,
    pub(crate) pool: Option<PoolingCache>,
    pub(crate) idx_pool: Option<PoolingCache>,
}

impl V4LayerCache {
    /// Every tensor this layer's state holds.
    ///
    /// The window's keys are in the logits graph anyway, but its values are
    /// not: the one shared KV head is stored as both, and attention reads the
    /// keys only. Left out of the barrier, the values would grow by one
    /// unevaluated write per decode step, each pinning that step's row, for as
    /// long as the sequence lives (#4601).
    fn state_arrays(&self) -> impl Iterator<Item = &MlxArray> {
        let window = [self.local.keys.as_deref(), self.local.values.as_deref()];
        let pools = [self.pool.as_ref(), self.idx_pool.as_ref()];
        window.into_iter().flatten().chain(
            pools
                .into_iter()
                .flatten()
                .flat_map(PoolingCache::state_arrays),
        )
    }
}

/// Cache-state barrier: the DeepSeek-V4 equivalent of the
/// `[c.state for c in cache]` eval upstream mlx-lm runs after every step, and
/// of `KVCache::eval_state` on the ordinary KV path. It materialises the
/// states so the graph that produced them stops pinning the hidden states that
/// fed it (see [`V4LayerCache::state_arrays`] and
/// [`PoolingCache::state_arrays`]).
///
/// Callers run it AFTER the layer loop and BEFORE `hc_head`. The states depend
/// only on the layer stack, so forcing them there leaves the `hc_head` /
/// `norm` / `lm_head` chain unevaluated: the full `[B, L, vocab]` logits
/// tensor and its peak allocation are NOT forced by this.
///
/// All layers go into ONE evaluation: one per tensor submits to the GPU and
/// waits for it about a hundred times per decoded token, which halved the
/// decode speed. A single-token step (`step`) does not wait at all, so the CPU
/// prepares the next one meanwhile. Longer inputs wait: the chunks of a long
/// prefill would otherwise hold their intermediates at the same time.
fn eval_cache_state<'a>(caches: impl IntoIterator<Item = &'a V4LayerCache>, step: bool) {
    let arrays: Vec<&MlxArray> = caches
        .into_iter()
        .flat_map(V4LayerCache::state_arrays)
        .collect();
    if step {
        mlxcel_core::async_eval_all_or_defer(&arrays);
    } else {
        mlxcel_core::eval_all_or_defer(&arrays);
    }
}

// Decoder block.

struct DeepseekV4Block {
    attn: V4Attention,
    ffn: DeepseekV4MoE,
    attn_norm: RMSNorm,
    ffn_norm: RMSNorm,
    attn_hc: HyperConnection,
    ffn_hc: HyperConnection,
}

impl DeepseekV4Block {
    fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}");
        let hidden = args.hidden_size as i32;
        let hc_mult = args.hc_mult as i32;
        let iters = args.hc_sinkhorn_iters;
        Ok(Self {
            attn: V4Attention::from_weights(weights, args, &format!("{prefix}.attn"), layer_idx)?,
            ffn: DeepseekV4MoE::from_weights(weights, args, &format!("{prefix}.ffn"), layer_idx)?,
            attn_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.attn_norm.weight"))?,
                args.rms_norm_eps,
            ),
            ffn_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.ffn_norm.weight"))?,
                args.rms_norm_eps,
            ),
            attn_hc: HyperConnection::from_weights(
                weights,
                &format!("{prefix}.attn_hc"),
                hidden,
                hc_mult,
                iters,
                args.hc_eps,
                args.rms_norm_eps,
            )?,
            ffn_hc: HyperConnection::from_weights(
                weights,
                &format!("{prefix}.ffn_hc"),
                hidden,
                hc_mult,
                iters,
                args.hc_eps,
                args.rms_norm_eps,
            )?,
        })
    }

    /// `h` is the widened `[B, L, hc, D]` state; `input_ids` feeds the
    /// hash-routed MoE gates.
    fn forward(
        &self,
        h: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut V4LayerCache,
        input_ids: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        self.forward_attn_with(h, input_ids, |x| self.attn.forward(x, mask, cache))
    }

    /// [`Self::forward`] with the attention sublayer supplied by the caller,
    /// which gets the normalised input.
    fn forward_attn_with(
        &self,
        h: &MlxArray,
        input_ids: &MlxArray,
        attend: impl FnOnce(&MlxArray) -> UniquePtr<MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let (x, post, comb) = self.attn_hc.forward(h);
        let x = attend(&self.attn_norm.forward(&x));
        let h = hc_expand(&x, h, &post, &comb);

        let (x, post, comb) = self.ffn_hc.forward(&h);
        let x = self.ffn.forward(&self.ffn_norm.forward(&x), input_ids);
        hc_expand(&x, &h, &post, &comb)
    }
}

// Model.

pub struct DeepSeekV4Model {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<DeepseekV4Block>,
    norm: RMSNorm,
    hc_head: HyperHead,
    lm_head: Option<UnifiedLinear>,
    hc_mult: i32,
    sliding_window: i32,
    compress_ratios: Vec<i32>,
    eos_token_ids: Vec<i32>,
    quantized: bool,
    /// Set for a MIR checkpoint ([`Self::enable_mir`]).
    mir: Option<canvas::MirHead>,
    /// Id-less fallback slot for bare `forward` callers (CLI, benchmarks).
    /// Scheduler sequences keep their state in the pool (issue #3329, ADR 0010).
    fallback: RefCell<Vec<LayerState>>,
}

impl DeepSeekV4Model {
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        let weights = crate::models::load_text_weights(model_dir, None)?;
        let mut model = Self::from_weights(&weights, &args)?;
        if crate::models::mir::is_mir_checkpoint(model_dir) {
            model.enable_mir()?;
        }
        Ok((model, args))
    }

    /// Build from a raw (checkpoint-named) weight map. Sanitization,
    /// coverage validation, and config normalization all happen here so the
    /// directory route and the weight route cannot drift apart.
    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let args = args.clone().normalized()?;
        let weights = sanitize::sanitize_weights(weights, &args)?;
        sanitize::validate_weight_coverage(&weights, &args)?;
        Self::build(&weights, &args)
    }

    fn build(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            layers.push(DeepseekV4Block::from_weights(weights, args, i)?);
        }

        let norm = RMSNorm::new(
            get_weight_copy(weights, "model.norm.weight")?,
            args.rms_norm_eps,
        );
        let hc_head = HyperHead::from_weights(
            weights,
            "model.hc_head",
            args.hidden_size as i32,
            args.hc_mult as i32,
            args.hc_eps,
            args.rms_norm_eps,
        )?;
        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        };

        let compress_ratios: Vec<i32> = args.compress_ratios.iter().map(|&r| r as i32).collect();
        let sliding_window = args.validated_sliding_window()?;
        let fallback = RefCell::new(layer_state::make_layer_state(
            sliding_window,
            &compress_ratios,
        ));
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            hc_head,
            lm_head,
            hc_mult: args.hc_mult as i32,
            sliding_window,
            compress_ratios,
            eos_token_ids: args.eos_token_ids(),
            quantized: weights.keys().any(|name| name.ends_with(".scales")),
            mir: None,
            fallback,
        })
    }

    /// Whether any weight of the checkpoint is quantized.
    ///
    /// Used by: the default block length of MIR self-speculation.
    pub fn is_quantized(&self) -> bool {
        self.quantized
    }

    #[cfg(test)]
    pub(crate) fn make_internal_caches(&self) -> Vec<V4LayerCache> {
        self.new_canvas_sequence().caches
    }

    #[cfg(test)]
    pub(crate) fn forward_with_caches(
        &self,
        input_ids: &MlxArray,
        caches: &mut [V4LayerCache],
    ) -> UniquePtr<MlxArray> {
        self.forward_rows_with_caches(input_ids, caches, None)
    }

    /// [`Self::forward_with_caches`] projecting every position
    /// (`row == None`) or only position `row` (`[B, 1, vocab]`, the prefill's
    /// sampled row, #3070). The row is taken after `hc_head` collapses the
    /// hyper-connection streams, which it does per position.
    fn forward_rows_with_caches(
        &self,
        input_ids: &MlxArray,
        caches: &mut [V4LayerCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let (b, l) = (shape[0], shape[1]);

        let mut h = self.embed_widened(input_ids);

        // Every layer's local cache advances in lockstep, so the first
        // layer's rotating cache sizes the shared sliding prefill mask, the
        // same way `create_attention_mask(..., window_size=sliding_window)`
        // reads `cache[0]` in the reference. Decode needs no mask: the
        // rotating cache returns only its window. A stack of local layers
        // only may leave the band to MLX's causal mode and `window_size`
        // with the sinks (#3098); compressed and sparse layers extend the
        // local mask with their pooled rows, so any of them keeps it.
        let mask = if l > 1 {
            let local_offset = caches.first().map(|c| c.local.offset).unwrap_or(0);
            match self.layers.first() {
                Some(first) if self.compress_ratios.iter().all(|&r| r == 0) => {
                    prefill_sliding_window_mask(
                        l,
                        local_offset,
                        self.sliding_window,
                        b,
                        first.attn.prefill_attention(),
                        mlxcel_core::array_dtype(&h),
                        SlidingPrefillKeys::Rotating,
                    )
                }
                _ => Some(create_sliding_window_prefill_mask(
                    l,
                    local_offset,
                    self.sliding_window,
                )),
            }
        } else {
            None
        };

        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward(&h, mask.as_deref(), cache, input_ids);
        }

        eval_cache_state(caches.iter(), l == 1);
        self.project_logits(&h, row)
    }

    /// Embed `input_ids` and widen to the `[B, L, hc, D]` state the blocks
    /// carry.
    fn embed_widened(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        let h = self.embed_tokens.forward(input_ids);
        let shape = mlxcel_core::array_shape(&h);
        let h = mlxcel_core::expand_dims(&h, 2);
        let h = mlxcel_core::broadcast_to(&h, &[shape[0], shape[1], self.hc_mult, shape[2]]);
        mlxcel_core::contiguous(&h, false)
    }

    /// Logits of the block stack's output, for every position or only `row`.
    /// A MIR checkpoint scores in f32 and never predicts a mask id
    /// ([`canvas::MirHead`]).
    fn project_logits(&self, h: &MlxArray, row: Option<usize>) -> UniquePtr<MlxArray> {
        let h = self.hc_head.forward(h);
        let h = mlxcel_core::generate::select_row(h, row);
        let h = match &self.mir {
            Some(_) => mlxcel_core::astype(&h, mlxcel_core::dtype::FLOAT32),
            None => h,
        };
        let h = self.norm.forward(&h);
        let logits = match &self.lm_head {
            Some(head) => match &self.mir {
                Some(mir) => mir.score(head, &h),
                None => head.forward(&h),
            },
            None => self.embed_tokens.as_linear(&h),
        };
        match &self.mir {
            Some(mir) => mir.suppress(&logits),
            None => logits,
        }
    }

    fn forward_batched_decode_with_caches(
        &self,
        input_ids: &MlxArray,
        caches: &mut [Vec<V4LayerCache>],
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_widened(input_ids);

        for (i, layer) in self.layers.iter().enumerate() {
            let mut rows: Vec<_> = caches.iter_mut().map(|state| &mut state[i]).collect();
            h = layer.forward_attn_with(&h, input_ids, |x| {
                layer.attn.forward_batched_decode(x, &mut rows)
            });
        }

        let step = mlxcel_core::array_shape(input_ids)[1] == 1;
        eval_cache_state(caches.iter().flatten(), step);
        self.project_logits(&h, None)
    }

    fn forward_fallback(&self, request: LayerStateForward<'_>) -> UniquePtr<MlxArray> {
        let mut state = self.fallback.borrow_mut();
        self.forward_layer_state(&request, &mut [&mut state])
            .expect("DeepSeek V4 fallback forward")
    }

    /// A `KVCache`-slice entry reached with a scheduler sequence id. The
    /// engine forwards a scheduler-owned sequence through
    /// `forward_layer_state`, so this is a caller that bypassed the pool.
    fn refuse_sequence_id(seq_id: SequenceId) -> ! {
        panic!(
            "DeepSeek V4 state is scheduler-owned: sequence {seq_id} must be forwarded through \
             forward_layer_state with its pool layer state"
        )
    }
}

// LanguageModel trait implementation (scheduler-owned composite state, ADR 0010).

impl LanguageModel for DeepSeekV4Model {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_fallback(LayerStateForward::tokens(input_ids))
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
        self.forward_fallback(LayerStateForward::tokens(input_ids))
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        _input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        // Text-only family: there is no image-embedding prefill path.
        self.forward_fallback(LayerStateForward::tokens(input_ids))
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
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        Some(
            self.forward_fallback(
                LayerStateForward::tokens(input_ids).with_last_pos(Some(last_pos)),
            ),
        )
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() =
            layer_state::make_layer_state(self.sliding_window, &self.compress_ratios);
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(
            self.compress_ratios
                .iter()
                .map(|&ratio| layer_state::layer_kind(self.sliding_window, ratio))
                .collect(),
        )
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(layer_state::make_layer_state(
            self.sliding_window,
            &self.compress_ratios,
        ))
    }

    /// The local ring is bounded, but the attention and indexer pools keep
    /// growing with absolute position. Mirror the monotonic token count
    /// (`local.offset`) so long-context pooled state stays subject to paged
    /// admission accounting.
    fn layer_state_paged_lengths(&self, layers: &[LayerState]) -> Vec<usize> {
        layers
            .iter()
            .map(|layer| layer.offset().max(0) as usize)
            .collect()
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        if shape.len() != 2 {
            return Err(format!(
                "DeepSeek V4 forward: input_ids must be rank 2, got {shape:?}"
            ));
        }
        if shape[0] as usize != rows.len() {
            return Err(format!(
                "DeepSeek V4 forward: input batch {} does not match {} state rows",
                shape[0],
                rows.len()
            ));
        }
        if let [row] = rows {
            let mut lent = LentV4Caches::take(row, self.sliding_window, &self.compress_ratios)?;
            return Ok(self.forward_rows_with_caches(
                request.input_ids,
                &mut lent,
                request.last_pos,
            ));
        }
        if shape[1] != 1 || request.mask.is_some() {
            let mut outputs = Vec::with_capacity(rows.len());
            for (row_idx, row) in rows.iter_mut().enumerate() {
                let mut lent = LentV4Caches::take(row, self.sliding_window, &self.compress_ratios)?;
                let input = mlxcel_core::utils::slice_axis(
                    request.input_ids,
                    0,
                    row_idx as i32,
                    row_idx as i32 + 1,
                );
                outputs.push(self.forward_rows_with_caches(&input, &mut lent, request.last_pos));
            }
            let output_refs: Vec<_> = outputs.iter().map(|output| &**output).collect();
            return Ok(mlxcel_core::concatenate_many(&output_refs, 0));
        }
        let mut lent_rows: Vec<LentV4Caches<'_>> = rows
            .iter_mut()
            .map(|row| LentV4Caches::take(row, self.sliding_window, &self.compress_ratios))
            .collect::<Result<_, _>>()?;
        let mut states: Vec<Vec<V4LayerCache>> =
            lent_rows.iter_mut().map(LentV4Caches::take_vec).collect();
        let logits = self.forward_batched_decode_with_caches(request.input_ids, &mut states);
        for (lent, caches) in lent_rows.iter_mut().zip(states) {
            lent.replace(caches);
        }
        Ok(logits)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// No mode table: report the real storage so the server does not fall back to the configured
    /// table (issue #2790). Every layer keeps an FP16 local `RotatingKVCache` (plus pooling).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        crate::models::model_owned::table_less_storage_modes(self.layers.len(), |idx| {
            layer_state::layer_kind(self.sliding_window, self.compress_ratios[idx])
        })
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> mlxcel_core::generate::BatchedDecodeKind {
        mlxcel_core::generate::BatchedDecodeKind::Native
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        caches: &mut [&mut [mlxcel_core::layers::KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_with_ids(input_ids, None, caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[mlxcel_core::cache::SequenceId]>,
        batch_caches: &mut [&mut [mlxcel_core::layers::KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(ids) = seq_ids
            && let Some(&first) = ids.first()
        {
            Self::refuse_sequence_id(first);
        }
        mlxcel_core::generate::route_batched_decode_with_ids(
            self,
            input_ids,
            seq_ids,
            batch_caches,
            |_| {
                panic!(
                    "deepseek_v4 multi-sequence batched decode requires forward_layer_state with \
                     pool layer state"
                )
            },
        )
    }

    /// Opt out of NA tile-aligned padded prefill (issue #1755).
    ///
    /// The per-sequence state lives in `V4LayerCache`, and two of its three
    /// parts cannot be rewound by a pad width: the `PoolingCache`s fold every
    /// `ratio` consecutive positions into one pooled entry, so pad
    /// tokens are mixed into compressed K/V (and into the indexer pool) rather
    /// than sitting in separable trailing slots. Only the `local`
    /// `RotatingKVCache` could be cut back. Nothing here implements
    /// `trim_state` for a `SequenceId`, and the default cannot reach the
    /// state the scheduler keys by it.
    fn supports_padded_prefill(&self) -> bool {
        false
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}
