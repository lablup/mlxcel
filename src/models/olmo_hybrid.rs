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

//! OLMo Hybrid (`olmo_hybrid`, AllenAI): OLMo 3 with 24 of 32 layers
//! replaced by GatedDeltaNet linear attention.
//!
//! Layer schedule: three `linear_attention` layers then one `full_attention`
//! layer, repeated; the published checkpoints list `layer_types` explicitly.
//! Linear layers are pre-norm (`h = x + linear_attn(input_layernorm(x))`),
//! full layers are post-norm and have no input norm, as in `olmo3.rs`.
//!
//! Linear attention runs three separate depthwise causal convolutions (q, k,
//! v), full-width q/k L2 normalization, and the shared gated delta rule with
//! `beta = 2 * sigmoid(b)` when `linear_allow_neg_eigval` and an f32
//! recurrent state.
//!
//! Reference: mlx_lm/models/olmo_hybrid/{config,layers,model,checkpoint}.py
//! (ml-explore/mlx-lm), plus `mlx_lm/layers/recurrent.py` for the shared
//! gated-delta functions.

use crate::models::gated_delta::{
    GatedDeltaOptions, QK_L2NORM_EPS, RMSNormGated, gated_delta_update_with_options, normalize_qk,
};
use crate::models::gpt2::{dim_eq, validate_embedding_table};
use crate::models::model_owned::{KvCacheLayerModes, ModelOwnedSequenceState};
use mlxcel_core::cache::{CachePool, KVCacheMode, LayerStateKind, SequenceId, SequenceStateLayout};
use mlxcel_core::generate::{
    BatchedDecodeKind, LanguageModel, ModelStateSnapshot, route_batched_decode_with_ids,
};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{PrefillAttention, prefill_causal_mask};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, concatenate};
use serde::Deserialize;
use std::path::Path;

// Configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

/// A single EOS id or a list, matching both published config shapes.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(i32),
    Many(Vec<i32>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct OlmoHybridConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,

    /// Linear (GatedDeltaNet) attention geometry.
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    /// `beta = 2 * sigmoid(b)` in the linear layers when true.
    pub linear_allow_neg_eigval: bool,

    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_layer_norm_epsilon")]
    pub layer_norm_epsilon: f32,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    /// transformers 5 stores RoPE settings here. Its presence and the nullness
    /// of its `rope_theta` decide NoPE versus RoPE; see
    /// [`OlmoHybridConfig::resolve_rope_theta`].
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    #[serde(default)]
    pub quantization: Option<Quantization>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
}

mlxcel_core::impl_rope_lifting_deserialize!(OlmoHybridConfig);

fn default_layer_norm_epsilon() -> f32 {
    1e-5
}

/// Upper bounds on the architecture scalars a config may declare. `config.json`
/// is untrusted input, and each ceiling sits orders of magnitude above the
/// published OLMo Hybrid 7B (32 layers, hidden 3840, 30 heads, vocab 100352).
/// A value outside its ceiling can size an allocation, a cast, or an MLX kernel
/// before any weight is checked; see [`OlmoHybridConfig::validate`].
const MAX_NUM_HIDDEN_LAYERS: usize = 1024;
/// See [`MAX_NUM_HIDDEN_LAYERS`].
const MAX_HIDDEN_SIZE: usize = 65_536;
/// See [`MAX_NUM_HIDDEN_LAYERS`].
const MAX_NUM_ATTENTION_HEADS: usize = 4096;
/// See [`MAX_NUM_HIDDEN_LAYERS`].
const MAX_HEAD_DIM: usize = 8192;
/// See [`MAX_NUM_HIDDEN_LAYERS`].
const MAX_INTERMEDIATE_SIZE: usize = 1 << 22;
/// See [`MAX_NUM_HIDDEN_LAYERS`].
const MAX_MAX_POSITION_EMBEDDINGS: usize = 1 << 22;
/// See [`MAX_NUM_HIDDEN_LAYERS`].
const MAX_VOCAB_SIZE: usize = 1 << 24;
/// Causal conv kernel. It sizes `kernel - 1` carried rows on three convs per
/// linear layer and indexes the depthwise conv weight, so it must be positive
/// and cannot be enormous.
const MAX_CONV_KERNEL_DIM: usize = 1024;
/// Upper bound on a linear q/k/v width (`heads * head_dim`). It caps the
/// per-token conv state `[batch, kernel - 1, width]` and keeps the `i32`
/// reshape products in range.
const MAX_LINEAR_WIDTH: usize = MAX_HIDDEN_SIZE;

impl OlmoHybridConfig {
    /// Head width: the explicit `head_dim` when present, else
    /// `hidden_size / num_attention_heads`. Only valid after
    /// [`OlmoHybridConfig::validate`], which rejects zero heads and an
    /// indivisible pair; the `.max(1)` keeps the divisor sound in a stray call.
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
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

    /// Explicit `layer_types` when present, otherwise the published default
    /// pattern: a full-attention layer every fourth position.
    pub fn resolved_layer_types(&self) -> Vec<String> {
        self.layer_types.clone().unwrap_or_else(|| {
            (0..self.num_hidden_layers)
                .map(|i| {
                    if (i + 1) % 4 == 0 {
                        "full_attention".to_string()
                    } else {
                        "linear_attention".to_string()
                    }
                })
                .collect()
        })
    }

    /// Reject a `layer_types` list this family cannot build.
    pub fn validate_layer_types(&self) -> Result<(), String> {
        let types = self.resolved_layer_types();
        if types.len() != self.num_hidden_layers {
            return Err(format!(
                "OlmoHybrid: layer_types has {} entries but num_hidden_layers is {}",
                types.len(),
                self.num_hidden_layers
            ));
        }
        for (i, kind) in types.iter().enumerate() {
            if kind != "linear_attention" && kind != "full_attention" {
                return Err(format!(
                    "OlmoHybrid: layer {i} has unknown layer type {kind:?}; expected \"linear_attention\" or \"full_attention\""
                ));
            }
        }
        Ok(())
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        match &self.eos_token_id {
            Some(EosTokenId::Single(id)) => vec![*id],
            Some(EosTokenId::Many(ids)) => ids.clone(),
            None => vec![100257],
        }
    }

    /// Resolve the rotary base, or `None` for NoPE, under the transformers 5
    /// rule OLMo Hybrid ships with:
    ///
    /// - `rope_parameters` is an object with a numeric `rope_theta` -> RoPE at
    ///   that base.
    /// - `rope_parameters` is an object with `rope_theta: null` -> NoPE. This
    ///   covers `Olmo-Hybrid-7B`, `-Instruct-SFT-7B` and `-Instruct-DPO-7B`.
    /// - `rope_parameters` is an object without `rope_theta` -> the
    ///   transformers default base 10000.
    /// - `rope_parameters` is null or absent -> the top-level numeric
    ///   `rope_theta` when one is present, otherwise NoPE. This is
    ///   `-Think-SFT-7B`, whose `rope_parameters: null` makes transformers
    ///   build no rotary embedding at all.
    ///
    /// mlx-lm falls back to its dataclass default `rope_theta = 10000` for
    /// Think-SFT and therefore rotates there; this port follows transformers.
    pub fn resolve_rope_theta(&self) -> Option<f32> {
        match &self.rope_parameters {
            Some(serde_json::Value::Object(map)) => match map.get("rope_theta") {
                Some(serde_json::Value::Number(n)) => n.as_f64().map(|v| v as f32),
                Some(_) => None,
                None => Some(10000.0),
            },
            _ => self.rope_theta,
        }
    }

    /// Reject a `config.json` that cannot describe an OLMo Hybrid, before any
    /// field sizes an allocation, divides, or reaches an MLX kernel.
    ///
    /// `config.json` is untrusted input: it arrives with a downloaded
    /// repository. A value that passes the earlier checks and then violates an
    /// MLX precondition aborts the process at the first forward pass, because
    /// `conv1d`, `reshape`, `fast_rope`, the norm kernels and the gated-delta
    /// dispatch cross the cxx bridge as `UniquePtr<MlxArray>` rather than
    /// `Result`. This mirrors `gear` and `bailing_hybrid` and is called from
    /// both [`OlmoHybridModel::load`] and [`OlmoHybridModel::from_weights`],
    /// because pipeline stage executors build layers through the latter without
    /// ever calling `load`.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_attention_heads == 0 || self.num_attention_heads > MAX_NUM_ATTENTION_HEADS {
            return Err(format!(
                "OlmoHybrid config: num_attention_heads ({}) must be between 1 and \
                 {MAX_NUM_ATTENTION_HEADS}; it derives head_dim and every attention reshape, so \
                 zero divides and the width lands in an MLX shape",
                self.num_attention_heads
            ));
        }
        if self.hidden_size == 0 || self.hidden_size > MAX_HIDDEN_SIZE {
            return Err(format!(
                "OlmoHybrid config: hidden_size ({}) must be between 1 and {MAX_HIDDEN_SIZE}",
                self.hidden_size
            ));
        }
        if self.head_dim.is_none() && !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(format!(
                "OlmoHybrid config: hidden_size ({}) must be divisible by num_attention_heads \
                 ({}) when head_dim is absent; it is the divisor that derives head_dim",
                self.hidden_size, self.num_attention_heads
            ));
        }
        let head_dim = self.head_dim();
        if head_dim == 0 || head_dim > MAX_HEAD_DIM {
            return Err(format!(
                "OlmoHybrid config: head_dim resolves to {head_dim}, which must be between 1 and \
                 {MAX_HEAD_DIM}; it is the last axis of the attention reshape and the width \
                 fast_rope rotates",
            ));
        }
        let kv_heads = self.num_kv_heads();
        if kv_heads == 0
            || kv_heads > self.num_attention_heads
            || !self.num_attention_heads.is_multiple_of(kv_heads)
        {
            return Err(format!(
                "OlmoHybrid config: num_key_value_heads resolves to {kv_heads}, which must be a \
                 positive divisor of num_attention_heads ({}); GQA groups the query heads over \
                 the KV heads, and a non-whole grouping mis-sizes the KV cache and the attention \
                 broadcast",
                self.num_attention_heads
            ));
        }
        if self.num_hidden_layers == 0 || self.num_hidden_layers > MAX_NUM_HIDDEN_LAYERS {
            return Err(format!(
                "OlmoHybrid config: num_hidden_layers ({}) must be between 1 and \
                 {MAX_NUM_HIDDEN_LAYERS}; it sizes the layer vector and the resolved layer-type \
                 list",
                self.num_hidden_layers
            ));
        }
        if self.intermediate_size == 0 || self.intermediate_size > MAX_INTERMEDIATE_SIZE {
            return Err(format!(
                "OlmoHybrid config: intermediate_size ({}) must be between 1 and \
                 {MAX_INTERMEDIATE_SIZE}",
                self.intermediate_size
            ));
        }
        if self.vocab_size == 0 || self.vocab_size > MAX_VOCAB_SIZE {
            return Err(format!(
                "OlmoHybrid config: vocab_size ({}) must be between 1 and {MAX_VOCAB_SIZE}",
                self.vocab_size
            ));
        }
        if self.max_position_embeddings == 0
            || self.max_position_embeddings > MAX_MAX_POSITION_EMBEDDINGS
        {
            return Err(format!(
                "OlmoHybrid config: max_position_embeddings ({}) must be between 1 and \
                 {MAX_MAX_POSITION_EMBEDDINGS}",
                self.max_position_embeddings
            ));
        }
        for (label, value) in [
            ("linear_num_key_heads", self.linear_num_key_heads),
            ("linear_num_value_heads", self.linear_num_value_heads),
        ] {
            if value == 0 || value > MAX_NUM_ATTENTION_HEADS {
                return Err(format!(
                    "OlmoHybrid config: {label} ({value}) must be between 1 and \
                     {MAX_NUM_ATTENTION_HEADS}"
                ));
            }
        }
        for (label, value) in [
            ("linear_key_head_dim", self.linear_key_head_dim),
            ("linear_value_head_dim", self.linear_value_head_dim),
        ] {
            if value == 0 || value > MAX_HEAD_DIM {
                return Err(format!(
                    "OlmoHybrid config: {label} ({value}) must be between 1 and {MAX_HEAD_DIM}"
                ));
            }
        }
        if !self
            .linear_num_value_heads
            .is_multiple_of(self.linear_num_key_heads)
        {
            return Err(format!(
                "OlmoHybrid config: linear_num_value_heads ({}) must be a whole multiple of \
                 linear_num_key_heads ({}); the gated-delta kernel groups value heads over key \
                 heads and truncates a non-whole ratio",
                self.linear_num_value_heads, self.linear_num_key_heads
            ));
        }
        for (label, width) in [
            ("linear key width", self.linear_key_width()),
            ("linear value width", self.linear_value_width()),
        ] {
            if !matches!(width, Some(width) if width <= MAX_LINEAR_WIDTH) {
                return Err(format!(
                    "OlmoHybrid config: {label} (heads * head_dim) must be between 1 and \
                     {MAX_LINEAR_WIDTH}; it sizes the per-token conv state and must fit an i32 \
                     reshape"
                ));
            }
        }
        if self.linear_conv_kernel_dim == 0 || self.linear_conv_kernel_dim > MAX_CONV_KERNEL_DIM {
            return Err(format!(
                "OlmoHybrid config: linear_conv_kernel_dim ({}) must be between 1 and \
                 {MAX_CONV_KERNEL_DIM}; it sizes the kernel - 1 carried rows on three \
                 convolutions per linear layer",
                self.linear_conv_kernel_dim
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(format!(
                "OlmoHybrid config: rms_norm_eps ({}) must be a finite positive number",
                self.rms_norm_eps
            ));
        }
        if !self.layer_norm_epsilon.is_finite() || self.layer_norm_epsilon <= 0.0 {
            return Err(format!(
                "OlmoHybrid config: layer_norm_epsilon ({}) must be a finite positive number",
                self.layer_norm_epsilon
            ));
        }
        if let Some(base) = self.resolve_rope_theta() {
            if !base.is_finite() || base <= 0.0 {
                return Err(format!(
                    "OlmoHybrid config: the rotary base resolves to {base}, which must be a \
                     finite positive number; it is the exponent base fast_rope raises per \
                     position"
                ));
            }
            if !head_dim.is_multiple_of(2) {
                return Err(format!(
                    "OlmoHybrid config: head_dim ({head_dim}) must be even when RoPE is enabled; \
                     fast_rope rotates channel pairs and MLX throws on an odd rotation width, \
                     which crosses the cxx bridge as an uncatchable abort"
                ));
            }
        }
        if let Some(quantization) = self.quantization.as_ref() {
            mlxcel_core::layers::validate_quantization_params(
                quantization.group_size,
                quantization.bits,
            )
            .map_err(|e| format!("OlmoHybrid config.json: {e}"))?;
        }
        Ok(())
    }

    /// `linear_num_key_heads * linear_key_head_dim`, or `None` when the product
    /// overflows `i32` or is zero.
    fn linear_key_width(&self) -> Option<usize> {
        self.linear_num_key_heads
            .checked_mul(self.linear_key_head_dim)
            .filter(|width| *width > 0 && i32::try_from(*width).is_ok())
    }

    /// `linear_num_value_heads * linear_value_head_dim`, or `None` when the
    /// product overflows `i32` or is zero.
    fn linear_value_width(&self) -> Option<usize> {
        self.linear_num_value_heads
            .checked_mul(self.linear_value_head_dim)
            .filter(|width| *width > 0 && i32::try_from(*width).is_ok())
    }
}

// Cache types.
/// Gated-delta state for one OLMo Hybrid linear-attention layer: three
/// convolution windows plus the f32 recurrent state.
pub struct OlmoDeltaCache {
    pub q_conv_state: Option<UniquePtr<MlxArray>>,
    pub k_conv_state: Option<UniquePtr<MlxArray>>,
    pub v_conv_state: Option<UniquePtr<MlxArray>>,
    pub ssm_state: Option<UniquePtr<MlxArray>>,
    pub offset: i32,
}

impl OlmoDeltaCache {
    pub fn new() -> Self {
        Self {
            q_conv_state: None,
            k_conv_state: None,
            v_conv_state: None,
            ssm_state: None,
            offset: 0,
        }
    }

    pub fn advance(&mut self, step: i32) {
        self.offset += step;
    }

    pub fn snapshot_into(&self, snapshot: &mut ModelStateSnapshot, prefix: &str) {
        let base = format!("{prefix}.linear");
        super::recurrent_snapshot::push_optional(
            snapshot,
            format!("{base}.q_conv_state"),
            &self.q_conv_state,
        );
        super::recurrent_snapshot::push_optional(
            snapshot,
            format!("{base}.k_conv_state"),
            &self.k_conv_state,
        );
        super::recurrent_snapshot::push_optional(
            snapshot,
            format!("{base}.v_conv_state"),
            &self.v_conv_state,
        );
        super::recurrent_snapshot::push_optional(
            snapshot,
            format!("{base}.ssm_state"),
            &self.ssm_state,
        );
    }

    pub fn restore_from(&mut self, snapshot: &ModelStateSnapshot, prefix: &str) {
        let base = format!("{prefix}.linear");
        self.q_conv_state =
            super::recurrent_snapshot::restore_optional(snapshot, format!("{base}.q_conv_state"));
        self.k_conv_state =
            super::recurrent_snapshot::restore_optional(snapshot, format!("{base}.k_conv_state"));
        self.v_conv_state =
            super::recurrent_snapshot::restore_optional(snapshot, format!("{base}.v_conv_state"));
        self.ssm_state =
            super::recurrent_snapshot::restore_optional(snapshot, format!("{base}.ssm_state"));
        self.offset = snapshot.token_len() as i32;
    }
}

impl Default for OlmoDeltaCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Mixed cache: recurrent state for linear layers, a `KVCache` for full ones.
pub enum OlmoHybridCache {
    Linear(OlmoDeltaCache),
    Full(KVCache),
}

impl OlmoHybridCache {
    pub fn offset(&self) -> i32 {
        match self {
            OlmoHybridCache::Linear(cache) => cache.offset,
            OlmoHybridCache::Full(kv) => kv.offset,
        }
    }

    pub fn snapshot_into(
        &self,
        snapshot: &mut ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        match self {
            OlmoHybridCache::Linear(cache) => {
                cache.snapshot_into(snapshot, prefix);
                Ok(())
            }
            OlmoHybridCache::Full(kv) => {
                super::hybrid_snapshot::snapshot_attention(kv, snapshot, prefix)
            }
        }
    }

    pub fn restore_from(
        &mut self,
        snapshot: &ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        match self {
            OlmoHybridCache::Linear(cache) => {
                cache.restore_from(snapshot, prefix);
                Ok(())
            }
            OlmoHybridCache::Full(kv) => {
                super::hybrid_snapshot::restore_attention(kv, snapshot, prefix)
            }
        }
    }

    /// Turn-boundary checkpoint tensors: the recurrent/convolution state,
    /// never the attention rows.
    pub fn is_checkpoint_tensor(name: &str) -> bool {
        super::hybrid_snapshot::is_checkpoint_tensor(name)
    }

    pub fn restore_from_checkpoint(
        &mut self,
        checkpoint: &ModelStateSnapshot,
        donor: &ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        let (keep, have) = super::hybrid_snapshot::checkpoint_lengths(checkpoint, donor, prefix)?;
        match self {
            OlmoHybridCache::Linear(_) => {
                super::hybrid_snapshot::require_checkpoint_fields(
                    checkpoint,
                    prefix,
                    ["q_conv_state", "k_conv_state", "v_conv_state", "ssm_state"],
                )?;
                self.restore_from(checkpoint, prefix)
            }
            OlmoHybridCache::Full(kv) => {
                super::hybrid_snapshot::restore_attention_from_donor(kv, donor, prefix, keep, have)
            }
        }
    }
}

// Linear attention (GatedDeltaNet).
struct OlmoGatedDeltaNet {
    num_k_heads: i32,
    num_v_heads: i32,
    head_k_dim: i32,
    head_v_dim: i32,
    key_dim: i32,
    value_dim: i32,
    conv_kernel_size: i32,
    allow_neg_eigval: bool,

    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    a_proj: UnifiedLinear,
    b_proj: UnifiedLinear,
    g_proj: UnifiedLinear,
    o_proj: UnifiedLinear,

    q_conv_weight: UniquePtr<MlxArray>,
    k_conv_weight: UniquePtr<MlxArray>,
    v_conv_weight: UniquePtr<MlxArray>,
    a_log: UniquePtr<MlxArray>,
    dt_bias: UniquePtr<MlxArray>,
    o_norm: RMSNormGated,
}

/// Depthwise causal convolution plus SiLU with a `kernel - 1` row state.
fn causal_conv_silu(
    x: &MlxArray,
    weight: &MlxArray,
    state: Option<&MlxArray>,
    kernel_size: i32,
    channels: i32,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let shape = mlxcel_core::array_shape(x);
    let b = shape[0];
    let n_keep = kernel_size - 1;
    let conv_input = match state {
        Some(state) => concatenate(state, x, 1),
        None => {
            let zeros = mlxcel_core::zeros(&[b, n_keep, channels], mlxcel_core::array_dtype(x));
            concatenate(&zeros, x, 1)
        }
    };
    let conv_out = mlxcel_core::conv1d(&conv_input, weight, 1, 0, 1, channels);
    let new_state = mlxcel_core::utils::materialized_state_tail(&conv_input, n_keep);
    (mlxcel_core::utils::silu(&conv_out), new_state)
}

impl OlmoGatedDeltaNet {
    fn forward(&self, x: &MlxArray, cache: &mut OlmoDeltaCache) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let s = shape[1];

        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        let (q, q_state) = causal_conv_silu(
            &q,
            &self.q_conv_weight,
            cache.q_conv_state.as_deref(),
            self.conv_kernel_size,
            self.key_dim,
        );
        let (k, k_state) = causal_conv_silu(
            &k,
            &self.k_conv_weight,
            cache.k_conv_state.as_deref(),
            self.conv_kernel_size,
            self.key_dim,
        );
        let (v, v_state) = causal_conv_silu(
            &v,
            &self.v_conv_weight,
            cache.v_conv_state.as_deref(),
            self.conv_kernel_size,
            self.value_dim,
        );
        cache.q_conv_state = Some(q_state);
        cache.k_conv_state = Some(k_state);
        cache.v_conv_state = Some(v_state);

        let q = mlxcel_core::reshape(&q, &[b, s, self.num_k_heads, self.head_k_dim]);
        let k = mlxcel_core::reshape(&k, &[b, s, self.num_k_heads, self.head_k_dim]);
        let v = mlxcel_core::reshape(&v, &[b, s, self.num_v_heads, self.head_v_dim]);

        let inv_scale = (self.head_k_dim as f32).powf(-0.5);
        let (q, k) = normalize_qk(&q, &k, inv_scale, QK_L2NORM_EPS);

        let a = self.a_proj.forward(x);
        let beta_b = self.b_proj.forward(x);
        let state = cache.ssm_state.as_deref().map(mlxcel_core::copy);

        let (out, new_state) = gated_delta_update_with_options(
            &q,
            &k,
            &v,
            &a,
            &beta_b,
            &self.a_log,
            &self.dt_bias,
            state.as_deref(),
            None,
            GatedDeltaOptions {
                lower_bound: None,
                beta_scale: if self.allow_neg_eigval { 2.0 } else { 1.0 },
                // The reference keeps the recurrent state in f32 while the
                // activations stay in the checkpoint dtype.
                preserve_precision: true,
            },
        );
        cache.ssm_state = Some(new_state);
        cache.advance(s);

        let gate = self.g_proj.forward(x);
        // gated_delta returns [B, S, Hv, Dv]; the gated norm runs per head.
        let rows = b * s * self.num_v_heads;
        let out = mlxcel_core::reshape(&out, &[rows, self.head_v_dim]);
        let gate = mlxcel_core::reshape(&gate, &[rows, self.head_v_dim]);
        let out = self.o_norm.forward(&out, Some(&gate));
        let out = mlxcel_core::reshape(&out, &[b, s, self.value_dim]);

        self.o_proj.forward(&out)
    }

    fn from_weights(
        weights: &WeightMap,
        config: &OlmoHybridConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();
        let linear = |name: &str| -> Result<UnifiedLinear, String> {
            UnifiedLinear::from_weights(weights, &format!("{prefix}.{name}"), group_size, bits)
        };

        let hidden = config.hidden_size;
        let key_width = config
            .linear_key_width()
            .ok_or_else(|| "OlmoHybrid: linear key width overflows i32".to_string())?;
        let value_width = config
            .linear_value_width()
            .ok_or_else(|| "OlmoHybrid: linear value width overflows i32".to_string())?;
        let kernel = config.linear_conv_kernel_dim;
        let value_heads = config.linear_num_value_heads;
        let head_v_dim = config.linear_value_head_dim;

        let q_proj = linear("q_proj")?;
        let k_proj = linear("k_proj")?;
        let v_proj = linear("v_proj")?;
        let a_proj = linear("a_proj")?;
        let b_proj = linear("b_proj")?;
        let g_proj = linear("g_proj")?;
        let o_proj = linear("o_proj")?;
        check_projection(&q_proj, &format!("{prefix}.q_proj"), hidden, key_width)?;
        check_projection(&k_proj, &format!("{prefix}.k_proj"), hidden, key_width)?;
        check_projection(&v_proj, &format!("{prefix}.v_proj"), hidden, value_width)?;
        check_projection(&a_proj, &format!("{prefix}.a_proj"), hidden, value_heads)?;
        check_projection(&b_proj, &format!("{prefix}.b_proj"), hidden, value_heads)?;
        check_projection(&g_proj, &format!("{prefix}.g_proj"), hidden, value_width)?;
        check_projection(&o_proj, &format!("{prefix}.o_proj"), value_width, hidden)?;

        let conv = |name: &str| -> Result<UniquePtr<MlxArray>, String> {
            weights
                .get(&format!("{prefix}.{name}.weight"))
                .map(|w| sanitize_conv_weight(w))
                .ok_or_else(|| format!("OlmoHybrid: missing {prefix}.{name}.weight"))
        };
        let q_conv_weight = conv("q_conv1d")?;
        let k_conv_weight = conv("k_conv1d")?;
        let v_conv_weight = conv("v_conv1d")?;
        check_conv_weight(
            &q_conv_weight,
            &format!("{prefix}.q_conv1d.weight"),
            key_width,
            kernel,
        )?;
        check_conv_weight(
            &k_conv_weight,
            &format!("{prefix}.k_conv1d.weight"),
            key_width,
            kernel,
        )?;
        check_conv_weight(
            &v_conv_weight,
            &format!("{prefix}.v_conv1d.weight"),
            value_width,
            kernel,
        )?;

        let raw = |name: &str| -> Result<UniquePtr<MlxArray>, String> {
            weights
                .get(&format!("{prefix}.{name}"))
                .map(|w| mlxcel_core::copy(w))
                .ok_or_else(|| format!("OlmoHybrid: missing {prefix}.{name}"))
        };
        let a_log = raw("A_log")?;
        let dt_bias = raw("dt_bias")?;
        check_one_dim(&a_log, &format!("{prefix}.A_log"), value_heads)?;
        check_one_dim(&dt_bias, &format!("{prefix}.dt_bias"), value_heads)?;
        let o_norm_weight = raw("o_norm.weight")?;
        check_one_dim(
            &o_norm_weight,
            &format!("{prefix}.o_norm.weight"),
            head_v_dim,
        )?;

        Ok(Self {
            num_k_heads: config.linear_num_key_heads as i32,
            num_v_heads: config.linear_num_value_heads as i32,
            head_k_dim: config.linear_key_head_dim as i32,
            head_v_dim: config.linear_value_head_dim as i32,
            key_dim: key_width as i32,
            value_dim: value_width as i32,
            conv_kernel_size: kernel as i32,
            allow_neg_eigval: config.linear_allow_neg_eigval,
            q_proj,
            k_proj,
            v_proj,
            a_proj,
            b_proj,
            g_proj,
            o_proj,
            q_conv_weight,
            k_conv_weight,
            v_conv_weight,
            a_log,
            dt_bias,
            o_norm: RMSNormGated::new(o_norm_weight, config.layer_norm_epsilon),
        })
    }
}

// Full attention (post-norm, full-width q/k norms, optional RoPE).
struct OlmoHybridAttention {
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
    /// `None` means NoPE: no rotation is applied at all.
    rope_base: Option<f32>,
}

impl OlmoHybridAttention {
    fn prefill_attention(&self) -> PrefillAttention {
        PrefillAttention::new(
            self.num_heads as usize,
            self.num_kv_heads as usize,
            self.head_dim as usize,
        )
    }

    fn forward(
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

        // The norms run over the full projection width, before the head split.
        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset;
        let (q, k) = if let Some(base) = self.rope_base {
            (
                mlxcel_core::fast_rope(&q, self.head_dim, false, base, 1.0, offset),
                mlxcel_core::fast_rope(&k, self.head_dim, false, base, 1.0, offset),
            )
        } else {
            (q, k)
        };

        let (cache_k, cache_v) = cache.update_and_fetch(k, v);
        let attn_out = if l > 1 && mask.is_some() {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            // SAFETY: the mask pointer is either null or points at a live array.
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q, &cache_k, &cache_v, self.scale, mask_ptr, 0.0, 0,
                )
            }
        } else if l > 1 {
            mlxcel_core::maskless_prefill_attention(&q, &cache_k, &cache_v, self.scale, 0)
        } else {
            mlxcel_core::causal_attention(&q, &cache_k, &cache_v, self.scale, 0.0, 0)
        };

        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);
        self.o_proj.forward(&attn_out)
    }

    fn from_weights(
        weights: &WeightMap,
        config: &OlmoHybridConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();
        let linear = |name: &str| -> Result<UnifiedLinear, String> {
            UnifiedLinear::from_weights(weights, &format!("{prefix}.{name}"), group_size, bits)
        };
        let hidden = config.hidden_size;
        let head_dim = config.head_dim();
        let q_width = config.num_attention_heads * head_dim;
        let kv_width = config.num_kv_heads() * head_dim;

        let q_proj = linear("q_proj")?;
        let k_proj = linear("k_proj")?;
        let v_proj = linear("v_proj")?;
        let o_proj = linear("o_proj")?;
        check_projection(&q_proj, &format!("{prefix}.q_proj"), hidden, q_width)?;
        check_projection(&k_proj, &format!("{prefix}.k_proj"), hidden, kv_width)?;
        check_projection(&v_proj, &format!("{prefix}.v_proj"), hidden, kv_width)?;
        check_projection(&o_proj, &format!("{prefix}.o_proj"), q_width, hidden)?;

        let norm = |name: &str| -> Result<RMSNorm, String> {
            weights
                .get(&format!("{prefix}.{name}.weight"))
                .map(|w| RMSNorm::new(mlxcel_core::copy(w), config.rms_norm_eps))
                .ok_or_else(|| format!("OlmoHybrid: missing {prefix}.{name}.weight"))
        };
        let q_norm = norm("q_norm")?;
        let k_norm = norm("k_norm")?;
        check_one_dim(&q_norm.weight, &format!("{prefix}.q_norm.weight"), q_width)?;
        check_one_dim(&k_norm.weight, &format!("{prefix}.k_norm.weight"), kv_width)?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads: config.num_attention_heads as i32,
            num_kv_heads: config.num_kv_heads() as i32,
            head_dim: head_dim as i32,
            scale: (head_dim as f32).powf(-0.5),
            rope_base: config.resolve_rope_theta(),
        })
    }
}

// SwiGLU MLP.
struct OlmoMlp {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl OlmoMlp {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }

    fn from_weights(
        weights: &WeightMap,
        config: &OlmoHybridConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();
        let linear = |name: &str| -> Result<UnifiedLinear, String> {
            UnifiedLinear::from_weights(weights, &format!("{prefix}.{name}"), group_size, bits)
        };
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let gate_proj = linear("gate_proj")?;
        let up_proj = linear("up_proj")?;
        let down_proj = linear("down_proj")?;
        check_projection(
            &gate_proj,
            &format!("{prefix}.gate_proj"),
            hidden,
            intermediate,
        )?;
        check_projection(&up_proj, &format!("{prefix}.up_proj"), hidden, intermediate)?;
        check_projection(
            &down_proj,
            &format!("{prefix}.down_proj"),
            intermediate,
            hidden,
        )?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }
}

enum OlmoAttention {
    Linear(OlmoGatedDeltaNet),
    Full(OlmoHybridAttention),
}

struct OlmoHybridDecoderLayer {
    is_linear: bool,
    attention: OlmoAttention,
    mlp: OlmoMlp,
    /// Linear layers only.
    input_layernorm: Option<RMSNorm>,
    post_attention_layernorm: RMSNorm,
    /// Full layers only.
    post_feedforward_layernorm: Option<RMSNorm>,
}

impl OlmoHybridDecoderLayer {
    fn forward_linear(
        &self,
        x: &MlxArray,
        attn: &OlmoGatedDeltaNet,
        delta: &mut OlmoDeltaCache,
    ) -> UniquePtr<MlxArray> {
        let norm = self
            .input_layernorm
            .as_ref()
            .expect("OlmoHybrid linear layer has an input norm");
        let h = mlxcel_core::add(x, &attn.forward(&norm.forward(x), delta));
        let mlp = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
        mlxcel_core::add(&h, &mlp)
    }

    fn forward_full(
        &self,
        x: &MlxArray,
        attn: &OlmoHybridAttention,
        kv: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Post-norm: h = x + norm(attn(x)); out = h + norm(mlp(h)).
        let r = attn.forward(x, kv, mask);
        let h = mlxcel_core::add(x, &self.post_attention_layernorm.forward(&r));
        let mlp = self.mlp.forward(&h);
        let norm = self
            .post_feedforward_layernorm
            .as_ref()
            .expect("OlmoHybrid full layer has a post-feedforward norm");
        mlxcel_core::add(&h, &norm.forward(&mlp))
    }

    fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut OlmoHybridCache,
    ) -> UniquePtr<MlxArray> {
        match (&self.attention, cache) {
            (OlmoAttention::Linear(attn), OlmoHybridCache::Linear(delta)) => {
                self.forward_linear(x, attn, delta)
            }
            (OlmoAttention::Linear(attn), _) => {
                let mut delta = OlmoDeltaCache::new();
                self.forward_linear(x, attn, &mut delta)
            }
            (OlmoAttention::Full(attn), OlmoHybridCache::Full(kv)) => {
                self.forward_full(x, attn, kv, mask)
            }
            (OlmoAttention::Full(attn), _) => {
                let mut kv = KVCache::new();
                self.forward_full(x, attn, &mut kv, mask)
            }
        }
    }
}

// Model.
pub struct OlmoHybridModel {
    pub embed_tokens: UnifiedEmbedding,
    layers: Vec<OlmoHybridDecoderLayer>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    pub tie_word_embeddings: bool,
    /// True for linear-attention layers.
    layer_is_linear: Vec<bool>,
    full_attention_idx: Option<usize>,
    sequence_state: ModelOwnedSequenceState<OlmoHybridCache>,
    kv_cache_layer_modes: KvCacheLayerModes,
    eos_token_ids: Vec<i32>,
}

impl OlmoHybridModel {
    /// Forward over the model-owned fallback state.
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [OlmoHybridCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_at(input_ids, caches, mask, None)
    }

    fn forward_at(
        &self,
        input_ids: &MlxArray,
        caches: &mut [OlmoHybridCache],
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
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    fn make_internal_caches_with_modes(&self, modes: &KvCacheLayerModes) -> Vec<OlmoHybridCache> {
        (0..self.layers.len())
            .map(|idx| {
                if self.layer_is_linear[idx] {
                    OlmoHybridCache::Linear(OlmoDeltaCache::new())
                } else {
                    OlmoHybridCache::Full(KVCache::new_with_mode(modes.mode_for_layer(idx)))
                }
            })
            .collect()
    }

    fn make_internal_caches(&self) -> Vec<OlmoHybridCache> {
        self.make_internal_caches_with_modes(&self.kv_cache_layer_modes)
    }

    /// Causal prefill mask from the first full-attention layer's geometry and
    /// live offset. `None` for a single token or a model without full layers.
    fn prefill_mask(
        &self,
        caches: &[OlmoHybridCache],
        seq_len: i32,
        batch: i32,
    ) -> Option<UniquePtr<MlxArray>> {
        let idx = self.full_attention_idx?;
        if seq_len <= 1 {
            return None;
        }
        let offset = match caches.get(idx) {
            Some(OlmoHybridCache::Full(kv)) => kv.offset,
            _ => 0,
        };
        let attention = match &self.layers.get(idx)?.attention {
            OlmoAttention::Full(attn) => attn.prefill_attention(),
            OlmoAttention::Linear(_) => return None,
        };
        let dtype = mlxcel_core::array_dtype(&self.norm.weight);
        prefill_causal_mask(seq_len, offset, batch, attention, dtype)
    }

    fn forward_for_sequence_at(
        &self,
        input: &MlxArray,
        seq_id: Option<SequenceId>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input);
        let seq_len = shape[1];
        let batch = shape[0];
        self.sequence_state.with_or_create_sequence_state(
            seq_id,
            || self.make_internal_caches(),
            |caches| {
                let mask = self.prefill_mask(caches, seq_len, batch);
                self.forward_at(input, caches, mask.as_deref(), last_pos)
            },
        )
    }

    fn validate_batch_cache_layout(&self, rows: &[Vec<OlmoHybridCache>]) {
        for (row_idx, row) in rows.iter().enumerate() {
            assert_eq!(
                row.len(),
                self.layers.len(),
                "OlmoHybrid batched decode cache count mismatch for row {row_idx}"
            );
            for (layer_idx, cache) in row.iter().enumerate() {
                assert!(
                    matches!(
                        (cache, self.layer_is_linear[layer_idx]),
                        (OlmoHybridCache::Linear(_), true) | (OlmoHybridCache::Full(_), false)
                    ),
                    "OlmoHybrid batched decode cache kind mismatch for row {row_idx}, layer {layer_idx}"
                );
            }
        }
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, OlmoHybridConfig), String> {
        let model_dir = model_dir.as_ref();
        tracing::info!("[OlmoHybrid] Loading config...");
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let config: OlmoHybridConfig = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        config.validate()?;
        config.validate_layer_types()?;

        let linear = config
            .resolved_layer_types()
            .iter()
            .filter(|kind| kind.as_str() == "linear_attention")
            .count();
        tracing::info!(
            "[OlmoHybrid] Config loaded: {} layers ({} linear attention, {} full attention, rope_theta {:?})",
            config.num_hidden_layers,
            linear,
            config.num_hidden_layers - linear,
            config.resolve_rope_theta()
        );

        tracing::info!("[OlmoHybrid] Loading weights...");
        let weights = crate::models::load_text_weights(model_dir, None)?;
        let weights = Self::sanitize_weights(weights, &config)?;
        let model = Self::from_weights(&weights, &config)?;
        tracing::info!("[OlmoHybrid] Model loaded successfully");
        Ok((model, config))
    }

    fn sanitize_weights(
        weights: WeightMap,
        config: &OlmoHybridConfig,
    ) -> Result<WeightMap, String> {
        let mut weights = weights;
        if config.tie_word_embeddings {
            weights.remove("lm_head.weight");
        }
        if weights
            .keys()
            .any(|k| k.contains(".feedforward_layer_norm."))
        {
            weights = Self::undo_transformers5_save(weights, config)?;
        }
        let mut sanitized = WeightMap::new();
        for (name, weight) in weights {
            let weight = if name.ends_with("conv1d.weight") {
                sanitize_conv_weight(&weight)
            } else {
                weight
            };
            sanitized.insert(name, weight);
        }
        Ok(sanitized)
    }

    /// Undo transformers 5's norm renames and its fused q/k/v convolution.
    fn undo_transformers5_save(
        weights: WeightMap,
        config: &OlmoHybridConfig,
    ) -> Result<WeightMap, String> {
        let mut renamed = WeightMap::new();
        for (name, weight) in weights {
            let name = name
                .replace(".attention_layer_norm.", ".input_layernorm.")
                .replace(".feedforward_layer_norm.", ".post_attention_layernorm.");
            renamed.insert(name, weight);
        }
        let key_width = config
            .linear_key_width()
            .ok_or_else(|| "OlmoHybrid: linear key width overflows i32".to_string())?;
        let value_width = config
            .linear_value_width()
            .ok_or_else(|| "OlmoHybrid: linear value width overflows i32".to_string())?;
        let kernel = config.linear_conv_kernel_dim;
        for (i, kind) in config.resolved_layer_types().iter().enumerate() {
            if kind != "linear_attention" {
                continue;
            }
            let names =
                ["q", "k", "v"].map(|p| format!("model.layers.{i}.linear_attn.{p}_conv1d.weight"));
            let name = |idx: usize| -> Result<UniquePtr<MlxArray>, String> {
                renamed
                    .get(&names[idx])
                    .map(|w| mlxcel_core::copy(w))
                    .ok_or_else(|| format!("OlmoHybrid: missing {}", names[idx]))
            };
            let q = name(0)?;
            let k = name(1)?;
            let v = name(2)?;
            // Validate each source conv before the slice below, so a hostile layout cannot
            // index past the fused rows or silently relabel one projection as another.
            check_split_conv(&q, &names[0], key_width, kernel)?;
            check_split_conv(&k, &names[1], key_width, kernel)?;
            check_split_conv(&v, &names[2], value_width, kernel)?;
            let fused = concatenate(&concatenate(&q, &k, 0), &v, 0);
            let shape = mlxcel_core::array_shape(&fused);
            let expected_rows = key_width + key_width + value_width;
            if shape.len() != 3 || !dim_eq(shape[0], expected_rows) {
                return Err(format!(
                    "OlmoHybrid: fused conv for layer {i} is {shape:?}, but the config expects \
                     {expected_rows} rows; the split would index past the tensor or relabel \
                     channels"
                ));
            }
            let key_i = key_width as i32;
            let parts = [
                mlxcel_core::slice(&fused, &[0, 0, 0], &[key_i, shape[1], shape[2]]),
                mlxcel_core::slice(&fused, &[key_i, 0, 0], &[2 * key_i, shape[1], shape[2]]),
                mlxcel_core::slice(&fused, &[2 * key_i, 0, 0], &[shape[0], shape[1], shape[2]]),
            ];
            for (name, part) in names.into_iter().zip(parts) {
                renamed.insert(name, part);
            }
        }
        Ok(renamed)
    }

    pub fn from_weights(weights: &WeightMap, config: &OlmoHybridConfig) -> Result<Self, String> {
        config.validate()?;
        config.validate_layer_types()?;
        let layer_types = config.resolved_layer_types();
        let group_size = config.group_size();
        let bits = config.bits();

        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;
        validate_embedding_table(
            &embed_tokens,
            "model.embed_tokens",
            config.vocab_size,
            "vocab_size",
            config.hidden_size,
            "hidden_size",
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for (i, kind) in layer_types.iter().enumerate() {
            let prefix = format!("model.layers.{i}");
            let is_linear = kind.as_str() == "linear_attention";
            let attention = if is_linear {
                OlmoAttention::Linear(OlmoGatedDeltaNet::from_weights(
                    weights,
                    config,
                    &format!("{prefix}.linear_attn"),
                )?)
            } else {
                OlmoAttention::Full(OlmoHybridAttention::from_weights(
                    weights,
                    config,
                    &format!("{prefix}.self_attn"),
                )?)
            };
            let weight = |name: &str| -> Result<UniquePtr<MlxArray>, String> {
                weights
                    .get(&format!("{prefix}.{name}"))
                    .map(|w| mlxcel_core::copy(w))
                    .ok_or_else(|| format!("OlmoHybrid: missing {prefix}.{name}"))
            };
            let input_layernorm = if is_linear {
                Some(RMSNorm::new(
                    weight("input_layernorm.weight")?,
                    config.rms_norm_eps,
                ))
            } else {
                None
            };
            let post_feedforward_layernorm = if is_linear {
                None
            } else {
                Some(RMSNorm::new(
                    weight("post_feedforward_layernorm.weight")?,
                    config.rms_norm_eps,
                ))
            };
            layers.push(OlmoHybridDecoderLayer {
                is_linear,
                attention,
                mlp: OlmoMlp::from_weights(weights, config, &format!("{prefix}.mlp"))?,
                input_layernorm,
                post_attention_layernorm: RMSNorm::new(
                    weight("post_attention_layernorm.weight")?,
                    config.rms_norm_eps,
                ),
                post_feedforward_layernorm,
            });
        }

        let norm_weight = weights
            .get("model.norm.weight")
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| "OlmoHybrid: missing model.norm.weight".to_string())?;
        check_one_dim(&norm_weight, "model.norm.weight", config.hidden_size)?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            let head = UnifiedLinear::from_weights(weights, "lm_head", group_size, bits)?;
            check_projection(&head, "lm_head", config.hidden_size, config.vocab_size)?;
            Some(head)
        };

        let layer_is_linear: Vec<bool> = layer_types
            .iter()
            .map(|kind| kind.as_str() == "linear_attention")
            .collect();
        let full_attention_idx = layer_is_linear.iter().position(|linear| !linear);
        let internal_caches = (0..layers.len())
            .map(|idx| {
                if layer_is_linear[idx] {
                    OlmoHybridCache::Linear(OlmoDeltaCache::new())
                } else {
                    OlmoHybridCache::Full(KVCache::new())
                }
            })
            .collect::<Vec<_>>();

        Ok(Self {
            embed_tokens,
            layers,
            norm: RMSNorm::new(norm_weight, config.rms_norm_eps),
            lm_head,
            tie_word_embeddings: config.tie_word_embeddings,
            layer_is_linear,
            full_attention_idx,
            sequence_state: ModelOwnedSequenceState::new(internal_caches),
            kv_cache_layer_modes: KvCacheLayerModes::new(),
            eos_token_ids: config.eos_token_ids(),
        })
    }
}

/// Check a loaded projection's input and output widths against the
/// config-derived extents.
///
/// A matmul whose inner dimensions disagree, or a reshape or residual add whose
/// outer width disagrees, throws inside MLX. Those calls cross the cxx bridge as
/// `UniquePtr<MlxArray>` rather than `Result`, so the throw is an uncatchable
/// abort at the first forward pass, not a load error.
fn check_projection(
    layer: &UnifiedLinear,
    label: &str,
    in_features: usize,
    out_features: usize,
) -> Result<(), String> {
    layer.check_input_width(label, in_features)?;
    let shape = match layer {
        UnifiedLinear::Regular(linear) => mlxcel_core::array_shape(&linear.weight),
        UnifiedLinear::Quantized { weight, .. }
        | UnifiedLinear::HadamardQuantized { weight, .. } => {
            mlxcel_core::array_shape(&weight.weight)
        }
    };
    let out = shape.first().copied();
    if !out.is_some_and(|width| dim_eq(width, out_features)) {
        return Err(format!(
            "{label}.weight: shape {shape:?} has an output width of {}, but the config-derived \
             width is {out_features}; the projection output is reshaped or added against that \
             width, and a mismatch throws inside MLX at the first forward pass, which crosses the \
             cxx bridge as an uncatchable abort rather than a load error",
            out.map_or_else(|| "unknown".to_string(), |width| width.to_string())
        ));
    }
    Ok(())
}

/// Check a depthwise conv weight against its channel count and kernel after the
/// `[C, 1, K]` -> `[C, K, 1]` transpose.
fn check_conv_weight(
    weight: &MlxArray,
    name: &str,
    channels: usize,
    kernel: usize,
) -> Result<(), String> {
    let shape = mlxcel_core::array_shape(weight);
    if !matches!(shape.as_slice(), [c, k, 1] if dim_eq(*c, channels) && dim_eq(*k, kernel)) {
        return Err(format!(
            "{name}: shape {shape:?} must be [{channels}, {kernel}, 1] after the depthwise \
             transpose. A kernel different from linear_conv_kernel_dim desynchronizes the carried \
             state and the conv output length, and a channel count different from heads * head_dim \
             makes the grouped conv throw; both cross the cxx bridge as an uncatchable abort at \
             the first forward pass"
        ));
    }
    Ok(())
}

/// Check a 1-D parameter's length against the config-derived extent.
fn check_one_dim(param: &MlxArray, name: &str, expected: usize) -> Result<(), String> {
    let shape = mlxcel_core::array_shape(param);
    if shape.len() != 1 || !dim_eq(shape[0], expected) {
        return Err(format!(
            "{name}: shape {shape:?} must be a 1-D [{expected}] parameter; it broadcasts against \
             a config-derived width in the forward, and a mismatch throws inside MLX at the first \
             forward pass rather than a load error"
        ));
    }
    Ok(())
}

/// Validate one source q/k/v conv before the transformers-5 fused split: rank 3,
/// `channels` rows, and `kernel` taps across the last two axes.
fn check_split_conv(
    weight: &MlxArray,
    name: &str,
    channels: usize,
    kernel: usize,
) -> Result<(), String> {
    let shape = mlxcel_core::array_shape(weight);
    let taps = match shape.as_slice() {
        [c, a, b] if dim_eq(*c, channels) => i64::from(*a) * i64::from(*b),
        _ => {
            return Err(format!(
                "{name}: shape {shape:?} must be [{channels}, 1, {kernel}] (or the already-MLX \
                 [{channels}, {kernel}, 1]) before the fused-conv split"
            ));
        }
    };
    if taps != kernel as i64 {
        return Err(format!(
            "{name}: shape {shape:?} carries {taps} taps but linear_conv_kernel_dim is {kernel}"
        ));
    }
    Ok(())
}

/// Transpose a checkpoint `[C, 1, K]` depthwise conv weight to `[C, K, 1]`.
fn sanitize_conv_weight(weight: &MlxArray) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(weight);
    if shape.len() == 3 && shape[2] != 1 {
        mlxcel_core::swap_axes(weight, -1, -2)
    } else {
        mlxcel_core::copy(weight)
    }
}

// LanguageModel trait implementation.
impl LanguageModel for OlmoHybridModel {
    fn forward(
        &self,
        input: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence_at(input, None, None)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence_at(input_ids, seq_id, None)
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
        // Text-only: no embeddings path to mirror.
        if input_embeddings.is_some() {
            return None;
        }
        Some(self.forward_for_sequence_at(input_ids, seq_id, Some(last_pos)))
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        _input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence_at(input_ids, seq_id, None)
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
                        OlmoHybridCache::Full(kv) => kv.live_len().max(0) as usize,
                        OlmoHybridCache::Linear(_) => 0,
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

    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        self.kv_cache_layer_modes
            .storage_modes(|layer_idx| match self.layers.get(layer_idx) {
                Some(layer) if !layer.is_linear => LayerStateKind::Full,
                _ => LayerStateKind::None,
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
    ) -> Option<ModelStateSnapshot> {
        self.sequence_state
            .with_sequence_state_ref(seq_id, |state| {
                let mut snapshot = ModelStateSnapshot::new("olmo_hybrid", token_len);
                for (idx, cache) in state.iter().enumerate() {
                    if let Err(err) = cache.snapshot_into(&mut snapshot, &format!("layer{idx}")) {
                        tracing::warn!("OlmoHybrid prompt-cache snapshot skipped: {err}");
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
        snapshot: &ModelStateSnapshot,
    ) -> Result<(), String> {
        if snapshot.family() != "olmo_hybrid" {
            return Err(format!(
                "cannot restore {} snapshot into olmo_hybrid",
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

    fn state_checkpoint_from_snapshot(
        &self,
        snapshot: &ModelStateSnapshot,
    ) -> Option<ModelStateSnapshot> {
        (snapshot.family() == "olmo_hybrid")
            .then(|| snapshot.subset(OlmoHybridCache::is_checkpoint_tensor))
    }

    fn restore_sequence_state_from_checkpoint(
        &self,
        seq_id: SequenceId,
        checkpoint: &ModelStateSnapshot,
        donor: &ModelStateSnapshot,
    ) -> Result<(), String> {
        if checkpoint.family() != "olmo_hybrid" || donor.family() != "olmo_hybrid" {
            return Err(format!(
                "cannot restore a {} checkpoint over a {} snapshot into olmo_hybrid",
                checkpoint.family(),
                donor.family()
            ));
        }
        let mut state = self.make_internal_caches();
        for (idx, cache) in state.iter_mut().enumerate() {
            cache.restore_from_checkpoint(checkpoint, donor, &format!("layer{idx}"))?;
        }
        self.sequence_state.replace_sequence_state(seq_id, state);
        Ok(())
    }

    fn make_caches(&self) -> Vec<KVCache> {
        // Placeholders: the real caches are model-owned and heterogeneous.
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::PerRowFallback
    }

    fn supports_padded_prefill(&self) -> bool {
        false
    }

    fn supports_maskless_padded_prefill(&self) -> bool {
        false
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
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
        assert_eq!(shape.len(), 2, "OlmoHybrid batched input must be rank 2");
        assert_eq!(
            shape[0] as usize,
            batch_caches.len(),
            "OlmoHybrid input/cache row mismatch"
        );
        if let Some(ids) = seq_ids {
            assert_eq!(
                ids.len(),
                batch_caches.len(),
                "OlmoHybrid requires one sequence id per batch row"
            );
        }
        route_batched_decode_with_ids(self, input_ids, seq_ids, batch_caches, |_| {
            let ids = seq_ids.expect("OlmoHybrid model-owned batched decode requires sequence ids");
            self.sequence_state
                .validate_sequence_states(ids)
                .unwrap_or_else(|err| panic!("OlmoHybrid batched decode: {err}"));
            self.sequence_state
                .with_batched_sequence_states(ids, |rows| {
                    self.validate_batch_cache_layout(rows);
                    let seq_len = shape[1];
                    let outputs: Vec<_> = rows
                        .iter_mut()
                        .enumerate()
                        .map(|(row, state)| {
                            let input = mlxcel_core::slice(
                                input_ids,
                                &[row as i32, 0],
                                &[row as i32 + 1, seq_len],
                            );
                            let mask = self.prefill_mask(state, seq_len, 1);
                            self.forward_at(&input, state, mask.as_deref(), None)
                        })
                        .collect();
                    mlxcel_core::concatenate_many(
                        &outputs.iter().map(|output| &**output).collect::<Vec<_>>(),
                        0,
                    )
                })
                .unwrap_or_else(|err| panic!("OlmoHybrid batched decode: {err}"))
        })
    }
}

#[cfg(test)]
#[path = "olmo_hybrid_tests.rs"]
mod tests;
