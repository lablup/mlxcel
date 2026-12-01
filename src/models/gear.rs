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

//! Gear (`model_type: gear`, `GearForCausalLM`) text decoder.
//!
//! Port of ml-explore/mlx-lm#1648 (`mlx_lm/models/gear/`). Gear is a
//! Gemma-style decoder whose `layer_types` interleave three layer kinds:
//! `full_attention`, `sliding_attention` and `conv_mixer`. Attention layers
//! optionally softcap their logits; `conv_mixer` layers replace attention with
//! a gated short depthwise convolution over keys and values
//! (`ConvKVGatedMixer`).
//!
//! Every norm uses the Gemma `(1 + weight)` convention
//! ([`GemmaRMSNorm`]). Attention reuses the shared softcapped/GQA SDPA and
//! RoPE helpers; the conv mixer reuses `conv1d` plus the carried-state tail.
//!
//! **No public checkpoint exists.** This port is validated on synthetic
//! weights only; it has never run against a real Gear checkpoint.
//!
//! The per-layer state is heterogeneous (dense KV, rotating KV, or a pair of
//! conv tails), so the model owns its mixed cache through
//! [`ModelOwnedSequenceState`] like LFM2. Batched decode is not implemented.

use std::collections::HashMap;
use std::path::Path;

use mlxcel_core::cache::{CachePool, KVCacheMode, LayerStateKind, SequenceId, SequenceStateLayout};
use mlxcel_core::generate::{LanguageModel, select_row};
use mlxcel_core::layers::{
    GemmaRMSNorm, KVCache, RotatingKVCache, UnifiedEmbedding, UnifiedLinear, attention_from_ptr,
};
use mlxcel_core::utils::{
    PrefillAttention, SlidingPrefillKeys, materialized_state_tail, prefill_causal_mask,
    prefill_sliding_window_mask,
};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;

use super::model_owned::{KvCacheLayerModes, ModelOwnedSequenceState};
use super::rope_utils::{RopeScalingKind, RopeScalingSpec};

// Configuration.

#[derive(Debug, Clone, Deserialize)]
pub struct ModelArgs {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,

    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,

    #[serde(default = "default_hidden_activation")]
    pub hidden_activation: String,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub query_pre_attn_scalar: Option<f32>,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: i32,
    #[serde(default = "default_conv_l_cache", rename = "conv_L_cache")]
    pub conv_l_cache: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rope_local_base_freq")]
    pub rope_local_base_freq: f32,
    #[serde(default)]
    pub rope_scaling: Option<HashMap<String, serde_json::Value>>,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
    #[serde(default)]
    pub attn_logit_softcapping: Option<f32>,
    #[serde(default)]
    pub use_bidirectional_attention: bool,

    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub quantization: Option<Quantization>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

fn default_hidden_activation() -> String {
    "gelu_pytorch_tanh".to_string()
}

fn default_sliding_window() -> i32 {
    512
}

fn default_conv_l_cache() -> usize {
    3
}

fn default_rope_theta() -> f32 {
    1_000_000.0
}

fn default_rope_local_base_freq() -> f32 {
    10_000.0
}

fn default_tie_word_embeddings() -> bool {
    true
}

impl ModelArgs {
    pub fn num_key_value_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn query_pre_attn_scalar(&self) -> f32 {
        self.query_pre_attn_scalar.unwrap_or(self.head_dim as f32)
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

    /// The `layer_types` list, defaulted to all full attention and validated
    /// against `num_hidden_layers`. Unknown strings are a load error: the
    /// reference treats them inconsistently (non-sliding in one branch, conv
    /// in another), which is a config bug rather than a mode to support.
    pub fn resolved_layer_types(&self) -> Result<Vec<String>, String> {
        match &self.layer_types {
            None => Ok(vec!["full_attention".to_string(); self.num_hidden_layers]),
            Some(types) => {
                if types.len() != self.num_hidden_layers {
                    return Err(format!(
                        "Gear config: expected {} layer types, got {}",
                        self.num_hidden_layers,
                        types.len()
                    ));
                }
                for layer_type in types {
                    if !matches!(
                        layer_type.as_str(),
                        "full_attention" | "sliding_attention" | "conv_mixer"
                    ) {
                        return Err(format!(
                            "Gear config: unknown layer type `{layer_type}`; expected \
                             `full_attention`, `sliding_attention` or `conv_mixer`"
                        ));
                    }
                }
                Ok(types.clone())
            }
        }
    }

    /// Configuration checks that must fail at load, not at the first forward.
    pub fn validate(&self) -> Result<(), String> {
        if self.use_bidirectional_attention {
            return Err("Gear bidirectional attention is not supported".to_string());
        }
        if self.num_attention_heads == 0 || self.head_dim == 0 {
            return Err("Gear config: attention heads and head_dim must be non-zero".to_string());
        }
        let kv_heads = self.num_key_value_heads();
        if kv_heads == 0 {
            return Err("Gear config: num_key_value_heads must be non-zero".to_string());
        }
        if !self.num_attention_heads.is_multiple_of(kv_heads) {
            return Err(format!(
                "Gear config: num_attention_heads ({}) must be a multiple of \
                 num_key_value_heads ({kv_heads})",
                self.num_attention_heads
            ));
        }
        if self.conv_l_cache < 1 {
            return Err("Gear config: conv_L_cache must be at least 1".to_string());
        }
        let layer_types = self.resolved_layer_types()?;
        if layer_types.iter().any(|t| t == "sliding_attention") && self.sliding_window <= 0 {
            return Err(format!(
                "Gear config: sliding_window must be positive, got {}",
                self.sliding_window
            ));
        }
        Ok(())
    }
}

// RoPE.

/// One attention layer's resolved RoPE: a base, an optional precomputed
/// frequency table and, for YaRN, the magnitude multiplier applied before the
/// rotation.
pub(crate) struct GearRope {
    dims: i32,
    base: f32,
    scale: f32,
    mscale: f32,
    freqs: Option<UniquePtr<MlxArray>>,
}

impl GearRope {
    /// `kind` is already a per-layer handle ([`RopeScalingKind::duplicate`]),
    /// so its table is moved in rather than copied a second time.
    pub(crate) fn new(kind: RopeScalingKind, dims: i32, base: f32) -> Self {
        let scale = kind.scale();
        let mscale = kind.attn_scale();
        let freqs = match kind {
            RopeScalingKind::Llama3 { freqs } | RopeScalingKind::Yarn { freqs, .. } => Some(freqs),
            RopeScalingKind::Default | RopeScalingKind::Linear { .. } => None,
        };
        Self {
            dims,
            base,
            scale,
            mscale,
            freqs,
        }
    }

    /// The plain-rotation base this layer would use (unused when the scheme
    /// supplies a frequency table). Exposed for the per-layer base test.
    #[cfg(test)]
    fn base(&self) -> f32 {
        self.base
    }

    fn apply(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offset: i32,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self.freqs.as_ref() {
            Some(freqs) => {
                let (q, k): (UniquePtr<MlxArray>, UniquePtr<MlxArray>) =
                    if (self.mscale - 1.0).abs() > 1e-6 {
                        (
                            mlxcel_core::multiply_scalar(q, self.mscale),
                            mlxcel_core::multiply_scalar(k, self.mscale),
                        )
                    } else {
                        (mlxcel_core::copy(q), mlxcel_core::copy(k))
                    };
                (
                    mlxcel_core::fast_rope_with_freqs(
                        &q, self.dims, false, self.scale, offset, freqs,
                    ),
                    mlxcel_core::fast_rope_with_freqs(
                        &k, self.dims, false, self.scale, offset, freqs,
                    ),
                )
            }
            None => (
                mlxcel_core::fast_rope(q, self.dims, false, self.base, self.scale, offset),
                mlxcel_core::fast_rope(k, self.dims, false, self.base, self.scale, offset),
            ),
        }
    }
}

// Attention (GQA, per-head Q/K norm before RoPE, optional logit softcap).

pub(crate) struct GearAttention {
    pub(crate) q_proj: UnifiedLinear,
    pub(crate) k_proj: UnifiedLinear,
    pub(crate) v_proj: UnifiedLinear,
    pub(crate) o_proj: UnifiedLinear,
    pub(crate) q_norm: GemmaRMSNorm,
    pub(crate) k_norm: GemmaRMSNorm,
    pub(crate) num_heads: i32,
    pub(crate) num_kv_heads: i32,
    pub(crate) head_dim: i32,
    pub(crate) scale: f32,
    pub(crate) softcap: f32,
    /// `0` on a full-attention layer, `sliding_window` on a sliding layer.
    window: i32,
    rope: GearRope,
}

impl GearAttention {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        window: i32,
        rope: GearRope,
    ) -> Result<Self, String> {
        let gs = args.group_size();
        let bits = args.bits();
        let head_dim = args.head_dim as i32;
        Ok(Self {
            q_proj: UnifiedLinear::from_weights(weights, &format!("{prefix}.q_proj"), gs, bits)?,
            k_proj: UnifiedLinear::from_weights(weights, &format!("{prefix}.k_proj"), gs, bits)?,
            v_proj: UnifiedLinear::from_weights(weights, &format!("{prefix}.v_proj"), gs, bits)?,
            o_proj: UnifiedLinear::from_weights(weights, &format!("{prefix}.o_proj"), gs, bits)?,
            q_norm: GemmaRMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.q_norm.weight"))?,
                args.rms_norm_eps,
            ),
            k_norm: GemmaRMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.k_norm.weight"))?,
                args.rms_norm_eps,
            ),
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_key_value_heads() as i32,
            head_dim,
            scale: args.query_pre_attn_scalar().powf(-0.5),
            softcap: args.attn_logit_softcapping.unwrap_or(0.0),
            window,
            rope,
        })
    }

    /// Projections, per-head norms and RoPE for `x`, in `[B, H, L, D]` layout.
    /// Shared with the softcap unit test so the reference sees the same
    /// pre-attention tensors.
    pub(crate) fn project_and_rope(
        &self,
        x: &MlxArray,
        offset: i32,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);

        let q = mlxcel_core::reshape(
            &self.q_proj.forward(x),
            &[b, l, self.num_heads, self.head_dim],
        );
        let k = mlxcel_core::reshape(
            &self.k_proj.forward(x),
            &[b, l, self.num_kv_heads, self.head_dim],
        );
        let v = mlxcel_core::reshape(
            &self.v_proj.forward(x),
            &[b, l, self.num_kv_heads, self.head_dim],
        );

        // Per-head norm over head_dim before the transpose and RoPE.
        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let (q, k) = self.rope.apply(&q, &k, offset);
        (q, k, v)
    }

    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        cache: &mut GearLayerCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let offset = cache.offset();

        let (q, k, v) = self.project_and_rope(x, offset);
        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        // A caller mask (never present on the decode path) carries the
        // sliding band, so the masked call passes `window = 0`.
        //
        // A maskless multi-token prefill is a forward whose model left the
        // band to MLX (`prefill_sliding_window_mask` returned `None`). That
        // contract asks the layer to run `maskless_prefill_attention`, which
        // passes the window only once the keys outgrow it: while `k_len <=
        // window` the band is plain bottom-right causal and MLX fuses causal
        // mode, so passing the window here would build a windowed mask in
        // every sliding layer instead. The float `q_len == 1` decode keeps
        // `causal_attention`'s own single-query window slice.
        let attn_out = match mask {
            Some(m) => unsafe {
                attention_from_ptr(
                    &q,
                    &cache_k,
                    &cache_v,
                    self.scale,
                    m as *const _,
                    self.softcap,
                    0,
                )
            },
            None => {
                let k_len = mlxcel_core::array_shape(&cache_k)[2];
                let window = if l > 1 && k_len <= self.window {
                    0
                } else {
                    self.window
                };
                mlxcel_core::causal_attention(
                    &q,
                    &cache_k,
                    &cache_v,
                    self.scale,
                    self.softcap,
                    window,
                )
            }
        };

        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);
        self.o_proj.forward(&attn_out)
    }
}

// Conv mixer (gated short depthwise convolution over keys and values).

pub(crate) struct GearConvMixer {
    pub(crate) q_proj: UnifiedLinear,
    pub(crate) k_proj: UnifiedLinear,
    pub(crate) v_proj: UnifiedLinear,
    pub(crate) o_proj: UnifiedLinear,
    pub(crate) q_norm: GemmaRMSNorm,
    pub(crate) k_norm: GemmaRMSNorm,
    pub(crate) key_conv_weight: UniquePtr<MlxArray>,
    pub(crate) value_conv_weight: UniquePtr<MlxArray>,
    pub(crate) key_conv_bias: Option<UniquePtr<MlxArray>>,
    pub(crate) value_conv_bias: Option<UniquePtr<MlxArray>>,
    pub(crate) num_heads: i32,
    pub(crate) num_kv_heads: i32,
    pub(crate) head_dim: i32,
    pub(crate) kv_dim: i32,
    pub(crate) l_cache: i32,
}

impl GearConvMixer {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let gs = args.group_size();
        let bits = args.bits();
        let num_heads = args.num_attention_heads as i32;
        let num_kv_heads = args.num_key_value_heads() as i32;
        let head_dim = args.head_dim as i32;
        let kv_dim = num_kv_heads * head_dim;

        let key_conv_bias = load_conv_bias(weights, &format!("{prefix}.key_conv.bias"), args)?;
        let value_conv_bias = load_conv_bias(weights, &format!("{prefix}.value_conv.bias"), args)?;

        Ok(Self {
            q_proj: UnifiedLinear::from_weights(weights, &format!("{prefix}.q_proj"), gs, bits)?,
            k_proj: UnifiedLinear::from_weights(weights, &format!("{prefix}.k_proj"), gs, bits)?,
            v_proj: UnifiedLinear::from_weights(weights, &format!("{prefix}.v_proj"), gs, bits)?,
            o_proj: UnifiedLinear::from_weights(weights, &format!("{prefix}.o_proj"), gs, bits)?,
            q_norm: GemmaRMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.q_norm.weight"))?,
                args.rms_norm_eps,
            ),
            k_norm: GemmaRMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.k_norm.weight"))?,
                args.rms_norm_eps,
            ),
            key_conv_weight: load_conv_weight(weights, &format!("{prefix}.key_conv.weight"))?,
            value_conv_weight: load_conv_weight(weights, &format!("{prefix}.value_conv.weight"))?,
            key_conv_bias,
            value_conv_bias,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_dim,
            l_cache: args.conv_l_cache as i32,
        })
    }

    /// `q` after the per-head norm, flattened to `[B, L, heads * head_dim]`;
    /// `k` after the per-head norm, flattened to `[B, L, kv_dim]`; `v` as
    /// `[B, L, kv_dim]`. The conv and the gate are applied by the caller
    /// (`forward`), and by the conv-mixer unit test independently.
    pub(crate) fn project_qkv(
        &self,
        x: &MlxArray,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);

        let q = mlxcel_core::reshape(
            &self.q_proj.forward(x),
            &[b, l, self.num_heads, self.head_dim],
        );
        let k = mlxcel_core::reshape(
            &self.k_proj.forward(x),
            &[b, l, self.num_kv_heads, self.head_dim],
        );
        let v = self.v_proj.forward(x);

        let q = mlxcel_core::reshape(
            &self.q_norm.forward(&q),
            &[b, l, self.num_heads * self.head_dim],
        );
        let k = mlxcel_core::reshape(&self.k_norm.forward(&k), &[b, l, self.kv_dim]);
        (q, k, v)
    }

    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        key_state: &mut Option<UniquePtr<MlxArray>>,
        value_state: &mut Option<UniquePtr<MlxArray>>,
    ) -> UniquePtr<MlxArray> {
        let (q, key, value) = self.project_qkv(x);

        let key = depthwise_conv(
            &key,
            &self.key_conv_weight,
            self.key_conv_bias.as_deref(),
            key_state,
            self.kv_dim,
            self.l_cache,
        );
        let value = depthwise_conv(
            &value,
            &self.value_conv_weight,
            self.value_conv_bias.as_deref(),
            value_state,
            self.kv_dim,
            self.l_cache,
        );

        // Expand the KV heads to every query head, then gate.
        let key = self.expand_kv(&key);
        let value = self.expand_kv(&value);
        let gate = mlxcel_core::sigmoid(&mlxcel_core::multiply(&q, &key));
        let out = mlxcel_core::multiply(&gate, &value);
        self.o_proj.forward(&out)
    }

    fn expand_kv(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let groups = self.num_heads / self.num_kv_heads;
        if groups == 1 {
            return mlxcel_core::copy(x);
        }
        let x = mlxcel_core::reshape(x, &[b, l, self.num_kv_heads, 1, self.head_dim]);
        let x = mlxcel_core::broadcast_to(&x, &[b, l, self.num_kv_heads, groups, self.head_dim]);
        mlxcel_core::reshape(&x, &[b, l, self.num_heads * self.head_dim])
    }
}

/// Causal depthwise convolution over the time axis with a carried tail.
///
/// `state` holds the previous `l_cache - 1` rows of the padded input. On the
/// first call it is `None` and the input is left-padded with zeros; afterwards
/// the cached tail is prepended. `l_cache == 1` needs neither padding nor a
/// state.
fn depthwise_conv(
    x: &MlxArray,
    weight: &MlxArray,
    bias: Option<&MlxArray>,
    state: &mut Option<UniquePtr<MlxArray>>,
    channels: i32,
    l_cache: i32,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let (b, rows) = (shape[0], shape[1]);
    let n_keep = l_cache - 1;

    let conv_input = if n_keep <= 0 {
        mlxcel_core::copy(x)
    } else {
        match state.as_ref().and_then(|s| s.as_ref()) {
            Some(previous) => mlxcel_core::concatenate(previous, x, 1),
            None => {
                let zeros = mlxcel_core::zeros(&[b, n_keep, channels], mlxcel_core::array_dtype(x));
                mlxcel_core::concatenate(&zeros, x, 1)
            }
        }
    };

    if n_keep > 0 {
        *state = Some(materialized_state_tail(&conv_input, n_keep));
    }

    let in_dtype = mlxcel_core::array_dtype(&conv_input);
    let conv_out = if mlxcel_core::array_dtype(weight) == in_dtype {
        mlxcel_core::conv1d(&conv_input, weight, 1, 0, 1, channels)
    } else {
        let weight = mlxcel_core::astype(weight, in_dtype);
        mlxcel_core::conv1d(&conv_input, &weight, 1, 0, 1, channels)
    };

    // `rows` is the caller's time length; the convolution output has the same
    // length because the padding is exactly `l_cache - 1` on the left.
    debug_assert_eq!(mlxcel_core::array_shape(&conv_out)[1], rows);

    match bias {
        Some(bias) => {
            let bias = mlxcel_core::reshape(bias, &[1, 1, -1]);
            mlxcel_core::add(&conv_out, &bias)
        }
        None => conv_out,
    }
}

// MLP.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GearActivation {
    /// MLX `nn.gelu_approx` (the tanh form). `gelu_pytorch_tanh`, `gelu_new`
    /// and `gelu_fast` all select this. Note that mlxcel's crate-root
    /// `gelu_approx` is the *erf* form despite its name; `utils::gelu_tanh` is
    /// the tanh form the reference uses.
    TanhGelu,
    /// Exact erf GELU (`gelu`).
    ErfGelu,
    /// SiLU / Swish.
    Silu,
}

impl GearActivation {
    pub(crate) fn resolve(name: &str) -> Result<Self, String> {
        match name {
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" => Ok(Self::TanhGelu),
            "gelu" => Ok(Self::ErfGelu),
            "silu" | "swish" => Ok(Self::Silu),
            other => Err(format!("Unsupported Gear activation: {other}")),
        }
    }

    fn apply(self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::TanhGelu => mlxcel_core::utils::gelu_tanh(x),
            Self::ErfGelu => mlxcel_core::gelu(x),
            Self::Silu => mlxcel_core::silu(x),
        }
    }
}

pub(crate) struct GearMLP {
    pub(crate) gate_proj: UnifiedLinear,
    pub(crate) up_proj: UnifiedLinear,
    pub(crate) down_proj: UnifiedLinear,
    pub(crate) activation: GearActivation,
}

impl GearMLP {
    fn from_weights(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<Self, String> {
        let gs = args.group_size();
        let bits = args.bits();
        Ok(Self {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.gate_proj"),
                gs,
                bits,
            )?,
            up_proj: UnifiedLinear::from_weights(weights, &format!("{prefix}.up_proj"), gs, bits)?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.down_proj"),
                gs,
                bits,
            )?,
            activation: GearActivation::resolve(&args.hidden_activation)?,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.activation.apply(&self.gate_proj.forward(x));
        let up = self.up_proj.forward(x);
        self.down_proj.forward(&mlxcel_core::multiply(&gate, &up))
    }
}

// Decoder layer.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GearLayerKind {
    Full,
    Sliding,
    Conv,
}

enum GearMixer {
    Attention(GearAttention),
    Conv(GearConvMixer),
}

pub(crate) struct GearDecoderLayer {
    kind: GearLayerKind,
    mixer: GearMixer,
    mlp: GearMLP,
    input_layernorm: GemmaRMSNorm,
    post_attention_layernorm: GemmaRMSNorm,
    pre_feedforward_layernorm: GemmaRMSNorm,
    post_feedforward_layernorm: GemmaRMSNorm,
}

impl GearDecoderLayer {
    fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
        layer_type: &str,
        full_rope: &RopeScalingKind,
        full_base: f32,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}");
        let head_dim = args.head_dim as i32;

        let (kind, mixer) = match layer_type {
            "full_attention" => {
                // `full_base` is `rope_theta` after any operator
                // `--rope-freq-base` / `--rope-scaling` override; the plain
                // rotation branch must not fall back to the checkpoint's raw
                // `rope_theta`, or the override would be counted as applied
                // by `verify_applied` and still not reach the rotation.
                let rope = GearRope::new(full_rope.duplicate(), head_dim, full_base);
                (
                    GearLayerKind::Full,
                    GearMixer::Attention(GearAttention::from_weights(
                        weights,
                        args,
                        &format!("{prefix}.self_attn"),
                        0,
                        rope,
                    )?),
                )
            }
            "sliding_attention" => {
                let rope = GearRope::new(
                    RopeScalingKind::Default,
                    head_dim,
                    args.rope_local_base_freq,
                );
                (
                    GearLayerKind::Sliding,
                    GearMixer::Attention(GearAttention::from_weights(
                        weights,
                        args,
                        &format!("{prefix}.self_attn"),
                        args.sliding_window,
                        rope,
                    )?),
                )
            }
            "conv_mixer" => (
                GearLayerKind::Conv,
                GearMixer::Conv(GearConvMixer::from_weights(
                    weights,
                    args,
                    &format!("{prefix}.local_mixer"),
                )?),
            ),
            other => unreachable!("unvalidated Gear layer type `{other}`"),
        };

        let mlp = GearMLP::from_weights(weights, args, &format!("{prefix}.mlp"))?;
        let eps = args.rms_norm_eps;

        Ok(Self {
            kind,
            mixer,
            mlp,
            input_layernorm: GemmaRMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.input_layernorm.weight"))?,
                eps,
            ),
            post_attention_layernorm: GemmaRMSNorm::new(
                get_weight_copy(
                    weights,
                    &format!("{prefix}.post_attention_layernorm.weight"),
                )?,
                eps,
            ),
            pre_feedforward_layernorm: GemmaRMSNorm::new(
                get_weight_copy(
                    weights,
                    &format!("{prefix}.pre_feedforward_layernorm.weight"),
                )?,
                eps,
            ),
            post_feedforward_layernorm: GemmaRMSNorm::new(
                get_weight_copy(
                    weights,
                    &format!("{prefix}.post_feedforward_layernorm.weight"),
                )?,
                eps,
            ),
        })
    }

    /// This layer's plain-rotation base, or `None` for a conv mixer (no
    /// rotation). Test-only: it exists so the full/sliding base split is
    /// pinned without a forward.
    #[cfg(test)]
    pub(crate) fn rope_base(&self) -> Option<f32> {
        match &self.mixer {
            GearMixer::Attention(attn) => Some(attn.rope.base()),
            GearMixer::Conv(_) => None,
        }
    }

    fn make_cache(
        &self,
        layer_idx: usize,
        modes: &KvCacheLayerModes,
        window: i32,
    ) -> GearLayerCache {
        match self.kind {
            GearLayerKind::Full => {
                GearLayerCache::Full(KVCache::new_with_mode(modes.mode_for_layer(layer_idx)))
            }
            GearLayerKind::Sliding => GearLayerCache::Sliding(RotatingKVCache::new_with_mode(
                window,
                modes.rotating_mode_for_layer(layer_idx, window),
            )),
            GearLayerKind::Conv => GearLayerCache::Conv {
                key: None,
                value: None,
            },
        }
    }

    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut GearLayerCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let mixed = match (&self.mixer, cache) {
            (
                GearMixer::Attention(attn),
                cache @ (GearLayerCache::Full(_) | GearLayerCache::Sliding(_)),
            ) => attn.forward(&normed, cache, mask),
            (GearMixer::Conv(conv), GearLayerCache::Conv { key, value }) => {
                conv.forward(&normed, key, value)
            }
            (GearMixer::Conv(_), _) => {
                panic!("Gear conv_mixer layer received an attention cache")
            }
            (GearMixer::Attention(_), _) => {
                panic!("Gear attention layer received a conv-mixer cache")
            }
        };
        let h = mlxcel_core::add(x, &self.post_attention_layernorm.forward(&mixed));

        let ff = self
            .mlp
            .forward(&self.pre_feedforward_layernorm.forward(&h));
        mlxcel_core::add(&h, &self.post_feedforward_layernorm.forward(&ff))
    }
}

// Per-layer cache: dense KV, rotating KV, or a pair of conv tails.

pub(crate) enum GearLayerCache {
    Full(KVCache),
    Sliding(RotatingKVCache),
    /// Last `conv_L_cache - 1` rows of the convolved key and value streams,
    /// each `[batch, conv_L_cache - 1, kv_dim]`. `None` before the first
    /// forward (or when `conv_L_cache == 1`).
    Conv {
        key: Option<UniquePtr<MlxArray>>,
        value: Option<UniquePtr<MlxArray>>,
    },
}

impl GearLayerCache {
    fn offset(&self) -> i32 {
        match self {
            Self::Full(cache) => cache.offset,
            Self::Sliding(cache) => cache.offset,
            Self::Conv { .. } => 0,
        }
    }

    fn visible_len(&self) -> i32 {
        match self {
            Self::Full(cache) => cache.live_len().max(0),
            Self::Sliding(cache) => cache.visible_len().max(0),
            Self::Conv { .. } => 0,
        }
    }

    fn update_and_fetch(
        &mut self,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self {
            Self::Full(cache) => cache.update_and_fetch(k, v),
            Self::Sliding(cache) => cache.update_and_fetch(k, v),
            Self::Conv { .. } => panic!("Gear attention layer received a conv-mixer cache"),
        }
    }
}

// Gear model.

pub struct GearModel {
    config: ModelArgs,
    embed_tokens: UnifiedEmbedding,
    layers: Vec<GearDecoderLayer>,
    norm: GemmaRMSNorm,
    lm_head: Option<UnifiedLinear>,
    eos_token_ids: Vec<i32>,
    first_full_idx: Option<usize>,
    first_sliding_idx: Option<usize>,
    sliding_window: i32,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    embed_scale: f32,
    final_logit_softcapping: f32,
    sequence_state: ModelOwnedSequenceState<GearLayerCache>,
    kv_cache_layer_modes: KvCacheLayerModes,
}

impl GearModel {
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;

        let weights = crate::models::load_text_weights(model_dir, None)?;
        let model = Self::from_weights(&weights, &args)?;
        Ok((model, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        args.validate()?;
        let layer_types = args.resolved_layer_types()?;

        let gs = args.group_size();
        let bits = args.bits();
        let embed_tokens = UnifiedEmbedding::from_weights(weights, "model.embed_tokens", gs, bits)?;

        let full_rope = full_layer_rope(args);
        // The full layers' plain-rotation base, after any operator RoPE
        // override. The sliding layers keep `rope_local_base_freq` untouched:
        // llama.cpp holds a separate-SWA rotation the override does not reach
        // either (see `models::gemma3::layer_rope_params`).
        let full_base = crate::models::rope_overrides::resolve_base(args.rope_theta);
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for (layer_idx, layer_type) in layer_types.iter().enumerate() {
            layers.push(GearDecoderLayer::from_weights(
                weights, args, layer_idx, layer_type, &full_rope, full_base,
            )?);
        }

        let norm = GemmaRMSNorm::new(
            get_weight_copy(weights, "model.norm.weight")?,
            args.rms_norm_eps,
        );
        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(weights, "lm_head", gs, bits)?)
        };

        let first_full_idx = layer_types.iter().position(|t| t == "full_attention");
        let first_sliding_idx = layer_types.iter().position(|t| t == "sliding_attention");
        let sliding_window = args.sliding_window;
        let num_heads = args.num_attention_heads;
        let num_kv_heads = args.num_key_value_heads();
        let head_dim = args.head_dim;
        let embed_scale = (args.hidden_size as f32).sqrt();
        let final_logit_softcapping = args.final_logit_softcapping.unwrap_or(0.0);
        let eos_token_ids = crate::models::parse_optional_eos_token_ids(&args.eos_token_id);

        let kv_cache_layer_modes = KvCacheLayerModes::new();
        let internal_caches: Vec<GearLayerCache> = layers
            .iter()
            .enumerate()
            .map(|(idx, layer)| layer.make_cache(idx, &kv_cache_layer_modes, sliding_window))
            .collect();

        Ok(Self {
            config: args.clone(),
            embed_tokens,
            layers,
            norm,
            lm_head,
            eos_token_ids,
            first_full_idx,
            first_sliding_idx,
            sliding_window,
            num_heads,
            num_kv_heads,
            head_dim,
            embed_scale,
            final_logit_softcapping,
            sequence_state: ModelOwnedSequenceState::new(internal_caches),
            kv_cache_layer_modes,
        })
    }

    /// Fresh mixed caches in the injected KV mode table (FP16 when absent).
    pub(crate) fn make_caches(&self) -> Vec<GearLayerCache> {
        self.layers
            .iter()
            .enumerate()
            .map(|(idx, layer)| {
                layer.make_cache(idx, &self.kv_cache_layer_modes, self.sliding_window)
            })
            .collect()
    }

    /// Test-only view of each layer's plain-rotation base.
    #[cfg(test)]
    pub(crate) fn layer_rope_bases(&self) -> Vec<Option<f32>> {
        self.layers
            .iter()
            .map(GearDecoderLayer::rope_base)
            .collect()
    }

    /// Test-only view of the fallback conv tails: the carried key and value
    /// rows per conv layer, as flat `Vec<f32>`.
    #[cfg(test)]
    pub(crate) fn conv_state_values(&self) -> Vec<Option<(Vec<f32>, Vec<f32>)>> {
        self.sequence_state.with_sequence_state(None, |state| {
            state
                .iter()
                .map(|cache| match cache {
                    GearLayerCache::Conv { key, value } => {
                        let read = |tensor: &Option<UniquePtr<MlxArray>>| {
                            tensor
                                .as_ref()
                                .map(|array| super::embedding_test_support::to_vec(array))
                        };
                        match (read(key), read(value)) {
                            (Some(key), Some(value)) => Some((key, value)),
                            _ => None,
                        }
                    }
                    _ => None,
                })
                .collect()
        })
    }

    fn prefill_attention(&self) -> PrefillAttention {
        PrefillAttention::new(self.num_heads, self.num_kv_heads, self.head_dim)
    }

    /// Token-embedding front end: `[B, L]` ids to `[B, L, hidden]` embeddings
    /// scaled by `sqrt(hidden_size)`.
    fn embed_scaled(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        let embeds = self.embed_tokens.forward(input_ids);
        mlxcel_core::multiply_scalar(&embeds, self.embed_scale)
    }

    fn forward_with_caches(
        &self,
        input_ids: &MlxArray,
        caches: &mut [GearLayerCache],
    ) -> UniquePtr<MlxArray> {
        let embeds = self.embed_scaled(input_ids);
        self.forward_embeds_with_caches(&embeds, caches, None)
    }

    /// Layer stack over pre-computed input embeddings (used as-is, never
    /// scaled), projecting every position (`row == None`) or only `row`.
    fn forward_embeds_with_caches(
        &self,
        input_embeds: &MlxArray,
        caches: &mut [GearLayerCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_embeds);
        let (batch, seq_len) = (shape[0], shape[1]);
        let activation_dtype = mlxcel_core::array_dtype(input_embeds);

        let (full_mask, sliding_mask) = if seq_len > 1 {
            let full_mask = self.first_full_idx.and_then(|idx| {
                prefill_causal_mask(
                    seq_len,
                    caches[idx].offset(),
                    batch,
                    self.prefill_attention(),
                    activation_dtype,
                )
            });
            let sliding_mask = self.first_sliding_idx.and_then(|idx| {
                prefill_sliding_window_mask(
                    seq_len,
                    caches[idx].offset(),
                    self.sliding_window,
                    batch,
                    self.prefill_attention(),
                    activation_dtype,
                    SlidingPrefillKeys::Rotating,
                )
            });
            (full_mask, sliding_mask)
        } else {
            (None, None)
        };

        let mut h = mlxcel_core::copy(input_embeds);
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            let mask = match layer.kind {
                GearLayerKind::Full => full_mask.as_deref(),
                GearLayerKind::Sliding => sliding_mask.as_deref(),
                GearLayerKind::Conv => None,
            };
            h = layer.forward(&h, cache, mask);
        }

        let h = select_row(h, row);
        let h = self.norm.forward(&h);
        let logits = match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        };
        if self.final_logit_softcapping > 0.0 {
            mlxcel_core::compiled_softcap(&logits, self.final_logit_softcapping)
        } else {
            logits
        }
    }
}

fn full_layer_rope(args: &ModelArgs) -> RopeScalingKind {
    let spec = args
        .rope_scaling
        .as_ref()
        .map(|block| RopeScalingSpec::from_lookup(|key| block.get(key)));
    RopeScalingKind::resolve(
        spec.as_ref(),
        args.head_dim,
        args.rope_theta,
        args.max_position_embeddings.map(|value| value as f32),
        "Gear",
    )
}

pub(crate) fn load_conv_weight(
    weights: &WeightMap,
    name: &str,
) -> Result<UniquePtr<MlxArray>, String> {
    let weight = get_weight_copy(weights, name)?;
    let shape = mlxcel_core::array_shape(&weight);
    // HF stores the depthwise conv as [channels, 1, taps]; MLX wants
    // [channels, taps, 1]. An already-MLX tensor keeps its layout.
    if matches!(shape.as_slice(), [_, 1, taps] if *taps > 1) {
        Ok(mlxcel_core::transpose_axes(&weight, &[0, 2, 1]))
    } else {
        Ok(weight)
    }
}

fn load_conv_bias(
    weights: &WeightMap,
    name: &str,
    args: &ModelArgs,
) -> Result<Option<UniquePtr<MlxArray>>, String> {
    if args.attention_bias {
        Ok(Some(get_weight_copy(weights, name)?))
    } else {
        Ok(weights.get(name).map(|weight| mlxcel_core::copy(weight)))
    }
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|weight| mlxcel_core::copy(weight))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

// LanguageModel trait implementation.

impl LanguageModel for GearModel {
    fn forward(
        &self,
        input: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Gear owns its mixed cache (dense KV, rotating KV and conv tails); the
        // external KV slice is unused. The fallback internal state covers the
        // CLI / benchmark paths.
        self.sequence_state
            .with_sequence_state(None, |internal| self.forward_with_caches(input, internal))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        // Reset the fallback internal state for a fresh generation session.
        self.sequence_state
            .replace_internal(GearModel::make_caches(self));
        (0..self.config.num_hidden_layers)
            .map(|_| KVCache::new())
            .collect()
    }

    fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }

    /// No native batched decode: the conv tails and the rotating caches are
    /// per-sequence model-owned state, and this port has not been validated
    /// for a shared-graph decode batch.
    fn supports_batching(&self) -> bool {
        false
    }

    fn sequence_state_layout(&self) -> SequenceStateLayout {
        SequenceStateLayout::model_owned(self.num_layers())
    }

    fn sync_sequence_storage(
        &self,
        seq_id: SequenceId,
        cache_pool: &mut CachePool,
    ) -> Result<(), String> {
        self.sequence_state
            .with_existing_sequence_state(seq_id, |state| {
                let lengths = state
                    .iter()
                    .map(|cache| cache.visible_len().max(0) as usize)
                    .collect::<Vec<_>>();
                cache_pool.sync_paged_state_with_lengths(seq_id, &lengths)
            })?
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.embed_tokens.forward(input_ids))
    }

    /// A conv tail carries padding tokens into every later position, so a
    /// padded prefill cannot be trimmed back cleanly.
    fn supports_padded_prefill(&self) -> bool {
        false
    }

    fn prepare_sequence_state(&self, seq_id: SequenceId) {
        self.sequence_state
            .prepare_sequence_state(seq_id, GearModel::make_caches(self));
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        self.sequence_state
            .replace_internal(GearModel::make_caches(self));
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        self.kv_cache_layer_modes.storage_modes(|layer_idx| {
            match self.layers.get(layer_idx).map(|layer| layer.kind) {
                Some(GearLayerKind::Full) => LayerStateKind::Full,
                Some(GearLayerKind::Sliding) => LayerStateKind::sliding(self.sliding_window),
                _ => LayerStateKind::None,
            }
        })
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        self.sequence_state.release_sequence_state(seq_id);
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.sequence_state.with_or_create_sequence_state(
            seq_id,
            || GearModel::make_caches(self),
            |internal| self.forward_with_caches(input_ids, internal),
        )
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.sequence_state
            .with_sequence_state(None, |internal| match input_embeddings {
                Some(embeds) => self.forward_embeds_with_caches(embeds, internal, None),
                None => self.forward_with_caches(input_ids, internal),
            })
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.sequence_state.with_or_create_sequence_state(
            seq_id,
            || GearModel::make_caches(self),
            |internal| match input_embeddings {
                Some(embeds) => self.forward_embeds_with_caches(embeds, internal, None),
                None => self.forward_with_caches(input_ids, internal),
            },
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
        Some(self.sequence_state.with_or_create_sequence_state(
            seq_id,
            || GearModel::make_caches(self),
            |internal| match input_embeddings {
                Some(embeds) => self.forward_embeds_with_caches(embeds, internal, Some(last_pos)),
                None => {
                    let embeds = self.embed_scaled(input_ids);
                    self.forward_embeds_with_caches(&embeds, internal, Some(last_pos))
                }
            },
        ))
    }

    fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
        if excess <= 0 {
            return Ok(());
        }
        let trim = |internal: &mut [GearLayerCache]| {
            for cache in internal.iter_mut() {
                match cache {
                    GearLayerCache::Full(kv) => {
                        kv.trim(excess);
                    }
                    GearLayerCache::Sliding(kv) => {
                        kv.trim(excess);
                    }
                    GearLayerCache::Conv { key, value } => {
                        // The conv tail is recurrent, not positional: it was
                        // computed from padding tokens, so reset it.
                        *key = None;
                        *value = None;
                    }
                }
            }
        };
        match seq {
            None => {
                self.sequence_state.with_sequence_state(None, trim);
                Ok(())
            }
            Some(seq_id) => self
                .sequence_state
                .with_existing_sequence_state(seq_id, trim),
        }
    }
}
