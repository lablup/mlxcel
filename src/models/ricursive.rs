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

//! Ricursive Ripple (`model_type: ricursive`, `RicursiveForCausalLM`).
//!
//! A dense decoder following mlx-vlm's `ricursive` port (Blaizzy/mlx-vlm#2697),
//! which in turn follows the checkpoint's `modeling_ricursive.py`:
//! - `layer_types` mixes RoPE sliding-window layers (a `RotatingKVCache`) with
//!   NoPE full-attention layers (a growing cache); a null `sliding_window`
//!   gives every layer a growing cache and a plain causal mask.
//! - Four RMS norms per block (`input`, `post_attention`, `pre_feedforward`,
//!   `post_feedforward`) plus per-head `q_norm` / `k_norm`. The reference
//!   normalizes in FP32, rounds to the activation dtype and then applies the
//!   weight, which is the order MLX's fused `rms_norm` kernel already follows
//!   (`w * T(x * inv)` on CUDA and Metal), so every norm is the shared
//!   [`RMSNorm`]. The single-rounding form is `rms_norm_round_once`.
//! - Value residuals: every layer's `v_proj` input is
//!   `lerp(h0, x_normed, sigmoid(value_res_lambda))`, where `h0` is the scaled
//!   input embedding ([`value_residual_lerp`]).
//! - An elementwise sigmoid output gate (`g_proj`), clipped SwiGLU
//!   (`ffn_clamp_threshold`) with an FP32 SiLU, and `embed_scale` applied in
//!   FP32 after the embedding lookup.
//!
//! The rotary embedding keeps the upstream rounding: cos and sin are computed
//! in FP32, rounded to the activation dtype, and the rotation runs in FP32
//! before one final rounding ([`RicursiveRope`]).
//!
//! Per-sequence sliding/full cache state is scheduler-owned (ADR 0010): the
//! pool holds one [`LayerState`] per layer and hands it to
//! [`LanguageModel::forward_layer_state`]. Every layer stores FP16 KV.

use crate::models::model_owned::{
    forward_scheduler_owned_anonymous_batch, refuse_scheduler_owned_sequence_id,
    table_less_storage_modes, trim_fallback_layer_state, validate_layer_state_forward,
};
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, SequenceId, attend_batched_rows,
};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{
    PrefillAttention, SlidingPrefillKeys, prefill_causal_mask, prefill_sliding_window_mask,
};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::cell::RefCell;
use std::path::Path;

const FULL_ATTENTION: &str = "full_attention";
const SLIDING_ATTENTION: &str = "sliding_attention";
const FAMILY: &str = "Ricursive";

// Configuration.

/// The MLX `quantization` block. Every module loads with the one default
/// `group_size`/`bits` pair, so per-module entries are kept only to refuse
/// the ones that differ from it (see [`Quantization::validate_uniform`]).
#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
    /// `mode` and the per-module-path entries of a mixed conversion.
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

impl Quantization {
    /// Refuse per-module overrides. Mixed conversions such as
    /// `araysuter/Ripple-65B-Preview-MLX-mixed-2bit` quantize some modules at
    /// another `bits`/`group_size`; this loader reads every module with the
    /// default pair and would mis-read those planes. An entry that repeats the
    /// default is accepted.
    fn validate_uniform(&self) -> Result<(), String> {
        let mode = |v: &serde_json::Value| {
            v.get("mode")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("affine")
                .to_string()
        };
        let default_mode = self
            .rest
            .get("mode")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("affine");
        for (path, entry) in &self.rest {
            let same = match entry {
                serde_json::Value::Object(_) => {
                    entry.get("group_size").and_then(serde_json::Value::as_i64)
                        == Some(i64::from(self.group_size))
                        && entry.get("bits").and_then(serde_json::Value::as_i64)
                            == Some(i64::from(self.bits))
                        && mode(entry) == default_mode
                }
                serde_json::Value::Bool(_) => false,
                _ => true,
            };
            if !same {
                return Err(format!(
                    "{FAMILY}: per-module quantization overrides are not supported ({path}: \
                     {entry} against the default bits {}, group_size {}); use a uniformly \
                     quantized MLX conversion such as frogggias/Ripple-65B-Preview-MLX-4bit",
                    self.bits, self.group_size
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(i32),
    Multiple(Vec<i32>),
}

/// `config.json` of a Ripple checkpoint. Defaults follow mlx-vlm's
/// `ModelConfig` (the published Ripple-65B-Preview values).
#[derive(Debug, Clone, Deserialize)]
pub struct ModelArgs {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Kept in `f64` so the inverse frequencies match the reference's Python
    /// `base ** (i / dims)` before the FP32 cast.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    /// `None` (an explicit null) gives every layer a growing cache and a plain
    /// causal mask; sliding layers still rotate.
    #[serde(default = "default_sliding_window")]
    pub sliding_window: Option<usize>,
    /// `full_attention` / `sliding_attention` per layer; when absent, layer
    /// `i` is full on `i % 5 == 4` (the reference default).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default = "default_true")]
    pub use_gated_attention: bool,
    #[serde(default = "default_true")]
    pub gate_full_precision: bool,
    #[serde(default)]
    pub use_valres: bool,
    /// Clip for the SwiGLU inputs; null or 0 disables it, as in the reference.
    #[serde(default)]
    pub ffn_clamp_threshold: Option<f32>,
    /// FP32 multiplier on the embedding lookup; null when the checkpoint
    /// folds it into the table.
    #[serde(default)]
    pub embed_scale: Option<f64>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    #[serde(default)]
    pub quantization: Option<Quantization>,
}

fn default_model_type() -> String {
    "ricursive".to_string()
}
fn default_vocab_size() -> usize {
    100_352
}
fn default_hidden_size() -> usize {
    5120
}
fn default_intermediate_size() -> usize {
    40_960
}
fn default_num_hidden_layers() -> usize {
    80
}
fn default_num_attention_heads() -> usize {
    80
}
fn default_num_key_value_heads() -> usize {
    8
}
fn default_head_dim() -> usize {
    128
}
fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f64 {
    10_000.0
}
fn default_sliding_window() -> Option<usize> {
    Some(1024)
}
fn default_true() -> bool {
    true
}

impl ModelArgs {
    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    /// Whether layer `idx` is a sliding-attention (RoPE) layer.
    pub fn is_sliding(&self, idx: usize) -> bool {
        match &self.layer_types {
            Some(types) => types.get(idx).is_some_and(|t| t == SLIDING_ATTENTION),
            None => idx % 5 != 4,
        }
    }

    /// The clamp the MLP applies, `None` when it is null or zero.
    pub fn clamp_threshold(&self) -> Option<f32> {
        self.ffn_clamp_threshold.filter(|t| *t != 0.0)
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        match &self.eos_token_id {
            Some(EosTokenId::Single(id)) => vec![*id],
            Some(EosTokenId::Multiple(ids)) => ids.clone(),
            None => Vec::new(),
        }
    }

    /// The load-time checks of the reference config plus the geometry this
    /// port relies on.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(types) = &self.layer_types {
            if types.len() != self.num_hidden_layers {
                return Err(format!(
                    "{FAMILY}: layer_types has {} entries, num_hidden_layers is {}",
                    types.len(),
                    self.num_hidden_layers
                ));
            }
            if let Some((idx, other)) = types
                .iter()
                .enumerate()
                .find(|(_, t)| *t != FULL_ATTENTION && *t != SLIDING_ATTENTION)
            {
                return Err(format!(
                    "{FAMILY}: unsupported layer type {other:?} at layer {idx} \
                     (expected {FULL_ATTENTION:?} or {SLIDING_ATTENTION:?})"
                ));
            }
        }
        if self.hidden_act != "silu" {
            return Err(format!(
                "{FAMILY}: unsupported hidden_act {:?} (only \"silu\")",
                self.hidden_act
            ));
        }
        if self.num_hidden_layers == 0 {
            return Err(format!("{FAMILY}: num_hidden_layers must be positive"));
        }
        if self.num_key_value_heads == 0
            || self.num_attention_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
        {
            return Err(format!(
                "{FAMILY}: num_attention_heads ({}) must be a positive multiple of \
                 num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err(format!(
                "{FAMILY}: head_dim ({}) must be positive and even",
                self.head_dim
            ));
        }
        if let Some(window) = self.sliding_window {
            mlxcel_core::cache::validate_sliding_window(FAMILY, window)?;
        }
        if let Some(threshold) = self.ffn_clamp_threshold
            && !(threshold.is_finite() && threshold >= 0.0)
        {
            return Err(format!(
                "{FAMILY}: ffn_clamp_threshold ({threshold}) must be finite and non-negative"
            ));
        }
        if let Some(scale) = self.embed_scale
            && !scale.is_finite()
        {
            return Err(format!("{FAMILY}: embed_scale ({scale}) must be finite"));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err(format!(
                "{FAMILY}: rope_theta ({}) must be finite and positive",
                self.rope_theta
            ));
        }
        if let Some(q) = &self.quantization {
            mlxcel_core::layers::validate_quantization_params(q.group_size, q.bits)?;
            q.validate_uniform()?;
        }
        Ok(())
    }
}

// Numerics shared by every block.

/// `lerp(residual, x, sigmoid(lambda))`, the reference `_interpolate_values`:
/// the blend is the FP32 sigmoid of `lambda` rounded to `x`'s dtype, and the
/// interpolation follows `torch.lerp` in FP32 (`seed + b * (end - seed)` for
/// `b < 0.5`, `end + (b - 1) * (end - seed)` otherwise) with one rounding to
/// `x`'s dtype. `residual` is the scaled input embedding `h0`, `x` the
/// layer's normalized attention input.
pub(crate) fn value_residual_lerp(
    residual: &MlxArray,
    x: &MlxArray,
    lambda: &MlxArray,
) -> UniquePtr<MlxArray> {
    let f32 = mlxcel_core::dtype::FLOAT32;
    let dtype = mlxcel_core::array_dtype(x);
    let blend = mlxcel_core::sigmoid(&mlxcel_core::astype(lambda, f32));
    let blend = mlxcel_core::astype(&mlxcel_core::astype(&blend, dtype), f32);
    let seed = mlxcel_core::astype(&mlxcel_core::astype(residual, dtype), f32);
    let end = mlxcel_core::astype(x, f32);
    let delta = mlxcel_core::subtract(&end, &seed);
    let low = mlxcel_core::add(&seed, &mlxcel_core::multiply(&blend, &delta));
    let one = mlxcel_core::full_f32(&[1], 1.0, f32);
    let high = mlxcel_core::add(
        &end,
        &mlxcel_core::multiply(&mlxcel_core::subtract(&blend, &one), &delta),
    );
    let half = mlxcel_core::full_f32(&[1], 0.5, f32);
    let blended = mlxcel_core::where_cond(&mlxcel_core::less(&blend, &half), &low, &high);
    mlxcel_core::astype(&blended, dtype)
}

/// Non-traditional (rotate-half) RoPE over the full head dimension with the
/// reference's rounding (`RotaryEmbedding` / `_apply_rotary`).
pub(crate) struct RicursiveRope {
    /// `1 / base^(i / head_dim)` for even `i`, `[head_dim / 2]` FP32.
    inv_freq: UniquePtr<MlxArray>,
    half: i32,
}

/// cos and sin of one forward's positions, rounded to the activation dtype
/// and held in FP32, `[B | 1, 1, L, head_dim / 2]`. Every sliding layer of a
/// forward shares them: all layers sit at the same offset.
pub(crate) struct RopeAngles {
    cos: UniquePtr<MlxArray>,
    sin: UniquePtr<MlxArray>,
}

impl RicursiveRope {
    pub(crate) fn new(head_dim: usize, base: f64) -> Self {
        // The reference builds `[base ** (i / dims) ...]` in Python floats,
        // casts to FP32 and takes the reciprocal in FP32.
        let inv: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1.0f32 / (base.powf(i as f64 / head_dim as f64) as f32))
            .collect();
        let half = inv.len() as i32;
        Self {
            inv_freq: mlxcel_core::from_slice_f32(&inv, &[half]),
            half,
        }
    }

    /// Angles for `len` new positions after each row's `offsets` entry
    /// (one entry broadcasts over the batch).
    pub(crate) fn angles(&self, offsets: &[i32], len: i32, dtype: i32) -> RopeAngles {
        let rows = offsets.len() as i32;
        let positions: Vec<f32> = offsets
            .iter()
            .flat_map(|&offset| (0..len).map(move |i| offset as f32 + i as f32))
            .collect();
        let positions = mlxcel_core::from_slice_f32(&positions, &[rows, 1, len, 1]);
        let angles = mlxcel_core::multiply(&positions, &self.inv_freq);
        let round = |a: UniquePtr<MlxArray>| {
            mlxcel_core::astype(&mlxcel_core::astype(&a, dtype), mlxcel_core::dtype::FLOAT32)
        };
        RopeAngles {
            cos: round(mlxcel_core::cos(&angles)),
            sin: round(mlxcel_core::sin(&angles)),
        }
    }

    /// Rotate `x` (`[B, H, L, head_dim]`) in FP32 and round once.
    pub(crate) fn apply(&self, x: &MlxArray, angles: &RopeAngles) -> UniquePtr<MlxArray> {
        let dtype = mlxcel_core::array_dtype(x);
        let x = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let first = mlxcel_core::slice_last_dim(&x, 0, self.half);
        let second = mlxcel_core::slice_last_dim(&x, self.half, 2 * self.half);
        let mul = mlxcel_core::multiply;
        let rotated_first =
            mlxcel_core::subtract(&mul(&first, &angles.cos), &mul(&second, &angles.sin));
        let rotated_second =
            mlxcel_core::add(&mul(&second, &angles.cos), &mul(&first, &angles.sin));
        let rotated = mlxcel_core::concatenate(&rotated_first, &rotated_second, -1);
        mlxcel_core::astype(&rotated, dtype)
    }
}

// Attention.

pub(crate) struct RicursiveAttention {
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    o_proj: UnifiedLinear,
    g_proj: Option<UnifiedLinear>,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    /// `[1]` learned value-residual logit; `None` when `use_valres` is false.
    value_res_lambda: Option<UniquePtr<MlxArray>>,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    gate_full_precision: bool,
    /// Sliding layers rotate; full layers are NoPE.
    pub(crate) is_sliding: bool,
    /// Attention window of a sliding layer, 0 for full layers or a null
    /// `sliding_window`.
    window: i32,
}

impl RicursiveAttention {
    fn project_qkv(
        &self,
        x: &MlxArray,
        value_residual: Option<&MlxArray>,
        rope: Option<(&RicursiveRope, &RopeAngles)>,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let values = match (value_residual, &self.value_res_lambda) {
            (Some(residual), Some(lambda)) => self
                .v_proj
                .forward(&value_residual_lerp(residual, x, lambda)),
            _ => self.v_proj.forward(x),
        };
        let q = mlxcel_core::reshape(
            &self.q_proj.forward(x),
            &[b, l, self.num_heads, self.head_dim],
        );
        let k = mlxcel_core::reshape(
            &self.k_proj.forward(x),
            &[b, l, self.num_kv_heads, self.head_dim],
        );
        let v = mlxcel_core::reshape(&values, &[b, l, self.num_kv_heads, self.head_dim]);
        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);
        match rope.filter(|_| self.is_sliding) {
            Some((rope, angles)) => (rope.apply(&q, angles), rope.apply(&k, angles), v),
            None => (q, k, v),
        }
    }

    fn project_output(&self, x: &MlxArray, attn: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let out = mlxcel_core::transpose_axes(attn, &[0, 2, 1, 3]);
        let out = mlxcel_core::reshape(&out, &[shape[0], shape[1], self.num_heads * self.head_dim]);
        let out = match &self.g_proj {
            Some(g_proj) => {
                let gate = g_proj.forward(x);
                let gate = if self.gate_full_precision {
                    mlxcel_core::astype(&gate, mlxcel_core::dtype::FLOAT32)
                } else {
                    gate
                };
                let gate = mlxcel_core::astype(
                    &mlxcel_core::sigmoid(&gate),
                    mlxcel_core::array_dtype(&out),
                );
                mlxcel_core::multiply(&out, &gate)
            }
            None => out,
        };
        self.o_proj.forward(&out)
    }

    fn forward(
        &self,
        x: &MlxArray,
        value_residual: Option<&MlxArray>,
        rope: Option<(&RicursiveRope, &RopeAngles)>,
        cache: &mut LayerState,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let l = mlxcel_core::array_shape(x)[1];
        let (q, k, v) = self.project_qkv(x, value_residual, rope);
        let (keys, values) = match cache {
            LayerState::Kv(c) => c.update_and_fetch(k, v),
            LayerState::Rotating(c) => c.update_and_fetch(k, v),
            other => panic!(
                "{FAMILY} forward over a {} layer: the layer state does not match \
                 layer_state_kinds()",
                other.storage_name()
            ),
        };
        // A mask-less multi-token forward is a single-row prefill left to
        // MLX's causal mode or native window route (#3072).
        let attn = if l > 1 && mask.is_none() {
            mlxcel_core::maskless_prefill_attention(&q, &keys, &values, self.scale, self.window)
        } else if l > 1 {
            mlxcel_core::layers::attention(&q, &keys, &values, self.scale, mask, 0.0, self.window)
        } else {
            mlxcel_core::causal_attention(&q, &keys, &values, self.scale, 0.0, self.window)
        };
        self.project_output(x, &attn)
    }

    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        value_residual: Option<&MlxArray>,
        rope: Option<(&RicursiveRope, &RopeAngles)>,
        caches: &mut [&mut LayerState],
    ) -> UniquePtr<MlxArray> {
        let (q, k, v) = self.project_qkv(x, value_residual, rope);
        let attn = attend_batched_rows(&q, &k, &v, caches, self.scale, None);
        self.project_output(x, &attn)
    }

    fn from_weights(
        weights: &Weights<'_>,
        args: &ModelArgs,
        prefix: &str,
        is_sliding: bool,
    ) -> Result<Self, String> {
        let value_res_lambda = if args.use_valres {
            Some(weights.value_res_lambda(prefix)?)
        } else {
            None
        };
        let g_proj = if args.use_gated_attention {
            Some(weights.linear(&format!("{prefix}.g_proj"))?)
        } else {
            None
        };
        let head_dim = args.head_dim as i32;
        Ok(Self {
            q_proj: weights.linear(&format!("{prefix}.q_proj"))?,
            k_proj: weights.linear(&format!("{prefix}.k_proj"))?,
            v_proj: weights.linear(&format!("{prefix}.v_proj"))?,
            o_proj: weights.linear(&format!("{prefix}.o_proj"))?,
            g_proj,
            q_norm: weights.norm(&format!("{prefix}.q_norm"))?,
            k_norm: weights.norm(&format!("{prefix}.k_norm"))?,
            value_res_lambda,
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_key_value_heads as i32,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            gate_full_precision: args.gate_full_precision,
            is_sliding,
            window: match args.sliding_window {
                Some(window) if is_sliding => window as i32,
                _ => 0,
            },
        })
    }
}

// MLP.

pub(crate) struct RicursiveMlp {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
    /// Non-positive disables the clamp (a null or zero threshold).
    clamp: f32,
}

impl RicursiveMlp {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let hidden = super::deepseek_v4::moe::limited_swiglu_f32_silu(&gate, &up, self.clamp);
        self.down_proj.forward(&hidden)
    }
}

// Decoder layer.

pub(crate) struct RicursiveDecoderLayer {
    pub(crate) self_attn: RicursiveAttention,
    mlp: RicursiveMlp,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    pre_feedforward_layernorm: RMSNorm,
    post_feedforward_layernorm: RMSNorm,
}

impl RicursiveDecoderLayer {
    fn finish(&self, x: &MlxArray, attn: &MlxArray) -> UniquePtr<MlxArray> {
        let h = mlxcel_core::add(x, &self.post_attention_layernorm.forward(attn));
        let mlp = self
            .mlp
            .forward(&self.pre_feedforward_layernorm.forward(&h));
        mlxcel_core::add(&h, &self.post_feedforward_layernorm.forward(&mlp))
    }

    fn forward(
        &self,
        x: &MlxArray,
        value_residual: Option<&MlxArray>,
        rope: Option<(&RicursiveRope, &RopeAngles)>,
        cache: &mut LayerState,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn = self
            .self_attn
            .forward(&normed, value_residual, rope, cache, mask);
        self.finish(x, &attn)
    }

    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        value_residual: Option<&MlxArray>,
        rope: Option<(&RicursiveRope, &RopeAngles)>,
        caches: &mut [&mut LayerState],
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn = self
            .self_attn
            .forward_batched_decode(&normed, value_residual, rope, caches);
        self.finish(x, &attn)
    }
}

// Weights.

/// Read access to a checkpoint's weights under its key prefix: the HF names,
/// or the same names under `language_model.` (mlx-vlm conversions).
struct Weights<'a> {
    map: &'a WeightMap,
    prefix: &'static str,
    group_size: i32,
    bits: i32,
    eps: f32,
}

impl<'a> Weights<'a> {
    fn new(map: &'a WeightMap, args: &ModelArgs) -> Self {
        let prefix = if !map.contains_key("model.embed_tokens.weight")
            && map.contains_key("language_model.model.embed_tokens.weight")
        {
            "language_model."
        } else {
            ""
        };
        Self {
            map,
            prefix,
            group_size: args.group_size(),
            bits: args.bits(),
            eps: args.rms_norm_eps,
        }
    }

    fn key(&self, name: &str) -> String {
        format!("{}{name}", self.prefix)
    }

    fn linear(&self, name: &str) -> Result<UnifiedLinear, String> {
        UnifiedLinear::from_weights(self.map, &self.key(name), self.group_size, self.bits)
    }

    fn norm(&self, name: &str) -> Result<RMSNorm, String> {
        let key = self.key(&format!("{name}.weight"));
        let weight = self
            .map
            .get(&key)
            .ok_or_else(|| format!("Weight not found: {key}"))?;
        Ok(RMSNorm::new(mlxcel_core::copy(weight), self.eps))
    }

    /// The `[1]` value-residual logit of the attention block at `prefix`.
    /// It must be a plain FP32 or BF16 tensor: the conversions keep it out of
    /// quantization, and a quantized copy has no meaningful dequantization.
    fn value_res_lambda(&self, prefix: &str) -> Result<UniquePtr<MlxArray>, String> {
        let key = self.key(&format!("{prefix}.value_res_lambda"));
        if self.map.contains_key(&format!("{key}.scales")) {
            return Err(format!(
                "{FAMILY}: {key} is quantized; it must stay a float32 or bfloat16 [1] tensor"
            ));
        }
        let weight = self.map.get(&key).ok_or_else(|| {
            format!("{FAMILY}: use_valres is true but the checkpoint has no {key}")
        })?;
        let dtype = mlxcel_core::array_dtype(weight);
        if dtype != mlxcel_core::dtype::FLOAT32 && dtype != mlxcel_core::dtype::BFLOAT16 {
            return Err(format!(
                "{FAMILY}: {key} must be float32 or bfloat16 (dtype {dtype})"
            ));
        }
        let shape = mlxcel_core::array_shape(weight);
        if shape.iter().product::<i32>() != 1 {
            return Err(format!(
                "{FAMILY}: {key} must hold one value, got shape {shape:?}"
            ));
        }
        Ok(mlxcel_core::reshape(weight, &[1]))
    }
}

// Model.

pub(crate) const RICURSIVE_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "ricursive",
    label: "Ricursive",
    encoding: LayerStateEncoding::Windowed {
        standard: "standard",
        rotating: "rotating",
    },
};

pub struct RicursiveModel {
    embed_tokens: UnifiedEmbedding,
    pub(crate) layers: Vec<RicursiveDecoderLayer>,
    norm: RMSNorm,
    /// `None` when the head is tied to the embedding.
    lm_head: Option<UnifiedLinear>,
    rope: RicursiveRope,
    embed_scale: Option<f32>,
    use_valres: bool,
    /// The window of the sliding layers' `RotatingKVCache`s, `None` when the
    /// config's `sliding_window` is null (every layer then grows).
    sliding_window: Option<i32>,
    eos_token_ids: Vec<i32>,
}

impl RicursiveModel {
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let config: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        // The ModelOpt NVFP4 export (`ricursiveAI/Ripple-65B-Preview-NVFP4`)
        // has not been validated against this decoder; refuse it by name
        // rather than load its repacked triplets as affine weights.
        if crate::models::is_modelopt_nvfp4_text_checkpoint(Some(&config), model_dir) {
            return Err(format!(
                "{FAMILY}: ModelOpt NVFP4 checkpoints are not supported yet; use an MLX affine \
                 conversion such as frogggias/Ripple-65B-Preview-MLX-4bit"
            ));
        }
        let args: ModelArgs = serde_json::from_value(config)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        args.validate()?;
        let weights = crate::models::load_text_weights(model_dir, None)?;
        let model = Self::from_weights(&weights, &args)?;
        Ok((model, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        args.validate()?;
        let w = Weights::new(weights, args);
        let embed_tokens = UnifiedEmbedding::from_weights(
            weights,
            &w.key("model.embed_tokens"),
            w.group_size,
            w.bits,
        )?;
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for idx in 0..args.num_hidden_layers {
            let prefix = format!("model.layers.{idx}");
            let clamp = args.clamp_threshold().unwrap_or(0.0);
            layers.push(RicursiveDecoderLayer {
                self_attn: RicursiveAttention::from_weights(
                    &w,
                    args,
                    &format!("{prefix}.self_attn"),
                    args.is_sliding(idx),
                )?,
                mlp: RicursiveMlp {
                    gate_proj: w.linear(&format!("{prefix}.mlp.gate_proj"))?,
                    up_proj: w.linear(&format!("{prefix}.mlp.up_proj"))?,
                    down_proj: w.linear(&format!("{prefix}.mlp.down_proj"))?,
                    clamp,
                },
                input_layernorm: w.norm(&format!("{prefix}.input_layernorm"))?,
                post_attention_layernorm: w.norm(&format!("{prefix}.post_attention_layernorm"))?,
                pre_feedforward_layernorm: w
                    .norm(&format!("{prefix}.pre_feedforward_layernorm"))?,
                post_feedforward_layernorm: w
                    .norm(&format!("{prefix}.post_feedforward_layernorm"))?,
            });
        }
        // A tied checkpoint may still carry an `lm_head.weight`; the reference
        // drops it and projects through the embedding.
        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(w.linear("lm_head")?)
        };
        Ok(Self {
            embed_tokens,
            layers,
            norm: w.norm("model.norm")?,
            lm_head,
            rope: RicursiveRope::new(args.head_dim, args.rope_theta),
            embed_scale: args.embed_scale.map(|s| s as f32),
            use_valres: args.use_valres,
            sliding_window: args.sliding_window.map(|w| w as i32),
            eos_token_ids: args.eos_token_ids(),
        })
    }

    /// The scaled input embedding `h0`: the lookup times `embed_scale` in
    /// FP32, rounded back to the lookup's dtype.
    fn embed(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        let h = self.embed_tokens.forward(input_ids);
        match self.embed_scale {
            Some(scale) => {
                let dtype = mlxcel_core::array_dtype(&h);
                let scaled = mlxcel_core::multiply_scalar(
                    &mlxcel_core::astype(&h, mlxcel_core::dtype::FLOAT32),
                    scale,
                );
                mlxcel_core::astype(&scaled, dtype)
            }
            None => h,
        }
    }

    fn project(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        let h = self.norm.forward(h);
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    fn uses_rotating_cache(&self, layer: &RicursiveDecoderLayer) -> bool {
        layer.self_attn.is_sliding && self.sliding_window.is_some()
    }

    pub(crate) fn layer_kinds(&self) -> Vec<LayerStateKind> {
        self.layers
            .iter()
            .map(|layer| match self.sliding_window {
                Some(window) if layer.self_attn.is_sliding => LayerStateKind::sliding(window),
                _ => LayerStateKind::Full,
            })
            .collect()
    }

    pub(crate) fn make_layer_state(&self) -> Vec<LayerState> {
        self.layer_kinds()
            .into_iter()
            .map(|kind| LayerState::new(&kind, KVCacheMode::Fp16))
            .collect()
    }

    fn has_sliding_layer(&self) -> bool {
        self.layers.iter().any(|layer| layer.self_attn.is_sliding)
    }

    /// Forward over one sequence's state, projecting every position
    /// (`row == None`) or only position `row` (`[B, 1, vocab]`, #3070).
    pub(crate) fn forward_rows(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let (batch, seq_len) = (shape[0], shape[1]);
        let h0 = self.embed(input_ids);
        let dtype = mlxcel_core::array_dtype(&h0);

        let attn = &self.layers[0].self_attn;
        let attention = PrefillAttention::new(
            attn.num_heads as usize,
            attn.num_kv_heads as usize,
            attn.head_dim as usize,
        );
        // Each layer kind's mask is `None` for a decode row and wherever a
        // single row can take MLX's causal mode or native window route
        // (#3072); the layer then runs `maskless_prefill_attention`.
        let full_idx = self
            .layers
            .iter()
            .position(|l| !self.uses_rotating_cache(l));
        let rotating_idx = self.layers.iter().position(|l| self.uses_rotating_cache(l));
        let mask_full = full_idx.and_then(|idx| {
            prefill_causal_mask(seq_len, caches[idx].offset(), batch, attention, dtype)
        });
        let mask_sliding = rotating_idx.and_then(|idx| {
            prefill_sliding_window_mask(
                seq_len,
                caches[idx].offset(),
                self.sliding_window.unwrap_or(0),
                batch,
                attention,
                dtype,
                SlidingPrefillKeys::Rotating,
            )
        });
        let angles = self
            .has_sliding_layer()
            .then(|| self.rope.angles(&[caches[0].offset()], seq_len, dtype));
        let rope = angles.as_ref().map(|angles| (&self.rope, angles));
        let residual = self.use_valres.then_some(&*h0);

        let mut h: Option<UniquePtr<MlxArray>> = None;
        for (idx, layer) in self.layers.iter().enumerate() {
            let mask = if self.uses_rotating_cache(layer) {
                mask_sliding.as_deref()
            } else {
                mask_full.as_deref()
            };
            let x = h.as_deref().unwrap_or(&h0);
            h = Some(layer.forward(x, residual, rope, &mut caches[idx], mask));
        }
        let h = mlxcel_core::generate::select_row(h.expect("at least one layer"), row);
        self.project(&h)
    }

    /// One decode token per row, each row over its own layer state.
    fn forward_batched_decode(
        &self,
        input_ids: &MlxArray,
        rows: &mut [&mut [LayerState]],
    ) -> UniquePtr<MlxArray> {
        let h0 = self.embed(input_ids);
        let dtype = mlxcel_core::array_dtype(&h0);
        let offsets: Vec<i32> = rows.iter().map(|row| row[0].offset()).collect();
        let angles = self
            .has_sliding_layer()
            .then(|| self.rope.angles(&offsets, 1, dtype));
        let rope = angles.as_ref().map(|angles| (&self.rope, angles));
        let residual = self.use_valres.then_some(&*h0);
        let mut h: Option<UniquePtr<MlxArray>> = None;
        for (idx, layer) in self.layers.iter().enumerate() {
            let mut layer_rows: Vec<&mut LayerState> =
                rows.iter_mut().map(|row| &mut row[idx]).collect();
            let x = h.as_deref().unwrap_or(&h0);
            h = Some(layer.forward_batched_decode(x, residual, rope, &mut layer_rows));
        }
        self.project(&h.expect("at least one layer"))
    }
}

// LanguageModel wrapper.

/// [`RicursiveModel`] behind the `LanguageModel` trait. The id-less entry
/// points run on one fallback state; scheduler sequences arrive through
/// [`LanguageModel::forward_layer_state`] with their pool state (ADR 0010).
pub struct RicursiveWrapper {
    model: RicursiveModel,
    fallback: RefCell<Vec<LayerState>>,
}

impl RicursiveWrapper {
    pub fn new(model: RicursiveModel) -> Self {
        let fallback = RefCell::new(model.make_layer_state());
        Self { model, fallback }
    }

    pub fn model(&self) -> &RicursiveModel {
        &self.model
    }

    fn reset_fallback(&self) {
        *self.fallback.borrow_mut() = self.model.make_layer_state();
    }

    fn forward_fallback(&self, input_ids: &MlxArray, row: Option<usize>) -> UniquePtr<MlxArray> {
        let mut state = self.fallback.borrow_mut();
        self.model.forward_rows(input_ids, &mut state, row)
    }
}

impl LanguageModel for RicursiveWrapper {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_fallback(input_ids, None)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id(FAMILY, seq_id);
        }
        self.forward_fallback(input_ids, None)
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
            refuse_scheduler_owned_sequence_id(FAMILY, seq_id);
        }
        // No embeddings path: decline so the default keeps its behavior.
        if input_embeddings.is_some() {
            return None;
        }
        Some(self.forward_fallback(input_ids, Some(last_pos)))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.reset_fallback();
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        self.model.layers.len()
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(self.model.layer_kinds())
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(self.model.make_layer_state())
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(RICURSIVE_LAYER_STATE_SNAPSHOT)
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = validate_layer_state_forward(FAMILY, self.model.layers.len(), request, rows)?;
        if request.input_embeddings.is_some() {
            return Err(format!(
                "{FAMILY} forward: input embeddings are not supported"
            ));
        }
        if let [state] = rows {
            return Ok(self
                .model
                .forward_rows(request.input_ids, state, request.last_pos));
        }
        if shape[1] != 1 || request.mask.is_some() {
            if request.last_pos.is_some() {
                return Err(format!(
                    "{FAMILY} forward: a multi-row batch takes token ids and returns every \
                     position"
                ));
            }
            let mut result: Option<UniquePtr<MlxArray>> = None;
            for (row_idx, state) in rows.iter_mut().enumerate() {
                let input = mlxcel_core::slice(
                    request.input_ids,
                    &[row_idx as i32, 0],
                    &[row_idx as i32 + 1, shape[1]],
                );
                let logits = self.model.forward_rows(&input, state, None);
                result = Some(match result {
                    Some(acc) => mlxcel_core::concatenate(&acc, &logits, 0),
                    None => logits,
                });
            }
            return result.ok_or_else(|| format!("{FAMILY} forward: empty batch"));
        }
        Ok(self.model.forward_batched_decode(request.input_ids, rows))
    }

    /// No mode table: every layer keeps an FP16 `KVCache` or
    /// `RotatingKVCache`, reported so the server does not fall back to the
    /// configured table (issue #2790).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        table_less_storage_modes(self.model.layers.len(), |_| LayerStateKind::Full)
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        true
    }

    fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
        trim_fallback_layer_state(FAMILY, &self.fallback, seq, excess)
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn reset_runtime_state(&self) {
        self.reset_fallback();
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        forward_scheduler_owned_anonymous_batch(self, FAMILY, input_ids, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            refuse_scheduler_owned_sequence_id(FAMILY, seq_id);
        }
        self.forward_batched(input_ids, batch_caches, mask)
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.model.eos_token_ids.clone()
    }
}

#[cfg(test)]
#[path = "ricursive_tests.rs"]
mod tests;
