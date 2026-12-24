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

//! Ministral 3 model implementation using mlxcel-core
//!
//! Key features:
//! - layer_types: Vec<String> with "sliding_attention" or "full_attention"
//! - Llama 4 attention scaling per position: scale = 1 + beta * ln(1 + floor(pos / max_pos))
//! - RotatingKVCache for sliding_attention layers
//! - YaRN rotary frequencies when `rope_parameters` declares `rope_type: yarn`
//!   (every released Ministral 3 checkpoint does), as mlx-lm's `YarnRoPE`

use mlxcel_core::layers::{KVCache, RMSNorm, RotatingKVCache, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{
    PrefillAttention, SlidingPrefillKeys, prefill_causal_mask, prefill_sliding_window_mask,
};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;

use crate::models::gpt_oss_common::{YarnRopeParams, yarn_rope_freqs};
use crate::models::rope_utils::{RopeScalingKind, RopeScalingSpec};
use std::path::Path;

// Configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelArgs {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,

    #[serde(default)]
    pub head_dim: Option<usize>,

    #[serde(default)]
    pub max_position_embeddings: Option<usize>,

    #[serde(default)]
    pub num_key_value_heads: Option<usize>,

    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,

    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub layer_types: Option<Vec<String>>,

    #[serde(default)]
    pub sliding_window: Option<usize>,

    #[serde(default)]
    pub quantization: Option<Quantization>,

    /// The checkpoint's `eos_token_id` (an id or a list of ids). Absent keeps
    /// the Mistral default `[2]`; read at load by
    /// [`Ministral3Model::from_weights_with_prefix`].
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Llama 4 attention scale slope (issue #4358). Absent means 0, which is
    /// the no-op scale of 1 everywhere. A checkpoint that declares it without
    /// a positive `original_max_position_embeddings` is refused at load.
    #[serde(default)]
    pub llama_4_scaling_beta: f32,
    /// Context threshold the Llama 4 attention scale counts from. Absent means
    /// 0; it is only read when `llama_4_scaling_beta` is nonzero.
    #[serde(default)]
    pub original_max_position_embeddings: usize,
    /// `rope_type`; checkpoints also carry the legacy `type` spelling.
    #[serde(default)]
    pub rope_type: Option<String>,
    #[serde(default, rename = "type")]
    pub legacy_type: Option<String>,
    /// YaRN `factor`.
    #[serde(default)]
    pub factor: Option<f32>,
    #[serde(default)]
    pub beta_fast: Option<f32>,
    #[serde(default)]
    pub beta_slow: Option<f32>,
    #[serde(default)]
    pub mscale: Option<f32>,
    #[serde(default)]
    pub mscale_all_dim: Option<f32>,
    #[serde(default)]
    pub truncate: Option<bool>,
}

impl RopeParameters {
    /// YaRN frequencies (`dims / 2` values for `fast_rope_with_freqs`) and the
    /// q/k attention factor, or `None` when the rope is not YaRN.
    ///
    /// Mirrors mlx-lm `initialize_rope` -> `YarnRoPE`: `type` wins over
    /// `rope_type`, and the defaults are mlx-lm's (`beta_fast` 32, `beta_slow`
    /// 1, `mscale` 1, `mscale_all_dim` 0, `truncate` true).
    ///
    /// Used by: Ministral3 `Attention::from_weights`
    #[must_use]
    pub fn yarn_freqs(&self, head_dim: usize) -> Option<(Vec<f32>, f32)> {
        let kind = self
            .legacy_type
            .as_deref()
            .or(self.rope_type.as_deref())
            .unwrap_or("default");
        if kind != "yarn" {
            return None;
        }
        Some(yarn_rope_freqs(&YarnRopeParams {
            dims: head_dim,
            base: self.rope_theta,
            factor: self.factor.unwrap_or(1.0),
            original_max_position_embeddings: self.original_max_position_embeddings as f32,
            beta_fast: self.beta_fast.unwrap_or(32.0),
            beta_slow: self.beta_slow.unwrap_or(1.0),
            mscale: self.mscale.unwrap_or(1.0),
            mscale_all_dim: self.mscale_all_dim.unwrap_or(0.0),
            truncate: self.truncate.unwrap_or(true),
        }))
    }

    /// The shared RoPE block (`#4358`): `type` wins over `rope_type`, as in
    /// [`Self::yarn_freqs`], and a missing or zero
    /// `original_max_position_embeddings` stays absent so YaRN falls back to
    /// the training context instead of dividing by zero.
    pub(crate) fn scaling_spec(&self) -> RopeScalingSpec {
        RopeScalingSpec {
            rope_type: self.legacy_type.clone().or_else(|| self.rope_type.clone()),
            factor: self.factor,
            low_freq_factor: None,
            high_freq_factor: None,
            original_max_position_embeddings: (self.original_max_position_embeddings > 0)
                .then_some(self.original_max_position_embeddings as f32),
            beta_fast: self.beta_fast,
            beta_slow: self.beta_slow,
            mscale: self.mscale,
            mscale_all_dim: self.mscale_all_dim,
            attention_factor: None,
            truncate: self.truncate,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

fn default_tie_word_embeddings() -> bool {
    true
}

fn default_rope_theta() -> f32 {
    10_000.0
}

impl ModelArgs {
    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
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

    pub fn layer_types_vec(&self) -> Vec<String> {
        self.layer_types
            .clone()
            .unwrap_or_else(|| vec!["full_attention".to_string(); self.num_hidden_layers])
    }

    /// Resolve the checkpoint's `rope_parameters` through the shared RoPE path
    /// (`rope_utils::RopeScalingKind::resolve`), so `--rope-*` / `--yarn-*`
    /// operator overrides apply here as they do to the other families
    /// (issue #4358). With no override installed the table is the one
    /// `RopeParameters::yarn_freqs` builds.
    ///
    /// A nonzero `llama_4_scaling_beta` without a positive
    /// `original_max_position_embeddings` is a load error: the attention scale
    /// would divide every position by zero.
    pub(crate) fn rope_scaling_kind(&self) -> Result<RopeScalingKind, String> {
        if let Some(params) = &self.rope_parameters
            && params.llama_4_scaling_beta != 0.0
            && params.original_max_position_embeddings == 0
        {
            return Err(format!(
                "Ministral 3: rope_parameters.llama_4_scaling_beta is {} but \
                 original_max_position_embeddings is missing or not positive",
                params.llama_4_scaling_beta
            ));
        }
        let spec = self
            .rope_parameters
            .as_ref()
            .map(RopeParameters::scaling_spec);
        Ok(RopeScalingKind::resolve(
            spec.as_ref(),
            self.head_dim(),
            self.rope_parameters
                .as_ref()
                .map(|r| r.rope_theta)
                .unwrap_or(10_000.0),
            self.max_position_embeddings.map(|n| n as f32),
            "Ministral 3",
        ))
    }
}

// Llama 4 Attention Scaling.
/// Compute Llama 4 attention scale per position
/// scale = 1 + beta * ln(1 + floor(pos / max_pos))
///
/// Used by: Ministral 3 generation and the ERNIE-Image text conditioner and
/// prompt enhancer (`Ministral3Model::forward_hidden_states`),
/// Nemotron-3-Embed (`crate::models::ministral3_embedding`), which needs the
/// same schedule at offset 0 for its single bidirectional prefill, and the
/// Nemotron-Labs-Diffusion block-diffusion forward
/// (`crate::models::nemotron_labs_diffusion`).
pub(crate) fn get_llama4_attn_scale(
    size: i32,
    offset: i32,
    beta: f32,
    max_position_embeddings: usize,
) -> Vec<f32> {
    // A zero slope is the identity scale everywhere, including when the
    // checkpoint carries no positive threshold to divide by (issue #4358).
    if beta == 0.0 {
        return vec![1.0; size.max(0) as usize];
    }
    (0..size)
        .map(|i| {
            let pos = (i + offset) as f32;
            let max_pos = max_position_embeddings as f32;
            1.0 + beta * (1.0 + (pos / max_pos).floor()).ln()
        })
        .collect()
}

// Attention.
pub struct Attention {
    pub q_proj: UnifiedLinear,
    pub k_proj: UnifiedLinear,
    pub v_proj: UnifiedLinear,
    pub o_proj: UnifiedLinear,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub rope_base: f32,
    /// Position scale handed to `fast_rope`; `1.0` unless an operator override
    /// resolved a linear scheme.
    pub rope_scale: f32,
    /// YaRN (or Llama 3) frequencies; `None` rotates with `rope_base`.
    pub rope_freqs: Option<UniquePtr<MlxArray>>,
    /// YaRN attention factor applied to q and k before rotation.
    pub rope_mscale: f32,
    pub window_size: i32,
    /// The window a mask-less multi-token forward attends with
    /// (`maskless_prefill_attention`, #3072): `window_size` on a sliding
    /// layer, `0` on a full-attention one, set by the decoder layer.
    pub prefill_window: i32,
}

impl Attention {
    pub fn forward(
        &self,
        x: &MlxArray,
        attn_scale: &[f32],
        cache: &mut dyn CacheInterface,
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
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset();

        // Apply RoPE (YaRN: scale by mscale, then rotate with its frequencies)
        let q = self.rotate(&q, offset);
        let k = self.rotate(&k, offset);

        // Apply Llama 4 attention scaling.
        //
        // The scale comes from a host `&[f32]`, so it is cast to the query dtype
        // before the multiply, the way [`crate::models::llama4`] already does it.
        // Without the cast MLX promotes on the wider operand, `q` leaves this line
        // as f32, and that carries through the attention and the output projection
        // into the residual stream, after which every matmul in every later layer
        // promotes its own weight to match. Same failure as the bridge activation
        // helpers in lablup/mlxcel#1709, reached through a model file.
        // attn_scale: [seq_len] -> reshape to [1, 1, seq_len, 1] for broadcasting
        let scale_shape = vec![1, 1, l, 1];
        let scale_arr = mlxcel_core::from_slice_f32(attn_scale, &[l]);
        let scale_arr = mlxcel_core::reshape(&scale_arr, &scale_shape);
        let scale_arr = mlxcel_core::astype(&scale_arr, mlxcel_core::array_dtype(&q));
        let q = mlxcel_core::multiply(&q, &scale_arr);

        // Update KV cache and get sliced views
        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        // Scaled dot-product attention (handles GQA expansion internally). A
        // mask-less multi-token forward is a single-row prefill whose model
        // left the mask to MLX's causal mode or native window route (#3072).
        let attn_out = if l > 1 && mask.is_none() {
            mlxcel_core::maskless_prefill_attention(
                &q,
                &cache_k,
                &cache_v,
                self.scale,
                self.prefill_window,
            )
        } else if l > 1 {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q,
                    &cache_k,
                    &cache_v,
                    self.scale,
                    mask_ptr,
                    0.0,
                    self.window_size,
                )
            }
        } else {
            mlxcel_core::causal_attention(&q, &cache_k, &cache_v, self.scale, 0.0, self.window_size)
        };

        // Transpose back and reshape
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        // Output projection
        self.o_proj.forward(&attn_out)
    }

    /// RoPE for `x` `[B, heads, L, head_dim]` starting at position `offset`.
    /// YaRN scales by `rope_mscale` and rotates with `rope_freqs`; otherwise
    /// `x` rotates with `rope_base`.
    ///
    /// Used by: `Attention::forward` (Ministral 3) and the Nemotron-Labs-Diffusion
    /// block-diffusion layer forward (`crate::models::nemotron_labs_diffusion`).
    pub(crate) fn rotate(&self, x: &MlxArray, offset: i32) -> UniquePtr<MlxArray> {
        if let Some(freqs) = self.rope_freqs.as_ref() {
            let scaled;
            let x = if (self.rope_mscale - 1.0).abs() > 1e-6 {
                scaled = mlxcel_core::multiply_scalar(x, self.rope_mscale);
                &*scaled
            } else {
                x
            };
            mlxcel_core::fast_rope_with_freqs(
                x,
                self.head_dim,
                false,
                self.rope_scale,
                offset,
                freqs,
            )
        } else {
            mlxcel_core::fast_rope(
                x,
                self.head_dim,
                false,
                self.rope_base,
                self.rope_scale,
                offset,
            )
        }
    }

    pub fn forward_batched_decode(
        &self,
        x: &MlxArray,
        attn_scale: &[f32],
        caches: &mut [&mut LayerState],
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
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offsets: Vec<i32> = caches.iter().map(|c| c.offset()).collect();

        // Apply RoPE per row (YaRN as in `forward`)
        let (q, k) = if let Some(freqs) = self.rope_freqs.as_ref() {
            let (q, k) = if (self.rope_mscale - 1.0).abs() > 1e-6 {
                (
                    mlxcel_core::multiply_scalar(&q, self.rope_mscale),
                    mlxcel_core::multiply_scalar(&k, self.rope_mscale),
                )
            } else {
                (q, k)
            };
            (
                mlxcel_core::fast_rope_batched_with_freqs(
                    &q,
                    self.head_dim,
                    false,
                    self.rope_scale,
                    &offsets,
                    freqs,
                ),
                mlxcel_core::fast_rope_batched_with_freqs(
                    &k,
                    self.head_dim,
                    false,
                    self.rope_scale,
                    &offsets,
                    freqs,
                ),
            )
        } else {
            (
                mlxcel_core::fast_rope_batched(
                    &q,
                    self.head_dim,
                    false,
                    self.rope_base,
                    1.0,
                    &offsets,
                ),
                mlxcel_core::fast_rope_batched(
                    &k,
                    self.head_dim,
                    false,
                    self.rope_base,
                    1.0,
                    &offsets,
                ),
            )
        };

        // Per-row position scaling stays in the query dtype.
        let scale_shape = vec![b, 1, 1, 1];
        let scale_arr = mlxcel_core::from_slice_f32(attn_scale, &[b]);
        let scale_arr = mlxcel_core::reshape(&scale_arr, &scale_shape);
        let scale_arr = mlxcel_core::astype(&scale_arr, mlxcel_core::array_dtype(&q));
        let q = mlxcel_core::multiply(&q, &scale_arr);

        // Update KV cache and get sliced views
        // Preserve the single-row window hint, including full-cache layers.
        let mut adapters: Vec<_> = caches
            .iter_mut()
            .map(|cache| DecodeAttentionCache {
                cache,
                window: self.window_size,
            })
            .collect();
        let mut rows: Vec<_> = adapters.iter_mut().collect();
        let attn_out = attend_batched_rows(&q, &k, &v, &mut rows, self.scale, None);

        // Transpose back and reshape
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        // Output projection
        self.o_proj.forward(&attn_out)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let rope = args.rope_scaling_kind()?;
        Self::from_weights_with_rope(weights, args, prefix, &rope)
    }

    pub(crate) fn from_weights_with_rope(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        rope: &RopeScalingKind,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let q_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.q_proj", prefix), group_size, bits)?;
        let k_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.k_proj", prefix), group_size, bits)?;
        let v_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.v_proj", prefix), group_size, bits)?;
        let o_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.o_proj", prefix), group_size, bits)?;

        let head_dim = args.head_dim() as i32;
        let scale = 1.0 / (head_dim as f32).sqrt();

        // One resolved RoPE per model; each layer duplicates the evaluated
        // table. An operator `--rope-*` / `--yarn-*` override is applied by
        // `RopeScalingKind::resolve` before the table is built (#4358).
        let rope = rope.duplicate();
        let rope_base = crate::models::rope_overrides::resolve_base(
            args.rope_parameters
                .as_ref()
                .map(|r| r.rope_theta)
                .unwrap_or(10_000.0),
        );
        let rope_scale = rope.scale();
        let rope_mscale = rope.attn_scale();
        let rope_freqs = match rope {
            RopeScalingKind::Llama3 { freqs } | RopeScalingKind::Yarn { freqs, .. } => Some(freqs),
            _ => None,
        };

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_kv_heads() as i32,
            head_dim,
            scale,
            rope_base,
            rope_scale,
            rope_freqs,
            rope_mscale,
            window_size: args.sliding_window.map(|w| w as i32).unwrap_or(0),
            prefill_window: 0,
        })
    }
}

// MLP.
pub struct MLP {
    pub gate_proj: UnifiedLinear,
    pub up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
}

impl MLP {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // SiLU(gate_proj(x)) * up_proj(x)
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);

        // SiLU activation
        let gate_silu = mlxcel_core::silu(&gate);

        // Element-wise product
        let activated = mlxcel_core::multiply(&gate_silu, &up);

        // Down projection
        self.down_proj.forward(&activated)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let gate_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.gate_proj", prefix),
            group_size,
            bits,
        )?;
        let up_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.up_proj", prefix), group_size, bits)?;
        let down_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.down_proj", prefix),
            group_size,
            bits,
        )?;

        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }
}

// Transformer Block.
pub struct TransformerBlock {
    pub self_attn: Attention,
    pub mlp: MLP,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
    pub use_sliding: bool,
}

impl TransformerBlock {
    pub fn forward(
        &self,
        x: &MlxArray,
        attn_scale: &[f32],
        cache: &mut dyn CacheInterface,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Pre-norm attention
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward(&normed, attn_scale, cache, mask);
        let h = mlxcel_core::add(x, &attn_out);

        // Pre-norm FFN
        let normed = self.post_attention_layernorm.forward(&h);
        let ff_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &ff_out)
    }

    pub fn forward_batched_decode(
        &self,
        x: &MlxArray,
        attn_scale: &[f32],
        caches: &mut [&mut LayerState],
    ) -> UniquePtr<MlxArray> {
        // Pre-norm attention
        let normed = self.input_layernorm.forward(x);
        let attn_out = self
            .self_attn
            .forward_batched_decode(&normed, attn_scale, caches);
        let h = mlxcel_core::add(x, &attn_out);

        // Pre-norm FFN
        let normed = self.post_attention_layernorm.forward(&h);
        let ff_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &ff_out)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
        use_sliding: bool,
    ) -> Result<Self, String> {
        Self::from_weights_with_prefix(weights, args, layer_idx, use_sliding, "")
    }

    pub fn from_weights_with_prefix(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
        use_sliding: bool,
        model_prefix: &str,
    ) -> Result<Self, String> {
        let rope = args.rope_scaling_kind()?;
        Self::from_weights_with_rope(weights, args, layer_idx, use_sliding, model_prefix, &rope)
    }

    pub(crate) fn from_weights_with_rope(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
        use_sliding: bool,
        model_prefix: &str,
        rope: &RopeScalingKind,
    ) -> Result<Self, String> {
        let prefix = format!("{}model.layers.{}", model_prefix, layer_idx);

        let mut self_attn = Attention::from_weights_with_rope(
            weights,
            args,
            &format!("{}.self_attn", prefix),
            rope,
        )?;
        if use_sliding {
            self_attn.prefill_window = self_attn.window_size;
        }
        let mlp = MLP::from_weights(weights, args, &format!("{}.mlp", prefix))?;

        let input_norm_weight =
            get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?;
        let post_attn_norm_weight = get_weight_copy(
            weights,
            &format!("{}.post_attention_layernorm.weight", prefix),
        )?;

        let input_layernorm = RMSNorm::new(input_norm_weight, args.rms_norm_eps);
        let post_attention_layernorm = RMSNorm::new(post_attn_norm_weight, args.rms_norm_eps);

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            use_sliding,
        })
    }
}

// Cache Interface.
pub trait CacheInterface {
    fn offset(&self) -> i32;
    fn update_and_fetch(
        &mut self,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>);
}

impl CacheInterface for KVCache {
    fn offset(&self) -> i32 {
        self.offset
    }

    fn update_and_fetch(
        &mut self,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.update_and_fetch(k, v)
    }
}

impl CacheInterface for RotatingKVCache {
    fn offset(&self) -> i32 {
        self.offset
    }

    fn update_and_fetch(
        &mut self,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.update_and_fetch(k, v)
    }
}

pub(crate) fn layer_state_as_interface(state: &mut LayerState) -> &mut dyn CacheInterface {
    match state {
        LayerState::Kv(c) => c,
        LayerState::Rotating(c) => c,
        other => panic!(
            "Ministral 3 forward over a {} layer: the layer state does not match layer_state_kinds()",
            other.storage_name()
        ),
    }
}

pub(crate) const MINISTRAL3_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "ministral3",
    label: "Ministral 3",
    encoding: LayerStateEncoding::Windowed {
        standard: "standard",
        rotating: "rotating",
    },
};

// Ministral3 Model.
pub struct Ministral3Model {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<TransformerBlock>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    pub sliding_window: Option<usize>,
    pub rope_params: Option<RopeParameters>,
    /// EOS ids parsed from `eos_token_id` at load (default `[2]`);
    /// [`Ministral3Wrapper::new`] seeds its stop list from this.
    pub eos_token_ids: Vec<i32>,
    /// The window the sliding layers' `RotatingKVCache`s are built with
    /// (`sliding_window`, default 512), validated at load (issue #2790).
    /// The embedding path reads it for its bidirectional band (issue #2798).
    pub(crate) sliding_cache_window: i32,
}

impl Ministral3Model {
    pub(crate) fn layer_kinds(&self) -> Vec<LayerStateKind> {
        self.layers
            .iter()
            .map(|layer| {
                if layer.use_sliding {
                    LayerStateKind::sliding(self.sliding_cache_window)
                } else {
                    LayerStateKind::Full
                }
            })
            .collect()
    }

    fn forward_batched_decode_with_state(
        &self,
        input_ids: &MlxArray,
        caches: &mut [&mut [LayerState]],
    ) -> UniquePtr<MlxArray> {
        let offsets: Vec<i32> = caches.iter().map(|row| row[0].offset()).collect();
        let attn_scale: Vec<f32> = offsets
            .iter()
            .map(|&offset| {
                self.rope_params.as_ref().map_or(1.0, |params| {
                    get_llama4_attn_scale(
                        1,
                        offset,
                        params.llama_4_scaling_beta,
                        params.original_max_position_embeddings,
                    )[0]
                })
            })
            .collect();
        let mut h = self.embed_tokens.forward(input_ids);
        for (index, layer) in self.layers.iter().enumerate() {
            let mut rows: Vec<&mut LayerState> =
                caches.iter_mut().map(|row| &mut row[index]).collect();
            h = layer.forward_batched_decode(&h, &attn_scale, &mut rows);
        }
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    /// Forward pass through the entire model
    ///
    /// Used by: `Ministral3Wrapper` (Ministral 3 generation).
    pub fn forward_with_caches(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
    ) -> UniquePtr<MlxArray> {
        self.forward_with_caches_and_embeddings(input_ids, None, caches, None)
    }

    /// [`Self::forward_with_caches`] with precomputed input embeddings (the
    /// VLM prefill route, #4358) and an optional external mask. The mask is
    /// only read when embeddings are supplied; a text forward builds its own
    /// causal and sliding-window masks.
    pub(crate) fn forward_with_caches_and_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [LayerState],
        external_mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_states_unchecked(
            input_ids,
            input_embeddings,
            caches,
            self.layers.len(),
            true,
            external_mask,
        );

        // LM head
        if let Some(head) = &self.lm_head {
            head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    /// [`Self::forward_with_caches`] for position `last_pos` alone:
    /// `[B, 1, vocab]`. Every layer runs over the whole input; the row is
    /// sliced before the final norm and the LM head (#3070).
    fn last_logits_with_caches(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits_with_caches_and_embeddings(input_ids, None, caches, None, last_pos)
    }

    /// [`Self::last_logits_with_caches`] with precomputed input embeddings
    /// (#4358).
    pub(crate) fn last_logits_with_caches_and_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [LayerState],
        external_mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_states_unchecked(
            input_ids,
            input_embeddings,
            caches,
            self.layers.len(),
            false,
            external_mask,
        );
        let h = mlxcel_core::generate::logits_at_position(&h, last_pos);
        let h = self.norm.forward(&h);
        if let Some(head) = &self.lm_head {
            head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    /// Hidden states after the embedding and the first `num_layers` decoder
    /// layers (`None` runs them all), with the final norm applied when
    /// `final_norm` is set: `[B, L, hidden_size]`, no LM head.
    ///
    /// `caches` must hold at least `num_layers` entries; only those are
    /// advanced. Masks, offsets and the Llama 4 attention scale are built
    /// exactly as [`Self::forward_with_caches`] builds them, which is this
    /// function with every layer and the final norm followed by the head.
    ///
    /// The full-attention mask index is searched over all layers, not just the
    /// first `num_layers`: a truncation that drops the only full-attention
    /// layer (or the only sliding one) still builds the mask for it, so such a
    /// checkpoint must not be truncated this way.
    ///
    /// Used by: [`Self::forward_with_caches`], `Self::last_logits_with_caches`,
    /// the ERNIE-Image text conditioner
    /// (`num_layers = layers - 1`, no final norm) and prompt enhancer
    /// (`crate::imagegen::ernie_image`).
    pub fn forward_hidden_states(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
        num_layers: Option<usize>,
        final_norm: bool,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let num_layers = num_layers.unwrap_or(self.layers.len());
        if num_layers > self.layers.len() {
            return Err(format!(
                "Ministral 3 has {} layers, cannot run {num_layers}",
                self.layers.len()
            ));
        }
        if caches.len() < num_layers {
            return Err(format!(
                "Ministral 3 needs {num_layers} caches, got {}",
                caches.len()
            ));
        }
        Ok(self.hidden_states_unchecked(input_ids, None, caches, num_layers, final_norm, None))
    }

    /// The body of [`Self::forward_hidden_states`]; the caller has checked
    /// `num_layers <= layers.len()` and `caches.len() >= num_layers`.
    fn hidden_states_unchecked(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [LayerState],
        num_layers: usize,
        final_norm: bool,
        external_mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Find indices for mask creation
        let fa_idx = self.layers.iter().position(|l| !l.use_sliding).unwrap_or(0);
        let swa_idx = self.layers.iter().position(|l| l.use_sliding);

        // Get offsets
        let fa_offset = caches[fa_idx].offset();
        let swa_offset = swa_idx.map(|idx| caches[idx].offset()).unwrap_or(0);

        // Embed tokens first so seq_len is derived from h (matching upstream mlx-vlm fix:
        // use h.shape[1] instead of inputs.shape[1] for attn_scale computation, since
        // h may differ from inputs when inputs_embeds are provided in VLM contexts)
        let mut h = if let Some(embeddings) = input_embeddings {
            mlxcel_core::copy(embeddings)
        } else {
            self.embed_tokens.forward(input_ids)
        };

        let h_shape = mlxcel_core::array_shape(&h);
        let seq_len = h_shape[1];

        // Create masks. Each is `None` for a decode row and where a single
        // row can take MLX's causal mode or native window route instead and
        // MLX fuses it (#3072).
        let attn = &self.layers[fa_idx].self_attn;
        let attention = PrefillAttention::new(
            attn.num_heads as usize,
            attn.num_kv_heads as usize,
            attn.head_dim as usize,
        );
        let dtype = mlxcel_core::array_dtype(&h);
        let batch = h_shape[0];
        // An external mask belongs to an embedding (VLM) prefill; a text
        // forward ignores it and builds its own masks. Sliding layers take the
        // external mask intersected with their window band, as Gemma 3 does.
        let (fa_mask, swa_mask) = if let Some(external) = external_mask {
            let sliding = swa_idx.and_then(|_| {
                crate::models::gemma3::external_mask_with_window_band(
                    external,
                    self.sliding_window.unwrap_or(512) as i32,
                )
            });
            (Some(mlxcel_core::copy(external)), sliding)
        } else {
            let fa = prefill_causal_mask(seq_len, fa_offset, batch, attention, dtype);
            let swa = swa_idx.and_then(|_| {
                // Full-width windowed mask for a fresh single-pass prefill that
                // exceeds the window (RotatingKVCache keeps all prefill keys),
                // clamped mask otherwise. See issue #408.
                let max_cache = self.sliding_window.map(|w| w as i32).unwrap_or(i32::MAX);
                prefill_sliding_window_mask(
                    seq_len,
                    swa_offset,
                    max_cache,
                    batch,
                    attention,
                    dtype,
                    SlidingPrefillKeys::Rotating,
                )
            });
            (fa, swa)
        };

        // Compute Llama 4 attention scale using h.shape[1] (after embedding)
        let attn_scale = if let Some(ref params) = self.rope_params {
            get_llama4_attn_scale(
                seq_len,
                fa_offset,
                params.llama_4_scaling_beta,
                params.original_max_position_embeddings,
            )
        } else {
            vec![1.0; seq_len as usize]
        };

        // Pass through transformer layers
        let external = external_mask.is_some();
        for (i, layer) in self.layers.iter().take(num_layers).enumerate() {
            let mask = if layer.use_sliding {
                if external {
                    swa_mask
                        .as_ref()
                        .or(fa_mask.as_ref())
                        .map(|m| m.as_ref().unwrap())
                } else {
                    swa_mask.as_ref().map(|m| m.as_ref().unwrap())
                }
            } else {
                fa_mask.as_ref().map(|m| m.as_ref().unwrap())
            };
            h = layer.forward(
                &h,
                &attn_scale,
                layer_state_as_interface(&mut caches[i]),
                mask,
            );
        }

        // Final norm
        if final_norm { self.norm.forward(&h) } else { h }
    }

    /// One bidirectional pass over `input_ids` with the final norm applied:
    /// `[B, L, hidden_size]`, no head.
    ///
    /// `attention_mask` is the `[B, L]` int32 padding mask (`1` = real
    /// token). Every full-attention layer sees
    /// `create_bidirectional_padding_mask`, and a declared
    /// `sliding_attention` layer sees `create_bidirectional_window_mask`
    /// over the validated `sliding_cache_window`. The Llama 4 attention scale
    /// is computed at offset 0 and the caches are fresh, so every call is one
    /// prefill starting at position 0 and a right-padded batch reproduces the
    /// unpadded single row.
    ///
    /// Used by: Nemotron-3-Embed (`ministral3_embedding.rs`) and the
    /// Nemotron 3.5 Decision scorer (`crate::decision::nemotron_decision`).
    pub(crate) fn forward_bidirectional_hidden(
        &self,
        input_ids: &MlxArray,
        attention_mask: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        let seq_len = mlxcel_core::array_shape(&h)[1];

        // Offset 0: one prefill per call, so position `i` is token `i`.
        let attn_scale = match &self.rope_params {
            Some(params) => get_llama4_attn_scale(
                seq_len,
                0,
                params.llama_4_scaling_beta,
                params.original_max_position_embeddings,
            ),
            None => vec![1.0; seq_len as usize],
        };

        let full_mask = mlxcel_core::utils::create_bidirectional_padding_mask(attention_mask);
        let has_sliding = self.layers.iter().any(|layer| layer.use_sliding);
        // The window was validated by `Self::from_weights`, so the band reuses
        // that `i32` rather than casting the raw config value (issue #2798).
        let window_mask = has_sliding.then(|| {
            mlxcel_core::utils::create_bidirectional_window_mask(
                attention_mask,
                self.sliding_cache_window,
            )
        });

        let mut caches = self.make_caches();
        for (i, layer) in self.layers.iter().enumerate() {
            let mask: &MlxArray = if layer.use_sliding {
                window_mask.as_deref().unwrap_or(&full_mask)
            } else {
                &full_mask
            };
            h = layer.forward(
                &h,
                &attn_scale,
                layer_state_as_interface(&mut caches[i]),
                Some(mask),
            );
        }
        self.norm.forward(&h)
    }

    /// Create KV caches for all layers
    pub fn make_caches(&self) -> Vec<LayerState> {
        self.make_caches_with_modes(None)
    }

    /// [`Self::make_caches`] with every layer stored in its resolved KV cache
    /// mode; `None` keeps all layers FP16.
    pub(crate) fn make_caches_with_modes(
        &self,
        modes: Option<&KvCacheLayerModes>,
    ) -> Vec<LayerState> {
        match modes {
            Some(modes) => modes.build_layer_state(&self.layer_kinds()),
            None => self
                .layer_kinds()
                .into_iter()
                .map(|kind| LayerState::new(&kind, KVCacheMode::Fp16))
                .collect(),
        }
    }

    /// Load model from directory
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();

        // Load config
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let mut config: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;
        let per_tensor_fp8 = crate::models::per_tensor_fp8_declared(&config);
        crate::models::merge_per_tensor_fp8_quantization(&mut config)?;
        let args: ModelArgs = serde_json::from_value(config)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        // Load weights
        let mut weights = crate::models::load_text_weights(model_dir, None)?;
        if per_tensor_fp8 {
            crate::models::rewrite_per_tensor_fp8(&mut weights)?;
        }

        // Create model
        let model = Self::from_weights(&weights, &args)?;

        Ok((model, args))
    }

    /// Load model from VLM wrapper directory (extracts text_config)
    pub fn load_from_text_config<P: AsRef<Path>>(
        model_dir: P,
    ) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();

        // Load config and extract text_config
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let config: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        let mut text_config = crate::models::config::ministral3_text_config(&config)?;
        // A per-tensor FP8 checkpoint declares its quantization as
        // `quantization_config` on the wrapper, which this route does not
        // inherit, so the declaration is read from the wrapper and the `mxfp8`
        // block the rewritten planes are read with goes into the text config
        // (issue #3239). An explicit `quantization` still wins.
        let per_tensor_fp8 = crate::models::per_tensor_fp8_declared(&config);
        crate::models::merge_per_tensor_fp8_quantization_into(&config, &mut text_config)?;
        let args: ModelArgs = serde_json::from_value(text_config)
            .map_err(|e| format!("Failed to parse text_config: {}", e))?;

        // Load weights - VLM weights have language_model. prefix
        let mut weights = crate::models::load_text_weights(model_dir, None)?;
        if per_tensor_fp8 {
            crate::models::rewrite_per_tensor_fp8(&mut weights)?;
        }

        // Create model with language_model. prefix
        let model = Self::from_weights_with_prefix(&weights, &args, "language_model.")?;

        Ok((model, args))
    }

    /// Create model from loaded weights
    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        Self::from_weights_with_prefix(weights, args, "")
    }

    /// Create model from loaded weights with optional prefix (for VLM wrappers)
    pub fn from_weights_with_prefix(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        // Validate the Llama 4 attention-scale threshold and resolve RoPE once
        // for the whole model: each layer duplicates the evaluated table
        // (issue #4358).
        let rope = args.rope_scaling_kind()?;
        let eos_token_ids = match crate::loading::checked_eos_token_ids(args.eos_token_id.as_ref())?
        {
            ids if ids.is_empty() => vec![2],
            ids => ids,
        };

        // Load quantized embedding
        let embed_tokens = UnifiedEmbedding::from_weights(
            weights,
            &format!("{}model.embed_tokens", prefix),
            group_size,
            bits,
        )?;

        // Get layer types
        let layer_types = args.layer_types_vec();

        // Load layers
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for (i, layer_type) in layer_types.iter().enumerate() {
            let use_sliding = layer_type == "sliding_attention";
            let layer = TransformerBlock::from_weights_with_rope(
                weights,
                args,
                i,
                use_sliding,
                prefix,
                &rope,
            )?;
            layers.push(layer);
        }

        let sliding_cache_window = crate::models::model_owned::cache_window(
            "Ministral 3",
            args.sliding_window.unwrap_or(512),
            layers.iter().any(|layer| layer.use_sliding),
        )?;

        // Load final norm
        let norm_weight = get_weight_copy(weights, &format!("{}model.norm.weight", prefix))?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        // Load LM head (or use tied embeddings)
        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(
                weights,
                &format!("{}lm_head", prefix),
                group_size,
                bits,
            )?)
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            sliding_window: args.sliding_window,
            rope_params: args.rope_parameters.clone(),
            eos_token_ids,
            sliding_cache_window,
        })
    }
}

// Helper Functions.
fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", name))
}

// LanguageModel trait implementation.
use crate::models::model_owned::{
    KvCacheLayerModes, forward_scheduler_owned_anonymous_batch, refuse_scheduler_owned_sequence_id,
    trim_fallback_layer_state, validate_layer_state_forward,
};
use mlxcel_core::cache::{
    KVCacheMode, KvAttention, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, SequenceId, attend_batched_rows,
};
use mlxcel_core::generate::BatchedDecodeKind;
use std::cell::RefCell;

/// Wrapper for Ministral3Model that implements LanguageModel trait.
/// Per-sequence sliding/full cache state is scheduler-owned (ADR 0010, #3325).
pub struct Ministral3Wrapper {
    model: Ministral3Model,
    fallback: RefCell<Vec<LayerState>>,
    kv_cache_layer_modes: KvCacheLayerModes,
    eos_token_ids: Vec<i32>,
}

impl Ministral3Wrapper {
    pub fn new(model: Ministral3Model) -> Self {
        let fallback = RefCell::new(model.make_caches());
        let eos_token_ids = model.eos_token_ids.clone();
        Self {
            model,
            fallback,
            kv_cache_layer_modes: KvCacheLayerModes::new(),
            eos_token_ids,
        }
    }

    /// Replace the built-in Mistral EOS (`2`) with a checkpoint's own set.
    ///
    /// Used by: Nemotron-Labs-Diffusion, whose EOS is `<|im_end|>` (11).
    pub fn with_eos_token_ids(mut self, eos_token_ids: Vec<i32>) -> Self {
        self.eos_token_ids = eos_token_ids;
        self
    }

    /// The wrapped decoder.
    ///
    /// Used by: Nemotron-Labs-Diffusion's block-diffusion engine, which runs
    /// its own forwards over the same layers.
    pub(crate) fn model(&self) -> &Ministral3Model {
        &self.model
    }

    fn fresh_state(&self) -> Vec<LayerState> {
        self.model
            .make_caches_with_modes(Some(&self.kv_cache_layer_modes))
    }

    pub fn reset_caches(&self) {
        *self.fallback.borrow_mut() = self.fresh_state();
    }
}

impl mlxcel_core::generate::LanguageModel for Ministral3Wrapper {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [mlxcel_core::layers::KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut state = self.fallback.borrow_mut();
        self.model.forward_with_caches(input_ids, &mut state)
    }

    fn make_caches(&self) -> Vec<mlxcel_core::layers::KVCache> {
        self.reset_caches();
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        self.model.layers.len()
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(self.model.layer_kinds())
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(self.fresh_state())
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(MINISTRAL3_LAYER_STATE_SNAPSHOT)
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape =
            validate_layer_state_forward("Ministral 3", self.model.layers.len(), request, rows)?;
        // The external mask belongs to an embedding (VLM) prefill only, as in
        // Gemma 3: a text forward builds its own masks (#4358).
        let mask = request.input_embeddings.and(request.mask);
        if let [state] = rows {
            return Ok(match request.last_pos {
                Some(last_pos) => self.model.last_logits_with_caches_and_embeddings(
                    request.input_ids,
                    request.input_embeddings,
                    state,
                    mask,
                    last_pos,
                ),
                None => self.model.forward_with_caches_and_embeddings(
                    request.input_ids,
                    request.input_embeddings,
                    state,
                    mask,
                ),
            });
        }
        if shape[1] != 1 || request.mask.is_some() {
            if request.input_embeddings.is_some() || request.last_pos.is_some() {
                return Err(
                    "Ministral 3 forward: a multi-row batch takes token ids and returns every position"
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
                let logits = self.model.forward_with_caches(&input, state);
                result = Some(match result {
                    Some(acc) => mlxcel_core::concatenate(&acc, &logits, 0),
                    None => logits,
                });
            }
            return result.ok_or_else(|| "Ministral 3 forward: empty batch".to_string());
        }
        Ok(self
            .model
            .forward_batched_decode_with_state(request.input_ids, rows))
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        self.reset_caches();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// Sliding layers hold a `RotatingKVCache`, which stores FP16 for every
    /// mode but an aligned `Turbo4Asym` (issue #2783).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        let window = self.model.sliding_cache_window;
        self.kv_cache_layer_modes.storage_modes(|layer_idx| {
            self.model
                .layers
                .get(layer_idx)
                .is_some_and(|layer| layer.use_sliding)
                .then_some(window)
                .map_or(LayerStateKind::Full, LayerStateKind::sliding)
        })
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        self.kv_cache_layer_modes
            .supports_padded_prefill(&self.model.layer_kinds())
    }

    fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
        trim_fallback_layer_state("Ministral 3", &self.fallback, seq, excess)
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    /// Decode lookahead teardown rewinds every layer through
    /// [`LayerState::rewind_decode_appends`] (issue #4358). A sliding layer
    /// keeps a rotating window whose undo history this wrapper does not record,
    /// so a layout with any sliding layer refuses the hint and stays on the
    /// non-rewinding chain.
    fn supports_decode_lookahead_rewind(&self) -> bool {
        self.model.layers.iter().all(|layer| !layer.use_sliding)
    }

    fn reset_runtime_state(&self) {
        self.reset_caches();
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Ministral 3", seq_id);
        }
        let mut state = self.fallback.borrow_mut();
        self.model.forward_with_caches(input_ids, &mut state)
    }

    /// RAW token embeddings, before the LM head or any scaling, for the VLM
    /// merge (#4358).
    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.model.embed_tokens.forward(input_ids))
    }

    /// Embedding prefill (VLM images) over the fallback slot. The mask is the
    /// VLM's 4D mask, applied only alongside embeddings.
    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut state = self.fallback.borrow_mut();
        self.model.forward_with_caches_and_embeddings(
            input_ids,
            input_embeddings,
            &mut state,
            input_embeddings.and(mask),
        )
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Ministral 3", seq_id);
        }
        self.forward_with_embeddings(input_ids, input_embeddings, _caches, mask)
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_last_logits_with_sequence_id(input_ids, None, caches, mask, last_pos)
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Ministral 3", seq_id);
        }
        let mut state = self.fallback.borrow_mut();
        self.model
            .last_logits_with_caches(input_ids, &mut state, last_pos)
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Ministral 3", seq_id);
        }
        let mut state = self.fallback.borrow_mut();
        self.model.last_logits_with_caches_and_embeddings(
            input_ids,
            input_embeddings,
            &mut state,
            input_embeddings.and(mask),
            last_pos,
        )
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("Ministral 3", seq_id);
        }
        let mut state = self.fallback.borrow_mut();
        Some(match input_embeddings {
            Some(embeddings) => self.model.last_logits_with_caches_and_embeddings(
                input_ids,
                Some(embeddings),
                &mut state,
                mask,
                last_pos,
            ),
            None => self
                .model
                .last_logits_with_caches(input_ids, &mut state, last_pos),
        })
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        forward_scheduler_owned_anonymous_batch(self, "Ministral 3", input_ids, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            refuse_scheduler_owned_sequence_id("Ministral 3", seq_id);
        }
        self.forward_batched(input_ids, batch_caches, mask)
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}

// The legacy Ministral attention passes its window hint on full layers too.
// Keep that graph's visible KV span while sharing projections across rows.
struct DecodeAttentionCache<'a> {
    cache: &'a mut LayerState,
    window: i32,
}
impl KvAttention for DecodeAttentionCache<'_> {
    fn attend(
        &mut self,
        q: &MlxArray,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
        scale: f32,
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let (k, v) = layer_state_as_interface(self.cache).update_and_fetch(k, v);
        mlxcel_core::causal_attention(q, &k, &v, scale, 0.0, self.window)
    }
}

#[cfg(test)]
#[path = "ministral3_tests.rs"]
mod tests;
