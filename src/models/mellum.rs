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

//! Mellum (Mellum 2) model implementation using mlxcel-core.
//!
//! Mellum 2 is JetBrains' sliding/full hybrid-attention MoE code model.
//!
//! Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/mellum.py
//!
//! Key features:
//! - QK-RMSNorm: `q_norm`/`k_norm` are `RMSNorm(head_dim)` applied to the
//!   reshaped per-head q/k BEFORE RoPE. All projections are bias-free.
//! - Hybrid attention driven by `layer_types[i]`:
//!   - `"full_attention"` uses a causal mask + standard `KVCache` and a
//!     **YaRN**-scaled RoPE.
//!   - `"sliding_attention"` uses a windowed mask + `RotatingKVCache` and a
//!     default RoPE.
//! - Per-layer RoPE built from the `rope_parameters` dict keyed by layer_type.
//! - Sparse MoE (softmax-routed top-k, `norm_topk_prob`) via the shared
//!   `SwitchGLU`. `mlp_layer_types` selects MoE vs dense per layer (every layer
//!   is sparse in the released checkpoint).
//! - Pre-norm residual decoder layer.
//! - Untied or tied LM head, driven by `tie_word_embeddings`.

use crate::models::model_owned::{
    KvCacheLayerModes, forward_scheduler_owned_anonymous_batch, refuse_scheduler_owned_sequence_id,
    trim_fallback_layer_state, validate_layer_state_forward,
};
use crate::models::switch_layers::{SwitchGLU, fused_moe_enabled, moe_weighted_sum};
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, SequenceId, attend_batched_rows,
};
use mlxcel_core::generate::BatchedDecodeKind;
use mlxcel_core::layers::{KVCache, RMSNorm, RotatingKVCache, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{
    PrefillAttention, SlidingPrefillKeys, prefill_causal_mask, prefill_sliding_window_mask,
};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

#[path = "mellum_mtp_block_verify.rs"]
mod mellum_mtp_block_verify;
#[cfg(test)]
#[path = "mellum_mtp_block_verify_tests.rs"]
mod mellum_mtp_block_verify_tests;
#[path = "mellum_mtp_hooks.rs"]
mod mellum_mtp_hooks;
#[path = "mellum_mtp_probe.rs"]
mod mellum_mtp_probe;
#[cfg(test)]
#[path = "mellum_mtp_verify_survey_tests.rs"]
mod mellum_mtp_verify_survey_tests;

const FULL_ATTENTION: &str = "full_attention";
const SLIDING_ATTENTION: &str = "sliding_attention";

// Configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelArgs {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,

    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,

    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,

    #[serde(default)]
    pub norm_topk_prob: bool,

    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,

    pub layer_types: Vec<String>,

    /// Per-layer-type RoPE parameters, keyed by `"full_attention"` /
    /// `"sliding_attention"`. Each value is a dict with `rope_theta` plus the
    /// optional YaRN scaling fields.
    #[serde(default)]
    pub rope_parameters: HashMap<String, serde_json::Value>,

    /// Per-layer MLP kind (`"sparse"` for MoE, anything else for dense). All
    /// layers are `"sparse"` in the released Mellum 2 checkpoint; kept so a
    /// future dense/sparse mix dispatches correctly.
    #[serde(default)]
    pub mlp_layer_types: Option<Vec<String>>,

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

fn default_tie_word_embeddings() -> bool {
    false
}

fn default_max_position_embeddings() -> usize {
    131072
}

fn default_sliding_window() -> usize {
    1024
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

    /// Whether layer `idx` is a sliding-window attention layer.
    pub(crate) fn is_sliding(&self, idx: usize) -> bool {
        self.layer_types
            .get(idx)
            .map(|t| t == SLIDING_ATTENTION)
            .unwrap_or(false)
    }

    /// Whether layer `idx` is a sparse MoE layer. Defaults to MoE when
    /// `mlp_layer_types` is absent (the released checkpoint is fully sparse).
    pub(crate) fn is_moe_layer(&self, idx: usize) -> bool {
        match &self.mlp_layer_types {
            Some(types) => types.get(idx).map(|t| t == "sparse").unwrap_or(true),
            None => true,
        }
    }

    /// RoPE base frequency for the given layer type (default 500000 when the
    /// `rope_parameters` entry is missing).
    pub(crate) fn rope_theta_for(&self, layer_type: &str) -> f32 {
        self.rope_parameters
            .get(layer_type)
            .and_then(|p| p.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(500_000.0) as f32
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        match &self.eos_token_id {
            Some(serde_json::Value::Number(n)) => {
                n.as_i64().map(|id| vec![id as i32]).unwrap_or_default()
            }
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_i64().map(|n| n as i32))
                .collect(),
            _ => Vec::new(),
        }
    }
}

/// Pre-computed YaRN RoPE frequencies plus the mscale applied to Q/K before the
/// rotation. Mirrors mlx-lm's `YarnRoPE`
/// (https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/rope_utils.py).
pub(crate) struct YarnRope {
    pub(crate) freqs: UniquePtr<MlxArray>,
    pub(crate) mscale: f32,
}

/// Build the YaRN frequencies for a `full_attention` layer from its
/// `rope_parameters` entry. Returns `None` when the entry is not a YaRN config
/// (then the layer falls back to a default RoPE).
///
/// Used by: Mellum, TeleChat3, Laguna
///
/// The accepted `rope_type` set mirrors upstream's, which groups several
/// vendor spellings onto one `YarnRoPE`
/// (<https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/rope_utils.py>
/// dispatches `"yarn"`, `"deepseek_yarn"` and `"telechat3-yarn"` identically).
/// A vendor prefix names the checkpoint that produced the config, not a
/// different algorithm, so rejecting one here would silently drop the scaling
/// and leave the model rotating at the unscaled base.
pub(crate) fn compute_yarn_rope(head_dim: usize, params: &serde_json::Value) -> Option<YarnRope> {
    let rope_type = params
        .get("rope_type")
        .or_else(|| params.get("type"))
        .and_then(|v| v.as_str())
        .unwrap_or("default");
    if !matches!(rope_type, "yarn" | "deepseek_yarn" | "telechat3-yarn") {
        return None;
    }

    let base = params
        .get("rope_theta")
        .and_then(|v| v.as_f64())
        .unwrap_or(500_000.0) as f32;
    let factor = params.get("factor").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let original_max_pos = params
        .get("original_max_position_embeddings")
        .and_then(|v| v.as_f64())
        .unwrap_or(4096.0) as f32;
    let beta_fast = params
        .get("beta_fast")
        .and_then(|v| v.as_f64())
        .unwrap_or(32.0) as f32;
    let beta_slow = params
        .get("beta_slow")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0) as f32;
    let mscale = params.get("mscale").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let mscale_all_dim = params
        .get("mscale_all_dim")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;

    let dims = head_dim as f32;
    let half_dims = head_dim / 2;

    // yarn_find_correction_dim / yarn_find_correction_range.
    let find_correction_dim = |num_rotations: f32| -> f32 {
        (dims * (original_max_pos / (num_rotations * 2.0 * std::f32::consts::PI)).ln())
            / (2.0 * base.ln())
    };
    let low = find_correction_dim(beta_fast).floor().max(0.0) as usize;
    let high = find_correction_dim(beta_slow).ceil().min(dims - 1.0) as usize;

    // yarn_get_mscale. mlx-lm derives the attention factor from mscale /
    // mscale_all_dim; the config's explicit `attention_factor` equals this value.
    let get_mscale = |scale: f32, ms: f32| -> f32 {
        if scale <= 1.0 {
            1.0
        } else {
            0.1 * ms * scale.ln() + 1.0
        }
    };
    let rope_mscale = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim);

    // yarn_linear_ramp_mask + frequency interpolation.
    let ramp_min = low as f32;
    let ramp_max = if high == low {
        high as f32 + 0.001
    } else {
        high as f32
    };
    let mut freqs_data = vec![0.0f32; half_dims];
    for (i, freq_out) in freqs_data.iter_mut().enumerate() {
        let freq_extra = base.powf((2 * i) as f32 / dims);
        let freq_inter = factor * freq_extra;
        let ramp = ((i as f32 - ramp_min) / (ramp_max - ramp_min)).clamp(0.0, 1.0);
        let freq_mask = 1.0 - ramp;
        *freq_out =
            (freq_inter * freq_extra) / (freq_inter * freq_mask + freq_extra * (1.0 - freq_mask));
    }

    Some(YarnRope {
        freqs: mlxcel_core::from_slice_f32(&freqs_data, &[half_dims as i32]),
        mscale: rope_mscale,
    })
}

// Attention with QK-RMSNorm and per-layer RoPE.
pub struct Attention {
    pub q_proj: UnifiedLinear,
    pub k_proj: UnifiedLinear,
    pub v_proj: UnifiedLinear,
    pub o_proj: UnifiedLinear,
    pub q_norm: RMSNorm,
    pub k_norm: RMSNorm,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub is_sliding: bool,
    pub window_size: i32,
    /// Default-RoPE base for sliding layers (ignored when `rope_freqs` is set).
    pub rope_base: f32,
    /// YaRN frequencies for full-attention layers (None = default RoPE).
    pub rope_freqs: Option<UniquePtr<MlxArray>>,
    pub rope_mscale: f32,
}

impl Attention {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut dyn CacheInterface,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        // Project Q, K, V.
        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        // Reshape to [batch, seq_len, n_heads, head_dim].
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        // QK-RMSNorm over head_dim, applied BEFORE transpose and RoPE.
        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);

        // Transpose to [batch, n_heads, seq_len, head_dim].
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset();

        // Apply RoPE: YaRN frequencies for full-attention layers, default RoPE
        // for sliding layers.
        let (q, k) = if let Some(ref freqs) = self.rope_freqs {
            let (q, k) = if (self.rope_mscale - 1.0).abs() > 1e-6 {
                (
                    mlxcel_core::multiply_scalar(&q, self.rope_mscale),
                    mlxcel_core::multiply_scalar(&k, self.rope_mscale),
                )
            } else {
                (q, k)
            };
            let q = mlxcel_core::fast_rope_with_freqs(&q, self.head_dim, false, 1.0, offset, freqs);
            let k = mlxcel_core::fast_rope_with_freqs(&k, self.head_dim, false, 1.0, offset, freqs);
            (q, k)
        } else {
            let q = mlxcel_core::fast_rope(&q, self.head_dim, false, self.rope_base, 1.0, offset);
            let k = mlxcel_core::fast_rope(&k, self.head_dim, false, self.rope_base, 1.0, offset);
            (q, k)
        };

        // Update KV cache and get sliced views.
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
                self.window_size,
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

        // Transpose back and reshape.
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        self.o_proj.forward(&attn_out)
    }

    pub fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut LayerState],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        // Project Q, K, V.
        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        // Reshape to [batch, seq_len, n_heads, head_dim].
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        // QK-RMSNorm over head_dim, applied BEFORE transpose and RoPE.
        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);

        // Transpose to [batch, n_heads, seq_len, head_dim].
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offsets: Vec<i32> = caches.iter().map(|c| c.offset()).collect();

        // Apply RoPE: YaRN frequencies for full-attention layers, default RoPE
        // for sliding layers.
        let (q, k) = if let Some(ref freqs) = self.rope_freqs {
            let (q, k) = if (self.rope_mscale - 1.0).abs() > 1e-6 {
                (
                    mlxcel_core::multiply_scalar(&q, self.rope_mscale),
                    mlxcel_core::multiply_scalar(&k, self.rope_mscale),
                )
            } else {
                (q, k)
            };
            let q = mlxcel_core::fast_rope_batched_with_freqs(
                &q,
                self.head_dim,
                false,
                1.0,
                &offsets,
                freqs,
            );
            let k = mlxcel_core::fast_rope_batched_with_freqs(
                &k,
                self.head_dim,
                false,
                1.0,
                &offsets,
                freqs,
            );
            (q, k)
        } else {
            let q = mlxcel_core::fast_rope_batched(
                &q,
                self.head_dim,
                false,
                self.rope_base,
                1.0,
                &offsets,
            );
            let k = mlxcel_core::fast_rope_batched(
                &k,
                self.head_dim,
                false,
                self.rope_base,
                1.0,
                &offsets,
            );
            (q, k)
        };

        // Update KV cache and get sliced views.
        let attn_out = attend_batched_rows(&q, &k, &v, caches, self.scale, None);

        // Transpose back and reshape.
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        self.o_proj.forward(&attn_out)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        layer_idx: usize,
        rope_freqs: Option<UniquePtr<MlxArray>>,
        rope_mscale: f32,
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

        let q_norm_weight = get_weight_copy(weights, &format!("{}.q_norm.weight", prefix))?;
        let k_norm_weight = get_weight_copy(weights, &format!("{}.k_norm.weight", prefix))?;

        let head_dim = args.head_dim as i32;
        let is_sliding = args.is_sliding(layer_idx);
        let layer_type = if is_sliding {
            SLIDING_ATTENTION
        } else {
            FULL_ATTENTION
        };

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm: RMSNorm::new(q_norm_weight, args.rms_norm_eps),
            k_norm: RMSNorm::new(k_norm_weight, args.rms_norm_eps),
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_key_value_heads as i32,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            is_sliding,
            window_size: if is_sliding {
                args.sliding_window as i32
            } else {
                0
            },
            rope_base: args.rope_theta_for(layer_type),
            rope_freqs,
            rope_mscale,
        })
    }
}

// Sparse MoE block (softmax-routed top-k experts).
pub struct SparseMoeBlock {
    pub gate: UnifiedLinear,
    pub switch_mlp: SwitchGLU,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
}

impl SparseMoeBlock {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden_dim = orig_shape[orig_shape.len() - 1];

        // Flatten to [n_tokens, hidden].
        let x_flat = if orig_shape.len() > 2 {
            let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[n, hidden_dim])
        } else {
            mlxcel_core::copy(x)
        };

        let logits = self.gate.forward(&x_flat);
        let (topk_indices, scores) = self.route(&logits);

        // Single-token decode: try the fused MoE expert kernel, fall back to the
        // gather path for any unsupported config (e.g. non-quantized weights).
        let result = {
            let fused = if mlxcel_core::array_shape(&x_flat)[0] == 1 && fused_moe_enabled() {
                self.switch_mlp
                    .forward_fused_kernel(&x_flat, &topk_indices, &scores)
                    .map(|out| mlxcel_core::reshape(&out, &[1, hidden_dim]))
            } else {
                None
            };
            match fused {
                Some(out) => out,
                None => self.gather_experts(&x_flat, &topk_indices, &scores),
            }
        };

        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&result, &orig_shape)
        } else {
            result
        }
    }

    /// The top-k expert ids and their routing weights for router `logits`
    /// (`[tokens, experts]`).
    ///
    /// Used by: [`Self::forward`], the batched MTP verify
    /// (`mellum_mtp_block_verify`).
    pub(super) fn route(&self, logits: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        // Router logits -> softmax routing probabilities. Use the precise
        // (f32-accumulation) softmax to match upstream mellum.py, which routes
        // with `mx.softmax(..., precise=True)` for router stability (same as olmoe).
        let gates = mlxcel_core::softmax_precise(logits, -1);

        // Top-k selection via argpartition (top-k of logits == top-k of softmax).
        let k = self.num_experts_per_tok as i32;
        let n_experts = mlxcel_core::array_shape(logits)[1];
        let kth = n_experts - k;
        let indices = mlxcel_core::argpartition(logits, kth, -1);
        let indices_shape = mlxcel_core::array_shape(&indices);
        let topk_indices =
            mlxcel_core::slice(&indices, &[0, kth], &[indices_shape[0], indices_shape[1]]);

        // Gather scores and normalize.
        let mut scores = mlxcel_core::take_along_axis(&gates, &topk_indices, -1);
        if self.norm_topk_prob {
            let sum = mlxcel_core::sum_axis(&scores, -1, true);
            scores = mlxcel_core::divide(&scores, &sum);
        }
        (topk_indices, scores)
    }

    /// The routed experts over `x_flat` (`[tokens, hidden]`) through the
    /// gather path, weighted by `scores` and summed.
    ///
    /// Used by: [`Self::forward`], the batched MTP verify.
    pub(super) fn gather_experts(
        &self,
        x_flat: &MlxArray,
        topk_indices: &MlxArray,
        scores: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let expert_out = self.switch_mlp.forward(x_flat, topk_indices);
        moe_weighted_sum(&expert_out, scores, mlxcel_core::array_dtype(x_flat))
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let gate = UnifiedLinear::from_weights(
            weights,
            &format!("{}.gate", prefix),
            args.group_size(),
            args.bits(),
        )?;
        let switch_mlp = SwitchGLU::from_weights(
            weights,
            &format!("{}.switch_mlp", prefix),
            args.group_size(),
            args.bits(),
        )?;
        Ok(Self {
            gate,
            switch_mlp,
            num_experts_per_tok: args.num_experts_per_tok,
            norm_topk_prob: args.norm_topk_prob,
        })
    }
}

// Dense MLP (SwiGLU). Only used when `mlp_layer_types` marks a layer non-sparse.
pub struct MLP {
    pub gate_proj: UnifiedLinear,
    pub up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
}

impl MLP {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();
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

pub enum MLPType {
    Dense(MLP),
    MoE(SparseMoeBlock),
}

impl MLPType {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            MLPType::Dense(mlp) => mlp.forward(x),
            MLPType::MoE(moe) => moe.forward(x),
        }
    }
}

// Decoder layer (pre-norm residual).
pub struct DecoderLayer {
    pub self_attn: Attention,
    pub mlp: MLPType,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
}

impl DecoderLayer {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut dyn CacheInterface,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward(&normed, cache, mask);
        let h = mlxcel_core::add(x, &attn_out);

        let normed = self.post_attention_layernorm.forward(&h);
        let mlp_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &mlp_out)
    }

    pub fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut LayerState],
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward_batched_decode(&normed, caches);
        let h = mlxcel_core::add(x, &attn_out);

        let normed = self.post_attention_layernorm.forward(&h);
        let mlp_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &mlp_out)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
        rope_freqs: Option<UniquePtr<MlxArray>>,
        rope_mscale: f32,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);
        Self::from_weights_with_prefix(weights, args, &prefix, layer_idx, rope_freqs, rope_mscale)
    }

    /// [`Self::from_weights`] reading the layer's tensors under `prefix`
    /// rather than `model.layers.{layer_idx}`. `layer_idx` still selects the
    /// layer's attention type and MLP kind from `args`.
    ///
    /// Used by: [`Self::from_weights`], the Mellum MTP drafter
    /// (`mellum_mtp_drafter`, issue #3263), whose one layer lives under
    /// `layers.0` after the `mtp.` prefix is stripped.
    pub(crate) fn from_weights_with_prefix(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        layer_idx: usize,
        rope_freqs: Option<UniquePtr<MlxArray>>,
        rope_mscale: f32,
    ) -> Result<Self, String> {
        let self_attn = Attention::from_weights(
            weights,
            args,
            &format!("{}.self_attn", prefix),
            layer_idx,
            rope_freqs,
            rope_mscale,
        )?;

        let mlp = if args.is_moe_layer(layer_idx) {
            MLPType::MoE(SparseMoeBlock::from_weights(
                weights,
                args,
                &format!("{}.mlp", prefix),
            )?)
        } else {
            MLPType::Dense(MLP::from_weights(
                weights,
                args,
                &format!("{}.mlp", prefix),
            )?)
        };

        let input_norm_weight =
            get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?;
        let post_norm_weight = get_weight_copy(
            weights,
            &format!("{}.post_attention_layernorm.weight", prefix),
        )?;

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm: RMSNorm::new(input_norm_weight, args.rms_norm_eps),
            post_attention_layernorm: RMSNorm::new(post_norm_weight, args.rms_norm_eps),
        })
    }
}

// Cache interface (KVCache / RotatingKVCache polymorphism).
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

fn layer_state_as_interface(state: &mut LayerState) -> &mut dyn CacheInterface {
    match state {
        LayerState::Kv(c) => c,
        LayerState::Rotating(c) => c,
        other => panic!(
            "Mellum forward over a {} layer: the layer state does not match layer_state_kinds()",
            other.storage_name()
        ),
    }
}

pub(crate) const MELLUM_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "mellum",
    label: "Mellum",
    encoding: LayerStateEncoding::Windowed {
        standard: "standard",
        rotating: "rotating",
    },
};

// Mellum model.
pub struct MellumModel {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<DecoderLayer>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    /// The sliding layers' `RotatingKVCache` window, validated at load
    /// (issue #2790).
    pub sliding_window: i32,
    pub eos_token_ids: Vec<i32>,
}

impl MellumModel {
    fn layer_kinds(&self) -> Vec<LayerStateKind> {
        self.layers
            .iter()
            .map(|layer| {
                if layer.self_attn.is_sliding {
                    LayerStateKind::sliding(self.sliding_window)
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
        let mut h = self.embed_tokens.forward(input_ids);
        for (index, layer) in self.layers.iter().enumerate() {
            let mut rows: Vec<&mut LayerState> =
                caches.iter_mut().map(|row| &mut row[index]).collect();
            h = layer.forward_batched_decode(&h, &mut rows);
        }
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
        mask_full: Option<&MlxArray>,
        mask_sliding: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, caches, mask_full, mask_sliding, None)
    }

    /// [`Self::forward`] projecting every position (`row == None`) or only
    /// position `row` (`[B, 1, vocab]`, the prefill's sampled row, #3070).
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
        mask_full: Option<&MlxArray>,
        mask_sliding: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let h = self.forward_hidden(input_ids, caches, mask_full, mask_sliding);
        self.project_rows(h, row)
    }

    /// The decoder stack over `input_ids`: the pre-final-norm hidden of
    /// every position, `[B, L, hidden]`.
    ///
    /// Used by: [`Self::forward_rows`], the MTP target hooks
    /// (`mellum_mtp_hooks`, issue #3263).
    pub(crate) fn forward_hidden(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
        mask_full: Option<&MlxArray>,
        mask_sliding: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);

        for (i, layer) in self.layers.iter().enumerate() {
            let mask = if layer.self_attn.is_sliding {
                mask_sliding
            } else {
                mask_full
            };
            h = layer.forward(&h, layer_state_as_interface(&mut caches[i]), mask);
        }
        h
    }

    /// Final norm and LM head over every position of a pre-norm hidden
    /// block (`row == None`) or over position `row` alone.
    ///
    /// Used by: [`Self::forward_rows`], the MTP target hooks.
    pub(crate) fn project_rows(
        &self,
        h: UniquePtr<MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);
        self.project_normed(&h)
    }

    /// The LM head over an already normalized hidden block.
    ///
    /// Used by: [`Self::project_rows`], the MTP target hooks.
    pub(crate) fn project_normed(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(head) = &self.lm_head {
            head.forward(h)
        } else {
            self.embed_tokens.as_linear(h)
        }
    }

    pub fn forward_with_caches(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
    ) -> UniquePtr<MlxArray> {
        self.forward_rows_with_caches(input_ids, caches, None)
    }

    /// [`Self::forward_with_caches`] for every position or for `row` alone.
    fn forward_rows_with_caches(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let h = self.forward_hidden_with_caches(input_ids, caches);
        self.project_rows(h, row)
    }

    /// [`Self::forward_hidden`] with the masks [`Self::forward_with_caches`]
    /// builds: none for a single-token decode step, the full causal and the
    /// windowed prefill masks otherwise.
    ///
    /// Used by: [`Self::forward_rows_with_caches`], the MTP target hooks.
    pub(crate) fn forward_hidden_with_caches(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let seq_len = shape[1];

        // Decode (seq_len == 1) needs no explicit mask; the fused SDPA handles
        // single-token causal/windowed attention via `window_size`.
        if seq_len == 1 {
            return self.forward_hidden(input_ids, caches, None, None);
        }

        // Prefill: build a full causal mask and a windowed mask, keyed off the
        // first cache of each kind so offsets stay correct across turns.
        let full_idx = self
            .layers
            .iter()
            .position(|l| !l.self_attn.is_sliding)
            .unwrap_or(0);
        let sliding_idx = self.layers.iter().position(|l| l.self_attn.is_sliding);

        // Each mask is `None` where a single row can take MLX's causal mode
        // or native window route instead and MLX fuses it (#3072).
        let attn = &self.layers[full_idx].self_attn;
        let attention = PrefillAttention::new(
            attn.num_heads as usize,
            attn.num_kv_heads as usize,
            attn.head_dim as usize,
        );
        let dtype = mlxcel_core::array_dtype(&self.norm.weight);
        let batch = shape[0];
        let full_offset = caches[full_idx].offset();
        let mask_full = prefill_causal_mask(seq_len, full_offset, batch, attention, dtype);

        let mask_sliding = sliding_idx.and_then(|idx| {
            // Full-width windowed mask for a fresh single-pass prefill that
            // exceeds the window (the RotatingKVCache keeps all prefill keys),
            // clamped mask otherwise. See issue #408.
            let sliding_offset = caches[idx].offset();
            prefill_sliding_window_mask(
                seq_len,
                sliding_offset,
                self.sliding_window,
                batch,
                attention,
                dtype,
                SlidingPrefillKeys::Rotating,
            )
        });

        self.forward_hidden(
            input_ids,
            caches,
            mask_full.as_ref().map(|m| m.as_ref().unwrap()),
            mask_sliding.as_ref().map(|m| m.as_ref().unwrap()),
        )
    }

    /// Create per-layer caches: `KVCache` for full-attention layers,
    /// `RotatingKVCache(max_size=sliding_window)` for sliding layers.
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

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        let mut weights = crate::models::load_text_weights(model_dir, None)?;
        // Stack per-expert tensors and drop a tied lm_head in place (no copy) so
        // the constructor sees the same pre-stacked layout as upstream.
        Self::sanitize(&mut weights, &args)?;
        let model = Self::from_weights(&weights, &args)?;
        Ok((model, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        // Compute YaRN frequencies once from the full-attention rope params, then
        // clone per full-attention layer.
        let yarn = args
            .rope_parameters
            .get(FULL_ATTENTION)
            .and_then(|p| compute_yarn_rope(args.head_dim, p));

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let (rope_freqs, rope_mscale) = if args.is_sliding(i) {
                (None, 1.0)
            } else {
                match &yarn {
                    Some(y) => (Some(mlxcel_core::copy(&y.freqs)), y.mscale),
                    None => (None, 1.0),
                }
            };
            layers.push(DecoderLayer::from_weights(
                weights,
                args,
                i,
                rope_freqs,
                rope_mscale,
            )?);
        }

        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        };

        let eos_token_ids = args.eos_token_ids();

        let sliding_window = crate::models::model_owned::cache_window(
            "Mellum",
            args.sliding_window,
            layers.iter().any(|layer| layer.self_attn.is_sliding),
        )?;

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            sliding_window,
            eos_token_ids,
        })
    }

    /// Mirror upstream `Model.sanitize`: drop a tied `lm_head.weight`, then stack
    /// per-expert `model.layers.{l}.mlp.experts.{e}.{up,down,gate}_proj.*`
    /// tensors into `...mlp.switch_mlp.{proj}.*`. A no-op when the experts are
    /// already pre-stacked (no `experts.0` weight present). Returns `Err`
    /// naming the key, the expert index and both shapes when one expert's
    /// plane differs in shape or dtype from expert 0's (issue #3320).
    pub fn sanitize(weights: &mut WeightMap, args: &ModelArgs) -> Result<(), String> {
        if args.tie_word_embeddings {
            weights.remove("lm_head.weight");
        }
        // The `-MTP` release bundles a next-token-prediction head under
        // `mtp.*` (upstream `language.py` drops it in `sanitize`). The target
        // never reads it; the MTP drafter loads it on its own (issue #3263).
        weights.retain(|name, _| !mlxcel_core::drafter::is_native_mtp_tensor_name(name));

        let probe = "model.layers.0.mlp.experts.0.up_proj.weight";
        if !weights.contains_key(probe) {
            return Ok(());
        }

        for l in 0..args.num_hidden_layers {
            if !args.is_moe_layer(l) {
                continue;
            }
            let prefix = format!("model.layers.{}", l);
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                stack_experts(weights, &prefix, proj, args.num_experts)?;
            }
        }
        Ok(())
    }
}

/// Stack `{prefix}.mlp.experts.{e}.{proj}.{suffix}` across experts into
/// `{prefix}.mlp.switch_mlp.{proj}.{suffix}` for weight/scales/biases.
///
/// Used by: [`MellumModel::sanitize`], the Mellum MTP drafter's sanitize.
pub(crate) fn stack_experts(
    weights: &mut WeightMap,
    prefix: &str,
    proj: &str,
    num_experts: usize,
) -> Result<(), String> {
    for suffix in ["weight", "scales", "biases"] {
        let first = format!("{}.mlp.experts.0.{}.{}", prefix, proj, suffix);
        if !weights.contains_key(&first) {
            continue;
        }
        let mut parts = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let key = format!("{}.mlp.experts.{}.{}.{}", prefix, e, proj, suffix);
            match weights.remove(&key) {
                Some(w) => parts.push(w),
                None => return Ok(()),
            }
        }
        // `stack_owned` aborts on a shape mismatch, so refuse one before it
        // runs (issue #3320).
        let borrowed: Vec<(usize, &MlxArray)> = parts
            .iter()
            .enumerate()
            .map(|(e, part)| (e, part.as_ref().expect("weight map holds no null handles")))
            .collect();
        crate::models::switch_layers::refuse_mismatched_expert_parts(&borrowed, |e| {
            format!("{}.mlp.experts.{}.{}.{}", prefix, e, proj, suffix)
        })?;
        let stacked = mlxcel_core::stack_owned(&parts, 0);
        weights.insert(
            format!("{}.mlp.switch_mlp.{}.{}", prefix, proj, suffix),
            stacked,
        );
    }
    Ok(())
}

pub(crate) fn get_weight_copy(
    weights: &WeightMap,
    name: &str,
) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", name))
}

// LanguageModel wrapper (scheduler-owned full/sliding caches, ADR 0010, #3325).
pub struct MellumWrapper {
    model: MellumModel,
    fallback: RefCell<Vec<LayerState>>,
    kv_cache_layer_modes: KvCacheLayerModes,
    /// MTP verify widths proven to run as one block (issue #3878).
    mtp_block_widths: crate::models::mtp_block_verify::BlockVerifyWidths,
}

impl MellumWrapper {
    pub fn new(model: MellumModel) -> Self {
        let fallback = RefCell::new(model.make_caches());
        Self {
            model,
            fallback,
            kv_cache_layer_modes: KvCacheLayerModes::new(),
            mtp_block_widths: Default::default(),
        }
    }

    fn fresh_state(&self) -> Vec<LayerState> {
        self.model
            .make_caches_with_modes(Some(&self.kv_cache_layer_modes))
    }

    pub fn reset_caches(&self) {
        *self.fallback.borrow_mut() = self.fresh_state();
    }
}

impl mlxcel_core::generate::LanguageModel for MellumWrapper {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut state = self.fallback.borrow_mut();
        self.model.forward_with_caches(input_ids, &mut state)
    }

    fn make_caches(&self) -> Vec<KVCache> {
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
        Some(MELLUM_LAYER_STATE_SNAPSHOT)
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = validate_layer_state_forward("Mellum", self.model.layers.len(), request, rows)?;
        if let [state] = rows {
            return Ok(self.model.forward_rows_with_caches(
                request.input_ids,
                state,
                request.last_pos,
            ));
        }
        if shape[1] != 1 || request.mask.is_some() {
            if request.input_embeddings.is_some() || request.last_pos.is_some() {
                return Err(
                    "Mellum forward: a multi-row batch takes token ids and returns every position"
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
            return result.ok_or_else(|| "Mellum forward: empty batch".to_string());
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
        let window = self.model.sliding_window;
        self.kv_cache_layer_modes.storage_modes(|layer_idx| {
            self.model
                .layers
                .get(layer_idx)
                .is_some_and(|layer| layer.self_attn.is_sliding)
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
        trim_fallback_layer_state("Mellum", &self.fallback, seq, excess)
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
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
            refuse_scheduler_owned_sequence_id("Mellum", seq_id);
        }
        let mut state = self.fallback.borrow_mut();
        self.model.forward_with_caches(input_ids, &mut state)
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
            refuse_scheduler_owned_sequence_id("Mellum", seq_id);
        }
        // No embeddings path: decline so the default keeps its behavior.
        if input_embeddings.is_some() {
            return None;
        }
        let mut state = self.fallback.borrow_mut();
        Some(
            self.model
                .forward_rows_with_caches(input_ids, &mut state, Some(last_pos)),
        )
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        forward_scheduler_owned_anonymous_batch(self, "Mellum", input_ids, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            refuse_scheduler_owned_sequence_id("Mellum", seq_id);
        }
        self.forward_batched(input_ids, batch_caches, mask)
    }

    fn reset_runtime_state(&self) {
        self.reset_caches();
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.model.eos_token_ids.clone()
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.model.embed_tokens.forward(input_ids))
    }

    /// The token table the bundled MTP head embeds through (issue #3263).
    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.model.embed_tokens.clone_shared())
    }

    /// The untied output head the bundled MTP head projects through.
    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        self.model.lm_head.as_ref().map(UnifiedLinear::clone_shared)
    }
}
