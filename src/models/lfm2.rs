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

//! LiquidAI LFM2 and LFM2-MoE (Liquid Foundation Models) implementation.
//!
//! LFM2 is a hybrid decoder. Each layer is EITHER a full-attention layer (when
//! its index is in `full_attn_idxs`, derived from `layer_types == "full_attention"`)
//! OR a gated short-convolution (`ShortConv`) layer; every layer then applies a
//! SwiGLU feed-forward that is dense (`lfm2`) or sparse/MoE (`lfm2_moe`). The
//! final norm is `embedding_norm` and the embeddings are tied
//! (`embed_tokens.as_linear`).
//!
//! Both `model_type = "lfm2"` and `model_type = "lfm2_moe"` route here; the only
//! structural difference is the per-layer feed-forward.
//!
//! Mirrored from the mlx-lm reference:
//! - https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/lfm2.py
//! - https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/lfm2_moe.py
//!
//! Correctness note (the load-bearing LFM2-MoE detail, upstream
//! ml-explore/mlx-lm#1354): the sparse router is **sigmoid-gated, not
//! softmax**. `routing_weights = sigmoid(gate(x))`; the optional `expert_bias`
//! participates ONLY in top-k selection (`argpartition(routing_weights + bias)`),
//! while the combine scores are gathered from the UNBIASED `routing_weights`.
//!
//! Because the short-convolution and attention layers both carry per-sequence
//! recurrent/positional state, the model owns its mixed cache through
//! [`ModelOwnedSequenceState`] (like Jamba / NemotronH) and stacks recurrent
//! rows for native single-token batched decode.

use mlxcel_core::batched_decode::{SplitAttention, SplitAttentionShape, forward_split_attention};
use mlxcel_core::cache::{
    BatchedAttentionMetadata, CachePool, KVCacheMode, SequenceId, SequenceStateLayout,
};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode_with_ids};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{
    PrefillAttention, create_bidirectional_padding_mask, prefill_causal_mask, slice_axis,
    stack_arrays,
};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::path::Path;

use super::model_owned::{KvCacheLayerModes, ModelOwnedSequenceState};
use super::recurrent_batch::{optional_rows_uniform, split_rows, stack_optional_rows};
use super::recurrent_snapshot::{push_optional, restore_optional};
use super::switch_layers::{SwitchGLU, moe_weighted_sum};

// The single-step short-conv decode fast path (issue #748) now lives in the
// shared `conv_decode` module so the SSM / hybrid families can reuse it
// (issue #752). Re-exported at the original path so the LFM2 unit tests still
// resolve `super::lfm2::{build_conv_decode_weight, short_conv_decode_step}`.
pub(crate) use super::conv_decode::{build_conv_decode_weight, short_conv_decode_step};

/// DSpark speculative-decoding target hooks (issue #1339): the verify
/// forward with residual-stream capture, the attention-trim plus short-conv
/// recompute rollback, the block-versus-chain exactness probe and the
/// `SpeculativeTarget` impl. A child module so it can reach the private
/// layer internals without widening their visibility.
#[path = "lfm2_speculative.rs"]
mod speculative;

#[path = "lfm2_media_prefix.rs"]
mod media_prefix;
pub(crate) use media_prefix::MediaPrefixState;
pub use speculative::{ConvRollbackSnapshot, VerifyOutput};

// Configuration.

#[derive(Debug, Clone, Deserialize)]
pub struct ModelArgs {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,

    pub norm_eps: f32,
    pub conv_bias: bool,
    #[serde(rename = "conv_L_cache")]
    pub conv_l_cache: usize,

    /// Top-level `rope_theta`, the layout of the mlx-community conversions.
    /// Read through [`Self::rope_theta`], which also covers the nested
    /// transformers 5.x layout.
    #[serde(default, rename = "rope_theta")]
    pub rope_theta_top_level: Option<f32>,

    /// `rope_parameters.rope_theta`, the transformers 5.x layout of the
    /// LiquidAI originals (`LiquidAI/LFM2.5-2.6B` at 1e7,
    /// `LiquidAI/LFM2.5-8B-A1B` at 5e6), which carry no top-level
    /// `rope_theta`. Without this the attention layers of those checkpoints
    /// ran at the 1e6 default, which is the wrong base for both the target
    /// and its DSpark drafter pairing (issue #1339).
    #[serde(default)]
    pub rope_parameters: Option<Lfm2RopeParameters>,

    /// Whether the short-convolution mixer stays causal.
    ///
    /// Not a `config.json` key on any published checkpoint; it defaults to
    /// `true`, which is the generator behaviour, and is set to `false` by
    /// [`crate::models::lfm2_embedding`] for the bidirectional
    /// `Lfm2BidirectionalModel` export. See [`ShortConv::forward_with_capture`] for what the
    /// two modes pad.
    #[serde(default = "default_conv_causal")]
    pub conv_causal: bool,

    /// Present in the dense `lfm2` config; the MoE config derives the indices
    /// from `layer_types` instead.
    #[serde(default)]
    pub full_attn_idxs: Option<Vec<usize>>,

    /// Present in the `lfm2_moe` config (`"conv"` / `"full_attention"`).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,

    // MoE-only fields (absent for the dense `lfm2` checkpoint).
    #[serde(default)]
    pub intermediate_size: Option<usize>,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(default)]
    pub num_dense_layers: Option<usize>,
    #[serde(default)]
    pub norm_topk_prob: Option<bool>,
    #[serde(default)]
    pub use_expert_bias: Option<bool>,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,

    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,

    #[serde(default)]
    pub quantization: Option<Quantization>,
}

/// The `rope_parameters` block of a transformers 5.x LFM2 config. Only
/// `rope_theta` is read; every published LFM2 checkpoint declares
/// `rope_type: "default"`.
#[derive(Debug, Clone, Deserialize)]
pub struct Lfm2RopeParameters {
    #[serde(default)]
    pub rope_theta: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

fn default_rope_theta() -> f32 {
    1_000_000.0
}

fn default_routed_scaling_factor() -> f32 {
    1.0
}

fn default_conv_causal() -> bool {
    true
}

/// `[B, L, 1]` multiplier holding `1` at a real token and `0` at padding, in
/// `dtype`, from a `[B, L]` int32 attention mask.
///
/// Used by: [`Lfm2Model::forward_hidden_bidirectional`] to zero the short-conv
/// input at padding positions.
fn padding_multiplier(attention_mask: &MlxArray, dtype: i32) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(attention_mask);
    debug_assert_eq!(
        shape.len(),
        2,
        "padding_multiplier: attention mask must be [B, L]"
    );
    let zero = mlxcel_core::from_slice_i32(&[0], &[1, 1]);
    let real = mlxcel_core::not_equal(attention_mask, &zero);
    let real = mlxcel_core::astype(&real, dtype);
    mlxcel_core::reshape(&real, &[shape[0], shape[1], 1])
}

impl ModelArgs {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// RoPE base of the attention layers: the top-level `rope_theta` when
    /// present, else `rope_parameters.rope_theta`, else the 1e6 default of
    /// the first LFM2 release.
    pub fn rope_theta(&self) -> f32 {
        self.rope_theta_top_level
            .or_else(|| self.rope_parameters.as_ref().and_then(|p| p.rope_theta))
            .unwrap_or_else(default_rope_theta)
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

    /// Indices of the full-attention layers. Uses the explicit `full_attn_idxs`
    /// when present (dense `lfm2`), otherwise derives them from `layer_types`
    /// (`lfm2_moe`). Mirrors `ModelArgs.__post_init__` in the reference.
    pub fn full_attn_idxs(&self) -> Vec<usize> {
        if let Some(idxs) = &self.full_attn_idxs {
            idxs.clone()
        } else if let Some(types) = &self.layer_types {
            types
                .iter()
                .enumerate()
                .filter(|(_, t)| t.as_str() == "full_attention")
                .map(|(i, _)| i)
                .collect()
        } else {
            Vec::new()
        }
    }

    pub fn is_attention_layer(&self, layer_idx: usize) -> bool {
        self.full_attn_idxs().contains(&layer_idx)
    }

    /// Whether this checkpoint carries sparse-MoE feed-forward layers.
    pub fn is_moe(&self) -> bool {
        self.num_experts.is_some() && self.moe_intermediate_size.is_some()
    }

    /// Layers with index `< num_dense_layers` use a dense SwiGLU MLP; the rest
    /// use the sparse-MoE block. For the dense `lfm2` checkpoint there are no
    /// MoE layers, so this defaults to `num_hidden_layers` (every layer dense).
    pub fn num_dense_layers(&self) -> usize {
        self.num_dense_layers.unwrap_or(self.num_hidden_layers)
    }

    pub fn layer_is_moe(&self, layer_idx: usize) -> bool {
        self.is_moe() && layer_idx >= self.num_dense_layers()
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        // LFM2 checkpoints use `<|im_end|>` (id 7) as EOS.
        const DEFAULT_EOS: i32 = 7;
        match &self.eos_token_id {
            Some(serde_json::Value::Number(n)) => n
                .as_i64()
                .map(|v| vec![v as i32])
                .unwrap_or(vec![DEFAULT_EOS]),
            Some(serde_json::Value::Array(arr)) => {
                let ids: Vec<i32> = arr
                    .iter()
                    .filter_map(|v| v.as_i64().map(|x| x as i32))
                    .collect();
                if ids.is_empty() {
                    vec![DEFAULT_EOS]
                } else {
                    ids
                }
            }
            _ => vec![DEFAULT_EOS],
        }
    }
}

// Attention (GQA with per-head Q/K RMSNorm before RoPE).

struct Attention {
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    out_proj: UnifiedLinear,
    q_layernorm: RMSNorm,
    k_layernorm: RMSNorm,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_base: f32,
}

impl SplitAttention for Attention {
    fn split_shape(&self) -> SplitAttentionShape {
        SplitAttentionShape {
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
        (self.q_layernorm.forward(&q), self.k_layernorm.forward(&k))
    }

    fn rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        (
            mlxcel_core::fast_rope_batched(q, self.head_dim, false, self.rope_base, 1.0, offsets),
            mlxcel_core::fast_rope_batched(k, self.head_dim, false, self.rope_base, 1.0, offsets),
        )
    }
}

impl Attention {
    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);
        let metadata = BatchedAttentionMetadata::uniform_kv_caches(caches, 1, 0)
            .expect("valid LFM2 batched attention metadata");
        self.out_proj.forward(&forward_split_attention(
            self, &q, &k, &v, caches, &metadata, None,
        ))
    }

    fn from_weights(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<Self, String> {
        let gs = args.group_size();
        let bits = args.bits();
        let head_dim = args.head_dim() as i32;

        let q_proj = UnifiedLinear::from_weights(weights, &format!("{prefix}.q_proj"), gs, bits)?;
        let k_proj = UnifiedLinear::from_weights(weights, &format!("{prefix}.k_proj"), gs, bits)?;
        let v_proj = UnifiedLinear::from_weights(weights, &format!("{prefix}.v_proj"), gs, bits)?;
        let out_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.out_proj"), gs, bits)?;

        let q_layernorm = RMSNorm::new(
            get_weight_copy(weights, &format!("{prefix}.q_layernorm.weight"))?,
            args.norm_eps,
        );
        let k_layernorm = RMSNorm::new(
            get_weight_copy(weights, &format!("{prefix}.k_layernorm.weight"))?,
            args.norm_eps,
        );

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            q_layernorm,
            k_layernorm,
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_key_value_heads as i32,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rope_base: args.rope_theta(),
        })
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

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        // Per-head RMSNorm over head_dim, applied before transpose and RoPE.
        let q = self.q_layernorm.forward(&q);
        let k = self.k_layernorm.forward(&k);

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset;
        let q = mlxcel_core::fast_rope(&q, self.head_dim, false, self.rope_base, 1.0, offset);
        let k = mlxcel_core::fast_rope(&k, self.head_dim, false, self.rope_base, 1.0, offset);

        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        let attn_out = if l > 1 && mask.is_none() {
            mlxcel_core::causal_attention(&q, &cache_k, &cache_v, self.scale, 0.0, 0)
        } else {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q, &cache_k, &cache_v, self.scale, mask_ptr, 0.0, 0,
                )
            }
        };

        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);
        self.out_proj.forward(&attn_out)
    }
}

// ShortConv (gated depthwise convolution mixer; causal for generation,
// bidirectional for the LFM2.5-Embedding export).
//
// `pub(crate)` so `lfm2_tests` can drive the mixer directly: the causal and the
// bidirectional padding differ only in where the zeros go, which a whole-model
// forward pass would hide behind sixteen layers of mixing.

pub(crate) struct ShortConvParams {
    pub hidden_size: i32,
    pub l_cache: i32,
    pub require_conv_bias: bool,
    pub causal: bool,
    pub group_size: i32,
    pub bits: i32,
}

impl From<&ModelArgs> for ShortConvParams {
    fn from(args: &ModelArgs) -> Self {
        Self {
            hidden_size: args.hidden_size as i32,
            l_cache: args.conv_l_cache as i32,
            // LFM2 has always inferred this optional bias from the weight map.
            require_conv_bias: false,
            causal: args.conv_causal,
            group_size: args.group_size(),
            bits: args.bits(),
        }
    }
}

// Used by: LFM2, LFM2-MoE, LFM2-VL, LFM2.5-Embedding and LFM3.
pub(crate) struct ShortConv {
    in_proj: UnifiedLinear,
    out_proj: UnifiedLinear,
    conv_weight: UniquePtr<MlxArray>,
    conv_bias: Option<UniquePtr<MlxArray>>,
    hidden_size: i32,
    l_cache: i32,
    /// Time-major depthwise-conv weight for the single-step (decode) fast path
    /// (issue #748), shape `[1, L_cache, hidden]` where
    /// `decode_weight[0, k, c] == conv_weight[c, k, 0]`. `None` on Metal, where
    /// MLX's `conv1d` already dispatches a fast small-conv kernel and the proven
    /// path is kept as-is.
    decode_weight: Option<UniquePtr<MlxArray>>,
    /// `ModelArgs::conv_causal`. `true` keeps the generator's left padding;
    /// `false` splits the same total padding across both sides so the mixer
    /// becomes bidirectional (`crate::models::lfm2_embedding`).
    causal: bool,
}

impl ShortConv {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        Self::from_parts(weights, prefix, &args.into())
    }

    pub(crate) fn from_parts(
        weights: &WeightMap,
        prefix: &str,
        params: &ShortConvParams,
    ) -> Result<Self, String> {
        let gs = params.group_size;
        let bits = params.bits;
        let in_proj = UnifiedLinear::from_weights(weights, &format!("{prefix}.in_proj"), gs, bits)?;
        let out_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.out_proj"), gs, bits)?;
        let conv_weight = get_weight_copy(weights, &format!("{prefix}.conv.weight"))?;
        let bias_name = format!("{prefix}.conv.bias");
        let conv_bias = if params.require_conv_bias {
            Some(get_weight_copy(weights, &bias_name)?)
        } else {
            // Preserve the LFM2 loader's tensor-driven optional bias.
            weights.get(&bias_name).map(|w| mlxcel_core::copy(w))
        };

        // Precompute the decode fast-path weight off Metal (issue #748). On
        // Metal `conv1d` already dispatches a fast small-conv kernel, so keep
        // its proven path and leave `decode_weight` unset there.
        let decode_weight = if mlxcel_core::metal_is_available() {
            None
        } else {
            Some(build_conv_decode_weight(&conv_weight))
        };

        Ok(Self {
            in_proj,
            out_proj,
            conv_weight,
            conv_bias,
            hidden_size: params.hidden_size,
            l_cache: params.l_cache,
            decode_weight,
            causal: params.causal,
        })
    }

    /// Zero padding the depthwise conv needs, as `(left, right)`.
    ///
    /// Both modes pad `L_cache - 1` positions in total, so the output length
    /// always equals the input length. Causal puts all of it on the left, which
    /// is what makes position `t` see only `t - L_cache + 1 ..= t`. Non-causal
    /// splits it, so for the published odd `L_cache = 3` position `t` sees
    /// exactly `t - 1`, `t` and `t + 1`.
    pub(crate) fn conv_padding(&self) -> (i32, i32) {
        let total = self.l_cache - 1;
        if self.causal {
            (total, 0)
        } else {
            let left = self.l_cache / 2;
            (left, total - left)
        }
    }

    /// `BCx = in_proj(x)` → split into `B, C, x` → `Bx = B * x` → depthwise
    /// Conv1d (kernel `L_cache`, left-padded by `L_cache - 1` on prefill or
    /// prepended with the cached `L_cache - 1` time steps on decode) →
    /// `y = C * conv_out` → `out_proj(y)`.
    ///
    /// With `conv_causal = false` the left pad is split across both sides
    /// instead (see [`Self::conv_padding`]) and the conv state is left
    /// untouched: the bidirectional embedder runs one prefill per call and
    /// never decodes, and a "state" carrying the tail of a bidirectional window
    /// would be meaningless to resume from.
    ///
    /// `pad_multiplier` is an optional `[B, L, 1]` array holding `1` at a real
    /// token and `0` at padding, in `x`'s dtype. Unlike attention, a
    /// convolution has no key axis to mask, so a padded batch has to be zeroed
    /// on the way in or the pad embeddings mix into every real position within
    /// `L_cache / 2` of the boundary and then spread further through the
    /// attention layers above. The reference does the same thing
    /// (`apply_mask_to_padding_states` at the top of the mixer). Generation
    /// passes `None`: it runs one unpadded sequence and never has padding to
    /// mask.
    /// The mixer forward, which can also record what a speculative rollback
    /// needs (issue #1339): the conv state as it was before this call and
    /// this call's gated input `Bx`, as a [`ConvRollbackSnapshot`] pushed
    /// onto `capture` under `layer_idx`. The snapshot takes an explicit
    /// [`mlxcel_core::copy`] of the incoming state rather than aliasing the
    /// handle: `conv_state` is reassigned at the end of this call, and the
    /// rollback needs the pre-call tail, so an alias would be read back as
    /// the post-block state. The copy is one `[B, L_cache - 1, hidden]`
    /// slab per captured layer.
    pub(crate) fn forward_with_capture(
        &self,
        x: &MlxArray,
        conv_state: &mut Option<UniquePtr<MlxArray>>,
        pad_multiplier: Option<&MlxArray>,
        capture: Option<(usize, &mut Vec<ConvRollbackSnapshot>)>,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_size;
        let masked;
        let x = match pad_multiplier {
            Some(multiplier) => {
                masked = mlxcel_core::multiply(x, multiplier);
                &*masked
            }
            None => x,
        };
        let bcx = self.in_proj.forward(x);

        // Split along the last axis into B, C, x (each [batch, seq, hidden]).
        let b_part = slice_axis(&bcx, -1, 0, h);
        let c_part = slice_axis(&bcx, -1, h, 2 * h);
        let x_part = slice_axis(&bcx, -1, 2 * h, 3 * h);

        let bx = mlxcel_core::multiply(&b_part, &x_part);

        if let Some((layer_idx, snapshots)) = capture {
            snapshots.push(ConvRollbackSnapshot {
                layer_idx,
                prev_state: conv_state.as_ref().map(|s| mlxcel_core::copy(s)),
                bx_block: mlxcel_core::contiguous(&bx, false),
            });
        }

        // Prepend the cached tail (decode) or zero-pad by L_cache - 1 (prefill),
        // so the kernel-size-`L_cache` depthwise conv stays causal.
        let n_keep = self.l_cache - 1;
        let bx_shape = mlxcel_core::array_shape(&bx);
        let (pad_left, pad_right) = self.conv_padding();
        let pad_before = |value: &MlxArray, steps: i32| {
            if steps <= 0 {
                return mlxcel_core::copy(value);
            }
            let zeros = mlxcel_core::zeros(
                &[bx_shape[0], steps, bx_shape[2]],
                mlxcel_core::array_dtype(&bx),
            );
            mlxcel_core::concatenate(&zeros, value, 1)
        };
        let pad_after = |value: &MlxArray, steps: i32| {
            if steps <= 0 {
                return mlxcel_core::copy(value);
            }
            let zeros = mlxcel_core::zeros(
                &[bx_shape[0], steps, bx_shape[2]],
                mlxcel_core::array_dtype(&bx),
            );
            mlxcel_core::concatenate(value, &zeros, 1)
        };
        let padded = if self.causal {
            match conv_state.as_ref().and_then(|s| s.as_ref()) {
                Some(state) => mlxcel_core::concatenate(state, &bx, 1),
                None => pad_before(&bx, pad_left),
            }
        } else {
            // The bidirectional mixer ignores any conv state, in both
            // directions: it neither reads one nor writes one.
            pad_after(&pad_before(&bx, pad_left), pad_right)
        };

        // Persist the last `L_cache - 1` time steps as the next conv state.
        // The tail is a fresh buffer, scheduled now on a long prefill so the full
        // padded allocation is not held until the caches are evaluated.
        // The non-causal mixer never decodes, so it keeps the state untouched.
        if self.causal {
            *conv_state = Some(mlxcel_core::utils::materialized_state_tail(&padded, n_keep));
        }

        // Depthwise Conv1d (groups == hidden). Match the conv weight dtype to
        // the (possibly bf16) activations; quantized checkpoints leave the
        // non-quantized conv weight at its stored precision.
        //
        // Off Metal, any single-position output step (a decode step, or a
        // 1-token prefill) computes the conv as an explicit weighted sum of
        // the L_cache taps instead of calling `conv1d`: a tiny bf16 depthwise
        // conv on CUDA (MLX 0.32.1) otherwise falls into cuDNN's generic
        // `convolve_common_engine`, which launches one kernel per channel and
        // regressed lfm2-350m-8bit decode ~10x (issue #748). Multi-position
        // outputs (prefill, speculative verify) and Metal keep `conv1d`.
        let in_dtype = mlxcel_core::array_dtype(&padded);
        let conv_out = if let (Some(decode_weight), 1) = (&self.decode_weight, bx_shape[1]) {
            short_conv_decode_step(&padded, decode_weight, in_dtype)
        } else if mlxcel_core::array_dtype(&self.conv_weight) == in_dtype {
            mlxcel_core::conv1d(&padded, &self.conv_weight, 1, 0, 1, h)
        } else {
            let w = mlxcel_core::astype(&self.conv_weight, in_dtype);
            mlxcel_core::conv1d(&padded, &w, 1, 0, 1, h)
        };
        let conv_out = match &self.conv_bias {
            Some(bias) => {
                let bias = mlxcel_core::reshape(bias, &[1, 1, -1]);
                mlxcel_core::add(&conv_out, &bias)
            }
            None => conv_out,
        };

        let y = mlxcel_core::multiply(&c_part, &conv_out);
        self.out_proj.forward(&y)
    }
}

// Dense SwiGLU MLP.

struct MLP {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl MLP {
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
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }
}

// Sparse MoE block (sigmoid-gated routing).

struct Lfm2MoeSparseMoeBlock {
    gate: UnifiedLinear,
    switch_mlp: SwitchGLU,
    expert_bias: Option<UniquePtr<MlxArray>>,
    top_k: i32,
    num_experts: i32,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
}

impl Lfm2MoeSparseMoeBlock {
    fn from_weights(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<Self, String> {
        let gs = args.group_size();
        let bits = args.bits();

        // The router stays a plain (possibly quantized) Linear. `UnifiedLinear`
        // reconciles the per-tensor bit width from the tensor shapes, so the
        // 8-bit gate is loaded correctly even when the checkpoint's top-level
        // quantization advertises 4-bit experts.
        let gate = UnifiedLinear::from_weights(weights, &format!("{prefix}.gate"), gs, bits)?;
        let switch_mlp =
            SwitchGLU::from_weights(weights, &format!("{prefix}.switch_mlp"), gs, bits)?;
        let expert_bias = weights
            .get(&format!("{prefix}.expert_bias"))
            .map(|w| mlxcel_core::copy(w));

        Ok(Self {
            gate,
            switch_mlp,
            expert_bias,
            top_k: args.num_experts_per_tok.unwrap_or(1) as i32,
            num_experts: args.num_experts.unwrap_or(0) as i32,
            norm_topk_prob: args.norm_topk_prob.unwrap_or(false),
            routed_scaling_factor: args.routed_scaling_factor,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden_dim = orig_shape[orig_shape.len() - 1];

        let x_flat = if orig_shape.len() > 2 {
            let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[n, hidden_dim])
        } else {
            mlxcel_core::copy(x)
        };

        // Sigmoid-gated routing (NOT softmax). See module note + ml-explore/mlx-lm#1354.
        let routing_weights = mlxcel_core::sigmoid(&self.gate.forward(&x_flat));

        let k = self.top_k;
        let kth = self.num_experts - k;

        // The expert_bias shifts only the SELECTION, never the gathered scores.
        let selection = match &self.expert_bias {
            Some(bias) => {
                let rw_f32 = mlxcel_core::astype(&routing_weights, mlxcel_core::dtype::FLOAT32);
                let bias_row = mlxcel_core::reshape(bias, &[1, self.num_experts]);
                mlxcel_core::add(&rw_f32, &bias_row)
            }
            None => mlxcel_core::copy(&routing_weights),
        };

        let indices = mlxcel_core::argpartition(&selection, kth, -1);
        let indices_shape = mlxcel_core::array_shape(&indices);
        let topk_indices =
            mlxcel_core::slice(&indices, &[0, kth], &[indices_shape[0], indices_shape[1]]);

        // Gather scores from the UNBIASED routing weights at the selected experts.
        let mut scores = mlxcel_core::take_along_axis(&routing_weights, &topk_indices, -1);

        if self.norm_topk_prob {
            let sum = mlxcel_core::sum_axis(&scores, -1, true);
            let eps = mlxcel_core::full_f32(&[1], 1e-6, mlxcel_core::array_dtype(&sum));
            let denom = mlxcel_core::add(&sum, &eps);
            scores = mlxcel_core::divide(&scores, &denom);
        }
        if (self.routed_scaling_factor - 1.0).abs() > f32::EPSILON {
            scores = mlxcel_core::multiply_scalar(&scores, self.routed_scaling_factor);
        }

        let result = {
            let fused = if mlxcel_core::array_shape(&x_flat)[0] == 1
                && crate::models::switch_layers::fused_moe_enabled()
            {
                self.switch_mlp
                    .forward_fused_kernel(&x_flat, &topk_indices, &scores)
                    .map(|out| mlxcel_core::reshape(&out, &[1, hidden_dim]))
            } else {
                None
            };
            match fused {
                Some(out) => out,
                None => {
                    let expert_out = self.switch_mlp.forward(&x_flat, &topk_indices);
                    moe_weighted_sum(&expert_out, &scores, mlxcel_core::array_dtype(&x_flat))
                }
            }
        };

        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&result, &orig_shape)
        } else {
            result
        }
    }
}

// Per-layer feed-forward (dense or sparse).

enum FeedForward {
    Dense(MLP),
    Moe(Lfm2MoeSparseMoeBlock),
}

impl FeedForward {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            FeedForward::Dense(mlp) => mlp.forward(x),
            FeedForward::Moe(moe) => moe.forward(x),
        }
    }
}

// Per-layer token mixer (attention or short-conv).

enum Mixer {
    Attention(Attention),
    Conv(ShortConv),
}

// Decoder layer: operator_norm → mixer → residual; ffn_norm → feed_forward → residual.

struct Lfm2DecoderLayer {
    mixer: Mixer,
    feed_forward: FeedForward,
    operator_norm: RMSNorm,
    ffn_norm: RMSNorm,
}

impl Lfm2DecoderLayer {
    fn is_attention(&self) -> bool {
        matches!(self.mixer, Mixer::Attention(_))
    }

    fn make_cache_with_mode(&self, mode: KVCacheMode) -> Lfm2LayerCache {
        match self.mixer {
            Mixer::Attention(_) => Lfm2LayerCache::Attention(KVCache::new_with_mode(mode)),
            Mixer::Conv(_) => Lfm2LayerCache::Conv(None),
        }
    }

    fn make_cache(&self) -> Lfm2LayerCache {
        self.make_cache_with_mode(KVCacheMode::Fp16)
    }

    /// `pad_multiplier` is the `[B, L, 1]` padding multiplier the short-conv
    /// mixer needs (see [`ShortConv::forward_with_capture`]); attention masks padding
    /// through `mask` instead and ignores it. `None` on the generation path.
    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut Lfm2LayerCache,
        mask: Option<&MlxArray>,
        pad_multiplier: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_capture(x, cache, mask, pad_multiplier, None)
    }

    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut Lfm2LayerCache],
    ) -> UniquePtr<MlxArray> {
        let normed = self.operator_norm.forward(x);
        let r = match &self.mixer {
            Mixer::Attention(attn) => {
                let mut rows = caches
                    .iter_mut()
                    .map(|cache| match &mut **cache {
                        Lfm2LayerCache::Attention(kv) => kv,
                        Lfm2LayerCache::Conv(_) => {
                            panic!("LFM2 attention layer received a conv cache")
                        }
                    })
                    .collect::<Vec<_>>();
                attn.forward_batched_decode(&normed, &mut rows)
            }
            Mixer::Conv(conv) => {
                let state = caches
                    .iter()
                    .map(|cache| match &**cache {
                        Lfm2LayerCache::Conv(state) => state.as_deref(),
                        Lfm2LayerCache::Attention(_) => {
                            panic!("LFM2 conv layer received an attention cache")
                        }
                    })
                    .collect::<Vec<_>>();
                let mut stacked = stack_optional_rows(&state).into_option();
                let out = conv.forward_with_capture(&normed, &mut stacked, None, None);
                let states = split_rows(
                    stacked
                        .as_deref()
                        .expect("LFM2 short conv forward populates recurrent state"),
                    caches.len(),
                );
                for (cache, state) in caches.iter_mut().zip(states) {
                    let Lfm2LayerCache::Conv(slot) = &mut **cache else {
                        unreachable!("LFM2 cache variants were prevalidated")
                    };
                    *slot = Some(state);
                }
                out
            }
        };
        let h = mlxcel_core::add(x, &r);
        let normed = self.ffn_norm.forward(&h);
        let ff = self.feed_forward.forward(&normed);
        mlxcel_core::add(&h, &ff)
    }

    /// [`Self::forward`] that hands a short-conv mixer the rollback capture
    /// sink (see [`ShortConv::forward_with_capture`]); attention layers
    /// ignore it because their KV cache is trimmed, not recomputed.
    fn forward_with_capture(
        &self,
        x: &MlxArray,
        cache: &mut Lfm2LayerCache,
        mask: Option<&MlxArray>,
        pad_multiplier: Option<&MlxArray>,
        conv_capture: Option<(usize, &mut Vec<ConvRollbackSnapshot>)>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.operator_norm.forward(x);
        // `make_caches` builds the per-layer cache in lockstep with the mixer
        // kind, so the cross combinations never occur.
        let r = match (&self.mixer, cache) {
            (Mixer::Attention(attn), Lfm2LayerCache::Attention(kv)) => {
                attn.forward(&normed, kv, mask)
            }
            (Mixer::Conv(conv), Lfm2LayerCache::Conv(state)) => {
                conv.forward_with_capture(&normed, state, pad_multiplier, conv_capture)
            }
            _ => unreachable!("LFM2 layer cache kind does not match its mixer"),
        };
        let h = mlxcel_core::add(x, &r);

        let normed = self.ffn_norm.forward(&h);
        let ff = self.feed_forward.forward(&normed);
        mlxcel_core::add(&h, &ff)
    }

    fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}");

        let mixer = if args.is_attention_layer(layer_idx) {
            Mixer::Attention(Attention::from_weights(
                weights,
                args,
                &format!("{prefix}.self_attn"),
            )?)
        } else {
            Mixer::Conv(ShortConv::from_weights(
                weights,
                args,
                &format!("{prefix}.conv"),
            )?)
        };

        let feed_forward = if args.layer_is_moe(layer_idx) {
            FeedForward::Moe(Lfm2MoeSparseMoeBlock::from_weights(
                weights,
                args,
                &format!("{prefix}.feed_forward"),
            )?)
        } else {
            FeedForward::Dense(MLP::from_weights(
                weights,
                args,
                &format!("{prefix}.feed_forward"),
            )?)
        };

        let operator_norm = RMSNorm::new(
            get_weight_copy(weights, &format!("{prefix}.operator_norm.weight"))?,
            args.norm_eps,
        );
        let ffn_norm = RMSNorm::new(
            get_weight_copy(weights, &format!("{prefix}.ffn_norm.weight"))?,
            args.norm_eps,
        );

        Ok(Self {
            mixer,
            feed_forward,
            operator_norm,
            ffn_norm,
        })
    }
}

// Per-layer cache: KV cache for attention layers, conv state for short-conv.

pub enum Lfm2LayerCache {
    Attention(KVCache),
    /// Last `L_cache - 1` time steps of `Bx`, shape `[batch, L_cache - 1, hidden]`.
    Conv(Option<UniquePtr<MlxArray>>),
}

impl Lfm2LayerCache {
    /// A fresh cache holding `count` copies of this single-row cache's state:
    /// the visible KV window and the conv tail broadcast along the batch
    /// axis. The copies share nothing with `self`, so the trunk a decision
    /// model filled once can be continued by several rows at a time.
    ///
    /// Only an FP16 attention cache can be tiled; an empty conv slot stays
    /// empty.
    ///
    /// Used by: `crate::decision::d1` (the trunk/branch forward).
    pub(crate) fn tile(&self, count: i32) -> Result<Self, String> {
        let broadcast = |array: &MlxArray| {
            let mut shape = mlxcel_core::array_shape(array);
            shape[0] = count;
            mlxcel_core::broadcast_to(array, &shape)
        };
        match self {
            Lfm2LayerCache::Attention(kv) => {
                let mut tiled = KVCache::new_with_mode(KVCacheMode::Fp16);
                if kv.offset == 0 {
                    return Ok(Lfm2LayerCache::Attention(tiled));
                }
                let (keys, values) = kv.visible_state().ok_or_else(|| {
                    format!(
                        "only a filled FP16 attention cache can be tiled, got {:?}",
                        kv.mode
                    )
                })?;
                tiled.restore_fp16_live_window(
                    Some(broadcast(&keys)),
                    Some(broadcast(&values)),
                    kv.offset,
                )?;
                Ok(Lfm2LayerCache::Attention(tiled))
            }
            Lfm2LayerCache::Conv(state) => Ok(Lfm2LayerCache::Conv(
                state.as_ref().map(|state| broadcast(state)),
            )),
        }
    }

    fn offset(&self) -> i32 {
        match self {
            Lfm2LayerCache::Attention(kv) => kv.offset,
            Lfm2LayerCache::Conv(_) => 0,
        }
    }

    // `pub(crate)`, like `restore_from` below, so `lfm2_tests` can drive the
    // attention arm directly.
    pub(crate) fn snapshot_into(
        &self,
        snapshot: &mut mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        match self {
            // The attention + recurrent hybrids share one attention encoding,
            // quantized modes included (issue #3250).
            Lfm2LayerCache::Attention(kv) => {
                super::hybrid_snapshot::snapshot_attention(kv, snapshot, prefix)
            }
            Lfm2LayerCache::Conv(state) => {
                push_optional(snapshot, format!("{prefix}.conv.state"), state);
                Ok(())
            }
        }
    }

    pub(crate) fn restore_from(
        &mut self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        match self {
            Lfm2LayerCache::Attention(kv) => {
                super::hybrid_snapshot::restore_attention(kv, snapshot, prefix)
            }
            Lfm2LayerCache::Conv(state) => {
                *state = restore_optional(snapshot, format!("{prefix}.conv.state"));
                Ok(())
            }
        }
    }
}

// LFM2 model.

pub struct Lfm2Model {
    config: ModelArgs,
    embed_tokens: UnifiedEmbedding,
    layers: Vec<Lfm2DecoderLayer>,
    embedding_norm: RMSNorm,
    eos_token_ids: Vec<i32>,
    /// Model-owned mixed caches keyed by scheduler sequence id, plus a fallback
    /// slot for CLI / benchmark paths.
    sequence_state: ModelOwnedSequenceState<Lfm2LayerCache>,
    kv_cache_layer_modes: KvCacheLayerModes,
}

impl Lfm2Model {
    pub fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    /// The attention layers' prefill mask for `seq_len` rows of `h` after
    /// `offset` keys: `None` for a decode row, or where a single row can take
    /// MLX's causal mode (`prefill_causal_mask`, #3072), which the attention
    /// layer runs for a mask-less multi-token forward.
    ///
    /// Used by: `forward_embeds_rows_with_caches`, `forward_speculative_with`,
    /// `forward_hidden_with_caches`.
    pub(crate) fn prefill_attn_mask(
        &self,
        seq_len: i32,
        offset: i32,
        batch: i32,
        h: &MlxArray,
    ) -> Option<UniquePtr<MlxArray>> {
        let attention = self.layers.iter().find_map(|layer| match &layer.mixer {
            Mixer::Attention(attn) => Some(PrefillAttention::new(
                attn.num_heads as usize,
                attn.num_kv_heads as usize,
                attn.head_dim as usize,
            )),
            Mixer::Conv(_) => None,
        })?;
        prefill_causal_mask(
            seq_len,
            offset,
            batch,
            attention,
            mlxcel_core::array_dtype(h),
        )
    }

    pub fn make_caches(&self) -> Vec<Lfm2LayerCache> {
        self.layers
            .iter()
            .enumerate()
            .map(|(idx, l)| l.make_cache_with_mode(self.kv_cache_layer_modes.mode_for_layer(idx)))
            .collect()
    }

    fn forward_with_caches(
        &self,
        inputs: &MlxArray,
        caches: &mut [Lfm2LayerCache],
    ) -> UniquePtr<MlxArray> {
        let h = self.embed_tokens.forward(inputs);
        self.forward_embeds_rows_with_caches(&h, caches, None)
    }

    fn batch_states_uniform(&self, rows: &[Vec<Lfm2LayerCache>]) -> bool {
        assert!(
            rows.iter().all(|row| row.len() == self.layers.len()),
            "LFM2 batched decode cache cardinality must match layer count"
        );
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if layer.is_attention() {
                assert!(
                    rows.iter()
                        .all(|row| matches!(row[layer_idx], Lfm2LayerCache::Attention(_))),
                    "LFM2 batched decode cache kind mismatch at layer {layer_idx}"
                );
                continue;
            }
            assert!(
                rows.iter()
                    .all(|row| matches!(row[layer_idx], Lfm2LayerCache::Conv(_))),
                "LFM2 batched decode cache kind mismatch at layer {layer_idx}"
            );
            let state = rows
                .iter()
                .map(|row| match &row[layer_idx] {
                    Lfm2LayerCache::Conv(state) => state.as_deref(),
                    Lfm2LayerCache::Attention(_) => unreachable!(),
                })
                .collect::<Vec<_>>();
            if !optional_rows_uniform(&state) {
                return false;
            }
        }
        true
    }

    fn forward_batched_decode_with_caches(
        &self,
        input_ids: &MlxArray,
        rows: &mut [Vec<Lfm2LayerCache>],
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let mut caches = rows
                .iter_mut()
                .map(|row| &mut row[layer_idx])
                .collect::<Vec<_>>();
            h = layer.forward_batched_decode(&h, &mut caches);
        }
        let h = self.embedding_norm.forward(&h);
        self.embed_tokens.as_linear(&h)
    }

    /// Token embedding front end. VLM wrappers (e.g. LFM2-VL) call this, scatter
    /// image features into the `<image>` rows, and feed the result to
    /// [`Self::forward_embeds_with_caches`]. `forward_with_caches` is exactly this
    /// followed by the layer stack, so text-only behavior is unchanged.
    pub fn input_embeddings(&self, inputs: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.forward(inputs)
    }

    /// One bidirectional prefill: `[B, L]` token ids and a `[B, L]` int32
    /// padding mask in, `[B, L, hidden_size]` hidden states after
    /// `embedding_norm` out.
    ///
    /// The two mixer kinds block padding differently. An attention layer gets
    /// `create_bidirectional_padding_mask`, which removes padding from its key
    /// axis, so every real position attends every real token in both
    /// directions. A convolution has no key axis to mask, so its input is
    /// zeroed at padding positions instead, through a `[B, L, 1]` multiplier
    /// (the reference's `apply_mask_to_padding_states`). Without that zeroing
    /// the pad-token embeddings mix into every real position within
    /// `L_cache / 2` of the boundary, and the attention layers above then
    /// spread the contamination across the whole row: on
    /// `LiquidAI/LFM2.5-Embedding-350M` changing only the masked tail moved the
    /// pooled vector by cosine 0.94.
    ///
    /// Caches are built fresh per call and never touch
    /// `Lfm2Model::sequence_state`, so this shares no state with generation and
    /// every call starts at offset 0.
    ///
    /// Used by: `crate::models::lfm2_embedding::Lfm2EmbeddingModel`.
    pub(crate) fn forward_hidden_bidirectional(
        &self,
        input_ids: &MlxArray,
        attention_mask: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        let mask = create_bidirectional_padding_mask(attention_mask);
        let pad_multiplier = padding_multiplier(attention_mask, mlxcel_core::array_dtype(&h));
        let mut caches = self.make_caches();

        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            let layer_mask = if layer.is_attention() {
                Some(&*mask)
            } else {
                None
            };
            h = layer.forward(&h, cache, layer_mask, Some(&pad_multiplier));
        }
        self.embedding_norm.forward(&h)
    }

    /// A hidden-only trunk forward: `input_embeds` `[B, L, hidden]` in,
    /// post-`embedding_norm` hidden states `[B, L, hidden]` out, with fresh
    /// caches that never touch `Lfm2Model::sequence_state`. Attention layers
    /// receive `attention_mask` verbatim; the short-conv layers stay causal.
    ///
    /// LFM3-Audio's 17-layer audio encoder is an LFM2 checkpoint with no
    /// `embed_tokens`: it is built with [`Self::from_hidden_weights`] and run
    /// here under the causal 32-key window mask.
    ///
    /// Used by: `crate::audio::lfm3_audio::encoder`.
    pub(crate) fn forward_hidden_with_mask(
        &self,
        input_embeds: &MlxArray,
        attention_mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut caches = self.make_caches();
        let mut h = mlxcel_core::copy(input_embeds);
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            let mask = if layer.is_attention() {
                attention_mask
            } else {
                None
            };
            h = layer.forward(&h, cache, mask, None);
        }
        self.embedding_norm.forward(&h)
    }

    /// Build a hidden-only LFM2 trunk from a weight map that has no
    /// `model.embed_tokens` entry. A one-row placeholder embedding is inserted
    /// so the shared constructor runs; the hidden-only forward path never
    /// reads it.
    ///
    /// Used by: `crate::audio::lfm3_audio::encoder`.
    pub(crate) fn from_hidden_weights(args: ModelArgs, weights: WeightMap) -> Result<Self, String> {
        let mut weights = weights;
        weights
            .entry("model.embed_tokens.weight".to_string())
            .or_insert_with(|| {
                mlxcel_core::zeros(&[1, args.hidden_size as i32], mlxcel_core::dtype::BFLOAT16)
            });
        Self::from_weights(args, weights)
    }
    fn forward_embeds_with_caches(
        &self,
        input_embeds: &MlxArray,
        caches: &mut [Lfm2LayerCache],
    ) -> UniquePtr<MlxArray> {
        self.forward_embeds_rows_with_caches(input_embeds, caches, None)
    }

    /// [`Self::forward_embeds_with_caches`] projecting every position
    /// (`row == None`) or only position `row` (`[B, 1, vocab]`, the prefill's
    /// sampled row, #3070). Every layer, conv state included, runs over the
    /// whole input either way.
    fn forward_embeds_rows_with_caches(
        &self,
        input_embeds: &MlxArray,
        caches: &mut [Lfm2LayerCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut h = mlxcel_core::copy(input_embeds);

        let shape = mlxcel_core::array_shape(&h);
        let seq_len = shape[1];

        // Single causal mask anchored on the first attention layer's offset.
        // Short-conv layers stay causal via left-padding, so they need no mask
        // in the single-sequence path.
        let attn_offset = caches
            .iter()
            .find(|c| matches!(c, Lfm2LayerCache::Attention(_)))
            .map(|c| c.offset())
            .unwrap_or(0);
        let attn_mask = self.prefill_attn_mask(seq_len, attn_offset, shape[0], &h);

        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            let mask = if layer.is_attention() {
                attn_mask.as_deref()
            } else {
                None
            };
            h = layer.forward(&h, cache, mask, None);
        }
        let h = mlxcel_core::generate::select_row(h, row);

        let h = self.embedding_norm.forward(&h);
        self.embed_tokens.as_linear(&h)
    }

    /// The layer stack over `input_embeds` (`[B, L, hidden]`) against explicit
    /// caches, returning the hidden states of every position after
    /// `embedding_norm`, with no vocabulary projection. Rows continue the
    /// caches causally, so a right-padded row's last real position never
    /// sees its padding.
    ///
    /// Caches are the caller's and never touch `Lfm2Model::sequence_state`,
    /// so this shares no state with generation.
    ///
    /// Used by: `crate::decision::d1` (reads only the answer slot, so it
    /// projects just the rows it needs with [`Self::project_logits`]).
    pub(crate) fn forward_hidden_with_caches(
        &self,
        input_embeds: &MlxArray,
        caches: &mut [Lfm2LayerCache],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_embeds);
        let attn_offset = caches
            .iter()
            .find(|c| matches!(c, Lfm2LayerCache::Attention(_)))
            .map(|c| c.offset())
            .unwrap_or(0);
        let attn_mask = self.prefill_attn_mask(shape[1], attn_offset, shape[0], input_embeds);
        let mut h = mlxcel_core::copy(input_embeds);
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            let mask = if layer.is_attention() {
                attn_mask.as_deref()
            } else {
                None
            };
            h = layer.forward(&h, cache, mask, None);
        }
        self.embedding_norm.forward(&h)
    }

    /// Vocabulary logits for post-norm hidden states: the tied embedding
    /// read as a linear layer, the only head LFM2 has.
    ///
    /// Used by: `crate::decision::d1`.
    pub(crate) fn project_logits(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.as_linear(hidden)
    }

    pub fn load(model_path: &str) -> Result<(Self, ModelArgs), String> {
        let model_dir = Path::new(model_path);
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;

        let weights = crate::models::load_text_weights(model_dir, None)?;
        let model = Self::from_weights(args.clone(), weights)?;
        Ok((model, args))
    }

    /// Build from owned weights. Applies the LFM2 weight sanitize internally so
    /// every load path (directory loader and the adapter/owned-weights route)
    /// produces the same canonical layout.
    pub fn from_weights(args: ModelArgs, weights: WeightMap) -> Result<Self, String> {
        let weights = sanitize_weights(weights, &args);

        let gs = args.group_size();
        let bits = args.bits();

        let embed_tokens =
            UnifiedEmbedding::from_weights(&weights, "model.embed_tokens", gs, bits)?;

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            layers.push(Lfm2DecoderLayer::from_weights(&weights, &args, i)?);
        }

        let embedding_norm = RMSNorm::new(
            get_weight_copy(&weights, "model.embedding_norm.weight")?,
            args.norm_eps,
        );

        let internal_caches: Vec<Lfm2LayerCache> = layers.iter().map(|l| l.make_cache()).collect();
        let eos_token_ids = args.eos_token_ids();

        Ok(Self {
            config: args,
            embed_tokens,
            layers,
            embedding_norm,
            eos_token_ids,
            sequence_state: ModelOwnedSequenceState::new(internal_caches),
            kv_cache_layer_modes: KvCacheLayerModes::new(),
        })
    }
}

/// PyTorch depthwise convs store [channels, 1, taps]. MLX stores [channels, taps, 1].
/// Used by: LFM2 and LFM3.
pub(crate) fn transpose_short_conv_weights(weights: &mut WeightMap) {
    for (name, weight) in weights.iter_mut() {
        if name.ends_with("conv.conv.weight") {
            let shape = mlxcel_core::array_shape(weight);
            if matches!(shape.as_slice(), [_, 1, taps] if *taps > 1) {
                *weight = mlxcel_core::transpose_axes(weight, &[0, 2, 1]);
            }
        }
    }
}

// Weight sanitize (mirrors the reference `sanitize`).
//
// 1. Depthwise conv weight orientation: PyTorch stores `[hidden, 1, L_cache]`;
//    MLX/mlxcel wants `[hidden, L_cache, 1]`. The mlx-community checkpoints are
//    already in MLX layout, so this is a no-op there but keeps raw HF exports
//    loadable.
// 2. Dense MLP rename `w1 → gate_proj`, `w2 → down_proj`, `w3 → up_proj`
//    (the dense `lfm2` checkpoint stores the SwiGLU MLP as w1/w2/w3).
// 3. MoE expert stacking `feed_forward.experts.{e}.{proj} → feed_forward.switch_mlp.{proj}`.
//    The 4-bit mlx-community MoE checkpoint already ships the stacked
//    `switch_mlp` tensors, so this only fires for non-pre-stacked exports.
pub(crate) fn sanitize_weights(mut weights: WeightMap, args: &ModelArgs) -> WeightMap {
    transpose_short_conv_weights(&mut weights);

    // 2. MLP w1/w2/w3 → gate/down/up rename (covers weight + quantized
    //    scales/biases by matching the `.wN.` key segment).
    //
    //    Both the dense `.feed_forward.wN.` form and the per-expert
    //    `.feed_forward.experts.{e}.wN.` form are renamed. The MoE originals
    //    (`LiquidAI/LFM2.5-8B-A1B`) ship unstacked per-expert `wN` tensors,
    //    and step 3 below stacks `experts.{e}.gate_proj` and siblings, so
    //    without the expert arm the stacking probe never fires and the load
    //    fails on `switch_mlp.gate_proj`. The mlx-community 4-bit conversions
    //    ship the stacked `switch_mlp.*` tensors and match neither form.
    let rename = |key: &str| -> Option<String> {
        for (old, new) in [("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")] {
            let dense = format!(".feed_forward.{old}.");
            if key.contains(&dense) {
                return Some(key.replace(&dense, &format!(".feed_forward.{new}.")));
            }
            let expert = format!(".{old}.");
            if key.contains(".feed_forward.experts.") && key.contains(&expert) {
                return Some(key.replace(&expert, &format!(".{new}.")));
            }
        }
        None
    };
    let to_rename: Vec<String> = weights
        .keys()
        .filter(|k| rename(k.as_str()).is_some())
        .cloned()
        .collect();
    for key in to_rename {
        if let Some(new_key) = rename(&key)
            && let Some(v) = weights.remove(&key)
        {
            weights.insert(new_key, v);
        }
    }

    // 3. MoE expert stacking (no-op for the pre-stacked mlx checkpoint).
    if let Some(num_experts) = args.num_experts {
        for l in 0..args.num_hidden_layers {
            let prefix = format!("model.layers.{l}.feed_forward");
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let first = format!("{prefix}.experts.0.{proj}.weight");
                if !weights.contains_key(&first) {
                    continue;
                }
                for suffix in ["weight", "scales", "biases"] {
                    let probe = format!("{prefix}.experts.0.{proj}.{suffix}");
                    if !weights.contains_key(&probe) {
                        continue;
                    }
                    let mut stacked: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(num_experts);
                    let mut complete = true;
                    for e in 0..num_experts {
                        match weights.remove(&format!("{prefix}.experts.{e}.{proj}.{suffix}")) {
                            Some(w) => stacked.push(w),
                            None => {
                                complete = false;
                                break;
                            }
                        }
                    }
                    if complete && !stacked.is_empty() {
                        let joined = stack_arrays(&stacked, 0);
                        weights.insert(format!("{prefix}.switch_mlp.{proj}.{suffix}"), joined);
                    }
                }
            }
        }
    }

    weights
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

// LanguageModel trait implementation.

impl LanguageModel for Lfm2Model {
    fn forward(
        &self,
        input: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // LFM2 owns its mixed cache (KVCache + conv state); the external KV
        // slice is unused. The fallback internal state covers CLI / benchmarks.
        self.sequence_state
            .with_sequence_state(None, |internal| self.forward_with_caches(input, internal))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        // Reset fallback internal caches for a fresh generation session.
        self.sequence_state
            .replace_internal(Lfm2Model::make_caches(self));
        // Return placeholder KV caches for trait compatibility; the real caches
        // are model-owned.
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

    fn supports_batching(&self) -> bool {
        true // Mixed short-conv and attention state is model-owned per sequence.
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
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
                    .map(|cache| match cache {
                        Lfm2LayerCache::Attention(kv) => kv.live_len().max(0) as usize,
                        Lfm2LayerCache::Conv(_) => 0,
                    })
                    .collect::<Vec<_>>();
                cache_pool.sync_paged_state_with_lengths(seq_id, &lengths)
            })?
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
        assert_eq!(shape.len(), 2, "LFM2 batched input must have rank two");
        assert_eq!(
            shape[0] as usize,
            batch_caches.len(),
            "LFM2 input/cache row mismatch"
        );
        if let Some(ids) = seq_ids {
            assert_eq!(
                ids.len(),
                batch_caches.len(),
                "LFM2 input/sequence-id row mismatch"
            );
        }
        route_batched_decode_with_ids(self, input_ids, seq_ids, batch_caches, |batch_caches| {
            let ids = seq_ids.expect("LFM2 model-owned batched decode requires sequence ids");
            self.sequence_state
                .validate_sequence_states(ids)
                .unwrap_or_else(|err| panic!("LFM2 batched decode: {err}"));
            let uniform = ids.iter().all(|id| {
                self.sequence_state
                    .with_sequence_state_ref(*id, |state| state.len() == self.layers.len())
                    .unwrap_or(false)
            });
            assert!(
                uniform,
                "LFM2 batched decode cache cardinality must match layer count"
            );
            let initialized = ids
                .iter()
                .map(|id| {
                    self.sequence_state
                        .with_sequence_state_ref(*id, |state| {
                            state
                                .iter()
                                .enumerate()
                                .map(|(layer_idx, cache)| match (
                                    self.layers[layer_idx].is_attention(),
                                    cache,
                                ) {
                                    (true, Lfm2LayerCache::Attention(_)) => true,
                                    (false, Lfm2LayerCache::Conv(state)) => state.is_some(),
                                    _ => panic!(
                                        "LFM2 batched decode cache kind mismatch at layer {layer_idx}"
                                    ),
                                })
                                .collect::<Vec<_>>()
                        })
                        .expect("validated LFM2 sequence state")
                })
                .collect::<Vec<_>>();
            let mixed = initialized.windows(2).any(|rows| rows[0] != rows[1]);
            if shape[1] != 1 || mask.is_some() || mixed {
                let outputs = batch_caches
                    .iter_mut()
                    .enumerate()
                    .map(|(row, caches)| {
                        let input = mlxcel_core::slice(
                            input_ids,
                            &[row as i32, 0],
                            &[row as i32 + 1, shape[1]],
                        );
                        self.forward_with_sequence_id(&input, Some(ids[row]), caches, mask)
                    })
                    .collect::<Vec<_>>();
                return mlxcel_core::concatenate_many(
                    &outputs.iter().map(|row| &**row).collect::<Vec<_>>(),
                    0,
                );
            }
            self.sequence_state
                .with_batched_sequence_states(ids, |rows| {
                    assert!(self.batch_states_uniform(rows));
                    self.forward_batched_decode_with_caches(input_ids, rows)
                })
                .unwrap_or_else(|err| panic!("LFM2 batched decode: {err}"))
        })
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.embed_tokens.forward(input_ids))
    }

    /// Shared-buffer handle to the tied embedding table, which the LFM2
    /// DSpark drafter (issue #1339) borrows as both its input embedding and
    /// its LM head; the published drafters ship neither.
    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.embed_tokens.clone_shared())
    }

    fn supports_padded_prefill(&self) -> bool {
        false // Padding tokens corrupt the short-conv recurrent state.
    }

    fn prepare_sequence_state(&self, seq_id: mlxcel_core::cache::SequenceId) {
        self.sequence_state
            .prepare_sequence_state(seq_id, Lfm2Model::make_caches(self));
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        self.sequence_state
            .replace_internal(Lfm2Model::make_caches(self));
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// Short-convolution layers hold no KV (issue #2790).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        self.kv_cache_layer_modes
            .storage_modes(|layer_idx| match self.layers.get(layer_idx) {
                Some(layer) if layer.is_attention() => mlxcel_core::cache::LayerStateKind::Full,
                _ => mlxcel_core::cache::LayerStateKind::None,
            })
    }

    fn release_sequence_state_by_id(&self, seq_id: mlxcel_core::cache::SequenceId) {
        self.sequence_state.release_sequence_state(seq_id);
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.sequence_state.with_or_create_sequence_state(
            seq_id,
            || Lfm2Model::make_caches(self),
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
                Some(embeds) => self.forward_embeds_with_caches(embeds, internal),
                None => self.forward_with_caches(input_ids, internal),
            })
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.sequence_state.with_or_create_sequence_state(
            seq_id,
            || Lfm2Model::make_caches(self),
            |internal| match input_embeddings {
                Some(embeds) => self.forward_embeds_with_caches(embeds, internal),
                None => self.forward_with_caches(input_ids, internal),
            },
        )
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        Some(self.sequence_state.with_or_create_sequence_state(
            seq_id,
            || Lfm2Model::make_caches(self),
            |internal| match input_embeddings {
                Some(embeds) => {
                    self.forward_embeds_rows_with_caches(embeds, internal, Some(last_pos))
                }
                None => {
                    let h = self.embed_tokens.forward(input_ids);
                    self.forward_embeds_rows_with_caches(&h, internal, Some(last_pos))
                }
            },
        ))
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn snapshot_sequence_state(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        token_len: usize,
    ) -> Option<mlxcel_core::generate::ModelStateSnapshot> {
        self.sequence_state
            .with_sequence_state_ref(seq_id, |state| {
                let mut snapshot =
                    mlxcel_core::generate::ModelStateSnapshot::new("lfm2", token_len);
                for (idx, cache) in state.iter().enumerate() {
                    if let Err(err) = cache.snapshot_into(&mut snapshot, &format!("layer{idx}")) {
                        tracing::warn!("LFM2 prompt-cache snapshot skipped: {err}");
                        return None;
                    }
                }
                Some(snapshot)
            })
            .flatten()
    }

    fn restore_sequence_state(
        &self,
        seq_id: mlxcel_core::cache::SequenceId,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
    ) -> Result<(), String> {
        if snapshot.family() != "lfm2" {
            return Err(format!(
                "cannot restore {} snapshot into LFM2",
                snapshot.family()
            ));
        }
        let mut state = Lfm2Model::make_caches(self);
        for (idx, cache) in state.iter_mut().enumerate() {
            cache.restore_from(snapshot, &format!("layer{idx}"))?;
        }
        self.sequence_state.replace_sequence_state(seq_id, state);
        Ok(())
    }

    fn trim_state(
        &self,
        seq: Option<mlxcel_core::cache::SequenceId>,
        excess: i32,
    ) -> Result<(), String> {
        if excess <= 0 {
            return Ok(());
        }
        let trim = |internal: &mut [_]| {
            for cache in internal.iter_mut() {
                match cache {
                    Lfm2LayerCache::Attention(kv) => {
                        kv.trim(excess);
                    }
                    Lfm2LayerCache::Conv(state) => {
                        // The conv state is recurrent (not positional); it was
                        // computed from padding tokens, so reset it.
                        *state = None;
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
