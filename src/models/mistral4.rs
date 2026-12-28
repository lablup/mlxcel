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

//! Mistral4 model implementation using mlxcel-core
//!
//! Key features:
//! - Multi-Latent Attention (MLA) with compressed KV projections (similar to DeepSeek-V3)
//! - Optional query LoRA compression (q_lora_rank)
//! - KV LoRA compression (kv_lora_rank) with single shared latent per layer
//! - Split rope vs non-rope head dimensions (qk_rope_head_dim / qk_nope_head_dim)
//! - Separate value head dimension (v_head_dim)
//! - MoE layers with SwitchGLU routing and shared experts
//! - Llama-4 position-dependent attention scaling

use mlxcel_core::cache::attend_batched;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{PrefillAttention, prefill_causal_mask, slice_axis};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use mlxcel_model_spec::mla::LATENT_NORM_EPS;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

use super::ministral3::get_llama4_attn_scale;
use super::rope_utils::Llama4QueryScale;
use super::switch_layers::SwitchGLU;

// Configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct Mistral4Config {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    pub rms_norm_eps: f32,

    // MLA parameters
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub v_head_dim: usize,

    // MoE parameters
    #[serde(default)]
    pub n_routed_experts: Option<usize>,
    #[serde(default)]
    pub n_shared_experts: Option<usize>,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    #[serde(default)]
    pub first_k_dense_replace: usize,

    // Rope parameters
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    #[serde(default)]
    pub rope_parameters: Option<HashMap<String, serde_json::Value>>,

    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub quantization: Option<QuantizationConfig>,

    /// A ModelOpt NVFP4 export declares its quantization here instead of in
    /// MLX's `quantization` block; [`Self::group_size`] reads its 16-element
    /// blocks from it (issue #2351).
    #[serde(default)]
    pub quantization_config: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    pub group_size: i32,
    pub bits: i32,
}

fn default_model_type() -> String {
    "mistral4".to_string()
}
fn default_num_experts_per_tok() -> usize {
    1
}
fn default_norm_topk_prob() -> bool {
    true
}
fn default_routed_scaling_factor() -> f32 {
    1.0
}
fn default_max_position_embeddings() -> usize {
    32768
}
fn default_tie_word_embeddings() -> bool {
    false
}

impl Mistral4Config {
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .or_else(|| {
                crate::models::sanitize::modelopt_nvfp4_group_size(
                    self.quantization_config.as_ref(),
                )
            })
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    pub fn rope_base(&self) -> f32 {
        // `rope_parameters.rope_theta` wins over a flat `rope_theta`, the same
        // rule as the shared transformers 5 lift (#4245).
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .or(self.rope_theta)
            .unwrap_or(10000.0)
    }

    pub fn llama4_scaling_beta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.get("llama_4_scaling_beta"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(0.0)
    }

    pub fn original_max_position_embeddings(&self) -> usize {
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.get("original_max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(self.max_position_embeddings)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        layer_idx >= self.first_k_dense_replace && self.n_routed_experts.unwrap_or(0) > 0
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }
}

/// The `text_config` of a Mistral 3 wrapper around a Mistral 4 decoder, with the
/// root's `quantization` where it has none of its own (#4358).
///
/// Used by: both text-only `mistral3` + `mistral4` load routes
pub(crate) fn wrapper_text_config(config: &serde_json::Value) -> Result<serde_json::Value, String> {
    let mut text_config = config
        .get("text_config")
        .cloned()
        .ok_or("Missing text_config in VLM wrapper config")?;
    crate::models::inherit_config_keys_if_missing(&mut text_config, config, &["quantization"])?;
    Ok(text_config)
}

// MLA Attention.
// Used by: Mistral4
pub struct Mistral4Attention {
    // Q projection: either direct or through LoRA
    pub q_proj: Option<UnifiedLinear>,
    pub q_a_proj: Option<UnifiedLinear>,
    pub q_a_layernorm: Option<RMSNorm>,
    pub q_b_proj: Option<UnifiedLinear>,

    // KV projection with compression
    pub kv_a_proj_with_mqa: UnifiedLinear,
    pub kv_a_layernorm: RMSNorm,
    pub kv_b_proj: UnifiedLinear,

    pub o_proj: UnifiedLinear,

    pub num_heads: i32,
    pub qk_head_dim: i32,
    pub qk_rope_head_dim: i32,
    pub qk_nope_head_dim: i32,
    pub v_head_dim: i32,
    pub kv_lora_rank: i32,
    pub scale: f32,
    pub rope_base: f32,
}

impl Mistral4Attention {
    pub fn forward(
        &self,
        x: &MlxArray,
        attn_scale: &[f32],
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        // Query projection (optionally through LoRA)
        let q = if let Some(ref q_proj) = self.q_proj {
            q_proj.forward(x)
        } else {
            let q_a = self.q_a_proj.as_ref().unwrap().forward(x);
            let q_a_norm = self.q_a_layernorm.as_ref().unwrap().forward(&q_a);
            self.q_b_proj.as_ref().unwrap().forward(&q_a_norm)
        };

        // Reshape Q to [batch, seq, heads, qk_head_dim] then transpose
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.qk_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);

        // Split Q into nope and pe parts
        let q_nope = slice_axis(&q, -1, 0, self.qk_nope_head_dim);
        let q_pe = slice_axis(&q, -1, self.qk_nope_head_dim, -1);

        // KV projection: compressed representation + rope component
        let compressed_kv = self.kv_a_proj_with_mqa.forward(x);

        // Split into compressed latent and k_pe
        let compressed = slice_axis(&compressed_kv, -1, 0, self.kv_lora_rank);
        let k_pe = slice_axis(&compressed_kv, -1, self.kv_lora_rank, -1);

        // k_pe is single-head (MQA for rope): [batch, seq, 1, rope_dim]
        let k_pe = mlxcel_core::reshape(&k_pe, &[b, l, 1, self.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);

        // Decompress KV through second projection
        let kv_latent = self.kv_a_layernorm.forward(&compressed);
        let kv = self.kv_b_proj.forward(&kv_latent);
        // Reshape: [batch, seq, num_heads * (qk_nope_head_dim + v_head_dim)]
        //       -> [batch, seq, num_heads, qk_nope_head_dim + v_head_dim]
        let kv = mlxcel_core::reshape(
            &kv,
            &[
                b,
                l,
                self.num_heads,
                self.qk_nope_head_dim + self.v_head_dim,
            ],
        );
        let kv = mlxcel_core::transpose_axes(&kv, &[0, 2, 1, 3]);
        let k_nope = slice_axis(&kv, -1, 0, self.qk_nope_head_dim);
        let values = slice_axis(&kv, -1, self.qk_nope_head_dim, -1);

        // Apply RoPE to positional components only
        let offset = cache.offset;
        let q_pe = mlxcel_core::fast_rope(
            &q_pe,
            self.qk_rope_head_dim,
            true,
            self.rope_base,
            1.0,
            offset,
        );
        let k_pe = mlxcel_core::fast_rope(
            &k_pe,
            self.qk_rope_head_dim,
            true,
            self.rope_base,
            1.0,
            offset,
        );

        // Broadcast k_pe from [B, 1, L, rope_dim] to [B, num_heads, L, rope_dim]
        let k_pe = mlxcel_core::broadcast_to(&k_pe, &[b, self.num_heads, l, self.qk_rope_head_dim]);

        // Concatenate nope and pe parts to form full keys
        let keys = mlxcel_core::concatenate(&k_nope, &k_pe, -1);

        // Update KV cache
        let (keys, values) = cache.update_and_fetch(keys, values);

        // Concatenate query nope and pe parts
        let queries = mlxcel_core::concatenate(&q_nope, &q_pe, -1);

        // Apply Llama-4 position-dependent attention scaling.
        //
        // The scale is built from a host `&[f32]`, so it has to be cast to the
        // query dtype before the multiply. Without that cast MLX promotes on the
        // wider operand and `queries` leaves this line as f32, which carries
        // through the attention into `o_proj` and then into the residual stream,
        // after which every matmul in every later layer promotes its own weight
        // to match. It is the same failure as the bridge activation helpers in
        // lablup/mlxcel#1709, reached through a model file instead. The scale is
        // O(1) per position and the operand it multiplies is already half
        // precision, so nothing is lost by building it in that dtype.
        let scale_shape = vec![1, 1, l, 1];
        let scale_arr = mlxcel_core::from_slice_f32(attn_scale, &[l]);
        let scale_arr = mlxcel_core::reshape(&scale_arr, &scale_shape);
        let scale_arr = mlxcel_core::astype(&scale_arr, mlxcel_core::array_dtype(&queries));
        let queries = mlxcel_core::multiply(&queries, &scale_arr);

        // Scaled dot-product attention. A mask-less multi-token forward is a
        // single-row prefill whose causality MLX's causal mode supplies
        // (`prefill_causal_mask`, #3072).
        let attn_out = if l > 1 && mask.is_none() {
            mlxcel_core::maskless_prefill_attention(&queries, &keys, &values, self.scale, 0)
        } else if l > 1 {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &queries, &keys, &values, self.scale, mask_ptr, 0.0, 0,
                )
            }
        } else {
            mlxcel_core::causal_attention(&queries, &keys, &values, self.scale, 0.0, 0)
        };

        // Transpose back and reshape
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.v_head_dim]);

        // Output projection
        self.o_proj.forward(&attn_out)
    }

    pub fn forward_batched_decode(
        &self,
        x: &MlxArray,
        attn_scale: &[f32],
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let batch = caches.len() as i32;
        let q = if let Some(ref q_proj) = self.q_proj {
            q_proj.forward(x)
        } else {
            let q_a = self.q_a_proj.as_ref().unwrap().forward(x);
            let q_a = self.q_a_layernorm.as_ref().unwrap().forward(&q_a);
            self.q_b_proj.as_ref().unwrap().forward(&q_a)
        };
        let q = mlxcel_core::reshape(&q, &[batch, 1, self.num_heads, self.qk_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let q_nope = slice_axis(&q, -1, 0, self.qk_nope_head_dim);
        let q_pe = slice_axis(&q, -1, self.qk_nope_head_dim, -1);
        let compressed = self.kv_a_proj_with_mqa.forward(x);
        let latent = slice_axis(&compressed, -1, 0, self.kv_lora_rank);
        let k_pe = slice_axis(&compressed, -1, self.kv_lora_rank, -1);
        let k_pe = mlxcel_core::reshape(&k_pe, &[batch, 1, 1, self.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);
        let kv = self
            .kv_b_proj
            .forward(&self.kv_a_layernorm.forward(&latent));
        let kv = mlxcel_core::reshape(
            &kv,
            &[
                batch,
                1,
                self.num_heads,
                self.qk_nope_head_dim + self.v_head_dim,
            ],
        );
        let kv = mlxcel_core::transpose_axes(&kv, &[0, 2, 1, 3]);
        let k_nope = slice_axis(&kv, -1, 0, self.qk_nope_head_dim);
        let values = slice_axis(&kv, -1, self.qk_nope_head_dim, -1);
        let offsets: Vec<i32> = caches.iter().map(|cache| cache.offset).collect();
        let q_pe = mlxcel_core::fast_rope_batched(
            &q_pe,
            self.qk_rope_head_dim,
            true,
            self.rope_base,
            1.0,
            &offsets,
        );
        let k_pe = mlxcel_core::fast_rope_batched(
            &k_pe,
            self.qk_rope_head_dim,
            true,
            self.rope_base,
            1.0,
            &offsets,
        );
        let k_pe =
            mlxcel_core::broadcast_to(&k_pe, &[batch, self.num_heads, 1, self.qk_rope_head_dim]);
        let keys = mlxcel_core::concatenate(&k_nope, &k_pe, -1);
        let queries = mlxcel_core::concatenate(&q_nope, &q_pe, -1);
        let scale = mlxcel_core::from_slice_f32(attn_scale, &[batch]);
        let scale = mlxcel_core::reshape(&scale, &[batch, 1, 1, 1]);
        let scale = mlxcel_core::astype(&scale, mlxcel_core::array_dtype(&queries));
        let queries = mlxcel_core::multiply(&queries, &scale);
        let output = attend_batched(&queries, &keys, &values, caches, self.scale, None);
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[batch, 1, self.num_heads * self.v_head_dim]);
        self.o_proj.forward(&output)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &Mistral4Config,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();
        let qk_head_dim = args.qk_head_dim() as i32;

        // Query projection: direct or LoRA
        let (q_proj, q_a_proj, q_a_layernorm, q_b_proj) = if args.q_lora_rank.is_none() {
            let q = UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_proj"),
                group_size,
                bits,
            )?;
            (Some(q), None, None, None)
        } else {
            let q_a = UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_a_proj"),
                group_size,
                bits,
            )?;
            let q_a_norm_w = get_weight_copy(weights, &format!("{prefix}.q_a_layernorm.weight"))?;
            let q_a_norm = RMSNorm::new(q_a_norm_w, LATENT_NORM_EPS);
            let q_b = UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_b_proj"),
                group_size,
                bits,
            )?;
            (None, Some(q_a), Some(q_a_norm), Some(q_b))
        };

        let kv_a_proj_with_mqa = UnifiedLinear::from_weights(
            weights,
            &format!("{prefix}.kv_a_proj_with_mqa"),
            group_size,
            bits,
        )?;
        let kv_a_norm_w = get_weight_copy(weights, &format!("{prefix}.kv_a_layernorm.weight"))?;
        let kv_a_layernorm = RMSNorm::new(kv_a_norm_w, LATENT_NORM_EPS);

        let kv_b_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.kv_b_proj"), group_size, bits)?;

        let o_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.o_proj"), group_size, bits)?;

        Ok(Self {
            q_proj,
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            kv_b_proj,
            o_proj,
            num_heads: args.num_attention_heads as i32,
            qk_head_dim,
            qk_rope_head_dim: args.qk_rope_head_dim as i32,
            qk_nope_head_dim: args.qk_nope_head_dim as i32,
            v_head_dim: args.v_head_dim as i32,
            kv_lora_rank: args.kv_lora_rank as i32,
            scale: (qk_head_dim as f32).powf(-0.5),
            rope_base: args.rope_base(),
        })
    }
}

// Dense MLP.
// Used by: Mistral4 (dense layers and shared experts)
pub struct DenseMLP {
    pub gate_proj: UnifiedLinear,
    pub up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
}

impl DenseMLP {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }

    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let gate_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.gate_proj"), group_size, bits)?;
        let up_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.up_proj"), group_size, bits)?;
        let down_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.down_proj"), group_size, bits)?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }
}

// MoE Block.
// Used by: Mistral4
pub struct Mistral4MoE {
    pub gate: UnifiedLinear,
    pub switch_mlp: SwitchGLU,
    pub shared_experts: Option<DenseMLP>,
    pub top_k: i32,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
}

impl Mistral4MoE {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // SwitchGLU::forward expects 2D inputs: `[n_tokens, hidden]` for `x` and
        // `[n_tokens, top_k]` for the routing indices. It reads `indices_shape[0]`
        // as `n_tokens` and `indices_shape[1]` as `top_k` to decide the sort path
        // (`do_sort = n_tokens * top_k >= 64`). Passing a 3D `[batch, seq, hidden]`
        // tensor (and 3D `[batch, seq, top_k]` indices) misreads `n_tokens=batch`
        // and `top_k=seq`; for `seq >= 64` it entered gather_sort with the wrong
        // dims and aborted with `[reshape] Cannot reshape array of size seq*hidden
        // into (1,1,1)`, breaking every real mistral4 prompt, a >= 512-token
        // prefill chunk, and any image-bearing prefill (#425). Flatten to
        // `[n_tokens, hidden]` before routing and reshape the result back,
        // mirroring qwen3_moe's proven pattern. This also corrects the decode path,
        // which the old 3D shape was misrouting.
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden_dim = orig_shape[orig_shape.len() - 1];

        // Flatten leading dims: prefill `[1, l, hidden]` -> `[l, hidden]`,
        // decode `[1, 1, hidden]` -> `[1, hidden]`.
        let x_flat = if orig_shape.len() > 2 {
            let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[n, hidden_dim])
        } else {
            mlxcel_core::copy(x)
        };

        // Route tokens to experts on the flat tensor (indices/scores come out 2D
        // `[n_tokens, top_k]`). Ops and eps are unchanged from the prior path, so
        // routing is numerically identical per token, just correctly shaped.
        let gates = self.gate.forward(&x_flat);
        let gates = mlxcel_core::softmax(&gates, -1);

        // Top-k expert selection via argpartition
        let neg_gates = mlxcel_core::negative(&gates);
        let part = mlxcel_core::argpartition(&neg_gates, self.top_k - 1, -1);
        let inds = slice_axis(&part, -1, 0, self.top_k);
        let scores = mlxcel_core::take_along_axis(&gates, &inds, -1);

        // Normalize scores
        let scores = if self.norm_topk_prob {
            let sum = mlxcel_core::sum_axis(&scores, -1, true);
            let eps = mlxcel_core::full_f32(&[1], 1e-20, mlxcel_core::array_dtype(&sum));
            let denom = mlxcel_core::add(&sum, &eps);
            mlxcel_core::divide(&scores, &denom)
        } else {
            scores
        };

        // Apply routed scaling factor
        let scale_val = mlxcel_core::full_f32(
            &[1],
            self.routed_scaling_factor,
            mlxcel_core::array_dtype(&scores),
        );
        let scores = mlxcel_core::multiply(&scores, &scale_val);

        // Dispatch to selected experts on the flat tensor
        let y = self.switch_mlp.forward(&x_flat, &inds);

        let mut result = crate::models::switch_layers::moe_weighted_sum(
            &y,
            &scores,
            mlxcel_core::array_dtype(&x_flat),
        );

        // Add shared expert output (on the flat tensor)
        if let Some(ref shared) = self.shared_experts {
            let shared_out = shared.forward(&x_flat);
            result = mlxcel_core::add(&result, &shared_out);
        }

        // Reshape back to the original rank.
        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&result, &orig_shape)
        } else {
            result
        }
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &Mistral4Config,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let gate =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.gate"), group_size, bits)?;

        let switch_mlp =
            SwitchGLU::from_weights(weights, &format!("{prefix}.switch_mlp"), group_size, bits)?;

        let shared_experts = match args.n_shared_experts {
            Some(n) if n > 0 => {
                // Shared experts use a single DenseMLP with scaled intermediate size
                // (intermediate_size = moe_intermediate_size * n_shared_experts, set in config)
                Some(DenseMLP::from_weights(
                    weights,
                    &format!("{prefix}.shared_experts"),
                    group_size,
                    bits,
                )?)
            }
            _ => None,
        };

        Ok(Self {
            gate,
            switch_mlp,
            shared_experts,
            top_k: args.num_experts_per_tok as i32,
            norm_topk_prob: args.norm_topk_prob,
            routed_scaling_factor: args.routed_scaling_factor,
        })
    }
}

// MLP variant: Dense or MoE.
pub enum MLPType {
    Dense(DenseMLP),
    MoE(Mistral4MoE),
}

// Transformer Block.
pub struct Mistral4TransformerBlock {
    pub self_attn: Mistral4Attention,
    pub mlp: MLPType,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
}

impl Mistral4TransformerBlock {
    pub fn forward(
        &self,
        x: &MlxArray,
        attn_scale: &[f32],
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Pre-norm attention
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward(&normed, attn_scale, cache, mask);
        let h = mlxcel_core::add(x, &attn_out);

        // Pre-norm FFN
        let normed = self.post_attention_layernorm.forward(&h);
        let mlp_out = match &self.mlp {
            MLPType::Dense(mlp) => mlp.forward(&normed),
            MLPType::MoE(moe) => moe.forward(&normed),
        };
        mlxcel_core::add(&h, &mlp_out)
    }

    pub fn forward_batched_decode(
        &self,
        x: &MlxArray,
        attn_scale: &[f32],
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn = self
            .self_attn
            .forward_batched_decode(&normed, attn_scale, caches);
        let h = mlxcel_core::add(x, &attn);
        let normed = self.post_attention_layernorm.forward(&h);
        let mlp = match &self.mlp {
            MLPType::Dense(mlp) => mlp.forward(&normed),
            MLPType::MoE(moe) => moe.forward(&normed),
        };
        mlxcel_core::add(&h, &mlp)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &Mistral4Config,
        layer_idx: usize,
        prefix: &str,
    ) -> Result<Self, String> {
        let layer_prefix = format!("{prefix}model.layers.{layer_idx}");
        let group_size = args.group_size();
        let bits = args.bits();

        let self_attn =
            Mistral4Attention::from_weights(weights, args, &format!("{layer_prefix}.self_attn"))?;

        let mlp = if args.is_moe_layer(layer_idx) {
            MLPType::MoE(Mistral4MoE::from_weights(
                weights,
                args,
                &format!("{layer_prefix}.mlp"),
            )?)
        } else {
            MLPType::Dense(DenseMLP::from_weights(
                weights,
                &format!("{layer_prefix}.mlp"),
                group_size,
                bits,
            )?)
        };

        let input_norm_w =
            get_weight_copy(weights, &format!("{layer_prefix}.input_layernorm.weight"))?;
        let post_attn_norm_w = get_weight_copy(
            weights,
            &format!("{layer_prefix}.post_attention_layernorm.weight"),
        )?;

        let input_layernorm = RMSNorm::new(input_norm_w, args.rms_norm_eps);
        let post_attention_layernorm = RMSNorm::new(post_attn_norm_w, args.rms_norm_eps);

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }
}

// Mistral4 Model.
pub struct Mistral4Model {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<Mistral4TransformerBlock>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    pub config: Mistral4Config,
}

impl Mistral4Model {
    /// Shared transformer body: mask + scale + layer loop + norm + lm_head.
    ///
    /// `row == None` projects every position; `Some(row)` projects only that
    /// position (`[B, 1, vocab]`, the prefill's sampled row, #3070).
    fn transformer_body(
        &self,
        mut h: UniquePtr<MlxArray>,
        caches: &mut [KVCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(&h);
        let l = shape[1];

        // Create causal mask for prefill. Size it from the cache's live
        // window (`live_len() = offset - live_start`), not the monotonic
        // `offset`. Under `--max-kv-size`, `trim_front` advances `live_start`
        // while `offset` keeps growing for RoPE; `update_and_fetch` then
        // returns only `live_len` keys, so an `offset`-sized mask would be
        // wider than the live K/V and trip `broadcast_shapes`. With no trim
        // (`live_start == 0`), `live_len == offset`, so this is byte-identical
        // to the untrimmed path. The Llama-4 attention scale below keeps the
        // monotonic `offset`. See issue #421 (mirrors #419/#420).
        //
        // A single row leaves causality to MLX's causal mode where MLX fuses
        // it (#3072). The concatenated query and key heads are wider than the
        // value heads, so this usually keeps the array.
        let mask = self.layers.first().and_then(|layer| {
            let attn = &layer.self_attn;
            let attention = PrefillAttention::new(
                attn.num_heads as usize,
                attn.num_heads as usize,
                attn.qk_head_dim as usize,
            )
            .with_value_dim(attn.v_head_dim as usize);
            let dtype = mlxcel_core::array_dtype(&h);
            prefill_causal_mask(l, caches[0].live_len(), shape[0], attention, dtype)
        });

        // Compute Llama 4 attention scale
        let offset = caches[0].offset;
        let beta = self.config.llama4_scaling_beta();
        let attn_scale = if beta > 0.0 {
            get_llama4_attn_scale(
                l,
                offset,
                beta,
                self.config.original_max_position_embeddings(),
            )
        } else {
            vec![1.0; l as usize]
        };

        // Pass through layers
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(
                &h,
                &attn_scale,
                &mut caches[i],
                mask.as_ref().map(|m| m.as_ref().unwrap() as &MlxArray),
            );
        }

        let h = mlxcel_core::generate::select_row(h, row);

        // Final norm
        let h = self.norm.forward(&h);

        // LM head
        if let Some(ref head) = self.lm_head {
            head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    pub fn forward_impl(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let h = self.embed_tokens.forward(input_ids);
        self.transformer_body(h, caches, None)
    }

    pub fn make_caches_impl(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    pub fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
    ) -> UniquePtr<MlxArray> {
        crate::models::mla_batched::validate_mla_decode_batch(
            "Mistral4Model",
            input_ids,
            batch_caches,
            self.layers.len(),
        );
        let mut h = self.embed_tokens.forward(input_ids);
        let beta = self.config.llama4_scaling_beta();
        let scales: Vec<f32> = batch_caches
            .iter()
            .map(|row| {
                if beta > 0.0 {
                    get_llama4_attn_scale(
                        1,
                        row[0].offset,
                        beta,
                        self.config.original_max_position_embeddings(),
                    )[0]
                } else {
                    1.0
                }
            })
            .collect();
        for layer_idx in 0..self.layers.len() {
            let mut caches: Vec<&mut KVCache> = batch_caches
                .iter_mut()
                .map(|row| &mut row[layer_idx])
                .collect();
            h = self.layers[layer_idx].forward_batched_decode(&h, &scales, &mut caches);
        }
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    /// Load model from a standalone directory
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, Mistral4Config), String> {
        let model_dir = model_dir.as_ref();

        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let config: Mistral4Config = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;

        let mut weights = crate::models::load_text_weights(model_dir, None)?;

        let model = Self::build_from_checkpoint(&mut weights, &config, "")?;
        Ok((model, config))
    }

    /// Load model from VLM wrapper directory (extracts text_config)
    pub fn load_from_text_config<P: AsRef<Path>>(
        model_dir: P,
    ) -> Result<(Self, Mistral4Config), String> {
        let model_dir = model_dir.as_ref();

        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let config: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;

        let args: Mistral4Config = serde_json::from_value(wrapper_text_config(&config)?)
            .map_err(|e| format!("Failed to parse text_config: {e}"))?;

        let mut weights = crate::models::load_text_weights(model_dir, None)?;

        let model = Self::build_from_checkpoint(&mut weights, &args, "language_model.")?;
        Ok((model, args))
    }

    pub(crate) fn build_from_checkpoint(
        weights: &mut WeightMap,
        config: &Mistral4Config,
        prefix: &str,
    ) -> Result<Self, String> {
        crate::models::switch_layers::with_stack_cache(weights, |weights, materialized| {
            prepare_checkpoint(weights, config, prefix, materialized)?;
            Self::from_weights_with_prefix(weights, config, prefix)
        })
    }

    /// Create model from loaded weights
    pub fn from_weights(weights: &WeightMap, args: &Mistral4Config) -> Result<Self, String> {
        Self::from_weights_with_prefix(weights, args, "")
    }

    /// Create model from loaded weights with optional prefix (for VLM wrappers)
    pub fn from_weights_with_prefix(
        weights: &WeightMap,
        args: &Mistral4Config,
        prefix: &str,
    ) -> Result<Self, String> {
        Llama4QueryScale::check(
            args.llama4_scaling_beta(),
            Some(args.original_max_position_embeddings() as f32),
        )?;
        let group_size = args.group_size();
        let bits = args.bits();

        let embed_tokens = UnifiedEmbedding::from_weights(
            weights,
            &format!("{prefix}model.embed_tokens"),
            group_size,
            bits,
        )?;

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = Mistral4TransformerBlock::from_weights(weights, args, i, prefix)?;
            layers.push(layer);
        }

        let norm_w = get_weight_copy(weights, &format!("{prefix}model.norm.weight"))?;
        let norm = RMSNorm::new(norm_w, args.rms_norm_eps);

        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}lm_head"),
                group_size,
                bits,
            )?)
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            config: args.clone(),
        })
    }
}

/// Sanitize weights for Mistral4 models.
/// Handles fused gate_up_proj splitting for MoE expert layers.
///
/// Returns `Err` naming the key, the expert index and both shapes when one
/// per-expert plane differs in shape or dtype from expert 0's (issue #3320).
///
/// Used by: Mistral4
pub fn sanitize_weights(
    weights: &mut WeightMap,
    config: &Mistral4Config,
    prefix: &str,
) -> Result<(), String> {
    crate::models::switch_layers::with_stack_cache(weights, |weights, materialized| {
        prepare_checkpoint(weights, config, prefix, materialized)
    })
}

fn prepare_checkpoint(
    weights: &mut WeightMap,
    config: &Mistral4Config,
    prefix: &str,
    materialized: &mut bool,
) -> Result<(), String> {
    let n_routed = match config.n_routed_experts {
        Some(n) if n > 0 => n,
        _ => return Ok(()),
    };

    for l in 0..config.num_hidden_layers {
        if !config.is_moe_layer(l) {
            continue;
        }

        let layer_prefix = format!("{prefix}model.layers.{l}.mlp");

        // Split fused gate_up_proj: (n_experts, 2*intermediate, hidden)
        // -> gate_proj: (n_experts, intermediate, hidden)
        // -> up_proj: (n_experts, intermediate, hidden)
        let fused_key = format!("{layer_prefix}.experts.gate_up_proj");
        if let Some(gate_up) = weights.remove(&fused_key) {
            let shape = mlxcel_core::array_shape(&gate_up);
            let half = shape[1] / 2;
            // Each half is packed into its own buffer here, once. As a slice
            // it would be a view whose expert stride is `2 * intermediate *
            // hidden`; the CUDA grouped `gather_mm` arms then repack it on
            // every prefill and batched-decode call (lablup/mlxcel#3760).
            // Materialized per layer so the fused buffer is released as we go.
            let gate_proj = mlxcel_core::contiguous(&slice_axis(&gate_up, 1, 0, half), false);
            let up_proj = mlxcel_core::contiguous(&slice_axis(&gate_up, 1, half, -1), false);
            let ptrs: Vec<*const MlxArray> = [&gate_proj, &up_proj]
                .into_iter()
                .map(|a| a.as_ref().unwrap() as *const MlxArray)
                .collect();
            // SAFETY: both pointers borrow arrays that live until the inserts
            // below.
            unsafe { mlxcel_core::eval_all(&ptrs) };
            weights.insert(
                format!("{layer_prefix}.switch_mlp.gate_proj.weight"),
                gate_proj,
            );
            weights.insert(format!("{layer_prefix}.switch_mlp.up_proj.weight"), up_proj);
        }

        // Rename down_proj if needed
        let down_key = format!("{layer_prefix}.experts.down_proj");
        if let Some(down) = weights.remove(&down_key) {
            weights.insert(format!("{layer_prefix}.switch_mlp.down_proj.weight"), down);
        }

        // Stack individual expert weights if they exist (experts.N format)
        let first_key = format!("{layer_prefix}.experts.0.gate_proj.weight");
        if weights.contains_key(&first_key) {
            for m in ["gate_proj", "down_proj", "up_proj"] {
                // The shared leaf list includes the ModelOpt NVFP4 scale
                // sidecar, which lands as `inv_global_scale` (issue #2351).
                for k in crate::models::switch_layers::EXPERT_PLANE_LEAVES {
                    let check_key = format!("{layer_prefix}.experts.0.{m}.{k}");
                    let has_leaf = weights.contains_key(&check_key)
                        || (k == "input_scale"
                            && (0..n_routed).any(|e| {
                                weights.contains_key(&format!("{layer_prefix}.experts.{e}.{m}.{k}"))
                            }));
                    if has_leaf {
                        let expert_key = |e: usize| format!("{layer_prefix}.experts.{e}.{m}.{k}");
                        let parts: Vec<(usize, &MlxArray)> = if k == "input_scale" {
                            (0..n_routed)
                                .filter_map(|e| {
                                    weights.get(&expert_key(e)).map(|w| {
                                        (e, w.as_ref().expect("weight map holds no null handles"))
                                    })
                                })
                                .collect()
                        } else {
                            (0..n_routed)
                                .map(|e| {
                                    let key = expert_key(e);
                                    let w = weights
                                        .get(&key)
                                        .ok_or_else(|| format!("Missing weight: {key}"))?;
                                    Ok((e, w.as_ref().expect("weight map holds no null handles")))
                                })
                                .collect::<Result<_, String>>()?
                        };
                        if !parts.is_empty() {
                            if k == "input_scale"
                                && !crate::models::switch_layers::expert_input_scale_bank_usable(
                                    &parts, n_routed,
                                )
                            {
                                drop(parts);
                                for e in 0..n_routed {
                                    weights.remove(&expert_key(e));
                                }
                                continue;
                            }
                            // `stack` aborts on a shape mismatch, so refuse
                            // one before it runs (issue #3320). The sidecar
                            // is concatenated, not stacked.
                            if !matches!(k, "global_scale" | "input_scale") {
                                crate::models::switch_layers::refuse_mismatched_expert_parts(
                                    &parts, expert_key,
                                )?;
                            }
                            let expert_ptrs: Vec<*const MlxArray> =
                                parts.iter().map(|(_, w)| *w as *const MlxArray).collect();
                            // Stacked before any expert key is removed, and
                            // the stack holds its own handles.
                            let (leaf, stacked) =
                                crate::models::switch_layers::stack_expert_leaf(k, &expert_ptrs);
                            let new_key = format!("{layer_prefix}.switch_mlp.{m}.{leaf}");
                            crate::models::switch_layers::materialize_stacked_plane(
                                &new_key,
                                &stacked,
                                materialized,
                            )?;
                            weights.insert(new_key, stacked);
                            for e in 0..n_routed {
                                let key = format!("{layer_prefix}.experts.{e}.{m}.{k}");
                                weights.remove(&key);
                            }
                        }
                    }
                }
            }
        }
    }

    // Remove unused precomputed rotary freqs
    let rotary_keys: Vec<String> = weights
        .keys()
        .filter(|k| k.contains("rotary_emb.inv_freq"))
        .cloned()
        .collect();
    for key in rotary_keys {
        weights.remove(&key);
    }

    // Remove weight_scale_inv / activation_scale keys (FP8 quantization artifacts)
    let scale_keys: Vec<String> = weights
        .keys()
        .filter(|k| k.contains("weight_scale_inv") || k.contains("activation_scale"))
        .cloned()
        .collect();
    for key in scale_keys {
        weights.remove(&key);
    }
    Ok(())
}

// Helper Functions.
fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

// LanguageModel trait implementation.
impl LanguageModel for Mistral4Model {
    /// A tile-aligned padded prefill needs no padding mask: the pad tokens
    /// follow the real ones, so a causal forward (MLX's causal mode, or the
    /// shared causal or windowed array where MLX does not fuse it) already
    /// hides them from every real row, and the caches the engine trims are
    /// the caller's dense ones (#3072).
    fn supports_maskless_padded_prefill(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_impl(input_ids, caches, mask)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.make_caches_impl()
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
        vec![2] // Mistral EOS token
    }

    // VLM image path: VisionModule::get_input_embeddings calls this to obtain
    // text-space token embeddings before splicing in projected image features
    // (see src/vision/mod.rs). Mirror the no-`input_embeddings` branch of
    // `forward_with_embeddings` below so the merge path and the plain forward
    // path share the same embedding table. Without this override the trait
    // default returns None and a Mistral4-backed Mistral3 VLM image request
    // fails with "Text model must support embed_tokens for VLM". See
    // lablup/mlxcel#423.
    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.embed_tokens.forward(input_ids))
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // For VLM: use input_embeddings if provided, otherwise embed input_ids
        let h = if let Some(embeds) = input_embeddings {
            mlxcel_core::copy(embeds)
        } else {
            self.embed_tokens.forward(input_ids)
        };
        self.transformer_body(h, caches, None)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        // Same embedding choice as `forward_with_embeddings`, whose `None`
        // branch is `forward_impl`.
        let h = if let Some(embeds) = input_embeddings {
            mlxcel_core::copy(embeds)
        } else {
            self.embed_tokens.forward(input_ids)
        };
        Some(self.transformer_body(h, caches, Some(last_pos)))
    }
}

#[cfg(test)]
mod mismatched_expert_tests {
    use super::*;

    /// One expert whose plane differs in shape from expert 0's is a load
    /// error naming its key and both shapes, not an MLX `[stack]` abort
    /// (issue #3320).
    #[test]
    fn sanitize_weights_refuses_a_mismatched_expert_plane() {
        let config: Mistral4Config = serde_json::from_value(serde_json::json!({
            "vocab_size": 32,
            "hidden_size": 8,
            "intermediate_size": 4,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "rms_norm_eps": 1e-5,
            "kv_lora_rank": 4,
            "qk_rope_head_dim": 2,
            "qk_nope_head_dim": 2,
            "v_head_dim": 4,
            "n_routed_experts": 2,
            "moe_intermediate_size": 4
        }))
        .expect("tiny config parses");
        let mut weights = WeightMap::new();
        for (e, cols) in [(0usize, 8i32), (1, 6)] {
            weights.insert(
                format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"),
                mlxcel_core::from_slice_f32(&vec![0.0; 4 * cols as usize], &[4, cols]),
            );
        }
        let err = sanitize_weights(&mut weights, &config, "")
            .expect_err("a mismatched expert must be refused");
        assert!(
            err.contains("model.layers.0.mlp.experts.1.gate_proj.weight")
                && err.contains("[4, 6]")
                && err.contains("[4, 8]"),
            "{err}"
        );
        assert!(!weights.contains_key("model.layers.0.mlp.switch_mlp.gate_proj.weight"));
    }
}

#[cfg(test)]
mod split_gate_up_tests {
    use super::*;

    /// The fused `experts.gate_up_proj` split stores each half in its own
    /// packed buffer (lablup/mlxcel#3760). A plain slice would be a view whose
    /// expert stride is `2 * intermediate * hidden`, which the CUDA grouped
    /// `gather_mm` arms repack on every prefill and batched-decode call.
    #[test]
    fn sanitize_weights_stores_gate_and_up_batch_packed() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        const E: usize = 2;
        const F: usize = 4;
        const H: usize = 8;
        let config: Mistral4Config = serde_json::from_value(serde_json::json!({
            "vocab_size": 32,
            "hidden_size": H,
            "intermediate_size": F,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "rms_norm_eps": 1e-5,
            "kv_lora_rank": 4,
            "qk_rope_head_dim": 2,
            "qk_nope_head_dim": 2,
            "v_head_dim": 4,
            "n_routed_experts": E,
            "moe_intermediate_size": F
        }))
        .expect("tiny config parses");
        let host: Vec<f32> = (0..E * 2 * F * H).map(|i| i as f32 * 0.25 - 3.0).collect();
        let fused = mlxcel_core::from_slice_f32(&host, &[E as i32, (2 * F) as i32, H as i32]);
        let split_gate = slice_axis(&fused, 1, 0, F as i32);
        mlxcel_core::eval(&split_gate);
        // The control: the split itself is the view the grouped GEMM repacks.
        assert_eq!(
            mlxcel_core::array_strides(&split_gate),
            vec![(2 * F * H) as i64, H as i64, 1]
        );
        let mut weights = WeightMap::new();
        weights.insert(
            "model.layers.0.mlp.experts.gate_up_proj".to_string(),
            mlxcel_core::copy(&fused),
        );

        sanitize_weights(&mut weights, &config, "").expect("fused gate_up_proj splits");

        let packed = vec![(F * H) as i64, H as i64, 1];
        for (half, name) in ["gate_proj", "up_proj"].into_iter().enumerate() {
            let want: Vec<f32> = (0..E)
                .flat_map(|e| {
                    let start = e * 2 * F * H + half * F * H;
                    host[start..start + F * H].to_vec()
                })
                .collect();
            let key = format!("model.layers.0.mlp.switch_mlp.{name}.weight");
            let stored = weights
                .get(&key)
                .unwrap_or_else(|| panic!("{key} is stored"));
            // Already materialized by the sanitizer; this eval only makes the
            // check independent of that.
            mlxcel_core::eval(stored);
            assert_eq!(
                mlxcel_core::array_strides(stored),
                packed,
                "{key} must be batch-packed"
            );
            assert_eq!(
                mlxcel_core::utils::array_to_vec_f32(stored),
                want,
                "{key} values"
            );
        }
        assert!(!weights.contains_key("model.layers.0.mlp.experts.gate_up_proj"));
    }
}

#[cfg(test)]
mod modelopt_stack_tests {
    use super::*;
    use crate::models::switch_layers::{
        SwitchGLU, expect_native_nvfp4_load, insert_modelopt_expert_plane, stacked_inv_global_scale,
    };

    /// The Mistral 4 expert stacking keeps the ModelOpt NVFP4 per-expert
    /// `weight_scale_2` sidecar as the `[num_experts]` output multiplier
    /// (issue #2351), and its config reads the 16-wide blocks.
    #[test]
    fn modelopt_expert_sidecars_stack_into_the_output_multiplier() {
        let config: Mistral4Config = serde_json::from_value(serde_json::json!({
            "vocab_size": 32,
            "hidden_size": 64,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "rms_norm_eps": 1e-5,
            "kv_lora_rank": 4,
            "qk_rope_head_dim": 2,
            "qk_nope_head_dim": 2,
            "v_head_dim": 4,
            "n_routed_experts": 2,
            "moe_intermediate_size": 32,
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}
            }
        }))
        .expect("tiny config parses");
        assert_eq!(config.group_size(), 16);
        let mut weights = WeightMap::new();
        for e in 0..2usize {
            for (j, (proj, out, input)) in [
                ("gate_proj", 32, 64),
                ("up_proj", 32, 64),
                ("down_proj", 64, 32),
            ]
            .into_iter()
            .enumerate()
            {
                insert_modelopt_expert_plane(
                    &mut weights,
                    &format!("model.layers.0.mlp.experts.{e}.{proj}"),
                    out,
                    input,
                    (1 + e + j) as f32 * 0.5,
                    (e * 3 + j) as u32,
                );
            }
        }
        sanitize_weights(&mut weights, &config, "").expect("well-formed experts stack");
        let prefix = "model.layers.0.mlp.switch_mlp";
        for (j, proj) in ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .enumerate()
        {
            let want: Vec<f32> = (0..2).map(|e| (1 + e + j) as f32 * 0.5).collect();
            assert_eq!(
                stacked_inv_global_scale(&weights, &format!("{prefix}.{proj}")),
                want
            );
        }
        assert!(!weights.keys().any(|k| k.contains(".experts.0.")));
        expect_native_nvfp4_load(
            SwitchGLU::from_weights(&weights, prefix, config.group_size(), config.bits()),
            prefix,
            "the stacked ModelOpt plane loads through the shared SwitchGLU",
        );
    }
}

#[cfg(test)]
mod batched_decode_tests {
    use super::*;

    fn put(weights: &mut WeightMap, key: &str, shape: &[i32]) {
        let n = shape.iter().product::<i32>() as usize;
        let data: Vec<f32> = (0..n)
            .map(|i| ((i * 13 + 5) % 37) as f32 * 0.002 - 0.035)
            .collect();
        weights.insert(key.to_string(), mlxcel_core::from_slice_f32(&data, shape));
    }

    fn tiny_model() -> Mistral4Model {
        let (config, weights) = tiny_parts();
        Mistral4Model::from_weights(&weights, &config).expect("tiny Mistral4 loads")
    }

    fn tiny_parts() -> (Mistral4Config, WeightMap) {
        let config = Mistral4Config {
            model_type: "mistral4".to_string(),
            vocab_size: 16,
            hidden_size: 8,
            intermediate_size: 8,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: Some(2),
            rms_norm_eps: 1e-6,
            q_lora_rank: None,
            kv_lora_rank: 4,
            qk_rope_head_dim: 2,
            qk_nope_head_dim: 2,
            v_head_dim: 4,
            n_routed_experts: None,
            n_shared_experts: None,
            num_experts_per_tok: 1,
            moe_intermediate_size: None,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            first_k_dense_replace: 0,
            max_position_embeddings: 64,
            rope_theta: Some(10_000.0),
            rope_parameters: None,
            attention_bias: false,
            tie_word_embeddings: true,
            quantization: None,
            quantization_config: None,
        };
        let mut weights = WeightMap::new();
        put(&mut weights, "model.embed_tokens.weight", &[16, 8]);
        put(&mut weights, "model.norm.weight", &[8]);
        let p = "model.layers.0";
        put(&mut weights, &format!("{p}.input_layernorm.weight"), &[8]);
        put(
            &mut weights,
            &format!("{p}.post_attention_layernorm.weight"),
            &[8],
        );
        let a = format!("{p}.self_attn");
        put(&mut weights, &format!("{a}.q_proj.weight"), &[8, 8]);
        put(
            &mut weights,
            &format!("{a}.kv_a_proj_with_mqa.weight"),
            &[6, 8],
        );
        put(&mut weights, &format!("{a}.kv_a_layernorm.weight"), &[4]);
        put(&mut weights, &format!("{a}.kv_b_proj.weight"), &[12, 4]);
        put(&mut weights, &format!("{a}.o_proj.weight"), &[8, 8]);
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            put(&mut weights, &format!("{p}.mlp.{proj}.weight"), &[8, 8]);
        }
        (config, weights)
    }

    /// The latent norms take a fixed 1e-6 whatever `rms_norm_eps` says (issue
    /// #4302): transformers' `Mistral4Attention` builds
    /// `Mistral4RMSNorm(config.q_lora_rank)` and
    /// `Mistral4RMSNorm(self.kv_lora_rank)` with the class default, and only
    /// the block and final norms get the config eps. The checkpoint ships no
    /// modeling code; its own `rms_norm_eps` is 1e-6 too.
    #[test]
    fn latent_norms_keep_their_own_eps() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let (mut config, mut weights) = tiny_parts();
        config.rms_norm_eps = 1e-5;
        config.q_lora_rank = Some(4);
        let attn = "model.layers.0.self_attn";
        put(&mut weights, &format!("{attn}.q_a_proj.weight"), &[4, 8]);
        put(&mut weights, &format!("{attn}.q_a_layernorm.weight"), &[4]);
        put(&mut weights, &format!("{attn}.q_b_proj.weight"), &[8, 4]);
        let model = Mistral4Model::from_weights(&weights, &config).expect("tiny Mistral4 loads");
        let layer = &model.layers[0];
        let q_a = layer.self_attn.q_a_layernorm.as_ref().expect("q_a norm");
        assert_eq!(q_a.eps, 1e-6);
        assert_eq!(layer.self_attn.kv_a_layernorm.eps, 1e-6);
        assert_eq!(layer.input_layernorm.eps, 1e-5);
        assert_eq!(layer.post_attention_layernorm.eps, 1e-5);
        assert_eq!(model.norm.eps, 1e-5);
    }

    /// An original context of 0 divides by zero, so the scale would be NaN.
    #[test]
    fn a_zero_original_context_with_a_beta_is_refused() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let (mut config, weights) = tiny_parts();
        let mut load = |original: u32| {
            config.rope_parameters = Some(HashMap::from([
                ("llama_4_scaling_beta".to_string(), 0.1.into()),
                (
                    "original_max_position_embeddings".to_string(),
                    original.into(),
                ),
            ]));
            Mistral4Model::from_weights(&weights, &config).map(|_| ())
        };
        assert_eq!(load(8), Ok(()));
        let err = load(0).expect_err("the load must be refused");
        assert!(err.contains("original_max_position_embeddings"), "{err}");
    }

    #[test]
    fn mistral4_batched_decode_harness_covers_ragged_single_and_empty() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let _runtime = crate::initialize_runtime();
        let model = tiny_model();
        crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
            &model,
            &[&[1], &[2, 3], &[4, 5, 6]],
            &[7, 8, 9],
            1e-5,
        );
        crate::models::batched_decode_harness::assert_single_row_batch_is_single_sequence_forward(
            &model,
            &[1, 2],
            3,
        );
        crate::models::batched_decode_harness::assert_empty_batch_returns_empty_logits(&model);
    }

    // The prefill projects only the sampled row; the embeddings path shares
    // the same body (#3070).
    crate::models::last_row_logits_harness::last_row_case!(
        mistral4_last_row_logits,
        tiny_model,
        embeddings
    );
}
