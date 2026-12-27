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

//! ERNIE 4.5 MoE model implementation using mlxcel-core
//!
//! Key features:
//! - MoE with shared experts (num_shared_experts)
//! - Shared experts run in parallel with routed experts
//! - Traditional RoPE (rope_traditional=true)
//! - RMSNorm layer normalization
//! - Softmax routing for expert selection

use crate::models::switch_layers::{
    drain_numbered_expert_planes_tracked, eval_stacked_planes, validate_expert_quantization_params,
};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use mlxcel_model_spec::moe_router::{ernie_correction_bias, ernie_correction_bias_name};
use serde::Deserialize;
use std::path::Path;

// Configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub moe_num_experts: usize,

    #[serde(default)]
    pub head_dim: Option<usize>,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,

    #[serde(default)]
    pub use_bias: bool,

    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub moe_layer_start_index: usize,

    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,

    #[serde(default = "default_moe_k")]
    pub moe_k: usize,

    #[serde(default = "default_moe_layer_interval")]
    pub moe_layer_interval: usize,

    #[serde(default)]
    pub moe_num_shared_experts: usize,

    #[serde(default)]
    pub moe_layer_end_index: Option<usize>,

    #[serde(default = "default_moe_gate_act")]
    pub moe_gate_act: String,

    #[serde(default)]
    pub group_size: Option<i32>,

    #[serde(default)]
    pub bits: Option<i32>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

fn default_rope_theta() -> f32 {
    10000.0
}

fn default_max_position_embeddings() -> usize {
    4096
}

fn default_tie_word_embeddings() -> bool {
    true
}

fn default_moe_k() -> usize {
    1
}

fn default_moe_layer_interval() -> usize {
    1
}

fn default_moe_gate_act() -> String {
    "softmax".to_string()
}

impl ModelArgs {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn group_size(&self) -> i32 {
        self.group_size.unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.bits.unwrap_or(4)
    }

    pub fn moe_intermediate_size(&self) -> usize {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }

    pub fn moe_layer_end_index(&self) -> usize {
        self.moe_layer_end_index
            .unwrap_or(self.num_hidden_layers - 1)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        (layer_idx + 1).is_multiple_of(self.moe_layer_interval)
            && layer_idx >= self.moe_layer_start_index
            && layer_idx <= self.moe_layer_end_index()
    }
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
    pub rope_dims: i32,
    pub rope_base: f32,
    pub rope_traditional: bool,
}

impl Attention {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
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

        let offset = cache.offset;

        // Apply RoPE (traditional=true for ERNIE)
        let q = mlxcel_core::fast_rope(
            &q,
            self.rope_dims,
            self.rope_traditional,
            self.rope_base,
            1.0, // scale
            offset,
        );
        let k = mlxcel_core::fast_rope(
            &k,
            self.rope_dims,
            self.rope_traditional,
            self.rope_base,
            1.0, // scale
            offset,
        );

        // Update KV cache and get sliced views
        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        // Scaled dot-product attention
        let attn_out = if l > 1 && mask.is_none() {
            // Prefill: use causal masking
            mlxcel_core::causal_attention(&q, &cache_k, &cache_v, self.scale, 0.0, 0)
        } else {
            // Single token or explicit mask
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q, &cache_k, &cache_v, self.scale, mask_ptr, 0.0, 0,
                )
            }
        };

        // Transpose back and reshape
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        // Output projection
        self.o_proj.forward(&attn_out)
    }
}

// SwitchLinear: Stacked expert weights for MoE.
// Used by: Ernie45Moe, Ernie45MoeVL (dual expert banks)
/// Stacked linear layers for MoE experts
/// Weights shape: [num_experts, output_dim, input_dim_packed]
/// Supports both quantized (gather_qmm) and non-quantized (gather_mm) forward paths.
pub enum SwitchLinear {
    Quantized {
        weight: UniquePtr<MlxArray>,
        scales: UniquePtr<MlxArray>,
        biases: UniquePtr<MlxArray>,
        group_size: i32,
        bits: i32,
        num_experts: usize,
    },
    Regular {
        weight: UniquePtr<MlxArray>,
        num_experts: usize,
    },
}

impl SwitchLinear {
    /// Return the number of experts this layer holds.
    pub fn num_experts(&self) -> usize {
        match self {
            Self::Quantized { num_experts, .. } => *num_experts,
            Self::Regular { num_experts, .. } => *num_experts,
        }
    }

    /// Forward pass: gather_qmm for quantized weights, gather_mm for regular weights.
    pub fn forward(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        sorted_indices: bool,
    ) -> UniquePtr<MlxArray> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                ..
            } => {
                // SAFETY: weight/scales/biases are valid UniquePtr-owned MlxArray values.
                unsafe {
                    mlxcel_core::gather_qmm(
                        x,
                        weight,
                        scales,
                        biases.as_ref().unwrap() as *const _,
                        std::ptr::null(), // lhs_indices
                        indices as *const _,
                        true, // transpose
                        *group_size,
                        *bits,
                        sorted_indices,
                        "affine",
                        std::ptr::null(),
                    )
                }
            }
            Self::Regular { weight, .. } => {
                let wt = mlxcel_core::swap_axes(weight, -1, -2);
                // SAFETY: wt and indices are valid MlxArray values in scope.
                unsafe {
                    mlxcel_core::gather_mm(
                        x,
                        &wt,
                        std::ptr::null(),
                        indices as *const _,
                        sorted_indices,
                    )
                }
            }
        }
    }
}

// SwitchGLU: SwiGLU with stacked expert weights.
// Used by: Ernie45Moe, Ernie45MoeVL (dual expert banks)
/// SwitchGLU: SwiGLU activation with stacked expert weights for MoE
pub struct SwitchGLU {
    pub gate_proj: SwitchLinear,
    pub up_proj: SwitchLinear,
    pub down_proj: SwitchLinear,
}

impl SwitchGLU {
    /// Forward pass with kernel-fused SwiGLU activation
    /// x: [n_tokens, hidden]
    /// indices: [n_tokens, top_k]
    /// Returns: [n_tokens, top_k, hidden]
    pub fn forward(&self, x: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
        let indices_shape = mlxcel_core::array_shape(indices);
        let n_tokens = indices_shape[0];
        let top_k = indices_shape[1];

        // Check if we should use sorted_indices optimization (>= 64 tokens)
        let total_elements = n_tokens * top_k;
        let do_sort = total_elements >= 64;

        // Expand x for broadcasting: [n_tokens, hidden] -> [n_tokens, 1, 1, hidden]
        let x_expanded = mlxcel_core::expand_dims(x, -2);
        let x_expanded = mlxcel_core::expand_dims(&x_expanded, -3);

        if do_sort {
            // Sort tokens by expert for better memory access
            let (sorted_x, sorted_idx, inv_order) = self.gather_sort(&x_expanded, indices);

            // Apply projections with sorted_indices=true
            let x_gate = self.gate_proj.forward(&sorted_x, &sorted_idx, true);
            let x_up = self.up_proj.forward(&sorted_x, &sorted_idx, true);

            // Kernel-fused SwiGLU: silu(gate) * up
            let activated = mlxcel_core::compiled_swiglu_activation(&x_gate, &x_up);

            // Down projection
            let output = self.down_proj.forward(&activated, &sorted_idx, true);

            // Restore original order
            self.scatter_unsort(&output, &inv_order, &indices_shape)
        } else {
            // Direct path without sorting
            let x_gate = self.gate_proj.forward(&x_expanded, indices, false);
            let x_up = self.up_proj.forward(&x_expanded, indices, false);

            // Kernel-fused SwiGLU: silu(gate) * up
            let activated = mlxcel_core::compiled_swiglu_activation(&x_gate, &x_up);

            // Down projection
            let output = self.down_proj.forward(&activated, indices, false);

            // Squeeze: [n_tokens, top_k, 1, hidden] -> [n_tokens, top_k, hidden]
            mlxcel_core::squeeze_axis(&output, -2)
        }
    }

    /// Sort tokens by expert index for better memory access
    fn gather_sort(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let indices_shape = mlxcel_core::array_shape(indices);
        let top_k = indices_shape[indices_shape.len() - 1];

        // Flatten indices: [n_tokens, top_k] -> [n_tokens * top_k]
        let flat_indices = mlxcel_core::reshape(indices, &[-1]);

        // Sort indices by expert
        let order = mlxcel_core::argsort(&flat_indices, -1);
        let inv_order = mlxcel_core::argsort(&order, -1);

        // x is [n_tokens, 1, 1, hidden]
        // Flatten: [n_tokens, 1, hidden]
        let x_shape = mlxcel_core::array_shape(x);
        let x_flat = mlxcel_core::reshape(x, &[x_shape[0], 1, x_shape[3]]);

        // Divide order by top_k to get token indices
        let top_k_arr = mlxcel_core::from_slice_i32(&[top_k], &[1]);
        let token_indices = mlxcel_core::divide(&order, &top_k_arr);
        let token_indices = mlxcel_core::astype(&token_indices, mlxcel_core::dtype::INT32);

        // Take x rows in sorted order
        let sorted_x = mlxcel_core::take(&x_flat, &token_indices, 0);

        // Get sorted expert indices
        let sorted_indices = mlxcel_core::take(&flat_indices, &order, 0);

        (sorted_x, sorted_indices, inv_order)
    }

    /// Restore original order after sorted expert computation
    fn scatter_unsort(
        &self,
        x: &MlxArray,
        inv_order: &MlxArray,
        orig_shape: &[i32],
    ) -> UniquePtr<MlxArray> {
        // x has shape [n_sorted, 1, hidden]
        // Reorder by inv_order
        let unsorted = mlxcel_core::take(x, inv_order, 0);

        // Unflatten and squeeze
        let x_shape = mlxcel_core::array_shape(&unsorted);
        let n_tokens = orig_shape[0];
        let top_k = orig_shape[1];

        let reshaped = mlxcel_core::reshape(&unsorted, &[n_tokens, top_k, x_shape[1], x_shape[2]]);
        mlxcel_core::squeeze_axis(&reshaped, 2)
    }
}

// Dense MLP (for non-MoE layers and shared experts).
// Used by: Ernie45Moe, Ernie45MoeVL (dense layers + fused shared experts)
/// Standard MLP with SwiGLU activation
pub struct DenseMLP {
    pub gate_proj: UnifiedLinear,
    pub up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
}

impl DenseMLP {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);

        // SwiGLU: silu(gate) * up
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);

        self.down_proj.forward(&activated)
    }
}

// Shared Experts for MoE.
/// Shared experts that always process input in parallel with routed experts
pub struct SharedExperts {
    pub experts: Vec<DenseMLP>,
}

impl SharedExperts {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // Sum outputs from all shared experts
        let mut result: Option<UniquePtr<MlxArray>> = None;
        for expert in &self.experts {
            let output = expert.forward(x);
            result = match result {
                None => Some(output),
                Some(acc) => Some(mlxcel_core::add(&acc, &output)),
            };
        }
        result.expect("No experts in SharedExperts")
    }
}

// MoE Block.
/// MoE layer with sparse routed experts and shared experts
pub struct MoEBlock {
    pub gate: UnifiedLinear,
    e_score_correction_bias: UniquePtr<MlxArray>,
    pub switch_mlp: SwitchGLU,
    pub shared_experts: Option<SharedExperts>,
    pub top_k: usize,
    pub use_softmax: bool,
}

impl MoEBlock {
    fn route(&self, x_flat: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        // Project in f32 so rounding the logits cannot turn a near-tie into a tie.
        let x_f32 = mlxcel_core::astype(x_flat, mlxcel_core::dtype::FLOAT32);
        let logits = self.gate.forward(&x_f32);
        let gates = if self.use_softmax {
            mlxcel_core::softmax(&logits, -1)
        } else {
            mlxcel_core::sigmoid(&logits)
        };

        // The bias ranks experts. Their mixing weights come from the raw gates.
        let k = self.top_k as i32;
        let biased = mlxcel_core::add(&gates, &self.e_score_correction_bias);
        let indices = mlxcel_core::argpartition(&mlxcel_core::negative(&biased), k - 1, -1);
        let n = mlxcel_core::array_shape(&indices)[0];
        let indices = mlxcel_core::slice(&indices, &[0, 0], &[n, k]);
        let scores = mlxcel_core::take_along_axis(&gates, &indices, -1);
        let sum = mlxcel_core::sum_axis(&scores, -1, true);
        let floor = mlxcel_core::full_f32(&[1], 1e-12, mlxcel_core::dtype::FLOAT32);
        let scores = mlxcel_core::divide(&scores, &mlxcel_core::maximum(&sum, &floor));
        (indices, scores)
    }

    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden_dim = orig_shape[orig_shape.len() - 1];

        // Flatten to [n_tokens, hidden]
        let x_flat = if orig_shape.len() > 2 {
            let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[n, hidden_dim])
        } else {
            mlxcel_core::copy(x)
        };

        let (topk_indices, scores) = self.route(&x_flat);

        // Apply routed experts
        let expert_out = self.switch_mlp.forward(&x_flat, &topk_indices);

        let mut result = crate::models::switch_layers::moe_weighted_sum(
            &expert_out,
            &scores,
            mlxcel_core::array_dtype(&x_flat),
        );

        // Add shared experts if present
        if let Some(ref shared) = self.shared_experts {
            let shared_out = shared.forward(&x_flat);
            result = mlxcel_core::add(&result, &shared_out);
        }

        // Reshape back to original shape
        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&result, &orig_shape)
        } else {
            result
        }
    }
}

// MLP Variant (Dense or MoE).
pub enum MLPVariant {
    Dense(DenseMLP),
    MoE(MoEBlock),
}

impl MLPVariant {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            MLPVariant::Dense(mlp) => mlp.forward(x),
            MLPVariant::MoE(moe) => moe.forward(x),
        }
    }
}

// Transformer Block.
/// ERNIE 4.5 MoE transformer block
pub struct TransformerBlock {
    pub self_attn: Attention,
    pub mlp: MLPVariant,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
}

impl TransformerBlock {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Pre-norm attention
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward(&normed, cache, mask);
        let h = mlxcel_core::add(x, &attn_out);

        // Pre-norm MLP
        let normed = self.post_attention_layernorm.forward(&h);
        let mlp_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &mlp_out)
    }

    pub fn forward_batched(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        mask: Option<&MlxArray>,
        layer_idx: usize,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let q = self.self_attn.q_proj.forward(&normed);
        let k = self.self_attn.k_proj.forward(&normed);
        let v = self.self_attn.v_proj.forward(&normed);
        let seq_len = mlxcel_core::array_shape(&q)[1];
        let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
            caches,
            seq_len,
            0,
            "Ernie45MoeModel",
            layer_idx,
        );
        let attn = mlxcel_core::batched_decode::forward_split_attention(
            &self.self_attn,
            &q,
            &k,
            &v,
            caches,
            &metadata,
            mask,
        );
        let attn = self.self_attn.o_proj.forward(&attn);
        let h = mlxcel_core::add(x, &attn);
        let normed = self.post_attention_layernorm.forward(&h);
        let mlp_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &mlp_out)
    }
}

// Full Model.
/// ERNIE 4.5 MoE model
pub struct Ernie45MoeModel {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<TransformerBlock>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    pub tie_word_embeddings: bool,
}

impl Ernie45MoeModel {
    /// Forward pass through the entire model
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
        // Embed tokens
        let mut h = self.embed_tokens.forward(input_ids);

        // Pass through transformer layers
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &mut caches[i], mask);
        }

        // Final norm
        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);

        // LM head
        if self.tie_word_embeddings {
            self.embed_tokens.as_linear(&h)
        } else {
            self.lm_head.as_ref().unwrap().forward(&h)
        }
    }

    /// Load model from a directory containing safetensors files and config.json
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();

        // Load config
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        // Load weights
        let mut weights = crate::models::load_text_weights(model_dir, None)?;

        // Create model
        let model = Self::from_checkpoint_weights(&mut weights, &args)?;

        Ok((model, args))
    }

    /// Create a model from a borrowed checkpoint without consuming the caller's tensors.
    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let mut handles = weights
            .iter()
            .map(|(key, value)| (key.clone(), mlxcel_core::array_handle_clone(value)))
            .collect();
        Self::from_checkpoint_weights(&mut handles, args)
    }

    /// Directory and config-backed loaders own their map and can drain numbered experts in place.
    pub(crate) fn from_checkpoint_weights(
        weights: &mut WeightMap,
        args: &ModelArgs,
    ) -> Result<Self, String> {
        crate::models::switch_layers::with_stack_cache(weights, |weights, materialized| {
            Self::prepare_checkpoint_weights(weights, args, materialized)?;
            Self::build(weights, args)
        })
    }

    fn build(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        // Every MoE layer has a correction bias or none does; each layer then
        // reads its own, or a zero one.
        ernie_correction_bias(
            (0..args.num_hidden_layers).filter(|&li| args.is_moe_layer(li)),
            |name| weights.contains_key(name),
        )?;

        // Load quantized embedding
        let embed_tokens = UnifiedEmbedding::from_weights(
            weights,
            "model.embed_tokens",
            args.group_size(),
            args.bits(),
        )?;

        // Load layers
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = TransformerBlock::from_weights(weights, args, i)?;
            layers.push(layer);
        }

        // Load final norm
        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        // Load LM head
        let lm_head = if !args.tie_word_embeddings {
            Some(load_quantized_linear(weights, "lm_head", args)?)
        } else {
            None
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            tie_word_embeddings: args.tie_word_embeddings,
        })
    }

    fn prepare_checkpoint_weights(
        weights: &mut WeightMap,
        args: &ModelArgs,
        materialized: &mut bool,
    ) -> Result<(), String> {
        // The multi-token prediction head is separate from the text decoder.
        weights.retain(|key, _| {
            !key.split('.').any(|part| {
                matches!(
                    part,
                    "mtp_block" | "mtp_linear_proj" | "mtp_hidden_norm" | "mtp_emb_norm"
                )
            })
        });
        for layer in (0..args.num_hidden_layers).filter(|&i| args.is_moe_layer(i)) {
            let mlp = format!("model.layers.{layer}.mlp");
            let experts = format!("{mlp}.experts");
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let stacked = format!("{mlp}.switch_mlp.{proj}");
                if weights.contains_key(&format!("{stacked}.weight"))
                    || !weights.contains_key(&format!("{experts}.0.{proj}.weight"))
                {
                    continue;
                }
                // A gap would make the stacking helper stop early. All affine sidecars
                // must cover the same experts as their packed weights.
                for leaf in ["weight", "scales", "biases"] {
                    let shape = weights
                        .get(&format!("{experts}.0.{proj}.{leaf}"))
                        .map(|plane| mlxcel_core::array_shape(plane));
                    for e in 1..args.moe_num_experts {
                        let key = format!("{experts}.{e}.{proj}.{leaf}");
                        if weights
                            .get(&key)
                            .map(|plane| mlxcel_core::array_shape(plane))
                            != shape
                        {
                            return Err(format!(
                                "{key}: expected the same plane layout as expert 0"
                            ));
                        }
                    }
                }
                if weights
                    .contains_key(&format!("{experts}.{}.{proj}.weight", args.moe_num_experts))
                {
                    return Err(format!(
                        "{experts}: expected {} experts",
                        args.moe_num_experts
                    ));
                }
                drain_numbered_expert_planes_tracked(
                    weights,
                    &experts,
                    proj,
                    &stacked,
                    materialized,
                )?;
                // Release the source planes before stacking the next projection.
                eval_stacked_planes(weights, &stacked)?;
            }
        }
        Ok(())
    }

    /// Create KV caches for all layers
    pub fn make_caches(&self) -> Vec<KVCache> {
        self.layers.iter().map(|_| KVCache::new()).collect()
    }

    pub fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        for layer_idx in 0..self.layers.len() {
            let mut caches = crate::models::batched_decode_cache::collect_layer_caches(
                batch_caches,
                "Ernie45MoeModel",
                layer_idx,
            );
            h = self.layers[layer_idx].forward_batched(&h, &mut caches, mask, layer_idx);
        }
        let h = self.norm.forward(&h);
        if self.tie_word_embeddings {
            self.embed_tokens.as_linear(&h)
        } else {
            self.lm_head.as_ref().unwrap().forward(&h)
        }
    }
}

impl TransformerBlock {
    /// Load transformer block from weights
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);

        // Load attention
        let self_attn = Attention::from_weights(weights, args, &prefix)?;

        // Load MLP (dense or MoE based on layer index)
        let mlp = if args.is_moe_layer(layer_idx) {
            MLPVariant::MoE(MoEBlock::from_weights(weights, args, &prefix)?)
        } else {
            MLPVariant::Dense(DenseMLP::from_weights(
                weights,
                args,
                &format!("{}.mlp", prefix),
            )?)
        };

        // Load norms
        let input_layernorm = RMSNorm::new(
            get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?,
            args.rms_norm_eps,
        );
        let post_attention_layernorm = RMSNorm::new(
            get_weight_copy(
                weights,
                &format!("{}.post_attention_layernorm.weight", prefix),
            )?,
            args.rms_norm_eps,
        );

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }
}

impl Attention {
    /// Load attention from weights
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let attn_prefix = format!("{}.self_attn", prefix);

        let q_proj = load_quantized_linear(weights, &format!("{}.q_proj", attn_prefix), args)?;
        let k_proj = load_quantized_linear(weights, &format!("{}.k_proj", attn_prefix), args)?;
        let v_proj = load_quantized_linear(weights, &format!("{}.v_proj", attn_prefix), args)?;
        let o_proj = load_quantized_linear(weights, &format!("{}.o_proj", attn_prefix), args)?;

        let head_dim = args.head_dim();

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_key_value_heads as i32,
            head_dim: head_dim as i32,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope_dims: head_dim as i32,
            rope_base: args.rope_theta,
            rope_traditional: true, // ERNIE uses traditional RoPE
        })
    }
}

impl DenseMLP {
    /// Load dense MLP from weights
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        Ok(Self {
            gate_proj: load_quantized_linear(weights, &format!("{}.gate_proj", prefix), args)?,
            up_proj: load_quantized_linear(weights, &format!("{}.up_proj", prefix), args)?,
            down_proj: load_quantized_linear(weights, &format!("{}.down_proj", prefix), args)?,
        })
    }
}

impl MoEBlock {
    /// Load MoE block from weights
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let moe_prefix = format!("{}.mlp", prefix);

        let mut gate = load_quantized_linear(weights, &format!("{}.gate", moe_prefix), args)?;
        // mlxcel's CUDA backend promotes f32 mixed with bf16 to bf16. Widen
        // bf16 router operands once, including affine quantization sidecars.
        let (weight, group_bias, bias) = match &mut gate {
            UnifiedLinear::Regular(linear) => (&mut linear.weight, None, linear.bias.as_mut()),
            UnifiedLinear::Quantized { weight, bias } => {
                (&mut weight.scales, weight.biases.as_mut(), bias.as_mut())
            }
            // A Hadamard plane carries no bias; its sidecars widen the same
            // way as a plain quantized one.
            UnifiedLinear::HadamardQuantized { weight, .. } => {
                (&mut weight.scales, weight.biases.as_mut(), None)
            }
        };
        for operand in [Some(weight), group_bias, bias].into_iter().flatten() {
            if mlxcel_core::array_dtype(operand) == mlxcel_core::dtype::BFLOAT16 {
                *operand = mlxcel_core::astype(operand, mlxcel_core::dtype::FLOAT32);
            }
        }
        let experts = args.moe_num_experts as i32;
        let bias = ernie_correction_bias_name(&moe_prefix, |name| weights.contains_key(name))
            .and_then(|name| {
                let key = format!("{moe_prefix}.{name}");
                weights.get(&key).map(|value| (key, value))
            });
        let e_score_correction_bias = if let Some((key, value)) = bias {
            let shape = mlxcel_core::array_shape(value);
            if shape != [experts] && shape != [1, experts] {
                return Err(format!(
                    "{key}: expected [{experts}] or [1, {experts}], got {shape:?}"
                ));
            }
            mlxcel_core::astype(
                &mlxcel_core::reshape(value, &[experts]),
                mlxcel_core::dtype::FLOAT32,
            )
        } else {
            mlxcel_core::zeros(&[experts], mlxcel_core::dtype::FLOAT32)
        };
        let switch_mlp =
            SwitchGLU::from_weights(weights, args, &format!("{}.switch_mlp", moe_prefix))?;

        // Load shared experts if present
        let shared_prefix = format!("{moe_prefix}.shared_experts");
        let shared_experts = if weights.contains_key(&format!("{shared_prefix}.gate_proj.weight")) {
            // Published ERNIE checkpoints concatenate all shared experts into one wider GLU.
            Some(SharedExperts {
                experts: vec![DenseMLP::from_weights(weights, args, &shared_prefix)?],
            })
        } else if args.moe_num_shared_experts > 0 {
            let mut experts = Vec::with_capacity(args.moe_num_shared_experts);
            for i in 0..args.moe_num_shared_experts {
                let expert_prefix = format!("{shared_prefix}.{i}");
                let expert = DenseMLP::from_weights(weights, args, &expert_prefix)?;
                experts.push(expert);
            }
            Some(SharedExperts { experts })
        } else {
            None
        };

        Ok(Self {
            gate,
            e_score_correction_bias,
            switch_mlp,
            shared_experts,
            top_k: args.moe_k,
            use_softmax: args.moe_gate_act == "softmax",
        })
    }
}

impl SwitchGLU {
    /// Load SwitchGLU from weights
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        Ok(Self {
            gate_proj: SwitchLinear::from_weights(weights, args, &format!("{}.gate_proj", prefix))?,
            up_proj: SwitchLinear::from_weights(weights, args, &format!("{}.up_proj", prefix))?,
            down_proj: SwitchLinear::from_weights(weights, args, &format!("{}.down_proj", prefix))?,
        })
    }
}

impl SwitchLinear {
    /// Load SwitchLinear from weights, falling back to non-quantized when scales are absent.
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let weight = get_weight_copy(weights, &format!("{}.weight", prefix))?;
        let scales_key = format!("{}.scales", prefix);
        if weights.contains_key(&scales_key) {
            let (group_size, bits) = (args.group_size(), args.bits());
            // Bound the declared pair here, where it is stored: this type never
            // reaches `reconcile_quantization_layout` and hands the stored pair
            // to `gather_qmm` (issue #958). The VLM sibling reaches the same
            // enum through its own loader, which carries its own copy of this
            // bound because it never calls this constructor.
            validate_expert_quantization_params(prefix, group_size, bits)?;
            let scales = mlxcel_core::copy(weights.get(&scales_key).unwrap());
            let biases = get_weight_copy(weights, &format!("{}.biases", prefix))?;
            // gather_qmm throws on a non-uint32 packed plane (issue #4119).
            crate::models::switch_layers::check_expert_plane_dtypes(
                prefix, &weight, &scales, true,
            )?;
            let shape = mlxcel_core::array_shape(&weight);
            let num_experts = shape[0] as usize;
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                num_experts,
            })
        } else {
            crate::models::switch_layers::refuse_cpu_half_expert_plane(prefix, &weight)?;
            let shape = mlxcel_core::array_shape(&weight);
            let num_experts = shape[0] as usize;
            Ok(Self::Regular {
                weight,
                num_experts,
            })
        }
    }
}

// Helper functions for weight loading.
/// Get a copy of a weight from the weight map
fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", name))
}

/// Load a quantized linear layer from weights (falls back to Linear for non-quantized)
fn load_quantized_linear(
    weights: &WeightMap,
    prefix: &str,
    args: &ModelArgs,
) -> Result<UnifiedLinear, String> {
    UnifiedLinear::from_weights(weights, prefix, args.group_size(), args.bits())
}

// LanguageModel trait implementation.
impl mlxcel_core::batched_decode::SplitAttention for Attention {
    fn split_shape(&self) -> mlxcel_core::batched_decode::SplitAttentionShape {
        mlxcel_core::batched_decode::SplitAttentionShape {
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
        }
    }

    fn rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        (
            mlxcel_core::fast_rope_batched(
                q,
                self.rope_dims,
                self.rope_traditional,
                self.rope_base,
                1.0,
                offsets,
            ),
            mlxcel_core::fast_rope_batched(
                k,
                self.rope_dims,
                self.rope_traditional,
                self.rope_base,
                1.0,
                offsets,
            ),
        )
    }
}

impl LanguageModel for Ernie45MoeModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        Ernie45MoeModel::forward(self, input_ids, caches, mask)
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
        Ernie45MoeModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        // ERNIE EOS token
        vec![2]
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        route_batched_decode(self, input_ids, batch_caches, |batch_caches| {
            self.forward_batched_impl(input_ids, batch_caches, mask)
        })
    }
}

#[cfg(test)]
#[path = "ernie4_5_moe_tests.rs"]
mod tests;
