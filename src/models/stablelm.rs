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

//! StableLM model implementation using mlxcel-core
//!
//! Key differences from Llama:
//! - Partial RoPE (only applied to first portion of head dimensions)
//! - Q/K LayerNorm per head
//! - Optional parallel residual connections

use mlxcel_core::batched_decode::{SplitAttention, SplitAttentionShape, forward_split_attention};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, LayerNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::path::Path;

// Configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: usize,
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<crate::models::rope_utils::RopeScalingSpec>,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    pub use_qkv_bias: bool,
    pub partial_rotary_factor: f32, // Fraction of head_dim to apply RoPE to
    pub layer_norm_eps: f32,

    #[serde(default)]
    pub use_parallel_residual: bool,

    #[serde(default)]
    pub qk_layernorm: bool,

    #[serde(default)]
    pub quantization: Option<Quantization>,

    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

fn default_max_position_embeddings() -> usize {
    4096
}

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

impl ModelArgs {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn rope_dims(&self) -> usize {
        (self.head_dim() as f32 * self.partial_rotary_factor) as usize
    }

    pub fn rope_scaling_kind(&self) -> crate::models::rope_utils::RopeScalingKind {
        crate::models::rope_utils::RopeScalingKind::resolve(
            self.rope_scaling.as_ref(),
            self.rope_dims(),
            self.rope_theta,
            Some(self.max_position_embeddings as f32),
            &self.model_type,
        )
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
}

// Q/K Normalization (LayerNorm per head).
/// LayerNorm applied per head: [n_heads, head_dim]
pub struct LayerNormPerHead {
    pub weight: UniquePtr<MlxArray>,
    pub eps: f32,
}

impl LayerNormPerHead {
    /// Forward pass: x is [B, L, n_heads, head_dim]
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // Fast layer norm without bias
        unsafe {
            mlxcel_core::fast_layer_norm(
                x,
                self.weight.as_ref().unwrap() as *const _,
                std::ptr::null(),
                self.eps,
            )
        }
    }

    pub fn from_weights(weights: &WeightMap, prefix: &str, eps: f32) -> Result<Self, String> {
        let weight_name = format!("{}.weight", prefix);
        let weight = weights
            .get(&weight_name)
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Weight not found: {}", weight_name))?;

        Ok(Self { weight, eps })
    }
}

// Attention with Partial RoPE and Q/K Normalization.
pub struct Attention {
    pub q_proj: UnifiedLinear,
    pub k_proj: UnifiedLinear,
    pub v_proj: UnifiedLinear,
    pub o_proj: UnifiedLinear,
    pub q_layernorm: Option<LayerNormPerHead>, // Q normalization
    pub k_layernorm: Option<LayerNormPerHead>, // K normalization
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub rope_dims: i32, // Partial RoPE dimensions
    pub rope_base: f32,
    pub rope: crate::models::rope_utils::RopeScalingKind,
}

impl Attention {
    fn apply_rope(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offset: i32,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let scale = self.rope.scale();
        let mscale = self.rope.attn_scale();
        let (q_scaled, k_scaled);
        let (q, k): (&MlxArray, &MlxArray) = if mscale != 1.0 {
            q_scaled = crate::models::rope_utils::scale_rotary_prefix(q, self.rope_dims, mscale);
            k_scaled = crate::models::rope_utils::scale_rotary_prefix(k, self.rope_dims, mscale);
            (&q_scaled, &k_scaled)
        } else {
            (q, k)
        };
        match self.rope.freqs() {
            Some(freqs) => (
                mlxcel_core::fast_rope_with_freqs(q, self.rope_dims, false, scale, offset, freqs),
                mlxcel_core::fast_rope_with_freqs(k, self.rope_dims, false, scale, offset, freqs),
            ),
            None => (
                mlxcel_core::fast_rope(q, self.rope_dims, false, self.rope_base, scale, offset),
                mlxcel_core::fast_rope(k, self.rope_dims, false, self.rope_base, scale, offset),
            ),
        }
    }

    fn apply_rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let scale = self.rope.scale();
        let mscale = self.rope.attn_scale();
        let (q_scaled, k_scaled);
        let (q, k): (&MlxArray, &MlxArray) = if mscale != 1.0 {
            q_scaled = crate::models::rope_utils::scale_rotary_prefix(q, self.rope_dims, mscale);
            k_scaled = crate::models::rope_utils::scale_rotary_prefix(k, self.rope_dims, mscale);
            (&q_scaled, &k_scaled)
        } else {
            (q, k)
        };
        match self.rope.freqs() {
            Some(freqs) => (
                mlxcel_core::fast_rope_batched_with_freqs(
                    q,
                    self.rope_dims,
                    false,
                    scale,
                    offsets,
                    freqs,
                ),
                mlxcel_core::fast_rope_batched_with_freqs(
                    k,
                    self.rope_dims,
                    false,
                    scale,
                    offsets,
                    freqs,
                ),
            ),
            None => (
                mlxcel_core::fast_rope_batched(
                    q,
                    self.rope_dims,
                    false,
                    self.rope_base,
                    scale,
                    offsets,
                ),
                mlxcel_core::fast_rope_batched(
                    k,
                    self.rope_dims,
                    false,
                    self.rope_base,
                    scale,
                    offsets,
                ),
            ),
        }
    }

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
        let mut q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let mut k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        // Apply Q/K normalization if enabled
        if let Some(ref q_norm) = self.q_layernorm {
            q = q_norm.forward(&q);
        }
        if let Some(ref k_norm) = self.k_layernorm {
            k = k_norm.forward(&k);
        }

        // Transpose to [batch, n_heads, seq_len, head_dim]
        let mut q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let mut k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset;

        // Apply partial RoPE: only to first rope_dims dimensions
        // Split each tensor into RoPE part and pass-through part
        let q_rope = mlxcel_core::slice_last_dim(&q, 0, self.rope_dims);
        let q_pass = mlxcel_core::slice_last_dim(&q, self.rope_dims, self.head_dim);
        let k_rope = mlxcel_core::slice_last_dim(&k, 0, self.rope_dims);
        let k_pass = mlxcel_core::slice_last_dim(&k, self.rope_dims, self.head_dim);
        let (q_rope, k_rope) = self.apply_rope(&q_rope, &k_rope, offset);
        q = mlxcel_core::concatenate(&q_rope, &q_pass, -1);
        k = mlxcel_core::concatenate(&k_rope, &k_pass, -1);

        // Update KV cache and get sliced views
        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        // Scaled dot-product attention in float32. Upstream widens both the
        // queries and the keys before the call and narrows the result after
        // (https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/stablelm.py),
        // the same guard [`crate::models::phixtral`] and [`crate::models::phi`]
        // carry: the `q @ k^T` products can pass f16's 65504 ceiling in the deep
        // layers, and the softmax turns the resulting inf into NaN. The cache
        // stays in its own dtype; only the arithmetic widens.
        // Upstream widens the queries and the keys, and leaves the values alone:
        // values are multiplied by probabilities in [0, 1] and cannot overflow, so
        // widening them would double the V read on every decode step for nothing.
        let dtype = mlxcel_core::array_dtype(&cache_v);
        let f32_dtype = mlxcel_core::dtype::FLOAT32;
        let q = mlxcel_core::astype(&q, f32_dtype);
        let cache_k = mlxcel_core::astype(&cache_k, f32_dtype);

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
        let attn_out = mlxcel_core::astype(&attn_out, dtype);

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

        // Load Q/K normalization if enabled
        let q_layernorm = if args.qk_layernorm {
            Some(LayerNormPerHead::from_weights(
                weights,
                &format!("{}.q_layernorm", prefix),
                args.layer_norm_eps,
            )?)
        } else {
            None
        };

        let k_layernorm = if args.qk_layernorm {
            Some(LayerNormPerHead::from_weights(
                weights,
                &format!("{}.k_layernorm", prefix),
                args.layer_norm_eps,
            )?)
        } else {
            None
        };

        let head_dim = args.head_dim() as i32;
        let rope_dims = args.rope_dims() as i32;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_layernorm,
            k_layernorm,
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_key_value_heads as i32,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope_dims,
            rope_base: crate::models::rope_overrides::resolve_base(args.rope_theta),
            rope: args.rope_scaling_kind(),
        })
    }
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
        mut q: UniquePtr<MlxArray>,
        mut k: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        if let Some(norm) = &self.q_layernorm {
            q = norm.forward(&q);
        }
        if let Some(norm) = &self.k_layernorm {
            k = norm.forward(&k);
        }
        (q, k)
    }
    fn rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.apply_rope_batched(q, k, offsets)
    }
    fn custom_row_attend(&self) -> bool {
        true
    }
    fn attend_row(
        &self,
        q: &MlxArray,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let dtype = mlxcel_core::array_dtype(&v);
        let q = mlxcel_core::astype(q, mlxcel_core::dtype::FLOAT32);
        let out = cache.attend(&q, k, v, self.scale, mask);
        mlxcel_core::astype(&out, dtype)
    }
}

// MLP (SwiGLU).
pub struct MLP {
    pub gate_proj: UnifiedLinear,
    pub up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
}

impl MLP {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(result) = mlxcel_core::layers::compiled_swiglu_mlp(
            x,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ) {
            return result;
        }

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

// Transformer Block (with optional parallel residual).
pub struct TransformerBlock {
    pub self_attn: Attention,
    pub mlp: MLP,
    pub input_layernorm: LayerNorm,
    pub post_attention_layernorm: Option<LayerNorm>,
    pub use_parallel_residual: bool,
}

impl TransformerBlock {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if self.use_parallel_residual {
            // Parallel: x + attn(norm(x)) + mlp(norm(x))
            let normed = self.input_layernorm.forward(x);
            let attn_out = self.self_attn.forward(&normed, cache, mask);
            let mlp_out = self.mlp.forward(&normed);
            let h = mlxcel_core::add(x, &attn_out);
            mlxcel_core::add(&h, &mlp_out)
        } else {
            // Sequential: x + mlp(norm(x + attn(norm(x))))
            let normed = self.input_layernorm.forward(x);
            let attn_out = self.self_attn.forward(&normed, cache, mask);
            let h = mlxcel_core::add(x, &attn_out);

            let normed = self
                .post_attention_layernorm
                .as_ref()
                .expect("post_attention_layernorm required for sequential")
                .forward(&h);
            let mlp_out = self.mlp.forward(&normed);
            mlxcel_core::add(&h, &mlp_out)
        }
    }

    pub fn forward_batched(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        layer_idx: usize,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let q = self.self_attn.q_proj.forward(&normed);
        let k = self.self_attn.k_proj.forward(&normed);
        let v = self.self_attn.v_proj.forward(&normed);
        let seq_len = mlxcel_core::array_shape(&q)[1];
        let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
            caches, seq_len, 0, "StableLM", layer_idx,
        );
        let attn = self.self_attn.o_proj.forward(&forward_split_attention(
            &self.self_attn,
            &q,
            &k,
            &v,
            caches,
            &metadata,
            mask,
        ));
        let h = mlxcel_core::add(x, &attn);
        if self.use_parallel_residual {
            mlxcel_core::add(&h, &self.mlp.forward(&normed))
        } else {
            let normed = self
                .post_attention_layernorm
                .as_ref()
                .expect("post_attention_layernorm required for sequential")
                .forward(&h);
            mlxcel_core::add(&h, &self.mlp.forward(&normed))
        }
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);

        let self_attn = Attention::from_weights(weights, args, &format!("{}.self_attn", prefix))?;
        let mlp = MLP::from_weights(weights, args, &format!("{}.mlp", prefix))?;

        // Load input LayerNorm
        let ln_weight_name = format!("{}.input_layernorm.weight", prefix);
        let ln_bias_name = format!("{}.input_layernorm.bias", prefix);

        let weight = weights
            .get(&ln_weight_name)
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Weight not found: {}", ln_weight_name))?;

        let bias = weights.get(&ln_bias_name).map(|b| mlxcel_core::copy(b));

        let input_layernorm = LayerNorm::new(weight, bias, args.layer_norm_eps);

        // Load post-attention LayerNorm (only if not using parallel residual)
        let post_attention_layernorm = if !args.use_parallel_residual {
            let ln_weight_name = format!("{}.post_attention_layernorm.weight", prefix);
            let ln_bias_name = format!("{}.post_attention_layernorm.bias", prefix);

            let weight = weights
                .get(&ln_weight_name)
                .map(|w| mlxcel_core::copy(w))
                .ok_or_else(|| format!("Weight not found: {}", ln_weight_name))?;

            let bias = weights.get(&ln_bias_name).map(|b| mlxcel_core::copy(b));

            Some(LayerNorm::new(weight, bias, args.layer_norm_eps))
        } else {
            None
        };

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            use_parallel_residual: args.use_parallel_residual,
        })
    }
}

// StableLM Model.
pub struct StableLMModel {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<TransformerBlock>,
    pub norm: LayerNorm,
    pub lm_head: UnifiedLinear,
    eos_token_ids: Vec<i32>,
}

impl StableLMModel {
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
        let h = mlxcel_core::generate::select_row(h, row);

        // Final norm
        let h = self.norm.forward(&h);

        // LM head
        self.lm_head.forward(&h)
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
                "StableLM",
                layer_idx,
            );
            h = self.layers[layer_idx].forward_batched(&h, &mut caches, layer_idx, mask);
        }
        self.lm_head.forward(&self.norm.forward(&h))
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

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
        let weights = crate::models::load_text_weights(model_dir, None)?;

        // Create model
        let model = Self::from_weights(&weights, &args)?;

        Ok((model, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        // Load embedding (auto-detects quantization)
        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        // Load layers
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = TransformerBlock::from_weights(weights, args, i)?;
            layers.push(layer);
        }

        // Load final norm
        let norm_weight_name = "model.norm.weight";
        let norm_bias_name = "model.norm.bias";

        let weight = weights
            .get(norm_weight_name)
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Weight not found: {}", norm_weight_name))?;

        let bias = weights.get(norm_bias_name).map(|b| mlxcel_core::copy(b));

        let norm = LayerNorm::new(weight, bias, args.layer_norm_eps);

        // Load LM head
        let lm_head = UnifiedLinear::from_weights(weights, "lm_head", group_size, bits)?;

        // Parse EOS token IDs from config
        let eos_token_ids = match &args.eos_token_id {
            Some(serde_json::Value::Number(n)) => {
                vec![n.as_i64().unwrap_or(0) as i32]
            }
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_i64().map(|n| n as i32))
                .collect(),
            _ => vec![0],
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            eos_token_ids,
        })
    }
}

// LanguageModel trait implementation.
impl LanguageModel for StableLMModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        StableLMModel::forward(self, input_ids, caches, mask)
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

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }
    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        route_batched_decode(self, input_ids, batch_caches, |caches| {
            self.forward_batched_impl(input_ids, caches, mask)
        })
    }

    fn make_caches(&self) -> Vec<KVCache> {
        StableLMModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}

#[cfg(test)]
mod batched_tests {
    use super::*;
    fn put(w: &mut WeightMap, key: &str, shape: &[i32], seed: f32) {
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|i| seed + (i % 11) as f32 * 0.003).collect();
        w.insert(key.into(), mlxcel_core::from_slice_f32(&data, shape));
    }
    fn model() -> StableLMModel {
        model_with(serde_json::json!({}))
    }
    /// A YaRN block at partial rotary 0.5, so the magnitude correction is
    /// live and half of every head is pass-through.
    fn yarn_model() -> StableLMModel {
        model_with(serde_json::json!({
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 16
            }
        }))
    }
    fn model_with(extra: serde_json::Value) -> StableLMModel {
        let mut config: serde_json::Value = serde_json::from_str(r#"{"model_type":"stablelm","vocab_size":32,"hidden_size":8,"num_attention_heads":2,"num_hidden_layers":1,"num_key_value_heads":2,"intermediate_size":12,"rope_theta":10000.0,"use_qkv_bias":false,"partial_rotary_factor":0.5,"layer_norm_eps":0.00001,"use_parallel_residual":true,"qk_layernorm":false}"#).unwrap();
        for (k, v) in extra.as_object().unwrap() {
            config[k] = v.clone();
        }
        let args: ModelArgs = serde_json::from_value(config).unwrap();
        let mut w = WeightMap::new();
        put(&mut w, "model.embed_tokens.weight", &[32, 8], -0.1);
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(
                &mut w,
                &format!("model.layers.0.self_attn.{name}.weight"),
                &[8, 8],
                0.01,
            );
        }
        put(
            &mut w,
            "model.layers.0.mlp.gate_proj.weight",
            &[12, 8],
            0.02,
        );
        put(&mut w, "model.layers.0.mlp.up_proj.weight", &[12, 8], -0.02);
        put(
            &mut w,
            "model.layers.0.mlp.down_proj.weight",
            &[8, 12],
            0.01,
        );
        for p in ["model.layers.0.input_layernorm", "model.norm"] {
            put(&mut w, &format!("{p}.weight"), &[8], 0.9);
            put(&mut w, &format!("{p}.bias"), &[8], 0.01);
        }
        put(&mut w, "lm_head.weight", &[32, 8], 0.02);
        StableLMModel::from_weights(&w, &args).unwrap()
    }

    crate::models::last_row_logits_harness::last_row_case!(stablelm_last_row_logits, model);
    #[test]
    fn native_batched_decode_matches_three_unequal_rows() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let model = model();
        let prompts: &[&[i32]] = &[&[1], &[2, 3], &[4, 5, 6]];
        crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
            &model,
            prompts,
            &[7, 8, 9],
            1e-4,
        );
        crate::models::batched_decode_harness::assert_single_row_batch_is_single_sequence_forward(
            &model,
            &[1, 2],
            3,
        );
        crate::models::batched_decode_harness::assert_empty_batch_returns_empty_logits(&model);
    }

    /// YaRN scales only the rotated lanes (upstream `x[..., :dims]`), so the
    /// batched route, which hands `fast_rope` the full head, must leave the
    /// pass-through half of q and k untouched and agree with the
    /// single-sequence route, which slices before rotating.
    #[test]
    fn yarn_partial_rope_batched_route_matches_the_sliced_route() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let model = yarn_model();
        let attn = &model.layers[0].self_attn;
        assert!(
            attn.rope.attn_scale() > 1.0,
            "yarn block must carry an mscale"
        );
        assert_eq!((attn.rope_dims, attn.head_dim), (2, 4));
        let data: Vec<f32> = (0..16).map(|i| 0.1 + i as f32 * 0.05).collect();
        let q = mlxcel_core::from_slice_f32(&data, &[2, 2, 1, 4]);
        let k = mlxcel_core::from_slice_f32(&data, &[2, 2, 1, 4]);
        let offsets = [3, 5];
        let (q_full, k_full) = attn.apply_rope_batched(&q, &k, &offsets);

        let q_rot = mlxcel_core::slice_last_dim(&q, 0, 2);
        let k_rot = mlxcel_core::slice_last_dim(&k, 0, 2);
        let (q_rot, k_rot) = attn.apply_rope_batched(&q_rot, &k_rot, &offsets);
        let q_ref = mlxcel_core::concatenate(&q_rot, &mlxcel_core::slice_last_dim(&q, 2, 4), -1);
        let k_ref = mlxcel_core::concatenate(&k_rot, &mlxcel_core::slice_last_dim(&k, 2, 4), -1);
        for (got, want) in [(&q_full, &q_ref), (&k_full, &k_ref)] {
            mlxcel_core::eval(got);
            mlxcel_core::eval(want);
            let got = mlxcel_core::utils::array_to_vec_f32(got);
            let want = mlxcel_core::utils::array_to_vec_f32(want);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() < 1e-6, "lane {i}: batched {g} vs sliced {w}");
            }
        }
    }

    #[test]
    fn yarn_partial_rope_batched_decode_matches_sequential() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let model = yarn_model();
        crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
            &model,
            &[&[1], &[2, 3], &[4, 5, 6]],
            &[7, 8, 9],
            1e-4,
        );
    }
}
