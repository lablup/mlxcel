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

//! MiniCPM3 model implementation using mlxcel-core
//!
//! Key features:
//! - MLA (Multi-head Latent Attention) with q_lora_rank and kv_lora_rank
//! - Split head dimensions: qk_nope_head_dim + qk_rope_head_dim
//! - SuScaledRoPE for position encoding
//! - Embedding, residual, and output scaling (like MiniCPM)

use mlxcel_core::cache::attend_batched;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{PrefillAttention, prefill_causal_mask, repeat_kv, silu, slice_axis};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, concatenate};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

// Configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    pub model_type: String,
    pub hidden_size: usize,
    pub dim_model_base: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub vocab_size: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f32,

    // MLA parameters
    pub q_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub kv_lora_rank: usize,

    // Scaling factors
    pub scale_depth: f32,
    pub scale_emb: f32,
    pub max_position_embeddings: usize,

    #[serde(default)]
    pub attention_bias: bool,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    #[serde(default)]
    pub rope_scaling: Option<HashMap<String, serde_json::Value>>,

    #[serde(default)]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub quantization: Option<Quantization>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

fn default_rope_theta() -> f32 {
    1000000.0
}

impl ModelArgs {
    pub fn v_head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn residual_scale(&self) -> f32 {
        self.scale_depth / (self.num_hidden_layers as f32).sqrt()
    }

    pub fn output_scale(&self) -> f32 {
        self.hidden_size as f32 / self.dim_model_base as f32
    }

    pub fn original_max_pos(&self) -> usize {
        self.rope_scaling
            .as_ref()
            .and_then(|s| s.get("original_max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(4096)
    }

    pub fn long_factor(&self) -> f32 {
        self.rope_scaling
            .as_ref()
            .and_then(|s| s.get("long_factor"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(1.0)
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

// SuScaledRoPE - Su-scaled rotary position embedding.
struct SuScaledRoPE {
    scaled_base: f32,
    mscale: f32,
    dims: i32,
}

impl SuScaledRoPE {
    fn new(
        dims: usize,
        base: f32,
        max_pos: usize,
        original_max_pos: usize,
        long_factor: f32,
    ) -> Self {
        let factor = max_pos as f32 / original_max_pos as f32;
        let scaled_base = base * long_factor;

        let mscale = if factor <= 1.0 {
            1.0
        } else {
            (1.0 + (factor.ln() / (original_max_pos as f32).ln())).sqrt()
        };

        Self {
            scaled_base,
            mscale,
            dims: dims as i32,
        }
    }

    fn forward(&self, x: &MlxArray, offset: i32) -> UniquePtr<MlxArray> {
        mlxcel_core::fast_rope(x, self.dims, false, self.scaled_base, self.mscale, offset)
    }

    fn forward_batched(&self, x: &MlxArray, offsets: &[i32]) -> UniquePtr<MlxArray> {
        mlxcel_core::fast_rope_batched(x, self.dims, false, self.scaled_base, self.mscale, offsets)
    }
}

// MLA Attention.
#[allow(dead_code)]
struct MLAAttention {
    // Query path: x -> q_a_proj -> q_a_layernorm -> q_b_proj
    q_a_proj: UnifiedLinear,
    q_a_layernorm: RMSNorm,
    q_b_proj: UnifiedLinear,

    // KV path: x -> kv_a_proj_with_mqa -> split (compressed_kv, k_pe)
    //              -> kv_a_layernorm(compressed_kv) -> kv_b_proj
    kv_a_proj_with_mqa: UnifiedLinear,
    kv_a_layernorm: RMSNorm,
    kv_b_proj: UnifiedLinear,

    o_proj: UnifiedLinear,

    num_heads: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    q_head_dim: usize,
    scale: f32,

    rope: SuScaledRoPE,
}

impl MLAAttention {
    fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut KVCache,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        // Query path: x -> q_a_proj -> q_a_layernorm -> q_b_proj -> reshape
        let q = self.q_a_proj.forward(x);
        let q = self.q_a_layernorm.forward(&q);
        let q = self.q_b_proj.forward(&q);
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads as i32, self.q_head_dim as i32]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);

        // Split query into nope and pe parts
        let q_nope = slice_axis(&q, -1, 0, self.qk_nope_head_dim as i32);
        let q_pe = slice_axis(&q, -1, self.qk_nope_head_dim as i32, -1);

        // KV path: x -> kv_a_proj_with_mqa -> split (compressed_kv, k_pe)
        let kv_compressed = self.kv_a_proj_with_mqa.forward(x);
        let compressed_kv = slice_axis(&kv_compressed, -1, 0, self.kv_lora_rank as i32);
        let k_pe = slice_axis(&kv_compressed, -1, self.kv_lora_rank as i32, -1);

        // Reshape k_pe: [B, L, rope_dim] -> [B, 1, L, rope_dim]
        let k_pe = mlxcel_core::reshape(&k_pe, &[b, l, 1, self.qk_rope_head_dim as i32]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);

        // kv_a_layernorm(compressed_kv) -> kv_b_proj -> reshape -> split
        let kv = self.kv_a_layernorm.forward(&compressed_kv);
        let kv = self.kv_b_proj.forward(&kv);
        let kv = mlxcel_core::reshape(&kv, &[b, l, self.num_heads as i32, -1]);
        let kv = mlxcel_core::transpose_axes(&kv, &[0, 2, 1, 3]);

        // Split kv into k_nope and values
        let k_nope = slice_axis(&kv, -1, 0, self.qk_nope_head_dim as i32);
        let values = slice_axis(&kv, -1, self.qk_nope_head_dim as i32, -1);

        // Apply RoPE to q_pe and k_pe
        let offset = cache.seq_len();
        let q_pe = self.rope.forward(&q_pe, offset);
        let k_pe = self.rope.forward(&k_pe, offset);

        // Broadcast k_pe to all heads: [B, 1, L, rope_dim] -> [B, H, L, rope_dim]
        let k_pe = repeat_kv(&k_pe, self.num_heads as i32);

        // Concatenate: queries = [q_nope, q_pe], keys = [k_nope, k_pe]
        let queries = concatenate(&q_nope, &q_pe, -1);
        let keys = concatenate(&k_nope, &k_pe, -1);

        // Update cache
        let (keys, values) = cache.update_and_fetch(keys, values);

        // Scaled dot product attention
        let output = if l > 1 && mask.is_none() {
            // Single-row prefill whose causality MLX's causal mode supplies
            // (`prefill_causal_mask`, #3072).
            mlxcel_core::maskless_prefill_attention(&queries, &keys, &values, self.scale, 0)
        } else if l > 1 {
            // Prefill: use mask
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &queries, &keys, &values, self.scale, mask_ptr, 0.0, 0,
                )
            }
        } else {
            // Single token: use causal SDPA (no mask needed)
            mlxcel_core::causal_attention(&queries, &keys, &values, self.scale, 0.0, 0)
        };

        // Reshape output: [B, H, L, D] -> [B, L, H*D]
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, l, -1]);

        self.o_proj.forward(&output)
    }

    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let batch = caches.len() as i32;
        let q = self.q_a_proj.forward(x);
        let q = self.q_a_layernorm.forward(&q);
        let q = self.q_b_proj.forward(&q);
        let q = mlxcel_core::reshape(
            &q,
            &[batch, 1, self.num_heads as i32, self.q_head_dim as i32],
        );
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let q_nope = slice_axis(&q, -1, 0, self.qk_nope_head_dim as i32);
        let q_pe = slice_axis(&q, -1, self.qk_nope_head_dim as i32, -1);
        let compressed = self.kv_a_proj_with_mqa.forward(x);
        let latent = slice_axis(&compressed, -1, 0, self.kv_lora_rank as i32);
        let k_pe = slice_axis(&compressed, -1, self.kv_lora_rank as i32, -1);
        let k_pe = mlxcel_core::reshape(&k_pe, &[batch, 1, 1, self.qk_rope_head_dim as i32]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);
        let kv = self
            .kv_b_proj
            .forward(&self.kv_a_layernorm.forward(&latent));
        let kv = mlxcel_core::reshape(&kv, &[batch, 1, self.num_heads as i32, -1]);
        let kv = mlxcel_core::transpose_axes(&kv, &[0, 2, 1, 3]);
        let k_nope = slice_axis(&kv, -1, 0, self.qk_nope_head_dim as i32);
        let values = slice_axis(&kv, -1, self.qk_nope_head_dim as i32, -1);
        let offsets: Vec<i32> = caches.iter().map(|cache| cache.seq_len()).collect();
        let q_pe = self.rope.forward_batched(&q_pe, &offsets);
        let k_pe = self.rope.forward_batched(&k_pe, &offsets);
        let k_pe = repeat_kv(&k_pe, self.num_heads as i32);
        let queries = concatenate(&q_nope, &q_pe, -1);
        let keys = concatenate(&k_nope, &k_pe, -1);
        let output = attend_batched(&queries, &keys, &values, caches, self.scale, None);
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[batch, 1, -1]);
        self.o_proj.forward(&output)
    }
}

// MLP.
struct MLP {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl MLP {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = silu(&self.gate_proj.forward(x));
        let up = self.up_proj.forward(x);
        let h = mlxcel_core::multiply(&gate, &up);
        self.down_proj.forward(&h)
    }
}

// Decoder Layer.
struct DecoderLayer {
    self_attn: MLAAttention,
    mlp: MLP,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    residual_scale: f32,
}

impl DecoderLayer {
    fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut KVCache,
    ) -> UniquePtr<MlxArray> {
        // r = self_attn(input_layernorm(x))
        // h = x + r * residual_scale
        let normed = self.input_layernorm.forward(x);
        let r = self.self_attn.forward(&normed, mask, cache);
        let r_scaled = mlxcel_core::multiply_scalar(&r, self.residual_scale);
        let h = mlxcel_core::add(x, &r_scaled);

        // r = mlp(post_attention_layernorm(h))
        // out = h + r * residual_scale
        let normed = self.post_attention_layernorm.forward(&h);
        let r = self.mlp.forward(&normed);
        let r_scaled = mlxcel_core::multiply_scalar(&r, self.residual_scale);
        mlxcel_core::add(&h, &r_scaled)
    }

    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn = self.self_attn.forward_batched_decode(&normed, caches);
        let attn = mlxcel_core::multiply_scalar(&attn, self.residual_scale);
        let h = mlxcel_core::add(x, &attn);
        let normed = self.post_attention_layernorm.forward(&h);
        let mlp = mlxcel_core::multiply_scalar(&self.mlp.forward(&normed), self.residual_scale);
        mlxcel_core::add(&h, &mlp)
    }
}

// MiniCPM3 Model.
pub struct MiniCPM3Model {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<DecoderLayer>,
    norm: RMSNorm,
    lm_head: Option<UnifiedLinear>,
    scale_emb: f32,
    output_scale: f32,
}

impl MiniCPM3Model {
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
        // Embed with scaling
        let h = self.embed_tokens.forward(input_ids);
        let mut h = mlxcel_core::multiply_scalar(&h, self.scale_emb);

        let shape = mlxcel_core::array_shape(&h);
        let seq_len = shape[1];

        // Create causal mask if needed. A single row leaves causality to MLX's
        // causal mode where MLX fuses it (#3072); the concatenated query and
        // key heads are wider than the value heads, so this usually keeps the
        // array.
        let mask = if seq_len > 1 {
            let offset = caches.first().map(|c| c.seq_len()).unwrap_or(0);
            self.layers.first().and_then(|layer| {
                let attn = &layer.self_attn;
                let attention =
                    PrefillAttention::new(attn.num_heads, attn.num_heads, attn.q_head_dim)
                        .with_value_dim(attn.v_head_dim);
                let dtype = mlxcel_core::array_dtype(&h);
                prefill_causal_mask(seq_len, offset, shape[0], attention, dtype)
            })
        } else {
            mask.map(mlxcel_core::copy)
        };

        // Forward through layers
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward(&h, mask.as_deref(), cache);
        }
        let h = mlxcel_core::generate::select_row(h, row);

        // Final norm
        let h = self.norm.forward(&h);

        // Apply output scaling (inverse)
        let h = if self.output_scale != 1.0 {
            mlxcel_core::divide_scalar(&h, self.output_scale)
        } else {
            h
        };

        // LM head
        if let Some(ref head) = self.lm_head {
            head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
    ) -> UniquePtr<MlxArray> {
        crate::models::mla_batched::validate_mla_decode_batch(
            "MiniCPM3Model",
            input_ids,
            batch_caches,
            self.layers.len(),
        );
        let h = self.embed_tokens.forward(input_ids);
        let mut h = mlxcel_core::multiply_scalar(&h, self.scale_emb);
        for layer_idx in 0..self.layers.len() {
            let mut caches: Vec<&mut KVCache> = batch_caches
                .iter_mut()
                .map(|row| &mut row[layer_idx])
                .collect();
            h = self.layers[layer_idx].forward_batched_decode(&h, &mut caches);
        }
        let h = self.norm.forward(&h);
        let h = if self.output_scale != 1.0 {
            mlxcel_core::divide_scalar(&h, self.output_scale)
        } else {
            h
        };
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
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

        // Load embedding
        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        // Load layers
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = load_decoder_layer(weights, args, i)?;
            layers.push(layer);
        }

        // Load final norm
        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        // Load LM head
        let lm_head = if !args.tie_word_embeddings {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        } else {
            None
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            scale_emb: args.scale_emb,
            output_scale: args.output_scale(),
        })
    }
}

// Weight Loading Helpers.
fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", name))
}

fn load_decoder_layer(
    weights: &WeightMap,
    args: &ModelArgs,
    layer_idx: usize,
) -> Result<DecoderLayer, String> {
    let prefix = format!("model.layers.{}", layer_idx);
    let group_size = args.group_size();
    let bits = args.bits();

    // Load attention
    let self_attn = load_mla_attention(weights, args, &format!("{}.self_attn", prefix))?;

    // Load MLP
    let mlp = MLP {
        gate_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{}.mlp.gate_proj", prefix),
            group_size,
            bits,
        )?,
        up_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{}.mlp.up_proj", prefix),
            group_size,
            bits,
        )?,
        down_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{}.mlp.down_proj", prefix),
            group_size,
            bits,
        )?,
    };

    // Load norms
    let input_layernorm_weight =
        get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?;
    let post_attention_layernorm_weight = get_weight_copy(
        weights,
        &format!("{}.post_attention_layernorm.weight", prefix),
    )?;

    Ok(DecoderLayer {
        self_attn,
        mlp,
        input_layernorm: RMSNorm::new(input_layernorm_weight, args.rms_norm_eps),
        post_attention_layernorm: RMSNorm::new(post_attention_layernorm_weight, args.rms_norm_eps),
        residual_scale: args.residual_scale(),
    })
}

fn load_mla_attention(
    weights: &WeightMap,
    args: &ModelArgs,
    prefix: &str,
) -> Result<MLAAttention, String> {
    let group_size = args.group_size();
    let bits = args.bits();

    Ok(MLAAttention {
        q_a_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{}.q_a_proj", prefix),
            group_size,
            bits,
        )?,
        q_a_layernorm: RMSNorm::new(
            get_weight_copy(weights, &format!("{}.q_a_layernorm.weight", prefix))?,
            1e-6,
        ),
        q_b_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{}.q_b_proj", prefix),
            group_size,
            bits,
        )?,
        kv_a_proj_with_mqa: UnifiedLinear::from_weights(
            weights,
            &format!("{}.kv_a_proj_with_mqa", prefix),
            group_size,
            bits,
        )?,
        kv_a_layernorm: RMSNorm::new(
            get_weight_copy(weights, &format!("{}.kv_a_layernorm.weight", prefix))?,
            1e-6,
        ),
        kv_b_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{}.kv_b_proj", prefix),
            group_size,
            bits,
        )?,
        o_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{}.o_proj", prefix),
            group_size,
            bits,
        )?,
        num_heads: args.num_attention_heads,
        kv_lora_rank: args.kv_lora_rank,
        qk_nope_head_dim: args.qk_nope_head_dim,
        qk_rope_head_dim: args.qk_rope_head_dim,
        v_head_dim: args.v_head_dim(),
        q_head_dim: args.q_head_dim(),
        scale: (args.q_head_dim() as f32).powf(-0.5),
        rope: SuScaledRoPE::new(
            args.qk_rope_head_dim,
            args.rope_theta,
            args.max_position_embeddings,
            args.original_max_pos(),
            args.long_factor(),
        ),
    })
}

// LanguageModel trait implementation.
impl LanguageModel for MiniCPM3Model {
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
        MiniCPM3Model::forward(self, input_ids, caches, mask)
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
        MiniCPM3Model::make_caches(self)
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
        // The family stop table lives in the shared spec crate (#4190).
        mlxcel_model_spec::stop_tokens::canonical_stop_ids("minicpm3")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(weights: &mut WeightMap, key: &str, shape: &[i32]) {
        let n = shape.iter().product::<i32>() as usize;
        let data: Vec<f32> = (0..n)
            .map(|i| ((i * 11 + 3) % 31) as f32 * 0.003 - 0.04)
            .collect();
        weights.insert(key.to_string(), mlxcel_core::from_slice_f32(&data, shape));
    }

    fn tiny_model() -> MiniCPM3Model {
        let args = ModelArgs {
            model_type: "minicpm3".to_string(),
            hidden_size: 8,
            dim_model_base: 8,
            num_hidden_layers: 1,
            intermediate_size: 8,
            num_attention_heads: 2,
            vocab_size: 16,
            num_key_value_heads: 2,
            rms_norm_eps: 1e-6,
            q_lora_rank: 4,
            qk_nope_head_dim: 2,
            qk_rope_head_dim: 2,
            kv_lora_rank: 4,
            scale_depth: 1.0,
            scale_emb: 1.0,
            max_position_embeddings: 64,
            attention_bias: false,
            rope_theta: 10_000.0,
            rope_scaling: None,
            tie_word_embeddings: true,
            quantization: None,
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
        put(&mut weights, &format!("{a}.q_a_proj.weight"), &[4, 8]);
        put(&mut weights, &format!("{a}.q_a_layernorm.weight"), &[4]);
        put(&mut weights, &format!("{a}.q_b_proj.weight"), &[8, 4]);
        put(
            &mut weights,
            &format!("{a}.kv_a_proj_with_mqa.weight"),
            &[6, 8],
        );
        put(&mut weights, &format!("{a}.kv_a_layernorm.weight"), &[4]);
        put(&mut weights, &format!("{a}.kv_b_proj.weight"), &[12, 4]);
        put(&mut weights, &format!("{a}.o_proj.weight"), &[8, 8]);
        for proj in ["gate_proj", "up_proj"] {
            put(&mut weights, &format!("{p}.mlp.{proj}.weight"), &[8, 8]);
        }
        put(&mut weights, &format!("{p}.mlp.down_proj.weight"), &[8, 8]);
        MiniCPM3Model::from_weights(&weights, &args).expect("tiny MiniCPM3 loads")
    }

    crate::models::last_row_logits_harness::last_row_case!(minicpm3_last_row_logits, tiny_model);

    #[test]
    fn minicpm3_batched_decode_harness_covers_ragged_single_and_empty() {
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
}
