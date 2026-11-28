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

//! Lille 130M (`lille-130m`, `LilleForCausalLM`) text model implementation.
//!
//! Reference: the `Nikity/lille-130m-*` model cards and weights. No mlx-lm
//! implementation exists, so the module layout is a reconstruction from the
//! checkpoint key inventory and the published architecture notes.
//!
//! A small Llama-style dense decoder with three layout quirks:
//!
//! - One fused `qkv_proj` (no bias) with grouped-query attention, split into
//!   `[n_head * hd, n_kv * hd, n_kv * hd]` (10 query heads and 2 KV heads on
//!   the published checkpoints).
//! - The RMSNorms live inside the sub-modules (`attention.norm`,
//!   `feed_forward.norm`); the block has no norms of its own.
//! - Traditional (interleaved-pair) RoPE over the full head width.
//!
//! The SwiGLU width is not in `config.json`; it is derived from `n_embd` (see
//! [`ModelArgs::mlp_hidden`]) and checked against the weights at load. The
//! output head is always the tied embedding table.

use mlxcel_core::batched_decode::{SplitAttention, SplitAttentionShape, forward_split_attention};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{
    FusedQKVLinear, KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear, compiled_swiglu_mlp,
};
use mlxcel_core::utils::{pipeline_hint, silu};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use std::path::Path;

#[path = "lille_130m_config.rs"]
mod config;
#[path = "lille_130m_shapes.rs"]
mod shapes;
pub use config::{EosTokenId, ModelArgs, Quantization};

/// A required tensor, copied at checkpoint dtype.
fn weight_copy(weights: &WeightMap, key: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(key)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("lille-130m: missing tensor {key}"))
}

fn rms_norm(weights: &WeightMap, key: &str, eps: f32) -> Result<RMSNorm, String> {
    Ok(RMSNorm::new(weight_copy(weights, key)?, eps))
}

// Attention (norm inside the sub-module).

pub struct Attention {
    pub norm: RMSNorm,
    pub qkv: FusedQKVLinear,
    pub out_proj: UnifiedLinear,
    pub rope_base: f32,
    pub scale: f32,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
}

impl Attention {
    /// RoPE is traditional (interleaved pairs) over the full head width.
    fn rope(&self, x: &MlxArray, offset: i32) -> UniquePtr<MlxArray> {
        mlxcel_core::fast_rope(x, self.head_dim, true, self.rope_base, 1.0, offset)
    }

    /// `[B, L, n * hd]` to `[B, n, L, hd]`.
    fn to_heads(t: &MlxArray, b: i32, l: i32, n: i32, hd: i32) -> UniquePtr<MlxArray> {
        let t = mlxcel_core::reshape(t, &[b, l, n, hd]);
        mlxcel_core::transpose_axes(&t, &[0, 2, 1, 3])
    }

    /// Returns `out_proj(sdpa(...))`; the caller adds the residual.
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let (q, k, v) = self.qkv.forward(&self.norm.forward(x));
        let q = Self::to_heads(&q, b, l, self.n_heads, self.head_dim);
        let k = Self::to_heads(&k, b, l, self.n_kv_heads, self.head_dim);
        let v = Self::to_heads(&v, b, l, self.n_kv_heads, self.head_dim);

        let offset = cache.offset;
        let (q, k) = (self.rope(&q, offset), self.rope(&k, offset));
        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        // Every generation path passes `mask == None` for a prefill and
        // expects the model to build its own causal mask.
        let attn = if let Some(m) = mask {
            let mask_ptr = m as *const _;
            // SAFETY: `mask_ptr` derives from a live `&MlxArray` that outlives
            // this call.
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q, &cache_k, &cache_v, self.scale, mask_ptr, 0.0, 0,
                )
            }
        } else {
            mlxcel_core::causal_attention(&q, &cache_k, &cache_v, self.scale, 0.0, 0)
        };
        let attn = mlxcel_core::transpose_axes(&attn, &[0, 2, 1, 3]);
        let attn = mlxcel_core::reshape(&attn, &[b, l, self.n_heads * self.head_dim]);
        self.out_proj.forward(&attn)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let (gs, bits) = (args.group_size(), args.bits());
        let head_dim = args.head_dim() as i32;
        let (n_heads, n_kv_heads) = (args.n_head as i32, args.n_kv_heads as i32);
        Ok(Self {
            norm: rms_norm(
                weights,
                &format!("{prefix}.norm.weight"),
                args.layer_norm_eps,
            )?,
            qkv: FusedQKVLinear::from_weights_fused(
                weights, prefix, gs, bits, n_heads, n_kv_heads, head_dim,
            )?,
            out_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.out_proj"),
                gs,
                bits,
            )?,
            rope_base: args.rope_theta,
            scale: (head_dim as f32).powf(-0.5),
            n_heads,
            n_kv_heads,
            head_dim,
        })
    }
}

impl SplitAttention for Attention {
    fn split_shape(&self) -> SplitAttentionShape {
        SplitAttentionShape {
            num_heads: self.n_heads,
            num_kv_heads: self.n_kv_heads,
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
        let rope = |t: &MlxArray| {
            mlxcel_core::fast_rope_batched(t, self.head_dim, true, self.rope_base, 1.0, offsets)
        };
        (rope(q), rope(k))
    }
}

// SwiGLU MLP (norm inside the sub-module).

pub struct FeedForward {
    pub norm: RMSNorm,
    pub gate_proj: UnifiedLinear,
    pub up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
}

impl FeedForward {
    /// Returns `down_proj(silu(gate_proj(m)) * up_proj(m))` for the normed
    /// input `m`; the caller adds the residual.
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let m = self.norm.forward(x);
        if let Some(out) = compiled_swiglu_mlp(&m, &self.gate_proj, &self.up_proj, &self.down_proj)
        {
            return out;
        }
        let gated = mlxcel_core::multiply(
            &silu(&self.gate_proj.forward(&m)),
            &self.up_proj.forward(&m),
        );
        self.down_proj.forward(&gated)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let (gs, bits) = (args.group_size(), args.bits());
        let lin = |name: &str| {
            UnifiedLinear::from_weights(weights, &format!("{prefix}.{name}"), gs, bits)
        };
        Ok(Self {
            norm: rms_norm(
                weights,
                &format!("{prefix}.norm.weight"),
                args.layer_norm_eps,
            )?,
            gate_proj: lin("gate_proj")?,
            up_proj: lin("up_proj")?,
            down_proj: lin("down_proj")?,
        })
    }
}

// Block: two residual adds, no block-level norms.

pub struct Block {
    pub attention: Attention,
    pub feed_forward: FeedForward,
}

impl Block {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let h = mlxcel_core::add(x, &self.attention.forward(x, cache, mask));
        mlxcel_core::add(&h, &self.feed_forward.forward(&h))
    }

    pub fn forward_batched(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        layer_idx: usize,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let attn = &self.attention;
        let (q, k, v) = attn.qkv.forward(&attn.norm.forward(x));
        let seq_len = mlxcel_core::array_shape(&q)[1];
        let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
            caches,
            seq_len,
            0,
            "Lille130m",
            layer_idx,
        );
        let a = attn.out_proj.forward(&forward_split_attention(
            attn, &q, &k, &v, caches, &metadata, mask,
        ));
        let h = mlxcel_core::add(x, &a);
        mlxcel_core::add(&h, &self.feed_forward.forward(&h))
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("transformer.layers.{layer_idx}");
        Ok(Self {
            attention: Attention::from_weights(weights, args, &format!("{prefix}.attention"))?,
            feed_forward: FeedForward::from_weights(
                weights,
                args,
                &format!("{prefix}.feed_forward"),
            )?,
        })
    }
}

// Model.

pub struct Lille130mModel {
    pub tok_embeddings: UnifiedEmbedding,
    pub layers: Vec<Block>,
    pub norm: RMSNorm,
    eos_token_ids: Vec<i32>,
}

impl Lille130mModel {
    /// Run the blocks and the final norm. `row` slices one position before
    /// the final norm so a prefill projects a single row through the head.
    fn hidden_states(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.tok_embeddings.forward(input_ids);
        let n = self.layers.len();
        for (i, block) in self.layers.iter().enumerate() {
            h = block.forward(&h, &mut caches[i], mask);
            pipeline_hint(&h, i, n);
        }
        let h = mlxcel_core::generate::select_row(h, row);
        self.norm.forward(&h)
    }

    /// Logits are always the tied embedding table.
    pub(crate) fn logits_from_hidden(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        self.tok_embeddings.as_linear(h)
    }

    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_states(input_ids, caches, mask, None);
        self.logits_from_hidden(&h)
    }

    pub fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.tok_embeddings.forward(input_ids);
        let n = self.layers.len();
        for layer_idx in 0..n {
            let mut caches = crate::models::batched_decode_cache::collect_layer_caches(
                batch_caches,
                "Lille130m",
                layer_idx,
            );
            h = self.layers[layer_idx].forward_batched(&h, &mut caches, layer_idx, mask);
            pipeline_hint(&h, layer_idx, n);
        }
        self.logits_from_hidden(&self.norm.forward(&h))
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        args.validate()?;

        let weights = crate::models::load_text_weights(model_dir, None)?;
        let model = Self::from_weights(&weights, &args)?;
        Ok((model, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        args.validate()?;
        let sanitized;
        let weights = if needs_sanitize(weights) {
            sanitized = sanitize_weights(weights);
            &sanitized
        } else {
            weights
        };

        let (gs, bits) = (args.group_size(), args.bits());
        let tok_embeddings =
            UnifiedEmbedding::from_weights(weights, "transformer.tok_embeddings", gs, bits)?;
        let layers = (0..args.n_layer)
            .map(|i| Block::from_weights(weights, args, i))
            .collect::<Result<Vec<_>, _>>()?;
        let model = Self {
            tok_embeddings,
            layers,
            norm: rms_norm(weights, "transformer.norm.weight", args.layer_norm_eps)?,
            eos_token_ids: args.eos_token_ids(),
        };
        // Before any op runs on the tensors: building the layers only copies.
        shapes::check_matrices(&model, args)?;
        Ok(model)
    }
}

// Weight sanitation.

/// The bf16 original stores RoPE buffers (`rotary_emb.cos_cached`,
/// `sin_cached`, `inv_freq`); RoPE is recomputed from `rope_theta`.
fn is_dropped(key: &str) -> bool {
    key.contains("rotary_emb") || key.starts_with("lm_head.")
}

fn needs_sanitize(weights: &WeightMap) -> bool {
    weights.keys().any(|k| is_dropped(k))
}

/// Drop RoPE buffers and any `lm_head.*` (the head is tied). Idempotent: an
/// already sanitized map passes through unchanged.
pub fn sanitize_weights(weights: &WeightMap) -> WeightMap {
    weights
        .iter()
        .filter(|(k, _)| !is_dropped(k))
        .map(|(k, v)| (k.clone(), mlxcel_core::copy(v)))
        .collect()
}

// LanguageModel trait implementation.

impl LanguageModel for Lille130mModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        Lille130mModel::forward(self, input_ids, caches, mask)
    }

    /// The final norm and the tied head act per position, so slicing the
    /// hidden row first equals slicing the full logits.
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
        let h = self.hidden_states(input_ids, caches, mask, Some(last_pos));
        Some(self.logits_from_hidden(&h))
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
        Lille130mModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}

#[cfg(test)]
#[path = "lille_130m_tests.rs"]
mod tests;
