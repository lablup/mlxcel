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

//! IBM Granite (dense) model implementation using mlxcel-core.
//!
//! Granite is a Llama-style decoder with four scalar multipliers that the
//! reference applies verbatim (mirrored from
//! https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/granite.py):
//! - `embedding_multiplier`: `h = embed_tokens(x) * embedding_multiplier`
//! - `attention_multiplier`: used as the SDPA scale (replaces `1/sqrt(head_dim)`)
//! - `residual_multiplier`: scales every residual branch, `h = x + r * residual_multiplier`
//! - `logits_scaling`: divides the final logits, `out = logits / logits_scaling`
//!
//! Weight naming and the rest of the block match the standard Llama layout, so
//! the implementation reuses the shared `UnifiedLinear` / `RMSNorm` helpers.

use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear, check_head_geometry};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::path::Path;

use crate::models::projection_shapes::check_swiglu_shapes;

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

    // Granite scalar multipliers.
    pub logits_scaling: f32,
    pub attention_multiplier: f32,
    pub embedding_multiplier: f32,
    pub residual_multiplier: f32,

    #[serde(default)]
    pub head_dim: Option<usize>,

    #[serde(default)]
    pub max_position_embeddings: Option<usize>,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,

    #[serde(default)]
    pub attention_bias: bool,

    #[serde(default)]
    pub mlp_bias: bool,

    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub quantization: Option<Quantization>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
    #[serde(flatten)]
    overrides: std::collections::HashMap<String, serde_json::Value>,
}

fn default_rope_theta() -> f32 {
    10_000.0
}

fn default_tie_word_embeddings() -> bool {
    true
}

impl ModelArgs {
    /// Leave zero heads to `check_head_geometry` rather than dividing by zero.
    ///
    /// Used by: Granite, GraniteMoe, Granite Vision, Granite Docling
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .or_else(|| self.hidden_size.checked_div(self.num_attention_heads))
            .unwrap_or(0)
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

    /// mlx-lm's quantization predicate can override individual modules. Look
    /// up the full exported path; scalar metadata and boolean selection flags
    /// don't change the group size or bit width. The loaders continue to
    /// identify affine/block-float planes from the checkpoint tensors.
    pub(super) fn quant_for(&self, module: &str) -> Result<(i32, i32), String> {
        let defaults = (self.group_size(), self.bits());
        let Some(entry) = self
            .quantization
            .as_ref()
            .and_then(|q| q.overrides.get(module))
        else {
            return Ok(defaults);
        };
        if entry.is_boolean() {
            return Ok(defaults);
        }
        let params: super::config::QuantizationArgs = serde_json::from_value(entry.clone())
            .map_err(|e| format!("{module}: invalid quantization override: {e}"))?;
        let group = params.group_size.unwrap_or(defaults.0);
        let bits = params.bits.unwrap_or(defaults.1);
        mlxcel_core::layers::validate_quantization_params(group, bits)
            .map_err(|e| format!("{module}: {e}"))?;
        Ok((group, bits))
    }

    pub(super) fn load_linear(
        &self,
        weights: &WeightMap,
        module: &str,
    ) -> Result<UnifiedLinear, String> {
        let (group, bits) = self.quant_for(module)?;
        UnifiedLinear::from_weights(weights, module, group, bits)
    }

    /// [`Self::load_linear`], refusing a module of another shape than the
    /// config implies (issue #4451).
    ///
    /// Used by: Granite, GraniteMoe, Granite Vision, Granite Docling
    pub(super) fn load_linear_with_shape(
        &self,
        weights: &WeightMap,
        module: &str,
        in_features: usize,
        out_features: usize,
    ) -> Result<UnifiedLinear, String> {
        let layer = self.load_linear(weights, module)?;
        layer.check_shape(module, in_features, out_features)?;
        Ok(layer)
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
}

impl Attention {
    /// Used by: Granite, GraniteMoe, Granite Vision, Granite Docling
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let hidden_size = args.hidden_size;
        let q_width = args.num_attention_heads.saturating_mul(args.head_dim());
        let kv_width = args.num_key_value_heads.saturating_mul(args.head_dim());
        let as_i32 = |n: usize| i32::try_from(n).unwrap_or(0);
        check_head_geometry(
            prefix,
            as_i32(args.num_attention_heads),
            as_i32(args.num_key_value_heads),
            as_i32(args.head_dim()),
        )?;
        let load = |leaf: &str, in_features: usize, out_features: usize| {
            let module = format!("{prefix}.{leaf}");
            args.load_linear_with_shape(weights, &module, in_features, out_features)
        };
        let q_proj = load("q_proj", hidden_size, q_width)?;
        let k_proj = load("k_proj", hidden_size, kv_width)?;
        let v_proj = load("v_proj", hidden_size, kv_width)?;
        let o_proj = load("o_proj", q_width, hidden_size)?;

        let head_dim = args.head_dim() as i32;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_key_value_heads as i32,
            head_dim,
            // Granite uses `attention_multiplier` as the SDPA scale, not 1/sqrt(head_dim).
            scale: args.attention_multiplier,
            rope_dims: head_dim,
            rope_base: args.rope_theta,
        })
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

        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset;

        let q = mlxcel_core::fast_rope(&q, self.rope_dims, false, self.rope_base, 1.0, offset);
        let k = mlxcel_core::fast_rope(&k, self.rope_dims, false, self.rope_base, 1.0, offset);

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

        self.o_proj.forward(&attn_out)
    }
}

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
            mlxcel_core::fast_rope_batched(q, self.rope_dims, false, self.rope_base, 1.0, offsets),
            mlxcel_core::fast_rope_batched(k, self.rope_dims, false, self.rope_base, 1.0, offsets),
        )
    }
}

// MLP (SwiGLU).
pub struct MLP {
    pub gate_proj: UnifiedLinear,
    pub up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
}

impl MLP {
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let gate_proj = args.load_linear(weights, &format!("{prefix}.gate_proj"))?;
        let up_proj = args.load_linear(weights, &format!("{prefix}.up_proj"))?;
        let down_proj = args.load_linear(weights, &format!("{prefix}.down_proj"))?;

        check_swiglu_shapes(
            prefix,
            &gate_proj,
            &up_proj,
            &down_proj,
            args.hidden_size,
            args.intermediate_size,
            args.hidden_size,
        )?;

        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }
}

// Transformer block with Granite residual scaling.
pub struct TransformerBlock {
    pub self_attn: Attention,
    pub mlp: MLP,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
    pub residual_multiplier: f32,
}

impl TransformerBlock {
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);

        let self_attn = Attention::from_weights(weights, args, &format!("{}.self_attn", prefix))?;
        let mlp = MLP::from_weights(weights, args, &format!("{}.mlp", prefix))?;

        let input_norm_weight =
            get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?;
        let post_norm_weight = get_weight_copy(
            weights,
            &format!("{}.post_attention_layernorm.weight", prefix),
        )?;

        let input_layernorm = RMSNorm::new(input_norm_weight, args.rms_norm_eps);
        let post_attention_layernorm = RMSNorm::new(post_norm_weight, args.rms_norm_eps);

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            residual_multiplier: args.residual_multiplier,
        })
    }

    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward(&normed, cache, mask);
        let attn_out = mlxcel_core::multiply_scalar(&attn_out, self.residual_multiplier);
        let h = mlxcel_core::add(x, &attn_out);

        let normed = self.post_attention_layernorm.forward(&h);
        let ff_out = self.mlp.forward(&normed);
        let ff_out = mlxcel_core::multiply_scalar(&ff_out, self.residual_multiplier);
        mlxcel_core::add(&h, &ff_out)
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
            caches, seq_len, 0, "granite", layer_idx,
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
        let attn = mlxcel_core::multiply_scalar(&attn, self.residual_multiplier);
        let h = mlxcel_core::add(x, &attn);
        let normed = self.post_attention_layernorm.forward(&h);
        let ff = self.mlp.forward(&normed);
        let ff = mlxcel_core::multiply_scalar(&ff, self.residual_multiplier);
        mlxcel_core::add(&h, &ff)
    }
}

// Granite model.
pub struct GraniteModel {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<TransformerBlock>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    pub embedding_multiplier: f32,
    pub logits_scaling: f32,
    pub eos_token_id: i32,
}

impl GraniteModel {
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let embeds = self.input_embeddings(input_ids);
        self.forward_embeds(&embeds, caches, mask)
    }

    pub fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let h = self.embed_tokens.forward(input_ids);
        let mut h = mlxcel_core::multiply_scalar(&h, self.embedding_multiplier);
        for layer_idx in 0..self.layers.len() {
            let mut layer_caches = crate::models::batched_decode_cache::collect_layer_caches(
                batch_caches,
                "Granite",
                layer_idx,
            );
            h = self.layers[layer_idx].forward_batched(&h, &mut layer_caches, layer_idx, mask);
        }
        let h = self.norm.forward(&h);
        let logits = if let Some(ref lm_head) = self.lm_head {
            lm_head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        };
        mlxcel_core::divide_scalar(&logits, self.logits_scaling)
    }

    /// Raw token-embedding lookup with no `embedding_multiplier` applied. Used
    /// by VLM wrappers that scatter image features into the embedding stream
    /// before the multiplier (which [`Self::forward_embeds`] then applies once
    /// to the merged stream).
    pub fn input_embeddings(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.forward(input_ids)
    }

    /// Forward from a pre-computed embedding stream (token embeddings, or a
    /// VLM's merged text+image embeddings). Applies `embedding_multiplier` here,
    /// so callers must pass un-scaled embeddings. `Self::forward` is exactly
    /// this over `input_embeddings(input_ids)`.
    pub fn forward_embeds(
        &self,
        inputs_embeds: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_embeds_rows(inputs_embeds, caches, mask, None)
    }

    /// [`Self::forward_embeds`] projecting every position (`row == None`) or
    /// only position `row` (`[B, 1, vocab]`, the prefill's sampled row,
    /// #3070). `logits_scaling` divides whichever rows were projected.
    fn forward_embeds_rows(
        &self,
        inputs_embeds: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_embeddings_and_deepstack(inputs_embeds, &[], caches, mask, row)
    }

    /// Used by Granite Docling. Branches are dense [B, L, H] tensors, already
    /// aligned to this chunk, with zeros at text positions. Unlike the input
    /// embeddings they are not scaled by the embedding multiplier.
    pub(crate) fn forward_with_embeddings_and_deepstack(
        &self,
        inputs_embeds: &MlxArray,
        deepstack: &[UniquePtr<MlxArray>],
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        // Scale the merged stream: h = inputs_embeds * embedding_multiplier.
        let mut h = mlxcel_core::multiply_scalar(inputs_embeds, self.embedding_multiplier);

        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &mut caches[i], mask);
            if let Some(features) = deepstack.get(i) {
                h = mlxcel_core::add(&h, features);
            }
        }
        let h = mlxcel_core::generate::select_row(h, row);

        let h = self.norm.forward(&h);

        // Project to logits, then divide by logits_scaling (applies to both
        // tied and untied heads, matching the reference).
        let logits = if let Some(ref lm_head) = self.lm_head {
            lm_head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        };
        mlxcel_core::divide_scalar(&logits, self.logits_scaling)
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();

        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        let weights = crate::models::load_text_weights(model_dir, None)?;
        let model = Self::from_weights(&weights, &args)?;

        Ok((model, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let (group_size, bits) = args.quant_for("model.embed_tokens")?;

        let embed_tokens = UnifiedEmbedding::from_weights_with_shape(
            weights,
            "model.embed_tokens",
            group_size,
            bits,
            args.vocab_size,
            args.hidden_size,
        )?;

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            layers.push(TransformerBlock::from_weights(weights, args, i)?);
        }

        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        let lm_head = if !args.tie_word_embeddings {
            let (group_size, bits) = args.quant_for("lm_head")?;
            Some(UnifiedLinear::from_weights_with_input_width(
                weights,
                "lm_head",
                group_size,
                bits,
                args.hidden_size,
            )?)
        } else {
            None
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            embedding_multiplier: args.embedding_multiplier,
            logits_scaling: args.logits_scaling,
            eos_token_id: 0,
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
impl LanguageModel for GraniteModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        GraniteModel::forward(self, input_ids, caches, mask)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        match input_embeddings {
            Some(embeds) => self.forward_embeds(embeds, caches, mask),
            None => GraniteModel::forward(self, input_ids, caches, mask),
        }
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
        let row = Some(last_pos);
        Some(match input_embeddings {
            Some(embeds) => self.forward_embeds_rows(embeds, caches, mask, row),
            None => {
                let embeds = self.input_embeddings(input_ids);
                self.forward_embeds_rows(&embeds, caches, mask, row)
            }
        })
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.input_embeddings(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        GraniteModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        vec![self.eos_token_id]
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
}
