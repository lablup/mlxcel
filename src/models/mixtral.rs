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

//! Mixtral MoE model implementation using mlxcel-core
//!
//! Implements the Mixtral architecture with sparse mixture of experts (MoE).
//! Key features:
//! - Sparse MoE with top-k expert selection per token
//! - Standard RoPE positional embeddings
//! - RMSNorm normalization
//! - No shared expert (unlike Llama 4)

use crate::models::rope_utils::{RopeScalingKind, RopeScalingSpec};
use crate::models::switch_layers::{SwitchGLU, build_with_stacked_experts};
use mlxcel_core::batched_decode::{SplitAttention, SplitAttentionShape, forward_split_attention};
use mlxcel_core::cache::BatchedAttentionMetadata;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear, check_head_geometry};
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
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_experts_per_tok: usize,
    pub num_local_experts: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,

    #[serde(default)]
    pub rope_scaling: Option<RopeScalingSpec>,

    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,

    #[serde(default)]
    pub num_key_value_heads: Option<usize>,

    #[serde(default)]
    pub rope_traditional: bool,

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

fn default_max_position_embeddings() -> usize {
    131072
}

impl ModelArgs {
    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn rope_scaling_kind(&self) -> RopeScalingKind {
        RopeScalingKind::resolve(
            self.rope_scaling.as_ref(),
            self.head_dim(),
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

// Sparse MoE Block.
/// Mixtral sparse mixture of experts layer
pub struct SparseMoeBlock {
    pub router: UnifiedLinear,
    pub experts: SwitchGLU,
    pub num_experts_per_tok: usize,
}

impl SparseMoeBlock {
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

        // Get router logits
        let logits = self.router.forward(&x_flat);

        // Top-k selection using argpartition
        let k = self.num_experts_per_tok as i32;
        let n_experts = mlxcel_core::array_shape(&logits)[1];
        let kth = n_experts - k;

        let indices = mlxcel_core::argpartition(&logits, kth, -1);

        // Slice to get top-k: indices[..., kth:]
        let indices_shape = mlxcel_core::array_shape(&indices);
        let topk_indices =
            mlxcel_core::slice(&indices, &[0, kth], &[indices_shape[0], indices_shape[1]]);

        // Get scores for top-k experts and apply softmax (Mixtral uses softmax, not sigmoid)
        let topk_logits = mlxcel_core::take_along_axis(&logits, &topk_indices, -1);
        let scores = mlxcel_core::softmax(&topk_logits, -1);

        // Apply routed experts. Fused single-token decode kernel (#268) on by
        // default; MLXCEL_FUSED_MOE=0 forces the proven SwitchGLU +
        // moe_weighted_sum path (also the automatic fallback when the kernel
        // does not support the config). Mixtral routes through softmax over the
        // top-k logits with no shared expert and no renormalization, so `scores`
        // already carries the full combine weights the kernel needs.
        let result = {
            let fused = if mlxcel_core::array_shape(&x_flat)[0] == 1
                && crate::models::switch_layers::fused_moe_enabled()
            {
                self.experts
                    .forward_fused_kernel(&x_flat, &topk_indices, &scores)
                    .map(|out| mlxcel_core::reshape(&out, &[1, hidden_dim]))
            } else {
                None
            };
            match fused {
                Some(out) => out,
                None => {
                    // Apply experts - returns [n_tokens, k, hidden]
                    let expert_out = self.experts.forward(&x_flat, &topk_indices);
                    crate::models::switch_layers::moe_weighted_sum(
                        &expert_out,
                        &scores,
                        mlxcel_core::array_dtype(&x_flat),
                    )
                }
            }
        };

        // Reshape back to original shape
        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&result, &orig_shape)
        } else {
            result
        }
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
    pub rope: RopeScalingKind,
    pub rope_traditional: bool,
}

impl Attention {
    fn apply_rope(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offset: i32,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let mscale = self.rope.attn_scale();
        let (q_scaled, k_scaled);
        let (q, k): (&MlxArray, &MlxArray) = if mscale != 1.0 {
            q_scaled = mlxcel_core::multiply_scalar(q, mscale);
            k_scaled = mlxcel_core::multiply_scalar(k, mscale);
            (&q_scaled, &k_scaled)
        } else {
            (q, k)
        };
        let scale = self.rope.scale();
        match self.rope.freqs() {
            Some(freqs) => (
                mlxcel_core::fast_rope_with_freqs(
                    q,
                    self.rope_dims,
                    self.rope_traditional,
                    scale,
                    offset,
                    freqs,
                ),
                mlxcel_core::fast_rope_with_freqs(
                    k,
                    self.rope_dims,
                    self.rope_traditional,
                    scale,
                    offset,
                    freqs,
                ),
            ),
            None => (
                mlxcel_core::fast_rope(
                    q,
                    self.rope_dims,
                    self.rope_traditional,
                    self.rope_base,
                    scale,
                    offset,
                ),
                mlxcel_core::fast_rope(
                    k,
                    self.rope_dims,
                    self.rope_traditional,
                    self.rope_base,
                    scale,
                    offset,
                ),
            ),
        }
    }

    fn apply_rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let mscale = self.rope.attn_scale();
        let (q_scaled, k_scaled);
        let (q, k): (&MlxArray, &MlxArray) = if mscale != 1.0 {
            q_scaled = mlxcel_core::multiply_scalar(q, mscale);
            k_scaled = mlxcel_core::multiply_scalar(k, mscale);
            (&q_scaled, &k_scaled)
        } else {
            (q, k)
        };
        let scale = self.rope.scale();
        match self.rope.freqs() {
            Some(freqs) => (
                mlxcel_core::fast_rope_batched_with_freqs(
                    q,
                    self.rope_dims,
                    self.rope_traditional,
                    scale,
                    offsets,
                    freqs,
                ),
                mlxcel_core::fast_rope_batched_with_freqs(
                    k,
                    self.rope_dims,
                    self.rope_traditional,
                    scale,
                    offsets,
                    freqs,
                ),
            ),
            None => (
                mlxcel_core::fast_rope_batched(
                    q,
                    self.rope_dims,
                    self.rope_traditional,
                    self.rope_base,
                    scale,
                    offsets,
                ),
                mlxcel_core::fast_rope_batched(
                    k,
                    self.rope_dims,
                    self.rope_traditional,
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
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        // Transpose to [batch, n_heads, seq_len, head_dim]
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset;

        // Apply RoPE
        let (q, k) = self.apply_rope(&q, &k, offset);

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

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let hidden_size = args.hidden_size;
        let q_width = args.num_attention_heads.saturating_mul(args.head_dim());
        let kv_width = args.num_kv_heads().saturating_mul(args.head_dim());
        let as_i32 = |n: usize| i32::try_from(n).unwrap_or(0);
        check_head_geometry(
            prefix,
            as_i32(args.num_attention_heads),
            as_i32(args.num_kv_heads()),
            as_i32(args.head_dim()),
        )?;
        let load = |leaf: &str, in_features: usize, out_features: usize| {
            UnifiedLinear::from_weights_with_shape(
                weights,
                &format!("{prefix}.{leaf}"),
                group_size,
                bits,
                in_features,
                out_features,
            )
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
            num_kv_heads: args.num_kv_heads() as i32,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope_dims: head_dim,
            rope_base: crate::models::rope_overrides::resolve_base(args.rope_theta),
            rope: args.rope_scaling_kind(),
            rope_traditional: args.rope_traditional,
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

    fn rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.apply_rope_batched(q, k, offsets)
    }
}

// Transformer Block.
pub struct DecoderLayer {
    pub self_attn: Attention,
    pub block_sparse_moe: SparseMoeBlock,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
}

impl DecoderLayer {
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

        // Pre-norm MoE
        let normed = self.post_attention_layernorm.forward(&h);
        let moe_out = self.block_sparse_moe.forward(&normed);
        mlxcel_core::add(&h, &moe_out)
    }

    pub fn forward_batched(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let q = self.self_attn.q_proj.forward(&normed);
        let k = self.self_attn.k_proj.forward(&normed);
        let v = self.self_attn.v_proj.forward(&normed);
        let seq_len = mlxcel_core::array_shape(&q)[1];
        let metadata = BatchedAttentionMetadata::uniform_kv_caches(caches, seq_len, 0)
            .expect("valid Mixtral batched attention metadata");
        let attn = forward_split_attention(&self.self_attn, &q, &k, &v, caches, &metadata, mask);
        let attn_out = self.self_attn.o_proj.forward(&attn);
        let h = mlxcel_core::add(x, &attn_out);
        let normed = self.post_attention_layernorm.forward(&h);
        let moe_out = self.block_sparse_moe.forward(&normed);
        mlxcel_core::add(&h, &moe_out)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);

        let self_attn = Attention::from_weights(weights, args, &format!("{}.self_attn", prefix))?;
        let block_sparse_moe =
            SparseMoeBlock::from_weights(weights, args, &format!("{}.block_sparse_moe", prefix))?;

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
            block_sparse_moe,
            input_layernorm,
            post_attention_layernorm,
        })
    }
}

// Mixtral Model.
pub struct MixtralModel {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<DecoderLayer>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
}

impl MixtralModel {
    /// Forward pass through the entire model
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_states(input_ids, caches, mask);
        self.logits_from_hidden(&h)
    }

    /// Embeddings, every layer and the final norm.
    fn hidden_states(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Embed tokens
        let mut h = self.embed_tokens.forward(input_ids);

        // Pass through transformer layers
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &mut caches[i], mask);
        }

        // Final norm
        self.norm.forward(&h)
    }

    /// LM head (or the tied embedding) over normalized hidden states.
    fn logits_from_hidden(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(ref head) = self.lm_head {
            head.forward(h)
        } else {
            self.embed_tokens.as_linear(h)
        }
    }

    /// Logits `[B, 1, vocab]` for position `last_pos` only: the hidden state
    /// is sliced before the LM head, which acts per position. No embeddings
    /// input, as the trait's `forward_with_embeddings` default ignores them.
    fn last_logits(
        &self,
        input_ids: &MlxArray,
        _input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_states(input_ids, caches, mask);
        let row = mlxcel_core::generate::logits_at_position(&h, last_pos);
        self.logits_from_hidden(&row)
    }

    /// Create KV caches for all layers
    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    pub fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        for layer_idx in 0..self.layers.len() {
            let mut layer_caches: Vec<&mut KVCache> = batch_caches
                .iter_mut()
                .map(|caches| &mut caches[layer_idx])
                .collect();
            h = self.layers[layer_idx].forward_batched(&h, &mut layer_caches, mask);
        }
        let h = self.norm.forward(&h);
        self.logits_from_hidden(&h)
    }

    /// Load model from directory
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
        let model = Self::build_with_experts(&mut weights, &args)?;

        Ok((model, args))
    }

    pub(crate) fn build_with_experts(
        weights: &mut WeightMap,
        args: &ModelArgs,
    ) -> Result<Self, String> {
        // Mixtral checks the actual router width, not num_local_experts.
        build_with_stacked_experts(weights, args.num_hidden_layers, None, |map| {
            Self::from_weights(map, args)
        })
    }

    /// Create model from loaded weights
    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        // Load quantized embedding
        let embed_tokens = UnifiedEmbedding::from_weights_with_shape(
            weights,
            "model.embed_tokens",
            group_size,
            bits,
            args.vocab_size,
            args.hidden_size,
        )?;

        // Load layers
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = DecoderLayer::from_weights(weights, args, i)?;
            layers.push(layer);
        }

        // Load final norm
        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        // Load LM head (optional when tie_word_embeddings is true)
        let lm_head = if !args.tie_word_embeddings {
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
        })
    }
}

// MoE Implementation Details.
impl SparseMoeBlock {
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let router = UnifiedLinear::from_weights_with_input_width(
            weights,
            &format!("{}.gate", prefix),
            args.group_size(),
            args.bits(),
            args.hidden_size,
        )?;

        // Mixtral stores its experts under the w1/w2/w3 convention at
        // `{prefix}.experts.{idx}.{w1,w2,w3}.{weight,scales,biases}`, mapping
        // gate=w1, up=w3, down=w2. The shared per-expert stacker keys off a
        // `.switch_mlp` virtual prefix (identical to the Qwen2-MoE path) to find
        // the `{prefix}.experts.{idx}` layout; the leaf names are passed in so
        // the shared loader stays generic.
        let experts = SwitchGLU::from_weights_with_proj_names(
            weights,
            &format!("{}.switch_mlp", prefix),
            args.group_size(),
            args.bits(),
            // gate=w1, up=w3, down=w2, the rule the OpenXLA restack reads too.
            mlxcel_model_spec::expert_layout::MIXTRAL_EXPERT_LEAVES,
        )?;
        // The label follows the layout the file stores its experts in.
        let stacked = format!("{prefix}.switch_mlp");
        let label = if weights.contains_key(&format!("{stacked}.w1.weight")) {
            stacked
        } else {
            format!("{prefix}.experts.*")
        };
        experts.check_shapes(
            &label,
            mlxcel_model_spec::expert_layout::MIXTRAL_EXPERT_LEAVES,
            args.hidden_size,
            args.intermediate_size,
        )?;
        // A router with more rows than there are experts selects one past the
        // end of the stack, and one with fewer never uses the rest. Compared
        // with the stack, because nothing reads `num_local_experts`.
        let (_, routed) = router.logical_widths();
        if experts.num_experts() != routed {
            return Err(format!(
                "{prefix}.gate.weight: the router scores {routed} experts, but the checkpoint has \
                 {} under {prefix}",
                experts.num_experts()
            ));
        }
        if !(1..=usize::try_from(routed).unwrap_or(0)).contains(&args.num_experts_per_tok) {
            return Err(format!(
                "{prefix}: config.json selects {} experts per token (num_experts_per_tok), but the \
                 router scores {routed}",
                args.num_experts_per_tok
            ));
        }

        Ok(Self {
            router,
            experts,
            num_experts_per_tok: args.num_experts_per_tok,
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
impl LanguageModel for MixtralModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits(input_ids, None, caches, mask, last_pos)
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        _seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits(input_ids, None, caches, mask, last_pos)
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        _input_embeddings: Option<&MlxArray>,
        _seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits(input_ids, None, caches, mask, last_pos)
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        MixtralModel::forward(self, input_ids, caches, mask)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        MixtralModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        // The family stop table lives in the shared spec crate (#4190).
        mlxcel_model_spec::stop_tokens::canonical_stop_ids("mixtral")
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
