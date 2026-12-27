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

//! OLMoE model implementation using mlxcel-core
//!
//! Key features:
//! - Q/K normalization (RMSNorm after projection, before RoPE)
//! - Sparse MoE with SwitchGLU and top-k routing
//! - Full softmax over all experts, then gather the probabilities at the top-k
//! - Optional norm_topk_prob renormalization of the gathered top-k scores
//! - Standard RoPE positional embeddings

use mlxcel_core::batched_decode::{SplitAttention, SplitAttentionShape, forward_split_attention};
use mlxcel_core::cache::BatchedAttentionMetadata;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::row_invariant::linear_whole_block as row_linear;
use mlxcel_core::utils::slice_axis;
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
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,

    #[serde(default)]
    pub norm_topk_prob: bool,

    #[serde(default)]
    pub num_key_value_heads: Option<usize>,

    #[serde(default)]
    pub head_dim: Option<usize>,

    #[serde(default)]
    pub attention_bias: bool,

    #[serde(default)]
    pub mlp_bias: bool,

    #[serde(default)]
    pub rope_traditional: bool,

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
}

fn default_tie_word_embeddings() -> bool {
    true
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
}

// Sparse MoE Block.
/// OLMoE sparse mixture of experts layer
pub struct SparseMoeBlock {
    pub router: UnifiedLinear,
    pub experts: crate::models::switch_layers::SwitchGLU,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
}

/// Compute the top-k expert indices and their router scores from raw router
/// logits, matching ml-explore/mlx-lm OlmoeSparseMoeBlock
/// (https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/olmoe.py).
///
/// Order matters. mlx-lm softmaxes over ALL experts FIRST (precise f32
/// accumulation), then gathers those full-softmax probabilities at the top-k
/// experts, then renormalizes only when `norm_topk_prob` is set. Softmaxing
/// over only the top-k logits instead always sums to 1, i.e. it silently
/// behaves as if `norm_topk_prob` were always true. OLMoE-1B-7B-0125 ships
/// `norm_topk_prob = false`, so its top-k probabilities must sum to < 1 and stay
/// un-normalized; the top-k-only softmax over-weights every MoE block and the
/// error compounds with depth and generation length (issue #318).
///
/// Expert selection is by argpartition on the raw logits. softmax is monotonic,
/// so this yields the same expert set as mlx-lm's
/// `argpartition(-routing_weights)[..., :k]`; the indices are unchanged from the
/// previous implementation and only the scores differ. Returns
/// `(topk_indices, scores)`, both shaped `[n_tokens, k]` and aligned so that
/// `scores[t, j]` is the weight for expert `topk_indices[t, j]`.
fn router_topk_scores(
    logits: &MlxArray,
    k: i32,
    norm_topk_prob: bool,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let n_experts = mlxcel_core::array_shape(logits)[1];
    let kth = n_experts - k;

    // Top-k selection: indices[..., kth:] after argpartition on the logits.
    let indices = mlxcel_core::argpartition(logits, kth, -1);
    let indices_shape = mlxcel_core::array_shape(&indices);
    let topk_indices =
        mlxcel_core::slice(&indices, &[0, kth], &[indices_shape[0], indices_shape[1]]);

    // Full softmax over ALL experts first (precise/f32 accumulation), then gather
    // the probabilities at the selected experts. This is NOT a fresh softmax over
    // only the top-k logits.
    let routing_weights = mlxcel_core::softmax_precise(logits, -1);
    let mut scores = mlxcel_core::take_along_axis(&routing_weights, &topk_indices, -1);

    // Only renormalize when the config requests it (false for OLMoE-1B-7B-0125).
    if norm_topk_prob {
        let sum = mlxcel_core::sum_axis(&scores, -1, true);
        scores = mlxcel_core::divide(&scores, &sum);
    }

    (topk_indices, scores)
}

impl SparseMoeBlock {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // A verify block in the row-invariant scope (#3421) routes and runs
        // the experts one position at a time, so each position takes the
        // fused single-token kernel its decode step takes.
        mlxcel_core::row_invariant::per_position(x, |x| self.forward_tokens(x))
    }

    fn forward_tokens(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden_dim = orig_shape[orig_shape.len() - 1];

        // Flatten to [n_tokens, hidden]
        let x_flat = if orig_shape.len() > 2 {
            let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[n, hidden_dim])
        } else {
            mlxcel_core::copy(x)
        };

        // Router logits and top-k expert routing scores. The scoring matches
        // ml-explore/mlx-lm OlmoeSparseMoeBlock exactly: softmax over all experts
        // first, then gather the full-softmax probabilities at the top-k, then
        // renormalize only when norm_topk_prob is set. See router_topk_scores for
        // why this differs from a top-k-only softmax when norm_topk_prob is false
        // (issue #318). Both the fused-kernel path and the SwitchGLU +
        // moe_weighted_sum fallback below consume the same indices and scores.
        let logits = row_linear(&self.router, &x_flat);
        let k = self.num_experts_per_tok as i32;
        let (topk_indices, scores) = router_topk_scores(&logits, k, self.norm_topk_prob);

        // Apply experts and weighted-sum. Fused single-token decode kernel
        // on by default; MLXCEL_FUSED_MOE=0 forces the proven SwitchGLU +
        // moe_weighted_sum path (also the automatic fallback when the kernel
        // does not support the config).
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

// Attention with Q/K Normalization.
pub struct Attention {
    pub q_proj: UnifiedLinear,
    pub k_proj: UnifiedLinear,
    pub v_proj: UnifiedLinear,
    pub o_proj: UnifiedLinear,
    pub q_norm: RMSNorm, // Q normalization
    pub k_norm: RMSNorm, // K normalization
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

        // Project Q, K, V (row-invariant inside the model's scope, #3421)
        let q = row_linear(&self.q_proj, x);
        let k = row_linear(&self.k_proj, x);
        let v = row_linear(&self.v_proj, x);

        // Apply Q/K normalization on the full projection BEFORE the head reshape.
        // OLMoE normalizes over the whole num_heads*head_dim projection (the norm
        // weight is hidden-sized), matching the upstream order; normalizing after
        // the reshape would size-mismatch the weight against head_dim.
        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);

        // Reshape to [batch, seq_len, n_heads, head_dim]
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        // Transpose to [batch, n_heads, seq_len, head_dim]
        let mut q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let mut k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset;

        // Apply RoPE AFTER normalization
        q = mlxcel_core::fast_rope(
            &q,
            self.rope_dims,
            self.rope_traditional,
            self.rope_base,
            1.0, // scale
            offset,
        );
        k = mlxcel_core::fast_rope(
            &k,
            self.rope_dims,
            self.rope_traditional,
            self.rope_base,
            1.0, // scale
            offset,
        );

        // A verify block in the row-invariant scope (#3421) appends and
        // attends one row at a time, as the decode steps it stands for do.
        if b == 1 && l > 1 && mask.is_none() && mlxcel_core::row_invariant::in_verify_block() {
            let rows: Vec<UniquePtr<MlxArray>> = (0..l)
                .map(|r| {
                    let (cache_k, cache_v) = cache
                        .update_and_fetch(slice_axis(&k, 2, r, r + 1), slice_axis(&v, 2, r, r + 1));
                    // SAFETY: a null mask pointer is the maskless call a decode
                    // step makes; the operands are live borrows.
                    unsafe {
                        mlxcel_core::layers::attention_from_ptr(
                            &slice_axis(&q, 2, r, r + 1),
                            &cache_k,
                            &cache_v,
                            self.scale,
                            std::ptr::null(),
                            0.0,
                            0,
                        )
                    }
                })
                .collect();
            let refs: Vec<&MlxArray> = rows.iter().map(|row| &**row).collect();
            let attn_out = mlxcel_core::concatenate_many(&refs, 2);
            let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
            let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);
            return row_linear(&self.o_proj, &attn_out);
        }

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
        row_linear(&self.o_proj, &attn_out)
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

        // Load Q/K normalization weights
        let q_norm_weight = get_weight_copy(weights, &format!("{}.q_norm.weight", prefix))?;
        let k_norm_weight = get_weight_copy(weights, &format!("{}.k_norm.weight", prefix))?;

        let head_dim = args.head_dim() as i32;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm: RMSNorm::new(q_norm_weight, args.rms_norm_eps),
            k_norm: RMSNorm::new(k_norm_weight, args.rms_norm_eps),
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_kv_heads() as i32,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope_dims: head_dim,
            rope_base: args.rope_theta,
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

// Transformer Block.
pub struct DecoderLayer {
    pub self_attn: Attention,
    pub mlp: SparseMoeBlock,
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
        let moe_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &moe_out)
    }

    pub fn forward_batched(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let q = self
            .self_attn
            .q_norm
            .forward(&self.self_attn.q_proj.forward(&normed));
        let k = self
            .self_attn
            .k_norm
            .forward(&self.self_attn.k_proj.forward(&normed));
        let v = self.self_attn.v_proj.forward(&normed);
        let seq_len = mlxcel_core::array_shape(&q)[1];
        let metadata = BatchedAttentionMetadata::uniform_kv_caches(caches, seq_len, 0)
            .expect("valid OLMoE batched attention metadata");
        let attn = forward_split_attention(&self.self_attn, &q, &k, &v, caches, &metadata, mask);
        let attn_out = self.self_attn.o_proj.forward(&attn);
        let h = mlxcel_core::add(x, &attn_out);
        let normed = self.post_attention_layernorm.forward(&h);
        let moe_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &moe_out)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);

        let self_attn = Attention::from_weights(weights, args, &format!("{}.self_attn", prefix))?;
        let mlp = SparseMoeBlock::from_weights(weights, args, &format!("{}.mlp", prefix))?;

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
        })
    }
}

// OLMoE Model.
pub struct OlmoeModel {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<DecoderLayer>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    pub tie_word_embeddings: bool,
}

impl OlmoeModel {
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
        // Row-invariant products for this forward when
        // `MLXCEL_MLA_ROW_INVARIANT` is on (#3421): a verify block of the
        // token-only round then equals the decode steps it stands for.
        let _row_invariant = crate::models::mla_batched::row_invariant_scope(
            &mlxcel_core::array_shape(input_ids),
            mask.is_some(),
        );

        // Embed tokens
        let mut h = self.embed_tokens.forward(input_ids);

        // Pass through transformer layers
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &mut caches[i], mask);
            // Recorded only under the block-versus-chain diagnostic (#3418).
            crate::models::speculative_exactness_diag::capture(i, "olmoe", "layer output", &h);
        }

        let h = mlxcel_core::generate::select_row(h, row);

        // Final norm
        let h = self.norm.forward(&h);

        // LM head
        if let Some(ref lm_head) = self.lm_head {
            row_linear(lm_head, &h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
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
        if let Some(ref lm_head) = self.lm_head {
            lm_head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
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
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        // Load weights
        let weights = crate::models::load_text_weights(model_dir, None)?;

        let model = build_from_checkpoint(weights, &args)?;

        Ok((model, args))
    }

    /// Adapter checkpoints use the common SwitchGLU layout and count checks.
    pub(crate) fn build_with_experts(
        weights: &mut WeightMap,
        args: &ModelArgs,
    ) -> Result<Self, String> {
        super::switch_layers::build_with_stacked_experts(
            weights,
            args.num_hidden_layers,
            Some(args.num_experts),
            |map| Self::from_weights(map, args),
        )
    }

    /// Create model from loaded weights
    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        // Load quantized embedding
        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        // Load layers
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = DecoderLayer::from_weights(weights, args, i)?;
            layers.push(layer);
        }

        // Load final norm
        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        // Load LM head (or use tied embeddings)
        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            tie_word_embeddings: args.tie_word_embeddings,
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
        let router = UnifiedLinear::from_weights(
            weights,
            &format!("{}.gate", prefix),
            args.group_size(),
            args.bits(),
        )?;

        let bank = format!("{prefix}.switch_mlp");
        let experts = crate::models::switch_layers::SwitchGLU::from_weights(
            weights,
            &bank,
            args.group_size(),
            args.bits(),
        )?;
        experts.check_expert_count(&bank, args.num_experts)?;

        Ok(Self {
            router,
            experts,
            num_experts_per_tok: args.num_experts_per_tok,
            norm_topk_prob: args.norm_topk_prob,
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

/// Sanitize weights by joining separate expert weights into stacked format.
///
/// Returns `Err` naming the key, the expert index and both shapes when one
/// expert's plane differs in shape or dtype from expert 0's (issue #3320).
fn build_from_checkpoint(weights: WeightMap, args: &ModelArgs) -> Result<OlmoeModel, String> {
    // Check if weights have separate expert format (e.g., mlp.experts.0.up_proj.weight)
    let check_key = "model.layers.0.mlp.experts.0.up_proj.weight";
    if !weights.contains_key(check_key) {
        return OlmoeModel::from_weights(&weights, args);
    }

    // Drop the map before trimming, including when the builder rejects a
    // later tensor after all expert planes were evaluated.
    let mut materialized = false;
    let result = stack_planes(weights, args, &mut materialized)
        .and_then(|map| OlmoeModel::from_weights(&map, args));
    if materialized {
        return crate::models::switch_layers::finish_stack_cache(result, None);
    }
    result
}

fn stack_planes(
    mut weights: WeightMap,
    args: &ModelArgs,
    materialized: &mut bool,
) -> Result<WeightMap, String> {
    for l in 0..args.num_hidden_layers {
        let prefix = format!("model.layers.{}", l);
        for proj_name in &["up_proj", "down_proj", "gate_proj"] {
            for weight_name in &["weight", "scales", "biases"] {
                let first_key = format!("{}.mlp.experts.0.{}.{}", prefix, proj_name, weight_name);
                if weights.contains_key(&first_key) {
                    let expert_key = |e: usize| {
                        format!("{}.mlp.experts.{}.{}.{}", prefix, e, proj_name, weight_name)
                    };
                    let mut expert_arrays = Vec::new();
                    for e in 0..args.num_experts {
                        // A gap must not renumber the router's later experts.
                        let key = expert_key(e);
                        let w = weights
                            .remove(&key)
                            .ok_or_else(|| format!("{key} is missing"))?;
                        expert_arrays.push((e, w));
                    }
                    if !expert_arrays.is_empty() {
                        let parts: Vec<(usize, &MlxArray)> = expert_arrays
                            .iter()
                            .map(|(e, a)| {
                                (*e, a.as_ref().expect("weight map holds no null handles"))
                            })
                            .collect();
                        // `stack` aborts on a shape mismatch, so refuse one
                        // before it runs (issue #3320).
                        crate::models::switch_layers::refuse_mismatched_expert_parts(
                            &parts, expert_key,
                        )?;
                        let expert_ptrs: Vec<*const MlxArray> =
                            parts.iter().map(|(_, a)| *a as *const MlxArray).collect();
                        let stacked = mlxcel_core::stack(&expert_ptrs, 0);
                        drop(expert_arrays);
                        let target_key =
                            format!("{}.mlp.switch_mlp.{}.{}", prefix, proj_name, weight_name);
                        crate::models::switch_layers::materialize_stacked_plane(
                            &target_key,
                            &stacked,
                            materialized,
                        )?;
                        weights.insert(target_key, stacked);
                    }
                }
            }
        }
    }
    Ok(weights)
}

// LanguageModel trait implementation.
impl LanguageModel for OlmoeModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        OlmoeModel::forward(self, input_ids, caches, mask)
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
        OlmoeModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        // The family stop table lives in the shared spec crate (#4190).
        mlxcel_model_spec::stop_tokens::canonical_stop_ids("olmoe")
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
#[path = "olmoe_tests.rs"]
mod tests;
