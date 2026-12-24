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

//! GLM4 MoE Lite model implementation using mlxcel-core
//!
//! GLM4 MoE Lite architecture features:
//! - MLA (Multi-head Latent Attention) with LoRA-style KV compression
//! - Split head dimensions: qk_nope_head_dim, qk_rope_head_dim, v_head_dim
//! - Compressed Q projection: q_a_proj -> q_a_layernorm -> q_b_proj
//! - Compressed KV projection with embed_q and unembed_out per-head linear layers
//! - Sparse MoE with grouped expert selection
//! - Sigmoid routing with e_score_correction_bias

use crate::models::model_owned::{KvCacheLayerModes, ModelOwnedSequenceState};
use crate::models::switch_layers::validate_expert_quantization_params;
use mlxcel_core::cache::{KVCacheMode, SequenceId};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{
    KVCache, MlaPlaneDims, MultiLinear, RMSNorm, UnifiedEmbedding, UnifiedLinear,
};
use mlxcel_core::utils::slice_axis;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use mlxcel_model_spec::mla::LATENT_NORM_EPS;
use serde::Deserialize;
use std::path::Path;

#[path = "glm4_moe_lite_sanitize.rs"]
mod glm4_moe_lite_sanitize;

/// MTP target hooks (verify forward, model-owned speculative cache slot,
/// exactness probe), split out the same way the sanitizer is (issue #1326).
#[path = "glm4_moe_lite_mtp_hooks.rs"]
mod glm4_moe_lite_mtp_hooks;

pub use glm4_moe_lite_sanitize::{kv_b_proj_geometry, sanitize_weights};

// Configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,

    // MLA dimensions
    pub kv_lora_rank: usize,
    pub q_lora_rank: Option<usize>,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub v_head_dim: usize,

    // MoE parameters
    #[serde(default)]
    pub n_routed_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub n_group: usize,
    #[serde(default)]
    pub topk_group: usize,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f32,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_moe_freq")]
    pub moe_layer_freq: usize,
    #[serde(default)]
    pub n_shared_experts: Option<usize>,

    #[serde(default)]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub partial_rotary_factor: f32,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub group_size: Option<i32>,
    #[serde(default)]
    pub bits: Option<i32>,

    /// Number of next-token-prediction (MTP) layers the raw checkpoint
    /// stores beyond `num_hidden_layers` (`model.layers.{num_hidden_layers}.*`
    /// on GLM-4.7-Flash, which declares 1). The target loader never reads
    /// them: the decoder is still built from `0..num_hidden_layers`, and the
    /// nextn tensors are extracted into a standalone `glm4_moe_lite_mtp`
    /// drafter by `mlxcel split-mtp` (issue #1326). The field is carried so
    /// the drafter config (a copy of this one) can derive its default block
    /// size from it.
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

fn default_routed_scaling() -> f32 {
    1.0
}

fn default_moe_freq() -> usize {
    1
}

impl ModelArgs {
    /// Get Q head dimension (qk_nope + qk_rope)
    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Check if a layer should use MoE (vs dense MLP)
    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.n_routed_experts.is_some()
            && layer_idx >= self.first_k_dense_replace
            && layer_idx.is_multiple_of(self.moe_layer_freq)
    }

    pub fn group_size(&self) -> i32 {
        self.group_size.unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.bits.unwrap_or(4)
    }
}

// MLA Attention (Multi-head Latent Attention).
pub struct MlaAttention {
    // Q projection (LoRA compressed or direct)
    pub q_a_proj: Option<UnifiedLinear>,
    pub q_a_layernorm: Option<RMSNorm>,
    pub q_b_proj: Option<UnifiedLinear>,
    pub q_proj: Option<UnifiedLinear>,

    // KV projection (LoRA compressed)
    pub kv_a_proj_with_mqa: UnifiedLinear,
    pub kv_a_layernorm: RMSNorm,

    // MLA: embed_q and unembed_out replace kv_b_proj
    pub embed_q: MultiLinear,
    pub unembed_out: MultiLinear,

    pub o_proj: UnifiedLinear,

    pub num_heads: i32,
    pub qk_nope_head_dim: i32,
    pub qk_rope_head_dim: i32,
    pub v_head_dim: i32,
    pub kv_lora_rank: i32,
    pub q_head_dim: i32,
    pub scale: f32,
    pub rope_base: f32,
    /// Whether this layer stores an `int8` cache's latent through the
    /// quantizing view (`mla_batched::store_latent_step`'s opt-in): set from
    /// `mla::stores_quantized_latent_pair`, so it is on only while the family
    /// is in `mla::QUANTIZED_LATENT_FAMILIES` or an explicit
    /// `--mla-latent-quant int8` / `int4` is in force (issue #3179).
    /// GLM-4.7-Flash is not listed: its
    /// teacher-forced trace showed decided-position disagreements against the
    /// fp16 latent (#3161), so an `int8` request resolves to fp16 and this
    /// stays off. Tests turn it on to exercise the ported path.
    pub(crate) quantized_latent: bool,
}

impl MlaAttention {
    /// MLA self-attention over `x` `[B, L, hidden]`.
    ///
    /// `mask == None` is causal for a multi-token step (MLX's causal mode over
    /// the live window) and unmasked for a single query; `Some` is an additive
    /// mask broadcastable to `[B, H, L, S]`, applied as given.
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_gate(x, cache, mask, None)
    }

    /// [`Self::forward`] with the absorbed/materializing choice pinnable.
    ///
    /// Production always passes `None` and the cost model decides. The
    /// per-model parity test passes `Some` so one warm cache can be run through
    /// both branches and compared, which is the only way to exercise the
    /// materializing side at a query width the model itself selects absorbed.
    fn forward_with_gate(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
        forced_absorbed: Option<bool>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        // Q projection
        let q = if let (Some(q_a), Some(q_a_ln), Some(q_b)) =
            (&self.q_a_proj, &self.q_a_layernorm, &self.q_b_proj)
        {
            let q_a_out = q_a.forward(x);
            let q_a_normed = q_a_ln.forward(&q_a_out);
            q_b.forward(&q_a_normed)
        } else if let Some(q_proj) = &self.q_proj {
            q_proj.forward(x)
        } else {
            return mlxcel_core::zeros(
                &[b, l, self.num_heads * self.q_head_dim],
                mlxcel_core::dtype::FLOAT16,
            );
        };

        // Reshape Q: [B, L, heads * q_head_dim] -> [B, heads, L, q_head_dim]
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.q_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);

        // Split Q into nope and rope parts
        let q_nope = slice_axis(&q, -1, 0, self.qk_nope_head_dim);
        let q_pe = slice_axis(&q, -1, self.qk_nope_head_dim, -1);

        // KV projection with MQA rope
        let compressed_kv = self.kv_a_proj_with_mqa.forward(x);

        // Split into kv_latent and k_pe
        let kv_latent = slice_axis(&compressed_kv, -1, 0, self.kv_lora_rank);
        let k_pe = slice_axis(&compressed_kv, -1, self.kv_lora_rank, -1);

        // Normalize KV latent
        let kv_latent = self.kv_a_layernorm.forward(&kv_latent);

        // Reshape k_pe: [B, L, rope_dim] -> [B, 1, L, rope_dim]
        let k_pe = mlxcel_core::reshape(&k_pe, &[b, l, 1, self.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);

        // Apply RoPE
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

        // Expand kv_latent: [B, L, kv_lora_rank] -> [B, 1, L, kv_lora_rank]
        let kv_latent = mlxcel_core::expand_dims(&kv_latent, 1);

        // Cache stores (kv_latent, k_pe) for memory efficiency. An `int8`
        // cache stores the latent as the affine group-64 triple and hands back
        // a quantized window; the fresh chunk is quantized before this step
        // reads it, so a prefill reads what later decode steps read (#3161).
        let window = crate::models::mla_batched::store_latent_step(
            cache,
            self.geometry(),
            kv_latent,
            k_pe,
            "glm4_moe_lite",
            self.quantized_latent,
        );

        // Cost-model gate (issue #2408): one query is always absorbed, and a
        // multi-token step behind a long enough cache can be cheaper absorbed
        // than up-projecting the whole window. A cold prefill stays on the
        // materializing side. Computed once so nothing below gates on `l`.
        let absorbed = forced_absorbed.unwrap_or_else(|| {
            mlxcel_core::mla::use_absorbed_mla(
                l as usize,
                cache.seq_len() as usize,
                self.kv_lora_rank as usize,
                self.qk_nope_head_dim as usize,
                self.v_head_dim as usize,
            )
        });

        // A quantized window's one absorbed query goes to
        // `quantized_absorbed_attention` (the fused kernel's quantized variant
        // where it applies, #3156, the #3155 composed decode otherwise), which
        // records its own path. Every other step over a quantized window
        // dequantizes it once and runs the fp16 code below.
        let (kv_latent, k_pe) = match window {
            mlxcel_core::mla::LatentWindow::Quantized {
                ckv_q,
                scales,
                biases,
                kpe,
                bits,
                group_size,
            } if absorbed && l == 1 => {
                let q_projected = self.embed_q.forward(&q_nope);
                let output = mlxcel_core::mla::quantized_absorbed_attention(
                    &q_projected,
                    &q_pe,
                    &ckv_q,
                    &scales,
                    &biases,
                    &kpe,
                    bits,
                    group_size,
                    self.scale,
                    mask,
                );
                return self.project_attention_output(&self.unembed_out.forward(&output), b, l);
            }
            // A multi-token step reads the window dequantized, in the
            // queries' dtype so a bf16 model stays bf16 (#3161).
            window => {
                crate::models::mla_batched::dense_latent_in(window, mlxcel_core::array_dtype(&q_pe))
            }
        };
        mlxcel_core::mla::stats::record(if absorbed {
            if l == 1 {
                mlxcel_core::mla::MlaDecodePath::AbsorbedComposed
            } else {
                mlxcel_core::mla::MlaDecodePath::AbsorbedPrefill
            }
        } else {
            mlxcel_core::mla::MlaDecodePath::Decompressed
        });

        // MLA attention: absorbed or materializing, chosen by the cost model
        // above rather than by the query count alone.
        let output = if l > 1 {
            // Multi-token step (issue #3099): fold the rope half into the SDPA
            // head dim, `[q_nope | q_pe] . [k | k_pe]`, instead of building the
            // dense `[B, H, L, S]` rope-score tensor and handing it to SDPA as
            // an additive mask (the #3071 change DeepSeek V3 took). A maskless
            // step is causal over the live window `update_and_fetch` returned,
            // through MLX's bottom-right aligned causal mode; a caller mask
            // (the MTP drafter's catch-up) is applied as given.
            debug_assert_eq!(
                mlxcel_core::array_shape(&kv_latent)[2],
                cache.seq_len(),
                "causal mode needs the live window to end at this step"
            );
            let folded_mask = match mask {
                Some(m) => mlxcel_core::mla::FoldedMask::Array(m),
                None => mlxcel_core::mla::FoldedMask::Causal,
            };
            if absorbed {
                // Absorbed: Q in latent space, the latent is K and V.
                let q_projected = self.embed_q.forward(&q_nope);
                let output = mlxcel_core::mla::rope_folded_attention(
                    &q_projected,
                    &q_pe,
                    &kv_latent,
                    &k_pe,
                    &kv_latent,
                    self.scale,
                    folded_mask,
                );
                self.unembed_out.forward(&output)
            } else {
                // Materialize: project kv_latent to per-head K and V.
                let k = self.embed_q.forward_no_transpose(&kv_latent);
                let v = self.unembed_out.forward(&kv_latent);
                mlxcel_core::mla::rope_folded_attention(
                    &q_nope,
                    &q_pe,
                    &k,
                    &k_pe,
                    &v,
                    self.scale,
                    folded_mask,
                )
            }
        } else {
            // Single-token decode keeps the rope term as an additive mask: its
            // score row is one `[B, H, 1, S]` slice.
            // pe_scores = (q_pe * scale) @ k_pe.T
            let scale_scalar =
                mlxcel_core::full_f32(&[1], self.scale, mlxcel_core::array_dtype(&q_pe));
            let q_pe_scaled = mlxcel_core::multiply(&q_pe, &scale_scalar);
            let k_pe_t = mlxcel_core::transpose_axes(&k_pe, &[0, 1, 3, 2]);
            let pe_scores = mlxcel_core::matmul(&q_pe_scaled, &k_pe_t);
            let pe_scores = match mask {
                Some(m) => mlxcel_core::add(&pe_scores, m),
                None => pe_scores,
            };
            let pe_mask_ptr = &*pe_scores as *const MlxArray;
            if absorbed {
                // Absorbed: project Q into latent space, use kv_latent as K=V
                let q_projected = self.embed_q.forward(&q_nope);
                // SAFETY: `pe_scores` outlives this call.
                let output = unsafe {
                    mlxcel_core::layers::attention_from_ptr(
                        &q_projected,
                        &kv_latent,
                        &kv_latent,
                        self.scale,
                        pe_mask_ptr,
                        0.0,
                        0,
                    )
                };
                // Project output from latent space to v_head_dim
                self.unembed_out.forward(&output)
            } else {
                // Materialize: project kv_latent to K and V
                let k = self.embed_q.forward_no_transpose(&kv_latent);
                let v = self.unembed_out.forward(&kv_latent);
                // SAFETY: `pe_scores` outlives this call.
                unsafe {
                    mlxcel_core::layers::attention_from_ptr(
                        &q_nope,
                        &k,
                        &v,
                        self.scale,
                        pe_mask_ptr,
                        0.0,
                        0,
                    )
                }
            }
        };

        self.project_attention_output(&output, b, l)
    }

    /// `[B, H, L, v_head_dim]` attention output to `[B, L, hidden]`.
    fn project_attention_output(&self, output: &MlxArray, b: i32, l: i32) -> UniquePtr<MlxArray> {
        let output = mlxcel_core::transpose_axes(output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, l, self.num_heads * self.v_head_dim]);
        self.o_proj.forward(&output)
    }

    /// The layer's MLA shape, for the latent cache view.
    pub(crate) fn geometry(&self) -> mlxcel_core::mla::MlaGeometry {
        crate::models::mla_batched::mla_geometry(
            self.num_heads,
            self.kv_lora_rank,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
        )
    }

    pub fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let batch = shape[0];
        assert_eq!(shape[1], 1, "GLM4 MLA batched decode requires one token");
        assert_eq!(
            batch as usize,
            caches.len(),
            "GLM4 MLA cache batch mismatch"
        );
        let q = if let (Some(q_a), Some(q_a_ln), Some(q_b)) =
            (&self.q_a_proj, &self.q_a_layernorm, &self.q_b_proj)
        {
            let q_a = q_a.forward(x);
            q_b.forward(&q_a_ln.forward(&q_a))
        } else {
            self.q_proj
                .as_ref()
                .expect("GLM4 MLA has a query projection")
                .forward(x)
        };
        let q = mlxcel_core::reshape(&q, &[batch, 1, self.num_heads, self.q_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let q_nope = slice_axis(&q, -1, 0, self.qk_nope_head_dim);
        let q_pe = slice_axis(&q, -1, self.qk_nope_head_dim, -1);
        let compressed = self.kv_a_proj_with_mqa.forward(x);
        let latent = slice_axis(&compressed, -1, 0, self.kv_lora_rank);
        let k_pe = slice_axis(&compressed, -1, self.kv_lora_rank, -1);
        let latent = self.kv_a_layernorm.forward(&latent);
        let latent = mlxcel_core::expand_dims(&latent, 1);
        let k_pe = mlxcel_core::reshape(&k_pe, &[batch, 1, 1, self.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);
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
        let q_latent = self.embed_q.forward(&q_nope);
        let output = crate::models::mla_batched::mla_latent_decode_rows(
            "glm4_moe_lite",
            self.quantized_latent,
            self.geometry(),
            &q_latent,
            &q_pe,
            &latent,
            &k_pe,
            caches,
            self.scale,
            None,
        );
        let output = self.unembed_out.forward(&output);
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[batch, 1, self.num_heads * self.v_head_dim]);
        self.o_proj.forward(&output)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        // Q projection
        let (q_a_proj, q_a_layernorm, q_b_proj, q_proj) = if args.q_lora_rank.is_some() {
            let q_a = UnifiedLinear::from_weights(
                weights,
                &format!("{}.q_a_proj", prefix),
                group_size,
                bits,
            )?;
            let q_a_ln_weight =
                get_weight_copy(weights, &format!("{}.q_a_layernorm.weight", prefix))?;
            let q_a_ln = RMSNorm::new(q_a_ln_weight, LATENT_NORM_EPS);
            let q_b = UnifiedLinear::from_weights(
                weights,
                &format!("{}.q_b_proj", prefix),
                group_size,
                bits,
            )?;
            (Some(q_a), Some(q_a_ln), Some(q_b), None)
        } else {
            let q = UnifiedLinear::from_weights(
                weights,
                &format!("{}.q_proj", prefix),
                group_size,
                bits,
            )?;
            (None, None, None, Some(q))
        };

        // KV projection
        let kv_a_proj_with_mqa = UnifiedLinear::from_weights(
            weights,
            &format!("{}.kv_a_proj_with_mqa", prefix),
            group_size,
            bits,
        )?;
        let kv_a_ln_weight =
            get_weight_copy(weights, &format!("{}.kv_a_layernorm.weight", prefix))?;
        let kv_a_layernorm = RMSNorm::new(kv_a_ln_weight, LATENT_NORM_EPS);

        // MLA per-head projections (embed_q and unembed_out)
        let (embed_q, unembed_out) = MultiLinear::load_mla_pair(
            weights,
            prefix,
            group_size,
            bits,
            MlaPlaneDims {
                heads: args.num_attention_heads,
                kv_lora_rank: args.kv_lora_rank,
                qk_nope: args.qk_nope_head_dim,
                v_head: args.v_head_dim,
            },
        )?;

        // Output projection
        let o_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.o_proj", prefix), group_size, bits)?;

        let q_head_dim = args.q_head_dim() as i32;
        let scale = 1.0 / (q_head_dim as f32).sqrt();

        Ok(Self {
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            q_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            embed_q,
            unembed_out,
            o_proj,
            num_heads: args.num_attention_heads as i32,
            qk_nope_head_dim: args.qk_nope_head_dim as i32,
            qk_rope_head_dim: args.qk_rope_head_dim as i32,
            v_head_dim: args.v_head_dim as i32,
            kv_lora_rank: args.kv_lora_rank as i32,
            q_head_dim,
            scale,
            rope_base: args.rope_theta,
            quantized_latent: mlxcel_core::mla::stores_quantized_latent_pair(&args.model_type),
        })
    }
}

// MLP.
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
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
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

// SwitchLinear for MoE experts.
/// Stacked linear layers for MoE experts (Variant B: no num_experts field).
/// Supports both quantized (gather_qmm) and non-quantized (gather_mm) forward paths.
pub enum SwitchLinear {
    Quantized {
        weight: UniquePtr<MlxArray>,
        scales: UniquePtr<MlxArray>,
        biases: UniquePtr<MlxArray>,
        group_size: i32,
        bits: i32,
    },
    Regular {
        weight: UniquePtr<MlxArray>,
    },
}

impl SwitchLinear {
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
            } => {
                // SAFETY: weight/scales/biases are valid UniquePtr-owned MlxArray values.
                unsafe {
                    mlxcel_core::gather_qmm(
                        x,
                        weight,
                        scales,
                        biases
                            .as_ref()
                            .map(|b| b as *const _)
                            .unwrap_or(std::ptr::null()),
                        std::ptr::null(),
                        indices as *const _,
                        true,
                        *group_size,
                        *bits,
                        sorted_indices,
                        "affine",
                        std::ptr::null(),
                    )
                }
            }
            Self::Regular { weight } => {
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

    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let weight = get_weight_copy(weights, &format!("{}.weight", prefix))?;
        let scales_key = format!("{}.scales", prefix);
        if weights.contains_key(&scales_key) {
            // Bound the declared pair here, where it is stored: this type never
            // reaches `reconcile_quantization_layout` and hands the stored pair
            // to `gather_qmm` (issue #958). The pipeline stage executor builds
            // these planes without going through `Glm4MoeLiteModel::from_weights`.
            validate_expert_quantization_params(prefix, group_size, bits)?;
            let scales = mlxcel_core::copy(weights.get(&scales_key).unwrap());
            let biases = get_weight_copy(weights, &format!("{}.biases", prefix))?;
            // gather_qmm throws on a non-uint32 packed plane (issue #4119).
            crate::models::switch_layers::check_expert_plane_dtypes(
                prefix, &weight, &scales, true,
            )?;
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            })
        } else {
            crate::models::switch_layers::refuse_cpu_half_expert_plane(prefix, &weight)?;
            Ok(Self::Regular { weight })
        }
    }
}

// SwitchGLU for MoE.
pub struct SwitchGLU {
    pub gate_proj: SwitchLinear,
    pub up_proj: SwitchLinear,
    pub down_proj: SwitchLinear,
}

impl SwitchGLU {
    pub fn forward(&self, x: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
        let indices_shape = mlxcel_core::array_shape(indices);
        let n_tokens = indices_shape[0];
        let top_k = indices_shape[1];
        let total = n_tokens * top_k;
        let do_sort = total >= 64;

        let x_expanded = mlxcel_core::expand_dims(x, -2);
        let x_expanded = mlxcel_core::expand_dims(&x_expanded, -3);

        if do_sort {
            let (sorted_x, sorted_idx, inv_order) = self.gather_sort(&x_expanded, indices);
            let gate = self.gate_proj.forward(&sorted_x, &sorted_idx, true);
            let up = self.up_proj.forward(&sorted_x, &sorted_idx, true);
            let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
            let output = self.down_proj.forward(&activated, &sorted_idx, true);
            self.scatter_unsort(&output, &inv_order, &indices_shape)
        } else {
            let gate = self.gate_proj.forward(&x_expanded, indices, false);
            let up = self.up_proj.forward(&x_expanded, indices, false);
            let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
            let output = self.down_proj.forward(&activated, indices, false);
            mlxcel_core::squeeze_axis(&output, -2)
        }
    }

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

        let flat_indices = mlxcel_core::reshape(indices, &[-1]);
        let order = mlxcel_core::argsort(&flat_indices, -1);
        let inv_order = mlxcel_core::argsort(&order, -1);

        let x_shape = mlxcel_core::array_shape(x);
        let x_flat = mlxcel_core::reshape(x, &[x_shape[0], 1, x_shape[3]]);

        let top_k_arr = mlxcel_core::from_slice_i32(&[top_k], &[1]);
        let token_indices = mlxcel_core::divide(&order, &top_k_arr);
        let token_indices = mlxcel_core::astype(&token_indices, mlxcel_core::dtype::INT32);

        let sorted_x = mlxcel_core::take(&x_flat, &token_indices, 0);
        let sorted_indices = mlxcel_core::take(&flat_indices, &order, 0);

        (sorted_x, sorted_indices, inv_order)
    }

    fn scatter_unsort(
        &self,
        x: &MlxArray,
        inv_order: &MlxArray,
        orig_shape: &[i32],
    ) -> UniquePtr<MlxArray> {
        let unsorted = mlxcel_core::take(x, inv_order, 0);
        let x_shape = mlxcel_core::array_shape(&unsorted);
        let n_tokens = orig_shape[0];
        let top_k = orig_shape[1];
        let reshaped = mlxcel_core::reshape(&unsorted, &[n_tokens, top_k, x_shape[1], x_shape[2]]);
        mlxcel_core::squeeze_axis(&reshaped, 2)
    }

    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        Ok(Self {
            gate_proj: SwitchLinear::from_weights(
                weights,
                &format!("{}.gate_proj", prefix),
                group_size,
                bits,
            )?,
            up_proj: SwitchLinear::from_weights(
                weights,
                &format!("{}.up_proj", prefix),
                group_size,
                bits,
            )?,
            down_proj: SwitchLinear::from_weights(
                weights,
                &format!("{}.down_proj", prefix),
                group_size,
                bits,
            )?,
        })
    }
}

// MoE Layer.
pub struct MoELayer {
    pub gate_weight: UniquePtr<MlxArray>,
    pub e_score_correction_bias: UniquePtr<MlxArray>,
    pub switch_mlp: SwitchGLU,
    pub shared_experts: Option<MLP>,
    pub num_experts_per_tok: i32,
    pub n_group: i32,
    pub topk_group: i32,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
}

impl MoELayer {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden_dim = orig_shape[orig_shape.len() - 1];

        let x_flat = if orig_shape.len() > 2 {
            let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[n, hidden_dim])
        } else {
            mlxcel_core::copy(x)
        };

        // Router: x @ gate_weight.T
        let gate_transposed = mlxcel_core::transpose_axes(&self.gate_weight, &[1, 0]);
        let logits = mlxcel_core::matmul(&x_flat, &gate_transposed);

        // Sigmoid scoring
        let scores = mlxcel_core::sigmoid(&logits);
        let orig_scores = mlxcel_core::copy(&scores);
        let scores = mlxcel_core::add(&scores, &self.e_score_correction_bias);

        // Group-based expert masking (zero out non-selected groups)
        let scores = if self.n_group > 1 {
            super::switch_layers::group_mask_scores(&scores, self.n_group, self.topk_group)
        } else {
            scores
        };

        // Top-k selection
        let k = self.num_experts_per_tok;
        let neg_scores = mlxcel_core::negative(&scores);
        let indices = mlxcel_core::argpartition(&neg_scores, k - 1, -1);
        let topk_indices = slice_axis(&indices, -1, 0, k);

        let mut topk_scores = mlxcel_core::take_along_axis(&orig_scores, &topk_indices, -1);

        if self.num_experts_per_tok > 1 && self.norm_topk_prob {
            let sum = mlxcel_core::sum_axis(&topk_scores, -1, true);
            topk_scores = mlxcel_core::divide(&topk_scores, &sum);
        }

        let scale = mlxcel_core::from_slice_f32(&[self.routed_scaling_factor], &[1]);
        let topk_scores = mlxcel_core::multiply(&topk_scores, &scale);

        // Apply experts
        let expert_out = self.switch_mlp.forward(&x_flat, &topk_indices);

        let mut result = crate::models::switch_layers::moe_weighted_sum(
            &expert_out,
            &topk_scores,
            mlxcel_core::array_dtype(&x_flat),
        );

        // Add shared expert
        if let Some(ref shared) = self.shared_experts {
            let shared_out = shared.forward(&x_flat);
            result = mlxcel_core::add(&result, &shared_out);
        }

        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&result, &orig_shape)
        } else {
            result
        }
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let gate_weight = get_weight_copy(weights, &format!("{}.gate.weight", prefix))?;
        let e_score_correction_bias =
            get_weight_copy(weights, &format!("{}.gate.e_score_correction_bias", prefix))?;

        let switch_mlp =
            SwitchGLU::from_weights(weights, &format!("{}.switch_mlp", prefix), group_size, bits)?;

        let shared_experts = if let Some(n_shared) = args.n_shared_experts {
            if n_shared > 0 {
                Some(MLP::from_weights(
                    weights,
                    &format!("{}.shared_experts", prefix),
                    group_size,
                    bits,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            gate_weight,
            e_score_correction_bias,
            switch_mlp,
            shared_experts,
            num_experts_per_tok: args.num_experts_per_tok as i32,
            n_group: args.n_group as i32,
            topk_group: args.topk_group as i32,
            routed_scaling_factor: args.routed_scaling_factor,
            norm_topk_prob: args.norm_topk_prob,
        })
    }
}

// FFN Enum.
pub enum FFN {
    Dense(MLP),
    MoE(MoELayer),
}

impl FFN {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            FFN::Dense(mlp) => mlp.forward(x),
            FFN::MoE(moe) => moe.forward(x),
        }
    }
}

// Transformer Block.
pub struct TransformerBlock {
    pub self_attn: MlaAttention,
    pub mlp: FFN,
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
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn = self.self_attn.forward_batched_decode(&normed, caches);
        let h = mlxcel_core::add(x, &attn);
        let normed = self.post_attention_layernorm.forward(&h);
        let mlp = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &mlp)
    }

    /// Load decoder layer `layer_idx` from its `model.layers.{layer_idx}`
    /// prefix, MoE or dense per `ModelArgs::is_moe_layer`.
    ///
    /// Used by: `Glm4MoeLiteModel::from_weights`, the `glm4_moe_lite`
    /// pipeline stage executor.
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        Self::from_weights_with_prefix(
            weights,
            args,
            &format!("model.layers.{layer_idx}"),
            args.is_moe_layer(layer_idx),
        )
    }

    /// Load one decoder block from an arbitrary key prefix.
    ///
    /// The `glm4_moe_lite_mtp` drafter loads its single block from
    /// `model.mtp_block` with this, so the drafter's attention, routing and
    /// expert code are the decoder's own rather than a copy (issue #1326).
    /// `is_moe` selects the routed FFN; the drafter passes what the weight
    /// map says (`{prefix}.mlp.switch_mlp.*` present).
    ///
    /// Used by: [`Self::from_weights`], `glm4_moe_lite_mtp_drafter`.
    pub fn from_weights_with_prefix(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        is_moe: bool,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let self_attn =
            MlaAttention::from_weights(weights, args, &format!("{}.self_attn", prefix))?;

        let mlp = if is_moe {
            FFN::MoE(MoELayer::from_weights(
                weights,
                args,
                &format!("{}.mlp", prefix),
            )?)
        } else {
            FFN::Dense(MLP::from_weights(
                weights,
                &format!("{}.mlp", prefix),
                group_size,
                bits,
            )?)
        };

        let input_norm_weight =
            get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?;
        let post_attn_norm_weight = get_weight_copy(
            weights,
            &format!("{}.post_attention_layernorm.weight", prefix),
        )?;

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm: RMSNorm::new(input_norm_weight, args.rms_norm_eps),
            post_attention_layernorm: RMSNorm::new(post_attn_norm_weight, args.rms_norm_eps),
        })
    }
}

// Model.
pub struct Glm4MoeLiteModel {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<TransformerBlock>,
    pub norm: RMSNorm,
    pub lm_head: UnifiedLinear,
    /// Per-sequence KV caches used ONLY by the MTP target hooks
    /// (`glm4_moe_lite_mtp_hooks`). Classic serving keeps its caches in the
    /// scheduler's `CachePool` (`sequence_state_layout` stays at its
    /// `DenseKvCache` default), so batching, paged storage and prompt-cache
    /// donation are untouched by this slot. `seq_id = None` selects the
    /// internal fallback slot the offline CLI uses; the scheduler's
    /// `release_sequence_state_by_id` drops a sequence's slot when it
    /// finishes (issue #1326).
    pub(crate) mtp_sequence_state: ModelOwnedSequenceState<KVCache>,
    /// Per-layer KV cache mode table the CLI generator or the server
    /// scheduler injects through [`LanguageModel::set_kv_cache_layer_modes`].
    ///
    /// The scheduler upgrades the *pool* caches of a `DenseKvCache` family
    /// after allocation (`apply_kv_cache_mode_to`), which is why this family
    /// needed no table before the MTP slot existed. The slot is built by the
    /// model, not the pool, so without this table every MTP sequence would
    /// silently run on FP16 caches while the server logged the operator's
    /// requested mode as applied (issue #1326).
    pub(crate) kv_cache_layer_modes: KvCacheLayerModes,
}

impl Glm4MoeLiteModel {
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // With `MLXCEL_MLA_ROW_INVARIANT` on, a verify block of the engine's
        // token-only round (prompt lookup, a full-model drafter) takes the
        // row-wise verify forward the MTP gate already probes, so it equals
        // the decode steps it stands for wherever that probe passes (issue
        // #3418).
        if crate::models::mla_batched::row_invariant_mode().is_some()
            && mlxcel_core::row_invariant::is_verify_block(&mlxcel_core::array_shape(input_ids))
        {
            return self.forward_verify(input_ids, caches).0;
        }
        self.forward_with_hidden(input_ids, caches).0
    }

    /// The classic forward, also returning the pre-final-norm hidden of every
    /// position (`[B, L, hidden]`). Same arithmetic as [`Self::forward`]:
    /// the residual stream is already computed, so handing it back costs
    /// nothing and keeps the MTP prefill byte-identical to classic prefill.
    ///
    /// Used by: [`Self::forward`], the MTP hooks' prefill.
    pub(crate) fn forward_with_hidden(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let h = self.hidden_pre_norm(input_ids, caches);
        let normed = self.norm.forward(&h);
        (self.lm_head.forward(&normed), h)
    }

    /// Embeddings and every decoder layer: the pre-norm hidden state
    /// `[B, L, hidden]` the final norm and LM head consume.
    ///
    /// Used by: `forward_with_hidden`, `LanguageModel::last_row_logits`
    fn hidden_pre_norm(&self, input_ids: &MlxArray, caches: &mut [KVCache]) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);

        // No mask array: a multi-token step runs MLX's causal mode inside the
        // rope-folded attention, which masks the same keys as
        // the `[seq_len, offset + seq_len]` additive mask it replaces (#3099).
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &mut caches[i], None);
        }
        h
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    pub fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
    ) -> UniquePtr<MlxArray> {
        crate::models::mla_batched::validate_mla_decode_batch(
            "Glm4MoeLiteModel",
            input_ids,
            batch_caches,
            self.layers.len(),
        );
        let mut h = self.embed_tokens.forward(input_ids);
        for layer_idx in 0..self.layers.len() {
            let mut caches: Vec<&mut KVCache> = batch_caches
                .iter_mut()
                .map(|row| &mut row[layer_idx])
                .collect();
            h = self.layers[layer_idx].forward_batched_decode(&h, &mut caches);
        }
        let h = self.norm.forward(&h);
        self.lm_head.forward(&h)
    }

    /// The MTP slot's cache set, honouring the injected per-layer mode table.
    ///
    /// [`Self::make_caches`] stays unconditionally FP16 because it feeds the
    /// scheduler's `CachePool`, which applies the resolved modes itself right
    /// after allocation. Nothing does that for the model-owned MTP slot, so
    /// every site that installs one goes through here instead (issue #1326).
    ///
    /// Used by: the MTP hooks' slot installs and the block-vs-chain probe.
    pub(crate) fn make_configured_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len())
            .map(|i| KVCache::new_with_mode(self.kv_cache_layer_modes.mode_for_layer(i)))
            .collect()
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
        // Public checkpoints ship `kv_b_proj` and no `embed_q`, so this step is
        // what makes the canonical layout loadable at all (issue #1029). The
        // sibling MLA families call their own sanitizer from the same place.
        let weights = sanitize_weights(weights, &args)?;
        let model = Self::from_weights(&weights, &args)?;

        Ok((model, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = TransformerBlock::from_weights(weights, args, i)?;
            layers.push(layer);
        }

        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        let lm_head = UnifiedLinear::from_weights(weights, "lm_head", group_size, bits)?;

        let mtp_sequence_state =
            ModelOwnedSequenceState::new((0..layers.len()).map(|_| KVCache::new()).collect());

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            mtp_sequence_state,
            // No mode table is known at load time; the CLI generator and the
            // server scheduler inject one before the first forward, and every
            // slot install after that rebuilds through
            // `make_configured_caches`.
            kv_cache_layer_modes: KvCacheLayerModes::new(),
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
impl LanguageModel for Glm4MoeLiteModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        Glm4MoeLiteModel::forward(self, input_ids, caches, mask)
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
        // No embeddings path: decline so the default keeps its behavior.
        if input_embeddings.is_some() {
            return None;
        }
        // The trait forward discards the captured hidden state (the MTP
        // target reads it through `forward_with_hidden`), so nothing but the
        // caches outlives this call.
        let h = self.hidden_pre_norm(input_ids, caches);
        let row = mlxcel_core::generate::logits_at_position(&h, last_pos);
        Some(self.lm_head.forward(&self.norm.forward(&row)))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        Glm4MoeLiteModel::make_caches(self)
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
        // GLM4 MoE Lite EOS tokens from config.json
        vec![154820, 154827, 154829]
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.embed_tokens.forward(input_ids))
    }

    /// Shared-buffer handle to the token table, for the MTP drafter's
    /// target-compat check (hidden width) and `MtpTarget::embed_token`.
    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.embed_tokens.clone_shared())
    }

    /// The untied output head, for the MTP drafter's vocabulary check.
    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        Some(self.lm_head.clone_shared())
    }

    /// Record the resolved per-layer KV cache mode table and rebuild the
    /// fallback slot so it is not left holding caches in the previous mode.
    ///
    /// Both injection sites (`GenerationConfig`'s
    /// `apply_kv_cache_mode_with_boundary_policy_for_model` and the
    /// scheduler's `inject_model_owned_kv_cache_modes`) run before any
    /// sequence exists, so no per-sequence slot can be stranded here.
    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        self.mtp_sequence_state
            .replace_internal(self.make_configured_caches());
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// Reset the MTP fallback slot before a fresh single-row generation.
    /// Classic CLI generation never touches the slot, so this only matters
    /// for a process that ran an MTP session and then a classic one.
    fn reset_runtime_state(&self) {
        self.mtp_sequence_state
            .replace_internal(self.make_configured_caches());
    }

    /// Drop the sequence's MTP cache slot. The scheduler calls this for
    /// every finished sequence whether or not it ran MTP; a sequence that
    /// never did has no slot and the release is a no-op.
    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        self.mtp_sequence_state.release_sequence_state(seq_id);
    }
}

#[cfg(test)]
#[path = "glm4_moe_lite_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "glm4_moe_lite_latent_tests.rs"]
mod latent_tests;
