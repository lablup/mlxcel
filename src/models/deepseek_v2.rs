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

//! DeepSeek V2 model implementation using mlxcel-core
//!
//! Key features:
//! - MLA (Multi-head Latent Attention) with compressed KV cache
//! - Q/K with LoRA-like compression (q_lora_rank, kv_lora_rank)
//! - Separate rope and non-rope portions (qk_rope_head_dim, qk_nope_head_dim)
//! - Yarn RoPE for extended context
//! - MoE with greedy or group-limited greedy routing on softmax scores, or the
//!   DeepSeek-V3 sigmoid router with a correction bias (DeepSeek-VL2 27B)
//! - Shared experts plus routed experts

use crate::models::deepseek_v3;
use crate::models::switch_layers::{
    GroupMaskFill, GroupScore, group_mask_scores_by, moe_weighted_sum,
    validate_expert_quantization_params,
};
use mlxcel_core::cache::attend_batched;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::mla::{self, MlaAbsorbedProjections, MlaDecodePath, MlaGeometry, MlaLatentCache};
use mlxcel_core::row_invariant::linear_whole_block as row_linear;
use mlxcel_core::utils::{repeat_kv, silu, slice_axis};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, concatenate};
use mlxcel_model_spec::moe_router::{DeepSeekV2Router, ExpertSelection, TopKWeights};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

// Configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    #[serde(default = "default_model_type")]
    pub model_type: String,

    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,

    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,

    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,

    #[serde(default = "default_moe_intermediate_size")]
    pub moe_intermediate_size: usize,

    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,

    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,

    #[serde(default)]
    pub num_key_value_heads: Option<usize>,

    #[serde(default)]
    pub n_shared_experts: Option<usize>,

    #[serde(default)]
    pub n_routed_experts: Option<usize>,

    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,

    /// Renormalize the selected scores: instead of scaling them with the
    /// softmax router ([`TopKWeights::deepseek_v2`]), before scaling them with
    /// the sigmoid one.
    #[serde(default)]
    pub norm_topk_prob: bool,

    /// `softmax` when absent; see [`DeepSeekV2Router::resolve`].
    #[serde(default)]
    pub scoring_func: Option<String>,

    /// `greedy` when absent; see [`DeepSeekV2Router::resolve`].
    #[serde(default)]
    pub topk_method: Option<String>,

    #[serde(default)]
    pub n_group: Option<usize>,

    #[serde(default)]
    pub topk_group: Option<usize>,

    #[serde(default = "default_kv_lora_rank")]
    pub kv_lora_rank: usize,

    #[serde(default)]
    pub q_lora_rank: Option<usize>,

    #[serde(default = "default_qk_rope_head_dim")]
    pub qk_rope_head_dim: usize,

    #[serde(default = "default_v_head_dim")]
    pub v_head_dim: usize,

    #[serde(default = "default_qk_nope_head_dim")]
    pub qk_nope_head_dim: usize,

    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,

    #[serde(default = "default_moe_layer_freq")]
    pub moe_layer_freq: usize,

    #[serde(default)]
    pub first_k_dense_replace: usize,

    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,

    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    #[serde(default)]
    pub rope_scaling: Option<HashMap<String, serde_json::Value>>,

    #[serde(default)]
    pub attention_bias: bool,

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

fn default_model_type() -> String {
    "deepseek_v2".to_string()
}
fn default_vocab_size() -> usize {
    102400
}
fn default_hidden_size() -> usize {
    4096
}
fn default_intermediate_size() -> usize {
    11008
}
fn default_moe_intermediate_size() -> usize {
    1407
}
fn default_num_hidden_layers() -> usize {
    30
}
fn default_num_attention_heads() -> usize {
    32
}
fn default_routed_scaling_factor() -> f32 {
    1.0
}
fn default_kv_lora_rank() -> usize {
    512
}
fn default_qk_rope_head_dim() -> usize {
    64
}
fn default_v_head_dim() -> usize {
    128
}
fn default_qk_nope_head_dim() -> usize {
    128
}
fn default_moe_layer_freq() -> usize {
    1
}
fn default_max_position_embeddings() -> usize {
    2048
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    10000.0
}

impl ModelArgs {
    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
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

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.n_routed_experts.is_some()
            && layer_idx >= self.first_k_dense_replace
            && (layer_idx - self.first_k_dense_replace).is_multiple_of(self.moe_layer_freq)
    }

    // Yarn RoPE parameters
    pub fn scaling_factor(&self) -> f32 {
        self.rope_scaling
            .as_ref()
            .and_then(|m| m.get("factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32
    }

    pub fn original_max_pos(&self) -> usize {
        self.rope_scaling
            .as_ref()
            .and_then(|m| m.get("original_max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .unwrap_or(4096) as usize
    }

    pub fn beta_fast(&self) -> f32 {
        self.rope_scaling
            .as_ref()
            .and_then(|m| m.get("beta_fast"))
            .and_then(|v| v.as_f64())
            .unwrap_or(32.0) as f32
    }

    pub fn beta_slow(&self) -> f32 {
        self.rope_scaling
            .as_ref()
            .and_then(|m| m.get("beta_slow"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32
    }

    pub fn mscale(&self) -> f32 {
        self.rope_scaling
            .as_ref()
            .and_then(|m| m.get("mscale"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32
    }

    pub fn mscale_all_dim(&self) -> f32 {
        self.rope_scaling
            .as_ref()
            .and_then(|m| m.get("mscale_all_dim"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32
    }
}

// Yarn RoPE.
fn yarn_find_correction_dim(num_rotations: f32, dim: usize, base: f32, max_pos: usize) -> f32 {
    let dim_f = dim as f32;
    let max_pos_f = max_pos as f32;
    (dim_f * (max_pos_f / (num_rotations * 2.0 * std::f32::consts::PI)).ln()) / (2.0 * base.ln())
}

fn yarn_find_correction_range(
    low_rot: f32,
    high_rot: f32,
    dim: usize,
    base: f32,
    max_pos: usize,
) -> (usize, usize) {
    let low = yarn_find_correction_dim(low_rot, dim, base, max_pos).floor() as i32;
    let high = yarn_find_correction_dim(high_rot, dim, base, max_pos).ceil() as i32;
    (low.max(0) as usize, (high as usize).min(dim - 1))
}

fn yarn_get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

struct YarnRoPE {
    freqs: UniquePtr<MlxArray>,
    mscale: f32,
    dim: i32,
}

impl YarnRoPE {
    fn new(
        dim: usize,
        base: f32,
        scaling_factor: f32,
        original_max_pos: usize,
        beta_fast: f32,
        beta_slow: f32,
        mscale: f32,
        mscale_all_dim: f32,
    ) -> Self {
        let computed_mscale = yarn_get_mscale(scaling_factor, mscale)
            / yarn_get_mscale(scaling_factor, mscale_all_dim);

        let half_dim = dim / 2;
        let mut freq_extra = Vec::with_capacity(half_dim);
        let mut freq_inter = Vec::with_capacity(half_dim);

        for i in 0..half_dim {
            let t = (2 * i) as f32 / dim as f32;
            freq_extra.push(base.powf(t));
            freq_inter.push(scaling_factor * base.powf(t));
        }

        let (low, high) =
            yarn_find_correction_range(beta_fast, beta_slow, dim, base, original_max_pos);

        let mut freqs_vec = Vec::with_capacity(half_dim);
        for i in 0..half_dim {
            let freq_mask = if i >= low && i <= high {
                let t = (i - low) as f32 / (high - low).max(1) as f32;
                1.0 - t.clamp(0.0, 1.0)
            } else if i < low {
                1.0
            } else {
                0.0
            };

            let f = (freq_inter[i] * freq_extra[i])
                / (freq_inter[i] * freq_mask + freq_extra[i] * (1.0 - freq_mask));
            freqs_vec.push(f);
        }

        let freqs = mlxcel_core::from_slice_f32(&freqs_vec, &[half_dim as i32]);

        Self {
            freqs,
            mscale: computed_mscale,
            dim: dim as i32,
        }
    }

    fn forward(&self, x: &MlxArray, offset: i32) -> UniquePtr<MlxArray> {
        let x = if self.mscale != 1.0 {
            mlxcel_core::multiply_scalar(x, self.mscale)
        } else {
            mlxcel_core::copy(x)
        };

        mlxcel_core::fast_rope_with_freqs(&x, self.dim, true, 1.0, offset, &self.freqs)
    }

    fn forward_batched(&self, x: &MlxArray, offsets: &[i32]) -> UniquePtr<MlxArray> {
        let x = if self.mscale != 1.0 {
            mlxcel_core::multiply_scalar(x, self.mscale)
        } else {
            mlxcel_core::copy(x)
        };
        mlxcel_core::fast_rope_batched_with_freqs(&x, self.dim, true, 1.0, offsets, &self.freqs)
    }
}

// MLA Attention.
#[allow(dead_code)]
struct MLAAttention {
    // Q projection: either direct or LoRA-style
    q_proj: Option<UnifiedLinear>,
    q_a_proj: Option<UnifiedLinear>,
    q_a_layernorm: Option<RMSNorm>,
    q_b_proj: Option<UnifiedLinear>,

    // KV projection (always LoRA-style)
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

    rope: YarnRoPE,

    /// `kv_b_proj` folded into the query and output paths (issue #907).
    ///
    /// `Some` when [`mla::absorbed_enabled`] holds and the fold succeeded. The
    /// original `kv_b_proj` above stays loaded either way: prefill up-projects
    /// through it so the absorbed prefill is the same arithmetic on the same
    /// quantized weight the decompressed path uses, which keeps prefill parity
    /// exact and leaves the fold responsible only for decode.
    absorbed: Option<MlaAbsorbedProjections>,

    /// Why the fold was declined, if it was, so the loader can say so once
    /// instead of the operator inferring it from a flag that did nothing.
    absorb_note: Option<String>,
}

impl MLAAttention {
    /// This layer's MLA shape.
    fn geometry(&self) -> MlaGeometry {
        MlaGeometry {
            num_heads: self.num_heads,
            kv_lora_rank: self.kv_lora_rank,
            qk_nope_head_dim: self.qk_nope_head_dim,
            qk_rope_head_dim: self.qk_rope_head_dim,
            v_head_dim: self.v_head_dim,
        }
    }

    fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut KVCache,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        // Compute Q (direct or LoRA-style)
        let q = if let Some(ref q_proj) = self.q_proj {
            row_linear(q_proj, x)
        } else {
            let q_a = row_linear(self.q_a_proj.as_ref().unwrap(), x);
            let q_a_norm = self.q_a_layernorm.as_ref().unwrap().forward(&q_a);
            row_linear(self.q_b_proj.as_ref().unwrap(), &q_a_norm)
        };

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads as i32, self.q_head_dim as i32]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);

        // Split Q into nope and pe parts
        let q_nope = slice_axis(&q, -1, 0, self.qk_nope_head_dim as i32);
        let q_pe = slice_axis(&q, -1, self.qk_nope_head_dim as i32, -1);

        // Compute KV with compression
        let compressed_kv = row_linear(&self.kv_a_proj_with_mqa, x);
        let compressed = slice_axis(&compressed_kv, -1, 0, self.kv_lora_rank as i32);
        let k_pe = slice_axis(&compressed_kv, -1, self.kv_lora_rank as i32, -1);

        // Reshape k_pe: [B, L, rope_dim] -> [B, 1, L, rope_dim]
        let k_pe = mlxcel_core::reshape(&k_pe, &[b, l, 1, self.qk_rope_head_dim as i32]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);

        // The compressed latent, before any up-projection.
        let ckv = self.kv_a_layernorm.forward(&compressed);

        // Absorbed path (issue #907): cache `(ckv, kpe)` instead of the
        // decompressed per-head K/V. Declined per cache rather than per model
        // because the KV cache mode is a runtime flag; the answer is stable for
        // the life of a cache, so a run that declines on step one declines on
        // every step and the cache never mixes the two layouts.
        if let Some(proj) = self
            .absorbed
            .as_ref()
            .filter(|_| MlaLatentCache::supports(cache, self.geometry()).is_ok())
        {
            return self.forward_absorbed(&q_nope, &q_pe, ckv, k_pe, proj, cache, mask, b, l);
        }
        mla::stats::record(MlaDecodePath::Decompressed);

        // Decompress KV
        let kv = row_linear(&self.kv_b_proj, &ckv);
        let kv = mlxcel_core::reshape(&kv, &[b, l, self.num_heads as i32, -1]);
        let kv = mlxcel_core::transpose_axes(&kv, &[0, 2, 1, 3]);

        let k_nope = slice_axis(&kv, -1, 0, self.qk_nope_head_dim as i32);
        let values = slice_axis(&kv, -1, self.qk_nope_head_dim as i32, -1);

        // Apply Yarn RoPE
        let offset = cache.seq_len();
        let q_pe = self.rope.forward(&q_pe, offset);
        let k_pe = self.rope.forward(&k_pe, offset);

        // Broadcast k_pe to all heads
        let k_pe = repeat_kv(&k_pe, self.num_heads as i32);

        // Concatenate
        let queries = concatenate(&q_nope, &q_pe, -1);
        let keys = concatenate(&k_nope, &k_pe, -1);

        // Update cache. A multi-token step that outgrows the buffer releases
        // the superseded per-head K/V buffer inside the shared FP16 growth
        // rather than parking it in MLX's allocator cache for the rest of the
        // prefill piece (issues #3084, #3092).
        // A verify block in the row-invariant scope (#3421) appends and
        // attends one row at a time, as the decode steps it stands for do.
        if b == 1 && mask.is_none() && l > 1 && mlxcel_core::row_invariant::in_verify_block() {
            let rows: Vec<UniquePtr<MlxArray>> = (0..l)
                .map(|r| {
                    let (keys, values) = cache.update_and_fetch(
                        slice_axis(&keys, 2, r, r + 1),
                        slice_axis(&values, 2, r, r + 1),
                    );
                    let query = slice_axis(&queries, 2, r, r + 1);
                    mlxcel_core::causal_attention(&query, &keys, &values, self.scale, 0.0, 0)
                })
                .collect();
            let refs: Vec<&MlxArray> = rows.iter().map(|row| &**row).collect();
            let output = mlxcel_core::concatenate_many(&refs, 2);
            let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
            let output = mlxcel_core::reshape(&output, &[b, l, -1]);
            return row_linear(&self.o_proj, &output);
        }
        let (keys, values) = cache.update_and_fetch(keys, values);

        // Scaled dot product attention.
        //
        // A multi-token prefill with no caller-supplied mask MUST take the
        // causal path. The generation paths (CLI text prefill, the VLM
        // embeddings prefill, and the chunked prefill) call the model with
        // `mask == None` and expect the model to apply its own causal mask,
        // exactly like `create_attention_mask(h, cache[0])` in the reference
        // https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/deepseek_v2.py.
        // Handing that `None` straight to the unmasked SDPA made every prefill
        // fully bidirectional, so each layer wrote future-contaminated K/V into
        // the cache and the first sampled token was already wrong (issue #991).
        // An explicit mask (the padded-prefill case) still goes to the masked
        // call, and decode is unchanged: `causal_attention` takes its
        // single-query maskless fast path at `l == 1`.
        let output = if l > 1 && mask.is_some() {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &queries, &keys, &values, self.scale, mask_ptr, 0.0, 0,
                )
            }
        } else {
            mlxcel_core::causal_attention(&queries, &keys, &values, self.scale, 0.0, 0)
        };

        // Reshape output
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, l, -1]);

        row_linear(&self.o_proj, &output)
    }

    /// Attention over the compressed-latent cache (issue #907).
    ///
    /// A single query always runs absorbed, directly against the latent.
    /// Multi-token steps consult the cost model in
    /// [`mla::use_absorbed_mla`]: behind a long enough cache they run the same
    /// absorbed attention with a causal mask, and on a cold prefill they
    /// up-project the whole live latent window through the still-loaded
    /// `kv_b_proj` and run the same dense SDPA the decompressed path runs,
    /// which is what keeps a fresh prefill numerically identical to the
    /// baseline. The cost of the materializing side is that a chunked prefill
    /// re-up-projects the rows it already up-projected on the previous chunk.
    #[allow(clippy::too_many_arguments)]
    fn forward_absorbed(
        &self,
        q_nope: &MlxArray,
        q_pe: &MlxArray,
        ckv: UniquePtr<MlxArray>,
        k_pe: UniquePtr<MlxArray>,
        proj: &MlaAbsorbedProjections,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
        b: i32,
        l: i32,
    ) -> UniquePtr<MlxArray> {
        let geometry = self.geometry();
        // Rope position is the pre-update live length, exactly as above.
        let offset = cache.seq_len();
        let q_pe = self.rope.forward(q_pe, offset);
        let k_pe = self.rope.forward(&k_pe, offset);

        // [B, L, kv_lora_rank] -> [B, 1, L, kv_lora_rank]: one latent "head".
        let ckv = mlxcel_core::expand_dims(&ckv, 1);

        let mut view = MlaLatentCache::wrap(cache, geometry)
            .expect("supports() was checked immediately before this wrap");

        // A verify block in the row-invariant scope (#3421) runs every row as
        // its decode step does: append that row's latent, attend with the one
        // query over everything stored so far. The rows count as one MLA call
        // in the path stats.
        if b == 1 && mask.is_none() && l > 1 && mlxcel_core::row_invariant::in_verify_block() {
            let rows: Vec<UniquePtr<MlxArray>> = mla::stats::as_one_call(|| {
                (0..l)
                    .map(|r| {
                        view.attend(
                            &slice_axis(q_nope, 2, r, r + 1),
                            &slice_axis(&q_pe, 2, r, r + 1),
                            slice_axis(&ckv, 2, r, r + 1),
                            slice_axis(&k_pe, 2, r, r + 1),
                            proj,
                            self.scale,
                            None,
                        )
                    })
                    .collect()
            });
            let refs: Vec<&MlxArray> = rows.iter().map(|row| &**row).collect();
            let output = mlxcel_core::concatenate_many(&refs, 2);
            let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
            let output = mlxcel_core::reshape(&output, &[b, l, -1]);
            return row_linear(&self.o_proj, &output);
        }

        // Cost-model gate (issue #2408): one query is always absorbed, and a
        // multi-token step behind a long enough cache can be cheaper absorbed
        // than up-projecting the whole window. A cold prefill stays on the
        // materializing side. Computed once so nothing below gates on `l`.
        let live_before = view.seq_len();
        let absorbed = mla::use_absorbed_mla(
            l as usize,
            live_before as usize + l as usize,
            self.kv_lora_rank,
            self.qk_nope_head_dim,
            self.v_head_dim,
        );

        let output = if absorbed {
            // The latent cache's own attention entry (#2171, ADR 0008): it
            // appends this step's rows and runs Stage 2 split-KV when asked
            // for, Stage 1 otherwise. A single query sees the whole cache with
            // no mask, matching the `causal_attention` call the decompressed
            // path makes here. A multi-token step needs the same causal mask
            // the decompressed path gets, with the caller's padded mask
            // winning when it supplied one.
            let causal_storage;
            let mask = if l == 1 {
                None
            } else if let Some(m) = mask {
                Some(m)
            } else {
                causal_storage = mlxcel_core::utils::create_causal_mask(l, live_before);
                Some(causal_storage.as_ref().unwrap())
            };
            view.attend(q_nope, &q_pe, ckv, k_pe, proj, self.scale, mask)
        } else {
            // A quantized latent (`int8`, issue #3155) is dequantized
            // once here, after the fresh chunk was stored quantized, so this
            // prefill reads the same values the decode steps will.
            // The dequantized window is FP16; cast it to the query dtype so a
            // bf16 checkpoint's step is not promoted to float32 (#3177).
            let window = view.update_and_fetch(ckv, k_pe);
            let (ckv_all, kpe_all) =
                super::mla_batched::dense_latent_in(window, mlxcel_core::array_dtype(&q_pe));
            let kv_len = view.seq_len();
            // The cost model declined absorption for this step, so the
            // per-head K/V are materialized and the dense SDPA below runs.
            mla::stats::record(MlaDecodePath::Decompressed);
            // Up-project the live latent window back into per-head K and V.
            // `kv_b_proj` wants `[B, S, kv_lora_rank]`, the shape before the
            // latent head axis was added.
            let ckv_2d = mlxcel_core::reshape(&ckv_all, &[b, kv_len, self.kv_lora_rank as i32]);
            let kv = self.kv_b_proj.forward(&ckv_2d);
            let kv = mlxcel_core::reshape(&kv, &[b, kv_len, self.num_heads as i32, -1]);
            let kv = mlxcel_core::transpose_axes(&kv, &[0, 2, 1, 3]);
            let k_nope = slice_axis(&kv, -1, 0, self.qk_nope_head_dim as i32);
            let values = slice_axis(&kv, -1, self.qk_nope_head_dim as i32, -1);

            let keys = concatenate(&k_nope, &repeat_kv(&kpe_all, self.num_heads as i32), -1);
            let queries = concatenate(q_nope, &q_pe, -1);
            // Same mask policy as the decompressed path above, deliberately:
            // this change must not alter which steps are causal. That includes
            // the maskless-prefill causal fallback (issue #991); without it the
            // absorbed prefill would be bidirectional while the decompressed
            // one is causal, and the two paths would stop being comparable.
            if let Some(m) = mask {
                let mask_ptr = m as *const _;
                unsafe {
                    mlxcel_core::layers::attention_from_ptr(
                        &queries, &keys, &values, self.scale, mask_ptr, 0.0, 0,
                    )
                }
            } else {
                mlxcel_core::causal_attention(&queries, &keys, &values, self.scale, 0.0, 0)
            }
        };

        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, l, -1]);
        row_linear(&self.o_proj, &output)
    }

    fn forward_batched_decode(
        &self,
        x: &MlxArray,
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
        let latent = self.kv_a_layernorm.forward(&latent);
        let k_pe = mlxcel_core::reshape(&k_pe, &[batch, 1, 1, self.qk_rope_head_dim as i32]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);
        let offsets: Vec<i32> = caches.iter().map(|cache| cache.seq_len()).collect();
        let q_pe = self.rope.forward_batched(&q_pe, &offsets);
        let k_pe = self.rope.forward_batched(&k_pe, &offsets);

        let absorbed_rows: Vec<bool> = caches
            .iter()
            .map(|cache| {
                self.absorbed.is_some() && MlaLatentCache::supports(cache, self.geometry()).is_ok()
            })
            .collect();
        let absorbed_indices: Vec<usize> = absorbed_rows
            .iter()
            .enumerate()
            .filter_map(|(row, &absorbed)| absorbed.then_some(row))
            .collect();
        let expanded_indices: Vec<usize> = absorbed_rows
            .iter()
            .enumerate()
            .filter_map(|(row, &absorbed)| (!absorbed).then_some(row))
            .collect();
        let mut outputs: Vec<Option<UniquePtr<MlxArray>>> =
            (0..caches.len()).map(|_| None).collect();

        if !absorbed_indices.is_empty() {
            let proj = self
                .absorbed
                .as_ref()
                .expect("absorbed rows require absorbed projections");
            let q_nope_group = mla_rows(&q_nope, &absorbed_indices, caches.len());
            // Both folded-weight projections run once across the compatible
            // absorbed group. Only the ragged cache update and score/softmax
            // stay in the row loop below.
            let q_absorbed = mla::absorb_queries(&q_nope_group, proj);
            let q_pe_group = mla_rows(&q_pe, &absorbed_indices, caches.len());
            let latent_group = mla_rows(&latent, &absorbed_indices, caches.len());
            let latent_group = mlxcel_core::expand_dims(&latent_group, 1);
            let k_pe_group = mla_rows(&k_pe, &absorbed_indices, caches.len());
            let mut latent_outputs = Vec::with_capacity(absorbed_indices.len());
            {
                let mut absorbed_caches: Vec<&mut KVCache> = caches
                    .iter_mut()
                    .enumerate()
                    .filter_map(|(row, cache)| absorbed_rows[row].then_some(&mut **cache))
                    .collect();
                for (group_row, cache) in absorbed_caches.iter_mut().enumerate() {
                    let q_absorbed_row = mla_row(&q_absorbed, group_row);
                    let q_pe_row = mla_row(&q_pe_group, group_row);
                    let latent_row = mla_row(&latent_group, group_row);
                    let k_pe_row = mla_row(&k_pe_group, group_row);
                    let mut view = MlaLatentCache::wrap(cache, self.geometry())
                        .expect("DeepSeekV2 MLA latent support was checked");
                    latent_outputs.push(view.attend_preprojected(
                        &q_absorbed_row,
                        &q_pe_row,
                        latent_row,
                        k_pe_row,
                        self.scale,
                        None,
                    ));
                }
            }
            let refs: Vec<&MlxArray> = latent_outputs
                .iter()
                .filter_map(|row| row.as_ref())
                .collect();
            let latent_output = mlxcel_core::concatenate_many(&refs, 0);
            let absorbed_output = mla::unabsorb_output(&latent_output, proj);
            for (group_row, &original_row) in absorbed_indices.iter().enumerate() {
                outputs[original_row] = Some(mla_row(&absorbed_output, group_row));
            }
        }

        if !expanded_indices.is_empty() {
            let expanded_batch = expanded_indices.len() as i32;
            let latent_group = mla_rows(&latent, &expanded_indices, caches.len());
            let kv = self.kv_b_proj.forward(&latent_group);
            let kv = mlxcel_core::reshape(&kv, &[expanded_batch, 1, self.num_heads as i32, -1]);
            let kv = mlxcel_core::transpose_axes(&kv, &[0, 2, 1, 3]);
            let k_nope = slice_axis(&kv, -1, 0, self.qk_nope_head_dim as i32);
            let values = slice_axis(&kv, -1, self.qk_nope_head_dim as i32, -1);
            let k_pe_group = mla_rows(&k_pe, &expanded_indices, caches.len());
            let k_pe_group = repeat_kv(&k_pe_group, self.num_heads as i32);
            let q_nope_group = mla_rows(&q_nope, &expanded_indices, caches.len());
            let q_pe_group = mla_rows(&q_pe, &expanded_indices, caches.len());
            let queries = concatenate(&q_nope_group, &q_pe_group, -1);
            let keys = concatenate(&k_nope, &k_pe_group, -1);
            let expanded_output = {
                let mut expanded_caches: Vec<&mut KVCache> = caches
                    .iter_mut()
                    .enumerate()
                    .filter_map(|(row, cache)| (!absorbed_rows[row]).then_some(&mut **cache))
                    .collect();
                attend_batched(
                    &queries,
                    &keys,
                    &values,
                    &mut expanded_caches,
                    self.scale,
                    None,
                )
            };
            for (group_row, &original_row) in expanded_indices.iter().enumerate() {
                outputs[original_row] = Some(mla_row(&expanded_output, group_row));
            }
        }

        let outputs: Vec<UniquePtr<MlxArray>> = outputs
            .into_iter()
            .enumerate()
            .map(|(row, output)| {
                output.unwrap_or_else(|| panic!("DeepSeekV2 MLA row {row} produced no output"))
            })
            .collect();
        let refs: Vec<&MlxArray> = outputs.iter().filter_map(|row| row.as_ref()).collect();
        let output = mlxcel_core::concatenate_many(&refs, 0);
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[batch, 1, -1]);
        self.o_proj.forward(&output)
    }
}

fn mla_row(tensor: &MlxArray, row: usize) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(tensor);
    let mut start = vec![0; shape.len()];
    let mut stop = shape;
    start[0] = row as i32;
    stop[0] = row as i32 + 1;
    mlxcel_core::slice(tensor, &start, &stop)
}

fn mla_rows(tensor: &MlxArray, rows: &[usize], batch: usize) -> UniquePtr<MlxArray> {
    if rows.len() == batch && rows.iter().copied().eq(0..batch) {
        return mlxcel_core::copy(tensor);
    }
    let selected: Vec<UniquePtr<MlxArray>> = rows.iter().map(|&row| mla_row(tensor, row)).collect();
    let refs: Vec<&MlxArray> = selected.iter().filter_map(|row| row.as_ref()).collect();
    mlxcel_core::concatenate_many(&refs, 0)
}

// MLP (Dense and MoE).
struct DenseMLP {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl DenseMLP {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = silu(&row_linear(&self.gate_proj, x));
        let up = row_linear(&self.up_proj, x);
        let h = mlxcel_core::multiply(&gate, &up);
        row_linear(&self.down_proj, &h)
    }
}

struct MoEGate {
    weight: UniquePtr<MlxArray>,
    top_k: usize,
    selection: ExpertSelection,
    weights: TopKWeights,
}

impl MoEGate {
    fn forward(&self, x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        // gates = x @ weight.T (row-invariant inside the model's scope, #3421)
        let scores = match self.selection {
            ExpertSelection::Greedy => {
                let gates = mlxcel_core::row_invariant::dense(x, &self.weight);
                mlxcel_core::softmax(&gates, -1)
            }
            ExpertSelection::GroupLimited {
                n_group,
                topk_group,
            } => {
                // The shipped gate scores in f32. Half precision rounds close
                // scores together, which here can also drop a whole group.
                let f32 = |a: &MlxArray| mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32);
                let gates = mlxcel_core::row_invariant::dense(&f32(x), &f32(&self.weight));
                let scores = mlxcel_core::softmax(&gates, -1);
                // The mask takes `[tokens, n_experts]`; the decoder hands this
                // gate `[B, L, hidden]`.
                let shape = mlxcel_core::array_shape(&scores);
                let n_experts = shape.last().copied().unwrap_or(1);
                let flat = mlxcel_core::reshape(&scores, &[-1, n_experts]);
                let masked = group_mask_scores_by(
                    &flat,
                    n_group as i32,
                    topk_group as i32,
                    GroupScore::Max,
                    GroupMaskFill::Zero,
                );
                mlxcel_core::reshape(&masked, &shape)
            }
        };

        // Top-k selection
        let k = self.top_k as i32;
        let neg_scores = mlxcel_core::negative(&scores);
        let indices = mlxcel_core::argpartition(&neg_scores, k - 1, -1);
        let topk_indices = slice_axis(&indices, -1, 0, k);

        let topk_scores = mlxcel_core::take_along_axis(&scores, &topk_indices, -1);
        let topk_scores = match self.weights {
            TopKWeights::Renormalize => {
                let sum = mlxcel_core::sum_axis(&topk_scores, -1, true);
                mlxcel_core::divide(&topk_scores, &sum)
            }
            TopKWeights::Scale(factor) => mlxcel_core::multiply_scalar(&topk_scores, factor as f32),
        };
        // Weights in f32 would promote the expert outputs and the residual.
        let topk_scores = match self.selection {
            ExpertSelection::Greedy => topk_scores,
            ExpertSelection::GroupLimited { .. } => {
                mlxcel_core::astype(&topk_scores, mlxcel_core::array_dtype(x))
            }
        };

        (topk_indices, topk_scores)
    }
}

/// The gate of a MoE block, by the router its config declares
/// ([`DeepSeekV2Router`]).
enum MoERouter {
    Softmax(MoEGate),
    /// Its combine weights are f32.
    CorrectedSigmoid(deepseek_v3::MoEGate),
}

impl MoERouter {
    /// The picked experts of each token and their combine weights.
    fn forward(&self, x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self {
            Self::Softmax(gate) => gate.forward(x),
            Self::CorrectedSigmoid(gate) => gate.forward(x),
        }
    }
}

// Simplified MoE - no sorted_indices optimization (hardcoded false)
// Kept local: forward() uses sorted_indices=false, different from shared SwitchLinear
enum SwitchLinear {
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
    fn forward(&self, x: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => unsafe {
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
                    false,
                    "affine",
                    std::ptr::null(),
                )
            },
            Self::Regular { weight } => {
                let wt = mlxcel_core::swap_axes(weight, -1, -2);
                unsafe {
                    mlxcel_core::gather_mm(x, &wt, std::ptr::null(), indices as *const _, false)
                }
            }
        }
    }
}

struct SwitchGLU {
    gate_proj: SwitchLinear,
    up_proj: SwitchLinear,
    down_proj: SwitchLinear,
}

impl SwitchGLU {
    fn forward(&self, x: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
        // Expand x for MoE: [B, L, hidden] -> [B, L, 1, 1, hidden]
        let x_expanded = mlxcel_core::expand_dims(x, -2);
        let x_expanded = mlxcel_core::expand_dims(&x_expanded, -3);

        let gate = self.gate_proj.forward(&x_expanded, indices);
        let gate = silu(&gate);
        let up = self.up_proj.forward(&x_expanded, indices);
        let h = mlxcel_core::multiply(&gate, &up);
        let out = self.down_proj.forward(&h, indices);

        // Squeeze the second-to-last dim: [B, L, k, 1, D] -> [B, L, k, D]
        mlxcel_core::squeeze_axis(&out, -2)
    }
}

struct MoEBlock {
    gate: MoERouter,
    experts: SwitchGLU,
    shared_experts: Option<DenseMLP>,
}

impl MoEBlock {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let (indices, scores) = self.gate.forward(x);
        // Float experts multiply through `gather_mm`, which picks its kernel
        // by the token count, so a verify block runs them one position at a
        // time (#3421). The quantized gather is left whole.
        let shape = mlxcel_core::array_shape(x);
        let per_position = matches!(self.experts.gate_proj, SwitchLinear::Regular { .. })
            && shape.len() == 3
            && shape[1] > 1
            && mlxcel_core::row_invariant::in_verify_block();
        let y = if per_position {
            let parts: Vec<UniquePtr<MlxArray>> = (0..shape[1])
                .map(|i| {
                    self.experts.forward(
                        &slice_axis(x, 1, i, i + 1),
                        &slice_axis(&indices, 1, i, i + 1),
                    )
                })
                .collect();
            let refs: Vec<&MlxArray> = parts.iter().map(|part| &**part).collect();
            mlxcel_core::concatenate_many(&refs, 1)
        } else {
            self.experts.forward(x, &indices)
        };

        // [B, L, k, D] and [B, L, k] -> [B, L, D], in the residual's dtype.
        let mut result = moe_weighted_sum(&y, &scores, mlxcel_core::array_dtype(x));

        // Add shared experts if present
        if let Some(ref shared) = self.shared_experts {
            let shared_out = shared.forward(x);
            result = mlxcel_core::add(&result, &shared_out);
        }

        result
    }
}

enum MLPType {
    Dense(DenseMLP),
    MoE(MoEBlock),
}

impl MLPType {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            MLPType::Dense(mlp) => mlp.forward(x),
            MLPType::MoE(moe) => moe.forward(x),
        }
    }
}

// Decoder Layer.
struct DecoderLayer {
    self_attn: MLAAttention,
    mlp: MLPType,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
}

impl DecoderLayer {
    fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut KVCache,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let r = self.self_attn.forward(&normed, mask, cache);
        let h = mlxcel_core::add(x, &r);

        let normed = self.post_attention_layernorm.forward(&h);
        let r = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &r)
    }

    fn forward_batched_decode(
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
}

// DeepSeek V2 Model.
pub struct DeepSeekV2Model {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<DecoderLayer>,
    norm: RMSNorm,
    lm_head: Option<UnifiedLinear>,
}

impl DeepSeekV2Model {
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, None)
    }

    /// The single-sequence forward, from token ids or from precomputed
    /// embeddings, projecting every position (`row == None`) or only position
    /// `row` (`[B, 1, vocab]`, the prefill's sampled row, #3070).
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        inputs_embeds: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut h = match inputs_embeds {
            Some(embeds) => mlxcel_core::copy(embeds),
            None => self.embed_tokens.forward(input_ids),
        };

        let mask = mask.map(mlxcel_core::copy);

        // Row-invariant products for this forward when
        // `MLXCEL_MLA_ROW_INVARIANT` is on (#3421), as in the DeepSeek V3
        // decoder: a verify block of the token-only round then equals the
        // decode steps it stands for.
        let _row_invariant =
            super::mla_batched::row_invariant_scope(&mlxcel_core::array_shape(&h), mask.is_some());

        for (i, (layer, cache)) in self.layers.iter().zip(caches.iter_mut()).enumerate() {
            h = layer.forward(&h, mask.as_deref(), cache);
            // Recorded only under the block-versus-chain diagnostic (#3421).
            super::speculative_exactness_diag::capture(i, "mla", "layer output", &h);
        }
        let h = mlxcel_core::generate::select_row(h, row);

        let h = self.norm.forward(&h);

        if let Some(ref head) = self.lm_head {
            row_linear(head, &h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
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
            "DeepSeekV2Model",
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
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Forward from pre-computed input embeddings (VLM feature splicing), the
    /// same path as [`Self::forward`] with the token-embedding lookup skipped.
    pub fn forward_from_embeds(
        &self,
        inputs_embeds: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // `input_ids` is unused when embeddings are given.
        self.forward_rows(inputs_embeds, Some(inputs_embeds), caches, mask, None)
    }

    /// Logits `[B, 1, vocab]` for position `last_pos` only, from token ids or
    /// from precomputed embeddings.
    ///
    /// Used by: `LanguageModel::last_row_logits` for `DeepSeekV2Model` and
    /// `vision::deepseek_vl2::DeepSeekVl2VlModel`
    pub fn last_row_logits_impl(
        &self,
        input_ids: &MlxArray,
        inputs_embeds: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, inputs_embeds, caches, mask, Some(last_pos))
    }

    /// Raw token-embedding lookup, exposed for VLM feature splicing.
    pub fn embed_tokens_forward(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.forward(input_ids)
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
        let group_size = args.group_size();
        let bits = args.bits();

        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = load_decoder_layer(weights, args, i)?;
            layers.push(layer);
        }

        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        let lm_head = if !args.tie_word_embeddings {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        } else {
            None
        };

        report_absorption(&layers, args);

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
        })
    }
}

/// State the absorbed-decode decision, once per load.
///
/// Absorbed decode is the default where the fused kernel runs (issue #3131), so the success line only goes
/// to stderr when `MLXCEL_MLA_ABSORBED` explicitly asks for it; under the
/// default it is a `tracing` info line and a plain run prints nothing extra.
/// A decline always goes to stderr: a run that wanted the latent cache and did
/// not get it is visibly running the fallback, which is how issue #899's silent
/// null is avoided here. `eprintln!` rather than `tracing` for those, so the
/// report shows without `RUST_LOG` and stays out of the generated text.
fn report_absorption(layers: &[DecoderLayer], args: &ModelArgs) {
    if !mla::absorbed_enabled() {
        return;
    }
    let mode = mla::absorbed_mode();
    let total = layers.len();
    let folded = layers
        .iter()
        .filter(|l| l.self_attn.absorbed.is_some())
        .count();
    let geometry = MlaGeometry {
        num_heads: args.num_attention_heads,
        kv_lora_rank: args.kv_lora_rank,
        qk_nope_head_dim: args.qk_nope_head_dim,
        qk_rope_head_dim: args.qk_rope_head_dim,
        v_head_dim: args.v_head_dim,
    };
    let before = mla::decompressed_bytes_per_token(&geometry, 2);
    let after = mla::latent_bytes_per_token(&geometry, 2);
    // The fold's form and size, so a run can tell the packed fold (issue
    // #3121) from the dense one without reading the code.
    let folds: Vec<&MlaAbsorbedProjections> = layers
        .iter()
        .filter_map(|l| l.self_attn.absorbed.as_ref())
        .collect();
    let quantized = folds.iter().filter(|p| p.is_quantized()).count();
    let fold_mib = folds.iter().map(|p| p.weight_bytes()).sum::<usize>() as f64 / (1024.0 * 1024.0);
    let line = format!(
        "mla: absorbed decode folded {folded}/{total} layers ({quantized} quantized, \
         {fold_mib:.1} MiB); KV cache {before} -> {after} bytes/token/layer ({:.1}x), \
         split-kv={}",
        before as f64 / after.max(1) as f64,
        mla::split_kv_enabled()
    );
    if mode == mla::AbsorbedMode::On || folded != total {
        eprintln!("{line}");
    } else {
        tracing::info!("{line}");
    }
    if folded != total {
        let reason = layers
            .iter()
            .find_map(|l| l.self_attn.absorb_note.as_deref())
            .unwrap_or("no reason recorded");
        eprintln!("mla: absorption declined, keeping the decompressed path: {reason}");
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

    let self_attn = load_mla_attention(weights, args, &format!("{}.self_attn", prefix))?;

    let mlp = if args.is_moe_layer(layer_idx) {
        MLPType::MoE(load_moe_block(weights, args, &format!("{}.mlp", prefix))?)
    } else {
        MLPType::Dense(load_dense_mlp(
            weights,
            &format!("{}.mlp", prefix),
            group_size,
            bits,
        )?)
    };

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
    })
}

fn load_mla_attention(
    weights: &WeightMap,
    args: &ModelArgs,
    prefix: &str,
) -> Result<MLAAttention, String> {
    let group_size = args.group_size();
    let bits = args.bits();
    let q_head_dim = args.q_head_dim();

    // Determine Q projection type
    let (q_proj, q_a_proj, q_a_layernorm, q_b_proj) = if args.q_lora_rank.is_none() {
        (
            Some(UnifiedLinear::from_weights(
                weights,
                &format!("{}.q_proj", prefix),
                group_size,
                bits,
            )?),
            None,
            None,
            None,
        )
    } else {
        (
            None,
            Some(UnifiedLinear::from_weights(
                weights,
                &format!("{}.q_a_proj", prefix),
                group_size,
                bits,
            )?),
            Some(RMSNorm::new(
                get_weight_copy(weights, &format!("{}.q_a_layernorm.weight", prefix))?,
                mlxcel_model_spec::mla::LATENT_NORM_EPS,
            )),
            Some(UnifiedLinear::from_weights(
                weights,
                &format!("{}.q_b_proj", prefix),
                group_size,
                bits,
            )?),
        )
    };

    // Compute scale with mscale adjustment
    let mut scale = (q_head_dim as f32).powf(-0.5);
    if args.mscale_all_dim() > 0.0 {
        let ms = yarn_get_mscale(args.scaling_factor(), args.mscale_all_dim());
        scale *= ms * ms;
    }

    let kv_b_proj =
        UnifiedLinear::from_weights(weights, &format!("{}.kv_b_proj", prefix), group_size, bits)?;

    // Fold `kv_b_proj` for absorbed decode (issue #907), the default wherever
    // the fused kernel runs since issue #3131. `MLXCEL_MLA_ABSORBED=0` skips the fold, so the decompressed
    // layout allocates nothing extra. A quantized `kv_b_proj` keeps
    // its packed rows (issue #3121); only an unquantized or tensor-scaled one
    // is held dense.
    let geometry = MlaGeometry {
        num_heads: args.num_attention_heads,
        kv_lora_rank: args.kv_lora_rank,
        qk_nope_head_dim: args.qk_nope_head_dim,
        qk_rope_head_dim: args.qk_rope_head_dim,
        v_head_dim: args.v_head_dim,
    };
    let (absorbed, absorb_note) = if mla::absorbed_enabled() {
        match MlaAbsorbedProjections::from_kv_b_proj(&kv_b_proj, geometry) {
            Ok(proj) => (Some(proj), None),
            Err(reason) => (None, Some(reason)),
        }
    } else {
        (None, None)
    };

    Ok(MLAAttention {
        q_proj,
        q_a_proj,
        q_a_layernorm,
        q_b_proj,
        kv_a_proj_with_mqa: UnifiedLinear::from_weights(
            weights,
            &format!("{}.kv_a_proj_with_mqa", prefix),
            group_size,
            bits,
        )?,
        kv_a_layernorm: RMSNorm::new(
            get_weight_copy(weights, &format!("{}.kv_a_layernorm.weight", prefix))?,
            mlxcel_model_spec::mla::LATENT_NORM_EPS,
        ),
        kv_b_proj,
        absorbed,
        absorb_note,
        o_proj: UnifiedLinear::from_weights(
            weights,
            &format!("{}.o_proj", prefix),
            group_size,
            bits,
        )?,
        num_heads: geometry.num_heads,
        kv_lora_rank: geometry.kv_lora_rank,
        qk_nope_head_dim: geometry.qk_nope_head_dim,
        qk_rope_head_dim: geometry.qk_rope_head_dim,
        v_head_dim: geometry.v_head_dim,
        q_head_dim,
        scale,
        rope: YarnRoPE::new(
            args.qk_rope_head_dim,
            args.rope_theta,
            args.scaling_factor(),
            args.original_max_pos(),
            args.beta_fast(),
            args.beta_slow(),
            args.mscale(),
            args.mscale_all_dim(),
        ),
    })
}

fn load_dense_mlp(
    weights: &WeightMap,
    prefix: &str,
    group_size: i32,
    bits: i32,
) -> Result<DenseMLP, String> {
    Ok(DenseMLP {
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

fn load_moe_block(weights: &WeightMap, args: &ModelArgs, prefix: &str) -> Result<MoEBlock, String> {
    let group_size = args.group_size();
    let bits = args.bits();
    let n_routed = args.n_routed_experts.unwrap_or(1);

    let gate_weight = get_weight_copy(weights, &format!("{}.gate.weight", prefix))?;
    // The rows index the experts and add to the bias. A mismatch would abort,
    // or broadcast, at the first forward.
    let gate_shape = mlxcel_core::array_shape(&gate_weight);
    if gate_shape.len() != 2 || usize::try_from(gate_shape[0]) != Ok(n_routed) {
        return Err(format!(
            "{prefix}.gate.weight has shape {gate_shape:?}; expected one row for each of the \
             {n_routed} n_routed_experts"
        ));
    }
    let top_k = args.num_experts_per_tok.unwrap_or(1);
    // `argpartition` throws past the bridge on a pick count out of range.
    if !(1..=n_routed).contains(&top_k) {
        return Err(format!(
            "deepseek_v2 num_experts_per_tok {top_k} must be between 1 and n_routed_experts \
             {n_routed}"
        ));
    }
    let router = DeepSeekV2Router::resolve(
        args.scoring_func.as_deref(),
        args.topk_method.as_deref(),
        args.n_group.unwrap_or(1),
        args.topk_group.unwrap_or(1),
        n_routed,
        top_k,
    )?;
    let bias_name = format!("{prefix}.gate.e_score_correction_bias");
    let gate = match router {
        DeepSeekV2Router::Softmax(selection) => {
            if weights.contains_key(&bias_name) {
                return Err(format!(
                    "{bias_name}: the checkpoint ships a correction bias, but its config \
                     declares the deepseek_v2 softmax router, which has none"
                ));
            }
            MoERouter::Softmax(MoEGate {
                weight: gate_weight,
                top_k,
                selection,
                weights: TopKWeights::deepseek_v2(
                    args.norm_topk_prob,
                    top_k,
                    f64::from(args.routed_scaling_factor),
                ),
            })
        }
        DeepSeekV2Router::CorrectedSigmoid {
            n_group,
            topk_group,
        } => {
            let bias = get_weight_copy(weights, &bias_name)?;
            let shape = mlxcel_core::array_shape(&bias);
            if shape != gate_shape[..1] {
                return Err(format!(
                    "{bias_name} has shape {shape:?}; expected one entry for each of the \
                     {n_routed} n_routed_experts"
                ));
            }
            MoERouter::CorrectedSigmoid(deepseek_v3::MoEGate {
                weight: gate_weight,
                e_score_correction_bias: bias,
                top_k: top_k as i32,
                n_routed_experts: n_routed as i32,
                routed_scaling_factor: args.routed_scaling_factor,
                n_group: n_group as i32,
                topk_group: topk_group as i32,
                norm_topk_prob: args.norm_topk_prob,
            })
        }
    };

    let experts = load_switch_glu(
        weights,
        &format!("{}.switch_mlp", prefix),
        n_routed,
        group_size,
        bits,
    )?;

    let shared_experts = if let Some(n_shared) = args.n_shared_experts {
        let _intermediate_size = args.moe_intermediate_size * n_shared;
        Some(DenseMLP {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.shared_experts.gate_proj", prefix),
                group_size,
                bits,
            )?,
            up_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.shared_experts.up_proj", prefix),
                group_size,
                bits,
            )?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.shared_experts.down_proj", prefix),
                group_size,
                bits,
            )?,
        })
    } else {
        None
    };

    Ok(MoEBlock {
        gate,
        experts,
        shared_experts,
    })
}

fn load_switch_glu(
    weights: &WeightMap,
    prefix: &str,
    num_experts: usize,
    group_size: i32,
    bits: i32,
) -> Result<SwitchGLU, String> {
    Ok(SwitchGLU {
        gate_proj: load_switch_linear(weights, num_experts, prefix, "gate_proj", group_size, bits)?,
        up_proj: load_switch_linear(weights, num_experts, prefix, "up_proj", group_size, bits)?,
        down_proj: load_switch_linear(weights, num_experts, prefix, "down_proj", group_size, bits)?,
    })
}

fn load_switch_linear(
    weights: &WeightMap,
    _num_experts: usize,
    prefix: &str,
    weight_name: &str,
    group_size: i32,
    bits: i32,
) -> Result<SwitchLinear, String> {
    // Load fused 3D tensor directly: [num_experts, out_features, in_features/pack_factor]
    let weight = get_weight_copy(weights, &format!("{}.{}.weight", prefix, weight_name))?;
    let scales_key = format!("{}.{}.scales", prefix, weight_name);
    if weights.contains_key(&scales_key) {
        // Bound the declared pair here, where it is stored: this family-local
        // expert type never reaches `reconcile_quantization_layout` and hands
        // the stored pair to `gather_qmm` (issue #958).
        validate_expert_quantization_params(&format!("{prefix}.{weight_name}"), group_size, bits)?;
        let scales = mlxcel_core::copy(weights.get(&scales_key).unwrap());
        let biases = get_weight_copy(weights, &format!("{}.{}.biases", prefix, weight_name))?;
        // gather_qmm throws on a non-uint32 packed plane (issue #4119).
        crate::models::switch_layers::check_expert_plane_dtypes(
            &format!("{prefix}.{weight_name}"),
            &weight,
            &scales,
            true,
        )?;
        Ok(SwitchLinear::Quantized {
            weight,
            scales,
            biases,
            group_size,
            bits,
        })
    } else {
        crate::models::switch_layers::refuse_cpu_half_expert_plane(
            &format!("{prefix}.{weight_name}"),
            &weight,
        )?;
        Ok(SwitchLinear::Regular { weight })
    }
}

// LanguageModel trait implementation.
impl LanguageModel for DeepSeekV2Model {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        DeepSeekV2Model::forward(self, input_ids, caches, mask)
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
        Some(self.last_row_logits_impl(input_ids, None, caches, mask, last_pos))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        DeepSeekV2Model::make_caches(self)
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
        vec![100001] // <|end▁of▁sentence|>
    }
}

#[cfg(test)]
#[path = "deepseek_v2_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "deepseek_v2_verify_tests.rs"]
mod verify_tests;
