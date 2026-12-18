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

//! The absorbed multi-latent attention shared by the bailing families.
//!
//! `bailing_hybrid`'s `MultiLatentAttention` (Ling-2.6-flash) and
//! `bailing_moe_v3`'s `GatedMlaAttention` (Ling-3.x) are one layer with three
//! knobs, carried by [`MlaSpec`] and the forward's arguments:
//!
//! - the RoPE pair layout (`rope_traditional`, from `rope_interleave`);
//! - the mask source: a caller mask ([`FoldedMask::Array`]) or the layer's own
//!   bottom-right causal mode ([`FoldedMask::Causal`]);
//! - an optional per-head output gate, `out *= sigmoid(g_proj(x).astype(f32))
//!   .astype(dtype)[..., None]` before `dense` (Ling-3.x only).
//!
//! The math is DeepSeek-V3's absorbed MLA: a single query moves into latent
//! space and the latent serves as both K and V; a multi-token step
//! materializes the per-head K and V once, which is cheaper than absorbing
//! every query row. The cache is a plain [`KVCache`] holding `(kv_latent [B, 1,
//! L, kv_lora_rank], k_pe [B, 1, L, rope])`.
//!
//! Used by: `bailing_hybrid::MultiLatentAttention`,
//! `bailing_moe_v3::GatedMlaAttention`.

use mlxcel_core::layers::{KVCache, MlaPlaneDims, MultiLinear, RMSNorm, UnifiedLinear};
use mlxcel_core::mla::FoldedMask;
use mlxcel_core::utils::{PrefillAttention, slice_axis};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use crate::models::mla_rope::MlaRope;

/// Shapes, quantization and flags of one MLA layer, read from a family's
/// `ModelArgs`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MlaSpec {
    pub num_heads: usize,
    /// `Some` selects `q_a_proj` + `q_a_layernorm` + `q_b_proj`, `None` a
    /// direct `q_proj`.
    pub q_lora_rank: Option<usize>,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub kv_lora_rank: usize,
    pub scale: f32,
    pub rms_norm_eps: f32,
    pub group_size: i32,
    pub bits: i32,
    /// RoPE rotates consecutive pairs (`traditional = true`).
    pub rope_traditional: bool,
    /// Load `g_proj` and gate each head's output before `dense`.
    pub output_gate: bool,
}

/// The query projection, in exactly one of the two checkpoint forms.
enum QueryProjection {
    Direct(UnifiedLinear),
    LowRank {
        q_a_proj: UnifiedLinear,
        q_a_layernorm: RMSNorm,
        q_b_proj: UnifiedLinear,
    },
}

impl QueryProjection {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Direct(q_proj) => q_proj.forward(x),
            Self::LowRank {
                q_a_proj,
                q_a_layernorm,
                q_b_proj,
            } => q_b_proj.forward(&q_a_layernorm.forward(&q_a_proj.forward(x))),
        }
    }
}

/// `sigmoid(gate)` computed in float32 and returned in `dtype`, upstream's
/// `mx.sigmoid(gate.astype(mx.float32)).astype(dtype)`, without a copy-cast
/// when the result already has `dtype`. The cast is explicit because mlxcel's
/// CUDA build types bf16 with f32 as bf16. Also used by `bailing_moe_v3`'s KDA
/// output gate.
pub(crate) fn sigmoid_f32_as(gate: &MlxArray, target: i32) -> UniquePtr<MlxArray> {
    let gate = mlxcel_core::sigmoid(&mlxcel_core::astype(gate, dtype::FLOAT32));
    if mlxcel_core::array_dtype(&gate) == target {
        mlxcel_core::copy(&gate)
    } else {
        mlxcel_core::astype(&gate, target)
    }
}

/// One bailing MLA layer: the shared fields, loading and forward.
pub(crate) struct BailingMla {
    query: QueryProjection,
    kv_a_proj_with_mqa: UnifiedLinear,
    kv_a_layernorm: RMSNorm,
    embed_q: MultiLinear,
    unembed_out: MultiLinear,
    g_proj: Option<UnifiedLinear>,
    dense: UnifiedLinear,
    num_heads: i32,
    q_head_dim: i32,
    qk_rope_head_dim: i32,
    qk_nope_head_dim: i32,
    v_head_dim: i32,
    kv_lora_rank: i32,
    scale: f32,
    rope_traditional: bool,
    rope: MlaRope,
}

fn rms_norm(weights: &WeightMap, key: &str, eps: f32) -> Result<RMSNorm, String> {
    let weight = weights
        .get(key)
        .ok_or_else(|| format!("Weight not found: {key}"))?;
    Ok(RMSNorm::new(mlxcel_core::copy(weight), eps))
}

impl BailingMla {
    /// Load the layer under `prefix`. `embed_pair` yields the absorbed
    /// `(embed_q, unembed_out)` planes, which is where the families differ:
    /// `bailing_hybrid` also splits a raw `kv_b_proj`, `bailing_moe_v3` reads
    /// only the pre-split planes its sanitize produced.
    pub(crate) fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        spec: &MlaSpec,
        rope: MlaRope,
        embed_pair: impl FnOnce() -> Result<(MultiLinear, MultiLinear), String>,
    ) -> Result<Self, String> {
        let linear = |name: &str| {
            UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.{name}"),
                spec.group_size,
                spec.bits,
            )
        };
        let query = match spec.q_lora_rank {
            None => QueryProjection::Direct(linear("q_proj")?),
            Some(_) => QueryProjection::LowRank {
                q_a_proj: linear("q_a_proj")?,
                q_a_layernorm: rms_norm(
                    weights,
                    &format!("{prefix}.q_a_layernorm.weight"),
                    spec.rms_norm_eps,
                )?,
                q_b_proj: linear("q_b_proj")?,
            },
        };
        let kv_a_proj_with_mqa = linear("kv_a_proj_with_mqa")?;
        let kv_a_layernorm = rms_norm(
            weights,
            &format!("{prefix}.kv_a_layernorm.weight"),
            spec.rms_norm_eps,
        )?;
        let (embed_q, unembed_out) = embed_pair()?;
        // Whichever way the pair was built (loaded planes or a split
        // `kv_b_proj`), it must be the shape this layer's forward uses it at
        // (issue #4115).
        MultiLinear::check_mla_pair(
            &embed_q,
            &unembed_out,
            prefix,
            MlaPlaneDims {
                heads: spec.num_heads,
                kv_lora_rank: spec.kv_lora_rank,
                qk_nope: spec.qk_nope_head_dim,
                v_head: spec.v_head_dim,
            },
        )?;
        let g_proj = if spec.output_gate {
            Some(linear("g_proj")?)
        } else {
            None
        };
        let dense = linear("dense")?;
        Ok(Self {
            query,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            embed_q,
            unembed_out,
            g_proj,
            dense,
            num_heads: spec.num_heads as i32,
            q_head_dim: (spec.qk_nope_head_dim + spec.qk_rope_head_dim) as i32,
            qk_rope_head_dim: spec.qk_rope_head_dim as i32,
            qk_nope_head_dim: spec.qk_nope_head_dim as i32,
            v_head_dim: spec.v_head_dim as i32,
            kv_lora_rank: spec.kv_lora_rank as i32,
            scale: spec.scale,
            rope_traditional: spec.rope_traditional,
            rope,
        })
    }

    /// The layer's attention shape as the prefill planner sees it: `H` query
    /// heads over one shared latent head, `nope + rope` wide, whose values are
    /// the `kv_lora_rank`-wide latent.
    pub(crate) fn prefill_attention(&self) -> PrefillAttention {
        PrefillAttention::new(self.num_heads as usize, 1, self.q_head_dim as usize)
            .with_value_dim(self.kv_lora_rank as usize)
    }

    /// The per-head `[B, L, H, v_head_dim]` attention output, before the gate
    /// and `dense`.
    pub(crate) fn attend(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: FoldedMask<'_>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let q = self.query.forward(x);
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.q_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let q_nope = slice_axis(&q, -1, 0, self.qk_nope_head_dim);
        let q_pe = slice_axis(&q, -1, self.qk_nope_head_dim, -1);

        let compressed = self.kv_a_proj_with_mqa.forward(x);
        let latent = slice_axis(&compressed, -1, 0, self.kv_lora_rank);
        let k_pe = slice_axis(&compressed, -1, self.kv_lora_rank, -1);
        let k_pe = mlxcel_core::reshape(&k_pe, &[b, l, 1, self.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);
        let kv_latent = self.kv_a_layernorm.forward(&latent);

        let offset = cache.offset;
        let q_pe = self.rope.apply(&q_pe, self.rope_traditional, offset);
        let k_pe = self.rope.apply(&k_pe, self.rope_traditional, offset);

        let kv_latent = mlxcel_core::expand_dims(&kv_latent, 1);
        let (kv_latent, k_pe) = cache.update_and_fetch(kv_latent, k_pe);

        let output = if l == 1 {
            let q_latent = self.embed_q.forward(&q_nope);
            let folded = mlxcel_core::mla::rope_folded_attention(
                &q_latent, &q_pe, &kv_latent, &k_pe, &kv_latent, self.scale, mask,
            );
            self.unembed_out.forward(&folded)
        } else {
            let k = self.embed_q.forward_no_transpose(&kv_latent);
            let v = self.unembed_out.forward(&kv_latent);
            mlxcel_core::mla::rope_folded_attention(&q_nope, &q_pe, &k, &k_pe, &v, self.scale, mask)
        };
        mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3])
    }

    /// The full layer: [`Self::attend`], the optional per-head gate, `dense`.
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: FoldedMask<'_>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let output = self.attend(x, cache, mask);
        let output = match &self.g_proj {
            Some(g_proj) => {
                let gate = sigmoid_f32_as(&g_proj.forward(x), mlxcel_core::array_dtype(&output));
                mlxcel_core::multiply(&output, &mlxcel_core::expand_dims(&gate, -1))
            }
            None => output,
        };
        let output = mlxcel_core::reshape(
            &output,
            &[shape[0], shape[1], self.num_heads * self.v_head_dim],
        );
        self.dense.forward(&output)
    }
}
