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

//! Frozen oracle for the bailing MLA parity tests (#3782).
//!
//! [`OracleMla::forward`] is the MLA forward exactly as `bailing_hybrid`'s
//! `MultiLatentAttention` and `bailing_moe_v3`'s `GatedMlaAttention` computed it
//! before the two were folded into one shared core: the same layer types, the
//! same op sequence, the same casts. Both families' parity tests run their real
//! attention module and this oracle on identical weights and inputs, a prefill
//! followed by two cached decode steps, and require the outputs to match bit
//! for bit. Running it against the same layer types (rather than a recorded
//! fixture) keeps the check exact on every backend CI uses.
//!
//! Do not "fix" this file to follow a deliberate change in the shared core:
//! change the parity expectation in the same commit and say why.

use mlxcel_core::layers::{KVCache, MultiLinear, RMSNorm, UnifiedLinear};
use mlxcel_core::utils::slice_axis;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::mla_rope::MlaRope;

/// The dimensions and flags one MLA layer is built with.
#[derive(Debug, Clone)]
pub(crate) struct OracleConfig {
    pub hidden: i32,
    pub heads: i32,
    pub q_lora_rank: Option<i32>,
    pub qk_nope_head_dim: i32,
    pub qk_rope_head_dim: i32,
    pub v_head_dim: i32,
    pub kv_lora_rank: i32,
    pub scale: f32,
    pub eps: f32,
    pub group_size: i32,
    pub bits: i32,
    pub rope_traditional: bool,
    /// `bailing_moe_v3`'s per-head `sigmoid(g_proj(x))` output gate.
    pub gated: bool,
}

/// Deterministic pseudo-random values in `[-scale, scale)` from `seed`.
pub(crate) fn seeded(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9).wrapping_add(0x7F4A_7C15);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0 * scale
        })
        .collect()
}

fn seeded_array(shape: &[i32], seed: u32, scale: f32) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    mlxcel_core::from_slice_f32(&seeded(n as usize, seed, scale), shape)
}

/// Insert a fixed-seed MLA layer at `prefix`: either query form, the
/// pre-split `embed_q` / `unembed_out` planes, `dense`, and `g_proj` when
/// `cfg.gated`. Norm weights are random too, so a dropped norm shows.
pub(crate) fn insert_weights(w: &mut WeightMap, prefix: &str, cfg: &OracleConfig, seed: u32) {
    let (h, heads) = (cfg.hidden, cfg.heads);
    let (nope, rope, v, kv) = (
        cfg.qk_nope_head_dim,
        cfg.qk_rope_head_dim,
        cfg.v_head_dim,
        cfg.kv_lora_rank,
    );
    let mut put = |name: &str, shape: &[i32], salt: u32, scale: f32| {
        w.insert(
            format!("{prefix}.{name}"),
            seeded_array(shape, seed.wrapping_add(salt), scale),
        );
    };
    match cfg.q_lora_rank {
        Some(rank) => {
            put("q_a_proj.weight", &[rank, h], 1, 0.5);
            put("q_a_layernorm.weight", &[rank], 2, 1.0);
            put("q_b_proj.weight", &[heads * (nope + rope), rank], 3, 0.5);
        }
        None => put("q_proj.weight", &[heads * (nope + rope), h], 4, 0.5),
    }
    put("kv_a_proj_with_mqa.weight", &[kv + rope, h], 5, 0.5);
    put("kv_a_layernorm.weight", &[kv], 6, 1.0);
    put("embed_q.weight", &[heads, kv, nope], 7, 0.5);
    put("unembed_out.weight", &[heads, v, kv], 8, 0.5);
    put("dense.weight", &[h, heads * v], 9, 0.5);
    if cfg.gated {
        put("g_proj.weight", &[heads, h], 10, 1.0);
    }
}

/// The pre-#3782 MLA layer, field for field.
pub(crate) struct OracleMla {
    q_proj: Option<UnifiedLinear>,
    q_a_proj: Option<UnifiedLinear>,
    q_a_layernorm: Option<RMSNorm>,
    q_b_proj: Option<UnifiedLinear>,
    kv_a_proj_with_mqa: UnifiedLinear,
    kv_a_layernorm: RMSNorm,
    embed_q: MultiLinear,
    unembed_out: MultiLinear,
    g_proj: Option<UnifiedLinear>,
    dense: UnifiedLinear,
    cfg: OracleConfig,
    rope: MlaRope,
}

impl OracleMla {
    pub(crate) fn from_weights(
        w: &WeightMap,
        prefix: &str,
        cfg: &OracleConfig,
        rope: MlaRope,
    ) -> Self {
        let linear = |name: &str| {
            UnifiedLinear::from_weights(w, &format!("{prefix}.{name}"), cfg.group_size, cfg.bits)
                .expect("oracle linear")
        };
        let norm = |name: &str| {
            let weight = w
                .get(&format!("{prefix}.{name}.weight"))
                .expect("oracle norm");
            RMSNorm::new(mlxcel_core::copy(weight), cfg.eps)
        };
        let multi = |name: &str| {
            MultiLinear::from_weights(w, &format!("{prefix}.{name}"), cfg.group_size, cfg.bits)
                .expect("oracle multi-linear")
        };
        let lora = cfg.q_lora_rank.is_some();
        Self {
            q_proj: (!lora).then(|| linear("q_proj")),
            q_a_proj: lora.then(|| linear("q_a_proj")),
            q_a_layernorm: lora.then(|| norm("q_a_layernorm")),
            q_b_proj: lora.then(|| linear("q_b_proj")),
            kv_a_proj_with_mqa: linear("kv_a_proj_with_mqa"),
            kv_a_layernorm: norm("kv_a_layernorm"),
            embed_q: multi("embed_q"),
            unembed_out: multi("unembed_out"),
            g_proj: cfg.gated.then(|| linear("g_proj")),
            dense: linear("dense"),
            cfg: cfg.clone(),
            rope,
        }
    }

    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let c = &self.cfg;
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let q = match (
            &self.q_proj,
            &self.q_a_proj,
            &self.q_a_layernorm,
            &self.q_b_proj,
        ) {
            (Some(q_proj), _, _, _) => q_proj.forward(x),
            (None, Some(q_a), Some(norm), Some(q_b)) => q_b.forward(&norm.forward(&q_a.forward(x))),
            _ => unreachable!("one query projection form is built"),
        };
        let q_head_dim = c.qk_nope_head_dim + c.qk_rope_head_dim;
        let q = mlxcel_core::reshape(&q, &[b, l, c.heads, q_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let q_nope = slice_axis(&q, -1, 0, c.qk_nope_head_dim);
        let q_pe = slice_axis(&q, -1, c.qk_nope_head_dim, -1);

        let compressed = self.kv_a_proj_with_mqa.forward(x);
        let latent = slice_axis(&compressed, -1, 0, c.kv_lora_rank);
        let k_pe = slice_axis(&compressed, -1, c.kv_lora_rank, -1);
        let k_pe = mlxcel_core::reshape(&k_pe, &[b, l, 1, c.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);
        let kv_latent = self.kv_a_layernorm.forward(&latent);

        let offset = cache.offset;
        let q_pe = self.rope.apply(&q_pe, c.rope_traditional, offset);
        let k_pe = self.rope.apply(&k_pe, c.rope_traditional, offset);

        let kv_latent = mlxcel_core::expand_dims(&kv_latent, 1);
        let (kv_latent, k_pe) = cache.update_and_fetch(kv_latent, k_pe);

        let folded_mask = || match mask {
            Some(mask) => mlxcel_core::mla::FoldedMask::Array(mask),
            None => mlxcel_core::mla::FoldedMask::Causal,
        };
        let output = if l == 1 {
            let q_latent = self.embed_q.forward(&q_nope);
            let folded = mlxcel_core::mla::rope_folded_attention(
                &q_latent,
                &q_pe,
                &kv_latent,
                &k_pe,
                &kv_latent,
                c.scale,
                folded_mask(),
            );
            self.unembed_out.forward(&folded)
        } else {
            let k = self.embed_q.forward_no_transpose(&kv_latent);
            let v = self.unembed_out.forward(&kv_latent);
            mlxcel_core::mla::rope_folded_attention(
                &q_nope,
                &q_pe,
                &k,
                &k_pe,
                &v,
                c.scale,
                folded_mask(),
            )
        };
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = match &self.g_proj {
            Some(g_proj) => {
                let dtype = mlxcel_core::array_dtype(&output);
                let gate = mlxcel_core::sigmoid(&mlxcel_core::astype(
                    &g_proj.forward(x),
                    mlxcel_core::dtype::FLOAT32,
                ));
                let gate = if mlxcel_core::array_dtype(&gate) == dtype {
                    mlxcel_core::copy(&gate)
                } else {
                    mlxcel_core::astype(&gate, dtype)
                };
                mlxcel_core::multiply(&output, &mlxcel_core::expand_dims(&gate, -1))
            }
            None => output,
        };
        let output = mlxcel_core::reshape(&output, &[b, l, c.heads * c.v_head_dim]);
        self.dense.forward(&output)
    }
}

/// The f32 values of `x`, flattened.
pub(crate) fn values(x: &MlxArray) -> Vec<f32> {
    let n: i32 = mlxcel_core::array_shape(x).iter().product();
    let flat = mlxcel_core::reshape(&mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32), &[n]);
    mlxcel_core::utils::array_to_vec_f32(&flat)
}

/// A three-token prefill then two single-token decode steps on a fresh cache,
/// each step's output flattened. `prefill_mask` is handed to the prefill only;
/// decode steps pass `None`, as the decoders do.
pub(crate) fn run_steps(
    hidden: i32,
    prefill_mask: Option<&MlxArray>,
    mut forward: impl FnMut(&MlxArray, &mut KVCache, Option<&MlxArray>) -> UniquePtr<MlxArray>,
) -> Vec<Vec<f32>> {
    let mut cache = KVCache::new();
    let prefill =
        mlxcel_core::from_slice_f32(&seeded(3 * hidden as usize, 901, 1.0), &[1, 3, hidden]);
    let mut out = vec![values(&forward(&prefill, &mut cache, prefill_mask))];
    for step in 0..2u32 {
        let x =
            mlxcel_core::from_slice_f32(&seeded(hidden as usize, 902 + step, 1.0), &[1, 1, hidden]);
        out.push(values(&forward(&x, &mut cache, None)));
    }
    out
}

/// Require `actual` and `expected` to agree bit for bit (`max_abs_diff == 0`
/// and identical f32 bit patterns), step by step.
pub(crate) fn assert_bit_identical(actual: &[Vec<f32>], expected: &[Vec<f32>], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: step count");
    for (step, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.len(), e.len(), "{what} step {step}: length");
        assert!(
            a.iter().all(|v| v.is_finite()),
            "{what} step {step}: non-finite output"
        );
        let max_abs_diff = a
            .iter()
            .zip(e)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let bits_equal = a.iter().zip(e).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(
            max_abs_diff == 0.0 && bits_equal,
            "{what} step {step}: max_abs_diff {max_abs_diff}, not bit-identical to the pre-refactor MLA"
        );
    }
}
