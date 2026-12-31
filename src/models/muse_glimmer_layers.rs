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

#[path = "muse_glimmer_decode_layout.rs"]
mod decode_layout;

use super::muse_glimmer_cache::MuseLayerCache;
use super::muse_glimmer_config::MuseGlimmerTextConfig;
use super::muse_glimmer_kv_modes::rotary_groups_contiguous;
use super::muse_glimmer_numerics::{
    MuseLinear, MuseNumerics, fractional_q4_qdq, fractional_q4_qdq_rotary_halves, swiglu_fp32,
};
use super::speculative_exactness_diag as diag;
use super::speculative_verify_attention::attend_verify_rows;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

/// The stage kind of this family's [`diag::capture`] points (issue #4419).
///
/// Used by: the layer, attention and MLP stages here, and the embedding and
/// head stages of the speculative forward (`muse_glimmer_speculative.rs`).
pub(crate) const KIND: &str = "muse";

/// Widest verify block the row-wise attention serves. Every DFlash width the
/// Glimmer drafters run at (the assistant's 4 rows, DFlash2's default 8 and
/// operator widths to 16) fits; a wider block is a prompt chunk, never a
/// verify, and keeps the fused kernel rather than one attention per row.
const MAX_ROW_WISE_VERIFY: i32 = 32;

pub struct MuseRmsNorm {
    weight: Option<UniquePtr<MlxArray>>,
    eps: f32,
    centered: bool,
    /// Glimmer 1.5: normalize in FP32 (with an FP32 gain) and round the
    /// output once to this dtype. `None` is the 1.0 norm.
    out_dtype: Option<i32>,
}

impl MuseRmsNorm {
    pub fn no_weight(eps: f32) -> Self {
        Self {
            weight: None,
            eps,
            centered: false,
            out_dtype: None,
        }
    }

    pub fn standard(weight: UniquePtr<MlxArray>, eps: f32) -> Self {
        Self {
            weight: Some(weight),
            eps,
            centered: false,
            out_dtype: None,
        }
    }

    pub fn centered(weight: UniquePtr<MlxArray>, eps: f32) -> Self {
        Self {
            weight: Some(weight),
            eps,
            centered: true,
            out_dtype: None,
        }
    }

    /// The 1.0 norm when `out_dtype` is `None`; else the Glimmer 1.5 norm with
    /// the FP32 gain `bf16(bf16(w) + 1)` (or `bf16(w)` uncentered), which
    /// normalizes in FP32 and rounds once to `out_dtype`.
    pub fn with_numerics(
        weight: UniquePtr<MlxArray>,
        eps: f32,
        centered: bool,
        out_dtype: Option<i32>,
    ) -> Self {
        match out_dtype {
            None if centered => Self::centered(weight, eps),
            None => Self::standard(weight, eps),
            Some(dtype) => Self {
                weight: Some(super::muse_glimmer_numerics::fp32_norm_gain(
                    &weight, centered,
                )),
                eps,
                centered: false,
                out_dtype: Some(dtype),
            },
        }
    }

    /// The weightless norm, rounding its FP32 result once to `out_dtype`
    /// when set.
    pub fn no_weight_rounded(eps: f32, out_dtype: Option<i32>) -> Self {
        Self {
            out_dtype,
            ..Self::no_weight(eps)
        }
    }

    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(dtype) = self.out_dtype {
            let x32 = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
            let y = match &self.weight {
                Some(gain) => mlxcel_core::fast_rms_norm(&x32, gain, self.eps),
                None => mlxcel_core::fast_rms_norm_no_weight(&x32, self.eps),
            };
            return mlxcel_core::astype(&y, dtype);
        }
        match (&self.weight, self.centered) {
            (Some(weight), false) => mlxcel_core::fast_rms_norm(x, weight, self.eps),
            (Some(weight), true) => {
                let ones = mlxcel_core::ones(
                    &[mlxcel_core::array_shape(weight)[0]],
                    mlxcel_core::array_dtype(weight),
                );
                let adjusted = mlxcel_core::add(&ones, weight);
                mlxcel_core::fast_rms_norm(x, &adjusted, self.eps)
            }
            (None, _) => mlxcel_core::fast_rms_norm_no_weight(x, self.eps),
        }
    }
}

pub struct MuseGlimmerAttention {
    q_proj: MuseLinear,
    k_proj: MuseLinear,
    v_proj: MuseLinear,
    o_proj: MuseLinear,
    gate_proj: MuseLinear,
    q_norm: MuseRmsNorm,
    k_norm: MuseRmsNorm,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    /// `None` on a NoPE (full-attention) layer.
    rope_theta: Option<f32>,
    /// Position scale for the rotation (`1 / factor` for `linear`, else 1).
    rope_scale: f32,
    /// `llama3` / `yarn` frequency table from `rope_parameters` (#2384).
    rope_freqs: Option<UniquePtr<MlxArray>>,
    /// YaRN attention-magnitude multiplier for Q and K; 1.0 otherwise.
    rope_mscale: f32,
    sliding_window: i32,
    /// Glimmer 1.5: the query scale multiplied into the normed query (rounded
    /// to its dtype) before RoPE; `scale` is then `1 / sqrt(head_dim)`.
    query_prescale: Option<f32>,
    /// Glimmer 1.5 global layers: the K/V fake-quant group size.
    kv_fq4_group_size: Option<i32>,
    /// This layer's index, for the exactness diagnostic's stages.
    layer_idx: usize,
}

impl MuseGlimmerAttention {
    fn forward<C: MuseLayerCache>(
        &self,
        x: &MlxArray,
        cache: &mut C,
        mask: Option<&MlxArray>,
        verify: bool,
    ) -> UniquePtr<MlxArray> {
        // Q, K, V and the output gate read one input; 1.5 quantizes it once.
        let prepared = self.q_proj.prepare_input(x);
        let x = prepared.as_deref().unwrap_or(x);
        let (q, k, v) = self.project(x);
        let attn_out = self.attend(q, k, v, cache, mask, verify);
        self.project_output(&attn_out, x)
    }

    /// [`Self::forward`] for a verify block whose rows hold separate caches
    /// (issue #4260): the projections run once over all rows, and row `r` is
    /// placed, appended and attended on `caches[r]` alone, by the same calls a
    /// `[1, L]` verify of that row makes.
    fn forward_rows<C: MuseLayerCache>(
        &self,
        x: &MlxArray,
        caches: &mut [&mut C],
    ) -> UniquePtr<MlxArray> {
        let prepared = self.q_proj.prepare_input(x);
        let x = prepared.as_deref().unwrap_or(x);
        let (q, k, v) = self.project(x);
        let attended: Vec<UniquePtr<MlxArray>> = caches
            .iter_mut()
            .enumerate()
            .map(|(r, cache)| {
                let r = r as i32;
                let row = |array: &MlxArray| mlxcel_core::utils::slice_axis(array, 0, r, r + 1);
                self.attend(row(&q), row(&k), row(&v), *cache, None, true)
            })
            .collect();
        let refs: Vec<&MlxArray> = attended.iter().map(|a| &**a).collect();
        self.project_output(&mlxcel_core::concatenate_many(&refs, 0), x)
    }

    /// `[B, heads, L, head_dim]` normed Q, K and V of the prepared `[B, L,
    /// hidden]` input, before RoPE.
    fn project(
        &self,
        x: &MlxArray,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let q = self.q_proj.forward_prepared(x);
        let k = self.k_proj.forward_prepared(x);
        let v = self.v_proj.forward_prepared(x);
        diag::capture(self.layer_idx, KIND, "q_proj", &q);
        diag::capture(self.layer_idx, KIND, "k_proj", &k);
        diag::capture(self.layer_idx, KIND, "v_proj", &v);

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);
        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);
        diag::capture(self.layer_idx, KIND, "q_norm", &q);
        diag::capture(self.layer_idx, KIND, "k_norm", &k);
        let q = match self.query_prescale {
            Some(q_scale) => {
                let q32 = mlxcel_core::astype(&q, mlxcel_core::dtype::FLOAT32);
                mlxcel_core::astype(
                    &mlxcel_core::multiply_scalar(&q32, q_scale),
                    mlxcel_core::array_dtype(&q),
                )
            }
            None => q,
        };
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);
        (q, k, v)
    }

    /// Place Q and K at the cache's offset, append K and V and attend.
    /// Returns `[B, heads, L, head_dim]`.
    fn attend<C: MuseLayerCache>(
        &self,
        q: UniquePtr<MlxArray>,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
        cache: &mut C,
        mask: Option<&MlxArray>,
        verify: bool,
    ) -> UniquePtr<MlxArray> {
        let l = mlxcel_core::array_shape(&q)[2];
        let offset = cache.offset();
        let (q, k) = match (self.rope_theta, self.rope_freqs.as_ref()) {
            (None, _) => (q, k),
            (Some(_), Some(freqs)) => {
                let (q, k) = if self.rope_mscale != 1.0 {
                    (
                        mlxcel_core::multiply_scalar(&q, self.rope_mscale),
                        mlxcel_core::multiply_scalar(&k, self.rope_mscale),
                    )
                } else {
                    (q, k)
                };
                (
                    mlxcel_core::fast_rope_with_freqs(
                        &q,
                        self.head_dim,
                        false,
                        self.rope_scale,
                        offset,
                        freqs,
                    ),
                    mlxcel_core::fast_rope_with_freqs(
                        &k,
                        self.head_dim,
                        false,
                        self.rope_scale,
                        offset,
                        freqs,
                    ),
                )
            }
            (Some(theta), None) => (
                mlxcel_core::fast_rope(&q, self.head_dim, false, theta, self.rope_scale, offset),
                mlxcel_core::fast_rope(&k, self.head_dim, false, theta, self.rope_scale, offset),
            ),
        };

        let (q, k, v) = match (self.kv_fq4_group_size, cache.stores_q4()) {
            // The cache stores the reference's 4-bit K/V codes itself (issue
            // #4134), so the round trip happens there. K's groups follow the
            // reference's interleaved rows: Q and K take the same permutation,
            // which leaves every Q.K dot product unchanged.
            (Some(group), true) => (
                rotary_groups_contiguous(&q, group),
                rotary_groups_contiguous(&k, group),
                v,
            ),
            // K groups as the reference's interleaved Q/K rows do.
            (Some(group), false) => (
                q,
                fractional_q4_qdq_rotary_halves(&k, group),
                fractional_q4_qdq(&v, group),
            ),
            (None, _) => (q, k, v),
        };
        let q4 = cache.stores_q4();
        match cache.in_place_kv(l).filter(|_| mask.is_none()) {
            Some(kv) => kv.update_and_q4_attention(&q, k, v, self.scale),
            None => {
                let out = self.fetch_and_attend(&q, k, v, cache, mask, verify);
                if q4 && l > mlxcel_core::cache::Q4_ATTENTION_MAX_QUERY {
                    // A Q4 prefill chunk attends over a dequantized copy of
                    // the window. Lazily, the copies of every global layer
                    // are in flight together (1.7 GB at 128k tokens on 1.0,
                    // more than the 4-bit rows save), so finish this layer's
                    // attention before the next one is built. One sync per
                    // global layer per chunk is noise next to the chunk.
                    mlxcel_core::eval(&out);
                }
                out
            }
        }
    }

    /// Gate the attention output by the prepared input `x` and project it.
    fn project_output(&self, attn_out: &MlxArray, x: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let attn_out = mlxcel_core::transpose_axes(attn_out, &[0, 2, 1, 3]);
        diag::capture(self.layer_idx, KIND, "sdpa", &attn_out);
        let gate = self.gate_proj.forward_prepared(x);
        diag::capture(self.layer_idx, KIND, "attn gate_proj", &gate);
        let gate = mlxcel_core::reshape(&gate, &[b, l, self.num_heads, self.head_dim]);
        let gate = mlxcel_core::sigmoid(&gate);
        let attn_out = mlxcel_core::multiply(&attn_out, &gate);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);
        diag::capture(self.layer_idx, KIND, "gated attention", &attn_out);
        let out = self.o_proj.forward(&attn_out);
        diag::capture(self.layer_idx, KIND, "o_proj", &out);
        out
    }

    /// Append to the cache, fetch its window and run the fused SDPA: causal
    /// (windowed on a sliding layer) without a mask, the masked kernel with
    /// one. A speculative verify block (`verify`, no mask) instead attends
    /// row by row through
    /// [`attend_verify_rows`], each row over exactly the keys, in exactly
    /// the physical order, its single-token decode step reduces over, so the
    /// block's logits equal the decode chain's byte for byte (issue #4172).
    fn fetch_and_attend<C: MuseLayerCache>(
        &self,
        q: &MlxArray,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
        cache: &mut C,
        mask: Option<&MlxArray>,
        verify: bool,
    ) -> UniquePtr<MlxArray> {
        let ring_cursor = cache.speculative_ring_cursor();
        let (cache_k, cache_v) = cache.update_and_fetch(k, v);
        let query_len = mlxcel_core::array_shape(q)[2];
        // One row counts too: a classic step on armed caches (the B = 1
        // loop's budget fallback) must reduce over the decode ring's order
        // once the window has wrapped; `attend_verify_rows` keeps the fused
        // dispatch for a single row everywhere else.
        if verify && mask.is_none() && (1..=MAX_ROW_WISE_VERIFY).contains(&query_len) {
            if !mlxcel_core::row_invariant::long_context_decode_reproducible()
                && let Some(layout) = cache.decode_capacities()
                && let Some(rows) = decode_layout::attend(
                    q,
                    &cache_k,
                    &cache_v,
                    self.scale,
                    self.sliding_window,
                    ring_cursor,
                    layout,
                )
            {
                return rows;
            }
            if let Some(rows) = attend_verify_rows(
                q,
                &cache_k,
                &cache_v,
                self.scale,
                self.sliding_window,
                ring_cursor,
            ) {
                return rows;
            }
        }
        if mask.is_none() {
            mlxcel_core::causal_attention(
                q,
                &cache_k,
                &cache_v,
                self.scale,
                0.0,
                self.sliding_window,
            )
        } else {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            // SAFETY: q/cache_k/cache_v are MLX arrays with compatible
            // attention shapes, and mask_ptr is either null or points to the
            // mask borrowed for the duration of this call.
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    q,
                    &cache_k,
                    &cache_v,
                    self.scale,
                    mask_ptr,
                    0.0,
                    self.sliding_window,
                )
            }
        }
    }

    fn from_weights(
        weights: &WeightMap,
        config: &MuseGlimmerTextConfig,
        layer_idx: usize,
        prefix: &str,
        sliding_cache_window: i32,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();
        let numerics = config.numerics;
        let sliding = config.is_sliding_layer(layer_idx);
        let rope = config.rope_scaling_kind_for_layer(layer_idx);
        let rope_theta = config
            .rope_theta_for_layer(layer_idx)
            .map(crate::models::rope_overrides::resolve_base);
        let rope_scale = rope.as_ref().map_or(1.0, |kind| kind.scale());
        let rope_mscale = rope.as_ref().map_or(1.0, |kind| kind.attn_scale());
        let rope_freqs = match rope {
            Some(
                crate::models::rope_utils::RopeScalingKind::Llama3 { freqs }
                | crate::models::rope_utils::RopeScalingKind::Yarn { freqs, .. },
            ) => Some(freqs),
            _ => None,
        };
        Ok(Self {
            q_proj: MuseLinear::from_weights(
                weights,
                &format!("{prefix}.q_proj"),
                group_size,
                bits,
                numerics,
            )?,
            k_proj: MuseLinear::from_weights(
                weights,
                &format!("{prefix}.k_proj"),
                group_size,
                bits,
                numerics,
            )?,
            v_proj: MuseLinear::from_weights(
                weights,
                &format!("{prefix}.v_proj"),
                group_size,
                bits,
                numerics,
            )?,
            o_proj: MuseLinear::from_weights(
                weights,
                &format!("{prefix}.o_proj"),
                group_size,
                bits,
                numerics,
            )?,
            gate_proj: MuseLinear::from_weights(
                weights,
                &format!("{prefix}.gate_proj"),
                group_size,
                bits,
                numerics,
            )?,
            q_norm: MuseRmsNorm::no_weight(config.rms_norm_eps),
            k_norm: MuseRmsNorm::no_weight(config.rms_norm_eps),
            num_heads: config.num_attention_heads as i32,
            num_kv_heads: config.num_key_value_heads as i32,
            head_dim: config.head_dim as i32,
            scale: if numerics.query_prescale {
                (config.head_dim as f32).powf(-0.5)
            } else {
                (config.head_dim as f32).powf(-0.5) * config.qk_scale_factor
            },
            rope_theta,
            rope_scale,
            rope_freqs,
            rope_mscale,
            sliding_window: if sliding { sliding_cache_window } else { 0 },
            query_prescale: numerics.query_prescale.then_some(config.qk_scale_factor),
            kv_fq4_group_size: numerics.kv_fq4_group_for_layer(sliding),
            layer_idx,
        })
    }
}

pub struct MuseGlimmerMlp {
    gate_proj: MuseLinear,
    up_proj: MuseLinear,
    down_proj: MuseLinear,
    swiglu_fp32: bool,
    /// This layer's index, for the exactness diagnostic's stages.
    layer_idx: usize,
}

impl MuseGlimmerMlp {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let prepared = self.gate_proj.prepare_input(x);
        let x = prepared.as_deref().unwrap_or(x);
        let gate = self.gate_proj.forward_prepared(x);
        let up = self.up_proj.forward_prepared(x);
        diag::capture(self.layer_idx, KIND, "mlp gate_proj", &gate);
        diag::capture(self.layer_idx, KIND, "mlp up_proj", &up);
        let activated = if self.swiglu_fp32 {
            swiglu_fp32(&gate, &up)
        } else {
            mlxcel_core::compiled_swiglu_activation(&gate, &up)
        };
        diag::capture(self.layer_idx, KIND, "swiglu", &activated);
        let out = self.down_proj.forward(&activated);
        diag::capture(self.layer_idx, KIND, "mlp down_proj", &out);
        out
    }

    fn from_weights(
        weights: &WeightMap,
        config: &MuseGlimmerTextConfig,
        layer_idx: usize,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();
        Ok(Self {
            layer_idx,
            gate_proj: MuseLinear::from_weights(
                weights,
                &format!("{prefix}.gate_proj"),
                group_size,
                bits,
                config.numerics,
            )?,
            up_proj: MuseLinear::from_weights(
                weights,
                &format!("{prefix}.up_proj"),
                group_size,
                bits,
                config.numerics,
            )?,
            down_proj: MuseLinear::from_weights(
                weights,
                &format!("{prefix}.down_proj"),
                group_size,
                bits,
                config.numerics,
            )?,
            swiglu_fp32: config.numerics.swiglu_fp32,
        })
    }
}

pub struct MuseGlimmerDecoderLayer {
    self_attn: MuseGlimmerAttention,
    mlp: MuseGlimmerMlp,
    input_layernorm: MuseRmsNorm,
    post_attention_layernorm: MuseRmsNorm,
    pre_feedforward_layernorm: MuseRmsNorm,
    post_feedforward_layernorm: MuseRmsNorm,
    pub(crate) use_sliding: bool,
    /// This layer's index, for the exactness diagnostic's stages.
    layer_idx: usize,
}

impl MuseGlimmerDecoderLayer {
    pub(crate) fn forward<C: MuseLayerCache>(
        &self,
        x: &MlxArray,
        cache: &mut C,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_verify(x, cache, mask, false)
    }

    /// [`Self::forward`], with `verify` set for a DFlash verify block: the
    /// attention step then runs each query row as its own decode-shaped
    /// attention (issue #4172). Prefill and decode pass `false`.
    pub(crate) fn forward_with_verify<C: MuseLayerCache>(
        &self,
        x: &MlxArray,
        cache: &mut C,
        mask: Option<&MlxArray>,
        verify: bool,
    ) -> UniquePtr<MlxArray> {
        self.forward_around(x, |h| self.self_attn.forward(h, cache, mask, verify))
    }

    /// The verify block of [`Self::forward_with_verify`] over rows that hold
    /// separate caches (issue #4260).
    pub(crate) fn forward_verify_rows<C: MuseLayerCache>(
        &self,
        x: &MlxArray,
        caches: &mut [&mut C],
    ) -> UniquePtr<MlxArray> {
        self.forward_around(x, |h| self.self_attn.forward_rows(h, caches))
    }

    fn forward_around(
        &self,
        x: &MlxArray,
        attention: impl FnOnce(&MlxArray) -> UniquePtr<MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let layer = self.layer_idx;
        let residual = mlxcel_core::copy(x);
        let h = self.input_layernorm.forward(x);
        diag::capture(layer, KIND, "input_norm", &h);
        let h = attention(&h);
        let h = self.post_attention_layernorm.forward(&h);
        diag::capture(layer, KIND, "post_attention_norm", &h);
        let h = mlxcel_core::add(&residual, &h);

        let residual = mlxcel_core::copy(&h);
        let h = self.pre_feedforward_layernorm.forward(&h);
        diag::capture(layer, KIND, "pre_feedforward_norm", &h);
        let h = self.mlp.forward(&h);
        let h = self.post_feedforward_layernorm.forward(&h);
        diag::capture(layer, KIND, "post_feedforward_norm", &h);
        let out = mlxcel_core::add(&residual, &h);
        diag::capture(layer, KIND, "layer output", &out);
        out
    }

    pub fn from_weights(
        weights: &WeightMap,
        config: &MuseGlimmerTextConfig,
        layer_idx: usize,
        model_prefix: &str,
        load_weight: impl Fn(&WeightMap, &str) -> Result<UniquePtr<MlxArray>, String>,
        sliding_cache_window: i32,
    ) -> Result<Self, String> {
        let prefix = format!("{model_prefix}.layers.{layer_idx}");
        let self_attn = MuseGlimmerAttention::from_weights(
            weights,
            config,
            layer_idx,
            &format!("{prefix}.self_attn"),
            sliding_cache_window,
        )?;
        let mlp =
            MuseGlimmerMlp::from_weights(weights, config, layer_idx, &format!("{prefix}.mlp"))?;
        let load = |suffix: &str| load_weight(weights, &format!("{prefix}.{suffix}.weight"));
        let numerics: MuseNumerics = config.numerics;
        let (pre, post) = (numerics.pre_norm_dtype(), numerics.post_norm_dtype());
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm: MuseRmsNorm::with_numerics(
                load("input_layernorm")?,
                config.rms_norm_eps,
                true,
                pre,
            ),
            post_attention_layernorm: MuseRmsNorm::with_numerics(
                load("post_attention_layernorm")?,
                config.post_norm_eps,
                true,
                post,
            ),
            pre_feedforward_layernorm: MuseRmsNorm::with_numerics(
                load("pre_feedforward_layernorm")?,
                config.rms_norm_eps,
                true,
                pre,
            ),
            post_feedforward_layernorm: MuseRmsNorm::with_numerics(
                load("post_feedforward_layernorm")?,
                config.post_norm_eps,
                true,
                post,
            ),
            use_sliding: config.is_sliding_layer(layer_idx),
            layer_idx,
        })
    }
}
