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

//! Backend-neutral RoPE scaling arithmetic: the YaRN divisor table and
//! attention factor, and the LongRoPE (SuScaled) divisor table and default
//! attention scale.
//!
//! The functions here hold no MLX arrays, so the MLX model crate and the
//! OpenXLA emitter build their tables from one derivation (#4195). The MLX
//! side wraps the returned values in arrays for `fast_rope_with_freqs`
//! (`models::rope_utils::yarn_rope_setup`, `models::phi3::SuRopeTable`); the
//! OpenXLA side takes their reciprocals as `inv_freq` and bakes cos/sin tables
//! (`mlxcel_xla::emitter::rope`).
//!
//! Every table is a *divisor* table, the value `mx.fast.rope(freqs=...)`
//! divides a position by: entry `i` of `inv_freq` is `1 / divisor[i]`.

/// YaRN's attention-magnitude helper: `0.1 * mscale * ln(scale) + 1`, and `1`
/// at or below unit scale.
///
/// The same function serves as numerator and denominator of the DeepSeek-style
/// `mscale / mscale_all_dim` correction; with the defaults (`mscale = 1`,
/// `mscale_all_dim = 0`) it reduces to YaRN's own `sqrt(t) = 0.1 ln(s) + 1`.
/// Mirrors transformers' `get_mscale` in `_compute_yarn_parameters` and
/// b10621's `get_mscale`
/// ([`src/llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/c1d0e7a004015f23bc0233470b747b596f29b264/src/llama-context.cpp)).
pub fn yarn_get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

/// transformers' `_compute_yarn_parameters` attention factor: a declared
/// `attention_factor` wins; otherwise the `mscale` / `mscale_all_dim` ratio
/// when both are set and non-zero; otherwise `0.1 * ln(factor) + 1`.
///
/// This is the value transformers multiplies cos and sin by. It differs from
/// mlx-lm's `YarnRoPE` multiplier (which ignores a declared `attention_factor`
/// and honors a lone `mscale`) only on configs that declare one of those keys.
///
/// Used by: Arcee (`models::arcee`), the OpenXLA emitter's YaRN RoPE.
pub fn transformers_yarn_attention_factor(
    factor: f32,
    attention_factor: Option<f32>,
    mscale: Option<f32>,
    mscale_all_dim: Option<f32>,
) -> f32 {
    if let Some(declared) = attention_factor {
        return declared;
    }
    match (mscale, mscale_all_dim) {
        (Some(m), Some(all)) if m != 0.0 && all != 0.0 => {
            yarn_get_mscale(factor, m) / yarn_get_mscale(factor, all)
        }
        _ => yarn_get_mscale(factor, 1.0),
    }
}

/// The pair index at which `num_rotations` full rotations fit into `max_pos`.
///
/// Mirrors transformers' `find_correction_dim` and ggml's
/// `ggml_rope_yarn_corr_dim`.
pub fn yarn_find_correction_dim(num_rotations: f32, dims: usize, base: f32, max_pos: f32) -> f32 {
    let dims_f = dims as f32;
    (dims_f * (max_pos / (num_rotations * 2.0 * std::f32::consts::PI)).ln()) / (2.0 * base.ln())
}

/// The YaRN correction band `[low, high]` in pair-index space, clamped to
/// `[0, dims - 1]` exactly as ggml's `ggml_rope_yarn_corr_dims` clamps it.
///
/// With `truncate` the bounds are floored and ceiled to whole pair indices;
/// without it the fractional bounds are kept, as upstream `YarnRoPE` does since
/// ml-explore/mlx-lm#1931. A NaN bound (a base of exactly 1) reads as 0.
fn yarn_find_correction_range(
    beta_fast: f32,
    beta_slow: f32,
    dims: usize,
    base: f32,
    max_pos: f32,
    truncate: bool,
) -> (f32, f32) {
    let mut low = yarn_find_correction_dim(beta_fast, dims, base, max_pos);
    let mut high = yarn_find_correction_dim(beta_slow, dims, base, max_pos);
    if truncate {
        low = low.floor();
        high = high.ceil();
    }
    let top = dims.saturating_sub(1) as f32;
    let clamp = |bound: f32| {
        if bound.is_nan() {
            0.0
        } else {
            bound.clamp(0.0, top)
        }
    };
    (clamp(low), clamp(high))
}

/// The resolved inputs of [`yarn_divisors`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnTableParams {
    /// YaRN `factor`.
    pub factor: f32,
    /// `original_max_position_embeddings`, the context the band is fitted to.
    pub original_ctx: f32,
    /// Low correction rotation count (`beta_fast`, upstream default 32).
    pub beta_fast: f32,
    /// High correction rotation count (`beta_slow`, upstream default 1).
    pub beta_slow: f32,
    /// Floor and ceil the correction band (upstream default `true`).
    pub truncate: bool,
    /// ggml's extrapolation mix (`--yarn-ext-factor`); `1.0` is plain YaRN.
    pub ext_factor: f32,
}

/// The YaRN divisor table, `dims / 2` entries.
///
/// Port of upstream `YarnRoPE`
/// ([`mlx_lm/models/rope_utils.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/rope_utils.py))
/// generalized with ggml's extrapolation mix: with `fe = base^(2i/d)` (the
/// unscaled divisor), `fi = factor * fe` (the interpolated one), and the
/// per-pair correction ramp `r_i`, each entry is
///
/// ```text
/// mix = r_i * ext_factor
/// f_i = (fi * fe) / (fi * mix + fe * (1 - mix))
/// ```
///
/// whose reciprocal is transformers' `inv_freq_interpolation * (1 - mask) +
/// inv_freq_extrapolation * mask`. At `ext_factor = 1` it reduces to upstream
/// `YarnRoPE`'s mask arithmetic exactly; at `ext_factor = 0` every pair
/// interpolates.
///
/// The arithmetic is f32, as upstream's and transformers' are.
///
/// Used by: `models::rope_utils::yarn_rope_setup` (every MLX family on the
/// shared RoPE path, and Qwen 3.5) and the OpenXLA emitter's YaRN RoPE.
pub fn yarn_divisors(dims: usize, base: f32, params: &YarnTableParams) -> Vec<f32> {
    let (low, mut high) = yarn_find_correction_range(
        params.beta_fast,
        params.beta_slow,
        dims,
        base,
        params.original_ctx,
        params.truncate,
    );
    if high == low {
        // Upstream's guard against a zero-width band.
        high += 0.001;
    }

    let half_dims = dims / 2;
    let mut freq_vals = Vec::with_capacity(half_dims);
    for i in 0..half_dims {
        let exp = (2 * i) as f32 / dims as f32;
        let fe = base.powf(exp);
        let fi = params.factor * fe;

        // The correction ramp, `1` below the band (extrapolate), `0` above it
        // (interpolate), linear inside. The two outer arms are what upstream's
        // `clip` gives for `low <= high`; they are spelled out so an inverted
        // band (`beta_fast < beta_slow`, or a band wholly above the table)
        // keeps stepping at `low`, where upstream's `clip` would invert the
        // ramp.
        let pair = i as f32;
        let ramp = if pair < low {
            1.0
        } else if pair > high {
            0.0
        } else {
            let t = (pair - low) / (high - low);
            1.0 - t.clamp(0.0, 1.0)
        };
        let mix = ramp * params.ext_factor;

        freq_vals.push((fi * fe) / (fi * mix + fe * (1.0 - mix)));
    }
    freq_vals
}

/// The LongRoPE (SuScaled) divisor table for one factor list:
/// `factor[i] * base^(2i / dims)` for `i < dims / 2`, in f64.
///
/// `factors` must hold at least `dims / 2` entries; the caller checks that.
/// The MLX path casts each entry to f32 for `fast_rope_with_freqs`; the OpenXLA
/// path takes the f64 reciprocal, which is transformers'
/// `1 / (ext_factors * base^(2i/d))`.
///
/// Used by: `models::phi3::SuRopeTable` (Phi3, Phi3V, Phi4MM, PhiMoE) and the
/// OpenXLA emitter's LongRoPE.
pub fn longrope_divisors(factors: &[f64], dims: usize, base: f64) -> Vec<f64> {
    (0..dims / 2)
        .map(|i| {
            let exponent = (2 * i) as f64 / dims as f64;
            factors[i] * base.powf(exponent)
        })
        .collect()
}

/// The attention scale LongRoPE applies when the config declares none:
/// `sqrt(1 + ln(M / L) / ln(L))` with `M = max_position_embeddings` and `L =
/// original_max_position_embeddings`, and `1` when `L <= 1` or `M <= L`.
///
/// Used by: `models::phi3` (`default_su_scale`) and the OpenXLA emitter's
/// LongRoPE.
pub fn longrope_default_scale(max_position_embeddings: usize, original_max: usize) -> f64 {
    // `ln(L)` is the denominator, so `L <= 1` has no scale to compute.
    if original_max <= 1 {
        return 1.0;
    }
    let factor = max_position_embeddings as f64 / original_max as f64;
    if factor <= 1.0 {
        1.0
    } else {
        (1.0 + factor.ln() / (original_max as f64).ln()).sqrt()
    }
}

#[cfg(test)]
#[path = "rope_scaling_math_tests.rs"]
mod tests;
