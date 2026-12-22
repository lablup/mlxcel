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

//! RoPE tables. The llama3 path is byte-for-byte with HF
//! `_compute_llama3_parameters` and the JAX reference `llama3_inv_freq` /
//! `rope_tables` in spike/openxla/model_jax.py; the plain path (Qwen2, #449 M3
//! Stage B) is the textbook `1 / theta^(2i/d)`. The YaRN and LongRoPE paths
//! (#4195) take their divisor tables from `mlxcel_core::rope_scaling_math`, the
//! arithmetic the MLX path rotates with, and match HF `_compute_yarn_parameters`
//! / `_compute_longrope_parameters` (`rope_hf_reference_tests`).
//!
//! All math is done in f64 (matching numpy's default), then cos/sin are cast to
//! f32 for the baked constant tables, exactly as the JAX path did
//! (`jnp.asarray(np.cos(emb), jnp.float32)`). Keeping the trig in f64-then-f32
//! rather than emitting in-graph `stablehlo.cosine` removes any dependence on the
//! runtime's transcendental precision.
//!
//! The rotation width is [`Config::rotary_width`] (`head_dim`, or the smaller
//! `rotary_dim` for a partial-RoPE arch like StableLM, issue #498), and the table
//! layout is half-split (Llama family) or interleaved (Cohere/Cohere2,
//! `rope_interleaved`, issue #498). A distinct local base (Gemma3 / OLMo3 sliding
//! layers, issue #497) rides the same builder through [`rope_tables_local`].

use super::config::{Config, RopeScaling};
use super::layer_attn::RopeTableId;
use mlxcel_core::rope_scaling_math::{YarnTableParams, longrope_divisors, yarn_divisors};

/// inv_freq[i], i in 0..rotary_width/2, in f64. Dispatches on the config's RoPE
/// scheme: plain RoPE (Qwen2), llama3 scaling (Llama-3.x), YaRN (OLMo 3.1) or
/// LongRoPE (Phi-3.5, Phi4MM).
pub fn inv_freq(c: &Config) -> Vec<f64> {
    inv_freq_for(
        &c.rope,
        c.rope_table_width(RopeTableId::Global),
        c.rope_theta,
        c.context_capacity,
    )
}

/// [`inv_freq`] from the scheme, the rotary width, `rope_theta` and the
/// compiled context capacity (which selects the LongRoPE table), so the
/// frequencies of a family the emitter does not accept yet can be checked
/// against the reference too.
pub(crate) fn inv_freq_for(
    rope: &RopeScaling,
    d: usize,
    theta: f64,
    context_capacity: usize,
) -> Vec<f64> {
    match rope {
        RopeScaling::Plain => plain_inv_freq_with_base(d, theta),
        RopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            orig_ctx,
        } => llama3_inv_freq(
            d,
            theta,
            *factor,
            *low_freq_factor,
            *high_freq_factor,
            *orig_ctx,
        ),
        RopeScaling::Yarn {
            factor,
            orig_ctx,
            beta_fast,
            beta_slow,
            truncate,
            ..
        } => {
            // The shared f32 YaRN divisor table the MLX path rotates with
            // (`rope_utils::yarn_rope_setup`); transformers computes the same
            // table in f32. Its reciprocal is `inv_freq`.
            let params = YarnTableParams {
                factor: *factor as f32,
                original_ctx: *orig_ctx as f32,
                beta_fast: *beta_fast as f32,
                beta_slow: *beta_slow as f32,
                truncate: *truncate,
                ext_factor: 1.0,
            };
            yarn_divisors(d, theta as f32, &params)
                .into_iter()
                .map(|divisor| 1.0 / divisor as f64)
                .collect()
        }
        RopeScaling::Proportional {
            partial_rotary_factor,
        } => proportional_inv_freq(d, *partial_rotary_factor, theta),
        RopeScaling::LongRope { .. } => {
            let (factors, _) =
                longrope_table(rope, context_capacity).expect("LongRope always selects a table");
            longrope_divisors(factors, d, theta)
                .into_iter()
                .map(|divisor| 1.0 / divisor)
                .collect()
        }
    }
}

/// The LongRoPE factor list and attention scale a compiled capacity rotates
/// with: the short table while `context_capacity <= original_max`, the long
/// one beyond it (transformers' `seq_len > original_max_position_embeddings`
/// test for a sequence that fills the capacity). `None` for other schemes.
pub(crate) fn longrope_table(rope: &RopeScaling, context_capacity: usize) -> Option<(&[f64], f64)> {
    let RopeScaling::LongRope {
        factors,
        amplitude,
        short,
    } = rope
    else {
        return None;
    };
    Some(match short {
        Some(short) if context_capacity <= short.original_max => {
            (short.factors.as_slice(), short.amplitude)
        }
        _ => (factors.as_slice(), *amplitude),
    })
}

/// The attention factor the scheme multiplies cos and sin by (HF's
/// `attention_scaling`), or `None` when it has none (plain and llama3, whose
/// tables are left untouched so they stay byte-identical).
pub(crate) fn attention_factor_for(rope: &RopeScaling, context_capacity: usize) -> Option<f64> {
    match rope {
        RopeScaling::Plain | RopeScaling::Llama3 { .. } | RopeScaling::Proportional { .. } => None,
        RopeScaling::Yarn {
            attention_factor, ..
        } => Some(*attention_factor),
        RopeScaling::LongRope { .. } => {
            longrope_table(rope, context_capacity).map(|(_, amplitude)| amplitude)
        }
    }
}

/// llama3-scaled base frequencies over rotary width `d`. Returns f64.
fn llama3_inv_freq(
    d: usize,
    theta: f64,
    factor: f64,
    low_freq_factor: f64,
    high_freq_factor: f64,
    orig_ctx: usize,
) -> Vec<f64> {
    let half = d / 2;
    let mut inv = vec![0.0f64; half];
    let low_wl = orig_ctx as f64 / low_freq_factor;
    let high_wl = orig_ctx as f64 / high_freq_factor;
    for (i, slot) in inv.iter_mut().enumerate() {
        // base = 1 / theta^((2i)/d)
        let exponent = (2 * i) as f64 / d as f64;
        let base = 1.0 / theta.powf(exponent);
        let wavelen = 2.0 * std::f64::consts::PI / base;

        // inv = where(wavelen > low_wl, base/factor, base)
        let mut v = if wavelen > low_wl {
            base / factor
        } else {
            base
        };
        // smoothed = (1 - smooth) * inv/factor + smooth * inv
        let smooth =
            (orig_ctx as f64 / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
        let smoothed = (1.0 - smooth) * v / factor + smooth * v;
        // is_medium = high_wl <= wavelen <= low_wl (wavelen is finite, so this is
        // the same as the JAX `!(wavelen < high_wl) && !(wavelen > low_wl)`).
        let is_medium = wavelen >= high_wl && wavelen <= low_wl;
        if is_medium {
            v = smoothed;
        }
        *slot = v;
    }
    inv
}

/// Plain RoPE base frequencies for an explicit base and rotary width `d`:
/// `inv_freq[i] = 1 / base^((2i)/d)`. The global plain table passes
/// `rope_theta` over the rotary width (`head_dim`, or the smaller `rotary_dim`
/// for a partial-RoPE arch like StableLM, where HF computes `inv_freq` over the
/// rotated subspace); the Gemma3 / OLMo3 local layers pass
/// `rope_local_base_freq`.
pub fn plain_inv_freq_with_base(d: usize, base: f64) -> Vec<f64> {
    let half = d / 2;
    (0..half)
        .map(|i| {
            let exponent = (2 * i) as f64 / d as f64;
            1.0 / base.powf(exponent)
        })
        .collect()
}

/// Proportional partial RoPE frequencies over a head of `d` dims (Gemma 4
/// full-attention layers, mlx-lm `ProportionalRoPE`, #4199): the first
/// `proportional_rope_pairs(d, factor)` pairs rotate at `1 / base^((2i)/d)`,
/// the exponent normalized by the whole head, and the remaining pairs get a
/// zero frequency. In the half-split table that is `cos = 1`, `sin = 0` on
/// their columns, so those dims pass through unrotated. The pair count is the
/// rule the MLX frequency table uses (`mlxcel_model_spec::gemma4_layout`).
pub fn proportional_inv_freq(d: usize, partial_rotary_factor: f64, base: f64) -> Vec<f64> {
    let pairs = mlxcel_model_spec::gemma4_layout::proportional_rope_pairs(d, partial_rotary_factor);
    (0..d / 2)
        .map(|i| {
            if i < pairs {
                1.0 / base.powf((2 * i) as f64 / d as f64)
            } else {
                0.0
            }
        })
        .collect()
}

/// Build cos and sin tables of shape [max_seq, d] as flat row-major f32 from a
/// precomputed `inv_freq`, where `d` is the rotary width. The half-split layout
/// (Llama family) is `emb = concat([freqs, freqs], -1)`: columns `i` and `half+i`
/// share a frequency. The interleaved layout (Cohere/Cohere2, `interleaved`) is
/// `emb = repeat_interleave(freqs, 2)`: adjacent columns `(2i, 2i+1)` share a
/// frequency. Both are `freqs = outer(pos, inv_freq)`. Shared by the global table
/// and the Gemma3/OLMo3 local table.
pub fn rope_tables_from_inv(
    inv: &[f64],
    d: usize,
    max_seq: usize,
    interleaved: bool,
) -> (Vec<f32>, Vec<f32>) {
    let half = d / 2;
    let mut cos = vec![0.0f32; max_seq * d];
    let mut sin = vec![0.0f32; max_seq * d];
    for p in 0..max_seq {
        for (i, &inv_i) in inv.iter().enumerate().take(half) {
            let angle = p as f64 * inv_i;
            let (c_val, s_val) = (angle.cos() as f32, angle.sin() as f32);
            let (a, bb) = if interleaved {
                // repeat_interleave: columns 2i and 2i+1 share the frequency.
                (2 * i, 2 * i + 1)
            } else {
                // half-split: column i and column half+i share the frequency.
                (i, half + i)
            };
            cos[p * d + a] = c_val;
            cos[p * d + bb] = c_val;
            sin[p * d + a] = s_val;
            sin[p * d + bb] = s_val;
        }
    }
    (cos, sin)
}

/// Build cos and sin tables of shape [max_seq, rotary_width] for the config's
/// global RoPE scheme (half-split or interleaved). A YaRN or LongRoPE scheme
/// scales both tables by its attention factor, as HF multiplies cos and sin by
/// `attention_scaling`.
pub fn rope_tables(c: &Config, max_seq: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut cos, mut sin) = rope_tables_from_inv(
        &inv_freq(c),
        c.rope_table_width(RopeTableId::Global),
        max_seq,
        c.rope_interleaved,
    );
    if let Some(factor) = attention_factor_for(&c.rope, c.context_capacity) {
        let factor = factor as f32;
        cos.iter_mut().for_each(|value| *value *= factor);
        sin.iter_mut().for_each(|value| *value *= factor);
    }
    (cos, sin)
}

/// Build the local cos/sin tables for a config with a distinct local RoPE base
/// (Gemma3 / OLMo3 sliding layers). Plain RoPE at `base`, same rotary width and
/// layout as the global table.
pub fn rope_tables_local(c: &Config, max_seq: usize, base: f64) -> (Vec<f32>, Vec<f32>) {
    let d = c.rope_table_width(RopeTableId::Local);
    rope_tables_from_inv(
        &plain_inv_freq_with_base(d, base),
        d,
        max_seq,
        c.rope_interleaved,
    )
}
