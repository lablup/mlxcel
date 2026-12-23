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

//! Muse Glimmer 1.5 runtime numerics (issue #4129).
//!
//! Glimmer 1.5 was quantization-aware trained (INT4 weights, per-token INT8
//! activations, 4-bit fractional K/V on the global layers) with an FP32
//! residual stream, so its logits depend on the arithmetic around the matmuls,
//! not only on the weights. The reference is the ExecuTorch eager decoder at
//! commit 3c0b0e2a0c (`examples/models/muse-glimmer/model/model.py` and
//! `model/torchao_8da4w_reference.py`); every function here reproduces one of
//! its steps, rounding where it rounds.
//!
//! [`MuseNumerics::GLIMMER_1_0`] selects none of them, and every call site
//! takes the 1.0 branch unchanged in that case, so a 1.0 checkpoint runs the
//! exact graph it ran before.

use mlxcel_core::dtype::{BFLOAT16, FLOAT16, FLOAT32};
use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

/// The smallest FP16 scale the reference admits (`2^-24`).
const MIN_FP16_SCALE: f32 = 5.960_464_5e-8;

/// Which reference numerics a Muse Glimmer text decoder runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MuseNumerics {
    /// Fake-quantize every projection input to per-token symmetric INT8 and
    /// round each projection output to BF16 (the 8da4w linear).
    pub int8_activations: bool,
    /// Norm gains hold their BF16 values in FP32: every weighted norm
    /// normalizes in FP32 and rounds its output once.
    pub fp32_norm_gains: bool,
    /// SwiGLU in FP32 with one rounding of `silu(gate) * up`.
    pub swiglu_fp32: bool,
    /// Scale the normed query by the query scale and round it to BF16 before
    /// RoPE, attending at `1 / sqrt(head_dim)` (the reference's
    /// `scale_query`), instead of folding the scale into attention.
    pub query_prescale: bool,
    /// Keep the residual stream in FP32 (`residual_fp32: true`).
    pub residual_fp32: bool,
    /// Round-trip the global layers' K/V through 4-bit fractional
    /// quantization in groups of this size before the cache write.
    pub kv_fq4_group_size: Option<i32>,
}

impl MuseNumerics {
    /// Glimmer 1.0: none of the 1.5 steps.
    pub const GLIMMER_1_0: Self = Self {
        int8_activations: false,
        fp32_norm_gains: false,
        swiglu_fp32: false,
        query_prescale: false,
        residual_fp32: false,
        kv_fq4_group_size: None,
    };

    /// Glimmer 1.5 INT4wINT8a with a `kv_group_size` K/V round trip on the
    /// global layers, as `convert_hf_checkpoint.native_params` derives it from
    /// `qat_quantization_spec.json`. `residual_fp32` keeps the stream in FP32.
    pub fn glimmer_1_5(kv_group_size: i32, residual_fp32: bool) -> Self {
        Self {
            int8_activations: true,
            fp32_norm_gains: true,
            swiglu_fp32: true,
            query_prescale: true,
            residual_fp32,
            kv_fq4_group_size: Some(kv_group_size),
        }
    }

    pub fn is_glimmer_1_5(&self) -> bool {
        *self != Self::GLIMMER_1_0
    }

    /// Output dtype of a pre-norm (input, pre-feedforward and final norms):
    /// BF16 for the projections when gains are FP32, else the 1.0 norm.
    pub fn pre_norm_dtype(&self) -> Option<i32> {
        self.fp32_norm_gains.then_some(BFLOAT16)
    }

    /// Output dtype of a post-norm: the residual stream's dtype.
    pub fn post_norm_dtype(&self) -> Option<i32> {
        if self.residual_fp32 {
            Some(FLOAT32)
        } else {
            self.pre_norm_dtype()
        }
    }

    /// The K/V round-trip group size of a layer: global layers only.
    pub fn kv_fq4_group_for_layer(&self, sliding: bool) -> Option<i32> {
        if sliding {
            None
        } else {
            self.kv_fq4_group_size
        }
    }

    /// The residual stream as it enters the first layer.
    pub fn residual_input(&self, h: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
        if self.residual_fp32 && mlxcel_core::array_dtype(&h) != FLOAT32 {
            mlxcel_core::astype(&h, FLOAT32)
        } else {
            h
        }
    }
}

fn scalar(value: f32) -> UniquePtr<MlxArray> {
    mlxcel_core::full_f32(&[1], value, FLOAT32)
}

/// Round an FP32 array through FP16 and back (an `fp16(...)` in the spec).
fn through_fp16(x: &MlxArray) -> UniquePtr<MlxArray> {
    mlxcel_core::astype(&mlxcel_core::astype(x, FLOAT16), FLOAT32)
}

/// Per-token symmetric INT8 quantize-dequantize of a projection input, the
/// reference's `quantize_per_token_int8` followed by `(codes * scale).bfloat16()`.
///
/// The input rounds to BF16 first; per row, `scale = fp16(max(amax *
/// fp32(1/127), 2^-24))`, `codes = clamp(rtne(x / scale), -127, 127)`, and the
/// result is `codes * scale` rounded to BF16.
pub fn int8_per_token_qdq(x: &MlxArray) -> UniquePtr<MlxArray> {
    let x = if mlxcel_core::array_dtype(x) == BFLOAT16 {
        mlxcel_core::astype(x, FLOAT32)
    } else {
        mlxcel_core::astype(&mlxcel_core::astype(x, BFLOAT16), FLOAT32)
    };
    let amax = mlxcel_core::max_axis(&mlxcel_core::abs(&x), -1, true);
    let scale = mlxcel_core::maximum(
        &mlxcel_core::multiply(&amax, &scalar(1.0 / 127.0)),
        &scalar(MIN_FP16_SCALE),
    );
    let scale = through_fp16(&scale);
    let codes = mlxcel_core::clip(
        &mlxcel_core::round(&mlxcel_core::divide(&x, &scale)),
        &scalar(-127.0),
        &scalar(127.0),
    );
    mlxcel_core::astype(&mlxcel_core::multiply(&codes, &scale), BFLOAT16)
}

/// 4-bit fractional quantize-dequantize in groups of `group_size` along the
/// last axis, the reference's `fractional_q4_qdq` (the `kv_fake_quant` round
/// trip of the global layers' K and V). Returns the input dtype.
///
/// Per group: `span = max - min` (`|max|` for a constant group), `scale =
/// fp16(max(span * fp32(1/15), 2^-24))`, `offset = fp16(min / scale)`,
/// `codes = clamp(rtne(x / scale - offset), 0, 15)`, `out = (codes + offset) *
/// scale`.
///
/// A self-contained numerics step, not a cache format: a cache that stores
/// these codes (issue #4134) reproduces it by construction and can replace the
/// call.
///
/// # Panics
///
/// When `group_size` is not positive or does not divide the last axis; the
/// loader validates both against `head_dim` before any forward.
pub fn fractional_q4_qdq(x: &MlxArray, group_size: i32) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let last = shape.last().copied().unwrap_or(0);
    assert!(
        group_size > 0 && last % group_size == 0,
        "fractional_q4_qdq: group size {group_size} must divide the last axis {last}"
    );
    let mut grouped = shape[..shape.len() - 1].to_vec();
    grouped.extend([last / group_size, group_size]);
    let rows = mlxcel_core::reshape(&mlxcel_core::astype(x, FLOAT32), &grouped);
    let low = mlxcel_core::min_axis(&rows, -1, true);
    let high = mlxcel_core::max_axis(&rows, -1, true);
    let span = mlxcel_core::subtract(&high, &low);
    let span = mlxcel_core::where_cond(
        &mlxcel_core::greater(&span, &scalar(0.0)),
        &span,
        &mlxcel_core::abs(&high),
    );
    let scale = mlxcel_core::maximum(
        &mlxcel_core::multiply(&span, &scalar(1.0 / 15.0)),
        &scalar(MIN_FP16_SCALE),
    );
    let scale = through_fp16(&scale);
    let offset = through_fp16(&mlxcel_core::divide(&low, &scale));
    let codes = mlxcel_core::clip(
        &mlxcel_core::round(&mlxcel_core::subtract(
            &mlxcel_core::divide(&rows, &scale),
            &offset,
        )),
        &scalar(0.0),
        &scalar(15.0),
    );
    let out = mlxcel_core::multiply(&mlxcel_core::add(&codes, &offset), &scale);
    mlxcel_core::astype(
        &mlxcel_core::reshape(&out, &shape),
        mlxcel_core::array_dtype(x),
    )
}

/// [`fractional_q4_qdq`] of keys in the half-split RoPE layout, grouped as the
/// reference groups them in its interleaved layout.
///
/// The reference converter interleaves every layer's Q/K projection rows
/// (`interleave_rotary_rows`: rotary pair `i` sits at dims `2i` and `2i + 1`),
/// including the NoPE global layers, so its K round trip groups `group_size`
/// contiguous interleaved dims: rotary pairs `[g * group_size / 2, (g + 1) *
/// group_size / 2)`. mlxcel keeps the checkpoint's half-split layout (pair `i`
/// at dims `i` and `i + head_dim / 2`), where those pairs are two runs of
/// `group_size / 2` dims, one in each half. This gathers each reference group,
/// round-trips it, and scatters it back; V keeps [`fractional_q4_qdq`], since
/// the converter does not permute V.
///
/// # Panics
///
/// When `group_size` is not a positive even divisor of the last axis.
pub fn fractional_q4_qdq_rotary_halves(x: &MlxArray, group_size: i32) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let last = shape.last().copied().unwrap_or(0);
    assert!(
        group_size > 0 && group_size % 2 == 0 && last % group_size == 0,
        "fractional_q4_qdq_rotary_halves: group size {group_size} must be an even divisor of \
         the last axis {last}"
    );
    let lead = shape.len() - 1;
    let mut halves = shape[..lead].to_vec();
    halves.extend([2, last / group_size, group_size / 2]);
    // Swap the half axis with the group axis: [..., 2, G, g/2] <-> [..., G, 2, g/2].
    let mut axes: Vec<i32> = (0..lead as i32).collect();
    axes.extend([lead as i32 + 1, lead as i32, lead as i32 + 2]);
    let grouped = mlxcel_core::transpose_axes(&mlxcel_core::reshape(x, &halves), &axes);
    let mut grouped_shape = shape[..lead].to_vec();
    grouped_shape.extend([last / group_size, 2, group_size / 2]);
    let flat = mlxcel_core::reshape(&grouped, &shape);
    let out = mlxcel_core::reshape(&fractional_q4_qdq(&flat, group_size), &grouped_shape);
    // The swap is its own inverse.
    let back = mlxcel_core::transpose_axes(&out, &axes);
    mlxcel_core::reshape(&back, &shape)
}

/// SwiGLU in FP32 with one rounding: `(g * sigmoid(g) * up)` with `g` and
/// `up` upcast, rounded once to the gate's dtype.
pub fn swiglu_fp32(gate: &MlxArray, up: &MlxArray) -> UniquePtr<MlxArray> {
    let g = mlxcel_core::astype(gate, FLOAT32);
    let silu = mlxcel_core::multiply(&g, &mlxcel_core::sigmoid(&g));
    let out = mlxcel_core::multiply(&silu, &mlxcel_core::astype(up, FLOAT32));
    mlxcel_core::astype(&out, mlxcel_core::array_dtype(gate))
}

/// The FP32 gain of a weighted norm: the BF16 sum `bf16(bf16(w) + center)`,
/// held in FP32 (the converter's `norm_gain`).
pub fn fp32_norm_gain(weight: &MlxArray, centered: bool) -> UniquePtr<MlxArray> {
    let w = mlxcel_core::astype(weight, BFLOAT16);
    let gain = if centered {
        // `ones_like` rather than indexing the shape: a malformed 0-d norm
        // weight must not panic at load.
        mlxcel_core::add(&mlxcel_core::ones_like(&w), &w)
    } else {
        w
    };
    mlxcel_core::astype(&gain, FLOAT32)
}

/// What a [`MuseLinear`] does after its matmul.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinearOutput {
    /// The 1.0 linear: the matmul's own dtype.
    Native,
    /// The 8da4w linear: BF16.
    Bf16,
    /// The LM head: BF16 logits held in FP32, so the softcap that follows runs
    /// in FP32 on the reference's BF16 logits.
    Bf16Logits,
}

/// A Muse Glimmer projection: the 1.0 [`UnifiedLinear`] unchanged, or the 1.5
/// 8da4w linear around it (INT8 input fake quantization, BF16 output).
pub struct MuseLinear {
    inner: UnifiedLinear,
    int8_activations: bool,
    output: LinearOutput,
}

impl MuseLinear {
    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        numerics: MuseNumerics,
    ) -> Result<Self, String> {
        let inner = UnifiedLinear::from_weights(weights, prefix, group_size, bits)?;
        Ok(Self::new(
            inner,
            numerics,
            if numerics.int8_activations {
                LinearOutput::Bf16
            } else {
                LinearOutput::Native
            },
        ))
    }

    /// The LM head, whose 1.5 output is BF16 logits held in FP32.
    pub fn lm_head_from_weights(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        numerics: MuseNumerics,
    ) -> Result<Self, String> {
        let inner = UnifiedLinear::from_weights(weights, prefix, group_size, bits)?;
        Ok(Self::new(
            inner,
            numerics,
            if numerics.int8_activations {
                LinearOutput::Bf16Logits
            } else {
                LinearOutput::Native
            },
        ))
    }

    fn new(inner: UnifiedLinear, numerics: MuseNumerics, output: LinearOutput) -> Self {
        Self {
            inner,
            int8_activations: numerics.int8_activations,
            output,
        }
    }

    /// The input as this projection quantizes it, or `None` when it reads its
    /// input unchanged. Projections that share an input (Q, K, V and the
    /// output gate; gate and up) quantize it once and call
    /// [`Self::forward_prepared`].
    pub fn prepare_input(&self, x: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        self.int8_activations.then(|| int8_per_token_qdq(x))
    }

    /// The projection of an input [`Self::prepare_input`] already prepared.
    pub fn forward_prepared(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let y = verify_rows::forward_in_row_chunks(&self.inner, x);
        match self.output {
            LinearOutput::Native => y,
            LinearOutput::Bf16 => mlxcel_core::astype(&y, BFLOAT16),
            LinearOutput::Bf16Logits => {
                mlxcel_core::astype(&mlxcel_core::astype(&y, BFLOAT16), FLOAT32)
            }
        }
    }

    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self.prepare_input(x) {
            Some(prepared) => self.forward_prepared(&prepared),
            None => self.forward_prepared(x),
        }
    }

    /// The wrapped projection, for callers that share the raw module (the
    /// assistant drafter's LM head).
    pub fn inner(&self) -> &UnifiedLinear {
        &self.inner
    }
}

/// Row-chunked projections for verify blocks (issue #4172).
#[path = "muse_glimmer_verify_products.rs"]
pub(crate) mod verify_rows;

#[cfg(test)]
#[path = "muse_glimmer_numerics_tests.rs"]
mod tests;
