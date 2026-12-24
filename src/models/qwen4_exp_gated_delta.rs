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

//! Qwen4-Exp GatedDeltaNet (`Qwen4ExpGatedDeltaNet`).
//!
//! The Qwen3.5 layer with two changes: q/k use the Transformers/FLA L2
//! normalization written out in the activation dtype, and the output norm's
//! gate activation follows `output_gate_type`.

use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::utils::silu;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, concatenate};

use crate::models::gated_delta::{
    GatedDeltaCache, GatedDeltaOptions, gated_delta_update_chain_parity_with_options,
    gated_delta_update_precise,
};

use super::config::ResolvedQwen4ExpConfig;
use super::norm::GatedOutputNorm;
use super::rollback::GdnBlockCapture;
use super::shapes;

/// Options for the speculative verify and rollback-replay recurrence: the
/// float32 state policy of [`gated_delta_update_precise`] on the chain-parity
/// route. The defaults give the same `beta = sigmoid(b)` and unbounded gate
/// as the precise entry, so Metal (where the precise kernel wins first) is
/// unchanged.
const PRECISE_CHAIN_PARITY: GatedDeltaOptions = GatedDeltaOptions {
    preserve_precision: true,
    lower_bound: None,
    beta_scale: 1.0,
};

/// `x * rsqrt(sum(x^2) + 1e-6)` over the last axis, rounding to the input
/// dtype after every op as upstream does.
///
/// Qwen3.5's `normalize_qk` computes the same function through the fused
/// RMSNorm kernel, which accumulates in float32 and rounds once. The two
/// differ in half precision, by far the most in float16, where the squares of
/// small entries lose their low bits.
pub(crate) fn l2_normalize(x: &MlxArray) -> UniquePtr<MlxArray> {
    let x_dtype = mlxcel_core::array_dtype(x);
    let squared = mlxcel_core::square(x);
    let sum = mlxcel_core::sum_axis_native_dtype(&squared, -1, true);
    let eps = mlxcel_core::full_f32(&[1], 1e-6, x_dtype);
    let inv = mlxcel_core::rsqrt(&mlxcel_core::add(&sum, &eps));
    mlxcel_core::multiply(x, &inv)
}

/// A depthwise `conv1d` over `conv_input` (`[B, window + rows - 1, C]`, the
/// carried window followed by `rows` new rows) evaluated one output row at a
/// time, so each row is the bytes a single-row decode step computes
/// (issue #2880). `window = (kernel - 1) * dilation` rows precede each output.
///
/// Used by: [`Qwen4ExpGatedDeltaNet`], the PLE layer (`qwen4_exp_ple`).
pub(crate) fn conv1d_per_position(
    conv_input: &MlxArray,
    weight: &MlxArray,
    kernel: i32,
    dilation: i32,
    rows: i32,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(conv_input);
    let (b, channels) = (shape[0], shape[2]);
    let window = (kernel - 1) * dilation;
    let mut out: Option<UniquePtr<MlxArray>> = None;
    for i in 0..rows {
        let input = mlxcel_core::slice(conv_input, &[0, i, 0], &[b, i + window + 1, channels]);
        let row = mlxcel_core::conv1d(&input, weight, 1, 0, dilation, channels);
        out = Some(match out {
            None => row,
            Some(previous) => concatenate(&previous, &row, 1),
        });
    }
    out.expect("at least one row")
}

/// Returns `(l2(q) * head_dim^-0.5, l2(k))`.
pub(crate) fn normalize_qk(
    q: &MlxArray,
    k: &MlxArray,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let head_dim = *mlxcel_core::array_shape(q).last().expect("q has rank >= 1");
    let scale = (head_dim as f32).powf(-0.5);
    let q = mlxcel_core::multiply_scalar(&l2_normalize(q), scale);
    (q, l2_normalize(k))
}

pub(crate) struct Qwen4ExpGatedDeltaNet {
    num_k_heads: i32,
    num_v_heads: i32,
    head_k_dim: i32,
    head_v_dim: i32,
    key_dim: i32,
    conv_dim: i32,
    conv_kernel_size: i32,
    conv1d_weight: UniquePtr<MlxArray>,
    in_proj_qkv: UnifiedLinear,
    in_proj_z: UnifiedLinear,
    in_proj_b: UnifiedLinear,
    in_proj_a: UnifiedLinear,
    decode_projection: Option<UnifiedLinear>,
    dt_bias: UniquePtr<MlxArray>,
    a_log: UniquePtr<MlxArray>,
    norm: GatedOutputNorm,
    out_proj: UnifiedLinear,
}

/// Test-only view of the projections a verify block runs, for the cost
/// split of issue #4336 (`qwen4_exp_verify_profile_tests`).
#[cfg(test)]
impl Qwen4ExpGatedDeltaNet {
    /// The input projections of a verify block (the fused decode matrix when
    /// one serves it, else the four plain ones) and the output projection.
    pub(crate) fn profile_linears(&self) -> (Vec<&UnifiedLinear>, &UnifiedLinear) {
        let inputs = match &self.decode_projection {
            Some(fused @ UnifiedLinear::Quantized { .. }) => vec![fused],
            _ => vec![
                &self.in_proj_qkv,
                &self.in_proj_z,
                &self.in_proj_b,
                &self.in_proj_a,
            ],
        };
        (inputs, &self.out_proj)
    }
}

impl Qwen4ExpGatedDeltaNet {
    /// The `qkv` input projection, whose storage tells a dense checkpoint
    /// layout from a quantized one.
    ///
    /// Used by: `DecoderLayer::mixer_projection_is_dense` (issue #4336).
    pub(crate) fn input_projection(&self) -> &UnifiedLinear {
        &self.in_proj_qkv
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &ResolvedQwen4ExpConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let raw = &config.raw;
        if !raw
            .linear_num_value_heads
            .is_multiple_of(raw.linear_num_key_heads)
        {
            return Err(format!(
                "Qwen4-Exp linear_num_value_heads ({}) must be divisible by linear_num_key_heads ({})",
                raw.linear_num_value_heads, raw.linear_num_key_heads
            ));
        }
        let key_dim = raw.linear_key_head_dim * raw.linear_num_key_heads;
        let value_dim = raw.linear_value_head_dim * raw.linear_num_value_heads;
        let conv_dim = key_dim * 2 + value_dim;
        let hidden = raw.hidden_size;
        let linear = |name: &str, rows: usize, columns: usize| {
            let module = format!("{prefix}.{name}");
            let (group_size, bits) = config.quantization.for_module(&module);
            shapes::expect_matrix(weights, &module, (group_size, bits), &[rows, columns])?;
            UnifiedLinear::from_weights(weights, &module, group_size, bits)
        };
        let tensor = |name: &str| {
            let key = format!("{prefix}.{name}");
            weights
                .get(&key)
                .map(|w| mlxcel_core::copy(w))
                .ok_or_else(|| format!("Qwen4-Exp checkpoint is missing {key}"))
        };
        let vector = |name: &str, len: usize| {
            shapes::expect_vector(weights, &format!("{prefix}.{name}"), len)?;
            tensor(name)
        };
        let conv1d_weight = tensor("conv1d.weight")?;
        let conv_shape = mlxcel_core::array_shape(&conv1d_weight);
        let expected = [conv_dim as i32, raw.linear_conv_kernel_dim as i32, 1];
        if conv_shape != expected {
            return Err(format!(
                "{prefix}.conv1d.weight has shape {conv_shape:?}, expected {expected:?}"
            ));
        }
        let in_proj_qkv = linear("in_proj_qkv", conv_dim, hidden)?;
        let in_proj_z = linear("in_proj_z", value_dim, hidden)?;
        let in_proj_b = linear("in_proj_b", raw.linear_num_value_heads, hidden)?;
        let in_proj_a = linear("in_proj_a", raw.linear_num_value_heads, hidden)?;
        let decode_projection = super::linear::fused_decode_projection(&[
            &in_proj_qkv,
            &in_proj_z,
            &in_proj_b,
            &in_proj_a,
        ]);
        Ok(Self {
            num_k_heads: raw.linear_num_key_heads as i32,
            num_v_heads: raw.linear_num_value_heads as i32,
            head_k_dim: raw.linear_key_head_dim as i32,
            head_v_dim: raw.linear_value_head_dim as i32,
            key_dim: key_dim as i32,
            conv_dim: conv_dim as i32,
            conv_kernel_size: raw.linear_conv_kernel_dim as i32,
            conv1d_weight,
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            decode_projection,
            dt_bias: vector("dt_bias", raw.linear_num_value_heads)?,
            a_log: vector("A_log", raw.linear_num_value_heads)?,
            norm: GatedOutputNorm::new(
                vector("norm.weight", raw.linear_value_head_dim)?,
                raw.rms_norm_eps,
                config.output_gate,
            ),
            out_proj: linear("out_proj", hidden, value_dim)?,
        })
    }

    #[cfg(test)]
    pub(crate) fn forward(
        &self,
        inputs: &MlxArray,
        cache: Option<&mut GatedDeltaCache>,
    ) -> UniquePtr<MlxArray> {
        self.forward_captured(inputs, cache, None, false)
    }

    /// [`Self::forward`] that also fills `capture` with what
    /// [`Self::rollback`] needs to unwind part of this call: the recurrent
    /// state it started from, the normalized `q`/`k`, `v`, the gate inputs
    /// and the convolution input. Speculative appends only (issue #2880).
    ///
    /// `decode_equivalent` makes a multi-row call produce, at every row,
    /// the bytes the single-row decode step produces: the projections go
    /// through the fused decode matrix decode uses, and the convolution is
    /// evaluated one output row at a time. Off Metal the quantized
    /// projections run in row groups that stay on the single-row `qmv`
    /// kernel, and the recurrence takes the chain-parity route (issue
    /// #4228); on Metal the precise kernel's per-step arithmetic is already
    /// the same for a `T = K` block and `K` steps.
    pub(crate) fn forward_captured(
        &self,
        inputs: &MlxArray,
        cache: Option<&mut GatedDeltaCache>,
        capture: Option<&mut Option<GdnBlockCapture>>,
        decode_equivalent: bool,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(inputs);
        let (b, s) = (shape[0], shape[1]);

        let fused = self.decode_projection.as_ref().filter(|linear| {
            (s == 1 || decode_equivalent)
                && matches!(linear, UnifiedLinear::Quantized { weight, .. }
                if mlxcel_core::array_dtype(&weight.scales) == mlxcel_core::array_dtype(inputs))
        });
        let (qkv, z, b_proj, a) = if let Some(linear) = fused {
            // Classic single-row decode keeps the plain call.
            let projected = if decode_equivalent {
                super::linear::verify_rows_projection(linear, inputs)
            } else {
                linear.forward(inputs)
            };
            let widths = [
                self.conv_dim,
                self.num_v_heads * self.head_v_dim,
                self.num_v_heads,
                self.num_v_heads,
            ];
            let mut offset = 0;
            let mut split = |width| {
                let part = mlxcel_core::slice(&projected, &[0, 0, offset], &[b, s, offset + width]);
                offset += width;
                part
            };
            (
                split(widths[0]),
                split(widths[1]),
                split(widths[2]),
                split(widths[3]),
            )
        } else if decode_equivalent {
            // Decode takes the plain projections when it cannot fuse them;
            // the prefill-only gathered form reduces in another order.
            (
                super::linear::verify_rows_projection(&self.in_proj_qkv, inputs),
                super::linear::verify_rows_projection(&self.in_proj_z, inputs),
                super::linear::decode_equivalent_projection(&self.in_proj_b, inputs),
                super::linear::decode_equivalent_projection(&self.in_proj_a, inputs),
            )
        } else {
            (
                self.in_proj_qkv.forward(inputs),
                self.in_proj_z.forward(inputs),
                super::linear::row_invariant_projection(&self.in_proj_b, inputs),
                super::linear::row_invariant_projection(&self.in_proj_a, inputs),
            )
        };
        let z = mlxcel_core::reshape(&z, &[b, s, self.num_v_heads, self.head_v_dim]);

        let qkv_dtype = mlxcel_core::array_dtype(&qkv);
        let n_keep = self.conv_kernel_size - 1;
        let conv_state = cache
            .as_ref()
            .and_then(|c| c.conv_state.as_ref())
            .filter(|state| mlxcel_core::array_shape(state)[0] == b)
            .map(|state| mlxcel_core::copy(state))
            .unwrap_or_else(|| mlxcel_core::zeros(&[b, n_keep, self.conv_dim], qkv_dtype));
        let conv_input = concatenate(&conv_state, &qkv, 1);

        let mut cache = cache;
        if let Some(c) = cache.as_deref_mut() {
            c.conv_state = Some(mlxcel_core::utils::materialized_state_tail(
                &conv_input,
                n_keep,
            ));
        }

        super::trace::record("gdn qkv", &qkv);
        super::trace::record("gdn z", &z);
        super::trace::record("gdn a", &a);
        super::trace::record("gdn b", &b_proj);
        let conv_out = if decode_equivalent {
            conv1d_per_position(
                &conv_input,
                &self.conv1d_weight,
                self.conv_kernel_size,
                1,
                s,
            )
        } else {
            mlxcel_core::conv1d(&conv_input, &self.conv1d_weight, 1, 0, 1, self.conv_dim)
        };
        let conv_out = silu(&conv_out);
        super::trace::record("gdn conv", &conv_out);
        let split = |start: i32, stop: i32, heads: i32, dim: i32| {
            let part = mlxcel_core::slice(&conv_out, &[0, 0, start], &[b, s, stop]);
            mlxcel_core::reshape(&part, &[b, s, heads, dim])
        };
        let q = split(0, self.key_dim, self.num_k_heads, self.head_k_dim);
        let k = split(
            self.key_dim,
            2 * self.key_dim,
            self.num_k_heads,
            self.head_k_dim,
        );
        let v = split(
            2 * self.key_dim,
            self.conv_dim,
            self.num_v_heads,
            self.head_v_dim,
        );
        let (q, k) = normalize_qk(&q, &k);
        super::trace::record("gdn q", &q);
        super::trace::record("gdn k", &k);
        super::trace::record("gdn v", &v);

        let state = cache
            .as_ref()
            .and_then(|c| c.state_cache.as_ref())
            .filter(|state| mlxcel_core::array_shape(state)[0] == b)
            .map(|state| mlxcel_core::copy(state));
        if let Some(slot) = capture {
            *slot = Some(GdnBlockCapture {
                q: mlxcel_core::copy(&q),
                k: mlxcel_core::copy(&k),
                v: mlxcel_core::copy(&v),
                a: mlxcel_core::copy(&a),
                b: mlxcel_core::copy(&b_proj),
                init_state: state.as_ref().map(|state| mlxcel_core::copy(state)),
                conv_input: mlxcel_core::copy(&conv_input),
            });
        }
        // A decode-equivalent (speculative verify) block must equal the
        // single-token chain bit for bit. The precise Metal kernel already
        // gives a block the per-step rounding of single steps; on the ops
        // fallback only the chain-parity route runs a block of at most
        // `CHAIN_PARITY_SEQUENTIAL_MAX_T` rows as those same precise single
        // steps instead of the chunked scan (issue #4228). Prefill keeps the
        // precise entry and its chunked scan.
        let (out, new_state) = if decode_equivalent {
            gated_delta_update_chain_parity_with_options(
                &q,
                &k,
                &v,
                &a,
                &b_proj,
                &self.a_log,
                &self.dt_bias,
                state.as_deref(),
                None,
                PRECISE_CHAIN_PARITY,
            )
        } else {
            gated_delta_update_precise(
                &q,
                &k,
                &v,
                &a,
                &b_proj,
                &self.a_log,
                &self.dt_bias,
                state.as_deref(),
                None,
            )
        };
        super::trace::record("gdn y", &out);
        if let Some(c) = cache {
            c.state_cache = Some(new_state);
            c.advance(s);
        }

        let out = self.norm.forward(&out, &z);
        super::trace::record("gdn normed", &out);
        let out = mlxcel_core::reshape(&out, &[b, s, -1]);
        if decode_equivalent {
            super::linear::verify_rows_projection(&self.out_proj, &out)
        } else {
            self.out_proj.forward(&out)
        }
    }

    /// Rewind `cache` to the first `keep` positions of the block `capture`
    /// describes, dropping `trim = appended - keep` positions (issue #2880).
    ///
    /// The recurrence is replayed from the captured initial state over the
    /// accepted rows through the same chain-parity route the verify forward
    /// ran, so the replayed state is the state `keep` single steps would have
    /// left (the float32 state and the chain-parity route make a `T = keep`
    /// block and `keep` single steps agree on Metal and on the ops fallback,
    /// which the MTP exactness probe measures per checkpoint). The
    /// convolution window is the `kernel - 1` rows of the captured input that
    /// end at the last kept position.
    pub(crate) fn rollback(
        &self,
        cache: &mut GatedDeltaCache,
        capture: &GdnBlockCapture,
        keep: i32,
        trim: i32,
    ) {
        let n_keep = self.conv_kernel_size - 1;
        cache.state_cache = if keep == 0 {
            capture
                .init_state
                .as_ref()
                .map(|state| mlxcel_core::copy(state))
        } else {
            let rows = |x: &MlxArray| {
                let shape = mlxcel_core::array_shape(x);
                let mut stop = shape.clone();
                stop[1] = keep;
                mlxcel_core::slice(x, &vec![0; shape.len()], &stop)
            };
            let (_, state) = gated_delta_update_chain_parity_with_options(
                &rows(&capture.q),
                &rows(&capture.k),
                &rows(&capture.v),
                &rows(&capture.a),
                &rows(&capture.b),
                &self.a_log,
                &self.dt_bias,
                capture.init_state.as_deref(),
                None,
                PRECISE_CHAIN_PARITY,
            );
            Some(state)
        };
        let conv_shape = mlxcel_core::array_shape(&capture.conv_input);
        let window = mlxcel_core::slice(
            &capture.conv_input,
            &[0, keep, 0],
            &[conv_shape[0], keep + n_keep, conv_shape[2]],
        );
        cache.conv_state = Some(mlxcel_core::contiguous(&window, false));
        cache.offset -= trim;
    }
}
