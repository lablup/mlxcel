// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Gated delta-rule primitive (epic #564, issue #3352).
//!
//! Qwen3-Next / Qwen3.5 (GatedDeltaNet) and Kimi-Linear (KDA) replace the
//! selective scan of a Mamba mixer with a matrix-valued delta-rule recurrence:
//! the carried state is `S [Hv, Dk, Dv]`, decayed by a log-gate, corrected by
//! the rank-one key/value delta, and read back through the query. Two gate
//! modes exist: `Scalar` (one log-decay per head, `g [.., Hv]`) and
//! `PerChannel` (one log-decay per key channel, `g [.., Hv, Dk]`, KDA).
//!
//! The one-step form follows HF `torch_recurrent_gated_delta_rule` exactly. The
//! whole-prompt form is the chunked delta rule with the intra-chunk triangular
//! system solved by forward substitution, mirroring HF
//! `torch_chunk_gated_delta_rule`: chunks are processed in parallel, then the
//! `T/chunk` inter-chunk states are scanned sequentially (as HF and MLX both
//! do). All arithmetic runs in f32.
//!
//! Padded prefill rows (`t >= real_len`) get `g = 0` and `beta = 0`, so their
//! chunk rows are inert: the triangular system leaves them at the identity row
//! and they never advance the state. The state tensor order the model layers
//! carry is `delta_s [L, Hv, Dk, Dv]` f32 then `delta_conv [L, K-1, conv_dim]`
//! f32; the short causal conv itself reuses
//! [`conv1d_causal_prefill`](super::ssm::conv1d_causal_prefill),
//! [`conv1d_tail`](super::ssm::conv1d_tail) and
//! [`conv1d_causal_step`](super::ssm::conv1d_causal_step) from `ssm.rs`.

use super::builder::{Builder, Val};
use super::delta_chunk::{
    into_chunks, into_chunks_gate, mask_rows, pad_rows, per_channel_ratio, scalar_ratio,
    slice_last, squeeze_chunk,
};
use super::ssm::{splat, to_f32};
use super::ssm_scan::prefix_add;

/// Chunk length of the parallel prefill scan; MLX's `gated_delta_chunked`
/// uses the same 64 and it keeps the intra-chunk `C x C` matrices small.
#[cfg_attr(not(any(feature = "iree", test)), allow(dead_code))]
pub(crate) const DELTA_DEFAULT_CHUNK: usize = 64;

/// The log-decay gate's granularity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeltaGate {
    /// `g: [.., Hv]`, one log-decay per head (Qwen3-Next / Qwen3.5).
    Scalar,
    /// `g: [.., Hv, Dk]`, one log-decay per key channel (Kimi-Linear KDA).
    PerChannel,
}

impl DeltaGate {
    /// Parse the probe's spelling.
    #[cfg_attr(not(any(feature = "iree", test)), allow(dead_code))]
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        match text {
            "scalar" => Ok(Self::Scalar),
            "per_channel" | "per-channel" => Ok(Self::PerChannel),
            other => Err(format!(
                "unknown delta gate {other:?}; use scalar or per_channel"
            )),
        }
    }

    /// The spike's spelling.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::PerChannel => "per_channel",
        }
    }
}

/// The delta-rule layer's dimensions and options.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaConfig {
    /// `Hk`: query/key heads before the repeat to `Hv`.
    pub n_k_heads: usize,
    /// `Hv`: value heads, also the state's head axis.
    pub n_v_heads: usize,
    /// `Dk`: key/query head width, also the state's row axis.
    pub head_k_dim: usize,
    /// `Dv`: value head width, also the state's column axis.
    pub head_v_dim: usize,
    pub gate: DeltaGate,
    /// Chunk length of the prefill scan.
    pub chunk: usize,
    /// Short causal conv width before the recurrence (used by the model layer;
    /// the primitive itself starts after the conv).
    pub conv_kernel: usize,
    /// L2-normalize `q` and `k` per head before the update.
    pub use_qk_l2norm: bool,
}

impl DeltaConfig {
    /// A small config the emit tests and the dump test use.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn tiny(gate: DeltaGate) -> Self {
        Self {
            n_k_heads: 2,
            n_v_heads: 4,
            head_k_dim: 8,
            head_v_dim: 8,
            gate,
            chunk: DELTA_DEFAULT_CHUNK,
            conv_kernel: 4,
            use_qk_l2norm: true,
        }
    }

    /// Check the structure a config.json will provide (#3353/#3354), including
    /// the overflow products that must not satisfy the head-repeat condition.
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.head_k_dim == 0 || self.head_v_dim == 0 {
            return Err("delta head dims must be positive".to_string());
        }
        if self.n_v_heads == 0 || self.n_k_heads == 0 {
            return Err("delta head counts must be positive".to_string());
        }
        if self.n_v_heads < self.n_k_heads || !self.n_v_heads.is_multiple_of(self.n_k_heads) {
            return Err(format!(
                "delta n_v_heads={} must be a positive multiple of n_k_heads={}",
                self.n_v_heads, self.n_k_heads
            ));
        }
        if self.chunk == 0 {
            return Err("delta chunk must be positive".to_string());
        }
        // A chunk longer than this makes the unrolled substitution graph larger
        // than any real layer; reject it before it is emitted.
        if self.chunk > 256 {
            return Err(format!("delta chunk={} exceeds 256", self.chunk));
        }
        if self.conv_kernel < 2 {
            return Err(format!(
                "delta conv_kernel={} must be at least 2",
                self.conv_kernel
            ));
        }
        if self
            .n_v_heads
            .checked_mul(self.head_k_dim)
            .and_then(|n| n.checked_mul(self.head_v_dim))
            .is_none()
        {
            return Err("delta state shape overflows usize".to_string());
        }
        // The widths `conv_dim` and `conv_state_dims` form unchecked.
        let conv_dim = match self.gate {
            DeltaGate::Scalar => self
                .n_k_heads
                .checked_mul(self.head_k_dim)
                .and_then(|key| key.checked_mul(2))
                .zip(self.n_v_heads.checked_mul(self.head_v_dim))
                .and_then(|(keys, value)| keys.checked_add(value)),
            DeltaGate::PerChannel => self
                .n_v_heads
                .checked_mul(self.head_k_dim)
                .and_then(|width| width.checked_mul(3)),
        };
        if conv_dim
            .and_then(|width| width.checked_mul(self.conv_kernel))
            .is_none()
        {
            return Err("delta short conv width overflows usize".to_string());
        }
        Ok(())
    }

    fn dims(&self) -> (usize, usize, usize) {
        (self.n_v_heads, self.head_k_dim, self.head_v_dim)
    }

    /// `key_dim = Hk * Dk`, the query/key projection width.
    pub(crate) fn key_dim(&self) -> usize {
        self.n_k_heads * self.head_k_dim
    }

    /// `value_dim = Hv * Dv`, the value / gate projection width.
    pub(crate) fn value_dim(&self) -> usize {
        self.n_v_heads * self.head_v_dim
    }

    /// `Hv * Dk`, the width of each of the q/k/v projection streams the KDA
    /// mixer convolves (`delta_projection_dim` in the reference model).
    pub(crate) fn projection_dim(&self) -> usize {
        self.n_v_heads * self.head_k_dim
    }

    /// The short conv's channel count. A scalar-gated GatedDeltaNet layer
    /// (Qwen3-Next / Qwen3.5) convolves `[q | k | v]` of width
    /// `2 * key_dim + value_dim`; a per-channel KDA layer (Kimi-Linear)
    /// convolves three `Hv * Dk` streams, `3 * projection_dim`.
    pub(crate) fn conv_dim(&self) -> usize {
        match self.gate {
            DeltaGate::Scalar => 2 * self.key_dim() + self.value_dim(),
            DeltaGate::PerChannel => 3 * self.projection_dim(),
        }
    }

    /// Per-layer recurrent state shape `[Hv, Dk, Dv]`.
    pub(crate) fn state_dims(&self) -> Vec<usize> {
        let (hv, dk, dv) = self.dims();
        vec![hv, dk, dv]
    }

    /// Per-layer conv tail shape `[K-1, conv_dim]`.
    pub(crate) fn conv_state_dims(&self) -> Vec<usize> {
        vec![self.conv_kernel - 1, self.conv_dim()]
    }

    /// The log-decay gate's trailing shape for `rows` rows.
    pub(crate) fn gate_shape(&self, rows: usize) -> Vec<usize> {
        let (hv, dk, _) = self.dims();
        match self.gate {
            DeltaGate::Scalar => vec![rows, hv],
            DeltaGate::PerChannel => vec![rows, hv, dk],
        }
    }
}

/// L2-normalize over the last axis with HF's `eps = 1e-6`.
fn l2norm(b: &mut Builder, x: &Val) -> Val {
    let rank = x.ty.shape.len();
    let last = rank - 1;
    let square = b.multiply(x, x);
    let zero = b.const_f32(0.0);
    let sum = b.reduce_add(&square, last, &zero);
    let eps = splat(b, 1e-6, &sum.ty.shape);
    let stabilized = b.add(&sum, &eps);
    let inverse = b.rsqrt(&stabilized);
    let lead: Vec<usize> = (0..rank - 1).collect();
    let inverse = b.broadcast(&inverse, &lead, x.ty.shape.clone());
    b.multiply(x, &inverse)
}

/// Apply the optional qk L2 norm and the `1/sqrt(Dk)` query scale.
fn prepare_qk(b: &mut Builder, c: &DeltaConfig, q: &Val, k: &Val) -> (Val, Val) {
    let (q, k) = if c.use_qk_l2norm {
        (l2norm(b, q), l2norm(b, k))
    } else {
        (q.clone(), k.clone())
    };
    let scale = splat(b, 1.0 / (c.head_k_dim as f32).sqrt(), &q.ty.shape);
    (b.multiply(&q, &scale), k)
}

/// One delta-rule step. Shapes: `q`/`k` `[B,Hv,Dk]`, `v` `[B,Hv,Dv]`, `g`
/// `[B,Hv]` (scalar) or `[B,Hv,Dk]` (per channel), `beta` `[B,Hv]`, state
/// `s` `[B,Hv,Dk,Dv]` f32. Returns `(o [B,Hv,Dv], s' [B,Hv,Dk,Dv])`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn delta_step(
    b: &mut Builder,
    c: &DeltaConfig,
    q: &Val,
    k: &Val,
    v: &Val,
    g: &Val,
    beta: &Val,
    s: &Val,
) -> (Val, Val) {
    let (hv, dk, dv) = c.dims();
    let batch = q.ty.shape[0];
    let [q, k, v, g, beta, s] = [q, k, v, g, beta, s].map(|x| to_f32(b, x));
    let (q, k) = prepare_qk(b, c, &q, &k);

    let state_shape = vec![batch, hv, dk, dv];
    let decay = b.exponential(&g);
    let decay = match c.gate {
        // One log-decay per head: broadcast over both key and value axes.
        DeltaGate::Scalar => b.broadcast(&decay, &[0, 1], state_shape.clone()),
        // One log-decay per key channel: broadcast over the value axis only.
        DeltaGate::PerChannel => b.broadcast(&decay, &[0, 1, 2], state_shape.clone()),
    };
    let decayed = b.multiply(&s, &decay);

    // kv_mem = k^T S  -> [B,Hv,Dv]
    let kv_mem = b.dot_general_keep_f32(
        &decayed,
        &k,
        &[0, 1],
        &[0, 1],
        &[2],
        &[2],
        vec![batch, hv, dv],
    );
    let beta = b.broadcast(&beta, &[0, 1], vec![batch, hv, dv]);
    let residual = b.subtract(&v, &kv_mem);
    let delta = b.multiply(&residual, &beta);

    // S' = decayed + k outer delta
    let key = b.broadcast(&k, &[0, 1, 2], state_shape.clone());
    let delta = b.broadcast(&delta, &[0, 1, 3], state_shape.clone());
    let update = b.multiply(&key, &delta);
    let next = b.add(&decayed, &update);

    // o = q^T S'
    let o = b.dot_general_keep_f32(&next, &q, &[0, 1], &[0, 1], &[2], &[2], vec![batch, hv, dv]);
    (o, next)
}

/// Chunked delta-rule prefill. Shapes: `q`/`k` `[T,Hv,Dk]`, `v` `[T,Hv,Dv]`,
/// `g` `[T,Hv]` (scalar) or `[T,Hv,Dk]` (per channel), `beta` `[T,Hv]`,
/// `s0` `[Hv,Dk,Dv]` f32, `real_len` scalar. Returns `(o [T,Hv,Dv], s_T)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn delta_prefill(
    b: &mut Builder,
    c: &DeltaConfig,
    q: &Val,
    k: &Val,
    v: &Val,
    g: &Val,
    beta: &Val,
    s0: &Val,
    real_len: &Val,
) -> (Val, Val) {
    let (hv, dk, dv) = c.dims();
    let t = q.ty.shape[0];
    let [q, k, v, g, beta, s0] = [q, k, v, g, beta, s0].map(|x| to_f32(b, x));
    let (q, k) = prepare_qk(b, c, &q, &k);

    // Padded rows are inert: g = 0 (no decay) and beta = 0 (no update). The
    // activations are zeroed too, so arbitrary padding values cannot leak NaNs.
    let rows = b.iota(t);
    let limit = b.broadcast(real_len, &[], vec![t]);
    let live = b.compare("LT", &rows, &limit, "SIGNED");
    let inputs = [&q, &k, &v, &g, &beta];
    let [q, k, v, g, beta] = match c.gate {
        DeltaGate::Scalar => {
            // Only the scalar-gate graph hits the Metal row-select failure.
            let mask = b.bit_mask(&live);
            inputs.map(|x| {
                let row_mask = b.broadcast(&mask, &[0], x.ty.shape.clone());
                b.select_f32_bits(&row_mask, x, None)
            })
        }
        DeltaGate::PerChannel => inputs.map(|x| mask_rows(b, x, &live)),
    };

    let cc = c.chunk;
    let chunks = t.div_ceil(cc);
    let tp = chunks * cc;
    let (q, k, v, g, beta) = (
        pad_rows(b, &q, tp),
        pad_rows(b, &k, tp),
        pad_rows(b, &v, tp),
        pad_rows(b, &g, tp),
        pad_rows(b, &beta, tp),
    );

    let qc = into_chunks(b, &q, chunks, cc, hv);
    let kc = into_chunks(b, &k, chunks, cc, hv);
    let vc = into_chunks(b, &v, chunks, cc, hv);
    let bc = into_chunks_gate(b, &beta, chunks, cc, hv);
    let log_gate = match c.gate {
        DeltaGate::Scalar => into_chunks_gate(b, &g, chunks, cc, hv),
        DeltaGate::PerChannel => into_chunks(b, &g, chunks, cc, hv),
    };

    // Inclusive cumulative log-decay, then the decay itself.
    let l = prefix_add(b, &log_gate, 2);
    let gamma = b.exponential(&l);
    let last = slice_last(b, &l, cc);

    // Intra-chunk delta-rule matrix (I + T), and the query/key product matrix.
    let (weights, qk) = match c.gate {
        DeltaGate::Scalar => {
            let ratio = scalar_ratio(b, &l, chunks, hv, cc);
            let kk = b.dot_general_keep_f32(
                &kc,
                &kc,
                &[0, 1],
                &[0, 1],
                &[3],
                &[3],
                vec![chunks, hv, cc, cc],
            );
            let qk = b.dot_general_keep_f32(
                &qc,
                &kc,
                &[0, 1],
                &[0, 1],
                &[3],
                &[3],
                vec![chunks, hv, cc, cc],
            );
            (b.multiply(&kk, &ratio), b.multiply(&qk, &ratio))
        }
        DeltaGate::PerChannel => {
            let ratio = per_channel_ratio(b, &l, chunks, hv, cc, dk);
            let shape = vec![chunks, hv, cc, cc, dk];
            let key_rows = b.broadcast(&kc, &[0, 1, 2, 4], shape.clone());
            let key_cols = b.broadcast(&kc, &[0, 1, 3, 4], shape.clone());
            let query_rows = b.broadcast(&qc, &[0, 1, 2, 4], shape.clone());
            let key_kk = b.multiply(&key_rows, &key_cols);
            let weighted_k = b.multiply(&ratio, &key_kk);
            let key_qk = b.multiply(&query_rows, &key_cols);
            let weighted_q = b.multiply(&ratio, &key_qk);
            let zero = b.const_f32(0.0);
            let kk = b.reduce_add(&weighted_k, 4, &zero);
            let qk = b.reduce_add(&weighted_q, 4, &zero);
            (kk, qk)
        }
    };
    // Solve the unit lower triangular system for Wv and R.
    let (wv, r) = super::delta_chunk::solve_chunk_system(
        b, &weights, &bc, &vc, &kc, &gamma, chunks, hv, cc, dk, dv, c.gate,
    );

    // kd = k * exp(L_last - L); per-chunk state operators.
    let last_full = match c.gate {
        DeltaGate::Scalar => b.broadcast(&last, &[0, 1, 2], l.ty.shape.clone()),
        DeltaGate::PerChannel => b.broadcast(&last, &[0, 1, 2, 3], l.ty.shape.clone()),
    };
    let to_last = b.subtract(&last_full, &l);
    let kd = match c.gate {
        DeltaGate::Scalar => {
            let d = b.exponential(&to_last);
            let d = b.broadcast(&d, &[0, 1, 2], kc.ty.shape.clone());
            b.multiply(&kc, &d)
        }
        DeltaGate::PerChannel => {
            let exponent = b.exponential(&to_last);
            b.multiply(&kc, &exponent)
        }
    };
    // The state scan only needs the chunk's summed key/value update, which
    // `kd^T v_new` forms directly; no separate `kd^T R` operator is kept.

    // Output operators: Pmat = (q k^T) * ratio (lower incl.), qeff = q * gamma.
    let qeff = match c.gate {
        DeltaGate::Scalar => {
            let gamma = b.broadcast(&gamma, &[0, 1, 2], qc.ty.shape.clone());
            b.multiply(&qc, &gamma)
        }
        DeltaGate::PerChannel => b.multiply(&qc, &gamma),
    };
    let pmat = qk;

    // The last row of each chunk's cumulative decay, one entry per chunk.
    let gamma_l = slice_last(b, &gamma, cc);
    let gamma_l = match c.gate {
        DeltaGate::Scalar => {
            let shape = gamma_l.ty.shape.clone();
            b.reshape(&gamma_l, vec![shape[0], shape[1]])
        }
        DeltaGate::PerChannel => {
            let shape = gamma_l.ty.shape.clone();
            b.reshape(&gamma_l, vec![shape[0], shape[1], shape[3]])
        }
    };

    // Sequential inter-chunk scan: S_n = the state entering chunk n.
    let mut state = s0.clone();
    let mut outputs: Vec<Val> = Vec::with_capacity(chunks);
    for chunk in 0..chunks {
        let pmat_n = squeeze_chunk(b, &pmat, chunk);
        let qeff_n = squeeze_chunk(b, &qeff, chunk);
        let wv_n = squeeze_chunk(b, &wv, chunk);
        let r_n = squeeze_chunk(b, &r, chunk);
        let kd_n = squeeze_chunk(b, &kd, chunk);
        let gamma_n = squeeze_chunk(b, &gamma_l, chunk);

        let correction =
            b.dot_general_keep_f32(&r_n, &state, &[0], &[0], &[2], &[1], vec![hv, cc, dv]);
        let v_new = b.subtract(&wv_n, &correction);
        let from_state =
            b.dot_general_keep_f32(&qeff_n, &state, &[0], &[0], &[2], &[1], vec![hv, cc, dv]);
        let from_chunk =
            b.dot_general_keep_f32(&pmat_n, &v_new, &[0], &[0], &[2], &[1], vec![hv, cc, dv]);
        outputs.push(b.add(&from_state, &from_chunk));

        let state_shape = vec![hv, dk, dv];
        let decay = match c.gate {
            DeltaGate::Scalar => b.broadcast(&gamma_n, &[0], state_shape.clone()),
            DeltaGate::PerChannel => b.broadcast(&gamma_n, &[0, 1], state_shape.clone()),
        };
        let decayed = b.multiply(&state, &decay);
        // kd^T v_new already carries `-kd^T R S`, so the chunk's key/value
        // correction must not be subtracted a second time here.
        let added = b.dot_general_keep_f32(&kd_n, &v_new, &[0], &[0], &[1], &[1], state_shape);
        state = b.add(&decayed, &added);
    }

    let mut y = outputs[0].clone();
    for output in &outputs[1..] {
        y = b.concatenate(&y, output, 1);
    }
    let y = b.transpose(&y, &[1, 0, 2]);
    let y = if tp == t {
        y
    } else {
        b.slice(&y, &[(0, t), (0, hv), (0, dv)])
    };
    (y, state)
}
