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

//! Chunk-layout helpers for the gated delta-rule prefill (issue #3352).
//!
//! The prefill form processes `chunks` blocks of `chunk` rows in parallel:
//! activations are reshaped to `[chunks, Hv, chunk, *]`, the decay ratio
//! matrices are built from the cumulative log-gate, and the unit lower
//! triangular `(I + T)` system is solved by forward substitution. Everything
//! here is f32 and uses only ops that already lower on every IREE backend.

use super::builder::{Builder, Val};
use super::delta::DeltaGate;
use super::ssm::splat;

/// Zero every row `t >= real_len` of an activation, so a padded prefill cannot
/// inject work into the recurrence. `mask` is the `[T]` live predicate from
/// [`Builder::bit_mask`]. An ordinary row select fails to compile on IREE-Metal
/// for some capacities (scalar gate at 256, per-channel gate at one chunk).
pub(super) fn mask_rows(b: &mut Builder, x: &Val, mask: &Val) -> Val {
    let mask = b.broadcast(mask, &[0], x.ty.shape.clone());
    b.select_f32_bits(&mask, x, None)
}

/// Zero-pad the time axis to `rows`.
pub(super) fn pad_rows(b: &mut Builder, x: &Val, rows: usize) -> Val {
    let extra = rows - x.ty.shape[0];
    if extra == 0 {
        return x.clone();
    }
    let zero = b.const_f32(0.0);
    let rank = x.ty.shape.len();
    let mut high = vec![0; rank];
    high[0] = extra;
    b.pad(x, &zero, &vec![0; rank], &high)
}

/// `[T, Hv, D] -> [chunks, Hv, chunk, D]`.
pub(super) fn into_chunks(
    b: &mut Builder,
    x: &Val,
    chunks: usize,
    chunk: usize,
    heads: usize,
) -> Val {
    let d = x.ty.shape[2];
    let x = b.reshape(x, vec![chunks, chunk, heads, d]);
    b.transpose(&x, &[0, 2, 1, 3])
}

/// `[T, Hv] -> [chunks, Hv, chunk]`.
pub(super) fn into_chunks_gate(
    b: &mut Builder,
    x: &Val,
    chunks: usize,
    chunk: usize,
    heads: usize,
) -> Val {
    let x = b.reshape(x, vec![chunks, chunk, heads]);
    b.transpose(&x, &[0, 2, 1])
}

/// Lower-triangular `i >= j` mask broadcast to `[chunks, Hv, C, C]`.
fn lower_incl(b: &mut Builder, chunks: usize, heads: usize, c: usize) -> Val {
    let i = b.iota(c);
    let i = b.broadcast(&i, &[2], vec![chunks, heads, c, c]);
    let j = b.iota(c);
    let j = b.broadcast(&j, &[3], vec![chunks, heads, c, c]);
    b.compare("GE", &i, &j, "SIGNED")
}

/// `[chunks, Hv, C, C]` strict-lower mask (`r > j`).
fn strict_lower(b: &mut Builder, chunks: usize, heads: usize, c: usize) -> Val {
    let i = b.iota(c);
    let i = b.broadcast(&i, &[2], vec![chunks, heads, c, c]);
    let j = b.iota(c);
    let j = b.broadcast(&j, &[3], vec![chunks, heads, c, c]);
    b.compare("GT", &i, &j, "SIGNED")
}

/// `[chunks, Hv, C, C]` decay ratio `exp(L_r - L_j)` on (and below) the
/// diagonal, zero above it. Mirrors HF's `(diff.tril().exp()).tril()`.
pub(super) fn scalar_ratio(b: &mut Builder, l: &Val, chunks: usize, heads: usize, c: usize) -> Val {
    let shape = vec![chunks, heads, c, c];
    // Row r carries L_r (axis 2), column j carries L_j (axis 3).
    let rows = b.broadcast(l, &[0, 1, 2], shape.clone());
    let cols = b.broadcast(l, &[0, 1, 3], shape.clone());
    let diff = b.subtract(&rows, &cols);
    let mask = lower_incl(b, chunks, heads, c);
    let zeros = splat(b, 0.0, &shape);
    let masked = b.select(&mask, &diff, &zeros);
    let ratio = b.exponential(&masked);
    b.select(&mask, &ratio, &zeros)
}

/// Per-channel ratio `exp(L_r,d - L_j,d)` on and below the diagonal, zero above
/// it. Shape `[chunks, Hv, C, C, Dk]`.
pub(super) fn per_channel_ratio(
    b: &mut Builder,
    l: &Val,
    chunks: usize,
    heads: usize,
    c: usize,
    dk: usize,
) -> Val {
    let shape = vec![chunks, heads, c, c, dk];
    let rows = b.broadcast(l, &[0, 1, 2, 4], shape.clone());
    let cols = b.broadcast(l, &[0, 1, 3, 4], shape.clone());
    let diff = b.subtract(&rows, &cols);
    let mask = lower_incl(b, chunks, heads, c);
    let mask = b.broadcast(&mask, &[0, 1, 2, 3], shape.clone());
    let zeros = splat(b, 0.0, &shape);
    let masked = b.select(&mask, &diff, &zeros);
    let ratio = b.exponential(&masked);
    b.select(&mask, &ratio, &zeros)
}

/// Squeeze chunk axis 0 at `index`: `[chunks, ..] -> [..]`.
pub(super) fn squeeze_chunk(b: &mut Builder, x: &Val, index: usize) -> Val {
    let mut keep = vec![(index, index + 1)];
    for dim in 1..x.ty.shape.len() {
        keep.push((0, x.ty.shape[dim]));
    }
    let one = b.slice(x, &keep);
    b.reshape(&one, x.ty.shape[1..].to_vec())
}

/// `[chunks, Hv, 1]` (scalar) or `[chunks, Hv, 1, Dk]` (per channel) slice of
/// the cumulative log-decay holding its last chunk row.
pub(super) fn slice_last(b: &mut Builder, l: &Val, c: usize) -> Val {
    let shape = l.ty.shape.clone();
    let mut keep: Vec<(usize, usize)> = shape.iter().map(|&s| (0, s)).collect();
    keep[2] = (c - 1, c);
    b.slice(l, &keep)
}

/// `beta` broadcast over the row axis -> `[chunks,Hv,C,C]`.
fn beta_row(b: &mut Builder, beta: &Val, chunks: usize, heads: usize, c: usize) -> Val {
    b.broadcast(beta, &[0, 1, 2], vec![chunks, heads, c, c])
}

/// `beta` broadcast over the feature axis -> `[chunks,Hv,C,1]`.
fn beta_col(b: &mut Builder, beta: &Val, chunks: usize, heads: usize, c: usize) -> Val {
    b.broadcast(beta, &[0, 1, 2], vec![chunks, heads, c, 1])
}

/// Solve `(I + T) [Wv | R] = [beta*V | beta*gamma*K]` by forward substitution,
/// vectorized over chunks and heads.
///
/// `T` (`gate_matrix`) is the intra-chunk delta-rule matrix without beta and
/// without its strict-lower mask; both are applied here. Step `r` reads the
/// finished row `r` and removes its strictly-lower column from every later row,
/// so the whole `chunk`-step substitution is a fixed unroll independent of the
/// prompt length. Returns `(Wv [chunks,Hv,C,Dv], R [chunks,Hv,C,Dk])`.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_chunk_system(
    b: &mut Builder,
    gate_matrix: &Val,
    bc: &Val,
    vc: &Val,
    kc: &Val,
    gamma: &Val,
    chunks: usize,
    heads: usize,
    c: usize,
    dk: usize,
    dv: usize,
    gate: DeltaGate,
) -> (Val, Val) {
    let strict = strict_lower(b, chunks, heads, c);
    // The mask multiplies the matrix, so carry it as f32 rather than i1.
    let strict = b.convert(&strict, "f32");
    let beta_rows = beta_row(b, bc, chunks, heads, c);
    let weights = b.multiply(&beta_rows, gate_matrix);
    let weights = b.multiply(&weights, &strict);

    let beta_cols = beta_col(b, bc, chunks, heads, c);
    let beta_v = b.broadcast(&beta_cols, &[0, 1, 2, 3], vc.ty.shape.clone());
    let v_rhs = b.multiply(&beta_v, vc);
    let beta_k = b.broadcast(&beta_cols, &[0, 1, 2, 3], kc.ty.shape.clone());
    let k_rhs = match gate {
        DeltaGate::Scalar => {
            let gamma = b.broadcast(gamma, &[0, 1, 2], kc.ty.shape.clone());
            let gated_key = b.multiply(&gamma, kc);
            b.multiply(&beta_k, &gated_key)
        }
        DeltaGate::PerChannel => {
            let gated_key = b.multiply(gamma, kc);
            b.multiply(&beta_k, &gated_key)
        }
    };
    let total = dv + dk;
    let mut solved = b.concatenate(&v_rhs, &k_rhs, 3);
    for row in 0..c {
        let x_row = b.slice(
            &solved,
            &[(0, chunks), (0, heads), (row, row + 1), (0, total)],
        );
        let t_col = b.slice(&weights, &[(0, chunks), (0, heads), (0, c), (row, row + 1)]);
        let x_row = b.broadcast(&x_row, &[0, 1, 2, 3], vec![chunks, heads, c, total]);
        let t_col = b.broadcast(&t_col, &[0, 1, 2, 3], vec![chunks, heads, c, total]);
        let update = b.multiply(&t_col, &x_row);
        solved = b.subtract(&solved, &update);
    }
    let wv = b.slice(&solved, &[(0, chunks), (0, heads), (0, c), (0, dv)]);
    let r = b.slice(&solved, &[(0, chunks), (0, heads), (0, c), (dv, total)]);
    (wv, r)
}
