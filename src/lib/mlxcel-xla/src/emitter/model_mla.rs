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

//! The latent-to-key/value factors of an MLA layer, shared by every MLA family
//! (issues #4197 and #4251).
//!
//! The cache holds one latent `c` per token. Its per-head keys and values are
//! `W_UK c` and `W_UV c`, and a layer can use the two factors in two ways:
//!
//! - **expanded** ([`expand`]): form the keys and values of every cached
//!   position, then attend. Prefill does this, where one expansion serves every
//!   query of the prompt.
//! - **absorbed** ([`absorbed_scores`], [`absorbed_context`]): fold the
//!   factors into the query and the attention output and attend over the latent
//!   itself. A decode step has one query per sequence, so it skips an expansion
//!   that grows with the context capacity:
//!
//! ```text
//!   score:  q_nope . (W_UK c)  ==  (W_UK^T q_nope) . c
//!   output: attn @ (W_UV c)    ==  (attn @ c) @ W_UV
//! ```
//!
//! `mlxcel_core::mla` documents the identity and serves it on the MLX path.
//! The two forms are equal in exact arithmetic and differ by rounding.

use super::*;

/// One per-head latent factor, `W_UK` or `W_UV`, with the position of each
/// logical axis. The checkpoint layouts order the axes differently, and the
/// contractions name them instead of transposing the weight.
pub(super) struct HeadFactor {
    w: Val,
    head: usize,
    rank: usize,
    width: usize,
}

impl HeadFactor {
    /// The per-head output width: `qk_nope_head_dim` or `v_head_dim`.
    fn out_width(&self) -> usize {
        self.w.ty.shape[self.width]
    }

    fn heads(&self) -> usize {
        self.w.ty.shape[self.head]
    }

    fn latent_rank(&self) -> usize {
        self.w.ty.shape[self.rank]
    }
}

/// The `(W_UK, W_UV)` factors of a layer, as views of its expansion weights.
///
/// A split checkpoint (GLM-4.7-Flash's mlx-lm conversion, Kimi-Linear) ships
/// them as `embed_q` `[n_q, kv_lora_rank, qk_nope]` and `unembed_out`
/// `[n_q, v_head, kv_lora_rank]`, never transposed by the loader. A fused
/// `kv_b_proj` arrives in the graph's projection layout: the checkpoint's
/// `[n_q * (nope + v), kv_lora_rank]` under [`ProjectionLayout::OutIn`] (the
/// ragged batch engine), and its upload-time transpose
/// `[kv_lora_rank, n_q * (nope + v)]` under [`ProjectionLayout::InOut`] (the
/// single-sequence engine, issue #2859). Each layout is split into its key and
/// value rows along its own axes. Reshaping the transposed weight as if it were
/// `OutIn` scrambles every head (issue #3364: the production CLI repeated one
/// token while the batch-engine gate passed).
pub(super) fn latent_factors(
    b: &mut Builder,
    c: &Config,
    mw: &MlaLayerW,
) -> (HeadFactor, HeadFactor) {
    if let (Some(embed_q), Some(unembed_out)) = (mw.embed_q.as_ref(), mw.unembed_out.as_ref()) {
        let key = HeadFactor {
            w: embed_q.clone(),
            head: 0,
            rank: 1,
            width: 2,
        };
        let value = HeadFactor {
            w: unembed_out.clone(),
            head: 0,
            width: 1,
            rank: 2,
        };
        return (key, value);
    }
    let m = c.mla.expect("MLA config");
    let kv_b = mw.kv_b.as_ref().expect("MLA fused latent expansion");
    let (heads, nope, rank) = (c.n_q, m.qk_nope_head_dim, m.kv_lora_rank);
    let rows = nope + m.v_head_dim;
    match b.projection_layout() {
        ProjectionLayout::OutIn => {
            let weights = b.reshape(kv_b, vec![heads, rows, rank]);
            let mut factor = |range: (usize, usize)| HeadFactor {
                w: b.slice(&weights, &[(0, heads), range, (0, rank)]),
                head: 0,
                width: 1,
                rank: 2,
            };
            (factor((0, nope)), factor((nope, rows)))
        }
        ProjectionLayout::InOut => {
            let weights = b.reshape(kv_b, vec![rank, heads, rows]);
            let mut factor = |range: (usize, usize)| HeadFactor {
                w: b.slice(&weights, &[(0, rank), (0, heads), range]),
                rank: 0,
                head: 1,
                width: 2,
            };
            (factor((0, nope)), factor((nope, rows)))
        }
    }
}

/// Expand `latent` (`[S, R]`, or `[B, S, R]` for the ragged graph) through one
/// factor into `[.., n_q, width]` keys or values.
pub(super) fn expand(b: &mut Builder, latent: &Val, factor: &HeadFactor) -> Val {
    let latent_axis = latent.ty.shape.len() - 1;
    let mut out = latent.ty.shape[..latent_axis].to_vec();
    out.extend([factor.heads(), factor.out_width()]);
    b.dot_general(
        latent,
        &factor.w,
        &[],
        &[],
        &[latent_axis],
        &[factor.rank],
        out,
    )
}

// The absorbed contractions put their large operand, the factor or the cached
// slab, on the left and transpose the small result back. IREE 3.14.0 tiles the
// CUDA dispatch by the left operand's rows. With the few query heads there
// instead, a 2048-row score took 1.9 ms against 0.06 ms, and a context 3.0 ms
// against 0.14 ms (GB10, 16 heads, f32, issue #4251).

/// Multiply each head of `x` (`[n_q, from]`, or `[B, n_q, from]`) by that
/// head's factor, contracting `x`'s last axis with the factor's `from` axis and
/// leaving `to` as the last axis.
fn per_head(b: &mut Builder, x: &Val, factor: &HeadFactor, from_axis: usize, to: usize) -> Val {
    let heads = factor.heads();
    match x.ty.shape[..] {
        [_, _] => b.dot_general(
            &factor.w,
            x,
            &[factor.head],
            &[0],
            &[from_axis],
            &[1],
            vec![heads, to],
        ),
        [bsz, _, _] => {
            let by_head = b.dot_general(
                &factor.w,
                x,
                &[factor.head],
                &[1],
                &[from_axis],
                &[2],
                vec![heads, to, bsz],
            );
            b.transpose(&by_head, &[2, 0, 1])
        }
        _ => unreachable!("an absorbed operand is [n_q, d] or [B, n_q, d]"),
    }
}

/// Contract the last axis of `x` (`[n_q, _]` or `[B, n_q, _]`) with the
/// `positions` or the `features` of a cached slab (`[S, d]` or `[B, S, d]`),
/// leaving the slab's other axis last.
fn over_slab(b: &mut Builder, x: &Val, slab: &Val, positions: bool) -> Val {
    let (batch, order): (&[usize], &[usize]) = match x.ty.shape.len() {
        2 => (&[], &[1, 0]),
        _ => (&[0], &[0, 2, 1]),
    };
    let rows = batch.len();
    let (contracted, kept) = if positions {
        (rows, rows + 1)
    } else {
        (rows + 1, rows)
    };
    let mut out = slab.ty.shape[..rows].to_vec();
    out.extend([slab.ty.shape[kept], x.ty.shape[rows]]);
    let by_slab = b.dot_general(slab, x, batch, batch, &[contracted], &[rows + 1], out);
    b.transpose(&by_slab, order)
}

/// The absorbed decode scores `(q_nope W_UK) . c + q_pe . k_pe`, unscaled and
/// unmasked: `[n_q, S]` for the single-sequence graph, `[B, n_q, S]` for the
/// ragged one.
pub(super) fn absorbed_scores(
    b: &mut Builder,
    key: &HeadFactor,
    (q_nope, q_pe): (&Val, &Val),
    (latent, pe): (&Val, &Val),
) -> Val {
    let q_absorbed = per_head(b, q_nope, key, key.width, key.latent_rank());
    let nope = over_slab(b, &q_absorbed, latent, false);
    let rotary = over_slab(b, q_pe, pe, false);
    b.add(&nope, &rotary)
}

/// The absorbed decode attention output `(attn @ c) W_UV`, `[n_q, v_head]` or
/// `[B, n_q, v_head]`.
pub(super) fn absorbed_context(
    b: &mut Builder,
    value: &HeadFactor,
    attention: &Val,
    latent: &Val,
) -> Val {
    let context = over_slab(b, attention, latent, true);
    per_head(b, &context, value, value.rank, value.out_width())
}
