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

//! Per-layer input embeddings (PLE), shared by the Gemma 3n emitter and the
//! dense attention core (Gemma 4 E2B / E4B, #4234).
//!
//! A PLE model gives every layer its own small embedding of the input token.
//! The input head builds a `[rows, layers, width]` tensor once per token:
//!
//! ```text
//! tok  = embed_tokens_per_layer[t] * sqrt(width)
//! proj = per_layer_projection_norm(per_layer_model_projection(h0) * hidden^-0.5)
//! ple  = (proj + tok) * 2^-0.5
//! ```
//!
//! and each layer gates its slice into the residual stream:
//!
//! ```text
//! post_per_layer_input_norm(per_layer_projection(gelu(per_layer_input_gate(x)) * ple[layer]))
//! ```
//!
//! The op order is written once here. What differs between the two families
//! is the arithmetic carrier: Gemma 3n rounds every activation to BF16 and
//! has its own projection and norm kernels, the dense core computes in the
//! builder's precision. A family supplies those through [`PleOps`], so the
//! Gemma 3n graphs keep their BF16 boundaries byte for byte.

use super::builder::{Builder, Val};
use super::moe_packed::PackedProj;

/// The PLE sizes of a dense-core config (`hidden_size_per_layer_input`,
/// `vocab_size_per_layer_input`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerLayerInput {
    /// Width of one layer's embedding.
    pub width: usize,
    /// Rows of `embed_tokens_per_layer`.
    pub vocab: usize,
}

/// The arithmetic a family runs the shared PLE op order on.
pub(super) trait PleOps {
    /// A scalar constant in the activation carrier.
    fn scalar(&self, b: &mut Builder, value: f32) -> Val;
    /// Pin an activation to the carrier dtype; the identity for a family
    /// without an explicit carrier.
    fn round(&self, b: &mut Builder, value: Val) -> Val;
    /// The `2^-0.5` scalar the head scales the summed embeddings by.
    fn inv_sqrt2(&self, b: &mut Builder) -> Val;
    /// `x @ weight^T` at the rank of `x`.
    fn linear(&self, b: &mut Builder, x: &Val, weight: &Val) -> Val;
    /// `per_layer_projection_norm` over the last axis of `[rows, layers, width]`.
    fn projection_norm(&self, b: &mut Builder, x: &Val, weight: &Val) -> Val;
    /// `gelu_tanh(gate) * ple`.
    fn gelu_mul(&self, b: &mut Builder, gate: &Val, ple: &Val) -> Val;
    /// `post_per_layer_input_norm` over the hidden axis.
    fn gate_norm(&self, b: &mut Builder, x: &Val, weight: &Val) -> Val;
}

/// The sizes the input head is built for.
#[derive(Clone, Copy, Debug)]
pub(super) struct PleHeadDims {
    pub rows: usize,
    pub layers: usize,
    pub width: usize,
    pub hidden: usize,
    pub vocab: usize,
}

/// `embed_tokens_per_layer`, `[vocab, layers * width]`: the largest tensor of a
/// Gemma 4 E2B / E4B checkpoint, of which a graph reads one row per token.
pub(super) enum PleTable {
    /// The f32 table.
    Dense(Val),
    /// The checkpoint's affine triple; the gathered rows are dequantized in
    /// the graph (issue #4250).
    Packed(PackedProj),
}

impl PleTable {
    /// The rows `idx` (`[rows, 1]` i32) as f32.
    fn gather(&self, b: &mut Builder, idx: &Val) -> Val {
        match self {
            Self::Dense(table) => b.gather(table, idx),
            Self::Packed(table) => table.gather_matrix_rows(b, idx),
        }
    }
}

/// The model-level PLE tensors.
pub(super) struct PleHeadWeights<'a> {
    /// `embed_tokens_per_layer`.
    pub token_table: &'a PleTable,
    /// `per_layer_model_projection`, `[layers * width, hidden]`.
    pub projection: &'a Val,
    /// `per_layer_projection_norm.weight`, `[width]`.
    pub projection_norm: &'a Val,
}

/// One layer's PLE gate tensors.
pub(super) struct PleGateWeights<'a> {
    /// `per_layer_input_gate`, `[width, hidden]`.
    pub gate: &'a Val,
    /// `per_layer_projection`, `[hidden, width]`.
    pub projection: &'a Val,
    /// `post_per_layer_input_norm.weight`, `[hidden]`.
    pub norm: &'a Val,
}

/// Build the dense `[rows, layers, width]` PLE tensor from `tokens` (`[rows]`
/// i32) and the scaled input embeddings (`[rows, hidden]`). A token id outside
/// `[0, vocab)` reads row 0 of the table.
pub(super) fn input_head(
    b: &mut Builder,
    ops: &impl PleOps,
    dims: PleHeadDims,
    tokens: &Val,
    embeddings: &Val,
    weights: &PleHeadWeights<'_>,
) -> Val {
    let PleHeadDims {
        rows,
        layers,
        width,
        hidden,
        vocab,
    } = dims;
    let ple_width = layers * width;
    let limit = b.const_i32(vocab as i32);
    let limit = b.broadcast(&limit, &[], vec![rows]);
    let zero_i = b.const_i32(0);
    let zero_ids = b.broadcast(&zero_i, &[], vec![rows]);
    let nonnegative = b.compare("GE", tokens, &zero_ids, "SIGNED");
    let below = b.compare("LT", tokens, &limit, "SIGNED");
    let valid = b.select(&nonnegative, &below, &nonnegative);
    let safe = b.select(&valid, tokens, &zero_ids);
    let safe = b.reshape(&safe, vec![rows, 1]);
    let token_ple = weights.token_table.gather(b, &safe);
    let token_scale = ops.scalar(b, (width as f32).sqrt());
    let token_scale = b.broadcast(&token_scale, &[], vec![rows, ple_width]);
    let token_ple = b.multiply(&token_ple, &token_scale);
    let token_ple = ops.round(b, token_ple);

    let projected = ops.linear(b, embeddings, weights.projection);
    let model_scale = ops.scalar(b, (hidden as f32).sqrt().recip());
    let model_scale = b.broadcast(&model_scale, &[], vec![rows, ple_width]);
    let projected = b.multiply(&projected, &model_scale);
    let projected = ops.round(b, projected);
    let projected = b.reshape(&projected, vec![rows, layers, width]);
    let projected = ops.projection_norm(b, &projected, weights.projection_norm);
    let token_ple = b.reshape(&token_ple, vec![rows, layers, width]);
    let inv_sqrt2 = ops.inv_sqrt2(b);
    let inv = b.broadcast(&inv_sqrt2, &[], vec![rows, layers, width]);
    let combined = b.add(&projected, &token_ple);
    let combined = ops.round(b, combined);
    let combined = b.multiply(&combined, &inv);
    ops.round(b, combined)
}

/// Layer `layer`'s gated PLE contribution for the stream `x`
/// (`[.., hidden]`), read from the dense `[rows, layers, width]` tensor. The
/// caller adds the result to its residual stream.
pub(super) fn layer_gate(
    b: &mut Builder,
    ops: &impl PleOps,
    dense_ple: &Val,
    layer: usize,
    x: &Val,
    weights: &PleGateWeights<'_>,
) -> Val {
    let rows = dense_ple.ty.shape[0];
    let width = dense_ple.ty.shape[2];
    let ple = b.slice(dense_ple, &[(0, rows), (layer, layer + 1), (0, width)]);
    // The slice at the rank of `x`: `[rows, width]`, or `[width]` for a
    // rank-reduced single-token stream.
    let mut shape = x.ty.shape.clone();
    if let Some(last) = shape.last_mut() {
        *last = width;
    }
    let ple = b.reshape(&ple, shape);
    let gate = ops.linear(b, x, weights.gate);
    let injected = ops.gelu_mul(b, &gate, &ple);
    let injected = ops.linear(b, &injected, weights.projection);
    ops.gate_norm(b, &injected, weights.norm)
}
