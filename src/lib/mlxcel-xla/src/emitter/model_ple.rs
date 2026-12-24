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

//! Per-layer input embeddings on the dense attention core (Gemma 4 E2B /
//! E4B, #4234).
//!
//! The op order is [`ple`](super::super::ple), shared with the Gemma 3n
//! emitter. This module supplies the dense core's arithmetic for it (the
//! builder's precision, the layout-following projections, the family's
//! RMSNorm) and declares the weights in the order `weights::weight_specs`
//! lists them.

use super::super::ple::{self, PleGateWeights, PleHeadDims, PleHeadWeights, PleOps};
use super::*;

/// The model-level PLE weight handles.
pub(super) struct PleModelW {
    /// `embed_tokens_per_layer`, `[vocab, layers * width]`: f32 like `embed`,
    /// or packed (`Config::packed_ple_table`).
    token_table: StoredWeight,
    /// `per_layer_model_projection`, `[layers * width, hidden]`.
    projection: Val,
    /// `per_layer_projection_norm.weight`, `[width]`.
    projection_norm: Val,
}

/// One layer's PLE gate weight handles.
pub(super) struct PleLayerW {
    /// `per_layer_input_gate`, `[width, hidden]`.
    gate: Val,
    /// `per_layer_projection`, `[hidden, width]`.
    projection: Val,
    /// `post_per_layer_input_norm.weight`, `[hidden]`.
    norm: Val,
}

/// Declare the model-level PLE weights; `None` (and no argument) for a config
/// without per-layer input embeddings.
pub(super) fn take_model_weights(
    b: &mut Builder,
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
) -> Option<PleModelW> {
    let input = c.per_layer_input?;
    let table_width = c.n_layers * input.width;
    let loc = "params['ple_embed']".to_string();
    let token_table = match c.packed_ple_table() {
        Some(qc) => StoredWeight::Packed(take_packed_proj(
            decls,
            idx,
            c,
            qc.packed_spec(),
            None,
            input.vocab,
            table_width,
            loc,
        )),
        None => StoredWeight::Dense(take_arg(
            decls,
            idx,
            Ty::f32(vec![input.vocab, table_width]),
            loc,
        )),
    };
    let projection = take_weight(
        b,
        decls,
        idx,
        c,
        table_width,
        c.hidden,
        "params['ple_projection']".into(),
    );
    let projection_norm = take_arg(
        decls,
        idx,
        Ty::f32(vec![input.width]),
        "params['ple_projection_norm']".into(),
    );
    Some(PleModelW {
        token_table,
        projection,
        projection_norm,
    })
}

/// Declare layer `li`'s PLE gate weights; `None` for a config without
/// per-layer input embeddings.
pub(super) fn take_layer_weights(
    b: &mut Builder,
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    li: usize,
) -> Option<PleLayerW> {
    let input = c.per_layer_input?;
    let p = |k: &str| format!("params['layers'][{li}]['{k}']");
    let gate = take_weight(b, decls, idx, c, input.width, c.hidden, p("ple_gate"));
    let projection = take_weight(b, decls, idx, c, c.hidden, input.width, p("ple_projection"));
    let norm = take_arg(decls, idx, Ty::f32(vec![c.hidden]), p("ple_norm"));
    Some(PleLayerW {
        gate,
        projection,
        norm,
    })
}

/// The dense core's arithmetic for the shared PLE op order: no explicit
/// carrier dtype, projections in the graph's layout at the rank of the
/// activation, and the family's RMSNorm.
struct DenseOps<'a> {
    c: &'a Config,
    k: &'a Consts,
}

impl PleOps for DenseOps<'_> {
    fn scalar(&self, b: &mut Builder, value: f32) -> Val {
        b.const_f32(value)
    }

    fn round(&self, _b: &mut Builder, value: Val) -> Val {
        value
    }

    fn inv_sqrt2(&self, b: &mut Builder) -> Val {
        b.const_f32(std::f32::consts::FRAC_1_SQRT_2)
    }

    fn linear(&self, b: &mut Builder, x: &Val, weight: &Val) -> Val {
        if x.ty.shape.len() == 1 {
            b.linear_proj(x, weight)
        } else {
            b.linear_seq_proj(x, weight)
        }
    }

    fn projection_norm(&self, b: &mut Builder, x: &Val, weight: &Val) -> Val {
        last_axis_rms_norm(b, x, weight, self.k, self.c.norm_one_plus)
    }

    fn gelu_mul(&self, b: &mut Builder, gate: &Val, ple: &Val) -> Val {
        let gate = gelu_tanh(b, gate);
        b.multiply(&gate, ple)
    }

    fn gate_norm(&self, b: &mut Builder, x: &Val, weight: &Val) -> Val {
        let (c, k) = (self.c, self.k);
        let weight = norm_w(b, weight, c, k, c.hidden);
        match x.ty.shape.as_slice() {
            [_] => normalize(b, c, k, x, Some(&weight), None, c.hidden),
            shape => normalize_seq(b, c, k, x, Some(&weight), None, shape[0], c.hidden),
        }
    }
}

/// Build the dense `[rows, layers, width]` PLE tensor for `tokens` (a scalar
/// or `[rows]` i32) and their scaled input embeddings `x` (`[hidden]` for a
/// single token, else `[rows, hidden]`).
pub(super) fn emit_input_head(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    weights: &PleModelW,
    tokens: &Val,
    x: &Val,
    rows: usize,
) -> Val {
    let input = c
        .per_layer_input
        .expect("PLE weights are declared only for a per-layer-input config");
    let tokens = if tokens.ty.shape == [rows] {
        tokens.clone()
    } else {
        b.reshape(tokens, vec![rows])
    };
    let embeddings = if x.ty.shape.len() == 2 {
        x.clone()
    } else {
        b.reshape(x, vec![rows, c.hidden])
    };
    ple::input_head(
        b,
        &DenseOps { c, k },
        PleHeadDims {
            rows,
            layers: c.n_layers,
            width: input.width,
            hidden: c.hidden,
            vocab: input.vocab,
        },
        &tokens,
        &embeddings,
        &PleHeadWeights {
            token_table: &weights.token_table,
            projection: &weights.projection,
            projection_norm: &weights.projection_norm,
        },
    )
}

/// Add layer `li`'s gated slice of the dense PLE tensor to the stream `x`.
pub(super) fn emit_layer_gate(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    weights: &PleLayerW,
    dense_ple: &Val,
    li: usize,
    x: &Val,
) -> Val {
    let injected = ple::layer_gate(
        b,
        &DenseOps { c, k },
        dense_ple,
        li,
        x,
        &PleGateWeights {
            gate: &weights.gate,
            projection: &weights.projection,
            norm: &weights.norm,
        },
    );
    b.add(x, &injected)
}
