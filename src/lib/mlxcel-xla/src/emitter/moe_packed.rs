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

//! Packed MLX-quantized MoE expert bank (issue #3585).
//!
//! The loader keeps an expert bank's packed `U32` weight and its f16, bf16 or f32
//! `scales` / `biases` resident instead of dequantizing the bank to f32 at load
//! (about 8x the device memory at 4 bits). Each routed bank arrives flattened to
//! `[E, out * in_packed]` (packed) and `[E, out * n_groups]` (scales / biases),
//! the row-major bytes of the checkpoint's `[E, out, ...]` tensors, so one row is
//! one expert and the existing rank-2 row gather and [`Builder::dequant_affine`]
//! serve it unchanged. A shared-expert projection keeps the plain rank-2
//! `[out, in_packed]` triple.
//!
//! A block-float bank uses `ui8` scales instead, no biases. NVFP4 may carry
//! one f32 global scale per expert. [`PackedFormat`] tracks these operands;
//! the dispatches below do not depend on the encoding.
//!
//! Every projection carries its own width and group ([`PackedExpertSpecs`], issue
//! #4298), so a bank may mix 1, 2, 4 and 8-bit affine projections or layers.
//!
//! Two dispatches, chosen per graph kind ([`MoeDispatch`]):
//!
//! - **Decode** (single-token, ragged, uniform batched): gather only the `N * top_k`
//!   selected experts' packed rows by index (`stablehlo.gather`, never a scatter),
//!   dequantize them, run each row's expert, and combine the `top_k` outputs with
//!   explicit adds in pick order. The per-row sum order is the same at any `N`, so
//!   the single-sequence and ragged graphs agree.
//! - **Prefill**: a gather would materialize `lp * top_k` dequantized experts (far
//!   more than the bank itself at a real context capacity), so prefill keeps the
//!   masked-dense combine and walks the bank in expert chunks, dequantizing one
//!   chunk at a time. [`prefill_chunk_experts`] sizes the chunk from a transient
//!   budget; `MLXCEL_XLA_MOE_PREFILL_CHUNK` overrides it for measurement.
//!
//! The in-graph dequant is bit-identical to the host `dequantize_affine` and
//! `dequantize_block_float`, so the only numeric difference from the f32 bank is
//! the order the selected experts are summed in.

use std::collections::BTreeMap;

use mlxcel_model_spec::quant::{QuantMode, QuantSpec};

use super::builder::{Builder, Val};
use super::config::MoeConfig;
use super::model::Consts;
use super::moe::{MoeDispatch, MoeLayerW, StoredWeight, add_bank_bias, expert_activation};
use super::moe_routing::{self, Route};

/// Environment override for the prefill expert chunk (experts per chunk).
pub(crate) const PREFILL_CHUNK_ENV: &str = "MLXCEL_XLA_MOE_PREFILL_CHUNK";

/// Transient f32 bytes one prefill chunk may need for its dequantized expert
/// weights plus its activations (issue #3585). 512 MiB keeps the Nemotron-3-Nano
/// 30B prefill near ten experts per chunk at the default context capacity.
pub(crate) const PREFILL_CHUNK_BYTES: usize = 512 << 20;

/// One expert projection of a MoE layer. A relu2 expert has no gate: its `fc1`
/// is `Up` and its `fc2` is `Down`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExpertSlot {
    /// The routed experts' gate projection.
    Gate,
    /// The routed experts' up projection.
    Up,
    /// The routed experts' down projection.
    Down,
    /// The shared expert's gate projection.
    SharedGate,
    /// The shared expert's up projection.
    SharedUp,
    /// The shared expert's down projection.
    SharedDown,
}

impl ExpertSlot {
    /// Whether the projection belongs to the shared expert, not the routed bank.
    pub(crate) fn is_shared(self) -> bool {
        matches!(self, Self::SharedGate | Self::SharedUp | Self::SharedDown)
    }
}

/// The quantization of each packed expert projection, by layer, as the loader
/// resolved it from the checkpoint's headers (issue #4298).
pub type PackedExpertSpecs = BTreeMap<(usize, ExpertSlot), QuantSpec>;

/// How the packed parts of a projection encode its weight.
pub(crate) enum PackedFormat {
    /// MLX affine `q * scale + bias`: f16, bf16 or f32 `scales` and `biases`.
    Affine {
        /// The per-group biases, of the scales' shape and type.
        biases: Val,
    },
    /// MXFP4 (issue #4249): E2M1 values times `ui8` E8M0 group scales.
    Mxfp4,
    /// E4M3 values times E8M0 group scales.
    Mxfp8,
    /// E2M1 values times E4M3 group scales, optionally globally scaled.
    Nvfp4 { global_scale: Option<Val> },
}

/// The stored operands of a packed projection, or the same rows of each.
pub(crate) struct PackedParts {
    /// The packed `ui32` weight.
    pub packed: Val,
    /// The per-group scales.
    pub scales: Val,
    /// The encoding, with any operand only it has.
    pub format: PackedFormat,
}

impl PackedParts {
    /// Gather or slice all operands, including the `[E, 1]` global if present.
    fn select(&self, mut f: impl FnMut(&Val) -> Val) -> Self {
        Self {
            packed: f(&self.packed),
            scales: f(&self.scales),
            format: match &self.format {
                PackedFormat::Affine { biases } => PackedFormat::Affine { biases: f(biases) },
                PackedFormat::Mxfp4 => PackedFormat::Mxfp4,
                PackedFormat::Mxfp8 => PackedFormat::Mxfp8,
                PackedFormat::Nvfp4 { global_scale } => PackedFormat::Nvfp4 {
                    global_scale: global_scale.as_ref().map(f),
                },
            },
        }
    }
}

/// One MLX-quantized projection kept packed on device: a routed bank
/// (`experts = Some(E)`, args flattened to `[E, out * cols]`) or one plain
/// `[out, in]` matrix (`experts = None`, args `[out, cols]`): a shared-expert
/// projection, or the per-layer token embedding table (issue #4250).
pub(crate) struct PackedProj {
    /// The packed weight, its scales and any biases.
    pub parts: PackedParts,
    /// Experts in a routed bank; `None` for a plain matrix.
    pub experts: Option<usize>,
    /// Output rows per expert.
    pub out: usize,
    /// Input columns per expert (the contraction width).
    pub in_: usize,
    /// Quantization bit width.
    pub bits: usize,
    /// Quantization group size along `in_`.
    pub group_size: usize,
}

impl PackedProj {
    /// Dequantize rank-2 `parts` of this projection. The one place that reads
    /// the storage format.
    fn dequant(&self, b: &mut Builder, parts: &PackedParts) -> Val {
        // Unflatten only the per-row operands. The global stays [m, 1].
        let matrix = |b: &mut Builder, t: &Val| {
            if self.experts.is_none() {
                return t.clone();
            }
            let cols = t.ty.shape[1].checked_div(self.out).unwrap_or(0);
            b.reshape(t, vec![t.ty.shape[0] * self.out, cols])
        };
        let packed = matrix(b, &parts.packed);
        let scales = matrix(b, &parts.scales);
        match &parts.format {
            PackedFormat::Affine { biases } => {
                let biases = matrix(b, biases);
                b.dequant_affine(&packed, &scales, &biases, self.bits, self.group_size)
            }
            PackedFormat::Mxfp4 => b.dequant_block_float(&packed, &scales, QuantMode::Mxfp4, None),
            PackedFormat::Mxfp8 => b.dequant_block_float(&packed, &scales, QuantMode::Mxfp8, None),
            PackedFormat::Nvfp4 { global_scale } => {
                b.dequant_block_float(&packed, &scales, QuantMode::Nvfp4, global_scale.as_ref())
            }
        }
    }

    /// Dequantize a shared-expert projection to its `[out, in]` f32 weight.
    pub(crate) fn dequant_matrix(&self, b: &mut Builder) -> Val {
        debug_assert!(
            self.experts.is_none(),
            "a routed bank is dequantized by rows"
        );
        self.dequant(b, &self.parts)
    }

    /// Dequantize `m` routed-bank rows (already gathered or sliced to
    /// `[m, out * cols]`) to the `[m, out, in]` f32 expert weights.
    fn dequant_rows(&self, b: &mut Builder, rows: &PackedParts, m: usize) -> Val {
        let w = self.dequant(b, rows);
        b.reshape(&w, vec![m, self.out, self.in_])
    }

    /// The selected experts' `[M, out, in]` f32 weights for `idx` (`[M, 1]` i32).
    pub(crate) fn gather(&self, b: &mut Builder, idx: &Val) -> Val {
        let rows = self.parts.select(|t| b.gather_rows_nd(t, idx));
        self.dequant_rows(b, &rows, idx.ty.shape[0])
    }

    /// The rows `idx` (`[M, 1]` i32) of a plain matrix as `[M, in]` f32: only
    /// the gathered rows are dequantized.
    pub(crate) fn gather_matrix_rows(&self, b: &mut Builder, idx: &Val) -> Val {
        debug_assert!(self.experts.is_none(), "a routed bank gathers experts");
        let rows = self.parts.select(|t| b.gather_rows_nd(t, idx));
        self.dequant(b, &rows)
    }

    /// Experts `[e0, e1)` of the bank as `[e1 - e0, out, in]` f32 weights.
    pub(crate) fn slice(&self, b: &mut Builder, e0: usize, e1: usize) -> Val {
        let rows = self.parts.select(|t| {
            let cols = t.ty.shape[1];
            b.slice(t, &[(e0, e1), (0, cols)])
        });
        self.dequant_rows(b, &rows, e1 - e0)
    }
}

/// A routed bank projection's packed operand.
fn packed(proj: &StoredWeight) -> &PackedProj {
    match proj {
        StoredWeight::Packed(p) => p,
        StoredWeight::Dense(_) => {
            unreachable!("a packed expert bank packs every routed projection")
        }
    }
}

/// Experts per prefill chunk for an `n`-row prefill: as many as fit
/// [`PREFILL_CHUNK_BYTES`] of f32 dequantized weights plus activations, at least
/// one and at most the whole bank. A size that overflows takes one expert per
/// chunk, the smallest the graph can emit. `override_chunk` (the
/// [`PREFILL_CHUNK_ENV`] value) replaces the budget when it is a positive integer.
pub(crate) fn prefill_chunk_experts(
    moe: &MoeConfig,
    n: usize,
    h: usize,
    override_chunk: Option<&str>,
) -> usize {
    let e = moe.n_experts;
    if let Some(chunk) = override_chunk.and_then(|raw| raw.trim().parse::<usize>().ok())
        && chunk > 0
    {
        return chunk.min(e);
    }
    let i = moe.intermediate;
    let projections = moe.expert_act.projections();
    // The [N, H] activations: the down output, plus the scaled copy of the
    // input that an input-scaling router (Llama 4) makes for each expert.
    let hidden_rows = 1 + usize::from(moe.scoring.scales_input());
    // f32 bytes per expert: its dequantized weights and its [N, I] / [N, H]
    // activations (two [N, I] for SwiGLU's gate and up).
    let per_expert = || -> Option<usize> {
        let weights = projections.checked_mul(i)?.checked_mul(h)?;
        let row = (projections - 1)
            .checked_mul(i)?
            .checked_add(hidden_rows.checked_mul(h)?)?;
        weights.checked_add(n.checked_mul(row)?)?.checked_mul(4)
    };
    match per_expert() {
        Some(bytes) => (PREFILL_CHUNK_BYTES / bytes.max(1)).clamp(1, e),
        None => 1,
    }
}

/// The routed experts' output `[N, H]` from a packed bank, by `dispatch`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn routed_experts(
    b: &mut Builder,
    moe: &MoeConfig,
    mw: &MoeLayerW,
    k: &Consts,
    hn: &Val,
    route: &Route,
    n: usize,
    h: usize,
    dispatch: MoeDispatch,
) -> Val {
    match dispatch {
        MoeDispatch::Decode => selected_experts(b, moe, mw, k, hn, route, n, h),
        MoeDispatch::Prefill { chunk } => {
            let combine = moe_routing::combine_matrix(b, k, route, n, moe.n_experts);
            // Llama 4 (issue #4201): the weights scale the experts' input, and
            // the outputs combine through the 0/1 selection matrix.
            let (combine, input_scale) = if moe.scoring.scales_input() {
                let select = moe_routing::selection_matrix(b, k, route, n, moe.n_experts);
                (select, Some(combine))
            } else {
                (combine, None)
            };
            let chunk = match chunk {
                Some(chunk) => chunk.clamp(1, moe.n_experts),
                None => {
                    let raw = std::env::var(PREFILL_CHUNK_ENV).ok();
                    prefill_chunk_experts(moe, n, h, raw.as_deref())
                }
            };
            let weights = ChunkWeights {
                combine: &combine,
                input_scale: input_scale.as_ref(),
            };
            chunked_experts(b, moe, mw, k, hn, weights, n, h, chunk)
        }
    }
}

/// Decode dispatch: gather the `N * top_k` selected experts by index, run each
/// row's expert on its token, and sum the `top_k` outputs per row in pick order.
#[allow(clippy::too_many_arguments)]
fn selected_experts(
    b: &mut Builder,
    moe: &MoeConfig,
    mw: &MoeLayerW,
    k: &Consts,
    hn: &Val,
    route: &Route,
    n: usize,
    h: usize,
) -> Val {
    let top_k = moe.top_k;
    let m = n * top_k;
    // [N, top_k] expert ids in pick order, flattened row-major: row n*top_k + j.
    let mut ids = b.reshape(&route.idx[0], vec![n, 1]);
    for pick in &route.idx[1..] {
        let col = b.reshape(pick, vec![n, 1]);
        ids = b.concatenate(&ids, &col, 1);
    }
    let ids = b.reshape(&ids, vec![m, 1]);
    // Each selected row sees its own token's hidden state.
    let x = b.broadcast(hn, &[0, 2], vec![n, top_k, h]);
    let x = b.reshape(&x, vec![m, h]);
    // Llama 4 (issue #4201): row `n * top_k + j` is scaled by pick j's
    // weight before its expert, and the outputs are then summed unweighted.
    let input_scaled = moe.scoring.scales_input();
    let x = if input_scaled {
        let mut w = b.reshape(&route.weights[0], vec![n, 1]);
        for pick in &route.weights[1..] {
            let col = b.reshape(pick, vec![n, 1]);
            w = b.concatenate(&w, &col, 1);
        }
        let w = b.reshape(&w, vec![m]);
        let w = b.dot_operand(&w);
        let w = b.broadcast(&w, &[0], vec![m, h]);
        b.multiply(&x, &w)
    } else {
        x
    };
    // Each projection, plus its selected rows of the stacked expert bias.
    let project = |b: &mut Builder, proj: &StoredWeight, x: &Val, bias: Option<&Val>| {
        let p = packed(proj);
        let w = p.gather(b, &ids); // [M, out, in]
        let y = b.dot_general(x, &w, &[0], &[0], &[1], &[2], vec![m, p.out]);
        match bias {
            Some(bias) => {
                let rows = b.gather_rows_nd(bias, &ids); // [M, out]
                b.add(&y, &rows)
            }
            None => y,
        }
    };
    let bias = mw.bias.as_ref();
    let gate = mw
        .w_gate
        .as_ref()
        .map(|g| project(b, g, &x, bias.and_then(|x| x.gate.as_ref())));
    let up = project(b, &mw.w_up, &x, bias.map(|x| &x.up));
    let act = expert_activation(b, moe.expert_act, k, gate, up); // [M, I]
    let down = project(b, &mw.w_down, &act, bias.map(|x| &x.down)); // [M, H]
    let down = b.reshape(&down, vec![n, top_k, h]);
    let mut out: Option<Val> = None;
    for (j, weight) in route.weights.iter().enumerate() {
        let y = b.slice(&down, &[(0, n), (j, j + 1), (0, h)]);
        let y = b.reshape(&y, vec![n, h]);
        let term = if input_scaled {
            y
        } else {
            let wb = b.broadcast(weight, &[0], vec![n, h]);
            b.multiply(&y, &wb)
        };
        out = Some(match out {
            Some(acc) => b.add(&acc, &term),
            None => term,
        });
    }
    out.expect("top_k is validated as positive")
}

/// The `[N, E]` matrices a prefill chunk reads: the output `combine`
/// weights, and for an input-scaled router (Llama 4) the input scales, with
/// `combine` then the 0/1 selection matrix.
#[derive(Clone, Copy)]
struct ChunkWeights<'a> {
    combine: &'a Val,
    input_scale: Option<&'a Val>,
}

/// Prefill dispatch: the masked-dense combine over expert chunks of `chunk`,
/// each chunk's experts dequantized just before use.
#[allow(clippy::too_many_arguments)]
fn chunked_experts(
    b: &mut Builder,
    moe: &MoeConfig,
    mw: &MoeLayerW,
    k: &Consts,
    hn: &Val,
    weights: ChunkWeights<'_>,
    n: usize,
    h: usize,
    chunk: usize,
) -> Val {
    let combine = weights.combine;
    let e = moe.n_experts;
    let i = moe.intermediate;
    let mut out: Option<Val> = None;
    let mut e0 = 0;
    while e0 < e {
        let e1 = (e0 + chunk).min(e);
        let c = e1 - e0;
        // [N, H] x [C, out, H] -> [N, C, out]: no broadcast of hn over the chunk.
        // The chunk's rows `[C, W]` of a stacked expert bias.
        let chunk_bias = |b: &mut Builder, bias: Option<&Val>| {
            bias.map(|t| {
                let cols = t.ty.shape[1];
                b.slice(t, &[(e0, e1), (0, cols)])
            })
        };
        let bias = mw.bias.as_ref();
        // An input-scaled router (Llama 4) gives each expert of the chunk its
        // own scaled copy of the hidden, `[N, C, H]`; the projections then
        // batch over the chunk and give `[C, N, out]`.
        let scaled_in = weights.input_scale.map(|scale| {
            let scale = b.slice(scale, &[(0, n), (e0, e1)]);
            let scale = b.dot_operand(&scale);
            let scale = b.broadcast(&scale, &[0, 1], vec![n, c, h]);
            let x = b.broadcast(hn, &[0, 2], vec![n, c, h]);
            b.multiply(&x, &scale)
        });
        let project_in = |b: &mut Builder, proj: &StoredWeight, bias: Option<&Val>| {
            let w = packed(proj).slice(b, e0, e1);
            let bias = chunk_bias(b, bias);
            match &scaled_in {
                Some(x) => {
                    let y = b.dot_general(x, &w, &[1], &[0], &[2], &[2], vec![c, n, i]);
                    add_bank_bias(b, y, bias.as_ref(), &[0, 2])
                }
                None => {
                    let y = b.dot_general(hn, &w, &[], &[], &[1], &[2], vec![n, c, i]);
                    add_bank_bias(b, y, bias.as_ref(), &[1, 2])
                }
            }
        };
        let gate = mw
            .w_gate
            .as_ref()
            .map(|g| project_in(b, g, bias.and_then(|x| x.gate.as_ref())));
        let up = project_in(b, &mw.w_up, bias.map(|x| &x.up));
        let act = expert_activation(b, moe.expert_act, k, gate, up); // [N, C, I] or [C, N, I]
        // down: [N, C, I] x [C, H, I] (batch C, contract I) -> [C, N, H].
        let wd = packed(&mw.w_down).slice(b, e0, e1);
        let act_batch = if scaled_in.is_some() { 0 } else { 1 };
        let down = b.dot_general(&act, &wd, &[act_batch], &[0], &[2], &[2], vec![c, n, h]);
        let down_bias = chunk_bias(b, bias.map(|x| &x.down));
        let down = add_bank_bias(b, down, down_bias.as_ref(), &[0, 2]);
        // combine: [N, C] x [C, N, H] (batch N, contract C) -> [N, H].
        let weights = b.slice(combine, &[(0, n), (e0, e1)]);
        let part = b.dot_general(&weights, &down, &[0], &[1], &[1], &[0], vec![n, h]);
        out = Some(match out {
            Some(acc) => b.add(&acc, &part),
            None => part,
        });
        e0 = e1;
    }
    out.expect("n_experts is validated as positive")
}
