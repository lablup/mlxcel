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

//! Recurrent Mamba2/Mamba1 layers in the shared model graphs (epic #564,
//! issues #3338 and #3348).
//!
//! A child of `model`, so it reuses the private weight-argument and layer
//! plumbing. The state ABI is the one [`Config::state_tensors`] lists: every
//! state tensor stacks one row per recurrent layer (`[L_ssm, ...]`, per
//! sequence), so a graph slices the row of each layer before the layer and
//! writes the advanced row back after it.
//!
//! - Prefill takes the state tensors as inputs after `real_len` and returns them
//!   after the logits (and after the KV caches, which an attention-free model
//!   does not have).
//! - The single-sequence decode keeps each state tensor in a
//!   `util.global private mutable` named after it; `@state_import` seeds the
//!   globals from the prefill result, as `@kv_import` seeds the KV cache.
//! - The ragged (continuous-batching) decode takes one `[B, ...dims]` input per
//!   state tensor after the KV inputs and returns the advanced `[B, ...dims]`
//!   tensors after the KV results (issue #3340). Rows are independent: an
//!   inactive row is advanced like any other and the shim discards it.

use super::rwkv7;
use super::*;

/// The per-layer lead dims of the two threaded state tensors: each spec's dims
/// with the leading recurrent-layer axis removed. Mamba2 is `[H,P,N]` / `[K-1,C]`,
/// Mamba1 `[D,N]` / `[K-1,D]`, and RecurrentGemma's RG-LRU `[lru_width,1]` /
/// `[K-1,lru_width]`.
fn lead_dims(specs: &[crate::emitter::StateTensorSpec]) -> (Vec<usize>, Vec<usize>) {
    (specs[0].dims[1..].to_vec(), specs[1].dims[1..].to_vec())
}

/// One layer's row `start` of a stacked state tensor `[L, ...lead]`, keeping the
/// leading layer axis (`[1, ...lead]`).
fn slice_row(b: &mut Builder, all: &Val, start: usize, lead: &[usize]) -> Val {
    let mut ranges = vec![(start, start + 1)];
    ranges.extend(lead.iter().map(|&d| (0, d)));
    b.slice(all, &ranges)
}

/// One layer's row `start` of a per-slot state tensor `[B, L, ...lead]`
/// (`[B, 1, ...lead]`).
fn slice_row_rows(b: &mut Builder, all: &Val, start: usize, bsz: usize, lead: &[usize]) -> Val {
    let mut ranges = vec![(0, bsz), (start, start + 1)];
    ranges.extend(lead.iter().map(|&d| (0, d)));
    b.slice(all, &ranges)
}

/// The per-layer recurrent state a graph threads through its layer loop, plus
/// the prefill row count the prefill mixer masks with.
pub(super) struct RecurrentLayers {
    /// One entry per recurrent layer, indexed by [`Config::state_layer_index`].
    /// Prefill rows are per-sequence (`h [H,P,N]` for Mamba2 or `[D,N]` for
    /// Mamba1, plus `conv [K-1,C]`); single-sequence decode adds a batch of one.
    /// Empty for an RWKV7 config, whose layers live in `rwkv7`.
    layers: Vec<SsmLayerState>,
    /// The RWKV7 flavor of the same ABI (issue #3355): a WKV7 matrix state and
    /// the two token-shift vectors per layer, plus the layer-threaded value
    /// residual. `None` for every other config.
    pub(super) rwkv7: Option<rwkv7::Rwkv7State>,
    /// `real_len` of the prefill; `None` in a decode graph.
    pub(super) real_len: Option<Val>,
}

impl RecurrentLayers {
    /// No recurrent layer (every attention-only graph).
    pub(super) fn none() -> Self {
        Self {
            layers: Vec::new(),
            rwkv7: None,
            real_len: None,
        }
    }

    /// Split the stacked state tensors (`tensors`, in [`Config::state_tensors`]
    /// order) into per-layer states. `real_len` is `Some` for the prefill, whose
    /// mixer takes unbatched state; the decode keeps a batch axis of one.
    pub(super) fn split(
        b: &mut Builder,
        c: &Config,
        tensors: &[Val],
        real_len: Option<Val>,
    ) -> Self {
        if c.rwkv7.is_some() && !tensors.is_empty() {
            let prefill = real_len.is_some();
            return Self {
                layers: Vec::new(),
                rwkv7: Some(rwkv7::Rwkv7State::split(b, c, tensors, prefill)),
                real_len,
            };
        }
        let specs = c.state_tensors();
        if tensors.is_empty() || specs.is_empty() {
            return Self::none();
        }
        let [h_all, conv_all] = tensors else {
            panic!("a recurrent config threads exactly two state tensors");
        };
        let (h_dims, conv_dims) = lead_dims(&specs);
        let unbatched = real_len.is_some();
        let layers = (0..c.recurrent_layer_count())
            .map(|s| {
                let h = slice_row(b, h_all, s, &h_dims);
                let conv = slice_row(b, conv_all, s, &conv_dims);
                if unbatched {
                    SsmLayerState {
                        h: b.reshape(&h, h_dims.clone()),
                        conv: b.reshape(&conv, conv_dims.clone()),
                    }
                } else {
                    SsmLayerState { h, conv }
                }
            })
            .collect();
        Self {
            layers,
            rwkv7: None,
            real_len,
        }
    }

    /// Split per-slot state tensors (`[B, L_ssm, ...]`, the ragged decode
    /// inputs, in [`Config::state_tensors`] order) into per-layer `[B, ...]`
    /// states for the batched mixer step.
    pub(super) fn split_rows(b: &mut Builder, c: &Config, tensors: &[Val], bsz: usize) -> Self {
        if c.rwkv7.is_some() && !tensors.is_empty() {
            return Self {
                layers: Vec::new(),
                rwkv7: Some(rwkv7::Rwkv7State::split_rows(b, c, tensors, bsz)),
                real_len: None,
            };
        }
        let specs = c.state_tensors();
        if tensors.is_empty() || specs.is_empty() {
            return Self::none();
        }
        let [h_all, conv_all] = tensors else {
            panic!("a recurrent config threads exactly two state tensors");
        };
        let (h_dims, conv_dims) = lead_dims(&specs);
        let with_batch = |dims: &[usize]| {
            let mut shape = vec![bsz];
            shape.extend(dims);
            shape
        };
        let layers = (0..c.recurrent_layer_count())
            .map(|s| {
                let h = slice_row_rows(b, h_all, s, bsz, &h_dims);
                let conv = slice_row_rows(b, conv_all, s, bsz, &conv_dims);
                SsmLayerState {
                    h: b.reshape(&h, with_batch(&h_dims)),
                    conv: b.reshape(&conv, with_batch(&conv_dims)),
                }
            })
            .collect();
        Self {
            layers,
            rwkv7: None,
            real_len: None,
        }
    }

    /// Write every advanced `[B, ...]` layer state back into its row of the
    /// per-slot tensors `base` (`[B, L_ssm, ...]`), in [`Config::state_tensors`]
    /// order.
    pub(super) fn join_rows(&self, b: &mut Builder, base: &[Val]) -> Vec<Val> {
        if let Some(state) = &self.rwkv7 {
            return state.join_rows(b, base);
        }
        let [h_all, conv_all] = base else {
            return Vec::new();
        };
        let mut h_all = h_all.clone();
        let mut conv_all = conv_all.clone();
        let zero = b.const_i32(0);
        for (s, layer) in self.layers.iter().enumerate() {
            let row = b.const_i32(i32::try_from(s).expect("recurrent layer index fits i32"));
            let mut h_shape = vec![h_all.ty.shape[0], 1];
            h_shape.extend(&h_all.ty.shape[2..]);
            let mut conv_shape = vec![conv_all.ty.shape[0], 1];
            conv_shape.extend(&conv_all.ty.shape[2..]);
            let h = b.reshape(&layer.h, h_shape);
            let conv = b.reshape(&layer.conv, conv_shape);
            let mut h_starts = vec![zero.clone(); h_all.ty.shape.len()];
            h_starts[1] = row.clone();
            let h_starts = h_starts.iter().collect::<Vec<_>>();
            h_all = b.dynamic_update_slice(&h_all, &h, &h_starts);
            let mut conv_starts = vec![zero.clone(); conv_all.ty.shape.len()];
            conv_starts[1] = row;
            let conv_starts = conv_starts.iter().collect::<Vec<_>>();
            conv_all = b.dynamic_update_slice(&conv_all, &conv, &conv_starts);
        }
        vec![h_all, conv_all]
    }

    /// Write every advanced layer state back into the stacked tensors `base`
    /// (the graph inputs or the loaded globals), in [`Config::state_tensors`]
    /// order.
    pub(super) fn join(&self, b: &mut Builder, base: &[Val]) -> Vec<Val> {
        if let Some(state) = &self.rwkv7 {
            return state.join(b, base);
        }
        let [h_all, conv_all] = base else {
            return Vec::new();
        };
        let mut h_all = h_all.clone();
        let mut conv_all = conv_all.clone();
        let zero = b.const_i32(0);
        for (s, layer) in self.layers.iter().enumerate() {
            let row = b.const_i32(i32::try_from(s).expect("recurrent layer index fits i32"));
            let mut h_shape = vec![1];
            h_shape.extend(&h_all.ty.shape[1..]);
            let mut conv_shape = vec![1];
            conv_shape.extend(&conv_all.ty.shape[1..]);
            let h = b.reshape(&layer.h, h_shape);
            let conv = b.reshape(&layer.conv, conv_shape);
            let mut h_starts = vec![zero.clone(); h_all.ty.shape.len()];
            h_starts[0] = row.clone();
            let h_starts = h_starts.iter().collect::<Vec<_>>();
            h_all = b.dynamic_update_slice(&h_all, &h, &h_starts);
            let mut conv_starts = vec![zero.clone(); conv_all.ty.shape.len()];
            conv_starts[0] = row;
            let conv_starts = conv_starts.iter().collect::<Vec<_>>();
            conv_all = b.dynamic_update_slice(&conv_all, &conv, &conv_starts);
        }
        vec![h_all, conv_all]
    }
}

/// Take one recurrent layer's weights in the exact order
/// `push_ssm_layer_specs` (`weights.rs`) lists for its SSM kind. Only the block
/// norm (`in_ln`) and the mixer are set on the returned [`LayerW`].
pub(super) fn take_ssm_layer_weights(
    b: &mut Builder,
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    li: usize,
) -> LayerW {
    let p = format!("params['layers'][{li}]['in_ln']");
    let in_ln = take_arg(decls, idx, Ty::f32(vec![c.hidden]), p);
    let mixer = take_ssm_mixer_weights(b, decls, idx, c, li);
    LayerW {
        down: None,
        gate: None,
        in_ln: Some(in_ln),
        post_ln: None,
        up: None,
        wk: None,
        wo: None,
        wq: None,
        wv: None,
        mla: None,
        bk: None,
        bq: None,
        bv: None,
        q_norm: None,
        k_norm: None,
        pre_ff_ln: None,
        post_ff_ln: None,
        in_ln_bias: None,
        post_ln_bias: None,
        wo_bias: None,
        down_bias: None,
        gate_bias: None,
        up_bias: None,
        moe: None,
        phi4_lora: None,
        ssm: Some(mixer),
        rwkv7: None,
    }
}

/// A RecurrentGemma RG-LRU layer's mixer weights in the exact order
/// `push_rglru_layer_specs` (`weights.rs`) lists them (issue #3356). The block
/// norms and the MLP are taken by the generic per-layer path before this.
fn take_rglru_mixer_weights(
    b: &mut Builder,
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    li: usize,
) -> crate::emitter::ssm_rglru::RgLruMixerW {
    use crate::emitter::ssm_rglru::RgLruMixerW;
    let rg = c
        .rglru
        .as_ref()
        .expect("a RecurrentGemma layer implies an RgLruConfig");
    let h = c.hidden;
    let d = rg.lru_width;
    let (n, bw) = (rg.n_heads, rg.block_width());
    let p = |k: &str| format!("params['layers'][{li}]['{k}']");
    RgLruMixerW {
        linear_y: take_weight(b, decls, idx, c, d, h, p("ssm.linear_y")),
        linear_y_b: take_arg(decls, idx, Ty::f32(vec![d]), p("ssm.linear_y_b")),
        linear_x: take_weight(b, decls, idx, c, d, h, p("ssm.linear_x")),
        linear_x_b: take_arg(decls, idx, Ty::f32(vec![d]), p("ssm.linear_x_b")),
        conv_w: take_arg(
            decls,
            idx,
            Ty::f32(vec![d, 1, rg.conv_kernel]),
            p("ssm.conv_w"),
        ),
        conv_b: take_arg(decls, idx, Ty::f32(vec![d]), p("ssm.conv_b")),
        linear_out: take_weight(b, decls, idx, c, h, d, p("ssm.linear_out")),
        linear_out_b: take_arg(decls, idx, Ty::f32(vec![h]), p("ssm.linear_out_b")),
        input_gate_w: take_arg(decls, idx, Ty::f32(vec![n, bw, bw]), p("ssm.input_gate_w")),
        input_gate_b: take_arg(decls, idx, Ty::f32(vec![n, bw]), p("ssm.input_gate_b")),
        recurrent_gate_w: take_arg(
            decls,
            idx,
            Ty::f32(vec![n, bw, bw]),
            p("ssm.recurrent_gate_w"),
        ),
        recurrent_gate_b: take_arg(decls, idx, Ty::f32(vec![n, bw]), p("ssm.recurrent_gate_b")),
        recurrent_param: take_arg(decls, idx, Ty::f32(vec![d]), p("ssm.recurrent_param")),
    }
}

/// Mixer weights without a block norm, also used by parallel hybrid blocks.
pub(super) fn take_ssm_mixer_weights(
    b: &mut Builder,
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    li: usize,
) -> SsmMixerW {
    if c.rglru.is_some() {
        return SsmMixerW::RgLru(take_rglru_mixer_weights(b, decls, idx, c, li));
    }
    let ssm = c
        .ssm
        .as_ref()
        .expect("a recurrent layer implies an SsmConfig");
    let h = c.hidden;
    let (di, cd) = (ssm.d_inner(), ssm.conv_dim);
    let p = |k: &str| format!("params['layers'][{li}]['{k}']");
    let in_proj = take_weight(b, decls, idx, c, ssm.in_proj_dim(), h, p("ssm.in_proj"));
    let in_proj_b = ssm.use_bias.then(|| {
        take_arg(
            decls,
            idx,
            Ty::f32(vec![ssm.in_proj_dim()]),
            p("ssm.in_proj_b"),
        )
    });
    let conv_w = take_arg(
        decls,
        idx,
        Ty::f32(vec![cd, 1, ssm.conv_kernel]),
        p("ssm.conv_w"),
    );
    let conv_b = ssm
        .use_conv_bias
        .then(|| take_arg(decls, idx, Ty::f32(vec![cd]), p("ssm.conv_b")));
    match ssm.kind {
        SsmKind::Mamba2 => {
            let nh = ssm.n_heads;
            let dt_bias = take_arg(decls, idx, Ty::f32(vec![nh]), p("ssm.dt_bias"));
            let a_log = take_arg(decls, idx, Ty::f32(vec![nh]), p("ssm.a_log"));
            let d = take_arg(decls, idx, Ty::f32(vec![nh]), p("ssm.d"));
            let norm_w = c
                .falcon_h1
                .as_ref()
                .is_none_or(|f| f.rms_norm)
                .then(|| take_arg(decls, idx, Ty::f32(vec![di]), p("ssm.norm_w")));
            SsmMixerW::Mamba2(Mamba2MixerW {
                in_proj,
                in_proj_b,
                conv_w,
                conv_b,
                dt_bias,
                a_log,
                d,
                norm_w,
                falcon: c.falcon_h1.clone(),
                out_proj: take_weight(b, decls, idx, c, h, di, p("ssm.out_proj")),
                out_proj_b: c
                    .falcon_h1
                    .as_ref()
                    .map_or(ssm.use_bias, |f| f.out_bias)
                    .then(|| take_arg(decls, idx, Ty::f32(vec![h]), p("ssm.out_proj_b"))),
            })
        }
        SsmKind::Mamba1 { dt_rank, bcdt_norm } => {
            let x_proj = take_weight(
                b,
                decls,
                idx,
                c,
                dt_rank + 2 * ssm.state_size,
                di,
                p("ssm.x_proj"),
            );
            let dt_proj = take_weight(b, decls, idx, c, di, dt_rank, p("ssm.dt_proj"));
            let dt_proj_b = take_arg(decls, idx, Ty::f32(vec![di]), p("ssm.dt_proj_b"));
            let a_log = take_arg(
                decls,
                idx,
                Ty::f32(vec![di, ssm.state_size]),
                p("ssm.a_log"),
            );
            let d = take_arg(decls, idx, Ty::f32(vec![di]), p("ssm.d"));
            let n = ssm.state_size;
            let bcdt_norm_w = (bcdt_norm == BcdtNorm::Weighted).then(|| BcdtNormW {
                dt: take_arg(decls, idx, Ty::f32(vec![dt_rank]), p("ssm.dt_norm_w")),
                b: take_arg(decls, idx, Ty::f32(vec![n]), p("ssm.b_norm_w")),
                c: take_arg(decls, idx, Ty::f32(vec![n]), p("ssm.c_norm_w")),
            });
            SsmMixerW::Mamba1(Mamba1MixerW {
                in_proj,
                in_proj_b,
                conv_w,
                conv_b,
                x_proj,
                dt_proj,
                dt_proj_b,
                a_log,
                d,
                out_proj: take_weight(b, decls, idx, c, h, di, p("ssm.out_proj")),
                out_proj_b: ssm
                    .use_bias
                    .then(|| take_arg(decls, idx, Ty::f32(vec![h]), p("ssm.out_proj_b"))),
                bcdt_norm_w,
            })
        }
        SsmKind::Plamo2 { dt_rank } => {
            let (n, nh) = (ssm.state_size, ssm.n_heads);
            let bcdt_proj = take_weight(b, decls, idx, c, 2 * n + dt_rank, di, p("ssm.bcdt_proj"));
            let dt_proj = take_weight(b, decls, idx, c, nh, dt_rank, p("ssm.dt_proj"));
            let mut vector = |len: usize, name: &str| {
                take_arg(decls, idx, Ty::f32(vec![len]), p(&format!("ssm.{name}")))
            };
            let dt_norm = vector(dt_rank, "dt_norm");
            let b_norm = vector(n, "b_norm");
            let c_norm = vector(n, "c_norm");
            let a_log = vector(nh, "a_log");
            let d = vector(nh, "d");
            let dt_bias = vector(nh, "dt_bias");
            SsmMixerW::Plamo2(ssm::Plamo2MixerW {
                in_proj,
                conv_w,
                bcdt_proj,
                dt_proj,
                dt_norm,
                b_norm,
                c_norm,
                a_log,
                d,
                dt_bias,
                out_proj: take_weight(b, decls, idx, c, h, di, p("ssm.out_proj")),
            })
        }
    }
}

/// One pure Mamba block, `x + mixer(norm(x))`, at the rank of `layout`. The
/// layer's state row is read from and written back to `state`. A Mamba block has
/// no FFN (`Config::layer_has_ffn` is false), so nothing follows the mixer.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_recurrent_block(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    lw: &LayerW,
    li: usize,
    x: &Val,
    layout: &AttnLayout,
    state: &mut RecurrentLayers,
) -> Val {
    let hn = arch_norm(b, c, k, layout, x, &lw.in_ln, None);
    let mixed = emit_recurrent_mixer(b, c, lw, li, &hn, layout, state);
    b.add(x, &mixed)
}

/// Advance only the mixer from an already normalized input.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_recurrent_mixer(
    b: &mut Builder,
    c: &Config,
    lw: &LayerW,
    li: usize,
    hn: &Val,
    layout: &AttnLayout,
    state: &mut RecurrentLayers,
) -> Val {
    let ssm = c.ssm.as_ref();
    let rg = c.rglru.as_ref();
    let ssm = || ssm.expect("a Mamba recurrent layer implies an SsmConfig");
    let w = lw
        .ssm
        .as_ref()
        .expect("a recurrent layer takes SSM mixer weights");
    let s = c
        .state_layer_index(li)
        .expect("a recurrent layer has a state row");
    match layout {
        AttnLayout::Prefill { .. } => {
            let real_len = state
                .real_len
                .clone()
                .expect("the prefill threads real_len to its recurrent layers");
            let current = &state.layers[s];
            let (y, h, conv) = match w {
                SsmMixerW::Mamba2(w) => {
                    ssm::mamba2_mixer_prefill(b, ssm(), w, hn, &real_len, &current.h, &current.conv)
                }
                SsmMixerW::Mamba1(w) => {
                    ssm::mamba1_mixer_prefill(b, ssm(), w, hn, &real_len, &current.h, &current.conv)
                }
                SsmMixerW::Plamo2(w) => {
                    ssm::plamo2_mixer_prefill(b, ssm(), w, hn, &real_len, &current.h, &current.conv)
                }
                SsmMixerW::RgLru(w) => crate::emitter::ssm_rglru::rglru_mixer_prefill(
                    b,
                    rg.expect("a RecurrentGemma mixer has an RgLruConfig"),
                    w,
                    hn,
                    &real_len,
                    &current.h,
                    &current.conv,
                ),
            };
            state.layers[s] = SsmLayerState { h, conv };
            y
        }
        AttnLayout::Single { .. } => {
            let row = b.reshape(hn, vec![1, c.hidden]);
            let (y, next) = match w {
                SsmMixerW::Mamba2(w) => ssm::mamba2_mixer_step(b, ssm(), w, &row, &state.layers[s]),
                SsmMixerW::Mamba1(w) => ssm::mamba1_mixer_step(b, ssm(), w, &row, &state.layers[s]),
                SsmMixerW::Plamo2(w) => ssm::plamo2_mixer_step(b, ssm(), w, &row, &state.layers[s]),
                SsmMixerW::RgLru(w) => crate::emitter::ssm_rglru::rglru_mixer_step(
                    b,
                    rg.expect("a RecurrentGemma mixer has an RgLruConfig"),
                    w,
                    &row,
                    &state.layers[s],
                ),
            };
            state.layers[s] = next;
            b.reshape(&y, vec![c.hidden])
        }
        AttnLayout::Ragged { .. } => {
            // `[B, hidden]` rows, one per slot, each advancing its own state row.
            let (y, next) = match w {
                SsmMixerW::Mamba2(w) => ssm::mamba2_mixer_step(b, ssm(), w, hn, &state.layers[s]),
                SsmMixerW::Mamba1(w) => ssm::mamba1_mixer_step(b, ssm(), w, hn, &state.layers[s]),
                SsmMixerW::Plamo2(w) => ssm::plamo2_mixer_step(b, ssm(), w, hn, &state.layers[s]),
                SsmMixerW::RgLru(w) => crate::emitter::ssm_rglru::rglru_mixer_step(
                    b,
                    rg.expect("a RecurrentGemma mixer has an RgLruConfig"),
                    w,
                    hn,
                    &state.layers[s],
                ),
            };
            state.layers[s] = next;
            y
        }
    }
}

/// Declare one prefill input per state tensor, at its per-sequence shape.
pub(super) fn take_state_args(decls: &mut Vec<ArgDecl>, idx: &mut usize, c: &Config) -> Vec<Val> {
    c.state_tensors()
        .into_iter()
        .map(|spec| take_arg(decls, idx, Ty::f32(spec.dims), spec.name.to_string()))
        .collect()
}

/// Declare one ragged-decode input per state tensor, at `[B, ...dims]`.
pub(super) fn take_batched_state_args(
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    bsz: usize,
) -> Vec<Val> {
    c.state_tensors()
        .into_iter()
        .map(|spec| {
            let mut dims = vec![bsz];
            dims.extend(spec.dims);
            take_arg(decls, idx, Ty::f32(dims), spec.name.to_string())
        })
        .collect()
}

/// Load each state tensor's decode global.
pub(super) fn load_state_globals(b: &mut Builder, c: &Config) -> Vec<Val> {
    c.state_tensors()
        .into_iter()
        .map(|spec| b.global_load(spec.name, Ty::f32(spec.dims)))
        .collect()
}

/// The decode module's state globals and its `@state_import` entry. Both are
/// empty for a config without recurrent state.
pub(super) fn decode_state_entries(c: &Config) -> (String, String) {
    let specs = c.state_tensors();
    if specs.is_empty() {
        return (String::new(), String::new());
    }
    let mut globals = String::new();
    let mut params = Vec::new();
    let mut stores = String::new();
    for (i, spec) in specs.iter().enumerate() {
        let ty = Ty::f32(spec.dims.clone()).render();
        globals.push_str(&format!(
            "  util.global private mutable @{} : {ty}\n",
            spec.name
        ));
        params.push(format!("%s{i}: {ty}"));
        stores.push_str(&format!(
            "    util.global.store %s{i}, @{} : {ty}\n",
            spec.name
        ));
    }
    let import = format!(
        "  func.func public @state_import({}) {{\n{stores}    return\n  }}\n",
        params.join(", ")
    );
    (globals, import)
}
