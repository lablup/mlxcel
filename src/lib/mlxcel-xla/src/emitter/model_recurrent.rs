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
/// Mamba1 `[D,N]` / `[K-1,D]`, RecurrentGemma's RG-LRU `[lru_width,1]` /
/// `[K-1,lru_width]`, and a delta layer `[Hv,Dk,Dv]` / `[K-1,Cd]`.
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

/// One recurrent layer's carried state: an SSM mixer (Mamba2/Mamba1/PLaMo 2),
/// RecurrentGemma's RG-LRU, or a GatedDeltaNet layer (issue #3353).
pub(super) enum MixerLayerState {
    Ssm(SsmLayerState),
    Delta(delta_model::DeltaLayerState),
    /// An LFM2 short-conv layer's conv tail (`[K-1, C]` in the prefill,
    /// `[B, K-1, C]` in a decode), its only state (issue #4200).
    Conv(Val),
}

/// The per-layer recurrent state a graph threads through its layer loop, plus
/// the prefill row count the prefill mixer masks with.
pub(super) struct RecurrentLayers {
    /// One entry per visit of a recurrent layer, indexed by
    /// [`LayerVisit::state_row`].
    /// Prefill rows are per-sequence (`h [H,P,N]` for Mamba2 or `[D,N]` for
    /// Mamba1, plus `conv [K-1,C]`; `s [Hv,Dk,Dv]` plus `conv [K-1,Cd]` for a
    /// delta layer); single-sequence decode adds a batch of one.
    /// Empty for an RWKV7 config, whose layers live in `rwkv7`.
    layers: Vec<MixerLayerState>,
    /// The RWKV7 flavor of the same ABI (issue #3355): a WKV7 matrix state and
    /// the two token-shift vectors per layer, plus the layer-threaded value
    /// residual. `None` for every other config.
    pub(super) rwkv7: Option<rwkv7::Rwkv7State>,
    /// `real_len` of the prefill; `None` in a decode graph.
    pub(super) real_len: Option<Val>,
}

/// The carried state of one delta-rule layer (Qwen3 GatedDeltaNet or Kimi
/// KDA): the delta-rule matrix and the short-conv tail. Re-exported so the KDA
/// emitter shares the single definition with [`MixerLayerState::Delta`].
pub(super) use delta_model::DeltaLayerState;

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
        if c.short_conv.is_some() {
            return Self {
                layers: split_conv_tails(b, c, tensors, None, real_len.is_some()),
                rwkv7: None,
                real_len,
            };
        }
        // A Qwen3-Next / Qwen3.5 hybrid threads delta state (issue #3353); so
        // does Kimi-Linear KDA (issue #3354). Both carry `[Hv,Dk,Dv]` plus a
        // `[K-1,conv_dim]` short-conv tail, and `state_dims`/`conv_state_dims`
        // size them for either gate.
        if let Some(delta) = &c.delta {
            let [s_all, conv_all] = tensors else {
                panic!("a delta config threads exactly two state tensors");
            };
            let state = delta.state_dims();
            let conv = delta.conv_state_dims();
            let unbatched = real_len.is_some();
            let layers = (0..c.recurrent_layer_count())
                .map(|s| {
                    let sv = b.slice(
                        s_all,
                        &[(s, s + 1), (0, state[0]), (0, state[1]), (0, state[2])],
                    );
                    let cv = b.slice(conv_all, &[(s, s + 1), (0, conv[0]), (0, conv[1])]);
                    MixerLayerState::Delta(delta_model::DeltaLayerState {
                        s: if unbatched {
                            b.reshape(&sv, state.clone())
                        } else {
                            sv
                        },
                        conv: if unbatched {
                            b.reshape(&cv, conv.clone())
                        } else {
                            cv
                        },
                    })
                })
                .collect();
            return Self {
                layers,
                rwkv7: None,
                real_len,
            };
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
                let state = if unbatched {
                    SsmLayerState {
                        h: b.reshape(&h, h_dims.clone()),
                        conv: b.reshape(&conv, conv_dims.clone()),
                    }
                } else {
                    SsmLayerState { h, conv }
                };
                MixerLayerState::Ssm(state)
            })
            .collect();
        Self {
            layers,
            rwkv7: None,
            real_len,
        }
    }

    /// Split per-slot state tensors (`[B, L, ...]`, the ragged decode inputs, in
    /// [`Config::state_tensors`] order) into per-layer `[B, ...]` states for the
    /// batched mixer step.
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
        if c.short_conv.is_some() {
            return Self {
                layers: split_conv_tails(b, c, tensors, Some(bsz), false),
                rwkv7: None,
                real_len: None,
            };
        }
        if let Some(delta) = &c.delta {
            let [s_all, conv_all] = tensors else {
                panic!("a delta config threads exactly two state tensors");
            };
            let state = delta.state_dims();
            let conv = delta.conv_state_dims();
            let layers = (0..c.recurrent_layer_count())
                .map(|s| {
                    let sv = b.slice(
                        s_all,
                        &[
                            (0, bsz),
                            (s, s + 1),
                            (0, state[0]),
                            (0, state[1]),
                            (0, state[2]),
                        ],
                    );
                    let cv = b.slice(
                        conv_all,
                        &[(0, bsz), (s, s + 1), (0, conv[0]), (0, conv[1])],
                    );
                    let mut s_shape = vec![bsz];
                    s_shape.extend(&state);
                    let mut conv_shape = vec![bsz];
                    conv_shape.extend(&conv);
                    MixerLayerState::Delta(delta_model::DeltaLayerState {
                        s: b.reshape(&sv, s_shape),
                        conv: b.reshape(&cv, conv_shape),
                    })
                })
                .collect();
            return Self {
                layers,
                rwkv7: None,
                real_len: None,
            };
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
                MixerLayerState::Ssm(SsmLayerState {
                    h: b.reshape(&h, with_batch(&h_dims)),
                    conv: b.reshape(&conv, with_batch(&conv_dims)),
                })
            })
            .collect();
        Self {
            layers,
            rwkv7: None,
            real_len: None,
        }
    }

    /// Write every advanced `[B, ...]` layer state back into its row of the
    /// per-slot tensors `base` (`[B, L, ...]`), in [`Config::state_tensors`]
    /// order.
    pub(super) fn join_rows(&self, b: &mut Builder, base: &[Val]) -> Vec<Val> {
        if let Some(state) = &self.rwkv7 {
            return state.join_rows(b, base);
        }
        if let [conv_all] = base {
            return vec![join_conv_tails(b, &self.layers, conv_all, 1)];
        }
        let [state_all, conv_all] = base else {
            return Vec::new();
        };
        let mut state_all = state_all.clone();
        let mut conv_all = conv_all.clone();
        let zero = b.const_i32(0);
        for (s, layer) in self.layers.iter().enumerate() {
            let row = b.const_i32(i32::try_from(s).expect("recurrent layer index fits i32"));
            let (state, conv) = match layer {
                MixerLayerState::Ssm(st) => (&st.h, &st.conv),
                MixerLayerState::Delta(st) => (&st.s, &st.conv),
                MixerLayerState::Conv(_) => unreachable!("a short-conv config threads one tensor"),
            };
            let mut state_shape = vec![state_all.ty.shape[0], 1];
            state_shape.extend(&state_all.ty.shape[2..]);
            let mut conv_shape = vec![conv_all.ty.shape[0], 1];
            conv_shape.extend(&conv_all.ty.shape[2..]);
            let state_row = b.reshape(state, state_shape);
            let conv_row = b.reshape(conv, conv_shape);
            let mut state_starts = vec![zero.clone(); state_all.ty.shape.len()];
            state_starts[1] = row.clone();
            let state_starts = state_starts.iter().collect::<Vec<_>>();
            state_all = b.dynamic_update_slice(&state_all, &state_row, &state_starts);
            let mut conv_starts = vec![zero.clone(); conv_all.ty.shape.len()];
            conv_starts[1] = row;
            let conv_starts = conv_starts.iter().collect::<Vec<_>>();
            conv_all = b.dynamic_update_slice(&conv_all, &conv_row, &conv_starts);
        }
        vec![state_all, conv_all]
    }

    /// Write every advanced layer state back into the stacked tensors `base`
    /// (the graph inputs or the loaded globals), in [`Config::state_tensors`]
    /// order.
    pub(super) fn join(&self, b: &mut Builder, base: &[Val]) -> Vec<Val> {
        if let Some(state) = &self.rwkv7 {
            return state.join(b, base);
        }
        if let [conv_all] = base {
            return vec![join_conv_tails(b, &self.layers, conv_all, 0)];
        }
        let [state_all, conv_all] = base else {
            return Vec::new();
        };
        let mut state_all = state_all.clone();
        let mut conv_all = conv_all.clone();
        let zero = b.const_i32(0);
        for (s, layer) in self.layers.iter().enumerate() {
            let row = b.const_i32(i32::try_from(s).expect("recurrent layer index fits i32"));
            let (state, conv) = match layer {
                MixerLayerState::Ssm(st) => (&st.h, &st.conv),
                MixerLayerState::Delta(st) => (&st.s, &st.conv),
                MixerLayerState::Conv(_) => unreachable!("a short-conv config threads one tensor"),
            };
            let mut state_shape = vec![1];
            state_shape.extend(&state_all.ty.shape[1..]);
            let mut conv_shape = vec![1];
            conv_shape.extend(&conv_all.ty.shape[1..]);
            let state_row = b.reshape(state, state_shape);
            let conv_row = b.reshape(conv, conv_shape);
            let mut state_starts = vec![zero.clone(); state_all.ty.shape.len()];
            state_starts[0] = row.clone();
            let state_starts = state_starts.iter().collect::<Vec<_>>();
            state_all = b.dynamic_update_slice(&state_all, &state_row, &state_starts);
            let mut conv_starts = vec![zero.clone(); conv_all.ty.shape.len()];
            conv_starts[0] = row;
            let conv_starts = conv_starts.iter().collect::<Vec<_>>();
            conv_all = b.dynamic_update_slice(&conv_all, &conv_row, &conv_starts);
        }
        vec![state_all, conv_all]
    }

    /// The delta-rule state row of recurrent layer ordinal `s` (Qwen3
    /// GatedDeltaNet or Kimi KDA, issues #3353/#3354).
    pub(super) fn delta_state(&self, s: usize) -> &DeltaLayerState {
        delta_state(&self.layers[s])
    }

    /// Replace the delta-rule state row of recurrent layer ordinal `s`.
    pub(super) fn set_delta_state(&mut self, s: usize, state: DeltaLayerState) {
        self.layers[s] = MixerLayerState::Delta(state);
    }

    /// The prefill's `real_len`, or a panic in a decode graph.
    pub(super) fn prefill_real_len(&self) -> &Val {
        self.real_len
            .as_ref()
            .expect("the prefill threads real_len to its recurrent layers")
    }
}

/// Split the stacked short-conv tails `[L, K-1, C]` (or per-slot
/// `[B, L, K-1, C]` when `bsz` is `Some`) into one row per layer: `[K-1, C]`
/// for the prefill (`unbatched`), else `[1, K-1, C]` / `[B, K-1, C]`.
fn split_conv_tails(
    b: &mut Builder,
    c: &Config,
    tensors: &[Val],
    bsz: Option<usize>,
    unbatched: bool,
) -> Vec<MixerLayerState> {
    let [all] = tensors else {
        panic!("a short-conv config threads exactly one state tensor");
    };
    let lead = c
        .short_conv
        .as_ref()
        .expect("a short-conv config has a ShortConvConfig")
        .state_dims();
    (0..c.recurrent_layer_count())
        .map(|s| {
            let row = match bsz {
                Some(bsz) => slice_row_rows(b, all, s, bsz, &lead),
                None => slice_row(b, all, s, &lead),
            };
            let mut shape = match (bsz, unbatched) {
                (Some(bsz), _) => vec![bsz],
                (None, true) => Vec::new(),
                (None, false) => vec![1],
            };
            shape.extend(&lead);
            MixerLayerState::Conv(b.reshape(&row, shape))
        })
        .collect()
}

/// Write every short-conv tail back into its row of `all` along the layer
/// axis `axis` (0 for `[L, ...]`, 1 for the per-slot `[B, L, ...]`).
fn join_conv_tails(b: &mut Builder, layers: &[MixerLayerState], all: &Val, axis: usize) -> Val {
    let zero = b.const_i32(0);
    let mut all = all.clone();
    for (s, layer) in layers.iter().enumerate() {
        let MixerLayerState::Conv(tail) = layer else {
            unreachable!("a short-conv config carries only conv tails");
        };
        let mut shape = all.ty.shape.clone();
        shape[axis] = 1;
        let row = b.reshape(tail, shape);
        let mut starts = vec![zero.clone(); all.ty.shape.len()];
        starts[axis] = b.const_i32(i32::try_from(s).expect("recurrent layer index fits i32"));
        let starts = starts.iter().collect::<Vec<_>>();
        all = b.dynamic_update_slice(&all, &row, &starts);
    }
    all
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
        sinks: None,
        down_bias: None,
        gate_bias: None,
        up_bias: None,
        moe: None,
        phi4_lora: None,
        ssm: Some(mixer),
        rwkv7: None,
        delta: None,
        kda: None,
        layer_scalar: None,
        ple: None,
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
    if let Some(sc) = c.short_conv.as_ref() {
        // `push_ssm_layer_specs` (`weights.rs`) lists the same order.
        use crate::emitter::ssm_short_conv::ShortConvMixerW;
        let p = |k: &str| format!("params['layers'][{li}]['{k}']");
        let (h, ch) = (c.hidden, sc.channels);
        return SsmMixerW::ShortConv(ShortConvMixerW {
            in_proj: take_weight(b, decls, idx, c, 3 * ch, h, p("conv.in_proj")),
            conv_w: take_arg(
                decls,
                idx,
                Ty::f32(vec![ch, 1, sc.kernel]),
                p("conv.conv_w"),
            ),
            conv_b: sc
                .bias
                .then(|| take_arg(decls, idx, Ty::f32(vec![ch]), p("conv.conv_b"))),
            out_proj: take_weight(b, decls, idx, c, h, ch, p("conv.out_proj")),
        });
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
    visit: &LayerVisit,
    x: &Val,
    layout: &AttnLayout,
    state: &mut RecurrentLayers,
) -> Val {
    let hn = arch_norm(b, c, k, layout, x, &lw.in_ln, None);
    let mixed = emit_recurrent_mixer(b, c, k, lw, visit, &hn, layout, state);
    b.add(x, &mixed)
}

/// The SSM state of a recurrent layer entry.
fn ssm_state(layer: &MixerLayerState) -> &SsmLayerState {
    match layer {
        MixerLayerState::Ssm(state) => state,
        MixerLayerState::Delta(_) | MixerLayerState::Conv(_) => {
            panic!("an SSM layer reads an SSM state row")
        }
    }
}

/// The delta state of a recurrent layer entry.
fn delta_state(layer: &MixerLayerState) -> &delta_model::DeltaLayerState {
    match layer {
        MixerLayerState::Delta(state) => state,
        MixerLayerState::Ssm(_) | MixerLayerState::Conv(_) => {
            panic!("a delta layer reads a delta state row")
        }
    }
}

/// Advance only the mixer from an already normalized input.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_recurrent_mixer(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    lw: &LayerW,
    visit: &LayerVisit,
    hn: &Val,
    layout: &AttnLayout,
    state: &mut RecurrentLayers,
) -> Val {
    let s = visit.state_row.expect("a recurrent layer has a state row");
    // An LFM2 short-conv layer advances only its conv tail (issue #4200).
    if let Some(sc) = c.short_conv.as_ref() {
        let Some(SsmMixerW::ShortConv(w)) = lw.ssm.as_ref() else {
            panic!("a short-conv layer takes short-conv mixer weights");
        };
        let MixerLayerState::Conv(tail) = &state.layers[s] else {
            panic!("a short-conv layer reads a conv tail row");
        };
        let tail = tail.clone();
        let (y, next) = match layout {
            AttnLayout::Prefill { .. } => {
                let real_len = state.prefill_real_len().clone();
                crate::emitter::ssm_short_conv::short_conv_mixer_prefill(
                    b, sc, w, hn, &real_len, &tail,
                )
            }
            AttnLayout::Single { .. } => {
                let row = b.reshape(hn, vec![1, c.hidden]);
                let (y, next) =
                    crate::emitter::ssm_short_conv::short_conv_mixer_step(b, sc, w, &row, &tail);
                (b.reshape(&y, vec![c.hidden]), next)
            }
            AttnLayout::Ragged { .. } => {
                crate::emitter::ssm_short_conv::short_conv_mixer_step(b, sc, w, hn, &tail)
            }
        };
        state.layers[s] = MixerLayerState::Conv(next);
        return y;
    }
    // A GatedDeltaNet layer (Qwen3-Next / Qwen3.5) advances the delta-rule
    // state (issue #3353).
    if let Some(delta) = c.delta.as_ref() {
        let w = lw
            .delta
            .as_ref()
            .expect("a delta layer takes GatedDelta mixer weights");
        match layout {
            AttnLayout::Prefill { .. } => {
                let real_len = state
                    .real_len
                    .clone()
                    .expect("the prefill threads real_len to its recurrent layers");
                let current = delta_state(&state.layers[s]).clone();
                let (y, s_t, conv) = delta_model::gated_delta_mixer_prefill(
                    b,
                    k,
                    delta,
                    w,
                    hn,
                    &real_len,
                    &current.s,
                    &current.conv,
                );
                state.layers[s] =
                    MixerLayerState::Delta(delta_model::DeltaLayerState { s: s_t, conv });
                y
            }
            AttnLayout::Single { .. } => {
                let row = b.reshape(hn, vec![1, c.hidden]);
                let current = delta_state(&state.layers[s]).clone();
                let (y, next) = delta_model::gated_delta_mixer_step(b, k, delta, w, &row, &current);
                state.layers[s] = MixerLayerState::Delta(next);
                b.reshape(&y, vec![c.hidden])
            }
            AttnLayout::Ragged { .. } => {
                let current = delta_state(&state.layers[s]).clone();
                let (y, next) = delta_model::gated_delta_mixer_step(b, k, delta, w, hn, &current);
                state.layers[s] = MixerLayerState::Delta(next);
                y
            }
        }
    } else {
        let ssm = c.ssm.as_ref();
        let rg = c.rglru.as_ref();
        let ssm = || ssm.expect("a Mamba recurrent layer implies an SsmConfig");
        let w = lw
            .ssm
            .as_ref()
            .expect("a recurrent layer takes SSM mixer weights");
        match layout {
            AttnLayout::Prefill { .. } => {
                let real_len = state
                    .real_len
                    .clone()
                    .expect("the prefill threads real_len to its recurrent layers");
                let current = ssm_state(&state.layers[s]).clone();
                let (y, h, conv) = match w {
                    SsmMixerW::Mamba2(w) => ssm::mamba2_mixer_prefill(
                        b,
                        ssm(),
                        w,
                        hn,
                        &real_len,
                        &current.h,
                        &current.conv,
                    ),
                    SsmMixerW::Mamba1(w) => ssm::mamba1_mixer_prefill(
                        b,
                        ssm(),
                        w,
                        hn,
                        &real_len,
                        &current.h,
                        &current.conv,
                    ),
                    SsmMixerW::Plamo2(w) => ssm::plamo2_mixer_prefill(
                        b,
                        ssm(),
                        w,
                        hn,
                        &real_len,
                        &current.h,
                        &current.conv,
                    ),
                    SsmMixerW::RgLru(w) => crate::emitter::ssm_rglru::rglru_mixer_prefill(
                        b,
                        rg.expect("a RecurrentGemma mixer has an RgLruConfig"),
                        w,
                        hn,
                        &real_len,
                        &current.h,
                        &current.conv,
                    ),
                    SsmMixerW::ShortConv(_) => unreachable!("short conv returns above"),
                };
                state.layers[s] = MixerLayerState::Ssm(SsmLayerState { h, conv });
                y
            }
            AttnLayout::Single { .. } => {
                let row = b.reshape(hn, vec![1, c.hidden]);
                let current = ssm_state(&state.layers[s]).clone();
                let (y, next) = match w {
                    SsmMixerW::Mamba2(w) => ssm::mamba2_mixer_step(b, ssm(), w, &row, &current),
                    SsmMixerW::Mamba1(w) => ssm::mamba1_mixer_step(b, ssm(), w, &row, &current),
                    SsmMixerW::Plamo2(w) => ssm::plamo2_mixer_step(b, ssm(), w, &row, &current),
                    SsmMixerW::RgLru(w) => crate::emitter::ssm_rglru::rglru_mixer_step(
                        b,
                        rg.expect("a RecurrentGemma mixer has an RgLruConfig"),
                        w,
                        &row,
                        &current,
                    ),
                    SsmMixerW::ShortConv(_) => unreachable!("short conv returns above"),
                };
                state.layers[s] = MixerLayerState::Ssm(next);
                b.reshape(&y, vec![c.hidden])
            }
            AttnLayout::Ragged { .. } => {
                // `[B, hidden]` rows, one per slot, each advancing its own state row.
                let current = ssm_state(&state.layers[s]).clone();
                let (y, next) = match w {
                    SsmMixerW::Mamba2(w) => ssm::mamba2_mixer_step(b, ssm(), w, hn, &current),
                    SsmMixerW::Mamba1(w) => ssm::mamba1_mixer_step(b, ssm(), w, hn, &current),
                    SsmMixerW::Plamo2(w) => ssm::plamo2_mixer_step(b, ssm(), w, hn, &current),
                    SsmMixerW::RgLru(w) => crate::emitter::ssm_rglru::rglru_mixer_step(
                        b,
                        rg.expect("a RecurrentGemma mixer has an RgLruConfig"),
                        w,
                        hn,
                        &current,
                    ),
                    SsmMixerW::ShortConv(_) => unreachable!("short conv returns above"),
                };
                state.layers[s] = MixerLayerState::Ssm(next);
                y
            }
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
