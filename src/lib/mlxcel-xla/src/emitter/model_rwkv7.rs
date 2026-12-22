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

//! RWKV7 blocks in the shared model graphs (issue #3355).
//!
//! A child of `model`, so it reuses the private weight-argument and layer
//! plumbing. The block owns three threaded state tensors per layer: the WKV7
//! matrix state `wkv_s` and the time-mix / channel-mix token shifts. The value
//! residual (`v_first`) is a per-token value threaded through the layers of one
//! graph build, not state: layer 0 seeds it and every later layer reads it.

use super::*;
use crate::emitter::rwkv7_config::Rwkv7Config;
use crate::emitter::ssm_rwkv7::{self, LoraW, Rwkv7MixerW};

/// One RWKV7 layer's threaded state. Prefill holds `[Hh,D,D]` / `[H]`; the
/// decode graphs hold a leading batch axis.
#[derive(Clone, Debug)]
pub(super) struct Rwkv7LayerState {
    pub s: Val,
    pub shift_attn: Val,
    pub shift_ffn: Val,
}

/// Every RWKV7 layer's state plus the value residual threaded between layers.
#[derive(Clone, Debug)]
pub(super) struct Rwkv7State {
    pub layers: Vec<Rwkv7LayerState>,
    pub v_first: Option<Val>,
}

impl Rwkv7State {
    /// Split the stacked state tensors (in [`Config::state_tensors`] order) into
    /// per-layer states. `real_len` is `Some` for the prefill, whose mixer takes
    /// unbatched state; the single-sequence decode keeps a batch axis of one.
    pub(super) fn split(b: &mut Builder, c: &Config, tensors: &[Val], prefill: bool) -> Self {
        let r = c
            .rwkv7
            .as_ref()
            .expect("an RWKV7 layer implies an Rwkv7Config");
        let [s_all, attn_all, ffn_all] = tensors else {
            panic!("an RWKV7 config threads exactly three state tensors");
        };
        let (heads, dim, hidden) = (r.n_heads, r.head_dim, c.hidden);
        let layers = (0..c.recurrent_layer_count())
            .map(|row| {
                let s = b.slice(s_all, &[(row, row + 1), (0, heads), (0, dim), (0, dim)]);
                let attn = b.slice(attn_all, &[(row, row + 1), (0, hidden)]);
                let ffn = b.slice(ffn_all, &[(row, row + 1), (0, hidden)]);
                if prefill {
                    Rwkv7LayerState {
                        s: b.reshape(&s, vec![heads, dim, dim]),
                        shift_attn: b.reshape(&attn, vec![hidden]),
                        shift_ffn: b.reshape(&ffn, vec![hidden]),
                    }
                } else {
                    Rwkv7LayerState {
                        s,
                        shift_attn: attn,
                        shift_ffn: ffn,
                    }
                }
            })
            .collect();
        Self {
            layers,
            v_first: None,
        }
    }

    /// Split the per-slot `[B, ...]` ragged-decode state tensors.
    pub(super) fn split_rows(b: &mut Builder, c: &Config, tensors: &[Val], bsz: usize) -> Self {
        let r = c
            .rwkv7
            .as_ref()
            .expect("an RWKV7 layer implies an Rwkv7Config");
        let [s_all, attn_all, ffn_all] = tensors else {
            panic!("an RWKV7 config threads exactly three state tensors");
        };
        let (heads, dim, hidden) = (r.n_heads, r.head_dim, c.hidden);
        let layers = (0..c.recurrent_layer_count())
            .map(|row| {
                let s = b.slice(
                    s_all,
                    &[(0, bsz), (row, row + 1), (0, heads), (0, dim), (0, dim)],
                );
                let attn = b.slice(attn_all, &[(0, bsz), (row, row + 1), (0, hidden)]);
                let ffn = b.slice(ffn_all, &[(0, bsz), (row, row + 1), (0, hidden)]);
                Rwkv7LayerState {
                    s: b.reshape(&s, vec![bsz, heads, dim, dim]),
                    shift_attn: b.reshape(&attn, vec![bsz, hidden]),
                    shift_ffn: b.reshape(&ffn, vec![bsz, hidden]),
                }
            })
            .collect();
        Self {
            layers,
            v_first: None,
        }
    }

    /// Write every advanced layer state back into the stacked tensors `base`
    /// (the graph inputs or the loaded globals), in state order.
    pub(super) fn join(&self, b: &mut Builder, base: &[Val]) -> Vec<Val> {
        let [s_all, attn_all, ffn_all] = base else {
            return Vec::new();
        };
        let mut s_all = s_all.clone();
        let mut attn_all = attn_all.clone();
        let mut ffn_all = ffn_all.clone();
        for (row, layer) in self.layers.iter().enumerate() {
            let index = b.const_i32(i32::try_from(row).expect("RWKV7 layer index fits i32"));
            let zero = b.const_i32(0);
            let mut s_shape = vec![1];
            s_shape.extend(&s_all.ty.shape[1..]);
            let s = b.reshape(&layer.s, s_shape);
            let mut s_starts = vec![zero.clone(); s_all.ty.shape.len()];
            s_starts[0] = index.clone();
            let s_starts = s_starts.iter().collect::<Vec<_>>();
            s_all = b.dynamic_update_slice(&s_all, &s, &s_starts);
            let shift_shape = vec![1, attn_all.ty.shape[1]];
            let attn = b.reshape(&layer.shift_attn, shift_shape.clone());
            let ffn = b.reshape(&layer.shift_ffn, shift_shape);
            for (stack, value) in [(&mut attn_all, &attn), (&mut ffn_all, &ffn)] {
                let mut starts = vec![zero.clone(); stack.ty.shape.len()];
                starts[0] = index.clone();
                let starts = starts.iter().collect::<Vec<_>>();
                *stack = b.dynamic_update_slice(stack, value, &starts);
            }
        }
        vec![s_all, attn_all, ffn_all]
    }

    /// Write every advanced `[B, ...]` layer state into its row of the per-slot
    /// tensors `base`.
    pub(super) fn join_rows(&self, b: &mut Builder, base: &[Val]) -> Vec<Val> {
        let [s_all, attn_all, ffn_all] = base else {
            return Vec::new();
        };
        let bsz = s_all.ty.shape[0];
        let mut s_all = s_all.clone();
        let mut attn_all = attn_all.clone();
        let mut ffn_all = ffn_all.clone();
        for (row, layer) in self.layers.iter().enumerate() {
            let index = b.const_i32(i32::try_from(row).expect("RWKV7 layer index fits i32"));
            let zero = b.const_i32(0);
            let mut s_shape = vec![bsz, 1];
            s_shape.extend(&s_all.ty.shape[2..]);
            let s = b.reshape(&layer.s, s_shape);
            let mut s_starts = vec![zero.clone(); s_all.ty.shape.len()];
            s_starts[1] = index.clone();
            let s_starts = s_starts.iter().collect::<Vec<_>>();
            s_all = b.dynamic_update_slice(&s_all, &s, &s_starts);
            let shift_shape = vec![bsz, 1, attn_all.ty.shape[2]];
            let attn = b.reshape(&layer.shift_attn, shift_shape.clone());
            let ffn = b.reshape(&layer.shift_ffn, shift_shape);
            for (stack, value) in [(&mut attn_all, &attn), (&mut ffn_all, &ffn)] {
                let mut starts = vec![zero.clone(); stack.ty.shape.len()];
                starts[1] = index.clone();
                let starts = starts.iter().collect::<Vec<_>>();
                *stack = b.dynamic_update_slice(stack, value, &starts);
            }
        }
        vec![s_all, attn_all, ffn_all]
    }
}

/// Take one RWKV7 layer's weights in the exact order `push_rwkv7_layer_specs`
/// (`weights.rs`) lists. Only the two block norms and the mixer are set on the
/// returned [`LayerW`].
pub(super) fn take_layer_weights(
    b: &mut Builder,
    decls: &mut Vec<ArgDecl>,
    idx: &mut usize,
    c: &Config,
    li: usize,
) -> LayerW {
    let r = c
        .rwkv7
        .as_ref()
        .expect("an RWKV7 layer implies an Rwkv7Config");
    let h = c.hidden;
    let (nh, hd) = (r.n_heads, r.head_dim);
    let p = |k: &str| format!("params['layers'][{li}]['{k}']");
    let vector = |decls: &mut Vec<ArgDecl>, idx: &mut usize, len: usize, name: String| {
        take_arg(decls, idx, Ty::f32(vec![len]), name)
    };
    let in_ln = vector(decls, idx, h, p("attn_norm"));
    let post_ln = vector(decls, idx, h, p("ffn_norm"));
    let pre_norm = (li == 0).then(|| vector(decls, idx, h, p("pre_norm")));
    let mut x_shift = Vec::with_capacity(6);
    for name in ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"] {
        x_shift.push(vector(decls, idx, h, p(&format!("attn.{name}"))));
    }
    let k_k = vector(decls, idx, h, p("attn.k_k"));
    let k_a = vector(decls, idx, h, p("attn.k_a"));
    let r_k = take_arg(decls, idx, Ty::f32(vec![nh, hd]), p("attn.r_k"));
    let r_proj = take_weight(b, decls, idx, c, h, h, p("attn.r_proj"));
    let k_proj = take_weight(b, decls, idx, c, h, h, p("attn.k_proj"));
    let v_proj = take_weight(b, decls, idx, c, h, h, p("attn.v_proj"));
    let o_proj = take_weight(b, decls, idx, c, h, h, p("attn.o_proj"));
    let g_norm_w = vector(decls, idx, h, p("attn.g_norm.weight"));
    let g_norm_b = vector(decls, idx, h, p("attn.g_norm.bias"));
    let mut lora =
        |decls: &mut Vec<ArgDecl>, idx: &mut usize, name: &str, rank: usize, bias: bool| {
            let prefix = format!("attn.{name}");
            let lin1 = take_weight(b, decls, idx, c, rank, h, p(&format!("{prefix}.lora.0")));
            let lin2 = take_weight(b, decls, idx, c, h, rank, p(&format!("{prefix}.lora.2")));
            let bias = bias.then(|| vector(decls, idx, h, p(&format!("{prefix}.lora.2.bias"))));
            LoraW { lin1, lin2, bias }
        };
    let w_lora = lora(decls, idx, "w_lora", r.w_rank, true);
    let a_lora = lora(decls, idx, "a_lora", r.a_rank, true);
    let g_lora = lora(decls, idx, "g_lora", r.g_rank, false);
    let v_lora = (li > 0).then(|| lora(decls, idx, "v_lora", r.v_rank, true));
    let ffn_key = take_weight(b, decls, idx, c, c.inter, h, p("ffn.key"));
    let ffn_value = take_weight(b, decls, idx, c, h, c.inter, p("ffn.value"));
    let ffn_x_k = vector(decls, idx, h, p("ffn.x_k"));
    let x_shift: [Val; 6] = x_shift
        .try_into()
        .unwrap_or_else(|_| panic!("RWKV7 takes exactly six shift vectors"));
    let mixer = Rwkv7MixerW {
        pre_norm,
        x_shift,
        k_k,
        k_a,
        r_k,
        r_proj,
        k_proj,
        v_proj,
        o_proj,
        g_norm_w,
        g_norm_b,
        w_lora,
        a_lora,
        g_lora,
        v_lora,
        ffn_key,
        ffn_value,
        ffn_x_k,
    };
    LayerW {
        down: None,
        gate: None,
        in_ln: Some(in_ln),
        post_ln: Some(post_ln),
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
        ssm: None,
        rwkv7: Some(mixer),
        delta: None,
        kda: None,
        layer_scalar: None,
        ple: None,
    }
}

/// One RWKV7 block at the rank of `layout`, advancing the layer's state.
pub(super) fn emit_block(
    b: &mut Builder,
    c: &Config,
    lw: &LayerW,
    li: usize,
    x: &Val,
    layout: &AttnLayout,
    state: &mut RecurrentLayers,
) -> Val {
    let r: &Rwkv7Config = c
        .rwkv7
        .as_ref()
        .expect("an RWKV7 layer implies a Rwkv7Config");
    let w = lw
        .rwkv7
        .as_ref()
        .expect("an RWKV7 layer takes RWKV7 mixer weights");
    let in_ln = lw.in_ln.as_ref().expect("an RWKV7 layer has attn_norm");
    let post_ln = lw.post_ln.as_ref().expect("an RWKV7 layer has ffn_norm");
    let real_len = state.real_len.clone();
    let row = c
        .state_layer_index(li)
        .expect("an RWKV7 layer has a state row");
    let rwkv7 = state
        .rwkv7
        .as_ref()
        .expect("an RWKV7 config threads RWKV7 state");
    let current = &rwkv7.layers[row];
    let (s0, shift_attn0, shift_ffn0) = (
        current.s.clone(),
        current.shift_attn.clone(),
        current.shift_ffn.clone(),
    );
    let v_first = rwkv7.v_first.clone();
    let sequence = matches!(layout, AttnLayout::Prefill { .. });
    let (y, advanced, shift_attn, shift_ffn, v_first) = if sequence {
        ssm_rwkv7::prefill_block(
            b,
            c,
            r,
            w,
            in_ln,
            post_ln,
            x,
            (&shift_attn0, &shift_ffn0),
            &s0,
            real_len
                .as_ref()
                .expect("the prefill threads real_len to its RWKV7 layers"),
            v_first.as_ref(),
        )
    } else if matches!(layout, AttnLayout::Single { .. }) {
        let rows = b.reshape(x, vec![1, c.hidden]);
        let (y, advanced, a, f, vf) = ssm_rwkv7::step_block(
            b,
            c,
            r,
            w,
            in_ln,
            post_ln,
            &rows,
            (&shift_attn0, &shift_ffn0),
            &s0,
            v_first.as_ref(),
        );
        (
            b.reshape(&y, vec![c.hidden]),
            advanced,
            b.reshape(&a, vec![c.hidden]),
            b.reshape(&f, vec![c.hidden]),
            vf,
        )
    } else {
        ssm_rwkv7::step_block(
            b,
            c,
            r,
            w,
            in_ln,
            post_ln,
            x,
            (&shift_attn0, &shift_ffn0),
            &s0,
            v_first.as_ref(),
        )
    };
    let state = state
        .rwkv7
        .as_mut()
        .expect("an RWKV7 config threads RWKV7 state");
    state.layers[row] = Rwkv7LayerState {
        s: advanced,
        shift_attn,
        shift_ffn,
    };
    state.v_first = Some(v_first);
    y
}
