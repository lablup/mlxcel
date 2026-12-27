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

//! The attention block of a KV-shared layer (Gemma 4 E2B / E4B, #4234).
//!
//! A [`LayerAttn`](super::super::layer_attn::LayerAttn) row with `kv_source`
//! has no key or value projection and no key norm. It projects, norms and
//! rotates its own query, then scores it against the donor layer's cache
//! slab, which already holds normed and rotated keys and normed values. The
//! layer applies its own mask, so a sliding layer keeps its own window over
//! the donor's full-length slab, and it writes nothing to the cache.
//!
//! The donor's index is lower, so in the decode graphs its write of the
//! current token precedes this read in the same step, and in prefill its
//! whole block is already in the cache tensor.

use super::*;

/// Emit a KV-shared layer's attention for graph kind `layout`: the shared
/// normed input and the `o_proj` output after any post-attention norm, without
/// the residual add, like [`super::emit_attention`].
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_attention(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    lw: &LayerW,
    visit: &LayerVisit,
    x: &Val,
    layout: &AttnLayout,
    kcache: &Val,
    vcache: &Val,
) -> (Val, Val) {
    let li = visit.layer;
    let hn = arch_norm(b, c, k, layout, x, &lw.in_ln, lw.in_ln_bias.as_ref());
    let la = c.layer_attn(li);
    let q = layout.project_q(b, c, &la, &hn, lw);
    let q = if c.qk_norm_after_rope {
        q
    } else {
        apply_q_norm(b, c, k, lw, li, q)
    };
    let q = if c.layer_uses_rope(li) {
        layout.rope_one(b, c, li, &q, c.n_q)
    } else {
        q
    };
    let q = if c.qk_norm_after_rope {
        apply_q_norm(b, c, k, lw, li, q)
    } else {
        q
    };
    let (kslab, vslab) = layout.read_kv(b, c, visit, kcache, vcache);
    let scores = layout.raw_scores(b, c, li, &q, &kslab);
    let scores = apply_scale_and_softcap(b, c, k, scores);
    let scores = layout.add_mask(b, c, li, &scores);
    let attn = attention_probs(b, c, k, layout, &scores, lw.sinks.as_ref());
    let o = layout.context(b, c, li, &attn, &vslab);
    let attn_out = layout.o_proj(b, &o, lw, lw.wo_bias.as_ref());
    let attn_out = post_attn_norm(b, c, k, layout, attn_out, lw);
    (hn, attn_out)
}

/// The query half of layer `li`'s q/k norm, under the same per-layer rules as
/// an owning layer's `apply_qk_norm`; a no-op when the layer has none.
fn apply_q_norm(b: &mut Builder, c: &Config, k: &Consts, lw: &LayerW, li: usize, q: Val) -> Val {
    let Some(qn) = c.layer_qk_norm(li) else {
        return q;
    };
    if qn.weightless {
        return last_axis_rms(b, &q, k);
    }
    let qw = lw
        .q_norm
        .as_ref()
        .expect("qk_norm arch has a q_norm weight");
    qk_norm_one(b, k, qn, &q, qw)
}
