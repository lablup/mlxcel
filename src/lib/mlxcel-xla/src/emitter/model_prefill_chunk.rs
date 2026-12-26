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

//! The chunked prefill graphs (issue #4417).
//!
//! `prefill.main` and `prefill_embeddings.main` run the decoder over `chunk`
//! rows starting at cache row `start`. They read the KV cache, return only the
//! rows they computed, and never return logits: the runtime writes the rows
//! into the cache, moves `start` on, and calls `prefill.head` once, on the
//! hidden row of the last prompt token.
//!
//! ```text
//! main(weights.., [adapter_mode], tokens[C] | embeddings[C,H], positions[C] | [3,C],
//!      start, last_index, kcache[L,S,h,d], vcache[L,S,h,d], [attention_bias[C,P+C]])
//!     -> (hidden[H], k_rows[L,C,h,d], v_rows[L,C,h,d])
//! head(weights.., hidden[H]) -> logits[V] | token
//! ```
//!
//! The score key axis is `P + C`: the first `P` cache rows
//! ([`past_rows`]), of which only those below `start` are visible, then the
//! chunk's own rows. No mask or score has two capacity-sized axes.

use super::super::prefill_plan::past_rows;
use super::*;

/// The cached rows a chunk scores against, before its own.
pub(super) struct PrefillPast {
    kcache: Val,
    vcache: Val,
    rows: usize,
    /// The causal mask of the global layers, split; `None` when the entry's
    /// own bias is the mask.
    split: Option<SplitMask>,
}

/// A causal chunk mask in two parts that IREE can fuse into the score matmul.
///
/// The whole mask depends on `start`, so it is a `[chunk, keys]` tensor, and
/// the group axis of the scores keeps IREE from fusing that: every layer would
/// run one more pass over its scores. A function of the indices fuses, and so
/// does a vector along the keys.
struct SplitMask {
    /// Every cached row, and the chunk's own rows up to the query's: one per
    /// `[n_kv, chunk, group, keys]` score shape. Every step of it has that
    /// shape, because IREE evaluates a smaller one into a constant tensor.
    causal: Vec<Val>,
    /// `[keys]`: hides the cache rows this prompt has not written yet.
    unwritten: Val,
}

impl PrefillPast {
    pub(super) fn splits_mask(&self, c: &Config, li: usize) -> bool {
        self.split.is_some() && !c.is_windowed_layer(li)
    }

    /// The split mask of layer `li`: its causal part in the score shape and its
    /// key part. `None` for a windowed layer and for a caller's bias, whose
    /// mask is one `[chunk, keys]` tensor.
    pub(super) fn split_mask(
        &self,
        c: &Config,
        li: usize,
        score_shape: &[usize],
    ) -> Option<(&Val, &Val)> {
        let split = self.split.as_ref().filter(|_| self.splits_mask(c, li))?;
        let causal = split.causal.iter().find(|m| m.ty.shape == score_shape);
        Some((causal.expect("one mask per score shape"), &split.unwritten))
    }

    /// The K/V slabs a visit reads: its (or its donor's) cached rows, followed
    /// by the rows `kk` / `vv` of the current chunk.
    pub(super) fn join(
        &self,
        b: &mut Builder,
        c: &Config,
        visit: &LayerVisit,
        kk: &Val,
        vv: &Val,
    ) -> (Val, Val) {
        let la = c.layer_attn(visit.layer);
        let (ch, cw) = c.kv_row_dims(visit.layer);
        let slab = visit.kv_slab.expect("attention layer has a KV row");
        let mut one = |cache: &Val, new: &Val| {
            let past = b.slice(cache, &[(slab, slab + 1), (0, self.rows), (0, ch), (0, cw)]);
            let past = b.reshape(&past, vec![self.rows, la.n_kv, la.head_dim]);
            b.concatenate(&past, new, 0)
        };
        (one(&self.kcache, kk), one(&self.vcache, vv))
    }
}

/// `prefill`: the token chunk plus the shared head.
pub(super) fn emit_tokens(c: &Config, chunk: usize, sample: bool, precision: Precision) -> String {
    let main = emit_main(c, chunk, precision, PrefillInputKind::Tokens);
    let head = emit_head(c, sample, precision);
    format!("module @prefill {{\n{main}{head}}}\n")
}

/// `prefill_embeddings`: the embeddings chunk. Its logits come from
/// `prefill.head`, which every bundle with a chunked embeddings entry has.
pub(super) fn emit_embeddings(c: &Config, chunk: usize, precision: Precision) -> String {
    let main = emit_main(c, chunk, precision, PrefillInputKind::Embeddings);
    format!("module @prefill_embeddings {{\n{main}}}\n")
}

fn emit_main(
    c: &Config,
    chunk: usize,
    precision: Precision,
    input_kind: PrefillInputKind,
) -> String {
    assert!(
        !c.has_recurrent_state() && c.mla.is_none(),
        "a chunked prefill threads the ordinary KV cache only"
    );
    assert!(
        c.attn_window().is_some() || (0..c.n_layers).all(|li| !c.is_windowed_layer(li)),
        "a windowed layer needs a window mask"
    );
    let (h, seq) = (c.hidden, c.context_capacity);
    let past = past_rows(seq, chunk);
    let keys = past + chunk;
    let mut b = Builder::new()
        .with_precision(precision)
        .with_projection_layout(c.projection_layout);
    let mut decls: Vec<ArgDecl> = Vec::new();
    let mut idx = 0usize;
    let w = take_prefill_weights(&mut b, &mut decls, &mut idx, c);
    let mut arg = |ty: Ty, name: &str| take_arg(&mut decls, &mut idx, ty, name.into());
    let adapter_mode = c.phi4_lora.map(|_| arg(Ty::scalar("i32"), "adapter_mode"));
    let input = match input_kind {
        PrefillInputKind::Tokens => arg(Ty::new(vec![chunk], "i32"), "tokens"),
        PrefillInputKind::Embeddings => arg(Ty::f32(vec![chunk, h]), "embeddings"),
        PrefillInputKind::DeepStack => unreachable!("the DeepStack entry stays one pass"),
    };
    let position_shape = if c.uses_mrope() {
        vec![3, chunk]
    } else {
        vec![chunk]
    };
    let positions = arg(Ty::new(position_shape, "i32"), "positions");
    let start = arg(Ty::scalar("i32"), "start");
    let last_index = arg(Ty::scalar("i32"), "last_index");
    let cache = Ty::f32(vec![
        c.attn_layer_count(),
        seq,
        c.cache_heads(),
        c.cache_dim(),
    ]);
    let kcache_in = arg(cache.clone(), "kcache");
    let vcache_in = arg(cache, "vcache");
    let bias = matches!(input_kind, PrefillInputKind::Embeddings)
        .then(|| arg(Ty::f32(vec![chunk, keys]), "attention_bias"));

    let k = emit_consts(&mut b, c);
    let (x, ple) = if bias.is_some() {
        (input, None)
    } else {
        let token_index = b.reshape(&input, vec![chunk, 1]);
        let x = b.gather(&w.embed, &token_index);
        let x = scale_embedding(&mut b, c, x, vec![chunk, h]);
        let ple = w
            .ple
            .as_ref()
            .map(|ple| ple_core::emit_input_head(&mut b, c, &k, ple, &input, &x, chunk));
        (x, ple)
    };
    let (cos, sin, cos_local, sin_local) = prefill_rope(&mut b, c, &k, &positions, chunk);

    // The cache row of each query, and of each key. A past row at or after
    // `start` holds nothing of this prompt (the runtime cleared it), so it gets
    // a row number no query reaches.
    let rows = b.iota(chunk);
    let start_rows = b.broadcast(&start, &[], vec![chunk]);
    let query_rows = b.add(&start_rows, &rows);
    let past_index = b.iota(past);
    let limit = b.broadcast(&start, &[], vec![past]);
    let written = b.compare("LT", &past_index, &limit, "SIGNED");
    let never = b.const_i32(i32::MAX);
    let never = b.broadcast(&never, &[], vec![past]);
    let past_index = b.select(&written, &past_index, &never);
    let key_rows = b.concatenate(&past_index, &query_rows, 0);
    let q = b.broadcast(&query_rows, &[0], vec![chunk, keys]);
    let key = b.broadcast(&key_rows, &[1], vec![chunk, keys]);
    let (mask, mask_local, split) = if let Some(bias) = bias {
        let negs = b.broadcast(&k.neg_big, &[], vec![chunk, keys]);
        let local = windowed_mask(&mut b, c, &q, &key, &bias, &negs);
        (bias, local, None)
    } else {
        let (mask, local) = causal_masks(&mut b, c, &k, &q, &key);
        let split = emit_split_mask(&mut b, c, &k, &rows, &written, keys);
        (mask, local, Some(split))
    };
    let past = PrefillPast {
        kcache: kcache_in,
        vcache: vcache_in,
        rows: past,
        split,
    };

    let layout = AttnLayout::Prefill {
        lp: chunk,
        adapter_mode,
        cos,
        sin,
        cos_local,
        sin_local,
        mask,
        mask_local,
        qscale: temperature_qscale(&mut b, c, &positions, true),
        past: Some(past),
    };
    let new_rows = Ty::f32(vec![
        c.attn_layer_count(),
        chunk,
        c.cache_heads(),
        c.cache_dim(),
    ]);
    let mut kcache = b.broadcast(&k.zero, &[], new_rows.shape.clone());
    let mut vcache = b.broadcast(&k.zero, &[], new_rows.shape.clone());
    let mut state = RecurrentLayers::split(&mut b, c, &[], None);
    let mut x = x;
    for visit in c.layer_visits() {
        x = emit_transformer_layer(
            &mut b,
            c,
            &k,
            &w.layers[visit.layer],
            &visit,
            &x,
            &layout,
            &mut kcache,
            &mut vcache,
            &mut state,
            ple.as_ref(),
        );
        if visit.norm_after {
            x = emit_final_norm(
                &mut b,
                c,
                &k,
                &layout,
                &x,
                &w.final_norm,
                &w.final_norm_bias,
            );
        }
    }
    let last = b.dynamic_slice(&x, &[&last_index, &k.c0], vec![1, h]);
    let last = b.reshape(&last, vec![h]);

    let sig = render_signature(&decls);
    let (hidden_ty, rows_ty) = (last.ty.render(), new_rows.render());
    format!(
        "  func.func public @main({sig}) -> ({hidden_ty}, {rows_ty}, {rows_ty}) {{\n{body}    return {}, {}, {} : {hidden_ty}, {rows_ty}, {rows_ty}\n  }}\n",
        last.name,
        kcache.name,
        vcache.name,
        body = b.body(),
    )
}

/// `rows` is the chunk's `[chunk]` row index and `written` marks the past rows
/// this prompt has filled.
fn emit_split_mask(
    b: &mut Builder,
    c: &Config,
    k: &Consts,
    rows: &Val,
    written: &Val,
    keys: usize,
) -> SplitMask {
    let (chunk, past) = (rows.ty.shape[0], written.ty.shape[0]);
    let first = b.const_i32(past as i32);
    let index = b.iota(keys);
    let mut causal: Vec<Val> = Vec::new();
    for li in (0..c.n_layers).filter(|&li| !c.is_windowed_layer(li)) {
        let shape = vec![c.layer_attn(li).n_kv, chunk, c.layer_group(li), keys];
        if causal.iter().all(|mask| mask.ty.shape != shape) {
            let row = b.broadcast(rows, &[1], shape.clone());
            let first = b.broadcast(&first, &[], shape.clone());
            let row = b.add(&row, &first);
            let col = b.broadcast(&index, &[3], shape);
            causal.push(causal_mask(b, k, &row, &col).0);
        }
    }
    let zeros = b.broadcast(&k.zero, &[], vec![past]);
    let negs = b.broadcast(&k.neg_big, &[], vec![past]);
    let unwritten = b.select(written, &zeros, &negs);
    let own = b.broadcast(&k.zero, &[], vec![chunk]);
    SplitMask {
        causal,
        unwritten: b.concatenate(&unwritten, &own, 0),
    }
}

/// The final norm, the LM head and the logit scaling over one hidden row, so a
/// prompt pays them once and not once per chunk.
fn emit_head(c: &Config, sample: bool, precision: Precision) -> String {
    let h = c.hidden;
    let mut b = Builder::new()
        .with_precision(precision)
        .with_projection_layout(c.projection_layout);
    let mut decls: Vec<ArgDecl> = Vec::new();
    let mut idx = 0usize;
    let w = take_prefill_weights(&mut b, &mut decls, &mut idx, c);
    let hidden = take_arg(&mut decls, &mut idx, Ty::f32(vec![h]), "hidden".into());
    let k = emit_consts(&mut b, c);
    let final_w = scale_norm_w(&mut b, &w.final_norm, c, &k);
    let row = normalize(
        &mut b,
        c,
        &k,
        &hidden,
        final_w.as_ref(),
        w.final_norm_bias.as_ref(),
        h,
    );
    let head = head_weight(&w.embed, &w.lm_head);
    let logits = match b.projection_layout() {
        // `[V, H]` on the left contracts its own inner axis, in f32, so the
        // device reads the weight in place. As the right operand of `x @ W^T`
        // IREE copies the whole head transposed, and a narrowed operand is a
        // whole-head copy too.
        ProjectionLayout::OutIn => {
            b.dot_general_keep_f32(head, &row, &[], &[], &[1], &[0], vec![c.vocab])
        }
        ProjectionLayout::InOut => b.linear_proj(&row, head),
    };
    let logits = apply_logit_scale(&mut b, c, logits);
    let out = if sample { b.argmax(&logits) } else { logits };
    let sig = render_signature(&decls);
    let ty = if sample {
        Ty::scalar("i32").render()
    } else {
        out.ty.render()
    };
    format!(
        "  func.func public @head({sig}) -> {ty} {{\n{body}    return {} : {ty}\n  }}\n",
        out.name,
        body = b.body(),
    )
}
