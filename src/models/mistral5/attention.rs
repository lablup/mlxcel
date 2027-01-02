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

//! Multi-query attention without positional embedding, sparse above
//! `index_topk` keys.
//!
//! Each query attends to the `index_topk` causal keys its indexer scores
//! highest, `score = sum_h relu(iq_h . ik) * weights_proj(x)_h * (Di * Hi)^-0.5`.
//! With at most `index_topk` keys that is every causal key, so plain causal
//! attention runs instead.
//!
//! The indexer key is cached as extra columns of the attention key, as
//! `deepseek_v32` does, so trimming, snapshots and memory accounting of an
//! ordinary [`KVCache`] move both.

use super::loader::Loader;
use mlxcel_core::layers::{KVCache, LayerNorm, UnifiedLinear};
use mlxcel_core::utils::slice_axis;
use mlxcel_core::{MlxArray, UniquePtr, array_shape, astype, dtype, reshape, transpose_axes};

/// Queries attended per step of the sparse path. Each gathers its own
/// `index_topk` keys and values (1 MiB per query at the released geometry).
const SPARSE_ROWS: i32 = 32;

pub(super) struct SparseMqa {
    qkv_proj: UnifiedLinear,
    o_proj: UnifiedLinear,
    q_input_norm: LayerNorm,
    wq_b: UnifiedLinear,
    wk: UnifiedLinear,
    k_norm: LayerNorm,
    weights_proj: UnifiedLinear,
    heads: i32,
    dk: i32,
    dv: i32,
    index_heads: i32,
    index_dim: i32,
    topk: i32,
}

/// The projections of one forward, batch first.
struct Projected {
    /// `[B, H, L, Dk]`.
    q: UniquePtr<MlxArray>,
    /// `[B, 1, L, Dk + Di]`: the attention key, then the indexer key.
    k: UniquePtr<MlxArray>,
    /// `[B, 1, L, Dv]`.
    v: UniquePtr<MlxArray>,
}

impl SparseMqa {
    pub(super) fn load(l: &Loader<'_>, prefix: &str) -> Result<Self, String> {
        let c = l.text();
        let hidden = c.hidden_size;
        let (heads, dk, dv) = (c.num_attention_heads, c.head_dim, c.v_head_dim());
        let (ih, id) = (c.index_n_heads, c.index_head_dim);
        let layer_norm = |leaf: &str, width: usize| -> Result<LayerNorm, String> {
            let key = |part: &str| format!("{prefix}.indexer.{leaf}.{part}");
            Ok(LayerNorm::new(
                l.tensor(&key("weight"), &[width as i32])?,
                Some(l.tensor(&key("bias"), &[width as i32])?),
                c.indexer_norm_eps,
            ))
        };
        let index =
            |leaf: &str, out: usize| l.linear(&format!("{prefix}.indexer.{leaf}"), hidden, out);
        Ok(Self {
            qkv_proj: l.linear(&format!("{prefix}.qkv_proj"), hidden, heads * dk + dk + dv)?,
            o_proj: l.linear(&format!("{prefix}.o_proj"), heads * dv, hidden)?,
            q_input_norm: layer_norm("q_input_norm", hidden)?,
            wq_b: index("wq_b", ih * id)?,
            wk: index("wk", id)?,
            k_norm: layer_norm("k_norm", id)?,
            weights_proj: index("weights_proj", ih)?,
            heads: heads as i32,
            dk: dk as i32,
            dv: dv as i32,
            index_heads: ih as i32,
            index_dim: id as i32,
            topk: c.index_topk as i32,
        })
    }

    fn project(&self, x: &MlxArray) -> Projected {
        let s = array_shape(x);
        let (b, l) = (s[0], s[1]);
        let qkv = self.qkv_proj.forward(x);
        let qw = self.heads * self.dk;
        let q = reshape(&slice_axis(&qkv, 2, 0, qw), &[b, l, self.heads, self.dk]);
        let k = slice_axis(&qkv, 2, qw, qw + self.dk);
        let v = slice_axis(&qkv, 2, qw + self.dk, qw + self.dk + self.dv);
        let ik = self.k_norm.forward(&self.wk.forward(x));
        let ik = astype(&ik, mlxcel_core::array_dtype(&k));
        Projected {
            q: transpose_axes(&q, &[0, 2, 1, 3]),
            k: mlxcel_core::expand_dims(&mlxcel_core::concatenate(&k, &ik, -1), 1),
            v: mlxcel_core::expand_dims(&v, 1),
        }
    }

    /// The indexer's `[B, L, Hi, Di]` queries and `[B, L, Hi]` scaled head
    /// weights, both float32.
    fn index_queries(&self, x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let s = array_shape(x);
        let iq = self.wq_b.forward(&self.q_input_norm.forward(x));
        let iq = reshape(&iq, &[s[0], s[1], self.index_heads, self.index_dim]);
        let scale = ((self.index_dim * self.index_heads) as f32).powf(-0.5);
        let w = astype(&self.weights_proj.forward(x), dtype::FLOAT32);
        (
            astype(&iq, dtype::FLOAT32),
            mlxcel_core::multiply_scalar(&w, scale),
        )
    }

    /// One layer over `x` (`[B, L, hidden]`), row `r` against `caches[r]`.
    pub(super) fn forward(&self, x: &MlxArray, caches: &mut [&mut KVCache]) -> UniquePtr<MlxArray> {
        let s = array_shape(x);
        let (b, l) = (s[0], s[1]);
        assert_eq!(b as usize, caches.len(), "NemoChonk: one KV cache per row");
        let p = self.project(x);
        // Only the rows past the sparse threshold read these; the graph is
        // lazy, so an unused one is never evaluated.
        let index = self.index_queries(x);
        let rows: Vec<_> = caches
            .iter_mut()
            .enumerate()
            .map(|(r, cache)| {
                let r = r as i32;
                let row = |a: &MlxArray| slice_axis(a, 0, r, r + 1);
                let (k, v) = cache.update_and_fetch(row(&p.k), row(&p.v));
                self.attend(&row(&p.q), &k, &v, &row(&index.0), &row(&index.1))
            })
            .collect();
        let out = if rows.len() == 1 {
            rows.into_iter().next().expect("one row")
        } else {
            mlxcel_core::concatenate_many(&rows.iter().map(|o| &**o).collect::<Vec<_>>(), 0)
        };
        let out = reshape(
            &transpose_axes(&out, &[0, 2, 1, 3]),
            &[b, l, self.heads * self.dv],
        );
        self.o_proj.forward(&out)
    }

    /// Attention of one row's `[1, H, L, Dk]` queries over its whole window.
    fn attend(
        &self,
        q: &MlxArray,
        kik: &MlxArray,
        v: &MlxArray,
        iq: &MlxArray,
        iw: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let l = array_shape(q)[2];
        let total = array_shape(kik)[2];
        let k = slice_axis(kik, 3, 0, self.dk);
        let scale = (self.dk as f32).powf(-0.5);
        if total <= self.topk {
            return if l == 1 {
                sdpa(q, &k, v, scale, None)
            } else {
                mlxcel_core::fast_scaled_dot_product_attention_causal(q, &k, v, scale)
            };
        }
        let ik = reshape(
            &slice_axis(kik, 3, self.dk, self.dk + self.index_dim),
            &[1, 1, total, self.index_dim],
        );
        let ik_t = transpose_axes(&astype(&ik, dtype::FLOAT32), &[0, 1, 3, 2]);
        let k = reshape(&k, &[total, self.dk]);
        let v = reshape(v, &[total, self.dv]);
        let offset = total - l;
        let tiles: Vec<_> = (0..l)
            .step_by(SPARSE_ROWS as usize)
            .map(|start| {
                let end = (start + SPARSE_ROWS).min(l);
                let pos = mlxcel_core::arange_i32(offset + start, offset + end, 1);
                let pos = reshape(&pos, &[end - start, 1]);
                let idx = self.select(
                    &slice_axis(iq, 1, start, end),
                    &ik_t,
                    &slice_axis(iw, 1, start, end),
                    &pos,
                );
                self.attend_selected(&slice_axis(q, 2, start, end), &k, &v, &idx, &pos, scale)
            })
            .collect();
        mlxcel_core::concatenate_many(&tiles.iter().map(|t| &**t).collect::<Vec<_>>(), 2)
    }

    /// The `[T, topk]` keys each of `T` queries at `[T, 1]` positions `pos`
    /// attends to. A query with fewer causal keys than `topk` also returns
    /// later ones, which [`Self::attend_selected`] masks.
    fn select(
        &self,
        iq: &MlxArray,
        ik_t: &MlxArray,
        iw: &MlxArray,
        pos: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let total = array_shape(ik_t)[3];
        let iq = transpose_axes(iq, &[0, 2, 1, 3]);
        let dots = mlxcel_core::relu(&mlxcel_core::matmul(&iq, ik_t));
        let iw = mlxcel_core::expand_dims(&transpose_axes(iw, &[0, 2, 1]), -1);
        let scores = mlxcel_core::sum_axis(&mlxcel_core::multiply(&dots, &iw), 1, false);
        let scores = reshape(&scores, &[-1, total]);
        let keys = reshape(&mlxcel_core::arange_i32(0, total, 1), &[1, total]);
        let blocked = mlxcel_core::full_f32(&[1], f32::NEG_INFINITY, dtype::FLOAT32);
        let scores =
            mlxcel_core::where_cond(&mlxcel_core::less_equal(&keys, pos), &scores, &blocked);
        let first = total - self.topk;
        let order = mlxcel_core::argpartition(&scores, first, -1);
        astype(&slice_axis(&order, 1, first, total), dtype::INT32)
    }

    /// `[1, H, T, Dv]` attention of `T` queries, each over its own keys.
    fn attend_selected(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        idx: &MlxArray,
        pos: &MlxArray,
        scale: f32,
    ) -> UniquePtr<MlxArray> {
        let t = array_shape(q)[2];
        let mask = reshape(&mlxcel_core::less_equal(idx, pos), &[t, 1, 1, self.topk]);
        let gather = |a: &MlxArray| mlxcel_core::expand_dims(&mlxcel_core::take(a, idx, 0), 1);
        // One batch row per query: [T, H, 1, Dk].
        let q = transpose_axes(q, &[2, 1, 0, 3]);
        let out = sdpa(&q, &gather(k), &gather(v), scale, Some(&mask));
        transpose_axes(&out, &[2, 1, 0, 3])
    }
}

fn sdpa(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    mask: Option<&MlxArray>,
) -> UniquePtr<MlxArray> {
    let mask = mask.map_or(std::ptr::null(), |m| m as *const MlxArray);
    // SAFETY: `mask` is null or points at an array that outlives the call.
    unsafe { mlxcel_core::fast_scaled_dot_product_attention(q, k, v, scale, mask) }
}
