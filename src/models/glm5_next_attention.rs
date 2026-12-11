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

// Portions of this file are derived from mlx-vlm
// (https://github.com/Blaizzy/mlx-vlm), Copyright 2025 Prince Canuma,
// licensed under the MIT License. See the top-level NOTICE.

//! GLM-5 Next sparse NoPE MLA and its pooled indexer (issue #2403).
//!
//! ```text
//! q_resid = q_a_layernorm(q_a_proj(x));  q = q_b_proj(q_resid)        [B, H, L, nope]
//! latent  = kv_a_layernorm(kv_a_proj_with_mqa(x))                      [B, L, R]
//! sel     = indexer(x, q_resid)  (full layer)  |  previous sel  (shared layer)
//! out     = softmax(embed_q(q) . latent[sel] * nope^-0.5) @ latent[sel]
//! y       = o_proj(unembed_out(out))
//! ```
//!
//! The indexer pools keys `index_kpool` at a time (a softmax-gated sum with a
//! learned position bias), scores every complete pool that ends at or before
//! the query, keeps the best `index_topk / index_kpool` pools in chronological
//! order and always appends the query's partial tail pool.
//!
//! When every complete pool fits in the budget, every pool is selected and
//! the tail covers the rest, so the selection is exactly the causal prefix.
//! That case is reported as [`TopkSelection::Dense`] and attended densely;
//! the pools are still accumulated so the switch to sparse selection, once
//! the context outgrows the budget, sees the same pools upstream does.

use mlxcel_core::dtype;
use mlxcel_core::layers::{LayerNorm, RMSNorm, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{Glm5NextTextConfig, cast_to, rms_norm, take_weight};
use crate::models::kimi_linear::MultiLinear;

/// Query rows per gathered sparse-attention block.
const SPARSE_QUERY_CHUNK: i32 = 64;
/// Query rows per dense-attention block (bounds the score matrix).
const DENSE_QUERY_CHUNK: i32 = 512;

/// The key set one sparse layer attends.
pub(crate) enum TopkSelection {
    /// The causal prefix (every selected pool plus the tail covers it).
    Dense,
    /// `[1, L, W]` int32 token indices, `-1` for an empty slot.
    Indices(UniquePtr<MlxArray>),
}

impl TopkSelection {
    fn duplicate(&self) -> Self {
        match self {
            Self::Dense => Self::Dense,
            Self::Indices(idx) => Self::Indices(mlxcel_core::copy(idx)),
        }
    }
}

/// One sparse layer's state: the latent history and, for a layer that runs
/// its own indexer, the pooling buffers.
pub(crate) struct SparseCache {
    /// `[1, S, R]` latent of every consumed token.
    pub(crate) latent: Option<UniquePtr<MlxArray>>,
    /// `[1, r, Dk]` keys of the trailing incomplete pool (`r < kpool`).
    pub(crate) pool_key: Option<UniquePtr<MlxArray>>,
    /// `[1, r, Dk]` gate logits of the trailing incomplete pool.
    pub(crate) pool_gate: Option<UniquePtr<MlxArray>>,
    /// `[1, P, Dk]` compressed pool keys.
    pub(crate) pooled: Option<UniquePtr<MlxArray>>,
    pub(crate) has_pool: bool,
    pub(crate) offset: i32,
}

impl SparseCache {
    #[cfg(test)]
    pub(crate) fn new(has_pool: bool) -> Self {
        Self {
            latent: None,
            pool_key: None,
            pool_gate: None,
            pooled: None,
            has_pool,
            offset: 0,
        }
    }
}

fn append(prev: Option<UniquePtr<MlxArray>>, new: &MlxArray, axis: i32) -> UniquePtr<MlxArray> {
    match prev {
        Some(prev) if mlxcel_core::array_shape(&prev)[axis as usize] > 0 => {
            mlxcel_core::concatenate(&prev, new, axis)
        }
        _ => mlxcel_core::copy(new),
    }
}

/// Additive mask from a boolean `valid` (`0` where valid, `-inf` elsewhere).
fn additive_mask(valid: &MlxArray, dtype: i32) -> UniquePtr<MlxArray> {
    let zero = mlxcel_core::full_f32(&[1], 0.0, dtype);
    let neg = mlxcel_core::full_f32(&[1], f32::NEG_INFINITY, dtype);
    mlxcel_core::where_cond(valid, &zero, &neg)
}

fn sdpa(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    mask: Option<&MlxArray>,
) -> UniquePtr<MlxArray> {
    let mask_ptr = mask.map_or(std::ptr::null(), |m| m as *const MlxArray);
    // SAFETY: `mask_ptr` is null or borrows `mask`, live for this call.
    unsafe { mlxcel_core::layers::attention_from_ptr(q, k, v, scale, mask_ptr, 0.0, 0) }
}

// Indexer.

/// Pooled top-k indexer (`Glm5NextIndexer` upstream).
pub(crate) struct Glm5NextIndexer {
    wq_b: UnifiedLinear,
    wk: UnifiedLinear,
    k_norm: LayerNorm,
    weights_proj: UnifiedLinear,
    /// `[kpool, Dk]` float32 learned pool position bias.
    compress_ape: UniquePtr<MlxArray>,
    /// `[Dk, hidden]` float32 pool gate projection.
    compress_gate: UniquePtr<MlxArray>,
    n_heads: i32,
    head_dim: i32,
    index_topk: i32,
    kpool: i32,
    always_select_tail: bool,
}

impl Glm5NextIndexer {
    fn from_weights(
        weights: &WeightMap,
        config: &Glm5NextTextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let (gs, bits) = config.group_size_and_bits();
        let head_dim = config.index_head_dim as i32;
        let kpool = config.index_kpool as i32;
        let ape_key = format!("{prefix}.index_kpool_compress_ape");
        let compress_ape = mlxcel_core::astype(&*take_weight(weights, &ape_key)?, dtype::FLOAT32);
        let ape_shape = mlxcel_core::array_shape(&compress_ape);
        if ape_shape != [kpool, head_dim] {
            return Err(format!(
                "{ape_key}: shape {ape_shape:?}, expected [index_kpool, index_head_dim] = \
                 [{kpool}, {head_dim}]"
            ));
        }
        let gate_key = format!("{prefix}.index_kpool_compress_gate");
        let compress_gate = mlxcel_core::astype(&*take_weight(weights, &gate_key)?, dtype::FLOAT32);
        let gate_shape = mlxcel_core::array_shape(&compress_gate);
        if gate_shape != [head_dim, config.hidden_size as i32] {
            return Err(format!(
                "{gate_key}: shape {gate_shape:?}, expected [index_head_dim, hidden_size] = \
                 [{head_dim}, {}]",
                config.hidden_size
            ));
        }
        let k_norm_weight = take_weight(weights, &format!("{prefix}.k_norm.weight"))?;
        let k_norm_bias = weights
            .get(&format!("{prefix}.k_norm.bias"))
            .map(|b| mlxcel_core::copy(b));
        Ok(Self {
            wq_b: UnifiedLinear::from_weights(weights, &format!("{prefix}.wq_b"), gs, bits)?,
            wk: UnifiedLinear::from_weights(weights, &format!("{prefix}.wk"), gs, bits)?,
            k_norm: LayerNorm::new(k_norm_weight, k_norm_bias, 1e-6),
            weights_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.weights_proj"),
                gs,
                bits,
            )?,
            compress_ape,
            compress_gate,
            n_heads: config.index_n_heads as i32,
            head_dim,
            index_topk: config.index_topk as i32,
            kpool,
            always_select_tail: config.index_kpool_always_select_tail,
        })
    }

    /// `(k [1, L, Dk], gate [1, L, Dk])`, the gate rounded to `k`'s dtype.
    fn project_keys(&self, x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let k = self.k_norm.forward(&self.wk.forward(x));
        let xf = mlxcel_core::astype(x, dtype::FLOAT32);
        let gate = mlxcel_core::matmul(&xf, &mlxcel_core::transpose(&self.compress_gate));
        let gate = mlxcel_core::astype(&gate, mlxcel_core::array_dtype(&k));
        (k, gate)
    }

    /// Compress `n` complete pools: `keys`, `gates` `[1, n * kpool, Dk]`.
    fn compress_pools(&self, keys: &MlxArray, gates: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(keys);
        let n = shape[1] / self.kpool;
        let keys = mlxcel_core::reshape(keys, &[shape[0], n, self.kpool, self.head_dim]);
        let gates = mlxcel_core::reshape(gates, &[shape[0], n, self.kpool, self.head_dim]);
        let logits = mlxcel_core::astype(&gates, dtype::FLOAT32);
        let logits = mlxcel_core::add(&logits, &self.compress_ape);
        let probs = mlxcel_core::softmax_precise(&logits, 2);
        let probs = mlxcel_core::astype(&probs, mlxcel_core::array_dtype(&keys));
        mlxcel_core::sum_axis(&mlxcel_core::multiply(&probs, &keys), 2, false)
    }

    /// Fold this step's keys into the pools. Returns the pool count.
    fn update_pools(&self, x: &MlxArray, cache: &mut SparseCache) -> i32 {
        let (k, gate) = self.project_keys(x);
        let all_k = append(cache.pool_key.take(), &k, 1);
        let all_g = append(cache.pool_gate.take(), &gate, 1);
        let total = mlxcel_core::array_shape(&all_k)[1];
        let ready = total / self.kpool * self.kpool;
        if ready > 0 {
            let ready_k = mlxcel_core::utils::slice_axis(&all_k, 1, 0, ready);
            let ready_g = mlxcel_core::utils::slice_axis(&all_g, 1, 0, ready);
            let pools = self.compress_pools(&ready_k, &ready_g);
            cache.pooled = Some(append(cache.pooled.take(), &pools, 1));
        }
        if ready < total {
            cache.pool_key = Some(mlxcel_core::utils::slice_axis(&all_k, 1, ready, total));
            cache.pool_gate = Some(mlxcel_core::utils::slice_axis(&all_g, 1, ready, total));
        } else {
            cache.pool_key = None;
            cache.pool_gate = None;
        }
        cache
            .pooled
            .as_ref()
            .map_or(0, |p| mlxcel_core::array_shape(p)[1])
    }

    /// Selection for `x` `[1, L, hidden]` at positions `offset..offset + L`.
    /// Advances the pool state; does not touch `cache.offset`.
    pub(crate) fn select(
        &self,
        x: &MlxArray,
        q_resid: &MlxArray,
        cache: &mut SparseCache,
        offset: i32,
    ) -> TopkSelection {
        let pool_count = self.update_pools(x, cache);
        let budget = self.index_topk / self.kpool;
        if pool_count <= budget && (self.kpool == 1 || self.always_select_tail) {
            return TopkSelection::Dense;
        }
        TopkSelection::Indices(self.sparse_indices(x, q_resid, cache, offset, pool_count))
    }

    fn sparse_indices(
        &self,
        x: &MlxArray,
        q_resid: &MlxArray,
        cache: &SparseCache,
        offset: i32,
        pool_count: i32,
    ) -> UniquePtr<MlxArray> {
        let l = mlxcel_core::array_shape(x)[1];
        let kpool = self.kpool;
        let select_k = (self.index_topk / kpool).min(pool_count);

        // candidates[l, p] = pool_end[p] <= query_position[l]
        let query_pos = mlxcel_core::arange_i32(offset, offset + l, 1);
        let query_pos = mlxcel_core::reshape(&query_pos, &[1, l, 1]);
        let pool_end = mlxcel_core::arange_i32(kpool - 1, pool_count * kpool, kpool);
        let pool_end = mlxcel_core::reshape(&pool_end, &[1, 1, pool_count]);
        let candidates = mlxcel_core::less_equal(&pool_end, &query_pos);
        let candidates = mlxcel_core::broadcast_to(&candidates, &[1, l, pool_count]);

        let (selected, selected_valid) = if select_k == pool_count {
            let all = mlxcel_core::arange_i32(0, pool_count, 1);
            let all = mlxcel_core::reshape(&all, &[1, 1, pool_count]);
            let all = mlxcel_core::broadcast_to(&all, &[1, l, pool_count]);
            (
                mlxcel_core::contiguous(&all, false),
                mlxcel_core::copy(&candidates),
            )
        } else {
            let pooled = cache.pooled.as_ref().expect("pool_count > 0 implies pools");
            let q = self.wq_b.forward(q_resid);
            let q = mlxcel_core::reshape(&q, &[1, l, self.n_heads, self.head_dim]);
            let weights = mlxcel_core::astype(&self.weights_proj.forward(x), dtype::FLOAT32);
            let weights = mlxcel_core::multiply_scalar(&weights, (self.n_heads as f32).powf(-0.5));
            // scores[l, p] = sum_h relu(q[l, h] . pool[p]) * w[l, h] * Dk^-0.5
            let qf = mlxcel_core::astype(&q, dtype::FLOAT32);
            let kf = mlxcel_core::astype(pooled, dtype::FLOAT32);
            let kf = mlxcel_core::expand_dims(&mlxcel_core::swap_axes(&kf, -1, -2), 1);
            let scores = mlxcel_core::relu(&mlxcel_core::matmul(&qf, &kf));
            let scale = mlxcel_core::multiply_scalar(&weights, (self.head_dim as f32).powf(-0.5));
            let scores = mlxcel_core::multiply(&scores, &mlxcel_core::expand_dims(&scale, -1));
            let scores = mlxcel_core::sum_axis(&scores, 2, false);
            let floor = mlxcel_core::full_f32(&[1], f32::MIN, dtype::FLOAT32);
            let scores = mlxcel_core::where_cond(&candidates, &scores, &floor);
            let part = mlxcel_core::argpartition(&mlxcel_core::negative(&scores), select_k - 1, -1);
            let selected = mlxcel_core::astype(
                &mlxcel_core::utils::slice_axis(&part, -1, 0, select_k),
                dtype::INT32,
            );
            let valid = mlxcel_core::take_along_axis(&candidates, &selected, -1);
            (selected, valid)
        };

        // Chronological pool order with invalid slots last.
        let sentinel = mlxcel_core::full_f32(&[1], pool_count as f32, dtype::INT32);
        let order_key = mlxcel_core::where_cond(&selected_valid, &selected, &sentinel);
        let order = mlxcel_core::argsort(&order_key, -1);
        let selected = mlxcel_core::take_along_axis(&selected, &order, -1);
        let selected_valid = mlxcel_core::take_along_axis(&selected_valid, &order, -1);

        // Expand pools to token indices.
        let base = mlxcel_core::multiply(
            &mlxcel_core::expand_dims(&selected, -1),
            &mlxcel_core::full_f32(&[1], kpool as f32, dtype::INT32),
        );
        let within = mlxcel_core::reshape(&mlxcel_core::arange_i32(0, kpool, 1), &[1, 1, 1, kpool]);
        let tokens = mlxcel_core::add(&base, &within);
        let tokens = mlxcel_core::reshape(&tokens, &[1, l, select_k * kpool]);
        let valid = mlxcel_core::repeat(&selected_valid, kpool, -1);
        let invalid = mlxcel_core::full_f32(&[1], -1.0, dtype::INT32);
        let mut topk = mlxcel_core::where_cond(&valid, &tokens, &invalid);
        let width = select_k * kpool;
        if width < self.index_topk {
            let pad = mlxcel_core::full_f32(&[1, l, self.index_topk - width], -1.0, dtype::INT32);
            topk = mlxcel_core::concatenate(&topk, &pad, -1);
        } else if width > self.index_topk {
            topk = mlxcel_core::utils::slice_axis(&topk, -1, 0, self.index_topk);
        }

        if self.always_select_tail && kpool > 1 {
            let tail_width = kpool - 1;
            let visible = mlxcel_core::arange_i32(offset + 1, offset + l + 1, 1);
            let visible = mlxcel_core::reshape(&visible, &[1, l, 1]);
            let kp = mlxcel_core::full_f32(&[1], kpool as f32, dtype::INT32);
            let tail_count = mlxcel_core::remainder(&visible, &kp);
            let tail_start = mlxcel_core::subtract(&visible, &tail_count);
            let steps = mlxcel_core::reshape(
                &mlxcel_core::arange_i32(0, tail_width, 1),
                &[1, 1, tail_width],
            );
            let tail = mlxcel_core::add(&tail_start, &steps);
            let tail_valid = mlxcel_core::less(&steps, &tail_count);
            let tail = mlxcel_core::where_cond(&tail_valid, &tail, &invalid);
            topk = mlxcel_core::concatenate(&topk, &tail, -1);
        }
        mlxcel_core::astype(&topk, dtype::INT32)
    }
}

// Sparse attention.

/// Sparse NoPE MLA layer (`Glm5NextAttention` upstream).
pub(crate) struct Glm5NextSparseAttention {
    q_a_proj: UnifiedLinear,
    q_a_layernorm: RMSNorm,
    q_b_proj: UnifiedLinear,
    kv_a_proj_with_mqa: UnifiedLinear,
    kv_a_layernorm: RMSNorm,
    embed_q: MultiLinear,
    unembed_out: MultiLinear,
    o_proj: UnifiedLinear,
    indexer: Option<Glm5NextIndexer>,
    num_heads: i32,
    head_dim: i32,
    v_head_dim: i32,
    scale: f32,
}

impl Glm5NextSparseAttention {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &Glm5NextTextConfig,
        prefix: &str,
        full_indexer: bool,
    ) -> Result<Self, String> {
        let (gs, bits) = config.group_size_and_bits();
        let linear = |name: &str| {
            UnifiedLinear::from_weights(weights, &format!("{prefix}.{name}"), gs, bits)
        };
        let indexer = if full_indexer {
            Some(Glm5NextIndexer::from_weights(
                weights,
                config,
                &format!("{prefix}.indexer"),
            )?)
        } else {
            None
        };
        let embed_q = MultiLinear::from_weights(weights, &format!("{prefix}.embed_q"), gs, bits)?;
        let unembed_out =
            MultiLinear::from_weights(weights, &format!("{prefix}.unembed_out"), gs, bits)?;
        let head_dim = config.qk_nope_head_dim as i32;
        Ok(Self {
            q_a_proj: linear("q_a_proj")?,
            q_a_layernorm: rms_norm(
                weights,
                &format!("{prefix}.q_a_layernorm"),
                config.rms_norm_eps,
            )?,
            q_b_proj: linear("q_b_proj")?,
            kv_a_proj_with_mqa: linear("kv_a_proj_with_mqa")?,
            kv_a_layernorm: rms_norm(
                weights,
                &format!("{prefix}.kv_a_layernorm"),
                config.rms_norm_eps,
            )?,
            embed_q,
            unembed_out,
            o_proj: linear("o_proj")?,
            indexer,
            num_heads: config.num_attention_heads as i32,
            head_dim,
            v_head_dim: config.v_head_dim as i32,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    /// `x` `[1, L, hidden]`. `topk` carries the previous sparse layer's
    /// selection in and this layer's out.
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        cache: &mut SparseCache,
        topk: &mut Option<TopkSelection>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let offset = cache.offset;

        let q_resid = self.q_a_layernorm.forward(&self.q_a_proj.forward(x));
        let q = self.q_b_proj.forward(&q_resid);
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let new_latent = self
            .kv_a_layernorm
            .forward(&self.kv_a_proj_with_mqa.forward(x));
        let latent = append(cache.latent.take(), &new_latent, 1);

        let selection = match &self.indexer {
            Some(indexer) => indexer.select(x, &q_resid, cache, offset),
            None => topk
                .as_ref()
                .map(TopkSelection::duplicate)
                .expect("shared sparse layer without a previous selection (refused at load)"),
        };

        let q_latent = self.embed_q.forward(&q, true); // [1, H, L, R]
        let out = match &selection {
            TopkSelection::Dense => self.attend_dense(&q_latent, &latent, offset),
            TopkSelection::Indices(idx) => self.attend_sparse(&q_latent, &latent, idx),
        };
        let out = self.unembed_out.forward(&out, true); // [1, H, L, v]
        let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]);
        let out = mlxcel_core::reshape(&out, &[b, l, self.num_heads * self.v_head_dim]);

        cache.latent = Some(latent);
        cache.offset = offset + l;
        *topk = Some(selection);
        self.o_proj.forward(&out)
    }

    /// Causal attention over the whole latent history.
    fn attend_dense(&self, q: &MlxArray, latent: &MlxArray, offset: i32) -> UniquePtr<MlxArray> {
        let l = mlxcel_core::array_shape(q)[2];
        let s = mlxcel_core::array_shape(latent)[1];
        let kv = mlxcel_core::expand_dims(latent, 1); // [1, 1, S, R]
        if l == 1 {
            return sdpa(q, &kv, &kv, self.scale, None);
        }
        let act = mlxcel_core::array_dtype(q);
        let keys = mlxcel_core::reshape(&mlxcel_core::arange_i32(0, s, 1), &[1, s]);
        let mut outputs = Vec::new();
        let mut start = 0;
        while start < l {
            let end = (start + DENSE_QUERY_CHUNK).min(l);
            let rows = mlxcel_core::arange_i32(offset + start, offset + end, 1);
            let rows = mlxcel_core::reshape(&rows, &[end - start, 1]);
            let mask = additive_mask(&mlxcel_core::less_equal(&keys, &rows), act);
            let q_chunk = mlxcel_core::utils::slice_axis(q, 2, start, end);
            outputs.push(sdpa(&q_chunk, &kv, &kv, self.scale, Some(&mask)));
            start = end;
        }
        if outputs.len() == 1 {
            return outputs.pop().expect("one chunk");
        }
        let refs: Vec<&MlxArray> = outputs.iter().map(|o| &**o).collect();
        mlxcel_core::concatenate_many(&refs, 2)
    }

    /// Attention over each query's own gathered key set. `idx` `[1, L, W]`.
    fn attend_sparse(
        &self,
        q: &MlxArray,
        latent: &MlxArray,
        idx: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let q_shape = mlxcel_core::array_shape(q);
        let (h, l, r) = (q_shape[1], q_shape[2], q_shape[3]);
        let s = mlxcel_core::array_shape(latent)[1];
        let w = mlxcel_core::array_shape(idx)[2];
        let act = mlxcel_core::array_dtype(q);
        let latent2d = mlxcel_core::reshape(latent, &[s, r]);
        let lo = mlxcel_core::full_f32(&[1], 0.0, dtype::INT32);
        let hi = mlxcel_core::full_f32(&[1], (s - 1) as f32, dtype::INT32);
        let zero = mlxcel_core::full_f32(&[1], 0.0, dtype::INT32);
        let bound = mlxcel_core::full_f32(&[1], s as f32, dtype::INT32);
        // [H, L, R] -> [L, H, R]
        let q_rows = mlxcel_core::transpose_axes(&mlxcel_core::squeeze_axis(q, 0), &[1, 0, 2]);
        let mut outputs = Vec::new();
        let mut start = 0;
        while start < l {
            let end = (start + SPARSE_QUERY_CHUNK).min(l);
            let c = end - start;
            let chunk = mlxcel_core::utils::slice_axis(idx, 1, start, end);
            let chunk = mlxcel_core::reshape(&chunk, &[c, w]);
            let valid = mlxcel_core::logical_and(
                &mlxcel_core::greater_equal(&chunk, &zero),
                &mlxcel_core::less(&chunk, &bound),
            );
            let safe = mlxcel_core::clip(&chunk, &lo, &hi);
            let gathered = mlxcel_core::take(&latent2d, &mlxcel_core::reshape(&safe, &[c * w]), 0);
            let kv = mlxcel_core::reshape(&gathered, &[c, 1, w, r]);
            let mask = additive_mask(&mlxcel_core::reshape(&valid, &[c, 1, 1, w]), act);
            let q_chunk = mlxcel_core::utils::slice_axis(&q_rows, 0, start, end);
            let q_chunk = mlxcel_core::expand_dims(&q_chunk, 2); // [c, H, 1, R]
            let out = sdpa(&q_chunk, &kv, &kv, self.scale, Some(&mask));
            outputs.push(mlxcel_core::reshape(&out, &[c, h, r]));
            start = end;
        }
        let out = if outputs.len() == 1 {
            outputs.pop().expect("one chunk")
        } else {
            let refs: Vec<&MlxArray> = outputs.iter().map(|o| &**o).collect();
            mlxcel_core::concatenate_many(&refs, 0)
        };
        // [L, H, R] -> [1, H, L, R]
        let out = mlxcel_core::transpose_axes(&out, &[1, 0, 2]);
        let out = mlxcel_core::expand_dims(&out, 0);
        cast_to(&out, act)
    }

    /// The indexer, for tests that pin its selection.
    #[cfg(test)]
    pub(crate) fn indexer(&self) -> Option<&Glm5NextIndexer> {
        self.indexer.as_ref()
    }
}
