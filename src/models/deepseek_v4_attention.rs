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

//! DeepSeek-V4 attention (`LocalAttention` / `CompressedAttention` /
//! `SparseCompressedAttention` and `v4_attention_factory` in the reference).
//!
//! The three reference classes share the whole projection pipeline and
//! differ only in what they concatenate onto the local sliding-window KV, so
//! this port models them as one struct with an [`AttnKind`], selected per
//! layer from `compress_ratios[layer_idx]` exactly as `v4_attention_factory`
//! does: `0` local, `128` compressed, `4` sparse-compressed.
//!
//! Shared pipeline facts that are easy to get silently wrong:
//!
//! * `num_key_value_heads == 1`: KV is a SINGLE shared head of width
//!   `head_dim` (512), broadcast across the 64 query heads by SDPA.
//! * Q is RMS-normed WITHOUT a weight after the head reshape
//!   (`mx.fast.rms_norm(q, None, eps)`).
//! * Per-head learned sinks (`attn_sink`, float32) join every softmax.
//! * The attention OUTPUT is un-rotated (`rope(out, offset, inverse=True)`)
//!   before the grouped `wo_a` (`MultiLinear`) / `wo_b` output projection.
//! * The local KV lives in a `RotatingKVCache` of `sliding_window` (128).
//! * Local layers rope at `rope_theta` with NO Yarn scaling; compressed and
//!   sparse layers rope at `compress_rope_theta` WITH the Yarn config.
//!
//! The sparse path's `_sparse_pooled_attention` computes a split softmax over
//! the local KV and the gathered top-k pooled KV sharing one log-normalizer
//! (plus the per-head sink), in float32.

use mlxcel_core::layers::{MultiLinear, RMSNorm, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::compress::{
    Compressor, PoolingCache, align_local_mask, extend_mask, pool_mask_additive,
    pool_visible_counts,
};
use super::indexer::{IndexRowRefs, IndexRows, Indexer, force_dense_pooled};
use super::rope::V4Rope;
use super::{ModelArgs, OVERLAP_COMPRESS_RATIO, V4LayerCache, get_weight_copy};

/// Queries scored against one run of local keys (#4628). Fewer rows leave
/// fewer masked keys in a run but launch more of them; on an M3 Ultra 64 rows
/// read a long prompt no faster.
pub(super) const BAND_ROWS: i32 = 128;

/// Longest chunk scored in one piece. Splitting saves little below this, and
/// the extra launches made such prompts 1 to 7% slower on an M3 Ultra.
pub(super) const MAX_UNSPLIT_ROWS: i32 = BAND_ROWS * 3 / 2;

/// Splits `length` queries that follow `history` retained keys into bands of
/// `rows`, as `(first query, end query, first key)`: the first key is the
/// oldest one the band's first query sees through a sliding `window`, and the
/// band's last key is its own last query, at `history + end - 1`. `window` and
/// `rows` are at least 1, which config validation ensures for the window.
///
/// Used by: DeepSeek-V4 (MIR included) and DeepSeek-V4.1 prefill attention.
pub(crate) fn window_bands(
    length: i32,
    history: i32,
    window: i32,
    rows: i32,
) -> impl Iterator<Item = (i32, i32, i32)> {
    (0..length).step_by(rows as usize).map(move |start| {
        let end = start.saturating_add(rows).min(length);
        (start, end, (history + start + 1 - window).max(0))
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttnKind {
    Local,
    Compressed,
    Sparse,
}

impl AttnKind {
    pub(crate) fn for_ratio(ratio: i32) -> Result<Self, String> {
        match ratio {
            0 => Ok(Self::Local),
            128 => Ok(Self::Compressed),
            OVERLAP_COMPRESS_RATIO => Ok(Self::Sparse),
            other => Err(format!(
                "Unsupported DeepSeek-V4 compress ratio {other} (supported: 0, 4, 128)"
            )),
        }
    }
}

/// What the rows of a read-only forward see of each other and of the pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadPass {
    /// As an ordinary forward: each row sees the rows before it.
    Causal,
    /// Every row sees the whole block.
    Block,
}

/// One layer's cache rows from a causal read-only forward, not yet written.
pub(crate) struct StagedLayer {
    /// `[B, 1, L, head_dim]`, RoPE applied.
    kv: UniquePtr<MlxArray>,
    /// The attention compressor's `(kv, gate)` projections.
    compressed: Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
    /// The indexer compressor's `(kv, gate)` projections.
    index: Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
}

pub(crate) struct V4Attention {
    pub(crate) kind: AttnKind,
    wq_a: UnifiedLinear,
    q_norm: RMSNorm,
    wq_b: UnifiedLinear,
    wkv: UnifiedLinear,
    kv_norm: RMSNorm,
    wo_a: MultiLinear,
    wo_b: UnifiedLinear,
    /// `[n_heads]` float32 learned sinks.
    attn_sink: UniquePtr<MlxArray>,
    rope: V4Rope,
    compressor: Option<Compressor>,
    pub(crate) indexer: Option<Indexer>,
    n_heads: i32,
    head_dim: i32,
    o_groups: i32,
    o_lora_rank: i32,
    rms_norm_eps: f32,
    scale: f32,
    /// The local rotating cache's sliding window.
    window: i32,
}

impl V4Attention {
    /// The local SDPA geometry the model's prefill mask choice asks MLX
    /// about: every query head over the one shared KV head, with sinks
    /// (#3098).
    pub(crate) fn prefill_attention(&self) -> mlxcel_core::utils::PrefillAttention {
        mlxcel_core::utils::PrefillAttention::new(self.n_heads as usize, 1, self.head_dim as usize)
            .with_sinks()
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let ratio = args.compress_ratios[layer_idx] as i32;
        let kind = AttnKind::for_ratio(ratio)?;
        let group_size = args.group_size();
        let bits = args.bits();
        let head_dim = args.head_dim as i32;
        let n_heads = args.num_attention_heads as i32;
        let index_head_dim = args.index_head_dim as i32;

        let rope = match kind {
            AttnKind::Local => V4Rope::new(
                args.qk_rope_head_dim as i32,
                args.rope_theta,
                None,
                1,
                &[(head_dim, false), (head_dim, true)],
            )?,
            AttnKind::Compressed => V4Rope::new(
                args.qk_rope_head_dim as i32,
                args.compress_rope_theta,
                args.rope_scaling.as_ref(),
                1,
                &[(head_dim, false), (head_dim, true)],
            )?,
            AttnKind::Sparse => V4Rope::new(
                args.qk_rope_head_dim as i32,
                args.compress_rope_theta,
                args.rope_scaling.as_ref(),
                1,
                &[(head_dim, false), (head_dim, true), (index_head_dim, false)],
            )?,
        };

        let compressor = match kind {
            AttnKind::Local => None,
            AttnKind::Compressed | AttnKind::Sparse => Some(Compressor::from_weights(
                weights,
                args,
                &format!("{prefix}.compressor"),
                ratio,
                head_dim,
            )?),
        };
        let indexer = match kind {
            AttnKind::Sparse => Some(Indexer::from_weights(
                weights,
                args,
                &format!("{prefix}.indexer"),
                ratio,
            )?),
            _ => None,
        };

        let attn_sink = get_weight_copy(weights, &format!("{prefix}.attn_sink"))?;
        let sink_shape = mlxcel_core::array_shape(&attn_sink);
        if sink_shape != [n_heads] {
            return Err(format!(
                "{prefix}.attn_sink: expected shape [{n_heads}], checkpoint ships {sink_shape:?}"
            ));
        }

        Ok(Self {
            kind,
            wq_a: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.wq_a"),
                group_size,
                bits,
            )?,
            q_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.q_norm.weight"))?,
                args.rms_norm_eps,
            ),
            wq_b: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.wq_b"),
                group_size,
                bits,
            )?,
            wkv: UnifiedLinear::from_weights(weights, &format!("{prefix}.wkv"), group_size, bits)?,
            kv_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.kv_norm.weight"))?,
                args.rms_norm_eps,
            ),
            // `[o_groups, o_lora_rank, heads_per_group * head_dim]`: forward
            // feeds it each group's heads concatenated (issue #4115).
            wo_a: MultiLinear::from_weights_checked(
                weights,
                &format!("{prefix}.wo_a"),
                group_size,
                bits,
                args.o_groups,
                args.o_lora_rank,
                (args.num_attention_heads / args.o_groups.max(1)).saturating_mul(args.head_dim),
            )?,
            wo_b: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.wo_b"),
                group_size,
                bits,
            )?,
            attn_sink,
            rope,
            compressor,
            indexer,
            n_heads,
            head_dim,
            o_groups: args.o_groups as i32,
            o_lora_rank: args.o_lora_rank as i32,
            rms_norm_eps: args.rms_norm_eps,
            scale: (head_dim as f32).powf(-0.5),
            window: args.validated_sliding_window()?,
        })
    }

    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut V4LayerCache,
    ) -> UniquePtr<MlxArray> {
        let l = mlxcel_core::array_shape(x)[1];
        // Monotonic token offset BEFORE this call's update, used for RoPE,
        // pooling window bases, and the pooled-visibility mask.
        let offset = cache.local.offset;

        let (q_residual, q, kv) = self.project_rows(x);
        let q = self.rope.apply(&q, offset, false);
        let kv = self.rope.apply(&kv, offset, false);
        // Single shared KV head: K and V are the same tensor. Store it as
        // both so the rotating window trims them in lockstep.
        let kv_values = mlxcel_core::copy(&kv);
        let (kv, _values) = cache.local.update_and_fetch(kv, kv_values);

        // A prefill the model left to MLX: only an all-local stack does that,
        // since the compressed and sparse layers extend the local mask
        // (#3098).
        let out = if self.kind == AttnKind::Local && l > 1 && mask.is_none() {
            let sinks = mlxcel_core::astype(&self.attn_sink, mlxcel_core::array_dtype(&q));
            mlxcel_core::causal_prefill_attention(
                &q,
                &kv,
                &kv,
                self.scale,
                self.window,
                Some(&sinks),
            )
        } else {
            let compressed = self.compressor.as_ref().map(|c| c.project(x));
            let index = self.indexer.as_ref().map(|ix| ix.project(x, &q_residual));
            self.attend_cached(
                &q,
                &kv,
                mask,
                compressed.as_ref().map(|(k, g)| (&**k, &**g)),
                index.as_ref().map(IndexRows::borrow),
                cache,
                offset,
            )
        };
        self.project_output(&self.rope.apply(&out, offset, true))
    }

    /// The projections of `x` before RoPE: the normalised low-rank query
    /// residual, the queries `[B, H, L, D]` and the shared KV rows
    /// `[B, 1, L, D]`.
    fn project_rows(
        &self,
        x: &MlxArray,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let q_residual = self.q_norm.forward(&self.wq_a.forward(x));
        let q = self.wq_b.forward(&q_residual);
        let q = mlxcel_core::reshape(&q, &[b, l, self.n_heads, self.head_dim]);
        let q = mlxcel_core::fast_rms_norm_no_weight(&q, self.rms_norm_eps);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let kv = self.kv_norm.forward(&self.wkv.forward(x));
        let kv = mlxcel_core::reshape(&kv, &[b, 1, l, self.head_dim]);
        (q_residual, q, kv)
    }

    /// The grouped output projection of an un-rotated attention output
    /// (`[B, H, L, D]`).
    fn project_output(&self, out: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(out);
        let (b, l) = (shape[0], shape[2]);
        let heads_per_group = self.n_heads / self.o_groups;
        let out = mlxcel_core::reshape(out, &[b, self.o_groups, heads_per_group, l, self.head_dim]);
        let out = mlxcel_core::transpose_axes(&out, &[0, 1, 3, 2, 4]);
        let out = mlxcel_core::reshape(
            &out,
            &[b, self.o_groups, l, heads_per_group * self.head_dim],
        );
        let out = self.wo_a.forward(&out);
        let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]);
        let out = mlxcel_core::reshape(&out, &[b, l, self.o_groups * self.o_lora_rank]);
        self.wo_b.forward(&out)
    }

    /// Append this call's compressor and indexer projections to the pooling
    /// caches, then attend `q` over the local window `kv` and the pooled rows
    /// each query may see. `offset` is the pre-update token offset.
    #[allow(clippy::too_many_arguments)]
    fn attend_cached(
        &self,
        q: &MlxArray,
        kv: &MlxArray,
        mask: Option<&MlxArray>,
        compressed: Option<(&MlxArray, &MlxArray)>,
        index: Option<IndexRowRefs<'_>>,
        cache: &mut V4LayerCache,
        offset: i32,
    ) -> UniquePtr<MlxArray> {
        let l = mlxcel_core::array_shape(q)[2];
        // Borrowed out of `cache.pool`, not copied out of it. The indexer
        // borrows `cache.idx_pool` below; both are direct field projections
        // through the same `&mut V4LayerCache`, which the borrow checker
        // treats as disjoint, so neither may move behind an accessor method.
        let pooled = self.compressor.as_ref().map(|compressor| {
            let (kv, gate) = compressed.expect("compressed projections");
            let pool = cache.pool.as_mut().expect("compressed layer pool cache");
            compressor.forward_projected(kv, gate, pool, offset)
        });
        // The selection runs even while it is not used (few pooled rows, or
        // `force_dense_pooled`): the indexer's own pooled rows must advance.
        let topk = self.indexer.as_ref().and_then(|indexer| {
            let idx_pool = cache.idx_pool.as_mut().expect("sparse layer indexer cache");
            indexer.forward_projected(
                index.expect("index projections"),
                &self.rope,
                idx_pool,
                offset,
            )
        });
        let pool_mask = pooled.zip(self.compressor.as_ref()).and_then(|(p, c)| {
            pool_mask_additive(l, offset, c.ratio, mlxcel_core::array_shape(p)[1])
        });
        self.attend(q, kv, mask, pooled, topk.as_deref(), pool_mask.as_deref())
    }

    /// Attention of `q` over the local rows and, where there are any, the
    /// pooled ones: densely while they are few, over the indexer's `topk`
    /// beyond `index_topk`. `mask` is the additive local mask and `pool_mask`
    /// the `[L, Np]` pooled one; both are `None` when every row is visible.
    ///
    /// The mask is the causal sliding one, which hides every local key further
    /// back than the window. A long chunk is therefore scored in bands of
    /// queries, each against the keys its own rows can see, rather than all of
    /// its queries against all of its keys. Without a mask nothing is split.
    pub(super) fn attend(
        &self,
        q: &MlxArray,
        kv: &MlxArray,
        mask: Option<&MlxArray>,
        pooled: Option<&MlxArray>,
        topk: Option<&MlxArray>,
        pool_mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mask = mask.map(|m| align_local_mask(m, mlxcel_core::array_shape(kv)[2]));
        let l = mlxcel_core::array_shape(q)[2];
        let Some(mask) = mask.as_deref().filter(|_| l > MAX_UNSPLIT_ROWS) else {
            return self.attend_rows(q, kv, mask.as_deref(), pooled, topk, pool_mask);
        };
        let slice = mlxcel_core::utils::slice_axis;
        let history = mlxcel_core::array_shape(kv)[2] - l;
        let bands: Vec<_> = window_bands(l, history, self.window, BAND_ROWS)
            .map(|(start, end, first)| {
                let last = history + end;
                self.attend_rows(
                    &slice(q, 2, start, end),
                    &slice(kv, 2, first, last),
                    Some(&slice(&slice(mask, 0, start, end), 1, first, last)),
                    pooled,
                    topk.map(|t| slice(t, 1, start, end)).as_deref(),
                    pool_mask.map(|m| slice(m, 0, start, end)).as_deref(),
                )
            })
            .collect();
        let bands: Vec<&MlxArray> = bands.iter().map(|band| &**band).collect();
        mlxcel_core::concatenate_many(&bands, 2)
    }

    /// [`Self::attend`] for queries that share one run of local keys. `mask`,
    /// `topk` and `pool_mask` cover exactly the rows of `q`, and `mask` the
    /// keys of `kv`.
    pub(super) fn attend_rows(
        &self,
        q: &MlxArray,
        kv: &MlxArray,
        mask: Option<&MlxArray>,
        pooled: Option<&MlxArray>,
        topk: Option<&MlxArray>,
        pool_mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let sinks = mlxcel_core::astype(&self.attn_sink, mlxcel_core::array_dtype(q));
        let np = pooled.map_or(0, |p| mlxcel_core::array_shape(p)[1]);
        let Some(pooled) = pooled.filter(|_| np > 0) else {
            return self.dense_sdpa(q, kv, mask, &sinks);
        };
        let sparse = self
            .indexer
            .as_ref()
            .is_some_and(|indexer| np > indexer.index_topk && !force_dense_pooled());
        if !sparse {
            // Few enough pooled rows (or a ratio-128 layer): dense concat of
            // local + pooled. `force_dense_pooled` extends this past
            // `index_topk` for A/B against the sparse path.
            let kv_full = mlxcel_core::concatenate(kv, &mlxcel_core::expand_dims(pooled, 1), 2);
            let full_mask = mask.map(|m| extend_mask(m, pool_mask, np));
            return self.dense_sdpa(q, &kv_full, full_mask.as_deref(), &sinks);
        }
        let topk = topk.expect(
            "indexer returns selections whenever pooled rows exist \
             (same ratio over the same token stream)",
        );
        // Gather each query's pooled-visibility values at its selected
        // indices: `[L, Np]` additive -> `[B, 1, L, k]`.
        let sparse_mask = pool_mask.map(|pm| {
            let pm3 = mlxcel_core::expand_dims(pm, 0);
            let gathered = mlxcel_core::take_along_axis(&pm3, topk, 2);
            mlxcel_core::expand_dims(&gathered, 1)
        });
        sparse_pooled_attention(
            q,
            kv,
            pooled,
            topk,
            mask,
            sparse_mask.as_deref(),
            self.scale,
            &sinks,
        )
    }

    pub(crate) fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut V4LayerCache],
    ) -> UniquePtr<MlxArray> {
        let (residual, q, kv) = self.project_rows(x);
        let compressed = self.compressor.as_ref().map(|c| c.project(x));
        let index = self
            .indexer
            .as_ref()
            .map(|index| index.project(x, &residual));
        let outputs: Vec<_> = caches
            .iter_mut()
            .enumerate()
            .map(|(i, cache)| {
                let row =
                    |x: &MlxArray| mlxcel_core::utils::slice_axis(x, 0, i as i32, i as i32 + 1);
                let compressed = compressed.as_ref().map(|(k, g)| (row(k), row(g)));
                let index = index.as_ref().map(|rows| rows.map(row));
                let offset = cache.local.offset;
                let q = self.rope.apply(&row(&q), offset, false);
                let kv = self.rope.apply(&row(&kv), offset, false);
                let kv_values = mlxcel_core::copy(&kv);
                let (kv, _values) = cache.local.update_and_fetch(kv, kv_values);
                let out = self.attend_cached(
                    &q,
                    &kv,
                    None,
                    compressed.as_ref().map(|(k, g)| (&**k, &**g)),
                    index.as_ref().map(IndexRows::borrow),
                    cache,
                    offset,
                );
                self.rope.apply(&out, offset, true)
            })
            .collect();
        let output_refs: Vec<_> = outputs.iter().map(|output| &**output).collect();
        self.project_output(&mlxcel_core::concatenate_many(&output_refs, 0))
    }

    /// Attend the rows `x` as they would continue `cache`, without writing to
    /// it, and return them staged so [`Self::commit`] can append a prefix.
    ///
    /// * [`ReadPass::Causal`] is the ordinary forward: each row sees the
    ///   `window - 1` rows before it and every pooled row its own position
    ///   closes, those completed inside `x` included. `mask` is the ordinary
    ///   sliding prefill mask (`None` for one row).
    /// * [`ReadPass::Block`] lets every row see every other row of `x`, the
    ///   last `window - L` committed rows, and the pooled rows closed before
    ///   `x` starts. Nothing is masked, so there is no mask to pass.
    pub(crate) fn forward_read_only(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &V4LayerCache,
        pass: ReadPass,
    ) -> (UniquePtr<MlxArray>, StagedLayer) {
        let l = mlxcel_core::array_shape(x)[1];
        let offset = cache.local.offset;
        let (q_residual, q, kv) = self.project_rows(x);
        let q = self.rope.apply(&q, offset, false);
        let kv = self.rope.apply(&kv, offset, false);
        let keep = match pass {
            ReadPass::Causal => self.window - 1,
            ReadPass::Block => self.window - l,
        };
        let local = match cache.local.peek_window(keep) {
            Some((prior, _)) => mlxcel_core::concatenate(&prior, &kv, 2),
            None => mlxcel_core::copy(&kv),
        };

        let compressed = self.compressor.as_ref().map(|c| c.project(x));
        let index = self
            .indexer
            .as_ref()
            .map(|indexer| indexer.project(x, &q_residual));
        let visible =
            |compressor: &Compressor, kv: &MlxArray, gate: &MlxArray, pool: &PoolingCache| {
                match pass {
                    ReadPass::Causal => compressor.preview_projected(kv, gate, pool, offset),
                    ReadPass::Block => pool.pooled().map(mlxcel_core::copy),
                }
            };
        let pooled = self.compressor.as_ref().and_then(|compressor| {
            let (kv, gate) = compressed.as_ref().expect("compressed projections");
            let pool = cache.pool.as_ref().expect("compressed layer pool cache");
            visible(compressor, kv, gate, pool)
        });
        let topk = self.indexer.as_ref().and_then(|indexer| {
            let rows = index.as_ref().expect("index projections");
            let pool = cache.idx_pool.as_ref().expect("sparse layer indexer cache");
            let pooled = visible(&indexer.compressor, &rows.kv, &rows.gate, pool)?;
            let counts = (pass == ReadPass::Causal && l > 1).then(|| {
                let np = mlxcel_core::array_shape(&pooled)[1];
                pool_visible_counts(l, offset, indexer.compressor.ratio, np)
            });
            indexer.select(rows.borrow(), &pooled, &self.rope, offset, counts)
        });
        let pool_mask = match (pass, &pooled, &self.compressor) {
            (ReadPass::Causal, Some(pooled), Some(compressor)) => pool_mask_additive(
                l,
                offset,
                compressor.ratio,
                mlxcel_core::array_shape(pooled)[1],
            ),
            _ => None,
        };
        let out = self.attend(
            &q,
            &local,
            mask,
            pooled.as_deref(),
            topk.as_deref(),
            pool_mask.as_deref(),
        );
        let out = self.project_output(&self.rope.apply(&out, offset, true));
        let staged = StagedLayer {
            kv,
            compressed,
            index: index.map(|rows| (rows.kv, rows.gate)),
        };
        (out, staged)
    }

    /// Append the first `n` rows a causal [`Self::forward_read_only`] staged,
    /// through the same writes an ordinary forward makes.
    pub(crate) fn commit(&self, staged: &StagedLayer, n: i32, cache: &mut V4LayerCache) {
        let offset = cache.local.offset;
        let head = |rows: &MlxArray| mlxcel_core::utils::slice_axis(rows, 1, 0, n);
        if let (Some(compressor), Some((kv, gate)), Some(pool)) =
            (&self.compressor, &staged.compressed, cache.pool.as_mut())
        {
            compressor.forward_projected(&head(kv), &head(gate), pool, offset);
        }
        if let (Some(indexer), Some((kv, gate)), Some(pool)) =
            (&self.indexer, &staged.index, cache.idx_pool.as_mut())
        {
            indexer
                .compressor
                .forward_projected(&head(kv), &head(gate), pool, offset);
        }
        let kv = mlxcel_core::utils::slice_axis(&staged.kv, 2, 0, n);
        let kv_values = mlxcel_core::copy(&kv);
        let _ = cache.local.update_and_fetch(kv, kv_values);
    }

    fn dense_sdpa(
        &self,
        q: &MlxArray,
        kv: &MlxArray,
        mask: Option<&MlxArray>,
        sinks: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let mask_ptr = mask
            .map(|m| m as *const MlxArray)
            .unwrap_or(std::ptr::null());
        let sinks_ptr = sinks as *const MlxArray;
        unsafe {
            mlxcel_core::fast_scaled_dot_product_attention_with_sinks(
                q, kv, kv, self.scale, mask_ptr, sinks_ptr,
            )
        }
    }
}

/// `_sparse_pooled_attention`: split softmax over the local KV and the
/// gathered top-k pooled KV sharing one log-normalizer plus the per-head
/// sink. Scores are computed in float32; `sinks` arrives in the activation
/// dtype exactly as the reference passes it (the `logaddexp` against the f32
/// normalizer promotes it), and the output is cast back to `q`'s dtype.
///
/// Used by: DeepSeek-V4 (MIR included) and DeepSeek-V4.1.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sparse_pooled_attention(
    q: &MlxArray,
    local_kv: &MlxArray,
    pooled: &MlxArray,
    topk: &MlxArray,
    local_mask: Option<&MlxArray>,
    pooled_mask: Option<&MlxArray>,
    scale: f32,
    sinks: &MlxArray,
) -> UniquePtr<MlxArray> {
    let q_shape = mlxcel_core::array_shape(q);
    let (b, h, l, d) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let k = *mlxcel_core::array_shape(topk).last().expect("topk rank");
    let q_dtype = mlxcel_core::array_dtype(q);

    // Gather each query's selected pooled rows: [B, Np, D] -> [B, L, k, D].
    let idx = mlxcel_core::reshape(topk, &[b, l * k]);
    let idx = mlxcel_core::expand_dims(&idx, -1);
    let idx = mlxcel_core::broadcast_to(&idx, &[b, l * k, d]);
    let gathered = mlxcel_core::take_along_axis(pooled, &idx, 1);
    let gathered = mlxcel_core::reshape(&gathered, &[b, l, k, d]);
    let gathered = mlxcel_core::astype(&gathered, mlxcel_core::dtype::FLOAT32);

    let q_f = mlxcel_core::astype(q, mlxcel_core::dtype::FLOAT32);
    let q_f = mlxcel_core::multiply_scalar(&q_f, scale);
    let local_f = mlxcel_core::astype(local_kv, mlxcel_core::dtype::FLOAT32);

    // Local scores and normalizer.
    let local_t = mlxcel_core::transpose_axes(&local_f, &[0, 1, 3, 2]);
    let mut local_scores = mlxcel_core::matmul(&q_f, &local_t); // [B, H, L, S]
    if let Some(m) = local_mask {
        local_scores = mlxcel_core::add(&local_scores, m);
    }
    let mut normalizer = mlxcel_core::logsumexp_axis(&local_scores, -1, true);

    // Pooled scores share the normalizer.
    let q_bl = mlxcel_core::transpose_axes(&q_f, &[0, 2, 1, 3]); // [B, L, H, D]
    let gathered_t = mlxcel_core::transpose_axes(&gathered, &[0, 1, 3, 2]);
    let pooled_scores = mlxcel_core::matmul(&q_bl, &gathered_t); // [B, L, H, k]
    let mut pooled_scores = mlxcel_core::transpose_axes(&pooled_scores, &[0, 2, 1, 3]);
    if let Some(m) = pooled_mask {
        pooled_scores = mlxcel_core::add(&pooled_scores, m);
    }
    let pooled_norm = mlxcel_core::logsumexp_axis(&pooled_scores, -1, true);
    normalizer = mlxcel_core::logaddexp(&normalizer, &pooled_norm);

    // Per-head sink joins the shared normalizer.
    let sinks = mlxcel_core::reshape(sinks, &[1, h, 1, 1]);
    normalizer = mlxcel_core::logaddexp(&normalizer, &sinks);

    let local_weights = mlxcel_core::exp(&mlxcel_core::subtract(&local_scores, &normalizer));
    let pooled_weights = mlxcel_core::exp(&mlxcel_core::subtract(&pooled_scores, &normalizer));

    let out = mlxcel_core::matmul(&local_weights, &local_f); // [B, H, L, D]
    let pw_bl = mlxcel_core::transpose_axes(&pooled_weights, &[0, 2, 1, 3]); // [B, L, H, k]
    let pooled_out = mlxcel_core::matmul(&pw_bl, &gathered); // [B, L, H, D]
    let pooled_out = mlxcel_core::transpose_axes(&pooled_out, &[0, 2, 1, 3]);
    let out = mlxcel_core::add(&out, &pooled_out);
    mlxcel_core::astype(&out, q_dtype)
}
