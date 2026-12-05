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

//! DeepSeek-V4.1 sparse indexer and cross-layer sharing.
//!
//! V4.1 decouples compression from indexing. Every layer whose
//! `compress_ratios[layer]` is non-zero reads the compressed KV of the latest
//! **KV source** at or before it (`kv_source_layer_ids`), and every index
//! layer scores that shared compressed KV:
//!
//! ```text
//! score = sum_h relu(q_h . k) * index_head_dim**-0.5 * weights_proj(x)_h
//! ```
//!
//! with `weights_proj(x) * index_n_heads**-0.5` folded into the head weights,
//! limited to the groups visible to each query (`(start_pos + 1 + t) / ratio`).
//! `q` is the layer's own query projection of the attention q residual, the
//! trailing rope lanes rotated at the token position and FP4 fake-quantized
//! (block 32). Only a layer that is BOTH a KV source and an index source owns
//! the index key projection `k_proj` / `k_norm`; later index layers read the
//! latest such key stream (`_shared_reads` in the reference).
//!
//! The **candidate source** (`candidate_source_layer_id`, 20 on the published
//! config) selects `candidate_topk_blocks` blocks of `candidate_block_size`
//! compressed entries, always keeping the newest (partly full) block. Later
//! index layers restrict their scores to those blocks before taking the top
//! `index_topk`. Selection and the block mask are pure helpers so both are
//! unit-testable without weights.

use mlxcel_core::layers::{RMSNorm, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::fakequant::fake_quant_fp4_ue8m0;
use super::get_weight_copy;
use super::rope::V41Rope;
use super::{ModelArgs, masked_fill_inf};

fn scalar_i32(value: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(&[value], &[1])
}

/// The shared state one layer reads, as {key: the layer that writes it}.
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SharedReads {
    /// Latest KV source's compressed KV.
    pub(crate) compress_kv: Option<usize>,
    /// Latest KV-and-index source's index keys.
    pub(crate) index_k: Option<usize>,
    /// The candidate source whose block mask this layer reads.
    pub(crate) candidates: Option<usize>,
    /// Latest index source's top-k selection.
    pub(crate) topk_idx: Option<usize>,
}

/// `_shared_reads` from the reference: the shared state a layer reads, and the
/// layer that writes it. A layer with ratio 0 reads nothing.
#[cfg(test)]
pub(crate) fn shared_reads(args: &ModelArgs, layer: usize) -> SharedReads {
    let ratios = &args.compress_ratios;
    if layer >= ratios.len() || ratios[layer] == 0 {
        return SharedReads::default();
    }
    let is_kv = |j: usize| args.kv_source_layer_ids.contains(&j) && ratios[j] != 0;
    let is_index = |j: usize| args.index_source_layer_ids.contains(&j);
    let last = |matches: &dyn Fn(usize) -> bool| -> Option<usize> {
        (0..=layer).rev().find(|&j| matches(j))
    };

    let mut reads = SharedReads {
        compress_kv: last(&is_kv),
        ..SharedReads::default()
    };
    if args.index_source_layer_ids.contains(&layer) {
        reads.index_k = last(&|j| is_kv(j) && is_index(j));
        let source = args.candidate_source_layer_id;
        if source >= 0 && (source as usize) < layer && args.candidate_topk_blocks > 0 {
            reads.candidates = Some(source as usize);
        }
    } else {
        reads.topk_idx = last(&is_index);
    }
    reads
}

/// Pick the candidate blocks of `scores` (`[B, L, N]`), keeping the newest
/// (partly full) block unconditionally.
///
/// `lens` is `[L]`, the number of visible compressed entries of each query.
/// Returns a boolean `[B, L, N]` mask. Pure so the block rule is testable.
pub(crate) fn select_candidate_blocks(
    scores: &MlxArray,
    lens: &MlxArray,
    block_size: i32,
    topk_blocks: i32,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(scores);
    let (b, l, n) = (shape[0], shape[1], shape[2]);
    let pad = (-n).rem_euclid(block_size);
    let padded = if pad > 0 {
        mlxcel_core::pad(scores, &[0, 0, 0, 0, 0, pad], f32::NEG_INFINITY)
    } else {
        mlxcel_core::copy(scores)
    };
    let padded_n = n + pad;
    let num_blocks = padded_n / block_size;
    let blocks = mlxcel_core::reshape(&padded, &[b, l, num_blocks, block_size]);
    let mut block_scores = mlxcel_core::max_axis(&blocks, -1, false);

    // The newest block is partly full, so an older full block can outscore it;
    // forcing +inf keeps it selected regardless.
    let last = mlxcel_core::floor_divide(
        &mlxcel_core::subtract(lens, &scalar_i32(1)),
        &scalar_i32(block_size),
    );
    let has_any = mlxcel_core::greater(lens, &scalar_i32(0));
    let neg_one = scalar_i32(-1);
    let last = mlxcel_core::where_cond(&has_any, &last, &neg_one);
    let last = mlxcel_core::reshape(&last, &[l, 1]);
    let cols = mlxcel_core::reshape(&mlxcel_core::arange_i32(0, num_blocks, 1), &[1, num_blocks]);
    let newest = mlxcel_core::equal(
        &mlxcel_core::broadcast_to(&cols, &[l, num_blocks]),
        &mlxcel_core::broadcast_to(&last, &[l, num_blocks]),
    );
    let newest = mlxcel_core::expand_dims(&newest, 0);
    let newest = mlxcel_core::broadcast_to(&newest, &[b, l, num_blocks]);
    let inf = mlxcel_core::full_f32(&[1], f32::INFINITY, mlxcel_core::array_dtype(&block_scores));
    block_scores = mlxcel_core::where_cond(&newest, &inf, &block_scores);

    let k_blocks = topk_blocks.min(num_blocks).max(1);
    let order = mlxcel_core::argpartition(&mlxcel_core::negative(&block_scores), k_blocks - 1, -1);
    let chosen = mlxcel_core::utils::slice_axis(&order, -1, 0, k_blocks);
    let gathered = mlxcel_core::take_along_axis(&block_scores, &chosen, -1);
    let neg_inf = mlxcel_core::full_f32(
        &[1],
        f32::NEG_INFINITY,
        mlxcel_core::array_dtype(&block_scores),
    );
    let reachable = mlxcel_core::greater(&gathered, &neg_inf);
    let zero = mlxcel_core::zeros(&[b, l, num_blocks], mlxcel_core::dtype::BOOL);
    let candidates = mlxcel_core::put_along_axis(&zero, &chosen, &reachable, -1);
    let candidates = mlxcel_core::repeat(&candidates, block_size, -1);
    mlxcel_core::utils::slice_axis(&candidates, -1, 0, n)
}

pub(crate) struct Indexer {
    pub(crate) ratio: i32,
    pub(crate) is_candidate_source: bool,
    pub(crate) candidate_topk_blocks: i32,
    pub(crate) candidate_block_size: i32,
    num_heads: i32,
    head_dim: i32,
    pub(crate) index_topk: i32,
    q_b_proj: UnifiedLinear,
    weights_proj: UnifiedLinear,
    k_proj: Option<UnifiedLinear>,
    k_norm: Option<RMSNorm>,
}

impl Indexer {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        layer_idx: usize,
        ratio: i32,
    ) -> Result<Self, String> {
        let owns_key = args.kv_source_layer_ids.contains(&layer_idx);
        let (k_proj, k_norm) = if owns_key {
            (
                Some(UnifiedLinear::from_weights(
                    weights,
                    &format!("{prefix}.k_proj"),
                    args.group_size(),
                    args.bits(),
                )?),
                Some(RMSNorm::new(
                    get_weight_copy(weights, &format!("{prefix}.k_norm.weight"))?,
                    args.rms_norm_eps,
                )),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            ratio,
            is_candidate_source: layer_idx as i64 == args.candidate_source_layer_id,
            candidate_topk_blocks: args.candidate_topk_blocks,
            candidate_block_size: args.candidate_block_size,
            num_heads: args.index_n_heads as i32,
            head_dim: args.index_head_dim as i32,
            index_topk: args.index_topk,
            q_b_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_b_proj"),
                args.group_size(),
                args.bits(),
            )?,
            weights_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.weights_proj"),
                args.group_size(),
                args.bits(),
            )?,
            k_proj,
            k_norm,
        })
    }

    /// Index key projection for a KV-and-index source layer.
    pub(crate) fn project_key(&self, latent: &MlxArray) -> Result<UniquePtr<MlxArray>, String> {
        let k_proj = self
            .k_proj
            .as_ref()
            .ok_or("indexer on a non-KV-source layer has no key projection")?;
        let k_norm = self.k_norm.as_ref().expect("k_proj and k_norm are paired");
        Ok(k_norm.forward(&k_proj.forward(latent)))
    }

    /// Score the shared index keys and select each query's top compressed
    /// entries. Returns `(topk [B, L, k] i32 with -1 for none, candidates)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        q_residual: &MlxArray,
        index_k: Option<&MlxArray>,
        candidates: Option<&MlxArray>,
        rope: &V41Rope,
        start_pos: i32,
    ) -> (UniquePtr<MlxArray>, Option<UniquePtr<MlxArray>>) {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let keys = match index_k {
            Some(k) if mlxcel_core::array_shape(k)[1] > 0 => k,
            _ => {
                return (
                    mlxcel_core::zeros(&[b, l, 0], mlxcel_core::dtype::INT32),
                    candidates.map(mlxcel_core::copy),
                );
            }
        };
        let n = mlxcel_core::array_shape(keys)[1];

        let q = self.q_b_proj.forward(q_residual);
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let q = rope.apply(&q, start_pos, 1.0, false);
        let q = fake_quant_fp4_ue8m0(&q, 32).expect("index head width is a multiple of 32");

        let keys = mlxcel_core::astype(keys, mlxcel_core::dtype::FLOAT32);
        let keys_t = mlxcel_core::transpose_axes(&keys, &[0, 2, 1]);
        let keys_t = mlxcel_core::expand_dims(&keys_t, 1);
        let keys_t = mlxcel_core::broadcast_to(&keys_t, &[b, l, self.head_dim, n]);
        let q_f = mlxcel_core::astype(&q, mlxcel_core::dtype::FLOAT32);
        let mut scores = mlxcel_core::matmul(&q_f, &keys_t);
        let relu = mlxcel_core::maximum(
            &scores,
            &mlxcel_core::full_f32(&[1], 0.0, mlxcel_core::dtype::FLOAT32),
        );
        scores = mlxcel_core::multiply_scalar(&relu, (self.head_dim as f32).powf(-0.5));

        let weights = self.weights_proj.forward(x);
        let weights = mlxcel_core::astype(
            &mlxcel_core::multiply_scalar(&weights, (self.num_heads as f32).powf(-0.5)),
            mlxcel_core::dtype::FLOAT32,
        );
        let weights = mlxcel_core::expand_dims(&weights, -1);
        scores = mlxcel_core::sum_axis(&mlxcel_core::multiply(&scores, &weights), 2, false);

        // A query sees the groups that end at or before it.
        let lens = mlxcel_core::arange_i32(start_pos + 1, start_pos + 1 + l, 1);
        let lens = mlxcel_core::floor_divide(&lens, &scalar_i32(self.ratio));
        let cols = mlxcel_core::reshape(&mlxcel_core::arange_i32(0, n, 1), &[1, n]);
        let lens2 = mlxcel_core::reshape(&lens, &[l, 1]);
        let visible = mlxcel_core::less(
            &mlxcel_core::broadcast_to(&cols, &[l, n]),
            &mlxcel_core::broadcast_to(&lens2, &[l, n]),
        );
        let visible = mlxcel_core::expand_dims(&visible, 0);
        let visible = mlxcel_core::broadcast_to(&visible, &[b, l, n]);
        scores = masked_fill_inf(&scores, &visible);

        let mut out_candidates = None;
        if self.is_candidate_source && self.candidate_topk_blocks > 0 {
            out_candidates = Some(select_candidate_blocks(
                &scores,
                &lens,
                self.candidate_block_size,
                self.candidate_topk_blocks,
            ));
        } else if let Some(mask) = candidates {
            scores = masked_fill_inf(&scores, mask);
        }

        if self.index_topk < 0 {
            // `index_topk == -1` means the sparse selection is disabled: the
            // layer attends its window only.
            let topk = mlxcel_core::zeros(&[b, l, 0], mlxcel_core::dtype::INT32);
            return (topk, out_candidates);
        }
        let k = self.index_topk.min(n).max(1);
        // The sparse dot product accumulates the selected rows in position
        // order. Preserve that order even while all cached rows fit in top-k.
        let chosen = if k == n {
            mlxcel_core::broadcast_to(&cols, &[b, l, n])
        } else {
            let order = mlxcel_core::argsort(&mlxcel_core::negative(&scores), -1);
            let top = mlxcel_core::utils::slice_axis(&order, -1, 0, k);
            mlxcel_core::sort(&top, -1)
        };
        let neg_one = scalar_i32(-1);
        let lens3 = mlxcel_core::reshape(&lens, &[1, l, 1]);
        let lens3 = mlxcel_core::broadcast_to(&lens3, &[b, l, k]);
        let chosen =
            mlxcel_core::where_cond(&mlxcel_core::less(&chosen, &lens3), &chosen, &neg_one);
        (chosen, out_candidates)
    }
}

#[cfg(test)]
#[path = "deepseek_v41_indexer_tests.rs"]
mod deepseek_v41_indexer_tests;
