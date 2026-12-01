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

//! Device-side DASH routing, completed-block summaries and sparse attention.
use super::unlimited_ocr_dash::DashParams;
use mlxcel_core::{self as mx, MlxArray, UniquePtr, dtype, layers::KVCache, utils::slice_axis};

type Array = UniquePtr<MlxArray>;

pub(crate) struct DashRouter {
    pub q_proj: Array,
    pub k_proj: Array,
    pub q_norm: Array,
    pub k_norm: Array,
    pub head_cls: Array,
}

impl DashRouter {
    /// Project and normalize. Caller applies the context RoPE to both `[1, 1, L, D]` arrays.
    pub fn project(&self, x: &MlxArray, eps: f32) -> (Array, Array) {
        let hs = finite_or_zero(x);
        let project = |w: &MlxArray, norm: &MlxArray| {
            let projected = mx::matmul(&hs, &mx::transpose(w));
            let x32 = finite_or_zero(&mx::astype(&projected, dtype::FLOAT32));
            let variance = mx::mean_axis(&mx::multiply(&x32, &x32), -1, true);
            let unit = clamp(&mx::multiply(
                &x32,
                &mx::rsqrt(&mx::add(&variance, &float(eps))),
            ));
            let scale = mx::add(&float(1.), &mx::astype(norm, dtype::FLOAT32));
            let output = mx::astype(
                &clamp(&mx::multiply(&unit, &scale)),
                mx::array_dtype(&projected),
            );
            mx::expand_dims(&output, 1)
        };
        (
            project(&self.q_proj, &self.q_norm),
            project(&self.k_proj, &self.k_norm),
        )
    }
}

#[derive(Default)]
pub(crate) struct DashLayerCache {
    kv: KVCache,
    pending_index_keys: Option<Array>,
    summaries: Option<Array>,
}

impl DashLayerCache {
    /// q/k/v: `[1,H,L,D]`; rotated index q/k: `[1,1,L,I]` (or `[L,I]`).
    /// candidates: optional `[L,nblocks]` boolean page mask, possibly padded on decode.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &mut self,
        q: &MlxArray,
        k: Array,
        v: Array,
        index_q: &MlxArray,
        index_k: &MlxArray,
        head_cls: &MlxArray,
        candidates: Option<&MlxArray>,
        params: &DashParams,
        layer: usize,
        offset: i32,
    ) -> Array {
        let length = mx::array_shape(q)[2];
        let total = offset + length;
        let index = |x: &MlxArray| {
            finite_or_zero(&mx::astype(
                &mx::reshape(x, &[length, params.index_dim]),
                dtype::FLOAT32,
            ))
        };
        let (keys, values) = self.kv.update_and_fetch(k, v);
        self.add_index_keys(index(index_k), head_cls, params);
        let nblocks = (total - 1) / params.block_size + 1;
        let positions = mx::arange_i32(offset, total, 1);
        let scores = block_scores(
            &index(index_q),
            self.summaries.as_deref(),
            &positions,
            nblocks,
            params,
        );
        let candidates = candidates.map(|c| slice_axis(c, -1, 0, nblocks));
        let selected = route_select(&scores, candidates.as_deref(), params, layer);
        let scale = (mx::array_shape(q)[3] as f32).sqrt().recip();
        if offset > 0 && length == 1 {
            let (indices, mask) = decode_select(&selected, offset, params);
            let k = mx::take(&keys, &indices, 2);
            let v = mx::take(&values, &indices, 2);
            let mask = mx::reshape(&mx::astype(&mask, mx::array_dtype(q)), &[1, 1, 1, -1]);
            return mx::layers::attention(q, &k, &v, scale, Some(&mask), 0., 0);
        }
        let block_bias = mx::put_along_axis(
            &mx::full_f32(&[length, nblocks], f32::NEG_INFINITY, dtype::FLOAT32),
            &selected.blocks,
            &mx::where_cond(&selected.valid, &selected.bias, &float(f32::NEG_INFINITY)),
            -1,
        );
        let kpos = mx::arange_i32(0, total, 1);
        let kblock = mx::floor_divide(&kpos, &integer(params.block_size));
        let mut chunks = Vec::new();
        for start in (0..length).step_by(2048) {
            let end = (start + 2048).min(length);
            let qpos = mx::reshape(&slice_axis(&positions, 0, start, end), &[-1, 1]);
            let causal = mx::less_equal(&kpos, &qpos);
            let local = mx::greater(&kpos, &mx::subtract(&qpos, &integer(params.local_window())));
            let bias = mx::take(&slice_axis(&block_bias, 0, start, end), &kblock, 1);
            let mask = mx::where_cond(
                &causal,
                &mx::where_cond(&local, &float(0.), &bias),
                &float(f32::NEG_INFINITY),
            );
            let mask = mx::astype(
                &mx::reshape(&mask, &[1, 1, end - start, total]),
                mx::array_dtype(q),
            );
            chunks.push(mx::layers::attention(
                &slice_axis(q, 2, start, end),
                &keys,
                &values,
                scale,
                Some(&mask),
                0.,
                0,
            ));
        }
        let refs: Vec<&MlxArray> = chunks.iter().map(|a| &**a).collect();
        mx::concatenate_many(&refs, 2)
    }

    fn add_index_keys(&mut self, keys: Array, head_cls: &MlxArray, p: &DashParams) {
        let keys = match self.pending_index_keys.take() {
            Some(prefix) => mx::concatenate(&prefix, &keys, 0),
            None => keys,
        };
        let length = mx::array_shape(&keys)[0];
        let completed = length / p.block_size * p.block_size;
        if completed < length {
            self.pending_index_keys = Some(slice_axis(&keys, 0, completed, length));
        }
        if completed == 0 {
            return;
        }
        let blocks = mx::reshape(
            &slice_axis(&keys, 0, 0, completed),
            &[-1, p.block_size, p.index_dim],
        );
        let logits = mx::sum_axis(
            &mx::multiply(&blocks, &mx::astype(head_cls, dtype::FLOAT32)),
            -1,
            false,
        );
        let logits = clamp(&mx::multiply_scalar(
            &logits,
            (p.index_dim as f32).sqrt().recip(),
        ));
        let weights = mx::expand_dims(&mx::softmax_precise(&logits, -1), -1);
        let new = mx::sum_axis(&mx::multiply(&blocks, &weights), 1, false);
        self.summaries = Some(match self.summaries.take() {
            Some(old) => mx::concatenate(&old, &new, 0),
            None => new,
        });
    }
}

fn float(value: f32) -> Array {
    mx::from_slice_f32(&[value], &[])
}

fn integer(value: i32) -> Array {
    mx::from_slice_i32(&[value], &[])
}

fn clamp(x: &MlxArray) -> Array {
    mx::clip(x, &float(-1e4), &float(1e4))
}

fn finite_or_zero(x: &MlxArray) -> Array {
    mx::where_cond(&mx::isfinite(x), x, &mx::zeros_like(x))
}

/// 1.5-entmax on rows already sorted in descending score order.
pub(crate) fn entmax15(sorted: &MlxArray) -> Array {
    let m = *mx::array_shape(sorted).last().unwrap();
    let x = mx::multiply_scalar(&mx::subtract(sorted, &slice_axis(sorted, -1, 0, 1)), 0.5);
    let rank = mx::arange_f32(1., (m + 1) as f32, 1.);
    let cumulative_mean = |values| mx::divide(&mx::cumsum(values, -1, false, true), &rank);
    let mean = cumulative_mean(&x);
    let mean_sq = cumulative_mean(&mx::square(&x));
    let ss = mx::multiply(&rank, &mx::subtract(&mean_sq, &mx::square(&mean)));
    let delta = mx::divide(&mx::subtract(&float(1.), &ss), &rank);
    let tau = mx::subtract(&mean, &mx::sqrt(&mx::maximum(&delta, &float(0.))));
    let supported = mx::astype(&mx::less_equal(&tau, &x), dtype::INT32);
    let count = mx::sum_axis_native_dtype(&supported, -1, true);
    let idx = mx::subtract(&mx::maximum(&count, &integer(1)), &integer(1));
    let threshold = mx::take_along_axis(&tau, &idx, -1);
    mx::square(&mx::maximum(&mx::subtract(&x, &threshold), &float(0.)))
}

const NOT_REMOTE: f32 = -1e9;

fn block_scores(
    index_q: &MlxArray,
    summaries: Option<&MlxArray>,
    positions: &MlxArray,
    nblocks: i32,
    p: &DashParams,
) -> Array {
    let length = mx::array_shape(index_q)[0];
    let Some(summaries) = summaries else {
        return mx::full_f32(&[length, nblocks], NOT_REMOTE, dtype::FLOAT32);
    };
    let complete = mx::array_shape(summaries)[0];
    let raw = mx::matmul(index_q, &mx::transpose(summaries));
    let scores = clamp(&mx::multiply_scalar(
        &raw,
        (p.index_dim as f32).sqrt().recip(),
    ));
    let qblock = mx::floor_divide(&mx::reshape(positions, &[-1, 1]), &integer(p.block_size));
    let remote = mx::less_equal(
        &mx::arange_i32(0, complete, 1),
        &mx::subtract(&qblock, &integer(p.local_blocks)),
    );
    let scores = mx::where_cond(&remote, &scores, &float(NOT_REMOTE));
    if complete == nblocks {
        scores
    } else {
        mx::concatenate(
            &scores,
            &mx::full_f32(&[length, nblocks - complete], NOT_REMOTE, dtype::FLOAT32),
            -1,
        )
    }
}

struct Selection {
    blocks: Array,
    bias: Array,
    valid: Array,
}

fn route_select(
    scores: &MlxArray,
    candidates: Option<&MlxArray>,
    p: &DashParams,
    layer: usize,
) -> Selection {
    let remote = mx::greater(scores, &float(NOT_REMOTE * 0.5));
    let candidates = match candidates {
        Some(candidates) => {
            let allowed = mx::logical_and(candidates, &remote);
            mx::where_cond(&mx::any_axis(&allowed, -1, true), &allowed, &remote)
        }
        None => remote,
    };
    let scaled = mx::multiply_scalar(scores, p.idx_scale[layer]);
    let x = mx::where_cond(&candidates, &scaled, &float(-1e4));
    let m = p.topm.min(mx::array_shape(&x)[1]);
    let k = p.topk.min(m);
    let order = slice_axis(&mx::argsort(&mx::negative(&x), -1), -1, 0, m);
    let prior = entmax15(&mx::take_along_axis(&x, &order, -1));
    let blocks = mx::astype(&slice_axis(&order, -1, 0, k), dtype::INT32);
    let valid = mx::take_along_axis(&candidates, &blocks, -1);
    let logp = mx::log(&mx::maximum(
        &slice_axis(&prior, -1, 0, k),
        &float(p.floor[layer]),
    ));
    let count = mx::sum_axis(&mx::astype(&valid, dtype::FLOAT32), -1, true);
    let sum = mx::sum_axis(&mx::where_cond(&valid, &logp, &float(0.)), -1, true);
    let mean = mx::divide(&sum, &mx::maximum(&count, &float(1.)));
    let bias = mx::multiply_scalar(&mx::subtract(&logp, &mean), p.sigma.recip());
    Selection {
        blocks,
        bias,
        valid,
    }
}

/// Remote slots followed by the unbiased local window. Invalid/overlapping slots
/// are masked, but still have an in-range gather index. Pad absent top-k slots
/// for short prompts, keeping the decode attention shape constant.
fn decode_select(selected: &Selection, pos: i32, p: &DashParams) -> (Array, Array) {
    let bs = p.block_size;
    let local = p.local_window();
    let block_starts = mx::multiply(&mx::reshape(&selected.blocks, &[-1, 1]), &integer(bs));
    let block_indices = mx::add(&block_starts, &mx::arange_i32(0, bs, 1));
    let remote_only = mx::less_equal(&block_indices, &integer(pos - local));
    let valid = mx::logical_and(&remote_only, &mx::reshape(&selected.valid, &[-1, 1]));
    let mut mask = mx::reshape(
        &mx::where_cond(
            &valid,
            &mx::reshape(&selected.bias, &[-1, 1]),
            &float(f32::NEG_INFINITY),
        ),
        &[-1],
    );
    let mut indices = mx::reshape(&mx::minimum(&block_indices, &integer(pos)), &[-1]);
    let pad = (p.topk - mx::array_shape(&selected.blocks)[1]) * bs;
    if pad > 0 {
        indices = mx::concatenate(&indices, &mx::zeros(&[pad], dtype::INT32), 0);
        mask = mx::concatenate(
            &mask,
            &mx::full_f32(&[pad], f32::NEG_INFINITY, dtype::FLOAT32),
            0,
        );
    }
    let local_indices = mx::arange_i32(pos - local + 1, pos + 1, 1);
    let local_mask = mx::where_cond(
        &mx::greater_equal(&local_indices, &integer(0)),
        &float(0.),
        &float(f32::NEG_INFINITY),
    );
    (
        mx::concatenate(&indices, &mx::maximum(&local_indices, &integer(0)), 0),
        mx::concatenate(&mask, &local_mask, 0),
    )
}

#[cfg(test)]
#[path = "unlimited_ocr_dash_attention_tests.rs"]
mod tests;
