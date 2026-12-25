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

//! Quantized projections of a Muse Glimmer verify block that stay
//! byte-equal to the single-token decode steps they stand for (issues #4172
//! and #4185).
//!
//! Two routes, picked per product:
//!
//! - Row-invariant ([`RowInvariantScope`], armed by the model once a drafter
//!   asks for the exactness gate): one-row products and every verify-block
//!   product run `mlxcel_core::row_invariant::quantized` (`qmv_mma`'s 8-row
//!   MMA tiles), whose rows do not depend on the row count. A verify block of
//!   up to 16 rows then reads each weight once, with MLX's `qmv_wide` left on
//!   for the rest of the process. Before #4185 the block ran `qmv` with
//!   `qmv_wide` off process-wide, and `qmv` gives every row its own
//!   threadgroup: on an M3 Ultra each extra verify row cost 6.7 to 7.4 ms of
//!   a 28 ms Glimmer 30B decode step, which is what made the drafter slower
//!   than classic decode. The price is the one-row step of an armed target,
//!   about 33 ms instead of 29 ms, since the classic steps a verify block
//!   stands for must run the same kernel.
//! - Otherwise (unarmed, or a projection the kernel does not take, such as
//!   Glimmer 1.5's group-256 FP32-scale weights): MLX's product, which runs `qmv` while
//!   the block has fewer rows than `get_qmv_batch_limit` (12 on an M3 Ultra
//!   for Glimmer's 6656-wide products) and `qmm` past it. With `qmv_wide`
//!   off, `qmv` reduces each row on its own, so inside a verify forward
//!   ([`Scope`]) every projection with more than [`VERIFY_PRODUCT_ROWS`]
//!   rows runs as products of at most that many rows, concatenated.
//!
//! - On CUDA (issue #4419), inside a verify [`Scope`]: the decode step's own
//!   kernels through `mlxcel_core::row_invariant::decode_step_linear`. A
//!   quantized product runs in groups of at most 7 rows, since MLX's CUDA
//!   `QuantizedMatmul` keeps the multirow `qmv` (bit-identical per row to the
//!   one-row `qmv`) below 8 rows and takes `qmm_sm80` from 8, which is what
//!   the 8-row groups above ran: on GB10 a width-8 block's first projection
//!   differed from the chain in 2622 of 8192 bytes. A dense product (the bf16
//!   checkpoint) goes through `mlxcel_core::gemv_rows`, which gives 2 to 16
//!   rows the one-row `gemv`'s arithmetic in one weight read; a plain
//!   `matmul` of 2 to 8 rows takes the tensor-core skinny GEMM instead and
//!   differed at width 4.
//!
//! Decode steps of several rows (a classic batch) and prefill never take the
//! row-invariant route: nothing compares them against another row count.

use std::cell::Cell;

use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::{MlxArray, UniquePtr};

/// Rows per quantized product inside a verify block: below every
/// `get_qmv_batch_limit` of the GPU generations that serve these widths
/// (12 and 13 for Glimmer's shapes on M3 and later), so each chunk stays on
/// `qmv`. A host whose limit is lower keeps the gate's decline.
pub(crate) const VERIFY_PRODUCT_ROWS: i32 = 8;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ROW_INVARIANT: Cell<bool> = const { Cell::new(false) };
}

/// Routes the one-row and verify-block projections built while it lives
/// through the row-invariant kernel (when `on`); restores the previous state
/// on drop, so scopes nest.
#[must_use = "the scope ends when the guard is dropped"]
pub(crate) struct RowInvariantScope {
    previous: bool,
}

impl RowInvariantScope {
    pub(crate) fn enter(on: bool) -> Self {
        Self {
            previous: ROW_INVARIANT.with(|cell| cell.replace(on)),
        }
    }
}

impl Drop for RowInvariantScope {
    fn drop(&mut self) {
        ROW_INVARIANT.with(|cell| cell.set(self.previous));
    }
}

/// Marks the projections built while it lives as part of a verify block;
/// restores the previous state on drop, so scopes nest.
#[must_use = "the scope ends when the guard is dropped"]
pub(crate) struct Scope {
    previous: bool,
}

impl Scope {
    pub(crate) fn enter(verify: bool) -> Self {
        Self {
            previous: ACTIVE.with(|cell| cell.replace(verify)),
        }
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE.with(|cell| cell.set(self.previous));
    }
}

/// `layer(x)` for `x [.., K]`. Inside a [`RowInvariantScope`], a one-row
/// product or any verify-block product goes through the row-invariant kernel
/// when the layer qualifies. Otherwise, inside a verify [`Scope`] with more
/// than [`VERIFY_PRODUCT_ROWS`] leading rows, the products of consecutive row
/// chunks of at most that many rows, concatenated back into `x`'s shape.
pub(crate) fn forward_in_row_chunks(layer: &UnifiedLinear, x: &MlxArray) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let rows: i32 = shape[..shape.len() - 1].iter().product();
    let verify = ACTIVE.with(Cell::get);
    if ROW_INVARIANT.with(Cell::get)
        && (verify || rows == 1)
        && let Some(y) = mlxcel_core::row_invariant::quantized(layer, x)
    {
        return y;
    }
    // On CUDA `qmv` serves fewer rows than `VERIFY_PRODUCT_ROWS` and a dense
    // product of several rows leaves the one-row `gemv` (issue #4419).
    if verify && rows > 1 && mlxcel_core::row_invariant::on_cuda() {
        return mlxcel_core::row_invariant::decode_step_linear(layer, x);
    }
    if !verify || rows <= VERIFY_PRODUCT_ROWS {
        return layer.forward(x);
    }
    let width = shape[shape.len() - 1];
    let flat = mlxcel_core::reshape(x, &[rows, width]);
    let parts: Vec<UniquePtr<MlxArray>> = (0..rows)
        .step_by(VERIFY_PRODUCT_ROWS as usize)
        .map(|start| {
            let end = (start + VERIFY_PRODUCT_ROWS).min(rows);
            layer.forward(&mlxcel_core::utils::slice_axis(&flat, 0, start, end))
        })
        .collect();
    let refs: Vec<&MlxArray> = parts.iter().map(|part| &**part).collect();
    let y = mlxcel_core::concatenate_many(&refs, 0);
    let mut out_shape = shape[..shape.len() - 1].to_vec();
    out_shape.push(*mlxcel_core::array_shape(&y).last().expect("rank >= 1"));
    mlxcel_core::reshape(&y, &out_shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inside the scope a 20-row product is three chunks whose rows equal
    /// the whole product's rows (dense f32 here, so only the shape and
    /// order are pinned); outside it is the layer's own forward.
    #[test]
    fn chunked_product_keeps_shape_and_row_order() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let w: Vec<f32> = (0..6 * 8).map(|i| (i % 7) as f32 - 3.0).collect();
        let mut weights = mlxcel_core::weights::WeightMap::new();
        weights.insert(
            "p.weight".to_string(),
            mlxcel_core::from_slice_f32(&w, &[6, 8]),
        );
        let layer = UnifiedLinear::from_weights(&weights, "p", 64, 4).expect("dense layer");
        let x: Vec<f32> = (0..2 * 10 * 8).map(|i| (i % 5) as f32).collect();
        let x = mlxcel_core::from_slice_f32(&x, &[2, 10, 8]);
        let whole = layer.forward(&x);
        let chunked = {
            let _scope = Scope::enter(true);
            forward_in_row_chunks(&layer, &x)
        };
        assert_eq!(mlxcel_core::array_shape(&chunked), vec![2, 10, 6]);
        let diff =
            mlxcel_core::max_all(&mlxcel_core::abs(&mlxcel_core::subtract(&chunked, &whole)));
        assert!(mlxcel_core::item_f32(&diff) < 1e-4);
        assert!(!ACTIVE.with(Cell::get), "the scope restores on drop");
    }
}
