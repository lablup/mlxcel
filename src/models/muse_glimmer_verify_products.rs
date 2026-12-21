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

//! Quantized projections of a Muse Glimmer verify block in row chunks the
//! vector kernel serves (issue #4172).
//!
//! MLX's quantized product runs `qmv` while the block has fewer rows than
//! `get_qmv_batch_limit` (12 on an M3 Ultra for Glimmer's 6656-wide
//! products) and `qmm` past it. With `qmv_wide` off, `qmv` reduces each row
//! on its own, so a block's row equals the decode step's one-row product;
//! `qmm` tiles the rows and sums in another order. A batched window's verify
//! block is `rows x width` rows (16 at four rows of width four), so inside a
//! verify forward ([`Scope`]) every projection with more than
//! [`VERIFY_PRODUCT_ROWS`] rows runs as products of at most that many rows,
//! concatenated. Each weight is read once per chunk instead of once per
//! block; decode and prefill never enter the scope.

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

/// `layer(x)` for `x [.., K]`; inside a verify [`Scope`] with more than
/// [`VERIFY_PRODUCT_ROWS`] leading rows, the products of consecutive row
/// chunks of at most that many rows, concatenated back into `x`'s shape.
pub(crate) fn forward_in_row_chunks(layer: &UnifiedLinear, x: &MlxArray) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let rows: i32 = shape[..shape.len() - 1].iter().product();
    if !ACTIVE.with(Cell::get) || rows <= VERIFY_PRODUCT_ROWS {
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
