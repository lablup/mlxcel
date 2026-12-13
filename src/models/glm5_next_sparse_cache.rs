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

//! A GLM-5 Next sparse layer's cached state (issue #3880).

use mlxcel_core::cache::step_rows::StepRows;
use mlxcel_core::{MlxArray, UniquePtr};

/// Rows a sparse layer's latent buffer grows by: the `KVCache` step, so the
/// buffer holds what `kv_arch` sizes for it.
pub(crate) const LATENT_STEP: i32 = mlxcel_core::hardware::KV_CACHE_ALLOC_STEP as i32;

/// Bytes of one stored pooled-key element (float32).
pub(crate) const POOLED_KEY_BYTES: u64 = 4;

/// Rows the pooled-key buffer grows by: one latent step's worth of pools.
pub(crate) fn pool_step(kpool: i32) -> i32 {
    (LATENT_STEP / kpool.max(1)).max(1)
}

/// One sparse layer's state: the latent history and, for a layer that runs
/// its own indexer, the pooling buffers.
///
/// The latent and the pooled keys grow per token, so both are step-grown
/// buffers ([`StepRows`], issue #3880): a decode token writes one row into
/// spare capacity instead of copying the whole history. Only the first
/// `offset` latent rows and `offset / kpool` pool rows are valid.
pub(crate) struct SparseCache {
    /// `[1, capacity, R]` latent of every consumed token.
    pub(crate) latent: StepRows,
    /// `[1, r, Dk]` keys of the trailing incomplete pool (`r < kpool`).
    pub(crate) pool_key: Option<UniquePtr<MlxArray>>,
    /// `[1, r, Dk]` gate logits of the trailing incomplete pool.
    pub(crate) pool_gate: Option<UniquePtr<MlxArray>>,
    /// `[1, capacity, Dk]` compressed pool keys, float32 whatever the
    /// activation dtype is: the indexer scores every valid row in float32 on
    /// each token, so only a new pool is cast (issue #3895). `kv_arch` sizes
    /// the rows with [`POOLED_KEY_BYTES`].
    pub(crate) pooled: StepRows,
    pub(crate) has_pool: bool,
    pub(crate) offset: i32,
}

impl SparseCache {
    /// An empty state; `pool_step` is [`pool_step`] of the layer's `kpool`.
    #[cfg(test)]
    pub(crate) fn new(has_pool: bool, pool_step: i32) -> Self {
        Self {
            latent: StepRows::new(1, LATENT_STEP),
            pool_key: None,
            pool_gate: None,
            pooled: StepRows::new(1, pool_step),
            has_pool,
            offset: 0,
        }
    }
}

/// `prev` with `new` appended along `axis`: the pending pool rows, which
/// never exceed `index_kpool - 1` and so are not worth a step-grown buffer.
pub(super) fn append(
    prev: Option<UniquePtr<MlxArray>>,
    new: &MlxArray,
    axis: i32,
) -> UniquePtr<MlxArray> {
    match prev {
        Some(prev) if mlxcel_core::array_shape(&prev)[axis as usize] > 0 => {
            mlxcel_core::concatenate(&prev, new, axis)
        }
        _ => mlxcel_core::copy(new),
    }
}
