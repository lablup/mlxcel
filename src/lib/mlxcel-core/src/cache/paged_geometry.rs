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

//! Per-layer paged KV geometry (issue #3664).
//!
//! The server's paged pool used to be sized as if every layer were a
//! full-attention layer with one shared K/V shape, which over-reserves by an
//! order of magnitude on a mixed sliding/full family such as Gemma 4 (50
//! sliding layers that only ever hold their window, 10 full layers with a
//! different head count and head dimension). A model that knows its own
//! layer layout reports it through
//! [`crate::generate::LanguageModel::paged_layer_geometry`]; the memory
//! planner then sizes each layer's slab and the block budget from these
//! entries instead of from a single uniform rate.

/// How one layer's paged KV grows with the sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagedLayerKind {
    /// Full attention: the layer keeps every token of the sequence.
    Full,
    /// Sliding-window attention: the layer keeps only the last `window`
    /// positions live (plus the blocks the window is still straddling).
    Sliding {
        /// Attention window in tokens.
        window: usize,
    },
    /// The layer stores no KV of its own (a KV-shared layer reading an
    /// earlier layer's cache, or a skipped attention block).
    NoStorage,
}

/// Paged KV geometry of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedLayerGeometry {
    /// Growth pattern of the layer.
    pub kind: PagedLayerKind,
    /// KV heads the layer stores.
    pub n_kv_heads: usize,
    /// Head dimension of the stored K and V.
    pub head_dim: usize,
    /// Whether the stored K and V tensors are the same tensor, so the layer
    /// needs one slab instead of two.
    ///
    /// Gemma 4's `attention_k_eq_v` full layers do NOT set this: they share
    /// the raw projection, but the cached K is `k_norm` (with a learned scale)
    /// plus partial RoPE and the cached V is a scale-free `v_norm` with no
    /// RoPE, so the two stored tensors differ (issue #3664).
    pub shared_kv: bool,
    /// Whether the layer's KV lives in the server's paged block pool. A
    /// sliding layer kept in a dense ring cache instead (Gemma 4 on CUDA by
    /// default since #3676) still holds `window` tokens per sequence, which
    /// the planner reserves outside the pool, but it gets no pool slab.
    pub pooled: bool,
}

impl PagedLayerGeometry {
    /// A full-attention layer.
    #[must_use]
    pub const fn full(n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            kind: PagedLayerKind::Full,
            n_kv_heads,
            head_dim,
            shared_kv: false,
            pooled: true,
        }
    }

    /// A sliding-window layer over `window` tokens.
    #[must_use]
    pub const fn sliding(window: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            kind: PagedLayerKind::Sliding { window },
            n_kv_heads,
            head_dim,
            shared_kv: false,
            pooled: true,
        }
    }

    /// A layer with no KV storage of its own.
    #[must_use]
    pub const fn no_storage() -> Self {
        Self {
            kind: PagedLayerKind::NoStorage,
            n_kv_heads: 0,
            head_dim: 0,
            shared_kv: false,
            pooled: false,
        }
    }

    /// The same layer kept outside the paged pool (a dense ring cache).
    #[must_use]
    pub const fn outside_pool(self) -> Self {
        Self {
            pooled: false,
            ..self
        }
    }

    /// Whether the layer stores KV in the paged pool.
    #[must_use]
    pub const fn in_pool(&self) -> bool {
        self.pooled && !matches!(self.kind, PagedLayerKind::NoStorage)
    }

    /// Stored KV bytes per token of this layer at `dtype_bytes` per element:
    /// K plus V (or just one when [`Self::shared_kv`] is set), 0 for a layer
    /// that stores nothing.
    #[must_use]
    pub fn bytes_per_token(&self, dtype_bytes: u64) -> u64 {
        if matches!(self.kind, PagedLayerKind::NoStorage) {
            return 0;
        }
        let sides: u64 = if self.shared_kv { 1 } else { 2 };
        (self.n_kv_heads as u64)
            .saturating_mul(self.head_dim as u64)
            .saturating_mul(dtype_bytes)
            .saturating_mul(sides)
    }
}

/// Stored KV bytes per token for every layer, in layer order.
///
/// Used by: `crate::memory_estimate` in the `mlxcel` crate (per-block cost,
/// block budget, slab sizing and the startup memory plan, issue #3664).
#[must_use]
pub fn paged_layer_bytes_per_token(geometry: &[PagedLayerGeometry], dtype_bytes: u64) -> Vec<u64> {
    geometry
        .iter()
        .map(|layer| layer.bytes_per_token(dtype_bytes))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_per_token_counts_both_sides_unless_shared() {
        let sliding = PagedLayerGeometry::sliding(1024, 16, 256);
        assert_eq!(sliding.bytes_per_token(2), 16 * 256 * 2 * 2);
        let full = PagedLayerGeometry::full(4, 512);
        assert_eq!(full.bytes_per_token(2), 4 * 512 * 2 * 2);
        let shared = PagedLayerGeometry {
            shared_kv: true,
            ..full
        };
        assert_eq!(shared.bytes_per_token(2), 4 * 512 * 2);
        assert_eq!(PagedLayerGeometry::no_storage().bytes_per_token(2), 0);
        assert_eq!(
            paged_layer_bytes_per_token(&[sliding, full], 2),
            vec![16 * 256 * 4, 4 * 512 * 4]
        );
    }
}
