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

//! Per-layer KV storage of Muse Glimmer (issue #4134).
//!
//! `muse-inference` stores Glimmer's global (full-attention) layers as affine
//! 4-bit K/V with groups of 32 on Metal and keeps the sliding layers at full
//! precision. mlxcel does the same under `--kv-cache-mode q4`
//! ([`KVCacheMode::Q4`]): the resolved per-layer table the CLI and the server
//! inject through `LanguageModel::set_kv_cache_layer_modes` is held here, and
//! every cache builder of the family (the scheduler-owned layer state, the
//! CLI fallback state and the DFlash verify caches) asks
//! [`MuseKvModes::layer_mode`] for its layer, so the three can never store
//! different layouts.
//!
//! The decision is per layer: an entry of [`KVCacheMode::Q4`] on a global
//! layer stores Q4, and anything else stores FP16. Glimmer 1.5 is the
//! exception: its global layers were trained with a 4-bit K/V round trip in
//! groups of 32 (`kv_fake_quant`), whose codes are exactly what a Q4 layer
//! stores, so they store Q4 under every table and the cache performs the
//! round trip the decoder would otherwise run as a separate step
//! (`muse_glimmer_numerics::fractional_q4_qdq`).

use std::cell::RefCell;

use mlxcel_core::cache::{KVCacheMode, Q4_KV_GROUP_SIZE, q4_supports_head_dim};
use mlxcel_core::{MlxArray, UniquePtr};

/// The mode a Muse Glimmer layer stores when `requested` is its entry in the
/// injected table and `fake_quant_group` is the layer's trained K/V round-trip
/// group (Glimmer 1.5 global layers), if any.
///
/// A sliding layer keeps its FP16 ring. A 1.5 global layer whose round trip
/// uses the Q4 group stores [`KVCacheMode::Q4`] whatever was requested, since
/// that is the round trip itself; one with another group keeps FP16 and its
/// separate round trip. A 1.0 global layer stores Q4 only when asked and its
/// head dim is a multiple of the group. Every other mode (Int8, the Turbo
/// family, FP8) stays FP16, because the family has not been measured under
/// them.
#[must_use]
pub(crate) fn muse_layer_kv_mode(
    use_sliding: bool,
    head_dim: i32,
    requested: KVCacheMode,
    fake_quant_group: Option<i32>,
) -> KVCacheMode {
    if use_sliding || !q4_supports_head_dim(head_dim) {
        return KVCacheMode::Fp16;
    }
    let q4 = match fake_quant_group {
        Some(group) => group == Q4_KV_GROUP_SIZE,
        None => requested == KVCacheMode::Q4,
    };
    if q4 {
        KVCacheMode::Q4
    } else {
        KVCacheMode::Fp16
    }
}

/// Reorder the last axis (head dim) of a half-split RoPE tensor so each of the
/// reference's interleaved K groups is contiguous: the `group / 2` dims of
/// group `g` from the first half, then its `group / 2` dims from the second
/// half. This is the grouping `fractional_q4_qdq_rotary_halves` quantizes in;
/// applied to Q and K alike it leaves every Q.K product unchanged, so a Q4
/// cache can store K in that grouping and attention reads it directly.
///
/// # Panics
///
/// When `group` is not a positive even divisor of the last axis.
pub(crate) fn rotary_groups_contiguous(x: &MlxArray, group: i32) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let last = shape.last().copied().unwrap_or(0);
    assert!(
        group > 0 && group % 2 == 0 && last % group == 0,
        "rotary_groups_contiguous: group {group} must be an even divisor of {last}"
    );
    let lead = shape.len() - 1;
    let mut halves = shape[..lead].to_vec();
    halves.extend([2, last / group, group / 2]);
    let mut axes: Vec<i32> = (0..lead as i32).collect();
    axes.extend([lead as i32 + 1, lead as i32, lead as i32 + 2]);
    let grouped = mlxcel_core::transpose_axes(&mlxcel_core::reshape(x, &halves), &axes);
    mlxcel_core::reshape(&grouped, &shape)
}

/// The injected per-layer KV mode table of one Muse Glimmer decoder.
pub(crate) struct MuseKvModes {
    head_dim: i32,
    /// Glimmer 1.5: the global layers' trained K/V round-trip group.
    fake_quant_group: Option<i32>,
    injected: RefCell<Option<Vec<KVCacheMode>>>,
}

impl MuseKvModes {
    /// An empty table for a decoder of `head_dim` whose global layers run a
    /// K/V round trip in groups of `fake_quant_group` (Glimmer 1.5) or none.
    pub(crate) fn new(head_dim: i32, fake_quant_group: Option<i32>) -> Self {
        Self {
            head_dim,
            fake_quant_group,
            injected: RefCell::new(None),
        }
    }

    /// Replace the table. An empty table, or one of only `Fp16`, is the
    /// default and is stored as `None`.
    pub(crate) fn set(&self, modes: Vec<KVCacheMode>) {
        let table = modes
            .iter()
            .any(|mode| *mode != KVCacheMode::Fp16)
            .then_some(modes);
        *self.injected.borrow_mut() = table;
    }

    /// The table as injected, or `None` when every layer is FP16.
    pub(crate) fn injected(&self) -> Option<Vec<KVCacheMode>> {
        self.injected.borrow().clone()
    }

    /// The mode layer `layer_idx` stores. A table shorter than the decoder
    /// leaves the missing layers FP16.
    #[must_use]
    pub(crate) fn layer_mode(&self, layer_idx: usize, use_sliding: bool) -> KVCacheMode {
        let requested = self
            .injected
            .borrow()
            .as_ref()
            .and_then(|modes| modes.get(layer_idx).copied())
            .unwrap_or(KVCacheMode::Fp16);
        muse_layer_kv_mode(use_sliding, self.head_dim, requested, self.fake_quant_group)
    }
}

#[cfg(test)]
#[path = "muse_glimmer_kv_q4_tests.rs"]
mod q4_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_global_layers_store_q4() {
        assert_eq!(
            muse_layer_kv_mode(false, 128, KVCacheMode::Q4, None),
            KVCacheMode::Q4
        );
        assert_eq!(
            muse_layer_kv_mode(true, 128, KVCacheMode::Q4, None),
            KVCacheMode::Fp16
        );
        assert_eq!(
            muse_layer_kv_mode(false, 80, KVCacheMode::Q4, None),
            KVCacheMode::Fp16
        );
        for other in [
            KVCacheMode::Fp16,
            KVCacheMode::Int8,
            KVCacheMode::Turbo4Asym,
            KVCacheMode::Turbo4,
            KVCacheMode::Fp8E4m3,
        ] {
            assert_eq!(
                muse_layer_kv_mode(false, 128, other, None),
                KVCacheMode::Fp16,
                "{other}"
            );
        }
    }

    #[test]
    fn the_table_is_read_per_layer() {
        let modes = MuseKvModes::new(128, None);
        assert_eq!(modes.layer_mode(3, false), KVCacheMode::Fp16);
        modes.set(vec![KVCacheMode::Q4, KVCacheMode::Fp16, KVCacheMode::Q4]);
        assert_eq!(modes.layer_mode(0, false), KVCacheMode::Q4);
        assert_eq!(modes.layer_mode(1, false), KVCacheMode::Fp16);
        assert_eq!(modes.layer_mode(2, true), KVCacheMode::Fp16);
        assert_eq!(modes.layer_mode(7, false), KVCacheMode::Fp16);
        modes.set(vec![KVCacheMode::Fp16; 4]);
        assert_eq!(modes.injected(), None);
    }
}
