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
//! layer stores Q4, and anything else stores FP16. A later change can hand a
//! table with Q4 on chosen layers only (for example Glimmer 1.5, whose global
//! layers were trained with 4-bit K/V) without touching the cache builders.

use std::cell::RefCell;

use mlxcel_core::cache::{KVCacheMode, q4_supports_head_dim};

/// The mode a Muse Glimmer layer stores when `requested` is its entry in the
/// injected table.
///
/// Only a global layer whose head dim is a multiple of the Q4 group stores
/// [`KVCacheMode::Q4`]. A sliding layer keeps its FP16 ring, and every other
/// mode (Int8, the Turbo family, FP8) stays FP16, because the family has not
/// been measured under them.
#[must_use]
pub(crate) fn muse_layer_kv_mode(
    use_sliding: bool,
    head_dim: i32,
    requested: KVCacheMode,
) -> KVCacheMode {
    if !use_sliding && requested == KVCacheMode::Q4 && q4_supports_head_dim(head_dim) {
        KVCacheMode::Q4
    } else {
        KVCacheMode::Fp16
    }
}

/// The injected per-layer KV mode table of one Muse Glimmer decoder.
pub(crate) struct MuseKvModes {
    head_dim: i32,
    injected: RefCell<Option<Vec<KVCacheMode>>>,
}

impl MuseKvModes {
    /// An empty table (every layer FP16) for a decoder of `head_dim`.
    pub(crate) fn new(head_dim: i32) -> Self {
        Self {
            head_dim,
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
        muse_layer_kv_mode(use_sliding, self.head_dim, requested)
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
            muse_layer_kv_mode(false, 128, KVCacheMode::Q4),
            KVCacheMode::Q4
        );
        assert_eq!(
            muse_layer_kv_mode(true, 128, KVCacheMode::Q4),
            KVCacheMode::Fp16
        );
        assert_eq!(
            muse_layer_kv_mode(false, 80, KVCacheMode::Q4),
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
                muse_layer_kv_mode(false, 128, other),
                KVCacheMode::Fp16,
                "{other}"
            );
        }
    }

    #[test]
    fn the_table_is_read_per_layer() {
        let modes = MuseKvModes::new(128);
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
