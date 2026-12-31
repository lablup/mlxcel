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

#[cfg(test)]
use crate::models::kv_snapshot::{self, KvSnapshotNames};
use mlxcel_core::cache::{KVCacheMode, LayerState};
#[cfg(test)]
use mlxcel_core::generate::ModelStateSnapshot;
use mlxcel_core::layers::{KVCache, RotatingKVCache};
use mlxcel_core::{MlxArray, UniquePtr};

/// Per-layer cache interface shared between [`MuseCache`] (DFlash speculative
/// verify path) and scheduler-owned [`LayerState`] (issue #3325).
pub(crate) trait MuseLayerCache {
    fn offset(&self) -> i32;
    fn update_and_fetch(
        &mut self,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>);

    /// The full-attention cache behind this layer when it attends over its
    /// own packed rows in place: a Q4 global layer on a decode step or short
    /// verify block (issue #4134). `None` keeps the fetch-then-SDPA route.
    fn in_place_kv(&mut self, _q_len: i32) -> Option<&mut KVCache> {
        None
    }

    /// Initial and current physical capacities for CUDA row-wise verify.
    fn decode_capacities(&self) -> Option<(i32, i32)> {
        None
    }

    /// Whether this layer stores Q4 rows (issue #4134).
    fn stores_q4(&self) -> bool;

    /// The next write slot of the M = 1 reference ring a sliding cache armed
    /// with a speculative buffer stands for, which the row-wise verify
    /// attention needs to reproduce decode's physical key order past the
    /// window (issue #4172). `None` for a growing cache or an unarmed ring.
    fn speculative_ring_cursor(&self) -> Option<i32> {
        None
    }
}

impl MuseLayerCache for MuseCache {
    fn offset(&self) -> i32 {
        MuseCache::offset(self)
    }

    fn update_and_fetch(
        &mut self,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        MuseCache::update_and_fetch(self, k, v)
    }

    fn in_place_kv(&mut self, q_len: i32) -> Option<&mut KVCache> {
        match self {
            Self::Standard(cache, _) if cache.q4_attention_available(q_len) => Some(cache),
            _ => None,
        }
    }

    fn decode_capacities(&self) -> Option<(i32, i32)> {
        let (initial, keys) = match self {
            Self::Standard(cache, initial) if cache.mode == KVCacheMode::Fp16 => {
                (*initial, &cache.keys)
            }
            Self::Rotating(cache, initial) if cache.buffer_size > 0 => (*initial, &cache.keys),
            _ => return None,
        };
        (initial > 0).then(|| (initial, capacity(keys)))
    }

    fn stores_q4(&self) -> bool {
        matches!(self, Self::Standard(cache, _) if cache.mode == KVCacheMode::Q4)
    }

    fn speculative_ring_cursor(&self) -> Option<i32> {
        match self {
            Self::Standard(_, _) => None,
            Self::Rotating(cache, _) => cache.speculative_ring_cursor(),
        }
    }
}

impl MuseLayerCache for LayerState {
    fn offset(&self) -> i32 {
        LayerState::offset(self)
    }

    fn update_and_fetch(
        &mut self,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self {
            LayerState::Kv(cache) => cache.update_and_fetch(k, v),
            LayerState::Rotating(cache) => cache.update_and_fetch(k, v),
            other => panic!(
                "Muse Glimmer forward over a {} layer: the layer state does not match \
                 layer_state_kinds()",
                other.storage_name()
            ),
        }
    }

    fn in_place_kv(&mut self, q_len: i32) -> Option<&mut KVCache> {
        match self {
            LayerState::Kv(cache) if cache.q4_attention_available(q_len) => Some(cache),
            _ => None,
        }
    }

    fn stores_q4(&self) -> bool {
        matches!(self, LayerState::Kv(cache) if cache.mode == KVCacheMode::Q4)
    }
}

/// Tensor-name and error-message vocabulary Muse Glimmer hands to the shared
/// serializers in [`crate::models::kv_snapshot`]. The `full` / `sliding`
/// segments are what Muse Glimmer has always written, so a snapshot taken by
/// an earlier build still restores.
#[cfg(test)]
const MUSE_KV_SNAPSHOT_NAMES: KvSnapshotNames =
    KvSnapshotNames::new("Muse Glimmer", "full", "sliding");

/// The second field holds the physical capacity at the end of prefill.
/// Speculative growth and rollback must not change this reference point.
pub enum MuseCache {
    Standard(KVCache, i32),
    Rotating(RotatingKVCache, i32),
}

fn capacity(keys: &Option<UniquePtr<MlxArray>>) -> i32 {
    keys.as_ref().map_or(0, |k| mlxcel_core::array_shape(k)[2])
}

impl MuseCache {
    pub(crate) fn offset(&self) -> i32 {
        match self {
            Self::Standard(cache, _) => cache.offset,
            Self::Rotating(cache, _) => cache.offset,
        }
    }

    #[cfg(test)]
    pub(crate) fn live_len(&self) -> i32 {
        match self {
            Self::Standard(cache, _) => cache.live_len(),
            Self::Rotating(cache, _) => cache.offset.min(cache.snapshot_state().max_size),
        }
    }

    #[cfg(test)]
    pub(crate) fn is_sliding(&self) -> bool {
        matches!(self, Self::Rotating(_, _))
    }

    /// Rewind `n` positions after a partial speculative accept (issue
    /// #1343). No data moves on either variant: `offset` (and the rotating
    /// write index) step back and the next append overwrites the rejected
    /// rows. Returns the positions actually rewound.
    pub(crate) fn trim(&mut self, n: i32) -> i32 {
        match self {
            Self::Standard(cache, _) => cache.trim(n),
            Self::Rotating(cache, _) => cache.trim(n),
        }
    }

    /// Arm a sliding cache with `buffer_size` rows of speculative slack so
    /// a verify block appended past the ring boundary can be trimmed back
    /// without overwriting still-visible window entries. Record the current
    /// allocation for both cache kinds before the first speculative append.
    pub(crate) fn enable_speculative_buffer(&mut self, buffer_size: i32) -> Result<(), String> {
        match self {
            Self::Standard(cache, initial) => {
                *initial = capacity(&cache.keys);
                Ok(())
            }
            Self::Rotating(cache, initial) => {
                if cache.buffer_size == 0 {
                    *initial = capacity(&cache.keys).min(cache.max_size);
                }
                cache.enable_speculative_buffer(buffer_size)
            }
        }
    }

    /// Turn an armed, still empty sliding cache back into the unbuffered ring
    /// classic decode prefills, and return the slack it was armed with; 0,
    /// with nothing changed, for every other cache.
    ///
    /// Used by: `MuseGlimmerTextModel::prefill_speculative_ranges`, which arms
    /// the ring again once the prompt is in it (issue #4308).
    pub(crate) fn take_speculative_buffer(&mut self) -> i32 {
        match self {
            Self::Rotating(cache, _) if cache.buffer_size > 0 && cache.keys.is_none() => {
                let buffer = cache.buffer_size;
                *cache = RotatingKVCache::new(cache.max_size);
                buffer
            }
            _ => 0,
        }
    }

    pub(crate) fn update_and_fetch(
        &mut self,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self {
            Self::Standard(cache, _) => cache.update_and_fetch(k, v),
            Self::Rotating(cache, _) => cache.update_and_fetch(k, v),
        }
    }

    /// After a multi-row prefill, anchor an armed sliding cache's ring
    /// cursor where the unbuffered decode cache's next write lands (issue
    /// #4172). Record the full layer’s physical capacity as well.
    pub(crate) fn reanchor_speculative_ring_after_prefill(&mut self) {
        match self {
            Self::Standard(cache, initial) => *initial = capacity(&cache.keys),
            Self::Rotating(cache, initial) => {
                cache.reanchor_speculative_ring_after_prefill();
                *initial = cache.offset.min(cache.max_size);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn snapshot_into(
        &self,
        snapshot: &mut ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        match self {
            Self::Standard(cache, _) => {
                kv_snapshot::snapshot_standard(cache, snapshot, prefix, MUSE_KV_SNAPSHOT_NAMES)
            }
            Self::Rotating(cache, _) => {
                kv_snapshot::snapshot_rotating(cache, snapshot, prefix, MUSE_KV_SNAPSHOT_NAMES)
            }
        }
    }
}
