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

//! DeepSeek-V4 over scheduler-owned composite layer state (issue #3329, ADR 0010).
//!
//! Each layer holds a rotating local KV cache (`Rotating`) and, depending on
//! `compress_ratios[layer]`, zero (`Local`), one (`Compressed`), or two
//! (`Sparse`) [`PoolingCache`]s stored as [`RecurrentState`] parts inside a
//! [`LayerState::Composite`]. A forward borrows the sequence's layer state as
//! a typed [`V4LayerCache`] slice through [`LentV4Caches`], moving handles out
//! and returning them on drop with no tensor copies.

use std::ops::{Deref, DerefMut};

use mlxcel_core::cache::{LayerState, LayerStateKind, RecurrentState};
use mlxcel_core::layers::RotatingKVCache;

use super::compress::{OverlapRows, PoolParts, PoolingCache};
use super::{OVERLAP_COMPRESS_RATIO, V4LayerCache};

/// Slot names of one [`PoolingCache`] stored in a [`RecurrentState`]. The last
/// two hold the carried [`OverlapRows`], which only ratio-4 pools have.
pub(crate) const POOL_SLOTS: [&str; 5] =
    ["buf_kv", "buf_gate", "pooled", "overlap_kv", "overlap_gate"];

/// The slots a pool of `ratio` declares, in snapshot order.
fn pool_slots(ratio: i32) -> &'static [&'static str] {
    if ratio == OVERLAP_COMPRESS_RATIO {
        &POOL_SLOTS
    } else {
        &POOL_SLOTS[..3]
    }
}

/// The [`LayerStateKind`] for one DeepSeek-V4 layer.
pub(crate) fn layer_kind(sliding_window: i32, ratio: i32) -> LayerStateKind {
    let local = LayerStateKind::sliding(sliding_window);
    if ratio == OVERLAP_COMPRESS_RATIO {
        LayerStateKind::composite([local, LayerStateKind::Recurrent, LayerStateKind::Recurrent])
    } else if ratio > 0 {
        LayerStateKind::composite([local, LayerStateKind::Recurrent])
    } else {
        local
    }
}

/// Build fresh scheduler-owned layer state for all layers.
pub(crate) fn make_layer_state(sliding_window: i32, compress_ratios: &[i32]) -> Vec<LayerState> {
    compress_ratios
        .iter()
        .map(|&ratio| {
            let local = LayerState::Rotating(RotatingKVCache::new(sliding_window));
            if ratio == OVERLAP_COMPRESS_RATIO {
                LayerState::Composite(vec![
                    local,
                    LayerState::Recurrent(RecurrentState::with_slots(pool_slots(ratio))),
                    LayerState::Recurrent(RecurrentState::with_slots(pool_slots(ratio))),
                ])
            } else if ratio > 0 {
                LayerState::Composite(vec![
                    local,
                    LayerState::Recurrent(RecurrentState::with_slots(pool_slots(ratio))),
                ])
            } else {
                local
            }
        })
        .collect()
}

/// Refuse a ratio-4 pool that holds pooled rows but not the window the next
/// row overlaps: state written before the cache carried it (#4601). Pooling
/// on from it would give the next row an empty prefix.
fn check_overlap(recurrent: &RecurrentState, ratio: i32) -> Result<(), String> {
    let has_rows = recurrent
        .get(POOL_SLOTS[2])
        .is_some_and(|pooled| mlxcel_core::array_shape(pooled)[1] > 0);
    let has_overlap = POOL_SLOTS[3..]
        .iter()
        .all(|slot| recurrent.get(slot).is_some());
    if ratio == OVERLAP_COMPRESS_RATIO && has_rows && !has_overlap {
        return Err(
            "pooled rows without the previous window they overlap; the state was saved by an \
             older version and cannot be continued"
                .to_string(),
        );
    }
    Ok(())
}

/// Move one pool out of its slots. `tokens` is the number of tokens the layer
/// has consumed, which fixes how many of them are still waiting for a full
/// window (a restored state carries the token count, not the remainder).
fn take_pool(recurrent: &mut RecurrentState, ratio: i32, tokens: i32) -> PoolingCache {
    let overlap = match (
        recurrent.take(POOL_SLOTS[3]),
        recurrent.take(POOL_SLOTS[4]),
    ) {
        (Some(kv), Some(gate)) => Some(OverlapRows { kv, gate }),
        _ => None,
    };
    PoolingCache::from_parts(
        ratio,
        PoolParts {
            buf_kv: recurrent.take(POOL_SLOTS[0]),
            buf_gate: recurrent.take(POOL_SLOTS[1]),
            pooled: recurrent.take(POOL_SLOTS[2]),
            overlap,
            remainder: tokens.rem_euclid(ratio),
        },
    )
}

fn return_pool(recurrent: &mut RecurrentState, pool: PoolingCache) {
    let parts = pool.into_parts();
    recurrent.put(POOL_SLOTS[0], parts.buf_kv);
    recurrent.put(POOL_SLOTS[1], parts.buf_gate);
    recurrent.put(POOL_SLOTS[2], parts.pooled);
    if let Some(OverlapRows { kv, gate }) = parts.overlap {
        recurrent.put(POOL_SLOTS[3], Some(kv));
        recurrent.put(POOL_SLOTS[4], Some(gate));
    }
    recurrent.offset = parts.remainder;
}

/// One sequence's layer state borrowed as [`V4LayerCache`]s for the duration
/// of a forward call. Dropping returns every handle to the pool's vector.
pub(crate) struct LentV4Caches<'a> {
    state: &'a mut [LayerState],
    caches: Vec<V4LayerCache>,
}

impl<'a> LentV4Caches<'a> {
    /// Validate and borrow `state`. Every layer is checked before any handle
    /// is moved, so a mismatch leaves `state` untouched.
    pub(crate) fn take(
        state: &'a mut [LayerState],
        sliding_window: i32,
        compress_ratios: &[i32],
    ) -> Result<Self, String> {
        if state.len() != compress_ratios.len() {
            return Err(format!(
                "DeepSeek V4 forward: {} layers of state, the model has {}",
                state.len(),
                compress_ratios.len()
            ));
        }
        for (layer_idx, (layer, &ratio)) in state.iter().zip(compress_ratios).enumerate() {
            let expected = layer_kind(sliding_window, ratio);
            if !layer.matches_kind(&expected) {
                return Err(format!(
                    "DeepSeek V4 forward: layer {layer_idx} holds {} storage, expected {expected:?}",
                    layer.storage_name()
                ));
            }
            if let LayerState::Composite(parts) = layer {
                for part in parts.iter().filter_map(LayerState::as_recurrent) {
                    check_overlap(part, ratio)
                        .map_err(|e| format!("DeepSeek V4 forward: layer {layer_idx}: {e}"))?;
                }
            }
        }

        let caches = state
            .iter_mut()
            .zip(compress_ratios)
            .map(|(layer, &ratio)| match layer {
                LayerState::Rotating(_) => {
                    let LayerState::Rotating(local) = std::mem::replace(layer, LayerState::Empty)
                    else {
                        unreachable!("checked above");
                    };
                    V4LayerCache {
                        local,
                        pool: None,
                        idx_pool: None,
                    }
                }
                LayerState::Composite(parts) => {
                    let LayerState::Rotating(local) =
                        std::mem::replace(&mut parts[0], LayerState::Empty)
                    else {
                        unreachable!("checked above");
                    };
                    let tokens = local.offset;
                    let pool = Some(take_pool(
                        parts[1].as_recurrent_mut().expect("checked above"),
                        ratio,
                        tokens,
                    ));
                    let idx_pool = if ratio == OVERLAP_COMPRESS_RATIO {
                        Some(take_pool(
                            parts[2].as_recurrent_mut().expect("checked above"),
                            ratio,
                            tokens,
                        ))
                    } else {
                        None
                    };
                    V4LayerCache {
                        local,
                        pool,
                        idx_pool,
                    }
                }
                _ => unreachable!("every layer was checked above"),
            })
            .collect();

        Ok(Self { state, caches })
    }

    pub(crate) fn take_vec(&mut self) -> Vec<V4LayerCache> {
        std::mem::take(&mut self.caches)
    }

    pub(crate) fn replace(&mut self, caches: Vec<V4LayerCache>) {
        debug_assert_eq!(caches.len(), self.state.len());
        self.caches = caches;
    }
}

impl Deref for LentV4Caches<'_> {
    type Target = [V4LayerCache];

    fn deref(&self) -> &[V4LayerCache] {
        &self.caches
    }
}

impl DerefMut for LentV4Caches<'_> {
    fn deref_mut(&mut self) -> &mut [V4LayerCache] {
        &mut self.caches
    }
}

impl Drop for LentV4Caches<'_> {
    fn drop(&mut self) {
        for (layer, cache) in self.state.iter_mut().zip(self.caches.drain(..)) {
            match layer {
                LayerState::Composite(parts) => {
                    parts[0] = LayerState::Rotating(cache.local);
                    if let Some(pool) = cache.pool
                        && let Some(rec) = parts.get_mut(1).and_then(LayerState::as_recurrent_mut)
                    {
                        return_pool(rec, pool);
                    }
                    if let Some(idx_pool) = cache.idx_pool
                        && let Some(rec) = parts.get_mut(2).and_then(LayerState::as_recurrent_mut)
                    {
                        return_pool(rec, idx_pool);
                    }
                }
                slot => {
                    *slot = LayerState::Rotating(cache.local);
                }
            }
        }
    }
}
