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

//! CUDA picks the one-query SDPA kernel and cuDNN graph from the K/V
//! allocation as well as the visible length (#4471). A speculative buffer
//! has extra rollback slots. Even a growing cache can differ when a verify
//! block grows it before the last row of the old allocation is decoded.

use crate::models::speculative_verify_attention::{attend_query_rows, attend_ring_rows};
use mlxcel_core::{MlxArray, UniquePtr, utils::slice_axis};

/// Both dense caches and unbuffered rings grow by this many slots on a
/// decode append. The first allocation can end at any prefill length.
const STEP: i32 = 256;

fn decode_capacity(initial: i32, visible: i32, window: i32) -> i32 {
    let extra = visible.saturating_sub(initial).max(0);
    let steps = extra / STEP + i32::from(extra % STEP != 0);
    let capacity = initial.saturating_add(steps.saturating_mul(STEP));
    if window > 0 {
        capacity.min(window)
    } else {
        capacity
    }
}

/// Build one prefix per allocation, shared across the rows it covers.
/// A full buffer must be compact too: cuDNN's padded path takes only a
/// strict prefix. Never widen a view beyond its backing allocation.
fn prefix(x: &MlxArray, end: i32, capacity: i32, actual: i32) -> UniquePtr<MlxArray> {
    let visible = slice_axis(x, 2, 0, end);
    if capacity == actual {
        return visible;
    }
    if capacity == end {
        return mlxcel_core::contiguous(&visible, false);
    }
    let padded = mlxcel_core::pad(&visible, &[0, 0, 0, 0, 0, capacity - end, 0, 0], 0.0);
    slice_axis(&padded, 2, 0, end)
}

/// Used by: Glimmer's unmasked CUDA verify, including a single-row step
/// on an armed cache. Wrapped rows already reduce over a full physical ring.
pub(super) fn attend(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    window: i32,
    cursor: Option<i32>,
    (initial, actual): (i32, i32),
) -> Option<UniquePtr<MlxArray>> {
    let count = mlxcel_core::array_shape(q)[2];
    let end = mlxcel_core::array_shape(k)[2];
    let past = end - count;
    if end < STEP || (window > 0 && (past >= window || cursor.is_none())) {
        return None;
    }
    if window == 0 && decode_capacity(initial, past + 1, window) == actual && end <= actual {
        // No growth boundary in this block. Keep the original views.
        return None;
    }
    let mut at = past;
    let mut parts = Vec::new();
    while at < end {
        if window > 0 && at == window {
            let rows = slice_axis(q, 2, at - past, count);
            parts.push(attend_ring_rows(
                &rows,
                k,
                v,
                scale,
                window,
                (cursor? + at - past).rem_euclid(window),
            ));
            break;
        }
        let capacity = decode_capacity(initial, at + 1, window);
        let stop = end.min(capacity);
        let rows = slice_axis(q, 2, at - past, stop - past);
        let keys = prefix(k, stop, capacity, actual);
        let values = prefix(v, stop, capacity, actual);
        parts.push(attend_query_rows(&rows, &keys, &values, None, scale, 0));
        at = stop;
    }
    if parts.len() == 1 {
        parts.pop()
    } else {
        let refs: Vec<&MlxArray> = parts.iter().map(|p| &**p).collect();
        Some(mlxcel_core::concatenate_many(&refs, 2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Comparing a row's logical shape alone misses the CUDA dispatch bug.
    // Use the real M=1 cache as the head-stride oracle on any host.
    #[test]
    fn verify_prefix_has_the_decode_stride_and_contents() {
        use mlxcel_core::{array_shape, array_strides, cache::RotatingKVCache, dtype, ones};
        let _lock = mlxcel_core::streams::lock_default_device();
        let _cpu = mlxcel_core::streams::DefaultDeviceGuard::cpu();
        let plane = |rows| ones(&[1, 2, rows, 8], dtype::FLOAT32);
        for prompt in [74, 256, 300, 509] {
            let mut ring = RotatingKVCache::new(512);
            ring.update_and_fetch(plane(prompt), plane(prompt));
            let initial = array_shape(ring.keys.as_ref().unwrap())[2];
            let mut armed = RotatingKVCache::new(512);
            armed.update_and_fetch(plane(prompt), plane(prompt));
            armed.enable_speculative_buffer(32).unwrap();
            let count = (512 - prompt).min(260);
            let (block, _) = armed.update_and_fetch(plane(count), plane(count));
            let actual = array_shape(armed.keys.as_ref().unwrap())[2];
            for end in prompt + 1..=prompt + count {
                let (reference, _) = ring.update_and_fetch(plane(1), plane(1));
                mlxcel_core::eval(&reference);
                if end < 256 || ![256, 257, 330, 331, 512, prompt + 1].contains(&end) {
                    continue;
                }
                let row = prefix(&block, end, decode_capacity(initial, end, 512), actual);
                mlxcel_core::eval(&row);
                assert_eq!(
                    &array_strides(&row)[1..],
                    &array_strides(&reference)[1..],
                    "{prompt}/{end}"
                );
                let bytes = |x| mlxcel_core::array_to_raw_bytes(&mlxcel_core::contiguous(x, false));
                assert_eq!(bytes(&row), bytes(&reference));
            }
        }
    }

    #[test]
    fn decode_capacity_follows_single_appends_even_across_rollbacks() {
        for initial in [1, 74, 256, 300, 512, 2048] {
            for window in [0, 2048] {
                let mut capacity = initial;
                for visible in initial..=2304 {
                    if visible > capacity {
                        capacity += 256;
                        if window > 0 {
                            capacity = capacity.min(window);
                        }
                    }
                    assert_eq!(decode_capacity(initial, visible, window), capacity);
                }
                assert_eq!(decode_capacity(initial, initial, window), initial);
            }
        }
    }
}
