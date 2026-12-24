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

use super::*;
use mlxcel_core::cache::POOL_SLAB_BLOCKS;

fn request(g: &[PagedLayerGeometry]) -> WorkerPlanRequest<'_> {
    WorkerPlanRequest {
        model_path: std::path::Path::new("."),
        geometry: g,
        block_size: 32,
        batch: 4,
        per_slot_ctx: 32768,
        retained_rows: 7,
        prefill_piece: 2048,
        sliding_extra_rows: 12,
        profile_tokens: 2048,
        pool_one_byte: false,
        kv_cache_budget_bytes: None,
    }
}

#[test]
fn rocm_slabs_only_opt_in_and_override_takes_precedence() {
    let on = |backend, directive, forced, switch| enabled(backend, Some(directive), forced, switch);
    use GpuBackendKind::{Cuda, Metal, Rocm};
    use PagedBudgetDirective::{Auto, Bytes, Disabled};
    assert!(on(Rocm, Auto, false, Some("1")));
    assert!(on(Rocm, Bytes(4096), false, Some("1")));
    assert!(!on(Rocm, Auto, false, None));
    assert!(!on(Rocm, Auto, false, Some("0")));
    assert!(!on(Rocm, Auto, true, Some("1")));
    assert!(!on(Rocm, Disabled, false, Some("1")));
    for backend in [Cuda, Metal] {
        assert!(!on(backend, Auto, false, Some("1")));
    }
}

#[test]
fn rocm_slabs_unified_inferred_context_is_split_only_once() {
    for batch in [1, 4, 8] {
        assert_eq!(context(None, Some(131072), true, batch), 131072 / batch);
        assert_eq!(context(None, Some(131072), false, batch), 131072);
        assert_eq!(context(Some(8192), Some(131072), true, batch), 8192);
    }
    assert_eq!(context(None, Some(4097), true, 4), 1025);
    assert_eq!(context(None, None, true, 4), 8192);
}

#[test]
fn rocm_slabs_headroom_and_unknown_memory() {
    let device = Capacity {
        total: 10000,
        free: 6000,
        transient: 700,
        workspace: 300,
        uma: true,
    };
    assert_eq!(device.pool_limit(), Some(2500));
    assert_eq!(
        Capacity {
            uma: false,
            ..device
        }
        .pool_limit(),
        Some(4000)
    );
    for free in [0, 10001] {
        assert_eq!(Capacity { free, ..device }.pool_limit(), None);
    }
    assert_eq!(
        Capacity {
            free: 3000,
            ..device
        }
        .pool_limit(),
        Some(0)
    );
}

#[test]
fn rocm_slabs_preserve_pins_window_and_rewind_when_full_context_is_clamped() {
    let geometry = [
        PagedLayerGeometry::full(2, 128),
        PagedLayerGeometry::sliding(1024, 2, 128),
        PagedLayerGeometry::no_storage(),
    ];
    let r = request(&geometry);
    let mean = 32 * 2 * 128 * 2 * 2;
    let full = fit(r, u64::MAX, 100_000, mean).unwrap();
    let window = 4 * (96 + est::SLIDING_SLAB_EXTRA_BLOCKS) + 7 + 12;
    assert_eq!(full.slabs, [4103, window, POOL_SLAB_BLOCKS]);
    assert_eq!(full.ctx, 32768);
    let available = 1024 + 7 + window;
    for (limit, blocks) in [
        (u64::MAX, available),
        (mean * available as u64 + 1, 100_000),
    ] {
        let plan = fit(r, limit, blocks, mean).unwrap();
        assert_eq!(plan.ctx, 8192);
        assert_eq!(plan.slabs, [1031, window, POOL_SLAB_BLOCKS]);
        assert_eq!(plan.allocated, plan.cap);
        assert_eq!(plan.blocks, available);
        assert!(plan.allocated < plan.requested);
    }
    let fp8 = fit(
        WorkerPlanRequest {
            pool_one_byte: true,
            ..r
        },
        u64::MAX,
        100_000,
        mean / 2,
    )
    .unwrap();
    assert_eq!(full.allocated, fp8.allocated * 2);
}

#[test]
fn rocm_slabs_dense_ring_is_charged_at_two_bytes_even_for_one_byte_pool() {
    let geometry = [
        PagedLayerGeometry::full(1, 32),
        PagedLayerGeometry::sliding(1024, 1, 32).outside_pool(),
    ];
    let r = WorkerPlanRequest {
        pool_one_byte: true,
        ..request(&geometry)
    };
    let mean = 32 * 32 * 2;
    let plan = fit(r, u64::MAX, 5000, mean).unwrap();
    assert_eq!(plan.blocks, 5000 - 4 * 1024 * 32 * 2 * 2 / mean as usize);
    assert_eq!(plan.slabs[1], POOL_SLAB_BLOCKS);
}

#[test]
fn rocm_slabs_refuse_impossible_floor_and_overflow() {
    let g = [PagedLayerGeometry::full(1, 32)];
    let r = request(&g);
    assert!(fit(r, 0, 100, 4096).is_err());
    assert!(fit(r, u64::MAX, 0, 4096).is_err());
    assert!(fit(r, u64::MAX, POOL_SLAB_BLOCKS - 1, 4096).is_err());
    assert!(fit(r, u64::MAX, usize::MAX, 4096).is_err());
    let huge = [PagedLayerGeometry::full(usize::MAX, usize::MAX)];
    assert!(fit(request(&huge), u64::MAX, 100, 4096).is_err());
}

#[test]
fn rocm_slabs_respect_block_count_even_when_full_layers_are_narrow() {
    let geometry = [
        PagedLayerGeometry::full(1, 32),
        PagedLayerGeometry::sliding(1024, 8, 32),
    ];
    let r = request(&geometry);
    let plan = fit(r, u64::MAX, 2048, 32 * 32 * 2 * 2 * 9 / 2).unwrap();
    assert!(plan.allocated < plan.cap);
    assert!(plan.slabs.iter().sum::<usize>() <= plan.blocks);
    assert!(plan.ctx < 32768);
    assert_eq!(
        plan.slabs[1],
        4 * (96 + est::SLIDING_SLAB_EXTRA_BLOCKS) + 7 + 12
    );
}
