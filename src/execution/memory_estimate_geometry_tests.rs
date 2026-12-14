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

//! Per-layer paged KV geometry sizing (issue #3664).

use super::*;
use mlxcel_core::cache::PagedLayerGeometry;

struct EnvRestore {
    key: &'static str,
    previous: Option<String>,
}

impl EnvRestore {
    fn set(key: &'static str, value: &str) -> Self {
        let previous = std::env::var(key).ok();
        // SAFETY: callers hold crate::test_support::env_lock() while this
        // guard is alive, serializing process-global environment mutation.
        unsafe { std::env::set_var(key, value) };
        Self { key, previous }
    }

    fn unset(key: &'static str) -> Self {
        let previous = std::env::var(key).ok();
        // SAFETY: as for `set`.
        unsafe { std::env::remove_var(key) };
        Self { key, previous }
    }
}

impl Drop for EnvRestore {
    fn drop(&mut self) {
        // SAFETY: the creating test holds crate::test_support::env_lock()
        // until after this guard is dropped.
        unsafe {
            match &self.previous {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

const BLOCK: usize = 32;
const BATCH: u64 = 32;
const CTX: u64 = 8192;

/// Gemma 4 31B: 60 layers, every sixth one full attention (4 KV heads x 512),
/// the rest sliding (window 1024, 16 KV heads x 256).
fn gemma4_31b(paged_sliding: bool) -> Vec<PagedLayerGeometry> {
    (0..60)
        .map(|i| {
            if i % 6 == 5 {
                PagedLayerGeometry::full(4, 512)
            } else {
                let layer = PagedLayerGeometry::sliding(1024, 16, 256);
                if paged_sliding {
                    layer
                } else {
                    layer.outside_pool()
                }
            }
        })
        .collect()
}

fn write_llama_config(dir: &Path) {
    let cfg = serde_json::json!({
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "vocab_size": 32000,
        "intermediate_size": 11008,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string(&cfg).unwrap(),
    )
    .unwrap();
}

#[test]
fn gemma4_31b_slabs_follow_each_layer_kind() {
    let geometry = gemma4_31b(true);
    let slabs = planned_layer_slab_blocks(&geometry, BLOCK, BATCH, CTX, 0, 0, 0);
    for (layer, rows) in geometry.iter().zip(&slabs) {
        match layer.kind {
            PagedLayerKind::Sliding { .. } => assert_eq!(*rows, (32 + 3) * 32),
            PagedLayerKind::Full => assert_eq!(*rows, 256 * 32),
            PagedLayerKind::NoStorage => unreachable!(),
        }
    }
    // Hand calculation: 50 sliding layers x 32 sequences x (1024 + 96) tokens
    // x 16 KiB per token-layer, plus 10 full layers x 32 x 8192 tokens x
    // 8 KiB (K and V both stored: 4 heads x 512 x 2 bytes x 2). About 28.5 GB
    // + 21.5 GB, against the ~257 GB a uniform full-attention slab asked for.
    let hand = 50.0 * 32.0 * 1120.0 * 16384.0 + 10.0 * 32.0 * 8192.0 * 8192.0;
    let got = paged_slab_bytes(&geometry, &slabs, BLOCK, false) as f64;
    assert!((got - hand).abs() / hand < 0.01, "{got} vs {hand}");
    assert!(got < 60.0e9, "{got}");
    assert_eq!(
        describe_layer_slabs(Some(&geometry), &slabs),
        "50 sliding layers x 1120 blocks, 10 full layers x 8192 blocks"
    );
}

/// A sliding layer is written a whole prefill piece before its window trims
/// it. Sized for the window alone, 4 sequences prefilling 2048-token pieces
/// over a 1024 window spilled into a second slab on a B200 and decode left
/// the fused paged kernels (30 ms per token against 7).
#[test]
fn sliding_slabs_hold_the_window_plus_a_prefill_piece() {
    let geometry = gemma4_31b(true);
    let piece = 2048;
    let slabs = planned_layer_slab_blocks(&geometry, BLOCK, 4, CTX, 0, piece, 0);
    let window_only = planned_layer_slab_blocks(&geometry, BLOCK, 4, CTX, 0, 0, 0);
    for ((layer, rows), before) in geometry.iter().zip(&slabs).zip(&window_only) {
        match layer.kind {
            PagedLayerKind::Sliding { window } => {
                assert_eq!(*rows, ((window + piece) / BLOCK + 3) * 4);
                assert!(*rows * BLOCK >= 4 * (window + piece));
                assert!(*before * BLOCK < 4 * (window + piece));
            }
            PagedLayerKind::Full => assert_eq!(rows, before),
            PagedLayerKind::NoStorage => unreachable!(),
        }
    }
    // A context shorter than window + piece bounds the slab by the context.
    let short = planned_layer_slab_blocks(&geometry, BLOCK, 4, 1536, 0, piece, 0);
    assert_eq!(short[0], (1536 / BLOCK + 3) * 4);
}

#[test]
fn ring_sliding_layers_are_reserved_outside_the_pool() {
    // `MLXCEL_PAGED_SLIDING=0`: sliding layers live in dense ring caches.
    let geometry = gemma4_31b(false);
    let slabs = planned_layer_slab_blocks(&geometry, BLOCK, BATCH, CTX, 0, 0, 0);
    let pool = paged_slab_bytes(&geometry, &slabs, BLOCK, false);
    assert_eq!(pool, 10 * 32 * 8192 * 8192);
    assert_eq!(
        dense_layer_kv_bytes(&geometry, BATCH, CTX, false),
        50 * 32 * 1024 * 16384
    );
    // The per-block cost is that of the pooled (full) layers only.
    let tmp = tempfile::tempdir().unwrap();
    assert_eq!(
        paged_block_bytes_with_geometry(tmp.path(), 60, BLOCK, false, Some(&geometry)),
        Some(32 * 8192)
    );
    assert_eq!(
        describe_layer_slabs(Some(&geometry), &slabs),
        "10 full layers x 8192 blocks, 50 dense (outside the pool) layers"
    );
}

#[test]
fn gemma4_per_block_cost_counts_the_sliding_layers() {
    let tmp = tempfile::tempdir().unwrap();
    let geometry = gemma4_31b(true);
    // (50 x 16 KiB + 10 x 8 KiB) per token over 60 layers, x 32 tokens.
    let expected = (50 * 16384 + 10 * 8192) * 32 / 60;
    assert_eq!(
        paged_block_bytes_with_geometry(tmp.path(), 60, BLOCK, false, Some(&geometry)),
        Some(expected)
    );
    // An explicit budget divides by that cost.
    let budget = resolve_paged_block_budget_with_geometry(
        tmp.path(),
        60,
        BLOCK,
        BATCH,
        false,
        PagedBudgetDirective::Bytes(expected * 1000),
        Some(&geometry),
    );
    assert_eq!(budget, Some(1000));
}

#[test]
fn prompt_cache_rows_are_added_to_every_pooled_layer() {
    let geometry = gemma4_31b(true);
    let row: u64 = (50 * 16384 + 10 * 8192) * 32;
    let retained = prompt_cache_retained_rows(&geometry, BLOCK, false, 10 * row + 5);
    assert_eq!(retained, 10);
    let slabs = planned_layer_slab_blocks(&geometry, BLOCK, BATCH, CTX, retained, 0, 0);
    assert_eq!(slabs[0], 1120 + 10);
    assert_eq!(slabs[5], 8192 + 10);
}

/// With the prompt cache on, a live sequence keeps the sliding blocks that
/// leave its window pinned for donation, up to the store's capacity across
/// the open sequences. Unplanned, those pins pushed a sliding layer into a
/// second slab once a few long prompts had run (B200, Gemma 4 31B, 4096-token
/// prompts at 4 concurrent requests).
#[test]
fn sliding_slabs_hold_the_blocks_live_sequences_pin_for_the_prompt_cache() {
    let geometry = gemma4_31b(true);
    let capacity: u64 = 2 << 30;
    let live = prompt_cache_live_retired_rows(&geometry, BLOCK, false, capacity);
    // 50 sliding layers x 32 tokens x 16 KiB per token-layer = 25 MiB a row.
    assert_eq!(live, (capacity / (50 * 32 * 16384)) as usize);
    assert!(live > prompt_cache_retained_rows(&geometry, BLOCK, false, capacity));
    let slabs = planned_layer_slab_blocks(&geometry, BLOCK, BATCH, CTX, 0, 0, live);
    assert_eq!(slabs[0], 1120 + live);
    assert_eq!(slabs[5], 8192, "full layers retire nothing");
    assert_eq!(
        prompt_cache_live_retired_rows(&geometry, BLOCK, false, 0),
        0
    );
    assert_eq!(
        prompt_cache_live_retired_rows(&gemma4_31b(false), BLOCK, false, capacity),
        0
    );
}

#[test]
fn slabs_are_scaled_down_to_the_block_budget() {
    let _env = crate::test_support::env_lock::env_lock();
    let _unset = EnvRestore::unset(PAGED_SLAB_BLOCKS_ENV);
    let tmp = tempfile::tempdir().unwrap();
    let geometry = gemma4_31b(true);
    let per_block =
        paged_block_bytes_with_geometry(tmp.path(), 60, BLOCK, false, Some(&geometry)).unwrap();
    let want = paged_slab_bytes(
        &geometry,
        &planned_layer_slab_blocks(&geometry, BLOCK, BATCH, CTX, 0, 0, 0),
        BLOCK,
        false,
    );
    let half_budget = usize::try_from(want / 2 / per_block).unwrap();
    let slabs = resolve_paged_layer_slab_blocks(
        tmp.path(),
        60,
        BLOCK,
        BATCH,
        CTX,
        false,
        Some(half_budget),
        Some(&geometry),
        0,
        0,
        0,
    )
    .unwrap();
    let got = paged_slab_bytes(&geometry, &slabs, BLOCK, false);
    assert!(got <= want / 2 + per_block, "{got} > {}", want / 2);
    // Half the bytes is less than the sliding slabs alone (28.5 of 50 GB), so
    // every layer shrinks together.
    assert!(slabs[5] < 8192 && slabs[0] < 1120);
    let sliding_only: Vec<usize> = geometry
        .iter()
        .zip(&planned_layer_slab_blocks(
            &geometry, BLOCK, BATCH, CTX, 0, 0, 0,
        ))
        .map(|(layer, rows)| match layer.kind {
            PagedLayerKind::Full => 0,
            _ => *rows,
        })
        .collect();
    // A budget the sliding slabs fit in takes the rows from the full layers
    // only: a sliding layer below its window spills into a second slab
    // whatever the context, a full layer just holds less context.
    let sliding_bytes = paged_slab_bytes(&geometry, &sliding_only, BLOCK, false);
    let budget = usize::try_from((sliding_bytes + (want - sliding_bytes) / 2) / per_block).unwrap();
    let slabs = resolve_paged_layer_slab_blocks(
        tmp.path(),
        60,
        BLOCK,
        BATCH,
        CTX,
        false,
        Some(budget),
        Some(&geometry),
        0,
        0,
        0,
    )
    .unwrap();
    assert_eq!(slabs[0], 1120);
    assert!(slabs[5] < 8192 && slabs[5] >= 8192 / 2 - 1, "{}", slabs[5]);
    assert!(paged_slab_bytes(&geometry, &slabs, BLOCK, false) <= budget as u64 * per_block);
}

/// A model without geometry (`None`) keeps the pre-#3664 block budget and
/// slab size, pinned on the Llama-shaped fixture the older tests use.
#[test]
fn no_geometry_keeps_the_uniform_budget_and_slab() {
    let _env = crate::test_support::env_lock::env_lock();
    let _unset = EnvRestore::unset(PAGED_SLAB_BLOCKS_ENV);
    let tmp = tempfile::tempdir().unwrap();
    write_llama_config(tmp.path());
    assert_eq!(
        paged_block_bytes_with_geometry(tmp.path(), 32, 32, false, None),
        Some(131_072)
    );
    let workspace = paged_v2_workspace_reserve_bytes(tmp.path(), 32, 1);
    assert_eq!(
        resolve_paged_block_budget_with_geometry(
            tmp.path(),
            32,
            32,
            1,
            false,
            PagedBudgetDirective::Bytes((131_072 * 100u64).saturating_add(workspace)),
            None,
        ),
        Some(100)
    );
    assert_eq!(
        resolve_paged_layer_slab_blocks(tmp.path(), 32, 32, 4, 8192, false, None, None, 0, 0, 0),
        Some(vec![8192 / 32 * 4; 32])
    );
    // A benchmark override still applies uniformly even with geometry.
    let _set = EnvRestore::set(PAGED_SLAB_BLOCKS_ENV, "64");
    assert_eq!(
        resolve_paged_layer_slab_blocks(
            tmp.path(),
            60,
            32,
            32,
            8192,
            false,
            None,
            Some(&gemma4_31b(true)),
            0,
            0,
            0
        ),
        Some(vec![64; 60])
    );
}

/// An FP8 E4M3 pool (issue #3666) stores one byte per element: at the same
/// byte budget it holds twice the blocks, and the slabs and retained prompt
/// cache rows of the pooled layers cost half. The layers kept outside the
/// pool (dense rings) are planned at f16 whatever the pool stores.
#[test]
fn fp8_pool_doubles_the_block_budget_at_the_same_bytes() {
    let tmp = tempfile::tempdir().unwrap();
    let geometry = gemma4_31b(true);
    let f16 =
        paged_block_bytes_with_geometry(tmp.path(), 60, BLOCK, false, Some(&geometry)).unwrap();
    let fp8 =
        paged_block_bytes_with_geometry(tmp.path(), 60, BLOCK, true, Some(&geometry)).unwrap();
    // The per-block mean over 60 layers truncates, so allow one byte.
    assert!(f16.abs_diff(fp8 * 2) <= 1, "{fp8} x 2 vs {f16}");
    let budget = |one_byte| {
        resolve_paged_block_budget_with_geometry(
            tmp.path(),
            60,
            BLOCK,
            BATCH,
            one_byte,
            PagedBudgetDirective::Bytes(f16 * 1000),
            Some(&geometry),
        )
    };
    assert_eq!(budget(false), Some(1000));
    assert_eq!(budget(true), Some(2000));

    let slabs = planned_layer_slab_blocks(&geometry, BLOCK, BATCH, CTX, 0, 0, 0);
    assert_eq!(
        paged_slab_bytes(&geometry, &slabs, BLOCK, true) * 2,
        paged_slab_bytes(&geometry, &slabs, BLOCK, false)
    );
    let row: u64 = (50 * 16384 + 10 * 8192) * 32;
    assert_eq!(
        prompt_cache_retained_rows(&geometry, BLOCK, true, 10 * row),
        20
    );
}

/// Prefill is reserved once per step: the most one step writes (pieces from
/// up to `max_batch_prefill` sequences, capped by the cohort token cap, never
/// below one piece) for two steps, plus a straddled block per writer.
#[test]
fn prefill_step_rows_cover_two_steps_of_the_largest_prefill() {
    // Padded cohort: 64 rows capped at 16384 tokens.
    assert_eq!(
        prefill_step_rows(2048, 64, Some(16384), 64, 32),
        (512 + 64) * 2
    );
    // Plain batched prefill: 4 pieces of 2048.
    assert_eq!(prefill_step_rows(2048, 4, None, 64, 32), (256 + 4) * 2);
    // One slot writes one piece.
    assert_eq!(prefill_step_rows(2048, 4, None, 1, 32), (64 + 1) * 2);
    // A cap below one piece still leaves room for the piece.
    assert_eq!(prefill_step_rows(2048, 4, Some(512), 4, 32), (64 + 4) * 2);
}

/// 64 slots with the once-per-step reserve: the sliding slab is the windows
/// plus one reserve, less than half of the 7223 blocks a per-sequence piece
/// gave on a B200 (Gemma 4 31B), which left the full layers 620k tokens.
#[test]
fn sixty_four_slots_reserve_prefill_once_not_per_sequence() {
    let geometry = gemma4_31b(true);
    let step = prefill_step_rows(2048, 64, Some(16384), 64, BLOCK);
    let slabs = planned_layer_slab_blocks(&geometry, BLOCK, 64, CTX, 0, 0, step);
    let per_seq_piece = planned_layer_slab_blocks(&geometry, BLOCK, 64, CTX, 0, 2048, step);
    assert_eq!(
        slabs[0],
        64 * (1024 / BLOCK + SLIDING_SLAB_EXTRA_BLOCKS) + step
    );
    assert!(slabs[0] * 2 < 7223, "{}", slabs[0]);
    assert!(per_seq_piece[0] > slabs[0] + 64 * 60);
    assert_eq!(slabs[5], per_seq_piece[5], "full layers are unaffected");
}
