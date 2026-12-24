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

//! Multi-block writes against the block-by-block path (#4374).

use cxx::UniquePtr;

use super::super::{PagedBlockId, PagedBlockPool, PagedKvDtype, PagedKvLayout};
use crate::ffi::{self, MlxArray};
use crate::{dtype, try_eval_all};

const BLOCK: i32 = 4;
const HEADS: i32 = 2;
const DIM: i32 = 3;

fn pool(slab_blocks: usize, kv_dtype: PagedKvDtype) -> PagedBlockPool {
    let layout = PagedKvLayout::uniform(1, BLOCK as usize, 64).unwrap();
    let mut pool = PagedBlockPool::new(layout);
    pool.set_slab_blocks(slab_blocks).unwrap();
    pool.set_kv_dtype(kv_dtype, None).unwrap();
    pool
}

/// `count` distinct blocks, `[count, BLOCK, HEADS, DIM]` in f16.
fn blocks(count: usize, salt: usize) -> UniquePtr<MlxArray> {
    let len = count * (BLOCK * HEADS * DIM) as usize;
    let values: Vec<f32> = (0..len)
        .map(|i| ((salt * 131 + i) % 509) as f32 * 0.25)
        .collect();
    let shape = [count as i32, BLOCK, HEADS, DIM];
    ffi::astype(&ffi::from_slice_f32(&values, &shape), dtype::FLOAT16)
}

fn acquire(pool: &mut PagedBlockPool, count: usize) -> Vec<PagedBlockId> {
    (0..count).map(|_| pool.acquire_block(0).unwrap()).collect()
}

fn write_one_by_one(pool: &mut PagedBlockPool, ids: &[PagedBlockId], k: &MlxArray, v: &MlxArray) {
    for (&id, i) in ids.iter().zip(0..) {
        let block = |a: &MlxArray| {
            let row = ffi::slice(a, &[i, 0, 0, 0], &[i + 1, BLOCK, HEADS, DIM]);
            ffi::reshape(&row, &[BLOCK, HEADS, DIM])
        };
        pool.write_block(id, 0, 0, &block(k), &block(v)).unwrap();
    }
}

fn contents(pool: &PagedBlockPool, ids: &[PagedBlockId]) -> Vec<(Vec<u8>, Vec<u8>)> {
    let bytes = |a: &MlxArray| ffi::array_to_raw_bytes(&ffi::contiguous(a, false));
    ids.iter()
        .map(|&id| {
            let (k, v) = pool.read_block_contents(id, 0).unwrap();
            (bytes(&k), bytes(&v))
        })
        .collect()
}

/// Every layout of free rows gives the bytes of the block-by-block path, leaves
/// the other blocks alone, and takes one write per run of rows.
#[test]
fn runs_store_what_single_blocks_store() {
    // (slab size, filler blocks freed in this order, new blocks, writes)
    let cases: [(&str, usize, &[usize], usize, usize); 7] = [
        ("fresh rows", 32, &[], 6, 1),
        ("one block", 32, &[], 1, 1),
        ("a released sequence", 32, &[0, 1, 2, 3], 4, 1),
        ("fragmented rows, then fresh ones", 32, &[6, 1, 3, 2], 7, 3),
        ("every other row", 32, &[0, 2, 4, 6], 4, 4),
        ("across slabs", 3, &[], 8, 4),
        ("recycled rows across slabs", 3, &[1, 2, 3, 4], 6, 4),
    ];
    for (name, slab, freed, count, writes) in cases {
        for kv_dtype in [PagedKvDtype::Native, PagedKvDtype::Fp8E4m3] {
            for encoded in [false, true] {
                let stored = |a: UniquePtr<MlxArray>| {
                    if encoded && kv_dtype == PagedKvDtype::Fp8E4m3 {
                        ffi::to_fp8(&a)
                    } else {
                        a
                    }
                };
                let (k, v) = (stored(blocks(count, 7)), stored(blocks(count, 90)));
                let build = |runs: bool| {
                    let mut pool = pool(slab, kv_dtype);
                    let filler = acquire(&mut pool, 8);
                    write_one_by_one(&mut pool, &filler, &blocks(8, 1), &blocks(8, 2));
                    for &i in freed {
                        pool.release_block(filler[i]).unwrap();
                    }
                    let mut kept: Vec<_> = (0..8)
                        .filter(|i| !freed.contains(i))
                        .map(|i| filler[i])
                        .collect();
                    let ids = acquire(&mut pool, count);
                    if runs {
                        assert_eq!(pool.write_blocks(&ids, 0, &k, &v), Ok(writes), "{name}");
                    } else {
                        write_one_by_one(&mut pool, &ids, &k, &v);
                    }
                    kept.extend(ids);
                    contents(&pool, &kept)
                };
                assert_eq!(build(true), build(false), "{name} {kv_dtype:?} {encoded}");
            }
        }
    }
}

/// A run that covers a slab makes MLX return the source itself. The slab must
/// still take later writes, of a block and of a run.
#[test]
fn a_run_over_a_whole_slab_leaves_a_writable_slab() {
    let mut pool = pool(4, PagedKvDtype::Native);
    let ids = acquire(&mut pool, 8);
    let writes = pool.write_blocks(&ids, 0, &blocks(8, 1), &blocks(8, 2));
    assert_eq!(writes, Ok(2));
    pool.try_eval_layers(0..=0).unwrap();
    write_one_by_one(&mut pool, &ids[1..2], &blocks(1, 3), &blocks(1, 4));
    pool.write_blocks(&ids[5..7], 0, &blocks(2, 5), &blocks(2, 6))
        .unwrap();
    let got = contents(&pool, &ids);
    let mut expect = self::pool(4, PagedKvDtype::Native);
    let ids = acquire(&mut expect, 8);
    write_one_by_one(&mut expect, &ids, &blocks(8, 1), &blocks(8, 2));
    write_one_by_one(&mut expect, &ids[1..2], &blocks(1, 3), &blocks(1, 4));
    write_one_by_one(&mut expect, &ids[5..7], &blocks(2, 5), &blocks(2, 6));
    assert_eq!(got, contents(&expect, &ids));

    // Nor may the slab become a view of a source with another memory order.
    let mut pool = self::pool(4, PagedKvDtype::Native);
    let ids = acquire(&mut pool, 4);
    let plain = blocks(4, 7);
    let turned = ffi::contiguous(&ffi::swap_axes(&plain, 1, 2), false);
    let turned = ffi::swap_axes(&turned, 1, 2);
    pool.write_blocks(&ids, 0, &turned, &turned).unwrap();
    pool.try_eval_layers(0..=0).unwrap();
    let slab = &pool.pool_k[0][0];
    assert_eq!(ffi::array_strides(slab), ffi::array_strides(&plain));
}

#[test]
fn mismatched_blocks_are_refused() {
    let mut pool = pool(8, PagedKvDtype::Native);
    let ids = acquire(&mut pool, 2);
    let good = blocks(2, 1);
    let short = ffi::slice(&good, &[0, 0, 0, 0], &[2, BLOCK - 1, HEADS, DIM]);
    let wide = ffi::astype(&good, dtype::FLOAT32);
    let flat = ffi::reshape(&good, &[2 * BLOCK, HEADS, DIM]);
    for (k, v) in [
        (&short, &short),
        (&flat, &flat),
        (&good, &wide),
        (&good, &short),
        (&blocks(3, 1), &blocks(3, 1)),
    ] {
        assert!(pool.write_blocks(&ids, 0, k, v).is_err());
    }
    assert!(pool.write_blocks(&[], 0, &good, &good).is_err());
    assert!(
        pool.write_blocks(
            &[PagedBlockId::from_raw(99)],
            0,
            &blocks(1, 1),
            &blocks(1, 1)
        )
        .is_err()
    );
    assert_eq!(pool.slab_count(0), 0, "a refused write allocates nothing");
    pool.write_blocks(&ids, 0, &good, &good).unwrap();
    assert!(pool.write_blocks(&ids, 0, &wide, &wide).is_err());
}

/// Work that keeps the GPU busy for a while and then reads the slab, as a
/// decode step does.
fn slow_read(slab: &MlxArray) -> UniquePtr<MlxArray> {
    let mut m = ffi::full_f32(&[1024, 1024], 1.0 / 1024.0, dtype::FLOAT32);
    for _ in 0..60 {
        m = ffi::matmul(&m, &m);
    }
    let zero = ffi::multiply(
        &ffi::slice(&m, &[0, 0], &[1, 1]),
        &ffi::full_f32(&[1], 0.0, dtype::FLOAT32),
    );
    let zero = ffi::reshape(&ffi::astype(&zero, dtype::FLOAT16), &[1, 1, 1, 1]);
    ffi::add(slab, &zero)
}

/// A step that is in flight, or not even submitted, reads the rows of a finished
/// sequence as they were, although the write reuses them.
#[test]
fn pending_readers_keep_the_values_of_reused_rows() {
    let mut pool = pool(16, PagedKvDtype::Native);
    let old = acquire(&mut pool, 8);
    pool.write_blocks(&old, 0, &blocks(8, 1), &blocks(8, 2))
        .unwrap();
    pool.try_eval_layers(0..=0).unwrap();
    let before = contents(&pool, &old);
    let read = |pool: &PagedBlockPool, submit: bool| -> Vec<_> {
        let (k, v) = pool.single_slab_tensors(0).unwrap();
        let read = [slow_read(k), slow_read(v)];
        if submit {
            ffi::async_eval_pair(&read[0], &read[1]);
        }
        read.into()
    };
    let submitted = read(&pool, true);
    let unevaluated = read(&pool, false);
    for id in old.iter().rev() {
        pool.release_block(*id).unwrap();
    }
    let new = acquire(&mut pool, 8);
    let writes = pool.write_blocks(&new, 0, &blocks(8, 5), &blocks(8, 6));
    assert_eq!(writes, Ok(1));
    pool.try_eval_layers(0..=0).unwrap();
    assert_ne!(contents(&pool, &new), before);
    for read in [submitted, unevaluated] {
        try_eval_all(&[&read[0], &read[1]]).unwrap();
        let rows: Vec<_> = (0..8)
            .map(|i| {
                let row = |a: &MlxArray| {
                    let row = ffi::slice(a, &[i, 0, 0, 0], &[i + 1, BLOCK, HEADS, DIM]);
                    ffi::array_to_raw_bytes(&ffi::contiguous(&row, false))
                };
                (row(&read[0]), row(&read[1]))
            })
            .collect();
        assert_eq!(rows, before);
    }
}

/// The evaluation waits for a step in flight, which then no longer holds the
/// slab: the write needs no copy of it.
#[test]
fn a_step_in_flight_costs_no_copy_of_the_slab() {
    if !ffi::default_device_is_gpu() {
        return;
    }
    let mut pool = pool(16, PagedKvDtype::Native);
    let ids = acquire(&mut pool, 8);
    pool.write_blocks(&ids[..4], 0, &blocks(4, 1), &blocks(4, 2))
        .unwrap();
    pool.try_eval_layers(0..=0).unwrap();
    let address = |pool: &PagedBlockPool| {
        let (k, v) = pool.single_slab_tensors(0).unwrap();
        (ffi::array_data_address(k), ffi::array_data_address(v))
    };
    let before = address(&pool);
    {
        let (k, v) = pool.single_slab_tensors(0).unwrap();
        let (k, v) = (slow_read(k), slow_read(v));
        ffi::async_eval_pair(&k, &v);
    }
    pool.write_blocks(&ids[4..], 0, &blocks(4, 3), &blocks(4, 4))
        .unwrap();
    pool.try_eval_layers(0..=0).unwrap();
    assert_eq!(address(&pool), before);
}
