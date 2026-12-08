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

//! `PagedBlockPool::write_decode_rows` against the per-row writer it replaces
//! (issue #3665).

use super::super::{PagedBlockPool, PagedKvDtype, PagedKvLayout, PagedSequenceState};
use super::DecodeRowsWrite;
use crate::dtype;
use crate::ffi;
use crate::ffi::MlxArray;
use cxx::UniquePtr;

const H: i32 = 2;
const D: i32 = 4;
const BLOCK: usize = 4;

fn pool() -> PagedBlockPool {
    let layout = PagedKvLayout::uniform(1, BLOCK, BLOCK * H as usize * D as usize * 4).unwrap();
    PagedBlockPool::new(layout)
}

/// `[1, H, n, D]` tokens whose every element encodes (seed, head, token, dim).
fn tokens(seed: f32, n: i32, dt: i32) -> UniquePtr<MlxArray> {
    let mut values = Vec::with_capacity((H * n * D) as usize);
    for h in 0..H {
        for t in 0..n {
            for d in 0..D {
                values.push(seed + h as f32 * 0.5 + t as f32 * 0.25 + d as f32 * 0.125);
            }
        }
    }
    ffi::astype(&ffi::from_slice_f32(&values, &[1, H, n, D]), dt)
}

/// The decode step's `[B, H, 1, D]` K as the attention path hands it over:
/// a transpose of the `[B, 1, H, D]` projection.
fn step(seeds: &[f32], dt: i32) -> UniquePtr<MlxArray> {
    let rows: Vec<UniquePtr<MlxArray>> = seeds
        .iter()
        .map(|&s| ffi::transpose_axes(&tokens(s, 1, dt), &[0, 2, 1, 3]))
        .collect();
    let refs: Vec<&MlxArray> = rows.iter().map(|r| &**r).collect();
    let stacked = crate::concatenate_many(&refs, 0);
    ffi::transpose_axes(&stacked, &[0, 2, 1, 3])
}

fn row(a: &MlxArray, b: i32) -> UniquePtr<MlxArray> {
    ffi::slice(a, &[b, 0, 0, 0], &[b + 1, i32::MAX, i32::MAX, i32::MAX])
}

fn bytes(a: &MlxArray) -> Vec<u8> {
    let a = ffi::contiguous(a, false);
    ffi::eval(&a);
    ffi::array_to_raw_bytes(&a)
}

/// Four sequences whose next tokens land in two existing blocks and one
/// fresh block, written for two steps through `write_decode_rows` on one pool
/// and through per-row `write_prefill` on another: every sequence gathers the
/// same K and V, and the pool slabs are identical.
fn batched_write_matches_per_row(dt: i32) -> Vec<DecodeRowsWrite> {
    batched_write_matches_per_row_in(dt, false)
}

/// [`batched_write_matches_per_row`] on two FP8 E4M3 pools: the batched write
/// encodes the float rows inside the scatter, the per-row write through
/// `to_fp8`, and the bytes must agree.
fn batched_write_matches_per_row_in(dt: i32, fp8: bool) -> Vec<DecodeRowsWrite> {
    let prompt_lens = [1, 2, 5, 4];
    let (mut a, mut b) = (pool(), pool());
    if fp8 {
        a.set_kv_dtype(PagedKvDtype::Fp8E4m3, None).unwrap();
        b.set_kv_dtype(PagedKvDtype::Fp8E4m3, None).unwrap();
    }
    let mut states_a: Vec<PagedSequenceState> = Vec::new();
    let mut states_b: Vec<PagedSequenceState> = Vec::new();
    for (i, &len) in prompt_lens.iter().enumerate() {
        let k = tokens(i as f32 * 10.0, len, dt);
        let v = tokens(i as f32 * 10.0 + 5.0, len, dt);
        let mut sa = PagedSequenceState::new(a.layout());
        let mut sb = PagedSequenceState::new(b.layout());
        a.write_prefill(&mut sa, 0, &k, &v).unwrap();
        b.write_prefill(&mut sb, 0, &k, &v).unwrap();
        states_a.push(sa);
        states_b.push(sb);
    }

    let mut summaries = Vec::new();
    for s in 0..2 {
        let seeds: Vec<f32> = (0..4).map(|i| 100.0 + s as f32 * 7.0 + i as f32).collect();
        let k = step(&seeds, dt);
        let v_seeds: Vec<f32> = seeds.iter().map(|x| x + 0.5).collect();
        let v = step(&v_seeds, dt);
        let mut refs: Vec<&mut PagedSequenceState> = states_a.iter_mut().collect();
        summaries.push(a.write_decode_rows(&mut refs, 0, &k, &v).unwrap());
        for (i, state) in states_b.iter_mut().enumerate() {
            b.write_prefill(state, 0, &row(&k, i as i32), &row(&v, i as i32))
                .unwrap();
        }
    }

    for (i, (sa, sb)) in states_a.iter().zip(&states_b).enumerate() {
        assert_eq!(
            sa.layer(0).unwrap().len,
            sb.layer(0).unwrap().len,
            "seq {i} length"
        );
        let (ka, va) = a.gather_visible(sa, 0).unwrap().unwrap();
        let (kb, vb) = b.gather_visible(sb, 0).unwrap().unwrap();
        assert_eq!(bytes(&ka), bytes(&kb), "seq {i} K");
        assert_eq!(bytes(&va), bytes(&vb), "seq {i} V");
    }
    let (pa, _) = a.single_slab_tensors(0).expect("one slab");
    let (pb, _) = b.single_slab_tensors(0).expect("one slab");
    assert_eq!(bytes(pa), bytes(pb), "pool slab");
    summaries
}

#[test]
fn write_decode_rows_matches_per_row_writes_f32() {
    let summaries = batched_write_matches_per_row(dtype::FLOAT32);
    check_routing(&summaries);
}

#[test]
fn write_decode_rows_encodes_fp8_as_the_per_row_write_does() {
    for dt in [dtype::BFLOAT16, dtype::FLOAT16, dtype::FLOAT32] {
        let summaries = batched_write_matches_per_row_in(dt, true);
        check_routing(&summaries);
    }
}

#[test]
fn write_decode_rows_matches_per_row_writes_f16() {
    let summaries = batched_write_matches_per_row(dtype::FLOAT16);
    check_routing(&summaries);
}

/// With the CUDA port the rows whose blocks already own a pool row go through
/// one write per side. At the first step sequence 3 (4 tokens) starts a fresh
/// block, which is written per row; at the second step that block owns its
/// row and all four rows take the batched write. Without the port every row
/// is per-row.
fn check_routing(summaries: &[DecodeRowsWrite]) {
    let inplace = ffi::inplace_scatter_rows_available() && crate::cache::kv_inplace_write_enabled();
    for (s, summary) in summaries.iter().enumerate() {
        assert_eq!(summary.batched_rows + summary.per_row, 4, "step {s}");
        if inplace {
            let batched = if s == 0 { 3 } else { 4 };
            assert_eq!(summary.batched_rows, batched, "step {s}: {summary:?}");
            assert_eq!(summary.batched_launches, 2, "step {s}: {summary:?}");
        } else {
            assert_eq!(summary.per_row, 4, "step {s}: {summary:?}");
        }
    }
}
