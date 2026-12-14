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
    let (pa, va) = a.single_slab_tensors(0).expect("one slab");
    let (pb, vb) = b.single_slab_tensors(0).expect("one slab");
    assert_eq!(bytes(pa), bytes(pb), "K pool slab");
    assert_eq!(bytes(va), bytes(vb), "V pool slab");
    summaries
}

#[test]
fn write_decode_rows_matches_per_row_writes_f32() {
    let summaries = batched_write_matches_per_row(dtype::FLOAT32);
    check_routing(&summaries, false);
}

#[test]
fn write_decode_rows_encodes_fp8_as_the_per_row_write_does() {
    for dt in [dtype::BFLOAT16, dtype::FLOAT16, dtype::FLOAT32] {
        let summaries = batched_write_matches_per_row_in(dt, true);
        check_routing(&summaries, false);
    }
}

#[test]
fn write_decode_rows_matches_per_row_writes_f16() {
    for dt in [dtype::FLOAT16, dtype::BFLOAT16] {
        let summaries = batched_write_matches_per_row(dt);
        check_routing(&summaries, super::hip_decode_scatter_enabled());
    }
}

/// With a scatter port the rows whose blocks already own a pool row go through
/// one write per side. At the first step sequence 3 (4 tokens) starts a fresh
/// block, which is written per row; at the second step that block owns its
/// row and all four rows take the batched write. Without the port every row
/// is per-row.
fn check_routing(summaries: &[DecodeRowsWrite], hip: bool) {
    let inplace = ffi::inplace_scatter_rows_available() && crate::cache::kv_inplace_write_enabled();
    for (s, summary) in summaries.iter().enumerate() {
        assert_eq!(summary.batched_rows + summary.per_row, 4, "step {s}");
        if inplace || hip {
            let batched = if s == 0 { 3 } else { 4 };
            assert_eq!(summary.batched_rows, batched, "step {s}: {summary:?}");
            assert_eq!(summary.batched_launches, 2, "step {s}: {summary:?}");
        } else {
            assert_eq!(summary.per_row, 4, "step {s}: {summary:?}");
        }
    }
}

/// A prefill that fills a whole slab in one run must leave the slab with
/// row-major storage of its own. MLX's `slice_update` returns the update
/// itself when it covers the whole array, which made the slab a transposed
/// view of the `[1, H, L, D]` prefill keys; the next in-place decode write
/// into that slab (a sliding layer reusing a retired row) then failed with
/// "the destination must be row-contiguous" once a Gemma 4 prompt passed the
/// window on a B200.
#[test]
fn a_prefill_that_fills_a_slab_leaves_it_row_major() {
    for dt in [dtype::FLOAT32, dtype::BFLOAT16] {
        // Two blocks per slab.
        let mut p = pool();
        p.set_layer_slab_blocks(&[2]).unwrap();
        // Five tokens take both blocks of slab 0 and size the pool, so the
        // next prefill takes the batched-run write.
        let mut first = PagedSequenceState::new(p.layout());
        p.write_prefill(&mut first, 0, &tokens(1.0, 5, dt), &tokens(2.0, 5, dt))
            .unwrap();
        // Eight tokens: one run over both blocks of slab 1, the whole slab.
        let mut second = PagedSequenceState::new(p.layout());
        let n = 2 * BLOCK as i32;
        p.write_prefill(&mut second, 0, &tokens(3.0, n, dt), &tokens(4.0, n, dt))
            .unwrap();
        assert_eq!(p.pool_k[0].len(), 2, "dtype {dt}: two slabs");
        for (name, slab) in [("K", &p.pool_k[0][1]), ("V", &p.pool_v[0][1])] {
            ffi::eval(slab);
            let shape = ffi::array_shape(slab);
            let mut expected = vec![1i64; shape.len()];
            for i in (0..shape.len() - 1).rev() {
                expected[i] = expected[i + 1] * shape[i + 1] as i64;
            }
            assert_eq!(
                ffi::array_strides(slab),
                expected,
                "dtype {dt}: {name} slab {shape:?} is not row-major"
            );
        }
        // The second sequence still reads back its own tokens.
        let (k, _) = p.gather_visible(&second, 0).unwrap().unwrap();
        assert_eq!(
            bytes(&k),
            bytes(&tokens(3.0, n, dt)),
            "dtype {dt}: K readback"
        );
    }
}

#[test]
fn hip_decode_donates_only_without_a_live_reader() {
    if !super::hip_decode_scatter_enabled() {
        return;
    }
    for dt in [dtype::FLOAT16, dtype::BFLOAT16] {
        let mut p = pool();
        let mut a = PagedSequenceState::new(p.layout());
        p.write_prefill(&mut a, 0, &tokens(1., 1, dt), &tokens(2., 1, dt))
            .unwrap();
        let address = |x: &MlxArray| {
            ffi::eval(x);
            let ptr = ffi::array_data_address(x);
            assert_ne!(ptr, 0);
            ptr
        };
        let k_before = address(&p.pool_k[0][0]);
        let v_before = address(&p.pool_v[0][0]);
        // Hold a view of K including the destination slot. V has no reader.
        let old_k = row(&p.pool_k[0][0], 0);
        let snapshot = bytes(&old_k);
        let result = p
            .write_decode_rows(&mut [&mut a], 0, &tokens(3., 1, dt), &tokens(4., 1, dt))
            .unwrap();
        assert_eq!(result.batched_rows, 1);
        assert_ne!(address(&p.pool_k[0][0]), k_before);
        assert_eq!(address(&p.pool_v[0][0]), v_before);
        assert_eq!(bytes(&old_k), snapshot);
    }
}

#[test]
fn hip_decode_rejects_stale_fork_and_preserves_retained_prefix_on_reuse() {
    if !super::hip_decode_scatter_enabled() {
        return;
    }
    let mut p = pool();
    let mut a = PagedSequenceState::new(p.layout());
    let dt = dtype::FLOAT16;
    let prefix = tokens(1., 2, dt);
    p.write_prefill(&mut a, 0, &prefix, &prefix).unwrap();
    let mut b = a.clone();
    let k = step(&[3., 5.], dt);
    let v = step(&[4., 6.], dt);
    assert!(
        p.write_decode_rows(&mut [&mut a, &mut b], 0, &k, &v)
            .is_err()
    );
    assert_eq!((a.layers[0].len, b.layers[0].len), (2, 2));
    p.retain_block(a.layers[0].block_ids[0]).unwrap();
    let result = p
        .write_decode_rows(&mut [&mut a, &mut b], 0, &k, &v)
        .unwrap();
    assert_eq!(result.per_row, 1);
    let (old_k, old_v) = p.gather_visible(&a, 0).unwrap().unwrap();
    p.release_sequence(&mut a).unwrap();
    p.write_prefill(&mut a, 0, &tokens(8., 2, dt), &tokens(9., 2, dt))
        .unwrap();
    p.rewind_tokens(&mut b, 0, 1).unwrap();
    let (bk, bv) = p.gather_visible(&b, 0).unwrap().unwrap();
    assert_eq!(bytes(&bk), bytes(&prefix));
    assert_eq!(bytes(&bv), bytes(&prefix));
    for (old, updates) in [(&old_k, &k), (&old_v, &v)] {
        let expected = crate::concatenate_many(&[&prefix, &row(updates, 0)], 2);
        assert_eq!(bytes(old), bytes(&expected));
    }
}
