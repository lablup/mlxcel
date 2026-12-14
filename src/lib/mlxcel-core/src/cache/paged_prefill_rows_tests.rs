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

//! `PagedBlockPool::write_prefill_rows` against the per-row `write_prefill`
//! it replaces for a cohort prefill.

use super::super::{PagedBlockPool, PagedKvDtype, PagedKvLayout, PagedSequenceState};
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

/// `[B, H, n, D]` tokens whose every element encodes (row, head, token, dim),
/// built as a projection transposed into the SDPA layout.
fn cohort(seed: f32, b: i32, n: i32, dt: i32) -> UniquePtr<MlxArray> {
    let mut values = Vec::with_capacity((b * n * H * D) as usize);
    for r in 0..b {
        for t in 0..n {
            for h in 0..H {
                for d in 0..D {
                    values.push(
                        seed + r as f32 * 3.0 + h as f32 * 0.5 + t as f32 * 0.25 + d as f32 * 0.125,
                    );
                }
            }
        }
    }
    let x = ffi::astype(&ffi::from_slice_f32(&values, &[b, n, H, D]), dt);
    ffi::transpose_axes(&x, &[0, 2, 1, 3])
}

fn row(a: &MlxArray, b: i32) -> UniquePtr<MlxArray> {
    ffi::slice(a, &[b, 0, 0, 0], &[b + 1, i32::MAX, i32::MAX, i32::MAX])
}

fn bytes(a: &MlxArray) -> Vec<u8> {
    let a = ffi::contiguous(a, false);
    ffi::eval(&a);
    ffi::array_to_raw_bytes(&a)
}

/// Three cold rows of `n` tokens (spanning partial and whole blocks), after
/// one earlier sequence already wrote and released rows, so the cohort draws
/// recycled rows as well as fresh ones. The batched write and per-row
/// `write_prefill` leave the same lengths, gathered K/V and slab bytes.
fn matches_per_row(dt: i32, fp8: bool, n: i32) {
    let (mut a, mut b) = (pool(), pool());
    if fp8 {
        a.set_kv_dtype(PagedKvDtype::Fp8E4m3, None).unwrap();
        b.set_kv_dtype(PagedKvDtype::Fp8E4m3, None).unwrap();
    }
    for p in [&mut a, &mut b] {
        let mut old = PagedSequenceState::new(p.layout());
        let k = row(&cohort(50.0, 1, 7, dt), 0);
        p.write_prefill(&mut old, 0, &k, &k).unwrap();
        p.release_sequence(&mut old).unwrap();
    }
    let k = cohort(0.0, 3, n, dt);
    let v = cohort(100.0, 3, n, dt);
    let mut states_a: Vec<PagedSequenceState> = (0..3)
        .map(|_| PagedSequenceState::new(a.layout()))
        .collect();
    let mut states_b: Vec<PagedSequenceState> = (0..3)
        .map(|_| PagedSequenceState::new(b.layout()))
        .collect();
    let mut refs: Vec<&mut PagedSequenceState> = states_a.iter_mut().collect();
    let batched = a.write_prefill_rows(&mut refs, 0, &k, &v).unwrap();
    let expected = if cfg!(feature = "rocm") {
        std::env::var("MLXCEL_PAGED_PREFILL_ROWS").as_deref() == Ok("1")
            && ffi::default_device_is_gpu()
            && !fp8
            && matches!(dt, dtype::FLOAT16 | dtype::BFLOAT16)
    } else {
        ffi::inplace_scatter_rows_available()
            && std::env::var("MLXCEL_PAGED_PREFILL_ROWS").as_deref() != Ok("0")
    };
    assert_eq!(batched, expected);
    if !batched {
        assert_eq!(states_a, states_b);
        assert_eq!(a.live_block_count(), b.live_block_count());
        assert!(a.prefill_pairs_cache.is_empty());
        return;
    }
    for (i, state) in states_b.iter_mut().enumerate() {
        b.write_prefill(state, 0, &row(&k, i as i32), &row(&v, i as i32))
            .unwrap();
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
    let (pa, qa) = a.single_slab_tensors(0).expect("one slab");
    let (pb, qb) = b.single_slab_tensors(0).expect("one slab");
    assert_eq!(bytes(pa), bytes(pb), "K slab");
    assert_eq!(bytes(qa), bytes(qb), "V slab");
}

#[test]
fn write_prefill_rows_matches_per_row_writes() {
    for n in [3, 4, 9] {
        matches_per_row(dtype::FLOAT32, false, n);
        matches_per_row(dtype::FLOAT16, false, n);
        matches_per_row(dtype::BFLOAT16, false, n);
    }
}

#[test]
fn write_prefill_rows_encodes_fp8_as_the_per_row_write_does() {
    for dt in [dtype::BFLOAT16, dtype::FLOAT16, dtype::FLOAT32] {
        for n in [3, 9] {
            matches_per_row(dt, true, n);
        }
    }
}

/// `scatter_rows` (and the in-place form) against one `slice_update` per pair,
/// at row widths that take the 16-byte kernels (32 and 64 elements) and one
/// that does not (24), for a same-dtype and an FP8-encoding write. A source
/// sliced off its first row checks an offset source base.
#[test]
fn scatter_rows_matches_slice_update_per_pair() {
    if !ffi::inplace_scatter_rows_available() {
        return;
    }
    for width in [24, 32, 64] {
        for (src_dt, fp8) in [
            (dtype::BFLOAT16, false),
            (dtype::FLOAT32, false),
            (dtype::BFLOAT16, true),
            (dtype::FLOAT16, true),
            (dtype::FLOAT32, true),
        ] {
            let vals: Vec<f32> = (0..6 * width).map(|i| (i as f32) * 0.37 - 20.0).collect();
            let full = ffi::astype(&ffi::from_slice_f32(&vals, &[6, width]), src_dt);
            let src = ffi::slice(&full, &[1, 0], &[6, width]);
            let enc = if fp8 {
                ffi::to_fp8(&src)
            } else {
                ffi::astype(&src, src_dt)
            };
            let dst_dt = ffi::array_dtype(&enc);
            let pairs = [0, 7, 3, 1, 4, 2, 1, 5];
            let mut want = ffi::zeros(&[9, width], dst_dt);
            for p in pairs.chunks(2) {
                let r = ffi::slice(&enc, &[p[0], 0], &[p[0] + 1, width]);
                want = ffi::slice_update(&want, &r, &[p[1], 0], &[p[1] + 1, width]);
            }
            let idx = ffi::from_slice_i32(&pairs, &[4, 2]);
            let got = ffi::scatter_rows(&ffi::zeros(&[9, width], dst_dt), &src, &idx);
            let inplace = ffi::inplace_scatter_rows(&ffi::zeros(&[9, width], dst_dt), &src, &idx);
            let label = format!("width {width} src {src_dt} fp8 {fp8}");
            assert_eq!(bytes(&got), bytes(&want), "{label}");
            assert_eq!(bytes(&inplace), bytes(&want), "{label} in place");
        }
    }
}

/// Two layers written from one cohort reuse the first layer's pair array
/// when their rows match, and upload a new one when they do not (a row
/// written on layer 1 alone shifts its rows). Both layers still match the
/// per-row write, so a cached array is never applied to different rows.
#[test]
fn pair_arrays_are_reused_only_for_identical_rows() {
    if super::prefill_scatter().is_none() {
        return;
    }
    let layout = PagedKvLayout::uniform(2, BLOCK, BLOCK * H as usize * D as usize * 4).unwrap();
    for shift_layer1 in [false, true] {
        let (mut a, mut b) = (
            PagedBlockPool::new(layout.clone()),
            PagedBlockPool::new(layout.clone()),
        );
        let dt = dtype::FLOAT16;
        let mut held_a = PagedSequenceState::new(a.layout());
        let mut held_b = PagedSequenceState::new(b.layout());
        if shift_layer1 {
            let k = row(&cohort(50.0, 1, 5, dt), 0);
            a.write_prefill(&mut held_a, 1, &k, &k).unwrap();
            b.write_prefill(&mut held_b, 1, &k, &k).unwrap();
        }
        let k = cohort(0.0, 3, 6, dt);
        let v = cohort(100.0, 3, 6, dt);
        let mut states_a: Vec<PagedSequenceState> = (0..3)
            .map(|_| PagedSequenceState::new(a.layout()))
            .collect();
        let mut states_b: Vec<PagedSequenceState> = (0..3)
            .map(|_| PagedSequenceState::new(b.layout()))
            .collect();
        for layer in 0..2 {
            let mut refs: Vec<&mut PagedSequenceState> = states_a.iter_mut().collect();
            assert!(a.write_prefill_rows(&mut refs, layer, &k, &v).unwrap());
            for (i, state) in states_b.iter_mut().enumerate() {
                b.write_prefill(state, layer, &row(&k, i as i32), &row(&v, i as i32))
                    .unwrap();
            }
        }
        for layer in 0..2 {
            for (i, (sa, sb)) in states_a.iter().zip(&states_b).enumerate() {
                let (ka, va) = a.gather_visible(sa, layer).unwrap().unwrap();
                let (kb, vb) = b.gather_visible(sb, layer).unwrap().unwrap();
                assert_eq!(bytes(&ka), bytes(&kb), "layer {layer} seq {i} K");
                assert_eq!(bytes(&va), bytes(&vb), "layer {layer} seq {i} V");
            }
        }
        let expected_uploads = if shift_layer1 { 2 } else { 1 };
        assert_eq!(
            a.prefill_pairs_cache.len(),
            expected_uploads,
            "shift_layer1={shift_layer1}"
        );
    }
}

#[test]
fn hip_preflight_rejects_unretained_tails_and_mismatched_states() {
    let mut p = pool();
    let mut a = PagedSequenceState::new(p.layout());
    p.append_tokens(&mut a, 0, 3).unwrap();
    let mut b = a.clone();
    assert!(!p.hip_prefill_span_valid(&[&mut a, &mut b], 0, 5));
    p.retain_block(a.layers[0].block_ids[0]).unwrap();
    assert!(p.hip_prefill_span_valid(&[&mut a, &mut b], 0, 5));
    b.block_size += 1;
    assert!(!p.hip_prefill_span_valid(&[&mut a, &mut b], 0, 5));
    b.block_size = BLOCK;
    b.layers.clear();
    assert!(!p.hip_prefill_span_valid(&[&mut a, &mut b], 0, 5));
}

#[test]
fn fragmented_shared_prefill_preserves_old_slabs_and_survives_rewind() {
    if super::prefill_scatter().is_none() {
        return;
    }
    let dt = dtype::BFLOAT16;
    let (mut a, mut b) = (pool(), pool());
    let setup = |p: &mut PagedBlockPool| {
        p.set_slab_blocks(2).unwrap();
        let mut first = PagedSequenceState::new(p.layout());
        first.layers[0].window = Some(6);
        let prefix = cohort(11.0, 1, 3, dt);
        p.write_prefill(&mut first, 0, &prefix, &prefix).unwrap();
        p.retain_block(first.layers[0].block_ids[0]).unwrap();
        [first.clone(), first]
    };
    let (mut sa, mut sb) = (setup(&mut a), setup(&mut b));
    let old = ffi::array_handle_clone(&a.pool_k[0][0]);
    let original = bytes(&old);
    for (round, n) in [7, 5].into_iter().enumerate() {
        // A dense SDPA layout means the source token transpose is strided.
        let k = ffi::contiguous(&cohort(21.0, 2, n, dt), false);
        let v = ffi::contiguous(&cohort(42.0, 2, n, dt), false);
        let mut refs: Vec<_> = sa.iter_mut().collect();
        assert!(a.write_prefill_rows(&mut refs, 0, &k, &v).unwrap());
        for (i, state) in sb.iter_mut().enumerate() {
            b.write_prefill(state, 0, &row(&k, i as i32), &row(&v, i as i32))
                .unwrap();
            if round == 0 {
                a.rewind_tokens(&mut sa[i], 0, i + 1).unwrap();
                b.rewind_tokens(state, 0, i + 1).unwrap();
            }
            assert_eq!(sa[i].layers[0].visible_len(), state.layers[0].visible_len());
            let (ka, va) = a.gather_visible(&sa[i], 0).unwrap().unwrap();
            let (kb, vb) = b.gather_visible(state, 0).unwrap().unwrap();
            assert_eq!(bytes(&ka), bytes(&kb));
            assert_eq!(bytes(&va), bytes(&vb));
        }
        assert!(a.slab_count(0) >= 2);
        assert_eq!(bytes(&old), original);
    }
}

#[test]
fn hip_rows_gather_interleaved_sources_and_leave_holes_untouched() {
    if !cfg!(feature = "rocm") || !ffi::default_device_is_gpu() {
        return;
    }
    let src = cohort(3.0, 1, 6, dtype::FLOAT16);
    let rows = ffi::reshape(&ffi::transpose_axes(&src, &[0, 2, 1, 3]), &[6, H, D]);
    let pairs = ffi::from_slice_i32(&[0, 3, 2, 1, 5, 0], &[3, 2]);
    let plan = super::HipRows::new(&pairs, 0, 3, false);
    let slab = ffi::zeros(&[2, 2, H, D], dtype::FLOAT16);
    let got = plan.write(&slab, &rows);
    let mut want = ffi::reshape(&slab, &[4, H, D]);
    for (s, d) in [(0, 3), (2, 1), (5, 0)] {
        let value = ffi::slice(&rows, &[s, 0, 0], &[s + 1, H, D]);
        want = ffi::slice_update(&want, &value, &[d, 0, 0], &[d + 1, H, D]);
    }
    assert_eq!(bytes(&got), bytes(&want));
}
