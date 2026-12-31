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

//! In-place Q4 attention (issue #4134) against the dequantize-and-SDPA route
//! over the same rows, for a decode step and causal verify blocks with
//! grouped query heads, plus the block-versus-chain equality the DFlash
//! exactness probe relies on.

use super::*;

const D: i32 = 64;
const HQ: i32 = 4;
const HKV: i32 = 2;
const SCALE: f32 = 0.125;

fn varied(shape: &[i32], seed: f32) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.731 + seed).sin() * 1.5) + ((i % 7) as f32) * 0.05)
        .collect();
    ffi::from_slice_f32(&data, shape)
}

fn bytes(a: &MlxArray) -> Vec<u8> {
    let a = ffi::contiguous(a, false);
    ffi::eval(&a);
    ffi::array_to_raw_bytes(&a)
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    let m = ffi::max_all(&ffi::abs(&ffi::subtract(a, b)));
    ffi::eval(&m);
    ffi::item_f32(&m)
}

/// Two caches holding the same `prefill` rows.
fn pair(prefill: i32) -> (KVCache, KVCache) {
    let mut a = KVCache::new_with_mode(KVCacheMode::Q4);
    let mut b = KVCache::new_with_mode(KVCacheMode::Q4);
    for cache in [&mut a, &mut b] {
        cache.update(
            varied(&[1, HKV, prefill, D], 1.0),
            varied(&[1, HKV, prefill, D], 2.0),
        );
    }
    (a, b)
}

#[test]
fn in_place_attention_matches_the_dequantized_window() {
    for (prefill, l) in [(37, 1), (300, 1), (40, 4), (290, 16)] {
        let (mut in_place, mut dense) = pair(prefill);
        assert!(in_place.q4_attention_available(l));
        let q = varied(&[1, HQ, l, D], 5.0);
        let (k, v) = (varied(&[1, HKV, l, D], 3.0), varied(&[1, HKV, l, D], 4.0));
        let got = in_place.update_and_q4_attention(&q, ffi::copy(&k), ffi::copy(&v), SCALE);
        let (wk, wv) = dense.update_and_fetch(k, v);
        let want = crate::causal_attention(&q, &wk, &wv, SCALE, 0.0, 0);
        assert_eq!(ffi::array_shape(&got), vec![1, HQ, l, D]);
        assert_eq!(in_place.offset, prefill + l);
        let diff = max_abs_diff(&got, &want);
        assert!(diff < 2e-4, "prefill {prefill}, block {l}: diff {diff}");
    }
}

/// A verify block and the same rows decoded one at a time are bit-identical:
/// every row is a one-row product over the same buffer under its own mask.
#[test]
fn verify_block_rows_match_single_token_steps_bit_for_bit() {
    let l = 4;
    let (mut block, mut chain) = pair(50);
    let q = varied(&[1, HQ, l, D], 6.0);
    let k = varied(&[1, HKV, l, D], 7.0);
    let v = varied(&[1, HKV, l, D], 8.0);
    let out = block.update_and_q4_attention(&q, ffi::copy(&k), ffi::copy(&v), SCALE);
    for i in 0..l {
        let row = |a: &MlxArray, h: i32| ffi::slice(a, &[0, 0, i, 0], &[1, h, i + 1, D]);
        let step = chain.update_and_q4_attention(&row(&q, HQ), row(&k, HKV), row(&v, HKV), SCALE);
        assert_eq!(bytes(&row(&out, HQ)), bytes(&step), "row {i}");
    }
}

/// Every verify width, for grouped query heads (`Hq > Hkv`) and one query head
/// per KV head, gives each row the bits of the same row decoded alone. The
/// score product's batch is `Hkv * n_rep * L`, so the widths cross the eight
/// entries where CUDA used to leave `qmv` for `qmm_naive` (#4394): the width-1
/// steps run below it and the wider blocks above it.
#[test]
fn every_verify_width_matches_single_token_steps_bit_for_bit() {
    for (hq, hkv) in [(HQ, HKV), (HKV, HKV)] {
        for l in [1, 2, 4, 8, 16] {
            let mut block = KVCache::new_with_mode(KVCacheMode::Q4);
            let mut chain = KVCache::new_with_mode(KVCacheMode::Q4);
            for cache in [&mut block, &mut chain] {
                cache.update(varied(&[1, hkv, 50, D], 1.0), varied(&[1, hkv, 50, D], 2.0));
            }
            let q = varied(&[1, hq, l, D], 6.0);
            let k = varied(&[1, hkv, l, D], 7.0);
            let v = varied(&[1, hkv, l, D], 8.0);
            let out = block.update_and_q4_attention(&q, ffi::copy(&k), ffi::copy(&v), SCALE);
            for i in 0..l {
                let row = |a: &MlxArray, h: i32| ffi::slice(a, &[0, 0, i, 0], &[1, h, i + 1, D]);
                let step =
                    chain.update_and_q4_attention(&row(&q, hq), row(&k, hkv), row(&v, hkv), SCALE);
                assert_eq!(
                    bytes(&row(&out, hq)),
                    bytes(&step),
                    "Hq {hq}, Hkv {hkv}, width {l}, row {i}"
                );
            }
        }
    }
}

/// A rollback leaves stale rows past the live window; they stay masked.
#[test]
fn in_place_attention_ignores_rows_a_trim_left_behind() {
    let (mut rolled, mut clean) = pair(30);
    rolled.update(varied(&[1, HKV, 5, D], 9.0), varied(&[1, HKV, 5, D], 9.5));
    assert_eq!(rolled.trim(5), 5);
    let q = varied(&[1, HQ, 1, D], 4.0);
    let (k, v) = (varied(&[1, HKV, 1, D], 3.0), varied(&[1, HKV, 1, D], 2.0));
    let a = rolled.update_and_q4_attention(&q, ffi::copy(&k), ffi::copy(&v), SCALE);
    let b = clean.update_and_q4_attention(&q, k, v, SCALE);
    assert!(max_abs_diff(&a, &b) < 1e-6);
}

#[test]
fn in_place_attention_declines_prefill_chunks_and_other_modes() {
    let q4 = KVCache::new_with_mode(KVCacheMode::Q4);
    assert!(q4.q4_attention_available(Q4_ATTENTION_MAX_QUERY));
    assert!(!q4.q4_attention_available(Q4_ATTENTION_MAX_QUERY + 1));
    assert!(!q4.q4_attention_available(0));
    assert!(!KVCache::new_with_mode(KVCacheMode::Fp16).q4_attention_available(1));
}
