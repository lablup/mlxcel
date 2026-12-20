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

//! Storage contract of [`KVCacheMode::Q4`] (issue #4134): the affine 4-bit
//! group-32 layout, append and fetch across buffer growth, the logical trim a
//! speculative rollback takes, and the snapshot round trip.

use super::*;

const D: i32 = 64;

fn read_f32(arr: &MlxArray) -> Vec<f32> {
    let a = ffi::astype(arr, dtype::FLOAT32);
    ffi::eval(&a);
    ffi::array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Deterministic FP16 rows `[1, 2, t, D]` whose values depend on `seed`, so
/// two appends never hold the same rows.
fn rows(t: i32, seed: f32) -> UniquePtr<MlxArray> {
    let n = (2 * t * D) as usize;
    let data: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.37 + seed).sin() * 2.0) + seed * 0.01)
        .collect();
    ffi::astype(&ffi::from_slice_f32(&data, &[1, 2, t, D]), dtype::FLOAT16)
}

/// Every coordinate is within one nominal step `(max - min) / 15` of its
/// group. MLX's affine codec moves the scale so the group's edge value is
/// exact (`scale = edge / round(edge / step)`), which can widen the step up to
/// twice the nominal one, so half the widened step is at most one nominal
/// step. Slack covers the FP16 scale and bias.
fn assert_within_q4(orig: &[f32], deq: &[f32]) {
    assert_eq!(orig.len(), deq.len());
    let group = Q4_KV_GROUP_SIZE as usize;
    for (g, (o, d)) in orig
        .chunks_exact(group)
        .zip(deq.chunks_exact(group))
        .enumerate()
    {
        let lo = o.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = o.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let tol = (hi - lo) / 15.0 * 1.05 + 4e-3;
        for (i, (&a, &b)) in o.iter().zip(d).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "group {g} coord {i}: |{a} - {b}| exceeds {tol}"
            );
        }
    }
}

#[test]
fn q4_parses_and_displays() {
    for spelling in ["q4", "Q4", "q4_gs32", "q4-gs32"] {
        assert_eq!(spelling.parse::<KVCacheMode>(), Ok(KVCacheMode::Q4));
    }
    assert_eq!(KVCacheMode::Q4.to_string(), "q4");
    assert!(KVCacheMode::Q4.uses_scale_sidecars());
    assert!(KVCacheMode::Q4.is_q4());
    assert_eq!(KVCacheMode::Q4.latent_affine_bits(), None);
    assert!(q4_supports_head_dim(128));
    assert!(!q4_supports_head_dim(80));
    assert!(!q4_supports_head_dim(0));
}

/// The stored layout is the documented one, and the fetched window recovers
/// every coordinate within half a step of its group, in the input dtype.
#[test]
fn q4_append_stores_packed_rows_and_fetch_recovers_them() {
    let mut cache = KVCache::new_with_mode(KVCacheMode::Q4);
    let k = rows(5, 1.0);
    let v = rows(5, 2.0);
    let (k_ref, v_ref) = (read_f32(&k), read_f32(&v));
    let (k_out, v_out) = cache.update_and_fetch(k, v);

    assert_eq!(ffi::array_dtype(&k_out), dtype::FLOAT16);
    assert_eq!(ffi::array_shape(&k_out), vec![1, 2, 5, D]);
    assert_within_q4(&k_ref, &read_f32(&k_out));
    assert_within_q4(&v_ref, &read_f32(&v_out));

    let keys = cache.keys.as_ref().expect("packed keys");
    assert_eq!(ffi::array_dtype(keys), dtype::UINT32);
    assert_eq!(ffi::array_shape(keys)[3], D / 8);
    let side = cache.key_scales.as_ref().expect("key sidecar");
    assert_eq!(ffi::array_dtype(side), dtype::FLOAT16);
    assert_eq!(ffi::array_shape(side)[3], 2 * D / Q4_KV_GROUP_SIZE);
    assert_eq!(cache.offset, 5);
}

/// BF16 rows come back as BF16, so attention never sees a dtype change.
#[test]
fn q4_fetch_returns_the_incoming_dtype() {
    let mut cache = KVCache::new_with_mode(KVCacheMode::Q4);
    let k = ffi::astype(&rows(2, 1.0), dtype::BFLOAT16);
    let v = ffi::astype(&rows(2, 2.0), dtype::BFLOAT16);
    let (k_out, v_out) = cache.update_and_fetch(k, v);
    assert_eq!(ffi::array_dtype(&k_out), dtype::BFLOAT16);
    assert_eq!(ffi::array_dtype(&v_out), dtype::BFLOAT16);
}

/// Decode steps across a step-boundary growth keep every earlier row: the
/// window after many single-row appends equals a one-shot prefill of the
/// same rows (quantization is per row, so the two are bit-identical).
#[test]
fn q4_decode_appends_across_growth_match_one_shot_prefill() {
    let total = 300; // past the default 256-slot step
    let mut stepped = KVCache::new_with_mode(KVCacheMode::Q4);
    let mut one_shot = KVCache::new_with_mode(KVCacheMode::Q4);
    let all_k = rows(total, 3.0);
    let all_v = rows(total, 4.0);
    let (ok, ov) = one_shot.update_and_fetch(ffi::copy(&all_k), ffi::copy(&all_v));
    let mut last = None;
    for t in 0..total {
        let k = ffi::slice(&all_k, &[0, 0, t, 0], &[1, 2, t + 1, D]);
        let v = ffi::slice(&all_v, &[0, 0, t, 0], &[1, 2, t + 1, D]);
        last = Some(stepped.update_and_fetch(k, v));
    }
    let (sk, sv) = last.expect("appended");
    assert_eq!(read_f32(&sk), read_f32(&ok));
    assert_eq!(read_f32(&sv), read_f32(&ov));
    assert_eq!(stepped.offset, total);
}

/// A speculative rollback trims logically: after `trim(n)` and a re-append of
/// different rows, the window equals a cache that never saw the rejected rows.
#[test]
fn q4_trim_then_reappend_matches_a_cache_without_the_rejected_rows() {
    let mut cache = KVCache::new_with_mode(KVCacheMode::Q4);
    cache.update(rows(6, 1.0), rows(6, 2.0));
    cache.update(rows(4, 9.0), rows(4, 8.0)); // rejected draft block
    assert_eq!(cache.trim(4), 4);
    assert_eq!(cache.offset, 6);
    let (k, v) = cache.update_and_fetch(rows(2, 5.0), rows(2, 6.0));

    let mut clean = KVCache::new_with_mode(KVCacheMode::Q4);
    clean.update(rows(6, 1.0), rows(6, 2.0));
    let (ck, cv) = clean.update_and_fetch(rows(2, 5.0), rows(2, 6.0));
    assert_eq!(ffi::array_shape(&k), vec![1, 2, 8, D]);
    assert_eq!(read_f32(&k), read_f32(&ck));
    assert_eq!(read_f32(&v), read_f32(&cv));
}

/// A front trim drops rows and their sidecars together.
#[test]
fn q4_trim_front_keeps_the_dequantized_tail() {
    let mut cache = KVCache::new_with_mode(KVCacheMode::Q4);
    let (full_k, _) = cache.update_and_fetch(rows(8, 1.0), rows(8, 2.0));
    let full = read_f32(&full_k);
    assert_eq!(cache.trim_front(3), 3);
    let (k, _) = cache.update_and_fetch(rows(1, 7.0), rows(1, 7.5));
    let got = read_f32(&k);
    // Head 0 rows 3..8 of the untrimmed window are head 0 rows 0..5 now.
    let d = D as usize;
    assert_eq!(&got[..5 * d], &full[3 * d..8 * d]);
}

/// A snapshot of a Q4 cache restores into a fresh Q4 cache and decodes the
/// same window; a sidecar of the wrong width, or a cache of another mode, is
/// refused before anything is assigned.
#[test]
fn q4_snapshot_parts_round_trip_and_reject_a_bad_sidecar() {
    let mut cache = KVCache::new_with_mode(KVCacheMode::Q4);
    let (k_before, _) = cache.update_and_fetch(rows(7, 1.0), rows(7, 2.0));
    cache
        .snapshot_parts()
        .validate()
        .expect("a Q4 cache validates");
    assert!(kv_mode_is_snapshotable(KVCacheMode::Q4));

    let owned = |key_sidecar: Option<UniquePtr<MlxArray>>| KVCacheSnapshotOwned {
        mode: KVCacheMode::Q4,
        offset: cache.offset,
        live_start: 0,
        turbo_seed: cache.turbo_seed,
        keys: cache.keys.as_ref().map(|a| ffi::copy(a)),
        values: cache.values.as_ref().map(|a| ffi::copy(a)),
        key_scales: key_sidecar.or_else(|| cache.key_scales.as_ref().map(|a| ffi::copy(a))),
        val_scales: cache.val_scales.as_ref().map(|a| ffi::copy(a)),
        ..Default::default()
    };

    let mut restored = KVCache::new_with_mode(KVCacheMode::Q4);
    restored
        .restore_snapshot_parts(owned(None))
        .expect("restore into a fresh Q4 cache");
    let (k_after, v_after) = restored.update_and_fetch(rows(1, 3.0), rows(1, 4.0));
    let d = D as usize;
    let (kb, ka) = (read_f32(&k_before), read_f32(&k_after));
    assert_eq!(&ka[..7 * d], &kb[..7 * d]);
    assert_eq!(ffi::array_shape(&v_after)[2], 8);

    let bad = ffi::zeros(&[1, 2, 7, 3], dtype::FLOAT16);
    let mut target = KVCache::new_with_mode(KVCacheMode::Q4);
    let err = target
        .restore_snapshot_parts(owned(Some(bad)))
        .expect_err("a sidecar of the wrong width is refused");
    assert!(err.contains("key_scales"), "{err}");
    assert!(target.keys.is_none(), "a refused restore assigns nothing");

    let mut fp16 = KVCache::new_with_mode(KVCacheMode::Fp16);
    assert!(fp16.restore_snapshot_parts(owned(None)).is_err());
}

/// A sliding window never stores Q4: the rotating cache reports and keeps
/// FP16, so a family can hand one mode table to every layer.
#[test]
fn q4_on_a_rotating_cache_stores_fp16() {
    assert_eq!(
        RotatingKVCache::stored_mode(64, KVCacheMode::Q4),
        KVCacheMode::Fp16
    );
    let mut ring = RotatingKVCache::new_with_mode(64, KVCacheMode::Q4);
    let (k, _) = ring.update_and_fetch(rows(3, 1.0), rows(3, 2.0));
    assert_eq!(ffi::array_dtype(&k), dtype::FLOAT16);
    assert_eq!(read_f32(&k), read_f32(&rows(3, 1.0)));
}

/// Q4 holds about a third of the FP16 bytes at head dim 128. One whole
/// 256-slot step is written, so the step-grown buffers hold no spare slots.
#[test]
fn q4_bytes_are_about_a_third_of_fp16() {
    let make = |seed: f32| {
        let data: Vec<f32> = (0..(2 * 256 * 128))
            .map(|i| (i as f32 * 0.1 + seed).cos())
            .collect();
        ffi::astype(
            &ffi::from_slice_f32(&data, &[1, 2, 256, 128]),
            dtype::FLOAT16,
        )
    };
    let mut q4 = KVCache::new_with_mode(KVCacheMode::Q4);
    q4.update(make(1.0), make(2.0));
    let q4_bytes: usize = [&q4.keys, &q4.values, &q4.key_scales, &q4.val_scales]
        .iter()
        .filter_map(|a| a.as_deref())
        .map(ffi::array_nbytes)
        .sum();
    let fp16_bytes = 2 * (2 * 256 * 128 * 2);
    let ratio = q4_bytes as f64 / fp16_bytes as f64;
    assert!((0.30..0.32).contains(&ratio), "Q4/FP16 byte ratio {ratio}");
}
