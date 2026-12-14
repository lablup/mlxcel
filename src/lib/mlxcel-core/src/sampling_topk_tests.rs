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

//! Support and goodness-of-fit tests for the small-top-k sampling kernel
//! (`src/lib/mlxcelverse/kernels/sampling_topk.h`), reached through
//! `fused_sample` as production reaches it. Every row of a launch carries the
//! same logits and draws with its own Philox counter, so one launch is many
//! independent draws. Run on wave32 HIP with MLXCEL_SAMPLING_TOPK=1.

use super::*;

const VOCAB: usize = 20_000;
const ROWS: usize = 2048;
const LAUNCHES: usize = 4;

fn kernel_here() -> bool {
    let enabled = |name: &str, default| {
        std::env::var(name).map_or(default, |v| {
            !matches!(
                v.to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        })
    };
    let cuda = crate::cuda_arch::cuda_compute_capability().is_some();
    (cuda || ffi::rocm_device_warp_size() == 32)
        && enabled("MLXCEL_SAMPLING_TOPK", cuda)
        && enabled("MLXCEL_SAMPLING_REJECTION", true)
}

fn logits_row(seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..VOCAB)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Roughly normal: a sum of four uniforms, scaled so the top of the
            // row is a few dozen tokens wide.
            let mut acc = 0.0f32;
            for shift in [0, 16, 32, 48] {
                acc += ((state >> shift) & 0xffff) as f32 / 65536.0;
            }
            (acc - 2.0) * 9.0
        })
        .collect()
}

/// The joint support in descending probability order, with each token's
/// probability under `softmax(row / temperature)`, decided in f64.
fn joint_support(
    row: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f64,
    min_p: f64,
) -> Vec<(usize, f64)> {
    let scaled: Vec<f64> = row
        .iter()
        .map(|&x| f64::from(x) / f64::from(temperature))
        .collect();
    let max = scaled.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = scaled.iter().map(|s| (s - max).exp()).sum();
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| scaled[b].total_cmp(&scaled[a]).then(a.cmp(&b)));
    let p0 = (scaled[order[0]] - max).exp() / z;
    let mut kept = 0.0;
    let mut support = Vec::new();
    for (i, &tok) in order.iter().take(top_k).enumerate() {
        let p = (scaled[tok] - max).exp() / z;
        if i > 0 && (kept >= top_p || p < min_p * p0) {
            break;
        }
        kept += p;
        support.push((tok, p));
    }
    support
}

fn draw(row: &[f32], dtype: i32, temperature: f32, top_k: i32, top_p: f32, min_p: f32) -> Vec<i32> {
    let one = from_slice_f32(row, &[1, VOCAB as i32]);
    let tiled = astype(&tile(&one, &[ROWS as i32, 1]), dtype);
    let tokens = fused_sample(&tiled, temperature, top_k, top_p, min_p);
    let bytes = array_to_raw_bytes(&tokens);
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Upper chi-square critical value at p = 1e-6 (Wilson-Hilferty).
fn chi_square_critical(df: f64) -> f64 {
    let t = 2.0 / (9.0 * df);
    let x = 1.0 - t + 4.7534 * t.sqrt();
    df * x * x * x
}

/// Every draw lands in the joint support (or on the one token right past its
/// edge, which f32 accumulation may admit when the f64 cumulative sits within
/// rounding of `top_p`), and the counts fit the renormalised support
/// probabilities. Runs over several slices of a 20000-entry row, so the
/// candidates of different slices are merged, in f32 and bf16.
#[test]
fn topk_kernel_draws_from_the_joint_support() {
    let _guard = crate::sampling_dispatch::dispatch_test_guard();
    if !kernel_here() {
        eprintln!("SKIPPED: top-k kernel unavailable or disabled");
        return;
    }
    random_seed(3650);
    let base = logits_row(11);
    for (dtype, temperature, top_k, top_p, min_p) in [
        (dtype::FLOAT32, 1.0f32, 20, 1.0f32, 0.0f32),
        (dtype::FLOAT32, 0.7, 64, 0.9, 0.0),
        (dtype::BFLOAT16, 1.0, 64, 0.95, 0.0),
        (dtype::FLOAT32, 1.0, 40, 1.0, 0.05),
    ] {
        // The reference reads the logits the kernel reads.
        let row = crate::utils::array_to_vec_f32(&astype(
            &astype(&from_slice_f32(&base, &[1, VOCAB as i32]), dtype),
            dtype::FLOAT32,
        ));
        let support = joint_support(
            &row,
            temperature,
            top_k as usize,
            f64::from(top_p),
            f64::from(min_p),
        );
        let edge = {
            let all = joint_support(&row, temperature, top_k as usize, 1.0, 0.0);
            all.get(support.len()).map(|&(t, _)| t)
        };
        let mut counts = std::collections::HashMap::<usize, usize>::new();
        for _ in 0..LAUNCHES {
            for tok in draw(&row, dtype, temperature, top_k, top_p, min_p) {
                *counts.entry(tok as usize).or_default() += 1;
            }
        }
        let label = format!("dtype {dtype} T {temperature} k {top_k} p {top_p} min_p {min_p}");
        let n = (ROWS * LAUNCHES) as f64;
        let in_support: std::collections::HashSet<usize> =
            support.iter().map(|&(t, _)| t).collect();
        let outside: usize = counts
            .iter()
            .filter(|(t, _)| !in_support.contains(t) && Some(**t) != edge)
            .map(|(_, c)| c)
            .sum();
        assert_eq!(
            outside, 0,
            "{label}: draws outside the joint support: {counts:?}"
        );
        let mass: f64 = support.iter().map(|&(_, p)| p).sum();
        let (mut chi, mut bins, mut pool_e, mut pool_o) = (0.0, 0usize, 0.0, 0.0);
        for &(tok, p) in &support {
            let e = n * p / mass;
            let o = *counts.get(&tok).unwrap_or(&0) as f64;
            if e < 10.0 {
                pool_e += e;
                pool_o += o;
            } else {
                chi += (o - e).powi(2) / e;
                bins += 1;
            }
        }
        if pool_e > 0.0 {
            chi += (pool_o - pool_e).powi(2) / pool_e.max(1.0);
            bins += 1;
        }
        assert!(
            bins >= 3,
            "{label}: support too narrow to test ({bins} bins)"
        );
        let critical = chi_square_critical((bins - 1) as f64);
        assert!(
            chi < critical,
            "{label}: chi-square {chi:.1} over {critical:.1} with {bins} bins"
        );
    }
}

/// The draw is a function of the key: reseeding repeats it.
#[test]
fn topk_kernel_repeats_under_a_seed() {
    let _guard = crate::sampling_dispatch::dispatch_test_guard();
    if !kernel_here() {
        eprintln!("SKIPPED: top-k kernel unavailable or disabled");
        return;
    }
    let row = logits_row(5);
    random_seed(77);
    let a = draw(&row, dtype::FLOAT32, 1.0, 64, 0.95, 0.0);
    random_seed(77);
    let b = draw(&row, dtype::FLOAT32, 1.0, 64, 0.95, 0.0);
    assert_eq!(a, b);
    let distinct: std::collections::HashSet<_> = a.iter().collect();
    assert!(
        distinct.len() > 5,
        "rows drew too few distinct tokens: {}",
        distinct.len()
    );
}

/// The default path (a radix select of each slice's K-th value, then a sort
/// of the K entries it keeps, and a merge of the slices' sorted runs) selects
/// the same K candidates in the same order as sorting every slice in full, so under one seed both draw the same tokens. Rows tie at many
/// values, so the index tie-break decides places inside and at the edge of
/// the top K, and the vocab sizes cover one slice, a partial last slice and
/// Gemma's 262144.
#[test]
fn topk_merge_path_draws_what_the_full_sort_draws() {
    let _guard = crate::sampling_dispatch::dispatch_test_guard();
    if !kernel_here() {
        eprintln!(
            "skipping topk_merge_path_draws_what_the_full_sort_draws: top-k kernel unavailable or disabled"
        );
        return;
    }
    for &(vocab, rows, fine) in &[
        (3000usize, 64usize, false),
        (20_000, 64, false),
        (262_144, 16, false),
        (20_000, 64, true),
    ] {
        let mut state = vocab as u64;
        let mut data = Vec::with_capacity(vocab * rows);
        for _ in 0..vocab * rows {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let level = ((state >> 40) % 64) as u32;
            // 64 distinct levels: every value repeats, so ties are common.
            // The fine levels are 64 consecutive floats above 1.0, which differ
            // only in the low byte, so the K-th value is found in the radix
            // select's last pass.
            data.push(if fine {
                f32::from_bits(0x3f80_0000 + level)
            } else {
                level as f32 * 0.25 - 4.0
            });
        }
        let logits = from_slice_f32(&data, &[rows as i32, vocab as i32]);
        for &(top_k, top_p, min_p) in &[(64, 1.0f32, 0.0f32), (40, 0.95, 0.0), (64, 0.9, 0.05)] {
            let run = |full_sort: bool| {
                // SAFETY: the tests run on one thread (`--test-threads=1`).
                unsafe {
                    if full_sort {
                        std::env::set_var("MLXCEL_TOPK_FULL_SORT", "1");
                    } else {
                        std::env::remove_var("MLXCEL_TOPK_FULL_SORT");
                    }
                }
                random_seed(91);
                let tokens = fused_sample(&logits, 1.0, top_k, top_p, min_p);
                array_to_raw_bytes(&tokens)
            };
            let merged = run(false);
            let sorted = run(true);
            unsafe { std::env::remove_var("MLXCEL_TOPK_FULL_SORT") };
            assert_eq!(
                merged, sorted,
                "vocab {vocab}, fine {fine}, top_k {top_k}, top_p {top_p}, min_p {min_p}"
            );
        }
    }
}

/// A draw from a row whose only finite candidates straddle a slice boundary
/// must exclude the higher token IDs on a tie. Verify dispatch independently
/// of output correctness so a fallback cannot pass the positive controls.
#[test]
fn topk_dispatch_and_masked_ties() {
    let _guard = crate::sampling_dispatch::dispatch_test_guard();
    if crate::cuda_arch::cuda_compute_capability().is_none() && ffi::rocm_device_warp_size() == 0 {
        return;
    }
    for (vocab, batch, k) in [
        (4097usize, 4usize, 1i32),
        (32768, 1, 2),
        (131072, 4, 8),
        (262144, 16, 40),
        (8193, 16, 64),
        (8193, 4, 65),
        (262145, 1, 8),
    ] {
        let mut row = vec![f32::NEG_INFINITY; vocab];
        let start = vocab - 80;
        row[start..].fill(0.0);
        let logits = tile(
            &from_slice_f32(&row, &[1, vocab as i32]),
            &[batch as i32, 1],
        );
        reset_sampling_dispatch();
        let tokens = fused_sample(&logits, 1.0, k, 0.95, 0.0);
        let bytes = array_to_raw_bytes(&tokens);
        let report = sampling_dispatch_recorded_report();
        let expected = kernel_here() && (2..=64).contains(&k) && vocab <= 262144;
        assert_eq!(
            report.contains("top-k kernel:"),
            expected,
            "k={k}, vocab={vocab}, {report}"
        );
        assert_eq!(bytes.len(), batch * 4);
        if expected {
            for token in bytes.chunks_exact(4) {
                let id = u32::from_le_bytes(token.try_into().unwrap()) as usize;
                assert!((start..start + k as usize).contains(&id), "k={k}, id={id}");
            }
        }
    }
    reset_sampling_dispatch();
}

/// Run in separate processes with MLXCEL_SAMPLING_TOPK=0 and =1, then
/// vary MLXCEL_ROCM_TOPK_CHUNK between 2048 and 4096. Synchronization here
/// measures completed calls, never part of the production sampler.
#[test]
#[ignore = "requires an idle wave32 device and explicit sampler settings"]
fn topk_hip_timing() {
    let _guard = crate::sampling_dispatch::dispatch_test_guard();
    assert_eq!(ffi::rocm_device_warp_size(), 32);
    let base = logits_row(3993);
    for vocab in [32768, 131072, 262144] {
        let row: Vec<_> = base.iter().copied().cycle().take(vocab).collect();
        for batch in [1, 4, 16] {
            let logits = tile(&from_slice_f32(&row, &[1, vocab as i32]), &[batch, 1]);
            eval(&logits);
            for k in [1, 64] {
                random_seed(3993);
                reset_sampling_dispatch();
                let sample = || eval(&fused_sample(&logits, 1.0, k, 0.95, 0.0));
                for _ in 0..5 {
                    sample();
                }
                reset_peak_memory();
                let mut us = [0_u128; 5];
                for elapsed in &mut us {
                    let start = std::time::Instant::now();
                    for _ in 0..20 {
                        sample();
                    }
                    *elapsed = start.elapsed().as_micros() / 20;
                }
                let mut sorted = us;
                sorted.sort_unstable();
                eprintln!(
                    "batch={batch} vocab={vocab} k={k} us={us:?} median={} peak_bytes={} {}",
                    sorted[2],
                    get_peak_memory(),
                    sampling_dispatch_recorded_report()
                );
            }
        }
    }
}

/// The fallback's ArgPartition sorts broadcast logits, whose logical row
/// count exceeds their physical storage. Check both sides of the boundary
/// between the single-block sort and rocPRIM.
#[cfg(feature = "rocm")]
#[test]
fn topk_sort_broadcast_rows_match_dense() {
    if ffi::rocm_device_warp_size() == 0 {
        return;
    }
    for vocab in [256, 8192] {
        let row: Vec<f32> = (0..vocab).rev().map(|i| i as f32).collect();
        let one = from_slice_f32(&row, &[1, vocab]);
        let broadcast = broadcast_to(&one, &[4, vocab]);
        let dense = from_slice_f32(&row.repeat(4), &[4, vocab]);
        for (view, reference) in [
            (sort(&broadcast, -1), sort(&dense, -1)),
            (argpartition(&broadcast, 7, -1), argpartition(&dense, 7, -1)),
        ] {
            assert_eq!(
                array_to_raw_bytes(&contiguous(&view, false)),
                array_to_raw_bytes(&reference)
            );
        }
    }
}
