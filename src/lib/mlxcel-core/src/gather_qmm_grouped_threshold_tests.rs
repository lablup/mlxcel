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

//! Where the CUDA sorted `GatherQMM` leaves the per-pair kernels for the #629
//! dequantize + grouped GEMM path.
//!
//! The overlay in `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/
//! quantized/quantized.cpp` takes the grouped path for a sorted `M == 1`
//! gather once the pair count `B` reaches `min_rows * E`. That path
//! dequantizes the whole `[E, N, K]` expert stack on every call, a cost that
//! does not shrink with `B`, so below the crossover it is slower than the
//! per-pair path it replaces. With the old default of 8 rows per expert, a
//! 128-token prompt on a 128-expert top-8 model (1024 pairs) took about twice
//! as long to prefill as a 127-token one. The default for these affine cases is now 22.
//!
//! Which path ran is read from the allocator. The grouped path dequantizes
//! the whole `[E, N, K]` stack into a temporary in the activation dtype, so
//! the peak active memory of the sorted gather rises by at least that much
//! above the output; the per-pair kernels allocate only the output. The bits
//! check the verdict where they can: below the threshold a sorted gather must
//! equal the same gather unsorted (`right_sorted_` only selects the grouped
//! path, so the unsorted call runs the same per-pair kernel over the same
//! rows), and from the threshold it must equal the float grouped GEMM over
//! the dequantized stack (`gather_mm` with sorted indices, the
//! `cutlass_grouped_gemm_unaligned` call the fast path makes). That works
//! only when the two references differ. Since the MLX pin of #4473, the
//! per-pair `qmm_sm80` (N a multiple of 128, here N = 256) gives the same bits
//! as the grouped GEMM, so only the allocator names the path there; N = 704
//! (`gather_qmv` / `qmm_naive`) still differs in the bits. The cases are
//! affine. On an `mxfp4` stack (E = 8, N = 320, K = 256 and 2048) the
//! per-pair and grouped results also came out bit-identical. Sorted
//! block-float gathers eligible for the tiled RHS kernel on sm_121 have their
//! own crossover (#3757).
//!
//! Needs a CUDA default device; skips otherwise, and when either
//! `MLXCEL_GATHER_QMM_GROUPED` or `MLXCEL_GATHER_QMM_GROUPED_MIN_ROWS` is set
//! (the overlay reads them on every call).
//!
//!   cargo test -p mlxcel-core --features cuda --lib gather_qmm_grouped_threshold_tests

use super::*;

const GROUP: i32 = 64;
/// The overlay's default `MLXCEL_GATHER_QMM_GROUPED_MIN_ROWS` for affine weights.
const MIN_ROWS: i32 = 22;

fn randn(shape: &[i32], seed: u64) -> UniquePtr<MlxArray> {
    let key = random_key(seed);
    // SAFETY: `key` lives across the call.
    let x = unsafe { random_normal(shape, dtype::FLOAT32, key.as_ref().unwrap() as *const _) };
    astype(&x, dtype::BFLOAT16)
}

struct Stack {
    w: UniquePtr<MlxArray>,
    scales: UniquePtr<MlxArray>,
    biases: UniquePtr<MlxArray>,
    bits: i32,
    n: i32,
}

/// An affine `[experts, n, k]` stack, group size 64.
fn quantize_stack(experts: i32, n: i32, k: i32, bits: i32) -> Stack {
    let w = multiply_scalar(&randn(&[experts, n, k], 3), 0.02);
    let q = quantize_weights(&w, GROUP, bits);
    let stack = Stack {
        w: quantized_weights_w(&q),
        scales: quantized_weights_scales(&q),
        biases: quantized_weights_biases(&q),
        bits,
        n,
    };
    eval(&stack.w);
    eval(&stack.scales);
    eval(&stack.biases);
    stack
}

fn gather(x: &MlxArray, s: &Stack, rhs: &MlxArray, sorted: bool) -> UniquePtr<MlxArray> {
    // SAFETY: every pointer is owned by the caller for the whole call.
    let out = unsafe {
        gather_qmm(
            x,
            &s.w,
            &s.scales,
            s.biases.as_ref().unwrap() as *const _,
            std::ptr::null(),
            rhs as *const _,
            true,
            GROUP,
            s.bits,
            sorted,
            "affine",
            std::ptr::null(),
        )
    };
    eval(&out);
    out
}

/// The float grouped GEMM over the dequantized stack: what the #629 path
/// computes, without going through `GatherQMM`.
fn grouped_reference(x: &MlxArray, s: &Stack, rhs: &MlxArray) -> UniquePtr<MlxArray> {
    // SAFETY: every pointer is owned by the caller for the whole call.
    let dense = unsafe {
        dequantize(
            &s.w,
            &s.scales,
            s.biases.as_ref().unwrap() as *const _,
            GROUP,
            s.bits,
            "affine",
        )
    };
    let dense_t = transpose_axes(&astype(&dense, dtype::BFLOAT16), &[0, 2, 1]);
    // SAFETY: as above.
    let out = unsafe { gather_mm(x, &dense_t, std::ptr::null(), rhs as *const _, true) };
    eval(&out);
    out
}

fn same(a: &MlxArray, b: &MlxArray) -> bool {
    let eq = array_equal(a, b, false);
    eval(&eq);
    item_bool(&eq)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Path {
    /// The same bits as the unsorted gather: the per-pair kernels.
    PerPair,
    /// The same bits as the float grouped GEMM over the dequantized stack.
    Grouped,
}

/// Run a sorted gather of `pairs` one-row pairs against an `experts`-deep
/// stack and report which path ran, from its peak memory, checked against
/// its bits where the two references differ. `owner(i)` is the expert of
/// sorted pair `i` and must be non-decreasing.
fn path_taken(
    s: &Stack,
    experts: i32,
    k: i32,
    pairs: i32,
    owner: impl Fn(i32) -> u32,
    seed: u64,
) -> Path {
    let idx: Vec<u32> = (0..pairs).map(owner).collect();
    assert!(
        idx.windows(2).all(|w| w[0] <= w[1]),
        "indices must be sorted"
    );
    assert!(idx.iter().all(|&e| (e as i32) < experts));
    let rhs = from_slice_u32(&idx, &[pairs]);
    let x = randn(&[pairs, 1, k], seed);
    eval(&x);
    eval(&rhs);
    let per_pair = gather(&x, s, &rhs, false);
    let grouped = grouped_reference(&x, s, &rhs);
    let n = s.n;

    // The grouped path's dequantized [E, N, K] bf16 temporary; the output is
    // pairs * N bf16 on either path, far below it for every case here.
    let stack_bytes = 2 * experts as u64 * n as u64 * k as u64;
    let out_bytes = 2 * pairs as u64 * n as u64;
    assert!(
        out_bytes * 4 < stack_bytes,
        "E={experts} B={pairs}: the output is too large for the peak to name the path"
    );
    // The references' temporaries (one is a dequantized stack of the same
    // size) are released only once the GPU is done with them; without the
    // wait they are freed during the gather and hide its allocation.
    crate::synchronize_default();
    let before = crate::memory::active_memory();
    crate::memory::reset_peak_memory();
    let out = gather(&x, s, &rhs, true);
    let rise = crate::memory::peak_memory().saturating_sub(before);
    let by_memory = if rise >= stack_bytes {
        Path::Grouped
    } else {
        assert!(
            rise < stack_bytes / 2,
            "E={experts} B={pairs} bits={}: peak rose {rise} bytes, between the output \
             ({out_bytes}) and the dequantized stack ({stack_bytes})",
            s.bits
        );
        Path::PerPair
    };

    if same(&per_pair, &grouped) {
        // The bits cannot name the path (qmm_sm80 per pair); the sorted gather
        // must still match both.
        assert!(
            same(&out, &per_pair),
            "E={experts} B={pairs} bits={}: the sorted gather differs from both references, \
             which agree with each other",
            s.bits
        );
        return by_memory;
    }
    let close = allclose(
        &astype(&per_pair, dtype::FLOAT32),
        &astype(&grouped, dtype::FLOAT32),
        2e-2,
        2e-2,
    );
    eval(&close);
    assert!(
        item_bool(&close),
        "E={experts} B={pairs} bits={}: the two references disagree beyond rounding",
        s.bits
    );
    let by_bits = if same(&out, &per_pair) {
        Path::PerPair
    } else if same(&out, &grouped) {
        Path::Grouped
    } else {
        panic!(
            "E={experts} B={pairs} bits={}: the sorted gather matches neither the per-pair \
             nor the grouped reference",
            s.bits
        )
    };
    assert_eq!(
        by_memory, by_bits,
        "E={experts} B={pairs} bits={}: peak memory (rise {rise} bytes, stack \
         {stack_bytes}) and bits disagree on the path",
        s.bits
    );
    by_bits
}

fn skip() -> bool {
    if !default_device_is_gpu() || !cuda_is_available() {
        eprintln!("skipping: no CUDA default device");
        return true;
    }
    for var in [
        "MLXCEL_GATHER_QMM_GROUPED",
        "MLXCEL_GATHER_QMM_GROUPED_MIN_ROWS",
    ] {
        if std::env::var_os(var).is_some() {
            eprintln!("skipping: {var} is set");
            return true;
        }
    }
    false
}

/// `rows` pairs on every one of `experts` experts.
fn even(rows: i32) -> impl Fn(i32) -> u32 {
    move |i| (i / rows) as u32
}

#[test]
fn sorted_gather_keeps_the_per_pair_path_below_the_default_rows_per_expert() {
    if skip() {
        return;
    }
    // N = 704 (not a multiple of 128) runs gather_qmv per pair (qmm_naive
    // with MLXCEL_GATHER_QMM_ONE_ROW_QMV=0), N = 256 runs qmm_sm80 per pair on
    // sm_80 and later.
    for (n, k) in [(704, 2816), (256, 2048)] {
        let experts = 8;
        let s = quantize_stack(experts, n, k, 4);
        // 8 rows per expert was the old threshold (a 128-token prompt on a
        // 128-expert top-8 model); 21 and 22 * E - 1 are the last widths below
        // the new one.
        for rows in [8, 12, MIN_ROWS - 1] {
            let pairs = rows * experts;
            assert_eq!(
                path_taken(&s, experts, k, pairs, even(rows), 11),
                Path::PerPair,
                "N={n} K={k} E={experts} B={pairs} ({rows} rows per expert)"
            );
        }
        let pairs = MIN_ROWS * experts - 1;
        assert_eq!(
            path_taken(&s, experts, k, pairs, |i| (i / MIN_ROWS) as u32, 12),
            Path::PerPair,
            "N={n} K={k} E={experts} B={pairs}"
        );
    }
}

#[test]
fn sorted_gather_takes_the_grouped_path_from_the_default_rows_per_expert() {
    if skip() {
        return;
    }
    for (n, k) in [(704, 2816), (256, 2048)] {
        let experts = 8;
        let s = quantize_stack(experts, n, k, 4);
        for rows in [MIN_ROWS, MIN_ROWS + 1, 64] {
            let pairs = rows * experts;
            assert_eq!(
                path_taken(&s, experts, k, pairs, even(rows), 13),
                Path::Grouped,
                "N={n} K={k} E={experts} B={pairs} ({rows} rows per expert)"
            );
        }
    }
}

#[test]
fn threshold_counts_pairs_not_rows_per_expert() {
    if skip() {
        return;
    }
    // The gate is on B alone. With every pair on two of eight experts, 22 * E
    // pairs still take the grouped path and 22 * E - 1 still do not, though
    // the busy experts hold 88 rows each.
    let (experts, n, k) = (8, 704, 2816);
    let s = quantize_stack(experts, n, k, 4);
    let pairs = MIN_ROWS * experts;
    let half = pairs / 2;
    assert_eq!(
        path_taken(&s, experts, k, pairs, |i| if i < half { 2 } else { 5 }, 14),
        Path::Grouped,
        "E={experts} B={pairs} on two experts"
    );
    let pairs = pairs - 1;
    assert_eq!(
        path_taken(&s, experts, k, pairs, |i| if i < half { 2 } else { 5 }, 15),
        Path::PerPair,
        "E={experts} B={pairs} on two experts"
    );
}

#[test]
fn threshold_holds_at_one_expert_and_at_three_and_eight_bits() {
    if skip() {
        return;
    }
    // One expert: 1 and 21 pairs per pair, 22 grouped.
    let (n, k) = (704, 2816);
    let one = quantize_stack(1, n, k, 4);
    for (pairs, want) in [
        (1, Path::PerPair),
        (MIN_ROWS - 1, Path::PerPair),
        (MIN_ROWS, Path::Grouped),
    ] {
        assert_eq!(
            path_taken(&one, 1, k, pairs, |_| 0, 16),
            want,
            "E=1 B={pairs}"
        );
    }
    // The threshold does not depend on the bit width.
    for bits in [3, 8] {
        let experts = 4;
        let s = quantize_stack(experts, n, k, bits);
        for (pairs, want) in [
            (MIN_ROWS * experts - 1, Path::PerPair),
            (MIN_ROWS * experts, Path::Grouped),
        ] {
            assert_eq!(
                path_taken(&s, experts, k, pairs, |i| (i / MIN_ROWS) as u32, 17),
                want,
                "bits={bits} E={experts} B={pairs}"
            );
        }
    }
}
