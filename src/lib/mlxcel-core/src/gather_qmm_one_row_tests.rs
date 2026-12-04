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

//! One-row affine `gather_qmm` gathers on CUDA (issue #2784).
//!
//! MoE decode hands `gather_qmm` one-row pairs: `[T, 1, 1, K]` against an
//! `[E, N, K]` expert stack with `[T, top_k]` indices, or the same pairs
//! flattened and sorted. Below eight pairs `GatherQMM::eval_gpu` (the overlay in
//! `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/quantized/quantized.cpp`)
//! always ran the per-pair `gather_qmv`; from eight pairs on, where `qmm_sm80`
//! does not apply (N not a multiple of 128), it ran `qmm_naive`. It now keeps
//! such gathers on `gather_qmv` at every pair count, so every pair of a gather
//! must equal the same pair gathered alone (a single-pair `gather_qmv`), bit
//! for bit: sorted or not, all pairs on one expert or each on its own, at the
//! smallest gather that used to take `qmm_naive` (eight pairs), at Gemma 4's
//! 4- and 8-client decode (32 and 64 pairs) and at prefill-sized gathers, and at
//! a K with a residue. `qmm_naive` rounds differently, so the first test fails
//! on the old dispatch. Below eight pairs, and from eight pairs on where
//! `qmm_sm80` applies, the kernels are unchanged and pinned too: below eight to
//! the single-pair bits, `qmm_sm80` to the reference. A dequantized reference
//! bounds every layout against a wrong answer that matches itself.
//!
//!   cargo test -p mlxcel-core --features cuda --lib gather_qmm_one_row_tests

use super::*;

const GROUP: i32 = 64;
const BITS: i32 = 4;
/// A sorted gather of at least `8 * E` pairs takes the dequantize + grouped GEMM
/// prefill path (#629, `MLXCEL_GATHER_QMM_GROUPED_MIN_ROWS` at its default of
/// 8) before the one-row dispatch is reached. 64 experts keep every sorted
/// layout here below that 512-pair floor; Gemma 4 26B's 128 experts put it at
/// 1024.
const EXPERTS: i32 = 64;
/// Below this many pairs `gather_qmv` already ran (`M * B < 8`).
const QMV_BELOW: i32 = 8;

fn randn(shape: &[i32], seed: u64) -> UniquePtr<MlxArray> {
    randn_as(shape, seed, dtype::BFLOAT16)
}

fn randn_as(shape: &[i32], seed: u64, dt: i32) -> UniquePtr<MlxArray> {
    let key = random_key(seed);
    // SAFETY: `key` lives across the call.
    let x = unsafe { random_normal(shape, dtype::FLOAT32, key.as_ref().unwrap() as *const _) };
    astype(&x, dt)
}

struct Stack {
    w: UniquePtr<MlxArray>,
    scales: UniquePtr<MlxArray>,
    biases: UniquePtr<MlxArray>,
    n: i32,
    k: i32,
    bits: i32,
    /// Activation (and scale) dtype.
    dt: i32,
}

fn stack(n: i32, k: i32) -> Stack {
    stack_with(n, k, BITS, dtype::BFLOAT16)
}

fn stack_with(n: i32, k: i32, bits: i32, dt: i32) -> Stack {
    let w = multiply_scalar(&randn_as(&[EXPERTS, n, k], 3, dt), 0.02);
    let q = quantize_weights(&w, GROUP, bits);
    let s = Stack {
        w: quantized_weights_w(&q),
        scales: quantized_weights_scales(&q),
        biases: quantized_weights_biases(&q),
        n,
        k,
        bits,
        dt,
    };
    eval(&s.w);
    eval(&s.scales);
    eval(&s.biases);
    s
}

fn gather(x: &MlxArray, rhs: &MlxArray, s: &Stack, sorted: bool) -> UniquePtr<MlxArray> {
    // SAFETY: every pointer is owned by the caller for the whole call.
    let y = unsafe {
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
    eval(&y);
    y
}

/// A pair layout: the token each pair reads and the expert it names.
struct Layout {
    name: &'static str,
    tokens: i32,
    top_k: i32,
    experts: Vec<u32>,
    /// `true`: x is `[pairs, 1, K]` with `[pairs]` sorted indices (the
    /// SwitchGLU sort); `false`: x is `[tokens, 1, 1, K]` with `[tokens, top_k]`.
    sorted: bool,
}

impl Layout {
    fn pairs(&self) -> i32 {
        self.tokens * self.top_k
    }
}

fn layouts() -> Vec<Layout> {
    let overlap = |tokens: i32, top_k: i32| -> Vec<u32> {
        // Each token draws top_k distinct experts from a window that slides by
        // three, so neighbouring tokens share some experts and not others.
        (0..tokens)
            .flat_map(|t| (0..top_k).map(move |j| ((t * 3 + j * 2) % EXPERTS) as u32))
            .collect()
    };
    let mut sorted8 = overlap(8, 8);
    sorted8.sort_unstable();
    let mut sorted257: Vec<u32> = (0..257).map(|p| ((p * 5) % EXPERTS) as u32).collect();
    sorted257.sort_unstable();
    let mut sorted511: Vec<u32> = overlap(64, 8)[..511].to_vec();
    sorted511.sort_unstable();
    vec![
        Layout {
            name: "eight pairs, one expert",
            tokens: 1,
            top_k: 8,
            experts: vec![5; 8],
            sorted: false,
        },
        Layout {
            name: "nine pairs, one expert",
            tokens: 9,
            top_k: 1,
            experts: vec![6; 9],
            sorted: false,
        },
        Layout {
            name: "four tokens top-8 overlapping",
            tokens: 4,
            top_k: 8,
            experts: overlap(4, 8),
            sorted: false,
        },
        Layout {
            name: "eight tokens top-8 sorted",
            tokens: 8,
            top_k: 8,
            experts: sorted8,
            sorted: true,
        },
        Layout {
            name: "twenty pairs, one expert",
            tokens: 20,
            top_k: 1,
            experts: vec![7; 20],
            sorted: false,
        },
        Layout {
            name: "sixteen pairs, all distinct",
            tokens: 2,
            top_k: 8,
            experts: (0..16).map(|e| e as u32).collect(),
            sorted: false,
        },
        Layout {
            name: "257 pairs sorted",
            tokens: 257,
            top_k: 1,
            experts: sorted257,
            sorted: true,
        },
        Layout {
            name: "511 pairs sorted, one below the grouped GEMM floor",
            tokens: 511,
            top_k: 1,
            experts: sorted511,
            sorted: true,
        },
        Layout {
            name: "sixty-four tokens top-8 unsorted",
            tokens: 64,
            top_k: 8,
            experts: overlap(64, 8),
            sorted: false,
        },
    ]
}

/// Gathers below eight pairs, which took the per-pair `gather_qmv` before #2784.
fn small_layouts() -> Vec<Layout> {
    vec![
        Layout {
            name: "one pair",
            tokens: 1,
            top_k: 1,
            experts: vec![4],
            sorted: false,
        },
        Layout {
            name: "two pairs, one expert",
            tokens: 1,
            top_k: 2,
            experts: vec![5, 5],
            sorted: false,
        },
        Layout {
            name: "seven pairs, three experts",
            tokens: 7,
            top_k: 1,
            experts: vec![3, 9, 3, 3, 9, 1, 3],
            sorted: false,
        },
    ]
}

/// x for `layout` and the `[pairs, K]` row each pair reads.
fn inputs(layout: &Layout, k: i32) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>, Vec<i32>) {
    inputs_as(layout, k, dtype::BFLOAT16)
}

fn inputs_as(
    layout: &Layout,
    k: i32,
    dt: i32,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>, Vec<i32>) {
    let pairs = layout.pairs();
    if layout.sorted {
        let x = randn_as(&[pairs, 1, k], 11, dt);
        eval(&x);
        let rhs = from_slice_u32(&layout.experts, &[pairs]);
        (x, rhs, (0..pairs).collect())
    } else {
        let x = randn_as(&[layout.tokens, 1, 1, k], 9, dt);
        eval(&x);
        let rhs = from_slice_u32(&layout.experts, &[layout.tokens, layout.top_k]);
        (x, rhs, (0..pairs).map(|p| p / layout.top_k).collect())
    }
}

fn reference(x_rows: &MlxArray, layout: &Layout, s: &Stack) -> UniquePtr<MlxArray> {
    // SAFETY: every pointer is owned by `s` for the whole call.
    let w = unsafe {
        dequantize(
            &s.w,
            &s.scales,
            s.biases.as_ref().unwrap() as *const _,
            GROUP,
            s.bits,
            "affine",
        )
    };
    let w = astype(&w, dtype::FLOAT32);
    let rhs = from_slice_u32(&layout.experts, &[layout.pairs()]);
    // [pairs, N, K] @ [pairs, K, 1] -> [pairs, N, 1]
    let w_sel = take(&w, &rhs, 0);
    let x = reshape(&astype(x_rows, dtype::FLOAT32), &[layout.pairs(), s.k, 1]);
    reshape(&matmul(&w_sel, &x), &[layout.pairs(), s.n])
}

fn x_rows(x: &MlxArray, rows: &[i32], k: i32) -> UniquePtr<MlxArray> {
    let flat = reshape(x, &[-1, k]);
    let idx: Vec<u32> = rows.iter().map(|&r| r as u32).collect();
    take(&flat, &from_slice_u32(&idx, &[rows.len() as i32]), 0)
}

fn check_bitwise(layout: &Layout, s: &Stack) {
    let pairs = layout.pairs();
    let (x, rhs, rows) = inputs_as(layout, s.k, s.dt);
    let all = reshape(&gather(&x, &rhs, s, layout.sorted), &[pairs, s.n]);
    eval(&all);
    let all_bytes = array_to_raw_bytes(&all);
    let row_nbytes = all_bytes.len() / pairs as usize;
    let xr = x_rows(&x, &rows, s.k);
    eval(&xr);
    for p in 0..pairs {
        // The same pair alone: one [1, 1, 1, K] row against a [1, 1] index,
        // which is a single-pair `gather_qmv`.
        let one_x = reshape(&slice(&xr, &[p, 0], &[p + 1, s.k]), &[1, 1, 1, s.k]);
        let one_rhs = from_slice_u32(&[layout.experts[p as usize]], &[1, 1]);
        let one = gather(&one_x, &one_rhs, s, false);
        let one_bytes = array_to_raw_bytes(&one);
        assert_eq!(
            one_bytes.as_slice(),
            &all_bytes[p as usize * row_nbytes..(p as usize + 1) * row_nbytes],
            "{} (N={} K={}): pair {p} (expert {}) differs from the same pair gathered alone",
            layout.name,
            s.n,
            s.k,
            layout.experts[p as usize]
        );
    }
    let close = allclose(
        &astype(&all, dtype::FLOAT32),
        &reference(&xr, layout, s),
        2e-2,
        2e-2,
    );
    eval(&close);
    assert!(
        item_bool(&close),
        "{} (N={} K={}): gather strays from the dequantized reference",
        layout.name,
        s.n,
        s.k
    );
}

#[test]
fn one_row_gather_matches_each_pair_gathered_alone() {
    if !default_device_is_gpu() {
        eprintln!("skipping: no GPU default device");
        return;
    }
    // Gemma 4 26B A4B gate/up (N = 704 is not a multiple of 128, so eight or
    // more pairs took qmm_naive), and the same N at K = 704, which leaves a
    // residue after the 512-wide k-steps.
    for (n, k) in [(704, 2816), (704, 704)] {
        let s = stack(n, k);
        for layout in layouts() {
            assert!(
                layout.pairs() >= QMV_BELOW,
                "{}: below eight pairs",
                layout.name
            );
            check_bitwise(&layout, &s);
        }
    }
}

#[test]
fn below_eight_pairs_and_qmm_sm80_shapes_keep_their_kernels() {
    if !default_device_is_gpu() {
        eprintln!("skipping: no GPU default device");
        return;
    }
    // Below eight pairs the per-pair `gather_qmv` runs, so every pair keeps the
    // single-pair bits: at Gemma 4 26B A4B gate/up (N = 704) and down
    // (N = 2816).
    for (n, k) in [(704, 2816), (2816, 704)] {
        let s = stack(n, k);
        for layout in small_layouts() {
            assert!(
                layout.pairs() < QMV_BELOW,
                "{}: not below eight pairs",
                layout.name
            );
            check_bitwise(&layout, &s);
        }
    }
    // Down: N = 2816 is a multiple of 128, so from eight pairs on the gather
    // stays on qmm_sm80 and only the reference applies.
    let s = stack(2816, 704);
    for layout in layouts() {
        let (x, rhs, rows) = inputs(&layout, s.k);
        let all = reshape(&gather(&x, &rhs, &s, layout.sorted), &[layout.pairs(), s.n]);
        let xr = x_rows(&x, &rows, s.k);
        let close = allclose(
            &astype(&all, dtype::FLOAT32),
            &reference(&xr, &layout, &s),
            2e-2,
            2e-2,
        );
        eval(&close);
        assert!(
            item_bool(&close),
            "{} (N=2816 K=704): strays from the dequantized reference",
            layout.name
        );
    }
}

#[test]
fn other_bit_widths_and_f32_one_row_gathers_match_each_pair_gathered_alone() {
    if !default_device_is_gpu() {
        eprintln!("skipping: no GPU default device");
        return;
    }
    // `qmm_sm80` takes only 4 and 8 bits with bf16/f16 activations, so every
    // one-row gather of a 3-, 5- or 6-bit stack, and every f32 one, took
    // qmm_naive from eight pairs on and now takes `gather_qmv` at any N. Pin
    // those to the single-pair bits and the reference too: Qwen3-30B-A3B's
    // gate/up (N = 768, a multiple of 128) and down (N = 2048) at 3 and 6 bits,
    // 5 bits at gate/up, 8 bits at N = 704 (off qmm_sm80 by N), and 4-bit f32.
    let cases: [(i32, i32, i32, i32); 6] = [
        (768, 2048, 3, dtype::BFLOAT16),
        (2048, 768, 3, dtype::BFLOAT16),
        (768, 2048, 5, dtype::BFLOAT16),
        (2048, 768, 6, dtype::BFLOAT16),
        (704, 2816, 8, dtype::BFLOAT16),
        (768, 2048, 4, dtype::FLOAT32),
    ];
    for (n, k, bits, dt) in cases {
        let s = stack_with(n, k, bits, dt);
        // The smallest gather that took qmm_naive, Gemma 4's 4-client decode,
        // and a sorted 8-client one.
        for layout in layouts()
            .into_iter()
            .filter(|l| l.pairs() == 8 || l.pairs() == 32 || (l.sorted && l.pairs() == 64))
        {
            check_bitwise(&layout, &s);
        }
    }
}
