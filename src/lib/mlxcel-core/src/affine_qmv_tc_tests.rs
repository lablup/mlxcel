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

//! The affine 4-bit tensor-core matrix-vector kernel (`affine_qmv_tc` in the
//! CUDA overlay `quantized/qmm/qmv.cu`), which takes 1 to 64 rows of a 4-bit
//! affine product on compute capability 10.x. Two contracts:
//!
//! - It matches the dequantized weight multiplied in f32 to within the
//!   rounding of the output dtype, at both block configurations it picks
//!   (eight warps once the grid has 512 blocks of 16 rows, sixteen below).
//! - A row's result does not depend on how many rows ride with it, from 1 to
//!   64 (an MTP verify block must equal the decode steps it replaces).
//!
//! Elsewhere the stock kernels run and only the first contract is checked.
//! Run the module again under `MLXCEL_AFFINE_QMV_TC_CONFIG=42` (or 82, 84,
//! 162) to check a forced layout: K = 2432 has an odd step count, which a
//! two- or four-step layout must not truncate.

use super::*;
use crate::cuda_arch::cuda_compute_capability;

fn on_sm100() -> bool {
    cfg!(feature = "cuda") && matches!(cuda_compute_capability(), Some((10, _)))
}

/// Weight `[n, k]` quantized to 4 bits with scales and biases in `dt`, as
/// checkpoints store them.
fn weight(
    n: i32,
    k: i32,
    group: i32,
    dt: i32,
) -> (
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
) {
    // SAFETY: a null key draws from the global generator.
    let full = unsafe { random_normal(&[n, k], dtype::FLOAT32, std::ptr::null()) };
    let full = multiply(&full, &from_slice_f32(&[0.05], &[1]));
    let w = quantize_weights_w(&full, group, 4);
    let s = astype(&quantize_weights_scales(&full, group, 4), dt);
    let b = astype(&quantize_weights_biases(&full, group, 4), dt);
    eval(&w);
    eval(&s);
    eval(&b);
    (w, s, b)
}

fn qmm(x: &MlxArray, w: &MlxArray, s: &MlxArray, b: &MlxArray, group: i32) -> UniquePtr<MlxArray> {
    // SAFETY: every array outlives the call.
    let y = unsafe { quantized_matmul(x, w, s, b as *const MlxArray, true, group, 4, "affine") };
    eval(&y);
    y
}

/// (n, k): 8192 rows take eight warps, 256 sixteen; k = 2432 is an odd number
/// of 128-column steps.
const SHAPES: [(i32, i32); 3] = [(8192, 1024), (256, 2560), (256, 2432)];

#[test]
fn affine_qmv_tc_matches_the_dequantized_product() {
    random_seed(3901);
    for &(n, k) in &SHAPES {
        for &group in &[32, 64, 128] {
            for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
                let (w, s, b) = weight(n, k, group, dt);
                // SAFETY: every array outlives the call.
                let wd = unsafe { dequantize(&w, &s, &*b as *const MlxArray, group, 4, "affine") };
                let wd = transpose(&astype(&wd, dtype::FLOAT32));
                for &rows in &[1, 5, 8, 9, 24, 64] {
                    // SAFETY: a null key draws from the global generator.
                    let x = unsafe { random_normal(&[rows, k], dtype::FLOAT32, std::ptr::null()) };
                    let x = astype(&x, dt);
                    let reference = matmul(&astype(&x, dtype::FLOAT32), &wd);
                    let got = astype(&qmm(&x, &w, &s, &b, group), dtype::FLOAT32);
                    let err = item_f32(&max_all(&abs(&subtract(&got, &reference))));
                    let mag = item_f32(&max_all(&abs(&reference)));
                    // The output rounding (2^-8 relative for bf16, 2^-11 for
                    // f16) plus the dequantized weight's own rounding.
                    let tol = mag * if dt == dtype::BFLOAT16 { 8e-3 } else { 2e-3 };
                    assert!(
                        err <= tol,
                        "[{rows}x{k}] x [{n}x{k}] group {group} dtype {dt}: max |err| {err} > {tol} (max |ref| {mag})"
                    );
                }
            }
        }
    }
}

#[test]
fn affine_qmv_tc_rows_do_not_depend_on_the_row_count() {
    if !on_sm100() {
        return;
    }
    random_seed(3902);
    for &(n, k) in &SHAPES {
        for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
            let (w, s, b) = weight(n, k, 64, dt);
            // SAFETY: a null key draws from the global generator.
            let x = unsafe { random_normal(&[64, k], dtype::FLOAT32, std::ptr::null()) };
            let x = astype(&x, dt);
            eval(&x);
            let full = array_to_raw_bytes(&qmm(&x, &w, &s, &b, 64));
            let row_bytes = full.len() / 64;
            for &rows in &[1, 2, 7, 8, 9, 16, 17, 33] {
                let part =
                    array_to_raw_bytes(&qmm(&slice(&x, &[0, 0], &[rows, k]), &w, &s, &b, 64));
                for j in 0..rows as usize {
                    assert_eq!(
                        &part[j * row_bytes..(j + 1) * row_bytes],
                        &full[j * row_bytes..(j + 1) * row_bytes],
                        "row {j} of {rows} against 64 rows, [{n}x{k}] dtype {dt}"
                    );
                }
            }
        }
    }
}

/// A tuned table entry (`mlxcel tune --kernels`, op `affine_qmv_layout`)
/// changes the layout a launch takes and its output, keeps the output within
/// one rounding step, and serves every row count from the one-row entry, so a
/// row stays independent of the batch under a tuned layout too.
#[test]
fn affine_qmv_tc_table_entries_change_the_layout_for_every_row_count() {
    use crate::autotune::kernel_tactics::{
        KernelOp, affine_qmv_geometry, clear_tactics, set_tactic,
    };
    use crate::autotune::ops::kernel_tactic_ops::affine_layouts;
    if !on_sm100() || std::env::var_os("MLXCEL_AFFINE_QMV_TC_CONFIG").is_some() {
        return;
    }
    clear_tactics();
    random_seed(3903);
    let (n, k) = (256, 2560);
    let g = affine_qmv_geometry(n as usize, k as usize).unwrap();
    let [rule, now, geometry, _] = affine_layouts(n as usize, k as usize).unwrap();
    assert_eq!(
        geometry as u32, g,
        "Rust and the launcher key the shape alike"
    );
    assert_eq!(now, rule);
    let tuned = if rule == 41 { 81 } else { 41 };
    let (w, s, b) = weight(n, k, 64, dtype::BFLOAT16);
    // SAFETY: a null key draws from the global generator.
    let x = unsafe { random_normal(&[64, k], dtype::FLOAT32, std::ptr::null()) };
    let x = astype(&x, dtype::BFLOAT16);
    eval(&x);
    let by_rule = qmm(&x, &w, &s, &b, 64);
    assert!(set_tactic(KernelOp::AffineQmvLayout, g, 1, tuned));
    assert_eq!(affine_layouts(n as usize, k as usize).unwrap()[1], tuned);
    let full = qmm(&x, &w, &s, &b, 64);
    let full_bytes = array_to_raw_bytes(&full);
    assert_ne!(
        full_bytes,
        array_to_raw_bytes(&by_rule),
        "a {}-warp layout sums in another order than the rule's",
        tuned / 10
    );
    let (fa, fb) = (
        astype(&full, dtype::FLOAT32),
        astype(&by_rule, dtype::FLOAT32),
    );
    let mag = item_f32(&max_all(&abs(&fb)));
    assert!(item_bool(&allclose(
        &fa,
        &fb,
        1.0 / 128.0,
        f64::from(mag) * 1e-4
    )));
    let row_bytes = full_bytes.len() / 64;
    for &rows in &[1, 8, 9, 33] {
        let part = array_to_raw_bytes(&qmm(&slice(&x, &[0, 0], &[rows, k]), &w, &s, &b, 64));
        assert_eq!(
            &part[..rows as usize * row_bytes],
            &full_bytes[..rows as usize * row_bytes],
            "{rows} rows under the tuned layout"
        );
    }
    clear_tactics();
    assert_eq!(affine_layouts(n as usize, k as usize).unwrap()[1], rule);
}
