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

//! Sentinel for the test-process int8-activation pin (#3877).
//!
//! `pin_full_precision_quantized_matmul_activations_for_tests` in `lib.rs`
//! sets `MLX_ENABLE_INT8_QMM=0` before MLX latches it (the same shape as the
//! `MLX_ENABLE_TF32` pin in `tf32_pin_tests.rs`). On a NAX Apple GPU
//! (`metal::is_nax_available()`, generation 17 and later on macOS 26.2+) an
//! affine 4-, 6- or 8-bit `quantized_matmul` with at least 32 rows, a group
//! size of 64 or more and a large enough output otherwise quantizes each
//! activation group to signed 8 bits first (upstream ml-explore/mlx#4802),
//! which adds an error as large as 8-bit weights. That is not the kernel the
//! dequantized-product tests were written to measure, and it turned
//! `affine_qmv_tc_tests::affine_qmv_tc_matches_the_dequantized_product` red
//! on `lablup-macmini14`, a NAX host, in the 2026-12-21 nightly.
//!
//! The check is the fixture that broke: 64 rows of an f16 affine 4-bit
//! product with group 64 against the f32 dequantized weight. Under the pin
//! the error is the output rounding (about 2e-3 of the reference maximum);
//! with int8 activations on it measures about 7e-3, three times the bound.
//! On a non-NAX GPU (and on CUDA or ROCm) the activation path never runs, so
//! the bound holds with or without the pin and only the environment check
//! below is meaningful. An explicit operator value other than `0` wins over
//! the pin, as in the TF32 sentinel.

use super::*;

/// The shape and dtypes the nightly failed on: `[64 x 1024] x [8192 x 1024]`,
/// group 64, f16 scales. `N = 8192`, `M = 64` and `group = 64` satisfy every
/// arm of `use_qmm_int_nax` on a NAX host.
const N: i32 = 8192;
const K: i32 = 1024;
const ROWS: i32 = 64;
const GROUP: i32 = 64;

#[test]
fn int8_activation_quantization_stays_off_in_the_test_process() {
    match std::env::var("MLX_ENABLE_INT8_QMM").as_deref() {
        Ok("0") => {}
        Ok(other) => {
            eprintln!(
                "skipping the int8-activation sentinel: an operator set \
                 MLX_ENABLE_INT8_QMM={other}, which wins over the test pin"
            );
            return;
        }
        Err(_) => panic!(
            "MLX_ENABLE_INT8_QMM is unset in this test binary: the ctor pin \
             that keeps quantized_matmul activations in the input dtype is \
             not in effect"
        ),
    }

    random_seed(3877);
    let dt = dtype::FLOAT16;
    // SAFETY: a null key draws from the global generator.
    let full = unsafe { random_normal(&[N, K], dtype::FLOAT32, std::ptr::null()) };
    let full = multiply(&full, &from_slice_f32(&[0.05], &[1]));
    let w = quantize_weights_w(&full, GROUP, 4);
    let s = astype(&quantize_weights_scales(&full, GROUP, 4), dt);
    let b = astype(&quantize_weights_biases(&full, GROUP, 4), dt);
    eval(&w);
    eval(&s);
    eval(&b);

    // SAFETY: every array outlives the call.
    let wd = unsafe { dequantize(&w, &s, &*b as *const MlxArray, GROUP, 4, "affine") };
    let wd = transpose(&astype(&wd, dtype::FLOAT32));
    let x = unsafe { random_normal(&[ROWS, K], dtype::FLOAT32, std::ptr::null()) };
    let x = astype(&x, dt);
    let reference = matmul(&astype(&x, dtype::FLOAT32), &wd);
    // SAFETY: every array outlives the call.
    let y =
        unsafe { quantized_matmul(&x, &w, &s, &*b as *const MlxArray, true, GROUP, 4, "affine") };
    eval(&y);
    let got = astype(&y, dtype::FLOAT32);
    let err = item_f32(&max_all(&abs(&subtract(&got, &reference))));
    let mag = item_f32(&max_all(&abs(&reference)));
    // The f16 output rounding plus the dequantized weight's own rounding, the
    // same bound `affine_qmv_tc_matches_the_dequantized_product` uses. An int8
    // activation pass lands around 7e-3 of `mag` (3.5x over).
    let tol = mag * 2e-3;
    assert!(
        err <= tol,
        "f16 4-bit quantized_matmul strayed from the dequantized product by \
         {err} over {tol} (max |ref| {mag}); MLX NAX {}, MLX_ENABLE_INT8_QMM {:?}. \
         An error of this size means the int8-activation pin is not in effect.",
        ffi::metal_nax_available(),
        std::env::var("MLX_ENABLE_INT8_QMM").ok()
    );
}
