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

//! Which quantized products run with int8 activations by default on NAX GPUs.
//!
//! mlxcel turns the path on for 4-bit weights when `MLX_ENABLE_INT8_QMM` is
//! unset, and leaves 6- and 8-bit weights in the input precision. MLX reads the
//! variable once per process, so each setting is checked in a child process.
//! The unit-test binary pins the variable to 0, so this is a separate binary.
//!
//! The probe puts one value of 1000 next to 63 ones in every activation group
//! and gives the large one a zero weight. In the input precision the product is
//! the sum of the ones. With int8 activations the step is about 7.9, so the ones
//! round to zero and so does the product.

#![cfg(target_os = "macos")]

use mlxcel_core::{MlxArray, dtype};

const CHILD: &str = "MLXCEL_INT8_QMM_DEFAULT_TEST_CHILD";
const VAR: &str = "MLX_ENABLE_INT8_QMM";
const N: i32 = 8192;
const K: i32 = 1024;
const ROWS: i32 = 64;
const GROUP: i32 = 64;

/// The probe product's first output, as a fraction of its exact value.
fn probe(bits: i32) -> f32 {
    let row = |large: f32, small: f32| -> Vec<f32> {
        (0..K)
            .map(|k| if k % GROUP == 0 { large } else { small })
            .collect()
    };
    let weight = mlxcel_core::from_slice_f32(&row(0.0, 1.0), &[1, K]);
    let weight = mlxcel_core::copy(&mlxcel_core::broadcast_to(&weight, &[N, K]));
    let x = mlxcel_core::from_slice_f32(&row(1000.0, 1.0), &[1, K]);
    let x = mlxcel_core::copy(&mlxcel_core::broadcast_to(&x, &[ROWS, K]));
    let x = mlxcel_core::astype(&x, dtype::BFLOAT16);
    let w = mlxcel_core::quantize_weights_w(&weight, GROUP, bits);
    let scales = mlxcel_core::quantize_weights_scales(&weight, GROUP, bits);
    let scales = mlxcel_core::astype(&scales, dtype::BFLOAT16);
    let biases = mlxcel_core::quantize_weights_biases(&weight, GROUP, bits);
    let biases = mlxcel_core::astype(&biases, dtype::BFLOAT16);
    for array in [&x, &w, &scales, &biases] {
        mlxcel_core::eval(array);
    }
    // SAFETY: every array outlives the call.
    let y = unsafe {
        mlxcel_core::quantized_matmul(
            &x,
            &w,
            &scales,
            &*biases as *const MlxArray,
            true,
            GROUP,
            bits,
            "affine",
        )
    };
    let y = mlxcel_core::astype(&y, dtype::FLOAT32);
    let exact = (K / GROUP * (GROUP - 1)) as f32;
    mlxcel_core::item_f32(&mlxcel_core::mean_all(&y)) / exact
}

#[test]
fn int8_activations_default_to_four_bit_weights_only() {
    if std::env::var_os(CHILD).is_some() {
        let setting = std::env::var(VAR).ok();
        let nax = mlxcel_core::hardware::mlx_nax_available();
        // 8-bit first: a default latched by the first call must not leak into
        // the 4-bit product after it.
        for bits in [8, 6, 4] {
            let int8 = nax
                && match setting.as_deref() {
                    None => bits == 4,
                    Some(value) => value != "0",
                };
            let got = probe(bits);
            let expected = if int8 { 0.0 } else { 1.0 };
            assert!(
                (got - expected).abs() < 0.2,
                "{bits}-bit product with {VAR}={setting:?} (NAX {nax}) gave \
                 {got} of the exact value, expected about {expected}"
            );
        }
        return;
    }
    for setting in [None, Some("0"), Some("1")] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "int8_activations_default_to_four_bit_weights_only",
            ])
            .arg("--nocapture")
            .env(CHILD, "1")
            .env_remove(VAR);
        if let Some(value) = setting {
            child.env(VAR, value);
        }
        let output = child.output().unwrap();
        assert!(
            output.status.success(),
            "{VAR}={setting:?} failed:\n{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
