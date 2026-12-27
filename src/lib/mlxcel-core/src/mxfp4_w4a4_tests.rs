// Copyright 2026 Lablup Inc.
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

use crate::fp4_capability::{Fp4KernelVariant, current_variant_available};
use crate::utils::array_to_vec_f32;
use crate::{
    array_equal, astype, dtype, eval, from_slice_f32, from_slice_u32, item_bool, quantized_matmul,
};

const K: usize = 128;
const N: usize = 128;
const GROUP: usize = 32;
const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn e2m1_code(value: f32) -> u8 {
    let sign = if value.is_sign_negative() { 8 } else { 0 };
    let magnitude = value.abs();
    let code = if magnitude <= 0.25 {
        0
    } else if magnitude < 0.75 {
        1
    } else if magnitude <= 1.25 {
        2
    } else if magnitude < 1.75 {
        3
    } else if magnitude <= 2.5 {
        4
    } else if magnitude < 3.5 {
        5
    } else if magnitude <= 5.0 {
        6
    } else {
        7
    };
    sign | code
}

fn quantize_activation(input: &[f32]) -> Vec<f32> {
    let mut output = Vec::with_capacity(input.len());
    for block in input.chunks_exact(GROUP) {
        let amax = block.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let exponent = if amax == 0.0 {
            -127
        } else {
            (amax / 6.0).log2().ceil() as i32
        }
        .clamp(-127, 127);
        let scale = 2.0f32.powi(exponent);
        output.extend(
            block
                .iter()
                .map(|&value| f32::from(E2M1[e2m1_code(value / scale) as usize]) * scale),
        );
    }
    output
}

fn fixture() -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let mut words = Vec::with_capacity(N * K / 8);
    let mut decoded = vec![0.0; N * K];
    let mut scales = Vec::with_capacity(N * K / GROUP);
    for row in 0..N {
        for group in 0..K / GROUP {
            scales.push(125 + ((row + group * 3) % 5) as u32);
        }
        for packed in 0..K / 8 {
            let mut word = 0u32;
            for nibble in 0..8 {
                let col = packed * 8 + nibble;
                let magnitude = 1 + ((row * 7 + col * 5) % 7) as u8;
                let code = magnitude | if (row + col) % 3 == 0 { 8 } else { 0 };
                word |= u32::from(code) << (4 * nibble);
                let exponent = scales[row * (K / GROUP) + col / GROUP] as i32 - 127;
                decoded[row * K + col] = E2M1[code as usize] * 2.0f32.powi(exponent);
            }
            words.push(word);
        }
    }
    (words, scales, decoded)
}

fn activations(rows: usize) -> Vec<f32> {
    (0..rows * K)
        .map(|index| {
            let base = ((index * 17 + index / K * 11) % 101) as f32 - 50.0;
            let mut value = base / 12.0;
            if index % K == 7 {
                value *= 16.0;
            }
            value
        })
        .collect()
}

fn identity_fixture() -> (Vec<u32>, Vec<u32>) {
    let mut words = vec![0u32; N * K / 8];
    for row in 0..N {
        words[row * (K / 8) + row / 8] = 2u32 << (4 * (row % 8));
    }
    (words, vec![127; N * K / GROUP])
}

fn fallback_identity_fixture(k: usize) -> (Vec<u32>, Vec<u32>) {
    assert!(k.is_multiple_of(GROUP));
    let mut words = vec![0u32; N * k / 8];
    for row in 0..k.min(N) {
        words[row * (k / 8) + row / 8] = 2u32 << (4 * (row % 8));
    }
    (words, vec![127; N * k / GROUP])
}

fn codec_values() -> Vec<f32> {
    let mut values = vec![0.0; K];
    values[..16].copy_from_slice(&[
        0.0, -0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -3.5,
        -6.0,
    ]);
    values[32] = 6.000_004;
    values[64] = 96.0;
    values[95] = -65.0;
    values[96] = f32::from_bits(1);
    values
}

fn reference(x: &[f32], weights: &[f32], rows: usize, wrong_scale: bool) -> Vec<f32> {
    let xq = quantize_activation(x);
    let factor = if wrong_scale { 2.0 } else { 1.0 };
    let mut output = vec![0.0; rows * N];
    for row in 0..rows {
        for out in 0..N {
            let mut sum = 0.0f32;
            for inner in 0..K {
                sum += xq[row * K + inner] * weights[out * K + inner] * factor;
            }
            output[row * N + out] = sum;
        }
    }
    output
}

fn relative_error(got: &[f32], want: &[f32]) -> f32 {
    let (numerator, denominator) =
        got.iter()
            .zip(want)
            .fold((0.0f64, 0.0f64), |(num, den), (&got, &want)| {
                (
                    num + f64::from(got - want).powi(2),
                    den + f64::from(want).powi(2),
                )
            });
    (numerator / denominator).sqrt() as f32
}

#[test]
fn mxfp4_w4a4_native_dense_matches_independent_oracle() {
    const CHILD: &str = "MLXCEL_MXFP4_W4A4_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(
            std::env::current_exe().expect("current mlxcel-core test binary"),
        )
        .args([
            "--exact",
            "mxfp4_w4a4_tests::mxfp4_w4a4_native_dense_matches_independent_oracle",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .env("MLXCEL_FP4_MODE", "w4a4")
        .env("MLXCEL_FP4_TRACE", "1")
        .output()
        .expect("spawn isolated MXFP4 W4A4 test");
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        print!("{}", String::from_utf8_lossy(&output.stdout));
        assert!(
            output.status.success(),
            "isolated MXFP4 test failed with {}",
            output.status
        );
        return;
    }
    if !current_variant_available(Fp4KernelVariant::MxDenseBlackwellCutlass) {
        eprintln!("SKIP: no exact native MXFP4 dense image for the current CUDA device");
        return;
    }
    // This exact child process starts with the explicit W4A4 request. MXFP4
    // deliberately has no legacy/auto switch.
    // A one-hot MXFP4 weight makes every output expose one quantized
    // activation value. This checks the production packer's group scales,
    // nibble codes, tie handling, all-zero blocks and exponent transitions
    // independently of GEMM accumulation.
    let (identity_words, identity_scales) = identity_fixture();
    let identity_w = from_slice_u32(&identity_words, &[N as i32, (K / 8) as i32]);
    let identity_s = astype(
        &from_slice_u32(&identity_scales, &[N as i32, (K / GROUP) as i32]),
        dtype::UINT8,
    );
    for dtype in [dtype::FLOAT16, dtype::BFLOAT16] {
        let x = astype(&from_slice_f32(&codec_values(), &[1, K as i32]), dtype);
        let rounded = array_to_vec_f32(&astype(&x, dtype::FLOAT32));
        let expected = astype(
            &from_slice_f32(&quantize_activation(&rounded), &[1, K as i32]),
            dtype,
        );
        let got = unsafe {
            quantized_matmul(
                &x,
                &identity_w,
                &identity_s,
                std::ptr::null(),
                true,
                GROUP as i32,
                4,
                "mxfp4",
            )
        };
        let same = array_equal(&got, &expected, false);
        eval(&same);
        assert!(item_bool(&same), "dtype={dtype}: activation codec mismatch");
    }

    let (words, scale_codes, decoded_weights) = fixture();
    let w = from_slice_u32(&words, &[N as i32, (K / 8) as i32]);
    let scales = astype(
        &from_slice_u32(&scale_codes, &[N as i32, (K / GROUP) as i32]),
        dtype::UINT8,
    );
    for dtype in [dtype::FLOAT16, dtype::BFLOAT16] {
        for rows in [1usize, 8, 32, 33, 512] {
            let x = astype(
                &from_slice_f32(&activations(rows), &[rows as i32, K as i32]),
                dtype,
            );
            // Read back the rounded f16/bf16 values so the independent oracle
            // starts at the exact production input, not the source f32 values.
            let x_host = array_to_vec_f32(&astype(&x, dtype::FLOAT32));
            let y = unsafe {
                quantized_matmul(
                    &x,
                    &w,
                    &scales,
                    std::ptr::null(),
                    true,
                    GROUP as i32,
                    4,
                    "mxfp4",
                )
            };
            eval(&y);
            let again = unsafe {
                quantized_matmul(
                    &x,
                    &w,
                    &scales,
                    std::ptr::null(),
                    true,
                    GROUP as i32,
                    4,
                    "mxfp4",
                )
            };
            let same = array_equal(&y, &again, false);
            eval(&same);
            assert!(
                item_bool(&same),
                "dtype={dtype} rows={rows}: not repeatable"
            );

            let got = array_to_vec_f32(&astype(&y, dtype::FLOAT32));
            let want = reference(&x_host, &decoded_weights, rows, false);
            let wrong = reference(&x_host, &decoded_weights, rows, true);
            let error = relative_error(&got, &want);
            let wrong_error = relative_error(&got, &wrong);
            assert!(
                error < 0.025,
                "dtype={dtype} rows={rows}: relative error {error}"
            );
            assert!(
                error * 10.0 < wrong_error,
                "dtype={dtype} rows={rows}: wrong-scale control did not fail ({error} vs {wrong_error})"
            );
            eprintln!(
                "MXFP4 native dtype={dtype} rows={rows} rel={error:.6} wrong_scale_rel={wrong_error:.6}"
            );
        }
    }

    // The native MMA requires K % 128 == 0. Exercise the actual production
    // dispatcher at the two complete group boundaries adjacent to the
    // oracle's K=31/32/33 and K=63/64/65 packing cases: an explicit W4A4
    // request must decline before launch and preserve the W4A16 result.
    for k in [32usize, 64] {
        let values: Vec<f32> = (0..k).map(|i| (i as f32 - 31.0) / 8.0).collect();
        let x = astype(&from_slice_f32(&values, &[1, k as i32]), dtype::BFLOAT16);
        let rounded = array_to_vec_f32(&astype(&x, dtype::FLOAT32));
        let mut expected_values = vec![0.0; N];
        expected_values[..k].copy_from_slice(&rounded);
        let expected = astype(
            &from_slice_f32(&expected_values, &[1, N as i32]),
            dtype::BFLOAT16,
        );
        let (words, scale_codes) = fallback_identity_fixture(k);
        let w = from_slice_u32(&words, &[N as i32, (k / 8) as i32]);
        let scales = astype(
            &from_slice_u32(&scale_codes, &[N as i32, (k / GROUP) as i32]),
            dtype::UINT8,
        );
        let got = unsafe {
            quantized_matmul(
                &x,
                &w,
                &scales,
                std::ptr::null(),
                true,
                GROUP as i32,
                4,
                "mxfp4",
            )
        };
        let same = array_equal(&got, &expected, false);
        eval(&same);
        assert!(
            item_bool(&same),
            "K={k}: unsupported native shape did not preserve W4A16 output"
        );
        eprintln!("MXFP4 K={k}: native W4A4 declined, W4A16 result preserved");
    }
}
