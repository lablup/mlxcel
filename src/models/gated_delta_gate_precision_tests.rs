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

//! The decay gate stays float32 for bf16 activations (#3931).
//!
//! `compute_g` multiplies the float32 `exp(A_log)` by the softplus of the bf16
//! `a + dt_bias`. Upstream promotion makes that product float32; mlxcel's CUDA
//! build types bf16 with f32 as bf16, which rounded the gate to bf16. Near 1
//! the bf16 step is 2^-8, so a long-memory decay of about `0.999` became
//! exactly `1.0`, and the chunked prefill drifted 4 to 13% from the float32
//! recurrence on SenseNova-Loop-9B. Both tests check against host-side f64
//! arithmetic rather than against another device path.

use super::{compute_g, gated_delta_update};
use mlxcel_core::dtype;
use mlxcel_core::utils::array_to_vec_f32;

const T: usize = 512;
const H: usize = 2;
const DK: usize = 16;
const DV: usize = 16;

/// Deterministic values in `[-1, 1)`.
fn filler(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// Round to bf16 on the device and read the rounded values back, so the
/// oracle sees exactly the inputs the device sees.
fn bf16(data: &[f32], shape: &[i32]) -> (mlxcel_core::UniquePtr<mlxcel_core::MlxArray>, Vec<f64>) {
    let array = mlxcel_core::astype(&mlxcel_core::from_slice_f32(data, shape), dtype::BFLOAT16);
    mlxcel_core::eval(&array);
    let values = array_to_vec_f32(&array)
        .into_iter()
        .map(f64::from)
        .collect();
    (array, values)
}

fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Unit-norm rows of width `d`, as Qwen 3.5 l2-normalizes q and k.
fn unit_rows(n_rows: usize, d: usize, seed: u32) -> Vec<f32> {
    let mut data = filler(n_rows * d, seed);
    for row in data.chunks_mut(d) {
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        row.iter_mut().for_each(|x| *x /= norm);
    }
    data
}

/// Per-head `A_log` and bf16 `dt_bias` giving one long-memory head (decay
/// about `0.999`, which bf16 rounds to `1.0`) and one ordinary head.
fn gate_params() -> (Vec<f32>, Vec<f32>) {
    (vec![0.001f32.ln(), 0.05f32.ln()], vec![0.5, 0.25])
}

#[test]
fn compute_g_keeps_a_float32_gate_for_bf16_activations() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (a_log, dt_bias) = gate_params();
    let a_values: Vec<f32> = filler(T * H, 7).iter().map(|x| 0.3 * x).collect();
    let (a, _) = bf16(&a_values, &[1, T as i32, H as i32]);
    let (dt, _) = bf16(&dt_bias, &[H as i32]);
    let a_log_arr = mlxcel_core::from_slice_f32(&a_log, &[H as i32]);

    let g = compute_g(&a_log_arr, &a, &dt);
    mlxcel_core::eval(&g);
    assert_eq!(
        mlxcel_core::array_dtype(&g),
        dtype::FLOAT32,
        "the decay gate must be float32 for bf16 activations"
    );

    // The softplus runs on the bf16 sum, as upstream's does; only its
    // product with exp(A_log) is promoted. The oracle takes that bf16 term
    // from the device and does the rest in f64, so float32 rounding is the
    // only tolerance needed; a bf16 gate is up to 2^-9 off near 1.
    let sp = mlxcel_core::utils::softplus(&mlxcel_core::add(&a, &dt));
    let sp = array_to_vec_f32(&mlxcel_core::astype(&sp, dtype::FLOAT32));
    let got = array_to_vec_f32(&g);
    let mut worst = 0.0f64;
    for (i, &value) in got.iter().enumerate() {
        let want = (-(f64::from(a_log[i % H])).exp() * f64::from(sp[i])).exp();
        worst = worst.max((f64::from(value) - want).abs());
    }
    assert!(
        worst < 2e-6,
        "gate differs from the float32 oracle by {worst}"
    );
}

#[test]
fn gated_delta_prefill_tracks_the_float32_gate_recurrence() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if mlxcel_core::gated_delta_kernel_available() {
        // The Metal kernel stores the gate in the activation dtype by design;
        // this pins the ops fallback (CUDA, CPU), whose chunked scan is f32.
        return;
    }
    let (a_log, dt_bias) = gate_params();
    let (ti, hi, dki, dvi) = (T as i32, H as i32, DK as i32, DV as i32);
    let (q, q_h) = bf16(&unit_rows(T * H, DK, 1), &[1, ti, hi, dki]);
    let (k, k_h) = bf16(&unit_rows(T * H, DK, 2), &[1, ti, hi, dki]);
    let (v, v_h) = bf16(&filler(T * H * DV, 3), &[1, ti, hi, dvi]);
    let a_values: Vec<f32> = filler(T * H, 4).iter().map(|x| 0.3 * x).collect();
    let (a, a_h) = bf16(&a_values, &[1, ti, hi]);
    let b_values: Vec<f32> = filler(T * H, 5).iter().map(|x| x - 0.8).collect();
    let (b, b_h) = bf16(&b_values, &[1, ti, hi]);
    let (dt, dt_h) = bf16(&dt_bias, &[hi]);
    let a_log_arr = mlxcel_core::from_slice_f32(&a_log, &[hi]);

    let (y, _) = gated_delta_update(&q, &k, &v, &a, &b, &a_log_arr, &dt, None, None);
    let y = array_to_vec_f32(&mlxcel_core::astype(&y, dtype::FLOAT32));

    // f64 sequential delta rule on the same bf16 inputs.
    let mut state = vec![0.0f64; H * DV * DK];
    let mut want = vec![0.0f64; T * H * DV];
    for t in 0..T {
        for h in 0..H {
            let r = t * H + h;
            let g = (-(f64::from(a_log[h])).exp() * softplus(a_h[r] + dt_h[h])).exp();
            let beta = 1.0 / (1.0 + (-b_h[r]).exp());
            let s = &mut state[h * DV * DK..(h + 1) * DV * DK];
            let (qr, kr) = (&q_h[r * DK..(r + 1) * DK], &k_h[r * DK..(r + 1) * DK]);
            for dv in 0..DV {
                let row = &mut s[dv * DK..(dv + 1) * DK];
                row.iter_mut().for_each(|x| *x *= g);
                let mem: f64 = row.iter().zip(kr).map(|(x, k)| x * k).sum();
                let delta = (v_h[r * DV + dv] - mem) * beta;
                row.iter_mut().zip(kr).for_each(|(x, k)| *x += k * delta);
                want[r * DV + dv] = row.iter().zip(qr).map(|(x, q)| x * q).sum();
            }
        }
    }
    let err: f64 = y
        .iter()
        .zip(&want)
        .map(|(&a, b)| (f64::from(a) - b).powi(2))
        .sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    let rel = (err / norm).sqrt();
    eprintln!("prefill output vs the f64 recurrence: relative L2 {rel}");
    // Measured on GB10 (CUDA): 3.6e-3 with the float32 gate, the bf16
    // output rounding; 3.25e-2 with the bf16 gate this replaces.
    assert!(
        rel < 1e-2,
        "prefill output is {rel} (relative L2) from the f64 recurrence"
    );
}
