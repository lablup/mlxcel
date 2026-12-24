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

use super::packed_prefill_candidate;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

#[test]
fn packed_prefill_excludes_decode_masked_partial_and_parity_blocks() {
    assert!(packed_prefill_candidate(2, 128, 128, false, false));
    assert!(!packed_prefill_candidate(1, 128, 128, false, false));
    assert!(!packed_prefill_candidate(2, 64, 128, false, false));
    assert!(!packed_prefill_candidate(2, 128, 12, false, false));
    assert!(!packed_prefill_candidate(2, 128, 128, true, false));
    // Also covers preserve_precision: that branch used to drop the parity
    // flag at the FFI boundary because it needs no per-step rounding.
    assert!(!packed_prefill_candidate(512, 128, 128, false, true));
}

fn random(shape: &[i32], low: f32, high: f32, dt: i32, seed: u64) -> UniquePtr<MlxArray> {
    let key = mlxcel_core::random_key(seed);
    // SAFETY: the key stays alive through the call.
    unsafe { mlxcel_core::random_uniform(low, high, shape, dt, &*key) }
}

fn assert_same_bytes(a: &MlxArray, b: &MlxArray, what: &str) {
    assert_eq!(mlxcel_core::array_shape(a), mlxcel_core::array_shape(b));
    assert_eq!(mlxcel_core::array_dtype(a), mlxcel_core::array_dtype(b));
    let a = mlxcel_core::array_to_raw_bytes(a);
    let b = mlxcel_core::array_to_raw_bytes(b);
    assert_eq!(a.len(), b.len());
    if let Some(i) = a.iter().zip(&b).position(|(x, y)| x != y) {
        panic!("{what} differs at byte {i}: {} vs {}", a[i], b[i]);
    }
}

/// The original unmasked kernel is the reference, including its simd_sum.
/// Use the two FFI entry points directly so the process-wide kill switch
/// cannot make a fallback-vs-fallback comparison pass.
#[test]
fn packed_prefill_matches_generic_output_and_state_bytes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !mlxcel_core::gated_delta_kernel_available() {
        return;
    }
    // (Hk, Hv, Dv): Qwen 3.5 2B, 4B and 27B, then a layout with other values
    // for every dimension the kernel indexes by.
    for (hk, hv, dv) in [(16, 16, 128), (16, 32, 128), (16, 48, 128), (2, 6, 24)] {
        for t in [2, 7, 16, 512] {
            let b = if t < 16 { 3 } else { 1 };
            for (dt, st, precise) in [
                (dtype::FLOAT32, dtype::FLOAT32, false),
                (dtype::FLOAT16, dtype::FLOAT32, true),
                (dtype::BFLOAT16, dtype::FLOAT32, true),
                (dtype::FLOAT16, dtype::FLOAT32, false),
                (dtype::FLOAT16, dtype::FLOAT16, false),
                (dtype::BFLOAT16, dtype::FLOAT32, false),
                (dtype::BFLOAT16, dtype::BFLOAT16, false),
            ] {
                let q = random(&[b, t, hk, 128], -0.08, 0.08, dt, 1);
                let k = random(&[b, t, hk, 128], -0.08, 0.08, dt, 2);
                let v = random(&[b, t, hv, dv], -0.5, 0.5, dt, 3);
                let g = random(&[b, t, hv], 0.85, 1.0, dtype::FLOAT32, 4);
                let beta = random(&[b, t, hv], 0.0, 1.0, dt, 5);
                let state = random(&[b, hv, dv, 128], -0.1, 0.1, st, 6);
                let (mut y, mut s) = (UniquePtr::null(), UniquePtr::null());
                let (mut y_ref, mut s_ref) = (UniquePtr::null(), UniquePtr::null());
                // SAFETY: all inputs have the unmasked scalar-gate layout.
                unsafe {
                    let packed = mlxcel_core::metal_gated_delta_forward_prefill(
                        &q, &k, &v, &g, &beta, &state, precise, &mut y, &mut s,
                    );
                    assert!(packed);
                    let generic = if precise {
                        mlxcel_core::metal_gated_delta_forward_precise
                    } else {
                        mlxcel_core::metal_gated_delta_forward
                    };
                    generic(
                        &q,
                        &k,
                        &v,
                        &g,
                        &beta,
                        &state,
                        std::ptr::null(),
                        &mut y_ref,
                        &mut s_ref,
                    );
                }
                let case = format!(
                    "T={t}, Hk={hk}, Hv={hv}, Dv={dv}, dtype={dt}, state={st}, precise={precise}"
                );
                assert_same_bytes(&y_ref, &y, &format!("{case} output"));
                assert_same_bytes(&s_ref, &s, &format!("{case} state"));
            }
        }
    }
}

#[test]
fn packed_prefill_rejects_unsupported_gates_and_dv() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !mlxcel_core::gated_delta_kernel_available() {
        return;
    }
    let x = mlxcel_core::zeros(&[1, 2, 1, 128], dtype::BFLOAT16);
    let beta = mlxcel_core::zeros(&[1, 2, 1], dtype::BFLOAT16);
    let scalar = |dt| mlxcel_core::zeros(&[1, 2, 1], dt);
    for (gate, dv, state, precise) in [
        // A vector gate.
        (
            mlxcel_core::zeros(&[1, 2, 1, 128], dtype::FLOAT32),
            128,
            dtype::FLOAT32,
            true,
        ),
        // A half-precision gate, and a half-precision state on the precise
        // entry, which must not be widened or rounded.
        (scalar(dtype::BFLOAT16), 128, dtype::FLOAT32, true),
        (scalar(dtype::FLOAT32), 128, dtype::BFLOAT16, true),
        // Dv that does not fill the last SIMD group.
        (scalar(dtype::FLOAT32), 12, dtype::FLOAT32, false),
    ] {
        let v = mlxcel_core::zeros(&[1, 2, 1, dv], dtype::BFLOAT16);
        let state = mlxcel_core::zeros(&[1, 1, dv, 128], state);
        let (mut y, mut s) = (UniquePtr::null(), UniquePtr::null());
        // SAFETY: one head, matching q/k/v and state, scalar or vector gate.
        let packed = unsafe {
            mlxcel_core::metal_gated_delta_forward_prefill(
                &x, &x, &v, &gate, &beta, &state, precise, &mut y, &mut s,
            )
        };
        assert!(!packed);
        mlxcel_core::eval(&y);
    }
}
