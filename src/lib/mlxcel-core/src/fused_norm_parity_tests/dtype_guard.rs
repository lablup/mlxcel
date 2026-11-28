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

//! The fused launcher accepts f32, f16 and bf16 only (issue #3518).
//!
//! Before #3518 the launcher checked that `x` and `residual` shared a dtype but
//! not which one, so an int32 call was accepted and built a node; on CUDA its
//! vector width would have come from `size_of(promote_types(...))`. The
//! launcher now refuses, on every backend, before it picks a port, and
//! `fused_add_rms_norm_eligible` answers false first, so the model path, which
//! `expect`s the launcher result, never reaches the throw.
//!
//! Nothing here is evaluated: the refusal happens while the node would be
//! built, so these run without a GPU.

use super::*;

/// Unevaluated zeros on the CPU stream: MLX refuses to build an f64 or complex
/// array on the GPU device, and the launcher checks dtypes before it looks at
/// the device.
fn cpu_zeros(shape: &[i32], dt: i32) -> UniquePtr<MlxArray> {
    zeros_stream(shape, dt, &new_stream_on_device(false))
}

/// The launcher result for `[2, 8]` activations in `act` under an `[8]` weight
/// in `weight`, and whether the model path would have taken the fused branch.
fn launch(act: i32, weight: i32) -> (Result<(), String>, bool, bool) {
    let (x, residual, w) = (
        cpu_zeros(&[2, 8], act),
        cpu_zeros(&[2, 8], act),
        cpu_zeros(&[8], weight),
    );
    let mut normed = UniquePtr::null();
    let mut new_residual = UniquePtr::null();
    let launched =
        crate::fused_add_rms_norm(&x, &residual, &w, EPS, 0.0, &mut normed, &mut new_residual)
            .map_err(|error| error.to_string());
    (
        launched,
        crate::layers::fused_add_rms_norm_inputs_eligible(&x, &residual, &w),
        crate::layers::fused_add_rms_norm_eligible(&x, &residual, &w),
    )
}

#[test]
fn fused_add_rms_norm_refuses_a_non_float_dtype() {
    for (label, act, weight) in [
        ("int32 under f32", dtype::INT32, dtype::FLOAT32),
        ("f64 under f32", dtype::FLOAT64, dtype::FLOAT32),
        ("f32 under int32", dtype::FLOAT32, dtype::INT32),
        ("complex64 under f32", dtype::COMPLEX64, dtype::FLOAT32),
    ] {
        let (launched, inputs_eligible, eligible) = launch(act, weight);
        match launched {
            Err(message) => assert!(
                message.contains("float32, float16 or bfloat16"),
                "{label}: refused with {message:?}"
            ),
            Ok(()) => panic!("{label}: the launcher accepted it"),
        }
        assert!(!inputs_eligible, "{label}: the inputs pass eligibility");
        assert!(!eligible, "{label}: the model path would take the launcher");
    }
}

/// The guard is on the dtype alone: the same shapes in the three float dtypes
/// stay eligible, in every activation and weight pairing.
#[test]
fn fused_add_rms_norm_keeps_every_float_pair_eligible() {
    for act in [dtype::FLOAT32, dtype::FLOAT16, dtype::BFLOAT16] {
        for weight in [dtype::FLOAT32, dtype::FLOAT16, dtype::BFLOAT16] {
            let x = cpu_zeros(&[2, 8], act);
            let w = cpu_zeros(&[8], weight);
            assert!(
                crate::layers::fused_add_rms_norm_inputs_eligible(&x, &x, &w),
                "dtype {act} under a dtype {weight} weight is no longer eligible"
            );
        }
    }
}
