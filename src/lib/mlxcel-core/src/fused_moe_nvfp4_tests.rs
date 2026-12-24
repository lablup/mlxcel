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

//! The fused NVFP4 MoE experts op (`fused_moe_nvfp4`, CUDA overlay
//! `quantized/fused_moe.cpp`). Contracts checked here:
//!
//! - It is reported available only on a compute capability 12.x device, and
//!   everywhere else it returns an error instead of running, so a caller can
//!   always fall back to the unfused path.

use super::*;

/// A well-formed Gemma 4-shaped call: T token rows, E experts, K top-k,
/// H hidden, I expert width. Values are zero; only shapes and dtypes matter
/// to the paths these tests take.
struct MoeArgs {
    x: UniquePtr<MlxArray>,
    ids: UniquePtr<MlxArray>,
    weights: UniquePtr<MlxArray>,
    w_gate: UniquePtr<MlxArray>,
    s_gate: UniquePtr<MlxArray>,
    w_up: UniquePtr<MlxArray>,
    s_up: UniquePtr<MlxArray>,
    w_down: UniquePtr<MlxArray>,
    s_down: UniquePtr<MlxArray>,
    gs_gate: UniquePtr<MlxArray>,
    gs_up: UniquePtr<MlxArray>,
    gs_down: UniquePtr<MlxArray>,
    in13: UniquePtr<MlxArray>,
    in2: UniquePtr<MlxArray>,
}

fn moe_args(t: i32, e: i32, k: i32, h: i32, i: i32) -> MoeArgs {
    let ids: Vec<i32> = (0..t * k).map(|p| p % e).collect();
    MoeArgs {
        x: zeros(&[t, h], dtype::BFLOAT16),
        ids: from_slice_i32(&ids, &[t, k]),
        weights: zeros(&[t, k], dtype::BFLOAT16),
        w_gate: zeros(&[e, i, h / 8], dtype::UINT32),
        s_gate: zeros(&[e, i, h / 16], dtype::UINT8),
        w_up: zeros(&[e, i, h / 8], dtype::UINT32),
        s_up: zeros(&[e, i, h / 16], dtype::UINT8),
        w_down: zeros(&[e, h, i / 8], dtype::UINT32),
        s_down: zeros(&[e, h, i / 16], dtype::UINT8),
        gs_gate: zeros(&[e], dtype::FLOAT32),
        gs_up: zeros(&[e], dtype::FLOAT32),
        gs_down: zeros(&[e], dtype::FLOAT32),
        in13: from_slice_f32(&[1.0], &[1]),
        in2: from_slice_f32(&[1.0], &[1]),
    }
}

fn call(a: &MoeArgs, activation: i32) -> Result<UniquePtr<MlxArray>, cxx::Exception> {
    fused_moe_nvfp4(
        &a.x, &a.ids, &a.weights, &a.w_gate, &a.s_gate, &a.w_up, &a.s_up, &a.w_down, &a.s_down,
        &a.gs_gate, &a.gs_up, &a.gs_down, &a.in13, &a.in2, activation,
    )
}

#[test]
fn fused_moe_nvfp4_is_available_only_on_compute_capability_12() {
    let major = crate::cuda_arch::cuda_compute_capability().map(|c| c.0);
    if major != Some(12) {
        assert!(
            !fused_moe_nvfp4_available(),
            "reported available on compute capability {major:?}"
        );
    }
}

#[test]
fn fused_moe_nvfp4_errors_when_not_available() {
    if fused_moe_nvfp4_available() {
        eprintln!("skipping fused_moe_nvfp4_errors_when_not_available: the op is available here");
        return;
    }
    let a = moe_args(2, 8, 2, 256, 128);
    for activation in [0, 1] {
        assert!(
            call(&a, activation).is_err(),
            "activation {activation} did not error"
        );
    }
}
