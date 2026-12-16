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

//! Element-wise and codec ops whose result is defined exactly, so the default
//! device must give MLX's CPU backend's answer. Each case is one that a GPU
//! port got wrong.

use crate::{dtype, ffi};

fn on_cpu<T>(f: impl FnOnce() -> T) -> T {
    let _cpu = crate::streams::DefaultDeviceGuard::cpu();
    f()
}

fn f32s(a: &ffi::MlxArray) -> Vec<f32> {
    let a = ffi::astype(a, dtype::FLOAT32);
    ffi::eval(&a);
    crate::utils::array_to_vec_f32(&a)
}

/// A large negative logit keeps its tiny sigmoid. ROCm formed `1 - sigmoid(|x|)`,
/// which is exactly 0 from about x = -17, so MoE routers that renormalize
/// such scores (Flint, Laguna) divided zero by their epsilon.
#[test]
fn sigmoid_of_a_large_negative_input_is_not_zero() {
    let _device = crate::streams::lock_default_device();
    let xs = [-46.0f32, -20.0, -5.0, 0.0, 3.0, 30.0];
    let run = || f32s(&ffi::sigmoid(&ffi::from_slice_f32(&xs, &[xs.len() as i32])));
    let (got, want) = (run(), on_cpu(run));
    for ((x, g), w) in xs.iter().zip(&got).zip(&want) {
        assert!(
            (g - w).abs() <= w.abs() * 1e-5,
            "sigmoid({x}) = {g}, CPU {w}"
        );
    }
    assert!(got[0] > 0.0, "sigmoid(-46) must be about 1e-20");
}

/// Affine quantization stores MLX's codes, scales and biases (the scale signed
/// so the larger-magnitude edge is exact, a group whose edge rounds to code 0
/// biased by 0), for every bit width the KV and latent caches use.
#[test]
fn affine_quantize_matches_the_cpu_codec() {
    let _device = crate::streams::lock_default_device();
    let (rows, cols) = (6, 128);
    let values: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32 * 0.731).sin() * 3.0) + if i % 128 < 64 { 0.5 } else { -1.25 })
        .collect();
    for bits in [2, 3, 4, 5, 6, 8] {
        let run = || {
            let w = ffi::from_slice_f32(&values, &[rows, cols]);
            let q = ffi::quantize_weights(&w, 64, bits);
            let packed = ffi::quantized_weights_w(&q);
            ffi::eval(&packed);
            (
                ffi::array_to_raw_bytes(&packed),
                f32s(&ffi::quantized_weights_scales(&q)),
                f32s(&ffi::quantized_weights_biases(&q)),
            )
        };
        let (got, want) = (run(), on_cpu(run));
        assert_eq!(got.1, want.1, "{bits}-bit scales");
        assert_eq!(got.2, want.2, "{bits}-bit biases");
        assert_eq!(got.0, want.0, "{bits}-bit codes");
    }
}
