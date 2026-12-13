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

//! Snake activation, `x + gain * sin(alpha * x)^2`.
//!
//! Loading the parameters, their log scale and any epsilon stay with the model.
//!
//! Used by: Kokoro iSTFTNet generator, Qwen3-Omni code2wav, ACE-Music decoder.

use mlxcel_core::{MlxArray, UniquePtr};

/// How the squared sine is scaled. Multiplying by a reciprocal and dividing
/// round differently, and checkpoints were trained with either form.
#[derive(Clone, Copy)]
pub(crate) enum SnakeGain<'a> {
    /// `sin(alpha * x)^2 * gain`.
    Multiply(&'a MlxArray),
    /// `sin(alpha * x)^2 / gain`.
    Divide(&'a MlxArray),
}

/// Snake activation of `x`; `alpha` and the gain broadcast against `x`.
///
/// Every operation runs in the promoted dtype of its operands, so a half
/// precision input rounds at each step.
///
/// Used by: Kokoro iSTFTNet generator, Qwen3-Omni code2wav.
pub(crate) fn snake(x: &MlxArray, alpha: &MlxArray, gain: SnakeGain<'_>) -> UniquePtr<MlxArray> {
    let wave = mlxcel_core::sin(&mlxcel_core::multiply(x, alpha));
    let power = mlxcel_core::multiply(&wave, &wave);
    let scaled = match gain {
        SnakeGain::Multiply(gain) => mlxcel_core::multiply(&power, gain),
        SnakeGain::Divide(gain) => mlxcel_core::divide(&power, gain),
    };
    mlxcel_core::add(x, &scaled)
}

/// [`snake`] with a multiplied gain, computed in f32 in one kernel and rounded
/// once to the dtype of `x`.
///
/// For half precision input this is more accurate than the separate operations
/// and allocates only the result. `alpha` and `gain` must broadcast to the shape
/// of `x`.
///
/// Used by: ACE-Music decoder.
pub(crate) fn snake_fused(x: &MlxArray, alpha: &MlxArray, gain: &MlxArray) -> UniquePtr<MlxArray> {
    mlxcel_core::compiled_snake(x, alpha, gain)
}

#[cfg(test)]
#[path = "snake_tests.rs"]
mod snake_tests;
