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

//! Adaptive projected guidance (APG).
//!
//! Classifier-free guidance pushes a prediction along `cond - uncond`. APG
//! (<https://arxiv.org/abs/2410.02416>) adds a reverse momentum to that
//! difference, limits its norm, and splits it into the part parallel to the
//! conditional prediction, which mostly oversaturates, and the orthogonal part.
//!
//! The rounding follows `_apg` in `acemusic/backend/mlx/dit.py` of
//! ACE-Music-V1-Flash (commit d51f48d9): the difference stays in the
//! prediction dtype and norms and projections run in float32.
//!
//! Used by: ACE-Music

use mlxcel_core::{MlxArray, UniquePtr, dtype};

/// Keeps the divisions by a norm finite on an all-zero slice.
const NORM_FLOOR: f32 = 1e-12;

/// Parameters of [`adaptive_projected_guidance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApgParams {
    /// Factor on the previous difference; negative for reverse momentum.
    pub momentum: f64,
    /// Weight of the parallel component.
    pub eta: f64,
    /// Upper bound on the norm of the difference. Must be positive.
    pub norm_threshold: f64,
    /// Guidance scale; 1 returns the conditional prediction.
    pub scale: f64,
}

/// Result of [`adaptive_projected_guidance`].
pub struct ApgOutput {
    /// The guided prediction in float32, zero outside `valid`.
    pub guided: UniquePtr<MlxArray>,
    /// The difference with momentum and before clipping, to pass as `previous`
    /// at the next step.
    pub delta: UniquePtr<MlxArray>,
}

/// Combine a conditional and an unconditional prediction.
///
/// `valid` is a mask broadcastable to the predictions; positions outside it
/// count for no norm and are zero in the result. Norms and projections reduce
/// over `axis`. `previous` is zero at the first step and the `delta` of the
/// previous step afterwards, in the prediction dtype.
#[must_use]
pub fn adaptive_projected_guidance(
    cond: &MlxArray,
    uncond: &MlxArray,
    previous: &MlxArray,
    valid: &MlxArray,
    params: ApgParams,
    axis: i32,
) -> ApgOutput {
    use mlxcel_core::{add, astype, maximum, multiply, multiply_scalar, subtract};
    let native = mlxcel_core::array_dtype(cond);
    let wide = |x: &MlxArray| astype(x, dtype::FLOAT32);
    let full = |value: f32, dt: i32| mlxcel_core::full_f32(&[1], value, dt);
    let norm =
        |x: &MlxArray| mlxcel_core::sqrt(&mlxcel_core::sum_axis(&multiply(x, x), axis, true));
    let valid_native = astype(valid, native);
    let valid_wide = wide(valid);

    let delta = add(
        &subtract(cond, uncond),
        &multiply_scalar(previous, params.momentum as f32),
    );
    let delta = multiply(&delta, &valid_native);

    let delta_norm = astype(&norm(&wide(&delta)), native);
    let factor = mlxcel_core::minimum(
        &full(1.0, native),
        &mlxcel_core::divide(
            &full(params.norm_threshold as f32, native),
            &maximum(&delta_norm, &full(NORM_FLOOR, native)),
        ),
    );
    let clipped = wide(&multiply(&delta, &factor));

    let direction = multiply(&wide(cond), &valid_wide);
    let unit = mlxcel_core::divide(
        &direction,
        &maximum(&norm(&direction), &full(NORM_FLOOR, dtype::FLOAT32)),
    );
    let along = mlxcel_core::sum_axis(&multiply(&clipped, &unit), axis, true);
    let parallel = multiply(&along, &unit);
    let orthogonal = astype(&subtract(&clipped, &parallel), native);
    let update = add(
        &orthogonal,
        &multiply_scalar(&astype(&parallel, native), params.eta as f32),
    );
    let guided = add(cond, &multiply_scalar(&update, (params.scale - 1.0) as f32));
    ApgOutput {
        guided: multiply(&wide(&guided), &valid_wide),
        delta,
    }
}

#[cfg(test)]
#[path = "guidance_tests.rs"]
mod tests;
