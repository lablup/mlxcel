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

//! Expected values come from mlx-vlm e8035ae
//! (`tests/fixtures/flux3/generate_flux3_unit_fixtures.py`, mlx 0.32.5, CUDA).

use super::*;
use crate::imagegen::testing::{assert_noise_head, noise_checksum_is_exact};

/// Upstream `timesteps(16, 6.93).tolist()`.
const TIMESTEPS_16: [f32; 17] = [
    1.0, 0.99047166, 0.9798021, 0.96777314, 0.9541074, 0.9384464, 0.9203186, 0.8990919, 0.8738966,
    0.8435055, 0.8061264, 0.75903606, 0.69788516, 0.61527073, 0.49748743, 0.31600547, 0.0,
];

/// The first eight values of `normal((1, 16, 128), key(42))` through bf16,
/// and the sum of all 2048.
const NOISE_HEAD: [f32; 8] = [
    0.00011253357,
    -0.10205078,
    1.078125,
    -2.125,
    -2.3125,
    0.15039062,
    -0.0005378723,
    -0.6875,
];
const NOISE_SUM: f64 = 1.3665170669555664;

#[test]
fn the_schedule_matches_upstream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Bit-identical on CUDA, where the values were drawn; elementwise f32
    // division may differ in the last bit on other backends.
    let max_ulps = if noise_checksum_is_exact() { 0 } else { 2 };
    assert_noise_head(
        &timesteps(16, 6.93).unwrap(),
        &TIMESTEPS_16,
        0,
        max_ulps,
        "timesteps",
    );
    // One step goes straight from 1 to 0.
    assert_eq!(timesteps(1, 6.93).unwrap(), [1.0, 0.0]);
    // alpha 1 is the identity schedule.
    let identity = timesteps(4, 1.0).unwrap();
    assert_eq!(identity, [1.0, 0.75, 0.5, 0.25, 0.0]);
    // The schedule is monotone for a long run too.
    let long = timesteps(1000, 6.93).unwrap();
    assert_eq!(long.len(), 1001);
    assert!(long.windows(2).all(|w| w[0] > w[1]));
}

#[test]
fn bad_schedules_are_errors() {
    for (steps, alpha) in [
        (0, 6.93),
        (16, 0.0),
        (16, -1.0),
        (16, f64::NAN),
        (16, f64::INFINITY),
    ] {
        assert!(timesteps(steps, alpha).is_err(), "{steps} {alpha}");
    }
}

#[test]
fn image_and_reference_ids_on_a_3x4_grid() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // 48x64 pixels is a 3x4 token grid.
    let ids = image_ids(48, 64, None, 0.5);
    assert_eq!(mlxcel_core::array_shape(&ids), vec![12, 4]);
    let v = f32_values(&ids);
    let row = |i: usize| &v[i * 4..i * 4 + 4];
    assert_eq!(row(0), [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(row(1), [0.0, 0.0, 0.5, 0.0]);
    assert_eq!(row(4), [0.0, 0.5, 0.0, 0.0]);
    assert_eq!(row(11), [0.0, 1.0, 1.5, 0.0]);
    // Reference r adds -1 - r on the last axis.
    let r0 = f32_values(&image_ids(48, 64, Some(0), 0.5));
    let r2 = f32_values(&image_ids(48, 64, Some(2), 0.5));
    assert_eq!(&r0[44..48], [0.0, 1.0, 1.5, -1.0]);
    assert_eq!(&r2[44..48], [0.0, 1.0, 1.5, -3.0]);
    // The scale is the config's.
    let unscaled = f32_values(&image_ids(48, 64, None, 1.0));
    assert_eq!(&unscaled[44..48], [0.0, 2.0, 3.0, 0.0]);
}

#[test]
fn initial_noise_is_upstreams() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let noise = initial_noise(42, 1, 64, 64, 128);
    assert_eq!(mlxcel_core::array_shape(&noise), vec![1, 16, 128]);
    assert_eq!(mlxcel_core::array_dtype(&noise), dtype::FLOAT32);
    let v = f32_values(&noise);
    assert_noise_head(&v[..8], &NOISE_HEAD, 16, 1, "noise head");
    let sum: f64 = v.iter().map(|x| f64::from(*x)).sum();
    if noise_checksum_is_exact() {
        // Bit-identical to upstream's draw on CUDA.
        assert_eq!(v[..8], NOISE_HEAD);
        assert!((sum - NOISE_SUM).abs() < 1e-9, "sum {sum}");
    }
    // Every value is a bf16.
    assert!(v.iter().all(|x| x.to_bits() & 0xffff == 0));
    // A batch draws one tensor: its first image is not the single draw.
    let batch = f32_values(&initial_noise(42, 2, 64, 64, 128));
    assert_eq!(batch.len(), 2 * v.len());
}
