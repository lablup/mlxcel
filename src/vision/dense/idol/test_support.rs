// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! Deterministic small weights and comparisons for the IDOL unit tests.
use mlxcel_core::{self as mx, MlxArray, weights::WeightMap};

/// Uniform values in `[-scale, scale)` from a fixed linear congruential stream.
pub(super) fn values(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (2.0 * unit - 1.0) * scale
        })
        .collect()
}

pub(super) struct Weights {
    pub map: WeightMap,
    seed: u64,
}

impl Weights {
    pub fn new() -> Self {
        Self {
            map: WeightMap::new(),
            seed: 1,
        }
    }

    pub fn random(&mut self, key: &str, shape: &[i32], scale: f32) {
        self.seed += 1;
        let count = shape.iter().product::<i32>() as usize;
        self.map.insert(
            key.into(),
            mx::from_slice_f32(&values(self.seed, count, scale), shape),
        );
    }

    pub fn fill(&mut self, key: &str, shape: &[i32], value: f32) {
        self.map
            .insert(key.into(), mx::full_f32(shape, value, mx::dtype::FLOAT32));
    }

    pub fn exact(&mut self, key: &str, data: &[f32], shape: &[i32]) {
        self.map.insert(key.into(), mx::from_slice_f32(data, shape));
    }

    pub fn linear(&mut self, prefix: &str, input: i32, output: i32, bias: bool) {
        let scale = 1.0 / (input as f32).sqrt();
        self.random(&format!("{prefix}.weight"), &[output, input], scale);
        if bias {
            self.random(&format!("{prefix}.bias"), &[output], 0.1);
        }
    }
}

pub(super) fn host(x: &MlxArray) -> Vec<f32> {
    mx::utils::array_to_vec_f32(x)
}

pub(super) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// `||a - b|| / ||b||` in f64.
pub(super) fn relative_error(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    let (mut diff, mut norm) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        diff += (f64::from(*x) - f64::from(*y)).powi(2);
        norm += f64::from(*y).powi(2);
    }
    (diff / norm.max(f64::MIN_POSITIVE)).sqrt()
}
