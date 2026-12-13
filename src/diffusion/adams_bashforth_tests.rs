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

use super::*;
use crate::imagegen::scheduler::FlowMatchEulerDiscrete;
use crate::imagegen::testing::values;
use crate::models::embedding_test_support::mlx_test_guard;
use serde_json::Value;

fn refs() -> Value {
    serde_json::from_str(include_str!("../../tests/fixtures/diffusion/ab3_apg.json")).unwrap()
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn scalar(value: f32) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_f32(&[value], &[1])
}

fn close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tolerance, "{a:?} vs {b:?}");
    }
}

#[test]
fn weights_match_the_reference_and_the_uniform_formula() {
    let refs = refs();
    let grid = numbers(&refs["grid"]);
    let two = ab_weights(&[grid[1], grid[0]], grid[1], grid[2]);
    close(&two, &numbers(&refs["weights_ab2"]), 1e-12);
    let three = ab_weights(&[grid[2], grid[1], grid[0]], grid[2], grid[3]);
    close(&three, &numbers(&refs["weights_ab3"]), 1e-12);

    // The textbook coefficients on a uniform grid.
    let uniform = ab_weights(&[0.5, 0.6, 0.7], 0.5, 0.4);
    close(&uniform, &[23.0 / 12.0, -16.0 / 12.0, 5.0 / 12.0], 1e-12);
}

/// Equal to the reference grid up to f32 rounding, so there is one schedule.
#[test]
fn static_shift_sigmas_are_the_reference_grid() {
    let grid = numbers(&refs()["grid"]);
    let sigmas = FlowMatchEulerDiscrete::static_shift(15, 3.0).unwrap();
    let sigmas: Vec<f64> = sigmas.sigmas().iter().map(|s| f64::from(*s)).collect();
    let off = sigmas.iter().zip(&grid).filter(|(a, b)| a != b).count();
    println!("{off} of {} grid points differ", grid.len());
    close(&sigmas, &grid, 1.2e-7);
}

#[test]
fn solve_matches_the_reference_trajectory() {
    let _guard = mlx_test_guard();
    let refs = refs();
    let grid: Vec<f32> = numbers(&refs["grid"]).iter().map(|t| *t as f32).collect();
    let mut points = Vec::new();
    let initial = mlxcel_core::from_slice_f32(&[1.0, -0.5], &[2]);
    let end = solve_ab3(&initial, &grid, |x, point| {
        points.push(point);
        let scaled = mlxcel_core::multiply_scalar(x, (3.0 * point.time).sin() as f32);
        Ok(mlxcel_core::add(&scaled, &scalar(point.time as f32)))
    })
    .unwrap();
    let end: Vec<f64> = values(&end).iter().map(|v| f64::from(*v)).collect();
    close(&end, &numbers(&refs["final"]), 1e-6);

    let want = refs["evaluations"].as_array().unwrap();
    assert_eq!(points.len(), 16);
    assert_eq!(points.len(), want.len());
    assert_eq!(points.iter().filter(|p| p.midpoint).count(), 1);
    for (point, want) in points.iter().zip(want) {
        assert!((point.time - want[0].as_f64().unwrap()).abs() < 1e-12);
        assert_eq!(point.step as u64, want[1].as_u64().unwrap());
        assert_eq!(point.midpoint, want[2].as_bool().unwrap());
    }
}

/// Third order: a velocity that is linear in time is integrated exactly from
/// the first step, on a grid that is not uniform.
#[test]
fn linear_velocity_is_integrated_exactly() {
    let _guard = mlx_test_guard();
    let grid = [1.0, 0.9, 0.6, 0.35, 0.0];
    let end = solve_ab3(&scalar(0.0), &grid, |_, p| Ok(scalar(2.0 * p.time as f32))).unwrap();
    assert!((values(&end)[0] + 1.0).abs() < 1e-6);
}

#[test]
fn an_error_from_the_velocity_ends_the_solve() {
    let _guard = mlx_test_guard();
    let mut calls = 0;
    let error = solve_ab3(&scalar(0.0), &[1.0, 0.5, 0.0], |_, _| {
        calls += 1;
        if calls == 3 {
            bail!("stopped");
        }
        Ok(scalar(1.0))
    })
    .err()
    .unwrap();
    assert_eq!(error.to_string(), "stopped");
    assert_eq!(calls, 3);
}

#[test]
fn unusable_grids_are_refused() {
    let _guard = mlx_test_guard();
    for grid in [
        &[1.0][..],
        &[],
        &[0.0, 1.0],
        &[1.0, 0.5, 0.5],
        &[1.0, f32::NAN, 0.0],
    ] {
        assert!(solve_ab3(&scalar(0.0), grid, |_, _| Ok(scalar(0.0))).is_err());
    }
}
