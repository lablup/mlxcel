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

//! Third-order Adams-Bashforth solver for flow models.
//!
//! The first interval is a midpoint step, the second is AB2 and the rest are
//! AB3. Each step extrapolates the velocity through the last two or three
//! evaluations and integrates that polynomial over the interval exactly, so
//! the grid may be non-uniform. `n` intervals cost `n + 1` evaluations.
//!
//! Port of `acemusic/solver.py` in ACE-Music-V1-Flash
//! (<https://github.com/ACE-Music/ACE-Music-V1-Flash>, commit d51f48d9).
//!
//! Used by: ACE-Music

use anyhow::{Context, Result, bail};
use mlxcel_core::{MlxArray, UniquePtr};

/// Where the solver asks for a velocity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VelocityPoint {
    pub time: f64,
    /// Index of the interval being integrated.
    pub step: usize,
    /// The extra evaluation inside the first interval. It is not on the grid
    /// and does not enter the history, so a velocity function that carries
    /// state between steps (guidance momentum) must not advance it here.
    pub midpoint: bool,
}

/// Weights that integrate, over `[end, start]`, the polynomial through the
/// velocities at `nodes`, divided by the interval length.
///
/// Two-point Gauss-Legendre quadrature is exact here: two or three nodes give
/// a polynomial of degree one or two.
#[must_use]
pub fn ab_weights(nodes: &[f64], start: f64, end: f64) -> Vec<f64> {
    let middle = (start + end) / 2.0;
    let half = (start - end) / 2.0;
    let points = [middle - half / 3f64.sqrt(), middle + half / 3f64.sqrt()];
    nodes
        .iter()
        .enumerate()
        .map(|(index, node)| {
            let basis = |point: &f64| -> f64 {
                nodes
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != index)
                    .map(|(_, other)| (point - other) / (node - other))
                    .product()
            };
            points.iter().map(basis).sum::<f64>() / 2.0
        })
        .collect()
}

/// Integrate from `grid[0]` to the last grid point and return the final state.
///
/// `grid` is strictly decreasing, with at least two points. `velocity` gets the
/// state and the point to evaluate it at, and an error from it ends the solve.
/// The state is evaluated after every update, so the graph of one step never
/// reaches into the next.
pub fn solve_ab3<F>(
    initial: &MlxArray,
    grid: &[f32],
    mut velocity: F,
) -> Result<UniquePtr<MlxArray>>
where
    F: FnMut(&MlxArray, VelocityPoint) -> Result<UniquePtr<MlxArray>>,
{
    if grid.len() < 2 {
        bail!(
            "the solver needs at least two grid points, got {}",
            grid.len()
        );
    }
    if !grid.iter().all(|t| t.is_finite()) || grid.windows(2).any(|w| w[0] <= w[1]) {
        bail!("the solver grid must be finite and strictly decreasing, got {grid:?}");
    }
    let mut state = mlxcel_core::copy(initial);
    let mut history: Vec<(f64, UniquePtr<MlxArray>)> = Vec::with_capacity(3);
    for (step, pair) in grid.windows(2).enumerate() {
        let (time, next) = (f64::from(pair[0]), f64::from(pair[1]));
        let h = time - next;
        let value = velocity(
            &state,
            VelocityPoint {
                time,
                step,
                midpoint: false,
            },
        )?;
        history.truncate(2);
        history.insert(0, (time, value));
        let slope = if step == 0 {
            let middle = advance(&state, &history[0].1, h / 2.0)?;
            velocity(
                &middle,
                VelocityPoint {
                    time: time - h / 2.0,
                    step,
                    midpoint: true,
                },
            )?
        } else {
            let nodes: Vec<f64> = history.iter().map(|(t, _)| *t).collect();
            let weights = ab_weights(&nodes, time, next);
            let mut terms = weights.iter().zip(&history).map(|(w, (_, v))| scale(v, *w));
            let first = terms.next().context("the velocity history is empty")?;
            terms.fold(first, |sum, term| mlxcel_core::add(&sum, &term))
        };
        state = advance(&state, &slope, h)?;
    }
    Ok(state)
}

fn scale(x: &MlxArray, factor: f64) -> UniquePtr<MlxArray> {
    mlxcel_core::multiply_scalar(x, factor as f32)
}

/// `state - h * slope`, evaluated.
fn advance(state: &MlxArray, slope: &MlxArray, h: f64) -> Result<UniquePtr<MlxArray>> {
    let next = mlxcel_core::subtract(state, &scale(slope, h));
    mlxcel_core::try_eval(&next).context("solver step failed")?;
    Ok(next)
}

#[cfg(test)]
#[path = "adams_bashforth_tests.rs"]
mod tests;
