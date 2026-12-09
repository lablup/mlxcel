// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! Rectified-flow Euler sampling with IDOL's guidance convention
//! (mlx-vlm `mlx_vlm/models/idol/sampler.py::sample_flow`).
use super::denoiser::{Condition, Denoiser};
use super::layers::{Array, F32, mul_scalar};
use anyhow::{Result, ensure};
use mlxcel_core::{self as mx, MlxArray};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingOptions {
    pub steps: usize,
    pub cfg_strength: f64,
    pub rescale_t: f64,
    pub batch_cfg: bool,
}

impl Default for SamplingOptions {
    fn default() -> Self {
        Self {
            steps: 50,
            cfg_strength: 3.0,
            rescale_t: 3.0,
            batch_cfg: false,
        }
    }
}

impl SamplingOptions {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.steps >= 1, "steps must be a positive integer");
        ensure!(
            self.rescale_t.is_finite() && self.rescale_t > 0.0,
            "rescale_t must be positive and finite"
        );
        ensure!(
            self.cfg_strength.is_finite() && self.cfg_strength >= 0.0,
            "cfg_strength must be nonnegative and finite"
        );
        Ok(())
    }
}

/// `np.linspace(1, 0, steps + 1)` warped by `rescale_t * t / (1 + (rescale_t - 1) * t)`,
/// in f64 like NumPy.
pub fn time_grid(steps: usize, rescale_t: f64) -> Vec<f64> {
    let step = -1.0 / steps as f64;
    (0..=steps)
        .map(|i| {
            if i == steps {
                0.0
            } else {
                i as f64 * step + 1.0
            }
        })
        .map(|t| rescale_t * t / (1.0 + (rescale_t - 1.0) * t))
        .collect()
}

/// The network the sampler integrates. Implemented by [`Denoiser`]; tests
/// substitute closed-form velocities.
pub trait VelocityModel {
    fn velocity(
        &self,
        latent: &MlxArray,
        camera: &MlxArray,
        t: &MlxArray,
        cond: &Condition,
    ) -> Result<(Array, Array)>;
}

impl VelocityModel for Denoiser {
    fn velocity(
        &self,
        latent: &MlxArray,
        camera: &MlxArray,
        t: &MlxArray,
        cond: &Condition,
    ) -> Result<(Array, Array)> {
        self.forward(latent, camera, t, cond)
    }
}

fn rows(x: &MlxArray, start: i32, stop: i32) -> Array {
    let mut s = mx::array_shape(x);
    let mut begin = vec![0; s.len()];
    begin[0] = start;
    s[0] = stop;
    mx::slice(x, &begin, &s)
}

/// `(1 + cfg) * v_cond - cfg * v_zero`.
fn guide(positive: &MlxArray, negative: &MlxArray, cfg: f64) -> Array {
    mx::subtract(&mul_scalar(positive, 1.0 + cfg), &mul_scalar(negative, cfg))
}

/// Integrate from the noise `latent` and `camera` at `t = 1` down to `t = 0`.
/// Guidance runs against an all-zero condition, as upstream does.
pub fn sample_flow(
    model: &dyn VelocityModel,
    latent: Array,
    camera: Array,
    cond: &Condition,
    options: &SamplingOptions,
) -> Result<(Array, Array)> {
    options.validate()?;
    let n = mx::array_shape(&latent)[0];
    let negative = cond.zeros_like();
    let cfg = options.cfg_strength;
    let both = (options.batch_cfg && cfg > 0.0).then(|| cond.concat(&negative));
    let ts = time_grid(options.steps, options.rescale_t);
    let (mut latent, mut camera) = (latent, camera);
    for i in 0..options.steps {
        let t = mx::full_f32(&[n], (1000.0 * ts[i]) as f32, F32);
        let (v_latent, v_camera) = if let Some(both) = &both {
            let (v_latent, v_camera) = model.velocity(
                &mx::concatenate(&latent, &latent, 0),
                &mx::concatenate(&camera, &camera, 0),
                &mx::concatenate(&t, &t, 0),
                both,
            )?;
            (
                guide(&rows(&v_latent, 0, n), &rows(&v_latent, n, 2 * n), cfg),
                guide(&rows(&v_camera, 0, n), &rows(&v_camera, n, 2 * n), cfg),
            )
        } else {
            let (v_latent, v_camera) = model.velocity(&latent, &camera, &t, cond)?;
            if cfg > 0.0 {
                let (n_latent, n_camera) = model.velocity(&latent, &camera, &t, &negative)?;
                (
                    guide(&v_latent, &n_latent, cfg),
                    guide(&v_camera, &n_camera, cfg),
                )
            } else {
                (v_latent, v_camera)
            }
        };
        let dt = ts[i] - ts[i + 1];
        latent = mx::subtract(&latent, &mul_scalar(&v_latent, dt));
        camera = mx::subtract(&camera, &mul_scalar(&v_camera, dt));
        mx::eval(&latent);
        mx::eval(&camera);
    }
    Ok((latent, camera))
}

#[cfg(test)]
#[path = "sampler_tests.rs"]
mod tests;
