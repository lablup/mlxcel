// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
use super::super::test_support::{host, max_abs_diff};
use super::*;
use std::cell::Cell;

/// `v = x + mean(feature1)`: the guidance acts only on the condition term.
struct Shift {
    calls: Cell<usize>,
}

impl VelocityModel for Shift {
    fn velocity(
        &self,
        latent: &MlxArray,
        camera: &MlxArray,
        t: &MlxArray,
        cond: &Condition,
    ) -> Result<(Array, Array)> {
        self.calls.set(self.calls.get() + 1);
        assert_eq!(mx::array_shape(t)[0], mx::array_shape(latent)[0]);
        let b = mx::array_shape(&cond.feature1)[0];
        let m = mx::reshape(
            &mx::mean_axis(&mx::reshape(&cond.feature1, &[b, -1]), 1, true),
            &[b, 1, 1],
        );
        Ok((mx::add(latent, &m), mx::add(camera, &m)))
    }
}

fn condition(value: f32) -> Condition {
    Condition {
        feature1: mx::full_f32(&[1, 3, 2], value, F32),
        feature2: mx::full_f32(&[1, 3, 1], 0.0, F32),
    }
}

#[test]
fn time_grid_is_numpy_linspace_warped_by_rescale_t() {
    // rescale 3, 4 steps: t' = 3t / (1 + 2t) at t = 1, .75, .5, .25, 0.
    let ts = time_grid(4, 3.0);
    let expected = [1.0, 2.25 / 2.5, 1.5 / 2.0, 0.75 / 1.5, 0.0];
    for (a, b) in ts.iter().zip(expected) {
        assert!((a - b).abs() < 1e-15, "{ts:?}");
    }
    // One step goes straight from 1 to 0; rescale 1 leaves the grid linear.
    assert_eq!(time_grid(1, 3.0), [1.0, 0.0]);
    assert_eq!(time_grid(2, 1.0), [1.0, 0.5, 0.0]);
}

#[test]
fn sampling_options_reject_invalid_values_with_upstream_messages() {
    let check = |o: SamplingOptions, message: &str| {
        assert_eq!(o.validate().unwrap_err().to_string(), message);
    };
    let base = SamplingOptions::default();
    check(
        SamplingOptions { steps: 0, ..base },
        "steps must be a positive integer",
    );
    for rescale_t in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        check(
            SamplingOptions { rescale_t, ..base },
            "rescale_t must be positive and finite",
        );
    }
    for cfg_strength in [-0.1, f64::NAN, f64::INFINITY] {
        check(
            SamplingOptions {
                cfg_strength,
                ..base
            },
            "cfg_strength must be nonnegative and finite",
        );
    }
    assert!(
        SamplingOptions {
            cfg_strength: 0.0,
            steps: 1,
            ..base
        }
        .validate()
        .is_ok()
    );
}

#[test]
fn euler_steps_apply_idol_guidance() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // dx/dt-free check with one step from t = 1 to 0: x1 = x0 - v, where
    // v = (1 + cfg) * (x0 + m) - cfg * x0 = x0 + (1 + cfg) m.
    let model = Shift {
        calls: Cell::new(0),
    };
    let options = SamplingOptions {
        steps: 1,
        cfg_strength: 2.0,
        rescale_t: 3.0,
        batch_cfg: false,
    };
    let latent = mx::full_f32(&[1, 2, 1], 1.0, F32);
    let camera = mx::full_f32(&[1, 1, 1], -1.0, F32);
    let (l, c) = sample_flow(&model, latent, camera, &condition(0.5), &options).unwrap();
    assert_eq!(model.calls.get(), 2, "guided step runs the model twice");
    assert!(max_abs_diff(&host(&l), &[-1.5, -1.5]) < 1e-6);
    assert!(max_abs_diff(&host(&c), &[-1.5]) < 1e-6);
    // Without guidance one pass per step.
    let model = Shift {
        calls: Cell::new(0),
    };
    let options = SamplingOptions {
        cfg_strength: 0.0,
        ..options
    };
    let latent = mx::full_f32(&[1, 2, 1], 1.0, F32);
    let camera = mx::full_f32(&[1, 1, 1], -1.0, F32);
    let (l, _) = sample_flow(&model, latent, camera, &condition(0.5), &options).unwrap();
    assert_eq!(model.calls.get(), 1);
    assert!(max_abs_diff(&host(&l), &[-0.5, -0.5]) < 1e-6);
}

#[test]
fn batched_guidance_matches_two_passes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let run = |batch_cfg: bool| {
        let model = Shift {
            calls: Cell::new(0),
        };
        let options = SamplingOptions {
            steps: 5,
            cfg_strength: 3.0,
            rescale_t: 3.0,
            batch_cfg,
        };
        let latent = mx::from_slice_f32(&[0.3, -0.2, 0.9, 0.1], &[1, 4, 1]);
        let camera = mx::from_slice_f32(&[0.7], &[1, 1, 1]);
        let (l, c) = sample_flow(&model, latent, camera, &condition(0.25), &options).unwrap();
        (host(&l), host(&c), model.calls.get())
    };
    let (l1, c1, n1) = run(false);
    let (l2, c2, n2) = run(true);
    assert_eq!((n1, n2), (10, 5));
    assert!(max_abs_diff(&l1, &l2) < 1e-6);
    assert!(max_abs_diff(&c1, &c2) < 1e-6);
}
