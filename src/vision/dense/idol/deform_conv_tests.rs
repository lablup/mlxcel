// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
use super::super::test_support::{Weights, host, max_abs_diff, values};
use super::*;

const H: usize = 6;
const W: usize = 6;
const C: usize = 2;
const O: usize = 3;

fn weights(k: i32, offset_scale: f32, zero_offsets: bool) -> Weights {
    let mut w = Weights::new();
    let (k2, c, o) = (k * k, C as i32, O as i32);
    if zero_offsets {
        w.fill("d.offset_conv.weight", &[2 * k2, c, k, k], 0.0);
        w.fill("d.offset_conv.bias", &[2 * k2], 0.0);
        w.fill("d.modulator_conv.weight", &[k2, c, k, k], 0.0);
        w.fill("d.modulator_conv.bias", &[k2], 0.0);
    } else {
        w.random("d.offset_conv.weight", &[2 * k2, c, k, k], offset_scale);
        w.random("d.offset_conv.bias", &[2 * k2], offset_scale);
        w.random("d.modulator_conv.weight", &[k2, c, k, k], 1.0);
        w.random("d.modulator_conv.bias", &[k2], 1.0);
    }
    w.random("d.regular_conv.weight", &[o, c, k, k], 0.5);
    w
}

/// Direct DCNv2 on the host: every output pixel and tap samples the input at
/// its offset position with zero-padded bilinear weights.
fn reference(
    x: &[f32],
    offset: &[f32],
    modulator: &[f32],
    weight: &[f32],
    k: usize,
    padding: i64,
) -> Vec<f32> {
    let pixel = |y: i64, xx: i64, c: usize| -> f64 {
        if y < 0 || xx < 0 || y >= H as i64 || xx >= W as i64 {
            0.0
        } else {
            f64::from(x[(y as usize * W + xx as usize) * C + c])
        }
    };
    let mut out = vec![0.0f32; H * W * O];
    for oy in 0..H {
        for ox in 0..W {
            for ky in 0..k {
                for kx in 0..k {
                    let tap = ky * k + kx;
                    let base = (oy * W + ox) * k * k;
                    let dy = f64::from(offset[(base + tap) * 2]);
                    let dx = f64::from(offset[(base + tap) * 2 + 1]);
                    let m = f64::from(modulator[base + tap]);
                    let py = oy as f64 - padding as f64 + ky as f64 + dy;
                    let px = ox as f64 - padding as f64 + kx as f64 + dx;
                    let (y0, x0) = (py.floor() as i64, px.floor() as i64);
                    let (fy, fx) = (py - y0 as f64, px - x0 as f64);
                    for c in 0..C {
                        let sample = pixel(y0, x0, c) * (1.0 - fy) * (1.0 - fx)
                            + pixel(y0 + 1, x0, c) * fy * (1.0 - fx)
                            + pixel(y0, x0 + 1, c) * (1.0 - fy) * fx
                            + pixel(y0 + 1, x0 + 1, c) * fy * fx;
                        for o in 0..O {
                            // MLX weight layout [O, kh, kw, C].
                            let wv = f64::from(weight[((o * k + ky) * k + kx) * C + c]);
                            out[(oy * W + ox) * O + o] += (wv * m * sample) as f32;
                        }
                    }
                }
            }
        }
    }
    out
}

#[test]
fn deformable_conv_matches_direct_reference_on_6x6() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let x = values(42, H * W * C, 1.0);
    let input = mx::from_slice_f32(&x, &[1, H as i32, W as i32, C as i32]);
    for (k, padding, scale) in [(3, 1, 0.8), (1, 0, 1.5), (7, 3, 0.3)] {
        let w = weights(k, scale, false);
        let conv = DeformableConv2d::load(&w.map, "d", C as i32, O as i32, k, padding).unwrap();
        let offset = host(&conv.offset_conv.forward(&input).unwrap());
        let modulator: Vec<f32> = host(&conv.modulator_conv.forward(&input).unwrap())
            .iter()
            .map(|v| 2.0 / (1.0 + (-v).exp()))
            .collect();
        // Offsets reach past the border, so the zero padding is exercised.
        assert!(offset.iter().any(|v| v.abs() > 1.0), "k={k}");
        let expected = reference(
            &x,
            &offset,
            &modulator,
            &host(&conv.regular_conv.weight),
            k as usize,
            i64::from(padding),
        );
        let got = host(&conv.forward(&input).unwrap());
        assert!(
            max_abs_diff(&got, &expected) < 1e-4,
            "k={k}: {}",
            max_abs_diff(&got, &expected)
        );
    }
}

#[test]
fn zero_offsets_and_unit_modulation_reduce_to_a_convolution() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let input = mx::from_slice_f32(
        &values(7, H * W * C, 1.0),
        &[1, H as i32, W as i32, C as i32],
    );
    let w = weights(3, 0.0, true);
    let deform = DeformableConv2d::load(&w.map, "d", C as i32, O as i32, 3, 1).unwrap();
    let plain = Conv2d::load(&w.map, "d.regular_conv", C as i32, O as i32, 3, 1, 1, false).unwrap();
    let diff = max_abs_diff(
        &host(&deform.forward(&input).unwrap()),
        &host(&plain.forward(&input).unwrap()),
    );
    assert!(diff < 1e-5, "{diff}");
}

#[test]
fn bilinear_sample_is_zero_outside_and_exact_on_pixels() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let x = mx::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2, 1]);
    let y = mx::from_slice_f32(&[0.0, 1.0, 0.5, -1.0, 1.5], &[1, 5]);
    let xx = mx::from_slice_f32(&[0.0, 1.0, 0.5, 0.0, 1.5], &[1, 5]);
    let got = host(&bilinear_sample(&x, &y, &xx));
    // (0,0)=1, (1,1)=4, centre 2.5, fully outside 0, a quarter of (1,1) at (1.5, 1.5).
    assert!(
        max_abs_diff(&got, &[1.0, 4.0, 2.5, 0.0, 1.0]) < 1e-6,
        "{got:?}"
    );
}

#[test]
fn batch_norm_uses_running_statistics() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut w = Weights::new();
    w.exact("bn.running_mean", &[1.0, -1.0], &[2]);
    w.exact("bn.running_var", &[4.0, 0.25], &[2]);
    w.exact("bn.weight", &[2.0, 1.0], &[2]);
    w.exact("bn.bias", &[0.5, 0.0], &[2]);
    let bn = BatchNorm::load(&w.map, "bn", 2).unwrap();
    let y = host(&bn.forward(&mx::from_slice_f32(&[3.0, 0.0], &[1, 1, 1, 2])));
    let expected = [
        (2.0 * 2.0 / (4.0f64 + 1e-5).sqrt() + 0.5) as f32,
        (1.0 / (0.25f64 + 1e-5).sqrt()) as f32,
    ];
    assert!(max_abs_diff(&y, &expected) < 1e-5, "{y:?}");
}
