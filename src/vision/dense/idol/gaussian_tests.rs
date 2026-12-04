// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
use super::super::config::{GaussianArgs, RepresentationConfig};
use super::super::test_support::Weights;
use super::*;
use crate::vision::dense::geometry_io::write_gaussian_ply;

fn representation() -> RepresentationConfig {
    RepresentationConfig {
        num_gaussians: 1,
        lr: [("_rotation".to_string(), 0.1), ("_xyz".to_string(), 1.0)]
            .into_iter()
            .collect(),
        perturbe_size: 1.5,
        filter_kernel_size: 0.0009,
        scaling_bias: 0.004,
        opacity_bias: 0.1,
    }
}

/// A decoder with no blocks: only the activations and their constants matter.
fn decoder(perturbation: [f32; 3], base_offset_scale: f32) -> GaussianDecoder {
    let c = 24;
    let mut w = Weights::new();
    w.linear("in_proj", 3, c, true);
    w.linear("input_layer", c, c, true);
    w.linear("out_proj", c, 15, true);
    w.exact("points_offset_perturbation", &perturbation, &[1, 3]);
    w.exact("base_offset_scale", &[base_offset_scale], &[]);
    let args = GaussianArgs {
        in_channels: 3,
        model_channels: c,
        cond_channels: 16,
        num_blocks: 0,
        num_heads: 2,
        mlp_ratio: 4.0,
        representation_config: representation(),
    };
    GaussianDecoder::from_weights(&w.map, &args).unwrap()
}

fn softplus(x: f64) -> f64 {
    x.exp().ln_1p()
}
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn activations_match_upstream_formulas_on_two_points() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let gs = decoder([0.1, -0.2, 0.3], 0.25);
    // Layout per anchor: xyz 3, features_dc 3, scaling 3, rotation 4,
    // opacity 1, offset_scale 1.
    let features: [[f32; 15]; 2] = [
        [
            0.5, -1.0, 0.0, 0.2, 0.3, 0.4, -2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0,
        ],
        [
            -0.3, 0.2, 2.0, -0.1, 0.0, 0.1, 5.0, -5.0, 0.5, 3.0, 4.0, -2.0, 1.0, 2.0, 0.5,
        ],
    ];
    let points = [[0.25f32, 0.5, 0.75], [0.0, 1.0, 0.5]];
    let flat: Vec<f32> = features.iter().flatten().copied().collect();
    let p: Vec<f32> = points.iter().flatten().copied().collect();
    let out = gs
        .activate(
            &mx::from_slice_f32(&p, &[1, 2, 3]),
            &mx::from_slice_f32(&flat, &[1, 2, 15]),
        )
        .unwrap();
    assert_eq!(out.len(), 2);
    let perturbation = [0.1, -0.2, 0.3];
    let scaling_offset = 0.004 + (-(-0.004f64).exp_m1()).ln();
    for (i, f) in features.iter().enumerate() {
        let f: Vec<f64> = f.iter().map(|&v| f64::from(v)).collect();
        let offset_scale = softplus(f[14] + 0.25);
        for axis in 0..3 {
            let xyz = (f[axis] + perturbation[axis]).tanh() * 0.75 * offset_scale
                + f64::from(points[i][axis])
                - 0.5;
            assert!((f64::from(out.xyz[i][axis]) - xyz).abs() < 1e-5);
            assert_eq!(out.features_dc[i][axis], f[3 + axis] as f32);
            let s = softplus(f[6 + axis] + scaling_offset);
            let s = (s * s + 0.0009f64.powi(2)).sqrt();
            assert!((f64::from(out.scaling[i][axis]) - s).abs() < 1e-6 * s.max(1.0));
        }
        let q = [f[9] * 0.1 + 1.0, f[10] * 0.1, f[11] * 0.1, f[12] * 0.1];
        let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
        for (k, component) in q.iter().enumerate() {
            assert!((f64::from(out.rotation[i][k]) - component / norm).abs() < 1e-6);
        }
        let opacity = sigmoid(f[13] + (0.1f64 / 0.9).ln());
        assert!((f64::from(out.opacity[i]) - opacity).abs() < 1e-6);
    }
}

#[test]
fn ply_transform_is_y_up_with_upstream_clamps() {
    let g = IdolGaussians {
        xyz: vec![[1.0, 2.0, 3.0], [-0.5, 0.25, -0.125]],
        features_dc: vec![[0.1, 0.2, 0.3], [-1.0, 0.0, 1.0]],
        scaling: vec![[0.5, 1e-9, 2.0], [1e-6, 3.0, 0.0]],
        rotation: vec![[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]],
        opacity: vec![0.5, 1.0],
    };
    let p = g.to_ply_gaussians().unwrap();
    assert_eq!(p.positions, [[1.0, -3.0, 2.0], [-0.5, 0.125, 0.25]]);
    assert_eq!(p.sh_dc, g.features_dc);
    assert_eq!(p.scales, [[0.5, 1e-6, 2.0], [1e-6, 3.0, 1e-6]]);
    let h = 0.5f64.sqrt() as f32;
    // (w - x, w + x, y - z, y + z) * sqrt(1/2): identity becomes a quarter
    // turn about x, the z-up to y-up change of basis.
    assert_eq!(p.rotations[0], [h, h, 0.0, 0.0]);
    assert_eq!(
        p.rotations[1],
        [
            0.0,
            (1.0f64 * 0.5f64.sqrt()) as f32,
            0.0,
            (1.0f64 * 0.5f64.sqrt()) as f32
        ]
    );
    assert_eq!(p.opacities, [0.5, (1.0f64 - 1e-6) as f32]);

    // The shared writer then stores logit(opacity) and log(scale) unchanged.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gaussian.ply");
    write_gaussian_ply(&path, &p).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let header_end = bytes
        .windows(11)
        .position(|w| w == b"end_header\n")
        .unwrap()
        + 11;
    let header = std::str::from_utf8(&bytes[..header_end]).unwrap();
    assert!(header.contains("element vertex 2\n"));
    let body: Vec<f32> = bytes[header_end..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(body.len(), 2 * 17);
    assert_eq!(&body[..3], [1.0, -3.0, 2.0]);
    assert_eq!(&body[3..6], [0.0, 0.0, 0.0]);
    assert_eq!(body[9], 0.0, "logit(0.5)");
    assert_eq!(&body[10..13], [0.5f32.ln(), 1e-6f32.ln(), 2.0f32.ln()]);
    let p1 = (1.0f64 - 1e-6) as f32;
    assert_eq!(body[17 + 9], (p1 / (1.0 - p1)).ln());
}

#[test]
fn non_finite_attributes_refuse_export() {
    let mut g = IdolGaussians {
        xyz: vec![[0.0; 3]],
        features_dc: vec![[0.0; 3]],
        scaling: vec![[1.0; 3]],
        rotation: vec![[1.0, 0.0, 0.0, 0.0]],
        opacity: vec![0.5],
    };
    assert!(g.to_ply_gaussians().is_ok());
    // A NaN scale would survive `max(s, 1e-6)` as 1e-6 in Rust; it must fail.
    g.scaling[0][1] = f32::NAN;
    assert_eq!(
        g.to_ply_gaussians().unwrap_err().to_string(),
        "Cannot export non-finite Gaussian attributes"
    );
    g.scaling[0][1] = 1.0;
    g.xyz[0][2] = f32::INFINITY;
    assert!(g.to_ply_gaussians().is_err());
}
