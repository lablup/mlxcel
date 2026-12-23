// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
use super::super::test_support::{Weights, host, max_abs_diff};
use super::*;

#[test]
fn position_embedder_v2_matches_hand_values() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // 12 channels over 3 coordinates: two frequencies, 2**linspace(0, 10, 2) / 2.
    let freqs = pcd_frequencies_v2(12, 3, 10);
    assert_eq!(host(&freqs), [0.5, 512.0]);
    let x = mx::from_slice_f32(&[0.25, 0.5, 0.0], &[1, 1, 3]);
    let h = host(&pcd_embed(&x, &freqs, 12).unwrap());
    // Per coordinate: sin of each frequency, then cos of each, angles times 2 pi.
    let tau = std::f64::consts::TAU;
    let mut expected = Vec::new();
    for c in [0.25f64, 0.5, 0.0] {
        let angles = [c * 0.5 * tau, c * 512.0 * tau];
        expected.extend(angles.map(|a| a.sin() as f32));
        expected.extend(angles.map(|a| a.cos() as f32));
    }
    assert!(max_abs_diff(&h, &expected) < 1e-3, "{h:?} vs {expected:?}");
    // 14 channels still use two frequencies (14 // 3 // 2) and zero-pad two.
    let h = host(&pcd_embed(&x, &pcd_frequencies_v2(14, 3, 10), 14).unwrap());
    assert_eq!(h.len(), 14);
    assert_eq!(&h[12..], [0.0, 0.0]);
    // Points never exceed the requested width.
    assert!(pcd_embed(&x, &freqs, 10).is_err());
}

#[test]
fn position_embedder_v1_frequencies_extend_past_max_res() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // 1024 channels: 170 frequencies, 2**0..2**15, then 2**(16 j / 154).
    let f = host(&pcd_frequencies(1024, 3, 16));
    assert_eq!(f.len(), 170);
    assert_eq!(f[0], 1.0);
    assert_eq!(f[15], 32768.0);
    assert_eq!(f[16], 1.0);
    assert!((f[17] - 2f32.powf(16.0 / 154.0)).abs() < 1e-5);
    assert!((f[169] - 2f32.powf(153.0 * 16.0 / 154.0)).abs() / f[169] < 1e-5);
    // With dim <= max_res there is no ramp.
    assert_eq!(host(&pcd_frequencies(24, 3, 16)), [1.0, 2.0, 4.0, 8.0]);
}

#[test]
fn repo_rotary_matches_hand_values() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // 12 channels, 2 heads of 6: one frequency per axis, hidden width 12 / 8 = 1.
    let mut w = Weights::new();
    w.fill("r.norm.weight", &[12], 1.0);
    w.fill("r.norm.bias", &[12], 0.0);
    let mut unit = vec![0.0; 12];
    unit[0] = 1.0;
    w.exact("r.gate_map.weight", &unit, &[1, 12]);
    w.exact("r.content_map.weight", &unit, &[1, 12]);
    w.exact(
        "r.final_map.weight",
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[6, 1],
    );
    w.exact("r.freqs_0", &[1.0], &[1]);
    w.exact("r.freqs_1", &[2.0], &[1]);
    w.exact("r.freqs_2", &[0.5], &[1]);
    let repo = RePo::load(&w.map, "r", 12, 2, 6).unwrap();
    // Alternating +-1 normalizes to itself (over sqrt(1 + 1e-5)).
    let x: Vec<f32> = (0..12)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let (cos, sin) = repo.forward(&mx::from_slice_f32(&x, &[1, 1, 12]));
    assert_eq!(mx::array_shape(&cos), [1, 1, 2, 3]);
    let h0 = 1.0 / (1.0f64 + 1e-5).sqrt();
    let g = h0 / (1.0 + (-h0).exp()) * h0;
    let freqs = [1.0, 2.0, 0.5];
    let mut angles = Vec::new();
    for head in 0..2 {
        for (axis, freq) in freqs.iter().enumerate() {
            let pos = g * (head * 3 + axis + 1) as f64;
            angles.push(pos * freq * std::f64::consts::PI);
        }
    }
    let expected_cos: Vec<f32> = angles.iter().map(|a| a.cos() as f32).collect();
    let expected_sin: Vec<f32> = angles.iter().map(|a| a.sin() as f32).collect();
    assert!(max_abs_diff(&host(&cos), &expected_cos) < 1e-5);
    assert!(max_abs_diff(&host(&sin), &expected_sin) < 1e-5);
}

#[test]
fn rotary_rotates_interleaved_pairs_and_keeps_dtype() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let x = mx::astype(
        &mx::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 1, 4]),
        mx::dtype::FLOAT16,
    );
    let (c, s) = (0.6f32, 0.8f32);
    let cos = mx::from_slice_f32(&[c, 1.0], &[1, 1, 1, 2]);
    let sin = mx::from_slice_f32(&[s, 0.0], &[1, 1, 1, 2]);
    let y = apply_rotary(&x, &cos, &sin);
    assert_eq!(mx::array_dtype(&y), mx::dtype::FLOAT16);
    let expected = [1.0 * c - 2.0 * s, 1.0 * s + 2.0 * c, 3.0, 4.0];
    assert!(max_abs_diff(&host(&y), &expected) < 2e-3);
}

#[test]
fn head_norm_is_clamped_l2_times_gain_and_sqrt_dim() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut w = Weights::new();
    w.exact("n.gamma", &[1.0, 2.0, 0.5, 0.5], &[2, 2]);
    let norm = HeadNorm::load(&w.map, "n", 2, 2).unwrap();
    let x = mx::from_slice_f32(&[3.0, 4.0, 0.0, 0.0], &[1, 1, 2, 2]);
    let y = host(&norm.forward(&x));
    let r2 = 2f32.sqrt();
    // A zero head stays zero instead of dividing by zero.
    assert!(
        max_abs_diff(&y, &[0.6 * r2, 0.8 * 2.0 * r2, 0.0, 0.0]) < 1e-6,
        "{y:?}"
    );
}

#[test]
fn chunks_split_the_last_axis_evenly() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let x = mx::from_slice_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[1, 6]);
    let parts = chunks(&x, 3).unwrap();
    assert_eq!(
        parts.iter().map(|p| host(p)).collect::<Vec<_>>(),
        [vec![0.0, 1.0], vec![2.0, 3.0], vec![4.0, 5.0]]
    );
    assert!(chunks(&x, 4).is_err());
    assert!(chunks(&x, 0).is_err());
}

#[test]
fn linear_rejects_mismatched_shapes_and_bias() {
    let mut w = Weights::new();
    w.linear("l", 3, 2, true);
    assert!(Linear::load(&w.map, "l", F32, 3, 2, true).is_ok());
    assert!(Linear::load(&w.map, "l", F32, 2, 3, true).is_err());
    assert!(Linear::load(&w.map, "l", F32, 3, 2, false).is_err());
    assert!(Linear::load(&w.map, "missing", F32, 3, 2, true).is_err());
}

#[test]
fn tanh_gelu_matches_mlx_nn_bit_for_bit_in_f16() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // `nn.GELU(approx="tanh")` outputs recorded by tests/fixtures/idol/generate_reference.py
    // on each GPU backend: MLX's compiled kernel rounds 30 of these inputs
    // differently on Metal than on CUDA (issue #3797), and mlxcel must match
    // mlx.nn on the backend it runs on. ROCm has no recording of its own; its
    // kernel was measured to round all 8193 inputs exactly as Metal's does.
    // MLX 0.32.5 on Linux arm64 CPU also matches the Metal recording
    // exactly. Check the active stream, not just the available GPU.
    let reference = mx::weights::load_safetensors(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/idol/reference.safetensors"
    ))
    .unwrap();
    let x = &reference["gelu.x"];
    assert_eq!(mx::array_dtype(x), mx::dtype::FLOAT16);
    let got = gelu_tanh(x).unwrap();
    assert_eq!(mx::array_dtype(&got), mx::dtype::FLOAT16);
    let key = match mlxcel_core::hardware::gpu_backend_kind() {
        _ if !mlxcel_core::default_device_is_gpu() => "gelu.y_metal",
        mlxcel_core::hardware::GpuBackendKind::Metal
        | mlxcel_core::hardware::GpuBackendKind::Rocm => "gelu.y_metal",
        _ => "gelu.y",
    };
    let (got, want) = (host(&got), host(&reference[key]));
    assert_eq!(got.len(), want.len());
    let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert_eq!(
        differ,
        0,
        "{differ} of {} f16 values differ from {key}",
        got.len()
    );
}
