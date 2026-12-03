// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
use super::super::config::OctreeArgs;
use super::super::test_support::{Weights, host};
use super::*;

/// `systematic_sample` with fixed offsets, against mlx-vlm's
/// `mlx_vlm/models/idol/decoder.py::systematic_sample` (92e07596).
#[test]
fn systematic_sample_matches_upstream_values() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    #[allow(clippy::type_complexity)]
    let cases: &[(&[[f32; 8]], &[i32], &[f32], &[[i32; 8]])] = &[
        (
            &[[0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0]],
            &[10],
            &[0.5],
            &[[1, 2, 3, 4, 0, 0, 0, 0]],
        ),
        (
            &[[0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0]],
            &[10],
            &[0.0],
            &[[2, 2, 3, 3, 0, 0, 0, 0]],
        ),
        (
            &[[0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0]],
            &[10],
            &[0.999],
            &[[1, 2, 3, 4, 0, 0, 0, 0]],
        ),
        // All-zero probabilities fall back to uniform bins.
        (&[[0.0; 8]], &[5], &[0.3], &[[1, 0, 1, 1, 0, 1, 1, 0]]),
        // A zero count splits into nothing.
        (&[[1.0; 8]], &[0], &[0.7], &[[0; 8]]),
        (
            &[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            &[1],
            &[0.2],
            &[[0, 0, 0, 0, 0, 0, 0, 1]],
        ),
        // Extreme ratio and a large count.
        (
            &[[1e-30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            &[1_000_000],
            &[0.5],
            &[[0, 0, 0, 0, 0, 0, 0, 1_000_000]],
        ),
        // Negative probabilities are clamped to zero before normalizing.
        (
            &[[-1.0, 2.0, -3.0, 2.0, 0.0, 0.0, 0.0, 0.0]],
            &[7],
            &[0.25],
            &[[0, 4, 0, 3, 0, 0, 0, 0]],
        ),
        (
            &[[0.125; 8], [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            &[9, 3],
            &[0.1, 0.9],
            &[[2, 1, 1, 1, 1, 1, 1, 1], [1, 2, 0, 0, 0, 0, 0, 0]],
        ),
    ];
    for (probs, counts, offsets, expected) in cases {
        let rows = probs.len() as i32;
        let flat: Vec<f32> = probs.iter().flatten().copied().collect();
        let got = systematic_sample(
            &mx::from_slice_f32(&flat, &[rows, 8]),
            &mx::from_slice_i32(counts, &[rows]),
            &mx::from_slice_f32(offsets, &[rows]),
        );
        assert_eq!(mx::array_dtype(&got), mx::dtype::INT32);
        let got = int_values(&got).unwrap();
        let want: Vec<i32> = expected.iter().flatten().copied().collect();
        assert_eq!(
            got, want,
            "probs {probs:?} counts {counts:?} offsets {offsets:?}"
        );
        for (row, count) in got.chunks(8).zip(counts.iter()) {
            assert_eq!(row.iter().sum::<i32>(), *count);
        }
    }
}

fn tiny_decoder() -> OctreeDecoder {
    let (c, ctx) = (24, 16);
    let mut w = Weights::new();
    w.linear("in_proj", 3, c, true);
    w.linear("input_layer", c, c, true);
    w.linear("l_embedder.mlp.0", 256, c, true);
    w.linear("l_embedder.mlp.2", c, c, true);
    w.linear("adaLN_modulation.1", c, 6 * c, true);
    w.linear("blocks.0.cross_attn.to_q", c, c, true);
    w.linear("blocks.0.cross_attn.to_kv", ctx, 2 * c, true);
    w.linear("blocks.0.cross_attn.to_out", c, c, true);
    w.fill("blocks.0.cross_attn.q_rms_norm.gamma", &[2, 12], 1.0);
    w.fill("blocks.0.cross_attn.k_rms_norm.gamma", &[2, 12], 1.0);
    w.linear("blocks.0.mlp.mlp.0", c, 4 * c, true);
    w.linear("blocks.0.mlp.mlp.2", 4 * c, c, true);
    w.linear("out_proj", c, 8, true);
    let args = OctreeArgs {
        model_channels: c,
        cond_channels: ctx,
        num_blocks: 1,
        num_heads: 2,
        mlp_ratio: 4.0,
    };
    OctreeDecoder::from_weights(&w.map, &args).unwrap()
}

#[test]
fn octree_sampling_conserves_points_at_every_level() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let decoder = tiny_decoder();
    let cond = mx::from_slice_f32(
        &super::super::test_support::values(3, 5 * 16, 1.0),
        &[1, 5, 16],
    );
    for (points, level) in [(1, 1), (7, 3), (1024, 4)] {
        mx::random_seed(11);
        let out = decoder
            .sample(&cond, points, level, &mut Uniforms::Global)
            .unwrap();
        assert_eq!(mx::array_shape(&out), [1, points, 3]);
        let values = host(&out);
        assert!(
            values.iter().all(|v| (0.0..1.0).contains(v)),
            "points leave the unit cube"
        );
    }
    assert!(decoder.sample(&cond, 0, 3, &mut Uniforms::Global).is_err());
    assert!(decoder.sample(&cond, 8, 0, &mut Uniforms::Global).is_err());
    let batch = mx::concatenate(&cond, &cond, 0);
    let Err(error) = decoder.sample(&batch, 8, 2, &mut Uniforms::Global) else {
        panic!("a batch of two must be refused");
    };
    let error = error.to_string();
    assert_eq!(error, "decode expects a single object (batch size 1)");
}

#[test]
fn recorded_uniforms_replace_the_generator_in_order() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let decoder = tiny_decoder();
    let cond = mx::zeros(&[1, 3, 16], F32);
    // Level 1 needs one offset for the root cell, then the [1, 4, 3] jitter.
    // With a zero jitter every point sits at its cell's lower corner.
    let draws = [mx::full_f32(&[1, 1], 0.5, F32), mx::zeros(&[1, 4, 3], F32)];
    let mut uniforms = Uniforms::Recorded(draws.into_iter().collect());
    let out = host(&decoder.sample(&cond, 4, 1, &mut uniforms).unwrap());
    assert!(out.iter().all(|&v| v == 0.0 || v == 0.5), "{out:?}");
    // A shape mismatch or an exhausted queue is an error, not a silent draw.
    let mut short = Uniforms::Recorded([mx::full_f32(&[1, 2], 0.5, F32)].into_iter().collect());
    assert!(decoder.sample(&cond, 4, 1, &mut short).is_err());
    let mut empty = Uniforms::Recorded(Default::default());
    assert!(decoder.sample(&cond, 4, 1, &mut empty).is_err());
}
