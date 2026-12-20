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

//! Each 1.5 numerics step against a host transcription of the reference
//! formula, rounding where the reference rounds.

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use mlxcel_core::dtype::{BFLOAT16, FLOAT32};

/// Round to the nearest BF16, ties to even (finite inputs).
fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    let round = ((bits >> 16) & 1) + 0x7fff;
    f32::from_bits(bits.wrapping_add(round) & 0xffff_0000)
}

/// Round to the nearest FP16, ties to even (inputs inside the FP16 range).
fn fp16(x: f32) -> f32 {
    let min_normal = 2f32.powi(-14);
    if x.abs() < min_normal {
        let quantum = 2f32.powi(-24);
        return (x / quantum).round_ties_even() * quantum;
    }
    let bits = x.to_bits();
    let round = ((bits >> 13) & 1) + 0xfff;
    f32::from_bits(bits.wrapping_add(round) & !0x1fff)
}

fn host_int8_qdq(row: &[f32]) -> Vec<f32> {
    let row: Vec<f32> = row.iter().map(|&v| bf16(v)).collect();
    let amax = row.iter().fold(0f32, |m, v| m.max(v.abs()));
    let scale = fp16((amax * (1.0f32 / 127.0)).max(2f32.powi(-24)));
    row.iter()
        .map(|&v| bf16((v / scale).round_ties_even().clamp(-127.0, 127.0) * scale))
        .collect()
}

fn host_fq4_qdq(group: &[f32]) -> Vec<f32> {
    let low = group.iter().copied().fold(f32::INFINITY, f32::min);
    let high = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = high - low;
    let span = if span > 0.0 { span } else { high.abs() };
    let scale = fp16((span * (1.0f32 / 15.0)).max(2f32.powi(-24)));
    let offset = fp16(low / scale);
    group
        .iter()
        .map(|&v| {
            let code = (v / scale - offset).round_ties_even().clamp(0.0, 15.0);
            (code + offset) * scale
        })
        .collect()
}

/// Deterministic values in roughly [-scale, scale].
fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_vec_f32(a: &MlxArray) -> Vec<f32> {
    let f = mlxcel_core::astype(a, FLOAT32);
    mlxcel_core::eval(&f);
    mlxcel_core::array_to_raw_bytes(&f)
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn glimmer_1_0_selects_no_step_and_1_5_scopes_kv_to_global_layers() {
    assert_eq!(MuseNumerics::default(), MuseNumerics::GLIMMER_1_0);
    assert!(!MuseNumerics::GLIMMER_1_0.is_glimmer_1_5());
    assert_eq!(MuseNumerics::GLIMMER_1_0.pre_norm_dtype(), None);
    assert_eq!(MuseNumerics::GLIMMER_1_0.post_norm_dtype(), None);
    assert_eq!(
        MuseNumerics::GLIMMER_1_0.kv_fq4_group_for_layer(false),
        None
    );

    let v15 = MuseNumerics::glimmer_1_5(32, false);
    assert!(v15.is_glimmer_1_5());
    assert_eq!(v15.kv_fq4_group_for_layer(false), Some(32));
    assert_eq!(v15.kv_fq4_group_for_layer(true), None);
    assert_eq!(v15.pre_norm_dtype(), Some(BFLOAT16));
    assert_eq!(v15.post_norm_dtype(), Some(BFLOAT16));
    let fp32_stream = MuseNumerics::glimmer_1_5(32, true);
    assert_eq!(fp32_stream.pre_norm_dtype(), Some(BFLOAT16));
    assert_eq!(fp32_stream.post_norm_dtype(), Some(FLOAT32));
}

#[test]
fn int8_per_token_qdq_matches_the_reference_formula() {
    let _guard = mlx_test_guard();
    let mut data = values(3 * 40, 7, 3.0);
    // A zero row takes the 2^-24 floor and stays zero.
    for v in &mut data[80..] {
        *v = 0.0;
    }
    let x = mlxcel_core::astype(&mlxcel_core::from_slice_f32(&data, &[1, 3, 40]), BFLOAT16);
    let out = int8_per_token_qdq(&x);
    assert_eq!(mlxcel_core::array_dtype(&out), BFLOAT16);
    let got = to_vec_f32(&out);
    let want: Vec<f32> = data.chunks(40).flat_map(host_int8_qdq).collect();
    assert_eq!(got, want);
    assert!(got[80..].iter().all(|&v| v == 0.0));
    // The quantized values sit on the row's INT8 grid, so the projection
    // input really changed (the step is not an identity).
    let rounded: Vec<f32> = data[..40].iter().map(|&v| bf16(v)).collect();
    assert_ne!(&got[..40], &rounded[..]);
}

#[test]
fn fractional_q4_qdq_matches_the_reference_formula_per_group() {
    let _guard = mlx_test_guard();
    let mut data = values(2 * 2 * 64, 11, 2.0);
    // A constant group (span = |max|) and an all-zero group.
    for v in &mut data[64..96] {
        *v = 0.75;
    }
    for v in &mut data[96..128] {
        *v = 0.0;
    }
    let x = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&data, &[1, 2, 2, 64]),
        BFLOAT16,
    );
    let out = fractional_q4_qdq(&x, 32);
    assert_eq!(mlxcel_core::array_shape(&out), vec![1, 2, 2, 64]);
    assert_eq!(mlxcel_core::array_dtype(&out), BFLOAT16);
    let got = to_vec_f32(&out);
    let input: Vec<f32> = data.iter().map(|&v| bf16(v)).collect();
    let want: Vec<f32> = input.chunks(32).flat_map(host_fq4_qdq).map(bf16).collect();
    assert_eq!(got, want);
    assert!(got[96..128].iter().all(|&v| v == 0.0));
    // At most 16 distinct levels per group.
    for group in got.chunks(32) {
        let mut levels: Vec<u32> = group.iter().map(|v| v.to_bits()).collect();
        levels.sort_unstable();
        levels.dedup();
        assert!(levels.len() <= 16, "{} levels", levels.len());
    }
}

#[test]
fn key_qdq_groups_rotary_pairs_as_the_interleaved_reference_does() {
    let _guard = mlx_test_guard();
    const HEAD_DIM: usize = 128;
    let data = values(3 * HEAD_DIM, 13, 2.0);
    let input: Vec<f32> = data.iter().map(|&v| bf16(v)).collect();
    let x = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&data, &[1, 1, 3, HEAD_DIM as i32]),
        BFLOAT16,
    );
    let out = fractional_q4_qdq_rotary_halves(&x, 32);
    assert_eq!(
        mlxcel_core::array_shape(&out),
        vec![1, 1, 3, HEAD_DIM as i32]
    );
    assert_eq!(mlxcel_core::array_dtype(&out), BFLOAT16);
    let got = to_vec_f32(&out);

    // The reference: interleave each half-split row (`interleave_rotary_rows`:
    // half-split dim `half * 64 + i` goes to `2 * i + half`), round-trip
    // contiguous groups of 32, and map back.
    let half = HEAD_DIM / 2;
    let mut want = Vec::with_capacity(input.len());
    for row in input.chunks(HEAD_DIM) {
        let mut interleaved = vec![0f32; HEAD_DIM];
        for (dim, &v) in row.iter().enumerate() {
            interleaved[2 * (dim % half) + dim / half] = v;
        }
        let qdq: Vec<f32> = interleaved.chunks(32).flat_map(host_fq4_qdq).collect();
        want.extend((0..HEAD_DIM).map(|dim| bf16(qdq[2 * (dim % half) + dim / half])));
    }
    assert_eq!(got, want);
    // The half-split grouping is a different round trip.
    let contiguous = fractional_q4_qdq(&x, 32);
    assert_ne!(to_vec_f32(&contiguous), want);
}

#[test]
fn swiglu_fp32_rounds_once() {
    let _guard = mlx_test_guard();
    let gate = values(64, 3, 4.0);
    let up = values(64, 5, 4.0);
    let gate_b: Vec<f32> = gate.iter().map(|&v| bf16(v)).collect();
    let up_b: Vec<f32> = up.iter().map(|&v| bf16(v)).collect();
    let g = mlxcel_core::astype(&mlxcel_core::from_slice_f32(&gate, &[1, 64]), BFLOAT16);
    let u = mlxcel_core::astype(&mlxcel_core::from_slice_f32(&up, &[1, 64]), BFLOAT16);
    let out = swiglu_fp32(&g, &u);
    assert_eq!(mlxcel_core::array_dtype(&out), BFLOAT16);
    let got = to_vec_f32(&out);
    for (i, (&gv, &uv)) in gate_b.iter().zip(&up_b).enumerate() {
        let exact = f64::from(gv) / (1.0 + (-f64::from(gv)).exp()) * f64::from(uv);
        let want = bf16(exact as f32);
        // One FP32 rounding of sigmoid may move a value across a BF16
        // midpoint, so allow one BF16 step; the result is BF16 either way.
        let step = (want.abs() * 2f32.powi(-7)).max(f32::MIN_POSITIVE);
        assert!(
            (got[i] - want).abs() <= step,
            "{i}: got {} want {want}",
            got[i]
        );
    }
}

#[test]
fn fp32_norm_gain_holds_the_bf16_sum() {
    let _guard = mlx_test_guard();
    let w = values(16, 9, 0.5);
    let weight = mlxcel_core::astype(&mlxcel_core::from_slice_f32(&w, &[16]), BFLOAT16);
    let centered = fp32_norm_gain(&weight, true);
    let plain = fp32_norm_gain(&weight, false);
    assert_eq!(mlxcel_core::array_dtype(&centered), FLOAT32);
    let want: Vec<f32> = w.iter().map(|&v| bf16(1.0 + bf16(v))).collect();
    assert_eq!(to_vec_f32(&centered), want);
    let want_plain: Vec<f32> = w.iter().map(|&v| bf16(v)).collect();
    assert_eq!(to_vec_f32(&plain), want_plain);

    // A malformed 0-d weight yields a gain instead of panicking at load.
    let scalar = mlxcel_core::astype(&mlxcel_core::from_slice_f32(&[0.5], &[]), BFLOAT16);
    assert_eq!(to_vec_f32(&fp32_norm_gain(&scalar, true)), vec![1.5]);
}

#[test]
fn muse_linear_is_the_plain_projection_on_1_0_and_the_8da4w_one_on_1_5() {
    let _guard = mlx_test_guard();
    let w = values(8 * 32, 13, 0.2);
    let x = values(2 * 32, 17, 1.5);
    let mut weights = WeightMap::new();
    weights.insert(
        "p.weight".to_string(),
        mlxcel_core::astype(&mlxcel_core::from_slice_f32(&w, &[8, 32]), BFLOAT16),
    );
    let input = mlxcel_core::astype(&mlxcel_core::from_slice_f32(&x, &[1, 2, 32]), BFLOAT16);

    let plain = UnifiedLinear::from_weights(&weights, "p", 64, 4).unwrap();
    let v10 = MuseLinear::from_weights(&weights, "p", 64, 4, MuseNumerics::GLIMMER_1_0).unwrap();
    assert!(v10.prepare_input(&input).is_none());
    assert_eq!(
        to_vec_f32(&v10.forward(&input)),
        to_vec_f32(&plain.forward(&input))
    );

    let numerics = MuseNumerics::glimmer_1_5(32, false);
    let v15 = MuseLinear::from_weights(&weights, "p", 64, 4, numerics).unwrap();
    let out = v15.forward(&input);
    assert_eq!(mlxcel_core::array_dtype(&out), BFLOAT16);
    let quantized = int8_per_token_qdq(&input);
    assert_eq!(
        to_vec_f32(&out),
        to_vec_f32(&mlxcel_core::astype(&plain.forward(&quantized), BFLOAT16))
    );

    let head = MuseLinear::lm_head_from_weights(&weights, "p", 64, 4, numerics).unwrap();
    let logits = head.forward(&input);
    assert_eq!(mlxcel_core::array_dtype(&logits), FLOAT32);
    let values = to_vec_f32(&logits);
    assert!(
        values.iter().all(|&v| bf16(v) == v),
        "logits are BF16 values"
    );
}

fn reduced_model(numerics: MuseNumerics) -> crate::models::muse_glimmer::MuseGlimmerTextModel {
    let mut config = crate::models::muse_glimmer::tests::test_config();
    config.residual_fp32 = numerics.residual_fp32;
    config.numerics = numerics;
    let weights = crate::models::muse_glimmer::tests::synthetic_weights(&config);
    crate::models::muse_glimmer::MuseGlimmerTextModel::from_weights(
        &weights,
        &config,
        "model.language_model",
        "lm_head",
        vec![200_001],
        vec![],
    )
    .unwrap()
}

#[test]
fn the_reduced_decoder_runs_the_1_5_numerics_end_to_end() {
    let _guard = mlx_test_guard();
    let input_ids = mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]);
    for numerics in [
        MuseNumerics::GLIMMER_1_0,
        MuseNumerics::glimmer_1_5(2, false),
        MuseNumerics::glimmer_1_5(2, true),
    ] {
        let model = reduced_model(numerics);
        let mut caches = model.make_muse_caches();
        let logits = model.forward_with_muse_caches(&input_ids, None, &mut caches, None);
        assert_eq!(mlxcel_core::array_shape(&logits), vec![1, 3, 8]);
        let values = to_vec_f32(&logits);
        assert!(
            values.iter().all(|v| v.is_finite()),
            "{numerics:?}: {values:?}"
        );
        if numerics.is_glimmer_1_5() {
            // The LM head returns BF16 logits held in FP32; the softcap that
            // follows stays in FP32.
            assert_eq!(mlxcel_core::array_dtype(&logits), FLOAT32);
        }
    }
}

#[test]
fn config_validation_scopes_residual_fp32_and_the_kv_group_to_1_5() {
    let mut config = crate::models::muse_glimmer::tests::test_config();
    config.residual_fp32 = true;
    let err = config.validate().unwrap_err();
    assert!(err.contains("residual_fp32"), "{err}");
    config.numerics = MuseNumerics::glimmer_1_5(2, true);
    config.validate().unwrap();
    // head_dim is 2 in the reduced config.
    config.numerics = MuseNumerics::glimmer_1_5(4, true);
    let err = config.validate().unwrap_err();
    assert!(err.contains("head_dim"), "{err}");
    // An odd group divides head_dim 2 but cannot split across rotary halves.
    config.numerics = MuseNumerics::glimmer_1_5(1, true);
    let err = config.validate().unwrap_err();
    assert!(err.contains("even divisor"), "{err}");
}
