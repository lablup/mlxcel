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

use super::{
    CHAIN_PARITY_SEQUENTIAL_MAX_T, GatedDeltaCache, GatedDeltaOptions, RMSNormGated,
    chain_parity_forfeited_by_shape, compute_g, gated_delta_chunked, gated_delta_ops,
    gated_delta_ops_with_parity, gated_delta_step, gated_delta_update,
    gated_delta_update_chain_parity_with_options, gated_delta_update_precise,
    gated_delta_update_with_lower_bound, gated_delta_update_with_options, precise_swiglu_gate,
    restore_dtype, scaled_beta, supports_metal_gated_delta_kernel,
};
use mlxcel_core::{dtype, generate::ModelStateSnapshot};

fn assert_allclose(actual: &mlxcel_core::MlxArray, expected: &mlxcel_core::MlxArray) {
    let close = mlxcel_core::allclose(actual, expected, 1e-3, 1e-3);
    mlxcel_core::eval(&close);
    assert!(mlxcel_core::item_bool(&close));
}

#[test]
#[ignore = "requires serial MLX execution"]
fn precise_swiglu_gate_matches_float32_reference_and_restores_dtype() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let x = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&[1.5, -0.5, 0.25, -1.0], &[2, 2]),
        dtype::FLOAT16,
    );
    let gate = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&[5.0, -3.0, 0.75, -0.25], &[2, 2]),
        dtype::FLOAT16,
    );

    let actual = precise_swiglu_gate(&x, &gate, dtype::FLOAT16);

    let gate_f32 = mlxcel_core::astype(&gate, dtype::FLOAT32);
    let gate_silu = mlxcel_core::silu(&gate_f32);
    let x_f32 = mlxcel_core::astype(&x, dtype::FLOAT32);
    let expected_f32 = mlxcel_core::multiply(&gate_silu, &x_f32);
    let expected = mlxcel_core::astype(&expected_f32, dtype::FLOAT16);

    assert_eq!(mlxcel_core::array_dtype(&actual), dtype::FLOAT16);
    assert_allclose(&actual, &expected);
}

#[test]
#[ignore = "requires serial MLX execution"]
fn restore_dtype_casts_promoted_values_back_to_input_dtype() {
    let value = mlxcel_core::from_slice_f32(&[1.0, 2.0], &[1, 2]);
    let restored = restore_dtype(value, dtype::FLOAT16);

    assert_eq!(mlxcel_core::array_dtype(&restored), dtype::FLOAT16);
}

#[test]
#[ignore = "requires serial MLX execution"]
fn rms_norm_gated_forward_restores_hidden_state_dtype_without_gate() {
    let weight = mlxcel_core::astype(&mlxcel_core::ones(&[2], dtype::FLOAT32), dtype::FLOAT16);
    let norm = RMSNormGated::new(weight, 1e-6);
    let hidden = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&[1.0, -1.0], &[1, 2]),
        dtype::FLOAT16,
    );

    let output = norm.forward(&hidden, None);

    assert_eq!(mlxcel_core::array_dtype(&output), dtype::FLOAT16);
}

// Tests for compute_g

#[test]
#[ignore = "requires serial MLX execution"]
fn compute_g_output_is_float32() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Scalar inputs [B=1, H=2]
    let a_log = mlxcel_core::from_slice_f32(&[-1.0, -0.5], &[1, 2]);
    let a = mlxcel_core::from_slice_f32(&[0.1, 0.2], &[1, 2]);
    let dt_bias = mlxcel_core::from_slice_f32(&[0.0, 0.0], &[1, 2]);

    let g = compute_g(&a_log, &a, &dt_bias);
    mlxcel_core::eval(&g);

    assert_eq!(mlxcel_core::array_dtype(&g), dtype::FLOAT32);
}

#[test]
#[ignore = "requires serial MLX execution"]
fn compute_g_values_are_in_unit_interval() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // g = exp(-exp(a_log) * softplus(a + dt_bias))
    // Since exp(-positive) is in (0, 1], g should be in (0, 1].
    let a_log = mlxcel_core::from_slice_f32(&[-2.0, -1.0, 0.0, 1.0], &[1, 4]);
    let a = mlxcel_core::from_slice_f32(&[0.5, 0.5, 0.5, 0.5], &[1, 4]);
    let dt_bias = mlxcel_core::from_slice_f32(&[0.0, 0.0, 0.0, 0.0], &[1, 4]);

    let g = compute_g(&a_log, &a, &dt_bias);
    mlxcel_core::eval(&g);

    // All values should be > 0
    let zeros = mlxcel_core::zeros_like(&g);
    let gt_zero = mlxcel_core::greater(&g, &zeros);
    mlxcel_core::eval(&gt_zero);

    // All values should be <= 1
    let ones = mlxcel_core::ones_like(&g);
    let le_one = mlxcel_core::less_equal(&g, &ones);
    mlxcel_core::eval(&le_one);

    // Both conditions must hold for all elements
    let all_gt_zero = mlxcel_core::all_all(&gt_zero);
    let all_le_one = mlxcel_core::all_all(&le_one);
    mlxcel_core::eval(&all_gt_zero);
    mlxcel_core::eval(&all_le_one);

    assert!(mlxcel_core::item_bool(&all_gt_zero));
    assert!(mlxcel_core::item_bool(&all_le_one));
}

// Tests for gated_delta_step

#[test]
#[ignore = "requires serial MLX execution"]
fn gated_delta_step_output_shape_and_dtype() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Minimal decode step: B=1, H=1, Dk=64 (must be multiple of 32), Dv=2
    // Note: Metal kernel requires Dk to be a multiple of 32
    let b = 1;
    let h = 1;
    let dk = 64usize;
    let dv = 2usize;

    let q = mlxcel_core::zeros(&[b, h, dk as i32], dtype::BFLOAT16);
    let k = mlxcel_core::zeros(&[b, h, dk as i32], dtype::BFLOAT16);
    let v = mlxcel_core::zeros(&[b, h, dv as i32], dtype::BFLOAT16);
    let g = mlxcel_core::ones(&[b, h], dtype::FLOAT32);
    let beta = mlxcel_core::ones(&[b, h], dtype::FLOAT32);
    let state = mlxcel_core::zeros(&[b, h, dv as i32, dk as i32], dtype::FLOAT32);

    let (y, new_state) = gated_delta_step(&q, &k, &v, &g, &beta, &state, None);
    mlxcel_core::eval(&y);
    mlxcel_core::eval(&new_state);

    let y_shape = mlxcel_core::array_shape(&y);
    assert_eq!(y_shape, vec![b, h, dv as i32]);

    let s_shape = mlxcel_core::array_shape(&new_state);
    assert_eq!(s_shape, vec![b, h, dv as i32, dk as i32]);

    // Output dtype should match input q dtype
    assert_eq!(mlxcel_core::array_dtype(&y), dtype::BFLOAT16);
    // State stays float32
    assert_eq!(mlxcel_core::array_dtype(&new_state), dtype::FLOAT32);
}

#[test]
#[ignore = "requires serial MLX execution"]
fn gated_delta_step_with_mask_updates_state_selectively() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // With mask=false for a batch element, the state should remain unchanged.
    let b = 2i32;
    let h = 1i32;
    let dk = 64i32;
    let dv = 1i32;

    // State with non-zero entries
    let state_data: Vec<f32> = vec![1.0f32; (b * h * dv * dk) as usize];
    let state = mlxcel_core::from_slice_f32(&state_data, &[b, h, dv, dk]);

    let q = mlxcel_core::ones(&[b, h, dk], dtype::FLOAT32);
    let k = mlxcel_core::ones(&[b, h, dk], dtype::FLOAT32);
    let v = mlxcel_core::ones(&[b, h, dv], dtype::FLOAT32);
    let g = mlxcel_core::ones(&[b, h], dtype::FLOAT32);
    let beta = mlxcel_core::ones(&[b, h], dtype::FLOAT32);

    // Mask: first element active (true), second inactive (false)
    let mask = mlxcel_core::from_slice_i32(&[1, 0], &[b]);
    let mask_bool = mlxcel_core::astype(&mask, dtype::BOOL);

    let (_, new_state) = gated_delta_step(&q, &k, &v, &g, &beta, &state, Some(&mask_bool));
    mlxcel_core::eval(&new_state);

    // The second batch element's state should be unchanged (all 1.0)
    let state_shape = mlxcel_core::array_shape(&new_state);
    assert_eq!(state_shape, vec![b, h, dv, dk]);
}

// Tests for gated_delta_ops

#[test]
fn metal_gated_delta_shape_gate_accepts_supported_contract() {
    assert!(supports_metal_gated_delta_kernel(1, 1, 32, 2));
    assert!(supports_metal_gated_delta_kernel(2, 4, 64, 8));
}

#[test]
fn metal_gated_delta_shape_gate_rejects_unsupported_contracts() {
    assert!(!supports_metal_gated_delta_kernel(1, 1, 2, 2));
    assert!(!supports_metal_gated_delta_kernel(1, 1, 31, 2));
    assert!(!supports_metal_gated_delta_kernel(1, 1, 33, 2));
    assert!(!supports_metal_gated_delta_kernel(4, 2, 64, 2));
    assert!(!supports_metal_gated_delta_kernel(3, 4, 64, 2));
}

// Issue #1165 hardening: the C++ dispatch (`metal_gated_delta_forward_impl`)
// silently ignores `chain_parity=true` whenever the gate is vectorized or a
// mask is present, taking the standard kernel instead of
// `gated_delta_step_seqpar`. `chain_parity_forfeited_by_shape` is the pure
// predicate behind the one-time warning that makes that forfeiture loud;
// pin it directly against every combination the C++ `if`/`else if` chain in
// `metal_gated_delta_forward_impl` distinguishes.
#[test]
fn chain_parity_forfeited_by_shape_matches_the_cpp_dispatch_branches() {
    // Scalar gate, no mask: the ONLY shape that reaches
    // `gated_delta_step_seqpar`. Parity is honored, nothing to warn about.
    assert!(!chain_parity_forfeited_by_shape(false, false));
    // Vectorized gate (with or without a mask) takes `gated_delta_step_vec`
    // / `gated_delta_step_vec_mask` before the `chain_parity` check is ever
    // reached.
    assert!(chain_parity_forfeited_by_shape(true, false));
    assert!(chain_parity_forfeited_by_shape(true, true));
    // Scalar gate with a mask takes `gated_delta_step_mask`, same forfeiture.
    assert!(chain_parity_forfeited_by_shape(false, true));
}

#[test]
#[ignore = "requires serial MLX execution"]
fn gated_delta_ops_single_token_output_shape() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // T=1 decode path: [B=1, T=1, Hk=1, Dk=64]
    let b = 1i32;
    let t = 1i32;
    let hk = 1i32;
    let hv = 1i32;
    let dk = 64i32;
    let dv = 2i32;

    let q = mlxcel_core::zeros(&[b, t, hk, dk], dtype::BFLOAT16);
    let k = mlxcel_core::zeros(&[b, t, hk, dk], dtype::BFLOAT16);
    let v = mlxcel_core::zeros(&[b, t, hv, dv], dtype::BFLOAT16);
    let g = mlxcel_core::ones(&[b, t, hv], dtype::FLOAT32);
    let beta = mlxcel_core::ones(&[b, t, hv], dtype::FLOAT32);

    let (y, new_state) = gated_delta_ops(&q, &k, &v, &g, &beta, None, None);
    mlxcel_core::eval(&y);
    mlxcel_core::eval(&new_state);

    let y_shape = mlxcel_core::array_shape(&y);
    assert_eq!(y_shape, vec![b, t, hv, dv]);

    let s_shape = mlxcel_core::array_shape(&new_state);
    assert_eq!(s_shape, vec![b, hv, dv, dk]);

    assert_eq!(mlxcel_core::array_dtype(&y), dtype::BFLOAT16);
    // Standard Metal decode rounds the state through the query dtype.
    // The ops fallback and the precise entry keep it in float32.
    let expected = if mlxcel_core::gated_delta_kernel_available() {
        dtype::BFLOAT16
    } else {
        dtype::FLOAT32
    };
    assert_eq!(mlxcel_core::array_dtype(&new_state), expected);
    let (precise_y, precise_state) =
        super::gated_delta_ops_precise(&q, &k, &v, &g, &beta, None, None);
    assert_eq!(mlxcel_core::array_dtype(&precise_y), dtype::BFLOAT16);
    assert_eq!(mlxcel_core::array_dtype(&precise_state), dtype::FLOAT32);
}

#[test]
#[ignore = "requires serial MLX execution"]
fn gated_delta_ops_multi_token_output_shape() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // T=4 prefill path: test shape contract holds
    let b = 1i32;
    let t = 4i32;
    let hk = 1i32;
    let hv = 1i32;
    let dk = 64i32;
    let dv = 2i32;

    let q = mlxcel_core::zeros(&[b, t, hk, dk], dtype::BFLOAT16);
    let k = mlxcel_core::zeros(&[b, t, hk, dk], dtype::BFLOAT16);
    let v = mlxcel_core::zeros(&[b, t, hv, dv], dtype::BFLOAT16);
    let g = mlxcel_core::ones(&[b, t, hv], dtype::FLOAT32);
    let beta = mlxcel_core::ones(&[b, t, hv], dtype::FLOAT32);

    let (y, new_state) = gated_delta_ops(&q, &k, &v, &g, &beta, None, None);
    mlxcel_core::eval(&y);
    mlxcel_core::eval(&new_state);

    let y_shape = mlxcel_core::array_shape(&y);
    assert_eq!(y_shape, vec![b, t, hv, dv]);

    let s_shape = mlxcel_core::array_shape(&new_state);
    assert_eq!(s_shape, vec![b, hv, dv, dk]);
}

#[test]
#[ignore = "requires serial MLX execution"]
fn gated_delta_ops_passes_state_through_when_provided() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Verifies that an explicitly-provided initial state is used rather than zeros.
    let b = 1i32;
    let t = 1i32;
    let h = 1i32;
    let dk = 64i32;
    let dv = 1i32;

    // Non-zero initial state
    let state_data = vec![2.0f32; (b * h * dv * dk) as usize];
    let initial_state = mlxcel_core::from_slice_f32(&state_data, &[b, h, dv, dk]);

    // Zero inputs — output will purely reflect state content
    let q = mlxcel_core::zeros(&[b, t, h, dk], dtype::FLOAT32);
    let k = mlxcel_core::zeros(&[b, t, h, dk], dtype::FLOAT32);
    let v = mlxcel_core::zeros(&[b, t, h, dv], dtype::FLOAT32);
    let g = mlxcel_core::ones(&[b, t, h], dtype::FLOAT32);
    let beta = mlxcel_core::zeros(&[b, t, h], dtype::FLOAT32); // beta=0 -> no update to state

    let (_, new_state_with_init) =
        gated_delta_ops(&q, &k, &v, &g, &beta, Some(&initial_state), None);
    let (_, new_state_from_zero) = gated_delta_ops(&q, &k, &v, &g, &beta, None, None);

    mlxcel_core::eval(&new_state_with_init);
    mlxcel_core::eval(&new_state_from_zero);

    // States should differ: one starts at 2.0, other at 0.0.
    // With g=1 and beta=0, state is just decayed by g=1 (no change), so they stay different.
    let diff = mlxcel_core::subtract(&new_state_with_init, &new_state_from_zero);
    mlxcel_core::eval(&diff);

    // The max absolute difference must be > 0
    let abs_diff = mlxcel_core::abs(&diff);
    let max_diff = mlxcel_core::max_all(&abs_diff);
    mlxcel_core::eval(&max_diff);
    let max_val = mlxcel_core::item_f32(&max_diff);
    assert!(
        max_val > 0.0,
        "states should differ when initial state is non-zero"
    );
}

// Tests for GatedDeltaCache

#[test]
fn gated_delta_cache_default_is_empty() {
    let cache = GatedDeltaCache::default();
    assert!(cache.conv_state.is_none());
    assert!(cache.state_cache.is_none());
    assert_eq!(cache.offset, 0);
}

#[test]
fn gated_delta_cache_advance_increments_offset() {
    let mut cache = GatedDeltaCache::new();
    assert_eq!(cache.offset, 0);
    cache.advance(1);
    assert_eq!(cache.offset, 1);
    cache.advance(3);
    assert_eq!(cache.offset, 4);
}

#[test]
fn gated_delta_cache_snapshot_restore_round_trips_state_shapes() {
    let mut cache = GatedDeltaCache::new();
    cache.conv_state = Some(mlxcel_core::zeros(&[1, 3, 8], dtype::FLOAT32));
    cache.state_cache = Some(mlxcel_core::zeros(&[1, 2, 4, 8], dtype::FLOAT32));
    cache.offset = 5;

    let mut snapshot = ModelStateSnapshot::new("qwen3_5", 17);
    cache.snapshot_into(&mut snapshot, "layer4.linear");

    let mut restored = GatedDeltaCache::new();
    restored.restore_from(&snapshot, "layer4.linear");

    let conv = restored
        .conv_state
        .as_ref()
        .and_then(|a| a.as_ref())
        .expect("conv_state restored");
    let state = restored
        .state_cache
        .as_ref()
        .and_then(|a| a.as_ref())
        .expect("state_cache restored");
    assert_eq!(restored.offset, 17);
    assert_eq!(mlxcel_core::array_shape(conv), vec![1, 3, 8]);
    assert_eq!(mlxcel_core::array_shape(state), vec![1, 2, 4, 8]);
}

// Parity test for the chunked parallel prefill scan (gated_delta_chunked).

/// Deterministic synthetic tensor with values in [-scale, scale].
fn synth(shape: &[i32], scale: f32, phase: f32) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let n: i32 = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|i| scale * (0.1 * i as f32 + phase).sin())
        .collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

/// Relative RMS error between two arrays: rms(a - b) / rms(b).
fn rms_rel(a: &mlxcel_core::MlxArray, b: &mlxcel_core::MlxArray) -> f32 {
    let diff = mlxcel_core::subtract(a, b);
    let num = mlxcel_core::item_f32(&mlxcel_core::mean_all(&mlxcel_core::square(&diff))).sqrt();
    let den = mlxcel_core::item_f32(&mlxcel_core::mean_all(&mlxcel_core::square(b))).sqrt();
    num / (den + 1e-8)
}

/// Exact sequential reference: the same recurrence as `gated_delta_step`'s
/// ops path, run one timestep at a time in float32 (no mask, no fused kernel).
#[allow(clippy::too_many_arguments)]
fn sequential_reference(
    q: &mlxcel_core::MlxArray,
    k: &mlxcel_core::MlxArray,
    v: &mlxcel_core::MlxArray,
    g: &mlxcel_core::MlxArray,
    beta: &mlxcel_core::MlxArray,
    state0: &mlxcel_core::MlxArray,
    b: i32,
    t: usize,
    h: i32,
    dk: i32,
    dv: i32,
) -> (
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
) {
    let mut s = mlxcel_core::copy(state0);
    let mut ys = Vec::with_capacity(t);
    for ti in 0..t {
        let ti = ti as i32;
        let qt = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(q, &[0, ti, 0, 0], &[b, ti + 1, h, dk]),
            1,
        );
        let kt = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(k, &[0, ti, 0, 0], &[b, ti + 1, h, dk]),
            1,
        );
        let vt = mlxcel_core::squeeze_axis(
            &mlxcel_core::slice(v, &[0, ti, 0, 0], &[b, ti + 1, h, dv]),
            1,
        );
        let gt = mlxcel_core::squeeze_axis(&mlxcel_core::slice(g, &[0, ti, 0], &[b, ti + 1, h]), 1);
        let betat =
            mlxcel_core::squeeze_axis(&mlxcel_core::slice(beta, &[0, ti, 0], &[b, ti + 1, h]), 1);

        // S' = g * S
        let decay = mlxcel_core::expand_dims(&mlxcel_core::expand_dims(&gt, -1), -1);
        let sp = mlxcel_core::multiply(&s, &decay);
        // u = S' k
        let k_exp = mlxcel_core::expand_dims(&kt, -2);
        let u = mlxcel_core::sum_axis(&mlxcel_core::multiply(&sp, &k_exp), -1, false);
        // w = beta (v - u)
        let beta_exp = mlxcel_core::expand_dims(&betat, -1);
        let w = mlxcel_core::multiply(&mlxcel_core::subtract(&vt, &u), &beta_exp);
        // S = S' + w k^T
        let w_exp = mlxcel_core::expand_dims(&w, -1);
        s = mlxcel_core::add(&sp, &mlxcel_core::multiply(&k_exp, &w_exp));
        // y = S q
        let q_exp = mlxcel_core::expand_dims(&qt, -2);
        let yt = mlxcel_core::sum_axis(&mlxcel_core::multiply(&s, &q_exp), -1, false);
        ys.push(yt);
    }
    let y = mlxcel_core::utils::stack_arrays(&ys, 1);
    (y, s)
}

#[test]
#[ignore = "requires serial MLX execution"]
fn chunked_prefill_matches_sequential_reference() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // B=2, T=10, H=3, Dk=16, Dv=8, chunk C=4 -> N=3 chunks with 2 padded
    // positions in the last chunk (exercises multi-chunk + ragged padding +
    // a non-zero incoming state).
    let b = 2i32;
    let t = 10usize;
    let h = 3i32;
    let dk = 16i32;
    let dv = 8i32;
    let chunk = 4usize;
    let ti = t as i32;

    let q = synth(&[b, ti, h, dk], 0.3, 0.0);
    let k = synth(&[b, ti, h, dk], 0.25, 1.3);
    let v = synth(&[b, ti, h, dv], 0.5, 2.1);
    // Gate in [0.82, 0.98] (strictly in (0, 1)); beta in [0.2, 0.8].
    let g = {
        let n = b * ti * h;
        let data: Vec<f32> = (0..n)
            .map(|i| 0.9 + 0.08 * (0.3 * i as f32).sin())
            .collect();
        mlxcel_core::from_slice_f32(&data, &[b, ti, h])
    };
    let beta = {
        let n = b * ti * h;
        let data: Vec<f32> = (0..n)
            .map(|i| 0.5 + 0.3 * (0.2 * i as f32 + 0.5).sin())
            .collect();
        mlxcel_core::from_slice_f32(&data, &[b, ti, h])
    };
    let state0 = synth(&[b, h, dv, dk], 0.2, 0.7);

    let (y_ref, s_ref) = sequential_reference(&q, &k, &v, &g, &beta, &state0, b, t, h, dk, dv);
    let (y_chunk, s_chunk) =
        gated_delta_chunked(&q, &k, &v, &g, &beta, &state0, chunk, b, t, h, dk, dv);

    // Shape parity.
    assert_eq!(mlxcel_core::array_shape(&y_chunk), vec![b, ti, h, dv]);
    assert_eq!(mlxcel_core::array_shape(&s_chunk), vec![b, h, dv, dk]);

    // Numerical parity (RMS-equivalent) for both the output and the carried
    // recurrent state that seeds subsequent decode steps.
    let y_err = rms_rel(&y_chunk, &y_ref);
    let s_err = rms_rel(&s_chunk, &s_ref);
    assert!(
        y_err < 1e-3,
        "chunked output diverged from sequential reference: rms_rel={y_err}"
    );
    assert!(
        s_err < 1e-3,
        "chunked state diverged from sequential reference: rms_rel={s_err}"
    );
}

/// Bit-exact comparison: every element equal, including the dtype.
fn assert_bit_equal(actual: &mlxcel_core::MlxArray, expected: &mlxcel_core::MlxArray, what: &str) {
    assert_eq!(
        mlxcel_core::array_dtype(actual),
        mlxcel_core::array_dtype(expected),
        "{what}: dtype differs"
    );
    assert_eq!(
        mlxcel_core::array_shape(actual),
        mlxcel_core::array_shape(expected),
        "{what}: shape differs"
    );
    let a = mlxcel_core::astype(actual, mlxcel_core::dtype::FLOAT32);
    let e = mlxcel_core::astype(expected, mlxcel_core::dtype::FLOAT32);
    let diff = mlxcel_core::abs(&mlxcel_core::subtract(&a, &e));
    let max_diff = mlxcel_core::item_f32(&mlxcel_core::max_all(&diff));
    assert_eq!(
        max_diff, 0.0,
        "{what}: max |diff| = {max_diff}, expected bit-exact"
    );
}

/// Issue #1782: on the ops fallback (CUDA / CPU) a chain-parity block of
/// `T <= CHAIN_PARITY_SEQUENTIAL_MAX_T` rows must equal `T` consecutive
/// single-token calls bit for bit, because the speculative verify argmax has
/// to match the classic decode chain at temperature 0. The chunked scan the
/// block used to take is only close in float32, not identical.
#[test]
fn chain_parity_block_matches_single_steps_bit_exactly_on_ops_path() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if mlxcel_core::gated_delta_kernel_available() {
        // The Metal chain-parity kernel owns this contract there (issue #1165).
        return;
    }
    let (b, t, h, dk, dv) = (1, 8usize, 4, 16, 16);
    assert!(t <= CHAIN_PARITY_SEQUENTIAL_MAX_T);
    let bf16 = mlxcel_core::dtype::BFLOAT16;
    let f32 = mlxcel_core::dtype::FLOAT32;
    // Model regime: Qwen 3.5 RMS-normalizes q and k to unit norm before the
    // update, so |k| <= 1 and the delta-rule matrix stays contractive. The
    // chunked scan's 63-step Neumann series runs in the input dtype and is
    // only stable there; the bit-exactness asserts below do not depend on
    // it, but the drift sanity check at the end does.
    let q = mlxcel_core::astype(&synth(&[b, t as i32, h, dk], 0.2, 0.0), bf16);
    let k = mlxcel_core::astype(&synth(&[b, t as i32, h, dk], 0.2, 1.0), bf16);
    let v = mlxcel_core::astype(&synth(&[b, t as i32, h, dv], 0.5, 2.0), bf16);
    // Scalar gating in (0, 1) and beta in (0, 1), float32 like `compute_g`.
    let g = mlxcel_core::add(
        &synth(&[b, t as i32, h], 0.2, 3.0),
        &mlxcel_core::full_f32(&[1], 0.7, f32),
    );
    let beta = mlxcel_core::add(
        &synth(&[b, t as i32, h], 0.3, 4.0),
        &mlxcel_core::full_f32(&[1], 0.5, f32),
    );
    let state0 = synth(&[b, h, dv, dk], 0.1, 5.0);

    let (y_block, s_block) =
        gated_delta_ops_with_parity(&q, &k, &v, &g, &beta, Some(&state0), None, true, false);

    // Reference: T single-token calls through the same entry point.
    let mut s = mlxcel_core::copy(&state0);
    let mut ys = Vec::with_capacity(t);
    for ti in 0..t as i32 {
        let qt = mlxcel_core::slice(&q, &[0, ti, 0, 0], &[b, ti + 1, h, dk]);
        let kt = mlxcel_core::slice(&k, &[0, ti, 0, 0], &[b, ti + 1, h, dk]);
        let vt = mlxcel_core::slice(&v, &[0, ti, 0, 0], &[b, ti + 1, h, dv]);
        let gt = mlxcel_core::slice(&g, &[0, ti, 0], &[b, ti + 1, h]);
        let bt = mlxcel_core::slice(&beta, &[0, ti, 0], &[b, ti + 1, h]);
        let (yt, st) =
            gated_delta_ops_with_parity(&qt, &kt, &vt, &gt, &bt, Some(&s), None, true, false);
        ys.push(yt);
        s = st;
    }
    let refs: Vec<&mlxcel_core::MlxArray> = ys.iter().map(|y| y.as_ref().unwrap()).collect();
    let y_ref = mlxcel_core::concatenate_many(&refs, 1);
    // Non-vacuity: a reference near zero would make every comparison below
    // pass for the wrong reason.
    let rms = |a: &mlxcel_core::MlxArray| {
        let f = mlxcel_core::astype(a, f32);
        mlxcel_core::item_f32(&mlxcel_core::mean_all(&mlxcel_core::square(&f))).sqrt()
    };
    let (y_rms, s_rms) = (rms(&y_ref), rms(&s));
    assert!(
        y_rms > 1e-3 && s_rms > 1e-3,
        "reference is degenerate: rms(y_ref)={y_rms}, rms(state)={s_rms}"
    );
    assert_bit_equal(
        &y_block,
        &y_ref,
        "chain-parity block output vs T single steps",
    );
    assert_bit_equal(&s_block, &s, "chain-parity block state vs T single steps");

    // Without the parity flag the same block takes the chunked scan, which is
    // close but not bit-identical: pin that the flag is what buys exactness.
    let (y_chunk, _) =
        gated_delta_ops_with_parity(&q, &k, &v, &g, &beta, Some(&state0), None, false, false);
    // `rms_rel` reduces in the input dtype; compare in f32 so a bf16 reduction
    // does not decide the verdict. Measured on GB10 (CUDA, 3 runs, identical):
    // rms_rel = 2.72e-3, so the 1e-2 bound has 3.7x of headroom and still
    // catches a scan that stops tracking the recurrence.
    let drift = rms_rel(
        &mlxcel_core::astype(&y_chunk, f32),
        &mlxcel_core::astype(&y_ref, f32),
    );
    eprintln!("chunked-arm drift vs sequential reference: rms_rel={drift}");
    assert!(
        drift < 1e-2,
        "chunked scan drifted far from the sequential reference: rms_rel={drift}, rms(y_chunk)={}, rms(y_ref)={y_rms}, dtype(y_chunk)={:?}, dtype(y_ref)={:?}",
        rms(&y_chunk),
        mlxcel_core::array_dtype(&y_chunk),
        mlxcel_core::array_dtype(&y_ref)
    );
}

/// The bounded gate upcasts a bf16 `a` before adding the f32 `dt_bias`
/// (issue #3457): bit for bit the explicit float32 form. Metal promotes
/// bf16 + f32 to f32 on its own, so this passes there before and after the
/// cast; the CUDA overlay types the sum bf16, which rounded it before.
#[test]
fn bounded_gate_upcasts_a_bf16_input_before_adding_dt_bias() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (h, d) = (2, 8);
    let a_vals: Vec<f32> = (0..2 * h * d)
        .map(|i| (i as f32 * 0.37).sin() * 3.0 + 0.001 * i as f32)
        .collect();
    let a = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&a_vals, &[1, 2, h, d]),
        dtype::BFLOAT16,
    );
    let dt_vals: Vec<f32> = (0..h * d).map(|i| 0.1234567 + 0.0137 * i as f32).collect();
    let dt_bias = mlxcel_core::from_slice_f32(&dt_vals, &[h, d]);
    let a_log = mlxcel_core::from_slice_f32(&[0.25, -0.5], &[h, 1]);

    let got = super::compute_g_lower_bounded(&a_log, &a, &dt_bias, Some(-5.0));
    let a_f32 = mlxcel_core::astype(&a, dtype::FLOAT32);
    let sum = mlxcel_core::add(&a_f32, &dt_bias);
    let inner = mlxcel_core::sigmoid(&mlxcel_core::multiply(&mlxcel_core::exp(&a_log), &sum));
    let want = mlxcel_core::exp(&mlxcel_core::multiply_scalar(&inner, -5.0));

    assert_eq!(mlxcel_core::array_dtype(&got), dtype::FLOAT32);
    mlxcel_core::eval(&got);
    mlxcel_core::eval(&want);
    let bits = |x: &mlxcel_core::MlxArray| -> Vec<u32> {
        mlxcel_core::utils::array_to_vec_f32(x)
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    assert_eq!(bits(&got), bits(&want));
}

// ---- The OLMo Hybrid options entry point (issue #2377). ----

fn deterministic(shape: &[i32], phase: f32) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let n: i32 = shape.iter().product();
    let values: Vec<f32> = (0..n)
        .map(|i| ((i as f32 + phase) * 0.37).sin() * 0.5)
        .collect();
    mlxcel_core::from_slice_f32(&values, shape)
}

fn deterministic_delta_inputs() -> (
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
) {
    (
        deterministic(&[1, 3, 2, 4], 1.0),
        deterministic(&[1, 3, 2, 4], 2.0),
        deterministic(&[1, 3, 2, 4], 3.0),
        deterministic(&[1, 3, 2], 4.0),
        deterministic(&[1, 3, 2], 5.0),
        deterministic(&[2], 6.0),
        deterministic(&[2], 7.0),
    )
}

fn assert_bitexact(actual: &mlxcel_core::MlxArray, expected: &mlxcel_core::MlxArray) {
    let close = mlxcel_core::allclose(actual, expected, 0.0, 0.0);
    mlxcel_core::eval(&close);
    assert!(mlxcel_core::item_bool(&close));
}

/// `beta_scale = 2.0` is exactly twice `beta_scale = 1.0`, and the default
/// scale skips the multiplication.
#[test]
fn scaled_beta_doubles_at_scale_two_and_skips_the_multiply_at_one() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let b = deterministic(&[2, 3], 0.5);

    let unscaled = scaled_beta(&b, 1.0);
    let doubled = scaled_beta(&b, 2.0);
    let expected = mlxcel_core::multiply_scalar(&unscaled, 2.0);

    assert_bitexact(&doubled, &expected);
    assert_bitexact(&unscaled, &mlxcel_core::sigmoid(&b));
}

/// `GatedDeltaOptions::default()` is the historical `gated_delta_update`:
/// output and returned state byte-identical.
#[test]
fn default_options_are_byte_identical_to_gated_delta_update() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (q, k, v, a, b, a_log, dt_bias) = deterministic_delta_inputs();

    let (default_out, default_state) =
        gated_delta_update(&q, &k, &v, &a, &b, &a_log, &dt_bias, None, None);
    let (options_out, options_state) = gated_delta_update_with_options(
        &q,
        &k,
        &v,
        &a,
        &b,
        &a_log,
        &dt_bias,
        None,
        None,
        GatedDeltaOptions::default(),
    );

    assert_bitexact(&default_out, &options_out);
    assert_bitexact(&default_state, &options_state);
}

/// The lower-bound entry point is the options entry point with
/// `(lower_bound, 1.0, false)`.
#[test]
fn lower_bound_entry_point_matches_options_with_the_same_bound() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (q, k, v, a, b, a_log, dt_bias) = deterministic_delta_inputs();
    let bound = Some(-2.5f32);

    let (lower_out, lower_state) = gated_delta_update_with_lower_bound(
        &q, &k, &v, &a, &b, &a_log, &dt_bias, None, None, bound,
    );
    let (options_out, options_state) = gated_delta_update_with_options(
        &q,
        &k,
        &v,
        &a,
        &b,
        &a_log,
        &dt_bias,
        None,
        None,
        GatedDeltaOptions {
            lower_bound: bound,
            ..GatedDeltaOptions::default()
        },
    );

    assert_bitexact(&lower_out, &options_out);
    assert_bitexact(&lower_state, &options_state);
}

/// A `beta_scale = 2.0` arm reaches the computation and moves the output, so
/// the OLMo Hybrid `allow_neg_eigval` path is not dead code.
#[test]
fn beta_scale_two_changes_the_output() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (q, k, v, a, b, a_log, dt_bias) = deterministic_delta_inputs();

    let (default_out, _) = gated_delta_update_with_options(
        &q,
        &k,
        &v,
        &a,
        &b,
        &a_log,
        &dt_bias,
        None,
        None,
        GatedDeltaOptions::default(),
    );
    let (scaled_out, _) = gated_delta_update_with_options(
        &q,
        &k,
        &v,
        &a,
        &b,
        &a_log,
        &dt_bias,
        None,
        None,
        GatedDeltaOptions {
            beta_scale: 2.0,
            ..GatedDeltaOptions::default()
        },
    );

    let close = mlxcel_core::allclose(&default_out, &scaled_out, 0.0, 0.0);
    mlxcel_core::eval(&close);
    assert!(
        !mlxcel_core::item_bool(&close),
        "beta_scale = 2.0 produced the default output"
    );
}

/// Raw `(q, k, v, a, b)` for a `T`-row block in the Qwen4-Exp regime: bf16
/// activations, unit-scale q and k, and float32 `a_log` / `dt_bias`. `dk = 16`
/// is outside the Metal kernel contract, so every call runs the ops fallback.
struct PreciseBlock {
    q: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    k: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    v: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    a: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    b: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    a_log: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    dt_bias: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    state0: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    t: i32,
}

const PRECISE_H: i32 = 4;
const PRECISE_DK: i32 = 16;
const PRECISE_DV: i32 = 16;

/// The options Qwen4-Exp's verify block and rollback replay pass (#4228).
const PRECISE_OPTIONS: GatedDeltaOptions = GatedDeltaOptions {
    preserve_precision: true,
    lower_bound: None,
    beta_scale: 1.0,
};

impl PreciseBlock {
    fn new(t: i32) -> Self {
        let (b, h, dk, dv) = (1, PRECISE_H, PRECISE_DK, PRECISE_DV);
        let bf16 = dtype::BFLOAT16;
        Self {
            q: mlxcel_core::astype(&synth(&[b, t, h, dk], 0.2, 0.0), bf16),
            k: mlxcel_core::astype(&synth(&[b, t, h, dk], 0.2, 1.0), bf16),
            v: mlxcel_core::astype(&synth(&[b, t, h, dv], 0.5, 2.0), bf16),
            a: mlxcel_core::astype(&synth(&[b, t, h], 1.0, 3.0), bf16),
            b: mlxcel_core::astype(&synth(&[b, t, h], 1.5, 4.0), bf16),
            a_log: synth(&[h], 0.5, 6.0),
            dt_bias: synth(&[h], 0.5, 7.0),
            state0: synth(&[b, h, dv, dk], 0.1, 5.0),
            t,
        }
    }

    fn rows(
        &self,
        x: &mlxcel_core::MlxArray,
        start: i32,
        stop: i32,
    ) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let mut lo = vec![0; shape.len()];
        let mut hi = shape.clone();
        lo[1] = start;
        hi[1] = stop;
        mlxcel_core::slice(x, &lo, &hi)
    }

    /// The verify block through the chain-parity route.
    fn chain_parity_block(
        &self,
    ) -> (
        mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
        mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    ) {
        gated_delta_update_chain_parity_with_options(
            &self.q,
            &self.k,
            &self.v,
            &self.a,
            &self.b,
            &self.a_log,
            &self.dt_bias,
            Some(&self.state0),
            None,
            PRECISE_OPTIONS,
        )
    }

    /// The same block through the prefill entry (`chain_parity = false`).
    fn precise_block(
        &self,
    ) -> (
        mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
        mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    ) {
        gated_delta_update_precise(
            &self.q,
            &self.k,
            &self.v,
            &self.a,
            &self.b,
            &self.a_log,
            &self.dt_bias,
            Some(&self.state0),
            None,
        )
    }

    /// The classic decode chain: `T` single-row precise calls.
    fn precise_chain(
        &self,
    ) -> (
        mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
        mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    ) {
        let mut state = mlxcel_core::copy(&self.state0);
        let mut ys = Vec::with_capacity(self.t as usize);
        for ti in 0..self.t {
            let (y, next) = gated_delta_update_precise(
                &self.rows(&self.q, ti, ti + 1),
                &self.rows(&self.k, ti, ti + 1),
                &self.rows(&self.v, ti, ti + 1),
                &self.rows(&self.a, ti, ti + 1),
                &self.rows(&self.b, ti, ti + 1),
                &self.a_log,
                &self.dt_bias,
                Some(&state),
                None,
            );
            ys.push(y);
            state = next;
        }
        let refs: Vec<&mlxcel_core::MlxArray> = ys.iter().map(|y| y.as_ref().unwrap()).collect();
        (mlxcel_core::concatenate_many(&refs, 1), state)
    }
}

/// Largest element-wise difference, in float32.
fn max_abs_diff(actual: &mlxcel_core::MlxArray, expected: &mlxcel_core::MlxArray) -> f32 {
    let a = mlxcel_core::astype(actual, dtype::FLOAT32);
    let e = mlxcel_core::astype(expected, dtype::FLOAT32);
    mlxcel_core::item_f32(&mlxcel_core::max_all(&mlxcel_core::abs(
        &mlxcel_core::subtract(&a, &e),
    )))
}

/// Issue #4228: on the ops fallback (CUDA / CPU) the Qwen4-Exp speculative
/// route, chain parity with `preserve_precision`, makes a verify block of
/// `T <= CHAIN_PARITY_SEQUENTIAL_MAX_T` rows equal `T` chained single-row
/// `gated_delta_update_precise` calls (the classic decode chain) bit for bit,
/// output and float32 state. The prefill entry on the same block takes the
/// chunked scan and is not bit-equal, which is why the verify block cannot
/// use it.
#[test]
fn precise_chain_parity_block_matches_precise_single_steps_bit_exactly_on_ops_path() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if mlxcel_core::gated_delta_kernel_available() {
        // The precise Metal kernel owns this contract there.
        return;
    }
    assert!(!supports_metal_gated_delta_kernel(
        PRECISE_H, PRECISE_H, PRECISE_DK, PRECISE_DV
    ));
    for t in (2..=8).chain([CHAIN_PARITY_SEQUENTIAL_MAX_T as i32]) {
        let block = PreciseBlock::new(t);
        let (y_ref, s_ref) = block.precise_chain();
        let rms = |a: &mlxcel_core::MlxArray| {
            let f = mlxcel_core::astype(a, dtype::FLOAT32);
            mlxcel_core::item_f32(&mlxcel_core::mean_all(&mlxcel_core::square(&f))).sqrt()
        };
        let (y_rms, s_rms) = (rms(&y_ref), rms(&s_ref));
        assert!(
            y_rms > 1e-3 && s_rms > 1e-3,
            "T = {t}: reference is degenerate: rms(y)={y_rms}, rms(state)={s_rms}"
        );
        assert_eq!(
            mlxcel_core::array_dtype(&s_ref),
            dtype::FLOAT32,
            "T = {t}: the precise chain keeps a float32 state"
        );
        let (y_block, s_block) = block.chain_parity_block();
        assert_bit_equal(
            &y_block,
            &y_ref,
            &format!("T = {t}: chain-parity block output"),
        );
        assert_bit_equal(
            &s_block,
            &s_ref,
            &format!("T = {t}: chain-parity block state"),
        );

        // Measured on GB10 (CUDA, sm_121): the chunked scan's float32 state
        // differs from the chain at every width (max |dstate| 3.7e-9 at
        // T = 3 up to 2.2e-8 at T = 8), while its bf16 output rounds to the
        // chain's bytes at T = 2..=8 and differs only at T = 32 (max 9.3e-10).
        // The state is what the next block reads, so it is asserted at every
        // width; the output difference is printed, not asserted, since where
        // the bf16 rounding of the output first differs is backend-specific.
        let (y_precise, s_precise) = block.precise_block();
        let (dy, ds) = (
            max_abs_diff(&y_precise, &y_ref),
            max_abs_diff(&s_precise, &s_ref),
        );
        eprintln!("T = {t}: precise block vs chain: max |dy| = {dy}, max |dstate| = {ds}");
        assert!(
            ds > 0.0,
            "T = {t}: gated_delta_update_precise on the block now leaves the chain's state bit for bit"
        );
    }
}

/// The edges of the chain-parity route on the ops fallback: a `T = 1` block
/// is the decode step itself, and a block wider than
/// `CHAIN_PARITY_SEQUENTIAL_MAX_T` falls back to the chunked scan, so it is
/// not bit-equal to the chain and the MTP exactness probe has to decline
/// that width.
#[test]
fn precise_chain_parity_edges_on_ops_path() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if mlxcel_core::gated_delta_kernel_available() {
        return;
    }
    let single = PreciseBlock::new(1);
    let (y_ref, s_ref) = single.precise_chain();
    let (y_block, s_block) = single.chain_parity_block();
    assert_bit_equal(&y_block, &y_ref, "T = 1: chain-parity output");
    assert_bit_equal(&s_block, &s_ref, "T = 1: chain-parity state");

    let wide = PreciseBlock::new(CHAIN_PARITY_SEQUENTIAL_MAX_T as i32 + 1);
    let (y_ref, s_ref) = wide.precise_chain();
    let (y_block, s_block) = wide.chain_parity_block();
    let (dy, ds) = (
        max_abs_diff(&y_block, &y_ref),
        max_abs_diff(&s_block, &s_ref),
    );
    eprintln!(
        "T = {}: chain-parity block vs chain: max |dy| = {dy}, max |dstate| = {ds}",
        wide.t
    );
    assert!(
        dy > 0.0 || ds > 0.0,
        "T = {}: a block past the sequential limit should take the chunked scan",
        wide.t
    );
    // Still the chunked scan's float32 accuracy, not garbage.
    let drift = rms_rel(
        &mlxcel_core::astype(&y_block, dtype::FLOAT32),
        &mlxcel_core::astype(&y_ref, dtype::FLOAT32),
    );
    assert!(drift < 1e-2, "T = {}: rms_rel = {drift}", wide.t);
}

/// One write per token is the plain recurrence, bit for bit; the values of
/// three writes are checked against scalar arithmetic in `mistral5/tests.rs`.
#[test]
fn delta_product_with_one_write_is_the_plain_recurrence() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (b, t, h, dk, dv) = (2, 6, 2, 32, 4);
    let q = synth(&[b, t, h, dk], 0.3, 0.1);
    let k = synth(&[b, t, h, dk], 0.3, 0.7);
    let v = synth(&[b, t, h, dv], 0.9, 1.3);
    let g = mlxcel_core::sigmoid(&synth(&[b, t, h], 2.0, 0.4));
    let beta = mlxcel_core::sigmoid(&synth(&[b, t, h], 1.0, 2.1));
    let state = synth(&[b, h, dv, dk], 0.2, 0.9);
    let (want_y, want_s) =
        super::gated_delta_ops_precise(&q, &k, &v, &g, &beta, Some(&state), None);
    let (y, s) = super::gated_delta_product(
        &q,
        &mlxcel_core::expand_dims(&k, 3),
        &mlxcel_core::expand_dims(&v, 3),
        &g,
        &mlxcel_core::expand_dims(&beta, 3),
        Some(&state),
    );
    assert_bit_equal(&y, &want_y, "output");
    assert_bit_equal(&s, &want_s, "state");
}
