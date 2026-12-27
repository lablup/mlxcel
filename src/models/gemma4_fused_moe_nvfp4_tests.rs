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

//! Gemma 4's use of the fused NVFP4 MoE primitive (`MLXCEL_FUSED_MOE_NVFP4`).
//!
//! The scale checks run everywhere. The `device_*` tests drive the primitive
//! itself and return early unless `mlxcel_core::fused_moe_nvfp4_available()`
//! (a compute capability 12.x device with the primitive built in), so on
//! Metal and other CUDA architectures they pass without running.

use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::{FUSED_MOE_ACTIVATION_GEGLU_TANH, fused_activation_scales};

#[test]
fn activation_scales_take_the_larger_of_gate_and_up() {
    let h = mlxcel_core::FUSED_MOE_NVFP4_DOWN_SCALE_HEADROOM;
    assert_eq!(fused_activation_scales(2.0, 3.0, 5.0), Some((3.0, 5.0 * h)));
    assert_eq!(fused_activation_scales(4.0, 1.0, 0.5), Some((4.0, 0.5 * h)));
}

/// A checkpoint can carry 0 (an expert calibration never routed to, when it
/// is the layer's largest), a negative value, NaN or Inf. The quantize
/// kernels divide by the scale, so each one, in each position, keeps the
/// layer on the existing path.
#[test]
fn activation_scales_refuse_zero_negative_nan_and_inf() {
    // A finite calibration can overflow when the down scale gains headroom.
    assert_eq!(fused_activation_scales(1.0, 1.0, f32::MAX), None);
    for bad in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(fused_activation_scales(bad, 1.0, 1.0), None, "gate {bad}");
        assert_eq!(fused_activation_scales(1.0, bad, 1.0), None, "up {bad}");
        assert_eq!(fused_activation_scales(1.0, 1.0, bad), None, "down {bad}");
    }
}

const E: i32 = 8;
const H: i32 = 256;
const I: i32 = 128;
const K: i32 = 2;
/// E4M3 `1.0`.
const E4M3_ONE: u32 = 0x38;

/// Deterministic pseudo-random words, so a failure reproduces.
fn words(n: usize, seed: u32) -> Vec<u32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        })
        .collect()
}

struct Planes {
    w: [UniquePtr<MlxArray>; 3],
    sf: [UniquePtr<MlxArray>; 3],
    gs: [UniquePtr<MlxArray>; 3],
    in13: UniquePtr<MlxArray>,
    in2: UniquePtr<MlxArray>,
}

fn plane(n: i32, kdim: i32, seed: u32) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let codes = words((E * n * kdim / 8) as usize, seed);
    let w = mlxcel_core::from_slice_u32(&codes, &[E, n, kdim / 8]);
    let sf = vec![E4M3_ONE; (E * n * kdim / 16) as usize];
    let sf = mlxcel_core::astype(
        &mlxcel_core::from_slice_u32(&sf, &[E, n, kdim / 16]),
        dtype::UINT8,
    );
    (w, sf)
}

fn planes() -> Planes {
    let (wg, sg) = plane(I, H, 1);
    let (wu, su) = plane(I, H, 2);
    let (wd, sd) = plane(H, I, 3);
    let gs = |v: f32| mlxcel_core::from_slice_f32(&vec![v; E as usize], &[E]);
    Planes {
        w: [wg, wu, wd],
        sf: [sg, su, sd],
        gs: [gs(0.01), gs(0.011), gs(0.009)],
        in13: mlxcel_core::from_slice_f32(&[0.05], &[1]),
        in2: mlxcel_core::from_slice_f32(&[0.05], &[1]),
    }
}

fn run(p: &Planes, x: &MlxArray, ids: &MlxArray, wts: &MlxArray) -> Vec<f32> {
    let out = mlxcel_core::fused_moe_nvfp4(
        x,
        ids,
        wts,
        &p.w[0],
        &p.sf[0],
        &p.w[1],
        &p.sf[1],
        &p.w[2],
        &p.sf[2],
        &p.gs[0],
        &p.gs[1],
        &p.gs[2],
        &p.in13,
        &p.in2,
        FUSED_MOE_ACTIVATION_GEGLU_TANH,
    )
    .expect("the primitive accepts these shapes");
    let out = mlxcel_core::astype(&out, dtype::FLOAT32);
    mlxcel_core::eval(&out);
    mlxcel_core::utils::array_to_vec_f32(&out)
}

/// `rows` token rows of hidden state (bf16), their expert ids and weights.
/// Row `r` routes to experts `r % E` and `(r * 3 + 1) % E`; `scale` scales
/// every value, and `only_row` zeroes every other row.
fn batch(
    rows: i32,
    scale: f32,
    only_row: Option<i32>,
) -> (
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
) {
    let mut x: Vec<f32> = words((rows * H) as usize, 7)
        .into_iter()
        .map(|w| ((w % 2001) as f32 / 1000.0 - 1.0) * scale)
        .collect();
    if let Some(keep) = only_row {
        for r in (0..rows).filter(|r| *r != keep) {
            x[(r * H) as usize..((r + 1) * H) as usize].fill(0.0);
        }
    }
    let ids: Vec<i32> = (0..rows).flat_map(|r| [r % E, (r * 3 + 1) % E]).collect();
    let wts: Vec<f32> = (0..rows).flat_map(|_| [0.75, 0.25]).collect();
    (
        mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(&x, &[rows, H]),
            dtype::BFLOAT16,
        ),
        mlxcel_core::from_slice_i32(&ids, &[rows, K]),
        mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(&wts, &[rows, K]),
            dtype::BFLOAT16,
        ),
    )
}

fn row(out: &[f32], r: i32) -> &[f32] {
    &out[(r * H) as usize..((r + 1) * H) as usize]
}

fn device() -> bool {
    let on = mlxcel_core::fused_moe_nvfp4_available();
    if !on {
        eprintln!("skipped: the fused NVFP4 MoE primitive is not available on this device");
    }
    on
}

/// G2: the same input twice gives the same bits.
#[test]
fn device_output_is_deterministic() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !device() {
        return;
    }
    let p = planes();
    let (x, ids, wts) = batch(16, 1.0, None);
    let a = run(&p, &x, &ids, &wts);
    let b = run(&p, &x, &ids, &wts);
    assert!(a.iter().all(|v| v.is_finite()), "NaN or Inf in the output");
    assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

/// Requests sharing a batch must not leak into each other's rows: with every
/// row but one zero, the zero rows come out exactly zero, and the live row
/// matches the same row in a batch of one (G3; both sizes take the same lane
/// at E = 8).
#[test]
fn device_rows_do_not_mix_across_a_batch() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !device() {
        return;
    }
    let p = planes();
    let rows = 8;
    let live = 3;
    let (x, ids, wts) = batch(rows, 1.0, Some(live));
    let out = run(&p, &x, &ids, &wts);
    for r in (0..rows).filter(|r| *r != live) {
        assert!(
            row(&out, r).iter().all(|v| *v == 0.0),
            "row {r} picked up another row's value"
        );
    }
    let x1 = mlxcel_core::utils::slice_axis(&x, 0, live, live + 1);
    let ids1 = mlxcel_core::utils::slice_axis(&ids, 0, live, live + 1);
    let wts1 = mlxcel_core::utils::slice_axis(&wts, 0, live, live + 1);
    let alone = run(&p, &x1, &ids1, &wts1);
    assert_eq!(
        row(&out, live)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        alone.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "a row's output depends on the rest of its batch"
    );
}

/// Reversing the rows of a batch reverses the rows of the output.
#[test]
fn device_row_order_permutes_the_output() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !device() {
        return;
    }
    let p = planes();
    let rows = 8;
    let (x, ids, wts) = batch(rows, 1.0, None);
    let rev: Vec<i32> = (0..rows).rev().collect();
    let rev = mlxcel_core::from_slice_i32(&rev, &[rows]);
    let out = run(&p, &x, &ids, &wts);
    let out_rev = run(
        &p,
        &mlxcel_core::take(&x, &rev, 0),
        &mlxcel_core::take(&ids, &rev, 0),
        &mlxcel_core::take(&wts, &rev, 0),
    );
    for r in 0..rows {
        assert_eq!(
            row(&out, r).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            row(&out_rev, rows - 1 - r)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "row {r}"
        );
    }
}

/// Padding rows of the reused workspace are rewritten on every call: a small
/// batch gives the same bits before and after a large call with large values
/// has dirtied the buffer cache.
#[test]
fn device_reused_workspace_does_not_leak_into_the_output() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !device() {
        return;
    }
    let p = planes();
    let (x, ids, wts) = batch(4, 1.0, None);
    let before = run(&p, &x, &ids, &wts);
    let (big_x, big_ids, big_wts) = batch(512, 1000.0, None);
    run(&p, &big_x, &big_ids, &big_wts);
    let after = run(&p, &x, &ids, &wts);
    assert!(
        after.iter().all(|v| v.is_finite()),
        "NaN or Inf in the output"
    );
    assert_eq!(
        before.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        after.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn device_auto_binds_only_declared_layers_with_complete_calibration() {
    use crate::models::switch_layers::{
        FusedMoeNvfp4Mode, fused_moe_nvfp4_mode, nvfp4_expert_plane,
    };
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if !device() || fused_moe_nvfp4_mode() != FusedMoeNvfp4Mode::Auto {
        eprintln!("skipping: needs the fused NVFP4 primitive in auto mode");
        return;
    }
    let prefix = "layers.0.experts.switch_glu";
    let mut weights = super::WeightMap::new();
    for projection in ["gate_proj", "up_proj", "down_proj"] {
        let name = format!("{prefix}.{projection}");
        weights.extend(nvfp4_expert_plane(&name));
        weights.insert(
            format!("{name}.inv_global_scale"),
            mlxcel_core::from_slice_f32(&[1.0; 3], &[3]),
        );
        weights.insert(
            format!("{name}.input_scale"),
            mlxcel_core::from_slice_f32(&[0.01], &[1]),
        );
    }
    let glu = super::SwitchGeGLU::from_weights(&weights, prefix, 16, 4).unwrap();
    let binds = |map: &super::WeightMap, declared| {
        super::FusedNvfp4Experts::from_weights(map, prefix, &glu, declared).is_some()
    };
    assert!(!binds(&weights, false));
    assert!(binds(&weights, true));
    assert!(!binds(&weights, false));
    weights.remove(&format!("{prefix}.down_proj.input_scale"));
    assert!(!binds(&weights, true));
}
