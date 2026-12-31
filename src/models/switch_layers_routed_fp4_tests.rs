// Copyright 2026 Lablup Inc.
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

use mlxcel_core::fp4_policy::{Fp4Mode, Fp4ModeSetting, Fp4ModeSource};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, dtype};

use super::*;

fn mode(mode: Fp4Mode) -> Fp4ModeSetting {
    Fp4ModeSetting {
        mode,
        source: Fp4ModeSource::Environment,
    }
}

fn mxfp4_plane(output: i32, input: i32) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    (
        mlxcel_core::zeros(&[3, output, input / 8], dtype::UINT32),
        mlxcel_core::zeros(&[3, output, input / 32], dtype::UINT8),
    )
}

#[test]
fn generic_expert_stack_fp4_policy_decisions_are_order_independent() {
    let (mx_weight, mx_scales) = mxfp4_plane(32, 64);
    let mx = Mxfp4ExpertPlane::from_parts(&mx_weight, &mx_scales, false, 32, 4, "mxfp4")
        .expect("valid grouped MXFP4 plane");

    let forward = [
        mx.uses_grouped_w4a4_with(mode(Fp4Mode::W4a4), true),
        mx.uses_grouped_w4a4_with(mode(Fp4Mode::Auto), true),
        mx.uses_grouped_w4a4_with(mode(Fp4Mode::W4a16), true),
    ];
    let reverse = [
        mx.uses_grouped_w4a4_with(mode(Fp4Mode::W4a16), true),
        mx.uses_grouped_w4a4_with(mode(Fp4Mode::Auto), true),
        mx.uses_grouped_w4a4_with(mode(Fp4Mode::W4a4), true),
    ];
    assert_eq!(forward, [true, false, false]);
    assert_eq!(reverse, [false, false, true]);
    assert!(
        !mx.uses_grouped_w4a4_with(mode(Fp4Mode::W4a4), false),
        "an unavailable or non-CUDA grouped kernel must keep W4A16"
    );
}

fn nvfp4_stack(prefixes: [&str; 3], scales: [Option<&[f32]>; 3]) -> (WeightMap, [SwitchLinear; 3]) {
    let mut weights = WeightMap::new();
    for (prefix, values) in prefixes.into_iter().zip(scales) {
        weights.extend(nvfp4_expert_plane(prefix));
        weights.insert(
            format!("{prefix}.{INV_GLOBAL_SCALE_LEAF}"),
            mlxcel_core::from_slice_f32(&[1.0, 1.0, 1.0], &[3]),
        );
        if let Some(values) = values {
            weights.insert(
                format!("{prefix}.input_scale"),
                mlxcel_core::from_slice_f32(values, &[values.len() as i32]),
            );
        }
    }
    let projections = prefixes.map(|prefix| {
        SwitchLinear::from_weights_with_mode(&weights, prefix, 16, 4, "nvfp4")
            .expect("valid NVFP4 test plane")
    });
    (weights, projections)
}

#[test]
fn generic_expert_stack_fp4_nv_adapter_requires_every_plane_and_scale() {
    let prefixes = ["moe.gate_proj", "moe.up_proj", "moe.down_proj"];
    let (mut weights, projections) = nvfp4_stack(
        prefixes,
        [Some(&[1.0, 0.0, 2.0]), Some(&[3.0]), Some(&[4.0])],
    );
    let adapter = RoutedNvfp4Adapter::from_weights_when_available(
        &weights,
        prefixes,
        [&projections[0], &projections[1], &projections[2]],
        RoutedNvfp4Activation::SwiGlu,
        1.0,
    );
    assert!(adapter.is_some(), "complete static NVFP4 stack must bind");
    let marker = format!(
        "{}{}",
        prefixes[1],
        mlxcel_core::layers::DENSE_FP4_EXCLUDED_MARKER
    );
    weights.insert(marker.clone(), mlxcel_core::from_slice_f32(&[1.0], &[1]));
    assert!(
        RoutedNvfp4Adapter::from_weights_when_available(
            &weights,
            prefixes,
            [&projections[0], &projections[1], &projections[2]],
            RoutedNvfp4Activation::SwiGlu,
            1.0,
        )
        .is_none()
    );
    weights.remove(&marker);

    let (missing, projections) = nvfp4_stack(prefixes, [Some(&[1.0]), None, Some(&[4.0])]);
    assert!(
        RoutedNvfp4Adapter::from_weights_when_available(
            &missing,
            prefixes,
            [&projections[0], &projections[1], &projections[2]],
            RoutedNvfp4Activation::SwiGlu,
            1.0,
        )
        .is_none(),
        "a missing activation scale must preserve the fallback"
    );

    let regular = SwitchLinear::Regular {
        weight: mlxcel_core::zeros(&[3, 4, 64], dtype::FLOAT32),
    };
    assert!(
        RoutedNvfp4Adapter::from_weights_when_available(
            &weights,
            prefixes,
            [&projections[0], &regular, &projections[2]],
            RoutedNvfp4Activation::SwiGlu,
            1.0,
        )
        .is_none(),
        "a mixed expert stack must not enter the fused three-plane primitive"
    );
}

fn regular_swiglu() -> SwitchGLU {
    let mut weights = WeightMap::new();
    for (leaf, output, input, seed) in [
        ("gate_proj", 4, 3, 1.0),
        ("up_proj", 4, 3, 2.0),
        ("down_proj", 3, 4, 3.0),
    ] {
        let values: Vec<f32> = (0..2 * output * input)
            .map(|i| ((i as f32 + seed) * 0.03125).sin())
            .collect();
        weights.insert(
            format!("moe.{leaf}.weight"),
            mlxcel_core::from_slice_f32(&values, &[2, output, input]),
        );
    }
    SwitchGLU::from_weights(&weights, "moe", 64, 4).expect("regular expert stack")
}

fn f32_values(array: &MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, dtype::FLOAT32);
    mlxcel_core::eval(&array);
    mlxcel_core::utils::array_to_vec_f32(&array)
}

#[test]
fn generic_expert_stack_fp4_unsupported_activation_fallback_preserves_output() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let experts = regular_swiglu().with_activation(SwitchGluActivation::SiTU {
        beta: 2.5,
        linear_beta: Some(1.5),
    });
    assert!(
        experts.routed_nvfp4.is_none(),
        "SiTU is not one of the routed NVFP4 primitive's activations"
    );
    let x = mlxcel_core::from_slice_f32(&[0.5, -0.25, 0.75, -0.5, 0.25, 1.0], &[2, 3]);
    let indices = mlxcel_core::from_slice_u32(&[0, 1, 1, 0], &[2, 2]);
    let scores = mlxcel_core::from_slice_f32(&[0.75, 0.25, 0.4, 0.6], &[2, 2]);

    let got = experts.forward_weighted(&x, &indices, &scores);
    let reference = moe_weighted_sum(
        &experts.forward(&x, &indices),
        &scores,
        mlxcel_core::array_dtype(&x),
    );
    assert_eq!(f32_values(&got), f32_values(&reference));
}

#[cfg(feature = "cuda")]
#[test]
fn partial_nvfp4_calibration_guard_preserves_routed_fallback_output() {
    use mlxcel_core::hardware::{QuantMode, QuantModeSupport, quant_mode_support};

    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if quant_mode_support(QuantMode::Nvfp4) != QuantModeSupport::Native {
        eprintln!("skipping: this backend cannot execute the real NVFP4 fallback fixture");
        return;
    }

    let root = "moe";
    let mut weights = WeightMap::new();
    for (projection, seed) in [("gate_proj", 1_u32), ("up_proj", 11), ("down_proj", 21)] {
        for expert in 0..2 {
            let source = format!("{root}.experts.{expert}.{projection}");
            insert_modelopt_expert_plane(&mut weights, &source, 16, 16, 1.0, seed + expert as u32);
            // Deliberately omit one up-projection scalar. The normal
            // materializer drops this partial bank, so the routed static
            // adapter must decline while the real NVFP4 W4A16 graph remains.
            if projection != "up_proj" || expert == 0 {
                weights.insert(
                    format!("{source}.input_scale"),
                    mlxcel_core::from_slice_f32(&[0.5 + expert as f32 * 0.25], &[1]),
                );
            }
        }
    }
    let mut materialized = false;
    for projection in ["gate_proj", "up_proj", "down_proj"] {
        drain_expert_bank(
            &mut weights,
            &format!("{root}.experts"),
            projection,
            &format!("{root}.switch_mlp.{projection}"),
            &mut materialized,
            Some(2),
        )
        .unwrap();
    }
    let experts =
        SwitchGLU::from_weights_with_mode(&weights, &format!("{root}.switch_mlp"), 16, 4, "nvfp4")
            .expect("real stacked NVFP4 fixture");
    assert!(
        experts.routed_nvfp4.is_none(),
        "partial static calibration must guard the routed W4A4 primitive"
    );

    let x_values: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) / 16.0).collect();
    let x = mlxcel_core::from_slice_f32(&x_values, &[1, 16]);
    let indices = mlxcel_core::from_slice_u32(&[0, 1], &[1, 2]);
    let scores = mlxcel_core::from_slice_f32(&[0.625, 0.375], &[1, 2]);
    let got = experts.forward_weighted(&x, &indices, &scores);
    let reference = moe_weighted_sum(
        &experts.forward(&x, &indices),
        &scores,
        mlxcel_core::array_dtype(&x),
    );
    let got = f32_values(&got);
    let reference = f32_values(&reference);
    assert_eq!(got.len(), reference.len());
    for (i, (got, expected)) in got.iter().zip(&reference).enumerate() {
        assert!(
            (got - expected).abs() <= 1e-6,
            "output {i}: {got} != {expected}"
        );
    }
}

#[test]
fn forced_mxfp4_respects_stacked_and_original_expert_exclusions() {
    let p = "model.layers.1.mlp.experts.gate_proj";
    for exclusion in [
        p,
        "model.layers.1.mlp.experts.2.gate_proj",
        "model.layers.1.mlp.experts.gate_up_proj",
        "unrelated",
    ] {
        let mut weights = WeightMap::new();
        let (w, s) = mxfp4_plane(32, 64);
        weights.insert(format!("{p}.weight"), w);
        weights.insert(format!("{p}.scales"), s);
        let config = serde_json::json!({"quantization":{"mode":"mxfp4","bits":4,"group_size":32,"exclude_modules":[exclusion]}});
        crate::models::sanitize::annotate_dense_fp4_execution(&mut weights, Some(&config), None)
            .unwrap();
        let linear = SwitchLinear::from_weights_with_mode(&weights, p, 32, 4, "mxfp4").unwrap();
        let plane = linear.mxfp4_expert_plane().unwrap();
        assert_eq!(
            plane.uses_grouped_w4a4_with(mode(Fp4Mode::W4a4), true),
            exclusion == "unrelated",
            "{exclusion}"
        );
        let gpt =
            crate::models::gpt_oss_common::ExpertLinear::from_weights(&weights, p, 32, 4, "mxfp4")
                .unwrap();
        assert_eq!(
            gpt.mxfp4_expert_plane()
                .unwrap()
                .uses_grouped_w4a4_with(mode(Fp4Mode::W4a4), true),
            exclusion == "unrelated"
        );
    }
}

#[test]
fn forced_mxfp4_respects_exclusions_before_late_stacking() {
    let mut weights = WeightMap::new();
    for i in 0..3 {
        let p = format!("model.layers.1.mlp.experts.{i}.gate_proj");
        weights.insert(
            format!("{p}.weight"),
            mlxcel_core::zeros(&[32, 8], dtype::UINT32),
        );
        weights.insert(
            format!("{p}.scales"),
            mlxcel_core::zeros(&[32, 2], dtype::UINT8),
        );
    }
    let config = serde_json::json!({"quantization":{"mode":"mxfp4","bits":4,"group_size":32,"exclude_modules":["model.layers.1.mlp.experts.2.gate_proj"]}});
    crate::models::sanitize::annotate_dense_fp4_execution(&mut weights, Some(&config), None)
        .unwrap();
    let linear = SwitchLinear::from_weights_with_mode(
        &weights,
        "model.layers.1.mlp.switch_mlp.gate_proj",
        32,
        4,
        "mxfp4",
    )
    .unwrap();
    assert!(
        !linear
            .mxfp4_expert_plane()
            .unwrap()
            .uses_grouped_w4a4_with(mode(Fp4Mode::W4a4), true)
    );
}
