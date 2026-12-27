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

//! `MLXCEL_FUSED_MOE_NVFP4`: the flag, the architecture rule, the startup
//! line, and the loader's handling of the experts' static `input_scale`.

use mlxcel_core::weights::WeightMap;

use super::{
    FusedMoeNvfp4Backend, FusedMoeNvfp4Mode, fused_moe_nvfp4_backend_from,
    fused_moe_nvfp4_log_line, fused_moe_nvfp4_mode_from,
};
use crate::models::sanitize::{
    is_numbered_expert_projection, layer_input_scale_max, stack_expert_input_scale_max,
};

#[test]
fn unset_follows_checkpoint_and_explicit_modes_override_it() {
    for value in [None, Some("auto"), Some(" AUTO ")] {
        let (mode, unknown) = fused_moe_nvfp4_mode_from(value);
        assert_eq!((mode, unknown), (FusedMoeNvfp4Mode::Auto, false));
        assert!(!mode.allows(false));
        assert!(mode.allows(true));
        assert_eq!(
            fused_moe_nvfp4_backend_from(mode, Some((12, 1)), || true),
            FusedMoeNvfp4Backend::CudaSm12x
        );
        assert_eq!(
            fused_moe_nvfp4_backend_from(mode, Some((12, 1)), || false),
            FusedMoeNvfp4Backend::None
        );
        assert_eq!(
            fused_moe_nvfp4_backend_from(mode, Some((10, 0)), || unreachable!()),
            FusedMoeNvfp4Backend::None
        );
    }
    assert!(FusedMoeNvfp4Mode::W4a4.allows(false));
    assert!(!FusedMoeNvfp4Mode::Off.allows(true));
    assert_eq!(
        fused_moe_nvfp4_mode_from(Some("")),
        (FusedMoeNvfp4Mode::Off, false)
    );
    assert_eq!(
        fused_moe_nvfp4_mode_from(Some("0")),
        (FusedMoeNvfp4Mode::Off, false)
    );
    assert_eq!(
        fused_moe_nvfp4_mode_from(Some("w4a4")),
        (FusedMoeNvfp4Mode::W4a4, false)
    );
    assert_eq!(
        fused_moe_nvfp4_mode_from(Some(" W4A4 ")),
        (FusedMoeNvfp4Mode::W4a4, false)
    );
    // Anything else is off and reported, including spellings that turn
    // other switches on: this one changes the output numerics.
    for other in ["1", "on", "true", "w4a16", "yes"] {
        assert_eq!(
            fused_moe_nvfp4_mode_from(Some(other)),
            (FusedMoeNvfp4Mode::Off, true),
            "{other}"
        );
    }
}

#[test]
fn backend_is_sm12x_only_with_the_flag_and_the_primitive() {
    let on = FusedMoeNvfp4Mode::W4a4;
    for cc in [(12, 0), (12, 1)] {
        assert_eq!(
            fused_moe_nvfp4_backend_from(on, Some(cc), || true),
            FusedMoeNvfp4Backend::CudaSm12x,
            "{cc:?}"
        );
        assert_eq!(
            fused_moe_nvfp4_backend_from(on, Some(cc), || false),
            FusedMoeNvfp4Backend::None,
            "{cc:?} without the primitive"
        );
        assert_eq!(
            fused_moe_nvfp4_backend_from(FusedMoeNvfp4Mode::Off, Some(cc), || true),
            FusedMoeNvfp4Backend::None,
            "{cc:?} with the flag off"
        );
    }
}

/// B200 (10.x), Hopper, Ampere and a non-CUDA backend (Metal, ROCm, CPU)
/// keep the existing path whatever the flag says, without asking the build.
#[test]
fn backend_is_none_on_other_architectures_and_off_cuda() {
    for cc in [
        Some((10, 0)),
        Some((10, 3)),
        Some((9, 0)),
        Some((8, 0)),
        Some((8, 9)),
        None,
    ] {
        let backend = fused_moe_nvfp4_backend_from(FusedMoeNvfp4Mode::W4a4, cc, || {
            panic!("availability must not be queried for {cc:?}")
        });
        assert_eq!(backend, FusedMoeNvfp4Backend::None, "{cc:?}");
    }
}

#[test]
fn startup_line_names_backend_mode_and_architecture() {
    assert_eq!(
        fused_moe_nvfp4_log_line(
            FusedMoeNvfp4Mode::W4a4,
            Some((12, 1)),
            FusedMoeNvfp4Backend::CudaSm12x
        ),
        "fused NVFP4 MoE: backend=cuda-sm12x mode=w4a4 compute_capability=12.1"
    );
    assert_eq!(
        fused_moe_nvfp4_log_line(FusedMoeNvfp4Mode::W4a4, None, FusedMoeNvfp4Backend::None),
        "fused NVFP4 MoE: backend=none (existing expert path) mode=w4a4 compute_capability=none"
    );
}

#[test]
fn numbered_expert_projection_prefixes() {
    for yes in [
        "language_model.model.layers.0.experts.0.gate_proj",
        "model.layers.29.experts.127.up_proj",
        "experts.5.down_proj",
    ] {
        assert!(is_numbered_expert_projection(yes), "{yes}");
    }
    for no in [
        "language_model.model.layers.0.mlp.gate_proj",
        "model.layers.0.experts.switch_glu.gate_proj",
        "model.layers.0.experts.x.gate_proj",
        "model.layers.0.experts..gate_proj",
        "model.layers.0.shared.0.gate_proj",
        "model.layers.0.experts.0.o_proj",
        "gate_proj",
    ] {
        assert!(!is_numbered_expert_projection(no), "{no}");
    }
}

#[test]
fn layer_maximum_skips_zero_and_keeps_nan_visible() {
    assert_eq!(layer_input_scale_max(&[]), None);
    assert_eq!(layer_input_scale_max(&[0.0, 3.5, 244.0, 0.0]), Some(244.0));
    assert!(
        layer_input_scale_max(&[1.0, f32::NAN, 2.0])
            .unwrap()
            .is_nan()
    );
    assert_eq!(
        layer_input_scale_max(&[1.0, f32::INFINITY]),
        Some(f32::INFINITY)
    );
    assert_eq!(layer_input_scale_max(&[-2.0, -1.0]), Some(-1.0));
}

fn expert_map(scales: &[Option<f32>]) -> WeightMap {
    let mut weights = WeightMap::new();
    for (e, scale) in scales.iter().enumerate() {
        let prefix = format!("layers.0.experts.{e}.gate_proj");
        weights.insert(
            format!("{prefix}.weight"),
            mlxcel_core::from_slice_u32(&[0; 4], &[2, 2]),
        );
        if let Some(v) = scale {
            weights.insert(
                format!("{prefix}.input_scale"),
                mlxcel_core::from_slice_f32(&[*v], &[]),
            );
        }
    }
    weights
}

#[test]
fn stacking_stores_the_layer_maximum_and_drops_the_per_expert_scalars() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = expert_map(&[Some(0.0), Some(12.5), Some(3.0)]);
    stack_expert_input_scale_max(
        &mut weights,
        "layers.0.experts",
        "gate_proj",
        "layers.0.experts.switch_glu.gate_proj",
    );
    let stored = weights
        .get("layers.0.experts.switch_glu.gate_proj.input_scale")
        .expect("the layer maximum is stored");
    assert_eq!(mlxcel_core::array_shape(stored), vec![1]);
    assert_eq!(mlxcel_core::utils::array_to_vec_f32(stored), vec![12.5]);
    assert!(
        !weights
            .keys()
            .any(|k| k.ends_with(".input_scale") && k.contains(".experts.0"))
    );
    // The planes stay for `drain_numbered_expert_planes`.
    assert!(weights.contains_key("layers.0.experts.2.gate_proj.weight"));
}

#[test]
fn stacking_stores_nothing_when_an_expert_lacks_the_scale() {
    let mut weights = expert_map(&[Some(1.0), None, Some(2.0)]);
    stack_expert_input_scale_max(
        &mut weights,
        "layers.0.experts",
        "gate_proj",
        "layers.0.experts.switch_glu.gate_proj",
    );
    assert!(!weights.contains_key("layers.0.experts.switch_glu.gate_proj.input_scale"));
}

#[test]
fn invalid_expert_input_scale_cannot_hide_behind_a_valid_maximum() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let stacked = "layers.0.experts.switch_glu.gate_proj";
    for bad in [
        vec![-1.0],
        vec![f32::NAN],
        vec![f32::INFINITY],
        vec![1.0, 2.0],
    ] {
        let mut weights = expert_map(&[Some(1.0), None]);
        weights.insert(
            "layers.0.experts.1.gate_proj.input_scale".into(),
            mlxcel_core::from_slice_f32(&bad, &[bad.len() as i32]),
        );
        weights.insert(
            format!("{stacked}.input_scale"),
            mlxcel_core::from_slice_f32(&[3.0], &[1]),
        );
        stack_expert_input_scale_max(&mut weights, "layers.0.experts", "gate_proj", stacked);
        assert!(!weights.contains_key(&format!("{stacked}.input_scale")));
    }
}
