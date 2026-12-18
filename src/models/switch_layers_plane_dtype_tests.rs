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

//! Load-time dtype checks on quantized expert planes (issue #4119).
//!
//! `gather_qmm` refuses a packed plane that is not `uint32`, and a bias-free
//! (block-float) plane whose scales are not `uint8`, only at the first routed
//! forward pass, where the throw crosses the cxx bridge as an uncatchable
//! abort. These tests drive the real loaders and show both are refused at
//! load, naming the tensor, while honest affine and mxfp4 planes still load.

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::SwitchLinear;

const PREFIX: &str = "model.layers.0.mlp.switch_mlp.gate_proj";
const EXPERTS: i32 = 2;
const OUT: i32 = 4;
/// Input width 64: affine at group 64 / 4-bit packs to 8 words over 1 group;
/// mxfp4 at group 32 packs to 8 words over 2 groups.
const PACKED_IN: i32 = 8;

fn plane(last: i32, dt: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::zeros(&[EXPERTS, OUT, last], dt)
}

fn affine_plane(weight_dtype: i32) -> WeightMap {
    let mut weights = WeightMap::new();
    weights.insert(format!("{PREFIX}.weight"), plane(PACKED_IN, weight_dtype));
    weights.insert(format!("{PREFIX}.scales"), plane(1, dtype::FLOAT16));
    weights.insert(format!("{PREFIX}.biases"), plane(1, dtype::FLOAT16));
    weights
}

fn mxfp4_plane(scales_dtype: i32) -> WeightMap {
    let mut weights = WeightMap::new();
    weights.insert(format!("{PREFIX}.weight"), plane(PACKED_IN, dtype::UINT32));
    weights.insert(format!("{PREFIX}.scales"), plane(2, scales_dtype));
    weights
}

#[test]
fn float_packed_expert_weight_is_refused_at_load() {
    let err = SwitchLinear::from_weights(&affine_plane(dtype::FLOAT32), PREFIX, 64, 4)
        .err()
        .expect("a float32 packed expert plane must not load");
    assert!(
        err.contains(&format!("{PREFIX}.weight")) && err.contains("uint32"),
        "error must name the tensor and the required dtype: {err}"
    );
}

#[test]
fn bias_free_expert_plane_with_float_scales_is_refused_at_load() {
    let err =
        SwitchLinear::from_weights_with_mode(&mxfp4_plane(dtype::FLOAT16), PREFIX, 32, 4, "mxfp4")
            .err()
            .expect("a block-float expert plane with float scales must not load");
    assert!(
        err.contains(&format!("{PREFIX}.scales")) && err.contains("uint8"),
        "error must name the scales tensor and the required dtype: {err}"
    );
}

#[test]
fn per_expert_float_packed_experts_are_refused_at_load() {
    // Unstacked `experts.{idx}` layout: the check runs on the stack that would
    // be stored. (A stack mixing uint32 and float experts is already refused
    // by the per-expert dtype match before stacking.)
    let root = "model.layers.0.mlp";
    let mut weights = WeightMap::new();
    for idx in 0..2 {
        let dt = dtype::FLOAT32;
        let key = |leaf: &str| format!("{root}.experts.{idx}.gate_proj.{leaf}");
        weights.insert(key("weight"), mlxcel_core::zeros(&[OUT, PACKED_IN], dt));
        weights.insert(key("scales"), mlxcel_core::zeros(&[OUT, 1], dtype::FLOAT16));
        weights.insert(key("biases"), mlxcel_core::zeros(&[OUT, 1], dtype::FLOAT16));
    }
    let err = SwitchLinear::from_weights(&weights, PREFIX, 64, 4)
        .err()
        .expect("float packed experts must not load");
    assert!(
        err.contains(&format!("{PREFIX}.weight")) && err.contains("uint32"),
        "error must name the stacked tensor and the required dtype: {err}"
    );
}

#[test]
fn honest_affine_and_mxfp4_expert_planes_still_load() {
    let affine = SwitchLinear::from_weights(&affine_plane(dtype::UINT32), PREFIX, 64, 4)
        .expect("an honest affine expert plane must load");
    assert!(matches!(affine, SwitchLinear::Quantized { .. }));
    let mxfp4 =
        SwitchLinear::from_weights_with_mode(&mxfp4_plane(dtype::UINT8), PREFIX, 32, 4, "mxfp4")
            .expect("an honest mxfp4 expert plane must load");
    assert!(matches!(mxfp4, SwitchLinear::Quantized { .. }));
    // The mode-less entry point infers mxfp4 from the uint8 scales.
    SwitchLinear::from_weights(&mxfp4_plane(dtype::UINT8), PREFIX, 64, 4)
        .expect("an honest mxfp4 expert plane must load without a declared mode");
}

#[test]
fn family_local_expert_loader_refuses_a_float_packed_plane() {
    // Hunyuan MoE keeps its own expert type; it runs the same check.
    let prefix = "model.layers.0.mlp.experts.gate_proj";
    let mut weights = WeightMap::new();
    weights.insert(format!("{prefix}.weight"), plane(PACKED_IN, dtype::FLOAT32));
    weights.insert(format!("{prefix}.scales"), plane(1, dtype::FLOAT16));
    weights.insert(format!("{prefix}.biases"), plane(1, dtype::FLOAT16));
    let err = crate::models::hunyuan_moe::SwitchLinear::from_weights(&weights, prefix, 64, 4)
        .err()
        .expect("a float32 packed expert plane must not load");
    assert!(
        err.contains(&format!("{prefix}.weight")) && err.contains("uint32"),
        "unhelpful error: {err}"
    );
    weights.insert(format!("{prefix}.weight"), plane(PACKED_IN, dtype::UINT32));
    assert!(
        crate::models::hunyuan_moe::SwitchLinear::from_weights(&weights, prefix, 64, 4).is_ok(),
        "an honest affine expert plane must load"
    );
}
