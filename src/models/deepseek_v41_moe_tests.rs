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

//! The router's image-selection contract: `bias_vl` steers expert selection
//! only at image positions, and the routing weights stay unbiased.

use super::{ModelArgs, Router, ScoringFunc, V41Moe};
use crate::models::embedding_test_support::mlx_test_guard;
use mlxcel_core::utils::array_to_vec_f32;
use mlxcel_core::weights::WeightMap;

/// Four experts with strictly increasing logits for `x = [1, 1]`, top-2, no
/// renormalization. `bias_vl` is huge for experts 0 and 1, so an image position
/// must select `{0, 1}` while text selects `{2, 3}`.
fn router() -> Router {
    Router {
        weight: mlxcel_core::from_slice_f32(&[0.1, 0.1, 0.5, 0.5, 1.0, 1.0, 1.5, 1.5], &[4, 2]),
        bias: mlxcel_core::from_slice_f32(&[0.0, 0.0, 0.0, 0.0], &[4]),
        bias_vl: Some(mlxcel_core::from_slice_f32(&[10.0, 10.0, 0.0, 0.0], &[4])),
        top_k: 2,
        scoring: ScoringFunc::SqrtSoftplus,
        gate_temp: 1.0,
        norm_topk_prob: false,
        route_scale: 1.0,
    }
}

fn selected(router: &Router, image: bool) -> Vec<i32> {
    let x = mlxcel_core::from_slice_f32(&[1.0, 1.0], &[1, 2]);
    let raw = if image { 1 } else { 0 };
    let mask = mlxcel_core::from_slice_i32(&[raw], &[1, 1]);
    let mask = mlxcel_core::astype(&mask, mlxcel_core::dtype::BOOL);
    let (indices, _) = router.forward(&x, Some(&mask));
    let indices = mlxcel_core::astype(&indices, mlxcel_core::dtype::FLOAT32);
    let mut out: Vec<i32> = array_to_vec_f32(&indices)
        .into_iter()
        .map(|value| value as i32)
        .collect();
    out.sort_unstable();
    out
}

#[test]
fn image_positions_select_with_bias_vl_and_text_positions_with_bias() {
    let _guard = mlx_test_guard();
    let router = router();
    assert_eq!(selected(&router, false), vec![2, 3]);
    assert_eq!(selected(&router, true), vec![0, 1]);
}

/// Without `bias_vl` (the text-only checkpoint) the image mask is inert, so a
/// text checkpoint carrying image ids in a prompt cannot change routing.
#[test]
fn absent_bias_vl_ignores_the_image_mask() {
    let _guard = mlx_test_guard();
    let mut router = router();
    router.bias_vl = None;
    assert_eq!(selected(&router, false), selected(&router, true));
    assert_eq!(selected(&router, true), vec![2, 3]);
}

#[test]
fn routing_weights_round_inside_each_expert_activation() {
    let _guard = mlx_test_guard();
    let gate = mlxcel_core::full_f32(&[1, 2, 1, 3], 1.0, mlxcel_core::dtype::FLOAT32);
    let up = mlxcel_core::full_f32(&[1, 2, 1, 3], 1.46, mlxcel_core::dtype::FLOAT32);
    let weights = mlxcel_core::from_slice_f32(&[1.0, 0.3], &[1, 2]);
    let h = super::expert_activation(&gate, &up, 10.0, Some(&weights));
    assert_eq!(
        array_to_vec_f32(&h),
        [1.125, 1.125, 1.125, 0.3125, 0.3125, 0.3125]
    );
}

/// 32/8 describes as many packed bits as 64/4, so only the input width shows
/// that the declared layout does not fit the plane. `gather_qmm` would abort
/// on it.
#[test]
fn an_expert_layout_of_another_width_is_refused_at_load() {
    let _guard = mlx_test_guard();
    let mut weights = WeightMap::new();
    let plane = mlxcel_core::from_slice_f32(&[1.0; 2 * 64 * 64], &[2, 64, 64]);
    for name in ["gate_proj", "up_proj", "down_proj"] {
        let packed = mlxcel_core::quantize_weights(&plane, 64, 4);
        for (suffix, value) in [
            ("weight", mlxcel_core::quantized_weights_w(&packed)),
            ("scales", mlxcel_core::quantized_weights_scales(&packed)),
            ("biases", mlxcel_core::quantized_weights_biases(&packed)),
        ] {
            weights.insert(format!("mlp.switch_mlp.{name}.{suffix}"), value);
        }
    }
    let load = |group_size: i32, bits: i32| {
        let block = serde_json::json!({"group_size": group_size, "bits": bits});
        let args = ModelArgs {
            hidden_size: 64,
            moe_intermediate_size: 64,
            quantization: Some(serde_json::from_value(block).unwrap()),
            ..ModelArgs::default()
        };
        V41Moe::from_weights(&weights, &args, "mlp").err().unwrap()
    };
    // The layout that was saved gets as far as the router, which is not here.
    let saved = load(64, 4);
    assert!(saved.contains("mlp.gate"), "{saved}");
    let other = load(32, 8);
    assert!(other.contains("input width"), "{other}");
}
