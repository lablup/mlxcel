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

use super::*;
use mx::utils::array_to_vec_f32;
use serde_json::json;

fn params() -> DashParams {
    DashParams::from_config(&json!({
        "sparse_attention_config": {
            "dash_stage0": "head_cls", "sparse_block_size": 4, "sparse_local_block": 2,
            "dash_topk_blocks": 2, "sparse_index_dim": 8, "page_token_id": 7, "image_token_id": 9,
            "per_page_image_tokens": 6, "sparse_main_rope_mode": "page2d",
            "sparse_rope_page_pairs": 1, "sparse_rope_page_mod": 2,
            "sparse_main_rope_tok_freq_mode": "resample"
        },
        "language_config": {
            "rope_theta": 500000, "rope_scaling": {"type":"yarn", "factor":4, "attention_factor":1.0}
        }
    }), 1, 8).unwrap()
}

#[test]
fn prompt_pages_coordinates_and_candidates() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let p = params();
    let mut ids = vec![1, 2, 3];
    let mut pages = vec![0; 3];
    for page in 1..=3 {
        ids.push(7);
        ids.extend([9; 6]);
        pages.extend([page; 7]);
    }
    ids.extend([4, 5, 6, 2, 3]);
    pages.extend([0; 5]);
    let mut state = DashState::new(&ids, &p);
    let (tok, page) = state.prompt.coords.as_ref().unwrap();
    assert_eq!(*page, pages);
    assert_eq!(tok[..4], [0, 1, 2, 0]);
    assert_eq!(tok.last(), Some(&7));
    assert_eq!(array_to_vec_f32(&state.prompt.pf_cnt), [3., 7., 7., 7.]);
    let ctx = state.build_context(&p, &vector(&ids), 0, dtype::FLOAT32);
    let mask = array_to_vec_f32(ctx.candidates.as_ref().unwrap());
    assert_eq!(mask[12 * 8..13 * 8], [0., 0., 1., 1., 1., 0., 0., 0.]);
    assert_eq!(mask[28 * 8..], [1.; 8]);
    // Response PAGE moves back to the first image page and resumes after prefill.
    let ctx = state.build_context(&p, &vector(&[7]), 29, dtype::FLOAT32);
    assert_eq!(mx::item_i32(&state.tok), 7);
    assert_eq!(mx::item_i32(&state.page), 1);
    assert_eq!(
        array_to_vec_f32(ctx.candidates.as_ref().unwrap()),
        [0., 1., 1., 0., 0., 0., 0., 0.]
    );
    let sin = array_to_vec_f32(&ctx.sin);
    assert!((sin[0] - 7.0f32.sin()).abs() < 1e-6);
    assert!((sin[3] - 1.0f32.sin()).abs() < 1e-6);
}

#[test]
fn yarn_fallback_uses_config_attention_factor() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let p = params();
    for ids in [[1, 9], [1, 7]] {
        let mut state = DashState::new(&ids, &p);
        let ctx = state.build_context(&p, &vector(&ids), 0, dtype::FLOAT32);
        assert_eq!(mx::array_shape(&ctx.cos), [1, 1, 2, 8]);
        assert_eq!(array_to_vec_f32(&ctx.cos)[..8], [1.; 8]);
        assert_eq!(array_to_vec_f32(&ctx.sin)[..8], [0.; 8]);
    }
}

#[test]
fn dash_calibration_uses_sparse_layer_ordinal() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let p = DashParams::from_config(
        &json!({
            "dash_stage0": "head_cls", "sparse_attention_freq":[1],
            "dash_scale_per_layer":[2,4], "dash_floor_per_layer":[0.1,0.2]
        }),
        3,
        4,
    )
    .unwrap();
    assert_eq!(p.idx_scale, [1., 2., 2.]);
    assert_eq!(p.floor, [0.1, 0.2, 0.2]);
}
