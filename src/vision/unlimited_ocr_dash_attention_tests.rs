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
use mlxcel_core::utils::array_to_vec_f32;
use serde_json::json;

#[test]
fn entmax15_is_sparse() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let inputs = mx::from_slice_f32(&[3., 2.9, 0.5, -1e4, 1., 1., 1., 1.], &[2, 4]);
    let probs = array_to_vec_f32(&entmax15(&inputs));
    for row in probs.chunks_exact(4) {
        assert!((row.iter().sum::<f32>() - 1.).abs() < 1e-5);
    }
    assert_eq!(probs[3], 0.);
    assert!(probs[0] > probs[1] && probs[1] > probs[2]);
    assert_eq!(&probs[4..], &[0.25; 4]);
}

#[test]
fn decode_gather_matches_dense_mask() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let params = DashParams::from_config(
        &json!({
            "dash_stage0": "head_cls", "sparse_block_size": 4, "sparse_local_block": 1,
            "sparse_index_dim": 8, "dash_topk_blocks": 3
        }),
        1,
        8,
    )
    .unwrap();
    let tensor = |length: i32, phase: f32| {
        let data: Vec<_> = (0..length * 8)
            .map(|i| (i as f32 * 0.123 + phase).sin())
            .collect();
        mx::from_slice_f32(&data, &[1, 1, length, 8])
    };
    let head_cls = mx::reshape(&tensor(1, 0.31), &[8]);
    for pos in [2, 9, 21, 22] {
        let length = pos + 1;
        let blocks = (length + 3) / 4;
        let q = tensor(length, 0.);
        let k = tensor(length, 1.);
        let v = tensor(length, 2.);
        let iq = tensor(length, 3.);
        let ik = tensor(length, 4.);
        for restricted in [false, true] {
            let allowed: Vec<_> = (0..length * blocks)
                .map(|i| i32::from(!restricted || i % blocks == 1))
                .collect();
            let allowed = mx::astype(
                &mx::from_slice_i32(&allowed, &[length, blocks]),
                dtype::BOOL,
            );
            let mut dense = DashLayerCache::default();
            let reference = dense.attend(
                &q,
                mx::copy(&k),
                mx::copy(&v),
                &iq,
                &ik,
                &head_cls,
                Some(&allowed),
                &params,
                0,
                0,
            );
            let mut decode = DashLayerCache::default();
            let prefix = |x: &MlxArray| slice_axis(x, 2, 0, pos);
            // The prefix updates both the KV and pending/completed index keys.
            let _ = decode.attend(
                &prefix(&q),
                prefix(&k),
                prefix(&v),
                &prefix(&iq),
                &prefix(&ik),
                &head_cls,
                None,
                &params,
                0,
                0,
            );
            let last = |x: &MlxArray| slice_axis(x, 2, pos, length);
            let actual = decode.attend(
                &last(&q),
                last(&k),
                last(&v),
                &last(&iq),
                &last(&ik),
                &head_cls,
                Some(&slice_axis(&allowed, 0, pos, length)),
                &params,
                0,
                pos,
            );
            for (a, b) in array_to_vec_f32(&actual)
                .iter()
                .zip(array_to_vec_f32(&last(&reference)))
            {
                assert!(
                    (a - b).abs() < 1e-5,
                    "pos={pos}, restricted={restricted}: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn trained_block_summaries_and_page_fallback_match_reference() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut p = DashParams::from_config(
        &json!({
            "dash_stage0":"head_cls", "sparse_block_size":2, "sparse_index_dim":2,
            "dash_sigma":0.8,"dash_topk_blocks":2,"dash_prior_floor":0.001
        }),
        1,
        2,
    )
    .unwrap();
    p.idx_scale[0] = 1.15;
    let keys = mx::from_slice_f32(
        &[
            1., 2., 2., -1., -1., 1., 0., 2., 1., 1., -1., -1., 2., 1., 0., -2.,
        ],
        &[8, 2],
    );
    let cls = mx::from_slice_f32(&[0.35, -0.8], &[2]);
    let mut cache = DashLayerCache::default();
    cache.add_index_keys(slice_axis(&keys, 0, 0, 3), &cls, &p);
    assert_eq!(
        mx::array_shape(cache.pending_index_keys.as_deref().unwrap()),
        [1, 2]
    );
    cache.add_index_keys(slice_axis(&keys, 0, 3, 8), &cls, &p);
    assert!(cache.pending_index_keys.is_none());

    // Numeric oracle from the released MLX implementation, with a nonzero
    // classifier vector so a plain average cannot produce these summaries.
    let near = |actual: &MlxArray, expected: &[f32]| {
        let values = array_to_vec_f32(actual);
        assert_eq!(values.len(), expected.len());
        for (a, b) in values.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    };
    near(
        cache.summaries.as_deref().unwrap(),
        &[
            1.874851, -0.624551, -0.578885, 1.421115, -0.307877, -0.307877, 0.462210, -1.306685,
        ],
    );
    let query = mx::from_slice_f32(&[0.25, 0.5, 1., 1.], &[2, 2]);
    let scores = block_scores(
        &query,
        cache.summaries.as_deref(),
        &mx::from_slice_i32(&[6, 7], &[2]),
        4,
        &p,
    );
    // Row 0 has remote candidates; row 1 only admits a local block, so it
    // falls back to all remote blocks before centering the valid log priors.
    let pages = mx::astype(
        &mx::from_slice_i32(&[1, 0, 1, 0, 0, 0, 0, 1], &[2, 4]),
        dtype::BOOL,
    );
    let selected = route_select(&scores, Some(&pages), &p, 0);
    near(&selected.blocks, &[0., 2., 0., 1.]);
    near(&selected.bias, &[0.281328, -0.281328, 0.296829, -0.296829]);
    near(&selected.valid, &[1.; 4]);
}
