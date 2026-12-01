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
use crate::models::{
    embedding_test_support::mlx_test_guard, popular_dense_batched_decode_tests::tiny_granite_model,
};
use mx::utils::array_to_vec_f32;

#[test]
fn granite_docling_cached_features_and_chunked_logits() {
    let _guard = mlx_test_guard();
    let model = tiny_granite_model();
    let ids = mx::from_slice_i32(&[1, 7, 7, 7, 7, 2, 3, 4, 5], &[1, 9]);
    let embeds = model.input_embeddings(&ids);
    let page = mx::from_slice_f32(&[1., 2., 3.], &[1, 3, 1, 1]);
    let cache = Mutex::new(VisionFeatureCache::new(1));
    let data: Vec<_> = (0..32).map(|n| (n as f32 * 0.23).sin()).collect();
    let cold = cached_page(&page, Some(&cache), || {
        Ok(DeepStackFeatures::new(
            mx::from_slice_f32(&data, &[4, 8]),
            vec![mx::from_slice_f32(&data, &[4, 8])],
        ))
    })
    .unwrap();
    let warm = cached_page(&page, Some(&cache), || panic!("cache miss")).unwrap();
    let no_taps = DeepStackFeatures::new(mx::copy(&cold.hidden_states), vec![]);
    let pack = |p| pack_features(&ids, &embeds, 7, &[p]).unwrap().inputs_embeds;
    let predict = |e: &MlxArray| project(&model, 8, e, &mut model.make_caches(), None, None);
    let inputs = pack(cold);
    let expected = array_to_vec_f32(&predict(&inputs));
    assert_eq!(expected, array_to_vec_f32(&predict(&pack(warm))));
    let baseline = array_to_vec_f32(&predict(&pack(no_taps)));
    assert!(
        expected[32..64]
            .iter()
            .zip(&baseline[32..64])
            .any(|(a, b)| (a - b).abs() > 1e-4)
    );

    let mut caches = model.make_caches();
    let mut offset = 0;
    let mut actual = Vec::new();
    for len in [1, 3, 5] {
        let chunk = mx::slice(&inputs, &[0, offset, 0], &[1, offset + len, 16]);
        actual.extend(array_to_vec_f32(&project(
            &model,
            8,
            &chunk,
            &mut caches,
            None,
            None,
        )));
        offset += len;
    }
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }
}

#[test]
fn granite_docling_page_order_and_slot_validation() {
    let _guard = mlx_test_guard();
    let ids = mx::from_slice_i32(&[1, 0, 1, 1], &[2, 2]);
    let text = mx::ones(&[2, 2, 1], mx::dtype::FLOAT32);
    let page = |values: &[f32]| {
        DeepStackFeatures::new(
            mx::from_slice_f32(values, &[values.len() as i32, 1]),
            vec![],
        )
    };
    let packed = pack_features(&ids, &text, 1, &[page(&[3., 4.]), page(&[5.])]).unwrap();
    assert_eq!(array_to_vec_f32(&packed.inputs_embeds), [3., 1., 4., 5.]);
    let error = pack_features(&ids, &text, 1, &[page(&[3.])]).err().unwrap();
    assert!(error.contains("3 image tokens") && error.contains("1 features"));
}
