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

#[test]
fn gdn_conv_state_spans_prefill_and_decode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args: ModelArgs = serde_json::from_value(serde_json::json!({
        "hidden_size":2,
        "gdn_config":{"num_heads":1,"head_dim_k":2,"head_dim_v":2,"short_conv_kernel":3}
    }))
    .unwrap();
    let mut weights = WeightMap::new();
    let eye = mx::from_slice_f32(&[1., 0., 0., 1.], &[2, 2]);
    for (name, scale) in [("q", 1.), ("k", 2.), ("v", 3.), ("g", 1.), ("o", 1.)] {
        weights.insert(
            format!("attn.{name}_proj.weight"),
            mx::multiply_scalar(&eye, scale),
        );
    }
    for name in ["a", "b"] {
        weights.insert(
            format!("attn.{name}_proj.weight"),
            mx::from_slice_f32(&[0.1, 0.2], &[1, 2]),
        );
    }
    for name in ["q", "k", "v"] {
        weights.insert(
            format!("attn.{name}_conv1d.weight"),
            mx::from_slice_f32(&[0.6, 0.3, 0.1, 0.1, 0.3, 0.6], &[2, 3, 1]),
        );
    }
    for name in ["A_log", "dt_bias"] {
        weights.insert(format!("attn.{name}"), mx::zeros(&[1], mx::dtype::FLOAT32));
    }
    weights.insert(
        "attn.o_norm.weight".into(),
        mx::from_slice_f32(&[1., 1.], &[2]),
    );
    let gdn = Gdn::load(&weights, "attn", &args).unwrap();
    let x = mx::from_slice_f32(&[1., 2., 2., 1., 1., 3., 3., 1.], &[1, 4, 2]);
    let mut full = GatedDeltaCache::new();
    let y = gdn.forward(&x, &mut full);
    let mut chunked = GatedDeltaCache::new();
    let _prefill = gdn.forward(&slice_axis(&x, 1, 0, 3), &mut chunked);
    let expected = mx::from_slice_f32(
        &[2., 1., 4., 2., 6., 3., 1., 3., 2., 6., 3., 9.],
        &[1, 2, 6],
    );
    let close =
        |a: &MlxArray, b: &MlxArray| assert!(mx::item_bool(&mx::allclose(a, b, 1e-5, 1e-5)));
    close(chunked.conv_state.as_deref().unwrap(), &expected);
    let next = gdn.forward(&slice_axis(&x, 1, 3, 4), &mut chunked);
    close(&next, &slice_axis(&y, 1, 3, 4));
    close(
        chunked.conv_state.as_deref().unwrap(),
        full.conv_state.as_deref().unwrap(),
    );
    close(
        chunked.state_cache.as_deref().unwrap(),
        full.state_cache.as_deref().unwrap(),
    );
    assert_eq!(chunked.offset, 4);
}
