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

//! `FusedQKVLinear::forward_rows`: below its row threshold a dense fused plane
//! runs three GEMMs on row views of the fused weight. Each view holds exactly
//! the separate projection's weight, so the three outputs must equal the
//! separate `Linear` projections byte for byte, and at or above the threshold
//! the call must be the plain fused forward.

use super::{FusedQKVLinear, Linear};
use crate::{MlxArray, UniquePtr, dtype, ffi, weights::WeightMap};

fn random(seed: u64, shape: &[i32]) -> UniquePtr<MlxArray> {
    ffi::random_seed(seed);
    // SAFETY: a null key draws from the global generator seeded above.
    let n = unsafe { ffi::random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    let v = ffi::astype(&n, dtype::BFLOAT16);
    ffi::eval(&v);
    v
}

fn bytes(a: &MlxArray) -> Vec<u8> {
    let c = ffi::contiguous(a, false);
    ffi::eval(&c);
    ffi::array_to_raw_bytes(&c)
}

#[test]
fn forward_rows_views_match_the_separate_projections() {
    let _lock = crate::streams::lock_default_device();
    let (n_heads, n_kv_heads, head_dim, hidden) = (4, 2, 64, 256);
    let prefix = "model.layers.0.self_attn";
    let mut weights = WeightMap::new();
    for (i, (plane, heads)) in [
        ("q_proj", n_heads),
        ("k_proj", n_kv_heads),
        ("v_proj", n_kv_heads),
    ]
    .into_iter()
    .enumerate()
    {
        weights.insert(
            format!("{prefix}.{plane}.weight"),
            random(70 + i as u64, &[heads * head_dim, hidden]),
        );
    }
    let fused = FusedQKVLinear::from_weights_separate(
        &weights, prefix, 64, 4, n_heads, n_kv_heads, head_dim,
    )
    .expect("dense planes concatenate");
    for rows in [1, 8, 9] {
        let x = random(80, &[rows, 1, hidden]);
        let (q, k, v) = fused.forward_rows(&x, 16);
        for (label, got) in [("q", &q), ("k", &k), ("v", &v)] {
            let plane = Linear::from_weights(&weights, &format!("{prefix}.{label}_proj"))
                .expect("dense plane loads");
            assert_eq!(
                bytes(got),
                bytes(&plane.forward(&x)),
                "{label} at {rows} rows differs from the separate projection"
            );
        }
        // At or above the threshold: the fused forward itself.
        let (q1, k1, v1) = fused.forward_rows(&x, 1);
        let (q2, k2, v2) = fused.forward(&x);
        assert_eq!(bytes(&q1), bytes(&q2));
        assert_eq!(bytes(&k1), bytes(&k2));
        assert_eq!(bytes(&v1), bytes(&v2));
    }
}
