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

//! KimiLinear's private `MultiLinear` (also loaded by Kimi K3 and GLM-5 Next)
//! checks its planes against the config the same way the core one does
//! (issue #4115): a self-consistent plane of the wrong head count or width,
//! and a dense plane that is not a 3-D float tensor, are refused at load
//! instead of aborting inside MLX at the first forward.

use super::MultiLinear;
use mlxcel_core::dtype;
use mlxcel_core::layers::MlaPlaneDims;
use mlxcel_core::weights::WeightMap;

const DIMS: MlaPlaneDims = MlaPlaneDims {
    heads: 2,
    kv_lora_rank: 64,
    qk_nope: 32,
    v_head: 16,
};

fn dense(shape: &[i32]) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let n: i32 = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|i| (i % 5) as f32 * 0.02).collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

fn insert(weights: &mut WeightMap, prefix: &str, shape: &[i32], quantized: bool) {
    let w = dense(shape);
    if quantized {
        let q = mlxcel_core::quantize_weights(&w, 32, 4);
        weights.insert(
            format!("{prefix}.weight"),
            mlxcel_core::quantized_weights_w(&q),
        );
        weights.insert(
            format!("{prefix}.scales"),
            mlxcel_core::quantized_weights_scales(&q),
        );
        weights.insert(
            format!("{prefix}.biases"),
            mlxcel_core::quantized_weights_biases(&q),
        );
    } else {
        weights.insert(format!("{prefix}.weight"), w);
    }
}

fn pair(embed: &[i32], unembed: &[i32], quantized: bool) -> WeightMap {
    let mut weights = WeightMap::new();
    insert(&mut weights, "attn.embed_q", embed, quantized);
    insert(&mut weights, "attn.unembed_out", unembed, quantized);
    weights
}

fn refusal(weights: &WeightMap) -> String {
    match MultiLinear::load_mla_pair(weights, "attn", 32, 4, DIMS) {
        Ok(_) => panic!("a plane that disagrees with the config must be refused"),
        Err(e) => e,
    }
}

#[test]
fn honest_pair_loads_and_runs() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for quantized in [false, true] {
        let (embed_q, unembed_out) = MultiLinear::load_mla_pair(
            &pair(&[2, 64, 32], &[2, 16, 64], quantized),
            "attn",
            32,
            4,
            DIMS,
        )
        .unwrap_or_else(|e| panic!("honest pair (quantized {quantized}) must load: {e}"));
        let latent = embed_q.forward(&dense(&[1, 2, 3, 32]), true);
        let keys = embed_q.forward(&dense(&[1, 1, 3, 64]), false);
        let out = unembed_out.forward(&latent, true);
        mlxcel_core::eval(&out);
        assert_eq!(mlxcel_core::array_shape(&keys), vec![1, 2, 3, 32]);
        assert_eq!(mlxcel_core::array_shape(&out), vec![1, 2, 3, 16]);
    }
}

#[test]
fn wrong_head_count_and_widths_are_refused() {
    for quantized in [false, true] {
        let cases: [(&[i32], &[i32], &str, &str); 3] = [
            (
                &[3, 64, 32],
                &[2, 16, 64],
                "attn.embed_q.weight",
                "head count",
            ),
            (
                &[2, 64, 64],
                &[2, 16, 64],
                "attn.embed_q.weight",
                "input width",
            ),
            (
                &[2, 64, 32],
                &[2, 32, 64],
                "attn.unembed_out.weight",
                "output width",
            ),
        ];
        for (embed, unembed, tensor, axis) in cases {
            let err = refusal(&pair(embed, unembed, quantized));
            assert!(
                err.contains(tensor) && err.contains(axis),
                "quantized {quantized}, {embed:?}/{unembed:?}: {err}"
            );
        }
    }
}

#[test]
fn dense_plane_of_wrong_rank_or_dtype_is_refused() {
    let mut weights = WeightMap::new();
    weights.insert("attn.embed_q.weight".into(), dense(&[128, 32]));
    let Err(err) = MultiLinear::from_weights(&weights, "attn.embed_q", 32, 4) else {
        panic!("a 2-D dense plane must be refused");
    };
    assert!(
        err.contains("attn.embed_q.weight") && err.contains("3-D"),
        "{err}"
    );

    let mut weights = WeightMap::new();
    weights.insert(
        "attn.embed_q.weight".into(),
        mlxcel_core::zeros(&[2, 64, 32], dtype::INT32),
    );
    let Err(err) = MultiLinear::from_weights(&weights, "attn.embed_q", 32, 4) else {
        panic!("an int32 dense plane must be refused");
    };
    assert!(
        err.contains("attn.embed_q.weight") && err.contains("int32"),
        "{err}"
    );
}
