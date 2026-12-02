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

#[test]
fn reference_shuffle_and_positions() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // mlx-vlm granite_docling/vision.py, coarse 4x4 patches -> 2x2 tokens.
    let sequence: Vec<_> = (0..16).map(|i| i as f32).collect();
    let x = mx::from_slice_f32(&sequence, &[1, 16, 1]);
    assert_eq!(
        array_to_vec_f32(&pixel_shuffle(&x, 4, 2)),
        [
            0., 1., 4., 5., 2., 3., 6., 7., 8., 9., 12., 13., 10., 11., 14., 15.
        ]
    );
    let table = array_to_vec_f32(&sincos(8, 2));
    let origin = [0., 0., 1., 1.];
    let offset = [0.84147096, 0.009999833, 0.5403023, 0.99995];
    for (actual, expected) in table.iter().zip(
        [
            origin, origin, offset, origin, origin, offset, offset, offset,
        ]
        .concat(),
    ) {
        assert!((actual - expected).abs() < 1e-7);
    }
}

fn config() -> GraniteDoclingVisionConfig {
    GraniteDoclingVisionConfig {
        hidden_size: 64,
        intermediate_size: 64,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        image_size: 8,
        patch_size: 2,
        out_hidden_size: 64,
        scale_factor: 2,
        deepstack_visual_indexes: vec![0],
        ..Default::default()
    }
}

fn weights(quantize: bool) -> WeightMap {
    let mut map = WeightMap::new();
    let mut seed = 17041_u32;
    let mut param = |name: &str, shape: &[i32]| {
        let key = format!("vision_model.{name}");
        let n: i32 = shape.iter().product();
        let data: Vec<_> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = ((seed >> 8) as f32 / 16777216.0 - 0.5) * 0.15;
                if shape.len() == 1 && name.ends_with("weight") {
                    1. + v
                } else {
                    v
                }
            })
            .collect();
        let value = mx::from_slice_f32(&data, shape);
        if quantize && shape.len() == 2 {
            // Two encoder projections differ from both their siblings and the global hint.
            let group_size = if matches!(
                name,
                "encoder.layers.0.self_attn.k_proj.weight" | "encoder.layers.0.mlp.fc2.weight"
            ) {
                32
            } else {
                64
            };
            let q = mx::quantize_weights_with_mode(&value, group_size, 8, "affine");
            let base = key.strip_suffix(".weight").unwrap();
            map.insert(format!("{base}.scales"), mx::quantized_weights_scales(&q));
            map.insert(format!("{base}.biases"), mx::quantized_weights_biases(&q));
            map.insert(key, mx::quantized_weights_w(&q));
        } else {
            map.insert(key, value);
        }
    };
    param("embeddings.patch_embedding.weight", &[64, 3, 2, 2]);
    param("embeddings.patch_embedding.bias", &[64]);
    param("embeddings.position_embedding.weight", &[16, 64]);
    for name in [
        "encoder.layers.0.self_attn.q_proj",
        "encoder.layers.0.self_attn.k_proj",
        "encoder.layers.0.self_attn.v_proj",
        "encoder.layers.0.self_attn.out_proj",
        "encoder.layers.0.mlp.fc1",
        "encoder.layers.0.mlp.fc2",
        "connector.coarse.deepstack_mergers.0.linear_2",
    ] {
        param(&format!("{name}.weight"), &[64, 64]);
        param(&format!("{name}.bias"), &[64]);
    }
    for (name, width) in [
        ("encoder.layers.0.layer_norm1", 64),
        ("encoder.layers.0.layer_norm2", 64),
        ("post_layernorm", 64),
        ("connector.ln_in", 64),
        ("connector.ln_mid", 64),
        ("connector.ln_out", 64),
        ("connector.coarse.deepstack_mergers.0.layer_norm", 256),
    ] {
        param(&format!("{name}.weight"), &[width]);
        param(&format!("{name}.bias"), &[width]);
    }
    param(
        "connector.coarse.deepstack_mergers.0.linear_1.weight",
        &[64, 256],
    );
    param("connector.coarse.deepstack_mergers.0.linear_1.bias", &[64]);
    param("connector.coarse.projection.weight", &[64, 256]);
    param("connector.mlp_fc2.weight", &[64, 64]);
    map
}

#[test]
fn dense_and_packed_towers_agree_for_multiple_tiles() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let cfg = config();
    let pixels: Vec<_> = (0..384).map(|i| (i as f32 * 0.175).sin()).collect();
    let pixels = mx::from_slice_f32(&pixels, &[2, 8, 8, 3]);
    let run = |q| {
        GraniteDoclingTower::from_weights(&weights(q), &cfg, 64, 8)
            .unwrap()
            .forward(&pixels)
            .unwrap()
    };
    let dense = run(false);
    let packed = run(true);
    assert_eq!(packed.deepstack.len(), 1);
    for (a, b) in [
        (&dense.hidden_states, &packed.hidden_states),
        (&dense.deepstack[0], &packed.deepstack[0]),
    ] {
        assert_eq!(mx::array_shape(b), [8, 64]);
        for (a, b) in array_to_vec_f32(a).iter().zip(array_to_vec_f32(b)) {
            assert!((a - b).abs() < 0.055, "{a} vs {b}");
        }
    }
}

#[test]
fn malformed_packed_sidecar_is_a_named_load_error() {
    let mut w = weights(true);
    for name in [
        "embeddings.position_embedding",
        "encoder.layers.0.self_attn.q_proj",
    ] {
        let key = format!("vision_model.{name}.scales");
        let original = w
            .insert(key.clone(), mx::from_slice_f32(&[0.5], &[1, 1]))
            .unwrap();
        let err = GraniteDoclingTower::from_weights(&w, &config(), 64, 8)
            .err()
            .expect("bad scales");
        assert!(err.contains(name), "{err}");
        w.insert(key, original);
    }
}

#[test]
fn nondivisible_grid_fails_validation() {
    let cfg = GraniteDoclingVisionConfig {
        scale_factor: 3,
        ..config()
    };
    assert!(cfg.validate().unwrap_err().contains("scale_factor"));
}
