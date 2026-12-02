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
use serde_json::json;

#[test]
fn hf_remaps_vision_projector_and_decoder_and_fuses_qkv_in_order() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut weights = WeightMap::new();
    for (index, name) in ["q_proj", "k_proj", "v_proj"].into_iter().enumerate() {
        weights.insert(
            format!("vision_tower.encoder.layer.3.attention.{name}.weight"),
            mlxcel_core::from_slice_f32(&[index as f32; 4], &[2, 2]),
        );
    }
    let keys = [
        (
            "vision_tower.encoder.layer.3.attention.projection_layer.bias",
            "vision_model.encoder.layers.3.attn.proj.bias",
        ),
        (
            "vision_tower.embeddings.patch_embeddings.projection.weight",
            "vision_model.embeddings.patch_embedding.weight",
        ),
        ("multi_modal_projector.linear_2.scales", "mlp1.3.scales"),
        (
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
        ),
        (
            "language_model.model.model.norm.weight",
            "language_model.model.norm.weight",
        ),
    ];
    for (src, _) in keys {
        weights.insert(src.to_owned(), mlxcel_core::from_slice_f32(&[1.], &[1]));
    }
    let mapped = remap_hf_weights(weights).unwrap();
    for (_, dst) in keys {
        assert!(mapped.contains_key(dst));
    }
    let qkv = &mapped["vision_model.encoder.layers.3.attn.qkv.weight"];
    assert_eq!(mlxcel_core::array_shape(qkv), [6, 2]);
    assert_eq!(
        mlxcel_core::utils::array_to_vec_f32(qkv),
        [0., 0., 0., 0., 1., 1., 1., 1., 2., 2., 2., 2.]
    );
}

#[test]
fn internvl_quantized_vision_error_names_tensor() {
    let key = "vision_tower.encoder.layer.0.attention.q_proj.scales";
    let weights = WeightMap::from([(key.to_owned(), mlxcel_core::from_slice_f32(&[1.], &[1]))]);
    assert!(
        remap_hf_weights(weights)
            .err()
            .unwrap()
            .to_string()
            .contains(key)
    );
}

#[test]
fn internvl_hf_rejects_unsupported_text_and_vision_configs() {
    for (text, norm, qk, expected) in [
        ("qwen3_moe", "layer_norm", false, "qwen3_moe"),
        ("qwen3", "rms_norm", false, "rms_norm"),
        ("qwen3", "layer_norm", true, "use_qk_norm: true"),
    ] {
        let config = json!({"model_type":"internvl","text_config":{"model_type":text},
            "vision_config":{"norm_type":norm,"use_qk_norm":qk}});
        assert!(
            internvl_activation(&config)
                .unwrap_err()
                .to_string()
                .contains(expected)
        );
    }
}

#[test]
fn internvl_hf_and_chat_select_different_gelu() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let hf =
        internvl_activation(&json!({"model_type":"internvl","text_config":{"model_type":"qwen3"}}))
            .unwrap();
    let chat = internvl_activation(&json!({"model_type":"internvl_chat"})).unwrap();
    // A one-channel projector with a bias of 2 feeds the same scalar to
    // both GELU kernels, independently of the layer normalization.
    let weights = WeightMap::from([
        (
            "mlp1.0.weight".to_owned(),
            mlxcel_core::from_slice_f32(&[1.], &[1]),
        ),
        (
            "mlp1.1.weight".to_owned(),
            mlxcel_core::from_slice_f32(&[0.], &[1, 1]),
        ),
        (
            "mlp1.1.bias".to_owned(),
            mlxcel_core::from_slice_f32(&[2.], &[1]),
        ),
        (
            "mlp1.3.weight".to_owned(),
            mlxcel_core::from_slice_f32(&[1.], &[1, 1]),
        ),
    ]);
    let run = |activation| {
        let connector =
            vision::internvl::InternVLConnector::from_weights(&weights, "mlp1", 1e-5, 1.0, 32, 4)
                .unwrap()
                .with_activation(activation);
        let input = mlxcel_core::from_slice_f32(&[1.], &[1, 1, 1]);
        mlxcel_core::item_f32(&connector.forward(&input))
    };
    assert_eq!(hf, GeluActivation::Tanh);
    assert_eq!(chat, GeluActivation::Erf);
    assert_ne!(run(hf), run(chat));
}
