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

//! The three-convolution downsampler and the hidden-only LFM2 trunk.

use super::*;
use crate::models::lfm2::ModelArgs;

fn filled(shape: &[i32], value: f32) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_f32(
        &vec![value; shape.iter().map(|&d| d as usize).product()],
        shape,
    )
}

fn read_f32(array: &MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, mlxcel_core::dtype::FLOAT32);
    match mlxcel_core::try_array_to_raw_bytes(&array) {
        Ok(bytes) => bytes
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        Err(_) => Vec::new(),
    }
}

pub(in crate::audio::lfm3_audio) fn downsampler_weights() -> WeightMap {
    let mut weights = WeightMap::new();
    let p = "audio_tower.downsample";
    for name in ["conv_in", "conv_mid", "conv_end"] {
        weights.insert(format!("{p}.{name}.weight"), filled(&[4, 3, 3, 1], 0.02));
        weights.insert(format!("{p}.{name}.bias"), filled(&[4], 0.0));
    }
    for name in ["lin_mid", "lin_end"] {
        weights.insert(format!("{p}.{name}.weight"), filled(&[4, 1, 1, 4], 0.02));
        weights.insert(format!("{p}.{name}.bias"), filled(&[4], 0.0));
    }
    weights.insert(format!("{p}.lin_out.weight"), filled(&[64, 64], 0.02));
    weights.insert(format!("{p}.lin_out.bias"), filled(&[64], 0.0));
    weights
}

pub(in crate::audio::lfm3_audio) fn tiny_trunk_weights() -> WeightMap {
    let mut weights = WeightMap::new();
    for layer in 0..3 {
        let p = format!("model.layers.{layer}");
        if layer < 2 {
            weights.insert(format!("{p}.conv.conv.weight"), filled(&[8, 3, 1], 0.02));
            weights.insert(format!("{p}.conv.in_proj.weight"), filled(&[24, 8], 0.02));
            weights.insert(format!("{p}.conv.out_proj.weight"), filled(&[8, 8], 0.02));
        } else {
            weights.insert(
                format!("{p}.self_attn.q_proj.weight"),
                filled(&[8, 8], 0.02),
            );
            weights.insert(
                format!("{p}.self_attn.k_proj.weight"),
                filled(&[4, 8], 0.02),
            );
            weights.insert(
                format!("{p}.self_attn.v_proj.weight"),
                filled(&[4, 8], 0.02),
            );
            weights.insert(
                format!("{p}.self_attn.out_proj.weight"),
                filled(&[8, 8], 0.02),
            );
            weights.insert(
                format!("{p}.self_attn.q_layernorm.weight"),
                filled(&[4], 1.0),
            );
            weights.insert(
                format!("{p}.self_attn.k_layernorm.weight"),
                filled(&[4], 1.0),
            );
        }
        weights.insert(format!("{p}.operator_norm.weight"), filled(&[8], 1.0));
        weights.insert(format!("{p}.ffn_norm.weight"), filled(&[8], 1.0));
        weights.insert(
            format!("{p}.feed_forward.gate_proj.weight"),
            filled(&[8, 8], 0.02),
        );
        weights.insert(
            format!("{p}.feed_forward.up_proj.weight"),
            filled(&[8, 8], 0.02),
        );
        weights.insert(
            format!("{p}.feed_forward.down_proj.weight"),
            filled(&[8, 8], 0.02),
        );
    }
    weights.insert("model.embedding_norm.weight".to_string(), filled(&[8], 1.0));
    weights
}

#[test]
fn the_downsampler_halves_the_lengths_to_one_row_per_eight_frames() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let weights = downsampler_weights();
    let geometry = EncoderGeometry {
        dim_in: NUM_MEL_BINS,
        dim_conv: 4,
        dim_out: 64,
        sliding_window: 32,
    };
    let downsampler = Downsampler::from_weights(&weights, &geometry).expect("downsampler");
    let features = filled(&[1, 128, 5, 1], 0.01);
    let out = downsampler.forward(&features, &[5]);
    let shape = mlxcel_core::array_shape(&out);
    assert_eq!(shape, vec![1, 1, 64], "downsampler output shape {shape:?}");
}

#[test]
fn trunk_padding_frames_do_not_change_valid_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let args = ModelArgs {
        model_type: "lfm2".into(),
        vocab_size: 2,
        hidden_size: 8,
        num_hidden_layers: 3,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        norm_eps: 1e-5,
        conv_bias: false,
        conv_l_cache: 3,
        rope_theta_top_level: Some(1e6),
        rope_parameters: None,
        conv_causal: true,
        full_attn_idxs: None,
        layer_types: Some(vec!["conv".into(), "conv".into(), "full_attention".into()]),
        intermediate_size: Some(8),
        moe_intermediate_size: None,
        num_experts: None,
        num_experts_per_tok: None,
        num_dense_layers: None,
        norm_topk_prob: None,
        use_expert_bias: None,
        routed_scaling_factor: 1.0,
        eos_token_id: None,
        quantization: None,
    };
    let model = Lfm2Model::from_hidden_weights(args, tiny_trunk_weights()).expect("trunk");

    let real: Vec<f32> = (0..8 * 5).map(|i| (i as f32) * 0.1).collect();
    let embeds = mlxcel_core::from_slice_f32(&real, &[1, 5, 8]);
    let padded: Vec<f32> = {
        let mut v = real.clone();
        v.extend(vec![0.0; 8 * 3]);
        v
    };
    let padded = mlxcel_core::from_slice_f32(&padded, &[1, 8, 8]);
    let mask_real = mlxcel_core::utils::create_causal_mask_with_window_full(5, 0, Some(32));
    let mask_padded = mlxcel_core::utils::create_causal_mask_with_window_full(8, 0, Some(32));

    let out_real = read_f32(&model.forward_hidden_with_mask(&embeds, Some(&mask_real)));
    let out_padded = read_f32(&model.forward_hidden_with_mask(&padded, Some(&mask_padded)));
    for row in 0..5 {
        for col in 0..8 {
            let a = out_real[row * 8 + col];
            let b = out_padded[row * 8 + col];
            assert!((a - b).abs() < 1e-4, "row {row} col {col}: {a} vs {b}");
        }
    }
}
