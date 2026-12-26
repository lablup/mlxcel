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

//! Last-row prefill logits coverage for [`Lfm3AudioModel`] (#4490).

use std::path::PathBuf;

use mlxcel_core::weights::WeightMap;

use super::{Lfm3AudioConfig, Lfm3AudioModel};
use crate::models::embedding_test_support::Rng;

const TINY_AUDIO_CONFIG: &str = r#"{
    "model_type": "lfm3_audio",
    "codebooks": 1,
    "audio_vocab_size": 4,
    "maskgit_steps": 1,
    "interleaved_n_text": 6,
    "interleaved_n_audio": 12,
    "eos_token_id": [28, 29],
    "audio_token_id": 30,
    "audio_out_token_id": 31,
    "audio_start_token_id": 26,
    "text_end_token_id": 29,
    "mixed_start_token_id": 27,
    "lfm": {
        "model_type": "lfm3",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "sliding_window": 16,
        "use_sandwich_norm": true,
        "tie_word_embeddings": true,
        "norm_eps": 1e-5,
        "conv_L_cache": 3,
        "conv_bias": false,
        "layer_types": ["conv", "conv", "full_attention", "sliding_attention"]
    },
    "depthformer": {
        "vocab_size": 1,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "sliding_window": 16,
        "use_sandwich_norm": false,
        "tie_word_embeddings": true,
        "norm_eps": 1e-5,
        "conv_L_cache": 3,
        "conv_bias": false,
        "layer_types": ["full_attention"]
    },
    "encoder": {
        "dim_in": 128,
        "dim_conv": 4,
        "dim_out": 8,
        "sliding_window": 32,
        "lfm": {
            "model_type": "lfm2",
            "vocab_size": 2,
            "hidden_size": 8,
            "intermediate_size": 8,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "norm_eps": 1e-5,
            "conv_bias": false,
            "conv_L_cache": 3,
            "layer_types": ["conv", "full_attention"]
        }
    },
    "preprocessor": {
        "feature_type": "log_mel",
        "sample_rate": 16000,
        "waveform_dtype": "float32",
        "channel_reduction": "mean",
        "n_mels": 128,
        "n_fft": 400,
        "win_length": 400,
        "hop_length": 160,
        "window": "hann",
        "window_periodic": true,
        "center": false,
        "normalized": false,
        "onesided": true,
        "power": 2.0,
        "f_min": 0.0,
        "f_max": 8000.0,
        "mel_scale": "slaney",
        "mel_norm": "slaney",
        "log_base": 10,
        "logmel_floor": -12.0,
        "normalization": {"type": "affine", "offset": 4.0, "divisor": 4.0},
        "padding": {
            "side": "right",
            "mode": "constant",
            "value": 0.0,
            "minimum_samples": 400,
            "length_alignment_offset": 400,
            "length_alignment_multiple": 160
        }
    }
}"#;

fn tiny_audio_config() -> Lfm3AudioConfig {
    Lfm3AudioConfig::parse(TINY_AUDIO_CONFIG).expect("tiny LFM3-Audio config parses")
}

fn tiny_audio_weights() -> WeightMap {
    let mut rng = Rng::new(4490);
    let mut weights = WeightMap::new();
    let mut put = |name: &str, shape: &[i32]| {
        weights.insert(name.to_string(), rng.tensor(shape, 0.25));
    };

    // Backbone (`language_model.*`, 2 short-conv + 1 full-attn + 1 sliding-attn).
    put("language_model.model.embed_tokens.weight", &[32, 16]);
    put("language_model.model.embedding_norm.weight", &[16]);
    for i in 0..4 {
        for norm in [
            "operator_norm",
            "ffn_norm",
            "post_ffn_norm",
            "post_operator_norm",
        ] {
            put(
                &format!("language_model.model.layers.{i}.{norm}.weight"),
                &[16],
            );
        }
        put(
            &format!("language_model.model.layers.{i}.feed_forward.w1.weight"),
            &[24, 16],
        );
        put(
            &format!("language_model.model.layers.{i}.feed_forward.w3.weight"),
            &[24, 16],
        );
        put(
            &format!("language_model.model.layers.{i}.feed_forward.w2.weight"),
            &[16, 24],
        );
        if i < 2 {
            put(
                &format!("language_model.model.layers.{i}.conv.in_proj.weight"),
                &[48, 16],
            );
            put(
                &format!("language_model.model.layers.{i}.conv.out_proj.weight"),
                &[16, 16],
            );
            put(
                &format!("language_model.model.layers.{i}.conv.conv.weight"),
                &[16, 3, 1],
            );
        } else {
            for (proj, shape) in [
                ("q_proj", &[16, 16][..]),
                ("k_proj", &[8, 16]),
                ("v_proj", &[8, 16]),
                ("o_proj", &[16, 16]),
                ("gate_proj", &[2, 16]),
                ("q_norm", &[8]),
                ("k_norm", &[8]),
            ] {
                put(
                    &format!("language_model.model.layers.{i}.self_attn.{proj}.weight"),
                    shape,
                );
            }
        }
    }

    // Audio encoder downsampler (128 mel bins / 8 = 16 freq bins * 4 channels = 64).
    for name in ["conv_in", "conv_mid", "conv_end"] {
        put(
            &format!("audio_tower.downsample.{name}.weight"),
            &[4, 3, 3, 1],
        );
        put(&format!("audio_tower.downsample.{name}.bias"), &[4]);
    }
    for name in ["lin_mid", "lin_end"] {
        put(
            &format!("audio_tower.downsample.{name}.weight"),
            &[4, 1, 1, 4],
        );
        put(&format!("audio_tower.downsample.{name}.bias"), &[4]);
    }
    put("audio_tower.downsample.lin_out.weight", &[8, 64]);
    put("audio_tower.downsample.lin_out.bias", &[8]);

    // Audio encoder LFM2 trunk (layer 0 conv, layer 1 full_attention).
    put("audio_tower.lfm.layers.0.conv.conv.weight", &[8, 3, 1]);
    put("audio_tower.lfm.layers.0.conv.in_proj.weight", &[24, 8]);
    put("audio_tower.lfm.layers.0.conv.out_proj.weight", &[8, 8]);
    for proj in ["q_proj", "out_proj"] {
        put(
            &format!("audio_tower.lfm.layers.1.self_attn.{proj}.weight"),
            &[8, 8],
        );
    }
    for proj in ["k_proj", "v_proj"] {
        put(
            &format!("audio_tower.lfm.layers.1.self_attn.{proj}.weight"),
            &[4, 8],
        );
    }
    for norm in ["q_layernorm", "k_layernorm"] {
        put(
            &format!("audio_tower.lfm.layers.1.self_attn.{norm}.weight"),
            &[4],
        );
    }
    for layer in 0..2 {
        put(
            &format!("audio_tower.lfm.layers.{layer}.operator_norm.weight"),
            &[8],
        );
        put(
            &format!("audio_tower.lfm.layers.{layer}.ffn_norm.weight"),
            &[8],
        );
        for ffn in ["gate_proj", "up_proj", "down_proj"] {
            put(
                &format!("audio_tower.lfm.layers.{layer}.feed_forward.{ffn}.weight"),
                &[8, 8],
            );
        }
    }
    put("audio_tower.lfm.embedding_norm.weight", &[8]);

    // Audio projector (dim_out = 8 -> backbone hidden = 16).
    put("audio_projector.layer_norm.weight", &[8]);
    put("audio_projector.layer_norm.bias", &[8]);
    put("audio_projector.linear_1.weight", &[16, 8]);
    put("audio_projector.linear_1.bias", &[16]);
    put("audio_projector.linear_2.weight", &[16, 16]);
    put("audio_projector.linear_2.bias", &[16]);

    // Codebook table (1 codebook * 4 codes, backbone hidden = 16) and depth decoder.
    put("codebook_embedding.weight", &[4, 16]);
    put("depth_decoder.depth_linear.weight", &[8, 16]);
    put("depth_decoder.mask_embedding", &[8]);
    put("depth_decoder.depth_embeddings.0.embedding.weight", &[4, 8]);
    put(
        "depth_decoder.depth_embeddings.0.embedding_norm.weight",
        &[8],
    );
    put("depth_decoder.model.embedding_norm.weight", &[8]);
    for norm in ["operator_norm", "ffn_norm"] {
        put(&format!("depth_decoder.model.layers.0.{norm}.weight"), &[8]);
    }
    put(
        "depth_decoder.model.layers.0.feed_forward.w1.weight",
        &[16, 8],
    );
    put(
        "depth_decoder.model.layers.0.feed_forward.w3.weight",
        &[16, 8],
    );
    put(
        "depth_decoder.model.layers.0.feed_forward.w2.weight",
        &[8, 16],
    );
    for (proj, shape) in [
        ("q_proj", &[8, 8][..]),
        ("k_proj", &[4, 8]),
        ("v_proj", &[4, 8]),
        ("o_proj", &[8, 8]),
        ("gate_proj", &[2, 8]),
        ("q_norm", &[4]),
        ("k_norm", &[4]),
    ] {
        put(
            &format!("depth_decoder.model.layers.0.self_attn.{proj}.weight"),
            shape,
        );
    }

    weights
}

fn tiny_audio_model() -> Lfm3AudioModel {
    Lfm3AudioModel::from_weights(tiny_audio_config(), tiny_audio_weights(), PathBuf::new())
        .expect("tiny LFM3-Audio model builds")
}

crate::models::last_row_logits_harness::last_row_case!(
    lfm3_audio_last_row_logits,
    tiny_audio_model,
    embeddings
);
