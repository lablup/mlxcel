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
use serde_json::{Value, json};

fn tiny_lfm3(layer_types: &[&str]) -> Value {
    json!({
        "vocab_size": 128000,
        "hidden_size": 2048,
        "intermediate_size": 7680,
        "num_hidden_layers": layer_types.len(),
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "sliding_window": 256,
        "use_sandwich_norm": true,
        "tie_word_embeddings": true,
        "norm_eps": 1e-5,
        "conv_L_cache": 7,
        "conv_bias": false,
        "layer_types": layer_types,
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0},
            "sliding_attention": {"rope_theta": 10000.0}
        },
        "eos_token_id": 124900,
    })
}

pub(in crate::audio::lfm3_audio) fn checkpoint() -> Value {
    json!({
        "model_type": "lfm3_audio",
        "codebooks": 12,
        "audio_vocab_size": 2017,
        "maskgit_steps": 3,
        "interleaved_n_text": 6,
        "interleaved_n_audio": 12,
        "eos_token_id": [124900, 125014],
        "quantization": {"group_size": 64, "bits": 8, "mode": "affine"},
        "lfm": tiny_lfm3(&["conv", "full_attention"]),
        "depthformer": {
            "vocab_size": 1,
            "hidden_size": 1024,
            "intermediate_size": 2816,
            "num_hidden_layers": 3,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 32,
            "sliding_window": 256,
            "use_sandwich_norm": false,
            "tie_word_embeddings": true,
            "norm_eps": 1e-5,
            "conv_L_cache": 7,
            "conv_bias": false,
            "layer_types": ["full_attention", "full_attention", "full_attention"],
            "rope_parameters": {"full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 1.0}},
            "eos_token_id": null,
        },
        "encoder": {
            "dim_in": 128,
            "dim_conv": 256,
            "dim_out": 768,
            "sliding_window": 32,
            "lfm": {
                "model_type": "lfm2",
                "vocab_size": 2,
                "hidden_size": 768,
                "intermediate_size": 2560,
                "num_hidden_layers": 17,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "norm_eps": 1e-5,
                "conv_bias": false,
                "conv_L_cache": 3,
                "block_multiple_of": 256,
                "block_ffn_dim_multiplier": 1.0,
                "block_auto_adjust_ff_dim": true,
                "rope_parameters": {"rope_theta": 1000000.0},
                "layer_types": ["conv", "conv", "full_attention"],
            },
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
                "length_alignment_multiple": 160,
            },
        },
    })
}

#[test]
fn parses_the_training_export_layout() {
    let config = Lfm3AudioConfig::parse(&checkpoint().to_string()).expect("valid config");
    assert_eq!(config.codebooks, 12);
    assert_eq!(config.codebook_size, 2017);
    assert_eq!(config.audio_eos_code, 2016);
    assert_eq!(config.maskgit_schedule, vec![4, 4, 4]);
    assert_eq!(config.audio_token_id, 125_031);
    assert_eq!(config.audio_out_token_id, 125_032);
    assert_eq!(config.audio_start_token_id, 125_012);
    assert_eq!(config.text_end_token_id, 125_014);
    assert_eq!(config.mixed_start_token_id, 125_015);
    assert_eq!(config.eos_token_ids, vec![124_900, 125_014]);
    assert_eq!(config.encoder.sliding_window, 32);
}

#[test]
fn rejects_a_preprocessor_block_that_differs_by_name() {
    let mut value = checkpoint();
    value["preprocessor"]["n_mels"] = json!(96);
    let error = Lfm3AudioConfig::parse(&value.to_string()).expect_err("mismatched n_mels");
    assert!(error.contains("preprocessor.n_mels"), "{error}");
}

#[test]
fn token_id_defaults_apply_when_the_export_omits_them() {
    let mut value = checkpoint();
    for key in [
        "audio_token_id",
        "audio_out_token_id",
        "audio_start_token_id",
        "text_end_token_id",
        "mixed_start_token_id",
    ] {
        value[key] = Value::Null;
    }
    let config = Lfm3AudioConfig::parse(&value.to_string()).expect("defaults fill the ids");
    assert_eq!(config.audio_token_id, 125_031);
    assert_eq!(config.mixed_start_token_id, 125_015);
}

#[test]
fn num_frames_and_encoder_tokens_follow_the_padding_rule() {
    assert_eq!(Lfm3AudioConfig::num_frames(16_000), 99);
    assert_eq!(Lfm3AudioConfig::num_encoder_tokens(99), 13);
}
