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

//! d1-omni audio clip handling and weight mapping.

use mlxcel_core::weights::WeightMap;
use serde_json::json;

use super::super::mod_tests::{published_config, speech};
use super::{MAX_SECONDS, MIN_SAMPLES, SAMPLE_RATE, encoder_config, sanitize_audio, waveform};

#[test]
fn clips_are_cut_to_thirty_seconds_and_padded_to_half_a_second() {
    assert_eq!(waveform(&[]).len(), MIN_SAMPLES);
    let short = waveform(&[0.5; 10]);
    assert_eq!(short.len(), MIN_SAMPLES);
    assert_eq!(short[9], 0.5);
    assert_eq!(short[10], 0.0);
    let long = vec![0.1f32; (MAX_SECONDS + 3) * SAMPLE_RATE];
    assert_eq!(waveform(&long).len(), MAX_SECONDS * SAMPLE_RATE);
    assert_eq!(speech().len(), 166_960);
}

#[test]
fn encoder_config_maps_the_nemo_fields() {
    let config = encoder_config(&published_config()["audio_config"]);
    assert_eq!(config.hidden_size, 512);
    assert_eq!(config.num_attention_heads, 8);
    assert_eq!(config.num_hidden_layers, 17);
    assert_eq!(config.intermediate_size, 2048);
    assert!(config.attention_bias && config.convolution_bias);
    assert_eq!(config.conv_kernel_size, 9);
    assert_eq!(config.num_mel_bins, 128);
    assert!(!config.scale_input);
    assert_eq!(config.subsampling_factor, 8);
    assert!(config.subsampling_conv_bias);
    let _ = json!(null);
}

/// mlx-audio's STFT frames a padded clip `1 + len / hop` times; the shared
/// Nemotron default frames it `(len + n_fft) / hop` times.
#[test]
fn the_front_end_frames_like_mlx_audio() {
    use crate::audio::nemotron_h_nano_omni::NemotronOmniFeatureExtractor;
    let config = encoder_config(&published_config()["audio_config"]);
    let clip = waveform(&speech());
    let (_, ours) = NemotronOmniFeatureExtractor::new(&config)
        .with_mlx_audio_stft()
        .extract_clip(&clip);
    assert_eq!(ours, 1 + clip.len() / 160);
    let (_, shared) = NemotronOmniFeatureExtractor::new(&config).extract_clip(&clip);
    assert_eq!(shared, (clip.len() + 512) / 160);
}

fn shape(weights: &WeightMap, key: &str) -> Vec<i32> {
    mlxcel_core::array_shape(weights.get(key).unwrap_or_else(|| panic!("{key} missing")))
}

#[test]
fn sanitize_renames_nemo_keys_and_moves_convs_to_mlx_layout() {
    let zeros = |shape: &[i32]| mlxcel_core::zeros(shape, mlxcel_core::dtype::FLOAT32);
    let mut raw = WeightMap::new();
    raw.insert(
        "audio.encoder.pre_encode.conv.0.weight".into(),
        zeros(&[256, 1, 3, 3]),
    );
    raw.insert(
        "audio.encoder.pre_encode.conv.3.weight".into(),
        zeros(&[256, 256, 1, 1]),
    );
    raw.insert(
        "audio.encoder.pre_encode.out.weight".into(),
        zeros(&[512, 4096]),
    );
    raw.insert(
        "audio.encoder.layers.0.conv.depthwise_conv.weight".into(),
        zeros(&[512, 1, 9]),
    );
    raw.insert(
        "audio.encoder.layers.0.conv.pointwise_conv1.weight".into(),
        zeros(&[1024, 512, 1]),
    );
    raw.insert(
        "audio.encoder.layers.0.conv.batch_norm.running_mean".into(),
        zeros(&[512]),
    );
    raw.insert(
        "audio.encoder.layers.0.conv.batch_norm.num_batches_tracked".into(),
        zeros(&[]),
    );
    raw.insert(
        "audio.encoder.layers.0.self_attn.linear_pos.weight".into(),
        zeros(&[512, 512]),
    );
    raw.insert(
        "audio.encoder.layers.0.self_attn.pos_bias_u".into(),
        zeros(&[8, 64]),
    );
    raw.insert(
        "encoder.layers.0.conv.conv.weight".into(),
        zeros(&[1024, 1, 3]),
    );
    let once = sanitize_audio(raw);
    assert_eq!(
        shape(&once, "audio.encoder.subsampling.layers.0.weight"),
        [256, 3, 3, 1]
    );
    assert_eq!(
        shape(&once, "audio.encoder.subsampling.layers.3.weight"),
        [256, 1, 1, 256]
    );
    assert_eq!(
        shape(&once, "audio.encoder.subsampling.linear.weight"),
        [512, 4096]
    );
    assert_eq!(
        shape(&once, "audio.encoder.layers.0.conv.depthwise_conv.weight"),
        [512, 9, 1]
    );
    assert_eq!(
        shape(&once, "audio.encoder.layers.0.conv.pointwise_conv1.weight"),
        [1024, 1, 512]
    );
    assert!(once.contains_key("audio.encoder.layers.0.conv.norm.running_mean"));
    assert!(once.contains_key("audio.encoder.layers.0.self_attn.relative_k_proj.weight"));
    assert!(once.contains_key("audio.encoder.layers.0.self_attn.bias_u"));
    assert!(!once.keys().any(|key| key.ends_with("num_batches_tracked")));
    // Non-audio keys pass through untouched (the trunk conv is LFM2's to turn).
    assert_eq!(
        shape(&once, "encoder.layers.0.conv.conv.weight"),
        [1024, 1, 3]
    );
    // Idempotent: an MLX conversion passes through unchanged.
    let twice = sanitize_audio(once);
    assert_eq!(
        shape(&twice, "audio.encoder.subsampling.layers.0.weight"),
        [256, 3, 3, 1]
    );
    assert_eq!(
        shape(&twice, "audio.encoder.subsampling.layers.3.weight"),
        [256, 1, 1, 256]
    );
    assert_eq!(
        shape(&twice, "audio.encoder.layers.0.conv.depthwise_conv.weight"),
        [512, 9, 1]
    );
    assert_eq!(
        shape(&twice, "audio.encoder.layers.0.conv.pointwise_conv1.weight"),
        [1024, 1, 512]
    );
}
