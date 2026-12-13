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

//! Parity with the upstream MLX classes on a tiny random decoder, and the
//! contract of the piece iterator on the real decode path.
//!
//! `tests/fixtures/ace_music_decoder/generate_fixtures.py` writes the weights
//! and the FP32 references.

use std::path::{Path, PathBuf};

use mlxcel_core::dtype::{FLOAT16, FLOAT32};
use mlxcel_core::weights::{WeightMap, load_safetensors};
use mlxcel_core::{MlxArray, UniquePtr};

use super::config::{PRE_SPLIT, STREAM_BLOCKS};
use super::network::{Bottleneck, UpsampleBlock};
use super::*;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ace_music_decoder")
}

fn fixture(name: &str) -> WeightMap {
    load_safetensors(fixture_dir().join(name)).expect("decoder fixture")
}

fn decoder(dtype: i32) -> AceMusicDecoder {
    let config = DecoderConfig::load(&fixture_dir()).unwrap();
    AceMusicDecoder::from_weights(config, fixture("weights.safetensors"), dtype).unwrap()
}

/// The generator's `pattern`.
fn pattern(shape: &[i32]) -> UniquePtr<MlxArray> {
    let count: i64 = shape.iter().map(|&d| i64::from(d)).product();
    let data: Vec<f32> = (0..count)
        .map(|i| (i * 7919 % 4001) as f32 / 2000.0 - 1.0)
        .collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

fn values(a: &MlxArray) -> Vec<f32> {
    mlxcel_core::utils::array_to_vec_f32(a)
}

#[track_caller]
fn assert_close(got: &[f32], want: &[f32], tolerance: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(
            0.0f32,
            |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) },
        );
    assert!(worst <= tolerance, "{what}: max abs error {worst}");
}

/// Tolerance of the FP32 comparisons; the references have RMS 0.003 to 1.4.
const TOLERANCE: f32 = 1e-5;

#[test]
fn the_bottleneck_matches_upstream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut loader = Loader::new(fixture("weights.safetensors"), FLOAT32);
    let bottleneck = Bottleneck::load(&mut loader, 4, 64).unwrap();
    let got = bottleneck.forward(&pattern(&[3, 4]));
    let want = &fixture("expected.safetensors")["bottleneck"];
    assert_eq!(
        mlxcel_core::array_shape(&got),
        mlxcel_core::array_shape(want)
    );
    assert_close(&values(&got), &values(want), TOLERANCE, "bottleneck");
}

#[test]
fn every_block_type_matches_upstream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut loader = Loader::new(fixture("weights.safetensors"), FLOAT32);
    let expected = fixture("expected.safetensors");
    let stream = STREAM_BLOCKS;
    for (name, spec, strides, input, output) in [
        ("pre_split_block", PRE_SPLIT, (1, 1), [1, 3, 8, 8], 16),
        ("decoder_stream.0", stream[0], (2, 2), [2, 2, 8, 8], 8),
        ("decoder_stream.2", stream[2], (1, 2), [2, 2, 32, 4], 4),
        ("decoder_stream.4", stream[4], (1, 4), [2, 2, 128, 4], 2),
    ] {
        assert_eq!((spec.time_stride, spec.frequency_stride), strides);
        let (bins, channels) = (input[2] as usize, input[3] as usize);
        let block = UpsampleBlock::load(&mut loader, name, spec, bins, channels, output).unwrap();
        let got = block.forward(&pattern(&input));
        let want = &expected[name];
        assert_eq!(
            mlxcel_core::array_shape(&got),
            mlxcel_core::array_shape(want)
        );
        assert_close(&values(&got), &values(want), TOLERANCE, name);
    }
}

#[test]
fn the_output_convolution_matches_upstream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let got = decoder(FLOAT32).network.output(&pattern(&[2, 3, 9, 1]));
    let want = &fixture("expected.safetensors")["output_conv"];
    assert_eq!(
        mlxcel_core::array_shape(&got),
        mlxcel_core::array_shape(want)
    );
    assert_close(&values(&got), &values(want), TOLERANCE, "output_conv");
}

#[test]
fn the_synthesis_matches_upstream() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // One channel and one latent frame: 4 spectrum frames of 2,048 bins.
    let got = decoder(FLOAT32)
        .synthesize(&pattern(&[1, 4, 2048, 2]), 1)
        .unwrap();
    assert_eq!(mlxcel_core::array_shape(&got), [1, 1920]);
    let want = &fixture("expected.safetensors")["istft"];
    // The reference has RMS 0.003.
    assert_close(&values(&got), &values(want), 1e-7, "istft");
}

#[test]
fn the_full_path_matches_upstream_in_fp32_and_fp16() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let want = values(&fixture("expected.safetensors")["pcm"]);
    // Four frames in two overlapping chunks, interleaved stereo.
    let latent = pattern(&[4, 4]);
    let pcm = decoder(FLOAT32).decode(&latent, 0).unwrap();
    assert_close(&pcm, &want, TOLERANCE, "fp32 pcm");
    let pcm = AceMusicDecoder::load(&fixture_dir())
        .unwrap()
        .decode(&latent, 0)
        .unwrap();
    assert_close(&pcm, &want, 5e-3, "fp16 pcm");
}

/// The fixture network with the released chunk grid.
fn released_grid() -> AceMusicDecoder {
    let mut decoder = decoder(FLOAT16);
    decoder.config.chunk_frames = 128;
    decoder.config.chunk_overlap = 32;
    decoder
}

#[test]
fn output_length_is_exact_and_pieces_are_contiguous() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let decoder = released_grid();
    for (frames, pieces) in [(1, 1), (127, 1), (128, 1), (129, 2), (224, 2), (500, 5)] {
        let latent = pattern(&[frames, 4]);
        let mut position = 0;
        let mut count = 0;
        for piece in decoder.pieces(&latent, 0).unwrap() {
            let piece = piece.unwrap();
            assert_eq!(piece.start_sample, position, "{frames} frames");
            assert_eq!(piece.samples.len() % 2, 0);
            assert!(piece.samples.iter().all(|s| s.is_finite()));
            position += piece.samples.len() / 2;
            count += 1;
        }
        assert_eq!(position, frames as usize * 1920, "{frames} frames");
        assert_eq!(count, pieces, "{frames} frames");
    }
}

#[test]
fn each_piece_holds_the_samples_of_its_own_position() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let latent = pattern(&[34, 4]);
    // A sample sees about 9 latent frames to each side. With a margin of 10 the
    // chunked decode must reproduce the unchunked one at every sample, so a gap,
    // a repeat or a piece cut at the wrong place shows up.
    let mut chunked = decoder(FLOAT32);
    chunked.config.chunk_frames = 24;
    chunked.config.chunk_overlap = 20;
    let mut whole = decoder(FLOAT32);
    whole.config.chunk_frames = 34;
    assert_eq!(whole.pieces(&latent, 0).unwrap().count(), 1);
    assert_eq!(chunked.pieces(&latent, 0).unwrap().count(), 4);
    let want = whole.decode(&latent, 0).unwrap();
    let got = chunked.decode(&latent, 0).unwrap();
    assert_close(&got, &want, TOLERANCE, "chunked");
}

#[test]
fn a_start_sample_returns_the_same_samples_as_the_full_decode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let decoder = decoder(FLOAT16);
    // Chunks of 3 frames, overlap 2: cuts at 2, 3, ... frames.
    let latent = pattern(&[7, 4]);
    let full = decoder.decode(&latent, 0).unwrap();
    assert_eq!(full.len(), 7 * 1920 * 2);
    let cut = 2 * 1920;
    for start in [1, 1000, cut - 1, cut, cut + 1, 5 * 1920 + 17, 7 * 1920 - 1] {
        let tail = decoder.decode(&latent, start).unwrap();
        assert_eq!(tail, full[2 * start..], "start {start}");
        let first = decoder.pieces(&latent, start).unwrap().next();
        assert_eq!(first.unwrap().unwrap().start_sample, start);
    }
    assert_eq!(decoder.pieces(&latent, 7 * 1920).unwrap().count(), 0);
    assert!(decoder.decode(&latent, 7 * 1920).unwrap().is_empty());
    assert!(decoder.pieces(&latent, 7 * 1920 + 1).is_err());
}

#[test]
fn bad_latents_are_errors() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let decoder = decoder(FLOAT16);
    for shape in [&[2, 5][..], &[8][..], &[1, 2, 4][..]] {
        let error = decoder.decode(&pattern(shape), 0).unwrap_err();
        assert!(error.contains("[frames, 4]"), "{error}");
    }
    let empty = mlxcel_core::zeros(&[0, 4], FLOAT32);
    assert!(decoder.decode(&empty, 0).is_err());
}

#[test]
fn bad_weights_name_the_tensor() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let load = |edit: &dyn Fn(&mut WeightMap)| {
        let mut weights = fixture("weights.safetensors");
        edit(&mut weights);
        let config = DecoderConfig::load(&fixture_dir()).unwrap();
        AceMusicDecoder::from_weights(config, weights, FLOAT16)
            .map(|_| ())
            .unwrap_err()
    };
    let name = "decoder_stream.3.conv1.weight";
    let error = load(&|w| {
        w.remove(name);
    });
    assert!(error.contains(name) && error.contains("missing"), "{error}");
    let error = load(&|w| {
        w.insert(name.into(), mlxcel_core::zeros(&[4, 3, 3, 5], FLOAT32));
    });
    assert!(
        error.contains(name) && error.contains("[4, 3, 3, 5]"),
        "{error}"
    );
    let error = load(&|w| {
        let ints = mlxcel_core::zeros(&[2], mlxcel_core::dtype::INT32);
        w.insert("output_conv.bias".into(), ints);
    });
    assert!(error.contains("output_conv.bias"), "{error}");
    let error = load(&|w| {
        w.insert("extra.weight".into(), mlxcel_core::zeros(&[1], FLOAT32));
    });
    assert!(
        error.contains("unexpected decoder weight extra.weight"),
        "{error}"
    );
}

#[test]
fn the_released_config_is_valid_and_bad_values_are_errors() {
    let config = DecoderConfig {
        width: 128,
        latent_channels: 128,
        fft_size: 4096,
        hop_size: 480,
        samples_per_latent: 1920,
        chunk_frames: 128,
        chunk_overlap: 32,
    };
    config.validate().unwrap();
    // The largest hop whose spectrum frames cover the output.
    let mut widest = config.clone();
    (widest.hop_size, widest.samples_per_latent) = (2048, 4 * 2048);
    widest.validate().unwrap();
    let edits: [(&str, fn(&mut DecoderConfig)); 10] = [
        ("width", |c| c.width = 0),
        ("width", |c| c.width = usize::MAX),
        ("latent_channels", |c| c.latent_channels = 0),
        ("fft_size", |c| c.fft_size = 2048),
        ("hop_size", |c| c.hop_size = 0),
        ("samples_per_latent", |c| c.samples_per_latent = 1440),
        ("chunk_frames", |c| c.chunk_frames = 0),
        ("chunk_frames", |c| c.chunk_frames = 1 << 20),
        ("chunk_overlap", |c| c.chunk_overlap = 128),
        ("hop_size", |c| {
            c.hop_size = 2049;
            c.samples_per_latent = 4 * 2049;
        }),
    ];
    for (field, edit) in edits {
        let mut bad = config.clone();
        edit(&mut bad);
        let error = bad.validate().unwrap_err();
        assert!(error.contains(field), "{field}: {error}");
    }
}
