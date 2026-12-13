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
use mlxcel_core::layers::Linear;

#[test]
fn fsq_digits_match_the_reference_place_values() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let levels = [8, 7, 6, 6];
    assert_eq!(fsq_digits(0, levels), [0, 0, 0, 0]);
    assert_eq!(fsq_digits(1, levels), [1, 0, 0, 0]);
    assert_eq!(fsq_digits(2015, levels), [7, 6, 5, 5]);
    assert_eq!(fsq_digits(2016, levels), [0, 0, 0, 0]);
}

#[test]
fn quantize_centers_code_zero_latents() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // `project_out` is identity on its first 48 rows, so the first 48 outputs
    // are the raw latents: code 0 -> every digit 0 -> (0 - half) / half = -1.
    let mut weight = vec![0.0f32; 256 * 48];
    for i in 0..48 {
        weight[i * 48 + i] = 1.0;
    }
    let project_out = Linear::new(mlxcel_core::from_slice_f32(&weight, &[256, 48]), None);
    let config = CodecConfig::default();
    let codes = mlxcel_core::from_slice_i32(&[0i32; 12], &[1, 12, 1]);
    let latents = quantize(&project_out, &codes, &config);
    let latents = mlxcel_core::astype(&latents, mlxcel_core::dtype::FLOAT32);
    let shape = mlxcel_core::array_shape(&latents);
    assert_eq!(shape, vec![1, 1, 256]);
    let bytes = mlxcel_core::try_array_to_raw_bytes(&latents).expect("raw bytes");
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for value in &values[..48] {
        assert!((value + 1.0).abs() < 1e-5, "latent {value}");
    }
}

#[test]
fn codes_outside_the_codebook_are_rejected() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let size = CodecConfig::default().codebook_size() as i32;
    let valid = mlxcel_core::from_slice_i32(&[0, 2015], &[2, 1]);
    assert!(validate_code_range(&valid, size).is_ok());
    let eos = mlxcel_core::from_slice_i32(&[2016], &[1, 1]);
    let error = validate_code_range(&eos, size).expect_err("2016 is EOS, not a code");
    assert!(error.contains("[0, 2016)"), "{error}");
    let negative = mlxcel_core::from_slice_i32(&[-1], &[1, 1]);
    assert!(validate_code_range(&negative, size).is_err());
}

#[test]
fn istft_of_one_speech_frame_is_1920_samples() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // One speech frame stacks six STFT frames; after the same-style trim the
    // iSTFT emits hop * frames = 320 * 6 = 1920 samples.
    let bins = 1280 / 2 + 1;
    let frames = 6;
    let real = mlxcel_core::zeros(&[1, frames, bins], mlxcel_core::dtype::FLOAT32);
    let imag = mlxcel_core::zeros(&[1, frames, bins], mlxcel_core::dtype::FLOAT32);
    let window = vec![1.0f32; 1280];
    let synthesis = IstftConfig {
        n_fft: 1280,
        hop: 320,
        window: &window,
        clamp_to_window: false,
    };
    let full = synthesis.overlap_add_len(6).expect("length");
    let audio = istft(&real, &imag, &synthesis, 480..full - 480).expect("istft");
    assert_eq!(mlxcel_core::array_shape(&audio), vec![1, 1920]);
}
