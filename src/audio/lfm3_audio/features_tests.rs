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

//! Hand-computed log-mel checks. The reference mlx-vlm fixture cannot be
//! generated on this host (no Python MLX, no numpy), so the expected values
//! below come from an independent pure-Python implementation of the same
//! published formula (naive DFT, explicit Slaney filters), and the first frame
//! is additionally cross-checked against a naive DFT built in-test.

use super::*;
use crate::audio::whisper_mel::whisper_mel_filters;
use std::f64::consts::PI;

fn tone(freq: f64, samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| (2.0 * PI * freq * i as f64 / 16_000.0).sin() as f32)
        .collect()
}

#[test]
fn frame_count_matches_the_reference_padding_rule() {
    assert_eq!(num_frames(16_000), 99);
    assert_eq!(num_frames(400), 1);
    // Shorter than one window still yields exactly one zero-padded frame.
    assert_eq!(num_frames(1), 1);
    assert_eq!(num_frames(0), 1);
    assert_eq!(num_frames(560), 2);
    assert_eq!(num_encoder_tokens(99), 13);
    assert_eq!(num_encoder_tokens(8), 1);
    assert_eq!(num_encoder_tokens(9), 2);
}

#[test]
fn one_second_tone_first_bins_are_at_the_floor() {
    let features = log_mel(&tone(440.0, 16_000));
    // A 440 Hz tone does not reach the five lowest mel filters, so every one
    // of them clamps to (log10(0 -> -12) + 4) / 4 = -2. The reference fixture
    // for a 1 s 440 Hz tone therefore starts with an all-floor 5x5 block.
    for mel in 0..5 {
        for frame in 0..5 {
            let value = features[mel * num_frames(16_000) + frame];
            assert!(
                (value + 2.0).abs() < 1e-6,
                "mel {mel} frame {frame} = {value}, expected -2.0"
            );
        }
    }
}

#[test]
fn one_second_tone_peak_is_the_440hz_mel_bin() {
    let features = log_mel(&tone(440.0, 16_000));
    let frames = num_frames(16_000);
    let frame = 10;
    let (peak_mel, peak_value) = (0..NUM_MEL_BINS)
        .map(|mel| (mel, features[mel * frames + frame]))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("128 mel bins");
    assert_eq!(
        peak_mel, 18,
        "440 Hz lands in mel bin 18 on the Slaney scale"
    );
    assert!(
        (peak_value - 1.635_869).abs() < 1e-3,
        "peak value {peak_value} differs from the pure-Python reference 1.635869"
    );
}

#[test]
fn first_frame_matches_a_naive_dft_reference() {
    let clip = tone(440.0, 16_000);
    let features = log_mel(&clip);
    let frames = num_frames(16_000);

    // Independent DFT for frame 0 only, reusing the shared filter bank.
    let window = crate::audio::whisper_mel::periodic_hann(N_FFT);
    let filters = whisper_mel_filters(NUM_MEL_BINS);
    let mut power = vec![0.0f64; N_FFT / 2 + 1];
    for (k, slot) in power.iter_mut().enumerate() {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for n in 0..N_FFT {
            let sample = f64::from(clip[n]) * f64::from(window[n]);
            let angle = -2.0 * PI * k as f64 * n as f64 / N_FFT as f64;
            re += sample * angle.cos();
            im += sample * angle.sin();
        }
        *slot = re * re + im * im;
    }
    for mel in 0..NUM_MEL_BINS {
        let acc: f64 = power
            .iter()
            .enumerate()
            .map(|(freq, p)| p * f64::from(filters[freq * NUM_MEL_BINS + mel]))
            .sum();
        let logged = if acc > 0.0 {
            acc.log10().max(f64::from(LOG_FLOOR))
        } else {
            f64::from(LOG_FLOOR)
        };
        let expected = ((logged + 4.0) / 4.0) as f32;
        let actual = features[mel * frames];
        assert!(
            (actual - expected).abs() < 1e-4,
            "mel {mel} frame 0: {actual} vs naive {expected}"
        );
    }
}

#[test]
fn extract_features_zero_pads_shorter_clips_on_the_right() {
    let short = tone(440.0, 560); // 2 frames
    let long = tone(440.0, 16_000); // 99 frames
    let (features, lengths, max_frames) = extract_features(&[short.clone(), long.clone()]);
    assert_eq!(lengths, vec![2, 99]);
    assert_eq!(max_frames, 99);
    assert_eq!(features.len(), 2 * NUM_MEL_BINS * max_frames);

    // The short clip's real frames match its standalone features; its padded
    // tail is zero.
    let independent = log_mel(&short);
    for mel in 0..NUM_MEL_BINS {
        for frame in 0..2 {
            let packed = features[mel * max_frames + frame];
            assert_eq!(packed, independent[mel * 2 + frame]);
        }
        for frame in 2..max_frames {
            assert_eq!(features[mel * max_frames + frame], 0.0);
        }
    }
}
