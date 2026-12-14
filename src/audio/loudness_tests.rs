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

use std::f64::consts::PI;

use super::*;

/// One second of 997 Hz on the left and 440 Hz on the right.
fn tones() -> Vec<f32> {
    let sine = |hz: f64, amplitude: f64, index: usize| {
        (amplitude * (2.0 * PI * hz * index as f64 / 48_000.0).sin()) as f32
    };
    (0..48_000)
        .flat_map(|index| [sine(997.0, 0.5, index), sine(440.0, 0.25, index)])
        .collect()
}

fn measure(samples: &[f32], channels: usize, frames: usize) -> Option<f64> {
    let mut meter = LoudnessMeter::new(SAMPLE_RATE, channels).expect("supported");
    for piece in samples.chunks(frames * channels) {
        meter.push(piece).expect("finite");
    }
    meter.integrated()
}

/// The tone, silence, the tone at -36 dB, and the start of the tone.
fn with_quiet_parts() -> Vec<f32> {
    let tones = tones();
    let mut samples = tones.clone();
    samples.resize(2 * tones.len(), 0.0);
    samples.extend(tones.iter().map(|sample| sample / 64.0));
    samples.extend(&tones[..14_000]);
    samples
}

// The expected values come from `track_gain` of ACE-Music's
// `acemusic/audio_output.py` at d51f48d9 (numpy 2.5.5, scipy 1.18.1), run on
// the same signals and written as `-16 - 20 * log10(gain)`.
#[test]
fn the_loudness_matches_the_reference() {
    let tones = tones();
    let left: Vec<f32> = tones.iter().step_by(2).copied().collect();
    for (name, samples, channels, expected) in [
        ("stereo", &tones[..], 2, -8.190_009_127_764_691),
        (
            "quiet parts",
            &with_quiet_parts(),
            2,
            -9.183_856_337_571_777,
        ),
        ("400 ms", &tones[..38_400], 2, -8.189_550_000_950_51),
        ("a frame less", &tones[..38_398], 2, -8.189_834_349_526_619),
        ("100 ms", &tones[..9_600], 2, -14.211_580_682_589_018),
        ("104 ms", &tones[..10_000], 2, -14.029_423_003_445_899),
        ("mono", &left, 1, -9.030_803_467_151_623),
    ] {
        let loudness = measure(samples, channels, 48_000).expect("audible");
        assert!((loudness - expected).abs() < 1e-9, "{name}: {loudness}");
    }
}

#[test]
fn the_size_of_the_pieces_does_not_matter() {
    let samples = with_quiet_parts();
    let whole = measure(&samples, 2, samples.len());
    assert!(whole.is_some());
    for frames in [1, 7, 4_799, 4_800, 4_801, 100_000] {
        assert_eq!(measure(&samples, 2, frames), whole, "{frames}");
    }
}

#[test]
fn the_gain_moves_the_signal_to_the_target() {
    let mut samples = tones();
    let level = LoudnessGain::new(measure(&samples, 2, 4_800), -16.0);
    assert!((f64::from(level.gain) - 0.406_911_961_421_661_86).abs() < 1e-7);
    for sample in &mut samples {
        *sample *= level.gain;
    }
    let loudness = measure(&samples, 2, 4_800).expect("audible");
    assert!((loudness + 16.0).abs() < 1e-5, "{loudness}");
}

#[test]
fn inaudible_audio_has_no_loudness_and_gain_1() {
    let faint: Vec<f32> = tones().iter().map(|sample| sample * 1e-4).collect();
    for samples in [vec![], vec![0.0; 2], vec![0.0; 200_000], faint] {
        let level = LoudnessGain::new(measure(&samples, 2, 4_800), -16.0);
        assert_eq!((level.loudness, level.gain), (None, 1.0));
    }
}

#[test]
fn a_sample_that_is_not_finite_is_named_by_its_place_in_the_signal() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut meter = LoudnessMeter::new(SAMPLE_RATE, 2).expect("supported");
        meter.push(&[0.5; 6]).expect("finite");
        let error = meter.push(&[0.5, 0.5, 0.5, bad]).expect_err("not finite");
        assert_eq!(error, LoudnessError::NotFinite(9));
        assert_eq!(error.to_string(), "the audio is not finite at sample 9");
    }
}

#[test]
fn other_rates_and_channel_counts_are_refused() {
    for rate in [0, 24_000, 44_100, 96_000] {
        let error = LoudnessMeter::new(rate, 2).expect_err("the rate");
        assert_eq!(error, LoudnessError::SampleRate(rate));
    }
    for channels in [0, 3, 6] {
        let error = LoudnessMeter::new(SAMPLE_RATE, channels).expect_err("the channels");
        assert_eq!(error, LoudnessError::Channels(channels));
    }
}
