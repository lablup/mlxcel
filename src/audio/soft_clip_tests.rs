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

const CLIP: SoftClip = SoftClip {
    knee_db: -2.0,
    threshold_db: -0.01,
};

/// 440 Hz on the left and 5 kHz on the right, above full scale after the gain.
fn tones(frames: usize) -> Vec<f32> {
    let sine = |hz: f64, amplitude: f64, index: usize| {
        (amplitude * (2.0 * PI * hz * index as f64 / 48_000.0).sin()) as f32
    };
    (0..frames)
        .flat_map(|index| [sine(440.0, 1.3, index), sine(5_000.0, 0.9, index)])
        .collect()
}

fn clipped(mut samples: Vec<f32>, channels: usize, gain: f32, block: usize) -> Vec<f32> {
    CLIP.apply(&mut samples, channels, gain, block, || Ok::<(), ()>(()))
        .expect("no error");
    samples
}

fn assert_close(actual: &[f32], expected: &[f32], name: &str) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 2e-6, "{name}: {actual}");
    }
}

// The expected values come from `processed_range` of ACE-Music's
// `acemusic/audio_output.py` at d51f48d9 (numpy 2.5.5, scipy 1.18.1), run on
// the same signals with the same gain.
#[test]
fn the_samples_match_the_reference() {
    let samples = clipped(tones(1000), 2, 1.5, 1000);
    for (frame, expected) in [
        (0, [0.006_741_822, 0.063_384_21]),
        (1, [0.108_764_745, 0.751_037_66]),
        (2, [0.226_895_14, 1.0]),
        (30, [0.998_029_3, 0.877_838_25]),
        (500, [-0.914_193_33, 0.683_911_7]),
        (501, [-0.945_939_7, 0.982_674_8]),
        (997, [0.993_076_8, -0.984_156_9]),
        (998, [0.988_108, -0.314_261_47]),
        (999, [0.992_665_95, 0.470_034]),
    ] {
        let actual = &samples[frame * 2..][..2];
        assert_close(actual, &expected, &format!("frame {frame}"));
    }
    // Shorter than the filter, with one channel.
    let short = clipped(vec![4.0; 3], 1, 1.0, 3);
    assert_close(&short, &[0.638_128_76, 1.0, 1.0], "three samples");
}

#[test]
fn the_size_of_the_blocks_does_not_matter() {
    for frames in [1, 2, 40, 67, 68, 69, 1000] {
        let whole = clipped(tones(frames), 2, 1.5, frames);
        for block in [0, 1, 3, 33, 34, 67, 68, 69, 500, 999, 5000] {
            let pieces = clipped(tones(frames), 2, 1.5, block);
            let same = pieces
                .iter()
                .zip(&whole)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "{frames} frames in blocks of {block}");
        }
    }
}

#[test]
fn channels_do_not_mix() {
    let stereo = clipped(tones(300), 2, 1.5, 128);
    for channel in 0..2 {
        let pick = |samples: &[f32]| -> Vec<f32> {
            samples.iter().skip(channel).step_by(2).copied().collect()
        };
        assert_eq!(clipped(pick(&tones(300)), 1, 1.5, 128), pick(&stereo));
    }
}

#[test]
fn quiet_audio_keeps_its_shape_and_loud_audio_stays_in_range() {
    let original = tones(1000);
    let quiet = clipped(original.clone(), 2, 0.25, 256);
    // Away from the ends, where the filter sees silence.
    for index in 200..1800 {
        let expected = original[index] * 0.25;
        assert!((quiet[index] - expected).abs() < 2e-3, "{index}");
    }
    let loud = clipped(original, 2, 1000.0, 256);
    assert!(loud.iter().all(|sample| sample.abs() <= 1.0));
}

#[test]
fn the_largest_samples_do_not_overflow() {
    let samples: Vec<f32> = (0..400)
        .map(|index| f32::MAX.copysign((index as f32 * 0.5).sin()))
        .collect();
    for gain in [1.0, 500.0] {
        let result = clipped(samples.clone(), 2, gain, 128);
        assert!(result.iter().all(|sample| sample.abs() <= 1.0), "{gain}");
    }
}

#[test]
fn nothing_to_clip_is_fine() {
    assert!(clipped(vec![], 2, 2.0, 8).is_empty());
    assert_eq!(clipped(vec![0.0; 10], 2, 2.0, 8), [0.0; 10]);
}

#[test]
fn an_error_ends_the_work_between_blocks() {
    let original = tones(300);
    let mut samples = original.clone();
    let mut calls = 0;
    let result = CLIP.apply(&mut samples, 2, 1.5, 100, || {
        calls += 1;
        (calls < 3).then_some(()).ok_or("stop")
    });
    assert_eq!((result, calls), (Err("stop"), 3));
    assert_eq!(
        samples[..400],
        clipped(original.clone(), 2, 1.5, 100)[..400]
    );
    assert_eq!(samples[400..], original[400..]);
}
