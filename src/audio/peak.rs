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

//! Peak protection for decoded audio.
//!
//! One gain for the whole signal adds no distortion, unlike clamping.

/// The largest amplitude 16-bit PCM holds on both sides of zero.
const CEILING: f32 = 32_767.0 / 32_768.0;

/// The level of a signal and what was done to it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeakGain {
    /// Largest absolute sample before the gain.
    pub peak: f32,
    /// What every sample was multiplied by; 1 when nothing was changed.
    pub gain: f32,
}

/// A NaN or an infinity in decoded audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the audio is not finite at sample {0}")]
pub struct NonFiniteSample(pub usize);

/// Scale `samples` down by one gain if any exceeds full scale. Quieter audio
/// is left exactly as it is.
///
/// # Errors
///
/// On a sample that is not finite; `samples` are unchanged then.
///
/// Used by: `musicgen::run::run_request` (every music family).
pub fn limit_peak(samples: &mut [f32]) -> Result<PeakGain, NonFiniteSample> {
    let mut peak = 0.0f32;
    for (index, sample) in samples.iter().enumerate() {
        if !sample.is_finite() {
            return Err(NonFiniteSample(index));
        }
        peak = peak.max(sample.abs());
    }
    if peak <= CEILING {
        return Ok(PeakGain { peak, gain: 1.0 });
    }
    let gain = CEILING / peak;
    for sample in samples {
        *sample *= gain;
    }
    Ok(PeakGain { peak, gain })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_audio_is_untouched() {
        for original in [vec![], vec![0.0, -0.25, CEILING, -CEILING]] {
            let mut samples = original.clone();
            let level = limit_peak(&mut samples).expect("finite");
            assert_eq!(samples, original);
            assert_eq!(level.gain, 1.0);
        }
    }

    #[test]
    fn loud_audio_gets_one_gain_and_does_not_clip() {
        let original = [0.5, -2.5, 1.0, f32::MIN_POSITIVE];
        let mut samples = original;
        let level = limit_peak(&mut samples).expect("finite");
        assert_eq!(level.peak, 2.5);
        for (scaled, sample) in samples.iter().zip(original) {
            assert_eq!(*scaled, sample * level.gain);
        }
        let wav = crate::audio::encode_wav_pcm16(&samples, 48_000, 2);
        assert_eq!(wav[46..48], (-32_767i16).to_le_bytes());
    }

    #[test]
    fn a_sample_that_is_not_finite_is_an_error() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut samples = [2.0, bad];
            assert_eq!(limit_peak(&mut samples), Err(NonFiniteSample(1)));
            assert_eq!(samples[0], 2.0);
        }
    }
}
