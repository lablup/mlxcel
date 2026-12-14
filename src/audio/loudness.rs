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

//! BS.1770 integrated loudness, and the gain that brings audio to a target.
//!
//! The filter coefficients are the ones the standard gives for 48 kHz.
//!
//! Derived from `track_gain` in ACE-Music's `acemusic/audio_output.py`
//! (Apache License 2.0).
//!
//! Used by: `musicgen::run::run_request` (every music family).

/// The one sample rate the filter coefficients are for.
pub const SAMPLE_RATE: u32 = 48_000;
/// Audio at or below this has no integrated loudness.
pub const ABSOLUTE_GATE_LUFS: f64 = -70.0;

/// 100 ms.
const HOP_FRAMES: usize = SAMPLE_RATE as usize / 10;
/// Hops in a 400 ms gating block.
const BLOCK_HOPS: usize = 4;
/// Loudness of a signal whose K-weighted power is 1.
const OFFSET: f64 = -0.691;
/// 10 LU under the mean, as a power ratio.
const RELATIVE_GATE: f64 = 0.1;
/// More would need the weights of the surround positions.
const MAX_CHANNELS: usize = 2;

/// One second-order section: `b0, b1, b2, a1, a2`, with `a0` 1.
type Section = [f64; 5];

/// The high shelf and the high pass of the K-weighting.
const K_WEIGHTING: [Section; 2] = [
    [
        1.535_124_859_586_97,
        -2.691_696_189_406_38,
        1.198_392_810_852_85,
        -1.690_659_293_182_41,
        0.732_480_774_215_85,
    ],
    [1.0, -2.0, 1.0, -1.990_047_454_833_98, 0.990_072_250_366_21],
];

/// Why audio cannot be measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LoudnessError {
    #[error("loudness is measured at {SAMPLE_RATE} Hz, not at {0} Hz")]
    SampleRate(u32),
    #[error("loudness is measured for 1 or 2 channels, not for {0}")]
    Channels(usize),
    /// A NaN or an infinity, with its index among all interleaved samples.
    #[error("the audio is not finite at sample {0}")]
    NotFinite(usize),
}

/// Measures integrated loudness from consecutive pieces of a signal.
///
/// The pieces may have any size. Memory grows by one number for each 100 ms.
#[derive(Debug, Clone)]
pub struct LoudnessMeter {
    channels: usize,
    /// Two delays for each section, for each channel.
    state: [[[f64; 2]; K_WEIGHTING.len()]; MAX_CHANNELS],
    /// Mean power of each whole hop, summed over the channels.
    hops: Vec<f64>,
    /// Power and frames of the hop that is not whole yet.
    partial: f64,
    partial_frames: usize,
    samples: usize,
}

impl LoudnessMeter {
    /// # Errors
    ///
    /// On any sample rate but [`SAMPLE_RATE`], and unless there are 1 or 2
    /// channels.
    pub fn new(sample_rate: u32, channels: usize) -> Result<Self, LoudnessError> {
        if sample_rate != SAMPLE_RATE {
            return Err(LoudnessError::SampleRate(sample_rate));
        }
        if !(1..=MAX_CHANNELS).contains(&channels) {
            return Err(LoudnessError::Channels(channels));
        }
        Ok(Self {
            channels,
            state: Default::default(),
            hops: Vec::new(),
            partial: 0.0,
            partial_frames: 0,
            samples: 0,
        })
    }

    /// Add the next piece: interleaved samples, whole frames.
    ///
    /// # Errors
    ///
    /// On a sample that is not finite. The measurement cannot go on then.
    pub fn push(&mut self, samples: &[f32]) -> Result<(), LoudnessError> {
        if let Some(index) = samples.iter().position(|sample| !sample.is_finite()) {
            return Err(LoudnessError::NotFinite(self.samples + index));
        }
        self.samples += samples.len();
        for frame in samples.chunks(self.channels) {
            let mut power = 0.0;
            for (sample, state) in frame.iter().zip(&mut self.state) {
                let mut value = f64::from(*sample);
                for ([b0, b1, b2, a1, a2], delay) in K_WEIGHTING.iter().zip(state) {
                    let out = b0 * value + delay[0];
                    delay[0] = b1 * value - a1 * out + delay[1];
                    delay[1] = b2 * value - a2 * out;
                    value = out;
                }
                power += value * value;
            }
            self.partial += power;
            self.partial_frames += 1;
            if self.partial_frames == HOP_FRAMES {
                self.hops.push(self.partial / HOP_FRAMES as f64);
                self.partial = 0.0;
                self.partial_frames = 0;
            }
        }
        Ok(())
    }

    /// Integrated loudness in LUFS of everything pushed so far, or `None` when
    /// no 400 ms block is above [`ABSOLUTE_GATE_LUFS`].
    ///
    /// Audio shorter than one block is measured as if silence followed it. An
    /// incomplete last hop of longer audio does not count.
    #[must_use]
    pub fn integrated(&self) -> Option<f64> {
        let mut padded = [0.0; BLOCK_HOPS];
        let hops = if self.hops.len() < BLOCK_HOPS {
            padded[..self.hops.len()].copy_from_slice(&self.hops);
            padded[self.hops.len()] = self.partial / HOP_FRAMES as f64;
            &padded[..]
        } else {
            &self.hops[..]
        };
        let mean_above = |above: &dyn Fn(f64) -> bool| {
            let (mut sum, mut count) = (0.0, 0usize);
            for block in hops.windows(BLOCK_HOPS) {
                let power = block.iter().sum::<f64>() / BLOCK_HOPS as f64;
                if above(power) {
                    sum += power;
                    count += 1;
                }
            }
            (count > 0).then(|| sum / count as f64)
        };
        let absolute = 10f64.powf((ABSOLUTE_GATE_LUFS - OFFSET) / 10.0);
        let audible = mean_above(&|power| power > absolute)?;
        let gated = mean_above(&|power| power > absolute && power >= audible * RELATIVE_GATE)?;
        Some(OFFSET + 10.0 * gated.log10())
    }
}

/// What a signal measured and the one gain that brings it to a target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoudnessGain {
    /// Integrated loudness in LUFS before the gain; `None` when nothing is
    /// audible, see [`LoudnessMeter::integrated`].
    pub loudness: Option<f64>,
    /// Factor for every sample; 1 when nothing is audible.
    pub gain: f32,
}

impl LoudnessGain {
    /// The gain from `loudness` to `target`, both in LUFS.
    #[must_use]
    pub fn new(loudness: Option<f64>, target: f64) -> Self {
        let gain = loudness.map_or(1.0, |loudness| 10f64.powf((target - loudness) / 20.0));
        Self {
            loudness,
            gain: gain as f32,
        }
    }
}

#[cfg(test)]
#[path = "loudness_tests.rs"]
mod tests;
