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

//! An exponential soft clip that runs at four times the sample rate.
//!
//! Both resamplers use a Hann-windowed sinc of 271 taps at the high rate (32
//! zero crossings to each side, rolloff 0.95), so a sample depends on the 67
//! before it and the 67 after it. The signal counts as zero outside its ends.
//!
//! Derived from `soft_clip` and `processed_range` in ACE-Music's
//! `acemusic/audio_output.py` (Apache License 2.0).
//!
//! Used by: `musicgen::run::run_request` (every music family).

use std::f64::consts::PI;

const OVERSAMPLING: usize = 4;
/// Taps to each side of the filter's center.
const HALF: usize = 135;
const FILTER: usize = 2 * HALF + 1;
/// Cutoff as a fraction of the high rate's Nyquist frequency.
const CUTOFF: f64 = 0.95 / OVERSAMPLING as f64;
/// Zero crossings under the window, to each side.
const WIDTH: f64 = 32.0;

/// Frames before and after a frame that its upsampled samples depend on.
const UP_BEFORE: usize = 33;
const UP_AFTER: usize = 34;
/// Upsampled frames to each side of a frame that it depends on.
const DOWN_FRAMES: usize = HALF.div_ceil(OVERSAMPLING);
/// Input frames before a frame that it depends on.
const HISTORY: usize = DOWN_FRAMES + UP_BEFORE;

/// Far above any real amplitude, and low enough that no inner product overflows
/// to an infinity or a NaN.
const INPUT_LIMIT: f32 = 1e30;

/// Width of the inner products. Their taps are padded with zeros to it.
const LANES: usize = 16;
const UP_TAPS: usize = (UP_BEFORE + 1 + UP_AFTER).next_multiple_of(LANES);
const DOWN_TAPS: usize = FILTER.next_multiple_of(LANES);
// The padding must not reach past the upsampled frames of a block.
const _: () = assert!(DOWN_TAPS <= 2 * DOWN_FRAMES * OVERSAMPLING);

/// A curve that leaves samples up to the knee alone and bends louder ones
/// towards the threshold, which they never pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftClip {
    /// Where the curve starts, in dB of full scale.
    pub knee_db: f64,
    /// What it approaches, in dB of full scale; above the knee.
    pub threshold_db: f64,
}

impl SoftClip {
    /// Multiply interleaved `samples` by `gain`, then clip them, in place.
    ///
    /// The work is done `block_frames` at a time, which bounds the extra
    /// memory and does not change the result. `before_block` runs ahead of
    /// every block.
    ///
    /// The resampling touches samples under the knee too: it removes what is
    /// above 0.95 of the Nyquist frequency. It can also ring past the
    /// threshold, so the result is limited to [-1, 1]. That holds for every
    /// finite input, however large.
    ///
    /// # Errors
    ///
    /// The first error of `before_block`; the blocks before it are clipped
    /// then, and the others are not.
    pub fn apply<E>(
        &self,
        samples: &mut [f32],
        channels: usize,
        gain: f32,
        block_frames: usize,
        mut before_block: impl FnMut() -> Result<(), E>,
    ) -> Result<(), E> {
        let frames = samples.len().checked_div(channels).unwrap_or(0);
        let curve = Curve::new(self);
        let taps = Taps::new();
        let mut history = vec![[0.0f32; HISTORY]; channels];
        let mut input = Vec::new();
        let mut up = Vec::new();
        for start in (0..frames).step_by(block_frames.max(1)) {
            before_block()?;
            let block = block_frames.max(1).min(frames - start);
            for (channel, history) in history.iter_mut().enumerate() {
                let rest = &mut samples[start * channels..];

                // Frames from `start - HISTORY`, as many as the last window
                // of the upsampler spans.
                input.clear();
                input.resize(block + 2 * DOWN_FRAMES - 1 + UP_TAPS, 0.0);
                input[..HISTORY].copy_from_slice(history);
                let needed = block + DOWN_FRAMES - 1 + UP_AFTER;
                let source = rest[channel..].iter().step_by(channels).take(needed);
                for (value, sample) in input[HISTORY..].iter_mut().zip(source) {
                    *value = (sample * gain).clamp(-INPUT_LIMIT, INPUT_LIMIT);
                }
                history.copy_from_slice(&input[block..block + HISTORY]);

                // Frames from `start - DOWN_FRAMES`; the ones outside the
                // signal stay zero, although the filter rings there.
                up.clear();
                up.resize((block + 2 * DOWN_FRAMES) * OVERSAMPLING, 0.0);
                let first = DOWN_FRAMES.saturating_sub(start);
                let end = (block + 2 * DOWN_FRAMES).min(frames + DOWN_FRAMES - start);
                let (groups, _) = up.as_chunks_mut::<OVERSAMPLING>();
                for (offset, group) in groups[first..end].iter_mut().enumerate() {
                    let window = &input[first + offset..];
                    for (value, taps) in group.iter_mut().zip(&taps.up) {
                        *value = curve.apply(dot(taps, window));
                    }
                }

                let center = DOWN_FRAMES * OVERSAMPLING - HALF;
                for frame in 0..block {
                    let window = &up[center + frame * OVERSAMPLING..];
                    rest[frame * channels + channel] = dot(&taps.down, window).clamp(-1.0, 1.0);
                }
            }
        }
        Ok(())
    }
}

struct Curve {
    knee: f32,
    threshold: f32,
    room: f32,
}

impl Curve {
    fn new(clip: &SoftClip) -> Self {
        let knee = 10f64.powf(clip.knee_db / 20.0);
        let threshold = 10f64.powf(clip.threshold_db / 20.0);
        Self {
            knee: knee as f32,
            threshold: threshold as f32,
            room: (threshold - knee) as f32,
        }
    }

    fn apply(&self, sample: f32) -> f32 {
        let magnitude = sample.abs();
        if magnitude <= self.knee {
            return sample;
        }
        let rest = self.room * (-(magnitude - self.knee) / self.room).exp();
        (self.threshold - rest).copysign(sample)
    }
}

/// The filter, arranged for windows that run forward in time.
struct Taps {
    /// For each of the samples a frame becomes; the window starts
    /// `UP_BEFORE` frames earlier.
    up: [[f32; UP_TAPS]; OVERSAMPLING],
    /// The window starts `HALF` samples earlier.
    down: [f32; DOWN_TAPS],
}

impl Taps {
    fn new() -> Self {
        let mut down = [0.0; DOWN_TAPS];
        for (index, tap) in down[..FILTER].iter_mut().enumerate() {
            let phase = (index as f64 - HALF as f64) * CUTOFF;
            let sinc = if phase == 0.0 {
                1.0
            } else {
                (PI * phase).sin() / (PI * phase)
            };
            let window = (phase.clamp(-WIDTH, WIDTH) * PI / (2.0 * WIDTH)).cos();
            *tap = (sinc * window * window * CUTOFF) as f32;
        }
        let mut up = [[0.0; UP_TAPS]; OVERSAMPLING];
        for (phase, taps) in up.iter_mut().enumerate() {
            for (index, tap) in taps.iter_mut().enumerate() {
                let position = (HALF + phase + UP_BEFORE * OVERSAMPLING)
                    .checked_sub(index * OVERSAMPLING)
                    .filter(|position| *position < FILTER);
                if let Some(position) = position {
                    *tap = down[position] * OVERSAMPLING as f32;
                }
            }
        }
        Self { up, down }
    }
}

/// The inner product of `taps` and the start of `window`.
///
/// The order of the additions is fixed, so it does not depend on the place of
/// the window in a buffer.
#[inline]
fn dot<const N: usize>(taps: &[f32; N], window: &[f32]) -> f32 {
    let (taps, _) = taps.as_chunks::<LANES>();
    let (window, _) = window[..N].as_chunks::<LANES>();
    let mut sums = [0.0f32; LANES];
    for (taps, window) in taps.iter().zip(window) {
        for lane in 0..LANES {
            sums[lane] += taps[lane] * window[lane];
        }
    }
    let mut width = LANES;
    while width > 1 {
        width /= 2;
        for lane in 0..width {
            sums[lane] += sums[lane + width];
        }
    }
    sums[0]
}

#[cfg(test)]
#[path = "soft_clip_tests.rs"]
mod tests;
