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
// Adapted from mlx-vlm's LFM3-Audio (`lfm3_audio/audio.py`), MIT project;
// see NOTICE.

//! LFM3-Audio log-mel front end.
//!
//! Unlike Whisper's, this front end does not center, reflect-pad or apply a
//! global dynamic-range clamp: 16 kHz mono samples are right-padded with zeros
//! to whole frames, windowed with a periodic Hann, projected onto 128
//! Slaney-scale, Slaney-normalized mel filters, floored at `log10(...) = -12`
//! and affinely rescaled to `(x + 4) / 4`. The output is `[128, T]`, mel-major.

use super::config::{HOP, LOG_FLOOR, N_FFT, NUM_MEL_BINS};
use crate::audio::fft::real_fft_magnitude;
use crate::audio::whisper_mel::{periodic_hann, whisper_mel_filters};

/// Frequency bins the 400-point transform yields.
const NUM_FREQ_BINS: usize = N_FFT / 2 + 1;

/// Feature frames of a clip.
pub fn num_frames(num_samples: usize) -> usize {
    1 + num_samples.saturating_sub(N_FFT).div_ceil(HOP)
}

/// Backbone embeddings per clip: `ceil(frames / 8)`.
pub fn num_encoder_tokens(frames: usize) -> usize {
    frames.div_ceil(super::config::ENCODER_STRIDE)
}

/// One mono 16 kHz clip -> log-mel features `[num_mels x num_frames]`,
/// row-major and mel-major.
pub fn log_mel(clip: &[f32]) -> Vec<f32> {
    let frames = num_frames(clip.len());
    let padded_len = N_FFT + (frames - 1) * HOP;
    let mut padded = Vec::with_capacity(padded_len);
    padded.extend(clip.iter().copied().take(padded_len));
    padded.resize(padded_len, 0.0);

    let window = periodic_hann(N_FFT);
    let filters = whisper_mel_filters(NUM_MEL_BINS);

    let mut out = vec![0.0f32; NUM_MEL_BINS * frames];
    let mut frame = vec![0.0f64; N_FFT];
    let mut power = vec![0.0f64; NUM_FREQ_BINS];
    for t in 0..frames {
        let start = t * HOP;
        for (i, slot) in frame.iter_mut().enumerate() {
            *slot = f64::from(padded[start + i]) * f64::from(window[i]);
        }
        let magnitudes = real_fft_magnitude(&frame, NUM_FREQ_BINS);
        for (slot, magnitude) in power.iter_mut().zip(magnitudes) {
            *slot = magnitude * magnitude;
        }
        for mel in 0..NUM_MEL_BINS {
            let mut acc = 0.0f64;
            for (freq, &p) in power.iter().enumerate() {
                acc += p * f64::from(filters[freq * NUM_MEL_BINS + mel]);
            }
            let logged = if acc > 0.0 {
                acc.log10().max(f64::from(LOG_FLOOR))
            } else {
                f64::from(LOG_FLOOR)
            };
            out[mel * frames + t] = ((logged + 4.0) / 4.0) as f32;
        }
    }
    out
}

/// A batch of clips -> `(features [B, 128, Tmax] row-major, valid frame count
/// per clip, Tmax)`. Shorter clips are zero-padded on the right.
pub fn extract_features(clips: &[Vec<f32>]) -> (Vec<f32>, Vec<usize>, usize) {
    let lengths: Vec<usize> = clips.iter().map(|clip| num_frames(clip.len())).collect();
    let max_frames = lengths.iter().copied().max().unwrap_or(0);
    let mut out = vec![0.0f32; clips.len() * NUM_MEL_BINS * max_frames];
    for (batch, clip) in clips.iter().enumerate() {
        let features = log_mel(clip);
        let frames = lengths[batch];
        for mel in 0..NUM_MEL_BINS {
            let dst = (batch * NUM_MEL_BINS + mel) * max_frames;
            let src = mel * frames;
            out[dst..dst + frames].copy_from_slice(&features[src..src + frames]);
        }
    }
    (out, lengths, max_frames)
}

#[cfg(test)]
#[path = "features_tests.rs"]
mod features_tests;
