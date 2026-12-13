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

//! Inverse STFT with window-square normalization, as an MLX graph.
//!
//! Each frame is inverse-transformed, multiplied by a caller-supplied window
//! and overlap-added; the sum is divided by the overlap-added squared window.
//! The caller picks the output samples as a range of that overlap-add, which
//! covers a full, a trimmed and a centred inverse STFT with an explicit length.
//! Any hop from 1 to the FFT size works, also one that does not divide it.
//!
//! Layout is time-major: spectra are `[B, frames, bins]`, audio is
//! `[B, samples]`, and everything is computed in f32.
//!
//! Used by: Nemotron VoiceChat codec, LFM3-Audio codec, ACE-Music decoder.
//! Kokoro keeps its own host-side version (`models/kokoro/stft.rs`): it uses an
//! explicit DFT and an f32-computed window, so its output differs in the last
//! bits from this one.

use std::ops::Range;

use mlxcel_core::{MlxArray, UniquePtr};

/// Floor of the squared-window envelope, so that samples no window covers
/// divide by a nonzero value.
const ENVELOPE_FLOOR: f32 = 1e-10;

/// Periodic Hann window, computed in f64 and stored as f32.
///
/// Used by: Nemotron VoiceChat codec, ACE-Music decoder.
pub(crate) fn hann_periodic(size: usize) -> Vec<f32> {
    (0..size)
        .map(|n| {
            let phase = 2.0 * std::f64::consts::PI * n as f64 / size as f64;
            (0.5 * (1.0 - phase.cos())) as f32
        })
        .collect()
}

/// Parameters of an inverse STFT.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IstftConfig<'a> {
    /// FFT size, equal to the window length.
    pub n_fft: usize,
    /// Samples between the starts of two consecutive frames.
    pub hop: usize,
    /// Synthesis window of `n_fft` samples.
    pub window: &'a [f32],
    /// Clamp every inverse-transformed frame to `[-window, window]` before
    /// windowing it.
    pub clamp_to_window: bool,
}

impl IstftConfig<'_> {
    fn validate(&self) -> Result<(), String> {
        if self.n_fft == 0 || self.hop == 0 || self.hop > self.n_fft {
            return Err(format!(
                "istft: hop {} must be in 1..={} (n_fft)",
                self.hop, self.n_fft
            ));
        }
        if self.window.len() != self.n_fft {
            return Err(format!(
                "istft: window length {} does not match n_fft {}",
                self.window.len(),
                self.n_fft
            ));
        }
        Ok(())
    }

    /// Samples the overlap-add of `frames` frames spans,
    /// `(frames - 1) * hop + n_fft`.
    pub(crate) fn overlap_add_len(&self, frames: usize) -> Result<usize, String> {
        self.validate()?;
        frames
            .checked_sub(1)
            .ok_or_else(|| "istft: no spectrogram frames".to_string())?
            .checked_mul(self.hop)
            .and_then(|len| len.checked_add(self.n_fft))
            .ok_or_else(|| format!("istft: {frames} frames exceed the sample range"))
    }
}

fn dim(value: usize) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("istft: size {value} exceeds i32 range"))
}

/// Inverse STFT of `[B, frames, n_fft / 2 + 1]` real and imaginary parts.
///
/// `samples` selects the output from the overlap-add, whose sample 0 is the
/// first sample of the first frame: `0..overlap_add_len(frames)` returns all of
/// it, and a centred inverse STFT starts at `n_fft / 2`. Returns
/// `[B, samples.len()]` f32, unevaluated.
///
/// Used by: Nemotron VoiceChat codec, LFM3-Audio codec, ACE-Music decoder.
pub(crate) fn istft(
    real: &MlxArray,
    imag: &MlxArray,
    config: &IstftConfig<'_>,
    samples: Range<usize>,
) -> Result<UniquePtr<MlxArray>, String> {
    config.validate()?;
    let shape = mlxcel_core::array_shape(real);
    let imag_shape = mlxcel_core::array_shape(imag);
    let bins = dim(config.n_fft / 2 + 1)?;
    if shape.len() != 3 || imag_shape != shape || shape[0] < 1 || shape[2] != bins {
        return Err(format!(
            "istft: real and imag must both be [B, frames, {bins}], got {shape:?} and {imag_shape:?}"
        ));
    }
    let (batch, frames) = (shape[0], shape[1]);
    let ola_len = config.overlap_add_len(frames as usize)?;
    if samples.start >= samples.end || samples.end > ola_len {
        return Err(format!(
            "istft: output range {samples:?} is empty or outside the {ola_len}-sample overlap-add"
        ));
    }
    let (n, hop) = (dim(config.n_fft)?, dim(config.hop)?);
    // Segments of one hop per frame. When the hop does not divide n_fft the
    // windowed frame is zero-padded to whole segments.
    let segments = dim(config.n_fft.div_ceil(config.hop))?;
    let padded_len = dim(segments as usize * config.hop)?;
    let full_len = dim((frames as usize - 1) * config.hop + padded_len as usize)?;

    // `real + 1j * imag` is complex64: stack f32 parts and reinterpret.
    let re = mlxcel_core::astype(real, mlxcel_core::dtype::FLOAT32);
    let im = mlxcel_core::astype(imag, mlxcel_core::dtype::FLOAT32);
    let pair = mlxcel_core::stack(&[&*re as *const MlxArray, &*im as *const MlxArray], -1);
    let pair = mlxcel_core::contiguous(&pair, false);
    let complex = mlxcel_core::view(&pair, mlxcel_core::dtype::COMPLEX64);
    let complex = mlxcel_core::reshape(&complex, &[batch, frames, bins]);
    let mut time_frames = mlxcel_core::irfft(&complex, n, -1);

    let window = mlxcel_core::from_slice_f32(config.window, &[n]);
    if config.clamp_to_window {
        time_frames = mlxcel_core::clip(&time_frames, &mlxcel_core::negative(&window), &window);
    }
    let mut windowed = mlxcel_core::multiply(&time_frames, &window);
    if padded_len != n {
        windowed = mlxcel_core::pad(&windowed, &[0, 0, 0, 0, 0, padded_len - n], 0.0);
    }

    // Segment j of frame f lands on output hop-block f + j, so the overlap-add
    // is a sum of shifted segment planes.
    let blocks = mlxcel_core::reshape(&windowed, &[batch, frames, segments, hop]);
    let plane = |j: i32| {
        let seg = mlxcel_core::slice(&blocks, &[0, 0, j, 0], &[batch, frames, j + 1, hop]);
        let seg = mlxcel_core::reshape(&seg, &[batch, frames, hop]);
        mlxcel_core::pad(&seg, &[0, 0, j, segments - 1 - j, 0, 0], 0.0)
    };
    let mut output = plane(0);
    for j in 1..segments {
        output = mlxcel_core::add(&output, &plane(j));
    }
    let mut output = mlxcel_core::reshape(&output, &[batch, full_len]);
    let (start, end) = (dim(samples.start)?, dim(samples.end)?);
    if (start, end) != (0, full_len) {
        output = mlxcel_core::slice(&output, &[0, start], &[batch, end]);
    }

    let envelope = window_envelope(config.window, frames as usize, config.hop);
    let envelope = mlxcel_core::from_slice_f32(&envelope[samples], &[1, end - start]);
    Ok(mlxcel_core::divide(&output, &envelope))
}

/// Squared-window overlap-add envelope of the whole overlap-add.
fn window_envelope(window: &[f32], frames: usize, hop: usize) -> Vec<f32> {
    let len = (frames - 1) * hop + window.len();
    let mut norm = vec![0.0f32; len];
    for f in 0..frames {
        for (value, w) in norm[f * hop..].iter_mut().zip(window) {
            *value += w * w;
        }
    }
    norm.iter_mut().for_each(|v| *v = v.max(ENVELOPE_FLOOR));
    norm
}

#[cfg(test)]
#[path = "istft_tests.rs"]
mod istft_tests;
