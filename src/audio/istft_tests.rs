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

use mlxcel_core::{MlxArray, UniquePtr};

use super::{IstftConfig, istft};
use crate::audio::whisper_mel::periodic_hann;

/// Deterministic values in `[-scale, scale)`.
fn noise(shape: &[i32], scale: f32, seed: u32) -> UniquePtr<MlxArray> {
    let total: usize = shape.iter().map(|&d| d as usize).product();
    let mut state = seed;
    let data: Vec<f32> = (0..total)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * scale
        })
        .collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

fn values(a: &MlxArray) -> Vec<f32> {
    mlxcel_core::utils::array_to_vec_f32(a)
}

fn bytes(a: &MlxArray) -> Vec<u8> {
    mlxcel_core::try_array_to_raw_bytes(a).expect("readable array")
}

/// Textbook inverse STFT in f64: explicit DFT, overlap-add, normalization.
fn direct(re: &[f32], im: &[f32], frames: usize, cfg: &IstftConfig<'_>) -> Vec<f64> {
    let (n, bins) = (cfg.n_fft, cfg.n_fft / 2 + 1);
    let len = (frames - 1) * cfg.hop + n;
    let (mut sum, mut norm) = (vec![0.0f64; len], vec![0.0f64; len]);
    for f in 0..frames {
        for t in 0..n {
            let mut x = 0.0f64;
            for k in 0..bins {
                let weight = if k == 0 || 2 * k == n { 1.0 } else { 2.0 };
                let angle = 2.0 * std::f64::consts::PI * ((k * t) % n) as f64 / n as f64;
                let (r, i) = (f64::from(re[f * bins + k]), f64::from(im[f * bins + k]));
                x += weight * (r * angle.cos() - i * angle.sin()) / n as f64;
            }
            let w = f64::from(cfg.window[t]);
            sum[f * cfg.hop + t] += x * w;
            norm[f * cfg.hop + t] += w * w;
        }
    }
    sum.iter()
        .zip(&norm)
        .map(|(s, n)| s / n.max(1e-10))
        .collect()
}

#[test]
fn matches_a_direct_inverse_for_hops_that_do_and_do_not_divide_the_fft_size() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for (n_fft, hop, frames) in [(16, 4, 5), (16, 5, 7), (24, 7, 1), (64, 10, 9), (16, 16, 3)] {
        let window: Vec<f32> = periodic_hann(n_fft).iter().map(|w| w + 0.1).collect();
        let cfg = IstftConfig {
            n_fft,
            hop,
            window: &window,
            clamp_to_window: false,
        };
        let bins = (n_fft / 2 + 1) as i32;
        let re = noise(&[2, frames, bins], 1.0, 3);
        let im = noise(&[2, frames, bins], 1.0, 4);
        let full = cfg.overlap_add_len(frames as usize).unwrap();
        let all = values(&istft(&re, &im, &cfg, 0..full).unwrap());
        assert_eq!(all.len(), 2 * full);
        let (re, im) = (values(&re), values(&im));
        let stride = (frames * bins) as usize;
        for b in 0..2 {
            let span = b * stride..(b + 1) * stride;
            let want = direct(&re[span.clone()], &im[span], frames as usize, &cfg);
            for (i, (got, want)) in all[b * full..(b + 1) * full].iter().zip(&want).enumerate() {
                assert!(
                    (f64::from(*got) - want).abs() < 2e-5,
                    "n_fft {n_fft} hop {hop} batch {b} sample {i}: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn an_output_range_is_a_slice_of_the_full_output() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let window = periodic_hann(32);
    let cfg = IstftConfig {
        n_fft: 32,
        hop: 6,
        window: &window,
        clamp_to_window: false,
    };
    let re = noise(&[1, 6, 17], 1.0, 5);
    let im = noise(&[1, 6, 17], 1.0, 6);
    let full = cfg.overlap_add_len(6).unwrap();
    assert_eq!(full, 62);
    let all = bytes(&istft(&re, &im, &cfg, 0..full).unwrap());
    for range in [16..52, 0..1, 61..62, 7..40] {
        let part = bytes(&istft(&re, &im, &cfg, range.clone()).unwrap());
        assert_eq!(part, all[range.start * 4..range.end * 4], "{range:?}");
    }
}

#[test]
fn invalid_parameters_are_errors() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let window = periodic_hann(16);
    let good = IstftConfig {
        n_fft: 16,
        hop: 4,
        window: &window,
        clamp_to_window: false,
    };
    let spectrum = |frames: i32, bins: i32| noise(&[1, frames, bins], 1.0, 7);
    let (re, im) = (spectrum(3, 9), spectrum(3, 9));
    let run = |cfg: &IstftConfig<'_>, range| istft(&re, &im, cfg, range).map(|_| ());
    assert!(run(&good, 0..24).is_ok());

    for hop in [0, 17] {
        assert!(run(&IstftConfig { hop, ..good }, 0..8).is_err());
    }
    assert!(run(&IstftConfig { n_fft: 0, ..good }, 0..8).is_err());
    let short = IstftConfig {
        window: &window[..15],
        ..good
    };
    assert!(run(&short, 0..8).unwrap_err().contains("window length 15"));
    #[allow(clippy::reversed_empty_ranges)]
    for range in [0..25, 25..26, 8..8, 9..8, 0..usize::MAX] {
        assert!(run(&good, range.clone()).is_err(), "{range:?}");
    }

    // Wrong bins, mismatched parts, wrong rank.
    assert!(istft(&spectrum(3, 8), &spectrum(3, 8), &good, 0..8).is_err());
    assert!(istft(&re, &spectrum(2, 9), &good, 0..8).is_err());
    let flat = noise(&[3, 9], 1.0, 8);
    assert!(istft(&flat, &flat, &good, 0..8).is_err());
    let empty = mlxcel_core::zeros(&[1, 0, 9], mlxcel_core::dtype::FLOAT32);
    assert!(istft(&empty, &empty, &good, 0..8).is_err());
    assert!(good.overlap_add_len(0).is_err());
    assert!(good.overlap_add_len(usize::MAX).is_err());
}

/// The codecs moved here from two separate functions; `reference` is their code.
#[test]
fn codec_parameters_are_bit_identical_to_the_replaced_functions() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut compared = 0;
    for batch in [1, 3] {
        for frames in [1, 2, 3, 4, 7, 24, 61] {
            // Nemotron VoiceChat: clamped frames, computed window, full output.
            // Large spectra make the clamp bite.
            let window = periodic_hann(16);
            let cfg = IstftConfig {
                n_fft: 16,
                hop: 4,
                window: &window,
                clamp_to_window: true,
            };
            let re = noise(&[batch, frames, 9], 4.0, 11);
            let im = noise(&[batch, frames, 9], 4.0, 12);
            let full = cfg.overlap_add_len(frames as usize).unwrap();
            let new = istft(&re, &im, &cfg, 0..full).unwrap();
            let old = reference::old_istft(&re, &im, 16, 4).unwrap();
            assert_eq!(
                mlxcel_core::array_shape(&new),
                mlxcel_core::array_shape(&old)
            );
            assert_eq!(bytes(&new), bytes(&old), "clamped, B={batch} F={frames}");

            // LFM3-Audio: the codec's own window and a symmetric trim.
            let window: Vec<f32> = (0..1280)
                .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / 1280.0).cos())
                .collect();
            let cfg = IstftConfig {
                n_fft: 1280,
                hop: 320,
                window: &window,
                clamp_to_window: false,
            };
            let re = noise(&[batch, frames, 641], 20.0, 13);
            let im = noise(&[batch, frames, 641], 20.0, 14);
            let full = cfg.overlap_add_len(frames as usize).unwrap();
            let new = istft(&re, &im, &cfg, 480..full - 480).unwrap();
            let old = reference::old_istft_windowed(&re, &im, 1280, 320, &window, 480).unwrap();
            assert_eq!(
                mlxcel_core::array_shape(&new),
                mlxcel_core::array_shape(&old)
            );
            assert_eq!(bytes(&new), bytes(&old), "windowed, B={batch} F={frames}");
            compared += 2;
        }
    }
    assert_eq!(compared, 28);
}

#[test]
fn the_codec_window_is_bit_identical_to_the_replaced_function() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for size in (1..=64).chain([1280, 4096]) {
        let bits = |w: Vec<f32>| w.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let old = bits(reference::hann_periodic(size));
        assert_eq!(bits(periodic_hann(size)), old, "size {size}");
    }
}

/// Verbatim copies of `hann_periodic`, `istft` and `istft_windowed` as they
/// were in `nemotron_codec/stft.rs`, the last two renamed.
mod reference {
    use mlxcel_core::{MlxArray, UniquePtr};

    /// Periodic Hann window, computed in f64 and stored as f32 like
    /// `hanning(n, periodic=True)`.
    pub(super) fn hann_periodic(size: usize) -> Vec<f32> {
        (0..size)
            .map(|n| {
                let phase = 2.0 * std::f64::consts::PI * n as f64 / size as f64;
                (0.5 * (1.0 - phase.cos())) as f32
            })
            .collect()
    }

    fn dim(value: usize) -> Result<i32, String> {
        i32::try_from(value).map_err(|_| format!("codec stft: size {value} exceeds i32 range"))
    }

    /// `ISTFTCache.istft(..., center=False, constrain_value_range=True)` on
    /// `[B, frames, bins]` real/imag parts. Returns `[B, (frames - 1) * hop + n_fft]`
    /// f32 (the caller trims the analysis padding).
    pub(super) fn old_istft(
        real: &MlxArray,
        imag: &MlxArray,
        n_fft: usize,
        hop_length: usize,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(real);
        if shape.len() != 3 || mlxcel_core::array_shape(imag) != shape {
            return Err(format!(
                "codec istft: real/imag must match as [B, F, bins], got {shape:?}"
            ));
        }
        let (batch, frames, bins) = (shape[0], shape[1], shape[2]);
        let (n, hop) = (dim(n_fft)?, dim(hop_length)?);
        if frames == 0 {
            return Err("codec istft: no spectrogram frames".to_string());
        }

        // `real + 1j * imag` is complex64: stack f32 parts and reinterpret.
        let re = mlxcel_core::astype(real, mlxcel_core::dtype::FLOAT32);
        let im = mlxcel_core::astype(imag, mlxcel_core::dtype::FLOAT32);
        let pair = mlxcel_core::stack(&[&*re as *const MlxArray, &*im as *const MlxArray], -1);
        let pair = mlxcel_core::contiguous(&pair, false);
        let complex = mlxcel_core::view(&pair, mlxcel_core::dtype::COMPLEX64);
        let complex = mlxcel_core::reshape(&complex, &[batch, frames, bins]);
        let time_frames = mlxcel_core::irfft(&complex, n, -1);

        let window_host = hann_periodic(n_fft);
        let window = mlxcel_core::from_slice_f32(&window_host, &[n]);
        let clipped = mlxcel_core::clip(&time_frames, &mlxcel_core::negative(&window), &window);
        let windowed = mlxcel_core::multiply(&clipped, &window);

        // Overlap-add: with n_fft = r * hop, frame f segment j lands on output
        // hop-block f + j, so OLA is a sum of r shifted segment planes.
        let r = n / hop;
        let blocks = mlxcel_core::reshape(&windowed, &[batch, frames, r, hop]);
        let mut output: Option<UniquePtr<MlxArray>> = None;
        for j in 0..r {
            let seg = mlxcel_core::slice(&blocks, &[0, 0, j, 0], &[batch, frames, j + 1, hop]);
            let seg = mlxcel_core::reshape(&seg, &[batch, frames, hop]);
            let seg = mlxcel_core::pad(&seg, &[0, 0, j, r - 1 - j, 0, 0], 0.0);
            output = Some(match output {
                None => seg,
                Some(acc) => mlxcel_core::add(&acc, &seg),
            });
        }
        let ola_len = (frames - 1) * hop + n;
        let output = output.ok_or_else(|| "codec istft: empty overlap-add".to_string())?;
        let output = mlxcel_core::reshape(&output, &[batch, ola_len]);

        let norm = window_envelope(&window_host, frames as usize, hop_length);
        let norm = mlxcel_core::from_slice_f32(&norm, &[1, ola_len]);
        Ok(mlxcel_core::divide(&output, &norm))
    }

    /// Squared-window overlap-add envelope, floored at 1e-10.
    fn window_envelope(window: &[f32], frames: usize, hop: usize) -> Vec<f32> {
        let len = (frames - 1) * hop + window.len();
        let mut norm = vec![0.0f32; len];
        for f in 0..frames {
            for (i, w) in window.iter().enumerate() {
                norm[f * hop + i] += w * w;
            }
        }
        norm.iter_mut().for_each(|v| *v = v.max(1e-10));
        norm
    }

    /// ISTFT with a caller-supplied analysis window and a "same"-style trim.
    ///
    /// The Liquid codec stores its own f32 synthesis window (`decoder.istft.window`)
    /// and keeps the whole iSTFT in f32, so it cannot use the computed-Hann
    /// [`old_istft`] above. Like that helper this overlaps-add the inverse transforms,
    /// divides by the squared-window envelope and keeps the result in f32, but it
    /// takes `window` from the caller and trims `trim` samples from both ends
    /// (the reference's `(n_fft - hop) / 2`).
    ///
    /// Used by: `crate::audio::lfm3_audio::codec`.
    pub(super) fn old_istft_windowed(
        real: &MlxArray,
        imag: &MlxArray,
        n_fft: usize,
        hop_length: usize,
        window: &[f32],
        trim: usize,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(real);
        if shape.len() != 3 || mlxcel_core::array_shape(imag) != shape {
            return Err(format!(
                "codec istft: real/imag must match as [B, F, bins], got {shape:?}"
            ));
        }
        let (batch, frames, bins) = (shape[0], shape[1], shape[2]);
        let (n, hop) = (dim(n_fft)?, dim(hop_length)?);
        if frames == 0 {
            return Err("codec istft: no spectrogram frames".to_string());
        }
        if window.len() != n_fft {
            return Err(format!(
                "codec istft: window length {} does not match n_fft {n_fft}",
                window.len()
            ));
        }
        if n % hop != 0 {
            return Err(format!(
                "codec istft: n_fft {n_fft} is not a multiple of hop {hop_length}"
            ));
        }

        let re = mlxcel_core::astype(real, mlxcel_core::dtype::FLOAT32);
        let im = mlxcel_core::astype(imag, mlxcel_core::dtype::FLOAT32);
        let pair = mlxcel_core::stack(&[&*re as *const MlxArray, &*im as *const MlxArray], -1);
        let pair = mlxcel_core::contiguous(&pair, false);
        let complex = mlxcel_core::view(&pair, mlxcel_core::dtype::COMPLEX64);
        let complex = mlxcel_core::reshape(&complex, &[batch, frames, bins]);
        let time_frames = mlxcel_core::irfft(&complex, n, -1);

        let window_tensor = mlxcel_core::from_slice_f32(window, &[n]);
        let windowed = mlxcel_core::multiply(&time_frames, &window_tensor);

        // Overlap-add: with n_fft = r * hop, frame f segment j lands on output
        // hop-block f + j, so OLA is a sum of r shifted segment planes.
        let r = n / hop;
        let blocks = mlxcel_core::reshape(&windowed, &[batch, frames, r, hop]);
        let mut output: Option<UniquePtr<MlxArray>> = None;
        for j in 0..r {
            let seg = mlxcel_core::slice(&blocks, &[0, 0, j, 0], &[batch, frames, j + 1, hop]);
            let seg = mlxcel_core::reshape(&seg, &[batch, frames, hop]);
            let seg = mlxcel_core::pad(&seg, &[0, 0, j, r - 1 - j, 0, 0], 0.0);
            output = Some(match output {
                None => seg,
                Some(acc) => mlxcel_core::add(&acc, &seg),
            });
        }
        let ola_len = (frames - 1) * hop + n;
        let output = output.ok_or_else(|| "codec istft: empty overlap-add".to_string())?;
        let output = mlxcel_core::reshape(&output, &[batch, ola_len]);

        let norm = window_envelope(window, frames as usize, hop_length);
        let norm = mlxcel_core::from_slice_f32(&norm, &[1, ola_len]);
        let divided = mlxcel_core::divide(&output, &norm);

        if trim == 0 {
            return Ok(divided);
        }
        let trim = trim as i32;
        if 2 * trim >= ola_len {
            return Err(format!(
                "codec istft: trim {trim} exceeds half the {ola_len}-sample output"
            ));
        }
        let kept = ola_len - 2 * trim;
        Ok(mlxcel_core::slice(
            &divided,
            &[0, trim],
            &[batch, trim + kept],
        ))
    }
}
