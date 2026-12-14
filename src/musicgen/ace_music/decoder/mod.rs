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
// Ported from ACE-Music-V1-Flash (`acemusic/backend/mlx/audio_decoder.py`),
// Apache License 2.0; see NOTICE.

//! Audio decoder: latents `[frames, 128]` at 25 Hz to 48 kHz stereo PCM.
//!
//! A 1-D bottleneck, one shared 2-D block, seven residual upsampling blocks per
//! stereo channel and an output convolution predict the real and imaginary STFT
//! parts (2,048 bins, 4 spectrum frames per latent frame); an inverse STFT turns
//! them into exactly `frames * 1920` samples per channel. The network runs in
//! FP16, the inverse STFT in f32.
//!
//! Long inputs are decoded in overlapping chunks, one network evaluation per
//! [`PcmPieces::next`], so memory does not grow with the length of the song and
//! dropping the iterator cancels the rest.

mod config;
mod network;

use std::path::Path;

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

pub use config::{CHANNELS, DecoderConfig, SAMPLE_RATE};

use crate::audio::istft::{IstftConfig, istft};
use crate::audio::overlap_chunks::{OverlapChunk, OverlapChunks};
use crate::audio::whisper_mel::periodic_hann;
use network::{Loader, Network};

/// A contiguous piece of decoded audio on the host.
#[derive(Debug, Clone, PartialEq)]
pub struct PcmPiece {
    /// Position of the first sample in the song, per channel.
    pub start_sample: usize,
    /// Interleaved stereo samples (`L, R, L, R, ...`), not clipped.
    pub samples: Vec<f32>,
}

/// The decoder with loaded weights.
pub struct AceMusicDecoder {
    config: DecoderConfig,
    network: Network,
    dtype: i32,
    window: Vec<f32>,
}

impl AceMusicDecoder {
    /// Load `config.json` and `weights.safetensors` from `decoder_dir`.
    pub fn load(decoder_dir: &Path) -> Result<Self, String> {
        let config = DecoderConfig::load(decoder_dir)?;
        let weights =
            mlxcel_core::weights::load_safetensors(decoder_dir.join("weights.safetensors"))?;
        Self::from_weights(config, weights, mlxcel_core::dtype::FLOAT16)
    }

    /// Build from a weight map, running the network in `dtype`.
    fn from_weights(config: DecoderConfig, weights: WeightMap, dtype: i32) -> Result<Self, String> {
        config.validate()?;
        let mut loader = Loader::new(weights, dtype);
        let network = Network::load(&mut loader, &config)?;
        loader.finish()?;
        Ok(Self {
            window: periodic_hann(config.fft_size),
            config,
            network,
            dtype,
        })
    }

    pub fn config(&self) -> &DecoderConfig {
        &self.config
    }

    pub fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    pub fn channels(&self) -> u16 {
        CHANNELS
    }

    /// Samples per latent frame and channel.
    pub fn samples_per_frame(&self) -> usize {
        self.config.samples_per_latent
    }

    /// Decode latents `[frames, latent_channels]` piece by piece, from
    /// `start_sample` (per channel) to the end.
    ///
    /// The pieces are contiguous, and a sample has the same value whatever the
    /// start sample is. A start at the very end yields nothing; a later one, zero
    /// frames and any other latent shape are errors. The iterator ends after the
    /// first error.
    pub fn pieces(&self, latent: &MlxArray, start_sample: usize) -> Result<PcmPieces<'_>, String> {
        let shape = mlxcel_core::array_shape(latent);
        let channels = self.config.latent_channels;
        if shape.len() != 2 || shape[0] < 1 || shape[1] as usize != channels {
            return Err(format!(
                "latents must have shape [frames, {channels}] with at least one frame, got {shape:?}"
            ));
        }
        let chunks = self.config.chunks().plan(shape[0] as usize, start_sample)?;
        let latent = mlxcel_core::astype(latent, self.dtype);
        mlxcel_core::try_eval(&latent).map_err(|e| format!("latents failed to evaluate: {e}"))?;
        Ok(PcmPieces {
            decoder: self,
            latent,
            chunks: Some(chunks),
        })
    }

    /// Decode all samples from `start_sample` on, interleaved.
    pub fn decode(&self, latent: &MlxArray, start_sample: usize) -> Result<Vec<f32>, String> {
        let pieces = self.pieces(latent, start_sample)?;
        let frames = mlxcel_core::array_shape(latent)[0] as usize;
        let samples = frames * self.config.samples_per_latent - start_sample;
        let mut pcm = Vec::new();
        // The length comes from the caller's latents and the checkpoint's
        // config, so a failed reservation must not abort the process.
        pcm.try_reserve_exact(samples * usize::from(CHANNELS))
            .map_err(|e| format!("cannot allocate {samples} output samples per channel: {e}"))?;
        for piece in pieces {
            pcm.extend_from_slice(&piece?.samples);
        }
        Ok(pcm)
    }

    fn decode_chunk(&self, latent: &MlxArray, chunk: OverlapChunk) -> Result<PcmPiece, String> {
        let channels = self.config.latent_channels as i32;
        let (start, end) = (chunk.frames.start as i32, chunk.frames.end as i32);
        let input = mlxcel_core::slice(latent, &[start, 0], &[end, channels]);
        let spectrum = self.network.forward(&input)?;
        let audio = self.synthesize(&spectrum, chunk.frames.len())?;
        // [2, samples] to interleaved [samples, 2].
        let kept = mlxcel_core::slice(
            &audio,
            &[0, chunk.keep.start as i32],
            &[i32::from(CHANNELS), chunk.keep.end as i32],
        );
        let interleaved = mlxcel_core::transpose(&kept);
        let samples = mlxcel_core::utils::try_array_to_vec_f32(&interleaved)
            .map_err(|e| format!("decoder synthesis failed: {e}"))?;
        Ok(PcmPiece {
            start_sample: chunk.start_sample,
            samples,
        })
    }

    /// Spectrum `[2, time, bins, 2]` to f32 audio `[2, frames * samples_per_latent]`.
    fn synthesize(
        &self,
        spectrum: &MlxArray,
        frames: usize,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(spectrum);
        let spectrum = mlxcel_core::astype(spectrum, mlxcel_core::dtype::FLOAT32);
        let part = |index: i32| {
            let part = mlxcel_core::slice_last_dim(&spectrum, index, index + 1);
            let part = mlxcel_core::reshape(&part, &shape[..3]);
            // The network does not predict the Nyquist bin; it is zero.
            mlxcel_core::pad(&part, &[0, 0, 0, 0, 0, 1], 0.0)
        };
        let synthesis = IstftConfig {
            n_fft: self.config.fft_size,
            hop: self.config.hop_size,
            window: &self.window,
            clamp_to_window: false,
        };
        // Centred: the first output sample is the middle of the first frame.
        let start = self.config.fft_size / 2;
        let samples = start..start + frames * self.config.samples_per_latent;
        istft(&part(0), &part(1), &synthesis, samples)
    }
}

/// Iterator over the pieces of a decode, see [`AceMusicDecoder::pieces`].
pub struct PcmPieces<'a> {
    decoder: &'a AceMusicDecoder,
    latent: UniquePtr<MlxArray>,
    /// `None` after an error.
    chunks: Option<OverlapChunks>,
}

impl Iterator for PcmPieces<'_> {
    type Item = Result<PcmPiece, String>;

    fn next(&mut self) -> Option<Self::Item> {
        let chunk = self.chunks.as_mut()?.next()?;
        let piece = self.decoder.decode_chunk(&self.latent, chunk);
        if piece.is_err() {
            self.chunks = None;
        }
        Some(piece)
    }
}

#[cfg(test)]
#[path = "decoder_tests.rs"]
mod decoder_tests;
