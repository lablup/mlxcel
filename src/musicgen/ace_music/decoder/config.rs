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

//! `decoder/config.json` and the fixed layout of the network.

use std::path::Path;

use serde::Deserialize;

use crate::audio::overlap_chunks::OverlapChunkConfig;

/// Output sample rate. `config.json` does not state it; 25 latent frames per
/// second times 1,920 samples give 48 kHz.
pub const SAMPLE_RATE: u32 = 48_000;
/// Output channels: the two halves of the split channel axis.
pub const CHANNELS: u16 = 2;

/// Frequency bins the bottleneck output is folded into.
pub(super) const BASE_BINS: usize = 8;
/// Channels after the fold, in units of `width`.
pub(super) const BASE_CHANNELS: usize = 8;

/// Largest chunk accepted from a config. Peak memory is proportional to the
/// chunk; the released value is 128.
const MAX_CHUNK_FRAMES: usize = 1024;
/// Largest value accepted for the sizes that shape a tensor.
const MAX_DIMENSION: usize = 1 << 16;

/// Stride and output channels (in units of `width`) of one upsampling block.
#[derive(Debug, Clone, Copy)]
pub(super) struct BlockSpec {
    pub time_stride: usize,
    pub frequency_stride: usize,
    pub channels: usize,
}

const fn block(time_stride: usize, frequency_stride: usize, channels: usize) -> BlockSpec {
    BlockSpec {
        time_stride,
        frequency_stride,
        channels,
    }
}

/// The block before the channels split into the left and right stream.
pub(super) const PRE_SPLIT: BlockSpec = block(1, 1, 16);
/// The blocks the two streams share.
pub(super) const STREAM_BLOCKS: [BlockSpec; 7] = [
    block(2, 2, 8),
    block(2, 2, 4),
    block(1, 2, 4),
    block(1, 2, 4),
    block(1, 4, 2),
    block(1, 2, 2),
    block(1, 2, 1),
];

/// Parsed `decoder/config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct DecoderConfig {
    /// Base channel count.
    pub width: usize,
    /// Channels of a latent frame.
    pub latent_channels: usize,
    pub fft_size: usize,
    pub hop_size: usize,
    /// Output samples per latent frame and channel.
    pub samples_per_latent: usize,
    /// Latent frames decoded at once.
    pub chunk_frames: usize,
    /// Latent frames shared by neighbouring chunks.
    pub chunk_overlap: usize,
}

impl DecoderConfig {
    /// Read and validate `config.json` in `decoder_dir`.
    pub fn load(decoder_dir: &Path) -> Result<Self, String> {
        let path = decoder_dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let text = crate::models::sanitize_config_json(&text);
        let config: Self = serde_json::from_str(&text)
            .map_err(|e| format!("invalid decoder config {}: {e}", path.display()))?;
        config
            .validate()
            .map_err(|e| format!("invalid decoder config {}: {e}", path.display()))?;
        Ok(config)
    }

    /// Reject values the fixed network layout cannot produce or that would size
    /// an unreasonable allocation.
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("width", self.width),
            ("latent_channels", self.latent_channels),
            ("fft_size", self.fft_size),
            ("hop_size", self.hop_size),
            ("samples_per_latent", self.samples_per_latent),
        ] {
            if value == 0 || value > MAX_DIMENSION {
                return Err(format!("{name} is {value}, expected 1..={MAX_DIMENSION}"));
            }
        }
        if self.chunk_frames == 0 || self.chunk_frames > MAX_CHUNK_FRAMES {
            return Err(format!(
                "chunk_frames is {}, expected 1..={MAX_CHUNK_FRAMES}",
                self.chunk_frames
            ));
        }
        if self.chunk_overlap >= self.chunk_frames {
            return Err(format!(
                "chunk_overlap {} must be smaller than chunk_frames {}",
                self.chunk_overlap, self.chunk_frames
            ));
        }
        let (mut spectra, mut bins) = (PRE_SPLIT.time_stride, BASE_BINS);
        for spec in STREAM_BLOCKS {
            spectra *= spec.time_stride;
            bins *= spec.frequency_stride;
        }
        if self.fft_size != 2 * bins {
            return Err(format!(
                "fft_size is {}, but the network predicts {bins} bins",
                self.fft_size
            ));
        }
        if self.hop_size * spectra != self.samples_per_latent {
            return Err(format!(
                "samples_per_latent {} must be {spectra} spectrum frames of hop_size {}",
                self.samples_per_latent, self.hop_size
            ));
        }
        // The output starts in the middle of the first spectrum frame and is one
        // hop per frame long, so a larger hop would end past the last frame.
        if self.hop_size > self.fft_size / 2 {
            return Err(format!(
                "hop_size is {}, expected at most half of fft_size {}",
                self.hop_size, self.fft_size
            ));
        }
        Ok(())
    }

    /// The chunk grid of a long decode.
    pub(super) fn chunks(&self) -> OverlapChunkConfig {
        OverlapChunkConfig {
            chunk_frames: self.chunk_frames,
            overlap_frames: self.chunk_overlap,
            samples_per_frame: self.samples_per_latent,
        }
    }
}
