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

//! Plan for decoding a long frame sequence in overlapped, bounded chunks.
//!
//! A network with context on both sides of a frame is evaluated on chunks that
//! overlap. Samples near a chunk edge lack context, so half of the overlap is
//! dropped after each chunk but the last, and every chunk continues from the
//! last sample already kept. Samples are cut, never crossfaded, and each output
//! sample comes from exactly one chunk. The last chunk is aligned to the end of
//! the sequence, so it may overlap its predecessor by more than usual; a
//! sequence shorter than a chunk is one shorter chunk.
//!
//! The plan is pure arithmetic and lazy: a caller decodes one chunk per
//! `next()`, so memory is bounded by the chunk and dropping the iterator cancels
//! the rest.
//!
//! Used by: ACE-Music decoder. Qwen3-Omni's `Code2Wav::decode_chunked` keeps its
//! own loop: it gives a chunk left context only, emits chunks of growing input
//! length (300 frames, then 25 + 300) and ends with a short one, which none of
//! the rules above produce.

use std::ops::Range;

/// Geometry of an overlapped decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OverlapChunkConfig {
    /// Frames the network sees at once.
    pub chunk_frames: usize,
    /// Frames shared by two regular neighbours; smaller than `chunk_frames`.
    pub overlap_frames: usize,
    /// Output samples per input frame.
    pub samples_per_frame: usize,
}

/// One chunk to decode and the part of its output to keep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OverlapChunk {
    /// Input frames of the chunk.
    pub frames: Range<usize>,
    /// Samples to keep, relative to the first sample of the chunk's output.
    pub keep: Range<usize>,
    /// Absolute position of the first kept sample.
    pub start_sample: usize,
}

impl OverlapChunkConfig {
    /// Chunks that cover `start_sample..total_frames * samples_per_frame`, in
    /// order. Chunks that end before `start_sample` are skipped, and the grid
    /// does not move with it, so a kept sample never depends on where decoding
    /// started.
    pub(crate) fn plan(
        &self,
        total_frames: usize,
        start_sample: usize,
    ) -> Result<OverlapChunks, String> {
        if self.chunk_frames == 0 || self.samples_per_frame == 0 {
            return Err("chunk_frames and samples_per_frame must be nonzero".to_string());
        }
        if self.overlap_frames >= self.chunk_frames {
            return Err(format!(
                "chunk overlap {} must be smaller than the chunk of {} frames",
                self.overlap_frames, self.chunk_frames
            ));
        }
        let total_samples = total_frames
            .checked_mul(self.samples_per_frame)
            .ok_or_else(|| format!("{total_frames} frames exceed the sample range"))?;
        if start_sample > total_samples {
            return Err(format!(
                "start sample {start_sample} is past the end of {total_samples} samples"
            ));
        }
        let hop = self.chunk_frames - self.overlap_frames;
        // Starts every `hop` frames while a whole chunk fits, then one aligned
        // to the end if frames are left over.
        let last = total_frames.saturating_sub(self.chunk_frames).div_ceil(hop);
        Ok(OverlapChunks {
            config: *self,
            total_frames,
            last,
            next: 0,
            position: start_sample,
        })
    }
}

/// Lazy iterator over the chunks of an [`OverlapChunkConfig::plan`].
#[derive(Debug, Clone)]
pub(crate) struct OverlapChunks {
    config: OverlapChunkConfig,
    total_frames: usize,
    /// Index of the last chunk.
    last: usize,
    next: usize,
    /// First sample not yet covered.
    position: usize,
}

impl Iterator for OverlapChunks {
    type Item = OverlapChunk;

    fn next(&mut self) -> Option<OverlapChunk> {
        let OverlapChunkConfig {
            chunk_frames,
            overlap_frames,
            samples_per_frame,
        } = self.config;
        let hop = chunk_frames - overlap_frames;
        while self.next <= self.last {
            let index = self.next;
            self.next += 1;
            let first = (index * hop).min(self.total_frames.saturating_sub(chunk_frames));
            let frames = first..first.saturating_add(chunk_frames).min(self.total_frames);
            let margin = if index == self.last {
                0
            } else {
                overlap_frames / 2
            };
            let origin = frames.start * samples_per_frame;
            let end = (frames.end - margin) * samples_per_frame;
            if end <= self.position {
                continue;
            }
            let start_sample = self.position;
            self.position = end;
            return Some(OverlapChunk {
                frames,
                keep: start_sample - origin..end - origin,
                start_sample,
            });
        }
        None
    }
}

#[cfg(test)]
#[path = "overlap_chunks_tests.rs"]
mod overlap_chunks_tests;
