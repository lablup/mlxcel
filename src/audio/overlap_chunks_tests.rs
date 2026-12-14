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

use super::{OverlapChunk, OverlapChunkConfig};

const CONFIG: OverlapChunkConfig = OverlapChunkConfig {
    chunk_frames: 128,
    overlap_frames: 32,
    samples_per_frame: 1920,
};

/// Check that the chunks cover `start..total` exactly once, in order, inside
/// their own frames and, at a cut, at least half an overlap from its edges.
fn check(config: OverlapChunkConfig, total: usize, start: usize) -> Vec<OverlapChunk> {
    let chunks: Vec<_> = config.plan(total, start).unwrap().collect();
    let spf = config.samples_per_frame;
    let margin = config.overlap_frames / 2 * spf;
    let mut position = start;
    for (i, chunk) in chunks.iter().enumerate() {
        let origin = chunk.frames.start * spf;
        assert_eq!(chunk.frames.len(), config.chunk_frames.min(total));
        assert!(chunk.frames.end <= total);
        assert_eq!(chunk.start_sample, position, "gap or repeat before {i}");
        assert_eq!(origin + chunk.keep.start, position);
        assert!(chunk.keep.start < chunk.keep.end);
        assert!(chunk.keep.end <= chunk.frames.len() * spf);
        if i > 0 {
            assert!(chunk.keep.start >= margin, "chunk {i} starts in its margin");
        }
        if i + 1 < chunks.len() {
            assert_eq!(chunk.keep.end, chunk.frames.len() * spf - margin);
        }
        position = origin + chunk.keep.end;
    }
    assert_eq!(position, total * spf);
    chunks
}

#[test]
fn covers_every_length_exactly_once() {
    for total in [
        1, 127, 128, 129, 223, 224, 225, 319, 320, 321, 500, 750, 15_000,
    ] {
        check(CONFIG, total, 0);
    }
    // Every length over several chunk boundaries, for even and odd overlaps.
    for (chunk_frames, overlap_frames) in [(8, 2), (8, 3), (8, 7), (5, 0), (1, 0)] {
        let config = OverlapChunkConfig {
            chunk_frames,
            overlap_frames,
            samples_per_frame: 3,
        };
        for total in 1..40 {
            for start in 0..total * 3 {
                check(config, total, start);
            }
        }
    }
}

#[test]
fn uses_the_documented_grid() {
    let starts = |total: usize| -> Vec<usize> {
        check(CONFIG, total, 0)
            .iter()
            .map(|c| c.frames.start)
            .collect()
    };
    assert_eq!(starts(1), [0]);
    assert_eq!(starts(128), [0]);
    assert_eq!(starts(129), [0, 1]);
    assert_eq!(starts(224), [0, 96]);
    assert_eq!(starts(225), [0, 96, 97]);
    assert_eq!(starts(500), [0, 96, 192, 288, 372]);
    // The end-aligned chunk continues from the last kept sample.
    let chunks = check(CONFIG, 129, 0);
    assert_eq!(chunks[0].keep, 0..112 * 1920);
    assert_eq!(chunks[1].keep, 111 * 1920..128 * 1920);
}

/// The plan written out as an eager loop over the list of chunk starts, the way
/// the reference implementation states it.
fn eager_plan(config: OverlapChunkConfig, total: usize, start: usize) -> Vec<OverlapChunk> {
    let (chunk, spf) = (config.chunk_frames, config.samples_per_frame);
    let mut starts: Vec<usize> = (0..(total + 1).saturating_sub(chunk))
        .step_by(chunk - config.overlap_frames)
        .collect();
    if starts.last().is_none_or(|last| last + chunk != total) {
        starts.push(total.saturating_sub(chunk));
    }
    let mut position = start;
    let mut plan = Vec::new();
    for (index, &first) in starts.iter().enumerate() {
        let frames = first..total.min(first + chunk);
        let mut end = frames.end * spf;
        if index + 1 < starts.len() {
            end -= config.overlap_frames / 2 * spf;
        }
        if end > position {
            plan.push(OverlapChunk {
                keep: position - first * spf..end - first * spf,
                start_sample: position,
                frames,
            });
            position = end;
        }
    }
    plan
}

#[test]
fn equals_the_eager_plan_for_every_small_geometry() {
    for chunk_frames in 1..10 {
        for overlap_frames in 0..chunk_frames {
            let config = OverlapChunkConfig {
                chunk_frames,
                overlap_frames,
                samples_per_frame: 2,
            };
            for total in 1..40 {
                for start in 0..=total * 2 {
                    let plan: Vec<_> = config.plan(total, start).unwrap().collect();
                    let want = eager_plan(config, total, start);
                    assert_eq!(plan, want, "{config:?} total {total} start {start}");
                }
            }
        }
    }
    for total in 1..1000 {
        let plan: Vec<_> = CONFIG.plan(total, 0).unwrap().collect();
        assert_eq!(plan, eager_plan(CONFIG, total, 0), "total {total}");
    }
}

#[test]
fn a_start_sample_keeps_the_grid_and_skips_finished_chunks() {
    let full = check(CONFIG, 500, 0);
    let boundary = full[0].keep.end;
    for start in [
        1,
        100 * 1920,
        // Around the first cut, inside the margin on both sides of it.
        boundary - 1,
        boundary,
        boundary + 1,
        127 * 1920,
        400 * 1920 + 7,
        500 * 1920 - 1,
    ] {
        let chunks = check(CONFIG, 500, start);
        // What is left is a suffix of the full plan; only the first chunk of it
        // is entered later.
        let suffix = &full[full.len() - chunks.len()..];
        assert_eq!(chunks[0].frames, suffix[0].frames);
        assert_eq!(chunks[0].keep.end, suffix[0].keep.end);
        assert_eq!(chunks[1..], suffix[1..]);
    }
    assert_eq!(check(CONFIG, 500, boundary - 1).len(), full.len());
    assert_eq!(check(CONFIG, 500, boundary).len(), full.len() - 1);
}

#[test]
fn the_end_is_empty_and_past_it_is_an_error() {
    assert_eq!(CONFIG.plan(129, 129 * 1920).unwrap().count(), 0);
    assert!(CONFIG.plan(129, 129 * 1920 + 1).is_err());
    assert_eq!(CONFIG.plan(0, 0).unwrap().count(), 0);
    assert!(CONFIG.plan(0, 1).is_err());
}

#[test]
fn invalid_geometry_is_an_error() {
    for (chunk_frames, overlap_frames, samples_per_frame) in
        [(0, 0, 1), (8, 8, 1), (8, 9, 1), (8, 2, 0)]
    {
        let config = OverlapChunkConfig {
            chunk_frames,
            overlap_frames,
            samples_per_frame,
        };
        assert!(config.plan(10, 0).is_err(), "{config:?}");
    }
    assert!(CONFIG.plan(usize::MAX, 0).is_err());
}
