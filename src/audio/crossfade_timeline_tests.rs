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

//! The fixed-mode tests of ACE-Music's `src/tests/test_timeline.py`, and
//! properties over random arrival, piece sizes and lengths.

use mlxcel_core::utils::splitmix64;

use super::*;

const SAMPLES: usize = 1920;

fn config(samples_per_frame: usize, channels: usize) -> CrossfadeConfig {
    CrossfadeConfig {
        window_frames: 768,
        hop_frames: 512,
        samples_per_frame,
        channels,
    }
}

fn timeline(samples_per_frame: usize, channels: usize) -> CrossfadeTimeline {
    CrossfadeTimeline::new(config(samples_per_frame, channels)).expect("a timeline")
}

fn window(
    timeline: &mut CrossfadeTimeline,
    available: usize,
    closed: bool,
) -> Option<TimelineWindow> {
    timeline.next_window(available, closed).expect("complete")
}

#[test]
fn windows_keep_their_hop_and_the_last_one_is_shorter() {
    let mut flow = timeline(SAMPLES, 2);
    assert_eq!(window(&mut flow, 0, false), None);
    assert_eq!(window(&mut flow, 767, false), None);
    let mut position = 0;
    for (available, closed, frames, overlap) in [
        (768, false, 0..768, 0),
        (1280, false, 512..1280, 256),
        (1301, true, 1024..1301, 256),
    ] {
        let next = window(&mut flow, available, closed).expect("a window");
        assert_eq!((next.frames.clone(), next.overlap), (frames, overlap));
        assert_eq!(next.last, closed);
        assert_eq!(flow.published(), position);
        let pcm = vec![1.0; next.frames.len() * SAMPLES * 2];
        position += flow.accept(position, pcm).expect("fits").len() / 2;
        assert_eq!(flow.published(), position);
        assert_eq!(window(&mut flow, available, closed), None);
    }
    assert_eq!(position, 1301 * SAMPLES);
    assert!(flow.finish().expect("complete").is_empty());
}

#[test]
fn a_closed_source_that_is_ahead_still_gets_whole_windows() {
    let mut flow = timeline(1, 1);
    let mut seen = Vec::new();
    while let Some(next) = window(&mut flow, 1500, true) {
        let start = flow.published();
        flow.accept(start, vec![0.0; next.frames.len()])
            .expect("fits");
        seen.push((next.frames, next.last));
    }
    assert_eq!(
        seen,
        [(0..768, false), (512..1280, false), (1024..1500, true)]
    );
}

#[test]
fn the_crossfade_covers_the_whole_overlap() {
    let mut flow = timeline(SAMPLES, 2);
    window(&mut flow, 768, false).expect("a window");
    let first = flow
        .accept(0, vec![0.0; 768 * SAMPLES * 2])
        .expect("the first window");
    assert_eq!(first.len(), 512 * SAMPLES * 2);

    let next = window(&mut flow, 900, true).expect("a window");
    let start = flow.published();
    assert_eq!(start, 512 * SAMPLES);
    let pcm = vec![1.0; next.frames.len() * SAMPLES * 2];
    let second = flow.accept(start, pcm).expect("the last window");
    let length = 256 * SAMPLES;
    for (index, pair) in second.chunks_exact(2).enumerate() {
        // What `np.linspace(0, 1, length, dtype=np.float32)` holds.
        let expected = if index < length - 1 {
            (index as f64 * (1.0 / (length - 1) as f64)) as f32
        } else {
            1.0
        };
        assert_eq!(pair, [expected; 2], "{index}");
    }
    assert_eq!(flow.published(), 900 * SAMPLES);
}

#[test]
fn a_song_that_ends_on_a_window_gives_its_tail_at_the_end() {
    let mut flow = timeline(SAMPLES, 1);
    window(&mut flow, 768, false).expect("a window");
    let first = flow.accept(0, vec![0.5; 768 * SAMPLES]).expect("fits");
    assert_eq!(first.len(), 512 * SAMPLES);
    assert_eq!(window(&mut flow, 768, true), None);
    let tail = flow.finish().expect("complete");
    assert_eq!(tail, vec![0.5; 256 * SAMPLES]);
    assert_eq!(flow.published(), 768 * SAMPLES);

    // The end was known in time: nothing is left for `finish`.
    let mut flow = timeline(SAMPLES, 1);
    assert!(window(&mut flow, 768, true).expect("a window").last);
    let whole = flow.accept(0, vec![0.5; 768 * SAMPLES]).expect("fits");
    assert_eq!(whole.len(), 768 * SAMPLES);
    assert!(flow.finish().expect("complete").is_empty());
}

#[test]
fn the_weights_are_those_of_linspace() {
    assert_eq!(
        [fade_in(0, 1), fade_in(0, 2), fade_in(1, 2)],
        [0.0, 0.0, 1.0]
    );
    let five: Vec<_> = (0..5).map(|index| fade_in(index, 5)).collect();
    assert_eq!(five, [0.0, 0.25, 0.5, 0.75, 1.0]);
}

#[test]
fn pieces_out_of_place_are_errors() {
    let mut flow = timeline(2, 2);
    assert!(flow.accept(0, vec![0.0; 2]).is_err(), "no window");
    window(&mut flow, 768, false).expect("a window");
    let length = 768 * 2 * 2;
    assert!(flow.accept(1, vec![0.0; 2]).is_err(), "a gap");
    assert!(flow.accept(0, vec![]).is_err(), "nothing");
    assert!(flow.accept(0, vec![0.0; 3]).is_err(), "half a sample");
    assert!(flow.accept(0, vec![0.0; length + 2]).is_err(), "too long");
    assert!(flow.next_window(2000, false).is_err(), "still open");
    assert!(flow.finish().is_err(), "still open");
    // None of them changed anything.
    let out = flow.accept(0, vec![0.0; length - 2]).expect("a piece");
    assert_eq!(out.len(), 512 * 2 * 2);
    assert!(flow.accept(0, vec![0.0; 2]).is_err(), "a repeat");
    flow.accept(768 * 2 - 1, vec![0.0; 2]).expect("the rest");
    assert!(flow.finish().is_ok());
}

#[test]
fn a_geometry_without_sense_is_refused() {
    let good = config(1920, 2);
    for bad in [
        CrossfadeConfig {
            hop_frames: 0,
            ..good
        },
        CrossfadeConfig {
            samples_per_frame: 0,
            ..good
        },
        CrossfadeConfig {
            channels: 0,
            ..good
        },
        CrossfadeConfig {
            hop_frames: 769,
            ..good
        },
        CrossfadeConfig {
            samples_per_frame: usize::MAX / 2,
            ..good
        },
    ] {
        assert!(CrossfadeTimeline::new(bad).is_err(), "{bad:?}");
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, bound: usize) -> usize {
        self.0 = self.0.wrapping_add(1);
        (splitmix64(self.0) % bound as u64) as usize
    }
}

/// What a renderer makes of window `index` at an absolute value position.
fn rendered(index: usize, position: usize) -> f32 {
    (splitmix64((index as u64) << 40 | position as u64) >> 44) as f32 / 524_288.0 - 1.0
}

/// The value a whole-window crossfade gives at `position`: every value lies in
/// one window, or in the overlap of two.
fn expected(config: CrossfadeConfig, frames: usize, position: usize) -> f32 {
    let scale = config.samples_per_frame * config.channels;
    let overlap = config.window_frames - config.hop_frames;
    let last = frames
        .saturating_sub(config.window_frames)
        .div_ceil(config.hop_frames);
    let frame = position / scale;
    let index = (frame / config.hop_frames).min(last);
    let inside = frame - index * config.hop_frames;
    if index == 0 || inside >= overlap {
        return rendered(index, position);
    }
    let length = overlap * config.samples_per_frame;
    let sample = (position - index * config.hop_frames * scale) / config.channels;
    let weight = if sample + 1 == length {
        1.0
    } else {
        (sample as f64 * (1.0 / (length - 1) as f64)) as f32
    };
    (1.0 - weight) * rendered(index - 1, position) + weight * rendered(index, position)
}

/// Run a song whose frames arrive at random, in pieces of random length, and
/// compare every value given out.
fn check(config: CrossfadeConfig, frames: usize, random: &mut Random) {
    let scale = config.samples_per_frame * config.channels;
    let mut flow = CrossfadeTimeline::new(config).expect("a timeline");
    let (mut available, mut closed) = (0, false);
    let (mut windows, mut position) = (0, 0);
    let mut take = |out: Vec<f32>| {
        for value in out {
            assert_eq!(
                value.to_bits(),
                expected(config, frames, position).to_bits(),
                "value {position} of {frames} frames, {config:?}"
            );
            position += 1;
        }
        position
    };
    // Some sources bring a frame at a time, some the song at once.
    let burst = [1, 7, 300, 20_000][random.below(4)];
    loop {
        if let Some(next) = flow.next_window(available, closed).expect("complete") {
            let range = next.frames.start * scale..next.frames.end * scale;
            assert_eq!(flow.published() * config.channels, range.start);
            let longest =
                [1 + range.len() / 900, range.len() / 5 + 1, range.len()][random.below(3)];
            let mut at = range.start;
            while at < range.end {
                let length =
                    (1 + random.below(longest.div_ceil(config.channels))) * config.channels;
                let end = (at + length).min(range.end);
                let piece = (at..end).map(|value| rendered(windows, value)).collect();
                let out = flow.accept(at / config.channels, piece).expect("fits");
                assert_eq!(take(out), flow.published() * config.channels);
                at = end;
            }
            windows += 1;
        } else if closed {
            break;
        } else {
            available = (available + 1 + random.below(burst)).min(frames);
            // The end may become known with the last frame or after it.
            closed = available == frames && random.below(2) == 0;
        }
    }
    let total = take(flow.finish().expect("complete"));
    assert_eq!(total, frames * scale);
    assert_eq!(flow.published(), frames * config.samples_per_frame);
}

#[test]
fn every_sample_comes_out_once_whatever_the_arrival() {
    let mut random = Random(3943);
    for frames in [2, 3, 255, 256, 257, 767, 768, 769, 1279, 1280, 1281, 15_000] {
        check(config(1, 2), frames, &mut random);
    }
    for _ in 0..60 {
        let frames = 2 + random.below(14_999);
        check(
            config(1 + random.below(3), 1 + random.below(2)),
            frames,
            &mut random,
        );
    }
    // Other geometries, from half a window of overlap to none.
    for hop_frames in [5, 7, 10] {
        for frames in 2..40 {
            let config = CrossfadeConfig {
                window_frames: 10,
                hop_frames,
                samples_per_frame: 2,
                channels: 1,
            };
            check(config, frames, &mut random);
        }
    }
}

#[test]
fn a_song_at_full_rate_has_1920_samples_a_frame() {
    let mut random = Random(1920);
    for frames in [2, 768, 1301, 2 + random.below(1_500)] {
        check(config(SAMPLES, 2), frames, &mut random);
    }
    check(config(SAMPLES, 1), 15_000, &mut random);
}
