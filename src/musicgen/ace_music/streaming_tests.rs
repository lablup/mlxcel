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

//! The window logic over a renderer without weights. The real models are in
//! `real_tests`.

use super::*;

const SAMPLES: usize = 4;

/// One window as the renderer saw it.
#[derive(Debug, PartialEq)]
struct Seen {
    codes: std::ops::Range<u32>,
    /// The codes the locked latents and the redone ones were made from.
    locked: std::ops::Range<u32>,
    redone: std::ops::Range<u32>,
}

fn span(codes: &[u32]) -> std::ops::Range<u32> {
    match codes {
        [] => 0..0,
        [first, ..] => *first..first + codes.len() as u32,
    }
}

/// Latents are the window's codes; every sample is its code.
#[derive(Default)]
struct Echo {
    seen: Vec<Seen>,
    /// Pieces a window is decoded in.
    pieces: usize,
}

impl WindowRenderer for Echo {
    type Latents = Vec<u32>;

    fn format(&self) -> (usize, u32, u16) {
        (SAMPLES, 100, 1)
    }

    fn denoise(
        &mut self,
        input: &WindowInput<'_, Vec<u32>>,
        step: Step<'_>,
    ) -> anyhow::Result<Vec<u32>> {
        step()?;
        assert_eq!(input.condition.caption, "a song");
        let reference = match input.previous {
            Some(latents) => &latents[latents.len() - input.overlap..],
            None => &[],
        };
        assert_eq!(reference.len(), input.overlap);
        // The overlap holds the same frames on both sides.
        assert!(input.codes.starts_with(reference));
        let (locked, redone) = reference.split_at(input.overlap - input.redo);
        self.seen.push(Seen {
            codes: span(input.codes),
            locked: span(locked),
            redone: span(redone),
        });
        Ok(input.codes.to_vec())
    }

    fn decode(
        &mut self,
        latents: &Vec<u32>,
        step: Step<'_>,
        emit: &mut dyn FnMut(PcmPiece) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let samples: Vec<f32> = latents
            .iter()
            .flat_map(|code| [*code as f32; SAMPLES])
            .collect();
        let mut start_sample = 0;
        for piece in samples.chunks(samples.len().div_ceil(self.pieces.max(1))) {
            step()?;
            emit(PcmPiece {
                start_sample,
                samples: piece.to_vec(),
            })?;
            start_sample += piece.len();
        }
        Ok(())
    }
}

fn condition() -> Condition {
    Condition {
        caption: "a song".to_string(),
        lyrics: String::new(),
        duration_seconds: 1.0,
        bpm: None,
        time_signature: None,
        key_scale: None,
        vocal_language: "zxx".to_string(),
    }
}

/// Run a song of `frames` codes that arrive `burst` at a time. `fail` may end
/// it at a callback.
fn run(
    frames: u32,
    burst: usize,
    renderer: &mut Echo,
    control: MusicControl<'_>,
    sink: MusicSink<'_>,
) -> Result<(), MusicError> {
    let codes: Vec<u32> = (0..frames).collect();
    let condition = condition();
    let mut stream = SongStream::new(renderer, sink)?;
    for new in codes.chunks(burst) {
        stream.render(new, &condition, false, control)?;
    }
    stream.finish(&codes, &condition, control)
}

#[test]
fn windows_lock_240_frames_and_redo_16() {
    let mut renderer = Echo::default();
    let mut samples = Vec::new();
    run(1500, 1, &mut renderer, &mut |_| Ok(()), &mut |piece| {
        assert_eq!((piece.sample_rate, piece.channels), (100, 1));
        samples.extend_from_slice(piece.samples);
        Ok(())
    })
    .expect("a song");
    assert_eq!(
        renderer.seen,
        [
            Seen {
                codes: 0..768,
                locked: 0..0,
                redone: 0..0
            },
            Seen {
                codes: 512..1280,
                locked: 512..752,
                redone: 752..768
            },
            Seen {
                codes: 1024..1500,
                locked: 1024..1264,
                redone: 1264..1280
            },
        ]
    );
    // Both sides of every crossfade hold the same value, give or take the
    // rounding of the two weights.
    assert_eq!(samples.len(), 1500 * SAMPLES);
    for (index, sample) in samples.iter().enumerate() {
        assert!((sample - (index / SAMPLES) as f32).abs() < 1e-3, "{index}");
    }
}

#[test]
fn a_song_of_any_length_comes_out_whole() {
    for frames in [2, 255, 768, 769, 1023, 1024, 1025, 1280, 1281, 3000] {
        for burst in [1, 13, 5000] {
            let mut renderer = Echo {
                pieces: 7,
                ..Echo::default()
            };
            let mut samples = 0;
            run(
                frames,
                burst,
                &mut renderer,
                &mut |_| Ok(()),
                &mut |piece| {
                    samples += piece.samples.len();
                    Ok(())
                },
            )
            .expect("a song");
            assert_eq!(samples, frames as usize * SAMPLES, "{frames} by {burst}");
        }
    }
}

#[test]
fn audio_goes_out_before_the_window_is_decoded() {
    let mut renderer = Echo {
        pieces: 8,
        ..Echo::default()
    };
    let (chunks, pieces) = (std::cell::Cell::new(0), std::cell::RefCell::new(Vec::new()));
    run(
        768,
        768,
        &mut renderer,
        &mut |point| {
            if point.stage == DECODER {
                chunks.set(point.index + 1);
            }
            Ok(())
        },
        &mut |piece| {
            pieces
                .borrow_mut()
                .push((chunks.get(), piece.samples.len()));
            Ok(())
        },
    )
    .expect("a song");
    let eighth = 96 * SAMPLES;
    let mut expected: Vec<_> = (1..=5).map(|chunk| (chunk, eighth)).collect();
    // 512 frames are final, and the rest comes when the song has ended.
    expected.extend([(6, 32 * SAMPLES), (8, 256 * SAMPLES)]);
    assert_eq!(*pieces.borrow(), expected);
}

#[test]
fn callbacks_count_on_and_their_errors_end_the_song() {
    let mut points = Vec::new();
    let mut renderer = Echo {
        pieces: 2,
        ..Echo::default()
    };
    let mut note = |point: MusicProgress| {
        points.push((point.stage, point.index));
        Ok(())
    };
    run(1280, 1280, &mut renderer, &mut note, &mut |_| Ok(())).expect("a song");
    assert_eq!(
        points,
        [
            (DIT, 0),
            (DECODER, 0),
            (DECODER, 1),
            (DIT, 1),
            (DECODER, 2),
            (DECODER, 3)
        ]
    );
    for stop in points.clone() {
        let mut last = None;
        let mut control = |point: MusicProgress| {
            last = Some((point.stage, point.index));
            if last == Some(stop) {
                return Err(MusicCancelled);
            }
            Ok(())
        };
        let result = run(1280, 1280, &mut renderer, &mut control, &mut |_| Ok(()));
        assert_eq!(result, Err(MusicCancelled.into()));
        assert_eq!(last, Some(stop));
    }
    // The sink's error keeps its kind.
    for error in [
        MusicError::Failed("full".to_string()),
        MusicCancelled.into(),
    ] {
        let mut sink = |_: MusicPiece<'_>| Err(error.clone());
        let result = run(1280, 1, &mut renderer, &mut |_| Ok(()), &mut sink);
        assert_eq!(result, Err(error.clone()));
    }
}
