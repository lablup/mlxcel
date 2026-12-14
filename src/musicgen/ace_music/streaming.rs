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

//! The streaming mode: windows of music tokens become audio while the language
//! model writes on.
//!
//! One thread does everything. Ahead of each evaluation the language model
//! shows the tokens it has, and whenever they fill a window it waits until the
//! DiT and the decoder are done with it. The tokens cannot change through this:
//! every draw takes its random numbers from the seed and the token's position.
//!
//! A window is [`WINDOW_FRAMES`] tokens and starts [`CONTEXT_FRAMES`] before
//! the end of the last one. The DiT gets the last latents of that overlap: all
//! but [`REDO_FRAMES`] of them are locked. The audio is crossfaded over the
//! whole overlap by [`CrossfadeTimeline`]. Every window starts from the song's
//! seed.
//!
//! Follows `render_ready` and `render_window` in ACE-Music's
//! `acemusic/pipeline.py` with `fixed_window`, at commit d51f48d9 (Apache
//! License 2.0). See `NOTICE`.

use std::time::{Duration, Instant};

use anyhow::Context as _;
use mlxcel_core::attention_budget::AttentionChunkBudget;
use mlxcel_core::{MlxArray, UniquePtr};

use super::condition::Condition;
use super::decoder::{AceMusicDecoder, PcmPiece};
use super::dit::{
    AceMusicDit, DEFAULT_STEPS, EncodedCondition, LATENT_CHANNELS, LatentMode, LatentRequest,
    WINDOW_FRAMES,
};
use super::model::{
    DECODER, DIT, DIT_ATTENTION_MIB, music_error, render_error, song_request, stage_name,
    written_stages,
};
use super::stages::{AceMusicLm, MusicSoFar, SongStage, StageError};
use crate::audio::crossfade_timeline::{CrossfadeConfig, CrossfadeTimeline};
use crate::musicgen::pipeline::{
    MusicCancelled, MusicControl, MusicError, MusicProgress, MusicRequest, MusicStage,
};
use crate::musicgen::streaming::{MusicPiece, MusicSink, StreamedMusic};

/// Frames two neighbouring windows share.
const CONTEXT_FRAMES: usize = 256;
/// The last of them, which the DiT may still change.
const REDO_FRAMES: usize = 16;

/// Called before every evaluation; an error ends the song.
type Step<'a> = &'a mut dyn FnMut() -> Result<(), MusicCancelled>;

/// What the DiT reads for one window.
pub(super) struct WindowInput<'a, L> {
    pub codes: &'a [u32],
    pub condition: &'a Condition,
    /// The last window's latents; their last `overlap` frames are the first
    /// ones of this window.
    pub previous: Option<&'a L>,
    pub overlap: usize,
    /// How many of the overlap's last frames may change.
    pub redo: usize,
}

/// Turns windows of tokens into audio.
pub(super) trait WindowRenderer {
    /// One latent frame per token.
    type Latents;

    /// Samples per token and channel, sample rate and channels.
    fn format(&self) -> (usize, u32, u16);

    fn denoise(
        &mut self,
        input: &WindowInput<'_, Self::Latents>,
        step: Step<'_>,
    ) -> anyhow::Result<Self::Latents>;

    /// Give the audio of `latents` to `emit`, in order and from the start.
    fn decode(
        &mut self,
        latents: &Self::Latents,
        step: Step<'_>,
        emit: &mut dyn FnMut(PcmPiece) -> anyhow::Result<()>,
    ) -> anyhow::Result<()>;
}

/// The real models, for one song.
pub(super) struct ModelRenderer<'a> {
    dit: &'a AceMusicDit,
    decoder: &'a AceMusicDecoder,
    steps: u32,
    seed: u64,
    /// The condition after the text encoders, which run once per song.
    encoded: Option<EncodedCondition>,
}

impl<'a> ModelRenderer<'a> {
    pub(super) fn new(
        dit: &'a AceMusicDit,
        decoder: &'a AceMusicDecoder,
        request: &MusicRequest,
    ) -> Self {
        Self {
            dit,
            decoder,
            steps: request.steps.unwrap_or(DEFAULT_STEPS),
            seed: request.seed,
            encoded: None,
        }
    }
}

/// How many frames `latents` hold.
fn rows(latents: &MlxArray) -> i32 {
    mlxcel_core::array_shape(latents)[0]
}

impl WindowRenderer for ModelRenderer<'_> {
    type Latents = UniquePtr<MlxArray>;

    fn format(&self) -> (usize, u32, u16) {
        let decoder = self.decoder;
        (
            decoder.samples_per_frame(),
            decoder.sample_rate(),
            decoder.channels(),
        )
    }

    fn denoise(
        &mut self,
        input: &WindowInput<'_, Self::Latents>,
        step: Step<'_>,
    ) -> anyhow::Result<Self::Latents> {
        // Not around the language model, which has the backend's default.
        let budget = AttentionChunkBudget::mib(DIT_ATTENTION_MIB);
        let encoded = match self.encoded.take() {
            Some(encoded) => encoded,
            None => self.dit.encode_condition(input.condition)?,
        };
        let encoded = self.encoded.insert(encoded);
        let reference = input.previous.map(|latents| {
            let end = rows(latents);
            let start = end - input.overlap as i32;
            mlxcel_core::slice(latents, &[start, 0], &[end, LATENT_CHANNELS])
        });
        let mode = LatentMode::Window {
            reference: reference.as_deref(),
            redo: input.redo,
        };
        let mut request = LatentRequest::new(mode, self.seed);
        request.steps = self.steps;
        let latents = self
            .dit
            .generate(input.codes, encoded, &request, |_| Ok(step()?))?;
        drop(budget);
        mlxcel_core::clear_memory_cache();
        Ok(latents)
    }

    fn decode(
        &mut self,
        latents: &Self::Latents,
        step: Step<'_>,
        emit: &mut dyn FnMut(PcmPiece) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let decoder = self.decoder;
        let end = rows(latents) as usize * decoder.samples_per_frame();
        let mut pieces = decoder.pieces(latents, 0).map_err(anyhow::Error::msg)?;
        let mut at = 0;
        while at < end {
            step()?;
            let piece = pieces
                .next()
                .with_context(|| format!("the decoder stopped at sample {at} of a window"))?
                .map_err(anyhow::Error::msg)?;
            at += piece.samples.len() / usize::from(decoder.channels());
            emit(piece)?;
        }
        mlxcel_core::clear_memory_cache();
        Ok(())
    }
}

/// What one of the two audio models has done.
#[derive(Default)]
struct Work {
    count: usize,
    elapsed: Duration,
}

/// Where finished audio goes.
struct Output<'a> {
    sink: MusicSink<'a>,
    sample_rate: u32,
    channels: u16,
    /// Time in which the sink had the thread, such as to wait for a client.
    elapsed: Duration,
}

impl Output<'_> {
    fn publish(&mut self, samples: &[f32]) -> Result<(), MusicError> {
        if samples.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        let result = (self.sink)(MusicPiece {
            samples,
            sample_rate: self.sample_rate,
            channels: self.channels,
        });
        self.elapsed += started.elapsed();
        result
    }
}

/// A song on its way from tokens to the sink.
struct SongStream<'a, R: WindowRenderer> {
    renderer: &'a mut R,
    samples_per_frame: usize,
    output: Output<'a>,
    timeline: CrossfadeTimeline,
    codes: Vec<u32>,
    /// Of the newest window.
    latents: Option<R::Latents>,
    dit: Work,
    decoder: Work,
}

impl<'a, R: WindowRenderer> SongStream<'a, R> {
    fn new(renderer: &'a mut R, sink: MusicSink<'a>) -> Result<Self, MusicError> {
        let (samples_per_frame, sample_rate, channels) = renderer.format();
        let timeline = CrossfadeTimeline::new(CrossfadeConfig {
            window_frames: WINDOW_FRAMES,
            hop_frames: WINDOW_FRAMES - CONTEXT_FRAMES,
            samples_per_frame,
            channels: usize::from(channels),
        })
        .map_err(MusicError::Failed)?;
        Ok(Self {
            renderer,
            samples_per_frame,
            output: Output {
                sink,
                sample_rate,
                channels,
                elapsed: Duration::ZERO,
            },
            timeline,
            codes: Vec::new(),
            latents: None,
            dit: Work::default(),
            decoder: Work::default(),
        })
    }

    /// Take the tokens written since the last call and render what they fill.
    fn follow(
        &mut self,
        music: &MusicSoFar<'_>,
        control: MusicControl<'_>,
    ) -> Result<(), MusicError> {
        let new = music.codes_from(self.codes.len()).map_err(music_error)?;
        self.render(&new, music.condition, false, control)
    }

    /// Render the rest of the finished song `codes`.
    fn finish(
        &mut self,
        codes: &[u32],
        condition: &Condition,
        control: MusicControl<'_>,
    ) -> Result<(), MusicError> {
        let new = codes.get(self.codes.len()..).unwrap_or_default();
        self.render(new, condition, true, control)?;
        let tail = self.timeline.finish().map_err(MusicError::Failed)?;
        self.output.publish(&tail)
    }

    /// Add `new` codes and render every window they fill; `closed` when the
    /// song has no more.
    fn render(
        &mut self,
        new: &[u32],
        condition: &Condition,
        closed: bool,
        control: MusicControl<'_>,
    ) -> Result<(), MusicError> {
        self.codes.extend_from_slice(new);
        while let Some(window) = self
            .timeline
            .next_window(self.codes.len(), closed)
            .map_err(MusicError::Failed)?
        {
            let started = Instant::now();
            let previous = self.latents.take();
            let input = WindowInput {
                codes: &self.codes[window.frames.clone()],
                condition,
                previous: previous.as_ref(),
                overlap: window.overlap,
                redo: REDO_FRAMES.min(window.overlap),
            };
            let count = &mut self.dit.count;
            let latents = self
                .renderer
                .denoise(&input, &mut || advance(control, DIT, count))
                .map_err(render_error)?;
            let denoised = started.elapsed();
            self.dit.elapsed += denoised;

            let in_sink = self.output.elapsed;
            self.decode(&latents, window.frames.start, control)
                .map_err(render_error)?;
            let decoded = started.elapsed() - denoised - (self.output.elapsed - in_sink);
            self.decoder.elapsed += decoded;
            tracing::debug!(
                target: "mlxcel::audio",
                frames = ?window.frames, last = window.last, dit = ?denoised, decoder = ?decoded,
                published = self.timeline.published(), "ACE-Music window done"
            );
            self.latents = Some(latents);
        }
        Ok(())
    }

    /// Decode a window that starts at `first_frame` and publish what is final.
    fn decode(
        &mut self,
        latents: &R::Latents,
        first_frame: usize,
        control: MusicControl<'_>,
    ) -> anyhow::Result<()> {
        let first_sample = first_frame * self.samples_per_frame;
        let (timeline, output) = (&mut self.timeline, &mut self.output);
        let count = &mut self.decoder.count;
        self.renderer.decode(
            latents,
            &mut || advance(control, DECODER, count),
            &mut |piece| {
                let ready = timeline
                    .accept(first_sample + piece.start_sample, piece.samples)
                    .map_err(anyhow::Error::msg)?;
                Ok(output.publish(&ready)?)
            },
        )
    }
}

/// Ask `control` before evaluation `count` of `stage`, then count it.
fn advance(
    control: &mut dyn FnMut(MusicProgress) -> Result<(), MusicCancelled>,
    stage: &'static str,
    count: &mut usize,
) -> Result<(), MusicCancelled> {
    control(MusicProgress {
        stage,
        index: *count,
    })?;
    *count += 1;
    Ok(())
}

/// Write the song with `lm` and render it meanwhile.
pub(super) fn stream_song(
    lm: &mut AceMusicLm,
    renderer: &mut impl WindowRenderer,
    request: &MusicRequest,
    control: MusicControl<'_>,
    sink: MusicSink<'_>,
) -> Result<StreamedMusic, MusicError> {
    let mut stream = SongStream::new(renderer, sink)?;
    let mut failure = None;
    let mut rendering = Duration::ZERO;
    let song = lm.write_song(&song_request(request), |point| {
        control(MusicProgress {
            stage: stage_name(point.stage),
            index: point.tokens,
        })
        .map_err(|MusicCancelled| StageError::Cancelled)?;
        let Some(music) = point.music else {
            return Ok(());
        };
        let started = Instant::now();
        let result = stream.follow(&music, control);
        rendering += started.elapsed();
        // A stage error has no room for this one, and only has to end the song.
        result.map_err(|error| {
            failure = Some(error);
            StageError::Cancelled
        })
    });
    let song = song.map_err(|error| failure.unwrap_or_else(|| music_error(error)))?;
    tracing::debug!(
        target: "mlxcel::audio",
        tokens = song.codes.len(), published = stream.timeline.published(),
        "ACE-Music tokens complete"
    );
    stream.finish(&song.codes, &song.condition, control)?;

    let mut stages = written_stages(&song);
    for stage in &mut stages {
        if stage.name == stage_name(SongStage::Music) {
            stage.elapsed = stage.elapsed.saturating_sub(rendering);
        }
    }
    let audio = [
        (DIT, stream.dit, "evaluations"),
        (DECODER, stream.decoder, "chunks"),
    ];
    stages.extend(audio.map(|(name, work, unit)| MusicStage {
        name,
        count: work.count,
        unit,
        elapsed: work.elapsed,
        drafts: None,
    }));
    Ok(StreamedMusic {
        plan: song.plan,
        score: song.score,
        tokens: song.codes,
        stages,
        warnings: song.warnings,
    })
}

#[cfg(test)]
#[path = "streaming_real_tests.rs"]
mod real_tests;
#[cfg(test)]
#[path = "streaming_tests.rs"]
mod tests;
