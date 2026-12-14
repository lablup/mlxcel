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

//! The loaded family, and its whole-song mode: the language model's stages, one
//! DiT pass over all music tokens, and the decoder. The streaming mode is in
//! [`super::streaming`].

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use mlxcel_core::attention_budget::AttentionChunkBudget;

use super::checkpoint::Checkpoint;
use super::decoder::AceMusicDecoder;
use super::dit::{AceMusicDit, DEFAULT_STEPS, LatentMode, LatentRequest};
use super::stages::{AceMusicLm, Song, SongRequest, SongStage, StageError};
use super::streaming::{ModelRenderer, stream_song};
use crate::musicgen::pipeline::{
    InvalidMusicRequest, MusicCancelled, MusicControl, MusicError, MusicField,
    MusicGenerationModel, MusicOutput, MusicProgress, MusicRequest, MusicStage,
};
use crate::musicgen::registry::MusicLoadOptions;
use crate::musicgen::streaming::{MusicSink, StreamedMusic};

pub(super) const DIT: &str = "dit";
pub(super) const DECODER: &str = "decoder";
/// Score-matrix budget of the DiT's attention, in MiB. A 600 s song peaks at
/// 9.8 GiB with it and at 15.4 GiB with Metal's default of 256, at the same
/// speed and with the same samples.
pub(super) const DIT_ATTENTION_MIB: usize = 64;

pub(super) fn stage_name(stage: SongStage) -> &'static str {
    match stage {
        SongStage::Plan => "plan",
        SongStage::Score => "score",
        SongStage::Music => "music",
    }
}

pub(super) fn song_request(request: &MusicRequest) -> SongRequest {
    SongRequest {
        caption: request.prompt.clone(),
        lyrics: request.lyrics.clone(),
        use_abc: request.use_score,
        score: request.score.clone(),
        duration: request.duration,
        bpm: request.bpm,
        key_scale: request.key.clone(),
        time_signature: request.time_signature.clone(),
        vocal_language: request.language.clone(),
        seed: request.seed,
    }
}

/// A stage error under the names of [`MusicRequest`].
pub(super) fn music_error(error: StageError) -> MusicError {
    match error {
        StageError::Request { field, reason } => {
            let field = match field {
                "lyrics" => MusicField::Lyrics,
                "score" => MusicField::Score,
                "duration" => MusicField::Duration,
                "bpm" => MusicField::Bpm,
                "key_scale" => MusicField::Key,
                "time_signature" => MusicField::TimeSignature,
                "vocal_language" => MusicField::Language,
                _ => MusicField::Prompt,
            };
            InvalidMusicRequest::new(field, reason).into()
        }
        StageError::Cancelled => MusicCancelled.into(),
        error => MusicError::Failed(error.to_string()),
    }
}

/// What ended the DiT or the decoder: a callback's error, or its own.
pub(super) fn render_error(error: anyhow::Error) -> MusicError {
    error
        .downcast::<MusicCancelled>()
        .map(MusicError::from)
        .or_else(|error| error.downcast::<MusicError>())
        .unwrap_or_else(|error| MusicError::Failed(format!("{error:#}")))
}

/// The language model's part of the report.
pub(super) fn written_stages(song: &Song) -> Vec<MusicStage> {
    song.stages
        .iter()
        .map(|report| MusicStage {
            name: stage_name(report.stage),
            count: report.tokens,
            unit: "tokens",
            elapsed: report.elapsed,
            drafts: report.drafts,
        })
        .collect()
}

pub(super) fn check_request(request: &MusicRequest) -> Result<(), InvalidMusicRequest> {
    match song_request(request).check().map_err(music_error) {
        Err(MusicError::Invalid(invalid)) => Err(invalid),
        // The check runs no model, so there is nothing else to fail.
        _ => Ok(()),
    }
}

pub(super) fn load(
    root: &Path,
    options: &MusicLoadOptions,
) -> Result<Box<dyn MusicGenerationModel>> {
    let checkpoint = Checkpoint::open(root, options)?;
    let precision = checkpoint.precision()?;
    let mut lm = AceMusicLm::load(&checkpoint.lm, options.loop_depth)?;
    if let Some((dir, draft)) = &checkpoint.drafter
        && let Err(error) = lm.load_drafter(dir, draft)
    {
        // As for the config, only a drafter that was asked for has to load.
        if options.draft.is_some() {
            return Err(error.into());
        }
        tracing::warn!("ACE-Music runs without drafting: {error}");
    }
    let dit = AceMusicDit::load(&checkpoint.dit, precision)?;
    let decoder = AceMusicDecoder::load(&checkpoint.decoder)
        .map_err(anyhow::Error::msg)
        .context("failed to load the ACE-Music decoder")?;
    Ok(Box::new(AceMusic { lm, dit, decoder }))
}

struct AceMusic {
    lm: AceMusicLm,
    dit: AceMusicDit,
    decoder: AceMusicDecoder,
}

impl AceMusic {
    /// One DiT pass over the song and the decoding of its latents.
    fn render(
        &self,
        song: &Song,
        request: &MusicRequest,
        control: MusicControl<'_>,
        stages: &mut Vec<MusicStage>,
    ) -> Result<Vec<f32>> {
        let started = Instant::now();
        let budget = AttentionChunkBudget::mib(DIT_ATTENTION_MIB);
        let encoded = self.dit.encode_condition(&song.condition)?;
        let mut latent_request = LatentRequest::new(LatentMode::WholeSong, request.seed);
        latent_request.steps = request.steps.unwrap_or(DEFAULT_STEPS);
        let mut evaluations = 0;
        let latents = self
            .dit
            .generate(&song.codes, &encoded, &latent_request, |_| {
                control(MusicProgress {
                    stage: DIT,
                    index: evaluations,
                })?;
                evaluations += 1;
                Ok(())
            })?;
        drop((encoded, budget));
        // The buffers of a long song's pass are gigabytes the decoder cannot
        // reuse.
        mlxcel_core::clear_memory_cache();
        stages.push(MusicStage {
            name: DIT,
            count: evaluations,
            unit: "evaluations",
            elapsed: started.elapsed(),
            drafts: None,
        });

        let started = Instant::now();
        let length = song.codes.len()
            * self.decoder.samples_per_frame()
            * usize::from(self.decoder.channels());
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(length)
            .with_context(|| format!("cannot hold {length} samples"))?;
        let mut pieces = self
            .decoder
            .pieces(&latents, 0)
            .map_err(anyhow::Error::msg)?;
        let mut chunks = 0;
        while samples.len() < length {
            control(MusicProgress {
                stage: DECODER,
                index: chunks,
            })?;
            let piece = pieces
                .next()
                .with_context(|| format!("the decoder stopped at sample {}", samples.len()))?
                .map_err(anyhow::Error::msg)?;
            samples.extend_from_slice(&piece.samples);
            chunks += 1;
        }
        stages.push(MusicStage {
            name: DECODER,
            count: chunks,
            unit: "chunks",
            elapsed: started.elapsed(),
            drafts: None,
        });
        Ok(samples)
    }
}

impl MusicGenerationModel for AceMusic {
    fn generate(
        &mut self,
        request: &MusicRequest,
        control: MusicControl<'_>,
    ) -> Result<MusicOutput, MusicError> {
        let song = self
            .lm
            .write_song(&song_request(request), |point| {
                control(MusicProgress {
                    stage: stage_name(point.stage),
                    index: point.tokens,
                })
                .map_err(|MusicCancelled| StageError::Cancelled)
            })
            .map_err(music_error)?;
        let mut stages = written_stages(&song);
        let samples = self
            .render(&song, request, control, &mut stages)
            .map_err(render_error)?;
        Ok(MusicOutput {
            samples,
            sample_rate: self.decoder.sample_rate(),
            channels: self.decoder.channels(),
            plan: song.plan,
            score: song.score,
            tokens: song.codes,
            stages,
            warnings: song.warnings,
        })
    }

    fn stream(
        &mut self,
        request: &MusicRequest,
        control: MusicControl<'_>,
        sink: MusicSink<'_>,
    ) -> Result<StreamedMusic, MusicError> {
        let mut renderer = ModelRenderer::new(&self.dit, &self.decoder, request);
        stream_song(&mut self.lm, &mut renderer, request, control, sink)
    }
}

#[cfg(test)]
#[path = "real_tests.rs"]
mod real_tests;
#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
