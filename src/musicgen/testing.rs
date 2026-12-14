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

//! A stub music family for tests, so the shared code and the server run
//! without a real model.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, bail};

use super::pipeline::{
    InvalidMusicRequest, MusicControl, MusicError, MusicField, MusicGenerationModel, MusicOutput,
    MusicProgress, MusicRequest, MusicStage,
};
use super::registry::{MusicFamily, MusicLimits, MusicLoadOptions};
use super::streaming::{MusicPiece, MusicSink, StreamedMusic};

/// Evaluations of the stub's one stage.
pub(crate) const EVALUATIONS: usize = 4;

/// Writes `seed` as its first token and a loud ramp as its audio. It counts
/// the evaluations it began.
#[derive(Default)]
pub(crate) struct StubModel {
    pub evaluations: Arc<AtomicUsize>,
    /// Called inside each evaluation.
    pub during: Option<Box<dyn FnMut(usize)>>,
    /// Replaces the audio.
    pub samples: Option<Vec<f32>>,
}

impl MusicGenerationModel for StubModel {
    fn generate(
        &mut self,
        request: &MusicRequest,
        control: MusicControl<'_>,
    ) -> Result<MusicOutput, MusicError> {
        for index in 0..EVALUATIONS {
            control(MusicProgress {
                stage: "write",
                index,
            })?;
            self.evaluations.fetch_add(1, Ordering::SeqCst);
            if let Some(during) = &mut self.during {
                during(index);
            }
        }
        if request.prompt == "late" {
            let reason = "known only now".to_string();
            return Err(InvalidMusicRequest::new(MusicField::Language, reason).into());
        }
        if request.prompt == "broken" {
            return Err(MusicError::Failed("the stub broke".to_string()));
        }
        Ok(MusicOutput {
            samples: self
                .samples
                .clone()
                .unwrap_or_else(|| vec![0.0, -2.0, 1.0, 0.5]),
            sample_rate: 48_000,
            channels: 2,
            plan: format!("plan for {}", request.prompt),
            score: request.use_score.then(|| "X:1".to_string()),
            tokens: vec![request.seed as u32, 7],
            stages: vec![MusicStage {
                name: "write",
                count: EVALUATIONS,
                unit: "steps",
                elapsed: std::time::Duration::from_millis(1),
                drafts: None,
            }],
            warnings: Vec::new(),
        })
    }

    /// The same audio, one sample per channel at a time. The prompt `breaks`
    /// fails after the first.
    fn stream(
        &mut self,
        request: &MusicRequest,
        control: MusicControl<'_>,
        sink: MusicSink<'_>,
    ) -> Result<StreamedMusic, MusicError> {
        let song = self.generate(request, control)?;
        for (index, samples) in song.samples.chunks(usize::from(song.channels)).enumerate() {
            if index == 1 && request.prompt == "breaks" {
                return Err(MusicError::Failed("the stub broke".to_string()));
            }
            sink(MusicPiece {
                samples,
                sample_rate: song.sample_rate,
                channels: song.channels,
            })?;
        }
        Ok(StreamedMusic {
            plan: song.plan,
            score: song.score,
            tokens: song.tokens,
            stages: song.stages,
            warnings: song.warnings,
        })
    }
}

fn check_checkpoint(root: &Path, options: &MusicLoadOptions) -> Result<()> {
    if options.loop_depth == Some(0) {
        bail!("the stub has no depth 0");
    }
    if !root.join("weights").is_file() {
        bail!("missing: weights");
    }
    Ok(())
}

/// A family with other limits than any real one.
pub(crate) const STUB: MusicFamily = MusicFamily {
    name: "stub",
    matches: |config| config.contains_key("stub"),
    limits: MusicLimits {
        text_characters: 20,
        duration: 1.0..=9.0,
        bpm: 10.0..=20.0,
        score_bytes: 8,
        steps: 2..=3,
    },
    check_request: |request| match request.key.as_deref() {
        Some("H") => Err(InvalidMusicRequest::new(MusicField::Key, "no such key")),
        _ => Ok(()),
    },
    check_checkpoint,
    estimate_memory: |_, _, _| bail!("the stub has no estimate"),
    load: |_, _| Ok(Box::new(StubModel::default())),
};

/// A checkpoint directory of the stub family.
pub(crate) fn stub_checkpoint() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("a directory");
    std::fs::write(dir.path().join("config.json"), r#"{"stub": 1}"#).expect("write");
    std::fs::write(dir.path().join("weights"), "").expect("write");
    dir
}
