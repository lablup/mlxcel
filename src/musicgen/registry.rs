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

//! Registry of music-generation families.
//!
//! A new model adds one row to [`FAMILIES`]. Everything in a row but `load`
//! reads small files only and starts no MLX work.
//!
//! Used by: `mlxcel generate-music`, the music worker, and the probe.

use std::ops::RangeInclusive;
use std::path::Path;

use anyhow::{Result, bail};
use serde_json::{Map, Value};

use super::pipeline::{InvalidMusicRequest, MusicGenerationModel, MusicRequest};
use super::probe::detect_music_family_in;
use crate::execution::memory_estimate::MemoryEstimate;

/// What is fixed when a model is loaded. `None` is the family's default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MusicLoadOptions {
    /// Which of the checkpoint's language models to run.
    pub lm_variant: Option<String>,
    /// How often the language model repeats its loop.
    pub loop_depth: Option<usize>,
    /// How the language model drafts tokens ahead, as the family reads it;
    /// `None` is the family's default.
    pub draft: Option<String>,
}

/// What a family accepts in a request.
#[derive(Debug, Clone, PartialEq)]
pub struct MusicLimits {
    /// Characters of the prompt and the lyrics together, without surrounding
    /// white space.
    pub text_characters: usize,
    /// Seconds.
    pub duration: RangeInclusive<f64>,
    pub bpm: RangeInclusive<f64>,
    pub score_bytes: usize,
    pub steps: RangeInclusive<u32>,
}

/// One row of the family table.
pub struct MusicFamily {
    pub name: &'static str,
    /// Whether a checkpoint's root `config.json` is this family's.
    pub matches: fn(&Map<String, Value>) -> bool,
    pub limits: MusicLimits,
    /// Checks beyond `limits`, for a request within them.
    pub check_request: fn(&MusicRequest) -> Result<(), InvalidMusicRequest>,
    /// Check the options and that every file is there; the error names all
    /// missing files.
    pub check_checkpoint: fn(&Path, &MusicLoadOptions) -> Result<()>,
    /// Memory for a song of this many seconds, or of any length.
    pub estimate_memory: fn(&Path, &MusicLoadOptions, Option<f64>) -> Result<MemoryEstimate>,
    /// Build the model on the calling thread.
    pub load: fn(&Path, &MusicLoadOptions) -> Result<Box<dyn MusicGenerationModel>>,
}

/// Families this build can run.
pub static FAMILIES: &[MusicFamily] = &[super::ace_music::FAMILY];

/// Classify the checkpoint at `path`, find its row in `families` and check
/// `options` and the checkpoint's files.
///
/// Starts no MLX work, so a wrong checkpoint fails before the device is
/// initialized.
pub fn resolve_family<'a>(
    path: &Path,
    options: &MusicLoadOptions,
    families: &'a [MusicFamily],
) -> Result<&'a MusicFamily> {
    let Some(family) = detect_music_family_in(path, families) else {
        bail!(
            "no music generation family recognized in {}",
            path.display()
        );
    };
    (family.check_checkpoint)(path, options)?;
    Ok(family)
}

#[cfg(test)]
#[path = "registry_tests.rs"]
mod tests;
