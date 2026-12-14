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

//! Music generation runtime.
//!
//! What every music model shares: the request and result types, the family
//! trait ([`pipeline`]), the checkpoint probe, the family table
//! ([`registry::FAMILIES`]), request validation with the run function
//! ([`run`]), and the same for a song that is played while it is made
//! ([`streaming`]). A new model adds its module and one row to the table.
//!
//! The surfaces on top are `mlxcel generate-music` and the
//! `POST /v1/audio/music` server route. See `docs/music-generation.md`.

pub mod ace_music;
pub mod pipeline;
pub mod probe;
mod python_text;
pub mod registry;
pub mod run;
mod stage_decode;
mod stage_draft;
pub mod streaming;
#[cfg(test)]
pub(crate) mod testing;
mod yaml_fields;

pub use pipeline::{
    DraftCounts, InvalidMusicRequest, MusicCancelled, MusicControl, MusicError, MusicField,
    MusicGenerationModel, MusicOutput, MusicProgress, MusicRequest, MusicStage,
};
pub use probe::{detect_music_family, music_checkpoint_redirect_error};
pub use registry::{FAMILIES, MusicFamily, MusicLimits, MusicLoadOptions, resolve_family};
pub use run::{GeneratedMusic, run_request, validate_request};
pub use streaming::{MusicPiece, MusicSink, StreamedMusic, stream_request};
