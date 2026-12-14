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

//! ACE-Music V1 Flash: what is specific to this checkpoint (config, tensor
//! names, constants, prompts) around shared components.
//!
//! [`FAMILY`] is how the rest of mlxcel reaches it.

mod checkpoint;
pub mod condition;
pub mod decoder;
pub mod dit;
mod memory;
mod model;
pub mod stages;
mod streaming;

use crate::musicgen::registry::{MusicFamily, MusicLimits};

/// The value of `model` in the root `config.json`.
const MODEL: &str = "ace-music-v1-flash";
/// Core passes of the language model, as the checkpoint supports them.
const LOOP_DEPTHS: std::ops::RangeInclusive<usize> = 1..=3;

/// ACE-Music in the family table.
pub(super) const FAMILY: MusicFamily = MusicFamily {
    name: "ace_music",
    matches: |config| config.get("model").and_then(serde_json::Value::as_str) == Some(MODEL),
    limits: MusicLimits {
        text_characters: 4096,
        duration: stages::MIN_DURATION_SECONDS..=stages::MAX_DURATION_SECONDS,
        bpm: stages::BPM,
        score_bytes: stages::MAX_SCORE_BYTES,
        // The solver takes up to 1,000; past 100 a song only takes longer.
        steps: 1..=100,
    },
    check_request: model::check_request,
    check_checkpoint: |root, options| checkpoint::Checkpoint::open(root, options).map(drop),
    estimate_memory: memory::estimate,
    load: model::load,
};
