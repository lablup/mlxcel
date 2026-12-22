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

//! Music-generation checkpoint probe.
//!
//! These checkpoints are directories of components whose root `config.json`
//! has no `model_type`, so the text classifier cannot place them.

use std::path::Path;

use serde_json::{Map, Value};

use super::registry::{FAMILIES, MusicFamily};

/// The family of the checkpoint at `path`, if it is a music checkpoint.
#[must_use]
pub fn detect_music_family(path: &Path) -> Option<&'static str> {
    detect_music_family_in(path, FAMILIES).map(|family| family.name)
}

/// [`detect_music_family`] against an explicit table.
pub(super) fn detect_music_family_in<'a>(
    path: &Path,
    families: &'a [MusicFamily],
) -> Option<&'a MusicFamily> {
    let text = std::fs::read_to_string(path.join("config.json")).ok()?;
    let text = crate::models::sanitize_config_json(&text);
    let config: Map<String, Value> = serde_json::from_str(&text).ok()?;
    families.iter().find(|family| (family.matches)(&config))
}

/// The error the text paths (`generate`, `serve -m`) return for a music
/// checkpoint instead of the misleading `model_type not found`.
///
/// Used by: model detection and tensor-parallel loading.
#[must_use]
pub fn music_checkpoint_redirect_error(path: &Path) -> Option<anyhow::Error> {
    detect_music_family(path).map(|family| {
        anyhow::anyhow!(
            "music generation checkpoint ({family}): use mlxcel generate-music, or serve it with \
             --music-model"
        )
    })
}

#[cfg(test)]
#[path = "probe_tests.rs"]
mod tests;
