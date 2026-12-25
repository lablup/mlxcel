// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Bounded reads of the JSON files beside a checkpoint's weights that the
//! stop-token and sampling-default readers continue without (issue #4451).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, PoisonError};

use mlxcel_core::weights::read_regular_file_bounded;

/// Largest `tokenizer.json` read for its `added_tokens`. The file carries the
/// whole vocabulary (33 MB for Gemma 3n), so the 16 MiB limit of the config
/// files does not fit it.
pub(super) const MAX_TOKENIZER_JSON_BYTES: u64 = 256 * 1024 * 1024;

/// The content of an optional file, or `None` to continue without it.
///
/// A missing file is normal and silent. One that exists but is refused (over
/// `limit`, not a regular file, unreadable, not UTF-8) is reported with one
/// warning per path and process: a load reads the same file several times.
///
/// Used by: [`super::read_generation_config_defaults`],
///          [`super::read_eos_token_ids`], `super::tokenizer_json_added_tokens`
///          and the family lookup in `super::stop_tokens`
pub(super) fn read_sidecar(path: &Path, limit: u64) -> Option<String> {
    static REPORTED: LazyLock<Mutex<HashSet<PathBuf>>> = LazyLock::new(Mutex::default);

    match read_regular_file_bounded(path, limit) {
        Ok(content) => Some(content),
        Err(error) => {
            if path.exists()
                && REPORTED
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(path.to_path_buf())
            {
                // The error names the file and, when it is too large, the
                // limit. Escaped, so a path cannot forge a log line.
                tracing::warn!("{}; continuing without this file", error.escape_debug());
            }
            None
        }
    }
}

#[cfg(test)]
#[path = "sidecar_tests.rs"]
mod tests;
