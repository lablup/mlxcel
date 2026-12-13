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

//! The vocal language the DiT reads: always one code, `zxx` for lyrics
//! without words.
//!
//! Derived from `dit_language` in ACE-Music's `acemusic/lm/conditions.py`
//! (Apache License 2.0), whose last resort, a language classifier, is replaced
//! by an error that asks for the language. See `NOTICE`.

use std::sync::LazyLock;

use fancy_regex::Regex;

use super::StageError;
use crate::musicgen::python_text::strip;

const INSTRUMENTAL: &str = "zxx";

static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[[^\]]*\]").expect("a valid pattern"));

/// The first comma-separated code of `text`, unless it names no language.
pub(super) fn first_code(text: &str) -> Option<&str> {
    let code = strip(text.split(',').next()?);
    let unnamed = ["", "unknown", "und", "zxx", "None", "none", "null", "N/A"];
    (!unnamed.contains(&code)).then_some(code)
}

/// Lyrics without words are instrumental whatever was asked for; then the
/// request's language wins over the plan's.
pub(super) fn resolve(
    lyrics: &str,
    requested: Option<&str>,
    planned: Option<&str>,
) -> Result<String, StageError> {
    if strip(&TAG.replace_all(lyrics, " ")).is_empty() {
        return Ok(INSTRUMENTAL.to_string());
    }
    requested
        .or_else(|| planned.and_then(first_code))
        .map(str::to_string)
        .ok_or_else(|| {
            StageError::request(
                "vocal_language",
                "the plan names no language for these lyrics; give one, for example `en`",
            )
        })
}
