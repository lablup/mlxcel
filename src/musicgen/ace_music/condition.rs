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

//! The text condition of the ACE-Music DiT: two prompts and their token ids.
//!
//! Port of `format_condition` in `acemusic/lm/conditions.py` of
//! ACE-Music-V1-Flash (commit d51f48d9).

use std::path::Path;

use anyhow::{Context, Result, bail};
use tokenizers::Tokenizer;

const INSTRUCTION: &str = "Generate audio semantic tokens based on the given conditions:";
const END_OF_TEXT: &str = "<|endoftext|>";
/// Written for a field without a value.
const NOT_AVAILABLE: &str = "N/A";
/// Token limits of the two prompts; a longer prompt is cut at the end.
pub const CAPTION_TOKEN_LIMIT: usize = 512;
pub const LYRICS_TOKEN_LIMIT: usize = 2048;

/// What a song should sound like.
#[derive(Debug, Clone, PartialEq)]
pub struct Condition {
    pub caption: String,
    /// Empty for an instrumental.
    pub lyrics: String,
    /// Planned length in seconds, rounded up to a whole second in the prompt.
    pub duration_seconds: f64,
    /// Optional fields as they should read in the prompt. `None`, an empty
    /// string, `-1`, `None`, `none`, `null` and `N/A` all mean "not given".
    pub bpm: Option<String>,
    pub time_signature: Option<String>,
    pub key_scale: Option<String>,
    /// Language code of the lyrics, already resolved: `zxx` for an
    /// instrumental, never empty.
    pub vocal_language: String,
}

/// The two prompts the text encoders read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConditionTexts {
    pub caption: String,
    pub lyrics: String,
}

fn field(value: Option<&str>) -> &str {
    match value.map_or("", str::trim) {
        "" | "-1" | "None" | "none" | "null" => NOT_AVAILABLE,
        text => text,
    }
}

impl Condition {
    /// Check the values and write both prompts.
    pub fn format(&self) -> Result<ConditionTexts> {
        let duration = self.duration_seconds;
        if !duration.is_finite() || duration <= 0.0 {
            bail!("duration_seconds must be finite and positive, got {duration}");
        }
        if self.vocal_language.trim().is_empty() {
            bail!(
                "vocal_language must be a language code, got {:?}; use \"zxx\" for an instrumental",
                self.vocal_language
            );
        }
        let time_signature = field(self.time_signature.as_deref()).replace("time signature", "");
        let time_signature = match time_signature.trim() {
            "" => NOT_AVAILABLE,
            text => text,
        };
        let bpm = field(self.bpm.as_deref());
        let key_scale = field(self.key_scale.as_deref());
        let seconds = duration.ceil();
        let Self {
            caption,
            lyrics,
            vocal_language,
            ..
        } = self;
        Ok(ConditionTexts {
            caption: format!(
                "# Instruction\n{INSTRUCTION}\n\n# Caption\n{caption}\n\n# Metas\n\
                 - bpm: {bpm}\n- timesignature: {time_signature}\n- keyscale: {key_scale}\n\
                 - duration: {seconds} seconds\n{END_OF_TEXT}\n"
            ),
            lyrics: format!("# Languages\n{vocal_language}\n\n# Lyric\n{lyrics}{END_OF_TEXT}\n"),
        })
    }
}

/// Token ids of a [`ConditionTexts`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConditionIds {
    pub caption: Vec<i32>,
    pub lyrics: Vec<i32>,
}

/// The tokenizer shared by both text encoders.
pub struct ConditionTokenizer(Tokenizer);

impl ConditionTokenizer {
    /// Read `<dir>/tokenizer.json`.
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .with_context(|| format!("failed to load {}", path.display()))?;
        Ok(Self::new(tokenizer))
    }

    /// Wrap a tokenizer, ignoring any truncation or padding it declares: the
    /// two prompts have their own limits.
    #[must_use]
    pub fn new(mut tokenizer: Tokenizer) -> Self {
        // `with_truncation(None)` cannot fail: only a `Some` config is checked.
        let _ = tokenizer.with_truncation(None);
        tokenizer.with_padding(None);
        Self(tokenizer)
    }

    #[cfg(test)]
    pub(super) fn save(&self, path: &Path) {
        self.0.save(path, false).expect("write tokenizer.json");
    }

    pub fn encode(&self, texts: &ConditionTexts) -> Result<ConditionIds> {
        Ok(ConditionIds {
            caption: self.encode_one(&texts.caption, CAPTION_TOKEN_LIMIT)?,
            lyrics: self.encode_one(&texts.lyrics, LYRICS_TOKEN_LIMIT)?,
        })
    }

    fn encode_one(&self, text: &str, limit: usize) -> Result<Vec<i32>> {
        let encoding = self
            .0
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("failed to tokenize the condition: {e}"))?;
        let ids = encoding.get_ids();
        ids[..ids.len().min(limit)]
            .iter()
            .map(|&id| i32::try_from(id).context("token id does not fit in i32"))
            .collect()
    }
}

#[cfg(test)]
#[path = "condition_tests.rs"]
mod tests;
