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

//! The language model's prompt, byte for byte as ACE-Music writes it.
//!
//! Derived from `prepare_user_prompt` and `build_chat_prompt` in ACE-Music's
//! `acemusic/lm/contract.py` (Apache License 2.0). See `NOTICE`.

use std::sync::LazyLock;

use fancy_regex::Regex;

use crate::musicgen::python_text::{split_lines, strip};

/// The user block is cut to this many characters.
const USER_CHARACTERS: usize = 4096;

/// A line of section tags only: `[Verse]`, `[*]`, `[00:12] [Intro]`.
static TAGS_ONLY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\A(?:\[[^\]]+\][\s\x1c-\x1f]*)+\z").expect("a valid pattern"));

/// The caption and lyrics as the model reads them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct UserPrompt(String);

impl UserPrompt {
    /// `caption` and `lyrics` as the request holds them, already stripped.
    pub(super) fn new(caption: &str, lyrics: &str) -> Self {
        let lyrics = lyrics.replace("\r\n", "\n").replace('\r', "\n");
        let lines: Vec<&str> = split_lines(&lyrics).into_iter().map(strip).collect();
        let lyrics = if is_instrumental(&lines) {
            "[Instrumental]".to_string()
        } else {
            lines.join("\n")
        };
        let block = format!("# Caption\n{caption}\n\n# Lyric\n{lyrics}\n");
        Self(block.chars().take(USER_CHARACTERS).collect())
    }

    /// The whole chat prompt. The checkpoint's chat template is not used: it
    /// adds an empty think block.
    pub(super) fn chat(&self, use_abc: bool) -> String {
        format!(
            "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given \
             conditions:<|im_end|>\n<|im_start|>user\n{}\n\n# Reference\nnone\nuse_abc: {use_abc}\
             <|im_end|>\n<|im_start|>assistant\n",
            self.0
        )
    }
}

/// Whether stripped lyric lines hold nothing to sing.
fn is_instrumental(lines: &[&str]) -> bool {
    lines
        .iter()
        .all(|line| line.is_empty() || TAGS_ONLY.is_match(line).unwrap_or(false))
}
