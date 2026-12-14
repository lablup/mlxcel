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

//! The checkpoint's tokenizer and the token ids the stages turn on.

use std::path::Path;

use crate::musicgen::stage_decode::TextCodec;
use crate::tokenizer::{MlxcelTokenizer, load_qwen3_5_tokenizer};

/// How many music codes the model has.
pub(super) const MUSIC_CODES: i32 = 32_768;

/// Token ids looked up in the tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TokenIds {
    /// `<|00000|>`, the first of 32,768 consecutive music tokens.
    pub first_music: i32,
    /// `<|endoftext|>`. The tokens below it are ordinary text.
    pub end_of_text: i32,
    /// What ends the music: `<|endoftext|>` and `<|im_end|>`, ascending.
    pub stops: [i32; 2],
}

impl TokenIds {
    /// Read the ids through `lookup` and check the layout the stages rely on.
    pub(super) fn read(lookup: impl Fn(&str) -> Option<i32>) -> Result<Self, String> {
        let find = |token: &str| {
            lookup(token).ok_or_else(|| format!("the tokenizer has no {token} token"))
        };
        let first_music = find("<|00000|>")?;
        if first_music.checked_add(MUSIC_CODES).is_none() {
            return Err(format!("the music tokens start too high, at {first_music}"));
        }
        for code in 0..MUSIC_CODES {
            let token = format!("<|{code:05}|>");
            if find(&token)? != first_music + code {
                return Err(format!(
                    "the music tokens are not {MUSIC_CODES} consecutive ids: {token} is out of place"
                ));
            }
        }
        let end_of_text = find("<|endoftext|>")?;
        let turn_end = find("<|im_end|>")?;
        if !(0 < end_of_text && end_of_text < turn_end && turn_end < first_music) {
            return Err(format!(
                "unexpected token order: <|endoftext|> {end_of_text}, <|im_end|> {turn_end}, \
                 <|00000|> {first_music}"
            ));
        }
        Ok(Self {
            first_music,
            end_of_text,
            stops: [end_of_text, turn_end],
        })
    }
}

/// The music codes of `tokens`.
pub(super) fn music_codes(tokens: &[i32], first_music: i32) -> Result<Vec<u32>, String> {
    let code = |token: &i32| {
        u32::try_from(token - first_music)
            .ok()
            .filter(|code| *code < MUSIC_CODES as u32)
            .ok_or_else(|| format!("token {token} is not a music token"))
    };
    tokens.iter().map(code).collect()
}

pub(super) struct StageTokenizer {
    inner: MlxcelTokenizer,
    ids: TokenIds,
}

impl StageTokenizer {
    pub(super) fn load(dir: &Path) -> Result<Self, String> {
        let inner = load_qwen3_5_tokenizer(dir).map_err(|error| format!("{error:#}"))?;
        let ids = TokenIds::read(|token| {
            inner
                .token_to_id(token)
                .and_then(|id| i32::try_from(id).ok())
        })?;
        Ok(Self { inner, ids })
    }

    pub(super) fn ids(&self) -> &TokenIds {
        &self.ids
    }
}

impl TextCodec for StageTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
        let ids = self
            .inner
            .encode(text, false)
            .map_err(|error| format!("{error:#}"))?;
        ids.into_iter()
            .map(|id| i32::try_from(id).map_err(|error| error.to_string()))
            .collect()
    }

    fn decode(&self, ids: &[i32]) -> Result<String, String> {
        let ids = ids
            .iter()
            .map(|&id| u32::try_from(id).map_err(|error| error.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        self.inner
            .decode(&ids, false)
            .map_err(|error| format!("{error:#}"))
    }
}
