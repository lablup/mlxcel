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

//! Qwen 3.5's pre-tokenizer as transformers builds it.
//!
//! `Qwen3_5Tokenizer` takes the vocabulary from `tokenizer.json` but splits
//! text with a pattern of its own, whose letter runs include combining marks.
//! The pattern in the published `tokenizer.json` does not, so Thai or Hindi
//! text gets other ids when that file is used as it is.

use std::path::Path;

use anyhow::{Result, bail};
use tokenizers::SplitDelimiterBehavior;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};

use super::tiktoken::QWEN4_PAT;
use super::{MlxcelTokenizer, load_tokenizer};

/// [`load_tokenizer`] with the split transformers gives `Qwen3_5Tokenizer`.
///
/// Used by: ACE-Music song stages
pub(crate) fn load_qwen3_5_tokenizer(dir: &Path) -> Result<MlxcelTokenizer> {
    let MlxcelTokenizer::HuggingFace(mut tokenizer) = load_tokenizer(dir)? else {
        bail!("a Qwen 3.5 tokenizer needs a tokenizer.json");
    };
    let split = Split::new(
        SplitPattern::Regex(QWEN4_PAT.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|error| anyhow::anyhow!("cannot build the Qwen 3.5 split: {error}"))?;
    let bytes = ByteLevel::new(false, true, false);
    tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), bytes.into()])));
    Ok(MlxcelTokenizer::HuggingFace(tokenizer))
}

#[cfg(test)]
#[path = "qwen3_5_tests.rs"]
mod tests;
