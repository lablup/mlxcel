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

// Portions of this file are derived from tokenization_qwen4.py in
// Qwen/Qwen4-35B-A3B
// (https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenization_qwen4.py),
// Copyright 2026 the Qwen team, Alibaba Group, licensed under the Apache
// License, Version 2.0. See the top-level NOTICE file for the attribution
// carried forward under Apache-2.0 Section 4(d).

//! The Qwen4 (`qwen4_moe`) tiktoken vocabulary (issue #3770).
//!
//! Qwen4 checkpoints such as `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` ship only
//! `tiktoken.model` plus the remote-code `Qwen4Tokenizer`, which mlxcel does
//! not run. The reference builds a `tiktoken.Encoding` from the rank file,
//! the pattern below, and a 276-slot control block above the ranks; encoding
//! is one plain `tiktoken` call with no chunking. Only the format is
//! reimplemented here.

use std::collections::HashSet;
use std::path::Path;

/// `Qwen4Tokenizer.pat_str`, verbatim (alternatives joined in the order the
/// reference lists them).
///
/// It differs from the HunYuan pattern in two places: letter runs take
/// combining marks (`[\p{L}\p{M}]+`), and the punctuation run excludes them
/// (`[^\s\p{L}\p{M}\p{N}]`), so a mark stays with the letter before it.
pub(super) const QWEN4_PAT: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Control slots Qwen4 reserves above the BPE ranks
/// (`Qwen4Tokenizer.num_reserved_special_tokens`): 248044 ranks plus 276
/// slots is the declared `vocab_size` of 248320.
pub(super) const QWEN4_RESERVED_CONTROL_TOKENS: u32 = 276;

/// `model_type` values whose `tiktoken.model` is a Qwen4 vocabulary. The
/// same list gates the server's data-segment encoding.
const QWEN4_MODEL_TYPES: [&str; 2] = ["qwen4_moe", "qwen4_moe_text"];

/// The reference tokenizer class `tokenizer_config.json` names.
const QWEN4_TOKENIZER_CLASS: &str = "Qwen4Tokenizer";

/// Whether `model_path` holds a Qwen4 tiktoken vocabulary.
///
/// True for a `qwen4_moe` / `qwen4_moe_text` checkpoint that ships
/// `tiktoken.model`, and for any directory whose `tokenizer_config.json`
/// names `Qwen4Tokenizer` in `tokenizer_class` or `auto_map.AutoTokenizer`
/// (a conversion that rewrote `model_type` still carries the class).
pub(super) fn declares_qwen4_vocabulary(model_path: &Path) -> bool {
    let model_type = crate::tokenizer::read_config_model_type(model_path);
    if model_type
        .as_deref()
        .is_some_and(|model_type| QWEN4_MODEL_TYPES.contains(&model_type))
        && model_path.join("tiktoken.model").exists()
    {
        return true;
    }
    let Some(config) = read_tokenizer_config(model_path) else {
        return false;
    };
    if config.get("tokenizer_class").and_then(|v| v.as_str()) == Some(QWEN4_TOKENIZER_CLASS) {
        return true;
    }
    config
        .get("auto_map")
        .and_then(|v| v.get("AutoTokenizer"))
        .is_some_and(|entry| {
            let names: Vec<&str> = match entry {
                serde_json::Value::String(name) => vec![name.as_str()],
                serde_json::Value::Array(items) => {
                    items.iter().filter_map(|v| v.as_str()).collect()
                }
                _ => Vec::new(),
            };
            names.iter().any(|name| {
                name.rsplit('.')
                    .next()
                    .is_some_and(|class| class == QWEN4_TOKENIZER_CLASS)
            })
        })
}

/// Ids `added_tokens_decoder` marks `special: false`.
///
/// The reference builds every slot as a control token regardless of the
/// flag, so encoding is unaffected. Decoding with `skip_special_tokens` is
/// not: Hugging Face drops only the special ones, so the FIM and repo tokens
/// (`<|fim_prefix|>` .. `<|file_sep|>`) stay in the text.
pub(super) fn nonspecial_control_ids(model_path: &Path) -> HashSet<u32> {
    let Some(config) = read_tokenizer_config(model_path) else {
        return HashSet::new();
    };
    let Some(decoder) = config
        .get("added_tokens_decoder")
        .and_then(|v| v.as_object())
    else {
        return HashSet::new();
    };
    decoder
        .iter()
        .filter(|(_, entry)| entry.get("special").and_then(|v| v.as_bool()) == Some(false))
        .filter_map(|(id, _)| id.parse::<u32>().ok())
        .collect()
}

fn read_tokenizer_config(model_path: &Path) -> Option<serde_json::Value> {
    let content = std::fs::read_to_string(model_path.join("tokenizer_config.json")).ok()?;
    serde_json::from_str(&content).ok()
}

#[cfg(test)]
#[path = "tiktoken_qwen4_tests.rs"]
mod tests;
