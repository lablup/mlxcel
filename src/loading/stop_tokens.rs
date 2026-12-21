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

//! The family turn-end tokens of the shared stop table
//! (`mlxcel_model_spec::stop_tokens`, #4190), resolved through a checkpoint's
//! tokenizer for [`super::read_eos_token_ids`].

use std::collections::HashMap;
use std::path::Path;

use mlxcel_model_spec::stop_tokens::{family_stop_tokens, resolve_stop_ids};

/// `declared`, then each family stop token of the checkpoint's `model_type`
/// that its tokenizer resolves, without duplicates.
///
/// The family is the top-level `config.json` `model_type`, or
/// `text_config.model_type` when the top-level one has no table entry (a
/// vision-language wrapper). Tokens are looked up among the tokenizer's added
/// tokens: `tokenizer_config.json` `added_tokens_decoder` first, then
/// `tokenizer.json` `added_tokens`. Turn-end tokens are special tokens, so the
/// vocabulary, which is most of `tokenizer.json`, is not read. The tokenizer
/// files are read only for a family that has table entries.
///
/// Used by: [`super::read_eos_token_ids`]
pub(super) fn with_family_stop_ids(model_dir: &Path, declared: Vec<i32>) -> Vec<i32> {
    let Some(model_type) = family_model_type(model_dir) else {
        return declared;
    };
    let added = added_tokens(model_dir);
    resolve_stop_ids(&declared, &model_type, &|text| added.get(text).copied())
}

/// The `model_type` whose stop table applies, or `None` when neither the top
/// level nor `text_config` names a family with table entries.
fn family_model_type(model_dir: &Path) -> Option<String> {
    let content = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
    let config: serde_json::Value = super::parse_model_config(&content).ok()?;
    [Some(&config), config.get("text_config")]
        .into_iter()
        .flatten()
        .filter_map(|object| object.get("model_type")?.as_str())
        .find(|model_type| !family_stop_tokens(model_type).is_empty())
        .map(str::to_owned)
}

/// The tokenizer's added tokens by content. An entry of `added_tokens_decoder`
/// wins over a `tokenizer.json` entry with the same content.
fn added_tokens(model_dir: &Path) -> HashMap<String, i32> {
    // Optional fields: one entry of an unexpected shape must not discard the
    // whole list.
    #[derive(serde::Deserialize)]
    struct AddedToken {
        #[serde(default)]
        id: Option<i64>,
        #[serde(default)]
        content: Option<String>,
    }
    #[derive(serde::Deserialize)]
    struct AddedTokens {
        #[serde(default)]
        added_tokens: Vec<AddedToken>,
    }

    let mut tokens = HashMap::new();
    let tokenizer_config = std::fs::read_to_string(model_dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|content| serde_json::from_str::<serde_json::Value>(&content).ok());
    let decoder = tokenizer_config
        .as_ref()
        .and_then(|config| config.get("added_tokens_decoder")?.as_object());
    for (id, token) in decoder.into_iter().flatten() {
        let content = match token {
            serde_json::Value::String(content) => Some(content.as_str()),
            serde_json::Value::Object(obj) => obj.get("content").and_then(|c| c.as_str()),
            _ => None,
        };
        if let (Some(content), Ok(id)) = (content, id.parse::<i32>())
            && id >= 0
        {
            tokens.entry(content.to_owned()).or_insert(id);
        }
    }
    let tokenizer = std::fs::read_to_string(model_dir.join("tokenizer.json"))
        .ok()
        .and_then(|content| serde_json::from_str::<AddedTokens>(&content).ok());
    for token in tokenizer.map(|t| t.added_tokens).unwrap_or_default() {
        let id = token
            .id
            .and_then(|id| i32::try_from(id).ok())
            .filter(|id| *id >= 0);
        if let (Some(content), Some(id)) = (token.content, id) {
            tokens.entry(content).or_insert(id);
        }
    }
    tokens
}

#[cfg(test)]
#[path = "stop_tokens_tests.rs"]
mod tests;
