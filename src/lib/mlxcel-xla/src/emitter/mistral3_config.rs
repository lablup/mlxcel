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

//! The Mistral 3 wrapper config (#4282).
//!
//! Ministral 3 and Devstral Small 2 ship as a `mistral3` wrapper whose
//! `text_config` is a `ministral3` decoder, a row of the dense family table.
//! Only the text decoder is read: the Pixtral vision tower and the projector
//! are ignored. This module decides which wrappers are served and which root
//! keys the decoder inherits.

use mlxcel_model_spec::ministral3 as spec;
use serde_json::{Map, Value};

/// Whether `root` is a `mistral3` wrapper around a decoder the emitter serves.
///
/// # Errors
/// When the wrapper has no `text_config`, nests a decoder other than
/// `ministral3`, or is not a causal language model.
pub(super) fn is_wrapper(model_type: Option<&str>, root: &Value) -> Result<bool, String> {
    if model_type != Some("mistral3") {
        return Ok(false);
    }
    let text = root
        .get("text_config")
        .filter(|text| text.is_object())
        .ok_or("mistral3 config.json missing object `text_config`")?;
    let decoder = text.get("model_type").and_then(Value::as_str);
    if decoder != Some("ministral3") {
        return Err(format!(
            "the OpenXLA emitter serves a `mistral3` wrapper over a `ministral3` text \
             decoder only (Ministral 3, Devstral Small 2); this checkpoint has \
             text_config.model_type = {decoder:?}"
        ));
    }
    refuse_non_causal(root)?;
    Ok(true)
}

/// Copy the root keys that describe the decoder into `text`, where it does not
/// carry them itself. The 8B and Devstral wrappers declare their untied head
/// at the root only, and the family default is tied, so without this their
/// stored `lm_head` would be ignored.
pub(super) fn inherit_from_wrapper(
    text: &mut Map<String, Value>,
    root: &Value,
) -> Result<(), String> {
    for key in ["tie_word_embeddings", "quantization", "quantization_config"] {
        if text.get(key).is_none_or(Value::is_null)
            && let Some(value) = root.get(key).filter(|value| !value.is_null())
        {
            text.insert(key.to_string(), value.clone());
        }
    }
    match text.get("tie_word_embeddings") {
        None | Some(Value::Null | Value::Bool(_)) => Ok(()),
        Some(other) => Err(format!(
            "mistral3 `tie_word_embeddings = {other}` must be a boolean"
        )),
    }
}

/// Refuse the bidirectional checkpoints built on the Ministral 3 decoder (the
/// Nemotron embedding and decision models): a causal graph would load them and
/// answer wrongly.
pub(super) fn refuse_non_causal(config: &Value) -> Result<(), String> {
    if config.get("is_causal").and_then(Value::as_bool) == Some(false) {
        return Err(
            "the OpenXLA emitter does not support Ministral 3 `is_causal = false` \
             (a bidirectional embedding or scoring model); serve it on the MLX backend"
                .to_string(),
        );
    }
    if spec::is_nemotron_decision(config) {
        return Err(format!(
            "the OpenXLA emitter does not support the {} architecture (a bidirectional \
             Ministral 3 scorer); serve it on the MLX backend",
            spec::NEMOTRON_DECISION_ARCHITECTURE
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "ministral3_tests.rs"]
mod tests;
