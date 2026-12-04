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

//! Data-versus-scaffold tokenization for Qwen4 (`qwen4_moe`) chat prompts
//! (issue #3767).
//!
//! The Qwen4 reference tokenizer does not tokenize a rendered prompt string.
//! It tokenizes a list of segments, each either protocol scaffolding (control
//! tokens recognized) or data (ordinary text, where a `<think>` or
//! `<|im_end|>` a user typed is just characters). The checkpoint's
//! `README-tokenizer.md`
//! (<https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md>)
//! states that tokenizing the compatibility template's output "does not
//! reproduce the Qwen tokenizer's token IDs" in those cases: a literal
//! `<think>` in a user message must come out as ` <`, `think`, `>`, not as the
//! control token 248068.
//!
//! The Jinja template stays the renderer here, so `reasoning_effort`,
//! `enable_thinking` and `preserve_thinking` reach it unchanged and its
//! `raise_exception` refusals still fail the request. What this module adds
//! is the data boundary: the text of every message (content text parts and
//! reasoning) is wrapped in two sentinel characters before the render, the
//! rendered string is split on them, and the pieces are encoded the way the
//! reference encodes its segments, the wrapped text with no added-vocabulary
//! matching and everything else with control tokens recognized.
//!
//! The path is taken only when some message text actually spells a control
//! token; for every other request the two encodings of the message text
//! agree and the ordinary tokenize-the-string path runs untouched.
//!
//! Not reproduced: the reference also draws segment boundaries inside the
//! template's own scaffolding (around each tool schema line, and around a
//! historical tool call's body). Those stay tokenized as rendered.

use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result};
use serde_json::Value;

use crate::tokenizer::MlxcelTokenizer;

/// Opens a data span. A Unicode noncharacter, reserved for internal use.
const DATA_OPEN: char = '\u{FDD0}';
/// Closes a data span.
const DATA_CLOSE: char = '\u{FDD1}';

/// `model_type` values whose prompts are tokenized by segment.
const SEGMENTED_MODEL_TYPES: [&str; 2] = ["qwen4_moe", "qwen4_moe_text"];

/// Whether the checkpoint in `model_dir` is one whose reference tokenizer
/// encodes message text as data.
pub(crate) fn model_uses_data_segments(model_dir: &std::path::Path) -> bool {
    crate::tokenizer::read_config_model_type(model_dir)
        .is_some_and(|model_type| SEGMENTED_MODEL_TYPES.contains(&model_type.as_str()))
}

/// One piece of a rendered prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Segment<'a> {
    pub(crate) text: &'a str,
    /// Message text: encoded with no added-vocabulary matching.
    pub(crate) data: bool,
}

/// Encodes a marked render the way the Qwen4 reference encodes its segments.
pub(crate) struct Qwen4SegmentEncoder {
    tokenizer: Arc<MlxcelTokenizer>,
    /// Every added-vocabulary spelling, longest first.
    control_spellings: Vec<String>,
    /// The same tokenizer with its added vocabulary removed, built on first
    /// use: it is a second copy of a large vocabulary, and most requests
    /// never need it.
    plain: OnceLock<Option<tokenizers::Tokenizer>>,
}

impl Qwen4SegmentEncoder {
    /// `None` when the tokenizer has no added vocabulary to protect message
    /// text from, or is not a `tokenizer.json` tokenizer.
    pub(crate) fn new(tokenizer: Arc<MlxcelTokenizer>) -> Option<Self> {
        let hf = tokenizer.hf_tokenizer()?;
        let mut control_spellings: Vec<String> = hf
            .get_added_vocabulary()
            .get_vocab()
            .keys()
            .filter(|spelling| !spelling.is_empty())
            .cloned()
            .collect();
        if control_spellings.is_empty() {
            return None;
        }
        control_spellings.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        Some(Self {
            tokenizer,
            control_spellings,
            plain: OnceLock::new(),
        })
    }

    fn spells_control_token(&self, text: &str) -> bool {
        self.control_spellings
            .iter()
            .any(|spelling| text.contains(spelling.as_str()))
    }

    /// Wrap every message text in `messages` (the raw JSON list a template
    /// renders) in the data sentinels.
    ///
    /// Returns `false`, leaving `messages` untouched, when the segment path
    /// does not apply: no text spells a control token (the flat encoding is
    /// then already the reference's for message text), or some text already
    /// contains a sentinel character and so cannot be marked unambiguously.
    pub(crate) fn mark_messages(&self, messages: &mut Value) -> bool {
        let mut texts = Vec::new();
        visit_message_texts(messages, &mut |_, text| texts.push(text.to_string()));
        if texts
            .iter()
            .any(|text| text.contains(DATA_OPEN) || text.contains(DATA_CLOSE))
            || !texts.iter().any(|text| self.spells_control_token(text))
        {
            return false;
        }
        visit_message_texts(messages, &mut |trim, text| {
            // The template trims an assistant turn's content and reasoning
            // before it renders them. Trim first, so the sentinels do not
            // shield whitespace the template would have removed.
            let body = if trim { text.trim() } else { text.as_str() };
            if !body.is_empty() {
                *text = format!("{DATA_OPEN}{body}{DATA_CLOSE}");
            } else if trim {
                text.clear();
            }
        });
        true
    }

    /// Split a marked render into its segments and encode them.
    ///
    /// Returns the prompt text with the sentinels removed (what the request
    /// logs, keys and diagnostics see) and its token ids.
    pub(crate) fn encode(&self, marked: &str) -> Result<(String, Vec<i32>)> {
        let segments = split_segments(marked)?;
        let mut prompt = String::with_capacity(marked.len());
        let mut ids = Vec::new();
        for segment in &segments {
            prompt.push_str(segment.text);
            let encoded = if segment.data {
                self.encode_data(segment.text)?
            } else {
                self.tokenizer.encode(segment.text, false)?
            };
            ids.extend(encoded.into_iter().map(|id| id as i32));
        }
        Ok((prompt, ids))
    }

    /// Ordinary text: no added-vocabulary token is ever produced.
    fn encode_data(&self, text: &str) -> Result<Vec<u32>> {
        let plain = self
            .plain
            .get_or_init(|| {
                let built = self
                    .tokenizer
                    .hf_tokenizer()
                    .and_then(without_added_vocabulary);
                if built.is_none() {
                    tracing::warn!(
                        "Qwen4 chat: could not build the added-vocabulary-free tokenizer; data \
                         segments fall back to special-token suppression"
                    );
                }
                built
            })
            .as_ref();
        match plain {
            Some(plain) => Ok(plain
                .encode(text, false)
                .map_err(|e| anyhow::anyhow!("Tokenization failed: {e}"))?
                .get_ids()
                .to_vec()),
            None => self.tokenizer.encode_with_special(text, false, false),
        }
    }
}

/// A copy of `tokenizer` whose added vocabulary is empty, so encoding is the
/// model's plain BPE over the whole text.
fn without_added_vocabulary(tokenizer: &tokenizers::Tokenizer) -> Option<tokenizers::Tokenizer> {
    let mut json: Value = serde_json::from_str(&tokenizer.to_string(false).ok()?).ok()?;
    json.as_object_mut()?
        .insert("added_tokens".to_string(), Value::Array(Vec::new()));
    let mut plain: tokenizers::Tokenizer = serde_json::to_string(&json).ok()?.parse().ok()?;
    crate::tokenizer::clear_serialized_padding_and_truncation(&mut plain);
    Some(plain)
}

/// Call `visit(trim, text)` on every message text the template renders as
/// content or reasoning: a string `content`, the `text` of each text part of
/// a list `content`, and a string `reasoning` / `reasoning_content`.
///
/// `trim` is set where the template trims the rendered value (an assistant
/// turn's content and reasoning). For a list content only the outer edges are
/// trimmed by the template, so only a single text part is marked for trimming.
fn visit_message_texts(messages: &mut Value, visit: &mut dyn FnMut(bool, &mut String)) {
    let Some(messages) = messages.as_array_mut() else {
        return;
    };
    for message in messages {
        let assistant = message.get("role").and_then(Value::as_str) == Some("assistant");
        let Some(message) = message.as_object_mut() else {
            continue;
        };
        match message.get_mut("content") {
            Some(Value::String(text)) => visit(assistant, text),
            Some(Value::Array(parts)) => {
                let single = parts.len() == 1;
                for part in parts {
                    match part {
                        Value::String(text) => visit(assistant && single, text),
                        Value::Object(part)
                            if part.get("type").and_then(Value::as_str) == Some("text") =>
                        {
                            if let Some(Value::String(text)) = part.get_mut("text") {
                                visit(assistant && single, text);
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        for key in ["reasoning_content", "reasoning"] {
            if let Some(Value::String(text)) = message.get_mut(key) {
                visit(true, text);
            }
        }
    }
}

/// Split a marked render on the sentinels. The spans must be well formed:
/// every open is closed before the next one opens.
pub(crate) fn split_segments(marked: &str) -> Result<Vec<Segment<'_>>> {
    let mut segments = Vec::new();
    let mut start = 0;
    let mut in_data = false;
    for (index, ch) in marked.char_indices() {
        let expected = if in_data { DATA_CLOSE } else { DATA_OPEN };
        if ch != DATA_OPEN && ch != DATA_CLOSE {
            continue;
        }
        if ch != expected {
            anyhow::bail!(
                "the chat template rendered unbalanced data markers; refusing to guess which \
                 text is message content"
            );
        }
        if index > start {
            segments.push(Segment {
                text: &marked[start..index],
                data: in_data,
            });
        }
        start = index + ch.len_utf8();
        in_data = !in_data;
    }
    if in_data {
        anyhow::bail!("the chat template rendered an unterminated data marker");
    }
    if start < marked.len() {
        segments.push(Segment {
            text: &marked[start..],
            data: false,
        });
    }
    Ok(segments)
}

/// Render `messages` through `render` with message text marked as data, and
/// encode the result by segment.
///
/// `Ok(None)` means the segment path does not apply to this request and the
/// caller should render and tokenize as usual. A render error is returned as
/// is, so a template refusal keeps its identity.
pub(crate) fn render_and_encode(
    encoder: &Qwen4SegmentEncoder,
    messages: &Value,
    render: impl FnOnce(&Value) -> Result<String>,
) -> Result<Option<(String, Vec<i32>)>> {
    let mut marked = messages.clone();
    if !encoder.mark_messages(&mut marked) {
        return Ok(None);
    }
    let rendered = render(&marked)?;
    encoder
        .encode(&rendered)
        .context("Qwen4 chat: encoding the prompt by data segment failed")
        .map(Some)
}

#[cfg(test)]
#[path = "qwen4_chat_segments_tests.rs"]
mod tests;
