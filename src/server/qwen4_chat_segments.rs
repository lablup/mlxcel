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
//! The sentinels are a pair of Unicode noncharacters chosen per request so
//! that neither occurs in any message text, tool definition or template
//! kwarg. Text that holds the default pair therefore moves the boundary to
//! another pair instead of opting the request out of the data boundary; only
//! a request that spells every candidate is refused.
//!
//! The path is taken only when some message text actually spells a control
//! token, checked over each message's joined content so a spelling split
//! across adjacent text parts still counts. For every other request the two
//! encodings of the message text agree and the ordinary tokenize-the-string
//! path runs untouched.
//!
//! Two tokenizer backends carry it: the `tokenizer.json` one (#3767) and
//! the native Qwen4 tiktoken vocabulary (#3770). Both encode data as plain
//! BPE and scaffold with control tokens recognized, so they agree.
//!
//! Not reproduced: the reference also draws segment boundaries inside the
//! template's own scaffolding (around each tool schema line, and around a
//! historical tool call's body). Those stay tokenized as rendered.

use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result};
use serde_json::Value;

use crate::tokenizer::MlxcelTokenizer;

/// Opens a data span in the default pair. A Unicode noncharacter, reserved
/// for internal use.
const DATA_OPEN: char = '\u{FDD0}';
/// Closes a data span in the default pair.
const DATA_CLOSE: char = '\u{FDD1}';

/// The sentinel pair that brackets message text in one render.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DataMarkers {
    pub(crate) open: char,
    pub(crate) close: char,
}

impl DataMarkers {
    /// The first candidate, used whenever the request does not contain it.
    pub(crate) const DEFAULT: Self = Self {
        open: DATA_OPEN,
        close: DATA_CLOSE,
    };

    /// Every candidate: the 32 noncharacters U+FDD0..=U+FDEF, two at a time.
    pub(crate) fn candidates() -> impl Iterator<Item = Self> {
        (0..16u32).filter_map(|pair| {
            Some(Self {
                open: char::from_u32(u32::from(Self::DEFAULT.open) + 2 * pair)?,
                close: char::from_u32(u32::from(Self::DEFAULT.close) + 2 * pair)?,
            })
        })
    }

    fn occurs_in(self, text: &str) -> bool {
        text.contains(self.open) || text.contains(self.close)
    }
}

/// Every candidate sentinel pair occurs in the request, so message text
/// cannot be bracketed. The request is refused: falling back to the flat
/// encoding would turn control-token spellings in that text into protocol
/// tokens, which is exactly what the segment path exists to prevent.
#[derive(Debug, thiserror::Error)]
#[error(
    "Qwen4 chat: the request uses every reserved data-marker character (U+FDD0..U+FDEF) and \
     also spells a control token in message text, so that text cannot be kept as data; remove \
     the noncharacters from the request"
)]
pub(crate) struct DataMarkersExhausted;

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
    /// text from, or is neither a `tokenizer.json` tokenizer nor a Qwen4
    /// tiktoken vocabulary.
    ///
    /// The tiktoken backend (issue #3770) protects every slot of the
    /// 276-slot control block, `<|reserved_token_N|>` included: its flat
    /// `encode` recognizes all of them, while `tokenizer.json` knows only the
    /// 33 named ones. Data segments are encoded the same way on both
    /// backends, as plain BPE, so the two produce the same ids.
    pub(crate) fn new(tokenizer: Arc<MlxcelTokenizer>) -> Option<Self> {
        let mut control_spellings: Vec<String> = if let Some(hf) = tokenizer.hf_tokenizer() {
            hf.get_added_vocabulary()
                .get_vocab()
                .keys()
                .filter(|spelling| !spelling.is_empty())
                .cloned()
                .collect()
        } else {
            tokenizer
                .tiktoken()
                .filter(|t| t.family() == crate::tokenizer::TiktokenFamily::Qwen4)?
                .control_spellings()
                .filter(|spelling| !spelling.is_empty())
                .map(str::to_string)
                .collect()
        };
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

    pub(crate) fn spells_control_token(&self, text: &str) -> bool {
        self.control_spellings
            .iter()
            .any(|spelling| text.contains(spelling.as_str()))
    }

    /// Whether any message text in `messages` (the raw JSON list a template
    /// renders) spells a control token, which is what routes a request onto
    /// the segment path ([`Self::mark_messages`]).
    pub(crate) fn messages_spell_control_token(&self, messages: &Value) -> bool {
        message_text_groups(messages)
            .iter()
            .any(|text| self.spells_control_token(text))
    }

    /// Wrap every message text in `messages` (the raw JSON list a template
    /// renders) in a sentinel pair that occurs nowhere in `messages` and in
    /// none of `avoid` (the other request text the template renders: tool
    /// definitions, kwargs).
    ///
    /// Returns `Ok(None)`, leaving `messages` untouched, when no message
    /// spells a control token: the flat encoding is then already the
    /// reference's for message text. Returns [`DataMarkersExhausted`] when a
    /// control token is spelled but every candidate pair is taken.
    pub(crate) fn mark_messages(
        &self,
        messages: &mut Value,
        avoid: &[&str],
    ) -> Result<Option<DataMarkers>, DataMarkersExhausted> {
        let groups = message_text_groups(messages);
        if !groups.iter().any(|text| self.spells_control_token(text)) {
            return Ok(None);
        }
        // Checked against the whole message list, not only the text that is
        // marked: the template also renders tool-call names and arguments,
        // and a sentinel there would unbalance the split.
        let whole = serde_json::to_string(&*messages).unwrap_or_default();
        let markers = DataMarkers::candidates()
            .find(|markers| {
                !markers.occurs_in(&whole) && !avoid.iter().any(|text| markers.occurs_in(text))
            })
            .ok_or(DataMarkersExhausted)?;
        // The template trims an assistant turn's content and reasoning before
        // it renders them. Trim first, so the sentinels do not shield
        // whitespace the template would have removed.
        trim_assistant_edges(messages);
        visit_message_texts(messages, &mut |text| {
            if !text.is_empty() {
                *text = format!("{}{text}{}", markers.open, markers.close);
            }
        });
        Ok(Some(markers))
    }

    /// [`Self::encode_with`] for a render marked with the default pair.
    #[cfg(test)]
    pub(crate) fn encode(&self, marked: &str) -> Result<(String, Vec<i32>)> {
        self.encode_with(marked, DataMarkers::DEFAULT)
    }

    /// Split a render marked with `markers` into its segments and encode
    /// them.
    ///
    /// Returns the prompt text with the sentinels removed (what the request
    /// logs, keys and diagnostics see) and its token ids.
    pub(crate) fn encode_with(
        &self,
        marked: &str,
        markers: DataMarkers,
    ) -> Result<(String, Vec<i32>)> {
        let segments = split_segments_with(marked, markers)?;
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
        // A tiktoken vocabulary encodes plain BPE directly, which is the
        // reference's `encode(text, disallowed_special=())`.
        if let Some(tiktoken) = self.tokenizer.tiktoken() {
            return tiktoken.encode_without_special_parsing(text);
        }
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

/// The text of one content part the template renders as message text: a
/// bare string part, or the `text` of a `{"type": "text"}` part. `None` for
/// media and any other part.
fn part_text(part: &mut Value) -> Option<&mut String> {
    match part {
        Value::String(text) => Some(text),
        Value::Object(part) if part.get("type").and_then(Value::as_str) == Some("text") => {
            match part.get_mut("text") {
                Some(Value::String(text)) => Some(text),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Call `visit(text)` on every message text the template renders as content
/// or reasoning: a string `content`, the text of each text part of a list
/// `content`, and a string `reasoning` / `reasoning_content`.
fn visit_message_texts(messages: &mut Value, visit: &mut dyn FnMut(&mut String)) {
    let Some(messages) = messages.as_array_mut() else {
        return;
    };
    for message in messages {
        let Some(message) = message.as_object_mut() else {
            continue;
        };
        match message.get_mut("content") {
            Some(Value::String(text)) => visit(text),
            Some(Value::Array(parts)) => {
                for text in parts.iter_mut().filter_map(part_text) {
                    visit(text);
                }
            }
            _ => {}
        }
        for key in ["reasoning_content", "reasoning"] {
            if let Some(Value::String(text)) = message.get_mut(key) {
                visit(text);
            }
        }
    }
}

/// The message text the template renders as one contiguous run, per message:
/// the content (a list's text parts joined, as the template concatenates
/// adjacent parts with no separator) and each reasoning field. A control
/// spelling split across two text parts is whole in the joined text.
fn message_text_groups(messages: &Value) -> Vec<String> {
    let mut groups = Vec::new();
    let Some(messages) = messages.as_array() else {
        return groups;
    };
    for message in messages {
        match message.get("content") {
            Some(Value::String(text)) => groups.push(text.clone()),
            Some(Value::Array(parts)) => {
                let mut joined = String::new();
                for part in parts {
                    match part {
                        Value::String(text) => joined.push_str(text),
                        Value::Object(object)
                            if object.get("type").and_then(Value::as_str) == Some("text") =>
                        {
                            if let Some(text) = object.get("text").and_then(Value::as_str) {
                                joined.push_str(text);
                            }
                        }
                        _ => {}
                    }
                }
                groups.push(joined);
            }
            _ => {}
        }
        for key in ["reasoning_content", "reasoning"] {
            if let Some(text) = message.get(key).and_then(Value::as_str) {
                groups.push(text.to_string());
            }
        }
    }
    groups
}

/// Apply the template's `| trim` of an assistant turn's content and
/// reasoning to the message text itself.
///
/// A string is trimmed whole. A list content is trimmed at its rendered
/// edges only: leading whitespace from the first text parts until one keeps
/// a character (or a media part ends the run), trailing whitespace the same
/// way from the end. Whitespace between parts is rendered as is.
fn trim_assistant_edges(messages: &mut Value) {
    fn trim_run<'a>(parts: impl Iterator<Item = &'a mut Value>, trim: impl Fn(&str) -> &str) {
        for part in parts {
            let Some(text) = part_text(part) else {
                return;
            };
            let kept = trim(text).to_string();
            *text = kept;
            if !text.is_empty() {
                return;
            }
        }
    }
    let Some(messages) = messages.as_array_mut() else {
        return;
    };
    for message in messages {
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(message) = message.as_object_mut() else {
            continue;
        };
        match message.get_mut("content") {
            Some(Value::String(text)) => *text = text.trim().to_string(),
            Some(Value::Array(parts)) => {
                trim_run(parts.iter_mut(), str::trim_start);
                trim_run(parts.iter_mut().rev(), str::trim_end);
            }
            _ => {}
        }
        for key in ["reasoning_content", "reasoning"] {
            if let Some(Value::String(text)) = message.get_mut(key) {
                *text = text.trim().to_string();
            }
        }
    }
}

/// [`split_segments_with`] for a render marked with the default pair.
#[cfg(test)]
pub(crate) fn split_segments(marked: &str) -> Result<Vec<Segment<'_>>> {
    split_segments_with(marked, DataMarkers::DEFAULT)
}

/// Split a render marked with `markers` on its sentinels. The spans must be
/// well formed: every open is closed before the next one opens.
pub(crate) fn split_segments_with(marked: &str, markers: DataMarkers) -> Result<Vec<Segment<'_>>> {
    let DataMarkers {
        open: data_open,
        close: data_close,
    } = markers;
    let mut segments = Vec::new();
    let mut start = 0;
    let mut in_data = false;
    for (index, ch) in marked.char_indices() {
        let expected = if in_data { data_close } else { data_open };
        if ch != data_open && ch != data_close {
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

/// [`render_and_encode_avoiding`] with no other request text to avoid.
#[cfg(test)]
pub(crate) fn render_and_encode(
    encoder: &Qwen4SegmentEncoder,
    messages: &Value,
    render: impl FnOnce(&Value) -> Result<String>,
) -> Result<Option<(String, Vec<i32>)>> {
    render_and_encode_avoiding(encoder, messages, &[], render)
}

/// Render `messages` through `render` with message text marked as data, and
/// encode the result by segment. `avoid` is the other request text the
/// template renders (tool definitions, kwargs); the sentinel pair occurs in
/// none of it.
///
/// `Ok(None)` means the segment path does not apply to this request and the
/// caller should render and tokenize as usual. A render error is returned as
/// is, so a template refusal keeps its identity, and so is
/// [`DataMarkersExhausted`], which the caller must not answer with the flat
/// encoding.
pub(crate) fn render_and_encode_avoiding(
    encoder: &Qwen4SegmentEncoder,
    messages: &Value,
    avoid: &[&str],
    render: impl FnOnce(&Value) -> Result<String>,
) -> Result<Option<(String, Vec<i32>)>> {
    let mut marked = messages.clone();
    let Some(markers) = encoder.mark_messages(&mut marked, avoid)? else {
        return Ok(None);
    };
    let rendered = render(&marked)?;
    encoder
        .encode_with(&rendered, markers)
        .context("Qwen4 chat: encoding the prompt by data segment failed")
        .map(Some)
}

#[cfg(test)]
#[path = "qwen4_chat_segments_tests.rs"]
mod tests;
