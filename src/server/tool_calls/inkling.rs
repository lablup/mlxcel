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

//! Inkling tool calls (#3228): every output segment is a message,
//! `<|message_model|>[recipient]<|content_KIND|>body<|end_message|>`, and a
//! call is the `invoke_tool_json` kind addressed to the function, with a
//! `{"name": NAME, "args": {...}}` body.
//!
//! The markers are special tokens of the Inkling tokenizer (Inkling 1 and
//! Inkling 2 share them), so they are claimed by presence like Harmony's and
//! Kimi K3's. An invoke message whose body is not a valid call is tool markup,
//! not content: it yields no call and is dropped from the visible text, which
//! is what the streaming filter does with it (the #1743 rule).
//!
//! Derived from mlx-vlm `mlx_vlm/tools/parsers/inkling.py` (MIT).

use std::ops::Range;

use super::json_calls::CallObject;
use super::types::ParsedToolCall;

pub(super) const MESSAGE: &str = "<|message_model|>";
pub(crate) const END_MESSAGE: &str = "<|end_message|>";
pub(super) const INVOKE: &str = "<|content_invoke_tool_json|>";
/// Longest recipient (function name) accepted between `<|message_model|>`
/// and the kind marker; the streaming filter holds a header this long.
pub(super) const MAX_RECIPIENT_BYTES: usize = 256;

/// One invoke message: its byte span (header through `<|end_message|>`, or
/// through the end of the text when unclosed) and its JSON body.
struct InvokeMessage<'a> {
    span: Range<usize>,
    // Bare invoke markers are stripped as markup, never executed.
    body: Option<&'a str>,
    body_start: usize,
    closed: bool,
}

/// Whether `recipient` can sit between `<|message_model|>` and a kind marker.
pub(super) fn is_recipient(recipient: &str) -> bool {
    recipient.len() <= MAX_RECIPIENT_BYTES && !recipient.contains("<|")
}

/// Header recognition after a complete message opener.
pub(super) enum Header {
    Invoke(usize),
    Pending,
    Other,
}

pub(super) fn header(tail: &str) -> Header {
    if let Some(kind) = tail.find("<|") {
        let marker = &tail[kind..];
        if is_recipient(&tail[..kind]) {
            if marker.starts_with(INVOKE) {
                return Header::Invoke(kind + INVOKE.len());
            }
            if INVOKE.starts_with(marker) {
                return Header::Pending;
            }
        }
    } else if tail.strip_suffix('<').unwrap_or(tail).len() <= MAX_RECIPIENT_BYTES {
        return Header::Pending;
    }
    Header::Other
}

/// At length, even a complete JSON body needs a closed message frame.
pub(crate) fn inkling_output_at_limit<'a>(raw: &'a str, finish_reason: &str) -> Option<&'a str> {
    if finish_reason != "length" {
        return None;
    }
    let tail = raw.rsplit_once(END_MESSAGE).map_or(raw, |(_, tail)| tail);
    let (start, _) = tail
        .match_indices(MESSAGE)
        .find(|(at, _)| matches!(header(&tail[at + MESSAGE.len()..]), Header::Invoke(_)))?;
    Some(&raw[..raw.len() - tail.len() + start])
}

fn invoke_messages(text: &str) -> Vec<InvokeMessage<'_>> {
    let mut messages = Vec::new();
    let mut from = 0;
    while let Some(rel) = text[from..].find(INVOKE) {
        let invoke = from + rel;
        let frame_start = text[from..invoke]
            .rfind(MESSAGE)
            .map(|pos| from + pos)
            .filter(|&pos| matches!(header(&text[pos + MESSAGE.len()..]), Header::Invoke(_)));
        let body_start = invoke + INVOKE.len();
        let (body_end, end) = match text[body_start..].find(END_MESSAGE) {
            Some(rel) => (body_start + rel, body_start + rel + END_MESSAGE.len()),
            None => (text.len(), text.len()),
        };
        messages.push(InvokeMessage {
            span: frame_start.unwrap_or(invoke)..end,
            body_start,
            closed: body_end != end,
            body: frame_start.map(|_| &text[body_start..body_end]),
        });
        from = end;
    }
    messages
}

/// Offsets where the parser recognizes the end of a framed invoke message.
pub(crate) fn inkling_invoke_end_offsets(text: &str) -> Vec<usize> {
    invoke_messages(text)
        .into_iter()
        .filter(|message| message.closed && message.body.is_some())
        .map(|message| message.span.end - END_MESSAGE.len())
        .collect()
}

/// `{"name": str, "args": object}`, with `args` defaulting to `{}`.
fn parse_call(body: &str) -> Result<ParsedToolCall, String> {
    let value: serde_json::Value = serde_json::from_str(body.trim())
        .map_err(|error| format!("invalid invoke JSON: {error}"))?;
    // A repeated `name` keeps its first value, as the streamer reads it
    // (`json_calls::CallObject`, #4040).
    let call = CallObject::new(&value, Some(body));
    let name = call.member("name");
    let name = name
        .as_deref()
        .and_then(serde_json::Value::as_str)
        .filter(|name| !name.trim().is_empty())
        .ok_or("invoke requires a nonempty string name")?;
    // A repeated `args` keeps its first value too: the streamer has sent
    // the first one's text as the call's arguments (#4040).
    let arguments = match call.member("args") {
        None => serde_json::Value::Object(serde_json::Map::new()),
        Some(args) if args.is_object() => args.into_owned(),
        Some(_) => return Err("invoke args must be an object".into()),
    };
    Ok(ParsedToolCall {
        name: name.to_string(),
        arguments: arguments.to_string(),
        id: None,
    })
}

/// Defensive cap mirroring the other families' (`QWEN3_CODER_MAX_CALLS` and
/// its siblings) on the framed invoke messages read from one reply, each of
/// which is one call or one error. A message past the cap adds neither and is
/// still removed from the visible text (#4147).
pub(super) const INKLING_MAX_CALLS: usize = 1024;

/// Extract calls in order from visible spans, preserving original body offsets.
/// Return the remaining visible text and any errors for rejected invokes. At
/// most [`INKLING_MAX_CALLS`] calls plus errors are returned.
pub(super) fn extract_calls<'a>(
    spans: impl IntoIterator<Item = (usize, &'a str)>,
    mut accept: impl FnMut(&mut ParsedToolCall, usize) -> bool,
) -> (Vec<ParsedToolCall>, String, Vec<String>) {
    let mut calls = Vec::new();
    let mut errors = Vec::new();
    let mut rest = String::new();
    for (offset, text) in spans {
        let mut last = 0;
        for message in invoke_messages(text) {
            rest.push_str(&text[last..message.span.start]);
            last = message.span.end;
            let Some(body) = message.body else { continue };
            if calls.len() + errors.len() >= INKLING_MAX_CALLS {
                continue;
            }
            if !message.closed {
                errors.push("unterminated invoke message".into());
                continue;
            }
            match parse_call(body) {
                Ok(mut call) => {
                    if accept(&mut call, offset + message.body_start) {
                        calls.push(call);
                    } else {
                        errors.push(format!("unknown tool {}", call.name));
                    }
                }
                Err(error) => errors.push(error),
            }
        }
        rest.push_str(&text[last..]);
    }
    (calls, rest, errors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_only_rejected_framed_invokes() {
        let text = format!(
            "{MESSAGE}<|content_text|>answer{END_MESSAGE}{INVOKE}bare{END_MESSAGE}\
             {MESSAGE}f{INVOKE}bad{END_MESSAGE}\
             {MESSAGE}f{INVOKE}{{\"name\":1}}{END_MESSAGE}\
             {MESSAGE}f{INVOKE}{{\"name\":\"f\",\"args\":[]}}{END_MESSAGE}\
             {MESSAGE}unknown{INVOKE}{{\"name\":\"unknown\"}}{END_MESSAGE}\
             {MESSAGE}f{INVOKE}{{\"name\":\"f\"}}{END_MESSAGE}\
             {MESSAGE}f{INVOKE}{{\"name\":\"f\"}}"
        );
        let (calls, rest, errors) = extract_calls([(0, text.as_str())], |call, _| call.name == "f");
        assert_eq!(calls.len(), 1);
        assert_eq!(
            rest,
            format!("{MESSAGE}<|content_text|>answer{END_MESSAGE}")
        );
        assert_eq!(errors.len(), 5);
        assert!(errors[0].starts_with("invalid invoke JSON"));
        assert_eq!(errors[1], "invoke requires a nonempty string name");
        assert_eq!(errors[2], "invoke args must be an object");
        assert_eq!(errors[3], "unknown tool unknown");
        assert_eq!(errors[4], "unterminated invoke message");
    }
}
