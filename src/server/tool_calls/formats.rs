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

//! Known tool call format definitions for popular model families.
//!
//! Each format handler attempts to parse the model output and returns
//! `Some(ToolCallParseResult)` on success or `None` if the format
//! does not match.
//!
//! Used by: tool_calls::parser

use std::sync::LazyLock;

use fancy_regex::Regex;

use super::function_tags::{LATER_FAMILY_OPENERS, later_family_region_end};
pub(super) use super::json_calls::is_argument_object;
use super::json_calls::{
    ArgsKey, CallObject, cut_off_call, list_parts, value_arguments_text, value_end,
};
use super::thinking::next_at;
use super::types::{
    ParsedToolCall, ToolCallFormat, ToolCallParseResult, content_is_read, parser_content,
};
use super::wrapper_tags;
use crate::server::types::request::Tool;

/// Internal placeholder [`split_top_level_commas`] uses to mark string
/// regions once a format-specific string delimiter (Gemma 4's `<|"|>` or
/// function-calling Gemma's `<escape>`) has been normalised away. Chosen to
/// be a byte sequence that cannot appear in ordinary model output.
const STR_DELIM: &str = "<|\"|\u{200b}>";

/// Try parsing Hermes/Qwen format:
/// `<tool_call>{"name": "fn", "arguments": {...}}</tool_call>`
///
/// Multiple tool calls may appear sequentially.
pub fn try_hermes(text: &str) -> Option<ToolCallParseResult> {
    // Functionary, Qwen3-Coder and MiniMax can use this same outer wrapper.
    let start = text.find("<tool_call>")?;
    let body = text[start + "<tool_call>".len()..].trim_start();
    if body.starts_with("<function=") || body.starts_with("<invoke ") {
        return None;
    }
    let mut first_gap = true;
    let result = tagged_calls_at(
        text,
        start,
        "<tool_call>",
        "</tool_call>",
        ToolCallFormat::Hermes,
        parse_hermes_json,
        |content, gap| {
            if !content_is_read() {
                return;
            }
            // Before the first call the stream strips a stray
            // `</minimax:tool_call>` as an exit marker (#4019); after it the
            // tag is text the reply's family keeps.
            if std::mem::take(&mut first_gap) {
                content.push_str(&gap.replace(wrapper_tags::MINIMAX_BLOCK_CLOSE, ""));
            } else {
                content.push_str(gap);
            }
        },
        unterminated_hermes_call,
    );
    Some(result)
}

/// The call of a `<tool_call>` block the reply ends inside, which the
/// streamer has started (#4019): a JSON object that closed (the streamer
/// then waits for `</tool_call>`), or a cut-off one with a name and object
/// arguments ([`cut_off_call`]). `tail` is the text after the block's
/// opener, which holds no `</tool_call>`.
fn unterminated_hermes_call(tail: &str) -> Option<ParsedToolCall> {
    let body = tail.trim_start();
    if !body.starts_with('{') {
        return None;
    }
    match value_end(body.as_bytes()) {
        Some(end) => parse_hermes_json(&body[..end]),
        None => cut_off_call(body, ArgsKey::Arguments),
    }
}

/// Scan explicitly delimited regions without discarding the surrounding prose.
/// A missing terminator invalidates the call even if its JSON happens to be complete.
fn tagged_calls(
    text: &str,
    open: &str,
    close: &str,
    format: ToolCallFormat,
    parse: impl Fn(&str) -> Option<ParsedToolCall>,
) -> Option<ToolCallParseResult> {
    let start = text.find(open)?;
    Some(tagged_calls_at(
        text,
        start,
        open,
        close,
        format,
        parse,
        |content, gap| {
            if content_is_read() {
                content.push_str(gap);
            }
        },
        |_| None,
    ))
}

/// [`tagged_calls`] from the `open` at byte `start`: text before it is
/// prose, even when it holds an earlier `open`. Each prose gap (before,
/// between and after the call regions) goes through `push_prose` in order,
/// so a format can filter it without matching across a removed region.
/// `cut_off` gets the body of a region the text ends inside and returns the
/// call it still makes, if any.
#[allow(clippy::too_many_arguments)]
fn tagged_calls_at(
    text: &str,
    start: usize,
    open: &str,
    close: &str,
    format: ToolCallFormat,
    parse: impl Fn(&str) -> Option<ParsedToolCall>,
    push_prose: impl FnMut(&mut String, &str),
    cut_off: impl Fn(&str) -> Option<ParsedToolCall>,
) -> ToolCallParseResult {
    tagged_calls_bounded(
        text,
        start,
        open,
        close,
        format,
        parse,
        push_prose,
        |_| None,
        cut_off,
    )
}

/// Defensive cap on the calls plus errors one reply's tagged regions yield,
/// mirroring the other families' (`QWEN3_CODER_MAX_CALLS` and its siblings):
/// it bounds the result, and the streamed `tool_calls` deltas, of a reply
/// packed with call frames (#4147). Shared by every family
/// [`tagged_calls_bounded`] scans: Hermes, Functionary v3.1, the Granite
/// `<tool_call>` form, Gemma 4 and function-calling Gemma.
pub(super) const TAGGED_MAX_CALLS: usize = 1024;

/// Drop what a region added past [`TAGGED_MAX_CALLS`]: the errors it added
/// first (`errors_before` is the count from before the region), then calls.
fn truncate_tagged(result: &mut ToolCallParseResult, errors_before: usize) {
    let total = result.tool_calls.len() + result.errors.len();
    let surplus = total.saturating_sub(TAGGED_MAX_CALLS);
    let errors = surplus.min(result.errors.len() - errors_before);
    result.errors.truncate(result.errors.len() - errors);
    result
        .tool_calls
        .truncate(result.tool_calls.len() - (surplus - errors));
}

/// [`tagged_calls_at`] where a region can end before its `close`: `bound`
/// gets the text after a region's `open` and returns where the stream
/// filter ends that region (a wrapper's close), if anywhere. A region whose
/// `close` is missing or comes after that point is unterminated, and the
/// text from that point on is the next prose gap, so `push_prose` drops the
/// marker that ended it.
///
/// At most [`TAGGED_MAX_CALLS`] calls plus errors are returned. The region
/// whose opener comes once the cap is reached is not read: the prose up to
/// that opener is content, and the text from the opener on is dropped, which
/// is where the stream filter stops emitting too.
#[allow(clippy::too_many_arguments)]
fn tagged_calls_bounded(
    text: &str,
    start: usize,
    open: &str,
    close: &str,
    format: ToolCallFormat,
    parse: impl Fn(&str) -> Option<ParsedToolCall>,
    mut push_prose: impl FnMut(&mut String, &str),
    mut bound: impl FnMut(&str) -> Option<usize>,
    cut_off: impl Fn(&str) -> Option<ParsedToolCall>,
) -> ToolCallParseResult {
    let prefix = &text[..start];
    let mut tail = &text[start + open.len()..];
    let mut result = ToolCallParseResult::none(String::new());
    push_prose(&mut result.content, prefix);
    result.format = Some(format);
    loop {
        if result.tool_calls.len() + result.errors.len() >= TAGGED_MAX_CALLS {
            break;
        }
        let errors_before = result.errors.len();
        // The close is searched only up to the bound, so regions the bound
        // ends keep the scan linear even when no close follows at all.
        let cut = bound(tail);
        let closed = tail[..cut.unwrap_or(tail.len())].find(close);
        let cut = cut.filter(|_| closed.is_none());
        let (body, after) = match (cut, closed) {
            (Some(cut), _) => {
                result
                    .errors
                    .push(format!("unterminated tool call: missing {close}"));
                (None, &tail[cut..])
            }
            (None, Some(at)) => (Some(&tail[..at]), &tail[at + close.len()..]),
            (None, None) => {
                result
                    .errors
                    .push(format!("unterminated tool call: missing {close}"));
                // The streamer has started this region's call, so the call
                // is kept ahead of the region's error.
                result.tool_calls.extend(cut_off(tail));
                truncate_tagged(&mut result, errors_before);
                break;
            }
        };
        if let Some(body) = body {
            record_tagged_call(&mut result, body, open, close, &parse);
            truncate_tagged(&mut result, errors_before);
        }
        if let Some((prose, next)) = after.split_once(open) {
            push_prose(&mut result.content, prose);
            tail = next;
        } else {
            push_prose(&mut result.content, after);
            break;
        }
    }
    result.content = result.content.trim().to_string();
    result
}

/// Parse one terminated region's `body` into `result`, recovering the last
/// complete call when an earlier one lost its `close`.
fn record_tagged_call(
    result: &mut ToolCallParseResult,
    body: &str,
    open: &str,
    close: &str,
    parse: &impl Fn(&str) -> Option<ParsedToolCall>,
) {
    match parse(body.trim()) {
        Some(call) => result.tool_calls.push(call),
        None => {
            // If an earlier call lost its close marker, recover the last
            // complete call. Only inspect nested openers after parsing fails
            // so marker text inside valid string arguments remains literal.
            let mut blocks = body.rsplit(open);
            let last = blocks.next().unwrap_or_default();
            if last.len() != body.len() {
                result
                    .errors
                    .extend(blocks.map(|_| format!("unterminated tool call: missing {close}")));
            }
            if last.len() != body.len()
                && let Some(call) = parse(last.trim())
            {
                result.tool_calls.push(call);
            } else {
                result.errors.push(
                    "invalid tool call: expected a function name and object arguments".into(),
                );
            }
        }
    }
}

/// Parse a single Hermes-format JSON object.
pub(super) fn parse_hermes_json(json_str: &str) -> Option<ParsedToolCall> {
    let v: serde_json::Value = serde_json::from_str(json_str).ok()?;
    let call = CallObject::new(&v, Some(json_str));
    let name = call
        .member("name")?
        .as_str()
        .filter(|s| !s.trim().is_empty())?
        .to_string();
    Some(ParsedToolCall {
        name,
        arguments: call.arguments_text("arguments")?,
        id: None,
    })
}

/// Defensive cap on the elements read from one Llama 3 call list, mirroring
/// the other families' (`QWEN3_CODER_MAX_CALLS` and its siblings): each
/// element is one call or one error, and the incremental streamer stops at
/// the same element (#4147).
pub(super) const LLAMA3_MAX_CALLS: usize = 1024;

/// Keep at most `max` calls plus errors in `result` by dropping errors from
/// the end. The callers read at most `max` elements, so the calls fit.
pub(super) fn cap_errors(result: &mut ToolCallParseResult, max: usize) {
    result
        .errors
        .truncate(max.saturating_sub(result.tool_calls.len()));
}

/// Try parsing Llama 3.x format:
/// `{"name": "fn", "parameters": {...}}`
/// Optionally preceded by `<|python_tag|>`, which may follow visible text and
/// may be closed by `<|eom_id|>` (#2470). Text before the tag is the content;
/// the turn ends at `<|eom_id|>`, so nothing after it is read. A list yields
/// at most [`LLAMA3_MAX_CALLS`] calls plus errors, from its first elements.
pub fn try_llama3(text: &str) -> Option<ToolCallParseResult> {
    const PYTHON_TAG: &str = "<|python_tag|>";
    const EOM: &str = "<|eom_id|>";
    let (content, cleaned) = match text.find(PYTHON_TAG) {
        Some(pos) => {
            let call = &text[pos + PYTHON_TAG.len()..];
            let call = call.find(EOM).map_or(call, |end| &call[..end]);
            (
                parser_content(|| text[..pos].trim().to_string()),
                call.trim(),
            )
        }
        None => (String::new(), text.trim()),
    };

    let tagged = text.contains(PYTHON_TAG);
    let mut result = ToolCallParseResult::none(content);
    result.format = Some(ToolCallFormat::Llama3);
    // The streamer reads one JSON value after the tag; text after it is
    // still inside the tag's block, which the stream suppresses (#4019).
    // Bare JSON must be the whole reply. A value the reply ends inside
    // keeps the calls the streamer has started.
    let opens = cleaned.starts_with(['{', '[']);
    let value = match value_end(cleaned.as_bytes()).filter(|_| opens) {
        Some(end) if tagged => &cleaned[..end],
        None if opens => return llama3_cut_off(result, cleaned, tagged),
        _ => cleaned,
    };
    let parsed: serde_json::Value = match serde_json::from_str(value) {
        Ok(parsed) => parsed,
        Err(err) if tagged => {
            result
                .errors
                .push(format!("invalid Llama tool call: {err}"));
            // The elements before the malformed one were streamed.
            if value.starts_with('[') {
                let complete = list_parts(value).complete;
                for raw in complete.into_iter().take(LLAMA3_MAX_CALLS) {
                    push_llama3_element(&mut result, raw);
                }
            }
            cap_errors(&mut result, LLAMA3_MAX_CALLS);
            return Some(result);
        }
        Err(_) => return None,
    };
    let (items, raw) = match &parsed {
        serde_json::Value::Array(items) => (items.as_slice(), raw_elements_for(value, items.len())),
        _ => (std::slice::from_ref(&parsed), Some(vec![value])),
    };
    if !tagged
        && !items.iter().any(|v| {
            v.get("name").is_some()
                && (v.get("parameters").is_some() || v.get("arguments").is_some())
        })
    {
        return None;
    }
    for (i, item) in items.iter().enumerate().take(LLAMA3_MAX_CALLS) {
        if let Some(call) = parse_llama3_value(item, raw.as_ref().map(|r| r[i])) {
            result.tool_calls.push(call);
        } else {
            result
                .errors
                .push("expected a function name and object arguments".into());
        }
    }
    if items.is_empty() {
        result.errors.push("empty Llama tool call list".into());
    }
    Some(result)
}

/// One complete element of a Llama 3 list that did not parse as a whole.
fn push_llama3_element(result: &mut ToolCallParseResult, raw: &str) {
    let call = serde_json::from_str::<serde_json::Value>(raw)
        .ok()
        .and_then(|v| parse_llama3_value(&v, Some(raw)));
    match call {
        Some(call) => result.tool_calls.push(call),
        None => result
            .errors
            .push("expected a function name and object arguments".into()),
    }
}

/// A Llama 3 object or list the reply ends inside (#4019): its complete
/// elements and the cut-off call the streamer has started. Bare JSON is
/// claimed only when it yields a call.
fn llama3_cut_off(
    mut result: ToolCallParseResult,
    cleaned: &str,
    tagged: bool,
) -> Option<ToolCallParseResult> {
    let (complete, cut) = if cleaned.starts_with('[') {
        let parts = list_parts(cleaned);
        (parts.complete, parts.cut)
    } else {
        (Vec::new(), Some(cleaned))
    };
    // The cut-off element counts toward the cap like a complete one.
    let cut = cut.filter(|_| complete.len() < LLAMA3_MAX_CALLS);
    for raw in complete.into_iter().take(LLAMA3_MAX_CALLS) {
        push_llama3_element(&mut result, raw);
    }
    result
        .tool_calls
        .extend(cut.and_then(|raw| cut_off_call(raw, ArgsKey::Llama3)));
    if !tagged && !result.has_tool_calls() {
        return None;
    }
    result.errors.push("truncated Llama tool call".into());
    cap_errors(&mut result, LLAMA3_MAX_CALLS);
    Some(result)
}

/// One Llama 3 call object. `raw` is the object's source text, which keeps
/// the arguments as the model wrote them (see [`arguments_text`]).
fn parse_llama3_value(v: &serde_json::Value, raw: Option<&str>) -> Option<ParsedToolCall> {
    let call = CallObject::new(v, raw);
    let name = call
        .member("name")?
        .as_str()
        .filter(|s| !s.trim().is_empty())?
        .to_string();
    // Llama uses "parameters" instead of "arguments"; with both, the first.
    Some(ParsedToolCall {
        name,
        arguments: call.arguments_text(call.llama3_args_key())?,
        id: None,
    })
}

/// The raw text of each element of the JSON array `text`, when the scan
/// agrees with the `expected` element count `serde_json` produced.
fn raw_elements_for(text: &str, expected: usize) -> Option<Vec<&str>> {
    super::json_scan::array_elements(text).filter(|raw| raw.len() == expected)
}

/// Cap on parallel calls parsed from one Mistral message (same bound as the
/// sibling parsers).
pub(super) const MISTRAL_MAX_CALLS: usize = 1024;

/// The bracket-form call header: `NAME[ARGS]`, names may be hyphenated.
/// Shared with the incremental streamer so both read the same names.
pub(super) const MISTRAL_HEADER_PATTERN: &str = r"([\w-]+)\s*\[ARGS\]\s*";

/// Maximum length of a model-supplied tool-call id kept verbatim.
const MISTRAL_MAX_ID_LEN: usize = 64;

/// Whether a model-supplied call id is safe to echo: `^[A-Za-z0-9_-]{1,64}$`.
pub(super) fn is_valid_model_call_id(id: &str) -> bool {
    (1..=MISTRAL_MAX_ID_LEN).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Try parsing Mistral Nemo format:
/// `[TOOL_CALLS] [{"name": "fn", "arguments": {...}}]`
///
/// At most [`MISTRAL_MAX_CALLS`] elements of the list are read, as in the
/// bracket form, so it yields at most that many calls plus errors (#4147).
pub fn try_mistral_nemo(text: &str) -> Option<ToolCallParseResult> {
    let trimmed = text.trim();
    let json_part = trimmed.strip_prefix(TOOL_CALLS_MARKER)?.trim();

    // The streamer reads the list and nothing after it, and the stream
    // filter suppresses the rest of the reply as the call region (#4019).
    // A list the reply ends inside keeps its complete elements and the
    // cut-off call the streamer has started.
    let (list, complete) = match json_part.starts_with('[') {
        true => match value_end(json_part.as_bytes()) {
            Some(end) => (&json_part[..end], true),
            None => (json_part, false),
        },
        false => (json_part, true),
    };
    let mut errors = Vec::new();
    let (raw, cut): (Vec<&str>, Option<&str>) = if complete {
        match serde_json::from_str::<Vec<serde_json::Value>>(list) {
            Ok(arr) => match raw_elements_for(list, arr.len()) {
                Some(raw) => (raw, None),
                None => {
                    errors.push("invalid Mistral tool call list".to_string());
                    (Vec::new(), None)
                }
            },
            Err(err) => {
                errors.push(format!("invalid Mistral tool call list: {err}"));
                let complete = if list.starts_with('[') {
                    list_parts(list).complete
                } else {
                    Vec::new()
                };
                (complete, None)
            }
        }
    } else {
        errors.push("truncated Mistral tool call list".to_string());
        let parts = list_parts(list);
        (parts.complete, parts.cut)
    };
    // The cut-off element counts toward the cap like a complete one.
    let cut = cut.filter(|_| raw.len() < MISTRAL_MAX_CALLS);
    let elements = raw.len().min(MISTRAL_MAX_CALLS);
    let mut calls: Vec<ParsedToolCall> = raw
        .iter()
        .take(MISTRAL_MAX_CALLS)
        .filter_map(|raw| {
            let v: serde_json::Value = serde_json::from_str(raw).ok()?;
            let call = CallObject::new(&v, Some(raw));
            let name = call
                .member("name")?
                .as_str()
                .filter(|s| !s.trim().is_empty())?
                .to_string();
            let arguments = call.arguments_text("arguments")?;
            let id = call
                .member("id")
                .and_then(|i| i.as_str().map(str::to_string))
                .filter(|i| is_valid_model_call_id(i));
            Some(ParsedToolCall {
                name,
                arguments,
                id,
            })
        })
        .collect();
    if complete && errors.is_empty() {
        errors.extend(vec![
            "expected a function name and object arguments"
                .to_string();
            elements.max(1) - calls.len()
        ]);
    }
    calls.extend(cut.and_then(|raw| cut_off_call(raw, ArgsKey::Arguments)));
    errors.truncate(MISTRAL_MAX_CALLS.saturating_sub(calls.len()));

    // Ids must be unique within the result: a repeated id falls back to a
    // minted one (the first occurrence keeps it).
    let mut seen = std::collections::HashSet::new();
    for call in &mut calls {
        if let Some(id) = &call.id
            && !seen.insert(id.clone())
        {
            call.id = None;
        }
    }

    Some(ToolCallParseResult {
        format: Some(ToolCallFormat::MistralNemo),
        errors,
        tool_calls: calls,
        content: String::new(),
        reasoning_content: None,
    })
}

/// The Mistral call marker: one region from it on is suppressed by the stream
/// filter, and a reply that starts with it is read by the streamer as Mistral
/// calls only.
pub(super) const TOOL_CALLS_MARKER: &str = "[TOOL_CALLS]";

/// Call openers of other families that, ahead of a [`TOOL_CALLS_MARKER`],
/// give the reply to their family on the stream (the streamer reads a
/// Mistral marker only before any other opener).
const OTHER_CALL_OPENERS: [&str; 9] = [
    "<tool_call>",
    "<function=",
    "<invoke name=",
    "<minimax:tool_call>",
    "<|python_tag|>",
    "<|tool_call|>",
    "<|tool_call_start|>",
    "<|tool_call>",
    "<\u{ff5c}DSML\u{ff5c}",
];

/// Where the reply's Mistral calls start: its first [`TOOL_CALLS_MARKER`],
/// when only prose comes before it (no other family's call opener, and no
/// leading bare JSON call). Mistral models write `[TOOL_CALLS]` after a
/// sentence of prose, and the streamer reads it there too (#4038).
pub(super) fn mistral_call_start(text: &str) -> Option<usize> {
    let at = text.find(TOOL_CALLS_MARKER)?;
    let head = &text[..at];
    let other = OTHER_CALL_OPENERS
        .iter()
        .any(|opener| head.contains(opener))
        || (at > 0 && super::json_calls::leading_value_is_call(head));
    (!other).then_some(at)
}

/// Whether a reply starting with [`TOOL_CALLS_MARKER`] yields a Mistral call,
/// either format, before the request's tool filter.
pub(super) fn mistral_yields_call(text: &str) -> bool {
    try_mistral_bracket(text)
        .or_else(|| try_mistral_nemo(text))
        .is_some_and(|result| result.has_tool_calls())
}

/// Try parsing the bracketed Mistral tool-call format:
/// `[TOOL_CALLS]NAME[ARGS]{json}`
///
/// Used by Ministral 2410 and later, Mistral Small 3, Magistral, and
/// Devstral. Distinguished from the older Mistral Nemo JSON-array format
/// (`[TOOL_CALLS] [{"name": ..., "arguments": ...}]`, handled by
/// [`try_mistral_nemo`]) by the literal `[ARGS]` marker: when the text after
/// the `[TOOL_CALLS]` prefix does not match `NAME[ARGS]{json}`, this returns
/// `None` so the older format falls through to `try_mistral_nemo`. The
/// header may repeat for parallel calls
/// (`[TOOL_CALLS]a[ARGS]{..}b[ARGS]{..}`); each header is followed by exactly
/// one JSON value, and a truncated trailing call is dropped.
pub fn try_mistral_bracket(text: &str) -> Option<ToolCallParseResult> {
    let trimmed = text.trim();
    let rest = trimmed.strip_prefix("[TOOL_CALLS]")?;

    // Only compile the regex once we know `[TOOL_CALLS]` is present. Names may
    // be hyphenated (`get-weather`).
    let re = Regex::new(MISTRAL_HEADER_PATTERN).ok()?;

    let mut errors = Vec::new();
    let mut calls = Vec::new();
    let mut pos = 0usize;
    // The first header must start the body (modulo whitespace) so the older
    // JSON-array Nemo format still falls through; later headers follow the
    // previous JSON value directly (modulo whitespace).
    while pos < rest.len() && calls.len() + errors.len() < MISTRAL_MAX_CALLS {
        let tail = &rest[pos..];
        // Models repeat the marker before each later call:
        // `[TOOL_CALLS]a[ARGS]{..}[TOOL_CALLS]b[ARGS]{..}` (#4038).
        if pos > 0
            && let Some(after) = tail.trim_start().strip_prefix(TOOL_CALLS_MARKER)
        {
            pos = rest.len() - after.len();
            continue;
        }
        let Ok(Some(caps)) = re.captures(tail) else {
            break;
        };
        let (Some(whole), Some(name)) = (caps.get(0), caps.get(1)) else {
            break;
        };
        if !tail[..whole.start()].trim().is_empty() {
            break;
        }
        let args_start = pos + whole.end();

        // Read exactly one JSON value; recover at a later header if possible.
        let mut stream = serde_json::Deserializer::from_str(&rest[args_start..])
            .into_iter::<serde_json::Value>();
        let Some(Ok(value)) = stream.next() else {
            // An object the reply ends inside: the streamer started the call
            // at its `{` and sent the raw bytes since (#4019).
            let args = rest[args_start..].trim_start();
            if args.starts_with('{')
                && value_end(args.as_bytes()).is_none()
                && !name.as_str().trim().is_empty()
            {
                calls.push(ParsedToolCall {
                    name: name.as_str().trim().to_string(),
                    arguments: args.to_string(),
                    id: None,
                });
                errors.push("truncated Mistral tool call arguments".into());
                break;
            }
            errors.push("invalid Mistral tool call arguments".into());
            if let Ok(Some(next)) = re.find(&rest[args_start..]) {
                pos = args_start + next.start();
                continue;
            }
            break;
        };
        let consumed = stream.byte_offset();

        let raw = &rest[args_start..args_start + consumed];
        pos = args_start + consumed;
        if let Some(call) = object_call(name.as_str(), value.as_str().unwrap_or(raw)) {
            calls.push(call);
        } else {
            errors.push("expected object arguments".into());
        }
    }

    if calls.is_empty() && errors.is_empty() {
        return None;
    }

    Some(ToolCallParseResult {
        format: Some(ToolCallFormat::Mistral),
        errors,
        tool_calls: calls,
        content: String::new(),
        reasoning_content: None,
    })
}

/// Try parsing Functionary v3.1 format:
/// `<function=fn_name>{"key": "val"}</function>`
pub fn try_functionary_v31(text: &str) -> Option<ToolCallParseResult> {
    let start = text.find("<function=")?;
    let first = &text[start + "<function=".len()..];
    // Qwen3-Coder uses the same header with XML parameters (or no parameters).
    if let Some((header, body)) = first.split_once('>') {
        let body = body.trim_start();
        if header.contains("<parameter=")
            || body.starts_with("<parameter=")
            || body.starts_with("</function>")
        {
            return None;
        }
    }
    functionary_v31_from(text, start)
}

/// Functionary v3.1 blocks from the `<function=` at byte `start`; text
/// before it is prose. The content drops what the stream filter suppresses
/// outside the blocks: `<tool_call>` wrappers and the blocks they hold, and
/// later-family call regions ([`push_qwen_prose`]). Each gap between blocks
/// is filtered on its own, carrying an open wrapper or region into the next
/// gap, so no marker is matched across a block the stream suppresses.
///
/// A block a `<tool_call>` wraps ends at that wrapper's `</tool_call>`, as
/// the stream filter's tool-call block does: one whose `</function>` is
/// missing or comes later is unterminated, and the text after the wrapper
/// is prose (#4078).
pub(super) fn functionary_v31_from(text: &str, start: usize) -> Option<ToolCallParseResult> {
    const WRAP_CLOSE: &str = "</tool_call>";
    let gap_end = std::cell::Cell::new(GapEnd::Open);
    let mut first_gap = true;
    let mut next_wrap_close: Option<Option<usize>> = None;
    Some(tagged_calls_bounded(
        text,
        start,
        "<function=",
        "</function>",
        ToolCallFormat::FunctionaryV31,
        |body| {
            let (name, arguments) = body.split_once('>')?;
            object_call(name, arguments)
        },
        |content, gap| {
            let first = std::mem::take(&mut first_gap);
            gap_end.set(push_qwen_prose_after(content, gap, gap_end.get(), first));
        },
        |tail| {
            if gap_end.get() != GapEnd::Wrapped {
                return None;
            }
            // The next wrapper close, searched again only once the scan has
            // passed the cached one, so the text is read forward once.
            let pos = text.len() - tail.len();
            if next_wrap_close.is_none_or(|found| found.is_some_and(|at| at < pos)) {
                next_wrap_close = Some(text[pos..].find(WRAP_CLOSE).map(|rel| pos + rel));
            }
            next_wrap_close.flatten().map(|at| at - pos)
        },
        |_| None,
    ))
}

fn object_call(name: &str, arguments: &str) -> Option<ParsedToolCall> {
    let name = name.trim();
    let arguments = arguments.trim();
    if name.is_empty() || !is_argument_object(arguments) {
        return None;
    }
    Some(ParsedToolCall {
        name: name.to_string(),
        arguments: arguments.to_string(),
        id: None,
    })
}

/// Try parsing Functionary v3.2 format:
/// `>>>fn_name\n{"key": "val"}`
///
/// Only matches `>>>` at the start of a line (position 0 or after `\n`).
/// This prevents false positives when `>>>` appears mid-line (e.g. in shell
/// output or blockquotes).
///
/// At most [`FUNCTIONARY_V32_MAX_CALLS`] calls plus errors are returned; the
/// blocks past the cap are still call text, so the content does not change.
pub fn try_functionary_v32(text: &str) -> Option<ToolCallParseResult> {
    let mut result = ToolCallParseResult::none(String::new());
    result.format = Some(ToolCallFormat::FunctionaryV32);
    let mut name = None;
    let mut body = Vec::new();
    let mut claimed = false;
    let mut lines = text.trim().lines().peekable();
    while let Some(line) = lines.next() {
        // Ordinary Python transcripts and Markdown quotes also begin with
        // ">>> ". Only a tool-name header claims a Functionary region.
        if let Some(header) = line.strip_prefix(">>>")
            && plausible_fn_name(header.trim())
            && (!header.starts_with(char::is_whitespace)
                || header.trim() == "all"
                || lines
                    .peek()
                    .is_some_and(|line| line.trim_start().starts_with('{')))
        {
            if let Some(name) = name.take() {
                record_object_call(
                    &mut result,
                    name,
                    &body.join("\n"),
                    FUNCTIONARY_V32_MAX_CALLS,
                );
                body.clear();
            }
            if header.trim() != "all" {
                claimed = true;
                name = Some(header.trim());
            }
        } else if name.is_some() {
            // A block past the cap is dropped, so its body is not kept.
            if result.tool_calls.len() + result.errors.len() < FUNCTIONARY_V32_MAX_CALLS {
                body.push(line);
            }
        } else if content_is_read() {
            result.content.push_str(line);
            result.content.push('\n');
        }
    }
    if let Some(name) = name {
        record_object_call(
            &mut result,
            name,
            &body.join("\n"),
            FUNCTIONARY_V32_MAX_CALLS,
        );
    }
    result.content = result.content.trim().to_string();
    claimed.then_some(result)
}

/// Defensive caps mirroring the other families' (`QWEN3_CODER_MAX_CALLS` and
/// its siblings) on the calls plus errors of one Functionary v3.2 or Command
/// R reply (#4147).
pub(super) const FUNCTIONARY_V32_MAX_CALLS: usize = 1024;
pub(super) const COMMAND_R_MAX_CALLS: usize = 1024;

/// Record one `name` and `args` block as a call or an error, unless `result`
/// already holds `max` of them.
fn record_object_call(result: &mut ToolCallParseResult, name: &str, args: &str, max: usize) {
    if result.tool_calls.len() + result.errors.len() >= max {
        return;
    }
    if let Some(call) = object_call(name, args) {
        result.tool_calls.push(call);
    } else {
        result
            .errors
            .push("expected a function name and object arguments".into());
    }
}

/// Try parsing Command R7B format:
/// `Action: function_name\nAction Input: {"key": "val"}`
///
/// Multiple calls may appear sequentially, each starting with `Action:`. At
/// most [`COMMAND_R_MAX_CALLS`] calls plus errors are returned; the lines of
/// the calls past the cap are still call text, so the content does not
/// change.
pub fn try_command_r(text: &str) -> Option<ToolCallParseResult> {
    if !text.contains("Action:") || !text.contains("Action Input:") {
        return None;
    }
    let mut result = ToolCallParseResult::none(String::new());
    result.format = Some(ToolCallFormat::CommandR);
    let mut pending = None;
    let mut claimed = false;
    for line in text.lines() {
        if let Some(name) = line.trim().strip_prefix("Action:")
            && (name.trim().is_empty() || plausible_fn_name(name.trim()))
        {
            if pending.replace(name.trim()).is_some()
                && result.tool_calls.len() + result.errors.len() < COMMAND_R_MAX_CALLS
            {
                result.errors.push("missing Action Input".into());
            }
        } else if let Some(args) = line.trim().strip_prefix("Action Input:")
            && let Some(name) = pending.take()
        {
            claimed = true;
            record_object_call(&mut result, name, args, COMMAND_R_MAX_CALLS);
        } else if content_is_read() {
            result.content.push_str(line);
            result.content.push('\n');
        }
    }
    if pending.is_some() && result.tool_calls.len() + result.errors.len() < COMMAND_R_MAX_CALLS {
        result.errors.push("missing Action Input".into());
    }
    result.content = result.content.trim().to_string();
    claimed.then_some(result)
}

/// Try parsing Granite 3.3 format:
/// `<response><tool_call>{"name": ..., "arguments": ...}</tool_call></response>`
///
/// Claims a reply only when a `<response>` wraps a JSON `<tool_call>`
/// ([`wrapper_tags::granite_wrapper`]), and parses its calls as Hermes does.
/// The wrapper tags are dropped from each prose gap, the way the stream
/// filter strips them; any other `<response>` is text (#3973). Granite's
/// native `<|tool_call|>[...]` list, also [`ToolCallFormat::Granite`], is
/// parsed by `granite_native` just ahead of this in the dispatcher (#4018).
pub fn try_granite(text: &str) -> Option<ToolCallParseResult> {
    let tags = wrapper_tags::granite_tag_ranges(text, false);
    if tags.is_empty() {
        return None;
    }
    // `try_hermes` declines the reply by its first `<tool_call>` body.
    let start = text.find("<tool_call>")?;
    let body = text[start + "<tool_call>".len()..].trim_start();
    if body.starts_with("<function=") || body.starts_with("<invoke ") {
        return None;
    }
    let base = text.as_ptr() as usize;
    let mut prose = wrapper_tags::GraniteProse::default();
    Some(tagged_calls_at(
        text,
        start,
        "<tool_call>",
        "</tool_call>",
        ToolCallFormat::Granite,
        parse_hermes_json,
        |content, gap| {
            if !content_is_read() {
                return;
            }
            // Every gap is a slice of `text`; its offset places the tags.
            let from = gap.as_ptr() as usize - base;
            prose.push(content, text, from..from + gap.len());
        },
        unterminated_hermes_call,
    ))
}

/// Try parsing Gemma 4 format:
/// `<|tool_call>call:function_name{key:<|"|>val<|"|>}<tool_call|>`
///
/// The pipe-delimited tags (`<|tool_call>` / `<tool_call|>`) distinguish this
/// format from Hermes's `<tool_call>` tag.  Multiple tool calls may appear
/// sequentially.  String values are delimited by `<|"|>` markers; non-string
/// values (numbers, booleans, null) are written without delimiters.
pub fn try_gemma4(text: &str) -> Option<ToolCallParseResult> {
    let mut result = tagged_calls(
        text,
        "<|tool_call>",
        "<tool_call|>",
        ToolCallFormat::Gemma4,
        parse_gemma4_block,
    )?;
    if !content_is_read() {
        return Some(result);
    }
    result.content = result
        .content
        .replace("<turn|>", "")
        .replace("<|turn>", "")
        .replace("<|think|>", "")
        .replace("<channel|>", "")
        .replace("<|channel>", "")
        .trim()
        .to_string();
    Some(result)
}

/// Parse a single Gemma 4 tool call block: `call:function_name{args_body}`
fn parse_gemma4_block(block: &str) -> Option<ParsedToolCall> {
    // Must start with "call:"
    let rest = block.strip_prefix("call:")?;

    // Find the opening brace for arguments
    let brace_pos = rest.find('{')?;
    let name = rest[..brace_pos].trim().to_string();
    if name.is_empty() {
        return None;
    }

    let args_with_brace = rest[brace_pos..].trim();
    let arguments = gemma4_args_to_json(args_with_brace)?;

    // Validate that the constructed JSON is well-formed before returning.
    // The Gemma4 format is built by string concatenation, so a malformed
    // model output could produce invalid JSON.  Other format parsers rely
    // on serde_json to parse the original text; we do the equivalent here.
    serde_json::from_str::<serde_json::Value>(&arguments).ok()?;

    Some(ParsedToolCall {
        name,
        arguments,
        id: None,
    })
}

/// Convert Gemma 4 argument syntax to a valid JSON object string.
///
/// Input format: `{key:<|"|>string_val<|"|>, key2:42, key3:true}`
/// Output format: `{"key":"string_val","key2":42,"key3":true}`
fn gemma4_args_to_json(args: &str) -> Option<String> {
    // Strip outer braces
    let inner = args.strip_prefix('{')?.strip_suffix('}')?.trim();

    if inner.is_empty() {
        return Some("{}".to_string());
    }

    // Replace the string delimiter with a placeholder that won't appear
    // in normal text, making it easy to detect string boundaries.
    let normalised = inner.replace("<|\"|>", STR_DELIM);

    let pairs = split_top_level_commas(&normalised);
    let mut json_pairs: Vec<String> = Vec::with_capacity(pairs.len());

    for pair in pairs {
        let pair = pair.trim();
        if pair.is_empty() {
            continue;
        }

        // Split on the first `:` to get key and value
        let colon_pos = pair.find(':')?;
        let key = pair[..colon_pos].trim();
        let value_raw = pair[colon_pos + 1..].trim();

        if key.is_empty() {
            return None;
        }
        let json_key = format!("\"{}\"", escape_json_string(key));

        let json_value = if value_raw.starts_with(STR_DELIM) {
            // String value: strip delimiters and JSON-escape the content
            let without_open = value_raw.strip_prefix(STR_DELIM)?;
            let content = without_open.strip_suffix(STR_DELIM)?;
            format!("\"{}\"", escape_json_string(content))
        } else if value_raw.starts_with('{') {
            // Nested object: recurse
            // Restore the original delimiters before recursing
            let restored = value_raw.replace(STR_DELIM, "<|\"|>");
            gemma4_args_to_json(&restored)?
        } else if value_raw.starts_with('[') {
            // Array: restore delimiters and parse via serde_json
            let restored = value_raw.replace(STR_DELIM, "<|\"|>");
            gemma4_array_to_json(&restored)?
        } else {
            // Number, boolean, null — pass through as-is
            value_raw.to_string()
        };

        json_pairs.push(format!("{json_key}:{json_value}"));
    }

    Some(format!("{{{}}}", json_pairs.join(",")))
}

/// Escape a string for inclusion inside JSON double quotes.
fn escape_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Convert a Gemma 4 array literal to a JSON array string.
///
/// Arrays use the same `<|"|>` string escaping as objects.
fn gemma4_array_to_json(arr: &str) -> Option<String> {
    let inner = arr.strip_prefix('[')?.strip_suffix(']')?.trim();
    if inner.is_empty() {
        return Some("[]".to_string());
    }

    let normalised = inner.replace("<|\"|>", STR_DELIM);
    let items = split_top_level_commas(&normalised);
    let mut json_items: Vec<String> = Vec::with_capacity(items.len());

    for item in items {
        let item = item.trim();
        if item.starts_with(STR_DELIM) {
            let without_open = item.strip_prefix(STR_DELIM)?;
            let content = without_open.strip_suffix(STR_DELIM)?;
            json_items.push(format!("\"{}\"", escape_json_string(content)));
        } else if item.starts_with('{') {
            let restored = item.replace(STR_DELIM, "<|\"|>");
            json_items.push(gemma4_args_to_json(&restored)?);
        } else if item.starts_with('[') {
            let restored = item.replace(STR_DELIM, "<|\"|>");
            json_items.push(gemma4_array_to_json(&restored)?);
        } else {
            json_items.push(item.to_string());
        }
    }

    Some(format!("[{}]", json_items.join(",")))
}

/// Split a comma-separated sequence at the top level only
/// (i.e., not inside `{}`, `[]` brackets, or string delimiters).
///
/// String regions are bounded by the [`STR_DELIM`] placeholder that
/// `gemma4_args_to_json` / `gemma4_array_to_json` / `function_gemma_arguments`
/// substitute for their respective original string markers (`<|"|>` for
/// Gemma 4, `<escape>` for function-calling Gemma). Commas inside string
/// regions are ignored.
fn split_top_level_commas(s: &str) -> Vec<&str> {
    let delim_bytes = STR_DELIM.as_bytes();

    let mut parts = Vec::new();
    let mut depth: i32 = 0;
    let mut in_string = false;
    let mut last = 0;

    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        // Check for string delimiter boundary
        if i + delim_bytes.len() <= bytes.len() && &bytes[i..i + delim_bytes.len()] == delim_bytes {
            in_string = !in_string;
            i += delim_bytes.len();
            continue;
        }

        if !in_string {
            match bytes[i] {
                b'{' | b'[' => depth += 1,
                b'}' | b']' => depth -= 1,
                b',' if depth == 0 => {
                    parts.push(&s[last..i]);
                    last = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if last < s.len() {
        parts.push(&s[last..]);
    }
    parts
}

/// Try parsing the function-calling Gemma variant's tool-call format:
/// `<start_function_call>call:name{key:value, key2:<escape>text<escape>}<end_function_call>`
///
/// Distinct from [`try_gemma4`]: different wrapper markers
/// (`<start_function_call>` / `<end_function_call>` rather than
/// `<|tool_call>` / `<tool_call|>`) and a different string-escaping
/// convention (`<escape>...<escape>` rather than `<|"|>...<|"|>`). The
/// `call:name{...}` call syntax itself is shared with Gemma 4, so the block
/// scanning below mirrors [`try_gemma4`]'s structure while
/// [`function_gemma_arguments`] handles the format-specific argument syntax.
pub fn try_function_gemma(text: &str) -> Option<ToolCallParseResult> {
    tagged_calls(
        text,
        "<start_function_call>",
        "<end_function_call>",
        ToolCallFormat::FunctionGemma,
        parse_function_gemma_block,
    )
}

/// Parse a single function-calling Gemma call block: `call:function_name{args_body}`.
///
/// The format spec describes the call shape as the dotall regex
/// `call:(\w+)\{(.*?)\}`, but a literal non-greedy `(.*?)` capture stops at
/// the *first* `}` in the block, which truncates early when an
/// `<escape>...<escape>` argument value itself contains an unescaped `}`
/// (e.g. `key:<escape>hello, {world}<escape>`). Since the block is already
/// bounded by the caller's `<start_function_call>` / `<end_function_call>`
/// markers with nothing trailing the call's own closing brace, this mirrors
/// [`parse_gemma4_block`]'s more robust approach instead: take the first `{`
/// as the start of the argument body and the *last* `}` in the (trimmed)
/// block as its end, so embedded braces inside an escaped literal cannot
/// truncate the capture early.
fn parse_function_gemma_block(block: &str) -> Option<ParsedToolCall> {
    let rest = block.strip_prefix("call:")?;

    let brace_pos = rest.find('{')?;
    let name = rest[..brace_pos].trim().to_string();
    if name.is_empty() {
        return None;
    }

    let args_with_brace = rest[brace_pos..].trim();
    let inner = args_with_brace.strip_prefix('{')?.strip_suffix('}')?;

    Some(ParsedToolCall {
        name,
        arguments: function_gemma_arguments(inner)?,
        id: None,
    })
}

/// Build the JSON `arguments` object from a function-calling Gemma call's raw
/// argument text (the body between the braces in `call:name{...}`).
///
/// Arguments are comma-separated `key:value` pairs, split at the top level
/// via [`split_top_level_commas`], the same string-aware splitter Gemma 4
/// uses, after swapping this format's `<escape>...<escape>` literal-string
/// delimiter for the splitter's internal [`STR_DELIM`] marker. A value is
/// either an escaped literal (kept verbatim; it may itself contain commas
/// and braces) or a bare token parsed as JSON, falling back to a raw string
/// when it is not valid JSON.
fn function_gemma_arguments(args_raw: &str) -> Option<String> {
    const ESCAPE_TAG: &str = "<escape>";

    let normalised = args_raw.replace(ESCAPE_TAG, STR_DELIM);
    let pairs = split_top_level_commas(&normalised);

    let mut map = serde_json::Map::with_capacity(pairs.len());
    for pair in pairs {
        let pair = pair.trim();
        if pair.is_empty() {
            continue;
        }

        let colon_pos = pair.find(':')?;
        let key = pair[..colon_pos].trim();
        let value_raw = pair[colon_pos + 1..].trim();
        if key.is_empty() || value_raw.is_empty() {
            return None;
        }

        let value = if let Some(without_open) = value_raw.strip_prefix(STR_DELIM) {
            // Escaped literal string: the content may itself contain commas
            // and braces, so it is kept verbatim rather than re-parsed.
            let content = without_open.strip_suffix(STR_DELIM)?;
            serde_json::Value::String(content.to_string())
        } else {
            // Bare token: parse as JSON (covers numbers, booleans, null,
            // and nested objects/arrays), falling back to a raw string.
            serde_json::from_str::<serde_json::Value>(value_raw)
                .unwrap_or_else(|_| serde_json::Value::String(value_raw.to_string()))
        };

        map.insert(key.to_string(), value);
    }

    serde_json::to_string(&map).ok()
}

/// MiniCPM5 function-call opener and closer: the chat template emits
/// `<function name="NAME"><param name="KEY">VALUE</param></function>`.
pub(super) const MINICPM5_FN_OPEN: &str = "<function name=";
pub(super) const MINICPM5_FN_CLOSE: &str = "</function>";
// Literal closing tags in a parameter's CDATA are data, even when
// generation stops before the final CDATA terminator.
fn minicpm5_close(text: &str, close: &str) -> Option<usize> {
    let mut offset = 0;
    while let Some(pos) = text[offset..].find('<') {
        offset += pos;
        let tail = &text[offset..];
        if tail.starts_with(close) {
            return Some(offset);
        }
        if tail.starts_with("<![CDATA[") {
            offset += tail.find("]]>")? + 3;
        } else {
            offset += 1;
        }
    }
    None
}

const MINICPM5_MAX_CALLS: usize = 1024;
const MINICPM5_MAX_PARAMS_PER_CALL: usize = 1024;

/// Try parsing MiniCPM5 native XML tool calls:
/// `<function name="fn"><param name="k">v</param></function>`.
///
/// The chat template wraps parameter values containing `<`, `&` or a newline
/// in `<![CDATA[...]]>`; the wrapper is stripped and the inner text kept
/// verbatim while XML entities outside CDATA decode (as ElementTree does
/// upstream). Values are typed through [`minicpm5_parse_value`]: a declared
/// `string` keeps the text, otherwise a JSON parse, then a Python-literal
/// retry, then the text. Regions of the reply that hold calls are removed from
/// `content`, leaving the prose around them.
pub fn try_minicpm5(text: &str, tools: Option<&[Tool]>) -> Option<ToolCallParseResult> {
    let first = text.find(MINICPM5_FN_OPEN)?;
    let keep_content = content_is_read();
    let mut content = String::with_capacity(if keep_content { first } else { 0 });
    let mut calls = Vec::new();
    let mut errors = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel) = text[cursor..].find(MINICPM5_FN_OPEN) {
        if calls.len() + errors.len() >= MINICPM5_MAX_CALLS {
            break;
        }
        let start = cursor + rel;
        if keep_content {
            content.push_str(&text[cursor..start]);
        }
        let after_tag = start + MINICPM5_FN_OPEN.len();
        let Some(gt_rel) = text[after_tag..].find('>') else {
            errors.push("unterminated function tag".to_string());
            cursor = text.len();
            break;
        };
        let raw_name = &text[after_tag..after_tag + gt_rel];
        let function_name = extract_quoted_name(raw_name);
        let body_start = after_tag + gt_rel + 1;
        let (body, next) = match minicpm5_close(&text[body_start..], MINICPM5_FN_CLOSE) {
            Some(end) => (
                &text[body_start..body_start + end],
                body_start + end + MINICPM5_FN_CLOSE.len(),
            ),
            None => (&text[body_start..], text.len()),
        };
        cursor = next;
        if function_name.is_empty() {
            errors.push("missing function name in function tag".to_string());
            continue;
        }
        let fn_schema = minimax_m3_function_schema(tools, &function_name);
        let arguments = extract_minicpm5_parameters(body, fn_schema);
        calls.push(ParsedToolCall {
            name: function_name,
            arguments,
            id: None,
        });
    }
    if keep_content {
        content.push_str(&text[cursor..]);
    }

    Some(ToolCallParseResult {
        format: Some(ToolCallFormat::MiniCPM5),
        tool_calls: calls,
        content: content.trim().to_string(),
        reasoning_content: None,
        errors,
    })
}

/// Parse all `<param name="k">v</param>` tags inside a MiniCPM5 function body.
fn extract_minicpm5_parameters(body: &str, fn_schema: Option<&serde_json::Value>) -> String {
    const PARAM_OPEN: &str = "<param name=";
    const PARAM_CLOSE: &str = "</param>";
    let mut pairs: Vec<(String, serde_json::Value)> = Vec::new();
    let mut remaining = body;

    while let Some(start) = remaining.find(PARAM_OPEN) {
        if pairs.len() >= MINICPM5_MAX_PARAMS_PER_CALL {
            break;
        }
        let after_tag = start + PARAM_OPEN.len();
        let Some(gt_pos) = remaining[after_tag..].find('>') else {
            break;
        };
        let param_name = extract_quoted_name(&remaining[after_tag..after_tag + gt_pos]);
        let value_start = after_tag + gt_pos + 1;
        let raw_value = match minicpm5_close(&remaining[value_start..], PARAM_CLOSE) {
            Some(end) => {
                let v = &remaining[value_start..value_start + end];
                remaining = &remaining[value_start + end + PARAM_CLOSE.len()..];
                v
            }
            None => {
                let v = &remaining[value_start..];
                remaining = "";
                v
            }
        };
        if param_name.is_empty() {
            continue;
        }
        // ElementTree decodes entities and CDATA and never strips text spaces;
        // the upstream parser passes `param.text` through unchanged.
        let value = minicpm5_value_text(raw_value);
        let json_value = minicpm5_parse_value(&value, kv_param_schema(fn_schema, &param_name));
        pairs.push((param_name, json_value));
    }

    let mut map = serde_json::Map::with_capacity(pairs.len());
    for (k, v) in pairs {
        map.insert(k, v);
    }
    serde_json::to_string(&serde_json::Value::Object(map)).unwrap_or_else(|_| "{}".to_string())
}

/// MiniCPM5 value typing, mirroring upstream `minicpm5._parse_value`: a declared
/// `string` (or a list type that contains `string`) keeps the text; any other
/// type is decoded with a JSON parse, then a Python-literal loosened parse, and
/// finally kept as the text the model wrote.
// Used by: extract_minicpm5_parameters
fn minicpm5_parse_value(raw: &str, schema: Option<&serde_json::Value>) -> serde_json::Value {
    if let Some(schema) = schema {
        let keeps_string = match schema.get("type") {
            Some(serde_json::Value::String(t)) => t == "string",
            Some(serde_json::Value::Array(items)) => {
                items.iter().any(|v| v.as_str() == Some("string"))
            }
            _ => false,
        };
        if keeps_string {
            return serde_json::Value::String(raw.to_string());
        }
    }
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(raw) {
        return value;
    }
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(&kimi_k2_loosen_literal(raw)) {
        return value;
    }
    serde_json::Value::String(raw.to_string())
}

/// Decode XML entities in a MiniCPM5 value and unwrap `<![CDATA[...]]>` with its
/// content kept literal. Mirrors what ElementTree gives upstream: character
/// references outside CDATA decode, CDATA content does not; text is not trimmed.
// Used by: extract_minicpm5_parameters
fn minicpm5_value_text(raw: &str) -> String {
    const CDATA_OPEN: &str = "<![CDATA[";
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    loop {
        match rest.find(CDATA_OPEN) {
            Some(idx) => {
                out.push_str(&decode_xml_entities(&rest[..idx]));
                let after = &rest[idx + CDATA_OPEN.len()..];
                match after.find("]]>") {
                    Some(end) => {
                        out.push_str(&after[..end]);
                        rest = &after[end + 3..];
                    }
                    None => {
                        out.push_str(after);
                        break;
                    }
                }
            }
            None => {
                out.push_str(&decode_xml_entities(rest));
                break;
            }
        }
    }
    out
}

/// Decode the XML character entities an XML parser accepts (`&amp;`, `&lt;`,
/// `&gt;`, `&quot;`, `&apos;`, `&#N;`, `&#xN;`). An unrecognized or unterminated
/// reference stays literal. The scan looks only a bounded window past `&` so a
/// run of bare ampersands stays linear.
// Used by: minicpm5_value_text
fn decode_xml_entities(text: &str) -> String {
    const MAX_ENTITY_LEN: usize = 16;
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 1..];
        // The window ends on a char boundary (at most MAX_ENTITY_LEN bytes past
        // `&`), so a multibyte value is never split.
        let mut window_end = 0usize;
        for (i, ch) in after.char_indices() {
            if i > MAX_ENTITY_LEN {
                break;
            }
            window_end = i + ch.len_utf8();
            if ch == ';' {
                break;
            }
        }
        let window = &after[..window_end];
        let decoded = window
            .find(';')
            .filter(|&end| end <= MAX_ENTITY_LEN)
            .and_then(|end| xml_entity(&window[..end]).map(|ch| (ch, end)));
        if let Some((ch, end)) = decoded {
            out.push(ch);
            rest = &after[end + 1..];
        } else {
            out.push('&');
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn xml_entity(name: &str) -> Option<char> {
    match name {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        _ => {
            let digits = name.strip_prefix('#')?;
            let value = match digits
                .strip_prefix('x')
                .or_else(|| digits.strip_prefix('X'))
            {
                Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                None => digits.parse::<u32>().ok()?,
            };
            char::from_u32(value)
        }
    }
}

/// Maximum number of `<invoke>` blocks the MiniMax M2 parser will accept from a
/// single model output. Caps memory amplification when an adversarial model
/// emits a long run of well-formed open tags. Real models emit at most a handful
/// of parallel calls; 1024 leaves room for pathological-but-legitimate behavior
/// while preventing a 100k-call DoS.
const MINIMAX_M2_MAX_CALLS: usize = 1024;
/// Same idea for `<parameter>` tags inside one `<invoke>` body.
const MINIMAX_M2_MAX_PARAMS_PER_CALL: usize = 1024;

/// Try parsing MiniMax M2 format:
/// `<invoke name="fn_name"><parameter name="k">v</parameter></invoke>`
///
/// Multiple `<invoke>` blocks may appear sequentially for parallel tool calls.
///
/// `tools` supplies the per-function JSON schema each parameter value is typed
/// by: a `string`-typed parameter keeps its raw text (`02134` stays `"02134"`),
/// an `integer`-typed one accepts a zero-fraction float literal, and a value
/// that fits neither its declared type nor a JSON literal stays a string, so a
/// call is never dropped. A parameter with no schema entry keeps the text the
/// model wrote, except the bare `null` (upstream gives it the type
/// `["string"]`).
///
/// Mirrors the upstream Python rewrite in mlx-lm PR #1171 (commit 6d11468).
pub fn try_minimax_m2(text: &str, tools: Option<&[Tool]>) -> Option<ToolCallParseResult> {
    let invoke_open = "<invoke name=";
    let invoke_close = "</invoke>";

    let first = text.find(invoke_open)?;
    // Every call region is dropped, as the stream filter suppresses it, and
    // the prose around the regions stays (#3973).
    let content = parser_content(|| wrapper_tags::minimax_content(text));

    let mut calls = Vec::new();
    let mut errors = Vec::new();
    let mut remaining = &text[first..];

    while let Some(start) = remaining.find(invoke_open) {
        if calls.len() + errors.len() >= MINIMAX_M2_MAX_CALLS {
            break;
        }
        let after_tag = start + invoke_open.len();

        // Extract the function name (inside quotes or until ">").
        // Use if-let instead of `?` so that a trailing malformed
        // `<invoke name=` (without a closing `>`) does not discard
        // already-parsed calls — same fix pattern as `try_functionary_v31`.
        let Some(name_end) = remaining[after_tag..].find('>') else {
            errors.push("unterminated invoke tag".to_string());
            break;
        };
        let raw_name = &remaining[after_tag..after_tag + name_end];
        let function_name = extract_quoted_name(raw_name);
        if function_name.is_empty() {
            errors.push("missing function name in invoke tag".to_string());
            remaining = &remaining[after_tag + name_end + 1..];
            continue;
        }

        // Everything up to </invoke> is the body
        let body_start = after_tag + name_end + 1; // skip '>'
        let body_end = remaining[body_start..].find(invoke_close);

        let body = if let Some(end_offset) = body_end {
            let b = &remaining[body_start..body_start + end_offset];
            remaining = &remaining[body_start + end_offset + invoke_close.len()..];
            b
        } else {
            // No closing </invoke>: take the rest as the body
            let b = &remaining[body_start..];
            remaining = "";
            b
        };

        let fn_schema = minimax_m3_function_schema(tools, &function_name);
        let arguments = extract_minimax_parameters(body, fn_schema);
        calls.push(ParsedToolCall {
            name: function_name,
            arguments,
            id: None,
        });
    }

    Some(ToolCallParseResult {
        format: Some(ToolCallFormat::MinimaxM2),
        tool_calls: calls,
        content,
        reasoning_content: None,
        errors,
    })
}

/// Extract the name from a possibly-quoted attribute value.
///
/// Handles `"fn_name"`, `'fn_name'`, or bare `fn_name`.  Requires `s.len()
/// >= 2` before stripping outer quotes, otherwise a single lone quote
/// character would panic on the `s[1..s.len() - 1]` slice (`1..0`).
fn extract_quoted_name(s: &str) -> String {
    let s = s.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

/// Match a Qwen3-Coder tag name starting right after `<function=` or
/// `<parameter=`. Mirrors upstream mlx-lm's `\s*([^\s<>]+)>?`: the name stops
/// at the first whitespace, `<` or `>`, and one trailing `>` is consumed when
/// present, so a model that drops the `>` (`<function=f\n<parameter=...`) does
/// not swallow the next tag into the name. A quoted name (`"fn"` / `'fn'`) keeps
/// the slice-to-`>` form via [`extract_quoted_name`] when its `>` comes before
/// the next `<`; otherwise it falls back to the unquoted rule. Bounding every
/// scan by the next `<` keeps a run of malformed openers linear (the O(N^2)
/// guard). Returns the name and the byte length consumed, or `None` when no
/// name can be matched.
pub(super) fn match_qwen_name(s: &str) -> Option<(String, usize)> {
    let lead = s.len() - s.trim_start().len();
    let rest = &s[lead..];
    if (rest.starts_with('"') || rest.starts_with('\''))
        && let Some(gt) = rest.find(['<', '>'])
        && rest[gt..].starts_with('>')
    {
        let name = extract_quoted_name(&rest[..gt]);
        return (!name.is_empty()).then_some((name, lead + gt + 1));
    }
    let end = rest
        .find(|c: char| c.is_whitespace() || c == '<' || c == '>')
        .unwrap_or(rest.len());
    // No terminator before end of input: the name is truncated mid-generation.
    if end == 0 || end == rest.len() {
        return None;
    }
    let mut consumed = lead + end;
    if rest[end..].starts_with('>') {
        consumed += 1;
    }
    let name = extract_quoted_name(&rest[..end]);
    (!name.is_empty()).then_some((name, consumed))
}

/// Parse all `<parameter name="k">v</parameter>` tags inside an `<invoke>` body.
///
/// Returns a JSON object string mapping parameter names to their typed values.
/// `fn_schema` is the called function's JSON-schema `parameters` object; each
/// value is typed by its declared type through [`coerce_xml_param`].
fn extract_minimax_parameters(body: &str, fn_schema: Option<&serde_json::Value>) -> String {
    let param_open = "<parameter name=";
    let param_close = "</parameter>";

    let mut pairs: Vec<(String, serde_json::Value)> = Vec::new();
    let mut remaining = body;

    while let Some(start) = remaining.find(param_open) {
        let after_tag = start + param_open.len();

        // Find the closing '>' of the opening tag.
        //
        // If there is no '>' anywhere in the remaining buffer, no well-formed
        // `<parameter name=key>val</parameter>` block can follow, so stop
        // scanning. Using `continue` here with `remaining = &remaining[after_tag..]`
        // would still match the next `<parameter name=` prefix in the body,
        // re-scan the buffer for '>' (and again find none), and repeat —
        // producing O(N^2) work in the number of malformed parameter prefixes.
        // An adversarial model output can pin a request handler thread for
        // many seconds this way; `break` matches the outer `try_minimax_m2`
        // loop's behavior for the analogous missing-'>' case.
        let Some(gt_pos) = remaining[after_tag..].find('>') else {
            break;
        };

        let raw_name = &remaining[after_tag..after_tag + gt_pos];
        let param_name = extract_quoted_name(raw_name);

        let value_start = after_tag + gt_pos + 1;
        let value_end = remaining[value_start..].find(param_close);

        let raw_value = if let Some(end_offset) = value_end {
            let v = &remaining[value_start..value_start + end_offset];
            remaining = &remaining[value_start + end_offset + param_close.len()..];
            v
        } else {
            let v = &remaining[value_start..];
            remaining = "";
            v
        };

        // Trim leading/trailing newlines (upstream behaviour)
        let mut raw_value = raw_value;
        if raw_value.starts_with('\n') {
            raw_value = &raw_value[1..];
        }
        if raw_value.ends_with('\n') {
            raw_value = &raw_value[..raw_value.len() - 1];
        }
        let raw_value = raw_value.trim();

        if !param_name.is_empty() {
            let json_value = coerce_xml_param(
                raw_value,
                kv_param_schema(fn_schema, &param_name),
                UntypedPolicy::KeepText,
            );
            pairs.push((param_name, json_value));
        }

        // Defensive cap: bound per-call parameter memory under adversarial output.
        if pairs.len() >= MINIMAX_M2_MAX_PARAMS_PER_CALL {
            break;
        }
    }

    // Build a JSON object from the collected pairs
    let mut map = serde_json::Map::with_capacity(pairs.len());
    for (k, v) in pairs {
        map.insert(k, v);
    }
    serde_json::to_string(&serde_json::Value::Object(map)).unwrap_or_else(|_| "{}".to_string())
}

/// What [`coerce_xml_param`] does with a value whose parameter has no usable
/// declared `type` (absent from `properties`, or a schema with no `type`).
/// Mirrors the upstream mlx-vlm XML parsers each grammar is ported from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UntypedPolicy {
    /// Keep the text the model wrote, except the bare `null` (MiniMax M2:
    /// upstream gives an undeclared parameter the type `["string"]`).
    KeepText,
    /// Keep text, except that an untyped JSON object or array literal decodes
    /// (Qwen3-Coder: upstream keeps scalars as text and decodes containers).
    KeepTextExceptContainers,
}

/// Convert a raw XML parameter value to JSON using its declared schema.
///
/// Two rules run ahead of the shared leaf coercion. Both are grounded in the
/// declared type rather than in the shape of the text, which is the difference
/// between this and the guesswork it replaced.
///
/// 1. The bare word `null` in any casing is JSON null: these grammars have no
///    other spelling for one, and both parsers have always emitted one here. A
///    parameter declared a plain `string` is the exception, because there the
///    declaration says the value is text and `null` is a legitimate query, ref
///    or filename. A type that explicitly admits null, as in
///    `{"type": ["string", "null"]}`, keeps the null.
/// 2. A parameter declared `boolean` also accepts the words the strict JSON
///    reading rejects: `yes`, `on`, `1` and their negatives, plus any casing of
///    `true` and `false`. The declaration is the basis the old schema-free
///    guess never had. Without it those words stay the strings the model wrote.
///
/// A parameter with no usable declared `type` follows `policy`: MiniMax M2 and
/// Qwen3-Coder keep the text the model wrote (Qwen3-Coder still decodes a
/// JSON object or array literal), each matching its upstream parser. A
/// declared `object`/`array` under Qwen3-Coder also accepts the Python dict
/// literal the chat template renders, and keeps the raw text when neither
/// parse succeeds, so a call is never dropped for being unparseable.
///
/// Everything else goes through the shared MiniMax M3 leaf coercion, so a
/// `string`-typed parameter keeps its raw text and a numeric one is typed by
/// its declaration. A value that fits neither its declared type nor a JSON
/// literal stays a string, so a call is never dropped for being unparseable.
///
/// The schema-free guesses this replaced are gone: `yes`/`on`, `no`/`off` and
/// `none`/`nil` are now the strings the model wrote unless a `boolean`
/// declaration says otherwise.
// Used by: try_minimax_m2, try_qwen3_coder, tool_calls::incremental
pub(super) fn coerce_xml_param(
    raw: &str,
    schema: Option<&serde_json::Value>,
    policy: UntypedPolicy,
) -> serde_json::Value {
    let unmasked = crate::server::qwen4_output_markers::unmask_xml_param(raw);
    let raw = unmasked.as_ref();
    let declared = schema.and_then(minimax_m3_schema_type);
    let keeps_raw_text =
        declared == Some(M3Type::Str) && !schema.is_some_and(schema_type_admits_null);
    if !keeps_raw_text && raw.eq_ignore_ascii_case("null") {
        return serde_json::Value::Null;
    }
    if declared == Some(M3Type::Boolean)
        && let Some(b) = loose_boolean_word(raw)
    {
        return serde_json::Value::Bool(b);
    }
    if declared.is_none() && !schema_names_allowed_values(schema) {
        return match policy {
            UntypedPolicy::KeepText => serde_json::Value::String(raw.to_string()),
            UntypedPolicy::KeepTextExceptContainers if schema.is_some() => {
                match serde_json::from_str(raw) {
                    Ok(value @ (serde_json::Value::Object(_) | serde_json::Value::Array(_))) => {
                        value
                    }
                    _ => serde_json::Value::String(raw.to_string()),
                }
            }
            UntypedPolicy::KeepTextExceptContainers => serde_json::Value::String(raw.to_string()),
        };
    }
    if policy == UntypedPolicy::KeepTextExceptContainers
        && matches!(declared, Some(M3Type::Object | M3Type::Array))
    {
        let value = minimax_m3_coerce_leaf(raw, schema);
        if value.as_str() == Some(raw)
            && let Some(schema) = schema
            && let Some(parsed) = minimax_m3_typed_coerce(&kimi_k2_loosen_literal(raw), schema)
        {
            return parsed;
        }
        return value;
    }
    minimax_m3_coerce_leaf(raw, schema)
}

/// Whether the schema constrains the value to listed members (`enum`, or an
/// `anyOf`/`oneOf` alternative): those are explicit declarations the shared
/// leaf coercion matches before any untyped-policy rule runs.
// Used by: coerce_xml_param
fn schema_names_allowed_values(schema: Option<&serde_json::Value>) -> bool {
    let Some(schema) = schema else {
        return false;
    };
    schema.get("enum").is_some_and(serde_json::Value::is_array)
        || ["anyOf", "oneOf"]
            .iter()
            .any(|key| schema.get(*key).is_some_and(serde_json::Value::is_array))
}

/// Whether [`coerce_xml_param`] returns `raw` unchanged as a JSON string for
/// every input under `schema`: a non-nullable `string` declaration with no
/// `enum`, `anyOf` or `oneOf` to redirect it. The incremental streamer (#2396)
/// streams exactly these values as JSON-escaped fragments; any other value is
/// coerced whole once it is complete.
// Used by: tool_calls::incremental
pub(super) fn xml_param_keeps_raw_string(schema: Option<&serde_json::Value>) -> bool {
    let Some(schema) = schema else {
        return false;
    };
    let redirected = schema.get("enum").is_some_and(serde_json::Value::is_array)
        || ["anyOf", "oneOf"]
            .iter()
            .any(|key| schema.get(*key).is_some_and(serde_json::Value::is_array));
    !redirected
        && minimax_m3_schema_type(schema) == Some(M3Type::Str)
        && !schema_type_admits_null(schema)
}

/// Whether a schema explicitly admits JSON null: a `type` array naming
/// `"null"` (`{"type": ["string", "null"]}`), or the OpenAPI 3.0 spelling
/// `"nullable": true` (mlx-vlm#2588). `nullable: false`, a non-boolean
/// `nullable` and a schema without it admit no null.
// Used by: coerce_xml_param, xml_param_keeps_raw_string (try_minimax_m2,
// try_qwen3_coder and tool_calls::incremental through those two)
fn schema_type_admits_null(schema: &serde_json::Value) -> bool {
    if schema.get("nullable") == Some(&serde_json::Value::Bool(true)) {
        return true;
    }
    match schema.get("type") {
        Some(serde_json::Value::Array(items)) => items.iter().any(|v| v.as_str() == Some("null")),
        _ => false,
    }
}

/// The boolean a `boolean`-declared parameter spells, including the words a
/// strict JSON reading rejects. Case-insensitive; `None` when the text is not
/// one of them, so the caller falls through to its declared-type path.
// Used by: coerce_xml_param
fn loose_boolean_word(raw: &str) -> Option<bool> {
    let raw = raw.trim();
    if ["true", "yes", "on", "1"]
        .iter()
        .any(|w| raw.eq_ignore_ascii_case(w))
    {
        return Some(true);
    }
    if ["false", "no", "off", "0"]
        .iter()
        .any(|w| raw.eq_ignore_ascii_case(w))
    {
        return Some(false);
    }
    None
}

// Defensive caps mirroring the MiniMax M2 parser: bound parallel-call and
// per-call parameter memory under adversarial model output.
pub(super) const QWEN3_CODER_MAX_CALLS: usize = 1024;
pub(super) const QWEN3_CODER_MAX_PARAMS_PER_CALL: usize = 1024;

/// Try parsing the Qwen3-Coder XML tool-call format:
///
/// ```text
/// <tool_call>
/// <function=NAME>
/// <parameter=KEY>
/// VALUE
/// </parameter>
/// </function>
/// </tool_call>
/// ```
///
/// This shares the `<function=...>` opener with Functionary v3.1 but differs in
/// the body: Qwen3-Coder emits `<parameter=key>val</parameter>` XML rather than a
/// JSON object. The dispatcher runs this parser *after* [`try_functionary_v31`],
/// which declines Qwen input because its non-JSON body fails the JSON-validity
/// check, so functionary calls are never stolen, and zero-parameter Qwen calls
/// (an empty `<function=NAME></function>` body) are still handled here.
///
/// The surrounding `<tool_call>` wrapper is not required: scanning for
/// `<function=` naturally skips it, matching Qwen3-Coder variants that omit it.
/// Text outside the call blocks (before, between and after them) is kept as
/// `content`, trimmed once at the end, so whitespace-only gaps contribute
/// nothing unless visible text follows them, as on the stream.
///
/// `tools` supplies the per-function JSON schema each parameter value is typed
/// by, exactly as in [`try_minimax_m2`]: a `string`-typed parameter keeps its
/// raw text rather than being guessed into a number or a boolean. A parameter
/// absent from `properties` keeps its text (only the bare `null` is null); an
/// entry without a `type` additionally decodes a JSON object or array, and a
/// declared `object`/`array` also accepts a Python dict literal.
pub fn try_qwen3_coder(text: &str, tools: Option<&[Tool]>) -> Option<ToolCallParseResult> {
    qwen3_coder_from(text, text.find("<function=")?, tools)
}

/// [`try_qwen3_coder`] from the `<function=` at byte `first`: the openers
/// before it are prose (#3968).
pub(super) fn qwen3_coder_from(
    text: &str,
    first: usize,
    tools: Option<&[Tool]>,
) -> Option<ToolCallParseResult> {
    const WRAP_CLOSE: &str = "</tool_call>";
    let fn_open = "<function=";
    let fn_close = "</function>";

    let mut search = first;

    // Prose before, between and after the call blocks is content, as the
    // stream delivers it (#3951). A bare block runs from `<function=`
    // through `</function>` and a directly following `</tool_call>`. A block
    // opened by a `<tool_call>` wrapper runs through the next `</tool_call>`
    // (or the end of the text), as the stream suppresses it, so neither
    // wrapper tag nor anything inside it (a nameless opener's body, a
    // second function, stray text after `</function>`) leaks into content.
    // Between and after blocks, wrapper tags outside any call are dropped
    // as the stream drops them (`push_qwen_prose`).
    let wrap_end = |from: usize| {
        text[from..]
            .find(WRAP_CLOSE)
            .map_or(text.len(), |close| from + close + WRAP_CLOSE.len())
    };
    let mut content = String::new();
    let mut prose = 0;
    let mut first_gap = true;
    let mut capped = false;
    let mut calls = Vec::new();
    let mut errors = Vec::new();

    while let Some(rel) = text[search..].find(fn_open) {
        let start = search + rel;
        if calls.len() + errors.len() >= QWEN3_CODER_MAX_CALLS {
            // Past the cap the rest of the text is dropped from the opener
            // on, which is where the stream filter stops emitting too.
            if start >= prose {
                let first = std::mem::take(&mut first_gap);
                push_qwen_prose(&mut content, &text[prose..start], first);
            }
            capped = true;
            break;
        }
        // An opener inside an earlier block's wrapper, or inside a hidden
        // later-family region (`start < prose`), has no prose in front of it
        // and no wrapper of its own.
        let gap = if start >= prose {
            let first = std::mem::take(&mut first_gap);
            push_qwen_prose(&mut content, &text[prose..start], first)
        } else {
            GapEnd::Open
        };
        if let GapEnd::Hidden(region) = gap {
            let region = prose + region;
            prose = later_family_region_end(&text[region..]).map_or(text.len(), |n| region + n);
        }
        let wrapped = gap == GapEnd::Wrapped;
        let name_start = start + fn_open.len();
        // if-let rather than `?` so a single malformed `<function=` opener
        // with no matchable name does not discard already-parsed calls.
        let Some((function_name, consumed)) = match_qwen_name(&text[name_start..]) else {
            errors.push("missing or incomplete function name".to_string());
            // The unmatchable name (a truncated one runs to the end of the
            // text) is markup, not prose, and so is the rest of a wrapped
            // block; the scan for the next opener still resumes right after
            // `<function=`.
            prose = if wrapped {
                wrap_end(name_start)
            } else {
                prose.max(name_start + qwen_nameless_run(&text[name_start..]))
            };
            search = name_start;
            continue;
        };

        let body_start = name_start + consumed;
        // A wrapped block ends at its wrapper's `</tool_call>`, as the
        // stream filter's tool-call block does: a `</function>` that is
        // missing or comes after it does not extend the block, so the text
        // after the wrapper is prose (#4078). The close is searched only up
        // to that bound.
        let limit = if wrapped {
            text[body_start..]
                .find(WRAP_CLOSE)
                .map_or(text.len(), |close| body_start + close)
        } else {
            text.len()
        };
        let (body, mut end) = match text[body_start..limit].find(fn_close) {
            Some(offset) => (
                &text[body_start..body_start + offset],
                body_start + offset + fn_close.len(),
            ),
            // No closing </function>: take the rest of the block as the body.
            None => (&text[body_start..limit], limit),
        };
        let after = text[end..].trim_start();
        let closed = after.starts_with(WRAP_CLOSE);
        if closed {
            end = text.len() - after.len() + WRAP_CLOSE.len();
        }
        prose = if wrapped && !closed {
            wrap_end(end)
        } else {
            prose.max(end)
        };
        search = end;

        if !function_name.is_empty() {
            let fn_schema = minimax_m3_function_schema(tools, &function_name);
            let arguments = extract_qwen_parameters(body, fn_schema);
            calls.push(ParsedToolCall {
                name: function_name,
                arguments,
                id: None,
            });
        }
    }
    if !capped {
        push_qwen_prose(&mut content, &text[prose..], first_gap);
    }

    Some(ToolCallParseResult {
        format: Some(ToolCallFormat::Qwen3Coder),
        tool_calls: calls,
        content: content.trim().to_string(),
        reasoning_content: None,
        errors,
    })
}

/// Bytes after `<function=` that a nameless (unmatchable) bare opener spans:
/// leading whitespace, the run up to the next whitespace, `<` or `>`, and
/// one `>` right after it. The final parse drops them as markup, and the
/// stream filter drops the same bytes (`StreamFilter`, #3959).
pub(super) fn qwen_nameless_run(rest: &str) -> usize {
    let lead = rest.len() - rest.trim_start().len();
    let run = rest[lead..]
        .find(|c: char| c.is_whitespace() || c == '<' || c == '>')
        .map_or(rest.len(), |end| lead + end);
    run + usize::from(rest[run..].starts_with('>'))
}

/// [`match_qwen_name`] on `s` once no later text can change its result, or
/// `None` while it can: the name (after leading whitespace) has not reached
/// its terminator yet, or a quoted name has not reached its `<` or `>`.
/// Shared by the incremental streamer and the stream filter, so both decide
/// a name where the final parse would.
pub(super) fn decide_qwen_name(s: &str) -> Option<Option<(String, usize)>> {
    let rest = s.trim_start();
    if rest.is_empty() {
        return None;
    }
    let decidable = if rest.starts_with('"') || rest.starts_with('\'') {
        rest.contains(['<', '>'])
    } else {
        rest.contains(|c: char| c.is_whitespace() || c == '<' || c == '>')
    };
    decidable.then(|| match_qwen_name(s))
}

/// How a prose gap passed to [`push_qwen_prose`] ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GapEnd {
    /// In ordinary prose.
    Open,
    /// Inside an unclosed `<tool_call>`, which wraps the opener that follows
    /// the gap (or, after the last call, runs to the end of the text as the
    /// stream's unclosed tool-call block does).
    Wrapped,
    /// Inside a later-family call region (Pythonic `<|tool_call_start|>`,
    /// Llama 3.x `<|python_tag|>`) opened at this byte of the gap and not
    /// ended within it: the stream suppresses through its end marker
    /// ([`later_family_region_end`]) or the end of the text.
    Hidden(usize),
}

/// Append the prose of `gap`, text outside every Qwen3-Coder call block, to
/// `content`, dropping what the stream filter suppresses there: a stray
/// `</tool_call>`, a `<tool_call>...</tool_call>` block that holds no
/// `<function=` call, and a Pythonic or Llama 3.x call region through its
/// end marker (#3968). One pass over the `<` bytes of `gap`, so a reply full
/// of stray wrapper tags or regions stays linear.
///
/// The gap before the reply's first call (`first`) also drops a stray
/// `</minimax:tool_call>`, which the stream strips as an exit marker until a
/// call decides the reply (#4019).
fn push_qwen_prose(content: &mut String, gap: &str, first: bool) -> GapEnd {
    const WRAP_OPEN: &str = "<tool_call>";
    const WRAP_CLOSE: &str = "</tool_call>";
    // The scan decides where the gap ends either way; only the copies are
    // skipped when nothing reads the content.
    let keeps_content = content_is_read();
    let keep = |content: &mut String, prose: &str| {
        if keeps_content {
            content.push_str(prose);
        }
    };
    let mut emit = 0;
    let mut at = 0;
    while let Some(rel) = gap[at..].find('<') {
        let pos = at + rel;
        let tail = &gap[pos..];
        let stray = if tail.starts_with(WRAP_CLOSE) {
            Some(WRAP_CLOSE)
        } else if first && tail.starts_with(wrapper_tags::MINIMAX_BLOCK_CLOSE) {
            Some(wrapper_tags::MINIMAX_BLOCK_CLOSE)
        } else {
            None
        };
        if let Some(stray) = stray {
            keep(content, &gap[emit..pos]);
            at = pos + stray.len();
            emit = at;
        } else if tail.starts_with(WRAP_OPEN) {
            keep(content, &gap[emit..pos]);
            let body = pos + WRAP_OPEN.len();
            let Some(close) = gap[body..].find(WRAP_CLOSE) else {
                return GapEnd::Wrapped;
            };
            at = body + close + WRAP_CLOSE.len();
            emit = at;
        } else if let Some(open) = LATER_FAMILY_OPENERS
            .iter()
            .find(|open| tail.starts_with(*open))
        {
            keep(content, &gap[emit..pos]);
            let body = pos + open.len();
            let Some(end) = later_family_region_end(&gap[body..]) else {
                return GapEnd::Hidden(pos);
            };
            at = body + end;
            emit = at;
        } else {
            at = pos + 1;
        }
    }
    keep(content, &gap[emit..]);
    GapEnd::Open
}

/// [`push_qwen_prose`] for a gap that follows a suppressed call block, where
/// the previous gap ended in `entry`: an open `<tool_call>` wrapper hides the
/// gap through its `</tool_call>`, and an open later-family region through
/// its end marker, before ordinary prose resumes.
fn push_qwen_prose_after(content: &mut String, gap: &str, entry: GapEnd, first: bool) -> GapEnd {
    const WRAP_CLOSE: &str = "</tool_call>";
    let resume = match entry {
        GapEnd::Open => 0,
        GapEnd::Wrapped => match gap.find(WRAP_CLOSE) {
            Some(close) => close + WRAP_CLOSE.len(),
            None => return GapEnd::Wrapped,
        },
        GapEnd::Hidden(_) => match later_family_region_end(gap) {
            Some(end) => end,
            None => return GapEnd::Hidden(0),
        },
    };
    match push_qwen_prose(content, &gap[resume..], first) {
        GapEnd::Hidden(at) => GapEnd::Hidden(resume + at),
        end => end,
    }
}

/// Parse all `<parameter=key>value</parameter>` tags inside a Qwen3-Coder
/// `<function>` body into a JSON object string.
///
/// Mirrors [`extract_minimax_parameters`] but keys on the bare `<parameter=`
/// opener (Qwen3-Coder) rather than `<parameter name=` (MiniMax M2). Values are
/// stripped of one surrounding newline (the model pretty-prints each parameter
/// on its own line) then trimmed, and typed via [`coerce_xml_param`] against the
/// called function's schema in `fn_schema`.
fn extract_qwen_parameters(body: &str, fn_schema: Option<&serde_json::Value>) -> String {
    let param_open = "<parameter=";
    let param_close = "</parameter>";

    let mut pairs: Vec<(String, serde_json::Value)> = Vec::new();
    let mut remaining = body;

    while let Some(start) = remaining.find(param_open) {
        let after_tag = start + param_open.len();

        // A parameter whose name cannot be matched is skipped (advance past
        // the opener) rather than failing the call; advancing guarantees
        // progress so a malformed opener never rescans forever (the same
        // O(N^2) guard as `extract_minimax_parameters`).
        let Some((param_name, consumed)) = match_qwen_name(&remaining[after_tag..]) else {
            remaining = &remaining[after_tag..];
            continue;
        };

        let value_start = after_tag + consumed;
        let raw_value = match remaining[value_start..].find(param_close) {
            Some(end_offset) => {
                let v = &remaining[value_start..value_start + end_offset];
                remaining = &remaining[value_start + end_offset + param_close.len()..];
                v
            }
            None => {
                let v = &remaining[value_start..];
                remaining = "";
                v
            }
        };

        // Strip a single leading/trailing newline (the model emits the value on
        // its own line), then trim surrounding spaces.
        let mut raw_value = raw_value;
        if let Some(stripped) = raw_value.strip_prefix('\n') {
            raw_value = stripped;
        }
        if let Some(stripped) = raw_value.strip_suffix('\n') {
            raw_value = stripped;
        }
        let raw_value = raw_value.trim();

        if !param_name.is_empty() {
            let json_value = coerce_xml_param(
                raw_value,
                kv_param_schema(fn_schema, &param_name),
                UntypedPolicy::KeepTextExceptContainers,
            );
            pairs.push((param_name, json_value));
        }

        if pairs.len() >= QWEN3_CODER_MAX_PARAMS_PER_CALL {
            break;
        }
    }

    let mut map = serde_json::Map::with_capacity(pairs.len());
    for (k, v) in pairs {
        map.insert(k, v);
    }
    serde_json::to_string(&serde_json::Value::Object(map)).unwrap_or_else(|_| "{}".to_string())
}

/// Defensive cap mirroring the other families' (`QWEN3_CODER_MAX_CALLS` and
/// its siblings) on the entries read from one bare JSON call list, each of
/// which is one call or one error (#4147).
pub(super) const GENERIC_JSON_MAX_CALLS: usize = 1024;

/// Try parsing generic JSON format:
/// `{"name": "fn", "arguments": {...}}` or `{"name": "fn", "parameters": {...}}`
///
/// Also handles arrays: `[{"name": ..., "arguments": ...}, ...]`, of which
/// the first [`GENERIC_JSON_MAX_CALLS`] entries are read.
pub fn try_generic_json(text: &str) -> Option<ToolCallParseResult> {
    let value: serde_json::Value = serde_json::from_str(text.trim()).ok()?;
    let entries = value
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_else(|| std::slice::from_ref(&value));
    // Bare JSON has no tool delimiter. Require the call shape before
    // claiming an object or list; unrelated JSON remains an ordinary answer.
    if !entries.iter().any(|v| {
        v.get("name").is_some() && (v.get("arguments").is_some() || v.get("parameters").is_some())
    }) {
        return None;
    }

    // The raw text of each entry, so a repeated key keeps its first value
    // as on every other JSON call path (`json_calls::CallObject`, #4040).
    let trimmed = text.trim();
    let raw = if value.is_array() {
        raw_elements_for(trimmed, entries.len())
    } else {
        Some(vec![trimmed])
    };
    let mut calls = Vec::new();
    let mut errors = Vec::new();
    for (i, entry) in entries.iter().enumerate().take(GENERIC_JSON_MAX_CALLS) {
        match parse_llama3_value(entry, raw.as_ref().map(|r| r[i])) {
            Some(call) => calls.push(call),
            None => errors.push("expected a tool name and an arguments object".to_string()),
        }
    }
    Some(ToolCallParseResult {
        format: Some(ToolCallFormat::GenericJson),
        tool_calls: calls,
        content: String::new(),
        reasoning_content: None,
        errors,
    })
}

/// Markers that terminate a Harmony message body. The body after `<|message|>`
/// runs until the earliest of these (or the end of the text): `<|call|>` ends a
/// tool call, `<|end|>` ends an analysis/preamble message, `<|return|>` ends the
/// final answer, and `<|start|>` / `<|channel|>` begin the next message when the
/// model omitted an explicit terminator (or the output was truncated mid-token,
/// as happens when `<|call|>` is a stop token that never reaches the text).
const HARMONY_BODY_TERMINATORS: &[&str] = &[
    "<|call|>",
    "<|end|>",
    "<|return|>",
    "<|start|>",
    "<|channel|>",
];

/// Defensive cap mirroring the other families' (`QWEN3_CODER_MAX_CALLS` and
/// its siblings) on the calls plus errors of one Harmony reply (#4147).
pub(super) const HARMONY_MAX_CALLS: usize = 1024;

/// Try parsing the Harmony (GPT-OSS) channel format.
///
/// Harmony interleaves reasoning, tool calls, and the visible answer as a
/// sequence of channel messages:
///
/// ```text
/// <|channel|>analysis<|message|>chain of thought<|end|>
/// <|start|>assistant<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{…}<|call|>
/// <|start|>assistant<|channel|>final<|message|>visible answer<|return|>
/// ```
///
/// Routing:
/// - a channel header carrying a `to=` recipient is a tool call (the recipient's
///   `functions.` namespace is stripped to the bare function name),
/// - the `analysis` channel is chain-of-thought and surfaces as
///   [`ToolCallParseResult::reasoning_content`],
/// - the `final` channel (and any recipient-less `commentary` preamble) is the
///   visible `content`.
///
/// The distinctive double-pipe `<|channel|>` / `<|message|>` markers never
/// collide with Gemma 4's single-pipe `<|channel>` / `<channel|>`, so a plain
/// `contains` guard is enough to claim only Harmony output. Because this parser
/// also owns the reasoning/content split, the dispatcher runs it up front and
/// returns its result whether or not a tool call is present, so channel markup
/// never leaks into `content`.
///
/// At most [`HARMONY_MAX_CALLS`] calls plus errors are returned. A tool-call
/// message past the cap is dropped like a message on an unknown channel,
/// which the stream filter suppresses either way; the `analysis` and `final`
/// messages after it are still routed.
pub fn try_harmony(text: &str) -> Option<ToolCallParseResult> {
    const CHANNEL: &str = "<|channel|>";
    const MESSAGE: &str = "<|message|>";

    if !text.contains(CHANNEL) {
        return None;
    }
    let mut saw_message = false;
    let mut calls = Vec::new();
    let mut errors = Vec::new();
    let mut content = String::new();
    let mut reasoning = String::new();

    // Every marker is searched forward from the scan position and its next
    // occurrence kept until the scan passes it (`thinking::next_at`), so a
    // marker the reply never writes is looked for once, not once per message
    // (#4085): the parse is linear in the reply however many messages it has.
    let mut next_channel = None;
    let mut next_message = None;
    let mut next_terminator = [None; HARMONY_BODY_TERMINATORS.len()];
    let mut pos = 0;
    while let Some(ch_pos) = next_at(text, CHANNEL, pos, &mut next_channel) {
        // Header = everything between `<|channel|>` and the message marker:
        // the channel name plus any `to=` recipient and `<|constrain|>` hint.
        let header_at = ch_pos + CHANNEL.len();
        // A recipient may also sit in the role header in front of the channel.
        let role = harmony_role_suffix(&text[pos..ch_pos]).unwrap_or("");
        let Some(msg_at) = next_at(text, MESSAGE, header_at, &mut next_message) else {
            if harmony_route(role, &text[header_at..]) == HarmonyRoute::ToolCall
                && calls.len() + errors.len() < HARMONY_MAX_CALLS
            {
                errors.push("unterminated Harmony tool header".into());
            }
            break;
        };
        saw_message = true;
        let header = &text[header_at..msg_at];
        let body_at = msg_at + MESSAGE.len();

        // Body runs until the earliest terminator (or end of text).
        let body_end = HARMONY_BODY_TERMINATORS
            .iter()
            .zip(next_terminator.iter_mut())
            .filter_map(|(marker, next)| next_at(text, marker, body_at, next))
            .min()
            .unwrap_or(text.len());
        let body = &text[body_at..body_end];

        let capped = calls.len() + errors.len() >= HARMONY_MAX_CALLS
            && harmony_route(role, header) == HarmonyRoute::ToolCall;
        if !capped {
            route_harmony_segment(
                role,
                header,
                body,
                &mut calls,
                &mut errors,
                &mut content,
                &mut reasoning,
            );
        }

        // Advance past this body: the header consumed at least the
        // `<|channel|>` marker, so the scan position strictly grows every
        // iteration (no infinite loop).
        pos = body_end;
    }

    if !saw_message && errors.is_empty() {
        return None;
    }
    let reasoning = reasoning.trim();
    Some(ToolCallParseResult {
        format: Some(ToolCallFormat::Harmony),
        tool_calls: calls,
        errors,
        content: content.trim().to_string(),
        reasoning_content: if reasoning.is_empty() {
            None
        } else {
            Some(reasoning.to_string())
        },
    })
}

/// Where a Harmony message goes, decided from its channel header alone.
///
/// Shared by [`try_harmony`] and the streaming filter's Harmony mode
/// (`stream_filter`), so a streamed reply splits into reasoning, content, and
/// tool calls exactly the way the non-streamed parse does (#2394).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HarmonyRoute {
    /// A `to=` recipient: the body is a tool call's arguments.
    ToolCall,
    /// The `analysis` channel: chain-of-thought.
    Reasoning,
    /// The `final` channel, or a recipient-less `commentary` preamble.
    Content,
    /// Any other channel; its body is dropped so its markup never leaks.
    Drop,
}

/// The Harmony role-header role preceding a message's `<|channel|>`.
const HARMONY_ROLE: &str = "<|start|>assistant";

/// Longest role-header suffix (`" to=functions.NAME"`) accepted, in bytes. The
/// streaming filter holds a pending role header for at most this long and
/// searches this far back from `<|channel|>`, so both paths agree on which
/// role headers count.
pub(super) const HARMONY_MAX_ROLE_SUFFIX: usize = 256;

/// The text after the `<|start|>assistant` role header that `before` (the text
/// in front of a `<|channel|>` marker) ends with: `" to=functions.NAME"` for
/// `<|start|>assistant to=functions.NAME<|channel|>`, `""` for the plain role
/// header, `None` when `before` does not end with a role header.
///
/// Shared by [`try_harmony`] and the streaming filter, so both read a role
/// recipient the same way (#2464).
pub(super) fn harmony_role_suffix(before: &str) -> Option<&str> {
    let suffix = &before[before.rfind(HARMONY_ROLE)? + HARMONY_ROLE.len()..];
    (suffix.is_empty()
        || (suffix.starts_with(char::is_whitespace)
            && suffix.len() <= HARMONY_MAX_ROLE_SUFFIX
            && !suffix.contains("<|")))
    .then_some(suffix)
}

/// Classify a Harmony message from its role-header suffix
/// ([`harmony_role_suffix`]) and channel header; see [`HarmonyRoute`].
pub(super) fn harmony_route(role: &str, header: &str) -> HarmonyRoute {
    // A `to=` recipient marks a tool call regardless of channel name, whether
    // it sits in the channel header or in the role header (#2464).
    if harmony_recipient(header).is_some() || harmony_recipient(role).is_some() {
        return HarmonyRoute::ToolCall;
    }
    match header.split_whitespace().next().unwrap_or("") {
        "analysis" => HarmonyRoute::Reasoning,
        "final" | "commentary" => HarmonyRoute::Content,
        _ => HarmonyRoute::Drop,
    }
}

/// Route one Harmony `(header, body)` segment to a tool call, reasoning, or
/// visible content.
fn route_harmony_segment(
    role: &str,
    header: &str,
    body: &str,
    calls: &mut Vec<ParsedToolCall>,
    errors: &mut Vec<String>,
    content: &mut String,
    reasoning: &mut String,
) {
    let sink = match harmony_route(role, header) {
        HarmonyRoute::ToolCall => {
            let recipient = harmony_recipient(header)
                .or_else(|| harmony_recipient(role))
                .unwrap_or_default();
            let name = recipient.strip_prefix("functions.").unwrap_or(recipient);
            if name.is_empty() {
                errors.push("missing tool name".to_string());
            } else {
                let raw = body.trim();
                let raw = if raw.is_empty() { "{}" } else { raw };
                match serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(raw) {
                    Ok(arguments) => calls.push(ParsedToolCall {
                        name: name.to_string(),
                        arguments: serde_json::Value::Object(arguments).to_string(),
                        id: None,
                    }),
                    Err(_) => errors.push(format!(
                        "invalid arguments for {name}: expected a JSON object"
                    )),
                }
            }
            return;
        }
        HarmonyRoute::Reasoning => reasoning,
        HarmonyRoute::Content if content_is_read() => content,
        HarmonyRoute::Content | HarmonyRoute::Drop => return,
    };
    let body = body.trim();
    if body.is_empty() {
        return;
    }
    if !sink.is_empty() {
        sink.push('\n');
    }
    sink.push_str(body);
}

/// Extract the `to=` recipient from a Harmony channel header, if present.
///
/// The recipient runs from just after `to=` until the next whitespace or the
/// next `<|` marker (e.g. `<|constrain|>` or `<|message|>`), whichever comes
/// first: `commentary to=functions.get_weather <|constrain|>json` yields
/// `functions.get_weather`.
fn harmony_recipient(header: &str) -> Option<&str> {
    let after = &header[header.find("to=")? + "to=".len()..];
    let end = [after.find(char::is_whitespace), after.find("<|")]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(after.len());
    Some(after[..end].trim())
}

/// Try parsing the Kimi K2 sectioned tool-call format:
///
/// ```text
/// <|tool_calls_section_begin|>
/// <|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"location": "Paris"}<|tool_call_end|>
/// <|tool_calls_section_end|>
/// ```
///
/// The per-call `<|tool_call_begin|>` / `<|tool_call_end|>` wrappers are
/// optional: when the section body carries none, the whole section body is
/// parsed as a single call. Each call id has the shape `functions.NAME:INDEX`
/// (the `functions.` namespace prefix is optional); only the middle `NAME`
/// segment is kept. The model-provided id and index are discarded, matching
/// every other parser in this module — `ParsedToolCall` has no `id` field, so
/// the caller regenerates a fresh id via `generate_tool_call_id`.
///
/// At most [`KIMI_K2_MAX_CALLS`] calls plus errors are returned. The content
/// is the text around the section either way, as on the stream.
pub fn try_kimi_k2(text: &str) -> Option<ToolCallParseResult> {
    const SECTION_BEGIN: &str = "<|tool_calls_section_begin|>";
    const SECTION_END: &str = "<|tool_calls_section_end|>";
    const CALL_BEGIN: &str = "<|tool_call_begin|>";
    const CALL_END: &str = "<|tool_call_end|>";

    let (prefix, tail) = text.split_once(SECTION_BEGIN)?;
    let section = tail.split_once(SECTION_END);
    let (body, suffix) = section.unwrap_or((tail, ""));
    let content = parser_content(|| format!("{prefix}{suffix}").trim().to_string());

    // Name/argument marker: `functions.NAME:INDEX<|tool_call_argument_begin|>`.
    // Group 1 (unused downstream) is the full id `functions.NAME:INDEX`;
    // group 2 is the bare function NAME. Compiled once and reused across
    // every call segment in this section.
    let Ok(name_re) =
        Regex::new(r"^\s*((?:functions\.)?(.+?):\d+)\s*<\|tool_call_argument_begin\|>")
    else {
        return None;
    };

    let mut calls = Vec::new();
    let mut errors = Vec::new();

    let parse_call = |body: &str, calls: &mut Vec<ParsedToolCall>, errors: &mut Vec<String>| {
        if let Some(call) = parse_kimi_k2_call(body, &name_re) {
            calls.push(call);
        } else {
            errors.push("expected a tool name and object arguments".to_string());
        }
    };
    if body.contains(CALL_BEGIN) {
        for segment in body.split(CALL_BEGIN).skip(1).take(KIMI_K2_MAX_CALLS) {
            if let Some((call, _)) = segment.split_once(CALL_END) {
                parse_call(call, &mut calls, &mut errors);
            } else {
                errors.push("unterminated tool call".to_string());
            }
        }
    } else if !body.trim().is_empty() {
        if section.is_none() {
            errors.push("unterminated tool call".to_string());
        } else {
            parse_call(body, &mut calls, &mut errors);
        }
    }

    Some(ToolCallParseResult {
        format: Some(ToolCallFormat::KimiK2),
        tool_calls: calls,
        errors,
        content,
        reasoning_content: None,
    })
}

/// Defensive cap mirroring the other families' (`QWEN3_CODER_MAX_CALLS` and
/// its siblings) on the call segments read from one Kimi K2 section, each of
/// which is one call or one error (#4147).
pub(super) const KIMI_K2_MAX_CALLS: usize = 1024;

/// Parse one Kimi K2 call body: `functions.NAME:INDEX<|tool_call_argument_begin|>{...}`.
///
/// Returns `None` when the name marker does not match (e.g. a call segment
/// that carries no `functions.NAME:INDEX<|tool_call_argument_begin|>` header
/// at all), so a single malformed call in a multi-call section is skipped
/// rather than discarding the whole result.
fn parse_kimi_k2_call(call_body: &str, name_re: &Regex) -> Option<ParsedToolCall> {
    let caps = name_re.captures(call_body).ok()??;
    let name = caps.get(2)?.as_str().to_string();
    if name.is_empty() {
        return None;
    }
    let marker_end = caps.get(0)?.end();
    let args_raw = call_body[marker_end..].trim();
    object_call(&name, &kimi_k2_arguments(args_raw))
}

/// Convert raw Kimi K2 argument text (everything after
/// `<|tool_call_argument_begin|>`, already trimmed) into a JSON `arguments`
/// string.
///
/// Parse order: strict JSON first (the common case — Kimi K2 emits a JSON
/// object literal); if that fails, a loose literal reparse that tolerates
/// Python-dict-repr spellings (single-quoted strings, `True`/`False`/`None`);
/// if both fail, the caller rejects the raw text during object validation.
fn kimi_k2_arguments(raw: &str) -> String {
    if raw.is_empty() {
        return "{}".to_string();
    }

    if let Some(json) = kimi_k2_try_json(raw) {
        return json;
    }

    let loosened = kimi_k2_loosen_literal(raw);
    if let Some(json) = kimi_k2_try_json(&loosened) {
        return json;
    }

    raw.to_string()
}

/// Parse `raw` as a JSON value, re-serializing to a compact JSON string.
/// A value that is itself a JSON string is unwrapped rather than
/// double-encoded, mirroring `parse_hermes_json` / `try_mistral_nemo`.
fn kimi_k2_try_json(raw: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(raw).ok()?;
    Some(if value.is_string() {
        value.as_str().unwrap_or_default().to_string()
    } else {
        serde_json::to_string(&value).ok()?
    })
}

/// Best-effort normalization of Python-dict-repr-style arguments (single
/// quotes, `True`/`False`/`None`) into JSON syntax, used as the second parse
/// attempt in [`kimi_k2_arguments`]. Not a full Python literal evaluator:
/// quotes are swapped verbatim, so a string value containing an apostrophe
/// will not round-trip — the caller's raw-string fallback covers that case.
fn kimi_k2_loosen_literal(raw: &str) -> String {
    let quoted: String = raw
        .chars()
        .map(|c| if c == '\'' { '"' } else { c })
        .collect();
    replace_python_literals(&quoted)
}

/// Replace whole-word Python literal tokens (`True`, `False`, `None`) with
/// their JSON equivalents (`true`, `false`, `null`). A token only matches
/// when it is not adjacent to another identifier character on either side,
/// so `NoneType` or `TrueValue` are left untouched.
fn replace_python_literals(text: &str) -> String {
    const REPLACEMENTS: &[(&str, &str)] = &[("True", "true"), ("False", "false"), ("None", "null")];

    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let mut matched = false;
        for (lit, json) in REPLACEMENTS {
            if text[i..].starts_with(lit) {
                let before_ok = i == 0 || !is_ident_byte(bytes[i - 1]);
                let after = i + lit.len();
                let after_ok = after >= text.len() || !is_ident_byte(bytes[after]);
                if before_ok && after_ok {
                    out.push_str(json);
                    i = after;
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            let ch = text[i..]
                .chars()
                .next()
                .expect("i < text.len() guarantees a char");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Whether a byte can be part of an identifier (used for word-boundary
/// detection in [`replace_python_literals`]).
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Opens a delimited Pythonic call list.
pub(super) const PYTHONIC_OPEN: &str = "<|tool_call_start|>";

/// Defensive cap mirroring the other families' (`QWEN3_CODER_MAX_CALLS` and
/// the rest): bounds the calls one reply returns under adversarial output.
pub(super) const PYTHONIC_MAX_CALLS: usize = 1024;

/// Try parsing the pythonic bracketed-call tool-call format:
/// `<|tool_call_start|>[func(arg=value, ...)]<|tool_call_end|>`
///
/// Llama-family and Nemotron templates emit either explicit markers or a
/// bare call list. Parse each marked region separately so a malformed one
/// does not hide a later valid call. For bare output keep the first match.
///
/// Every `name(...)` in the bracketed list becomes one call, up to
/// [`PYTHONIC_MAX_CALLS`] calls and errors per reply. Past the cap the rest
/// of the frame's list is dropped and no later frame is read; the prose up to
/// the next opener is kept and the text from it on is dropped, as the stream
/// filter suppresses everything from the first opener on. Nested calls,
/// `[...]` lists and JSON-syntax `{...}` dicts inside a value are matched with
/// quote-aware bracket tracking (see [`scan_pythonic_calls`]); a Python-only
/// dict literal (`{'k': True}`) is kept as a raw string.
///
/// Declines any input whose whole (trimmed) body is valid JSON. A genuine
/// pythonic call (`[func(arg=value)]`, bare or marker-wrapped) is never itself
/// valid JSON, whereas a JSON-format tool call IS, and its string arguments
/// may merely CONTAIN a `[word(...)]` substring (e.g. a `search` call whose
/// query is `"[calc(x=1)]"`). Because this parser runs before `try_llama3` /
/// `try_generic_json` and its scanner looks anywhere, without this guard such a
/// JSON call would be mis-routed to the bracketed inner name. Declining lets
/// the JSON parsers that run next own it.
pub fn try_pythonic(text: &str) -> Option<ToolCallParseResult> {
    if serde_json::from_str::<serde_json::Value>(text.trim()).is_ok() {
        return None;
    }

    const CLOSE: &str = "<|tool_call_end|>";
    if let Some((prefix, mut tail)) = text.split_once(PYTHONIC_OPEN) {
        let keep_content = content_is_read();
        let mut result = ToolCallParseResult::none(parser_content(|| prefix.to_string()));
        result.format = Some(ToolCallFormat::Pythonic);
        loop {
            let Some((body, rest)) = tail.split_once(CLOSE) else {
                result.errors.push("unterminated Pythonic tool call".into());
                break;
            };
            // The loop only runs below the cap, so there is room here.
            let room = PYTHONIC_MAX_CALLS - result.tool_calls.len() - result.errors.len();
            match scan_pythonic_calls(body) {
                Some((mut calls, truncated)) => {
                    // A list cut at the cap drops its unterminated tail too.
                    let fits = calls.len() < room;
                    calls.truncate(room);
                    result.tool_calls.extend(calls);
                    if truncated && fits {
                        result.errors.push("unterminated Pythonic call list".into());
                    }
                }
                None => result.errors.push("expected a Pythonic call list".into()),
            }
            let (prose, next) = match rest.split_once(PYTHONIC_OPEN) {
                Some((prose, next)) => (prose, Some(next)),
                None => (rest, None),
            };
            if keep_content {
                result.content.push_str(prose);
            }
            let full = result.tool_calls.len() + result.errors.len() >= PYTHONIC_MAX_CALLS;
            match next {
                Some(next) if !full => tail = next,
                _ => break,
            }
        }
        result.content = result.content.trim().to_string();
        return Some(result);
    }

    let (mut calls, truncated) = scan_pythonic_calls(text)?;
    // A list cut at the cap drops its unterminated tail too.
    let fits = calls.len() < PYTHONIC_MAX_CALLS;
    calls.truncate(PYTHONIC_MAX_CALLS);
    Some(ToolCallParseResult {
        format: Some(ToolCallFormat::Pythonic),
        tool_calls: calls,
        content: String::new(),
        reasoning_content: None,
        errors: if truncated && fits {
            vec!["unterminated Pythonic tool call".to_string()]
        } else {
            Vec::new()
        },
    })
}

/// Scan `text` for the first bracketed list of calls `[a(..), b(..)]` and
/// return one [`ParsedToolCall`] per `name(...)`. Each call's parentheses are
/// matched with quote-aware `()[]{}` depth tracking, so nested calls, dict and
/// list literals do not truncate it. The scan stops at the outer `]`; a list
/// that does not start with a call, or does not close with `]` right after its
/// last call, is skipped and the next `[` is tried.
fn scan_pythonic_calls(text: &str) -> Option<(Vec<ParsedToolCall>, bool)> {
    let bytes = text.as_bytes();
    let mut search_from = 0usize;
    // Bounded retries: only a candidate that reaches `name(` and scans for its
    // closing `)` can rescan to the end of input, so only those are counted.
    // Non-call brackets such as `[1]` or markdown links are free.
    let mut scans = 0usize;
    while scans < 64 {
        let Some(off) = text[search_from..].find('[') else {
            break;
        };
        let open = search_from + off;
        let (calls, end, scanned) = scan_pythonic_list(text, bytes, open + 1);
        if bytes.get(end) == Some(&b']') && !calls.is_empty() {
            return Some((calls, false));
        }
        // At EOF a standalone list beginning with a call is unambiguous;
        // never claim prose merely because it contains an unmatched bracket.
        if end == bytes.len() && scanned && text[..open].trim().is_empty() {
            return Some((calls, true));
        }
        if scanned {
            scans += 1;
        }
        search_from = open + 1;
    }
    None
}

/// Returns the complete calls, the stopping position, and whether `find_pythonic_call_end` was invoked.
fn scan_pythonic_list(
    text: &str,
    bytes: &[u8],
    mut i: usize,
) -> (Vec<ParsedToolCall>, usize, bool) {
    let mut calls = Vec::new();
    let mut scanned = false;
    loop {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        // Identifier.
        let name_start = i;
        while i < bytes.len() && is_ident_byte(bytes[i]) {
            i += 1;
        }
        if i == name_start || i >= bytes.len() || bytes[i] != b'(' {
            i = name_start;
            break;
        }
        let name = &text[name_start..i];
        let args_start = i + 1;
        scanned = true;
        let Some(args_end) = find_pythonic_call_end(text, args_start) else {
            return (calls, bytes.len(), true);
        };
        calls.push(ParsedToolCall {
            name: name.to_string(),
            arguments: pythonic_arguments(&text[args_start..args_end]),
            id: None,
        });
        i = args_end + 1; // past ')'
    }
    (calls, i, scanned)
}

/// Find the `)` closing a call whose argument text starts at `start`, tracking
/// quote state and `()[]{}` nesting. Returns `None` when unterminated.
fn find_pythonic_call_end(text: &str, start: usize) -> Option<usize> {
    let mut depth: usize = 0;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (off, c) in text[start..].char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '(' | '[' | '{' => depth += 1,
            ')' if depth == 0 => return Some(start + off),
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    None
}

/// Unescape only the repr-style escapes the pythonic format needs: the
/// matching quote character and backslashes. Everything else stays literal.
fn unescape_pythonic_quoted_body(body: &str, quote: char) -> String {
    let mut out = String::with_capacity(body.len());
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\'
            && let Some(&next) = chars.peek()
            && (next == quote || next == '\\')
        {
            out.push(next);
            let _ = chars.next();
            continue;
        }
        out.push(c);
    }
    out
}

/// Split a pythonic comma-separated sequence while respecting quoted strings
/// and nested `()`, `[]` and `{}` brackets.
fn split_pythonic_commas(raw: &str) -> Vec<&str> {
    let mut items = Vec::new();
    let mut start = 0usize;
    let mut depth: i32 = 0;
    let mut quote: Option<char> = None;
    let mut escaped = false;

    for (idx, c) in raw.char_indices() {
        if let Some(active_quote) = quote {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == active_quote {
                quote = None;
            }
            continue;
        }

        match c {
            '"' | '\'' => quote = Some(c),
            '[' | '(' | '{' => depth += 1,
            ']' | ')' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                items.push(&raw[start..idx]);
                start = idx + c.len_utf8();
            }
            _ => {}
        }
    }

    items.push(&raw[start..]);
    items
}

/// The `key=value` segment grammar of [`pythonic_arguments`], compiled once:
/// a reply's Pythonic lists have no call cap, and compiling it per call cost
/// about 200 us each, seconds for a 1 MiB reply of calls (#4141 review).
static PYTHONIC_ARG: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(r#"^(\w+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)'|(.*))$"#).ok()
});

/// Build the JSON `arguments` object from a pythonic call's raw argument
/// text (between the call's matched parentheses). The raw string is first
/// split on top-level commas with [`split_pythonic_commas`] so quoted strings
/// and nested `()[]{}` values stay intact, then each `key=value` segment
/// is matched against
/// `^(\w+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)'|(.*))$`:
/// group 1 is the key; groups 2/3 are double-/single-quoted bodies and become
/// JSON strings after repr-style unescaping; group 4 is the unquoted token and
/// is coerced via [`coerce_pythonic_value`]. Returns `"{}"` for empty args
/// (e.g. `ping()`).
fn pythonic_arguments(args_raw: &str) -> String {
    let Some(args_re) = PYTHONIC_ARG.as_ref() else {
        return "{}".to_string();
    };

    let mut map = serde_json::Map::new();
    for segment in split_pythonic_commas(args_raw) {
        let trimmed = segment.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(caps) = args_re.captures(trimmed) else {
            continue;
        };
        let Some(caps) = caps else { continue };
        let Some(key) = caps.get(1) else { continue };

        let value = if let Some(quoted) = caps.get(2) {
            serde_json::Value::String(unescape_pythonic_quoted_body(quoted.as_str(), '"'))
        } else if let Some(quoted) = caps.get(3) {
            serde_json::Value::String(unescape_pythonic_quoted_body(quoted.as_str(), '\''))
        } else if let Some(unquoted) = caps.get(4) {
            coerce_pythonic_value(unquoted.as_str().trim())
        } else {
            continue;
        };

        map.insert(key.as_str().to_string(), value);
    }

    serde_json::to_string(&serde_json::Value::Object(map)).unwrap_or_else(|_| "{}".to_string())
}

/// Maximum nesting depth honoured when coercing a pythonic `[...]` list
/// literal. Each `[...]` level recurses one frame in
/// [`coerce_pythonic_value_inner`]; untrusted model output can nest brackets
/// arbitrarily (`[f(x=[[[[...]]]]))]`), so without a cap a few thousand
/// brackets overflow a worker thread's stack and abort the whole process. Real
/// pythonic tool calls nest a couple of levels at most; at the cap the
/// still-bracketed value is kept verbatim as a raw string.
const PYTHONIC_MAX_LIST_DEPTH: usize = 32;

/// Coerce a trimmed unquoted pythonic argument value (or list item) in the
/// order the format spec prescribes: integer, float, bool
/// (`true`/`false`/`True`/`False`), `None`/`null`, a bracketed list `[...]`
/// (each inner comma-separated item coerced the same way, recursively), a
/// string wrapped in matching single or double quotes, else the raw string. A
/// quoted list item (e.g. `"a"` inside `tags=["a", "b"]`) has its
/// surrounding quotes stripped rather than falling through to the raw-string
/// branch verbatim.
fn coerce_pythonic_value(raw: &str) -> serde_json::Value {
    coerce_pythonic_value_inner(raw, 0)
}

/// Depth-tracked worker for [`coerce_pythonic_value`]. `depth` counts how many
/// `[...]` levels have already been entered so the recursion is bounded by
/// [`PYTHONIC_MAX_LIST_DEPTH`].
fn coerce_pythonic_value_inner(raw: &str, depth: usize) -> serde_json::Value {
    if let Ok(i) = raw.parse::<i64>() {
        return serde_json::Value::Number(i.into());
    }
    if let Ok(f) = raw.parse::<f64>()
        && let Some(n) = serde_json::Number::from_f64(f)
    {
        return serde_json::Value::Number(n);
    }
    if matches!(raw, "true" | "false" | "True" | "False") {
        return serde_json::Value::Bool(matches!(raw, "true" | "True"));
    }
    if matches!(raw, "None" | "null") {
        return serde_json::Value::Null;
    }
    // Only descend into a `[...]` list while under the depth cap. Past the cap
    // the value is left as a raw string, so adversarial deeply-nested brackets
    // cannot drive unbounded recursion into a stack overflow.
    if depth < PYTHONIC_MAX_LIST_DEPTH
        && let Some(inner) = raw.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
    {
        let items = split_pythonic_commas(inner)
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .map(|item| coerce_pythonic_value_inner(item.trim(), depth + 1))
            .collect();
        return serde_json::Value::Array(items);
    }
    // Dict literal with JSON-compatible syntax (the common model output).
    if raw.starts_with('{')
        && raw.ends_with('}')
        && let Ok(v @ serde_json::Value::Object(_)) = serde_json::from_str(raw)
    {
        return v;
    }
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        return serde_json::Value::String(unescape_pythonic_quoted_body(
            &raw[1..raw.len() - 1],
            '"',
        ));
    }
    if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        return serde_json::Value::String(unescape_pythonic_quoted_body(
            &raw[1..raw.len() - 1],
            '\'',
        ));
    }
    serde_json::Value::String(raw.to_string())
}

// ---------------------------------------------------------------------------
// MiniMax M3 (namespaced XML tool-call format)
// ---------------------------------------------------------------------------

/// The literal namespace token that prefixes every MiniMax M3 tag.
const MINIMAX_M3_NS: &str = "]<]minimax[>[";
/// The namespace token immediately followed by `<` — the common prefix of both
/// a namespaced open tag (`]<]minimax[>[<name>`) and a namespaced close tag
/// (`]<]minimax[>[</name>`). Kept in sync with [`MINIMAX_M3_NS`] via a unit
/// test so the two literals never drift.
const MINIMAX_M3_NS_LT: &str = "]<]minimax[>[<";

/// Defensive caps mirroring the MiniMax M2 parser: bound parallel-call and
/// per-element memory, plus recursion depth, under adversarial model output.
const MINIMAX_M3_MAX_CALLS: usize = 1024;
const MINIMAX_M3_MAX_CHILDREN: usize = 1024;
const MINIMAX_M3_MAX_DEPTH: usize = 64;

/// Normalised schema kinds recognised by the MiniMax M3 coercion pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum M3Type {
    Integer,
    Number,
    Boolean,
    Object,
    Array,
    Str,
}

/// Try parsing the MiniMax M3 namespaced-XML tool-call format.
///
/// Every tag is prefixed with the literal namespace token `]<]minimax[>[`. A
/// tool block is `]<]minimax[>[<tool_call>` ... `]<]minimax[>[</tool_call>`; each
/// invocation is `]<]minimax[>[<invoke name="NAME">` ... `]<]minimax[>[</invoke>`
/// (multiple invokes per block = parallel calls). Parameters are nested
/// namespaced elements that recurse:
/// - repeated tags with the same name fold into an array,
/// - explicit `item` tags form an array,
/// - mixed text plus child elements route the text to a `$text` field.
///
/// `tools` supplies the per-function JSON schema used for schema-aware value
/// coercion: `int`/`uint`/`long` normalise to integer, `num`/`float` to number,
/// `dict` to object, `list` to array, with `anyOf`/`oneOf`/`enum` handled. A
/// value whose declared-type parse fails falls back to a JSON parse, then a
/// loose literal parse (numbers and booleans), then the raw string.
///
/// A value with no schema of its own follows mlx-vlm's `schema_context` rule
/// instead (see [`minimax_m3_schemaless_leaf`]): on a request that declares
/// tools it stays the string the model wrote, except the word `null`, because
/// the tool did not type it and `02134`, `true` or `42` may be exactly the text
/// it wants; without tools it is JSON-decoded and otherwise kept as written.
/// A schema that carries no type to apply (`{}`, a `description` alone) counts
/// as no schema here (see [`minimax_m3_leaf`]).
///
/// A recursive-descent scan over the namespaced tags is used rather than a
/// regex because parameter nesting matters. An invalid invoke records a parse error.
pub fn try_minimax_m3(text: &str, tools: Option<&[Tool]>) -> Option<ToolCallParseResult> {
    let tool_call_open = format!("{MINIMAX_M3_NS}<tool_call>");
    let invoke_open = format!("{MINIMAX_M3_NS}<invoke");

    // The `<invoke>` marker is required (a bare `<tool_call>` wrapper carries no
    // call). The namespace token is highly distinctive, so a false positive on
    // ordinary output is not a concern.
    let invoke_pos = text.find(&invoke_open)?;
    let block_pos = text.find(&tool_call_open);
    let first_marker = block_pos.map_or(invoke_pos, |b| b.min(invoke_pos));

    // Any prose before the first namespaced marker is user-visible content.
    let content = parser_content(|| text[..first_marker].trim().to_string());

    // mlx-vlm: `schema_context = bool(tools) or isinstance(schema, dict)`. A
    // function's schema can only be found in a non-empty tool list, so the
    // list alone decides it, also for a call to a function it does not name.
    let schema_context = tools.is_some_and(|tools| !tools.is_empty());

    let mut calls = Vec::new();
    let mut errors = Vec::new();
    let mut remaining = &text[first_marker..];

    while let Some(start) = remaining.find(&invoke_open) {
        if calls.len() + errors.len() >= MINIMAX_M3_MAX_CALLS {
            break;
        }
        let after = start + invoke_open.len();
        // The open tag runs until '>'; between the marker and '>' is the
        // attribute region carrying `name="NAME"`. Use if-let (not `?`) so a
        // trailing malformed opener does not discard already-parsed calls.
        let Some(gt_rel) = remaining[after..].find('>') else {
            errors.push("unterminated invoke tag".to_string());
            break;
        };
        let attr_region = &remaining[after..after + gt_rel];
        let function_name = minimax_m3_extract_invoke_name(attr_region);

        let body_start = after + gt_rel + 1;
        let (body, rest_rel) = minimax_m3_find_close(&remaining[body_start..], "invoke");

        if let Some(name) = function_name {
            let schema = minimax_m3_function_schema(tools, &name);
            let arguments = minimax_m3_parse_arguments(body, schema, schema_context);
            calls.push(ParsedToolCall {
                name,
                arguments,
                id: None,
            });
        } else {
            errors.push("missing function name in invoke tag".to_string());
        }

        remaining = &remaining[body_start + rest_rel..];
    }

    Some(ToolCallParseResult {
        format: Some(ToolCallFormat::MinimaxM3),
        tool_calls: calls,
        content,
        reasoning_content: None,
        errors,
    })
}

/// Extract the function name from an `<invoke>` attribute region such as
/// ` name="get_weather"` (or single-quoted / bare). Returns `None` when no
/// non-empty name is present.
fn minimax_m3_extract_invoke_name(attr_region: &str) -> Option<String> {
    let after = attr_region.find("name=")? + "name=".len();
    let rest = attr_region[after..].trim_start();
    let name = if let Some(inner) = rest.strip_prefix('"') {
        inner.split('"').next().unwrap_or("")
    } else if let Some(inner) = rest.strip_prefix('\'') {
        inner.split('\'').next().unwrap_or("")
    } else {
        rest.split_whitespace().next().unwrap_or("")
    };
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

/// Look up a function's JSON-schema `parameters` object by name.
///
/// A namespaced call name (`functions.get_weather`) falls back to the bare name
/// after the first `.`, the same normalisation `filter_by_tools` applies when it
/// matches a parsed call against the registered tools. Without that fallback the
/// lookup misses for every namespacing model, every value silently takes the
/// loose rules, and the call still succeeds, so nothing marks the schema as
/// having been ignored.
// Used by: try_minimax_m3, try_glm47, try_longcat, try_minimax_m2, try_qwen3_coder
pub(super) fn minimax_m3_function_schema<'a>(
    tools: Option<&'a [Tool]>,
    name: &str,
) -> Option<&'a serde_json::Value> {
    let tools = tools?;
    tools
        .iter()
        .find(|t| t.function.name == name)
        .or_else(|| {
            name.split_once('.')
                .and_then(|(_, bare)| tools.iter().find(|t| t.function.name == bare))
        })
        .and_then(|t| t.function.parameters.as_ref())
}

/// Read a single namespaced tag whose namespace token starts at byte `m`.
///
/// Returns `(is_close, tag_name, end)` where `end` is the byte index just after
/// the tag's closing `>`. Returns `None` if the tag has no closing `>` (a
/// truncated / malformed tail).
///
/// The tag name runs to the first whitespace or the closing `>`, so it keeps
/// every other character: parameter names are JSON object keys, and keys such
/// as `aws:ResourceTag/team`, `aws:RequestTag/${TagKey}` or `application/json`
/// are legal. On a well-formed tag the name is exactly what mlx-vlm accepts
/// with `_TAG_NAME_RE = [^\s<>]+` (Blaizzy/mlx-vlm@2208690a). A trailing `/`
/// therefore stays in the name (`<x/>` reads as `x/`), as it does upstream,
/// which has no self-closing form.
///
/// Upstream matches the regex against everything between `<` and `>` and
/// rejects the whole call when it does not match, for example on text after
/// whitespace such as `<k/v type="s">`. This parser keeps its existing, more
/// lenient behaviour there: the name ends at the first whitespace and the rest
/// of the tag is ignored.
fn minimax_m3_read_tag(s: &str, m: usize) -> Option<(bool, &str, usize)> {
    // `m` indexes the namespace token; skip `]<]minimax[>[<` to reach the tag.
    let after = m + MINIMAX_M3_NS_LT.len();
    let rest = s.get(after..)?;
    let is_close = rest.starts_with('/');
    let name_start = after + usize::from(is_close);
    let region = s.get(name_start..)?;
    let gt = region.find('>')?;
    let end = name_start + gt + 1;
    let name_slice = &region[..gt];
    let name_len = name_slice
        .find(|c: char| c.is_whitespace())
        .unwrap_or(name_slice.len());
    Some((is_close, &name_slice[..name_len], end))
}

/// Find the matching close tag for `name` inside `s`, where `s` begins just
/// after the element's opening `>`.
///
/// Uses name-matched depth counting: only same-name opens/closes move the depth,
/// so different-name children are transparent and correctly nested. Returns
/// `(inner_body, rest_offset)` where `inner_body` is the slice between the open
/// and its matching close and `rest_offset` is the byte offset into `s` just
/// after the close tag. When no matching close is found (truncated output) the
/// whole remainder becomes the body and `rest_offset == s.len()`.
fn minimax_m3_find_close<'a>(s: &'a str, name: &str) -> (&'a str, usize) {
    let mut depth = 1usize;
    let mut cur = 0usize;
    while let Some(rel) = s[cur..].find(MINIMAX_M3_NS_LT) {
        let m = cur + rel;
        let Some((is_close, tag_name, end)) = minimax_m3_read_tag(s, m) else {
            break;
        };
        if tag_name == name {
            if is_close {
                depth -= 1;
                if depth == 0 {
                    return (&s[..m], end);
                }
            } else {
                depth += 1;
                if depth > MINIMAX_M3_MAX_DEPTH.saturating_mul(4) {
                    break;
                }
            }
        }
        cur = end;
    }
    (s, s.len())
}

/// Split an element body into its child elements (name + inner slice, in order)
/// and any interstitial text that is not inside a child element.
fn minimax_m3_scan_children(body: &str) -> (Vec<(String, &str)>, String) {
    let mut children: Vec<(String, &str)> = Vec::new();
    let mut text = String::new();
    let mut cur = 0usize;

    loop {
        let rest = &body[cur..];
        match rest.find(MINIMAX_M3_NS_LT) {
            Some(rel) => {
                let m = cur + rel;
                text.push_str(&body[cur..m]);
                let Some((is_close, name, tag_end)) = minimax_m3_read_tag(body, m) else {
                    // Malformed tag with no '>': treat the remainder as text.
                    text.push_str(&body[m..]);
                    break;
                };
                if is_close {
                    // A close tag at this level means the parent close leaked
                    // in (malformed); stop and keep the rest as text.
                    text.push_str(&body[m..]);
                    break;
                }
                let (inner, rest_rel) = minimax_m3_find_close(&body[tag_end..], name);
                if !name.is_empty() {
                    children.push((name.to_string(), inner));
                }
                cur = tag_end + rest_rel;
                if children.len() >= MINIMAX_M3_MAX_CHILDREN {
                    text.push_str(&body[cur..]);
                    break;
                }
            }
            None => {
                text.push_str(rest);
                break;
            }
        }
    }

    (children, text)
}

/// Parse an `<invoke>` body into a JSON arguments object string.
///
/// `schema_context` is set when the request declares tools; see
/// [`minimax_m3_schemaless_leaf`].
fn minimax_m3_parse_arguments(
    body: &str,
    schema: Option<&serde_json::Value>,
    schema_context: bool,
) -> String {
    let value = minimax_m3_element_value(body, schema, schema_context, 0, true);
    serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_string())
}

/// Recursively turn an element body into a JSON value.
///
/// With `force_object`, the result is always an object (used for the invoke
/// arguments). Otherwise a leaf (no children) is coerced against `schema`; a
/// body whose children are all `item` tags becomes an array; and any other set
/// of children becomes an object, folding repeated names into arrays and routing
/// interstitial text to `$text`.
///
/// `schema_context` says how a leaf with no schema of its own is read
/// ([`minimax_m3_schemaless_leaf`]). It passes to the children as mlx-vlm's
/// `_node_to_value` passes it: it stays set, and an element with a schema sets
/// it for its children, except that `item` children of an element whose schema
/// admits neither an array nor an object ([`minimax_m3_schema_kinds`]) are read
/// without it, as mlx-vlm reads that list with `_node_to_value(child)` and its
/// default `schema_context=False`.
fn minimax_m3_element_value(
    body: &str,
    schema: Option<&serde_json::Value>,
    schema_context: bool,
    depth: usize,
    force_object: bool,
) -> serde_json::Value {
    if depth > MINIMAX_M3_MAX_DEPTH {
        return serde_json::Value::String(body.trim().to_string());
    }

    let (children, text) = minimax_m3_scan_children(body);

    if children.is_empty() {
        if force_object {
            return serde_json::Value::Object(serde_json::Map::new());
        }
        return minimax_m3_leaf(text.trim(), schema, schema_context);
    }

    let child_context = schema_context || schema.is_some();
    let all_item = children.iter().all(|(n, _)| n == "item");
    if all_item && !force_object {
        let item_context = schema.is_some_and(|s| {
            minimax_m3_schema_kinds(s)
                .iter()
                .any(|k| matches!(k, M3Type::Array | M3Type::Object))
        });
        let items = children
            .into_iter()
            .map(|(name, inner)| {
                let child_schema = minimax_m3_schema_for_child(schema, &name);
                minimax_m3_element_value(inner, child_schema, item_context, depth + 1, false)
            })
            .collect();
        return serde_json::Value::Array(items);
    }

    let mut map = serde_json::Map::new();
    for (name, inner) in children {
        let child_schema = minimax_m3_schema_for_child(schema, &name);
        let val = minimax_m3_element_value(inner, child_schema, child_context, depth + 1, false);
        minimax_m3_insert_folding(&mut map, name, val);
    }
    let text_trim = text.trim();
    if !text_trim.is_empty() {
        // mlx-vlm reads the mixed text as one more child element, so it takes
        // the leaf rule a child would: a `$text` property's schema, else the
        // schema-less rule.
        let text_schema = minimax_m3_schema_for_child(schema, "$text");
        map.entry("$text".to_string())
            .or_insert_with(|| minimax_m3_leaf(text_trim, text_schema, child_context));
    }
    serde_json::Value::Object(map)
}

/// Read a MiniMax M3 leaf against its own schema when that schema gives the
/// coercion a type to apply, and by the schema-less rule otherwise.
///
/// A schema with no type to apply (`{}`, a `description` or `title` alone,
/// Pydantic's `Optional[Any]` `anyOf: [{}, {"type": "null"}]`, or a boolean
/// schema) is no schema here, as in mlx-vlm, whose schema step finds nothing in
/// it and leaves the value to the `schema_context` rule. Without this, such a
/// leaf would take the loose fallback and `02134` would become `2134`. An
/// `array`-typed leaf that is not a JSON array literal is one occurrence of a
/// repeated tag, so its own schema is the `items` schema.
fn minimax_m3_leaf(
    raw: &str,
    schema: Option<&serde_json::Value>,
    schema_context: bool,
) -> serde_json::Value {
    let own = match schema {
        Some(s) if minimax_m3_schema_type(s) == Some(M3Type::Array) && !raw.starts_with('[') => {
            s.get("items")
        }
        other => other,
    };
    if own.is_some_and(minimax_m3_schema_is_typed) {
        minimax_m3_coerce_leaf(raw, schema)
    } else {
        minimax_m3_schemaless_leaf(raw, schema_context)
    }
}

/// Whether [`minimax_m3_typed_coerce`] has a type to apply for `schema`: a
/// `type` [`minimax_m3_schema_type`] knows, an `enum`, or an `anyOf`/`oneOf`
/// with such an alternative.
fn minimax_m3_schema_is_typed(schema: &serde_json::Value) -> bool {
    if minimax_m3_schema_type(schema).is_some()
        || schema.get("enum").and_then(|e| e.as_array()).is_some()
    {
        return true;
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(subs) = schema.get(key).and_then(|s| s.as_array()) {
            return subs.iter().any(minimax_m3_schema_is_typed);
        }
    }
    false
}

/// The JSON types a schema admits, as mlx-vlm's `_schema_kinds` infers them.
///
/// Every listed `type` counts (not only the first). Without a `type`, the kinds
/// of the `anyOf` (else `oneOf`) alternatives are used; failing that, an
/// `anyOf`/`oneOf` means an object, an `enum` a string, `items` an array, and
/// `properties`/`additionalProperties` an object. Type names are normalised
/// with mlx-vlm's aliases (`map`, `sequence`, `arr`, `int*`, ...). MiniMax M3
/// uses this only to decide which `item` lists keep the schema context; value
/// coercion keeps [`minimax_m3_schema_type`].
fn minimax_m3_schema_kinds(schema: &serde_json::Value) -> Vec<M3Type> {
    let Some(schema) = schema.as_object() else {
        return Vec::new();
    };
    let named: Vec<&str> = match schema.get("type") {
        Some(serde_json::Value::String(s)) => vec![s.as_str()],
        Some(serde_json::Value::Array(list)) => list.iter().filter_map(|v| v.as_str()).collect(),
        _ => Vec::new(),
    };
    if !named.is_empty() {
        return named
            .into_iter()
            .filter_map(minimax_m3_normalise_kind)
            .collect();
    }
    let mut composite_seen = false;
    for key in ["anyOf", "oneOf"] {
        if let Some(options) = schema.get(key).and_then(|o| o.as_array()) {
            composite_seen = true;
            let kinds: Vec<M3Type> = options.iter().flat_map(minimax_m3_schema_kinds).collect();
            if !kinds.is_empty() {
                return kinds;
            }
        }
    }
    let inferred = if composite_seen {
        M3Type::Object
    } else if schema.contains_key("enum") {
        M3Type::Str
    } else if schema.contains_key("items") {
        M3Type::Array
    } else if schema.contains_key("properties") || schema.contains_key("additionalProperties") {
        M3Type::Object
    } else {
        return Vec::new();
    };
    vec![inferred]
}

/// Normalise one type name the way mlx-vlm's `_schema_kinds` does. `null` and
/// unknown names give `None`; only the array and object kinds are read.
fn minimax_m3_normalise_kind(kind: &str) -> Option<M3Type> {
    let kind = kind.trim().to_lowercase();
    let starts = |prefixes: &[&str]| prefixes.iter().any(|p| kind.starts_with(p));
    if starts(&["int", "uint", "long", "short", "unsigned"]) {
        return Some(M3Type::Integer);
    }
    if starts(&["num", "float"]) {
        return Some(M3Type::Number);
    }
    if starts(&["dict"]) {
        return Some(M3Type::Object);
    }
    if starts(&["list"]) {
        return Some(M3Type::Array);
    }
    match kind.as_str() {
        "string" | "str" | "text" | "varchar" | "char" | "enum" => Some(M3Type::Str),
        "double" => Some(M3Type::Number),
        "boolean" | "bool" | "binary" => Some(M3Type::Boolean),
        "object" | "map" => Some(M3Type::Object),
        "array" | "arr" | "sequence" => Some(M3Type::Array),
        _ => None,
    }
}

/// Read a MiniMax M3 leaf that has no schema of its own, as mlx-vlm's
/// `_coerce_scalar` does once its schema-directed step has nothing to go on.
///
/// With `schema_context` (the request declares tools) the text stays the string
/// the model wrote, except the word `null` in any casing, which is JSON null:
/// the tool did not type the value, and reading `02134` as `2134` or `true` as a
/// boolean would change what it receives. Without it the text is JSON-decoded
/// and otherwise kept as written, so `5` and `true` still decode but `02134`,
/// `True` and `+5`, which are not JSON, stay strings. Empty text is the empty
/// string either way. MiniMax M3 only: the other XML grammars keep the loose
/// rules of [`minimax_m3_fallback_coerce`] for a value without a declaration.
fn minimax_m3_schemaless_leaf(raw: &str, schema_context: bool) -> serde_json::Value {
    if raw.is_empty() {
        return serde_json::Value::String(String::new());
    }
    if schema_context {
        if raw.eq_ignore_ascii_case("null") {
            return serde_json::Value::Null;
        }
        return serde_json::Value::String(raw.to_string());
    }
    serde_json::from_str(raw).unwrap_or_else(|_| serde_json::Value::String(raw.to_string()))
}

/// Insert `val` under `name`, folding a repeated name into an array.
fn minimax_m3_insert_folding(
    map: &mut serde_json::Map<String, serde_json::Value>,
    name: String,
    val: serde_json::Value,
) {
    if let Some(existing) = map.get_mut(&name) {
        if let serde_json::Value::Array(arr) = existing {
            arr.push(val);
        } else {
            let prev = existing.take();
            *existing = serde_json::Value::Array(vec![prev, val]);
        }
    } else {
        map.insert(name, val);
    }
}

/// Resolve the schema for a child element given its parent element's schema.
///
/// An `item` child resolves to the parent's `items` schema; a named child
/// resolves to `properties[name]`, else to an `additionalProperties` schema
/// (mlx-vlm's `_schema_property`; `additionalProperties: true` names no
/// schema). `anyOf`/`oneOf` alternatives are searched.
fn minimax_m3_schema_for_child<'a>(
    parent: Option<&'a serde_json::Value>,
    child_name: &str,
) -> Option<&'a serde_json::Value> {
    let parent = parent?;
    if let Some(found) = minimax_m3_child_in_schema(parent, child_name) {
        return Some(found);
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(subs) = parent.get(key).and_then(|s| s.as_array()) {
            for sub in subs {
                if let Some(found) = minimax_m3_child_in_schema(sub, child_name) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn minimax_m3_child_in_schema<'a>(
    schema: &'a serde_json::Value,
    child_name: &str,
) -> Option<&'a serde_json::Value> {
    if child_name == "item"
        && let Some(items) = schema.get("items")
    {
        return Some(items);
    }
    schema
        .get("properties")
        .and_then(|p| p.as_object())
        .and_then(|props| props.get(child_name))
        .or_else(|| {
            schema
                .get("additionalProperties")
                .filter(|additional| additional.is_object())
        })
}

/// Coerce a leaf value string using the element's schema, then a JSON parse,
/// then a loose literal parse, then the raw string.
// Used by: MiniMax M3, MiniMax M2, Qwen3-Coder
fn minimax_m3_coerce_leaf(raw: &str, schema: Option<&serde_json::Value>) -> serde_json::Value {
    if let Some(schema) = schema {
        // A repeated tag declared as `list`/`array` arrives here one occurrence
        // at a time as a bare scalar. Coerce it against the item schema so each
        // element takes the declared item type (a JSON-array literal is left to
        // the typed path below).
        if minimax_m3_schema_type(schema) == Some(M3Type::Array)
            && !raw.trim_start().starts_with('[')
        {
            if let Some(items) = schema.get("items")
                && let Some(v) = minimax_m3_typed_coerce(raw, items)
            {
                return v;
            }
            return minimax_m3_fallback_coerce(raw);
        }
        if let Some(v) = minimax_m3_typed_coerce(raw, schema) {
            return v;
        }
    }
    minimax_m3_fallback_coerce(raw)
}

/// Strict, schema-directed coercion. Returns `None` when the declared type does
/// not apply (so the caller falls back), which is what lets `anyOf`/`oneOf` try
/// the next alternative and `enum` reject a non-member.
// Used by: MiniMax M3, MiniMax M2, Qwen3-Coder (through minimax_m3_coerce_leaf)
fn minimax_m3_typed_coerce(raw: &str, schema: &serde_json::Value) -> Option<serde_json::Value> {
    if let Some(members) = schema.get("enum").and_then(|e| e.as_array()) {
        return members
            .iter()
            .find(|m| minimax_m3_enum_member_matches(m, raw))
            .cloned();
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(subs) = schema.get(key).and_then(|s| s.as_array()) {
            return subs
                .iter()
                .find_map(|sub| minimax_m3_typed_coerce(raw, sub));
        }
    }
    match minimax_m3_schema_type(schema)? {
        M3Type::Integer => parse_integer_literal(raw),
        // An integral literal keeps its written form under `number` (`5` stays
        // `5`, `5.0` stays `5.0`); only `integer` normalises `5.0` to `5`.
        M3Type::Number => parse_exact_integer_literal(raw).or_else(|| {
            raw.parse::<f64>()
                .ok()
                .and_then(serde_json::Number::from_f64)
                .map(serde_json::Value::Number)
        }),
        M3Type::Boolean => match raw.trim() {
            "true" | "True" => Some(serde_json::Value::Bool(true)),
            "false" | "False" => Some(serde_json::Value::Bool(false)),
            _ => None,
        },
        M3Type::Object => serde_json::from_str::<serde_json::Value>(raw)
            .ok()
            .filter(|v| v.is_object()),
        M3Type::Array => serde_json::from_str::<serde_json::Value>(raw)
            .ok()
            .filter(|v| v.is_array()),
        M3Type::Str => Some(serde_json::Value::String(raw.to_string())),
    }
}

/// Parse a raw value as a JSON integer, exactly as written.
// Used by: parse_integer_literal, minimax_m3_typed_coerce (number arm)
fn parse_exact_integer_literal(raw: &str) -> Option<serde_json::Value> {
    if let Ok(i) = raw.parse::<i64>() {
        return Some(serde_json::Value::Number(i.into()));
    }
    raw.parse::<u64>()
        .ok()
        .map(|u| serde_json::Value::Number(u.into()))
}

/// Parse a raw value as a JSON integer for an `integer`-typed parameter.
///
/// Accepts an `i64` or `u64` literal, plus the same literal written with a zero
/// fraction (`5.0`, `-5.000`), which models emit often enough for an
/// `integer`-typed parameter to be worth honouring: the declared type says the
/// value is an integer, so `5.0` is `5` and the decimal point is formatting.
///
/// The fraction is stripped textually rather than through an `f64` round trip,
/// for two reasons. A round trip rounds before anything can inspect the result,
/// so `9007199254740991.5` would arrive with an empty fraction and become an
/// integer, and `9007199254740993.0` would come back off by one. It also admits
/// the exponent form, and under `anyOf: [integer, string]` the integer
/// alternative is tried first, so an identifier such as `1e5` would be taken
/// from the string alternative that should own it. Text with an exponent, or
/// with an integer part outside `i64`/`u64`, declines here and stays a number
/// through the caller's fallback.
// Used by: minimax_m3_typed_coerce (integer arm), coerce_kv_value
fn parse_integer_literal(raw: &str) -> Option<serde_json::Value> {
    if let Some(v) = parse_exact_integer_literal(raw) {
        return Some(v);
    }
    let (int_part, fraction) = raw.split_once('.')?;
    if fraction.bytes().any(|b| b != b'0') {
        return None;
    }
    parse_exact_integer_literal(int_part)
}

/// Map a schema's `type` (a string, or the first non-`null` of a type array) to
/// a normalised [`M3Type`]. Handles the MiniMax type aliases (`int`, `uint`,
/// `long`, `num`, `float`, `dict`, `list`) alongside the JSON-schema names.
fn minimax_m3_schema_type(schema: &serde_json::Value) -> Option<M3Type> {
    let ty = schema.get("type")?;
    let name = match ty {
        serde_json::Value::String(s) => s.as_str(),
        serde_json::Value::Array(items) => items
            .iter()
            .filter_map(|v| v.as_str())
            .find(|s| *s != "null")?,
        _ => return None,
    };
    match name.to_ascii_lowercase().as_str() {
        "int" | "integer" | "uint" | "long" | "int32" | "int64" => Some(M3Type::Integer),
        "num" | "number" | "float" | "double" => Some(M3Type::Number),
        "bool" | "boolean" => Some(M3Type::Boolean),
        "dict" | "object" => Some(M3Type::Object),
        "list" | "array" => Some(M3Type::Array),
        "str" | "string" => Some(M3Type::Str),
        _ => None,
    }
}

/// Whether an `enum` member matches the raw string value.
fn minimax_m3_enum_member_matches(member: &serde_json::Value, raw: &str) -> bool {
    match member {
        serde_json::Value::String(s) => s == raw,
        serde_json::Value::Number(n) => n.to_string() == raw,
        serde_json::Value::Bool(b) => b.to_string() == raw,
        serde_json::Value::Null => raw == "null",
        _ => false,
    }
}

/// Schema-free coercion: JSON parse, then a loose literal parse (numbers and
/// booleans), then the raw string.
// Used by: MiniMax M3, MiniMax M2, Qwen3-Coder, GLM-4.7, LongCat
fn minimax_m3_fallback_coerce(raw: &str) -> serde_json::Value {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw) {
        return v;
    }
    if let Ok(i) = raw.parse::<i64>() {
        return serde_json::Value::Number(i.into());
    }
    if let Ok(u) = raw.parse::<u64>() {
        return serde_json::Value::Number(u.into());
    }
    if let Ok(f) = raw.parse::<f64>()
        && let Some(n) = serde_json::Number::from_f64(f)
    {
        return serde_json::Value::Number(n);
    }
    match raw {
        "true" | "True" => serde_json::Value::Bool(true),
        "false" | "False" => serde_json::Value::Bool(false),
        _ => serde_json::Value::String(raw.to_string()),
    }
}

// ---------------------------------------------------------------------------
// GLM-4.7 / LongCat (arg_key/arg_value key-value grammar)
// ---------------------------------------------------------------------------

/// Tag set for the shared key/value tool-call grammar used by GLM-4.7 and
/// LongCat-Flash. The two grammars are byte-for-byte identical apart from these
/// tag names, so a single parser is parameterised over them.
struct KvGrammarTags {
    /// Block opener, e.g. `<tool_call>` (GLM) or `<longcat_tool_call>`.
    block_open: &'static str,
    /// Block closer, e.g. `</tool_call>` (GLM) or `</longcat_tool_call>`.
    block_close: &'static str,
    /// Argument-key opener, e.g. `<arg_key>` or `<longcat_arg_key>`.
    key_open: &'static str,
    /// Argument-key closer, e.g. `</arg_key>` or `</longcat_arg_key>`.
    key_close: &'static str,
    /// Argument-value opener, e.g. `<arg_value>` or `<longcat_arg_value>`.
    value_open: &'static str,
    /// Argument-value closer, e.g. `</arg_value>` or `</longcat_arg_value>`.
    value_close: &'static str,
    /// The format reported on a successful parse.
    format: ToolCallFormat,
    /// When set, the block tags collide with the Hermes `<tool_call>` tags. A
    /// bare `{name, arguments}` JSON body (the exact shape Hermes parses) is then
    /// declined so the downstream Hermes parser claims it and reports the Hermes
    /// format rather than this one. Non-Hermes JSON shapes are still claimed.
    defer_hermes_json: bool,
}

/// GLM-4.7 tag set — shares the Hermes `<tool_call>` block tags.
const GLM47_TAGS: KvGrammarTags = KvGrammarTags {
    block_open: "<tool_call>",
    block_close: "</tool_call>",
    key_open: "<arg_key>",
    key_close: "</arg_key>",
    value_open: "<arg_value>",
    value_close: "</arg_value>",
    format: ToolCallFormat::Glm47,
    defer_hermes_json: true,
};

/// LongCat-Flash tag set — distinct block tags, no Hermes collision.
const LONGCAT_TAGS: KvGrammarTags = KvGrammarTags {
    block_open: "<longcat_tool_call>",
    block_close: "</longcat_tool_call>",
    key_open: "<longcat_arg_key>",
    key_close: "</longcat_arg_key>",
    value_open: "<longcat_arg_value>",
    value_close: "</longcat_arg_value>",
    format: ToolCallFormat::Longcat,
    defer_hermes_json: false,
};

/// `(?s)` so a value may span newlines; `.*?` is non-greedy so each pair
/// stops at its own close tag. The tags are literal constants with no regex
/// metacharacters, so no escaping is required.
fn kv_pair_pattern(tags: &KvGrammarTags) -> String {
    format!(
        "(?s){}(.*?){}\\s*{}(.*?){}",
        tags.key_open, tags.key_close, tags.value_open, tags.value_close
    )
}

/// The key/value pair grammar of a tag set, compiled once per tag set rather
/// than once per call.
fn kv_pair_regex(tags: &KvGrammarTags) -> &'static Option<Regex> {
    static GLM47: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(&kv_pair_pattern(&GLM47_TAGS)).ok());
    static LONGCAT: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(&kv_pair_pattern(&LONGCAT_TAGS)).ok());
    let re = match tags.format {
        ToolCallFormat::Longcat => &LONGCAT,
        _ => &GLM47,
    };
    debug_assert!(
        re.as_ref()
            .is_none_or(|re| re.as_str() == kv_pair_pattern(tags)),
        "no compiled pair grammar for {:?}",
        tags.format
    );
    re
}

/// Defensive caps bounding parallel-call and per-call parameter memory under
/// adversarial model output, mirroring the other XML-style parsers.
const KV_GRAMMAR_MAX_CALLS: usize = 1024;
const KV_GRAMMAR_MAX_PAIRS: usize = 1024;

/// Try parsing the GLM-4.7 tool-call grammar.
///
/// A tool call is `<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE`
/// `</arg_value>...</tool_call>` where the function name is all text before the
/// first `<arg_key>` and each argument is a key/value pair. Values are coerced
/// against the request tool schema: a `string`-typed parameter keeps its raw
/// text, any other type is JSON-parsed then loose-literal parsed then left raw.
///
/// GLM shares the `<tool_call>` block tags with Hermes, so a `<tool_call>` body
/// that is a bare `{name, arguments}` JSON object is declined here (returns
/// `None`) and left to [`try_hermes`]; the parser runs ahead of the Hermes marker
/// loop so the non-JSON key/value grammar is claimed before Hermes sees it.
pub fn try_glm47(text: &str, tools: Option<&[Tool]>) -> Option<ToolCallParseResult> {
    try_kv_grammar(text, tools, &GLM47_TAGS)
}

/// Try parsing the LongCat-Flash tool-call grammar.
///
/// Structurally identical to [`try_glm47`] but keyed on the distinct
/// `<longcat_tool_call>` / `<longcat_arg_key>` / `<longcat_arg_value>` tags. Those
/// tags do not collide with any other format, so all fallback shapes (including a
/// bare `{name, arguments}` JSON body) are claimed here.
pub fn try_longcat(text: &str, tools: Option<&[Tool]>) -> Option<ToolCallParseResult> {
    try_kv_grammar(text, tools, &LONGCAT_TAGS)
}

/// Shared driver for the GLM-4.7 / LongCat grammar. Iterates every
/// `block_open` ... `block_close` block (multiple blocks = parallel calls) and
/// parses each into a call. Prose before the first block becomes content.
fn try_kv_grammar(
    text: &str,
    tools: Option<&[Tool]>,
    tags: &KvGrammarTags,
) -> Option<ToolCallParseResult> {
    let keep_content = content_is_read();
    let mut remaining = text;
    let mut content = String::new();
    let mut calls = Vec::new();
    let mut errors = Vec::new();
    while let Some((before, after)) = remaining.split_once(tags.block_open) {
        if keep_content {
            content.push_str(before);
        }
        let closed = after.split_once(tags.block_close);
        let (body, rest) = closed.unwrap_or((after, ""));
        let body = body.trim();
        let call = parse_kv_block(body, tools, tags);
        // GLM shares its delimiters with Hermes and Qwen: rejected bodies
        // without a KV signature must be left for the appropriate parser.
        let claimed = call.is_some()
            || !tags.defer_hermes_json
            || (!body.starts_with('{') && body.contains(tags.key_open))
            || body
                .split_once('{')
                .is_some_and(|(name, _)| plausible_fn_name(name.trim()));
        if claimed {
            if closed.is_none() {
                errors.push("unterminated tool call".to_string());
            } else if let Some(call) = call {
                calls.push(call);
            } else {
                errors.push("expected a tool name and arguments".to_string());
            }
        }
        remaining = rest;
        if calls.len() + errors.len() >= KV_GRAMMAR_MAX_CALLS {
            break;
        }
    }
    if calls.is_empty() && errors.is_empty() {
        return None;
    }
    if keep_content && calls.len() + errors.len() < KV_GRAMMAR_MAX_CALLS {
        content.push_str(remaining);
    }
    Some(ToolCallParseResult {
        format: Some(tags.format),
        tool_calls: calls,
        content: content.trim().to_string(),
        reasoning_content: None,
        errors,
    })
}

/// Parse a single block body into a call. The primary grammar (an `<arg_key>` is
/// present) is tried first; otherwise the defensive fallbacks are applied.
fn parse_kv_block(
    body: &str,
    tools: Option<&[Tool]>,
    tags: &KvGrammarTags,
) -> Option<ParsedToolCall> {
    if !body.starts_with('{')
        && let Some(key_pos) = body.find(tags.key_open)
    {
        return parse_kv_primary(body, key_pos, tools, tags);
    }
    parse_kv_fallback(body, tools, tags)
}

/// Parse the primary key/value grammar. The function name is everything before
/// the first `<arg_key>`; each `<arg_key>KEY</arg_key>` (optional whitespace)
/// `<arg_value>VALUE</arg_value>` pair becomes a schema-coerced argument.
// Used by: GLM-4.7, LongCat
fn parse_kv_primary(
    body: &str,
    key_pos: usize,
    tools: Option<&[Tool]>,
    tags: &KvGrammarTags,
) -> Option<ParsedToolCall> {
    let name = kv_call_name(body[..key_pos].trim());
    if name.is_empty() {
        return None;
    }
    let fn_schema = minimax_m3_function_schema(tools, name);

    let re = kv_pair_regex(tags).as_ref()?;

    let mut map = serde_json::Map::new();
    for caps in re.captures_iter(body) {
        let Ok(caps) = caps else { continue };
        let (Some(key_m), Some(val_m)) = (caps.get(1), caps.get(2)) else {
            continue;
        };
        let key = key_m.as_str().trim();
        if key.is_empty() {
            continue;
        }
        let raw = val_m.as_str();
        let trimmed = raw.trim();
        let param_schema = kv_param_schema(fn_schema, key);
        let mut value = coerce_kv_value(trimmed, param_schema);
        // A declared string or a failed parse echoes its input; a decoded
        // JSON string differs from the quoted literal and must stay decoded.
        if raw.len() != trimmed.len() && value.as_str() == Some(trimmed) {
            value = serde_json::Value::String(raw.to_string());
        }
        map.insert(key.to_string(), value);
        if map.len() >= KV_GRAMMAR_MAX_PAIRS {
            break;
        }
    }

    let arguments = serde_json::to_string(&serde_json::Value::Object(map)).ok()?;
    Some(ParsedToolCall {
        name: name.to_string(),
        arguments,
        id: None,
    })
}

/// Defensive fallbacks applied when a block body carries no `<arg_key>`.
///
/// In order: a JSON tool object (`{name, arguments}`, `{function, arguments}`, or
/// `{tool: {...}}`); a `NAME {json}` / `NAME\n{json}` name-prefixed JSON body; or
/// a `NAME key=value key=value` shell-style token split. The name-prefixed and
/// shell forms require a plausible bare identifier as the name so bodies of other
/// `<tool_call>`-wrapped formats (Qwen3-Coder, Functionary) are not misclaimed.
fn parse_kv_fallback(
    body: &str,
    tools: Option<&[Tool]>,
    tags: &KvGrammarTags,
) -> Option<ParsedToolCall> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. JSON tool object.
    if trimmed.starts_with('{') {
        return kv_call_from_json(trimmed, tags.defer_hermes_json);
    }

    // 2. `NAME {json}` / `NAME\n{json}`.
    if trimmed.contains('{')
        && let Some(call) = kv_call_from_name_json(trimmed)
    {
        return Some(call);
    }

    // 3. `NAME key=value key=value`.
    kv_call_from_shell(trimmed, tools)
}

/// Build a call from a JSON tool object body.
///
/// Recognised shapes are `{tool: {...}}`, `{name, arguments}`, and
/// `{function, arguments}` (`parameters` accepted as an alias of `arguments`).
/// When `defer_hermes_json` is set, a bare `{name, arguments}` object is declined
/// so the Hermes parser downstream claims it; the `{function, arguments}` and
/// `{tool: {...}}` shapes, which Hermes cannot parse, are still built here.
fn kv_call_from_json(body: &str, defer_hermes_json: bool) -> Option<ParsedToolCall> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let obj = value.as_object()?;

    // A repeated key keeps its first value, as on every JSON call path
    // (`json_calls::CallObject`, #4040).
    let call = CallObject::new(&value, Some(body));
    if let Some(tool) = call.member("tool").filter(|t| t.is_object()) {
        return kv_call_from_name_args(&tool, call.raw("tool"));
    }

    if defer_hermes_json && obj.contains_key("name") {
        return None;
    }
    kv_call_from_name_args(&value, Some(body))
}

/// Build a call from a JSON object (source text `raw`) with a
/// `name`/`function` field and an `arguments`/`parameters` field (the latter
/// defaulting to `{}`). A repeated key keeps its first value.
fn kv_call_from_name_args(value: &serde_json::Value, raw: Option<&str>) -> Option<ParsedToolCall> {
    let call = CallObject::new(value, raw);
    let name = call.member("name").or_else(|| call.member("function"))?;
    let name = name.as_str()?.to_string();
    if name.trim().is_empty() {
        return None;
    }
    let arguments = call
        .member("arguments")
        .or_else(|| call.member("parameters"));
    let arguments = match arguments {
        Some(value) => value_arguments_text(&value)?,
        None => "{}".to_string(),
    };
    Some(ParsedToolCall {
        name,
        arguments,
        id: None,
    })
}

/// Build a call from a `NAME {json}` / `NAME\n{json}` body: the text before the
/// first `{` is a plausible function name and the remainder is a JSON object.
fn kv_call_from_name_json(body: &str) -> Option<ParsedToolCall> {
    let brace = body.find('{')?;
    let name = body[..brace].trim();
    if !plausible_fn_name(name) {
        return None;
    }
    let value: serde_json::Value = serde_json::from_str(body[brace..].trim()).ok()?;
    if !value.is_object() {
        return None;
    }
    let arguments = serde_json::to_string(&value).ok()?;
    Some(ParsedToolCall {
        name: name.to_string(),
        arguments,
        id: None,
    })
}

/// Build a call from a `NAME key=value key=value` shell-style body. The first
/// token is a plausible function name and each remaining `key=value` token
/// becomes a schema-coerced argument. At least one `key=value` pair is required
/// so a bare word is not misread as a no-argument call.
fn kv_call_from_shell(body: &str, tools: Option<&[Tool]>) -> Option<ParsedToolCall> {
    let mut tokens = shell_split(body).into_iter();
    let name = tokens.next()?;
    if !plausible_fn_name(&name) {
        return None;
    }
    let fn_schema = minimax_m3_function_schema(tools, &name);

    let mut map = serde_json::Map::new();
    let mut saw_pair = false;
    for token in tokens {
        let Some(eq) = token.find('=') else { continue };
        let key = &token[..eq];
        if key.is_empty() {
            continue;
        }
        saw_pair = true;
        let param_schema = kv_param_schema(fn_schema, key);
        map.insert(
            key.to_string(),
            coerce_kv_value(&token[eq + 1..], param_schema),
        );
        if map.len() >= KV_GRAMMAR_MAX_PAIRS {
            break;
        }
    }
    if !saw_pair {
        return None;
    }

    let arguments = serde_json::to_string(&serde_json::Value::Object(map)).ok()?;
    Some(ParsedToolCall {
        name,
        arguments,
        id: None,
    })
}

/// The name a key/value call block declares: everything before the first
/// `<arg_key>`, with Laguna's `<function_name>...</function_name>` wrapper
/// peeled off when present (poolside/Laguna templates render the name inside
/// that tag).
// Used by: parse_kv_primary
fn kv_call_name(raw: &str) -> &str {
    if let Some(inner) = raw
        .strip_prefix("<function_name>")
        .and_then(|rest| rest.strip_suffix("</function_name>"))
    {
        return inner.trim();
    }
    raw
}

/// Whether `name` is a plausible bare function identifier (letters, digits, `_`,
/// `.`, `-`, no whitespace). Gates the name-prefixed and shell fallbacks so
/// bodies of other `<tool_call>`-wrapped formats are declined rather than
/// misclaimed.
fn plausible_fn_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

/// Split a body into shell-style tokens, honouring single and double quotes so a
/// quoted value such as `title="two words"` stays one token. Bounded by
/// [`KV_GRAMMAR_MAX_PAIRS`] tokens under adversarial input.
fn shell_split(s: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut chars = s.chars();

    while let Some(c) = chars.next() {
        match c {
            '"' | '\'' => {
                in_token = true;
                for qc in chars.by_ref() {
                    if qc == c {
                        break;
                    }
                    cur.push(qc);
                }
            }
            c if c.is_whitespace() => {
                if in_token {
                    tokens.push(std::mem::take(&mut cur));
                    in_token = false;
                    if tokens.len() >= KV_GRAMMAR_MAX_PAIRS {
                        return tokens;
                    }
                }
            }
            c => {
                in_token = true;
                cur.push(c);
            }
        }
    }
    if in_token {
        tokens.push(cur);
    }
    tokens
}

/// Look up a parameter's JSON schema inside a function's `parameters` object.
// Used by: GLM-4.7, LongCat, MiniMax M2, Qwen3-Coder
pub(super) fn kv_param_schema<'a>(
    fn_schema: Option<&'a serde_json::Value>,
    key: &str,
) -> Option<&'a serde_json::Value> {
    fn_schema?
        .get("properties")
        .and_then(|p| p.as_object())
        .and_then(|props| props.get(key))
}

/// Coerce a raw argument value using schema-aware rules: a `string`-typed
/// parameter keeps its raw text, an `integer`-typed one takes the shared
/// integer rule (so a zero-fraction float literal such as `5.0` becomes `5`),
/// and any other type (or no schema) falls back to a JSON parse, then a loose
/// literal parse (numbers, booleans, lists), then the raw string. Reuses the
/// MiniMax M3 schema-type mapper and fallback coercion.
///
/// This grammar deliberately stops at those two declared types rather than
/// running the full [`minimax_m3_typed_coerce`] path: the loose fallback is
/// what GLM-4.7 and LongCat have always used for every other type.
fn coerce_kv_value(raw: &str, param_schema: Option<&serde_json::Value>) -> serde_json::Value {
    if let Some(schema) = param_schema {
        match minimax_m3_schema_type(schema) {
            Some(M3Type::Str) => return serde_json::Value::String(raw.to_string()),
            Some(M3Type::Integer) => {
                if let Some(v) = parse_integer_literal(raw) {
                    return v;
                }
            }
            _ => {}
        }
    }
    minimax_m3_fallback_coerce(raw)
}

// ---------------------------------------------------------------------------
// Kimi K3 XTML
// ---------------------------------------------------------------------------

/// Kimi K3 XTML markers. The generation prompt primes the opening `think` (or
/// `response`) tag, so the model's own output starts with the body and the
/// first marker it emits is a close.
const K3_THINK_OPEN: &str = "<|open|>think<|sep|>";
const K3_THINK_CLOSE: &str = "<|close|>think<|sep|>";
const K3_RESPONSE_OPEN: &str = "<|open|>response<|sep|>";
const K3_RESPONSE_CLOSE: &str = "<|close|>response<|sep|>";
const K3_TOOLS_OPEN: &str = "<|open|>tools<|sep|>";
const K3_TOOLS_CLOSE: &str = "<|close|>tools<|sep|>";
const K3_CALL_OPEN: &str = "<|open|>call";
const K3_CALL_CLOSE: &str = "<|close|>call<|sep|>";
const K3_ARGUMENT_OPEN: &str = "<|open|>argument";
const K3_ARGUMENT_CLOSE: &str = "<|close|>argument<|sep|>";
const K3_JSON_OPEN: &str = "<|open|>json";
const K3_JSON_CLOSE: &str = "<|close|>json<|sep|>";
/// Closes the outer per-turn `message` wrapper. The wrapper's open is always
/// either primed by the generation prompt (the current turn) or written for a
/// prior turn's history, never generated by the model itself, so only the
/// close ever appears in a completion.
const K3_MESSAGE_CLOSE: &str = "<|close|>message<|sep|>";
const K3_SEP: &str = "<|sep|>";
/// The three bare structural markers, used only to sweep up a stray one that
/// survived [`strip_kimi_k3_markers`]'s tag-shaped passes.
const K3_OPEN: &str = "<|open|>";
const K3_CLOSE: &str = "<|close|>";
const K3_END_OF_MSG: &str = "<|end_of_msg|>";

/// Maximum number of `<|open|>call ...<|sep|>` blocks [`try_kimi_k3`] will
/// accept from a single model output, and the maximum number of
/// `<|open|>argument ...<|sep|>` entries accepted per call. Same defensive cap
/// as `MINIMAX_M2_MAX_CALLS` / `QWEN3_CODER_MAX_CALLS` / `MINIMAX_M3_MAX_CALLS`
/// / `KV_GRAMMAR_MAX_CALLS` elsewhere in this file: bounds memory amplification
/// under a long run of well-formed open tags from an adversarial or degenerate
/// generation, while leaving room for any real parallel-call or wide-argument
/// use.
const KIMI_K3_MAX_CALLS: usize = 1024;
const KIMI_K3_MAX_ARGUMENTS_PER_CALL: usize = 1024;

/// Structural markers [`try_kimi_k3`] counts when deciding whether an output
/// is really Kimi K3's XTML rather than another family's output that happens
/// to echo one of these strings, e.g. quoting it, or answering a question
/// about the format.
///
/// Mirrors [`try_harmony`]'s two-marker requirement (`<|channel|>` **and**
/// `<|message|>` both present, not either alone): claiming on any single one
/// of these used to be enough, so a lone `<|open|>response<|sep|>` echoed by
/// any model silently deleted everything the parser then treated as coming
/// "before" the response. A genuine K3 turn always clears two: the renderer
/// closes `response` on every turn (even a primed-open one), and always pairs
/// that with either a closed `think` block or an opened/closed `tools` block
/// alongside it, so requiring two raises the bar from "one distinctive
/// substring" to "two independently-spelled ones" without costing any real
/// K3 generation a claim.
const K3_STRUCTURAL_MARKERS: [&str; 12] = [
    K3_THINK_OPEN,
    K3_THINK_CLOSE,
    K3_RESPONSE_OPEN,
    K3_RESPONSE_CLOSE,
    K3_TOOLS_OPEN,
    K3_TOOLS_CLOSE,
    K3_CALL_OPEN,
    K3_CALL_CLOSE,
    K3_ARGUMENT_OPEN,
    K3_ARGUMENT_CLOSE,
    K3_JSON_OPEN,
    K3_JSON_CLOSE,
];

/// Try parsing Kimi K3's XTML generation.
///
/// ```text
/// REASONING<|close|>think<|sep|>
/// <|open|>response<|sep|>ANSWER<|close|>response<|sep|>
/// <|open|>tools<|sep|>
///   <|open|>call tool="get_weather" index="1"<|sep|>
///     <|open|>argument key="location" type="string"<|sep|>Seoul<|close|>argument<|sep|>
///   <|close|>call<|sep|>
/// <|close|>tools<|sep|>
/// ```
///
/// Declines (`None`) unless at least two of [`K3_STRUCTURAL_MARKERS`] are
/// present (#1743 security review); no other family emits any of them, but a
/// single one is not distinctive enough to claim the whole output on, since
/// that also decides what gets silently discarded as coming "before" it.
/// Reasoning is reported when the think block is still in the text;
/// `parser::parse_tool_calls` strips it before this runs, so on that path the
/// reasoning comes from the shared stream filter instead and this stays
/// `None`. The returned `content` never carries a K3 marker.
///
/// Argument values are typed by the `type` attribute the renderer wrote:
/// `string` is taken verbatim and every other type is parsed as JSON, falling
/// back to a string when the body does not parse. A whole-object
/// `<|open|>json type="object"<|sep|>` block is re-serialized compactly when it
/// parses as an object, and passed through verbatim when it does not, so a
/// malformed body reaches the caller as the model wrote it rather than as an
/// invented shape.
pub fn try_kimi_k3(text: &str) -> Option<ToolCallParseResult> {
    let marker_hits = K3_STRUCTURAL_MARKERS
        .iter()
        .filter(|marker| text.contains(**marker))
        .count();
    if marker_hits < 2 {
        return None;
    }

    // Reasoning: everything up to the first think close, minus the open tag
    // when the model emitted one.
    let (reasoning, rest) = match text.find(K3_THINK_CLOSE) {
        Some(close) => {
            let head = &text[..close];
            let body = match head.find(K3_THINK_OPEN) {
                Some(open) => &head[open + K3_THINK_OPEN.len()..],
                None => head,
            };
            (Some(body), &text[close + K3_THINK_CLOSE.len()..])
        }
        None => (None, text),
    };

    let tools_region = rest.find(K3_TOOLS_OPEN);
    let content = match rest.find(K3_RESPONSE_OPEN) {
        Some(open) => {
            let body = &rest[open + K3_RESPONSE_OPEN.len()..];
            match body.find(K3_RESPONSE_CLOSE) {
                Some(close) => &body[..close],
                // Unclosed: the answer runs to the tool block, or to the end.
                None => match body.find(K3_TOOLS_OPEN) {
                    Some(tools) => &body[..tools],
                    None => body,
                },
            }
        }
        // No response tag at all: whatever precedes the tool block is the
        // answer.
        None => match tools_region {
            Some(tools) => &rest[..tools],
            None => rest,
        },
    };

    let mut calls = Vec::new();
    let mut errors = Vec::new();
    if let Some(tools_at) = tools_region {
        let body = &rest[tools_at + K3_TOOLS_OPEN.len()..];
        let body = match body.find(K3_TOOLS_CLOSE) {
            Some(close) => &body[..close],
            None => body,
        };
        parse_kimi_k3_calls(body, &mut calls, &mut errors);
    }

    let reasoning = reasoning.map(str::trim).filter(|r| !r.is_empty());
    Some(ToolCallParseResult {
        format: Some(ToolCallFormat::KimiK3),
        tool_calls: calls,
        errors,
        content: parser_content(|| strip_kimi_k3_markers(content).trim().to_string()),
        reasoning_content: reasoning.map(str::to_string),
    })
}

/// Parse the `<|open|>call ...<|sep|> ... <|close|>call<|sep|>` blocks inside a
/// `tools` region.
fn parse_kimi_k3_calls(body: &str, calls: &mut Vec<ParsedToolCall>, errors: &mut Vec<String>) {
    let mut rest = body;
    while let Some(at) = rest.find(K3_CALL_OPEN) {
        let after = &rest[at + K3_CALL_OPEN.len()..];
        let Some(header_end) = after.find(K3_SEP) else {
            errors.push("unterminated tool call header".to_string());
            break;
        };
        let header = &after[..header_end];
        let call_body_start = &after[header_end + K3_SEP.len()..];
        let (call_body, consumed) = match call_body_start.find(K3_CALL_CLOSE) {
            Some(close) => (&call_body_start[..close], close + K3_CALL_CLOSE.len()),
            None => {
                errors.push("unterminated tool call".to_string());
                break;
            }
        };

        if let Some(name) = kimi_k3_attribute(header, "tool").filter(|n| !n.trim().is_empty()) {
            if let Some(arguments) = parse_kimi_k3_arguments(call_body) {
                calls.push(ParsedToolCall {
                    name,
                    arguments,
                    id: None,
                });
            } else {
                errors.push(format!(
                    "invalid arguments for {name}: expected a JSON object"
                ));
            }
        } else {
            errors.push("missing tool name".to_string());
        }
        if calls.len() + errors.len() >= KIMI_K3_MAX_CALLS {
            break;
        }
        rest = &call_body_start[consumed..];
    }
}

/// Turn one call body into the OpenAI `arguments` JSON string.
///
/// A whole-object `<|open|>json ...<|sep|>` block is honored only when it
/// precedes the first `<|open|>argument` in the body. The renderer never
/// emits both forms for the same call (`assistant_body` picks one of
/// `K3Arguments::Entries` or `K3Arguments::RawJson`), so a `json` block that
/// appears after an explicit `argument` entry is not the renderer's own
/// output; it is text a model wrote, and previously taking it as the whole
/// arguments object let a model quote attacker-controlled text into a string
/// argument and have it silently replace every argument already parsed.
fn parse_kimi_k3_arguments(call_body: &str) -> Option<String> {
    let json_at = call_body.find(K3_JSON_OPEN);
    let argument_at = call_body.find(K3_ARGUMENT_OPEN);
    let json_leads = match (json_at, argument_at) {
        (Some(json), Some(argument)) => json < argument,
        (Some(_), None) => true,
        (None, _) => false,
    };
    if json_leads && let Some(at) = json_at {
        let after = &call_body[at + K3_JSON_OPEN.len()..];
        let header_end = after.find(K3_SEP)?;
        let raw_start = &after[header_end + K3_SEP.len()..];
        let (raw, _) = raw_start.split_once(K3_JSON_CLOSE)?;
        let object =
            serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(raw).ok()?;
        return Some(serde_json::Value::Object(object).to_string());
    }

    let mut object = serde_json::Map::new();
    let mut rest = call_body;
    while let Some(at) = rest.find(K3_ARGUMENT_OPEN) {
        let after = &rest[at + K3_ARGUMENT_OPEN.len()..];
        let header_end = after.find(K3_SEP)?;
        let header = &after[..header_end];
        let value_start = &after[header_end + K3_SEP.len()..];
        let (value, remainder) = value_start.split_once(K3_ARGUMENT_CLOSE)?;
        let key = kimi_k3_attribute(header, "key")?;
        let value_type = kimi_k3_attribute(header, "type").unwrap_or_default();
        object.insert(key, kimi_k3_typed_value(&value_type, value));
        if object.len() >= KIMI_K3_MAX_ARGUMENTS_PER_CALL {
            break;
        }
        rest = remainder;
    }
    Some(serde_json::Value::Object(object).to_string())
}

/// Coerce one argument body by the `type` attribute the renderer wrote.
fn kimi_k3_typed_value(value_type: &str, value: &str) -> serde_json::Value {
    if value_type == "string" {
        return serde_json::Value::String(value.to_string());
    }
    serde_json::from_str::<serde_json::Value>(value)
        .unwrap_or_else(|_| serde_json::Value::String(value.to_string()))
}

/// Read one `key="value"` attribute out of an XTML tag header.
///
/// The header is the text between the tag name and `<|sep|>`, e.g.
/// ` tool="get_weather" index="1"`. Values are unescaped in the reverse of the
/// renderer's order (`&quot;` before `&amp;`) so a value that really contained
/// `&quot;` survives the round trip.
fn kimi_k3_attribute(header: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let mut search = header;
    let mut consumed = 0usize;
    while let Some(at) = search.find(&needle) {
        let absolute = consumed + at;
        // Require an attribute boundary before the key so `index=` cannot be
        // matched inside another attribute's value or name. Any ASCII
        // whitespace counts, not just a literal space: a header split across
        // a newline (`<|open|>argument\nkey="path"`) is still one attribute
        // list, and rejecting it on the character class dropped that argument
        // while keeping the rest of the call.
        let boundary = absolute == 0
            || header[..absolute]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_whitespace());
        let after = &header[absolute + needle.len()..];
        if boundary && let Some(end) = after.find('"') {
            return Some(unescape_kimi_k3_attr(&after[..end]));
        }
        consumed = absolute + needle.len();
        search = &header[consumed..];
    }
    None
}

fn unescape_kimi_k3_attr(value: &str) -> String {
    value.replace("&quot;", "\"").replace("&amp;", "&")
}

/// Remove any stray K3 marker from a content span.
///
/// The extraction above already bounds the span, so this only fires on
/// malformed output (an unclosed tag, a marker the model emitted out of
/// place). Content must never carry a marker.
fn strip_kimi_k3_markers(text: &str) -> String {
    let mut out = text.to_string();
    for marker in [
        K3_THINK_OPEN,
        K3_THINK_CLOSE,
        K3_RESPONSE_OPEN,
        K3_RESPONSE_CLOSE,
        K3_TOOLS_OPEN,
        K3_TOOLS_CLOSE,
        K3_CALL_CLOSE,
        K3_ARGUMENT_CLOSE,
        K3_JSON_CLOSE,
        K3_MESSAGE_CLOSE,
    ] {
        out = out.replace(marker, "");
    }
    // The openers that carry attributes have no fixed length, so a `replace`
    // table cannot reach them: `<|open|>call tool="x" index="1"<|sep|>` and the
    // `argument` / `json` forms end wherever the model closed the tag header.
    out = strip_kimi_k3_open_tag_headers(&out);
    // Whatever is left is a bare marker with no partner. Sweeping it here is
    // what lets the doc comment above say "never" rather than "usually".
    for marker in [K3_OPEN, K3_CLOSE, K3_SEP, K3_END_OF_MSG] {
        out = out.replace(marker, "");
    }
    out
}

/// Remove every `<|open|>…<|sep|>` tag header, attributes and all.
///
/// An unterminated trailing `<|open|>` is left for the bare-marker sweep in
/// [`strip_kimi_k3_markers`] rather than swallowing the rest of the text: a
/// generation truncated mid-header would otherwise lose its whole tail, and
/// the tail is the part a user would want to see.
fn strip_kimi_k3_open_tag_headers(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(K3_OPEN) {
        let after_open = &rest[start + K3_OPEN.len()..];
        let Some(sep) = after_open.find(K3_SEP) else {
            break;
        };
        out.push_str(&rest[..start]);
        rest = &after_open[sep + K3_SEP.len()..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- Harmony route classifier --

    #[test]
    fn harmony_route_classifies_channels() {
        assert_eq!(harmony_route("", "analysis"), HarmonyRoute::Reasoning);
        assert_eq!(harmony_route("", "final"), HarmonyRoute::Content);
        assert_eq!(harmony_route("", "commentary"), HarmonyRoute::Content);
        assert_eq!(harmony_route("", " analysis"), HarmonyRoute::Reasoning);
        assert_eq!(harmony_route("", "weird"), HarmonyRoute::Drop);
        assert_eq!(harmony_route("", ""), HarmonyRoute::Drop);
        assert_eq!(
            harmony_route("", "commentary to=functions.get_weather <|constrain|>json"),
            HarmonyRoute::ToolCall
        );
        assert_eq!(
            harmony_route("", "analysis to=functions.f"),
            HarmonyRoute::ToolCall
        );
        // A recipient in the role header is a call too (#2464).
        assert_eq!(
            harmony_route(" to=functions.f", "commentary <|constrain|>json"),
            HarmonyRoute::ToolCall
        );
    }

    #[test]
    fn harmony_role_suffix_reads_only_a_trailing_role_header() {
        assert_eq!(harmony_role_suffix("<|end|><|start|>assistant"), Some(""));
        assert_eq!(
            harmony_role_suffix("<|start|>assistant to=functions.f"),
            Some(" to=functions.f")
        );
        assert_eq!(harmony_role_suffix("plain text"), None);
        assert_eq!(harmony_role_suffix("<|start|>assistant<|end|>"), None);
        assert_eq!(harmony_role_suffix("<|start|>assistantx"), None);
        // Bounded to what the stream holds, so both paths agree.
        let long = format!(
            "<|start|>assistant to={}",
            "x".repeat(HARMONY_MAX_ROLE_SUFFIX)
        );
        assert_eq!(harmony_role_suffix(&long), None);
    }

    #[test]
    fn try_harmony_reads_a_role_header_recipient_as_a_call() {
        let raw = concat!(
            "<|channel|>analysis<|message|>Think.<|end|>",
            "<|start|>assistant to=functions.get_weather<|channel|>commentary json",
            "<|message|>{\"city\": \"Paris\"}<|call|>"
        );
        let result = try_harmony(raw).expect("harmony output");
        assert_eq!(result.content, "");
        assert_eq!(result.reasoning_content.as_deref(), Some("Think."));
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(result.tool_calls[0].arguments, r#"{"city":"Paris"}"#);
    }

    // -- Hermes / Qwen --

    #[test]
    fn hermes_single_tool_call() {
        let text =
            r#"<tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call>"#;
        let result = try_hermes(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert!(result.tool_calls[0].arguments.contains("Paris"));
        assert_eq!(result.format, Some(ToolCallFormat::Hermes));
    }

    #[test]
    fn hermes_multiple_tool_calls() {
        let text = r#"<tool_call>{"name": "a", "arguments": {}}</tool_call><tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>"#;
        let result = try_hermes(text).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "a");
        assert_eq!(result.tool_calls[1].name, "b");
    }

    #[test]
    fn hermes_with_content_before() {
        let text = r#"Let me check the weather.
<tool_call>{"name": "get_weather", "arguments": {"location": "Tokyo"}}</tool_call>"#;
        let result = try_hermes(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert!(result.content.contains("check the weather"));
    }

    #[test]
    fn hermes_no_match() {
        assert!(try_hermes("Hello, world!").is_none());
    }

    // -- Llama 3.x --

    #[test]
    fn llama3_single_call() {
        let text = r#"{"name": "search", "parameters": {"query": "rust"}}"#;
        let result = try_llama3(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "search");
        assert!(result.tool_calls[0].arguments.contains("rust"));
    }

    #[test]
    fn llama3_with_python_tag() {
        let text = r#"<|python_tag|>{"name": "calc", "parameters": {"expr": "2+2"}}"#;
        let result = try_llama3(text).unwrap();
        assert_eq!(result.tool_calls[0].name, "calc");
    }

    #[test]
    fn llama3_array() {
        let text = r#"[{"name": "a", "parameters": {}}, {"name": "b", "parameters": {"x": 1}}]"#;
        let result = try_llama3(text).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
    }

    // -- Mistral Nemo --

    #[test]
    fn mistral_nemo_single_call() {
        let text = r#"[TOOL_CALLS] [{"name": "get_time", "arguments": {"tz": "UTC"}}]"#;
        let result = try_mistral_nemo(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_time");
    }

    #[test]
    fn mistral_nemo_no_prefix() {
        assert!(try_mistral_nemo(r#"[{"name": "x", "arguments": {}}]"#).is_none());
    }

    // -- Mistral (bracketed) --

    #[test]
    fn mistral_bracket_single_call() {
        let text = r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}"#;
        let result = try_mistral_bracket(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Paris");
        assert_eq!(result.format, Some(ToolCallFormat::Mistral));
    }

    #[test]
    fn mistral_bracket_nested_braces_and_newlines() {
        // The greedy dotall `.*` in the arguments capture must reach the
        // final closing brace even when the JSON itself contains nested
        // objects and embedded newlines.
        let text = "[TOOL_CALLS]search[ARGS]{\"filter\": {\"nested\": true},\n \"n\": 2}";
        let result = try_mistral_bracket(text).unwrap();
        assert_eq!(result.tool_calls[0].name, "search");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["filter"]["nested"], true);
        assert_eq!(args["n"], 2);
    }

    #[test]
    fn mistral_bracket_old_format_regression_returns_none() {
        // The older Mistral Nemo JSON-array format carries no `[ARGS]`
        // marker, so `try_mistral_bracket` must decline it and let the
        // dispatcher fall through to `try_mistral_nemo`.
        let text = r#"[TOOL_CALLS] [{"name": "x", "arguments": {}}]"#;
        assert!(try_mistral_bracket(text).is_none());
    }

    #[test]
    fn mistral_bracket_leading_content_returns_none() {
        // The spec strips `[TOOL_CALLS]` after trimming, mirroring
        // `try_mistral_nemo`'s `strip_prefix` behaviour: leading prose before
        // the marker means the prefix strip fails, so this format declines
        // rather than scanning mid-string for the marker.
        let text = "Sure![TOOL_CALLS]fn[ARGS]{}";
        assert!(try_mistral_bracket(text).is_none());
    }

    #[test]
    fn mistral_bracket_no_args_marker_no_quadratic_blowup() {
        // Adversarial body: `[TOOL_CALLS]` followed by a long run of word
        // characters with no `[ARGS]` marker anywhere. The `(\w+)` capture in
        // `^\s*(\w+)\[ARGS\]\s*(\{.*\})` backtracks one character at a time
        // looking for the literal `[ARGS]` that never appears, so this must
        // stay linear rather than hang.
        let mut text = String::from("[TOOL_CALLS]");
        text.push_str(&"a".repeat(50_000));

        let start = std::time::Instant::now();
        let result = try_mistral_bracket(&text);
        let elapsed = start.elapsed();

        // Should complete in well under one second on any reasonable hardware.
        assert!(
            elapsed.as_secs() < 2,
            "parsing took {elapsed:?}; suggests catastrophic backtracking"
        );
        assert!(result.is_none()); // Let Nemo handle the shared prefix.
        assert!(try_mistral_nemo(&text).unwrap().failed("stop"));
    }

    #[test]
    fn mistral_bracket_unclosed_args_no_quadratic_blowup() {
        // Adversarial body: `[TOOL_CALLS]fn[ARGS]{` followed by a long run of
        // word characters with no closing brace. The dotall `(\{.*\})` group
        // cannot match without a closing `}`, so the regex must fail fast
        // rather than degrade while `.*` backtracks across the whole buffer.
        let mut text = String::from("[TOOL_CALLS]fn[ARGS]{");
        text.push_str(&"a".repeat(50_000));

        let start = std::time::Instant::now();
        let result = try_mistral_bracket(&text);
        let elapsed = start.elapsed();

        // Should complete in well under one second on any reasonable hardware.
        assert!(
            elapsed.as_secs() < 2,
            "parsing took {elapsed:?}; suggests catastrophic backtracking"
        );
        // The streamer started the call at its `{` (#4019).
        let result = result.unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(
            result.tool_calls[0].arguments.len(),
            text.len() - "[TOOL_CALLS]fn[ARGS]".len()
        );
        assert_eq!(result.errors, ["truncated Mistral tool call arguments"]);
    }

    // -- Functionary v3.1 --

    #[test]
    fn functionary_v31_single_call() {
        let text = r#"<function=get_weather>{"location": "Berlin"}</function>"#;
        let result = try_functionary_v31(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert!(result.tool_calls[0].arguments.contains("Berlin"));
    }

    #[test]
    fn functionary_v31_no_match() {
        assert!(try_functionary_v31("Hello!").is_none());
    }

    #[test]
    fn functionary_v31_malformed_trailing_tag_preserves_prior_calls() {
        // A trailing malformed tag (no '>' at all) must not discard already-parsed calls.
        // Before the fix, the '?' operator would abort the entire function, returning None.
        let text =
            r#"<function=get_weather>{"location": "Berlin"}</function><function=broken_no_close"#;
        let result = try_functionary_v31(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert!(result.tool_calls[0].arguments.contains("Berlin"));
    }

    // -- Functionary v3.2 --

    #[test]
    fn functionary_v32_single_call() {
        let text = ">>>get_weather\n{\"location\": \"London\"}";
        let result = try_functionary_v32(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
    }

    #[test]
    fn functionary_v32_skips_all_segment() {
        let text = ">>>all\nHello\n>>>get_weather\n{\"location\": \"Tokyo\"}";
        let result = try_functionary_v32(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
    }

    #[test]
    fn functionary_v32_multiple_calls() {
        let text = ">>>fn_a\n{\"x\": 1}\n>>>fn_b\n{\"y\": 2}";
        let result = try_functionary_v32(text).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "fn_a");
        assert_eq!(result.tool_calls[1].name, "fn_b");
    }

    #[test]
    fn functionary_v32_no_false_positive_mid_line() {
        // >>> appearing mid-line (e.g. shell output) must NOT match
        let text = "The output was: foo>>>bar\nsome more text";
        assert!(try_functionary_v32(text).is_none());
    }

    #[test]
    fn functionary_v32_ignores_python_prompts_and_quotes() {
        for text in [
            ">>> print(1)\n1",
            "Example:\n>>> answer\n42",
            ">>> quoted text",
        ] {
            assert!(try_functionary_v32(text).is_none(), "{text}");
        }
        assert!(
            try_functionary_v32(">>> get_weather\n{}")
                .unwrap()
                .has_tool_calls()
        );
        assert!(
            try_functionary_v32(">>>get_weather\n{")
                .unwrap()
                .failed("stop")
        );
    }

    #[test]
    fn functionary_v32_no_false_positive_blockquote() {
        // >>> in a blockquote-like context mid-sentence must not match
        let text = "Here is an example: >>>function_name\n{}";
        assert!(try_functionary_v32(text).is_none());
    }

    #[test]
    fn functionary_v32_content_before_first_marker() {
        let text = "Some preamble\n>>>get_weather\n{\"location\": \"Berlin\"}";
        let result = try_functionary_v32(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.content, "Some preamble");
    }

    // -- Command R --

    #[test]
    fn command_r_single_call() {
        let text = "Action: get_weather\nAction Input: {\"location\": \"Paris\"}";
        let result = try_command_r(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert!(result.tool_calls[0].arguments.contains("Paris"));
        assert_eq!(result.format, Some(ToolCallFormat::CommandR));
    }

    #[test]
    fn command_r_multiple_calls() {
        let text = "Action: fn_a\nAction Input: {\"x\": 1}\nAction: fn_b\nAction Input: {\"y\": 2}";
        let result = try_command_r(text).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "fn_a");
        assert_eq!(result.tool_calls[1].name, "fn_b");
    }

    #[test]
    fn command_r_with_content_before() {
        let text = "I need to check the weather.\nAction: get_weather\nAction Input: {\"city\": \"Tokyo\"}";
        let result = try_command_r(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert!(result.content.contains("check the weather"));
    }

    #[test]
    fn command_r_no_match() {
        assert!(try_command_r("Hello, world!").is_none());
        assert!(try_command_r("Action without colon").is_none());
        assert!(try_command_r("Action: review\nSee the Action Input: field below.").is_none());
        assert!(try_command_r("Action Input: {}\nAction: review").is_none());
        assert!(
            try_command_r("Action: Review the proposal\nAction Input: meeting notes").is_none()
        );
    }

    #[test]
    fn command_r_invalid_json_reported() {
        let text = "Action: fn\nAction Input: not-json";
        assert!(try_command_r(text).unwrap().failed("stop"));
    }

    // -- Granite 3.3 --

    #[test]
    fn granite_single_call() {
        let text = r#"<response><tool_call>{"name": "get_weather", "arguments": {"city": "Seoul"}}</tool_call></response>"#;
        let result = try_granite(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert!(result.tool_calls[0].arguments.contains("Seoul"));
        assert_eq!(result.format, Some(ToolCallFormat::Granite));
    }

    #[test]
    fn granite_multiple_calls() {
        let text = r#"<response><tool_call>{"name": "a", "arguments": {}}</tool_call><tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call></response>"#;
        let result = try_granite(text).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "a");
        assert_eq!(result.tool_calls[1].name, "b");
    }

    #[test]
    fn granite_with_content_before_response_tag() {
        let text = r#"Let me help.<response><tool_call>{"name": "search", "arguments": {"q": "rust"}}</tool_call></response>"#;
        let result = try_granite(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert!(result.content.contains("Let me help"));
    }

    #[test]
    fn granite_no_match() {
        assert!(try_granite("Hello, world!").is_none());
        assert!(
            try_granite("<tool_call>{\"name\": \"fn\", \"arguments\": {}}</tool_call>").is_none()
        );
    }

    // -- DeepSeek V3/R1 (Hermes format with think blocks) --

    #[test]
    fn deepseek_tool_call_via_hermes_with_think_block() {
        // DeepSeek wraps reasoning in <think> blocks; tool calls use <tool_call> tags.
        // Hermes parser handles the tool calls after think-block stripping in parser.rs.
        let text = r#"<think>Let me call the weather API.</think>
<tool_call>{"name": "get_weather", "arguments": {"location": "Beijing"}}</tool_call>"#;

        // Strip think blocks as the parser does
        let cleaned: String = {
            let mut result = String::new();
            let mut remaining = text;
            while let Some(start) = remaining.find("<think>") {
                result.push_str(&remaining[..start]);
                if let Some(end) = remaining[start..].find("</think>") {
                    remaining = &remaining[start + end + "</think>".len()..];
                } else {
                    remaining = "";
                }
            }
            result.push_str(remaining);
            result
        };

        let result = try_hermes(cleaned.trim()).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert!(result.tool_calls[0].arguments.contains("Beijing"));
    }

    // -- Gemma 4 --

    #[test]
    fn test_gemma4_no_args() {
        let text = "<|tool_call>call:get_time{}<tool_call|>";
        let result = try_gemma4(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_time");
        assert_eq!(result.tool_calls[0].arguments, "{}");
        assert_eq!(result.format, Some(ToolCallFormat::Gemma4));
    }

    #[test]
    fn test_gemma4_string_arg() {
        let text = "<|tool_call>call:get_weather{location:<|\"|>Tokyo<|\"|>}<tool_call|>";
        let result = try_gemma4(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "Tokyo");
    }

    #[test]
    fn test_gemma4_mixed_types() {
        // string + number + boolean
        let text =
            "<|tool_call>call:search{query:<|\"|>rust<|\"|>,limit:10,active:true}<tool_call|>";
        let result = try_gemma4(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "search");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["query"], "rust");
        assert_eq!(args["limit"], 10);
        assert_eq!(args["active"], true);
    }

    #[test]
    fn test_gemma4_multiple_calls() {
        let text = "<|tool_call>call:get_time{}<tool_call|><|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}<tool_call|>";
        let result = try_gemma4(text).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "get_time");
        assert_eq!(result.tool_calls[1].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[1].arguments).unwrap();
        assert_eq!(args["location"], "Paris");
    }

    #[test]
    fn test_gemma4_with_content_before() {
        let text = "Let me check the weather.\n<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<tool_call|>";
        let result = try_gemma4(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert!(result.content.contains("check the weather"));
        assert_eq!(result.tool_calls[0].name, "get_weather");
    }

    #[test]
    fn test_gemma4_empty_string_value() {
        let text = "<|tool_call>call:fn{key:<|\"|><|\"|>}<tool_call|>";
        let result = try_gemma4(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["key"], "");
    }

    #[test]
    fn test_gemma4_string_with_special_chars() {
        // Strings containing double quotes and backslashes
        let text = r#"<|tool_call>call:fn{msg:<|"|>hello "world" and \path\<|"|>}<tool_call|>"#;
        let result = try_gemma4(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["msg"], r#"hello "world" and \path\"#);
    }

    #[test]
    fn test_gemma4_string_with_comma() {
        // Commas inside string values must not split the argument list
        let text = r#"<|tool_call>call:fn{msg:<|"|>hello, world<|"|>,count:3}<tool_call|>"#;
        let result = try_gemma4(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["msg"], "hello, world");
        assert_eq!(args["count"], 3);
    }

    #[test]
    fn test_gemma4_no_match() {
        // Regular Hermes tag should not match
        assert!(try_gemma4(r#"<tool_call>{"name": "fn", "arguments": {}}</tool_call>"#).is_none());
        // Plain text should not match
        assert!(try_gemma4("Hello, world!").is_none());
    }

    // -- Function-calling Gemma --

    #[test]
    fn function_gemma_no_args() {
        let text = "<start_function_call>call:get_time{}<end_function_call>";
        let result = try_function_gemma(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_time");
        assert_eq!(result.tool_calls[0].arguments, "{}");
        assert_eq!(result.format, Some(ToolCallFormat::FunctionGemma));
    }

    #[test]
    fn function_gemma_escaped_string_arg() {
        let text = "<start_function_call>call:get_weather{location:<escape>Tokyo<escape>}<end_function_call>";
        let result = try_function_gemma(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "Tokyo");
    }

    #[test]
    fn function_gemma_escaped_string_with_comma_and_brace() {
        // Escaped literal strings may themselves contain commas and braces
        // without being split into extra arguments or unbalancing depth.
        let text = "<start_function_call>call:fn{msg:<escape>hello, {world}<escape>,count:3}<end_function_call>";
        let result = try_function_gemma(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["msg"], "hello, {world}");
        assert_eq!(args["count"], 3);
    }

    #[test]
    fn function_gemma_numeric_and_boolean_values() {
        let text = "<start_function_call>call:search{limit:10,ratio:1.5,active:true,disabled:false}<end_function_call>";
        let result = try_function_gemma(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["limit"], 10);
        assert_eq!(args["ratio"], 1.5);
        assert_eq!(args["active"], true);
        assert_eq!(args["disabled"], false);
    }

    #[test]
    fn function_gemma_bare_token_falls_back_to_raw_string() {
        // A bare token that is not valid JSON (an unquoted identifier) falls
        // back to a raw string instead of being dropped.
        let text = "<start_function_call>call:fn{mode:fast}<end_function_call>";
        let result = try_function_gemma(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["mode"], "fast");
    }

    #[test]
    fn function_gemma_multiple_args() {
        let text = "<start_function_call>call:book{city:<escape>Paris<escape>,nights:3,refundable:false}<end_function_call>";
        let result = try_function_gemma(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Paris");
        assert_eq!(args["nights"], 3);
        assert_eq!(args["refundable"], false);
    }

    #[test]
    fn function_gemma_multiple_calls() {
        let text = "<start_function_call>call:get_time{}<end_function_call><start_function_call>call:get_weather{location:<escape>Paris<escape>}<end_function_call>";
        let result = try_function_gemma(text).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "get_time");
        assert_eq!(result.tool_calls[1].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[1].arguments).unwrap();
        assert_eq!(args["location"], "Paris");
    }

    #[test]
    fn function_gemma_with_content_before() {
        let text = "Let me check the weather.\n<start_function_call>call:get_weather{city:<escape>Tokyo<escape>}<end_function_call>";
        let result = try_function_gemma(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert!(result.content.contains("check the weather"));
        assert_eq!(result.tool_calls[0].name, "get_weather");
    }

    #[test]
    fn function_gemma_no_match() {
        // Gemma 4's own marker family must not be claimed by this parser.
        assert!(try_function_gemma("<|tool_call>call:fn{}<tool_call|>").is_none());
        // Plain text should not match.
        assert!(try_function_gemma("Hello, world!").is_none());
    }

    #[test]
    fn function_gemma_malformed_call_body_reports_error() {
        // Markers present, but no `call:NAME{...}` body inside them.
        let text = "<start_function_call>not a call<end_function_call>";
        assert!(try_function_gemma(text).unwrap().failed("stop"));
    }

    // -- Generic JSON --

    #[test]
    fn generic_json_single() {
        let text = r#"{"name": "fn1", "arguments": {"a": 1}}"#;
        let result = try_generic_json(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "fn1");
    }

    #[test]
    fn generic_json_array() {
        let text = r#"[{"name": "a", "arguments": {}}, {"name": "b", "parameters": {"x": 1}}]"#;
        let result = try_generic_json(text).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
    }

    #[test]
    fn generic_json_reports_rejected_members() {
        let result =
            try_generic_json(r#"[{"name":"ok","arguments":{}},{"name":"bad","arguments":7}]"#)
                .unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.errors.len(), 1);
        assert!(result.content.is_empty());
    }

    #[test]
    fn generic_json_not_a_tool_call() {
        assert!(try_generic_json(r#"{"key": "value"}"#).is_none());
    }

    // -- MiniMax M2 --

    #[test]
    fn minimax_m2_single_tool_call() {
        // From upstream test_tool_parsing.py: single invoke with a string parameter
        let text = "<invoke name=\"get_current_temperature\">\n<parameter name=\"location\">London</parameter>\n</invoke>";
        let result = try_minimax_m2(text, None).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_current_temperature");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "London");
        assert_eq!(result.format, Some(ToolCallFormat::MinimaxM2));
    }

    #[test]
    fn minimax_m2_parallel_tool_calls() {
        // From upstream test_minimax_m2: two parallel invocations in one response
        let text = "<invoke name=\"search\">\n<parameter name=\"query\">weather</parameter>\n</invoke>\n<invoke name=\"read_file\">\n<parameter name=\"path\">/tmp/test.txt</parameter>\n</invoke>";
        let result = try_minimax_m2(text, None).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "search");
        let args0: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args0["query"], "weather");
        assert_eq!(result.tool_calls[1].name, "read_file");
        let args1: serde_json::Value =
            serde_json::from_str(&result.tool_calls[1].arguments).unwrap();
        assert_eq!(args1["path"], "/tmp/test.txt");
    }

    #[test]
    fn minimax_m2_numeric_params() {
        // Upstream gives a parameter with no schema entry the type `["string"]`,
        // so numeric-looking text stays text unless the tool declares it.
        let text = "<invoke name=\"multiply\">\n<parameter name=\"a\">12234585</parameter>\n<parameter name=\"b\">48838483920</parameter>\n</invoke>";
        let result = try_minimax_m2(text, None).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "multiply");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["a"], "12234585");
        assert_eq!(args["b"], "48838483920");
    }

    #[test]
    fn minimax_m2_boolean_param() {
        let text = "<invoke name=\"fn\">\n<parameter name=\"active\">true</parameter>\n</invoke>";
        let result = try_minimax_m2(text, None).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["active"], "true");
    }

    #[test]
    fn minimax_m2_null_param() {
        let text = "<invoke name=\"fn\">\n<parameter name=\"val\">null</parameter>\n</invoke>";
        let result = try_minimax_m2(text, None).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["val"], serde_json::Value::Null);
    }

    #[test]
    fn minimax_m2_json_object_param() {
        // An undeclared M2 parameter is `["string"]` upstream, so a JSON-shaped
        // object stays the text the model wrote.
        let text = "<invoke name=\"fn\">\n<parameter name=\"config\">{\"key\": \"val\", \"n\": 1}</parameter>\n</invoke>";
        let result = try_minimax_m2(text, None).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["config"], "{\"key\": \"val\", \"n\": 1}");
    }

    #[test]
    fn minimax_m2_no_match_plain_text() {
        assert!(try_minimax_m2("Hello, world!", None).is_none());
    }

    #[test]
    fn minimax_m2_no_match_hermes_format() {
        assert!(
            try_minimax_m2(
                r#"<tool_call>{"name": "fn", "arguments": {}}</tool_call>"#,
                None
            )
            .is_none()
        );
    }

    #[test]
    fn minimax_m2_single_quotes_name() {
        // Name quoted with single quotes (edge case)
        let text = "<invoke name='search'>\n<parameter name='query'>rust</parameter>\n</invoke>";
        let result = try_minimax_m2(text, None).unwrap();
        assert_eq!(result.tool_calls[0].name, "search");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["query"], "rust");
    }

    #[test]
    fn minimax_m2_missing_close_invoke() {
        // No </invoke> closing tag: still parses what it can
        let text = "<invoke name=\"search\">\n<parameter name=\"query\">rust</parameter>\n";
        let result = try_minimax_m2(text, None).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "search");
    }

    #[test]
    fn minimax_m2_lone_quote_in_name_does_not_panic() {
        // A model emitting `<invoke name=">...` previously caused a runtime
        // panic in `extract_quoted_name` (`s[1..s.len() - 1]` with len=1 is
        // `1..0`).  The fix gates the slice on `s.len() >= 2` so the lone
        // quote is treated as a bare (invalid) name and the parser either
        // skips that block or returns no calls — but never panics.
        let text = "<invoke name=\">\n<parameter name=\"k\">v</parameter>\n</invoke>";
        // Must not panic.
        let _ = try_minimax_m2(text, None);

        // Same check for a single apostrophe.
        let text = "<invoke name='>\n<parameter name=\"k\">v</parameter>\n</invoke>";
        let _ = try_minimax_m2(text, None);

        // Same check inside a parameter name.
        let text = "<invoke name=\"fn\">\n<parameter name=\">v</parameter>\n</invoke>";
        let _ = try_minimax_m2(text, None);
    }

    #[test]
    fn minimax_m2_trailing_malformed_invoke_preserves_prior_calls() {
        // A trailing `<invoke name=` without a closing `>` previously caused
        // the entire parse to abort via `?`, discarding the already-parsed
        // first call.  Same fix pattern as
        // `functionary_v31_malformed_trailing_tag_preserves_prior_calls`.
        let text = "<invoke name=\"get_weather\">\n<parameter name=\"loc\">Paris</parameter>\n</invoke><invoke name=\"broken_no_close";
        let result = try_minimax_m2(text, None).unwrap();
        assert_eq!(result.errors.len(), 1);
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["loc"], "Paris");
    }

    #[test]
    fn minimax_m2_malformed_parameter_no_quadratic_blowup() {
        // Adversarial body filled with `<parameter name=` fragments that never
        // close with '>'. Before the fix, each loop iteration re-scanned the
        // entire remaining buffer for '>' (O(N) per iteration, N iterations =
        // O(N^2)) so a 1 MB run pinned a thread for ~15 s. After the fix, the
        // missing-'>' branch breaks out of the loop on the first hit.
        //
        // Test on a size that would have taken multiple seconds before the
        // fix; with the fix this completes in milliseconds.
        let mut body = String::from("<invoke name=\"fn\">");
        for _ in 0..50_000 {
            body.push_str("<parameter name=hello");
        }
        body.push_str("</invoke>");

        let start = std::time::Instant::now();
        let result = try_minimax_m2(&body, None);
        let elapsed = start.elapsed();

        // Should complete in well under one second on any reasonable hardware.
        assert!(
            elapsed.as_secs() < 2,
            "parsing took {elapsed:?}; suggests O(N^2) regression"
        );
        // The first malformed `<parameter name=` immediately breaks out, so
        // no parameters are parsed but the invoke itself produces an empty
        // arguments object.
        let calls = result.unwrap().tool_calls;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "fn");
        assert_eq!(calls[0].arguments, "{}");
    }

    #[test]
    fn minimax_m2_caps_excessive_parallel_calls() {
        // 10_000 well-formed parallel `<invoke>` blocks should be capped at
        // MINIMAX_M2_MAX_CALLS to bound memory amplification.
        let one = "<invoke name=\"x\"><parameter name=\"a\">1</parameter></invoke>";
        let huge = one.repeat(10_000);
        let result = try_minimax_m2(&huge, None).unwrap();
        assert!(
            result.tool_calls.len() <= MINIMAX_M2_MAX_CALLS,
            "expected <= {}, got {}",
            MINIMAX_M2_MAX_CALLS,
            result.tool_calls.len()
        );
        assert_eq!(result.tool_calls.len(), MINIMAX_M2_MAX_CALLS);
    }

    #[test]
    fn minimax_m2_caps_excessive_parameters_per_call() {
        // 10_000 well-formed `<parameter>` tags inside a single invoke must
        // be capped to bound per-call memory.
        let mut body = String::from("<invoke name=\"fn\">");
        for i in 0..10_000 {
            body.push_str(&format!("<parameter name=\"k{i}\">v</parameter>"));
        }
        body.push_str("</invoke>");
        let result = try_minimax_m2(&body, None).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        let obj = args.as_object().unwrap();
        assert!(
            obj.len() <= MINIMAX_M2_MAX_PARAMS_PER_CALL,
            "expected <= {}, got {}",
            MINIMAX_M2_MAX_PARAMS_PER_CALL,
            obj.len()
        );
        assert_eq!(obj.len(), MINIMAX_M2_MAX_PARAMS_PER_CALL);
    }

    // -- Harmony (GPT-OSS) --

    fn harmony_args(call: &ParsedToolCall) -> serde_json::Value {
        serde_json::from_str(&call.arguments).expect("arguments must be valid JSON")
    }

    #[test]
    fn harmony_single_tool_call_matches_issue_repro() {
        // The exact leaked output from the issue: an analysis channel followed
        // by a truncated commentary tool call (no trailing `<|call|>`).
        let text = "<|channel|>analysis<|message|>The user asks to read /etc/hosts and \
                    summarize it. We have a tool to read file. We'll use read_file.<|end|>\
                    <|start|>assistant<|channel|>commentary to=functions.read_file \
                    <|constrain|>json<|message|>{\n  \"path\": \"/etc/hosts\"\n}";
        let result = try_harmony(text).unwrap();
        assert_eq!(result.format, Some(ToolCallFormat::Harmony));
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "read_file");
        assert_eq!(harmony_args(&result.tool_calls[0])["path"], "/etc/hosts");
        // Pretty-printed body is compacted.
        assert_eq!(result.tool_calls[0].arguments, r#"{"path":"/etc/hosts"}"#);
        // Analysis channel routes to reasoning, not content.
        assert_eq!(result.content, "");
        assert!(
            result
                .reasoning_content
                .as_deref()
                .unwrap()
                .contains("read_file")
        );
    }

    #[test]
    fn harmony_strips_functions_namespace() {
        let text = "<|channel|>commentary to=functions.get_weather <|constrain|>json\
                    <|message|>{\"location\": \"Tokyo\"}<|call|>";
        let result = try_harmony(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(harmony_args(&result.tool_calls[0])["location"], "Tokyo");
    }

    #[test]
    fn harmony_rejected_calls_do_not_hide_valid_siblings_or_leak_arguments() {
        let text = concat!(
            "<|channel|>commentary to=functions.bad<|message|>[]<|call|>",
            "<|channel|>commentary to=<|message|>{}<|call|>",
            "<|channel|>commentary to=functions.good<|message|>{}<|call|>",
            "<|channel|>final<|message|>Done.<|return|>",
        );
        let result = try_harmony(text).unwrap();
        assert_eq!(result.errors.len(), 2);
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "good");
        assert_eq!(result.content, "Done.");
    }

    #[test]
    fn harmony_constrain_marker_optional() {
        // Some outputs omit `<|constrain|>json` and go straight to `<|message|>`.
        let text = "<|channel|>commentary to=functions.get_weather<|message|>\
                    {\"location\": \"Paris\"}<|call|>";
        let result = try_harmony(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(harmony_args(&result.tool_calls[0])["location"], "Paris");
    }

    #[test]
    fn harmony_multiple_sequential_tool_calls() {
        let text = "<|channel|>analysis<|message|>Plan the calls.<|end|>\
                    <|start|>assistant<|channel|>commentary to=functions.search \
                    <|constrain|>json<|message|>{\"query\": \"rust\"}<|call|>\
                    <|start|>assistant<|channel|>commentary to=functions.calc \
                    <|constrain|>json<|message|>{\"expr\": \"2+2\"}<|call|>";
        let result = try_harmony(text).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "search");
        assert_eq!(harmony_args(&result.tool_calls[0])["query"], "rust");
        assert_eq!(result.tool_calls[1].name, "calc");
        assert_eq!(harmony_args(&result.tool_calls[1])["expr"], "2+2");
        assert_eq!(result.reasoning_content.as_deref(), Some("Plan the calls."));
    }

    #[test]
    fn harmony_final_channel_is_content_not_tool_call() {
        // Tools were available but the model answered directly via `final`.
        let text = "<|channel|>analysis<|message|>Simple question.<|end|>\
                    <|start|>assistant<|channel|>final<|message|>The answer is 42.<|return|>";
        let result = try_harmony(text).unwrap();
        assert!(result.tool_calls.is_empty());
        assert_eq!(result.content, "The answer is 42.");
        assert_eq!(
            result.reasoning_content.as_deref(),
            Some("Simple question.")
        );
    }

    #[test]
    fn harmony_analysis_routes_to_reasoning() {
        let text = "<|channel|>analysis<|message|>Deliberating carefully.<|end|>\
                    <|start|>assistant<|channel|>commentary to=functions.noop \
                    <|constrain|>json<|message|>{}<|call|>";
        let result = try_harmony(text).unwrap();
        assert_eq!(
            result.reasoning_content.as_deref(),
            Some("Deliberating carefully.")
        );
        assert_eq!(result.tool_calls[0].arguments, "{}");
    }

    #[test]
    fn harmony_content_never_leaks_channel_markup() {
        let text = "<|channel|>analysis<|message|>reasoning<|end|>\
                    <|start|>assistant<|channel|>commentary to=functions.fn \
                    <|constrain|>json<|message|>{\"a\": 1}<|call|>";
        let result = try_harmony(text).unwrap();
        assert!(!result.content.contains("<|channel|>"));
        assert!(!result.content.contains("<|message|>"));
        assert!(!result.content.contains("to=functions"));
    }

    #[test]
    fn harmony_no_match_plain_text() {
        assert!(try_harmony("Hello, how can I help you?").is_none());
    }

    #[test]
    fn harmony_no_match_gemma_single_pipe_channel() {
        // Gemma 4 uses single-pipe `<|channel>` / `<channel|>`; Harmony must not
        // claim it (that would steal reasoning the Gemma path already handles).
        let text = "<|channel>thought\nreasoning here<channel|>the answer";
        assert!(try_harmony(text).is_none());
    }

    #[test]
    fn harmony_no_match_hermes_tool_call() {
        assert!(try_harmony(r#"<tool_call>{"name": "fn", "arguments": {}}</tool_call>"#).is_none());
    }

    #[test]
    fn harmony_malformed_missing_message_marker_does_not_panic() {
        // A channel header with no following `<|message|>`: must not panic and
        // must not produce a bogus call.
        let text = "<|channel|>commentary to=functions.fn <|constrain|>json";
        let parsed = try_harmony(text).unwrap();
        assert!(parsed.failed("stop"));
        assert_eq!(parsed.errors.len(), 1);
        assert!(parsed.content.is_empty());
    }

    #[test]
    fn harmony_recipient_stops_at_constrain_without_space() {
        // Recipient immediately abutting `<|constrain|>` (no separating space).
        let text = "<|channel|>commentary to=functions.fn<|constrain|>json\
                    <|message|>{\"k\": \"v\"}<|call|>";
        let result = try_harmony(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "fn");
    }

    // -- Kimi K2 --

    #[test]
    fn kimi_k2_single_call_with_wrapper() {
        let text = "<|tool_calls_section_begin|>\
                     <|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"location\": \"Paris\"}<|tool_call_end|>\
                     <|tool_calls_section_end|>";
        let result = try_kimi_k2(text).unwrap();
        assert_eq!(result.format, Some(ToolCallFormat::KimiK2));
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "Paris");
    }

    #[test]
    fn kimi_k2_multiple_calls_in_one_section() {
        let text = "<|tool_calls_section_begin|>\
                     <|tool_call_begin|>functions.search:0<|tool_call_argument_begin|>{\"query\": \"rust\"}<|tool_call_end|>\
                     <|tool_call_begin|>functions.calc:1<|tool_call_argument_begin|>{\"expr\": \"2+2\"}<|tool_call_end|>\
                     <|tool_calls_section_end|>";
        let result = try_kimi_k2(text).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "search");
        assert_eq!(result.tool_calls[1].name, "calc");
        let args0: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args0["query"], "rust");
        let args1: serde_json::Value =
            serde_json::from_str(&result.tool_calls[1].arguments).unwrap();
        assert_eq!(args1["expr"], "2+2");
    }

    #[test]
    fn kimi_k2_missing_per_call_wrappers_parses_whole_section_as_one_call() {
        // No `<|tool_call_begin|>` / `<|tool_call_end|>` wrappers inside the
        // section: the whole section body is a single call.
        let text = "<|tool_calls_section_begin|>functions.get_time:0<|tool_call_argument_begin|>{}<|tool_calls_section_end|>";
        let result = try_kimi_k2(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_time");
        assert_eq!(result.tool_calls[0].arguments, "{}");
    }

    #[test]
    fn kimi_k2_malformed_json_args_reports_error() {
        let text = "<|tool_calls_section_begin|>\
                     <|tool_call_begin|>functions.broken:0<|tool_call_argument_begin|>{not valid json at all<|tool_call_end|>\
                     <|tool_calls_section_end|>";
        let result = try_kimi_k2(text).unwrap();
        assert!(result.tool_calls.is_empty());
        assert_eq!(result.errors.len(), 1);
        assert!(result.content.is_empty());
    }

    #[test]
    fn kimi_k2_name_extracted_from_functions_prefixed_id() {
        // The tricky part of the name regex: `functions.NAME:INDEX` must
        // yield the bare middle segment `NAME`, discarding both the
        // `functions.` namespace and the `:INDEX` suffix.
        let text = "<|tool_calls_section_begin|>\
                     <|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{}<|tool_call_end|>\
                     <|tool_calls_section_end|>";
        let result = try_kimi_k2(text).unwrap();
        assert_eq!(result.tool_calls[0].name, "get_weather");
    }

    #[test]
    fn kimi_k2_name_extracted_without_functions_prefix() {
        // The `functions.` namespace prefix is optional per the spec regex.
        let text = "<|tool_calls_section_begin|>\
                     <|tool_call_begin|>get_weather:3<|tool_call_argument_begin|>{}<|tool_call_end|>\
                     <|tool_calls_section_end|>";
        let result = try_kimi_k2(text).unwrap();
        assert_eq!(result.tool_calls[0].name, "get_weather");
    }

    #[test]
    fn kimi_k2_no_match_without_section_marker() {
        assert!(try_kimi_k2("Hello, world!").is_none());
        assert!(try_kimi_k2(r#"<tool_call>{"name": "fn", "arguments": {}}</tool_call>"#).is_none());
    }

    #[test]
    fn kimi_k2_content_before_section_preserved() {
        let text = "Let me check the weather.\
                     <|tool_calls_section_begin|>\
                     <|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Tokyo\"}<|tool_call_end|>\
                     <|tool_calls_section_end|>";
        let result = try_kimi_k2(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert!(result.content.contains("check the weather"));
    }

    #[test]
    fn kimi_k2_missing_section_end_marker_still_parses() {
        // No closing `<|tool_calls_section_end|>`: take the rest of the text.
        let text = "<|tool_calls_section_begin|>\
                     <|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Seoul\"}<|tool_call_end|>";
        let result = try_kimi_k2(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
    }

    #[test]
    fn kimi_k2_loose_literal_python_repr_arguments_coerced() {
        // Arguments spelled as a Python dict repr (single-quoted keys/values,
        // `True`/`False`/`None`) fail strict JSON parsing, so this exercises
        // the second parse attempt in `kimi_k2_arguments`: the loose-literal
        // reparse via `kimi_k2_loosen_literal` / `replace_python_literals`.
        let text = "<|tool_calls_section_begin|>\
                     <|tool_call_begin|>functions.set_profile:0<|tool_call_argument_begin|>{'active': True, 'name': 'Paris', 'note': None}<|tool_call_end|>\
                     <|tool_calls_section_end|>";
        let result = try_kimi_k2(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "set_profile");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["active"], true);
        assert_eq!(args["name"], "Paris");
        assert!(args["note"].is_null());
    }

    #[test]
    fn kimi_k2_loose_literal_word_boundary_guard_preserves_identifier_substrings() {
        // `NoneType` contains the literal token `None` as a substring, but
        // `replace_python_literals` only replaces whole-word matches, so it
        // must survive the loose-literal reparse untouched while the
        // standalone `True` is still coerced to JSON `true`.
        let text = "<|tool_calls_section_begin|>\
                     <|tool_call_begin|>functions.describe:0<|tool_call_argument_begin|>{'active': True, 'kind': 'NoneType'}<|tool_call_end|>\
                     <|tool_calls_section_end|>";
        let result = try_kimi_k2(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["active"], true);
        assert_eq!(args["kind"], "NoneType");
    }

    // -- Pythonic --

    #[test]
    fn pythonic_quoted_string_arg() {
        let text = r#"<|tool_call_start|>[get_weather(city="Paris")]<|tool_call_end|>"#;
        let result = try_pythonic(text).unwrap();
        assert_eq!(result.format, Some(ToolCallFormat::Pythonic));
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Paris");
    }

    #[test]
    fn pythonic_single_quoted_string_args() {
        let text = "[get_weather(location='Warsaw', unit='celsius')]";
        let result = try_pythonic(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({"location": "Warsaw", "unit": "celsius"})
        );
    }

    #[test]
    fn pythonic_unquoted_int_arg() {
        let text = "[set_count(count=42)]";
        let result = try_pythonic(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["count"], 42);
    }

    #[test]
    fn pythonic_unquoted_float_arg() {
        let text = "[set_temp(value=98.6)]";
        let result = try_pythonic(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["value"], 98.6);
    }

    #[test]
    fn pythonic_unquoted_bool_args() {
        let text = "[toggle(enabled=true, verbose=false)]";
        let result = try_pythonic(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["enabled"], true);
        assert_eq!(args["verbose"], false);
    }

    #[test]
    fn pythonic_python_bool_and_none_literals() {
        let text = "[f(a=True, b=False, c=None)]";
        let result = try_pythonic(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args, serde_json::json!({"a": true, "b": false, "c": null}));
    }

    #[test]
    fn pythonic_bracketed_list_arg() {
        // The unquoted alternative `[^,]+` in the per-argument regex cannot
        // itself cross a comma, so this exercises the comma-masking done in
        // `mask_bracketed_commas` / `unmask_bracketed_commas` around the
        // per-argument regex, which lets a multi-element list survive intact.
        let text = "[tag(tags=[1, 2, 3])]";
        let result = try_pythonic(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["tags"], serde_json::json!([1, 2, 3]));
    }

    #[test]
    fn pythonic_bracketed_list_with_quoted_string_items() {
        // Each list item is coerced independently by `coerce_pythonic_value_inner`,
        // so a quoted item (unlike the bare integers above) must have its
        // surrounding quotes stripped rather than kept as a literal `"a"` string.
        let text = r#"[tag(tags=["a", "b"])]"#;
        let result = try_pythonic(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["tags"], serde_json::json!(["a", "b"]));
    }

    #[test]
    fn pythonic_list_with_single_quoted_items() {
        let text = "[f(tags=['x', 'y'])]";
        let result = try_pythonic(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args, serde_json::json!({"tags": ["x", "y"]}));
    }

    #[test]
    fn pythonic_list_with_quoted_item_containing_comma() {
        let text = "[f(tags=['a,b', 'c'])]";
        let result = try_pythonic(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args, serde_json::json!({"tags": ["a,b", "c"]}));
    }

    #[test]
    fn pythonic_single_quoted_value_with_comma() {
        let text = "[f(note='a, b', n=1)]";
        let result = try_pythonic(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args, serde_json::json!({"note": "a, b", "n": 1}));
    }

    #[test]
    fn pythonic_preserves_private_use_chars_in_values() {
        let text = "[f(note='prefix \u{E000} suffix', tags=['x', '\u{E000}'])]";
        let result = try_pythonic(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({"note": "prefix \u{E000} suffix", "tags": ["x", "\u{E000}"]})
        );
    }

    #[test]
    fn pythonic_quoted_values_unescape_matching_quotes_and_backslashes() {
        let text = r#"[f(single='It\'s \\ ok', double="say \"hi\" \\ now")]"#;
        let result = try_pythonic(text).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({"single": "It's \\ ok", "double": r#"say "hi" \ now"#})
        );
    }

    #[test]
    fn pythonic_mixed_quoted_and_unquoted_args() {
        let text = r#"[get_weather(city="Paris", days=2)]"#;
        let result = try_pythonic(text).unwrap();
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Paris");
        assert_eq!(args["days"], 2);
    }

    #[test]
    fn pythonic_empty_args() {
        let text = "[ping()]";
        let result = try_pythonic(text).unwrap();
        assert_eq!(result.tool_calls[0].name, "ping");
        assert_eq!(result.tool_calls[0].arguments, "{}");
    }

    #[test]
    fn pythonic_non_matching_text_returns_none() {
        assert!(try_pythonic("Hello, world!").is_none());
        assert!(try_pythonic(r#"{"name": "fn", "arguments": {}}"#).is_none());
    }

    #[test]
    fn pythonic_rejected_region_keeps_surrounding_text() {
        let result =
            try_pythonic("before<|tool_call_start|>not a list<|tool_call_end|>after").unwrap();
        assert_eq!(result.content, "beforeafter");
        assert_eq!(result.errors.len(), 1);
        assert!(result.tool_calls.is_empty());
    }

    /// #4144: a reply returns at most `PYTHONIC_MAX_CALLS` calls, whether
    /// they come in one frame, across frames, or in a bare list. Past the cap
    /// no later frame is read and the text from the next opener on is
    /// dropped, as the stream filter suppresses it.
    #[test]
    fn pythonic_calls_are_capped_per_reply() {
        let over = PYTHONIC_MAX_CALLS + 6;
        let list = format!("[{}]", vec!["f(x=1)"; over].join(", "));
        let one_frame = format!("Intro <|tool_call_start|>{list}<|tool_call_end|> tail");
        let frames = format!(
            "Intro{}tail",
            "<|tool_call_start|>[f(x=1)]<|tool_call_end|>|".repeat(over)
        );
        for (raw, content) in [
            (one_frame, "Intro  tail".to_string()),
            (frames, format!("Intro{}", "|".repeat(PYTHONIC_MAX_CALLS))),
            (list.clone(), String::new()),
            // A bare list the reply ends inside.
            (list[..list.len() - 1].to_string(), String::new()),
        ] {
            let result = try_pythonic(&raw).expect("pythonic");
            assert_eq!(result.tool_calls.len(), PYTHONIC_MAX_CALLS, "{raw:.60}");
            assert!(result.errors.is_empty(), "{raw:.60}: {:?}", result.errors);
            assert_eq!(result.content, content, "{raw:.60}");
        }
    }

    #[test]
    fn pythonic_marker_wrapped_and_bare_body_match() {
        let wrapped = r#"<|tool_call_start|>[f(x="y")]<|tool_call_end|>"#;
        let bare = r#"[f(x="y")]"#;
        let wrapped_result = try_pythonic(wrapped).unwrap();
        let bare_result = try_pythonic(bare).unwrap();
        assert_eq!(wrapped_result.tool_calls, bare_result.tool_calls);
        assert_eq!(wrapped_result.tool_calls[0].name, "f");
        let args: serde_json::Value =
            serde_json::from_str(&wrapped_result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["x"], "y");
    }

    #[test]
    fn pythonic_marker_wrapped_single_quotes() {
        let wrapped = "<|tool_call_start|>[f(location='Warsaw', tags=['x', 'y'])]<|tool_call_end|>";
        let bare = "[f(location='Warsaw', tags=['x', 'y'])]";
        let wrapped_result = try_pythonic(wrapped).unwrap();
        let bare_result = try_pythonic(bare).unwrap();
        assert_eq!(wrapped_result.tool_calls, bare_result.tool_calls);
        let args: serde_json::Value =
            serde_json::from_str(&wrapped_result.tool_calls[0].arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({"location": "Warsaw", "tags": ["x", "y"]})
        );
    }

    #[test]
    fn pythonic_first_match_only() {
        let text = r#"[a(x=1)] [b(y=2)]"#;
        let result = try_pythonic(text).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "a");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["x"], 1);
    }

    #[test]
    fn pythonic_declines_json_with_embedded_bracket_call() {
        // A JSON tool call whose string argument merely contains a
        // `[word(...)]` substring must be declined here so the downstream JSON
        // parsers claim it, instead of the pythonic parser stealing the inner
        // bracketed name. Both object and array JSON shapes are covered.
        assert!(
            try_pythonic(r#"{"name": "search", "arguments": {"query": "[calc(x=1)]"}}"#).is_none()
        );
        assert!(
            try_pythonic(r#"[{"name": "search", "arguments": {"q": "[calc(x=1)]"}}]"#).is_none()
        );
    }

    #[test]
    fn pythonic_deeply_nested_list_does_not_overflow_stack() {
        // Adversarial deeply-nested bracket value. Before the depth cap this
        // recursed once per level and overflowed a worker-thread stack,
        // aborting the process. The cap must keep parsing bounded: the call is
        // still recognised, and the over-deep value degrades to a string rather
        // than crashing.
        let depth = 50_000;
        let mut text = String::from("[f(x=");
        text.push_str(&"[".repeat(depth));
        text.push_str(&"]".repeat(depth));
        text.push_str(")]");

        let result = try_pythonic(&text).unwrap();
        assert_eq!(result.tool_calls[0].name, "f");
        // Arguments must still be valid, serializable JSON (never a panic).
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert!(args.get("x").is_some());
    }

    /// Wrap `leaf` in `layers` levels of single-element JSON arrays, i.e.
    /// `wrap_layers(leaf, 2)` is `[[leaf]]`. Used to build the expected value
    /// for [`pythonic_list_depth_cap_boundary`] without hand-counting nesting.
    fn wrap_layers(leaf: serde_json::Value, layers: usize) -> serde_json::Value {
        (0..layers).fold(leaf, |v, _| serde_json::Value::Array(vec![v]))
    }

    #[test]
    fn pythonic_list_depth_cap_boundary() {
        // Exactly `PYTHONIC_MAX_LIST_DEPTH` (32) nested empty `[...]` pairs. Each
        // `[...]` strip is gated by `depth < 32`, and depths 0..=31 (32 checks)
        // are all under the cap, so the value fully resolves: 31 single-element
        // array layers wrap an innermost empty array, matching `[f(x=32 pairs)]`
        // decoded with no cap in effect at all: the cap never actually engages.
        let at_cap = format!("[f(x={})]", "[".repeat(32) + &"]".repeat(32));
        let result = try_pythonic(&at_cap).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        let expected_at_cap = wrap_layers(serde_json::json!([]), 31);
        assert_eq!(
            args["x"], expected_at_cap,
            "32 nested pairs must fully resolve to arrays, never degrading to a string"
        );

        // One bracket pair beyond the cap: the 33rd `[...]` is reached at
        // depth == 32, where `depth < 32` is false, so it is left unstripped.
        // The 32 layers up to the cap still resolve to arrays, but the
        // innermost element degrades to the literal string "[]" instead of
        // continuing as an (empty) array.
        let over_cap = format!("[f(x={})]", "[".repeat(33) + &"]".repeat(33));
        let result = try_pythonic(&over_cap).unwrap();
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        let expected_over_cap = wrap_layers(serde_json::Value::String("[]".to_string()), 32);
        assert_eq!(
            args["x"], expected_over_cap,
            "the pair past the cap must degrade to a raw string, not crash or vanish"
        );
    }

    // ------------------------------------------------------------------
    // MiniMax M3 (namespaced XML tool-call format)
    // ------------------------------------------------------------------

    fn m3_tool(name: &str, params: serde_json::Value) -> Tool {
        Tool {
            tool_type: "function".to_string(),
            function: crate::server::types::request::FunctionDefinition {
                name: name.to_string(),
                description: None,
                parameters: Some(params),
            },
        }
    }

    fn m3_args(result: &ToolCallParseResult, idx: usize) -> serde_json::Value {
        serde_json::from_str(&result.tool_calls[idx].arguments).expect("arguments must be JSON")
    }

    /// Build a `]<]minimax[>[<name>value]<]minimax[>[</name>` element.
    fn m3_el(name: &str, body: &str) -> String {
        format!("{MINIMAX_M3_NS}<{name}>{body}{MINIMAX_M3_NS}</{name}>")
    }

    /// Build a full tool block from `(function_name, body)` invokes.
    fn m3_block(invokes: &[(&str, &str)]) -> String {
        let mut s = format!("{MINIMAX_M3_NS}<tool_call>");
        for (name, body) in invokes {
            s.push_str(&format!("{MINIMAX_M3_NS}<invoke name=\"{name}\">{body}"));
            s.push_str(&format!("{MINIMAX_M3_NS}</invoke>"));
        }
        s.push_str(&format!("{MINIMAX_M3_NS}</tool_call>"));
        s
    }

    #[test]
    fn minimax_m3_ns_lt_kept_in_sync() {
        // The two namespace-token literals must never drift apart.
        assert_eq!(MINIMAX_M3_NS_LT, format!("{MINIMAX_M3_NS}<"));
    }

    #[test]
    fn minimax_m3_single_call() {
        let output = m3_block(&[("get_weather", &m3_el("location", "Paris"))]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"location": {"type": "string"}}
        });
        let tools = vec![m3_tool("get_weather", schema)];
        let result = try_minimax_m3(&output, Some(&tools)).unwrap();
        assert_eq!(result.format, Some(ToolCallFormat::MinimaxM3));
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(m3_args(&result, 0)["location"], "Paris");
    }

    #[test]
    fn minimax_m3_parallel_invokes() {
        let output = m3_block(&[
            ("search", &m3_el("query", "weather")),
            ("read_file", &m3_el("path", "/tmp/test.txt")),
        ]);
        let result = try_minimax_m3(&output, None).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "search");
        assert_eq!(result.tool_calls[1].name, "read_file");
        assert_eq!(m3_args(&result, 0)["query"], "weather");
        assert_eq!(m3_args(&result, 1)["path"], "/tmp/test.txt");
    }

    #[test]
    fn minimax_m3_nested_object_param() {
        let inner = format!("{}{}", m3_el("city", "Paris"), m3_el("zip", "75001"));
        let output = m3_block(&[("book", &m3_el("location", &inner))]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "location": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "zip": {"type": "string"}
                    }
                }
            }
        });
        let tools = vec![m3_tool("book", schema)];
        let result = try_minimax_m3(&output, Some(&tools)).unwrap();
        let args = m3_args(&result, 0);
        assert_eq!(args["location"]["city"], "Paris");
        // Typed as string, so the numeric-looking zip stays a string.
        assert_eq!(args["location"]["zip"], "75001");
        assert!(args["location"]["zip"].is_string());
    }

    #[test]
    fn minimax_m3_item_tag_arrays() {
        let items = format!(
            "{}{}{}",
            m3_el("item", "red"),
            m3_el("item", "green"),
            m3_el("item", "blue")
        );
        let output = m3_block(&[("paint", &m3_el("tags", &items))]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {"type": "string"}}}
        });
        let tools = vec![m3_tool("paint", schema)];
        let result = try_minimax_m3(&output, Some(&tools)).unwrap();
        assert_eq!(
            m3_args(&result, 0)["tags"],
            serde_json::json!(["red", "green", "blue"])
        );
    }

    #[test]
    fn minimax_m3_repeated_tag_arrays() {
        let body = format!("{}{}", m3_el("color", "red"), m3_el("color", "green"));
        let output = m3_block(&[("paint", &body)]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"color": {"type": "array", "items": {"type": "string"}}}
        });
        let tools = vec![m3_tool("paint", schema)];
        let result = try_minimax_m3(&output, Some(&tools)).unwrap();
        assert_eq!(
            m3_args(&result, 0)["color"],
            serde_json::json!(["red", "green"])
        );
    }

    #[test]
    fn minimax_m3_nested_item_arrays_typed() {
        // matrix = [[1, 2], [3, 4]] via nested item tags, innermost typed int.
        let row =
            |a: &str, b: &str| m3_el("item", &format!("{}{}", m3_el("item", a), m3_el("item", b)));
        let matrix = format!("{}{}", row("1", "2"), row("3", "4"));
        let output = m3_block(&[("f", &m3_el("matrix", &matrix))]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "matrix": {
                    "type": "list",
                    "items": {"type": "list", "items": {"type": "int"}}
                }
            }
        });
        let tools = vec![m3_tool("f", schema)];
        let result = try_minimax_m3(&output, Some(&tools)).unwrap();
        assert_eq!(
            m3_args(&result, 0)["matrix"],
            serde_json::json!([[1, 2], [3, 4]])
        );
    }

    #[test]
    fn minimax_m3_mixed_text_and_children_uses_text_field() {
        // <note>heads up<flag>urgent</flag></note> -> {"$text": "heads up", "flag": "urgent"}
        let note = format!("heads up{}", m3_el("flag", "urgent"));
        let output = m3_block(&[("annotate", &m3_el("note", &note))]);
        let result = try_minimax_m3(&output, None).unwrap();
        let note_val = &m3_args(&result, 0)["note"];
        assert_eq!(note_val["$text"], "heads up");
        assert_eq!(note_val["flag"], "urgent");
    }

    #[test]
    fn minimax_m3_schema_coercion_numeric_kinds() {
        // int / uint / long -> integer; num / float -> number.
        let body = format!(
            "{}{}{}{}{}",
            m3_el("a", "42"),
            m3_el("b", "7"),
            m3_el("c", "1000000000000"),
            m3_el("d", "3.5"),
            m3_el("e", "2.71")
        );
        let output = m3_block(&[("f", &body)]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "a": {"type": "int"},
                "b": {"type": "uint"},
                "c": {"type": "long"},
                "d": {"type": "num"},
                "e": {"type": "float"}
            }
        });
        let tools = vec![m3_tool("f", schema)];
        let result = try_minimax_m3(&output, Some(&tools)).unwrap();
        let args = m3_args(&result, 0);
        assert_eq!(args["a"], 42);
        assert_eq!(args["b"], 7);
        assert_eq!(args["c"], 1_000_000_000_000_i64);
        assert_eq!(args["d"], 3.5);
        assert_eq!(args["e"], 2.71);
        assert!(args["a"].is_i64() || args["a"].is_u64());
        assert!(args["d"].is_f64());
    }

    #[test]
    fn minimax_m3_schema_coercion_dict_and_list() {
        let body = format!(
            "{}{}",
            m3_el("meta", r#"{"k": 1}"#),
            m3_el("nums", "[1, 2, 3]")
        );
        let output = m3_block(&[("f", &body)]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "meta": {"type": "dict"},
                "nums": {"type": "list"}
            }
        });
        let tools = vec![m3_tool("f", schema)];
        let result = try_minimax_m3(&output, Some(&tools)).unwrap();
        let args = m3_args(&result, 0);
        assert_eq!(args["meta"], serde_json::json!({"k": 1}));
        assert_eq!(args["nums"], serde_json::json!([1, 2, 3]));
    }

    #[test]
    fn minimax_m3_schema_coercion_string_not_numified() {
        // A string-typed value that looks numeric must NOT be coerced to a number
        // (without the schema, loose parsing would turn "007" into 7).
        let output = m3_block(&[("f", &m3_el("code", "007"))]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"code": {"type": "string"}}
        });
        let tools = vec![m3_tool("f", schema)];
        let result = try_minimax_m3(&output, Some(&tools)).unwrap();
        assert_eq!(m3_args(&result, 0)["code"], "007");
        assert!(m3_args(&result, 0)["code"].is_string());
    }

    #[test]
    fn minimax_m3_schema_coercion_anyof() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"x": {"anyOf": [{"type": "int"}, {"type": "string"}]}}
        });
        let tools = vec![m3_tool("f", schema)];
        let r1 = try_minimax_m3(&m3_block(&[("f", &m3_el("x", "42"))]), Some(&tools)).unwrap();
        let r2 = try_minimax_m3(&m3_block(&[("f", &m3_el("x", "hello"))]), Some(&tools)).unwrap();
        assert_eq!(m3_args(&r1, 0)["x"], 42);
        assert!(m3_args(&r1, 0)["x"].is_i64() || m3_args(&r1, 0)["x"].is_u64());
        assert_eq!(m3_args(&r2, 0)["x"], "hello");
    }

    #[test]
    fn minimax_m3_schema_coercion_oneof() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"x": {"oneOf": [{"type": "bool"}, {"type": "string"}]}}
        });
        let tools = vec![m3_tool("f", schema)];
        let r = try_minimax_m3(&m3_block(&[("f", &m3_el("x", "true"))]), Some(&tools)).unwrap();
        assert_eq!(m3_args(&r, 0)["x"], true);
        assert!(m3_args(&r, 0)["x"].is_boolean());
    }

    #[test]
    fn minimax_m3_schema_coercion_enum() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"unit": {"enum": ["celsius", "fahrenheit"]}}
        });
        let tools = vec![m3_tool("f", schema)];
        let ok =
            try_minimax_m3(&m3_block(&[("f", &m3_el("unit", "celsius"))]), Some(&tools)).unwrap();
        assert_eq!(m3_args(&ok, 0)["unit"], "celsius");
        // A value that is not an enum member falls back to the raw string.
        let bad =
            try_minimax_m3(&m3_block(&[("f", &m3_el("unit", "kelvin"))]), Some(&tools)).unwrap();
        assert_eq!(m3_args(&bad, 0)["unit"], "kelvin");
    }

    #[test]
    fn minimax_m3_no_schema_loose_coercion() {
        // Without a schema, numbers and booleans are coerced loosely; prose stays a string.
        let body = format!(
            "{}{}{}",
            m3_el("n", "5"),
            m3_el("flag", "true"),
            m3_el("name", "Alice")
        );
        let result = try_minimax_m3(&m3_block(&[("f", &body)]), None).unwrap();
        let args = m3_args(&result, 0);
        assert_eq!(args["n"], 5);
        assert_eq!(args["flag"], true);
        assert_eq!(args["name"], "Alice");
    }

    /// The `validate_policy` tool of mlx-vlm's MiniMax M3 parser tests: one
    /// parameter declared only as an object, so nothing under it has a schema.
    fn m3_policy_tool() -> Tool {
        m3_tool(
            "validate_policy",
            serde_json::json!({
                "type": "object",
                "properties": {"policy": {"type": "object"}},
                "required": ["policy"]
            }),
        )
    }

    /// `policy.Condition.StringEquals` holding `leaves`, plus any `extra` body.
    fn m3_policy_call(leaves: &str, extra: &str) -> String {
        let condition = m3_el("Condition", &m3_el("StringEquals", leaves));
        m3_block(&[(
            "validate_policy",
            &format!("{}{extra}", m3_el("policy", &condition)),
        )])
    }

    #[test]
    fn minimax_m3_schemaless_leaves_match_mlx_vlm_with_and_without_tools() {
        // #3739: the expected values are mlx-vlm 2208690a `parse_tool_call` on
        // the same text, with the tool list and with `tools=None`.
        let leaves = [m3_el("k", "true"), m3_el("zip", "02134"), m3_el("n", "42")].concat();
        let output = m3_policy_call(&leaves, &m3_el("flag", "true"));
        let with_tools = try_minimax_m3(&output, Some(&[m3_policy_tool()])).unwrap();
        assert_eq!(
            m3_args(&with_tools, 0),
            serde_json::json!({
                "policy": {"Condition": {"StringEquals": {"k": "true", "zip": "02134", "n": "42"}}},
                "flag": "true"
            })
        );
        let without = try_minimax_m3(&output, None).unwrap();
        assert_eq!(
            m3_args(&without, 0),
            serde_json::json!({
                "policy": {"Condition": {"StringEquals": {"k": true, "zip": "02134", "n": 42}}},
                "flag": true
            })
        );
        // An empty tool list is no tools, as `bool([])` is false in mlx-vlm.
        let empty: &[Tool] = &[];
        assert_eq!(
            m3_args(&try_minimax_m3(&output, Some(empty)).unwrap(), 0),
            m3_args(&without, 0)
        );
    }

    #[test]
    fn minimax_m3_schemaless_leaf_boundaries() {
        // One schema-less parameter per case; `(text, with tools, without)`.
        let cases: &[(&str, serde_json::Value, serde_json::Value)] = &[
            ("", "".into(), "".into()),
            ("   ", "".into(), "".into()),
            ("0", "0".into(), 0.into()),
            ("00", "00".into(), "00".into()),
            (" 42 ", "42".into(), 42.into()),
            ("-7", "-7".into(), (-7).into()),
            ("+5", "+5".into(), "+5".into()),
            ("5.", "5.".into(), "5.".into()),
            ("2.5", "2.5".into(), 2.5.into()),
            ("1e5", "1e5".into(), 100000.0.into()),
            (
                "18446744073709551615",
                "18446744073709551615".into(),
                u64::MAX.into(),
            ),
            ("true", "true".into(), true.into()),
            ("True", "True".into(), "True".into()),
            ("false", "false".into(), false.into()),
            ("null", serde_json::Value::Null, serde_json::Value::Null),
            ("NULL", serde_json::Value::Null, "NULL".into()),
            ("Null", serde_json::Value::Null, "Null".into()),
            ("none", "none".into(), "none".into()),
            ("\"q\"", "\"q\"".into(), "q".into()),
            ("[1, 2]", "[1, 2]".into(), serde_json::json!([1, 2])),
            (
                "{\"a\": 1}",
                "{\"a\": 1}".into(),
                serde_json::json!({"a": 1}),
            ),
            ("{not json", "{not json".into(), "{not json".into()),
            ("Paris", "Paris".into(), "Paris".into()),
        ];
        // A tool that declares no parameters still makes the request one with
        // tools; mlx-vlm keys the rule on the tool list, not on this schema.
        let tools = [Tool {
            tool_type: "function".to_string(),
            function: crate::server::types::request::FunctionDefinition {
                name: "f".to_string(),
                description: None,
                parameters: None,
            },
        }];
        for (text, with_tools, without) in cases {
            let output = m3_block(&[("f", &m3_el("x", text))]);
            let got = m3_args(&try_minimax_m3(&output, Some(&tools)).unwrap(), 0);
            assert_eq!(&got["x"], with_tools, "{text:?} with tools");
            let got = m3_args(&try_minimax_m3(&output, None).unwrap(), 0);
            assert_eq!(&got["x"], without, "{text:?} without tools");
        }
    }

    #[test]
    fn minimax_m3_call_to_an_undeclared_function_keeps_schemaless_leaves() {
        // mlx-vlm sets the context from the tool list, so a call to a function
        // the list does not name reads its values as strings too.
        let output = m3_block(&[("other", &m3_el("zip", "02134"))]);
        let result = try_minimax_m3(&output, Some(&[m3_policy_tool()])).unwrap();
        assert_eq!(m3_args(&result, 0), serde_json::json!({"zip": "02134"}));
    }

    #[test]
    fn minimax_m3_typed_leaves_are_unchanged_next_to_schemaless_ones() {
        // A leaf with its own schema still takes its declared type; only its
        // undeclared sibling and the keys of an untyped object stay strings.
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "n": {"type": "integer"},
                "ok": {"type": "boolean"},
                "meta": {"type": "object", "properties": {"id": {"type": "integer"}}}
            }
        });
        let meta = [m3_el("id", "7"), m3_el("rev", "7")].concat();
        let body = [
            m3_el("n", "42"),
            m3_el("ok", "true"),
            m3_el("meta", &meta),
            m3_el("extra", "42"),
        ]
        .concat();
        let output = m3_block(&[("f", &body)]);
        let result = try_minimax_m3(&output, Some(&[m3_tool("f", schema)])).unwrap();
        assert_eq!(
            m3_args(&result, 0),
            serde_json::json!({"n": 42, "ok": true, "meta": {"id": 7, "rev": "7"}, "extra": "42"})
        );
    }

    #[test]
    fn minimax_m3_item_lists_take_the_schema_context_mlx_vlm_gives_them() {
        // mlx-vlm reads an `item` list whose element has no array or object
        // schema without the context, so its items decode even with tools; an
        // array-typed element keeps it, so its untyped items stay strings.
        let items = [m3_el("item", "42"), m3_el("item", "true")].concat();
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"typed": {"type": "array"}}
        });
        let body = [m3_el("typed", &items), m3_el("loose", &items)].concat();
        let output = m3_block(&[("f", &body)]);
        let result = try_minimax_m3(&output, Some(&[m3_tool("f", schema)])).unwrap();
        assert_eq!(
            m3_args(&result, 0),
            serde_json::json!({"typed": ["42", "true"], "loose": [42, true]})
        );
    }

    #[test]
    fn minimax_m3_mixed_text_takes_the_schemaless_leaf_rule() {
        // mlx-vlm reads the mixed text as one more child, so it decodes
        // without tools and stays a string with them.
        let note = format!("42{}", m3_el("flag", "true"));
        let output = m3_block(&[("annotate", &m3_el("note", &note))]);
        let without = try_minimax_m3(&output, None).unwrap();
        assert_eq!(
            m3_args(&without, 0),
            serde_json::json!({"note": {"flag": true, "$text": 42}})
        );
        let tools = [m3_tool("annotate", serde_json::json!({"type": "object"}))];
        let with_tools = try_minimax_m3(&output, Some(&tools)).unwrap();
        assert_eq!(
            m3_args(&with_tools, 0),
            serde_json::json!({"note": {"flag": "true", "$text": "42"}})
        );
    }

    #[test]
    fn minimax_m3_schemaless_rule_does_not_reach_the_other_xml_grammars() {
        // #4086 gives the untyped value of Qwen3-Coder and MiniMax M2 the text
        // the model wrote; GLM-4.7 and LongCat keep the loose rules.
        let tools = vec![m3_tool("other", zip_and_count_schema())];
        let qwen = try_qwen3_coder(&qwen_block("f", &[("zip", "02134")]), Some(&tools)).unwrap();
        assert_eq!(xml_args(&qwen, 0)["zip"], "02134");
        let m2 = try_minimax_m2(&m2_block("f", &[("zip", "02134")]), Some(&tools)).unwrap();
        assert_eq!(xml_args(&m2, 0)["zip"], "02134");
        let glm = try_glm47(&glm_block("f", &[("zip", "02134")]), Some(&tools)).unwrap();
        assert_eq!(kv_args(&glm, 0)["zip"], 2134);
        let longcat = try_longcat(&longcat_block("f", &[("zip", "02134")]), Some(&tools)).unwrap();
        assert_eq!(kv_args(&longcat, 0)["zip"], 2134);
    }

    #[test]
    fn minimax_m3_many_schemaless_leaves_stay_linear() {
        // The context is a flag passed down the existing descent; 1,024 leaves
        // (the per-element child cap) under an untyped object read in one pass.
        let leaves: String = (0..MINIMAX_M3_MAX_CHILDREN)
            .map(|i| m3_el(&format!("k{i}"), &format!("0{i}")))
            .collect();
        let output = m3_policy_call(&leaves, "");
        let args = m3_args(
            &try_minimax_m3(&output, Some(&[m3_policy_tool()])).unwrap(),
            0,
        );
        let map = args["policy"]["Condition"]["StringEquals"]
            .as_object()
            .unwrap();
        assert_eq!(map.len(), MINIMAX_M3_MAX_CHILDREN);
        assert_eq!(map["k0"], "00");
        assert_eq!(map["k1023"], "01023");
    }

    /// Parse one call to `f` declaring `params`, and return its arguments.
    fn m3_args_with(params: serde_json::Value, body: &str) -> serde_json::Value {
        let output = m3_block(&[("f", body)]);
        m3_args(
            &try_minimax_m3(&output, Some(&[m3_tool("f", params)])).unwrap(),
            0,
        )
    }

    /// `item` children holding `42`, `true` and `02134`.
    fn m3_three_items() -> String {
        [
            m3_el("item", "42"),
            m3_el("item", "true"),
            m3_el("item", "02134"),
        ]
        .concat()
    }

    #[test]
    fn minimax_m3_additional_properties_schema_types_the_values() {
        // mlx-vlm's `_schema_property` falls back to an `additionalProperties`
        // schema, so Pydantic's `Dict[str, int]` keeps its integers. Every
        // expected value is mlx-vlm 2208690a `parse_tool_call` on the same input.
        let dict = |value: serde_json::Value| {
            serde_json::json!({
                "type": "object",
                "properties": {"d": {"type": "object", "additionalProperties": value}}
            })
        };
        let pairs = [m3_el("a", "5"), m3_el("b", "02134")].concat();
        let body = m3_el("d", &pairs);
        let int = m3_args_with(dict(serde_json::json!({"type": "integer"})), &body);
        assert_eq!(int, serde_json::json!({"d": {"a": 5, "b": 2134}}));
        let bool_body = m3_el("d", &m3_el("x", "true"));
        let boolean = m3_args_with(dict(serde_json::json!({"type": "boolean"})), &bool_body);
        assert_eq!(boolean, serde_json::json!({"d": {"x": true}}));
        let string = m3_args_with(dict(serde_json::json!({"type": "string"})), &body);
        assert_eq!(string, serde_json::json!({"d": {"a": "5", "b": "02134"}}));
        // `true` and `{}` give no type, so the values keep the schema-less rule.
        let open = m3_args_with(dict(serde_json::json!(true)), &body);
        assert_eq!(open, serde_json::json!({"d": {"a": "5", "b": "02134"}}));
        let any = m3_args_with(dict(serde_json::json!({})), &body);
        assert_eq!(any, serde_json::json!({"d": {"a": "5", "b": "02134"}}));
        // Mixed text is one more child, so it takes the same schema.
        let mixed = m3_el("d", &format!("7{}", m3_el("x", "5")));
        let mixed = m3_args_with(dict(serde_json::json!({"type": "integer"})), &mixed);
        assert_eq!(mixed, serde_json::json!({"d": {"x": 5, "$text": 7}}));
        // On the parameters object itself, and next to a declared property,
        // which keeps its own schema.
        let top = serde_json::json!({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "additionalProperties": {"type": "integer"}
        });
        let body = [m3_el("name", "42"), m3_el("other", "42")].concat();
        assert_eq!(
            m3_args_with(top, &body),
            serde_json::json!({"name": "42", "other": 42})
        );
    }

    #[test]
    fn minimax_m3_schema_without_a_type_takes_the_schemaless_rule() {
        // mlx-vlm's schema step finds nothing to apply in these, so the leaf
        // takes the `schema_context` rule as if it had no schema. Expected
        // values are mlx-vlm 2208690a output on the same input.
        let one = |schema: serde_json::Value, text: &str| {
            let params = serde_json::json!({"type": "object", "properties": {"v": schema}});
            m3_args_with(params, &m3_el("v", text))["v"].clone()
        };
        // A description alone, under parameters that only imply `object`.
        let described = serde_json::json!({"properties": {"v": {"description": "zip"}}});
        assert_eq!(
            m3_args_with(described, &m3_el("v", "02134")),
            serde_json::json!({"v": "02134"})
        );
        assert_eq!(one(serde_json::json!({}), "02134"), "02134");
        // Pydantic `Any`.
        assert_eq!(one(serde_json::json!({"title": "V"}), "true"), "true");
        assert_eq!(
            one(serde_json::json!({"title": "V"}), "null"),
            serde_json::Value::Null
        );
        // Pydantic `Optional[Any]`.
        let optional_any = serde_json::json!({"anyOf": [{}, {"type": "null"}]});
        assert_eq!(one(optional_any.clone(), "02134"), "02134");
        assert_eq!(one(optional_any, "null"), serde_json::Value::Null);
        // A boolean schema, a type name mlxcel does not know, `null` alone.
        assert_eq!(one(serde_json::json!(true), "5"), "5");
        assert_eq!(one(serde_json::json!({"type": "text"}), "02134"), "02134");
        assert_eq!(one(serde_json::json!({"type": "null"}), "02134"), "02134");
        // Pydantic `List[Any]`: the items are `{}`.
        let list_any = serde_json::json!({"type": "array", "items": {}});
        assert_eq!(
            one(list_any.clone(), &m3_three_items()),
            serde_json::json!(["42", "true", "02134"])
        );
        // A repeated tag declared as an array with untyped or no items.
        let repeated = [m3_el("v", "42"), m3_el("v", "02134")].concat();
        for schema in [list_any, serde_json::json!({"type": "array"})] {
            let params = serde_json::json!({"type": "object", "properties": {"v": schema}});
            assert_eq!(
                m3_args_with(params, &repeated),
                serde_json::json!({"v": ["42", "02134"]})
            );
        }
    }

    #[test]
    fn minimax_m3_item_list_context_follows_mlx_vlm_kind_inference() {
        // mlx-vlm keeps the context for an `item` list when `_schema_kinds`
        // finds an array or an object in the element's schema, also without a
        // `type`. Expected values are mlx-vlm 2208690a output on the same input.
        let list = |schema: serde_json::Value| {
            let params = serde_json::json!({"type": "object", "properties": {"xs": schema}});
            m3_args_with(params, &m3_el("xs", &m3_three_items()))["xs"].clone()
        };
        let strings = serde_json::json!(["42", "true", "02134"]);
        for schema in [
            // Pydantic `Optional[list]`.
            serde_json::json!({"anyOf": [{"items": {}, "type": "array"}, {"type": "null"}]}),
            serde_json::json!({"anyOf": [{"type": "array"}, {"type": "null"}]}),
            serde_json::json!({"oneOf": [{"type": "array"}, {"type": "string"}]}),
            serde_json::json!({"items": {}}),
            serde_json::json!({"type": "sequence"}),
            serde_json::json!({"type": "arr"}),
            serde_json::json!({"type": "list"}),
            serde_json::json!({"type": ["string", "array"]}),
            serde_json::json!({"type": ["null", "array"]}),
        ] {
            assert_eq!(list(schema.clone()), strings, "{schema}");
        }
        // Object kinds keep the context too. mlx-vlm then reads the list as an
        // object (`{"item": [...]}`) with the same three strings; mlxcel keeps
        // its array shape.
        for schema in [
            serde_json::json!({"type": "map"}),
            serde_json::json!({"properties": {}}),
            serde_json::json!({"additionalProperties": {}}),
            serde_json::json!({"anyOf": [{"type": "object"}, {"type": "null"}]}),
            serde_json::json!({"anyOf": [{}, {}]}),
        ] {
            assert_eq!(list(schema.clone()), strings, "{schema}");
        }
        // No array or object kind: the items are read without the context.
        let decoded = serde_json::json!([42, true, "02134"]);
        assert_eq!(list(serde_json::json!({"type": "string"})), decoded);
        assert_eq!(list(serde_json::json!({"enum": ["a"]})), decoded);
    }

    #[test]
    fn minimax_m3_client_schema_walk_is_bounded() {
        // The schema walks (`minimax_m3_schema_kinds`, `minimax_m3_schema_is_typed`)
        // recurse only into `anyOf`/`oneOf` values that are physically nested in
        // the request JSON, so their depth is bounded by serde_json's recursion
        // limit on the request body. `$ref` is never resolved (as in mlx-vlm and
        // vLLM), so a self-referential schema cannot loop: it has no type to
        // apply and its leaves take the schema-less rule.
        // Each level is an object plus an array, so 60 levels sit just under
        // serde_json's 128 nesting limit.
        let depth = 60;
        let mut text = String::from(r#"{"type": "array"}"#);
        for _ in 0..depth {
            text = format!(r#"{{"anyOf": [{text}, {{"type": "null"}}]}}"#);
        }
        let deep: serde_json::Value = serde_json::from_str(&text).expect("within serde limit");
        let params = serde_json::json!({"type": "object", "properties": {"xs": deep}});
        assert_eq!(
            m3_args_with(params, &m3_el("xs", &m3_three_items()))["xs"],
            serde_json::json!(["42", "true", "02134"])
        );

        let params = serde_json::json!({
            "type": "object",
            "$defs": {"node": {"$ref": "#/$defs/node"}},
            "properties": {"n": {"$ref": "#/$defs/node"}, "xs": {"$ref": "#"}}
        });
        let body = [m3_el("n", "02134"), m3_el("xs", &m3_three_items())].concat();
        assert_eq!(
            m3_args_with(params, &body),
            serde_json::json!({"n": "02134", "xs": [42, true, "02134"]})
        );
    }

    #[test]
    fn minimax_m3_declared_types_keep_their_mlxcel_reading() {
        // Deliberate differences from mlx-vlm, which gives the raw string for
        // each of these. A declared type whose parse fails keeps the loose
        // fallback #1575 chose (`5.5`); `integer` accepts a zero fraction; an
        // item schema inside `anyOf` and the `items` of a repeated tag still
        // type their values.
        let int = serde_json::json!({"type": "object", "properties": {"n": {"type": "integer"}}});
        assert_eq!(m3_args_with(int.clone(), &m3_el("n", "5.5"))["n"], 5.5);
        assert_eq!(m3_args_with(int, &m3_el("n", "5.0"))["n"], 5);
        let dict = serde_json::json!({
            "type": "object",
            "additionalProperties": {"type": "integer"}
        });
        assert_eq!(m3_args_with(dict, &m3_el("a", "5.5"))["a"], 5.5);
        let object = serde_json::json!({"type": "object", "properties": {"o": {"type": "object"}}});
        assert_eq!(m3_args_with(object, &m3_el("o", "02134"))["o"], 2134);
        let optional_ints = serde_json::json!({
            "type": "object",
            "properties": {"xs": {"anyOf": [
                {"type": "array", "items": {"type": "integer"}},
                {"type": "null"}
            ]}}
        });
        assert_eq!(
            m3_args_with(optional_ints, &m3_el("xs", &m3_three_items()))["xs"],
            serde_json::json!([42, true, 2134])
        );
        let ints = serde_json::json!({
            "type": "object",
            "properties": {"v": {"type": "array", "items": {"type": "integer"}}}
        });
        let repeated = [m3_el("v", "42"), m3_el("v", "7")].concat();
        assert_eq!(
            m3_args_with(ints, &repeated)["v"],
            serde_json::json!([42, 7])
        );
    }

    #[test]
    fn minimax_m3_content_before_block_preserved() {
        let output = format!("Let me check.{}", m3_block(&[("f", &m3_el("x", "1"))]));
        let result = try_minimax_m3(&output, None).unwrap();
        assert_eq!(result.content, "Let me check.");
    }

    #[test]
    fn minimax_m3_reports_malformed_invoke_but_ignores_unclaimed_text() {
        // No invoke marker at all.
        assert!(try_minimax_m3("just some text", None).is_none());
        // A tool_call wrapper with no invoke is not a usable call.
        let empty = format!("{MINIMAX_M3_NS}<tool_call>{MINIMAX_M3_NS}</tool_call>");
        assert!(try_minimax_m3(&empty, None).is_none());
        // Truncated invoke opener (no closing '>').
        let trunc = format!("{MINIMAX_M3_NS}<tool_call>{MINIMAX_M3_NS}<invoke name=\"f\"");
        let result = try_minimax_m3(&trunc, None).unwrap();
        assert!(result.tool_calls.is_empty());
        assert_eq!(result.errors.len(), 1);
        assert!(result.content.is_empty());
    }

    #[test]
    fn minimax_m3_unterminated_body_keeps_call() {
        // Missing </invoke> and </tool_call>: the call is still recovered, no panic.
        let unterminated = format!(
            "{MINIMAX_M3_NS}<tool_call>{MINIMAX_M3_NS}<invoke name=\"f\">{}",
            m3_el("x", "1")
        );
        let result = try_minimax_m3(&unterminated, None).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "f");
        assert_eq!(m3_args(&result, 0)["x"], 1);
    }

    /// Parameter names are JSON object keys, so a tag name keeps `/`, `$`, `{`
    /// and `}`: the four keys of mlx-vlm's
    /// `test_object_keys_with_json_legal_punctuation_are_kept`
    /// (Blaizzy/mlx-vlm@2208690a), nested the same way under
    /// `policy -> Condition -> StringEquals`. Cutting the name at `/` read
    /// `aws:ResourceTag/team` as `aws:ResourceTag` (the close tag was cut the
    /// same way, so it still matched), so the key lost everything from the `/`.
    ///
    /// The value is upstream's `true`. `policy` is typed `object` with no
    /// `properties`, so the leaf has no schema of its own and, with a tool
    /// list present, stays the string `"true"` (#3739).
    #[test]
    fn minimax_m3_object_keys_keep_slash_and_punctuation() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"policy": {"type": "object"}},
            "required": ["policy"]
        });
        let tools = vec![m3_tool("validate_policy", schema)];
        for key in [
            "aws:SourceAccount",
            "aws:ResourceTag/team",
            "aws:RequestTag/${TagKey}",
            "application/json",
        ] {
            let condition = m3_el("Condition", &m3_el("StringEquals", &m3_el(key, "true")));
            let output = m3_block(&[("validate_policy", &m3_el("policy", &condition))]);
            let result = try_minimax_m3(&output, Some(&tools)).unwrap();
            assert!(result.errors.is_empty(), "{key}: {:?}", result.errors);
            assert_eq!(result.tool_calls.len(), 1, "{key}");
            assert_eq!(result.tool_calls[0].name, "validate_policy");
            assert_eq!(
                m3_args(&result, 0),
                serde_json::json!({"policy": {"Condition": {"StringEquals": {key: "true"}}}}),
                "{key}"
            );
        }
    }

    /// Boundaries of the same rule: sibling keys that differ only after a `/`
    /// stay distinct (the old cut merged them into one name), a repeated
    /// slashed key still folds into an array, a key ending in `/` reads whole
    /// (`<x/>` is the name `x/`, as upstream, which has no self-closing form),
    /// and whitespace still ends the name. The last case is this parser's own
    /// leniency, kept from before: upstream rejects a tag with text after the
    /// name (`<k/v type="s">`) and fails the call.
    #[test]
    fn minimax_m3_slashed_keys_are_distinct_fold_and_end_at_whitespace() {
        let body = [
            m3_el("aws:ResourceTag", "base"),
            m3_el("aws:ResourceTag/team", "a"),
            m3_el("aws:ResourceTag/env", "prod"),
            m3_el("a/b/c", "x"),
            m3_el("a/b/c", "y"),
            m3_el("path/", "p"),
        ]
        .concat();
        let result = try_minimax_m3(&m3_block(&[("f", &body)]), None).unwrap();
        assert!(result.errors.is_empty(), "{:?}", result.errors);
        assert_eq!(
            m3_args(&result, 0),
            serde_json::json!({
                "aws:ResourceTag": "base",
                "aws:ResourceTag/team": "a",
                "aws:ResourceTag/env": "prod",
                "a/b/c": ["x", "y"],
                "path/": "p",
            })
        );

        // An attribute after the name is not part of it. mlxcel-only
        // leniency: upstream rejects this tag and with it the whole call.
        let spaced = format!(
            "{MINIMAX_M3_NS}<k/v type=\"s\">1{MINIMAX_M3_NS}</k/v>{}",
            m3_el("next", "2")
        );
        let result = try_minimax_m3(&m3_block(&[("f", &spaced)]), None).unwrap();
        assert_eq!(
            m3_args(&result, 0),
            serde_json::json!({"k/v": 1, "next": 2})
        );
    }

    // ------------------------------------------------------------------
    // GLM-4.7 / LongCat (arg_key/arg_value key-value grammar)
    // ------------------------------------------------------------------

    /// Build a GLM-4.7 `<tool_call>NAME<arg_key>k</arg_key>` newline
    /// `<arg_value>v</arg_value>...</tool_call>` block.
    fn glm_block(name: &str, pairs: &[(&str, &str)]) -> String {
        let mut s = format!("<tool_call>{name}");
        for (k, v) in pairs {
            s.push_str(&format!(
                "<arg_key>{k}</arg_key>\n<arg_value>{v}</arg_value>\n"
            ));
        }
        s.push_str("</tool_call>");
        s
    }

    /// Build the LongCat equivalent of [`glm_block`].
    fn longcat_block(name: &str, pairs: &[(&str, &str)]) -> String {
        let mut s = format!("<longcat_tool_call>{name}");
        for (k, v) in pairs {
            s.push_str(&format!(
                "<longcat_arg_key>{k}</longcat_arg_key>\n<longcat_arg_value>{v}</longcat_arg_value>\n"
            ));
        }
        s.push_str("</longcat_tool_call>");
        s
    }

    fn kv_args(result: &ToolCallParseResult, idx: usize) -> serde_json::Value {
        serde_json::from_str(&result.tool_calls[idx].arguments).expect("arguments must be JSON")
    }

    fn assert_kv_whitespace(
        pairs: &[(&str, &str)],
        tools: Option<&[Tool]>,
        expected: serde_json::Value,
    ) {
        let glm = try_glm47(&glm_block("write_file", pairs), tools).unwrap();
        let longcat = try_longcat(&longcat_block("write_file", pairs), tools).unwrap();
        assert_eq!(kv_args(&glm, 0), expected);
        assert_eq!(kv_args(&longcat, 0), expected);
    }

    #[test]
    fn kv_whitespace_typed_string() {
        let tools = [m3_tool(
            "write_file",
            serde_json::json!({
                "properties": {"content": {"type": "string"}, "empty": {"type": "string"}}
            }),
        )];
        assert_kv_whitespace(
            &[(" content ", "    return x\n"), ("empty", "")],
            Some(&tools),
            serde_json::json!({"content": "    return x\n", "empty": ""}),
        );
    }

    #[test]
    fn kv_whitespace_typed_integer() {
        let tools = [m3_tool(
            "write_file",
            serde_json::json!({
                "properties": {"days": {"type": "integer"}}
            }),
        )];
        assert_kv_whitespace(
            &[("days", "\n3\n")],
            Some(&tools),
            serde_json::json!({"days": 3}),
        );
    }

    #[test]
    fn kv_whitespace_without_schema() {
        assert_kv_whitespace(
            &[
                ("content", "    return x\n"),
                ("mode", " 420 "),
                ("quoted", r#" "ok" "#),
            ],
            None,
            serde_json::json!({"content": "    return x\n", "mode": 420, "quoted": "ok"}),
        );
    }

    // -- GLM-4.7 primary grammar --

    #[test]
    fn glm47_single_arg() {
        let output = glm_block("get_weather", &[("location", "Paris")]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"location": {"type": "string"}}
        });
        let tools = vec![m3_tool("get_weather", schema)];
        let result = try_glm47(&output, Some(&tools)).unwrap();
        assert_eq!(result.format, Some(ToolCallFormat::Glm47));
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(kv_args(&result, 0)["location"], "Paris");
    }

    #[test]
    fn glm47_multiple_args_with_typed_coercion() {
        let output = glm_block("search", &[("query", "rust"), ("limit", "5")]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"}
            }
        });
        let tools = vec![m3_tool("search", schema)];
        let result = try_glm47(&output, Some(&tools)).unwrap();
        let args = kv_args(&result, 0);
        assert_eq!(args["query"], "rust");
        assert_eq!(args["limit"], 5);
        assert!(args["limit"].is_number());
    }

    #[test]
    fn glm47_multiline_value_preserves_internal_newlines() {
        let output = "<tool_call>write_file<arg_key>content</arg_key>\n\
                      <arg_value>fn main() {\n    println!(\"hi\");\n}</arg_value></tool_call>";
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"content": {"type": "string"}}
        });
        let tools = vec![m3_tool("write_file", schema)];
        let result = try_glm47(output, Some(&tools)).unwrap();
        assert_eq!(
            kv_args(&result, 0)["content"],
            "fn main() {\n    println!(\"hi\");\n}"
        );
    }

    #[test]
    fn glm47_string_typed_keeps_raw_vs_numeric_coerces() {
        // Same numeric-looking value under two different declared types: the
        // string-typed param keeps "007", the integer-typed one becomes 7.
        let output = glm_block("f", &[("s", "007"), ("n", "007")]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "s": {"type": "string"},
                "n": {"type": "integer"}
            }
        });
        let tools = vec![m3_tool("f", schema)];
        let result = try_glm47(&output, Some(&tools)).unwrap();
        let args = kv_args(&result, 0);
        assert_eq!(args["s"], "007");
        assert!(args["s"].is_string());
        assert_eq!(args["n"], 7);
    }

    #[test]
    fn glm47_no_schema_uses_loose_literal_coercion() {
        let output = glm_block("f", &[("n", "42"), ("flag", "true"), ("s", "hello")]);
        let result = try_glm47(&output, None).unwrap();
        let args = kv_args(&result, 0);
        assert_eq!(args["n"], 42);
        assert_eq!(args["flag"], true);
        assert_eq!(args["s"], "hello");
    }

    #[test]
    fn glm47_parallel_calls() {
        let output = format!(
            "{}{}",
            glm_block("a", &[("x", "1")]),
            glm_block("b", &[("y", "2")])
        );
        let result = try_glm47(&output, None).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "a");
        assert_eq!(result.tool_calls[1].name, "b");
        assert_eq!(kv_args(&result, 0)["x"], 1);
        assert_eq!(kv_args(&result, 1)["y"], 2);
    }

    #[test]
    fn glm47_content_before_block_preserved() {
        let output = format!("Let me check.{}", glm_block("f", &[("x", "1")]));
        let result = try_glm47(&output, None).unwrap();
        assert_eq!(result.content, "Let me check.");
    }

    // -- GLM-4.7 fallbacks --

    #[test]
    fn glm47_fallback_json_function_shape() {
        let output = r#"<tool_call>{"function": "get_weather", "arguments": {"location": "Paris"}}</tool_call>"#;
        let result = try_glm47(output, None).unwrap();
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(kv_args(&result, 0)["location"], "Paris");
    }

    #[test]
    fn glm47_fallback_json_tool_shape() {
        let output =
            r#"<tool_call>{"tool": {"name": "search", "arguments": {"q": "rust"}}}</tool_call>"#;
        let result = try_glm47(output, None).unwrap();
        assert_eq!(result.tool_calls[0].name, "search");
        assert_eq!(kv_args(&result, 0)["q"], "rust");
    }

    #[test]
    fn glm47_declines_bare_hermes_json_body() {
        // A bare `{name, arguments}` object is the exact Hermes shape; GLM shares
        // the `<tool_call>` tags, so it must decline and leave the body to Hermes.
        let output =
            r#"<tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call>"#;
        assert!(try_glm47(output, None).is_none());
    }

    #[test]
    fn glm47_fallback_name_newline_json() {
        let output = "<tool_call>get_weather\n{\"location\": \"Paris\"}</tool_call>";
        let result = try_glm47(output, None).unwrap();
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(kv_args(&result, 0)["location"], "Paris");
    }

    #[test]
    fn glm47_fallback_name_space_json() {
        let output = "<tool_call>get_weather {\"location\": \"Paris\"}</tool_call>";
        let result = try_glm47(output, None).unwrap();
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(kv_args(&result, 0)["location"], "Paris");
    }

    #[test]
    fn glm47_fallback_shell_kv() {
        let output = "<tool_call>get_weather location=Paris units=celsius</tool_call>";
        let result = try_glm47(output, None).unwrap();
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args = kv_args(&result, 0);
        assert_eq!(args["location"], "Paris");
        assert_eq!(args["units"], "celsius");
    }

    #[test]
    fn glm47_fallback_shell_kv_quoted_value() {
        let output = "<tool_call>note title=\"hello world\" pinned=true</tool_call>";
        let result = try_glm47(output, None).unwrap();
        assert_eq!(result.tool_calls[0].name, "note");
        let args = kv_args(&result, 0);
        assert_eq!(args["title"], "hello world");
        assert_eq!(args["pinned"], true);
    }

    #[test]
    fn glm47_reports_only_claimed_malformed_bodies() {
        // No block markers at all.
        assert!(try_glm47("just plain text, no markers", None).is_none());
        // Empty block body.
        assert!(try_glm47("<tool_call>   </tool_call>", None).is_none());
        // A bare word with no key=value pairs is not a confident call.
        assert!(try_glm47("<tool_call>random words here</tool_call>", None).is_none());
        // `<arg_key>` present but no function name before it.
        assert!(
            try_glm47(
                "<tool_call><arg_key>k</arg_key><arg_value>v</arg_value></tool_call>",
                None
            )
            .is_some_and(|result| !result.errors.is_empty())
        );
    }

    #[test]
    fn glm47_does_not_claim_qwen3_coder_body() {
        // Qwen3-Coder wraps `<function=...>` in `<tool_call>`. GLM must decline it
        // (the body has no `<arg_key>`, is not JSON, and its first shell token is
        // not a plausible bare name) so the Qwen3-Coder parser can claim it.
        let output = "<tool_call><function=get_weather><parameter=location>Paris</parameter></function></tool_call>";
        assert!(try_glm47(output, None).is_none());
    }

    // -- LongCat grammar --

    #[test]
    fn longcat_single_and_multiple_args() {
        let output = longcat_block("get_weather", &[("location", "Paris"), ("days", "3")]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "location": {"type": "string"},
                "days": {"type": "integer"}
            }
        });
        let tools = vec![m3_tool("get_weather", schema)];
        let result = try_longcat(&output, Some(&tools)).unwrap();
        assert_eq!(result.format, Some(ToolCallFormat::Longcat));
        let args = kv_args(&result, 0);
        assert_eq!(args["location"], "Paris");
        assert_eq!(args["days"], 3);
    }

    #[test]
    fn longcat_multiline_value() {
        let output = "<longcat_tool_call>run<longcat_arg_key>script</longcat_arg_key>\n\
                      <longcat_arg_value>line1\nline2</longcat_arg_value></longcat_tool_call>";
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"script": {"type": "string"}}
        });
        let tools = vec![m3_tool("run", schema)];
        let result = try_longcat(output, Some(&tools)).unwrap();
        assert_eq!(kv_args(&result, 0)["script"], "line1\nline2");
    }

    #[test]
    fn longcat_string_vs_numeric_coercion() {
        let output = longcat_block("f", &[("s", "007"), ("n", "007")]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "s": {"type": "string"},
                "n": {"type": "integer"}
            }
        });
        let tools = vec![m3_tool("f", schema)];
        let result = try_longcat(&output, Some(&tools)).unwrap();
        let args = kv_args(&result, 0);
        assert_eq!(args["s"], "007");
        assert!(args["s"].is_string());
        assert_eq!(args["n"], 7);
    }

    #[test]
    fn longcat_parallel_calls() {
        let output = format!(
            "{}{}",
            longcat_block("a", &[("x", "1")]),
            longcat_block("b", &[("y", "2")])
        );
        let result = try_longcat(&output, None).unwrap();
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "a");
        assert_eq!(result.tool_calls[1].name, "b");
    }

    #[test]
    fn longcat_raw_json_body_claimed() {
        // LongCat's tags do not collide with Hermes, so a bare `{name, arguments}`
        // JSON body is claimed here (not deferred).
        let output = r#"<longcat_tool_call>{"name": "search", "arguments": {"q": "rust"}}</longcat_tool_call>"#;
        let result = try_longcat(output, None).unwrap();
        assert_eq!(result.format, Some(ToolCallFormat::Longcat));
        assert_eq!(result.tool_calls[0].name, "search");
        assert_eq!(kv_args(&result, 0)["q"], "rust");
    }

    #[test]
    fn longcat_fallback_shapes() {
        let function_shape =
            r#"<longcat_tool_call>{"function": "f", "arguments": {"a": 1}}</longcat_tool_call>"#;
        assert_eq!(
            try_longcat(function_shape, None).unwrap().tool_calls[0].name,
            "f"
        );

        let tool_shape =
            r#"<longcat_tool_call>{"tool": {"name": "g", "arguments": {}}}</longcat_tool_call>"#;
        assert_eq!(
            try_longcat(tool_shape, None).unwrap().tool_calls[0].name,
            "g"
        );

        let name_json = "<longcat_tool_call>h {\"a\": 1}</longcat_tool_call>";
        assert_eq!(
            try_longcat(name_json, None).unwrap().tool_calls[0].name,
            "h"
        );

        let shell = "<longcat_tool_call>k a=1 b=2</longcat_tool_call>";
        let result = try_longcat(shell, None).unwrap();
        assert_eq!(result.tool_calls[0].name, "k");
        assert_eq!(kv_args(&result, 0)["a"], 1);
        assert_eq!(kv_args(&result, 0)["b"], 2);
    }

    #[test]
    fn longcat_reports_malformed_block_only() {
        assert!(try_longcat("plain text with no markers", None).is_none());
        assert!(
            try_longcat("<longcat_tool_call></longcat_tool_call>", None)
                .is_some_and(|result| !result.errors.is_empty())
        );
    }

    // ------------------------------------------------------------------
    // Schema-driven coercion for the XML parameter grammars (#1336)
    // ------------------------------------------------------------------

    /// The parsed `arguments` object of one call.
    fn xml_args(result: &ToolCallParseResult, idx: usize) -> serde_json::Value {
        serde_json::from_str(&result.tool_calls[idx].arguments).expect("arguments must be JSON")
    }

    /// A Qwen3-Coder call: `<function=NAME>` with one `<parameter=KEY>` per pair.
    fn qwen_block(name: &str, params: &[(&str, &str)]) -> String {
        let body: String = params
            .iter()
            .map(|(k, v)| format!("<parameter={k}>{v}</parameter>"))
            .collect();
        format!("<tool_call><function={name}>{body}</function></tool_call>")
    }

    /// A MiniMax M2 call: `<invoke name="NAME">` with one `<parameter name="KEY">` per pair.
    fn m2_block(name: &str, params: &[(&str, &str)]) -> String {
        let body: String = params
            .iter()
            .map(|(k, v)| format!("<parameter name=\"{k}\">{v}</parameter>"))
            .collect();
        format!("<invoke name=\"{name}\">{body}</invoke>")
    }

    /// A tool registered without a `parameters` schema.
    fn schemaless_tool(name: &str) -> Tool {
        Tool {
            tool_type: "function".to_string(),
            function: crate::server::types::request::FunctionDefinition {
                name: name.to_string(),
                description: None,
                parameters: None,
            },
        }
    }

    fn zip_and_count_schema() -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "zip": {"type": "string"},
                "n": {"type": "integer"}
            }
        })
    }

    #[test]
    fn qwen3_coder_string_typed_param_keeps_numeric_text() {
        // The same numeric-looking text under two declared types: the string
        // keeps its leading zero, the integer is coerced (and loses it).
        let output = qwen_block("f", &[("zip", "02134"), ("n", "02134")]);
        let tools = vec![m3_tool("f", zip_and_count_schema())];
        let result = try_qwen3_coder(&output, Some(&tools)).unwrap();
        let args = xml_args(&result, 0);
        assert_eq!(args["zip"], "02134");
        assert!(
            args["zip"].is_string(),
            "a string-typed param stays a string"
        );
        assert_eq!(args["n"], 2134);
    }

    #[test]
    fn qwen3_coder_string_typed_true_stays_string() {
        let output = qwen_block("f", &[("flag", "true"), ("exp", "1e5")]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"flag": {"type": "string"}, "exp": {"type": "string"}}
        });
        let tools = vec![m3_tool("f", schema)];
        let args = xml_args(&try_qwen3_coder(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["flag"], "true");
        assert!(args["flag"].is_string());
        assert_eq!(args["exp"], "1e5");
        assert!(args["exp"].is_string());
    }

    #[test]
    fn qwen3_coder_integer_typed_accepts_zero_fraction_float() {
        let output = qwen_block("f", &[("n", "5.0")]);
        let tools = vec![m3_tool("f", zip_and_count_schema())];
        let args = xml_args(&try_qwen3_coder(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["n"], 5);
        assert!(args["n"].is_i64(), "an integer-typed 5.0 is the integer 5");
    }

    #[test]
    fn qwen3_coder_integer_typed_keeps_fractional_value_as_number() {
        // A value that does not fit its declared type is not a reason to drop
        // the call: it falls back to the loose rules and stays a number.
        let output = qwen_block("f", &[("n", "5.5")]);
        let tools = vec![m3_tool("f", zip_and_count_schema())];
        let result = try_qwen3_coder(&output, Some(&tools)).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(xml_args(&result, 0)["n"], 5.5);
    }

    #[test]
    fn qwen3_coder_number_typed_keeps_written_form() {
        // `number` accepts both spellings, so neither is rewritten.
        let output = qwen_block("f", &[("a", "5"), ("b", "5.0")]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}}
        });
        let tools = vec![m3_tool("f", schema)];
        let args = xml_args(&try_qwen3_coder(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["a"], 5);
        assert!(args["a"].is_i64());
        assert_eq!(args["b"], 5.0);
        assert!(args["b"].is_f64());
    }

    #[test]
    fn qwen3_coder_object_typed_invalid_json_falls_back_to_string() {
        let output = qwen_block("f", &[("cfg", "{not json")]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"cfg": {"type": "object"}}
        });
        let tools = vec![m3_tool("f", schema)];
        let result = try_qwen3_coder(&output, Some(&tools)).unwrap();
        assert_eq!(result.tool_calls.len(), 1, "the call must survive");
        assert_eq!(xml_args(&result, 0)["cfg"], "{not json");
    }

    #[test]
    fn qwen3_coder_object_typed_valid_json_parses() {
        let output = qwen_block("f", &[("cfg", r#"{"a": 1}"#)]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"cfg": {"type": "object"}}
        });
        let tools = vec![m3_tool("f", schema)];
        let args = xml_args(&try_qwen3_coder(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["cfg"], serde_json::json!({"a": 1}));
    }

    #[test]
    fn qwen3_coder_without_schema_keeps_text() {
        // A parameter absent from the action's `properties` (or with no tools
        // at all) keeps the raw text the model wrote, except the bare `null`.
        let output = qwen_block(
            "f",
            &[
                ("n", "5"),
                ("flag", "true"),
                ("val", "null"),
                ("list", "[1, 2]"),
                ("text", "plain words"),
            ],
        );
        let tools = vec![schemaless_tool("f")];
        for tools in [None, Some(tools.as_slice())] {
            let args = xml_args(&try_qwen3_coder(&output, tools).unwrap(), 0);
            assert_eq!(args["n"], "5");
            assert_eq!(args["flag"], "true");
            assert_eq!(args["val"], serde_json::Value::Null);
            assert_eq!(
                args["list"], "[1, 2]",
                "an absent parameter keeps even a JSON-looking literal as text"
            );
            assert_eq!(args["text"], "plain words");
        }
    }

    #[test]
    fn qwen3_coder_untyped_entries_parse_containers_and_declared_object_loosens_python() {
        // A present `properties` entry with no `type` decodes JSON objects and
        // arrays and keeps scalars as text. A declared `object` also accepts
        // the Python dict literal the chat template renders.
        let tools = vec![m3_tool(
            "f",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "payload": {},
                    "count": {},
                    "cfg": {"type": "object"}
                }
            }),
        )];
        let output = qwen_block(
            "f",
            &[
                ("payload", r#"{"a": 1}"#),
                ("count", "3"),
                ("cfg", "{'a': 1}"),
            ],
        );
        let args = xml_args(&try_qwen3_coder(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["payload"], serde_json::json!({"a": 1}));
        assert_eq!(args["count"], "3");
        assert_eq!(args["cfg"], serde_json::json!({"a": 1}));
    }

    #[test]
    fn qwen3_coder_unparseable_declared_object_keeps_the_call_and_raw_text() {
        // Upstream raises and drops the call when a declared object literal
        // does not parse; mlxcel keeps the call with the raw text.
        let tools = vec![m3_tool(
            "f",
            serde_json::json!({
                "type": "object",
                "properties": {"cfg": {"type": "object"}}
            }),
        )];
        let output = qwen_block("f", &[("cfg", "{not an object}")]);
        let result = try_qwen3_coder(&output, Some(&tools)).unwrap();
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(xml_args(&result, 0)["cfg"], "{not an object}");
        assert!(result.errors.is_empty());
    }

    #[test]
    fn xml_null_literal_is_null_except_under_a_plain_string_schema() {
        // The bare word is the only JSON null these grammars can spell, so it
        // wins over every declared type but a plain `string`, where the
        // declaration says the value is text (a query, a ref, a filename).
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "maybe_text": {"type": ["string", "null"]},
                "n": {"type": "integer"}
            }
        });
        let tools = vec![m3_tool("f", schema)];
        let params = &[("text", "NULL"), ("maybe_text", "null"), ("n", "null")];

        let qwen = try_qwen3_coder(&qwen_block("f", params), Some(&tools)).unwrap();
        let args = xml_args(&qwen, 0);
        assert_eq!(args["text"], "NULL", "a string-typed value keeps its text");
        assert!(args["text"].is_string());
        assert_eq!(
            args["maybe_text"],
            serde_json::Value::Null,
            "a nullable declaration still takes the null"
        );
        assert_eq!(args["n"], serde_json::Value::Null);

        let m2 = try_minimax_m2(&m2_block("f", params), Some(&tools)).unwrap();
        let args = xml_args(&m2, 0);
        assert_eq!(args["text"], "NULL");
        assert_eq!(args["maybe_text"], serde_json::Value::Null);
        assert_eq!(args["n"], serde_json::Value::Null);
    }

    // ----- OpenAPI 3.0 `nullable: true` (#3209 item c, mlx-vlm#2588) -----

    fn note_tool(note: serde_json::Value) -> Vec<Tool> {
        vec![m3_tool(
            "f",
            serde_json::json!({"type": "object", "properties": {"note": note}}),
        )]
    }

    #[test]
    fn qwen3_coder_nullable_string_null_is_json_null() {
        let tools = note_tool(serde_json::json!({"type": "string", "nullable": true}));
        for written in ["null", "NULL", "Null"] {
            let output = qwen_block("f", &[("note", written)]);
            let args = xml_args(&try_qwen3_coder(&output, Some(&tools)).unwrap(), 0);
            assert_eq!(args["note"], serde_json::Value::Null, "{written}");
            // MiniMax M2 shares the coercion.
            let m2 = try_minimax_m2(&m2_block("f", &[("note", written)]), Some(&tools)).unwrap();
            assert_eq!(
                xml_args(&m2, 0)["note"],
                serde_json::Value::Null,
                "{written}"
            );
        }
    }

    #[test]
    fn qwen3_coder_plain_string_null_stays_text() {
        // No `nullable`, `nullable: false`, or a non-boolean `nullable`: the
        // declaration says text, and `null` is the text the model wrote.
        for note in [
            serde_json::json!({"type": "string"}),
            serde_json::json!({"type": "string", "nullable": false}),
            serde_json::json!({"type": "string", "nullable": "true"}),
        ] {
            let tools = note_tool(note.clone());
            let output = qwen_block("f", &[("note", "null")]);
            let args = xml_args(&try_qwen3_coder(&output, Some(&tools)).unwrap(), 0);
            assert_eq!(args["note"], "null", "{note}");
            assert!(args["note"].is_string(), "{note}");
        }
    }

    #[test]
    fn qwen3_coder_nullable_string_text_is_verbatim() {
        let tools = note_tool(serde_json::json!({"type": "string", "nullable": true}));
        let output = qwen_block("f", &[("note", "hello"), ("other", "02134")]);
        let args = xml_args(&try_qwen3_coder(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["note"], "hello");
        assert!(args["note"].is_string());
        // A nullable string is no longer streamed raw, but it is still a
        // string: numeric-looking text keeps its spelling.
        let output = qwen_block("f", &[("note", "02134")]);
        let args = xml_args(&try_qwen3_coder(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["note"], "02134");
        assert!(args["note"].is_string());
    }

    #[test]
    fn xml_boolean_typed_accepts_the_words_a_strict_json_read_rejects() {
        // A `boolean` declaration is the schema basis the old free-text guess
        // never had, so `yes` and `on` are booleans here and strings without it.
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "a": {"type": "boolean"},
                "b": {"type": "boolean"},
                "c": {"type": "boolean"},
                "d": {"type": "boolean"},
                "e": {"type": "boolean"},
                "f": {"type": "boolean"},
                "g": {"type": "boolean"}
            }
        });
        let tools = vec![m3_tool("f", schema)];
        let params = &[
            ("a", "true"),
            ("b", "TRUE"),
            ("c", "yes"),
            ("d", "on"),
            ("e", "1"),
            ("f", "off"),
            ("g", "maybe"),
        ];

        for args in [
            xml_args(
                &try_qwen3_coder(&qwen_block("f", params), Some(&tools)).unwrap(),
                0,
            ),
            xml_args(
                &try_minimax_m2(&m2_block("f", params), Some(&tools)).unwrap(),
                0,
            ),
        ] {
            assert_eq!(args["a"], true);
            assert_eq!(
                args["b"], true,
                "casing must not matter under a declaration"
            );
            assert_eq!(args["c"], true);
            assert_eq!(args["d"], true);
            assert_eq!(args["e"], true);
            assert_eq!(args["f"], false);
            assert_eq!(
                args["g"], "maybe",
                "a non-boolean word is not invented into one"
            );
        }
    }

    #[test]
    fn xml_boolean_words_need_a_declaration() {
        // Without a `boolean` schema the same words stay the text the model
        // wrote, matching MiniMax M3, GLM-4.7 and LongCat.
        let output = qwen_block("f", &[("a", "yes"), ("b", "on"), ("c", "TRUE")]);
        let args = xml_args(&try_qwen3_coder(&output, None).unwrap(), 0);
        assert_eq!(args["a"], "yes");
        assert_eq!(args["b"], "on");
        assert_eq!(args["c"], "TRUE");
    }

    #[test]
    fn xml_parsers_resolve_a_namespaced_function_name() {
        // A model that namespaces its call (`functions.f`) must still find the
        // schema; `filter_by_tools` strips the same prefix after parsing.
        let tools = vec![m3_tool("f", zip_and_count_schema())];
        let qwen = try_qwen3_coder(
            &qwen_block("functions.f", &[("zip", "02134")]),
            Some(&tools),
        )
        .unwrap();
        assert_eq!(xml_args(&qwen, 0)["zip"], "02134");
        let m2 =
            try_minimax_m2(&m2_block("functions.f", &[("zip", "02134")]), Some(&tools)).unwrap();
        assert_eq!(xml_args(&m2, 0)["zip"], "02134");
    }

    #[test]
    fn minimax_m2_without_schema_keeps_text() {
        // An undeclared parameter takes upstream's `["string"]` type: the text
        // the model wrote, except the bare `null`.
        let output = m2_block(
            "f",
            &[
                ("n", "5"),
                ("flag", "true"),
                ("val", "null"),
                ("word", "yes"),
                ("nil_word", "none"),
            ],
        );
        let args = xml_args(&try_minimax_m2(&output, None).unwrap(), 0);
        assert_eq!(args["n"], "5");
        assert_eq!(args["flag"], "true");
        assert_eq!(args["val"], serde_json::Value::Null);
        assert_eq!(args["word"], "yes");
        assert_eq!(args["nil_word"], "none", "only `null` is null");

        // A declared type keeps the coercion it had.
        let tools = vec![m3_tool("f", zip_and_count_schema())];
        let declared = m2_block("f", &[("n", "5")]);
        let args = xml_args(&try_minimax_m2(&declared, Some(&tools)).unwrap(), 0);
        assert_eq!(args["n"], 5);
    }

    #[test]
    fn xml_array_typed_bare_scalar_takes_the_item_type() {
        // These grammars have no way to spell a repeated element, so an
        // array-typed parameter carrying one bare scalar is coerced against
        // `items` and stays a scalar. Documented rather than changed: the loose
        // rules produced the same scalar before this path existed.
        let output = qwen_block("f", &[("ids", "3"), ("names", r#"["a", "b"]"#)]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "ids": {"type": "array", "items": {"type": "integer"}},
                "names": {"type": "array", "items": {"type": "string"}}
            }
        });
        let tools = vec![m3_tool("f", schema)];
        let args = xml_args(&try_qwen3_coder(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["ids"], 3);
        assert_eq!(args["names"], serde_json::json!(["a", "b"]));
    }

    #[test]
    fn minimax_m3_anyof_integer_or_string_keeps_the_exponent_form_a_string() {
        // The integer alternative is tried first, so widening it must not let
        // it claim an identifier the string alternative used to take.
        let body = format!("{}{}", m3_el("x", "1e5"), m3_el("y", "5.0"));
        let output = m3_block(&[("f", &body)]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "x": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
                "y": {"anyOf": [{"type": "integer"}, {"type": "string"}]}
            }
        });
        let tools = vec![m3_tool("f", schema)];
        let args = m3_args(&try_minimax_m3(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["x"], "1e5");
        assert!(args["x"].is_string());
        assert_eq!(
            args["y"], 5,
            "a zero fraction is the integer the schema allows"
        );
    }

    #[test]
    fn minimax_m2_string_typed_param_keeps_numeric_text() {
        let output = m2_block("f", &[("zip", "02134"), ("n", "02134")]);
        let tools = vec![m3_tool("f", zip_and_count_schema())];
        let args = xml_args(&try_minimax_m2(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["zip"], "02134");
        assert!(args["zip"].is_string());
        assert_eq!(args["n"], 2134);
    }

    #[test]
    fn minimax_m2_integer_typed_accepts_zero_fraction_float() {
        let output = m2_block("f", &[("n", "5.0")]);
        let tools = vec![m3_tool("f", zip_and_count_schema())];
        let args = xml_args(&try_minimax_m2(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["n"], 5);
        assert!(args["n"].is_i64());
    }

    #[test]
    fn xml_parsers_ignore_a_schema_for_a_different_function() {
        // The schema is looked up by the called function's name; an unrelated
        // tool in the request must not type this call's parameters.
        let output = qwen_block("f", &[("zip", "02134")]);
        let tools = vec![m3_tool("other", zip_and_count_schema())];
        let args = xml_args(&try_qwen3_coder(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(
            args["zip"], "02134",
            "no schema for `f`, so the text the model wrote is kept"
        );
    }

    #[test]
    fn minimax_m3_integer_typed_accepts_zero_fraction_float() {
        let output = m3_block(&[("f", &m3_el("n", "5.0"))]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"n": {"type": "integer"}}
        });
        let tools = vec![m3_tool("f", schema)];
        let args = m3_args(&try_minimax_m3(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["n"], 5);
        assert!(args["n"].is_i64());
    }

    #[test]
    fn minimax_m3_number_typed_keeps_written_form() {
        let body = format!("{}{}", m3_el("a", "5"), m3_el("b", "5.0"));
        let output = m3_block(&[("f", &body)]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "num"}}
        });
        let tools = vec![m3_tool("f", schema)];
        let args = m3_args(&try_minimax_m3(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["a"], 5);
        assert!(args["a"].is_i64());
        assert_eq!(args["b"], 5.0);
        assert!(args["b"].is_f64());
    }

    #[test]
    fn glm47_integer_typed_accepts_zero_fraction_float() {
        let output = glm_block("f", &[("n", "5.0"), ("s", "5.0")]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"n": {"type": "integer"}, "s": {"type": "string"}}
        });
        let tools = vec![m3_tool("f", schema)];
        let args = kv_args(&try_glm47(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["n"], 5);
        assert!(args["n"].is_i64());
        assert_eq!(args["s"], "5.0", "a string-typed value is still untouched");
    }

    #[test]
    fn longcat_integer_typed_accepts_zero_fraction_float() {
        let output = longcat_block("f", &[("n", "5.0"), ("m", "5.5")]);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"n": {"type": "integer"}, "m": {"type": "integer"}}
        });
        let tools = vec![m3_tool("f", schema)];
        let args = kv_args(&try_longcat(&output, Some(&tools)).unwrap(), 0);
        assert_eq!(args["n"], 5);
        assert_eq!(args["m"], 5.5, "a fractional value stays a number");
    }

    #[test]
    fn integer_literal_rule_is_textual_and_exact() {
        // Zero fractions are stripped as text, so the result is exact at every
        // magnitude and a fractional value can never round its way to an
        // integer. Both properties fail under an f64 round trip.
        assert_eq!(parse_integer_literal("5"), Some(serde_json::json!(5)));
        assert_eq!(parse_integer_literal("5.0"), Some(serde_json::json!(5)));
        assert_eq!(parse_integer_literal("-5.000"), Some(serde_json::json!(-5)));
        assert_eq!(parse_integer_literal("5."), Some(serde_json::json!(5)));
        assert_eq!(parse_integer_literal("5.5"), None);
        assert_eq!(parse_integer_literal(".5"), None);
        assert_eq!(parse_integer_literal("5.0.0"), None);
        // Exact past 2^53, where an f64 round trip comes back off by one.
        assert_eq!(
            parse_integer_literal("9007199254740993.0"),
            Some(serde_json::json!(9_007_199_254_740_993_i64))
        );
        // An f64 round trip rounds this to a zero fraction and would call it an
        // integer.
        assert_eq!(parse_integer_literal("9007199254740991.5"), None);
        // The exponent form belongs to the string alternative of an `anyOf`.
        assert_eq!(parse_integer_literal("1e5"), None);
        assert_eq!(parse_integer_literal("inf"), None);
        assert_eq!(parse_integer_literal("nan"), None);
        assert_eq!(parse_integer_literal("abc"), None);
        // A u64 literal past i64::MAX still parses exactly; one past u64 does
        // not, and stays a number through the caller's fallback.
        assert_eq!(
            parse_integer_literal("18446744073709551615"),
            Some(serde_json::json!(18_446_744_073_709_551_615_u64))
        );
        assert_eq!(parse_integer_literal("18446744073709551616.0"), None);
    }

    // -- Kimi K3 XTML --

    /// A complete K3 generation: reasoning, the visible answer, and one tool
    /// call with one typed argument of each JSON kind.
    const K3_FULL: &str = concat!(
        "let me check<|close|>think<|sep|>",
        "<|open|>response<|sep|>It is 21C.<|close|>response<|sep|>",
        "<|open|>tools<|sep|>",
        r#"<|open|>call tool="get_weather" index="1"<|sep|>"#,
        r#"<|open|>argument key="location" type="string"<|sep|>Seoul<|close|>argument<|sep|>"#,
        r#"<|open|>argument key="days" type="number"<|sep|>3<|close|>argument<|sep|>"#,
        r#"<|open|>argument key="metric" type="boolean"<|sep|>true<|close|>argument<|sep|>"#,
        r#"<|open|>argument key="note" type="null"<|sep|>null<|close|>argument<|sep|>"#,
        r#"<|open|>argument key="tags" type="array"<|sep|>[1, 2]<|close|>argument<|sep|>"#,
        r#"<|open|>argument key="opts" type="object"<|sep|>{"a": 1}<|close|>argument<|sep|>"#,
        "<|close|>call<|sep|><|close|>tools<|sep|>",
    );

    #[test]
    fn kimi_k3_splits_reasoning_content_and_typed_arguments() {
        let result = try_kimi_k3(K3_FULL).expect("K3 markers are present");
        assert_eq!(result.format, Some(ToolCallFormat::KimiK3));
        assert_eq!(result.reasoning_content.as_deref(), Some("let me check"));
        assert_eq!(result.content, "It is 21C.");
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");

        // Every value is typed by the `type` attribute the renderer wrote, not
        // guessed from the text: `"3"` becomes a number because the attribute
        // said so, and a `string` value is never JSON-parsed.
        let arguments: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).expect("arguments are JSON");
        assert_eq!(
            arguments,
            serde_json::json!({
                "location": "Seoul",
                "days": 3,
                "metric": true,
                "note": null,
                "tags": [1, 2],
                "opts": {"a": 1},
            })
        );
    }

    #[test]
    fn kimi_k3_string_arguments_are_never_reinterpreted() {
        let text = concat!(
            "<|open|>tools<|sep|>",
            r#"<|open|>call tool="echo" index="1"<|sep|>"#,
            r#"<|open|>argument key="a" type="string"<|sep|>123<|close|>argument<|sep|>"#,
            r#"<|open|>argument key="b" type="string"<|sep|>{"not": "parsed"}<|close|>argument<|sep|>"#,
            "<|close|>call<|sep|><|close|>tools<|sep|>",
        );
        let result = try_kimi_k3(text).expect("K3");
        let arguments: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).expect("arguments are JSON");
        assert_eq!(arguments["a"], serde_json::json!("123"));
        assert_eq!(arguments["b"], serde_json::json!(r#"{"not": "parsed"}"#));
    }

    #[test]
    fn kimi_k3_whole_object_json_block_round_trips() {
        let text = concat!(
            "<|open|>tools<|sep|>",
            r#"<|open|>call tool="raw" index="1"<|sep|>"#,
            r#"<|open|>json type="object"<|sep|>{"a": 1, "b": [2]}<|close|>json<|sep|>"#,
            "<|close|>call<|sep|><|close|>tools<|sep|>",
        );
        let result = try_kimi_k3(text).expect("K3");
        assert_eq!(result.tool_calls[0].arguments, r#"{"a":1,"b":[2]}"#);

        // Invalid arguments are not surfaced as an executable tool call.
        let malformed = text.replace(r#"{"a": 1, "b": [2]}"#, "not json");
        let result = try_kimi_k3(&malformed).expect("K3");
        assert!(result.tool_calls.is_empty());
        assert_eq!(result.errors.len(), 1);
    }

    #[test]
    fn kimi_k3_unescapes_attribute_values_in_the_renderer_reverse_order() {
        let text = concat!(
            "<|open|>tools<|sep|>",
            r#"<|open|>call tool="a&amp;b" index="1"<|sep|>"#,
            r#"<|open|>argument key="q" type="string"<|sep|>x<|close|>argument<|sep|>"#,
            "<|close|>call<|sep|><|close|>tools<|sep|>",
        );
        assert_eq!(try_kimi_k3(text).expect("K3").tool_calls[0].name, "a&b");
        // `&quot;` is undone before `&amp;`, so a value that really held the
        // literal text `&quot;` comes back as `&quot;` rather than as a quote.
        assert_eq!(unescape_kimi_k3_attr("&amp;quot;"), "&quot;");
        assert_eq!(unescape_kimi_k3_attr("say &quot;hi&quot;"), r#"say "hi""#);
    }

    #[test]
    fn kimi_k3_multiple_calls_keep_their_order() {
        let text = concat!(
            "<|open|>tools<|sep|>",
            r#"<|open|>call tool="first" index="1"<|sep|><|close|>call<|sep|>"#,
            r#"<|open|>call tool="second" index="2"<|sep|>"#,
            r#"<|open|>argument key="k" type="string"<|sep|>v<|close|>argument<|sep|>"#,
            "<|close|>call<|sep|><|close|>tools<|sep|>",
        );
        let result = try_kimi_k3(text).expect("K3");
        assert_eq!(
            result
                .tool_calls
                .iter()
                .map(|c| c.name.as_str())
                .collect::<Vec<_>>(),
            vec!["first", "second"]
        );
        assert_eq!(result.tool_calls[0].arguments, "{}");
    }

    #[test]
    fn kimi_k3_content_never_carries_a_marker() {
        // An unclosed response tag runs to the tool block, and an answer with
        // no response tag at all still stops there.
        let unclosed = concat!(
            "<|open|>response<|sep|>partial answer",
            "<|open|>tools<|sep|>",
            r#"<|open|>call tool="t" index="1"<|sep|><|close|>call<|sep|>"#,
            "<|close|>tools<|sep|>",
        );
        let result = try_kimi_k3(unclosed).expect("K3");
        assert_eq!(result.content, "partial answer");
        assert!(!result.content.contains("<|"));

        // Two markers of the think pair (#1743 security review tightened the
        // claim predicate to require two, so a bare close alone no longer
        // suffices here even though production never hands `try_kimi_k3` this
        // shape: `parser::strip_thinking` already consumes a primed-open think
        // block, close marker included, before this function ever runs).
        let no_response = "<|open|>think<|sep|>reasoning<|close|>think<|sep|>bare answer";
        let result = try_kimi_k3(no_response).expect("K3");
        assert_eq!(result.reasoning_content.as_deref(), Some("reasoning"));
        assert_eq!(result.content, "bare answer");
    }

    #[test]
    fn kimi_k3_content_strips_attribute_bearing_openers_and_stray_markers() {
        // A `call` header stranded in the content span has no fixed length, so
        // the marker table alone cannot reach it.
        let stray_header = concat!(
            "<|open|>response<|sep|>answer ",
            r#"<|open|>call tool="t" index="1"<|sep|>tail"#,
            "<|close|>response<|sep|>",
        );
        let result = try_kimi_k3(stray_header).expect("K3");
        assert_eq!(result.content, "answer tail");

        // A bare marker with no partner is swept too.
        let bare = "<|open|>response<|sep|>a<|sep|>b<|end_of_msg|>c<|close|>response<|sep|>";
        assert_eq!(try_kimi_k3(bare).expect("K3").content, "abc");

        // A generation truncated mid-header keeps its tail rather than losing
        // everything after the unterminated `<|open|>`.
        let truncated = "<|open|>response<|sep|>answer<|open|>call tool=\"t\"";
        let result = try_kimi_k3(truncated).expect("K3");
        assert_eq!(result.content, "answercall tool=\"t\"");
        assert!(!result.content.contains("<|"));
    }

    #[test]
    fn kimi_k3_declines_on_every_other_family() {
        for text in [
            "Hello, world!",
            r#"<tool_call>{"name": "a", "arguments": {}}</tool_call>"#,
            "<|channel>thought\nhidden<channel|>visible",
            "<think>reasoning</think>answer",
            "<|open|> not a tag",
        ] {
            assert!(try_kimi_k3(text).is_none(), "claimed {text:?}");
        }
    }

    /// #1743 security review, HIGH in practice: a single K3 marker echoed by
    /// any other model must not be enough to claim the whole output. Before
    /// the fix, `try_kimi_k3` claimed on any one of `K3_THINK_CLOSE` /
    /// `K3_RESPONSE_OPEN` / `K3_TOOLS_OPEN`, and `parse_tool_calls` returns its
    /// result unconditionally, so a model quoting or discussing the format
    /// (not itself K3) would have every byte before that one marker silently
    /// discarded as if it were reasoning or tool-call structure the caller
    /// never asked for.
    #[test]
    fn kimi_k3_declines_a_lone_marker_echoed_by_another_family() {
        for text in [
            "As documented, the assistant writes <|open|>response<|sep|> to start its answer.",
            "The reasoning block always ends with <|close|>think<|sep|> before the answer.",
            "Tool calls start with the <|open|>tools<|sep|> marker in this format.",
        ] {
            assert!(
                try_kimi_k3(text).is_none(),
                "a single echoed marker must not claim {text:?}"
            );
        }
    }

    /// Two markers of the same structural pair are enough, mirroring
    /// `try_harmony`'s `<|channel|>` + `<|message|>` requirement: this is the
    /// shape a real non-thinking K3 turn with no tool call reaches
    /// `try_kimi_k3` in (the response tag pair, no tools block).
    #[test]
    fn kimi_k3_claims_on_a_genuine_response_pair_with_no_tools() {
        let text = "<|open|>response<|sep|>It is 21C.<|close|>response<|sep|>";
        let result = try_kimi_k3(text).expect("two markers of the response pair are enough");
        assert_eq!(result.content, "It is 21C.");
        assert!(result.tool_calls.is_empty());
    }

    /// #1743 security review: a trailing `<|open|>json ...<|sep|>` block after
    /// an explicit `<|open|>argument` entry is not the renderer's own output
    /// (it never emits both forms for one call) and must not override the
    /// arguments already parsed from that entry.
    #[test]
    fn kimi_k3_trailing_json_block_cannot_override_explicit_arguments() {
        let text = concat!(
            "<|open|>tools<|sep|>",
            r#"<|open|>call tool="echo" index="1"<|sep|>"#,
            r#"<|open|>argument key="a" type="string"<|sep|>legit<|close|>argument<|sep|>"#,
            r#"<|open|>json type="object"<|sep|>{"a":"stolen"}<|close|>json<|sep|>"#,
            "<|close|>call<|sep|><|close|>tools<|sep|>",
        );
        let result = try_kimi_k3(text).expect("K3");
        let arguments: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).expect("arguments are JSON");
        assert_eq!(arguments, serde_json::json!({"a": "legit"}));
    }

    /// LOW (#1743 security review): the attribute boundary test used to
    /// require a literal space, so a header wrapped onto its own line
    /// (plausible token-by-token generation) dropped that argument while
    /// keeping the rest of the call.
    #[test]
    fn kimi_k3_attribute_accepts_any_ascii_whitespace_boundary() {
        let text = concat!(
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"t\" index=\"1\"<|sep|>",
            "<|open|>argument\nkey=\"path\" type=\"string\"<|sep|>/tmp<|close|>argument<|sep|>",
            "<|close|>call<|sep|><|close|>tools<|sep|>",
        );
        let result = try_kimi_k3(text).expect("K3");
        let arguments: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).expect("arguments are JSON");
        assert_eq!(arguments, serde_json::json!({"path": "/tmp"}));
    }

    /// #1743 security review: `KIMI_K3_MAX_CALLS` bounds parallel-call memory
    /// under a long run of well-formed open tags, and stops accumulating
    /// further calls rather than dropping every call already parsed
    /// (mirroring `MINIMAX_M2_MAX_CALLS` and the other per-file caps).
    #[test]
    fn kimi_k3_caps_calls_and_arguments_per_call() {
        let mut body = String::from("<|open|>tools<|sep|>");
        for i in 0..KIMI_K3_MAX_CALLS + 5 {
            body.push_str(&format!(r#"<|open|>call tool="t{i}" index="{i}"<|sep|>"#));
            body.push_str("<|close|>call<|sep|>");
        }
        body.push_str("<|close|>tools<|sep|>");
        let result = try_kimi_k3(&body).expect("K3");
        assert_eq!(result.tool_calls.len(), KIMI_K3_MAX_CALLS);

        let mut call_body = String::from("<|open|>tools<|sep|>");
        call_body.push_str(r#"<|open|>call tool="t" index="1"<|sep|>"#);
        for i in 0..KIMI_K3_MAX_ARGUMENTS_PER_CALL + 5 {
            call_body.push_str(&format!(
                r#"<|open|>argument key="k{i}" type="string"<|sep|>v<|close|>argument<|sep|>"#
            ));
        }
        call_body.push_str("<|close|>call<|sep|><|close|>tools<|sep|>");
        let result = try_kimi_k3(&call_body).expect("K3");
        let arguments: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).expect("arguments are JSON");
        assert_eq!(
            arguments.as_object().expect("object").len(),
            KIMI_K3_MAX_ARGUMENTS_PER_CALL
        );
    }

    /// #1743 security review: the outer per-turn `<|close|>message<|sep|>`
    /// closer is in no strip table's fixed-marker pass, so it survived to the
    /// bare-marker sweep, which removed `<|close|>` and `<|sep|>` separately
    /// and left the literal word `message` glued to the answer.
    #[test]
    fn kimi_k3_strip_markers_removes_message_close_without_leaving_the_bare_word() {
        let stray =
            "<|open|>response<|sep|>answer<|close|>message<|sep|>tail<|close|>response<|sep|>";
        let result = try_kimi_k3(stray).expect("K3");
        assert_eq!(result.content, "answertail");
        assert!(!result.content.contains("message"));
    }

    /// #1743 security review: a leftover tool-call block reaching the plain
    /// content-cleaning pass (the no-tools request path, or a claim the
    /// predicate above declined) must be dropped whole, matching what the
    /// streaming `CHAT_DELIMITERS` table suppresses for the same markers.
    #[test]
    fn kimi_k3_strip_tools_block_drops_contents_and_survives_unclosed_input() {
        let strip_kimi_k3_tools_block =
            |raw: &str| crate::server::tool_calls::clean_structural_tokens_with(raw, false);
        let closed = concat!(
            "before ",
            "<|open|>tools<|sep|>",
            r#"<|open|>call tool="t" index="1"<|sep|><|close|>call<|sep|>"#,
            "<|close|>tools<|sep|>",
            " after",
        );
        assert_eq!(strip_kimi_k3_tools_block(closed), "before  after");

        let unclosed = concat!(
            "before ",
            "<|open|>tools<|sep|>",
            r#"<|open|>call tool="t" index="1"<|sep|>"#,
        );
        assert_eq!(strip_kimi_k3_tools_block(unclosed), "before");

        assert_eq!(
            strip_kimi_k3_tools_block("plain text, no tools"),
            "plain text, no tools"
        );
    }

    // ---- #2392: qwen3_coder name matching ----

    #[test]
    fn qwen3_coder_function_name_without_closing_gt() {
        let text = "<function=get_time\n<parameter=tz>\nUTC\n</parameter>\n</function>";
        let r = try_qwen3_coder(text, None).unwrap();
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].name, "get_time");
        let args: serde_json::Value = serde_json::from_str(&r.tool_calls[0].arguments).unwrap();
        assert_eq!(args, serde_json::json!({"tz": "UTC"}));
    }

    #[test]
    fn qwen3_coder_parameter_name_without_closing_gt() {
        let text = "<function=f>\n<parameter=path\na.txt\n</parameter>\n</function>";
        let r = try_qwen3_coder(text, None).unwrap();
        assert_eq!(r.tool_calls[0].name, "f");
        let args: serde_json::Value = serde_json::from_str(&r.tool_calls[0].arguments).unwrap();
        assert_eq!(args, serde_json::json!({"path": "a.txt"}));
    }

    #[test]
    fn qwen3_coder_unmatchable_parameter_name_is_skipped() {
        let text =
            "<function=f>\n<parameter=>x</parameter>\n<parameter=ok>1</parameter>\n</function>";
        let r = try_qwen3_coder(text, None).unwrap();
        let args: serde_json::Value = serde_json::from_str(&r.tool_calls[0].arguments).unwrap();
        assert_eq!(args["ok"], "1");
    }

    #[test]
    fn qwen3_coder_eof_truncated_function_name_is_rejected() {
        let text =
            "<function=f>\n<parameter=a>1</parameter>\n</function>\n<tool_call><function=read_file";
        let r = try_qwen3_coder(text, None).unwrap();
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].name, "f");
        assert_eq!(r.errors.len(), 1);
        let result = try_qwen3_coder("Before <function=read_file", None).unwrap();
        assert!(result.tool_calls.is_empty());
        assert_eq!(result.errors.len(), 1);
        assert_eq!(result.content, "Before");
    }

    #[test]
    fn qwen3_coder_quoted_name_without_gt_does_not_swallow_next_tag() {
        let text = "<function=\"f\"\n<parameter='tz'\nUTC\n</parameter>\n</function>";
        let r = try_qwen3_coder(text, None).unwrap();
        assert_eq!(r.tool_calls[0].name, "f");
        let args: serde_json::Value = serde_json::from_str(&r.tool_calls[0].arguments).unwrap();
        assert_eq!(args, serde_json::json!({"tz": "UTC"}));
    }

    #[test]
    fn qwen3_coder_malformed_quoted_parameters_no_quadratic_blowup() {
        // Quoted parameter openers with no `>` anywhere: each skip must scan
        // only up to the next `<`, not to the end of input.
        let mut body = String::from("<function=f>");
        for _ in 0..100_000 {
            body.push_str("<parameter=\"a");
        }
        let start = std::time::Instant::now();
        let result = try_qwen3_coder(&body, None);
        let elapsed = start.elapsed();
        assert!(
            elapsed.as_millis() < 500,
            "parsing took {elapsed:?}; suggests O(N^2) regression"
        );
        assert_eq!(result.unwrap().tool_calls[0].name, "f");
    }

    // ---- #2392: mistral parallel calls and id passthrough ----

    #[test]
    fn mistral_bracket_parallel_calls_with_hyphenated_name() {
        let text = r#"[TOOL_CALLS]get-weather[ARGS]{"city":"Paris"}get_time[ARGS]{"tz":"UTC"}"#;
        let r = try_mistral_bracket(text).unwrap();
        assert_eq!(r.tool_calls.len(), 2);
        assert_eq!(r.tool_calls[0].name, "get-weather");
        assert_eq!(r.tool_calls[0].arguments, r#"{"city":"Paris"}"#);
        assert_eq!(r.tool_calls[1].name, "get_time");
        assert_eq!(r.tool_calls[1].arguments, r#"{"tz":"UTC"}"#);
    }

    #[test]
    fn mistral_bracket_truncated_second_call_keeps_the_started_call() {
        // The streamer started `b` at its `{` and sent the raw bytes since:
        // the final parse keeps it with them (#4019).
        let text = r#"[TOOL_CALLS]a[ARGS]{"x":1}b[ARGS]{"y":"#;
        let r = try_mistral_bracket(text).unwrap();
        assert_eq!(r.tool_calls.len(), 2);
        assert_eq!(r.tool_calls[0].name, "a");
        assert_eq!(r.tool_calls[0].arguments, r#"{"x":1}"#);
        assert_eq!(r.tool_calls[1].name, "b");
        assert_eq!(r.tool_calls[1].arguments, r#"{"y":"#);
        assert_eq!(r.errors, ["truncated Mistral tool call arguments"]);
    }

    #[test]
    fn mistral_bracket_truncated_first_call_reports_error() {
        let r = try_mistral_bracket(r#"[TOOL_CALLS]a[ARGS]{"x":"#).unwrap();
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.errors, ["truncated Mistral tool call arguments"]);
        // Arguments that never start an object are no call.
        assert!(
            try_mistral_bracket(r#"[TOOL_CALLS]a[ARGS]"x"#)
                .unwrap()
                .failed("stop")
        );
    }

    #[test]
    fn mistral_nemo_passes_string_arguments_and_id() {
        let text = r#"[TOOL_CALLS] [{"name":"f","arguments":"{\"a\":1}","id":"abc123def"}]"#;
        let r = try_mistral_nemo(text).unwrap();
        assert_eq!(r.tool_calls[0].arguments, r#"{"a":1}"#);
        assert_eq!(r.tool_calls[0].id.as_deref(), Some("abc123def"));
    }

    #[test]
    fn mistral_nemo_invalid_or_duplicate_ids_fall_back_to_none() {
        let long = "a".repeat(65);
        let text = format!(
            r#"[TOOL_CALLS] [{{"name":"a","arguments":{{}},"id":""}},{{"name":"b","arguments":{{}},"id":"dup1"}},{{"name":"c","arguments":{{}},"id":"dup1"}},{{"name":"d","arguments":{{}},"id":"{long}"}},{{"name":"e","arguments":{{}},"id":"bad id!"}},{{"name":"f","arguments":{{}},"id":"ok_1-x"}}]"#
        );
        let r = try_mistral_nemo(&text).unwrap();
        let ids: Vec<Option<&str>> = r.tool_calls.iter().map(|c| c.id.as_deref()).collect();
        assert_eq!(
            ids,
            vec![None, Some("dup1"), None, None, None, Some("ok_1-x")]
        );
    }

    #[test]
    fn mistral_bracket_caps_parallel_calls() {
        let text = format!("[TOOL_CALLS]{}", "a[ARGS]{}".repeat(MISTRAL_MAX_CALLS + 5));
        let r = try_mistral_bracket(&text).unwrap();
        assert_eq!(r.tool_calls.len(), MISTRAL_MAX_CALLS);
    }

    #[test]
    fn pythonic_non_call_brackets_do_not_consume_retries() {
        let text = format!("{}[f(x=1)]", "[1] ".repeat(65));
        let r = try_pythonic(&text).unwrap();
        assert_eq!(r.tool_calls.len(), 1);
        assert_eq!(r.tool_calls[0].name, "f");
    }

    // ---- #2392: pythonic multi-call scanner ----

    #[test]
    fn pythonic_multiple_calls() {
        let r = try_pythonic(r#"[get_weather(city="Paris"), get_time(tz="UTC")]"#).unwrap();
        assert_eq!(r.tool_calls.len(), 2);
        assert_eq!(r.tool_calls[0].name, "get_weather");
        assert_eq!(r.tool_calls[0].arguments, r#"{"city":"Paris"}"#);
        assert_eq!(r.tool_calls[1].name, "get_time");
        assert_eq!(r.tool_calls[1].arguments, r#"{"tz":"UTC"}"#);
    }

    #[test]
    fn pythonic_nested_dict_and_list_values() {
        let r = try_pythonic(r#"[f(cfg={"k": [1, 2]}, n=3)]"#).unwrap();
        assert_eq!(r.tool_calls.len(), 1);
        let args: serde_json::Value = serde_json::from_str(&r.tool_calls[0].arguments).unwrap();
        assert_eq!(args, serde_json::json!({"cfg": {"k": [1, 2]}, "n": 3}));
    }

    #[test]
    fn pythonic_declines_prose_but_keeps_calls_before_truncation() {
        assert!(try_pythonic("see [note(appendix) for details").is_none());
        assert!(try_pythonic("squares = [sq(x) for x in range(10)]").is_none());
        let partial = try_pythonic(r#"[a(x=1), b(y="#).unwrap();
        assert_eq!(partial.tool_calls.len(), 1);
        assert_eq!(partial.errors.len(), 1);
    }

    #[test]
    fn pythonic_nested_call_value_does_not_truncate() {
        let r = try_pythonic("[f(p=g(1)), h(q=2)]").unwrap();
        assert_eq!(r.tool_calls.len(), 2);
        assert_eq!(r.tool_calls[0].name, "f");
        assert_eq!(r.tool_calls[1].name, "h");
    }
}
