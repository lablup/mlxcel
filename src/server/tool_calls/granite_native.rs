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

//! Granite 3.x native tool calls: `<|tool_call|>[{"name": .., "arguments": ..}]`
//! (#4018).
//!
//! The Granite 3.x chat template tells the model to "respond only with
//! `<|tool_call|>` followed by a JSON list of tools used". `<|tool_call|>` is
//! a special token that survives decoding into the text the parsers see.
//!
//! A region is the marker, the whitespace after it, and the JSON value that
//! starts there (a list, or a single object), through its closing bracket, or
//! through the end of the text when the value is truncated. When the first
//! byte after the whitespace starts no list or object, the region is the
//! marker and its whitespace alone, and what follows is prose. The stream
//! filter suppresses exactly the same span (`stream_filter_granite.rs`), and
//! prose after the closing bracket stays content on both paths.
//!
//! The list owns the reply when its marker comes before every opener of a
//! family the incremental streamer would have streamed or locked by then
//! ([`owns_reply`]); otherwise its regions outside other families' call
//! blocks are dropped from the text the other parsers read, as the stream
//! suppresses them, and a marker inside such a block stays that call's text.
//!
//! Used by: tool_calls::parser, tool_calls::stream_filter, tool_calls::incremental

use std::borrow::Cow;
use std::ops::Range;

use super::deepseek_v4::{DSML_BLOCK_CLOSE, DSML_BLOCK_OPEN};
use super::formats::parse_hermes_json;
pub(super) use super::json_calls::opens_value;
use super::json_calls::{ArgsKey, cut_off_call, leading_value_is_call, list_parts, value_end};
use super::types::{ToolCallFormat, ToolCallParseResult};

/// The Granite 3.x tool-call special token (id 49154 in Granite 3.3).
pub(super) const TOOL_CALL_LIST: &str = "<|tool_call|>";

/// Openers that, seen before the first [`TOOL_CALL_LIST`], give the reply to
/// another family: a `<tool_call>` block (Hermes, the Granite `<response>`
/// wrapper, Qwen3-Coder, MiniMax M2), a bare `<function=` block, a MiniMax M2
/// `<invoke name=`, and a Llama 3.x `<|python_tag|>` call, whose region runs
/// past any later marker on the stream.
pub(super) const PRECEDING_OPENERS: [&str; 4] = [
    "<tool_call>",
    "<function=",
    "<invoke name=",
    "<|python_tag|>",
];

/// One `<|tool_call|>` region of a text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Region {
    /// The whole region: marker, whitespace and value.
    pub(super) span: Range<usize>,
    /// The JSON value, when a list or object follows the marker.
    pub(super) value: Option<Range<usize>>,
    /// The value reached its closing bracket.
    pub(super) complete: bool,
}

/// Where a block in [`ENCLOSING_BLOCKS`] ends.
#[derive(Clone, Copy)]
pub(super) enum BlockEnd {
    /// After this close marker, or at the end of the text without one.
    Marker(&'static str),
    /// After the JSON value that follows the opener (a Llama 3.x
    /// `<|python_tag|>` call, which its parser reads as one value).
    JsonValue,
}

/// Other families' call blocks the stream filter enters, and where each
/// ends. The filter reads a `<|tool_call|>` inside one as that block's
/// payload, not as a Granite list.
pub(super) const ENCLOSING_BLOCKS: [(&str, BlockEnd); 8] = [
    ("<tool_call>", BlockEnd::Marker("</tool_call>")),
    ("<|python_tag|>", BlockEnd::JsonValue),
    ("<|tool_call>", BlockEnd::Marker("<tool_call|>")),
    (
        "<minimax:tool_call>",
        BlockEnd::Marker("</minimax:tool_call>"),
    ),
    (
        "<longcat_tool_call>",
        BlockEnd::Marker("</longcat_tool_call>"),
    ),
    (DSML_BLOCK_OPEN, BlockEnd::Marker(DSML_BLOCK_CLOSE)),
    (
        "<|tool_calls_section_begin|>",
        BlockEnd::Marker("<|tool_calls_section_end|>"),
    ),
    (
        "<start_function_call>",
        BlockEnd::Marker("<end_function_call>"),
    ),
];

/// Where the block whose body starts at `body` ends.
pub(super) fn block_end(text: &str, body: usize, end: BlockEnd) -> usize {
    match end {
        BlockEnd::Marker(close) => text[body..]
            .find(close)
            .map_or(text.len(), |rel| body + rel + close.len()),
        BlockEnd::JsonValue => {
            let rest = &text[body..];
            let start = body + (rest.len() - rest.trim_start().len());
            match text.as_bytes().get(start) {
                Some(&b) if opens_value(b) => {
                    value_end(&text.as_bytes()[start..]).map_or(text.len(), |len| start + len)
                }
                _ => body,
            }
        }
    }
}

/// The next match of `needle` at or after a position that only grows, so
/// every byte of the text is searched at most once per needle.
pub(super) struct NextMatch {
    needle: &'static str,
    at: Option<usize>,
    exhausted: bool,
}

impl NextMatch {
    pub(super) fn new(needle: &'static str) -> Self {
        Self {
            needle,
            at: None,
            exhausted: false,
        }
    }

    /// The text this searches for.
    pub(super) fn needle(&self) -> &'static str {
        self.needle
    }

    pub(super) fn at_or_after(&mut self, text: &str, from: usize) -> Option<usize> {
        if self.exhausted {
            return None;
        }
        if self.at.is_none_or(|at| at < from) {
            self.at = text[from..].find(self.needle).map(|rel| from + rel);
            self.exhausted = self.at.is_none();
        }
        self.at
    }
}

/// The region of the marker at `start`.
fn region_at(text: &str, start: usize) -> Region {
    let after = start + TOOL_CALL_LIST.len();
    let rest = &text[after..];
    let value_start = after + (rest.len() - rest.trim_start().len());
    match text.as_bytes().get(value_start) {
        Some(&b) if opens_value(b) => match value_end(&text.as_bytes()[value_start..]) {
            Some(len) => Region {
                span: start..value_start + len,
                value: Some(value_start..value_start + len),
                complete: true,
            },
            None => Region {
                span: start..text.len(),
                value: Some(value_start..text.len()),
                complete: false,
            },
        },
        _ => Region {
            span: start..value_start,
            value: None,
            complete: false,
        },
    }
}

/// Where the region of the marker at `start` ends.
pub(super) fn region_end(text: &str, start: usize) -> usize {
    region_at(text, start).span.end
}

/// Every `<|tool_call|>` region of `text`, in order. A marker inside a
/// region's value is part of that value.
pub(super) fn regions(text: &str) -> Vec<Region> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(rel) = text[from..].find(TOOL_CALL_LIST) {
        let region = region_at(text, from + rel);
        from = region.span.end;
        out.push(region);
    }
    out
}

/// The regions of `text` that the stream filter suppresses as Granite lists:
/// those whose marker is outside every [`ENCLOSING_BLOCKS`] block. A marker
/// in another family's call (a Hermes argument that quotes the Granite
/// syntax, say) belongs to that call. Linear in the text length.
fn regions_outside_blocks(text: &str) -> Vec<Region> {
    regions_outside_blocks_from(text, 0)
}

/// [`regions_outside_blocks`] for the text from byte `from` on.
fn regions_outside_blocks_from(text: &str, mut from: usize) -> Vec<Region> {
    let mut out = Vec::new();
    let mut marker = NextMatch::new(TOOL_CALL_LIST);
    let mut openers = ENCLOSING_BLOCKS.map(|(open, _)| NextMatch::new(open));
    while let Some(start) = marker.at_or_after(text, from) {
        let block = openers
            .iter_mut()
            .zip(ENCLOSING_BLOCKS)
            .filter_map(|(opener, (open, end))| {
                let at = opener.at_or_after(text, from)?;
                (at < start).then_some((at, open, end))
            })
            .min_by_key(|&(at, _, _)| at);
        if let Some((at, open, end)) = block {
            from = block_end(text, at + open.len(), end);
            continue;
        }
        let region = region_at(text, start);
        from = region.span.end;
        out.push(region);
    }
    out
}

/// `text` without the regions the stream filter suppresses in a reply the
/// Granite list does not own ([`regions_outside_blocks`]).
pub(super) fn strip_unowned_regions(text: &str) -> Cow<'_, str> {
    if !text.contains(TOOL_CALL_LIST) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    for region in regions_outside_blocks(text) {
        out.push_str(&text[from..region.span.start]);
        from = region.span.end;
    }
    out.push_str(&text[from..]);
    Cow::Owned(out)
}

/// `text` without its `<|tool_call|>` regions.
pub(super) fn strip_regions(text: &str) -> Cow<'_, str> {
    if !text.contains(TOOL_CALL_LIST) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    for region in regions(text) {
        out.push_str(&text[from..region.span.start]);
        from = region.span.end;
    }
    out.push_str(&text[from..]);
    Cow::Owned(out)
}

/// Whether the reply's first call is a `<|tool_call|>` list: its marker comes
/// before every [`PRECEDING_OPENERS`] entry, and the reply does not start
/// with a bare JSON call attempt or a Mistral `[TOOL_CALLS]` call, which the
/// streamer reads to the end. A leading bracket that is prose (`[Note]`, a
/// JSON value with no call keys) leaves the list the reply (#4019). `text` is
/// the trimmed, reasoning-free reply.
pub(super) fn owns_reply(text: &str) -> bool {
    let Some(first) = text.find(TOOL_CALL_LIST) else {
        return false;
    };
    let head = &text[..first];
    !PRECEDING_OPENERS.iter().any(|opener| head.contains(opener)) && !leading_call(text)
}

/// Whether the reply starts with a call the streamer reads to its end: a
/// Mistral `[TOOL_CALLS]` that yields a call (at the start or after prose),
/// or bare JSON with call keys.
fn leading_call(text: &str) -> bool {
    if text.starts_with(super::formats::TOOL_CALLS_MARKER) {
        return super::formats::mistral_yields_call(text);
    }
    // A Mistral call after prose owns the reply as well (#4038).
    if let Some(at) = super::formats::mistral_call_start(text)
        && super::formats::mistral_yields_call(&text[at..])
    {
        return true;
    }
    leading_value_is_call(text)
}

/// Add the calls of one region's value to `result`. A value the reply ends
/// inside keeps its complete elements and the cut-off element the streamer
/// has started ([`cut_off_call`], #4019).
fn parse_value(result: &mut ToolCallParseResult, body: &str, complete: bool) {
    let (elements, cut): (Vec<&str>, Option<&str>) = if !complete {
        result
            .errors
            .push("truncated Granite tool call list".into());
        if body.starts_with('[') {
            let parts = list_parts(body);
            (parts.complete, parts.cut)
        } else {
            (Vec::new(), Some(body))
        }
    } else {
        match serde_json::from_str::<serde_json::Value>(body) {
            Ok(serde_json::Value::Array(items)) => {
                match super::json_scan::array_elements(body).filter(|raw| raw.len() == items.len())
                {
                    Some(raw) => (raw, None),
                    None => {
                        result.errors.push("invalid Granite tool call list".into());
                        return;
                    }
                }
            }
            Ok(_) => (vec![body], None),
            // Keep the elements before the malformed part, which the
            // streamer has already streamed.
            Err(err) => {
                result
                    .errors
                    .push(format!("invalid Granite tool call list: {err}"));
                if !body.starts_with('[') {
                    return;
                }
                (list_parts(body).complete, None)
            }
        }
    };
    if complete && elements.is_empty() {
        result.errors.push("empty Granite tool call list".into());
    }
    for raw in elements {
        match parse_hermes_json(raw) {
            Some(call) => result.tool_calls.push(call),
            None => result
                .errors
                .push("expected a function name and object arguments".into()),
        }
    }
    if let Some(call) = cut.and_then(|raw| cut_off_call(raw, ArgsKey::Arguments)) {
        result.tool_calls.push(call);
    }
}

/// Parse a reply whose first call is a `<|tool_call|>` list ([`owns_reply`]).
/// Every region's calls are returned in order, and the prose around the
/// regions, cleaned by `clean`, is the content.
pub(super) fn try_granite_native(
    text: &str,
    clean: impl Fn(&str) -> String,
) -> Option<ToolCallParseResult> {
    if !owns_reply(text) {
        return None;
    }
    let mut result = ToolCallParseResult::none(String::new());
    result.format = Some(ToolCallFormat::Granite);
    let mut prose = String::with_capacity(text.len());
    let mut from = 0;
    let tags = list_wrapper_tags(text);
    let mut tags = tags.iter().peekable();
    for region in owned_regions(text) {
        push_without_tags(&mut prose, text, &mut tags, from..region.span.start);
        from = region.span.end;
        if let Some(value) = region.value {
            parse_value(&mut result, &text[value], region.complete);
        }
    }
    push_without_tags(&mut prose, text, &mut tags, from..text.len());
    result.content = clean(&prose);
    Some(result)
}

/// The regions of a reply the list owns: the first marker's, then those
/// outside other families' call blocks, whose markers are that block's text
/// on the stream too (#4019).
fn owned_regions(text: &str) -> Vec<Region> {
    let Some(first) = text.find(TOOL_CALL_LIST) else {
        return Vec::new();
    };
    let first = region_at(text, first);
    let rest = first.span.end;
    let mut out = vec![first];
    out.extend(regions_outside_blocks_from(text, rest));
    out
}

/// The `<response>` / `</response>` tags that wrap a `<|tool_call|>` list,
/// which the stream strips as the list's wrapper (#4019). A wrapper around
/// another family's `<tool_call>` block is text in a reply the list owns.
fn list_wrapper_tags(text: &str) -> Vec<Range<usize>> {
    use super::wrapper_tags::GRANITE_OPEN;
    let mut wraps_list = false;
    super::wrapper_tags::granite_tag_ranges(text, true)
        .into_iter()
        .filter(|tag| {
            if text[tag.clone()] == *GRANITE_OPEN {
                wraps_list = text[tag.end..].trim_start().starts_with(TOOL_CALL_LIST);
            }
            wraps_list
        })
        .collect()
}

/// Append `text[range]` to `prose` without Granite's `<response>` wrapper
/// tags, which the stream strips in a reply the list owns (#4019).
/// `tags` are the remaining tag ranges in order; the gaps come in order too,
/// so each tag is visited once.
fn push_without_tags<'a>(
    prose: &mut String,
    text: &str,
    tags: &mut std::iter::Peekable<impl Iterator<Item = &'a Range<usize>>>,
    range: Range<usize>,
) {
    let mut at = range.start;
    while let Some(tag) = tags.next_if(|tag| tag.start < range.end) {
        if tag.start >= at {
            prose.push_str(&text[at..tag.start]);
            at = tag.end.min(range.end);
        }
    }
    prose.push_str(&text[at..range.end]);
}

#[cfg(test)]
#[path = "granite_native_tests.rs"]
pub(super) mod tests;
