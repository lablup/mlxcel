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

//! DeepSeek-V4 DSML tool-call parser (#3205).
//!
//! DeepSeek-V4 emits tool calls as a DSML block, the format its official
//! encoder (`server::deepseek_v4_chat`) teaches in the `## Tools` section:
//!
//! ```text
//! <｜DSML｜tool_calls>
//! <｜DSML｜invoke name="get_weather">
//! <｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
//! <｜DSML｜parameter name="days" string="false">3</｜DSML｜parameter>
//! </｜DSML｜invoke>
//! </｜DSML｜tool_calls>
//! ```
//!
//! The semantics are those of mlx-vlm's `mlx_vlm/tools/parsers/deepseek_v4.py`
//! (Blaizzy/mlx-vlm#2544), whose two regular expressions are
//!
//! ```text
//! <｜DSML｜invoke\s+name="([^"]+)"\s*>(.*?)</｜DSML｜invoke>                  (DOTALL)
//! <｜DSML｜parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>(.*?)</｜DSML｜parameter>
//! ```
//!
//! reproduced here with `str::find` scanning in the style of `atem.rs` rather
//! than a regex dependency: whitespace between tags is tolerated, an invoke or
//! parameter counts only once its close tag arrives, `string="true"` keeps the
//! value verbatim (no trimming, no unescaping), and any other value is JSON
//! when it parses and the raw text otherwise. One deliberate divergence: a
//! duplicate parameter name drops only its own invoke (logged at `warn`),
//! where upstream raises and loses every call in the output.
//!
//! The scan is linear in the output length. A header reads its name up to the
//! next `"`, and every header reaches that point through its own `name="`, so
//! no two headers read the same span. An invoke or parameter whose close tag
//! is missing ends its scan, because no later one could close either, so a
//! run of unclosed openers is not searched to the end once per opener.
//!
//! DeepSeek-V3.2 (`server::deepseek_v32_chat`, #4123) teaches the same invoke
//! and parameter grammar inside a `<｜DSML｜function_calls>` block. The two
//! block spellings are the entries of [`DSML_BLOCKS`]: either opens a block,
//! and a block ends only at the close of its own spelling.
//!
//! Used by: tool_calls::parser, tool_calls::incremental (the header matcher).

use serde_json::{Map, Value};

use super::types::{ParsedToolCall, ToolCallFormat, ToolCallParseResult, content_is_read};

pub(super) const DSML_BLOCK_OPEN: &str = "<｜DSML｜tool_calls>";
pub(super) const DSML_BLOCK_CLOSE: &str = "</｜DSML｜tool_calls>";
/// DeepSeek-V3.2's outer block (`deepseek_v32_chat`, #4123).
pub(super) const DSML_V32_BLOCK_OPEN: &str = "<｜DSML｜function_calls>";
pub(super) const DSML_V32_BLOCK_CLOSE: &str = "</｜DSML｜function_calls>";
/// Every `(open, close)` block spelling, V4 first.
pub(super) const DSML_BLOCKS: [(&str, &str); 2] = [
    (DSML_BLOCK_OPEN, DSML_BLOCK_CLOSE),
    (DSML_V32_BLOCK_OPEN, DSML_V32_BLOCK_CLOSE),
];
pub(super) const DSML_INVOKE_OPEN: &str = "<｜DSML｜invoke";
pub(super) const DSML_INVOKE_CLOSE: &str = "</｜DSML｜invoke>";
pub(super) const DSML_PARAM_OPEN: &str = "<｜DSML｜parameter";
pub(super) const DSML_PARAM_CLOSE: &str = "</｜DSML｜parameter>";

// The ATEM bounds (`atem.rs`), with the same values.
pub(super) const DSML_MAX_INPUT_BYTES: usize = 1 << 20;
pub(super) const DSML_MAX_CALLS: usize = 128;
pub(super) const DSML_MAX_PARAMS_PER_CALL: usize = 128;
pub(super) const DSML_MAX_PARAM_NAME_BYTES: usize = 256;
pub(super) const DSML_MAX_ARGUMENT_BYTES: usize = 64 * 1024;

/// Parse DeepSeek-V4 DSML tool calls.
///
/// `content` is the text outside every DSML block (either spelling of
/// [`DSML_BLOCKS`]), trimmed. A block with no close of its own spelling runs
/// to the end of the output and still yields its complete invokes. Returns
/// `None` when there is no DSML opener, or when the blocks contain no invoke
/// opener.
pub fn try_deepseek_v4(text: &str) -> Option<ToolCallParseResult> {
    let (first, _) = find_block_open(capped_prefix(text, DSML_MAX_INPUT_BYTES))?;
    let mut calls = Vec::new();
    let mut errors = Vec::new();
    let keep_content = content_is_read();
    let mut content = String::new();
    if keep_content {
        content.reserve(text.len().min(4096));
        content.push_str(&text[..first]);
    }

    let mut remaining = &text[first..];
    while let Some((start, (open, close))) = find_block_open(remaining) {
        if keep_content {
            content.push_str(&remaining[..start]);
        }
        let body_start = start + open.len();
        let (body, next) = match remaining[body_start..].find(close) {
            Some(end) => (
                &remaining[body_start..body_start + end],
                body_start + end + close.len(),
            ),
            None => (&remaining[body_start..], remaining.len()),
        };
        // Even after collection stops, hide whole blocks and preserve the
        // prose between and after them, including prose past the byte limit.
        let body_offset = text.len() - remaining.len() + body_start;
        let budget = DSML_MAX_INPUT_BYTES.saturating_sub(body_offset);
        if calls.len() < DSML_MAX_CALLS && budget > 0 {
            parse_invokes(capped_prefix(body, budget), &mut calls, &mut errors);
        }
        remaining = &remaining[next..];
    }
    if keep_content {
        content.push_str(remaining);
    }

    if calls.is_empty() && errors.is_empty() {
        return None;
    }
    // A stray block close outside every block is a delimiter the stream
    // filter drops, and the non-streamed content is that filter's replay.
    for (_, close) in DSML_BLOCKS {
        if content.contains(close) {
            content = content.replace(close, "");
        }
    }
    Some(ToolCallParseResult {
        format: Some(ToolCallFormat::DeepSeekV4),
        tool_calls: calls,
        errors,
        content: content.trim().to_string(),
        reasoning_content: None,
    })
}

/// The earliest DSML block opener of either spelling and its block pair.
///
/// Both openers start with `<｜DSML｜`, so each occurrence of that prefix is
/// checked once against the two spellings: one pass, linear in `text`.
pub(super) fn find_block_open(text: &str) -> Option<(usize, (&'static str, &'static str))> {
    const PREFIX: &str = "<｜DSML｜";
    text.match_indices(PREFIX).find_map(|(at, _)| {
        DSML_BLOCKS
            .iter()
            .find(|(open, _)| text[at..].starts_with(open))
            .map(|&pair| (at, pair))
    })
}

/// Every complete invoke in one block body, in order.
fn parse_invokes(body: &str, calls: &mut Vec<ParsedToolCall>, errors: &mut Vec<String>) {
    let mut pos = 0usize;
    while let Some(offset) = body[pos..].find(DSML_INVOKE_OPEN) {
        let after = pos + offset + DSML_INVOKE_OPEN.len();
        let (name, invoke_start) = match match_header(body, after, false) {
            // The header ran into the end of the text: no later opener can
            // match either.
            Header::Incomplete => {
                errors.push("unterminated invoke header".into());
                break;
            }
            Header::NoMatch => {
                errors.push("invalid invoke header or missing name".into());
                pos = after;
                continue;
            }
            Header::Match { name, end, .. } => (name, end),
        };
        let Some(close) = body[invoke_start..].find(DSML_INVOKE_CLOSE) else {
            // No close after this header means none after any later one.
            errors.push(format!("unterminated invoke for {name}"));
            break;
        };
        let invoke_body = &body[invoke_start..invoke_start + close];
        pos = invoke_start + close + DSML_INVOKE_CLOSE.len();
        match parse_parameters(invoke_body) {
            Ok(arguments) => {
                calls.push(ParsedToolCall {
                    name,
                    arguments: serde_json::to_string(&Value::Object(arguments))
                        .unwrap_or_else(|_| "{}".to_string()),
                    id: None,
                });
                if calls.len() >= DSML_MAX_CALLS {
                    break;
                }
            }
            Err(duplicate) => {
                errors.push(format!("invoke {name} repeats parameter {duplicate}"));
            }
        }
    }
}

/// The parameters of one invoke body as a JSON object in generation order, or
/// the repeated name when a parameter name occurs twice.
fn parse_parameters(body: &str) -> Result<Map<String, Value>, String> {
    let mut map = Map::new();
    let mut pos = 0usize;
    let mut matched = 0usize;
    let mut arg_bytes = 0usize;
    while let Some(offset) = body[pos..].find(DSML_PARAM_OPEN) {
        let after = pos + offset + DSML_PARAM_OPEN.len();
        let (name, string, value_start) = match match_header(body, after, true) {
            Header::Incomplete => break,
            Header::NoMatch => {
                pos = after;
                continue;
            }
            Header::Match { name, string, end } => (name, string, end),
        };
        let Some(close) = body[value_start..].find(DSML_PARAM_CLOSE) else {
            break;
        };
        let raw = &body[value_start..value_start + close];
        pos = value_start + close + DSML_PARAM_CLOSE.len();
        matched += 1;
        if name.len() <= DSML_MAX_PARAM_NAME_BYTES {
            if map.contains_key(&name) {
                return Err(name);
            }
            let added = name.len().saturating_add(raw.len());
            if arg_bytes.saturating_add(added) > DSML_MAX_ARGUMENT_BYTES {
                break;
            }
            arg_bytes += added;
            map.insert(name, decode_value(raw, string));
        }
        if matched >= DSML_MAX_PARAMS_PER_CALL {
            break;
        }
    }
    Ok(map)
}

/// `_decode_value`: `string="true"` is the text verbatim; otherwise JSON when
/// it parses (`3`, `true`, `{"a": 1}`, surrounding JSON whitespace allowed),
/// the raw text when it does not.
pub(super) fn decode_value(raw: &str, string: Option<bool>) -> Value {
    if string == Some(true) {
        return Value::String(raw.to_string());
    }
    serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
}

/// The result of matching an opener's attribute tail, the part of the regex
/// after `<｜DSML｜invoke` / `<｜DSML｜parameter`:
/// `\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Header {
    /// The tail matched; `end` is the byte after its `>`.
    Match {
        name: String,
        string: Option<bool>,
        end: usize,
    },
    /// It cannot match at this opener.
    NoMatch,
    /// The text ended before the answer was known.
    Incomplete,
}

/// Python's `\s` for `str` patterns: Unicode whitespace, which adds the four
/// information separators U+001C..U+001F to Rust's `char::is_whitespace`.
pub(super) fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn py_space_len(s: &str) -> usize {
    s.len() - s.trim_start_matches(is_py_space).len()
}

/// Match the attribute tail of an opener that ends at byte `start` of `text`.
/// `string_attr` allows the parameter's optional `string="true|false"`.
pub(super) fn match_header(text: &str, start: usize, string_attr: bool) -> Header {
    let rest = &text[start..];
    let lead = py_space_len(rest);
    if lead == rest.len() {
        return Header::Incomplete;
    }
    if lead == 0 {
        return Header::NoMatch;
    }
    let mut pos = start + lead;
    match literal(&text[pos..], "name=\"") {
        Literal::Full => pos += "name=\"".len(),
        Literal::Partial => return Header::Incomplete,
        Literal::No => return Header::NoMatch,
    }
    let name_start = pos;
    let Some(quote) = text[name_start..]
        .find('"')
        .map(|offset| name_start + offset)
    else {
        return Header::Incomplete;
    };
    if quote == name_start {
        return Header::NoMatch;
    }
    let name = &text[name_start..quote];
    let after_name = quote + 1;
    let gap = py_space_len(&text[after_name..]);
    pos = after_name + gap;
    match text[pos..].chars().next() {
        None => return Header::Incomplete,
        Some('>') => {
            return Header::Match {
                name: name.to_string(),
                string: None,
                end: pos + 1,
            };
        }
        Some(_) if !string_attr || gap == 0 => return Header::NoMatch,
        Some(_) => {}
    }
    let mut partial = false;
    for (spelling, value) in [("string=\"true\"", true), ("string=\"false\"", false)] {
        match literal(&text[pos..], spelling) {
            Literal::Full => {
                let close = pos + spelling.len();
                let close = close + py_space_len(&text[close..]);
                return match text[close..].chars().next() {
                    None => Header::Incomplete,
                    Some('>') => Header::Match {
                        name: name.to_string(),
                        string: Some(value),
                        end: close + 1,
                    },
                    Some(_) => Header::NoMatch,
                };
            }
            Literal::Partial => partial = true,
            Literal::No => {}
        }
    }
    if partial {
        Header::Incomplete
    } else {
        Header::NoMatch
    }
}

enum Literal {
    Full,
    Partial,
    No,
}

fn literal(s: &str, expected: &str) -> Literal {
    if s.starts_with(expected) {
        Literal::Full
    } else if s.len() < expected.len() && expected.starts_with(s) {
        Literal::Partial
    } else {
        Literal::No
    }
}

pub(super) fn capped_prefix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

#[cfg(test)]
#[path = "deepseek_v4_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "deepseek_v32_dsml_tests.rs"]
mod v32_tests;
