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

//! Which parser owns a reply's `<function=` blocks (#3959, #3968).
//!
//! Functionary v3.1 and Qwen3-Coder share the `<function=NAME>` opener. The
//! final parse and the stream filter both decide between them at the reply's
//! first call, with the functions here, so the two paths agree:
//!
//! * When the first `<tool_call>` comes before any deciding bare opener, its
//!   body decides: a body that is not `<function=` belongs to `try_hermes`
//!   (or GLM-4.7, MiniMax M2), and a `<function=` body goes to Functionary
//!   unless [`functionary_declines`] says it is Qwen XML.
//! * Otherwise the first bare `<function=` that decides wins, and its family
//!   owns the reply even when a `<tool_call>` follows it. On a request that
//!   declares tools, Functionary claims only a block that names a declared
//!   tool or reaches `</function>`; any other non-Qwen opener is text the
//!   model wrote ("Use <function=NAME> tags."), and the next opener decides.
//!
//! Every decision reads at most [`DECISION_WINDOW`] bytes after the opener,
//! so the stream never holds more than that and the final parse matches it:
//! a first bare opener still undecided there is text, and a first wrapped
//! one is Qwen3-Coder's (the wrapper is suppressed either way).
//!
//! Used by: tool_calls::parser, tool_calls::formats, tool_calls::stream_filter

use std::collections::HashSet;

use super::formats::{functionary_v31_from, qwen3_coder_from};
use super::parser::resolve_tool_name;
use super::types::ToolCallParseResult;
use crate::server::types::request::Tool;

pub(super) const FUNCTION_OPEN: &str = "<function=";
pub(super) const FUNCTION_CLOSE: &str = "</function>";
const WRAP_OPEN: &str = "<tool_call>";

/// Bytes after `<function=` that decide which parser owns the reply.
pub(super) const DECISION_WINDOW: usize = 256;

/// Openers of families the dispatcher tries after Qwen3-Coder (Pythonic,
/// Llama 3.x). The stream filter suppresses from one to the next tool-call
/// end marker (or the end of the stream), so the prose of a `<function=`
/// reply drops the same span ([`later_family_region_end`]).
pub(super) const LATER_FAMILY_OPENERS: [&str; 2] = ["<|tool_call_start|>", "<|python_tag|>"];

/// The stream filter's `ExitToolCall` markers, any of which ends a
/// tool-call block a later-family opener (`LATER_FAMILY_OPENERS`) entered.
/// A `<tool_call>` or `<minimax:tool_call>` block ends only at its own close
/// on both paths (#3973). MiniMax M3's namespaced close ends where its
/// embedded `</tool_call>` does, so it is not listed.
pub(super) const TOOL_CALL_EXIT_MARKERS: [&str; 10] = [
    "</tool_call>",
    "</minimax:tool_call>",
    "<tool_call|>",
    "</longcat_tool_call>",
    "</｜DSML｜tool_calls>",
    "</｜DSML｜function_calls>",
    "<|close|>tools<|sep|>",
    "<|tool_calls_section_end|>",
    "<end_function_call>",
    "<|eom_id|>",
];

/// The parser that owns a reply's `<function=` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FunctionFamily {
    Qwen3Coder,
    Functionary,
}

/// What a bare `<function=` opener means for a reply no call has decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BareDecision {
    /// The opener starts a call and commits the reply to this family.
    Call(FunctionFamily),
    /// The opener is text; a later opener decides.
    Text,
}

/// The reply's first deciding call opener of the `<function=` family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FirstCall {
    /// Byte offset of its `<function=`.
    pub(super) at: usize,
    pub(super) family: FunctionFamily,
    /// Not inside a `<tool_call>` wrapper: the reply's first call is bare,
    /// so it also owns a `<tool_call>` that follows.
    pub(super) bare: bool,
}

/// The first `max` bytes of `s`, cut back to a character boundary.
pub(super) fn head(s: &str, max: usize) -> &str {
    let mut end = s.len().min(max);
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Whether `try_functionary_v31` declines a reply whose first `<function=`
/// is followed by `rest` because the block is Qwen XML (`<parameter=` in the
/// header, or a body starting with `<parameter=` or `</function>`), or
/// `None` while later text can still change it.
pub(super) fn functionary_declines(rest: &str, end_of_stream: bool) -> Option<bool> {
    const QWEN_BODIES: [&str; 2] = ["<parameter=", FUNCTION_CLOSE];
    let Some(gt) = rest.find('>') else {
        // With no `>` at all the reply is never declined.
        return end_of_stream.then_some(false);
    };
    if rest[..gt].contains(QWEN_BODIES[0]) {
        return Some(true);
    }
    let body = rest[gt + 1..].trim_start();
    if QWEN_BODIES.iter().any(|open| body.starts_with(open)) {
        return Some(true);
    }
    let undecided = body.is_empty() || QWEN_BODIES.iter().any(|open| open.starts_with(body));
    if undecided && !end_of_stream {
        return None;
    }
    Some(false)
}

/// The family of a reply whose first `<tool_call>` body is `<function=`
/// followed by `rest`, or `None` while undecided inside the window.
pub(super) fn decide_wrapped(rest: &str, end_of_stream: bool) -> Option<FunctionFamily> {
    let window = head(rest, DECISION_WINDOW);
    let full = rest.len() > DECISION_WINDOW;
    match functionary_declines(window, end_of_stream && !full) {
        Some(true) => Some(FunctionFamily::Qwen3Coder),
        Some(false) => Some(FunctionFamily::Functionary),
        None if full => Some(FunctionFamily::Qwen3Coder),
        None => None,
    }
}

/// What the bare `<function=` opener followed by `rest` means for a reply no
/// call has decided yet, or `None` while undecided inside the window.
/// `declared` says whether the request declares a tool name; without
/// declared tools every name counts, the behavior before #3968.
pub(super) fn decide_bare(
    rest: &str,
    end_of_stream: bool,
    declared: impl Fn(&str) -> bool,
) -> Option<BareDecision> {
    let window = head(rest, DECISION_WINDOW);
    let full = rest.len() > DECISION_WINDOW;
    let complete = end_of_stream && !full;
    match functionary_declines(window, complete) {
        Some(true) => Some(BareDecision::Call(FunctionFamily::Qwen3Coder)),
        Some(false) => {
            // Only a header cut off by the end of the reply has no `>`:
            // Functionary drops it as an unterminated call, as before.
            let Some(gt) = window.find('>') else {
                return Some(BareDecision::Call(FunctionFamily::Functionary));
            };
            if declared(window[..gt].trim()) {
                return Some(BareDecision::Call(FunctionFamily::Functionary));
            }
            // Terminated: `</function>` comes before any next opener.
            let close = window.find(FUNCTION_CLOSE);
            let next = window.find(FUNCTION_OPEN);
            match (close, next) {
                (Some(close), next) if next.is_none_or(|next| close < next) => {
                    Some(BareDecision::Call(FunctionFamily::Functionary))
                }
                (_, Some(_)) => Some(BareDecision::Text),
                _ if complete || full => Some(BareDecision::Text),
                _ => None,
            }
        }
        // Still undecided at the window: text, as an overlong header is.
        None if full => Some(BareDecision::Text),
        None => None,
    }
}

/// The declared tool names of a request, or `None` when it declares none.
pub(super) fn declared_names(tools: Option<&[Tool]>) -> Option<HashSet<&str>> {
    tools
        .filter(|tools| !tools.is_empty())
        .map(|tools| tools.iter().map(|t| t.function.name.as_str()).collect())
}

/// The reply's first deciding `<function=` call, decided as the stream
/// filter decides it, or `None` when the first `<tool_call>` body is not
/// `<function=` or no opener decides. Each opener is decided on at most
/// [`DECISION_WINDOW`] bytes, so the scan stays linear.
pub(super) fn first_function_call(text: &str, tools: Option<&[Tool]>) -> Option<FirstCall> {
    let names = declared_names(tools);
    let declared = |name: &str| {
        names
            .as_ref()
            .is_none_or(|names| resolve_tool_name(name, names).is_some())
    };
    let wrap = text.find(WRAP_OPEN);
    let mut from = 0;
    while let Some(rel) = text[from..].find(FUNCTION_OPEN) {
        let at = from + rel;
        if wrap.is_some_and(|wrap| wrap < at) {
            break;
        }
        let rest = &text[at + FUNCTION_OPEN.len()..];
        match decide_bare(rest, true, declared) {
            Some(BareDecision::Call(family)) => {
                return Some(FirstCall {
                    at,
                    family,
                    bare: true,
                });
            }
            Some(BareDecision::Text) | None => from = at + 1,
        }
    }
    let body_at = wrap? + WRAP_OPEN.len();
    let body = &text[body_at..];
    let at = body_at + (body.len() - body.trim_start().len());
    let rest = text[at..].strip_prefix(FUNCTION_OPEN)?;
    decide_wrapped(rest, true).map(|family| FirstCall {
        at,
        family,
        bare: false,
    })
}

/// Whether the reply's first deciding `<function=` call is bare and owns the
/// reply ahead of the `<tool_call>` parsers (Hermes, GLM-4.7, Granite,
/// MiniMax M2), as it does on the stream, where the block is suppressed
/// before a later `<tool_call>` arrives. It owns the reply only when its
/// family parses at least one call from it: a block that yields no call at
/// all (an unterminated header, or a format example such as
/// `<function=NAME>{args}</function>` written in prose) is not a call
/// attempt, so a valid `<tool_call>` after it still reaches its parser, as
/// it did before #3968; only the content then differs from the stream's.
/// A MiniMax M2 `<invoke` that comes first owns the reply on both paths
/// (#3973). A Granite wrapper `<response>` is followed by its `<tool_call>`,
/// which already comes first; any other `<response>` is text.
pub(super) fn bare_call_owns_reply(text: &str, tools: Option<&[Tool]>) -> bool {
    let Some(first) = first_function_call(text, tools) else {
        return false;
    };
    if !first.bare || text[..first.at].contains(super::wrapper_tags::INVOKE_OPEN) {
        return false;
    }
    let parsed = match first.family {
        FunctionFamily::Functionary => functionary_v31_from(text, first.at),
        FunctionFamily::Qwen3Coder => qwen3_coder_from(text, first.at, tools),
    };
    parsed.is_some_and(|result| result.has_tool_calls())
}

/// Bytes from the start of `s`, the text right after a later-family opener,
/// through the first [`TOOL_CALL_EXIT_MARKERS`] entry, or `None` when none
/// follows. One pass over the `<` bytes.
pub(super) fn later_family_region_end(s: &str) -> Option<usize> {
    let mut at = 0;
    while let Some(rel) = s[at..].find('<') {
        let pos = at + rel;
        if let Some(marker) = TOOL_CALL_EXIT_MARKERS
            .iter()
            .find(|marker| s[pos..].starts_with(*marker))
        {
            return Some(pos + marker.len());
        }
        at = pos + 1;
    }
    None
}

/// Functionary v3.1 at the dispatcher's position: claims the reply only when
/// its first deciding call is Functionary's. Without declared tools it is
/// `try_functionary_v31` unchanged.
pub(super) fn try_functionary_reply(
    text: &str,
    tools: Option<&[Tool]>,
) -> Option<ToolCallParseResult> {
    if declared_names(tools).is_none() {
        return super::formats::try_functionary_v31(text);
    }
    let first = first_function_call(text, tools)?;
    if first.family != FunctionFamily::Functionary {
        return None;
    }
    functionary_v31_from(text, first.at)
}

/// Qwen3-Coder at the dispatcher's position: parses from the reply's first
/// deciding call, so earlier openers that are text stay in the content.
/// Without declared tools it is `try_qwen3_coder` unchanged.
pub(super) fn try_qwen3_coder_reply(
    text: &str,
    tools: Option<&[Tool]>,
) -> Option<ToolCallParseResult> {
    if declared_names(tools).is_none() {
        return super::formats::try_qwen3_coder(text, tools);
    }
    let first = first_function_call(text, tools)?;
    qwen3_coder_from(text, first.at, tools)
}
