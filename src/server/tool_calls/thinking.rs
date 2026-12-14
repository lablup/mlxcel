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

//! Thinking-block removal for the final parse, and the seam it leaves where a
//! removed block kept a Granite wrapper tag from forming.
//!
//! The stream filter reads a reply in order: a thinking open marker starts
//! reasoning only in content, never inside a tool-call block it has entered.
//! [`strip_thinking_with`] removes blocks the same way, so a `<think>` written
//! inside a call's arguments stays argument text on both paths (#4040), and
//! it drops the newlines right after a close as the stream does.
//!
//! Used by: tool_calls::parser

use std::cell::Cell;

use super::formats::TOOL_CALLS_MARKER;
use super::function_tags::later_family_region_end;
use super::granite_native::{
    BlockEnd, ENCLOSING_BLOCKS, NextMatch, TOOL_CALL_LIST, block_end, region_end,
};
use super::parser::{THINKING_MARKER_PAIRS, has_inkling_primed_boundary};

/// The seam character a reply gets when it does not contain it already.
const DEFAULT_SEAM: char = '\u{FDD0}';

/// The character that stands where a removed thinking block separated text
/// that would read as a Granite `<response>` / `</response>` tag once joined
/// (#4019). The stream filter sees the block between them, so the tag is
/// text there; the seam keeps the parsers from deciding it as a wrapper, and
/// is removed from the content and calls they return.
///
/// It is a character the reply does not contain (#4040): U+FDD0 when absent,
/// else the first absent noncharacter or supplementary private-use
/// character. So removing it never drops a character the model wrote, and a
/// reply that spells one still gets its seams. `None` only for a reply that
/// contains every candidate (over half a megabyte of them), which then gets
/// no seam.
pub(super) fn seam_for(reply: &str) -> Option<char> {
    if !reply.contains(DEFAULT_SEAM) {
        return Some(DEFAULT_SEAM);
    }
    let candidates = || {
        ('\u{FDD0}'..='\u{FDEF}')
            .chain('\u{F0000}'..='\u{FFFFD}')
            .chain('\u{100000}'..='\u{10FFFD}')
    };
    let used: std::collections::HashSet<char> = reply
        .chars()
        .filter(|c| matches!(c, '\u{FDD0}'..='\u{FDEF}' | '\u{F0000}'..='\u{10FFFF}'))
        .collect();
    candidates().find(|c| !used.contains(c))
}

thread_local! {
    /// The seam the text of the current parse carries ([`seam_for`]).
    static PARSE_SEAM: Cell<Option<char>> = const { Cell::new(None) };
}

/// Marks a parse whose text carries inserted seams for the cleanup that
/// removes them, and restores the previous mark on drop.
pub(super) struct SeamScope {
    previous: Option<char>,
    // The guard must restore the mark on the thread where it was installed.
    _thread: std::marker::PhantomData<*mut ()>,
}

impl SeamScope {
    pub(super) fn enter(seam: Option<char>) -> Self {
        Self {
            previous: PARSE_SEAM.replace(seam),
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for SeamScope {
    fn drop(&mut self) {
        PARSE_SEAM.set(self.previous);
    }
}

/// Whether the current parse inserted seams.
pub(super) fn parse_is_seamed() -> bool {
    PARSE_SEAM.get().is_some()
}

/// `text` without the seams the current parse inserted. Outside such a
/// parse no character is a seam.
pub(super) fn without_seams(text: &str) -> std::borrow::Cow<'_, str> {
    match PARSE_SEAM.get() {
        Some(seam) if text.contains(seam) => std::borrow::Cow::Owned(text.replace(seam, "")),
        _ => std::borrow::Cow::Borrowed(text),
    }
}

/// Whether removing a thinking block right after `before` needs a seam:
/// `before` ends inside a Granite wrapper tag, or with a `<response>` and
/// whitespace, which the block keeps from wrapping what follows it on the
/// stream.
fn needs_thinking_seam(before: &str) -> bool {
    use super::wrapper_tags::{GRANITE_CLOSE, GRANITE_OPEN};
    let split = |tag: &str| (2..tag.len()).any(|n| before.ends_with(&tag[..n]));
    split(GRANITE_OPEN) || split(GRANITE_CLOSE) || before.trim_end().ends_with(GRANITE_OPEN)
}

/// How a [`CallBlocks`] opener's block ends.
#[derive(Clone, Copy)]
enum CallEnd {
    Block(BlockEnd),
    /// A Granite `<|tool_call|>` region.
    GraniteRegion,
    /// A Mistral `[TOOL_CALLS]` region: through the next exit marker.
    Mistral,
}

const CALL_OPENERS: usize = ENCLOSING_BLOCKS.len() + 2;

/// The tool-call blocks of a text that the stream filter enters wherever
/// they open in content: inside one, a thinking marker is call text.
struct CallBlocks {
    openers: [(NextMatch, CallEnd); CALL_OPENERS],
}

impl CallBlocks {
    fn new() -> Self {
        let mut i = 0;
        let openers = std::array::from_fn(|_| {
            let opener = match ENCLOSING_BLOCKS.get(i) {
                Some(&(open, end)) => (NextMatch::new(open), CallEnd::Block(end)),
                None if i == ENCLOSING_BLOCKS.len() => {
                    (NextMatch::new(TOOL_CALL_LIST), CallEnd::GraniteRegion)
                }
                None => (NextMatch::new(TOOL_CALLS_MARKER), CallEnd::Mistral),
            };
            i += 1;
            opener
        });
        Self { openers }
    }

    /// The end of the first call block of `text` that opens at or after
    /// `from` and before `before`. Each opener is searched forward only, so
    /// a scan whose positions only grow reads the text once per opener.
    fn block_before(&mut self, text: &str, from: usize, before: usize) -> Option<usize> {
        let (at, open, end) = self
            .openers
            .iter_mut()
            .filter_map(|(next, end)| {
                let at = next.at_or_after(text, from)?;
                (at < before).then_some((at, next.needle(), *end))
            })
            .min_by_key(|&(at, _, _)| at)?;
        let body = at + open.len();
        let end = match end {
            CallEnd::Block(end) => block_end(text, body, end),
            CallEnd::GraniteRegion => region_end(text, at),
            CallEnd::Mistral => {
                later_family_region_end(&text[body..]).map_or(text.len(), |e| body + e)
            }
        };
        // A block always moves the scan forward, past its opener at least.
        Some(end.max(body))
    }
}

/// Remove thinking blocks; with `seam`, mark where a removed block kept a
/// Granite wrapper tag from forming ([`seam_for`]).
///
/// Handles the prompt-primed case first: when a close marker appears with no
/// opening marker before it, the generation prompt primed the open (Gemma 4
/// `<|channel>thought\n` or a Qwen-style `<think>\n`), so the output starts
/// inside the block and carries only the close. Everything up to and
/// including that first bare close is stripped, for every family, before the
/// balanced pass, so later `open...close` blocks are still handled uniformly.
///
/// A balanced block is removed only when its open marker is in content: an
/// open marker inside a tool-call block ([`CallBlocks`]) is call text, as on
/// the stream, while call markup inside a thinking block is reasoning. The
/// newlines right after a removed block's close are removed with it, as the
/// stream filter trims them (#4040). An unclosed block removes the rest of
/// the text.
pub(super) fn strip_thinking_with(text: &str, seam: Option<char>) -> String {
    let mut result = text.to_string();
    for &(open, close) in &THINKING_MARKER_PAIRS {
        if let Some(close_pos) = result.find(close)
            && !result[..close_pos].contains(open)
            && (open != "<|content_thinking|>" || has_inkling_primed_boundary(&result))
        {
            result = result[close_pos + close.len()..].to_string();
        }
    }
    for &(open, close) in &THINKING_MARKER_PAIRS {
        if !result.contains(open) {
            continue;
        }
        let mut blocks = CallBlocks::new();
        let mut out = String::with_capacity(result.len());
        // `result[copied..]` is not in `out` yet; the next open marker is
        // searched from `pos`. A found marker is kept while the scan skips
        // the call blocks before it, so many blocks ahead of one marker do
        // not rescan the text between them for it once per block.
        let (mut copied, mut pos) = (0, 0);
        let mut next_open: Option<usize> = None;
        loop {
            let at = match next_open {
                Some(at) if at >= pos => at,
                _ => match result[pos..].find(open) {
                    Some(rel) => pos + rel,
                    None => break,
                },
            };
            next_open = Some(at);
            if let Some(end) = blocks.block_before(&result, pos, at) {
                pos = end;
                continue;
            }
            out.push_str(&result[copied..at]);
            let Some(rel_close) = result[at..].find(close) else {
                copied = result.len();
                break;
            };
            let after = at + rel_close + close.len();
            let rest = &result[after..];
            let newlines = rest.len() - rest.trim_start_matches(['\n', '\r']).len();
            (copied, pos) = (after + newlines, after + newlines);
            if let Some(seam) = seam
                && needs_thinking_seam(&out)
            {
                out.push(seam);
            }
        }
        out.push_str(&result[copied..]);
        result = out;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_seam_is_a_character_the_reply_does_not_contain() {
        assert_eq!(seam_for("plain"), Some('\u{FDD0}'));
        assert_eq!(seam_for("a\u{FDD0}b"), Some('\u{FDD1}'));
        let nonchars: String = ('\u{FDD0}'..='\u{FDEF}').collect();
        assert_eq!(seam_for(&nonchars), Some('\u{F0000}'));
    }

    #[test]
    fn a_thinking_marker_inside_a_call_block_is_call_text() {
        let call =
            r#"<tool_call>{"name": "f", "arguments": {"a": "<think>x</think>"}}</tool_call>"#;
        assert_eq!(strip_thinking_with(call, None), call);
        let text = format!("<think>r</think>{call}<think>s</think>t");
        assert_eq!(strip_thinking_with(&text, None), format!("{call}t"));
        // Call markup inside a thinking block is reasoning.
        let text = "<think>see <tool_call>{}</tool_call></think>\nA";
        assert_eq!(strip_thinking_with(text, None), "A");
        let list =
            r#"<|tool_call|>[{"name": "f", "arguments": {"a": "<think>"}}] <think>r</think>B"#;
        assert_eq!(
            strip_thinking_with(list, None),
            r#"<|tool_call|>[{"name": "f", "arguments": {"a": "<think>"}}] B"#
        );
    }

    #[test]
    fn newlines_after_a_close_go_with_the_block() {
        assert_eq!(
            strip_thinking_with("Q\n<think>r</think>\n\r\nA", None),
            "Q\nA"
        );
        assert_eq!(
            strip_thinking_with("Q <think>r</think> \nA", None),
            "Q  \nA"
        );
    }

    #[test]
    fn many_call_blocks_before_one_marker_are_skipped_once() {
        // Each block used to restart the search for the one `<think>` after
        // them all, which read the text once per block.
        let calls = "<tool_call>x</tool_call>".repeat(40_000);
        let text = format!("{calls}<think>a</think>");
        assert_eq!(strip_thinking_with(&text, None), calls);
        let calls = "<|python_tag|>{}".repeat(40_000);
        let text = format!("{calls}<think>a</think>");
        assert_eq!(strip_thinking_with(&text, None), calls);
    }
}
