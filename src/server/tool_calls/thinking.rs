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
use std::ops::Range;

use super::formats::TOOL_CALLS_MARKER;
use super::function_tags::later_family_region_end;
use super::granite_native::{
    BlockEnd, ENCLOSING_BLOCKS, NextMatch, TOOL_CALL_LIST, block_end, region_end,
};
use super::parser::{THINKING_MARKER_PAIRS, bare_call_spans, has_inkling_primed_boundary};
use crate::server::types::request::Tool;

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
///
/// `visible_end` is `before.trim_end().len()`, which the caller tracks as it
/// builds `before`: trimming here would rescan a whitespace run that grows
/// with every removed marker, quadratic in a reply of many whitespace-separated
/// markers.
fn needs_thinking_seam(before: &str, visible_end: usize) -> bool {
    use super::wrapper_tags::{GRANITE_CLOSE, GRANITE_OPEN};
    let split = |tag: &str| (2..tag.len()).any(|n| before.ends_with(&tag[..n]));
    split(GRANITE_OPEN) || split(GRANITE_CLOSE) || before[..visible_end].ends_with(GRANITE_OPEN)
}

/// Append `text` to `out`, moving `visible_end` (the length of `out` without
/// its trailing whitespace) past the last non-whitespace character it adds.
fn push_tracked(out: &mut String, visible_end: &mut usize, text: &str) {
    let visible = text.trim_end().len();
    if visible > 0 {
        *visible_end = out.len() + visible;
    }
    out.push_str(text);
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
///
/// Bare `<function=` / `<invoke name=` blocks are calls only by the
/// filter's in-order decisions (declared tools, the decision window, the
/// family of the reply's first call), so they come from the filter itself
/// ([`BareSpans`], #4044).
struct CallBlocks<'s> {
    openers: [(NextMatch, CallEnd); CALL_OPENERS],
    bare: BareSpans<'s>,
}

/// The bare call blocks the stream filter entered, as byte ranges of the
/// reply, and where the text being scanned starts in it. `offset` is `None`
/// once the text is no longer a slice of the reply.
#[derive(Clone, Copy, Default)]
pub(super) struct BareSpans<'s> {
    spans: &'s [Range<usize>],
    offset: Option<usize>,
}

impl<'s> BareSpans<'s> {
    /// The blocks of the reply that the text to scan is.
    pub(super) fn new(spans: &'s [Range<usize>]) -> Self {
        Self {
            spans,
            offset: Some(0),
        }
    }

    /// The text now starts `n` bytes further into the reply.
    fn advance(&mut self, n: usize) {
        self.offset = self.offset.map(|offset| offset + n);
    }

    /// The first block that opens at or after `from` and before `before`, as
    /// `(open, end)` offsets of the text, dropping the blocks before `from`.
    fn block_before(&mut self, from: usize, before: usize) -> Option<(usize, usize)> {
        let offset = self.offset?;
        while self
            .spans
            .first()
            .is_some_and(|span| span.start < offset + from)
        {
            self.spans = &self.spans[1..];
        }
        let span = self.spans.first()?;
        (span.start < offset + before).then(|| (span.start - offset, span.end - offset))
    }
}

impl<'s> CallBlocks<'s> {
    fn new(bare: BareSpans<'s>) -> Self {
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
        Self { openers, bare }
    }

    /// The end of the first call block of `text` that opens at or after
    /// `from` and before `before`. Each opener is searched forward only, so
    /// a scan whose positions only grow reads the text once per opener.
    fn block_before(&mut self, text: &str, from: usize, before: usize) -> Option<usize> {
        let bare = self.bare.block_before(from, before);
        let opener = self
            .openers
            .iter_mut()
            .filter_map(|(next, end)| {
                let at = next.at_or_after(text, from)?;
                (at < before).then_some((at, next.needle(), *end))
            })
            .min_by_key(|&(at, _, _)| at);
        let (at, open, end) = match (opener, bare) {
            (Some(opener), Some((open, _))) if opener.0 < open => opener,
            (_, Some((open, end))) => return Some(end.max(open + 1)),
            (Some(opener), None) => opener,
            (None, None) => return None,
        };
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

/// Where the first `close` of `text` outside a tool-call block
/// ([`CallBlocks`], with the `bare` blocks the stream filter entered)
/// starts. A request whose prompt did not prime a thinking block starts the
/// stream filter in content, which enters a call block wherever it opens,
/// so a close inside one is call text there (#4044).
pub(super) fn first_close_outside_calls(
    text: &str,
    close: &str,
    bare: BareSpans<'_>,
) -> Option<usize> {
    let mut blocks = CallBlocks::new(bare);
    let mut pos = 0;
    // A found close is kept while the scan skips the call blocks before it,
    // so many blocks ahead of it do not rescan the text for it once each.
    let mut next: Option<usize> = None;
    loop {
        let at = match next {
            Some(at) if at >= pos => at,
            _ => pos + text[pos..].find(close)?,
        };
        next = Some(at);
        match blocks.block_before(text, pos, at) {
            Some(end) => pos = end,
            None => return Some(at),
        }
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
/// When `primed` is false the prompt opened no block, and a bare close
/// inside a tool-call block is call text, as on the stream
/// ([`first_close_outside_calls`], #4044); a primed reply's reasoning can
/// mention an unclosed call opener, so there the first close counts
/// wherever it is. A reply that primed no block and holds a call block has
/// its lone closes stripped as markers instead ([`lone_close_ends_block`]).
///
/// `bare` are the bare call blocks the stream filter entered in `text`
/// ([`BareSpans`]); inside one a thinking marker is call text too (#4044).
///
/// A balanced block is removed only when its open marker is in content: an
/// open marker inside a tool-call block ([`CallBlocks`]) is call text, as on
/// the stream, while call markup inside a thinking block is reasoning. The
/// newlines right after a removed block's close are removed with it, as the
/// stream filter trims them (#4040). An unclosed block removes the rest of
/// the text.
pub(super) fn strip_thinking_with(
    text: &str,
    seam: Option<char>,
    primed: bool,
    mut bare: BareSpans<'_>,
) -> String {
    let lone_close_ends_block = lone_close_ends_block(text, primed, bare);
    let cut = if lone_close_ends_block {
        primed_block_end(text, primed, bare)
    } else {
        0
    };
    let mut result = text[cut..].to_string();
    bare.advance(cut);
    for &(open, close) in &THINKING_MARKER_PAIRS {
        // A lone close the stream strips as a marker goes in the same pass,
        // while the bare spans still map onto the text (#4067). Inkling's
        // close also ends its call and answer messages, which the content
        // cleanup handles.
        let lone = !lone_close_ends_block && open != "<|content_thinking|>";
        if !result.contains(open) && !(lone && result.contains(close)) {
            continue;
        }
        let mut blocks = CallBlocks::new(bare);
        let mut out = String::with_capacity(result.len());
        // `out.trim_end().len()`, kept as `out` grows ([`needs_thinking_seam`]).
        let mut visible_end = 0;
        // `result[copied..]` is not in `out` yet; the next markers are
        // searched from `pos`. A found marker is kept while the scan skips
        // the call blocks before it, so many blocks ahead of one marker do
        // not rescan the text between them for it once per block.
        let (mut copied, mut pos) = (0, 0);
        let (mut next_open, mut next_close) = (None, None);
        loop {
            let open_at = next_at(&result, open, pos, &mut next_open);
            let close_at = if lone {
                next_at(&result, close, pos, &mut next_close)
            } else {
                None
            };
            let (at, is_open) = match (open_at, close_at) {
                (Some(o), Some(c)) if c < o => (c, false),
                (Some(o), _) => (o, true),
                (None, Some(c)) => (c, false),
                (None, None) => break,
            };
            if let Some(end) = blocks.block_before(&result, pos, at) {
                pos = end;
                continue;
            }
            push_tracked(&mut out, &mut visible_end, &result[copied..at]);
            if is_open {
                let Some(rel_close) = result[at..].find(close) else {
                    copied = result.len();
                    break;
                };
                let after = at + rel_close + close.len();
                let rest = &result[after..];
                let newlines = rest.len() - rest.trim_start_matches(['\n', '\r']).len();
                (copied, pos) = (after + newlines, after + newlines);
            } else {
                // The stream keeps the text on both sides of a lone close.
                (copied, pos) = (at + close.len(), at + close.len());
            }
            if let Some(seam) = seam
                && needs_thinking_seam(&out, visible_end)
            {
                push_tracked(&mut out, &mut visible_end, seam.encode_utf8(&mut [0; 4]));
            }
        }
        out.push_str(&result[copied..]);
        // A removed block shifts the text: the spans no longer map onto it.
        if out.len() != result.len() {
            bare.offset = None;
        }
        result = out;
    }
    result
}

/// Where the text after a block the prompt opened starts: past each
/// family's first close marker that has no open marker of its family before
/// it, taken in [`THINKING_MARKER_PAIRS`] order, each from what the previous
/// one left. `0` when there is no such close. A close inside a call block
/// counts only when `primed`.
fn primed_block_end(text: &str, primed: bool, mut bare: BareSpans<'_>) -> usize {
    let mut cut = 0;
    for &(open, close) in &THINKING_MARKER_PAIRS {
        let rest = &text[cut..];
        let bare_close = if primed {
            rest.find(close)
        } else {
            first_close_outside_calls(rest, close, bare)
        };
        if let Some(close_pos) = bare_close
            && !rest[..close_pos].contains(open)
            && (open != "<|content_thinking|>" || has_inkling_primed_boundary(rest))
        {
            cut += close_pos + close.len();
            bare.advance(close_pos + close.len());
        }
    }
    cut
}

/// Whether the call parser cuts `text`, a reply whose prompt primed no
/// thinking block, at a lone close: the reply holds no call block and has a
/// close marker with no open before it ([`strip_thinking_with`]). The
/// non-streamed content applies its lone-close exception to the same
/// replies (`reply_content::final_reply`), so the content and the calls
/// read the reply the same way. `tools` are the request's tools when it
/// parses tool calls, for the bare call blocks the stream filter enters.
pub(super) fn cuts_at_lone_close(text: &str, tools: Option<&[Tool]>) -> bool {
    let spans = bare_call_spans(
        text,
        tools,
        false,
        crate::server::qwen4_output_markers::has_qwen4_tool_call_provenance(),
    );
    cuts_at_lone_close_in(text, &spans)
}

/// [`cuts_at_lone_close`] with the bare call blocks already known: `spans`
/// are what [`bare_call_spans`] gives `text` unprimed, which the walk that
/// produced the reply's content has recorded (`reply_content::ReplyWalk`).
pub(super) fn cuts_at_lone_close_in(text: &str, spans: &[std::ops::Range<usize>]) -> bool {
    let bare = BareSpans::new(spans);
    lone_close_ends_block(text, false, bare) && primed_block_end(text, false, bare) > 0
}

/// The next `needle` of `text` at or after `pos`, searched again only once
/// the scan has moved past the cached one (`cache`, `Some(None)` when there
/// is none left), so each needle is read forward once.
pub(super) fn next_at(
    text: &str,
    needle: &str,
    pos: usize,
    cache: &mut Option<Option<usize>>,
) -> Option<usize> {
    if cache.is_none_or(|found| found.is_some_and(|at| at < pos)) {
        *cache = Some(text[pos..].find(needle).map(|rel| pos + rel));
    }
    cache.flatten()
}

/// Whether a close marker with no open before it ends a block the prompt
/// opened, which removes the text before it.
///
/// Always on a primed reply. On a reply whose prompt primed no block, the
/// stream filter starts in content and strips such a close as a marker,
/// keeping the text around it (#4067). The final parse does the same once
/// the reply holds a tool-call block; a reply without one keeps the older
/// reading of a lone close as the end of a block the prompt opened, for
/// callers that do not know the prompt's state.
pub(super) fn lone_close_ends_block(text: &str, primed: bool, bare: BareSpans<'_>) -> bool {
    primed
        || CallBlocks::new(bare)
            .block_before(text, 0, text.len())
            .is_none()
}

/// Where the `</think>` that ends a block the prompt opened starts, as
/// [`strip_thinking_with`] cuts the reply at it: the first close with no
/// `<think>` before it, outside call blocks unless `primed`, and only while
/// [`lone_close_ends_block`] holds. The routes' raw reasoning fallback reads
/// the reasoning up to it, so the two cannot disagree (#4067).
///
/// `tools` are the request's tools when it parses tool calls: the bare call
/// blocks the stream filter enters for them count as call blocks, as in the
/// final parse, so a bare block the parse rejects (an undeclared name) does
/// not turn its markup into reasoning (#4072).
///
/// `spans` are those blocks when the caller holds them: the ones the parse's
/// walk of `text` recorded (`parser::parse_tool_reply_with_spans`, #4144).
/// With `None` the reply is replayed for them.
pub(crate) fn lone_think_close_with_spans(
    text: &str,
    primed: bool,
    tools: Option<&[Tool]>,
    spans: Option<&[std::ops::Range<usize>]>,
) -> Option<usize> {
    let (open, close) = THINKING_MARKER_PAIRS[0];
    // A primed reply ends at its first close wherever it is, so it needs no
    // spans (and its replay would record none).
    let replayed;
    let spans = match spans {
        _ if primed => &[][..],
        Some(spans) => spans,
        None => {
            replayed = bare_call_spans(
                text,
                tools,
                false,
                crate::server::qwen4_output_markers::has_qwen4_tool_call_provenance(),
            );
            &replayed[..]
        }
    };
    let bare = BareSpans::new(spans);
    if !lone_close_ends_block(text, primed, bare) {
        return None;
    }
    let at = if primed {
        text.find(close)
    } else {
        first_close_outside_calls(text, close, bare)
    }?;
    (!text[..at].contains(open)).then_some(at)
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
        assert_eq!(
            strip_thinking_with(call, None, true, BareSpans::default()),
            call
        );
        let text = format!("<think>r</think>{call}<think>s</think>t");
        assert_eq!(
            strip_thinking_with(&text, None, true, BareSpans::default()),
            format!("{call}t")
        );
        // Call markup inside a thinking block is reasoning.
        let text = "<think>see <tool_call>{}</tool_call></think>\nA";
        assert_eq!(
            strip_thinking_with(text, None, true, BareSpans::default()),
            "A"
        );
        let list =
            r#"<|tool_call|>[{"name": "f", "arguments": {"a": "<think>"}}] <think>r</think>B"#;
        assert_eq!(
            strip_thinking_with(list, None, true, BareSpans::default()),
            r#"<|tool_call|>[{"name": "f", "arguments": {"a": "<think>"}}] B"#
        );
    }

    #[test]
    fn newlines_after_a_close_go_with_the_block() {
        assert_eq!(
            strip_thinking_with(
                "Q\n<think>r</think>\n\r\nA",
                None,
                true,
                BareSpans::default()
            ),
            "Q\nA"
        );
        assert_eq!(
            strip_thinking_with("Q <think>r</think> \nA", None, true, BareSpans::default()),
            "Q  \nA"
        );
    }

    #[test]
    fn many_call_blocks_before_one_marker_are_skipped_once() {
        // Each block used to restart the search for the one `<think>` after
        // them all, which read the text once per block.
        let calls = "<tool_call>x</tool_call>".repeat(40_000);
        let text = format!("{calls}<think>a</think>");
        assert_eq!(
            strip_thinking_with(&text, None, true, BareSpans::default()),
            calls
        );
        let calls = "<|python_tag|>{}".repeat(40_000);
        let text = format!("{calls}<think>a</think>");
        assert_eq!(
            strip_thinking_with(&text, None, true, BareSpans::default()),
            calls
        );
    }

    #[test]
    fn a_close_inside_a_call_block_ends_no_reasoning_unless_primed() {
        let call = r#"<tool_call>{"name": "f", "arguments": {"a": "</think>U"}}</tool_call>"#;
        let none = BareSpans::default();
        // Not primed: the close is argument text, so there is none outside.
        assert_eq!(first_close_outside_calls(call, "</think>", none), None);
        assert_eq!(strip_thinking_with(call, None, false, none), call);
        // A close after the call is outside it. In a reply that holds a call
        // it is a stripped marker, as on the stream, before or after the
        // call (#4067); without a call it still ends a block the prompt
        // opened.
        let text = format!("{call}x</think>A");
        assert_eq!(
            first_close_outside_calls(&text, "</think>", none),
            Some(call.len() + 1)
        );
        assert_eq!(
            strip_thinking_with(&text, None, false, none),
            format!("{call}xA")
        );
        assert_eq!(
            strip_thinking_with(&format!("r</think>{call}"), None, false, none),
            format!("r{call}")
        );
        assert_eq!(strip_thinking_with("r</think>A", None, false, none), "A");
        // Primed: the first close ends the reasoning wherever it is.
        assert_eq!(
            strip_thinking_with(call, None, true, none),
            "U\"}}</tool_call>"
        );
        // No close at all.
        assert_eq!(first_close_outside_calls("plain", "</think>", none), None);
    }

    #[test]
    fn a_close_inside_a_bare_span_is_call_text() {
        let text = "A <function=f><parameter=a></think>U</parameter></function> B";
        let open = text.find("<function").unwrap();
        let end = text.find(" B").unwrap();
        let spans = vec![Range { start: open, end }];
        let bare = BareSpans::new(&spans);
        assert_eq!(first_close_outside_calls(text, "</think>", bare), None);
        assert_eq!(strip_thinking_with(text, None, false, bare), text);
        // Without the span, the close is a lone close and strips the prefix.
        assert_eq!(
            strip_thinking_with(text, None, false, BareSpans::default()),
            "U</parameter></function> B"
        );
        // A thinking block inside the span is call text too.
        let text = "<function=f><think>x</think></function>";
        let spans = vec![Range {
            start: 0,
            end: text.len(),
        }];
        assert_eq!(
            strip_thinking_with(text, None, false, BareSpans::new(&spans)),
            text
        );
    }
}
