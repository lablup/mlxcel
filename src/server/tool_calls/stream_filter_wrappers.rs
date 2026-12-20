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

//! Granite `<response>` and MiniMax M2 markup on the stream (#3973).
//!
//! On a request that parses tool calls, the stream filter drops what the
//! final parse drops, decided by `tool_calls::wrapper_tags`:
//!
//! * A Granite `<response>` that wraps a JSON `<tool_call>`, or a
//!   `<|tool_call|>` list while one can own the reply (#4019), is stripped,
//!   and so is the next `</response>` in content. The `<response>` is held until
//!   `granite_wrapper` decides, which reads a bounded window. It counts only
//!   while Granite can still claim the reply: before any call, or after a
//!   first `<tool_call>` whose body Hermes parses.
//! * A bare `<invoke name=` or a `<minimax:tool_call>` block is suppressed
//!   while MiniMax M2 can own the reply: before any call, or after its own
//!   calls. After another family's first call both are text, as they are in
//!   that family's content.
//! * A block opened by `<tool_call>`, `<minimax:tool_call>` or a bare
//!   `<invoke name=` ends only at its own close, which is where its final
//!   parser ends it; another family's end marker inside it is suppressed.
//!
//! * The blocks the shared tagged-region scanner reads
//!   (`formats::tagged_calls_bounded`: `<tool_call>`, Gemma 4's
//!   `<|tool_call>`, function-calling Gemma's `<start_function_call>` and a
//!   bare Functionary v3.1 `<function=`) are counted as they are entered
//!   from content. That scanner reads no block whose opener comes once it
//!   holds `TAGGED_MAX_CALLS` calls plus errors, one per well-formed block,
//!   and drops the text from that opener on, so the opener past the cap
//!   suppresses the rest of the reply here too (#4147).
//!
//! Used by: tool_calls::stream_filter

use super::super::deepseek_v4::{DSML_BLOCKS, DSML_INVOKE_OPEN};
use super::super::formats::{MINICPM5_FN_CLOSE, MINICPM5_FN_OPEN, TAGGED_MAX_CALLS};
use super::super::wrapper_tags::{
    GRANITE_CLOSE, GRANITE_OPEN, INVOKE_CLOSE, INVOKE_OPEN, MINIMAX_BLOCK_CLOSE,
    MINIMAX_BLOCK_OPEN, WRAP_CLOSE, WRAP_OPEN, granite_wrapper_of,
};
use super::bare::{BareFamily, partial_tail};
use super::{DelimiterAction, FilterState, StreamFilter};

impl StreamFilter {
    /// Read the first `n` buffered bytes of a suppressed block for a DSML
    /// invoke, while a DeepSeek-V4 DSML block that opened before any call is
    /// undecided (#4040). The final parse gives the reply to DeepSeek-V4 only
    /// when the block holds a call, and strips an empty block from another
    /// owner's content, so the block claims the reply at its first invoke,
    /// and one that ends without an invoke leaves the decision to the next
    /// call. Holds at most a partial invoke marker between reads.
    pub(super) fn scan_dsml_block(&mut self, n: usize) {
        let Some(scan) = &mut self.dsml_scan else {
            return;
        };
        scan.push_str(&self.buffer[..n]);
        if scan.contains(DSML_INVOKE_OPEN) {
            self.dsml_scan = None;
            if self.bare_family.is_none() {
                self.bare_family = Some(BareFamily::Foreign);
            }
        } else {
            let keep = partial_tail(scan, DSML_INVOKE_OPEN);
            scan.drain(..scan.len() - keep);
        }
    }
}

/// Granite or MiniMax M2 markup found by [`StreamFilter::scan_wrapper_markup`].
pub(super) enum WrapperMarkup {
    /// `(pos, len, action)` of markup to act on now.
    Delimiter(usize, usize, DelimiterAction),
    /// A `<response>` at this byte offset that is still undecided.
    Pending(usize),
}

/// The only marker that ends the block the delimiter `marker` (matched with
/// `action`) opens, when its final parser closes it at one marker.
pub(super) fn block_close(marker: &str, action: DelimiterAction) -> Option<&'static str> {
    match action {
        DelimiterAction::EnterToolCall if marker == WRAP_OPEN => Some(WRAP_CLOSE),
        DelimiterAction::EnterToolCall if marker == MINIMAX_BLOCK_OPEN => Some(MINIMAX_BLOCK_CLOSE),
        DelimiterAction::EnterMinimaxInvoke => Some(INVOKE_CLOSE),
        // Either DSML block spelling ends at its own close (#4123).
        DelimiterAction::EnterToolCall => DSML_BLOCKS
            .iter()
            .find(|(open, _)| *open == marker)
            .map(|&(_, close)| close),
        DelimiterAction::EnterMiniCPM5Function => Some(MINICPM5_FN_CLOSE),
        _ => None,
    }
}

/// Openers of the call blocks `formats::tagged_calls_bounded` reads that
/// reach the filter as delimiter rows: Hermes and the Granite `<response>`
/// form, Gemma 4, and function-calling Gemma.
const TAGGED_OPENERS: [&str; 3] = [WRAP_OPEN, "<|tool_call>", "<start_function_call>"];

/// Whether the delimiter `marker`, matched with `action`, opens a call block
/// the shared tagged-region scanner reads: a [`TAGGED_OPENERS`] row or a
/// bare Functionary v3.1 opener.
pub(super) fn opens_tagged_block(marker: &str, action: DelimiterAction) -> bool {
    match action {
        DelimiterAction::EnterToolCall => TAGGED_OPENERS.contains(&marker),
        DelimiterAction::EnterBareFunctionary => true,
        _ => false,
    }
}

impl StreamFilter {
    /// Turn the opener of a tagged call block past `TAGGED_MAX_CALLS` into
    /// the action that suppresses the rest of the reply, where the final
    /// parse stops reading (#4147). `found` is a delimiter about to be acted
    /// on. Only a request that parses tool calls has a final parse to
    /// agree with, and only a block opened from content is counted.
    pub(super) fn cap_tagged_block(
        &self,
        found: (usize, usize, DelimiterAction),
    ) -> (usize, usize, DelimiterAction) {
        let (pos, len, action) = found;
        if self.counts_tagged_blocks()
            && self.tagged_blocks >= TAGGED_MAX_CALLS
            && self.state == FilterState::Content
            && self.reasoning_tool.is_none()
            && opens_tagged_block(&self.buffer[pos..pos + len], action)
        {
            return (pos, len, DelimiterAction::EnterBareCapped);
        }
        found
    }

    /// Whether the tagged-block cap applies to this reply: only on a request
    /// that parses tool calls, and not in a reply Qwen3-Coder, MiniMax M2 or
    /// MiniCPM5 owns. Those parsers do not read `<tool_call>` blocks through
    /// `formats::tagged_calls_bounded` and cap their own calls, so a
    /// `<tool_call>` there is not counted and the prose after their cap stays
    /// as before (#4147).
    pub(super) fn counts_tagged_blocks(&self) -> bool {
        self.bare_function_calls
            && !matches!(
                self.bare_family,
                Some(BareFamily::Qwen3Coder | BareFamily::MinimaxM2 | BareFamily::MiniCPM5)
            )
    }

    /// Whether wrapper markup can act at the current position.
    fn wrapper_scan_active(&self) -> bool {
        self.bare_function_calls
            && !self.literal_tool_calls
            && !self.bare_capped
            && !self.harmony_active
            && self.state == FilterState::Content
            && self.reasoning_tool.is_none()
    }

    /// Granite can still claim the reply: no call yet, a first
    /// `<tool_call>` whose body Hermes parses, or a first Granite
    /// `<|tool_call|>` list (#4019).
    fn granite_can_claim(&self) -> bool {
        match self.bare_family {
            None => true,
            Some(BareFamily::Foreign) => self.bare_by_wrapper || self.granite_list_first,
            Some(_) => false,
        }
    }

    /// A `<response>` can wrap a `<|tool_call|>` list: no call yet, or the
    /// list owns the reply (#4019). After a first `<tool_call>` the final
    /// parse reads the text without the lists, so only a JSON `<tool_call>`
    /// makes a wrapper there.
    fn granite_lists_qualify(&self) -> bool {
        self.bare_family.is_none() || self.granite_list_first
    }

    /// A `<response>` can wrap a `<tool_call>` block: not once a Granite
    /// list owns the reply, whose final parse keeps such a wrapper as text
    /// (#4019).
    fn granite_blocks_qualify(&self) -> bool {
        !(self.granite_list_first && !self.bare_by_wrapper)
    }

    /// MiniMax M2 can still own the reply: no call yet, or its own calls.
    /// A first call of another family, bare or wrapped in `<tool_call>`,
    /// keeps the reply on both paths, so a later invoke is text (#3973).
    fn invoke_is_call(&self) -> bool {
        matches!(self.bare_family, None | Some(BareFamily::MinimaxM2))
    }

    /// MiniCPM5 can still own the reply: no call yet, or its own calls.
    fn minicpm_is_call(&self) -> bool {
        matches!(self.bare_family, None | Some(BareFamily::MiniCPM5))
    }

    /// Whether `delim` is a `<minimax:tool_call>` or a stray
    /// `</minimax:tool_call>` that is text here: another family owns the
    /// reply, whose content keeps both as the final parse does, the way a
    /// later invoke stays text. A close inside an M2 block still ends it.
    pub(super) fn minimax_block_is_text(&self, delim: &str) -> bool {
        (delim == MINIMAX_BLOCK_OPEN || delim == MINIMAX_BLOCK_CLOSE)
            && self.wrapper_scan_active()
            && !self.invoke_is_call()
    }

    /// The first wrapper markup in the buffer that acts, or the first
    /// `<response>` still undecided, whichever comes first. Each `<response>`
    /// is decided on a bounded window.
    pub(super) fn scan_wrapper_markup(&self, end_of_stream: bool) -> Option<WrapperMarkup> {
        if !self.wrapper_scan_active() {
            return None;
        }
        let buf = self.buffer.as_str();
        let mut best: Option<(usize, WrapperMarkup)> = None;
        let mut consider = |pos: usize, markup: WrapperMarkup| {
            if best.as_ref().is_none_or(|(at, _)| pos < *at) {
                best = Some((pos, markup));
            }
        };
        if self.granite_can_claim() {
            let mut from = 0;
            while let Some(rel) = buf[from..].find(GRANITE_OPEN) {
                let pos = from + rel;
                let lists = self.granite_lists_qualify();
                let rest = &buf[pos + GRANITE_OPEN.len()..];
                match granite_wrapper_of(rest, end_of_stream, self.granite_blocks_qualify(), lists)
                {
                    Some(true) => {
                        let action = DelimiterAction::EnterGraniteWrapper;
                        consider(
                            pos,
                            WrapperMarkup::Delimiter(pos, GRANITE_OPEN.len(), action),
                        );
                        break;
                    }
                    Some(false) => from = pos + 1,
                    None => {
                        consider(pos, WrapperMarkup::Pending(pos));
                        break;
                    }
                }
            }
        }
        if self.granite_open
            && let Some(pos) = buf.find(GRANITE_CLOSE)
        {
            let action = DelimiterAction::ExitGraniteWrapper;
            consider(
                pos,
                WrapperMarkup::Delimiter(pos, GRANITE_CLOSE.len(), action),
            );
        }
        if self.invoke_is_call()
            && let Some(pos) = buf.find(INVOKE_OPEN)
        {
            let action = DelimiterAction::EnterMinimaxInvoke;
            consider(
                pos,
                WrapperMarkup::Delimiter(pos, INVOKE_OPEN.len(), action),
            );
        }
        if self.minicpm_is_call()
            && let Some(pos) = buf.find(MINICPM5_FN_OPEN)
        {
            let action = DelimiterAction::EnterMiniCPM5Function;
            consider(
                pos,
                WrapperMarkup::Delimiter(pos, MINICPM5_FN_OPEN.len(), action),
            );
        }
        best.map(|(_, markup)| markup)
    }

    /// Bytes at the front of the buffer that are safe to drain while wrapper
    /// rules hold text back, or `None` when they hold nothing: a partial
    /// close of a block that ends at one marker, or an undecided
    /// `<response>`.
    pub(super) fn wrapper_safe_emit_length(&self) -> Option<usize> {
        let buf = self.buffer.as_str();
        if self.state == FilterState::ToolCall
            && let Some(close) = self.tool_call_close
        {
            let mut held = partial_tail(buf, close);
            if close == MINICPM5_FN_CLOSE {
                held = held.max(partial_tail(buf, "<![CDATA["));
            }
            return Some(buf.len() - held);
        }
        match self.scan_wrapper_markup(false)? {
            WrapperMarkup::Pending(pos) | WrapperMarkup::Delimiter(pos, _, _) => Some(pos),
        }
    }

    /// Whether `suffix` (a tail of the buffer) could still grow into wrapper
    /// markup that acts here.
    pub(super) fn is_partial_wrapper_marker(&self, suffix: &str) -> bool {
        if !self.wrapper_scan_active() {
            return false;
        }
        let partial = |marker: &str| suffix.len() < marker.len() && marker.starts_with(suffix);
        (self.granite_can_claim() && partial(GRANITE_OPEN))
            || (self.granite_open && partial(GRANITE_CLOSE))
            || (self.invoke_is_call() && partial(INVOKE_OPEN))
            || (self.minicpm_is_call() && partial(MINICPM5_FN_OPEN))
    }
}
