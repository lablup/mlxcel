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

//! Qwen4 thinking markers on the output side (#3796).
//!
//! A Qwen4 model asked to repeat `<think>` or `</think>` writes the marker
//! with ordinary vocabulary pieces (` <`, `think`, `>`), not with its control
//! token. The reference's `parse_assistant_response_ids` splits a reply on
//! control-token ids, so those pieces stay text. The server's reasoning and
//! tool-call parsers match marker text, so before this module a spelled
//! `<think>` vanished from the reasoning and a spelled `</think>` ended it.
//!
//! Two mechanisms carry the token-id provenance to those parsers, both fed by
//! the same rule (a marker is structural only when its control token produced
//! it):
//!
//! - Streaming: [`ThinkControls::feed`] passes each token's piece to the
//!   [`StreamFilter`] through `feed` when the token is a thinking control id
//!   and through `feed_literal` otherwise.
//! - Non-streaming: the whole reply is shaped by text parsers that are shared
//!   with every other family, so [`LiteralThinkMask`] rewrites each spelled
//!   marker into a form no parser matches before shaping and removes the
//!   rewrite from every output afterwards.
//!
//! Only thinking markers are covered. `<|im_end|>` arrives as text pieces too
//! (it is never cut: no parser treats it as a delimiter), and a real
//! `<|im_end|>` is the EOS that stops generation. Tool-call markers keep their
//! text matching.

use std::borrow::Cow;
use std::cell::Cell;
use std::marker::PhantomData;
use std::ops::Range;

use crate::server::tool_calls::parser::THINKING_MARKER_PAIRS;
use crate::server::tool_calls::stream_filter::{
    FilterOutput, StreamFilter, chat_thinking_delimiters,
};
use crate::server::tool_calls::types::ToolCallParseResult;
use crate::server::tool_calls::{INKLING_END_MESSAGE, inkling_invoke_end_offsets};
use crate::tokenizer::{MlxcelTokenizer, ThinkingMarkers};

/// The two Qwen-style thinking markers.
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// The single-token `<think>` / `</think>` control ids of a Qwen4 model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ThinkControls {
    open: i32,
    close: i32,
}

impl ThinkControls {
    /// The controls when the loaded model is a Qwen4 one whose thinking
    /// markers are the single control tokens `<think>` / `</think>`; `None`
    /// for every other model, which keeps marker-text matching.
    pub(crate) fn for_model(qwen4: bool, markers: &ThinkingMarkers) -> Option<Self> {
        if !qwen4
            || markers.think_start.as_deref() != Some(THINK_OPEN)
            || markers.think_end.as_deref() != Some(THINK_CLOSE)
        {
            return None;
        }
        let single = |ids: Option<&Vec<u32>>| match ids.map(Vec::as_slice) {
            Some(&[id]) => i32::try_from(id).ok(),
            _ => None,
        };
        Some(Self {
            open: single(markers.think_start_tokens.as_ref())?,
            close: single(markers.think_end_tokens.as_ref())?,
        })
    }

    /// The controls for the server's loaded model: a Qwen4 checkpoint is one
    /// with the Qwen4 data-segment encoder attached, which is decided from
    /// `crate::tokenizer::is_qwen4_model_type`.
    pub(crate) fn for_state(state: &crate::server::AppState) -> Option<Self> {
        Self::for_model(
            state.chat_template.qwen4_segments().is_some(),
            &state.thinking_markers,
        )
    }

    /// The marker text `id` decodes to, when it is one of the controls.
    fn marker(&self, id: i32) -> Option<&'static str> {
        if id == self.open {
            Some(THINK_OPEN)
        } else if id == self.close {
            Some(THINK_CLOSE)
        } else {
            None
        }
    }

    /// Feed one token event's `piece` to `filter` with its provenance: text
    /// from ordinary pieces is literal, and only the marker a control token
    /// produced can switch channel.
    ///
    /// `token_id` is the token that released `piece`. A detokenizer that held
    /// incomplete bytes releases them with the next token, so a control
    /// token's piece can carry literal text in front of its marker; that
    /// prefix stays literal. Stays one `feed` call per event, so logprob
    /// positions are unchanged.
    pub(crate) fn feed(
        &self,
        filter: &mut StreamFilter,
        piece: &str,
        token_id: Option<i32>,
    ) -> FilterOutput {
        let Some(id) = token_id else {
            return filter.feed(piece);
        };
        match self.marker(id) {
            Some(marker) => {
                let literal = piece.strip_suffix(marker).map_or(0, str::len);
                filter.feed_with_literal_prefix(piece, literal)
            }
            None => filter.feed_literal(piece),
        }
    }
}

impl ThinkControls {
    /// Feed a token's tool-call text using the same control suffix rule as the stream filter.
    pub(crate) fn feed_streamer(
        &self,
        parser: &mut crate::server::tool_calls::incremental::IncrementalToolCallStreamer,
        piece: &str,
        token_id: Option<i32>,
    ) -> Vec<crate::server::tool_calls::incremental::ToolCallStreamEvent> {
        let Some(id) = token_id else {
            return parser.feed(piece);
        };
        match self.marker(id) {
            Some(marker) => {
                let literal = piece.strip_suffix(marker).map_or(0, str::len);
                parser.feed_with_literal_prefix(piece, literal)
            }
            None => parser.feed_literal(piece),
        }
    }
}

impl ThinkControls {
    /// Bytes where marker matching remains enabled in the accumulated reply.
    /// A known control contributes only its marker suffix; a legacy token
    /// event with no ID keeps text matching for delimiters starting in it.
    /// Empty hold-back events never own a delimiter.
    pub(crate) fn marker_range(
        &self,
        piece: &str,
        token_id: Option<i32>,
        offset: usize,
    ) -> Option<Range<usize>> {
        let Some(id) = token_id else {
            return (!piece.is_empty()).then_some(offset..offset + piece.len());
        };
        let marker = self.marker(id)?;
        piece
            .ends_with(marker)
            .then(|| offset + piece.len() - marker.len()..offset + piece.len())
    }
}

/// Keep sorted, coalesced spans where thinking delimiters may act. In
/// particular, a legacy worker sending only text needs a single span.
pub(crate) fn append_structural_range(ranges: &mut Vec<Range<usize>>, range: Range<usize>) {
    if let Some(last) = ranges.last_mut().filter(|last| last.end == range.start) {
        last.end = range.end;
    } else {
        ranges.push(range);
    }
}

/// The controls to use for one request's stream, or `None` to keep plain
/// marker matching.
///
/// A stop string that contains `<` or `>` can make the stop matcher hold a
/// control marker's text (its head, or a tail such as `k>`) back and release
/// it with a later, ordinary token's id, which would turn a real `</think>`
/// into text. Every held part of a marker either starts at its `<` or ends at
/// its `>`, so such a request keeps today's marker matching.
///
/// A stop string that spells a whole thinking marker (`[THINK]` or
/// `◁think▷` in a longer stop) can make the matcher hold that spelling to
/// the end of the stream. The end-of-stream flush carries no token id, and a
/// piece without an id keeps marker matching, so the stream would open or
/// close a block on text the non-streamed parse keeps literal. Such a request
/// keeps marker matching too.
pub(crate) fn stream_controls(
    controls: Option<&ThinkControls>,
    stop_sequences: Option<&[String]>,
) -> Option<ThinkControls> {
    let stop_may_hold_a_marker = stop_sequences.is_some_and(|stops| {
        stops.iter().any(|stop| {
            stop.contains(['<', '>']) || thinking_spellings().any(|marker| stop.contains(marker))
        })
    });
    if stop_may_hold_a_marker {
        return None;
    }
    controls.cloned()
}

/// Feed `piece` through `controls` when present, else plainly.
pub(crate) fn feed_with_provenance(
    controls: Option<&ThinkControls>,
    filter: &mut StreamFilter,
    piece: &str,
    token_id: Option<i32>,
) -> FilterOutput {
    match controls {
        Some(controls) => controls.feed(filter, piece, token_id),
        None => filter.feed(piece),
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static CONTROL_RUN_DECODES: Cell<usize> = const { Cell::new(0) };
}

fn decoded_run_len(tokenizer: &MlxcelTokenizer, ids: &[i32]) -> Option<usize> {
    if ids.is_empty() {
        return Some(0);
    }
    let ids: Vec<u32> = ids
        .iter()
        .map(|&id| u32::try_from(id).unwrap_or_default())
        .collect();
    #[cfg(test)]
    CONTROL_RUN_DECODES.set(CONTROL_RUN_DECODES.get() + 1);
    Some(tokenizer.decode(&ids, false).ok()?.len())
}

fn thinking_spellings() -> impl Iterator<Item = &'static str> {
    THINKING_MARKER_PAIRS
        .into_iter()
        .flat_map(|(open, close)| [open, close])
        .chain(chat_thinking_delimiters())
}

/// Byte ranges of `text` produced by a thinking control id in `ids`, the
/// generated ids `text` was decoded from.
///
/// Decodes the runs between control ids and checks that each control's
/// marker sits where the decoded runs place it. `None` when the ids and the
/// text disagree (a control the text does not show where expected), so the
/// caller keeps marker matching instead of demoting a real marker to text. A
/// control past the end of `text` (a stop string truncated the reply) is
/// dropped.
pub(crate) fn control_marker_ranges(
    controls: &ThinkControls,
    tokenizer: &MlxcelTokenizer,
    ids: &[i32],
    text: &str,
) -> Option<Vec<Range<usize>>> {
    let mut ranges = Vec::new();
    let mut offset = 0usize;
    let mut run_start = 0usize;
    for (index, &id) in ids.iter().enumerate() {
        let Some(marker) = controls.marker(id) else {
            continue;
        };
        offset += decoded_run_len(tokenizer, &ids[run_start..index])?;
        run_start = index + 1;
        if offset >= text.len() {
            return Some(ranges);
        }
        let remaining = text.get(offset..)?;
        if !remaining.starts_with(marker) {
            return marker.starts_with(remaining).then_some(ranges);
        }
        ranges.push(offset..offset + marker.len());
        offset += marker.len();
    }
    (offset + decoded_run_len(tokenizer, &ids[run_start..])? >= text.len()).then_some(ranges)
}

/// Locate controls without decoding when no generated marker needs masking.
/// If a marker needs masking, decoding must first check that the ids cover it.
fn exact_control_ranges(
    controls: &ThinkControls,
    ids: &[i32],
    text: &str,
) -> Option<Vec<Range<usize>>> {
    let mut control_markers = ids.iter().filter_map(|&id| controls.marker(id));
    let mut ranges = Vec::new();
    let markers = text.match_indices('<').filter_map(|(start, _)| {
        let tail = &text[start..];
        [THINK_OPEN, THINK_CLOSE]
            .into_iter()
            .find(|marker| tail.starts_with(marker))
            .map(|marker| (start, marker))
    });
    for (start, marker) in markers {
        if control_markers.next() != Some(marker) {
            return None;
        }
        ranges.push(start..start + marker.len());
    }
    (!ranges.is_empty()
        && control_markers.next().is_none()
        && !thinking_spellings()
            .filter(|&marker| marker != THINK_OPEN && marker != THINK_CLOSE)
            .any(|marker| text.contains(marker)))
    .then_some(ranges)
}

/// The first Basic Multilingual Plane private-use character that neither
/// occurs in `text` nor is spelled there as a `\uXXXX` JSON escape.
///
/// The escape matters because tool-call parsers re-serialize arguments with
/// `serde_json`, which turns a spelled `\ue000` into the raw character; a
/// mark equal to it would then be deleted from the arguments by the unmask.
/// One pass over `text` records every candidate in use, so the search does
/// not rescan the reply per candidate.
pub(crate) fn free_private_use_char(text: &str) -> Option<char> {
    const FIRST: u32 = 0xE000;
    const LAST: u32 = 0xF8FF;
    let mut used = vec![false; (LAST - FIRST + 1) as usize];
    let mut mark_used = |code: u32| {
        if (FIRST..=LAST).contains(&code) {
            used[(code - FIRST) as usize] = true;
        }
    };
    for c in text.chars() {
        mark_used(c as u32);
    }
    for (pos, _) in text.match_indices("\\u") {
        if let Some(code) = text
            .get(pos + 2..pos + 6)
            .and_then(|hex| u32::from_str_radix(hex, 16).ok())
        {
            mark_used(code);
        }
    }
    (FIRST..=LAST)
        .find(|code| !used[(code - FIRST) as usize])
        .and_then(char::from_u32)
}

/// A reversible rewrite of the thinking markers a reply spells in text.
///
/// Each spelled marker gets `mark` inserted after its first character, so
/// no text parser matches it, while the markers control tokens produced are
/// left alone. `mark` is a private-use character absent from the reply, so
/// removing every `mark` from an output restores exactly the reply's text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LiteralThinkMask {
    mark: char,
}

impl LiteralThinkMask {
    /// Mask the markers `text` spells outside `controls` (the ranges control
    /// ids produced). `None` when `text` spells no marker, so the caller
    /// shapes `text` unchanged, or when no private-use character is free.
    pub(crate) fn mask(text: &str, controls: &[Range<usize>]) -> Option<(Self, String)> {
        if matches!(controls, [all] if all.start == 0 && all.end == text.len()) {
            return None;
        }
        // This spelling also terminates Inkling invokes. Keep only the ends
        // recognized as part of framed invokes by the tool-call parser.
        let inkling_ends = if text.contains(INKLING_END_MESSAGE) {
            inkling_invoke_end_offsets(text)
        } else {
            Vec::new()
        };
        let mut literal: Vec<usize> = thinking_spellings()
            .flat_map(|marker| text.match_indices(marker))
            .filter(|(pos, marker)| {
                let index = controls.partition_point(|range| range.end <= *pos);
                !controls.get(index).is_some_and(|range| range.contains(pos))
                    && (*marker != INKLING_END_MESSAGE || inkling_ends.binary_search(pos).is_err())
            })
            .map(|(pos, marker)| pos + marker.chars().next().expect("nonempty marker").len_utf8())
            .collect();
        if literal.is_empty() {
            return None;
        }
        literal.sort_unstable();
        literal.dedup();
        let mark = free_private_use_char(text)?;
        let mut masked = String::with_capacity(text.len() + literal.len() * mark.len_utf8());
        let mut from = 0;
        for pos in literal {
            masked.push_str(&text[from..pos]);
            masked.push(mark);
            from = pos;
        }
        masked.push_str(&text[from..]);
        Some((Self { mark }, masked))
    }

    /// `text` with every mark removed.
    pub(crate) fn unmask(&self, text: &str) -> String {
        text.replace(self.mark, "")
    }

    /// Unmask `text` in place.
    pub(crate) fn unmask_in_place(&self, text: &mut String) {
        if text.contains(self.mark) {
            *text = self.unmask(text);
        }
    }

    /// Unmask both channels of a shaped reply.
    pub(crate) fn unmask_shaped(&self, shaped: &mut crate::server::ShapedResponse) {
        self.unmask_in_place(&mut shaped.content);
        if let Some(reasoning) = shaped.reasoning_content.as_mut() {
            self.unmask_in_place(reasoning);
        }
    }

    /// Unmask every text a tool-call parse carries.
    pub(crate) fn unmask_parsed(&self, parsed: &mut ToolCallParseResult) {
        self.unmask_in_place(&mut parsed.content);
        if let Some(reasoning) = parsed.reasoning_content.as_mut() {
            self.unmask_in_place(reasoning);
        }
        for call in &mut parsed.tool_calls {
            self.unmask_in_place(&mut call.name);
            self.unmask_in_place(&mut call.arguments);
            if let Some(id) = call.id.as_mut() {
                self.unmask_in_place(id);
            }
        }
        for error in &mut parsed.errors {
            self.unmask_in_place(error);
        }
    }
}

thread_local! {
    static ACTIVE_PARSE: Cell<(Option<char>, bool)> = const { Cell::new((None, false)) };
}

struct ParseScope {
    previous: (Option<char>, bool),
    // The guard must restore the mark on the thread where it was installed.
    _thread: PhantomData<*mut ()>,
}

impl Drop for ParseScope {
    fn drop(&mut self) {
        ACTIVE_PARSE.set(self.previous);
    }
}

pub(crate) fn unmask_xml_param(raw: &str) -> Cow<'_, str> {
    match ACTIVE_PARSE.get().0 {
        Some(mark) if raw.contains(mark) => Cow::Owned(raw.replace(mark, "")),
        _ => Cow::Borrowed(raw),
    }
}

pub(crate) fn has_qwen4_parse_provenance() -> bool {
    ACTIVE_PARSE.get().1
}

/// The masked reply of a Qwen4 request, ready to shape.
///
/// `text` is the reply to hand to the shaping code: the masked form when the
/// reply spells a thinking marker in text, else the reply itself.
pub(crate) struct ShapingText<'a> {
    pub(crate) text: Cow<'a, str>,
    pub(crate) mask: Option<LiteralThinkMask>,
    has_provenance: bool,
}

impl<'a> ShapingText<'a> {
    /// Prepare `raw` for the text parsers. `raw[generated_from..]` is the
    /// text decoded from `ids`; anything before it (an echoed prefill) is
    /// text. Without controls (not Qwen4), or when `ids` cannot locate the
    /// controls in the generated text, `raw` is returned unchanged. A stop
    /// match may have cut off some of the decoded text, so use the decoded
    /// runs to locate the controls in that case.
    pub(crate) fn new(
        controls: Option<&ThinkControls>,
        tokenizer: &MlxcelTokenizer,
        ids: &[i32],
        raw: &'a str,
        generated_from: usize,
        stop_truncated: bool,
    ) -> Self {
        let ranges = controls
            .filter(|_| thinking_spellings().any(|marker| raw.contains(marker)))
            .and_then(|controls| {
                let generated = raw.get(generated_from..)?;
                if ids.is_empty() && !generated.is_empty() {
                    return None;
                }
                let exact = (!stop_truncated)
                    .then(|| exact_control_ranges(controls, ids, generated))
                    .flatten();
                let ranges = match exact {
                    Some(ranges) => ranges,
                    None => control_marker_ranges(controls, tokenizer, ids, generated)?,
                };
                Some(
                    ranges
                        .into_iter()
                        .map(|range| range.start + generated_from..range.end + generated_from)
                        .collect::<Vec<_>>(),
                )
            });
        Self::with_ranges(raw, ranges.as_deref())
    }

    /// Prepare `raw` whose control-produced marker ranges are already known
    /// (a streaming route recorded them while accumulating). Without
    /// controls, `raw` is returned unchanged.
    pub(crate) fn from_control_ranges(
        controls: Option<&ThinkControls>,
        raw: &'a str,
        ranges: &[Range<usize>],
    ) -> Self {
        Self::with_ranges(raw, controls.map(|_| ranges))
    }

    fn with_ranges(raw: &'a str, ranges: Option<&[Range<usize>]>) -> Self {
        let has_provenance = ranges.is_some();
        match ranges.and_then(|ranges| LiteralThinkMask::mask(raw, ranges)) {
            Some((mask, text)) => Self {
                text: Cow::Owned(text),
                mask: Some(mask),
                has_provenance,
            },
            None => Self {
                text: Cow::Borrowed(raw),
                mask: None,
                has_provenance,
            },
        }
    }

    /// Expose Qwen4 provenance and the argument mask during a synchronous parse.
    pub(crate) fn parse_scope(&self) -> impl Drop {
        ParseScope {
            previous: ACTIVE_PARSE.replace((self.mask.map(|mask| mask.mark), self.has_provenance)),
            _thread: PhantomData,
        }
    }

    /// Unmask a shaped reply, when a mask was applied.
    pub(crate) fn unmask_shaped(&self, shaped: &mut crate::server::ShapedResponse) {
        if let Some(mask) = &self.mask {
            mask.unmask_shaped(shaped);
        }
    }

    /// Unmask a tool-call parse, when a mask was applied.
    pub(crate) fn unmask_parsed(&self, parsed: &mut ToolCallParseResult) {
        if let Some(mask) = &self.mask {
            mask.unmask_parsed(parsed);
        }
    }

    /// Unmask `text` in place, when a mask was applied.
    pub(crate) fn unmask_in_place(&self, text: &mut String) {
        if let Some(mask) = &self.mask {
            mask.unmask_in_place(text);
        }
    }

    /// The offset in the unmasked reply of byte `offset` of [`Self::text`],
    /// for parsers that report positions (tool-call origins).
    pub(crate) fn raw_offset(&self, offset: usize) -> usize {
        match &self.mask {
            Some(mask) => {
                let end = offset.min(self.text.len());
                let marks = self
                    .text
                    .get(..end)
                    .map_or(0, |head| head.matches(mask.mark).count());
                offset - marks * mask.mark.len_utf8()
            }
            None => offset,
        }
    }
}

// Tests live beside the Qwen4 chat-segment tests, whose synthetic
// tokenizers they share: `qwen4_chat_segments::output_marker_tests`.
