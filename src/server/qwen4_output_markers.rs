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

use std::ops::Range;

use crate::server::tool_calls::stream_filter::{FilterOutput, StreamFilter};
use crate::server::tool_calls::types::ToolCallParseResult;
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
        match token_id.and_then(|id| self.marker(id)) {
            Some(marker) => {
                let literal = piece.strip_suffix(marker).map_or(0, str::len);
                filter.feed_with_literal_prefix(piece, literal)
            }
            None => filter.feed_literal(piece),
        }
    }
}

impl ThinkControls {
    /// The byte range of the marker in `piece` that a control token produced,
    /// with `piece` appended to text of length `offset`. Streaming routes
    /// that also accumulate the reply record these ranges for the final
    /// tool-call parse ([`ShapingText::from_control_ranges`]).
    pub(crate) fn marker_range(
        &self,
        piece: &str,
        token_id: Option<i32>,
        offset: usize,
    ) -> Option<Range<usize>> {
        let marker = self.marker(token_id?)?;
        piece
            .ends_with(marker)
            .then(|| offset + piece.len() - marker.len()..offset + piece.len())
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
pub(crate) fn stream_controls(
    controls: Option<&ThinkControls>,
    stop_sequences: Option<&[String]>,
) -> Option<ThinkControls> {
    let stop_may_hold_a_marker =
        stop_sequences.is_some_and(|stops| stops.iter().any(|stop| stop.contains(['<', '>'])));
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
        let run: Vec<u32> = ids[run_start..index]
            .iter()
            .map(|&id| u32::try_from(id).unwrap_or_default())
            .collect();
        offset += tokenizer.decode(&run, false).ok()?.len();
        run_start = index + 1;
        if offset >= text.len() {
            return Some(ranges);
        }
        if !text.get(offset..)?.starts_with(marker) {
            return None;
        }
        ranges.push(offset..offset + marker.len());
        offset += marker.len();
    }
    Some(ranges)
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
/// Each spelled `<think>` / `</think>` gets `mark` inserted after its `<`, so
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
        let mut literal: Vec<usize> = [THINK_OPEN, THINK_CLOSE]
            .iter()
            .flat_map(|marker| text.match_indices(marker).map(|(pos, _)| pos))
            .filter(|pos| !controls.iter().any(|range| range.start == *pos))
            .collect();
        if literal.is_empty() {
            return None;
        }
        literal.sort_unstable();
        let mark = free_private_use_char(text)?;
        let mut masked = String::with_capacity(text.len() + literal.len() * mark.len_utf8());
        let mut from = 0;
        for pos in literal {
            // Every marker starts with `<`, one byte.
            masked.push_str(&text[from..=pos]);
            masked.push(mark);
            from = pos + 1;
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
        }
        for error in &mut parsed.errors {
            self.unmask_in_place(error);
        }
    }
}

/// The masked reply of a Qwen4 request, ready to shape.
///
/// `text` is the reply to hand to the shaping code: the masked form when the
/// reply spells a thinking marker in text, else the reply itself.
pub(crate) struct ShapingText<'a> {
    pub(crate) text: std::borrow::Cow<'a, str>,
    pub(crate) mask: Option<LiteralThinkMask>,
}

impl<'a> ShapingText<'a> {
    /// Prepare `raw` for the text parsers. `raw[generated_from..]` is the
    /// text decoded from `ids`; anything before it (an echoed prefill) is
    /// text. Without controls (not Qwen4), or when `ids` cannot locate the
    /// controls in the generated text, `raw` is returned unchanged.
    pub(crate) fn new(
        controls: Option<&ThinkControls>,
        tokenizer: &MlxcelTokenizer,
        ids: &[i32],
        raw: &'a str,
        generated_from: usize,
    ) -> Self {
        // Nothing to mask unless the reply spells a marker; skip decoding the
        // control runs for the common reply that spells none.
        let spells_a_marker = raw.contains(THINK_OPEN) || raw.contains(THINK_CLOSE);
        let masked = controls
            .filter(|_| spells_a_marker)
            .and_then(|controls| {
                let generated = raw.get(generated_from..)?;
                let ranges = control_marker_ranges(controls, tokenizer, ids, generated)?;
                Some(
                    ranges
                        .into_iter()
                        .map(|range| range.start + generated_from..range.end + generated_from)
                        .collect::<Vec<_>>(),
                )
            })
            .and_then(|ranges| LiteralThinkMask::mask(raw, &ranges));
        match masked {
            Some((mask, text)) => Self {
                text: std::borrow::Cow::Owned(text),
                mask: Some(mask),
            },
            None => Self {
                text: std::borrow::Cow::Borrowed(raw),
                mask: None,
            },
        }
    }

    /// Prepare `raw` whose control-produced marker ranges are already known
    /// (a streaming route recorded them while accumulating). Without
    /// controls, `raw` is returned unchanged.
    pub(crate) fn from_control_ranges(
        controls: Option<&ThinkControls>,
        raw: &'a str,
        ranges: &[Range<usize>],
    ) -> Self {
        match controls.and_then(|_| LiteralThinkMask::mask(raw, ranges)) {
            Some((mask, text)) => Self {
                text: std::borrow::Cow::Owned(text),
                mask: Some(mask),
            },
            None => Self {
                text: std::borrow::Cow::Borrowed(raw),
                mask: None,
            },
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
