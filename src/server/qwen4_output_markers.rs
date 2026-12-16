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

//! Qwen4 thinking and tool-call markers on the output side (#3796, #3933).
//!
//! A Qwen4 model asked to repeat `<think>`, `</think>` or `<tool_call>` writes
//! the marker with ordinary vocabulary pieces (` <`, `think`, `>`), not with
//! its control token. The reference's `parse_assistant_response_ids` splits a
//! reply on control-token ids, so those pieces stay text. The server's
//! reasoning and tool-call parsers match marker text, so before this module a
//! spelled `<think>` vanished from the reasoning, a spelled `</think>` ended
//! it, and a quoted `<tool_call>{...}</tool_call>` became a real call.
//!
//! Two mechanisms carry the token-id provenance to those parsers, both fed by
//! the same rule (a marker is structural only when its control token produced
//! it):
//!
//! - Streaming: [`ThinkControls::feed`] passes each token's piece to the
//!   [`StreamFilter`] through `feed` when the token is a control id and
//!   through `feed_literal` otherwise.
//! - Non-streaming: the whole reply is shaped by text parsers that are shared
//!   with every other family, so [`literal_mask::LiteralThinkMask`] rewrites
//!   each spelled marker into a form no parser matches before shaping and
//!   removes the rewrite from every output afterwards.
//!
//! The tool-call half covers `<tool_call>` / `</tool_call>` when both are
//! single tokens of the loaded vocabulary (248058 / 248059 on the released
//! checkpoints); with tool-call provenance a `<function=` header outside a
//! real `<tool_call>` block is text too, and so is every other family's call
//! grammar (`[TOOL_CALLS]`, `<|python_tag|>`, bare JSON, pythonic lists, ...),
//! which the parser, the stream filter and the incremental streamer stop
//! recognizing for such a reply. The stream filter's Harmony header scanner
//! skips a `<|channel|>` spelled in literal text for the same reason, so a
//! streamed body keeps what the non-streamed body keeps; Muse headers, ATEM
//! tags and the Inkling message opener are masked in the non-streamed parse
//! and skipped by the stream filter, so both keep them verbatim (#3951).
//! Otherwise, and for requests that
//! fall back to marker matching (see [`stream_controls`], router frames
//! without ids, token events without an id), tool-call markers keep their
//! text matching. `<|im_end|>` arrives as text pieces too (it is never cut:
//! no parser treats it as a delimiter), and a real `<|im_end|>` is the EOS
//! that stops generation.

#[cfg(test)]
use std::cell::Cell;
use std::ops::Range;

use crate::server::tool_calls::parser::THINKING_MARKER_PAIRS;
use crate::server::tool_calls::stream_filter::{
    FilterOutput, StreamFilter, chat_thinking_delimiters,
};
use crate::tokenizer::{MlxcelTokenizer, ThinkingMarkers};

#[path = "qwen4_literal_mask.rs"]
mod literal_mask;
#[cfg(test)]
pub(crate) use literal_mask::{LiteralThinkMask, free_private_use_char};
pub(crate) use literal_mask::{
    ReplayProvenance, ShapingText, has_qwen4_parse_provenance, has_qwen4_tool_call_provenance,
    replay_provenance, unmask_xml_param,
};

/// The two Qwen-style thinking markers.
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
/// The two Qwen-style tool-call markers.
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
/// The Qwen3-Coder call header the Qwen4 template writes inside a call.
const FUNCTION_OPEN: &str = "<function=";
/// Header and call markup of other families (Muse and Harmony `<|message|>`,
/// Inkling `<|message_model|>`, ATEM tags) that no Qwen4 control produces, so
/// a reply with tool-call provenance can only spell it (#3951). The
/// non-streamed parse masks these and the stream filter skips them in
/// literal text, so both paths keep them verbatim.
const FOREIGN_HEADER_SPELLINGS: &[&str] =
    &["<|message|>", "<|message_model|>", "<atem:", "</atem:"];

/// The single-token control ids of a Qwen4 model: `<think>` / `</think>`,
/// and `<tool_call>` / `</tool_call>` when the vocabulary has both.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ThinkControls {
    open: i32,
    close: i32,
    tool_calls: Option<(i32, i32)>,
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
            tool_calls: None,
        })
    }

    /// Add the `<tool_call>` / `</tool_call>` control ids. Either id missing
    /// (the delimiter is not a single token) or colliding with another
    /// control leaves the tool-call markers on text matching.
    pub(crate) fn with_tool_call_ids(mut self, open: Option<u32>, close: Option<u32>) -> Self {
        let id = |id: Option<u32>| id.and_then(|id| i32::try_from(id).ok());
        self.tool_calls = match (id(open), id(close)) {
            (Some(open), Some(close))
                if open != close
                    && ![self.open, self.close]
                        .iter()
                        .any(|&t| t == open || t == close) =>
            {
                Some((open, close))
            }
            _ => None,
        };
        self
    }

    /// [`Self::for_model`] with the tool-call control ids `tokenizer`
    /// resolves for the exact `<tool_call>` / `</tool_call>` spellings.
    pub(crate) fn for_tokenizer(
        qwen4: bool,
        markers: &ThinkingMarkers,
        tokenizer: &MlxcelTokenizer,
    ) -> Option<Self> {
        Self::for_model(qwen4, markers).map(|controls| {
            controls.with_tool_call_ids(
                tokenizer.token_to_id(TOOL_CALL_OPEN),
                tokenizer.token_to_id(TOOL_CALL_CLOSE),
            )
        })
    }

    /// The controls for the server's loaded model: a Qwen4 checkpoint is one
    /// with the Qwen4 data-segment encoder attached, which is decided from
    /// `crate::tokenizer::is_qwen4_model_type`.
    pub(crate) fn for_state(state: &crate::server::AppState) -> Option<Self> {
        Self::for_tokenizer(
            state.chat_template.qwen4_segments().is_some(),
            &state.thinking_markers,
            &state.tokenizer,
        )
    }

    /// Whether `<tool_call>` / `</tool_call>` follow token provenance too.
    pub(crate) fn covers_tool_calls(&self) -> bool {
        self.tool_calls.is_some()
    }

    /// The marker text `id` decodes to, when it is one of the controls.
    fn marker(&self, id: i32) -> Option<&'static str> {
        if id == self.open {
            Some(THINK_OPEN)
        } else if id == self.close {
            Some(THINK_CLOSE)
        } else {
            match self.tool_calls {
                Some((open, _)) if id == open => Some(TOOL_CALL_OPEN),
                Some((_, close)) if id == close => Some(TOOL_CALL_CLOSE),
                _ => None,
            }
        }
    }

    /// The marker texts the controls produce.
    fn markers(&self) -> &'static [&'static str] {
        if self.tool_calls.is_some() {
            &[THINK_OPEN, THINK_CLOSE, TOOL_CALL_OPEN, TOOL_CALL_CLOSE]
        } else {
            &[THINK_OPEN, THINK_CLOSE]
        }
    }

    /// Every spelling a reply can write as text that the controls turn into
    /// literal text: the thinking spellings, plus the tool-call markers and
    /// the call header when tool calls follow provenance.
    fn spellings(&self) -> impl Iterator<Item = &'static str> {
        let (tool_calls, headers): (&[&str], &[&str]) = if self.tool_calls.is_some() {
            (
                &[TOOL_CALL_OPEN, TOOL_CALL_CLOSE, FUNCTION_OPEN],
                FOREIGN_HEADER_SPELLINGS,
            )
        } else {
            (&[], &[])
        };
        thinking_spellings()
            .chain(tool_calls.iter().copied())
            .chain(headers.iter().copied())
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
        filter.set_literal_tool_calls(self.tool_calls.is_some());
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
        parser.set_literal_tool_calls(self.tool_calls.is_some());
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

/// The controls to use for one request, streamed or not, or `None` to keep
/// plain marker matching. The constraint below is the stream's, and the
/// non-streamed routes apply the same rule so a request reads its markers
/// the same way on both paths (#4084).
///
/// A stop string that contains `<` or `>` can make the stop matcher hold a
/// control marker's text (its head, or a tail such as `k>`) back and release
/// it with a later, ordinary token's id, which would turn a real `</think>`
/// into text. Every held part of a marker either starts at its `<` or ends at
/// its `>`, so such a request keeps today's marker matching.
///
/// The same holds for the tool-call markers, which both contain `<`: such a
/// request keeps text matching for `<tool_call>` / `</tool_call>` too.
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
    let control_spellings = controls.markers();
    let markers = text.match_indices('<').filter_map(|(start, _)| {
        let tail = &text[start..];
        control_spellings
            .iter()
            .copied()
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
        // A `<function=` header is masked by position against the ranges
        // found here, which every control marker in the text already
        // verified, and no control produces another family's header, so
        // neither needs a decode.
        && !controls
            .spellings()
            .filter(|marker| {
                !control_spellings.contains(marker)
                    && *marker != FUNCTION_OPEN
                    && !FOREIGN_HEADER_SPELLINGS.contains(marker)
            })
            .any(|marker| text.contains(marker)))
    .then_some(ranges)
}

// Tests live beside the Qwen4 chat-segment tests, whose synthetic
// tokenizers they share: `qwen4_chat_segments::output_marker_tests`.

#[cfg(test)]
#[path = "qwen4_tool_call_marker_tests.rs"]
mod tool_call_marker_tests;
