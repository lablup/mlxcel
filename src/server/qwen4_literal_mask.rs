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

//! The non-streamed half of the Qwen4 output-marker provenance
//! (`super`): [`LiteralThinkMask`] rewrites every marker a reply spells in
//! text so no parser matches it, and [`ShapingText`] applies it around the
//! shared shaping code.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;

use super::{
    FOREIGN_HEADER_SPELLINGS, FUNCTION_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN, ThinkControls,
    control_marker_ranges, exact_control_ranges, thinking_spellings,
};
use crate::server::tool_calls::types::ToolCallParseResult;
use crate::server::tool_calls::{INKLING_END_MESSAGE, inkling_invoke_end_offsets};
use crate::tokenizer::MlxcelTokenizer;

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
    /// Mask the thinking markers `text` spells outside `controls` (the
    /// ranges control ids produced). `None` when `text` spells no marker, so
    /// the caller shapes `text` unchanged, or when no private-use character
    /// is free.
    #[cfg(test)]
    pub(crate) fn mask(text: &str, controls: &[Range<usize>]) -> Option<(Self, String)> {
        Self::mask_with(text, controls, false)
    }

    /// [`Self::mask`], also masking the tool-call markers `text` spells
    /// outside `controls` when `tool_calls` is set (#3933), together with
    /// every `<function=` header outside a structural `<tool_call>` block and
    /// every other family's header markup (`FOREIGN_HEADER_SPELLINGS`, #3951),
    /// which the shared parsers would otherwise strip or route.
    pub(crate) fn mask_with(
        text: &str,
        controls: &[Range<usize>],
        tool_calls: bool,
    ) -> Option<(Self, String)> {
        if matches!(controls, [all] if all.start == 0 && all.end == text.len()) {
            return None;
        }
        let structural = |pos: usize| {
            let index = controls.partition_point(|range| range.end <= pos);
            controls
                .get(index)
                .is_some_and(|range| range.contains(&pos))
        };
        // This spelling also terminates Inkling invokes. Keep only the ends
        // recognized as part of framed invokes by the tool-call parser. With
        // tool-call provenance no Inkling invoke is parsed, so every spelled
        // end is text.
        let inkling_ends = if !tool_calls && text.contains(INKLING_END_MESSAGE) {
            inkling_invoke_end_offsets(text)
        } else {
            Vec::new()
        };
        let (tool_markers, headers): (&[&str], &[&str]) = if tool_calls {
            (&[TOOL_CALL_OPEN, TOOL_CALL_CLOSE], FOREIGN_HEADER_SPELLINGS)
        } else {
            (&[], &[])
        };
        let mut literal: Vec<usize> = thinking_spellings()
            .chain(tool_markers.iter().copied())
            .chain(headers.iter().copied())
            .flat_map(|marker| text.match_indices(marker))
            .filter(|(pos, marker)| {
                !structural(*pos)
                    && (*marker != INKLING_END_MESSAGE || inkling_ends.binary_search(pos).is_err())
            })
            .map(|(pos, marker)| pos + marker.chars().next().expect("nonempty marker").len_utf8())
            .collect();
        if tool_calls && text.contains(FUNCTION_OPEN) {
            let blocks = structural_tool_blocks(text, &structural);
            literal.extend(
                text.match_indices(FUNCTION_OPEN)
                    .map(|(pos, _)| pos)
                    .filter(|&pos| {
                        // `blocks` is sorted and disjoint: one binary search
                        // per header keeps a many-call reply linear-log.
                        let index = blocks.partition_point(|block| block.end <= pos);
                        !structural(pos) && !blocks.get(index).is_some_and(|b| b.contains(&pos))
                    })
                    .map(|pos| pos + 1),
            );
        }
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

/// The byte ranges between each structural `<tool_call>` and the structural
/// `</tool_call>` that closes it (or the end of `text`).
fn structural_tool_blocks(text: &str, structural: &impl Fn(usize) -> bool) -> Vec<Range<usize>> {
    let mut delimiters: Vec<(usize, bool)> = text
        .match_indices(TOOL_CALL_OPEN)
        .map(|(pos, _)| (pos, true))
        .chain(
            text.match_indices(TOOL_CALL_CLOSE)
                .map(|(pos, _)| (pos, false)),
        )
        .filter(|&(pos, _)| structural(pos))
        .collect();
    delimiters.sort_unstable();
    let mut blocks = Vec::new();
    let mut open = None;
    for (pos, is_open) in delimiters {
        match (is_open, open) {
            (true, None) => open = Some(pos + TOOL_CALL_OPEN.len()),
            (false, Some(start)) => {
                blocks.push(start..pos);
                open = None;
            }
            _ => {}
        }
    }
    if let Some(start) = open {
        blocks.push(start..text.len());
    }
    blocks
}

/// The state of the Qwen4 parse running on this thread: the argument mask,
/// whether the reply carries control-id provenance, and whether that
/// provenance covers `<tool_call>` / `</tool_call>` too.
type ParseState = (Option<char>, bool, bool);

thread_local! {
    static ACTIVE_PARSE: Cell<ParseState> = const { Cell::new((None, false, false)) };
}

thread_local! {
    /// The control-produced marker ranges of the reply the running parse
    /// shapes, in offsets of the unmasked reply. `None` outside a parse scope
    /// and for a reply without control-id provenance.
    static ACTIVE_CONTROLS: RefCell<Option<Arc<[Range<usize>]>>> = const { RefCell::new(None) };
}

/// What the stream filter replay of a non-streamed reply needs to feed the
/// reply the way `ThinkControls::feed` feeds its tokens (#4082).
#[derive(Debug, Clone)]
pub(crate) struct ReplayProvenance {
    /// The mask character the shaped text carries, if a marker was masked.
    pub(crate) mark: Option<char>,
    /// The ranges of the unmasked reply a control token produced, sorted.
    pub(crate) controls: Arc<[Range<usize>]>,
    /// Whether `<tool_call>` / `</tool_call>` follow provenance too.
    pub(crate) tool_calls: bool,
}

/// The provenance of the Qwen4 reply the running parse shapes, `None` for
/// every other reply.
pub(crate) fn replay_provenance() -> Option<ReplayProvenance> {
    let (mark, has_provenance, tool_calls) = ACTIVE_PARSE.get();
    if !has_provenance {
        return None;
    }
    let controls = ACTIVE_CONTROLS.with_borrow(Clone::clone)?;
    Some(ReplayProvenance {
        mark,
        controls,
        tool_calls,
    })
}

struct ParseScope {
    previous: ParseState,
    previous_controls: Option<Arc<[Range<usize>]>>,
    // The guard must restore the mark on the thread where it was installed.
    _thread: PhantomData<*mut ()>,
}

impl Drop for ParseScope {
    fn drop(&mut self) {
        ACTIVE_PARSE.set(self.previous);
        ACTIVE_CONTROLS.set(self.previous_controls.take());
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

/// Whether the running parse is a Qwen4 reply whose tool-call delimiters
/// follow control-id provenance (#3933). Only a structural `<tool_call>`
/// block can then hold a call, so no other family's call grammar applies.
pub(crate) fn has_qwen4_tool_call_provenance() -> bool {
    ACTIVE_PARSE.get().2
}

/// The masked reply of a Qwen4 request, ready to shape.
///
/// `text` is the reply to hand to the shaping code: the masked form when the
/// reply spells a marker in text, else the reply itself.
pub(crate) struct ShapingText<'a> {
    pub(crate) text: Cow<'a, str>,
    pub(crate) mask: Option<LiteralThinkMask>,
    has_provenance: bool,
    tool_call_provenance: bool,
    /// The control-produced marker ranges of the unmasked reply, when it
    /// has provenance.
    controls: Option<Arc<[Range<usize>]>>,
}

impl<'a> ShapingText<'a> {
    /// Prepare `raw` for the text parsers. `raw[generated_from..]` is the
    /// text decoded from `ids`; anything before it (an echoed prefill) is
    /// text. Without controls (not Qwen4, or a request `stream_controls`
    /// leaves on marker matching), or when `ids` cannot locate the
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
        let ranges = controls.and_then(|controls| {
            let generated = raw.get(generated_from..)?;
            if ids.is_empty() && !generated.is_empty() {
                return None;
            }
            // A reply that spells no marker still has provenance: no
            // control produced anything in it, so every piece is literal
            // text, as `ThinkControls::feed` streams it. Without this a
            // bare-JSON or `[TOOL_CALLS]` reply was a call non-streamed and
            // text streamed (#4084).
            if !controls.spellings().any(|marker| raw.contains(marker)) {
                return Some(Vec::new());
            }
            {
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
            }
        });
        let tool_calls = controls.is_some_and(ThinkControls::covers_tool_calls);
        Self::with_ranges(raw, ranges.as_deref(), tool_calls)
    }

    /// Prepare `raw` whose control-produced marker ranges are already known
    /// (a streaming route recorded them while accumulating). Without
    /// controls, `raw` is returned unchanged.
    pub(crate) fn from_control_ranges(
        controls: Option<&ThinkControls>,
        raw: &'a str,
        ranges: &[Range<usize>],
    ) -> Self {
        let tool_calls = controls.is_some_and(ThinkControls::covers_tool_calls);
        Self::with_ranges(raw, controls.map(|_| ranges), tool_calls)
    }

    fn with_ranges(raw: &'a str, ranges: Option<&[Range<usize>]>, tool_calls: bool) -> Self {
        let has_provenance = ranges.is_some();
        let tool_call_provenance = has_provenance && tool_calls;
        let controls = ranges.map(Arc::from);
        match ranges.and_then(|ranges| LiteralThinkMask::mask_with(raw, ranges, tool_calls)) {
            Some((mask, text)) => Self {
                text: Cow::Owned(text),
                mask: Some(mask),
                has_provenance,
                tool_call_provenance,
                controls,
            },
            None => Self {
                text: Cow::Borrowed(raw),
                mask: None,
                has_provenance,
                tool_call_provenance,
                controls,
            },
        }
    }

    /// Expose Qwen4 provenance and the argument mask during a synchronous parse.
    pub(crate) fn parse_scope(&self) -> impl Drop {
        ParseScope {
            previous: ACTIVE_PARSE.replace((
                self.mask.map(|mask| mask.mark),
                self.has_provenance,
                self.tool_call_provenance,
            )),
            previous_controls: ACTIVE_CONTROLS.replace(self.controls.clone()),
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
