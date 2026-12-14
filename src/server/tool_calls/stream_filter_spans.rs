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

//! Where the stream filter entered bare call blocks (#4044).
//!
//! Whether a bare `<function=` or `<invoke name=` block is a call depends on
//! the declared tools, the decision window and the family the reply's first
//! call commits it to, which only the filter's in-order walk decides. Inside
//! a block it entered, a thinking marker is call text. The final parse asks
//! the filter for those blocks ([`bare_call_spans`]) instead of deciding
//! them again, so both paths keep the same `<think>` blocks in arguments.
//!
//! Used by: tool_calls::parser

use std::ops::Range;

use super::{DelimiterAction, FilterState, StreamFilter};
use crate::server::types::request::Tool;

/// Chunk size of the replay, as `routes::chat::collect_reasoning_chunked`
/// uses, so a reply packed with delimiters stays linear.
const REPLAY_CHUNK_BYTES: usize = 128;

/// The byte ranges of `raw` that a stream filter configured as the routes
/// configure it for a request with `tools` (primed or not) suppressed as bare
/// call blocks: from the opener through the block's end, or through the end
/// of the reply for a block that never closes.
pub(crate) fn bare_call_spans(raw: &str, tools: &[Tool], primed: bool) -> Vec<Range<usize>> {
    let filter = if primed {
        StreamFilter::new_primed_open_thinking()
    } else {
        StreamFilter::new()
    };
    let mut filter = filter.with_bare_function_calls(Some(tools));
    filter.bare_spans = Some(Vec::new());
    let mut start = 0;
    while start < raw.len() {
        let mut end = (start + REPLAY_CHUNK_BYTES).min(raw.len());
        while !raw.is_char_boundary(end) {
            end += 1;
        }
        filter.feed(&raw[start..end]);
        start = end;
    }
    filter.flush();
    let mut spans = filter.bare_spans.take().unwrap_or_default();
    if let Some(last) = spans.last_mut()
        && last.end == usize::MAX
    {
        last.end = raw.len();
    }
    spans
}

impl StreamFilter {
    /// Record a transition into or out of a bare call block, when spans are
    /// recorded. The `delim_len` bytes of the delimiter that made it have
    /// just been drained.
    pub(super) fn record_bare_span(
        &mut self,
        before: FilterState,
        action: DelimiterAction,
        delim_len: usize,
    ) {
        let at = self.fed_bytes - self.buffer.len();
        let Some(spans) = self.bare_spans.as_mut() else {
            return;
        };
        let open = spans.last().is_some_and(|span| span.end == usize::MAX);
        let enters = matches!(
            action,
            DelimiterAction::EnterBareFunction
                | DelimiterAction::EnterBareFunctionary
                | DelimiterAction::EnterMinimaxInvoke
        ) && before == FilterState::Content
            && self.state != FilterState::Content;
        if enters && !open {
            spans.push(at - delim_len..usize::MAX);
        } else if open
            && self.state == FilterState::Content
            && let Some(span) = spans.last_mut()
        {
            span.end = at;
        }
    }
}
