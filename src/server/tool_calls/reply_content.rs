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

//! Non-streamed reply content, produced by the stream filter (#4082).
//!
//! A streamed reply's `content` and `reasoning_content` are what
//! [`StreamFilter`] emits for the tokens it is fed. The non-streamed routes
//! used to build the same two texts with separate code (the parser's
//! per-format content, the structural cleanup, per-route shaping), and the
//! two implementations drifted. Here a complete reply is replayed through a
//! filter configured from the same inputs the streaming route uses
//! ([`ReplyFilterConfig`]), so the two paths agree by construction. Tool
//! calls still come from the parser.
//!
//! Every tool-call format streams its content through [`StreamFilter`]: the
//! format-specific streaming code (Harmony headers, Muse/ATEM channels,
//! Inkling messages, Granite lists, DSML blocks, bare `<function=` blocks,
//! the lead-JSON hold) lives inside the filter and its submodules, and the
//! incremental call streamer emits call deltas only. So one replay covers
//! all of them.
//!
//! A reply is walked once per request ([`ReplyWalk`], #4085): the same pass
//! feeds the filter and, for a request with tools, the call streamer whose
//! calls bind the final parse (`stream_commit`, #4084), and it records the
//! bare call blocks the call parser asks the filter for.
//!
//! Used by: tool_calls::parser (`parse_tool_calls*` content,
//! `clean_structural_tokens*`), routes/chat, routes/responses,
//! routes/anthropic, router_front (through `chat::shape_plain_chat_reply`),
//! and the streaming routes for their filter construction.

use std::ops::Range;

use super::incremental::IncrementalToolCallStreamer;
use super::stream_filter::StreamFilter;
use super::thinking;
use crate::server::qwen4_output_markers::{ReplayProvenance, replay_provenance};
use crate::server::types::request::Tool;

/// What a route configures its stream filter with.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ReplyFilterConfig<'a> {
    /// The request's tools when it parses tool calls
    /// (`tool_calls::should_parse_tool_calls`), `None` otherwise.
    pub(crate) tools: Option<&'a [Tool]>,
    /// The prompt primed an open thinking block.
    pub(crate) primed_open_thinking: bool,
    /// The tokenizer defines GLM-4.1V-Thinking's `<answer>` wrapper
    /// (`tool_calls::answer_wrapper_enabled`).
    pub(crate) answer_wrapper: bool,
    /// The reply continues an assistant prefill with visible text
    /// (`PreparedChatRequest::continues_content`): content has already
    /// started, so the whitespace in front of the reply's first visible text
    /// is content on both paths (`"Hello"` continued by `" world"`).
    pub(crate) content_started: bool,
    /// The function a named `tool_choice` selects. The streaming routes
    /// stream only its calls, so only those can bind the final parse to the
    /// calls a stream sent (`stream_commit`, #4084).
    pub(crate) specific_function: Option<&'a str>,
}

impl<'a> ReplyFilterConfig<'a> {
    pub(crate) fn new(tools: Option<&'a [Tool]>, primed_open_thinking: bool) -> Self {
        Self {
            tools,
            primed_open_thinking,
            answer_wrapper: false,
            content_started: false,
            specific_function: None,
        }
    }

    /// Bind the final parse only to the calls of the function a named
    /// `tool_choice` selects (see [`Self::specific_function`]).
    #[must_use]
    pub(crate) fn with_specific_function(mut self, specific_function: Option<&'a str>) -> Self {
        self.specific_function = specific_function;
        self
    }

    #[must_use]
    pub(crate) fn with_answer_wrapper(mut self, answer_wrapper: bool) -> Self {
        self.answer_wrapper = answer_wrapper;
        self
    }

    /// Continue content an assistant prefill started (see
    /// [`Self::content_started`]).
    #[must_use]
    pub(crate) fn with_content_started(mut self, content_started: bool) -> Self {
        self.content_started = content_started;
        self
    }

    /// The filter a streaming route feeds its tokens to, and the one a
    /// non-streamed reply is replayed through.
    pub(crate) fn stream_filter(&self) -> StreamFilter {
        if self.primed_open_thinking {
            StreamFilter::new_primed_open_thinking()
        } else {
            StreamFilter::new()
        }
        .with_answer_wrapper(self.answer_wrapper)
        .with_bare_function_calls(self.tools)
        .with_content_started(self.content_started)
    }
}

/// The two channels the stream filter gives a complete reply.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct FilteredReply {
    /// Concatenated `delta.content`.
    pub(crate) content: String,
    /// Concatenated `delta.reasoning_content`, `None` when there is none.
    pub(crate) reasoning: Option<String>,
}

/// Replay chunk size, in bytes. The filter drains a long fragment in bounded
/// slices itself; bounded feeds also keep each scan's buffer near what a
/// token-by-token stream gives it.
const REPLAY_CHUNK_BYTES: usize = 128;

fn absorb(out: super::stream_filter::FilterOutput, content: &mut String, reasoning: &mut String) {
    if let Some(text) = out.content {
        content.push_str(&text);
    }
    if let Some(text) = out.reasoning {
        reasoning.push_str(&text);
    }
}

/// Feed `text` in bounded chunks cut on character boundaries.
fn feed_chunked(
    filter: &mut StreamFilter,
    text: &str,
    literal: bool,
    content: &mut String,
    reasoning: &mut String,
) {
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + REPLAY_CHUNK_BYTES).min(text.len());
        while !text.is_char_boundary(end) {
            end += 1;
        }
        let out = if literal {
            filter.feed_literal(&text[start..end])
        } else {
            filter.feed(&text[start..end])
        };
        absorb(out, content, reasoning);
        start = end;
    }
}

/// One piece of a reply, as the streaming routes feed it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Piece {
    /// A reply without control-id provenance: all of it.
    Plain,
    /// Text ordinary tokens produced, in a reply with provenance.
    Literal,
    /// A marker a control token produced.
    Control,
}

/// Visit `text` once, in the pieces the streaming routes feed. Inside a
/// Qwen4 parse scope (`ShapingText::parse_scope`) the reply carries
/// control-id provenance: `text` is the masked reply, and the pieces are the
/// unmasked one's, the way `ThinkControls::feed` feeds its tokens: literal
/// outside the ranges a control token produced.
fn for_each_piece(
    text: &str,
    provenance: Option<&ReplayProvenance>,
    mut visit: impl FnMut(&str, Piece),
) {
    let Some(provenance) = provenance else {
        visit(text, Piece::Plain);
        return;
    };
    // The control ranges index the unmasked reply.
    let raw = match provenance.mark {
        Some(mark) if text.contains(mark) => std::borrow::Cow::Owned(text.replace(mark, "")),
        _ => std::borrow::Cow::Borrowed(text),
    };
    let mut pos = 0;
    for range in provenance.controls.iter() {
        let (start, end) = (range.start.max(pos), range.end.min(raw.len()));
        if start >= end || !raw.is_char_boundary(start) || !raw.is_char_boundary(end) {
            continue;
        }
        visit(&raw[pos..start], Piece::Literal);
        visit(&raw[start..end], Piece::Control);
        pos = end;
    }
    visit(&raw[pos..], Piece::Literal);
}

#[cfg(test)]
thread_local! {
    /// Whole-reply walks this thread has run ([`count_walk`]).
    static WALKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count one walk of a whole reply through the stream filter, the call
/// streamer, or both at once. Tests assert a request walks its reply once
/// (#4085); a release build counts nothing.
pub(super) fn count_walk() {
    #[cfg(test)]
    WALKS.set(WALKS.get() + 1);
}

/// The walks `run` made on this thread.
#[cfg(test)]
pub(crate) fn walks_during<T>(run: impl FnOnce() -> T) -> (T, usize) {
    let before = WALKS.get();
    let out = run();
    (out, WALKS.get() - before)
}

/// One walk of a complete reply (#4085), feeding in the same pass the stream
/// filter, for the content and reasoning a streaming client receives, and
/// the incremental call streamer, for the calls it receives
/// (`stream_commit`, #4084). Each is fed exactly as its streaming route
/// feeds it and then flushed, so a request that needs both reads its reply
/// once.
pub(super) struct ReplyWalk {
    /// What the filter emitted; empty when the walk ran no filter.
    reply: FilteredReply,
    /// The filter stripped a lone close in content
    /// ([`StreamFilter::stripped_lone_close`]).
    stripped_lone_close: bool,
    /// The bare call blocks the filter entered, when it was the filter
    /// `stream_filter::bare_call_spans` builds, fed the way that function
    /// feeds it: no provenance, no `<answer>` wrapper, no started content.
    bare_spans: Option<Vec<Range<usize>>>,
    streamer: Option<IncrementalToolCallStreamer>,
}

impl ReplyWalk {
    /// Walk `text` through the filter `config` builds, and through a call
    /// streamer too when `bind_calls` is set and the request has tools.
    pub(super) fn new(text: &str, config: &ReplyFilterConfig<'_>, bind_calls: bool) -> Self {
        Self::run(text, Some(config.stream_filter()), config, bind_calls)
    }

    /// Walk `text` for a parse whose content nobody reads: the call
    /// streamer alone, plus the filter only when the parse needs the bare
    /// call blocks it enters (`with_bare_spans`). That filter is the one
    /// `stream_filter::bare_call_spans` builds, so its spans are usable
    /// whatever else `config` sets.
    pub(super) fn calls_only(
        text: &str,
        config: &ReplyFilterConfig<'_>,
        with_bare_spans: bool,
    ) -> Self {
        let spans_config = ReplyFilterConfig::new(config.tools, config.primed_open_thinking);
        // Under provenance the walk feeds the unmasked reply, whose offsets
        // are not the parse's: the parse then asks for the spans itself.
        let filter = (with_bare_spans && replay_provenance().is_none())
            .then(|| spans_config.stream_filter());
        Self::run(text, filter, &spans_config, true)
    }

    fn run(
        text: &str,
        mut filter: Option<StreamFilter>,
        config: &ReplyFilterConfig<'_>,
        bind_calls: bool,
    ) -> Self {
        let mut streamer = config.tools.filter(|_| bind_calls).map(|tools| {
            IncrementalToolCallStreamer::new(tools, None, config.primed_open_thinking)
        });
        if filter.is_none() && streamer.is_none() {
            return Self {
                reply: FilteredReply::default(),
                stripped_lone_close: false,
                bare_spans: None,
                streamer: None,
            };
        }
        count_walk();
        let provenance = replay_provenance();
        let spans_usable = filter.is_some()
            && config.tools.is_some()
            && provenance.is_none()
            && !config.answer_wrapper
            && !config.content_started;
        // A reply without both a bare opener and a thinking marker has no
        // block the parse or the lone-close check reads, so its spans are
        // not kept: recording them would hold one range per bare block the
        // separate replays never built.
        let records_spans = spans_usable
            && super::parser::needs_bare_call_spans(
                text,
                config.tools,
                crate::server::qwen4_output_markers::has_qwen4_tool_call_provenance(),
            );
        if let Some(filter) = filter.as_mut() {
            if records_spans {
                filter.record_bare_spans();
            }
            if let Some(provenance) = &provenance {
                filter.set_literal_tool_calls(provenance.tool_calls);
            }
        }
        if let (Some(streamer), Some(provenance)) = (streamer.as_mut(), &provenance) {
            streamer.set_literal_tool_calls(provenance.tool_calls);
        }
        let mut content = String::new();
        let mut reasoning = String::new();
        for_each_piece(text, provenance.as_ref(), |piece, kind| {
            if let Some(filter) = filter.as_mut() {
                match kind {
                    Piece::Plain => {
                        feed_chunked(filter, piece, false, &mut content, &mut reasoning)
                    }
                    Piece::Literal => {
                        feed_chunked(filter, piece, true, &mut content, &mut reasoning)
                    }
                    Piece::Control => absorb(filter.feed(piece), &mut content, &mut reasoning),
                }
            }
            if let Some(streamer) = streamer.as_mut() {
                if kind == Piece::Literal {
                    streamer.feed_literal(piece);
                } else {
                    streamer.feed(piece);
                }
            }
        });
        let mut stripped_lone_close = false;
        let mut bare_spans = None;
        if let Some(filter) = filter.as_mut() {
            absorb(filter.flush(), &mut content, &mut reasoning);
            stripped_lone_close = filter.stripped_lone_close();
            bare_spans = if records_spans {
                Some(filter.take_bare_spans(text.len()))
            } else {
                spans_usable.then(Vec::new)
            };
        }
        Self {
            reply: FilteredReply {
                content,
                reasoning: Some(reasoning).filter(|r| !r.is_empty()),
            },
            stripped_lone_close,
            bare_spans,
            streamer,
        }
    }

    /// The bare call blocks the filter entered in the reply
    /// (`stream_filter::bare_call_spans`), `None` when this walk did not
    /// record them.
    pub(super) fn bare_spans(&self) -> Option<&[Range<usize>]> {
        self.bare_spans.as_deref()
    }

    /// The call streamer the reply was fed to, for a request with tools.
    pub(super) fn streamer(&self) -> Option<&IncrementalToolCallStreamer> {
        self.streamer.as_ref()
    }

    /// What a streaming client receives for the reply.
    #[cfg(test)]
    pub(super) fn into_filtered(self) -> FilteredReply {
        self.reply
    }

    /// What a non-streaming client receives for `raw`, the reply this walk
    /// read with `config`: see [`final_reply`].
    pub(super) fn into_final(self, raw: &str, config: &ReplyFilterConfig<'_>) -> FilteredReply {
        if config.primed_open_thinking || !self.stripped_lone_close {
            return self.reply;
        }
        let cuts = match &self.bare_spans {
            // The blocks `thinking::cuts_at_lone_close` would replay for.
            Some(spans) => {
                let needed = super::parser::needs_bare_call_spans(
                    raw,
                    config.tools,
                    crate::server::qwen4_output_markers::has_qwen4_tool_call_provenance(),
                );
                thinking::cuts_at_lone_close_in(raw, if needed { spans } else { &[] })
            }
            None => thinking::cuts_at_lone_close(raw, config.tools),
        };
        if !cuts {
            return self.reply;
        }
        let primed = ReplyFilterConfig {
            primed_open_thinking: true,
            ..*config
        };
        FilteredReply {
            content: Self::new(raw, &primed, false).reply.content,
            reasoning: self.reply.reasoning,
        }
    }
}

/// What a streaming client receives for `raw`: the content and reasoning of
/// the filter `config` builds, fed the whole reply. The routes read both
/// from the walk that gives their content ([`final_reply`], or the parse's);
/// the tests read them alone.
#[cfg(test)]
pub(crate) fn filtered_reply(raw: &str, config: &ReplyFilterConfig<'_>) -> FilteredReply {
    ReplyWalk::new(raw, config, false).into_filtered()
}

/// What a non-streaming client receives for `raw`: the stream's content and
/// reasoning, with the one documented exception below. Everything else is
/// the stream's, including the start of the content at its first visible
/// character (a SentencePiece `" Café"` is `"Café"`, with or without tools).
///
/// # The lone-close exception
///
/// A reply whose prompt primed no thinking block, that holds no tool-call
/// block, and has a close marker with no open marker before it
/// (`r</think>A`) keeps the older non-streamed reading: the close ends a
/// block the prompt opened, so the content is what follows it (`A`). The
/// stream cannot do that, because it has sent `r` as content before the
/// close arrives, and strips the close as a marker (`rA`). Kept by maintainer
/// decision (#4072, confirmed for #4082 on 2026-12-15) for callers that do
/// not report the prompt's primed state.
///
/// The content is still the filter's: when the replay stripped a lone close
/// in content and the call parser cuts the same reply there
/// ([`thinking::cuts_at_lone_close`]), the content is the replay of the
/// reply as a primed one, the only reply read a second time. The reasoning
/// stays the stream's.
pub(crate) fn final_reply(raw: &str, config: &ReplyFilterConfig<'_>) -> FilteredReply {
    ReplyWalk::new(raw, config, false).into_final(raw, config)
}

#[cfg(test)]
#[path = "reply_content_tests.rs"]
mod tests;
