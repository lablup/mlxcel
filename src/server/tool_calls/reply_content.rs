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
//! Used by: tool_calls::parser (`parse_tool_calls*` content,
//! `clean_structural_tokens*`), routes/chat, routes/responses,
//! routes/anthropic, router_front (through `chat::shape_plain_chat_reply`),
//! and the streaming routes for their filter construction.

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

/// Replay `text` through the filter `config` builds: feed, then the flush
/// the streaming routes use. Also reports whether the filter stripped a lone
/// close in content ([`StreamFilter::stripped_lone_close`]).
///
/// Inside a Qwen4 parse scope (`ShapingText::parse_scope`) the reply carries
/// control-id provenance: `text` is the masked reply, and the replay feeds
/// the unmasked one the way `ThinkControls::feed` feeds its tokens, literal
/// outside the ranges a control token produced.
fn replay(text: &str, config: &ReplyFilterConfig<'_>) -> (FilteredReply, bool) {
    let mut filter = config.stream_filter();
    let mut content = String::new();
    let mut reasoning = String::new();
    match replay_provenance() {
        None => feed_chunked(&mut filter, text, false, &mut content, &mut reasoning),
        Some(provenance) => {
            replay_with_provenance(&mut filter, text, &provenance, &mut content, &mut reasoning)
        }
    }
    absorb(filter.flush(), &mut content, &mut reasoning);
    let reply = FilteredReply {
        content,
        reasoning: Some(reasoning).filter(|r| !r.is_empty()),
    };
    (reply, filter.stripped_lone_close())
}

fn replay_with_provenance(
    filter: &mut StreamFilter,
    masked: &str,
    provenance: &ReplayProvenance,
    content: &mut String,
    reasoning: &mut String,
) {
    filter.set_literal_tool_calls(provenance.tool_calls);
    // The control ranges index the unmasked reply.
    let raw = match provenance.mark {
        Some(mark) if masked.contains(mark) => std::borrow::Cow::Owned(masked.replace(mark, "")),
        _ => std::borrow::Cow::Borrowed(masked),
    };
    let mut pos = 0;
    for range in provenance.controls.iter() {
        let (start, end) = (range.start.max(pos), range.end.min(raw.len()));
        if start >= end || !raw.is_char_boundary(start) || !raw.is_char_boundary(end) {
            continue;
        }
        feed_chunked(filter, &raw[pos..start], true, content, reasoning);
        absorb(filter.feed(&raw[start..end]), content, reasoning);
        pos = end;
    }
    feed_chunked(filter, &raw[pos..], true, content, reasoning);
}

/// What a streaming client receives for `raw`: the content and reasoning of
/// the filter `config` builds, fed the whole reply.
pub(crate) fn filtered_reply(raw: &str, config: &ReplyFilterConfig<'_>) -> FilteredReply {
    replay(raw, config).0
}

/// What a non-streaming client receives for `raw`: [`filtered_reply`], with
/// the one documented exception below. Everything else is the stream's,
/// including the start of the content at its first visible character (a
/// SentencePiece `" Café"` is `"Café"`, with or without tools).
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
/// reply as a primed one. The reasoning stays the stream's.
pub(crate) fn final_reply(raw: &str, config: &ReplyFilterConfig<'_>) -> FilteredReply {
    let (whole, stripped_lone_close) = replay(raw, config);
    if config.primed_open_thinking
        || !stripped_lone_close
        || !thinking::cuts_at_lone_close(raw, config.tools)
    {
        return whole;
    }
    let primed = ReplyFilterConfig {
        primed_open_thinking: true,
        ..*config
    };
    FilteredReply {
        content: replay(raw, &primed).0.content,
        reasoning: whole.reasoning,
    }
}

#[cfg(test)]
#[path = "reply_content_tests.rs"]
mod tests;
