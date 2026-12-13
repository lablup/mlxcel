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

//! Bare `<function=NAME>...</function>` blocks on the stream (#3959).
//!
//! On a request that parses tool calls, `parse_tool_calls` turns a
//! `<function=` block without the `<tool_call>` wrapper into a call and keeps
//! the prose around it. Which parser claims the reply depends on the first
//! `<function=` alone: `formats::try_functionary_v31` runs first and claims
//! it unless its header holds `<parameter=` or its body starts with
//! `<parameter=` or `</function>`, which leaves it to
//! `formats::try_qwen3_coder`. The stream filter makes the same decision at
//! the first bare opener (a reply whose first call sat inside a `<tool_call>`
//! wrapper is a Qwen3-Coder reply) and then applies that parser's extents, so
//! the streamed content equals the final parse's.
//!
//! Qwen3-Coder:
//!
//! * A named opener starts a block that runs through `</function>` (to the
//!   end of the stream when it never closes), plus whitespace and a
//!   `</tool_call>` directly after it.
//! * A nameless opener drops `<function=` and the run `qwen_nameless_run`
//!   measures, and the prose around it stays.
//! * After `QWEN3_CODER_MAX_CALLS` bare blocks, the next opener and
//!   everything after it are suppressed, where the final parse stops.
//!   Openers inside a `<tool_call>` wrapper are not counted here.
//!
//! Functionary v3.1: every opener starts a block through `</function>`, or
//! through the end of the stream when it never closes.
//!
//! A tool-call block of a family the dispatcher tries ahead of Functionary
//! v3.1 (a `<tool_call>` whose body is not `<function=`, Gemma 4, MiniMax,
//! Kimi, DSML, ATEM, Inkling, ...) claims the reply when it comes before any
//! bare opener, so later bare blocks stay text, as that parser keeps them. A
//! first `<tool_call>` wrapping `<function=` decides between the two parsers
//! by its own body, the way `try_functionary_v31` reads the first opener.
//!
//! An opener is held until both decisions can be made, for at most
//! [`MAX_HEADER_HOLD`] bytes; past that it is released as text. A request
//! that does not parse tool calls keeps a bare block verbatim on both paths,
//! and so does a Qwen4 reply under tool-call provenance, where only a
//! structural `<tool_call>` opens a call.
//!
//! Used by: tool_calls::stream_filter

use super::super::formats::{
    QWEN3_CODER_MAX_CALLS, decide_qwen_name, match_qwen_name, qwen_nameless_run,
};
use super::{DelimiterAction, Drained, FilterState, MAX_HEADER_HOLD, StreamFilter};

const FUNCTION_OPEN: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const WRAP_OPEN: &str = "<tool_call>";
const WRAP_CLOSE: &str = "</tool_call>";

/// Tool-call openers of the families the dispatcher tries after
/// Qwen3-Coder (Pythonic, Llama 3.x): their blocks never decide a reply
/// that also holds a bare `<function=` block.
const LATER_FAMILY_OPENERS: [&str; 2] = ["<|tool_call_start|>", "<|python_tag|>"];

/// The parser that claims a reply's bare blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BareFamily {
    Qwen3Coder,
    Functionary,
    /// A parser ahead of both claims the reply: bare blocks are text.
    Foreign,
}

/// How a structural marker matched in content bears on bare blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BareMarker {
    /// A `<tool_call>` wrapper, decided by its body.
    Wrapper,
    /// A block of a family the dispatcher tries ahead of Functionary v3.1.
    Foreign,
}

/// Classify the delimiter `marker` matched with `action`.
pub(super) fn classify_marker(marker: &str, action: DelimiterAction) -> Option<BareMarker> {
    match action {
        DelimiterAction::EnterToolCall if marker == WRAP_OPEN => Some(BareMarker::Wrapper),
        DelimiterAction::EnterToolCall if LATER_FAMILY_OPENERS.contains(&marker) => None,
        DelimiterAction::EnterToolCall
        | DelimiterAction::EnterInklingInvoke
        | DelimiterAction::EnterAtemBlock
        | DelimiterAction::EnterMuseToolCall => Some(BareMarker::Foreign),
        // Kimi K3 XTML: `try_kimi_k3` owns a reply that carries its markers.
        _ if marker.starts_with("<|open|>") || marker.starts_with("<|close|>") => {
            Some(BareMarker::Foreign)
        }
        _ => None,
    }
}

/// Whether `try_functionary_v31` declines a reply whose first `<function=`
/// is followed by `rest`, or `None` while later text can still change it.
fn functionary_declines(rest: &str, end_of_stream: bool) -> Option<bool> {
    const QWEN_BODIES: [&str; 2] = ["<parameter=", "</function>"];
    let Some(gt) = rest.find('>') else {
        // With no `>` at all the reply is never declined.
        return end_of_stream.then_some(false);
    };
    if rest[..gt].contains(QWEN_BODIES[0]) {
        return Some(true);
    }
    let body = rest[gt + 1..].trim_start();
    if QWEN_BODIES.iter().any(|open| body.starts_with(open)) {
        return Some(true);
    }
    let undecided = body.is_empty() || QWEN_BODIES.iter().any(|open| open.starts_with(body));
    if undecided && !end_of_stream {
        return None;
    }
    Some(false)
}

/// The first `max` bytes of `s`, cut back to a character boundary.
fn head(s: &str, max: usize) -> &str {
    let mut end = s.len().min(max);
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// A bare opener found by [`StreamFilter::scan_bare_function`].
pub(super) enum BareOpener {
    /// `(pos, len, action)` of an opener decided now.
    Delimiter(usize, usize, DelimiterAction),
    /// An opener at this byte offset that is still undecided.
    Pending(usize),
}

/// What [`StreamFilter::bare_close_step`] decided about the text right after
/// a bare block's `</function>`.
pub(super) enum BareClose {
    /// Not decidable yet: keep the buffer as it is.
    Hold,
    /// The block ran on through whitespace and a `</tool_call>`; it was
    /// suppressed.
    Consumed,
    /// Ordinary text follows the block.
    Released,
}

impl StreamFilter {
    /// Treat a bare `<function=` block as the call the final parse makes of
    /// it (#3959). Callers enable it when the request parses tool calls
    /// (`tool_calls::should_parse_tool_calls`), the case in which
    /// `parse_tool_calls` reaches `try_qwen3_coder`; without it the block is
    /// ordinary text, as in the no-tools non-streamed content.
    #[must_use]
    pub fn with_bare_function_calls(mut self, enabled: bool) -> Self {
        self.bare_function_calls = enabled;
        self
    }

    /// Whether a bare opener can act at the current position.
    fn bare_scan_active(&self) -> bool {
        self.bare_function_calls
            && !self.literal_tool_calls
            && !self.bare_capped
            && self.bare_family != Some(BareFamily::Foreign)
            && self.state == FilterState::Content
            && !self.harmony_active
            && self.reasoning_tool.is_none()
    }

    /// The first bare opener in the buffer, decided as the final parse decides
    /// it. At end of stream the buffer holds the rest of the reply, so it is
    /// matched exactly as the final parse matches it.
    pub(super) fn scan_bare_function(&self, end_of_stream: bool) -> Option<BareOpener> {
        if !self.bare_scan_active() {
            return None;
        }
        let mut from = 0;
        while let Some(rel) = self.buffer[from..].find(FUNCTION_OPEN) {
            let pos = from + rel;
            let rest = &self.buffer[pos + FUNCTION_OPEN.len()..];
            // Mid-stream every decision falls within the hold bound, so only
            // a bounded window is examined: a buffer of undecided openers
            // cannot make one scan quadratic. At end of stream the first
            // opener always decides, on the whole rest as the final parse.
            let rest = if end_of_stream {
                rest
            } else {
                head(rest, 2 * MAX_HEADER_HOLD)
            };
            let family = match self.bare_family {
                Some(BareFamily::Foreign) => return None,
                Some(family) => Some(family),
                None => functionary_declines(rest, end_of_stream).map(|declines| {
                    if declines {
                        BareFamily::Qwen3Coder
                    } else {
                        BareFamily::Functionary
                    }
                }),
            };
            let decided = match family {
                Some(BareFamily::Functionary) => {
                    Some((DelimiterAction::EnterBareFunctionary, FUNCTION_OPEN.len()))
                }
                Some(BareFamily::Qwen3Coder) if self.bare_calls >= QWEN3_CODER_MAX_CALLS => {
                    Some((DelimiterAction::EnterBareCapped, FUNCTION_OPEN.len()))
                }
                Some(BareFamily::Qwen3Coder) => {
                    let name = if end_of_stream {
                        Some(match_qwen_name(rest))
                    } else {
                        decide_qwen_name(rest)
                    };
                    name.map(|name| match name {
                        Some((_, consumed)) => (
                            DelimiterAction::EnterBareFunction,
                            FUNCTION_OPEN.len() + consumed,
                        ),
                        None => (
                            DelimiterAction::DropBareOpener,
                            FUNCTION_OPEN.len() + qwen_nameless_run(rest),
                        ),
                    })
                }
                Some(BareFamily::Foreign) | None => None,
            };
            match decided {
                Some((action, len)) => return Some(BareOpener::Delimiter(pos, len, action)),
                None if self.buffer.len() - pos - FUNCTION_OPEN.len() <= MAX_HEADER_HOLD => {
                    return Some(BareOpener::Pending(pos));
                }
                // An opener still undecided past the bound is text, as an
                // overlong header is; the search moves on.
                None => from = pos + 1,
            }
        }
        None
    }

    /// Record a structural marker matched in content before any bare opener
    /// was decided.
    pub(super) fn note_bare_marker(&mut self, marker: Option<BareMarker>) {
        if !self.bare_function_calls
            || self.literal_tool_calls
            || self.bare_family.is_some()
            || self.wrapper_peek
        {
            return;
        }
        match marker {
            Some(BareMarker::Wrapper) => {
                self.wrapper_peek = self.state == FilterState::ToolCall;
            }
            Some(BareMarker::Foreign) => self.bare_family = Some(BareFamily::Foreign),
            None => {}
        }
    }

    /// Decide the reply's parser from the body of its first `<tool_call>`,
    /// as the dispatcher does: `try_hermes` (or GLM-4.7, MiniMax M2) claims a
    /// body that is not `<function=`, and a `<function=` body goes to
    /// Functionary v3.1 or Qwen3-Coder by [`functionary_declines`]. Returns
    /// whether to hold the (suppressed) buffer for more text, at most
    /// `2 * MAX_HEADER_HOLD` bytes; past that the reply is Qwen3-Coder's.
    pub(super) fn peek_wrapper_body(&mut self, end_of_stream: bool) -> bool {
        let body = self.buffer.trim_start();
        let decided = if let Some(rest) = body.strip_prefix(FUNCTION_OPEN) {
            let rest = if end_of_stream {
                rest
            } else {
                head(rest, 2 * MAX_HEADER_HOLD)
            };
            functionary_declines(rest, end_of_stream).map(|declines| {
                if declines {
                    BareFamily::Qwen3Coder
                } else {
                    BareFamily::Functionary
                }
            })
        } else if end_of_stream || !FUNCTION_OPEN.starts_with(body) {
            Some(BareFamily::Foreign)
        } else {
            None
        };
        match decided {
            None if self.buffer.len() <= 2 * MAX_HEADER_HOLD => true,
            decided => {
                self.bare_family = Some(decided.unwrap_or(BareFamily::Qwen3Coder));
                self.wrapper_peek = false;
                false
            }
        }
    }

    /// Inside a bare block only `</function>` ends it.
    pub(super) fn bare_function_close(&self) -> Option<(usize, usize, DelimiterAction)> {
        self.buffer
            .find(FUNCTION_CLOSE)
            .map(|pos| (pos, FUNCTION_CLOSE.len(), DelimiterAction::ExitBareFunction))
    }

    /// Bytes at the front of the buffer that are safe to drain while the
    /// bare-block rules hold text back, or `None` when they hold nothing.
    pub(super) fn bare_safe_emit_length(&self) -> Option<usize> {
        let buf = &self.buffer;
        if self.bare_capped {
            return Some(buf.len());
        }
        if self.state == FilterState::BareFunction {
            let close = FUNCTION_CLOSE.as_bytes();
            return Some(
                (1..close.len())
                    .rev()
                    .find(|&len| buf.as_bytes().ends_with(&close[..len]))
                    .map_or(buf.len(), |len| buf.len() - len),
            );
        }
        if let Some(BareOpener::Pending(pos)) = self.scan_bare_function(false) {
            return Some(pos);
        }
        None
    }

    /// Whether `suffix` (a tail of the buffer) could still grow into a bare
    /// opener.
    pub(super) fn is_partial_bare_opener(&self, suffix: &str) -> bool {
        self.bare_scan_active()
            && suffix.len() < FUNCTION_OPEN.len()
            && FUNCTION_OPEN.starts_with(suffix)
    }

    /// After a bare block's `</function>`: whitespace and a `</tool_call>`
    /// directly after it belong to the block, as in `try_qwen3_coder`.
    /// Whitespace is held in the buffer for at most [`MAX_HEADER_HOLD`]
    /// bytes, so the decision stays bounded.
    pub(super) fn bare_close_step(&mut self, end_of_stream: bool, acc: &mut Drained) -> BareClose {
        let ws = self.buffer.len() - self.buffer.trim_start().len();
        let rest = &self.buffer[ws..];
        if rest.starts_with(WRAP_CLOSE) {
            let n = ws + WRAP_CLOSE.len();
            let positions = self.drain_fragment_lengths(n);
            acc.suppress(positions);
            self.buffer.drain(..n);
            self.bare_close_pending = false;
            return BareClose::Consumed;
        }
        if !end_of_stream
            && ws <= MAX_HEADER_HOLD
            && (rest.is_empty() || WRAP_CLOSE.starts_with(rest))
        {
            return BareClose::Hold;
        }
        self.bare_close_pending = false;
        BareClose::Released
    }
}
