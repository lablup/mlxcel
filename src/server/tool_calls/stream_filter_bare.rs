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

//! Bare `<function=NAME>...</function>` blocks on the stream (#3959, #3968).
//!
//! On a request that parses tool calls, `parse_tool_calls` turns a
//! `<function=` block without the `<tool_call>` wrapper into a call and keeps
//! the prose around it. Which parser claims the reply is decided at the
//! reply's first call by `function_tags` (Functionary v3.1 or Qwen3-Coder;
//! an opener that is neither is text and the next one decides), and the
//! stream filter makes the same decision with the same functions, then
//! applies that parser's extents, so the streamed content equals the final
//! parse's.
//!
//! Qwen3-Coder:
//!
//! * A named opener starts a block that runs through `</function>` (to the
//!   end of the stream when it never closes), plus whitespace and a
//!   `</tool_call>` directly after it. A name still undecided after
//!   `DECISION_WINDOW` bytes is a name, as it is in the final parse.
//! * A nameless opener drops `<function=` and the run `qwen_nameless_run`
//!   measures, and the prose around it stays.
//! * Every opener the final parse visits counts toward
//!   `QWEN3_CODER_MAX_CALLS`, bare ones and those inside a suppressed
//!   tool-call block alike ([`OpenerScan`]). Past the cap the next opener and
//!   everything after it are suppressed, where the final parse stops.
//!
//! Functionary v3.1: every opener starts a block through `</function>`, or
//! through the end of the stream when it never closes.
//!
//! A tool-call block of a family the dispatcher tries ahead of Functionary
//! v3.1 (a `<tool_call>` whose body is not `<function=`, Gemma 4, MiniMax,
//! Kimi, DSML, ATEM, Inkling, ...) claims the reply when it comes before any
//! deciding bare opener, so later bare blocks stay text, as that parser
//! keeps them. A first `<tool_call>` wrapping `<function=` decides between
//! the two parsers by its own body. A bare call that comes first owns the
//! reply even when a `<tool_call>` follows; the final parse yields to it.
//!
//! An opener is held until the decision can be made, which takes at most
//! `DECISION_WINDOW` bytes; a first bare opener undecided there is text on
//! both paths. A request that does not parse tool calls keeps a
//! bare block verbatim on both paths, and so does a Qwen4 reply under
//! tool-call provenance, where only a structural `<tool_call>` opens a call.
//!
//! Used by: tool_calls::stream_filter

use std::collections::HashSet;

use super::super::deepseek_v4::DSML_BLOCKS;
use super::super::formats::{
    QWEN3_CODER_MAX_CALLS, decide_qwen_name, match_qwen_name, qwen_nameless_run,
};
use super::super::function_tags::{
    BareDecision, DECISION_WINDOW, FUNCTION_CLOSE, FUNCTION_OPEN, FunctionFamily,
    LATER_FAMILY_OPENERS, decide_bare, decide_wrapped, head,
};
use super::super::wrapper_tags::MINIMAX_BLOCK_OPEN;
use super::{DelimiterAction, Drained, FilterState, MAX_HEADER_HOLD, StreamFilter};
use crate::server::types::request::Tool;

const WRAP_OPEN: &str = "<tool_call>";
const WRAP_CLOSE: &str = "</tool_call>";
/// A `<tool_call>` body `try_hermes` leaves to MiniMax M2.
const MINIMAX_BODY: &str = "<invoke ";

/// The parser that claims a reply's bare blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BareFamily {
    Qwen3Coder,
    Functionary,
    /// A parser ahead of both claims the reply: bare blocks are text.
    Foreign,
    /// MiniMax M2 claims the reply (#3973): bare blocks are text, and a
    /// bare `<invoke name=` is a call.
    MinimaxM2,
    /// MiniCPM5 claims the reply: BOTH are text, and a bare
    /// `<function name="...">` is a call suppressed through `</function>`.
    MiniCPM5,
}

impl From<FunctionFamily> for BareFamily {
    fn from(family: FunctionFamily) -> Self {
        match family {
            FunctionFamily::Qwen3Coder => Self::Qwen3Coder,
            FunctionFamily::Functionary => Self::Functionary,
        }
    }
}

/// How a structural marker matched in content bears on bare blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BareMarker {
    /// A `<tool_call>` wrapper, decided by its body.
    Wrapper,
    /// A block of a family the dispatcher tries ahead of Functionary v3.1.
    Foreign,
    /// A MiniMax M2 `<minimax:tool_call>` block.
    Minimax,
    /// A Granite `<|tool_call|>` list (#4019).
    GraniteList,
    /// A DeepSeek-V4 DSML block, which claims the reply only when it holds a
    /// DSML invoke (#4040).
    Dsml,
}

/// Classify the delimiter `marker` matched with `action`.
pub(super) fn classify_marker(marker: &str, action: DelimiterAction) -> Option<BareMarker> {
    match action {
        DelimiterAction::EnterToolCall if marker == WRAP_OPEN => Some(BareMarker::Wrapper),
        DelimiterAction::EnterToolCall if marker == MINIMAX_BLOCK_OPEN => Some(BareMarker::Minimax),
        DelimiterAction::EnterToolCall if marker == super::granite::TOOL_CALL_LIST => {
            Some(BareMarker::GraniteList)
        }
        DelimiterAction::EnterToolCall if DSML_BLOCKS.iter().any(|(open, _)| *open == marker) => {
            Some(BareMarker::Dsml)
        }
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

/// The request's declared tool names, matched as `resolve_tool_name` matches
/// them (a leading namespace segment may be stripped).
#[derive(Debug, Default)]
pub(super) struct ToolNames(Option<HashSet<String>>);

impl ToolNames {
    fn new(tools: &[Tool]) -> Self {
        Self((!tools.is_empty()).then(|| tools.iter().map(|t| t.function.name.clone()).collect()))
    }

    /// Whether `name` is declared; every name is without declared tools.
    fn declares(&self, name: &str) -> bool {
        self.0.as_ref().is_none_or(|names| {
            names.contains(name)
                || name
                    .split_once('.')
                    .is_some_and(|(_, stripped)| names.contains(stripped))
        })
    }
}

/// Where [`OpenerScan`] is inside the suppressed text.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum ScanPhase {
    /// Looking for `<function=`.
    #[default]
    Gap,
    /// Right after `<function=`: named or nameless?
    Name,
    /// Inside a named block: looking for `</function>`.
    Body,
}

/// Counts the `<function=` openers inside a suppressed tool-call block of a
/// Qwen3-Coder reply, as `try_qwen3_coder` visits them: a named opener skips
/// to its `</function>`, a nameless one resumes right after `<function=`.
/// Holds at most a partial marker or `DECISION_WINDOW` bytes of a name.
#[derive(Debug, Default)]
pub(super) struct OpenerScan {
    phase: ScanPhase,
    buf: String,
}

/// The longest tail of `s` that is a proper prefix of `marker`.
pub(super) fn partial_tail(s: &str, marker: &str) -> usize {
    (1..marker.len())
        .rev()
        .find(|&len| s.as_bytes().ends_with(&marker.as_bytes()[..len]))
        .unwrap_or(0)
}

/// A bare opener found by [`StreamFilter::scan_bare_function`].
pub(super) enum BareOpener {
    /// `(pos, len, action)` of an opener decided now.
    Delimiter(usize, usize, DelimiterAction),
    /// An opener at this byte offset that is still undecided.
    Pending(usize),
}

/// The action for a Qwen3-Coder opener followed by `rest`, or `None` while
/// its name is undecided. A name still undecided after `DECISION_WINDOW`
/// bytes holds no `<`, so it is a name in the final parse too: either it
/// ends later, or it runs to the end of the reply, which drops the same
/// bytes as a block that never closes.
fn qwen_opener(rest: &str, end_of_stream: bool) -> Option<(DelimiterAction, usize)> {
    let name = match decide_qwen_name(head(rest, DECISION_WINDOW)) {
        Some(name) => name,
        None if rest.len() > DECISION_WINDOW => {
            return Some((DelimiterAction::EnterBareFunction, FUNCTION_OPEN.len()));
        }
        None if end_of_stream => match_qwen_name(rest),
        None => return None,
    };
    Some(match name {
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
    /// it (#3959). Callers pass the request's tools when it parses tool
    /// calls (`tool_calls::should_parse_tool_calls`), the case in which
    /// `parse_tool_calls` reaches `try_qwen3_coder`, and `None` otherwise:
    /// the block is then ordinary text, as in the no-tools non-streamed
    /// content. The declared names decide whether a non-Qwen opener is a
    /// Functionary call or text the model wrote (#3968).
    #[must_use]
    pub fn with_bare_function_calls(mut self, tools: Option<&[Tool]>) -> Self {
        self.bare_function_calls = tools.is_some();
        self.tool_names = ToolNames::new(tools.unwrap_or_default());
        self
    }

    /// Whether a bare opener can act at the current position.
    fn bare_scan_active(&self) -> bool {
        self.bare_function_calls
            && !self.literal_tool_calls
            && !self.bare_capped
            && !matches!(
                self.bare_family,
                Some(BareFamily::Foreign | BareFamily::MinimaxM2 | BareFamily::MiniCPM5)
            )
            && self.state == FilterState::Content
            && !self.harmony_active
            && self.reasoning_tool.is_none()
    }

    /// The first bare opener in the buffer that acts, decided as the final
    /// parse decides it, or the first one still undecided. Each decision
    /// reads at most `DECISION_WINDOW` bytes after its opener, so a buffer
    /// of openers cannot make one scan quadratic, and an undecided opener
    /// holds at most that much.
    pub(super) fn scan_bare_function(&self, end_of_stream: bool) -> Option<BareOpener> {
        if !self.bare_scan_active() {
            return None;
        }
        let mut from = 0;
        while let Some(rel) = self.buffer[from..].find(FUNCTION_OPEN) {
            let pos = from + rel;
            let rest = &self.buffer[pos + FUNCTION_OPEN.len()..];
            let family = match self.bare_family {
                Some(BareFamily::Foreign | BareFamily::MinimaxM2 | BareFamily::MiniCPM5) => {
                    return None;
                }
                Some(family) => family,
                None => {
                    match decide_bare(rest, end_of_stream, |name| self.tool_names.declares(name)) {
                        Some(BareDecision::Call(family)) => family.into(),
                        // Text the model wrote: the next opener decides.
                        Some(BareDecision::Text) => {
                            from = pos + 1;
                            continue;
                        }
                        None => return Some(BareOpener::Pending(pos)),
                    }
                }
            };
            let decided = match family {
                BareFamily::Functionary => {
                    Some((DelimiterAction::EnterBareFunctionary, FUNCTION_OPEN.len()))
                }
                BareFamily::Qwen3Coder if self.bare_calls >= QWEN3_CODER_MAX_CALLS => {
                    Some((DelimiterAction::EnterBareCapped, FUNCTION_OPEN.len()))
                }
                BareFamily::Qwen3Coder => qwen_opener(rest, end_of_stream),
                BareFamily::Foreign | BareFamily::MinimaxM2 | BareFamily::MiniCPM5 => None,
            };
            return Some(match decided {
                Some((action, len)) => BareOpener::Delimiter(pos, len, action),
                None => BareOpener::Pending(pos),
            });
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
            Some(BareMarker::GraniteList) => {
                self.bare_family = Some(BareFamily::Foreign);
                self.granite_list_first = true;
            }
            Some(BareMarker::Minimax) => self.bare_family = Some(BareFamily::MinimaxM2),
            // Decided by the block's body (`scan_dsml_block`).
            Some(BareMarker::Dsml) => self.dsml_scan = Some(String::new()),
            None => {}
        }
    }

    /// Decide the reply's parser from the body of its first `<tool_call>`,
    /// as the dispatcher does: `try_hermes` (or GLM-4.7, MiniMax M2) claims a
    /// body that is not `<function=`, and a `<function=` body goes to
    /// Functionary v3.1 or Qwen3-Coder by `decide_wrapped`. Leading
    /// whitespace is drained as it arrives (it is suppressed either way), so
    /// the hold is at most a `<function=` header within `DECISION_WINDOW`.
    /// Returns whether to hold the (suppressed) buffer for more text.
    pub(super) fn peek_wrapper_body(&mut self, end_of_stream: bool, acc: &mut Drained) -> bool {
        let ws = self.buffer.len() - self.buffer.trim_start().len();
        if ws > 0 {
            self.emit_prefix(ws, acc);
        }
        let body = self.buffer.as_str();
        let decided = if let Some(rest) = body.strip_prefix(FUNCTION_OPEN) {
            decide_wrapped(rest, end_of_stream).map(BareFamily::from)
        } else if body.starts_with(MINIMAX_BODY) {
            // `try_hermes` declines it, and MiniMax M2 claims it (#3973).
            Some(BareFamily::MinimaxM2)
        } else if end_of_stream
            || !(FUNCTION_OPEN.starts_with(body) || MINIMAX_BODY.starts_with(body))
        {
            Some(BareFamily::Foreign)
        } else {
            None
        };
        let Some(family) = decided else {
            return true;
        };
        self.bare_family = Some(family);
        self.bare_by_wrapper = true;
        self.wrapper_peek = false;
        false
    }

    /// Whether the openers inside suppressed tool-call text count toward the
    /// call cap: a Qwen3-Coder reply below it.
    pub(super) fn counts_suppressed_openers(&self) -> bool {
        self.state == FilterState::ToolCall
            && self.bare_family == Some(BareFamily::Qwen3Coder)
            && !self.bare_capped
    }

    /// Count the openers in the first `n` buffered bytes, which are about to
    /// be drained as suppressed tool-call text (#3968). Reaching the cap
    /// suppresses the rest of the reply, as the final parse stops there.
    pub(super) fn count_suppressed_openers(&mut self, n: usize) {
        if !self.counts_suppressed_openers() {
            return;
        }
        self.opener_scan.buf.push_str(&self.buffer[..n]);
        loop {
            let scan = &mut self.opener_scan;
            match scan.phase {
                ScanPhase::Gap => {
                    let Some(pos) = scan.buf.find(FUNCTION_OPEN) else {
                        let keep = partial_tail(&scan.buf, FUNCTION_OPEN);
                        scan.buf.drain(..scan.buf.len() - keep);
                        return;
                    };
                    if self.bare_calls >= QWEN3_CODER_MAX_CALLS {
                        self.bare_capped = true;
                        self.opener_scan = OpenerScan::default();
                        return;
                    }
                    self.bare_calls += 1;
                    scan.buf.drain(..pos + FUNCTION_OPEN.len());
                    scan.phase = ScanPhase::Name;
                }
                ScanPhase::Name => {
                    let named = match decide_qwen_name(head(&scan.buf, DECISION_WINDOW)) {
                        Some(name) => name.is_some(),
                        // A name has no `<`, so a run this long holds no
                        // opener, and it is a name once it ends.
                        None if scan.buf.len() > DECISION_WINDOW => true,
                        None => return,
                    };
                    scan.phase = if named {
                        ScanPhase::Body
                    } else {
                        ScanPhase::Gap
                    };
                }
                ScanPhase::Body => {
                    let Some(pos) = scan.buf.find(FUNCTION_CLOSE) else {
                        let keep = partial_tail(&scan.buf, FUNCTION_CLOSE);
                        scan.buf.drain(..scan.buf.len() - keep);
                        return;
                    };
                    scan.buf.drain(..pos + FUNCTION_CLOSE.len());
                    scan.phase = ScanPhase::Gap;
                }
            }
        }
    }

    /// A suppressed tool-call block ended: its openers are counted.
    pub(super) fn end_opener_scan(&mut self) {
        self.opener_scan = OpenerScan::default();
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
