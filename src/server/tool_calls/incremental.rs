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

//! Incremental tool-call argument streaming (#2396).
//!
//! [`IncrementalToolCallStreamer`] is fed the same raw decoded text the
//! streaming routes accumulate and reports [`ToolCallStreamEvent`]s as a call's
//! name and argument text arrive, so Chat Completions and Responses can stream
//! `arguments` fragments instead of one burst at the end. The end-of-generation
//! [`parse_tool_calls`](super::parse_tool_calls) stays authoritative:
//! [`IncrementalToolCallStreamer::plan_final`] reconciles what was streamed with
//! the parsed result.
//!
//! Formats streamed: Hermes `<tool_call>{json}</tool_call>`, Mistral
//! `[TOOL_CALLS]NAME[ARGS]{json}` and the `[TOOL_CALLS] [{..}]` list, Llama 3
//! JSON after `<|python_tag|>` (bare JSON is a call only as the whole reply,
//! so the final emission sends it, #4084), Granite 3.x `<|tool_call|>[{..}]`
//! lists (#4018), Qwen3-Coder
//! `<tool_call><function=..><parameter=..>` XML, and DeepSeek-V4 DSML
//! `<｜DSML｜tool_calls><｜DSML｜invoke name=..>` (#3205), also in the V3.2
//! `<｜DSML｜function_calls>` block (#4123). Inkling streams the object-valued
//! args member of framed invoke messages. Every other format
//! produces no events, and the routes emit its calls in one shot as before.
//!
//! The streamer mirrors the final parsers' gates: thinking blocks are skipped,
//! Mistral and bare JSON are claimed only at the start of the visible text,
//! names pass the same tool filter and name rules (`match_qwen_name`, the
//! Mistral header regex), and JSON argument deltas are byte slices of the
//! object the final parser keeps verbatim. Input is processed once; only a
//! bounded tail (a partial marker or an undecided name) is held.
//!
//! Used by: routes/chat, routes/responses

mod dsml;
mod granite;
mod json_call;
mod mistral;
mod qwen;
mod reconcile;

pub use self::reconcile::{FinalCallPlan, FinalPlan};

use std::collections::HashSet;

use self::dsml::DsmlState;
use self::json_call::{JsonCallState, JsonContainer, JsonFamily};
use self::mistral::MistralState;
use self::qwen::QwenState;
use super::deepseek_v4::{DSML_BLOCKS, DSML_MAX_INPUT_BYTES, capped_prefix};
use super::formats::TAGGED_MAX_CALLS;
use super::granite_native::{BlockEnd, ENCLOSING_BLOCKS, PRECEDING_OPENERS, TOOL_CALL_LIST};
use super::inkling;
use super::parser::{THINKING_MARKER_PAIRS, resolve_tool_name};
use crate::server::panic_report::panic_text;
use crate::server::types::request::Tool;

/// Longest held argument text: a string-encoded `arguments` value, arguments
/// that arrive before the call's name, or a non-string Qwen3-Coder value. A
/// call whose held text would grow past this stops streaming; the final
/// emission sends the rest.
const MAX_HELD_BYTES: usize = 1 << 20;

/// Longest name or header text held while it is still undecided.
const MAX_NAME_BYTES: usize = 256;

/// One incremental tool-call event.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolCallStreamEvent {
    /// A call's name is known. `index` is the call's position among the
    /// tool-known calls, which is the position the final parse reports it at.
    /// `id` is the call id every later emission for this call must reuse.
    Start {
        index: usize,
        name: String,
        id: String,
    },
    /// The next fragment of the call's `arguments` string.
    ArgsDelta { index: usize, delta: String },
}

/// A call the streamer started, with everything it sent for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamedToolCall {
    pub index: usize,
    pub name: String,
    pub id: String,
    /// Concatenation of every `ArgsDelta` sent for this call.
    pub sent: String,
}

/// The format family a stream committed to with its first tool-known call.
/// Later calls of another family are not streamed, as the final dispatcher
/// keeps only one format's calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    HermesJson,
    Inkling,
    Qwen3Coder,
    Mistral,
    Llama3,
    DeepSeekV4,
    Granite,
}

/// Per-call bookkeeping shared by every format.
#[derive(Debug, Clone, Default)]
struct CallCtx {
    /// Index among tool-known calls, once the name resolved.
    ordinal: Option<usize>,
    /// Position in `calls` once started.
    started: Option<usize>,
    /// Resolved (tool-filtered) name.
    name: Option<String>,
    /// Never streamed: unknown tool, named `tool_choice` mismatch.
    suppressed: bool,
    /// Stopped streaming arguments; the final emission sends the rest.
    bailed: bool,
    /// Extra gate a format sets before `Start` may fire.
    gate_open: bool,
    /// Argument text produced before `Start`.
    held: String,
    /// Model-supplied id seen before `Start` (Mistral list form).
    model_id: Option<String>,
}

#[derive(Debug)]
enum Mode {
    Outer,
    Thinking { closes: Vec<&'static str> },
    HermesBody,
    InklingHeader,
    InklingBody,
    InklingMissingArgs { name: String },
    SkipUntil { marker: &'static str },
    Json(Box<JsonCallState>),
    List(json_call::ListState),
    SkipValue(granite::SkipValue),
    Mistral(Box<MistralState>),
    Qwen(Box<QwenState>),
    Dsml(Box<DsmlState>),
    Done,
}

/// Outcome of one processing step over the unprocessed input.
enum Progress {
    /// Consumed this many bytes and possibly switched mode.
    Consumed(usize),
    /// The rest cannot be decided yet; keep it for the next fragment.
    NeedMore,
}

/// The streamed families the final dispatcher tries after Gemma 4,
/// FunctionGemma, LongCat and MiniMax M3 (everything but DSML and Inkling).
const AFTER_EARLY_BLOCKS: &[Family] = &[
    Family::HermesJson,
    Family::Mistral,
    Family::Qwen3Coder,
    Family::Llama3,
];
/// The streamed families the final dispatcher tries after MiniMax M2 and
/// Kimi K2.
const AFTER_LATE_BLOCKS: &[Family] = &[Family::Mistral, Family::Qwen3Coder, Family::Llama3];
/// The streamed families the final dispatcher tries after MiniMax M3 and
/// LongCat, which come before the Granite list (#4018).
const AFTER_PRE_GRANITE_BLOCKS: &[Family] = &[
    Family::Granite,
    Family::HermesJson,
    Family::Mistral,
    Family::Qwen3Coder,
    Family::Llama3,
];
/// The streamed families the final dispatcher tries after a Granite list
/// that owns the reply (#4018).
const AFTER_GRANITE: &[Family] = &[
    Family::HermesJson,
    Family::Mistral,
    Family::Qwen3Coder,
    Family::Llama3,
];
/// The streamed families Kimi K3 and ATEM claim ahead of (all but Inkling,
/// whose calls are taken before any other parser runs).
const AFTER_FIRST_BLOCKS: &[Family] = &[
    Family::DeepSeekV4,
    Family::Granite,
    Family::HermesJson,
    Family::Mistral,
    Family::Qwen3Coder,
    Family::Llama3,
];

/// Call openers of families this streamer does not stream, each with the
/// streamed families the final dispatcher tries after it. Once one appears
/// in visible text, a later call of those families would be dropped by the
/// final parse, so it is not streamed and `plan_final` has nothing to
/// re-send under a new index (#3968).
const UNSTREAMED_OPENERS: [(&str, &[Family]); 8] = [
    ("<atem:function_calls>", AFTER_FIRST_BLOCKS),
    ("<|open|>tools<|sep|>", AFTER_FIRST_BLOCKS),
    ("]<]minimax[>[<tool_call>", AFTER_PRE_GRANITE_BLOCKS),
    ("<longcat_tool_call>", AFTER_PRE_GRANITE_BLOCKS),
    ("<|tool_call>", AFTER_EARLY_BLOCKS),
    ("<start_function_call>", AFTER_EARLY_BLOCKS),
    (MINIMAX_INVOKE, AFTER_LATE_BLOCKS),
    ("<|tool_calls_section_begin|>", AFTER_LATE_BLOCKS),
];

const TOOL_CALL_OPEN: &str = "<tool_call>";
const MINIMAX_INVOKE: &str = "<invoke name=";
/// A `<tool_call>` body `try_hermes` leaves to MiniMax M2.
const MINIMAX_BODY: &str = "<invoke ";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const TOOL_CALLS_MARKER: &str = "[TOOL_CALLS]";
const PYTHON_TAG: &str = "<|python_tag|>";

/// Openers of the streamed families other than DSML. Inside a DSML region
/// this streamer reads as DSML, but one that yields no DSML call is prose to
/// the final dispatcher, whose next parsers find these openers there: a
/// `<tool_call>` in it is the reply's first call (Hermes, Granite), ahead of
/// any later outer call. Seeing one locks those families out (#3973).
const DSML_HIDDEN_OPENERS: [&str; 6] = [
    TOOL_CALL_OPEN,
    qwen::FUNCTION_OPEN,
    MINIMAX_INVOKE,
    PYTHON_TAG,
    TOOL_CALLS_MARKER,
    TOOL_CALL_LIST,
];
/// The families [`DSML_HIDDEN_OPENERS`] lock out.
const AFTER_DSML_REGION: &[Family] = &[
    Family::Granite,
    Family::HermesJson,
    Family::Mistral,
    Family::Qwen3Coder,
    Family::Llama3,
];

/// Streams tool-call names and argument fragments as raw text arrives.
#[derive(Debug)]
pub struct IncrementalToolCallStreamer {
    /// Absolute offset of the next byte processed, excluding held fragment suffixes.
    consumed_bytes: usize,
    inkling_body_start: usize,
    pending: String,
    /// Absolute byte ranges of literal text that may still be buffered.
    literal_spans: std::collections::VecDeque<std::ops::Range<usize>>,
    /// `<tool_call>` / `</tool_call>` in literal text are text too (#3933).
    literal_tool_calls: bool,
    mode: Mode,
    /// No visible (non-thinking, non-whitespace) text seen yet.
    at_start: bool,
    family: Option<Family>,
    /// Tool-known calls seen so far (the next call's index).
    ordinals: usize,
    /// Wire index occupied by a discarded start. No further starts follow it.
    discarded_index: Option<usize>,
    calls: Vec<StreamedToolCall>,
    /// Body offsets in call-start order when committed to Inkling.
    inkling_starts: Vec<usize>,
    tool_names: HashSet<String>,
    tools: Vec<Tool>,
    specific_function: Option<String>,
    /// Every valid model-supplied id seen, so a repeat is not reused.
    seen_model_ids: HashSet<String>,
    /// Qwen3-Coder calls read, against `QWEN3_CODER_MAX_CALLS`.
    qwen_calls: usize,
    /// `<tool_call>` blocks read outside a Qwen3-Coder reply (Hermes and the
    /// Granite `<response>` form), against `TAGGED_MAX_CALLS` (#4147).
    tagged_blocks: usize,
    /// Elements read from call lists (Llama 3, Granite `<|tool_call|>`,
    /// Mistral), against the list's family cap (#4147).
    list_elements: usize,
    /// Framed Inkling invoke headers read, against `INKLING_MAX_CALLS`. The
    /// final parse counts one entry per framed message, so the streamer stops
    /// at the same frame (#4147).
    inkling_frames: usize,
    /// Families that can no longer add a call, because a call the final
    /// dispatcher prefers to theirs came first, even one that is invalid or
    /// names an unknown tool: a first `<tool_call>` body that is not
    /// `<function=` (#3959), a call of a family this streamer does not
    /// stream ([`UNSTREAMED_OPENERS`], #3968), or a first Qwen3-Coder call,
    /// which owns the reply against a later Hermes or Llama 3 call.
    locked_out: Vec<Family>,
    /// A Granite `<|tool_call|>` list owns the reply (#4019).
    granite_owner: bool,
    /// A call opener of any family was matched; a later `[TOOL_CALLS]` is
    /// no longer Mistral's (#4038).
    opener_seen: bool,
    /// Completed DSML invokes, before tool filtering and across all blocks.
    dsml_calls: usize,
    /// Remaining budget in the trimmed, non-thinking text the DSML parser sees.
    dsml_bytes_left: usize,
    /// The last bytes a DSML region consumed, short of a whole
    /// [`DSML_HIDDEN_OPENERS`] entry, so one split across steps is found.
    dsml_tail: Vec<u8>,
    events: Vec<ToolCallStreamEvent>,
}

impl IncrementalToolCallStreamer {
    /// A streamer for a request declaring `tools`. `specific_function` is the
    /// named `tool_choice` function, if any: other calls keep their index but
    /// are never streamed. `primed_open_thinking` starts inside a thinking
    /// block, as the stream filter does for a prompt that primed one.
    pub fn new(
        tools: &[Tool],
        specific_function: Option<&str>,
        primed_open_thinking: bool,
    ) -> Self {
        let mode = if primed_open_thinking {
            Mode::Thinking {
                closes: THINKING_MARKER_PAIRS.iter().map(|(_, c)| *c).collect(),
            }
        } else {
            Mode::Outer
        };
        Self {
            consumed_bytes: 0,
            inkling_body_start: 0,
            pending: String::new(),
            literal_spans: std::collections::VecDeque::new(),
            literal_tool_calls: false,
            mode,
            at_start: true,
            family: None,
            ordinals: 0,
            discarded_index: None,
            calls: Vec::new(),
            inkling_starts: Vec::new(),
            tool_names: tools.iter().map(|t| t.function.name.clone()).collect(),
            tools: tools.to_vec(),
            specific_function: specific_function.map(str::to_string),
            seen_model_ids: HashSet::new(),
            qwen_calls: 0,
            tagged_blocks: 0,
            list_elements: 0,
            inkling_frames: 0,
            locked_out: Vec::new(),
            granite_owner: false,
            opener_seen: false,
            dsml_calls: 0,
            dsml_bytes_left: DSML_MAX_INPUT_BYTES,
            dsml_tail: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Stream only Inkling on endpoints whose other formats are emitted at close.
    pub(crate) fn inkling_only(tools: &[Tool], primed_open_thinking: bool) -> Self {
        let mut streamer = Self::new(tools, None, primed_open_thinking);
        streamer.family = Some(Family::Inkling);
        streamer
    }

    /// The calls started so far, in start order (which is increasing
    /// `index` order: calls are read one after another).
    pub fn calls(&self) -> &[StreamedToolCall] {
        &self.calls
    }

    /// Position in [`Self::calls`] of the call started under `index`.
    pub fn call_position(&self, index: usize) -> Option<usize> {
        self.calls.binary_search_by_key(&index, |c| c.index).ok()
    }

    /// True once the streamer has locked onto the Inkling tool-call family.
    pub(crate) fn is_inkling(&self) -> bool {
        self.family == Some(Family::Inkling)
    }

    /// Feed the next decoded fragment; returns the events it produced.
    ///
    /// Model output is untrusted and this runs inside the routes' per-token
    /// callbacks (under the Chat callback's state mutex), so a panic in the
    /// scanner is contained here: the fragment's events are dropped, the
    /// streamer stops, and the end-of-generation emission sends every call
    /// from the authoritative parse. The panic message goes to the log only.
    pub fn feed(&mut self, fragment: &str) -> Vec<ToolCallStreamEvent> {
        self.feed_with_literal_prefix(fragment, 0)
    }

    /// Treat `<tool_call>` / `</tool_call>` starting in literal text as text
    /// (#3933); set by the Qwen4 controls when both are control tokens.
    pub(crate) fn set_literal_tool_calls(&mut self, on: bool) {
        self.literal_tool_calls = on;
    }

    /// Feed text from ordinary tokens. Thinking markers starting in this text
    /// leave the stream in its current mode; tool-call delimiters do too when
    /// [`Self::set_literal_tool_calls`] is on.
    pub fn feed_literal(&mut self, fragment: &str) -> Vec<ToolCallStreamEvent> {
        self.feed_with_literal_prefix(fragment, fragment.len())
    }

    /// Feed a fragment whose first `literal_len` bytes came from ordinary tokens.
    /// The remaining bytes can start structural thinking markers.
    pub fn feed_with_literal_prefix(
        &mut self,
        fragment: &str,
        literal_len: usize,
    ) -> Vec<ToolCallStreamEvent> {
        self.contained(|st| st.feed_inner(fragment, literal_len.min(fragment.len())))
    }

    /// Run `step` and contain a panic it raises (see [`Self::feed`]).
    fn contained(
        &mut self,
        step: impl FnOnce(&mut Self) -> Vec<ToolCallStreamEvent>,
    ) -> Vec<ToolCallStreamEvent> {
        if matches!(self.mode, Mode::Done) {
            return Vec::new();
        }
        // Only the newest call can receive argument text: a format's call
        // context ends before the next call starts.
        let calls_before = self.calls.len();
        let last_sent = self.calls.last().map(|c| c.sent.len());
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| step(self))) {
            Ok(events) => events,
            Err(payload) => {
                self.calls.truncate(calls_before);
                self.inkling_starts.truncate(calls_before);
                if let (Some(call), Some(len)) = (self.calls.last_mut(), last_sent) {
                    call.sent.truncate(len);
                }
                self.events.clear();
                self.pending.clear();
                self.literal_spans.clear();
                self.mode = Mode::Done;
                tracing::error!(
                    target: "mlxcel::tool_calls",
                    streamed_calls = calls_before,
                    // A field, not message text: it is logged quoted, so model
                    // output quoted by the panic cannot start a new log line.
                    panic = panic_text(&*payload),
                    "incremental tool-call streamer panicked; streaming disabled for \
                     this request, the final parse emits the remaining calls"
                );
                Vec::new()
            }
        }
    }

    fn feed_inner(&mut self, fragment: &str, literal_len: usize) -> Vec<ToolCallStreamEvent> {
        if literal_len > 0 {
            let start = self.consumed_bytes + self.pending.len();
            let span = start..start + literal_len;
            match self.literal_spans.back_mut() {
                Some(last) if last.end == span.start => last.end = span.end,
                _ => self.literal_spans.push_back(span),
            }
        }
        self.pending.push_str(fragment);
        let input = std::mem::take(&mut self.pending);
        let mut pos = 0usize;
        while pos < input.len() {
            let mode = std::mem::replace(&mut self.mode, Mode::Done);
            let thinking = matches!(mode, Mode::Thinking { .. });
            let dsml_region = matches!(mode, Mode::Dsml(_))
                || matches!(mode, Mode::SkipUntil { marker }
                    if DSML_BLOCKS.iter().any(|(_, close)| *close == marker));
            let (mode, progress) = self.step(mode, &input[pos..]);
            if !thinking
                && !matches!(mode, Mode::Thinking { .. })
                && let Progress::Consumed(n) = progress
            {
                let consumed = &input[pos..pos + n];
                let visible = if self.dsml_bytes_left == DSML_MAX_INPUT_BYTES {
                    consumed.trim_start()
                } else {
                    consumed
                };
                self.dsml_bytes_left = self.dsml_bytes_left.saturating_sub(visible.len());
                if dsml_region {
                    self.note_dsml_text(consumed);
                } else if n > 0 {
                    self.dsml_tail.clear();
                }
            }
            self.mode = mode;
            match progress {
                Progress::Consumed(n) => {
                    pos += n;
                    self.consumed_bytes += n;
                }
                Progress::NeedMore => break,
            }
            if matches!(self.mode, Mode::Done) {
                pos = input.len();
            }
        }
        if pos < input.len() {
            self.pending.push_str(&input[pos..]);
        }
        while self
            .literal_spans
            .front()
            .is_some_and(|span| span.end <= self.consumed_bytes)
        {
            self.literal_spans.pop_front();
        }
        std::mem::take(&mut self.events)
    }

    /// Lock out the other streamed families once a DSML region holds one of
    /// [`DSML_HIDDEN_OPENERS`]. One substring search per opener over the
    /// consumed bytes and a short seam per step, so it stays linear.
    fn note_dsml_text(&mut self, consumed: &str) {
        const KEEP: usize = PYTHON_TAG.len() - 1;
        if AFTER_DSML_REGION
            .iter()
            .all(|family| self.locked_out.contains(family))
        {
            return;
        }
        let bytes = consumed.as_bytes();
        let mut seam = std::mem::take(&mut self.dsml_tail);
        seam.extend_from_slice(&bytes[..bytes.len().min(KEEP)]);
        let found = DSML_HIDDEN_OPENERS.iter().any(|opener| {
            consumed.contains(opener)
                || seam
                    .windows(opener.len())
                    .any(|window| window == opener.as_bytes())
        });
        if found {
            self.lock_out(AFTER_DSML_REGION);
            return;
        }
        if bytes.len() >= KEEP {
            seam.clear();
            seam.extend_from_slice(&bytes[bytes.len() - KEEP..]);
        } else {
            let excess = seam.len().saturating_sub(KEEP);
            seam.drain(..excess);
        }
        self.dsml_tail = seam;
    }

    fn is_literal_at(&self, pos: usize) -> bool {
        let absolute = self.consumed_bytes + pos;
        self.literal_spans
            .iter()
            .any(|span| span.contains(&absolute))
    }

    fn step(&mut self, mode: Mode, s: &str) -> (Mode, Progress) {
        match mode {
            Mode::Outer => self.step_outer(s),
            Mode::Thinking { closes } => step_skip_to_any(
                s,
                &closes,
                |pos| !self.is_literal_at(pos),
                |closes| Mode::Thinking { closes },
            ),
            Mode::SkipUntil { marker } => {
                let literal_close = self.literal_tool_calls && marker == TOOL_CALL_CLOSE;
                step_skip_to_any(
                    s,
                    &[marker],
                    |pos| !literal_close || !self.is_literal_at(pos),
                    |_| Mode::SkipUntil { marker },
                )
            }
            Mode::InklingHeader => match inkling::header(s) {
                inkling::Header::Invoke(_) if self.inkling_frames >= inkling::INKLING_MAX_CALLS => {
                    (Mode::Done, Progress::Consumed(0))
                }
                inkling::Header::Invoke(len) => {
                    self.inkling_frames += 1;
                    self.inkling_body_start = self.consumed_bytes + len;
                    (Mode::InklingBody, Progress::Consumed(len))
                }
                inkling::Header::Pending => (Mode::InklingHeader, Progress::NeedMore),
                inkling::Header::Other => (Mode::Outer, Progress::Consumed(0)),
            },
            Mode::InklingBody => {
                let rest = s.trim_start();
                let lead = s.len() - rest.len();
                let mode = if rest.is_empty() {
                    Mode::InklingBody
                } else if rest.starts_with('{') {
                    Mode::Json(Box::new(JsonCallState::new(
                        JsonFamily::Inkling,
                        JsonContainer::Framed(inkling::END_MESSAGE),
                        true,
                    )))
                } else {
                    Mode::SkipUntil {
                        marker: inkling::END_MESSAGE,
                    }
                };
                (mode, Progress::Consumed(lead))
            }
            Mode::InklingMissingArgs { name } => {
                let rest = s.trim_start();
                let lead = s.len() - rest.len();
                match prefix_state(rest, inkling::END_MESSAGE) {
                    Prefix::Full => {
                        let mut ctx = CallCtx {
                            gate_open: true,
                            ..Default::default()
                        };
                        self.resolve_call(&mut ctx, &name, Family::Inkling);
                        self.try_start(&mut ctx);
                        self.emit_args(&mut ctx, "{}");
                        (
                            Mode::Outer,
                            Progress::Consumed(lead + inkling::END_MESSAGE.len()),
                        )
                    }
                    Prefix::Partial => (Mode::InklingMissingArgs { name }, consumed_or_more(lead)),
                    Prefix::No => (
                        Mode::SkipUntil {
                            marker: inkling::END_MESSAGE,
                        },
                        Progress::Consumed(lead),
                    ),
                }
            }
            Mode::HermesBody => self.step_hermes_body(s),
            Mode::Json(state) => json_call::step_json(self, state, s),
            Mode::List(state) => json_call::step_list(self, state, s),
            Mode::SkipValue(state) => granite::step_skip_value(state, s),
            Mode::Mistral(state) => mistral::step_mistral(self, state, s),
            Mode::Qwen(state) => qwen::step_qwen(self, state, s),
            Mode::Dsml(state) => {
                let close = state.close;
                let prefix = capped_prefix(s, self.dsml_bytes_left);
                if !prefix.is_empty() {
                    let result = dsml::step_dsml(self, state, prefix);
                    if !matches!(result.1, Progress::NeedMore) || s.len() < self.dsml_bytes_left {
                        return result;
                    }
                }
                // No further header or invoke close can fit in the budget.
                (Mode::SkipUntil { marker: close }, Progress::Consumed(0))
            }
            Mode::Done => (Mode::Done, Progress::Consumed(s.len())),
        }
    }

    /// Visible text: find thinking blocks and tool-call openers.
    fn step_outer(&mut self, s: &str) -> (Mode, Progress) {
        let bytes = s.as_bytes();
        let mut i = 0usize;
        'scan: while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            let rest = &s[i..];
            let mut partial = false;
            let literal = self.is_literal_at(i);
            for (open, close) in THINKING_MARKER_PAIRS {
                match prefix_state(rest, open) {
                    Prefix::Full if literal => {
                        // In particular, a literal [THINK] is visible text
                        // and must not start the bare JSON list parser.
                        self.at_start = false;
                        i += open.len();
                        continue 'scan;
                    }
                    Prefix::Full => {
                        // Charge preceding visible text, but not the thinking opener.
                        if i != 0 {
                            return (Mode::Outer, Progress::Consumed(i));
                        }
                        return (
                            Mode::Thinking {
                                closes: vec![close],
                            },
                            Progress::Consumed(i + open.len()),
                        );
                    }
                    Prefix::Partial => partial = true,
                    Prefix::No => {}
                }
            }
            if literal && self.literal_tool_calls {
                // With Qwen4 tool-call provenance only the `<tool_call>`
                // control id opens a call (#3933): a spelled `<tool_call>`,
                // and any other family's opener or bare JSON, is visible text.
                if partial {
                    return (Mode::Outer, consumed_or_more(i));
                }
                self.at_start = false;
                i += rest.chars().next().map_or(1, char::len_utf8);
                continue 'scan;
            }
            // Once a Granite list owns the reply, a marker inside another
            // family's call block is that block's text, as in the final
            // parse (`granite_native::owned_regions`, #4019): step over it.
            if b == b'<' && self.granite_owner {
                for &(open, end) in &ENCLOSING_BLOCKS {
                    match prefix_state(rest, open) {
                        Prefix::Full => {
                            let next = match end {
                                BlockEnd::Marker(marker) => Mode::SkipUntil { marker },
                                BlockEnd::JsonValue => {
                                    Mode::SkipValue(granite::SkipValue::default())
                                }
                            };
                            return (next, Progress::Consumed(i + open.len()));
                        }
                        Prefix::Partial => partial = true,
                        Prefix::No => {}
                    }
                }
            }
            // A Granite list owns the reply only ahead of every other call
            // opener (#4018). Bare JSON at the start keeps it only once the
            // value shows call keys, and then the streamer reads it to the
            // end (`json_call`, #4019).
            if b == b'<' {
                for opener in PRECEDING_OPENERS {
                    match prefix_state(rest, opener) {
                        Prefix::Full => self.lock_out(&[Family::Granite]),
                        Prefix::Partial => partial = true,
                        Prefix::No => {}
                    }
                }
            }
            // A call of a family this streamer does not stream claims the
            // reply ahead of the families listed with it.
            let unstreamed: &[(&str, &[Family])] = if b == b'<' || b == b']' {
                &UNSTREAMED_OPENERS
            } else {
                &[]
            };
            for &(marker, families) in unstreamed {
                match prefix_state(rest, marker) {
                    Prefix::Full => {
                        self.lock_out(families);
                        // A first `<invoke name=` gives the reply to MiniMax
                        // M2 ahead of Hermes too (#3973).
                        if marker == MINIMAX_INVOKE && self.family.is_none() {
                            self.lock_out(&[Family::HermesJson]);
                        }
                        self.at_start = false;
                        self.opener_seen = true;
                        i += marker.len();
                        continue 'scan;
                    }
                    Prefix::Partial => partial = true,
                    Prefix::No => {}
                }
            }
            if b == b'<' {
                match prefix_state(rest, TOOL_CALL_LIST) {
                    Prefix::Full => {
                        self.at_start = false;
                        self.opener_seen = true;
                        let granite_open = self.family.is_none_or(|f| f == Family::Granite)
                            && !self.locked_out.contains(&Family::Granite);
                        let next = if granite_open {
                            self.lock_out(AFTER_GRANITE);
                            self.granite_owner = true;
                            Mode::List(json_call::ListState::granite())
                        } else {
                            Mode::SkipValue(granite::SkipValue::default())
                        };
                        return (next, Progress::Consumed(i + TOOL_CALL_LIST.len()));
                    }
                    Prefix::Partial => partial = true,
                    Prefix::No => {}
                }
            }
            // Only the family the stream committed to can add calls: the
            // final dispatcher keeps one format's calls.
            let open_to = |f: Family| {
                self.family.is_none_or(|locked| locked == f) && !self.locked_out.contains(&f)
            };
            let mut openers: Vec<(&'static str, Mode)> = Vec::with_capacity(6);
            if open_to(Family::HermesJson) || open_to(Family::Qwen3Coder) {
                openers.push((TOOL_CALL_OPEN, Mode::HermesBody));
            }
            // A bare Qwen3-Coder `<function=` block, without the `<tool_call>`
            // wrapper, is a call to `try_qwen3_coder` too (#3959). Under Qwen4
            // provenance only a structural `<tool_call>` opens a call.
            if b == b'<' && !self.literal_tool_calls && open_to(Family::Qwen3Coder) {
                openers.push((qwen::FUNCTION_OPEN, Mode::Qwen(qwen::bare_opener())));
            }
            if b == b'<' && open_to(Family::Inkling) {
                openers.push((inkling::MESSAGE, Mode::InklingHeader));
            }
            if open_to(Family::Llama3) {
                openers.push((PYTHON_TAG, Mode::List(json_call::ListState::python_tag())));
            }
            // Only a `<` can start a DSML opener, and a state is allocated
            // only for a spelling the text can still become.
            if b == b'<' && open_to(Family::DeepSeekV4) {
                for (open, close) in DSML_BLOCKS {
                    if prefix_state(rest, open) == Prefix::No {
                        continue;
                    }
                    openers.push((open, Mode::Dsml(Box::new(dsml::DsmlState::new(close)))));
                }
            }
            // A Mistral model may write prose before `[TOOL_CALLS]`; the
            // marker opens its calls until another family's opener has come
            // (`formats::mistral_call_start`, #4038).
            if (self.at_start || !self.opener_seen) && open_to(Family::Mistral) {
                openers.push((TOOL_CALLS_MARKER, Mode::Mistral(Box::default())));
            }
            for (marker, next) in openers {
                match prefix_state(rest, marker) {
                    Prefix::Full => {
                        self.at_start = false;
                        self.opener_seen = true;
                        let next = if marker == TOOL_CALL_OPEN && !self.admit_tagged_block() {
                            Mode::Done
                        } else {
                            next
                        };
                        return (next, Progress::Consumed(i + marker.len()));
                    }
                    Prefix::Partial => partial = true,
                    Prefix::No => {}
                }
            }
            if partial {
                return (Mode::Outer, consumed_or_more(i));
            }
            if self.at_start && open_to(Family::Llama3) && (b == b'{' || b == b'[') {
                self.at_start = false;
                let mode = if b == b'{' {
                    Mode::Json(Box::new(JsonCallState::new(
                        JsonFamily::Llama3,
                        JsonContainer::Single,
                        true,
                    )))
                } else {
                    Mode::List(json_call::ListState::bare())
                };
                return (mode, Progress::Consumed(i));
            }
            self.at_start = false;
            // Step over the whole character: visible text may be non-ASCII,
            // and `&s[i..]` above needs a char boundary. Every marker starts
            // with an ASCII byte, so no marker can begin mid-character.
            i += rest.chars().next().map_or(1, char::len_utf8);
        }
        (Mode::Outer, Progress::Consumed(bytes.len()))
    }

    /// After `<tool_call>`: a JSON body is Hermes, `<function=` is Qwen3-Coder,
    /// anything else (GLM-4.7 key/value grammar, ...) is not streamed.
    fn step_hermes_body(&mut self, s: &str) -> (Mode, Progress) {
        let lead = s.len() - s.trim_start().len();
        let rest = &s[lead..];
        if rest.is_empty() {
            return (Mode::HermesBody, consumed_or_more(lead));
        }
        let skip = Mode::SkipUntil {
            marker: TOOL_CALL_CLOSE,
        };
        let function_body = prefix_state(rest, qwen::FUNCTION_OPEN);
        match prefix_state(rest, MINIMAX_BODY) {
            // A first body MiniMax M2 claims gives it the reply ahead of the
            // streamed families (#3973).
            Prefix::Full if self.family.is_none() => self.lock_out(AFTER_EARLY_BLOCKS),
            Prefix::Partial => return (Mode::HermesBody, consumed_or_more(lead)),
            _ => {}
        }
        if function_body == Prefix::No && self.qwen_calls == 0 {
            self.lock_out(&[Family::Qwen3Coder]);
        }
        if rest.starts_with('{') {
            if self.family.is_some_and(|f| f != Family::HermesJson)
                || self.locked_out.contains(&Family::HermesJson)
            {
                return (skip, Progress::Consumed(lead));
            }
            let state = JsonCallState::new(
                JsonFamily::Hermes,
                JsonContainer::Framed(TOOL_CALL_CLOSE),
                false,
            );
            return (Mode::Json(Box::new(state)), Progress::Consumed(lead));
        }
        match function_body {
            Prefix::Full
                if !self.locked_out.contains(&Family::Qwen3Coder)
                    && self.family.is_none_or(|f| f == Family::Qwen3Coder) =>
            {
                (
                    Mode::Qwen(Box::default()),
                    Progress::Consumed(lead + qwen::FUNCTION_OPEN.len()),
                )
            }
            Prefix::Partial => (Mode::HermesBody, consumed_or_more(lead)),
            _ => (skip, Progress::Consumed(lead)),
        }
    }

    /// Count a `<tool_call>` block against `TAGGED_MAX_CALLS`. The final
    /// parse reads no block whose opener comes once it holds that many calls
    /// plus errors (`formats::tagged_calls_bounded`), one per well-formed
    /// block, so the block past the cap is not read here either and
    /// streaming ends (#4147). A Qwen3-Coder reply is capped by its own
    /// count of `<function=` openers.
    fn admit_tagged_block(&mut self) -> bool {
        if self.family == Some(Family::Qwen3Coder) {
            return true;
        }
        if self.tagged_blocks >= TAGGED_MAX_CALLS {
            return false;
        }
        self.tagged_blocks += 1;
        true
    }

    /// Keep `families` from adding calls from here on.
    fn lock_out(&mut self, families: &[Family]) {
        for &family in families {
            if !self.locked_out.contains(&family) {
                self.locked_out.push(family);
            }
        }
    }

    /// Resolve a parsed name through the tool filter and assign the call its
    /// index. Unknown tools get no index (the final parse drops them).
    fn resolve_call(&mut self, ctx: &mut CallCtx, raw_name: &str, family: Family) {
        let names: HashSet<&str> = self.tool_names.iter().map(String::as_str).collect();
        let Some(name) = resolve_tool_name(raw_name, &names).map(str::to_string) else {
            ctx.suppressed = true;
            return;
        };
        self.family.get_or_insert(family);
        ctx.ordinal = Some(self.ordinals);
        self.ordinals += 1;
        if self
            .specific_function
            .as_deref()
            .is_some_and(|chosen| chosen != name)
        {
            ctx.suppressed = true;
        }
        ctx.name = Some(name);
    }

    /// Give back the index a call took when its name resolved, once the call
    /// turns out to be one the final parse drops (its arguments are not an
    /// object) before it started: the next call takes the same index, as in
    /// the final parse (#4019).
    fn release_ordinal(&mut self, ctx: &mut CallCtx) {
        if ctx.started.is_none()
            && let Some(ordinal) = ctx.ordinal.take()
            && ordinal + 1 == self.ordinals
        {
            self.ordinals = ordinal;
        }
    }

    /// Record a model-supplied id. It is used only when it arrives before the
    /// call starts and no earlier call carried it (the `try_mistral_nemo`
    /// uniqueness rule); an id that arrives after `Start` is ignored because
    /// the client already holds the minted one.
    fn note_model_id(&mut self, ctx: &mut CallCtx, id: &str) {
        if !super::formats::is_valid_model_call_id(id) {
            return;
        }
        let fresh = self.seen_model_ids.insert(id.to_string());
        if fresh && ctx.started.is_none() && ctx.model_id.is_none() {
            ctx.model_id = Some(id.to_string());
        }
    }

    /// Emit `Start` (and any held argument text) once the call is allowed to.
    fn try_start(&mut self, ctx: &mut CallCtx) {
        if ctx.started.is_some() || ctx.suppressed || !ctx.gate_open {
            return;
        }
        let (Some(index), Some(name)) = (ctx.ordinal, ctx.name.clone()) else {
            return;
        };
        let id = ctx
            .model_id
            .clone()
            .unwrap_or_else(super::generate_tool_call_id);
        self.events.push(ToolCallStreamEvent::Start {
            index,
            name: name.clone(),
            id: id.clone(),
        });
        if self.family == Some(Family::Inkling) {
            self.inkling_starts.push(self.inkling_body_start);
        }
        self.calls.push(StreamedToolCall {
            index,
            name,
            id,
            sent: String::new(),
        });
        ctx.started = Some(self.calls.len() - 1);
        let held = std::mem::take(&mut ctx.held);
        if !ctx.bailed && !held.is_empty() {
            self.send(ctx, &held);
        }
    }

    /// Argument text for the current call: sent when started, held otherwise.
    fn emit_args(&mut self, ctx: &mut CallCtx, text: &str) {
        if text.is_empty() || ctx.bailed || ctx.suppressed {
            return;
        }
        if ctx.started.is_some() {
            self.send(ctx, text);
        } else if ctx.held.len() + text.len() > MAX_HELD_BYTES {
            ctx.held.clear();
            ctx.bailed = true;
        } else {
            ctx.held.push_str(text);
        }
    }

    fn send(&mut self, ctx: &CallCtx, text: &str) {
        let Some(pos) = ctx.started else {
            return;
        };
        // `contained` relies on this to roll back a panicked fragment.
        debug_assert_eq!(pos + 1, self.calls.len(), "only the newest call streams");
        let call = &mut self.calls[pos];
        call.sent.push_str(text);
        self.events.push(ToolCallStreamEvent::ArgsDelta {
            index: call.index,
            delta: text.to_string(),
        });
    }
}

/// `Consumed(at)`, or `NeedMore` when nothing before `at` can be consumed.
fn consumed_or_more(at: usize) -> Progress {
    if at == 0 {
        Progress::NeedMore
    } else {
        Progress::Consumed(at)
    }
}

/// How `s` relates to `marker`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Prefix {
    /// `s` starts with `marker`.
    Full,
    /// `s` is a proper prefix of `marker`: more input decides.
    Partial,
    No,
}

fn prefix_state(s: &str, marker: &str) -> Prefix {
    if s.starts_with(marker) {
        Prefix::Full
    } else if s.len() < marker.len() && marker.starts_with(s) {
        Prefix::Partial
    } else {
        Prefix::No
    }
}

/// Skip to the earliest eligible marker and return to `Outer`; otherwise consume
/// everything except a tail that could still start a marker.
fn step_skip_to_any(
    s: &str,
    markers: &[&'static str],
    eligible: impl Fn(usize) -> bool,
    stay: impl FnOnce(Vec<&'static str>) -> Mode,
) -> (Mode, Progress) {
    let earliest = markers
        .iter()
        .filter_map(|m| {
            s.match_indices(m)
                .find(|&(at, _)| eligible(at))
                .map(|(at, _)| at + m.len())
        })
        .min();
    if let Some(end) = earliest {
        return (Mode::Outer, Progress::Consumed(end));
    }
    let longest = markers.iter().map(|m| m.len()).max().unwrap_or(1);
    let mut keep_from = s.len().saturating_sub(longest - 1);
    while !s.is_char_boundary(keep_from) {
        keep_from -= 1;
    }
    let keep_from = (keep_from..s.len())
        .filter(|&k| s.is_char_boundary(k))
        .find(|&k| eligible(k) && markers.iter().any(|m| m.starts_with(&s[k..])))
        .unwrap_or(s.len());
    (stay(markers.to_vec()), consumed_or_more(keep_from))
}

#[cfg(test)]
#[path = "incremental_tests.rs"]
mod incremental_tests;

#[cfg(test)]
#[path = "incremental_dsml_v32_tests.rs"]
mod incremental_dsml_v32_tests;
