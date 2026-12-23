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

//! JSON-bodied calls for the incremental streamer: Inkling, Hermes, Llama 3 (single
//! object or list) and the Mistral `[TOOL_CALLS] [{..}]` list.
//!
//! An object-valued `arguments` member streams as the raw bytes of the member,
//! which is exactly the text the final parsers keep (`formats::arguments_text`
//! slices the same member with the same scanner). A string-valued one is held
//! until it closes and sent decoded, as the final parsers unwrap it. Any other
//! value is not streamed; the final emission sends it.
//!
//! A call starts only once its arguments are known to be an object: an object
//! value that has started, or a string value that closed and encodes one
//! (#4019). The final parsers drop any other element, so starting it earlier
//! would stream a call they never return, and shift the index of every call
//! after it. An element dropped that way gives its index back. A call the
//! reply ends inside is kept by the final parse (`json_calls::cut_off_call`).
//!
//! Bare JSON (no `<|python_tag|>`) is read but never streamed (#4084): the
//! final parse takes it as calls only when it is the whole reply
//! (`formats::try_llama3`), and any later fragment can still add text after
//! it. The stream filter holds the same value back as content until end of
//! stream (`stream_filter_lead_json`), and the final emission sends the
//! calls once the reply is known to be only that value.
//!
//! Used by: tool_calls::incremental

use super::super::formats::{LLAMA3_MAX_CALLS, MISTRAL_MAX_CALLS};
use super::super::granite_native::GRANITE_NATIVE_MAX_CALLS;
use super::super::json_calls::CallObject;
use super::super::json_scan::{ObjectStep, ObjectWalker, ValueKind};
use super::{
    CallCtx, Family, IncrementalToolCallStreamer, MAX_HELD_BYTES, MAX_NAME_BYTES, Mode, Progress,
};

/// Longest model-supplied id held; valid ids are at most 64 bytes.
const MAX_ID_BYTES: usize = 128;

/// Which keys a call object uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum JsonFamily {
    /// `{"name", "arguments"}` inside `<tool_call>`.
    Hermes,
    Inkling,
    /// `{"name", "parameters" | "arguments"}`, `parameters` preferred.
    Llama3,
    /// `{"name", "arguments", "id"}` inside `[TOOL_CALLS] [..]`.
    MistralList,
    /// `{"name", "arguments"}` after Granite 3.x's `<|tool_call|>` (#4018).
    Granite,
}

impl JsonFamily {
    fn family(self) -> Family {
        match self {
            Self::Inkling => Family::Inkling,
            Self::Hermes => Family::HermesJson,
            Self::Llama3 => Family::Llama3,
            Self::MistralList => Family::Mistral,
            Self::Granite => Family::Granite,
        }
    }
}

/// Where control returns once the call object closes.
#[derive(Debug)]
pub(super) enum JsonContainer {
    /// Skip to the frame's closing marker before scanning for another call.
    Framed(&'static str),
    /// The only call (bare Llama 3 JSON or `<|python_tag|>{..}`).
    Single,
    /// The single object of a Granite `<|tool_call|>` block: visible text,
    /// and further blocks, may follow it.
    Region,
    /// An element of a call list.
    ListElement(ListState),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Member {
    Other,
    Name,
    Args,
    Id,
}

/// What happens to the bytes of the member value being read.
#[derive(Debug)]
enum Sink {
    None,
    /// Held (name, id, string arguments); `start` is the offset in the
    /// current slice, `carry` the text from earlier slices.
    Capture {
        carry: String,
        start: Option<usize>,
        limit: usize,
        overflow: bool,
    },
    /// Object arguments, sent as they arrive; `start` as above.
    Stream {
        start: Option<usize>,
    },
}

/// One call object being read.
#[derive(Debug)]
pub(super) struct JsonCallState {
    walker: ObjectWalker,
    family: JsonFamily,
    container: JsonContainer,
    ctx: CallCtx,
    member: Member,
    sink: Sink,
    args_key: Option<&'static str>,
    name_seen: bool,
    /// Inkling rejects non-object args; reserve no index until the type is known.
    pending_name: Option<String>,
    /// Validate the whole body before synthesizing missing args. Dropped as
    /// soon as the args key appears, so normal calls do not buffer arguments.
    inkling_body: Option<String>,
    /// Bare JSON: a value that never shows call keys is prose, and the text
    /// after it is scanned again (#4019).
    gate_on_args: bool,
    /// The arguments are an object the final parse accepts; `Start` waits
    /// for it (#4019).
    args_valid: bool,
    /// A `name` key and an arguments key were seen: bare JSON is a call
    /// attempt (#4019, `json_calls::leading_value_is_call`).
    name_key: bool,
    args_key_seen: bool,
}

impl JsonCallState {
    pub(super) fn new(family: JsonFamily, container: JsonContainer, gate_on_args: bool) -> Self {
        Self {
            walker: ObjectWalker::new(),
            family,
            container,
            // Bare JSON is a call only as the whole reply, which is known
            // at end of stream alone: its calls are never streamed, and the
            // final emission sends them (#4084). They keep their index.
            ctx: CallCtx {
                suppressed: gate_on_args && family == JsonFamily::Llama3,
                ..CallCtx::default()
            },
            member: Member::Other,
            sink: Sink::None,
            args_key: None,
            name_seen: false,
            pending_name: None,
            inkling_body: (family == JsonFamily::Inkling).then(String::new),
            gate_on_args,
            args_valid: false,
            name_key: false,
            args_key_seen: false,
        }
    }

    /// Whether the value showed a `name` and an arguments key.
    fn has_call_keys(&self) -> bool {
        self.name_key && self.args_key_seen
    }

    fn retain_inkling_body(&mut self, fragment: &str) {
        if let Some(body) = &mut self.inkling_body {
            if fragment.len() <= MAX_HELD_BYTES - body.len() {
                body.push_str(fragment);
            } else {
                self.inkling_body = None;
            }
        }
    }

    /// Classify a member key, mirroring which value the final parser reads.
    fn classify(&mut self, key: Option<String>) -> Member {
        let Some(key) = key else {
            return Member::Other;
        };
        match key.as_str() {
            "name" => self.name_key = true,
            "parameters" | "arguments" => self.args_key_seen = true,
            _ => {}
        }
        match (self.family, key.as_str()) {
            // A repeated key keeps its first value on both paths
            // (`json_calls::CallObject`, #4040): the streamer has acted on
            // it already, so the repeat is skipped.
            (_, "name") if self.name_seen => Member::Other,
            (_, "name") => Member::Name,
            (JsonFamily::Llama3, "parameters") => match self.args_key {
                None => {
                    self.args_key = Some("parameters");
                    Member::Args
                }
                // The first of `parameters` and `arguments` holds them.
                Some(_) => Member::Other,
            },
            // A repeated `args` keeps its first value, as `inkling::parse_call`
            // reads it (#4040).
            (JsonFamily::Inkling, "args") => {
                self.inkling_body = None;
                if self.args_key.replace("args").is_some() {
                    return Member::Other;
                }
                Member::Args
            }
            (JsonFamily::Inkling, _) => Member::Other,
            (_, "arguments") => match self.args_key {
                None => {
                    self.args_key = Some("arguments");
                    Member::Args
                }
                Some(_) => Member::Other,
            },
            (JsonFamily::MistralList, "id") => Member::Id,
            _ => Member::Other,
        }
    }

    fn capture(limit: usize, start: usize) -> Sink {
        Sink::Capture {
            carry: String::new(),
            start: Some(start),
            limit,
            overflow: false,
        }
    }
}

/// Read a call object; returns the next mode once it closes.
pub(super) fn step_json(
    st: &mut IncrementalToolCallStreamer,
    mut state: Box<JsonCallState>,
    s: &str,
) -> (Mode, Progress) {
    // Special-token framing takes precedence even inside malformed JSON.
    // Never emit a partial end marker as argument text.
    let s = if state.family == JsonFamily::Inkling {
        let end = super::inkling::END_MESSAGE;
        if s.starts_with(end) {
            return (Mode::Outer, Progress::Consumed(end.len()));
        }
        let body_end = s.find(end).unwrap_or_else(|| {
            s.rfind('<')
                .filter(|&pos| end.starts_with(&s[pos..]))
                .unwrap_or(s.len())
        });
        if body_end == 0 {
            return (Mode::Json(state), Progress::NeedMore);
        }
        &s[..body_end]
    } else {
        s
    };
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if state.family == JsonFamily::Inkling
            && !state.ctx.gate_open
            && matches!(state.sink, Sink::Stream { .. })
        {
            match bytes[i] {
                b' ' | b'\t' | b'\r' | b'\n' => {}
                b'"' | b'}' => {
                    state.ctx.gate_open = true;
                    if let Some(name) = state.pending_name.take() {
                        st.resolve_call(&mut state.ctx, &name, Family::Inkling);
                    }
                    st.try_start(&mut state.ctx);
                }
                _ => {
                    return (
                        Mode::SkipUntil {
                            marker: super::inkling::END_MESSAGE,
                        },
                        Progress::Consumed(i),
                    );
                }
            }
        }
        match state.walker.push(bytes[i]) {
            ObjectStep::Skip | ObjectStep::ValueByte => {}
            ObjectStep::Key => {
                let key = state.walker.key();
                state.member = state.classify(key);
            }
            ObjectStep::ValueStart(kind) => value_start(st, &mut state, kind, i),
            ObjectStep::ValueEnd => value_end(st, &mut state, s, i + 1),
            ObjectStep::ValueEndBefore => {
                value_end(st, &mut state, s, i);
                // The byte was not consumed; push it again.
                continue;
            }
            ObjectStep::ObjectEnd => {
                if state.family == JsonFamily::Inkling && state.args_key.is_none() {
                    state.retain_inkling_body(&s[..=i]);
                    let Some(body) = state.inkling_body.take() else {
                        // Cannot establish this call's ordinal. Reconcile the
                        // remaining siblings at final parse rather than reorder.
                        return (Mode::Done, Progress::Consumed(i + 1));
                    };
                    // The first `name`, as the final parse reads it (#4040).
                    let name = serde_json::from_str::<serde_json::Value>(&body)
                        .ok()
                        .and_then(|v| {
                            CallObject::new(&v, Some(&body))
                                .member("name")?
                                .as_str()
                                .map(str::to_owned)
                        });
                    if let Some(name) = name {
                        return (Mode::InklingMissingArgs { name }, Progress::Consumed(i + 1));
                    }
                }
                if state.family != JsonFamily::Inkling && !state.args_valid {
                    st.release_ordinal(&mut state.ctx);
                }
                let next = after_object(*state);
                return (next, Progress::Consumed(i + 1));
            }
            ObjectStep::Invalid => {
                let next = match state.container {
                    JsonContainer::Framed(marker) => Mode::SkipUntil { marker },
                    // Bare JSON that is not a call is prose: scan from the
                    // rejected byte, which may start an opener (#4019).
                    _ if state.is_bare_prose() => {
                        return (Mode::Outer, Progress::Consumed(i));
                    }
                    _ => Mode::Done,
                };
                // The rejected byte may lead a multi-byte character; consume
                // the whole character so the next step starts on a boundary.
                return (next, Progress::Consumed(char_end(s, i)));
            }
        }
        i += 1;
    }
    state.retain_inkling_body(s);
    // Carry the open value over to the next fragment.
    match &mut state.sink {
        Sink::Stream { start } => {
            if let Some(from) = start.take() {
                st.emit_args(&mut state.ctx, &s[from..]);
            }
            *start = Some(0);
        }
        Sink::Capture {
            carry,
            start,
            limit,
            overflow,
        } => {
            let from = start.take().unwrap_or(0);
            if carry.len() + (s.len() - from) > *limit {
                *overflow = true;
                carry.clear();
            } else if !*overflow {
                carry.push_str(&s[from..]);
            }
            *start = Some(0);
        }
        Sink::None => {}
    }
    (Mode::Json(state), Progress::Consumed(s.len()))
}

/// The end of the character that starts at byte `at` of `s`.
fn char_end(s: &str, at: usize) -> usize {
    at + s[at..].chars().next().map_or(1, char::len_utf8)
}

fn value_start(
    st: &mut IncrementalToolCallStreamer,
    state: &mut JsonCallState,
    kind: ValueKind,
    at: usize,
) {
    state.sink = match (state.member, kind) {
        (Member::Name, ValueKind::String) => JsonCallState::capture(MAX_NAME_BYTES * 2, at),
        (Member::Id, ValueKind::String) => JsonCallState::capture(MAX_ID_BYTES, at),
        (Member::Args, _) => {
            if state.family == JsonFamily::Inkling {
                if kind != ValueKind::Object {
                    state.ctx.suppressed = true;
                    state.pending_name = None;
                    return;
                }
            } else if kind == ValueKind::Object {
                state.args_valid = true;
                state.ctx.gate_open = true;
                st.try_start(&mut state.ctx);
            }
            match kind {
                ValueKind::Object => Sink::Stream { start: Some(at) },
                ValueKind::String => JsonCallState::capture(MAX_HELD_BYTES, at),
                // An array or scalar is re-serialized by the final parser.
                ValueKind::Array | ValueKind::Scalar => {
                    state.ctx.bailed = true;
                    Sink::None
                }
            }
        }
        (Member::Name, _) => {
            // A non-string name: the final parser drops the call.
            state.name_seen = true;
            state.ctx.suppressed = true;
            Sink::None
        }
        _ => Sink::None,
    };
}

/// The member value ended just before byte `end` of `s`.
fn value_end(st: &mut IncrementalToolCallStreamer, state: &mut JsonCallState, s: &str, end: usize) {
    let sink = std::mem::replace(&mut state.sink, Sink::None);
    match sink {
        Sink::None => {}
        Sink::Stream { start } => {
            let from = start.unwrap_or(0);
            st.emit_args(&mut state.ctx, &s[from..end]);
        }
        Sink::Capture {
            mut carry,
            start,
            limit,
            overflow,
        } => {
            let from = start.unwrap_or(0);
            let overflow = overflow || carry.len() + (end - from) > limit;
            if !overflow {
                carry.push_str(&s[from..end]);
            }
            let decoded = if overflow {
                None
            } else {
                serde_json::from_str::<String>(&carry).ok()
            };
            finish_capture(st, state, decoded);
        }
    }
    state.member = Member::Other;
}

fn finish_capture(
    st: &mut IncrementalToolCallStreamer,
    state: &mut JsonCallState,
    decoded: Option<String>,
) {
    match state.member {
        Member::Name => {
            state.name_seen = true;
            match decoded {
                Some(name) if state.family == JsonFamily::Inkling && !state.ctx.gate_open => {
                    if !state.ctx.suppressed {
                        state.pending_name = Some(name);
                    }
                }
                Some(name) => {
                    st.resolve_call(&mut state.ctx, &name, state.family.family());
                    st.try_start(&mut state.ctx);
                }
                None => state.ctx.suppressed = true,
            }
        }
        Member::Id => {
            if let Some(id) = decoded {
                st.note_model_id(&mut state.ctx, &id);
            }
        }
        Member::Args => match decoded {
            Some(text) if state.family == JsonFamily::Inkling => {
                st.emit_args(&mut state.ctx, &text)
            }
            // A string that encodes an object is the arguments; the call
            // starts now, with the decoded text (#4019).
            Some(text) if super::super::json_calls::is_argument_object(&text) => {
                st.emit_args(&mut state.ctx, &text);
                state.args_valid = true;
                state.ctx.gate_open = true;
                st.try_start(&mut state.ctx);
            }
            _ => state.ctx.bailed = true,
        },
        Member::Other => {}
    }
}

fn after_object(state: JsonCallState) -> Mode {
    let prose = state.is_bare_prose();
    let call_keys = state.has_call_keys();
    match state.container {
        JsonContainer::Framed(marker) => Mode::SkipUntil { marker },
        JsonContainer::Single if prose => Mode::Outer,
        JsonContainer::Single => Mode::Done,
        JsonContainer::Region => Mode::Outer,
        JsonContainer::ListElement(mut list) => {
            list.phase = ListPhase::After;
            list.calls |= call_keys;
            Mode::List(list)
        }
    }
}

impl JsonCallState {
    /// Bare JSON that has shown no call keys, in itself or (for a list
    /// element) an earlier element: prose to the streamer, as the final
    /// parse reads it (`json_calls::leading_value_is_call`, #4019).
    fn is_bare_prose(&self) -> bool {
        self.gate_on_args
            && !self.has_call_keys()
            && match &self.container {
                JsonContainer::ListElement(list) => !list.calls,
                _ => true,
            }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ListPhase {
    /// After `<|python_tag|>`: one object, or a list.
    Lead,
    /// Expect the opening `[`.
    Open,
    /// Expect an element or `]`.
    Element,
    /// Expect `,` or `]`.
    After,
}

/// A list of call objects (or the value after `<|python_tag|>`).
#[derive(Debug)]
pub(super) struct ListState {
    family: JsonFamily,
    gate_on_args: bool,
    phase: ListPhase,
    /// A Granite `<|tool_call|>` block: the visible text after the value is
    /// scanned again, as is the text after a marker that no value follows.
    reopen: bool,
    /// An element so far showed call keys (bare JSON, #4019).
    calls: bool,
}

impl ListState {
    pub(super) fn python_tag() -> Self {
        Self {
            family: JsonFamily::Llama3,
            gate_on_args: false,
            phase: ListPhase::Lead,
            reopen: false,
            calls: false,
        }
    }

    pub(super) fn bare() -> Self {
        Self {
            family: JsonFamily::Llama3,
            gate_on_args: true,
            phase: ListPhase::Open,
            reopen: false,
            calls: false,
        }
    }

    pub(super) fn mistral() -> Self {
        Self {
            family: JsonFamily::MistralList,
            gate_on_args: false,
            phase: ListPhase::Open,
            reopen: false,
            calls: false,
        }
    }

    /// After Granite 3.x's `<|tool_call|>`: a list, or one object (#4018).
    pub(super) fn granite() -> Self {
        Self {
            family: JsonFamily::Granite,
            gate_on_args: false,
            phase: ListPhase::Lead,
            reopen: true,
            calls: false,
        }
    }
}

/// Count a list element against its family's cap. The final parse reads
/// that many elements of a reply's lists and no more (`formats::try_llama3`,
/// `granite_native::try_granite_native`, `formats::try_mistral_nemo`), so
/// streaming ends at the element past the cap (#4147).
fn admit_element(st: &mut IncrementalToolCallStreamer, family: JsonFamily) -> bool {
    let max = match family {
        JsonFamily::Llama3 => LLAMA3_MAX_CALLS,
        JsonFamily::Granite => GRANITE_NATIVE_MAX_CALLS,
        JsonFamily::MistralList => MISTRAL_MAX_CALLS,
        JsonFamily::Hermes | JsonFamily::Inkling => return true,
    };
    if st.list_elements >= max {
        return false;
    }
    st.list_elements += 1;
    true
}

pub(super) fn step_list(
    st: &mut IncrementalToolCallStreamer,
    mut list: ListState,
    s: &str,
) -> (Mode, Progress) {
    let lead = s.len() - s.trim_start().len();
    let Some(&b) = s.as_bytes().get(lead) else {
        return (Mode::List(list), Progress::Consumed(lead));
    };
    if b == b'{'
        && matches!(list.phase, ListPhase::Lead | ListPhase::Element)
        && !admit_element(st, list.family)
    {
        return (Mode::Done, Progress::Consumed(s.len()));
    }
    match (list.phase, b) {
        (ListPhase::Lead, b'{') => {
            let container = if list.reopen {
                JsonContainer::Region
            } else {
                JsonContainer::Single
            };
            let state = JsonCallState::new(list.family, container, list.gate_on_args);
            (Mode::Json(Box::new(state)), Progress::Consumed(lead))
        }
        // The Granite list closed: scan the text after it for more calls.
        (ListPhase::Element | ListPhase::After, b']') if list.reopen => {
            (Mode::Outer, Progress::Consumed(lead + 1))
        }
        (ListPhase::Lead | ListPhase::Open, b'[') | (ListPhase::After, b',') => {
            list.phase = ListPhase::Element;
            (Mode::List(list), Progress::Consumed(lead + 1))
        }
        (ListPhase::Element, b'{') => {
            let state = JsonCallState::new(
                list.family,
                JsonContainer::ListElement(ListState {
                    family: list.family,
                    gate_on_args: list.gate_on_args,
                    phase: ListPhase::After,
                    reopen: list.reopen,
                    calls: list.calls,
                }),
                list.gate_on_args,
            );
            (Mode::Json(Box::new(state)), Progress::Consumed(lead))
        }
        // No value follows the Granite marker: the text after it is prose.
        (ListPhase::Lead, _) if list.reopen => (Mode::Outer, Progress::Consumed(lead)),
        // A bare list with no call keys is prose: scan on from here (#4019).
        _ if list.gate_on_args && !list.calls => (Mode::Outer, Progress::Consumed(lead)),
        _ => (Mode::Done, Progress::Consumed(s.len())),
    }
}
