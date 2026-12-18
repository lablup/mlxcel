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

//! DeepSeek-V4 DSML calls for the incremental streamer (#3205).
//!
//! The arguments stream as the compact JSON object `try_deepseek_v4` builds:
//! keys in generation order, `{` sent when `<｜DSML｜invoke name="NAME">` is
//! complete and the name resolves, `}` when `</｜DSML｜invoke>` closes it. A
//! `string="true"` value streams as JSON-escaped fragments of the text
//! verbatim; any other value is held until `</｜DSML｜parameter>` and sent
//! whole after the same JSON-or-raw decode (`deepseek_v4::decode_value`).
//! Headers are read with the final parser's own matcher
//! (`deepseek_v4::match_header`) once enough text has arrived for its answer
//! to be final, and a header or held value is bounded like the Qwen3-Coder
//! one (`MAX_NAME_BYTES`, `MAX_HELD_BYTES`).
//!
//! Output the final parser would drop after its call has started (a repeated
//! parameter name, a parameter cut off by `</｜DSML｜invoke>`, an invoke cut
//! off by `</｜DSML｜tool_calls>` or by the end of the stream) stops this call's
//! deltas; the end-of-generation reconciliation then sends the parsed calls.
//! Fragments already sent for a discarded invoke cannot be retracted. Its
//! index is reserved, and later valid invokes are emitted by the final parse.
//!
//! A DeepSeek-V3.2 `<｜DSML｜function_calls>` block (#4123) is read the same
//! way; [`DsmlState::close`] is the close of the spelling that opened the
//! block, and only that close ends it, as in `try_deepseek_v4`.
//!
//! Used by: tool_calls::incremental

use std::collections::HashSet;

use super::super::deepseek_v4::{
    DSML_INVOKE_CLOSE, DSML_INVOKE_OPEN, DSML_MAX_ARGUMENT_BYTES, DSML_MAX_CALLS,
    DSML_MAX_PARAM_NAME_BYTES, DSML_MAX_PARAMS_PER_CALL, DSML_PARAM_CLOSE, DSML_PARAM_OPEN, Header,
    decode_value, match_header,
};
use super::{
    CallCtx, Family, IncrementalToolCallStreamer, MAX_HELD_BYTES, MAX_NAME_BYTES, Mode, Prefix,
    Progress, consumed_or_more, prefix_state,
};

#[derive(Debug, Default)]
enum Phase {
    /// Inside the block, between invokes.
    #[default]
    Block,
    /// After `<｜DSML｜invoke`.
    InvokeHeader,
    /// Inside an invoke, between parameters.
    Body,
    /// After `<｜DSML｜parameter`.
    ParamHeader,
    /// Inside a `string="true"` value.
    StrValue,
    /// Inside any other value.
    RawValue {
        key: String,
        string: Option<bool>,
        buf: String,
    },
    /// Inside a value the final parser does not keep (an over-long name, or
    /// past the parameter cap): only its close matters.
    SkipValue,
    /// A repeated name only invalidates the invoke if the parameter closes.
    DuplicateValue,
}

/// One DSML block (`<｜DSML｜tool_calls>` or `<｜DSML｜function_calls>`)
/// being read.
#[derive(Debug)]
pub(super) struct DsmlState {
    /// The close of the block spelling that opened this block.
    pub(super) close: &'static str,
    phase: Phase,
    ctx: CallCtx,
    keys: HashSet<String>,
    params_seen: usize,
    params_emitted: usize,
    arg_bytes: usize,
}

impl DsmlState {
    /// A block opened by the spelling whose close is `close`.
    pub(super) fn new(close: &'static str) -> Self {
        Self {
            close,
            phase: Phase::default(),
            ctx: CallCtx::default(),
            keys: HashSet::new(),
            params_seen: 0,
            params_emitted: 0,
            arg_bytes: 0,
        }
    }
}

pub(super) fn step_dsml(
    st: &mut IncrementalToolCallStreamer,
    mut state: Box<DsmlState>,
    s: &str,
) -> (Mode, Progress) {
    let close = state.close;
    match std::mem::take(&mut state.phase) {
        Phase::Block => match scan(s, &[DSML_INVOKE_OPEN, close]) {
            Scan::Found(at, marker) if marker == DSML_INVOKE_OPEN => {
                state.phase = Phase::InvokeHeader;
                (Mode::Dsml(state), Progress::Consumed(at + marker.len()))
            }
            Scan::Found(at, marker) => (Mode::Outer, Progress::Consumed(at + marker.len())),
            Scan::Partial(at) => {
                state.phase = Phase::Block;
                (Mode::Dsml(state), consumed_or_more(at))
            }
            Scan::None => {
                state.phase = Phase::Block;
                (Mode::Dsml(state), Progress::Consumed(s.len()))
            }
        },
        Phase::InvokeHeader => {
            match match_header(s, 0, false) {
                Header::Incomplete => undecided(state, Phase::InvokeHeader, s),
                // `try_deepseek_v4` rescans after the opener; so does this.
                Header::NoMatch => {
                    state.phase = Phase::Block;
                    (Mode::Dsml(state), Progress::Consumed(0))
                }
                Header::Match { name, end, .. } => {
                    state.ctx = CallCtx::default();
                    state.keys.clear();
                    state.params_seen = 0;
                    state.params_emitted = 0;
                    state.arg_bytes = 0;
                    st.resolve_call(&mut state.ctx, &name, Family::DeepSeekV4);
                    // In the last argument-sized window the input cutoff may
                    // bisect even a normal invoke. Keep its events private
                    // until its close proves it belongs to the parsed prefix.
                    state.ctx.gate_open = st.dsml_bytes_left - end > DSML_MAX_ARGUMENT_BYTES;
                    st.try_start(&mut state.ctx);
                    st.emit_args(&mut state.ctx, "{");
                    state.phase = Phase::Body;
                    (Mode::Dsml(state), Progress::Consumed(end))
                }
            }
        }
        Phase::Body => match scan(s, &[DSML_PARAM_OPEN, DSML_INVOKE_CLOSE, close]) {
            Scan::Found(at, marker) if marker == DSML_PARAM_OPEN => {
                state.phase = Phase::ParamHeader;
                (Mode::Dsml(state), Progress::Consumed(at + marker.len()))
            }
            Scan::Found(at, marker) if marker == DSML_INVOKE_CLOSE => {
                finish_invoke(st, state, at + marker.len())
            }
            Scan::Found(at, marker) => discard_invoke(st, &state, at + marker.len()),
            Scan::Partial(at) => {
                state.phase = Phase::Body;
                (Mode::Dsml(state), consumed_or_more(at))
            }
            Scan::None => {
                state.phase = Phase::Body;
                (Mode::Dsml(state), Progress::Consumed(s.len()))
            }
        },
        Phase::ParamHeader => match match_header(s, 0, true) {
            Header::Incomplete => undecided(state, Phase::ParamHeader, s),
            Header::NoMatch => {
                state.phase = Phase::Body;
                (Mode::Dsml(state), Progress::Consumed(0))
            }
            Header::Match { name, string, end } => {
                open_param(st, &mut state, name, string);
                (Mode::Dsml(state), Progress::Consumed(end))
            }
        },
        phase @ (Phase::StrValue
        | Phase::RawValue { .. }
        | Phase::SkipValue
        | Phase::DuplicateValue) => step_value(st, state, phase, s),
    }
}

/// Start reading a parameter whose header matched.
fn open_param(
    st: &mut IncrementalToolCallStreamer,
    state: &mut DsmlState,
    key: String,
    string: Option<bool>,
) {
    state.params_seen += 1;
    if state.params_seen > DSML_MAX_PARAMS_PER_CALL || key.len() > DSML_MAX_PARAM_NAME_BYTES {
        // Past the cap the final parser stops reading parameters; an
        // over-long name it skips. Neither reaches the arguments.
        state.phase = Phase::SkipValue;
        return;
    }
    if !state.keys.insert(key.clone()) {
        state.phase = Phase::DuplicateValue;
        return;
    }
    state.arg_bytes = state.arg_bytes.saturating_add(key.len());
    state.phase = if string == Some(true) {
        let open = format!("{}{}:\"", separator(state), json_string(&key));
        st.emit_args(&mut state.ctx, &open);
        Phase::StrValue
    } else {
        Phase::RawValue {
            key,
            string,
            buf: String::new(),
        }
    };
}

/// Value text up to `</｜DSML｜parameter>`. An invoke or block close that comes
/// first cuts the parameter off, and the final parser does not keep it.
fn step_value(
    st: &mut IncrementalToolCallStreamer,
    mut state: Box<DsmlState>,
    mut phase: Phase,
    s: &str,
) -> (Mode, Progress) {
    let (text_end, found, keep_from) =
        match scan(s, &[DSML_PARAM_CLOSE, DSML_INVOKE_CLOSE, state.close]) {
            Scan::Found(at, marker) => (at, Some((marker, at + marker.len())), None),
            Scan::Partial(at) => (at, None, Some(at)),
            Scan::None => (s.len(), None, None),
        };
    absorb(st, &mut state, &mut phase, &s[..text_end]);
    let Some((marker, end)) = found else {
        state.phase = phase;
        let progress = match keep_from {
            Some(at) => consumed_or_more(at),
            None => Progress::Consumed(s.len()),
        };
        return (Mode::Dsml(state), progress);
    };
    if marker == DSML_PARAM_CLOSE {
        if matches!(phase, Phase::DuplicateValue) {
            return discard_invoke(st, &state, end);
        }
        close_value(st, &mut state, phase);
        state.phase = Phase::Body;
        return (Mode::Dsml(state), Progress::Consumed(end));
    }
    // A string value has already streamed part of a parameter the final parse
    // will not have; a held value is simply dropped, as the final parse drops it.
    if matches!(phase, Phase::StrValue) {
        state.ctx.bailed = true;
    }
    if marker == DSML_INVOKE_CLOSE {
        return finish_invoke(st, state, end);
    }
    discard_invoke(st, &state, end)
}

fn absorb(
    st: &mut IncrementalToolCallStreamer,
    state: &mut DsmlState,
    phase: &mut Phase,
    text: &str,
) {
    if text.is_empty() {
        return;
    }
    match phase {
        Phase::StrValue => {
            state.arg_bytes = state.arg_bytes.saturating_add(text.len());
            if state.arg_bytes > DSML_MAX_ARGUMENT_BYTES {
                // The final parser stops before a parameter that crosses the
                // argument cap; this one has partly streamed. It reads no
                // later parameter either, so a repeated name after this point
                // must not discard the call the final parser keeps.
                state.ctx.bailed = true;
                state.params_seen = DSML_MAX_PARAMS_PER_CALL;
                return;
            }
            st.emit_args(&mut state.ctx, &json_string_body(text));
        }
        Phase::RawValue { buf, .. } => {
            if buf.len() + text.len() > MAX_HELD_BYTES {
                buf.clear();
                state.ctx.bailed = true;
            } else {
                buf.push_str(text);
            }
        }
        _ => {}
    }
}

fn close_value(st: &mut IncrementalToolCallStreamer, state: &mut DsmlState, phase: Phase) {
    match phase {
        Phase::StrValue => st.emit_args(&mut state.ctx, "\""),
        Phase::RawValue { key, string, buf } => {
            state.arg_bytes = state.arg_bytes.saturating_add(buf.len());
            if state.arg_bytes > DSML_MAX_ARGUMENT_BYTES {
                // Dropped by the final parser too, along with every later
                // parameter of this invoke.
                state.params_seen = DSML_MAX_PARAMS_PER_CALL;
                return;
            }
            let value = serde_json::to_string(&decode_value(&buf, string))
                .unwrap_or_else(|_| "null".to_string());
            let member = format!("{}{}:{value}", separator(state), json_string(&key));
            st.emit_args(&mut state.ctx, &member);
        }
        _ => {}
    }
}

fn finish_invoke(
    st: &mut IncrementalToolCallStreamer,
    mut state: Box<DsmlState>,
    consumed: usize,
) -> (Mode, Progress) {
    state.ctx.gate_open = true;
    st.try_start(&mut state.ctx);
    st.emit_args(&mut state.ctx, "}");
    st.dsml_calls += 1;
    if st.dsml_calls >= DSML_MAX_CALLS {
        return (Mode::Done, Progress::Consumed(consumed));
    }
    state.phase = Phase::Block;
    (Mode::Dsml(state), Progress::Consumed(consumed))
}

/// Stop speculation when an invoke cannot survive the final parse.
fn discard_invoke(
    st: &mut IncrementalToolCallStreamer,
    state: &DsmlState,
    consumed: usize,
) -> (Mode, Progress) {
    st.discarded_index = state.ctx.started.map(|pos| st.calls[pos].index);
    (Mode::Done, Progress::Consumed(consumed))
}

fn undecided(mut state: Box<DsmlState>, phase: Phase, s: &str) -> (Mode, Progress) {
    if s.len() > MAX_NAME_BYTES {
        return (Mode::Done, Progress::Consumed(s.len()));
    }
    state.phase = phase;
    (Mode::Dsml(state), Progress::NeedMore)
}

/// `,` before every member but the first; counts the member.
fn separator(state: &mut DsmlState) -> &'static str {
    let first = state.params_emitted == 0;
    state.params_emitted += 1;
    if first { "" } else { "," }
}

fn json_string(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_string())
}

/// `text` JSON-escaped, without the surrounding quotes. Escaping is per
/// character, so fragments escaped one by one concatenate to the escape of
/// the whole value.
fn json_string_body(text: &str) -> String {
    let quoted = json_string(text);
    quoted[1..quoted.len() - 1].to_string()
}

enum Scan {
    /// The earliest marker starts at this byte.
    Found(usize, &'static str),
    /// The text from this byte on could still start a marker.
    Partial(usize),
    None,
}

/// The earliest of `markers` in `s`. Every DSML marker starts with `<`, so
/// only `<` positions are candidates, and each is looked at once.
fn scan(s: &str, markers: &[&'static str]) -> Scan {
    let mut from = 0usize;
    while let Some(offset) = s[from..].find('<') {
        let at = from + offset;
        let rest = &s[at..];
        if let Some(marker) = markers
            .iter()
            .find(|m| prefix_state(rest, m) == Prefix::Full)
        {
            return Scan::Found(at, marker);
        }
        if markers
            .iter()
            .any(|m| prefix_state(rest, m) == Prefix::Partial)
        {
            return Scan::Partial(at);
        }
        from = at + 1;
    }
    Scan::None
}
