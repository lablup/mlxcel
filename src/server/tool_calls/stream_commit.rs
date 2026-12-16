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

//! The calls a streaming client already holds bind the final parse (#4084).
//!
//! The incremental streamer ([`IncrementalToolCallStreamer`]) sends a call's
//! name and arguments while the reply is still arriving, and a `Start` cannot
//! be retracted. The format dispatcher (`parser::parse_reply`) reads the
//! whole reply, so text that arrives after a streamed call can change its
//! answer: a Harmony header, a Kimi K3 marker or another family's block later
//! in the reply claims it, and the call the client was handed is gone from
//! the final result (or has other arguments). A streaming client would then
//! run a call a non-streaming client never sees.
//!
//! So the parse replays the reply through the streamer, exactly as the
//! streaming routes feed it, and reconciles the dispatcher's calls with what
//! the replay sent (the routes' own `plan_final`). When they agree, which is
//! every reply a model writes in one format, nothing changes. When the
//! stream sent a call the dispatcher does not return, or complete arguments
//! the dispatcher reads differently, the calls the stream sent are the
//! reply's calls, on the streamed and the non-streamed path alike: the first
//! call a reply completes in a streamed format decides its family, as it
//! does on the wire.
//!
//! A call whose streamed arguments are not one whole JSON value is an
//! unfinished fragment: the streamer bailed at an argument cap
//! (`incremental::dsml`), or another family's markup cut the call off before
//! it closed (`<function=f><parameter=a>1</parameter><|channel|>final...`,
//! where the streamer sent `{"a":1` and then the foreign markup as argument
//! text). A fragment is not a value a client can run, so it never binds the
//! parse: a call both sides return keeps the parsed arguments, and a
//! fragment the dispatcher does not return is neither a disagreement nor one
//! of the reply's calls. The streaming routes close such a call as they did
//! before (Responses marks it `incomplete`).
//!
//! With a named `tool_choice` the routes stream only the chosen function's
//! calls (`specific_function`), so only those can bind: a call of another
//! function a client never received is no disagreement. Binding to it would
//! hand the reply to a family whose calls the route then filters out, and
//! the chosen call the dispatcher found would be lost on both paths. The
//! replay itself streams every call, so the calls it binds keep the indices
//! the route's stream gave them.
//!
//! Bare JSON is not part of this: it is a call only as the whole reply
//! (`formats::try_llama3`), so the streamer never sends it
//! (`incremental::json_call`) and there is nothing to bind.
//!
//! Used by: tool_calls::parser (`parse_with_origins`)

use std::borrow::Cow;

use super::incremental::{FinalPlan, IncrementalToolCallStreamer};
use super::types::{ParsedToolCall, ToolCallParseResult};
use crate::server::qwen4_output_markers::replay_provenance;
use crate::server::types::request::Tool;

/// Feed `raw_output` to a streamer the way the streaming routes do. Inside a
/// Qwen4 parse scope `raw_output` is the masked reply: the replay feeds the
/// unmasked one, literal outside the ranges a control token produced
/// (`ThinkControls::feed_streamer`).
fn replay(raw_output: &str, tools: &[Tool], primed: bool) -> IncrementalToolCallStreamer {
    let mut streamer = IncrementalToolCallStreamer::new(tools, None, primed);
    let Some(provenance) = replay_provenance() else {
        streamer.feed(raw_output);
        return streamer;
    };
    streamer.set_literal_tool_calls(provenance.tool_calls);
    let raw = unmasked(raw_output, provenance.mark);
    let mut pos = 0;
    for range in provenance.controls.iter() {
        let (start, end) = (range.start.max(pos), range.end.min(raw.len()));
        if start >= end || !raw.is_char_boundary(start) || !raw.is_char_boundary(end) {
            continue;
        }
        streamer.feed_literal(&raw[pos..start]);
        streamer.feed(&raw[start..end]);
        pos = end;
    }
    streamer.feed_literal(&raw[pos..]);
    streamer
}

/// Whether `text` is one whole JSON value, as complete arguments are.
fn is_complete_json(text: &str) -> bool {
    serde_json::from_str::<serde::de::IgnoredAny>(text).is_ok()
}

fn unmasked(text: &str, mark: Option<char>) -> Cow<'_, str> {
    match mark {
        Some(mark) if text.contains(mark) => Cow::Owned(text.replace(mark, "")),
        _ => Cow::Borrowed(text),
    }
}

/// Make `result`'s calls the ones a streaming client holds when the two
/// disagree. `origins` are the Inkling frame origins of `result`'s calls;
/// they are cleared with the calls they belonged to.
pub(super) fn bind_streamed_calls(
    raw_output: &str,
    tools: Option<&[Tool]>,
    primed: bool,
    specific_function: Option<&str>,
    result: &mut ToolCallParseResult,
    origins: &mut Vec<usize>,
) {
    // Without tools no route streams calls.
    let Some(tools) = tools else {
        return;
    };
    let streamer = replay(raw_output, tools, primed);
    // Inkling frames are matched by origin, and Chat and Messages buffer
    // them until the final parse confirms each one.
    if streamer.calls().is_empty() || streamer.is_inkling() {
        return;
    }
    // The stream sent unmasked text; the parse still carries the Qwen4 mask.
    let mark = replay_provenance().and_then(|provenance| provenance.mark);
    let parsed: Vec<ParsedToolCall> = result
        .tool_calls
        .iter()
        .map(|call| ParsedToolCall {
            name: unmasked(&call.name, mark).into_owned(),
            arguments: unmasked(&call.arguments, mark).into_owned(),
            id: call.id.clone(),
        })
        .collect();
    // Chat reconciles without frame origins, Responses with them.
    let plan = streamer.plan_quiet(&parsed, &[]);
    let with_origins = (!origins.is_empty()).then(|| streamer.plan_quiet(&parsed, origins));
    let calls = streamer.calls();
    let discarded = |pos: usize| Some(calls[pos].index) == streamer.discarded_index();
    let finished = |pos: usize| is_complete_json(&calls[pos].sent);
    // The calls a client received: with a named `tool_choice`, only the
    // chosen function's (`IncrementalToolCallStreamer::new`).
    let sent_to_client =
        |pos: usize| specific_function.is_none_or(|chosen| calls[pos].name == chosen);
    let conflicts = |plan: &FinalPlan| {
        plan.orphans
            .iter()
            .any(|&pos| !discarded(pos) && finished(pos) && sent_to_client(pos))
            || plan.calls.iter().any(|entry| {
                entry.remainder.is_none()
                    && entry
                        .streamed
                        .is_some_and(|pos| finished(pos) && sent_to_client(pos))
            })
    };
    if !conflicts(&plan) && !with_origins.as_ref().is_some_and(conflicts) {
        return;
    }
    let sent: Vec<ParsedToolCall> = calls
        .iter()
        .enumerate()
        .filter(|&(pos, _)| !discarded(pos))
        .filter_map(|(pos, call)| {
            // A call both sides return keeps the parsed arguments when the
            // stream sent a prefix of them, or a fragment it bailed out of.
            let agreed = plan
                .calls
                .iter()
                .find(|entry| entry.streamed == Some(pos))
                .filter(|entry| entry.remainder.is_some() || !finished(pos))
                .map(|entry| parsed[entry.parsed_index].arguments.clone());
            // A fragment the dispatcher does not return is not a call.
            let arguments = match agreed {
                Some(arguments) => arguments,
                None if finished(pos) => call.sent.clone(),
                None => return None,
            };
            Some(ParsedToolCall {
                name: call.name.clone(),
                arguments,
                id: None,
            })
        })
        .collect();
    tracing::warn!(
        target: "mlxcel::tool_calls",
        dispatched = ?result.format,
        dispatched_calls = result.tool_calls.len(),
        streamed = ?streamer.committed_format(),
        streamed_calls = sent.len(),
        "the reply's streamed tool calls disagree with the format dispatcher; \
         the streamed calls are the reply's calls"
    );
    result.tool_calls = sent;
    result.format = streamer.committed_format();
    // The diagnostics described the reading that was set aside.
    result.errors.clear();
    origins.clear();
}
