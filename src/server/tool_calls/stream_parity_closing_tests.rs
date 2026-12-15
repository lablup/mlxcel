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

//! Stream / non-stream divergences left after #4069 (#4072), under every
//! chunking.

use super::*;
use crate::server::routes::{anthropic, chat, responses};
use crate::server::tool_calls::parse_tool_calls_with_context;

fn two_tools() -> [Tool; 2] {
    [tool("get_weather"), tool("get_time")]
}

/// Item 1: a bare call block the filter enters but the parse rejects (an
/// undeclared name) is call markup, not reasoning, when a lone close follows
/// it: the chat, Responses and Anthropic non-streamed replies give the
/// streamed content and no reasoning.
#[test]
fn an_undeclared_bare_call_before_a_close_is_not_reasoning() {
    let tools = two_tools();
    for raw in [
        "<function=nope><parameter=x></think>A",
        "<function=nope><parameter=x>v</parameter></function></think>A",
    ] {
        let (content, reasoning, calls) = assert_parity(raw, Some(&tools));
        assert_eq!(reasoning, "", "{raw}");
        assert_eq!(calls, Some(Vec::new()), "{raw}");
        let (shaped, _) = chat::shape_tool_chat_reply(
            raw,
            Some(&tools),
            false,
            false,
            crate::server::ReasoningFormat::DeepSeek,
        );
        assert_eq!(shaped.content, content, "chat: {raw}");
        assert_eq!(shaped.reasoning_content, None, "chat: {raw}");
        let parsed = parse_tool_calls_with_context(raw, Some(&tools), false);
        let (visible, reasoning) =
            responses::split_tool_reply_reasoning(raw, Some(&parsed), false, Some(&tools));
        assert_eq!(visible, content, "responses: {raw}");
        assert_eq!(reasoning, None, "responses: {raw}");
        let (visible, thinking) =
            anthropic::split_tool_visible_reasoning(raw, Some(&parsed), false, Some(&tools));
        assert_eq!(visible, content, "anthropic: {raw}");
        assert_eq!(thinking, None, "anthropic: {raw}");
    }
}

/// Item 1 guard: a reply with no call block keeps the documented cut at a
/// lone close on the non-streamed routes (maintainer decision, #4072), and a
/// primed reply still reads the text before its close as reasoning.
#[test]
fn a_lone_close_without_a_call_block_keeps_the_cut() {
    let tools = two_tools();
    let raw = "r</think>A";
    let parsed = parse_tool_calls_with_context(raw, Some(&tools), false);
    let split = responses::split_tool_reply_reasoning(raw, Some(&parsed), false, Some(&tools));
    assert_eq!(split, ("A".to_string(), Some("r".to_string())));
    let split = anthropic::split_tool_visible_reasoning(raw, Some(&parsed), false, Some(&tools));
    assert_eq!(split, ("A".to_string(), Some("r".to_string())));

    let raw = "<function=nope><parameter=x></think>A";
    let parsed = parse_tool_calls_with_context(raw, Some(&tools), true);
    let (visible, reasoning) =
        responses::split_tool_reply_reasoning(raw, Some(&parsed), true, Some(&tools));
    assert_eq!(visible, "A");
    assert_eq!(reasoning.as_deref(), Some("<function=nope><parameter=x>"));
}

/// Item 2: whitespace in front of a value that opens the lead-JSON hold is
/// leading whitespace of the reply, trimmed by the final path and dropped by
/// the stream, whether the hold is released as content or not.
#[test]
fn leading_whitespace_before_a_held_lead_json_value_is_trimmed() {
    let tools = two_tools();
    for (raw, want) in [
        ("  {\"a\": 1} tail", "{\"a\": 1} tail"),
        (
            "\n {\"name\": \"get_time\", \"arguments\": {}} tail",
            "{\"name\": \"get_time\", \"arguments\": {}} tail",
        ),
        (" [1, 2]", "[1, 2]"),
        (" {not json", "{not json"),
        ("<think>r</think>  {\"a\": 1}", "{\"a\": 1}"),
    ] {
        let (content, _, _) = assert_parity(raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
    }
    // A whole-reply call after leading whitespace is still dropped.
    let (content, _, calls) = assert_parity(
        " \n{\"name\": \"get_time\", \"arguments\": {}}",
        Some(&tools),
    );
    assert_eq!(content, "");
    assert_eq!(calls.map(|c| c.len()), Some(1));
}
