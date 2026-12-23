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

//! Stream / non-stream residuals left after #4040 (#4044), under every
//! chunking.

use super::*;

/// The content, reasoning and calls `raw` gives on both paths.
fn parity(raw: &str) -> (String, String, Vec<ParsedToolCall>) {
    let tools = [tool("get_weather"), tool("get_time")];
    let (content, reasoning, calls) = assert_parity(raw, Some(&tools));
    (content, reasoning, calls.unwrap_or_default())
}

fn names(calls: &[ParsedToolCall]) -> Vec<&str> {
    calls.iter().map(|call| call.name.as_str()).collect()
}

/// Item 1: a lone `</think>` written inside a call's arguments is argument
/// text on a request whose prompt primed no thinking block.
#[test]
fn a_lone_think_close_inside_call_arguments_is_argument_text() {
    for raw in [
        r#"<tool_call>{"name":"get_time","arguments":{"tz":"</think>UTC"}}</tool_call>"#,
        r#"A <tool_call>{"name":"get_time","arguments":{"tz":"</think>UTC"}}</tool_call> B"#,
        "<tool_call><function=get_time><parameter=tz></think>UTC</parameter></function></tool_call>",
        r#"<|tool_call|>[{"name": "get_time", "arguments": {"tz": "</think>UTC"}}] after"#,
        "<function=get_time><parameter=tz></think>UTC</parameter></function>",
    ] {
        let (content, _, calls) = parity(raw);
        assert_eq!(names(&calls), ["get_time"], "{raw}");
        assert!(
            calls[0].arguments.contains("</think>UTC"),
            "{raw}: {:?}",
            calls[0].arguments
        );
        assert!(!content.contains("UTC"), "{raw}: {content:?}");
    }
}

/// Item 2: a `<think>` block inside a bare `<function=` or `<invoke name=`
/// call the reply's first call owns is argument text on both paths, and
/// reasoning stays empty.
#[test]
fn a_think_block_inside_a_bare_call_is_kept_verbatim() {
    for raw in [
        "<function=get_time><parameter=tz><think>x</think>UTC</parameter></function>",
        "A <function=get_time><parameter=tz><think>x</think>UTC</parameter></function> B",
        r#"<function=get_time>{"tz": "<think>x</think>UTC"}</function>"#,
        r#"<invoke name="get_time"><parameter name="tz"><think>x</think>UTC</parameter></invoke>"#,
        r#"A <invoke name="get_time"><parameter name="tz"><think>x</think>UTC</parameter></invoke>"#,
    ] {
        let (_, reasoning, calls) = parity(raw);
        assert_eq!(names(&calls), ["get_time"], "{raw}");
        assert!(
            calls[0].arguments.contains("<think>x</think>UTC"),
            "{raw}: {:?}",
            calls[0].arguments
        );
        assert_eq!(reasoning, "", "{raw}");
    }
}

/// Item 2 guard: a bare block in a reply another family owns is text, and a
/// `<think>` block inside it is reasoning on both paths.
#[test]
fn a_think_block_inside_bare_text_is_still_reasoning() {
    let raw = concat!(
        r#"<tool_call>{"name": "get_weather", "arguments": {}}</tool_call>"#,
        "<function=get_time><parameter=tz><think>x</think>UTC</parameter></function>"
    );
    let (_, reasoning, calls) = parity(raw);
    assert_eq!(names(&calls), ["get_weather"]);
    assert_eq!(reasoning, "x");
}

/// Item 2 cost guard: a long reply of bare calls with `<think>` blocks in
/// and between them is replayed once and scanned forward, so it parses in
/// linear time. Every call keeps its inner block, and the blocks between
/// the calls are reasoning.
#[test]
fn many_bare_calls_with_think_blocks_parse_in_one_pass() {
    let tools = [tool("get_weather"), tool("get_time")];
    let call = r#"<function=get_time>{"tz": "<think>x</think>UTC"}</function>"#;
    let raw = format!("A {}", format!("{call}<think>r</think>").repeat(10_000));
    let parsed = parse_tool_calls(&raw, Some(&tools));
    assert_eq!(
        parsed.tool_calls.len(),
        crate::server::tool_calls::formats::TAGGED_MAX_CALLS
    );
    assert!(
        parsed
            .tool_calls
            .iter()
            .all(|call| call.arguments.contains("<think>x</think>UTC"))
    );
    let reasoning =
        crate::server::routes::chat::extract_tool_reply_reasoning(&raw, false, Some(&tools))
            .unwrap_or_default();
    // The reply past the call cap is dropped, its reasoning blocks included.
    assert_eq!(
        reasoning,
        "r".repeat(crate::server::tool_calls::formats::TAGGED_MAX_CALLS)
    );
}
