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

//! Stream / non-stream divergences left after #4050 (#4067), under every
//! chunking.

use super::*;

fn two_tools() -> [Tool; 2] {
    [tool("get_weather"), tool("get_time")]
}

fn names(calls: &[ParsedToolCall]) -> Vec<&str> {
    calls.iter().map(|call| call.name.as_str()).collect()
}

/// Item 1: a reply that is one bare JSON call is a call on both paths, with
/// no content.
#[test]
fn a_whole_reply_bare_json_call_is_a_call_with_no_content() {
    let tools = two_tools();
    for raw in [
        r#"{"name": "get_time", "arguments": {"tz": "UTC"}}"#,
        r#"  {"name": "get_time", "parameters": {"tz": "UTC"}}  "#,
        r#"[{"name": "get_time", "arguments": {}}, {"name": "get_weather", "arguments": {}}]"#,
        r#"<think>r</think>{"name": "get_time", "arguments": {"tz": "UTC"}}"#,
    ] {
        let (content, _, calls) = assert_parity(raw, Some(&tools));
        assert_eq!(content, "", "{raw}");
        assert!(
            names(&calls.unwrap_or_default()).contains(&"get_time"),
            "{raw}"
        );
    }
}

/// Item 1 guard: JSON that is not a whole-reply call stays content on both
/// paths, and a no-tools request never holds it.
#[test]
fn json_that_is_not_a_whole_reply_call_stays_content() {
    let tools = two_tools();
    for (raw, content) in [
        (r#"{"a": 1}"#, r#"{"a": 1}"#),
        (
            r#"{"name": "get_time", "arguments": {}} and more"#,
            r#"{"name": "get_time", "arguments": {}} and more"#,
        ),
        ("[1, 2]", "[1, 2]"),
        ("A {\"x\": 1}", "A {\"x\": 1}"),
    ] {
        let (got, _, calls) = assert_parity(raw, Some(&tools));
        assert_eq!(got, content, "{raw}");
        assert_eq!(calls, Some(Vec::new()), "{raw}");
    }
    let raw = r#"{"name": "get_time", "arguments": {}}"#;
    let (got, _, _) = assert_parity(raw, None);
    assert_eq!(got, raw);
}

/// Item 1 guard: a bare JSON call next to a tagged call block is content on
/// the final path, which reads the block's format, so the stream keeps it
/// as content too.
#[test]
fn bare_json_beside_a_tagged_call_stays_content() {
    let tools = two_tools();
    let json = r#"{"name": "get_time", "arguments": {}}"#;
    let block = r#"<tool_call>{"name": "get_weather", "arguments": {}}</tool_call>"#;
    for raw in [format!("{json}{block}"), format!("{block}{json}")] {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, json, "{raw}");
        assert_eq!(names(&calls.unwrap_or_default()), ["get_weather"], "{raw}");
    }
}

/// Item 1 guard: a reply that opens with a bracket or brace but cannot be a
/// call streams as it is generated, instead of being held to the end.
#[test]
fn prose_that_opens_with_a_bracket_is_not_held() {
    let tools = two_tools();
    for (lead, rest) in [
        ("[Hello ", r#""world, this is prose"#),
        ("{ note ", "the braces are prose"),
        ("[ ", "1, 2, 3"),
    ] {
        let mut filter = StreamFilter::new().with_bare_function_calls(Some(&tools));
        let mut content = filter.feed(lead).content.unwrap_or_default();
        content.push_str(&filter.feed(rest).content.unwrap_or_default());
        assert!(
            content.starts_with(lead.trim_end()),
            "{lead}{rest}: {content:?}"
        );
        let raw = format!("{lead}{rest}");
        let (got, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(got, raw);
        assert_eq!(calls, Some(Vec::new()));
    }
}

const NO_TOOLS_CASES: [(&str, &str); 2] = [
    (
        r#"<tool_call>{"name":"get_time","arguments":{"tz":"</think>UTC"}}</tool_call>"#,
        "",
    ),
    ("I could use <tool_call> here</think>Answer", "I could use"),
];

/// Item 2: on a request with no tools whose prompt primed no thinking
/// block, a close inside a call block is call text on both paths.
#[test]
fn a_no_tools_reply_keeps_a_close_inside_a_call_block() {
    for (raw, content) in NO_TOOLS_CASES {
        let (got, reasoning, _) = assert_parity(raw, None);
        assert_eq!(got, content, "{raw}");
        assert_eq!(reasoning, "", "{raw}");
    }
}

/// Item 2: the chat, Responses and Anthropic non-streamed replies to a
/// no-tools request give the streamed content and no reasoning.
#[test]
fn no_tools_route_replies_match_the_stream() {
    use crate::server::routes::{anthropic, chat, responses};
    for (raw, content) in NO_TOOLS_CASES {
        for pieces in chunkings(raw) {
            assert_eq!(streamed(&pieces, None).0, content, "{pieces:?}");
        }
        let chat = chat::shape_plain_chat_reply(
            raw,
            false,
            false,
            crate::server::ReasoningFormat::DeepSeek,
        );
        assert_eq!(chat.content, content, "chat: {raw}");
        assert_eq!(chat.reasoning_content, None, "chat: {raw}");
        let (visible, reasoning) = responses::split_reasoning(raw, None, false);
        assert_eq!(visible, content, "responses: {raw}");
        assert_eq!(reasoning, None, "responses: {raw}");
        let (visible, reasoning) = anthropic::split_tool_visible_reasoning(raw, None, false, None);
        assert_eq!(visible, content, "anthropic: {raw}");
        assert_eq!(reasoning, None, "anthropic: {raw}");
    }
}

/// Item 2 guard: a primed request still ends its reasoning at the first
/// close, wherever it is, on both paths.
#[test]
fn a_primed_no_tools_reply_still_ends_reasoning_at_the_first_close() {
    let raw = "I could use <tool_call> here</think>Answer";
    let mut filter = StreamFilter::new_primed_open_thinking();
    let mut content = filter.feed(raw).content.unwrap_or_default();
    content.push_str(&filter.flush().content.unwrap_or_default());
    assert_eq!(content, "Answer");
    let chat = crate::server::routes::chat::shape_plain_chat_reply(
        raw,
        true,
        false,
        crate::server::ReasoningFormat::DeepSeek,
    );
    assert_eq!(chat.content, "Answer");
}

/// Item 3: the Anthropic non-streamed reply to a request with tools takes
/// its `thinking` text from the tools-aware replay, so call markup never
/// reaches it, and its calls are the streamed ones.
#[test]
fn anthropic_thinking_matches_the_stream_for_calls_with_markers() {
    let tools = two_tools();
    for raw in [
        r#"<tool_call>{"name":"get_time","arguments":{"tz":"</think>UTC"}}</tool_call>"#,
        "<function=get_time><parameter=tz></think>UTC</parameter></function>",
        "<function=get_time><parameter=tz><think>x</think>UTC</parameter></function>",
        r#"<invoke name="get_time"><parameter name="tz"><think>x</think>UTC</parameter></invoke>"#,
        "<think>r</think><function=get_time><parameter=tz><think>x</think>UTC</parameter></function>",
    ] {
        let (content, reasoning, calls) = assert_parity(raw, Some(&tools));
        let parsed =
            crate::server::tool_calls::parse_tool_calls_with_context(raw, Some(&tools), false);
        let (visible, thinking) = crate::server::routes::anthropic::split_tool_visible_reasoning(
            raw,
            Some(&parsed),
            false,
            Some(&tools),
        );
        assert_eq!(visible, content, "{raw}");
        assert_eq!(thinking.unwrap_or_default(), reasoning.trim(), "{raw}");
        assert_eq!(Some(parsed.tool_calls), calls, "{raw}");
        assert!(!reasoning.contains("get_time"), "{raw}: {reasoning:?}");
    }
}

/// Item 4: a lone close in content around a call is a stripped marker on a
/// request whose prompt primed no thinking block.
#[test]
fn a_lone_close_around_a_call_keeps_the_content() {
    let tools = two_tools();
    for (raw, content) in [
        (
            r#"<invoke name="get_time"><parameter name="tz"></think>U</parameter></invoke>secret</think>A"#,
            "secretA",
        ),
        (
            "r</think><function=get_time><parameter=tz>UTC</parameter></function>",
            "r",
        ),
        (
            r#"r</think><tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#,
            "r",
        ),
    ] {
        let (got, reasoning, calls) = assert_parity(raw, Some(&tools));
        assert_eq!(got, content, "{raw}");
        assert_eq!(reasoning, "", "{raw}");
        assert_eq!(names(&calls.unwrap_or_default()), ["get_time"], "{raw}");
    }
}

/// Item 4 guard: a primed request still ends its reasoning at the first
/// close before a call.
#[test]
fn a_primed_close_before_a_call_still_ends_reasoning() {
    let tools = two_tools();
    let raw = "r</think><function=get_time><parameter=tz>UTC</parameter></function>";
    let parsed = crate::server::tool_calls::parse_tool_calls_with_context(raw, Some(&tools), true);
    assert_eq!(parsed.content, "");
    assert_eq!(names(&parsed.tool_calls), ["get_time"]);
    let reasoning =
        crate::server::routes::chat::extract_tool_reply_reasoning(raw, true, Some(&tools));
    assert_eq!(reasoning.as_deref(), Some("r"));
}

/// Item 4: removing a lone close keeps a `<think>` block inside a later bare
/// call as argument text, and a long reply of lone closes between calls is
/// read in one forward pass.
#[test]
fn lone_closes_between_bare_calls_keep_inner_blocks_in_linear_time() {
    let tools = two_tools();
    let call = r#"<function=get_time>{"tz": "<think>x</think>UTC"}</function>"#;
    let (content, _, calls) = assert_parity(&format!("r</think>{call}"), Some(&tools));
    assert_eq!(content, "r");
    let calls = calls.unwrap_or_default();
    assert!(
        calls[0].arguments.contains("<think>x</think>UTC"),
        "{calls:?}"
    );

    let raw = format!("A {}", format!("{call}a</think>").repeat(10_000));
    let started = std::time::Instant::now();
    let parsed = parse_tool_calls(&raw, Some(&tools));
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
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
}

/// Item 1 guard: a call block in an unclosed reasoning block that the final
/// parse executes makes it read the reply in that block's format, so a
/// leading bare JSON call is content on both paths, not dropped by the
/// stream.
#[test]
fn bare_json_before_an_executed_reasoning_call_stays_content() {
    let tools = two_tools();
    let json = r#"{"name": "get_time", "arguments": {}}"#;
    let raw = format!(
        r#"{json}<think>r<tool_call>{{"name": "get_weather", "arguments": {{}}}}</tool_call>"#
    );
    let (content, _, calls) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, json);
    assert_eq!(names(&calls.unwrap_or_default()), ["get_weather"]);
}

/// Item 1 guard: the leading-JSON hold is bounded. A reply that opens a
/// value and keeps it open past the bound streams its text as content
/// before the end of the stream, and loses none of it.
#[test]
fn a_huge_leading_json_value_is_released_past_the_hold_bound() {
    let tools = two_tools();
    let raw = format!(
        r#"{{"name": "get_time", "arguments": {{"tz": "{}"#,
        "a".repeat((1 << 20) + 4096)
    );
    let mut filter = StreamFilter::new().with_bare_function_calls(Some(&tools));
    let mut streamed = String::new();
    for chunk in raw.as_bytes().chunks(4096) {
        let chunk = std::str::from_utf8(chunk).expect("ASCII input");
        streamed.push_str(filter.feed(chunk).content.as_deref().unwrap_or(""));
    }
    assert!(
        streamed.len() > 1 << 20,
        "held {} bytes until the end of the stream",
        raw.len() - streamed.len()
    );
    streamed.push_str(filter.flush().content.as_deref().unwrap_or(""));
    assert_eq!(streamed, raw);
}

/// Item 4: removing many whitespace-separated thinking markers (lone closes,
/// or empty blocks) checks the Granite seam without rescanning the growing
/// whitespace run, so the cleanup stays linear.
///
/// The bound is loose on purpose: 2 MiB of markers takes a few seconds on an
/// M1-class host (measured 2.1-4.0 s), while the quadratic scan this guards
/// against takes minutes at the same size. A tighter absolute bound failed the
/// macOS nightly on slower runners (#3877).
#[test]
fn many_whitespace_separated_markers_are_removed_in_linear_time() {
    let tools = two_tools();
    let call = r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#;
    for marker in [" </think>", " <think></think>"] {
        let raw = format!("{call}{}", marker.repeat((2 << 20) / marker.len()));
        let started = std::time::Instant::now();
        let parsed = parse_tool_calls(&raw, Some(&tools));
        let elapsed = started.elapsed();
        assert_eq!(names(&parsed.tool_calls), ["get_time"], "{marker:?}");
        assert!(
            elapsed < std::time::Duration::from_secs(10),
            "{marker:?} x {} took {elapsed:?}",
            (2 << 20) / marker.len()
        );
    }
}
