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

/// Stream / non-stream divergences left after #4073 (#4078).
mod remaining {
    use super::*;

    /// The three non-streamed shapings of a non-primed tools reply: chat
    /// content, Responses visible text, Anthropic visible text.
    fn final_texts(raw: &str, tools: &[Tool]) -> [String; 3] {
        let (shaped, _) = chat::shape_tool_chat_reply(
            raw,
            Some(tools),
            false,
            false,
            crate::server::ReasoningFormat::DeepSeek,
        );
        let parsed = parse_tool_calls_with_context(raw, Some(tools), false);
        let (responses, _) =
            responses::split_tool_reply_reasoning(raw, Some(&parsed), false, Some(tools));
        let (anthropic, _) =
            anthropic::split_tool_visible_reasoning(raw, Some(&parsed), false, Some(tools));
        [shaped.content, responses, anthropic]
    }

    /// Item 1: a tagged block that holds no declared call, followed by text
    /// and a lone close, keeps that text on the non-streamed routes as the
    /// stream does.
    #[test]
    fn an_undeclared_tagged_call_before_a_lone_close_keeps_the_text() {
        let tools = two_tools();
        for raw in [
            "<tool_call><function=nope></tool_call>r</think>A",
            "<tool_call><function=nope><parameter=x>v</parameter></function></tool_call>r</think>A",
        ] {
            let (content, reasoning, calls) = assert_parity(raw, Some(&tools));
            assert_eq!(content, "rA", "{raw}");
            assert_eq!(reasoning, "", "{raw}");
            assert_eq!(calls, Some(Vec::new()), "{raw}");
            for (route, text) in ["chat", "responses", "anthropic"]
                .into_iter()
                .zip(final_texts(raw, &tools))
            {
                assert_eq!(text, "rA", "{route}: {raw}");
            }
        }
        // The wrapper ends the block without `</function>` whether or not
        // the name is declared or a lone close follows, and a later block
        // still parses.
        for (raw, want, calls) in [
            ("<tool_call><function=get_time>{}</tool_call>rA", "rA", 0),
            ("<tool_call><function=nope></tool_call>rA", "rA", 0),
            (
                "x<tool_call><function=nope></tool_call>y<tool_call><function=get_time>{}</function></tool_call>z",
                "xyz",
                1,
            ),
        ] {
            let (content, _, parsed) = assert_parity(raw, Some(&tools));
            assert_eq!(content, want, "{raw}");
            assert_eq!(parsed.map(|c| c.len()), Some(calls), "{raw}");
            for (route, text) in ["chat", "responses", "anthropic"]
                .into_iter()
                .zip(final_texts(raw, &tools))
            {
                assert_eq!(text, want, "{route}: {raw}");
            }
        }
    }

    /// Item 1, Qwen3-Coder bodies: a wrapped `<parameter=` block with no
    /// `</function>` before its `</tool_call>` ends at that close on the
    /// final parse too, whether its name is declared or not, so the text
    /// after the wrapper stays in the content; a `</tool_call>` spelled
    /// inside a parameter ends the block on both paths alike.
    #[test]
    fn a_wrapped_parameter_block_without_its_function_close_ends_at_the_wrapper() {
        let tools = two_tools();
        for (raw, want, calls) in [
            (
                "<tool_call><function=nope><parameter=q>a</parameter></tool_call>r</think>A",
                "rA",
                0,
            ),
            (
                "<tool_call><function=get_time><parameter=q>a</parameter></tool_call>rA",
                "rA",
                1,
            ),
            (
                "<tool_call><function=nope><parameter=q>a</tool_call>x<tool_call><function=get_time><parameter=q>b</parameter></function></tool_call>y",
                "xy",
                1,
            ),
            (
                "<tool_call><function=get_time><parameter=q>a</tool_call>b</parameter></function></tool_call>",
                "b</parameter></function>",
                1,
            ),
        ] {
            let (content, reasoning, parsed) = assert_parity(raw, Some(&tools));
            assert_eq!(content, want, "{raw}");
            assert_eq!(reasoning, "", "{raw}");
            assert_eq!(parsed.map(|c| c.len()), Some(calls), "{raw}");
            for (route, text) in ["chat", "responses", "anthropic"]
                .into_iter()
                .zip(final_texts(raw, &tools))
            {
                assert_eq!(text, want, "{route}: {raw}");
            }
        }
    }

    /// Item 1 bound: wrapped blocks with no `</function>` anywhere, or no
    /// `</tool_call>` anywhere, are each read forward once.
    #[test]
    fn many_unterminated_wrapped_blocks_parse_in_linear_time() {
        let tools = two_tools();
        for unit in [
            "<tool_call><function=nope></tool_call>a",
            "<tool_call><function=get_time>{}</function>a",
        ] {
            let raw = unit.repeat(20_000);
            let started = std::time::Instant::now();
            let _ = parse_tool_calls_with_context(&raw, Some(&tools), false);
            assert!(
                started.elapsed() < std::time::Duration::from_secs(5),
                "{unit}: {:?}",
                started.elapsed()
            );
        }
    }

    /// Item 2: leading whitespace before plain prose on a request with tools
    /// is trimmed by the final path and dropped by the stream, with each of
    /// its positions reported once (`streamed` asserts the count).
    #[test]
    fn leading_whitespace_before_prose_with_tools_is_trimmed() {
        let tools = two_tools();
        for (raw, want) in [
            ("  hello", "hello"),
            ("\n\n hello world ", "hello world"),
            (" \t hi\n there", "hi\n there"),
            ("<think>r</think>  hello", "hello"),
            ("   ", ""),
        ] {
            let (content, _, _) = assert_parity(raw, Some(&tools));
            assert_eq!(content, want, "{raw:?}");
            for (route, text) in ["chat", "responses", "anthropic"]
                .into_iter()
                .zip(final_texts(raw, &tools))
            {
                assert_eq!(text, want, "{route}: {raw:?}");
            }
        }
    }
}
