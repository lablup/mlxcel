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

//! Tests for the stream-filter replay behind non-streamed content (#4082).

use super::*;
use crate::server::tool_calls::parse_tool_calls;
use crate::server::types::request::FunctionDefinition;

fn tool(name: &str) -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: FunctionDefinition {
            name: name.to_string(),
            description: None,
            parameters: None,
        },
    }
}

fn config<'a>(tools: Option<&'a [Tool]>, primed: bool) -> ReplyFilterConfig<'a> {
    ReplyFilterConfig::new(tools, primed)
}

/// What a client streaming `raw` one character at a time receives.
fn streamed(raw: &str, config: &ReplyFilterConfig<'_>) -> FilteredReply {
    let mut filter = config.stream_filter();
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut buf = [0; 4];
    for c in raw.chars() {
        absorb(
            filter.feed(c.encode_utf8(&mut buf)),
            &mut content,
            &mut reasoning,
        );
    }
    absorb(filter.flush(), &mut content, &mut reasoning);
    FilteredReply {
        content,
        reasoning: Some(reasoning).filter(|r| !r.is_empty()),
    }
}

#[test]
fn the_replay_is_the_stream() {
    let tools = [tool("get_time")];
    let hermes = r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#;
    for raw in [
        "plain".to_string(),
        " Caf\u{e9}\n".to_string(),
        format!("<think>r</think>\n\nA {hermes} B"),
        format!("a</tool_call><tool_call>{hermes}"),
        r#"<tool_call>{"name": "get_time", "arguments": {"tz": "</tool_call>"}}</tool_call>x"#
            .to_string(),
        "<function=get_time><parameter=tz>UTC</parameter></function> tail".to_string(),
        "<|channel|>analysis<|message|>Think.<|end|><|start|>assistant<|channel|>final<|message|>42<|return|>".to_string(),
    ] {
        for tools in [Some(&tools[..]), None] {
            for primed in [false, true] {
                let config = config(tools, primed);
                assert_eq!(
                    filtered_reply(&raw, &config),
                    streamed(&raw, &config),
                    "{raw:?} tools={} primed={primed}",
                    tools.is_some()
                );
            }
        }
    }
}

#[test]
fn the_parser_content_is_the_replay() {
    let tools = [tool("get_time")];
    let raw = r#"a</tool_call><tool_call>{"name": "get_time", "arguments": {}}</tool_call> b"#;
    let config = config(Some(&tools), false);
    let parsed = parse_tool_calls(raw, Some(&tools));
    assert_eq!(parsed.content, filtered_reply(raw, &config).content);
    assert_eq!(parsed.tool_calls.len(), 1);
}

#[test]
fn the_answer_wrapper_follows_the_configuration() {
    let raw = "<think>t</think><answer>There are 3.</answer>";
    let plain = config(None, false);
    assert_eq!(
        final_reply(raw, &plain).content,
        "<answer>There are 3.</answer>"
    );
    assert_eq!(
        streamed(raw, &plain.with_answer_wrapper(true)).content,
        "There are 3."
    );
    assert_eq!(
        final_reply(raw, &plain.with_answer_wrapper(true)).content,
        "There are 3."
    );
}

/// The documented exception, and where it stops.
#[test]
fn a_lone_close_without_a_call_block_cuts_the_final_content() {
    let tools = [tool("get_time")];
    for tools in [Some(&tools[..]), None] {
        let config = config(tools, false);
        assert_eq!(filtered_reply("r</think>A", &config).content, "rA");
        let reply = final_reply("r</think>A", &config);
        assert_eq!(reply.content, "A");
        assert_eq!(reply.reasoning, None, "the reasoning is the stream's");
        // A balanced block before the close is not a lone close.
        let balanced = "<think>r</think>A";
        assert_eq!(
            final_reply(balanced, &config),
            filtered_reply(balanced, &config)
        );
        // A call block in the reply: the close is a stripped marker.
        let with_call = r#"r</think>A<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#;
        assert_eq!(final_reply(with_call, &config).content, "rA");
        // Primed: the filter starts in the block and ends it at the close.
        let primed = ReplyFilterConfig::new(tools, true);
        let reply = final_reply("r</think>A", &primed);
        assert_eq!(reply.content, "A");
        assert_eq!(reply.reasoning.as_deref(), Some("r"));
    }
}

/// Item 6: the whole-reply replay stays linear in the reply's length for
/// the markup that makes the filter hold text back.
#[test]
fn a_long_reply_is_replayed_in_linear_time() {
    let tools = [tool("get_time")];
    let hermes = r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#;
    let cases = [
        "<think>r</think>a".repeat(30_000),
        format!("{hermes}\n").repeat(10_000),
        "a</tool_call><tool_call>".repeat(20_000),
        "<function=nope>".repeat(30_000),
        "<function=get_time><parameter=tz>UTC</parameter></function>\n".repeat(8_000),
        format!("{{\"a\": [{}1]}}", "[".to_string() + &"1, ".repeat(150_000)),
        "{".repeat(400_000),
        "r</think>".repeat(50_000),
        "<|channel|>".repeat(40_000),
        " \n".repeat(200_000),
    ];
    for raw in &cases {
        for tools in [Some(&tools[..]), None] {
            for primed in [false, true] {
                let started = std::time::Instant::now();
                let _ = final_reply(raw, &config(tools, primed));
                let elapsed = started.elapsed();
                assert!(
                    elapsed < std::time::Duration::from_secs(3),
                    "{elapsed:?} for {} bytes of {:?} tools={} primed={primed}",
                    raw.len(),
                    &raw[..raw.len().min(40)],
                    tools.is_some()
                );
            }
        }
    }
}

/// Content starts at its first visible character on both kinds of
/// request, streamed and non-streamed; only the raw-completion display
/// opts out.
#[test]
fn leading_whitespace_is_dropped_on_both_paths() {
    let tools = [tool("get_time")];
    let raw = " Caf\u{e9}";
    for config in [config(None, false), config(Some(&tools), false)] {
        assert_eq!(streamed(raw, &config).content, "Caf\u{e9}");
        assert_eq!(final_reply(raw, &config).content, "Caf\u{e9}");
    }
    let mut display = StreamFilter::new().with_plain_leading_whitespace();
    let mut shown = display.feed(raw).content.unwrap_or_default();
    shown.push_str(
        display
            .flush_preserving_plain_whitespace()
            .content
            .as_deref()
            .unwrap_or(""),
    );
    assert_eq!(shown, raw);
}

/// Each token position of dropped whitespace is reported exactly once, as
/// suppressed, so the logprobs stay aligned with the content that is sent
/// (#4078 with tools, #4082 without). The thinking markers and the trailing
/// whitespace dropped at the end count as suppressed too.
#[test]
fn dropped_leading_whitespace_positions_are_counted_once() {
    let tools = [tool("get_time")];
    for (tokens, dropped) in [
        (&[" ", "Caf", "\u{e9}"][..], 1),
        (&["\n", " \t", "hi", " ", "there", " "][..], 3),
        (&["<think>", "r", "</think>", "\n\n", " ", "A"][..], 4),
        (&[" ", "\n"][..], 2),
    ] {
        for config in [config(None, false), config(Some(&tools), false)] {
            let mut filter = config.stream_filter();
            let (mut suppressed, mut consumed) = (0, 0);
            for token in tokens {
                let out = filter.feed(token);
                suppressed += out.suppressed_positions;
                consumed += out.consumed_positions;
            }
            let out = filter.flush();
            suppressed += out.suppressed_positions;
            consumed += out.consumed_positions;
            // `consumed` counts every position once, suppressed included.
            assert_eq!(consumed, tokens.len(), "{tokens:?}");
            assert_eq!(suppressed, dropped, "{tokens:?}");
        }
    }
}

/// A reply that continues an assistant prefill with visible text keeps its
/// leading whitespace, streamed and replayed, with or without tools (#4082).
#[test]
fn a_prefill_continuation_keeps_its_leading_whitespace() {
    let tools = [tool("get_time")];
    for tools in [None, Some(&tools[..])] {
        let continuing = config(tools, false).with_content_started(true);
        for (raw, expected) in [(" world", " world"), ("\n\nworld \n", "\n\nworld")] {
            assert_eq!(streamed(raw, &continuing).content, expected, "{raw:?}");
            assert_eq!(final_reply(raw, &continuing).content, expected, "{raw:?}");
        }
        // Without a prefill the same reply starts at its first visible text.
        assert_eq!(
            final_reply(" world", &config(tools, false)).content,
            "world"
        );
    }
}

/// Item 4 of #4084: after a prefill, a reply that is one bare JSON call is
/// still a call to the final parse, so it is dropped from content on both
/// paths; bare JSON followed by text stays content, with its whitespace.
#[test]
fn a_prefill_continuation_that_is_one_call_is_dropped_from_content() {
    let tools = [tool("get_time")];
    let continuing = config(Some(&tools), false).with_content_started(true);
    for raw in [
        r#"{"name": "get_time", "arguments": {}}"#,
        r#" {"name": "get_time", "arguments": {"tz": "UTC"}}
"#,
        r#"[{"name": "get_time", "arguments": {}}]"#,
    ] {
        assert_eq!(streamed(raw, &continuing).content, "", "{raw:?}");
        let (parsed, _) = crate::server::tool_calls::parse_tool_reply(raw, &continuing);
        assert_eq!(parsed.tool_calls.len(), 1, "{raw:?}");
        assert_eq!(parsed.content, "", "{raw:?}");
    }
    for (raw, expected) in [
        (
            r#" {"name": "get_time", "arguments": {}} ok"#,
            r#" {"name": "get_time", "arguments": {}} ok"#,
        ),
        (r#" {"a": 1}"#, r#" {"a": 1}"#),
    ] {
        assert_eq!(streamed(raw, &continuing).content, expected, "{raw:?}");
        let (parsed, _) = crate::server::tool_calls::parse_tool_reply(raw, &continuing);
        assert!(parsed.tool_calls.is_empty(), "{raw:?}");
        assert_eq!(parsed.content, expected, "{raw:?}");
    }
}
