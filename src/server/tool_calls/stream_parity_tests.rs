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

//! Streamed vs non-streamed parity (#2394).
//!
//! Every case feeds one model output through [`StreamFilter`] under many
//! chunkings (whole, one character per `feed()`, fixed widths, and every
//! two-piece split, which puts a boundary inside each marker) and through the
//! non-streamed cleanup the routes use, then asserts that both produce the
//! same visible content, the same reasoning, and the same tool calls.

use super::StreamFilter;
use crate::server::tool_calls::{
    ParsedToolCall, ReplyFilterConfig, final_reply, parse_tool_calls, parse_tool_reply,
};
use crate::server::types::request::{FunctionDefinition, Tool};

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

/// Every chunking the parity tests feed: whole, per character, fixed widths,
/// and each two-piece split at a character boundary.
fn chunkings(raw: &str) -> Vec<Vec<&str>> {
    let bounds: Vec<usize> = raw
        .char_indices()
        .map(|(i, _)| i)
        .chain([raw.len()])
        .collect();
    let mut out = vec![vec![raw]];
    for width in [1usize, 2, 3, 5, 7] {
        let mut pieces = Vec::new();
        let mut i = 0;
        while i + 1 < bounds.len() {
            let j = (i + width).min(bounds.len() - 1);
            pieces.push(&raw[bounds[i]..bounds[j]]);
            i = j;
        }
        out.push(pieces);
    }
    for &split in &bounds[1..bounds.len() - 1] {
        out.push(vec![&raw[..split], &raw[split..]]);
    }
    out
}

/// What a streaming client receives: concatenated `delta.content` and
/// `delta.reasoning_content`, plus the tool calls the route parses from the
/// accumulated raw text at end of stream (`parse_tools` mirrors
/// `should_parse_tool_calls`).
fn streamed(
    pieces: &[&str],
    tools: Option<&[Tool]>,
) -> (String, String, Option<Vec<ParsedToolCall>>) {
    streamed_with(pieces, tools, false)
}

/// [`streamed`] for a model whose tokenizer defines the GLM-4.1V-Thinking
/// `<answer>` wrapper when `answer_wrapper` is set, as the routes configure it.
fn streamed_with(
    pieces: &[&str],
    tools: Option<&[Tool]>,
    answer_wrapper: bool,
) -> (String, String, Option<Vec<ParsedToolCall>>) {
    // The routes enable bare `<function=` calls when they parse tool calls.
    let mut filter = StreamFilter::new()
        .with_answer_wrapper(answer_wrapper)
        .with_bare_function_calls(tools);
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut accumulated = String::new();
    // Logprob bookkeeping: every fed position is reported exactly once, as
    // emitted or as suppressed, by some `feed()` or the final `flush()`. Held
    // whitespace and trimmed newlines defer or suppress positions; they must
    // never lose or double-count one.
    let mut consumed = 0usize;
    for piece in pieces {
        accumulated.push_str(piece);
        let out = filter.feed(piece);
        assert!(
            out.consumed_positions >= out.suppressed_positions,
            "suppressed exceeds consumed for chunking {pieces:?}"
        );
        consumed += out.consumed_positions;
        content.push_str(out.content.as_deref().unwrap_or(""));
        reasoning.push_str(out.reasoning.as_deref().unwrap_or(""));
    }
    let out = filter.flush();
    assert!(
        out.consumed_positions >= out.suppressed_positions,
        "suppressed exceeds consumed at flush for chunking {pieces:?}"
    );
    consumed += out.consumed_positions;
    assert_eq!(
        consumed,
        pieces.len(),
        "positions not reported exactly once for chunking {pieces:?}"
    );
    content.push_str(out.content.as_deref().unwrap_or(""));
    reasoning.push_str(out.reasoning.as_deref().unwrap_or(""));
    let calls = tools.map(|tools| parse_tool_calls(&accumulated, Some(tools)).tool_calls);
    (content, reasoning, calls)
}

/// What a non-streaming client receives for the same text: the routes'
/// `final_reply` on a no-tools request, `parse_tool_reply` otherwise, both
/// with the configuration the streaming filter is built from. Reasoning is
/// the parser's own (Harmony) when it has one, else the filter's.
fn non_streamed(
    raw: &str,
    tools: Option<&[Tool]>,
) -> (String, String, Option<Vec<ParsedToolCall>>) {
    non_streamed_with(raw, tools, false)
}

/// [`non_streamed`] for a model with (`answer_wrapper`) or without the
/// GLM-4.1V-Thinking `<answer>` tokens.
fn non_streamed_with(
    raw: &str,
    tools: Option<&[Tool]>,
    answer_wrapper: bool,
) -> (String, String, Option<Vec<ParsedToolCall>>) {
    let config = ReplyFilterConfig::new(tools, false).with_answer_wrapper(answer_wrapper);
    match tools {
        None => {
            let reply = final_reply(raw, &config);
            (reply.content, reply.reasoning.unwrap_or_default(), None)
        }
        Some(_) => {
            let (parsed, filter_reasoning) = parse_tool_reply(raw, &config);
            let reasoning = parsed
                .reasoning_content
                .clone()
                .or(filter_reasoning)
                .unwrap_or_default();
            (parsed.content, reasoning, Some(parsed.tool_calls))
        }
    }
}

/// Assert streamed == non-streamed under every chunking, and return the shared
/// result for case-specific checks.
fn assert_parity(
    raw: &str,
    tools: Option<&[Tool]>,
) -> (String, String, Option<Vec<ParsedToolCall>>) {
    assert_parity_with(raw, tools, false)
}

/// [`assert_parity`] for a model with (`answer_wrapper`) or without the
/// GLM-4.1V-Thinking `<answer>` tokens.
fn assert_parity_with(
    raw: &str,
    tools: Option<&[Tool]>,
    answer_wrapper: bool,
) -> (String, String, Option<Vec<ParsedToolCall>>) {
    let expected = non_streamed_with(raw, tools, answer_wrapper);
    for pieces in chunkings(raw) {
        let got = streamed_with(&pieces, tools, answer_wrapper);
        assert_eq!(got.0, expected.0, "content differs for chunking {pieces:?}");
        assert_eq!(
            got.1, expected.1,
            "reasoning differs for chunking {pieces:?}"
        );
        assert_eq!(
            got.2, expected.2,
            "tool calls differ for chunking {pieces:?}"
        );
    }
    expected
}

// -- 1. Whitespace between two tool calls --

const TWO_CALLS: &str = concat!(
    r#"<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>"#,
    "\n",
    r#"<tool_call>{"name": "g", "arguments": {}}</tool_call>"#
);

#[test]
fn whitespace_between_two_tool_calls_is_not_content() {
    let tools = [tool("f"), tool("g")];
    let (content, _, calls) = assert_parity(TWO_CALLS, Some(&tools));
    assert_eq!(content, "");
    assert_eq!(calls.map(|c| c.len()), Some(2));
    // The no-tools request suppresses both blocks as well.
    let (content, _, _) = assert_parity(TWO_CALLS, None);
    assert_eq!(content, "");
}

#[test]
fn whitespace_after_the_last_tool_call_is_dropped_at_flush() {
    let raw = concat!(
        r#"<tool_call>{"name": "f", "arguments": {}}</tool_call>"#,
        "\n\n"
    );
    for pieces in chunkings(raw) {
        assert_eq!(streamed(&pieces, None).0, "", "chunking {pieces:?}");
    }
}

#[test]
fn whitespace_between_a_call_and_visible_text_is_kept() {
    let raw = concat!(
        "A",
        r#"<tool_call>{"name": "f", "arguments": {}}</tool_call>"#,
        "\nB"
    );
    for pieces in chunkings(raw) {
        assert_eq!(streamed(&pieces, None).0, "A\nB", "chunking {pieces:?}");
    }
    let mut filter = StreamFilter::new();
    let first = filter.feed(concat!(
        "A",
        r#"<tool_call>{"name": "f", "arguments": {}}</tool_call>"#
    ));
    assert_eq!(first.content.as_deref(), Some("A"));
    assert_eq!(filter.feed("\n").content, None, "whitespace is held");
    assert_eq!(filter.feed("B").content.as_deref(), Some("\nB"));
}

// -- 2. Newlines after `</think>` in a later chunk --

#[test]
fn newlines_after_think_close_in_a_later_chunk_are_trimmed() {
    let mut filter = StreamFilter::new();
    let mut content = String::new();
    for piece in ["<think>r</think>", "\n\n", "Answer"] {
        content.push_str(filter.feed(piece).content.as_deref().unwrap_or(""));
    }
    content.push_str(filter.flush().content.as_deref().unwrap_or(""));
    assert_eq!(content, "Answer");

    let (content, reasoning, _) = assert_parity("<think>r</think>\n\nAnswer", None);
    assert_eq!(content, "Answer");
    assert_eq!(reasoning, "r");
}

#[test]
fn trimmed_newlines_are_reported_as_the_post_thinking_gap() {
    // `--reasoning-format none` re-emits these after the close marker (#1470).
    let mut filter = StreamFilter::new();
    let close = filter.feed("<think>r</think>");
    assert_eq!(close.thinking_close, Some("</think>"));
    let gap = filter.feed("\n\n");
    assert_eq!(gap.content, None);
    assert_eq!(gap.post_thinking_gap.as_deref(), Some("\n\n"));
    assert_eq!(
        gap.suppressed_positions, 1,
        "the newline token is a placeholder position"
    );
    let answer = filter.feed("Answer");
    assert_eq!(answer.content.as_deref(), Some("Answer"));
    assert_eq!(answer.post_thinking_gap, None);
}

// -- 3. Unclosed call at end of stream, tool markup on a no-tools request --

#[test]
fn unclosed_tool_call_at_end_of_stream_matches_non_streamed() {
    let raw = r#"Let me check.<tool_call>{"name":"f""#;
    let (content, _, _) = assert_parity(raw, None);
    assert_eq!(content, "Let me check.");
    let tools = [tool("f")];
    let (content, _, calls) = assert_parity(raw, Some(&tools));
    assert_eq!(content, "Let me check.");
    assert_eq!(calls, Some(Vec::new()));
}

#[test]
fn tool_markup_on_a_no_tools_request_matches_non_streamed() {
    let raw = concat!(
        "Sure.",
        r#"<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>"#
    );
    let (content, _, _) = assert_parity(raw, None);
    assert_eq!(content, "Sure.");
}

// -- 4. Output markers: GLM-4.xV boxes, Aya Vision response wrappers --

#[test]
fn glm_box_markers_are_stripped_streamed_and_non_streamed() {
    let (content, _, _) = assert_parity("<|begin_of_box|>42<|end_of_box|>", None);
    assert_eq!(content, "42");
    // GLM-4.1V-Thinking: reasoning, then the boxed answer.
    let (content, reasoning, _) = assert_parity(
        "<think>six times seven</think><|begin_of_box|>42<|end_of_box|>",
        None,
    );
    assert_eq!(content, "42");
    assert_eq!(reasoning, "six times seven");
}

/// Recorded from models/mlx/glm-4.1v-9b-thinking-4bit on main: the answer
/// wrapper and the box both reached `content` (the stop token ends the
/// generation before `</answer>`).
const GLM_THINKING_REPLY: &str = "<think>Count them.</think><answer>There are <|begin_of_box|>3<|end_of_box|> shapes in the image.";

#[test]
fn glm_answer_wrapper_is_stripped_when_the_tokenizer_defines_it() {
    let (content, reasoning, _) = assert_parity_with(GLM_THINKING_REPLY, None, true);
    assert_eq!(content, "There are 3 shapes in the image.");
    assert_eq!(reasoning, "Count them.");
    let (content, _, _) = assert_parity_with("<answer>42</answer>", None, true);
    assert_eq!(content, "42");
    let tools = [tool("f")];
    let (content, _, _) = assert_parity_with("<answer>42</answer>", Some(&tools), true);
    assert_eq!(content, "42");
    // Reasoning keeps the tags on both paths: only the answer is unwrapped.
    let (content, reasoning, _) = assert_parity_with(
        "<think>maybe <answer>41</answer></think><answer>42</answer>",
        None,
        true,
    );
    assert_eq!(content, "42");
    assert_eq!(reasoning, "maybe <answer>41</answer>");
}

#[test]
fn answer_tags_are_ordinary_text_for_other_models() {
    // Prompts and eval harnesses ask models to wrap a final answer in
    // `<answer>` tags; a model whose tokenizer does not define them keeps them.
    let (content, _, _) = assert_parity("<answer>42</answer>", None);
    assert_eq!(content, "<answer>42</answer>");
    let tools = [tool("f")];
    let (content, _, _) = assert_parity("The result: <answer>42</answer>", Some(&tools));
    assert_eq!(content, "The result: <answer>42</answer>");
    let (content, reasoning, _) = assert_parity("<think>r</think><answer>42</answer>", None);
    assert_eq!(content, "<answer>42</answer>");
    assert_eq!(reasoning, "r");
}

#[test]
fn aya_response_markers_are_stripped_streamed_and_non_streamed() {
    let (content, _, _) = assert_parity("<|START_RESPONSE|>Hi<|END_RESPONSE|>", None);
    assert_eq!(content, "Hi");
    let mut filter = StreamFilter::new();
    let mut content = String::new();
    for piece in ["<|START_RES", "PONSE|>Hi<|END_", "RESPONSE|>"] {
        content.push_str(filter.feed(piece).content.as_deref().unwrap_or(""));
    }
    content.push_str(filter.flush().content.as_deref().unwrap_or(""));
    assert_eq!(content, "Hi");
}

// -- 5. gpt-oss Harmony channels --

/// Recorded from `mlxcel-server -m models/mlx/gpt-oss-20b-mxfp4` on main
/// (#2394 runtime check): the raw `delta.content` of a no-tools streamed
/// request, temperature 0.
const HARMONY_NO_TOOLS: &str = concat!(
    "<|channel|>analysis<|message|>The user asks: \"What is 17 times 3? Answer briefly.\" ",
    "So answer: 51.<|end|><|start|>assistant<|channel|>final<|message|>51"
);

/// Same server, a `get_weather` tool request. `<|call|>` is a stop token, so
/// the generation ends right after the arguments.
const HARMONY_TOOL_CALL: &str = concat!(
    "<|channel|>analysis<|message|>The user asks: \"What is the weather in Paris right now? ",
    "Use the tool.\" We need to call the get_weather function with city \"Paris\". ",
    "Then respond with the result.<|end|><|start|>assistant<|channel|>commentary ",
    "to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}"
);

#[test]
fn harmony_no_tools_transcript_streams_like_try_harmony() {
    let tools = [tool("get_weather")];
    let (content, reasoning, calls) = assert_parity(HARMONY_NO_TOOLS, Some(&tools));
    assert_eq!(content, "51");
    assert_eq!(
        reasoning,
        "The user asks: \"What is 17 times 3? Answer briefly.\" So answer: 51."
    );
    assert_eq!(calls, Some(Vec::new()));
    // A request without `tools` takes `clean_structural_tokens`, which must
    // route Harmony the same way.
    let (content, reasoning, _) = assert_parity(HARMONY_NO_TOOLS, None);
    assert_eq!(content, "51");
    assert!(reasoning.ends_with("So answer: 51."), "{reasoning:?}");
}

#[test]
fn harmony_tool_call_transcript_streams_like_try_harmony() {
    let tools = [tool("get_weather")];
    let (content, reasoning, calls) = assert_parity(HARMONY_TOOL_CALL, Some(&tools));
    assert_eq!(content, "");
    assert!(reasoning.starts_with("The user asks:"), "{reasoning:?}");
    let calls = calls.unwrap_or_default();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);
}

#[test]
fn harmony_terminators_do_not_strip_outside_harmony_output() {
    // `<|end|>` is also Phi-3's end-of-turn token; outside a Harmony message it
    // must not change what the filter emits.
    let mut filter = StreamFilter::new();
    let mut content = filter.feed("a<|end|>b").content.unwrap_or_default();
    content.push_str(filter.flush().content.as_deref().unwrap_or(""));
    assert_eq!(content, "a<|end|>b");
}

#[test]
fn literal_channel_marker_outside_harmony_output_is_kept() {
    // A non-Harmony reply that mentions the marker in plain text never reaches
    // `<|message|>`, so `try_harmony` declines and the non-streamed content
    // keeps the text. The stream must not strip it (and everything after it)
    // as an unterminated Harmony header at end of stream.
    let raw = "gpt-oss opens each message with <|channel|> and a channel name.";
    let (content, _, _) = assert_parity(raw, None);
    assert_eq!(content, raw);
}

#[test]
fn truncated_header_after_harmony_output_is_stripped() {
    // Generation cut off inside the second header: `try_harmony` stops at a
    // header with no `<|message|>`, so neither path shows its text.
    let raw = "<|channel|>analysis<|message|>Think.<|end|><|start|>assistant<|channel|>fin";
    let (content, reasoning, _) = assert_parity(raw, None);
    assert_eq!(content, "");
    assert_eq!(reasoning, "Think.");
}

// -- 6. Bounded header hold and Harmony isolation (#2394 security review) --

/// Feed `raw` in pieces of `width` characters, asserting after every `feed()`
/// that the filter buffers no more than one maximal pending header plus the
/// partial-match window. Returns the content streamed before `flush()` and the
/// full streamed content.
fn feed_bounded(raw: &str, width: usize) -> (String, String) {
    let mut filter = StreamFilter::new();
    let bound = super::MAX_HEADER_HOLD
        + super::HARMONY_ASSISTANT_CHANNEL.len()
        + filter.max_delim_len
        + width * 4;
    let chars: Vec<char> = raw.chars().collect();
    let mut live = String::new();
    for piece in chars.chunks(width) {
        let piece: String = piece.iter().collect();
        let out = filter.feed(&piece);
        live.push_str(out.content.as_deref().unwrap_or(""));
        assert!(
            filter.buffer.len() <= bound,
            "buffer grew to {} bytes (bound {bound}) at width {width}",
            filter.buffer.len()
        );
    }
    let mut all = live.clone();
    all.push_str(filter.flush().content.as_deref().unwrap_or(""));
    (live, all)
}

fn filler(words: usize) -> String {
    let mut text = "word ".repeat(words);
    text.push_str("end.");
    text
}

#[test]
fn literal_channel_marker_does_not_hold_the_rest_of_the_stream() {
    // A non-Harmony reply that mentions `<|channel|>` must keep streaming: the
    // marker is held only while it could still be a header, not until the end
    // of generation (which also made every `feed()` rescan the whole reply).
    let raw = format!("Harmony uses <|channel|> markers. {}", filler(2000));
    let (expected, _, _) = non_streamed(&raw, None);
    assert_eq!(expected, raw);
    for width in [1, 7, 64] {
        let (live, all) = feed_bounded(&raw, width);
        assert_eq!(all, expected, "width {width}");
        assert!(
            live.len() + 64 >= raw.len(),
            "only {} of {} bytes streamed before flush at width {width}",
            live.len(),
            raw.len()
        );
    }
    let (live, all) = feed_bounded(&raw, raw.len());
    assert_eq!(all, expected);
    assert!(
        live.len() + 64 >= raw.len(),
        "whole-text feed held the reply"
    );
}

#[test]
fn literal_muse_role_header_does_not_hold_the_rest_of_the_stream() {
    let raw = format!(
        "Muse writes <|start|>assistant to= before a recipient. {}",
        filler(2000)
    );
    let (expected, _, _) = non_streamed(&raw, None);
    assert_eq!(expected, raw);
    for width in [1, 7, 64, raw.len()] {
        let (live, all) = feed_bounded(&raw, width);
        assert_eq!(all, expected, "width {width}");
        assert!(live.len() + 64 >= raw.len(), "width {width} held the reply");
    }
}

#[test]
fn overlong_harmony_header_after_harmony_output_stays_hidden() {
    // After Harmony output, a header that never reaches `<|message|>` is not
    // content (`try_harmony` stops there). Holding it must stay bounded, and
    // the body behind an overlong header must not surface either.
    let unterminated = format!(
        "<|channel|>final<|message|>ok<|end|><|start|>assistant<|channel|>{}",
        "x ".repeat(3000)
    );
    let late_message = format!(
        "<|channel|>final<|message|>ok<|end|><|start|>assistant<|channel|>{}<|message|>secret",
        "x".repeat(1000)
    );
    for raw in [unterminated, late_message] {
        let (expected, _, _) = non_streamed(&raw, None);
        assert_eq!(expected, "ok");
        for width in [1, 7, 64, raw.len()] {
            let (_, all) = feed_bounded(&raw, width);
            assert_eq!(all, expected, "width {width}");
        }
    }
}

#[test]
fn harmony_tool_arguments_keep_foreign_close_tags_out_of_content() {
    // Inside a Harmony message only Harmony markers move the filter: a Hermes
    // `</tool_call>` in the arguments must not end suppression and stream the
    // rest of the call as content (#1743).
    let raw = concat!(
        "<|channel|>analysis<|message|>Call the tool.<|end|><|start|>assistant<|channel|>commentary ",
        "to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"</tool_call> Paris\"}"
    );
    let tools = [tool("get_weather")];
    let (content, reasoning, calls) = assert_parity(raw, Some(&tools));
    assert_eq!(content, "");
    assert_eq!(reasoning, "Call the tool.");
    let calls = calls.unwrap_or_default();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, r#"{"city":"</tool_call> Paris"}"#);
    let (content, _, _) = assert_parity(raw, None);
    assert_eq!(content, "");
}

#[test]
fn harmony_analysis_keeps_foreign_think_close_out_of_content() {
    // A `</think>` the model writes inside its `analysis` channel is text, not
    // the end of reasoning; the rest of the chain-of-thought must not stream as
    // content.
    let raw = concat!(
        "<|channel|>analysis<|message|>The tag </think> closes a block. So answer: 51.<|end|>",
        "<|start|>assistant<|channel|>final<|message|>51"
    );
    let (content, reasoning, _) = assert_parity(raw, None);
    assert_eq!(content, "51");
    assert_eq!(reasoning, "The tag </think> closes a block. So answer: 51.");
    let tools = [tool("get_weather")];
    let (content, _, _) = assert_parity(raw, Some(&tools));
    assert_eq!(content, "51");
}

// -- 7. Llama 3.x `<|python_tag|>` tool calls (#2470) --

/// The GB10 `meta-llama-3.1-8b-instruct-4bit` reply to a `get_weather`
/// request: the call runs to end of stream (`<|eom_id|>` is a stop token).
const LLAMA3_PYTHON_TAG: &str =
    r#"<|python_tag|>{"name": "get_weather", "parameters": {"city": "Seoul"}}"#;

fn assert_one_seoul_call(calls: Option<Vec<ParsedToolCall>>) {
    let calls = calls.unwrap_or_default();
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0].name, "get_weather");
    // The arguments keep the model's own spelling (#2396).
    assert_eq!(calls[0].arguments, r#"{"city": "Seoul"}"#);
}

#[test]
fn llama3_python_tag_call_is_not_streamed_as_content() {
    let tools = [tool("get_weather")];
    let (content, reasoning, calls) = assert_parity(LLAMA3_PYTHON_TAG, Some(&tools));
    assert_eq!(content, "");
    assert_eq!(reasoning, "");
    assert_one_seoul_call(calls);
    // Tool markup is never content, with or without `tools` (#1743).
    let (content, _, _) = assert_parity(LLAMA3_PYTHON_TAG, None);
    assert_eq!(content, "");
}

#[test]
fn llama3_python_tag_call_closed_by_eom_id_matches_non_streamed() {
    let raw = format!("{LLAMA3_PYTHON_TAG}<|eom_id|>");
    let tools = [tool("get_weather")];
    let (content, _, calls) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, "");
    assert_one_seoul_call(calls);
    let (content, _, _) = assert_parity(&raw, None);
    assert_eq!(content, "");
}

#[test]
fn llama3_python_tag_call_after_visible_text_keeps_only_the_text() {
    let raw = format!("Let me check.{LLAMA3_PYTHON_TAG}");
    let tools = [tool("get_weather")];
    let (content, _, calls) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, "Let me check.");
    assert_one_seoul_call(calls);
    let (content, _, _) = assert_parity(&raw, None);
    assert_eq!(content, "Let me check.");
}

#[test]
fn llama3_python_tag_call_to_an_unknown_tool_is_still_not_content() {
    let tools = [tool("get_time")];
    let (content, _, calls) = assert_parity(LLAMA3_PYTHON_TAG, Some(&tools));
    assert_eq!(content, "");
    assert_eq!(calls, Some(Vec::new()));
}

// -- 8. Parity gaps left by #2458 (#2464) --

/// What a `--reasoning-format none` streaming client receives in
/// `delta.content`: the filter's content plus the thoughts-in-content form the
/// routes build with `ThinkingDelimiterEcho::thoughts_in_content`.
fn streamed_reasoning_none(pieces: &[&str]) -> String {
    let mut filter = StreamFilter::new();
    let mut echo = crate::server::routes::chat::ThinkingDelimiterEcho::new(None);
    let mut content = String::new();
    let outputs = pieces
        .iter()
        .map(|piece| filter.feed(piece))
        .collect::<Vec<_>>()
        .into_iter()
        .chain([filter.flush()]);
    for out in outputs {
        content.push_str(&echo.thoughts_in_content(&out).unwrap_or_default());
        content.push_str(out.content.as_deref().unwrap_or(""));
    }
    content
}

/// The non-streamed `--reasoning-format none` `message.content`, shaped as the
/// chat route shapes it, and its `reasoning_content`.
fn non_streamed_reasoning_none(raw: &str, tools: Option<&[Tool]>) -> (String, Option<String>) {
    let (answer, reasoning, _) = non_streamed(raw, tools);
    let reasoning = Some(reasoning).filter(|r| !r.is_empty());
    let shaped = crate::server::shape_response(
        crate::server::ReasoningFormat::None,
        answer.clone(),
        || {
            crate::server::tool_calls::content_with_thinking_block(
                raw,
                &answer,
                reasoning.as_deref(),
            )
        },
        reasoning.clone(),
    );
    (shaped.content, shaped.reasoning_content)
}

#[test]
fn harmony_under_reasoning_format_none_streams_only_the_answer() {
    // Item 1: Harmony has no thinking-marker pair, so `none` renders the
    // answer alone on both paths, and no `reasoning_content` on either.
    let tools = [tool("get_weather")];
    for tools in [None, Some(&tools[..])] {
        let (expected, reasoning) = non_streamed_reasoning_none(HARMONY_NO_TOOLS, tools);
        assert_eq!(expected, "51");
        assert_eq!(reasoning, None);
        for pieces in chunkings(HARMONY_NO_TOOLS) {
            assert_eq!(
                streamed_reasoning_none(&pieces),
                expected,
                "content differs for chunking {pieces:?}"
            );
        }
    }
    // A delimited family keeps its block on both paths.
    let raw = "<think>r</think>\n\nAnswer";
    let (expected, _) = non_streamed_reasoning_none(raw, None);
    assert_eq!(expected, raw);
    for pieces in chunkings(raw) {
        assert_eq!(
            streamed_reasoning_none(&pieces),
            expected,
            "chunking {pieces:?}"
        );
    }
}

#[test]
fn harmony_role_header_recipient_is_a_tool_call_on_both_paths() {
    // Item 2: the recipient sits in the role header, not the channel header.
    let raw = concat!(
        "<|channel|>analysis<|message|>Need the weather.<|end|>",
        "<|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|>json",
        "<|message|>{\"city\":\"Paris\"}"
    );
    let tools = [tool("get_weather")];
    let (content, reasoning, calls) = assert_parity(raw, Some(&tools));
    assert_eq!(content, "");
    assert_eq!(reasoning, "Need the weather.");
    let calls = calls.unwrap_or_default();
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, r#"{"city":"Paris"}"#);
    let (content, _, _) = assert_parity(raw, None);
    assert_eq!(content, "");
}

#[test]
fn whitespace_after_a_leading_tool_call_is_trimmed() {
    // Item 3: no visible text before the call, so the separator is leading
    // whitespace the non-streamed content trims.
    let raw = concat!(
        r#"<tool_call>{"name": "f", "arguments": {}}</tool_call>"#,
        "\nB"
    );
    let (content, _, _) = assert_parity(raw, None);
    assert_eq!(content, "B");
    let tools = [tool("g")];
    let (content, _, _) = assert_parity(raw, Some(&tools));
    assert_eq!(content, "B");
}

#[test]
fn harmony_content_messages_are_joined_with_a_newline() {
    // Item 4: two content messages, each body trimmed, joined by `\n`.
    let raw = concat!(
        "<|channel|>commentary<|message|>Checking. <|end|>",
        "<|start|>assistant<|channel|>final<|message|> 51 <|return|>"
    );
    let tools = [tool("get_weather")];
    let (content, _, _) = assert_parity(raw, Some(&tools));
    assert_eq!(content, "Checking.\n51");
    let (content, _, _) = assert_parity(raw, None);
    assert_eq!(content, "Checking.\n51");
}

#[test]
fn minimax_m3_schemaless_leaves_are_the_same_streamed_and_not() {
    // #3739: under a tool schema a leaf with no schema of its own stays the
    // string the model wrote, whichever way the stream was chunked.
    const NS: &str = "]<]minimax[>[";
    let el = |name: &str, body: &str| format!("{NS}<{name}>{body}{NS}</{name}>");
    let leaves = [el("k", "true"), el("zip", "02134"), el("n", "42")].concat();
    let policy = el("policy", &el("Condition", &el("StringEquals", &leaves)));
    let raw = format!(
        "Checking.{NS}<tool_call>{NS}<invoke name=\"validate_policy\">{policy}{}{NS}</invoke>{NS}</tool_call>",
        el("flag", "true")
    );
    let mut tools = [tool("validate_policy")];
    tools[0].function.parameters = Some(serde_json::json!({
        "type": "object",
        "properties": {"policy": {"type": "object"}},
        "required": ["policy"]
    }));
    let (content, _, calls) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, "Checking.");
    let calls = calls.expect("a request with tools parses calls");
    assert_eq!(calls.len(), 1);
    let args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
    assert_eq!(
        args,
        serde_json::json!({
            "policy": {"Condition": {"StringEquals": {"k": "true", "zip": "02134", "n": "42"}}},
            "flag": "true"
        })
    );
    // A tool that declares no parameters still puts the call in that context.
    let (_, _, calls) = assert_parity(&raw, Some(&[tool("validate_policy")]));
    let args: serde_json::Value =
        serde_json::from_str(&calls.expect("calls")[0].arguments).unwrap();
    assert_eq!(args["flag"], "true");
    assert_eq!(args["policy"]["Condition"]["StringEquals"]["zip"], "02134");
}

#[test]
fn minimax_m3_schema_shapes_are_the_same_streamed_and_not() {
    // #3739: an `additionalProperties` schema types its values, an `item` list
    // under Pydantic's `Optional[list]` keeps the context, and an untyped `{}`
    // is no schema, whichever way the stream was chunked.
    const NS: &str = "]<]minimax[>[";
    let el = |name: &str, body: &str| format!("{NS}<{name}>{body}{NS}</{name}>");
    let items = [el("item", "42"), el("item", "true"), el("item", "02134")].concat();
    let body = [
        el("scores", &el("a", "5")),
        el("xs", &items),
        el("v", "02134"),
    ]
    .concat();
    let raw = format!("{NS}<tool_call>{NS}<invoke name=\"f\">{body}{NS}</invoke>{NS}</tool_call>");
    let mut tools = [tool("f")];
    tools[0].function.parameters = Some(serde_json::json!({
        "type": "object",
        "properties": {
            "scores": {"type": "object", "additionalProperties": {"type": "integer"}},
            "xs": {"anyOf": [{"items": {}, "type": "array"}, {"type": "null"}]},
            "v": {}
        }
    }));
    let (_, _, calls) = assert_parity(&raw, Some(&tools));
    let args: serde_json::Value =
        serde_json::from_str(&calls.expect("calls")[0].arguments).unwrap();
    assert_eq!(
        args,
        serde_json::json!({"scores": {"a": 5}, "xs": ["42", "true", "02134"], "v": "02134"})
    );
}

#[test]
fn minimax_m3_block_leaves_no_namespace_residue_without_tools() {
    // Item 5: the namespace token in front of `<tool_call>` is part of the
    // block, not content.
    const NS: &str = "]<]minimax[>[";
    let raw = format!(
        "Let me check.{NS}<tool_call>{NS}<invoke name=\"f\">{NS}<x>1{NS}</x>{NS}</invoke>{NS}</tool_call>"
    );
    let (content, _, _) = assert_parity(&raw, None);
    assert_eq!(content, "Let me check.");
    let tools = [tool("g")];
    let (content, _, _) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, "Let me check.");
    let tools = [tool("f")];
    let (content, _, calls) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, "Let me check.");
    assert_eq!(calls.map(|c| c.len()), Some(1));
    // Cut off inside the block: dropped through the end on both paths.
    let unclosed = format!("Let me check.{NS}<tool_call>{NS}<invoke name=\"f\">");
    let (content, _, _) = assert_parity(&unclosed, None);
    assert_eq!(content, "Let me check.");
}

#[test]
fn minimax_m3_slashed_object_keys_parse_the_same_streamed() {
    // Parameter names such as `aws:ResourceTag/team` keep their `/` on both
    // paths, at every chunking, and the call's arguments carry the whole key.
    const NS: &str = "]<]minimax[>[";
    let el = |name: &str, body: &str| format!("{NS}<{name}>{body}{NS}</{name}>");
    let keys = [
        el("aws:ResourceTag/team", "a"),
        el("aws:RequestTag/${TagKey}", "b"),
        el("application/json", "c"),
    ]
    .concat();
    let policy = el("policy", &el("Condition", &el("StringEquals", &keys)));
    let raw = format!(
        "Checking.{NS}<tool_call>{NS}<invoke name=\"validate_policy\">{policy}{NS}</invoke>{NS}</tool_call>"
    );
    let tools = [tool("validate_policy")];
    let (content, _, calls) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, "Checking.");
    let calls = calls.expect("one call");
    assert_eq!(calls.len(), 1);
    let arguments: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
    assert_eq!(
        arguments,
        serde_json::json!({"policy": {"Condition": {"StringEquals": {
            "aws:ResourceTag/team": "a",
            "aws:RequestTag/${TagKey}": "b",
            "application/json": "c",
        }}}})
    );
}

#[test]
fn kimi_vl_think_markers_route_to_reasoning() {
    // Item 6: Kimi-VL-Thinking writes `◁think▷...◁/think▷` before its answer.
    let raw = "◁think▷Count the shapes.◁/think▷There are 3.";
    let (content, reasoning, _) = assert_parity(raw, None);
    assert_eq!(content, "There are 3.");
    assert_eq!(reasoning, "Count the shapes.");
    let tools = [tool("f")];
    let (content, reasoning, _) = assert_parity(raw, Some(&tools));
    assert_eq!(content, "There are 3.");
    assert_eq!(reasoning, "Count the shapes.");
}

#[test]
fn harmony_analysis_messages_are_joined_with_a_newline() {
    // Item 7: two analysis messages, joined by `\n` as `try_harmony` joins them.
    let raw = concat!(
        "<|channel|>analysis<|message|>First thought. <|end|>",
        "<|start|>assistant<|channel|>analysis<|message|>Second thought.<|end|>",
        "<|start|>assistant<|channel|>final<|message|>51"
    );
    let tools = [tool("get_weather")];
    let (content, reasoning, _) = assert_parity(raw, Some(&tools));
    assert_eq!(content, "51");
    assert_eq!(reasoning, "First thought.\nSecond thought.");
    // The no-tools route replays the filter for reasoning; it must agree with
    // the parser too.
    let (_, reasoning, _) = assert_parity(raw, None);
    assert_eq!(
        Some(reasoning),
        parse_tool_calls(raw, None).reasoning_content
    );
}

#[test]
fn whitespace_before_a_tool_call_marker_is_not_streamed() {
    // Item 8: the whitespace is trailing content once the call takes the rest
    // of the reply.
    let tools = [tool("get_weather")];
    let hermes = concat!(
        "Let me check.\n\n",
        r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Seoul"}}</tool_call>"#
    );
    let python_tag = format!("Let me check.\n\n{LLAMA3_PYTHON_TAG}");
    for raw in [hermes, python_tag.as_str()] {
        let (content, _, calls) = assert_parity(raw, Some(&tools));
        assert_eq!(content, "Let me check.");
        assert_eq!(calls.map(|c| c.len()), Some(1));
        let (content, _, _) = assert_parity(raw, None);
        assert_eq!(content, "Let me check.");
    }
    // Visible text after the call keeps the whitespace on both sides of it.
    let raw = concat!(
        "A \n",
        r#"<tool_call>{"name": "f", "arguments": {}}</tool_call>"#,
        "\nB"
    );
    let (content, _, _) = assert_parity(raw, None);
    assert_eq!(content, "A \n\nB");
}

#[test]
fn harmony_role_header_with_unusual_whitespace_is_held_until_it_resolves() {
    // Security review of #2464: a role suffix other than the exact Muse
    // `<|start|>assistant to=` must not drain as content before its
    // `<|channel|>` arrives, or the call arguments stream as content.
    let tools = [tool("f")];
    for sep in ["  ", "\t", "\n"] {
        let raw = format!(
            "<|start|>assistant{sep}to=functions.f<|channel|>commentary json<|message|>{{\"a\":1}}<|call|>"
        );
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, "", "separator {sep:?}");
        assert_eq!(calls.map(|c| c.len()), Some(1), "separator {sep:?}");
        let (content, _, _) = assert_parity(&raw, None);
        assert_eq!(content, "", "separator {sep:?}");
    }
}

// -- 9. Muse Glimmer primed and post-`<|eom|>` recipient headers (#3025) --

#[test]
fn muse_primed_user_and_tool_headers_match_non_streamed_across_chunkings() {
    let primed_user = " to=user<|message|>안녕하세요! 반갑습니다.<|eot|>";
    let (content, reasoning, _) = assert_parity(primed_user, None);
    assert_eq!(content, "안녕하세요! 반갑습니다.");
    assert_eq!(reasoning, "");

    let tools = [tool("weather.get_current")];
    let primed_tool = concat!(
        " to=weather.get_current<|message|><atem:function_calls>",
        "<atem:invoke name=\"weather.get_current\">",
        "<atem:parameter name=\"city\">Seoul</atem:parameter>",
        "</atem:invoke></atem:function_calls><|eot|>"
    );
    let (content, reasoning, calls) = assert_parity(primed_tool, Some(&tools));
    assert_eq!(content, "");
    assert_eq!(reasoning, "");
    assert_eq!(calls.map(|c| c.len()), Some(1));
    let (content, _, _) = assert_parity(primed_tool, None);
    assert_eq!(content, "");

    let multi_channel = concat!(
        " to=self<|message|> First thought. <|eom|>\n",
        "to=self<|message|> Second thought. <|eom|>\n",
        "<|start|>assistant to=user<|message|> Part 1. <|eom|>",
        " to=user<|message|> Part 2. <|eot|>"
    );
    let (content, reasoning, _) = assert_parity(multi_channel, Some(&tools));
    assert_eq!(content, "Part 1.\nPart 2.");
    assert_eq!(reasoning, "First thought.\nSecond thought.");
    let (content, reasoning, _) = assert_parity(multi_channel, None);
    assert_eq!(content, "Part 1.\nPart 2.");
    assert_eq!(reasoning, "First thought.\nSecond thought.");
}

#[test]
fn overlong_primed_to_prefix_does_not_hold_the_stream() {
    let raw = format!("to={} {}", "x".repeat(400), filler(2000));
    let (expected, _, _) = non_streamed(&raw, None);
    assert_eq!(expected, raw);
    for width in [1, 7, 64, raw.len()] {
        let (live, all) = feed_bounded(&raw, width);
        assert_eq!(all, expected, "width {width}");
        assert!(live.len() + 64 >= raw.len(), "width {width} held the reply");
    }
}

// -- Inkling tool calls (#3228) --

const INKLING_THINK_THEN_CALL: &str = concat!(
    "<|message_model|><|content_thinking|>I need the weather tool.<|end_message|>",
    "<|message_model|><|content_text|>Checking.<|end_message|>",
    "<|message_model|>get_weather<|content_invoke_tool_json|>",
    r#"{"name":"get_weather","args":{"city":"Warsaw"}}<|end_message|>"#,
);

#[test]
fn inkling_thinking_then_call_streams_no_recipient_or_json() {
    let tools = [tool("get_weather")];
    let (content, reasoning, calls) = assert_parity(INKLING_THINK_THEN_CALL, Some(&tools));
    assert_eq!(content, "Checking.");
    assert_eq!(reasoning, "I need the weather tool.");
    let calls = calls.expect("tools were requested");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, r#"{"city":"Warsaw"}"#);
    // A no-tools request still never shows the call markup.
    let (content, _, _) = assert_parity(INKLING_THINK_THEN_CALL, None);
    assert_eq!(content, "Checking.");
}

#[test]
fn inkling_two_calls_with_thinking_between_leave_no_content() {
    let raw = concat!(
        "<|message_model|><|content_thinking|>First Warsaw.<|end_message|>",
        "<|message_model|>get_weather<|content_invoke_tool_json|>",
        r#"{"name":"get_weather","args":{"city":"Warsaw"}}<|end_message|>"#,
        "<|message_model|><|content_thinking|>Then Paris.<|end_message|>",
        "<|message_model|>get_weather<|content_invoke_tool_json|>",
        r#"{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>"#,
    );
    let tools = [tool("get_weather")];
    let (content, _, calls) = assert_parity(raw, Some(&tools));
    assert_eq!(content, "");
    let calls = calls.expect("tools were requested");
    let cities: Vec<_> = calls.iter().map(|call| call.arguments.as_str()).collect();
    assert_eq!(cities, [r#"{"city":"Warsaw"}"#, r#"{"city":"Paris"}"#]);
}

#[test]
fn inkling_malformed_payloads_yield_no_call_and_no_markup() {
    let tools = [tool("get_weather")];
    for body in [
        r#"{"name":"get_weather","args":{"city":"War"#,
        r#"{"args":{"city":"Warsaw"}}"#,
        r#"{"name":"get_weather","args":"Warsaw"}"#,
    ] {
        let raw = format!(
            "<|message_model|><|content_text|>Let me check.<|end_message|>\
             <|message_model|>get_weather<|content_invoke_tool_json|>{body}<|end_message|>"
        );
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(calls, Some(Vec::new()), "body {body}");
        assert_eq!(content, "Let me check.", "body {body}");
    }
}

#[test]
fn inkling_message_header_without_a_call_streams_unchanged() {
    // A long run after `<|message_model|>` is not a recipient and is not held.
    let raw = format!("<|message_model|>{}", filler(600));
    let (expected, _, _) = non_streamed(&raw, None);
    for width in [1, 7, raw.len()] {
        let (live, all) = feed_bounded(&raw, width);
        assert_eq!(all, expected, "width {width}");
        assert!(
            live.len() + 300 >= expected.len(),
            "width {width} held the reply"
        );
    }
}

// -- #3209: Mistral `[THINK]` reasoning, and reasoning after an in-reasoning call --

#[test]
fn mistral_think_pair_routes_to_reasoning() {
    // Magistral / Ministral reasoning write `[THINK]...[/THINK]` ahead of the
    // answer; `chunkings` covers widths 1, 2, 3, 5, 7 and every two-piece split.
    let raw = "[THINK]reasoning[/THINK]answer";
    let (content, reasoning, _) = assert_parity(raw, None);
    assert_eq!(content, "answer");
    assert_eq!(reasoning, "reasoning");
    let tools = [tool("f")];
    let (content, reasoning, calls) = assert_parity(raw, Some(&tools));
    assert_eq!(content, "answer");
    assert_eq!(reasoning, "reasoning");
    assert_eq!(calls, Some(Vec::new()));

    // Reasoning, then a Mistral call: the call is parsed, not content.
    let raw = r#"[THINK]need f[/THINK][TOOL_CALLS]f[ARGS]{"x": 1}"#;
    let (content, reasoning, calls) = assert_parity(raw, Some(&tools));
    assert_eq!(content, "");
    assert_eq!(reasoning, "need f");
    let calls = calls.expect("tools requested");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "f");

    // `[T` held at a fragment boundary: it could still become `[THINK]` or
    // `[TOOL_CALLS]`, and resolves to whichever text follows.
    let mut filter = StreamFilter::new();
    let held = filter.feed("[T");
    assert_eq!((held.content, held.reasoning), (None, None));
    let out = filter.feed("HINK]r");
    assert_eq!(out.content, None);
    assert_eq!(out.reasoning.as_deref(), Some("r"));
    let mut filter = StreamFilter::new();
    assert_eq!(filter.feed("[T").content, None);
    let out = filter.feed("o be");
    assert_eq!(out.content.as_deref(), Some("[To be"));
}

#[test]
fn reasoning_after_in_reasoning_call_stays_reasoning() {
    let call = r#"<tool_call>{"name": "f", "arguments": {}}</tool_call>"#;
    let tools = [tool("f")];
    let raw = format!("<think>plan {call} more thought</think>answer");
    for tools in [None, Some(&tools[..])] {
        let (content, reasoning, calls) = assert_parity(&raw, tools);
        assert_eq!(content, "answer");
        assert_eq!(reasoning, format!("plan {call} more thought"));
        if let Some(calls) = calls {
            assert!(
                calls.is_empty(),
                "an example inside reasoning ran: {calls:?}"
            );
        }
    }
}

// -- DeepSeek-V4 DSML (#3205) --

const DSML_TWO_CALLS: &str = "<｜DSML｜tool_calls>
<｜DSML｜invoke name=\"get_weather\">
<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>
<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name=\"get_time\">
<｜DSML｜parameter name=\"tz\" string=\"true\">Europe/Paris</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls>";

/// No-tools request: the DSML block is removed from `content` streamed (at
/// chunk sizes 1, 3 and 17, and every other chunking `assert_parity` feeds)
/// and non-streamed, closed or not.
#[test]
fn dsml_block_is_suppressed_without_tools() {
    for raw in [
        format!("Checking the weather.\n\n{DSML_TWO_CALLS}"),
        format!("Checking the weather.\n\n{DSML_TWO_CALLS}\nDone."),
        // Unterminated at end of stream.
        "Checking.<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Par".to_string(),
    ] {
        let (content, _, _) = assert_parity(&raw, None);
        assert!(!content.contains("DSML"), "{content:?}");
        assert!(content.starts_with("Checking"), "{content:?}");
        let bounds: Vec<usize> = raw.char_indices().map(|(i, _)| i).chain([raw.len()]).collect();
        for width in [1usize, 3, 17] {
            let pieces: Vec<&str> = bounds
                .iter()
                .step_by(width)
                .zip(bounds.iter().step_by(width).skip(1).chain([&raw.len()]))
                .map(|(a, b)| &raw[*a..*b])
                .filter(|piece| !piece.is_empty())
                .collect();
            assert_eq!(pieces.concat(), raw);
            assert_eq!(streamed(&pieces, None).0, content, "width {width}");
        }
    }
}

#[test]
fn dsml_calls_and_content_agree_streamed_and_non_streamed() {
    let tools = [tool("get_weather"), tool("get_time")];
    let raw = format!("Let me check.\n\n{DSML_TWO_CALLS}");
    let (content, _, calls) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, "Let me check.");
    let calls = calls.expect("parsed");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].arguments, r#"{"city":"Paris","days":3}"#);
    // DeepSeek-V4 thinking: the reasoning closes before the call.
    let raw = format!("<think>Need the weather.</think>\n\n{DSML_TWO_CALLS}");
    let (content, reasoning, calls) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, "");
    assert_eq!(reasoning, "Need the weather.");
    assert_eq!(calls.map(|c| c.len()), Some(2));
}

/// A stray `</｜DSML｜tool_calls>` outside any block is a delimiter the stream
/// filter drops, so the non-streamed content of a parsed call drops it too.
#[test]
fn dsml_stray_block_close_is_dropped_streamed_and_non_streamed() {
    let tools = [tool("get_weather"), tool("get_time")];
    let raw = format!("Let me check.\n\n{DSML_TWO_CALLS}\nDone.</｜DSML｜tool_calls> Bye.");
    let (content, _, calls) = assert_parity(&raw, Some(&tools));
    assert!(!content.contains("DSML"), "{content:?}");
    assert_eq!(calls.map(|c| c.len()), Some(2));
}

// -- #3951: prose around Qwen3-Coder XML calls --
//
// The wrapped shape (Qwen3.5/3.6/3.8, Qwen4 and Qwen3-Coder templates). The
// bare shape without the `<tool_call>` wrapper is pinned under #3959 below.

const QWEN_F: &str =
    "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>";
const QWEN_G: &str = "<tool_call>\n<function=g>\n</function>\n</tool_call>";

/// Prose before, between and after Qwen3-Coder call blocks reaches `content`
/// on both paths, with and without a leading reasoning block.
#[test]
fn qwen3_coder_prose_around_calls_agrees_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g")];
    for think in ["", "<think>Need f then g.</think>\n\n"] {
        let raw = format!("{think}Checking.\n{QWEN_F}\nThen g.\n{QWEN_G}\nDone, see above.");
        let (content, reasoning, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, "Checking.\n\nThen g.\n\nDone, see above.");
        if !think.is_empty() {
            assert_eq!(reasoning, "Need f then g.");
        }
        let names: Option<Vec<String>> = calls.map(|c| c.into_iter().map(|c| c.name).collect());
        assert_eq!(names, Some(vec!["f".to_string(), "g".to_string()]));
    }
}

#[test]
fn qwen3_coder_issue_example_keeps_trailing_prose_on_both_paths() {
    let tools = [tool("f")];
    let raw = format!("Checking.\n{QWEN_F}\nDone, see above.");
    let (content, _, calls) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, "Checking.\n\nDone, see above.");
    assert_eq!(calls.map(|c| c.len()), Some(1));
}

#[test]
fn qwen3_coder_whitespace_only_gaps_agree_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g")];
    let (content, _, calls) = assert_parity(&format!("{QWEN_F}\n\n{QWEN_G}\n"), Some(&tools));
    assert_eq!(content, "");
    assert_eq!(calls.map(|c| c.len()), Some(2));
    let (content, _, calls) = assert_parity(&format!("A\n{QWEN_F}\n\n{QWEN_G}\nB"), Some(&tools));
    assert!(
        content.starts_with('A') && content.ends_with('B'),
        "{content:?}"
    );
    assert_eq!(calls.map(|c| c.len()), Some(2));
}

#[test]
fn qwen3_coder_unterminated_last_call_agrees_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g")];
    let raw = format!("Before.\n{QWEN_F}\nMiddle.\n<tool_call>\n<function=g>\n<parameter=y>\n2");
    let (content, _, _) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, "Before.\n\nMiddle.");
}

/// A block opened by a `<tool_call>` wrapper runs through its `</tool_call>`
/// on both paths: a nameless opener's body, a second function in the same
/// wrapper and stray text after `</function>` are block markup, and an
/// unclosed wrapper runs to the end of the text.
#[test]
fn qwen3_coder_wrapped_block_extent_agrees_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g")];
    let cases = [
        (
            "A\n<tool_call>\n<function=>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\nB".to_string(),
            "A\n\nB",
            0,
        ),
        (
            format!("A\n<tool_call>\n<function=>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\nB\n{QWEN_G}\nC"),
            "A\n\nB\n\nC",
            1,
        ),
        (
            "A\n<tool_call>\n<function=f>\n</function>\n<function=g>\n</function>\n</tool_call>\nB".to_string(),
            "A\n\nB",
            2,
        ),
        (
            "A\n<tool_call>\n<function=f>\n</function>\nnote\n</tool_call>\nB".to_string(),
            "A\n\nB",
            1,
        ),
        (
            "A\n<tool_call>\n<function=f>\n</function>\nB".to_string(),
            "A",
            1,
        ),
    ];
    for (raw, want, n) in cases {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
        assert_eq!(calls.map(|c| c.len()), Some(n), "{raw:?}");
    }
}

/// Wrapper tags outside every call block are delimiters the stream drops: a
/// stray `</tool_call>`, a closed `<tool_call>` holding no function and a
/// `<tool_call>` opened after the last call never reach `content` on either
/// path.
#[test]
fn qwen3_coder_stray_wrapper_tags_agree_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g")];
    let cases = [
        (format!("A </tool_call> B\n{QWEN_F}\nC"), "A  B\n\nC", 1),
        (format!("A\n{QWEN_F}\nB </tool_call> C"), "A\n\nB  C", 1),
        (format!("A\n{QWEN_F}\nB\n<tool_call>\n"), "A\n\nB", 1),
        (format!("A\n{QWEN_F}\nB <tool_call> D"), "A\n\nB", 1),
        (
            format!("A\n{QWEN_F}\nB <tool_call>junk</tool_call> C\n{QWEN_G}\nD"),
            "A\n\nB  C\n\nD",
            2,
        ),
    ];
    for (raw, want, n) in cases {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
        assert_eq!(calls.map(|c| c.len()), Some(n), "{raw:?}");
    }
}

// -- #3959: bare Qwen3-Coder `<function=` blocks --
//
// A request that parses tool calls turns a `<function=NAME>...</function>`
// block without the `<tool_call>` wrapper into a call; the stream suppresses
// exactly the bytes the final parse drops, and keeps the same prose.

const BARE_F: &str = "<function=f>\n<parameter=x>\n1\n</parameter>\n</function>";
const BARE_G: &str = "<function=g>\n</function>";

#[test]
fn bare_qwen3_coder_blocks_agree_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g")];
    let cases = [
        // A single block, and several.
        (BARE_F.to_string(), "", 1),
        (format!("{BARE_F}\n{BARE_G}"), "", 2),
        // Prose before, between and after.
        (
            format!("Checking.\n{BARE_F}\nThen g.\n{BARE_G}\nDone, see above."),
            "Checking.\n\nThen g.\n\nDone, see above.",
            2,
        ),
        // Truncated: a block that never closes runs to the end, and so does
        // a name cut off mid-generation.
        (
            "Before.\n<function=f>\n<parameter=x>\n1".to_string(),
            "Before.",
            1,
        ),
        ("Before. <function=read_fi".to_string(), "Before.", 0),
        // Whitespace and a `</tool_call>` right after `</function>` belong
        // to the block; a stray one elsewhere is dropped on both paths.
        (format!("A\n{BARE_G}\n</tool_call>\nB"), "A\n\nB", 1),
        (format!("A\n{BARE_G}\nB </tool_call> C"), "A\n\nB  C", 1),
        // Wrapped and bare blocks in one reply.
        (format!("A\n{QWEN_F}\nB\n{BARE_G}\nC"), "A\n\nB\n\nC", 2),
        // Two functions in one wrapper stay one block.
        (
            "A\n<tool_call>\n<function=f>\n</function>\n<function=g>\n</function>\n</tool_call>\nB"
                .to_string(),
            "A\n\nB",
            2,
        ),
        // A name that ends at `<` instead of `>` after a Qwen block, and as
        // the first block, where Functionary v3.1 claims the reply.
        (format!("{BARE_G}\n<function=f\n</function>\nok"), "ok", 2),
        ("<function=g\n</function>\nok".to_string(), "ok", 0),
        // Functionary v3.1 bodies: blocks through `</function>`, prose kept.
        (
            "A <function=f>{\"x\": 1}</function> B <function=g>{}</function> C".to_string(),
            "A  B  C",
            2,
        ),
    ];
    for (raw, want, n) in cases {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
        assert_eq!(calls.map(|c| c.len()), Some(n), "{raw:?}");
    }
}

/// Text that only mentions `<function=` streams as the final parse keeps it:
/// a partial opener that turns out to be other text is released, a mention
/// Functionary v3.1 claims runs to its `</function>` or the end, and after a
/// Qwen3-Coder block a nameless opener is dropped with the prose around it
/// kept.
#[test]
fn bare_function_mentions_agree_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g")];
    let cases = [
        (
            "Use a <func tion here.".to_string(),
            "Use a <func tion here.",
            0,
        ),
        (
            "Write <function> tags.".to_string(),
            "Write <function> tags.",
            0,
        ),
        ("Ends with <functio".to_string(), "Ends with <functio", 0),
        // A mention Functionary v3.1 does not claim stays text (#3968).
        (
            "Use <function=NAME> tags.".to_string(),
            "Use <function=NAME> tags.",
            0,
        ),
        ("A <function=> B".to_string(), "A <function=> B", 0),
        ("A <function=x> B </function> C".to_string(), "A  C", 0),
        (format!("A\n{BARE_G}\nB <function=> C"), "A\n\nB  C", 1),
        (
            format!("A\n{BARE_G}\nB <function= > C <function=<x> D"),
            "A\n\nB  C <x> D",
            1,
        ),
    ];
    for (raw, want, n) in cases {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
        assert_eq!(calls.map(|c| c.len()), Some(n), "{raw:?}");
    }
}

/// A bare block after a closed reasoning block: the reasoning stays
/// reasoning and the block is a call, as in the final parse.
#[test]
fn bare_block_after_a_reasoning_block_agrees_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g")];
    let raw = format!("<think>Need f.</think>\n\nChecking.\n{BARE_F}\nDone.");
    let (content, reasoning, calls) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, "Checking.\n\nDone.");
    assert_eq!(reasoning, "Need f.");
    assert_eq!(calls.map(|c| c.len()), Some(1));
    let raw = format!("<think>Need g.</think>{BARE_G}");
    let (content, reasoning, calls) = assert_parity(&raw, Some(&tools));
    assert_eq!(content, "");
    assert_eq!(reasoning, "Need g.");
    assert_eq!(calls.map(|c| c.len()), Some(1));
}

/// Without tools nothing is parsed, so a bare block is text on both paths.
#[test]
fn bare_block_on_a_no_tools_request_stays_text() {
    let raw = format!("Checking.\n{BARE_F}\nDone.");
    let (content, _, _) = assert_parity(&raw, None);
    assert_eq!(content, raw);
}

/// Past the call cap the stream stops where the final parse does. Fed whole
/// and per character only: every two-piece split of a reply this long would
/// be quadratic.
#[test]
fn bare_blocks_past_the_call_cap_agree_streamed_and_non_streamed() {
    use crate::server::tool_calls::formats::QWEN3_CODER_MAX_CALLS;
    let tools = [tool("g")];
    let raw = format!(
        "Intro.\n{}\nmiddle\n{BARE_G}\ntail",
        format!("{BARE_G} x ").repeat(QWEN3_CODER_MAX_CALLS)
    );
    let expected = non_streamed(&raw, Some(&tools));
    let chars: Vec<String> = raw.chars().map(String::from).collect();
    let per_char: Vec<&str> = chars.iter().map(String::as_str).collect();
    for pieces in [vec![raw.as_str()], per_char] {
        let got = streamed(&pieces, Some(&tools));
        assert_eq!(
            got.0,
            expected.0,
            "content differs ({} pieces)",
            pieces.len()
        );
        assert_eq!(got.2, expected.2);
    }
    assert!(
        expected.0.ends_with("middle"),
        "{:?}",
        &expected.0[expected.0.len() - 20..]
    );
    assert_eq!(expected.2.map(|c| c.len()), Some(QWEN3_CODER_MAX_CALLS));
}

/// Openers that never decide are scanned within the hold bound, so a reply
/// full of them stays linear however it is chunked.
#[test]
fn undecided_bare_openers_scan_in_linear_time() {
    let tools = [tool("f")];
    let raw = "<function=".repeat(100_000);
    let started = std::time::Instant::now();
    for pieces in [
        vec![raw.as_str()],
        vec![&raw[..raw.len() / 2], &raw[raw.len() / 2..]],
    ] {
        streamed(&pieces, Some(&tools));
    }
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
}

/// A tool-call block of a family the dispatcher tries ahead of Functionary
/// v3.1 claims the reply when it comes first, so a later bare block is text
/// that parser keeps; a first `<tool_call>` that wraps a Functionary body
/// hands later bare blocks to Functionary's extents.
#[test]
fn bare_blocks_after_a_claiming_call_agree_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g")];
    let cases = [
        // Hermes JSON in the first wrapper: the bare block stays text.
        (
            format!(
                "<tool_call>\n{{\"name\": \"f\", \"arguments\": {{}}}}\n</tool_call>\nSee {BARE_G} done."
            ),
            format!("See {BARE_G} done."),
            1,
        ),
        // Gemma 4 call first: the same.
        (
            format!("<|tool_call>call:f{{}}<tool_call|>\nSee {BARE_G} done."),
            format!("See {BARE_G} done."),
            1,
        ),
        // A wrapped Functionary body: a later nameless opener runs to the
        // end, as Functionary drops an unterminated block.
        (
            "<tool_call>\n<function=f>{\"x\": 1}</function>\n</tool_call>\nA <function=> B"
                .to_string(),
            "A".to_string(),
            1,
        ),
    ];
    for (raw, want, n) in cases {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
        assert_eq!(calls.map(|c| c.len()), Some(n), "{raw:?}");
    }
}

/// A DSML block ahead of a bare block claims the reply like Hermes and
/// Gemma 4 do, so the bare block stays text on both paths.
#[test]
fn bare_blocks_after_a_dsml_call_agree_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g"), tool("get_weather")];
    let dsml = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    for raw in [
        format!("{dsml}\nSee {BARE_G} done."),
        format!("Intro.\n{dsml}\nSee {BARE_G} done."),
    ] {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert!(content.contains(BARE_G), "{content:?}");
        assert_eq!(calls.map(|c| c.len()), Some(1), "{raw:?}");
    }
}

/// The first wrapper body decides which parser owns the reply even when it
/// opens after prose or whitespace, and however the pieces split the peek.
#[test]
fn first_wrapper_body_decides_later_bare_blocks_under_every_chunking() {
    let tools = [tool("f"), tool("g")];
    let hermes = r#"<tool_call>{"name": "f", "arguments": {}}</tool_call>"#;
    let cases = [
        format!("Intro.\n{hermes}\n{BARE_G}\nTail."),
        format!(
            "<tool_call>\n\n  {{\"name\": \"f\", \"arguments\": {{}}}}\n</tool_call>\n{BARE_G}"
        ),
        format!("{QWEN_F}\n{hermes}\n{BARE_G}\nTail."),
        format!("<tool_call>   \n  <function=f>\n</function>\n</tool_call>\n{BARE_G}\nTail."),
    ];
    for raw in cases {
        assert_parity(&raw, Some(&tools));
    }
}

// -- #3968: the remaining family gaps --

/// A bare block that comes before a `<tool_call>` owns the reply: the stream
/// has suppressed it by the time the wrapper arrives, so the final parse
/// yields to its family instead of handing the reply to `try_hermes`.
#[test]
fn bare_block_before_a_hermes_call_owns_the_reply_on_both_paths() {
    let tools = [tool("f"), tool("g")];
    let hermes = r#"<tool_call>{"name": "g", "arguments": {}}</tool_call>"#;
    let cases = [
        (format!("A\n{BARE_F}\nB\n{hermes}\nC"), "A\n\nB\n\nC"),
        (
            format!("A <function=f>{{\"x\": 1}}</function> B {hermes} C"),
            "A  B  C",
        ),
    ];
    for (raw, want) in cases {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
        let calls = calls.unwrap_or_default();
        assert_eq!(calls.len(), 1, "{raw:?}");
        assert_eq!(calls[0].name, "f", "{raw:?}");
    }
}

/// A Pythonic or Llama 3.x call region suppresses the stream through its end
/// marker (or the end), before or after a bare block, so the content of the
/// bare block's parser drops the same region instead of keeping its markup.
/// The reply's calls are the ones a stream sends (#4084): a `<|python_tag|>`
/// call that streams before the bare block is the reply's call, and the
/// block after it is not one on either path.
#[test]
fn later_family_regions_around_bare_blocks_agree_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g")];
    let pythonic = "<|tool_call_start|>[g()]<|tool_call_end|>";
    let llama = r#"<|python_tag|>{"name": "g", "parameters": {}}"#;
    let cases = [
        (format!("A {pythonic} B\n{BARE_F}\nC"), "A", "f"),
        (
            format!("A {pythonic} B <function=f>{{\"x\": 1}}</function> C"),
            "A",
            "f",
        ),
        (format!("A\n{BARE_F}\nB {pythonic} C"), "A\n\nB", "f"),
        (
            format!("A {llama}<|eom_id|> B\n{BARE_F}\nC"),
            "A  B\n\nC",
            "g",
        ),
        (format!("A {llama} B\n{BARE_F}\nC"), "A", "g"),
        (
            format!("A\n{BARE_F}\nB {llama}<|eom_id|> C"),
            "A\n\nB  C",
            "f",
        ),
    ];
    for (raw, want, name) in cases {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
        let names: Vec<String> = calls
            .unwrap_or_default()
            .into_iter()
            .map(|call| call.name)
            .collect();
        assert_eq!(names, [name], "{raw:?}");
    }
}

/// Every decision about an opener reads the same bounded window on both
/// paths: a Qwen3-Coder name longer than the window is a name, a first bare
/// opener undecided inside it is text, and a first wrapper whose header runs
/// past it is Qwen3-Coder's. Whitespace after the first `<tool_call>` is
/// not bounded on either path.
#[test]
fn bounded_bare_decisions_agree_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g")];
    let long = "x".repeat(300);
    let hermes = "{\"name\": \"f\", \"arguments\": {}}";
    let cases = [
        // A later opener whose name runs past the window.
        (
            format!("A\n{BARE_G}\nB <function={long}>\n</function> C"),
            "A\n\nB  C".to_string(),
        ),
        // A first opener whose body starts past the window is text.
        (
            format!(
                "<function=f>{}<parameter=x>1</parameter></function> tail",
                " ".repeat(300)
            ),
            format!(
                "<function=f>{}<parameter=x>1</parameter></function> tail",
                " ".repeat(300)
            ),
        ),
        // Whitespace past the old 512-byte peek before a Hermes body: the
        // later bare block stays text.
        (
            format!(
                "<tool_call>{}{hermes}</tool_call>\nSee {BARE_G} done.",
                " ".repeat(600)
            ),
            format!("See {BARE_G} done."),
        ),
        // A first wrapped header that runs past the window: Qwen3-Coder.
        (
            format!(
                "<tool_call><function={}>{{}}</function></tool_call>\nA <function=> B",
                "f".repeat(600)
            ),
            "A  B".to_string(),
        ),
    ];
    for (raw, want) in cases {
        let (content, _, _) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
    }
}

/// Openers inside a suppressed `<tool_call>` count toward the call cap on
/// the stream as they do in the final parse, whether the next opener past
/// the cap is bare or wrapped. Fed whole and per character only.
#[test]
fn wrapped_openers_count_toward_the_call_cap_on_both_paths() {
    use crate::server::tool_calls::formats::QWEN3_CODER_MAX_CALLS;
    let tools = [tool("g")];
    let wrapped = format!("{QWEN_G} x ").repeat(QWEN3_CODER_MAX_CALLS);
    for raw in [
        format!("Intro.\n{wrapped}\nmiddle\n{BARE_G}\ntail"),
        format!("Intro.\n{wrapped}\nmiddle\n{QWEN_G}\ntail"),
    ] {
        let expected = non_streamed(&raw, Some(&tools));
        let chars: Vec<String> = raw.chars().map(String::from).collect();
        let per_char: Vec<&str> = chars.iter().map(String::as_str).collect();
        for pieces in [vec![raw.as_str()], per_char] {
            let got = streamed(&pieces, Some(&tools));
            assert_eq!(
                got.0,
                expected.0,
                "content differs ({} pieces)",
                pieces.len()
            );
            assert_eq!(got.2, expected.2);
        }
        assert!(expected.0.ends_with("middle"), "{raw:.40}");
        assert_eq!(expected.2.map(|c| c.len()), Some(QWEN3_CODER_MAX_CALLS));
    }
}

/// Pythonic call lists are capped at `PYTHONIC_MAX_CALLS` on both paths
/// (#4144), in one frame or across frames, and the text past the cap is
/// what the stream filter emits: nothing from the first opener on. Fed
/// whole and per character only.
#[test]
fn pythonic_calls_past_the_cap_agree_on_both_paths() {
    use crate::server::tool_calls::formats::PYTHONIC_MAX_CALLS;
    let tools = [tool("g")];
    let over = PYTHONIC_MAX_CALLS + 6;
    let frame = "<|tool_call_start|>[g()]<|tool_call_end|>";
    let list = format!("[{}]", vec!["g()"; over].join(", "));
    for raw in [
        format!("Intro.\n<|tool_call_start|>{list}<|tool_call_end|>\nmiddle\n{frame}\ntail"),
        format!("Intro.\n{}tail", format!("{frame}\nmiddle\n").repeat(over)),
    ] {
        let expected = non_streamed(&raw, Some(&tools));
        let chars: Vec<String> = raw.chars().map(String::from).collect();
        let per_char: Vec<&str> = chars.iter().map(String::as_str).collect();
        for pieces in [vec![raw.as_str()], per_char] {
            let got = streamed(&pieces, Some(&tools));
            assert_eq!(
                got.0,
                expected.0,
                "content differs ({} pieces)",
                pieces.len()
            );
            assert_eq!(got.2, expected.2);
        }
        assert_eq!(expected.0, "Intro.", "{raw:.40}");
        assert_eq!(expected.2.map(|c| c.len()), Some(PYTHONIC_MAX_CALLS));
    }
}

/// With tools declared, Functionary v3.1 claims a reply only for a block
/// that names a declared tool or reaches `</function>`: a mention of the
/// tag is text on both paths, and the next opener decides.
#[test]
fn function_tag_mentions_stay_text_on_both_paths() {
    let tools = [tool("f"), tool("g")];
    let cases = [
        (
            "Use <function=NAME> tags.".to_string(),
            "Use <function=NAME> tags.".to_string(),
            0,
        ),
        (
            "A <function=> B".to_string(),
            "A <function=> B".to_string(),
            0,
        ),
        (
            format!("Use <function=NAME> tags, then\n{BARE_F}\ndone."),
            "Use <function=NAME> tags, then\n\ndone.".to_string(),
            1,
        ),
        (
            "Use <function=NAME> here. <function=f>{\"x\": 1}</function> ok".to_string(),
            "Use <function=NAME> here.  ok".to_string(),
            1,
        ),
        // A declared name or a terminated block is still a Functionary call.
        (
            "Call <function=f>{\"x\": 1} now".to_string(),
            "Call".to_string(),
            0,
        ),
        (
            "A <function=x> B </function> C".to_string(),
            "A  C".to_string(),
            0,
        ),
    ];
    for (raw, want, n) in cases {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
        assert_eq!(calls.map(|c| c.len()), Some(n), "{raw:?}");
    }
}

/// The final parse ends a later-family region where the stream filter
/// leaves its tool-call state: at any `ExitToolCall` row.
#[test]
fn later_family_region_ends_follow_the_stream_exit_rows() {
    use super::{CHAT_DELIMITERS, DelimiterAction};
    use crate::server::tool_calls::function_tags::TOOL_CALL_EXIT_MARKERS;
    let mut exits: Vec<&str> = CHAT_DELIMITERS
        .iter()
        .filter(|(_, action)| matches!(action, DelimiterAction::ExitToolCall))
        .map(|(marker, _)| *marker)
        // Ends where its embedded `</tool_call>` does.
        .filter(|marker| !marker.starts_with("]<]minimax[>["))
        .collect();
    let mut listed = TOOL_CALL_EXIT_MARKERS.to_vec();
    exits.sort_unstable();
    listed.sort_unstable();
    assert_eq!(exits, listed);
}

/// A bare block that yields no call (an unterminated mention of a declared
/// tool, or a format example in prose) does not own the reply: a valid
/// Hermes call after it is kept on both paths, as before #3968. Only the
/// content differs, because the stream has already suppressed the block.
#[test]
fn a_bare_block_without_a_call_leaves_a_later_hermes_call_alone() {
    let tools = [tool("f"), tool("g")];
    let hermes = r#"<tool_call>{"name": "g", "arguments": {}}</tool_call>"#;
    for raw in [
        format!("I will use <function=f> for this.\n{hermes}"),
        format!("Format: <function=NAME>{{args}}</function>.\n{hermes}"),
        format!("Format: <function=f>{{args}}</function>.\n{hermes}"),
    ] {
        let (_, _, expected) = non_streamed(&raw, Some(&tools));
        let expected = expected.unwrap_or_default();
        assert_eq!(expected.len(), 1, "{raw:?}");
        assert_eq!(expected[0].name, "g", "{raw:?}");
        for pieces in chunkings(&raw) {
            let (_, _, calls) = streamed(&pieces, Some(&tools));
            assert_eq!(calls.unwrap_or_default(), expected, "{pieces:?}");
        }
    }
}

/// A first bare opener still undecided after the decision window is text on
/// both paths (#3968).
#[test]
fn a_bare_opener_undecided_past_the_window_agrees_streamed_and_non_streamed() {
    let tools = [tool("f"), tool("g")];
    let ws = " ".repeat(300);
    for raw in [
        format!("A <function=f>{ws}<parameter=x>1</parameter></function> B"),
        format!("A <function=f{ws}<parameter=x>1</parameter></function> B"),
    ] {
        let (_, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(calls.map(|c| c.len()), Some(0), "{raw:?}");
    }
}

/// A marker split across a Functionary v3.1 block is not joined by the
/// block's removal: the content keeps the prose after it, as the stream
/// does (#3968).
#[test]
fn a_marker_split_across_a_functionary_block_agrees_streamed_and_non_streamed() {
    let tools = [tool("get_weather")];
    for raw in [
        r#"x <|python_<function=get_weather>{"city": "P"}</function>tag|> secret"#,
        r#"x <tool_<function=get_weather>{"city": "P"}</function>call> secret"#,
    ] {
        let (content, _, calls) = assert_parity(raw, Some(&tools));
        assert!(content.contains("secret"), "{raw:?}: {content:?}");
        assert_eq!(calls.map(|c| c.len()), Some(1), "{raw:?}");
    }
}

// -- Granite and MiniMax M2 markup, unclosed `<tool_call>` ends (#3973) --

const GRANITE_CALL: &str =
    r#"<tool_call>{"name": "get_weather", "arguments": {"city": "P"}}</tool_call>"#;
const M2_INVOKE: &str =
    r#"<invoke name="get_weather"><parameter name="city">P</parameter></invoke>"#;

/// A Granite `<response>` that wraps a JSON `<tool_call>` is dropped from
/// `content` with its `</response>` on both paths; any other `<response>`
/// is text on both.
#[test]
fn granite_wrapper_markup_agrees_streamed_and_non_streamed() {
    let tools = [tool("get_weather")];
    let h = GRANITE_CALL;
    let cases = [
        (format!("<response>{h}</response>"), "", 1),
        (format!("Sure.<response>{h}</response> Done."), "Sure. Done.", 1),
        (format!("Sure.\n<response>{h}"), "Sure.", 1),
        (
            "Sure.<response><tool_call>{\"name\": \"get_weather\", \"argu".to_string(),
            "Sure.",
            0,
        ),
        (
            "Sure.\n<response>\n  <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>\n</response>\nDone.".to_string(),
            "Sure.\n\n  \n\nDone.",
            1,
        ),
        (
            format!("A<response>{h}</response>B<response>{h}</response>C"),
            "ABC",
            2,
        ),
        // `</response>` inside the call is the call's; the next one closes.
        (
            r#"<response><tool_call>{"name": "get_weather", "arguments": {"city": "</response>"}}</tool_call></response> end"#.to_string(),
            "end",
            1,
        ),
    ];
    for (raw, want, n) in cases {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
        assert_eq!(calls.map(|c| c.len()), Some(n), "{raw:?}");
    }
    // Not a wrapper: the tags stay text on both paths.
    for raw in [
        "<response>Hello there</response>".to_string(),
        format!("<response>Let me check. {h}</response>"),
        format!("{h}<response>x</response>"),
        r#"<response><tool_call><function=get_weather>{"city": "P"}</function></tool_call></response>"#
            .to_string(),
        "Use <response> tags.".to_string(),
    ] {
        let (content, _, _) = assert_parity(&raw, Some(&tools));
        assert!(content.contains("<response>"), "{raw:?}: {content:?}");
    }
}

/// MiniMax M2 call regions (a `<minimax:tool_call>` or `<tool_call>` block,
/// or a bare `<invoke name=`) are dropped from `content` and the prose
/// around them stays, on both paths.
#[test]
fn minimax_m2_markup_agrees_streamed_and_non_streamed() {
    let tools = [tool("get_weather")];
    let inv = M2_INVOKE;
    let cases = [
        (
            format!("<minimax:tool_call>{inv}</minimax:tool_call>"),
            "",
            1,
        ),
        (
            format!("Sure. <minimax:tool_call>\n{inv}\n</minimax:tool_call> Done."),
            "Sure.  Done.",
            1,
        ),
        (
            format!("<minimax:tool_call>\n{inv}\n{inv}\n</minimax:tool_call>"),
            "",
            2,
        ),
        (format!("<tool_call>{inv}</tool_call> Done."), "Done.", 1),
        (format!("Sure. {inv} Done."), "Sure.  Done.", 1),
        (format!("Sure. {inv}{inv} Done."), "Sure.  Done.", 2),
        (
            "Sure. <minimax:tool_call><invoke name=\"get_weather\"><parameter name=\"ci"
                .to_string(),
            "Sure.",
            1,
        ),
        ("Sure. <invoke name=\"get_wea".to_string(), "Sure.", 0),
        // A prose mention is a call attempt in the final parse; the stream
        // drops the same bytes.
        ("Use <invoke name=x> tags.".to_string(), "Use", 0),
    ];
    for (raw, want, n) in cases {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
        assert_eq!(calls.map(|c| c.len()), Some(n), "{raw:?}");
    }
    // Without tools the `<minimax:tool_call>` block is suppressed on both
    // paths, and a bare `<invoke` is text.
    for raw in [
        format!("Sure. <minimax:tool_call>{inv}</minimax:tool_call> Done."),
        format!("Sure. {inv} Done."),
    ] {
        assert_parity(&raw, None);
    }
}

/// The reply's first call decides between MiniMax M2 and the other
/// `<tool_call>` parsers on both paths.
#[test]
fn minimax_m2_reply_ownership_agrees_streamed_and_non_streamed() {
    let tools = [tool("get_weather"), tool("get_time")];
    let inv = M2_INVOKE;
    let hermes = r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#;
    let wrapped_functionary =
        r#"<tool_call><function=get_time>{"tz": "UTC"}</function></tool_call>"#;
    let bare_qwen = "<function=get_time><parameter=tz>UTC</parameter></function>";
    const M2_MARKUP: &[&str] = &["<invoke", "<tool_call>"];
    const WRAPPER: &[&str] = &["<tool_call>"];
    const BARE: &[&str] = &["<function="];
    let cases = [
        // M2 first owns the reply; the later Hermes block is dropped.
        (format!("A {inv} B {hermes} C"), "get_weather", M2_MARKUP),
        // Hermes first owns the reply; the later invoke is text.
        (format!("A {hermes} B {inv} C"), "get_time", WRAPPER),
        // A first `<tool_call>` wrapping `<function=` owns the reply: the
        // stream has already streamed that call when the invoke arrives.
        (
            format!("A {wrapped_functionary} B {inv} C"),
            "get_time",
            WRAPPER,
        ),
        // A bare call first owns the reply.
        (format!("A {bare_qwen} B {inv} C"), "get_time", BARE),
        (format!("A {inv} B {bare_qwen} C"), "get_weather", M2_MARKUP),
    ];
    for (raw, name, owner_markup) in cases {
        let (content, _, calls) = assert_parity(&raw, Some(&tools));
        let calls = calls.unwrap_or_default();
        assert!(!calls.is_empty(), "{raw:?}");
        assert!(calls.iter().all(|c| c.name == name), "{raw:?}: {calls:?}");
        // The owner's call markup never reaches `content`; another
        // family's block after it is text to that owner, as in #3968.
        for marker in owner_markup {
            assert!(!content.contains(marker), "{raw:?}: {content:?}");
        }
    }
}

/// An invoke that names no declared tool is not a call attempt: a valid
/// Hermes call after it is kept on both paths. Only the content differs,
/// because the stream has already suppressed the invoke (#3973).
#[test]
fn an_invoke_without_a_declared_call_leaves_a_later_hermes_call_alone() {
    let tools = [tool("get_weather"), tool("get_time")];
    let hermes = r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#;
    for raw in [
        format!("Write <invoke name=NAME> for that.\n{hermes}"),
        format!("Write <invoke name=\"other\"></invoke> for that.\n{hermes}"),
    ] {
        let (_, _, expected) = non_streamed(&raw, Some(&tools));
        let expected = expected.unwrap_or_default();
        assert_eq!(expected.len(), 1, "{raw:?}");
        assert_eq!(expected[0].name, "get_time", "{raw:?}");
        for pieces in chunkings(&raw) {
            let (content, _, calls) = streamed(&pieces, Some(&tools));
            assert_eq!(calls.unwrap_or_default(), expected, "{pieces:?}");
            assert!(!content.contains("<tool_call>"), "{pieces:?}: {content:?}");
        }
    }
}

/// An unclosed `<tool_call>` ends only at `</tool_call>` on both paths: no
/// other family's end marker (`<|eom_id|>`, `<tool_call|>`, ...) lets the
/// rest of the block, call markup included, reach streamed `content`.
#[test]
fn an_unclosed_tool_call_ends_only_at_its_own_close_on_both_paths() {
    let tools = [tool("get_weather")];
    for raw in [
        r#"<tool_call> a <|eom_id|> secret <function=get_weather>{"city": "P"}</function> tail"#,
        "<tool_call> a <|eom_id|> visible tail",
        "Hi <tool_call> a <tool_call|> secret",
        "Hi <tool_call> a </longcat_tool_call> secret <|tool_calls_section_end|> more",
        "Hi <tool_call> a <end_function_call> secret",
        "Hi <minimax:tool_call> a </tool_call> secret",
    ] {
        for t in [Some(&tools[..]), None] {
            let (content, _, _) = assert_parity(raw, t);
            assert!(!content.contains("secret"), "{raw:?}: {content:?}");
            assert!(!content.contains("visible"), "{raw:?}: {content:?}");
        }
    }
    // Its own close ends the block on both paths, as before.
    let raw = "<tool_call> a <|eom_id|> b </tool_call> after";
    let (content, _, _) = assert_parity(raw, Some(&tools));
    assert_eq!(content, "after");
}

/// After another family's first call, bare or wrapped in `<tool_call>`, a
/// MiniMax M2 invoke, `<minimax:tool_call>` block or stray close is text on
/// both paths: that family keeps the reply and its content keeps the M2
/// markup, so the stream never hides a block the final parse shows (#3973
/// security review).
#[test]
fn minimax_m2_markup_after_another_first_call_is_text_on_both_paths() {
    let tools = [tool("get_weather"), tool("get_time")];
    let inv = M2_INVOKE;
    let block = format!("<minimax:tool_call>{inv}</minimax:tool_call>");
    let wrapped_qwen =
        "<tool_call><function=get_time><parameter=tz>UTC</parameter></function></tool_call>";
    let wrapped_functionary =
        r#"<tool_call><function=get_time>{"tz": "UTC"}</function></tool_call>"#;
    let bare_qwen = "<function=get_time><parameter=tz>UTC</parameter></function>";
    let bare_functionary = r#"<function=get_time>{"tz": "UTC"}</function>"#;
    let hermes = r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#;
    let granite = format!("<response>{hermes}</response>");
    for first in [
        wrapped_qwen,
        wrapped_functionary,
        bare_qwen,
        bare_functionary,
        hermes,
        granite.as_str(),
    ] {
        for later in [inv, block.as_str(), "</minimax:tool_call>"] {
            let raw = format!("A {first} B {later} C");
            let (content, _, calls) = assert_parity(&raw, Some(&tools));
            let calls = calls.unwrap_or_default();
            assert_eq!(calls.len(), 1, "{raw:?}: {calls:?}");
            assert_eq!(calls[0].name, "get_time", "{raw:?}");
            assert!(content.contains(later), "{raw:?}: {content:?}");
        }
    }
}

/// A `<response>` is held only while its window can still decide, then
/// released as text; a bare-invoke or block close split across feeds still
/// ends its block.
#[test]
fn granite_and_minimax_holds_stay_bounded() {
    let tools = [tool("get_weather")];
    let ws = " ".repeat(300);
    for raw in [
        format!("<response>{ws}{}", filler(500)),
        format!("<response><tool_call>{ws}{}", filler(500)),
        format!("A {}{}", "<response>".repeat(200), filler(500)),
    ] {
        let (expected, _, _) = non_streamed(&raw, Some(&tools));
        let mut filter = StreamFilter::new().with_bare_function_calls(Some(&tools));
        let mut live = String::new();
        for c in raw.chars() {
            let out = filter.feed(&c.to_string());
            live.push_str(out.content.as_deref().unwrap_or(""));
            assert!(
                filter.buffer.len() <= 600,
                "{} bytes held",
                filter.buffer.len()
            );
        }
        assert!(live.len() + 600 >= expected.len(), "held the reply");
        live.push_str(filter.flush().content.as_deref().unwrap_or(""));
        assert_eq!(live, expected);
    }
}

// -- Granite 3.x `<|tool_call|>` lists (#4018) --

/// Every Granite list case agrees streamed and non-streamed for every
/// chunking, with and without declared tools: the list is suppressed through
/// its JSON value and prose after it streams.
#[test]
fn granite_tool_call_lists_agree_streamed_and_non_streamed() {
    use crate::server::tool_calls::granite_native::tests::{CASES, tools};
    let tools = tools();
    for (raw, content, calls) in CASES {
        let (got, _, parsed) = assert_parity(raw, Some(&tools));
        assert_eq!(got, *content, "{raw:?}");
        assert_eq!(parsed.map(|c| c.len()), Some(calls.len()), "{raw:?}");
        // Without tools a bare `<function=` block is text on both paths.
        let (got, _, _) = assert_parity(raw, None);
        if raw.contains("<function=") {
            assert!(!got.contains("<|tool_call|>"), "{raw:?}");
        } else {
            assert_eq!(got, *content, "{raw:?}");
        }
    }
}

/// A Granite list that never closes is model output, so its size is the
/// model's choice: deep nesting, one huge string, and many elements are all
/// suppressed as they arrive. The filter holds no more than a partial marker,
/// the incremental streamer and the final parse finish without a panic, and
/// both paths agree on the visible text (#4018).
#[test]
fn unclosed_granite_lists_stay_bounded() {
    use crate::server::tool_calls::incremental::IncrementalToolCallStreamer;
    let tools = [tool("get_weather")];
    let element = r#"{"name": "get_weather", "arguments": {"city": "Seoul"}}, "#;
    for raw in [
        format!("Hi <|tool_call|>{}", "[".repeat(200_000)),
        format!(
            r#"Hi <|tool_call|>[{{"name": "get_weather", "arguments": {{"city": "{}"#,
            "x\\\"".repeat(100_000)
        ),
        format!("Hi <|tool_call|>[{}", element.repeat(5_000)),
        format!("Hi <|tool_call|>{}{{", "\u{3000}".repeat(10_000)),
    ] {
        let (expected, _, _) = non_streamed(&raw, Some(&tools));
        assert_eq!(expected, "Hi");
        let mut filter = StreamFilter::new().with_bare_function_calls(Some(&tools));
        let mut streamer = IncrementalToolCallStreamer::new(&tools, None, false);
        let mut live = String::new();
        let mut held = 0;
        for c in raw.chars() {
            let piece = c.to_string();
            let out = filter.feed(&piece);
            live.push_str(out.content.as_deref().unwrap_or(""));
            held = held.max(filter.buffer.len());
            streamer.feed(&piece);
        }
        live.push_str(filter.flush().content.as_deref().unwrap_or(""));
        assert_eq!(live.trim(), expected);
        assert!(held <= 64, "{held} bytes held");
    }
}

/// A Granite marker quoted in another family's call is that call's payload on
/// both paths: the stream suppresses the block whole, and the final parse
/// keeps the marker in the call's arguments.
#[test]
fn granite_marker_inside_a_hermes_call_agrees_streamed_and_non_streamed() {
    let tools = [tool("get_weather")];
    for raw in [
        r#"<tool_call>{"name": "get_weather", "arguments": {"city": "<|tool_call|>[1]"}}</tool_call>"#,
        r#"<tool_call>{"name": "get_weather", "arguments": {"city": "<|tool_call|>[x"}}</tool_call> after"#,
    ] {
        let (_, _, calls) = assert_parity(raw, Some(&tools));
        assert_eq!(calls.map(|c| c.len()), Some(1), "{raw:?}");
    }
}

/// #4084 item 2: a header still waiting for its `<|message|>` used to
/// release the text in front of it, an undecided `<function=` opener and the
/// markers after it included, so fed per character the reply kept a
/// `<|eom_id|>` that the whole reply strips.
#[test]
fn an_undecided_bare_opener_is_held_ahead_of_a_pending_header() {
    let tools = [tool("get_time")];
    for (raw, want) in [
        (
            "<function=nope><|eom_id|>\n\n<|channel|>analysis<|message|>A",
            "<function=nope>",
        ),
        (
            "<function=nope><tool_call|><|start|>assistant<|channel|>final<|message|>A",
            "<function=nope>\nA",
        ),
    ] {
        let (content, _, calls) = assert_parity(raw, Some(&tools));
        assert_eq!(content, want, "{raw:?}");
        assert!(calls.unwrap_or_default().is_empty(), "{raw:?}");
    }
}

#[path = "stream_parity_residual_tests.rs"]
mod residual;

#[path = "stream_parity_divergence_tests.rs"]
mod divergence;

#[path = "stream_parity_thinking_tests.rs"]
mod thinking_residuals;

#[path = "stream_parity_followup_tests.rs"]
mod followup;

#[path = "stream_parity_closing_tests.rs"]
mod closing;

#[path = "stream_parity_fuzz_tests.rs"]
mod fuzz;

#[path = "stream_parity_cap_tests.rs"]
mod caps;
